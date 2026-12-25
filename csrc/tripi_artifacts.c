/*
 * tripi_artifacts.c - Authenticated Tenant-Owned Artifact Store (/v1/files),
 *                     Image URL & Progressive Preview Delivery, and Durable
 *                     Model-Bound Batch Manager (/v1/batches) (Phase 10 Task D4).
 *
 * Pure C11, server-only, ZERO abort()/exit().
 */
#define _GNU_SOURCE

#include "tripi_artifacts.h"
#include "tripi_siphash.h"
#include "tripi_strict_cfg.h"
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
#include <time.h>
#include <unistd.h>

/* ============================================================================
 * Internal Constants & Utilities
 * ============================================================================ */

#define ART_META_MAX_BYTES        (256u * 1024u)
#define ART_JOURNAL_LINE_MAX      (1024u * 1024u)
#define ART_BATCH_OUTPUT_MAX      (128ULL * 1024ULL * 1024ULL)

static void art_set_err(char *buf, size_t cap, const char *fmt, ...) {
    if (!buf || cap == 0u) return;
    va_list ap;
    va_start(ap, fmt);
    (void)vsnprintf(buf, cap, fmt, ap);
    va_end(ap);
}

static bool art_u64_add(uint64_t a, uint64_t b, uint64_t *out) {
    if (a > UINT64_MAX - b) return false;
    *out = a + b;
    return true;
}

static bool art_ct_eq_str64(const char a[TRIPI_SHA256_HEX], const char b[TRIPI_SHA256_HEX]) {
    volatile unsigned char diff = 0u;
    for (size_t i = 0u; i < 64u; i++) {
        diff |= (unsigned char)((unsigned char)a[i] ^ (unsigned char)b[i]);
    }
    return diff == 0u;
}

static bool art_ascii_ieq(const char *a, size_t a_len, const char *b) {
    size_t b_len = strlen(b);
    if (a_len != b_len) return false;
    for (size_t i = 0u; i < a_len; i++) {
        if (tolower((unsigned char)a[i]) != tolower((unsigned char)b[i])) return false;
    }
    return true;
}

static int art_ensure_dir(const char *path) {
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

static int art_fsync_dir(const char *dir_path) {
    int dfd = open(dir_path, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
    if (dfd < 0) return -1;
    int rc = fsync(dfd);
    int saved = errno;
    (void)close(dfd);
    errno = saved;
    return rc;
}

static int art_write_all_fd(int fd, const void *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t off = 0u;
    while (off < len) {
        ssize_t w = write(fd, p + off, len - off);
        if (w < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (w == 0) {
            errno = EIO;
            return -1;
        }
        off += (size_t)w;
    }
    return 0;
}

static int art_atomic_write_file(const char *dir_path, const char *final_path,
                                 const char *tmp_tag, uint64_t seq,
                                 const void *data, size_t len, bool do_sync) {
    char tmp_path[TRIPI_ART_PATH_MAX];
    int n = snprintf(tmp_path, sizeof(tmp_path), "%s/.tmp-%s-%d-%" PRIu64 ".tmp",
                     dir_path, tmp_tag, (int)getpid(), seq);
    if (n <= 0 || (size_t)n >= sizeof(tmp_path)) {
        errno = ENAMETOOLONG;
        return -1;
    }
    int fd = open(tmp_path, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
    if (fd < 0) return -1;

    if (len > 0u && art_write_all_fd(fd, data, len) != 0) {
        int saved = errno;
        (void)close(fd);
        (void)unlink(tmp_path);
        errno = saved;
        return -1;
    }
    if (do_sync && fsync(fd) != 0) {
        int saved = errno;
        (void)close(fd);
        (void)unlink(tmp_path);
        errno = saved;
        return -1;
    }
    if (close(fd) != 0) {
        int saved = errno;
        (void)unlink(tmp_path);
        errno = saved;
        return -1;
    }
    if (rename(tmp_path, final_path) != 0) {
        int saved = errno;
        (void)unlink(tmp_path);
        errno = saved;
        return -1;
    }
    if (do_sync) {
        (void)art_fsync_dir(dir_path);
    }
    return 0;
}

static void art_tenant_hash16(const char *tenant_id, char out_hex16[17]) {
    static const char kDomain[] = "tripi.artifact.tenant.v1:";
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

static void art_generate_opaque_id(const char *prefix, uint64_t seq,
                                   char *out, size_t out_cap) {
    uint8_t rnd[16];
    (void)tripi_csprng_bytes(rnd, sizeof(rnd));

    struct timespec ts;
    memset(&ts, 0, sizeof(ts));
    (void)clock_gettime(CLOCK_MONOTONIC, &ts);
    char meta[128];
    int mlen = snprintf(meta, sizeof(meta), "tripi.art.id.v2:%s:%d:%" PRIu64 ":%ld:%ld:%p",
                        prefix, (int)getpid(), seq, (long)ts.tv_sec, (long)ts.tv_nsec,
                        (const void *)out);
    TriPiSha256 sha;
    uint8_t dig[TRIPI_SHA256_BYTES];
    char full_hex[TRIPI_SHA256_HEX];
    tripi_sha256_init(&sha);
    tripi_sha256_update(&sha, rnd, sizeof(rnd));
    tripi_sha256_update(&sha, meta, mlen > 0 ? (size_t)mlen : 0u);
    tripi_sha256_final(&sha, dig);
    tripi_sha256_hex(dig, full_hex);
    (void)snprintf(out, out_cap, "%s%.32s", prefix, full_hex);
}

/* Lexically normalize `base` (canonical absolute path, no trailing slash unless "/")
 * joined with relative `tail` segments (collapsing `//`, `.`, and `..` clamped at `/`). */
static bool art_lexical_join_norm(const char *base, const char *tail,
                                  char out[PATH_MAX]) {
    size_t blen = strlen(base);
    if (blen == 0u || base[0] != '/' || blen >= PATH_MAX) return false;
    memcpy(out, base, blen + 1u);
    size_t out_len = blen;
    while (out_len > 1u && out[out_len - 1u] == '/') out[--out_len] = '\0';

    const char *p = tail ? tail : "";
    while (*p != '\0') {
        while (*p == '/') p++;
        if (*p == '\0') break;
        const char *seg_start = p;
        while (*p != '\0' && *p != '/') p++;
        size_t seg_len = (size_t)(p - seg_start);
        if (seg_len == 1u && seg_start[0] == '.') {
            continue;
        }
        if (seg_len == 2u && seg_start[0] == '.' && seg_start[1] == '.') {
            if (out_len > 1u) {
                while (out_len > 1u && out[out_len - 1u] != '/') out_len--;
                if (out_len > 1u) out_len--; /* drop '/' unless root "/" */
                out[out_len] = '\0';
            }
            continue;
        }
        size_t need = (out_len == 1u ? 0u : 1u) + seg_len;
        if (out_len + need >= PATH_MAX) return false;
        if (out_len > 1u) out[out_len++] = '/';
        memcpy(out + out_len, seg_start, seg_len);
        out_len += seg_len;
        out[out_len] = '\0';
    }
    return true;
}

/* Canonicalize a possibly non-existent path by resolving its deepest existing
 * ancestor via realpath() and lexically normalizing any remaining segments.
 * Runs up to 4 passes so symlinks revealed by `..` collapse are also resolved. */
static bool art_canonicalize_path(const char *in_path, char out[PATH_MAX]) {
    if (!in_path || in_path[0] == '\0') return false;

    char cur[PATH_MAX];
    if (in_path[0] == '/') {
        size_t len = strlen(in_path);
        if (len >= sizeof(cur)) return false;
        memcpy(cur, in_path, len + 1u);
    } else {
        char cwd[PATH_MAX];
        if (!getcwd(cwd, sizeof(cwd))) return false;
        int n = snprintf(cur, sizeof(cur), "%s/%s", cwd, in_path);
        if (n <= 0 || (size_t)n >= sizeof(cur)) return false;
    }

    for (int pass = 0; pass < 4; pass++) {
        char resolved[PATH_MAX];
        if (realpath(cur, resolved) != NULL) {
            size_t rlen = strlen(resolved);
            while (rlen > 1u && resolved[rlen - 1u] == '/') resolved[--rlen] = '\0';
            memcpy(out, resolved, rlen + 1u);
            return true;
        }
        if (errno == ELOOP || errno == ENAMETOOLONG) return false;

        /* Walk right-to-left to find deepest existing ancestor directory. */
        char prefix[PATH_MAX];
        size_t clen = strlen(cur);
        memcpy(prefix, cur, clen + 1u);
        size_t split = clen;
        bool found = false;
        const char *tail = "";

        while (split > 0u) {
            while (split > 0u && prefix[split - 1u] == '/') split--;
            while (split > 0u && prefix[split - 1u] != '/') split--;
            size_t anc_len = (split == 0u) ? 1u : split;
            while (anc_len > 1u && prefix[anc_len - 1u] == '/') anc_len--;
            char saved = prefix[anc_len];
            prefix[anc_len] = '\0';
            if (realpath(prefix, resolved) != NULL) {
                tail = cur + split;
                found = true;
                break;
            }
            if (errno == ELOOP || errno == ENAMETOOLONG) return false;
            prefix[anc_len] = saved;
            if (split == 0u) break;
        }
        if (!found) return false;

        char next[PATH_MAX];
        if (!art_lexical_join_norm(resolved, tail, next)) return false;
        if (strcmp(next, cur) == 0) {
            memcpy(out, next, strlen(next) + 1u);
            return true;
        }
        memcpy(cur, next, strlen(next) + 1u);
    }

    size_t flen = strlen(cur);
    while (flen > 1u && cur[flen - 1u] == '/') cur[--flen] = '\0';
    memcpy(out, cur, flen + 1u);
    return true;
}

static bool art_paths_overlap(const char *a, const char *b) {
    if (!a || !b || a[0] == '\0' || b[0] == '\0') return false;
    char ca[PATH_MAX], cb[PATH_MAX];
    /* Fail closed (treat as overlapping) if either path cannot be canonicalized. */
    if (!art_canonicalize_path(a, ca) || !art_canonicalize_path(b, cb)) {
        return true;
    }
    size_t la = strlen(ca);
    size_t lb = strlen(cb);
    while (la > 1u && ca[la - 1u] == '/') ca[--la] = '\0';
    while (lb > 1u && cb[lb - 1u] == '/') cb[--lb] = '\0';

    if (la == lb && strcmp(ca, cb) == 0) return true;
    if (la < lb && memcmp(ca, cb, la) == 0 && (ca[la - 1u] == '/' || cb[la] == '/')) return true;
    if (lb < la && memcmp(ca, cb, lb) == 0 && (cb[lb - 1u] == '/' || ca[lb] == '/')) return true;
    return false;
}

static TriPiArtError art_map_upload_err(TriPiUploadError e) {
    switch (e) {
        case TRIPI_UPLOAD_OK:                    return TRIPI_ART_OK;
        case TRIPI_UPLOAD_ERR_INVALID_ARG:       return TRIPI_ART_ERR_INVALID_ARG;
        case TRIPI_UPLOAD_ERR_UNAUTHENTICATED:   return TRIPI_ART_ERR_UNAUTHENTICATED;
        case TRIPI_UPLOAD_ERR_FORBIDDEN:         return TRIPI_ART_ERR_FORBIDDEN;
        case TRIPI_UPLOAD_ERR_NOT_FOUND:         return TRIPI_ART_ERR_NOT_FOUND;
        case TRIPI_UPLOAD_ERR_TIMEOUT:           return TRIPI_ART_ERR_TIMEOUT;
        case TRIPI_UPLOAD_ERR_CONFLICT:          return TRIPI_ART_ERR_CONFLICT;
        case TRIPI_UPLOAD_ERR_TOO_LARGE:         return TRIPI_ART_ERR_TOO_LARGE;
        case TRIPI_UPLOAD_ERR_DIGEST_MISMATCH:   return TRIPI_ART_ERR_DIGEST_MISMATCH;
        case TRIPI_UPLOAD_ERR_SIZE_MISMATCH:     return TRIPI_ART_ERR_INVALID_ARG;
        case TRIPI_UPLOAD_ERR_INVALID_CHUNK:     return TRIPI_ART_ERR_INVALID_ARG;
        case TRIPI_UPLOAD_ERR_FORBIDDEN_TRAILER: return TRIPI_ART_ERR_INVALID_ARG;
        case TRIPI_UPLOAD_ERR_QUOTA_EXCEEDED:    return TRIPI_ART_ERR_QUOTA_EXCEEDED;
        case TRIPI_UPLOAD_ERR_DISK_FULL:         return TRIPI_ART_ERR_DISK_FULL;
        case TRIPI_UPLOAD_ERR_BUSY:              return TRIPI_ART_ERR_BUSY;
        case TRIPI_UPLOAD_ERR_IO:                return TRIPI_ART_ERR_IO;
        case TRIPI_UPLOAD_ERR_OOM:               return TRIPI_ART_ERR_OOM;
        case TRIPI_UPLOAD_ERR_STATE:             return TRIPI_ART_ERR_CONFLICT;
    }
    return TRIPI_ART_ERR_IO;
}

/* ============================================================================
 * Internal Data Structures
 * ============================================================================ */

typedef struct {
    bool     in_use;
    char     tenant_id[TRIPI_AUTH_TENANT_MAX_LEN + 1u];
    uint64_t used_bytes;
    uint64_t reserved_bytes;
    uint32_t live_artifacts;
    uint32_t active_uploads;
} ArtTenantQuota;

typedef struct {
    bool              in_use;
    uint64_t          slot_gen;
    uint64_t          create_seq;
    TriPiArtifactInfo info;
    double            ttl_sec;
    char              data_path[TRIPI_ART_PATH_MAX];
    char              meta_path[TRIPI_ART_PATH_MAX];
    bool              marked_expired;
    bool              marked_deleted;
} ArtEntry;

typedef enum {
    BATCH_ITEM_PENDING     = 0,
    BATCH_ITEM_IN_PROGRESS = 1,
    BATCH_ITEM_SUCCEEDED   = 2,
    BATCH_ITEM_FAILED      = 3,
    BATCH_ITEM_CANCELLED   = 4,
} BatchItemState;

typedef struct {
    uint32_t       line_index;
    char           custom_id[TRIPI_ART_CUSTOM_ID_MAX + 1u];
    char          *body_json;
    size_t         body_json_len;
    BatchItemState state;
    uint32_t       attempts;
    int            http_status;
    char           request_id[64];
    char          *response_json;
    size_t         response_json_len;
    char           error_code[TRIPI_ART_ERR_CODE_MAX];
    char           error_message[TRIPI_ART_ERR_MSG_MAX];
} BatchItem;

typedef struct {
    bool            in_use;
    uint64_t        create_seq;
    TriPiBatchInfo  info;
    char            manifest_path[TRIPI_ART_PATH_MAX];
    char            journal_path[TRIPI_ART_PATH_MAX];
    char            input_sha256[TRIPI_SHA256_HEX];
    char            request_fp[TRIPI_SHA256_HEX]; /* fingerprint for idempotency_key conflict checks */
    BatchItem      *items;
    uint32_t        n_items;
    bool            input_pinned;
    bool            finalizing_started;
} BatchEntry;

struct TriPiArtifactStore {
    pthread_mutex_t        mu;
    char                   artifact_dir[TRIPI_ART_PATH_MAX];
    char                   upload_root[TRIPI_ART_PATH_MAX];
    char                   data_dir[TRIPI_ART_PATH_MAX];
    char                   meta_dir[TRIPI_ART_PATH_MAX];
    char                   batches_dir[TRIPI_ART_PATH_MAX];
    char                   url_prefix[128];

    uint64_t               max_file_bytes;
    uint64_t               per_tenant_quota_bytes;
    uint64_t               global_quota_bytes;
    uint64_t               global_used_bytes;
    uint64_t               global_reserved_bytes;
    uint64_t               min_free_disk_bytes;
    double                 default_file_ttl_sec;
    double                 default_image_ttl_sec;
    double                 default_preview_ttl_sec;
    uint32_t               upload_deadline_ms;
    uint32_t               max_artifacts;
    uint32_t               max_batches;
    uint32_t               max_batch_items;
    uint32_t               max_jsonl_line_bytes;
    uint32_t               default_max_retries;
    bool                   allow_unscoped_local;
    bool                   cross_tenant_returns_404;
    bool                   sync_on_commit;
    bool                   verify_sha256_on_open;

    TriPiArtifactTestHooks hooks;
    TriPiUploadStore      *upload_store;

    ArtTenantQuota         tenants[TRIPI_ART_MAX_TENANTS];
    ArtEntry              *artifacts;
    size_t                 artifacts_cap;
    uint32_t               live_artifacts;
    uint32_t               pending_reclaim_artifacts;
    uint32_t               active_readers_total;

    BatchEntry            *batches;
    size_t                 batches_cap;
    uint32_t               live_batches;

    uint64_t               next_seq;
    uint64_t               total_uploads;
    uint64_t               total_downloads;
    uint64_t               total_deletes;
    uint64_t               total_expired_reclaimed;
    uint64_t               total_cross_tenant_denied;
    TriPiArtifactRecoveryStats recovery;
};

struct TriPiArtifactUpload {
    TriPiArtifactStore  *store;
    TriPiUploadSession  *h7_sess;
    TriPiAuthPrincipal   principal;
    char                 tenant_id[TRIPI_AUTH_TENANT_MAX_LEN + 1u];
    TriPiArtifactKind    kind;
    TriPiArtifactPurpose purpose;
    char                 filename[TRIPI_UPLOAD_MAX_FILENAME_LEN + 1u];
    char                 content_type[TRIPI_UPLOAD_MAX_CONTENT_TYPE_LEN + 1u];
    double               ttl_sec;
    int32_t              image_width;
    int32_t              image_height;
    int32_t              preview_step;
    int32_t              preview_total_steps;
    uint64_t             reserved_bytes;
    bool                 quota_held;
    bool                 active;
};

struct TriPiArtifactReader {
    TriPiArtifactStore *store;
    char                artifact_id[TRIPI_ART_ID_MAX_LEN + 1u];
    uint64_t            slot_gen;
    int                 fd;
    TriPiArtifactInfo   info;
    uint64_t            bytes_read;
    TriPiSha256         sha;
    bool                eof_reached;
    bool                sha_mismatch;
};

/* ============================================================================
 * Clocks & Auth Helpers
 * ============================================================================ */

static double art_now_mono(const TriPiArtifactStore *store) {
    if (store && store->hooks.mono_clock_fn) {
        return store->hooks.mono_clock_fn(store->hooks.ctx);
    }
    return tripi_mono_sec();
}

static int64_t art_now_wall(const TriPiArtifactStore *store) {
    if (store && store->hooks.wall_clock_fn) {
        return store->hooks.wall_clock_fn(store->hooks.ctx);
    }
    return (int64_t)time(NULL);
}

static TriPiArtError art_check_principal(const TriPiArtifactStore *store,
                                         const TriPiAuthPrincipal *p,
                                         char *out_tenant, size_t out_cap,
                                         char *err_buf, size_t err_cap) {
    if (!p) {
        art_set_err(err_buf, err_cap, "authentication required");
        return TRIPI_ART_ERR_UNAUTHENTICATED;
    }
    if (p->mode == TRIPI_AUTH_MODE_SCOPED) {
        if (!p->authenticated) {
            art_set_err(err_buf, err_cap, "unauthenticated request");
            return TRIPI_ART_ERR_UNAUTHENTICATED;
        }
        if ((p->scopes & (TRIPI_AUTH_SCOPE_INFERENCE | TRIPI_AUTH_SCOPE_ADMIN)) == 0u) {
            art_set_err(err_buf, err_cap, "insufficient scope for artifact access");
            return TRIPI_ART_ERR_FORBIDDEN;
        }
        if (!tripi_auth_tenant_id_valid(p->tenant_id, strlen(p->tenant_id))) {
            art_set_err(err_buf, err_cap, "invalid authenticated tenant_id");
            return TRIPI_ART_ERR_FORBIDDEN;
        }
        (void)snprintf(out_tenant, out_cap, "%s", p->tenant_id);
        return TRIPI_ART_OK;
    }
    if (p->mode == TRIPI_AUTH_MODE_LEGACY_KEY) {
        if (!p->authenticated) {
            art_set_err(err_buf, err_cap, "invalid credentials");
            return TRIPI_ART_ERR_UNAUTHENTICATED;
        }
    } else if (!store->allow_unscoped_local) {
        art_set_err(err_buf, err_cap, "authentication required");
        return TRIPI_ART_ERR_UNAUTHENTICATED;
    }
    const char *tid = p->tenant_id[0] ? p->tenant_id : "default";
    if (!tripi_auth_tenant_id_valid(tid, strlen(tid))) {
        art_set_err(err_buf, err_cap, "invalid tenant identifier");
        return TRIPI_ART_ERR_FORBIDDEN;
    }
    (void)snprintf(out_tenant, out_cap, "%s", tid);
    return TRIPI_ART_OK;
}

static TriPiArtError art_cross_tenant_err(TriPiArtifactStore *store,
                                          char *err_buf, size_t err_cap,
                                          const char *kind_str) {
    store->total_cross_tenant_denied++;
    if (store->cross_tenant_returns_404) {
        art_set_err(err_buf, err_cap, "%s not found", kind_str);
        return TRIPI_ART_ERR_NOT_FOUND;
    }
    art_set_err(err_buf, err_cap, "cross-tenant access denied for %s", kind_str);
    return TRIPI_ART_ERR_FORBIDDEN;
}

/* ============================================================================
 * Public Defaults, Status Mapping & Pure Validators
 * ============================================================================ */

void tripi_artifact_store_config_default(TriPiArtifactStoreConfig *cfg,
                                         const char *artifact_dir) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->artifact_dir            = artifact_dir;
    cfg->model_blobs_dir         = NULL;
    cfg->url_prefix              = TRIPI_ART_DEFAULT_URL_PREFIX;
    cfg->max_file_bytes          = TRIPI_ART_DEFAULT_MAX_FILE_BYTES;
    cfg->per_tenant_quota_bytes  = TRIPI_ART_DEFAULT_TENANT_QUOTA_BYTES;
    cfg->global_quota_bytes      = TRIPI_ART_DEFAULT_GLOBAL_QUOTA_BYTES;
    cfg->min_free_disk_bytes     = 0u;
    cfg->default_file_ttl_sec    = TRIPI_ART_DEFAULT_FILE_TTL_SEC;
    cfg->default_image_ttl_sec   = TRIPI_ART_DEFAULT_IMAGE_TTL_SEC;
    cfg->default_preview_ttl_sec = TRIPI_ART_DEFAULT_PREVIEW_TTL_SEC;
    cfg->upload_deadline_ms      = TRIPI_UPLOAD_DEFAULT_DEADLINE_MS;
    cfg->max_concurrent_uploads  = TRIPI_UPLOAD_MAX_CONCURRENT_DEFAULT;
    cfg->max_artifacts           = TRIPI_ART_DEFAULT_MAX_ARTIFACTS;
    cfg->max_batches             = TRIPI_ART_DEFAULT_MAX_BATCHES;
    cfg->max_batch_items         = TRIPI_ART_DEFAULT_MAX_BATCH_ITEMS;
    cfg->max_jsonl_line_bytes    = TRIPI_ART_DEFAULT_MAX_LINE_BYTES;
    cfg->default_max_retries     = TRIPI_ART_DEFAULT_MAX_RETRIES;
    cfg->allow_unscoped_local    = true;
    cfg->cross_tenant_returns_404 = false;
    cfg->sync_on_commit          = true;
    cfg->verify_sha256_on_open   = true;
}

int tripi_artifact_error_http_status(TriPiArtError err) {
    switch (err) {
        case TRIPI_ART_OK:                    return 200;
        case TRIPI_ART_ERR_INVALID_ARG:       return 400;
        case TRIPI_ART_ERR_INVALID_JSONL:     return 400;
        case TRIPI_ART_ERR_DIGEST_MISMATCH:   return 400;
        case TRIPI_ART_ERR_UNAUTHENTICATED:   return 401;
        case TRIPI_ART_ERR_FORBIDDEN:         return 403;
        case TRIPI_ART_ERR_NOT_FOUND:         return 404;
        case TRIPI_ART_ERR_TIMEOUT:           return 408;
        case TRIPI_ART_ERR_CONFLICT:          return 409;
        case TRIPI_ART_ERR_MODEL_MISMATCH:    return 409;
        case TRIPI_ART_ERR_EXPIRED:           return 410;
        case TRIPI_ART_ERR_TOO_LARGE:         return 413;
        case TRIPI_ART_ERR_UNSUPPORTED_MEDIA: return 415;
        case TRIPI_ART_ERR_BUSY:              return 503;
        case TRIPI_ART_ERR_QUOTA_EXCEEDED:    return 507;
        case TRIPI_ART_ERR_DISK_FULL:         return 507;
        case TRIPI_ART_ERR_CORRUPT:           return 500;
        case TRIPI_ART_ERR_IO:                return 500;
        case TRIPI_ART_ERR_OOM:               return 500;
    }
    return 500;
}

const char *tripi_artifact_error_str(TriPiArtError err) {
    switch (err) {
        case TRIPI_ART_OK:                    return "ok";
        case TRIPI_ART_ERR_INVALID_ARG:       return "invalid_argument";
        case TRIPI_ART_ERR_UNAUTHENTICATED:   return "unauthenticated";
        case TRIPI_ART_ERR_FORBIDDEN:         return "forbidden";
        case TRIPI_ART_ERR_NOT_FOUND:         return "not_found";
        case TRIPI_ART_ERR_CONFLICT:          return "conflict";
        case TRIPI_ART_ERR_EXPIRED:           return "expired";
        case TRIPI_ART_ERR_TOO_LARGE:         return "payload_too_large";
        case TRIPI_ART_ERR_UNSUPPORTED_MEDIA: return "unsupported_media_type";
        case TRIPI_ART_ERR_TIMEOUT:           return "timeout";
        case TRIPI_ART_ERR_QUOTA_EXCEEDED:    return "quota_exceeded";
        case TRIPI_ART_ERR_DISK_FULL:         return "disk_full";
        case TRIPI_ART_ERR_MODEL_MISMATCH:    return "model_binding_mismatch";
        case TRIPI_ART_ERR_INVALID_JSONL:     return "invalid_jsonl";
        case TRIPI_ART_ERR_DIGEST_MISMATCH:   return "digest_mismatch";
        case TRIPI_ART_ERR_CORRUPT:           return "corrupt_storage";
        case TRIPI_ART_ERR_BUSY:              return "busy";
        case TRIPI_ART_ERR_IO:                return "io_error";
        case TRIPI_ART_ERR_OOM:               return "out_of_memory";
    }
    return "unknown";
}

const char *tripi_artifact_purpose_str(TriPiArtifactPurpose purpose) {
    switch (purpose) {
        case TRIPI_ARTIFACT_PURPOSE_BATCH:         return "batch";
        case TRIPI_ARTIFACT_PURPOSE_BATCH_OUTPUT:  return "batch_output";
        case TRIPI_ARTIFACT_PURPOSE_BATCH_ERROR:   return "batch_error";
        case TRIPI_ARTIFACT_PURPOSE_USER_DATA:     return "user_data";
        case TRIPI_ARTIFACT_PURPOSE_VISION:        return "vision";
        case TRIPI_ARTIFACT_PURPOSE_IMAGE_GEN:     return "image_generation";
        case TRIPI_ARTIFACT_PURPOSE_IMAGE_PREVIEW: return "image_preview";
        default:                                   return "unknown";
    }
}

TriPiArtifactPurpose tripi_artifact_parse_purpose(const char *s) {
    if (!s || !s[0]) return TRIPI_ARTIFACT_PURPOSE_NONE;
    if (strcmp(s, "batch") == 0)            return TRIPI_ARTIFACT_PURPOSE_BATCH;
    if (strcmp(s, "batch_output") == 0)     return TRIPI_ARTIFACT_PURPOSE_BATCH_OUTPUT;
    if (strcmp(s, "batch_error") == 0)      return TRIPI_ARTIFACT_PURPOSE_BATCH_ERROR;
    if (strcmp(s, "user_data") == 0)        return TRIPI_ARTIFACT_PURPOSE_USER_DATA;
    if (strcmp(s, "vision") == 0)           return TRIPI_ARTIFACT_PURPOSE_VISION;
    if (strcmp(s, "image_generation") == 0) return TRIPI_ARTIFACT_PURPOSE_IMAGE_GEN;
    if (strcmp(s, "image_preview") == 0)    return TRIPI_ARTIFACT_PURPOSE_IMAGE_PREVIEW;
    return TRIPI_ARTIFACT_PURPOSE_NONE;
}

const char *tripi_batch_status_str(TriPiBatchStatus st) {
    switch (st) {
        case TRIPI_BATCH_STATUS_VALIDATING:  return "validating";
        case TRIPI_BATCH_STATUS_IN_PROGRESS: return "in_progress";
        case TRIPI_BATCH_STATUS_FINALIZING:  return "finalizing";
        case TRIPI_BATCH_STATUS_COMPLETED:   return "completed";
        case TRIPI_BATCH_STATUS_FAILED:      return "failed";
        case TRIPI_BATCH_STATUS_CANCELLING:  return "cancelling";
        case TRIPI_BATCH_STATUS_CANCELLED:   return "cancelled";
        case TRIPI_BATCH_STATUS_EXPIRED:     return "expired";
    }
    return "unknown";
}

static bool art_parse_batch_status(const char *s, TriPiBatchStatus *out) {
    if (!s || !out) return false;
    if (strcmp(s, "validating") == 0)  { *out = TRIPI_BATCH_STATUS_VALIDATING; return true; }
    if (strcmp(s, "in_progress") == 0) { *out = TRIPI_BATCH_STATUS_IN_PROGRESS; return true; }
    if (strcmp(s, "finalizing") == 0)  { *out = TRIPI_BATCH_STATUS_FINALIZING; return true; }
    if (strcmp(s, "completed") == 0)   { *out = TRIPI_BATCH_STATUS_COMPLETED; return true; }
    if (strcmp(s, "failed") == 0)      { *out = TRIPI_BATCH_STATUS_FAILED; return true; }
    if (strcmp(s, "cancelling") == 0)  { *out = TRIPI_BATCH_STATUS_CANCELLING; return true; }
    if (strcmp(s, "cancelled") == 0)   { *out = TRIPI_BATCH_STATUS_CANCELLED; return true; }
    if (strcmp(s, "expired") == 0)     { *out = TRIPI_BATCH_STATUS_EXPIRED; return true; }
    return false;
}

static bool art_batch_status_is_terminal(TriPiBatchStatus st) {
    return st == TRIPI_BATCH_STATUS_COMPLETED ||
           st == TRIPI_BATCH_STATUS_FAILED ||
           st == TRIPI_BATCH_STATUS_CANCELLED ||
           st == TRIPI_BATCH_STATUS_EXPIRED;
}

static bool art_hex_suffix_valid(const char *s) {
    size_t len = strlen(s);
    if (len < 16u || len > 48u) return false;
    for (size_t i = 0u; i < len; i++) {
        char c = s[i];
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
    }
    return true;
}

bool tripi_artifact_id_valid(const char *id, TriPiArtifactKind *out_kind) {
    if (!id || id[0] == '\0' || strlen(id) > TRIPI_ART_ID_MAX_LEN) return false;
    if (strncmp(id, "file-", 5u) == 0) {
        if (!art_hex_suffix_valid(id + 5u)) return false;
        if (out_kind) *out_kind = TRIPI_ARTIFACT_KIND_FILE;
        return true;
    }
    if (strncmp(id, "img-", 4u) == 0) {
        if (!art_hex_suffix_valid(id + 4u)) return false;
        if (out_kind) *out_kind = TRIPI_ARTIFACT_KIND_IMAGE;
        return true;
    }
    return false;
}

bool tripi_batch_id_valid(const char *id) {
    if (!id || id[0] == '\0' || strlen(id) > TRIPI_ART_ID_MAX_LEN) return false;
    if (strncmp(id, "batch-", 6u) != 0) return false;
    return art_hex_suffix_valid(id + 6u);
}

bool tripi_artifact_mime_allowed(TriPiArtifactPurpose purpose, const char *content_type,
                                 char *out_norm, size_t out_cap) {
    if (!content_type || content_type[0] == '\0') return false;
    size_t full_len = strlen(content_type);
    if (full_len > TRIPI_UPLOAD_MAX_CONTENT_TYPE_LEN) return false;

    /* Reject CR/LF/control chars everywhere in Content-Type. */
    for (size_t i = 0u; i < full_len; i++) {
        unsigned char c = (unsigned char)content_type[i];
        if (c < 0x20u || c >= 0x7Fu) return false;
    }

    /* Extract base media type before optional ';'. */
    const char *semi = (const char *)memchr(content_type, ';', full_len);
    size_t base_len = semi ? (size_t)(semi - content_type) : full_len;
    while (base_len > 0u && (content_type[base_len - 1u] == ' ' || content_type[base_len - 1u] == '\t')) {
        base_len--;
    }
    size_t start = 0u;
    while (start < base_len && (content_type[start] == ' ' || content_type[start] == '\t')) {
        start++;
    }
    base_len -= start;
    if (base_len == 0u || base_len >= 64u) return false;

    char base[64];
    for (size_t i = 0u; i < base_len; i++) {
        base[i] = (char)tolower((unsigned char)content_type[start + i]);
    }
    base[base_len] = '\0';

    /* Explicit strict allowlist per purpose (never permits HTML/SVG/JS/executables). */
    bool ok = false;
    switch (purpose) {
        case TRIPI_ARTIFACT_PURPOSE_BATCH:
        case TRIPI_ARTIFACT_PURPOSE_BATCH_OUTPUT:
        case TRIPI_ARTIFACT_PURPOSE_BATCH_ERROR:
            ok = (strcmp(base, "application/jsonl") == 0 ||
                  strcmp(base, "application/x-ndjson") == 0 ||
                  strcmp(base, "application/json") == 0 ||
                  strcmp(base, "text/plain") == 0);
            break;
        case TRIPI_ARTIFACT_PURPOSE_USER_DATA:
            ok = (strcmp(base, "application/json") == 0 ||
                  strcmp(base, "application/jsonl") == 0 ||
                  strcmp(base, "application/x-ndjson") == 0 ||
                  strcmp(base, "text/plain") == 0 ||
                  strcmp(base, "text/markdown") == 0 ||
                  strcmp(base, "text/csv") == 0 ||
                  strcmp(base, "application/pdf") == 0 ||
                  strcmp(base, "image/png") == 0 ||
                  strcmp(base, "image/jpeg") == 0 ||
                  strcmp(base, "image/webp") == 0 ||
                  strcmp(base, "video/x-msvideo") == 0 ||
                  strcmp(base, "video/mp4") == 0);
            break;
        case TRIPI_ARTIFACT_PURPOSE_VISION:
        case TRIPI_ARTIFACT_PURPOSE_IMAGE_GEN:
        case TRIPI_ARTIFACT_PURPOSE_IMAGE_PREVIEW:
            ok = (strcmp(base, "image/png") == 0 ||
                  strcmp(base, "image/jpeg") == 0 ||
                  strcmp(base, "image/webp") == 0);
            break;
        default:
            ok = false;
            break;
    }
    if (!ok) return false;
    if (out_norm && out_cap > 0u) {
        if (base_len >= out_cap) return false;
        memcpy(out_norm, base, base_len + 1u);
    }
    return true;
}

bool tripi_batch_endpoint_allowed(const char *endpoint) {
    if (!endpoint || endpoint[0] == '\0') return false;
    return strcmp(endpoint, "/v1/chat/completions") == 0 ||
           strcmp(endpoint, "/v1/completions") == 0 ||
           strcmp(endpoint, "/v1/embeddings") == 0 ||
           strcmp(endpoint, "/v1/responses") == 0;
}

TriPiArtError tripi_artifact_parse_image_response_format(const char *fmt,
                                                         TriPiImageResponseFormat *out_fmt) {
    if (!out_fmt) return TRIPI_ART_ERR_INVALID_ARG;
    if (!fmt || fmt[0] == '\0' || strcmp(fmt, "b64_json") == 0) {
        *out_fmt = TRIPI_IMG_RESP_FMT_B64_JSON;
        return TRIPI_ART_OK;
    }
    if (strcmp(fmt, "url") == 0) {
        *out_fmt = TRIPI_IMG_RESP_FMT_URL;
        return TRIPI_ART_OK;
    }
    return TRIPI_ART_ERR_INVALID_ARG;
}

static bool art_validate_model_binding(const TriPiBatchModelBinding *mb,
                                       TriPiBatchModelBinding *out_norm,
                                       char *err_buf, size_t err_cap) {
    if (!mb || mb->model_id[0] == '\0') {
        art_set_err(err_buf, err_cap, "batch model_id is required");
        return false;
    }
    size_t mlen = strlen(mb->model_id);
    if (mlen > TRIPI_ART_MODEL_ID_MAX) {
        art_set_err(err_buf, err_cap, "batch model_id too long");
        return false;
    }
    for (size_t i = 0u; i < mlen; i++) {
        unsigned char c = (unsigned char)mb->model_id[i];
        if (c < 0x20u || c >= 0x7Fu) {
            art_set_err(err_buf, err_cap, "batch model_id contains invalid characters");
            return false;
        }
    }
    if (mb->model_generation == 0u) {
        art_set_err(err_buf, err_cap, "batch model_generation must be >= 1");
        return false;
    }
    char norm_dig[TRIPI_SHA256_HEX];
    if (tripi_upload_parse_digest(mb->weights_digest, strlen(mb->weights_digest),
                                  NULL, norm_dig) != TRIPI_UPLOAD_OK) {
        art_set_err(err_buf, err_cap, "batch weights_digest must be valid 64-hex SHA-256");
        return false;
    }
    if (out_norm) {
        memset(out_norm, 0, sizeof(*out_norm));
        memcpy(out_norm->model_id, mb->model_id, mlen + 1u);
        out_norm->model_generation = mb->model_generation;
        memcpy(out_norm->weights_digest, norm_dig, TRIPI_SHA256_HEX);
    }
    return true;
}

static bool art_bindings_equal(const TriPiBatchModelBinding *a, const TriPiBatchModelBinding *b) {
    if (!a || !b) return false;
    if (a->model_generation != b->model_generation) return false;
    if (strcmp(a->model_id, b->model_id) != 0) return false;
    return art_ct_eq_str64(a->weights_digest, b->weights_digest);
}

static bool art_idempotency_key_valid(const char *k) {
    if (!k) return true;
    size_t len = strlen(k);
    if (len == 0u || len > TRIPI_ART_IDEMPOTENCY_KEY_MAX) return false;
    for (size_t i = 0u; i < len; i++) {
        unsigned char c = (unsigned char)k[i];
        if (c <= 0x20u || c >= 0x7Fu) return false;
    }
    return true;
}

/* ============================================================================
 * Internal Quota, Catalog & Metadata Persistence Helpers
 * ============================================================================ */

static void art_make_opaque_id(const TriPiArtifactStore *store,
                               const char *prefix, uint64_t seq,
                               char *out, size_t out_cap) {
    if (store && store->hooks.id_gen_fn) {
        store->hooks.id_gen_fn(prefix, seq, out, out_cap, store->hooks.ctx);
        return;
    }
    art_generate_opaque_id(prefix, seq, out, out_cap);
}

static ArtTenantQuota *art_find_or_add_tenant_locked(TriPiArtifactStore *store,
                                                     const char *tenant_id,
                                                     bool create) {
    ArtTenantQuota *free_slot = NULL;
    ArtTenantQuota *reclaim_slot = NULL;
    for (size_t i = 0u; i < TRIPI_ART_MAX_TENANTS; i++) {
        ArtTenantQuota *t = &store->tenants[i];
        if (t->in_use) {
            if (strcmp(t->tenant_id, tenant_id) == 0) {
                return t;
            }
            if (!reclaim_slot &&
                t->used_bytes == 0u &&
                t->reserved_bytes == 0u &&
                t->live_artifacts == 0u &&
                t->active_uploads == 0u) {
                reclaim_slot = t;
            }
        } else if (!free_slot) {
            free_slot = t;
        }
    }
    if (!create) return NULL;
    ArtTenantQuota *dst = free_slot ? free_slot : reclaim_slot;
    if (!dst) return NULL;
    memset(dst, 0, sizeof(*dst));
    dst->in_use = true;
    (void)snprintf(dst->tenant_id, sizeof(dst->tenant_id), "%s", tenant_id);
    return dst;
}

static TriPiArtError art_reserve_quota_locked(TriPiArtifactStore *store,
                                              const char *tenant_id,
                                              uint64_t delta) {
    uint64_t cur_g = 0u, next_g = 0u;
    if (!art_u64_add(store->global_used_bytes, store->global_reserved_bytes, &cur_g) ||
        !art_u64_add(cur_g, delta, &next_g) ||
        next_g > store->global_quota_bytes) {
        return TRIPI_ART_ERR_QUOTA_EXCEEDED;
    }
    ArtTenantQuota *tq = art_find_or_add_tenant_locked(store, tenant_id, true);
    if (!tq) return TRIPI_ART_ERR_QUOTA_EXCEEDED;

    uint64_t tlim = store->per_tenant_quota_bytes ? store->per_tenant_quota_bytes
                                                  : store->global_quota_bytes;
    uint64_t cur_t = 0u, next_t = 0u;
    if (!art_u64_add(tq->used_bytes, tq->reserved_bytes, &cur_t) ||
        !art_u64_add(cur_t, delta, &next_t) ||
        next_t > tlim) {
        return TRIPI_ART_ERR_QUOTA_EXCEEDED;
    }

    store->global_reserved_bytes += delta;
    tq->reserved_bytes += delta;
    return TRIPI_ART_OK;
}

static void art_release_reserved_locked(TriPiArtifactStore *store,
                                        const char *tenant_id,
                                        uint64_t amount,
                                        bool release_active_upload) {
    if (store->global_reserved_bytes >= amount) store->global_reserved_bytes -= amount;
    else store->global_reserved_bytes = 0u;
    ArtTenantQuota *tq = art_find_or_add_tenant_locked(store, tenant_id, false);
    if (tq) {
        if (tq->reserved_bytes >= amount) tq->reserved_bytes -= amount;
        else tq->reserved_bytes = 0u;
        if (release_active_upload && tq->active_uploads > 0u) {
            tq->active_uploads--;
        }
    }
}

static void art_release_used_locked(TriPiArtifactStore *store,
                                    const char *tenant_id,
                                    uint64_t amount,
                                    bool decrement_count) {
    if (store->global_used_bytes >= amount) store->global_used_bytes -= amount;
    else store->global_used_bytes = 0u;
    ArtTenantQuota *tq = art_find_or_add_tenant_locked(store, tenant_id, false);
    if (tq) {
        if (tq->used_bytes >= amount) tq->used_bytes -= amount;
        else tq->used_bytes = 0u;
        if (decrement_count && tq->live_artifacts > 0u) tq->live_artifacts--;
    }
}

static ArtEntry *art_find_by_id_locked(TriPiArtifactStore *store, const char *id) {
    if (!store || !store->artifacts || !id) return NULL;
    for (size_t i = 0u; i < store->artifacts_cap; i++) {
        if (store->artifacts[i].in_use &&
            strcmp(store->artifacts[i].info.artifact_id, id) == 0) {
            return &store->artifacts[i];
        }
    }
    return NULL;
}

static ArtEntry *art_alloc_slot_locked(TriPiArtifactStore *store) {
    for (size_t i = 0u; i < store->artifacts_cap; i++) {
        if (!store->artifacts[i].in_use) return &store->artifacts[i];
    }
    if (store->artifacts_cap >= store->max_artifacts) return NULL;
    size_t ncap = store->artifacts_cap ? store->artifacts_cap * 2u : 64u;
    if (ncap > store->max_artifacts) ncap = store->max_artifacts;
    ArtEntry *na = (ArtEntry *)realloc(store->artifacts, ncap * sizeof(ArtEntry));
    if (!na) return NULL;
    memset(na + store->artifacts_cap, 0, (ncap - store->artifacts_cap) * sizeof(ArtEntry));
    size_t idx = store->artifacts_cap;
    store->artifacts = na;
    store->artifacts_cap = ncap;
    return &store->artifacts[idx];
}

static bool art_entry_is_expired_now(const ArtEntry *ent, double now_mono) {
    if (ent->marked_expired) return true;
    if (ent->info.expires_mono > 0.0 && now_mono >= ent->info.expires_mono) return true;
    return false;
}

/* Reclaim an entry if it is expired/deleted AND has zero active readers and zero batch pins.
 * Populates out_data_path & out_meta_path to unlink OUTSIDE store->mu! */
static bool art_try_reclaim_locked(TriPiArtifactStore *store, ArtEntry *ent,
                                   double now_mono,
                                   char out_data_path[TRIPI_ART_PATH_MAX],
                                   char out_meta_path[TRIPI_ART_PATH_MAX],
                                   bool *out_was_expired) {
    out_data_path[0] = '\0';
    out_meta_path[0] = '\0';
    if (out_was_expired) *out_was_expired = false;

    if (!ent || !ent->in_use) return false;
    bool exp = art_entry_is_expired_now(ent, now_mono);
    if (exp && !ent->marked_expired) {
        bool was_live = (!ent->marked_deleted);
        ent->marked_expired = true;
        ent->info.expired = true;
        if (was_live) {
            if (store->live_artifacts > 0u) store->live_artifacts--;
            store->pending_reclaim_artifacts++;
            ArtTenantQuota *tq = art_find_or_add_tenant_locked(store, ent->info.tenant_id, false);
            if (tq && tq->live_artifacts > 0u) tq->live_artifacts--;
        }
    }
    if (!ent->marked_expired && !ent->marked_deleted) return false;
    if (ent->info.active_readers > 0u || ent->info.active_batch_pins > 0u) return false;

    (void)snprintf(out_data_path, TRIPI_ART_PATH_MAX, "%s", ent->data_path);
    (void)snprintf(out_meta_path, TRIPI_ART_PATH_MAX, "%s", ent->meta_path);
    if (out_was_expired) *out_was_expired = ent->marked_expired;

    art_release_used_locked(store, ent->info.tenant_id, ent->info.size_bytes, false);
    if (store->pending_reclaim_artifacts > 0u) store->pending_reclaim_artifacts--;
    if (ent->marked_expired) store->total_expired_reclaimed++;

    ent->in_use = false;
    memset(&ent->info, 0, sizeof(ent->info));
    return true;
}

static void art_mark_inactive_locked(TriPiArtifactStore *store, ArtEntry *ent,
                                     bool as_expired, bool as_deleted) {
    bool was_live = (!ent->marked_expired && !ent->marked_deleted);
    if (as_expired) {
        ent->marked_expired = true;
        ent->info.expired = true;
    }
    if (as_deleted) {
        ent->marked_deleted = true;
        ent->info.deleted = true;
    }
    if (was_live && (ent->marked_expired || ent->marked_deleted)) {
        if (store->live_artifacts > 0u) store->live_artifacts--;
        store->pending_reclaim_artifacts++;
        ArtTenantQuota *tq = art_find_or_add_tenant_locked(store, ent->info.tenant_id, false);
        if (tq && tq->live_artifacts > 0u) tq->live_artifacts--;
    }
}

static int art_persist_metadata(const TriPiArtifactStore *store, const ArtEntry *ent,
                                uint64_t tmp_seq) {
    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 512u);
    tripi_jb_putc(&jb, '{');
    tripi_jb_printf(&jb, "\"version\":%u,", TRIPI_ART_FORMAT_VERSION);
    tripi_jb_puts(&jb, "\"artifact_id\":"); tripi_jb_cstr(&jb, ent->info.artifact_id);
    tripi_jb_printf(&jb, ",\"kind\":%d,", (int)ent->info.kind);
    tripi_jb_puts(&jb, "\"purpose\":"); tripi_jb_cstr(&jb, tripi_artifact_purpose_str(ent->info.purpose));
    tripi_jb_puts(&jb, ",\"tenant_id\":"); tripi_jb_cstr(&jb, ent->info.tenant_id);
    tripi_jb_puts(&jb, ",\"filename\":"); tripi_jb_cstr(&jb, ent->info.filename);
    tripi_jb_puts(&jb, ",\"content_type\":"); tripi_jb_cstr(&jb, ent->info.content_type);
    tripi_jb_puts(&jb, ",\"sha256\":"); tripi_jb_cstr(&jb, ent->info.sha256_hex);
    tripi_jb_printf(&jb, ",\"size_bytes\":%" PRIu64 ",", ent->info.size_bytes);
    tripi_jb_printf(&jb, "\"created_at\":%" PRId64 ",", ent->info.created_at);
    tripi_jb_printf(&jb, "\"expires_at\":%" PRId64 ",", ent->info.expires_at);
    tripi_jb_printf(&jb, "\"create_seq\":%" PRIu64 ",", ent->create_seq);
    tripi_jb_printf(&jb, "\"image_width\":%d,", ent->info.image_width);
    tripi_jb_printf(&jb, "\"image_height\":%d,", ent->info.image_height);
    tripi_jb_printf(&jb, "\"preview_step\":%d,", ent->info.preview_step);
    tripi_jb_printf(&jb, "\"preview_total_steps\":%d", ent->info.preview_total_steps);
    tripi_jb_putc(&jb, '}');

    int rc = art_atomic_write_file(store->meta_dir, ent->meta_path, "meta",
                                   tmp_seq, jb.buf, jb.len, store->sync_on_commit);
    tripi_jb_free(&jb);
    return rc;
}

static void art_format_download_url(const TriPiArtifactStore *store, const char *artifact_id,
                                    char out_url[TRIPI_ART_URL_MAX]) {
    (void)snprintf(out_url, TRIPI_ART_URL_MAX, "%s/%s/content",
                   store->url_prefix, artifact_id);
}

/* ============================================================================
 * Batch Helpers: Item Cleanup, Manifest Persistence & Crash-Safe Journal
 * ============================================================================ */

static void batch_items_free(BatchItem *items, uint32_t n_items) {
    if (!items) return;
    for (uint32_t i = 0u; i < n_items; i++) {
        free(items[i].body_json);
        free(items[i].response_json);
    }
    free(items);
}

static BatchEntry *batch_find_by_id_locked(TriPiArtifactStore *store, const char *batch_id) {
    if (!store || !store->batches || !batch_id) return NULL;
    for (size_t i = 0u; i < store->batches_cap; i++) {
        if (store->batches[i].in_use &&
            strcmp(store->batches[i].info.batch_id, batch_id) == 0) {
            return &store->batches[i];
        }
    }
    return NULL;
}

static BatchEntry *batch_find_idempotent_locked(TriPiArtifactStore *store,
                                                const char *tenant_id,
                                                const char *idempotency_key) {
    if (!store || !store->batches || !idempotency_key || idempotency_key[0] == '\0') return NULL;
    for (size_t i = 0u; i < store->batches_cap; i++) {
        if (store->batches[i].in_use &&
            strcmp(store->batches[i].info.tenant_id, tenant_id) == 0 &&
            store->batches[i].info.idempotency_key[0] != '\0' &&
            strcmp(store->batches[i].info.idempotency_key, idempotency_key) == 0) {
            return &store->batches[i];
        }
    }
    return NULL;
}

static BatchEntry *batch_alloc_slot_locked(TriPiArtifactStore *store) {
    for (size_t i = 0u; i < store->batches_cap; i++) {
        if (!store->batches[i].in_use) return &store->batches[i];
    }
    if (store->batches_cap >= store->max_batches) return NULL;
    size_t ncap = store->batches_cap ? store->batches_cap * 2u : 32u;
    if (ncap > store->max_batches) ncap = store->max_batches;
    BatchEntry *nb = (BatchEntry *)realloc(store->batches, ncap * sizeof(BatchEntry));
    if (!nb) return NULL;
    memset(nb + store->batches_cap, 0, (ncap - store->batches_cap) * sizeof(BatchEntry));
    size_t idx = store->batches_cap;
    store->batches = nb;
    store->batches_cap = ncap;
    return &store->batches[idx];
}

static void batch_recount_locked(BatchEntry *b) {
    TriPiBatchRequestCounts c;
    memset(&c, 0, sizeof(c));
    c.total = b->n_items;
    for (uint32_t i = 0u; i < b->n_items; i++) {
        switch (b->items[i].state) {
            case BATCH_ITEM_PENDING:     c.pending++; break;
            case BATCH_ITEM_IN_PROGRESS: c.in_progress++; break;
            case BATCH_ITEM_SUCCEEDED:   c.completed++; break;
            case BATCH_ITEM_FAILED:      c.failed++; break;
            case BATCH_ITEM_CANCELLED:   c.cancelled++; break;
        }
    }
    b->info.counts = c;
}

static void batch_compute_request_fp(const char *tenant_id, const char *input_file_id,
                                     const char *endpoint, const char *completion_window,
                                     const TriPiBatchModelBinding *mb,
                                     char out_hex[TRIPI_SHA256_HEX]) {
    TriPiSha256 sha;
    uint8_t dig[TRIPI_SHA256_BYTES];
    char gen_s[32];
    int gl = snprintf(gen_s, sizeof(gen_s), "%" PRIu64, mb->model_generation);
    tripi_sha256_init(&sha);
    tripi_sha256_update(&sha, "tripi.batch.idem.v1:", 20u);
    tripi_sha256_update(&sha, tenant_id, strlen(tenant_id));
    tripi_sha256_update(&sha, "|", 1u);
    tripi_sha256_update(&sha, input_file_id, strlen(input_file_id));
    tripi_sha256_update(&sha, "|", 1u);
    tripi_sha256_update(&sha, endpoint, strlen(endpoint));
    tripi_sha256_update(&sha, "|", 1u);
    tripi_sha256_update(&sha, completion_window, strlen(completion_window));
    tripi_sha256_update(&sha, "|", 1u);
    tripi_sha256_update(&sha, mb->model_id, strlen(mb->model_id));
    tripi_sha256_update(&sha, "|", 1u);
    tripi_sha256_update(&sha, gen_s, gl > 0 ? (size_t)gl : 0u);
    tripi_sha256_update(&sha, "|", 1u);
    tripi_sha256_update(&sha, mb->weights_digest, strlen(mb->weights_digest));
    tripi_sha256_final(&sha, dig);
    tripi_sha256_hex(dig, out_hex);
}

static const char *batch_item_state_str(BatchItemState st) {
    switch (st) {
        case BATCH_ITEM_PENDING:     return "pending";
        case BATCH_ITEM_IN_PROGRESS: return "in_progress";
        case BATCH_ITEM_SUCCEEDED:   return "succeeded";
        case BATCH_ITEM_FAILED:      return "failed";
        case BATCH_ITEM_CANCELLED:   return "cancelled";
    }
    return "pending";
}

static bool batch_parse_item_state(const char *s, BatchItemState *out) {
    if (!s || !out) return false;
    if (strcmp(s, "pending") == 0)     { *out = BATCH_ITEM_PENDING; return true; }
    if (strcmp(s, "in_progress") == 0) { *out = BATCH_ITEM_IN_PROGRESS; return true; }
    if (strcmp(s, "succeeded") == 0)   { *out = BATCH_ITEM_SUCCEEDED; return true; }
    if (strcmp(s, "failed") == 0)      { *out = BATCH_ITEM_FAILED; return true; }
    if (strcmp(s, "cancelled") == 0)   { *out = BATCH_ITEM_CANCELLED; return true; }
    return false;
}

static void batch_journal_record_sha256(uint32_t line_index, const char *custom_id,
                                        const char *state_s, uint32_t attempts,
                                        int http_status, const char *request_id,
                                        const char *error_code, const char *error_msg,
                                        const char *resp_json, size_t resp_len,
                                        char out_hex[TRIPI_SHA256_HEX]) {
    TriPiSha256 sha;
    uint8_t dig[TRIPI_SHA256_BYTES];
    char numbuf[96];
    int n = snprintf(numbuf, sizeof(numbuf), "tripi.batch.jrec.v1:%u:%u:%d:",
                     line_index, attempts, http_status);
    tripi_sha256_init(&sha);
    tripi_sha256_update(&sha, numbuf, n > 0 ? (size_t)n : 0u);
    tripi_sha256_update(&sha, custom_id ? custom_id : "", custom_id ? strlen(custom_id) : 0u);
    tripi_sha256_update(&sha, "|", 1u);
    tripi_sha256_update(&sha, state_s ? state_s : "", state_s ? strlen(state_s) : 0u);
    tripi_sha256_update(&sha, "|", 1u);
    tripi_sha256_update(&sha, request_id ? request_id : "", request_id ? strlen(request_id) : 0u);
    tripi_sha256_update(&sha, "|", 1u);
    tripi_sha256_update(&sha, error_code ? error_code : "", error_code ? strlen(error_code) : 0u);
    tripi_sha256_update(&sha, "|", 1u);
    tripi_sha256_update(&sha, error_msg ? error_msg : "", error_msg ? strlen(error_msg) : 0u);
    tripi_sha256_update(&sha, "|", 1u);
    if (resp_json && resp_len > 0u) {
        tripi_sha256_update(&sha, resp_json, resp_len);
    }
    tripi_sha256_final(&sha, dig);
    tripi_sha256_hex(dig, out_hex);
}

static int batch_persist_manifest(const TriPiArtifactStore *store, const BatchEntry *b,
                                  uint64_t tmp_seq) {
    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 1024u);
    tripi_jb_putc(&jb, '{');
    tripi_jb_printf(&jb, "\"version\":%u,", TRIPI_ART_FORMAT_VERSION);
    tripi_jb_puts(&jb, "\"batch_id\":"); tripi_jb_cstr(&jb, b->info.batch_id);
    tripi_jb_puts(&jb, ",\"tenant_id\":"); tripi_jb_cstr(&jb, b->info.tenant_id);
    tripi_jb_puts(&jb, ",\"endpoint\":"); tripi_jb_cstr(&jb, b->info.endpoint);
    tripi_jb_puts(&jb, ",\"completion_window\":"); tripi_jb_cstr(&jb, b->info.completion_window);
    tripi_jb_puts(&jb, ",\"input_file_id\":"); tripi_jb_cstr(&jb, b->info.input_file_id);
    tripi_jb_puts(&jb, ",\"output_file_id\":"); tripi_jb_cstr(&jb, b->info.output_file_id);
    tripi_jb_puts(&jb, ",\"error_file_id\":"); tripi_jb_cstr(&jb, b->info.error_file_id);
    tripi_jb_puts(&jb, ",\"idempotency_key\":"); tripi_jb_cstr(&jb, b->info.idempotency_key);
    tripi_jb_puts(&jb, ",\"input_sha256\":"); tripi_jb_cstr(&jb, b->input_sha256);
    tripi_jb_puts(&jb, ",\"request_fp\":"); tripi_jb_cstr(&jb, b->request_fp);
    tripi_jb_puts(&jb, ",\"model_id\":"); tripi_jb_cstr(&jb, b->info.model_binding.model_id);
    tripi_jb_printf(&jb, ",\"model_generation\":%" PRIu64 ",", b->info.model_binding.model_generation);
    tripi_jb_puts(&jb, "\"weights_digest\":"); tripi_jb_cstr(&jb, b->info.model_binding.weights_digest);
    tripi_jb_puts(&jb, ",\"status\":"); tripi_jb_cstr(&jb, tripi_batch_status_str(b->info.status));
    tripi_jb_printf(&jb, ",\"max_retries\":%u,", b->info.max_retries);
    tripi_jb_printf(&jb, "\"total_items\":%u,", b->info.counts.total);
    tripi_jb_printf(&jb, "\"completed_items\":%u,", b->info.counts.completed);
    tripi_jb_printf(&jb, "\"failed_items\":%u,", b->info.counts.failed);
    tripi_jb_printf(&jb, "\"cancelled_items\":%u,", b->info.counts.cancelled);
    tripi_jb_printf(&jb, "\"create_seq\":%" PRIu64 ",", b->create_seq);
    tripi_jb_printf(&jb, "\"created_at\":%" PRId64 ",", b->info.created_at);
    tripi_jb_printf(&jb, "\"in_progress_at\":%" PRId64 ",", b->info.in_progress_at);
    tripi_jb_printf(&jb, "\"finalizing_at\":%" PRId64 ",", b->info.finalizing_at);
    tripi_jb_printf(&jb, "\"completed_at\":%" PRId64 ",", b->info.completed_at);
    tripi_jb_printf(&jb, "\"failed_at\":%" PRId64 ",", b->info.failed_at);
    tripi_jb_printf(&jb, "\"cancelling_at\":%" PRId64 ",", b->info.cancelling_at);
    tripi_jb_printf(&jb, "\"cancelled_at\":%" PRId64 ",", b->info.cancelled_at);
    tripi_jb_printf(&jb, "\"expires_at\":%" PRId64 ",", b->info.expires_at);
    tripi_jb_puts(&jb, "\"failure_code\":"); tripi_jb_cstr(&jb, b->info.failure_code);
    tripi_jb_puts(&jb, ",\"failure_message\":"); tripi_jb_cstr(&jb, b->info.failure_message);
    tripi_jb_putc(&jb, '}');

    int rc = art_atomic_write_file(store->batches_dir, b->manifest_path, "batch",
                                   tmp_seq, jb.buf, jb.len, store->sync_on_commit);
    tripi_jb_free(&jb);
    return rc;
}

static int batch_append_journal(const TriPiArtifactStore *store, const char *journal_path,
                                const BatchItem *it) {
    const char *st_s = batch_item_state_str(it->state);
    char rec_sha[TRIPI_SHA256_HEX];
    batch_journal_record_sha256(it->line_index, it->custom_id, st_s, it->attempts,
                                it->http_status, it->request_id,
                                it->error_code, it->error_message,
                                it->response_json, it->response_json_len, rec_sha);

    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 512u + it->response_json_len);
    tripi_jb_putc(&jb, '{');
    tripi_jb_printf(&jb, "\"line_index\":%u,", it->line_index);
    tripi_jb_puts(&jb, "\"custom_id\":"); tripi_jb_cstr(&jb, it->custom_id);
    tripi_jb_puts(&jb, ",\"state\":"); tripi_jb_cstr(&jb, st_s);
    tripi_jb_printf(&jb, ",\"attempts\":%u,", it->attempts);
    tripi_jb_printf(&jb, "\"http_status\":%d,", it->http_status);
    tripi_jb_puts(&jb, "\"request_id\":"); tripi_jb_cstr(&jb, it->request_id);
    tripi_jb_puts(&jb, ",\"response_json\":");
    tripi_jb_str(&jb, it->response_json ? it->response_json : "", it->response_json_len);
    tripi_jb_puts(&jb, ",\"error_code\":"); tripi_jb_cstr(&jb, it->error_code);
    tripi_jb_puts(&jb, ",\"error_message\":"); tripi_jb_cstr(&jb, it->error_message);
    tripi_jb_puts(&jb, ",\"record_sha256\":"); tripi_jb_cstr(&jb, rec_sha);
    tripi_jb_puts(&jb, "}\n");

    int fd = open(journal_path, O_WRONLY | O_CREAT | O_APPEND | O_NOFOLLOW | O_CLOEXEC, 0600);
    if (fd < 0) {
        tripi_jb_free(&jb);
        return -1;
    }
    int rc = art_write_all_fd(fd, jb.buf, jb.len);
    if (rc == 0 && store->sync_on_commit) {
        rc = fsync(fd);
    }
    int saved = errno;
    if (close(fd) != 0 && rc == 0) {
        saved = errno;
        rc = -1;
    }
    tripi_jb_free(&jb);
    errno = saved;
    return rc;
}

/* ============================================================================
 * Strict JSONL Input Parser & Validator (Unique custom_id, Endpoint Allowlist)
 * ============================================================================ */

static bool art_custom_id_valid(const char *s, size_t len) {
    if (!s || len == 0u || len > TRIPI_ART_CUSTOM_ID_MAX) return false;
    if (s[0] == ' ' || s[len - 1u] == ' ') return false;
    for (size_t i = 0u; i < len; i++) {
        unsigned char c = (unsigned char)s[i];
        if (c < 0x20u || c >= 0x7Fu) return false;
    }
    return true;
}

/* Keyed open-addressing string set (per-parse random SipHash-2-4) for
 * hash-flood-resistant O(N) custom_id uniqueness checking. */
static TriPiArtError art_parse_batch_jsonl(const uint8_t *buf, size_t len,
                                           const char *expected_endpoint,
                                           const char *expected_model_id,
                                           uint32_t max_items,
                                           uint32_t max_line_bytes,
                                           BatchItem **out_items,
                                           uint32_t *out_n_items,
                                           char *err_buf, size_t err_cap) {
    *out_items = NULL;
    *out_n_items = 0u;
    if (!buf || len == 0u) {
        art_set_err(err_buf, err_cap, "batch input JSONL is empty");
        return TRIPI_ART_ERR_INVALID_JSONL;
    }

    uint64_t hk0 = 0u, hk1 = 0u;
    tripi_siphash24_random_key(&hk0, &hk1);

    size_t cap = 16u;
    BatchItem *items = (BatchItem *)calloc(cap, sizeof(BatchItem));
    if (!items) {
        art_set_err(err_buf, err_cap, "out of memory allocating batch items");
        return TRIPI_ART_ERR_OOM;
    }
    uint32_t count = 0u;

    /* Hash set of indices (+1, 0 = empty) into items[] for O(1) duplicate custom_id detection. */
    size_t hcap = 64u;
    uint32_t *htab = (uint32_t *)calloc(hcap, sizeof(uint32_t));
    if (!htab) {
        free(items);
        art_set_err(err_buf, err_cap, "out of memory allocating custom_id table");
        return TRIPI_ART_ERR_OOM;
    }

    size_t pos = 0u;
    uint32_t physical_line = 0u;
    while (pos < len) {
        const uint8_t *nl = (const uint8_t *)memchr(buf + pos, '\n', len - pos);
        size_t line_end = nl ? (size_t)(nl - buf) : len;
        size_t line_len = line_end - pos;
        physical_line++;

        /* Trim optional trailing \r */
        if (line_len > 0u && buf[pos + line_len - 1u] == '\r') {
            line_len--;
        }

        /* Skip completely empty trailing line after final newline */
        if (line_len == 0u) {
            if (!nl) break;
            pos = line_end + 1u;
            /* Reject blank interior lines only if non-empty lines follow */
            if (pos < len) {
                art_set_err(err_buf, err_cap, "JSONL line %u is empty", physical_line);
                free(htab);
                batch_items_free(items, count);
                return TRIPI_ART_ERR_INVALID_JSONL;
            }
            break;
        }

        if (line_len > max_line_bytes) {
            art_set_err(err_buf, err_cap,
                        "JSONL line %u exceeds max line bytes (%u)",
                        physical_line, max_line_bytes);
            free(htab);
            batch_items_free(items, count);
            return TRIPI_ART_ERR_TOO_LARGE;
        }
        if (count >= max_items) {
            art_set_err(err_buf, err_cap,
                        "batch exceeds maximum item limit (%u)", max_items);
            free(htab);
            batch_items_free(items, count);
            return TRIPI_ART_ERR_TOO_LARGE;
        }

        char jerr[160] = {0};
        TriPiJson *jline = tripi_strict_cfg_parse((const char *)(buf + pos), line_len,
                                                  max_line_bytes, jerr, sizeof(jerr));
        if (!jline || jline->type != TRIPI_JSON_OBJECT) {
            tripi_json_free(jline);
            art_set_err(err_buf, err_cap, "JSONL line %u invalid JSON object: %s",
                        physical_line, jerr[0] ? jerr : "parse error");
            free(htab);
            batch_items_free(items, count);
            return TRIPI_ART_ERR_INVALID_JSONL;
        }

        const char *cid = NULL;
        const char *method = NULL;
        const char *url = NULL;
        const TriPiJson *jbody = NULL;
        const TriPiCfgField fields[] = {
            TRIPI_CFG_STR("custom_id", TRIPI_CFG_FLAG_REQUIRED | TRIPI_CFG_FLAG_NONEMPTY,
                          &cid, NULL, 1u, TRIPI_ART_CUSTOM_ID_MAX),
            TRIPI_CFG_STR("method", TRIPI_CFG_FLAG_REQUIRED | TRIPI_CFG_FLAG_NONEMPTY,
                          &method, NULL, 1u, 16u),
            TRIPI_CFG_STR("url", TRIPI_CFG_FLAG_REQUIRED | TRIPI_CFG_FLAG_NONEMPTY,
                          &url, NULL, 1u, TRIPI_ART_ENDPOINT_MAX),
            TRIPI_CFG_OBJ("body", TRIPI_CFG_FLAG_REQUIRED, &jbody, NULL, NULL),
        };
        if (tripi_strict_cfg_validate_object(jline, fields, sizeof(fields) / sizeof(fields[0]),
                                             NULL, jerr, sizeof(jerr)) != 0) {
            tripi_json_free(jline);
            art_set_err(err_buf, err_cap, "JSONL line %u schema error: %s", physical_line, jerr);
            free(htab);
            batch_items_free(items, count);
            return TRIPI_ART_ERR_INVALID_JSONL;
        }

        size_t cid_len = strlen(cid);
        if (!art_custom_id_valid(cid, cid_len)) {
            tripi_json_free(jline);
            art_set_err(err_buf, err_cap, "JSONL line %u has invalid custom_id", physical_line);
            free(htab);
            batch_items_free(items, count);
            return TRIPI_ART_ERR_INVALID_JSONL;
        }
        if (strcmp(method, "POST") != 0) {
            tripi_json_free(jline);
            art_set_err(err_buf, err_cap, "JSONL line %u method must be POST", physical_line);
            free(htab);
            batch_items_free(items, count);
            return TRIPI_ART_ERR_INVALID_JSONL;
        }
        if (!tripi_batch_endpoint_allowed(url) || strcmp(url, expected_endpoint) != 0) {
            art_set_err(err_buf, err_cap,
                        "JSONL line %u url '%s' does not match allowed batch endpoint '%s'",
                        physical_line, url, expected_endpoint);
            tripi_json_free(jline);
            free(htab);
            batch_items_free(items, count);
            return TRIPI_ART_ERR_INVALID_JSONL;
        }
        const TriPiJson *jmod = tripi_json_get(jbody, "model");
        if (jmod && jmod->type != TRIPI_JSON_NULL) {
            if (jmod->type != TRIPI_JSON_STRING ||
                strcmp(jmod->v.str.s, expected_model_id) != 0) {
                tripi_json_free(jline);
                art_set_err(err_buf, err_cap,
                            "JSONL line %u body.model does not match batch bound model '%s'",
                            physical_line, expected_model_id);
                free(htab);
                batch_items_free(items, count);
                return TRIPI_ART_ERR_INVALID_JSONL;
            }
        }

        /* Grow hash table at 50% load */
        if ((size_t)(count + 1u) * 2u >= hcap) {
            size_t nhcap = hcap * 2u;
            uint32_t *nht = (uint32_t *)calloc(nhcap, sizeof(uint32_t));
            if (!nht) {
                tripi_json_free(jline);
                free(htab);
                batch_items_free(items, count);
                art_set_err(err_buf, err_cap, "out of memory growing custom_id hash table");
                return TRIPI_ART_ERR_OOM;
            }
            for (uint32_t i = 0u; i < count; i++) {
                uint64_t h = tripi_siphash24(items[i].custom_id, strlen(items[i].custom_id), hk0, hk1);
                size_t idx = (size_t)(h & (nhcap - 1u));
                while (nht[idx] != 0u) idx = (idx + 1u) & (nhcap - 1u);
                nht[idx] = i + 1u;
            }
            free(htab);
            htab = nht;
            hcap = nhcap;
        }

        /* Check duplicate custom_id */
        uint64_t ch = tripi_siphash24(cid, cid_len, hk0, hk1);
        size_t hidx = (size_t)(ch & (hcap - 1u));
        while (htab[hidx] != 0u) {
            uint32_t existing_i = htab[hidx] - 1u;
            if (strcmp(items[existing_i].custom_id, cid) == 0) {
                art_set_err(err_buf, err_cap,
                            "duplicate custom_id '%s' at JSONL line %u", cid, physical_line);
                tripi_json_free(jline);
                free(htab);
                batch_items_free(items, count);
                return TRIPI_ART_ERR_INVALID_JSONL;
            }
            hidx = (hidx + 1u) & (hcap - 1u);
        }

        if ((size_t)count == cap) {
            size_t ncap = cap * 2u;
            if (ncap > max_items) ncap = max_items;
            BatchItem *ni = (BatchItem *)realloc(items, ncap * sizeof(BatchItem));
            if (!ni) {
                tripi_json_free(jline);
                free(htab);
                batch_items_free(items, count);
                art_set_err(err_buf, err_cap, "out of memory growing batch items");
                return TRIPI_ART_ERR_OOM;
            }
            memset(ni + cap, 0, (ncap - cap) * sizeof(BatchItem));
            items = ni;
            cap = ncap;
        }

        /* Serialize canonical body JSON into owned item buffer */
        TriPiJsonBuf bjb;
        tripi_jb_init(&bjb, line_len);
        tripi_jb_json(&bjb, jbody);

        if (!bjb.buf) {
            tripi_json_free(jline);
            free(htab);
            batch_items_free(items, count);
            art_set_err(err_buf, err_cap, "out of memory serializing batch item body");
            return TRIPI_ART_ERR_OOM;
        }

        BatchItem *dst = &items[count];
        memset(dst, 0, sizeof(*dst));
        dst->line_index = count;
        memcpy(dst->custom_id, cid, cid_len + 1u);
        tripi_json_free(jline);
        dst->body_json = bjb.buf;
        dst->body_json_len = bjb.len;
        dst->state = BATCH_ITEM_PENDING;
        htab[hidx] = count + 1u;
        count++;

        if (!nl) break;
        pos = line_end + 1u;
    }

    free(htab);
    if (count == 0u) {
        batch_items_free(items, count);
        art_set_err(err_buf, err_cap, "batch input JSONL contains zero requests");
        return TRIPI_ART_ERR_INVALID_JSONL;
    }

    *out_items = items;
    *out_n_items = count;
    return TRIPI_ART_OK;
}

/* ============================================================================
 * Crash Recovery on Open: Sweep Orphans, Reload Artifacts & Replay Journals
 * ============================================================================ */

static void art_sweep_tmp_dir(const char *dir_path, uint64_t *orphans_cnt) {
    DIR *dp = opendir(dir_path);
    if (!dp) return;
    struct dirent *de;
    while ((de = readdir(dp)) != NULL) {
        if (strncmp(de->d_name, ".tmp-", 5u) != 0) continue;
        char full[TRIPI_ART_PATH_MAX];
        int n = snprintf(full, sizeof(full), "%s/%s", dir_path, de->d_name);
        if (n > 0 && (size_t)n < sizeof(full)) {
            if (unlink(full) == 0 && orphans_cnt) (*orphans_cnt)++;
        }
    }
    closedir(dp);
}

static void art_sweep_orphan_data_bins(TriPiArtifactStore *store) {
    DIR *dp = opendir(store->data_dir);
    if (!dp) return;
    struct dirent *de;
    while ((de = readdir(dp)) != NULL) {
        if (de->d_name[0] == '.') continue;
        char tdir[TRIPI_ART_PATH_MAX];
        int dn = snprintf(tdir, sizeof(tdir), "%s/%s", store->data_dir, de->d_name);
        if (dn <= 0 || (size_t)dn >= sizeof(tdir)) continue;

        DIR *tdp = opendir(tdir);
        if (!tdp) continue;
        struct dirent *fe;
        while ((fe = readdir(tdp)) != NULL) {
            if (fe->d_name[0] == '.') continue;
            size_t flen = strlen(fe->d_name);
            bool keep = false;
            if (flen > 4u && strcmp(fe->d_name + flen - 4u, ".bin") == 0 &&
                flen - 4u <= TRIPI_ART_ID_MAX_LEN) {
                char aid[TRIPI_ART_ID_MAX_LEN + 1u];
                memcpy(aid, fe->d_name, flen - 4u);
                aid[flen - 4u] = '\0';
                if (art_find_by_id_locked(store, aid) != NULL) {
                    keep = true;
                }
            }
            if (!keep) {
                char fpath[TRIPI_ART_PATH_MAX];
                int fn = snprintf(fpath, sizeof(fpath), "%s/%s", tdir, fe->d_name);
                if (fn > 0 && (size_t)fn < sizeof(fpath)) {
                    if (unlink(fpath) == 0) store->recovery.orphans_swept++;
                }
            }
        }
        closedir(tdp);
    }
    closedir(dp);
}

static void art_recover_artifacts_on_open(TriPiArtifactStore *store) {
    double now_m = art_now_mono(store);
    int64_t now_w = art_now_wall(store);

    art_sweep_tmp_dir(store->meta_dir, &store->recovery.orphans_swept);

    DIR *dp = opendir(store->meta_dir);
    if (!dp) return;
    struct dirent *de;
    while ((de = readdir(dp)) != NULL) {
        if (de->d_name[0] == '.') continue;
        size_t nlen = strlen(de->d_name);
        if (nlen <= 5u || strcmp(de->d_name + nlen - 5u, ".json") != 0) continue;

        char mpath[TRIPI_ART_PATH_MAX];
        int mn = snprintf(mpath, sizeof(mpath), "%s/%s", store->meta_dir, de->d_name);
        if (mn <= 0 || (size_t)mn >= sizeof(mpath)) continue;

        char jerr[160] = {0};
        TriPiJson *jm = tripi_strict_cfg_parse_file(mpath, ART_META_MAX_BYTES, jerr, sizeof(jerr));
        if (!jm || jm->type != TRIPI_JSON_OBJECT) {
            tripi_json_free(jm);
            (void)unlink(mpath);
            store->recovery.corrupt_skipped++;
            continue;
        }

        uint64_t ver = 0u, size_bytes = 0u, create_seq = 0u;
        int64_t kind_i = 0, created_at = 0, expires_at = 0;
        int64_t img_w = 0, img_h = 0, p_step = 0, p_tot = 0;
        const char *aid = NULL, *purpose_s = NULL, *tid = NULL;
        const char *fname = NULL, *ctype = NULL, *sha_s = NULL;

        const TriPiCfgField fields[] = {
            TRIPI_CFG_U64("version", TRIPI_CFG_FLAG_REQUIRED, &ver, NULL, 1u, TRIPI_ART_FORMAT_VERSION),
            TRIPI_CFG_STR("artifact_id", TRIPI_CFG_FLAG_REQUIRED | TRIPI_CFG_FLAG_NONEMPTY, &aid, NULL, 1u, TRIPI_ART_ID_MAX_LEN),
            TRIPI_CFG_I64("kind", TRIPI_CFG_FLAG_REQUIRED, &kind_i, NULL, 0, 2),
            TRIPI_CFG_STR("purpose", TRIPI_CFG_FLAG_REQUIRED | TRIPI_CFG_FLAG_NONEMPTY, &purpose_s, NULL, 1u, TRIPI_ART_PURPOSE_MAX),
            TRIPI_CFG_STR("tenant_id", TRIPI_CFG_FLAG_REQUIRED | TRIPI_CFG_FLAG_NONEMPTY, &tid, NULL, 1u, TRIPI_AUTH_TENANT_MAX_LEN),
            TRIPI_CFG_STR("filename", TRIPI_CFG_FLAG_REQUIRED, &fname, NULL, 0u, TRIPI_UPLOAD_MAX_FILENAME_LEN),
            TRIPI_CFG_STR("content_type", TRIPI_CFG_FLAG_REQUIRED | TRIPI_CFG_FLAG_NONEMPTY, &ctype, NULL, 1u, TRIPI_UPLOAD_MAX_CONTENT_TYPE_LEN),
            TRIPI_CFG_STR("sha256", TRIPI_CFG_FLAG_REQUIRED | TRIPI_CFG_FLAG_NONEMPTY, &sha_s, NULL, 64u, 64u),
            TRIPI_CFG_U64("size_bytes", TRIPI_CFG_FLAG_REQUIRED, &size_bytes, NULL, 0u, UINT64_MAX),
            TRIPI_CFG_I64("created_at", TRIPI_CFG_FLAG_REQUIRED, &created_at, NULL, 0, INT64_MAX),
            TRIPI_CFG_I64("expires_at", TRIPI_CFG_FLAG_REQUIRED, &expires_at, NULL, 0, INT64_MAX),
            TRIPI_CFG_U64("create_seq", TRIPI_CFG_FLAG_REQUIRED, &create_seq, NULL, 0u, UINT64_MAX),
            TRIPI_CFG_I64("image_width", TRIPI_CFG_FLAG_REQUIRED, &img_w, NULL, 0, 65536),
            TRIPI_CFG_I64("image_height", TRIPI_CFG_FLAG_REQUIRED, &img_h, NULL, 0, 65536),
            TRIPI_CFG_I64("preview_step", TRIPI_CFG_FLAG_REQUIRED, &p_step, NULL, 0, 100000),
            TRIPI_CFG_I64("preview_total_steps", TRIPI_CFG_FLAG_REQUIRED, &p_tot, NULL, 0, 100000),
        };

        TriPiArtifactKind parsed_kind = TRIPI_ARTIFACT_KIND_FILE;
        TriPiArtifactPurpose purpose = TRIPI_ARTIFACT_PURPOSE_NONE;
        char norm_sha[TRIPI_SHA256_HEX];
        bool valid = (tripi_strict_cfg_validate_object(jm, fields, sizeof(fields) / sizeof(fields[0]),
                                                       NULL, jerr, sizeof(jerr)) == 0) &&
                     tripi_artifact_id_valid(aid, &parsed_kind) &&
                     tripi_auth_tenant_id_valid(tid, strlen(tid)) &&
                     (purpose = tripi_artifact_parse_purpose(purpose_s)) != TRIPI_ARTIFACT_PURPOSE_NONE &&
                     tripi_upload_parse_digest(sha_s, strlen(sha_s), NULL, norm_sha) == TRIPI_UPLOAD_OK;

        if (!valid) {
            tripi_json_free(jm);
            (void)unlink(mpath);
            store->recovery.corrupt_skipped++;
            continue;
        }

        char thash[17];
        art_tenant_hash16(tid, thash);
        char dpath[TRIPI_ART_PATH_MAX];
        int dn = snprintf(dpath, sizeof(dpath), "%s/%s/%s.bin", store->data_dir, thash, aid);
        if (dn <= 0 || (size_t)dn >= sizeof(dpath)) {
            tripi_json_free(jm);
            (void)unlink(mpath);
            store->recovery.corrupt_skipped++;
            continue;
        }

        /* Check expiry before restoring */
        if (expires_at > 0 && now_w >= expires_at) {
            tripi_json_free(jm);
            (void)unlink(dpath);
            (void)unlink(mpath);
            store->recovery.expired_on_open++;
            continue;
        }

        /* Verify backing data file exists, is regular (non-symlink), matches size & SHA-256 */
        struct stat sb;
        if (lstat(dpath, &sb) != 0 || S_ISLNK(sb.st_mode) || !S_ISREG(sb.st_mode) ||
            sb.st_size < 0 || (uint64_t)sb.st_size != size_bytes) {
            tripi_json_free(jm);
            (void)unlink(dpath);
            (void)unlink(mpath);
            store->recovery.corrupt_skipped++;
            continue;
        }
        if (store->verify_sha256_on_open) {
            char actual_sha[TRIPI_SHA256_HEX];
            if (tripi_sha256_file_full(dpath, actual_sha) != 0 ||
                !art_ct_eq_str64(actual_sha, norm_sha)) {
                tripi_json_free(jm);
                (void)unlink(dpath);
                (void)unlink(mpath);
                store->recovery.corrupt_skipped++;
                continue;
            }
        }

        ArtEntry *ent = art_alloc_slot_locked(store);
        if (!ent) {
            tripi_json_free(jm);
            break;
        }
        memset(ent, 0, sizeof(*ent));
        ent->in_use = true;
        ent->slot_gen = ++store->next_seq;
        ent->create_seq = create_seq ? create_seq : ent->slot_gen;
        if (create_seq >= store->next_seq) store->next_seq = create_seq + 1u;

        (void)snprintf(ent->info.artifact_id, sizeof(ent->info.artifact_id), "%s", aid);
        ent->info.kind = (TriPiArtifactKind)kind_i;
        ent->info.purpose = purpose;
        (void)snprintf(ent->info.tenant_id, sizeof(ent->info.tenant_id), "%s", tid);
        (void)snprintf(ent->info.filename, sizeof(ent->info.filename), "%s", fname);
        (void)snprintf(ent->info.content_type, sizeof(ent->info.content_type), "%s", ctype);
        memcpy(ent->info.sha256_hex, norm_sha, TRIPI_SHA256_HEX);
        art_format_download_url(store, aid, ent->info.download_url);
        ent->info.size_bytes = size_bytes;
        ent->info.created_at = created_at;
        ent->info.expires_at = expires_at;
        ent->info.created_mono = now_m;
        if (expires_at > 0) {
            double rem = (double)(expires_at - now_w);
            if (rem < 0.0) rem = 0.0;
            ent->info.expires_mono = now_m + rem;
            ent->ttl_sec = rem;
        } else {
            ent->info.expires_mono = 0.0;
            ent->ttl_sec = 0.0;
        }
        ent->info.image_width = (int32_t)img_w;
        ent->info.image_height = (int32_t)img_h;
        ent->info.preview_step = (int32_t)p_step;
        ent->info.preview_total_steps = (int32_t)p_tot;
        (void)snprintf(ent->data_path, sizeof(ent->data_path), "%s", dpath);
        (void)snprintf(ent->meta_path, sizeof(ent->meta_path), "%s", mpath);

        store->global_used_bytes += size_bytes;
        store->live_artifacts++;
        ArtTenantQuota *tq = art_find_or_add_tenant_locked(store, tid, true);
        if (tq) {
            tq->used_bytes += size_bytes;
            tq->live_artifacts++;
        }
        store->recovery.artifacts_recovered++;
        tripi_json_free(jm);
    }
    closedir(dp);

    /* Sweep any orphaned .bin files lacking valid metadata JSON */
    art_sweep_orphan_data_bins(store);
}

static void batch_replay_journal_on_open(TriPiArtifactStore *store, BatchEntry *b) {
    int fd = open(b->journal_path, O_RDWR | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) return;

    struct stat sb;
    if (fstat(fd, &sb) != 0 || sb.st_size <= 0) {
        (void)close(fd);
        return;
    }
    size_t fsz = (size_t)sb.st_size;
    char *buf = (char *)malloc(fsz + 1u);
    if (!buf) {
        (void)close(fd);
        return;
    }
    size_t got = 0u;
    while (got < fsz) {
        ssize_t r = read(fd, buf + got, fsz - got);
        if (r < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (r == 0) break;
        got += (size_t)r;
    }
    buf[got] = '\0';

    size_t pos = 0u;
    size_t last_good_off = 0u;
    bool need_truncate = false;

    while (pos < got) {
        char *nl = (char *)memchr(buf + pos, '\n', got - pos);
        if (!nl) {
            /* Torn final line (no terminating newline -> crash mid-write) */
            need_truncate = true;
            store->recovery.journal_torn_lines_trimmed++;
            break;
        }
        size_t line_len = (size_t)(nl - (buf + pos));
        size_t next_pos = (size_t)((nl - buf) + 1);

        char jerr[128] = {0};
        TriPiJson *jr = tripi_strict_cfg_parse(buf + pos, line_len, ART_JOURNAL_LINE_MAX,
                                               jerr, sizeof(jerr));
        if (!jr || jr->type != TRIPI_JSON_OBJECT) {
            tripi_json_free(jr);
            need_truncate = true;
            store->recovery.journal_torn_lines_trimmed++;
            break;
        }

        uint64_t lidx = 0u, attempts = 0u;
        int64_t http_status = 0;
        const char *cid = NULL, *st_s = NULL, *req_id = NULL;
        const char *resp_s = NULL, *ec = NULL, *em = NULL, *rsha = NULL;
        const TriPiCfgField fields[] = {
            TRIPI_CFG_U64("line_index", TRIPI_CFG_FLAG_REQUIRED, &lidx, NULL, 0u, UINT32_MAX),
            TRIPI_CFG_STR("custom_id", TRIPI_CFG_FLAG_REQUIRED, &cid, NULL, 1u, TRIPI_ART_CUSTOM_ID_MAX),
            TRIPI_CFG_STR("state", TRIPI_CFG_FLAG_REQUIRED, &st_s, NULL, 1u, 32u),
            TRIPI_CFG_U64("attempts", TRIPI_CFG_FLAG_REQUIRED, &attempts, NULL, 0u, 1000u),
            TRIPI_CFG_I64("http_status", TRIPI_CFG_FLAG_REQUIRED, &http_status, NULL, 0, 999),
            TRIPI_CFG_STR("request_id", TRIPI_CFG_FLAG_REQUIRED, &req_id, NULL, 0u, 63u),
            TRIPI_CFG_STR("response_json", TRIPI_CFG_FLAG_REQUIRED, &resp_s, NULL, 0u, ART_JOURNAL_LINE_MAX),
            TRIPI_CFG_STR("error_code", TRIPI_CFG_FLAG_REQUIRED, &ec, NULL, 0u, TRIPI_ART_ERR_CODE_MAX - 1u),
            TRIPI_CFG_STR("error_message", TRIPI_CFG_FLAG_REQUIRED, &em, NULL, 0u, TRIPI_ART_ERR_MSG_MAX - 1u),
            TRIPI_CFG_STR("record_sha256", TRIPI_CFG_FLAG_REQUIRED, &rsha, NULL, 64u, 64u),
        };
        BatchItemState parsed_st = BATCH_ITEM_PENDING;
        bool ok = (tripi_strict_cfg_validate_object(jr, fields, sizeof(fields) / sizeof(fields[0]),
                                                    NULL, jerr, sizeof(jerr)) == 0) &&
                  batch_parse_item_state(st_s, &parsed_st) &&
                  lidx < b->n_items &&
                  strcmp(b->items[lidx].custom_id, cid) == 0;

        if (ok) {
            const TriPiJson *jresp = tripi_json_get(jr, "response_json");
            size_t rlen = (jresp && jresp->type == TRIPI_JSON_STRING) ? jresp->v.str.len : strlen(resp_s);
            char expected_sha[TRIPI_SHA256_HEX];
            batch_journal_record_sha256((uint32_t)lidx, cid, st_s, (uint32_t)attempts,
                                        (int)http_status, req_id, ec, em, resp_s, rlen,
                                        expected_sha);
            if (!art_ct_eq_str64(expected_sha, rsha)) {
                ok = false;
            } else {
                BatchItem *it = &b->items[lidx];
                it->state = (parsed_st == BATCH_ITEM_IN_PROGRESS) ? BATCH_ITEM_PENDING : parsed_st;
                it->attempts = (uint32_t)attempts;
                it->http_status = (int)http_status;
                (void)snprintf(it->request_id, sizeof(it->request_id), "%s", req_id);
                (void)snprintf(it->error_code, sizeof(it->error_code), "%s", ec);
                (void)snprintf(it->error_message, sizeof(it->error_message), "%s", em);
                free(it->response_json);
                it->response_json = NULL;
                it->response_json_len = 0u;
                if (rlen > 0u) {
                    it->response_json = (char *)malloc(rlen + 1u);
                    if (it->response_json) {
                        memcpy(it->response_json, resp_s, rlen);
                        it->response_json[rlen] = '\0';
                        it->response_json_len = rlen;
                    }
                }
            }
        }
        tripi_json_free(jr);

        if (!ok) {
            need_truncate = true;
            store->recovery.journal_torn_lines_trimmed++;
            break;
        }
        last_good_off = next_pos;
        pos = next_pos;
    }

    if (need_truncate) {
        if (ftruncate(fd, (off_t)last_good_off) == 0 && store->sync_on_commit) {
            (void)fsync(fd);
        }
    }
    free(buf);
    (void)close(fd);
}

static int art_read_file_raw(const char *path, size_t max_bytes,
                             uint8_t **out_buf, size_t *out_len) {
    *out_buf = NULL;
    *out_len = 0u;
    int fd = open(path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) return -1;
    struct stat sb;
    if (fstat(fd, &sb) != 0 || !S_ISREG(sb.st_mode) || sb.st_size < 0 ||
        (uint64_t)sb.st_size > max_bytes) {
        (void)close(fd);
        return -1;
    }
    size_t sz = (size_t)sb.st_size;
    uint8_t *buf = (uint8_t *)malloc(sz + 1u);
    if (!buf) {
        (void)close(fd);
        return -1;
    }
    size_t got = 0u;
    while (got < sz) {
        ssize_t r = read(fd, buf + got, sz - got);
        if (r < 0) {
            if (errno == EINTR) continue;
            free(buf);
            (void)close(fd);
            return -1;
        }
        if (r == 0) break;
        got += (size_t)r;
    }
    (void)close(fd);
    if (got != sz) {
        free(buf);
        return -1;
    }
    buf[sz] = '\0';
    *out_buf = buf;
    *out_len = sz;
    return 0;
}

static void art_recover_batches_on_open(TriPiArtifactStore *store) {
    art_sweep_tmp_dir(store->batches_dir, &store->recovery.orphans_swept);

    DIR *dp = opendir(store->batches_dir);
    if (!dp) return;
    struct dirent *de;
    while ((de = readdir(dp)) != NULL) {
        if (de->d_name[0] == '.') continue;
        size_t nlen = strlen(de->d_name);
        if (nlen <= 5u || strcmp(de->d_name + nlen - 5u, ".json") != 0) continue;

        char mpath[TRIPI_ART_PATH_MAX];
        int mn = snprintf(mpath, sizeof(mpath), "%s/%s", store->batches_dir, de->d_name);
        if (mn <= 0 || (size_t)mn >= sizeof(mpath)) continue;

        char jerr[160] = {0};
        TriPiJson *jb = tripi_strict_cfg_parse_file(mpath, ART_META_MAX_BYTES, jerr, sizeof(jerr));
        if (!jb || jb->type != TRIPI_JSON_OBJECT) {
            tripi_json_free(jb);
            store->recovery.corrupt_skipped++;
            continue;
        }

        uint64_t ver = 0u, model_gen = 0u, max_retries = 0u;
        uint64_t tot = 0u, comp = 0u, fail = 0u, canc = 0u, cseq = 0u;
        int64_t created_at = 0, in_prog_at = 0, fin_at = 0, comp_at = 0;
        int64_t fail_at = 0, cancelling_at = 0, canc_at = 0, exp_at = 0;
        const char *bid = NULL, *tid = NULL, *ep = NULL, *cw = NULL;
        const char *in_fid = NULL, *out_fid = NULL, *err_fid = NULL;
        const char *idem = NULL, *in_sha = NULL, *rfp = NULL;
        const char *mid = NULL, *wdig = NULL, *st_s = NULL;
        const char *fcode = NULL, *fmsg = NULL;

        const TriPiCfgField fields[] = {
            TRIPI_CFG_U64("version", TRIPI_CFG_FLAG_REQUIRED, &ver, NULL, 1u, TRIPI_ART_FORMAT_VERSION),
            TRIPI_CFG_STR("batch_id", TRIPI_CFG_FLAG_REQUIRED, &bid, NULL, 1u, TRIPI_ART_ID_MAX_LEN),
            TRIPI_CFG_STR("tenant_id", TRIPI_CFG_FLAG_REQUIRED, &tid, NULL, 1u, TRIPI_AUTH_TENANT_MAX_LEN),
            TRIPI_CFG_STR("endpoint", TRIPI_CFG_FLAG_REQUIRED, &ep, NULL, 1u, TRIPI_ART_ENDPOINT_MAX),
            TRIPI_CFG_STR("completion_window", TRIPI_CFG_FLAG_REQUIRED, &cw, NULL, 1u, 15u),
            TRIPI_CFG_STR("input_file_id", TRIPI_CFG_FLAG_REQUIRED, &in_fid, NULL, 1u, TRIPI_ART_ID_MAX_LEN),
            TRIPI_CFG_STR("output_file_id", TRIPI_CFG_FLAG_REQUIRED, &out_fid, NULL, 0u, TRIPI_ART_ID_MAX_LEN),
            TRIPI_CFG_STR("error_file_id", TRIPI_CFG_FLAG_REQUIRED, &err_fid, NULL, 0u, TRIPI_ART_ID_MAX_LEN),
            TRIPI_CFG_STR("idempotency_key", TRIPI_CFG_FLAG_REQUIRED, &idem, NULL, 0u, TRIPI_ART_IDEMPOTENCY_KEY_MAX),
            TRIPI_CFG_STR("input_sha256", TRIPI_CFG_FLAG_REQUIRED, &in_sha, NULL, 64u, 64u),
            TRIPI_CFG_STR("request_fp", TRIPI_CFG_FLAG_REQUIRED, &rfp, NULL, 64u, 64u),
            TRIPI_CFG_STR("model_id", TRIPI_CFG_FLAG_REQUIRED, &mid, NULL, 1u, TRIPI_ART_MODEL_ID_MAX),
            TRIPI_CFG_U64("model_generation", TRIPI_CFG_FLAG_REQUIRED, &model_gen, NULL, 1u, UINT64_MAX),
            TRIPI_CFG_STR("weights_digest", TRIPI_CFG_FLAG_REQUIRED, &wdig, NULL, 64u, 64u),
            TRIPI_CFG_STR("status", TRIPI_CFG_FLAG_REQUIRED, &st_s, NULL, 1u, 32u),
            TRIPI_CFG_U64("max_retries", TRIPI_CFG_FLAG_REQUIRED, &max_retries, NULL, 0u, TRIPI_ART_HARD_MAX_RETRIES),
            TRIPI_CFG_U64("total_items", TRIPI_CFG_FLAG_REQUIRED, &tot, NULL, 1u, UINT32_MAX),
            TRIPI_CFG_U64("completed_items", TRIPI_CFG_FLAG_REQUIRED, &comp, NULL, 0u, UINT32_MAX),
            TRIPI_CFG_U64("failed_items", TRIPI_CFG_FLAG_REQUIRED, &fail, NULL, 0u, UINT32_MAX),
            TRIPI_CFG_U64("cancelled_items", TRIPI_CFG_FLAG_REQUIRED, &canc, NULL, 0u, UINT32_MAX),
            TRIPI_CFG_U64("create_seq", TRIPI_CFG_FLAG_REQUIRED, &cseq, NULL, 0u, UINT64_MAX),
            TRIPI_CFG_I64("created_at", TRIPI_CFG_FLAG_REQUIRED, &created_at, NULL, 0, INT64_MAX),
            TRIPI_CFG_I64("in_progress_at", TRIPI_CFG_FLAG_REQUIRED, &in_prog_at, NULL, 0, INT64_MAX),
            TRIPI_CFG_I64("finalizing_at", TRIPI_CFG_FLAG_REQUIRED, &fin_at, NULL, 0, INT64_MAX),
            TRIPI_CFG_I64("completed_at", TRIPI_CFG_FLAG_REQUIRED, &comp_at, NULL, 0, INT64_MAX),
            TRIPI_CFG_I64("failed_at", TRIPI_CFG_FLAG_REQUIRED, &fail_at, NULL, 0, INT64_MAX),
            TRIPI_CFG_I64("cancelling_at", TRIPI_CFG_FLAG_REQUIRED, &cancelling_at, NULL, 0, INT64_MAX),
            TRIPI_CFG_I64("cancelled_at", TRIPI_CFG_FLAG_REQUIRED, &canc_at, NULL, 0, INT64_MAX),
            TRIPI_CFG_I64("expires_at", TRIPI_CFG_FLAG_REQUIRED, &exp_at, NULL, 0, INT64_MAX),
            TRIPI_CFG_STR("failure_code", TRIPI_CFG_FLAG_REQUIRED, &fcode, NULL, 0u, TRIPI_ART_ERR_CODE_MAX - 1u),
            TRIPI_CFG_STR("failure_message", TRIPI_CFG_FLAG_REQUIRED, &fmsg, NULL, 0u, TRIPI_ART_ERR_MSG_MAX - 1u),
        };

        TriPiBatchStatus bst = TRIPI_BATCH_STATUS_VALIDATING;
        bool ok = (tripi_strict_cfg_validate_object(jb, fields, sizeof(fields) / sizeof(fields[0]),
                                                    NULL, jerr, sizeof(jerr)) == 0) &&
                  tripi_batch_id_valid(bid) &&
                  tripi_auth_tenant_id_valid(tid, strlen(tid)) &&
                  tripi_batch_endpoint_allowed(ep) &&
                  art_parse_batch_status(st_s, &bst);
        if (!ok) {
            tripi_json_free(jb);
            store->recovery.corrupt_skipped++;
            continue;
        }

        BatchEntry *b = batch_alloc_slot_locked(store);
        if (!b) {
            tripi_json_free(jb);
            break;
        }
        memset(b, 0, sizeof(*b));
        b->in_use = true;
        b->create_seq = cseq ? cseq : ++store->next_seq;
        if (cseq >= store->next_seq) store->next_seq = cseq + 1u;

        (void)snprintf(b->info.batch_id, sizeof(b->info.batch_id), "%s", bid);
        (void)snprintf(b->info.tenant_id, sizeof(b->info.tenant_id), "%s", tid);
        (void)snprintf(b->info.endpoint, sizeof(b->info.endpoint), "%s", ep);
        (void)snprintf(b->info.completion_window, sizeof(b->info.completion_window), "%s", cw);
        (void)snprintf(b->info.input_file_id, sizeof(b->info.input_file_id), "%s", in_fid);
        (void)snprintf(b->info.output_file_id, sizeof(b->info.output_file_id), "%s", out_fid);
        (void)snprintf(b->info.error_file_id, sizeof(b->info.error_file_id), "%s", err_fid);
        (void)snprintf(b->info.idempotency_key, sizeof(b->info.idempotency_key), "%s", idem);
        (void)snprintf(b->input_sha256, sizeof(b->input_sha256), "%s", in_sha);
        (void)snprintf(b->request_fp, sizeof(b->request_fp), "%s", rfp);
        (void)snprintf(b->info.model_binding.model_id, sizeof(b->info.model_binding.model_id), "%s", mid);
        b->info.model_binding.model_generation = model_gen;
        (void)snprintf(b->info.model_binding.weights_digest, sizeof(b->info.model_binding.weights_digest), "%s", wdig);
        b->info.status = bst;
        b->info.sched_priority = TRIPI_SCHED_PRIO_BATCH;
        b->info.max_retries = (uint32_t)max_retries;
        b->info.counts.total = (uint32_t)tot;
        b->info.counts.completed = (uint32_t)comp;
        b->info.counts.failed = (uint32_t)fail;
        b->info.counts.cancelled = (uint32_t)canc;
        b->info.created_at = created_at;
        b->info.in_progress_at = in_prog_at;
        b->info.finalizing_at = fin_at;
        b->info.completed_at = comp_at;
        b->info.failed_at = fail_at;
        b->info.cancelling_at = cancelling_at;
        b->info.cancelled_at = canc_at;
        b->info.expires_at = exp_at;
        (void)snprintf(b->info.failure_code, sizeof(b->info.failure_code), "%s", fcode);
        (void)snprintf(b->info.failure_message, sizeof(b->info.failure_message), "%s", fmsg);
        (void)snprintf(b->manifest_path, sizeof(b->manifest_path), "%s", mpath);
        int jpn = snprintf(b->journal_path, sizeof(b->journal_path), "%.*s/%s.journal",
                           (int)strlen(store->batches_dir), store->batches_dir, bid);
        if (jpn <= 0 || (size_t)jpn >= sizeof(b->journal_path)) {
            b->in_use = false;
            tripi_json_free(jb);
            store->recovery.corrupt_skipped++;
            continue;
        }
        tripi_json_free(jb);

        /* For non-terminal batches, reload input JSONL + replay progress journal + re-pin input file */
        if (!art_batch_status_is_terminal(b->info.status)) {
            ArtEntry *in_art = art_find_by_id_locked(store, b->info.input_file_id);
            if (!in_art || strcmp(in_art->info.tenant_id, b->info.tenant_id) != 0 ||
                !art_ct_eq_str64(in_art->info.sha256_hex, b->input_sha256)) {
                /* Input artifact missing or tampered after crash -> fail batch cleanly */
                b->info.status = TRIPI_BATCH_STATUS_FAILED;
                b->info.failed_at = art_now_wall(store);
                (void)snprintf(b->info.failure_code, sizeof(b->info.failure_code),
                               "input_artifact_unavailable");
                (void)snprintf(b->info.failure_message, sizeof(b->info.failure_message),
                               "batch input file missing or integrity changed during recovery");
                (void)batch_persist_manifest(store, b, ++store->next_seq);
            } else {
                uint8_t *raw = NULL;
                size_t raw_len = 0u;
                char perr[160] = {0};
                if (art_read_file_raw(in_art->data_path, store->max_file_bytes, &raw, &raw_len) == 0 &&
                    art_parse_batch_jsonl(raw, raw_len, b->info.endpoint,
                                          b->info.model_binding.model_id,
                                          store->max_batch_items, store->max_jsonl_line_bytes,
                                          &b->items, &b->n_items, perr, sizeof(perr)) == TRIPI_ART_OK &&
                    b->n_items == b->info.counts.total) {
                    free(raw);
                    in_art->info.active_batch_pins++;
                    b->input_pinned = true;
                    batch_replay_journal_on_open(store, b);
                    if (b->info.status == TRIPI_BATCH_STATUS_CANCELLING) {
                        for (uint32_t k = 0u; k < b->n_items; k++) {
                            if (b->items[k].state == BATCH_ITEM_PENDING) {
                                b->items[k].state = BATCH_ITEM_CANCELLED;
                                (void)batch_append_journal(store, b->journal_path, &b->items[k]);
                            }
                        }
                    }
                    batch_recount_locked(b);
                } else {
                    free(raw);
                    batch_items_free(b->items, b->n_items);
                    b->items = NULL;
                    b->n_items = 0u;
                    b->info.status = TRIPI_BATCH_STATUS_FAILED;
                    b->info.failed_at = art_now_wall(store);
                    (void)snprintf(b->info.failure_code, sizeof(b->info.failure_code),
                                   "input_recovery_failed");
                    (void)snprintf(b->info.failure_message, sizeof(b->info.failure_message),
                                   "failed reloading batch input JSONL on restart");
                    (void)batch_persist_manifest(store, b, ++store->next_seq);
                }
            }
        }
        store->live_batches++;
        store->recovery.batches_recovered++;
    }
    closedir(dp);
}

/* Immutable snapshot of settled batch items taken under store->mu so JSON
 * parsing and up-to-128 MiB output JSONL assembly run strictly OFF-MUTEX. */
typedef struct {
    uint32_t       line_index;
    BatchItemState state;
    int            http_status;
    char           custom_id[TRIPI_ART_CUSTOM_ID_MAX + 1u];
    char           request_id[64];
    char          *response_json;
    size_t         response_json_len;
    char           error_code[TRIPI_ART_ERR_CODE_MAX];
    char           error_message[TRIPI_ART_ERR_MSG_MAX];
} BatchItemSnap;

typedef struct {
    char             batch_id[TRIPI_ART_ID_MAX_LEN + 1u];
    char             tenant_id[TRIPI_AUTH_TENANT_MAX_LEN + 1u];
    TriPiBatchStatus target_status;
    BatchItemSnap   *items;
    uint32_t         n_items;
} BatchFinalizeSnapshot;

/* Assembled output/error JSONL buffers ready for artifact publication. */
typedef struct {
    char             batch_id[TRIPI_ART_ID_MAX_LEN + 1u];
    char             tenant_id[TRIPI_AUTH_TENANT_MAX_LEN + 1u];
    TriPiBatchStatus target_status;
    char            *out_jsonl;
    size_t           out_jsonl_len;
    char            *err_jsonl;
    size_t           err_jsonl_len;
} BatchFinalizePayload;

static void batch_finalize_snapshot_free(BatchFinalizeSnapshot *snap);
static TriPiArtError batch_snapshot_outputs_locked(const BatchEntry *b,
                                                   TriPiBatchStatus target_status,
                                                   BatchFinalizeSnapshot *out_snap);
static TriPiArtError batch_finalize_off_mutex(TriPiArtifactStore *store,
                                              BatchFinalizeSnapshot *snap,
                                              TriPiBatchInfo *out_info,
                                              char *err_buf, size_t err_cap);

static TriPiBatchStatus batch_target_terminal_status(const BatchEntry *b) {
    if (b->info.failure_code[0] != '\0') return TRIPI_BATCH_STATUS_FAILED;
    if (b->info.status == TRIPI_BATCH_STATUS_CANCELLING || b->info.counts.cancelled > 0u) {
        return TRIPI_BATCH_STATUS_CANCELLED;
    }
    return TRIPI_BATCH_STATUS_COMPLETED;
}

/* Complete finalization for any recovered non-terminal batch whose items are all settled
 * (e.g. crash after journaling final item or crash while CANCELLING/FINALIZING). */
static void art_finalize_settled_batches_on_open(TriPiArtifactStore *store) {
    for (size_t i = 0u; i < store->batches_cap; i++) {
        BatchFinalizeSnapshot snap;
        memset(&snap, 0, sizeof(snap));
        bool do_fin = false;

        pthread_mutex_lock(&store->mu);
        if (i < store->batches_cap) {
            BatchEntry *b = &store->batches[i];
            if (b->in_use && !art_batch_status_is_terminal(b->info.status) &&
                b->info.counts.pending == 0u && b->info.counts.in_progress == 0u &&
                !b->finalizing_started) {
                TriPiBatchStatus target = batch_target_terminal_status(b);
                if (batch_snapshot_outputs_locked(b, target, &snap) == TRIPI_ART_OK) {
                    b->finalizing_started = true;
                    if (b->info.finalizing_at == 0) b->info.finalizing_at = art_now_wall(store);
                    do_fin = true;
                }
            }
        }
        pthread_mutex_unlock(&store->mu);

        if (do_fin) {
            (void)batch_finalize_off_mutex(store, &snap, NULL, NULL, 0u);
        }
    }
}

/* ============================================================================
 * Store Open / Close / Sweep / Stats
 * ============================================================================ */

TriPiArtifactStore *tripi_artifact_store_open(const TriPiArtifactStoreConfig *cfg,
                                              TriPiArtError *out_err,
                                              char *err_buf, size_t err_cap) {
    if (out_err) *out_err = TRIPI_ART_OK;
    if (!cfg || !cfg->artifact_dir || cfg->artifact_dir[0] == '\0') {
        if (out_err) *out_err = TRIPI_ART_ERR_INVALID_ARG;
        art_set_err(err_buf, err_cap, "artifact_dir is required");
        return NULL;
    }
    size_t rlen = strlen(cfg->artifact_dir);
    if (rlen > TRIPI_ART_PATH_MAX - 160u) {
        if (out_err) *out_err = TRIPI_ART_ERR_INVALID_ARG;
        art_set_err(err_buf, err_cap, "artifact_dir path too long");
        return NULL;
    }
    if (cfg->model_blobs_dir && cfg->model_blobs_dir[0] != '\0' &&
        art_paths_overlap(cfg->artifact_dir, cfg->model_blobs_dir)) {
        if (out_err) *out_err = TRIPI_ART_ERR_INVALID_ARG;
        art_set_err(err_buf, err_cap,
                    "artifact_dir must be strictly distinct from model_blobs_dir");
        return NULL;
    }

    TriPiArtifactStore *store = (TriPiArtifactStore *)calloc(1u, sizeof(*store));
    if (!store) {
        if (out_err) *out_err = TRIPI_ART_ERR_OOM;
        art_set_err(err_buf, err_cap, "out of memory allocating artifact store");
        return NULL;
    }
    if (pthread_mutex_init(&store->mu, NULL) != 0) {
        free(store);
        if (out_err) *out_err = TRIPI_ART_ERR_OOM;
        art_set_err(err_buf, err_cap, "failed initializing artifact store mutex");
        return NULL;
    }

    memcpy(store->artifact_dir, cfg->artifact_dir, rlen + 1u);
    int n0 = snprintf(store->upload_root, sizeof(store->upload_root), "%.*s/uploads", (int)rlen, store->artifact_dir);
    int n1 = snprintf(store->data_dir, sizeof(store->data_dir), "%.*s/data", (int)rlen, store->artifact_dir);
    int n2 = snprintf(store->meta_dir, sizeof(store->meta_dir), "%.*s/meta", (int)rlen, store->artifact_dir);
    int n3 = snprintf(store->batches_dir, sizeof(store->batches_dir), "%.*s/batches", (int)rlen, store->artifact_dir);
    if (n0 <= 0 || (size_t)n0 >= sizeof(store->upload_root) ||
        n1 <= 0 || (size_t)n1 >= sizeof(store->data_dir) ||
        n2 <= 0 || (size_t)n2 >= sizeof(store->meta_dir) ||
        n3 <= 0 || (size_t)n3 >= sizeof(store->batches_dir)) {
        pthread_mutex_destroy(&store->mu);
        free(store);
        if (out_err) *out_err = TRIPI_ART_ERR_INVALID_ARG;
        art_set_err(err_buf, err_cap, "artifact storage path overflow");
        return NULL;
    }

    const char *upref = (cfg->url_prefix && cfg->url_prefix[0]) ? cfg->url_prefix : TRIPI_ART_DEFAULT_URL_PREFIX;
    (void)snprintf(store->url_prefix, sizeof(store->url_prefix), "%s", upref);
    size_t ulen = strlen(store->url_prefix);
    while (ulen > 1u && store->url_prefix[ulen - 1u] == '/') store->url_prefix[--ulen] = '\0';

    store->max_file_bytes          = cfg->max_file_bytes ? cfg->max_file_bytes : TRIPI_ART_DEFAULT_MAX_FILE_BYTES;
    store->per_tenant_quota_bytes  = cfg->per_tenant_quota_bytes ? cfg->per_tenant_quota_bytes : TRIPI_ART_DEFAULT_TENANT_QUOTA_BYTES;
    store->global_quota_bytes      = cfg->global_quota_bytes ? cfg->global_quota_bytes : TRIPI_ART_DEFAULT_GLOBAL_QUOTA_BYTES;
    store->min_free_disk_bytes     = cfg->min_free_disk_bytes;
    store->default_file_ttl_sec    = cfg->default_file_ttl_sec >= 0.0 ? cfg->default_file_ttl_sec : TRIPI_ART_DEFAULT_FILE_TTL_SEC;
    store->default_image_ttl_sec   = cfg->default_image_ttl_sec >= 0.0 ? cfg->default_image_ttl_sec : TRIPI_ART_DEFAULT_IMAGE_TTL_SEC;
    store->default_preview_ttl_sec = cfg->default_preview_ttl_sec >= 0.0 ? cfg->default_preview_ttl_sec : TRIPI_ART_DEFAULT_PREVIEW_TTL_SEC;
    store->upload_deadline_ms      = cfg->upload_deadline_ms ? cfg->upload_deadline_ms : TRIPI_UPLOAD_DEFAULT_DEADLINE_MS;
    store->max_artifacts           = cfg->max_artifacts ? cfg->max_artifacts : TRIPI_ART_DEFAULT_MAX_ARTIFACTS;
    store->max_batches             = cfg->max_batches ? cfg->max_batches : TRIPI_ART_DEFAULT_MAX_BATCHES;
    store->max_batch_items         = cfg->max_batch_items ? cfg->max_batch_items : TRIPI_ART_DEFAULT_MAX_BATCH_ITEMS;
    store->max_jsonl_line_bytes    = cfg->max_jsonl_line_bytes ? cfg->max_jsonl_line_bytes : TRIPI_ART_DEFAULT_MAX_LINE_BYTES;
    store->default_max_retries     = cfg->default_max_retries <= TRIPI_ART_HARD_MAX_RETRIES
                                   ? cfg->default_max_retries : TRIPI_ART_HARD_MAX_RETRIES;
    store->allow_unscoped_local    = cfg->allow_unscoped_local;
    store->cross_tenant_returns_404 = cfg->cross_tenant_returns_404;
    store->sync_on_commit          = cfg->sync_on_commit;
    store->verify_sha256_on_open   = cfg->verify_sha256_on_open;
    store->hooks                   = cfg->hooks;
    store->next_seq                = 1u;

    /* Create dedicated artifact directories (refusing symlinks) */
    if (art_ensure_dir(store->artifact_dir) != 0 ||
        art_ensure_dir(store->data_dir) != 0 ||
        art_ensure_dir(store->meta_dir) != 0 ||
        art_ensure_dir(store->batches_dir) != 0) {
        int saved = errno;
        pthread_mutex_destroy(&store->mu);
        free(store);
        if (out_err) *out_err = TRIPI_ART_ERR_IO;
        art_set_err(err_buf, err_cap, "failed creating artifact directories: %s", strerror(saved));
        return NULL;
    }

    /* Configure internal H7 TriPiUploadStore strictly for PRIVATE_ARTIFACT only. */
    TriPiUploadConfig ucfg;
    tripi_upload_config_default(&ucfg, store->upload_root);
    ucfg.global_quota_bytes     = store->global_quota_bytes;
    ucfg.min_free_disk_bytes    = store->min_free_disk_bytes;
    ucfg.max_concurrent_uploads = cfg->max_concurrent_uploads ? cfg->max_concurrent_uploads
                                                              : TRIPI_UPLOAD_MAX_CONCURRENT_DEFAULT;
    ucfg.max_objects            = store->max_artifacts;
    ucfg.admin_enabled          = false; /* Explicitly disable MODEL_BLOB mutations */
    ucfg.sync_on_commit         = store->sync_on_commit;

    /* Zero out MODEL_BLOB namespace inside artifact store so blobs can NEVER enter here. */
    ucfg.ns_policy[TRIPI_UPLOAD_NS_MODEL_BLOB].max_object_bytes = 0u;
    ucfg.ns_policy[TRIPI_UPLOAD_NS_MODEL_BLOB].quota_bytes      = 0u;

    ucfg.ns_policy[TRIPI_UPLOAD_NS_PRIVATE_ARTIFACT].max_object_bytes       = store->max_file_bytes;
    ucfg.ns_policy[TRIPI_UPLOAD_NS_PRIVATE_ARTIFACT].quota_bytes            = store->global_quota_bytes;
    ucfg.ns_policy[TRIPI_UPLOAD_NS_PRIVATE_ARTIFACT].per_tenant_quota_bytes = store->per_tenant_quota_bytes;
    ucfg.ns_policy[TRIPI_UPLOAD_NS_PRIVATE_ARTIFACT].ttl_sec                = 0.0; /* Managed with refcount pinning here */
    ucfg.ns_policy[TRIPI_UPLOAD_NS_PRIVATE_ARTIFACT].default_deadline_ms    = store->upload_deadline_ms;
    ucfg.ns_policy[TRIPI_UPLOAD_NS_PRIVATE_ARTIFACT].allow_unscoped_local   = store->allow_unscoped_local;

    ucfg.hooks.clock_fn     = store->hooks.mono_clock_fn;
    ucfg.hooks.disk_free_fn = store->hooks.disk_free_fn;
    ucfg.hooks.on_flush_fn  = store->hooks.on_flush_fn;
    ucfg.hooks.ctx          = store->hooks.ctx;

    TriPiUploadError uerr = TRIPI_UPLOAD_OK;
    store->upload_store = tripi_upload_store_create(&ucfg, &uerr, err_buf, err_cap);
    if (!store->upload_store) {
        pthread_mutex_destroy(&store->mu);
        free(store);
        if (out_err) *out_err = art_map_upload_err(uerr);
        return NULL;
    }

    /* Sweep orphaned H7 .part files from prior crash */
    TriPiUploadSweepStats usw;
    memset(&usw, 0, sizeof(usw));
    (void)tripi_upload_sweep_orphans(store->upload_store, &usw);
    store->recovery.orphans_swept += usw.orphans_removed;

    /* Crash recovery: restore persisted artifacts & batches */
    art_recover_artifacts_on_open(store);
    art_recover_batches_on_open(store);

    /* Finalize any recovered non-terminal batch whose items all settled before crash */
    art_finalize_settled_batches_on_open(store);

    return store;
}

void tripi_artifact_store_close(TriPiArtifactStore *store) {
    if (!store) return;
    if (store->batches) {
        for (size_t i = 0u; i < store->batches_cap; i++) {
            if (store->batches[i].in_use) {
                batch_items_free(store->batches[i].items, store->batches[i].n_items);
            }
        }
        free(store->batches);
    }
    free(store->artifacts);
    tripi_upload_store_destroy(store->upload_store);
    pthread_mutex_destroy(&store->mu);
    free(store);
}

TriPiArtError tripi_artifact_sweep_expired(TriPiArtifactStore *store,
                                           TriPiArtifactSweepStats *out_stats) {
    if (!store) return TRIPI_ART_ERR_INVALID_ARG;
    TriPiArtifactSweepStats st;
    memset(&st, 0, sizeof(st));
    double now_m = art_now_mono(store);

    char unlinks_data[64][TRIPI_ART_PATH_MAX];
    char unlinks_meta[64][TRIPI_ART_PATH_MAX];

    for (;;) {
        size_t n_unlink = 0u;
        pthread_mutex_lock(&store->mu);
        for (size_t i = 0u; i < store->artifacts_cap && n_unlink < 64u; i++) {
            ArtEntry *ent = &store->artifacts[i];
            if (!ent->in_use) continue;
            if (!art_entry_is_expired_now(ent, now_m)) continue;

            if (ent->info.active_readers > 0u || ent->info.active_batch_pins > 0u) {
                /* Active download or live batch holds pin: mark expired (block new readers)
                 * and NEVER unlink until final reader/pin releases! */
                if (!ent->marked_expired) {
                    art_mark_inactive_locked(store, ent, true, false);
                }
                st.expired_deferred++;
                continue;
            }

            bool was_exp = false;
            if (art_try_reclaim_locked(store, ent, now_m,
                                       unlinks_data[n_unlink], unlinks_meta[n_unlink],
                                       &was_exp)) {
                n_unlink++;
                st.expired_reclaimed++;
            }
        }
        pthread_mutex_unlock(&store->mu);

        for (size_t i = 0u; i < n_unlink; i++) {
            if (unlinks_data[i][0] != '\0') (void)unlink(unlinks_data[i]);
            if (unlinks_meta[i][0] != '\0') (void)unlink(unlinks_meta[i]);
        }
        if (n_unlink < 64u) break;
    }

    if (out_stats) *out_stats = st;
    return TRIPI_ART_OK;
}

void tripi_artifact_store_get_stats(TriPiArtifactStore *store, TriPiArtifactStoreStats *out) {
    if (!store || !out) return;
    memset(out, 0, sizeof(*out));
    pthread_mutex_lock(&store->mu);
    out->global_quota_bytes        = store->global_quota_bytes;
    out->global_used_bytes         = store->global_used_bytes;
    out->global_reserved_bytes     = store->global_reserved_bytes;
    out->live_artifacts            = store->live_artifacts;
    out->pending_reclaim_artifacts = store->pending_reclaim_artifacts;
    out->active_readers_total      = store->active_readers_total;
    out->live_batches              = store->live_batches;
    out->total_uploads             = store->total_uploads;
    out->total_downloads           = store->total_downloads;
    out->total_deletes             = store->total_deletes;
    out->total_expired_reclaimed   = store->total_expired_reclaimed;
    out->total_cross_tenant_denied = store->total_cross_tenant_denied;
    out->recovery                  = store->recovery;
    pthread_mutex_unlock(&store->mu);
}

int tripi_artifact_store_get_tenant_usage(TriPiArtifactStore *store, const char *tenant_id,
                                          uint64_t *out_used, uint64_t *out_reserved,
                                          uint32_t *out_artifacts) {
    if (!store || !tenant_id || tenant_id[0] == '\0') return -1;
    pthread_mutex_lock(&store->mu);
    ArtTenantQuota *tq = art_find_or_add_tenant_locked(store, tenant_id, false);
    if (!tq) {
        pthread_mutex_unlock(&store->mu);
        if (out_used) *out_used = 0u;
        if (out_reserved) *out_reserved = 0u;
        if (out_artifacts) *out_artifacts = 0u;
        return -1;
    }
    if (out_used) *out_used = tq->used_bytes;
    if (out_reserved) *out_reserved = tq->reserved_bytes;
    if (out_artifacts) *out_artifacts = tq->live_artifacts;
    pthread_mutex_unlock(&store->mu);
    return 0;
}

/* ============================================================================
 * /v1/files Streaming Upload via H7 (Begin / Write / Chunked / Commit / Abort)
 * ============================================================================ */

static TriPiArtError art_upload_begin_internal(TriPiArtifactStore *store,
                                               const TriPiArtifactUploadReq *req,
                                               TriPiArtifactKind kind,
                                               int32_t img_w, int32_t img_h,
                                               int32_t preview_step, int32_t preview_total,
                                               TriPiArtifactUpload **out_upload,
                                               char *err_buf, size_t err_cap) {
    if (out_upload) *out_upload = NULL;
    if (!store || !req || !out_upload) {
        art_set_err(err_buf, err_cap, "invalid upload arguments");
        return TRIPI_ART_ERR_INVALID_ARG;
    }

    /* 1. Authenticate & resolve authoritative tenant_id */
    char tenant[TRIPI_AUTH_TENANT_MAX_LEN + 1u];
    TriPiArtError aerr = art_check_principal(store, req->principal,
                                             tenant, sizeof(tenant), err_buf, err_cap);
    if (aerr != TRIPI_ART_OK) return aerr;

    /* 2. Validate purpose + MIME allowlist */
    if (req->purpose == TRIPI_ARTIFACT_PURPOSE_NONE ||
        strcmp(tripi_artifact_purpose_str(req->purpose), "unknown") == 0) {
        art_set_err(err_buf, err_cap, "invalid or unsupported artifact purpose");
        return TRIPI_ART_ERR_INVALID_ARG;
    }
    char norm_mime[64];
    if (!tripi_artifact_mime_allowed(req->purpose, req->content_type,
                                     norm_mime, sizeof(norm_mime))) {
        art_set_err(err_buf, err_cap,
                    "content_type '%s' is not allowed for purpose '%s'",
                    req->content_type ? req->content_type : "",
                    tripi_artifact_purpose_str(req->purpose));
        return TRIPI_ART_ERR_UNSUPPORTED_MEDIA;
    }

    /* 3. Validate client filename metadata (NEVER used as filesystem path) */
    char clean_fname[TRIPI_UPLOAD_MAX_FILENAME_LEN + 1u];
    if (!req->filename ||
        tripi_upload_validate_filename(req->filename, strlen(req->filename),
                                       clean_fname, sizeof(clean_fname)) != TRIPI_UPLOAD_OK) {
        art_set_err(err_buf, err_cap, "invalid client filename metadata");
        return TRIPI_ART_ERR_INVALID_ARG;
    }

    /* 4. Declared size ceiling check */
    bool has_exp_size = (req->framing == TRIPI_UPLOAD_FRAMING_FIXED) || req->has_expected_size;
    if (has_exp_size && req->declared_size > store->max_file_bytes) {
        art_set_err(err_buf, err_cap,
                    "declared size %" PRIu64 " exceeds max_file_bytes %" PRIu64,
                    req->declared_size, store->max_file_bytes);
        return TRIPI_ART_ERR_TOO_LARGE;
    }

    /* 5. Reserve quota against durable + in-flight ledger BEFORE opening H7 session */
    uint64_t init_reserve = has_exp_size ? req->declared_size : 0u;
    pthread_mutex_lock(&store->mu);
    if (store->live_artifacts + store->pending_reclaim_artifacts >= store->max_artifacts) {
        pthread_mutex_unlock(&store->mu);
        art_set_err(err_buf, err_cap, "artifact catalog capacity exhausted");
        return TRIPI_ART_ERR_QUOTA_EXCEEDED;
    }
    if (init_reserve > 0u) {
        TriPiArtError qerr = art_reserve_quota_locked(store, tenant, init_reserve);
        if (qerr != TRIPI_ART_OK) {
            pthread_mutex_unlock(&store->mu);
            art_set_err(err_buf, err_cap, "artifact byte quota exceeded");
            return qerr;
        }
    } else {
        /* Even for unknown-length chunked upload, verify >0 quota headroom remains */
        uint64_t cur_g = store->global_used_bytes + store->global_reserved_bytes;
        ArtTenantQuota *tq = art_find_or_add_tenant_locked(store, tenant, true);
        uint64_t tlim = store->per_tenant_quota_bytes ? store->per_tenant_quota_bytes : store->global_quota_bytes;
        uint64_t cur_t = tq ? (tq->used_bytes + tq->reserved_bytes) : tlim;
        if (!tq || cur_g >= store->global_quota_bytes || cur_t >= tlim) {
            pthread_mutex_unlock(&store->mu);
            art_set_err(err_buf, err_cap, "artifact byte quota exhausted");
            return TRIPI_ART_ERR_QUOTA_EXCEEDED;
        }
    }
    ArtTenantQuota *tq_act = art_find_or_add_tenant_locked(store, tenant, false);
    if (tq_act) tq_act->active_uploads++;
    pthread_mutex_unlock(&store->mu);

    /* 6. Start underlying H7 streaming upload session */
    TriPiUploadRequest h7_req;
    memset(&h7_req, 0, sizeof(h7_req));
    h7_req.ns                = TRIPI_UPLOAD_NS_PRIVATE_ARTIFACT;
    h7_req.framing           = req->framing;
    h7_req.principal         = req->principal;
    h7_req.declared_size     = req->declared_size;
    h7_req.has_expected_size = req->has_expected_size;
    h7_req.expected_sha256   = req->expected_sha256;
    h7_req.client_filename   = clean_fname;
    h7_req.content_type      = norm_mime;
    h7_req.deadline_ms       = req->deadline_ms ? req->deadline_ms : store->upload_deadline_ms;

    TriPiUploadSession *h7_sess = NULL;
    TriPiUploadError uerr = tripi_upload_begin(store->upload_store, &h7_req,
                                               &h7_sess, err_buf, err_cap);
    if (uerr != TRIPI_UPLOAD_OK) {
        pthread_mutex_lock(&store->mu);
        art_release_reserved_locked(store, tenant, init_reserve, true);
        pthread_mutex_unlock(&store->mu);
        return art_map_upload_err(uerr);
    }

    TriPiArtifactUpload *up = (TriPiArtifactUpload *)calloc(1u, sizeof(*up));
    if (!up) {
        tripi_upload_session_destroy(h7_sess);
        pthread_mutex_lock(&store->mu);
        art_release_reserved_locked(store, tenant, init_reserve, true);
        pthread_mutex_unlock(&store->mu);
        art_set_err(err_buf, err_cap, "out of memory allocating artifact upload handle");
        return TRIPI_ART_ERR_OOM;
    }

    up->store               = store;
    up->h7_sess             = h7_sess;
    up->principal           = *req->principal;
    (void)snprintf(up->tenant_id, sizeof(up->tenant_id), "%s", tenant);
    up->kind                = kind;
    up->purpose             = req->purpose;
    (void)snprintf(up->filename, sizeof(up->filename), "%s", clean_fname);
    (void)snprintf(up->content_type, sizeof(up->content_type), "%s", norm_mime);
    if (req->ttl_sec_override > 0.0) {
        up->ttl_sec = req->ttl_sec_override;
    } else if (kind == TRIPI_ARTIFACT_KIND_IMAGE) {
        up->ttl_sec = store->default_image_ttl_sec;
    } else if (kind == TRIPI_ARTIFACT_KIND_IMAGE_PREVIEW) {
        up->ttl_sec = store->default_preview_ttl_sec;
    } else {
        up->ttl_sec = store->default_file_ttl_sec;
    }
    up->image_width         = img_w;
    up->image_height        = img_h;
    up->preview_step        = preview_step;
    up->preview_total_steps = preview_total;
    up->reserved_bytes      = init_reserve;
    up->quota_held          = true;
    up->active              = true;

    *out_upload = up;
    return TRIPI_ART_OK;
}

TriPiArtError tripi_artifact_upload_begin(TriPiArtifactStore *store,
                                          const TriPiArtifactUploadReq *req,
                                          TriPiArtifactUpload **out_upload,
                                          char *err_buf, size_t err_cap) {
    return art_upload_begin_internal(store, req, TRIPI_ARTIFACT_KIND_FILE,
                                     0, 0, 0, 0, out_upload, err_buf, err_cap);
}

static void art_upload_fail_cleanup(TriPiArtifactUpload *up) {
    if (!up) return;
    if (up->h7_sess) {
        tripi_upload_abort(up->h7_sess);
    }
    if (up->quota_held && up->store) {
        pthread_mutex_lock(&up->store->mu);
        art_release_reserved_locked(up->store, up->tenant_id, up->reserved_bytes, true);
        pthread_mutex_unlock(&up->store->mu);
        up->reserved_bytes = 0u;
        up->quota_held = false;
    }
    up->active = false;
}

static TriPiArtError art_upload_ensure_reserved(TriPiArtifactUpload *up, uint64_t target_bytes,
                                                char *err_buf, size_t err_cap) {
    if (target_bytes <= up->reserved_bytes) return TRIPI_ART_OK;
    uint64_t delta = target_bytes - up->reserved_bytes;
    pthread_mutex_lock(&up->store->mu);
    TriPiArtError qerr = art_reserve_quota_locked(up->store, up->tenant_id, delta);
    pthread_mutex_unlock(&up->store->mu);
    if (qerr != TRIPI_ART_OK) {
        art_set_err(err_buf, err_cap, "artifact byte quota exceeded during streaming upload");
        art_upload_fail_cleanup(up);
        return qerr;
    }
    up->reserved_bytes += delta;
    return TRIPI_ART_OK;
}

TriPiArtError tripi_artifact_upload_write(TriPiArtifactUpload *up,
                                          const void *data, size_t len,
                                          char *err_buf, size_t err_cap) {
    if (!up || (len > 0u && !data)) {
        art_set_err(err_buf, err_cap, "invalid upload write arguments");
        return TRIPI_ART_ERR_INVALID_ARG;
    }
    if (!up->active) {
        art_set_err(err_buf, err_cap, "upload session is not active");
        return TRIPI_ART_ERR_CONFLICT;
    }

    uint64_t cur = tripi_upload_session_received_bytes(up->h7_sess);
    uint64_t next = 0u;
    if (!art_u64_add(cur, (uint64_t)len, &next) || next > up->store->max_file_bytes) {
        art_set_err(err_buf, err_cap, "upload exceeds max_file_bytes");
        art_upload_fail_cleanup(up);
        return TRIPI_ART_ERR_TOO_LARGE;
    }
    TriPiArtError qerr = art_upload_ensure_reserved(up, next, err_buf, err_cap);
    if (qerr != TRIPI_ART_OK) return qerr;

    TriPiUploadError uerr = tripi_upload_write_chunk(up->h7_sess, data, len, err_buf, err_cap);
    if (uerr != TRIPI_UPLOAD_OK) {
        art_upload_fail_cleanup(up);
        return art_map_upload_err(uerr);
    }
    return TRIPI_ART_OK;
}

TriPiUploadChunkResult tripi_artifact_upload_feed_chunked(TriPiArtifactUpload *up,
                                                          const uint8_t *wire, size_t len,
                                                          size_t *out_consumed,
                                                          TriPiArtError *out_err,
                                                          char *err_buf, size_t err_cap) {
    if (out_consumed) *out_consumed = 0u;
    if (out_err) *out_err = TRIPI_ART_OK;
    if (!up || (len > 0u && !wire)) {
        if (out_err) *out_err = TRIPI_ART_ERR_INVALID_ARG;
        art_set_err(err_buf, err_cap, "invalid chunked feed arguments");
        return TRIPI_UPLOAD_CHUNK_ERROR;
    }
    if (!up->active) {
        if (out_err) *out_err = TRIPI_ART_ERR_CONFLICT;
        art_set_err(err_buf, err_cap, "upload session is not active");
        return TRIPI_UPLOAD_CHUNK_ERROR;
    }

    /* Feed in bounded <=64 KiB slices so durable quota is enforced promptly. */
    size_t total_consumed = 0u;
    while (total_consumed < len || (len == 0u && total_consumed == 0u)) {
        size_t slice = len - total_consumed;
        if (slice > TRIPI_UPLOAD_WRITE_BUF_BYTES) slice = TRIPI_UPLOAD_WRITE_BUF_BYTES;

        size_t consumed = 0u;
        TriPiUploadError uerr = TRIPI_UPLOAD_OK;
        TriPiUploadChunkResult cres = tripi_upload_feed_chunked(
            up->h7_sess, wire + total_consumed, slice, &consumed, &uerr, err_buf, err_cap);
        total_consumed += consumed;

        if (cres == TRIPI_UPLOAD_CHUNK_ERROR) {
            art_upload_fail_cleanup(up);
            if (out_consumed) *out_consumed = total_consumed;
            if (out_err) *out_err = art_map_upload_err(uerr);
            return TRIPI_UPLOAD_CHUNK_ERROR;
        }

        uint64_t recvd = tripi_upload_session_received_bytes(up->h7_sess);
        TriPiArtError qerr = art_upload_ensure_reserved(up, recvd, err_buf, err_cap);
        if (qerr != TRIPI_ART_OK) {
            if (out_consumed) *out_consumed = total_consumed;
            if (out_err) *out_err = qerr;
            return TRIPI_UPLOAD_CHUNK_ERROR;
        }

        if (cres == TRIPI_UPLOAD_CHUNK_COMPLETE) {
            if (out_consumed) *out_consumed = total_consumed;
            return TRIPI_UPLOAD_CHUNK_COMPLETE;
        }
        if (len == 0u || consumed == 0u) break;
    }

    if (out_consumed) *out_consumed = total_consumed;
    return TRIPI_UPLOAD_CHUNK_NEED_DATA;
}

TriPiArtError tripi_artifact_upload_commit(TriPiArtifactUpload *up,
                                           TriPiArtifactInfo *out_info,
                                           char *err_buf, size_t err_cap) {
    if (!up || !up->store) {
        art_set_err(err_buf, err_cap, "invalid upload commit handle");
        return TRIPI_ART_ERR_INVALID_ARG;
    }
    if (!up->active) {
        art_set_err(err_buf, err_cap, "upload session is not active");
        return TRIPI_ART_ERR_CONFLICT;
    }
    TriPiArtifactStore *store = up->store;

    /* 1. Commit through H7 (flushes 64 KiB buf, fsyncs, verifies length & SHA-256, renames). */
    TriPiUploadObject h7_obj;
    memset(&h7_obj, 0, sizeof(h7_obj));
    TriPiUploadError uerr = tripi_upload_commit(up->h7_sess, &h7_obj, err_buf, err_cap);
    if (uerr != TRIPI_UPLOAD_OK) {
        art_upload_fail_cleanup(up);
        return art_map_upload_err(uerr);
    }

    /* Reconcile final reserved bytes in case chunked size changed cleanly */
    if (h7_obj.size_bytes > up->reserved_bytes) {
        TriPiArtError qerr = art_upload_ensure_reserved(up, h7_obj.size_bytes, err_buf, err_cap);
        if (qerr != TRIPI_ART_OK) {
            (void)tripi_upload_delete_object(store->upload_store, TRIPI_UPLOAD_NS_PRIVATE_ARTIFACT,
                                             &up->principal, h7_obj.object_id, NULL, 0u);
            if (h7_obj.final_path[0] != '\0') (void)unlink(h7_obj.final_path);
            art_upload_fail_cleanup(up);
            return qerr;
        }
    }

    /* 2. Generate cryptographically random opaque ID (file-<hex> or img-<hex>).
     *    Fail hard if the collision-retry loop is exhausted (NEVER overwrite existing file!). */
    const char *prefix = (up->kind == TRIPI_ARTIFACT_KIND_FILE) ? "file-" : "img-";
    char art_id[TRIPI_ART_ID_MAX_LEN + 1u];
    uint64_t cseq = 0u;
    bool id_unique = false;
    pthread_mutex_lock(&store->mu);
    for (int tries = 0; tries < 8; tries++) {
        cseq = ++store->next_seq;
        art_make_opaque_id(store, prefix, cseq, art_id, sizeof(art_id));
        if (!art_find_by_id_locked(store, art_id)) {
            id_unique = true;
            break;
        }
    }
    pthread_mutex_unlock(&store->mu);

    if (!id_unique) {
        (void)tripi_upload_delete_object(store->upload_store, TRIPI_UPLOAD_NS_PRIVATE_ARTIFACT,
                                         &up->principal, h7_obj.object_id, NULL, 0u);
        if (h7_obj.final_path[0] != '\0') (void)unlink(h7_obj.final_path);
        art_upload_fail_cleanup(up);
        art_set_err(err_buf, err_cap, "failed allocating unique artifact_id after retries");
        return TRIPI_ART_ERR_CONFLICT;
    }

    /* 3. Atomically adopt payload into dedicated tenant-hashed data directory without
     *    overwriting any pre-existing file at data_path. */
    char thash[17];
    art_tenant_hash16(up->tenant_id, thash);
    char tenant_data_dir[TRIPI_ART_PATH_MAX];
    char data_path[TRIPI_ART_PATH_MAX];
    char meta_path[TRIPI_ART_PATH_MAX];
    int dn0 = snprintf(tenant_data_dir, sizeof(tenant_data_dir), "%s/%s", store->data_dir, thash);
    int dn1 = snprintf(data_path, sizeof(data_path), "%s/%s/%s.bin", store->data_dir, thash, art_id);
    int dn2 = snprintf(meta_path, sizeof(meta_path), "%s/%s.json", store->meta_dir, art_id);
    if (dn0 <= 0 || (size_t)dn0 >= sizeof(tenant_data_dir) ||
        dn1 <= 0 || (size_t)dn1 >= sizeof(data_path) ||
        dn2 <= 0 || (size_t)dn2 >= sizeof(meta_path) ||
        art_ensure_dir(tenant_data_dir) != 0) {
        (void)tripi_upload_delete_object(store->upload_store, TRIPI_UPLOAD_NS_PRIVATE_ARTIFACT,
                                         &up->principal, h7_obj.object_id, NULL, 0u);
        if (h7_obj.final_path[0] != '\0') (void)unlink(h7_obj.final_path);
        art_upload_fail_cleanup(up);
        art_set_err(err_buf, err_cap, "failed preparing tenant artifact data directory");
        return TRIPI_ART_ERR_IO;
    }

    int adopt_rc = link(h7_obj.final_path, data_path);
    if (adopt_rc == 0) {
        (void)unlink(h7_obj.final_path);
    } else if (errno == EEXIST) {
        (void)tripi_upload_delete_object(store->upload_store, TRIPI_UPLOAD_NS_PRIVATE_ARTIFACT,
                                         &up->principal, h7_obj.object_id, NULL, 0u);
        if (h7_obj.final_path[0] != '\0') (void)unlink(h7_obj.final_path);
        art_upload_fail_cleanup(up);
        art_set_err(err_buf, err_cap, "artifact data path already exists");
        return TRIPI_ART_ERR_CONFLICT;
    } else if (errno == EPERM || errno == EXDEV || errno == EOPNOTSUPP) {
        struct stat exist_sb;
        if (lstat(data_path, &exist_sb) == 0) {
            (void)tripi_upload_delete_object(store->upload_store, TRIPI_UPLOAD_NS_PRIVATE_ARTIFACT,
                                             &up->principal, h7_obj.object_id, NULL, 0u);
            if (h7_obj.final_path[0] != '\0') (void)unlink(h7_obj.final_path);
            art_upload_fail_cleanup(up);
            art_set_err(err_buf, err_cap, "artifact data path already exists");
            return TRIPI_ART_ERR_CONFLICT;
        }
        if (rename(h7_obj.final_path, data_path) != 0) {
            int saved = errno;
            (void)tripi_upload_delete_object(store->upload_store, TRIPI_UPLOAD_NS_PRIVATE_ARTIFACT,
                                             &up->principal, h7_obj.object_id, NULL, 0u);
            if (h7_obj.final_path[0] != '\0') (void)unlink(h7_obj.final_path);
            art_upload_fail_cleanup(up);
            art_set_err(err_buf, err_cap, "failed adopting uploaded artifact: %s", strerror(saved));
            return TRIPI_ART_ERR_IO;
        }
    } else {
        int saved = errno;
        (void)tripi_upload_delete_object(store->upload_store, TRIPI_UPLOAD_NS_PRIVATE_ARTIFACT,
                                         &up->principal, h7_obj.object_id, NULL, 0u);
        if (h7_obj.final_path[0] != '\0') (void)unlink(h7_obj.final_path);
        art_upload_fail_cleanup(up);
        art_set_err(err_buf, err_cap, "failed adopting uploaded artifact: %s", strerror(saved));
        return TRIPI_ART_ERR_IO;
    }
    if (store->sync_on_commit) {
        (void)art_fsync_dir(tenant_data_dir);
    }

    /* Release transient H7 catalog slot (final_path already moved; H7 treats ENOENT as OK). */
    (void)tripi_upload_delete_object(store->upload_store, TRIPI_UPLOAD_NS_PRIVATE_ARTIFACT,
                                     &up->principal, h7_obj.object_id, NULL, 0u);

    /* 4. Populate artifact entry & atomically persist metadata JSON. */
    double now_m = art_now_mono(store);
    int64_t now_w = art_now_wall(store);

    ArtEntry staged;
    memset(&staged, 0, sizeof(staged));
    staged.in_use = true;
    staged.slot_gen = cseq;
    staged.create_seq = cseq;
    staged.ttl_sec = up->ttl_sec;
    (void)snprintf(staged.info.artifact_id, sizeof(staged.info.artifact_id), "%s", art_id);
    staged.info.kind = up->kind;
    staged.info.purpose = up->purpose;
    (void)snprintf(staged.info.tenant_id, sizeof(staged.info.tenant_id), "%s", up->tenant_id);
    (void)snprintf(staged.info.filename, sizeof(staged.info.filename), "%s", up->filename);
    (void)snprintf(staged.info.content_type, sizeof(staged.info.content_type), "%s", up->content_type);
    memcpy(staged.info.sha256_hex, h7_obj.sha256_hex, TRIPI_SHA256_HEX);
    art_format_download_url(store, art_id, staged.info.download_url);
    staged.info.size_bytes = h7_obj.size_bytes;
    staged.info.created_at = now_w;
    staged.info.created_mono = now_m;
    if (up->ttl_sec > 0.0) {
        int64_t ttl_i = (int64_t)(up->ttl_sec + 0.5);
        if (ttl_i < 1) ttl_i = 1;
        staged.info.expires_at = now_w + ttl_i;
        staged.info.expires_mono = now_m + up->ttl_sec;
    } else {
        staged.info.expires_at = 0;
        staged.info.expires_mono = 0.0;
    }
    staged.info.image_width = up->image_width;
    staged.info.image_height = up->image_height;
    staged.info.preview_step = up->preview_step;
    staged.info.preview_total_steps = up->preview_total_steps;
    (void)snprintf(staged.data_path, sizeof(staged.data_path), "%s", data_path);
    (void)snprintf(staged.meta_path, sizeof(staged.meta_path), "%s", meta_path);

    if (art_persist_metadata(store, &staged, cseq) != 0) {
        int saved = errno;
        (void)unlink(data_path);
        art_upload_fail_cleanup(up);
        art_set_err(err_buf, err_cap, "failed persisting artifact metadata: %s", strerror(saved));
        return (saved == ENOSPC || saved == EDQUOT) ? TRIPI_ART_ERR_DISK_FULL : TRIPI_ART_ERR_IO;
    }

    /* 5. Atomically publish in catalog & reconcile reserved -> used quota. */
    pthread_mutex_lock(&store->mu);
    if (art_find_by_id_locked(store, art_id) != NULL) {
        pthread_mutex_unlock(&store->mu);
        (void)unlink(meta_path);
        (void)unlink(data_path);
        art_upload_fail_cleanup(up);
        art_set_err(err_buf, err_cap, "concurrent artifact_id collision at commit");
        return TRIPI_ART_ERR_CONFLICT;
    }
    ArtEntry *slot = art_alloc_slot_locked(store);
    if (!slot) {
        pthread_mutex_unlock(&store->mu);
        (void)unlink(meta_path);
        (void)unlink(data_path);
        art_upload_fail_cleanup(up);
        art_set_err(err_buf, err_cap, "artifact catalog capacity exhausted at commit");
        return TRIPI_ART_ERR_QUOTA_EXCEEDED;
    }
    *slot = staged;
    art_release_reserved_locked(store, up->tenant_id, up->reserved_bytes, true);
    store->global_used_bytes += staged.info.size_bytes;
    store->live_artifacts++;
    store->total_uploads++;
    ArtTenantQuota *tq = art_find_or_add_tenant_locked(store, up->tenant_id, true);
    if (tq) {
        tq->used_bytes += staged.info.size_bytes;
        tq->live_artifacts++;
    }
    TriPiArtifactInfo ret_info = slot->info;
    pthread_mutex_unlock(&store->mu);

    up->reserved_bytes = 0u;
    up->quota_held = false;
    up->active = false;
    if (out_info) *out_info = ret_info;
    return TRIPI_ART_OK;
}

void tripi_artifact_upload_abort(TriPiArtifactUpload *up) {
    if (!up) return;
    if (up->active) art_upload_fail_cleanup(up);
}

void tripi_artifact_upload_destroy(TriPiArtifactUpload *up) {
    if (!up) return;
    if (up->active) art_upload_fail_cleanup(up);
    if (up->h7_sess) tripi_upload_session_destroy(up->h7_sess);
    free(up);
}

static TriPiArtError art_put_bytes_internal(TriPiArtifactStore *store,
                                            const TriPiArtifactUploadReq *req,
                                            TriPiArtifactKind kind,
                                            int32_t img_w, int32_t img_h,
                                            int32_t preview_step, int32_t preview_total,
                                            const void *data, size_t len,
                                            TriPiArtifactInfo *out_info,
                                            char *err_buf, size_t err_cap) {
    if (!store || !req || (len > 0u && !data)) {
        art_set_err(err_buf, err_cap, "invalid put_bytes arguments");
        return TRIPI_ART_ERR_INVALID_ARG;
    }
    TriPiArtifactUploadReq fixed = *req;
    fixed.framing = TRIPI_UPLOAD_FRAMING_FIXED;
    fixed.declared_size = (uint64_t)len;
    fixed.has_expected_size = true;

    TriPiArtifactUpload *up = NULL;
    TriPiArtError rc = art_upload_begin_internal(store, &fixed, kind,
                                                 img_w, img_h, preview_step, preview_total,
                                                 &up, err_buf, err_cap);
    if (rc != TRIPI_ART_OK) return rc;

    if (len > 0u) {
        rc = tripi_artifact_upload_write(up, data, len, err_buf, err_cap);
        if (rc != TRIPI_ART_OK) {
            tripi_artifact_upload_destroy(up);
            return rc;
        }
    }
    rc = tripi_artifact_upload_commit(up, out_info, err_buf, err_cap);
    tripi_artifact_upload_destroy(up);
    return rc;
}

TriPiArtError tripi_artifact_put_bytes(TriPiArtifactStore *store,
                                       const TriPiArtifactUploadReq *req,
                                       const void *data, size_t len,
                                       TriPiArtifactInfo *out_info,
                                       char *err_buf, size_t err_cap) {
    return art_put_bytes_internal(store, req, TRIPI_ARTIFACT_KIND_FILE,
                                  0, 0, 0, 0, data, len, out_info, err_buf, err_cap);
}

/* ============================================================================
 * /v1/files Read, List, Delete & Ref-Counted Pinned Download Reader
 * ============================================================================ */

TriPiArtError tripi_artifact_get(TriPiArtifactStore *store,
                                 const TriPiAuthPrincipal *principal,
                                 const char *artifact_id,
                                 TriPiArtifactInfo *out_info,
                                 char *err_buf, size_t err_cap) {
    if (!store || !tripi_artifact_id_valid(artifact_id, NULL)) {
        art_set_err(err_buf, err_cap, "invalid artifact_id");
        return TRIPI_ART_ERR_INVALID_ARG;
    }
    char tenant[TRIPI_AUTH_TENANT_MAX_LEN + 1u];
    TriPiArtError aerr = art_check_principal(store, principal, tenant, sizeof(tenant),
                                             err_buf, err_cap);
    if (aerr != TRIPI_ART_OK) return aerr;

    double now_m = art_now_mono(store);
    char unlink_data[TRIPI_ART_PATH_MAX] = {0};
    char unlink_meta[TRIPI_ART_PATH_MAX] = {0};
    TriPiArtError rc = TRIPI_ART_OK;

    pthread_mutex_lock(&store->mu);
    ArtEntry *ent = art_find_by_id_locked(store, artifact_id);
    if (!ent) {
        rc = TRIPI_ART_ERR_NOT_FOUND;
        art_set_err(err_buf, err_cap, "artifact not found");
    } else if (strcmp(ent->info.tenant_id, tenant) != 0) {
        rc = art_cross_tenant_err(store, err_buf, err_cap, "artifact");
    } else if (ent->marked_deleted) {
        rc = TRIPI_ART_ERR_NOT_FOUND;
        art_set_err(err_buf, err_cap, "artifact deleted");
    } else if (art_entry_is_expired_now(ent, now_m)) {
        bool was_exp = false;
        (void)art_try_reclaim_locked(store, ent, now_m, unlink_data, unlink_meta, &was_exp);
        rc = TRIPI_ART_ERR_EXPIRED;
        art_set_err(err_buf, err_cap, "artifact expired");
    } else {
        if (out_info) *out_info = ent->info;
    }
    pthread_mutex_unlock(&store->mu);

    if (unlink_data[0] != '\0') (void)unlink(unlink_data);
    if (unlink_meta[0] != '\0') (void)unlink(unlink_meta);
    return rc;
}

typedef struct {
    size_t   idx;
    uint64_t seq;
} ArtSortRef;

static int art_sort_ref_cmp(const void *pa, const void *pb) {
    const ArtSortRef *a = (const ArtSortRef *)pa;
    const ArtSortRef *b = (const ArtSortRef *)pb;
    if (a->seq < b->seq) return -1;
    if (a->seq > b->seq) return 1;
    return 0;
}

TriPiArtError tripi_artifact_list(TriPiArtifactStore *store,
                                  const TriPiAuthPrincipal *principal,
                                  TriPiArtifactPurpose purpose_filter,
                                  const char *after_id,
                                  size_t limit,
                                  TriPiArtifactInfo *out_items,
                                  size_t out_cap,
                                  size_t *out_count,
                                  bool *out_has_more,
                                  char *err_buf, size_t err_cap) {
    if (out_count) *out_count = 0u;
    if (out_has_more) *out_has_more = false;
    if (!store || (out_cap > 0u && !out_items)) {
        art_set_err(err_buf, err_cap, "invalid artifact list arguments");
        return TRIPI_ART_ERR_INVALID_ARG;
    }
    if (after_id && after_id[0] != '\0' && !tripi_artifact_id_valid(after_id, NULL)) {
        art_set_err(err_buf, err_cap, "invalid after_id cursor");
        return TRIPI_ART_ERR_INVALID_ARG;
    }
    char tenant[TRIPI_AUTH_TENANT_MAX_LEN + 1u];
    TriPiArtError aerr = art_check_principal(store, principal, tenant, sizeof(tenant),
                                             err_buf, err_cap);
    if (aerr != TRIPI_ART_OK) return aerr;

    size_t max_ret = (limit == 0u || limit > out_cap) ? out_cap : limit;
    double now_m = art_now_mono(store);

    pthread_mutex_lock(&store->mu);
    size_t n_match = 0u;
    for (size_t i = 0u; i < store->artifacts_cap; i++) {
        const ArtEntry *ent = &store->artifacts[i];
        if (!ent->in_use || ent->marked_deleted || art_entry_is_expired_now(ent, now_m)) continue;
        if (strcmp(ent->info.tenant_id, tenant) != 0) continue;
        if (purpose_filter != TRIPI_ARTIFACT_PURPOSE_NONE && ent->info.purpose != purpose_filter) continue;
        n_match++;
    }

    ArtSortRef *refs = n_match ? (ArtSortRef *)malloc(n_match * sizeof(ArtSortRef)) : NULL;
    if (n_match > 0u && !refs) {
        pthread_mutex_unlock(&store->mu);
        art_set_err(err_buf, err_cap, "out of memory listing artifacts");
        return TRIPI_ART_ERR_OOM;
    }

    size_t rpos = 0u;
    for (size_t i = 0u; i < store->artifacts_cap && rpos < n_match; i++) {
        const ArtEntry *ent = &store->artifacts[i];
        if (!ent->in_use || ent->marked_deleted || art_entry_is_expired_now(ent, now_m)) continue;
        if (strcmp(ent->info.tenant_id, tenant) != 0) continue;
        if (purpose_filter != TRIPI_ARTIFACT_PURPOSE_NONE && ent->info.purpose != purpose_filter) continue;
        refs[rpos].idx = i;
        refs[rpos].seq = ent->create_seq;
        rpos++;
    }
    if (rpos > 1u) {
        qsort(refs, rpos, sizeof(ArtSortRef), art_sort_ref_cmp);
    }

    size_t start_i = 0u;
    if (after_id && after_id[0] != '\0') {
        start_i = rpos; /* If cursor not found, return empty */
        for (size_t i = 0u; i < rpos; i++) {
            if (strcmp(store->artifacts[refs[i].idx].info.artifact_id, after_id) == 0) {
                start_i = i + 1u;
                break;
            }
        }
    }

    size_t emitted = 0u;
    for (size_t i = start_i; i < rpos && emitted < max_ret; i++) {
        out_items[emitted++] = store->artifacts[refs[i].idx].info;
    }
    bool has_more = (start_i + emitted < rpos);
    pthread_mutex_unlock(&store->mu);

    free(refs);
    if (out_count) *out_count = emitted;
    if (out_has_more) *out_has_more = has_more;
    return TRIPI_ART_OK;
}

TriPiArtError tripi_artifact_delete(TriPiArtifactStore *store,
                                    const TriPiAuthPrincipal *principal,
                                    const char *artifact_id,
                                    char *err_buf, size_t err_cap) {
    if (!store || !tripi_artifact_id_valid(artifact_id, NULL)) {
        art_set_err(err_buf, err_cap, "invalid artifact_id");
        return TRIPI_ART_ERR_INVALID_ARG;
    }
    char tenant[TRIPI_AUTH_TENANT_MAX_LEN + 1u];
    TriPiArtError aerr = art_check_principal(store, principal, tenant, sizeof(tenant),
                                             err_buf, err_cap);
    if (aerr != TRIPI_ART_OK) return aerr;

    double now_m = art_now_mono(store);
    char unlink_data[TRIPI_ART_PATH_MAX] = {0};
    char unlink_meta[TRIPI_ART_PATH_MAX] = {0};
    TriPiArtError rc = TRIPI_ART_OK;

    pthread_mutex_lock(&store->mu);
    ArtEntry *ent = art_find_by_id_locked(store, artifact_id);
    if (!ent) {
        rc = TRIPI_ART_ERR_NOT_FOUND;
        art_set_err(err_buf, err_cap, "artifact not found");
    } else if (strcmp(ent->info.tenant_id, tenant) != 0) {
        rc = art_cross_tenant_err(store, err_buf, err_cap, "artifact");
    } else if (ent->marked_deleted) {
        rc = TRIPI_ART_ERR_NOT_FOUND;
        art_set_err(err_buf, err_cap, "artifact already deleted");
    } else if (ent->info.active_batch_pins > 0u) {
        rc = TRIPI_ART_ERR_CONFLICT;
        art_set_err(err_buf, err_cap, "artifact is pinned by an active batch job");
    } else {
        art_mark_inactive_locked(store, ent, false, true);
        store->total_deletes++;
        bool was_exp = false;
        /* If active_readers == 0, reclaims immediately; if > 0, defers unlink until final close! */
        (void)art_try_reclaim_locked(store, ent, now_m, unlink_data, unlink_meta, &was_exp);
    }
    pthread_mutex_unlock(&store->mu);

    if (unlink_data[0] != '\0') (void)unlink(unlink_data);
    if (unlink_meta[0] != '\0') (void)unlink(unlink_meta);
    return rc;
}

TriPiArtError tripi_artifact_open_download(TriPiArtifactStore *store,
                                           const TriPiAuthPrincipal *principal,
                                           const char *artifact_id,
                                           TriPiArtifactReader **out_reader,
                                           char *err_buf, size_t err_cap) {
    if (out_reader) *out_reader = NULL;
    if (!store || !out_reader || !tripi_artifact_id_valid(artifact_id, NULL)) {
        art_set_err(err_buf, err_cap, "invalid download arguments");
        return TRIPI_ART_ERR_INVALID_ARG;
    }
    char tenant[TRIPI_AUTH_TENANT_MAX_LEN + 1u];
    TriPiArtError aerr = art_check_principal(store, principal, tenant, sizeof(tenant),
                                             err_buf, err_cap);
    if (aerr != TRIPI_ART_OK) return aerr;

    double now_m = art_now_mono(store);
    char dpath[TRIPI_ART_PATH_MAX] = {0};
    char unlink_data[TRIPI_ART_PATH_MAX] = {0};
    char unlink_meta[TRIPI_ART_PATH_MAX] = {0};
    TriPiArtifactInfo info_snap;
    memset(&info_snap, 0, sizeof(info_snap));
    uint64_t slot_gen = 0u;
    TriPiArtError rc = TRIPI_ART_OK;

    pthread_mutex_lock(&store->mu);
    ArtEntry *ent = art_find_by_id_locked(store, artifact_id);
    if (!ent) {
        rc = TRIPI_ART_ERR_NOT_FOUND;
        art_set_err(err_buf, err_cap, "artifact not found");
    } else if (strcmp(ent->info.tenant_id, tenant) != 0) {
        rc = art_cross_tenant_err(store, err_buf, err_cap, "artifact");
    } else if (ent->marked_deleted) {
        rc = TRIPI_ART_ERR_NOT_FOUND;
        art_set_err(err_buf, err_cap, "artifact deleted");
    } else if (art_entry_is_expired_now(ent, now_m)) {
        bool was_exp = false;
        (void)art_try_reclaim_locked(store, ent, now_m, unlink_data, unlink_meta, &was_exp);
        rc = TRIPI_ART_ERR_EXPIRED;
        art_set_err(err_buf, err_cap, "artifact expired");
    } else {
        /* Pin artifact BEFORE releasing lock so sweep/delete can NEVER unlink beneath us! */
        ent->info.active_readers++;
        store->active_readers_total++;
        store->total_downloads++;
        slot_gen = ent->slot_gen;
        info_snap = ent->info;
        (void)snprintf(dpath, sizeof(dpath), "%s", ent->data_path);
    }
    pthread_mutex_unlock(&store->mu);

    if (unlink_data[0] != '\0') (void)unlink(unlink_data);
    if (unlink_meta[0] != '\0') (void)unlink(unlink_meta);
    if (rc != TRIPI_ART_OK) return rc;

    int fd = open(dpath, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    TriPiArtifactReader *rdr = (fd >= 0) ? (TriPiArtifactReader *)calloc(1u, sizeof(*rdr)) : NULL;
    if (fd < 0 || !rdr) {
        int saved = errno;
        if (fd >= 0) (void)close(fd);
        free(rdr);

        /* Release pin & run deferred reclaim if needed */
        char rd[TRIPI_ART_PATH_MAX] = {0}, rm[TRIPI_ART_PATH_MAX] = {0};
        pthread_mutex_lock(&store->mu);
        ArtEntry *e2 = art_find_by_id_locked(store, artifact_id);
        if (e2 && e2->slot_gen == slot_gen && e2->info.active_readers > 0u) {
            e2->info.active_readers--;
            if (store->active_readers_total > 0u) store->active_readers_total--;
            bool was_exp = false;
            (void)art_try_reclaim_locked(store, e2, art_now_mono(store), rd, rm, &was_exp);
        }
        pthread_mutex_unlock(&store->mu);
        if (rd[0] != '\0') (void)unlink(rd);
        if (rm[0] != '\0') (void)unlink(rm);

        if (fd < 0) {
            art_set_err(err_buf, err_cap, "failed opening artifact data file: %s", strerror(saved));
            return TRIPI_ART_ERR_IO;
        }
        art_set_err(err_buf, err_cap, "out of memory allocating download reader");
        return TRIPI_ART_ERR_OOM;
    }

    rdr->store    = store;
    rdr->slot_gen = slot_gen;
    rdr->fd       = fd;
    rdr->info     = info_snap;
    (void)snprintf(rdr->artifact_id, sizeof(rdr->artifact_id), "%s", artifact_id);
    tripi_sha256_init(&rdr->sha);
    *out_reader = rdr;
    return TRIPI_ART_OK;
}

ssize_t tripi_artifact_reader_read(TriPiArtifactReader *reader,
                                   void *buf, size_t cap,
                                   TriPiArtError *out_err,
                                   char *err_buf, size_t err_cap) {
    if (out_err) *out_err = TRIPI_ART_OK;
    if (!reader || reader->fd < 0 || (cap > 0u && !buf)) {
        if (out_err) *out_err = TRIPI_ART_ERR_INVALID_ARG;
        art_set_err(err_buf, err_cap, "invalid reader_read arguments");
        return -1;
    }
    if (reader->sha_mismatch) {
        if (out_err) *out_err = TRIPI_ART_ERR_CORRUPT;
        return -1;
    }
    if (reader->eof_reached) return 0;
    if (cap == 0u) return 0;

    for (;;) {
        ssize_t r = read(reader->fd, buf, cap);
        if (r < 0) {
            if (errno == EINTR) continue;
            if (out_err) *out_err = TRIPI_ART_ERR_IO;
            art_set_err(err_buf, err_cap, "artifact read failed: %s", strerror(errno));
            return -1;
        }
        if (r == 0) {
            reader->eof_reached = true;
            uint8_t dig[TRIPI_SHA256_BYTES];
            char hex[TRIPI_SHA256_HEX];
            tripi_sha256_final(&reader->sha, dig);
            tripi_sha256_hex(dig, hex);
            if (reader->bytes_read != reader->info.size_bytes ||
                !art_ct_eq_str64(hex, reader->info.sha256_hex)) {
                reader->sha_mismatch = true;
                if (out_err) *out_err = TRIPI_ART_ERR_CORRUPT;
                art_set_err(err_buf, err_cap, "artifact integrity check failed on read EOF");
                return -1;
            }
            return 0;
        }
        tripi_sha256_update(&reader->sha, buf, (size_t)r);
        reader->bytes_read += (uint64_t)r;
        return r;
    }
}

void tripi_artifact_reader_info(const TriPiArtifactReader *reader,
                                TriPiArtifactInfo *out_info) {
    if (!reader || !out_info) return;
    *out_info = reader->info;
}

void tripi_artifact_reader_close(TriPiArtifactReader *reader) {
    if (!reader) return;
    if (reader->fd >= 0) {
        (void)close(reader->fd);
        reader->fd = -1;
    }
    TriPiArtifactStore *store = reader->store;
    if (store) {
        char unlink_data[TRIPI_ART_PATH_MAX] = {0};
        char unlink_meta[TRIPI_ART_PATH_MAX] = {0};
        double now_m = art_now_mono(store);

        pthread_mutex_lock(&store->mu);
        ArtEntry *ent = art_find_by_id_locked(store, reader->artifact_id);
        if (ent && ent->slot_gen == reader->slot_gen && ent->info.active_readers > 0u) {
            ent->info.active_readers--;
            if (store->active_readers_total > 0u) store->active_readers_total--;
            bool was_exp = false;
            /* Deferred reclamation: if expired or deleted during download, reclaim now! */
            (void)art_try_reclaim_locked(store, ent, now_m, unlink_data, unlink_meta, &was_exp);
        }
        pthread_mutex_unlock(&store->mu);

        if (unlink_data[0] != '\0') (void)unlink(unlink_data);
        if (unlink_meta[0] != '\0') (void)unlink(unlink_meta);
    }
    free(reader);
}

TriPiArtError tripi_artifact_read_all(TriPiArtifactStore *store,
                                      const TriPiAuthPrincipal *principal,
                                      const char *artifact_id,
                                      size_t max_bytes,
                                      uint8_t **out_buf,
                                      size_t *out_len,
                                      TriPiArtifactInfo *out_info,
                                      char *err_buf, size_t err_cap) {
    if (out_buf) *out_buf = NULL;
    if (out_len) *out_len = 0u;
    if (!store || !out_buf || !out_len) {
        art_set_err(err_buf, err_cap, "invalid read_all arguments");
        return TRIPI_ART_ERR_INVALID_ARG;
    }
    TriPiArtifactReader *rdr = NULL;
    TriPiArtError rc = tripi_artifact_open_download(store, principal, artifact_id,
                                                    &rdr, err_buf, err_cap);
    if (rc != TRIPI_ART_OK) return rc;

    TriPiArtifactInfo info;
    tripi_artifact_reader_info(rdr, &info);
    size_t cap_lim = max_bytes ? max_bytes : (size_t)store->max_file_bytes;
    if (info.size_bytes > cap_lim) {
        tripi_artifact_reader_close(rdr);
        art_set_err(err_buf, err_cap, "artifact size %" PRIu64 " exceeds read cap %zu",
                    info.size_bytes, cap_lim);
        return TRIPI_ART_ERR_TOO_LARGE;
    }

    size_t sz = (size_t)info.size_bytes;
    uint8_t *buf = (uint8_t *)malloc(sz + 1u);
    if (!buf) {
        tripi_artifact_reader_close(rdr);
        art_set_err(err_buf, err_cap, "out of memory reading artifact");
        return TRIPI_ART_ERR_OOM;
    }

    size_t got = 0u;
    for (;;) {
        uint8_t tmp[4096];
        void *dst = (got < sz) ? (void *)(buf + got) : (void *)tmp;
        size_t want = (got < sz) ? (sz - got) : sizeof(tmp);
        TriPiArtError rerr = TRIPI_ART_OK;
        ssize_t n = tripi_artifact_reader_read(rdr, dst, want, &rerr, err_buf, err_cap);
        if (n < 0) {
            free(buf);
            tripi_artifact_reader_close(rdr);
            return rerr;
        }
        if (n == 0) break;
        if (got + (size_t)n > sz) {
            free(buf);
            tripi_artifact_reader_close(rdr);
            art_set_err(err_buf, err_cap, "artifact grew unexpectedly during read");
            return TRIPI_ART_ERR_CORRUPT;
        }
        got += (size_t)n;
    }
    tripi_artifact_reader_close(rdr);

    buf[got] = '\0';
    *out_buf = buf;
    *out_len = got;
    if (out_info) *out_info = info;
    return TRIPI_ART_OK;
}

/* ============================================================================
 * Image URL Delivery & Opt-In Progressive Preview Helpers
 * ============================================================================ */

TriPiArtError tripi_artifact_publish_image(TriPiArtifactStore *store,
                                           const TriPiAuthPrincipal *principal,
                                           const uint8_t *image_bytes,
                                           size_t image_len,
                                           const char *content_type,
                                           int32_t width,
                                           int32_t height,
                                           double ttl_sec_override,
                                           TriPiArtifactInfo *out_info,
                                           char *err_buf, size_t err_cap) {
    if (!store || !image_bytes || image_len == 0u || width < 0 || height < 0) {
        art_set_err(err_buf, err_cap, "invalid generated image payload");
        return TRIPI_ART_ERR_INVALID_ARG;
    }
    const char *ct = (content_type && content_type[0]) ? content_type : "image/png";
    const char *ext = "png";
    if (art_ascii_ieq(ct, strlen(ct), "image/jpeg")) ext = "jpg";
    else if (art_ascii_ieq(ct, strlen(ct), "image/webp")) ext = "webp";

    char fname[64];
    (void)snprintf(fname, sizeof(fname), "generated.%s", ext);

    TriPiArtifactUploadReq req;
    memset(&req, 0, sizeof(req));
    req.principal        = principal;
    req.purpose          = TRIPI_ARTIFACT_PURPOSE_IMAGE_GEN;
    req.framing          = TRIPI_UPLOAD_FRAMING_FIXED;
    req.declared_size    = (uint64_t)image_len;
    req.has_expected_size = true;
    req.filename         = fname;
    req.content_type     = ct;
    req.ttl_sec_override = ttl_sec_override;

    return art_put_bytes_internal(store, &req, TRIPI_ARTIFACT_KIND_IMAGE,
                                  width, height, 0, 0,
                                  image_bytes, image_len, out_info, err_buf, err_cap);
}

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
                                                   char *err_buf, size_t err_cap) {
    if (out_emitted) *out_emitted = false;
    if (!hook || !hook->enabled || hook->preview_interval_steps <= 0) {
        return TRIPI_ART_OK; /* Opt-in disabled -> zero-cost no-op */
    }
    if (!store || !preview_bytes || preview_len == 0u || step <= 0 || total_steps < step) {
        art_set_err(err_buf, err_cap, "invalid progressive preview parameters");
        return TRIPI_ART_ERR_INVALID_ARG;
    }
    uint32_t max_p = hook->max_previews ? hook->max_previews : 8u;
    if (hook->emitted_count >= max_p) return TRIPI_ART_OK;
    if ((step % hook->preview_interval_steps) != 0 && step != total_steps) {
        return TRIPI_ART_OK;
    }

    const char *ct = (content_type && content_type[0]) ? content_type : "image/png";
    char fname[64];
    (void)snprintf(fname, sizeof(fname), "preview_step_%d.png", (int)step);

    TriPiArtifactUploadReq req;
    memset(&req, 0, sizeof(req));
    req.principal         = principal;
    req.purpose           = TRIPI_ARTIFACT_PURPOSE_IMAGE_PREVIEW;
    req.framing           = TRIPI_UPLOAD_FRAMING_FIXED;
    req.declared_size     = (uint64_t)preview_len;
    req.has_expected_size = true;
    req.filename          = fname;
    req.content_type      = ct;
    req.ttl_sec_override  = hook->preview_ttl_sec > 0.0 ? hook->preview_ttl_sec
                                                        : store->default_preview_ttl_sec;

    TriPiArtifactInfo info;
    TriPiArtError rc = art_put_bytes_internal(store, &req, TRIPI_ARTIFACT_KIND_IMAGE_PREVIEW,
                                              width, height, step, total_steps,
                                              preview_bytes, preview_len,
                                              &info, err_buf, err_cap);
    if (rc != TRIPI_ART_OK) return rc;

    /* Optionally supersede previous preview to keep quota bounded (safe if reader still open!) */
    if (hook->replace_previous && hook->last_preview_id[0] != '\0') {
        (void)tripi_artifact_delete(store, principal, hook->last_preview_id, NULL, 0u);
    }
    (void)snprintf(hook->last_preview_id, sizeof(hook->last_preview_id), "%s", info.artifact_id);
    hook->emitted_count++;

    TriPiImagePreviewEvent ev;
    memset(&ev, 0, sizeof(ev));
    (void)snprintf(ev.artifact_id, sizeof(ev.artifact_id), "%s", info.artifact_id);
    (void)snprintf(ev.download_url, sizeof(ev.download_url), "%s", info.download_url);
    memcpy(ev.sha256_hex, info.sha256_hex, TRIPI_SHA256_HEX);
    (void)snprintf(ev.content_type, sizeof(ev.content_type), "%s", info.content_type);
    ev.size_bytes  = info.size_bytes;
    ev.created_at  = info.created_at;
    ev.expires_at  = info.expires_at;
    ev.width       = width;
    ev.height      = height;
    ev.step        = step;
    ev.total_steps = total_steps;
    ev.progress    = (total_steps > 0) ? ((double)step / (double)total_steps) : 1.0;

    if (out_emitted) *out_emitted = true;
    if (out_event) *out_event = ev;
    if (hook->on_preview) hook->on_preview(&ev, hook->user);
    return TRIPI_ART_OK;
}

/* ============================================================================
 * Durable /v1/batches Manager (Create, Get, List, Cancel, Claim/Complete/Step)
 * ============================================================================ */

TriPiArtError tripi_batch_create(TriPiArtifactStore *store,
                                 const TriPiBatchCreateReq *req,
                                 TriPiBatchInfo *out_info,
                                 bool *out_idempotent_replay,
                                 char *err_buf, size_t err_cap) {
    if (out_idempotent_replay) *out_idempotent_replay = false;
    if (!store || !req) {
        art_set_err(err_buf, err_cap, "invalid batch create arguments");
        return TRIPI_ART_ERR_INVALID_ARG;
    }

    /* 1. Authenticate & resolve tenant */
    char tenant[TRIPI_AUTH_TENANT_MAX_LEN + 1u];
    TriPiArtError aerr = art_check_principal(store, req->principal, tenant, sizeof(tenant),
                                             err_buf, err_cap);
    if (aerr != TRIPI_ART_OK) return aerr;

    /* 2. Validate endpoint, completion_window, input_file_id, model_binding, idempotency_key */
    if (!tripi_batch_endpoint_allowed(req->endpoint)) {
        art_set_err(err_buf, err_cap, "unsupported batch endpoint '%s'",
                    req->endpoint ? req->endpoint : "");
        return TRIPI_ART_ERR_INVALID_ARG;
    }
    const char *cw = (req->completion_window && req->completion_window[0])
                   ? req->completion_window : "24h";
    if (strcmp(cw, "24h") != 0) {
        art_set_err(err_buf, err_cap, "only completion_window='24h' is supported");
        return TRIPI_ART_ERR_INVALID_ARG;
    }
    TriPiArtifactKind in_kind = TRIPI_ARTIFACT_KIND_FILE;
    if (!tripi_artifact_id_valid(req->input_file_id, &in_kind) ||
        in_kind != TRIPI_ARTIFACT_KIND_FILE) {
        art_set_err(err_buf, err_cap, "invalid batch input_file_id");
        return TRIPI_ART_ERR_INVALID_ARG;
    }
    TriPiBatchModelBinding norm_mb;
    if (!art_validate_model_binding(&req->model_binding, &norm_mb, err_buf, err_cap)) {
        return TRIPI_ART_ERR_INVALID_ARG;
    }
    if (req->idempotency_key && req->idempotency_key[0] != '\0' &&
        !art_idempotency_key_valid(req->idempotency_key)) {
        art_set_err(err_buf, err_cap, "invalid idempotency_key");
        return TRIPI_ART_ERR_INVALID_ARG;
    }
    uint32_t max_retries = req->max_retries ? req->max_retries : store->default_max_retries;
    if (max_retries > TRIPI_ART_HARD_MAX_RETRIES) {
        art_set_err(err_buf, err_cap, "max_retries exceeds hard cap %u", TRIPI_ART_HARD_MAX_RETRIES);
        return TRIPI_ART_ERR_INVALID_ARG;
    }

    char req_fp[TRIPI_SHA256_HEX];
    batch_compute_request_fp(tenant, req->input_file_id, req->endpoint, cw, &norm_mb, req_fp);

    /* 3. Fast per-tenant idempotency check BEFORE reading input JSONL */
    if (req->idempotency_key && req->idempotency_key[0] != '\0') {
        pthread_mutex_lock(&store->mu);
        BatchEntry *existing = batch_find_idempotent_locked(store, tenant, req->idempotency_key);
        if (existing) {
            if (!art_ct_eq_str64(existing->request_fp, req_fp)) {
                pthread_mutex_unlock(&store->mu);
                art_set_err(err_buf, err_cap,
                            "idempotency_key already used with different batch parameters");
                return TRIPI_ART_ERR_CONFLICT;
            }
            TriPiBatchInfo snap = existing->info;
            pthread_mutex_unlock(&store->mu);
            if (out_info) *out_info = snap;
            if (out_idempotent_replay) *out_idempotent_replay = true;
            return TRIPI_ART_OK;
        }
        pthread_mutex_unlock(&store->mu);
    }

    /* 4. Read & verify tenant-owned input file (purpose == "batch") via ref-counted reader */
    uint8_t *raw_jsonl = NULL;
    size_t raw_len = 0u;
    TriPiArtifactInfo in_info;
    TriPiArtError rerr = tripi_artifact_read_all(store, req->principal, req->input_file_id,
                                                 (size_t)store->max_file_bytes,
                                                 &raw_jsonl, &raw_len, &in_info,
                                                 err_buf, err_cap);
    if (rerr != TRIPI_ART_OK) return rerr;

    if (in_info.purpose != TRIPI_ARTIFACT_PURPOSE_BATCH) {
        free(raw_jsonl);
        art_set_err(err_buf, err_cap,
                    "input_file_id '%s' has purpose '%s', expected 'batch'",
                    req->input_file_id, tripi_artifact_purpose_str(in_info.purpose));
        return TRIPI_ART_ERR_INVALID_ARG;
    }

    /* 5. Strict JSONL parsing & validation (unique custom_id, endpoint allowlist, size bounds) */
    BatchItem *items = NULL;
    uint32_t n_items = 0u;
    TriPiArtError perr = art_parse_batch_jsonl(raw_jsonl, raw_len,
                                               req->endpoint, norm_mb.model_id,
                                               store->max_batch_items,
                                               store->max_jsonl_line_bytes,
                                               &items, &n_items, err_buf, err_cap);
    free(raw_jsonl);
    if (perr != TRIPI_ART_OK) return perr;

    /* 6. Atomically register batch, re-check idempotency race, pin input artifact */
    int64_t now_w = art_now_wall(store);
    double now_m = art_now_mono(store);

    pthread_mutex_lock(&store->mu);

    /* Re-check idempotency under lock in case of concurrent duplicate POST */
    if (req->idempotency_key && req->idempotency_key[0] != '\0') {
        BatchEntry *existing = batch_find_idempotent_locked(store, tenant, req->idempotency_key);
        if (existing) {
            if (!art_ct_eq_str64(existing->request_fp, req_fp)) {
                pthread_mutex_unlock(&store->mu);
                batch_items_free(items, n_items);
                art_set_err(err_buf, err_cap,
                            "idempotency_key already used with different batch parameters");
                return TRIPI_ART_ERR_CONFLICT;
            }
            TriPiBatchInfo snap = existing->info;
            pthread_mutex_unlock(&store->mu);
            batch_items_free(items, n_items);
            if (out_info) *out_info = snap;
            if (out_idempotent_replay) *out_idempotent_replay = true;
            return TRIPI_ART_OK;
        }
    }

    /* Verify input file is still live & owned, then pin it against expiry/deletion */
    ArtEntry *in_art = art_find_by_id_locked(store, req->input_file_id);
    if (!in_art || strcmp(in_art->info.tenant_id, tenant) != 0 ||
        in_art->marked_deleted || art_entry_is_expired_now(in_art, now_m)) {
        pthread_mutex_unlock(&store->mu);
        batch_items_free(items, n_items);
        art_set_err(err_buf, err_cap, "input file became unavailable during batch creation");
        return TRIPI_ART_ERR_EXPIRED;
    }

    BatchEntry *b = batch_alloc_slot_locked(store);
    if (!b) {
        pthread_mutex_unlock(&store->mu);
        batch_items_free(items, n_items);
        art_set_err(err_buf, err_cap, "batch capacity limit reached");
        return TRIPI_ART_ERR_BUSY;
    }

    char bid[TRIPI_ART_ID_MAX_LEN + 1u];
    uint64_t cseq = 0u;
    bool bid_unique = false;
    for (int tries = 0; tries < 8; tries++) {
        cseq = ++store->next_seq;
        art_make_opaque_id(store, "batch-", cseq, bid, sizeof(bid));
        if (!batch_find_by_id_locked(store, bid)) {
            bid_unique = true;
            break;
        }
    }
    if (!bid_unique) {
        pthread_mutex_unlock(&store->mu);
        batch_items_free(items, n_items);
        art_set_err(err_buf, err_cap, "failed allocating unique batch_id after retries");
        return TRIPI_ART_ERR_CONFLICT;
    }

    memset(b, 0, sizeof(*b));
    b->in_use = true;
    b->create_seq = cseq;
    (void)snprintf(b->info.batch_id, sizeof(b->info.batch_id), "%s", bid);
    (void)snprintf(b->info.tenant_id, sizeof(b->info.tenant_id), "%s", tenant);
    (void)snprintf(b->info.endpoint, sizeof(b->info.endpoint), "%s", req->endpoint);
    (void)snprintf(b->info.completion_window, sizeof(b->info.completion_window), "%s", cw);
    (void)snprintf(b->info.input_file_id, sizeof(b->info.input_file_id), "%s", req->input_file_id);
    if (req->idempotency_key && req->idempotency_key[0] != '\0') {
        (void)snprintf(b->info.idempotency_key, sizeof(b->info.idempotency_key), "%s", req->idempotency_key);
    }
    memcpy(b->input_sha256, in_info.sha256_hex, TRIPI_SHA256_HEX);
    memcpy(b->request_fp, req_fp, TRIPI_SHA256_HEX);
    b->info.model_binding = norm_mb;
    b->info.status = TRIPI_BATCH_STATUS_VALIDATING;
    b->info.sched_priority = TRIPI_SCHED_PRIO_BATCH;
    b->info.max_retries = max_retries;
    b->info.created_at = now_w;
    b->info.expires_at = now_w + 86400;
    b->items = items;
    b->n_items = n_items;
    batch_recount_locked(b);

    int mpn = snprintf(b->manifest_path, sizeof(b->manifest_path), "%.*s/%s.json",
                       (int)strlen(store->batches_dir), store->batches_dir, bid);
    int jpn = snprintf(b->journal_path, sizeof(b->journal_path), "%.*s/%s.journal",
                       (int)strlen(store->batches_dir), store->batches_dir, bid);
    if (mpn <= 0 || (size_t)mpn >= sizeof(b->manifest_path) ||
        jpn <= 0 || (size_t)jpn >= sizeof(b->journal_path)) {
        b->in_use = false;
        b->items = NULL;
        b->n_items = 0u;
        pthread_mutex_unlock(&store->mu);
        batch_items_free(items, n_items);
        art_set_err(err_buf, err_cap, "batch persistence path overflow");
        return TRIPI_ART_ERR_IO;
    }

    in_art->info.active_batch_pins++;
    b->input_pinned = true;
    store->live_batches++;

    if (batch_persist_manifest(store, b, cseq) != 0) {
        int saved = errno;
        if (in_art->info.active_batch_pins > 0u) in_art->info.active_batch_pins--;
        if (store->live_batches > 0u) store->live_batches--;
        b->in_use = false;
        b->items = NULL;
        b->n_items = 0u;
        pthread_mutex_unlock(&store->mu);
        batch_items_free(items, n_items);
        art_set_err(err_buf, err_cap, "failed persisting batch manifest: %s", strerror(saved));
        return (saved == ENOSPC || saved == EDQUOT) ? TRIPI_ART_ERR_DISK_FULL : TRIPI_ART_ERR_IO;
    }

    TriPiBatchInfo snap = b->info;
    pthread_mutex_unlock(&store->mu);

    if (out_info) *out_info = snap;
    return TRIPI_ART_OK;
}

TriPiArtError tripi_batch_get(TriPiArtifactStore *store,
                              const TriPiAuthPrincipal *principal,
                              const char *batch_id,
                              TriPiBatchInfo *out_info,
                              char *err_buf, size_t err_cap) {
    if (!store || !tripi_batch_id_valid(batch_id)) {
        art_set_err(err_buf, err_cap, "invalid batch_id");
        return TRIPI_ART_ERR_INVALID_ARG;
    }
    char tenant[TRIPI_AUTH_TENANT_MAX_LEN + 1u];
    TriPiArtError aerr = art_check_principal(store, principal, tenant, sizeof(tenant),
                                             err_buf, err_cap);
    if (aerr != TRIPI_ART_OK) return aerr;

    pthread_mutex_lock(&store->mu);
    BatchEntry *b = batch_find_by_id_locked(store, batch_id);
    if (!b) {
        pthread_mutex_unlock(&store->mu);
        art_set_err(err_buf, err_cap, "batch not found");
        return TRIPI_ART_ERR_NOT_FOUND;
    }
    if (strcmp(b->info.tenant_id, tenant) != 0) {
        TriPiArtError cerr = art_cross_tenant_err(store, err_buf, err_cap, "batch");
        pthread_mutex_unlock(&store->mu);
        return cerr;
    }
    if (out_info) *out_info = b->info;
    pthread_mutex_unlock(&store->mu);
    return TRIPI_ART_OK;
}

TriPiArtError tripi_batch_list(TriPiArtifactStore *store,
                               const TriPiAuthPrincipal *principal,
                               const char *after_id,
                               size_t limit,
                               TriPiBatchInfo *out_items,
                               size_t out_cap,
                               size_t *out_count,
                               bool *out_has_more,
                               char *err_buf, size_t err_cap) {
    if (out_count) *out_count = 0u;
    if (out_has_more) *out_has_more = false;
    if (!store || (out_cap > 0u && !out_items)) {
        art_set_err(err_buf, err_cap, "invalid batch list arguments");
        return TRIPI_ART_ERR_INVALID_ARG;
    }
    if (after_id && after_id[0] != '\0' && !tripi_batch_id_valid(after_id)) {
        art_set_err(err_buf, err_cap, "invalid after_id cursor");
        return TRIPI_ART_ERR_INVALID_ARG;
    }
    char tenant[TRIPI_AUTH_TENANT_MAX_LEN + 1u];
    TriPiArtError aerr = art_check_principal(store, principal, tenant, sizeof(tenant),
                                             err_buf, err_cap);
    if (aerr != TRIPI_ART_OK) return aerr;

    size_t max_ret = (limit == 0u || limit > out_cap) ? out_cap : limit;

    pthread_mutex_lock(&store->mu);
    size_t n_match = 0u;
    for (size_t i = 0u; i < store->batches_cap; i++) {
        if (store->batches[i].in_use &&
            strcmp(store->batches[i].info.tenant_id, tenant) == 0) {
            n_match++;
        }
    }
    ArtSortRef *refs = n_match ? (ArtSortRef *)malloc(n_match * sizeof(ArtSortRef)) : NULL;
    if (n_match > 0u && !refs) {
        pthread_mutex_unlock(&store->mu);
        art_set_err(err_buf, err_cap, "out of memory listing batches");
        return TRIPI_ART_ERR_OOM;
    }
    size_t rpos = 0u;
    for (size_t i = 0u; i < store->batches_cap && rpos < n_match; i++) {
        if (store->batches[i].in_use &&
            strcmp(store->batches[i].info.tenant_id, tenant) == 0) {
            refs[rpos].idx = i;
            refs[rpos].seq = store->batches[i].create_seq;
            rpos++;
        }
    }
    if (rpos > 1u) {
        qsort(refs, rpos, sizeof(ArtSortRef), art_sort_ref_cmp);
    }

    size_t start_i = 0u;
    if (after_id && after_id[0] != '\0') {
        start_i = rpos;
        for (size_t i = 0u; i < rpos; i++) {
            if (strcmp(store->batches[refs[i].idx].info.batch_id, after_id) == 0) {
                start_i = i + 1u;
                break;
            }
        }
    }

    size_t emitted = 0u;
    for (size_t i = start_i; i < rpos && emitted < max_ret; i++) {
        out_items[emitted++] = store->batches[refs[i].idx].info;
    }
    bool has_more = (start_i + emitted < rpos);
    pthread_mutex_unlock(&store->mu);

    free(refs);
    if (out_count) *out_count = emitted;
    if (out_has_more) *out_has_more = has_more;
    return TRIPI_ART_OK;
}

static void batch_finalize_snapshot_free(BatchFinalizeSnapshot *snap) {
    if (!snap) return;
    if (snap->items) {
        for (uint32_t i = 0u; i < snap->n_items; i++) {
            free(snap->items[i].response_json);
        }
        free(snap->items);
    }
    memset(snap, 0, sizeof(*snap));
}

/* Phase 1 (called under store->mu): snapshot immutable settled item metadata
 * so expensive JSON parsing and up-to-128 MiB JSONL serialization run strictly
 * off-mutex without stalling concurrent tenants. */
static TriPiArtError batch_snapshot_outputs_locked(const BatchEntry *b,
                                                   TriPiBatchStatus target_status,
                                                   BatchFinalizeSnapshot *out_snap) {
    memset(out_snap, 0, sizeof(*out_snap));
    (void)snprintf(out_snap->batch_id, sizeof(out_snap->batch_id), "%s", b->info.batch_id);
    (void)snprintf(out_snap->tenant_id, sizeof(out_snap->tenant_id), "%s", b->info.tenant_id);
    out_snap->target_status = target_status;

    uint32_t settled = 0u;
    for (uint32_t i = 0u; i < b->n_items; i++) {
        if (b->items[i].state == BATCH_ITEM_SUCCEEDED ||
            b->items[i].state == BATCH_ITEM_FAILED) {
            settled++;
        }
    }
    if (settled == 0u) return TRIPI_ART_OK;

    BatchItemSnap *snaps = (BatchItemSnap *)calloc(settled, sizeof(BatchItemSnap));
    if (!snaps) return TRIPI_ART_ERR_OOM;

    uint32_t dst = 0u;
    for (uint32_t i = 0u; i < b->n_items; i++) {
        const BatchItem *it = &b->items[i];
        if (it->state != BATCH_ITEM_SUCCEEDED && it->state != BATCH_ITEM_FAILED) continue;
        BatchItemSnap *s = &snaps[dst++];
        s->line_index  = it->line_index;
        s->state       = it->state;
        s->http_status = it->http_status;
        (void)snprintf(s->custom_id, sizeof(s->custom_id), "%s", it->custom_id);
        (void)snprintf(s->request_id, sizeof(s->request_id), "%s", it->request_id);
        (void)snprintf(s->error_code, sizeof(s->error_code), "%s", it->error_code);
        (void)snprintf(s->error_message, sizeof(s->error_message), "%s", it->error_message);
        if (it->state == BATCH_ITEM_SUCCEEDED && it->response_json && it->response_json_len > 0u) {
            s->response_json = (char *)malloc(it->response_json_len + 1u);
            if (!s->response_json) {
                out_snap->items = snaps;
                out_snap->n_items = dst;
                batch_finalize_snapshot_free(out_snap);
                return TRIPI_ART_ERR_OOM;
            }
            memcpy(s->response_json, it->response_json, it->response_json_len);
            s->response_json[it->response_json_len] = '\0';
            s->response_json_len = it->response_json_len;
        }
    }

    out_snap->items = snaps;
    out_snap->n_items = dst;
    return TRIPI_ART_OK;
}

/* Phase 2 (called strictly OUTSIDE store->mu): parse response JSON and assemble
 * deterministic input-ordered output & error JSONL buffers (capped at 128 MiB). */
static TriPiArtError batch_build_outputs_from_snapshot(const BatchFinalizeSnapshot *snap,
                                                       BatchFinalizePayload *out_pay,
                                                       char *err_buf, size_t err_cap) {
    memset(out_pay, 0, sizeof(*out_pay));
    (void)snprintf(out_pay->batch_id, sizeof(out_pay->batch_id), "%s", snap->batch_id);
    (void)snprintf(out_pay->tenant_id, sizeof(out_pay->tenant_id), "%s", snap->tenant_id);
    out_pay->target_status = snap->target_status;

    TriPiJsonBuf out_jb, err_jb;
    tripi_jb_init(&out_jb, 256u);
    tripi_jb_init(&err_jb, 256u);

    /* Iterate strictly in ascending input line_index order */
    for (uint32_t i = 0u; i < snap->n_items; i++) {
        const BatchItemSnap *it = &snap->items[i];
        char req_line_id[96];
        (void)snprintf(req_line_id, sizeof(req_line_id), "batch_req_%.12s_%u",
                       snap->batch_id + 6u, it->line_index);

        if (it->state == BATCH_ITEM_SUCCEEDED) {
            tripi_jb_puts(&out_jb, "{\"id\":");
            tripi_jb_cstr(&out_jb, req_line_id);
            tripi_jb_puts(&out_jb, ",\"custom_id\":");
            tripi_jb_cstr(&out_jb, it->custom_id);
            tripi_jb_printf(&out_jb, ",\"response\":{\"status_code\":%d,\"request_id\":",
                            it->http_status ? it->http_status : 200);
            tripi_jb_cstr(&out_jb, it->request_id[0] ? it->request_id : req_line_id);
            tripi_jb_puts(&out_jb, ",\"body\":");
            if (it->response_json && it->response_json_len > 0u) {
                /* Embed valid JSON object/value directly, or quote if plain string */
                TriPiJson *chk = tripi_json_parse(it->response_json, it->response_json_len);
                if (chk) {
                    tripi_jb_json(&out_jb, chk);
                    tripi_json_free(chk);
                } else {
                    tripi_jb_str(&out_jb, it->response_json, it->response_json_len);
                }
            } else {
                tripi_jb_puts(&out_jb, "{}");
            }
            tripi_jb_puts(&out_jb, "},\"error\":null}\n");
            if (!out_jb.buf) {
                tripi_jb_free(&out_jb);
                tripi_jb_free(&err_jb);
                art_set_err(err_buf, err_cap, "out of memory assembling batch output JSONL");
                return TRIPI_ART_ERR_OOM;
            }
            if ((uint64_t)out_jb.len > ART_BATCH_OUTPUT_MAX) {
                tripi_jb_free(&out_jb);
                tripi_jb_free(&err_jb);
                art_set_err(err_buf, err_cap, "batch output JSONL exceeds 128 MiB limit");
                return TRIPI_ART_ERR_TOO_LARGE;
            }
        } else if (it->state == BATCH_ITEM_FAILED) {
            tripi_jb_puts(&err_jb, "{\"id\":");
            tripi_jb_cstr(&err_jb, req_line_id);
            tripi_jb_puts(&err_jb, ",\"custom_id\":");
            tripi_jb_cstr(&err_jb, it->custom_id);
            tripi_jb_puts(&err_jb, ",\"response\":null,\"error\":{\"code\":");
            tripi_jb_cstr(&err_jb, it->error_code[0] ? it->error_code : "batch_item_failed");
            tripi_jb_puts(&err_jb, ",\"message\":");
            tripi_jb_cstr(&err_jb, it->error_message[0] ? it->error_message : "item execution failed");
            tripi_jb_puts(&err_jb, "}}\n");
            if (!err_jb.buf) {
                tripi_jb_free(&out_jb);
                tripi_jb_free(&err_jb);
                art_set_err(err_buf, err_cap, "out of memory assembling batch error JSONL");
                return TRIPI_ART_ERR_OOM;
            }
            if ((uint64_t)err_jb.len > ART_BATCH_OUTPUT_MAX) {
                tripi_jb_free(&out_jb);
                tripi_jb_free(&err_jb);
                art_set_err(err_buf, err_cap, "batch error JSONL exceeds 128 MiB limit");
                return TRIPI_ART_ERR_TOO_LARGE;
            }
        }
    }

    if (out_jb.len > 0u) {
        out_pay->out_jsonl = out_jb.buf;
        out_pay->out_jsonl_len = out_jb.len;
    } else {
        tripi_jb_free(&out_jb);
    }
    if (err_jb.len > 0u) {
        out_pay->err_jsonl = err_jb.buf;
        out_pay->err_jsonl_len = err_jb.len;
    } else {
        tripi_jb_free(&err_jb);
    }
    return TRIPI_ART_OK;
}

static TriPiArtError batch_publish_finalization(TriPiArtifactStore *store,
                                                BatchFinalizePayload *pay,
                                                TriPiBatchInfo *out_info,
                                                char *err_buf, size_t err_cap);

static TriPiArtError batch_finalize_off_mutex(TriPiArtifactStore *store,
                                              BatchFinalizeSnapshot *snap,
                                              TriPiBatchInfo *out_info,
                                              char *err_buf, size_t err_cap) {
    BatchFinalizePayload pay;
    TriPiArtError berr = batch_build_outputs_from_snapshot(snap, &pay, err_buf, err_cap);
    char batch_id_copy[TRIPI_ART_ID_MAX_LEN + 1u];
    (void)snprintf(batch_id_copy, sizeof(batch_id_copy), "%s", snap->batch_id);
    batch_finalize_snapshot_free(snap);

    if (berr != TRIPI_ART_OK) {
        int64_t now_w = art_now_wall(store);
        pthread_mutex_lock(&store->mu);
        BatchEntry *b = batch_find_by_id_locked(store, batch_id_copy);
        if (b) {
            b->finalizing_started = false;
            if (!art_batch_status_is_terminal(b->info.status)) {
                b->info.status = TRIPI_BATCH_STATUS_FINALIZING;
                if (b->info.finalizing_at == 0) b->info.finalizing_at = now_w;
            }
            batch_recount_locked(b);
            (void)batch_persist_manifest(store, b, ++store->next_seq);
            if (out_info) *out_info = b->info;
        }
        pthread_mutex_unlock(&store->mu);
        return berr;
    }

    return batch_publish_finalization(store, &pay, out_info, err_buf, err_cap);
}

static TriPiArtError batch_publish_finalization(TriPiArtifactStore *store,
                                                BatchFinalizePayload *pay,
                                                TriPiBatchInfo *out_info,
                                                char *err_buf, size_t err_cap) {
    /* Synthesize internal tenant-scoped principal matching batch owner for H7 publication */
    TriPiAuthPrincipal owner;
    memset(&owner, 0, sizeof(owner));
    owner.mode = TRIPI_AUTH_MODE_SCOPED;
    owner.authenticated = true;
    owner.scopes = TRIPI_AUTH_SCOPE_INFERENCE;
    (void)snprintf(owner.tenant_id, sizeof(owner.tenant_id), "%s", pay->tenant_id);

    char out_fid[TRIPI_ART_ID_MAX_LEN + 1u] = {0};
    char err_fid[TRIPI_ART_ID_MAX_LEN + 1u] = {0};

    TriPiArtError pub_err = TRIPI_ART_OK;
    if (pay->out_jsonl && pay->out_jsonl_len > 0u) {
        char fname[96];
        (void)snprintf(fname, sizeof(fname), "%s_output.jsonl", pay->batch_id);
        TriPiArtifactUploadReq ureq;
        memset(&ureq, 0, sizeof(ureq));
        ureq.principal        = &owner;
        ureq.purpose          = TRIPI_ARTIFACT_PURPOSE_BATCH_OUTPUT;
        ureq.filename         = fname;
        ureq.content_type     = "application/jsonl";
        TriPiArtifactInfo oinfo;
        TriPiArtError rc = tripi_artifact_put_bytes(store, &ureq,
                                                    pay->out_jsonl, pay->out_jsonl_len,
                                                    &oinfo, err_buf, err_cap);
        if (rc == TRIPI_ART_OK) {
            (void)snprintf(out_fid, sizeof(out_fid), "%s", oinfo.artifact_id);
        } else if (pub_err == TRIPI_ART_OK) {
            pub_err = rc;
        }
    }

    if (pub_err == TRIPI_ART_OK && pay->err_jsonl && pay->err_jsonl_len > 0u) {
        char fname[96];
        (void)snprintf(fname, sizeof(fname), "%s_error.jsonl", pay->batch_id);
        TriPiArtifactUploadReq ureq;
        memset(&ureq, 0, sizeof(ureq));
        ureq.principal        = &owner;
        ureq.purpose          = TRIPI_ARTIFACT_PURPOSE_BATCH_ERROR;
        ureq.filename         = fname;
        ureq.content_type     = "application/jsonl";
        TriPiArtifactInfo einfo;
        TriPiArtError rc = tripi_artifact_put_bytes(store, &ureq,
                                                    pay->err_jsonl, pay->err_jsonl_len,
                                                    &einfo, err_buf, err_cap);
        if (rc == TRIPI_ART_OK) {
            (void)snprintf(err_fid, sizeof(err_fid), "%s", einfo.artifact_id);
        } else {
            pub_err = rc;
        }
    }

    free(pay->out_jsonl);
    free(pay->err_jsonl);
    pay->out_jsonl = NULL;
    pay->err_jsonl = NULL;

    /* On publication failure (e.g. QUOTA_EXCEEDED / DISK_FULL): clean up any half-published
     * sibling artifact, revert finalizing_started, retain FINALIZING + input pin for retry! */
    if (pub_err != TRIPI_ART_OK) {
        if (out_fid[0] != '\0') (void)tripi_artifact_delete(store, &owner, out_fid, NULL, 0u);
        if (err_fid[0] != '\0') (void)tripi_artifact_delete(store, &owner, err_fid, NULL, 0u);

        int64_t now_w = art_now_wall(store);
        pthread_mutex_lock(&store->mu);
        BatchEntry *b = batch_find_by_id_locked(store, pay->batch_id);
        if (b) {
            b->finalizing_started = false;
            if (!art_batch_status_is_terminal(b->info.status)) {
                b->info.status = TRIPI_BATCH_STATUS_FINALIZING;
                if (b->info.finalizing_at == 0) b->info.finalizing_at = now_w;
            }
            batch_recount_locked(b);
            (void)batch_persist_manifest(store, b, ++store->next_seq);
            if (out_info) *out_info = b->info;
        }
        pthread_mutex_unlock(&store->mu);
        return pub_err;
    }

    int64_t now_w = art_now_wall(store);
    double now_m = art_now_mono(store);
    char unlink_data[TRIPI_ART_PATH_MAX] = {0};
    char unlink_meta[TRIPI_ART_PATH_MAX] = {0};

    pthread_mutex_lock(&store->mu);
    BatchEntry *b = batch_find_by_id_locked(store, pay->batch_id);
    if (b) {
        if (out_fid[0] != '\0') {
            (void)snprintf(b->info.output_file_id, sizeof(b->info.output_file_id), "%s", out_fid);
        }
        if (err_fid[0] != '\0') {
            (void)snprintf(b->info.error_file_id, sizeof(b->info.error_file_id), "%s", err_fid);
        }
        b->info.status = pay->target_status;
        if (pay->target_status == TRIPI_BATCH_STATUS_COMPLETED) {
            b->info.completed_at = now_w;
        } else if (pay->target_status == TRIPI_BATCH_STATUS_CANCELLED) {
            b->info.cancelled_at = now_w;
        } else if (pay->target_status == TRIPI_BATCH_STATUS_FAILED) {
            b->info.failed_at = now_w;
        }

        /* Release pin on input_file_id (and reclaim if it expired while pinned!) */
        if (b->input_pinned) {
            b->input_pinned = false;
            ArtEntry *in_art = art_find_by_id_locked(store, b->info.input_file_id);
            if (in_art && in_art->info.active_batch_pins > 0u) {
                in_art->info.active_batch_pins--;
                bool was_exp = false;
                (void)art_try_reclaim_locked(store, in_art, now_m,
                                             unlink_data, unlink_meta, &was_exp);
            }
        }
        batch_recount_locked(b);
        (void)batch_persist_manifest(store, b, ++store->next_seq);
        if (out_info) *out_info = b->info;
    }
    pthread_mutex_unlock(&store->mu);

    if (unlink_data[0] != '\0') (void)unlink(unlink_data);
    if (unlink_meta[0] != '\0') (void)unlink(unlink_meta);
    return TRIPI_ART_OK;
}

TriPiArtError tripi_batch_cancel(TriPiArtifactStore *store,
                                 const TriPiAuthPrincipal *principal,
                                 const char *batch_id,
                                 TriPiBatchInfo *out_info,
                                 char *err_buf, size_t err_cap) {
    if (!store || !tripi_batch_id_valid(batch_id)) {
        art_set_err(err_buf, err_cap, "invalid batch_id");
        return TRIPI_ART_ERR_INVALID_ARG;
    }
    char tenant[TRIPI_AUTH_TENANT_MAX_LEN + 1u];
    TriPiArtError aerr = art_check_principal(store, principal, tenant, sizeof(tenant),
                                             err_buf, err_cap);
    if (aerr != TRIPI_ART_OK) return aerr;

    int64_t now_w = art_now_wall(store);
    bool do_finalize = false;
    BatchFinalizeSnapshot fin_snap;
    memset(&fin_snap, 0, sizeof(fin_snap));

    pthread_mutex_lock(&store->mu);
    BatchEntry *b = batch_find_by_id_locked(store, batch_id);
    if (!b) {
        pthread_mutex_unlock(&store->mu);
        art_set_err(err_buf, err_cap, "batch not found");
        return TRIPI_ART_ERR_NOT_FOUND;
    }
    if (strcmp(b->info.tenant_id, tenant) != 0) {
        TriPiArtError cerr = art_cross_tenant_err(store, err_buf, err_cap, "batch");
        pthread_mutex_unlock(&store->mu);
        return cerr;
    }
    if (art_batch_status_is_terminal(b->info.status) || b->finalizing_started) {
        pthread_mutex_unlock(&store->mu);
        art_set_err(err_buf, err_cap, "cannot cancel batch in status '%s'",
                    tripi_batch_status_str(b->info.status));
        return TRIPI_ART_ERR_CONFLICT;
    }

    b->info.status = TRIPI_BATCH_STATUS_CANCELLING;
    if (b->info.cancelling_at == 0) b->info.cancelling_at = now_w;

    /* Mark all pending items cancelled and journal them */
    for (uint32_t i = 0u; i < b->n_items; i++) {
        if (b->items[i].state == BATCH_ITEM_PENDING) {
            b->items[i].state = BATCH_ITEM_CANCELLED;
            (void)batch_append_journal(store, b->journal_path, &b->items[i]);
        }
    }
    batch_recount_locked(b);

    if (b->info.counts.in_progress == 0u && !b->finalizing_started) {
        TriPiArtError serr = batch_snapshot_outputs_locked(b, TRIPI_BATCH_STATUS_CANCELLED, &fin_snap);
        if (serr != TRIPI_ART_OK) {
            (void)batch_persist_manifest(store, b, ++store->next_seq);
            if (out_info) *out_info = b->info;
            pthread_mutex_unlock(&store->mu);
            art_set_err(err_buf, err_cap, "out of memory snapshotting batch outputs");
            return serr;
        }
        b->finalizing_started = true;
        do_finalize = true;
    } else {
        (void)batch_persist_manifest(store, b, ++store->next_seq);
        if (out_info) *out_info = b->info;
    }
    pthread_mutex_unlock(&store->mu);

    if (do_finalize) {
        return batch_finalize_off_mutex(store, &fin_snap, out_info, err_buf, err_cap);
    }
    return TRIPI_ART_OK;
}

TriPiArtError tripi_batch_claim_next_ticket(TriPiArtifactStore *store,
                                            const char *batch_id,
                                            const TriPiBatchModelBinding *current_model_binding,
                                            TriPiBatchExecTicket *out_ticket,
                                            bool *out_has_ticket,
                                            char *err_buf, size_t err_cap) {
    if (out_has_ticket) *out_has_ticket = false;
    if (out_ticket) memset(out_ticket, 0, sizeof(*out_ticket));
    if (!store || !tripi_batch_id_valid(batch_id) || !current_model_binding || !out_ticket || !out_has_ticket) {
        art_set_err(err_buf, err_cap, "invalid batch claim arguments");
        return TRIPI_ART_ERR_INVALID_ARG;
    }
    TriPiBatchModelBinding norm_cur;
    if (!art_validate_model_binding(current_model_binding, &norm_cur, err_buf, err_cap)) {
        return TRIPI_ART_ERR_INVALID_ARG;
    }

    int64_t now_w = art_now_wall(store);
    bool do_fail_finalize = false;
    BatchFinalizeSnapshot fin_snap;
    memset(&fin_snap, 0, sizeof(fin_snap));
    char mismatch_msg[TRIPI_ART_ERR_MSG_MAX] = {0};

    pthread_mutex_lock(&store->mu);
    BatchEntry *b = batch_find_by_id_locked(store, batch_id);
    if (!b) {
        pthread_mutex_unlock(&store->mu);
        art_set_err(err_buf, err_cap, "batch not found");
        return TRIPI_ART_ERR_NOT_FOUND;
    }
    if (art_batch_status_is_terminal(b->info.status) ||
        b->info.status == TRIPI_BATCH_STATUS_CANCELLING ||
        b->info.status == TRIPI_BATCH_STATUS_FINALIZING) {
        pthread_mutex_unlock(&store->mu);
        return TRIPI_ART_OK;
    }

    /* CRITICAL INVARIANT: Refuse to silently execute against replacement weights/generation! */
    if (!art_bindings_equal(&b->info.model_binding, &norm_cur)) {
        (void)snprintf(mismatch_msg, sizeof(mismatch_msg),
                       "refused execution: bound (%s gen=%" PRIu64 " sha=%.12s) != active (%s gen=%" PRIu64 " sha=%.12s)",
                       b->info.model_binding.model_id, b->info.model_binding.model_generation,
                       b->info.model_binding.weights_digest,
                       norm_cur.model_id, norm_cur.model_generation, norm_cur.weights_digest);
        (void)snprintf(b->info.failure_code, sizeof(b->info.failure_code), "model_binding_mismatch");
        (void)snprintf(b->info.failure_message, sizeof(b->info.failure_message), "%s", mismatch_msg);
        for (uint32_t i = 0u; i < b->n_items; i++) {
            if (b->items[i].state == BATCH_ITEM_PENDING) {
                b->items[i].state = BATCH_ITEM_FAILED;
                (void)snprintf(b->items[i].error_code, sizeof(b->items[i].error_code),
                               "model_binding_mismatch");
                (void)snprintf(b->items[i].error_message, sizeof(b->items[i].error_message),
                               "%s", mismatch_msg);
                (void)batch_append_journal(store, b->journal_path, &b->items[i]);
            }
        }
        batch_recount_locked(b);
        /* Gate finalization on in_progress == 0 so concurrent in-flight workers settle cleanly
         * before outputs/errors are written and input_file_id is unpinned. */
        if (b->info.counts.in_progress == 0u && !b->finalizing_started) {
            if (b->info.finalizing_at == 0) b->info.finalizing_at = now_w;
            if (batch_snapshot_outputs_locked(b, TRIPI_BATCH_STATUS_FAILED, &fin_snap) == TRIPI_ART_OK) {
                b->finalizing_started = true;
                do_fail_finalize = true;
            } else {
                (void)batch_persist_manifest(store, b, ++store->next_seq);
            }
        } else {
            (void)batch_persist_manifest(store, b, ++store->next_seq);
        }
        pthread_mutex_unlock(&store->mu);

        if (do_fail_finalize) {
            (void)batch_finalize_off_mutex(store, &fin_snap, NULL, NULL, 0u);
        }
        art_set_err(err_buf, err_cap, "%s", mismatch_msg);
        return TRIPI_ART_ERR_MODEL_MISMATCH;
    }

    /* Find next PENDING item in deterministic order */
    BatchItem *chosen = NULL;
    for (uint32_t i = 0u; i < b->n_items; i++) {
        if (b->items[i].state == BATCH_ITEM_PENDING) {
            chosen = &b->items[i];
            break;
        }
    }
    if (!chosen) {
        pthread_mutex_unlock(&store->mu);
        return TRIPI_ART_OK;
    }

    char *body_copy = (char *)malloc(chosen->body_json_len + 1u);
    if (!body_copy) {
        pthread_mutex_unlock(&store->mu);
        art_set_err(err_buf, err_cap, "out of memory copying batch ticket payload");
        return TRIPI_ART_ERR_OOM;
    }
    memcpy(body_copy, chosen->body_json, chosen->body_json_len + 1u);

    chosen->state = BATCH_ITEM_IN_PROGRESS;
    chosen->attempts++;
    if (b->info.status == TRIPI_BATCH_STATUS_VALIDATING) {
        b->info.status = TRIPI_BATCH_STATUS_IN_PROGRESS;
        b->info.in_progress_at = now_w;
    }
    batch_recount_locked(b);
    (void)batch_persist_manifest(store, b, ++store->next_seq);

    /* Construct strictly value-only S1 low-priority ticket (ZERO engine/request pointers!) */
    (void)snprintf(out_ticket->batch_id, sizeof(out_ticket->batch_id), "%s", b->info.batch_id);
    (void)snprintf(out_ticket->tenant_id, sizeof(out_ticket->tenant_id), "%s", b->info.tenant_id);
    (void)snprintf(out_ticket->custom_id, sizeof(out_ticket->custom_id), "%s", chosen->custom_id);
    (void)snprintf(out_ticket->endpoint, sizeof(out_ticket->endpoint), "%s", b->info.endpoint);
    out_ticket->line_index     = chosen->line_index;
    out_ticket->attempt        = chosen->attempts;
    out_ticket->sched_priority = TRIPI_SCHED_PRIO_BATCH;
    out_ticket->model_binding  = b->info.model_binding;
    out_ticket->body_json      = body_copy;
    out_ticket->body_json_len  = chosen->body_json_len;
    *out_has_ticket = true;

    pthread_mutex_unlock(&store->mu);
    return TRIPI_ART_OK;
}

TriPiArtError tripi_batch_complete_ticket(TriPiArtifactStore *store,
                                          const TriPiBatchExecTicket *ticket,
                                          const TriPiBatchItemExecResult *result,
                                          TriPiBatchInfo *out_info,
                                          char *err_buf, size_t err_cap) {
    if (!store || !ticket || !result || !tripi_batch_id_valid(ticket->batch_id)) {
        art_set_err(err_buf, err_cap, "invalid batch complete arguments");
        return TRIPI_ART_ERR_INVALID_ARG;
    }

    bool do_finalize = false;
    BatchFinalizeSnapshot fin_snap;
    memset(&fin_snap, 0, sizeof(fin_snap));
    TriPiArtError ret_err = TRIPI_ART_OK;

    pthread_mutex_lock(&store->mu);
    BatchEntry *b = batch_find_by_id_locked(store, ticket->batch_id);
    if (!b || ticket->line_index >= b->n_items) {
        pthread_mutex_unlock(&store->mu);
        art_set_err(err_buf, err_cap, "batch or item not found");
        return TRIPI_ART_ERR_NOT_FOUND;
    }
    BatchItem *it = &b->items[ticket->line_index];
    if (it->state != BATCH_ITEM_IN_PROGRESS || strcmp(it->custom_id, ticket->custom_id) != 0) {
        pthread_mutex_unlock(&store->mu);
        art_set_err(err_buf, err_cap, "batch item is not in progress or custom_id mismatch");
        return TRIPI_ART_ERR_CONFLICT;
    }

    if (result->outcome == TRIPI_BATCH_EXEC_MODEL_MISMATCH) {
        it->state = BATCH_ITEM_FAILED;
        (void)snprintf(it->error_code, sizeof(it->error_code), "model_binding_mismatch");
        (void)snprintf(it->error_message, sizeof(it->error_message), "%s",
                       result->error_message[0] ? result->error_message
                                                : "model generation or weights changed mid-batch");
        (void)batch_append_journal(store, b->journal_path, it);

        (void)snprintf(b->info.failure_code, sizeof(b->info.failure_code), "model_binding_mismatch");
        (void)snprintf(b->info.failure_message, sizeof(b->info.failure_message), "%s", it->error_message);
        for (uint32_t i = 0u; i < b->n_items; i++) {
            if (b->items[i].state == BATCH_ITEM_PENDING) {
                b->items[i].state = BATCH_ITEM_FAILED;
                (void)snprintf(b->items[i].error_code, sizeof(b->items[i].error_code),
                               "model_binding_mismatch");
                (void)snprintf(b->items[i].error_message, sizeof(b->items[i].error_message),
                               "%s", it->error_message);
                (void)batch_append_journal(store, b->journal_path, &b->items[i]);
            }
        }
        ret_err = TRIPI_ART_ERR_MODEL_MISMATCH;
        art_set_err(err_buf, err_cap, "%s", it->error_message);
    } else if (b->info.status == TRIPI_BATCH_STATUS_CANCELLING ||
               result->outcome == TRIPI_BATCH_EXEC_CANCELLED) {
        it->state = BATCH_ITEM_CANCELLED;
        (void)batch_append_journal(store, b->journal_path, it);
    } else if (result->outcome == TRIPI_BATCH_EXEC_OK) {
        it->state = BATCH_ITEM_SUCCEEDED;
        it->http_status = result->http_status ? result->http_status : 200;
        (void)snprintf(it->request_id, sizeof(it->request_id), "%s", result->request_id);
        it->error_code[0] = '\0';
        it->error_message[0] = '\0';
        free(it->response_json);
        it->response_json = NULL;
        it->response_json_len = 0u;
        if (result->response_json && result->response_json_len > 0u) {
            it->response_json = (char *)malloc(result->response_json_len + 1u);
            if (!it->response_json) {
                pthread_mutex_unlock(&store->mu);
                art_set_err(err_buf, err_cap, "out of memory copying item response");
                return TRIPI_ART_ERR_OOM;
            }
            memcpy(it->response_json, result->response_json, result->response_json_len);
            it->response_json[result->response_json_len] = '\0';
            it->response_json_len = result->response_json_len;
        }
        (void)batch_append_journal(store, b->journal_path, it);
    } else if (result->outcome == TRIPI_BATCH_EXEC_RETRYABLE_ERR &&
               it->attempts <= b->info.max_retries) {
        /* Bounded retry: transition back to PENDING and persist updated attempt count */
        it->state = BATCH_ITEM_PENDING;
        it->http_status = result->http_status;
        (void)snprintf(it->error_code, sizeof(it->error_code), "%s",
                       result->error_code[0] ? result->error_code : "retryable_error");
        (void)snprintf(it->error_message, sizeof(it->error_message), "%s",
                       result->error_message[0] ? result->error_message : "transient failure");
        (void)batch_append_journal(store, b->journal_path, it);
    } else {
        /* Fatal error or retry cap exhausted */
        it->state = BATCH_ITEM_FAILED;
        it->http_status = result->http_status;
        (void)snprintf(it->error_code, sizeof(it->error_code), "%s",
                       result->error_code[0] ? result->error_code : "execution_failed");
        (void)snprintf(it->error_message, sizeof(it->error_message), "%s",
                       result->error_message[0] ? result->error_message : "item failed");
        (void)batch_append_journal(store, b->journal_path, it);
    }

    batch_recount_locked(b);

    if (b->info.counts.pending == 0u && b->info.counts.in_progress == 0u && !b->finalizing_started) {
        TriPiBatchStatus target = TRIPI_BATCH_STATUS_COMPLETED;
        if (b->info.failure_code[0] != '\0') {
            target = TRIPI_BATCH_STATUS_FAILED;
        } else if (b->info.status == TRIPI_BATCH_STATUS_CANCELLING ||
                   b->info.counts.cancelled > 0u) {
            target = TRIPI_BATCH_STATUS_CANCELLED;
        }
        TriPiArtError serr = batch_snapshot_outputs_locked(b, target, &fin_snap);
        if (serr != TRIPI_ART_OK) {
            b->info.status = TRIPI_BATCH_STATUS_FINALIZING;
            if (b->info.finalizing_at == 0) b->info.finalizing_at = art_now_wall(store);
            (void)batch_persist_manifest(store, b, ++store->next_seq);
            if (out_info) *out_info = b->info;
            pthread_mutex_unlock(&store->mu);
            if (ret_err == TRIPI_ART_OK) {
                art_set_err(err_buf, err_cap, "out of memory snapshotting batch outputs");
                return serr;
            }
            return ret_err;
        }
        b->finalizing_started = true;
        b->info.finalizing_at = art_now_wall(store);
        if (b->info.status != TRIPI_BATCH_STATUS_CANCELLING) {
            b->info.status = TRIPI_BATCH_STATUS_FINALIZING;
        }
        do_finalize = true;
    } else {
        (void)batch_persist_manifest(store, b, ++store->next_seq);
        if (out_info) *out_info = b->info;
    }
    pthread_mutex_unlock(&store->mu);

    if (do_finalize) {
        TriPiArtError ferr = batch_finalize_off_mutex(store, &fin_snap, out_info,
                                                      ret_err == TRIPI_ART_OK ? err_buf : NULL,
                                                      ret_err == TRIPI_ART_OK ? err_cap : 0u);
        if (ret_err == TRIPI_ART_OK) ret_err = ferr;
    }
    return ret_err;
}

TriPiArtError tripi_batch_step(TriPiArtifactStore *store,
                               const char *batch_id,
                               const TriPiBatchModelBinding *current_model_binding,
                               uint32_t max_steps,
                               TriPiBatchItemExecFn exec_fn,
                               void *exec_ctx,
                               TriPiBatchInfo *out_info,
                               char *err_buf, size_t err_cap) {
    if (!store || !exec_fn || !current_model_binding || !tripi_batch_id_valid(batch_id)) {
        art_set_err(err_buf, err_cap, "invalid batch_step arguments");
        return TRIPI_ART_ERR_INVALID_ARG;
    }

    uint32_t executed = 0u;
    for (;;) {
        if (max_steps > 0u && executed >= max_steps) break;

        TriPiBatchExecTicket ticket;
        bool has_ticket = false;
        TriPiArtError cerr = tripi_batch_claim_next_ticket(store, batch_id, current_model_binding,
                                                           &ticket, &has_ticket, err_buf, err_cap);
        if (cerr != TRIPI_ART_OK) {
            /* Fetch latest batch info for caller even on mismatch failure */
            if (out_info) {
                pthread_mutex_lock(&store->mu);
                BatchEntry *b = batch_find_by_id_locked(store, batch_id);
                if (b) *out_info = b->info;
                pthread_mutex_unlock(&store->mu);
            }
            return cerr;
        }
        if (!has_ticket) {
            /* If all items are already settled (e.g. FINALIZING retry after quota freed, or
             * recovered settled batch), finalize cleanly now. */
            bool do_fin = false;
            BatchFinalizeSnapshot fin_snap;
            memset(&fin_snap, 0, sizeof(fin_snap));
            TriPiArtError snap_err = TRIPI_ART_OK;
            pthread_mutex_lock(&store->mu);
            BatchEntry *b = batch_find_by_id_locked(store, batch_id);
            if (b && !art_batch_status_is_terminal(b->info.status) &&
                b->info.counts.pending == 0u && b->info.counts.in_progress == 0u &&
                !b->finalizing_started) {
                TriPiBatchStatus target = batch_target_terminal_status(b);
                snap_err = batch_snapshot_outputs_locked(b, target, &fin_snap);
                if (snap_err == TRIPI_ART_OK) {
                    b->finalizing_started = true;
                    if (b->info.finalizing_at == 0) b->info.finalizing_at = art_now_wall(store);
                    if (b->info.status != TRIPI_BATCH_STATUS_CANCELLING) {
                        b->info.status = TRIPI_BATCH_STATUS_FINALIZING;
                    }
                    do_fin = true;
                }
            }
            pthread_mutex_unlock(&store->mu);
            if (snap_err != TRIPI_ART_OK) {
                art_set_err(err_buf, err_cap, "out of memory snapshotting batch outputs");
                return snap_err;
            }
            if (do_fin) {
                TriPiArtError ferr = batch_finalize_off_mutex(store, &fin_snap, out_info,
                                                              err_buf, err_cap);
                if (ferr != TRIPI_ART_OK) return ferr;
            }
            break;
        }

        TriPiBatchItemExecResult res;
        memset(&res, 0, sizeof(res));
        res.outcome = exec_fn(&ticket, &res, exec_ctx);

        TriPiArtError uerr = tripi_batch_complete_ticket(store, &ticket, &res,
                                                         out_info, err_buf, err_cap);
        tripi_batch_ticket_free(&ticket);
        tripi_batch_item_result_free(&res);
        executed++;
        if (uerr != TRIPI_ART_OK) return uerr;
    }

    if (out_info) {
        pthread_mutex_lock(&store->mu);
        BatchEntry *b = batch_find_by_id_locked(store, batch_id);
        if (b) *out_info = b->info;
        pthread_mutex_unlock(&store->mu);
    }
    return TRIPI_ART_OK;
}

void tripi_batch_ticket_free(TriPiBatchExecTicket *ticket) {
    if (!ticket) return;
    free(ticket->body_json);
    memset(ticket, 0, sizeof(*ticket));
}

void tripi_batch_item_result_free(TriPiBatchItemExecResult *res) {
    if (!res) return;
    free(res->response_json);
    memset(res, 0, sizeof(*res));
}

/* ============================================================================
 * OpenAI-Compatible JSON Response Formatters
 * ============================================================================ */

int tripi_artifact_format_file_json(const TriPiArtifactInfo *info, TriPiJsonBuf *jb) {
    if (!info || !jb) return -1;
    tripi_jb_puts(jb, "{\"id\":");
    tripi_jb_cstr(jb, info->artifact_id);
    tripi_jb_puts(jb, ",\"object\":\"file\",\"bytes\":");
    tripi_jb_printf(jb, "%" PRIu64 ",\"created_at\":%" PRId64 ",",
                    info->size_bytes, info->created_at);
    if (info->expires_at > 0) {
        tripi_jb_printf(jb, "\"expires_at\":%" PRId64 ",", info->expires_at);
    } else {
        tripi_jb_puts(jb, "\"expires_at\":null,");
    }
    tripi_jb_puts(jb, "\"filename\":");
    tripi_jb_cstr(jb, info->filename);
    tripi_jb_puts(jb, ",\"purpose\":");
    tripi_jb_cstr(jb, tripi_artifact_purpose_str(info->purpose));
    tripi_jb_puts(jb, ",\"status\":\"processed\",\"content_type\":");
    tripi_jb_cstr(jb, info->content_type);
    tripi_jb_puts(jb, ",\"sha256\":");
    tripi_jb_cstr(jb, info->sha256_hex);
    tripi_jb_putc(jb, '}');
    return 0;
}

int tripi_artifact_format_file_list_json(const TriPiArtifactInfo *items, size_t count,
                                         bool has_more, TriPiJsonBuf *jb) {
    if (!jb || (count > 0u && !items)) return -1;
    tripi_jb_puts(jb, "{\"object\":\"list\",\"data\":[");
    for (size_t i = 0u; i < count; i++) {
        if (i > 0u) tripi_jb_putc(jb, ',');
        (void)tripi_artifact_format_file_json(&items[i], jb);
    }
    tripi_jb_puts(jb, "],\"has_more\":");
    tripi_jb_puts(jb, has_more ? "true" : "false");
    if (count > 0u) {
        tripi_jb_puts(jb, ",\"first_id\":");
        tripi_jb_cstr(jb, items[0].artifact_id);
        tripi_jb_puts(jb, ",\"last_id\":");
        tripi_jb_cstr(jb, items[count - 1u].artifact_id);
    }
    tripi_jb_putc(jb, '}');
    return 0;
}

int tripi_artifact_format_delete_json(const char *artifact_id, bool deleted, TriPiJsonBuf *jb) {
    if (!artifact_id || !jb) return -1;
    tripi_jb_puts(jb, "{\"id\":");
    tripi_jb_cstr(jb, artifact_id);
    tripi_jb_puts(jb, ",\"object\":\"file\",\"deleted\":");
    tripi_jb_puts(jb, deleted ? "true" : "false");
    tripi_jb_putc(jb, '}');
    return 0;
}

int tripi_artifact_format_image_url_response(const TriPiArtifactInfo *info, TriPiJsonBuf *jb) {
    if (!info || !jb) return -1;
    tripi_jb_printf(jb, "{\"created\":%" PRId64 ",\"data\":[{\"url\":", info->created_at);
    tripi_jb_cstr(jb, info->download_url);
    tripi_jb_puts(jb, ",\"artifact_id\":");
    tripi_jb_cstr(jb, info->artifact_id);
    tripi_jb_puts(jb, ",\"content_type\":");
    tripi_jb_cstr(jb, info->content_type);
    tripi_jb_puts(jb, ",\"sha256\":");
    tripi_jb_cstr(jb, info->sha256_hex);
    tripi_jb_printf(jb, ",\"bytes\":%" PRIu64, info->size_bytes);
    if (info->expires_at > 0) {
        tripi_jb_printf(jb, ",\"expires_at\":%" PRId64, info->expires_at);
    } else {
        tripi_jb_puts(jb, ",\"expires_at\":null");
    }
    if (info->image_width > 0 && info->image_height > 0) {
        tripi_jb_printf(jb, ",\"width\":%d,\"height\":%d", info->image_width, info->image_height);
    }
    tripi_jb_puts(jb, "}]}");
    return 0;
}

int tripi_batch_format_json(const TriPiBatchInfo *info, TriPiJsonBuf *jb) {
    if (!info || !jb) return -1;
    tripi_jb_puts(jb, "{\"id\":");
    tripi_jb_cstr(jb, info->batch_id);
    tripi_jb_puts(jb, ",\"object\":\"batch\",\"endpoint\":");
    tripi_jb_cstr(jb, info->endpoint);
    tripi_jb_puts(jb, ",\"input_file_id\":");
    tripi_jb_cstr(jb, info->input_file_id);
    tripi_jb_puts(jb, ",\"completion_window\":");
    tripi_jb_cstr(jb, info->completion_window);
    tripi_jb_puts(jb, ",\"status\":");
    tripi_jb_cstr(jb, tripi_batch_status_str(info->status));
    tripi_jb_puts(jb, ",\"output_file_id\":");
    if (info->output_file_id[0]) tripi_jb_cstr(jb, info->output_file_id);
    else tripi_jb_puts(jb, "null");
    tripi_jb_puts(jb, ",\"error_file_id\":");
    if (info->error_file_id[0]) tripi_jb_cstr(jb, info->error_file_id);
    else tripi_jb_puts(jb, "null");
    tripi_jb_printf(jb, ",\"created_at\":%" PRId64 ",\"expires_at\":%" PRId64,
                    info->created_at, info->expires_at);
    if (info->in_progress_at > 0) tripi_jb_printf(jb, ",\"in_progress_at\":%" PRId64, info->in_progress_at);
    if (info->finalizing_at > 0)  tripi_jb_printf(jb, ",\"finalizing_at\":%" PRId64, info->finalizing_at);
    if (info->completed_at > 0)   tripi_jb_printf(jb, ",\"completed_at\":%" PRId64, info->completed_at);
    if (info->failed_at > 0)      tripi_jb_printf(jb, ",\"failed_at\":%" PRId64, info->failed_at);
    if (info->cancelling_at > 0)  tripi_jb_printf(jb, ",\"cancelling_at\":%" PRId64, info->cancelling_at);
    if (info->cancelled_at > 0)   tripi_jb_printf(jb, ",\"cancelled_at\":%" PRId64, info->cancelled_at);
    tripi_jb_printf(jb,
                    ",\"request_counts\":{\"total\":%u,\"completed\":%u,\"failed\":%u,\"cancelled\":%u,\"pending\":%u}",
                    info->counts.total, info->counts.completed, info->counts.failed,
                    info->counts.cancelled, info->counts.pending);
    tripi_jb_puts(jb, ",\"model_binding\":{\"model_id\":");
    tripi_jb_cstr(jb, info->model_binding.model_id);
    tripi_jb_printf(jb, ",\"model_generation\":%" PRIu64 ",\"weights_digest\":",
                    info->model_binding.model_generation);
    tripi_jb_cstr(jb, info->model_binding.weights_digest);
    tripi_jb_printf(jb, "},\"sched_priority\":%d", info->sched_priority);
    if (info->failure_code[0]) {
        tripi_jb_puts(jb, ",\"errors\":{\"code\":");
        tripi_jb_cstr(jb, info->failure_code);
        tripi_jb_puts(jb, ",\"message\":");
        tripi_jb_cstr(jb, info->failure_message);
        tripi_jb_putc(jb, '}');
    } else {
        tripi_jb_puts(jb, ",\"errors\":null");
    }
    tripi_jb_putc(jb, '}');
    return 0;
}

int tripi_batch_format_list_json(const TriPiBatchInfo *items, size_t count,
                                 bool has_more, TriPiJsonBuf *jb) {
    if (!jb || (count > 0u && !items)) return -1;
    tripi_jb_puts(jb, "{\"object\":\"list\",\"data\":[");
    for (size_t i = 0u; i < count; i++) {
        if (i > 0u) tripi_jb_putc(jb, ',');
        (void)tripi_batch_format_json(&items[i], jb);
    }
    tripi_jb_puts(jb, "],\"has_more\":");
    tripi_jb_puts(jb, has_more ? "true" : "false");
    if (count > 0u) {
        tripi_jb_puts(jb, ",\"first_id\":");
        tripi_jb_cstr(jb, items[0].batch_id);
        tripi_jb_puts(jb, ",\"last_id\":");
        tripi_jb_cstr(jb, items[count - 1u].batch_id);
    }
    tripi_jb_putc(jb, '}');
    return 0;
}
