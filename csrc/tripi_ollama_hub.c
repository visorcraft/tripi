/*
 * tripi_ollama_hub.c - Admin-Only Content-Addressed Ollama Model Blob Store,
 *                      Atomic Manifest & Refcount GC Engine, Local Model
 *                      Management (/api/blobs, /api/create, /api/copy,
 *                      /api/delete), and Opt-In Authenticated Remote Hub
 *                      Client (/api/pull, /api/push) (Wave 7 Task S8).
 *
 * Strictly server-side pure GNU C11 (ZERO abort()/exit(), ZERO
 * libtripi_engine.map exports).
 */
#define _GNU_SOURCE

#include "tripi_ollama_hub.h"
#include "tripi_strict_cfg.h"
#include "tripi_time.h"
#include "tripi_tls.h"

#include <arpa/inet.h>
#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <limits.h>
#include <math.h>
#include <netdb.h>
#include <netinet/in.h>
#include <poll.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <time.h>
#include <unistd.h>

/* ============================================================================
 * Internal Constants, Weak TLS Linkage & Utility Helpers
 * ============================================================================ */

#define HUB_IO_CHUNK_BYTES        (64u * 1024u)
#define HUB_NET_HDR_BUF_MAX       (32u * 1024u)
#define HUB_NET_MAX_RESOLVED_IPS  16u
#define HUB_MAX_INDEX_FILE_BYTES  (4u * 1024u * 1024u)
#define HUB_MAX_MANIFEST_FILE_BYTES (512u * 1024u)
#define HUB_MAX_RESUME_META_BYTES (16u * 1024u)
#define HUB_MAX_UNIQUE_BLOBS_PER_MANIFEST \
    (1u + TRIPI_HUB_MAX_MANIFEST_FILES + TRIPI_HUB_MAX_MANIFEST_ADAPTERS)

/* Weak linkage for hardened tripi_tls.c so tripi_ollama_hub.o links cleanly into BOTH
 * tripi-server (where tripi_tls.o provides strong OpenSSL client verification symbols)
 * AND standalone host unit suites that omit csrc/tripi_tls.c. */
#if defined(__GNUC__)
extern __typeof__(tripi_tls_client_config_default) tripi_tls_client_config_default __attribute__((weak));
extern __typeof__(tripi_tls_client_connect)        tripi_tls_client_connect        __attribute__((weak));
extern __typeof__(tripi_tls_error_str)             tripi_tls_error_str             __attribute__((weak));
extern __typeof__(tripi_tls_conn_destroy)          tripi_tls_conn_destroy          __attribute__((weak));
extern __typeof__(tripi_transport_init_tls)        tripi_transport_init_tls        __attribute__((weak));
extern __typeof__(tripi_transport_read)            tripi_transport_read            __attribute__((weak));
extern __typeof__(tripi_transport_write_all)       tripi_transport_write_all       __attribute__((weak));
extern __typeof__(tripi_transport_shutdown)        tripi_transport_shutdown        __attribute__((weak));
extern __typeof__(tripi_transport_destroy)         tripi_transport_destroy         __attribute__((weak));
#endif

static bool hub_tripi_tls_linked(void) {
    return (tripi_tls_client_config_default != NULL &&
            tripi_tls_client_connect != NULL &&
            tripi_tls_conn_destroy != NULL &&
            tripi_transport_init_tls != NULL &&
            tripi_transport_read != NULL &&
            tripi_transport_write_all != NULL &&
            tripi_transport_shutdown != NULL &&
            tripi_transport_destroy != NULL);
}

static void hub_set_err(char *buf, size_t cap, const char *fmt, ...) {
    if (!buf || cap == 0u) return;
    va_list ap;
    va_start(ap, fmt);
    (void)vsnprintf(buf, cap, fmt, ap);
    va_end(ap);
}

static bool hub_u64_add(uint64_t a, uint64_t b, uint64_t *out) {
    if (a > UINT64_MAX - b) return false;
    *out = a + b;
    return true;
}

static bool hub_ct_eq_bytes(const uint8_t *a, const uint8_t *b, size_t n) {
    volatile uint8_t diff = 0u;
    for (size_t i = 0u; i < n; i++) {
        diff |= (uint8_t)(a[i] ^ b[i]);
    }
    return diff == 0u;
}

static int hub_lower_hex_val(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    return -1;
}

static bool hub_ascii_ieq_n(const char *a, size_t a_len, const char *b) {
    size_t b_len = strlen(b);
    if (a_len != b_len) return false;
    for (size_t i = 0u; i < a_len; i++) {
        if (tolower((unsigned char)a[i]) != tolower((unsigned char)b[i])) return false;
    }
    return true;
}

static bool hub_ascii_ieq(const char *a, const char *b) {
    if (!a || !b) return false;
    return hub_ascii_ieq_n(a, strlen(a), b);
}

static char *hub_strndup(const char *s, size_t len) {
    if (!s) return NULL;
    char *p = (char *)malloc(len + 1u);
    if (!p) return NULL;
    if (len > 0u) memcpy(p, s, len);
    p[len] = '\0';
    return p;
}

static char *hub_strdup_opt(const char *s) {
    if (!s) return NULL;
    return hub_strndup(s, strlen(s));
}

/* Strict UTF-8 validation with zero embedded NULs. */
static bool hub_utf8_no_nul_valid(const char *s, size_t len) {
    if (!s && len > 0u) return false;
    size_t i = 0u;
    while (i < len) {
        unsigned char c = (unsigned char)s[i];
        if (c == 0u) return false;
        if (c < 0x80u) {
            i++;
            continue;
        }
        if ((c & 0xE0u) == 0xC0u) {
            if (i + 1u >= len) return false;
            unsigned char c1 = (unsigned char)s[i + 1u];
            if ((c1 & 0xC0u) != 0x80u) return false;
            uint32_t cp = ((uint32_t)(c & 0x1Fu) << 6) | (uint32_t)(c1 & 0x3Fu);
            if (cp < 0x80u) return false; /* overlong */
            i += 2u;
        } else if ((c & 0xF0u) == 0xE0u) {
            if (i + 2u >= len) return false;
            unsigned char c1 = (unsigned char)s[i + 1u];
            unsigned char c2 = (unsigned char)s[i + 2u];
            if ((c1 & 0xC0u) != 0x80u || (c2 & 0xC0u) != 0x80u) return false;
            uint32_t cp = ((uint32_t)(c & 0x0Fu) << 12) |
                          ((uint32_t)(c1 & 0x3Fu) << 6) |
                          (uint32_t)(c2 & 0x3Fu);
            if (cp < 0x800u || (cp >= 0xD800u && cp <= 0xDFFFu)) return false;
            i += 3u;
        } else if ((c & 0xF8u) == 0xF0u) {
            if (i + 3u >= len) return false;
            unsigned char c1 = (unsigned char)s[i + 1u];
            unsigned char c2 = (unsigned char)s[i + 2u];
            unsigned char c3 = (unsigned char)s[i + 3u];
            if ((c1 & 0xC0u) != 0x80u || (c2 & 0xC0u) != 0x80u || (c3 & 0xC0u) != 0x80u) {
                return false;
            }
            uint32_t cp = ((uint32_t)(c & 0x07u) << 18) |
                          ((uint32_t)(c1 & 0x3Fu) << 12) |
                          ((uint32_t)(c2 & 0x3Fu) << 6) |
                          (uint32_t)(c3 & 0x3Fu);
            if (cp < 0x10000u || cp > 0x10FFFFu) return false;
            i += 4u;
        } else {
            return false;
        }
    }
    return true;
}

/* Refuse symlinks; create directory 0700 if absent. */
static int hub_ensure_dir(const char *path) {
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
        if (errno == EEXIST && lstat(path, &sb) == 0 &&
            !S_ISLNK(sb.st_mode) && S_ISDIR(sb.st_mode)) {
            return 0;
        }
        return -1;
    }
    return 0;
}

static int hub_fsync_dir(const char *dir_path) {
    int dfd = open(dir_path, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
    if (dfd < 0) return -1;
    int rc = fsync(dfd);
    int saved = errno;
    (void)close(dfd);
    errno = saved;
    return rc;
}

static int hub_write_all_fd(int fd, const void *buf, size_t len) {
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

/* Atomic file write: O_CREAT|O_EXCL|O_NOFOLLOW temp + write + fsync + close + rename + dir fsync. */
static TriPiHubError hub_write_file_atomic(const char *dir_path,
                                           const char *dst_path,
                                           uint64_t seq,
                                           const void *data, size_t len,
                                           bool do_sync,
                                           char *err_buf, size_t err_cap) {
    char tmp_path[TRIPI_HUB_MAX_PATH_LEN];
    int n = snprintf(tmp_path, sizeof(tmp_path), "%s/.tmp-%d-%" PRIu64 ".part",
                     dir_path, (int)getpid(), seq);
    if (n <= 0 || (size_t)n >= sizeof(tmp_path)) {
        hub_set_err(err_buf, err_cap, "atomic temp path overflow");
        return TRIPI_HUB_ERR_IO;
    }

    int fd = open(tmp_path, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
    if (fd < 0) {
        int saved = errno;
        hub_set_err(err_buf, err_cap, "open temp file failed: %s", strerror(saved));
        return (saved == ENOSPC || saved == EDQUOT) ? TRIPI_HUB_ERR_DISK_FULL : TRIPI_HUB_ERR_IO;
    }

    if (len > 0u && hub_write_all_fd(fd, data, len) != 0) {
        int saved = errno;
        (void)close(fd);
        (void)unlink(tmp_path);
        hub_set_err(err_buf, err_cap, "write temp file failed: %s", strerror(saved));
        return (saved == ENOSPC || saved == EDQUOT) ? TRIPI_HUB_ERR_DISK_FULL : TRIPI_HUB_ERR_IO;
    }

    if (do_sync && fsync(fd) != 0) {
        int saved = errno;
        (void)close(fd);
        (void)unlink(tmp_path);
        hub_set_err(err_buf, err_cap, "fsync temp file failed: %s", strerror(saved));
        return (saved == ENOSPC || saved == EDQUOT) ? TRIPI_HUB_ERR_DISK_FULL : TRIPI_HUB_ERR_IO;
    }

    if (close(fd) != 0) {
        int saved = errno;
        (void)unlink(tmp_path);
        hub_set_err(err_buf, err_cap, "close temp file failed: %s", strerror(saved));
        return (saved == ENOSPC || saved == EDQUOT) ? TRIPI_HUB_ERR_DISK_FULL : TRIPI_HUB_ERR_IO;
    }

    if (rename(tmp_path, dst_path) != 0) {
        int saved = errno;
        (void)unlink(tmp_path);
        hub_set_err(err_buf, err_cap, "atomic rename failed: %s", strerror(saved));
        return (saved == ENOSPC || saved == EDQUOT) ? TRIPI_HUB_ERR_DISK_FULL : TRIPI_HUB_ERR_IO;
    }

    if (do_sync) {
        (void)hub_fsync_dir(dir_path);
    }
    return TRIPI_HUB_OK;
}

static char *hub_read_bounded_file(const char *path, size_t max_bytes, size_t *out_len) {
    if (out_len) *out_len = 0u;
    int fd = open(path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) return NULL;
    struct stat sb;
    if (fstat(fd, &sb) != 0 || !S_ISREG(sb.st_mode) ||
        sb.st_size < 0 || (uint64_t)sb.st_size > max_bytes) {
        (void)close(fd);
        return NULL;
    }
    size_t sz = (size_t)sb.st_size;
    char *buf = (char *)malloc(sz + 1u);
    if (!buf) {
        (void)close(fd);
        return NULL;
    }
    size_t off = 0u;
    while (off < sz) {
        ssize_t r = read(fd, buf + off, sz - off);
        if (r < 0) {
            if (errno == EINTR) continue;
            free(buf);
            (void)close(fd);
            return NULL;
        }
        if (r == 0) break;
        off += (size_t)r;
    }
    (void)close(fd);
    buf[off] = '\0';
    if (out_len) *out_len = off;
    return buf;
}

static TriPiHubError hub_map_upload_err(TriPiUploadError uerr) {
    switch (uerr) {
        case TRIPI_UPLOAD_OK:                    return TRIPI_HUB_OK;
        case TRIPI_UPLOAD_ERR_INVALID_ARG:       return TRIPI_HUB_ERR_INVALID_ARG;
        case TRIPI_UPLOAD_ERR_UNAUTHENTICATED:   return TRIPI_HUB_ERR_UNAUTHENTICATED;
        case TRIPI_UPLOAD_ERR_FORBIDDEN:         return TRIPI_HUB_ERR_FORBIDDEN;
        case TRIPI_UPLOAD_ERR_NOT_FOUND:         return TRIPI_HUB_ERR_BLOB_NOT_FOUND;
        case TRIPI_UPLOAD_ERR_TIMEOUT:           return TRIPI_HUB_ERR_TIMEOUT;
        case TRIPI_UPLOAD_ERR_CONFLICT:          return TRIPI_HUB_ERR_CONFLICT;
        case TRIPI_UPLOAD_ERR_STATE:             return TRIPI_HUB_ERR_CONFLICT;
        case TRIPI_UPLOAD_ERR_TOO_LARGE:         return TRIPI_HUB_ERR_TOO_LARGE;
        case TRIPI_UPLOAD_ERR_DIGEST_MISMATCH:   return TRIPI_HUB_ERR_DIGEST_MISMATCH;
        case TRIPI_UPLOAD_ERR_SIZE_MISMATCH:     return TRIPI_HUB_ERR_SIZE_MISMATCH;
        case TRIPI_UPLOAD_ERR_INVALID_CHUNK:     return TRIPI_HUB_ERR_INVALID_ARG;
        case TRIPI_UPLOAD_ERR_FORBIDDEN_TRAILER: return TRIPI_HUB_ERR_INVALID_ARG;
        case TRIPI_UPLOAD_ERR_QUOTA_EXCEEDED:    return TRIPI_HUB_ERR_QUOTA_EXCEEDED;
        case TRIPI_UPLOAD_ERR_DISK_FULL:         return TRIPI_HUB_ERR_DISK_FULL;
        case TRIPI_UPLOAD_ERR_BUSY:              return TRIPI_HUB_ERR_DISABLED;
        case TRIPI_UPLOAD_ERR_IO:                return TRIPI_HUB_ERR_IO;
        case TRIPI_UPLOAD_ERR_OOM:               return TRIPI_HUB_ERR_OOM;
    }
    return TRIPI_HUB_ERR_IO;
}

/* ============================================================================
 * Public Defaults & Status Mapping
 * ============================================================================ */

void tripi_ollama_hub_config_default(TriPiOllamaHubConfig *cfg, const char *store_dir) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->store_dir                = store_dir;
    cfg->enable_adapter_manifests = false;
    cfg->admin_enabled            = false;
    cfg->sync_on_commit           = true;
    cfg->blob_max_bytes           = TRIPI_UPLOAD_DEFAULT_BLOB_MAX_BYTES;
    cfg->blob_quota_bytes         = TRIPI_UPLOAD_DEFAULT_BLOB_QUOTA_BYTES;
    cfg->min_free_disk_bytes      = 0u;
    cfg->catalog_ram_budget_bytes = TRIPI_HUB_DEFAULT_CATALOG_RAM_BYTES;
    cfg->max_blobs                = TRIPI_HUB_MAX_BLOBS_DEFAULT;
    cfg->max_manifests            = TRIPI_HUB_MAX_MANIFESTS_DEFAULT;

    /* Remote hub defaults: strictly OFF, fail-closed, verified HTTPS, pinned digest. */
    cfg->remote.enabled               = false;
    cfg->remote.allow_push            = false;
    cfg->remote.require_https         = true;
    cfg->remote.require_tls_verify    = true;
    cfg->remote.require_pinned_digest = true;
    cfg->remote.enable_resume         = true;
    cfg->remote.max_redirects         = TRIPI_HUB_DEFAULT_MAX_REDIRECTS;
    cfg->remote.timeout_ms            = TRIPI_HUB_DEFAULT_REMOTE_TIMEOUT_MS;
}

int tripi_ollama_hub_error_http_status(TriPiHubError err) {
    switch (err) {
        case TRIPI_HUB_OK:                       return 200;
        case TRIPI_HUB_ERR_INVALID_ARG:          return 400;
        case TRIPI_HUB_ERR_UNAUTHENTICATED:      return 401;
        case TRIPI_HUB_ERR_FORBIDDEN:            return 403;
        case TRIPI_HUB_ERR_NOT_FOUND:            return 404;
        case TRIPI_HUB_ERR_BLOB_NOT_FOUND:       return 404;
        case TRIPI_HUB_ERR_LEASED:               return 409;
        case TRIPI_HUB_ERR_CONFLICT:             return 409;
        case TRIPI_HUB_ERR_TOO_LARGE:            return 413;
        case TRIPI_HUB_ERR_DIGEST_MISMATCH:      return 400;
        case TRIPI_HUB_ERR_SIZE_MISMATCH:        return 400;
        case TRIPI_HUB_ERR_ADAPTER_DISABLED:     return 400;
        case TRIPI_HUB_ERR_ADAPTER_INVALID:      return 400;
        case TRIPI_HUB_ERR_CATALOG_UPDATE:       return 500;
        case TRIPI_HUB_ERR_QUOTA_EXCEEDED:       return 507;
        case TRIPI_HUB_ERR_DISK_FULL:            return 507;
        case TRIPI_HUB_ERR_TIMEOUT:              return 408;
        case TRIPI_HUB_ERR_DISABLED:             return 503;
        case TRIPI_HUB_ERR_REMOTE_DISABLED:      return 503;
        case TRIPI_HUB_ERR_HOST_NOT_ALLOWED:     return 403;
        case TRIPI_HUB_ERR_UNSAFE_URL:           return 400;
        case TRIPI_HUB_ERR_UNPINNED_REF:         return 400;
        case TRIPI_HUB_ERR_TOO_MANY_REDIRECTS:   return 502;
        case TRIPI_HUB_ERR_PUSH_FORBIDDEN:       return 403;
        case TRIPI_HUB_ERR_TRANSFER_INTERRUPTED: return 502;
        case TRIPI_HUB_ERR_REMOTE_ERROR:         return 502;
        case TRIPI_HUB_ERR_CAPACITY:             return 507;
        case TRIPI_HUB_ERR_IO:                   return 500;
        case TRIPI_HUB_ERR_OOM:                  return 500;
    }
    return 500;
}

const char *tripi_ollama_hub_error_str(TriPiHubError err) {
    switch (err) {
        case TRIPI_HUB_OK:                       return "ok";
        case TRIPI_HUB_ERR_INVALID_ARG:          return "invalid_arg";
        case TRIPI_HUB_ERR_UNAUTHENTICATED:      return "unauthenticated";
        case TRIPI_HUB_ERR_FORBIDDEN:            return "forbidden";
        case TRIPI_HUB_ERR_NOT_FOUND:            return "not_found";
        case TRIPI_HUB_ERR_BLOB_NOT_FOUND:       return "blob_not_found";
        case TRIPI_HUB_ERR_LEASED:               return "model_leased";
        case TRIPI_HUB_ERR_CONFLICT:             return "conflict";
        case TRIPI_HUB_ERR_TOO_LARGE:            return "payload_too_large";
        case TRIPI_HUB_ERR_DIGEST_MISMATCH:      return "digest_mismatch";
        case TRIPI_HUB_ERR_SIZE_MISMATCH:        return "size_mismatch";
        case TRIPI_HUB_ERR_ADAPTER_DISABLED:     return "adapter_disabled";
        case TRIPI_HUB_ERR_ADAPTER_INVALID:      return "adapter_invalid";
        case TRIPI_HUB_ERR_CATALOG_UPDATE:       return "catalog_update_failed";
        case TRIPI_HUB_ERR_QUOTA_EXCEEDED:       return "quota_exceeded";
        case TRIPI_HUB_ERR_DISK_FULL:            return "disk_full";
        case TRIPI_HUB_ERR_TIMEOUT:              return "timeout";
        case TRIPI_HUB_ERR_DISABLED:             return "admin_disabled";
        case TRIPI_HUB_ERR_REMOTE_DISABLED:      return "remote_disabled";
        case TRIPI_HUB_ERR_HOST_NOT_ALLOWED:     return "host_not_allowed";
        case TRIPI_HUB_ERR_UNSAFE_URL:           return "unsafe_url";
        case TRIPI_HUB_ERR_UNPINNED_REF:         return "unpinned_ref";
        case TRIPI_HUB_ERR_TOO_MANY_REDIRECTS:   return "too_many_redirects";
        case TRIPI_HUB_ERR_PUSH_FORBIDDEN:       return "push_forbidden";
        case TRIPI_HUB_ERR_TRANSFER_INTERRUPTED: return "transfer_interrupted";
        case TRIPI_HUB_ERR_REMOTE_ERROR:         return "remote_error";
        case TRIPI_HUB_ERR_CAPACITY:             return "capacity_exceeded";
        case TRIPI_HUB_ERR_IO:                   return "io_error";
        case TRIPI_HUB_ERR_OOM:                  return "out_of_memory";
    }
    return "unknown";
}

/* ============================================================================
 * Pure Strict Validators: Digest, Blob Path, Model Name, SSRF & Remote URL
 * ============================================================================ */

TriPiHubError tripi_ollama_hub_validate_digest(const char *s, size_t len,
                                               uint8_t out_bytes[TRIPI_SHA256_BYTES],
                                               char out_hex[TRIPI_SHA256_HEX]) {
    if (!s || len != TRIPI_HUB_DIGEST_LEN) {
        return TRIPI_HUB_ERR_INVALID_ARG;
    }
    if (memcmp(s, "sha256:", 7u) != 0) {
        return TRIPI_HUB_ERR_INVALID_ARG;
    }
    const char *p = s + 7u;
    uint8_t bytes[TRIPI_SHA256_BYTES];
    for (size_t i = 0u; i < TRIPI_SHA256_BYTES; i++) {
        int hi = hub_lower_hex_val(p[i * 2u]);
        int lo = hub_lower_hex_val(p[i * 2u + 1u]);
        if (hi < 0 || lo < 0) return TRIPI_HUB_ERR_INVALID_ARG;
        bytes[i] = (uint8_t)((hi << 4) | lo);
    }
    if (out_bytes) memcpy(out_bytes, bytes, TRIPI_SHA256_BYTES);
    if (out_hex) {
        memcpy(out_hex, p, 64u);
        out_hex[64] = '\0';
    }
    return TRIPI_HUB_OK;
}

TriPiHubError tripi_ollama_hub_validate_blob_path(const char *http_path,
                                                  char out_digest[TRIPI_HUB_DIGEST_BUF],
                                                  char out_hex[TRIPI_SHA256_HEX],
                                                  char *err_buf, size_t err_cap) {
    static const char kPrefix[] = "/api/blobs/";
    if (out_digest) out_digest[0] = '\0';
    if (out_hex) out_hex[0] = '\0';

    if (!http_path || strncmp(http_path, kPrefix, sizeof(kPrefix) - 1u) != 0) {
        hub_set_err(err_buf, err_cap, "invalid blob path prefix");
        return TRIPI_HUB_ERR_INVALID_ARG;
    }
    const char *dig = http_path + (sizeof(kPrefix) - 1u);
    size_t dlen = strlen(dig);
    if (dlen != TRIPI_HUB_DIGEST_LEN ||
        memchr(dig, '/', dlen) != NULL ||
        memchr(dig, '\\', dlen) != NULL ||
        memchr(dig, '?', dlen) != NULL ||
        memchr(dig, '#', dlen) != NULL ||
        memchr(dig, '%', dlen) != NULL) {
        hub_set_err(err_buf, err_cap,
                    "invalid blob digest path (expected exact /api/blobs/sha256:<64-lowercase-hex>)");
        return TRIPI_HUB_ERR_INVALID_ARG;
    }
    char hex[TRIPI_SHA256_HEX];
    if (tripi_ollama_hub_validate_digest(dig, dlen, NULL, hex) != TRIPI_HUB_OK) {
        hub_set_err(err_buf, err_cap,
                    "malformed blob digest (must be strict sha256:<64-lowercase-hex>)");
        return TRIPI_HUB_ERR_INVALID_ARG;
    }
    if (out_digest) {
        memcpy(out_digest, dig, TRIPI_HUB_DIGEST_LEN);
        out_digest[TRIPI_HUB_DIGEST_LEN] = '\0';
    }
    if (out_hex) {
        memcpy(out_hex, hex, TRIPI_SHA256_HEX);
    }
    return TRIPI_HUB_OK;
}

TriPiHubError tripi_ollama_hub_validate_model_name(const char *name, size_t len,
                                                   char *out_canonical, size_t out_cap,
                                                   char *err_buf, size_t err_cap) {
    if (out_canonical && out_cap > 0u) out_canonical[0] = '\0';
    if (!name || len == 0u) {
        hub_set_err(err_buf, err_cap, "model name must not be empty");
        return TRIPI_HUB_ERR_INVALID_ARG;
    }
    if (name[0] == '.' || name[0] == ':' || name[len - 1u] == ':') {
        hub_set_err(err_buf, err_cap, "model name must not start with '.' or start/end with ':'");
        return TRIPI_HUB_ERR_INVALID_ARG;
    }
    if (tripi_model_id_validate(name, len, err_buf, err_cap) != 0) {
        return TRIPI_HUB_ERR_INVALID_ARG;
    }

    /* Count colons: allow at most one tag colon (and never before a '/'). */
    const char *colon = (const char *)memchr(name, ':', len);
    bool has_tag = false;
    if (colon) {
        size_t cpos = (size_t)(colon - name);
        if (memchr(colon + 1, ':', len - cpos - 1u) != NULL) {
            hub_set_err(err_buf, err_cap, "model name must contain at most one ':' tag separator");
            return TRIPI_HUB_ERR_INVALID_ARG;
        }
        if (memchr(colon + 1, '/', len - cpos - 1u) != NULL) {
            hub_set_err(err_buf, err_cap, "model tag must not contain '/'");
            return TRIPI_HUB_ERR_INVALID_ARG;
        }
        if (cpos == 0u || cpos + 1u >= len) {
            hub_set_err(err_buf, err_cap, "model name or tag around ':' must not be empty");
            return TRIPI_HUB_ERR_INVALID_ARG;
        }
        has_tag = true;
    }

    size_t canon_len = has_tag ? len : (len + 7u); /* append ":latest" */
    if (canon_len > TRIPI_HUB_MAX_MODEL_NAME_LEN) {
        hub_set_err(err_buf, err_cap, "canonical model name exceeds %u bytes",
                    (unsigned)TRIPI_HUB_MAX_MODEL_NAME_LEN);
        return TRIPI_HUB_ERR_INVALID_ARG;
    }
    if (out_canonical) {
        if (out_cap <= canon_len) {
            hub_set_err(err_buf, err_cap, "model name output buffer too small");
            return TRIPI_HUB_ERR_INVALID_ARG;
        }
        memcpy(out_canonical, name, len);
        if (!has_tag) {
            memcpy(out_canonical + len, ":latest", 7u);
        }
        out_canonical[canon_len] = '\0';
    }
    return TRIPI_HUB_OK;
}

/* Strip trailing ":latest" into out_bare (returns true if stripped). */
static bool hub_strip_latest_tag(const char *canonical, char *out_bare, size_t cap) {
    size_t len = strlen(canonical);
    if (len > 7u && memcmp(canonical + len - 7u, ":latest", 7u) == 0) {
        size_t blen = len - 7u;
        if (blen < cap) {
            memcpy(out_bare, canonical, blen);
            out_bare[blen] = '\0';
            return true;
        }
    }
    if (cap > 0u) out_bare[0] = '\0';
    return false;
}

/* Check if an IPv4 address (host byte order) is private, loopback, link-local, CGNAT,
 * multicast, unspecified, or reserved. */
static bool hub_ipv4_is_blocked(uint32_t ip) {
    uint8_t a = (uint8_t)((ip >> 24) & 0xFFu);
    uint8_t b = (uint8_t)((ip >> 16) & 0xFFu);
    uint8_t c = (uint8_t)((ip >> 8)  & 0xFFu);

    if (a == 0u) return true;                               /* 0.0.0.0/8 unspecified */
    if (a == 10u) return true;                              /* 10.0.0.0/8 RFC1918 */
    if (a == 100u && (b >= 64u && b <= 127u)) return true;  /* 100.64.0.0/10 CGNAT */
    if (a == 127u) return true;                             /* 127.0.0.0/8 loopback */
    if (a == 169u && b == 254u) return true;                /* 169.254.0.0/16 link-local/IMDS */
    if (a == 172u && (b >= 16u && b <= 31u)) return true;   /* 172.16.0.0/12 RFC1918 */
    if (a == 192u && b == 0u && c == 0u) return true;       /* 192.0.0.0/24 IETF */
    if (a == 192u && b == 0u && c == 2u) return true;       /* 192.0.2.0/24 TEST-NET-1 */
    if (a == 192u && b == 88u && c == 99u) return true;     /* 192.88.99.0/24 6to4 relay */
    if (a == 192u && b == 168u) return true;                /* 192.168.0.0/16 RFC1918 */
    if (a == 198u && (b == 18u || b == 19u)) return true;   /* 198.18.0.0/15 benchmark */
    if (a == 198u && b == 51u && c == 100u) return true;    /* 198.51.100.0/24 TEST-NET-2 */
    if (a == 203u && b == 0u && c == 113u) return true;     /* 203.0.113.0/24 TEST-NET-3 */
    if (a >= 224u) return true;                             /* 224.0.0.0/4 multicast + 240/4 reserved */
    return false;
}

/* Detect non-standard numeric/octal/hex IPv4 obfuscation tricks (e.g. 0x7f000001, 2130706433, 0177.0.0.1). */
static bool hub_looks_like_obfuscated_ip(const char *host) {
    if (!host || !host[0]) return true;
    /* All-hex / all-decimal integer hostnames (no real TLD is purely digits or 0x...) */
    if (host[0] == '0' && (host[1] == 'x' || host[1] == 'X')) {
        bool all_hex = true;
        for (size_t i = 2u; host[i]; i++) {
            if (!isxdigit((unsigned char)host[i]) && host[i] != '.') {
                all_hex = false;
                break;
            }
        }
        if (all_hex) return true;
    }
    /* Check if every dot-separated label starts with a digit or consists only of digits/hex. */
    const char *p = host;
    bool all_numeric_labels = true;
    while (*p) {
        const char *dot = strchr(p, '.');
        size_t llen = dot ? (size_t)(dot - p) : strlen(p);
        if (llen == 0u) return true; /* empty label */
        bool label_num = true;
        if (llen > 2u && p[0] == '0' && (p[1] == 'x' || p[1] == 'X')) {
            for (size_t i = 2u; i < llen; i++) {
                if (!isxdigit((unsigned char)p[i])) { label_num = false; break; }
            }
        } else {
            for (size_t i = 0u; i < llen; i++) {
                if (!isdigit((unsigned char)p[i])) { label_num = false; break; }
            }
        }
        if (!label_num) {
            all_numeric_labels = false;
            break;
        }
        if (!dot) break;
        p = dot + 1;
    }
    return all_numeric_labels;
}

bool tripi_ollama_hub_is_ssrf_ip(const char *ip_str) {
    if (!ip_str || ip_str[0] == '\0') return true;
    size_t len = strlen(ip_str);
    if (len > 63u) return true;

    /* Strip optional IPv6 brackets */
    char clean[64];
    if (ip_str[0] == '[' && ip_str[len - 1u] == ']' && len > 2u) {
        memcpy(clean, ip_str + 1u, len - 2u);
        clean[len - 2u] = '\0';
    } else {
        memcpy(clean, ip_str, len + 1u);
    }

    /* Reject IPv6 zone IDs (fe80::1%eth0) */
    if (strchr(clean, '%') != NULL) return true;

    struct in_addr v4;
    if (inet_pton(AF_INET, clean, &v4) == 1) {
        /* Reject non-canonical IPv4 octets with leading zeros */
        char canon[INET_ADDRSTRLEN];
        if (!inet_ntop(AF_INET, &v4, canon, sizeof(canon)) || strcmp(clean, canon) != 0) {
            return true;
        }
        return hub_ipv4_is_blocked(ntohl(v4.s_addr));
    }

    struct in6_addr v6;
    if (inet_pton(AF_INET6, clean, &v6) == 1) {
        const uint8_t *b = v6.s6_addr;
        /* Unspecified ::, loopback ::1, deprecated IPv4-compatible ::/96 */
        bool first12_zero = true;
        for (int i = 0; i < 12; i++) {
            if (b[i] != 0u) { first12_zero = false; break; }
        }
        if (first12_zero) return true;

        /* Reject ALL IPv4-mapped IPv6 ::ffff:0:0/96 (fail-closed) */
        bool first10_zero = true;
        for (int i = 0; i < 10; i++) {
            if (b[i] != 0u) { first10_zero = false; break; }
        }
        if (first10_zero && b[10] == 0xFFu && b[11] == 0xFFu) return true;

        /* Reject IPv4-translated RFC 2765 ::ffff:0:0:0/96 */
        bool first8_zero = true;
        for (int i = 0; i < 8; i++) {
            if (b[i] != 0u) { first8_zero = false; break; }
        }
        if (first8_zero && b[8] == 0xFFu && b[9] == 0xFFu && b[10] == 0u && b[11] == 0u) {
            return true;
        }

        /* Reject NAT64 64:ff9b::/32 (64:ff9b::/96 & 64:ff9b:1::/48) */
        if (b[0] == 0x00u && b[1] == 0x64u && b[2] == 0xFFu && b[3] == 0x9Bu) return true;

        /* Reject discard-only 100::/64 */
        if (b[0] == 0x01u && b[1] == 0x00u && b[2] == 0u && b[3] == 0u &&
            b[4] == 0u && b[5] == 0u && b[6] == 0u && b[7] == 0u) {
            return true;
        }

        /* Unique local fc00::/7 */
        if ((b[0] & 0xFEu) == 0xFCu) return true;

        /* Link-local fe80::/10 & deprecated site-local fec0::/10 */
        if (b[0] == 0xFEu && (b[1] & 0x80u) == 0x80u) return true;

        /* Multicast ff00::/8 */
        if (b[0] == 0xFFu) return true;

        /* 2001:db8::/32 documentation, 2001::/32 Teredo, 2001:2::/48 BMWG, 2001:10::/28 & 2001:20::/28 ORCHID */
        if (b[0] == 0x20u && b[1] == 0x01u) {
            if (b[2] == 0x0Du && b[3] == 0xB8u) return true;
            if (b[2] == 0x00u && b[3] == 0x00u) return true;
            if (b[2] == 0x00u && b[3] == 0x02u && b[4] == 0x00u && b[5] == 0x00u) return true;
            if (b[2] == 0x00u && ((b[3] & 0xF0u) == 0x10u || (b[3] & 0xF0u) == 0x20u)) return true;
        }

        /* 6to4 2002::/16 (embeds IPv4 in bits 16..47) */
        if (b[0] == 0x20u && b[1] == 0x02u) return true;

        /* Fail-closed global-unicast allowlist: ONLY 2000::/3 is publicly routable */
        if ((b[0] & 0xE0u) != 0x20u) return true;
        return false;
    }

    /* Fail closed on unparseable or obfuscated IP strings */
    return true;
}

static bool hub_host_is_local_domain(const char *host_lower) {
    if (strcmp(host_lower, "localhost") == 0 ||
        strcmp(host_lower, "ip6-localhost") == 0 ||
        strcmp(host_lower, "ip6-loopback") == 0 ||
        strcmp(host_lower, "instance-data") == 0 ||
        strcmp(host_lower, "metadata.google.internal") == 0) {
        return true;
    }
    size_t len = strlen(host_lower);
    if (len > 10u && strcmp(host_lower + len - 10u, ".localhost") == 0) return true;
    if (len > 6u && strcmp(host_lower + len - 6u, ".local") == 0) return true;
    if (len > 12u && strcmp(host_lower + len - 12u, ".localdomain") == 0) return true;
    if (len > 9u && strcmp(host_lower + len - 9u, ".internal") == 0) return true;
    if (len > 10u && strcmp(host_lower + len - 10u, ".home.arpa") == 0) return true;
    if (len > 5u && strcmp(host_lower + len - 5u, ".arpa") == 0) return true;
    return false;
}

static bool hub_host_in_list(const char hosts[][TRIPI_HUB_MAX_HOST_LEN + 1u],
                             size_t n_hosts,
                             const char *host_lower,
                             uint16_t port) {
    char host_with_port[TRIPI_HUB_MAX_HOST_LEN + 16u];
    (void)snprintf(host_with_port, sizeof(host_with_port), "%s:%u",
                   host_lower, (unsigned)port);
    for (size_t i = 0u; i < n_hosts; i++) {
        if (hosts[i][0] == '\0') continue;
        if (hub_ascii_ieq(hosts[i], host_with_port)) return true;
        if (port == 443u && hub_ascii_ieq(hosts[i], host_lower)) return true;
    }
    return false;
}

TriPiHubError tripi_ollama_hub_validate_remote_url(const TriPiHubRemoteConfig *rcfg,
                                                   const char *url,
                                                   char *out_host, size_t host_cap,
                                                   uint16_t *out_port,
                                                   char *err_buf, size_t err_cap) {
    if (out_host && host_cap > 0u) out_host[0] = '\0';
    if (out_port) *out_port = 0u;
    if (!url || url[0] == '\0') {
        hub_set_err(err_buf, err_cap, "remote URL must not be empty");
        return TRIPI_HUB_ERR_UNSAFE_URL;
    }
    size_t ulen = strlen(url);
    if (ulen >= TRIPI_HUB_MAX_URL_LEN) {
        hub_set_err(err_buf, err_cap, "remote URL exceeds maximum length");
        return TRIPI_HUB_ERR_UNSAFE_URL;
    }

    /* Reject control chars, spaces, backslashes, fragments. */
    for (size_t i = 0u; i < ulen; i++) {
        unsigned char c = (unsigned char)url[i];
        if (c <= 0x20u || c >= 0x7Fu || c == '\\' || c == '#') {
            hub_set_err(err_buf, err_cap, "remote URL contains forbidden character");
            return TRIPI_HUB_ERR_UNSAFE_URL;
        }
    }

    const char *scheme_end = strstr(url, "://");
    if (!scheme_end || scheme_end == url) {
        hub_set_err(err_buf, err_cap, "remote URL missing scheme");
        return TRIPI_HUB_ERR_UNSAFE_URL;
    }
    size_t scheme_len = (size_t)(scheme_end - url);
    bool is_https = hub_ascii_ieq_n(url, scheme_len, "https");
    bool is_http  = hub_ascii_ieq_n(url, scheme_len, "http");
    bool req_https = rcfg ? rcfg->require_https : true;
    if (!is_https && (req_https || !is_http)) {
        hub_set_err(err_buf, err_cap, "remote hub requires verified https:// URL scheme");
        return TRIPI_HUB_ERR_UNSAFE_URL;
    }

    const char *auth_start = scheme_end + 3;
    const char *auth_end = auth_start;
    while (*auth_end && *auth_end != '/' && *auth_end != '?') auth_end++;
    size_t auth_len = (size_t)(auth_end - auth_start);
    if (auth_len == 0u || auth_len > TRIPI_HUB_MAX_HOST_LEN + 8u) {
        hub_set_err(err_buf, err_cap, "remote URL has empty or oversized authority");
        return TRIPI_HUB_ERR_UNSAFE_URL;
    }

    /* Reject embedded userinfo (user:pass@host) to prevent credential/host smuggling. */
    if (memchr(auth_start, '@', auth_len) != NULL) {
        hub_set_err(err_buf, err_cap, "remote URL must not include userinfo (@)");
        return TRIPI_HUB_ERR_UNSAFE_URL;
    }

    /* Reject IPv6 bracket literals with SSRF or malformed brackets. */
    char host_raw[TRIPI_HUB_MAX_HOST_LEN + 1u];
    uint16_t port = is_https ? 443u : 80u;
    if (auth_start[0] == '[') {
        const char *rb = (const char *)memchr(auth_start, ']', auth_len);
        if (!rb || rb == auth_start + 1) {
            hub_set_err(err_buf, err_cap, "malformed IPv6 host in remote URL");
            return TRIPI_HUB_ERR_UNSAFE_URL;
        }
        size_t hlen = (size_t)(rb - auth_start + 1);
        if (hlen > TRIPI_HUB_MAX_HOST_LEN) {
            hub_set_err(err_buf, err_cap, "host too long");
            return TRIPI_HUB_ERR_UNSAFE_URL;
        }
        memcpy(host_raw, auth_start, hlen);
        host_raw[hlen] = '\0';
        const char *after = rb + 1;
        if (after < auth_end) {
            if (*after != ':' || after + 1 >= auth_end) {
                hub_set_err(err_buf, err_cap, "malformed port after IPv6 host");
                return TRIPI_HUB_ERR_UNSAFE_URL;
            }
            unsigned long pv = 0u;
            for (const char *q = after + 1; q < auth_end; q++) {
                if (!isdigit((unsigned char)*q)) {
                    hub_set_err(err_buf, err_cap, "non-numeric port in remote URL");
                    return TRIPI_HUB_ERR_UNSAFE_URL;
                }
                pv = pv * 10u + (unsigned long)(*q - '0');
                if (pv > 65535u) {
                    hub_set_err(err_buf, err_cap, "port out of range");
                    return TRIPI_HUB_ERR_UNSAFE_URL;
                }
            }
            if (pv == 0u) {
                hub_set_err(err_buf, err_cap, "port 0 not allowed");
                return TRIPI_HUB_ERR_UNSAFE_URL;
            }
            port = (uint16_t)pv;
        }
    } else {
        const char *colon = (const char *)memchr(auth_start, ':', auth_len);
        size_t hlen = colon ? (size_t)(colon - auth_start) : auth_len;
        if (hlen == 0u || hlen > TRIPI_HUB_MAX_HOST_LEN) {
            hub_set_err(err_buf, err_cap, "empty or oversized hostname in remote URL");
            return TRIPI_HUB_ERR_UNSAFE_URL;
        }
        for (size_t i = 0u; i < hlen; i++) {
            unsigned char c = (unsigned char)auth_start[i];
            if (!isalnum(c) && c != '.' && c != '-') {
                hub_set_err(err_buf, err_cap, "invalid hostname character in remote URL");
                return TRIPI_HUB_ERR_UNSAFE_URL;
            }
            host_raw[i] = (char)tolower(c);
        }
        host_raw[hlen] = '\0';
        if (host_raw[0] == '.' || host_raw[0] == '-' ||
            host_raw[hlen - 1u] == '.' || host_raw[hlen - 1u] == '-' ||
            strstr(host_raw, "..") != NULL) {
            hub_set_err(err_buf, err_cap, "malformed hostname in remote URL");
            return TRIPI_HUB_ERR_UNSAFE_URL;
        }
        if (colon) {
            const char *pstr = colon + 1;
            if (pstr >= auth_end) {
                hub_set_err(err_buf, err_cap, "empty port in remote URL");
                return TRIPI_HUB_ERR_UNSAFE_URL;
            }
            unsigned long pv = 0u;
            for (const char *q = pstr; q < auth_end; q++) {
                if (!isdigit((unsigned char)*q)) {
                    hub_set_err(err_buf, err_cap, "non-numeric port in remote URL");
                    return TRIPI_HUB_ERR_UNSAFE_URL;
                }
                pv = pv * 10u + (unsigned long)(*q - '0');
                if (pv > 65535u) {
                    hub_set_err(err_buf, err_cap, "port out of range");
                    return TRIPI_HUB_ERR_UNSAFE_URL;
                }
            }
            if (pv == 0u) {
                hub_set_err(err_buf, err_cap, "port 0 not allowed");
                return TRIPI_HUB_ERR_UNSAFE_URL;
            }
            port = (uint16_t)pv;
        }
    }

    /* SSRF checks on host literal / local domains. */
    if (hub_host_is_local_domain(host_raw)) {
        hub_set_err(err_buf, err_cap, "remote host '%s' blocked by SSRF policy", host_raw);
        return TRIPI_HUB_ERR_UNSAFE_URL;
    }
    struct in_addr v4chk;
    struct in6_addr v6chk;
    char v6strip[TRIPI_HUB_MAX_HOST_LEN + 1u];
    bool is_ip_lit = false;
    if (host_raw[0] == '[') {
        size_t hl = strlen(host_raw);
        if (hl > 2u && hl - 2u < sizeof(v6strip)) {
            memcpy(v6strip, host_raw + 1u, hl - 2u);
            v6strip[hl - 2u] = '\0';
            is_ip_lit = (inet_pton(AF_INET6, v6strip, &v6chk) == 1);
        }
        if (!is_ip_lit || tripi_ollama_hub_is_ssrf_ip(host_raw)) {
            hub_set_err(err_buf, err_cap, "IPv6 host '%s' blocked by SSRF policy", host_raw);
            return TRIPI_HUB_ERR_UNSAFE_URL;
        }
    } else if (inet_pton(AF_INET, host_raw, &v4chk) == 1 || hub_looks_like_obfuscated_ip(host_raw)) {
        if (tripi_ollama_hub_is_ssrf_ip(host_raw)) {
            hub_set_err(err_buf, err_cap, "IP host '%s' blocked by SSRF policy", host_raw);
            return TRIPI_HUB_ERR_UNSAFE_URL;
        }
    }

    /* Enforce non-empty trusted host allowlist (fail-closed!). */
    if (rcfg) {
        if (rcfg->n_allowed_hosts == 0u ||
            !hub_host_in_list(rcfg->allowed_hosts, rcfg->n_allowed_hosts, host_raw, port)) {
            hub_set_err(err_buf, err_cap,
                        "remote host '%s:%u' is not in trusted host allowlist",
                        host_raw, (unsigned)port);
            return TRIPI_HUB_ERR_HOST_NOT_ALLOWED;
        }
    }

    if (out_host && host_cap > 0u) {
        size_t hl = strlen(host_raw);
        if (hl >= host_cap) {
            hub_set_err(err_buf, err_cap, "host output buffer too small");
            return TRIPI_HUB_ERR_INVALID_ARG;
        }
        memcpy(out_host, host_raw, hl + 1u);
    }
    if (out_port) *out_port = port;
    return TRIPI_HUB_OK;
}

/* ============================================================================
 * Bounded Modelfile Parser (Fuzz-Safe, Zero Disk/Network I/O)
 * ============================================================================ */

void tripi_ollama_hub_parsed_modelfile_free(TriPiHubParsedModelfile *mf) {
    if (!mf) return;
    free(mf->tmpl);
    free(mf->system_prompt);
    free(mf->license_text);
    memset(mf, 0, sizeof(*mf));
}

void tripi_ollama_hub_manifest_free(TriPiHubManifest *m) {
    if (!m) return;
    free(m->tmpl);
    free(m->system_prompt);
    free(m->license_text);
    memset(m, 0, sizeof(*m));
}

static bool hub_parse_exact_f32(const char *s, float *out) {
    if (!s || !s[0]) return false;
    char *end = NULL;
    errno = 0;
    double v = strtod(s, &end);
    if (errno != 0 || end == s || *end != '\0' || !isfinite(v)) return false;
    float fv = (float)v;
    if (!isfinite(fv)) return false;
    *out = fv;
    return true;
}

static bool hub_parse_exact_i64(const char *s, int64_t *out) {
    if (!s || !s[0]) return false;
    char *end = NULL;
    errno = 0;
    long long v = strtoll(s, &end, 10);
    if (errno != 0 || end == s || *end != '\0') return false;
    *out = (int64_t)v;
    return true;
}

static TriPiHubError hub_apply_parameter_kv(TriPiHubParameters *p,
                                            const char *key, const char *val,
                                            char *err_buf, size_t err_cap) {
    if (!key || !key[0] || !val || !val[0]) {
        hub_set_err(err_buf, err_cap, "PARAMETER requires non-empty key and value");
        return TRIPI_HUB_ERR_INVALID_ARG;
    }
    if (hub_ascii_ieq(key, "temperature")) {
        float v = 0.0f;
        if (!hub_parse_exact_f32(val, &v) || v < 0.0f || v > 100.0f) {
            hub_set_err(err_buf, err_cap, "invalid PARAMETER temperature '%s' (range [0, 100])", val);
            return TRIPI_HUB_ERR_INVALID_ARG;
        }
        p->has_temperature = true;
        p->temperature = v;
        return TRIPI_HUB_OK;
    }
    if (hub_ascii_ieq(key, "top_k")) {
        int64_t v = 0;
        if (!hub_parse_exact_i64(val, &v) || v < 0 || v > 1048576) {
            hub_set_err(err_buf, err_cap, "invalid PARAMETER top_k '%s'", val);
            return TRIPI_HUB_ERR_INVALID_ARG;
        }
        p->has_top_k = true;
        p->top_k = (int32_t)v;
        return TRIPI_HUB_OK;
    }
    if (hub_ascii_ieq(key, "top_p")) {
        float v = 0.0f;
        if (!hub_parse_exact_f32(val, &v) || v <= 0.0f || v > 1.0f) {
            hub_set_err(err_buf, err_cap, "invalid PARAMETER top_p '%s' (range (0, 1])", val);
            return TRIPI_HUB_ERR_INVALID_ARG;
        }
        p->has_top_p = true;
        p->top_p = v;
        return TRIPI_HUB_OK;
    }
    if (hub_ascii_ieq(key, "min_p")) {
        float v = 0.0f;
        if (!hub_parse_exact_f32(val, &v) || v < 0.0f || v > 1.0f) {
            hub_set_err(err_buf, err_cap, "invalid PARAMETER min_p '%s' (range [0, 1])", val);
            return TRIPI_HUB_ERR_INVALID_ARG;
        }
        p->has_min_p = true;
        p->min_p = v;
        return TRIPI_HUB_OK;
    }
    if (hub_ascii_ieq(key, "repeat_penalty")) {
        float v = 0.0f;
        if (!hub_parse_exact_f32(val, &v) || v < 1.0f || v > 100.0f) {
            hub_set_err(err_buf, err_cap, "invalid PARAMETER repeat_penalty '%s' (range [1, 100])", val);
            return TRIPI_HUB_ERR_INVALID_ARG;
        }
        p->has_repeat_penalty = true;
        p->repeat_penalty = v;
        return TRIPI_HUB_OK;
    }
    if (hub_ascii_ieq(key, "seed")) {
        int64_t v = 0;
        if (!hub_parse_exact_i64(val, &v) || v < -1) {
            hub_set_err(err_buf, err_cap, "invalid PARAMETER seed '%s'", val);
            return TRIPI_HUB_ERR_INVALID_ARG;
        }
        p->has_seed = true;
        p->seed = v;
        return TRIPI_HUB_OK;
    }
    if (hub_ascii_ieq(key, "num_ctx")) {
        int64_t v = 0;
        if (!hub_parse_exact_i64(val, &v) || v < 1 || v > TRIPI_CATALOG_MAX_TMAX) {
            hub_set_err(err_buf, err_cap, "invalid PARAMETER num_ctx '%s'", val);
            return TRIPI_HUB_ERR_INVALID_ARG;
        }
        p->has_num_ctx = true;
        p->num_ctx = (int32_t)v;
        return TRIPI_HUB_OK;
    }
    if (hub_ascii_ieq(key, "num_predict")) {
        int64_t v = 0;
        if (!hub_parse_exact_i64(val, &v) || v < -2 || v > TRIPI_CATALOG_MAX_TMAX) {
            hub_set_err(err_buf, err_cap, "invalid PARAMETER num_predict '%s'", val);
            return TRIPI_HUB_ERR_INVALID_ARG;
        }
        p->has_num_predict = true;
        p->num_predict = (int32_t)v;
        return TRIPI_HUB_OK;
    }
    if (hub_ascii_ieq(key, "stop")) {
        size_t vlen = strlen(val);
        if (vlen >= 2u && val[0] == '"' && val[vlen - 1u] == '"') {
            val++;
            vlen -= 2u;
        }
        if (vlen == 0u || vlen >= TRIPI_HUB_MAX_STOP_LEN) {
            hub_set_err(err_buf, err_cap, "invalid PARAMETER stop length");
            return TRIPI_HUB_ERR_INVALID_ARG;
        }
        if (p->n_stops >= TRIPI_HUB_MAX_STOPS) {
            hub_set_err(err_buf, err_cap, "too many stop sequences (max %u)",
                        (unsigned)TRIPI_HUB_MAX_STOPS);
            return TRIPI_HUB_ERR_INVALID_ARG;
        }
        memcpy(p->stops[p->n_stops], val, vlen);
        p->stops[p->n_stops][vlen] = '\0';
        p->n_stops++;
        return TRIPI_HUB_OK;
    }

    hub_set_err(err_buf, err_cap, "unknown PARAMETER '%s'", key);
    return TRIPI_HUB_ERR_INVALID_ARG;
}

/* Parse a Modelfile string argument starting at src[*io_pos]:
 * supports triple-quoted """...""" (spanning lines), single-line "...", or unquoted to EOL. */
static TriPiHubError hub_mf_parse_string_arg(const char *src, size_t len,
                                             size_t *io_pos, size_t *io_lines,
                                             size_t max_val_bytes,
                                             char **out_str,
                                             char *err_buf, size_t err_cap) {
    size_t pos = *io_pos;
    while (pos < len && (src[pos] == ' ' || src[pos] == '\t')) pos++;
    if (pos >= len || src[pos] == '\n' || src[pos] == '\r') {
        hub_set_err(err_buf, err_cap, "missing Modelfile directive argument");
        return TRIPI_HUB_ERR_INVALID_ARG;
    }

    if (pos + 2u < len && src[pos] == '"' && src[pos + 1u] == '"' && src[pos + 2u] == '"') {
        pos += 3u;
        size_t start = pos;
        bool closed = false;
        while (pos + 2u < len) {
            if (src[pos] == '"' && src[pos + 1u] == '"' && src[pos + 2u] == '"') {
                closed = true;
                break;
            }
            if (src[pos] == '\n') {
                (*io_lines)++;
                if (*io_lines > TRIPI_HUB_MAX_MODELFILE_LINES) {
                    hub_set_err(err_buf, err_cap, "Modelfile exceeds max line count (%u)",
                                (unsigned)TRIPI_HUB_MAX_MODELFILE_LINES);
                    return TRIPI_HUB_ERR_INVALID_ARG;
                }
            }
            pos++;
        }
        if (!closed) {
            hub_set_err(err_buf, err_cap, "unterminated triple-quoted string in Modelfile");
            return TRIPI_HUB_ERR_INVALID_ARG;
        }
        size_t vlen = pos - start;
        if (vlen > max_val_bytes) {
            hub_set_err(err_buf, err_cap, "Modelfile string block exceeds %zu byte ceiling",
                        max_val_bytes);
            return TRIPI_HUB_ERR_TOO_LARGE;
        }
        pos += 3u;
        while (pos < len && (src[pos] == ' ' || src[pos] == '\t')) pos++;
        if (pos < len && src[pos] == '\r') pos++;
        if (pos < len && src[pos] != '\n') {
            hub_set_err(err_buf, err_cap, "unexpected trailing characters after closing \"\"\"");
            return TRIPI_HUB_ERR_INVALID_ARG;
        }
        if (pos < len && src[pos] == '\n') {
            pos++;
            (*io_lines)++;
        }
        char *dup = hub_strndup(src + start, vlen);
        if (!dup) return TRIPI_HUB_ERR_OOM;
        free(*out_str);
        *out_str = dup;
        *io_pos = pos;
        return TRIPI_HUB_OK;
    }

    /* Single line (quoted or unquoted) */
    size_t line_start = pos;
    while (pos < len && src[pos] != '\n' && src[pos] != '\r') pos++;
    size_t line_end = pos;
    if (pos < len && src[pos] == '\r') pos++;
    if (pos < len && src[pos] == '\n') {
        pos++;
        (*io_lines)++;
    }
    while (line_end > line_start &&
           (src[line_end - 1u] == ' ' || src[line_end - 1u] == '\t')) {
        line_end--;
    }

    size_t vstart = line_start;
    size_t vend = line_end;
    if (vend > vstart && src[vstart] == '"') {
        if (vend < vstart + 2u || src[vend - 1u] != '"') {
            hub_set_err(err_buf, err_cap, "unterminated quoted string in Modelfile");
            return TRIPI_HUB_ERR_INVALID_ARG;
        }
        vstart++;
        vend--;
    }
    size_t vlen = vend - vstart;
    if (vlen > max_val_bytes) {
        hub_set_err(err_buf, err_cap, "Modelfile argument exceeds %zu byte ceiling", max_val_bytes);
        return TRIPI_HUB_ERR_TOO_LARGE;
    }
    char *dup = hub_strndup(src + vstart, vlen);
    if (!dup) return TRIPI_HUB_ERR_OOM;
    free(*out_str);
    *out_str = dup;
    *io_pos = pos;
    return TRIPI_HUB_OK;
}

TriPiHubError tripi_ollama_hub_parse_modelfile(const char *src, size_t len,
                                               TriPiHubParsedModelfile *out,
                                               char *err_buf, size_t err_cap) {
    if (!out) {
        hub_set_err(err_buf, err_cap, "null Modelfile output");
        return TRIPI_HUB_ERR_INVALID_ARG;
    }
    memset(out, 0, sizeof(*out));
    if (!src && len > 0u) {
        hub_set_err(err_buf, err_cap, "null Modelfile buffer");
        return TRIPI_HUB_ERR_INVALID_ARG;
    }
    if (len > TRIPI_HUB_MAX_MODELFILE_BYTES) {
        hub_set_err(err_buf, err_cap, "Modelfile exceeds %u byte ceiling",
                    (unsigned)TRIPI_HUB_MAX_MODELFILE_BYTES);
        return TRIPI_HUB_ERR_TOO_LARGE;
    }
    if (!hub_utf8_no_nul_valid(src, len)) {
        hub_set_err(err_buf, err_cap, "Modelfile contains NUL byte or invalid UTF-8");
        return TRIPI_HUB_ERR_INVALID_ARG;
    }

    size_t pos = 0u;
    size_t lines = 0u;
    while (pos < len) {
        if (lines >= TRIPI_HUB_MAX_MODELFILE_LINES) {
            tripi_ollama_hub_parsed_modelfile_free(out);
            hub_set_err(err_buf, err_cap, "Modelfile exceeds %u lines",
                        (unsigned)TRIPI_HUB_MAX_MODELFILE_LINES);
            return TRIPI_HUB_ERR_INVALID_ARG;
        }
        /* Skip leading horizontal whitespace */
        while (pos < len && (src[pos] == ' ' || src[pos] == '\t')) pos++;
        if (pos >= len) break;
        if (src[pos] == '\r') {
            pos++;
            if (pos < len && src[pos] == '\n') pos++;
            lines++;
            continue;
        }
        if (src[pos] == '\n') {
            pos++;
            lines++;
            continue;
        }
        if (src[pos] == '#') {
            while (pos < len && src[pos] != '\n') pos++;
            if (pos < len && src[pos] == '\n') pos++;
            lines++;
            continue;
        }

        /* Extract directive keyword */
        size_t kw_start = pos;
        while (pos < len && isalpha((unsigned char)src[pos])) pos++;
        size_t kw_len = pos - kw_start;
        if (kw_len == 0u || kw_len > 16u ||
            (pos < len && src[pos] != ' ' && src[pos] != '\t')) {
            tripi_ollama_hub_parsed_modelfile_free(out);
            hub_set_err(err_buf, err_cap, "malformed Modelfile directive at line %zu", lines + 1u);
            return TRIPI_HUB_ERR_INVALID_ARG;
        }
        const char *kw = src + kw_start;

        if (hub_ascii_ieq_n(kw, kw_len, "TEMPLATE")) {
            TriPiHubError rc = hub_mf_parse_string_arg(
                src, len, &pos, &lines, TRIPI_HUB_MAX_TEMPLATE_BYTES, &out->tmpl, err_buf, err_cap);
            if (rc != TRIPI_HUB_OK) {
                tripi_ollama_hub_parsed_modelfile_free(out);
                return rc;
            }
            continue;
        }
        if (hub_ascii_ieq_n(kw, kw_len, "SYSTEM")) {
            TriPiHubError rc = hub_mf_parse_string_arg(
                src, len, &pos, &lines, TRIPI_HUB_MAX_SYSTEM_BYTES,
                &out->system_prompt, err_buf, err_cap);
            if (rc != TRIPI_HUB_OK) {
                tripi_ollama_hub_parsed_modelfile_free(out);
                return rc;
            }
            continue;
        }
        if (hub_ascii_ieq_n(kw, kw_len, "LICENSE")) {
            TriPiHubError rc = hub_mf_parse_string_arg(
                src, len, &pos, &lines, TRIPI_HUB_MAX_LICENSE_BYTES,
                &out->license_text, err_buf, err_cap);
            if (rc != TRIPI_HUB_OK) {
                tripi_ollama_hub_parsed_modelfile_free(out);
                return rc;
            }
            continue;
        }
        if (hub_ascii_ieq_n(kw, kw_len, "MESSAGE")) {
            while (pos < len && (src[pos] == ' ' || src[pos] == '\t')) pos++;
            size_t rstart = pos;
            while (pos < len && isalpha((unsigned char)src[pos])) pos++;
            size_t rlen = pos - rstart;
            if (!hub_ascii_ieq_n(src + rstart, rlen, "system") &&
                !hub_ascii_ieq_n(src + rstart, rlen, "user") &&
                !hub_ascii_ieq_n(src + rstart, rlen, "assistant")) {
                tripi_ollama_hub_parsed_modelfile_free(out);
                hub_set_err(err_buf, err_cap, "invalid MESSAGE role in Modelfile");
                return TRIPI_HUB_ERR_INVALID_ARG;
            }
            char *discard = NULL;
            TriPiHubError rc = hub_mf_parse_string_arg(
                src, len, &pos, &lines, TRIPI_HUB_MAX_SYSTEM_BYTES, &discard, err_buf, err_cap);
            free(discard);
            if (rc != TRIPI_HUB_OK) {
                tripi_ollama_hub_parsed_modelfile_free(out);
                return rc;
            }
            out->message_count++;
            if (out->message_count > 16u) {
                tripi_ollama_hub_parsed_modelfile_free(out);
                hub_set_err(err_buf, err_cap, "Modelfile exceeds max MESSAGE count (16)");
                return TRIPI_HUB_ERR_INVALID_ARG;
            }
            continue;
        }

        /* Single-line directives: FROM, ADAPTER, PARAMETER */
        while (pos < len && (src[pos] == ' ' || src[pos] == '\t')) pos++;
        size_t astart = pos;
        while (pos < len && src[pos] != '\n' && src[pos] != '\r') pos++;
        size_t aend = pos;
        if (pos < len && src[pos] == '\r') pos++;
        if (pos < len && src[pos] == '\n') pos++;
        lines++;
        while (aend > astart && (src[aend - 1u] == ' ' || src[aend - 1u] == '\t')) aend--;
        size_t alen = aend - astart;
        if (alen == 0u) {
            tripi_ollama_hub_parsed_modelfile_free(out);
            hub_set_err(err_buf, err_cap, "empty argument for Modelfile directive");
            return TRIPI_HUB_ERR_INVALID_ARG;
        }

        if (hub_ascii_ieq_n(kw, kw_len, "FROM")) {
            if (out->has_from) {
                tripi_ollama_hub_parsed_modelfile_free(out);
                hub_set_err(err_buf, err_cap, "duplicate FROM directive in Modelfile");
                return TRIPI_HUB_ERR_INVALID_ARG;
            }
            const char *arg = src + astart;
            /* Reject arbitrary filesystem paths; allow strict sha256:<64-hex> or valid model name */
            if (tripi_ollama_hub_validate_digest(arg, alen, NULL, NULL) == TRIPI_HUB_OK) {
                memcpy(out->from_ref, arg, alen);
                out->from_ref[alen] = '\0';
                out->from_is_digest = true;
                out->has_from = true;
            } else {
                char canon[TRIPI_HUB_MAX_MODEL_NAME_LEN + 1u];
                if (tripi_ollama_hub_validate_model_name(arg, alen, canon, sizeof(canon),
                                                         err_buf, err_cap) != TRIPI_HUB_OK) {
                    tripi_ollama_hub_parsed_modelfile_free(out);
                    hub_set_err(err_buf, err_cap,
                                "FROM must reference a valid model name or sha256:<64-hex> blob (host paths forbidden)");
                    return TRIPI_HUB_ERR_INVALID_ARG;
                }
                snprintf(out->from_ref, sizeof(out->from_ref), "%s", canon);
                out->from_is_digest = false;
                out->has_from = true;
            }
            continue;
        }

        if (hub_ascii_ieq_n(kw, kw_len, "ADAPTER")) {
            if (out->n_adapters >= TRIPI_HUB_MAX_MANIFEST_ADAPTERS) {
                tripi_ollama_hub_parsed_modelfile_free(out);
                hub_set_err(err_buf, err_cap, "too many ADAPTER directives (max %u)",
                            (unsigned)TRIPI_HUB_MAX_MANIFEST_ADAPTERS);
                return TRIPI_HUB_ERR_INVALID_ARG;
            }
            /* Forms:
             *   ADAPTER sha256:<64-hex> [scale]
             *   ADAPTER <adapter_id> sha256:<64-hex> [scale] */
            char line_copy[512];
            if (alen >= sizeof(line_copy)) {
                tripi_ollama_hub_parsed_modelfile_free(out);
                hub_set_err(err_buf, err_cap, "ADAPTER line too long");
                return TRIPI_HUB_ERR_INVALID_ARG;
            }
            memcpy(line_copy, src + astart, alen);
            line_copy[alen] = '\0';

            char *toks[4] = { NULL, NULL, NULL, NULL };
            size_t ntok = 0u;
            char *p = line_copy;
            while (*p) {
                while (*p == ' ' || *p == '\t') p++;
                if (!*p) break;
                if (ntok >= 4u) {
                    tripi_ollama_hub_parsed_modelfile_free(out);
                    hub_set_err(err_buf, err_cap, "too many tokens in ADAPTER directive");
                    return TRIPI_HUB_ERR_INVALID_ARG;
                }
                toks[ntok++] = p;
                while (*p && *p != ' ' && *p != '\t') p++;
                if (*p) *p++ = '\0';
            }

            TriPiHubManifestAdapter ad;
            memset(&ad, 0, sizeof(ad));
            ad.scale = 1.0f;
            const char *dig_tok = NULL;
            const char *scale_tok = NULL;
            char hex[TRIPI_SHA256_HEX];

            if (ntok >= 1u &&
                tripi_ollama_hub_validate_digest(toks[0], strlen(toks[0]), NULL, hex) == TRIPI_HUB_OK) {
                if (ntok > 2u) {
                    tripi_ollama_hub_parsed_modelfile_free(out);
                    hub_set_err(err_buf, err_cap, "unexpected extra argument in ADAPTER directive");
                    return TRIPI_HUB_ERR_INVALID_ARG;
                }
                dig_tok = toks[0];
                snprintf(ad.id, sizeof(ad.id), "adapter_%.12s", hex);
                if (ntok == 2u) scale_tok = toks[1];
            } else if (ntok >= 2u &&
                       tripi_ollama_hub_validate_digest(toks[1], strlen(toks[1]), NULL, hex) == TRIPI_HUB_OK) {
                if (ntok > 3u) {
                    tripi_ollama_hub_parsed_modelfile_free(out);
                    hub_set_err(err_buf, err_cap, "unexpected extra argument in ADAPTER directive");
                    return TRIPI_HUB_ERR_INVALID_ARG;
                }
                if (!tripi_lora_adapter_id_valid(toks[0], strlen(toks[0]))) {
                    tripi_ollama_hub_parsed_modelfile_free(out);
                    hub_set_err(err_buf, err_cap, "invalid adapter id '%s'", toks[0]);
                    return TRIPI_HUB_ERR_INVALID_ARG;
                }
                snprintf(ad.id, sizeof(ad.id), "%s", toks[0]);
                dig_tok = toks[1];
                if (ntok == 3u) scale_tok = toks[2];
            } else {
                tripi_ollama_hub_parsed_modelfile_free(out);
                hub_set_err(err_buf, err_cap,
                            "ADAPTER must reference a strict sha256:<64-lowercase-hex> blob digest");
                return TRIPI_HUB_ERR_INVALID_ARG;
            }

            snprintf(ad.digest, sizeof(ad.digest), "%s", dig_tok);
            if (scale_tok) {
                float sc = 0.0f;
                if (!hub_parse_exact_f32(scale_tok, &sc) ||
                    sc <= 0.0f || sc > TRIPI_LORA_REG_DEFAULT_MAX_SCALE) {
                    tripi_ollama_hub_parsed_modelfile_free(out);
                    hub_set_err(err_buf, err_cap, "invalid ADAPTER scale '%s'", scale_tok);
                    return TRIPI_HUB_ERR_INVALID_ARG;
                }
                ad.scale = sc;
            }
            for (size_t i = 0u; i < out->n_adapters; i++) {
                if (strcmp(out->adapters[i].id, ad.id) == 0 ||
                    strcmp(out->adapters[i].digest, ad.digest) == 0) {
                    tripi_ollama_hub_parsed_modelfile_free(out);
                    hub_set_err(err_buf, err_cap, "duplicate adapter id or digest in Modelfile");
                    return TRIPI_HUB_ERR_INVALID_ARG;
                }
            }
            out->adapters[out->n_adapters++] = ad;
            continue;
        }

        if (hub_ascii_ieq_n(kw, kw_len, "PARAMETER")) {
            size_t klen = 0u;
            while (klen < alen && src[astart + klen] != ' ' && src[astart + klen] != '\t') klen++;
            size_t vpos = klen;
            while (vpos < alen && (src[astart + vpos] == ' ' || src[astart + vpos] == '\t')) vpos++;
            if (klen == 0u || klen > 31u || vpos >= alen || (alen - vpos) > 255u) {
                tripi_ollama_hub_parsed_modelfile_free(out);
                hub_set_err(err_buf, err_cap, "malformed PARAMETER directive");
                return TRIPI_HUB_ERR_INVALID_ARG;
            }
            char pkey[32], pval[256];
            memcpy(pkey, src + astart, klen);
            pkey[klen] = '\0';
            memcpy(pval, src + astart + vpos, alen - vpos);
            pval[alen - vpos] = '\0';
            TriPiHubError rc = hub_apply_parameter_kv(&out->params, pkey, pval, err_buf, err_cap);
            if (rc != TRIPI_HUB_OK) {
                tripi_ollama_hub_parsed_modelfile_free(out);
                return rc;
            }
            continue;
        }

        tripi_ollama_hub_parsed_modelfile_free(out);
        hub_set_err(err_buf, err_cap, "unknown Modelfile instruction '%.*s'", (int)kw_len, kw);
        return TRIPI_HUB_ERR_INVALID_ARG;
    }

    return TRIPI_HUB_OK;
}

/* ============================================================================
 * Strict JSON Parameter, Files, Adapters & Manifest Parsing/Serialization
 * ============================================================================ */

static TriPiHubError hub_parse_parameters_json(const TriPiJson *jobj,
                                               TriPiHubParameters *p,
                                               char *err_buf, size_t err_cap) {
    if (!jobj || jobj->type == TRIPI_JSON_NULL) return TRIPI_HUB_OK;
    if (jobj->type != TRIPI_JSON_OBJECT) {
        hub_set_err(err_buf, err_cap, "parameters must be a JSON object");
        return TRIPI_HUB_ERR_INVALID_ARG;
    }

    static const char *const kAllowed[] = {
        "temperature", "top_k", "top_p", "min_p", "repeat_penalty",
        "seed", "num_ctx", "num_predict", "stop"
    };
    if (tripi_strict_cfg_check_allowed_keys(jobj, kAllowed,
            sizeof(kAllowed) / sizeof(kAllowed[0]), err_buf, err_cap) != 0) {
        return TRIPI_HUB_ERR_INVALID_ARG;
    }

    const TriPiJson *v = NULL;
    if ((v = tripi_json_get(jobj, "temperature")) != NULL && v->type != TRIPI_JSON_NULL) {
        double d = 0.0;
        if (tripi_strict_cfg_as_f64(v, 0.0, 100.0, &d, err_buf, err_cap) != 0) {
            return TRIPI_HUB_ERR_INVALID_ARG;
        }
        p->has_temperature = true;
        p->temperature = (float)d;
    }
    if ((v = tripi_json_get(jobj, "top_k")) != NULL && v->type != TRIPI_JSON_NULL) {
        int64_t n = 0;
        if (tripi_strict_cfg_as_i64(v, 0, 1048576, &n, err_buf, err_cap) != 0) {
            return TRIPI_HUB_ERR_INVALID_ARG;
        }
        p->has_top_k = true;
        p->top_k = (int32_t)n;
    }
    if ((v = tripi_json_get(jobj, "top_p")) != NULL && v->type != TRIPI_JSON_NULL) {
        double d = 0.0;
        if (tripi_strict_cfg_as_f64(v, 0.0, 1.0, &d, err_buf, err_cap) != 0 || d <= 0.0) {
            hub_set_err(err_buf, err_cap, "parameters.top_p must be in (0, 1]");
            return TRIPI_HUB_ERR_INVALID_ARG;
        }
        p->has_top_p = true;
        p->top_p = (float)d;
    }
    if ((v = tripi_json_get(jobj, "min_p")) != NULL && v->type != TRIPI_JSON_NULL) {
        double d = 0.0;
        if (tripi_strict_cfg_as_f64(v, 0.0, 1.0, &d, err_buf, err_cap) != 0) {
            return TRIPI_HUB_ERR_INVALID_ARG;
        }
        p->has_min_p = true;
        p->min_p = (float)d;
    }
    if ((v = tripi_json_get(jobj, "repeat_penalty")) != NULL && v->type != TRIPI_JSON_NULL) {
        double d = 0.0;
        if (tripi_strict_cfg_as_f64(v, 1.0, 100.0, &d, err_buf, err_cap) != 0) {
            return TRIPI_HUB_ERR_INVALID_ARG;
        }
        p->has_repeat_penalty = true;
        p->repeat_penalty = (float)d;
    }
    if ((v = tripi_json_get(jobj, "seed")) != NULL && v->type != TRIPI_JSON_NULL) {
        int64_t n = 0;
        if (tripi_strict_cfg_as_i64(v, -1, INT64_MAX, &n, err_buf, err_cap) != 0) {
            return TRIPI_HUB_ERR_INVALID_ARG;
        }
        p->has_seed = true;
        p->seed = n;
    }
    if ((v = tripi_json_get(jobj, "num_ctx")) != NULL && v->type != TRIPI_JSON_NULL) {
        int64_t n = 0;
        if (tripi_strict_cfg_as_i64(v, 1, TRIPI_CATALOG_MAX_TMAX, &n, err_buf, err_cap) != 0) {
            return TRIPI_HUB_ERR_INVALID_ARG;
        }
        p->has_num_ctx = true;
        p->num_ctx = (int32_t)n;
    }
    if ((v = tripi_json_get(jobj, "num_predict")) != NULL && v->type != TRIPI_JSON_NULL) {
        int64_t n = 0;
        if (tripi_strict_cfg_as_i64(v, -2, TRIPI_CATALOG_MAX_TMAX, &n, err_buf, err_cap) != 0) {
            return TRIPI_HUB_ERR_INVALID_ARG;
        }
        p->has_num_predict = true;
        p->num_predict = (int32_t)n;
    }
    if ((v = tripi_json_get(jobj, "stop")) != NULL && v->type != TRIPI_JSON_NULL) {
        p->n_stops = 0u;
        if (v->type == TRIPI_JSON_STRING) {
            const char *s = NULL;
            size_t slen = 0u;
            if (tripi_strict_cfg_as_str(v, 1u, TRIPI_HUB_MAX_STOP_LEN - 1u,
                                        &s, &slen, err_buf, err_cap) != 0) {
                return TRIPI_HUB_ERR_INVALID_ARG;
            }
            memcpy(p->stops[0], s, slen);
            p->stops[0][slen] = '\0';
            p->n_stops = 1u;
        } else if (v->type == TRIPI_JSON_ARRAY) {
            if (v->v.arr.len > TRIPI_HUB_MAX_STOPS) {
                hub_set_err(err_buf, err_cap, "parameters.stop exceeds %u entries",
                            (unsigned)TRIPI_HUB_MAX_STOPS);
                return TRIPI_HUB_ERR_INVALID_ARG;
            }
            for (size_t i = 0u; i < v->v.arr.len; i++) {
                const char *s = NULL;
                size_t slen = 0u;
                if (tripi_strict_cfg_as_str(v->v.arr.items[i], 1u, TRIPI_HUB_MAX_STOP_LEN - 1u,
                                            &s, &slen, err_buf, err_cap) != 0) {
                    return TRIPI_HUB_ERR_INVALID_ARG;
                }
                memcpy(p->stops[p->n_stops], s, slen);
                p->stops[p->n_stops][slen] = '\0';
                p->n_stops++;
            }
        } else {
            hub_set_err(err_buf, err_cap, "parameters.stop must be string or array of strings");
            return TRIPI_HUB_ERR_INVALID_ARG;
        }
    }
    return TRIPI_HUB_OK;
}

static TriPiHubError hub_parse_files_json(const TriPiJson *jfiles,
                                          TriPiHubManifestFile out[TRIPI_HUB_MAX_MANIFEST_FILES],
                                          size_t *out_n,
                                          char *err_buf, size_t err_cap) {
    *out_n = 0u;
    if (!jfiles || jfiles->type == TRIPI_JSON_NULL) return TRIPI_HUB_OK;

    if (jfiles->type == TRIPI_JSON_OBJECT) {
        if (jfiles->v.obj.len > TRIPI_HUB_MAX_MANIFEST_FILES) {
            hub_set_err(err_buf, err_cap, "files exceeds max %u entries",
                        (unsigned)TRIPI_HUB_MAX_MANIFEST_FILES);
            return TRIPI_HUB_ERR_INVALID_ARG;
        }
        for (size_t i = 0u; i < jfiles->v.obj.len; i++) {
            const char *fname = jfiles->v.obj.keys[i];
            const TriPiJson *fval = jfiles->v.obj.vals[i];
            char san[TRIPI_UPLOAD_MAX_FILENAME_LEN + 1u];
            if (!fname || tripi_upload_validate_filename(fname, strlen(fname),
                                                         san, sizeof(san)) != TRIPI_UPLOAD_OK) {
                hub_set_err(err_buf, err_cap, "invalid virtual filename in files map");
                return TRIPI_HUB_ERR_INVALID_ARG;
            }
            const char *dstr = NULL;
            size_t dlen = 0u;
            if (tripi_strict_cfg_as_str(fval, TRIPI_HUB_DIGEST_LEN, TRIPI_HUB_DIGEST_LEN,
                                        &dstr, &dlen, err_buf, err_cap) != 0 ||
                tripi_ollama_hub_validate_digest(dstr, dlen, NULL, NULL) != TRIPI_HUB_OK) {
                hub_set_err(err_buf, err_cap,
                            "files['%s'] must be a strict sha256:<64-lowercase-hex> digest", san);
                return TRIPI_HUB_ERR_INVALID_ARG;
            }
            snprintf(out[*out_n].name, sizeof(out[*out_n].name), "%s", san);
            snprintf(out[*out_n].digest, sizeof(out[*out_n].digest), "%s", dstr);
            (*out_n)++;
        }
        return TRIPI_HUB_OK;
    }

    if (jfiles->type == TRIPI_JSON_ARRAY) {
        if (jfiles->v.arr.len > TRIPI_HUB_MAX_MANIFEST_FILES) {
            hub_set_err(err_buf, err_cap, "files array exceeds max %u entries",
                        (unsigned)TRIPI_HUB_MAX_MANIFEST_FILES);
            return TRIPI_HUB_ERR_INVALID_ARG;
        }
        static const char *const kFileKeys[] = { "name", "digest" };
        for (size_t i = 0u; i < jfiles->v.arr.len; i++) {
            const TriPiJson *el = jfiles->v.arr.items[i];
            if (!el || el->type != TRIPI_JSON_OBJECT ||
                tripi_strict_cfg_check_allowed_keys(el, kFileKeys, 2u, err_buf, err_cap) != 0) {
                return TRIPI_HUB_ERR_INVALID_ARG;
            }
            const char *fname = NULL, *dstr = NULL;
            size_t flen = 0u, dlen = 0u;
            if (tripi_strict_cfg_as_str(tripi_json_get(el, "name"), 1u,
                                        TRIPI_UPLOAD_MAX_FILENAME_LEN,
                                        &fname, &flen, err_buf, err_cap) != 0 ||
                tripi_strict_cfg_as_str(tripi_json_get(el, "digest"),
                                        TRIPI_HUB_DIGEST_LEN, TRIPI_HUB_DIGEST_LEN,
                                        &dstr, &dlen, err_buf, err_cap) != 0) {
                return TRIPI_HUB_ERR_INVALID_ARG;
            }
            char san[TRIPI_UPLOAD_MAX_FILENAME_LEN + 1u];
            if (tripi_upload_validate_filename(fname, flen, san, sizeof(san)) != TRIPI_UPLOAD_OK ||
                tripi_ollama_hub_validate_digest(dstr, dlen, NULL, NULL) != TRIPI_HUB_OK) {
                hub_set_err(err_buf, err_cap, "invalid file name or digest at files[%zu]", i);
                return TRIPI_HUB_ERR_INVALID_ARG;
            }
            snprintf(out[*out_n].name, sizeof(out[*out_n].name), "%s", san);
            snprintf(out[*out_n].digest, sizeof(out[*out_n].digest), "%s", dstr);
            (*out_n)++;
        }
        return TRIPI_HUB_OK;
    }

    hub_set_err(err_buf, err_cap, "files must be a JSON object or array");
    return TRIPI_HUB_ERR_INVALID_ARG;
}

static TriPiHubError hub_parse_adapters_json(const TriPiJson *jad,
                                             TriPiHubManifestAdapter out[TRIPI_HUB_MAX_MANIFEST_ADAPTERS],
                                             size_t *out_n,
                                             char *err_buf, size_t err_cap) {
    *out_n = 0u;
    if (!jad || jad->type == TRIPI_JSON_NULL) return TRIPI_HUB_OK;

    if (jad->type == TRIPI_JSON_OBJECT) {
        /* Ollama /api/create format: {"adapter_name": "sha256:..."} */
        if (jad->v.obj.len > TRIPI_HUB_MAX_MANIFEST_ADAPTERS) {
            hub_set_err(err_buf, err_cap, "adapters exceeds max %u entries",
                        (unsigned)TRIPI_HUB_MAX_MANIFEST_ADAPTERS);
            return TRIPI_HUB_ERR_INVALID_ARG;
        }
        for (size_t i = 0u; i < jad->v.obj.len; i++) {
            const char *aname = jad->v.obj.keys[i];
            const TriPiJson *aval = jad->v.obj.vals[i];
            if (!aname || !tripi_lora_adapter_id_valid(aname, strlen(aname))) {
                hub_set_err(err_buf, err_cap, "invalid adapter id '%s'", aname ? aname : "");
                return TRIPI_HUB_ERR_ADAPTER_INVALID;
            }
            const char *dstr = NULL;
            size_t dlen = 0u;
            if (tripi_strict_cfg_as_str(aval, TRIPI_HUB_DIGEST_LEN, TRIPI_HUB_DIGEST_LEN,
                                        &dstr, &dlen, err_buf, err_cap) != 0 ||
                tripi_ollama_hub_validate_digest(dstr, dlen, NULL, NULL) != TRIPI_HUB_OK) {
                hub_set_err(err_buf, err_cap,
                            "adapters['%s'] must be strict sha256:<64-lowercase-hex>", aname);
                return TRIPI_HUB_ERR_ADAPTER_INVALID;
            }
            for (size_t j = 0u; j < *out_n; j++) {
                if (strcmp(out[j].id, aname) == 0 || strcmp(out[j].digest, dstr) == 0) {
                    hub_set_err(err_buf, err_cap, "duplicate adapter id or digest");
                    return TRIPI_HUB_ERR_ADAPTER_INVALID;
                }
            }
            snprintf(out[*out_n].id, sizeof(out[*out_n].id), "%s", aname);
            snprintf(out[*out_n].digest, sizeof(out[*out_n].digest), "%s", dstr);
            out[*out_n].scale = 1.0f;
            (*out_n)++;
        }
        return TRIPI_HUB_OK;
    }

    if (jad->type == TRIPI_JSON_ARRAY) {
        if (jad->v.arr.len > TRIPI_HUB_MAX_MANIFEST_ADAPTERS) {
            hub_set_err(err_buf, err_cap, "adapters array exceeds max %u entries",
                        (unsigned)TRIPI_HUB_MAX_MANIFEST_ADAPTERS);
            return TRIPI_HUB_ERR_INVALID_ARG;
        }
        static const char *const kAdKeys[] = { "id", "digest", "scale" };
        for (size_t i = 0u; i < jad->v.arr.len; i++) {
            const TriPiJson *el = jad->v.arr.items[i];
            if (!el || el->type != TRIPI_JSON_OBJECT ||
                tripi_strict_cfg_check_allowed_keys(el, kAdKeys, 3u, err_buf, err_cap) != 0) {
                return TRIPI_HUB_ERR_ADAPTER_INVALID;
            }
            const char *aid = NULL, *dstr = NULL;
            size_t alen = 0u, dlen = 0u;
            if (tripi_strict_cfg_as_str(tripi_json_get(el, "id"), 1u, TRIPI_LORA_REG_MAX_ID_LEN,
                                        &aid, &alen, err_buf, err_cap) != 0 ||
                tripi_strict_cfg_as_str(tripi_json_get(el, "digest"),
                                        TRIPI_HUB_DIGEST_LEN, TRIPI_HUB_DIGEST_LEN,
                                        &dstr, &dlen, err_buf, err_cap) != 0) {
                return TRIPI_HUB_ERR_ADAPTER_INVALID;
            }
            if (!tripi_lora_adapter_id_valid(aid, alen) ||
                tripi_ollama_hub_validate_digest(dstr, dlen, NULL, NULL) != TRIPI_HUB_OK) {
                hub_set_err(err_buf, err_cap, "invalid adapter id or digest at adapters[%zu]", i);
                return TRIPI_HUB_ERR_ADAPTER_INVALID;
            }
            float scale = 1.0f;
            const TriPiJson *jsc = tripi_json_get(el, "scale");
            if (jsc && jsc->type != TRIPI_JSON_NULL) {
                double sd = 0.0;
                if (tripi_strict_cfg_as_f64(jsc, 0.0, (double)TRIPI_LORA_REG_DEFAULT_MAX_SCALE,
                                            &sd, err_buf, err_cap) != 0 || sd <= 0.0) {
                    hub_set_err(err_buf, err_cap, "adapter scale must be finite in (0, %.1f]",
                                (double)TRIPI_LORA_REG_DEFAULT_MAX_SCALE);
                    return TRIPI_HUB_ERR_ADAPTER_INVALID;
                }
                scale = (float)sd;
            }
            for (size_t j = 0u; j < *out_n; j++) {
                if (strcmp(out[j].id, aid) == 0 || strcmp(out[j].digest, dstr) == 0) {
                    hub_set_err(err_buf, err_cap, "duplicate adapter id or digest");
                    return TRIPI_HUB_ERR_ADAPTER_INVALID;
                }
            }
            snprintf(out[*out_n].id, sizeof(out[*out_n].id), "%s", aid);
            snprintf(out[*out_n].digest, sizeof(out[*out_n].digest), "%s", dstr);
            out[*out_n].scale = scale;
            (*out_n)++;
        }
        return TRIPI_HUB_OK;
    }

    hub_set_err(err_buf, err_cap, "adapters must be a JSON object or array");
    return TRIPI_HUB_ERR_ADAPTER_INVALID;
}

static void hub_serialize_manifest_body(const TriPiHubManifest *m,
                                        bool include_manifest_digest,
                                        TriPiJsonBuf *jb) {
    tripi_jb_puts(jb, "{\"schema_version\":");
    tripi_jb_printf(jb, "%u", m->schema_version ? m->schema_version : 1u);
    tripi_jb_puts(jb, ",\"model\":");
    tripi_jb_cstr(jb, m->model);
    if (m->base_from[0] != '\0') {
        tripi_jb_puts(jb, ",\"base_from\":");
        tripi_jb_cstr(jb, m->base_from);
    }
    tripi_jb_puts(jb, ",\"model_digest\":");
    tripi_jb_cstr(jb, m->model_digest);
    if (include_manifest_digest && m->manifest_digest[0] != '\0') {
        tripi_jb_puts(jb, ",\"manifest_digest\":");
        tripi_jb_cstr(jb, m->manifest_digest);
    }

    tripi_jb_puts(jb, ",\"files\":[");
    for (size_t i = 0u; i < m->n_files; i++) {
        if (i > 0u) tripi_jb_putc(jb, ',');
        tripi_jb_puts(jb, "{\"name\":");
        tripi_jb_cstr(jb, m->files[i].name);
        tripi_jb_puts(jb, ",\"digest\":");
        tripi_jb_cstr(jb, m->files[i].digest);
        tripi_jb_putc(jb, '}');
    }
    tripi_jb_putc(jb, ']');

    tripi_jb_puts(jb, ",\"adapters\":[");
    for (size_t i = 0u; i < m->n_adapters; i++) {
        if (i > 0u) tripi_jb_putc(jb, ',');
        tripi_jb_puts(jb, "{\"id\":");
        tripi_jb_cstr(jb, m->adapters[i].id);
        tripi_jb_puts(jb, ",\"digest\":");
        tripi_jb_cstr(jb, m->adapters[i].digest);
        tripi_jb_printf(jb, ",\"scale\":%.6g}", (double)m->adapters[i].scale);
    }
    tripi_jb_putc(jb, ']');

    tripi_jb_puts(jb, ",\"parameters\":{");
    bool first_p = true;
    if (m->params.has_temperature) {
        tripi_jb_printf(jb, "%s\"temperature\":%.6g", first_p ? "" : ",", (double)m->params.temperature);
        first_p = false;
    }
    if (m->params.has_top_k) {
        tripi_jb_printf(jb, "%s\"top_k\":%" PRId32, first_p ? "" : ",", m->params.top_k);
        first_p = false;
    }
    if (m->params.has_top_p) {
        tripi_jb_printf(jb, "%s\"top_p\":%.6g", first_p ? "" : ",", (double)m->params.top_p);
        first_p = false;
    }
    if (m->params.has_min_p) {
        tripi_jb_printf(jb, "%s\"min_p\":%.6g", first_p ? "" : ",", (double)m->params.min_p);
        first_p = false;
    }
    if (m->params.has_repeat_penalty) {
        tripi_jb_printf(jb, "%s\"repeat_penalty\":%.6g", first_p ? "" : ",", (double)m->params.repeat_penalty);
        first_p = false;
    }
    if (m->params.has_seed) {
        tripi_jb_printf(jb, "%s\"seed\":%" PRId64, first_p ? "" : ",", m->params.seed);
        first_p = false;
    }
    if (m->params.has_num_ctx) {
        tripi_jb_printf(jb, "%s\"num_ctx\":%" PRId32, first_p ? "" : ",", m->params.num_ctx);
        first_p = false;
    }
    if (m->params.has_num_predict) {
        tripi_jb_printf(jb, "%s\"num_predict\":%" PRId32, first_p ? "" : ",", m->params.num_predict);
        first_p = false;
    }
    if (m->params.n_stops > 0u) {
        tripi_jb_printf(jb, "%s\"stop\":[", first_p ? "" : ",");
        for (size_t i = 0u; i < m->params.n_stops; i++) {
            if (i > 0u) tripi_jb_putc(jb, ',');
            tripi_jb_cstr(jb, m->params.stops[i]);
        }
        tripi_jb_putc(jb, ']');
    }
    tripi_jb_putc(jb, '}');

    tripi_jb_puts(jb, ",\"role\":");
    tripi_jb_cstr(jb, tripi_model_role_name(m->role));
    tripi_jb_puts(jb, ",\"device_policy\":");
    tripi_jb_cstr(jb, tripi_device_policy_name(m->device_policy));
    tripi_jb_printf(jb, ",\"resident_bytes\":%" PRIu64, m->resident_bytes);
    tripi_jb_printf(jb, ",\"ttl_seconds\":%" PRId64, m->ttl_seconds);
    tripi_jb_printf(jb, ",\"created_epoch\":%" PRId64, m->created_epoch);
    tripi_jb_printf(jb, ",\"catalog_version\":%" PRIu64, m->catalog_version);
    if (m->tmpl) {
        tripi_jb_puts(jb, ",\"template\":");
        tripi_jb_cstr(jb, m->tmpl);
    }
    if (m->system_prompt) {
        tripi_jb_puts(jb, ",\"system\":");
        tripi_jb_cstr(jb, m->system_prompt);
    }
    if (m->license_text) {
        tripi_jb_puts(jb, ",\"license\":");
        tripi_jb_cstr(jb, m->license_text);
    }
    tripi_jb_putc(jb, '}');
}

static void hub_compute_manifest_digest(TriPiHubManifest *m) {
    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 512u);
    hub_serialize_manifest_body(m, false, &jb);
    char hex[TRIPI_SHA256_HEX];
    tripi_sha256_bytes_hex(jb.buf ? jb.buf : "", jb.len, hex);
    tripi_jb_free(&jb);
    snprintf(m->manifest_digest, sizeof(m->manifest_digest), "sha256:%s", hex);
}

static int hub_manifest_clone(TriPiHubManifest *dst, const TriPiHubManifest *src) {
    memset(dst, 0, sizeof(*dst));
    *dst = *src;
    dst->tmpl = NULL;
    dst->system_prompt = NULL;
    dst->license_text = NULL;
    if (src->tmpl) {
        dst->tmpl = hub_strdup_opt(src->tmpl);
        if (!dst->tmpl) goto oom;
    }
    if (src->system_prompt) {
        dst->system_prompt = hub_strdup_opt(src->system_prompt);
        if (!dst->system_prompt) goto oom;
    }
    if (src->license_text) {
        dst->license_text = hub_strdup_opt(src->license_text);
        if (!dst->license_text) goto oom;
    }
    return 0;
oom:
    tripi_ollama_hub_manifest_free(dst);
    return -1;
}

TriPiHubError tripi_ollama_hub_parse_manifest_json(const char *src, size_t len,
                                                   TriPiHubManifest *out,
                                                   char *err_buf, size_t err_cap) {
    if (!out) {
        hub_set_err(err_buf, err_cap, "null manifest output");
        return TRIPI_HUB_ERR_INVALID_ARG;
    }
    memset(out, 0, sizeof(*out));
    if (!src || len == 0u) {
        hub_set_err(err_buf, err_cap, "empty manifest JSON");
        return TRIPI_HUB_ERR_INVALID_ARG;
    }
    if (len > HUB_MAX_MANIFEST_FILE_BYTES) {
        hub_set_err(err_buf, err_cap, "manifest JSON exceeds %u bytes",
                    (unsigned)HUB_MAX_MANIFEST_FILE_BYTES);
        return TRIPI_HUB_ERR_TOO_LARGE;
    }

    TriPiJson *root = tripi_strict_cfg_parse(src, len, HUB_MAX_MANIFEST_FILE_BYTES,
                                             err_buf, err_cap);
    if (!root) return TRIPI_HUB_ERR_INVALID_ARG;
    if (root->type != TRIPI_JSON_OBJECT) {
        tripi_json_free(root);
        hub_set_err(err_buf, err_cap, "manifest root must be a JSON object");
        return TRIPI_HUB_ERR_INVALID_ARG;
    }

    static const char *const kKeys[] = {
        "schema_version", "model", "base_from", "model_digest", "manifest_digest",
        "files", "adapters", "parameters", "role", "device_policy",
        "resident_bytes", "ttl_seconds", "created_epoch", "catalog_version",
        "template", "system", "license"
    };
    if (tripi_strict_cfg_check_allowed_keys(root, kKeys,
            sizeof(kKeys) / sizeof(kKeys[0]), err_buf, err_cap) != 0) {
        tripi_json_free(root);
        return TRIPI_HUB_ERR_INVALID_ARG;
    }

    TriPiHubError rc = TRIPI_HUB_ERR_INVALID_ARG;
    uint64_t sv = 1u;
    const TriPiJson *jsv = tripi_json_get(root, "schema_version");
    if (jsv) {
        if (tripi_strict_cfg_as_u64(jsv, 1u, 1u, &sv, err_buf, err_cap) != 0) goto fail;
    }
    out->schema_version = (uint32_t)sv;

    const char *mname = NULL, *mdig = NULL;
    size_t mlen = 0u, mdlen = 0u;
    if (tripi_strict_cfg_as_str(tripi_json_get(root, "model"), 1u, TRIPI_HUB_MAX_MODEL_NAME_LEN,
                                &mname, &mlen, err_buf, err_cap) != 0) {
        goto fail;
    }
    if (tripi_ollama_hub_validate_model_name(mname, mlen, out->model, sizeof(out->model),
                                             err_buf, err_cap) != TRIPI_HUB_OK) {
        goto fail;
    }
    if (tripi_strict_cfg_as_str(tripi_json_get(root, "model_digest"),
                                TRIPI_HUB_DIGEST_LEN, TRIPI_HUB_DIGEST_LEN,
                                &mdig, &mdlen, err_buf, err_cap) != 0 ||
        tripi_ollama_hub_validate_digest(mdig, mdlen, NULL, NULL) != TRIPI_HUB_OK) {
        hub_set_err(err_buf, err_cap, "manifest missing valid strict model_digest");
        goto fail;
    }
    snprintf(out->model_digest, sizeof(out->model_digest), "%s", mdig);

    const TriPiJson *jbf = tripi_json_get(root, "base_from");
    if (jbf && jbf->type != TRIPI_JSON_NULL) {
        const char *bf = NULL;
        size_t bflen = 0u;
        if (tripi_strict_cfg_as_str(jbf, 1u, TRIPI_HUB_MAX_MODEL_NAME_LEN,
                                    &bf, &bflen, err_buf, err_cap) != 0) {
            goto fail;
        }
        if (tripi_ollama_hub_validate_digest(bf, bflen, NULL, NULL) != TRIPI_HUB_OK &&
            tripi_ollama_hub_validate_model_name(bf, bflen, NULL, 0u, err_buf, err_cap) != TRIPI_HUB_OK) {
            hub_set_err(err_buf, err_cap, "invalid manifest base_from");
            goto fail;
        }
        snprintf(out->base_from, sizeof(out->base_from), "%.*s", (int)bflen, bf);
    }

    const TriPiJson *jmdig = tripi_json_get(root, "manifest_digest");
    if (jmdig && jmdig->type != TRIPI_JSON_NULL) {
        const char *ms = NULL;
        size_t mslen = 0u;
        if (tripi_strict_cfg_as_str(jmdig, TRIPI_HUB_DIGEST_LEN, TRIPI_HUB_DIGEST_LEN,
                                    &ms, &mslen, err_buf, err_cap) != 0 ||
            tripi_ollama_hub_validate_digest(ms, mslen, NULL, NULL) != TRIPI_HUB_OK) {
            hub_set_err(err_buf, err_cap, "invalid manifest_digest");
            goto fail;
        }
        snprintf(out->manifest_digest, sizeof(out->manifest_digest), "%s", ms);
    }

    rc = hub_parse_files_json(tripi_json_get(root, "files"), out->files, &out->n_files,
                              err_buf, err_cap);
    if (rc != TRIPI_HUB_OK) goto fail;

    rc = hub_parse_adapters_json(tripi_json_get(root, "adapters"), out->adapters, &out->n_adapters,
                                 err_buf, err_cap);
    if (rc != TRIPI_HUB_OK) goto fail;

    rc = hub_parse_parameters_json(tripi_json_get(root, "parameters"), &out->params,
                                   err_buf, err_cap);
    if (rc != TRIPI_HUB_OK) goto fail;

    out->role = TRIPI_MODEL_ROLE_CHAT;
    const TriPiJson *jrole = tripi_json_get(root, "role");
    if (jrole && jrole->type != TRIPI_JSON_NULL) {
        const char *rs = NULL;
        size_t rlen = 0u;
        if (tripi_strict_cfg_as_str(jrole, 1u, 32u, &rs, &rlen, err_buf, err_cap) != 0 ||
            tripi_model_role_parse(rs, &out->role) != 0) {
            hub_set_err(err_buf, err_cap, "invalid manifest role");
            rc = TRIPI_HUB_ERR_INVALID_ARG;
            goto fail;
        }
    }

    out->device_policy = TRIPI_DEV_POLICY_AUTO;
    const TriPiJson *jdp = tripi_json_get(root, "device_policy");
    if (jdp && jdp->type != TRIPI_JSON_NULL) {
        const char *ds = NULL;
        size_t dlen = 0u;
        if (tripi_strict_cfg_as_str(jdp, 1u, 32u, &ds, &dlen, err_buf, err_cap) != 0 ||
            tripi_device_policy_parse(ds, &out->device_policy) != 0) {
            hub_set_err(err_buf, err_cap, "invalid manifest device_policy");
            rc = TRIPI_HUB_ERR_INVALID_ARG;
            goto fail;
        }
    }

    out->resident_bytes = 1u;
    const TriPiJson *jrb = tripi_json_get(root, "resident_bytes");
    if (jrb && jrb->type != TRIPI_JSON_NULL) {
        if (tripi_strict_cfg_as_u64(jrb, 1u, UINT64_MAX, &out->resident_bytes,
                                    err_buf, err_cap) != 0) {
            rc = TRIPI_HUB_ERR_INVALID_ARG;
            goto fail;
        }
    }

    out->ttl_seconds = TRIPI_CATALOG_DEFAULT_TTL_S;
    const TriPiJson *jttl = tripi_json_get(root, "ttl_seconds");
    if (jttl && jttl->type != TRIPI_JSON_NULL) {
        if (tripi_strict_cfg_as_i64(jttl, -1LL, TRIPI_CATALOG_MAX_TTL_S, &out->ttl_seconds,
                                    err_buf, err_cap) != 0) {
            rc = TRIPI_HUB_ERR_INVALID_ARG;
            goto fail;
        }
    }

    const TriPiJson *jce = tripi_json_get(root, "created_epoch");
    if (jce && jce->type != TRIPI_JSON_NULL) {
        if (tripi_strict_cfg_as_i64(jce, 0LL, INT64_MAX, &out->created_epoch,
                                    err_buf, err_cap) != 0) {
            rc = TRIPI_HUB_ERR_INVALID_ARG;
            goto fail;
        }
    }

    const TriPiJson *jcv = tripi_json_get(root, "catalog_version");
    if (jcv && jcv->type != TRIPI_JSON_NULL) {
        if (tripi_strict_cfg_as_u64(jcv, 0u, UINT64_MAX, &out->catalog_version,
                                    err_buf, err_cap) != 0) {
            rc = TRIPI_HUB_ERR_INVALID_ARG;
            goto fail;
        }
    }

    const TriPiJson *jtmpl = tripi_json_get(root, "template");
    if (jtmpl && jtmpl->type != TRIPI_JSON_NULL) {
        const char *s = NULL;
        size_t slen = 0u;
        if (tripi_strict_cfg_as_str(jtmpl, 0u, TRIPI_HUB_MAX_TEMPLATE_BYTES,
                                    &s, &slen, err_buf, err_cap) != 0) {
            rc = TRIPI_HUB_ERR_INVALID_ARG;
            goto fail;
        }
        out->tmpl = hub_strndup(s, slen);
        if (!out->tmpl) { rc = TRIPI_HUB_ERR_OOM; goto fail; }
    }

    const TriPiJson *jsys = tripi_json_get(root, "system");
    if (jsys && jsys->type != TRIPI_JSON_NULL) {
        const char *s = NULL;
        size_t slen = 0u;
        if (tripi_strict_cfg_as_str(jsys, 0u, TRIPI_HUB_MAX_SYSTEM_BYTES,
                                    &s, &slen, err_buf, err_cap) != 0) {
            rc = TRIPI_HUB_ERR_INVALID_ARG;
            goto fail;
        }
        out->system_prompt = hub_strndup(s, slen);
        if (!out->system_prompt) { rc = TRIPI_HUB_ERR_OOM; goto fail; }
    }

    const TriPiJson *jlic = tripi_json_get(root, "license");
    if (jlic && jlic->type != TRIPI_JSON_NULL) {
        const char *s = NULL;
        size_t slen = 0u;
        if (tripi_strict_cfg_as_str(jlic, 0u, TRIPI_HUB_MAX_LICENSE_BYTES,
                                    &s, &slen, err_buf, err_cap) != 0) {
            rc = TRIPI_HUB_ERR_INVALID_ARG;
            goto fail;
        }
        out->license_text = hub_strndup(s, slen);
        if (!out->license_text) { rc = TRIPI_HUB_ERR_OOM; goto fail; }
    }

    if (out->manifest_digest[0] == '\0') {
        hub_compute_manifest_digest(out);
    }
    tripi_json_free(root);
    return TRIPI_HUB_OK;

fail:
    tripi_json_free(root);
    tripi_ollama_hub_manifest_free(out);
    return rc;
}

/* ============================================================================
 * Internal Hub State & Locking (Strict Order: mutation_mu -> mu -> upload_store->mu)
 * ============================================================================ */

typedef struct {
    bool             in_use;
    TriPiHubBlobInfo info;
} HubBlobSlot;

typedef struct {
    bool             in_use;
    TriPiHubManifest manifest;
} HubManifestSlot;

typedef struct {
    bool in_use;
    char digest[TRIPI_HUB_DIGEST_BUF];
} HubActivePull;

struct TriPiOllamaHub {
    pthread_mutex_t       mutation_mu; /* Serializes create/copy/delete/pull-commit/recover */
    pthread_mutex_t       mu;          /* Protects blobs[], manifests[], stats, catalog_version, pull locks */
    pthread_cond_t        pull_lock_cv;/* Signals per-digest pull completion */

    TriPiOllamaHubConfig  cfg;
    char                  store_dir[TRIPI_HUB_MAX_PATH_LEN];
    char                  blobs_dir[TRIPI_HUB_MAX_PATH_LEN];
    char                  blobs_stage_dir[TRIPI_HUB_MAX_PATH_LEN];
    char                  blob_index_path[TRIPI_HUB_MAX_PATH_LEN];
    char                  manifests_dir[TRIPI_HUB_MAX_PATH_LEN];
    char                  resume_dir[TRIPI_HUB_MAX_PATH_LEN];

    TriPiUploadStore     *upload_store;

    HubBlobSlot          *blobs;
    size_t                blobs_cap;
    uint32_t              blobs_used;
    uint64_t              committed_blob_bytes;
    uint64_t              pull_staged_bytes; /* Quota-counted in-flight pull staging bytes */

    HubActivePull        *active_pulls;
    size_t                active_pulls_cap;

    HubManifestSlot      *manifests;
    size_t                manifests_cap;
    uint32_t              manifests_used;

    uint64_t              catalog_version;
    uint64_t              tmp_seq;

    uint64_t              total_blobs_uploaded;
    uint64_t              total_blobs_reclaimed;
    uint64_t              total_creates;
    uint64_t              total_copies;
    uint64_t              total_deletes;
    uint64_t              total_rollbacks;
    uint64_t              total_lease_rejects;
    uint64_t              total_pulls;
    uint64_t              total_pushes;
};

struct TriPiOllamaBlobSession {
    TriPiOllamaHub     *hub;
    TriPiUploadSession *usess;
    char                digest[TRIPI_HUB_DIGEST_BUF];
    char                sha256_hex[TRIPI_SHA256_HEX];
    bool                active;
};

static uint64_t hub_next_seq_locked(TriPiOllamaHub *hub) {
    return ++hub->tmp_seq;
}

static void hub_blob_canonical_path(const TriPiOllamaHub *hub,
                                    const char *hex64,
                                    char *out, size_t out_cap) {
    (void)snprintf(out, out_cap, "%.420s/sha256-%.64s", hub->blobs_dir, hex64);
}

static void hub_manifest_file_path(const TriPiOllamaHub *hub,
                                   const char *canonical_model,
                                   char *out, size_t out_cap) {
    char name_hex[TRIPI_SHA256_HEX];
    tripi_sha256_bytes_hex(canonical_model, strlen(canonical_model), name_hex);
    (void)snprintf(out, out_cap, "%.420s/m-%.64s.json", hub->manifests_dir, name_hex);
}

/* Authorization guard matching H2 401/403/503 admin matrix. */
static TriPiHubError hub_check_admin_principal(const TriPiOllamaHub *hub,
                                               const TriPiAuthPrincipal *p,
                                               char *err_buf, size_t err_cap) {
    if (!hub) return TRIPI_HUB_ERR_INVALID_ARG;
    if (!p) {
        hub_set_err(err_buf, err_cap, "authentication required for model management");
        return TRIPI_HUB_ERR_UNAUTHENTICATED;
    }
    if (p->mode == TRIPI_AUTH_MODE_NONE) {
        hub_set_err(err_buf, err_cap,
                    "model management endpoints are disabled; configure --auth-config with admin scope");
        return TRIPI_HUB_ERR_DISABLED;
    }
    if (p->mode == TRIPI_AUTH_MODE_LEGACY_KEY) {
        if (!p->authenticated) {
            hub_set_err(err_buf, err_cap, "invalid API key");
            return TRIPI_HUB_ERR_UNAUTHENTICATED;
        }
        hub_set_err(err_buf, err_cap,
                    "legacy --api-key cannot access admin model management routes");
        return TRIPI_HUB_ERR_FORBIDDEN;
    }
    /* TRIPI_AUTH_MODE_SCOPED */
    if (!p->authenticated) {
        hub_set_err(err_buf, err_cap, "missing or invalid credentials");
        return TRIPI_HUB_ERR_UNAUTHENTICATED;
    }
    if ((p->scopes & TRIPI_AUTH_SCOPE_ADMIN) == 0u) {
        hub_set_err(err_buf, err_cap, "explicit admin scope required");
        return TRIPI_HUB_ERR_FORBIDDEN;
    }
    if (!hub->cfg.admin_enabled) {
        hub_set_err(err_buf, err_cap, "administration endpoints are disabled by configuration");
        return TRIPI_HUB_ERR_DISABLED;
    }
    if (hub->cfg.auth && !tripi_auth_can_mutate_model(hub->cfg.auth, p)) {
        if (!tripi_auth_admin_enabled(hub->cfg.auth)) {
            hub_set_err(err_buf, err_cap, "administration endpoints are disabled by auth config");
            return TRIPI_HUB_ERR_DISABLED;
        }
        hub_set_err(err_buf, err_cap, "admin authorization denied");
        return TRIPI_HUB_ERR_FORBIDDEN;
    }
    return TRIPI_HUB_OK;
}

static HubBlobSlot *hub_find_blob_locked(TriPiOllamaHub *hub, const char *digest) {
    for (size_t i = 0u; i < hub->blobs_cap; i++) {
        if (hub->blobs[i].in_use && strcmp(hub->blobs[i].info.digest, digest) == 0) {
            return &hub->blobs[i];
        }
    }
    return NULL;
}

static HubBlobSlot *hub_find_free_blob_locked(TriPiOllamaHub *hub) {
    for (size_t i = 0u; i < hub->blobs_cap; i++) {
        if (!hub->blobs[i].in_use) return &hub->blobs[i];
    }
    return NULL;
}

static HubManifestSlot *hub_find_manifest_locked(TriPiOllamaHub *hub, const char *canonical) {
    for (size_t i = 0u; i < hub->manifests_cap; i++) {
        if (hub->manifests[i].in_use &&
            strcmp(hub->manifests[i].manifest.model, canonical) == 0) {
            return &hub->manifests[i];
        }
    }
    return NULL;
}

static HubManifestSlot *hub_find_free_manifest_locked(TriPiOllamaHub *hub) {
    for (size_t i = 0u; i < hub->manifests_cap; i++) {
        if (!hub->manifests[i].in_use) return &hub->manifests[i];
    }
    return NULL;
}

/* Collect deduplicated blob digests referenced by a manifest (model_digest + files + adapters). */
static size_t hub_manifest_unique_digests(const TriPiHubManifest *m,
                                          char out[][TRIPI_HUB_DIGEST_BUF],
                                          size_t cap) {
    size_t n = 0u;
    const char *cands[HUB_MAX_UNIQUE_BLOBS_PER_MANIFEST];
    size_t nc = 0u;
    if (m->model_digest[0] != '\0') cands[nc++] = m->model_digest;
    for (size_t i = 0u; i < m->n_files && nc < HUB_MAX_UNIQUE_BLOBS_PER_MANIFEST; i++) {
        if (m->files[i].digest[0] != '\0') cands[nc++] = m->files[i].digest;
    }
    for (size_t i = 0u; i < m->n_adapters && nc < HUB_MAX_UNIQUE_BLOBS_PER_MANIFEST; i++) {
        if (m->adapters[i].digest[0] != '\0') cands[nc++] = m->adapters[i].digest;
    }
    for (size_t i = 0u; i < nc && n < cap; i++) {
        bool dup = false;
        for (size_t j = 0u; j < n; j++) {
            if (strcmp(out[j], cands[i]) == 0) { dup = true; break; }
        }
        if (!dup) {
            snprintf(out[n], TRIPI_HUB_DIGEST_BUF, "%s", cands[i]);
            n++;
        }
    }
    return n;
}

/* Persist blob_index.json atomically (caller holds hub->mu or passes snapshot). */
static TriPiHubError hub_persist_blob_index_locked(TriPiOllamaHub *hub,
                                                   char *err_buf, size_t err_cap) {
    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 512u + (size_t)hub->blobs_used * 160u);
    tripi_jb_printf(&jb, "{\"schema_version\":1,\"catalog_version\":%" PRIu64 ",\"blobs\":[",
                    hub->catalog_version);
    bool first = true;
    for (size_t i = 0u; i < hub->blobs_cap; i++) {
        if (!hub->blobs[i].in_use) continue;
        const TriPiHubBlobInfo *bi = &hub->blobs[i].info;
        if (!first) tripi_jb_putc(&jb, ',');
        first = false;
        tripi_jb_puts(&jb, "{\"digest\":");
        tripi_jb_cstr(&jb, bi->digest);
        tripi_jb_printf(&jb, ",\"size_bytes\":%" PRIu64 ",\"refcount\":%" PRIu32
                        ",\"created_epoch\":%" PRId64 "}",
                        bi->size_bytes, bi->refcount, bi->created_epoch);
    }
    tripi_jb_puts(&jb, "]}");

    uint64_t seq = hub_next_seq_locked(hub);
    TriPiHubError rc = hub_write_file_atomic(hub->blobs_dir, hub->blob_index_path, seq,
                                             jb.buf, jb.len, hub->cfg.sync_on_commit,
                                             err_buf, err_cap);
    tripi_jb_free(&jb);
    return rc;
}

static TriPiHubError hub_persist_manifest_file(TriPiOllamaHub *hub,
                                               const TriPiHubManifest *m,
                                               uint64_t seq,
                                               char *err_buf, size_t err_cap) {
    char mpath[TRIPI_HUB_MAX_PATH_LEN];
    hub_manifest_file_path(hub, m->model, mpath, sizeof(mpath));
    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 1024u);
    hub_serialize_manifest_body(m, true, &jb);
    TriPiHubError rc = hub_write_file_atomic(hub->manifests_dir, mpath, seq,
                                             jb.buf, jb.len, hub->cfg.sync_on_commit,
                                             err_buf, err_cap);
    tripi_jb_free(&jb);
    return rc;
}

/* ============================================================================
 * Crash-Safe Startup Recovery (Orphan Sweep & Refcount Rebuild from Manifests)
 * ============================================================================ */

static uint64_t hub_sweep_prefix_dir(const char *dir_path, const char *prefix_opt) {
    DIR *dp = opendir(dir_path);
    if (!dp) return 0u;
    uint64_t swept = 0u;
    size_t plen = prefix_opt ? strlen(prefix_opt) : 0u;
    struct dirent *de;
    while ((de = readdir(dp)) != NULL) {
        if (strcmp(de->d_name, ".") == 0 || strcmp(de->d_name, "..") == 0) continue;
        if (prefix_opt && strncmp(de->d_name, prefix_opt, plen) != 0) continue;
        char full[TRIPI_HUB_MAX_PATH_LEN];
        int n = snprintf(full, sizeof(full), "%s/%s", dir_path, de->d_name);
        if (n <= 0 || (size_t)n >= sizeof(full)) continue;
        struct stat sb;
        if (lstat(full, &sb) == 0 && (S_ISREG(sb.st_mode) || S_ISLNK(sb.st_mode))) {
            if (unlink(full) == 0) swept++;
        }
    }
    closedir(dp);
    return swept;
}

static TriPiHubError hub_recover_locked_mutation(TriPiOllamaHub *hub,
                                                 TriPiHubRecoveryStats *out_stats,
                                                 char *err_buf, size_t err_cap) {
    TriPiHubRecoveryStats st;
    memset(&st, 0, sizeof(st));

    /* 1. Sweep orphan staging files across H7 .tmp, blobs/sha256, blobs/.tmp-*, manifests/.tmp-*. */
    TriPiUploadSweepStats usw;
    memset(&usw, 0, sizeof(usw));
    (void)tripi_upload_sweep_orphans(hub->upload_store, &usw);
    st.orphan_upload_parts_swept = usw.orphans_removed;

    st.orphan_stage_files_swept += hub_sweep_prefix_dir(hub->blobs_stage_dir, NULL);
    st.orphan_stage_files_swept += hub_sweep_prefix_dir(hub->blobs_dir, ".tmp-");
    st.orphan_stage_files_swept += hub_sweep_prefix_dir(hub->manifests_dir, ".tmp-");
    st.orphan_resume_files_swept += hub_sweep_prefix_dir(hub->resume_dir, ".tmp-");

    /* Also sweep orphan resume .part without matching valid .meta */
    {
        DIR *rdp = opendir(hub->resume_dir);
        if (rdp) {
            struct dirent *de;
            while ((de = readdir(rdp)) != NULL) {
                if (strcmp(de->d_name, ".") == 0 || strcmp(de->d_name, "..") == 0) continue;
                size_t dlen = strlen(de->d_name);
                if (dlen > 5u && strcmp(de->d_name + dlen - 5u, ".part") == 0) {
                    char meta_path[TRIPI_HUB_MAX_PATH_LEN];
                    int mn = snprintf(meta_path, sizeof(meta_path), "%s/%.*s.meta",
                                      hub->resume_dir, (int)(dlen - 5u), de->d_name);
                    struct stat msb;
                    if (mn <= 0 || (size_t)mn >= sizeof(meta_path) || lstat(meta_path, &msb) != 0) {
                        char part_path[TRIPI_HUB_MAX_PATH_LEN];
                        int pn = snprintf(part_path, sizeof(part_path), "%s/%s",
                                          hub->resume_dir, de->d_name);
                        if (pn > 0 && (size_t)pn < sizeof(part_path) && unlink(part_path) == 0) {
                            st.orphan_resume_files_swept++;
                        }
                    }
                }
            }
            closedir(rdp);
        }
    }

    /* 2. Parse optional blob_index.json for supplementary metadata (catalog_version, sizes). */
    size_t idx_len = 0u;
    char *idx_raw = hub_read_bounded_file(hub->blob_index_path, HUB_MAX_INDEX_FILE_BYTES, &idx_len);
    TriPiJson *idx_json = NULL;
    if (idx_raw && idx_len > 0u) {
        idx_json = tripi_strict_cfg_parse(idx_raw, idx_len, HUB_MAX_INDEX_FILE_BYTES, NULL, 0u);
    }
    free(idx_raw);

    pthread_mutex_lock(&hub->mu);

    /* Reset in-memory blob & manifest tables cleanly before authoritative disk rebuild. */
    for (size_t i = 0u; i < hub->manifests_cap; i++) {
        if (hub->manifests[i].in_use) {
            tripi_ollama_hub_manifest_free(&hub->manifests[i].manifest);
            hub->manifests[i].in_use = false;
        }
    }
    memset(hub->blobs, 0, hub->blobs_cap * sizeof(HubBlobSlot));
    hub->blobs_used = 0u;
    hub->manifests_used = 0u;
    hub->committed_blob_bytes = 0u;

    if (idx_json && idx_json->type == TRIPI_JSON_OBJECT) {
        uint64_t cv = 0u;
        const TriPiJson *jcv = tripi_json_get(idx_json, "catalog_version");
        if (jcv && tripi_strict_cfg_as_u64(jcv, 0u, UINT64_MAX, &cv, NULL, 0u) == 0) {
            if (cv > hub->catalog_version) hub->catalog_version = cv;
        }
    }

    /* 3. Scan <store_dir>/blobs/sha256-<64-lowercase-hex> authoritatively. */
    DIR *bdp = opendir(hub->blobs_dir);
    if (!bdp) {
        pthread_mutex_unlock(&hub->mu);
        tripi_json_free(idx_json);
        hub_set_err(err_buf, err_cap, "failed opening blobs dir '%s'", hub->blobs_dir);
        return TRIPI_HUB_ERR_IO;
    }
    struct dirent *de;
    while ((de = readdir(bdp)) != NULL) {
        if (strncmp(de->d_name, "sha256-", 7u) != 0) continue;
        const char *hex = de->d_name + 7u;
        if (strlen(hex) != 64u) continue;
        char dig[TRIPI_HUB_DIGEST_BUF];
        snprintf(dig, sizeof(dig), "sha256:%s", hex);
        if (tripi_ollama_hub_validate_digest(dig, TRIPI_HUB_DIGEST_LEN, NULL, NULL) != TRIPI_HUB_OK) {
            continue;
        }
        char full[TRIPI_HUB_MAX_PATH_LEN];
        hub_blob_canonical_path(hub, hex, full, sizeof(full));
        struct stat sb;
        if (lstat(full, &sb) != 0 || S_ISLNK(sb.st_mode) || !S_ISREG(sb.st_mode)) {
            continue;
        }
        HubBlobSlot *slot = hub_find_free_blob_locked(hub);
        if (!slot) break;
        slot->in_use = true;
        snprintf(slot->info.digest, sizeof(slot->info.digest), "%s", dig);
        snprintf(slot->info.sha256_hex, sizeof(slot->info.sha256_hex), "%s", hex);
        snprintf(slot->info.path, sizeof(slot->info.path), "%s", full);
        slot->info.size_bytes = sb.st_size > 0 ? (uint64_t)sb.st_size : 0u;
        slot->info.created_epoch = (int64_t)sb.st_mtime;
        slot->info.refcount = 0u; /* ALWAYS rebuilt from committed manifests below! */

        /* Merge supplementary metadata (e.g., created_epoch, logical size) if present */
        if (idx_json && idx_json->type == TRIPI_JSON_OBJECT) {
            const TriPiJson *jblobs = tripi_json_get(idx_json, "blobs");
            if (jblobs && jblobs->type == TRIPI_JSON_ARRAY) {
                for (size_t k = 0u; k < jblobs->v.arr.len; k++) {
                    const TriPiJson *jb = jblobs->v.arr.items[k];
                    const char *bd = tripi_json_get_str(jb, "digest", NULL);
                    if (bd && strcmp(bd, dig) == 0) {
                        uint64_t isz = 0u;
                        int64_t ice = 0;
                        if (slot->info.size_bytes == 0u &&
                            tripi_strict_cfg_as_u64(tripi_json_get(jb, "size_bytes"),
                                                    0u, UINT64_MAX, &isz, NULL, 0u) == 0) {
                            slot->info.size_bytes = isz;
                        }
                        if (tripi_strict_cfg_as_i64(tripi_json_get(jb, "created_epoch"),
                                                    0LL, INT64_MAX, &ice, NULL, 0u) == 0) {
                            slot->info.created_epoch = ice;
                        }
                        break;
                    }
                }
            }
        }

        hub->blobs_used++;
        uint64_t next_bytes = 0u;
        if (hub_u64_add(hub->committed_blob_bytes, slot->info.size_bytes, &next_bytes)) {
            hub->committed_blob_bytes = next_bytes;
        }
        st.blobs_recovered++;
    }
    closedir(bdp);
    tripi_json_free(idx_json);

    /* 4. Scan <store_dir>/manifests/m-*.json, validate every manifest & its blob refs,
     *    and rebuild all blob refcounts strictly from committed valid manifests. */
    DIR *mdp = opendir(hub->manifests_dir);
    if (!mdp) {
        pthread_mutex_unlock(&hub->mu);
        hub_set_err(err_buf, err_cap, "failed opening manifests dir '%s'", hub->manifests_dir);
        return TRIPI_HUB_ERR_IO;
    }
    while ((de = readdir(mdp)) != NULL) {
        size_t dlen = strlen(de->d_name);
        if (dlen < 8u || strncmp(de->d_name, "m-", 2u) != 0 ||
            strcmp(de->d_name + dlen - 5u, ".json") != 0) {
            continue;
        }
        char full[TRIPI_HUB_MAX_PATH_LEN];
        int n = snprintf(full, sizeof(full), "%s/%s", hub->manifests_dir, de->d_name);
        if (n <= 0 || (size_t)n >= sizeof(full)) continue;

        size_t mlen = 0u;
        char *mraw = hub_read_bounded_file(full, HUB_MAX_MANIFEST_FILE_BYTES, &mlen);
        if (!mraw) {
            st.manifests_invalid_skipped++;
            continue;
        }
        TriPiHubManifest mf;
        TriPiHubError perr = tripi_ollama_hub_parse_manifest_json(mraw, mlen, &mf, NULL, 0u);
        free(mraw);
        if (perr != TRIPI_HUB_OK) {
            st.manifests_invalid_skipped++;
            continue;
        }

        /* Verify every unique referenced blob exists in recovered blobs[] */
        char uniq[HUB_MAX_UNIQUE_BLOBS_PER_MANIFEST][TRIPI_HUB_DIGEST_BUF];
        size_t nu = hub_manifest_unique_digests(&mf, uniq, HUB_MAX_UNIQUE_BLOBS_PER_MANIFEST);
        bool all_present = (nu > 0u);
        for (size_t i = 0u; i < nu; i++) {
            if (!hub_find_blob_locked(hub, uniq[i])) {
                all_present = false;
                break;
            }
        }
        if (!all_present || hub_find_manifest_locked(hub, mf.model) != NULL) {
            tripi_ollama_hub_manifest_free(&mf);
            st.manifests_invalid_skipped++;
            continue;
        }

        HubManifestSlot *mslot = hub_find_free_manifest_locked(hub);
        if (!mslot) {
            tripi_ollama_hub_manifest_free(&mf);
            st.manifests_invalid_skipped++;
            continue;
        }
        mslot->in_use = true;
        mslot->manifest = mf; /* transfer ownership */
        hub->manifests_used++;
        if (mf.catalog_version > hub->catalog_version) {
            hub->catalog_version = mf.catalog_version;
        }
        for (size_t i = 0u; i < nu; i++) {
            HubBlobSlot *bs = hub_find_blob_locked(hub, uniq[i]);
            if (bs) {
                bs->info.refcount++;
                st.refcounts_rebuilt++;
            }
        }
        st.manifests_recovered++;
    }
    closedir(mdp);

    /* Persist freshly rebuilt authoritative blob_index.json */
    (void)hub_persist_blob_index_locked(hub, NULL, 0u);
    pthread_mutex_unlock(&hub->mu);

    if (out_stats) *out_stats = st;
    return TRIPI_HUB_OK;
}

/* ============================================================================
 * Hub Lifecycle, Stats & Versioned TriPiModelCatalog Synthesis
 * ============================================================================ */

TriPiOllamaHub *tripi_ollama_hub_create(const TriPiOllamaHubConfig *cfg,
                                        TriPiHubRecoveryStats *out_recovery,
                                        TriPiHubError *out_err,
                                        char *err_buf, size_t err_cap) {
    if (out_err) *out_err = TRIPI_HUB_OK;
    if (!cfg || !cfg->store_dir || cfg->store_dir[0] == '\0') {
        if (out_err) *out_err = TRIPI_HUB_ERR_INVALID_ARG;
        hub_set_err(err_buf, err_cap, "ollama hub requires non-empty store_dir");
        return NULL;
    }
    size_t rlen = strlen(cfg->store_dir);
    if (rlen > TRIPI_HUB_MAX_PATH_LEN - 128u) {
        if (out_err) *out_err = TRIPI_HUB_ERR_INVALID_ARG;
        hub_set_err(err_buf, err_cap, "ollama hub store_dir path too long");
        return NULL;
    }

    TriPiOllamaHub *hub = (TriPiOllamaHub *)calloc(1u, sizeof(*hub));
    if (!hub) {
        if (out_err) *out_err = TRIPI_HUB_ERR_OOM;
        hub_set_err(err_buf, err_cap, "out of memory allocating TriPiOllamaHub");
        return NULL;
    }

    if (pthread_mutex_init(&hub->mutation_mu, NULL) != 0) {
        free(hub);
        if (out_err) *out_err = TRIPI_HUB_ERR_OOM;
        return NULL;
    }
    if (pthread_mutex_init(&hub->mu, NULL) != 0) {
        pthread_mutex_destroy(&hub->mutation_mu);
        free(hub);
        if (out_err) *out_err = TRIPI_HUB_ERR_OOM;
        return NULL;
    }
    if (pthread_cond_init(&hub->pull_lock_cv, NULL) != 0) {
        pthread_mutex_destroy(&hub->mu);
        pthread_mutex_destroy(&hub->mutation_mu);
        free(hub);
        if (out_err) *out_err = TRIPI_HUB_ERR_OOM;
        return NULL;
    }

    hub->cfg = *cfg;
    if (hub->cfg.remote.max_redirects == 0u) {
        hub->cfg.remote.max_redirects = TRIPI_HUB_DEFAULT_MAX_REDIRECTS;
    }
    if (hub->cfg.remote.max_redirects > TRIPI_HUB_MAX_REDIRECTS_CAP) {
        hub->cfg.remote.max_redirects = TRIPI_HUB_MAX_REDIRECTS_CAP;
    }
    if (hub->cfg.remote.timeout_ms == 0u) {
        hub->cfg.remote.timeout_ms = TRIPI_HUB_DEFAULT_REMOTE_TIMEOUT_MS;
    }
    if (hub->cfg.catalog_ram_budget_bytes == 0u) {
        hub->cfg.catalog_ram_budget_bytes = TRIPI_HUB_DEFAULT_CATALOG_RAM_BYTES;
    }
    uint32_t max_b = cfg->max_blobs ? cfg->max_blobs : TRIPI_HUB_MAX_BLOBS_DEFAULT;
    if (max_b > TRIPI_HUB_MAX_BLOBS_CAP) max_b = TRIPI_HUB_MAX_BLOBS_CAP;
    uint32_t max_m = cfg->max_manifests ? cfg->max_manifests : TRIPI_HUB_MAX_MANIFESTS_DEFAULT;
    if (max_m > TRIPI_CATALOG_MAX_MODELS) max_m = TRIPI_CATALOG_MAX_MODELS;

    hub->blobs_cap = max_b;
    hub->manifests_cap = max_m;
    hub->active_pulls_cap = 64u;
    hub->blobs = (HubBlobSlot *)calloc(hub->blobs_cap, sizeof(HubBlobSlot));
    hub->manifests = (HubManifestSlot *)calloc(hub->manifests_cap, sizeof(HubManifestSlot));
    hub->active_pulls = (HubActivePull *)calloc(hub->active_pulls_cap, sizeof(HubActivePull));
    if (!hub->blobs || !hub->manifests || !hub->active_pulls) {
        free(hub->blobs);
        free(hub->manifests);
        free(hub->active_pulls);
        pthread_cond_destroy(&hub->pull_lock_cv);
        pthread_mutex_destroy(&hub->mu);
        pthread_mutex_destroy(&hub->mutation_mu);
        free(hub);
        if (out_err) *out_err = TRIPI_HUB_ERR_OOM;
        hub_set_err(err_buf, err_cap, "OOM allocating hub tables");
        return NULL;
    }

    memcpy(hub->store_dir, cfg->store_dir, rlen + 1u);
    (void)snprintf(hub->blobs_dir, sizeof(hub->blobs_dir), "%.*s/blobs", (int)rlen, hub->store_dir);
    (void)snprintf(hub->blobs_stage_dir, sizeof(hub->blobs_stage_dir), "%.*s/blobs/sha256", (int)rlen, hub->store_dir);
    (void)snprintf(hub->blob_index_path, sizeof(hub->blob_index_path), "%.*s/blobs/blob_index.json", (int)rlen, hub->store_dir);
    (void)snprintf(hub->manifests_dir, sizeof(hub->manifests_dir), "%.*s/manifests", (int)rlen, hub->store_dir);
    (void)snprintf(hub->resume_dir, sizeof(hub->resume_dir), "%.*s/hub_resume", (int)rlen, hub->store_dir);

    /* Create underlying H7 TriPiUploadStore (which also creates blobs/.tmp & blobs/sha256). */
    TriPiUploadConfig ucfg;
    tripi_upload_config_default(&ucfg, hub->store_dir);
    ucfg.admin_enabled = cfg->admin_enabled;
    ucfg.sync_on_commit = cfg->sync_on_commit;
    ucfg.min_free_disk_bytes = cfg->min_free_disk_bytes;
    ucfg.max_objects = max_b;
    ucfg.ns_policy[TRIPI_UPLOAD_NS_MODEL_BLOB].max_object_bytes =
        cfg->blob_max_bytes ? cfg->blob_max_bytes : TRIPI_UPLOAD_DEFAULT_BLOB_MAX_BYTES;
    ucfg.ns_policy[TRIPI_UPLOAD_NS_MODEL_BLOB].quota_bytes =
        cfg->blob_quota_bytes ? cfg->blob_quota_bytes : TRIPI_UPLOAD_DEFAULT_BLOB_QUOTA_BYTES;
    ucfg.global_quota_bytes = ucfg.ns_policy[TRIPI_UPLOAD_NS_MODEL_BLOB].quota_bytes +
                              ucfg.ns_policy[TRIPI_UPLOAD_NS_PRIVATE_ARTIFACT].quota_bytes;
    if (ucfg.global_quota_bytes < ucfg.ns_policy[TRIPI_UPLOAD_NS_MODEL_BLOB].quota_bytes) {
        ucfg.global_quota_bytes = UINT64_MAX;
    }
    ucfg.ns_policy[TRIPI_UPLOAD_NS_MODEL_BLOB].require_expected_sha256 = true;
    ucfg.ns_policy[TRIPI_UPLOAD_NS_MODEL_BLOB].allow_unscoped_local = false;
    ucfg.hooks = cfg->upload_hooks;

    TriPiUploadError uerr = TRIPI_UPLOAD_OK;
    hub->upload_store = tripi_upload_store_create(&ucfg, &uerr, err_buf, err_cap);
    if (!hub->upload_store) {
        if (out_err) *out_err = hub_map_upload_err(uerr);
        free(hub->blobs);
        free(hub->manifests);
        free(hub->active_pulls);
        pthread_cond_destroy(&hub->pull_lock_cv);
        pthread_mutex_destroy(&hub->mu);
        pthread_mutex_destroy(&hub->mutation_mu);
        free(hub);
        return NULL;
    }

    if (hub_ensure_dir(hub->manifests_dir) != 0 || hub_ensure_dir(hub->resume_dir) != 0) {
        int saved = errno;
        tripi_upload_store_destroy(hub->upload_store);
        free(hub->blobs);
        free(hub->manifests);
        free(hub->active_pulls);
        pthread_cond_destroy(&hub->pull_lock_cv);
        pthread_mutex_destroy(&hub->mu);
        pthread_mutex_destroy(&hub->mutation_mu);
        free(hub);
        if (out_err) *out_err = TRIPI_HUB_ERR_IO;
        hub_set_err(err_buf, err_cap, "failed creating hub directories: %s", strerror(saved));
        return NULL;
    }

    /* Perform authoritative crash-safe startup recovery. */
    pthread_mutex_lock(&hub->mutation_mu);
    TriPiHubError rerr = hub_recover_locked_mutation(hub, out_recovery, err_buf, err_cap);
    pthread_mutex_unlock(&hub->mutation_mu);
    if (rerr != TRIPI_HUB_OK) {
        tripi_ollama_hub_destroy(hub);
        if (out_err) *out_err = rerr;
        return NULL;
    }

    return hub;
}

void tripi_ollama_hub_destroy(TriPiOllamaHub *hub) {
    if (!hub) return;
    if (hub->manifests) {
        for (size_t i = 0u; i < hub->manifests_cap; i++) {
            if (hub->manifests[i].in_use) {
                tripi_ollama_hub_manifest_free(&hub->manifests[i].manifest);
            }
        }
        free(hub->manifests);
    }
    free(hub->blobs);
    free(hub->active_pulls);
    if (hub->upload_store) {
        tripi_upload_store_destroy(hub->upload_store);
    }
    /* Wipe optional remote bearer token from memory on teardown */
    volatile unsigned char *vp = (volatile unsigned char *)hub->cfg.remote.auth_bearer;
    for (size_t i = 0u; i < sizeof(hub->cfg.remote.auth_bearer); i++) vp[i] = 0u;

    pthread_cond_destroy(&hub->pull_lock_cv);
    pthread_mutex_destroy(&hub->mu);
    pthread_mutex_destroy(&hub->mutation_mu);
    free(hub);
}

TriPiHubError tripi_ollama_hub_recover(TriPiOllamaHub *hub,
                                       TriPiHubRecoveryStats *out_stats,
                                       char *err_buf, size_t err_cap) {
    if (!hub) return TRIPI_HUB_ERR_INVALID_ARG;
    pthread_mutex_lock(&hub->mutation_mu);
    TriPiHubError rc = hub_recover_locked_mutation(hub, out_stats, err_buf, err_cap);
    pthread_mutex_unlock(&hub->mutation_mu);
    return rc;
}

void tripi_ollama_hub_get_stats(TriPiOllamaHub *hub, TriPiOllamaHubStats *out) {
    if (!hub || !out) return;
    memset(out, 0, sizeof(*out));
    pthread_mutex_lock(&hub->mu);
    out->catalog_version       = hub->catalog_version;
    out->committed_blobs       = hub->blobs_used;
    out->committed_manifests   = hub->manifests_used;
    out->committed_blob_bytes  = hub->committed_blob_bytes;
    out->total_blobs_uploaded  = hub->total_blobs_uploaded;
    out->total_blobs_reclaimed = hub->total_blobs_reclaimed;
    out->total_creates         = hub->total_creates;
    out->total_copies          = hub->total_copies;
    out->total_deletes         = hub->total_deletes;
    out->total_rollbacks       = hub->total_rollbacks;
    out->total_lease_rejects   = hub->total_lease_rejects;
    out->total_pulls           = hub->total_pulls;
    out->total_pushes          = hub->total_pushes;
    pthread_mutex_unlock(&hub->mu);
    tripi_upload_store_get_stats(hub->upload_store, &out->upload_stats);
}

uint64_t tripi_ollama_hub_catalog_version(TriPiOllamaHub *hub) {
    if (!hub) return 0u;
    pthread_mutex_lock(&hub->mu);
    uint64_t v = hub->catalog_version;
    pthread_mutex_unlock(&hub->mu);
    return v;
}

static TriPiHubError hub_build_catalog_from_locked(TriPiOllamaHub *hub,
                                                   TriPiModelCatalog *out_cat,
                                                   char *err_buf, size_t err_cap) {
    tripi_model_catalog_init(out_cat);
    out_cat->ram_budget_bytes = hub->cfg.catalog_ram_budget_bytes;
    out_cat->is_legacy_single = false;
    if (hub->manifests_used == 0u) {
        return TRIPI_HUB_OK;
    }

    out_cat->models = (TriPiCatalogModelSpec *)calloc(hub->manifests_used,
                                                      sizeof(TriPiCatalogModelSpec));
    if (!out_cat->models) {
        hub_set_err(err_buf, err_cap, "OOM allocating candidate TriPiModelCatalog");
        return TRIPI_HUB_ERR_OOM;
    }

    size_t idx = 0u;
    for (size_t i = 0u; i < hub->manifests_cap; i++) {
        if (!hub->manifests[i].in_use) continue;
        const TriPiHubManifest *m = &hub->manifests[i].manifest;
        HubBlobSlot *mblob = hub_find_blob_locked(hub, m->model_digest);
        if (!mblob) {
            tripi_model_catalog_free(out_cat);
            hub_set_err(err_buf, err_cap, "manifest '%s' references missing model blob", m->model);
            return TRIPI_HUB_ERR_BLOB_NOT_FOUND;
        }

        TriPiCatalogModelSpec *sp = &out_cat->models[idx++];
        out_cat->n_models = idx;
        tripi_catalog_spec_init(sp);

        sp->id = hub_strdup_opt(m->model);
        sp->model_path = hub_strdup_opt(mblob->info.path);
        if (!sp->id || !sp->model_path) {
            tripi_model_catalog_free(out_cat);
            return TRIPI_HUB_ERR_OOM;
        }

        /* Add bare alias when canonical ends with ":latest" (unless colliding with another ID) */
        char bare[TRIPI_HUB_MAX_MODEL_NAME_LEN + 1u];
        if (hub_strip_latest_tag(m->model, bare, sizeof(bare))) {
            bool collides = false;
            for (size_t j = 0u; j < hub->manifests_cap; j++) {
                if (j != i && hub->manifests[j].in_use &&
                    strcmp(hub->manifests[j].manifest.model, bare) == 0) {
                    collides = true;
                    break;
                }
            }
            if (!collides) {
                sp->aliases = (char **)calloc(1u, sizeof(char *));
                if (!sp->aliases) {
                    tripi_model_catalog_free(out_cat);
                    return TRIPI_HUB_ERR_OOM;
                }
                sp->aliases[0] = hub_strdup_opt(bare);
                if (!sp->aliases[0]) {
                    tripi_model_catalog_free(out_cat);
                    return TRIPI_HUB_ERR_OOM;
                }
                sp->n_aliases = 1u;
            }
        }

        if (m->n_adapters > 0u) {
            HubBlobSlot *ablob = hub_find_blob_locked(hub, m->adapters[0].digest);
            if (ablob) {
                sp->lora_path = hub_strdup_opt(ablob->info.path);
                if (!sp->lora_path) {
                    tripi_model_catalog_free(out_cat);
                    return TRIPI_HUB_ERR_OOM;
                }
            }
        }

        sp->role = m->role;
        sp->device_policy = m->device_policy;
        sp->resident_bytes = m->resident_bytes ? m->resident_bytes
                           : (mblob->info.size_bytes ? mblob->info.size_bytes : 1u);
        sp->ttl_seconds = m->ttl_seconds;
        sp->pinned = (m->ttl_seconds == -1LL);
        sp->preload = false;
        sp->tmax = m->params.has_num_ctx ? m->params.num_ctx : TRIPI_CATALOG_DEFAULT_TMAX;
        sp->max_batch = TRIPI_CATALOG_DEFAULT_MAX_BATCH;
        sp->max_queued = TRIPI_CATALOG_DEFAULT_MAX_QUEUED;
        sp->max_queued_per_tenant = TRIPI_CATALOG_DEFAULT_MAX_QUEUED_TENANT;
        sp->default_max_tokens = (m->params.has_num_predict && m->params.num_predict > 0)
                               ? m->params.num_predict : TRIPI_CATALOG_DEFAULT_MAX_TOKENS;
        sp->default_temperature = m->params.has_temperature ? m->params.temperature : 0.0f;
        sp->default_top_k = m->params.has_top_k ? m->params.top_k : TRIPI_CATALOG_DEFAULT_TOP_K;
        sp->default_top_p = m->params.has_top_p ? m->params.top_p : TRIPI_CATALOG_DEFAULT_TOP_P;
        sp->default_repeat_penalty = m->params.has_repeat_penalty
                                   ? m->params.repeat_penalty
                                   : TRIPI_CATALOG_DEFAULT_REPEAT_PENALTY;
    }

    return TRIPI_HUB_OK;
}

TriPiHubError tripi_ollama_hub_build_catalog(TriPiOllamaHub *hub,
                                             TriPiModelCatalog *out_cat,
                                             char *err_buf, size_t err_cap) {
    if (!hub || !out_cat) return TRIPI_HUB_ERR_INVALID_ARG;
    pthread_mutex_lock(&hub->mu);
    TriPiHubError rc = hub_build_catalog_from_locked(hub, out_cat, err_buf, err_cap);
    pthread_mutex_unlock(&hub->mu);
    return rc;
}

TriPiHubError tripi_ollama_hub_get_manifest(TriPiOllamaHub *hub,
                                            const char *model,
                                            TriPiHubManifest *out_manifest) {
    if (!hub || !model || !out_manifest) return TRIPI_HUB_ERR_INVALID_ARG;
    char canon[TRIPI_HUB_MAX_MODEL_NAME_LEN + 1u];
    if (tripi_ollama_hub_validate_model_name(model, strlen(model), canon, sizeof(canon),
                                             NULL, 0u) != TRIPI_HUB_OK) {
        return TRIPI_HUB_ERR_INVALID_ARG;
    }
    pthread_mutex_lock(&hub->mu);
    HubManifestSlot *ms = hub_find_manifest_locked(hub, canon);
    if (!ms) {
        pthread_mutex_unlock(&hub->mu);
        return TRIPI_HUB_ERR_NOT_FOUND;
    }
    int rc = hub_manifest_clone(out_manifest, &ms->manifest);
    pthread_mutex_unlock(&hub->mu);
    return rc == 0 ? TRIPI_HUB_OK : TRIPI_HUB_ERR_OOM;
}

/* ============================================================================
 * Admin-Only Content-Addressed Blob Store API (Backed by H7 TriPiUploadSession)
 * ============================================================================ */

TriPiHubError tripi_ollama_hub_blob_head(TriPiOllamaHub *hub,
                                         const TriPiAuthPrincipal *principal,
                                         const char *digest,
                                         TriPiHubBlobInfo *out_info,
                                         char *err_buf, size_t err_cap) {
    if (!hub || !digest) {
        hub_set_err(err_buf, err_cap, "invalid blob_head arguments");
        return TRIPI_HUB_ERR_INVALID_ARG;
    }
    TriPiHubError aerr = hub_check_admin_principal(hub, principal, err_buf, err_cap);
    if (aerr != TRIPI_HUB_OK) return aerr;

    if (tripi_ollama_hub_validate_digest(digest, strlen(digest), NULL, NULL) != TRIPI_HUB_OK) {
        hub_set_err(err_buf, err_cap,
                    "invalid blob digest (expected strict sha256:<64-lowercase-hex>)");
        return TRIPI_HUB_ERR_INVALID_ARG;
    }

    pthread_mutex_lock(&hub->mu);
    HubBlobSlot *bs = hub_find_blob_locked(hub, digest);
    if (!bs) {
        pthread_mutex_unlock(&hub->mu);
        hub_set_err(err_buf, err_cap, "blob not found");
        return TRIPI_HUB_ERR_BLOB_NOT_FOUND;
    }
    struct stat sb;
    if (lstat(bs->info.path, &sb) != 0 || S_ISLNK(sb.st_mode) || !S_ISREG(sb.st_mode)) {
        pthread_mutex_unlock(&hub->mu);
        hub_set_err(err_buf, err_cap, "blob file missing on disk");
        return TRIPI_HUB_ERR_BLOB_NOT_FOUND;
    }
    if (out_info) *out_info = bs->info;
    pthread_mutex_unlock(&hub->mu);
    return TRIPI_HUB_OK;
}

TriPiHubError tripi_ollama_hub_blob_begin(TriPiOllamaHub *hub,
                                          const TriPiAuthPrincipal *principal,
                                          const char *digest,
                                          TriPiUploadFraming framing,
                                          uint64_t declared_size,
                                          bool has_expected_size,
                                          uint32_t deadline_ms,
                                          TriPiOllamaBlobSession **out_sess,
                                          char *err_buf, size_t err_cap) {
    if (out_sess) *out_sess = NULL;
    if (!hub || !digest || !out_sess) {
        hub_set_err(err_buf, err_cap, "invalid blob_begin arguments");
        return TRIPI_HUB_ERR_INVALID_ARG;
    }
    TriPiHubError aerr = hub_check_admin_principal(hub, principal, err_buf, err_cap);
    if (aerr != TRIPI_HUB_OK) return aerr;

    char hex[TRIPI_SHA256_HEX];
    if (tripi_ollama_hub_validate_digest(digest, strlen(digest), NULL, hex) != TRIPI_HUB_OK) {
        hub_set_err(err_buf, err_cap,
                    "invalid blob digest (expected strict sha256:<64-lowercase-hex>)");
        return TRIPI_HUB_ERR_INVALID_ARG;
    }

    /* Check per-object ceiling (413) BEFORE quota accounting (507), matching H7 precedence. */
    bool check_size = (framing == TRIPI_UPLOAD_FRAMING_FIXED) || has_expected_size;
    uint64_t obj_limit = hub->cfg.blob_max_bytes ? hub->cfg.blob_max_bytes
                                                 : TRIPI_UPLOAD_DEFAULT_BLOB_MAX_BYTES;
    if (check_size && declared_size > obj_limit) {
        hub_set_err(err_buf, err_cap,
                    "declared blob size %" PRIu64 " exceeds max_object_bytes %" PRIu64,
                    declared_size, obj_limit);
        return TRIPI_HUB_ERR_TOO_LARGE;
    }

    /* Check hub-level blob quota accounting (covers recovered pre-existing blobs + active pull staging). */
    if (check_size && hub->cfg.blob_quota_bytes > 0u) {
        TriPiUploadStoreStats ust;
        memset(&ust, 0, sizeof(ust));
        tripi_upload_store_get_stats(hub->upload_store, &ust);
        pthread_mutex_lock(&hub->mu);
        bool exists = (hub_find_blob_locked(hub, digest) != NULL);
        uint64_t used = hub->committed_blob_bytes;
        uint64_t staged = hub->pull_staged_bytes;
        bool full_tbl = (!exists && hub->blobs_used >= hub->blobs_cap);
        pthread_mutex_unlock(&hub->mu);
        if (full_tbl) {
            hub_set_err(err_buf, err_cap, "blob metadata table full");
            return TRIPI_HUB_ERR_CAPACITY;
        }
        uint64_t total_with_res = 0u, with_staged = 0u, projected = 0u;
        if (!exists &&
            (!hub_u64_add(used, ust.ns_reserved_bytes[TRIPI_UPLOAD_NS_MODEL_BLOB], &total_with_res) ||
             !hub_u64_add(total_with_res, staged, &with_staged) ||
             !hub_u64_add(with_staged, declared_size, &projected) ||
             projected > hub->cfg.blob_quota_bytes)) {
            hub_set_err(err_buf, err_cap, "model blob quota exceeded");
            return TRIPI_HUB_ERR_QUOTA_EXCEEDED;
        }
    }

    TriPiUploadRequest ureq;
    memset(&ureq, 0, sizeof(ureq));
    ureq.ns                = TRIPI_UPLOAD_NS_MODEL_BLOB;
    ureq.framing           = framing;
    ureq.principal         = principal;
    ureq.declared_size     = declared_size;
    ureq.has_expected_size = has_expected_size;
    ureq.expected_sha256   = digest;
    ureq.client_filename   = NULL; /* NEVER accept client filenames for model blobs */
    ureq.content_type      = "application/octet-stream";
    ureq.deadline_ms       = deadline_ms;

    TriPiUploadSession *us = NULL;
    TriPiUploadError uerr = tripi_upload_begin(hub->upload_store, &ureq, &us, err_buf, err_cap);
    if (uerr != TRIPI_UPLOAD_OK || !us) {
        return hub_map_upload_err(uerr);
    }

    TriPiOllamaBlobSession *bs = (TriPiOllamaBlobSession *)calloc(1u, sizeof(*bs));
    if (!bs) {
        tripi_upload_abort(us);
        tripi_upload_session_destroy(us);
        hub_set_err(err_buf, err_cap, "OOM allocating blob session");
        return TRIPI_HUB_ERR_OOM;
    }
    bs->hub = hub;
    bs->usess = us;
    snprintf(bs->digest, sizeof(bs->digest), "%s", digest);
    snprintf(bs->sha256_hex, sizeof(bs->sha256_hex), "%s", hex);
    bs->active = true;
    *out_sess = bs;
    return TRIPI_HUB_OK;
}

TriPiHubError tripi_ollama_hub_blob_write(TriPiOllamaBlobSession *sess,
                                          const void *data, size_t len,
                                          char *err_buf, size_t err_cap) {
    if (!sess || !sess->active || !sess->usess) {
        hub_set_err(err_buf, err_cap, "blob session not active");
        return TRIPI_HUB_ERR_CONFLICT;
    }
    TriPiUploadError uerr = tripi_upload_write_chunk(sess->usess, data, len, err_buf, err_cap);
    if (uerr != TRIPI_UPLOAD_OK) {
        sess->active = false;
        return hub_map_upload_err(uerr);
    }
    return TRIPI_HUB_OK;
}

TriPiUploadChunkResult tripi_ollama_hub_blob_feed_chunked(TriPiOllamaBlobSession *sess,
                                                          const uint8_t *wire, size_t len,
                                                          size_t *out_consumed,
                                                          TriPiHubError *out_err,
                                                          char *err_buf, size_t err_cap) {
    if (out_err) *out_err = TRIPI_HUB_OK;
    if (!sess || !sess->active || !sess->usess) {
        if (out_err) *out_err = TRIPI_HUB_ERR_CONFLICT;
        hub_set_err(err_buf, err_cap, "blob session not active");
        return TRIPI_UPLOAD_CHUNK_ERROR;
    }
    TriPiUploadError uerr = TRIPI_UPLOAD_OK;
    TriPiUploadChunkResult cr = tripi_upload_feed_chunked(sess->usess, wire, len,
                                                          out_consumed, &uerr, err_buf, err_cap);
    if (cr == TRIPI_UPLOAD_CHUNK_ERROR) {
        sess->active = false;
        if (out_err) *out_err = hub_map_upload_err(uerr);
    }
    return cr;
}

TriPiHubError tripi_ollama_hub_blob_commit(TriPiOllamaBlobSession *sess,
                                           TriPiHubBlobInfo *out_info,
                                           char *err_buf, size_t err_cap) {
    if (!sess || !sess->active || !sess->usess) {
        hub_set_err(err_buf, err_cap, "blob session not active");
        return TRIPI_HUB_ERR_CONFLICT;
    }
    TriPiOllamaHub *hub = sess->hub;
    TriPiUploadObject uobj;
    memset(&uobj, 0, sizeof(uobj));
    TriPiUploadError uerr = tripi_upload_commit(sess->usess, &uobj, err_buf, err_cap);
    sess->active = false;
    if (uerr != TRIPI_UPLOAD_OK) {
        return hub_map_upload_err(uerr);
    }

    char canonical_path[TRIPI_HUB_MAX_PATH_LEN];
    hub_blob_canonical_path(hub, sess->sha256_hex, canonical_path, sizeof(canonical_path));

    pthread_mutex_lock(&hub->mu);
    HubBlobSlot *existing = hub_find_blob_locked(hub, sess->digest);
    if (existing) {
        /* Deduplicate without overwriting live inode; clean up H7 staging path if distinct. */
        if (!uobj.deduplicated && uobj.final_path[0] != '\0' &&
            strcmp(uobj.final_path, canonical_path) != 0) {
            (void)unlink(uobj.final_path);
        }
        TriPiHubBlobInfo ret = existing->info;
        ret.deduplicated = true;
        hub->total_blobs_uploaded++;
        pthread_mutex_unlock(&hub->mu);
        if (out_info) *out_info = ret;
        return TRIPI_HUB_OK;
    }

    HubBlobSlot *slot = hub_find_free_blob_locked(hub);
    if (!slot) {
        pthread_mutex_unlock(&hub->mu);
        if (uobj.final_path[0] != '\0') (void)unlink(uobj.final_path);
        hub_set_err(err_buf, err_cap, "blob table capacity exhausted");
        return TRIPI_HUB_ERR_CAPACITY;
    }

    /* Atomically move H7 verified blob into canonical <store_dir>/blobs/sha256-<hex>. */
    if (strcmp(uobj.final_path, canonical_path) != 0) {
        if (rename(uobj.final_path, canonical_path) != 0) {
            int saved = errno;
            pthread_mutex_unlock(&hub->mu);
            (void)unlink(uobj.final_path);
            hub_set_err(err_buf, err_cap, "atomic blob publish failed: %s", strerror(saved));
            return TRIPI_HUB_ERR_IO;
        }
        if (hub->cfg.sync_on_commit) {
            (void)hub_fsync_dir(hub->blobs_dir);
        }
    }

    slot->in_use = true;
    memset(&slot->info, 0, sizeof(slot->info));
    snprintf(slot->info.digest, sizeof(slot->info.digest), "%s", sess->digest);
    snprintf(slot->info.sha256_hex, sizeof(slot->info.sha256_hex), "%s", sess->sha256_hex);
    snprintf(slot->info.path, sizeof(slot->info.path), "%s", canonical_path);
    slot->info.size_bytes = uobj.size_bytes;
    slot->info.refcount = 0u;
    slot->info.created_epoch = (int64_t)time(NULL);
    slot->info.deduplicated = false;
    hub->blobs_used++;
    uint64_t next_b = 0u;
    if (hub_u64_add(hub->committed_blob_bytes, uobj.size_bytes, &next_b)) {
        hub->committed_blob_bytes = next_b;
    }
    hub->total_blobs_uploaded++;

    TriPiHubBlobInfo ret = slot->info;
    (void)hub_persist_blob_index_locked(hub, NULL, 0u);
    pthread_mutex_unlock(&hub->mu);

    if (out_info) *out_info = ret;
    return TRIPI_HUB_OK;
}

void tripi_ollama_hub_blob_abort(TriPiOllamaBlobSession *sess) {
    if (!sess) return;
    if (sess->usess) {
        tripi_upload_abort(sess->usess);
    }
    sess->active = false;
}

void tripi_ollama_hub_blob_session_destroy(TriPiOllamaBlobSession *sess) {
    if (!sess) return;
    if (sess->usess) {
        tripi_upload_session_destroy(sess->usess);
        sess->usess = NULL;
    }
    sess->active = false;
    free(sess);
}

uint64_t tripi_ollama_hub_blob_session_received(const TriPiOllamaBlobSession *sess) {
    if (!sess || !sess->usess) return 0u;
    return tripi_upload_session_received_bytes(sess->usess);
}

/* ============================================================================
 * Live-Lease Protection, S7 Adapter Gating & Atomic Manifest Mutations
 * ============================================================================ */

static TriPiHubError hub_check_not_leased_and_unload(TriPiOllamaHub *hub,
                                                     const char *canonical,
                                                     bool allow_idle_unload,
                                                     char *err_buf, size_t err_cap) {
    char bare[TRIPI_HUB_MAX_MODEL_NAME_LEN + 1u];
    bool has_bare = hub_strip_latest_tag(canonical, bare, sizeof(bare));

    if (hub->cfg.catalog_ops.check_leased) {
        if (hub->cfg.catalog_ops.check_leased(canonical, has_bare ? bare : NULL,
                                              hub->cfg.catalog_ops.user)) {
            pthread_mutex_lock(&hub->mu);
            hub->total_lease_rejects++;
            pthread_mutex_unlock(&hub->mu);
            hub_set_err(err_buf, err_cap,
                        "model '%s' holds active runtime lease(s) and cannot be modified or deleted",
                        canonical);
            return TRIPI_HUB_ERR_LEASED;
        }
    }

    if (hub->cfg.model_mgr) {
        const char *cands[2] = { canonical, has_bare ? bare : NULL };
        for (size_t i = 0u; i < 2u; i++) {
            if (!cands[i]) continue;
            TriPiModelSnapshot snap;
            memset(&snap, 0, sizeof(snap));
            if (tripi_model_manager_snapshot(hub->cfg.model_mgr, cands[i], &snap) != TRIPI_MM_OK) {
                continue;
            }
            if (snap.active_leases > 0u ||
                snap.state == TRIPI_MODEL_STATE_LOADING ||
                snap.state == TRIPI_MODEL_STATE_DRAINING ||
                snap.state == TRIPI_MODEL_STATE_RELOADING) {
                pthread_mutex_lock(&hub->mu);
                hub->total_lease_rejects++;
                pthread_mutex_unlock(&hub->mu);
                hub_set_err(err_buf, err_cap,
                            "model '%s' has %" PRIu32 " active lease(s) (state=%s)",
                            canonical, snap.active_leases, tripi_model_state_name(snap.state));
                return TRIPI_HUB_ERR_LEASED;
            }
            if (allow_idle_unload && snap.state == TRIPI_MODEL_STATE_READY) {
                char uerr[192] = {0};
                TriPiModelMgrStatus ust = tripi_model_manager_unload(
                    hub->cfg.model_mgr, cands[i], 0, uerr, sizeof(uerr));
                if (ust != TRIPI_MM_OK && ust != TRIPI_MM_ERR_ALREADY_EMPTY &&
                    ust != TRIPI_MM_ERR_NOT_FOUND) {
                    pthread_mutex_lock(&hub->mu);
                    hub->total_lease_rejects++;
                    pthread_mutex_unlock(&hub->mu);
                    hub_set_err(err_buf, err_cap,
                                "model '%s' could not be unloaded cleanly before mutation: %s",
                                canonical, uerr[0] ? uerr : tripi_model_mgr_status_name(ust));
                    return TRIPI_HUB_ERR_LEASED;
                }
            }
            break;
        }
    }
    return TRIPI_HUB_OK;
}

typedef struct {
    char   registered_ids[TRIPI_HUB_MAX_MANIFEST_ADAPTERS][TRIPI_LORA_REG_MAX_ID_LEN + 1u];
    size_t n_registered;
} HubAdapterRegTxn;

static void hub_adapter_txn_rollback(TriPiOllamaHub *hub, HubAdapterRegTxn *txn) {
    if (!hub || !hub->cfg.lora_registry || !txn) return;
    for (size_t i = 0u; i < txn->n_registered; i++) {
        (void)tripi_lora_registry_unregister(hub->cfg.lora_registry,
                                             txn->registered_ids[i], NULL, 0u);
    }
    txn->n_registered = 0u;
}

/* Gate adapter manifests strictly on S7 tripi_lora_registry capability & register entries.
 * Caller holds hub->mutation_mu (NOT hub->mu). */
static TriPiHubError hub_validate_and_register_adapters(TriPiOllamaHub *hub,
                                                        const TriPiAuthPrincipal *principal,
                                                        const TriPiHubManifest *m,
                                                        HubAdapterRegTxn *out_txn,
                                                        char *err_buf, size_t err_cap) {
    memset(out_txn, 0, sizeof(*out_txn));
    if (m->n_adapters == 0u) return TRIPI_HUB_OK;

    if (!hub->cfg.enable_adapter_manifests || !hub->cfg.lora_registry) {
        hub_set_err(err_buf, err_cap,
                    "adapter manifests are disabled (requires S7 tripi_lora_registry capability)");
        return TRIPI_HUB_ERR_ADAPTER_DISABLED;
    }

    if (hub->cfg.has_adapter_target) {
        char ferr[192] = {0};
        TriPiLoraRegStatus fst = tripi_lora_check_family_support(
            &hub->cfg.adapter_target, ferr, sizeof(ferr));
        if (fst != TRIPI_LORA_REG_OK) {
            hub_set_err(err_buf, err_cap, "adapter manifest rejected for target family: %s",
                        ferr[0] ? ferr : tripi_lora_reg_status_name(fst));
            return TRIPI_HUB_ERR_ADAPTER_INVALID;
        }
    }

    for (size_t i = 0u; i < m->n_adapters; i++) {
        const TriPiHubManifestAdapter *ad = &m->adapters[i];
        if (!tripi_lora_adapter_id_valid(ad->id, strlen(ad->id))) {
            hub_adapter_txn_rollback(hub, out_txn);
            hub_set_err(err_buf, err_cap, "invalid adapter id '%s'", ad->id);
            return TRIPI_HUB_ERR_ADAPTER_INVALID;
        }
        if (!isfinite(ad->scale) || ad->scale <= 0.0f ||
            ad->scale > TRIPI_LORA_REG_DEFAULT_MAX_SCALE) {
            hub_adapter_txn_rollback(hub, out_txn);
            hub_set_err(err_buf, err_cap, "invalid adapter scale for '%s'", ad->id);
            return TRIPI_HUB_ERR_ADAPTER_INVALID;
        }

        TriPiHubBlobInfo binfo;
        memset(&binfo, 0, sizeof(binfo));
        pthread_mutex_lock(&hub->mu);
        HubBlobSlot *bs = hub_find_blob_locked(hub, ad->digest);
        if (bs) binfo = bs->info;
        pthread_mutex_unlock(&hub->mu);
        if (binfo.digest[0] == '\0') {
            hub_adapter_txn_rollback(hub, out_txn);
            hub_set_err(err_buf, err_cap, "adapter blob '%s' not found", ad->digest);
            return TRIPI_HUB_ERR_BLOB_NOT_FOUND;
        }
        if (binfo.size_bytes == 0u ||
            !tripi_lora_path_valid(binfo.path, strlen(binfo.path)) ||
            !tripi_lora_sha256_hex_valid(binfo.sha256_hex, strlen(binfo.sha256_hex))) {
            hub_adapter_txn_rollback(hub, out_txn);
            hub_set_err(err_buf, err_cap, "adapter blob '%s' failed S7 path/size/digest validation",
                        ad->id);
            return TRIPI_HUB_ERR_ADAPTER_INVALID;
        }

        TriPiLoraEntrySnapshot existing;
        memset(&existing, 0, sizeof(existing));
        if (tripi_lora_registry_get_snapshot(hub->cfg.lora_registry, ad->id, &existing) ==
            TRIPI_LORA_REG_OK) {
            if (strcmp(existing.spec.sha256_hex, binfo.sha256_hex) != 0 ||
                strcmp(existing.spec.path, binfo.path) != 0) {
                hub_adapter_txn_rollback(hub, out_txn);
                hub_set_err(err_buf, err_cap,
                            "adapter id '%s' already registered in S7 with conflicting digest",
                            ad->id);
                return TRIPI_HUB_ERR_ADAPTER_INVALID;
            }
            continue; /* Already registered identically */
        }

        TriPiLoraRegSpec spec;
        memset(&spec, 0, sizeof(spec));
        snprintf(spec.id, sizeof(spec.id), "%s", ad->id);
        snprintf(spec.path, sizeof(spec.path), "%s", binfo.path);
        snprintf(spec.sha256_hex, sizeof(spec.sha256_hex), "%s", binfo.sha256_hex);
        spec.default_scale = ad->scale;
        spec.ram_bytes = binfo.size_bytes;
        spec.required_scopes = TRIPI_AUTH_SCOPE_INFERENCE;
        if (principal && principal->tenant_id[0] != '\0') {
            spec.allow_all_tenants = false;
            snprintf(spec.authorized_tenants[0], sizeof(spec.authorized_tenants[0]),
                     "%s", principal->tenant_id);
            spec.n_authorized_tenants = 1u;
        } else {
            spec.allow_all_tenants = true;
        }

        char rerr[192] = {0};
        TriPiLoraRegStatus rst = tripi_lora_registry_register(
            hub->cfg.lora_registry, &spec, rerr, sizeof(rerr));
        if (rst != TRIPI_LORA_REG_OK) {
            hub_adapter_txn_rollback(hub, out_txn);
            hub_set_err(err_buf, err_cap, "S7 adapter registration failed for '%s': %s",
                        ad->id, rerr[0] ? rerr : tripi_lora_reg_status_name(rst));
            return TRIPI_HUB_ERR_ADAPTER_INVALID;
        }
        snprintf(out_txn->registered_ids[out_txn->n_registered],
                 sizeof(out_txn->registered_ids[0]), "%s", ad->id);
        out_txn->n_registered++;
    }
    return TRIPI_HUB_OK;
}

/* Reclaim blobs whose refcount dropped to 0 (called under hub->mu + hub->mutation_mu). */
static void hub_decrement_and_gc_blobs_locked(TriPiOllamaHub *hub,
                                              const TriPiAuthPrincipal *principal,
                                              char digests[][TRIPI_HUB_DIGEST_BUF],
                                              size_t n_digests,
                                              bool unlink_zero_ref,
                                              uint32_t *out_reclaimed,
                                              uint32_t *out_preserved,
                                              uint64_t *out_bytes_reclaimed) {
    uint32_t reclaimed = 0u, preserved = 0u;
    uint64_t bytes = 0u;
    bool did_unlink = false;

    for (size_t i = 0u; i < n_digests; i++) {
        HubBlobSlot *bs = hub_find_blob_locked(hub, digests[i]);
        if (!bs) continue;
        if (bs->info.refcount > 0u) bs->info.refcount--;
        (void)tripi_upload_unpin_object(hub->upload_store, TRIPI_UPLOAD_NS_MODEL_BLOB,
                                        bs->info.digest);

        if (bs->info.refcount > 0u) {
            preserved++;
            continue;
        }
        if (!unlink_zero_ref) continue;

        /* Refcount reached 0: unlink canonical blob file & remove from H7 + hub table. */
        uint64_t sz = bs->info.size_bytes;
        if (unlink(bs->info.path) == 0 || errno == ENOENT) {
            did_unlink = true;
        }
        (void)tripi_upload_delete_object(hub->upload_store, TRIPI_UPLOAD_NS_MODEL_BLOB,
                                         principal, bs->info.digest, NULL, 0u);
        if (hub->committed_blob_bytes >= sz) hub->committed_blob_bytes -= sz;
        else hub->committed_blob_bytes = 0u;
        if (hub->blobs_used > 0u) hub->blobs_used--;
        hub->total_blobs_reclaimed++;
        memset(bs, 0, sizeof(*bs));
        reclaimed++;
        bytes += sz;
    }

    if (did_unlink && hub->cfg.sync_on_commit) {
        (void)hub_fsync_dir(hub->blobs_dir);
    }
    if (out_reclaimed) *out_reclaimed = reclaimed;
    if (out_preserved) *out_preserved = preserved;
    if (out_bytes_reclaimed) *out_bytes_reclaimed = bytes;
}

/* Shared atomic manifest upsert with versioned TriPiModelCatalog update & full rollback.
 * Caller holds hub->mutation_mu (NOT hub->mu). */
static TriPiHubError hub_commit_manifest_upsert_locked_mut(TriPiOllamaHub *hub,
                                                           const TriPiAuthPrincipal *principal,
                                                           TriPiHubManifest *cand,
                                                           bool *out_replaced,
                                                           uint64_t *out_cat_ver,
                                                           uint32_t *out_uniq_blobs,
                                                           uint32_t *out_adapters_reg,
                                                           char *err_buf, size_t err_cap) {
    if (out_replaced) *out_replaced = false;
    if (out_cat_ver) *out_cat_ver = 0u;
    if (out_uniq_blobs) *out_uniq_blobs = 0u;
    if (out_adapters_reg) *out_adapters_reg = 0u;

    /* 1. Validate unique blob set exists in committed blob table & compute resident_bytes. */
    char new_uniq[HUB_MAX_UNIQUE_BLOBS_PER_MANIFEST][TRIPI_HUB_DIGEST_BUF];
    size_t n_new_uniq = hub_manifest_unique_digests(cand, new_uniq, HUB_MAX_UNIQUE_BLOBS_PER_MANIFEST);
    if (n_new_uniq == 0u) {
        hub_set_err(err_buf, err_cap, "manifest references no model blobs");
        return TRIPI_HUB_ERR_INVALID_ARG;
    }

    uint64_t total_blob_sz = 0u;
    bool replacing = false;
    pthread_mutex_lock(&hub->mu);
    for (size_t i = 0u; i < n_new_uniq; i++) {
        HubBlobSlot *bs = hub_find_blob_locked(hub, new_uniq[i]);
        if (!bs) {
            pthread_mutex_unlock(&hub->mu);
            hub_set_err(err_buf, err_cap, "referenced blob '%s' not found in blob store",
                        new_uniq[i]);
            return TRIPI_HUB_ERR_BLOB_NOT_FOUND;
        }
        uint64_t next_sz = 0u;
        if (hub_u64_add(total_blob_sz, bs->info.size_bytes, &next_sz)) {
            total_blob_sz = next_sz;
        }
    }
    HubManifestSlot *existing_slot = hub_find_manifest_locked(hub, cand->model);
    if (existing_slot) {
        replacing = true;
    } else if (hub->manifests_used >= hub->manifests_cap) {
        pthread_mutex_unlock(&hub->mu);
        hub_set_err(err_buf, err_cap, "manifest catalog full (max %zu models)",
                    hub->manifests_cap);
        return TRIPI_HUB_ERR_CAPACITY;
    }
    uint64_t next_ver = hub->catalog_version + 1u;
    uint64_t file_seq = hub_next_seq_locked(hub);
    pthread_mutex_unlock(&hub->mu);

    /* 2. If overwriting existing model, enforce live-lease protection first. */
    if (replacing) {
        TriPiHubError lerr = hub_check_not_leased_and_unload(hub, cand->model, true,
                                                             err_buf, err_cap);
        if (lerr != TRIPI_HUB_OK) return lerr;
    }

    /* 3. Gate & validate adapters strictly on S7 tripi_lora_registry. */
    HubAdapterRegTxn ad_txn;
    TriPiHubError aerr = hub_validate_and_register_adapters(hub, principal, cand, &ad_txn,
                                                            err_buf, err_cap);
    if (aerr != TRIPI_HUB_OK) return aerr;

    /* Finalize manifest metadata & deterministic manifest_digest. */
    cand->schema_version = 1u;
    if (cand->resident_bytes == 0u) {
        cand->resident_bytes = total_blob_sz ? total_blob_sz : 1u;
    }
    if (cand->created_epoch == 0) {
        cand->created_epoch = (int64_t)time(NULL);
    }
    cand->catalog_version = next_ver;
    hub_compute_manifest_digest(cand);

    /* 4. Backup previous manifest (both in-memory and raw disk bytes) for rollback. */
    char mpath[TRIPI_HUB_MAX_PATH_LEN];
    hub_manifest_file_path(hub, cand->model, mpath, sizeof(mpath));
    char *old_file_bytes = NULL;
    size_t old_file_len = 0u;
    if (replacing) {
        old_file_bytes = hub_read_bounded_file(mpath, HUB_MAX_MANIFEST_FILE_BYTES, &old_file_len);
    }

    TriPiHubManifest old_mf_backup;
    memset(&old_mf_backup, 0, sizeof(old_mf_backup));
    bool has_old_backup = false;
    char old_uniq[HUB_MAX_UNIQUE_BLOBS_PER_MANIFEST][TRIPI_HUB_DIGEST_BUF];
    size_t n_old_uniq = 0u;

    /* 5. Atomically persist candidate manifest file to disk (temp + fsync + rename). */
    TriPiHubError werr = hub_persist_manifest_file(hub, cand, file_seq, err_buf, err_cap);
    if (werr != TRIPI_HUB_OK) {
        hub_adapter_txn_rollback(hub, &ad_txn);
        free(old_file_bytes);
        return werr;
    }

    /* 6. Tentatively update in-memory table + increment new refcounts + build candidate catalog. */
    TriPiModelCatalog cand_cat;
    tripi_model_catalog_init(&cand_cat);
    TriPiHubManifest cand_copy;
    if (hub_manifest_clone(&cand_copy, cand) != 0) {
        if (replacing && old_file_bytes) {
            pthread_mutex_lock(&hub->mu);
            uint64_t rseq = hub_next_seq_locked(hub);
            pthread_mutex_unlock(&hub->mu);
            (void)hub_write_file_atomic(hub->manifests_dir, mpath, rseq,
                                        old_file_bytes, old_file_len,
                                        hub->cfg.sync_on_commit, NULL, 0u);
        } else {
            (void)unlink(mpath);
        }
        hub_adapter_txn_rollback(hub, &ad_txn);
        free(old_file_bytes);
        return TRIPI_HUB_ERR_OOM;
    }

    pthread_mutex_lock(&hub->mu);
    HubManifestSlot *target_slot = hub_find_manifest_locked(hub, cand->model);
    if (target_slot) {
        old_mf_backup = target_slot->manifest; /* move out for rollback */
        has_old_backup = true;
        n_old_uniq = hub_manifest_unique_digests(&old_mf_backup, old_uniq,
                                                 HUB_MAX_UNIQUE_BLOBS_PER_MANIFEST);
        target_slot->manifest = cand_copy;
    } else {
        target_slot = hub_find_free_manifest_locked(hub);
        if (!target_slot) {
            pthread_mutex_unlock(&hub->mu);
            tripi_ollama_hub_manifest_free(&cand_copy);
            (void)unlink(mpath);
            hub_adapter_txn_rollback(hub, &ad_txn);
            free(old_file_bytes);
            hub_set_err(err_buf, err_cap, "manifest slot exhausted");
            return TRIPI_HUB_ERR_CAPACITY;
        }
        target_slot->in_use = true;
        target_slot->manifest = cand_copy;
        hub->manifests_used++;
    }

    for (size_t i = 0u; i < n_new_uniq; i++) {
        HubBlobSlot *bs = hub_find_blob_locked(hub, new_uniq[i]);
        if (bs) {
            bs->info.refcount++;
            (void)tripi_upload_pin_object(hub->upload_store, TRIPI_UPLOAD_NS_MODEL_BLOB,
                                          bs->info.digest);
        }
    }

    TriPiHubError berr = hub_build_catalog_from_locked(hub, &cand_cat, err_buf, err_cap);
    pthread_mutex_unlock(&hub->mu);

    /* 7. Apply versioned TriPiModelCatalog update OUTSIDE hub->mu; rollback on ANY error! */
    bool apply_failed = (berr != TRIPI_HUB_OK);
    if (!apply_failed && hub->cfg.catalog_ops.apply_catalog) {
        char cerr[256] = {0};
        if (hub->cfg.catalog_ops.apply_catalog(next_ver, &cand_cat, cerr, sizeof(cerr),
                                               hub->cfg.catalog_ops.user) != 0) {
            apply_failed = true;
            hub_set_err(err_buf, err_cap, "catalog update failed (rolled back): %s",
                        cerr[0] ? cerr : "apply_catalog returned error");
            berr = TRIPI_HUB_ERR_CATALOG_UPDATE;
        }
    }
    tripi_model_catalog_free(&cand_cat);

    if (apply_failed) {
        /* COMPLETE ATOMIC ROLLBACK: restore manifest slot, decrement tentative refcounts
         * WITHOUT unlinking pre-existing blobs, restore disk file, unregister S7 adapters. */
        pthread_mutex_lock(&hub->mu);
        hub_decrement_and_gc_blobs_locked(hub, principal, new_uniq, n_new_uniq,
                                          /*unlink_zero_ref=*/false, NULL, NULL, NULL);
        HubManifestSlot *cur = hub_find_manifest_locked(hub, cand->model);
        if (cur) {
            tripi_ollama_hub_manifest_free(&cur->manifest);
            if (has_old_backup) {
                cur->manifest = old_mf_backup;
                has_old_backup = false;
            } else {
                cur->in_use = false;
                if (hub->manifests_used > 0u) hub->manifests_used--;
            }
        }
        uint64_t rseq = hub_next_seq_locked(hub);
        hub->total_rollbacks++;
        pthread_mutex_unlock(&hub->mu);

        if (replacing && old_file_bytes) {
            (void)hub_write_file_atomic(hub->manifests_dir, mpath, rseq,
                                        old_file_bytes, old_file_len,
                                        hub->cfg.sync_on_commit, NULL, 0u);
        } else {
            (void)unlink(mpath);
            if (hub->cfg.sync_on_commit) (void)hub_fsync_dir(hub->manifests_dir);
        }
        if (has_old_backup) tripi_ollama_hub_manifest_free(&old_mf_backup);
        hub_adapter_txn_rollback(hub, &ad_txn);
        free(old_file_bytes);
        return berr;
    }

    /* 8. Commit: bump catalog_version, GC replaced old manifest blobs if overwriting,
     *    and atomically persist updated blob_index.json. */
    pthread_mutex_lock(&hub->mu);
    hub->catalog_version = next_ver;
    if (has_old_backup) {
        hub_decrement_and_gc_blobs_locked(hub, principal, old_uniq, n_old_uniq,
                                          /*unlink_zero_ref=*/true, NULL, NULL, NULL);
    }
    (void)hub_persist_blob_index_locked(hub, NULL, 0u);
    pthread_mutex_unlock(&hub->mu);

    if (has_old_backup) {
        if (hub->cfg.lora_registry && old_mf_backup.n_adapters > 0u) {
            for (size_t i = 0u; i < old_mf_backup.n_adapters; i++) {
                const char *aid = old_mf_backup.adapters[i].id;
                bool still_used = false;
                pthread_mutex_lock(&hub->mu);
                for (size_t j = 0u; j < hub->manifests_cap && !still_used; j++) {
                    if (!hub->manifests[j].in_use) continue;
                    for (size_t k = 0u; k < hub->manifests[j].manifest.n_adapters; k++) {
                        if (strcmp(hub->manifests[j].manifest.adapters[k].id, aid) == 0) {
                            still_used = true;
                            break;
                        }
                    }
                }
                pthread_mutex_unlock(&hub->mu);
                if (!still_used) {
                    (void)tripi_lora_registry_unregister(hub->cfg.lora_registry, aid, NULL, 0u);
                }
            }
        }
        tripi_ollama_hub_manifest_free(&old_mf_backup);
    }
    free(old_file_bytes);

    if (out_replaced) *out_replaced = replacing;
    if (out_cat_ver) *out_cat_ver = next_ver;
    if (out_uniq_blobs) *out_uniq_blobs = (uint32_t)n_new_uniq;
    if (out_adapters_reg) *out_adapters_reg = (uint32_t)cand->n_adapters;
    return TRIPI_HUB_OK;
}

/* ============================================================================
 * Local Model Management: /api/create, /api/copy, /api/delete
 * ============================================================================ */

TriPiHubError tripi_ollama_hub_create_model_json(TriPiOllamaHub *hub,
                                                 const TriPiAuthPrincipal *principal,
                                                 const char *json_body, size_t body_len,
                                                 TriPiHubCreateResult *out_res,
                                                 char *err_buf, size_t err_cap) {
    if (out_res) memset(out_res, 0, sizeof(*out_res));
    if (!hub || !json_body || body_len == 0u) {
        hub_set_err(err_buf, err_cap, "empty /api/create request body");
        return TRIPI_HUB_ERR_INVALID_ARG;
    }
    TriPiHubError aerr = hub_check_admin_principal(hub, principal, err_buf, err_cap);
    if (aerr != TRIPI_HUB_OK) return aerr;

    TriPiJson *root = tripi_strict_cfg_parse(json_body, body_len, HUB_MAX_MANIFEST_FILE_BYTES,
                                             err_buf, err_cap);
    if (!root) return TRIPI_HUB_ERR_INVALID_ARG;
    if (root->type != TRIPI_JSON_OBJECT) {
        tripi_json_free(root);
        hub_set_err(err_buf, err_cap, "/api/create body must be a JSON object");
        return TRIPI_HUB_ERR_INVALID_ARG;
    }

    static const char *const kCreateKeys[] = {
        "model", "name", "from", "files", "adapters", "template", "system",
        "license", "parameters", "modelfile", "stream", "quantize",
        "role", "device_policy", "resident_bytes", "ttl_seconds"
    };
    if (tripi_strict_cfg_check_allowed_keys(root, kCreateKeys,
            sizeof(kCreateKeys) / sizeof(kCreateKeys[0]), err_buf, err_cap) != 0) {
        tripi_json_free(root);
        return TRIPI_HUB_ERR_INVALID_ARG;
    }

    TriPiHubError rc = TRIPI_HUB_ERR_INVALID_ARG;
    TriPiHubParsedModelfile mf;
    memset(&mf, 0, sizeof(mf));
    TriPiHubManifest cand;
    memset(&cand, 0, sizeof(cand));
    cand.role = TRIPI_MODEL_ROLE_CHAT;
    cand.device_policy = TRIPI_DEV_POLICY_AUTO;
    cand.ttl_seconds = TRIPI_CATALOG_DEFAULT_TTL_S;

    /* Reject unsupported online quantization explicitly */
    const TriPiJson *jq = tripi_json_get(root, "quantize");
    if (jq && jq->type != TRIPI_JSON_NULL) {
        const char *qs = NULL;
        size_t qlen = 0u;
        if (tripi_strict_cfg_as_str(jq, 0u, 64u, &qs, &qlen, err_buf, err_cap) != 0 || qlen > 0u) {
            hub_set_err(err_buf, err_cap, "online quantization during /api/create is not supported");
            goto done;
        }
    }

    /* Resolve target model name ("model" or legacy "name") */
    const TriPiJson *jmodel = tripi_json_get(root, "model");
    const TriPiJson *jname  = tripi_json_get(root, "name");
    const char *raw_name = NULL;
    size_t raw_name_len = 0u;
    if (jmodel && jmodel->type != TRIPI_JSON_NULL) {
        if (tripi_strict_cfg_as_str(jmodel, 1u, TRIPI_HUB_MAX_MODEL_NAME_LEN,
                                    &raw_name, &raw_name_len, err_buf, err_cap) != 0) {
            goto done;
        }
    }
    if (jname && jname->type != TRIPI_JSON_NULL) {
        const char *ns = NULL;
        size_t nlen = 0u;
        if (tripi_strict_cfg_as_str(jname, 1u, TRIPI_HUB_MAX_MODEL_NAME_LEN,
                                    &ns, &nlen, err_buf, err_cap) != 0) {
            goto done;
        }
        if (raw_name && (raw_name_len != nlen || memcmp(raw_name, ns, nlen) != 0)) {
            hub_set_err(err_buf, err_cap, "conflicting 'model' and 'name' fields");
            goto done;
        }
        raw_name = ns;
        raw_name_len = nlen;
    }
    if (!raw_name) {
        hub_set_err(err_buf, err_cap, "missing required 'model' field in /api/create");
        goto done;
    }
    rc = tripi_ollama_hub_validate_model_name(raw_name, raw_name_len,
                                              cand.model, sizeof(cand.model),
                                              err_buf, err_cap);
    if (rc != TRIPI_HUB_OK) goto done;

    /* Optional Modelfile string */
    const TriPiJson *jmf = tripi_json_get(root, "modelfile");
    if (jmf && jmf->type != TRIPI_JSON_NULL) {
        const char *mfs = NULL;
        size_t mflen = 0u;
        if (tripi_strict_cfg_as_str(jmf, 0u, TRIPI_HUB_MAX_MODELFILE_BYTES,
                                    &mfs, &mflen, err_buf, err_cap) != 0) {
            rc = TRIPI_HUB_ERR_INVALID_ARG;
            goto done;
        }
        rc = tripi_ollama_hub_parse_modelfile(mfs, mflen, &mf, err_buf, err_cap);
        if (rc != TRIPI_HUB_OK) goto done;
    }

    /* Determine effective `from` (structured JSON `from` or Modelfile `FROM`) */
    const char *eff_from = NULL;
    bool eff_from_is_digest = false;
    char json_from_canon[TRIPI_HUB_MAX_MODEL_NAME_LEN + 1u];
    json_from_canon[0] = '\0';

    const TriPiJson *jfrom = tripi_json_get(root, "from");
    if (jfrom && jfrom->type != TRIPI_JSON_NULL) {
        const char *fs = NULL;
        size_t flen = 0u;
        if (tripi_strict_cfg_as_str(jfrom, 1u, TRIPI_HUB_MAX_MODEL_NAME_LEN,
                                    &fs, &flen, err_buf, err_cap) != 0) {
            rc = TRIPI_HUB_ERR_INVALID_ARG;
            goto done;
        }
        if (tripi_ollama_hub_validate_digest(fs, flen, NULL, NULL) == TRIPI_HUB_OK) {
            snprintf(json_from_canon, sizeof(json_from_canon), "%s", fs);
            eff_from = json_from_canon;
            eff_from_is_digest = true;
        } else {
            if (tripi_ollama_hub_validate_model_name(fs, flen, json_from_canon,
                                                     sizeof(json_from_canon),
                                                     err_buf, err_cap) != TRIPI_HUB_OK) {
                hub_set_err(err_buf, err_cap,
                            "'from' must be a valid local model name or strict sha256:<64-hex> digest");
                rc = TRIPI_HUB_ERR_INVALID_ARG;
                goto done;
            }
            eff_from = json_from_canon;
            eff_from_is_digest = false;
        }
        if (mf.has_from && strcmp(mf.from_ref, eff_from) != 0) {
            hub_set_err(err_buf, err_cap, "conflicting 'from' in JSON and Modelfile FROM");
            rc = TRIPI_HUB_ERR_INVALID_ARG;
            goto done;
        }
    } else if (mf.has_from) {
        eff_from = mf.from_ref;
        eff_from_is_digest = mf.from_is_digest;
    }

    /* Parse optional structured files, adapters, parameters, template, system, license, etc. */
    TriPiHubManifestFile jfiles[TRIPI_HUB_MAX_MANIFEST_FILES];
    size_t n_jfiles = 0u;
    rc = hub_parse_files_json(tripi_json_get(root, "files"), jfiles, &n_jfiles, err_buf, err_cap);
    if (rc != TRIPI_HUB_OK) goto done;

    TriPiHubManifestAdapter jadapters[TRIPI_HUB_MAX_MANIFEST_ADAPTERS];
    size_t n_jadapters = 0u;
    rc = hub_parse_adapters_json(tripi_json_get(root, "adapters"), jadapters, &n_jadapters,
                                 err_buf, err_cap);
    if (rc != TRIPI_HUB_OK) goto done;

    const TriPiJson *jrole = tripi_json_get(root, "role");
    bool has_explicit_role = false;
    TriPiModelRole explicit_role = TRIPI_MODEL_ROLE_CHAT;
    if (jrole && jrole->type != TRIPI_JSON_NULL) {
        const char *rs = NULL;
        size_t rlen = 0u;
        if (tripi_strict_cfg_as_str(jrole, 1u, 32u, &rs, &rlen, err_buf, err_cap) != 0 ||
            tripi_model_role_parse(rs, &explicit_role) != 0) {
            hub_set_err(err_buf, err_cap, "invalid 'role' value");
            rc = TRIPI_HUB_ERR_INVALID_ARG;
            goto done;
        }
        has_explicit_role = true;
    }

    const TriPiJson *jdp = tripi_json_get(root, "device_policy");
    bool has_explicit_dp = false;
    TriPiDevicePolicy explicit_dp = TRIPI_DEV_POLICY_AUTO;
    if (jdp && jdp->type != TRIPI_JSON_NULL) {
        const char *ds = NULL;
        size_t dlen = 0u;
        if (tripi_strict_cfg_as_str(jdp, 1u, 32u, &ds, &dlen, err_buf, err_cap) != 0 ||
            tripi_device_policy_parse(ds, &explicit_dp) != 0) {
            hub_set_err(err_buf, err_cap, "invalid 'device_policy' value");
            rc = TRIPI_HUB_ERR_INVALID_ARG;
            goto done;
        }
        has_explicit_dp = true;
    }

    uint64_t explicit_res_bytes = 0u;
    const TriPiJson *jrb = tripi_json_get(root, "resident_bytes");
    if (jrb && jrb->type != TRIPI_JSON_NULL) {
        if (tripi_strict_cfg_as_u64(jrb, 1u, UINT64_MAX, &explicit_res_bytes,
                                    err_buf, err_cap) != 0) {
            rc = TRIPI_HUB_ERR_INVALID_ARG;
            goto done;
        }
    }

    bool has_explicit_ttl = false;
    int64_t explicit_ttl = TRIPI_CATALOG_DEFAULT_TTL_S;
    const TriPiJson *jttl = tripi_json_get(root, "ttl_seconds");
    if (jttl && jttl->type != TRIPI_JSON_NULL) {
        if (tripi_strict_cfg_as_i64(jttl, -1LL, TRIPI_CATALOG_MAX_TTL_S, &explicit_ttl,
                                    err_buf, err_cap) != 0) {
            rc = TRIPI_HUB_ERR_INVALID_ARG;
            goto done;
        }
        has_explicit_ttl = true;
    }

    /* Acquire mutation_mu to resolve base model `from` + commit atomically. */
    pthread_mutex_lock(&hub->mutation_mu);

    if (eff_from) {
        snprintf(cand.base_from, sizeof(cand.base_from), "%s", eff_from);
        if (eff_from_is_digest) {
            snprintf(cand.model_digest, sizeof(cand.model_digest), "%.71s", eff_from);
        } else {
            pthread_mutex_lock(&hub->mu);
            HubManifestSlot *base = hub_find_manifest_locked(hub, eff_from);
            if (!base) {
                pthread_mutex_unlock(&hub->mu);
                pthread_mutex_unlock(&hub->mutation_mu);
                hub_set_err(err_buf, err_cap, "base model '%s' not found", eff_from);
                rc = TRIPI_HUB_ERR_NOT_FOUND;
                goto done;
            }
            TriPiHubManifest inherited;
            int cl = hub_manifest_clone(&inherited, &base->manifest);
            pthread_mutex_unlock(&hub->mu);
            if (cl != 0) {
                pthread_mutex_unlock(&hub->mutation_mu);
                rc = TRIPI_HUB_ERR_OOM;
                goto done;
            }
            /* Preserve target model name while inheriting base fields */
            char saved_model[TRIPI_HUB_MAX_MODEL_NAME_LEN + 1u];
            snprintf(saved_model, sizeof(saved_model), "%s", cand.model);
            tripi_ollama_hub_manifest_free(&cand);
            cand = inherited;
            snprintf(cand.model, sizeof(cand.model), "%s", saved_model);
            snprintf(cand.base_from, sizeof(cand.base_from), "%s", eff_from);
            cand.resident_bytes = 0u;
            cand.created_epoch = 0;
        }
    } else if (n_jfiles > 0u) {
        snprintf(cand.model_digest, sizeof(cand.model_digest), "%s", jfiles[0].digest);
    } else {
        pthread_mutex_unlock(&hub->mutation_mu);
        hub_set_err(err_buf, err_cap,
                    "/api/create requires 'from' (model name or sha256 blob) or non-empty 'files'");
        rc = TRIPI_HUB_ERR_INVALID_ARG;
        goto done;
    }

    /* Overlay files */
    if (n_jfiles > 0u) {
        memcpy(cand.files, jfiles, n_jfiles * sizeof(TriPiHubManifestFile));
        cand.n_files = n_jfiles;
    }

    /* Overlay adapters: Modelfile ADAPTERs, then structured JSON adapters */
    if (mf.n_adapters > 0u) {
        memcpy(cand.adapters, mf.adapters, mf.n_adapters * sizeof(TriPiHubManifestAdapter));
        cand.n_adapters = mf.n_adapters;
    }
    if (n_jadapters > 0u) {
        memcpy(cand.adapters, jadapters, n_jadapters * sizeof(TriPiHubManifestAdapter));
        cand.n_adapters = n_jadapters;
    }

    /* Overlay Modelfile parameters then JSON parameters */
    if (mf.params.has_temperature)    { cand.params.has_temperature = true; cand.params.temperature = mf.params.temperature; }
    if (mf.params.has_top_k)          { cand.params.has_top_k = true; cand.params.top_k = mf.params.top_k; }
    if (mf.params.has_top_p)          { cand.params.has_top_p = true; cand.params.top_p = mf.params.top_p; }
    if (mf.params.has_min_p)          { cand.params.has_min_p = true; cand.params.min_p = mf.params.min_p; }
    if (mf.params.has_repeat_penalty) { cand.params.has_repeat_penalty = true; cand.params.repeat_penalty = mf.params.repeat_penalty; }
    if (mf.params.has_seed)           { cand.params.has_seed = true; cand.params.seed = mf.params.seed; }
    if (mf.params.has_num_ctx)        { cand.params.has_num_ctx = true; cand.params.num_ctx = mf.params.num_ctx; }
    if (mf.params.has_num_predict)    { cand.params.has_num_predict = true; cand.params.num_predict = mf.params.num_predict; }
    if (mf.params.n_stops > 0u) {
        memcpy(cand.params.stops, mf.params.stops, mf.params.n_stops * sizeof(mf.params.stops[0]));
        cand.params.n_stops = mf.params.n_stops;
    }
    rc = hub_parse_parameters_json(tripi_json_get(root, "parameters"), &cand.params,
                                   err_buf, err_cap);
    if (rc != TRIPI_HUB_OK) {
        pthread_mutex_unlock(&hub->mutation_mu);
        goto done;
    }

    /* Overlay template, system, license (Modelfile then JSON override) */
    if (mf.tmpl) {
        char *d = hub_strdup_opt(mf.tmpl);
        if (!d) { pthread_mutex_unlock(&hub->mutation_mu); rc = TRIPI_HUB_ERR_OOM; goto done; }
        free(cand.tmpl);
        cand.tmpl = d;
    }
    if (mf.system_prompt) {
        char *d = hub_strdup_opt(mf.system_prompt);
        if (!d) { pthread_mutex_unlock(&hub->mutation_mu); rc = TRIPI_HUB_ERR_OOM; goto done; }
        free(cand.system_prompt);
        cand.system_prompt = d;
    }
    if (mf.license_text) {
        char *d = hub_strdup_opt(mf.license_text);
        if (!d) { pthread_mutex_unlock(&hub->mutation_mu); rc = TRIPI_HUB_ERR_OOM; goto done; }
        free(cand.license_text);
        cand.license_text = d;
    }

    const TriPiJson *jtmpl = tripi_json_get(root, "template");
    if (jtmpl && jtmpl->type != TRIPI_JSON_NULL) {
        const char *s = NULL;
        size_t slen = 0u;
        if (tripi_strict_cfg_as_str(jtmpl, 0u, TRIPI_HUB_MAX_TEMPLATE_BYTES,
                                    &s, &slen, err_buf, err_cap) != 0) {
            pthread_mutex_unlock(&hub->mutation_mu);
            rc = TRIPI_HUB_ERR_INVALID_ARG;
            goto done;
        }
        char *d = hub_strndup(s, slen);
        if (!d) { pthread_mutex_unlock(&hub->mutation_mu); rc = TRIPI_HUB_ERR_OOM; goto done; }
        free(cand.tmpl);
        cand.tmpl = d;
    }
    const TriPiJson *jsys = tripi_json_get(root, "system");
    if (jsys && jsys->type != TRIPI_JSON_NULL) {
        const char *s = NULL;
        size_t slen = 0u;
        if (tripi_strict_cfg_as_str(jsys, 0u, TRIPI_HUB_MAX_SYSTEM_BYTES,
                                    &s, &slen, err_buf, err_cap) != 0) {
            pthread_mutex_unlock(&hub->mutation_mu);
            rc = TRIPI_HUB_ERR_INVALID_ARG;
            goto done;
        }
        char *d = hub_strndup(s, slen);
        if (!d) { pthread_mutex_unlock(&hub->mutation_mu); rc = TRIPI_HUB_ERR_OOM; goto done; }
        free(cand.system_prompt);
        cand.system_prompt = d;
    }
    const TriPiJson *jlic = tripi_json_get(root, "license");
    if (jlic && jlic->type != TRIPI_JSON_NULL) {
        const char *s = NULL;
        size_t slen = 0u;
        if (tripi_strict_cfg_as_str(jlic, 0u, TRIPI_HUB_MAX_LICENSE_BYTES,
                                    &s, &slen, err_buf, err_cap) != 0) {
            pthread_mutex_unlock(&hub->mutation_mu);
            rc = TRIPI_HUB_ERR_INVALID_ARG;
            goto done;
        }
        char *d = hub_strndup(s, slen);
        if (!d) { pthread_mutex_unlock(&hub->mutation_mu); rc = TRIPI_HUB_ERR_OOM; goto done; }
        free(cand.license_text);
        cand.license_text = d;
    }

    if (has_explicit_role) cand.role = explicit_role;
    if (has_explicit_dp) cand.device_policy = explicit_dp;
    if (explicit_res_bytes > 0u) cand.resident_bytes = explicit_res_bytes;
    if (has_explicit_ttl) cand.ttl_seconds = explicit_ttl;

    bool replaced = false;
    uint64_t cat_ver = 0u;
    uint32_t uniq_blobs = 0u, ad_reg = 0u;
    rc = hub_commit_manifest_upsert_locked_mut(hub, principal, &cand,
                                               &replaced, &cat_ver, &uniq_blobs, &ad_reg,
                                               err_buf, err_cap);
    if (rc == TRIPI_HUB_OK) {
        pthread_mutex_lock(&hub->mu);
        hub->total_creates++;
        pthread_mutex_unlock(&hub->mu);
        if (out_res) {
            snprintf(out_res->model, sizeof(out_res->model), "%s", cand.model);
            snprintf(out_res->model_digest, sizeof(out_res->model_digest), "%s", cand.model_digest);
            snprintf(out_res->manifest_digest, sizeof(out_res->manifest_digest), "%s", cand.manifest_digest);
            out_res->catalog_version = cat_ver;
            out_res->blobs_referenced = uniq_blobs;
            out_res->adapters_registered = ad_reg;
            out_res->replaced_existing = replaced;
        }
    }
    pthread_mutex_unlock(&hub->mutation_mu);

done:
    tripi_ollama_hub_manifest_free(&cand);
    tripi_ollama_hub_parsed_modelfile_free(&mf);
    tripi_json_free(root);
    return rc;
}

TriPiHubError tripi_ollama_hub_copy_model(TriPiOllamaHub *hub,
                                          const TriPiAuthPrincipal *principal,
                                          const char *source,
                                          const char *destination,
                                          TriPiHubCopyResult *out_res,
                                          char *err_buf, size_t err_cap) {
    if (out_res) memset(out_res, 0, sizeof(*out_res));
    if (!hub || !source || !destination) {
        hub_set_err(err_buf, err_cap, "invalid /api/copy arguments");
        return TRIPI_HUB_ERR_INVALID_ARG;
    }
    TriPiHubError aerr = hub_check_admin_principal(hub, principal, err_buf, err_cap);
    if (aerr != TRIPI_HUB_OK) return aerr;

    char src_canon[TRIPI_HUB_MAX_MODEL_NAME_LEN + 1u];
    char dst_canon[TRIPI_HUB_MAX_MODEL_NAME_LEN + 1u];
    if (tripi_ollama_hub_validate_model_name(source, strlen(source), src_canon, sizeof(src_canon),
                                             err_buf, err_cap) != TRIPI_HUB_OK ||
        tripi_ollama_hub_validate_model_name(destination, strlen(destination),
                                             dst_canon, sizeof(dst_canon),
                                             err_buf, err_cap) != TRIPI_HUB_OK) {
        return TRIPI_HUB_ERR_INVALID_ARG;
    }
    if (strcmp(src_canon, dst_canon) == 0) {
        hub_set_err(err_buf, err_cap, "source and destination model names must differ");
        return TRIPI_HUB_ERR_INVALID_ARG;
    }

    pthread_mutex_lock(&hub->mutation_mu);

    pthread_mutex_lock(&hub->mu);
    HubManifestSlot *src_slot = hub_find_manifest_locked(hub, src_canon);
    if (!src_slot) {
        pthread_mutex_unlock(&hub->mu);
        pthread_mutex_unlock(&hub->mutation_mu);
        hub_set_err(err_buf, err_cap, "source model '%s' not found", src_canon);
        return TRIPI_HUB_ERR_NOT_FOUND;
    }
    TriPiHubManifest cloned;
    int cl = hub_manifest_clone(&cloned, &src_slot->manifest);
    pthread_mutex_unlock(&hub->mu);
    if (cl != 0) {
        pthread_mutex_unlock(&hub->mutation_mu);
        return TRIPI_HUB_ERR_OOM;
    }

    snprintf(cloned.model, sizeof(cloned.model), "%s", dst_canon);
    snprintf(cloned.base_from, sizeof(cloned.base_from), "%s", src_canon);
    cloned.created_epoch = (int64_t)time(NULL);

    uint64_t cat_ver = 0u;
    uint32_t uniq_blobs = 0u;
    TriPiHubError rc = hub_commit_manifest_upsert_locked_mut(
        hub, principal, &cloned, NULL, &cat_ver, &uniq_blobs, NULL, err_buf, err_cap);
    if (rc == TRIPI_HUB_OK) {
        pthread_mutex_lock(&hub->mu);
        hub->total_copies++;
        pthread_mutex_unlock(&hub->mu);
        if (out_res) {
            snprintf(out_res->source, sizeof(out_res->source), "%s", src_canon);
            snprintf(out_res->destination, sizeof(out_res->destination), "%s", dst_canon);
            snprintf(out_res->manifest_digest, sizeof(out_res->manifest_digest), "%s",
                     cloned.manifest_digest);
            out_res->catalog_version = cat_ver;
            out_res->shared_blobs_incremented = uniq_blobs;
        }
    }
    pthread_mutex_unlock(&hub->mutation_mu);
    tripi_ollama_hub_manifest_free(&cloned);
    return rc;
}

TriPiHubError tripi_ollama_hub_delete_model(TriPiOllamaHub *hub,
                                            const TriPiAuthPrincipal *principal,
                                            const char *model,
                                            TriPiHubDeleteResult *out_res,
                                            char *err_buf, size_t err_cap) {
    if (out_res) memset(out_res, 0, sizeof(*out_res));
    if (!hub || !model) {
        hub_set_err(err_buf, err_cap, "invalid /api/delete arguments");
        return TRIPI_HUB_ERR_INVALID_ARG;
    }
    TriPiHubError aerr = hub_check_admin_principal(hub, principal, err_buf, err_cap);
    if (aerr != TRIPI_HUB_OK) return aerr;

    char canon[TRIPI_HUB_MAX_MODEL_NAME_LEN + 1u];
    if (tripi_ollama_hub_validate_model_name(model, strlen(model), canon, sizeof(canon),
                                             err_buf, err_cap) != TRIPI_HUB_OK) {
        return TRIPI_HUB_ERR_INVALID_ARG;
    }

    pthread_mutex_lock(&hub->mutation_mu);

    /* 1. Verify manifest exists before lease/catalog work. */
    pthread_mutex_lock(&hub->mu);
    HubManifestSlot *ms = hub_find_manifest_locked(hub, canon);
    if (!ms) {
        pthread_mutex_unlock(&hub->mu);
        pthread_mutex_unlock(&hub->mutation_mu);
        hub_set_err(err_buf, err_cap, "model '%s' not found", canon);
        return TRIPI_HUB_ERR_NOT_FOUND;
    }
    pthread_mutex_unlock(&hub->mu);

    /* 2. Protect live TriPiModelManager leases (409 Conflict if leased; unload if idle READY). */
    TriPiHubError lerr = hub_check_not_leased_and_unload(hub, canon, true, err_buf, err_cap);
    if (lerr != TRIPI_HUB_OK) {
        pthread_mutex_unlock(&hub->mutation_mu);
        return lerr;
    }

    /* 3. Tentatively remove manifest from table & synthesize next catalog BEFORE unlinking blobs! */
    TriPiHubManifest backup;
    memset(&backup, 0, sizeof(backup));
    TriPiModelCatalog cand_cat;
    tripi_model_catalog_init(&cand_cat);

    pthread_mutex_lock(&hub->mu);
    ms = hub_find_manifest_locked(hub, canon);
    if (!ms) {
        pthread_mutex_unlock(&hub->mu);
        pthread_mutex_unlock(&hub->mutation_mu);
        hub_set_err(err_buf, err_cap, "model '%s' not found", canon);
        return TRIPI_HUB_ERR_NOT_FOUND;
    }
    backup = ms->manifest;
    ms->in_use = false;
    memset(&ms->manifest, 0, sizeof(ms->manifest));
    if (hub->manifests_used > 0u) hub->manifests_used--;
    uint64_t next_ver = hub->catalog_version + 1u;

    TriPiHubError berr = hub_build_catalog_from_locked(hub, &cand_cat, err_buf, err_cap);
    pthread_mutex_unlock(&hub->mu);

    bool apply_failed = (berr != TRIPI_HUB_OK);
    if (!apply_failed && hub->cfg.catalog_ops.apply_catalog) {
        char cerr[256] = {0};
        if (hub->cfg.catalog_ops.apply_catalog(next_ver, &cand_cat, cerr, sizeof(cerr),
                                               hub->cfg.catalog_ops.user) != 0) {
            apply_failed = true;
            hub_set_err(err_buf, err_cap, "catalog update failed on delete (rolled back): %s",
                        cerr[0] ? cerr : "apply_catalog returned error");
            berr = TRIPI_HUB_ERR_CATALOG_UPDATE;
        }
    }
    tripi_model_catalog_free(&cand_cat);

    if (apply_failed) {
        /* ATOMIC ROLLBACK: restore manifest slot cleanly; disk manifest & blobs untouched! */
        pthread_mutex_lock(&hub->mu);
        HubManifestSlot *rslot = hub_find_free_manifest_locked(hub);
        if (rslot) {
            rslot->in_use = true;
            rslot->manifest = backup;
            hub->manifests_used++;
        } else {
            tripi_ollama_hub_manifest_free(&backup);
        }
        hub->total_rollbacks++;
        pthread_mutex_unlock(&hub->mu);
        pthread_mutex_unlock(&hub->mutation_mu);
        return berr;
    }

    /* 4. Unlink manifest file on disk. */
    char mpath[TRIPI_HUB_MAX_PATH_LEN];
    hub_manifest_file_path(hub, canon, mpath, sizeof(mpath));
    (void)unlink(mpath);
    if (hub->cfg.sync_on_commit) {
        (void)hub_fsync_dir(hub->manifests_dir);
    }

    /* 5. Unregister any S7 adapters no longer referenced by any remaining manifest. */
    if (hub->cfg.lora_registry && backup.n_adapters > 0u) {
        for (size_t i = 0u; i < backup.n_adapters; i++) {
            const char *aid = backup.adapters[i].id;
            bool still_used = false;
            pthread_mutex_lock(&hub->mu);
            for (size_t j = 0u; j < hub->manifests_cap && !still_used; j++) {
                if (!hub->manifests[j].in_use) continue;
                for (size_t k = 0u; k < hub->manifests[j].manifest.n_adapters; k++) {
                    if (strcmp(hub->manifests[j].manifest.adapters[k].id, aid) == 0) {
                        still_used = true;
                        break;
                    }
                }
            }
            pthread_mutex_unlock(&hub->mu);
            if (!still_used) {
                (void)tripi_lora_registry_unregister(hub->cfg.lora_registry, aid, NULL, 0u);
            }
        }
    }

    /* 6. Decrement shared blob refcounts; unlink ONLY blobs whose refcount reaches 0! */
    char uniq[HUB_MAX_UNIQUE_BLOBS_PER_MANIFEST][TRIPI_HUB_DIGEST_BUF];
    size_t n_uniq = hub_manifest_unique_digests(&backup, uniq, HUB_MAX_UNIQUE_BLOBS_PER_MANIFEST);
    uint32_t reclaimed = 0u, preserved = 0u;
    uint64_t bytes_reclaimed = 0u;

    pthread_mutex_lock(&hub->mu);
    hub->catalog_version = next_ver;
    hub->total_deletes++;
    hub_decrement_and_gc_blobs_locked(hub, principal, uniq, n_uniq,
                                      /*unlink_zero_ref=*/true,
                                      &reclaimed, &preserved, &bytes_reclaimed);
    (void)hub_persist_blob_index_locked(hub, NULL, 0u);
    pthread_mutex_unlock(&hub->mu);

    tripi_ollama_hub_manifest_free(&backup);
    pthread_mutex_unlock(&hub->mutation_mu);

    if (out_res) {
        snprintf(out_res->model, sizeof(out_res->model), "%s", canon);
        out_res->catalog_version = next_ver;
        out_res->blobs_reclaimed = reclaimed;
        out_res->blobs_preserved = preserved;
        out_res->bytes_reclaimed = bytes_reclaimed;
    }
    return TRIPI_HUB_OK;
}

/* ============================================================================
 * Built-In Real HTTP/1.1 + Hardened tripi_tls.c Network Client (Phase 4.4 S8)
 *
 * Enforces:
 *   - Pre-connect DNS resolution + strict global-unicast IPv4/IPv6 pinning
 *     (fail-closed if ANY resolved IP is loopback/RFC1918/link-local/metadata/
 *     CGNAT/multicast/ULA/IPv4-mapped IPv6/non-2000::/3).
 *   - Preserves original URL hostname for TLS SNI + SSL_set1_host() verification
 *     even though the TCP socket connects strictly to the pre-resolved pinned IP.
 *   - Refuses plaintext HTTP bearer-token transmission & https->http downgrades.
 *   - O(1)-RSS streaming upload and download (64 KiB fixed chunk buffer; supports
 *     Content-Length, Range/206 Content-Range, and RFC 9112 Transfer-Encoding: chunked).
 * ============================================================================ */

typedef struct {
    TriPiTransport tp;
} HubTriPiTlsWrap;

static int hub_tripi_tls_connect_verified(int fd, const char *sni_host, const char *ca_path,
                                          bool verify_peer, uint32_t timeout_ms,
                                          void **out_tls_conn,
                                          char *err_buf, size_t err_cap, void *ctx) {
    (void)ctx;
    if (out_tls_conn) *out_tls_conn = NULL;
    if (!hub_tripi_tls_linked() || fd < 0 || !sni_host || sni_host[0] == '\0' || !out_tls_conn) {
        hub_set_err(err_buf, err_cap, "tripi_tls client unavailable or missing original hostname");
        return -1;
    }

    TriPiTlsClientConfig tcfg;
    tripi_tls_client_config_default(&tcfg);
    /* Always pass original URL authority hostname for SNI + SSL_set1_host()! */
    tcfg.server_name          = sni_host;
    tcfg.ca_path              = (ca_path && ca_path[0] != '\0') ? ca_path : NULL;
    tcfg.verify_peer          = verify_peer;
    tcfg.min_version          = TRIPI_TLS_VER_1_2;
    tcfg.alpn_http11          = true;
    tcfg.handshake_timeout_ms = timeout_ms ? timeout_ms : TRIPI_TLS_DEFAULT_HANDSHAKE_TIMEOUT_MS;

    TriPiTlsConn *conn = NULL;
    TriPiTlsError terr = tripi_tls_client_connect(&tcfg, fd, /*owns_fd=*/false,
                                                  NULL, -1, &conn, err_buf, err_cap);
    if (terr != TRIPI_TLS_OK || !conn) {
        if (err_buf && err_cap > 0u && err_buf[0] == '\0') {
            hub_set_err(err_buf, err_cap, "TLS client handshake failed: %s",
                        tripi_tls_error_str ? tripi_tls_error_str(terr) : "tls_error");
        }
        return -1;
    }

    HubTriPiTlsWrap *w = (HubTriPiTlsWrap *)calloc(1u, sizeof(*w));
    if (!w) {
        tripi_tls_conn_destroy(conn);
        hub_set_err(err_buf, err_cap, "OOM allocating TLS transport wrapper");
        return -1;
    }
    if (tripi_transport_init_tls(&w->tp, conn, /*owns_conn=*/true) != 0) {
        tripi_tls_conn_destroy(conn);
        free(w);
        hub_set_err(err_buf, err_cap, "failed initializing TLS transport");
        return -1;
    }
    *out_tls_conn = w;
    return 0;
}

static ssize_t hub_tripi_tls_read(void *tls_conn, void *buf, size_t len, uint32_t timeout_ms) {
    HubTriPiTlsWrap *w = (HubTriPiTlsWrap *)tls_conn;
    if (!w) { errno = EINVAL; return -1; }
    TriPiTransportIoStatus st = TRIPI_TP_IO_OK;
    int tms = (timeout_ms > (uint32_t)INT_MAX) ? INT_MAX : (int)timeout_ms;
    ssize_t n = tripi_transport_read(&w->tp, buf, len, tms, &st);
    if (n > 0) return n;
    if (n == 0 || st == TRIPI_TP_IO_EOF) return 0;
    if (st == TRIPI_TP_IO_TIMEOUT || st == TRIPI_TP_IO_WOULD_BLOCK || st == TRIPI_TP_IO_WANT_WRITE) {
        errno = EAGAIN;
        return -1;
    }
    errno = EIO;
    return -1;
}

static int hub_tripi_tls_write_all(void *tls_conn, const void *buf, size_t len, uint32_t timeout_ms) {
    HubTriPiTlsWrap *w = (HubTriPiTlsWrap *)tls_conn;
    if (!w) { errno = EINVAL; return -1; }
    TriPiTransportIoStatus st = TRIPI_TP_IO_OK;
    int tms = (timeout_ms > (uint32_t)INT_MAX) ? INT_MAX : (int)timeout_ms;
    if (tripi_transport_write_all(&w->tp, buf, len, tms, &st) == 0) return 0;
    errno = (st == TRIPI_TP_IO_TIMEOUT) ? ETIMEDOUT : EIO;
    return -1;
}

static void hub_tripi_tls_close(void *tls_conn) {
    HubTriPiTlsWrap *w = (HubTriPiTlsWrap *)tls_conn;
    if (!w) return;
    (void)tripi_transport_shutdown(&w->tp, 100);
    tripi_transport_destroy(&w->tp);
    free(w);
}

int tripi_ollama_hub_default_tls_ops(TriPiHubTlsOps *out_ops) {
    if (!out_ops) return -1;
    memset(out_ops, 0, sizeof(*out_ops));
    if (!hub_tripi_tls_linked()) return -1;
    out_ops->connect_verified = hub_tripi_tls_connect_verified;
    out_ops->read             = hub_tripi_tls_read;
    out_ops->write_all        = hub_tripi_tls_write_all;
    out_ops->close            = hub_tripi_tls_close;
    out_ops->ctx              = NULL;
    return 0;
}

static bool hub_hdr_val_safe(const char *s) {
    if (!s) return true;
    for (const char *p = s; *p; p++) {
        unsigned char c = (unsigned char)*p;
        if (c < 0x20u || c >= 0x7Fu) return false;
    }
    return true;
}

static bool hub_parse_u64_strict(const char *s, size_t len, uint64_t *out) {
    if (!s || len == 0u) return false;
    uint64_t v = 0u;
    for (size_t i = 0u; i < len; i++) {
        if (s[i] < '0' || s[i] > '9') return false;
        uint64_t d = (uint64_t)(s[i] - '0');
        if (v > (UINT64_MAX - d) / 10u) return false;
        v = v * 10u + d;
    }
    *out = v;
    return true;
}

static bool hub_parse_chunk_hex(const char *line, uint64_t *out_sz) {
    if (!line || line[0] == '\0') return false;
    size_t pos = 0u, digits = 0u;
    uint64_t val = 0u;
    while (line[pos] != '\0') {
        unsigned char c = (unsigned char)line[pos];
        int hv = -1;
        if (c >= '0' && c <= '9') hv = c - '0';
        else if (c >= 'a' && c <= 'f') hv = 10 + (c - 'a');
        else if (c >= 'A' && c <= 'F') hv = 10 + (c - 'A');
        else break;
        digits++;
        if (digits > 16u || val > (UINT64_MAX >> 4)) return false;
        val = (val << 4) | (uint64_t)hv;
        pos++;
    }
    if (digits == 0u) return false;
    while (line[pos] == ' ' || line[pos] == '\t') pos++;
    if (line[pos] != '\0' && line[pos] != ';') return false;
    *out_sz = val;
    return true;
}

/* Parse "bytes <start>-<end>/<total>" (or "bytes <start>-<end>/star") */
static bool hub_parse_content_range(const char *v, size_t vlen,
                                    uint64_t *out_start, uint64_t *out_total) {
    if (!v || vlen < 8u || strncasecmp(v, "bytes ", 6u) != 0) return false;
    const char *p = v + 6u;
    const char *end = v + vlen;
    while (p < end && (*p == ' ' || *p == '\t')) p++;
    const char *dash = (const char *)memchr(p, '-', (size_t)(end - p));
    if (!dash || dash == p) return false;
    uint64_t rstart = 0u;
    if (!hub_parse_u64_strict(p, (size_t)(dash - p), &rstart)) return false;
    const char *slash = (const char *)memchr(dash + 1, '/', (size_t)(end - (dash + 1)));
    if (!slash || slash == dash + 1) return false;
    uint64_t rend = 0u;
    if (!hub_parse_u64_strict(dash + 1, (size_t)(slash - (dash + 1)), &rend) || rend < rstart) {
        return false;
    }
    const char *tp = slash + 1;
    size_t tlen = (size_t)(end - tp);
    uint64_t rtot = 0u;
    if (tlen == 1u && tp[0] == '*') {
        rtot = 0u;
    } else if (!hub_parse_u64_strict(tp, tlen, &rtot) || rtot <= rend) {
        return false;
    }
    *out_start = rstart;
    *out_total = rtot;
    return true;
}

static int hub_posix_resolve_host(const char *host, uint16_t port,
                                  char out_ips[][64], int out_families[],
                                  size_t max_ips, size_t *out_count) {
    *out_count = 0u;
    struct addrinfo hints;
    memset(&hints, 0, sizeof(hints));
    hints.ai_family   = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags    = AI_ADDRCONFIG;

    char port_s[16];
    (void)snprintf(port_s, sizeof(port_s), "%u", (unsigned)port);
    struct addrinfo *res = NULL;
    if (getaddrinfo(host, port_s, &hints, &res) != 0 || !res) {
        return -1;
    }
    size_t cnt = 0u;
    for (struct addrinfo *ai = res; ai != NULL && cnt < max_ips; ai = ai->ai_next) {
        if (ai->ai_family == AF_INET) {
            const struct sockaddr_in *s4 = (const struct sockaddr_in *)ai->ai_addr;
            if (inet_ntop(AF_INET, &s4->sin_addr, out_ips[cnt], 64u) != NULL) {
                out_families[cnt] = AF_INET;
                cnt++;
            }
        } else if (ai->ai_family == AF_INET6) {
            const struct sockaddr_in6 *s6 = (const struct sockaddr_in6 *)ai->ai_addr;
            if (inet_ntop(AF_INET6, &s6->sin6_addr, out_ips[cnt], 64u) != NULL) {
                out_families[cnt] = AF_INET6;
                cnt++;
            }
        }
    }
    freeaddrinfo(res);
    *out_count = cnt;
    return cnt > 0u ? 0 : -1;
}

#define HUB_MAX_INFLIGHT_DNS_THREADS 16u
static _Atomic uint32_t g_hub_dns_inflight = 0u;

typedef int (*HubResolveFn)(const char *host, uint16_t port,
                            char out_ips[][64], int out_families[],
                            size_t max_ips, size_t *out_count, void *ctx);

typedef struct {
    pthread_mutex_t mu;
    pthread_cond_t  cv;
    int             refcount; /* 2 initially: caller + detached helper thread */
    bool            done;
    int             rc;
    char            host[TRIPI_HUB_MAX_HOST_LEN + 1u];
    uint16_t        port;
    size_t          max_ips;
    HubResolveFn    resolve_fn; /* NULL -> hub_posix_resolve_host */
    void           *resolve_ctx;
    char            ips[HUB_NET_MAX_RESOLVED_IPS][64];
    int             families[HUB_NET_MAX_RESOLVED_IPS];
    size_t          count;
} HubDnsTask;

static void hub_dns_task_destroy_unlocked(HubDnsTask *task) {
    pthread_cond_destroy(&task->cv);
    pthread_mutex_destroy(&task->mu);
    free(task);
}

static void *hub_dns_worker_thread(void *arg) {
    HubDnsTask *task = (HubDnsTask *)arg;
    char local_ips[HUB_NET_MAX_RESOLVED_IPS][64];
    int  local_fams[HUB_NET_MAX_RESOLVED_IPS];
    memset(local_ips, 0, sizeof(local_ips));
    memset(local_fams, 0, sizeof(local_fams));
    size_t local_cnt = 0u;

    int rc = task->resolve_fn
           ? task->resolve_fn(task->host, task->port, local_ips, local_fams,
                              task->max_ips, &local_cnt, task->resolve_ctx)
           : hub_posix_resolve_host(task->host, task->port, local_ips, local_fams,
                                    task->max_ips, &local_cnt);
    if (local_cnt > task->max_ips || local_cnt > HUB_NET_MAX_RESOLVED_IPS) {
        rc = -1;
        local_cnt = 0u;
    }

    pthread_mutex_lock(&task->mu);
    if (rc == 0 && local_cnt > 0u) {
        memcpy(task->ips, local_ips, local_cnt * sizeof(local_ips[0]));
        memcpy(task->families, local_fams, local_cnt * sizeof(local_fams[0]));
        task->count = local_cnt;
        task->rc = 0;
    } else {
        task->count = 0u;
        task->rc = -1;
    }
    task->done = true;
    pthread_cond_signal(&task->cv);
    int rem = --task->refcount;
    pthread_mutex_unlock(&task->mu);

    if (rem == 0) {
        hub_dns_task_destroy_unlocked(task);
    }
    atomic_fetch_sub_explicit(&g_hub_dns_inflight, 1u, memory_order_release);
    return NULL;
}

static int hub_resolve_host_bounded(const char *host, uint16_t port,
                                    double deadline_mono,
                                    HubResolveFn resolve_fn_opt,
                                    void *resolve_ctx_opt,
                                    char out_ips[][64], int out_families[],
                                    size_t max_ips, size_t *out_count,
                                    char *err_buf, size_t err_cap) {
    if (out_count) *out_count = 0u;
    if (!host || host[0] == '\0' || !out_ips || !out_families || !out_count || max_ips == 0u) {
        hub_set_err(err_buf, err_cap, "invalid DNS resolution arguments");
        return -1;
    }
    size_t hlen = strlen(host);
    if (hlen > TRIPI_HUB_MAX_HOST_LEN) {
        hub_set_err(err_buf, err_cap, "hostname exceeds max length");
        return -1;
    }
    if (tripi_mono_sec() >= deadline_mono) {
        hub_set_err(err_buf, err_cap, "DNS resolution timed out before start for '%s'", host);
        return -1;
    }

    HubDnsTask *task = (HubDnsTask *)calloc(1u, sizeof(*task));
    if (!task) {
        hub_set_err(err_buf, err_cap, "out of memory starting DNS worker");
        return -1;
    }
    if (pthread_mutex_init(&task->mu, NULL) != 0) {
        free(task);
        hub_set_err(err_buf, err_cap, "failed initializing DNS mutex");
        return -1;
    }
    pthread_condattr_t cattr;
    if (pthread_condattr_init(&cattr) != 0) {
        pthread_mutex_destroy(&task->mu);
        free(task);
        hub_set_err(err_buf, err_cap, "failed initializing DNS condattr");
        return -1;
    }
    (void)pthread_condattr_setclock(&cattr, CLOCK_MONOTONIC);
    int cv_rc = pthread_cond_init(&task->cv, &cattr);
    pthread_condattr_destroy(&cattr);
    if (cv_rc != 0) {
        pthread_mutex_destroy(&task->mu);
        free(task);
        hub_set_err(err_buf, err_cap, "failed initializing DNS condvar");
        return -1;
    }

    memcpy(task->host, host, hlen + 1u);
    task->port        = port;
    task->max_ips     = (max_ips < HUB_NET_MAX_RESOLVED_IPS) ? max_ips : HUB_NET_MAX_RESOLVED_IPS;
    task->resolve_fn  = resolve_fn_opt;
    task->resolve_ctx = resolve_ctx_opt;
    task->refcount    = 2;

    /* Reserve a bounded DNS worker slot before spawning a detached thread. */
    uint32_t cur_inflight = atomic_load_explicit(&g_hub_dns_inflight, memory_order_relaxed);
    for (;;) {
        if (cur_inflight >= HUB_MAX_INFLIGHT_DNS_THREADS) {
            hub_dns_task_destroy_unlocked(task);
            hub_set_err(err_buf, err_cap,
                        "DNS resolver concurrency limit reached (%u in-flight)",
                        (unsigned)HUB_MAX_INFLIGHT_DNS_THREADS);
            return -1;
        }
        if (atomic_compare_exchange_weak_explicit(
                &g_hub_dns_inflight, &cur_inflight, cur_inflight + 1u,
                memory_order_acq_rel, memory_order_relaxed)) {
            break;
        }
    }

    pthread_attr_t tattr;
    if (pthread_attr_init(&tattr) != 0) {
        atomic_fetch_sub_explicit(&g_hub_dns_inflight, 1u, memory_order_release);
        hub_dns_task_destroy_unlocked(task);
        hub_set_err(err_buf, err_cap, "failed initializing DNS thread attr");
        return -1;
    }
    (void)pthread_attr_setdetachstate(&tattr, PTHREAD_CREATE_DETACHED);
    pthread_t th;
    int prc = pthread_create(&th, &tattr, hub_dns_worker_thread, task);
    pthread_attr_destroy(&tattr);
    if (prc != 0) {
        atomic_fetch_sub_explicit(&g_hub_dns_inflight, 1u, memory_order_release);
        hub_dns_task_destroy_unlocked(task);
        hub_set_err(err_buf, err_cap, "failed spawning DNS worker thread");
        return -1;
    }

    int ret = -1;
    pthread_mutex_lock(&task->mu);
    for (;;) {
        if (task->done) {
            if (task->rc == 0 && task->count > 0u) {
                memcpy(out_ips, task->ips, task->count * sizeof(out_ips[0]));
                memcpy(out_families, task->families, task->count * sizeof(out_families[0]));
                *out_count = task->count;
                ret = 0;
            } else {
                hub_set_err(err_buf, err_cap, "pre-connect DNS resolution failed for '%s'", host);
                ret = -1;
            }
            break;
        }
        double rem_s = deadline_mono - tripi_mono_sec();
        if (rem_s <= 0.0) {
            hub_set_err(err_buf, err_cap, "DNS resolution timed out for '%s'", host);
            ret = -1;
            break;
        }
        uint32_t slice_ms = (uint32_t)(rem_s * 1000.0);
        if (slice_ms > 25u) slice_ms = 25u;
        if (slice_ms < 1u) slice_ms = 1u;

        struct timespec ts;
        if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
            hub_set_err(err_buf, err_cap, "clock_gettime(CLOCK_MONOTONIC) failed during DNS wait");
            ret = -1;
            break;
        }
        ts.tv_sec  += (time_t)(slice_ms / 1000u);
        ts.tv_nsec += (long)(slice_ms % 1000u) * 1000000L;
        if (ts.tv_nsec >= 1000000000L) {
            ts.tv_sec  += 1;
            ts.tv_nsec -= 1000000000L;
        }
        (void)pthread_cond_timedwait(&task->cv, &task->mu, &ts);
    }
    int rem = --task->refcount;
    pthread_mutex_unlock(&task->mu);

    if (rem == 0) {
        hub_dns_task_destroy_unlocked(task);
    }
    return ret;
}

static int hub_connect_pinned_socket(int family, const char *pinned_ip, uint16_t port,
                                     double deadline_mono, char *err_buf, size_t err_cap) {
    struct sockaddr_storage ss;
    memset(&ss, 0, sizeof(ss));
    socklen_t slen = 0;

    if (family == AF_INET) {
        struct sockaddr_in *s4 = (struct sockaddr_in *)&ss;
        s4->sin_family = AF_INET;
        s4->sin_port   = htons(port);
        if (inet_pton(AF_INET, pinned_ip, &s4->sin_addr) != 1) {
            hub_set_err(err_buf, err_cap, "invalid pinned IPv4 address '%s'", pinned_ip);
            return -1;
        }
        slen = (socklen_t)sizeof(*s4);
    } else if (family == AF_INET6) {
        struct sockaddr_in6 *s6 = (struct sockaddr_in6 *)&ss;
        s6->sin6_family = AF_INET6;
        s6->sin6_port   = htons(port);
        if (inet_pton(AF_INET6, pinned_ip, &s6->sin6_addr) != 1) {
            hub_set_err(err_buf, err_cap, "invalid pinned IPv6 address '%s'", pinned_ip);
            return -1;
        }
        slen = (socklen_t)sizeof(*s6);
    } else {
        hub_set_err(err_buf, err_cap, "unsupported address family %d", family);
        return -1;
    }

    int fd = socket(family, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
    if (fd < 0) {
        hub_set_err(err_buf, err_cap, "socket() failed: %s", strerror(errno));
        return -1;
    }

    int rc = connect(fd, (const struct sockaddr *)&ss, slen);
    if (rc == 0) return fd;
    if (errno != EINPROGRESS) {
        int saved = errno;
        (void)close(fd);
        hub_set_err(err_buf, err_cap, "connect(%s:%u) failed: %s",
                    pinned_ip, (unsigned)port, strerror(saved));
        return -1;
    }

    for (;;) {
        double rem_s = deadline_mono - tripi_mono_sec();
        if (rem_s <= 0.0) {
            (void)close(fd);
            hub_set_err(err_buf, err_cap, "TCP connect timed out");
            return -1;
        }
        int wait_ms = (int)(rem_s * 1000.0);
        if (wait_ms > 200) wait_ms = 200;
        if (wait_ms < 1) wait_ms = 1;

        struct pollfd pfd = { .fd = fd, .events = POLLOUT, .revents = 0 };
        int pr = poll(&pfd, 1, wait_ms);
        if (pr < 0) {
            if (errno == EINTR) continue;
            int saved = errno;
            (void)close(fd);
            hub_set_err(err_buf, err_cap, "poll() during connect failed: %s", strerror(saved));
            return -1;
        }
        if (pr == 0) continue;
        int so_err = 0;
        socklen_t elen = (socklen_t)sizeof(so_err);
        if (getsockopt(fd, SOL_SOCKET, SO_ERROR, &so_err, &elen) != 0 || so_err != 0) {
            (void)close(fd);
            hub_set_err(err_buf, err_cap, "TCP connect failed: %s",
                        strerror(so_err ? so_err : errno));
            return -1;
        }
        return fd;
    }
}

typedef struct {
    int                   fd;
    void                 *tls_conn;
    const TriPiHubTlsOps *tls_ops;
    double                deadline_mono;
} HubWireConn;

static int hub_wire_write_all(HubWireConn *c, const void *buf, size_t len,
                              char *err_buf, size_t err_cap) {
    if (len == 0u) return 0;
    const uint8_t *p = (const uint8_t *)buf;
    size_t off = 0u;
    while (off < len) {
        double rem_s = c->deadline_mono - tripi_mono_sec();
        if (rem_s <= 0.0) {
            hub_set_err(err_buf, err_cap, "remote HTTP write timed out");
            return -1;
        }
        uint32_t wait_ms = (uint32_t)(rem_s * 1000.0);
        if (wait_ms < 1u) wait_ms = 1u;

        if (c->tls_conn && c->tls_ops && c->tls_ops->write_all) {
            if (c->tls_ops->write_all(c->tls_conn, p + off, len - off, wait_ms) != 0) {
                hub_set_err(err_buf, err_cap, "TLS write failed");
                return -1;
            }
            return 0;
        }

        if (wait_ms > 200u) wait_ms = 200u;
        struct pollfd pfd = { .fd = c->fd, .events = POLLOUT, .revents = 0 };
        int pr = poll(&pfd, 1, (int)wait_ms);
        if (pr == 0) continue;
        if (pr < 0) {
            if (errno == EINTR) continue;
            hub_set_err(err_buf, err_cap, "poll write error: %s", strerror(errno));
            return -1;
        }
        ssize_t w = send(c->fd, p + off, len - off, MSG_NOSIGNAL);
        if (w < 0) {
            if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
            hub_set_err(err_buf, err_cap, "socket write failed: %s", strerror(errno));
            return -1;
        }
        if (w == 0) {
            hub_set_err(err_buf, err_cap, "peer closed connection during write");
            return -1;
        }
        off += (size_t)w;
    }
    return 0;
}

static ssize_t hub_wire_read_some(HubWireConn *c, void *buf, size_t cap,
                                  char *err_buf, size_t err_cap) {
    for (;;) {
        double rem_s = c->deadline_mono - tripi_mono_sec();
        if (rem_s <= 0.0) {
            hub_set_err(err_buf, err_cap, "remote HTTP read timed out");
            return -1;
        }
        uint32_t wait_ms = (uint32_t)(rem_s * 1000.0);
        if (wait_ms > 200u) wait_ms = 200u;
        if (wait_ms < 1u) wait_ms = 1u;

        if (c->tls_conn && c->tls_ops && c->tls_ops->read) {
            errno = 0;
            ssize_t r = c->tls_ops->read(c->tls_conn, buf, cap, wait_ms);
            if (r < 0 && (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR)) {
                continue;
            }
            if (r < 0) {
                hub_set_err(err_buf, err_cap, "TLS read failed");
            }
            return r;
        }

        struct pollfd pfd = { .fd = c->fd, .events = POLLIN, .revents = 0 };
        int pr = poll(&pfd, 1, (int)wait_ms);
        if (pr == 0) continue;
        if (pr < 0) {
            if (errno == EINTR) continue;
            hub_set_err(err_buf, err_cap, "poll read error: %s", strerror(errno));
            return -1;
        }
        ssize_t r = recv(c->fd, buf, cap, 0);
        if (r < 0) {
            if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
            hub_set_err(err_buf, err_cap, "socket read failed: %s", strerror(errno));
            return -1;
        }
        return r;
    }
}

static int hub_parse_http_response_headers(const uint8_t *hdr_bytes, size_t hdr_len,
                                           TriPiHubTransportResp *resp,
                                           bool *out_is_chunked) {
    *out_is_chunked = false;
    if (!hdr_bytes || hdr_len < 4u || hdr_len > HUB_NET_HDR_BUF_MAX ||
        memcmp(hdr_bytes + hdr_len - 4u, "\r\n\r\n", 4u) != 0) {
        hub_set_err(resp->error_msg, sizeof(resp->error_msg), "malformed HTTP response header block");
        return -1;
    }
    if (memchr(hdr_bytes, '\0', hdr_len) != NULL) {
        hub_set_err(resp->error_msg, sizeof(resp->error_msg), "embedded NUL in HTTP response headers");
        return -1;
    }

    const uint8_t *first_crlf = (const uint8_t *)memmem(hdr_bytes, hdr_len, "\r\n", 2u);
    if (!first_crlf) {
        hub_set_err(resp->error_msg, sizeof(resp->error_msg), "missing HTTP status line CRLF");
        return -1;
    }
    size_t slen = (size_t)(first_crlf - hdr_bytes);
    if (slen < 12u || memcmp(hdr_bytes, "HTTP/1.", 7u) != 0 ||
        (hdr_bytes[7] != '0' && hdr_bytes[7] != '1') || hdr_bytes[8] != ' ' ||
        !isdigit(hdr_bytes[9]) || !isdigit(hdr_bytes[10]) || !isdigit(hdr_bytes[11]) ||
        (slen > 12u && hdr_bytes[12] != ' ') ||
        memchr(hdr_bytes, '\r', slen) != NULL || memchr(hdr_bytes, '\n', slen) != NULL) {
        hub_set_err(resp->error_msg, sizeof(resp->error_msg), "invalid HTTP/1.x status line");
        return -1;
    }
    resp->http_status = (hdr_bytes[9] - '0') * 100 +
                        (hdr_bytes[10] - '0') * 10 +
                        (hdr_bytes[11] - '0');

    bool saw_cl = false, saw_te = false, saw_loc = false;
    const uint8_t *cur = first_crlf + 2u;
    const uint8_t *end_hdrs = hdr_bytes + hdr_len - 2u;
    while (cur < end_hdrs) {
        size_t rem = (size_t)(end_hdrs - cur);
        const uint8_t *eol = (const uint8_t *)memmem(cur, rem, "\r\n", 2u);
        if (!eol) {
            hub_set_err(resp->error_msg, sizeof(resp->error_msg), "unterminated HTTP header line");
            return -1;
        }
        size_t line_len = (size_t)(eol - cur);
        if (line_len == 0u) break;
        if (memchr(cur, '\r', line_len) != NULL || memchr(cur, '\n', line_len) != NULL ||
            cur[0] == ' ' || cur[0] == '\t') {
            hub_set_err(resp->error_msg, sizeof(resp->error_msg), "bare CR/LF or obs-fold in HTTP header");
            return -1;
        }
        const uint8_t *colon = (const uint8_t *)memchr(cur, ':', line_len);
        if (!colon || colon == cur) {
            hub_set_err(resp->error_msg, sizeof(resp->error_msg), "HTTP header missing colon");
            return -1;
        }
        size_t nlen = (size_t)(colon - cur);
        for (size_t i = 0u; i < nlen; i++) {
            if (cur[i] <= 0x20u || cur[i] >= 0x7Fu) {
                hub_set_err(resp->error_msg, sizeof(resp->error_msg), "invalid character in HTTP header name");
                return -1;
            }
        }
        const uint8_t *vp = colon + 1u;
        const uint8_t *ve = eol;
        while (vp < ve && (*vp == ' ' || *vp == '\t')) vp++;
        while (ve > vp && (ve[-1] == ' ' || ve[-1] == '\t')) ve--;
        size_t vlen = (size_t)(ve - vp);
        for (size_t i = 0u; i < vlen; i++) {
            if ((vp[i] < 0x20u && vp[i] != '\t') || vp[i] >= 0x7Fu) {
                hub_set_err(resp->error_msg, sizeof(resp->error_msg), "control character in HTTP header value");
                return -1;
            }
        }

        if (hub_ascii_ieq_n((const char *)cur, nlen, "location")) {
            if (saw_loc || vlen >= sizeof(resp->location)) {
                hub_set_err(resp->error_msg, sizeof(resp->error_msg), "duplicate or oversized Location header");
                return -1;
            }
            memcpy(resp->location, vp, vlen);
            resp->location[vlen] = '\0';
            saw_loc = true;
        } else if (hub_ascii_ieq_n((const char *)cur, nlen, "content-length")) {
            uint64_t clv = 0u;
            if (saw_cl || !hub_parse_u64_strict((const char *)vp, vlen, &clv)) {
                hub_set_err(resp->error_msg, sizeof(resp->error_msg), "duplicate or invalid Content-Length");
                return -1;
            }
            resp->has_content_length = true;
            resp->content_length = clv;
            saw_cl = true;
        } else if (hub_ascii_ieq_n((const char *)cur, nlen, "transfer-encoding")) {
            if (saw_te || !hub_ascii_ieq_n((const char *)vp, vlen, "chunked")) {
                hub_set_err(resp->error_msg, sizeof(resp->error_msg), "unsupported or duplicate Transfer-Encoding");
                return -1;
            }
            *out_is_chunked = true;
            saw_te = true;
        } else if (hub_ascii_ieq_n((const char *)cur, nlen, "content-range")) {
            uint64_t rs = 0u, rt = 0u;
            if (hub_parse_content_range((const char *)vp, vlen, &rs, &rt)) {
                resp->has_content_range = true;
                resp->range_start = rs;
                resp->total_size = rt;
            }
        } else if (hub_ascii_ieq_n((const char *)cur, nlen, "docker-content-digest")) {
            size_t cp = (vlen < sizeof(resp->content_digest) - 1u) ? vlen : (sizeof(resp->content_digest) - 1u);
            memcpy(resp->content_digest, vp, cp);
            resp->content_digest[cp] = '\0';
        } else if (hub_ascii_ieq_n((const char *)cur, nlen, "etag")) {
            size_t cp = (vlen < sizeof(resp->etag) - 1u) ? vlen : (sizeof(resp->etag) - 1u);
            memcpy(resp->etag, vp, cp);
            resp->etag[cp] = '\0';
        }
        cur = eol + 2u;
    }

    if (resp->has_content_length && *out_is_chunked) {
        hub_set_err(resp->error_msg, sizeof(resp->error_msg), "ambiguous Content-Length and Transfer-Encoding");
        return -1;
    }
    return 0;
}

static bool hub_is_redirect_status(int st);

/* Built-in single-hop real HTTP/1.1 + hardened tripi_tls.c network client. */
static int hub_builtin_transport_execute(const TriPiHubRemoteConfig *rcfg,
                                         const TriPiHubTransportReq *req,
                                         TriPiHubTransportResp *resp) {
    if (!rcfg || !req || !req->url || !req->host || !resp) return -1;

    bool is_https = (strncasecmp(req->url, "https://", 8u) == 0);
    bool is_http  = (strncasecmp(req->url, "http://", 7u) == 0);
    if (!is_https && (!is_http || rcfg->require_https)) {
        hub_set_err(resp->error_msg, sizeof(resp->error_msg),
                    "remote hub requires verified https:// transport");
        return -1;
    }
    if (!is_https && req->auth_bearer_opt && req->auth_bearer_opt[0] != '\0') {
        hub_set_err(resp->error_msg, sizeof(resp->error_msg),
                    "refusing to transmit bearer token over plaintext http://");
        return -1;
    }

    /* Extract path+query cleanly from validated URL */
    const char *scheme_end = strstr(req->url, "://");
    const char *auth_start = scheme_end ? (scheme_end + 3) : req->url;
    const char *pq_start = auth_start;
    while (*pq_start && *pq_start != '/' && *pq_start != '?') pq_start++;
    char path_and_query[TRIPI_HUB_MAX_URL_LEN + 2u];
    int pq_n = 0;
    if (*pq_start == '\0') {
        pq_n = snprintf(path_and_query, sizeof(path_and_query), "/");
    } else if (*pq_start == '?') {
        pq_n = snprintf(path_and_query, sizeof(path_and_query), "/%s", pq_start);
    } else {
        pq_n = snprintf(path_and_query, sizeof(path_and_query), "%s", pq_start);
    }
    if (pq_n <= 0 || (size_t)pq_n >= sizeof(path_and_query)) {
        hub_set_err(resp->error_msg, sizeof(resp->error_msg), "request path/query overflow");
        return -1;
    }

    /* Strip optional IPv6 brackets for DNS/SNI while retaining original hostname authority */
    char sni_host[TRIPI_HUB_MAX_HOST_LEN + 1u];
    size_t hlen = strlen(req->host);
    if (hlen == 0u || hlen > TRIPI_HUB_MAX_HOST_LEN) {
        hub_set_err(resp->error_msg, sizeof(resp->error_msg), "invalid request host");
        return -1;
    }
    if (req->host[0] == '[' && req->host[hlen - 1u] == ']' && hlen > 2u) {
        memcpy(sni_host, req->host + 1u, hlen - 2u);
        sni_host[hlen - 2u] = '\0';
    } else {
        memcpy(sni_host, req->host, hlen + 1u);
    }

    /* Select verified TLS ops when is_https (fail closed if unavailable!) */
    TriPiHubTlsOps builtin_tls;
    const TriPiHubTlsOps *eff_tls = NULL;
    if (is_https) {
        if (rcfg->net_hooks.tls_ops.connect_verified &&
            rcfg->net_hooks.tls_ops.read &&
            rcfg->net_hooks.tls_ops.write_all &&
            rcfg->net_hooks.tls_ops.close) {
            eff_tls = &rcfg->net_hooks.tls_ops;
        } else if (tripi_ollama_hub_default_tls_ops(&builtin_tls) == 0) {
            eff_tls = &builtin_tls;
        } else {
            hub_set_err(resp->error_msg, sizeof(resp->error_msg),
                        "verified tripi_tls runtime unavailable for https:// transfer");
            return -1;
        }
    }

    uint32_t tms = req->timeout_ms ? req->timeout_ms : TRIPI_HUB_DEFAULT_REMOTE_TIMEOUT_MS;
    double deadline_mono = tripi_mono_sec() + (double)tms * 1e-3;

    /* 1. Pre-connect bounded DNS resolution + strict global-unicast IPv4/IPv6 check on ALL IPs! */
    char resolved_ips[HUB_NET_MAX_RESOLVED_IPS][64];
    int  resolved_fams[HUB_NET_MAX_RESOLVED_IPS];
    size_t n_ips = 0u;
    struct in_addr lit4;
    struct in6_addr lit6;
    if (inet_pton(AF_INET, sni_host, &lit4) == 1) {
        if (!inet_ntop(AF_INET, &lit4, resolved_ips[0], sizeof(resolved_ips[0]))) return -1;
        resolved_fams[0] = AF_INET;
        n_ips = 1u;
    } else if (inet_pton(AF_INET6, sni_host, &lit6) == 1) {
        if (!inet_ntop(AF_INET6, &lit6, resolved_ips[0], sizeof(resolved_ips[0]))) return -1;
        resolved_fams[0] = AF_INET6;
        n_ips = 1u;
    } else {
        if (hub_resolve_host_bounded(sni_host, req->port, deadline_mono,
                                     rcfg->net_hooks.resolve_fn, rcfg->net_hooks.ctx,
                                     resolved_ips, resolved_fams, HUB_NET_MAX_RESOLVED_IPS,
                                     &n_ips, resp->error_msg, sizeof(resp->error_msg)) != 0 ||
            n_ips == 0u || n_ips > HUB_NET_MAX_RESOLVED_IPS) {
            if (!resp->error_msg[0]) {
                hub_set_err(resp->error_msg, sizeof(resp->error_msg),
                            "pre-connect DNS resolution failed for '%s'", sni_host);
            }
            return -1;
        }
    }

    /* Fail closed BEFORE connect() if ANY resolved IP is non-global-unicast (blocks dual-A SSRF!) */
    for (size_t i = 0u; i < n_ips; i++) {
        resolved_ips[i][63] = '\0';
        if (tripi_ollama_hub_is_ssrf_ip(resolved_ips[i])) {
            (void)snprintf(resp->resolved_ip, sizeof(resp->resolved_ip), "%.63s", resolved_ips[i]);
            hub_set_err(resp->error_msg, sizeof(resp->error_msg),
                        "pre-connect SSRF policy blocked resolved IP '%.63s' for '%s'",
                        resolved_ips[i], sni_host);
            return -1;
        }
    }

    const char *pinned_ip = resolved_ips[0];
    int pinned_fam = resolved_fams[0];
    (void)snprintf(resp->resolved_ip, sizeof(resp->resolved_ip), "%.63s", pinned_ip);

    /* 2. Connect TCP socket strictly to validated pinned IP (prevents DNS rebinding!) */
    int fd = -1;
    if (rcfg->net_hooks.connect_pinned_fn) {
        fd = rcfg->net_hooks.connect_pinned_fn(pinned_fam, pinned_ip, req->port, tms,
                                               resp->error_msg, sizeof(resp->error_msg),
                                               rcfg->net_hooks.ctx);
    } else {
        fd = hub_connect_pinned_socket(pinned_fam, pinned_ip, req->port, deadline_mono,
                                       resp->error_msg, sizeof(resp->error_msg));
    }
    if (fd < 0) return -1;

    /* 3. TLS handshake preserving ORIGINAL URL hostname (SNI + SSL_set1_host), NEVER pinned_ip! */
    void *tls_conn = NULL;
    if (is_https) {
        double rem_s = deadline_mono - tripi_mono_sec();
        if (rem_s <= 0.0) {
            (void)close(fd);
            hub_set_err(resp->error_msg, sizeof(resp->error_msg), "timed out before TLS handshake");
            return -1;
        }
        uint32_t rem_ms = (uint32_t)(rem_s * 1000.0);
        if (rem_ms < 1u) rem_ms = 1u;
        const char *ca = rcfg->ca_bundle_path[0] ? rcfg->ca_bundle_path : NULL;
        if (eff_tls->connect_verified(fd, sni_host, ca, req->verify_tls, rem_ms, &tls_conn,
                                      resp->error_msg, sizeof(resp->error_msg),
                                      eff_tls->ctx) != 0 || !tls_conn) {
            (void)close(fd);
            return -1;
        }
    }

    HubWireConn conn = {
        .fd            = fd,
        .tls_conn      = tls_conn,
        .tls_ops       = eff_tls,
        .deadline_mono = deadline_mono,
    };

    /* 4. Format & send HTTP/1.1 request headers (strict anti-CRLF-injection) */
    if (!hub_hdr_val_safe(req->auth_bearer_opt) ||
        !hub_hdr_val_safe(req->content_type_opt) ||
        !hub_hdr_val_safe(req->digest_header_opt)) {
        if (tls_conn) eff_tls->close(tls_conn);
        (void)close(fd);
        hub_set_err(resp->error_msg, sizeof(resp->error_msg), "unsafe control character in outbound header");
        return -1;
    }

    const char *method_s = "GET";
    switch (req->method) {
        case TRIPI_HUB_HTTP_HEAD: method_s = "HEAD"; break;
        case TRIPI_HUB_HTTP_GET:  method_s = "GET";  break;
        case TRIPI_HUB_HTTP_POST: method_s = "POST"; break;
        case TRIPI_HUB_HTTP_PUT:  method_s = "PUT";  break;
    }

    bool def_port = (is_https && req->port == 443u) || (!is_https && req->port == 80u);
    char req_hdr[8192];
    int pos = def_port
        ? snprintf(req_hdr, sizeof(req_hdr),
                   "%s %s HTTP/1.1\r\nHost: %s\r\nUser-Agent: TriPi-OllamaHub/1.0\r\nConnection: close\r\n",
                   method_s, path_and_query, req->host)
        : snprintf(req_hdr, sizeof(req_hdr),
                   "%s %s HTTP/1.1\r\nHost: %s:%u\r\nUser-Agent: TriPi-OllamaHub/1.0\r\nConnection: close\r\n",
                   method_s, path_and_query, req->host, (unsigned)req->port);

    if (pos > 0 && (size_t)pos < sizeof(req_hdr) && is_https &&
        req->auth_bearer_opt && req->auth_bearer_opt[0] != '\0') {
        int add = snprintf(req_hdr + pos, sizeof(req_hdr) - (size_t)pos,
                           "Authorization: Bearer %s\r\n", req->auth_bearer_opt);
        pos = (add > 0) ? (pos + add) : -1;
    }
    if (pos > 0 && (size_t)pos < sizeof(req_hdr) && req->has_range) {
        int add = snprintf(req_hdr + pos, sizeof(req_hdr) - (size_t)pos,
                           "Range: bytes=%" PRIu64 "-\r\n", req->range_start);
        pos = (add > 0) ? (pos + add) : -1;
    }
    if (pos > 0 && (size_t)pos < sizeof(req_hdr) &&
        req->content_type_opt && req->content_type_opt[0] != '\0') {
        int add = snprintf(req_hdr + pos, sizeof(req_hdr) - (size_t)pos,
                           "Content-Type: %s\r\n", req->content_type_opt);
        pos = (add > 0) ? (pos + add) : -1;
    }
    if (pos > 0 && (size_t)pos < sizeof(req_hdr) &&
        req->digest_header_opt && req->digest_header_opt[0] != '\0') {
        int add = snprintf(req_hdr + pos, sizeof(req_hdr) - (size_t)pos,
                           "Docker-Content-Digest: %s\r\n", req->digest_header_opt);
        pos = (add > 0) ? (pos + add) : -1;
    }

    bool use_chunked_upload = false;
    if (pos > 0 && (size_t)pos < sizeof(req_hdr) &&
        (req->method == TRIPI_HUB_HTTP_PUT || req->method == TRIPI_HUB_HTTP_POST)) {
        if (req->on_upload_chunk && req->content_length == 0u) {
            use_chunked_upload = true;
            int add = snprintf(req_hdr + pos, sizeof(req_hdr) - (size_t)pos,
                               "Transfer-Encoding: chunked\r\n");
            pos = (add > 0) ? (pos + add) : -1;
        } else {
            int add = snprintf(req_hdr + pos, sizeof(req_hdr) - (size_t)pos,
                               "Content-Length: %" PRIu64 "\r\n", req->content_length);
            pos = (add > 0) ? (pos + add) : -1;
        }
    }

    if (pos <= 0 || (size_t)pos + 3u >= sizeof(req_hdr)) {
        if (tls_conn) eff_tls->close(tls_conn);
        (void)close(fd);
        hub_set_err(resp->error_msg, sizeof(resp->error_msg), "outbound HTTP request header overflow");
        return -1;
    }
    req_hdr[pos++] = '\r';
    req_hdr[pos++] = '\n';
    req_hdr[pos] = '\0';

    if (hub_wire_write_all(&conn, req_hdr, (size_t)pos, resp->error_msg, sizeof(resp->error_msg)) != 0) {
        if (tls_conn) eff_tls->close(tls_conn);
        (void)close(fd);
        return -1;
    }

    /* 5. O(1)-RSS streaming request body upload (64 KiB fixed chunk buffer) */
    if (req->on_upload_chunk &&
        (req->method == TRIPI_HUB_HTTP_PUT || req->method == TRIPI_HUB_HTTP_POST)) {
        uint8_t *up_buf = (uint8_t *)malloc(HUB_IO_CHUNK_BYTES);
        if (!up_buf) {
            if (tls_conn) eff_tls->close(tls_conn);
            (void)close(fd);
            hub_set_err(resp->error_msg, sizeof(resp->error_msg), "OOM allocating upload stream buffer");
            return -1;
        }
        uint64_t total_sent = 0u;
        int up_rc = 0;
        for (;;) {
            size_t got = 0u;
            if (req->on_upload_chunk(up_buf, HUB_IO_CHUNK_BYTES, &got, req->on_upload_ctx) != 0) {
                hub_set_err(resp->error_msg, sizeof(resp->error_msg), "upload chunk reader failed");
                up_rc = -1;
                break;
            }
            if (got == 0u) break;
            if (use_chunked_upload) {
                char csz[32];
                int cn = snprintf(csz, sizeof(csz), "%zx\r\n", got);
                if (cn <= 0 ||
                    hub_wire_write_all(&conn, csz, (size_t)cn, resp->error_msg, sizeof(resp->error_msg)) != 0 ||
                    hub_wire_write_all(&conn, up_buf, got, resp->error_msg, sizeof(resp->error_msg)) != 0 ||
                    hub_wire_write_all(&conn, "\r\n", 2u, resp->error_msg, sizeof(resp->error_msg)) != 0) {
                    up_rc = -1;
                    break;
                }
            } else {
                if (hub_wire_write_all(&conn, up_buf, got, resp->error_msg, sizeof(resp->error_msg)) != 0) {
                    up_rc = -1;
                    break;
                }
            }
            total_sent += (uint64_t)got;
        }
        if (up_rc == 0 && use_chunked_upload) {
            up_rc = hub_wire_write_all(&conn, "0\r\n\r\n", 5u, resp->error_msg, sizeof(resp->error_msg));
        } else if (up_rc == 0 && req->content_length > 0u && total_sent != req->content_length) {
            hub_set_err(resp->error_msg, sizeof(resp->error_msg),
                        "upload stream byte count mismatch (sent %" PRIu64 ", expected %" PRIu64 ")",
                        total_sent, req->content_length);
            up_rc = -1;
        }
        free(up_buf);
        if (up_rc != 0) {
            if (tls_conn) eff_tls->close(tls_conn);
            (void)close(fd);
            return -1;
        }
    }

    /* 6. Read bounded HTTP/1.1 response headers (max 32 KiB) */
    uint8_t *hbuf = (uint8_t *)malloc(HUB_NET_HDR_BUF_MAX + 1u);
    if (!hbuf) {
        if (tls_conn) eff_tls->close(tls_conn);
        (void)close(fd);
        hub_set_err(resp->error_msg, sizeof(resp->error_msg), "OOM allocating response header buffer");
        return -1;
    }
    size_t resp_hlen = 0u, hdr_end = 0u;
    while (hdr_end == 0u) {
        if (resp_hlen >= HUB_NET_HDR_BUF_MAX) {
            free(hbuf);
            if (tls_conn) eff_tls->close(tls_conn);
            (void)close(fd);
            hub_set_err(resp->error_msg, sizeof(resp->error_msg), "upstream HTTP headers exceed 32 KiB");
            return -1;
        }
        ssize_t r = hub_wire_read_some(&conn, hbuf + resp_hlen, HUB_NET_HDR_BUF_MAX - resp_hlen,
                                       resp->error_msg, sizeof(resp->error_msg));
        if (r <= 0) {
            free(hbuf);
            if (tls_conn) eff_tls->close(tls_conn);
            (void)close(fd);
            if (r == 0) {
                hub_set_err(resp->error_msg, sizeof(resp->error_msg),
                            "upstream closed connection before end of headers");
            }
            return -1;
        }
        resp_hlen += (size_t)r;
        const uint8_t *eoh = (const uint8_t *)memmem(hbuf, resp_hlen, "\r\n\r\n", 4u);
        if (eoh) hdr_end = (size_t)(eoh - hbuf) + 4u;
    }

    bool is_chunked = false;
    if (hub_parse_http_response_headers(hbuf, hdr_end, resp, &is_chunked) != 0) {
        free(hbuf);
        if (tls_conn) eff_tls->close(tls_conn);
        (void)close(fd);
        return -1;
    }

    /* Do NOT consume body on HEAD, 204/304, 3xx redirects, or when caller has no body sink. */
    if (req->method == TRIPI_HUB_HTTP_HEAD ||
        resp->http_status == 204 || resp->http_status == 304 ||
        hub_is_redirect_status(resp->http_status) ||
        !req->on_body_chunk) {
        free(hbuf);
        if (tls_conn) eff_tls->close(tls_conn);
        (void)close(fd);
        return 0;
    }

    /* 7. O(1)-RSS streaming response body delivery (64 KiB fixed chunk buffer) */
    int body_rc = 0;
    if (!is_chunked) {
        uint64_t got = 0u;
        if (resp_hlen > hdr_end) {
            size_t extra = resp_hlen - hdr_end;
            if (resp->has_content_length && (uint64_t)extra > resp->content_length) {
                extra = (size_t)resp->content_length;
            }
            if (extra > 0u) {
                if (req->on_body_chunk(hbuf + hdr_end, extra, req->on_body_ctx) != 0) {
                    body_rc = -1;
                }
                got += (uint64_t)extra;
            }
        }
        uint8_t *io_buf = (body_rc == 0) ? (uint8_t *)malloc(HUB_IO_CHUNK_BYTES) : NULL;
        if (body_rc == 0 && !io_buf) {
            body_rc = -1;
            hub_set_err(resp->error_msg, sizeof(resp->error_msg), "OOM allocating stream buffer");
        }
        while (body_rc == 0) {
            if (resp->has_content_length && got >= resp->content_length) break;
            size_t want = HUB_IO_CHUNK_BYTES;
            if (resp->has_content_length && (resp->content_length - got) < (uint64_t)want) {
                want = (size_t)(resp->content_length - got);
            }
            ssize_t r = hub_wire_read_some(&conn, io_buf, want, resp->error_msg, sizeof(resp->error_msg));
            if (r < 0) {
                if (got > 0u && resp->has_content_length) {
                    resp->interrupted = true;
                } else {
                    body_rc = -1;
                }
                break;
            }
            if (r == 0) {
                if (resp->has_content_length && got < resp->content_length) {
                    resp->interrupted = true;
                }
                break;
            }
            if (req->on_body_chunk(io_buf, (size_t)r, req->on_body_ctx) != 0) {
                body_rc = -1;
                break;
            }
            got += (uint64_t)r;
        }
        free(io_buf);
    } else {
        uint8_t *cbuf = (uint8_t *)malloc(HUB_IO_CHUNK_BYTES);
        if (!cbuf) {
            free(hbuf);
            if (tls_conn) eff_tls->close(tls_conn);
            (void)close(fd);
            hub_set_err(resp->error_msg, sizeof(resp->error_msg), "OOM allocating chunked buffer");
            return -1;
        }
        size_t clen = 0u, cpos = 0u;
        if (resp_hlen > hdr_end) {
            size_t extra = resp_hlen - hdr_end;
            memcpy(cbuf, hbuf + hdr_end, extra);
            clen = extra;
        }
        bool done = false;
        while (!done && body_rc == 0) {
            char sline[128];
            size_t sl = 0u;
            bool got_crlf = false;
            while (!got_crlf) {
                if (cpos == clen) {
                    ssize_t r = hub_wire_read_some(&conn, cbuf, HUB_IO_CHUNK_BYTES,
                                                   resp->error_msg, sizeof(resp->error_msg));
                    if (r <= 0) {
                        resp->interrupted = true;
                        done = true;
                        break;
                    }
                    clen = (size_t)r;
                    cpos = 0u;
                }
                char ch = (char)cbuf[cpos++];
                if (ch == '\n' && sl > 0u && sline[sl - 1u] == '\r') {
                    sline[sl - 1u] = '\0';
                    got_crlf = true;
                    break;
                }
                if (sl + 1u >= sizeof(sline)) {
                    hub_set_err(resp->error_msg, sizeof(resp->error_msg), "oversized chunk header line");
                    body_rc = -1;
                    break;
                }
                sline[sl++] = ch;
            }
            if (done || body_rc != 0) break;
            uint64_t csz = 0u;
            if (!hub_parse_chunk_hex(sline, &csz)) {
                hub_set_err(resp->error_msg, sizeof(resp->error_msg), "malformed chunked size");
                body_rc = -1;
                break;
            }
            if (csz == 0u) {
                done = true;
                break;
            }
            uint64_t rem = csz;
            while (rem > 0u && body_rc == 0) {
                if (cpos == clen) {
                    ssize_t r = hub_wire_read_some(&conn, cbuf, HUB_IO_CHUNK_BYTES,
                                                   resp->error_msg, sizeof(resp->error_msg));
                    if (r <= 0) {
                        resp->interrupted = true;
                        done = true;
                        break;
                    }
                    clen = (size_t)r;
                    cpos = 0u;
                }
                size_t avail = clen - cpos;
                size_t take = (rem < (uint64_t)avail) ? (size_t)rem : avail;
                if (req->on_body_chunk(cbuf + cpos, take, req->on_body_ctx) != 0) {
                    body_rc = -1;
                    break;
                }
                cpos += take;
                rem -= (uint64_t)take;
            }
            for (int k = 0; k < 2 && !done && body_rc == 0; k++) {
                if (cpos == clen) {
                    ssize_t r = hub_wire_read_some(&conn, cbuf, HUB_IO_CHUNK_BYTES,
                                                   resp->error_msg, sizeof(resp->error_msg));
                    if (r <= 0) {
                        resp->interrupted = true;
                        done = true;
                        break;
                    }
                    clen = (size_t)r;
                    cpos = 0u;
                }
                uint8_t expect = (k == 0) ? '\r' : '\n';
                if (cbuf[cpos++] != expect) {
                    hub_set_err(resp->error_msg, sizeof(resp->error_msg), "missing chunk trailing CRLF");
                    body_rc = -1;
                    break;
                }
            }
        }
        free(cbuf);
    }

    free(hbuf);
    if (tls_conn) eff_tls->close(tls_conn);
    (void)close(fd);
    return body_rc;
}

/* ============================================================================
 * Optional Authenticated Remote Hub Client (/api/pull & /api/push — OFF Default)
 * ============================================================================ */

static TriPiHubError hub_resolve_redirect_url(const char *current_url,
                                              const char *cur_host, uint16_t cur_port,
                                              const char *location,
                                              char *out_url, size_t out_cap,
                                              char *err_buf, size_t err_cap) {
    if (!location || location[0] == '\0') {
        hub_set_err(err_buf, err_cap, "redirect response missing Location header");
        return TRIPI_HUB_ERR_UNSAFE_URL;
    }
    bool cur_is_https = (current_url && strncasecmp(current_url, "https://", 8u) == 0);
    const char *cur_scheme = cur_is_https ? "https" : "http";
    uint16_t def_port = cur_is_https ? 443u : 80u;
    int n = 0;
    if (strncmp(location, "//", 2u) == 0) {
        n = snprintf(out_url, out_cap, "%s:%s", cur_scheme, location);
    } else if (location[0] == '/') {
        if (cur_port == def_port) {
            n = snprintf(out_url, out_cap, "%s://%s%s", cur_scheme, cur_host, location);
        } else {
            n = snprintf(out_url, out_cap, "%s://%s:%u%s",
                         cur_scheme, cur_host, (unsigned)cur_port, location);
        }
    } else if (strstr(location, "://") != NULL) {
        n = snprintf(out_url, out_cap, "%s", location);
    } else {
        hub_set_err(err_buf, err_cap, "unsupported relative redirect Location");
        return TRIPI_HUB_ERR_UNSAFE_URL;
    }
    if (n <= 0 || (size_t)n >= out_cap) {
        hub_set_err(err_buf, err_cap, "redirect URL overflow");
        return TRIPI_HUB_ERR_UNSAFE_URL;
    }
    return TRIPI_HUB_OK;
}

static bool hub_is_redirect_status(int st) {
    return (st == 301 || st == 302 || st == 303 || st == 307 || st == 308);
}

/* Execute a single remote operation via injected TriPiHubTransportOps OR the built-in
 * real HTTP/1.1 + hardened tripi_tls.c client, enforcing bounded redirects, per-hop
 * HTTPS/allowlist/SSRF validation, strict https->http & bearer-token downgrade rejection,
 * resolved-IP SSRF validation, cross-origin credential stripping, and sink reset. */
static TriPiHubError hub_execute_with_redirects(const TriPiOllamaHub *hub,
                                                TriPiHubHttpMethod method,
                                                const char *initial_url,
                                                const char *content_type_opt,
                                                const char *digest_hdr_opt,
                                                bool has_range, uint64_t range_start,
                                                uint64_t content_length,
                                                TriPiHubWriteCb on_body_chunk, void *on_body_ctx,
                                                void (*on_redirect_reset)(void *ctx),
                                                TriPiHubReadCb on_upload_chunk, void *on_upload_ctx,
                                                TriPiHubRewindCb on_upload_rewind,
                                                TriPiHubTransportResp *out_resp,
                                                uint32_t *io_redirects,
                                                char *err_buf, size_t err_cap) {
    const TriPiHubRemoteConfig *rcfg = &hub->cfg.remote;

    char cur_url[TRIPI_HUB_MAX_URL_LEN];
    char orig_host[TRIPI_HUB_MAX_HOST_LEN + 1u];
    uint16_t orig_port = 0u;
    TriPiHubError verr = tripi_ollama_hub_validate_remote_url(
        rcfg, initial_url, orig_host, sizeof(orig_host), &orig_port, err_buf, err_cap);
    if (verr != TRIPI_HUB_OK) return verr;
    snprintf(cur_url, sizeof(cur_url), "%s", initial_url);

    bool initial_was_https = (strncasecmp(initial_url, "https://", 8u) == 0);
    bool cur_is_https = initial_was_https;

    char cur_host[TRIPI_HUB_MAX_HOST_LEN + 1u];
    snprintf(cur_host, sizeof(cur_host), "%s", orig_host);
    uint16_t cur_port = orig_port;

    uint32_t hops = 0u;
    uint32_t max_hops = rcfg->max_redirects;

    for (;;) {
        bool same_origin = (hub_ascii_ieq(cur_host, orig_host) && cur_port == orig_port);
        TriPiHubTransportReq treq;
        memset(&treq, 0, sizeof(treq));
        treq.method            = method;
        treq.url               = cur_url;
        treq.host              = cur_host;
        treq.port              = cur_port;
        treq.verify_tls        = rcfg->require_tls_verify;
        /* Strip bearer credentials on cross-origin redirects AND never send bearer over http://! */
        treq.auth_bearer_opt   = (same_origin && cur_is_https && rcfg->auth_bearer[0])
                                 ? rcfg->auth_bearer : NULL;
        treq.content_type_opt  = content_type_opt;
        treq.digest_header_opt = digest_hdr_opt;
        treq.has_range         = has_range;
        treq.range_start       = range_start;
        treq.content_length    = content_length;
        treq.timeout_ms        = rcfg->timeout_ms;
        treq.on_body_chunk     = on_body_chunk;
        treq.on_body_ctx       = on_body_ctx;
        treq.on_upload_chunk   = on_upload_chunk;
        treq.on_upload_ctx     = on_upload_ctx;

        memset(out_resp, 0, sizeof(*out_resp));
        int trc = rcfg->transport.execute
                ? rcfg->transport.execute(&treq, out_resp, rcfg->transport.user)
                : hub_builtin_transport_execute(rcfg, &treq, out_resp);
        if (out_resp->resolved_ip[0] != '\0' &&
            tripi_ollama_hub_is_ssrf_ip(out_resp->resolved_ip)) {
            hub_set_err(err_buf, err_cap,
                        "resolved peer IP '%s' blocked by SSRF policy", out_resp->resolved_ip);
            return TRIPI_HUB_ERR_UNSAFE_URL;
        }
        if (trc != 0) {
            hub_set_err(err_buf, err_cap, "remote transport error: %s",
                        out_resp->error_msg[0] ? out_resp->error_msg : "connection/TLS failure");
            return TRIPI_HUB_ERR_REMOTE_ERROR;
        }

        if (!hub_is_redirect_status(out_resp->http_status)) {
            return TRIPI_HUB_OK;
        }

        /* Bounded redirect enforcement + full re-validation on every hop! */
        hops++;
        if (io_redirects) (*io_redirects)++;
        if (hops > max_hops) {
            hub_set_err(err_buf, err_cap, "remote transfer exceeded max redirect limit (%u)",
                        (unsigned)max_hops);
            return TRIPI_HUB_ERR_TOO_MANY_REDIRECTS;
        }

        char next_url[TRIPI_HUB_MAX_URL_LEN];
        TriPiHubError rerr = hub_resolve_redirect_url(
            cur_url, cur_host, cur_port, out_resp->location,
            next_url, sizeof(next_url), err_buf, err_cap);
        if (rerr != TRIPI_HUB_OK) return rerr;

        /* Unconditionally reject https -> http redirect downgrade regardless of config! */
        bool next_is_https = (strncasecmp(next_url, "https://", 8u) == 0);
        if (initial_was_https && !next_is_https) {
            hub_set_err(err_buf, err_cap,
                        "refusing https -> http redirect downgrade");
            return TRIPI_HUB_ERR_UNSAFE_URL;
        }

        char next_host[TRIPI_HUB_MAX_HOST_LEN + 1u];
        uint16_t next_port = 0u;
        verr = tripi_ollama_hub_validate_remote_url(
            rcfg, next_url, next_host, sizeof(next_host), &next_port, err_buf, err_cap);
        if (verr != TRIPI_HUB_OK) return verr;

        if (on_redirect_reset && on_body_ctx) {
            on_redirect_reset(on_body_ctx);
        }
        /* Rewind upload readers before replaying PUT/POST bodies across redirects (e.g. 307/308). */
        if (on_upload_chunk) {
            if (!on_upload_rewind || on_upload_rewind(on_upload_ctx) != 0) {
                hub_set_err(err_buf, err_cap,
                            "failed to rewind upload reader for HTTP %d redirect",
                            out_resp->http_status);
                return TRIPI_HUB_ERR_IO;
            }
        }

        snprintf(cur_url, sizeof(cur_url), "%s", next_url);
        snprintf(cur_host, sizeof(cur_host), "%s", next_host);
        cur_port = next_port;
        cur_is_https = next_is_https;
    }
}

/* ============================================================================
 * Per-Digest Pull Locking & Quota-Counted Atomic Staging
 * ============================================================================ */

static TriPiHubError hub_pull_lock_acquire(TriPiOllamaHub *hub, const char *digest,
                                           bool *out_already_present,
                                           char *err_buf, size_t err_cap) {
    *out_already_present = false;
    pthread_mutex_lock(&hub->mu);
    for (;;) {
        bool in_flight = false;
        for (size_t i = 0u; i < hub->active_pulls_cap; i++) {
            if (hub->active_pulls[i].in_use &&
                strcmp(hub->active_pulls[i].digest, digest) == 0) {
                in_flight = true;
                break;
            }
        }
        if (in_flight) {
            pthread_cond_wait(&hub->pull_lock_cv, &hub->mu);
            continue;
        }
        /* Re-check committed blob table after waking: previous puller may have committed it! */
        if (hub_find_blob_locked(hub, digest) != NULL) {
            *out_already_present = true;
            pthread_mutex_unlock(&hub->mu);
            return TRIPI_HUB_OK;
        }
        /* Claim free active-pull slot (grow table if needed) */
        size_t free_idx = SIZE_MAX;
        for (size_t i = 0u; i < hub->active_pulls_cap; i++) {
            if (!hub->active_pulls[i].in_use) { free_idx = i; break; }
        }
        if (free_idx == SIZE_MAX) {
            size_t ncap = hub->active_pulls_cap ? (hub->active_pulls_cap * 2u) : 64u;
            HubActivePull *na = (HubActivePull *)realloc(hub->active_pulls, ncap * sizeof(*na));
            if (!na) {
                pthread_mutex_unlock(&hub->mu);
                hub_set_err(err_buf, err_cap, "OOM growing per-digest pull lock table");
                return TRIPI_HUB_ERR_OOM;
            }
            memset(na + hub->active_pulls_cap, 0, (ncap - hub->active_pulls_cap) * sizeof(*na));
            free_idx = hub->active_pulls_cap;
            hub->active_pulls = na;
            hub->active_pulls_cap = ncap;
        }
        hub->active_pulls[free_idx].in_use = true;
        (void)snprintf(hub->active_pulls[free_idx].digest, sizeof(hub->active_pulls[0].digest),
                       "%.71s", digest);
        pthread_mutex_unlock(&hub->mu);
        return TRIPI_HUB_OK;
    }
}

static void hub_pull_lock_release(TriPiOllamaHub *hub, const char *digest) {
    pthread_mutex_lock(&hub->mu);
    for (size_t i = 0u; i < hub->active_pulls_cap; i++) {
        if (hub->active_pulls[i].in_use &&
            strcmp(hub->active_pulls[i].digest, digest) == 0) {
            hub->active_pulls[i].in_use = false;
            hub->active_pulls[i].digest[0] = '\0';
            break;
        }
    }
    pthread_cond_broadcast(&hub->pull_lock_cv);
    pthread_mutex_unlock(&hub->mu);
}

static TriPiHubError hub_pull_quota_reserve(TriPiOllamaHub *hub, uint64_t add_bytes,
                                            char *err_buf, size_t err_cap) {
    if (add_bytes == 0u) return TRIPI_HUB_OK;
    if (hub->cfg.min_free_disk_bytes > 0u) {
        uint64_t avail = 0u;
        bool ok_df = false;
        if (hub->cfg.upload_hooks.disk_free_fn) {
            ok_df = (hub->cfg.upload_hooks.disk_free_fn(hub->resume_dir, &avail,
                                                        hub->cfg.upload_hooks.ctx) == 0);
        } else {
            struct statvfs sv;
            if (statvfs(hub->resume_dir, &sv) == 0) {
                avail = (uint64_t)sv.f_bavail * (uint64_t)sv.f_frsize;
                ok_df = true;
            }
        }
        if (ok_df && (avail < add_bytes || (avail - add_bytes) < hub->cfg.min_free_disk_bytes)) {
            hub_set_err(err_buf, err_cap, "insufficient free disk space for remote blob staging");
            return TRIPI_HUB_ERR_DISK_FULL;
        }
    }

    TriPiUploadStoreStats ust;
    memset(&ust, 0, sizeof(ust));
    tripi_upload_store_get_stats(hub->upload_store, &ust);
    pthread_mutex_lock(&hub->mu);
    uint64_t new_staged = 0u;
    if (!hub_u64_add(hub->pull_staged_bytes, add_bytes, &new_staged)) {
        pthread_mutex_unlock(&hub->mu);
        hub_set_err(err_buf, err_cap, "pull staging quota overflow");
        return TRIPI_HUB_ERR_QUOTA_EXCEEDED;
    }
    if (hub->cfg.blob_quota_bytes > 0u) {
        uint64_t u1 = 0u, projected = 0u;
        if (!hub_u64_add(hub->committed_blob_bytes, ust.ns_reserved_bytes[TRIPI_UPLOAD_NS_MODEL_BLOB], &u1) ||
            !hub_u64_add(u1, new_staged, &projected) ||
            projected > hub->cfg.blob_quota_bytes) {
            pthread_mutex_unlock(&hub->mu);
            hub_set_err(err_buf, err_cap, "remote blob staging exceeded model blob quota");
            return TRIPI_HUB_ERR_QUOTA_EXCEEDED;
        }
    }
    hub->pull_staged_bytes = new_staged;
    pthread_mutex_unlock(&hub->mu);
    return TRIPI_HUB_OK;
}

static void hub_pull_quota_release(TriPiOllamaHub *hub, uint64_t bytes) {
    if (!hub || bytes == 0u) return;
    pthread_mutex_lock(&hub->mu);
    if (hub->pull_staged_bytes >= bytes) hub->pull_staged_bytes -= bytes;
    else hub->pull_staged_bytes = 0u;
    pthread_mutex_unlock(&hub->mu);
}

/* Bounded in-memory collector for remote manifest JSON (capped at 256 KiB). */
typedef struct {
    uint8_t *buf;
    size_t   len;
    size_t   cap;
    size_t   max_bytes;
    bool     overflow;
} HubMemCollector;

static void hub_mem_collect_reset(void *ctx) {
    HubMemCollector *mc = (HubMemCollector *)ctx;
    mc->len = 0u;
    mc->overflow = false;
    if (mc->buf) mc->buf[0] = '\0';
}

static int hub_mem_collect_cb(const uint8_t *data, size_t len, void *ctx) {
    HubMemCollector *mc = (HubMemCollector *)ctx;
    if (len == 0u) return 0;
    if (len > mc->max_bytes || mc->len > mc->max_bytes - len) {
        mc->overflow = true;
        return -1;
    }
    size_t need = mc->len + len;
    if (need > mc->cap) {
        size_t ncap = mc->cap ? mc->cap * 2u : 4096u;
        while (ncap < need) ncap *= 2u;
        if (ncap > mc->max_bytes) ncap = mc->max_bytes;
        uint8_t *nb = (uint8_t *)realloc(mc->buf, ncap + 1u);
        if (!nb) return -1;
        mc->buf = nb;
        mc->cap = ncap;
    }
    memcpy(mc->buf + mc->len, data, len);
    mc->len += len;
    mc->buf[mc->len] = '\0';
    return 0;
}

/* Quota-counted atomic resumable pull staging sink (O(1) RAM). */
typedef struct {
    TriPiOllamaHub *hub;
    int             fd;
    uint64_t        base_offset;
    uint64_t        staged_bytes;
    uint64_t        bytes_this_hop;
    uint64_t        quota_charged;
    uint64_t        max_bytes;
    TriPiHubError   err;
    char            err_msg[256];
} HubResumeSink;

static void hub_resume_sink_reset(void *ctx) {
    HubResumeSink *rs = (HubResumeSink *)ctx;
    if (rs->bytes_this_hop > 0u) {
        uint64_t rel = (rs->bytes_this_hop <= rs->quota_charged) ? rs->bytes_this_hop : rs->quota_charged;
        hub_pull_quota_release(rs->hub, rel);
        rs->quota_charged -= rel;
    }
    if (rs->fd >= 0) {
        (void)lseek(rs->fd, (off_t)rs->base_offset, SEEK_SET);
        if (ftruncate(rs->fd, (off_t)rs->base_offset) != 0) {
            /* Best-effort rewind; next write/open handles any truncation failure. */
        }
    }
    rs->staged_bytes = rs->base_offset;
    rs->bytes_this_hop = 0u;
    rs->err = TRIPI_HUB_OK;
    rs->err_msg[0] = '\0';
}

static int hub_resume_sink_cb(const uint8_t *data, size_t len, void *ctx) {
    HubResumeSink *rs = (HubResumeSink *)ctx;
    if (len == 0u) return 0;
    uint64_t next = 0u;
    if (!hub_u64_add(rs->staged_bytes, (uint64_t)len, &next) || next > rs->max_bytes) {
        rs->err = TRIPI_HUB_ERR_TOO_LARGE;
        hub_set_err(rs->err_msg, sizeof(rs->err_msg), "remote blob exceeds max_object_bytes limit");
        return -1;
    }
    TriPiHubError qerr = hub_pull_quota_reserve(rs->hub, (uint64_t)len,
                                                rs->err_msg, sizeof(rs->err_msg));
    if (qerr != TRIPI_HUB_OK) {
        rs->err = qerr;
        return -1;
    }
    rs->quota_charged += (uint64_t)len;
    if (hub_write_all_fd(rs->fd, data, len) != 0) {
        int saved = errno;
        hub_pull_quota_release(rs->hub, (uint64_t)len);
        rs->quota_charged -= (uint64_t)len;
        rs->err = (saved == ENOSPC || saved == EDQUOT) ? TRIPI_HUB_ERR_DISK_FULL : TRIPI_HUB_ERR_IO;
        hub_set_err(rs->err_msg, sizeof(rs->err_msg), "resume staging write failed: %s", strerror(saved));
        return -1;
    }
    rs->staged_bytes = next;
    rs->bytes_this_hop += (uint64_t)len;
    return 0;
}

static void hub_resume_paths(const TriPiOllamaHub *hub, const char *hex64,
                             char *part_out, size_t part_cap,
                             char *meta_out, size_t meta_cap) {
    (void)snprintf(part_out, part_cap, "%.420s/pull-%.64s.part", hub->resume_dir, hex64);
    (void)snprintf(meta_out, meta_cap, "%.420s/pull-%.64s.meta", hub->resume_dir, hex64);
}

static void hub_cleanup_resume_files(const char *part_path, const char *meta_path) {
    if (part_path && part_path[0]) (void)unlink(part_path);
    if (meta_path && meta_path[0]) (void)unlink(meta_path);
}

/* Pull one blob under per-digest pull lock with quota-counted atomic staging (.tmp + fsync +
 * rename) + end-to-end H7 SHA-256 verification & atomic publish. */
static TriPiHubError hub_pull_one_blob(TriPiOllamaHub *hub,
                                       const TriPiAuthPrincipal *principal,
                                       const char *blob_url,
                                       const char *digest,
                                       uint32_t *io_redirects,
                                       uint64_t *io_bytes_transferred,
                                       bool *out_resumed,
                                       char *err_buf, size_t err_cap) {
    if (out_resumed) *out_resumed = false;
    char hex[TRIPI_SHA256_HEX];
    if (tripi_ollama_hub_validate_digest(digest, strlen(digest), NULL, hex) != TRIPI_HUB_OK) {
        hub_set_err(err_buf, err_cap, "remote manifest contains invalid blob digest");
        return TRIPI_HUB_ERR_INVALID_ARG;
    }

    char part_path[TRIPI_HUB_MAX_PATH_LEN];
    char meta_path[TRIPI_HUB_MAX_PATH_LEN];
    char stage_path[TRIPI_HUB_MAX_PATH_LEN];
    hub_resume_paths(hub, hex, part_path, sizeof(part_path), meta_path, sizeof(meta_path));
    stage_path[0] = '\0';

    /* Check for valid prior resumable partial file */
    uint64_t existing_off = 0u;
    if (hub->cfg.remote.enable_resume) {
        size_t mlen = 0u;
        char *mraw = hub_read_bounded_file(meta_path, HUB_MAX_RESUME_META_BYTES, &mlen);
        if (mraw) {
            TriPiJson *mj = tripi_strict_cfg_parse(mraw, mlen, HUB_MAX_RESUME_META_BYTES, NULL, 0u);
            free(mraw);
            if (mj && mj->type == TRIPI_JSON_OBJECT) {
                const char *mdig = tripi_json_get_str(mj, "digest", NULL);
                uint64_t mrecv = 0u;
                struct stat psb;
                if (mdig && strcmp(mdig, digest) == 0 &&
                    tripi_strict_cfg_as_u64(tripi_json_get(mj, "received_bytes"),
                                            1u, hub->cfg.blob_max_bytes, &mrecv, NULL, 0u) == 0 &&
                    lstat(part_path, &psb) == 0 && S_ISREG(psb.st_mode) && !S_ISLNK(psb.st_mode) &&
                    (uint64_t)psb.st_size == mrecv) {
                    existing_off = mrecv;
                } else {
                    hub_cleanup_resume_files(part_path, meta_path);
                }
            } else {
                hub_cleanup_resume_files(part_path, meta_path);
            }
            tripi_json_free(mj);
        }
    } else {
        hub_cleanup_resume_files(part_path, meta_path);
    }

    uint64_t init_quota = 0u;
    int pfd = -1;
    if (existing_off > 0u) {
        TriPiHubError qerr = hub_pull_quota_reserve(hub, existing_off, err_buf, err_cap);
        if (qerr != TRIPI_HUB_OK) {
            hub_cleanup_resume_files(part_path, meta_path);
            return qerr;
        }
        init_quota = existing_off;
        snprintf(stage_path, sizeof(stage_path), "%s", part_path);
        pfd = open(stage_path, O_RDWR | O_NOFOLLOW | O_CLOEXEC);
        if (pfd < 0 || lseek(pfd, (off_t)existing_off, SEEK_SET) != (off_t)existing_off) {
            if (pfd >= 0) (void)close(pfd);
            hub_pull_quota_release(hub, init_quota);
            hub_cleanup_resume_files(part_path, meta_path);
            hub_set_err(err_buf, err_cap, "failed opening/seeking resume staging file");
            return TRIPI_HUB_ERR_IO;
        }
    } else {
        pthread_mutex_lock(&hub->mu);
        uint64_t sseq = hub_next_seq_locked(hub);
        pthread_mutex_unlock(&hub->mu);
        int sn = snprintf(stage_path, sizeof(stage_path), "%.380s/.tmp-pull-%d-%" PRIu64 ".part",
                          hub->resume_dir, (int)getpid(), sseq);
        if (sn <= 0 || (size_t)sn >= sizeof(stage_path)) {
            hub_set_err(err_buf, err_cap, "staging temp path overflow");
            return TRIPI_HUB_ERR_IO;
        }
        pfd = open(stage_path, O_RDWR | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
        if (pfd < 0) {
            int saved = errno;
            hub_set_err(err_buf, err_cap, "failed creating atomic staging file: %s", strerror(saved));
            return (saved == ENOSPC || saved == EDQUOT) ? TRIPI_HUB_ERR_DISK_FULL : TRIPI_HUB_ERR_IO;
        }
    }

    HubResumeSink sink;
    memset(&sink, 0, sizeof(sink));
    sink.hub           = hub;
    sink.fd            = pfd;
    sink.base_offset   = existing_off;
    sink.staged_bytes  = existing_off;
    sink.quota_charged = init_quota;
    sink.max_bytes     = hub->cfg.blob_max_bytes ? hub->cfg.blob_max_bytes
                                                 : TRIPI_UPLOAD_DEFAULT_BLOB_MAX_BYTES;
    sink.err           = TRIPI_HUB_OK;

    TriPiHubTransportResp resp;
    TriPiHubError xerr = hub_execute_with_redirects(
        hub, TRIPI_HUB_HTTP_GET, blob_url,
        NULL, NULL,
        existing_off > 0u, existing_off, 0u,
        hub_resume_sink_cb, &sink, hub_resume_sink_reset,
        NULL, NULL, NULL,
        &resp, io_redirects, err_buf, err_cap);

    if (io_bytes_transferred) *io_bytes_transferred += sink.bytes_this_hop;

    if (xerr != TRIPI_HUB_OK) {
        (void)close(pfd);
        hub_pull_quota_release(hub, sink.quota_charged);
        if (sink.err != TRIPI_HUB_OK) {
            (void)unlink(stage_path);
            hub_cleanup_resume_files(part_path, meta_path);
            if (sink.err_msg[0] != '\0') hub_set_err(err_buf, err_cap, "%s", sink.err_msg);
            return sink.err;
        }
        (void)unlink(stage_path);
        if (!hub->cfg.remote.enable_resume || sink.staged_bytes == 0u) {
            hub_cleanup_resume_files(part_path, meta_path);
        }
        return xerr;
    }

    if (sink.err != TRIPI_HUB_OK) {
        (void)close(pfd);
        hub_pull_quota_release(hub, sink.quota_charged);
        (void)unlink(stage_path);
        hub_cleanup_resume_files(part_path, meta_path);
        if (sink.err_msg[0] != '\0') hub_set_err(err_buf, err_cap, "%s", sink.err_msg);
        return sink.err;
    }

    /* Validate HTTP status & Content-Range semantics on resumed transfer */
    bool resumed_ok = false;
    if (existing_off > 0u) {
        if (resp.http_status == 206) {
            if (resp.has_content_range && resp.range_start != existing_off) {
                (void)close(pfd);
                hub_pull_quota_release(hub, sink.quota_charged);
                hub_cleanup_resume_files(part_path, meta_path);
                hub_set_err(err_buf, err_cap,
                            "remote server returned mismatched Content-Range start");
                return TRIPI_HUB_ERR_REMOTE_ERROR;
            }
            resumed_ok = true;
        } else if (resp.http_status == 200) {
            if (sink.bytes_this_hop > 0u) {
                (void)close(pfd);
                hub_pull_quota_release(hub, sink.quota_charged);
                hub_cleanup_resume_files(part_path, meta_path);
                hub_set_err(err_buf, err_cap,
                            "remote server ignored Range header (200 instead of 206); cleared partial state");
                return TRIPI_HUB_ERR_TRANSFER_INTERRUPTED;
            }
        } else {
            (void)close(pfd);
            hub_pull_quota_release(hub, sink.quota_charged);
            hub_cleanup_resume_files(part_path, meta_path);
            hub_set_err(err_buf, err_cap, "remote blob fetch returned HTTP %d", resp.http_status);
            return TRIPI_HUB_ERR_REMOTE_ERROR;
        }
    } else if (resp.http_status != 200 && resp.http_status != 206) {
        (void)close(pfd);
        hub_pull_quota_release(hub, sink.quota_charged);
        (void)unlink(stage_path);
        hub_cleanup_resume_files(part_path, meta_path);
        hub_set_err(err_buf, err_cap, "remote blob fetch returned HTTP %d", resp.http_status);
        return (resp.http_status == 404) ? TRIPI_HUB_ERR_BLOB_NOT_FOUND : TRIPI_HUB_ERR_REMOTE_ERROR;
    }

    /* Check if transfer was interrupted or truncated before expected total length */
    uint64_t expected_total = 0u;
    bool has_total = false;
    if (resp.has_content_range && resp.total_size > 0u) {
        expected_total = resp.total_size;
        has_total = true;
    } else if (resp.has_content_length) {
        expected_total = existing_off + resp.content_length;
        has_total = true;
    }
    bool incomplete = resp.interrupted || (has_total && sink.staged_bytes < expected_total);
    if (incomplete) {
        if (hub->cfg.sync_on_commit) (void)fsync(pfd);
        (void)close(pfd);
        hub_pull_quota_release(hub, sink.quota_charged);
        if (hub->cfg.remote.enable_resume && sink.staged_bytes > 0u) {
            if (strcmp(stage_path, part_path) != 0) {
                if (rename(stage_path, part_path) != 0) {
                    (void)unlink(stage_path);
                    hub_cleanup_resume_files(part_path, meta_path);
                    hub_set_err(err_buf, err_cap, "failed atomically staging resume part");
                    return TRIPI_HUB_ERR_IO;
                }
                if (hub->cfg.sync_on_commit) (void)hub_fsync_dir(hub->resume_dir);
            }
            TriPiJsonBuf mjb;
            tripi_jb_init(&mjb, 256u);
            tripi_jb_puts(&mjb, "{\"digest\":");
            tripi_jb_cstr(&mjb, digest);
            tripi_jb_printf(&mjb, ",\"received_bytes\":%" PRIu64 ",\"total_bytes\":%" PRIu64 "}",
                            sink.staged_bytes, expected_total);
            pthread_mutex_lock(&hub->mu);
            uint64_t mseq = hub_next_seq_locked(hub);
            pthread_mutex_unlock(&hub->mu);
            (void)hub_write_file_atomic(hub->resume_dir, meta_path, mseq,
                                        mjb.buf, mjb.len, hub->cfg.sync_on_commit, NULL, 0u);
            tripi_jb_free(&mjb);
        } else {
            (void)unlink(stage_path);
            hub_cleanup_resume_files(part_path, meta_path);
        }
        hub_set_err(err_buf, err_cap,
                    "remote blob transfer interrupted at %" PRIu64 " bytes (staged for resume)",
                    sink.staged_bytes);
        return TRIPI_HUB_ERR_TRANSFER_INTERRUPTED;
    }

    /* Flush staged file to disk before atomic H7 SHA-256 verification & commit */
    if (hub->cfg.sync_on_commit && fsync(pfd) != 0) {
        int saved = errno;
        (void)close(pfd);
        hub_pull_quota_release(hub, sink.quota_charged);
        (void)unlink(stage_path);
        hub_cleanup_resume_files(part_path, meta_path);
        hub_set_err(err_buf, err_cap, "fsync of staged blob failed: %s", strerror(saved));
        return (saved == ENOSPC || saved == EDQUOT) ? TRIPI_HUB_ERR_DISK_FULL : TRIPI_HUB_ERR_IO;
    }

    /* Stream complete staged file through H7 byte sink in O(1) 64 KiB chunks so H7 verifies
     * full end-to-end SHA-256, reserves quota, fsyncs, and atomically publishes via rename! */
    if (lseek(pfd, 0, SEEK_SET) != 0) {
        (void)close(pfd);
        hub_pull_quota_release(hub, sink.quota_charged);
        (void)unlink(stage_path);
        hub_cleanup_resume_files(part_path, meta_path);
        hub_set_err(err_buf, err_cap, "failed rewinding staged blob for H7 verification");
        return TRIPI_HUB_ERR_IO;
    }

    /* Transfer quota accounting cleanly from pull_staged_bytes into H7 upload reservation. */
    hub_pull_quota_release(hub, sink.quota_charged);
    sink.quota_charged = 0u;

    TriPiOllamaBlobSession *bsess = NULL;
    TriPiHubError berr = tripi_ollama_hub_blob_begin(
        hub, principal, digest, TRIPI_UPLOAD_FRAMING_FIXED,
        sink.staged_bytes, true, 0u, &bsess, err_buf, err_cap);
    if (berr != TRIPI_HUB_OK || !bsess) {
        (void)close(pfd);
        (void)unlink(stage_path);
        hub_cleanup_resume_files(part_path, meta_path);
        return berr;
    }

    uint8_t *io_buf = (uint8_t *)malloc(HUB_IO_CHUNK_BYTES);
    if (!io_buf) {
        (void)close(pfd);
        tripi_ollama_hub_blob_abort(bsess);
        tripi_ollama_hub_blob_session_destroy(bsess);
        (void)unlink(stage_path);
        hub_cleanup_resume_files(part_path, meta_path);
        return TRIPI_HUB_ERR_OOM;
    }

    uint64_t fed = 0u;
    TriPiHubError werr = TRIPI_HUB_OK;
    while (fed < sink.staged_bytes) {
        size_t want = (sink.staged_bytes - fed < HUB_IO_CHUNK_BYTES)
                    ? (size_t)(sink.staged_bytes - fed) : HUB_IO_CHUNK_BYTES;
        ssize_t r = read(pfd, io_buf, want);
        if (r < 0) {
            if (errno == EINTR) continue;
            werr = TRIPI_HUB_ERR_IO;
            hub_set_err(err_buf, err_cap, "read from staging file failed");
            break;
        }
        if (r == 0) {
            werr = TRIPI_HUB_ERR_SIZE_MISMATCH;
            hub_set_err(err_buf, err_cap, "unexpected EOF reading staging file");
            break;
        }
        werr = tripi_ollama_hub_blob_write(bsess, io_buf, (size_t)r, err_buf, err_cap);
        if (werr != TRIPI_HUB_OK) break;
        fed += (uint64_t)r;
    }
    free(io_buf);
    (void)close(pfd);

    if (werr != TRIPI_HUB_OK) {
        tripi_ollama_hub_blob_abort(bsess);
        tripi_ollama_hub_blob_session_destroy(bsess);
        (void)unlink(stage_path);
        hub_cleanup_resume_files(part_path, meta_path);
        return werr;
    }

    TriPiHubError cerr = tripi_ollama_hub_blob_commit(bsess, NULL, err_buf, err_cap);
    tripi_ollama_hub_blob_session_destroy(bsess);
    /* Always remove staging files on commit success OR error (prevent orphan/poison loops) */
    (void)unlink(stage_path);
    hub_cleanup_resume_files(part_path, meta_path);
    if (cerr != TRIPI_HUB_OK) return cerr;

    if (out_resumed) *out_resumed = resumed_ok;
    return TRIPI_HUB_OK;
}

TriPiHubError tripi_ollama_hub_pull(TriPiOllamaHub *hub,
                                    const TriPiAuthPrincipal *principal,
                                    const TriPiHubPullRequest *req,
                                    TriPiHubPullResult *out_res,
                                    char *err_buf, size_t err_cap) {
    if (out_res) memset(out_res, 0, sizeof(*out_res));
    if (!hub || !req || !req->model || req->model[0] == '\0') {
        hub_set_err(err_buf, err_cap, "invalid /api/pull arguments");
        return TRIPI_HUB_ERR_INVALID_ARG;
    }

    /* 1. Strictly OFF by default -> fail-closed 503 BEFORE any remote activity! */
    if (!hub->cfg.remote.enabled) {
        hub_set_err(err_buf, err_cap,
                    "remote model hub access is disabled by default (enable explicitly in config)");
        return TRIPI_HUB_ERR_REMOTE_DISABLED;
    }

    /* 2. Admin-only authorization check (401/403/503). */
    TriPiHubError aerr = hub_check_admin_principal(hub, principal, err_buf, err_cap);
    if (aerr != TRIPI_HUB_OK) return aerr;

    /* 3. Extract optional @sha256:... pin from req->model & enforce pinned digest policy. */
    const char *at_pos = strchr(req->model, '@');
    char model_part[TRIPI_HUB_MAX_MODEL_NAME_LEN + 1u];
    char pinned[TRIPI_HUB_DIGEST_BUF];
    pinned[0] = '\0';

    if (at_pos) {
        size_t mlen = (size_t)(at_pos - req->model);
        if (mlen == 0u || mlen >= sizeof(model_part)) {
            hub_set_err(err_buf, err_cap, "invalid model name before '@'");
            return TRIPI_HUB_ERR_INVALID_ARG;
        }
        memcpy(model_part, req->model, mlen);
        model_part[mlen] = '\0';

        const char *pin_str = at_pos + 1;
        if (tripi_ollama_hub_validate_digest(pin_str, strlen(pin_str), NULL, NULL) != TRIPI_HUB_OK) {
            hub_set_err(err_buf, err_cap,
                        "invalid pinned digest after '@' (expected strict sha256:<64-lowercase-hex>)");
            return TRIPI_HUB_ERR_UNPINNED_REF;
        }
        snprintf(pinned, sizeof(pinned), "%s", pin_str);
    } else {
        if (strlen(req->model) >= sizeof(model_part)) {
            hub_set_err(err_buf, err_cap, "model name too long");
            return TRIPI_HUB_ERR_INVALID_ARG;
        }
        snprintf(model_part, sizeof(model_part), "%s", req->model);
    }

    if (req->pinned_digest && req->pinned_digest[0] != '\0') {
        if (tripi_ollama_hub_validate_digest(req->pinned_digest, strlen(req->pinned_digest),
                                             NULL, NULL) != TRIPI_HUB_OK) {
            hub_set_err(err_buf, err_cap,
                        "invalid pinned_digest (expected strict sha256:<64-lowercase-hex>)");
            return TRIPI_HUB_ERR_UNPINNED_REF;
        }
        if (pinned[0] != '\0' && strcmp(pinned, req->pinned_digest) != 0) {
            hub_set_err(err_buf, err_cap, "conflicting '@sha256:...' pin and pinned_digest");
            return TRIPI_HUB_ERR_INVALID_ARG;
        }
        snprintf(pinned, sizeof(pinned), "%s", req->pinned_digest);
    }

    if (hub->cfg.remote.require_pinned_digest && pinned[0] == '\0') {
        hub_set_err(err_buf, err_cap,
                    "floating unpinned tag rejected: pinned sha256:<64-hex> digest is required");
        return TRIPI_HUB_ERR_UNPINNED_REF;
    }

    char canon_model[TRIPI_HUB_MAX_MODEL_NAME_LEN + 1u];
    TriPiHubError nerr = tripi_ollama_hub_validate_model_name(
        model_part, strlen(model_part), canon_model, sizeof(canon_model), err_buf, err_cap);
    if (nerr != TRIPI_HUB_OK) return nerr;

    /* Determine registry host & manifest URL */
    const char *reg_host = (req->registry_host && req->registry_host[0])
                         ? req->registry_host : hub->cfg.remote.default_registry;
    char manifest_url[TRIPI_HUB_MAX_URL_LEN];
    if (req->manifest_url_opt && req->manifest_url_opt[0] != '\0') {
        if (strlen(req->manifest_url_opt) >= sizeof(manifest_url)) {
            hub_set_err(err_buf, err_cap, "manifest URL too long");
            return TRIPI_HUB_ERR_UNSAFE_URL;
        }
        snprintf(manifest_url, sizeof(manifest_url), "%s", req->manifest_url_opt);
    } else {
        if (!reg_host || reg_host[0] == '\0') {
            hub_set_err(err_buf, err_cap, "no trusted registry_host configured for /api/pull");
            return TRIPI_HUB_ERR_HOST_NOT_ALLOWED;
        }
        /* Strip tag from repo path */
        char repo[TRIPI_HUB_MAX_MODEL_NAME_LEN + 1u];
        snprintf(repo, sizeof(repo), "%s", canon_model);
        char *colon = strchr(repo, ':');
        if (colon) *colon = '\0';
        int n = snprintf(manifest_url, sizeof(manifest_url), "https://%s/v2/%s/manifests/%s",
                         reg_host, repo, pinned[0] ? pinned : "latest");
        if (n <= 0 || (size_t)n >= sizeof(manifest_url)) {
            hub_set_err(err_buf, err_cap, "manifest URL overflow");
            return TRIPI_HUB_ERR_UNSAFE_URL;
        }
    }

    char validated_host[TRIPI_HUB_MAX_HOST_LEN + 1u];
    uint16_t validated_port = 443u;
    TriPiHubError uerr = tripi_ollama_hub_validate_remote_url(
        &hub->cfg.remote, manifest_url, validated_host, sizeof(validated_host),
        &validated_port, err_buf, err_cap);
    if (uerr != TRIPI_HUB_OK) return uerr;

    /* 4. Fetch remote manifest with bounded redirects + verified SHA-256 against pinned_digest! */
    HubMemCollector mc;
    memset(&mc, 0, sizeof(mc));
    mc.max_bytes = TRIPI_HUB_MAX_REMOTE_MANIFEST_BYTES;

    uint32_t redirects = 0u;
    TriPiHubTransportResp mresp;
    TriPiHubError ferr = hub_execute_with_redirects(
        hub, TRIPI_HUB_HTTP_GET, manifest_url,
        NULL, NULL, false, 0u, 0u,
        hub_mem_collect_cb, &mc, hub_mem_collect_reset, NULL, NULL, NULL,
        &mresp, &redirects, err_buf, err_cap);
    if (ferr != TRIPI_HUB_OK) {
        free(mc.buf);
        return ferr;
    }
    if (mc.overflow) {
        free(mc.buf);
        hub_set_err(err_buf, err_cap, "remote manifest exceeds %u byte limit",
                    (unsigned)TRIPI_HUB_MAX_REMOTE_MANIFEST_BYTES);
        return TRIPI_HUB_ERR_TOO_LARGE;
    }
    if (mresp.http_status != 200) {
        free(mc.buf);
        hub_set_err(err_buf, err_cap, "remote manifest fetch returned HTTP %d", mresp.http_status);
        return (mresp.http_status == 404) ? TRIPI_HUB_ERR_NOT_FOUND : TRIPI_HUB_ERR_REMOTE_ERROR;
    }

    uint8_t got_dig[TRIPI_SHA256_BYTES];
    char got_hex[TRIPI_SHA256_HEX];
    TriPiSha256 sha;
    tripi_sha256_init(&sha);
    tripi_sha256_update(&sha, mc.buf ? mc.buf : (const uint8_t *)"", mc.len);
    tripi_sha256_final(&sha, got_dig);
    tripi_sha256_hex(got_dig, got_hex);

    if (pinned[0] != '\0') {
        uint8_t exp_dig[TRIPI_SHA256_BYTES];
        (void)tripi_ollama_hub_validate_digest(pinned, TRIPI_HUB_DIGEST_LEN, exp_dig, NULL);
        if (!hub_ct_eq_bytes(got_dig, exp_dig, TRIPI_SHA256_BYTES)) {
            free(mc.buf);
            hub_set_err(err_buf, err_cap,
                        "remote manifest SHA-256 mismatch (expected %.20s..., got sha256:%.13s...)",
                        pinned, got_hex);
            return TRIPI_HUB_ERR_DIGEST_MISMATCH;
        }
    }

    /* Parse fetched manifest strictly */
    TriPiHubManifest mf;
    TriPiHubError perr = tripi_ollama_hub_parse_manifest_json(
        (const char *)(mc.buf ? mc.buf : (const uint8_t *)""), mc.len, &mf, err_buf, err_cap);
    uint64_t bytes_xfer = (uint64_t)mc.len;
    free(mc.buf);
    if (perr != TRIPI_HUB_OK) return perr;

    /* Bind local canonical model name */
    snprintf(mf.model, sizeof(mf.model), "%s", canon_model);

    /* Gate adapters BEFORE downloading any blobs! */
    if (mf.n_adapters > 0u && (!hub->cfg.enable_adapter_manifests || !hub->cfg.lora_registry)) {
        tripi_ollama_hub_manifest_free(&mf);
        hub_set_err(err_buf, err_cap,
                    "remote manifest contains adapters but S7 adapter support is disabled");
        return TRIPI_HUB_ERR_ADAPTER_DISABLED;
    }

    /* 5. Download all missing unique blobs under per-digest pull locking with quota-counted
     *    atomic staging + H7 SHA-256 verification. */
    char uniq[HUB_MAX_UNIQUE_BLOBS_PER_MANIFEST][TRIPI_HUB_DIGEST_BUF];
    size_t n_uniq = hub_manifest_unique_digests(&mf, uniq, HUB_MAX_UNIQUE_BLOBS_PER_MANIFEST);
    char repo[TRIPI_HUB_MAX_MODEL_NAME_LEN + 1u];
    snprintf(repo, sizeof(repo), "%s", canon_model);
    char *colon = strchr(repo, ':');
    if (colon) *colon = '\0';

    uint32_t blobs_dl = 0u, blobs_reused = 0u, blobs_resumed = 0u;
    for (size_t i = 0u; i < n_uniq; i++) {
        bool have_blob = false;
        TriPiHubError lerr = hub_pull_lock_acquire(hub, uniq[i], &have_blob, err_buf, err_cap);
        if (lerr != TRIPI_HUB_OK) {
            tripi_ollama_hub_manifest_free(&mf);
            return lerr;
        }
        if (have_blob) {
            blobs_reused++;
            continue;
        }

        char blob_url[TRIPI_HUB_MAX_URL_LEN];
        bool use_http_blob = (strncasecmp(manifest_url, "http://", 7u) == 0 &&
                              !hub->cfg.remote.require_https);
        const char *bscheme = use_http_blob ? "http" : "https";
        uint16_t def_bport = use_http_blob ? 80u : 443u;
        int bn = 0;
        if (validated_port == def_bport) {
            bn = snprintf(blob_url, sizeof(blob_url), "%s://%s/v2/%s/blobs/%s",
                          bscheme, validated_host, repo, uniq[i]);
        } else {
            bn = snprintf(blob_url, sizeof(blob_url), "%s://%s:%u/v2/%s/blobs/%s",
                          bscheme, validated_host, (unsigned)validated_port, repo, uniq[i]);
        }
        if (bn <= 0 || (size_t)bn >= sizeof(blob_url)) {
            hub_pull_lock_release(hub, uniq[i]);
            tripi_ollama_hub_manifest_free(&mf);
            hub_set_err(err_buf, err_cap, "blob URL overflow");
            return TRIPI_HUB_ERR_UNSAFE_URL;
        }

        bool was_resumed = false;
        TriPiHubError berr = hub_pull_one_blob(hub, principal, blob_url, uniq[i],
                                               &redirects, &bytes_xfer, &was_resumed,
                                               err_buf, err_cap);
        hub_pull_lock_release(hub, uniq[i]);
        if (berr != TRIPI_HUB_OK) {
            tripi_ollama_hub_manifest_free(&mf);
            return berr;
        }
        blobs_dl++;
        if (was_resumed) blobs_resumed++;
    }

    /* 6. Commit manifest atomically + update versioned catalog (with full rollback on failure). */
    pthread_mutex_lock(&hub->mutation_mu);
    uint64_t cat_ver = 0u;
    TriPiHubError cerr = hub_commit_manifest_upsert_locked_mut(
        hub, principal, &mf, NULL, &cat_ver, NULL, NULL, err_buf, err_cap);
    if (cerr == TRIPI_HUB_OK) {
        pthread_mutex_lock(&hub->mu);
        hub->total_pulls++;
        pthread_mutex_unlock(&hub->mu);
        if (out_res) {
            snprintf(out_res->model, sizeof(out_res->model), "%s", mf.model);
            snprintf(out_res->manifest_digest, sizeof(out_res->manifest_digest), "%s",
                     mf.manifest_digest);
            snprintf(out_res->model_digest, sizeof(out_res->model_digest), "%s",
                     mf.model_digest);
            out_res->catalog_version = cat_ver;
            out_res->blobs_downloaded = blobs_dl;
            out_res->blobs_reused = blobs_reused;
            out_res->blobs_resumed = blobs_resumed;
            out_res->redirects_followed = redirects;
            out_res->bytes_transferred = bytes_xfer;
        }
    }
    pthread_mutex_unlock(&hub->mutation_mu);
    tripi_ollama_hub_manifest_free(&mf);
    return cerr;
}

/* Streaming file reader for /api/push blob uploads (O(1) memory). */
typedef struct {
    int      fd;
    uint64_t bytes_read;
} HubFileReader;

static int hub_file_read_cb(uint8_t *buf, size_t cap, size_t *out_n, void *ctx) {
    HubFileReader *fr = (HubFileReader *)ctx;
    *out_n = 0u;
    if (cap == 0u) return 0;
    for (;;) {
        ssize_t r = read(fr->fd, buf, cap);
        if (r < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        *out_n = (size_t)r;
        fr->bytes_read += (uint64_t)r;
        return 0;
    }
}

static int hub_file_rewind_cb(void *ctx) {
    HubFileReader *fr = (HubFileReader *)ctx;
    if (!fr || fr->fd < 0) return -1;
    if (lseek(fr->fd, 0, SEEK_SET) != (off_t)0) return -1;
    fr->bytes_read = 0u;
    return 0;
}

typedef struct {
    const uint8_t *data;
    size_t         len;
    size_t         off;
} HubBufReader;

static int hub_buf_read_cb(uint8_t *buf, size_t cap, size_t *out_n, void *ctx) {
    HubBufReader *br = (HubBufReader *)ctx;
    size_t rem = br->len - br->off;
    size_t take = rem < cap ? rem : cap;
    if (take > 0u) {
        memcpy(buf, br->data + br->off, take);
        br->off += take;
    }
    *out_n = take;
    return 0;
}

static int hub_buf_rewind_cb(void *ctx) {
    HubBufReader *br = (HubBufReader *)ctx;
    if (!br) return -1;
    br->off = 0u;
    return 0;
}

TriPiHubError tripi_ollama_hub_push(TriPiOllamaHub *hub,
                                    const TriPiAuthPrincipal *principal,
                                    const TriPiHubPushRequest *req,
                                    TriPiHubPushResult *out_res,
                                    char *err_buf, size_t err_cap) {
    if (out_res) memset(out_res, 0, sizeof(*out_res));
    if (!hub || !req || !req->model || req->model[0] == '\0') {
        hub_set_err(err_buf, err_cap, "invalid /api/push arguments");
        return TRIPI_HUB_ERR_INVALID_ARG;
    }

    /* 1. Remote hub strictly OFF by default -> 503. */
    if (!hub->cfg.remote.enabled) {
        hub_set_err(err_buf, err_cap,
                    "remote model hub access is disabled by default (enable explicitly in config)");
        return TRIPI_HUB_ERR_REMOTE_DISABLED;
    }

    /* 2. Admin-only authentication/authorization check (401/403/503). */
    TriPiHubError aerr = hub_check_admin_principal(hub, principal, err_buf, err_cap);
    if (aerr != TRIPI_HUB_OK) return aerr;

    /* 3. Explicit publish permission checks (fail-closed 403!). */
    if (!hub->cfg.remote.allow_push) {
        hub_set_err(err_buf, err_cap,
                    "remote publishing (/api/push) is disabled by configuration");
        return TRIPI_HUB_ERR_PUSH_FORBIDDEN;
    }
    if (hub->cfg.remote.n_push_allowed_tenants > 0u) {
        bool tenant_ok = false;
        for (size_t i = 0u; i < hub->cfg.remote.n_push_allowed_tenants; i++) {
            if (strcmp(hub->cfg.remote.push_allowed_tenants[i], principal->tenant_id) == 0) {
                tenant_ok = true;
                break;
            }
        }
        if (!tenant_ok) {
            hub_set_err(err_buf, err_cap,
                        "tenant '%s' is not authorized to publish models to remote hubs",
                        principal->tenant_id);
            return TRIPI_HUB_ERR_PUSH_FORBIDDEN;
        }
    }

    char canon_model[TRIPI_HUB_MAX_MODEL_NAME_LEN + 1u];
    TriPiHubError nerr = tripi_ollama_hub_validate_model_name(
        req->model, strlen(req->model), canon_model, sizeof(canon_model), err_buf, err_cap);
    if (nerr != TRIPI_HUB_OK) return nerr;

    const char *reg_host = (req->registry_host && req->registry_host[0])
                         ? req->registry_host : hub->cfg.remote.default_registry;
    char probe_url[TRIPI_HUB_MAX_URL_LEN];
    if (req->base_url_opt && req->base_url_opt[0] != '\0') {
        snprintf(probe_url, sizeof(probe_url), "%s", req->base_url_opt);
    } else if (reg_host && reg_host[0] != '\0') {
        snprintf(probe_url, sizeof(probe_url), "https://%s/", reg_host);
    } else {
        hub_set_err(err_buf, err_cap, "no trusted registry_host provided for /api/push");
        return TRIPI_HUB_ERR_HOST_NOT_ALLOWED;
    }

    char target_host[TRIPI_HUB_MAX_HOST_LEN + 1u];
    uint16_t target_port = 443u;
    TriPiHubError uerr = tripi_ollama_hub_validate_remote_url(
        &hub->cfg.remote, probe_url, target_host, sizeof(target_host), &target_port,
        err_buf, err_cap);
    if (uerr != TRIPI_HUB_OK) return uerr;

    if (hub->cfg.remote.n_push_allowed_hosts > 0u &&
        !hub_host_in_list(hub->cfg.remote.push_allowed_hosts,
                          hub->cfg.remote.n_push_allowed_hosts,
                          target_host, target_port)) {
        hub_set_err(err_buf, err_cap, "host '%s:%u' is not permitted for publishing",
                    target_host, (unsigned)target_port);
        return TRIPI_HUB_ERR_PUSH_FORBIDDEN;
    }

    if (hub->cfg.remote.publish_authorize_fn) {
        if (hub->cfg.remote.publish_authorize_fn(principal, canon_model, target_host,
                                                 err_buf, err_cap,
                                                 hub->cfg.remote.publish_authorize_user) != 0) {
            if (err_buf && err_cap > 0u && err_buf[0] == '\0') {
                hub_set_err(err_buf, err_cap, "explicit publish authorization denied");
            }
            return TRIPI_HUB_ERR_PUSH_FORBIDDEN;
        }
    }

    /* 4. Snapshot local committed manifest & blob descriptors under hub->mu. */
    TriPiHubManifest mf;
    TriPiHubBlobInfo blob_infos[HUB_MAX_UNIQUE_BLOBS_PER_MANIFEST];
    size_t n_blobs = 0u;
    memset(&mf, 0, sizeof(mf));

    pthread_mutex_lock(&hub->mu);
    HubManifestSlot *ms = hub_find_manifest_locked(hub, canon_model);
    if (!ms) {
        pthread_mutex_unlock(&hub->mu);
        hub_set_err(err_buf, err_cap, "local model '%s' not found", canon_model);
        return TRIPI_HUB_ERR_NOT_FOUND;
    }
    if (hub_manifest_clone(&mf, &ms->manifest) != 0) {
        pthread_mutex_unlock(&hub->mu);
        return TRIPI_HUB_ERR_OOM;
    }
    char uniq[HUB_MAX_UNIQUE_BLOBS_PER_MANIFEST][TRIPI_HUB_DIGEST_BUF];
    size_t nu = hub_manifest_unique_digests(&mf, uniq, HUB_MAX_UNIQUE_BLOBS_PER_MANIFEST);
    for (size_t i = 0u; i < nu; i++) {
        HubBlobSlot *bs = hub_find_blob_locked(hub, uniq[i]);
        if (!bs) {
            pthread_mutex_unlock(&hub->mu);
            tripi_ollama_hub_manifest_free(&mf);
            hub_set_err(err_buf, err_cap, "local blob '%s' missing", uniq[i]);
            return TRIPI_HUB_ERR_BLOB_NOT_FOUND;
        }
        blob_infos[n_blobs++] = bs->info;
    }
    pthread_mutex_unlock(&hub->mu);

    char repo[TRIPI_HUB_MAX_MODEL_NAME_LEN + 1u];
    if (req->remote_repo_opt && req->remote_repo_opt[0] != '\0') {
        char validated_repo[TRIPI_HUB_MAX_MODEL_NAME_LEN + 1u];
        TriPiHubError rerr = tripi_ollama_hub_validate_model_name(
            req->remote_repo_opt, strlen(req->remote_repo_opt),
            validated_repo, sizeof(validated_repo), err_buf, err_cap);
        if (rerr != TRIPI_HUB_OK) {
            tripi_ollama_hub_manifest_free(&mf);
            return rerr;
        }
        snprintf(repo, sizeof(repo), "%s", validated_repo);
    } else {
        snprintf(repo, sizeof(repo), "%s", canon_model);
    }
    char *colon = strchr(repo, ':');
    if (colon) *colon = '\0';

    /* 5. HEAD-check and stream-upload missing blobs via TriPiHubTransportOps. */
    uint32_t pushed = 0u, skipped = 0u, redirects = 0u;
    uint64_t bytes_pushed = 0u;

    for (size_t i = 0u; i < n_blobs; i++) {
        char burl[TRIPI_HUB_MAX_URL_LEN];
        int bn = (target_port == 443u)
               ? snprintf(burl, sizeof(burl), "https://%s/v2/%s/blobs/%s",
                          target_host, repo, blob_infos[i].digest)
               : snprintf(burl, sizeof(burl), "https://%s:%u/v2/%s/blobs/%s",
                          target_host, (unsigned)target_port, repo, blob_infos[i].digest);
        if (bn <= 0 || (size_t)bn >= sizeof(burl)) {
            tripi_ollama_hub_manifest_free(&mf);
            return TRIPI_HUB_ERR_UNSAFE_URL;
        }

        TriPiHubTransportResp hresp;
        TriPiHubError herr = hub_execute_with_redirects(
            hub, TRIPI_HUB_HTTP_HEAD, burl, NULL, blob_infos[i].digest,
            false, 0u, 0u, NULL, NULL, NULL, NULL, NULL, NULL, &hresp, &redirects, err_buf, err_cap);
        if (herr != TRIPI_HUB_OK) {
            tripi_ollama_hub_manifest_free(&mf);
            return herr;
        }
        if (hresp.http_status == 200) {
            skipped++;
            continue;
        }
        if (hresp.http_status != 404) {
            tripi_ollama_hub_manifest_free(&mf);
            hub_set_err(err_buf, err_cap, "remote blob HEAD returned HTTP %d", hresp.http_status);
            return TRIPI_HUB_ERR_REMOTE_ERROR;
        }

        int bfd = open(blob_infos[i].path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
        if (bfd < 0) {
            tripi_ollama_hub_manifest_free(&mf);
            hub_set_err(err_buf, err_cap, "failed opening local blob '%s'", blob_infos[i].digest);
            return TRIPI_HUB_ERR_IO;
        }
        struct stat sb;
        uint64_t fsz = (fstat(bfd, &sb) == 0 && sb.st_size > 0) ? (uint64_t)sb.st_size : 0u;
        HubFileReader fr = { .fd = bfd, .bytes_read = 0u };
        TriPiHubTransportResp presp;
        TriPiHubError perr = hub_execute_with_redirects(
            hub, TRIPI_HUB_HTTP_PUT, burl, "application/octet-stream", blob_infos[i].digest,
            false, 0u, fsz, NULL, NULL, NULL, hub_file_read_cb, &fr, hub_file_rewind_cb,
            &presp, &redirects, err_buf, err_cap);
        (void)close(bfd);
        if (perr != TRIPI_HUB_OK) {
            tripi_ollama_hub_manifest_free(&mf);
            return perr;
        }
        if (presp.http_status != 200 && presp.http_status != 201 && presp.http_status != 202) {
            tripi_ollama_hub_manifest_free(&mf);
            hub_set_err(err_buf, err_cap, "remote blob PUT returned HTTP %d", presp.http_status);
            return TRIPI_HUB_ERR_REMOTE_ERROR;
        }
        pushed++;
        bytes_pushed += fr.bytes_read;
    }

    /* 6. Push canonical manifest JSON with pinned digest. */
    TriPiJsonBuf mjb;
    tripi_jb_init(&mjb, 1024u);
    hub_serialize_manifest_body(&mf, true, &mjb);
    char mhex[TRIPI_SHA256_HEX];
    tripi_sha256_bytes_hex(mjb.buf ? mjb.buf : "", mjb.len, mhex);
    char mdig[TRIPI_HUB_DIGEST_BUF];
    snprintf(mdig, sizeof(mdig), "sha256:%s", mhex);

    char murl[TRIPI_HUB_MAX_URL_LEN];
    int mn = (target_port == 443u)
           ? snprintf(murl, sizeof(murl), "https://%s/v2/%s/manifests/%s", target_host, repo, mdig)
           : snprintf(murl, sizeof(murl), "https://%s:%u/v2/%s/manifests/%s",
                      target_host, (unsigned)target_port, repo, mdig);
    if (mn <= 0 || (size_t)mn >= sizeof(murl)) {
        tripi_jb_free(&mjb);
        tripi_ollama_hub_manifest_free(&mf);
        return TRIPI_HUB_ERR_UNSAFE_URL;
    }

    HubBufReader br = { .data = (const uint8_t *)mjb.buf, .len = mjb.len, .off = 0u };
    TriPiHubTransportResp mresp;
    TriPiHubError merr = hub_execute_with_redirects(
        hub, TRIPI_HUB_HTTP_PUT, murl, "application/vnd.tripi.ollama.manifest.v1+json", mdig,
        false, 0u, (uint64_t)mjb.len, NULL, NULL, NULL, hub_buf_read_cb, &br, hub_buf_rewind_cb,
        &mresp, &redirects, err_buf, err_cap);
    uint64_t mlen = (uint64_t)mjb.len;
    tripi_jb_free(&mjb);
    if (merr != TRIPI_HUB_OK) {
        tripi_ollama_hub_manifest_free(&mf);
        return merr;
    }
    if (mresp.http_status != 200 && mresp.http_status != 201 && mresp.http_status != 202) {
        tripi_ollama_hub_manifest_free(&mf);
        hub_set_err(err_buf, err_cap, "remote manifest PUT returned HTTP %d", mresp.http_status);
        return TRIPI_HUB_ERR_REMOTE_ERROR;
    }
    bytes_pushed += mlen;

    pthread_mutex_lock(&hub->mu);
    hub->total_pushes++;
    pthread_mutex_unlock(&hub->mu);

    if (out_res) {
        snprintf(out_res->model, sizeof(out_res->model), "%s", canon_model);
        snprintf(out_res->manifest_digest, sizeof(out_res->manifest_digest), "%s", mdig);
        out_res->blobs_pushed = pushed;
        out_res->blobs_skipped = skipped;
        out_res->redirects_followed = redirects;
        out_res->bytes_pushed = bytes_pushed;
    }
    tripi_ollama_hub_manifest_free(&mf);
    return TRIPI_HUB_OK;
}

/* ============================================================================
 * HTTP Route Handlers (Defense-in-Depth H2 Auth + Ollama JSON Error Envelopes)
 * ============================================================================ */

static const char *hub_http_status_text(int st) {
    switch (st) {
        case 200: return "OK";
        case 201: return "Created";
        case 400: return "Bad Request";
        case 401: return "Unauthorized";
        case 403: return "Forbidden";
        case 404: return "Not Found";
        case 408: return "Request Timeout";
        case 409: return "Conflict";
        case 413: return "Payload Too Large";
        case 500: return "Internal Server Error";
        case 502: return "Bad Gateway";
        case 503: return "Service Unavailable";
        case 507: return "Insufficient Storage";
        default:  return "Error";
    }
}

static void hub_send_http_err(TriPiHttpConn *conn, bool is_head, TriPiHubError err,
                              const char *msg) {
    int st = tripi_ollama_hub_error_http_status(err);
    const char *st_txt = hub_http_status_text(st);
    const char *m = (msg && msg[0]) ? msg : tripi_ollama_hub_error_str(err);
    if (is_head) {
        (void)tripi_http_conn_send_text_ex(conn, st, st_txt, "application/json; charset=utf-8",
                                           NULL, NULL, 0u);
    } else {
        (void)tripi_http_conn_send_ollama_error(conn, st, st_txt, m);
    }
}

/* Defense-in-depth HTTP admin auth resolver (returns true + fills out_principal on ALLOW). */
static bool hub_http_verify_admin(const TriPiOllamaHub *hub,
                                  TriPiHttpConn *conn,
                                  const TriPiHttpReq *req,
                                  bool is_head,
                                  TriPiAuthPrincipal *out_principal) {
    memset(out_principal, 0, sizeof(*out_principal));
    if (!hub || !hub->cfg.auth) {
        hub_send_http_err(conn, is_head, TRIPI_HUB_ERR_DISABLED,
                          "model management endpoints require scoped --auth-config with --enable-admin");
        return false;
    }

    TriPiHttpAuthzDecision dec;
    memset(&dec, 0, sizeof(dec));
    if (tripi_auth_authorize_http(hub->cfg.auth, req, conn ? conn->matched_route : NULL,
                                  out_principal, &dec) != 0 ||
        dec.action != TRIPI_HTTP_AUTHZ_ALLOW) {
        int st = (dec.status >= 400 && dec.status <= 599) ? dec.status : 403;
        const char *m = (dec.message && dec.message[0]) ? dec.message : "admin authorization denied";
        if (is_head) {
            (void)tripi_http_conn_send_text_ex(conn, st, hub_http_status_text(st),
                                               "application/json; charset=utf-8", NULL, NULL, 0u);
        } else {
            (void)tripi_http_conn_send_ollama_error(conn, st, hub_http_status_text(st), m);
        }
        return false;
    }

    char err[192] = {0};
    TriPiHubError herr = hub_check_admin_principal(hub, out_principal, err, sizeof(err));
    if (herr != TRIPI_HUB_OK) {
        hub_send_http_err(conn, is_head, herr, err);
        return false;
    }
    return true;
}

static void handle_http_blob_head(TriPiHttpConn *conn, const TriPiHttpReq *req, void *user) {
    TriPiOllamaHub *hub = (TriPiOllamaHub *)user;
    TriPiAuthPrincipal princ;
    if (!hub_http_verify_admin(hub, conn, req, true, &princ)) return;

    char digest[TRIPI_HUB_DIGEST_BUF], hex[TRIPI_SHA256_HEX], err[256] = {0};
    TriPiHubError perr = tripi_ollama_hub_validate_blob_path(req->path, digest, hex, err, sizeof(err));
    if (perr != TRIPI_HUB_OK) {
        hub_send_http_err(conn, true, perr, err);
        return;
    }

    TriPiHubBlobInfo info;
    TriPiHubError rc = tripi_ollama_hub_blob_head(hub, &princ, digest, &info, err, sizeof(err));
    if (rc != TRIPI_HUB_OK) {
        hub_send_http_err(conn, true, rc, err);
        return;
    }

    char extra[256];
    snprintf(extra, sizeof(extra),
             "Docker-Content-Digest: %s\r\nX-TriPi-Blob-Size: %" PRIu64 "\r\n",
             info.digest, info.size_bytes);
    (void)tripi_http_conn_send_text_ex(conn, 200, "OK", "application/octet-stream",
                                       extra, NULL, 0u);
}

static void handle_http_blob_post(TriPiHttpConn *conn, const TriPiHttpReq *req, void *user) {
    TriPiOllamaHub *hub = (TriPiOllamaHub *)user;
    TriPiAuthPrincipal princ;
    if (!hub_http_verify_admin(hub, conn, req, false, &princ)) return;

    char digest[TRIPI_HUB_DIGEST_BUF], hex[TRIPI_SHA256_HEX], err[256] = {0};
    TriPiHubError perr = tripi_ollama_hub_validate_blob_path(req->path, digest, hex, err, sizeof(err));
    if (perr != TRIPI_HUB_OK) {
        hub_send_http_err(conn, false, perr, err);
        return;
    }

    TriPiOllamaBlobSession *bsess = NULL;
    TriPiHubError rc = tripi_ollama_hub_blob_begin(
        hub, &princ, digest, TRIPI_UPLOAD_FRAMING_FIXED,
        (uint64_t)req->body_len, true, 0u, &bsess, err, sizeof(err));
    if (rc != TRIPI_HUB_OK || !bsess) {
        hub_send_http_err(conn, false, rc, err);
        return;
    }

    if (req->body && req->body_len > 0u) {
        rc = tripi_ollama_hub_blob_write(bsess, req->body, req->body_len, err, sizeof(err));
        if (rc != TRIPI_HUB_OK) {
            tripi_ollama_hub_blob_abort(bsess);
            tripi_ollama_hub_blob_session_destroy(bsess);
            hub_send_http_err(conn, false, rc, err);
            return;
        }
    }

    TriPiHubBlobInfo info;
    rc = tripi_ollama_hub_blob_commit(bsess, &info, err, sizeof(err));
    tripi_ollama_hub_blob_session_destroy(bsess);
    if (rc != TRIPI_HUB_OK) {
        hub_send_http_err(conn, false, rc, err);
        return;
    }

    char extra[160];
    snprintf(extra, sizeof(extra), "Docker-Content-Digest: %s\r\n", info.digest);
    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 256u);
    tripi_jb_puts(&jb, "{\"digest\":");
    tripi_jb_cstr(&jb, info.digest);
    tripi_jb_printf(&jb, ",\"size\":%" PRIu64 ",\"deduplicated\":%s}",
                    info.size_bytes, info.deduplicated ? "true" : "false");
    (void)tripi_http_conn_send_json_ex(conn, 201, "Created", extra, jb.buf, jb.len);
    tripi_jb_free(&jb);
}

static void handle_http_create(TriPiHttpConn *conn, const TriPiHttpReq *req, void *user) {
    TriPiOllamaHub *hub = (TriPiOllamaHub *)user;
    TriPiAuthPrincipal princ;
    if (!hub_http_verify_admin(hub, conn, req, false, &princ)) return;

    char err[256] = {0};
    TriPiHubCreateResult res;
    TriPiHubError rc = tripi_ollama_hub_create_model_json(
        hub, &princ, req->body ? req->body : "", req->body_len, &res, err, sizeof(err));
    if (rc != TRIPI_HUB_OK) {
        hub_send_http_err(conn, false, rc, err);
        return;
    }

    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 320u);
    tripi_jb_puts(&jb, "{\"status\":\"success\",\"model\":");
    tripi_jb_cstr(&jb, res.model);
    tripi_jb_puts(&jb, ",\"digest\":");
    tripi_jb_cstr(&jb, res.manifest_digest);
    tripi_jb_printf(&jb, ",\"catalog_version\":%" PRIu64 ",\"blobs_referenced\":%" PRIu32
                    ",\"adapters_registered\":%" PRIu32 "}",
                    res.catalog_version, res.blobs_referenced, res.adapters_registered);
    (void)tripi_http_conn_send_json(conn, 200, "OK", jb.buf, jb.len);
    tripi_jb_free(&jb);
}

static void handle_http_copy(TriPiHttpConn *conn, const TriPiHttpReq *req, void *user) {
    TriPiOllamaHub *hub = (TriPiOllamaHub *)user;
    TriPiAuthPrincipal princ;
    if (!hub_http_verify_admin(hub, conn, req, false, &princ)) return;

    char err[256] = {0};
    TriPiJson *root = tripi_strict_cfg_parse(req->body ? req->body : "", req->body_len,
                                             64u * 1024u, err, sizeof(err));
    if (!root || root->type != TRIPI_JSON_OBJECT) {
        tripi_json_free(root);
        hub_send_http_err(conn, false, TRIPI_HUB_ERR_INVALID_ARG,
                          err[0] ? err : "invalid JSON body for /api/copy");
        return;
    }
    static const char *const kCopyKeys[] = { "source", "destination" };
    if (tripi_strict_cfg_check_allowed_keys(root, kCopyKeys, 2u, err, sizeof(err)) != 0) {
        tripi_json_free(root);
        hub_send_http_err(conn, false, TRIPI_HUB_ERR_INVALID_ARG, err);
        return;
    }
    const char *src = NULL, *dst = NULL;
    size_t slen = 0u, dlen = 0u;
    if (tripi_strict_cfg_as_str(tripi_json_get(root, "source"), 1u, TRIPI_HUB_MAX_MODEL_NAME_LEN,
                                &src, &slen, err, sizeof(err)) != 0 ||
        tripi_strict_cfg_as_str(tripi_json_get(root, "destination"), 1u, TRIPI_HUB_MAX_MODEL_NAME_LEN,
                                &dst, &dlen, err, sizeof(err)) != 0) {
        tripi_json_free(root);
        hub_send_http_err(conn, false, TRIPI_HUB_ERR_INVALID_ARG, err);
        return;
    }

    TriPiHubCopyResult res;
    TriPiHubError rc = tripi_ollama_hub_copy_model(hub, &princ, src, dst, &res, err, sizeof(err));
    tripi_json_free(root);
    if (rc != TRIPI_HUB_OK) {
        hub_send_http_err(conn, false, rc, err);
        return;
    }

    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 256u);
    tripi_jb_puts(&jb, "{\"status\":\"success\",\"source\":");
    tripi_jb_cstr(&jb, res.source);
    tripi_jb_puts(&jb, ",\"destination\":");
    tripi_jb_cstr(&jb, res.destination);
    tripi_jb_printf(&jb, ",\"catalog_version\":%" PRIu64 "}", res.catalog_version);
    (void)tripi_http_conn_send_json(conn, 200, "OK", jb.buf, jb.len);
    tripi_jb_free(&jb);
}

static void handle_http_delete(TriPiHttpConn *conn, const TriPiHttpReq *req, void *user) {
    TriPiOllamaHub *hub = (TriPiOllamaHub *)user;
    TriPiAuthPrincipal princ;
    if (!hub_http_verify_admin(hub, conn, req, false, &princ)) return;

    char err[256] = {0};
    TriPiJson *root = tripi_strict_cfg_parse(req->body ? req->body : "", req->body_len,
                                             64u * 1024u, err, sizeof(err));
    if (!root || root->type != TRIPI_JSON_OBJECT) {
        tripi_json_free(root);
        hub_send_http_err(conn, false, TRIPI_HUB_ERR_INVALID_ARG,
                          err[0] ? err : "invalid JSON body for /api/delete");
        return;
    }
    static const char *const kDelKeys[] = { "model", "name" };
    if (tripi_strict_cfg_check_allowed_keys(root, kDelKeys, 2u, err, sizeof(err)) != 0) {
        tripi_json_free(root);
        hub_send_http_err(conn, false, TRIPI_HUB_ERR_INVALID_ARG, err);
        return;
    }
    const TriPiJson *jm = tripi_json_get(root, "model");
    const TriPiJson *jn = tripi_json_get(root, "name");
    const char *mstr = NULL;
    size_t mlen = 0u;
    if (jm && jm->type != TRIPI_JSON_NULL) {
        if (tripi_strict_cfg_as_str(jm, 1u, TRIPI_HUB_MAX_MODEL_NAME_LEN,
                                    &mstr, &mlen, err, sizeof(err)) != 0) {
            tripi_json_free(root);
            hub_send_http_err(conn, false, TRIPI_HUB_ERR_INVALID_ARG, err);
            return;
        }
    }
    if (jn && jn->type != TRIPI_JSON_NULL) {
        const char *ns = NULL;
        size_t nlen = 0u;
        if (tripi_strict_cfg_as_str(jn, 1u, TRIPI_HUB_MAX_MODEL_NAME_LEN,
                                    &ns, &nlen, err, sizeof(err)) != 0) {
            tripi_json_free(root);
            hub_send_http_err(conn, false, TRIPI_HUB_ERR_INVALID_ARG, err);
            return;
        }
        if (mstr && (mlen != nlen || memcmp(mstr, ns, nlen) != 0)) {
            tripi_json_free(root);
            hub_send_http_err(conn, false, TRIPI_HUB_ERR_INVALID_ARG,
                              "conflicting 'model' and 'name' in /api/delete");
            return;
        }
        mstr = ns;
    }
    if (!mstr) {
        tripi_json_free(root);
        hub_send_http_err(conn, false, TRIPI_HUB_ERR_INVALID_ARG,
                          "missing 'model' field in /api/delete");
        return;
    }

    TriPiHubDeleteResult res;
    TriPiHubError rc = tripi_ollama_hub_delete_model(hub, &princ, mstr, &res, err, sizeof(err));
    tripi_json_free(root);
    if (rc != TRIPI_HUB_OK) {
        hub_send_http_err(conn, false, rc, err);
        return;
    }

    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 256u);
    tripi_jb_puts(&jb, "{\"status\":\"success\",\"model\":");
    tripi_jb_cstr(&jb, res.model);
    tripi_jb_printf(&jb, ",\"catalog_version\":%" PRIu64 ",\"blobs_reclaimed\":%" PRIu32
                    ",\"blobs_preserved\":%" PRIu32 ",\"bytes_reclaimed\":%" PRIu64 "}",
                    res.catalog_version, res.blobs_reclaimed,
                    res.blobs_preserved, res.bytes_reclaimed);
    (void)tripi_http_conn_send_json(conn, 200, "OK", jb.buf, jb.len);
    tripi_jb_free(&jb);
}

static void handle_http_pull(TriPiHttpConn *conn, const TriPiHttpReq *req, void *user) {
    TriPiOllamaHub *hub = (TriPiOllamaHub *)user;
    TriPiAuthPrincipal princ;
    if (!hub_http_verify_admin(hub, conn, req, false, &princ)) return;

    if (!hub->cfg.remote.enabled) {
        hub_send_http_err(conn, false, TRIPI_HUB_ERR_REMOTE_DISABLED,
                          "remote model hub access is disabled by default");
        return;
    }

    char err[256] = {0};
    TriPiJson *root = tripi_strict_cfg_parse(req->body ? req->body : "", req->body_len,
                                             64u * 1024u, err, sizeof(err));
    if (!root || root->type != TRIPI_JSON_OBJECT) {
        tripi_json_free(root);
        hub_send_http_err(conn, false, TRIPI_HUB_ERR_INVALID_ARG,
                          err[0] ? err : "invalid JSON body for /api/pull");
        return;
    }
    static const char *const kPullKeys[] = {
        "model", "name", "registry", "digest", "revision", "manifest_url", "stream"
    };
    if (tripi_strict_cfg_check_allowed_keys(root, kPullKeys,
            sizeof(kPullKeys) / sizeof(kPullKeys[0]), err, sizeof(err)) != 0) {
        tripi_json_free(root);
        hub_send_http_err(conn, false, TRIPI_HUB_ERR_INVALID_ARG, err);
        return;
    }

    const char *mstr = NULL, *reg = NULL, *dig = NULL, *murl = NULL;
    size_t slen = 0u;
    const TriPiJson *jm = tripi_json_get(root, "model");
    const TriPiJson *jn = tripi_json_get(root, "name");
    if (jm && jm->type != TRIPI_JSON_NULL) {
        if (tripi_strict_cfg_as_str(jm, 1u, 256u, &mstr, &slen, err, sizeof(err)) != 0) {
            tripi_json_free(root);
            hub_send_http_err(conn, false, TRIPI_HUB_ERR_INVALID_ARG, err);
            return;
        }
    }
    if (jn && jn->type != TRIPI_JSON_NULL) {
        const char *ns = NULL;
        size_t nlen = 0u;
        if (tripi_strict_cfg_as_str(jn, 1u, 256u, &ns, &nlen, err, sizeof(err)) != 0) {
            tripi_json_free(root);
            hub_send_http_err(conn, false, TRIPI_HUB_ERR_INVALID_ARG, err);
            return;
        }
        if (mstr && strcmp(mstr, ns) != 0) {
            tripi_json_free(root);
            hub_send_http_err(conn, false, TRIPI_HUB_ERR_INVALID_ARG, "conflicting 'model' and 'name'");
            return;
        }
        mstr = ns;
    }
    const TriPiJson *jreg = tripi_json_get(root, "registry");
    if (jreg && jreg->type != TRIPI_JSON_NULL &&
        tripi_strict_cfg_as_str(jreg, 1u, TRIPI_HUB_MAX_HOST_LEN, &reg, &slen, err, sizeof(err)) != 0) {
        tripi_json_free(root);
        hub_send_http_err(conn, false, TRIPI_HUB_ERR_INVALID_ARG, err);
        return;
    }
    const TriPiJson *jdig = tripi_json_get(root, "digest");
    const TriPiJson *jrev = tripi_json_get(root, "revision");
    if (jdig && jdig->type != TRIPI_JSON_NULL &&
        tripi_strict_cfg_as_str(jdig, 1u, 128u, &dig, &slen, err, sizeof(err)) != 0) {
        tripi_json_free(root);
        hub_send_http_err(conn, false, TRIPI_HUB_ERR_INVALID_ARG, err);
        return;
    }
    if (jrev && jrev->type != TRIPI_JSON_NULL) {
        const char *rs = NULL;
        if (tripi_strict_cfg_as_str(jrev, 1u, 128u, &rs, &slen, err, sizeof(err)) != 0) {
            tripi_json_free(root);
            hub_send_http_err(conn, false, TRIPI_HUB_ERR_INVALID_ARG, err);
            return;
        }
        if (dig && strcmp(dig, rs) != 0) {
            tripi_json_free(root);
            hub_send_http_err(conn, false, TRIPI_HUB_ERR_INVALID_ARG, "conflicting 'digest' and 'revision'");
            return;
        }
        dig = rs;
    }
    const TriPiJson *jmurl = tripi_json_get(root, "manifest_url");
    if (jmurl && jmurl->type != TRIPI_JSON_NULL &&
        tripi_strict_cfg_as_str(jmurl, 1u, TRIPI_HUB_MAX_URL_LEN - 1u, &murl, &slen, err, sizeof(err)) != 0) {
        tripi_json_free(root);
        hub_send_http_err(conn, false, TRIPI_HUB_ERR_INVALID_ARG, err);
        return;
    }
    const TriPiJson *jst = tripi_json_get(root, "stream");
    bool stream_dummy = false;
    if (jst && jst->type != TRIPI_JSON_NULL &&
        tripi_strict_cfg_as_bool(jst, &stream_dummy, err, sizeof(err)) != 0) {
        tripi_json_free(root);
        hub_send_http_err(conn, false, TRIPI_HUB_ERR_INVALID_ARG, err);
        return;
    }

    TriPiHubPullRequest preq;
    memset(&preq, 0, sizeof(preq));
    preq.model            = mstr;
    preq.registry_host    = reg;
    preq.pinned_digest    = dig;
    preq.manifest_url_opt = murl;

    TriPiHubPullResult res;
    TriPiHubError rc = tripi_ollama_hub_pull(hub, &princ, &preq, &res, err, sizeof(err));
    tripi_json_free(root);
    if (rc != TRIPI_HUB_OK) {
        hub_send_http_err(conn, false, rc, err);
        return;
    }

    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 320u);
    tripi_jb_puts(&jb, "{\"status\":\"success\",\"model\":");
    tripi_jb_cstr(&jb, res.model);
    tripi_jb_puts(&jb, ",\"digest\":");
    tripi_jb_cstr(&jb, res.manifest_digest);
    tripi_jb_printf(&jb, ",\"catalog_version\":%" PRIu64 ",\"blobs_downloaded\":%" PRIu32
                    ",\"blobs_reused\":%" PRIu32 ",\"blobs_resumed\":%" PRIu32 "}",
                    res.catalog_version, res.blobs_downloaded, res.blobs_reused, res.blobs_resumed);
    (void)tripi_http_conn_send_json(conn, 200, "OK", jb.buf, jb.len);
    tripi_jb_free(&jb);
}

static void handle_http_push(TriPiHttpConn *conn, const TriPiHttpReq *req, void *user) {
    TriPiOllamaHub *hub = (TriPiOllamaHub *)user;
    TriPiAuthPrincipal princ;
    if (!hub_http_verify_admin(hub, conn, req, false, &princ)) return;

    if (!hub->cfg.remote.enabled) {
        hub_send_http_err(conn, false, TRIPI_HUB_ERR_REMOTE_DISABLED,
                          "remote model hub access is disabled by default");
        return;
    }

    char err[256] = {0};
    TriPiJson *root = tripi_strict_cfg_parse(req->body ? req->body : "", req->body_len,
                                             64u * 1024u, err, sizeof(err));
    if (!root || root->type != TRIPI_JSON_OBJECT) {
        tripi_json_free(root);
        hub_send_http_err(conn, false, TRIPI_HUB_ERR_INVALID_ARG,
                          err[0] ? err : "invalid JSON body for /api/push");
        return;
    }
    static const char *const kPushKeys[] = {
        "model", "name", "registry", "remote_repo", "base_url", "stream"
    };
    if (tripi_strict_cfg_check_allowed_keys(root, kPushKeys,
            sizeof(kPushKeys) / sizeof(kPushKeys[0]), err, sizeof(err)) != 0) {
        tripi_json_free(root);
        hub_send_http_err(conn, false, TRIPI_HUB_ERR_INVALID_ARG, err);
        return;
    }

    const char *mstr = NULL, *reg = NULL, *rrepo = NULL, *burl = NULL;
    size_t slen = 0u;
    const TriPiJson *jm = tripi_json_get(root, "model");
    const TriPiJson *jn = tripi_json_get(root, "name");
    if (jm && jm->type != TRIPI_JSON_NULL) {
        if (tripi_strict_cfg_as_str(jm, 1u, TRIPI_HUB_MAX_MODEL_NAME_LEN, &mstr, &slen, err, sizeof(err)) != 0) {
            tripi_json_free(root);
            hub_send_http_err(conn, false, TRIPI_HUB_ERR_INVALID_ARG, err);
            return;
        }
    }
    if (jn && jn->type != TRIPI_JSON_NULL) {
        const char *ns = NULL;
        if (tripi_strict_cfg_as_str(jn, 1u, TRIPI_HUB_MAX_MODEL_NAME_LEN, &ns, &slen, err, sizeof(err)) != 0) {
            tripi_json_free(root);
            hub_send_http_err(conn, false, TRIPI_HUB_ERR_INVALID_ARG, err);
            return;
        }
        if (mstr && strcmp(mstr, ns) != 0) {
            tripi_json_free(root);
            hub_send_http_err(conn, false, TRIPI_HUB_ERR_INVALID_ARG, "conflicting 'model' and 'name'");
            return;
        }
        mstr = ns;
    }
    const TriPiJson *jreg = tripi_json_get(root, "registry");
    if (jreg && jreg->type != TRIPI_JSON_NULL &&
        tripi_strict_cfg_as_str(jreg, 1u, TRIPI_HUB_MAX_HOST_LEN, &reg, &slen, err, sizeof(err)) != 0) {
        tripi_json_free(root);
        hub_send_http_err(conn, false, TRIPI_HUB_ERR_INVALID_ARG, err);
        return;
    }
    const TriPiJson *jrr = tripi_json_get(root, "remote_repo");
    if (jrr && jrr->type != TRIPI_JSON_NULL &&
        tripi_strict_cfg_as_str(jrr, 1u, TRIPI_HUB_MAX_MODEL_NAME_LEN, &rrepo, &slen, err, sizeof(err)) != 0) {
        tripi_json_free(root);
        hub_send_http_err(conn, false, TRIPI_HUB_ERR_INVALID_ARG, err);
        return;
    }
    const TriPiJson *jbu = tripi_json_get(root, "base_url");
    if (jbu && jbu->type != TRIPI_JSON_NULL &&
        tripi_strict_cfg_as_str(jbu, 1u, TRIPI_HUB_MAX_URL_LEN - 1u, &burl, &slen, err, sizeof(err)) != 0) {
        tripi_json_free(root);
        hub_send_http_err(conn, false, TRIPI_HUB_ERR_INVALID_ARG, err);
        return;
    }
    const TriPiJson *jst = tripi_json_get(root, "stream");
    bool stream_dummy = false;
    if (jst && jst->type != TRIPI_JSON_NULL &&
        tripi_strict_cfg_as_bool(jst, &stream_dummy, err, sizeof(err)) != 0) {
        tripi_json_free(root);
        hub_send_http_err(conn, false, TRIPI_HUB_ERR_INVALID_ARG, err);
        return;
    }

    TriPiHubPushRequest preq;
    memset(&preq, 0, sizeof(preq));
    preq.model           = mstr;
    preq.registry_host   = reg;
    preq.remote_repo_opt = rrepo;
    preq.base_url_opt    = burl;

    TriPiHubPushResult res;
    TriPiHubError rc = tripi_ollama_hub_push(hub, &princ, &preq, &res, err, sizeof(err));
    tripi_json_free(root);
    if (rc != TRIPI_HUB_OK) {
        hub_send_http_err(conn, false, rc, err);
        return;
    }

    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 320u);
    tripi_jb_puts(&jb, "{\"status\":\"success\",\"model\":");
    tripi_jb_cstr(&jb, res.model);
    tripi_jb_puts(&jb, ",\"digest\":");
    tripi_jb_cstr(&jb, res.manifest_digest);
    tripi_jb_printf(&jb, ",\"blobs_pushed\":%" PRIu32 ",\"blobs_skipped\":%" PRIu32
                    ",\"bytes_pushed\":%" PRIu64 "}",
                    res.blobs_pushed, res.blobs_skipped, res.bytes_pushed);
    (void)tripi_http_conn_send_json(conn, 200, "OK", jb.buf, jb.len);
    tripi_jb_free(&jb);
}

int tripi_ollama_hub_register_routes(TriPiHttpRouter *router, TriPiOllamaHub *hub) {
    if (!router || !hub) return -1;
    const uint32_t flags = TRIPI_HTTP_ROUTE_ADMIN | TRIPI_HTTP_ROUTE_CONTROL;
    if (tripi_http_router_add_conn(router, "HEAD",   "/api/blobs/", true,  flags, handle_http_blob_head, hub) != 0) return -1;
    if (tripi_http_router_add_conn(router, "POST",   "/api/blobs/", true,  flags, handle_http_blob_post, hub) != 0) return -1;
    if (tripi_http_router_add_conn(router, "POST",   "/api/create", false, flags, handle_http_create,    hub) != 0) return -1;
    if (tripi_http_router_add_conn(router, "POST",   "/api/copy",   false, flags, handle_http_copy,      hub) != 0) return -1;
    if (tripi_http_router_add_conn(router, "DELETE", "/api/delete", false, flags, handle_http_delete,    hub) != 0) return -1;
    if (tripi_http_router_add_conn(router, "POST",   "/api/pull",   false, flags, handle_http_pull,      hub) != 0) return -1;
    if (tripi_http_router_add_conn(router, "POST",   "/api/push",   false, flags, handle_http_push,      hub) != 0) return -1;
    return 0;
}
