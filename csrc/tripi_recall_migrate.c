/*
 * tripi_recall_migrate.c - Versioned Recall Vector Identity & Atomic Side-by-Side Migration (V5).
 *
 * Links ONLY tripi_json.c and tripi_hash.c (ZERO libtripi_engine.so or tripi_recall_plan.c linkage).
 */
#define _GNU_SOURCE

#include "tripi_recall_migrate.h"
#include "tripi_json.h"

#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

#define TRV_MAGIC_0 'T'
#define TRV_MAGIC_1 'R'
#define TRV_MAGIC_2 'V'
#define TRV_MAGIC_3 '1'
#define TRV_SCHEMA_VERSION 1u
#define TRV_HEADER_BYTES   (4u + 5u * 4u + 36u + 64u + 128u) /* 252 bytes */
#define TRV_MAX_FILE_BYTES (256u * 1024u * 1024u)
#define MIG_MAX_JSON_BYTES (4u * 1024u * 1024u)

static atomic_uint_fast64_t g_mig_tmp_seq = 1u;

/* ============================================================================
 * Internal Error, Hex, Scope & Little-Endian Serialization Helpers
 * ============================================================================ */
static void mig_set_err(char *buf, size_t cap, const char *fmt, ...) {
    if (!buf || cap == 0u) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, cap, fmt, ap);
    va_end(ap);
}

static bool mig_is_sha256_hex(const char *s) {
    if (!s) return false;
    for (size_t i = 0; i < 64u; i++) {
        unsigned char c = (unsigned char)s[i];
        bool ok = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
        if (!ok) return false;
    }
    return (s[64] == '\0');
}

/* Exact R2 scope validation & key derivation matching csrc/tripi_recall_plan.c */
static bool mig_scope_alnum(unsigned char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9');
}

static bool mig_scope_id_valid(const char *s, size_t max_len) {
    if (!s) return false;
    size_t len = strnlen(s, max_len + 1u);
    if (len == 0u || len > max_len) return false;
    if (!mig_scope_alnum((unsigned char)s[0])) return false;
    for (size_t i = 0; i < len; i++) {
        unsigned char c = (unsigned char)s[i];
        if (!(mig_scope_alnum(c) || c == '_' || c == '-' || c == '.')) return false;
        if (i + 1u < len && s[i] == '.' && s[i + 1u] == '.') return false;
    }
    return true;
}

static bool mig_ci_has_ep_prefix(const char *s) {
    if (!s) return false;
    return (tolower((unsigned char)s[0]) == 'e' &&
            tolower((unsigned char)s[1]) == 'p' &&
            s[2] == ':' && s[3] == ':');
}

static bool mig_doc_id_has_reserved_ep(const char *doc_id) {
    if (!doc_id || !doc_id[0]) return false;
    const char *p = doc_id;
    while (*p) {
        if (isspace((unsigned char)*p) || *p == '/' || *p == '\\') {
            p++;
        } else if (p[0] == '.' && (p[1] == '/' || p[1] == '\\')) {
            p += 2;
        } else {
            break;
        }
    }
    if (mig_ci_has_ep_prefix(p)) return true;
    if (strncasecmp(p, "tool:", 5u) == 0 && mig_ci_has_ep_prefix(p + 5u)) return true;
    for (const char *q = doc_id; *q; q++) {
        if (*q == '/' || *q == '\\') {
            const char *seg = q + 1;
            while (*seg && isspace((unsigned char)*seg)) seg++;
            if (mig_ci_has_ep_prefix(seg)) return true;
        } else if (q[0] == ':' && q[1] == ':') {
            if (mig_ci_has_ep_prefix(q + 2)) return true;
        }
    }
    return false;
}

static bool mig_scope_validate(const TriPiRecallScope *scope) {
    if (!scope) return false;
    switch (scope->mode) {
        case TRIPI_RECALL_SCOPE_REPO:
            return (scope->tenant_id[0] == '\0' && scope->conv_id[0] == '\0');
        case TRIPI_RECALL_SCOPE_TENANT:
            return (mig_scope_id_valid(scope->tenant_id, TRIPI_RECALL_TENANT_MAX_LEN) &&
                    scope->conv_id[0] == '\0');
        case TRIPI_RECALL_SCOPE_CONVERSATION:
            return (mig_scope_id_valid(scope->tenant_id, TRIPI_RECALL_TENANT_MAX_LEN) &&
                    mig_scope_id_valid(scope->conv_id, TRIPI_RECALL_CONV_MAX_LEN));
        default:
            return false;
    }
}

static bool mig_scope_is_private(const TriPiRecallScope *scope) {
    return (scope != NULL &&
            (scope->mode == TRIPI_RECALL_SCOPE_TENANT ||
             scope->mode == TRIPI_RECALL_SCOPE_CONVERSATION));
}

static int mig_scope_derive_key(const TriPiRecallScope *scope,
                                char out_key[TRIPI_RECALL_SCOPE_KEY_LEN]) {
    if (!out_key) return -1;
    out_key[0] = '\0';
    if (!mig_scope_validate(scope)) return -1;

    char canon[320];
    size_t pos = 0u;
    if (scope->mode == TRIPI_RECALL_SCOPE_REPO) {
        static const char kRepoTag[] = "tripi:recall:v1:repo";
        memcpy(canon, kRepoTag, sizeof(kRepoTag) - 1u);
        pos = sizeof(kRepoTag) - 1u;
    } else if (scope->mode == TRIPI_RECALL_SCOPE_TENANT) {
        static const char kTenTag[] = "tripi:recall:v1:tenant";
        size_t tlen = strlen(scope->tenant_id);
        memcpy(canon + pos, kTenTag, sizeof(kTenTag));
        pos += sizeof(kTenTag);
        memcpy(canon + pos, scope->tenant_id, tlen);
        pos += tlen;
    } else {
        static const char kConvTag[] = "tripi:recall:v1:conv";
        size_t tlen = strlen(scope->tenant_id);
        size_t clen = strlen(scope->conv_id);
        memcpy(canon + pos, kConvTag, sizeof(kConvTag));
        pos += sizeof(kConvTag);
        memcpy(canon + pos, scope->tenant_id, tlen + 1u);
        pos += tlen + 1u;
        memcpy(canon + pos, scope->conv_id, clen);
        pos += clen;
    }

    char sha[TRIPI_SHA256_HEX];
    tripi_sha256_bytes_hex(canon, pos, sha);
    memcpy(out_key, sha, TRIPI_RECALL_SCOPE_KEY_LEN - 1u);
    out_key[TRIPI_RECALL_SCOPE_KEY_LEN - 1u] = '\0';
    return 0;
}

static void put_u32_le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static uint32_t get_u32_le(const uint8_t *p) {
    return (uint32_t)p[0] |
           ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

static void put_u64_le(uint8_t *p, uint64_t v) {
    put_u32_le(p, (uint32_t)(v & 0xFFFFFFFFULL));
    put_u32_le(p + 4, (uint32_t)((v >> 32) & 0xFFFFFFFFULL));
}

static uint64_t get_u64_le(const uint8_t *p) {
    return (uint64_t)get_u32_le(p) | ((uint64_t)get_u32_le(p + 4) << 32);
}

static void put_f32_le(uint8_t *p, float v) {
    uint32_t u = 0u;
    memcpy(&u, &v, sizeof(u));
    put_u32_le(p, u);
}

static float get_f32_le(const uint8_t *p) {
    uint32_t u = get_u32_le(p);
    float v = 0.0f;
    memcpy(&v, &u, sizeof(v));
    return v;
}

/* ============================================================================
 * Atomic POSIX Filesystem Helpers (fsync + rename, Bounded Single-FD Read)
 * ============================================================================ */
static int mig_path_join(char *dst, size_t dst_cap, const char *a, const char *b) {
    if (!dst || dst_cap == 0u || !a || !b) return -1;
    size_t la = strlen(a);
    size_t lb = strlen(b);
    if (la + 1u + lb + 1u > dst_cap) return -1;
    memcpy(dst, a, la);
    dst[la] = '/';
    memcpy(dst + la + 1u, b, lb);
    dst[la + 1u + lb] = '\0';
    return 0;
}

static void fsync_dir_path(const char *dir_path) {
    if (!dir_path || !dir_path[0]) return;
    int dfd = open(dir_path, O_RDONLY | O_DIRECTORY);
    if (dfd >= 0) {
        (void)fsync(dfd);
        close(dfd);
    }
}

static void fsync_parent_of(const char *file_path) {
    if (!file_path) return;
    const char *slash = strrchr(file_path, '/');
    if (!slash) {
        fsync_dir_path(".");
        return;
    }
    if (slash == file_path) {
        fsync_dir_path("/");
        return;
    }
    size_t plen = (size_t)(slash - file_path);
    if (plen >= 1024u) return;
    char pdir[1024];
    memcpy(pdir, file_path, plen);
    pdir[plen] = '\0';
    fsync_dir_path(pdir);
}

static int mkdir_p(const char *path) {
    if (!path || !path[0]) return -1;
    char tmp[1024];
    size_t len = strlen(path);
    if (len >= sizeof(tmp)) return -1;
    memcpy(tmp, path, len + 1u);
    while (len > 1u && tmp[len - 1u] == '/') tmp[--len] = '\0';

    for (size_t i = 1; i < len; i++) {
        if (tmp[i] == '/') {
            tmp[i] = '\0';
            if (mkdir(tmp, 0755) != 0 && errno != EEXIST) return -1;
            tmp[i] = '/';
        }
    }
    if (mkdir(tmp, 0755) != 0 && errno != EEXIST) return -1;
    return 0;
}

static void rm_rf_dir(const char *path) {
    if (!path || !path[0]) return;
    struct stat st;
    if (lstat(path, &st) != 0) return;
    if (!S_ISDIR(st.st_mode)) {
        (void)unlink(path);
        return;
    }
    DIR *d = opendir(path);
    if (!d) return;
    struct dirent *de;
    while ((de = readdir(d)) != NULL) {
        if (strcmp(de->d_name, ".") == 0 || strcmp(de->d_name, "..") == 0) continue;
        char child[1280];
        int n = snprintf(child, sizeof(child), "%s/%s", path, de->d_name);
        if (n > 0 && (size_t)n < sizeof(child)) {
            rm_rf_dir(child);
        }
    }
    closedir(d);
    (void)rmdir(path);
}

static int atomic_write_file(const char *path, const void *data, size_t len,
                             char *err_buf, size_t err_cap) {
    if (!path || !path[0] || (!data && len > 0u)) {
        mig_set_err(err_buf, err_cap, "invalid atomic_write_file args");
        return -1;
    }
    uint64_t seq = atomic_fetch_add_explicit(&g_mig_tmp_seq, 1u, memory_order_relaxed);
    char tmp_path[1280];
    int n = snprintf(tmp_path, sizeof(tmp_path), "%s.tmp.%ld.%llu",
                     path, (long)getpid(), (unsigned long long)seq);
    if (n <= 0 || (size_t)n >= sizeof(tmp_path)) {
        mig_set_err(err_buf, err_cap, "path too long for atomic temp write");
        return -1;
    }

    int fd = open(tmp_path, O_WRONLY | O_CREAT | O_EXCL, 0644);
    if (fd < 0) {
        mig_set_err(err_buf, err_cap, "open(%s) failed: %s", tmp_path, strerror(errno));
        return -1;
    }

    const uint8_t *p = (const uint8_t *)data;
    size_t rem = len;
    while (rem > 0u) {
        ssize_t w = write(fd, p, rem);
        if (w < 0) {
            if (errno == EINTR) continue;
            int sv = errno;
            close(fd);
            (void)unlink(tmp_path);
            mig_set_err(err_buf, err_cap, "write(%s) failed: %s", tmp_path, strerror(sv));
            return -1;
        }
        p   += (size_t)w;
        rem -= (size_t)w;
    }

    if (fsync(fd) != 0) {
        int sv = errno;
        close(fd);
        (void)unlink(tmp_path);
        mig_set_err(err_buf, err_cap, "fsync(%s) failed: %s", tmp_path, strerror(sv));
        return -1;
    }
    if (close(fd) != 0) {
        int sv = errno;
        (void)unlink(tmp_path);
        mig_set_err(err_buf, err_cap, "close(%s) failed: %s", tmp_path, strerror(sv));
        return -1;
    }

    if (rename(tmp_path, path) != 0) {
        int sv = errno;
        (void)unlink(tmp_path);
        mig_set_err(err_buf, err_cap, "rename(%s -> %s) failed: %s",
                    tmp_path, path, strerror(sv));
        return -1;
    }
    fsync_parent_of(path);
    return 0;
}

/* Single-FD atomic snapshot read (safe across concurrent POSIX rename swaps). */
static int read_file_bounded(const char *path, size_t max_bytes,
                             uint8_t **out_buf, size_t *out_len,
                             int *out_errno_opt) {
    *out_buf = NULL;
    *out_len = 0u;
    if (out_errno_opt) *out_errno_opt = 0;

    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        if (out_errno_opt) *out_errno_opt = errno;
        return -1;
    }

    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        if (out_errno_opt) *out_errno_opt = EINVAL;
        close(fd);
        return -1;
    }
    if (st.st_size < 0 || (uint64_t)st.st_size > (uint64_t)max_bytes) {
        if (out_errno_opt) *out_errno_opt = EFBIG;
        close(fd);
        return -1;
    }

    size_t sz = (size_t)st.st_size;
    uint8_t *buf = (uint8_t *)malloc(sz + 1u);
    if (!buf) {
        if (out_errno_opt) *out_errno_opt = ENOMEM;
        close(fd);
        return -1;
    }

    size_t got = 0u;
    while (got < sz) {
        ssize_t r = read(fd, buf + got, sz - got);
        if (r < 0) {
            if (errno == EINTR) continue;
            if (out_errno_opt) *out_errno_opt = errno;
            free(buf);
            close(fd);
            return -1;
        }
        if (r == 0) break;
        got += (size_t)r;
    }
    close(fd);

    if (got != sz) {
        if (out_errno_opt) *out_errno_opt = EIO;
        free(buf);
        return -1;
    }
    buf[sz]  = '\0';
    *out_buf = buf;
    *out_len = sz;
    return 0;
}

static bool file_exists_regular(const char *path) {
    struct stat st;
    return (stat(path, &st) == 0 && S_ISREG(st.st_mode));
}

static bool dir_exists(const char *path) {
    struct stat st;
    return (stat(path, &st) == 0 && S_ISDIR(st.st_mode));
}

static bool rel_path_safe(const char *rel) {
    if (!rel || !rel[0] || rel[0] == '/') return false;
    for (const char *p = rel; *p; p++) {
        if (p[0] == '.' && p[1] == '.') return false;
        if (*p == '\\') return false;
    }
    return true;
}

static int acquire_migrate_lock(const char *index_root, char *err_buf, size_t err_cap) {
    if (mkdir_p(index_root) != 0) {
        mig_set_err(err_buf, err_cap, "failed to create index_root \"%s\": %s",
                    index_root, strerror(errno));
        return -1;
    }
    char lock_path[1280];
    int n = snprintf(lock_path, sizeof(lock_path), "%s/.migrate.lock", index_root);
    if (n <= 0 || (size_t)n >= sizeof(lock_path)) {
        mig_set_err(err_buf, err_cap, "index_root path too long");
        return -1;
    }
    int fd = open(lock_path, O_CREAT | O_RDWR, 0600);
    if (fd < 0) {
        mig_set_err(err_buf, err_cap, "failed to open migration lock \"%s\": %s",
                    lock_path, strerror(errno));
        return -1;
    }
    while (flock(fd, LOCK_EX) != 0) {
        if (errno == EINTR) continue;
        int sv = errno;
        close(fd);
        mig_set_err(err_buf, err_cap, "flock(%s) failed: %s", lock_path, strerror(sv));
        return -1;
    }
    return fd;
}

static void release_migrate_lock(int lock_fd) {
    if (lock_fd >= 0) {
        (void)flock(lock_fd, LOCK_UN);
        close(lock_fd);
    }
}

/* ============================================================================
 * Enum String Helpers & Identity Validation / Comparison / Persistence
 * ============================================================================ */
const char *tripi_recall_vec_provider_name(TriPiRecallVecProviderKind kind) {
    switch (kind) {
        case TRIPI_RECALL_VEC_PROV_LEGACY_HASH:        return "legacy_hash";
        case TRIPI_RECALL_VEC_PROV_STATIC_TABLE:       return "static_table";
        case TRIPI_RECALL_VEC_PROV_CONTEXTUAL_DECODER: return "contextual_decoder";
        case TRIPI_RECALL_VEC_PROV_BERT_ENCODER:       return "bert_encoder";
        case TRIPI_RECALL_VEC_PROV_UNKNOWN:
        default:                                       return "unknown";
    }
}

int tripi_recall_vec_provider_parse(const char *s, TriPiRecallVecProviderKind *out) {
    if (!s || !out) return -1;
    if (strcmp(s, "legacy_hash") == 0)        { *out = TRIPI_RECALL_VEC_PROV_LEGACY_HASH;        return 0; }
    if (strcmp(s, "static_table") == 0)       { *out = TRIPI_RECALL_VEC_PROV_STATIC_TABLE;       return 0; }
    if (strcmp(s, "contextual_decoder") == 0) { *out = TRIPI_RECALL_VEC_PROV_CONTEXTUAL_DECODER; return 0; }
    if (strcmp(s, "bert_encoder") == 0)       { *out = TRIPI_RECALL_VEC_PROV_BERT_ENCODER;       return 0; }
    return -1;
}

const char *tripi_recall_vec_pooling_name(TriPiRecallVecPooling pool) {
    switch (pool) {
        case TRIPI_RECALL_VEC_POOL_HASH: return "hash";
        case TRIPI_RECALL_VEC_POOL_MEAN: return "mean";
        case TRIPI_RECALL_VEC_POOL_CLS:  return "cls";
        case TRIPI_RECALL_VEC_POOL_LAST: return "last";
        case TRIPI_RECALL_VEC_POOL_MAX:  return "max";
        case TRIPI_RECALL_VEC_POOL_NONE:
        default:                         return "none";
    }
}

int tripi_recall_vec_pooling_parse(const char *s, TriPiRecallVecPooling *out) {
    if (!s || !out) return -1;
    if (strcmp(s, "hash") == 0) { *out = TRIPI_RECALL_VEC_POOL_HASH; return 0; }
    if (strcmp(s, "mean") == 0) { *out = TRIPI_RECALL_VEC_POOL_MEAN; return 0; }
    if (strcmp(s, "cls")  == 0) { *out = TRIPI_RECALL_VEC_POOL_CLS;  return 0; }
    if (strcmp(s, "last") == 0) { *out = TRIPI_RECALL_VEC_POOL_LAST; return 0; }
    if (strcmp(s, "max")  == 0) { *out = TRIPI_RECALL_VEC_POOL_MAX;  return 0; }
    return -1;
}

const char *tripi_recall_vec_norm_name(TriPiRecallVecNormMode norm) {
    switch (norm) {
        case TRIPI_RECALL_VEC_NORM_L2:   return "l2";
        case TRIPI_RECALL_VEC_NORM_NONE: return "none";
        default:                         return "unknown";
    }
}

int tripi_recall_vec_norm_parse(const char *s, TriPiRecallVecNormMode *out) {
    if (!s || !out) return -1;
    if (strcmp(s, "l2")   == 0) { *out = TRIPI_RECALL_VEC_NORM_L2;   return 0; }
    if (strcmp(s, "none") == 0) { *out = TRIPI_RECALL_VEC_NORM_NONE; return 0; }
    return -1;
}

const char *tripi_recall_store_kind_name(TriPiRecallStoreKind kind) {
    switch (kind) {
        case TRIPI_RECALL_STORE_EMPTY:         return "empty";
        case TRIPI_RECALL_STORE_LEGACY_HASH:   return "legacy_hash";
        case TRIPI_RECALL_STORE_LEGACY_STATIC: return "legacy_static";
        case TRIPI_RECALL_STORE_VERSIONED:     return "versioned";
        case TRIPI_RECALL_STORE_CORRUPT:       return "corrupt";
        default:                               return "unknown";
    }
}

const char *tripi_recall_migrate_status_name(TriPiRecallMigrateStatus st) {
    switch (st) {
        case TRIPI_RECALL_MIG_OK:                          return "ok";
        case TRIPI_RECALL_MIG_ERR_INVAL:                   return "invalid_argument";
        case TRIPI_RECALL_MIG_ERR_NOT_FOUND:               return "not_found";
        case TRIPI_RECALL_MIG_ERR_CORRUPT:                 return "corrupt";
        case TRIPI_RECALL_MIG_ERR_LEGACY_REBUILD_REQUIRED: return "legacy_rebuild_required";
        case TRIPI_RECALL_MIG_ERR_IDENTITY_MISMATCH:       return "identity_mismatch";
        case TRIPI_RECALL_MIG_ERR_SCOPE_VIOLATION:         return "scope_violation";
        case TRIPI_RECALL_MIG_ERR_ENCODER:                 return "encoder_error";
        case TRIPI_RECALL_MIG_ERR_NONFINITE:               return "nonfinite_vector";
        case TRIPI_RECALL_MIG_ERR_BAD_NORM:                return "bad_vector_norm";
        case TRIPI_RECALL_MIG_ERR_COUNT_MISMATCH:          return "count_mismatch";
        case TRIPI_RECALL_MIG_ERR_SANITY_FAILED:           return "sanity_check_failed";
        case TRIPI_RECALL_MIG_ERR_CANCELLED:               return "cancelled";
        case TRIPI_RECALL_MIG_ERR_NO_PREVIOUS_GEN:         return "no_previous_generation";
        case TRIPI_RECALL_MIG_ERR_IO:                      return "io_error";
        case TRIPI_RECALL_MIG_ERR_OOM:                     return "out_of_memory";
        default:                                           return "internal_error";
    }
}

void tripi_recall_vec_identity_init(tripi_recall_vec_identity_t *id) {
    if (!id) return;
    memset(id, 0, sizeof(*id));
    id->schema_version     = TRIPI_RECALL_VEC_SCHEMA_VERSION;
    id->normalization_mode = TRIPI_RECALL_VEC_NORM_L2;
    tripi_sha256_bytes_hex("", 0u, id->instruction_prefix_sha256);
}

void tripi_recall_vec_identity_set_instruction(
    tripi_recall_vec_identity_t *id,
    const char *instruction_prefix_opt,
    size_t len
) {
    if (!id) return;
    if (!instruction_prefix_opt || len == 0u) {
        tripi_sha256_bytes_hex("", 0u, id->instruction_prefix_sha256);
    } else {
        tripi_sha256_bytes_hex(instruction_prefix_opt, len, id->instruction_prefix_sha256);
    }
}

TriPiRecallMigrateStatus tripi_recall_vec_identity_validate(
    const tripi_recall_vec_identity_t *id,
    char *err_buf,
    size_t err_cap
) {
    if (!id) {
        mig_set_err(err_buf, err_cap, "vector identity is NULL");
        return TRIPI_RECALL_MIG_ERR_INVAL;
    }
    if (id->schema_version != TRIPI_RECALL_VEC_SCHEMA_VERSION) {
        mig_set_err(err_buf, err_cap, "unsupported vector identity schema_version=%u (expected %u)",
                    id->schema_version, TRIPI_RECALL_VEC_SCHEMA_VERSION);
        return TRIPI_RECALL_MIG_ERR_INVAL;
    }
    if (id->provider_kind != TRIPI_RECALL_VEC_PROV_LEGACY_HASH &&
        id->provider_kind != TRIPI_RECALL_VEC_PROV_STATIC_TABLE &&
        id->provider_kind != TRIPI_RECALL_VEC_PROV_CONTEXTUAL_DECODER &&
        id->provider_kind != TRIPI_RECALL_VEC_PROV_BERT_ENCODER) {
        mig_set_err(err_buf, err_cap, "invalid provider_kind=%d", (int)id->provider_kind);
        return TRIPI_RECALL_MIG_ERR_INVAL;
    }
    if (!mig_is_sha256_hex(id->model_weights_sha256)) {
        mig_set_err(err_buf, err_cap, "model_weights_sha256 must be 64 lowercase hex chars");
        return TRIPI_RECALL_MIG_ERR_INVAL;
    }
    if (!mig_is_sha256_hex(id->tokenizer_sha256)) {
        mig_set_err(err_buf, err_cap, "tokenizer_sha256 must be 64 lowercase hex chars");
        return TRIPI_RECALL_MIG_ERR_INVAL;
    }
    if (id->vector_dim == 0u || id->vector_dim > TRIPI_RECALL_MIG_MAX_VECTOR_DIM) {
        mig_set_err(err_buf, err_cap, "vector_dim=%u out of range [1, %u]",
                    id->vector_dim, TRIPI_RECALL_MIG_MAX_VECTOR_DIM);
        return TRIPI_RECALL_MIG_ERR_INVAL;
    }
    if (id->pooling_rule != TRIPI_RECALL_VEC_POOL_HASH &&
        id->pooling_rule != TRIPI_RECALL_VEC_POOL_MEAN &&
        id->pooling_rule != TRIPI_RECALL_VEC_POOL_CLS &&
        id->pooling_rule != TRIPI_RECALL_VEC_POOL_LAST &&
        id->pooling_rule != TRIPI_RECALL_VEC_POOL_MAX) {
        mig_set_err(err_buf, err_cap, "invalid pooling_rule=%d", (int)id->pooling_rule);
        return TRIPI_RECALL_MIG_ERR_INVAL;
    }
    if (!mig_is_sha256_hex(id->instruction_prefix_sha256)) {
        mig_set_err(err_buf, err_cap, "instruction_prefix_sha256 must be 64 lowercase hex chars");
        return TRIPI_RECALL_MIG_ERR_INVAL;
    }
    if (id->normalization_mode != TRIPI_RECALL_VEC_NORM_NONE &&
        id->normalization_mode != TRIPI_RECALL_VEC_NORM_L2) {
        mig_set_err(err_buf, err_cap, "invalid normalization_mode=%d", (int)id->normalization_mode);
        return TRIPI_RECALL_MIG_ERR_INVAL;
    }
    return TRIPI_RECALL_MIG_OK;
}

int tripi_recall_vec_identity_digest(
    const tripi_recall_vec_identity_t *id,
    char out_hex[TRIPI_SHA256_HEX]
) {
    if (!id || !out_hex) return -1;
    char canon[512];
    int n = snprintf(canon, sizeof(canon),
                     "v=%u|prov=%s|w=%s|tok=%s|dim=%u|pool=%s|inst=%s|norm=%s",
                     id->schema_version,
                     tripi_recall_vec_provider_name(id->provider_kind),
                     id->model_weights_sha256,
                     id->tokenizer_sha256,
                     id->vector_dim,
                     tripi_recall_vec_pooling_name(id->pooling_rule),
                     id->instruction_prefix_sha256,
                     tripi_recall_vec_norm_name(id->normalization_mode));
    if (n <= 0 || (size_t)n >= sizeof(canon)) return -1;
    tripi_sha256_bytes_hex(canon, (size_t)n, out_hex);
    return 0;
}

TriPiRecallMigrateStatus tripi_recall_vec_identity_compare(
    const tripi_recall_vec_identity_t *stored,
    const tripi_recall_vec_identity_t *expected,
    uint32_t *out_mismatch_bits,
    char *err_buf,
    size_t err_cap
) {
    if (out_mismatch_bits) *out_mismatch_bits = TRIPI_RECALL_MISMATCH_NONE;
    if (!stored || !expected) {
        mig_set_err(err_buf, err_cap, "identity comparison received NULL pointer");
        return TRIPI_RECALL_MIG_ERR_INVAL;
    }

    uint32_t bits = TRIPI_RECALL_MISMATCH_NONE;
    if (stored->schema_version != expected->schema_version) {
        bits |= TRIPI_RECALL_MISMATCH_SCHEMA_VERSION;
    }
    if (stored->provider_kind != expected->provider_kind) {
        bits |= TRIPI_RECALL_MISMATCH_PROVIDER_KIND;
    }
    if (strcmp(stored->model_weights_sha256, expected->model_weights_sha256) != 0) {
        bits |= TRIPI_RECALL_MISMATCH_MODEL_WEIGHTS;
    }
    if (strcmp(stored->tokenizer_sha256, expected->tokenizer_sha256) != 0) {
        bits |= TRIPI_RECALL_MISMATCH_TOKENIZER;
    }
    if (stored->vector_dim != expected->vector_dim) {
        bits |= TRIPI_RECALL_MISMATCH_VECTOR_DIM;
    }
    if (stored->pooling_rule != expected->pooling_rule) {
        bits |= TRIPI_RECALL_MISMATCH_POOLING_RULE;
    }
    if (strcmp(stored->instruction_prefix_sha256, expected->instruction_prefix_sha256) != 0) {
        bits |= TRIPI_RECALL_MISMATCH_INSTRUCTION_PREFIX;
    }
    if (stored->normalization_mode != expected->normalization_mode) {
        bits |= TRIPI_RECALL_MISMATCH_NORMALIZATION_MODE;
    }

    if (out_mismatch_bits) *out_mismatch_bits = bits;

    if (bits != TRIPI_RECALL_MISMATCH_NONE) {
        char fields[256] = {0};
        size_t pos = 0u;
        const struct { uint32_t bit; const char *name; } kMap[] = {
            { TRIPI_RECALL_MISMATCH_SCHEMA_VERSION,     "schema_version" },
            { TRIPI_RECALL_MISMATCH_PROVIDER_KIND,      "provider_kind" },
            { TRIPI_RECALL_MISMATCH_MODEL_WEIGHTS,      "model_weights_sha256" },
            { TRIPI_RECALL_MISMATCH_TOKENIZER,          "tokenizer_sha256" },
            { TRIPI_RECALL_MISMATCH_VECTOR_DIM,         "vector_dim" },
            { TRIPI_RECALL_MISMATCH_POOLING_RULE,       "pooling_rule" },
            { TRIPI_RECALL_MISMATCH_INSTRUCTION_PREFIX, "instruction_prefix_sha256" },
            { TRIPI_RECALL_MISMATCH_NORMALIZATION_MODE, "normalization_mode" },
        };
        for (size_t i = 0; i < sizeof(kMap) / sizeof(kMap[0]); i++) {
            if ((bits & kMap[i].bit) != 0u) {
                int w = snprintf(fields + pos, sizeof(fields) - pos, "%s%s",
                                 pos ? "," : "", kMap[i].name);
                if (w > 0 && (size_t)w < sizeof(fields) - pos) pos += (size_t)w;
            }
        }
        mig_set_err(err_buf, err_cap,
                    "vector index identity mismatch (fields=[%s]); explicit migration rebuild required",
                    fields);
        return TRIPI_RECALL_MIG_ERR_IDENTITY_MISMATCH;
    }

    /* Also validate structural correctness of both */
    TriPiRecallMigrateStatus vs = tripi_recall_vec_identity_validate(stored, err_buf, err_cap);
    if (vs != TRIPI_RECALL_MIG_OK) return vs;
    return tripi_recall_vec_identity_validate(expected, err_buf, err_cap);
}

TriPiRecallMigrateStatus tripi_recall_vec_identity_write(
    const char *path,
    const tripi_recall_vec_identity_t *id,
    char *err_buf,
    size_t err_cap
) {
    TriPiRecallMigrateStatus vst = tripi_recall_vec_identity_validate(id, err_buf, err_cap);
    if (vst != TRIPI_RECALL_MIG_OK) return vst;

    char digest[TRIPI_SHA256_HEX];
    if (tripi_recall_vec_identity_digest(id, digest) != 0) {
        mig_set_err(err_buf, err_cap, "failed to compute vector identity digest");
        return TRIPI_RECALL_MIG_ERR_INVAL;
    }

    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 512u);
    tripi_jb_printf(&jb, "{\"schema_version\":%u,\"provider_kind\":", id->schema_version);
    tripi_jb_cstr(&jb, tripi_recall_vec_provider_name(id->provider_kind));
    tripi_jb_puts(&jb, ",\"model_weights_sha256\":");
    tripi_jb_cstr(&jb, id->model_weights_sha256);
    tripi_jb_puts(&jb, ",\"tokenizer_sha256\":");
    tripi_jb_cstr(&jb, id->tokenizer_sha256);
    tripi_jb_printf(&jb, ",\"vector_dim\":%u,\"pooling_rule\":", id->vector_dim);
    tripi_jb_cstr(&jb, tripi_recall_vec_pooling_name(id->pooling_rule));
    tripi_jb_puts(&jb, ",\"instruction_prefix_sha256\":");
    tripi_jb_cstr(&jb, id->instruction_prefix_sha256);
    tripi_jb_puts(&jb, ",\"normalization_mode\":");
    tripi_jb_cstr(&jb, tripi_recall_vec_norm_name(id->normalization_mode));
    tripi_jb_puts(&jb, ",\"model_id\":");
    tripi_jb_cstr(&jb, id->model_id);
    tripi_jb_puts(&jb, ",\"identity_sha256\":");
    tripi_jb_cstr(&jb, digest);
    tripi_jb_puts(&jb, "}\n");

    int rc = atomic_write_file(path, jb.buf, jb.len, err_buf, err_cap);
    tripi_jb_free(&jb);
    return (rc == 0) ? TRIPI_RECALL_MIG_OK : TRIPI_RECALL_MIG_ERR_IO;
}

static bool json_copy_req_str(const TriPiJson *obj, const char *key, char *dst, size_t dst_cap) {
    const TriPiJson *v = tripi_json_get(obj, key);
    if (!v || v->type != TRIPI_JSON_STRING || !v->v.str.s) return false;
    if (v->v.str.len >= dst_cap) return false;
    memcpy(dst, v->v.str.s, v->v.str.len);
    dst[v->v.str.len] = '\0';
    return true;
}

TriPiRecallMigrateStatus tripi_recall_vec_identity_read(
    const char *path,
    tripi_recall_vec_identity_t *out_id,
    char *err_buf,
    size_t err_cap
) {
    if (!path || !out_id) {
        mig_set_err(err_buf, err_cap, "invalid vec_identity_read args");
        return TRIPI_RECALL_MIG_ERR_INVAL;
    }
    memset(out_id, 0, sizeof(*out_id));

    uint8_t *buf = NULL;
    size_t   len = 0u;
    int      io_err = 0;
    if (read_file_bounded(path, MIG_MAX_JSON_BYTES, &buf, &len, &io_err) != 0) {
        mig_set_err(err_buf, err_cap, "failed to read \"%s\": %s", path, strerror(io_err));
        return (io_err == ENOENT) ? TRIPI_RECALL_MIG_ERR_NOT_FOUND : TRIPI_RECALL_MIG_ERR_IO;
    }

    char jerr[192] = {0};
    TriPiJson *root = tripi_json_parse_ex((const char *)buf, len, TRIPI_JSON_PARSE_STRICT,
                                          jerr, sizeof(jerr));
    free(buf);
    if (!root || root->type != TRIPI_JSON_OBJECT) {
        tripi_json_free(root);
        mig_set_err(err_buf, err_cap, "corrupt vec_identity JSON at \"%s\": %s", path, jerr);
        return TRIPI_RECALL_MIG_ERR_CORRUPT;
    }

    uint64_t schema_v = 0u, dim_v = 0u;
    char prov_s[48], pool_s[32], norm_s[32], stored_digest[TRIPI_SHA256_HEX];
    if (!tripi_json_as_u64_exact(tripi_json_get(root, "schema_version"), &schema_v) ||
        schema_v > UINT32_MAX ||
        !tripi_json_as_u64_exact(tripi_json_get(root, "vector_dim"), &dim_v) ||
        dim_v > UINT32_MAX ||
        !json_copy_req_str(root, "provider_kind", prov_s, sizeof(prov_s)) ||
        !json_copy_req_str(root, "model_weights_sha256", out_id->model_weights_sha256,
                           sizeof(out_id->model_weights_sha256)) ||
        !json_copy_req_str(root, "tokenizer_sha256", out_id->tokenizer_sha256,
                           sizeof(out_id->tokenizer_sha256)) ||
        !json_copy_req_str(root, "pooling_rule", pool_s, sizeof(pool_s)) ||
        !json_copy_req_str(root, "instruction_prefix_sha256", out_id->instruction_prefix_sha256,
                           sizeof(out_id->instruction_prefix_sha256)) ||
        !json_copy_req_str(root, "normalization_mode", norm_s, sizeof(norm_s)) ||
        !json_copy_req_str(root, "identity_sha256", stored_digest, sizeof(stored_digest))) {
        tripi_json_free(root);
        mig_set_err(err_buf, err_cap, "missing or invalid required fields in \"%s\"", path);
        return TRIPI_RECALL_MIG_ERR_CORRUPT;
    }

    (void)json_copy_req_str(root, "model_id", out_id->model_id, sizeof(out_id->model_id));
    tripi_json_free(root);

    out_id->schema_version = (uint32_t)schema_v;
    out_id->vector_dim     = (uint32_t)dim_v;
    if (tripi_recall_vec_provider_parse(prov_s, &out_id->provider_kind) != 0 ||
        tripi_recall_vec_pooling_parse(pool_s, &out_id->pooling_rule) != 0 ||
        tripi_recall_vec_norm_parse(norm_s, &out_id->normalization_mode) != 0) {
        mig_set_err(err_buf, err_cap, "unknown enum value in \"%s\"", path);
        return TRIPI_RECALL_MIG_ERR_CORRUPT;
    }

    TriPiRecallMigrateStatus vst = tripi_recall_vec_identity_validate(out_id, err_buf, err_cap);
    if (vst != TRIPI_RECALL_MIG_OK) return TRIPI_RECALL_MIG_ERR_CORRUPT;

    char calc_digest[TRIPI_SHA256_HEX];
    if (tripi_recall_vec_identity_digest(out_id, calc_digest) != 0 ||
        strcmp(calc_digest, stored_digest) != 0) {
        mig_set_err(err_buf, err_cap, "vec_identity SHA-256 checksum mismatch in \"%s\"", path);
        return TRIPI_RECALL_MIG_ERR_CORRUPT;
    }
    return TRIPI_RECALL_MIG_OK;
}

/* ============================================================================
 * Active Generation Pointer (current_gen.json) Read/Write & Store Detection
 * ============================================================================ */
typedef struct {
    uint64_t active_generation;
    uint64_t previous_generation;
    char     active_dir[256];
    char     previous_dir[256];
    char     active_identity_sha256[TRIPI_SHA256_HEX];
    char     previous_identity_sha256[TRIPI_SHA256_HEX];
} CurrentGenPointer;

static TriPiRecallMigrateStatus read_current_gen_ptr(
    const char *index_root,
    CurrentGenPointer *out_ptr,
    char *err_buf,
    size_t err_cap
) {
    memset(out_ptr, 0, sizeof(*out_ptr));
    char path[1280];
    int n = snprintf(path, sizeof(path), "%s/current_gen.json", index_root);
    if (n <= 0 || (size_t)n >= sizeof(path)) {
        mig_set_err(err_buf, err_cap, "index_root path too long");
        return TRIPI_RECALL_MIG_ERR_INVAL;
    }

    uint8_t *buf = NULL;
    size_t   len = 0u;
    int      io_err = 0;
    if (read_file_bounded(path, MIG_MAX_JSON_BYTES, &buf, &len, &io_err) != 0) {
        if (io_err == ENOENT) return TRIPI_RECALL_MIG_ERR_NOT_FOUND;
        mig_set_err(err_buf, err_cap, "failed to read current_gen.json: %s", strerror(io_err));
        return TRIPI_RECALL_MIG_ERR_IO;
    }

    char jerr[192] = {0};
    TriPiJson *root = tripi_json_parse_ex((const char *)buf, len, TRIPI_JSON_PARSE_STRICT,
                                          jerr, sizeof(jerr));
    free(buf);
    if (!root || root->type != TRIPI_JSON_OBJECT) {
        tripi_json_free(root);
        mig_set_err(err_buf, err_cap, "corrupt current_gen.json: %s", jerr);
        return TRIPI_RECALL_MIG_ERR_CORRUPT;
    }

    uint64_t schema_v = 0u, act_gen = 0u, prev_gen = 0u;
    if (!tripi_json_as_u64_exact(tripi_json_get(root, "schema_version"), &schema_v) ||
        schema_v != TRIPI_RECALL_VEC_SCHEMA_VERSION ||
        !tripi_json_as_u64_exact(tripi_json_get(root, "active_generation"), &act_gen) ||
        act_gen == 0u ||
        !tripi_json_as_u64_exact(tripi_json_get(root, "previous_generation"), &prev_gen) ||
        !json_copy_req_str(root, "active_dir", out_ptr->active_dir, sizeof(out_ptr->active_dir)) ||
        !json_copy_req_str(root, "previous_dir", out_ptr->previous_dir, sizeof(out_ptr->previous_dir)) ||
        !json_copy_req_str(root, "active_identity_sha256", out_ptr->active_identity_sha256,
                           sizeof(out_ptr->active_identity_sha256)) ||
        !json_copy_req_str(root, "previous_identity_sha256", out_ptr->previous_identity_sha256,
                           sizeof(out_ptr->previous_identity_sha256))) {
        tripi_json_free(root);
        mig_set_err(err_buf, err_cap, "invalid or missing fields in current_gen.json");
        return TRIPI_RECALL_MIG_ERR_CORRUPT;
    }
    tripi_json_free(root);

    if (!rel_path_safe(out_ptr->active_dir) ||
        !mig_is_sha256_hex(out_ptr->active_identity_sha256)) {
        mig_set_err(err_buf, err_cap, "unsafe active_dir or bad digest in current_gen.json");
        return TRIPI_RECALL_MIG_ERR_CORRUPT;
    }
    if (prev_gen > 0u &&
        (!rel_path_safe(out_ptr->previous_dir) ||
         !mig_is_sha256_hex(out_ptr->previous_identity_sha256))) {
        mig_set_err(err_buf, err_cap, "unsafe previous_dir or bad digest in current_gen.json");
        return TRIPI_RECALL_MIG_ERR_CORRUPT;
    }

    out_ptr->active_generation   = act_gen;
    out_ptr->previous_generation = prev_gen;
    return TRIPI_RECALL_MIG_OK;
}

static TriPiRecallMigrateStatus write_current_gen_ptr(
    const char *index_root,
    const CurrentGenPointer *ptr,
    char *err_buf,
    size_t err_cap
) {
    char path[1280];
    int n = snprintf(path, sizeof(path), "%s/current_gen.json", index_root);
    if (n <= 0 || (size_t)n >= sizeof(path)) {
        mig_set_err(err_buf, err_cap, "index_root path too long");
        return TRIPI_RECALL_MIG_ERR_INVAL;
    }

    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 512u);
    tripi_jb_printf(&jb,
                    "{\"schema_version\":%u,\"active_generation\":%llu,\"active_dir\":",
                    TRIPI_RECALL_VEC_SCHEMA_VERSION,
                    (unsigned long long)ptr->active_generation);
    tripi_jb_cstr(&jb, ptr->active_dir);
    tripi_jb_puts(&jb, ",\"active_identity_sha256\":");
    tripi_jb_cstr(&jb, ptr->active_identity_sha256);
    tripi_jb_printf(&jb, ",\"previous_generation\":%llu,\"previous_dir\":",
                    (unsigned long long)ptr->previous_generation);
    tripi_jb_cstr(&jb, ptr->previous_dir);
    tripi_jb_puts(&jb, ",\"previous_identity_sha256\":");
    tripi_jb_cstr(&jb, ptr->previous_identity_sha256);
    tripi_jb_puts(&jb, "}\n");

    int rc = atomic_write_file(path, jb.buf, jb.len, err_buf, err_cap);
    tripi_jb_free(&jb);
    return (rc == 0) ? TRIPI_RECALL_MIG_OK : TRIPI_RECALL_MIG_ERR_IO;
}

static bool has_suffix(const char *s, const char *suf) {
    size_t sl = strlen(s), fl = strlen(suf);
    return (sl >= fl && strcmp(s + sl - fl, suf) == 0);
}

TriPiRecallMigrateStatus tripi_recall_detect_store_kind(
    const char *index_root,
    TriPiRecallStoreInspect *out_inspect,
    char *err_buf,
    size_t err_cap
) {
    if (!index_root || !index_root[0] || !out_inspect) {
        mig_set_err(err_buf, err_cap, "invalid detect_store_kind args");
        return TRIPI_RECALL_MIG_ERR_INVAL;
    }
    memset(out_inspect, 0, sizeof(*out_inspect));

    if (!dir_exists(index_root)) {
        out_inspect->kind = TRIPI_RECALL_STORE_EMPTY;
        snprintf(out_inspect->diagnostic, sizeof(out_inspect->diagnostic),
                 "index directory does not exist (empty)");
        return TRIPI_RECALL_MIG_OK;
    }

    /* 1. Check V5 generation-versioned store (current_gen.json) */
    char cur_path[1280];
    snprintf(cur_path, sizeof(cur_path), "%s/current_gen.json", index_root);
    if (file_exists_regular(cur_path)) {
        CurrentGenPointer ptr;
        TriPiRecallMigrateStatus pst = read_current_gen_ptr(index_root, &ptr, err_buf, err_cap);
        if (pst != TRIPI_RECALL_MIG_OK) {
            out_inspect->kind = TRIPI_RECALL_STORE_CORRUPT;
            snprintf(out_inspect->diagnostic, sizeof(out_inspect->diagnostic),
                     "corrupt current_gen.json");
            return TRIPI_RECALL_MIG_ERR_CORRUPT;
        }
        char id_path[1536];
        snprintf(id_path, sizeof(id_path), "%s/%s/vec_identity.json", index_root, ptr.active_dir);
        tripi_recall_vec_identity_t id;
        TriPiRecallMigrateStatus ist = tripi_recall_vec_identity_read(id_path, &id, err_buf, err_cap);
        if (ist != TRIPI_RECALL_MIG_OK) {
            out_inspect->kind = TRIPI_RECALL_STORE_CORRUPT;
            snprintf(out_inspect->diagnostic, sizeof(out_inspect->diagnostic),
                     "active generation missing or corrupt vec_identity.json");
            return TRIPI_RECALL_MIG_ERR_CORRUPT;
        }
        char calc_sha[TRIPI_SHA256_HEX];
        if (tripi_recall_vec_identity_digest(&id, calc_sha) != 0 ||
            strcmp(calc_sha, ptr.active_identity_sha256) != 0) {
            out_inspect->kind = TRIPI_RECALL_STORE_CORRUPT;
            mig_set_err(err_buf, err_cap, "active_identity_sha256 does not match vec_identity.json");
            snprintf(out_inspect->diagnostic, sizeof(out_inspect->diagnostic),
                     "active_identity_sha256 mismatch");
            return TRIPI_RECALL_MIG_ERR_CORRUPT;
        }

        out_inspect->kind                    = TRIPI_RECALL_STORE_VERSIONED;
        out_inspect->requires_explicit_rebuild = false;
        out_inspect->active_generation       = ptr.active_generation;
        out_inspect->previous_generation     = ptr.previous_generation;
        out_inspect->has_previous_generation = (ptr.previous_generation > 0u && ptr.previous_dir[0] != '\0');
        out_inspect->active_identity         = id;
        out_inspect->has_active_identity     = true;
        snprintf(out_inspect->active_dir, sizeof(out_inspect->active_dir), "%s", ptr.active_dir);
        snprintf(out_inspect->previous_dir, sizeof(out_inspect->previous_dir), "%s", ptr.previous_dir);
        snprintf(out_inspect->diagnostic, sizeof(out_inspect->diagnostic),
                 "versioned V5 recall store (gen=%llu, provider=%s, dim=%u)",
                 (unsigned long long)ptr.active_generation,
                 tripi_recall_vec_provider_name(id.provider_kind),
                 id.vector_dim);
        return TRIPI_RECALL_MIG_OK;
    }

    /* 2. Check standalone vec_identity.json directly in root */
    char direct_id[1280];
    snprintf(direct_id, sizeof(direct_id), "%s/vec_identity.json", index_root);
    if (file_exists_regular(direct_id)) {
        tripi_recall_vec_identity_t id;
        TriPiRecallMigrateStatus ist = tripi_recall_vec_identity_read(direct_id, &id, err_buf, err_cap);
        if (ist != TRIPI_RECALL_MIG_OK) {
            out_inspect->kind = TRIPI_RECALL_STORE_CORRUPT;
            snprintf(out_inspect->diagnostic, sizeof(out_inspect->diagnostic),
                     "corrupt root vec_identity.json");
            return TRIPI_RECALL_MIG_ERR_CORRUPT;
        }
        out_inspect->kind                = TRIPI_RECALL_STORE_VERSIONED;
        out_inspect->active_identity     = id;
        out_inspect->has_active_identity = true;
        snprintf(out_inspect->active_dir, sizeof(out_inspect->active_dir), ".");
        snprintf(out_inspect->diagnostic, sizeof(out_inspect->diagnostic),
                 "versioned root vec_identity (provider=%s, dim=%u)",
                 tripi_recall_vec_provider_name(id.provider_kind), id.vector_dim);
        return TRIPI_RECALL_MIG_OK;
    }

    /* 3. Detect pre-V5 legacy static-table or hash recall stores */
    bool has_static_marker = false;
    bool has_legacy_marker = false;

    char probe[1280];
    snprintf(probe, sizeof(probe), "%s/embed_gguf.meta", index_root);
    if (file_exists_regular(probe)) has_static_marker = true;
    snprintf(probe, sizeof(probe), "%s/static_embed.meta", index_root);
    if (file_exists_regular(probe)) has_static_marker = true;
    snprintf(probe, sizeof(probe), "%s/tripi_recall_static.bin", index_root);
    if (file_exists_regular(probe)) has_static_marker = true;

    snprintf(probe, sizeof(probe), "%s/tripi_recall_meta.bin", index_root);
    if (file_exists_regular(probe)) has_legacy_marker = true;
    snprintf(probe, sizeof(probe), "%s/scopes", index_root);
    if (dir_exists(probe)) has_legacy_marker = true;

    DIR *d = opendir(index_root);
    if (d) {
        struct dirent *de;
        while ((de = readdir(d)) != NULL) {
            if (strcmp(de->d_name, ".") == 0 || strcmp(de->d_name, "..") == 0) continue;
            if (strcmp(de->d_name, ".migrate.lock") == 0 || strcmp(de->d_name, "staging") == 0) continue;
            if (has_suffix(de->d_name, ".mdb") || has_suffix(de->d_name, ".sst") ||
                has_suffix(de->d_name, ".wal") || has_suffix(de->d_name, ".dat") ||
                strcmp(de->d_name, "CURRENT") == 0 || strcmp(de->d_name, "MANIFEST") == 0) {
                has_legacy_marker = true;
            }
        }
        closedir(d);
    }

    if (has_static_marker) {
        out_inspect->kind                      = TRIPI_RECALL_STORE_LEGACY_STATIC;
        out_inspect->requires_explicit_rebuild = true;
        tripi_recall_vec_identity_init(&out_inspect->active_identity);
        out_inspect->active_identity.provider_kind = TRIPI_RECALL_VEC_PROV_STATIC_TABLE;
        out_inspect->active_identity.pooling_rule  = TRIPI_RECALL_VEC_POOL_MEAN;
        snprintf(out_inspect->diagnostic, sizeof(out_inspect->diagnostic),
                 "detected legacy static-table recall store without vec_identity.json; explicit rebuild required");
        return TRIPI_RECALL_MIG_OK;
    }

    if (has_legacy_marker) {
        out_inspect->kind                      = TRIPI_RECALL_STORE_LEGACY_HASH;
        out_inspect->requires_explicit_rebuild = true;
        tripi_recall_vec_identity_init(&out_inspect->active_identity);
        out_inspect->active_identity.provider_kind = TRIPI_RECALL_VEC_PROV_LEGACY_HASH;
        out_inspect->active_identity.pooling_rule  = TRIPI_RECALL_VEC_POOL_HASH;
        snprintf(out_inspect->diagnostic, sizeof(out_inspect->diagnostic),
                 "detected legacy hash recall store without vec_identity.json; explicit rebuild required");
        return TRIPI_RECALL_MIG_OK;
    }

    out_inspect->kind = TRIPI_RECALL_STORE_EMPTY;
    snprintf(out_inspect->diagnostic, sizeof(out_inspect->diagnostic), "empty recall directory");
    return TRIPI_RECALL_MIG_OK;
}

TriPiRecallMigrateStatus tripi_recall_vec_check_compatible(
    const char *index_root,
    const tripi_recall_vec_identity_t *expected_identity,
    uint32_t *out_mismatch_bits,
    TriPiRecallStoreInspect *out_inspect_opt,
    char *err_buf,
    size_t err_cap
) {
    if (out_mismatch_bits) *out_mismatch_bits = TRIPI_RECALL_MISMATCH_NONE;
    if (!index_root || !expected_identity) {
        mig_set_err(err_buf, err_cap, "invalid check_compatible args");
        return TRIPI_RECALL_MIG_ERR_INVAL;
    }

    TriPiRecallMigrateStatus vst = tripi_recall_vec_identity_validate(expected_identity, err_buf, err_cap);
    if (vst != TRIPI_RECALL_MIG_OK) return vst;

    TriPiRecallStoreInspect insp;
    TriPiRecallMigrateStatus dst = tripi_recall_detect_store_kind(index_root, &insp, err_buf, err_cap);
    if (out_inspect_opt) *out_inspect_opt = insp;
    if (dst != TRIPI_RECALL_MIG_OK) return dst;

    if (insp.kind == TRIPI_RECALL_STORE_EMPTY) {
        mig_set_err(err_buf, err_cap, "recall store at \"%s\" is empty", index_root);
        return TRIPI_RECALL_MIG_ERR_NOT_FOUND;
    }
    if (insp.kind == TRIPI_RECALL_STORE_LEGACY_HASH ||
        insp.kind == TRIPI_RECALL_STORE_LEGACY_STATIC) {
        if (out_mismatch_bits) *out_mismatch_bits = TRIPI_RECALL_MISMATCH_PROVIDER_KIND;
        mig_set_err(err_buf, err_cap,
                    "%s store at \"%s\" lacks verified vector identity; explicit migration rebuild required",
                    tripi_recall_store_kind_name(insp.kind), index_root);
        return TRIPI_RECALL_MIG_ERR_LEGACY_REBUILD_REQUIRED;
    }
    if (insp.kind != TRIPI_RECALL_STORE_VERSIONED || !insp.has_active_identity) {
        mig_set_err(err_buf, err_cap, "corrupt recall store at \"%s\"", index_root);
        return TRIPI_RECALL_MIG_ERR_CORRUPT;
    }

    return tripi_recall_vec_identity_compare(&insp.active_identity, expected_identity,
                                             out_mismatch_bits, err_buf, err_cap);
}

/* ============================================================================
 * Binary Scoped Vector Partition (.trv) Read / Write / Verification
 * ============================================================================ */
typedef struct {
    int64_t  chunk_id;
    char     doc_id[128];
    char    *text;
    size_t   text_len;
    bool     is_private;
    bool     is_episodic;
    float   *vec; /* [vector_dim] */
} TrvRecord;

typedef struct {
    TriPiRecallScope scope;
    char             scope_key[TRIPI_RECALL_SCOPE_KEY_LEN];
    uint32_t         vector_dim;
    uint32_t         unique_doc_count;
    TrvRecord       *records;
    size_t           n_records;
    size_t           cap_records;
} TrvPartition;

static void trv_partition_free(TrvPartition *part) {
    if (!part) return;
    if (part->records) {
        for (size_t i = 0; i < part->n_records; i++) {
            free(part->records[i].text);
            free(part->records[i].vec);
        }
        free(part->records);
    }
    memset(part, 0, sizeof(*part));
}

static TriPiRecallMigrateStatus validate_vector_values(
    const float *vec,
    uint32_t dim,
    TriPiRecallVecNormMode norm_mode,
    char *err_buf,
    size_t err_cap
) {
    if (!vec || dim == 0u) {
        mig_set_err(err_buf, err_cap, "invalid vector buffer");
        return TRIPI_RECALL_MIG_ERR_INVAL;
    }
    double sum_sq = 0.0;
    for (uint32_t i = 0; i < dim; i++) {
        double v = (double)vec[i];
        if (!isfinite(v)) {
            mig_set_err(err_buf, err_cap, "vector contains non-finite value at dim[%u]", i);
            return TRIPI_RECALL_MIG_ERR_NONFINITE;
        }
        sum_sq += v * v;
    }
    if (!isfinite(sum_sq)) {
        mig_set_err(err_buf, err_cap, "vector L2 norm squared overflowed");
        return TRIPI_RECALL_MIG_ERR_NONFINITE;
    }
    if (norm_mode == TRIPI_RECALL_VEC_NORM_L2) {
        double norm = sqrt(sum_sq);
        if (!isfinite(norm) || fabs(norm - 1.0) > TRIPI_RECALL_MIG_NORM_TOL) {
            mig_set_err(err_buf, err_cap,
                        "L2-normalized vector failed norm check (norm=%.6f, tol=%.4f)",
                        norm, TRIPI_RECALL_MIG_NORM_TOL);
            return TRIPI_RECALL_MIG_ERR_BAD_NORM;
        }
    }
    return TRIPI_RECALL_MIG_OK;
}

static uint32_t count_unique_docs(const TrvRecord *recs, size_t n) {
    uint32_t uniq = 0u;
    for (size_t i = 0; i < n; i++) {
        bool seen = false;
        for (size_t j = 0; j < i; j++) {
            if (strcmp(recs[j].doc_id, recs[i].doc_id) == 0) {
                seen = true;
                break;
            }
        }
        if (!seen) uniq++;
    }
    return uniq;
}

static TriPiRecallMigrateStatus trv_write_file(
    const char *path,
    const TrvPartition *part,
    char out_file_sha256[TRIPI_SHA256_HEX],
    char *err_buf,
    size_t err_cap
) {
    if (!path || !part || part->vector_dim == 0u) {
        mig_set_err(err_buf, err_cap, "invalid trv_write_file args");
        return TRIPI_RECALL_MIG_ERR_INVAL;
    }

    /* Compute total serialized byte size with strict pre-addition overflow guards */
    if (part->vector_dim > TRIPI_RECALL_MIG_MAX_VECTOR_DIM ||
        (size_t)part->vector_dim > TRV_MAX_FILE_BYTES / sizeof(float)) {
        mig_set_err(err_buf, err_cap, "partition vector_dim=%u exceeds maximum", part->vector_dim);
        return TRIPI_RECALL_MIG_ERR_INVAL;
    }
    size_t body_bytes = TRV_HEADER_BYTES;
    size_t vec_bytes  = (size_t)part->vector_dim * sizeof(float);
    for (size_t i = 0; i < part->n_records; i++) {
        size_t dlen = strlen(part->records[i].doc_id);
        size_t tlen = part->records[i].text_len;
        if (dlen >= 128u || tlen > TRV_MAX_FILE_BYTES || vec_bytes > TRV_MAX_FILE_BYTES) {
            mig_set_err(err_buf, err_cap, "record[%zu] field length exceeds .trv bounds", i);
            return TRIPI_RECALL_MIG_ERR_IO;
        }
        size_t rec_sz = 8u + 4u + 4u + 4u + dlen + tlen + vec_bytes;
        if (rec_sz > TRV_MAX_FILE_BYTES - TRIPI_SHA256_BYTES - body_bytes) {
            mig_set_err(err_buf, err_cap, "partition .trv exceeds maximum size");
            return TRIPI_RECALL_MIG_ERR_IO;
        }
        body_bytes += rec_sz;
    }

    size_t total_bytes = body_bytes + TRIPI_SHA256_BYTES;
    uint8_t *buf = (uint8_t *)calloc(1u, total_bytes);
    if (!buf) {
        mig_set_err(err_buf, err_cap, "out of memory serializing .trv partition");
        return TRIPI_RECALL_MIG_ERR_OOM;
    }

    uint32_t uniq_docs = count_unique_docs(part->records, part->n_records);
    size_t off = 0u;
    buf[off++] = TRV_MAGIC_0;
    buf[off++] = TRV_MAGIC_1;
    buf[off++] = TRV_MAGIC_2;
    buf[off++] = TRV_MAGIC_3;
    put_u32_le(buf + off, TRV_SCHEMA_VERSION);          off += 4u;
    put_u32_le(buf + off, (uint32_t)part->scope.mode);  off += 4u;
    put_u32_le(buf + off, part->vector_dim);            off += 4u;
    put_u32_le(buf + off, (uint32_t)part->n_records);   off += 4u;
    put_u32_le(buf + off, uniq_docs);                   off += 4u;
    memcpy(buf + off, part->scope_key, TRIPI_RECALL_SCOPE_KEY_LEN); off += 36u;
    memcpy(buf + off, part->scope.tenant_id, sizeof(part->scope.tenant_id)); off += 64u;
    memcpy(buf + off, part->scope.conv_id, sizeof(part->scope.conv_id));     off += 128u;

    for (size_t i = 0; i < part->n_records; i++) {
        const TrvRecord *r = &part->records[i];
        uint32_t dlen  = (uint32_t)strlen(r->doc_id);
        uint32_t tlen  = (uint32_t)r->text_len;
        uint32_t flags = (r->is_private ? 1u : 0u) | (r->is_episodic ? 2u : 0u);
        put_u64_le(buf + off, (uint64_t)r->chunk_id); off += 8u;
        put_u32_le(buf + off, dlen);                  off += 4u;
        put_u32_le(buf + off, tlen);                  off += 4u;
        put_u32_le(buf + off, flags);                 off += 4u;
        if (dlen > 0u) { memcpy(buf + off, r->doc_id, dlen); off += dlen; }
        if (tlen > 0u && r->text) { memcpy(buf + off, r->text, tlen); off += tlen; }
        for (uint32_t d = 0; d < part->vector_dim; d++) {
            put_f32_le(buf + off, r->vec[d]);
            off += 4u;
        }
    }

    uint8_t digest[TRIPI_SHA256_BYTES];
    TriPiSha256 sha;
    tripi_sha256_init(&sha);
    tripi_sha256_update(&sha, buf, body_bytes);
    tripi_sha256_final(&sha, digest);
    memcpy(buf + body_bytes, digest, TRIPI_SHA256_BYTES);

    if (out_file_sha256) {
        tripi_sha256_bytes_hex(buf, total_bytes, out_file_sha256);
    }

    int rc = atomic_write_file(path, buf, total_bytes, err_buf, err_cap);
    free(buf);
    return (rc == 0) ? TRIPI_RECALL_MIG_OK : TRIPI_RECALL_MIG_ERR_IO;
}

static TriPiRecallMigrateStatus trv_read_file(
    const char *path,
    uint32_t expected_dim,
    const char *expected_scope_key_opt,
    TriPiRecallVecNormMode norm_mode,
    bool check_norm,
    TrvPartition *out_part,
    char *err_buf,
    size_t err_cap
) {
    memset(out_part, 0, sizeof(*out_part));

    uint8_t *buf = NULL;
    size_t   len = 0u;
    int      io_err = 0;
    if (read_file_bounded(path, TRV_MAX_FILE_BYTES, &buf, &len, &io_err) != 0) {
        if (io_err == ENOENT) return TRIPI_RECALL_MIG_ERR_NOT_FOUND;
        mig_set_err(err_buf, err_cap, "failed to read partition \"%s\": %s", path, strerror(io_err));
        return TRIPI_RECALL_MIG_ERR_IO;
    }

    if (len < TRV_HEADER_BYTES + TRIPI_SHA256_BYTES) {
        free(buf);
        mig_set_err(err_buf, err_cap, "truncated .trv partition \"%s\"", path);
        return TRIPI_RECALL_MIG_ERR_CORRUPT;
    }

    /* Verify trailing SHA-256 checksum over entire body */
    size_t body_bytes = len - TRIPI_SHA256_BYTES;
    uint8_t calc[TRIPI_SHA256_BYTES];
    TriPiSha256 sha;
    tripi_sha256_init(&sha);
    tripi_sha256_update(&sha, buf, body_bytes);
    tripi_sha256_final(&sha, calc);
    if (memcmp(calc, buf + body_bytes, TRIPI_SHA256_BYTES) != 0) {
        free(buf);
        mig_set_err(err_buf, err_cap, "SHA-256 checksum mismatch in \"%s\"", path);
        return TRIPI_RECALL_MIG_ERR_CORRUPT;
    }

    if (buf[0] != TRV_MAGIC_0 || buf[1] != TRV_MAGIC_1 ||
        buf[2] != TRV_MAGIC_2 || buf[3] != TRV_MAGIC_3) {
        free(buf);
        mig_set_err(err_buf, err_cap, "bad magic in \"%s\"", path);
        return TRIPI_RECALL_MIG_ERR_CORRUPT;
    }

    size_t off = 4u;
    uint32_t schema_v  = get_u32_le(buf + off); off += 4u;
    uint32_t sc_mode   = get_u32_le(buf + off); off += 4u;
    uint32_t dim       = get_u32_le(buf + off); off += 4u;
    uint32_t rec_cnt   = get_u32_le(buf + off); off += 4u;
    uint32_t uniq_docs = get_u32_le(buf + off); off += 4u;

    if (schema_v != TRV_SCHEMA_VERSION || dim == 0u || dim > TRIPI_RECALL_MIG_MAX_VECTOR_DIM) {
        free(buf);
        mig_set_err(err_buf, err_cap, "invalid header fields in \"%s\"", path);
        return TRIPI_RECALL_MIG_ERR_CORRUPT;
    }
    if (expected_dim > 0u && dim != expected_dim) {
        free(buf);
        mig_set_err(err_buf, err_cap, "partition \"%s\" dim=%u != expected %u",
                    path, dim, expected_dim);
        return TRIPI_RECALL_MIG_ERR_IDENTITY_MISMATCH;
    }

    char stored_key[TRIPI_RECALL_SCOPE_KEY_LEN];
    memcpy(stored_key, buf + off, TRIPI_RECALL_SCOPE_KEY_LEN - 1u);
    stored_key[TRIPI_RECALL_SCOPE_KEY_LEN - 1u] = '\0';
    off += 36u;

    TriPiRecallScope sc;
    memset(&sc, 0, sizeof(sc));
    sc.mode = (TriPiRecallScopeMode)sc_mode;
    memcpy(sc.tenant_id, buf + off, TRIPI_RECALL_TENANT_MAX_LEN);
    sc.tenant_id[TRIPI_RECALL_TENANT_MAX_LEN] = '\0';
    off += 64u;
    memcpy(sc.conv_id, buf + off, TRIPI_RECALL_CONV_MAX_LEN);
    sc.conv_id[TRIPI_RECALL_CONV_MAX_LEN] = '\0';
    off += 128u;

    if (!mig_scope_validate(&sc)) {
        free(buf);
        mig_set_err(err_buf, err_cap, "invalid scope header in \"%s\"", path);
        return TRIPI_RECALL_MIG_ERR_CORRUPT;
    }
    char derived_key[TRIPI_RECALL_SCOPE_KEY_LEN];
    if (mig_scope_derive_key(&sc, derived_key) != 0 || strcmp(derived_key, stored_key) != 0) {
        free(buf);
        mig_set_err(err_buf, err_cap, "tampered scope_key binding in \"%s\"", path);
        return TRIPI_RECALL_MIG_ERR_SCOPE_VIOLATION;
    }
    if (expected_scope_key_opt && strcmp(expected_scope_key_opt, stored_key) != 0) {
        free(buf);
        mig_set_err(err_buf, err_cap, "partition scope_key mismatch (expected %s, got %s)",
                    expected_scope_key_opt, stored_key);
        return TRIPI_RECALL_MIG_ERR_SCOPE_VIOLATION;
    }

    out_part->scope            = sc;
    memcpy(out_part->scope_key, stored_key, sizeof(stored_key));
    out_part->vector_dim       = dim;
    out_part->unique_doc_count = uniq_docs;
    if (rec_cnt > 0u) {
        out_part->records = (TrvRecord *)calloc(rec_cnt, sizeof(TrvRecord));
        if (!out_part->records) {
            free(buf);
            mig_set_err(err_buf, err_cap, "out of memory reading partition records");
            return TRIPI_RECALL_MIG_ERR_OOM;
        }
        out_part->cap_records = rec_cnt;
    }

    size_t vec_bytes = (size_t)dim * sizeof(float);
    for (uint32_t i = 0; i < rec_cnt; i++) {
        if (body_bytes - off < 20u) {
            free(buf);
            trv_partition_free(out_part);
            mig_set_err(err_buf, err_cap, "truncated record header in \"%s\"", path);
            return TRIPI_RECALL_MIG_ERR_CORRUPT;
        }
        int64_t  cid   = (int64_t)get_u64_le(buf + off); off += 8u;
        uint32_t dlen  = get_u32_le(buf + off);          off += 4u;
        uint32_t tlen  = get_u32_le(buf + off);          off += 4u;
        uint32_t flags = get_u32_le(buf + off);          off += 4u;

        if (dlen >= sizeof(out_part->records[i].doc_id) ||
            (size_t)dlen > body_bytes - off ||
            (size_t)tlen > body_bytes - off - (size_t)dlen ||
            vec_bytes > body_bytes - off - (size_t)dlen - (size_t)tlen) {
            free(buf);
            trv_partition_free(out_part);
            mig_set_err(err_buf, err_cap, "corrupt record bounds in \"%s\"", path);
            return TRIPI_RECALL_MIG_ERR_CORRUPT;
        }

        TrvRecord *r = &out_part->records[i];
        r->chunk_id    = cid;
        r->is_private  = ((flags & 1u) != 0u);
        r->is_episodic = ((flags & 2u) != 0u);
        memcpy(r->doc_id, buf + off, dlen);
        r->doc_id[dlen] = '\0';
        off += dlen;

        r->text = (char *)malloc((size_t)tlen + 1u);
        r->vec  = (float *)malloc(vec_bytes);
        if (!r->text || !r->vec) {
            free(buf);
            trv_partition_free(out_part);
            mig_set_err(err_buf, err_cap, "out of memory loading record[%u]", i);
            return TRIPI_RECALL_MIG_ERR_OOM;
        }
        if (tlen > 0u) memcpy(r->text, buf + off, tlen);
        r->text[tlen] = '\0';
        r->text_len   = tlen;
        off += tlen;

        for (uint32_t d = 0; d < dim; d++) {
            r->vec[d] = get_f32_le(buf + off);
            off += 4u;
        }
        out_part->n_records++;

        TriPiRecallMigrateStatus vst = validate_vector_values(
            r->vec, dim, check_norm ? norm_mode : TRIPI_RECALL_VEC_NORM_NONE,
            err_buf, err_cap);
        if (vst != TRIPI_RECALL_MIG_OK) {
            free(buf);
            trv_partition_free(out_part);
            return vst;
        }
    }

    free(buf);
    if (off != body_bytes) {
        trv_partition_free(out_part);
        mig_set_err(err_buf, err_cap, "trailing unconsumed bytes in \"%s\"", path);
        return TRIPI_RECALL_MIG_ERR_CORRUPT;
    }
    return TRIPI_RECALL_MIG_OK;
}

static void scope_partition_rel_path(const TriPiRecallScope *scope,
                                     const char scope_key[TRIPI_RECALL_SCOPE_KEY_LEN],
                                     char out_rel[256]) {
    if (scope->mode == TRIPI_RECALL_SCOPE_REPO) {
        snprintf(out_rel, 256u, "partitions/repo/vectors.trv");
    } else {
        snprintf(out_rel, 256u, "partitions/scopes/%s/vectors.trv", scope_key);
    }
}

/* ============================================================================
 * Scoped Vector Ranking Helper (Shared by Sanity Checks & Snapshot Reader)
 * ============================================================================ */
static int cmp_vec_hit_desc(const void *pa, const void *pb) {
    const TriPiRecallVecHit *a = (const TriPiRecallVecHit *)pa;
    const TriPiRecallVecHit *b = (const TriPiRecallVecHit *)pb;
    if (a->score > b->score) return -1;
    if (a->score < b->score) return  1;
    if (a->chunk_id < b->chunk_id) return -1;
    if (a->chunk_id > b->chunk_id) return  1;
    return strcmp(a->doc_id, b->doc_id);
}

static double dot_f64(const float *a, const float *b, uint32_t dim) {
    double s = 0.0;
    for (uint32_t i = 0; i < dim; i++) {
        s += (double)a[i] * (double)b[i];
    }
    return s;
}

static TriPiRecallMigrateStatus query_gen_dir_scoped(
    const char *gen_dir,
    const tripi_recall_vec_identity_t *identity,
    const TriPiRecallScope *scope,
    const float *query_vec,
    uint32_t query_dim,
    size_t top_k,
    TriPiRecallVecHit **out_hits,
    size_t *out_n_hits,
    char *err_buf,
    size_t err_cap
) {
    *out_hits   = NULL;
    *out_n_hits = 0u;

    if (!gen_dir || !identity || !scope || !query_vec || top_k == 0u) {
        mig_set_err(err_buf, err_cap, "invalid scoped vector query args");
        return TRIPI_RECALL_MIG_ERR_INVAL;
    }
    if (!mig_scope_validate(scope)) {
        mig_set_err(err_buf, err_cap, "invalid query scope");
        return TRIPI_RECALL_MIG_ERR_SCOPE_VIOLATION;
    }
    if (query_dim != identity->vector_dim) {
        mig_set_err(err_buf, err_cap, "query_dim=%u != index vector_dim=%u",
                    query_dim, identity->vector_dim);
        return TRIPI_RECALL_MIG_ERR_IDENTITY_MISMATCH;
    }
    for (uint32_t d = 0; d < query_dim; d++) {
        if (!isfinite((double)query_vec[d])) {
            mig_set_err(err_buf, err_cap, "query vector contains non-finite value at dim[%u]", d);
            return TRIPI_RECALL_MIG_ERR_NONFINITE;
        }
    }

    /* Search ONLY the authorized scope partition (+ trusted repo iff scope->allow_repo) */
    TriPiRecallScope to_search[2];
    size_t n_search = 0u;
    to_search[n_search++] = *scope;
    if (mig_scope_is_private(scope) && scope->allow_repo) {
        TriPiRecallScope repo_sc;
        memset(&repo_sc, 0, sizeof(repo_sc));
        repo_sc.mode       = TRIPI_RECALL_SCOPE_REPO;
        repo_sc.allow_repo = true;
        to_search[n_search++] = repo_sc;
    }

    TriPiRecallVecHit *all_hits = NULL;
    size_t             n_all    = 0u;
    size_t             cap_all  = 0u;

    for (size_t s = 0; s < n_search; s++) {
        char skey[TRIPI_RECALL_SCOPE_KEY_LEN];
        if (mig_scope_derive_key(&to_search[s], skey) != 0) continue;

        char rel[256], full[2048];
        scope_partition_rel_path(&to_search[s], skey, rel);
        if (mig_path_join(full, sizeof(full), gen_dir, rel) != 0) {
            tripi_recall_vec_hits_free(all_hits, n_all);
            mig_set_err(err_buf, err_cap, "partition path too long");
            return TRIPI_RECALL_MIG_ERR_INVAL;
        }

        TrvPartition part;
        TriPiRecallMigrateStatus rst = trv_read_file(
            full, identity->vector_dim, skey, identity->normalization_mode, false,
            &part, err_buf, err_cap);
        if (rst == TRIPI_RECALL_MIG_ERR_NOT_FOUND) {
            continue; /* Partition has no records yet */
        }
        if (rst != TRIPI_RECALL_MIG_OK) {
            tripi_recall_vec_hits_free(all_hits, n_all);
            return rst;
        }

        if (part.n_records > 0u) {
            if (n_all + part.n_records > cap_all) {
                size_t nc = cap_all ? cap_all * 2u : 16u;
                while (nc < n_all + part.n_records) nc *= 2u;
                TriPiRecallVecHit *nh = (TriPiRecallVecHit *)realloc(
                    all_hits, nc * sizeof(TriPiRecallVecHit));
                if (!nh) {
                    trv_partition_free(&part);
                    tripi_recall_vec_hits_free(all_hits, n_all);
                    mig_set_err(err_buf, err_cap, "out of memory collecting vector hits");
                    return TRIPI_RECALL_MIG_ERR_OOM;
                }
                all_hits = nh;
                cap_all  = nc;
            }
            for (size_t i = 0; i < part.n_records; i++) {
                const TrvRecord *r = &part.records[i];
                double sc = dot_f64(query_vec, r->vec, query_dim);
                if (!isfinite(sc)) {
                    trv_partition_free(&part);
                    tripi_recall_vec_hits_free(all_hits, n_all);
                    mig_set_err(err_buf, err_cap, "non-finite similarity score");
                    return TRIPI_RECALL_MIG_ERR_NONFINITE;
                }
                TriPiRecallVecHit *h = &all_hits[n_all];
                memset(h, 0, sizeof(*h));
                snprintf(h->doc_id, sizeof(h->doc_id), "%s", r->doc_id);
                h->chunk_id   = r->chunk_id;
                h->score      = sc;
                memcpy(h->scope_key, part.scope_key, sizeof(h->scope_key));
                h->is_private = r->is_private;
                h->text       = (char *)malloc(r->text_len + 1u);
                if (!h->text) {
                    trv_partition_free(&part);
                    tripi_recall_vec_hits_free(all_hits, n_all);
                    mig_set_err(err_buf, err_cap, "out of memory copying hit text");
                    return TRIPI_RECALL_MIG_ERR_OOM;
                }
                if (r->text_len > 0u && r->text) memcpy(h->text, r->text, r->text_len);
                h->text[r->text_len] = '\0';
                h->text_len          = r->text_len;
                n_all++;
            }
        }
        trv_partition_free(&part);
    }

    if (n_all == 0u) {
        free(all_hits);
        return TRIPI_RECALL_MIG_OK;
    }

    qsort(all_hits, n_all, sizeof(TriPiRecallVecHit), cmp_vec_hit_desc);

    size_t keep = (top_k < n_all) ? top_k : n_all;
    for (size_t i = keep; i < n_all; i++) {
        free(all_hits[i].text);
    }
    *out_hits   = all_hits;
    *out_n_hits = keep;
    return TRIPI_RECALL_MIG_OK;
}

/* ============================================================================
 * Active Generation Document Extraction (for read_from_active_gen migration)
 * ============================================================================ */
typedef struct {
    TriPiRecallMigrateDoc *docs;
    char                 **owned_doc_ids;
    char                 **owned_texts;
    size_t                 n_docs;
    size_t                 cap_docs;
} OwnedDocList;

static void owned_doc_list_free(OwnedDocList *list) {
    if (!list) return;
    for (size_t i = 0; i < list->n_docs; i++) {
        if (list->owned_doc_ids) free(list->owned_doc_ids[i]);
        if (list->owned_texts)   free(list->owned_texts[i]);
    }
    free(list->docs);
    free(list->owned_doc_ids);
    free(list->owned_texts);
    memset(list, 0, sizeof(*list));
}

static TriPiRecallMigrateStatus load_docs_from_gen_dir(
    const char *gen_dir,
    OwnedDocList *out_list,
    char *err_buf,
    size_t err_cap
) {
    memset(out_list, 0, sizeof(*out_list));

    char man_path[2048];
    if (mig_path_join(man_path, sizeof(man_path), gen_dir, "manifest.json") != 0) {
        mig_set_err(err_buf, err_cap, "generation path too long");
        return TRIPI_RECALL_MIG_ERR_INVAL;
    }
    uint8_t *buf = NULL;
    size_t   len = 0u;
    int      io_err = 0;
    if (read_file_bounded(man_path, MIG_MAX_JSON_BYTES, &buf, &len, &io_err) != 0) {
        mig_set_err(err_buf, err_cap, "failed to read active generation manifest \"%s\"", man_path);
        return (io_err == ENOENT) ? TRIPI_RECALL_MIG_ERR_NOT_FOUND : TRIPI_RECALL_MIG_ERR_IO;
    }

    char jerr[192] = {0};
    TriPiJson *root = tripi_json_parse_ex((const char *)buf, len, TRIPI_JSON_PARSE_STRICT,
                                          jerr, sizeof(jerr));
    free(buf);
    if (!root || root->type != TRIPI_JSON_OBJECT) {
        tripi_json_free(root);
        mig_set_err(err_buf, err_cap, "corrupt active generation manifest: %s", jerr);
        return TRIPI_RECALL_MIG_ERR_CORRUPT;
    }

    const TriPiJson *jscopes = tripi_json_get(root, "scopes");
    if (!jscopes || jscopes->type != TRIPI_JSON_ARRAY) {
        tripi_json_free(root);
        mig_set_err(err_buf, err_cap, "manifest missing scopes array");
        return TRIPI_RECALL_MIG_ERR_CORRUPT;
    }

    for (size_t s = 0; s < jscopes->v.arr.len; s++) {
        const TriPiJson *sc_obj = jscopes->v.arr.items[s];
        char rel[256], skey[TRIPI_RECALL_SCOPE_KEY_LEN];
        if (!sc_obj || sc_obj->type != TRIPI_JSON_OBJECT ||
            !json_copy_req_str(sc_obj, "rel_path", rel, sizeof(rel)) ||
            !json_copy_req_str(sc_obj, "scope_key", skey, sizeof(skey)) ||
            !rel_path_safe(rel)) {
            tripi_json_free(root);
            owned_doc_list_free(out_list);
            mig_set_err(err_buf, err_cap, "corrupt scope entry[%zu] in manifest", s);
            return TRIPI_RECALL_MIG_ERR_CORRUPT;
        }

        char full[2048];
        if (mig_path_join(full, sizeof(full), gen_dir, rel) != 0) {
            tripi_json_free(root);
            owned_doc_list_free(out_list);
            mig_set_err(err_buf, err_cap, "partition path too long");
            return TRIPI_RECALL_MIG_ERR_INVAL;
        }
        TrvPartition part;
        TriPiRecallMigrateStatus rst = trv_read_file(
            full, 0u, skey, TRIPI_RECALL_VEC_NORM_NONE, false, &part, err_buf, err_cap);
        if (rst != TRIPI_RECALL_MIG_OK) {
            tripi_json_free(root);
            owned_doc_list_free(out_list);
            return rst;
        }

        for (size_t i = 0; i < part.n_records; i++) {
            const TrvRecord *r = &part.records[i];
            if (out_list->n_docs >= out_list->cap_docs) {
                size_t nc = out_list->cap_docs ? out_list->cap_docs * 2u : 16u;
                TriPiRecallMigrateDoc *nd = (TriPiRecallMigrateDoc *)realloc(
                    out_list->docs, nc * sizeof(TriPiRecallMigrateDoc));
                char **nid = (char **)realloc(out_list->owned_doc_ids, nc * sizeof(char *));
                char **ntx = (char **)realloc(out_list->owned_texts, nc * sizeof(char *));
                if (!nd || !nid || !ntx) {
                    if (nd)  out_list->docs          = nd;
                    if (nid) out_list->owned_doc_ids = nid;
                    if (ntx) out_list->owned_texts   = ntx;
                    trv_partition_free(&part);
                    tripi_json_free(root);
                    owned_doc_list_free(out_list);
                    mig_set_err(err_buf, err_cap, "out of memory loading active generation docs");
                    return TRIPI_RECALL_MIG_ERR_OOM;
                }
                out_list->docs          = nd;
                out_list->owned_doc_ids = nid;
                out_list->owned_texts   = ntx;
                out_list->cap_docs      = nc;
            }
            char *did = strdup(r->doc_id);
            char *txt = (char *)malloc(r->text_len + 1u);
            if (!did || !txt) {
                free(did);
                free(txt);
                trv_partition_free(&part);
                tripi_json_free(root);
                owned_doc_list_free(out_list);
                mig_set_err(err_buf, err_cap, "out of memory cloning active generation doc");
                return TRIPI_RECALL_MIG_ERR_OOM;
            }
            if (r->text_len > 0u && r->text) memcpy(txt, r->text, r->text_len);
            txt[r->text_len] = '\0';

            size_t idx = out_list->n_docs++;
            out_list->owned_doc_ids[idx]    = did;
            out_list->owned_texts[idx]      = txt;
            out_list->docs[idx].scope       = part.scope;
            out_list->docs[idx].doc_id      = did;
            out_list->docs[idx].chunk_id    = r->chunk_id;
            out_list->docs[idx].text        = txt;
            out_list->docs[idx].text_len    = r->text_len;
            out_list->docs[idx].is_episodic = r->is_episodic;
        }
        trv_partition_free(&part);
    }

    tripi_json_free(root);
    return TRIPI_RECALL_MIG_OK;
}

/* ============================================================================
 * Atomic Side-by-Side Migration Workflow (tripi_recall_migrate_run)
 * ============================================================================ */
void tripi_recall_migrate_request_init(TriPiRecallMigrateRequest *req) {
    if (!req) return;
    memset(req, 0, sizeof(*req));
    tripi_recall_vec_identity_init(&req->target_identity);
    req->encode_batch_size = TRIPI_RECALL_MIG_DEFAULT_BATCH_SIZE;
    req->auto_self_sanity  = true;
}

typedef struct {
    TrvPartition part;
    char         rel_path[256];
    char         file_sha256[TRIPI_SHA256_HEX];
} StagedScopeBucket;

static void staged_buckets_free(StagedScopeBucket *buckets, size_t n) {
    if (!buckets) return;
    for (size_t i = 0; i < n; i++) {
        trv_partition_free(&buckets[i].part);
    }
    free(buckets);
}

TriPiRecallMigrateStatus tripi_recall_migrate_run(
    const TriPiRecallMigrateRequest *req,
    TriPiRecallMigrateReport *out_report,
    char *err_buf,
    size_t err_cap
) {
    if (out_report) memset(out_report, 0, sizeof(*out_report));
    if (!req || !req->index_root || !req->index_root[0] || !req->encoder_fn) {
        mig_set_err(err_buf, err_cap, "migrate_run requires index_root and isolated encoder_fn");
        return TRIPI_RECALL_MIG_ERR_INVAL;
    }

    TriPiRecallMigrateStatus vst = tripi_recall_vec_identity_validate(
        &req->target_identity, err_buf, err_cap);
    if (vst != TRIPI_RECALL_MIG_OK) return vst;

    char target_id_sha[TRIPI_SHA256_HEX];
    if (tripi_recall_vec_identity_digest(&req->target_identity, target_id_sha) != 0) {
        mig_set_err(err_buf, err_cap, "failed to compute target identity digest");
        return TRIPI_RECALL_MIG_ERR_INVAL;
    }

    int lock_fd = acquire_migrate_lock(req->index_root, err_buf, err_cap);
    if (lock_fd < 0) return TRIPI_RECALL_MIG_ERR_IO;

    OwnedDocList       active_docs;
    StagedScopeBucket *buckets   = NULL;
    size_t             n_buckets = 0u;
    size_t             cap_buckets = 0u;
    char               staged_dir[1280] = {0};
    char               final_gen_dir[1280] = {0};
    bool               moved_to_final = false;
    TriPiRecallMigrateStatus ret = TRIPI_RECALL_MIG_OK;
    memset(&active_docs, 0, sizeof(active_docs));

    /* 1. Inspect existing active generation (if any) without mutating it */
    CurrentGenPointer prev_ptr;
    bool              has_prev = false;
    uint64_t          next_gen = 1u;

    TriPiRecallMigrateStatus pst = read_current_gen_ptr(req->index_root, &prev_ptr, err_buf, err_cap);
    if (pst == TRIPI_RECALL_MIG_OK) {
        has_prev = true;
        uint64_t max_g = (prev_ptr.active_generation >= prev_ptr.previous_generation)
                       ? prev_ptr.active_generation : prev_ptr.previous_generation;
        next_gen = max_g + 1u;
    } else if (pst != TRIPI_RECALL_MIG_ERR_NOT_FOUND) {
        ret = pst;
        goto cleanup;
    }

    /* Resolve source document list */
    const TriPiRecallMigrateDoc *src_docs = req->docs;
    size_t                       n_src    = req->n_docs;
    if (req->read_from_active_gen) {
        if (!has_prev) {
            mig_set_err(err_buf, err_cap,
                        "read_from_active_gen requested but no active versioned generation exists");
            ret = TRIPI_RECALL_MIG_ERR_NOT_FOUND;
            goto cleanup;
        }
        char prev_full[2048];
        if (mig_path_join(prev_full, sizeof(prev_full), req->index_root, prev_ptr.active_dir) != 0) {
            mig_set_err(err_buf, err_cap, "active generation path too long");
            ret = TRIPI_RECALL_MIG_ERR_INVAL;
            goto cleanup;
        }
        ret = load_docs_from_gen_dir(prev_full, &active_docs, err_buf, err_cap);
        if (ret != TRIPI_RECALL_MIG_OK) goto cleanup;
        src_docs = active_docs.docs;
        n_src    = active_docs.n_docs;
    }

    if (!src_docs || n_src == 0u) {
        mig_set_err(err_buf, err_cap, "migration requires at least one source document");
        ret = TRIPI_RECALL_MIG_ERR_INVAL;
        goto cleanup;
    }

    /* 2. Partition source documents strictly by R2 scope key (preserving scope isolation!) */
    size_t repo_doc_cnt = 0u;
    size_t priv_doc_cnt = 0u;

    for (size_t i = 0; i < n_src; i++) {
        const TriPiRecallMigrateDoc *d = &src_docs[i];
        if (!mig_scope_validate(&d->scope)) {
            mig_set_err(err_buf, err_cap, "source doc[%zu] has invalid R2 scope", i);
            ret = TRIPI_RECALL_MIG_ERR_SCOPE_VIOLATION;
            goto cleanup;
        }
        if (!d->doc_id || !d->doc_id[0] || strlen(d->doc_id) >= 128u) {
            mig_set_err(err_buf, err_cap, "source doc[%zu] has missing or oversized doc_id", i);
            ret = TRIPI_RECALL_MIG_ERR_INVAL;
            goto cleanup;
        }
        if (d->is_episodic) {
            if (!mig_scope_is_private(&d->scope)) {
                mig_set_err(err_buf, err_cap, "episodic doc[%zu] forbidden in trusted REPO scope", i);
                ret = TRIPI_RECALL_MIG_ERR_SCOPE_VIOLATION;
                goto cleanup;
            }
        } else {
            if (mig_doc_id_has_reserved_ep(d->doc_id)) {
                mig_set_err(err_buf, err_cap, "source doc[%zu] \"%s\" uses reserved ep:: prefix",
                            i, d->doc_id);
                ret = TRIPI_RECALL_MIG_ERR_SCOPE_VIOLATION;
                goto cleanup;
            }
        }
        if (d->text_len > 0u && !d->text) {
            mig_set_err(err_buf, err_cap, "source doc[%zu] has NULL text", i);
            ret = TRIPI_RECALL_MIG_ERR_INVAL;
            goto cleanup;
        }

        char skey[TRIPI_RECALL_SCOPE_KEY_LEN];
        if (mig_scope_derive_key(&d->scope, skey) != 0) {
            mig_set_err(err_buf, err_cap, "failed to derive scope key for doc[%zu]", i);
            ret = TRIPI_RECALL_MIG_ERR_SCOPE_VIOLATION;
            goto cleanup;
        }

        StagedScopeBucket *b = NULL;
        for (size_t bi = 0; bi < n_buckets; bi++) {
            if (strcmp(buckets[bi].part.scope_key, skey) == 0) {
                b = &buckets[bi];
                break;
            }
        }
        if (!b) {
            if (n_buckets >= cap_buckets) {
                size_t nc = cap_buckets ? cap_buckets * 2u : 8u;
                StagedScopeBucket *nb = (StagedScopeBucket *)realloc(
                    buckets, nc * sizeof(StagedScopeBucket));
                if (!nb) {
                    mig_set_err(err_buf, err_cap, "out of memory allocating scope buckets");
                    ret = TRIPI_RECALL_MIG_ERR_OOM;
                    goto cleanup;
                }
                buckets     = nb;
                cap_buckets = nc;
            }
            b = &buckets[n_buckets++];
            memset(b, 0, sizeof(*b));
            b->part.scope      = d->scope;
            b->part.vector_dim = req->target_identity.vector_dim;
            memcpy(b->part.scope_key, skey, sizeof(skey));
            scope_partition_rel_path(&d->scope, skey, b->rel_path);
        }

        if (b->part.n_records >= b->part.cap_records) {
            size_t nc = b->part.cap_records ? b->part.cap_records * 2u : 16u;
            TrvRecord *nr = (TrvRecord *)realloc(b->part.records, nc * sizeof(TrvRecord));
            if (!nr) {
                mig_set_err(err_buf, err_cap, "out of memory growing scope partition");
                ret = TRIPI_RECALL_MIG_ERR_OOM;
                goto cleanup;
            }
            b->part.records     = nr;
            b->part.cap_records = nc;
        }

        TrvRecord *r = &b->part.records[b->part.n_records];
        memset(r, 0, sizeof(*r));
        r->chunk_id    = d->chunk_id;
        r->is_private  = mig_scope_is_private(&d->scope);
        r->is_episodic = d->is_episodic;
        snprintf(r->doc_id, sizeof(r->doc_id), "%s", d->doc_id);
        r->text = (char *)malloc(d->text_len + 1u);
        if (!r->text) {
            mig_set_err(err_buf, err_cap, "out of memory copying doc text");
            ret = TRIPI_RECALL_MIG_ERR_OOM;
            goto cleanup;
        }
        if (d->text_len > 0u && d->text) memcpy(r->text, d->text, d->text_len);
        r->text[d->text_len] = '\0';
        r->text_len          = d->text_len;
        b->part.n_records++;

        if (r->is_private) priv_doc_cnt++;
        else repo_doc_cnt++;
    }

    /* 3. Create isolated staging directory beside the live index */
    uint64_t seq = atomic_fetch_add_explicit(&g_mig_tmp_seq, 1u, memory_order_relaxed);
    snprintf(staged_dir, sizeof(staged_dir), "%s/staging/stage-%06llu-%ld-%llu",
             req->index_root, (unsigned long long)next_gen, (long)getpid(), (unsigned long long)seq);
    if (mkdir_p(staged_dir) != 0) {
        mig_set_err(err_buf, err_cap, "failed to create staging dir \"%s\"", staged_dir);
        ret = TRIPI_RECALL_MIG_ERR_IO;
        goto cleanup;
    }

    /* 4. Encode every scope partition via isolated encoder callback (with cancellation checks) */
    size_t batch_sz = req->encode_batch_size ? req->encode_batch_size : TRIPI_RECALL_MIG_DEFAULT_BATCH_SIZE;
    if (batch_sz > 256u) batch_sz = 256u;
    uint32_t dim = req->target_identity.vector_dim;

    const char **batch_texts = (const char **)malloc(batch_sz * sizeof(char *));
    size_t      *batch_lens  = (size_t *)malloc(batch_sz * sizeof(size_t));
    float       *batch_vecs  = (float *)malloc(batch_sz * (size_t)dim * sizeof(float));
    if (!batch_texts || !batch_lens || !batch_vecs) {
        free(batch_texts); free(batch_lens); free(batch_vecs);
        mig_set_err(err_buf, err_cap, "out of memory allocating migration encoding batch");
        ret = TRIPI_RECALL_MIG_ERR_OOM;
        goto cleanup;
    }

    for (size_t bi = 0; bi < n_buckets; bi++) {
        StagedScopeBucket *b = &buckets[bi];
        for (size_t off = 0; off < b->part.n_records; off += batch_sz) {
            if (req->cancel_fn && req->cancel_fn(req->cancel_ctx)) {
                free(batch_texts); free(batch_lens); free(batch_vecs);
                mig_set_err(err_buf, err_cap, "migration cancelled mid-build; live index untouched");
                ret = TRIPI_RECALL_MIG_ERR_CANCELLED;
                goto cleanup;
            }
            size_t n_cur = b->part.n_records - off;
            if (n_cur > batch_sz) n_cur = batch_sz;
            for (size_t k = 0; k < n_cur; k++) {
                batch_texts[k] = b->part.records[off + k].text;
                batch_lens[k]  = b->part.records[off + k].text_len;
            }

            char eerr[192] = {0};
            int erc = req->encoder_fn(req->encoder_ctx, batch_texts, batch_lens, n_cur,
                                      dim, batch_vecs, eerr, sizeof(eerr));
            if (erc != 0) {
                free(batch_texts); free(batch_lens); free(batch_vecs);
                mig_set_err(err_buf, err_cap, "isolated encoder failed during migration: %s",
                            eerr[0] ? eerr : "encoder error");
                ret = TRIPI_RECALL_MIG_ERR_ENCODER;
                goto cleanup;
            }

            for (size_t k = 0; k < n_cur; k++) {
                const float *v = batch_vecs + k * (size_t)dim;
                ret = validate_vector_values(v, dim, req->target_identity.normalization_mode,
                                             err_buf, err_cap);
                if (ret != TRIPI_RECALL_MIG_OK) {
                    free(batch_texts); free(batch_lens); free(batch_vecs);
                    goto cleanup;
                }
                float *dst_v = (float *)malloc((size_t)dim * sizeof(float));
                if (!dst_v) {
                    free(batch_texts); free(batch_lens); free(batch_vecs);
                    mig_set_err(err_buf, err_cap, "out of memory storing encoded vector");
                    ret = TRIPI_RECALL_MIG_ERR_OOM;
                    goto cleanup;
                }
                memcpy(dst_v, v, (size_t)dim * sizeof(float));
                b->part.records[off + k].vec = dst_v;
            }
        }

        /* Write partition file inside staging directory */
        char part_full[2048];
        if (mig_path_join(part_full, sizeof(part_full), staged_dir, b->rel_path) != 0) {
            free(batch_texts); free(batch_lens); free(batch_vecs);
            mig_set_err(err_buf, err_cap, "staged partition path too long");
            ret = TRIPI_RECALL_MIG_ERR_INVAL;
            goto cleanup;
        }
        char *slash = strrchr(part_full, '/');
        if (slash) {
            *slash = '\0';
            if (mkdir_p(part_full) != 0) {
                free(batch_texts); free(batch_lens); free(batch_vecs);
                mig_set_err(err_buf, err_cap, "failed to create staged partition dir");
                ret = TRIPI_RECALL_MIG_ERR_IO;
                goto cleanup;
            }
            *slash = '/';
        }

        ret = trv_write_file(part_full, &b->part, b->file_sha256, err_buf, err_cap);
        if (ret != TRIPI_RECALL_MIG_OK) {
            free(batch_texts); free(batch_lens); free(batch_vecs);
            goto cleanup;
        }
    }

    free(batch_texts);
    free(batch_lens);
    free(batch_vecs);

    /* 5. Write staged vec_identity.json and manifest.json */
    char staged_id_path[2048];
    if (mig_path_join(staged_id_path, sizeof(staged_id_path), staged_dir, "vec_identity.json") != 0) {
        mig_set_err(err_buf, err_cap, "staged vec_identity path too long");
        ret = TRIPI_RECALL_MIG_ERR_INVAL;
        goto cleanup;
    }
    ret = tripi_recall_vec_identity_write(staged_id_path, &req->target_identity, err_buf, err_cap);
    if (ret != TRIPI_RECALL_MIG_OK) goto cleanup;

    {
        TriPiJsonBuf jb;
        tripi_jb_init(&jb, 1024u);
        tripi_jb_printf(&jb,
                        "{\"schema_version\":%u,\"generation\":%llu,\"identity_sha256\":",
                        TRIPI_RECALL_VEC_SCHEMA_VERSION, (unsigned long long)next_gen);
        tripi_jb_cstr(&jb, target_id_sha);
        tripi_jb_printf(&jb,
                        ",\"total_records\":%zu,\"repo_records\":%zu,\"private_records\":%zu,\"scopes\":[",
                        n_src, repo_doc_cnt, priv_doc_cnt);
        for (size_t bi = 0; bi < n_buckets; bi++) {
            const StagedScopeBucket *b = &buckets[bi];
            uint32_t udocs = count_unique_docs(b->part.records, b->part.n_records);
            if (bi > 0u) tripi_jb_putc(&jb, ',');
            tripi_jb_printf(&jb, "{\"scope_mode\":%u,\"scope_key\":", (unsigned)b->part.scope.mode);
            tripi_jb_cstr(&jb, b->part.scope_key);
            tripi_jb_puts(&jb, ",\"rel_path\":");
            tripi_jb_cstr(&jb, b->rel_path);
            tripi_jb_printf(&jb, ",\"record_count\":%zu,\"doc_count\":%u,\"file_sha256\":",
                            b->part.n_records, udocs);
            tripi_jb_cstr(&jb, b->file_sha256);
            tripi_jb_putc(&jb, '}');
        }
        tripi_jb_puts(&jb, "]}\n");

        char man_path[2048];
        if (mig_path_join(man_path, sizeof(man_path), staged_dir, "manifest.json") != 0) {
            tripi_jb_free(&jb);
            mig_set_err(err_buf, err_cap, "staged manifest path too long");
            ret = TRIPI_RECALL_MIG_ERR_INVAL;
            goto cleanup;
        }
        int wrc = atomic_write_file(man_path, jb.buf, jb.len, err_buf, err_cap);
        tripi_jb_free(&jb);
        if (wrc != 0) {
            ret = TRIPI_RECALL_MIG_ERR_IO;
            goto cleanup;
        }
    }

    if (req->stage_hook_fn) {
        if (req->stage_hook_fn(req->stage_hook_ctx, TRIPI_RECALL_MIG_STAGE_ENCODED,
                               next_gen, staged_dir) != 0) {
            mig_set_err(err_buf, err_cap, "migration aborted at STAGE_ENCODED; live index untouched");
            ret = TRIPI_RECALL_MIG_ERR_CANCELLED;
            goto cleanup;
        }
    }

    /* 6. Pre-swap verification: reload & verify identity, counts, checksums, norms & sanity probes */
    {
        tripi_recall_vec_identity_t verify_id;
        ret = tripi_recall_vec_identity_read(staged_id_path, &verify_id, err_buf, err_cap);
        if (ret != TRIPI_RECALL_MIG_OK) goto cleanup;
        uint32_t mbits = 0u;
        ret = tripi_recall_vec_identity_compare(&verify_id, &req->target_identity,
                                                &mbits, err_buf, err_cap);
        if (ret != TRIPI_RECALL_MIG_OK) goto cleanup;

        size_t verified_total = 0u;
        for (size_t bi = 0; bi < n_buckets; bi++) {
            char part_full[2048];
            if (mig_path_join(part_full, sizeof(part_full), staged_dir, buckets[bi].rel_path) != 0) {
                mig_set_err(err_buf, err_cap, "staged partition path too long");
                ret = TRIPI_RECALL_MIG_ERR_INVAL;
                goto cleanup;
            }
            TrvPartition check_part;
            ret = trv_read_file(part_full, dim, buckets[bi].part.scope_key,
                                req->target_identity.normalization_mode, true,
                                &check_part, err_buf, err_cap);
            if (ret != TRIPI_RECALL_MIG_OK) goto cleanup;
            if (check_part.n_records != buckets[bi].part.n_records) {
                trv_partition_free(&check_part);
                mig_set_err(err_buf, err_cap, "staged record count mismatch in scope %s",
                            buckets[bi].part.scope_key);
                ret = TRIPI_RECALL_MIG_ERR_COUNT_MISMATCH;
                goto cleanup;
            }
            verified_total += check_part.n_records;
            trv_partition_free(&check_part);
        }
        if (verified_total != n_src) {
            mig_set_err(err_buf, err_cap, "staged total record count %zu != expected %zu",
                        verified_total, n_src);
            ret = TRIPI_RECALL_MIG_ERR_COUNT_MISMATCH;
            goto cleanup;
        }
    }

    size_t probes_passed = 0u;
    float *probe_vec = (float *)malloc((size_t)dim * sizeof(float));
    if (!probe_vec) {
        mig_set_err(err_buf, err_cap, "out of memory allocating sanity probe vector");
        ret = TRIPI_RECALL_MIG_ERR_OOM;
        goto cleanup;
    }

    if (req->sanity_probes && req->n_sanity_probes > 0u) {
        for (size_t pi = 0; pi < req->n_sanity_probes; pi++) {
            const TriPiRecallSanityProbe *pr = &req->sanity_probes[pi];
            if (!pr->query_text || !pr->expected_doc_id) {
                free(probe_vec);
                mig_set_err(err_buf, err_cap, "invalid sanity probe[%zu]", pi);
                ret = TRIPI_RECALL_MIG_ERR_INVAL;
                goto cleanup;
            }
            const char *qarr[1] = { pr->query_text };
            size_t      larr[1] = { pr->query_len };
            char eerr[192] = {0};
            if (req->encoder_fn(req->encoder_ctx, qarr, larr, 1u, dim,
                                probe_vec, eerr, sizeof(eerr)) != 0) {
                free(probe_vec);
                mig_set_err(err_buf, err_cap, "sanity probe[%zu] encode failed: %s", pi, eerr);
                ret = TRIPI_RECALL_MIG_ERR_SANITY_FAILED;
                goto cleanup;
            }
            ret = validate_vector_values(probe_vec, dim, req->target_identity.normalization_mode,
                                         err_buf, err_cap);
            if (ret != TRIPI_RECALL_MIG_OK) {
                free(probe_vec);
                goto cleanup;
            }

            size_t max_r = (pr->max_rank > 0) ? (size_t)pr->max_rank : 1u;
            TriPiRecallVecHit *hits = NULL;
            size_t             nh   = 0u;
            ret = query_gen_dir_scoped(staged_dir, &req->target_identity, &pr->scope,
                                       probe_vec, dim, max_r, &hits, &nh, err_buf, err_cap);
            if (ret != TRIPI_RECALL_MIG_OK) {
                free(probe_vec);
                goto cleanup;
            }

            bool found = false;
            for (size_t hi = 0; hi < nh; hi++) {
                if (strcmp(hits[hi].doc_id, pr->expected_doc_id) == 0 &&
                    hits[hi].score >= pr->min_score) {
                    found = true;
                    break;
                }
            }
            tripi_recall_vec_hits_free(hits, nh);
            if (!found) {
                free(probe_vec);
                mig_set_err(err_buf, err_cap,
                            "reference retrieval sanity probe[%zu] failed: expected doc \"%s\" within top-%zu",
                            pi, pr->expected_doc_id, max_r);
                ret = TRIPI_RECALL_MIG_ERR_SANITY_FAILED;
                goto cleanup;
            }
            probes_passed++;
        }
    } else if (req->auto_self_sanity) {
        for (size_t bi = 0; bi < n_buckets; bi++) {
            const TrvPartition *p = &buckets[bi].part;
            if (p->n_records == 0u) continue;
            const TrvRecord *r0 = &p->records[0];
            const char *qarr[1] = { r0->text };
            size_t      larr[1] = { r0->text_len };
            char eerr[192] = {0};
            if (req->encoder_fn(req->encoder_ctx, qarr, larr, 1u, dim,
                                probe_vec, eerr, sizeof(eerr)) != 0) {
                free(probe_vec);
                mig_set_err(err_buf, err_cap, "auto self-sanity encode failed: %s", eerr);
                ret = TRIPI_RECALL_MIG_ERR_SANITY_FAILED;
                goto cleanup;
            }
            TriPiRecallScope exact_sc = p->scope;
            exact_sc.allow_repo = (p->scope.mode == TRIPI_RECALL_SCOPE_REPO);
            size_t top_k = (p->n_records < 3u) ? p->n_records : 3u;
            TriPiRecallVecHit *hits = NULL;
            size_t             nh   = 0u;
            ret = query_gen_dir_scoped(staged_dir, &req->target_identity, &exact_sc,
                                       probe_vec, dim, top_k, &hits, &nh, err_buf, err_cap);
            if (ret != TRIPI_RECALL_MIG_OK) {
                free(probe_vec);
                goto cleanup;
            }
            bool found = false;
            for (size_t hi = 0; hi < nh; hi++) {
                if (strcmp(hits[hi].doc_id, r0->doc_id) == 0) {
                    if (req->target_identity.normalization_mode != TRIPI_RECALL_VEC_NORM_L2 ||
                        hits[hi].score >= 0.5) {
                        found = true;
                        break;
                    }
                }
            }
            tripi_recall_vec_hits_free(hits, nh);
            if (!found) {
                free(probe_vec);
                mig_set_err(err_buf, err_cap,
                            "auto self-sanity retrieval check failed for scope %s doc \"%s\"",
                            p->scope_key, r0->doc_id);
                ret = TRIPI_RECALL_MIG_ERR_SANITY_FAILED;
                goto cleanup;
            }
            probes_passed++;
        }
    }
    free(probe_vec);

    if (req->stage_hook_fn) {
        if (req->stage_hook_fn(req->stage_hook_ctx, TRIPI_RECALL_MIG_STAGE_VALIDATED,
                               next_gen, staged_dir) != 0) {
            mig_set_err(err_buf, err_cap, "migration aborted at STAGE_VALIDATED; live index untouched");
            ret = TRIPI_RECALL_MIG_ERR_CANCELLED;
            goto cleanup;
        }
    }

    /* 7. Publish immutable generation directory via atomic rename */
    char gens_dir[1280];
    snprintf(gens_dir, sizeof(gens_dir), "%s/gens", req->index_root);
    if (mkdir_p(gens_dir) != 0) {
        mig_set_err(err_buf, err_cap, "failed to create gens dir");
        ret = TRIPI_RECALL_MIG_ERR_IO;
        goto cleanup;
    }

    char rel_gen_dir[128];
    snprintf(rel_gen_dir, sizeof(rel_gen_dir), "gens/gen-%06llu", (unsigned long long)next_gen);
    snprintf(final_gen_dir, sizeof(final_gen_dir), "%s/%s", req->index_root, rel_gen_dir);

    if (rename(staged_dir, final_gen_dir) != 0) {
        mig_set_err(err_buf, err_cap, "failed to publish staged generation to \"%s\": %s",
                    final_gen_dir, strerror(errno));
        ret = TRIPI_RECALL_MIG_ERR_IO;
        goto cleanup;
    }
    fsync_dir_path(gens_dir);
    moved_to_final = true;

    if (req->stage_hook_fn) {
        if (req->stage_hook_fn(req->stage_hook_ctx, TRIPI_RECALL_MIG_STAGE_PRE_SWAP,
                               next_gen, final_gen_dir) != 0) {
            mig_set_err(err_buf, err_cap,
                        "migration interrupted right before atomic swap; live index untouched");
            ret = TRIPI_RECALL_MIG_ERR_CANCELLED;
            goto cleanup;
        }
    }

    /* 8. Atomic swap of current_gen.json retaining previous generation for instant rollback */
    CurrentGenPointer new_ptr;
    memset(&new_ptr, 0, sizeof(new_ptr));
    new_ptr.active_generation = next_gen;
    snprintf(new_ptr.active_dir, sizeof(new_ptr.active_dir), "%s", rel_gen_dir);
    memcpy(new_ptr.active_identity_sha256, target_id_sha, sizeof(target_id_sha));
    if (has_prev) {
        new_ptr.previous_generation = prev_ptr.active_generation;
        snprintf(new_ptr.previous_dir, sizeof(new_ptr.previous_dir), "%s", prev_ptr.active_dir);
        memcpy(new_ptr.previous_identity_sha256, prev_ptr.active_identity_sha256,
               sizeof(new_ptr.previous_identity_sha256));
    }

    ret = write_current_gen_ptr(req->index_root, &new_ptr, err_buf, err_cap);
    if (ret != TRIPI_RECALL_MIG_OK) goto cleanup;

    if (out_report) {
        out_report->new_generation          = next_gen;
        out_report->previous_generation     = new_ptr.previous_generation;
        out_report->had_previous_generation = has_prev;
        out_report->total_docs_migrated     = n_src;
        out_report->total_scopes_migrated   = n_buckets;
        out_report->repo_docs_migrated      = repo_doc_cnt;
        out_report->private_docs_migrated   = priv_doc_cnt;
        out_report->sanity_probes_passed    = probes_passed;
        out_report->swapped_atomically      = true;
        snprintf(out_report->active_dir, sizeof(out_report->active_dir), "%s", new_ptr.active_dir);
        snprintf(out_report->previous_dir, sizeof(out_report->previous_dir), "%s", new_ptr.previous_dir);
    }

cleanup:
    if (ret != TRIPI_RECALL_MIG_OK && !req->keep_staging_on_fail) {
        if (moved_to_final && final_gen_dir[0]) {
            rm_rf_dir(final_gen_dir);
        } else if (staged_dir[0]) {
            rm_rf_dir(staged_dir);
        }
    }
    staged_buckets_free(buckets, n_buckets);
    owned_doc_list_free(&active_docs);
    release_migrate_lock(lock_fd);
    return ret;
}

TriPiRecallMigrateStatus tripi_recall_migrate_rollback(
    const char *index_root,
    uint64_t *out_restored_generation,
    tripi_recall_vec_identity_t *out_restored_identity,
    char *err_buf,
    size_t err_cap
) {
    if (out_restored_generation) *out_restored_generation = 0u;
    if (out_restored_identity)   memset(out_restored_identity, 0, sizeof(*out_restored_identity));
    if (!index_root || !index_root[0]) {
        mig_set_err(err_buf, err_cap, "rollback requires index_root");
        return TRIPI_RECALL_MIG_ERR_INVAL;
    }

    int lock_fd = acquire_migrate_lock(index_root, err_buf, err_cap);
    if (lock_fd < 0) return TRIPI_RECALL_MIG_ERR_IO;

    CurrentGenPointer ptr;
    TriPiRecallMigrateStatus st = read_current_gen_ptr(index_root, &ptr, err_buf, err_cap);
    if (st != TRIPI_RECALL_MIG_OK) {
        release_migrate_lock(lock_fd);
        return st;
    }
    if (ptr.previous_generation == 0u || !ptr.previous_dir[0]) {
        mig_set_err(err_buf, err_cap, "no previous generation persisted for rollback");
        release_migrate_lock(lock_fd);
        return TRIPI_RECALL_MIG_ERR_NO_PREVIOUS_GEN;
    }

    /* Verify previous generation identity & manifest integrity before swapping back */
    char prev_id_path[1536];
    snprintf(prev_id_path, sizeof(prev_id_path), "%s/%s/vec_identity.json",
             index_root, ptr.previous_dir);
    tripi_recall_vec_identity_t prev_id;
    st = tripi_recall_vec_identity_read(prev_id_path, &prev_id, err_buf, err_cap);
    if (st != TRIPI_RECALL_MIG_OK) {
        release_migrate_lock(lock_fd);
        return st;
    }
    char calc_sha[TRIPI_SHA256_HEX];
    if (tripi_recall_vec_identity_digest(&prev_id, calc_sha) != 0 ||
        strcmp(calc_sha, ptr.previous_identity_sha256) != 0) {
        mig_set_err(err_buf, err_cap, "previous generation identity checksum mismatch");
        release_migrate_lock(lock_fd);
        return TRIPI_RECALL_MIG_ERR_CORRUPT;
    }

    CurrentGenPointer swapped;
    memset(&swapped, 0, sizeof(swapped));
    swapped.active_generation   = ptr.previous_generation;
    swapped.previous_generation = ptr.active_generation;
    snprintf(swapped.active_dir, sizeof(swapped.active_dir), "%s", ptr.previous_dir);
    snprintf(swapped.previous_dir, sizeof(swapped.previous_dir), "%s", ptr.active_dir);
    memcpy(swapped.active_identity_sha256, ptr.previous_identity_sha256,
           sizeof(swapped.active_identity_sha256));
    memcpy(swapped.previous_identity_sha256, ptr.active_identity_sha256,
           sizeof(swapped.previous_identity_sha256));

    st = write_current_gen_ptr(index_root, &swapped, err_buf, err_cap);
    release_migrate_lock(lock_fd);
    if (st != TRIPI_RECALL_MIG_OK) return st;

    if (out_restored_generation) *out_restored_generation = swapped.active_generation;
    if (out_restored_identity)   *out_restored_identity   = prev_id;
    return TRIPI_RECALL_MIG_OK;
}

/* ============================================================================
 * Lock-Free Snapshot Reader (Safe Across Concurrent Swaps & Rollbacks)
 * ============================================================================ */
struct TriPiRecallVecReader {
    uint64_t                    generation;
    char                        gen_dir[1536];
    tripi_recall_vec_identity_t identity;
};

TriPiRecallVecReader *tripi_recall_vec_reader_open(
    const char *index_root,
    const tripi_recall_vec_identity_t *expected_identity_opt,
    uint32_t *out_mismatch_bits_opt,
    TriPiRecallMigrateStatus *out_status_opt,
    char *err_buf,
    size_t err_cap
) {
    if (out_mismatch_bits_opt) *out_mismatch_bits_opt = TRIPI_RECALL_MISMATCH_NONE;
    if (out_status_opt)        *out_status_opt        = TRIPI_RECALL_MIG_OK;

    if (!index_root || !index_root[0]) {
        if (out_status_opt) *out_status_opt = TRIPI_RECALL_MIG_ERR_INVAL;
        mig_set_err(err_buf, err_cap, "reader_open requires index_root");
        return NULL;
    }

    TriPiRecallStoreInspect insp;
    TriPiRecallMigrateStatus dst = tripi_recall_detect_store_kind(index_root, &insp, err_buf, err_cap);
    if (dst != TRIPI_RECALL_MIG_OK) {
        if (out_status_opt) *out_status_opt = dst;
        return NULL;
    }

    if (insp.kind == TRIPI_RECALL_STORE_EMPTY) {
        if (out_status_opt) *out_status_opt = TRIPI_RECALL_MIG_ERR_NOT_FOUND;
        mig_set_err(err_buf, err_cap, "no recall index found at \"%s\"", index_root);
        return NULL;
    }
    if (insp.kind == TRIPI_RECALL_STORE_LEGACY_HASH ||
        insp.kind == TRIPI_RECALL_STORE_LEGACY_STATIC) {
        if (out_mismatch_bits_opt) *out_mismatch_bits_opt = TRIPI_RECALL_MISMATCH_PROVIDER_KIND;
        if (out_status_opt) *out_status_opt = TRIPI_RECALL_MIG_ERR_LEGACY_REBUILD_REQUIRED;
        mig_set_err(err_buf, err_cap,
                    "cannot open %s store without explicit V5 migration rebuild",
                    tripi_recall_store_kind_name(insp.kind));
        return NULL;
    }
    if (insp.kind != TRIPI_RECALL_STORE_VERSIONED || !insp.has_active_identity) {
        if (out_status_opt) *out_status_opt = TRIPI_RECALL_MIG_ERR_CORRUPT;
        mig_set_err(err_buf, err_cap, "corrupt recall index at \"%s\"", index_root);
        return NULL;
    }

    if (expected_identity_opt) {
        uint32_t mbits = 0u;
        TriPiRecallMigrateStatus cst = tripi_recall_vec_identity_compare(
            &insp.active_identity, expected_identity_opt, &mbits, err_buf, err_cap);
        if (out_mismatch_bits_opt) *out_mismatch_bits_opt = mbits;
        if (cst != TRIPI_RECALL_MIG_OK) {
            if (out_status_opt) *out_status_opt = cst;
            return NULL;
        }
    }

    TriPiRecallVecReader *r = (TriPiRecallVecReader *)calloc(1u, sizeof(*r));
    if (!r) {
        if (out_status_opt) *out_status_opt = TRIPI_RECALL_MIG_ERR_OOM;
        mig_set_err(err_buf, err_cap, "out of memory allocating TriPiRecallVecReader");
        return NULL;
    }
    r->generation = insp.active_generation;
    r->identity   = insp.active_identity;
    if (strcmp(insp.active_dir, ".") == 0) {
        snprintf(r->gen_dir, sizeof(r->gen_dir), "%s", index_root);
    } else {
        snprintf(r->gen_dir, sizeof(r->gen_dir), "%s/%s", index_root, insp.active_dir);
    }
    return r;
}

void tripi_recall_vec_reader_close(TriPiRecallVecReader *reader) {
    free(reader);
}

uint64_t tripi_recall_vec_reader_generation(const TriPiRecallVecReader *reader) {
    return reader ? reader->generation : 0u;
}

const tripi_recall_vec_identity_t *tripi_recall_vec_reader_identity(
    const TriPiRecallVecReader *reader
) {
    return reader ? &reader->identity : NULL;
}

TriPiRecallMigrateStatus tripi_recall_vec_reader_query_scoped(
    const TriPiRecallVecReader *reader,
    const TriPiRecallScope *scope,
    const float *query_vec,
    uint32_t query_dim,
    size_t top_k,
    TriPiRecallVecHit **out_hits,
    size_t *out_n_hits,
    char *err_buf,
    size_t err_cap
) {
    if (!reader) {
        if (out_hits)   *out_hits   = NULL;
        if (out_n_hits) *out_n_hits = 0u;
        mig_set_err(err_buf, err_cap, "reader is NULL");
        return TRIPI_RECALL_MIG_ERR_INVAL;
    }
    return query_gen_dir_scoped(reader->gen_dir, &reader->identity, scope,
                                query_vec, query_dim, top_k,
                                out_hits, out_n_hits, err_buf, err_cap);
}

void tripi_recall_vec_hits_free(TriPiRecallVecHit *hits, size_t n_hits) {
    if (!hits) return;
    for (size_t i = 0; i < n_hits; i++) {
        free(hits[i].text);
    }
    free(hits);
}

TriPiRecallMigrateStatus tripi_recall_vec_reader_scope_count(
    const TriPiRecallVecReader *reader,
    const TriPiRecallScope *scope,
    size_t *out_count,
    char *err_buf,
    size_t err_cap
) {
    if (!out_count) return TRIPI_RECALL_MIG_ERR_INVAL;
    *out_count = 0u;
    if (!reader || !scope || !mig_scope_validate(scope)) {
        mig_set_err(err_buf, err_cap, "invalid reader or scope");
        return TRIPI_RECALL_MIG_ERR_INVAL;
    }
    char skey[TRIPI_RECALL_SCOPE_KEY_LEN];
    if (mig_scope_derive_key(scope, skey) != 0) {
        return TRIPI_RECALL_MIG_ERR_SCOPE_VIOLATION;
    }
    char rel[256], full[2048];
    scope_partition_rel_path(scope, skey, rel);
    if (mig_path_join(full, sizeof(full), reader->gen_dir, rel) != 0) {
        mig_set_err(err_buf, err_cap, "partition path too long");
        return TRIPI_RECALL_MIG_ERR_INVAL;
    }

    TrvPartition part;
    TriPiRecallMigrateStatus st = trv_read_file(
        full, reader->identity.vector_dim, skey,
        reader->identity.normalization_mode, false,
        &part, err_buf, err_cap);
    if (st == TRIPI_RECALL_MIG_ERR_NOT_FOUND) {
        *out_count = 0u;
        return TRIPI_RECALL_MIG_OK;
    }
    if (st != TRIPI_RECALL_MIG_OK) return st;

    *out_count = part.n_records;
    trv_partition_free(&part);
    return TRIPI_RECALL_MIG_OK;
}
