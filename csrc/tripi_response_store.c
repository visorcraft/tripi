/*
 * tripi_response_store.c - Opt-In Durable Tenant-Owned Continuation Store for
 *                          OpenAI Responses API (/v1/responses) (P6).
 *
 * Pure C11, server-only, zero abort()/exit().
 */
#define _GNU_SOURCE

#include "tripi_response_store.h"

#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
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
 * Binary On-Disk Record Format (128-byte LE Header + SHA-256 Checksummed JSON)
 * ============================================================================ */

#define RSTORE_MAGIC              "TRSP0001"
#define RSTORE_EXT                ".tresp"
#define RSTORE_EXT_LEN            6u
#define RSTORE_HDR_BYTES          128u
#define RSTORE_IO_CHUNK_MAX       (64u << 20)

#define RSTORE_OFF_MAGIC          0u
#define RSTORE_OFF_FMT_VER        8u
#define RSTORE_OFF_FLAGS          12u
#define RSTORE_OFF_CREATED_AT     16u
#define RSTORE_OFF_EXPIRES_AT     24u
#define RSTORE_OFF_SEQ            32u
#define RSTORE_OFF_PAYLOAD_BYTES  40u
#define RSTORE_OFF_TURN_TOKENS    48u
#define RSTORE_OFF_PAYLOAD_SHA    56u
#define RSTORE_OFF_HEADER_SHA     88u
#define RSTORE_OFF_RESERVED       120u

_Static_assert(RSTORE_OFF_HEADER_SHA + TRIPI_SHA256_BYTES == RSTORE_OFF_RESERVED,
               "RSTORE header_sha256 offset mismatch");
_Static_assert(RSTORE_OFF_RESERVED + 8u == RSTORE_HDR_BYTES,
               "RSTORE header must be exactly 128 bytes");

typedef struct {
    uint32_t format_version;
    uint32_t flags;
    int64_t  created_at;
    int64_t  expires_at;
    uint64_t seq;
    uint64_t payload_bytes;
    int64_t  turn_tokens;
    uint8_t  payload_sha256[TRIPI_SHA256_BYTES];
} RStoreHeader;

typedef struct {
    char     response_id[TRIPI_RESP_STORE_ID_MAX_LEN];
    char     tenant_id[TRIPI_RESP_STORE_TENANT_MAX_LEN + 1u];
    char     model_id[TRIPI_RESP_STORE_MODEL_MAX_LEN + 1u];
    char     config_digest[TRIPI_RESP_STORE_DIGEST_HEX_LEN + 1u];
    char     parent_response_id[TRIPI_RESP_STORE_ID_MAX_LEN];
    uint32_t format_version;
    int64_t  created_at;
    int64_t  expires_at;
    uint64_t seq;
    uint64_t record_bytes;
    int32_t  turn_tokens;
} RStoreIndexEntry;

struct TriPiResponseStore {
    pthread_mutex_t          mu;
    bool                     mu_init;
    TriPiResponseStoreConfig cfg;

    RStoreIndexEntry        *entries;
    size_t                   n_entries;
    size_t                   cap_entries;
    uint64_t                 total_bytes;
    uint64_t                 next_seq;

    TriPiResponseStoreStats  stats;
};

static uint64_t g_rstore_id_seq  = 1u;
static uint64_t g_rstore_tmp_seq = 1u;

/* ============================================================================
 * Utilities, Endian Encoding, Checked Syscalls & Atomic Persistence
 * ============================================================================ */

static void rstore_set_err(char *err, size_t cap, const char *fmt, ...) {
    if (!err || cap == 0u || !fmt) return;
    va_list ap;
    va_start(ap, fmt);
    (void)vsnprintf(err, cap, fmt, ap);
    va_end(ap);
}

static void put_u32_le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static uint32_t get_u32_le(const uint8_t *p) {
    return ((uint32_t)p[0]) |
           ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

static void put_u64_le(uint8_t *p, uint64_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
    p[4] = (uint8_t)((v >> 32) & 0xFFu);
    p[5] = (uint8_t)((v >> 40) & 0xFFu);
    p[6] = (uint8_t)((v >> 48) & 0xFFu);
    p[7] = (uint8_t)((v >> 56) & 0xFFu);
}

static uint64_t get_u64_le(const uint8_t *p) {
    return ((uint64_t)p[0]) |
           ((uint64_t)p[1] << 8) |
           ((uint64_t)p[2] << 16) |
           ((uint64_t)p[3] << 24) |
           ((uint64_t)p[4] << 32) |
           ((uint64_t)p[5] << 40) |
           ((uint64_t)p[6] << 48) |
           ((uint64_t)p[7] << 56);
}

static void sha256_bytes(const void *data, size_t len, uint8_t out[TRIPI_SHA256_BYTES]) {
    TriPiSha256 h;
    tripi_sha256_init(&h);
    if (data && len > 0u) tripi_sha256_update(&h, data, len);
    tripi_sha256_final(&h, out);
}

static int64_t rstore_now_sec(const TriPiResponseStore *store) {
    if (store && store->cfg.clock_fn) {
        return store->cfg.clock_fn(store->cfg.clock_ctx);
    }
    return (int64_t)time(NULL);
}

static int write_all_fd(int fd, const void *buf, size_t n) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t done = 0u;
    while (done < n) {
        size_t chunk = (n - done > RSTORE_IO_CHUNK_MAX) ? RSTORE_IO_CHUNK_MAX : (n - done);
        ssize_t w = write(fd, p + done, chunk);
        if (w < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (w == 0) {
            errno = EIO;
            return -1;
        }
        done += (size_t)w;
    }
    return 0;
}

static int read_all_fd(int fd, void *dst, size_t n) {
    uint8_t *p = (uint8_t *)dst;
    size_t got = 0u;
    while (got < n) {
        size_t chunk = (n - got > RSTORE_IO_CHUNK_MAX) ? RSTORE_IO_CHUNK_MAX : (n - got);
        ssize_t r = read(fd, p + got, chunk);
        if (r < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (r == 0) {
            errno = EIO;
            return -1;
        }
        got += (size_t)r;
    }
    return 0;
}

static int fsync_dir_path(const char *dir_path) {
    int dfd = open(dir_path, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (dfd < 0) return -1;
    int rc = fsync(dfd);
    int saved = errno;
    (void)close(dfd);
    errno = saved;
    return rc;
}

static int mkdir_p(const char *path, mode_t mode) {
    if (!path || !path[0]) {
        errno = EINVAL;
        return -1;
    }
    char tmp[TRIPI_RESP_STORE_PATH_MAX];
    size_t len = strlen(path);
    if (len >= sizeof(tmp)) {
        errno = ENAMETOOLONG;
        return -1;
    }
    memcpy(tmp, path, len + 1u);
    while (len > 1u && tmp[len - 1u] == '/') tmp[--len] = '\0';

    for (char *p = tmp + 1; *p; p++) {
        if (*p == '/') {
            *p = '\0';
            if (mkdir(tmp, mode) != 0 && errno != EEXIST) return -1;
            *p = '/';
        }
    }
    if (mkdir(tmp, mode) != 0 && errno != EEXIST) return -1;
    struct stat st;
    if (stat(tmp, &st) != 0 || !S_ISDIR(st.st_mode)) {
        errno = ENOTDIR;
        return -1;
    }
    return 0;
}

static int rstore_write_file_atomic(const char *dir,
                                    const char *final_path,
                                    const char *id,
                                    const uint8_t hdr[RSTORE_HDR_BYTES],
                                    const void *payload,
                                    size_t payload_len,
                                    bool do_fsync) {
    uint64_t tseq = __atomic_fetch_add(&g_rstore_tmp_seq, 1u, __ATOMIC_RELAXED);
    char tmp_path[TRIPI_RESP_STORE_PATH_MAX + 128u];
    int n = snprintf(tmp_path, sizeof(tmp_path), "%s/.tmp.%s.%ld.%llu",
                     dir, id, (long)getpid(), (unsigned long long)tseq);
    if (n < 0 || (size_t)n >= sizeof(tmp_path)) {
        errno = ENAMETOOLONG;
        return -1;
    }

    int fd = open(tmp_path, O_CREAT | O_EXCL | O_WRONLY | O_CLOEXEC, 0600);
    if (fd < 0) return -1;

    if (write_all_fd(fd, hdr, RSTORE_HDR_BYTES) != 0 ||
        (payload_len > 0u && write_all_fd(fd, payload, payload_len) != 0)) {
        int saved = errno;
        (void)close(fd);
        (void)unlink(tmp_path);
        errno = saved;
        return -1;
    }
    if (do_fsync && fsync(fd) != 0) {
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
    if (do_fsync) {
        (void)fsync_dir_path(dir);
    }
    return 0;
}

static bool is_lower_hex_str(const char *s, size_t min_len, size_t max_len) {
    if (!s) return false;
    size_t len = strlen(s);
    if (len < min_len || len > max_len) return false;
    for (size_t i = 0; i < len; i++) {
        char c = s[i];
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
    }
    return true;
}

static bool tenant_id_ok(const char *s) {
    if (!s || !s[0]) return false;
    size_t len = strlen(s);
    if (len > TRIPI_RESP_STORE_TENANT_MAX_LEN) return false;
    for (size_t i = 0; i < len; i++) {
        unsigned char c = (unsigned char)s[i];
        if (c < 0x20u || c == 0x7Fu) return false;
    }
    return true;
}

static bool model_id_ok(const char *s) {
    if (!s || !s[0]) return false;
    size_t len = strlen(s);
    if (len > TRIPI_RESP_STORE_MODEL_MAX_LEN) return false;
    for (size_t i = 0; i < len; i++) {
        unsigned char c = (unsigned char)s[i];
        if (c < 0x20u || c == 0x7Fu) return false;
    }
    return true;
}

static bool config_digest_ok(const char *s) {
    return is_lower_hex_str(s, TRIPI_RESP_STORE_DIGEST_HEX_LEN, TRIPI_RESP_STORE_DIGEST_HEX_LEN);
}

static int rstore_entry_path(const TriPiResponseStore *store,
                             const char *response_id,
                             char *out, size_t out_cap) {
    if (!store || !tripi_response_store_id_valid(response_id)) return -1;
    int n = snprintf(out, out_cap, "%s/%s%s", store->cfg.dir, response_id, RSTORE_EXT);
    if (n < 0 || (size_t)n >= out_cap) return -1;
    return 0;
}

/* ============================================================================
 * Public Status, Config, ID & Sanitization Helpers
 * ============================================================================ */

const char *tripi_response_store_status_str(TriPiRespStoreStatus status) {
    switch (status) {
        case TRIPI_RESP_STORE_OK:                  return "ok";
        case TRIPI_RESP_STORE_ERR_INVALID_ARG:     return "invalid_argument";
        case TRIPI_RESP_STORE_ERR_DISABLED:        return "store_disabled";
        case TRIPI_RESP_STORE_ERR_NOT_FOUND:       return "not_found";
        case TRIPI_RESP_STORE_ERR_EXPIRED:         return "expired";
        case TRIPI_RESP_STORE_ERR_MODEL_MISMATCH:  return "model_mismatch";
        case TRIPI_RESP_STORE_ERR_CONFIG_MISMATCH: return "config_mismatch";
        case TRIPI_RESP_STORE_ERR_BROKEN_CHAIN:    return "broken_chain";
        case TRIPI_RESP_STORE_ERR_CYCLE:           return "cycle_detected";
        case TRIPI_RESP_STORE_ERR_DEPTH_EXCEEDED:  return "depth_exceeded";
        case TRIPI_RESP_STORE_ERR_TOKEN_BUDGET:    return "token_budget_exceeded";
        case TRIPI_RESP_STORE_ERR_CORRUPT:         return "corrupt_record";
        case TRIPI_RESP_STORE_ERR_TOO_LARGE:       return "record_too_large";
        case TRIPI_RESP_STORE_ERR_DUPLICATE_ID:    return "duplicate_response_id";
        case TRIPI_RESP_STORE_ERR_IO:              return "io_error";
        case TRIPI_RESP_STORE_ERR_OOM:             return "out_of_memory";
        default:                                   return "unknown_error";
    }
}

void tripi_response_store_config_default(TriPiResponseStoreConfig *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->enabled          = false;
    cfg->ttl_sec          = TRIPI_RESP_STORE_DEFAULT_TTL_SEC;
    cfg->tenant_max_bytes = TRIPI_RESP_STORE_DEFAULT_TENANT_BYTES;
    cfg->global_max_bytes = TRIPI_RESP_STORE_DEFAULT_GLOBAL_BYTES;
    cfg->max_record_bytes = TRIPI_RESP_STORE_DEFAULT_MAX_REC_BYTES;
    cfg->max_depth        = TRIPI_RESP_STORE_DEFAULT_MAX_DEPTH;
    cfg->disable_fsync    = false;
}

static bool parse_u64_env(const char *s, uint64_t *out) {
    if (!s || !s[0]) return false;
    char *end = NULL;
    errno = 0;
    unsigned long long v = strtoull(s, &end, 10);
    if (errno != 0 || !end || *end != '\0' || s[0] == '-') return false;
    *out = (uint64_t)v;
    return true;
}

void tripi_response_store_config_from_env(TriPiResponseStoreConfig *cfg) {
    if (!cfg) return;
    const char *dir = getenv("TRIPI_RESPONSES_STORE_DIR");
    if (dir && dir[0]) {
        snprintf(cfg->dir, sizeof(cfg->dir), "%s", dir);
        cfg->enabled = true;
    }
    uint64_t v = 0u;
    const char *ttl = getenv("TRIPI_RESPONSES_TTL_SEC");
    if (ttl && parse_u64_env(ttl, &v) && v > 0u && v <= (uint64_t)TRIPI_RESP_STORE_MAX_TTL_SEC) {
        cfg->ttl_sec = (int64_t)v;
    }
    const char *tbytes = getenv("TRIPI_RESPONSES_TENANT_MAX_BYTES");
    if (tbytes && parse_u64_env(tbytes, &v) && v > 0u) {
        cfg->tenant_max_bytes = v;
    }
    const char *gbytes = getenv("TRIPI_RESPONSES_GLOBAL_MAX_BYTES");
    if (gbytes && parse_u64_env(gbytes, &v) && v > 0u) {
        cfg->global_max_bytes = v;
    }
    const char *rbytes = getenv("TRIPI_RESPONSES_MAX_RECORD_BYTES");
    if (rbytes && parse_u64_env(rbytes, &v) && v > 0u) {
        cfg->max_record_bytes = v;
    }
    const char *depth = getenv("TRIPI_RESPONSES_MAX_DEPTH");
    if (depth && parse_u64_env(depth, &v) && v > 0u && v <= TRIPI_RESP_STORE_HARD_MAX_DEPTH) {
        cfg->max_depth = (uint32_t)v;
    }
}

int tripi_response_store_config_validate(const TriPiResponseStoreConfig *cfg,
                                         char *err, size_t err_cap) {
    if (err && err_cap > 0u) err[0] = '\0';
    if (!cfg) {
        rstore_set_err(err, err_cap, "null response store config");
        return -1;
    }
    if (!cfg->enabled) return 0;
    if (!cfg->dir[0]) {
        rstore_set_err(err, err_cap, "responses store enabled but dir is empty");
        return -1;
    }
    if (cfg->ttl_sec <= 0 || cfg->ttl_sec > TRIPI_RESP_STORE_MAX_TTL_SEC) {
        rstore_set_err(err, err_cap, "responses store ttl_sec must be in [1, %lld]",
                       (long long)TRIPI_RESP_STORE_MAX_TTL_SEC);
        return -1;
    }
    if (cfg->tenant_max_bytes < RSTORE_HDR_BYTES + 256u) {
        rstore_set_err(err, err_cap, "responses store tenant_max_bytes too small");
        return -1;
    }
    if (cfg->global_max_bytes < cfg->tenant_max_bytes) {
        rstore_set_err(err, err_cap, "responses store global_max_bytes must be >= tenant_max_bytes");
        return -1;
    }
    if (cfg->max_record_bytes < RSTORE_HDR_BYTES + 256u ||
        cfg->max_record_bytes > TRIPI_RESP_STORE_HARD_MAX_REC_BYTES) {
        rstore_set_err(err, err_cap, "responses store max_record_bytes out of bounds");
        return -1;
    }
    if (cfg->max_depth == 0u || cfg->max_depth > TRIPI_RESP_STORE_HARD_MAX_DEPTH) {
        rstore_set_err(err, err_cap, "responses store max_depth must be in [1, %u]",
                       TRIPI_RESP_STORE_HARD_MAX_DEPTH);
        return -1;
    }
    return 0;
}

bool tripi_response_store_id_valid(const char *id) {
    if (!id) return false;
    if (strncmp(id, "resp_", 5u) != 0) return false;
    return is_lower_hex_str(id + 5u, 16u, 64u);
}

int tripi_response_store_generate_id(const char *prefix, char *out, size_t out_cap) {
    if (!prefix || !prefix[0] || !out) return -1;
    size_t plen = strlen(prefix);
    size_t hex_chars = (strcmp(prefix, "resp_") == 0) ? 32u : 24u;
    if (plen + hex_chars + 1u > out_cap) return -1;

    uint8_t entropy[48];
    memset(entropy, 0, sizeof(entropy));
    bool got_urand = false;
    int ufd = open("/dev/urandom", O_RDONLY | O_CLOEXEC);
    if (ufd >= 0) {
        ssize_t r = read(ufd, entropy, 24u);
        (void)close(ufd);
        if (r == 24) got_urand = true;
    }
    struct timespec ts;
    memset(&ts, 0, sizeof(ts));
    (void)clock_gettime(CLOCK_REALTIME, &ts);
    uint64_t seq = __atomic_fetch_add(&g_rstore_id_seq, 1u, __ATOMIC_RELAXED);
    uint64_t pid = (uint64_t)getpid();
    put_u64_le(entropy + 24u, (uint64_t)ts.tv_sec ^ ((uint64_t)ts.tv_nsec << 20));
    put_u64_le(entropy + 32u, seq ^ (got_urand ? 0xA5A55A5Au : 0x5A5AA5A5u));
    put_u64_le(entropy + 40u, pid ^ (uintptr_t)out);

    TriPiSha256 sha;
    tripi_sha256_init(&sha);
    tripi_sha256_update(&sha, prefix, plen);
    tripi_sha256_update(&sha, entropy, sizeof(entropy));
    uint8_t dig[TRIPI_SHA256_BYTES];
    tripi_sha256_final(&sha, dig);
    char hex[TRIPI_SHA256_HEX];
    tripi_sha256_hex(dig, hex);

    memcpy(out, prefix, plen);
    memcpy(out + plen, hex, hex_chars);
    out[plen + hex_chars] = '\0';
    return 0;
}

/* ============================================================================
 * Defense-in-Depth Provenance Recall & Hidden Reasoning Sanitizer
 * ============================================================================ */

typedef struct {
    const char *open_tag;
    size_t      open_len;
    const char *close_tag;
    size_t      close_len;
    bool        is_recall;
} StripTagSpec;

static const StripTagSpec k_strip_tags[] = {
    /* Recall provenance delimiters (must never leak as stored user text) */
    { "<tripi_recall>",             14u, "</tripi_recall>",            15u, true  },
    { "<!-- tripi:recall:start -->",27u, "<!-- tripi:recall:end -->",  25u, true  },
    { "[tripi:recall:begin]",       20u, "[tripi:recall:end]",         18u, true  },
    /* Hidden reasoning delimiters (must never be stored as user text) */
    { "<think>",                     7u, "</think>",                    8u, false },
    { "<thought>",                   9u, "</thought>",                 10u, false },
    { "<reasoning>",                11u, "</reasoning>",               12u, false },
    { "<|thought|>",                11u, "<|/thought|>",               12u, false },
    { "<|channel>thought",          17u, "<channel|>",                 10u, false },
};

static const char *find_mem(const char *hay, size_t hlen, const char *needle, size_t nlen) {
    if (nlen == 0u) return hay;
    if (hlen < nlen) return NULL;
    for (size_t i = 0; i + nlen <= hlen; i++) {
        if (hay[i] == needle[0] && memcmp(hay + i, needle, nlen) == 0) return hay + i;
    }
    return NULL;
}

char *tripi_response_store_sanitize_text(const char *src, size_t len,
                                         size_t *out_len,
                                         bool *out_stripped_recall,
                                         bool *out_stripped_reasoning) {
    if (out_len) *out_len = 0u;
    if (out_stripped_recall) *out_stripped_recall = false;
    if (out_stripped_reasoning) *out_stripped_reasoning = false;
    if (!src || len == 0u) {
        char *empty = (char *)calloc(1u, 1u);
        return empty;
    }

    TriPiJsonBuf out;
    tripi_jb_init(&out, len + 16u);
    if (!out.buf) return NULL;

    size_t pos = 0u;
    bool stripped_rec = false;
    bool stripped_rsn = false;

    while (pos < len) {
        size_t best_off = len;
        size_t best_idx = sizeof(k_strip_tags) / sizeof(k_strip_tags[0]);
        for (size_t t = 0; t < sizeof(k_strip_tags) / sizeof(k_strip_tags[0]); t++) {
            const char *hit = find_mem(src + pos, len - pos,
                                       k_strip_tags[t].open_tag, k_strip_tags[t].open_len);
            if (hit) {
                size_t off = (size_t)(hit - src);
                if (off < best_off) {
                    best_off = off;
                    best_idx = t;
                }
            }
        }
        if (best_idx >= sizeof(k_strip_tags) / sizeof(k_strip_tags[0])) {
            tripi_jb_raw(&out, src + pos, len - pos);
            break;
        }
        if (best_off > pos) {
            tripi_jb_raw(&out, src + pos, best_off - pos);
        }
        if (k_strip_tags[best_idx].is_recall) stripped_rec = true;
        else stripped_rsn = true;

        size_t after_open = best_off + k_strip_tags[best_idx].open_len;
        const char *close_hit = find_mem(src + after_open, len - after_open,
                                         k_strip_tags[best_idx].close_tag,
                                         k_strip_tags[best_idx].close_len);
        if (close_hit) {
            pos = (size_t)(close_hit - src) + k_strip_tags[best_idx].close_len;
            while (pos < len && (src[pos] == '\r' || src[pos] == '\n')) pos++;
        } else {
            /* Unclosed provenance/hidden-reasoning tag: drop through end of string */
            pos = len;
        }
    }

    if (!out.buf) return NULL;
    /* Trim leading/trailing newlines left behind only when stripping occurred */
    if (stripped_rec || stripped_rsn) {
        size_t a = 0u;
        while (a < out.len && (out.buf[a] == ' ' || out.buf[a] == '\t' ||
                               out.buf[a] == '\n' || out.buf[a] == '\r')) {
            a++;
        }
        size_t b = out.len;
        while (b > a && (out.buf[b - 1u] == ' ' || out.buf[b - 1u] == '\t' ||
                         out.buf[b - 1u] == '\n' || out.buf[b - 1u] == '\r')) {
            b--;
        }
        if (a > 0u && b > a) memmove(out.buf, out.buf + a, b - a);
        out.len = b - a;
        out.buf[out.len] = '\0';
    }

    if (out_len) *out_len = out.len;
    if (out_stripped_recall) *out_stripped_recall = stripped_rec;
    if (out_stripped_reasoning) *out_stripped_reasoning = stripped_rsn;
    return out.buf;
}

static bool sanitize_content_node(const TriPiJson *jc, TriPiJsonBuf *jb, bool *stripped_any) {
    if (!jc || jc->type == TRIPI_JSON_NULL) {
        tripi_jb_puts(jb, "\"\"");
        return true;
    }
    if (jc->type == TRIPI_JSON_STRING) {
        size_t slen = 0u;
        bool sr = false, st = false;
        char *clean = tripi_response_store_sanitize_text(jc->v.str.s ? jc->v.str.s : "",
                                                         jc->v.str.len, &slen, &sr, &st);
        if (!clean) return false;
        if ((sr || st) && stripped_any) *stripped_any = true;
        tripi_jb_str(jb, clean, slen);
        free(clean);
        return true;
    }
    if (jc->type == TRIPI_JSON_ARRAY) {
        tripi_jb_putc(jb, '[');
        size_t emitted = 0u;
        for (size_t i = 0; i < jc->v.arr.len; i++) {
            const TriPiJson *part = jc->v.arr.items[i];
            if (!part || part->type != TRIPI_JSON_OBJECT) continue;
            const char *ptype = tripi_json_get_str(part, "type", "");
            /* Never store reasoning/thinking parts inside user/canonical message content */
            if (strcmp(ptype, "reasoning") == 0 || strcmp(ptype, "thinking") == 0 ||
                strcmp(ptype, "summary_text") == 0) {
                if (stripped_any) *stripped_any = true;
                continue;
            }
            if (strcmp(ptype, "text") == 0 || strcmp(ptype, "input_text") == 0 ||
                strcmp(ptype, "output_text") == 0) {
                const TriPiJson *jt = tripi_json_get(part, "text");
                size_t slen = 0u;
                bool sr = false, st = false;
                char *clean = tripi_response_store_sanitize_text(
                    (jt && jt->type == TRIPI_JSON_STRING && jt->v.str.s) ? jt->v.str.s : "",
                    (jt && jt->type == TRIPI_JSON_STRING) ? jt->v.str.len : 0u,
                    &slen, &sr, &st);
                if (!clean) return false;
                if ((sr || st) && stripped_any) *stripped_any = true;
                if (emitted++ > 0u) tripi_jb_putc(jb, ',');
                tripi_jb_puts(jb, "{\"type\":\"text\",\"text\":");
                tripi_jb_str(jb, clean, slen);
                tripi_jb_putc(jb, '}');
                free(clean);
            } else {
                /* Preserve validated inline media parts etc. */
                if (emitted++ > 0u) tripi_jb_putc(jb, ',');
                tripi_jb_json(jb, part);
            }
        }
        tripi_jb_putc(jb, ']');
        return true;
    }
    tripi_jb_puts(jb, "\"\"");
    return true;
}

TriPiJson *tripi_response_store_sanitize_messages(const TriPiJson *msgs,
                                                  bool is_assistant_output,
                                                  bool *out_stripped_any) {
    if (out_stripped_any) *out_stripped_any = false;
    if (!msgs) {
        return tripi_json_parse("[]", 2u);
    }
    if (msgs->type != TRIPI_JSON_ARRAY) return NULL;

    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 512u);
    if (!jb.buf) return NULL;
    tripi_jb_putc(&jb, '[');
    size_t emitted = 0u;

    for (size_t i = 0; i < msgs->v.arr.len; i++) {
        const TriPiJson *m = msgs->v.arr.items[i];
        if (!m || m->type != TRIPI_JSON_OBJECT) continue;
        const char *role = tripi_json_get_str(m, "role", "");
        /* Strictly exclude any hidden reasoning pseudo-role from canonical messages */
        if (!role[0] || strcmp(role, "reasoning") == 0 || strcmp(role, "thinking") == 0) {
            if (out_stripped_any) *out_stripped_any = true;
            continue;
        }
        if (is_assistant_output && strcmp(role, "assistant") != 0) {
            continue;
        }

        const TriPiJson *jcontent = tripi_json_get(m, "content");
        const TriPiJson *jtcalls  = tripi_json_get(m, "tool_calls");
        const char *tool_call_id  = tripi_json_get_str(m, "tool_call_id", NULL);
        const char *name          = tripi_json_get_str(m, "name", NULL);

        if (emitted++ > 0u) tripi_jb_putc(&jb, ',');
        tripi_jb_puts(&jb, "{\"role\":");
        tripi_jb_cstr(&jb, role);
        tripi_jb_puts(&jb, ",\"content\":");
        if (!sanitize_content_node(jcontent, &jb, out_stripped_any)) {
            tripi_jb_free(&jb);
            return NULL;
        }
        /* Intentionally NEVER copy reasoning_content or thinking into canonical history */
        if (tripi_json_get(m, "reasoning_content") || tripi_json_get(m, "thinking")) {
            if (out_stripped_any) *out_stripped_any = true;
        }
        if (tool_call_id && tool_call_id[0]) {
            tripi_jb_puts(&jb, ",\"tool_call_id\":");
            tripi_jb_cstr(&jb, tool_call_id);
        }
        if (name && name[0]) {
            tripi_jb_puts(&jb, ",\"name\":");
            tripi_jb_cstr(&jb, name);
        }
        if (jtcalls && jtcalls->type == TRIPI_JSON_ARRAY && jtcalls->v.arr.len > 0u) {
            tripi_jb_puts(&jb, ",\"tool_calls\":");
            tripi_jb_json(&jb, jtcalls);
        }
        tripi_jb_putc(&jb, '}');
    }
    tripi_jb_putc(&jb, ']');

    TriPiJson *parsed = jb.buf ? tripi_json_parse(jb.buf, jb.len) : NULL;
    tripi_jb_free(&jb);
    return parsed;
}

/* ============================================================================
 * Binary Header Serialize / Parse / Disk Verification
 * ============================================================================ */

static void encode_header(const RStoreHeader *h, uint8_t out[RSTORE_HDR_BYTES]) {
    memset(out, 0, RSTORE_HDR_BYTES);
    memcpy(out + RSTORE_OFF_MAGIC, RSTORE_MAGIC, 8u);
    put_u32_le(out + RSTORE_OFF_FMT_VER, h->format_version);
    put_u32_le(out + RSTORE_OFF_FLAGS, h->flags);
    put_u64_le(out + RSTORE_OFF_CREATED_AT, (uint64_t)h->created_at);
    put_u64_le(out + RSTORE_OFF_EXPIRES_AT, (uint64_t)h->expires_at);
    put_u64_le(out + RSTORE_OFF_SEQ, h->seq);
    put_u64_le(out + RSTORE_OFF_PAYLOAD_BYTES, h->payload_bytes);
    put_u64_le(out + RSTORE_OFF_TURN_TOKENS, (uint64_t)h->turn_tokens);
    memcpy(out + RSTORE_OFF_PAYLOAD_SHA, h->payload_sha256, TRIPI_SHA256_BYTES);

    uint8_t hsha[TRIPI_SHA256_BYTES];
    sha256_bytes(out, RSTORE_OFF_HEADER_SHA, hsha);
    memcpy(out + RSTORE_OFF_HEADER_SHA, hsha, TRIPI_SHA256_BYTES);
}

static TriPiRespStoreStatus decode_and_verify_header(const uint8_t raw[RSTORE_HDR_BYTES],
                                                     uint64_t max_record_bytes,
                                                     RStoreHeader *out) {
    if (memcmp(raw + RSTORE_OFF_MAGIC, RSTORE_MAGIC, 8u) != 0) {
        return TRIPI_RESP_STORE_ERR_CORRUPT;
    }
    uint8_t hsha[TRIPI_SHA256_BYTES];
    sha256_bytes(raw, RSTORE_OFF_HEADER_SHA, hsha);
    if (memcmp(hsha, raw + RSTORE_OFF_HEADER_SHA, TRIPI_SHA256_BYTES) != 0) {
        return TRIPI_RESP_STORE_ERR_CORRUPT;
    }
    uint32_t ver = get_u32_le(raw + RSTORE_OFF_FMT_VER);
    if (ver != TRIPI_RESP_STORE_FORMAT_VERSION) {
        return TRIPI_RESP_STORE_ERR_CORRUPT;
    }
    uint64_t pbytes = get_u64_le(raw + RSTORE_OFF_PAYLOAD_BYTES);
    uint64_t cap = (max_record_bytes > RSTORE_HDR_BYTES)
                 ? (max_record_bytes - RSTORE_HDR_BYTES)
                 : TRIPI_RESP_STORE_HARD_MAX_REC_BYTES;
    if (pbytes == 0u || pbytes > cap || pbytes > TRIPI_RESP_STORE_HARD_MAX_REC_BYTES) {
        return TRIPI_RESP_STORE_ERR_CORRUPT;
    }
    memset(out, 0, sizeof(*out));
    out->format_version = ver;
    out->flags          = get_u32_le(raw + RSTORE_OFF_FLAGS);
    out->created_at     = (int64_t)get_u64_le(raw + RSTORE_OFF_CREATED_AT);
    out->expires_at     = (int64_t)get_u64_le(raw + RSTORE_OFF_EXPIRES_AT);
    out->seq            = get_u64_le(raw + RSTORE_OFF_SEQ);
    out->payload_bytes  = pbytes;
    out->turn_tokens    = (int64_t)get_u64_le(raw + RSTORE_OFF_TURN_TOKENS);
    memcpy(out->payload_sha256, raw + RSTORE_OFF_PAYLOAD_SHA, TRIPI_SHA256_BYTES);
    return TRIPI_RESP_STORE_OK;
}

static TriPiRespStoreStatus read_verified_file(const char *path,
                                               uint64_t max_record_bytes,
                                               RStoreHeader *out_hdr,
                                               TriPiJson **out_json,
                                               uint64_t *out_file_bytes) {
    if (out_json) *out_json = NULL;
    if (out_file_bytes) *out_file_bytes = 0u;

    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        return (errno == ENOENT) ? TRIPI_RESP_STORE_ERR_NOT_FOUND : TRIPI_RESP_STORE_ERR_IO;
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        (void)close(fd);
        return TRIPI_RESP_STORE_ERR_CORRUPT;
    }
    if ((uint64_t)st.st_size < RSTORE_HDR_BYTES) {
        (void)close(fd);
        return TRIPI_RESP_STORE_ERR_CORRUPT;
    }

    uint8_t raw_hdr[RSTORE_HDR_BYTES];
    if (read_all_fd(fd, raw_hdr, RSTORE_HDR_BYTES) != 0) {
        (void)close(fd);
        return TRIPI_RESP_STORE_ERR_CORRUPT;
    }
    RStoreHeader hdr;
    TriPiRespStoreStatus hs = decode_and_verify_header(raw_hdr, max_record_bytes, &hdr);
    if (hs != TRIPI_RESP_STORE_OK) {
        (void)close(fd);
        return hs;
    }
    if ((uint64_t)st.st_size != RSTORE_HDR_BYTES + hdr.payload_bytes) {
        (void)close(fd);
        return TRIPI_RESP_STORE_ERR_CORRUPT;
    }

    char *pbuf = (char *)malloc((size_t)hdr.payload_bytes + 1u);
    if (!pbuf) {
        (void)close(fd);
        return TRIPI_RESP_STORE_ERR_OOM;
    }
    if (read_all_fd(fd, pbuf, (size_t)hdr.payload_bytes) != 0) {
        free(pbuf);
        (void)close(fd);
        return TRIPI_RESP_STORE_ERR_CORRUPT;
    }
    (void)close(fd);
    pbuf[hdr.payload_bytes] = '\0';

    uint8_t psha[TRIPI_SHA256_BYTES];
    sha256_bytes(pbuf, (size_t)hdr.payload_bytes, psha);
    if (memcmp(psha, hdr.payload_sha256, TRIPI_SHA256_BYTES) != 0) {
        free(pbuf);
        return TRIPI_RESP_STORE_ERR_CORRUPT;
    }

    TriPiJson *j = tripi_json_parse(pbuf, (size_t)hdr.payload_bytes);
    free(pbuf);
    if (!j || j->type != TRIPI_JSON_OBJECT) {
        tripi_json_free(j);
        return TRIPI_RESP_STORE_ERR_CORRUPT;
    }

    if (out_hdr) *out_hdr = hdr;
    if (out_json) *out_json = j;
    else tripi_json_free(j);
    if (out_file_bytes) *out_file_bytes = (uint64_t)st.st_size;
    return TRIPI_RESP_STORE_OK;
}

static bool extract_index_entry_from_json(const RStoreHeader *hdr,
                                          uint64_t file_bytes,
                                          const TriPiJson *j,
                                          const char *expected_id_opt,
                                          RStoreIndexEntry *out) {
    memset(out, 0, sizeof(*out));
    int64_t fver = 0;
    if (!tripi_json_as_i64_exact(tripi_json_get(j, "format_version"), &fver) ||
        fver != (int64_t)TRIPI_RESP_STORE_FORMAT_VERSION) {
        return false;
    }
    const char *rid = tripi_json_get_str(j, "response_id", NULL);
    const char *tid = tripi_json_get_str(j, "tenant_id", NULL);
    const char *mid = tripi_json_get_str(j, "model_id", NULL);
    const char *cfg = tripi_json_get_str(j, "config_digest", NULL);
    const char *pid = tripi_json_get_str(j, "parent_response_id", "");

    if (!tripi_response_store_id_valid(rid) || !tenant_id_ok(tid) ||
        !model_id_ok(mid) || !config_digest_ok(cfg)) {
        return false;
    }
    if (expected_id_opt && strcmp(rid, expected_id_opt) != 0) return false;
    if (pid && pid[0] && !tripi_response_store_id_valid(pid)) return false;

    const TriPiJson *jinput  = tripi_json_get(j, "input_msgs");
    const TriPiJson *joutput = tripi_json_get(j, "output_msgs");
    if (!jinput || jinput->type != TRIPI_JSON_ARRAY ||
        !joutput || joutput->type != TRIPI_JSON_ARRAY) {
        return false;
    }

    snprintf(out->response_id, sizeof(out->response_id), "%s", rid);
    snprintf(out->tenant_id, sizeof(out->tenant_id), "%s", tid);
    snprintf(out->model_id, sizeof(out->model_id), "%s", mid);
    snprintf(out->config_digest, sizeof(out->config_digest), "%s", cfg);
    if (pid && pid[0]) {
        snprintf(out->parent_response_id, sizeof(out->parent_response_id), "%s", pid);
    }
    out->format_version = hdr->format_version;
    out->created_at     = hdr->created_at;
    out->expires_at     = hdr->expires_at;
    out->seq            = hdr->seq;
    out->record_bytes   = file_bytes;
    out->turn_tokens    = (hdr->turn_tokens >= 0 && hdr->turn_tokens <= INT32_MAX)
                        ? (int32_t)hdr->turn_tokens : 0;
    return true;
}

/* ============================================================================
 * In-Memory Index & Quota Helpers (Called Under store->mu)
 * ============================================================================ */

static ssize_t index_find_locked(const TriPiResponseStore *store, const char *response_id) {
    for (size_t i = 0; i < store->n_entries; i++) {
        if (strcmp(store->entries[i].response_id, response_id) == 0) return (ssize_t)i;
    }
    return -1;
}

static bool entry_is_expired(const RStoreIndexEntry *e, int64_t now_sec) {
    return (e->expires_at > 0 && now_sec >= e->expires_at);
}

static uint64_t tenant_bytes_locked(const TriPiResponseStore *store, const char *tenant_id) {
    uint64_t sum = 0u;
    for (size_t i = 0; i < store->n_entries; i++) {
        if (strcmp(store->entries[i].tenant_id, tenant_id) == 0) {
            sum += store->entries[i].record_bytes;
        }
    }
    return sum;
}

static void index_remove_at_locked(TriPiResponseStore *store, size_t idx, bool unlink_file) {
    if (idx >= store->n_entries) return;
    if (unlink_file) {
        char path[TRIPI_RESP_STORE_PATH_MAX + 128u];
        if (rstore_entry_path(store, store->entries[idx].response_id, path, sizeof(path)) == 0) {
            (void)unlink(path);
        }
    }
    uint64_t rb = store->entries[idx].record_bytes;
    if (store->total_bytes >= rb) store->total_bytes -= rb;
    else store->total_bytes = 0u;

    if (idx + 1u < store->n_entries) {
        store->entries[idx] = store->entries[store->n_entries - 1u];
    }
    store->n_entries--;
    store->stats.live_entries = store->n_entries;
    store->stats.total_bytes  = store->total_bytes;
}

static int index_append_locked(TriPiResponseStore *store, const RStoreIndexEntry *e) {
    if (store->n_entries == store->cap_entries) {
        size_t ncap = store->cap_entries ? store->cap_entries * 2u : 32u;
        if (ncap > SIZE_MAX / sizeof(RStoreIndexEntry)) return -1;
        RStoreIndexEntry *ne = (RStoreIndexEntry *)realloc(
            store->entries, ncap * sizeof(RStoreIndexEntry));
        if (!ne) return -1;
        store->entries     = ne;
        store->cap_entries = ncap;
    }
    store->entries[store->n_entries++] = *e;
    store->total_bytes += e->record_bytes;
    store->stats.live_entries = store->n_entries;
    store->stats.total_bytes  = store->total_bytes;
    return 0;
}

static size_t purge_expired_locked(TriPiResponseStore *store, int64_t now_sec) {
    size_t purged = 0u;
    size_t i = 0u;
    while (i < store->n_entries) {
        if (entry_is_expired(&store->entries[i], now_sec)) {
            index_remove_at_locked(store, i, true);
            purged++;
            store->stats.total_expired_purged++;
        } else {
            i++;
        }
    }
    if (purged > 0u && !store->cfg.disable_fsync) {
        (void)fsync_dir_path(store->cfg.dir);
    }
    return purged;
}

static bool evict_oldest_fifo_locked(TriPiResponseStore *store, const char *tenant_opt) {
    size_t victim = SIZE_MAX;
    uint64_t oldest_seq = UINT64_MAX;
    for (size_t i = 0; i < store->n_entries; i++) {
        if (tenant_opt && strcmp(store->entries[i].tenant_id, tenant_opt) != 0) continue;
        if (store->entries[i].seq < oldest_seq) {
            oldest_seq = store->entries[i].seq;
            victim = i;
        }
    }
    if (victim == SIZE_MAX) return false;
    index_remove_at_locked(store, victim, true);
    if (tenant_opt) store->stats.total_evictions_tenant++;
    else store->stats.total_evictions_global++;
    return true;
}

/* ============================================================================
 * Lifecycle: Open / Close
 * ============================================================================ */

TriPiResponseStore *tripi_response_store_open(const TriPiResponseStoreConfig *cfg,
                                              char *err, size_t err_cap) {
    if (err && err_cap > 0u) err[0] = '\0';
    if (!cfg) {
        rstore_set_err(err, err_cap, "null response store config");
        return NULL;
    }
    if (!cfg->enabled) {
        rstore_set_err(err, err_cap, "response store is disabled");
        return NULL;
    }
    if (tripi_response_store_config_validate(cfg, err, err_cap) != 0) {
        return NULL;
    }
    if (mkdir_p(cfg->dir, 0700) != 0) {
        rstore_set_err(err, err_cap, "cannot create response store dir '%s': %s",
                       cfg->dir, strerror(errno));
        return NULL;
    }

    TriPiResponseStore *store = (TriPiResponseStore *)calloc(1u, sizeof(TriPiResponseStore));
    if (!store) {
        rstore_set_err(err, err_cap, "out of memory allocating TriPiResponseStore");
        return NULL;
    }
    store->cfg = *cfg;
    if (pthread_mutex_init(&store->mu, NULL) != 0) {
        free(store);
        rstore_set_err(err, err_cap, "failed to initialize store mutex");
        return NULL;
    }
    store->mu_init  = true;
    store->next_seq = 1u;

    DIR *dp = opendir(store->cfg.dir);
    if (!dp) {
        rstore_set_err(err, err_cap, "cannot open response store dir '%s': %s",
                       store->cfg.dir, strerror(errno));
        tripi_response_store_close(store);
        return NULL;
    }

    int64_t now_sec = rstore_now_sec(store);
    struct dirent *de = NULL;
    while ((de = readdir(dp)) != NULL) {
        const char *name = de->d_name;
        if (strcmp(name, ".") == 0 || strcmp(name, "..") == 0) continue;

        char full[TRIPI_RESP_STORE_PATH_MAX + 300u];
        int fn = snprintf(full, sizeof(full), "%s/%s", store->cfg.dir, name);
        if (fn < 0 || (size_t)fn >= sizeof(full)) continue;

        /* Sweep orphan temp files from interrupted crashes */
        if (strncmp(name, ".tmp.", 5u) == 0) {
            (void)unlink(full);
            store->stats.total_orphans_swept++;
            continue;
        }

        size_t nlen = strlen(name);
        if (nlen <= RSTORE_EXT_LEN ||
            strcmp(name + nlen - RSTORE_EXT_LEN, RSTORE_EXT) != 0) {
            continue;
        }

        char id_buf[TRIPI_RESP_STORE_ID_MAX_LEN];
        size_t stem_len = nlen - RSTORE_EXT_LEN;
        if (stem_len >= sizeof(id_buf)) {
            store->stats.total_corrupt_skipped++;
            continue;
        }
        memcpy(id_buf, name, stem_len);
        id_buf[stem_len] = '\0';
        if (!tripi_response_store_id_valid(id_buf)) {
            store->stats.total_corrupt_skipped++;
            continue;
        }

        RStoreHeader hdr;
        TriPiJson *j = NULL;
        uint64_t fbytes = 0u;
        TriPiRespStoreStatus rs = read_verified_file(full, store->cfg.max_record_bytes,
                                                     &hdr, &j, &fbytes);
        if (rs != TRIPI_RESP_STORE_OK || !j) {
            tripi_json_free(j);
            store->stats.total_corrupt_skipped++;
            continue;
        }

        RStoreIndexEntry ent;
        bool ok = extract_index_entry_from_json(&hdr, fbytes, j, id_buf, &ent);
        tripi_json_free(j);
        if (!ok) {
            store->stats.total_corrupt_skipped++;
            continue;
        }

        if (entry_is_expired(&ent, now_sec)) {
            (void)unlink(full);
            store->stats.total_expired_purged++;
            continue;
        }

        if (ent.seq >= store->next_seq) {
            store->next_seq = ent.seq + 1u;
        }
        if (index_append_locked(store, &ent) != 0) {
            closedir(dp);
            rstore_set_err(err, err_cap, "out of memory loading response store index");
            tripi_response_store_close(store);
            return NULL;
        }
    }
    closedir(dp);

    /* Enforce configured quotas if reopened with tighter limits */
    while (store->total_bytes > store->cfg.global_max_bytes) {
        if (!evict_oldest_fifo_locked(store, NULL)) break;
    }
    return store;
}

void tripi_response_store_close(TriPiResponseStore *store) {
    if (!store) return;
    if (store->mu_init) {
        pthread_mutex_destroy(&store->mu);
        store->mu_init = false;
    }
    free(store->entries);
    store->entries = NULL;
    free(store);
}

/* ============================================================================
 * Put / Get / Delete
 * ============================================================================ */

TriPiRespStoreStatus tripi_response_store_put(TriPiResponseStore *store,
                                              const TriPiResponseStorePut *put,
                                              char *err, size_t err_cap) {
    if (err && err_cap > 0u) err[0] = '\0';
    if (!store) {
        rstore_set_err(err, err_cap, "response store is disabled");
        return TRIPI_RESP_STORE_ERR_DISABLED;
    }
    if (!put || !tripi_response_store_id_valid(put->response_id) ||
        !tenant_id_ok(put->tenant_id) || !model_id_ok(put->model_id) ||
        !config_digest_ok(put->config_digest) || put->turn_tokens < 0 ||
        !put->response_json || put->response_json_len == 0u) {
        rstore_set_err(err, err_cap, "invalid response store put arguments");
        return TRIPI_RESP_STORE_ERR_INVALID_ARG;
    }
    bool has_parent = (put->parent_response_id && put->parent_response_id[0] != '\0');
    if (has_parent) {
        if (!tripi_response_store_id_valid(put->parent_response_id)) {
            rstore_set_err(err, err_cap, "invalid parent_response_id");
            return TRIPI_RESP_STORE_ERR_INVALID_ARG;
        }
        if (strcmp(put->parent_response_id, put->response_id) == 0) {
            rstore_set_err(err, err_cap, "response cannot be its own parent");
            return TRIPI_RESP_STORE_ERR_CYCLE;
        }
    }

    /* Validate response_json parses cleanly before persisting */
    TriPiJson *jresp_snap = tripi_json_parse(put->response_json, put->response_json_len);
    if (!jresp_snap || jresp_snap->type != TRIPI_JSON_OBJECT) {
        tripi_json_free(jresp_snap);
        rstore_set_err(err, err_cap, "response_json must be a valid JSON object");
        return TRIPI_RESP_STORE_ERR_INVALID_ARG;
    }

    /* Defense-in-depth sanitization of instructions, input_msgs, and output_msgs */
    char *clean_inst = NULL;
    size_t clean_inst_len = 0u;
    if (put->instructions && put->instructions_len > 0u) {
        clean_inst = tripi_response_store_sanitize_text(
            put->instructions, put->instructions_len, &clean_inst_len, NULL, NULL);
        if (!clean_inst) {
            tripi_json_free(jresp_snap);
            rstore_set_err(err, err_cap, "out of memory sanitizing instructions");
            return TRIPI_RESP_STORE_ERR_OOM;
        }
    }
    TriPiJson *clean_in = tripi_response_store_sanitize_messages(put->input_msgs, false, NULL);
    TriPiJson *clean_out = tripi_response_store_sanitize_messages(put->output_msgs, true, NULL);
    if (!clean_in || !clean_out) {
        free(clean_inst);
        tripi_json_free(clean_in);
        tripi_json_free(clean_out);
        tripi_json_free(jresp_snap);
        rstore_set_err(err, err_cap, "failed to sanitize canonical turn messages");
        return TRIPI_RESP_STORE_ERR_OOM;
    }

    pthread_mutex_lock(&store->mu);

    int64_t now_sec = rstore_now_sec(store);
    (void)purge_expired_locked(store, now_sec);

    if (index_find_locked(store, put->response_id) >= 0) {
        pthread_mutex_unlock(&store->mu);
        free(clean_inst);
        tripi_json_free(clean_in);
        tripi_json_free(clean_out);
        tripi_json_free(jresp_snap);
        rstore_set_err(err, err_cap, "duplicate response_id '%s'", put->response_id);
        return TRIPI_RESP_STORE_ERR_DUPLICATE_ID;
    }

    if (has_parent) {
        ssize_t pidx = index_find_locked(store, put->parent_response_id);
        if (pidx < 0 || strcmp(store->entries[pidx].tenant_id, put->tenant_id) != 0) {
            pthread_mutex_unlock(&store->mu);
            free(clean_inst);
            tripi_json_free(clean_in);
            tripi_json_free(clean_out);
            tripi_json_free(jresp_snap);
            rstore_set_err(err, err_cap, "parent response not found");
            return TRIPI_RESP_STORE_ERR_NOT_FOUND;
        }
        const RStoreIndexEntry *pe = &store->entries[pidx];
        if (strcmp(pe->model_id, put->model_id) != 0) {
            pthread_mutex_unlock(&store->mu);
            free(clean_inst);
            tripi_json_free(clean_in);
            tripi_json_free(clean_out);
            tripi_json_free(jresp_snap);
            rstore_set_err(err, err_cap, "parent model mismatch");
            return TRIPI_RESP_STORE_ERR_MODEL_MISMATCH;
        }
        if (strcmp(pe->config_digest, put->config_digest) != 0) {
            pthread_mutex_unlock(&store->mu);
            free(clean_inst);
            tripi_json_free(clean_in);
            tripi_json_free(clean_out);
            tripi_json_free(jresp_snap);
            rstore_set_err(err, err_cap, "parent config_digest mismatch");
            return TRIPI_RESP_STORE_ERR_CONFIG_MISMATCH;
        }
    }

    int64_t created_at = (put->created_at > 0) ? put->created_at : now_sec;
    int64_t ttl = (put->ttl_sec_override > 0) ? put->ttl_sec_override : store->cfg.ttl_sec;
    if (ttl > TRIPI_RESP_STORE_MAX_TTL_SEC) ttl = TRIPI_RESP_STORE_MAX_TTL_SEC;
    int64_t expires_at = created_at + ttl;
    uint64_t seq = store->next_seq;

    /* Serialize canonical payload JSON */
    TriPiJsonBuf jb;
    tripi_jb_init(&jb, put->response_json_len + 1024u);
    if (!jb.buf) {
        pthread_mutex_unlock(&store->mu);
        free(clean_inst);
        tripi_json_free(clean_in);
        tripi_json_free(clean_out);
        tripi_json_free(jresp_snap);
        rstore_set_err(err, err_cap, "out of memory serializing store record");
        return TRIPI_RESP_STORE_ERR_OOM;
    }

    tripi_jb_printf(&jb, "{\"format_version\":%u,\"response_id\":",
                    TRIPI_RESP_STORE_FORMAT_VERSION);
    tripi_jb_cstr(&jb, put->response_id);
    tripi_jb_puts(&jb, ",\"tenant_id\":");
    tripi_jb_cstr(&jb, put->tenant_id);
    tripi_jb_puts(&jb, ",\"model_id\":");
    tripi_jb_cstr(&jb, put->model_id);
    tripi_jb_puts(&jb, ",\"config_digest\":");
    tripi_jb_cstr(&jb, put->config_digest);
    tripi_jb_puts(&jb, ",\"parent_response_id\":");
    tripi_jb_cstr(&jb, has_parent ? put->parent_response_id : "");
    tripi_jb_printf(&jb, ",\"created_at\":%lld,\"expires_at\":%lld,\"seq\":%llu,\"turn_tokens\":%d",
                    (long long)created_at, (long long)expires_at,
                    (unsigned long long)seq, (int)put->turn_tokens);
    tripi_jb_puts(&jb, ",\"instructions\":");
    if (clean_inst && clean_inst_len > 0u) tripi_jb_str(&jb, clean_inst, clean_inst_len);
    else tripi_jb_puts(&jb, "null");
    tripi_jb_puts(&jb, ",\"input_msgs\":");
    tripi_jb_json(&jb, clean_in);
    tripi_jb_puts(&jb, ",\"output_msgs\":");
    tripi_jb_json(&jb, clean_out);
    tripi_jb_puts(&jb, ",\"response_json\":");
    tripi_jb_json(&jb, jresp_snap);
    tripi_jb_putc(&jb, '}');

    free(clean_inst);
    tripi_json_free(clean_in);
    tripi_json_free(clean_out);
    tripi_json_free(jresp_snap);

    if (!jb.buf) {
        pthread_mutex_unlock(&store->mu);
        rstore_set_err(err, err_cap, "out of memory growing store record buffer");
        return TRIPI_RESP_STORE_ERR_OOM;
    }

    uint64_t rec_bytes = (uint64_t)RSTORE_HDR_BYTES + (uint64_t)jb.len;
    if (rec_bytes > store->cfg.max_record_bytes ||
        rec_bytes > store->cfg.tenant_max_bytes ||
        rec_bytes > store->cfg.global_max_bytes) {
        tripi_jb_free(&jb);
        pthread_mutex_unlock(&store->mu);
        rstore_set_err(err, err_cap, "response record (%llu bytes) exceeds configured quota",
                       (unsigned long long)rec_bytes);
        return TRIPI_RESP_STORE_ERR_TOO_LARGE;
    }

    /* FIFO eviction: per-tenant quota first, then global quota */
    bool evicted_any = false;
    while (tenant_bytes_locked(store, put->tenant_id) + rec_bytes > store->cfg.tenant_max_bytes) {
        if (!evict_oldest_fifo_locked(store, put->tenant_id)) break;
        evicted_any = true;
    }
    while (store->total_bytes + rec_bytes > store->cfg.global_max_bytes) {
        if (!evict_oldest_fifo_locked(store, NULL)) break;
        evicted_any = true;
    }

    RStoreHeader hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.format_version = TRIPI_RESP_STORE_FORMAT_VERSION;
    hdr.flags          = 0u;
    hdr.created_at     = created_at;
    hdr.expires_at     = expires_at;
    hdr.seq            = seq;
    hdr.payload_bytes  = (uint64_t)jb.len;
    hdr.turn_tokens    = (int64_t)put->turn_tokens;
    sha256_bytes(jb.buf, jb.len, hdr.payload_sha256);

    uint8_t raw_hdr[RSTORE_HDR_BYTES];
    encode_header(&hdr, raw_hdr);

    char final_path[TRIPI_RESP_STORE_PATH_MAX + 128u];
    if (rstore_entry_path(store, put->response_id, final_path, sizeof(final_path)) != 0) {
        tripi_jb_free(&jb);
        pthread_mutex_unlock(&store->mu);
        rstore_set_err(err, err_cap, "response file path too long");
        return TRIPI_RESP_STORE_ERR_IO;
    }

    if (rstore_write_file_atomic(store->cfg.dir, final_path, put->response_id,
                                 raw_hdr, jb.buf, jb.len, !store->cfg.disable_fsync) != 0) {
        int saved = errno;
        tripi_jb_free(&jb);
        pthread_mutex_unlock(&store->mu);
        rstore_set_err(err, err_cap, "atomic persist failed: %s", strerror(saved));
        return TRIPI_RESP_STORE_ERR_IO;
    }
    tripi_jb_free(&jb);

    if (evicted_any && !store->cfg.disable_fsync) {
        (void)fsync_dir_path(store->cfg.dir);
    }

    RStoreIndexEntry ent;
    memset(&ent, 0, sizeof(ent));
    snprintf(ent.response_id, sizeof(ent.response_id), "%s", put->response_id);
    snprintf(ent.tenant_id, sizeof(ent.tenant_id), "%s", put->tenant_id);
    snprintf(ent.model_id, sizeof(ent.model_id), "%s", put->model_id);
    snprintf(ent.config_digest, sizeof(ent.config_digest), "%s", put->config_digest);
    if (has_parent) {
        snprintf(ent.parent_response_id, sizeof(ent.parent_response_id), "%s",
                 put->parent_response_id);
    }
    ent.format_version = TRIPI_RESP_STORE_FORMAT_VERSION;
    ent.created_at     = created_at;
    ent.expires_at     = expires_at;
    ent.seq            = seq;
    ent.record_bytes   = rec_bytes;
    ent.turn_tokens    = put->turn_tokens;

    if (index_append_locked(store, &ent) != 0) {
        (void)unlink(final_path);
        pthread_mutex_unlock(&store->mu);
        rstore_set_err(err, err_cap, "out of memory updating store index");
        return TRIPI_RESP_STORE_ERR_OOM;
    }

    store->next_seq = seq + 1u;
    store->stats.total_puts++;
    pthread_mutex_unlock(&store->mu);
    return TRIPI_RESP_STORE_OK;
}

TriPiRespStoreStatus tripi_response_store_get(TriPiResponseStore *store,
                                              const char *tenant_id,
                                              const char *response_id,
                                              TriPiResponseStoreRecord *out,
                                              char *err, size_t err_cap) {
    if (err && err_cap > 0u) err[0] = '\0';
    if (out) memset(out, 0, sizeof(*out));
    if (!store) {
        rstore_set_err(err, err_cap, "response store is disabled");
        return TRIPI_RESP_STORE_ERR_DISABLED;
    }
    if (!tenant_id_ok(tenant_id) || !out) {
        rstore_set_err(err, err_cap, "invalid arguments to response_store_get");
        return TRIPI_RESP_STORE_ERR_INVALID_ARG;
    }
    if (!tripi_response_store_id_valid(response_id)) {
        rstore_set_err(err, err_cap, "response not found");
        return TRIPI_RESP_STORE_ERR_NOT_FOUND;
    }

    pthread_mutex_lock(&store->mu);
    store->stats.total_gets++;

    ssize_t idx = index_find_locked(store, response_id);
    if (idx < 0) {
        pthread_mutex_unlock(&store->mu);
        rstore_set_err(err, err_cap, "response not found");
        return TRIPI_RESP_STORE_ERR_NOT_FOUND;
    }
    /* STRICT tenant check BEFORE expiry/integrity so cross-tenant existence never leaks! */
    if (strcmp(store->entries[idx].tenant_id, tenant_id) != 0) {
        store->stats.total_cross_tenant_misses++;
        pthread_mutex_unlock(&store->mu);
        rstore_set_err(err, err_cap, "response not found");
        return TRIPI_RESP_STORE_ERR_NOT_FOUND;
    }

    int64_t now_sec = rstore_now_sec(store);
    if (entry_is_expired(&store->entries[idx], now_sec)) {
        index_remove_at_locked(store, (size_t)idx, true);
        store->stats.total_expired_purged++;
        pthread_mutex_unlock(&store->mu);
        rstore_set_err(err, err_cap, "response expired");
        return TRIPI_RESP_STORE_ERR_EXPIRED;
    }

    RStoreIndexEntry ent = store->entries[idx];
    char path[TRIPI_RESP_STORE_PATH_MAX + 128u];
    if (rstore_entry_path(store, ent.response_id, path, sizeof(path)) != 0) {
        pthread_mutex_unlock(&store->mu);
        return TRIPI_RESP_STORE_ERR_IO;
    }

    RStoreHeader hdr;
    TriPiJson *j = NULL;
    uint64_t fbytes = 0u;
    TriPiRespStoreStatus rs = read_verified_file(path, store->cfg.max_record_bytes,
                                                 &hdr, &j, &fbytes);
    pthread_mutex_unlock(&store->mu);

    if (rs != TRIPI_RESP_STORE_OK || !j) {
        tripi_json_free(j);
        rstore_set_err(err, err_cap, "response record integrity check failed");
        return (rs == TRIPI_RESP_STORE_ERR_NOT_FOUND) ? rs : TRIPI_RESP_STORE_ERR_CORRUPT;
    }

    const TriPiJson *jresp = tripi_json_get(j, "response_json");
    if (!jresp || jresp->type != TRIPI_JSON_OBJECT) {
        tripi_json_free(j);
        rstore_set_err(err, err_cap, "response_json missing in persisted record");
        return TRIPI_RESP_STORE_ERR_CORRUPT;
    }

    TriPiJsonBuf rbuf;
    tripi_jb_init(&rbuf, 512u);
    if (!rbuf.buf) {
        tripi_json_free(j);
        return TRIPI_RESP_STORE_ERR_OOM;
    }
    tripi_jb_json(&rbuf, jresp);
    tripi_json_free(j);
    if (!rbuf.buf) return TRIPI_RESP_STORE_ERR_OOM;

    snprintf(out->response_id, sizeof(out->response_id), "%s", ent.response_id);
    snprintf(out->tenant_id, sizeof(out->tenant_id), "%s", ent.tenant_id);
    snprintf(out->model_id, sizeof(out->model_id), "%s", ent.model_id);
    snprintf(out->config_digest, sizeof(out->config_digest), "%s", ent.config_digest);
    snprintf(out->parent_response_id, sizeof(out->parent_response_id), "%s", ent.parent_response_id);
    out->created_at        = ent.created_at;
    out->expires_at        = ent.expires_at;
    out->seq               = ent.seq;
    out->record_bytes      = fbytes;
    out->turn_tokens       = ent.turn_tokens;
    out->response_json     = rbuf.buf;
    out->response_json_len = rbuf.len;
    return TRIPI_RESP_STORE_OK;
}

void tripi_response_store_record_free(TriPiResponseStoreRecord *rec) {
    if (!rec) return;
    free(rec->response_json);
    memset(rec, 0, sizeof(*rec));
}

TriPiRespStoreStatus tripi_response_store_delete(TriPiResponseStore *store,
                                                 const char *tenant_id,
                                                 const char *response_id,
                                                 char *err, size_t err_cap) {
    if (err && err_cap > 0u) err[0] = '\0';
    if (!store) {
        rstore_set_err(err, err_cap, "response store is disabled");
        return TRIPI_RESP_STORE_ERR_DISABLED;
    }
    if (!tenant_id_ok(tenant_id)) {
        rstore_set_err(err, err_cap, "invalid tenant_id");
        return TRIPI_RESP_STORE_ERR_INVALID_ARG;
    }
    if (!tripi_response_store_id_valid(response_id)) {
        rstore_set_err(err, err_cap, "response not found");
        return TRIPI_RESP_STORE_ERR_NOT_FOUND;
    }

    pthread_mutex_lock(&store->mu);
    ssize_t idx = index_find_locked(store, response_id);
    if (idx < 0) {
        pthread_mutex_unlock(&store->mu);
        rstore_set_err(err, err_cap, "response not found");
        return TRIPI_RESP_STORE_ERR_NOT_FOUND;
    }
    /* STRICT tenant isolation: cross-tenant delete returns 404 without modifying state */
    if (strcmp(store->entries[idx].tenant_id, tenant_id) != 0) {
        store->stats.total_cross_tenant_misses++;
        pthread_mutex_unlock(&store->mu);
        rstore_set_err(err, err_cap, "response not found");
        return TRIPI_RESP_STORE_ERR_NOT_FOUND;
    }

    index_remove_at_locked(store, (size_t)idx, true);
    if (!store->cfg.disable_fsync) {
        (void)fsync_dir_path(store->cfg.dir);
    }
    store->stats.total_deletes++;
    pthread_mutex_unlock(&store->mu);
    return TRIPI_RESP_STORE_OK;
}

/* ============================================================================
 * Continuation Chain Reconstruction (Verified Ancestor Walk)
 * ============================================================================ */

static int answered_tools_append(TriPiResponseChain *chain,
                                 const char *call_id,
                                 const char *output,
                                 size_t output_len,
                                 size_t *cap) {
    if (!call_id || !call_id[0]) return 0;
    for (size_t i = 0; i < chain->n_answered_tools; i++) {
        if (strcmp(chain->answered_tools[i].call_id, call_id) == 0) return 0;
    }
    if (chain->n_answered_tools == *cap) {
        size_t ncap = (*cap > 0u) ? (*cap * 2u) : 8u;
        TriPiRespAnsweredTool *na = (TriPiRespAnsweredTool *)realloc(
            chain->answered_tools, ncap * sizeof(TriPiRespAnsweredTool));
        if (!na) return -1;
        chain->answered_tools = na;
        *cap = ncap;
    }
    char *cid = strdup(call_id);
    char *out = (char *)malloc(output_len + 1u);
    if (!cid || !out) {
        free(cid);
        free(out);
        return -1;
    }
    if (output_len > 0u && output) memcpy(out, output, output_len);
    out[output_len] = '\0';
    chain->answered_tools[chain->n_answered_tools].call_id    = cid;
    chain->answered_tools[chain->n_answered_tools].output     = out;
    chain->answered_tools[chain->n_answered_tools].output_len = output_len;
    chain->n_answered_tools++;
    return 0;
}

static int append_msg_array_to_jb(const TriPiJson *arr,
                                  TriPiJsonBuf *jb,
                                  size_t *io_emitted,
                                  TriPiResponseChain *chain,
                                  size_t *io_ans_cap) {
    if (!arr || arr->type != TRIPI_JSON_ARRAY) return 0;
    for (size_t i = 0; i < arr->v.arr.len; i++) {
        const TriPiJson *m = arr->v.arr.items[i];
        if (!m || m->type != TRIPI_JSON_OBJECT) continue;
        const char *role = tripi_json_get_str(m, "role", "");
        if (!role[0] || strcmp(role, "reasoning") == 0 || strcmp(role, "thinking") == 0) {
            continue;
        }
        if (strcmp(role, "tool") == 0) {
            const char *cid = tripi_json_get_str(m, "tool_call_id", NULL);
            const TriPiJson *jc = tripi_json_get(m, "content");
            const char *cs = (jc && jc->type == TRIPI_JSON_STRING && jc->v.str.s) ? jc->v.str.s : "";
            size_t clen = (jc && jc->type == TRIPI_JSON_STRING) ? jc->v.str.len : 0u;
            if (cid && cid[0]) {
                if (answered_tools_append(chain, cid, cs, clen, io_ans_cap) != 0) return -1;
            }
        }
        if ((*io_emitted)++ > 0u) tripi_jb_putc(jb, ',');
        tripi_jb_json(jb, m);
    }
    return 0;
}

TriPiRespStoreStatus tripi_response_store_reconstruct_chain(
    TriPiResponseStore *store,
    const char *tenant_id,
    const char *model_id,
    const char *config_digest,
    const char *prev_id,
    uint32_t max_depth,
    int64_t max_tokens,
    TriPiResponseChain *out_chain,
    char *err,
    size_t err_cap
) {
    if (err && err_cap > 0u) err[0] = '\0';
    if (out_chain) memset(out_chain, 0, sizeof(*out_chain));

    if (!store) {
        rstore_set_err(err, err_cap, "response store is disabled");
        return TRIPI_RESP_STORE_ERR_DISABLED;
    }
    if (!tenant_id_ok(tenant_id) || !model_id_ok(model_id) ||
        !config_digest_ok(config_digest) || !out_chain) {
        rstore_set_err(err, err_cap, "invalid arguments to reconstruct_chain");
        return TRIPI_RESP_STORE_ERR_INVALID_ARG;
    }
    if (!tripi_response_store_id_valid(prev_id)) {
        rstore_set_err(err, err_cap, "previous_response_id not found");
        return TRIPI_RESP_STORE_ERR_NOT_FOUND;
    }

    uint32_t eff_max_depth = store->cfg.max_depth;
    if (max_depth > 0u && max_depth < eff_max_depth) {
        eff_max_depth = max_depth;
    }
    if (eff_max_depth == 0u || eff_max_depth > TRIPI_RESP_STORE_HARD_MAX_DEPTH) {
        eff_max_depth = TRIPI_RESP_STORE_HARD_MAX_DEPTH;
    }

    typedef struct {
        RStoreIndexEntry ent;
        TriPiJson       *payload;
    } ChainNode;

    ChainNode *nodes = (ChainNode *)calloc((size_t)eff_max_depth, sizeof(ChainNode));
    if (!nodes) {
        rstore_set_err(err, err_cap, "out of memory allocating chain walk buffer");
        return TRIPI_RESP_STORE_ERR_OOM;
    }
    size_t n_nodes = 0u;
    TriPiRespStoreStatus status = TRIPI_RESP_STORE_OK;

    pthread_mutex_lock(&store->mu);
    store->stats.total_reconstructs++;
    int64_t now_sec = rstore_now_sec(store);
    int64_t total_tokens = 0;

    char cur_id[TRIPI_RESP_STORE_ID_MAX_LEN];
    snprintf(cur_id, sizeof(cur_id), "%s", prev_id);

    while (cur_id[0] != '\0') {
        /* Cycle guard against already-visited IDs in this walk */
        for (size_t v = 0; v < n_nodes; v++) {
            if (strcmp(nodes[v].ent.response_id, cur_id) == 0) {
                rstore_set_err(err, err_cap, "cycle detected in continuation chain at '%s'", cur_id);
                status = TRIPI_RESP_STORE_ERR_CYCLE;
                break;
            }
        }
        if (status != TRIPI_RESP_STORE_OK) break;

        if (n_nodes >= (size_t)eff_max_depth) {
            rstore_set_err(err, err_cap, "continuation chain exceeds max depth (%u)", eff_max_depth);
            status = TRIPI_RESP_STORE_ERR_DEPTH_EXCEEDED;
            break;
        }

        ssize_t idx = index_find_locked(store, cur_id);
        if (idx < 0) {
            if (n_nodes == 0u) {
                rstore_set_err(err, err_cap, "previous_response_id not found");
                status = TRIPI_RESP_STORE_ERR_NOT_FOUND;
            } else {
                rstore_set_err(err, err_cap, "continuation ancestor '%s' was deleted or evicted",
                               cur_id);
                status = TRIPI_RESP_STORE_ERR_BROKEN_CHAIN;
            }
            break;
        }

        /* 1. Verify tenant ownership FIRST (never leak cross-tenant existence!) */
        if (strcmp(store->entries[idx].tenant_id, tenant_id) != 0) {
            store->stats.total_cross_tenant_misses++;
            rstore_set_err(err, err_cap, "previous_response_id not found");
            status = TRIPI_RESP_STORE_ERR_NOT_FOUND;
            break;
        }

        /* 2. Verify TTL expiry */
        if (entry_is_expired(&store->entries[idx], now_sec)) {
            index_remove_at_locked(store, (size_t)idx, true);
            store->stats.total_expired_purged++;
            rstore_set_err(err, err_cap, "continuation response expired");
            status = TRIPI_RESP_STORE_ERR_EXPIRED;
            break;
        }

        RStoreIndexEntry ent = store->entries[idx];

        /* 3. Verify format version */
        if (ent.format_version != TRIPI_RESP_STORE_FORMAT_VERSION) {
            rstore_set_err(err, err_cap, "unsupported continuation record format version %u",
                           ent.format_version);
            status = TRIPI_RESP_STORE_ERR_CORRUPT;
            break;
        }

        /* 4. Verify model & config compatibility */
        if (strcmp(ent.model_id, model_id) != 0) {
            rstore_set_err(err, err_cap,
                           "model mismatch: response bound to '%s', request asked for '%s'",
                           ent.model_id, model_id);
            status = TRIPI_RESP_STORE_ERR_MODEL_MISMATCH;
            break;
        }
        if (strcmp(ent.config_digest, config_digest) != 0) {
            rstore_set_err(err, err_cap,
                           "config_digest mismatch for continuation '%s'", ent.response_id);
            status = TRIPI_RESP_STORE_ERR_CONFIG_MISMATCH;
            break;
        }

        /* 5. Read & SHA-256 verify on-disk payload for full integrity */
        char path[TRIPI_RESP_STORE_PATH_MAX + 128u];
        if (rstore_entry_path(store, ent.response_id, path, sizeof(path)) != 0) {
            rstore_set_err(err, err_cap, "response path overflow");
            status = TRIPI_RESP_STORE_ERR_IO;
            break;
        }
        RStoreHeader hdr;
        TriPiJson *j = NULL;
        uint64_t fbytes = 0u;
        TriPiRespStoreStatus rs = read_verified_file(path, store->cfg.max_record_bytes,
                                                     &hdr, &j, &fbytes);
        if (rs != TRIPI_RESP_STORE_OK || !j) {
            tripi_json_free(j);
            rstore_set_err(err, err_cap, "continuation record '%s' failed checksum verification",
                           ent.response_id);
            status = (rs == TRIPI_RESP_STORE_ERR_NOT_FOUND)
                   ? TRIPI_RESP_STORE_ERR_BROKEN_CHAIN : TRIPI_RESP_STORE_ERR_CORRUPT;
            break;
        }

        RStoreIndexEntry disk_ent;
        if (!extract_index_entry_from_json(&hdr, fbytes, j, ent.response_id, &disk_ent) ||
            strcmp(disk_ent.tenant_id, tenant_id) != 0 ||
            strcmp(disk_ent.model_id, model_id) != 0 ||
            strcmp(disk_ent.config_digest, config_digest) != 0) {
            tripi_json_free(j);
            rstore_set_err(err, err_cap, "continuation record metadata mismatch on disk");
            status = TRIPI_RESP_STORE_ERR_CORRUPT;
            break;
        }

        /* 6. Cumulative token budget check BEFORE reconstructing prompt */
        if (disk_ent.turn_tokens > 0) {
            if (total_tokens > INT64_MAX - (int64_t)disk_ent.turn_tokens) {
                tripi_json_free(j);
                rstore_set_err(err, err_cap, "continuation token count overflow");
                status = TRIPI_RESP_STORE_ERR_TOKEN_BUDGET;
                break;
            }
            total_tokens += (int64_t)disk_ent.turn_tokens;
        }
        if (max_tokens > 0 && total_tokens > max_tokens) {
            tripi_json_free(j);
            rstore_set_err(err, err_cap,
                           "continuation history tokens (%lld) exceed budget (%lld)",
                           (long long)total_tokens, (long long)max_tokens);
            status = TRIPI_RESP_STORE_ERR_TOKEN_BUDGET;
            break;
        }

        nodes[n_nodes].ent     = disk_ent;
        nodes[n_nodes].payload = j;
        n_nodes++;

        if (disk_ent.parent_response_id[0] != '\0') {
            snprintf(cur_id, sizeof(cur_id), "%s", disk_ent.parent_response_id);
        } else {
            cur_id[0] = '\0';
        }
    }

    pthread_mutex_unlock(&store->mu);

    if (status != TRIPI_RESP_STORE_OK) {
        for (size_t i = 0; i < n_nodes; i++) tripi_json_free(nodes[i].payload);
        free(nodes);
        return status;
    }

    /* Assemble chronological canonical history from root (nodes[n_nodes-1]) to tip (nodes[0]) */
    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 1024u);
    if (!jb.buf) {
        for (size_t i = 0; i < n_nodes; i++) tripi_json_free(nodes[i].payload);
        free(nodes);
        rstore_set_err(err, err_cap, "out of memory assembling reconstructed chain");
        return TRIPI_RESP_STORE_ERR_OOM;
    }

    tripi_jb_putc(&jb, '[');
    size_t emitted = 0u;
    size_t ans_cap = 0u;
    const char *eff_inst = NULL;
    size_t eff_inst_len = 0u;

    for (size_t rev = n_nodes; rev > 0u; rev--) {
        const TriPiJson *p = nodes[rev - 1u].payload;
        const TriPiJson *jinst = tripi_json_get(p, "instructions");
        if (jinst && jinst->type == TRIPI_JSON_STRING && jinst->v.str.len > 0u) {
            eff_inst     = jinst->v.str.s;
            eff_inst_len = jinst->v.str.len;
        }
        const TriPiJson *jin  = tripi_json_get(p, "input_msgs");
        const TriPiJson *jout = tripi_json_get(p, "output_msgs");
        if (append_msg_array_to_jb(jin, &jb, &emitted, out_chain, &ans_cap) != 0 ||
            append_msg_array_to_jb(jout, &jb, &emitted, out_chain, &ans_cap) != 0) {
            tripi_jb_free(&jb);
            tripi_response_chain_free(out_chain);
            for (size_t i = 0; i < n_nodes; i++) tripi_json_free(nodes[i].payload);
            free(nodes);
            rstore_set_err(err, err_cap, "out of memory building reconstructed messages");
            return TRIPI_RESP_STORE_ERR_OOM;
        }
    }
    tripi_jb_putc(&jb, ']');

    if (eff_inst && eff_inst_len > 0u) {
        out_chain->instructions = (char *)malloc(eff_inst_len + 1u);
        if (!out_chain->instructions) {
            tripi_jb_free(&jb);
            tripi_response_chain_free(out_chain);
            for (size_t i = 0; i < n_nodes; i++) tripi_json_free(nodes[i].payload);
            free(nodes);
            rstore_set_err(err, err_cap, "out of memory copying inherited instructions");
            return TRIPI_RESP_STORE_ERR_OOM;
        }
        memcpy(out_chain->instructions, eff_inst, eff_inst_len);
        out_chain->instructions[eff_inst_len] = '\0';
        out_chain->instructions_len = eff_inst_len;
    }

    out_chain->messages = jb.buf ? tripi_json_parse(jb.buf, jb.len) : NULL;
    tripi_jb_free(&jb);

    if (!out_chain->messages || out_chain->messages->type != TRIPI_JSON_ARRAY) {
        tripi_response_chain_free(out_chain);
        for (size_t i = 0; i < n_nodes; i++) tripi_json_free(nodes[i].payload);
        free(nodes);
        rstore_set_err(err, err_cap, "failed to parse reconstructed message chain");
        return TRIPI_RESP_STORE_ERR_CORRUPT;
    }

    out_chain->depth          = (uint32_t)n_nodes;
    out_chain->history_tokens = total_tokens;
    snprintf(out_chain->root_response_id, sizeof(out_chain->root_response_id), "%s",
             nodes[n_nodes - 1u].ent.response_id);
    snprintf(out_chain->tip_response_id, sizeof(out_chain->tip_response_id), "%s",
             nodes[0].ent.response_id);

    for (size_t i = 0; i < n_nodes; i++) tripi_json_free(nodes[i].payload);
    free(nodes);
    return TRIPI_RESP_STORE_OK;
}

void tripi_response_chain_free(TriPiResponseChain *chain) {
    if (!chain) return;
    tripi_json_free(chain->messages);
    free(chain->instructions);
    if (chain->answered_tools) {
        for (size_t i = 0; i < chain->n_answered_tools; i++) {
            free(chain->answered_tools[i].call_id);
            free(chain->answered_tools[i].output);
        }
        free(chain->answered_tools);
    }
    memset(chain, 0, sizeof(*chain));
}

/* ============================================================================
 * Maintenance & Introspection
 * ============================================================================ */

size_t tripi_response_store_purge_expired(TriPiResponseStore *store) {
    if (!store) return 0u;
    pthread_mutex_lock(&store->mu);
    size_t n = purge_expired_locked(store, rstore_now_sec(store));
    pthread_mutex_unlock(&store->mu);
    return n;
}

void tripi_response_store_get_stats(TriPiResponseStore *store, TriPiResponseStoreStats *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!store) return;
    pthread_mutex_lock(&store->mu);
    *out = store->stats;
    out->live_entries = store->n_entries;
    out->total_bytes  = store->total_bytes;
    pthread_mutex_unlock(&store->mu);
}

uint64_t tripi_response_store_tenant_bytes(TriPiResponseStore *store, const char *tenant_id) {
    if (!store || !tenant_id_ok(tenant_id)) return 0u;
    pthread_mutex_lock(&store->mu);
    uint64_t b = tenant_bytes_locked(store, tenant_id);
    pthread_mutex_unlock(&store->mu);
    return b;
}
