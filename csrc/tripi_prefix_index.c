/*
 * tripi_prefix_index.c - Bounded, restartable cross-process longest-prefix disk
 *                        checkpoint index over full v2 context identity (R7).
 *
 * Concurrency & crash-safety protocol:
 *   1. Lock ordering (strictly acyclic):
 *        idx->mu (intra-process pthread mutex)
 *          -> .index.lock (cross-process flock on fresh O_CLOEXEC open fd)
 *            -> per-file flock (ALWAYS non-blocking LOCK_NB)
 *      Heavy I/O (temp write + fsync in publish; token + payload verification in
 *      find_longest) runs OUTSIDE idx->mu and OUTSIDE .index.lock.
 *   2. Live temp files vs orphans:
 *      Writers acquire LOCK_SH(.index.lock) solely around open(O_CREAT|O_EXCL)
 *      + flock(tmp_fd, LOCK_EX|LOCK_NB), then release LOCK_SH(.index.lock) before
 *      writing and fsyncing. Sweepers hold LOCK_EX(.index.lock) and test each
 *      .tmp.* file with flock(LOCK_EX|LOCK_NB): EWOULDBLOCK guarantees a live
 *      writer; success guarantees a dead orphan that can be unlinked immediately.
 *   3. Reader leases vs eviction/replacement:
 *      Readers hold LOCK_SH(.index.lock) while opening <prefix_key>.tpx2 and
 *      taking flock(ckpt_fd, LOCK_SH|LOCK_NB), then release LOCK_SH(.index.lock)
 *      while retaining flock(ckpt_fd, LOCK_SH) through verification and restore.
 *      Evictors/publishers hold LOCK_EX(.index.lock) and probe victims with
 *      flock(LOCK_EX|LOCK_NB): EWOULDBLOCK strictly protects leased checkpoints
 *      across both threads and processes.
 *   4. Cross-process freshness & LRU:
 *      .index.lock carries a 32-byte checksummed PrefixLockMeta (dir_gen +
 *      monotonic lru_clock_ns). Mutations bump dir_gen; hits advance file mtime
 *      via futimens() beyond lru_clock_ns; quota scans inspect live filesystem
 *      st_mtim so cross-process LRU order is deterministic even within 1 ms.
 */
#define _GNU_SOURCE

#include "tripi_prefix_index.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

/* ============================================================================
 * Constants & Binary Format Definitions
 * ============================================================================ */

#define PIDX_FILE_MAGIC        "TPFX0002"
#define PIDX_LOCK_MAGIC        "TPXLCK01"
#define PIDX_LOCK_FILENAME     ".index.lock"
#define PIDX_EXT               ".tpx2"
#define PIDX_EXT_LEN           5u
#define PIDX_FILENAME_LEN      (64u + PIDX_EXT_LEN) /* 69: <64 hex>.tpx2 */
#define PIDX_IO_CHUNK_MAX      (64u << 20)
#define PIDX_TOKEN_CHUNK_COUNT 4096
#define PIDX_VERIFY_BUF_BYTES  65536u
#define PIDX_LOCK_META_BYTES   32u

/* Header byte offsets (exact, endian-independent, 384 bytes total) */
#define HDR_OFF_MAGIC          0u
#define HDR_OFF_FMT_VER        8u
#define HDR_OFF_KEY_VER        12u
#define HDR_OFF_CTX_HEX        16u
#define HDR_OFF_PREFIX_HEX     80u
#define HDR_OFF_FAMILY         144u
#define HDR_OFF_NL             148u
#define HDR_OFF_H              152u
#define HDR_OFF_NH             156u
#define HDR_OFF_NKV            160u
#define HDR_OFF_HD             164u
#define HDR_OFF_KV_TYPE        168u
#define HDR_OFF_KV_WINDOW      172u
#define HDR_OFF_KV_SINKS       176u
#define HDR_OFF_TMAX           180u
#define HDR_OFF_FLAGS          184u
#define HDR_OFF_N_LORAS        188u
#define HDR_OFF_N_TOKENS       192u
#define HDR_OFF_RESERVED0      196u
#define HDR_OFF_PAYLOAD_BYTES  200u
#define HDR_OFF_CREATED_SEQ    208u
#define HDR_OFF_SAMPLES        216u
#define HDR_OFF_TOKENS_SHA     248u
#define HDR_OFF_PAYLOAD_SHA    280u
#define HDR_OFF_RESERVED1      312u
#define HDR_OFF_HEADER_SHA     352u
#define HDR_TOTAL_BYTES        384u

_Static_assert(HDR_TOTAL_BYTES == TRIPI_PREFIX_INDEX_HEADER_BYTES,
               "Prefix index header size mismatch");
_Static_assert(HDR_OFF_HEADER_SHA + TRIPI_SHA256_BYTES == HDR_TOTAL_BYTES,
               "header_sha256 must terminate the 384-byte header");

typedef struct {
    uint32_t          format_version;
    uint32_t          key_encoding_version;
    char              ctx_key_hex[TRIPI_SHA256_HEX];
    char              prefix_key_hex[TRIPI_SHA256_HEX];
    TriPiPrefixCompat compat;
    int32_t           n_tokens;
    uint64_t          payload_bytes;
    uint64_t          created_seq;
    int32_t           sample_tokens[TRIPI_PREFIX_INDEX_SAMPLE_COUNT];
    uint8_t           tokens_sha256[TRIPI_SHA256_BYTES];
    uint8_t           payload_sha256[TRIPI_SHA256_BYTES];
} PrefixHeader;

typedef struct {
    uint64_t dir_gen;
    uint64_t lru_clock_ns;
    bool     valid;
} PrefixLockMeta;

typedef struct {
    char              ctx_key_hex[TRIPI_SHA256_HEX];
    char              prefix_key_hex[TRIPI_SHA256_HEX];
    TriPiPrefixCompat compat;
    int32_t           n_tokens;
    int32_t           sample_tokens[TRIPI_PREFIX_INDEX_SAMPLE_COUNT];
    uint8_t           tokens_sha256[TRIPI_SHA256_BYTES];
    uint8_t           payload_sha256[TRIPI_SHA256_BYTES];
    uint64_t          payload_bytes;
    uint64_t          file_bytes;
    uint64_t          created_seq;
    uint64_t          mtime_ns;
    ino_t             ino;
} PrefixCacheEntry;

typedef struct {
    char     prefix_key_hex[TRIPI_SHA256_HEX];
    int32_t  n_tokens;
    uint64_t mtime_ns;
    uint64_t created_seq;
    uint64_t file_bytes;
    bool     leased;
} QuotaEntry;

typedef struct {
    char     prefix_key_hex[TRIPI_SHA256_HEX];
    int32_t  n_tokens;
    uint64_t mtime_ns;
    uint64_t created_seq;
} LookupCand;

struct TriPiPrefixIndex {
    pthread_mutex_t  mu;
    bool             mu_init;

    char             dir[TRIPI_PREFIX_INDEX_PATH_MAX];
    char             lock_path[TRIPI_PREFIX_INDEX_PATH_MAX];

    uint32_t         max_entries;
    uint64_t         max_bytes;
    int32_t          min_prefix_tokens;
    int32_t          min_tail_tokens;
    bool             disable_fsync;
    bool             skip_payload_verify_on_lookup;

    /* Protected by mu */
    PrefixCacheEntry *entries;
    size_t            n_entries;
    size_t            cap_entries;
    uint64_t          total_bytes;

    bool              scanned;
    uint64_t          cached_dir_gen;
    struct timespec   cached_dir_mtime;
    struct timespec   cached_dir_ctime;

    /* Counters (protected by mu except active_local_leases which is atomic) */
    _Atomic uint64_t  active_local_leases;
    uint64_t          lookups;
    uint64_t          hits;
    uint64_t          misses;
    uint64_t          corrupt_rejects;
    uint64_t          mismatch_rejects;
    uint64_t          publishes;
    uint64_t          dedup_publishes;
    uint64_t          quota_rejects;
    uint64_t          evictions;
    uint64_t          evicted_bytes;
    uint64_t          evict_blocked;
    uint64_t          orphans_swept;
    uint64_t          corrupt_swept;
    uint64_t          rescans;
};

static _Atomic uint64_t g_tmp_seq = 1;

/* ============================================================================
 * Portable LE Encoding, Hashing & Checked Syscall Helpers
 * ============================================================================ */

static void put_u32_le(uint8_t *dst, uint32_t v) {
    dst[0] = (uint8_t)(v & 0xFFu);
    dst[1] = (uint8_t)((v >> 8) & 0xFFu);
    dst[2] = (uint8_t)((v >> 16) & 0xFFu);
    dst[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static uint32_t get_u32_le(const uint8_t *src) {
    return ((uint32_t)src[0]) |
           ((uint32_t)src[1] << 8) |
           ((uint32_t)src[2] << 16) |
           ((uint32_t)src[3] << 24);
}

static void put_i32_le(uint8_t *dst, int32_t v) {
    put_u32_le(dst, (uint32_t)v);
}

static int32_t get_i32_le(const uint8_t *src) {
    return (int32_t)get_u32_le(src);
}

static void put_u64_le(uint8_t *dst, uint64_t v) {
    dst[0] = (uint8_t)(v & 0xFFu);
    dst[1] = (uint8_t)((v >> 8) & 0xFFu);
    dst[2] = (uint8_t)((v >> 16) & 0xFFu);
    dst[3] = (uint8_t)((v >> 24) & 0xFFu);
    dst[4] = (uint8_t)((v >> 32) & 0xFFu);
    dst[5] = (uint8_t)((v >> 40) & 0xFFu);
    dst[6] = (uint8_t)((v >> 48) & 0xFFu);
    dst[7] = (uint8_t)((v >> 56) & 0xFFu);
}

static uint64_t get_u64_le(const uint8_t *src) {
    return ((uint64_t)src[0]) |
           ((uint64_t)src[1] << 8) |
           ((uint64_t)src[2] << 16) |
           ((uint64_t)src[3] << 24) |
           ((uint64_t)src[4] << 32) |
           ((uint64_t)src[5] << 40) |
           ((uint64_t)src[6] << 48) |
           ((uint64_t)src[7] << 56);
}

static void sha256_raw(const void *data, size_t len, uint8_t out[TRIPI_SHA256_BYTES]) {
    TriPiSha256 h;
    tripi_sha256_init(&h);
    if (data && len > 0) tripi_sha256_update(&h, data, len);
    tripi_sha256_final(&h, out);
}

static uint64_t fnv1a_64(const uint8_t *data, size_t len) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; i++) {
        h ^= (uint64_t)data[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static bool is_lower_hex_n(const char *s, size_t n) {
    if (!s) return false;
    for (size_t i = 0; i < n; i++) {
        unsigned char c = (unsigned char)s[i];
        bool ok = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
        if (!ok) return false;
    }
    return true;
}

static bool is_ckpt_filename(const char *name) {
    if (!name) return false;
    if (strlen(name) != PIDX_FILENAME_LEN) return false;
    if (!is_lower_hex_n(name, 64u)) return false;
    return memcmp(name + 64u, PIDX_EXT, PIDX_EXT_LEN) == 0;
}

static uint64_t now_realtime_ns(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_REALTIME, &ts) != 0 || ts.tv_sec < 0) return 1000ULL;
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static uint64_t now_monotonic_ns(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0 || ts.tv_sec < 0) return 0ULL;
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static uint64_t timespec_to_ns(struct timespec ts) {
    if (ts.tv_sec < 0) return 0ULL;
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static struct timespec ns_to_timespec(uint64_t ns) {
    struct timespec ts;
    ts.tv_sec  = (time_t)(ns / 1000000000ULL);
    ts.tv_nsec = (long)(ns % 1000000000ULL);
    return ts;
}

static bool timespec_eq(struct timespec a, struct timespec b) {
    return a.tv_sec == b.tv_sec && a.tv_nsec == b.tv_nsec;
}

static int pidx_write_all_fd(int fd, const void *buf, size_t n) {
    if (n == 0) return 0;
    if (!buf) {
        errno = EINVAL;
        return -1;
    }
    const uint8_t *p = (const uint8_t *)buf;
    size_t done = 0;
    while (done < n) {
        size_t chunk = (n - done > PIDX_IO_CHUNK_MAX) ? PIDX_IO_CHUNK_MAX : (n - done);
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

static int pidx_pread_all_fd(int fd, void *dst, uint64_t n, uint64_t off) {
    if (n == 0) return 0;
    if (!dst) {
        errno = EINVAL;
        return -1;
    }
    uint8_t *p = (uint8_t *)dst;
    uint64_t got = 0;
    while (got < n) {
        size_t chunk = (n - got > PIDX_IO_CHUNK_MAX) ? PIDX_IO_CHUNK_MAX : (size_t)(n - got);
        ssize_t r = pread(fd, p + got, chunk, (off_t)(off + got));
        if (r < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (r == 0) {
            errno = EIO;
            return -1;
        }
        got += (uint64_t)r;
    }
    return 0;
}

static int pidx_pwrite_all_fd(int fd, const void *src, uint64_t n, uint64_t off) {
    if (n == 0) return 0;
    if (!src) {
        errno = EINVAL;
        return -1;
    }
    const uint8_t *p = (const uint8_t *)src;
    uint64_t sent = 0;
    while (sent < n) {
        size_t chunk = (n - sent > PIDX_IO_CHUNK_MAX) ? PIDX_IO_CHUNK_MAX : (size_t)(n - sent);
        ssize_t w = pwrite(fd, p + sent, chunk, (off_t)(off + sent));
        if (w < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (w == 0) {
            errno = EIO;
            return -1;
        }
        sent += (uint64_t)w;
    }
    return 0;
}

static int pidx_fsync_fd(int fd) {
    for (;;) {
        if (fsync(fd) == 0) return 0;
        if (errno == EINTR) continue;
        return -1;
    }
}

static int pidx_fsync_dir(const char *dir) {
    int dfd = open(dir, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (dfd < 0) return -1;
    int rc = pidx_fsync_fd(dfd);
    int saved = errno;
    (void)close(dfd);
    if (rc != 0 && (saved == EINVAL || saved == EROFS || saved == EBADF)) {
        return 0;
    }
    errno = saved;
    return rc;
}

static int pidx_flock_retry(int fd, int op) {
    for (;;) {
        if (flock(fd, op) == 0) return 0;
        if (errno == EINTR) continue;
        return -1;
    }
}

static int pidx_open_dir_lock(const TriPiPrefixIndex *idx, int flock_op) {
    int flags = O_CREAT | O_RDWR | O_CLOEXEC | O_NOFOLLOW;
    int fd = open(idx->lock_path, flags, 0600);
    if (fd < 0) return -1;
    if (pidx_flock_retry(fd, flock_op) != 0) {
        int saved = errno;
        (void)close(fd);
        errno = saved;
        return -1;
    }
    return fd;
}

static void pidx_close_dir_lock(int lock_fd) {
    if (lock_fd >= 0) {
        (void)close(lock_fd);
    }
}

static void pidx_read_lock_meta(int lock_fd, PrefixLockMeta *out) {
    memset(out, 0, sizeof(*out));
    uint8_t raw[PIDX_LOCK_META_BYTES];
    if (pidx_pread_all_fd(lock_fd, raw, sizeof(raw), 0u) != 0) {
        return;
    }
    if (memcmp(raw, PIDX_LOCK_MAGIC, 8u) != 0) {
        return;
    }
    uint64_t expected = fnv1a_64(raw, 24u);
    uint64_t got      = get_u64_le(raw + 24u);
    if (expected != got) {
        return;
    }
    out->dir_gen      = get_u64_le(raw + 8u);
    out->lru_clock_ns = get_u64_le(raw + 16u);
    out->valid        = (out->dir_gen > 0u);
}

static void pidx_write_lock_meta(int lock_fd, uint64_t dir_gen, uint64_t lru_clock_ns) {
    uint8_t raw[PIDX_LOCK_META_BYTES];
    memcpy(raw, PIDX_LOCK_MAGIC, 8u);
    put_u64_le(raw + 8u, dir_gen);
    put_u64_le(raw + 16u, lru_clock_ns);
    put_u64_le(raw + 24u, fnv1a_64(raw, 24u));
    (void)pidx_pwrite_all_fd(lock_fd, raw, sizeof(raw), 0u);
}

static void pidx_touch_fd_mtime(int fd, uint64_t ns) {
    struct timespec times[2];
    times[0] = ns_to_timespec(ns);
    times[1] = times[0];
    (void)futimens(fd, times);
}

static int pidx_format_ckpt_path(const TriPiPrefixIndex *idx, const char *prefix_key_hex,
                                 char out_path[TRIPI_PREFIX_INDEX_PATH_MAX]) {
    int n = snprintf(out_path, TRIPI_PREFIX_INDEX_PATH_MAX, "%s/%s%s",
                     idx->dir, prefix_key_hex, PIDX_EXT);
    if (n <= 0 || (size_t)n >= TRIPI_PREFIX_INDEX_PATH_MAX) {
        return TRIPI_PREFIX_INDEX_ERR_INVALID;
    }
    return 0;
}

/* ============================================================================
 * Sample Indices, Token Hashing & Header Serialization
 * ============================================================================ */

static void pidx_sample_indices(int32_t n_tokens,
                                int32_t out_idx[TRIPI_PREFIX_INDEX_SAMPLE_COUNT]) {
    int32_t last = (n_tokens > 0) ? (n_tokens - 1) : 0;
    int32_t raw[TRIPI_PREFIX_INDEX_SAMPLE_COUNT] = {
        0,
        (n_tokens > 1) ? 1 : 0,
        (n_tokens > 2) ? 2 : last,
        n_tokens / 4,
        n_tokens / 2,
        (int32_t)(((int64_t)n_tokens * 3) / 4),
        (n_tokens > 1) ? (n_tokens - 2) : 0,
        last
    };
    for (size_t i = 0; i < TRIPI_PREFIX_INDEX_SAMPLE_COUNT; i++) {
        if (raw[i] < 0) raw[i] = 0;
        if (raw[i] > last) raw[i] = last;
        out_idx[i] = raw[i];
    }
}

static void pidx_extract_samples(const int32_t *tokens, int32_t n_tokens,
                                 int32_t out_samples[TRIPI_PREFIX_INDEX_SAMPLE_COUNT]) {
    int32_t idxs[TRIPI_PREFIX_INDEX_SAMPLE_COUNT];
    pidx_sample_indices(n_tokens, idxs);
    for (size_t i = 0; i < TRIPI_PREFIX_INDEX_SAMPLE_COUNT; i++) {
        out_samples[i] = tokens[idxs[i]];
    }
}

static bool pidx_samples_match(const int32_t *query_tokens, int32_t cand_n_tokens,
                               const int32_t cand_samples[TRIPI_PREFIX_INDEX_SAMPLE_COUNT]) {
    int32_t idxs[TRIPI_PREFIX_INDEX_SAMPLE_COUNT];
    pidx_sample_indices(cand_n_tokens, idxs);
    for (size_t i = 0; i < TRIPI_PREFIX_INDEX_SAMPLE_COUNT; i++) {
        if (query_tokens[idxs[i]] != cand_samples[i]) return false;
    }
    return true;
}

static void pidx_hash_tokens_le(const int32_t *tokens, int32_t n_tokens,
                                uint8_t out_sha[TRIPI_SHA256_BYTES]) {
    TriPiSha256 h;
    tripi_sha256_init(&h);
    uint8_t buf[PIDX_TOKEN_CHUNK_COUNT * 4];
    int32_t done = 0;
    while (done < n_tokens) {
        int32_t take = n_tokens - done;
        if (take > PIDX_TOKEN_CHUNK_COUNT) take = PIDX_TOKEN_CHUNK_COUNT;
        for (int32_t i = 0; i < take; i++) {
            put_i32_le(buf + (size_t)i * 4u, tokens[done + i]);
        }
        tripi_sha256_update(&h, buf, (size_t)take * 4u);
        done += take;
    }
    tripi_sha256_final(&h, out_sha);
}

static bool pidx_compat_equal(const TriPiPrefixCompat *a, const TriPiPrefixCompat *b) {
    return a->family    == b->family &&
           a->nl        == b->nl &&
           a->H         == b->H &&
           a->NH        == b->NH &&
           a->NKV       == b->NKV &&
           a->HD        == b->HD &&
           a->kv_type   == b->kv_type &&
           a->kv_window == b->kv_window &&
           a->kv_sinks  == b->kv_sinks &&
           a->tmax      == b->tmax &&
           a->flags     == b->flags &&
           a->n_loras   == b->n_loras;
}

static void pidx_encode_header(const PrefixHeader *hdr, uint8_t raw[HDR_TOTAL_BYTES]) {
    memset(raw, 0, HDR_TOTAL_BYTES);
    memcpy(raw + HDR_OFF_MAGIC, PIDX_FILE_MAGIC, 8u);
    put_u32_le(raw + HDR_OFF_FMT_VER, hdr->format_version);
    put_u32_le(raw + HDR_OFF_KEY_VER, hdr->key_encoding_version);
    memcpy(raw + HDR_OFF_CTX_HEX, hdr->ctx_key_hex, 64u);
    memcpy(raw + HDR_OFF_PREFIX_HEX, hdr->prefix_key_hex, 64u);
    put_u32_le(raw + HDR_OFF_FAMILY, hdr->compat.family);
    put_u32_le(raw + HDR_OFF_NL, hdr->compat.nl);
    put_u32_le(raw + HDR_OFF_H, hdr->compat.H);
    put_u32_le(raw + HDR_OFF_NH, hdr->compat.NH);
    put_u32_le(raw + HDR_OFF_NKV, hdr->compat.NKV);
    put_u32_le(raw + HDR_OFF_HD, hdr->compat.HD);
    put_i32_le(raw + HDR_OFF_KV_TYPE, hdr->compat.kv_type);
    put_i32_le(raw + HDR_OFF_KV_WINDOW, hdr->compat.kv_window);
    put_i32_le(raw + HDR_OFF_KV_SINKS, hdr->compat.kv_sinks);
    put_i32_le(raw + HDR_OFF_TMAX, hdr->compat.tmax);
    put_u32_le(raw + HDR_OFF_FLAGS, hdr->compat.flags);
    put_u32_le(raw + HDR_OFF_N_LORAS, hdr->compat.n_loras);
    put_i32_le(raw + HDR_OFF_N_TOKENS, hdr->n_tokens);
    put_u32_le(raw + HDR_OFF_RESERVED0, 0u);
    put_u64_le(raw + HDR_OFF_PAYLOAD_BYTES, hdr->payload_bytes);
    put_u64_le(raw + HDR_OFF_CREATED_SEQ, hdr->created_seq);
    for (size_t i = 0; i < TRIPI_PREFIX_INDEX_SAMPLE_COUNT; i++) {
        put_i32_le(raw + HDR_OFF_SAMPLES + i * 4u, hdr->sample_tokens[i]);
    }
    memcpy(raw + HDR_OFF_TOKENS_SHA, hdr->tokens_sha256, TRIPI_SHA256_BYTES);
    memcpy(raw + HDR_OFF_PAYLOAD_SHA, hdr->payload_sha256, TRIPI_SHA256_BYTES);
    sha256_raw(raw, HDR_OFF_HEADER_SHA, raw + HDR_OFF_HEADER_SHA);
}

static bool pidx_decode_and_check_header(const uint8_t raw[HDR_TOTAL_BYTES],
                                         uint64_t actual_file_size,
                                         const char *expected_prefix_hex_opt,
                                         PrefixHeader *out) {
    memset(out, 0, sizeof(*out));
    if (memcmp(raw + HDR_OFF_MAGIC, PIDX_FILE_MAGIC, 8u) != 0) {
        return false;
    }
    uint8_t exp_hdr_sha[TRIPI_SHA256_BYTES];
    sha256_raw(raw, HDR_OFF_HEADER_SHA, exp_hdr_sha);
    if (memcmp(exp_hdr_sha, raw + HDR_OFF_HEADER_SHA, TRIPI_SHA256_BYTES) != 0) {
        return false;
    }

    uint32_t fmt_ver = get_u32_le(raw + HDR_OFF_FMT_VER);
    uint32_t key_ver = get_u32_le(raw + HDR_OFF_KEY_VER);
    if (fmt_ver != TRIPI_PREFIX_INDEX_FORMAT_VERSION ||
        key_ver != TRIPI_KEY_ENCODING_VERSION) {
        return false;
    }

    if (get_u32_le(raw + HDR_OFF_RESERVED0) != 0u) {
        return false;
    }
    for (size_t i = HDR_OFF_RESERVED1; i < HDR_OFF_HEADER_SHA; i++) {
        if (raw[i] != 0u) return false;
    }

    if (!is_lower_hex_n((const char *)(raw + HDR_OFF_CTX_HEX), 64u) ||
        !is_lower_hex_n((const char *)(raw + HDR_OFF_PREFIX_HEX), 64u)) {
        return false;
    }

    int32_t n_tokens = get_i32_le(raw + HDR_OFF_N_TOKENS);
    uint64_t payload_bytes = get_u64_le(raw + HDR_OFF_PAYLOAD_BYTES);
    if (n_tokens < 1 || (uint32_t)n_tokens > TRIPI_PREFIX_INDEX_MAX_TOKENS) {
        return false;
    }
    if (payload_bytes < 1ULL || payload_bytes > TRIPI_PREFIX_INDEX_MAX_PAYLOAD_BYTES) {
        return false;
    }

    uint64_t tokens_bytes = (uint64_t)(uint32_t)n_tokens * 4ULL;
    uint64_t expected_total = (uint64_t)HDR_TOTAL_BYTES + tokens_bytes + payload_bytes;
    if (actual_file_size != expected_total) {
        return false;
    }

    if (expected_prefix_hex_opt &&
        memcmp(raw + HDR_OFF_PREFIX_HEX, expected_prefix_hex_opt, 64u) != 0) {
        return false;
    }

    out->format_version       = fmt_ver;
    out->key_encoding_version = key_ver;
    memcpy(out->ctx_key_hex, raw + HDR_OFF_CTX_HEX, 64u);
    out->ctx_key_hex[64] = '\0';
    memcpy(out->prefix_key_hex, raw + HDR_OFF_PREFIX_HEX, 64u);
    out->prefix_key_hex[64] = '\0';

    out->compat.family    = get_u32_le(raw + HDR_OFF_FAMILY);
    out->compat.nl        = get_u32_le(raw + HDR_OFF_NL);
    out->compat.H         = get_u32_le(raw + HDR_OFF_H);
    out->compat.NH        = get_u32_le(raw + HDR_OFF_NH);
    out->compat.NKV       = get_u32_le(raw + HDR_OFF_NKV);
    out->compat.HD        = get_u32_le(raw + HDR_OFF_HD);
    out->compat.kv_type   = get_i32_le(raw + HDR_OFF_KV_TYPE);
    out->compat.kv_window = get_i32_le(raw + HDR_OFF_KV_WINDOW);
    out->compat.kv_sinks  = get_i32_le(raw + HDR_OFF_KV_SINKS);
    out->compat.tmax      = get_i32_le(raw + HDR_OFF_TMAX);
    out->compat.flags     = get_u32_le(raw + HDR_OFF_FLAGS);
    out->compat.n_loras   = get_u32_le(raw + HDR_OFF_N_LORAS);

    out->n_tokens      = n_tokens;
    out->payload_bytes = payload_bytes;
    out->created_seq   = get_u64_le(raw + HDR_OFF_CREATED_SEQ);
    for (size_t i = 0; i < TRIPI_PREFIX_INDEX_SAMPLE_COUNT; i++) {
        out->sample_tokens[i] = get_i32_le(raw + HDR_OFF_SAMPLES + i * 4u);
    }
    memcpy(out->tokens_sha256, raw + HDR_OFF_TOKENS_SHA, TRIPI_SHA256_BYTES);
    memcpy(out->payload_sha256, raw + HDR_OFF_PAYLOAD_SHA, TRIPI_SHA256_BYTES);
    return true;
}

static bool pidx_read_header_fd(int fd, uint64_t actual_file_size,
                                const char *expected_prefix_hex_opt,
                                PrefixHeader *out) {
    uint8_t raw[HDR_TOTAL_BYTES];
    if (actual_file_size < HDR_TOTAL_BYTES) return false;
    if (pidx_pread_all_fd(fd, raw, sizeof(raw), 0u) != 0) return false;
    return pidx_decode_and_check_header(raw, actual_file_size, expected_prefix_hex_opt, out);
}

/* ============================================================================
 * Directory Scan, Cache Sync & Orphan/Corrupt Sweeping
 * ============================================================================ */

static const PrefixCacheEntry *pidx_find_old_entry(const PrefixCacheEntry *arr, size_t n,
                                                   const char *prefix_key_hex) {
    for (size_t i = 0; i < n; i++) {
        if (memcmp(arr[i].prefix_key_hex, prefix_key_hex, 64u) == 0) {
            return &arr[i];
        }
    }
    return NULL;
}

/* Must hold idx->mu and lock_fd (LOCK_SH when !sweep_bad; LOCK_EX when sweep_bad). */
static int pidx_sync_cache_locked(TriPiPrefixIndex *idx,
                                  int lock_fd,
                                  bool force_scan,
                                  bool force_reverify,
                                  bool sweep_bad,
                                  uint32_t *out_orphans_swept,
                                  uint32_t *out_corrupt_swept,
                                  uint64_t *out_max_mtime_ns) {
    if (out_orphans_swept) *out_orphans_swept = 0;
    if (out_corrupt_swept) *out_corrupt_swept = 0;
    if (out_max_mtime_ns) *out_max_mtime_ns = 0;

    PrefixLockMeta meta;
    pidx_read_lock_meta(lock_fd, &meta);

    struct stat dir_st;
    if (stat(idx->dir, &dir_st) != 0 || !S_ISDIR(dir_st.st_mode)) {
        return TRIPI_PREFIX_INDEX_ERR_IO;
    }

    if (!force_scan && !sweep_bad && !force_reverify && idx->scanned && meta.valid &&
        meta.dir_gen == idx->cached_dir_gen &&
        timespec_eq(dir_st.st_mtim, idx->cached_dir_mtime) &&
        timespec_eq(dir_st.st_ctim, idx->cached_dir_ctime)) {
        if (out_max_mtime_ns) {
            uint64_t max_m = meta.lru_clock_ns;
            for (size_t i = 0; i < idx->n_entries; i++) {
                if (idx->entries[i].mtime_ns > max_m) max_m = idx->entries[i].mtime_ns;
            }
            *out_max_mtime_ns = max_m;
        }
        return TRIPI_PREFIX_INDEX_OK;
    }

    DIR *dp = opendir(idx->dir);
    if (!dp) {
        return TRIPI_PREFIX_INDEX_ERR_IO;
    }

    size_t new_cap = (idx->cap_entries > 32u) ? idx->cap_entries : 32u;
    PrefixCacheEntry *new_entries = (PrefixCacheEntry *)calloc(new_cap, sizeof(PrefixCacheEntry));
    if (!new_entries) {
        closedir(dp);
        return TRIPI_PREFIX_INDEX_ERR_OOM;
    }
    size_t new_n = 0;
    uint64_t new_total_bytes = 0;
    uint64_t max_mtime = meta.valid ? meta.lru_clock_ns : 0ULL;
    uint32_t orphans = 0;
    uint32_t corrupts = 0;

    struct dirent *de = NULL;
    char fpath[TRIPI_PREFIX_INDEX_PATH_MAX];
    while ((de = readdir(dp)) != NULL) {
        const char *name = de->d_name;
        if (strcmp(name, ".") == 0 || strcmp(name, "..") == 0 ||
            strcmp(name, PIDX_LOCK_FILENAME) == 0) {
            continue;
        }

        int plen = snprintf(fpath, sizeof(fpath), "%s/%s", idx->dir, name);
        if (plen <= 0 || (size_t)plen >= sizeof(fpath)) {
            continue;
        }

        /* Orphan temp files (.tmp.*) */
        if (strncmp(name, ".tmp.", 5u) == 0) {
            if (sweep_bad) {
                int tfd = open(fpath, O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
                if (tfd >= 0) {
                    if (pidx_flock_retry(tfd, LOCK_EX | LOCK_NB) == 0) {
                        if (unlink(fpath) == 0) {
                            orphans++;
                        }
                    }
                    (void)close(tfd);
                }
            }
            continue;
        }

        /* Malformed .tpx2 filenames (not exact <64-hex>.tpx2) */
        size_t nlen = strlen(name);
        if (!is_ckpt_filename(name)) {
            if (sweep_bad && nlen >= PIDX_EXT_LEN &&
                memcmp(name + nlen - PIDX_EXT_LEN, PIDX_EXT, PIDX_EXT_LEN) == 0) {
                int cfd = open(fpath, O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
                if (cfd >= 0) {
                    struct stat cst;
                    if (fstat(cfd, &cst) == 0 && S_ISREG(cst.st_mode) &&
                        pidx_flock_retry(cfd, LOCK_EX | LOCK_NB) == 0) {
                        if (unlink(fpath) == 0) {
                            corrupts++;
                        }
                    }
                    (void)close(cfd);
                }
            }
            continue;
        }

        struct stat st;
        if (lstat(fpath, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0) {
            continue;
        }

        uint64_t fsize = (uint64_t)st.st_size;
        uint64_t fmtime = timespec_to_ns(st.st_mtim);
        if (fmtime > max_mtime) max_mtime = fmtime;

        char key_hex[TRIPI_SHA256_HEX];
        memcpy(key_hex, name, 64u);
        key_hex[64] = '\0';

        PrefixCacheEntry entry;
        memset(&entry, 0, sizeof(entry));
        bool valid = false;

        const PrefixCacheEntry *old = (!force_reverify && idx->entries)
            ? pidx_find_old_entry(idx->entries, idx->n_entries, key_hex)
            : NULL;
        if (old && old->ino == st.st_ino && old->file_bytes == fsize) {
            entry = *old;
            entry.mtime_ns = fmtime;
            valid = true;
        } else {
            int fd = open(fpath, O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
            if (fd >= 0) {
                struct stat fst;
                PrefixHeader hdr;
                if (fstat(fd, &fst) == 0 && S_ISREG(fst.st_mode) && fst.st_size >= 0 &&
                    pidx_read_header_fd(fd, (uint64_t)fst.st_size, key_hex, &hdr)) {
                    memcpy(entry.ctx_key_hex, hdr.ctx_key_hex, TRIPI_SHA256_HEX);
                    memcpy(entry.prefix_key_hex, hdr.prefix_key_hex, TRIPI_SHA256_HEX);
                    entry.compat        = hdr.compat;
                    entry.n_tokens      = hdr.n_tokens;
                    memcpy(entry.sample_tokens, hdr.sample_tokens, sizeof(entry.sample_tokens));
                    memcpy(entry.tokens_sha256, hdr.tokens_sha256, TRIPI_SHA256_BYTES);
                    memcpy(entry.payload_sha256, hdr.payload_sha256, TRIPI_SHA256_BYTES);
                    entry.payload_bytes = hdr.payload_bytes;
                    entry.file_bytes    = (uint64_t)fst.st_size;
                    entry.created_seq   = hdr.created_seq;
                    entry.mtime_ns      = timespec_to_ns(fst.st_mtim);
                    entry.ino           = fst.st_ino;
                    if (entry.mtime_ns > max_mtime) max_mtime = entry.mtime_ns;
                    valid = true;
                } else if (sweep_bad) {
                    /* Sweep unleased corrupt/truncated checkpoint entry safely */
                    if (pidx_flock_retry(fd, LOCK_EX | LOCK_NB) == 0) {
                        if (unlink(fpath) == 0) {
                            corrupts++;
                        }
                    }
                }
                (void)close(fd);
            }
        }

        if (!valid) continue;

        if (new_n == new_cap) {
            size_t grow = new_cap * 2u;
            if (grow < new_cap) {
                free(new_entries);
                closedir(dp);
                return TRIPI_PREFIX_INDEX_ERR_OOM;
            }
            PrefixCacheEntry *grown = (PrefixCacheEntry *)realloc(
                new_entries, grow * sizeof(PrefixCacheEntry));
            if (!grown) {
                free(new_entries);
                closedir(dp);
                return TRIPI_PREFIX_INDEX_ERR_OOM;
            }
            new_entries = grown;
            new_cap = grow;
        }
        new_entries[new_n++] = entry;
        new_total_bytes += entry.file_bytes;
    }

    closedir(dp);

    free(idx->entries);
    idx->entries          = new_entries;
    idx->n_entries        = new_n;
    idx->cap_entries      = new_cap;
    idx->total_bytes      = new_total_bytes;
    idx->scanned          = true;
    idx->rescans++;
    idx->orphans_swept   += orphans;
    idx->corrupt_swept   += corrupts;

    if (stat(idx->dir, &dir_st) == 0) {
        idx->cached_dir_mtime = dir_st.st_mtim;
        idx->cached_dir_ctime = dir_st.st_ctim;
    }
    idx->cached_dir_gen = meta.valid ? meta.dir_gen : 0ULL;

    if (out_orphans_swept) *out_orphans_swept = orphans;
    if (out_corrupt_swept) *out_corrupt_swept = corrupts;
    if (out_max_mtime_ns) *out_max_mtime_ns = max_mtime;
    return TRIPI_PREFIX_INDEX_OK;
}

/* ============================================================================
 * Sorting Comparators
 * ============================================================================ */

static int cmp_quota_lru_asc(const void *pa, const void *pb) {
    const QuotaEntry *a = (const QuotaEntry *)pa;
    const QuotaEntry *b = (const QuotaEntry *)pb;
    if (a->mtime_ns < b->mtime_ns) return -1;
    if (a->mtime_ns > b->mtime_ns) return 1;
    if (a->created_seq < b->created_seq) return -1;
    if (a->created_seq > b->created_seq) return 1;
    return memcmp(a->prefix_key_hex, b->prefix_key_hex, 64u);
}

static int cmp_lookup_cand_desc(const void *pa, const void *pb) {
    const LookupCand *a = (const LookupCand *)pa;
    const LookupCand *b = (const LookupCand *)pb;
    if (a->n_tokens > b->n_tokens) return -1;
    if (a->n_tokens < b->n_tokens) return 1;
    if (a->mtime_ns > b->mtime_ns) return -1;
    if (a->mtime_ns < b->mtime_ns) return 1;
    if (a->created_seq > b->created_seq) return -1;
    if (a->created_seq < b->created_seq) return 1;
    return memcmp(a->prefix_key_hex, b->prefix_key_hex, 64u);
}

/* Probe whether a checkpoint file is actively leased by any thread/process.
 * Caller MUST hold LOCK_EX(.index.lock) so no new reader can acquire a lease
 * concurrently. Returns: 1 = leased, 0 = unleased, -1 = missing/error. */
static int pidx_probe_file_leased(const char *path) {
    int fd = open(path, O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
    if (fd < 0) return -1;
    int leased = 0;
    if (pidx_flock_retry(fd, LOCK_EX | LOCK_NB) != 0) {
        if (errno == EWOULDBLOCK || errno == EAGAIN) {
            leased = 1;
        } else {
            leased = 1; /* fail closed: never unlink on uncertain lock error */
        }
    }
    (void)close(fd);
    return leased;
}

/* ============================================================================
 * Public Lifecycle & Configuration Helpers
 * ============================================================================ */

void tripi_prefix_index_config_default(TriPiPrefixIndexConfig *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->max_entries                   = TRIPI_PREFIX_INDEX_DEFAULT_MAX_ENTRIES;
    cfg->max_bytes                     = TRIPI_PREFIX_INDEX_DEFAULT_MAX_BYTES;
    cfg->min_prefix_tokens             = 1;
    cfg->min_tail_tokens               = 0;
    cfg->disable_fsync                 = false;
    cfg->skip_payload_verify_on_lookup = false;
}

void tripi_prefix_compat_from_info(const TriPiEngineInfo *info, TriPiPrefixCompat *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!info) return;
    out->family    = (uint32_t)info->family;
    out->nl        = (uint32_t)info->nl;
    out->H         = (uint32_t)info->H;
    out->NH        = (uint32_t)info->NH;
    out->NKV       = (uint32_t)info->NKV;
    out->HD        = (uint32_t)info->HD;
    out->kv_type   = info->kv_type;
    out->kv_window = info->kv_window;
    out->kv_sinks  = info->kv_sinks;
    out->tmax      = info->tmax;
    uint32_t flags = 0u;
    if (info->has_recurrent) flags |= TRIPI_PREFIX_COMPAT_FLAG_RECURRENT;
    if (info->has_lora)      flags |= TRIPI_PREFIX_COMPAT_FLAG_LORA;
    if (info->has_mtp)       flags |= TRIPI_PREFIX_COMPAT_FLAG_MTP;
    if (info->has_drafter)   flags |= TRIPI_PREFIX_COMPAT_FLAG_DRAFTER;
    if (info->has_solospec)  flags |= TRIPI_PREFIX_COMPAT_FLAG_SOLOSPEC;
    out->flags   = flags;
    out->n_loras = (info->n_loras > 0) ? (uint32_t)info->n_loras : 0u;
}

TriPiPrefixIndex *tripi_prefix_index_open(const TriPiPrefixIndexConfig *cfg) {
    if (!cfg || !cfg->dir || !cfg->dir[0]) return NULL;

    size_t dlen = strlen(cfg->dir);
    /* Trim trailing slashes except root "/" */
    while (dlen > 1u && cfg->dir[dlen - 1u] == '/') dlen--;
    if (dlen + 128u >= TRIPI_PREFIX_INDEX_PATH_MAX) {
        return NULL;
    }

    TriPiPrefixIndex *idx = (TriPiPrefixIndex *)calloc(1u, sizeof(*idx));
    if (!idx) return NULL;

    memcpy(idx->dir, cfg->dir, dlen);
    idx->dir[dlen] = '\0';

    int ln = snprintf(idx->lock_path, sizeof(idx->lock_path), "%s/%s",
                      idx->dir, PIDX_LOCK_FILENAME);
    if (ln <= 0 || (size_t)ln >= sizeof(idx->lock_path)) {
        free(idx);
        return NULL;
    }

    idx->max_entries = (cfg->max_entries > 0u)
                     ? cfg->max_entries : TRIPI_PREFIX_INDEX_DEFAULT_MAX_ENTRIES;
    idx->max_bytes   = (cfg->max_bytes > 0ULL)
                     ? cfg->max_bytes : TRIPI_PREFIX_INDEX_DEFAULT_MAX_BYTES;
    idx->min_prefix_tokens = (cfg->min_prefix_tokens > 0) ? cfg->min_prefix_tokens : 1;
    idx->min_tail_tokens   = (cfg->min_tail_tokens > 0) ? cfg->min_tail_tokens : 0;
    idx->disable_fsync     = cfg->disable_fsync;
    idx->skip_payload_verify_on_lookup = cfg->skip_payload_verify_on_lookup;
    atomic_init(&idx->active_local_leases, 0ULL);

    if (mkdir(idx->dir, 0700) != 0 && errno != EEXIST) {
        free(idx);
        return NULL;
    }
    struct stat st;
    if (stat(idx->dir, &st) != 0 || !S_ISDIR(st.st_mode)) {
        free(idx);
        return NULL;
    }

    if (pthread_mutex_init(&idx->mu, NULL) != 0) {
        free(idx);
        return NULL;
    }
    idx->mu_init = true;

    /* Run initial recovery & state reconstruction under LOCK_EX */
    if (tripi_prefix_index_recover(idx, NULL, NULL) != TRIPI_PREFIX_INDEX_OK) {
        tripi_prefix_index_close(idx);
        return NULL;
    }

    return idx;
}

void tripi_prefix_index_close(TriPiPrefixIndex *idx) {
    if (!idx) return;
    if (idx->mu_init) {
        pthread_mutex_lock(&idx->mu);
        free(idx->entries);
        idx->entries     = NULL;
        idx->n_entries   = 0;
        idx->cap_entries = 0;
        pthread_mutex_unlock(&idx->mu);
        pthread_mutex_destroy(&idx->mu);
        idx->mu_init = false;
    } else {
        free(idx->entries);
    }
    free(idx);
}

int tripi_prefix_index_recover(TriPiPrefixIndex *idx,
                               uint32_t *out_orphans_swept,
                               uint32_t *out_corrupt_swept) {
    if (out_orphans_swept) *out_orphans_swept = 0;
    if (out_corrupt_swept) *out_corrupt_swept = 0;
    if (!idx) return TRIPI_PREFIX_INDEX_ERR_INVALID;

    pthread_mutex_lock(&idx->mu);
    int lock_fd = pidx_open_dir_lock(idx, LOCK_EX);
    if (lock_fd < 0) {
        pthread_mutex_unlock(&idx->mu);
        return TRIPI_PREFIX_INDEX_ERR_LOCK;
    }

    uint32_t orphans = 0, corrupts = 0;
    uint64_t max_mtime = 0;
    int rc = pidx_sync_cache_locked(idx, lock_fd, true, true, true,
                                    &orphans, &corrupts, &max_mtime);
    if (rc == TRIPI_PREFIX_INDEX_OK) {
        PrefixLockMeta meta;
        pidx_read_lock_meta(lock_fd, &meta);
        uint64_t now_ns = now_realtime_ns();
        uint64_t clock_ns = (now_ns > max_mtime) ? now_ns : max_mtime;
        if (!meta.valid || orphans > 0u || corrupts > 0u) {
            uint64_t next_gen = meta.valid ? (meta.dir_gen + 1ULL) : 1ULL;
            if (clock_ns <= meta.lru_clock_ns) clock_ns = meta.lru_clock_ns + 1000ULL;
            pidx_write_lock_meta(lock_fd, next_gen, clock_ns);
            if ((orphans > 0u || corrupts > 0u) && !idx->disable_fsync) {
                (void)pidx_fsync_dir(idx->dir);
            }
            struct stat dst;
            if (stat(idx->dir, &dst) == 0) {
                idx->cached_dir_mtime = dst.st_mtim;
                idx->cached_dir_ctime = dst.st_ctim;
            }
            idx->cached_dir_gen = next_gen;
        }
    }

    pidx_close_dir_lock(lock_fd);
    pthread_mutex_unlock(&idx->mu);

    if (out_orphans_swept) *out_orphans_swept = orphans;
    if (out_corrupt_swept) *out_corrupt_swept = corrupts;
    return rc;
}

int tripi_prefix_index_refresh(TriPiPrefixIndex *idx) {
    if (!idx) return TRIPI_PREFIX_INDEX_ERR_INVALID;

    pthread_mutex_lock(&idx->mu);
    int lock_fd = pidx_open_dir_lock(idx, LOCK_SH);
    if (lock_fd < 0) {
        pthread_mutex_unlock(&idx->mu);
        return TRIPI_PREFIX_INDEX_ERR_LOCK;
    }

    int rc = pidx_sync_cache_locked(idx, lock_fd, true, false, false, NULL, NULL, NULL);
    pidx_close_dir_lock(lock_fd);
    pthread_mutex_unlock(&idx->mu);
    return rc;
}

/* ============================================================================
 * Atomic Cross-Process Publication
 * ============================================================================ */

static int pidx_create_locked_tmp(const TriPiPrefixIndex *idx,
                                  char out_tmp_path[TRIPI_PREFIX_INDEX_PATH_MAX]) {
    int lock_fd = pidx_open_dir_lock(idx, LOCK_SH);
    if (lock_fd < 0) return -1;

    int tmp_fd = -1;
    for (int attempt = 0; attempt < 16; attempt++) {
        uint64_t seq = atomic_fetch_add_explicit(&g_tmp_seq, 1ULL, memory_order_relaxed);
        uint64_t mono = now_monotonic_ns();
        int n = snprintf(out_tmp_path, TRIPI_PREFIX_INDEX_PATH_MAX,
                         "%s/.tmp.%ld.%llu.%llu%s",
                         idx->dir, (long)getpid(),
                         (unsigned long long)seq, (unsigned long long)mono,
                         PIDX_EXT);
        if (n <= 0 || (size_t)n >= TRIPI_PREFIX_INDEX_PATH_MAX) {
            errno = ENAMETOOLONG;
            break;
        }
        tmp_fd = open(out_tmp_path, O_CREAT | O_EXCL | O_RDWR | O_CLOEXEC | O_NOFOLLOW, 0600);
        if (tmp_fd >= 0) {
            if (pidx_flock_retry(tmp_fd, LOCK_EX | LOCK_NB) != 0) {
                int saved = errno;
                (void)close(tmp_fd);
                (void)unlink(out_tmp_path);
                tmp_fd = -1;
                errno = saved;
            }
            break;
        }
        if (errno != EEXIST) break;
    }

    int saved = errno;
    pidx_close_dir_lock(lock_fd);
    errno = saved;
    return tmp_fd;
}

static int pidx_write_tokens_le_fd(int fd, const int32_t *tokens, int32_t n_tokens) {
    uint8_t buf[PIDX_TOKEN_CHUNK_COUNT * 4];
    int32_t done = 0;
    while (done < n_tokens) {
        int32_t take = n_tokens - done;
        if (take > PIDX_TOKEN_CHUNK_COUNT) take = PIDX_TOKEN_CHUNK_COUNT;
        for (int32_t i = 0; i < take; i++) {
            put_i32_le(buf + (size_t)i * 4u, tokens[done + i]);
        }
        if (pidx_write_all_fd(fd, buf, (size_t)take * 4u) != 0) {
            return -1;
        }
        done += take;
    }
    return 0;
}

int tripi_prefix_index_publish(TriPiPrefixIndex *idx,
                               const TriPiEngineInfo *info,
                               const TriPiKeyIdentity *id,
                               const TriPiReqOptions *opts,
                               const int32_t *tokens,
                               int32_t n_tokens,
                               const void *payload,
                               size_t payload_bytes,
                               TriPiPrefixPublishResult *out_res) {
    if (out_res) memset(out_res, 0, sizeof(*out_res));
    if (!idx || !info || !tokens || n_tokens < 1 ||
        (uint32_t)n_tokens > TRIPI_PREFIX_INDEX_MAX_TOKENS ||
        !payload || payload_bytes < 1u ||
        (uint64_t)payload_bytes > TRIPI_PREFIX_INDEX_MAX_PAYLOAD_BYTES) {
        return TRIPI_PREFIX_INDEX_ERR_INVALID;
    }
    if (opts && tripi_req_opts_validate(opts, 0, NULL, 0) != 0) {
        return TRIPI_PREFIX_INDEX_ERR_INVALID;
    }

    uint64_t tokens_bytes = (uint64_t)(uint32_t)n_tokens * 4ULL;
    uint64_t new_file_bytes = (uint64_t)HDR_TOTAL_BYTES + tokens_bytes + (uint64_t)payload_bytes;
    if (new_file_bytes > idx->max_bytes) {
        return TRIPI_PREFIX_INDEX_ERR_TOO_LARGE;
    }

    char ctx_hex[TRIPI_SHA256_HEX];
    char prefix_hex[TRIPI_SHA256_HEX];
    if (tripi_req_opts_hash_ctx_key_v2(info, id, opts, ctx_hex) != 0 ||
        tripi_req_opts_hash_prefix_key_v2(info, id, opts, tokens, n_tokens, prefix_hex) != 0) {
        return TRIPI_PREFIX_INDEX_ERR_INVALID;
    }

    char dst_path[TRIPI_PREFIX_INDEX_PATH_MAX];
    if (pidx_format_ckpt_path(idx, prefix_hex, dst_path) != 0) {
        return TRIPI_PREFIX_INDEX_ERR_INVALID;
    }

    /* Build header and compute cryptographic digests OUTSIDE all locks */
    PrefixHeader hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.format_version       = TRIPI_PREFIX_INDEX_FORMAT_VERSION;
    hdr.key_encoding_version = TRIPI_KEY_ENCODING_VERSION;
    memcpy(hdr.ctx_key_hex, ctx_hex, TRIPI_SHA256_HEX);
    memcpy(hdr.prefix_key_hex, prefix_hex, TRIPI_SHA256_HEX);
    tripi_prefix_compat_from_info(info, &hdr.compat);
    hdr.n_tokens      = n_tokens;
    hdr.payload_bytes = (uint64_t)payload_bytes;
    hdr.created_seq   = now_realtime_ns();
    pidx_extract_samples(tokens, n_tokens, hdr.sample_tokens);
    pidx_hash_tokens_le(tokens, n_tokens, hdr.tokens_sha256);
    sha256_raw(payload, payload_bytes, hdr.payload_sha256);

    uint8_t raw_hdr[HDR_TOTAL_BYTES];
    pidx_encode_header(&hdr, raw_hdr);

    /* Phase 1: create & lock unique temp file (brief LOCK_SH on .index.lock) */
    char tmp_path[TRIPI_PREFIX_INDEX_PATH_MAX];
    int tmp_fd = pidx_create_locked_tmp(idx, tmp_path);
    if (tmp_fd < 0) {
        return TRIPI_PREFIX_INDEX_ERR_IO;
    }

    /* Phase 2: write header + exact LE tokens + payload + fsync OUTSIDE index lock */
    if (pidx_write_all_fd(tmp_fd, raw_hdr, sizeof(raw_hdr)) != 0 ||
        pidx_write_tokens_le_fd(tmp_fd, tokens, n_tokens) != 0 ||
        pidx_write_all_fd(tmp_fd, payload, payload_bytes) != 0 ||
        (!idx->disable_fsync && pidx_fsync_fd(tmp_fd) != 0)) {
        (void)unlink(tmp_path);
        (void)close(tmp_fd);
        return TRIPI_PREFIX_INDEX_ERR_IO;
    }

    /* Phase 3: coordinate quota, lease protection & atomic rename under LOCK_EX */
    pthread_mutex_lock(&idx->mu);
    int lock_fd = pidx_open_dir_lock(idx, LOCK_EX);
    if (lock_fd < 0) {
        pthread_mutex_unlock(&idx->mu);
        (void)unlink(tmp_path);
        (void)close(tmp_fd);
        return TRIPI_PREFIX_INDEX_ERR_LOCK;
    }

    uint64_t max_mtime = 0;
    int rc = pidx_sync_cache_locked(idx, lock_fd, true, false, true, NULL, NULL, &max_mtime);
    if (rc != TRIPI_PREFIX_INDEX_OK) {
        pidx_close_dir_lock(lock_fd);
        pthread_mutex_unlock(&idx->mu);
        (void)unlink(tmp_path);
        (void)close(tmp_fd);
        return rc;
    }

    PrefixLockMeta meta;
    pidx_read_lock_meta(lock_fd, &meta);
    uint64_t base_ts = meta.valid ? meta.lru_clock_ns : 0ULL;
    if (max_mtime > base_ts) base_ts = max_mtime;
    uint64_t pub_ts = now_realtime_ns();
    if (pub_ts <= base_ts) pub_ts = base_ts + 1000ULL;

    /* Check whether identical prefix_key already exists on disk and is actively leased */
    int existing_fd = open(dst_path, O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
    if (existing_fd >= 0) {
        struct stat est;
        bool existing_leased = (pidx_flock_retry(existing_fd, LOCK_EX | LOCK_NB) != 0);
        if (existing_leased) {
            PrefixHeader ehdr;
            bool existing_valid = (fstat(existing_fd, &est) == 0 && S_ISREG(est.st_mode) &&
                                   est.st_size >= 0 &&
                                   pidx_read_header_fd(existing_fd, (uint64_t)est.st_size,
                                                       prefix_hex, &ehdr) &&
                                   memcmp(ehdr.ctx_key_hex, ctx_hex, 64u) == 0 &&
                                   ehdr.n_tokens == n_tokens &&
                                   pidx_compat_equal(&ehdr.compat, &hdr.compat) &&
                                   memcmp(ehdr.tokens_sha256, hdr.tokens_sha256,
                                          TRIPI_SHA256_BYTES) == 0);
            if (existing_valid) {
                /* Preserve active leased checkpoint so path-based readers stay protected */
                pidx_touch_fd_mtime(existing_fd, pub_ts);
                uint64_t existing_bytes = (uint64_t)est.st_size;
                (void)close(existing_fd);
                (void)unlink(tmp_path);
                (void)close(tmp_fd);

                uint64_t next_gen = meta.valid ? (meta.dir_gen + 1ULL) : 1ULL;
                pidx_write_lock_meta(lock_fd, next_gen, pub_ts);
                idx->publishes++;
                idx->dedup_publishes++;
                (void)pidx_sync_cache_locked(idx, lock_fd, true, false, false, NULL, NULL, NULL);
                pidx_close_dir_lock(lock_fd);
                pthread_mutex_unlock(&idx->mu);

                if (out_res) {
                    memcpy(out_res->prefix_key_hex, prefix_hex, TRIPI_SHA256_HEX);
                    memcpy(out_res->ctx_key_hex, ctx_hex, TRIPI_SHA256_HEX);
                    snprintf(out_res->ckpt_path, sizeof(out_res->ckpt_path), "%s", dst_path);
                    out_res->file_bytes   = existing_bytes;
                    out_res->deduplicated = true;
                }
                return TRIPI_PREFIX_INDEX_OK;
            }
        }
        (void)close(existing_fd);
    }

    /* Collect all OTHER live entries for quota feasibility & LRU eviction */
    size_t n_other = 0;
    QuotaEntry *others = NULL;
    if (idx->n_entries > 0u) {
        others = (QuotaEntry *)calloc(idx->n_entries, sizeof(QuotaEntry));
        if (!others) {
            pidx_close_dir_lock(lock_fd);
            pthread_mutex_unlock(&idx->mu);
            (void)unlink(tmp_path);
            (void)close(tmp_fd);
            return TRIPI_PREFIX_INDEX_ERR_OOM;
        }
    }

    uint32_t other_entries = 0;
    uint64_t other_bytes   = 0;
    uint32_t pinned_entries = 0;
    uint64_t pinned_bytes   = 0;

    char qpath[TRIPI_PREFIX_INDEX_PATH_MAX];
    for (size_t i = 0; i < idx->n_entries; i++) {
        const PrefixCacheEntry *e = &idx->entries[i];
        if (memcmp(e->prefix_key_hex, prefix_hex, 64u) == 0) {
            continue; /* replaced in place atomically by rename() */
        }
        if (pidx_format_ckpt_path(idx, e->prefix_key_hex, qpath) != 0) continue;
        int leased = pidx_probe_file_leased(qpath);
        if (leased < 0) continue; /* vanished */

        QuotaEntry *qe = &others[n_other++];
        memcpy(qe->prefix_key_hex, e->prefix_key_hex, TRIPI_SHA256_HEX);
        qe->n_tokens    = e->n_tokens;
        qe->mtime_ns    = e->mtime_ns;
        qe->created_seq = e->created_seq;
        qe->file_bytes  = e->file_bytes;
        qe->leased      = (leased > 0);

        other_entries++;
        other_bytes += e->file_bytes;
        if (qe->leased) {
            pinned_entries++;
            pinned_bytes += e->file_bytes;
        }
    }

    /* Feasibility check BEFORE unlinking anything: never evict if leased entries block fit */
    if ((pinned_entries + 1u > idx->max_entries) ||
        (pinned_bytes + new_file_bytes > idx->max_bytes)) {
        idx->quota_rejects++;
        if (pinned_entries > 0u) idx->evict_blocked++;
        free(others);
        pidx_close_dir_lock(lock_fd);
        pthread_mutex_unlock(&idx->mu);
        (void)unlink(tmp_path);
        (void)close(tmp_fd);
        return TRIPI_PREFIX_INDEX_ERR_QUOTA_FULL;
    }

    /* Evict oldest unleased entries in LRU order until new entry fits cleanly */
    uint32_t evicted_entries = 0;
    uint64_t evicted_bytes   = 0;
    if (n_other > 1u &&
        ((other_entries + 1u > idx->max_entries) || (other_bytes + new_file_bytes > idx->max_bytes))) {
        qsort(others, n_other, sizeof(QuotaEntry), cmp_quota_lru_asc);
    }

    for (size_t i = 0; i < n_other &&
         ((other_entries + 1u > idx->max_entries) || (other_bytes + new_file_bytes > idx->max_bytes));
         i++) {
        if (others[i].leased) {
            idx->evict_blocked++;
            continue;
        }
        if (pidx_format_ckpt_path(idx, others[i].prefix_key_hex, qpath) == 0) {
            if (unlink(qpath) == 0 || errno == ENOENT) {
                other_entries--;
                if (other_bytes >= others[i].file_bytes) {
                    other_bytes -= others[i].file_bytes;
                } else {
                    other_bytes = 0;
                }
                evicted_entries++;
                evicted_bytes += others[i].file_bytes;
            }
        }
    }
    free(others);

    /* Final safety check after eviction */
    if ((other_entries + 1u > idx->max_entries) || (other_bytes + new_file_bytes > idx->max_bytes)) {
        idx->quota_rejects++;
        pidx_close_dir_lock(lock_fd);
        pthread_mutex_unlock(&idx->mu);
        (void)unlink(tmp_path);
        (void)close(tmp_fd);
        return TRIPI_PREFIX_INDEX_ERR_QUOTA_FULL;
    }

    /* Set deterministic LRU timestamp and atomically rename into place */
    pidx_touch_fd_mtime(tmp_fd, pub_ts);
    if (rename(tmp_path, dst_path) != 0) {
        pidx_close_dir_lock(lock_fd);
        pthread_mutex_unlock(&idx->mu);
        (void)unlink(tmp_path);
        (void)close(tmp_fd);
        return TRIPI_PREFIX_INDEX_ERR_IO;
    }
    /* Close tmp_fd (releasing LOCK_EX on renamed inode) BEFORE releasing .index.lock */
    (void)close(tmp_fd);

    if (!idx->disable_fsync) {
        (void)pidx_fsync_dir(idx->dir);
    }

    uint64_t next_gen = meta.valid ? (meta.dir_gen + 1ULL) : 1ULL;
    pidx_write_lock_meta(lock_fd, next_gen, pub_ts);

    idx->publishes++;
    idx->evictions     += evicted_entries;
    idx->evicted_bytes += evicted_bytes;
    (void)pidx_sync_cache_locked(idx, lock_fd, true, false, false, NULL, NULL, NULL);

    pidx_close_dir_lock(lock_fd);
    pthread_mutex_unlock(&idx->mu);

    if (out_res) {
        memcpy(out_res->prefix_key_hex, prefix_hex, TRIPI_SHA256_HEX);
        memcpy(out_res->ctx_key_hex, ctx_hex, TRIPI_SHA256_HEX);
        snprintf(out_res->ckpt_path, sizeof(out_res->ckpt_path), "%s", dst_path);
        out_res->file_bytes      = new_file_bytes;
        out_res->evicted_entries = evicted_entries;
        out_res->evicted_bytes   = evicted_bytes;
        out_res->deduplicated    = false;
    }
    return TRIPI_PREFIX_INDEX_OK;
}

/* ============================================================================
 * Longest-Prefix Discovery, Reader Lease Acquisition & Full Verification
 * ============================================================================ */

enum {
    VERIFY_OK       = 0,
    VERIFY_CORRUPT  = 1,
    VERIFY_MISMATCH = 2,
};

/* Verify an opened, flock(LOCK_SH)-held checkpoint fd completely outside all index locks. */
static int pidx_verify_leased_fd(int fd,
                                 const char *expected_prefix_hex,
                                 const char *expected_ctx_hex,
                                 const TriPiPrefixCompat *expected_compat,
                                 const TriPiEngineInfo *info,
                                 const TriPiKeyIdentity *id,
                                 const TriPiReqOptions *opts,
                                 const int32_t *query_tokens,
                                 int32_t query_n_tokens,
                                 int32_t min_prefix_tokens,
                                 int32_t min_tail_tokens,
                                 bool verify_payload,
                                 PrefixHeader *out_hdr,
                                 uint64_t *out_file_bytes) {
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < (off_t)HDR_TOTAL_BYTES) {
        return VERIFY_CORRUPT;
    }
    uint64_t fsize = (uint64_t)st.st_size;

    PrefixHeader hdr;
    if (!pidx_read_header_fd(fd, fsize, expected_prefix_hex, &hdr)) {
        return VERIFY_CORRUPT;
    }

    /* Check full v2 context identity & geometry compatibility */
    if (memcmp(hdr.ctx_key_hex, expected_ctx_hex, 64u) != 0 ||
        !pidx_compat_equal(&hdr.compat, expected_compat)) {
        return VERIFY_MISMATCH;
    }

    /* Check causal prefix length bounds */
    if ((int64_t)hdr.n_tokens < (int64_t)min_prefix_tokens ||
        (int64_t)hdr.n_tokens > (int64_t)query_n_tokens - (int64_t)min_tail_tokens) {
        return VERIFY_MISMATCH;
    }

    /* Recompute authoritative v2 prefix_key for [0..hdr.n_tokens) and verify exact match */
    char recomputed_prefix_hex[TRIPI_SHA256_HEX];
    if (tripi_req_opts_hash_prefix_key_v2(info, id, opts, query_tokens, hdr.n_tokens,
                                          recomputed_prefix_hex) != 0) {
        return VERIFY_MISMATCH;
    }
    if (memcmp(recomputed_prefix_hex, hdr.prefix_key_hex, 64u) != 0 ||
        memcmp(recomputed_prefix_hex, expected_prefix_hex, 64u) != 0) {
        return VERIFY_MISMATCH;
    }

    /* Verify exact stored token sequence on disk (both SHA-256 AND element-by-element equality) */
    TriPiSha256 tok_h;
    tripi_sha256_init(&tok_h);
    uint8_t tok_buf[PIDX_TOKEN_CHUNK_COUNT * 4];
    int32_t done = 0;
    while (done < hdr.n_tokens) {
        int32_t take = hdr.n_tokens - done;
        if (take > PIDX_TOKEN_CHUNK_COUNT) take = PIDX_TOKEN_CHUNK_COUNT;
        size_t bytes = (size_t)take * 4u;
        uint64_t off = (uint64_t)HDR_TOTAL_BYTES + (uint64_t)(uint32_t)done * 4ULL;
        if (pidx_pread_all_fd(fd, tok_buf, (uint64_t)bytes, off) != 0) {
            return VERIFY_CORRUPT;
        }
        tripi_sha256_update(&tok_h, tok_buf, bytes);
        for (int32_t i = 0; i < take; i++) {
            int32_t disk_tok = get_i32_le(tok_buf + (size_t)i * 4u);
            if (disk_tok != query_tokens[done + i]) {
                return VERIFY_MISMATCH;
            }
        }
        done += take;
    }
    uint8_t got_tok_sha[TRIPI_SHA256_BYTES];
    tripi_sha256_final(&tok_h, got_tok_sha);
    if (memcmp(got_tok_sha, hdr.tokens_sha256, TRIPI_SHA256_BYTES) != 0) {
        return VERIFY_CORRUPT;
    }

    /* Verify sample_tokens in header are consistent with verified query tokens */
    if (!pidx_samples_match(query_tokens, hdr.n_tokens, hdr.sample_tokens)) {
        return VERIFY_CORRUPT;
    }

    /* Verify checkpoint payload SHA-256 via streaming read (zero large heap alloc) */
    if (verify_payload) {
        TriPiSha256 pay_h;
        tripi_sha256_init(&pay_h);
        uint8_t pay_buf[PIDX_VERIFY_BUF_BYTES];
        uint64_t pay_off = (uint64_t)HDR_TOTAL_BYTES + (uint64_t)(uint32_t)hdr.n_tokens * 4ULL;
        uint64_t rem = hdr.payload_bytes;
        uint64_t cur = 0;
        while (rem > 0ULL) {
            uint64_t take = (rem > sizeof(pay_buf)) ? sizeof(pay_buf) : rem;
            if (pidx_pread_all_fd(fd, pay_buf, take, pay_off + cur) != 0) {
                return VERIFY_CORRUPT;
            }
            tripi_sha256_update(&pay_h, pay_buf, (size_t)take);
            cur += take;
            rem -= take;
        }
        uint8_t got_pay_sha[TRIPI_SHA256_BYTES];
        tripi_sha256_final(&pay_h, got_pay_sha);
        if (memcmp(got_pay_sha, hdr.payload_sha256, TRIPI_SHA256_BYTES) != 0) {
            return VERIFY_CORRUPT;
        }
    }

    *out_hdr = hdr;
    *out_file_bytes = fsize;
    return VERIFY_OK;
}

static int pidx_open_and_lease_cand(const TriPiPrefixIndex *idx,
                                    int lock_fd_held,
                                    const char *prefix_key_hex,
                                    uint64_t cached_max_mtime,
                                    char out_path[TRIPI_PREFIX_INDEX_PATH_MAX],
                                    uint64_t *out_hit_ts) {
    if (out_hit_ts) *out_hit_ts = 0;
    if (pidx_format_ckpt_path(idx, prefix_key_hex, out_path) != 0) {
        return -1;
    }
    int fd = open(out_path, O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
    if (fd < 0) return -1;
    if (pidx_flock_retry(fd, LOCK_SH | LOCK_NB) != 0) {
        (void)close(fd);
        return -1;
    }

    PrefixLockMeta meta;
    pidx_read_lock_meta(lock_fd_held, &meta);
    struct stat st;
    uint64_t cur_m = (fstat(fd, &st) == 0) ? timespec_to_ns(st.st_mtim) : 0ULL;
    uint64_t base = cur_m;
    if (meta.valid && meta.lru_clock_ns > base) base = meta.lru_clock_ns;
    if (cached_max_mtime > base) base = cached_max_mtime;
    uint64_t hit_ts = now_realtime_ns();
    if (hit_ts <= base) hit_ts = base + 1000ULL;
    pidx_touch_fd_mtime(fd, hit_ts);
    if (out_hit_ts) *out_hit_ts = hit_ts;
    return fd;
}

int tripi_prefix_index_find_longest_ex(TriPiPrefixIndex *idx,
                                       const TriPiEngineInfo *info,
                                       const TriPiKeyIdentity *id,
                                       const TriPiReqOptions *opts,
                                       const int32_t *tokens,
                                       int32_t n_tokens,
                                       int32_t min_prefix_tokens,
                                       int32_t min_tail_tokens,
                                       TriPiPrefixLease *out_lease) {
    if (out_lease) {
        memset(out_lease, 0, sizeof(*out_lease));
        out_lease->fd = -1;
    }
    if (!idx || !info || !out_lease) {
        return TRIPI_PREFIX_INDEX_ERR_INVALID;
    }
    if (opts && tripi_req_opts_validate(opts, 0, NULL, 0) != 0) {
        return TRIPI_PREFIX_INDEX_ERR_INVALID;
    }

    int32_t eff_min_prefix = (min_prefix_tokens > 0) ? min_prefix_tokens : idx->min_prefix_tokens;
    int32_t eff_min_tail   = (min_tail_tokens >= 0) ? min_tail_tokens : idx->min_tail_tokens;

    if (!tokens || n_tokens <= 0 ||
        (int64_t)n_tokens < (int64_t)eff_min_prefix + (int64_t)eff_min_tail) {
        pthread_mutex_lock(&idx->mu);
        idx->lookups++;
        idx->misses++;
        pthread_mutex_unlock(&idx->mu);
        return TRIPI_PREFIX_INDEX_MISS;
    }

    char ctx_hex[TRIPI_SHA256_HEX];
    if (tripi_req_opts_hash_ctx_key_v2(info, id, opts, ctx_hex) != 0) {
        return TRIPI_PREFIX_INDEX_ERR_INVALID;
    }
    TriPiPrefixCompat compat;
    tripi_prefix_compat_from_info(info, &compat);

    int64_t max_allowed_i64 = (int64_t)n_tokens - (int64_t)eff_min_tail;
    if (max_allowed_i64 < (int64_t)eff_min_prefix) {
        pthread_mutex_lock(&idx->mu);
        idx->lookups++;
        idx->misses++;
        pthread_mutex_unlock(&idx->mu);
        return TRIPI_PREFIX_INDEX_MISS;
    }
    int32_t max_allowed_len = (max_allowed_i64 > (int64_t)INT32_MAX)
                            ? INT32_MAX : (int32_t)max_allowed_i64;

    /* Phase 1: sync cache & collect matching candidates under idx->mu + LOCK_SH(.index.lock) */
    LookupCand stack_cands[64];
    LookupCand *cands = stack_cands;
    size_t n_cands = 0;
    uint64_t cached_max_mtime = 0;

    int first_fd = -1;
    char first_path[TRIPI_PREFIX_INDEX_PATH_MAX];
    first_path[0] = '\0';

    pthread_mutex_lock(&idx->mu);
    idx->lookups++;

    int lock_fd = pidx_open_dir_lock(idx, LOCK_SH);
    if (lock_fd < 0) {
        idx->misses++;
        pthread_mutex_unlock(&idx->mu);
        return TRIPI_PREFIX_INDEX_MISS;
    }

    if (pidx_sync_cache_locked(idx, lock_fd, false, false, false,
                               NULL, NULL, &cached_max_mtime) != TRIPI_PREFIX_INDEX_OK) {
        pidx_close_dir_lock(lock_fd);
        idx->misses++;
        pthread_mutex_unlock(&idx->mu);
        return TRIPI_PREFIX_INDEX_MISS;
    }

    if (idx->n_entries > (sizeof(stack_cands) / sizeof(stack_cands[0]))) {
        cands = (LookupCand *)malloc(idx->n_entries * sizeof(LookupCand));
        if (!cands) {
            pidx_close_dir_lock(lock_fd);
            idx->misses++;
            pthread_mutex_unlock(&idx->mu);
            return TRIPI_PREFIX_INDEX_MISS;
        }
    }

    for (size_t i = 0; i < idx->n_entries; i++) {
        const PrefixCacheEntry *e = &idx->entries[i];
        if (e->n_tokens < eff_min_prefix || e->n_tokens > max_allowed_len) continue;
        if (memcmp(e->ctx_key_hex, ctx_hex, 64u) != 0) continue;
        if (!pidx_compat_equal(&e->compat, &compat)) continue;
        if (!pidx_samples_match(tokens, e->n_tokens, e->sample_tokens)) continue;

        uint8_t q_tok_sha[TRIPI_SHA256_BYTES];
        pidx_hash_tokens_le(tokens, e->n_tokens, q_tok_sha);
        if (memcmp(q_tok_sha, e->tokens_sha256, TRIPI_SHA256_BYTES) != 0) continue;

        LookupCand *c = &cands[n_cands++];
        memcpy(c->prefix_key_hex, e->prefix_key_hex, TRIPI_SHA256_HEX);
        c->n_tokens    = e->n_tokens;
        c->mtime_ns    = e->mtime_ns;
        c->created_seq = e->created_seq;
    }

    if (n_cands > 1u) {
        qsort(cands, n_cands, sizeof(LookupCand), cmp_lookup_cand_desc);
    }

    /* Fast path: acquire lease on top candidate while still holding LOCK_SH(.index.lock) */
    if (n_cands > 0u) {
        uint64_t hit_ts = 0;
        first_fd = pidx_open_and_lease_cand(idx, lock_fd, cands[0].prefix_key_hex,
                                            cached_max_mtime, first_path, &hit_ts);
        if (first_fd >= 0 && hit_ts > 0ULL) {
            for (size_t i = 0; i < idx->n_entries; i++) {
                if (memcmp(idx->entries[i].prefix_key_hex, cands[0].prefix_key_hex, 64u) == 0) {
                    idx->entries[i].mtime_ns = hit_ts;
                    break;
                }
            }
        }
    }

    pidx_close_dir_lock(lock_fd);
    pthread_mutex_unlock(&idx->mu);

    /* Phase 2: verify candidates in descending prefix-length order OUTSIDE index locks */
    uint64_t local_corrupt  = 0;
    uint64_t local_mismatch = 0;
    bool verify_payload = !idx->skip_payload_verify_on_lookup;

    for (size_t i = 0; i < n_cands; i++) {
        int cfd = -1;
        char cpath[TRIPI_PREFIX_INDEX_PATH_MAX];
        if (i == 0u) {
            cfd = first_fd;
            first_fd = -1;
            snprintf(cpath, sizeof(cpath), "%s", first_path);
        } else {
            int lfd = pidx_open_dir_lock(idx, LOCK_SH);
            if (lfd >= 0) {
                uint64_t hit_ts = 0;
                cfd = pidx_open_and_lease_cand(idx, lfd, cands[i].prefix_key_hex,
                                               cached_max_mtime, cpath, &hit_ts);
                pidx_close_dir_lock(lfd);
            }
        }

        if (cfd < 0) {
            continue;
        }

        PrefixHeader vhdr;
        uint64_t fbytes = 0;
        int vrc = pidx_verify_leased_fd(cfd, cands[i].prefix_key_hex, ctx_hex, &compat,
                                        info, id, opts, tokens, n_tokens,
                                        eff_min_prefix, eff_min_tail, verify_payload,
                                        &vhdr, &fbytes);
        if (vrc == VERIFY_OK) {
            out_lease->valid = true;
            out_lease->fd    = cfd;
            snprintf(out_lease->ckpt_path, sizeof(out_lease->ckpt_path), "%s", cpath);
            memcpy(out_lease->ctx_key_hex, vhdr.ctx_key_hex, TRIPI_SHA256_HEX);
            memcpy(out_lease->prefix_key_hex, vhdr.prefix_key_hex, TRIPI_SHA256_HEX);
            out_lease->n_tokens       = vhdr.n_tokens;
            out_lease->tokens_offset  = HDR_TOTAL_BYTES;
            out_lease->payload_offset = (uint64_t)HDR_TOTAL_BYTES +
                                        (uint64_t)(uint32_t)vhdr.n_tokens * 4ULL;
            out_lease->payload_bytes  = vhdr.payload_bytes;
            out_lease->file_bytes     = fbytes;
            memcpy(out_lease->tokens_sha256, vhdr.tokens_sha256, TRIPI_SHA256_BYTES);
            memcpy(out_lease->payload_sha256, vhdr.payload_sha256, TRIPI_SHA256_BYTES);

            atomic_fetch_add_explicit(&idx->active_local_leases, 1ULL, memory_order_relaxed);
            pthread_mutex_lock(&idx->mu);
            idx->hits++;
            idx->corrupt_rejects  += local_corrupt;
            idx->mismatch_rejects += local_mismatch;
            pthread_mutex_unlock(&idx->mu);

            if (cands != stack_cands) free(cands);
            return TRIPI_PREFIX_INDEX_HIT;
        }

        (void)close(cfd);
        if (vrc == VERIFY_CORRUPT) local_corrupt++;
        else local_mismatch++;
    }

    if (first_fd >= 0) (void)close(first_fd);
    if (cands != stack_cands) free(cands);

    pthread_mutex_lock(&idx->mu);
    idx->misses++;
    idx->corrupt_rejects  += local_corrupt;
    idx->mismatch_rejects += local_mismatch;
    pthread_mutex_unlock(&idx->mu);
    return TRIPI_PREFIX_INDEX_MISS;
}

int tripi_prefix_index_find_longest(TriPiPrefixIndex *idx,
                                    const TriPiEngineInfo *info,
                                    const TriPiKeyIdentity *id,
                                    const TriPiReqOptions *opts,
                                    const int32_t *tokens,
                                    int32_t n_tokens,
                                    TriPiPrefixLease *out_lease) {
    return tripi_prefix_index_find_longest_ex(idx, info, id, opts, tokens, n_tokens,
                                              -1, -1, out_lease);
}

/* ============================================================================
 * Lease Read & Release Helpers
 * ============================================================================ */

int tripi_prefix_index_lease_read_payload(const TriPiPrefixLease *lease,
                                          void *dst,
                                          size_t dst_cap,
                                          size_t *out_len) {
    if (out_len) *out_len = 0;
    if (!lease || !lease->valid || lease->fd < 0 || lease->payload_bytes == 0ULL) {
        return TRIPI_PREFIX_INDEX_ERR_INVALID;
    }
    if (lease->payload_bytes > (uint64_t)SIZE_MAX) {
        return TRIPI_PREFIX_INDEX_ERR_TOO_LARGE;
    }
    size_t need = (size_t)lease->payload_bytes;
    if (out_len) *out_len = need;
    if (!dst) {
        return TRIPI_PREFIX_INDEX_OK;
    }
    if (dst_cap < need) {
        return TRIPI_PREFIX_INDEX_ERR_TOO_LARGE;
    }
    if (pidx_pread_all_fd(lease->fd, dst, lease->payload_bytes, lease->payload_offset) != 0) {
        return TRIPI_PREFIX_INDEX_ERR_IO;
    }
    uint8_t got_sha[TRIPI_SHA256_BYTES];
    sha256_raw(dst, need, got_sha);
    if (memcmp(got_sha, lease->payload_sha256, TRIPI_SHA256_BYTES) != 0) {
        return TRIPI_PREFIX_INDEX_ERR_CORRUPT;
    }
    return TRIPI_PREFIX_INDEX_OK;
}

int tripi_prefix_index_lease_read_tokens(const TriPiPrefixLease *lease,
                                         int32_t *dst,
                                         int32_t dst_cap,
                                         int32_t *out_n_tokens) {
    if (out_n_tokens) *out_n_tokens = 0;
    if (!lease || !lease->valid || lease->fd < 0 || lease->n_tokens < 1) {
        return TRIPI_PREFIX_INDEX_ERR_INVALID;
    }
    if (out_n_tokens) *out_n_tokens = lease->n_tokens;
    if (!dst) {
        return TRIPI_PREFIX_INDEX_OK;
    }
    if (dst_cap < lease->n_tokens) {
        return TRIPI_PREFIX_INDEX_ERR_TOO_LARGE;
    }

    TriPiSha256 h;
    tripi_sha256_init(&h);
    uint8_t buf[PIDX_TOKEN_CHUNK_COUNT * 4];
    int32_t done = 0;
    while (done < lease->n_tokens) {
        int32_t take = lease->n_tokens - done;
        if (take > PIDX_TOKEN_CHUNK_COUNT) take = PIDX_TOKEN_CHUNK_COUNT;
        size_t bytes = (size_t)take * 4u;
        uint64_t off = lease->tokens_offset + (uint64_t)(uint32_t)done * 4ULL;
        if (pidx_pread_all_fd(lease->fd, buf, (uint64_t)bytes, off) != 0) {
            return TRIPI_PREFIX_INDEX_ERR_IO;
        }
        tripi_sha256_update(&h, buf, bytes);
        for (int32_t i = 0; i < take; i++) {
            dst[done + i] = get_i32_le(buf + (size_t)i * 4u);
        }
        done += take;
    }
    uint8_t got_sha[TRIPI_SHA256_BYTES];
    tripi_sha256_final(&h, got_sha);
    if (memcmp(got_sha, lease->tokens_sha256, TRIPI_SHA256_BYTES) != 0) {
        return TRIPI_PREFIX_INDEX_ERR_CORRUPT;
    }
    return TRIPI_PREFIX_INDEX_OK;
}

void tripi_prefix_index_lease_release(TriPiPrefixIndex *idx, TriPiPrefixLease *lease) {
    if (!lease) return;
    bool was_valid = lease->valid;
    if (lease->fd >= 0) {
        (void)close(lease->fd);
    }
    memset(lease, 0, sizeof(*lease));
    lease->fd = -1;
    if (was_valid && idx) {
        uint64_t cur = atomic_load_explicit(&idx->active_local_leases, memory_order_relaxed);
        while (cur > 0ULL &&
               !atomic_compare_exchange_weak_explicit(&idx->active_local_leases, &cur, cur - 1ULL,
                                                      memory_order_relaxed, memory_order_relaxed)) {
        }
    }
}

/* ============================================================================
 * Cross-Process Quota / LRU Eviction & Stats
 * ============================================================================ */

int tripi_prefix_index_enforce_quota(TriPiPrefixIndex *idx,
                                     uint32_t *out_evicted_entries,
                                     uint64_t *out_evicted_bytes) {
    if (out_evicted_entries) *out_evicted_entries = 0;
    if (out_evicted_bytes) *out_evicted_bytes = 0;
    if (!idx) return TRIPI_PREFIX_INDEX_ERR_INVALID;

    pthread_mutex_lock(&idx->mu);
    int lock_fd = pidx_open_dir_lock(idx, LOCK_EX);
    if (lock_fd < 0) {
        pthread_mutex_unlock(&idx->mu);
        return TRIPI_PREFIX_INDEX_ERR_LOCK;
    }

    uint32_t orphans = 0, corrupts = 0;
    uint64_t max_mtime = 0;
    int rc = pidx_sync_cache_locked(idx, lock_fd, true, false, true,
                                    &orphans, &corrupts, &max_mtime);
    if (rc != TRIPI_PREFIX_INDEX_OK) {
        pidx_close_dir_lock(lock_fd);
        pthread_mutex_unlock(&idx->mu);
        return rc;
    }

    uint32_t evicted_entries = 0;
    uint64_t evicted_bytes   = 0;

    if (idx->n_entries > idx->max_entries || idx->total_bytes > idx->max_bytes) {
        QuotaEntry *items = (QuotaEntry *)calloc(idx->n_entries, sizeof(QuotaEntry));
        if (!items) {
            pidx_close_dir_lock(lock_fd);
            pthread_mutex_unlock(&idx->mu);
            return TRIPI_PREFIX_INDEX_ERR_OOM;
        }

        size_t n_items = 0;
        uint32_t cur_entries = 0;
        uint64_t cur_bytes   = 0;
        char qpath[TRIPI_PREFIX_INDEX_PATH_MAX];

        for (size_t i = 0; i < idx->n_entries; i++) {
            const PrefixCacheEntry *e = &idx->entries[i];
            if (pidx_format_ckpt_path(idx, e->prefix_key_hex, qpath) != 0) continue;
            int leased = pidx_probe_file_leased(qpath);
            if (leased < 0) continue;
            QuotaEntry *qe = &items[n_items++];
            memcpy(qe->prefix_key_hex, e->prefix_key_hex, TRIPI_SHA256_HEX);
            qe->n_tokens    = e->n_tokens;
            qe->mtime_ns    = e->mtime_ns;
            qe->created_seq = e->created_seq;
            qe->file_bytes  = e->file_bytes;
            qe->leased      = (leased > 0);
            cur_entries++;
            cur_bytes += e->file_bytes;
        }

        if (n_items > 1u) {
            qsort(items, n_items, sizeof(QuotaEntry), cmp_quota_lru_asc);
        }

        for (size_t i = 0; i < n_items &&
             (cur_entries > idx->max_entries || cur_bytes > idx->max_bytes);
             i++) {
            if (items[i].leased) {
                idx->evict_blocked++;
                continue;
            }
            if (pidx_format_ckpt_path(idx, items[i].prefix_key_hex, qpath) == 0) {
                if (unlink(qpath) == 0 || errno == ENOENT) {
                    cur_entries--;
                    if (cur_bytes >= items[i].file_bytes) cur_bytes -= items[i].file_bytes;
                    else cur_bytes = 0;
                    evicted_entries++;
                    evicted_bytes += items[i].file_bytes;
                }
            }
        }
        free(items);
    }

    if (evicted_entries > 0u || orphans > 0u || corrupts > 0u) {
        if (!idx->disable_fsync) {
            (void)pidx_fsync_dir(idx->dir);
        }
        PrefixLockMeta meta;
        pidx_read_lock_meta(lock_fd, &meta);
        uint64_t next_gen = meta.valid ? (meta.dir_gen + 1ULL) : 1ULL;
        uint64_t clock_ns = now_realtime_ns();
        if (max_mtime > clock_ns) clock_ns = max_mtime;
        if (meta.valid && clock_ns <= meta.lru_clock_ns) clock_ns = meta.lru_clock_ns + 1000ULL;
        pidx_write_lock_meta(lock_fd, next_gen, clock_ns);

        idx->evictions     += evicted_entries;
        idx->evicted_bytes += evicted_bytes;
        (void)pidx_sync_cache_locked(idx, lock_fd, true, false, false, NULL, NULL, NULL);
    }

    pidx_close_dir_lock(lock_fd);
    pthread_mutex_unlock(&idx->mu);

    if (out_evicted_entries) *out_evicted_entries = evicted_entries;
    if (out_evicted_bytes) *out_evicted_bytes = evicted_bytes;
    return TRIPI_PREFIX_INDEX_OK;
}

int tripi_prefix_index_stats(TriPiPrefixIndex *idx, TriPiPrefixIndexStats *out_stats) {
    if (out_stats) memset(out_stats, 0, sizeof(*out_stats));
    if (!idx || !out_stats) return TRIPI_PREFIX_INDEX_ERR_INVALID;

    pthread_mutex_lock(&idx->mu);
    int lock_fd = pidx_open_dir_lock(idx, LOCK_SH);
    if (lock_fd >= 0) {
        (void)pidx_sync_cache_locked(idx, lock_fd, false, false, false, NULL, NULL, NULL);
        pidx_close_dir_lock(lock_fd);
    }

    out_stats->entries             = (uint32_t)idx->n_entries;
    out_stats->total_bytes         = idx->total_bytes;
    out_stats->max_entries         = idx->max_entries;
    out_stats->max_bytes           = idx->max_bytes;
    out_stats->active_local_leases = atomic_load_explicit(&idx->active_local_leases,
                                                          memory_order_relaxed);
    out_stats->lookups             = idx->lookups;
    out_stats->hits                = idx->hits;
    out_stats->misses              = idx->misses;
    out_stats->corrupt_rejects     = idx->corrupt_rejects;
    out_stats->mismatch_rejects    = idx->mismatch_rejects;
    out_stats->publishes           = idx->publishes;
    out_stats->dedup_publishes     = idx->dedup_publishes;
    out_stats->quota_rejects       = idx->quota_rejects;
    out_stats->evictions           = idx->evictions;
    out_stats->evicted_bytes       = idx->evicted_bytes;
    out_stats->evict_blocked       = idx->evict_blocked;
    out_stats->orphans_swept       = idx->orphans_swept;
    out_stats->corrupt_swept       = idx->corrupt_swept;
    out_stats->rescans             = idx->rescans;
    pthread_mutex_unlock(&idx->mu);
    return TRIPI_PREFIX_INDEX_OK;
}
