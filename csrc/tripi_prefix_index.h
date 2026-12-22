/*
 * tripi_prefix_index.h - Bounded, restartable cross-process longest-prefix disk
 *                        checkpoint index over full v2 context identity (R7).
 *
 * Design invariants:
 *   - Full v2 context identity via tripi_req_opts_hash_ctx_key_v2 /
 *     tripi_req_opts_hash_prefix_key_v2 (model, tokenizer, adapter digests/scales,
 *     template/renderer digest, KV layout/precision/window/sinks, tmax, model
 *     namespace, tenant, conversation, recall digest, and state-changing options)
 *     plus explicit checkpoint geometry/format compatibility validation.
 *   - Self-contained immutable on-disk checkpoint files (<prefix_key>.tpx2) storing
 *     a checksummed 384-byte little-endian header, exact LE token sequence, and
 *     checksummed checkpoint payload blob.
 *   - Atomic cross-process publication: unique temp file with exclusive flock ->
 *     checked write + fsync outside index lock -> flock(.index.lock) -> quota
 *     enforcement respecting active reader leases -> atomic rename() + dir fsync.
 *   - Cross-process reader leases: lookup acquires flock(LOCK_SH) on the checkpoint
 *     file under shared .index.lock coordination BEFORE returning a lease, then
 *     verifies header checksum, format/geometry compatibility, v2 keys, exact
 *     stored token array equality (not hash alone), and payload SHA-256. Any
 *     mismatch, corruption, truncation, or missing file falls back cleanly to the
 *     next-longest valid prefix or miss (ordinary recompute).
 *   - Restart persistence & crash recovery: reconstructs full state from on-disk
 *     directory and sweeps dead orphan .tmp.* files (respecting live writers) and
 *     unleased corrupt/partial entries safely.
 */
#ifndef TRIPI_PREFIX_INDEX_H
#define TRIPI_PREFIX_INDEX_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "tripi_engine_c.h"
#include "tripi_hash.h"
#include "tripi_req_opts.h"

#ifdef __cplusplus
extern "C" {
#endif

#define TRIPI_PREFIX_INDEX_FORMAT_VERSION       2u
#define TRIPI_PREFIX_INDEX_HEADER_BYTES         384u
#define TRIPI_PREFIX_INDEX_PATH_MAX             4096u
#define TRIPI_PREFIX_INDEX_DEFAULT_MAX_ENTRIES  256u
#define TRIPI_PREFIX_INDEX_DEFAULT_MAX_BYTES    (2ULL << 30) /* 2 GiB */
#define TRIPI_PREFIX_INDEX_MAX_TOKENS           (1u << 20)   /* 1,048,576 tokens */
#define TRIPI_PREFIX_INDEX_MAX_PAYLOAD_BYTES    (2ULL << 30) /* 2 GiB */
#define TRIPI_PREFIX_INDEX_SAMPLE_COUNT         8u

/* Return codes */
#define TRIPI_PREFIX_INDEX_HIT                  1
#define TRIPI_PREFIX_INDEX_MISS                 0
#define TRIPI_PREFIX_INDEX_OK                   0
#define TRIPI_PREFIX_INDEX_ERR_INVALID         (-1)
#define TRIPI_PREFIX_INDEX_ERR_IO              (-2)
#define TRIPI_PREFIX_INDEX_ERR_OOM             (-3)
#define TRIPI_PREFIX_INDEX_ERR_TOO_LARGE       (-4)
#define TRIPI_PREFIX_INDEX_ERR_QUOTA_FULL      (-5)
#define TRIPI_PREFIX_INDEX_ERR_CORRUPT         (-6)
#define TRIPI_PREFIX_INDEX_ERR_LOCK            (-7)

/* Compatibility capability bitmask recorded in checkpoint header */
enum {
    TRIPI_PREFIX_COMPAT_FLAG_RECURRENT = (1u << 0),
    TRIPI_PREFIX_COMPAT_FLAG_LORA      = (1u << 1),
    TRIPI_PREFIX_COMPAT_FLAG_MTP       = (1u << 2),
    TRIPI_PREFIX_COMPAT_FLAG_DRAFTER   = (1u << 3),
    TRIPI_PREFIX_COMPAT_FLAG_SOLOSPEC  = (1u << 4),
};

typedef struct TriPiPrefixIndex TriPiPrefixIndex;

/*
 * Index configuration (zero-init safe once `dir` is set: fsync and full payload
 * verification on lookup are enabled by default).
 */
typedef struct {
    const char *dir;                           /* checkpoint directory (required) */
    uint32_t    max_entries;                   /* 0 = default (256) */
    uint64_t    max_bytes;                     /* 0 = default (2 GiB) */
    int32_t     min_prefix_tokens;             /* <= 0 = default (1); e.g. 16 for scheduler */
    int32_t     min_tail_tokens;               /* 0 = allow exact match; 1 = require >= 1 tail token */
    bool        disable_fsync;                 /* false (default) = fsync file + dir on publish */
    bool        skip_payload_verify_on_lookup; /* false (default) = verify payload SHA-256 on lookup */
} TriPiPrefixIndexConfig;

/* Checkpoint backend/KV geometry compatibility tuple extracted from TriPiEngineInfo. */
typedef struct {
    uint32_t family;
    uint32_t nl;
    uint32_t H;
    uint32_t NH;
    uint32_t NKV;
    uint32_t HD;
    int32_t  kv_type;
    int32_t  kv_window;
    int32_t  kv_sinks;
    int32_t  tmax;
    uint32_t flags;
    uint32_t n_loras;
} TriPiPrefixCompat;

/*
 * Cross-process reader lease acquired by tripi_prefix_index_find_longest().
 *
 * Holds an open O_RDONLY file descriptor with flock(LOCK_SH) on the verified
 * immutable checkpoint file, protecting it from eviction or conflicting removal
 * across all processes and threads until tripi_prefix_index_lease_release().
 */
typedef struct {
    bool     valid;
    int      fd;
    char     ckpt_path[TRIPI_PREFIX_INDEX_PATH_MAX];
    char     ctx_key_hex[TRIPI_SHA256_HEX];
    char     prefix_key_hex[TRIPI_SHA256_HEX];
    int32_t  n_tokens;
    uint64_t tokens_offset;
    uint64_t payload_offset;
    uint64_t payload_bytes;
    uint64_t file_bytes;
    uint8_t  tokens_sha256[TRIPI_SHA256_BYTES];
    uint8_t  payload_sha256[TRIPI_SHA256_BYTES];
} TriPiPrefixLease;

typedef struct {
    char     prefix_key_hex[TRIPI_SHA256_HEX];
    char     ctx_key_hex[TRIPI_SHA256_HEX];
    char     ckpt_path[TRIPI_PREFIX_INDEX_PATH_MAX];
    uint64_t file_bytes;
    uint32_t evicted_entries;
    uint64_t evicted_bytes;
    bool     deduplicated; /* true when an active leased identical checkpoint was preserved */
} TriPiPrefixPublishResult;

typedef struct {
    uint32_t entries;             /* current valid entries observed on disk */
    uint64_t total_bytes;         /* current total bytes of valid entries on disk */
    uint32_t max_entries;
    uint64_t max_bytes;
    uint64_t active_local_leases; /* active leases acquired via this handle */
    uint64_t lookups;
    uint64_t hits;
    uint64_t misses;
    uint64_t corrupt_rejects;     /* corrupt/truncated/checksum failures rejected on lookup */
    uint64_t mismatch_rejects;    /* token/compat/key mismatches rejected on lookup */
    uint64_t publishes;
    uint64_t dedup_publishes;
    uint64_t quota_rejects;       /* publishes rejected because active leases filled quota */
    uint64_t evictions;
    uint64_t evicted_bytes;
    uint64_t evict_blocked;       /* eviction candidates skipped due to active lease */
    uint64_t orphans_swept;       /* dead orphan .tmp.* files removed during recovery/quota */
    uint64_t corrupt_swept;       /* unleased corrupt .tpx2 files removed during recovery/quota */
    uint64_t rescans;             /* directory rescans executed */
} TriPiPrefixIndexStats;

/* Populate default configuration values (caller still sets cfg->dir). */
void tripi_prefix_index_config_default(TriPiPrefixIndexConfig *cfg);

/* Extract checkpoint compatibility tuple from TriPiEngineInfo. */
void tripi_prefix_compat_from_info(const TriPiEngineInfo *info, TriPiPrefixCompat *out);

/* Open (or create with mode 0700) a cross-process prefix checkpoint index at cfg->dir.
 * Reconstructs on-disk index state and safely sweeps dead orphan temp files and
 * unleased corrupt/truncated entries. Returns NULL on error. */
TriPiPrefixIndex *tripi_prefix_index_open(const TriPiPrefixIndexConfig *cfg);

/* Destroy an index handle and free all memory (NULL-safe).
 * Outstanding TriPiPrefixLease objects remain valid until explicitly released. */
void tripi_prefix_index_close(TriPiPrefixIndex *idx);

/* Run crash/restart recovery under exclusive cross-process index lock: sweeps dead
 * orphan .tmp.* files (skipping live writers) and unleased corrupt/truncated .tpx2
 * entries, and rebuilds the in-memory index view from disk. Returns 0 or < 0. */
int tripi_prefix_index_recover(TriPiPrefixIndex *idx,
                               uint32_t *out_orphans_swept,
                               uint32_t *out_corrupt_swept);

/* Synchronize in-memory index cache with the on-disk directory. Returns 0 or < 0. */
int tripi_prefix_index_refresh(TriPiPrefixIndex *idx);

/* Atomically publish a checkpoint blob + metadata + exact token sequence [0..n_tokens)
 * bound to full v2 context identity (info, id, opts).
 * Writes and fsyncs a unique temp file outside the index lock, then acquires the
 * cross-process coordination lock, enforces entry/byte quotas (never evicting active
 * leased entries), and atomically renames into place.
 * Returns TRIPI_PREFIX_INDEX_OK (0) or negative TRIPI_PREFIX_INDEX_ERR_*. */
int tripi_prefix_index_publish(TriPiPrefixIndex *idx,
                               const TriPiEngineInfo *info,
                               const TriPiKeyIdentity *id,
                               const TriPiReqOptions *opts,
                               const int32_t *tokens,
                               int32_t n_tokens,
                               const void *payload,
                               size_t payload_bytes,
                               TriPiPrefixPublishResult *out_res);

/* Discover the LONGEST compatible checkpoint prefix on disk for (info, id, opts)
 * and prompt tokens[0..n_tokens), acquiring a cross-process reader lease (flock
 * LOCK_SH) BEFORE returning and verifying header checksum, format/geometry compat,
 * v2 keys, exact stored token equality (hash + stored token array check), and
 * payload integrity.
 * Returns:
 *   TRIPI_PREFIX_INDEX_HIT  (1): verified lease returned in *out_lease (caller MUST release)
 *   TRIPI_PREFIX_INDEX_MISS (0): no valid compatible prefix (clean fallback to recompute)
 *   < 0                        : invalid API arguments */
int tripi_prefix_index_find_longest(TriPiPrefixIndex *idx,
                                    const TriPiEngineInfo *info,
                                    const TriPiKeyIdentity *id,
                                    const TriPiReqOptions *opts,
                                    const int32_t *tokens,
                                    int32_t n_tokens,
                                    TriPiPrefixLease *out_lease);

/* Extended lookup with per-call min_prefix_tokens / min_tail_tokens overrides
 * (pass < 0 to inherit index config default). */
int tripi_prefix_index_find_longest_ex(TriPiPrefixIndex *idx,
                                       const TriPiEngineInfo *info,
                                       const TriPiKeyIdentity *id,
                                       const TriPiReqOptions *opts,
                                       const int32_t *tokens,
                                       int32_t n_tokens,
                                       int32_t min_prefix_tokens,
                                       int32_t min_tail_tokens,
                                       TriPiPrefixLease *out_lease);

/* Read and verify the checkpoint payload from an active lease into dst[0..dst_cap).
 * If dst == NULL, writes required byte length into *out_len and returns 0. */
int tripi_prefix_index_lease_read_payload(const TriPiPrefixLease *lease,
                                          void *dst,
                                          size_t dst_cap,
                                          size_t *out_len);

/* Read and verify the exact stored token array from an active lease into dst[0..dst_cap).
 * If dst == NULL, writes required token count into *out_n_tokens and returns 0. */
int tripi_prefix_index_lease_read_tokens(const TriPiPrefixLease *lease,
                                         int32_t *dst,
                                         int32_t dst_cap,
                                         int32_t *out_n_tokens);

/* Release an active cross-process reader lease (idempotent, safe if idx == NULL). */
void tripi_prefix_index_lease_release(TriPiPrefixIndex *idx, TriPiPrefixLease *lease);

/* Enforce entry-count and total-byte quotas across processes in LRU order.
 * Active leased checkpoints are strictly protected from eviction.
 * Returns TRIPI_PREFIX_INDEX_OK (0) or negative error code. */
int tripi_prefix_index_enforce_quota(TriPiPrefixIndex *idx,
                                     uint32_t *out_evicted_entries,
                                     uint64_t *out_evicted_bytes);

/* Snapshot current on-disk entry/byte totals and handle counters. */
int tripi_prefix_index_stats(TriPiPrefixIndex *idx, TriPiPrefixIndexStats *out_stats);

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_PREFIX_INDEX_H */
