/*
 * tripi_mkkv_cache.h - Thread-safe bounded LRU cache of verified compressed MKKV blobs,
 *                      strictly scoped by (tenant_id, page_handle) with ref-counted entries.
 */
#ifndef TRIPI_MKKV_CACHE_H
#define TRIPI_MKKV_CACHE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define TRIPI_MKKV_CACHE_DEFAULT_MAX_BYTES   (128u * 1024u * 1024u)
#define TRIPI_MKKV_CACHE_DEFAULT_MAX_ENTRIES 64u
#define TRIPI_MKKV_CACHE_HANDLE_MAX_LEN      64u
#define TRIPI_MKKV_CACHE_TENANT_MAX_LEN      63u

#define TRIPI_MKKV_CACHE_OK           0
#define TRIPI_MKKV_CACHE_ERR_INVALID -1
#define TRIPI_MKKV_CACHE_ERR_CONFLICT -2
#define TRIPI_MKKV_CACHE_ERR_FULL    -3
#define TRIPI_MKKV_CACHE_ERR_OOM     -4

typedef struct TriPiMkkvCache TriPiMkkvCache;

typedef struct TriPiMkkvCacheEntry {
    char      tenant_id[64];
    char      handle[68];
    char      content_sha256[65];
    uint8_t  *blob;
    size_t    len;
    uint32_t  n_tokens;
    bool      has_local;
    /* Private cache bookkeeping */
    uint64_t  lru_seq;
    int32_t   refcount;
    bool      in_cache;
} TriPiMkkvCacheEntry;

/* Validate handle: 1..=64 ASCII chars in [A-Za-z0-9._:-]. */
bool tripi_mkkv_cache_handle_valid(const char *handle);

TriPiMkkvCache *tripi_mkkv_cache_create(size_t max_bytes, size_t max_entries);
void            tripi_mkkv_cache_destroy(TriPiMkkvCache *cache);

/* Store a verified compressed MKKV blob under immutable (tenant_id, handle).
 * If (tenant_id, handle) already exists with identical content, refreshes LRU and returns
 * TRIPI_MKKV_CACHE_OK (idempotent). If bound to different content, preserves the existing
 * entry untouched and returns TRIPI_MKKV_CACHE_ERR_CONFLICT.
 * Deep-copies blob[0..len). Evicts unlocked LRU entries when over byte/entry caps.
 * Returns TRIPI_MKKV_CACHE_OK (0), TRIPI_MKKV_CACHE_ERR_INVALID (-1),
 * TRIPI_MKKV_CACHE_ERR_CONFLICT (-2), or TRIPI_MKKV_CACHE_ERR_FULL (-3). */
int tripi_mkkv_cache_put(TriPiMkkvCache *cache,
                         const char *tenant_id,
                         const char *handle,
                         const uint8_t *blob,
                         size_t len,
                         uint32_t n_tokens,
                         bool has_local);

/* Look up (tenant_id, handle) and return a ref-counted handle (caller MUST call
 * tripi_mkkv_cache_release). Returns NULL if absent or owned by a different tenant. */
TriPiMkkvCacheEntry *tripi_mkkv_cache_get_ref(TriPiMkkvCache *cache,
                                              const char *tenant_id,
                                              const char *handle);

void tripi_mkkv_cache_release(TriPiMkkvCache *cache, TriPiMkkvCacheEntry *entry);

/* Delete (tenant_id, handle) from the cache index. In-flight ref-counted callers stay valid
 * until release. Returns true if an entry was removed. */
bool tripi_mkkv_cache_del(TriPiMkkvCache *cache,
                          const char *tenant_id,
                          const char *handle);

typedef struct {
    size_t   entries;
    size_t   bytes;
    uint64_t hits;
    uint64_t misses;
    uint64_t evictions;
} TriPiMkkvCacheStats;

void tripi_mkkv_cache_stats(TriPiMkkvCache *cache, TriPiMkkvCacheStats *out);

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_MKKV_CACHE_H */
