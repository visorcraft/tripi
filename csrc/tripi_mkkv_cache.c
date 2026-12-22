/*
 * tripi_mkkv_cache.c - Thread-safe bounded LRU cache of verified compressed MKKV blobs,
 *                      strictly scoped by (tenant_id, page_handle) with ref-counted entries.
 */
#include "tripi_mkkv_cache.h"
#include "tripi_hash.h"

#include <pthread.h>
#include <stdlib.h>
#include <string.h>

struct TriPiMkkvCache {
    pthread_mutex_t       mu;
    size_t                max_bytes;
    size_t                max_entries;
    size_t                used_bytes;
    size_t                n_entries;
    uint64_t              lru_clock;
    uint64_t              hits;
    uint64_t              misses;
    uint64_t              evictions;
    TriPiMkkvCacheEntry **slots;
    size_t                slot_cap;
};

bool tripi_mkkv_cache_handle_valid(const char *handle) {
    if (!handle || !handle[0]) return false;
    size_t n = 0;
    for (; handle[n]; n++) {
        unsigned char c = (unsigned char)handle[n];
        bool ok = (c >= 'A' && c <= 'Z') ||
                  (c >= 'a' && c <= 'z') ||
                  (c >= '0' && c <= '9') ||
                  c == '.' || c == '_' || c == ':' || c == '-';
        if (!ok || n >= TRIPI_MKKV_CACHE_HANDLE_MAX_LEN) return false;
    }
    return n >= 1u && n <= TRIPI_MKKV_CACHE_HANDLE_MAX_LEN;
}

static void entry_free(TriPiMkkvCacheEntry *e) {
    if (!e) return;
    free(e->blob);
    free(e);
}

static bool tenant_valid(const char *tenant_id) {
    if (!tenant_id || !tenant_id[0]) return false;
    return strlen(tenant_id) <= TRIPI_MKKV_CACHE_TENANT_MAX_LEN;
}

static int find_slot_locked(const TriPiMkkvCache *c, const char *tenant_id, const char *handle) {
    for (size_t i = 0; i < c->slot_cap; i++) {
        TriPiMkkvCacheEntry *e = c->slots[i];
        if (e && strcmp(e->tenant_id, tenant_id) == 0 && strcmp(e->handle, handle) == 0) {
            return (int)i;
        }
    }
    return -1;
}

static void evict_one_lru_locked(TriPiMkkvCache *c) {
    int best = -1;
    uint64_t best_seq = UINT64_MAX;
    for (size_t i = 0; i < c->slot_cap; i++) {
        TriPiMkkvCacheEntry *e = c->slots[i];
        if (!e || e->refcount > 0) continue;
        if (e->lru_seq < best_seq) {
            best_seq = e->lru_seq;
            best = (int)i;
        }
    }
    if (best < 0) return;
    TriPiMkkvCacheEntry *victim = c->slots[best];
    c->slots[best] = NULL;
    victim->in_cache = false;
    c->used_bytes -= victim->len;
    c->n_entries--;
    c->evictions++;
    entry_free(victim);
}

TriPiMkkvCache *tripi_mkkv_cache_create(size_t max_bytes, size_t max_entries) {
    if (max_bytes == 0) max_bytes = TRIPI_MKKV_CACHE_DEFAULT_MAX_BYTES;
    if (max_entries == 0) max_entries = TRIPI_MKKV_CACHE_DEFAULT_MAX_ENTRIES;
    TriPiMkkvCache *c = (TriPiMkkvCache *)calloc(1, sizeof(TriPiMkkvCache));
    if (!c) return NULL;
    c->slots = (TriPiMkkvCacheEntry **)calloc(max_entries, sizeof(TriPiMkkvCacheEntry *));
    if (!c->slots) {
        free(c);
        return NULL;
    }
    pthread_mutex_init(&c->mu, NULL);
    c->max_bytes   = max_bytes;
    c->max_entries = max_entries;
    c->slot_cap    = max_entries;
    return c;
}

void tripi_mkkv_cache_destroy(TriPiMkkvCache *cache) {
    if (!cache) return;
    pthread_mutex_lock(&cache->mu);
    for (size_t i = 0; i < cache->slot_cap; i++) {
        if (cache->slots[i]) {
            entry_free(cache->slots[i]);
            cache->slots[i] = NULL;
        }
    }
    free(cache->slots);
    cache->slots = NULL;
    cache->n_entries = 0;
    cache->used_bytes = 0;
    pthread_mutex_unlock(&cache->mu);
    pthread_mutex_destroy(&cache->mu);
    free(cache);
}

int tripi_mkkv_cache_put(TriPiMkkvCache *cache,
                         const char *tenant_id,
                         const char *handle,
                         const uint8_t *blob,
                         size_t len,
                         uint32_t n_tokens,
                         bool has_local) {
    if (!cache || !blob || len == 0 || n_tokens == 0) return TRIPI_MKKV_CACHE_ERR_INVALID;
    if (!tenant_valid(tenant_id) || !tripi_mkkv_cache_handle_valid(handle)) {
        return TRIPI_MKKV_CACHE_ERR_INVALID;
    }
    if (len > cache->max_bytes) return TRIPI_MKKV_CACHE_ERR_FULL;

    char digest[TRIPI_SHA256_HEX];
    tripi_sha256_bytes_hex(blob, len, digest);

    /* Reserve the content-addressed mkkv_ namespace (Codex R19-P1-02): any handle starting
     * with "mkkv_" must be exactly mkkv_<32 lowercase hex prefix of blob SHA-256>. */
    if (strncmp(handle, "mkkv_", 5) == 0) {
        if (strlen(handle) != 37u || memcmp(handle + 5, digest, 32u) != 0) {
            return TRIPI_MKKV_CACHE_ERR_CONFLICT;
        }
    }

    TriPiMkkvCacheEntry *ne = (TriPiMkkvCacheEntry *)calloc(1, sizeof(TriPiMkkvCacheEntry));
    if (!ne) return TRIPI_MKKV_CACHE_ERR_INVALID;
    ne->blob = (uint8_t *)malloc(len);
    if (!ne->blob) {
        free(ne);
        return TRIPI_MKKV_CACHE_ERR_INVALID;
    }
    memcpy(ne->blob, blob, len);
    strncpy(ne->tenant_id, tenant_id, sizeof(ne->tenant_id) - 1);
    strncpy(ne->handle, handle, sizeof(ne->handle) - 1);
    memcpy(ne->content_sha256, digest, sizeof(ne->content_sha256));
    ne->len       = len;
    ne->n_tokens  = n_tokens;
    ne->has_local = has_local;
    ne->refcount  = 0;
    ne->in_cache  = true;

    pthread_mutex_lock(&cache->mu);
    int existing = find_slot_locked(cache, tenant_id, handle);
    if (existing >= 0) {
        TriPiMkkvCacheEntry *old = cache->slots[existing];
        if (old->len == len &&
            strcmp(old->content_sha256, digest) == 0 &&
            memcmp(old->blob, blob, len) == 0) {
            /* Idempotent re-PUT of identical immutable content */
            old->lru_seq = ++cache->lru_clock;
            pthread_mutex_unlock(&cache->mu);
            entry_free(ne);
            return TRIPI_MKKV_CACHE_OK;
        }
        /* Immutable handle conflict: preserve existing entry untouched */
        pthread_mutex_unlock(&cache->mu);
        entry_free(ne);
        return TRIPI_MKKV_CACHE_ERR_CONFLICT;
    }

    /* Check reclaimable unlocked capacity BEFORE committing any eviction (Codex R19-P2-01). */
    size_t pinned_entries = 0;
    size_t pinned_bytes = 0;
    for (size_t i = 0; i < cache->slot_cap; i++) {
        TriPiMkkvCacheEntry *e = cache->slots[i];
        if (e && e->refcount > 0) {
            pinned_entries++;
            pinned_bytes += e->len;
        }
    }
    if (pinned_entries + 1u > cache->max_entries ||
        pinned_bytes > cache->max_bytes ||
        len > cache->max_bytes - pinned_bytes) {
        pthread_mutex_unlock(&cache->mu);
        entry_free(ne);
        return TRIPI_MKKV_CACHE_ERR_FULL;
    }

    while (cache->n_entries >= cache->max_entries ||
           cache->used_bytes + len > cache->max_bytes) {
        size_t before = cache->n_entries;
        evict_one_lru_locked(cache);
        if (cache->n_entries == before) {
            pthread_mutex_unlock(&cache->mu);
            entry_free(ne);
            return TRIPI_MKKV_CACHE_ERR_FULL;
        }
    }

    int free_idx = -1;
    for (size_t i = 0; i < cache->slot_cap; i++) {
        if (!cache->slots[i]) {
            free_idx = (int)i;
            break;
        }
    }
    if (free_idx < 0) {
        pthread_mutex_unlock(&cache->mu);
        entry_free(ne);
        return TRIPI_MKKV_CACHE_ERR_FULL;
    }
    ne->lru_seq = ++cache->lru_clock;
    cache->slots[free_idx] = ne;
    cache->used_bytes += len;
    cache->n_entries++;
    pthread_mutex_unlock(&cache->mu);
    return TRIPI_MKKV_CACHE_OK;
}

TriPiMkkvCacheEntry *tripi_mkkv_cache_get_ref(TriPiMkkvCache *cache,
                                              const char *tenant_id,
                                              const char *handle) {
    if (!cache || !tenant_valid(tenant_id) || !tripi_mkkv_cache_handle_valid(handle)) {
        return NULL;
    }
    pthread_mutex_lock(&cache->mu);
    int idx = find_slot_locked(cache, tenant_id, handle);
    if (idx < 0) {
        cache->misses++;
        pthread_mutex_unlock(&cache->mu);
        return NULL;
    }
    TriPiMkkvCacheEntry *e = cache->slots[idx];
    e->lru_seq = ++cache->lru_clock;
    e->refcount++;
    cache->hits++;
    pthread_mutex_unlock(&cache->mu);
    return e;
}

void tripi_mkkv_cache_release(TriPiMkkvCache *cache, TriPiMkkvCacheEntry *entry) {
    if (!cache || !entry) return;
    bool should_free = false;
    pthread_mutex_lock(&cache->mu);
    if (entry->refcount > 0) entry->refcount--;
    if (entry->refcount == 0 && !entry->in_cache) {
        should_free = true;
    }
    pthread_mutex_unlock(&cache->mu);
    if (should_free) entry_free(entry);
}

bool tripi_mkkv_cache_del(TriPiMkkvCache *cache,
                          const char *tenant_id,
                          const char *handle) {
    if (!cache || !tenant_valid(tenant_id) || !tripi_mkkv_cache_handle_valid(handle)) {
        return false;
    }
    bool found = false;
    TriPiMkkvCacheEntry *old = NULL;
    pthread_mutex_lock(&cache->mu);
    int idx = find_slot_locked(cache, tenant_id, handle);
    if (idx >= 0) {
        found = true;
        old = cache->slots[idx];
        cache->slots[idx] = NULL;
        old->in_cache = false;
        cache->used_bytes -= old->len;
        cache->n_entries--;
        if (old->refcount > 0) {
            old = NULL; /* freed later on final release */
        }
    }
    pthread_mutex_unlock(&cache->mu);
    if (old) entry_free(old);
    return found;
}

void tripi_mkkv_cache_stats(TriPiMkkvCache *cache, TriPiMkkvCacheStats *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!cache) return;
    pthread_mutex_lock(&cache->mu);
    out->entries   = cache->n_entries;
    out->bytes     = cache->used_bytes;
    out->hits      = cache->hits;
    out->misses    = cache->misses;
    out->evictions = cache->evictions;
    pthread_mutex_unlock(&cache->mu);
}
