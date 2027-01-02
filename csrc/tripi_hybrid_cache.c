#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include "tripi_hybrid_cache.h"

#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static uint64_t hs_now_ms(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0u;
    return (uint64_t)ts.tv_sec * 1000ULL + (uint64_t)(ts.tv_nsec / 1000000L);
}

static inline bool hs_add_size_overflow(size_t a, size_t b, size_t *out) {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_add_overflow(a, b, out);
#else
    if (b > SIZE_MAX - a) return true;
    *out = a + b;
    return false;
#endif
}

static inline bool hs_exceeds_byte_cap2(size_t used_a, size_t used_b, size_t add, size_t cap) {
    if (cap == 0u) return false;
    size_t sum1 = 0u, sum2 = 0u;
    if (hs_add_size_overflow(used_a, used_b, &sum1)) return true;
    if (hs_add_size_overflow(sum1, add, &sum2)) return true;
    return sum2 > cap;
}

static void hs_set_err(char *err, size_t cap, const char *msg) {
    if (!err || cap == 0u) return;
    snprintf(err, cap, "%s", msg ? msg : "");
}

static uint16_t hs_rd_u16(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] | (uint16_t)((uint16_t)p[1] << 8));
}

static uint32_t hs_rd_u32(const uint8_t *p) {
    return (uint32_t)p[0] |
           ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

static int hs_hexval(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

bool tripi_hybrid_sha256_hex_valid(const char *hex) {
    if (!hex) return false;
    size_t n = 0u;
    while (hex[n] != '\0') {
        if (hs_hexval(hex[n]) < 0) return false;
        n++;
        if (n > 64u) return false;
    }
    return n == 64u;
}

static int hs_hex_to_bytes32(const char *hex, uint8_t out[TRIPI_SHA256_BYTES]) {
    if (!tripi_hybrid_sha256_hex_valid(hex)) return -1;
    for (size_t i = 0u; i < TRIPI_SHA256_BYTES; i++) {
        int hi = hs_hexval(hex[2u * i]);
        int lo = hs_hexval(hex[2u * i + 1u]);
        if (hi < 0 || lo < 0) return -1;
        out[i] = (uint8_t)((hi << 4) | lo);
    }
    return 0;
}

bool tripi_hybrid_handle_valid(const char *handle) {
    if (!handle) return false;
    size_t n = 0u;
    for (; handle[n] != '\0'; n++) {
        if (n >= TRIPI_HYBRID_HANDLE_MAX_LEN) return false;
        char c = handle[n];
        bool ok = (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
                  (c >= '0' && c <= '9') ||
                  c == '.' || c == '_' || c == ':' || c == '-';
        if (!ok) return false;
    }
    return n >= 1u && n <= TRIPI_HYBRID_HANDLE_MAX_LEN;
}

bool tripi_hybrid_tenant_valid(const char *tenant_id) {
    if (!tenant_id) return false;
    size_t n = 0u;
    for (; tenant_id[n] != '\0'; n++) {
        if (n >= TRIPI_HYBRID_TENANT_MAX_LEN) return false;
        unsigned char c = (unsigned char)tenant_id[n];
        if (c <= 0x20u || c >= 0x7Fu) return false;
    }
    return n >= 1u;
}

const char *tripi_hybrid_family_magic(TriPiHybridFamily family) {
    switch (family) {
        case TRIPI_HYBRID_FAMILY_CASCADE: return "CHSP";
        case TRIPI_HYBRID_FAMILY_QWEN4:   return "MHSP";
        default:                          return "";
    }
}

const char *tripi_hybrid_family_name(TriPiHybridFamily family) {
    switch (family) {
        case TRIPI_HYBRID_FAMILY_CASCADE: return "cascade";
        case TRIPI_HYBRID_FAMILY_QWEN4:   return "qwen4";
        default:                          return "unknown";
    }
}

const char *tripi_hybrid_status_str(TriPiHybridStatus st) {
    switch (st) {
        case TRIPI_HYBRID_OK:                 return "ok";
        case TRIPI_HYBRID_ERR_INVALID:        return "invalid_page";
        case TRIPI_HYBRID_ERR_CROSS_FAMILY:   return "cross_family_page";
        case TRIPI_HYBRID_ERR_FINGERPRINT:    return "fingerprint_mismatch";
        case TRIPI_HYBRID_ERR_CONFLICT:       return "handle_conflict";
        case TRIPI_HYBRID_ERR_FULL:           return "cache_full";
        case TRIPI_HYBRID_ERR_OOM:            return "out_of_memory";
        case TRIPI_HYBRID_ERR_NOT_FOUND:      return "page_not_found";
        case TRIPI_HYBRID_ERR_TENANT:         return "invalid_tenant";
        case TRIPI_HYBRID_ERR_HANDLE:         return "invalid_handle";
        case TRIPI_HYBRID_ERR_NOT_CONFIGURED: return "fingerprint_not_configured";
        default:                              return "unknown";
    }
}

int tripi_hybrid_status_http(TriPiHybridStatus st) {
    switch (st) {
        case TRIPI_HYBRID_OK:           return 200;
        case TRIPI_HYBRID_ERR_CONFLICT: return 409;
        case TRIPI_HYBRID_ERR_FULL:     return 507;
        case TRIPI_HYBRID_ERR_OOM:      return 500;
        case TRIPI_HYBRID_ERR_INVALID:
        case TRIPI_HYBRID_ERR_CROSS_FAMILY:
        case TRIPI_HYBRID_ERR_FINGERPRINT:
        case TRIPI_HYBRID_ERR_NOT_FOUND:
        case TRIPI_HYBRID_ERR_TENANT:
        case TRIPI_HYBRID_ERR_HANDLE:
        case TRIPI_HYBRID_ERR_NOT_CONFIGURED:
        default:                        return 400;
    }
}

TriPiHybridStatus tripi_hybrid_envelope_parse(const uint8_t *body,
                                              size_t body_len,
                                              TriPiHybridEnvelope *out,
                                              char *err,
                                              size_t err_cap) {
    if (!body || !out) {
        hs_set_err(err, err_cap, "null page body or output envelope");
        return TRIPI_HYBRID_ERR_INVALID;
    }
    if (body_len < TRIPI_HYBRID_ENVELOPE_BYTES) {
        hs_set_err(err, err_cap, "page shorter than the 152-byte common envelope");
        return TRIPI_HYBRID_ERR_INVALID;
    }
    size_t max_blob = 0u;
    if (tripi_hybrid_resolve_max_blob_bytes(&max_blob, err, err_cap) != 0) {
        return TRIPI_HYBRID_ERR_INVALID;
    }
    if (tripi_hybrid_check_blob_cap((uint64_t)body_len, max_blob, "hybrid envelope", err, err_cap) != 0) {
        return TRIPI_HYBRID_ERR_INVALID;
    }

    TriPiHybridEnvelope env;
    memset(&env, 0, sizeof(env));

    if (memcmp(body, "CHSP", 4u) == 0) {
        env.family = TRIPI_HYBRID_FAMILY_CASCADE;
    } else if (memcmp(body, "MHSP", 4u) == 0) {
        env.family = TRIPI_HYBRID_FAMILY_QWEN4;
    } else {
        hs_set_err(err, err_cap, "unknown page magic");
        return TRIPI_HYBRID_ERR_INVALID;
    }
    memcpy(env.magic, body, 4u);
    env.magic[4] = '\0';

    env.version       = hs_rd_u16(body + 4);
    env.flags         = hs_rd_u16(body + 6);
    env.header_bytes  = hs_rd_u32(body + 8);
    env.payload_bytes = hs_rd_u32(body + 12);
    env.n_pos         = hs_rd_u32(body + 16);
    env.tmax          = hs_rd_u32(body + 20);
    memcpy(env.model_fingerprint,     body + 24,  TRIPI_SHA256_BYTES);
    memcpy(env.tokenizer_fingerprint, body + 56,  TRIPI_SHA256_BYTES);
    memcpy(env.adapter_fingerprint,   body + 88,  TRIPI_SHA256_BYTES);
    memcpy(env.prefix_token_sha256,   body + 120, TRIPI_SHA256_BYTES);
    env.body_len = body_len;

    if (tripi_hybrid_envelope_recurrent_quant(env.version, env.flags, NULL, err, err_cap) != 0) {
        return TRIPI_HYBRID_ERR_INVALID;
    }
    if (env.header_bytes < TRIPI_HYBRID_ENVELOPE_BYTES) {
        hs_set_err(err, err_cap, "header_bytes smaller than the common envelope");
        return TRIPI_HYBRID_ERR_INVALID;
    }
    /* Overflow-safe: both fields are u32, so widen before adding. */
    uint64_t declared = (uint64_t)env.header_bytes + (uint64_t)env.payload_bytes;
    if (declared != (uint64_t)body_len) {
        hs_set_err(err, err_cap, "header_bytes + payload_bytes does not equal the page length");
        return TRIPI_HYBRID_ERR_INVALID;
    }
    if (tripi_hybrid_check_blob_cap(declared, max_blob, "hybrid envelope", err, err_cap) != 0) {
        return TRIPI_HYBRID_ERR_INVALID;
    }
    if (env.n_pos == 0u || env.tmax == 0u) {
        hs_set_err(err, err_cap, "n_pos and tmax must be >= 1");
        return TRIPI_HYBRID_ERR_INVALID;
    }
    if (env.n_pos > env.tmax) {
        hs_set_err(err, err_cap, "n_pos exceeds tmax");
        return TRIPI_HYBRID_ERR_INVALID;
    }
    if (env.version == (uint16_t)TRIPI_HYBRID_VERSION_V3) {
        if (env.family != TRIPI_HYBRID_FAMILY_QWEN4) {
            hs_set_err(err, err_cap, "version 3 is only supported for MHSP pages");
            return TRIPI_HYBRID_ERR_INVALID;
        }
        if (env.header_bytes != TRIPI_HYBRID_MHSP_V3_HEADER_BYTES) {
            hs_set_err(err, err_cap, "MHSP v3 header_bytes must be 272");
            return TRIPI_HYBRID_ERR_INVALID;
        }
        if (tripi_hybrid_mhsp_v3_parse_mm_ext(body + TRIPI_HYBRID_MHSP_MM_EXT_OFFSET,
                                              env.n_pos, env.tmax, &env.mm_meta, err, err_cap) != 0) {
            return TRIPI_HYBRID_ERR_INVALID;
        }
    }

    *out = env;
    return TRIPI_HYBRID_OK;
}

TriPiHybridStatus tripi_hybrid_envelope_validate(const uint8_t *body,
                                                 size_t body_len,
                                                 TriPiHybridFamily route_family,
                                                 const TriPiHybridFingerprintPolicy *policy,
                                                 TriPiHybridEnvelope *out,
                                                 char *err,
                                                 size_t err_cap) {
    TriPiHybridEnvelope env;
    TriPiHybridStatus st = tripi_hybrid_envelope_parse(body, body_len, &env, err, err_cap);
    if (st != TRIPI_HYBRID_OK) return st;

    if (env.family != route_family) {
        hs_set_err(err, err_cap, "page family does not match the requested route");
        return TRIPI_HYBRID_ERR_CROSS_FAMILY;
    }
    if (!policy || !policy->model_fingerprint_hex || !policy->model_fingerprint_hex[0] ||
        !policy->tokenizer_fingerprint_hex || !policy->tokenizer_fingerprint_hex[0]) {
        hs_set_err(err, err_cap, "model and tokenizer fingerprints are not configured");
        return TRIPI_HYBRID_ERR_NOT_CONFIGURED;
    }

    uint8_t want_model[TRIPI_SHA256_BYTES];
    uint8_t want_tok[TRIPI_SHA256_BYTES];
    if (hs_hex_to_bytes32(policy->model_fingerprint_hex, want_model) != 0 ||
        hs_hex_to_bytes32(policy->tokenizer_fingerprint_hex, want_tok) != 0) {
        hs_set_err(err, err_cap, "configured fingerprint is not a 64-hex SHA-256");
        return TRIPI_HYBRID_ERR_NOT_CONFIGURED;
    }
    if (!tripi_hybrid_ct_eq32(want_model, env.model_fingerprint) ||
        !tripi_hybrid_ct_eq32(want_tok, env.tokenizer_fingerprint)) {
        hs_set_err(err, err_cap, "page fingerprint does not match the served model/tokenizer");
        return TRIPI_HYBRID_ERR_FINGERPRINT;
    }

    /* Adapter fingerprint: always enforced. No adapter loaded (NULL/empty policy field)
     * means the page must carry an all-zero adapter fingerprint. */
    uint8_t want_adapter[TRIPI_SHA256_BYTES];
    if (policy->adapter_fingerprint_hex && policy->adapter_fingerprint_hex[0]) {
        if (hs_hex_to_bytes32(policy->adapter_fingerprint_hex, want_adapter) != 0) {
            hs_set_err(err, err_cap, "configured adapter fingerprint is not a 64-hex SHA-256");
            return TRIPI_HYBRID_ERR_NOT_CONFIGURED;
        }
    } else {
        memset(want_adapter, 0, sizeof(want_adapter));
    }
    if (!tripi_hybrid_ct_eq32(want_adapter, env.adapter_fingerprint)) {
        hs_set_err(err, err_cap, "page adapter fingerprint does not match the loaded adapter");
        return TRIPI_HYBRID_ERR_FINGERPRINT;
    }

    if (out) *out = env;
    return TRIPI_HYBRID_OK;
}

TriPiHybridStatus tripi_hybrid_admit_page(const uint8_t *body,
                                          size_t body_len,
                                          TriPiHybridFamily route_family,
                                          const TriPiHybridFingerprintPolicy *policy,
                                          const TriPiHybridPageValidator *validator,
                                          TriPiHybridEnvelope *out,
                                          char *err,
                                          size_t err_cap) {
    TriPiHybridEnvelope env;
    TriPiHybridStatus st = tripi_hybrid_envelope_validate(body, body_len, route_family, policy,
                                                          &env, err, err_cap);
    if (st != TRIPI_HYBRID_OK) return st;

    if (validator && validator->validate) {
        char verr[256];
        verr[0] = '\0';
        if (validator->validate(validator->user, body, body_len, verr, sizeof(verr)) != 0) {
            hs_set_err(err, err_cap, verr[0] ? verr : "page failed family codec validation");
            return TRIPI_HYBRID_ERR_INVALID;
        }
    }

    if (out) *out = env;
    return TRIPI_HYBRID_OK;
}

typedef struct TriPiHybridEntry {
    /* Immutable fields once published (safe to read lock-free while holding a retained ref) */
    char                tenant_id[TRIPI_HYBRID_TENANT_MAX_LEN + 1u];
    char                handle[TRIPI_HYBRID_HANDLE_MAX_LEN + 1u];
    char                sha256_hex[TRIPI_SHA256_HEX];
    uint8_t            *blob;
    size_t              len;
    uint32_t            n_pos;
    uint32_t            tmax;
    uint16_t            version;
    TriPiHybridFamily   family;
    uint64_t            generation;
    TriPiHybridEnvelope env;
    /* Mutable bookkeeping (access strictly under cache->mu) */
    uint64_t            lru_seq;
    uint64_t            revoked_gen;
    uint64_t            lease_touched_ms;
    int32_t             refcount;
    uint32_t            lease_count;
    bool                in_cache;
    bool                revoked;
    struct TriPiHybridEntry *next;
    struct TriPiHybridEntry *retired_next;
} TriPiHybridEntry;

typedef struct TriPiHybridTenantGen {
    char                         tenant_id[TRIPI_HYBRID_TENANT_MAX_LEN + 1u];
    uint64_t                     revocation_gen;
    struct TriPiHybridTenantGen *next;
} TriPiHybridTenantGen;

struct TriPiHybridCache {
    pthread_mutex_t       mu;
    TriPiHybridEntry     *head;
    TriPiHybridEntry     *retired_head;
    TriPiHybridTenantGen *tenant_gens;
    size_t                tenant_gen_count;
    uint64_t              global_evicted_gen;
    uint64_t              lease_ttl_ms;
    size_t                entries;
    size_t                bytes;
    size_t                max_bytes;
    size_t                max_entries;
    size_t                max_bytes_per_tenant;
    size_t                max_entries_per_tenant;
    size_t                active_refs;
    size_t                retired_entries;
    size_t                retired_bytes;
    uint64_t              total_leases;
    uint64_t              generation;
    uint64_t              revocation_gen;
    uint64_t              lru_clock;
    uint64_t              hits;
    uint64_t              misses;
    uint64_t              idempotent_reuses;
    uint64_t              evictions;
    uint64_t              revocations;
    bool                  shutting_down;
};

static void hs_free_entry_list(TriPiHybridEntry *list) {
    while (list) {
        TriPiHybridEntry *next = list->next;
        free(list->blob);
        free(list);
        list = next;
    }
}

static void hs_free_tenant_gens(TriPiHybridTenantGen *list) {
    while (list) {
        TriPiHybridTenantGen *next = list->next;
        free(list);
        list = next;
    }
}

static uint64_t hs_get_tenant_rev_gen_locked(const TriPiHybridCache *cache, const char *tenant_id) {
    for (const TriPiHybridTenantGen *tg = cache->tenant_gens; tg; tg = tg->next) {
        if (strcmp(tg->tenant_id, tenant_id) == 0) return tg->revocation_gen;
    }
    return cache->global_evicted_gen;
}

static void hs_set_tenant_rev_gen_locked(TriPiHybridCache *cache, const char *tenant_id, uint64_t gen) {
    TriPiHybridTenantGen **tail_pp = NULL;
    for (TriPiHybridTenantGen **pp = &cache->tenant_gens; *pp; pp = &(*pp)->next) {
        TriPiHybridTenantGen *tg = *pp;
        if (!tg->next) tail_pp = pp;
        if (strcmp(tg->tenant_id, tenant_id) == 0) {
            if (gen > tg->revocation_gen) tg->revocation_gen = gen;
            /* Move to head (LRU recency) */
            if (pp != &cache->tenant_gens) {
                *pp = tg->next;
                tg->next = cache->tenant_gens;
                cache->tenant_gens = tg;
            }
            return;
        }
    }
    if (cache->tenant_gen_count >= TRIPI_HYBRID_MAX_TENANT_GENS && tail_pp && *tail_pp) {
        /* Evict LRU tail and fold its revocation floor into global_evicted_gen. */
        TriPiHybridTenantGen *victim = *tail_pp;
        *tail_pp = NULL;
        if (victim->revocation_gen > cache->global_evicted_gen) {
            cache->global_evicted_gen = victim->revocation_gen;
        }
        snprintf(victim->tenant_id, sizeof(victim->tenant_id), "%s", tenant_id);
        victim->revocation_gen = (gen > cache->global_evicted_gen) ? gen : cache->global_evicted_gen;
        victim->next = cache->tenant_gens;
        cache->tenant_gens = victim;
        return;
    }
    TriPiHybridTenantGen *tg = (TriPiHybridTenantGen *)calloc(1u, sizeof(*tg));
    if (!tg) {
        /* Best-effort OOM fallback: fold gen into monotonic global floor */
        if (gen > cache->global_evicted_gen) cache->global_evicted_gen = gen;
        return;
    }
    snprintf(tg->tenant_id, sizeof(tg->tenant_id), "%s", tenant_id);
    tg->revocation_gen = (gen > cache->global_evicted_gen) ? gen : cache->global_evicted_gen;
    tg->next = cache->tenant_gens;
    cache->tenant_gens = tg;
    cache->tenant_gen_count += 1u;
}

static void hs_sweep_expired_leases_locked(TriPiHybridCache *cache) {
    if (!cache || cache->lease_ttl_ms == 0u || cache->total_leases == 0u) return;
    uint64_t now_ms = hs_now_ms();
    uint64_t ttl    = cache->lease_ttl_ms;
    for (TriPiHybridEntry *e = cache->head; e; e = e->next) {
        if (e->lease_count == 0u) continue;
        if (now_ms >= e->lease_touched_ms && (now_ms - e->lease_touched_ms) >= ttl) {
            if (cache->total_leases >= e->lease_count) cache->total_leases -= e->lease_count;
            else                                       cache->total_leases = 0u;
            e->lease_count      = 0u;
            e->lease_touched_ms = 0u;
        }
    }
}

TriPiHybridCache *tripi_hybrid_cache_create(size_t max_bytes, size_t max_entries) {
    if (max_bytes == 0u) max_bytes = TRIPI_HYBRID_CACHE_DEFAULT_MAX_BYTES;
    if (max_entries == 0u) max_entries = TRIPI_HYBRID_CACHE_DEFAULT_MAX_ENTRIES;
    TriPiHybridCache *c = (TriPiHybridCache *)calloc(1u, sizeof(*c));
    if (!c) return NULL;
    if (pthread_mutex_init(&c->mu, NULL) != 0) {
        free(c);
        return NULL;
    }
    c->max_bytes   = max_bytes;
    c->max_entries = max_entries;
    return c;
}

void tripi_hybrid_cache_set_tenant_limits(TriPiHybridCache *cache,
                                          size_t max_bytes_per_tenant,
                                          size_t max_entries_per_tenant) {
    if (!cache) return;
    pthread_mutex_lock(&cache->mu);
    cache->max_bytes_per_tenant   = max_bytes_per_tenant;
    cache->max_entries_per_tenant = max_entries_per_tenant;
    pthread_mutex_unlock(&cache->mu);
}

void tripi_hybrid_cache_set_lease_ttl_ms(TriPiHybridCache *cache, uint64_t lease_ttl_ms) {
    if (!cache) return;
    pthread_mutex_lock(&cache->mu);
    cache->lease_ttl_ms = lease_ttl_ms;
    hs_sweep_expired_leases_locked(cache);
    pthread_mutex_unlock(&cache->mu);
}

void tripi_hybrid_cache_destroy(TriPiHybridCache *cache) {
    if (!cache) return;
    TriPiHybridEntry *free_list = NULL;
    bool destroy_now = false;

    pthread_mutex_lock(&cache->mu);
    cache->shutting_down = true;
    TriPiHybridEntry *e = cache->head;
    cache->head = NULL;
    cache->entries = 0u;
    cache->bytes = 0u;
    cache->total_leases = 0u;
    while (e) {
        TriPiHybridEntry *next = e->next;
        e->next        = NULL;
        e->in_cache    = false;
        e->revoked     = true;
        e->lease_count = 0u;
        if (e->refcount > 0) {
            e->retired_next = cache->retired_head;
            cache->retired_head = e;
            cache->retired_entries += 1u;
            cache->retired_bytes   += e->len;
        } else {
            e->next   = free_list;
            free_list = e;
        }
        e = next;
    }
    destroy_now = (cache->active_refs == 0u);
    pthread_mutex_unlock(&cache->mu);

    hs_free_entry_list(free_list);

    if (destroy_now) {
        hs_free_tenant_gens(cache->tenant_gens);
        cache->tenant_gens = NULL;
        pthread_mutex_destroy(&cache->mu);
        free(cache);
    }
}

static TriPiHybridEntry *hs_find(TriPiHybridCache *cache, const char *tenant_id, const char *handle) {
    for (TriPiHybridEntry *e = cache->head; e; e = e->next) {
        if (strcmp(e->tenant_id, tenant_id) == 0 && strcmp(e->handle, handle) == 0) return e;
    }
    return NULL;
}

static void hs_fill_info_locked(const TriPiHybridCache *cache,
                                const TriPiHybridEntry *e,
                                TriPiHybridPageInfo *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    snprintf(out->tenant_id, sizeof(out->tenant_id), "%s", e->tenant_id);
    snprintf(out->handle, sizeof(out->handle), "%s", e->handle);
    snprintf(out->sha256_hex, sizeof(out->sha256_hex), "%s", e->sha256_hex);
    out->n_pos          = e->n_pos;
    out->tmax           = e->tmax;
    out->version        = e->version;
    out->family         = e->family;
    out->len            = e->len;
    out->generation     = e->generation;
    out->revocation_gen = cache ? cache->revocation_gen : 0u;
    out->lease_count    = e->lease_count;
    out->active_refs    = (e->refcount > 0) ? (uint32_t)e->refcount : 0u;
    out->mm_meta        = e->env.mm_meta;
}

static void hs_count_tenant_locked(const TriPiHybridCache *cache,
                                   const char *tenant_id,
                                   size_t *out_entries,
                                   size_t *out_bytes,
                                   size_t *out_retired_bytes,
                                   size_t *out_evict_entries,
                                   size_t *out_evict_bytes) {
    size_t te = 0u, tb = 0u, trb = 0u, ee = 0u, eb = 0u;
    for (const TriPiHybridEntry *e = cache->head; e; e = e->next) {
        if (strcmp(e->tenant_id, tenant_id) != 0) continue;
        te += 1u;
        tb += e->len;
        if (e->lease_count == 0u && e->refcount == 0) {
            ee += 1u;
            eb += e->len;
        }
    }
    for (const TriPiHybridEntry *e = cache->retired_head; e; e = e->retired_next) {
        if (strcmp(e->tenant_id, tenant_id) != 0) continue;
        trb += e->len;
    }
    if (out_entries)       *out_entries       = te;
    if (out_bytes)         *out_bytes         = tb;
    if (out_retired_bytes) *out_retired_bytes = trb;
    if (out_evict_entries) *out_evict_entries = ee;
    if (out_evict_bytes)   *out_evict_bytes   = eb;
}

/* Unlink lowest-lru_seq unleased/unreferenced entry (restricted to tenant_opt if non-NULL)
 * and push it onto *out_evict_list for lock-free deallocation. Returns true if evicted. */
static bool hs_evict_one_lru_locked(TriPiHybridCache *cache,
                                    const char *tenant_opt,
                                    TriPiHybridEntry **out_evict_list) {
    TriPiHybridEntry **best_pp = NULL;
    uint64_t best_lru = UINT64_MAX;
    for (TriPiHybridEntry **pp = &cache->head; *pp; pp = &(*pp)->next) {
        TriPiHybridEntry *e = *pp;
        if (e->lease_count != 0u || e->refcount != 0) continue;
        if (tenant_opt && strcmp(e->tenant_id, tenant_opt) != 0) continue;
        if (!best_pp || e->lru_seq < best_lru) {
            best_pp  = pp;
            best_lru = e->lru_seq;
        }
    }
    if (!best_pp) return false;

    TriPiHybridEntry *victim = *best_pp;
    *best_pp = victim->next;
    cache->entries -= 1u;
    cache->bytes   -= victim->len;
    victim->in_cache    = false;
    victim->revoked     = true;
    victim->revoked_gen = ++cache->revocation_gen;
    cache->evictions   += 1u;
    cache->revocations += 1u;
    hs_set_tenant_rev_gen_locked(cache, victim->tenant_id, victim->revoked_gen);

    victim->next    = *out_evict_list;
    *out_evict_list = victim;
    return true;
}

static TriPiHybridStatus hs_cache_put_core(TriPiHybridCache *cache,
                                           const char *tenant_id,
                                           const char *handle,
                                           const uint8_t *body,
                                           size_t body_len,
                                           TriPiHybridFamily route_family,
                                           const TriPiHybridFingerprintPolicy *policy,
                                           bool acquire_lease,
                                           bool renew_lease,
                                           bool allow_lru_evict,
                                           TriPiHybridPageInfo *out_info,
                                           bool *out_reused,
                                           char *err,
                                           size_t err_cap) {
    if (out_reused) *out_reused = false;
    if (!cache) {
        hs_set_err(err, err_cap, "hybrid cache is not initialized");
        return TRIPI_HYBRID_ERR_INVALID;
    }
    if (!tripi_hybrid_tenant_valid(tenant_id)) {
        hs_set_err(err, err_cap, "X-Tenant-Id is required and must be a bounded printable id");
        return TRIPI_HYBRID_ERR_TENANT;
    }
    if (!tripi_hybrid_handle_valid(handle)) {
        hs_set_err(err, err_cap, "handle must be 1..64 chars of [A-Za-z0-9._:-]");
        return TRIPI_HYBRID_ERR_HANDLE;
    }

    TriPiHybridEnvelope env;
    TriPiHybridStatus st = tripi_hybrid_envelope_validate(body, body_len, route_family, policy,
                                                          &env, err, err_cap);
    if (st != TRIPI_HYBRID_OK) return st;

    char sha_hex[TRIPI_SHA256_HEX];
    tripi_sha256_bytes_hex(body, body_len, sha_hex);

    TriPiHybridEntry *evicted = NULL;

    pthread_mutex_lock(&cache->mu);
    if (cache->shutting_down) {
        pthread_mutex_unlock(&cache->mu);
        return TRIPI_HYBRID_ERR_NOT_CONFIGURED;
    }
    hs_sweep_expired_leases_locked(cache);

    TriPiHybridEntry *existing = hs_find(cache, tenant_id, handle);
    if (existing) {
        if (existing->len == body_len && memcmp(existing->blob, body, body_len) == 0) {
            if (acquire_lease) {
                if (renew_lease && existing->lease_count >= 1u) {
                    /* Idempotent lease renew: refresh TTL/LRU without incrementing lease_count. */
                    existing->lease_touched_ms = hs_now_ms();
                } else {
                    if (existing->lease_count == UINT32_MAX) {
                        pthread_mutex_unlock(&cache->mu);
                        hs_set_err(err, err_cap, "hybrid handle lease count overflow");
                        return TRIPI_HYBRID_ERR_FULL;
                    }
                    existing->lease_count      += 1u;
                    existing->lease_touched_ms  = hs_now_ms();
                    cache->total_leases        += 1u;
                }
            } else if (renew_lease && existing->lease_count >= 1u) {
                /* Renew TTL on already-leased resident entry without acquiring a new lease. */
                existing->lease_touched_ms = hs_now_ms();
            }
            existing->lru_seq = ++cache->lru_clock;
            cache->idempotent_reuses += 1u;
            if (out_reused) *out_reused = true;
            hs_fill_info_locked(cache, existing, out_info);
            pthread_mutex_unlock(&cache->mu);
            return TRIPI_HYBRID_OK; /* idempotent re-put (with optional lease attach/renew) */
        }
        pthread_mutex_unlock(&cache->mu);
        hs_set_err(err, err_cap, "handle already bound to different page bytes");
        return TRIPI_HYBRID_ERR_CONFLICT;
    }

    /* Pre-check hard ceilings (overflow-safe) before allocating or evicting anything. */
    if (cache->max_entries == 0u || body_len > cache->max_bytes ||
        (cache->max_bytes_per_tenant > 0u && body_len > cache->max_bytes_per_tenant)) {
        pthread_mutex_unlock(&cache->mu);
        hs_set_err(err, err_cap, "hybrid page exceeds cache or per-tenant byte cap");
        return TRIPI_HYBRID_ERR_FULL;
    }

    size_t te = 0u, tb = 0u, t_ret_b = 0u, t_ev_e = 0u, t_ev_b = 0u;
    hs_count_tenant_locked(cache, tenant_id, &te, &tb, &t_ret_b, &t_ev_e, &t_ev_b);

    bool need_t_evict = (cache->max_entries_per_tenant > 0u && te >= cache->max_entries_per_tenant) ||
                        hs_exceeds_byte_cap2(tb, t_ret_b, body_len, cache->max_bytes_per_tenant);
    bool need_g_evict = (cache->entries >= cache->max_entries) ||
                        hs_exceeds_byte_cap2(cache->bytes, cache->retired_bytes, body_len, cache->max_bytes);

    if (need_t_evict || need_g_evict) {
        if (!allow_lru_evict) {
            pthread_mutex_unlock(&cache->mu);
            hs_set_err(err, err_cap, "hybrid cache byte or entry cap reached");
            return TRIPI_HYBRID_ERR_FULL;
        }
        /* All-or-nothing feasibility check: NEVER disturb existing entries unless evicting
         * unleased/unreferenced entries is guaranteed to make room (retired_bytes remain pinned
         * until in-flight refs release and cannot be evicted)! */
        if (cache->max_entries_per_tenant > 0u &&
            (te - t_ev_e) + 1u > cache->max_entries_per_tenant) {
            pthread_mutex_unlock(&cache->mu);
            hs_set_err(err, err_cap, "per-tenant hybrid entry cap reached (all entries leased/active)");
            return TRIPI_HYBRID_ERR_FULL;
        }
        if (hs_exceeds_byte_cap2(tb - t_ev_b, t_ret_b, body_len, cache->max_bytes_per_tenant)) {
            pthread_mutex_unlock(&cache->mu);
            hs_set_err(err, err_cap, "per-tenant hybrid byte cap reached (entries leased/active/retired)");
            return TRIPI_HYBRID_ERR_FULL;
        }
        size_t g_ev_e = 0u, g_ev_b = 0u;
        for (const TriPiHybridEntry *it = cache->head; it; it = it->next) {
            if (it->lease_count == 0u && it->refcount == 0) {
                g_ev_e += 1u;
                g_ev_b += it->len;
            }
        }
        if ((cache->entries - g_ev_e) + 1u > cache->max_entries ||
            hs_exceeds_byte_cap2(cache->bytes - g_ev_b, cache->retired_bytes, body_len, cache->max_bytes)) {
            pthread_mutex_unlock(&cache->mu);
            hs_set_err(err, err_cap, "hybrid cache byte or entry cap reached (entries leased/active/retired)");
            return TRIPI_HYBRID_ERR_FULL;
        }
    }

    /* Allocate BEFORE evicting anything so OOM leaves existing cache entries untouched. */
    TriPiHybridEntry *e = (TriPiHybridEntry *)calloc(1u, sizeof(*e));
    uint8_t *copy = (uint8_t *)malloc(body_len > 0u ? body_len : 1u);
    if (!e || !copy) {
        free(e);
        free(copy);
        pthread_mutex_unlock(&cache->mu);
        hs_set_err(err, err_cap, "out of memory storing hybrid page");
        return TRIPI_HYBRID_ERR_OOM;
    }
    memcpy(copy, body, body_len);

    if (need_t_evict || need_g_evict) {
        /* 1. Satisfy per-tenant caps first by evicting ONLY this tenant's own unleased LRU entries. */
        while ((cache->max_entries_per_tenant > 0u && te >= cache->max_entries_per_tenant) ||
               hs_exceeds_byte_cap2(tb, t_ret_b, body_len, cache->max_bytes_per_tenant)) {
            size_t before_b = cache->bytes;
            if (!hs_evict_one_lru_locked(cache, tenant_id, &evicted)) break;
            te -= 1u;
            tb -= (before_b - cache->bytes);
        }
        /* 2a. When acquiring a lease, evict requesting tenant's OWN unleased entries
         *     first before considering cross-tenant unleased eviction. */
        if (acquire_lease) {
            while (cache->entries >= cache->max_entries ||
                   hs_exceeds_byte_cap2(cache->bytes, cache->retired_bytes, body_len, cache->max_bytes)) {
                size_t before_b = cache->bytes;
                if (!hs_evict_one_lru_locked(cache, tenant_id, &evicted)) break;
                te -= 1u;
                tb -= (before_b - cache->bytes);
            }
        }
        /* 2b. Satisfy remaining global cap pressure via global LRU unleased eviction. */
        while (cache->entries >= cache->max_entries ||
               hs_exceeds_byte_cap2(cache->bytes, cache->retired_bytes, body_len, cache->max_bytes)) {
            if (!hs_evict_one_lru_locked(cache, NULL, &evicted)) break;
        }
        if (cache->entries >= cache->max_entries ||
            hs_exceeds_byte_cap2(cache->bytes, cache->retired_bytes, body_len, cache->max_bytes) ||
            (cache->max_entries_per_tenant > 0u && te >= cache->max_entries_per_tenant) ||
            hs_exceeds_byte_cap2(tb, t_ret_b, body_len, cache->max_bytes_per_tenant)) {
            free(e);
            free(copy);
            pthread_mutex_unlock(&cache->mu);
            hs_free_entry_list(evicted);
            hs_set_err(err, err_cap, "hybrid cache byte or entry cap reached");
            return TRIPI_HYBRID_ERR_FULL;
        }
    }

    snprintf(e->tenant_id, sizeof(e->tenant_id), "%s", tenant_id);
    snprintf(e->handle, sizeof(e->handle), "%s", handle);
    snprintf(e->sha256_hex, sizeof(e->sha256_hex), "%s", sha_hex);
    e->blob             = copy;
    e->len              = body_len;
    e->n_pos            = env.n_pos;
    e->tmax             = env.tmax;
    e->version          = env.version;
    e->family           = env.family;
    e->env              = env;
    e->generation       = ++cache->generation;
    e->lru_seq          = ++cache->lru_clock;
    e->lease_count      = acquire_lease ? 1u : 0u;
    e->lease_touched_ms = acquire_lease ? hs_now_ms() : 0u;
    e->in_cache         = true;
    e->next             = cache->head;
    cache->head         = e;
    cache->entries     += 1u;
    cache->bytes       += body_len;
    if (acquire_lease) cache->total_leases += 1u;

    hs_fill_info_locked(cache, e, out_info);
    pthread_mutex_unlock(&cache->mu);

    hs_free_entry_list(evicted);
    return TRIPI_HYBRID_OK;
}

TriPiHybridStatus tripi_hybrid_cache_put_ex(TriPiHybridCache *cache,
                                            const char *tenant_id,
                                            const char *handle,
                                            const uint8_t *body,
                                            size_t body_len,
                                            TriPiHybridFamily route_family,
                                            const TriPiHybridFingerprintPolicy *policy,
                                            bool acquire_lease,
                                            bool allow_lru_evict,
                                            TriPiHybridPageInfo *out_info,
                                            bool *out_reused,
                                            char *err,
                                            size_t err_cap) {
    return hs_cache_put_core(cache, tenant_id, handle, body, body_len, route_family, policy,
                             acquire_lease, false, allow_lru_evict, out_info, out_reused, err, err_cap);
}

TriPiHybridStatus tripi_hybrid_cache_put_renew(TriPiHybridCache *cache,
                                               const char *tenant_id,
                                               const char *handle,
                                               const uint8_t *body,
                                               size_t body_len,
                                               TriPiHybridFamily route_family,
                                               const TriPiHybridFingerprintPolicy *policy,
                                               bool acquire_lease,
                                               bool allow_lru_evict,
                                               TriPiHybridPageInfo *out_info,
                                               bool *out_reused,
                                               char *err,
                                               size_t err_cap) {
    return hs_cache_put_core(cache, tenant_id, handle, body, body_len, route_family, policy,
                             acquire_lease, true, allow_lru_evict, out_info, out_reused, err, err_cap);
}

TriPiHybridStatus tripi_hybrid_cache_put(TriPiHybridCache *cache,
                                         const char *tenant_id,
                                         const char *handle,
                                         const uint8_t *body,
                                         size_t body_len,
                                         TriPiHybridFamily route_family,
                                         const TriPiHybridFingerprintPolicy *policy,
                                         TriPiHybridPageInfo *out_info,
                                         char *err,
                                         size_t err_cap) {
    return tripi_hybrid_cache_put_ex(cache, tenant_id, handle, body, body_len,
                                     route_family, policy, false, false,
                                     out_info, NULL, err, err_cap);
}

static TriPiHybridStatus hs_lease_touch_core(TriPiHybridCache *cache,
                                             const char *tenant_id,
                                             const char *handle,
                                             TriPiHybridFamily route_family,
                                             const TriPiHybridFingerprintPolicy *policy,
                                             bool idempotent_renew,
                                             TriPiHybridPageInfo *out_info,
                                             char *err,
                                             size_t err_cap) {
    if (!cache) {
        hs_set_err(err, err_cap, "hybrid cache is not initialized");
        return TRIPI_HYBRID_ERR_INVALID;
    }
    if (!tripi_hybrid_tenant_valid(tenant_id)) {
        hs_set_err(err, err_cap, "X-Tenant-Id is required and must be a bounded printable id");
        return TRIPI_HYBRID_ERR_TENANT;
    }
    if (!tripi_hybrid_handle_valid(handle)) {
        hs_set_err(err, err_cap, "handle must be 1..64 chars of [A-Za-z0-9._:-]");
        return TRIPI_HYBRID_ERR_HANDLE;
    }
    if (!policy || !policy->model_fingerprint_hex || !policy->model_fingerprint_hex[0] ||
        !policy->tokenizer_fingerprint_hex || !policy->tokenizer_fingerprint_hex[0]) {
        hs_set_err(err, err_cap, "model and tokenizer fingerprints are not configured");
        return TRIPI_HYBRID_ERR_NOT_CONFIGURED;
    }

    uint8_t want_model[TRIPI_SHA256_BYTES];
    uint8_t want_tok[TRIPI_SHA256_BYTES];
    uint8_t want_adapter[TRIPI_SHA256_BYTES];
    if (hs_hex_to_bytes32(policy->model_fingerprint_hex, want_model) != 0 ||
        hs_hex_to_bytes32(policy->tokenizer_fingerprint_hex, want_tok) != 0) {
        hs_set_err(err, err_cap, "configured fingerprint is not a 64-hex SHA-256");
        return TRIPI_HYBRID_ERR_NOT_CONFIGURED;
    }
    if (policy->adapter_fingerprint_hex && policy->adapter_fingerprint_hex[0]) {
        if (hs_hex_to_bytes32(policy->adapter_fingerprint_hex, want_adapter) != 0) {
            hs_set_err(err, err_cap, "configured adapter fingerprint is not a 64-hex SHA-256");
            return TRIPI_HYBRID_ERR_NOT_CONFIGURED;
        }
    } else {
        memset(want_adapter, 0, sizeof(want_adapter));
    }

    pthread_mutex_lock(&cache->mu);
    if (cache->shutting_down) {
        pthread_mutex_unlock(&cache->mu);
        return TRIPI_HYBRID_ERR_NOT_CONFIGURED;
    }
    hs_sweep_expired_leases_locked(cache);
    TriPiHybridEntry *e = hs_find(cache, tenant_id, handle);
    if (!e) {
        cache->misses += 1u;
        pthread_mutex_unlock(&cache->mu);
        hs_set_err(err, err_cap, "hybrid-state page handle not resident for tenant");
        return TRIPI_HYBRID_ERR_NOT_FOUND;
    }
    if (e->family != route_family) {
        pthread_mutex_unlock(&cache->mu);
        hs_set_err(err, err_cap, "resident page family does not match the requested route");
        return TRIPI_HYBRID_ERR_CROSS_FAMILY;
    }
    if (!tripi_hybrid_ct_eq32(want_model, e->env.model_fingerprint) ||
        !tripi_hybrid_ct_eq32(want_tok, e->env.tokenizer_fingerprint) ||
        !tripi_hybrid_ct_eq32(want_adapter, e->env.adapter_fingerprint)) {
        pthread_mutex_unlock(&cache->mu);
        hs_set_err(err, err_cap, "resident page fingerprint does not match the served model/adapter");
        return TRIPI_HYBRID_ERR_FINGERPRINT;
    }
    if (idempotent_renew && e->lease_count >= 1u) {
        /* Idempotent renewal: refresh TTL + LRU without incrementing lease_count. */
        e->lease_touched_ms = hs_now_ms();
    } else {
        if (e->lease_count == UINT32_MAX) {
            pthread_mutex_unlock(&cache->mu);
            hs_set_err(err, err_cap, "hybrid handle lease count overflow");
            return TRIPI_HYBRID_ERR_FULL;
        }
        e->lease_count      += 1u;
        e->lease_touched_ms  = hs_now_ms();
        cache->total_leases += 1u;
    }
    e->lru_seq               = ++cache->lru_clock;
    cache->hits             += 1u;
    cache->idempotent_reuses += 1u;
    hs_fill_info_locked(cache, e, out_info);
    pthread_mutex_unlock(&cache->mu);
    return TRIPI_HYBRID_OK;
}

TriPiHybridStatus tripi_hybrid_cache_lease_acquire(TriPiHybridCache *cache,
                                                   const char *tenant_id,
                                                   const char *handle,
                                                   TriPiHybridFamily route_family,
                                                   const TriPiHybridFingerprintPolicy *policy,
                                                   TriPiHybridPageInfo *out_info,
                                                   char *err,
                                                   size_t err_cap) {
    return hs_lease_touch_core(cache, tenant_id, handle, route_family, policy,
                               false, out_info, err, err_cap);
}

TriPiHybridStatus tripi_hybrid_cache_lease_renew(TriPiHybridCache *cache,
                                                 const char *tenant_id,
                                                 const char *handle,
                                                 TriPiHybridFamily route_family,
                                                 const TriPiHybridFingerprintPolicy *policy,
                                                 TriPiHybridPageInfo *out_info,
                                                 char *err,
                                                 size_t err_cap) {
    return hs_lease_touch_core(cache, tenant_id, handle, route_family, policy,
                               true, out_info, err, err_cap);
}

bool tripi_hybrid_cache_get(TriPiHybridCache *cache,
                            const char *tenant_id,
                            const char *handle,
                            TriPiHybridPageInfo *out_info) {
    return tripi_hybrid_cache_get_envelope(cache, tenant_id, handle, out_info, NULL);
}

bool tripi_hybrid_cache_get_envelope(TriPiHybridCache *cache,
                                     const char *tenant_id,
                                     const char *handle,
                                     TriPiHybridPageInfo *out_info,
                                     TriPiHybridEnvelope *out_env) {
    if (!cache || !tripi_hybrid_tenant_valid(tenant_id) || !tripi_hybrid_handle_valid(handle)) {
        return false;
    }
    pthread_mutex_lock(&cache->mu);
    if (cache->shutting_down) {
        pthread_mutex_unlock(&cache->mu);
        return false;
    }
    hs_sweep_expired_leases_locked(cache);
    TriPiHybridEntry *e = hs_find(cache, tenant_id, handle);
    bool found = (e != NULL);
    if (found) {
        e->lru_seq = ++cache->lru_clock;
        cache->hits += 1u;
        hs_fill_info_locked(cache, e, out_info);
        if (out_env) *out_env = e->env;
    } else {
        cache->misses += 1u;
    }
    pthread_mutex_unlock(&cache->mu);
    return found;
}

TriPiHybridPageRef *tripi_hybrid_cache_acquire(TriPiHybridCache *cache,
                                               const char *tenant_id,
                                               const char *handle,
                                               TriPiHybridPageInfo *out_info,
                                               TriPiHybridEnvelope *out_env) {
    if (!cache || !tripi_hybrid_tenant_valid(tenant_id) || !tripi_hybrid_handle_valid(handle)) {
        return NULL;
    }
    pthread_mutex_lock(&cache->mu);
    if (cache->shutting_down) {
        pthread_mutex_unlock(&cache->mu);
        return NULL;
    }
    hs_sweep_expired_leases_locked(cache);
    TriPiHybridEntry *e = hs_find(cache, tenant_id, handle);
    if (!e || e->refcount == INT32_MAX) {
        cache->misses += 1u;
        pthread_mutex_unlock(&cache->mu);
        return NULL;
    }
    e->refcount        += 1;
    e->lru_seq          = ++cache->lru_clock;
    cache->active_refs += 1u;
    cache->hits        += 1u;
    hs_fill_info_locked(cache, e, out_info);
    if (out_env) *out_env = e->env;
    pthread_mutex_unlock(&cache->mu);
    return e;
}

void tripi_hybrid_cache_release(TriPiHybridCache *cache, TriPiHybridPageRef *ref) {
    if (!cache || !ref) return;
    bool free_ref = false;
    bool destroy_cache = false;

    pthread_mutex_lock(&cache->mu);
    if (ref->refcount > 0) ref->refcount -= 1;
    if (cache->active_refs > 0u) cache->active_refs -= 1u;
    if (ref->refcount == 0 && !ref->in_cache) {
        TriPiHybridEntry **pp = &cache->retired_head;
        while (*pp) {
            if (*pp == ref) {
                *pp = ref->retired_next;
                ref->retired_next = NULL;
                break;
            }
            pp = &(*pp)->retired_next;
        }
        if (cache->retired_entries > 0u) cache->retired_entries -= 1u;
        if (cache->retired_bytes >= ref->len) cache->retired_bytes -= ref->len;
        free_ref = true;
    }
    if (cache->shutting_down && cache->active_refs == 0u) {
        destroy_cache = true;
    }
    pthread_mutex_unlock(&cache->mu);

    if (free_ref) {
        free(ref->blob);
        free(ref);
    }
    if (destroy_cache) {
        hs_free_tenant_gens(cache->tenant_gens);
        cache->tenant_gens = NULL;
        pthread_mutex_destroy(&cache->mu);
        free(cache);
    }
}

void tripi_hybrid_cache_release_cb(void *ctx, void *ref) {
    tripi_hybrid_cache_release((TriPiHybridCache *)ctx, (TriPiHybridPageRef *)ref);
}

const uint8_t *tripi_hybrid_ref_blob(const TriPiHybridPageRef *ref) {
    return ref ? ref->blob : NULL;
}

size_t tripi_hybrid_ref_len(const TriPiHybridPageRef *ref) {
    return ref ? ref->len : 0u;
}

uint64_t tripi_hybrid_ref_generation(const TriPiHybridPageRef *ref) {
    return ref ? ref->generation : 0u;
}

bool tripi_hybrid_ref_is_revoked(TriPiHybridCache *cache, const TriPiHybridPageRef *ref) {
    if (!cache || !ref) return true;
    pthread_mutex_lock(&cache->mu);
    bool rev = ref->revoked || !ref->in_cache;
    pthread_mutex_unlock(&cache->mu);
    return rev;
}

static TriPiHybridStatus hs_release_or_delete_core(TriPiHybridCache *cache,
                                                   const char *tenant_id,
                                                   const char *handle,
                                                   bool check_family,
                                                   TriPiHybridFamily expected_family,
                                                   bool force_revoke,
                                                   TriPiHybridDeleteResult *out_res) {
    if (out_res) memset(out_res, 0, sizeof(*out_res));
    if (!cache) return TRIPI_HYBRID_ERR_INVALID;
    if (!tripi_hybrid_tenant_valid(tenant_id)) return TRIPI_HYBRID_ERR_TENANT;
    if (!tripi_hybrid_handle_valid(handle)) return TRIPI_HYBRID_ERR_HANDLE;
    if (check_family &&
        expected_family != TRIPI_HYBRID_FAMILY_CASCADE &&
        expected_family != TRIPI_HYBRID_FAMILY_QWEN4) {
        return TRIPI_HYBRID_ERR_INVALID;
    }

    TriPiHybridEntry *to_free = NULL;
    TriPiHybridStatus st = TRIPI_HYBRID_ERR_NOT_FOUND;

    pthread_mutex_lock(&cache->mu);
    if (cache->shutting_down) {
        pthread_mutex_unlock(&cache->mu);
        return TRIPI_HYBRID_ERR_NOT_CONFIGURED;
    }
    hs_sweep_expired_leases_locked(cache);

    TriPiHybridEntry **pp = &cache->head;
    while (*pp) {
        TriPiHybridEntry *e = *pp;
        if (strcmp(e->tenant_id, tenant_id) == 0 && strcmp(e->handle, handle) == 0) {
            if (out_res) {
                out_res->found      = true;
                out_res->generation = e->generation;
            }
            if (check_family && e->family != expected_family) {
                if (out_res) {
                    out_res->deleted          = false;
                    out_res->deferred_free    = false;
                    out_res->remaining_leases = e->lease_count;
                    out_res->revocation_gen   = cache->revocation_gen;
                }
                pthread_mutex_unlock(&cache->mu);
                return TRIPI_HYBRID_ERR_CROSS_FAMILY;
            }
            if (!force_revoke && e->lease_count > 1u) {
                e->lease_count -= 1u;
                if (cache->total_leases > 0u) cache->total_leases -= 1u;
                if (out_res) {
                    out_res->deleted          = false;
                    out_res->deferred_free    = false;
                    out_res->remaining_leases = e->lease_count;
                    out_res->revocation_gen   = cache->revocation_gen;
                }
                pthread_mutex_unlock(&cache->mu);
                return TRIPI_HYBRID_OK;
            }
            if (e->lease_count > 0u) {
                if (cache->total_leases >= e->lease_count) cache->total_leases -= e->lease_count;
                else                                       cache->total_leases = 0u;
                e->lease_count      = 0u;
                e->lease_touched_ms = 0u;
            }
            *pp = e->next;
            e->next = NULL;
            cache->entries -= 1u;
            cache->bytes   -= e->len;
            e->in_cache     = false;
            e->revoked      = true;
            e->revoked_gen  = ++cache->revocation_gen;
            cache->revocations += 1u;
            hs_set_tenant_rev_gen_locked(cache, e->tenant_id, e->revoked_gen);

            bool deferred = (e->refcount > 0);
            if (deferred) {
                e->retired_next        = cache->retired_head;
                cache->retired_head    = e;
                cache->retired_entries += 1u;
                cache->retired_bytes   += e->len;
            } else {
                to_free = e;
            }
            if (out_res) {
                out_res->deleted          = true;
                out_res->deferred_free    = deferred;
                out_res->remaining_leases = 0u;
                out_res->revocation_gen   = cache->revocation_gen;
            }
            st = TRIPI_HYBRID_OK;
            break;
        }
        pp = &e->next;
    }
    if (st == TRIPI_HYBRID_ERR_NOT_FOUND && out_res) {
        out_res->revocation_gen = cache->revocation_gen;
    }
    pthread_mutex_unlock(&cache->mu);

    if (to_free) {
        free(to_free->blob);
        free(to_free);
    }
    return st;
}

bool tripi_hybrid_cache_release_or_delete(TriPiHybridCache *cache,
                                          const char *tenant_id,
                                          const char *handle,
                                          bool force_revoke,
                                          TriPiHybridDeleteResult *out_res) {
    TriPiHybridDeleteResult local_res;
    TriPiHybridStatus st = hs_release_or_delete_core(
        cache, tenant_id, handle, false, TRIPI_HYBRID_FAMILY_CASCADE, force_revoke, &local_res);
    if (out_res) *out_res = local_res;
    return (st == TRIPI_HYBRID_OK && local_res.deleted);
}

TriPiHybridStatus tripi_hybrid_cache_release_or_delete_family(TriPiHybridCache *cache,
                                                              const char *tenant_id,
                                                              const char *handle,
                                                              TriPiHybridFamily expected_family,
                                                              bool force_revoke,
                                                              TriPiHybridDeleteResult *out_res) {
    return hs_release_or_delete_core(
        cache, tenant_id, handle, true, expected_family, force_revoke, out_res);
}

bool tripi_hybrid_cache_revoke(TriPiHybridCache *cache,
                               const char *tenant_id,
                               const char *handle,
                               TriPiHybridDeleteResult *out_res) {
    return tripi_hybrid_cache_release_or_delete(cache, tenant_id, handle, true, out_res);
}

static size_t hs_revoke_matching(TriPiHybridCache *cache,
                                 const char *tenant_opt,
                                 uint64_t *out_revocation_gen) {
    if (out_revocation_gen) *out_revocation_gen = 0u;
    if (!cache) return 0u;
    if (tenant_opt && !tripi_hybrid_tenant_valid(tenant_opt)) return 0u;

    TriPiHybridEntry *free_list = NULL;
    size_t count = 0u;

    pthread_mutex_lock(&cache->mu);
    if (cache->shutting_down) {
        pthread_mutex_unlock(&cache->mu);
        return 0u;
    }
    uint64_t batch_gen = 0u;
    TriPiHybridEntry **pp = &cache->head;
    while (*pp) {
        TriPiHybridEntry *e = *pp;
        if (tenant_opt && strcmp(e->tenant_id, tenant_opt) != 0) {
            pp = &e->next;
            continue;
        }
        *pp = e->next;
        e->next = NULL;
        cache->entries -= 1u;
        cache->bytes   -= e->len;
        if (e->lease_count > 0u) {
            if (cache->total_leases >= e->lease_count) cache->total_leases -= e->lease_count;
            else                                       cache->total_leases = 0u;
            e->lease_count = 0u;
        }
        if (batch_gen == 0u) batch_gen = ++cache->revocation_gen;
        e->in_cache    = false;
        e->revoked     = true;
        e->revoked_gen = batch_gen;
        cache->revocations += 1u;
        hs_set_tenant_rev_gen_locked(cache, e->tenant_id, batch_gen);
        if (e->refcount > 0) {
            e->retired_next        = cache->retired_head;
            cache->retired_head    = e;
            cache->retired_entries += 1u;
            cache->retired_bytes   += e->len;
        } else {
            e->next   = free_list;
            free_list = e;
        }
        count += 1u;
    }
    if (out_revocation_gen) *out_revocation_gen = cache->revocation_gen;
    pthread_mutex_unlock(&cache->mu);

    hs_free_entry_list(free_list);
    return count;
}

size_t tripi_hybrid_cache_revoke_tenant(TriPiHybridCache *cache,
                                        const char *tenant_id,
                                        uint64_t *out_revocation_gen) {
    if (!tenant_id) return 0u;
    return hs_revoke_matching(cache, tenant_id, out_revocation_gen);
}

size_t tripi_hybrid_cache_revoke_all(TriPiHybridCache *cache,
                                     uint64_t *out_revocation_gen) {
    return hs_revoke_matching(cache, NULL, out_revocation_gen);
}

bool tripi_hybrid_cache_delete(TriPiHybridCache *cache, const char *tenant_id, const char *handle) {
    return tripi_hybrid_cache_release_or_delete(cache, tenant_id, handle, false, NULL);
}

size_t tripi_hybrid_cache_entries(TriPiHybridCache *cache) {
    if (!cache) return 0u;
    pthread_mutex_lock(&cache->mu);
    size_t n = cache->entries;
    pthread_mutex_unlock(&cache->mu);
    return n;
}

size_t tripi_hybrid_cache_bytes(TriPiHybridCache *cache) {
    if (!cache) return 0u;
    pthread_mutex_lock(&cache->mu);
    size_t n = cache->bytes;
    pthread_mutex_unlock(&cache->mu);
    return n;
}

size_t tripi_hybrid_cache_max_bytes(TriPiHybridCache *cache) {
    if (!cache) return 0u;
    pthread_mutex_lock(&cache->mu);
    size_t n = cache->max_bytes;
    pthread_mutex_unlock(&cache->mu);
    return n;
}

size_t tripi_hybrid_cache_active_refs(TriPiHybridCache *cache) {
    if (!cache) return 0u;
    pthread_mutex_lock(&cache->mu);
    size_t n = cache->active_refs;
    pthread_mutex_unlock(&cache->mu);
    return n;
}

uint64_t tripi_hybrid_cache_revocation_gen(TriPiHybridCache *cache) {
    if (!cache) return 0u;
    pthread_mutex_lock(&cache->mu);
    uint64_t g = cache->revocation_gen;
    pthread_mutex_unlock(&cache->mu);
    return g;
}

void tripi_hybrid_cache_stats(TriPiHybridCache *cache, TriPiHybridCacheStats *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!cache) return;
    pthread_mutex_lock(&cache->mu);
    hs_sweep_expired_leases_locked(cache);
    out->entries           = cache->entries;
    out->bytes             = cache->bytes;
    out->max_bytes         = cache->max_bytes;
    out->max_entries       = cache->max_entries;
    out->active_refs       = cache->active_refs;
    out->retired_entries   = cache->retired_entries;
    out->retired_bytes     = cache->retired_bytes;
    out->total_leases      = cache->total_leases;
    out->generation        = cache->generation;
    out->revocation_gen    = cache->revocation_gen;
    out->hits              = cache->hits;
    out->misses            = cache->misses;
    out->idempotent_reuses = cache->idempotent_reuses;
    out->evictions         = cache->evictions;
    out->revocations       = cache->revocations;
    pthread_mutex_unlock(&cache->mu);
}

bool tripi_hybrid_cache_tenant_stats(TriPiHybridCache *cache,
                                     const char *tenant_id,
                                     TriPiHybridTenantStats *out) {
    if (out) memset(out, 0, sizeof(*out));
    if (!cache || !out || !tripi_hybrid_tenant_valid(tenant_id)) return false;
    pthread_mutex_lock(&cache->mu);
    hs_sweep_expired_leases_locked(cache);
    for (const TriPiHybridEntry *e = cache->head; e; e = e->next) {
        if (strcmp(e->tenant_id, tenant_id) != 0) continue;
        out->entries       += 1u;
        out->bytes         += e->len;
        out->active_leases += (uint64_t)e->lease_count;
        if (e->refcount > 0) out->active_refs += (uint64_t)e->refcount;
    }
    for (const TriPiHybridEntry *e = cache->retired_head; e; e = e->retired_next) {
        if (strcmp(e->tenant_id, tenant_id) != 0) continue;
        if (e->refcount > 0) out->active_refs += (uint64_t)e->refcount;
    }
    out->revocation_gen = hs_get_tenant_rev_gen_locked(cache, tenant_id);
    pthread_mutex_unlock(&cache->mu);
    return true;
}

size_t tripi_hybrid_route_max_body(size_t cache_max_bytes) {
    size_t max_blob = (size_t)TRIPI_HYBRID_MAX_PAGE_BYTES;
    (void)tripi_hybrid_resolve_max_blob_bytes(&max_blob, NULL, 0u);
    size_t cap = (cache_max_bytes > 0u) ? cache_max_bytes : (size_t)TRIPI_HYBRID_CACHE_DEFAULT_MAX_BYTES;
    if (cap > max_blob) cap = max_blob;
    return cap;
}

/* ============================================================================
 * Capture-side prefix split helpers (pure; no tokenizer or engine dependency).
 * ============================================================================ */

int tripi_hybrid_locate_unique(const char *hay, size_t hay_len,
                               const char *needle, size_t needle_len,
                               size_t *out_end) {
    if (out_end) *out_end = 0u;
    if (!hay || !needle || needle_len == 0u || hay_len < needle_len) return -1;

    size_t found = 0u;
    size_t end   = 0u;
    for (size_t i = 0u; i + needle_len <= hay_len; i++) {
        if (memcmp(hay + i, needle, needle_len) != 0) continue;
        found++;
        end = i + needle_len;
        if (found > 1u) return -1; /* ambiguous: fail closed */
    }
    if (found != 1u) return -1;
    if (out_end) *out_end = end;
    return 0;
}

void tripi_hybrid_prefix_token_sha256(const int32_t *ids, uint32_t n,
                                      uint8_t out[TRIPI_SHA256_BYTES]) {
    TriPiSha256 ctx;
    tripi_sha256_init(&ctx);
#if defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__) && (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
    if (n > 0u) {
        tripi_sha256_update(&ctx, ids, (size_t)n * 4u);
    }
#else
    uint8_t chunk[256];
    uint32_t i = 0u;
    while (i < n) {
        uint32_t take = n - i;
        if (take > 64u) take = 64u;
        for (uint32_t k = 0u; k < take; k++) {
            uint32_t v = (uint32_t)ids[i + k];
            chunk[k * 4u + 0u] = (uint8_t)(v & 0xFFu);
            chunk[k * 4u + 1u] = (uint8_t)((v >> 8) & 0xFFu);
            chunk[k * 4u + 2u] = (uint8_t)((v >> 16) & 0xFFu);
            chunk[k * 4u + 3u] = (uint8_t)((v >> 24) & 0xFFu);
        }
        tripi_sha256_update(&ctx, chunk, (size_t)take * 4u);
        i += take;
    }
#endif
    tripi_sha256_final(&ctx, out);
}

static int hs_split_prefix_core(const int32_t *ids, int32_t n_ids,
                                 const TriPiHybridTokenDecoder *dec,
                                 const char *needle, size_t needle_len,
                                 const char *rendered, size_t rendered_len,
                                 size_t target_end,
                                 uint32_t *out_n_pos,
                                 uint8_t out_prefix_sha[TRIPI_SHA256_BYTES]) {
    if (out_n_pos) *out_n_pos = 0u;
    if (!ids || n_ids <= 0 || !dec || !dec->decode_one || !needle || needle_len == 0u) return -1;
    if (target_end == 0u || target_end < needle_len) return -1;
    if (rendered && rendered_len < target_end) return -1;

    uint8_t *acc = (uint8_t *)malloc(target_end);
    if (!acc) return -1;

    size_t   filled = 0u;
    uint32_t n_pos  = 0u;
    int      rc     = -1;

    for (int32_t i = 0; i < n_ids; i++) {
        const char *bytes = NULL;
        size_t      blen  = 0u;
        if (dec->decode_one(dec->user, ids[i], &bytes, &blen) != 0) goto done;
        if (blen > target_end - filled) goto done; /* mid-token split: fail closed */
        if (blen > 0u) {
            if (!bytes) goto done;
            memcpy(acc + filled, bytes, blen);
            filled += blen;
        }
        if (filled == target_end) {
            n_pos = (uint32_t)(i + 1);
            break;
        }
    }

    if (filled != target_end) goto done; /* prefix never reached the boundary */
    if (memcmp(acc + (target_end - needle_len), needle, needle_len) != 0) goto done;
    /* Rendered prefix bytes must equal the decoded prefix bytes byte-for-byte. */
    if (rendered && memcmp(acc, rendered, target_end) != 0) goto done;

    if (out_prefix_sha) tripi_hybrid_prefix_token_sha256(ids, n_pos, out_prefix_sha);
    if (out_n_pos) *out_n_pos = n_pos;
    rc = 0;

done:
    free(acc);
    return rc;
}

int tripi_hybrid_split_prefix(const int32_t *ids, int32_t n_ids,
                              const TriPiHybridTokenDecoder *dec,
                              const char *needle, size_t needle_len,
                              size_t target_end,
                              uint32_t *out_n_pos,
                              uint8_t out_prefix_sha[TRIPI_SHA256_BYTES]) {
    return hs_split_prefix_core(ids, n_ids, dec, needle, needle_len,
                                NULL, 0u, target_end, out_n_pos, out_prefix_sha);
}

int tripi_hybrid_split_prefix_rendered(const int32_t *ids, int32_t n_ids,
                                       const TriPiHybridTokenDecoder *dec,
                                       const char *needle, size_t needle_len,
                                       const char *rendered, size_t rendered_len,
                                       size_t target_end,
                                       uint32_t *out_n_pos,
                                       uint8_t out_prefix_sha[TRIPI_SHA256_BYTES]) {
    if (!rendered) return -1;
    return hs_split_prefix_core(ids, n_ids, dec, needle, needle_len,
                                rendered, rendered_len, target_end, out_n_pos, out_prefix_sha);
}

int tripi_hybrid_separator_unique(const char *hay, size_t hay_len,
                                  const char *sep, size_t sep_len,
                                  size_t expect_end) {
    size_t end = 0u;
    if (tripi_hybrid_locate_unique(hay, hay_len, sep, sep_len, &end) != 0) return -1;
    if (end != expect_end) return -1; /* the only occurrence is not the split boundary */
    return 0;
}

int tripi_hybrid_budget_fits(int64_t n_prompt, int64_t generation_budget, int64_t tmax) {
    if (n_prompt < 0 || generation_budget < 0 || tmax <= 0) return -1;
    if (generation_budget > INT64_MAX - n_prompt) return -1; /* overflow: fail closed */
    if (n_prompt + generation_budget > tmax) return -1;
    return 0;
}

bool tripi_hybrid_fp_from_hex(const char *hex, uint8_t out[TRIPI_SHA256_BYTES]) {
    if (!out) return false;
    if (!tripi_hybrid_sha256_hex_valid(hex)) return false;
    for (size_t i = 0u; i < TRIPI_SHA256_BYTES; i++) {
        int hi = hs_hexval(hex[2u * i]);
        int lo = hs_hexval(hex[2u * i + 1u]);
        if (hi < 0 || lo < 0) return false;
        out[i] = (uint8_t)((hi << 4) | lo);
    }
    return true;
}

bool tripi_hybrid_cache_copy(TriPiHybridCache *cache,
                             const char *tenant_id,
                             const char *handle,
                             TriPiHybridPageInfo *out_info,
                             TriPiHybridEnvelope *out_env,
                             uint8_t **out_blob,
                             size_t *out_len) {
    if (out_blob) *out_blob = NULL;
    if (out_len) *out_len = 0u;
    if (!cache || !tripi_hybrid_tenant_valid(tenant_id) || !tripi_hybrid_handle_valid(handle)) {
        return false;
    }
    if (!out_blob && !out_env) return false;

    /* Fast path: caller only wants metadata/envelope (zero 67 MiB blob copy). */
    if (!out_blob) {
        return tripi_hybrid_cache_get_envelope(cache, tenant_id, handle, out_info, out_env);
    }

    uint8_t *copy = NULL;
    size_t   len  = 0u;
    bool     found = false;

    pthread_mutex_lock(&cache->mu);
    if (cache->shutting_down) {
        pthread_mutex_unlock(&cache->mu);
        return false;
    }
    hs_sweep_expired_leases_locked(cache);
    TriPiHybridEntry *e = hs_find(cache, tenant_id, handle);
    if (e) {
        found = true;
        copy = (uint8_t *)malloc(e->len > 0u ? e->len : 1u);
        if (copy) {
            memcpy(copy, e->blob, e->len);
            len = e->len;
            e->lru_seq = ++cache->lru_clock;
            cache->hits += 1u;
            if (out_info) hs_fill_info_locked(cache, e, out_info);
            if (out_env)  *out_env = e->env;
        }
    } else {
        cache->misses += 1u;
    }
    pthread_mutex_unlock(&cache->mu);

    if (!found || !copy) {
        free(copy);
        return false;
    }
    *out_blob = copy;
    if (out_len) *out_len = len;
    return true;
}
