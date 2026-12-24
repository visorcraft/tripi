#include "tripi_hybrid_cache.h"

#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
    if (body_len > (size_t)TRIPI_HYBRID_MAX_PAGE_BYTES) {
        hs_set_err(err, err_cap, "page exceeds the 256 MiB transport ceiling");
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

    if (env.version != TRIPI_HYBRID_VERSION_V1) {
        hs_set_err(err, err_cap, "unsupported envelope version");
        return TRIPI_HYBRID_ERR_INVALID;
    }
    if ((env.flags & TRIPI_HYBRID_FLAG_ENABLE_THINKING) != 0u) {
        hs_set_err(err, err_cap, "enable_thinking must be 0 on a hybrid-state page");
        return TRIPI_HYBRID_ERR_INVALID;
    }
    if (env.flags != 0u) {
        hs_set_err(err, err_cap, "reserved envelope flag bits must be zero");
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
    if (declared > (uint64_t)TRIPI_HYBRID_MAX_PAGE_BYTES) {
        hs_set_err(err, err_cap, "declared page length exceeds the 256 MiB transport ceiling");
        return TRIPI_HYBRID_ERR_INVALID;
    }
    if (env.n_pos > env.tmax) {
        hs_set_err(err, err_cap, "n_pos exceeds tmax");
        return TRIPI_HYBRID_ERR_INVALID;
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
    if (memcmp(want_model, env.model_fingerprint, TRIPI_SHA256_BYTES) != 0 ||
        memcmp(want_tok, env.tokenizer_fingerprint, TRIPI_SHA256_BYTES) != 0) {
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
    if (memcmp(want_adapter, env.adapter_fingerprint, TRIPI_SHA256_BYTES) != 0) {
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
    char              tenant_id[TRIPI_HYBRID_TENANT_MAX_LEN + 1u];
    char              handle[TRIPI_HYBRID_HANDLE_MAX_LEN + 1u];
    char              sha256_hex[TRIPI_SHA256_HEX];
    uint8_t          *blob;
    size_t            len;
    uint32_t          n_pos;
    uint32_t          tmax;
    uint16_t          version;
    TriPiHybridFamily family;
    struct TriPiHybridEntry *next;
} TriPiHybridEntry;

struct TriPiHybridCache {
    pthread_mutex_t     mu;
    TriPiHybridEntry   *head;
    size_t              entries;
    size_t              bytes;
    size_t              max_bytes;
    size_t              max_entries;
    bool                shutting_down;
};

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

void tripi_hybrid_cache_destroy(TriPiHybridCache *cache) {
    if (!cache) return;
    pthread_mutex_lock(&cache->mu);
    cache->shutting_down = true;
    TriPiHybridEntry *e = cache->head;
    cache->head = NULL;
    cache->entries = 0u;
    cache->bytes = 0u;
    pthread_mutex_unlock(&cache->mu);
    while (e) {
        TriPiHybridEntry *next = e->next;
        free(e->blob);
        free(e);
        e = next;
    }
    pthread_mutex_destroy(&cache->mu);
    free(cache);
}

static TriPiHybridEntry *hs_find(TriPiHybridCache *cache, const char *tenant_id, const char *handle) {
    for (TriPiHybridEntry *e = cache->head; e; e = e->next) {
        if (strcmp(e->tenant_id, tenant_id) == 0 && strcmp(e->handle, handle) == 0) return e;
    }
    return NULL;
}

static void hs_fill_info(const TriPiHybridEntry *e, TriPiHybridPageInfo *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    snprintf(out->tenant_id, sizeof(out->tenant_id), "%s", e->tenant_id);
    snprintf(out->handle, sizeof(out->handle), "%s", e->handle);
    snprintf(out->sha256_hex, sizeof(out->sha256_hex), "%s", e->sha256_hex);
    out->n_pos   = e->n_pos;
    out->tmax    = e->tmax;
    out->version = e->version;
    out->family  = e->family;
    out->len     = e->len;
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

    pthread_mutex_lock(&cache->mu);
    if (cache->shutting_down) {
        pthread_mutex_unlock(&cache->mu);
        return TRIPI_HYBRID_ERR_NOT_CONFIGURED;
    }

    TriPiHybridEntry *existing = hs_find(cache, tenant_id, handle);
    if (existing) {
        if (existing->len == body_len && memcmp(existing->blob, body, body_len) == 0) {
            hs_fill_info(existing, out_info);
            pthread_mutex_unlock(&cache->mu);
            return TRIPI_HYBRID_OK; /* idempotent re-put */
        }
        pthread_mutex_unlock(&cache->mu);
        hs_set_err(err, err_cap, "handle already bound to different page bytes");
        return TRIPI_HYBRID_ERR_CONFLICT;
    }

    if (cache->entries + 1u > cache->max_entries ||
        cache->bytes + body_len > cache->max_bytes) {
        pthread_mutex_unlock(&cache->mu);
        hs_set_err(err, err_cap, "hybrid cache byte or entry cap reached");
        return TRIPI_HYBRID_ERR_FULL;
    }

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
    snprintf(e->tenant_id, sizeof(e->tenant_id), "%s", tenant_id);
    snprintf(e->handle, sizeof(e->handle), "%s", handle);
    snprintf(e->sha256_hex, sizeof(e->sha256_hex), "%s", sha_hex);
    e->blob    = copy;
    e->len     = body_len;
    e->n_pos   = env.n_pos;
    e->tmax    = env.tmax;
    e->version = env.version;
    e->family  = env.family;
    e->next    = cache->head;
    cache->head = e;
    cache->entries += 1u;
    cache->bytes   += body_len;

    hs_fill_info(e, out_info);
    pthread_mutex_unlock(&cache->mu);
    return TRIPI_HYBRID_OK;
}

bool tripi_hybrid_cache_get(TriPiHybridCache *cache,
                            const char *tenant_id,
                            const char *handle,
                            TriPiHybridPageInfo *out_info) {
    if (!cache || !tripi_hybrid_tenant_valid(tenant_id) || !tripi_hybrid_handle_valid(handle)) {
        return false;
    }
    pthread_mutex_lock(&cache->mu);
    if (cache->shutting_down) {
        pthread_mutex_unlock(&cache->mu);
        return false;
    }
    TriPiHybridEntry *e = hs_find(cache, tenant_id, handle);
    bool found = (e != NULL);
    if (found) hs_fill_info(e, out_info);
    pthread_mutex_unlock(&cache->mu);
    return found;
}

bool tripi_hybrid_cache_delete(TriPiHybridCache *cache, const char *tenant_id, const char *handle) {
    if (!cache || !tripi_hybrid_tenant_valid(tenant_id) || !tripi_hybrid_handle_valid(handle)) {
        return false;
    }
    pthread_mutex_lock(&cache->mu);
    if (cache->shutting_down) {
        pthread_mutex_unlock(&cache->mu);
        return false;
    }
    TriPiHybridEntry **pp = &cache->head;
    bool removed = false;
    while (*pp) {
        TriPiHybridEntry *e = *pp;
        if (strcmp(e->tenant_id, tenant_id) == 0 && strcmp(e->handle, handle) == 0) {
            *pp = e->next;
            cache->entries -= 1u;
            cache->bytes   -= e->len;
            free(e->blob);
            free(e);
            removed = true;
            break;
        }
        pp = &e->next;
    }
    pthread_mutex_unlock(&cache->mu);
    return removed;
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

size_t tripi_hybrid_route_max_body(size_t cache_max_bytes) {
    size_t cap = (cache_max_bytes > 0u) ? cache_max_bytes : (size_t)TRIPI_HYBRID_CACHE_DEFAULT_MAX_BYTES;
    if (cap > (size_t)TRIPI_HYBRID_MAX_PAGE_BYTES) cap = (size_t)TRIPI_HYBRID_MAX_PAGE_BYTES;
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
    for (uint32_t i = 0u; i < n; i++) {
        uint32_t v = (uint32_t)ids[i];
        uint8_t le[4];
        le[0] = (uint8_t)(v & 0xFFu);
        le[1] = (uint8_t)((v >> 8) & 0xFFu);
        le[2] = (uint8_t)((v >> 16) & 0xFFu);
        le[3] = (uint8_t)((v >> 24) & 0xFFu);
        tripi_sha256_update(&ctx, le, sizeof(le));
    }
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

    uint8_t *copy = NULL;
    size_t   len  = 0u;

    pthread_mutex_lock(&cache->mu);
    if (cache->shutting_down) {
        pthread_mutex_unlock(&cache->mu);
        return false;
    }
    TriPiHybridEntry *e = hs_find(cache, tenant_id, handle);
    if (e) {
        copy = (uint8_t *)malloc(e->len > 0u ? e->len : 1u);
        if (copy) {
            memcpy(copy, e->blob, e->len);
            len = e->len;
            if (out_info) hs_fill_info(e, out_info);
        }
    }
    pthread_mutex_unlock(&cache->mu);

    if (!e || !copy) {
        free(copy);
        return false;
    }
    if (out_env) {
        char err[128];
        TriPiHybridStatus st = tripi_hybrid_envelope_parse(copy, len, out_env, err, sizeof(err));
        if (st != TRIPI_HYBRID_OK) {
            free(copy);
            return false;
        }
    }
    if (out_blob) {
        *out_blob = copy;
        if (out_len) *out_len = len;
    } else {
        free(copy);
    }
    return true;
}
