/*
 * tripi_mkkv_cache.c - Thread-safe bounded LRU cache of verified compressed MKKV blobs,
 *                      strictly scoped by (tenant_id, page_handle) with ref-counted entries,
 *                      byte-derived geometry, immutable trusted provenance metadata,
 *                      and a synchronized secondary index for automatic document routing (R4).
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "tripi_mkkv_cache.h"
#include "tripi_hash.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#define MKKV_JSON_MAX_DEPTH 64u

typedef struct TriPiMkkvSidecarBundle {
    bool                  has_manifest;
    char                  manifest_leaf[300];
    TriPiMkkvFileIdentity manifest_id;
    char                  manifest_sha256[65];
    bool                  has_raw;
    char                  raw_leaf[300];
    TriPiMkkvFileIdentity raw_id;
    char                  raw_sha256[65];
} TriPiMkkvSidecarBundle;

typedef struct TriPiMkkvPathMetaEntry {
    char                  tenant_id[64];
    char                  model_fp[TRIPI_MKKV_CACHE_MODEL_ID_MAX_LEN + 1u];
    char                 *canonical_path;
    TriPiMkkvFileIdentity file_id;
    TriPiMkkvSidecarBundle sidecars;
    char                  content_sha256[65];
    uint32_t              content_crc32;
    uint8_t               scope_id;
    bool                  has_local;
    uint32_t              n_tokens;
    uint64_t              lru_seq;
} TriPiMkkvPathMetaEntry;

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
    uint64_t              auto_hits;
    uint64_t              auto_misses;
    size_t                active_refs;
    bool                  destroying;
    char                  active_model_fp[TRIPI_MKKV_CACHE_MODEL_ID_MAX_LEN + 1u];
    TriPiMkkvCacheEntry **slots;
    size_t                slot_cap;
    /* Synchronized open-addressed secondary index (power-of-two cap >= 2*max_entries,
     * backward-shift deletion so tombstones never accumulate). Holds ONLY live in-cache
     * TRIPI_MKKV_PROV_SERVER_VERIFIED entries with valid doc_id + digests. */
    TriPiMkkvCacheEntry **doc_idx;
    size_t                doc_idx_cap;
    size_t                doc_idx_count;
    /* Bounded tenant-isolated hydrated FP16 LRU cache (invalidated on clear/export/wipe). */
    size_t                  hydrated_max_bytes;
    size_t                  hydrated_max_entries;
    size_t                  hydrated_used_bytes;
    size_t                  hydrated_n_entries;
    size_t                  hydrated_active_refs;
    uint64_t                hydrated_lru_clock;
    uint64_t                hydrated_hits;
    uint64_t                hydrated_misses;
    uint64_t                hydrated_evictions;
    uint64_t                hydrated_invalidations;
    uint64_t                hydrated_hydrate_ops;
    TriPiMkkvHydratedPage **hydrated_slots;
    size_t                  hydrated_slot_cap;
    /* Lightweight bounded LRU path-metadata index (never retains raw page blobs). */
    TriPiMkkvPathMetaEntry **path_meta_slots;
    size_t                   path_meta_max_entries;
    size_t                   path_meta_slot_cap;
    size_t                   path_meta_n_entries;
    uint64_t                 path_meta_lru_clock;
    uint64_t                 path_meta_generation;
    uint64_t                 stat_fast_path_hits;
    uint64_t                 stat_fast_path_misses;
    uint64_t                 stat_stale_evictions;
    uint64_t                 disk_reads;
};

/* ============================================================================
 * Helpers & Field Validators
 * ============================================================================ */

static void cache_set_err(char *err, size_t err_cap, const char *fmt, ...) {
    if (!err || err_cap == 0u || !fmt) return;
    va_list ap;
    va_start(ap, fmt);
    (void)vsnprintf(err, err_cap, fmt, ap);
    va_end(ap);
}

static size_t bounded_strlen(const char *s, size_t max_len) {
    if (!s) return max_len + 1u;
    size_t n = 0;
    while (n <= max_len && s[n] != '\0') n++;
    return n;
}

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

static bool safe_path_id_valid(const char *s, size_t max_len) {
    if (!s || !s[0]) return false;
    if (s[0] == '/') return false;
    size_t n = 0;
    for (; s[n]; n++) {
        if (n >= max_len) return false;
        unsigned char c = (unsigned char)s[n];
        bool ok = (c >= 'A' && c <= 'Z') ||
                  (c >= 'a' && c <= 'z') ||
                  (c >= '0' && c <= '9') ||
                  c == '.' || c == '_' || c == ':' || c == '-' || c == '/' || c == '@';
        if (!ok) return false;
        if (c == '.' && s[n + 1u] == '.') return false;
    }
    return n >= 1u && n <= max_len;
}

bool tripi_mkkv_cache_doc_id_valid(const char *doc_id) {
    return safe_path_id_valid(doc_id, TRIPI_MKKV_CACHE_DOC_ID_MAX_LEN);
}

bool tripi_mkkv_cache_model_fp_valid(const char *model_fp) {
    return safe_path_id_valid(model_fp, TRIPI_MKKV_CACHE_MODEL_ID_MAX_LEN);
}

bool tripi_mkkv_cache_doc_rev_valid(const char *doc_rev) {
    if (!doc_rev || !doc_rev[0]) return false;
    size_t n = 0;
    for (; doc_rev[n]; n++) {
        if (n >= TRIPI_MKKV_CACHE_DOC_REV_MAX_LEN) return false;
        unsigned char c = (unsigned char)doc_rev[n];
        bool ok = (c >= 'A' && c <= 'Z') ||
                  (c >= 'a' && c <= 'z') ||
                  (c >= '0' && c <= '9') ||
                  c == '.' || c == '_' || c == ':' || c == '-';
        if (!ok) return false;
    }
    return n >= 1u && n <= TRIPI_MKKV_CACHE_DOC_REV_MAX_LEN;
}

bool tripi_mkkv_cache_sha256_valid(const char *hex) {
    if (!hex) return false;
    for (size_t i = 0; i < TRIPI_MKKV_CACHE_SHA256_HEX_LEN; i++) {
        unsigned char c = (unsigned char)hex[i];
        bool ok = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
        if (!ok) return false;
    }
    return hex[TRIPI_MKKV_CACHE_SHA256_HEX_LEN] == '\0';
}

const char *tripi_mkkv_provenance_trust_name(TriPiMkkvProvenanceTrust trust) {
    switch (trust) {
        case TRIPI_MKKV_PROV_SERVER_VERIFIED:  return "server_verified";
        case TRIPI_MKKV_PROV_CLIENT_UNTRUSTED: return "client_untrusted";
        default:                               return "unknown";
    }
}

const char *tripi_mkkv_pos_policy_name(TriPiMkkvPosPolicy policy) {
    switch (policy) {
        case TRIPI_MKKV_POS_ZERO_OFFSET_EXACT:   return "zero_offset_exact";
        case TRIPI_MKKV_POS_GLOBAL_ROPE_REBASED: return "global_rope_rebased";
        default:                                 return "unknown";
    }
}

int tripi_mkkv_cache_make_content_handle(const char sha256_hex[65], char out_handle[48]) {
    if (!out_handle) return -1;
    out_handle[0] = '\0';
    if (!tripi_mkkv_cache_sha256_valid(sha256_hex)) return -1;
    (void)snprintf(out_handle, 48u, "mkkv_%.32s", sha256_hex);
    return 0;
}

static bool tenant_valid(const char *tenant_id) {
    if (!tenant_id || !tenant_id[0]) return false;
    return bounded_strlen(tenant_id, TRIPI_MKKV_CACHE_TENANT_MAX_LEN) <= TRIPI_MKKV_CACHE_TENANT_MAX_LEN;
}

static bool trust_enum_valid(TriPiMkkvProvenanceTrust t) {
    return t == TRIPI_MKKV_PROV_CLIENT_UNTRUSTED || t == TRIPI_MKKV_PROV_SERVER_VERIFIED;
}

static bool pos_policy_valid(TriPiMkkvPosPolicy p) {
    return p == TRIPI_MKKV_POS_ZERO_OFFSET_EXACT || p == TRIPI_MKKV_POS_GLOBAL_ROPE_REBASED;
}

/* ============================================================================
 * Canonical Digest Builders
 * ============================================================================ */

static void hash_u8(TriPiSha256 *h, uint8_t v) {
    tripi_sha256_update(h, &v, 1u);
}

static void hash_u32_le(TriPiSha256 *h, uint32_t v) {
    uint8_t b[4] = {
        (uint8_t)(v & 0xFFu),
        (uint8_t)((v >> 8) & 0xFFu),
        (uint8_t)((v >> 16) & 0xFFu),
        (uint8_t)((v >> 24) & 0xFFu),
    };
    tripi_sha256_update(h, b, sizeof(b));
}

static void hash_i32_le(TriPiSha256 *h, int32_t v) {
    hash_u32_le(h, (uint32_t)v);
}

static void hash_u64_le(TriPiSha256 *h, uint64_t v) {
    uint8_t b[8] = {
        (uint8_t)(v & 0xFFu),
        (uint8_t)((v >> 8) & 0xFFu),
        (uint8_t)((v >> 16) & 0xFFu),
        (uint8_t)((v >> 24) & 0xFFu),
        (uint8_t)((v >> 32) & 0xFFu),
        (uint8_t)((v >> 40) & 0xFFu),
        (uint8_t)((v >> 48) & 0xFFu),
        (uint8_t)((v >> 56) & 0xFFu),
    };
    tripi_sha256_update(h, b, sizeof(b));
}

static void hash_f64_canon_le(TriPiSha256 *h, double v) {
    if (v == 0.0) v = 0.0; /* normalize -0.0 -> +0.0 */
    uint64_t bits = 0;
    memcpy(&bits, &v, sizeof(bits));
    hash_u64_le(h, bits);
}

static void hash_str_lp(TriPiSha256 *h, const char *s) {
    if (!s || !s[0]) {
        hash_u32_le(h, 0u);
        return;
    }
    size_t len = strlen(s);
    uint32_t ulen = (len > 0xFFFFFFFFu) ? 0xFFFFFFFFu : (uint32_t)len;
    hash_u32_le(h, ulen);
    tripi_sha256_update(h, s, (size_t)ulen);
}

int tripi_mkkv_compute_token_prefix_sha256(const int32_t *tokens, size_t n_tokens,
                                           char out_hex[65]) {
    if (!out_hex) return -1;
    out_hex[0] = '\0';
    if (!tokens || n_tokens == 0u || n_tokens > (SIZE_MAX / sizeof(int32_t))) return -1;

    TriPiSha256 h;
    tripi_sha256_init(&h);
    static const char k_dom[] = "tripi.mkkv.token_prefix.v1";
    tripi_sha256_update(&h, k_dom, sizeof(k_dom));
    hash_u64_le(&h, (uint64_t)n_tokens);
#if defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__) && (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
    tripi_sha256_update(&h, tokens, n_tokens * sizeof(int32_t));
#else
    uint8_t chunk[256];
    size_t i = 0u;
    while (i < n_tokens) {
        size_t take = n_tokens - i;
        if (take > 64u) take = 64u;
        for (size_t k = 0u; k < take; k++) {
            uint32_t v = (uint32_t)tokens[i + k];
            chunk[k * 4u + 0u] = (uint8_t)(v & 0xFFu);
            chunk[k * 4u + 1u] = (uint8_t)((v >> 8) & 0xFFu);
            chunk[k * 4u + 2u] = (uint8_t)((v >> 16) & 0xFFu);
            chunk[k * 4u + 3u] = (uint8_t)((v >> 24) & 0xFFu);
        }
        tripi_sha256_update(&h, chunk, take * 4u);
        i += take;
    }
#endif
    uint8_t dig[TRIPI_SHA256_BYTES];
    tripi_sha256_final(&h, dig);
    tripi_sha256_hex(dig, out_hex);
    return 0;
}

int tripi_mkkv_compute_ctx_compat_sha256(const TriPiMkkvCtxCompatInput *in,
                                         char out_hex[65]) {
    if (!out_hex) return -1;
    out_hex[0] = '\0';
    if (!in) return -1;

    if (!in->model_fp || !tripi_mkkv_cache_model_fp_valid(in->model_fp)) return -1;
    if (!in->tokenizer_fp || !in->tokenizer_fp[0]) return -1;
    if (!tenant_valid(in->tenant_id)) return -1;
    if (!tripi_mkkv_cache_sha256_valid(in->compatible_prefix_sha256)) return -1;
    if (in->doc_id && in->doc_id[0] && !tripi_mkkv_cache_doc_id_valid(in->doc_id)) return -1;
    if (in->doc_rev && in->doc_rev[0] && !tripi_mkkv_cache_doc_rev_valid(in->doc_rev)) return -1;
    if (!pos_policy_valid(in->pos_policy)) return -1;
    if (in->pos_offset < 0) return -1;
    if (in->captured_token_origin < 0 || in->captured_token_origin > TRIPI_MKKV_MAX_ROPE_DELTA_POS) return -1;
    if (in->pos_policy == TRIPI_MKKV_POS_ZERO_OFFSET_EXACT &&
        (in->pos_offset != 0 || in->captured_token_origin != 0)) {
        return -1;
    }
    if (in->scope_id > (uint8_t)TRIPI_MKKV_SCOPE_GENERIC_MLA) return -1;
    if (in->pos_policy == TRIPI_MKKV_POS_GLOBAL_ROPE_REBASED &&
        tripi_mkkv_scope_has_local(in->scope_id)) {
        return -1;
    }
    if ((in->quant_mask & (uint8_t)~TRIPI_MKKV_QUANT_MASK_ALL) != 0u) {
        return -1;
    }
    if (in->kv_window < 0 || in->global_kv_ring < 0) return -1;
    if (in->rope_dim < 0 || (in->rope_dim % 2) != 0) return -1;
    if (in->rope_base != 0.0 && (!isfinite(in->rope_base) || in->rope_base <= 1.0)) return -1;

    TriPiSha256 h;
    tripi_sha256_init(&h);
    static const char k_dom[] = "tripi.mkkv.ctx_compat.v1";
    tripi_sha256_update(&h, k_dom, sizeof(k_dom));
    hash_u32_le(&h, 1u);

    hash_str_lp(&h, in->model_fp);
    hash_str_lp(&h, in->tokenizer_fp);
    hash_str_lp(&h, in->adapter_digest);
    hash_str_lp(&h, in->template_id);
    hash_str_lp(&h, in->renderer_digest);
    hash_u8(&h, in->enable_thinking ? 1u : 0u);
    hash_str_lp(&h, in->tenant_id);
    hash_str_lp(&h, in->doc_id);
    hash_str_lp(&h, in->doc_rev);
    hash_str_lp(&h, in->compatible_prefix_sha256);
    hash_u32_le(&h, (uint32_t)in->pos_policy);
    hash_i32_le(&h, in->pos_offset);
    hash_u8(&h, in->scope_id);
    hash_u8(&h, in->quant_mask);
    hash_i32_le(&h, in->kv_window);
    hash_i32_le(&h, in->global_kv_ring);
    hash_i32_le(&h, in->rope_dim);
    hash_f64_canon_le(&h, in->rope_base);
    if (in->captured_token_origin != 0) {
        hash_u8(&h, 0x4Fu);
        hash_u64_le(&h, (uint64_t)in->captured_token_origin);
    }

    uint8_t dig[TRIPI_SHA256_BYTES];
    tripi_sha256_final(&h, dig);
    tripi_sha256_hex(dig, out_hex);
    return 0;
}

void tripi_mkkv_put_meta_init(TriPiMkkvPutMeta *meta) {
    if (!meta) return;
    memset(meta, 0, sizeof(*meta));
    meta->provenance_trust = TRIPI_MKKV_PROV_CLIENT_UNTRUSTED;
    meta->pos_policy       = TRIPI_MKKV_POS_ZERO_OFFSET_EXACT;
    meta->pos_offset       = 0;
}

int tripi_mkkv_put_meta_set_client(TriPiMkkvPutMeta *meta,
                                   const char *doc_id,
                                   const char *doc_rev,
                                   const char *compatible_prefix_sha256) {
    if (!meta) return -1;
    TriPiMkkvPutMeta tmp;
    tripi_mkkv_put_meta_init(&tmp);
    if (doc_id && doc_id[0]) {
        if (!tripi_mkkv_cache_doc_id_valid(doc_id)) return -1;
        memcpy(tmp.doc_id, doc_id, strlen(doc_id) + 1u);
    }
    if (doc_rev && doc_rev[0]) {
        if (!tripi_mkkv_cache_doc_rev_valid(doc_rev)) return -1;
        memcpy(tmp.doc_rev, doc_rev, strlen(doc_rev) + 1u);
    }
    if (compatible_prefix_sha256 && compatible_prefix_sha256[0]) {
        if (!tripi_mkkv_cache_sha256_valid(compatible_prefix_sha256)) return -1;
        memcpy(tmp.compatible_prefix_sha256, compatible_prefix_sha256,
               TRIPI_MKKV_CACHE_SHA256_HEX_LEN + 1u);
    }
    *meta = tmp;
    return 0;
}

int tripi_mkkv_put_meta_set_server_verified(TriPiMkkvPutMeta *meta,
                                            const TriPiMkkvCtxCompatInput *ctx_in) {
    if (!meta || !ctx_in) return -1;
    char ctx_hex[TRIPI_SHA256_HEX];
    if (tripi_mkkv_compute_ctx_compat_sha256(ctx_in, ctx_hex) != 0) return -1;

    TriPiMkkvPutMeta tmp;
    tripi_mkkv_put_meta_init(&tmp);
    tmp.provenance_trust      = TRIPI_MKKV_PROV_SERVER_VERIFIED;
    tmp.pos_policy            = ctx_in->pos_policy;
    tmp.pos_offset            = ctx_in->pos_offset;
    tmp.captured_token_origin = ctx_in->captured_token_origin;
    memcpy(tmp.model_fp, ctx_in->model_fp, strlen(ctx_in->model_fp) + 1u);
    if (ctx_in->doc_id && ctx_in->doc_id[0]) {
        memcpy(tmp.doc_id, ctx_in->doc_id, strlen(ctx_in->doc_id) + 1u);
    }
    if (ctx_in->doc_rev && ctx_in->doc_rev[0]) {
        memcpy(tmp.doc_rev, ctx_in->doc_rev, strlen(ctx_in->doc_rev) + 1u);
    }
    memcpy(tmp.compatible_prefix_sha256, ctx_in->compatible_prefix_sha256,
           TRIPI_MKKV_CACHE_SHA256_HEX_LEN + 1u);
    memcpy(tmp.ctx_compat_sha256, ctx_hex, TRIPI_MKKV_CACHE_SHA256_HEX_LEN + 1u);
    *meta = tmp;
    return 0;
}

void tripi_mkkv_ctx_compat_bind_parsed(TriPiMkkvCtxCompatInput *ctx_in,
                                       const TriPiMkkvParsed *parsed) {
    if (!ctx_in || !parsed) return;
    TriPiMkkvPageSummary sum;
    tripi_mkkv_summarize_parsed(parsed, &sum);
    ctx_in->scope_id   = sum.scope_id;
    ctx_in->quant_mask = sum.quant_mask;
}

/* ============================================================================
 * Self-Contained RFC-8259 JSON Metadata Parser & Serializer
 * ============================================================================ */

typedef struct {
    const char *p;
    const char *end;
    char       *err;
    size_t      err_cap;
} MkkvJsonScan;

static void jscan_ws(MkkvJsonScan *sc) {
    while (sc->p < sc->end) {
        char c = *sc->p;
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') sc->p++;
        else break;
    }
}

static int jscan_hex4(MkkvJsonScan *sc, uint32_t *out) {
    if ((size_t)(sc->end - sc->p) < 4u) return -1;
    uint32_t v = 0;
    for (int i = 0; i < 4; i++) {
        unsigned char c = (unsigned char)sc->p[i];
        uint32_t d;
        if (c >= '0' && c <= '9') d = (uint32_t)(c - '0');
        else if (c >= 'a' && c <= 'f') d = (uint32_t)(c - 'a' + 10);
        else if (c >= 'A' && c <= 'F') d = (uint32_t)(c - 'A' + 10);
        else return -1;
        v = (v << 4) | d;
    }
    sc->p += 4;
    *out = v;
    return 0;
}

static int jscan_utf8_append(char *dst, size_t dst_cap, size_t *io_len,
                             size_t *io_written, bool capture, bool *io_truncated, uint32_t cp) {
    uint8_t u[4];
    size_t n = 0;
    if (cp <= 0x7Fu) {
        u[0] = (uint8_t)cp;
        n = 1u;
    } else if (cp <= 0x7FFu) {
        u[0] = (uint8_t)(0xC0u | (cp >> 6));
        u[1] = (uint8_t)(0x80u | (cp & 0x3Fu));
        n = 2u;
    } else if (cp <= 0xFFFFu) {
        u[0] = (uint8_t)(0xE0u | (cp >> 12));
        u[1] = (uint8_t)(0x80u | ((cp >> 6) & 0x3Fu));
        u[2] = (uint8_t)(0x80u | (cp & 0x3Fu));
        n = 3u;
    } else if (cp <= 0x10FFFFu) {
        u[0] = (uint8_t)(0xF0u | (cp >> 18));
        u[1] = (uint8_t)(0x80u | ((cp >> 12) & 0x3Fu));
        u[2] = (uint8_t)(0x80u | ((cp >> 6) & 0x3Fu));
        u[3] = (uint8_t)(0x80u | (cp & 0x3Fu));
        n = 4u;
    } else {
        return -1;
    }
    if (capture) {
        if (!(*io_truncated) && *io_written + n < dst_cap) {
            memcpy(dst + *io_written, u, n);
            *io_written += n;
        } else {
            *io_truncated = true;
        }
    }
    *io_len += n;
    return 0;
}

/* Parse a JSON string starting at '"'.
 * Always consumes the entire valid JSON string through its closing '"'.
 * If dst != NULL, copies up to dst_cap-1 decoded bytes and sets *out_truncated = true
 * if the decoded string exceeded dst_cap-1.
 * If reject_nul is true, rejects embedded NUL bytes (raw or \u0000).
 * Returns 0 on syntax-valid string, -1 on syntax/escape/NUL error. */
static int jscan_string(MkkvJsonScan *sc, char *dst, size_t dst_cap,
                        size_t *out_len, bool *out_truncated, bool reject_nul) {
    if (out_truncated) *out_truncated = false;
    if (sc->p >= sc->end || *sc->p != '"') return -1;
    sc->p++;
    size_t len = 0;
    size_t written = 0;
    bool truncated = false;
    const bool capture = (dst != NULL && dst_cap > 0u);
    while (sc->p < sc->end) {
        unsigned char c = (unsigned char)*sc->p++;
        if (c == '"') {
            if (capture) dst[written] = '\0';
            if (out_len) *out_len = len;
            if (out_truncated) *out_truncated = truncated;
            return 0;
        }
        if (c < 0x20u) {
            cache_set_err(sc->err, sc->err_cap, "unescaped control character in JSON string");
            return -1;
        }
        if (c == '\\') {
            if (sc->p >= sc->end) return -1;
            unsigned char esc = (unsigned char)*sc->p++;
            uint32_t cp = 0;
            switch (esc) {
                case '"':  cp = '"';  break;
                case '\\': cp = '\\'; break;
                case '/':  cp = '/';  break;
                case 'b':  cp = '\b'; break;
                case 'f':  cp = '\f'; break;
                case 'n':  cp = '\n'; break;
                case 'r':  cp = '\r'; break;
                case 't':  cp = '\t'; break;
                case 'u': {
                    uint32_t u1 = 0;
                    if (jscan_hex4(sc, &u1) != 0) {
                        cache_set_err(sc->err, sc->err_cap, "invalid \\uXXXX escape in JSON string");
                        return -1;
                    }
                    if (u1 >= 0xDC00u && u1 <= 0xDFFFu) {
                        cache_set_err(sc->err, sc->err_cap, "lone low UTF-16 surrogate in JSON string");
                        return -1;
                    }
                    if (u1 >= 0xD800u && u1 <= 0xDBFFu) {
                        if ((size_t)(sc->end - sc->p) < 6u || sc->p[0] != '\\' || sc->p[1] != 'u') {
                            cache_set_err(sc->err, sc->err_cap, "lone high UTF-16 surrogate in JSON string");
                            return -1;
                        }
                        sc->p += 2;
                        uint32_t u2 = 0;
                        if (jscan_hex4(sc, &u2) != 0 || u2 < 0xDC00u || u2 > 0xDFFFu) {
                            cache_set_err(sc->err, sc->err_cap, "invalid UTF-16 surrogate pair in JSON string");
                            return -1;
                        }
                        cp = 0x10000u + (((u1 - 0xD800u) << 10) | (u2 - 0xDC00u));
                    } else {
                        cp = u1;
                    }
                    break;
                }
                default:
                    cache_set_err(sc->err, sc->err_cap, "invalid JSON escape sequence");
                    return -1;
            }
            if (cp == 0u && reject_nul) {
                cache_set_err(sc->err, sc->err_cap, "embedded NUL byte not allowed in JSON string");
                return -1;
            }
            if (jscan_utf8_append(dst, dst_cap, &len, &written, capture, &truncated, cp) != 0) {
                return -1;
            }
        } else {
            if (capture) {
                if (!truncated && written + 1u < dst_cap) {
                    dst[written++] = (char)c;
                } else {
                    truncated = true;
                }
            }
            len++;
        }
    }
    cache_set_err(sc->err, sc->err_cap, "unterminated JSON string");
    return -1;
}

static int jscan_skip_number(MkkvJsonScan *sc) {
    if (sc->p < sc->end && *sc->p == '-') sc->p++;
    if (sc->p >= sc->end) return -1;
    if (*sc->p == '0') {
        sc->p++;
        if (sc->p < sc->end && *sc->p >= '0' && *sc->p <= '9') return -1; /* leading zero */
    } else if (*sc->p >= '1' && *sc->p <= '9') {
        while (sc->p < sc->end && *sc->p >= '0' && *sc->p <= '9') sc->p++;
    } else {
        return -1;
    }
    if (sc->p < sc->end && *sc->p == '.') {
        sc->p++;
        if (sc->p >= sc->end || *sc->p < '0' || *sc->p > '9') return -1;
        while (sc->p < sc->end && *sc->p >= '0' && *sc->p <= '9') sc->p++;
    }
    if (sc->p < sc->end && (*sc->p == 'e' || *sc->p == 'E')) {
        sc->p++;
        if (sc->p < sc->end && (*sc->p == '+' || *sc->p == '-')) sc->p++;
        if (sc->p >= sc->end || *sc->p < '0' || *sc->p > '9') return -1;
        while (sc->p < sc->end && *sc->p >= '0' && *sc->p <= '9') sc->p++;
    }
    return 0;
}

static int jscan_skip_value(MkkvJsonScan *sc, unsigned depth) {
    if (depth > MKKV_JSON_MAX_DEPTH) {
        cache_set_err(sc->err, sc->err_cap, "JSON nesting depth exceeds %u", MKKV_JSON_MAX_DEPTH);
        return -1;
    }
    jscan_ws(sc);
    if (sc->p >= sc->end) return -1;
    char c = *sc->p;
    if (c == '"') {
        return jscan_string(sc, NULL, 0u, NULL, NULL, false);
    }
    if (c == '{') {
        sc->p++;
        jscan_ws(sc);
        if (sc->p < sc->end && *sc->p == '}') { sc->p++; return 0; }
        for (;;) {
            jscan_ws(sc);
            if (jscan_string(sc, NULL, 0u, NULL, NULL, true) != 0) return -1;
            jscan_ws(sc);
            if (sc->p >= sc->end || *sc->p != ':') return -1;
            sc->p++;
            if (jscan_skip_value(sc, depth + 1u) != 0) return -1;
            jscan_ws(sc);
            if (sc->p >= sc->end) return -1;
            if (*sc->p == '}') { sc->p++; return 0; }
            if (*sc->p != ',') return -1;
            sc->p++;
        }
    }
    if (c == '[') {
        sc->p++;
        jscan_ws(sc);
        if (sc->p < sc->end && *sc->p == ']') { sc->p++; return 0; }
        for (;;) {
            if (jscan_skip_value(sc, depth + 1u) != 0) return -1;
            jscan_ws(sc);
            if (sc->p >= sc->end) return -1;
            if (*sc->p == ']') { sc->p++; return 0; }
            if (*sc->p != ',') return -1;
            sc->p++;
        }
    }
    if (c == 't') {
        if ((size_t)(sc->end - sc->p) < 4u || memcmp(sc->p, "true", 4u) != 0) return -1;
        sc->p += 4;
        return 0;
    }
    if (c == 'f') {
        if ((size_t)(sc->end - sc->p) < 5u || memcmp(sc->p, "false", 5u) != 0) return -1;
        sc->p += 5;
        return 0;
    }
    if (c == 'n') {
        if ((size_t)(sc->end - sc->p) < 4u || memcmp(sc->p, "null", 4u) != 0) return -1;
        sc->p += 4;
        return 0;
    }
    if (c == '-' || (c >= '0' && c <= '9')) {
        return jscan_skip_number(sc);
    }
    return -1;
}

static int jscan_parse_u64_exact(MkkvJsonScan *sc, uint64_t max_val, uint64_t *out) {
    if (!sc || !out || sc->p >= sc->end) return -1;
    if (*sc->p < '0' || *sc->p > '9') return -1;
    uint64_t acc = 0u;
    if (*sc->p == '0') {
        sc->p++;
        if (sc->p < sc->end && *sc->p >= '0' && *sc->p <= '9') return -1; /* leading zero */
    } else {
        while (sc->p < sc->end && *sc->p >= '0' && *sc->p <= '9') {
            uint64_t d = (uint64_t)(*sc->p - '0');
            if (acc > (max_val - d) / 10u) return -1;
            acc = acc * 10u + d;
            sc->p++;
        }
    }
    /* Reject fractional or scientific notation so only exact non-negative integers pass. */
    if (sc->p < sc->end && (*sc->p == '.' || *sc->p == 'e' || *sc->p == 'E')) return -1;
    if (acc > max_val) return -1;
    *out = acc;
    return 0;
}

static bool jscan_consume_null(MkkvJsonScan *sc) {
    if ((size_t)(sc->end - sc->p) >= 4u && memcmp(sc->p, "null", 4u) == 0) {
        if ((size_t)(sc->end - sc->p) == 4u ||
            sc->p[4] == ' ' || sc->p[4] == '\t' || sc->p[4] == '\r' ||
            sc->p[4] == '\n' || sc->p[4] == ',' || sc->p[4] == '}') {
            sc->p += 4;
            return true;
        }
    }
    return false;
}

int tripi_mkkv_cache_parse_put_meta_json(const char *json, size_t json_len,
                                         TriPiMkkvPutMeta *out_meta,
                                         char *err, size_t err_cap) {
    if (err && err_cap > 0u) err[0] = '\0';
    if (!json || !out_meta) {
        cache_set_err(err, err_cap, "null JSON input or output metadata");
        return -1;
    }
    TriPiMkkvPutMeta tmp;
    tripi_mkkv_put_meta_init(&tmp);

    MkkvJsonScan sc = { json, json + json_len, err, err_cap };
    jscan_ws(&sc);
    if (sc.p >= sc.end || *sc.p != '{') {
        cache_set_err(err, err_cap, "MKKV page request body must be a JSON object");
        return -1;
    }
    sc.p++;
    jscan_ws(&sc);

    bool seen_doc_id = false;
    bool seen_doc_rev = false;
    bool seen_prefix = false;
    bool seen_trust = false;
    bool seen_ctx = false;
    bool seen_origin = false;

    if (sc.p < sc.end && *sc.p == '}') {
        sc.p++;
    } else {
        for (;;) {
            jscan_ws(&sc);
            char key_buf[64];
            size_t key_len = 0;
            bool long_key = false;
            if (jscan_string(&sc, key_buf, sizeof(key_buf), &key_len, &long_key, true) != 0) {
                if (!err || !err[0]) cache_set_err(err, err_cap, "invalid JSON object key");
                return -1;
            }

            jscan_ws(&sc);
            if (sc.p >= sc.end || *sc.p != ':') {
                cache_set_err(err, err_cap, "expected ':' after JSON object key");
                return -1;
            }
            sc.p++;
            jscan_ws(&sc);

            if (!long_key && strcmp(key_buf, "doc_id") == 0) {
                if (seen_doc_id) {
                    cache_set_err(err, err_cap, "duplicate key 'doc_id'");
                    return -1;
                }
                seen_doc_id = true;
                if (!jscan_consume_null(&sc)) {
                    size_t vlen = 0;
                    bool vtrunc = false;
                    if (jscan_string(&sc, tmp.doc_id, sizeof(tmp.doc_id), &vlen, &vtrunc, true) != 0) {
                        if (!err || !err[0]) cache_set_err(err, err_cap, "doc_id must be a string or null");
                        return -1;
                    }
                    if (vtrunc) {
                        cache_set_err(err, err_cap, "doc_id exceeds max length %u",
                                      (unsigned)TRIPI_MKKV_CACHE_DOC_ID_MAX_LEN);
                        return -1;
                    }
                    if (!tripi_mkkv_cache_doc_id_valid(tmp.doc_id)) {
                        cache_set_err(err, err_cap, "invalid doc_id format");
                        return -1;
                    }
                }
            } else if (!long_key && strcmp(key_buf, "doc_rev") == 0) {
                if (seen_doc_rev) {
                    cache_set_err(err, err_cap, "duplicate key 'doc_rev'");
                    return -1;
                }
                seen_doc_rev = true;
                if (!jscan_consume_null(&sc)) {
                    size_t vlen = 0;
                    bool vtrunc = false;
                    if (jscan_string(&sc, tmp.doc_rev, sizeof(tmp.doc_rev), &vlen, &vtrunc, true) != 0) {
                        if (!err || !err[0]) cache_set_err(err, err_cap, "doc_rev must be a string or null");
                        return -1;
                    }
                    if (vtrunc) {
                        cache_set_err(err, err_cap, "doc_rev exceeds max length %u",
                                      (unsigned)TRIPI_MKKV_CACHE_DOC_REV_MAX_LEN);
                        return -1;
                    }
                    if (!tripi_mkkv_cache_doc_rev_valid(tmp.doc_rev)) {
                        cache_set_err(err, err_cap, "invalid doc_rev format");
                        return -1;
                    }
                }
            } else if (!long_key && strcmp(key_buf, "compatible_prefix_sha256") == 0) {
                if (seen_prefix) {
                    cache_set_err(err, err_cap, "duplicate key 'compatible_prefix_sha256'");
                    return -1;
                }
                seen_prefix = true;
                if (!jscan_consume_null(&sc)) {
                    size_t vlen = 0;
                    bool vtrunc = false;
                    if (jscan_string(&sc, tmp.compatible_prefix_sha256,
                                     sizeof(tmp.compatible_prefix_sha256), &vlen, &vtrunc, true) != 0) {
                        if (!err || !err[0]) {
                            cache_set_err(err, err_cap, "compatible_prefix_sha256 must be a string or null");
                        }
                        return -1;
                    }
                    if (vtrunc || !tripi_mkkv_cache_sha256_valid(tmp.compatible_prefix_sha256)) {
                        cache_set_err(err, err_cap, "compatible_prefix_sha256 must be 64 lowercase hex chars");
                        return -1;
                    }
                }
            } else if (!long_key && strcmp(key_buf, "provenance_trust") == 0) {
                if (seen_trust) {
                    cache_set_err(err, err_cap, "duplicate key 'provenance_trust'");
                    return -1;
                }
                seen_trust = true;
                if (!jscan_consume_null(&sc)) {
                    cache_set_err(err, err_cap, "client upload cannot specify provenance_trust");
                    return -1;
                }
            } else if (!long_key && strcmp(key_buf, "ctx_compat_sha256") == 0) {
                if (seen_ctx) {
                    cache_set_err(err, err_cap, "duplicate key 'ctx_compat_sha256'");
                    return -1;
                }
                seen_ctx = true;
                if (!jscan_consume_null(&sc)) {
                    cache_set_err(err, err_cap, "client upload cannot specify ctx_compat_sha256");
                    return -1;
                }
            } else if (!long_key && strcmp(key_buf, "captured_token_origin") == 0) {
                if (seen_origin) {
                    cache_set_err(err, err_cap, "duplicate key 'captured_token_origin'");
                    return -1;
                }
                seen_origin = true;
                if (!jscan_consume_null(&sc)) {
                    uint64_t origin_u64 = 0u;
                    if (jscan_parse_u64_exact(&sc, (uint64_t)TRIPI_MKKV_MAX_ROPE_DELTA_POS, &origin_u64) != 0) {
                        cache_set_err(err, err_cap,
                                      "captured_token_origin must be a non-negative integer <= 2^53-1");
                        return -1;
                    }
                    tmp.captured_token_origin = (int64_t)origin_u64;
                }
            } else {
                if (jscan_skip_value(&sc, 1u) != 0) {
                    if (!err || !err[0]) cache_set_err(err, err_cap, "invalid JSON value");
                    return -1;
                }
            }

            jscan_ws(&sc);
            if (sc.p >= sc.end) {
                cache_set_err(err, err_cap, "unterminated JSON object");
                return -1;
            }
            if (*sc.p == '}') {
                sc.p++;
                break;
            }
            if (*sc.p != ',') {
                cache_set_err(err, err_cap, "expected ',' or '}' in JSON object");
                return -1;
            }
            sc.p++;
        }
    }

    jscan_ws(&sc);
    if (sc.p != sc.end) {
        cache_set_err(err, err_cap, "unexpected trailing data after JSON object");
        return -1;
    }

    tmp.provenance_trust = TRIPI_MKKV_PROV_CLIENT_UNTRUSTED;
    tmp.ctx_compat_sha256[0] = '\0';
    *out_meta = tmp;
    return 0;
}

int tripi_mkkv_cache_parse_put_meta_jobj(const TriPiJson *jobj,
                                         TriPiMkkvPutMeta *out_meta,
                                         char *err, size_t err_cap) {
    if (err && err_cap > 0u) err[0] = '\0';
    if (!jobj || jobj->type != TRIPI_JSON_OBJECT || !out_meta) {
        cache_set_err(err, err_cap, "MKKV metadata source must be a JSON object");
        return -1;
    }
    TriPiMkkvPutMeta tmp;
    tripi_mkkv_put_meta_init(&tmp);

    bool seen_doc_id = false;
    bool seen_doc_rev = false;
    bool seen_prefix = false;
    bool seen_trust = false;
    bool seen_ctx = false;
    bool seen_origin = false;

    for (size_t i = 0; i < jobj->v.obj.len; i++) {
        const char *k = jobj->v.obj.keys[i];
        const TriPiJson *v = jobj->v.obj.vals[i];
        if (!k || !v) continue;

        if (strcmp(k, "doc_id") == 0) {
            if (seen_doc_id) {
                cache_set_err(err, err_cap, "duplicate key 'doc_id'");
                return -1;
            }
            seen_doc_id = true;
            if (v->type == TRIPI_JSON_NULL) continue;
            if (v->type != TRIPI_JSON_STRING || !v->v.str.s || tripi_json_str_has_nul(v)) {
                cache_set_err(err, err_cap, "doc_id must be a string without embedded NUL bytes");
                return -1;
            }
            if (v->v.str.len > TRIPI_MKKV_CACHE_DOC_ID_MAX_LEN ||
                !tripi_mkkv_cache_doc_id_valid(v->v.str.s)) {
                cache_set_err(err, err_cap, "invalid doc_id format");
                return -1;
            }
            memcpy(tmp.doc_id, v->v.str.s, v->v.str.len + 1u);
        } else if (strcmp(k, "doc_rev") == 0) {
            if (seen_doc_rev) {
                cache_set_err(err, err_cap, "duplicate key 'doc_rev'");
                return -1;
            }
            seen_doc_rev = true;
            if (v->type == TRIPI_JSON_NULL) continue;
            if (v->type != TRIPI_JSON_STRING || !v->v.str.s || tripi_json_str_has_nul(v)) {
                cache_set_err(err, err_cap, "doc_rev must be a string without embedded NUL bytes");
                return -1;
            }
            if (v->v.str.len > TRIPI_MKKV_CACHE_DOC_REV_MAX_LEN ||
                !tripi_mkkv_cache_doc_rev_valid(v->v.str.s)) {
                cache_set_err(err, err_cap, "invalid doc_rev format");
                return -1;
            }
            memcpy(tmp.doc_rev, v->v.str.s, v->v.str.len + 1u);
        } else if (strcmp(k, "compatible_prefix_sha256") == 0) {
            if (seen_prefix) {
                cache_set_err(err, err_cap, "duplicate key 'compatible_prefix_sha256'");
                return -1;
            }
            seen_prefix = true;
            if (v->type == TRIPI_JSON_NULL) continue;
            if (v->type != TRIPI_JSON_STRING || !v->v.str.s || tripi_json_str_has_nul(v)) {
                cache_set_err(err, err_cap, "compatible_prefix_sha256 must be a string without NUL bytes");
                return -1;
            }
            if (v->v.str.len != TRIPI_MKKV_CACHE_SHA256_HEX_LEN ||
                !tripi_mkkv_cache_sha256_valid(v->v.str.s)) {
                cache_set_err(err, err_cap, "compatible_prefix_sha256 must be 64 lowercase hex chars");
                return -1;
            }
            memcpy(tmp.compatible_prefix_sha256, v->v.str.s, TRIPI_MKKV_CACHE_SHA256_HEX_LEN + 1u);
        } else if (strcmp(k, "provenance_trust") == 0) {
            if (seen_trust) {
                cache_set_err(err, err_cap, "duplicate key 'provenance_trust'");
                return -1;
            }
            seen_trust = true;
            if (v->type != TRIPI_JSON_NULL) {
                cache_set_err(err, err_cap, "client upload cannot specify provenance_trust");
                return -1;
            }
        } else if (strcmp(k, "ctx_compat_sha256") == 0) {
            if (seen_ctx) {
                cache_set_err(err, err_cap, "duplicate key 'ctx_compat_sha256'");
                return -1;
            }
            seen_ctx = true;
            if (v->type != TRIPI_JSON_NULL) {
                cache_set_err(err, err_cap, "client upload cannot specify ctx_compat_sha256");
                return -1;
            }
        } else if (strcmp(k, "captured_token_origin") == 0) {
            if (seen_origin) {
                cache_set_err(err, err_cap, "duplicate key 'captured_token_origin'");
                return -1;
            }
            seen_origin = true;
            if (v->type == TRIPI_JSON_NULL) continue;
            if (v->type != TRIPI_JSON_NUMBER || !isfinite(v->v.num) ||
                v->v.num < 0.0 || v->v.num > 9007199254740991.0 ||
                floor(v->v.num) != v->v.num) {
                cache_set_err(err, err_cap, "captured_token_origin must be a non-negative integer <= 2^53-1");
                return -1;
            }
            tmp.captured_token_origin = (int64_t)v->v.num;
        }
    }

    tmp.provenance_trust = TRIPI_MKKV_PROV_CLIENT_UNTRUSTED;
    tmp.ctx_compat_sha256[0] = '\0';
    *out_meta = tmp;
    return 0;
}

typedef struct {
    char  *buf;
    size_t cap;
    size_t pos;
    bool   overflow;
} MkkvJsonWriter;

static void jw_raw(MkkvJsonWriter *w, const char *s, size_t n) {
    if (w->cap > 0u && w->pos < w->cap - 1u) {
        size_t avail = (w->cap - 1u) - w->pos;
        size_t copy = n < avail ? n : avail;
        if (copy > 0u) memcpy(w->buf + w->pos, s, copy);
        if (copy < n) w->overflow = true;
    } else if (n > 0u) {
        w->overflow = true;
    }
    w->pos += n;
}

static void jw_puts(MkkvJsonWriter *w, const char *s) {
    jw_raw(w, s, strlen(s));
}

static void jw_putc(MkkvJsonWriter *w, char c) {
    jw_raw(w, &c, 1u);
}

static void jw_cstr(MkkvJsonWriter *w, const char *s) {
    jw_putc(w, '"');
    if (s) {
        for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
            unsigned char c = *p;
            if (c == '"')       jw_puts(w, "\\\"");
            else if (c == '\\') jw_puts(w, "\\\\");
            else if (c == '\b') jw_puts(w, "\\b");
            else if (c == '\f') jw_puts(w, "\\f");
            else if (c == '\n') jw_puts(w, "\\n");
            else if (c == '\r') jw_puts(w, "\\r");
            else if (c == '\t') jw_puts(w, "\\t");
            else if (c < 0x20u) {
                char u[8];
                int n = snprintf(u, sizeof(u), "\\u%04x", (unsigned)c);
                if (n > 0) jw_raw(w, u, (size_t)n);
            } else {
                jw_putc(w, (char)c);
            }
        }
    }
    jw_putc(w, '"');
}

static void jw_printf(MkkvJsonWriter *w, const char *fmt, ...) {
    char tmp[128];
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(tmp, sizeof(tmp), fmt, ap);
    va_end(ap);
    if (n > 0) {
        size_t len = (size_t)n;
        if (len >= sizeof(tmp)) len = sizeof(tmp) - 1u;
        jw_raw(w, tmp, len);
    }
}

static bool entry_eligible_for_doc_index(const TriPiMkkvCacheEntry *e) {
    return e != NULL &&
           e->provenance.provenance_trust == TRIPI_MKKV_PROV_SERVER_VERIFIED &&
           e->provenance.doc_id[0] != '\0' &&
           e->provenance.ctx_compat_sha256[0] != '\0' &&
           e->provenance.compatible_prefix_sha256[0] != '\0';
}

int tripi_mkkv_cache_format_meta_json(const TriPiMkkvCacheEntry *entry,
                                      bool wrap_object,
                                      char *out_buf,
                                      size_t out_cap,
                                      size_t *out_len) {
    if (out_len) *out_len = 0u;
    if (out_buf && out_cap > 0u) out_buf[0] = '\0';
    if (!entry) return -1;

    TriPiMkkvPageSummary sum;
    memset(&sum, 0, sizeof(sum));
    sum.version          = entry->mkkv_version;
    sum.is_mixed_v2      = entry->is_mixed_v2;
    sum.scope_id         = entry->scope_id;
    sum.has_local        = entry->has_local;
    sum.is_uniform_quant = entry->is_uniform_quant;
    sum.uniform_quant    = entry->page_quant;
    sum.quant_mask       = entry->quant_mask;
    sum.n_kv_heads       = entry->n_kv_heads;
    sum.n_layers         = entry->n_layers;
    sum.n_tokens         = entry->n_tokens;
    sum.layer_mask       = entry->layer_mask;

    MkkvJsonWriter w = { out_buf, out_cap, 0u, false };
    if (wrap_object) {
        jw_putc(&w, '{');
        jw_puts(&w, "\"page_handle\":");
        jw_cstr(&w, entry->handle);
        jw_puts(&w, ",\"sha256\":");
        jw_cstr(&w, entry->content_sha256);
        jw_printf(&w, ",\"bytes\":%zu,\"n_tokens\":%u,\"has_local\":%s,",
                  entry->len, (unsigned)entry->n_tokens, entry->has_local ? "true" : "false");
    }

    jw_printf(&w, "\"mkkv_version\":%u,\"scope_id\":%u,\"scope\":",
              (unsigned)entry->mkkv_version, (unsigned)entry->scope_id);
    jw_cstr(&w, tripi_mkkv_scope_name(entry->scope_id));
    jw_puts(&w, ",\"quant\":");
    jw_cstr(&w, tripi_mkkv_summary_quant_label(&sum));
    jw_printf(&w, ",\"crc32\":\"%08x\",\"quant_mask\":%u,\"n_layers\":%u,\"layer_mask\":%llu",
              (unsigned)entry->content_crc32,
              (unsigned)entry->quant_mask,
              (unsigned)entry->n_layers,
              (unsigned long long)entry->layer_mask);
    jw_puts(&w, ",\"provenance_trust\":");
    jw_cstr(&w, tripi_mkkv_provenance_trust_name(entry->provenance.provenance_trust));
    jw_printf(&w, ",\"auto_routable\":%s,\"pos_policy\":",
              entry_eligible_for_doc_index(entry) ? "true" : "false");
    jw_cstr(&w, tripi_mkkv_pos_policy_name(entry->provenance.pos_policy));
    jw_printf(&w, ",\"pos_offset\":%d", entry->provenance.pos_offset);
    if (entry->provenance.captured_token_origin > 0) {
        jw_printf(&w, ",\"captured_token_origin\":%lld",
                  (long long)entry->provenance.captured_token_origin);
    }

    if (entry->provenance.model_fp[0]) {
        jw_puts(&w, ",\"model_fp\":");
        jw_cstr(&w, entry->provenance.model_fp);
    }
    if (entry->provenance.doc_id[0]) {
        jw_puts(&w, ",\"doc_id\":");
        jw_cstr(&w, entry->provenance.doc_id);
    }
    if (entry->provenance.doc_rev[0]) {
        jw_puts(&w, ",\"doc_rev\":");
        jw_cstr(&w, entry->provenance.doc_rev);
    }
    if (entry->provenance.compatible_prefix_sha256[0]) {
        jw_puts(&w, ",\"compatible_prefix_sha256\":");
        jw_cstr(&w, entry->provenance.compatible_prefix_sha256);
    }
    if (entry->provenance.ctx_compat_sha256[0]) {
        jw_puts(&w, ",\"ctx_compat_sha256\":");
        jw_cstr(&w, entry->provenance.ctx_compat_sha256);
    }
    if (wrap_object) jw_putc(&w, '}');

    if (out_buf && out_cap > 0u) {
        size_t nul_pos = (w.pos < out_cap) ? w.pos : (out_cap - 1u);
        out_buf[nul_pos] = '\0';
    }
    if (out_len) *out_len = w.pos;
    if (!out_buf || out_cap == 0u || w.overflow) return -1;
    return 0;
}

/* ============================================================================
 * Internal Secondary Index (Open-Addressed Hash Table w/ Backward-Shift Delete)
 * ============================================================================ */

static uint64_t fnv1a_mix_str(uint64_t h, const char *s) {
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        h ^= (uint64_t)(*p);
        h *= 1099511628211ULL;
    }
    h ^= 0xFFULL;
    h *= 1099511628211ULL;
    return h;
}

static uint64_t doc_idx_hash_key(const char *tenant_id,
                                 const char *doc_id,
                                 const char *ctx_compat_sha256,
                                 const char *compatible_prefix_sha256) {
    uint64_t h = 14695981039346656037ULL;
    h = fnv1a_mix_str(h, tenant_id);
    h = fnv1a_mix_str(h, doc_id);
    h = fnv1a_mix_str(h, ctx_compat_sha256);
    h = fnv1a_mix_str(h, compatible_prefix_sha256);
    return h;
}

static uint64_t doc_idx_entry_hash(const TriPiMkkvCacheEntry *e) {
    return doc_idx_hash_key(e->tenant_id,
                            e->provenance.doc_id,
                            e->provenance.ctx_compat_sha256,
                            e->provenance.compatible_prefix_sha256);
}

static bool doc_idx_matches(const TriPiMkkvCacheEntry *e,
                            const char *tenant_id,
                            const char *doc_id,
                            const char *ctx_compat_sha256,
                            const char *compatible_prefix_sha256) {
    return e != NULL &&
           e->in_cache &&
           e->in_doc_index &&
           e->provenance.provenance_trust == TRIPI_MKKV_PROV_SERVER_VERIFIED &&
           strcmp(e->tenant_id, tenant_id) == 0 &&
           strcmp(e->provenance.doc_id, doc_id) == 0 &&
           strcmp(e->provenance.ctx_compat_sha256, ctx_compat_sha256) == 0 &&
           strcmp(e->provenance.compatible_prefix_sha256, compatible_prefix_sha256) == 0;
}

static TriPiMkkvCacheEntry *doc_idx_find_locked(const TriPiMkkvCache *c,
                                                const char *tenant_id,
                                                const char *doc_id,
                                                const char *ctx_compat_sha256,
                                                const char *compatible_prefix_sha256) {
    if (!c || !c->doc_idx || c->doc_idx_cap == 0u || c->doc_idx_count == 0u) return NULL;
    size_t mask = c->doc_idx_cap - 1u;
    size_t idx = (size_t)(doc_idx_hash_key(tenant_id, doc_id, ctx_compat_sha256,
                                           compatible_prefix_sha256) & mask);
    for (size_t step = 0; step < c->doc_idx_cap; step++) {
        TriPiMkkvCacheEntry *e = c->doc_idx[idx];
        if (!e) return NULL;
        if (doc_idx_matches(e, tenant_id, doc_id, ctx_compat_sha256, compatible_prefix_sha256)) {
            return e;
        }
        idx = (idx + 1u) & mask;
    }
    return NULL;
}

static void doc_idx_insert_locked(TriPiMkkvCache *c, TriPiMkkvCacheEntry *e) {
    if (!c || !c->doc_idx || !entry_eligible_for_doc_index(e) || e->in_doc_index) return;
    size_t mask = c->doc_idx_cap - 1u;
    size_t idx = (size_t)(doc_idx_entry_hash(e) & mask);
    for (size_t step = 0; step < c->doc_idx_cap; step++) {
        if (!c->doc_idx[idx]) {
            c->doc_idx[idx] = e;
            e->in_doc_index = true;
            c->doc_idx_count++;
            return;
        }
        idx = (idx + 1u) & mask;
    }
}

static void doc_idx_remove_locked(TriPiMkkvCache *c, TriPiMkkvCacheEntry *e) {
    if (!c || !c->doc_idx || !e || !e->in_doc_index) return;
    size_t mask = c->doc_idx_cap - 1u;
    size_t idx = (size_t)(doc_idx_entry_hash(e) & mask);
    size_t found = c->doc_idx_cap;
    for (size_t step = 0; step < c->doc_idx_cap; step++) {
        if (!c->doc_idx[idx]) break;
        if (c->doc_idx[idx] == e) {
            found = idx;
            break;
        }
        idx = (idx + 1u) & mask;
    }
    e->in_doc_index = false;
    if (found == c->doc_idx_cap) return;
    if (c->doc_idx_count > 0u) c->doc_idx_count--;

    size_t hole = found;
    size_t cur = (hole + 1u) & mask;
    while (c->doc_idx[cur] != NULL) {
        size_t home = (size_t)(doc_idx_entry_hash(c->doc_idx[cur]) & mask);
        size_t dist_cur  = (cur - home) & mask;
        size_t dist_hole = (hole - home) & mask;
        if (dist_hole < dist_cur) {
            c->doc_idx[hole] = c->doc_idx[cur];
            hole = cur;
        }
        cur = (cur + 1u) & mask;
    }
    c->doc_idx[hole] = NULL;
}

/* ============================================================================
 * Internal Cache Entry & Slot Helpers
 * ============================================================================ */

static void entry_free(TriPiMkkvCacheEntry *e) {
    if (!e) return;
    free(e->blob);
    free(e);
}

static void entry_free_list(TriPiMkkvCacheEntry *head) {
    while (head) {
        TriPiMkkvCacheEntry *next = head->free_next;
        head->free_next = NULL;
        entry_free(head);
        head = next;
    }
}

static void hydrated_page_free(TriPiMkkvHydratedPage *p) {
    if (!p) return;
    free(p->slab);
    free(p);
}

static void hydrated_page_free_list(TriPiMkkvHydratedPage *head) {
    while (head) {
        TriPiMkkvHydratedPage *next = head->free_next;
        head->free_next = NULL;
        hydrated_page_free(head);
        head = next;
    }
}

static uint64_t f64_canon_bits(double v) {
    if (v == 0.0) v = 0.0;
    uint64_t bits = 0ULL;
    memcpy(&bits, &v, sizeof(bits));
    return bits;
}

static void hydrated_unlink_slot_locked(TriPiMkkvCache *c, size_t idx,
                                        TriPiMkkvHydratedPage **free_head) {
    TriPiMkkvHydratedPage *p = c->hydrated_slots[idx];
    if (!p) return;
    c->hydrated_slots[idx] = NULL;
    p->in_cache = false;
    if (c->hydrated_used_bytes >= p->total_bytes) {
        c->hydrated_used_bytes -= p->total_bytes;
    } else {
        c->hydrated_used_bytes = 0u;
    }
    if (c->hydrated_n_entries > 0u) c->hydrated_n_entries--;
    if (p->refcount == 0) {
        p->free_next = *free_head;
        *free_head = p;
    }
}

static bool hydrated_evict_one_lru_locked(TriPiMkkvCache *c,
                                          TriPiMkkvHydratedPage **free_head) {
    int best = -1;
    uint64_t best_seq = UINT64_MAX;
    for (size_t i = 0u; i < c->hydrated_slot_cap; i++) {
        TriPiMkkvHydratedPage *p = c->hydrated_slots[i];
        if (!p || p->refcount > 0) continue;
        if (p->lru_seq < best_seq) {
            best_seq = p->lru_seq;
            best = (int)i;
        }
    }
    if (best < 0) return false;
    hydrated_unlink_slot_locked(c, (size_t)best, free_head);
    c->hydrated_evictions++;
    return true;
}

static size_t hydrated_clear_locked(TriPiMkkvCache *c, TriPiMkkvHydratedPage **free_head) {
    size_t removed = 0u;
    for (size_t i = 0u; i < c->hydrated_slot_cap; i++) {
        if (c->hydrated_slots[i]) {
            hydrated_unlink_slot_locked(c, i, free_head);
            removed++;
        }
    }
    c->hydrated_invalidations += (uint64_t)removed;
    return removed;
}

static size_t hydrated_wipe_tenant_locked(TriPiMkkvCache *c, const char *tenant_id,
                                          TriPiMkkvHydratedPage **free_head) {
    size_t removed = 0u;
    for (size_t i = 0u; i < c->hydrated_slot_cap; i++) {
        TriPiMkkvHydratedPage *p = c->hydrated_slots[i];
        if (p && strcmp(p->tenant_id, tenant_id) == 0) {
            hydrated_unlink_slot_locked(c, i, free_head);
            removed++;
        }
    }
    c->hydrated_invalidations += (uint64_t)removed;
    return removed;
}

static size_t hydrated_wipe_tenant_sha_locked(TriPiMkkvCache *c, const char *tenant_id,
                                              const char *sha256,
                                              TriPiMkkvHydratedPage **free_head) {
    size_t removed = 0u;
    for (size_t i = 0u; i < c->hydrated_slot_cap; i++) {
        TriPiMkkvHydratedPage *p = c->hydrated_slots[i];
        if (p && strcmp(p->tenant_id, tenant_id) == 0 && strcmp(p->content_sha256, sha256) == 0) {
            hydrated_unlink_slot_locked(c, i, free_head);
            removed++;
        }
    }
    c->hydrated_invalidations += (uint64_t)removed;
    return removed;
}

static size_t hydrated_wipe_model_locked(TriPiMkkvCache *c, const char *model_fp, bool invert,
                                         TriPiMkkvHydratedPage **free_head) {
    size_t removed = 0u;
    for (size_t i = 0u; i < c->hydrated_slot_cap; i++) {
        TriPiMkkvHydratedPage *p = c->hydrated_slots[i];
        if (!p) continue;
        bool eq = (strcmp(p->model_fp, model_fp) == 0);
        if (invert ? !eq : eq) {
            hydrated_unlink_slot_locked(c, i, free_head);
            removed++;
        }
    }
    c->hydrated_invalidations += (uint64_t)removed;
    return removed;
}

static int hydrated_find_slot_locked(const TriPiMkkvCache *c,
                                     const char *tenant_id,
                                     const char *content_sha256,
                                     uint32_t content_crc32,
                                     int64_t delta_pos,
                                     int32_t rope_dim,
                                     uint64_t rope_base_bits,
                                     const char *model_fp) {
    const char *mfp = model_fp ? model_fp : "";
    for (size_t i = 0u; i < c->hydrated_slot_cap; i++) {
        TriPiMkkvHydratedPage *p = c->hydrated_slots[i];
        if (p &&
            p->content_crc32 == content_crc32 &&
            p->delta_pos == delta_pos &&
            p->rope_dim == rope_dim &&
            p->rope_base_bits == rope_base_bits &&
            strcmp(p->tenant_id, tenant_id) == 0 &&
            strcmp(p->content_sha256, content_sha256) == 0 &&
            strcmp(p->model_fp, mfp) == 0) {
            return (int)i;
        }
    }
    return -1;
}

static bool provenance_equal(const TriPiMkkvProvenance *a, const TriPiMkkvProvenance *b) {
    return a->provenance_trust      == b->provenance_trust &&
           a->pos_policy            == b->pos_policy &&
           a->pos_offset            == b->pos_offset &&
           a->captured_token_origin == b->captured_token_origin &&
           strcmp(a->model_fp, b->model_fp) == 0 &&
           strcmp(a->doc_id, b->doc_id) == 0 &&
           strcmp(a->doc_rev, b->doc_rev) == 0 &&
           strcmp(a->compatible_prefix_sha256, b->compatible_prefix_sha256) == 0 &&
           strcmp(a->ctx_compat_sha256, b->ctx_compat_sha256) == 0;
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

/* Single authoritative unlink path for primary slots AND secondary index.
 * Unreferenced entries are pushed onto *free_head for lock-free deallocation;
 * referenced entries remain safely readable until their final release(). */
static void unlink_slot_locked(TriPiMkkvCache *c, size_t slot_idx,
                               TriPiMkkvCacheEntry **free_head) {
    TriPiMkkvCacheEntry *e = c->slots[slot_idx];
    if (!e) return;
    doc_idx_remove_locked(c, e);
    c->slots[slot_idx] = NULL;
    e->in_cache = false;
    c->used_bytes -= e->len;
    c->n_entries--;
    if (e->refcount == 0) {
        e->free_next = *free_head;
        *free_head = e;
    }
}

static bool evict_one_lru_locked(TriPiMkkvCache *c, TriPiMkkvCacheEntry **free_head) {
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
    if (best < 0) return false;
    unlink_slot_locked(c, (size_t)best, free_head);
    c->evictions++;
    return true;
}

static size_t next_pow2_min16(size_t v) {
    size_t cap = 16u;
    while (cap < v && cap <= (SIZE_MAX >> 1)) cap <<= 1;
    return cap;
}

static void path_meta_entry_free(TriPiMkkvPathMetaEntry *e) {
    if (!e) return;
    free(e->canonical_path);
    free(e);
}

static size_t path_meta_clear_locked(TriPiMkkvCache *c) {
    size_t removed = 0u;
    c->path_meta_generation++;
    for (size_t i = 0u; i < c->path_meta_slot_cap; i++) {
        if (c->path_meta_slots && c->path_meta_slots[i]) {
            path_meta_entry_free(c->path_meta_slots[i]);
            c->path_meta_slots[i] = NULL;
            removed++;
        }
    }
    c->path_meta_n_entries = 0u;
    return removed;
}

static size_t path_meta_wipe_tenant_locked(TriPiMkkvCache *c, const char *tenant_id) {
    size_t removed = 0u;
    c->path_meta_generation++;
    for (size_t i = 0u; i < c->path_meta_slot_cap; i++) {
        TriPiMkkvPathMetaEntry *e = c->path_meta_slots ? c->path_meta_slots[i] : NULL;
        if (e && strcmp(e->tenant_id, tenant_id) == 0) {
            path_meta_entry_free(e);
            c->path_meta_slots[i] = NULL;
            if (c->path_meta_n_entries > 0u) c->path_meta_n_entries--;
            removed++;
        }
    }
    return removed;
}

static size_t path_meta_wipe_model_locked(TriPiMkkvCache *c, const char *model_fp, bool keep_matching) {
    size_t removed = 0u;
    c->path_meta_generation++;
    for (size_t i = 0u; i < c->path_meta_slot_cap; i++) {
        TriPiMkkvPathMetaEntry *e = c->path_meta_slots ? c->path_meta_slots[i] : NULL;
        if (!e) continue;
        bool eq = (strcmp(e->model_fp, model_fp) == 0);
        if (keep_matching ? !eq : eq) {
            path_meta_entry_free(e);
            c->path_meta_slots[i] = NULL;
            if (c->path_meta_n_entries > 0u) c->path_meta_n_entries--;
            removed++;
        }
    }
    return removed;
}

static void cache_final_free(TriPiMkkvCache *cache) {
    if (cache->path_meta_slots) {
        for (size_t i = 0u; i < cache->path_meta_slot_cap; i++) {
            path_meta_entry_free(cache->path_meta_slots[i]);
        }
        free(cache->path_meta_slots);
    }
    free(cache->slots);
    free(cache->doc_idx);
    free(cache->hydrated_slots);
    pthread_mutex_destroy(&cache->mu);
    free(cache);
}

/* ============================================================================
 * Public Cache Lifecycle & Operations
 * ============================================================================ */

TriPiMkkvCache *tripi_mkkv_cache_create(size_t max_bytes, size_t max_entries) {
    if (max_bytes == 0u) max_bytes = TRIPI_MKKV_CACHE_DEFAULT_MAX_BYTES;
    if (max_entries == 0u) max_entries = TRIPI_MKKV_CACHE_DEFAULT_MAX_ENTRIES;
    if (max_entries > (SIZE_MAX / 4u)) return NULL;

    TriPiMkkvCache *c = (TriPiMkkvCache *)calloc(1, sizeof(TriPiMkkvCache));
    if (!c) return NULL;
    c->slots = (TriPiMkkvCacheEntry **)calloc(max_entries, sizeof(TriPiMkkvCacheEntry *));
    size_t idx_cap = next_pow2_min16(max_entries * 2u);
    c->doc_idx = (TriPiMkkvCacheEntry **)calloc(idx_cap, sizeof(TriPiMkkvCacheEntry *));
    size_t hyd_cap = TRIPI_MKKV_HYDRATED_DEFAULT_MAX_ENTRIES;
    c->hydrated_slots = (TriPiMkkvHydratedPage **)calloc(hyd_cap, sizeof(TriPiMkkvHydratedPage *));
    size_t pm_cap = TRIPI_MKKV_PATH_META_DEFAULT_MAX_ENTRIES;
    c->path_meta_slots = (TriPiMkkvPathMetaEntry **)calloc(pm_cap, sizeof(TriPiMkkvPathMetaEntry *));
    if (!c->slots || !c->doc_idx || !c->hydrated_slots || !c->path_meta_slots) {
        free(c->slots);
        free(c->doc_idx);
        free(c->hydrated_slots);
        free(c->path_meta_slots);
        free(c);
        return NULL;
    }
    pthread_mutex_init(&c->mu, NULL);
    c->max_bytes             = max_bytes;
    c->max_entries           = max_entries;
    c->slot_cap              = max_entries;
    c->doc_idx_cap           = idx_cap;
    c->hydrated_max_bytes    = TRIPI_MKKV_HYDRATED_DEFAULT_MAX_BYTES;
    c->hydrated_max_entries  = hyd_cap;
    c->hydrated_slot_cap     = hyd_cap;
    c->path_meta_max_entries = pm_cap;
    c->path_meta_slot_cap    = pm_cap;
    return c;
}

void tripi_mkkv_cache_destroy(TriPiMkkvCache *cache) {
    if (!cache) return;
    TriPiMkkvCacheEntry *to_free = NULL;
    TriPiMkkvHydratedPage *hyd_to_free = NULL;
    bool free_cache = false;

    pthread_mutex_lock(&cache->mu);
    if (cache->destroying) {
        pthread_mutex_unlock(&cache->mu);
        return;
    }
    cache->destroying = true;
    cache->active_model_fp[0] = '\0';
    for (size_t i = 0; i < cache->slot_cap; i++) {
        if (cache->slots[i]) {
            unlink_slot_locked(cache, i, &to_free);
        }
    }
    (void)hydrated_clear_locked(cache, &hyd_to_free);
    (void)path_meta_clear_locked(cache);
    free_cache = (cache->active_refs == 0u && cache->hydrated_active_refs == 0u);
    pthread_mutex_unlock(&cache->mu);

    entry_free_list(to_free);
    hydrated_page_free_list(hyd_to_free);
    if (free_cache) {
        cache_final_free(cache);
    }
}

size_t tripi_mkkv_cache_active_refs(TriPiMkkvCache *cache) {
    if (!cache) return 0u;
    pthread_mutex_lock(&cache->mu);
    size_t n = cache->active_refs + cache->hydrated_active_refs;
    pthread_mutex_unlock(&cache->mu);
    return n;
}

static int normalize_and_validate_meta(const TriPiMkkvPutMeta *meta,
                                       bool page_has_local,
                                       TriPiMkkvProvenance *out) {
    tripi_mkkv_put_meta_init(out);
    if (!meta) return 0;

    if (!trust_enum_valid(meta->provenance_trust)) return -1;
    if (!pos_policy_valid(meta->pos_policy)) return -1;
    if (meta->pos_offset < 0) return -1;
    if (meta->captured_token_origin < 0 || meta->captured_token_origin > 9007199254740991LL) {
        return -1;
    }
    if (meta->pos_policy == TRIPI_MKKV_POS_ZERO_OFFSET_EXACT &&
        (meta->pos_offset != 0 || meta->captured_token_origin != 0)) {
        return -1;
    }
    /* Local sliding-window layers cannot be RoPE-rebased to a nonzero offset. */
    if (page_has_local &&
        (meta->pos_offset > 0 || meta->captured_token_origin > 0 ||
         meta->pos_policy == TRIPI_MKKV_POS_GLOBAL_ROPE_REBASED)) {
        return -1;
    }

    size_t mlen = bounded_strlen(meta->model_fp, TRIPI_MKKV_CACHE_MODEL_ID_MAX_LEN);
    size_t dlen = bounded_strlen(meta->doc_id, TRIPI_MKKV_CACHE_DOC_ID_MAX_LEN);
    size_t rlen = bounded_strlen(meta->doc_rev, TRIPI_MKKV_CACHE_DOC_REV_MAX_LEN);
    size_t plen = bounded_strlen(meta->compatible_prefix_sha256, TRIPI_MKKV_CACHE_SHA256_HEX_LEN);
    size_t clen = bounded_strlen(meta->ctx_compat_sha256, TRIPI_MKKV_CACHE_SHA256_HEX_LEN);

    if (mlen > TRIPI_MKKV_CACHE_MODEL_ID_MAX_LEN) return -1;
    if (dlen > TRIPI_MKKV_CACHE_DOC_ID_MAX_LEN) return -1;
    if (rlen > TRIPI_MKKV_CACHE_DOC_REV_MAX_LEN) return -1;
    if (plen > TRIPI_MKKV_CACHE_SHA256_HEX_LEN) return -1;
    if (clen > TRIPI_MKKV_CACHE_SHA256_HEX_LEN) return -1;

    if (mlen > 0u && !tripi_mkkv_cache_model_fp_valid(meta->model_fp)) return -1;
    if (dlen > 0u && !tripi_mkkv_cache_doc_id_valid(meta->doc_id)) return -1;
    if (rlen > 0u && !tripi_mkkv_cache_doc_rev_valid(meta->doc_rev)) return -1;
    if (plen > 0u && !tripi_mkkv_cache_sha256_valid(meta->compatible_prefix_sha256)) return -1;
    if (clen > 0u && !tripi_mkkv_cache_sha256_valid(meta->ctx_compat_sha256)) return -1;

    if (meta->provenance_trust == TRIPI_MKKV_PROV_SERVER_VERIFIED) {
        if (mlen == 0u ||
            plen != TRIPI_MKKV_CACHE_SHA256_HEX_LEN ||
            clen != TRIPI_MKKV_CACHE_SHA256_HEX_LEN) {
            return -1;
        }
    }

    out->provenance_trust      = meta->provenance_trust;
    out->pos_policy            = meta->pos_policy;
    out->pos_offset            = meta->pos_offset;
    out->captured_token_origin = meta->captured_token_origin;
    if (mlen > 0u) memcpy(out->model_fp, meta->model_fp, mlen + 1u);
    if (dlen > 0u) memcpy(out->doc_id, meta->doc_id, dlen + 1u);
    if (rlen > 0u) memcpy(out->doc_rev, meta->doc_rev, rlen + 1u);
    if (plen > 0u) memcpy(out->compatible_prefix_sha256, meta->compatible_prefix_sha256, plen + 1u);
    if (clen > 0u) memcpy(out->ctx_compat_sha256, meta->ctx_compat_sha256, clen + 1u);
    return 0;
}

int tripi_mkkv_cache_put_ex(TriPiMkkvCache *cache,
                            const char *tenant_id,
                            const char *handle,
                            const uint8_t *blob,
                            size_t len,
                            const TriPiMkkvPutMeta *meta) {
    if (!cache || !blob || len == 0u) return TRIPI_MKKV_CACHE_ERR_INVALID;
    if (!tenant_valid(tenant_id) || !tripi_mkkv_cache_handle_valid(handle)) {
        return TRIPI_MKKV_CACHE_ERR_INVALID;
    }

    /* Strictly parse & validate MKKV binary bytes: derive scope, quant, layer mask,
     * has_local, and token count exclusively from validated bytes (never caller claims). */
    TriPiMkkvParsed mp;
    char merr[128] = {0};
    if (tripi_mkkv_parse(blob, len, &mp, merr, sizeof(merr)) != 0 ||
        tripi_mkkv_validate_numeric(&mp, merr, sizeof(merr)) != 0) {
        return TRIPI_MKKV_CACHE_ERR_INVALID;
    }
    TriPiMkkvPageSummary sum;
    tripi_mkkv_summarize_parsed(&mp, &sum);
    if (sum.n_tokens == 0u || sum.n_layers == 0u) {
        return TRIPI_MKKV_CACHE_ERR_INVALID;
    }

    TriPiMkkvProvenance norm_prov;
    if (normalize_and_validate_meta(meta, sum.has_local, &norm_prov) != 0) {
        return TRIPI_MKKV_CACHE_ERR_INVALID;
    }

    char digest[TRIPI_SHA256_HEX];
    tripi_sha256_bytes_hex(blob, len, digest);
    uint32_t content_crc32 = tripi_mkkv_crc32(blob, len);

    uint16_t max_lid = 0u;
    uint16_t hd_glob = 0u;
    uint16_t hd_swa  = 0u;
    bool unif_glob = true;
    bool unif_swa  = true;
    for (uint16_t i = 0u; i < mp.n_layers; i++) {
        const TriPiMkkvLayerView *lv = &mp.layers[i];
        if (lv->layer_id > max_lid) max_lid = lv->layer_id;
        if (lv->is_global) {
            if (hd_glob == 0u) hd_glob = lv->head_dim;
            else if (hd_glob != lv->head_dim) unif_glob = false;
        } else {
            if (hd_swa == 0u) hd_swa = lv->head_dim;
            else if (hd_swa != lv->head_dim) unif_swa = false;
        }
    }

    /* Reserve the content-addressed mkkv_ namespace (Codex R19-P1-02): any handle starting
     * with "mkkv_" must be exactly mkkv_<32 lowercase hex prefix of blob SHA-256>. */
    if (strncmp(handle, "mkkv_", 5) == 0) {
        if (strlen(handle) != 37u || memcmp(handle + 5, digest, 32u) != 0) {
            return TRIPI_MKKV_CACHE_ERR_CONFLICT;
        }
    }

    /* Oversized valid MKKV blob: still report CONFLICT if stale model_fp, handle, or verified
     * secondary key is already bound, else FULL. */
    if (len > cache->max_bytes) {
        pthread_mutex_lock(&cache->mu);
        if (cache->destroying) {
            pthread_mutex_unlock(&cache->mu);
            return TRIPI_MKKV_CACHE_ERR_INVALID;
        }
        bool conflict = (cache->active_model_fp[0] != '\0' &&
                         norm_prov.model_fp[0] != '\0' &&
                         strcmp(norm_prov.model_fp, cache->active_model_fp) != 0);
        if (!conflict) {
            conflict = (find_slot_locked(cache, tenant_id, handle) >= 0);
        }
        if (!conflict &&
            norm_prov.provenance_trust == TRIPI_MKKV_PROV_SERVER_VERIFIED &&
            norm_prov.doc_id[0] != '\0' &&
            doc_idx_find_locked(cache, tenant_id, norm_prov.doc_id,
                                norm_prov.ctx_compat_sha256,
                                norm_prov.compatible_prefix_sha256) != NULL) {
            conflict = true;
        }
        pthread_mutex_unlock(&cache->mu);
        return conflict ? TRIPI_MKKV_CACHE_ERR_CONFLICT : TRIPI_MKKV_CACHE_ERR_FULL;
    }

    /* Fast pre-check before allocating and copying large page blobs:
     * resolves idempotent re-PUTs, handle/model/doc_idx conflicts, and pinned-FULL
     * rejections with zero multi-MiB malloc+memcpy churn. The insert path still
     * re-validates under cache->mu after the lock-free copy. */
    pthread_mutex_lock(&cache->mu);
    if (cache->destroying) {
        pthread_mutex_unlock(&cache->mu);
        return TRIPI_MKKV_CACHE_ERR_INVALID;
    }
    TriPiMkkvProvenance check_prov = norm_prov;
    if (cache->active_model_fp[0] != '\0') {
        if (check_prov.model_fp[0] == '\0') {
            memcpy(check_prov.model_fp, cache->active_model_fp, sizeof(check_prov.model_fp));
        } else if (strcmp(check_prov.model_fp, cache->active_model_fp) != 0) {
            pthread_mutex_unlock(&cache->mu);
            return TRIPI_MKKV_CACHE_ERR_CONFLICT;
        }
    }
    {
        int pre_existing = find_slot_locked(cache, tenant_id, handle);
        if (pre_existing >= 0) {
            TriPiMkkvCacheEntry *old = cache->slots[pre_existing];
            if (old->len == len &&
                strcmp(old->content_sha256, digest) == 0 &&
                provenance_equal(&old->provenance, &check_prov) &&
                memcmp(old->blob, blob, len) == 0) {
                old->lru_seq = ++cache->lru_clock;
                pthread_mutex_unlock(&cache->mu);
                return TRIPI_MKKV_CACHE_OK;
            }
            pthread_mutex_unlock(&cache->mu);
            return TRIPI_MKKV_CACHE_ERR_CONFLICT;
        }
        if (check_prov.provenance_trust == TRIPI_MKKV_PROV_SERVER_VERIFIED &&
            check_prov.doc_id[0] != '\0' &&
            check_prov.ctx_compat_sha256[0] != '\0' &&
            check_prov.compatible_prefix_sha256[0] != '\0' &&
            doc_idx_find_locked(cache, tenant_id, check_prov.doc_id,
                                check_prov.ctx_compat_sha256,
                                check_prov.compatible_prefix_sha256) != NULL) {
            pthread_mutex_unlock(&cache->mu);
            return TRIPI_MKKV_CACHE_ERR_CONFLICT;
        }
        size_t pre_pinned_entries = 0u, pre_pinned_bytes = 0u;
        for (size_t i = 0; i < cache->slot_cap; i++) {
            TriPiMkkvCacheEntry *e = cache->slots[i];
            if (e && e->refcount > 0) {
                pre_pinned_entries++;
                pre_pinned_bytes += e->len;
            }
        }
        if (pre_pinned_entries + 1u > cache->max_entries ||
            pre_pinned_bytes > cache->max_bytes ||
            len > cache->max_bytes - pre_pinned_bytes) {
            pthread_mutex_unlock(&cache->mu);
            return TRIPI_MKKV_CACHE_ERR_FULL;
        }
    }
    pthread_mutex_unlock(&cache->mu);

    TriPiMkkvCacheEntry *ne = (TriPiMkkvCacheEntry *)calloc(1, sizeof(TriPiMkkvCacheEntry));
    if (!ne) return TRIPI_MKKV_CACHE_ERR_OOM;
    ne->blob = (uint8_t *)malloc(len);
    if (!ne->blob) {
        free(ne);
        return TRIPI_MKKV_CACHE_ERR_OOM;
    }
    memcpy(ne->blob, blob, len);
    strncpy(ne->tenant_id, tenant_id, sizeof(ne->tenant_id) - 1u);
    strncpy(ne->handle, handle, sizeof(ne->handle) - 1u);
    memcpy(ne->content_sha256, digest, sizeof(ne->content_sha256));
    ne->content_crc32          = content_crc32;
    ne->len                    = len;
    ne->n_tokens               = sum.n_tokens;
    ne->has_local              = sum.has_local;
    ne->numeric_validated      = true;
    ne->head_dims_uniform_glob = unif_glob;
    ne->head_dims_uniform_swa  = unif_swa;
    ne->head_dim_glob          = unif_glob ? hd_glob : 0u;
    ne->head_dim_swa           = unif_swa ? hd_swa : 0u;
    ne->max_layer_id           = max_lid;
    ne->mkkv_version           = sum.version;
    ne->is_mixed_v2            = sum.is_mixed_v2;
    ne->scope_id               = sum.scope_id;
    ne->page_quant             = sum.uniform_quant;
    ne->is_uniform_quant       = sum.is_uniform_quant;
    ne->quant_mask             = sum.quant_mask;
    ne->n_kv_heads             = sum.n_kv_heads;
    ne->n_layers               = sum.n_layers;
    ne->layer_mask             = sum.layer_mask;
    ne->provenance             = norm_prov;
    ne->refcount         = 0;
    ne->in_cache         = true;
    ne->in_doc_index     = false;
    ne->free_next        = NULL;

    TriPiMkkvCacheEntry *evicted_list = NULL;

    pthread_mutex_lock(&cache->mu);
    if (cache->destroying) {
        pthread_mutex_unlock(&cache->mu);
        entry_free(ne);
        return TRIPI_MKKV_CACHE_ERR_INVALID;
    }

    /* Inherit active cache model_fp when caller did not tag one explicitly; reject
     * stale captures tagged with an older model_fp after an active model switch. */
    if (cache->active_model_fp[0] != '\0') {
        if (ne->provenance.model_fp[0] == '\0') {
            memcpy(ne->provenance.model_fp, cache->active_model_fp,
                   sizeof(ne->provenance.model_fp));
        } else if (strcmp(ne->provenance.model_fp, cache->active_model_fp) != 0) {
            pthread_mutex_unlock(&cache->mu);
            entry_free(ne);
            return TRIPI_MKKV_CACHE_ERR_CONFLICT;
        }
    }

    /* 1. Existing (tenant_id, handle): identical bytes + identical metadata -> idempotent;
     *    different bytes OR conflicting metadata -> CONFLICT (original untouched). */
    int existing = find_slot_locked(cache, tenant_id, handle);
    if (existing >= 0) {
        TriPiMkkvCacheEntry *old = cache->slots[existing];
        if (old->len == len &&
            strcmp(old->content_sha256, digest) == 0 &&
            memcmp(old->blob, blob, len) == 0 &&
            provenance_equal(&old->provenance, &ne->provenance)) {
            old->lru_seq = ++cache->lru_clock;
            pthread_mutex_unlock(&cache->mu);
            entry_free(ne);
            return TRIPI_MKKV_CACHE_OK;
        }
        pthread_mutex_unlock(&cache->mu);
        entry_free(ne);
        return TRIPI_MKKV_CACHE_ERR_CONFLICT;
    }

    /* 2. Secondary index uniqueness for SERVER_VERIFIED auto-routable entries:
     *    conflicting registration for the same (tenant, doc_id, ctx_compat, prefix) -> CONFLICT. */
    if (entry_eligible_for_doc_index(ne)) {
        TriPiMkkvCacheEntry *dup = doc_idx_find_locked(
            cache, ne->tenant_id, ne->provenance.doc_id,
            ne->provenance.ctx_compat_sha256, ne->provenance.compatible_prefix_sha256);
        if (dup != NULL) {
            pthread_mutex_unlock(&cache->mu);
            entry_free(ne);
            return TRIPI_MKKV_CACHE_ERR_CONFLICT;
        }
    }

    /* 3. Check reclaimable unlocked capacity BEFORE committing any eviction (Codex R19-P2-01). */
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
        if (!evict_one_lru_locked(cache, &evicted_list)) {
            pthread_mutex_unlock(&cache->mu);
            entry_free_list(evicted_list);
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
        entry_free_list(evicted_list);
        entry_free(ne);
        return TRIPI_MKKV_CACHE_ERR_FULL;
    }

    ne->lru_seq = ++cache->lru_clock;
    cache->slots[free_idx] = ne;
    cache->used_bytes += len;
    cache->n_entries++;
    if (entry_eligible_for_doc_index(ne)) {
        doc_idx_insert_locked(cache, ne);
    }
    pthread_mutex_unlock(&cache->mu);

    entry_free_list(evicted_list);
    return TRIPI_MKKV_CACHE_OK;
}

int tripi_mkkv_cache_put(TriPiMkkvCache *cache,
                         const char *tenant_id,
                         const char *handle,
                         const uint8_t *blob,
                         size_t len,
                         uint32_t n_tokens,
                         bool has_local) {
    (void)has_local;
    if (n_tokens == 0u) return TRIPI_MKKV_CACHE_ERR_INVALID;
    return tripi_mkkv_cache_put_ex(cache, tenant_id, handle, blob, len, NULL);
}

TriPiMkkvCacheEntry *tripi_mkkv_cache_get_ref(TriPiMkkvCache *cache,
                                              const char *tenant_id,
                                              const char *handle) {
    if (!cache || !tenant_valid(tenant_id) || !tripi_mkkv_cache_handle_valid(handle)) {
        return NULL;
    }
    pthread_mutex_lock(&cache->mu);
    if (cache->destroying) {
        pthread_mutex_unlock(&cache->mu);
        return NULL;
    }
    int idx = find_slot_locked(cache, tenant_id, handle);
    if (idx < 0) {
        cache->misses++;
        pthread_mutex_unlock(&cache->mu);
        return NULL;
    }
    TriPiMkkvCacheEntry *e = cache->slots[idx];
    e->lru_seq = ++cache->lru_clock;
    e->refcount++;
    cache->active_refs++;
    cache->hits++;
    pthread_mutex_unlock(&cache->mu);
    return e;
}

TriPiMkkvPageRef *tripi_mkkv_cache_lookup_auto_by_doc(TriPiMkkvCache *cache,
                                                      const char *tenant_id,
                                                      const char *doc_id,
                                                      const char *ctx_compat_sha256,
                                                      const char *compatible_prefix_sha256) {
    if (!cache || !tenant_valid(tenant_id) ||
        !tripi_mkkv_cache_doc_id_valid(doc_id) ||
        !tripi_mkkv_cache_sha256_valid(ctx_compat_sha256) ||
        !tripi_mkkv_cache_sha256_valid(compatible_prefix_sha256)) {
        return NULL;
    }
    pthread_mutex_lock(&cache->mu);
    if (cache->destroying) {
        pthread_mutex_unlock(&cache->mu);
        return NULL;
    }
    TriPiMkkvCacheEntry *e = doc_idx_find_locked(
        cache, tenant_id, doc_id, ctx_compat_sha256, compatible_prefix_sha256);
    if (!e || !e->in_cache ||
        e->provenance.provenance_trust != TRIPI_MKKV_PROV_SERVER_VERIFIED) {
        cache->auto_misses++;
        pthread_mutex_unlock(&cache->mu);
        return NULL;
    }
    e->lru_seq = ++cache->lru_clock;
    e->refcount++;
    cache->active_refs++;
    cache->auto_hits++;
    pthread_mutex_unlock(&cache->mu);
    return e;
}

void tripi_mkkv_cache_release(TriPiMkkvCache *cache, TriPiMkkvCacheEntry *entry) {
    if (!cache || !entry) return;
    bool should_free_entry = false;
    bool should_free_cache = false;

    pthread_mutex_lock(&cache->mu);
    if (entry->refcount > 0) {
        entry->refcount--;
        if (cache->active_refs > 0u) cache->active_refs--;
        if (entry->refcount == 0 && !entry->in_cache) {
            should_free_entry = true;
        }
        if (cache->destroying && cache->active_refs == 0u && cache->hydrated_active_refs == 0u) {
            should_free_cache = true;
        }
    }
    pthread_mutex_unlock(&cache->mu);

    if (should_free_entry) entry_free(entry);
    if (should_free_cache) cache_final_free(cache);
}

int tripi_mkkv_cache_verify_entry_pins(const TriPiMkkvCacheEntry *entry,
                                       const TriPiMkkvDigestPins *pins,
                                       char *err,
                                       size_t err_cap) {
    if (!entry) {
        cache_set_err(err, err_cap, "null MKKV cache entry");
        return -1;
    }
    return tripi_mkkv_verify_pins(entry->content_sha256, entry->content_crc32, pins, err, err_cap);
}

TriPiMkkvCacheEntry *tripi_mkkv_cache_get_ref_verified(TriPiMkkvCache *cache,
                                                       const char *tenant_id,
                                                       const char *handle,
                                                       const TriPiMkkvDigestPins *pins,
                                                       bool *out_pin_mismatch,
                                                       char *err,
                                                       size_t err_cap) {
    if (out_pin_mismatch) *out_pin_mismatch = false;
    TriPiMkkvCacheEntry *e = tripi_mkkv_cache_get_ref(cache, tenant_id, handle);
    if (!e) return NULL;
    if (pins && tripi_mkkv_cache_verify_entry_pins(e, pins, err, err_cap) != 0) {
        if (out_pin_mismatch) *out_pin_mismatch = true;
        tripi_mkkv_cache_release(cache, e);
        return NULL;
    }
    return e;
}

int tripi_mkkv_cache_set_hydrated_limits(TriPiMkkvCache *cache,
                                         size_t max_bytes,
                                         size_t max_entries) {
    if (!cache) return -1;
    if (max_entries > (SIZE_MAX / 4u)) return -1;
    TriPiMkkvHydratedPage *to_free = NULL;

    pthread_mutex_lock(&cache->mu);
    if (cache->destroying) {
        pthread_mutex_unlock(&cache->mu);
        return -1;
    }
    if (max_entries > cache->hydrated_slot_cap) {
        TriPiMkkvHydratedPage **ns = (TriPiMkkvHydratedPage **)calloc(
            max_entries, sizeof(TriPiMkkvHydratedPage *));
        if (!ns) {
            pthread_mutex_unlock(&cache->mu);
            return -1;
        }
        size_t dst = 0u;
        for (size_t i = 0u; i < cache->hydrated_slot_cap; i++) {
            if (cache->hydrated_slots[i]) ns[dst++] = cache->hydrated_slots[i];
        }
        free(cache->hydrated_slots);
        cache->hydrated_slots = ns;
        cache->hydrated_slot_cap = max_entries;
    }
    cache->hydrated_max_bytes   = max_bytes;
    cache->hydrated_max_entries = max_entries;
    while (cache->hydrated_n_entries > cache->hydrated_max_entries ||
           cache->hydrated_used_bytes > cache->hydrated_max_bytes) {
        if (!hydrated_evict_one_lru_locked(cache, &to_free)) break;
    }
    pthread_mutex_unlock(&cache->mu);

    hydrated_page_free_list(to_free);
    return 0;
}

static int hydrate_parsed_to_page_once(const char *tenant_id,
                                       const char *sha256_hex,
                                       uint32_t crc32_val,
                                       const char *model_fp,
                                       const TriPiMkkvParsed *mp,
                                       int64_t delta_pos,
                                       int rope_dim,
                                       double rope_base,
                                       TriPiMkkvHydratedPage **out_page,
                                       char *err,
                                       size_t err_cap) {
    if (out_page) *out_page = NULL;
    if (!mp || !out_page || mp->n_layers == 0u || mp->n_layers > TRIPI_MKKV_MAX_LAYERS) {
        cache_set_err(err, err_cap, "invalid parsed MKKV page for hydration");
        return -1;
    }
    const bool is_mla = (mp->scope_id == TRIPI_MKKV_SCOPE_GENERIC_MLA);
    const size_t n_planes = is_mla ? 1u : 2u;
    size_t total_elems = 0u;
    size_t layer_elems[TRIPI_MKKV_MAX_LAYERS];
    for (uint16_t i = 0u; i < mp->n_layers; i++) {
        size_t t = 0u;
        if ((size_t)mp->n_tokens > SIZE_MAX / (size_t)mp->n_kv_heads) {
            cache_set_err(err, err_cap, "hydrated FP16 page element overflow");
            return -1;
        }
        t = (size_t)mp->n_tokens * (size_t)mp->n_kv_heads;
        if (t > SIZE_MAX / (size_t)mp->layers[i].head_dim) {
            cache_set_err(err, err_cap, "hydrated FP16 page element overflow");
            return -1;
        }
        size_t le = t * (size_t)mp->layers[i].head_dim;
        if (le > (SIZE_MAX / n_planes) || (n_planes * le) > (SIZE_MAX - total_elems)) {
            cache_set_err(err, err_cap, "hydrated FP16 page slab overflow");
            return -1;
        }
        layer_elems[i] = le;
        total_elems += n_planes * le;
    }
    if (total_elems > (SIZE_MAX / sizeof(uint16_t))) {
        cache_set_err(err, err_cap, "hydrated FP16 page byte overflow");
        return -1;
    }
    size_t max_decoded = 0u;
    if (tripi_mkkv_resolve_max_decoded_bytes(&max_decoded, err, err_cap) != 0) {
        return -1;
    }
    size_t max_fp16_slab = max_decoded / 2u;
    if (max_fp16_slab == 0u) max_fp16_slab = 1u;
    size_t slab_bytes = total_elems * sizeof(uint16_t);
    if (slab_bytes == 0u || slab_bytes > max_fp16_slab) {
        size_t req_decoded = (slab_bytes <= SIZE_MAX / 2u) ? (slab_bytes * 2u) : SIZE_MAX;
        if (slab_bytes == 0u) {
            cache_set_err(err, err_cap, "hydrated FP16 page size is zero");
        } else if (req_decoded > (size_t)TRIPI_MKKV_HARD_MAX_DECODED_BYTES) {
            cache_set_err(err, err_cap,
                          "hydrated FP16 page (%zu bytes) exceeds %zu-byte ceiling (exceeds hard maximum %zu bytes decoded)",
                          slab_bytes, max_fp16_slab, (size_t)TRIPI_MKKV_HARD_MAX_DECODED_BYTES);
        } else {
            cache_set_err(err, err_cap,
                          "hydrated FP16 page (%zu bytes) exceeds %zu-byte ceiling (set TRIPI_MKKV_MAX_DECODED_BYTES or MONGRELKV_MAX_DECODED_BYTES to at least %zu to override)",
                          slab_bytes, max_fp16_slab, req_decoded);
        }
        return -1;
    }

    TriPiMkkvHydratedPage *hp = (TriPiMkkvHydratedPage *)calloc(1u, sizeof(TriPiMkkvHydratedPage));
    if (!hp) {
        cache_set_err(err, err_cap, "OOM allocating hydrated FP16 page");
        return -1;
    }
    hp->slab = (uint16_t *)malloc(slab_bytes);
    if (!hp->slab) {
        free(hp);
        cache_set_err(err, err_cap, "OOM allocating hydrated FP16 slab (%zu bytes)", slab_bytes);
        return -1;
    }

    TriPiMkkvPageSummary sum;
    tripi_mkkv_summarize_parsed(mp, &sum);

    if (tenant_id && tenant_id[0]) {
        strncpy(hp->tenant_id, tenant_id, sizeof(hp->tenant_id) - 1u);
    }
    if (sha256_hex && sha256_hex[0]) {
        memcpy(hp->content_sha256, sha256_hex, TRIPI_MKKV_CACHE_SHA256_HEX_LEN + 1u);
    }
    hp->content_crc32  = crc32_val;
    if (model_fp && model_fp[0]) {
        strncpy(hp->model_fp, model_fp, sizeof(hp->model_fp) - 1u);
    }
    hp->scope_id       = mp->scope_id;
    hp->n_kv_heads     = mp->n_kv_heads;
    hp->n_tokens       = mp->n_tokens;
    hp->n_layers       = mp->n_layers;
    hp->layer_mask     = sum.layer_mask;
    hp->has_local      = sum.has_local;
    hp->delta_pos      = delta_pos;
    hp->rope_dim       = (delta_pos != 0) ? rope_dim : 0;
    hp->rope_base      = (delta_pos != 0) ? rope_base : 0.0;
    hp->rope_base_bits = f64_canon_bits(hp->rope_base);
    hp->total_bytes    = slab_bytes;
    hp->refcount       = 1;
    hp->in_cache       = false;
    hp->cache_owned    = false;

    size_t cursor = 0u;
    for (uint16_t i = 0u; i < mp->n_layers; i++) {
        const TriPiMkkvLayerView *lv = &mp->layers[i];
        uint16_t *kptr = hp->slab + cursor;
        cursor += layer_elems[i];
        uint16_t *vptr = NULL;
        if (!is_mla) {
            vptr = hp->slab + cursor;
            cursor += layer_elems[i];
        }

        hp->layers[i].layer_id    = lv->layer_id;
        hp->layers[i].head_dim    = lv->head_dim;
        hp->layers[i].is_global   = lv->is_global;
        hp->layers[i].quant       = lv->quant;
        hp->layers[i].k_f16       = kptr;
        hp->layers[i].v_f16       = vptr;
        hp->layers[i].layer_bytes = layer_elems[i] * sizeof(uint16_t);

        int l_rope_dim = lv->is_global ? rope_dim : (int)lv->head_dim;
        if (tripi_mkkv_dequant_layer_to_f16(
                lv, mp->n_tokens, mp->n_kv_heads,
                kptr, vptr, (int32_t)mp->n_tokens,
                0, delta_pos, l_rope_dim, rope_base,
                err, err_cap) != 0) {
            hydrated_page_free(hp);
            return -1;
        }
    }
    *out_page = hp;
    return 0;
}

static int validate_hydrate_rope_params(int rope_dim, double rope_base,
                                        char *err, size_t err_cap) {
    if (rope_dim < 0 || (rope_dim % 2) != 0 || !isfinite(rope_base) || rope_base <= 1.0) {
        cache_set_err(err, err_cap, "invalid RoPE parameters (rope_dim=%d)", rope_dim);
        return -1;
    }
    return 0;
}

static int validate_hydrated_page_rope_geometry(const TriPiMkkvHydratedPage *hp,
                                                int rope_dim,
                                                int64_t delta_pos,
                                                char *err,
                                                size_t err_cap) {
    if (!hp) return -1;
    const bool is_mla = (hp->scope_id == TRIPI_MKKV_SCOPE_GENERIC_MLA);
    for (uint16_t i = 0u; i < hp->n_layers; i++) {
        const TriPiMkkvHydratedLayer *hl = &hp->layers[i];
        int hd = (int)hl->head_dim;
        if (is_mla) {
            if (rope_dim < 0 || (rope_dim % 2) != 0 || rope_dim > hd) {
                cache_set_err(err, err_cap,
                              "MKKV MLA layer %u incompatible k_pe rope_dim %d for head_dim %d",
                              (unsigned)hl->layer_id, rope_dim, hd);
                return -1;
            }
            if (hl->quant == TRIPI_MKKV_QUANT_MLA_INT4_G32_FWHT_B512 &&
                delta_pos != 0 && rope_dim > 0) {
                const int exp_kpe = (int)(TRIPI_MKKV_MLA_B512_HEAD_DIM - TRIPI_MKKV_MLA_B512_ROT_DIM);
                if (hd != (int)TRIPI_MKKV_MLA_B512_HEAD_DIM || rope_dim != exp_kpe) {
                    cache_set_err(err, err_cap,
                                  "MKKV mla_int4_g32_fwht_b512 requires head_dim=576 and k_pe rope_dim=%d",
                                  exp_kpe);
                    return -1;
                }
            }
        } else {
            int l_rope_dim = hl->is_global ? rope_dim : hd;
            if (l_rope_dim < 0 || (l_rope_dim % 2) != 0 || l_rope_dim > hd ||
                (l_rope_dim > 0 && (hd % 2) != 0)) {
                cache_set_err(err, err_cap,
                              "MKKV layer %u incompatible RoPE dim %d for head_dim %d",
                              (unsigned)hl->layer_id, l_rope_dim, hd);
                return -1;
            }
        }
    }
    return 0;
}

static int hydrate_get_or_build_common(TriPiMkkvCache *cache,
                                       const char *tenant_id,
                                       const uint8_t *blob,
                                       size_t len,
                                       const char *sha256_hex,
                                       uint32_t crc32_val,
                                       const char *explicit_model_fp,
                                       int32_t pos_offset,
                                       int64_t captured_token_origin,
                                       int rope_dim,
                                       double rope_base,
                                       const TriPiMkkvDigestPins *pins_opt,
                                       TriPiMkkvHydratedPage **out_page,
                                       bool *out_was_hit,
                                       char *err,
                                       size_t err_cap) {
    if (out_page) *out_page = NULL;
    if (out_was_hit) *out_was_hit = false;
    if (!blob || len == 0u || !out_page) {
        cache_set_err(err, err_cap, "invalid arguments to hydrated MKKV lookup");
        return -1;
    }
    if (cache && !tenant_valid(tenant_id)) {
        cache_set_err(err, err_cap, "invalid tenant_id for hydrated MKKV cache");
        return -1;
    }

    /* Security (Issue 3): enforce request-level CRC32 & SHA-256 pins fail-closed on EVERY
     * request BEFORE touching or returning any cached entry. */
    if (pins_opt && tripi_mkkv_verify_pins(sha256_hex, crc32_val, pins_opt, err, err_cap) != 0) {
        return -1;
    }

    int64_t delta_pos = 0;
    if (tripi_mkkv_compute_rope_delta_pos(pos_offset, captured_token_origin,
                                          &delta_pos, err, err_cap) != 0) {
        return -1;
    }
    if (validate_hydrate_rope_params(rope_dim, rope_base, err, err_cap) != 0) {
        return -1;
    }

    int32_t key_rope_dim = (delta_pos != 0) ? rope_dim : 0;
    double  key_rope_base = (delta_pos != 0) ? rope_base : 0.0;
    uint64_t key_rope_bits = f64_canon_bits(key_rope_base);

    char eff_model_fp[TRIPI_MKKV_CACHE_MODEL_ID_MAX_LEN + 1u];
    eff_model_fp[0] = '\0';

    if (cache) {
        pthread_mutex_lock(&cache->mu);
        if (cache->destroying) {
            pthread_mutex_unlock(&cache->mu);
            cache_set_err(err, err_cap, "MKKV cache is destroying");
            return -1;
        }
        if (explicit_model_fp && explicit_model_fp[0]) {
            strncpy(eff_model_fp, explicit_model_fp, sizeof(eff_model_fp) - 1u);
            eff_model_fp[sizeof(eff_model_fp) - 1u] = '\0';
        } else if (cache->active_model_fp[0]) {
            memcpy(eff_model_fp, cache->active_model_fp, sizeof(eff_model_fp));
        }

        int hidx = hydrated_find_slot_locked(cache, tenant_id, sha256_hex, crc32_val,
                                             delta_pos, key_rope_dim, key_rope_bits,
                                             eff_model_fp);
        if (hidx >= 0) {
            TriPiMkkvHydratedPage *hit = cache->hydrated_slots[hidx];
            if ((pos_offset > 0 || delta_pos != 0) && hit->has_local) {
                pthread_mutex_unlock(&cache->mu);
                cache_set_err(err, err_cap,
                              "MKKV nonzero pos_offset/delta_pos unsupported on scope with local SWA layers");
                return -1;
            }
            if (validate_hydrated_page_rope_geometry(hit, rope_dim, delta_pos, err, err_cap) != 0) {
                pthread_mutex_unlock(&cache->mu);
                return -1;
            }
            hit->lru_seq = ++cache->hydrated_lru_clock;
            hit->refcount++;
            cache->hydrated_active_refs++;
            cache->hydrated_hits++;
            pthread_mutex_unlock(&cache->mu);
            *out_page = hit;
            if (out_was_hit) *out_was_hit = true;
            return 0;
        }
        cache->hydrated_misses++;
        pthread_mutex_unlock(&cache->mu);
    } else if (explicit_model_fp && explicit_model_fp[0]) {
        strncpy(eff_model_fp, explicit_model_fp, sizeof(eff_model_fp) - 1u);
        eff_model_fp[sizeof(eff_model_fp) - 1u] = '\0';
    }

    /* Cache miss (or standalone): parse, validate, dequantize, and RoPE strictly ONCE. */
    TriPiMkkvParsed mp;
    if (tripi_mkkv_parse(blob, len, &mp, err, err_cap) != 0) {
        return -1;
    }
    if ((pos_offset > 0 || delta_pos != 0) && tripi_mkkv_scope_has_local(mp.scope_id)) {
        cache_set_err(err, err_cap,
                      "MKKV nonzero pos_offset/delta_pos unsupported on scope with local SWA layers");
        return -1;
    }

    TriPiMkkvHydratedPage *hp = NULL;
    if (hydrate_parsed_to_page_once(tenant_id, sha256_hex, crc32_val, eff_model_fp,
                                    &mp, delta_pos, rope_dim, rope_base,
                                    &hp, err, err_cap) != 0) {
        return -1;
    }

    if (!cache) {
        *out_page = hp;
        return 0;
    }

    TriPiMkkvHydratedPage *evicted = NULL;
    TriPiMkkvHydratedPage *ret_page = hp;
    bool hit_race = false;

    pthread_mutex_lock(&cache->mu);
    cache->hydrated_hydrate_ops++;
    if (!cache->destroying &&
        cache->hydrated_max_entries > 0u &&
        cache->hydrated_max_bytes > 0u &&
        hp->total_bytes <= cache->hydrated_max_bytes) {
        /* Handle concurrent hydration race for the same tenant+digest+delta key. */
        int dup_idx = hydrated_find_slot_locked(cache, tenant_id, sha256_hex, crc32_val,
                                                delta_pos, key_rope_dim, key_rope_bits,
                                                eff_model_fp);
        if (dup_idx >= 0) {
            TriPiMkkvHydratedPage *existing = cache->hydrated_slots[dup_idx];
            existing->lru_seq = ++cache->hydrated_lru_clock;
            existing->refcount++;
            cache->hydrated_active_refs++;
            ret_page = existing;
            hit_race = true;
        } else {
            size_t pinned_e = 0u, pinned_b = 0u;
            for (size_t i = 0u; i < cache->hydrated_slot_cap; i++) {
                TriPiMkkvHydratedPage *p = cache->hydrated_slots[i];
                if (p && p->refcount > 0) {
                    pinned_e++;
                    pinned_b += p->total_bytes;
                }
            }
            if (pinned_e + 1u <= cache->hydrated_max_entries &&
                pinned_b <= cache->hydrated_max_bytes &&
                hp->total_bytes <= cache->hydrated_max_bytes - pinned_b) {
                while (cache->hydrated_n_entries >= cache->hydrated_max_entries ||
                       cache->hydrated_used_bytes + hp->total_bytes > cache->hydrated_max_bytes) {
                    if (!hydrated_evict_one_lru_locked(cache, &evicted)) break;
                }
                int free_idx = -1;
                for (size_t i = 0u; i < cache->hydrated_slot_cap; i++) {
                    if (!cache->hydrated_slots[i]) {
                        free_idx = (int)i;
                        break;
                    }
                }
                if (free_idx >= 0 &&
                    cache->hydrated_n_entries < cache->hydrated_max_entries &&
                    cache->hydrated_used_bytes + hp->total_bytes <= cache->hydrated_max_bytes) {
                    hp->lru_seq     = ++cache->hydrated_lru_clock;
                    hp->in_cache    = true;
                    hp->cache_owned = true;
                    hp->refcount    = 1;
                    cache->hydrated_slots[free_idx] = hp;
                    cache->hydrated_used_bytes += hp->total_bytes;
                    cache->hydrated_n_entries++;
                    cache->hydrated_active_refs++;
                }
            }
        }
    }
    pthread_mutex_unlock(&cache->mu);

    hydrated_page_free_list(evicted);
    if (hit_race) {
        hydrated_page_free(hp);
    }
    *out_page = ret_page;
    return 0;
}

int tripi_mkkv_cache_get_or_hydrate_blob(TriPiMkkvCache *cache,
                                         const char *tenant_id,
                                         const uint8_t *blob,
                                         size_t len,
                                         int32_t pos_offset,
                                         int64_t captured_token_origin,
                                         int rope_dim,
                                         double rope_base,
                                         const TriPiMkkvDigestPins *pins_opt,
                                         TriPiMkkvHydratedPage **out_page,
                                         bool *out_was_hit,
                                         char *err,
                                         size_t err_cap) {
    if (out_page) *out_page = NULL;
    if (out_was_hit) *out_was_hit = false;
    if (!blob || len == 0u || !out_page) {
        cache_set_err(err, err_cap, "invalid MKKV blob for hydration");
        return -1;
    }
    char sha_hex[TRIPI_SHA256_HEX];
    tripi_sha256_bytes_hex(blob, len, sha_hex);
    uint32_t crc_val = tripi_mkkv_crc32(blob, len);
    return hydrate_get_or_build_common(cache, tenant_id, blob, len,
                                       sha_hex, crc_val, NULL,
                                       pos_offset, captured_token_origin,
                                       rope_dim, rope_base, pins_opt,
                                       out_page, out_was_hit, err, err_cap);
}

int tripi_mkkv_cache_get_or_hydrate_entry(TriPiMkkvCache *cache,
                                          const TriPiMkkvCacheEntry *entry,
                                          int32_t pos_offset,
                                          int64_t captured_token_origin,
                                          int rope_dim,
                                          double rope_base,
                                          const TriPiMkkvDigestPins *pins_opt,
                                          TriPiMkkvHydratedPage **out_page,
                                          bool *out_was_hit,
                                          char *err,
                                          size_t err_cap) {
    if (out_page) *out_page = NULL;
    if (out_was_hit) *out_was_hit = false;
    if (!entry || !entry->blob || entry->len == 0u || !out_page) {
        cache_set_err(err, err_cap, "invalid MKKV cache entry for hydration");
        return -1;
    }
    return hydrate_get_or_build_common(cache, entry->tenant_id, entry->blob, entry->len,
                                       entry->content_sha256, entry->content_crc32,
                                       entry->provenance.model_fp,
                                       pos_offset, captured_token_origin,
                                       rope_dim, rope_base, pins_opt,
                                       out_page, out_was_hit, err, err_cap);
}

static bool ct_eq_hex64(const char a[65], const char b[65]) {
    volatile uint8_t diff = 0u;
    for (size_t i = 0u; i < 64u; i++) {
        diff = (uint8_t)(diff | (uint8_t)((unsigned char)a[i] ^ (unsigned char)b[i]));
    }
    return diff == 0u && a[64] == '\0' && b[64] == '\0';
}

static int parse_strict_bool_env(const char *env_name, const char *raw,
                                 bool *out_val, char *err, size_t err_cap) {
    if (!raw || !out_val) return -1;
    if (strcmp(raw, "1") == 0 || strcmp(raw, "true") == 0 || strcmp(raw, "TRUE") == 0 ||
        strcmp(raw, "yes") == 0 || strcmp(raw, "YES") == 0 || strcmp(raw, "on") == 0 || strcmp(raw, "ON") == 0) {
        *out_val = true;
        return 0;
    }
    if (strcmp(raw, "0") == 0 || strcmp(raw, "false") == 0 || strcmp(raw, "FALSE") == 0 ||
        strcmp(raw, "no") == 0 || strcmp(raw, "NO") == 0 || strcmp(raw, "off") == 0 || strcmp(raw, "OFF") == 0) {
        *out_val = false;
        return 0;
    }
    cache_set_err(err, err_cap,
                  "invalid %s='%s': expected boolean (1/true/yes/on or 0/false/no/off)",
                  env_name, raw);
    return -1;
}

static int resolve_strict_disk_reverify(bool *out_strict, char *err, size_t err_cap) {
    if (!out_strict) return -1;
    *out_strict = false;
    const char *v1 = getenv("TRIPI_MKKV_STRICT_DISK_REVERIFY");
    const char *v2 = getenv("MONGRELKV_STRICT_DISK_REVERIFY");
    bool has1 = false, has2 = false;
    bool b1 = false, b2 = false;
    if (v1 != NULL) {
        if (parse_strict_bool_env("TRIPI_MKKV_STRICT_DISK_REVERIFY", v1, &b1, err, err_cap) != 0) {
            return -1;
        }
        has1 = true;
    }
    if (v2 != NULL) {
        if (parse_strict_bool_env("MONGRELKV_STRICT_DISK_REVERIFY", v2, &b2, err, err_cap) != 0) {
            return -1;
        }
        has2 = true;
    }
    if (has1 && has2 && b1 != b2) {
        cache_set_err(err, err_cap,
                      "conflicting strict_disk_reverify env vars TRIPI_MKKV_STRICT_DISK_REVERIFY=%d and MONGRELKV_STRICT_DISK_REVERIFY=%d",
                      b1 ? 1 : 0, b2 ? 1 : 0);
        return -1;
    }
    *out_strict = has1 ? b1 : (has2 ? b2 : false);
    return 0;
}

static TriPiMkkvFileIdentity make_file_identity(const struct stat *st) {
    TriPiMkkvFileIdentity id;
    memset(&id, 0, sizeof(id));
    id.valid = true;
    id.dev   = (uint64_t)st->st_dev;
    id.ino   = (uint64_t)st->st_ino;
    id.size  = (uint64_t)st->st_size;
#if defined(__APPLE__)
    id.mtime_sec  = (int64_t)st->st_mtimespec.tv_sec;
    id.mtime_nsec = (int64_t)st->st_mtimespec.tv_nsec;
    id.ctime_sec  = (int64_t)st->st_ctimespec.tv_sec;
    id.ctime_nsec = (int64_t)st->st_ctimespec.tv_nsec;
#else
    id.mtime_sec  = (int64_t)st->st_mtim.tv_sec;
    id.mtime_nsec = (int64_t)st->st_mtim.tv_nsec;
    id.ctime_sec  = (int64_t)st->st_ctim.tv_sec;
    id.ctime_nsec = (int64_t)st->st_ctim.tv_nsec;
#endif
    return id;
}

static bool file_identity_eq(const TriPiMkkvFileIdentity *a, const TriPiMkkvFileIdentity *b) {
    return a && b && a->valid && b->valid &&
           a->dev == b->dev &&
           a->ino == b->ino &&
           a->size == b->size &&
           a->mtime_sec == b->mtime_sec &&
           a->mtime_nsec == b->mtime_nsec &&
           a->ctime_sec == b->ctime_sec &&
           a->ctime_nsec == b->ctime_nsec;
}

static int open_confined_parent_dirfd(const char *base_dir,
                                      const char *rel_path,
                                      int *out_dir_fd,
                                      char *out_leaf,
                                      size_t leaf_cap,
                                      char *out_canon,
                                      size_t canon_cap,
                                      char *err,
                                      size_t err_cap) {
    *out_dir_fd = -1;
    out_leaf[0] = '\0';
    out_canon[0] = '\0';

    if (!base_dir || !base_dir[0] || !rel_path || !rel_path[0]) {
        cache_set_err(err, err_cap, "base_dir and rel_path must be non-empty");
        return -1;
    }
    if (rel_path[0] == '/' || rel_path[0] == '~') {
        cache_set_err(err, err_cap, "rel_path must be relative inside base_dir");
        return -1;
    }
    size_t blen = strlen(base_dir);
    size_t rlen = strlen(rel_path);
    if (blen == 0u || blen >= 2048u) {
        cache_set_err(err, err_cap, "base_dir path exceeds limit");
        return -1;
    }
    for (size_t i = 0u; i < rlen; i++) {
        if (rel_path[i] == '\\') {
            cache_set_err(err, err_cap, "backslash forbidden in MKKV rel_path");
            return -1;
        }
    }

    /* Strip trailing slashes on a local copy (preserving "/") BEFORE splitting (parent, leaf),
     * so trailing-slash symlink paths like "/dir/link/" cannot bypass final-component O_NOFOLLOW,
     * and open the final directory atomically via openat(parent_fd, leaf, O_NOFOLLOW) with zero
     * lstat -> realpath -> open TOCTOU window. */
    char base_norm[2048];
    memcpy(base_norm, base_dir, blen + 1u);
    size_t bn_len = blen;
    while (bn_len > 1u && base_norm[bn_len - 1u] == '/') {
        base_norm[--bn_len] = '\0';
    }

    int dflags = O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC;
    int cur_fd = -1;
    char real_base_buf[2048];
    size_t rblen = 0u;

    if (bn_len == 1u && base_norm[0] == '/') {
        cur_fd = open("/", dflags);
        if (cur_fd < 0) {
            cache_set_err(err, err_cap, "failed to open root base_dir safely");
            return -1;
        }
        real_base_buf[0] = '/';
        real_base_buf[1] = '\0';
        rblen = 1u;
    } else {
        const char *last_slash = strrchr(base_norm, '/');
        const char *base_leaf  = last_slash ? (last_slash + 1) : base_norm;
        if (!base_leaf[0] ||
            strcmp(base_leaf, ".") == 0 ||
            strcmp(base_leaf, "..") == 0) {
            cache_set_err(err, err_cap, "base_dir final component must not be '.' or '..'");
            return -1;
        }
        char parent_buf[2048];
        const char *parent_str = NULL;
        if (!last_slash) {
            parent_str = ".";
        } else if (last_slash == base_norm) {
            parent_str = "/";
        } else {
            size_t plen = (size_t)(last_slash - base_norm);
            while (plen > 1u && base_norm[plen - 1u] == '/') plen--;
            memcpy(parent_buf, base_norm, plen);
            parent_buf[plen] = '\0';
            parent_str = parent_buf;
        }
        char *real_parent = realpath(parent_str, NULL);
        if (!real_parent || real_parent[0] != '/') {
            free(real_parent);
            cache_set_err(err, err_cap, "failed to canonicalize base_dir parent");
            return -1;
        }
        size_t rplen = strlen(real_parent);
        while (rplen > 1u && real_parent[rplen - 1u] == '/') rplen--;
        /* Walk canonical real_parent component-by-component from "/" with O_NOFOLLOW
         * using traverse-only O_PATH/O_SEARCH flags (so execute-only 0711 ancestors work)
         * to close any post-realpath symlink-swap race before opening base_leaf. */
#if defined(O_PATH)
        int walk_flags = O_PATH | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC;
#elif defined(O_SEARCH)
        int walk_flags = O_SEARCH | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC;
#else
        int walk_flags = dflags;
#endif
        int parent_fd = open("/", walk_flags);
        if (parent_fd < 0) {
            free(real_parent);
            cache_set_err(err, err_cap, "failed to open root directory safely");
            return -1;
        }
        const char *rp = real_parent + 1;
        while (rp < real_parent + rplen) {
            while (rp < real_parent + rplen && *rp == '/') rp++;
            if (rp >= real_parent + rplen) break;
            const char *rslash = rp;
            while (rslash < real_parent + rplen && *rslash != '/') rslash++;
            size_t rseg = (size_t)(rslash - rp);
            if (rseg == 0u || rseg >= 256u ||
                (rseg == 1u && rp[0] == '.') ||
                (rseg == 2u && rp[0] == '.' && rp[1] == '.')) {
                close(parent_fd);
                free(real_parent);
                cache_set_err(err, err_cap, "unsafe canonical base_dir parent component");
                return -1;
            }
            char pcomp[256];
            memcpy(pcomp, rp, rseg);
            pcomp[rseg] = '\0';
            int next_pfd = openat(parent_fd, pcomp, walk_flags);
            int open_err = errno;
            close(parent_fd);
            if (next_pfd < 0) {
                free(real_parent);
                cache_set_err(err, err_cap,
                              (open_err == ELOOP)
                                  ? "base_dir parent component rejected by O_NOFOLLOW"
                                  : "failed to traverse base_dir parent directory");
                return -1;
            }
            parent_fd = next_pfd;
            rp = rslash;
        }
        cur_fd = openat(parent_fd, base_leaf, dflags);
        close(parent_fd);
        if (cur_fd < 0) {
            free(real_parent);
            cache_set_err(err, err_cap, "base_dir must be a real non-symlink directory");
            return -1;
        }
        int rb_n = (rplen == 1u && real_parent[0] == '/')
                 ? snprintf(real_base_buf, sizeof(real_base_buf), "/%s", base_leaf)
                 : snprintf(real_base_buf, sizeof(real_base_buf), "%.*s/%s", (int)rplen, real_parent, base_leaf);
        free(real_parent);
        if (rb_n <= 0 || (size_t)rb_n >= sizeof(real_base_buf)) {
            close(cur_fd);
            cache_set_err(err, err_cap, "canonical base_dir exceeds limit");
            return -1;
        }
        rblen = (size_t)rb_n;
    }

    size_t sep_extra = (rblen == 1u && real_base_buf[0] == '/') ? 0u : 1u;
    if (rblen + sep_extra + rlen + 1u > canon_cap) {
        close(cur_fd);
        cache_set_err(err, err_cap, "canonical MKKV path exceeds limit");
        return -1;
    }

    const char *p = rel_path;
    for (;;) {
        const char *slash = strchr(p, '/');
        size_t seg_len = slash ? (size_t)(slash - p) : strlen(p);
        if (seg_len == 0u ||
            (seg_len == 1u && p[0] == '.') ||
            (seg_len == 2u && p[0] == '.' && p[1] == '.')) {
            close(cur_fd);
            cache_set_err(err, err_cap, "unsafe path component in MKKV rel_path");
            return -1;
        }
        if (!slash) {
            if (seg_len >= leaf_cap) {
                close(cur_fd);
                cache_set_err(err, err_cap, "MKKV leaf filename too long");
                return -1;
            }
            memcpy(out_leaf, p, seg_len);
            out_leaf[seg_len] = '\0';
            break;
        }
        char comp[256];
        if (seg_len >= sizeof(comp)) {
            close(cur_fd);
            cache_set_err(err, err_cap, "MKKV directory component too long");
            return -1;
        }
        memcpy(comp, p, seg_len);
        comp[seg_len] = '\0';
        int next_fd = openat(cur_fd, comp, dflags);
        if (next_fd < 0) {
            close(cur_fd);
            cache_set_err(err, err_cap, "confined MKKV directory component rejected");
            return -1;
        }
        close(cur_fd);
        cur_fd = next_fd;
        p = slash + 1;
    }

    if (rblen == 1u && real_base_buf[0] == '/') {
        (void)snprintf(out_canon, canon_cap, "/%s", rel_path);
    } else {
        (void)snprintf(out_canon, canon_cap, "%.*s/%s", (int)rblen, real_base_buf, rel_path);
    }
    *out_dir_fd = cur_fd;
    return 0;
}

static void derive_sidecar_names(const char *leaf,
                                 char out_raw[300],
                                 char out_manifest_stem[300],
                                 char out_manifest_full[300]) {
    out_raw[0]           = '\0';
    out_manifest_stem[0] = '\0';
    out_manifest_full[0] = '\0';
    if (!leaf || !leaf[0]) return;
    size_t leaf_len = strlen(leaf);
    const char *dot = strrchr(leaf, '.');
    size_t stem_len = (dot != NULL && dot > leaf) ? (size_t)(dot - leaf) : leaf_len;

    if (stem_len + 4u < 300u) {
        memcpy(out_raw, leaf, stem_len);
        memcpy(out_raw + stem_len, ".raw", 5u);
        if (strcmp(out_raw, leaf) == 0) out_raw[0] = '\0';
    }
    if (stem_len + 14u < 300u) {
        memcpy(out_manifest_stem, leaf, stem_len);
        memcpy(out_manifest_stem + stem_len, ".manifest.json", 15u);
        if (strcmp(out_manifest_stem, leaf) == 0) out_manifest_stem[0] = '\0';
    }
    if (leaf_len + 14u < 300u) {
        memcpy(out_manifest_full, leaf, leaf_len);
        memcpy(out_manifest_full + leaf_len, ".manifest.json", 15u);
        if (strcmp(out_manifest_full, out_manifest_stem) == 0 || strcmp(out_manifest_full, leaf) == 0) {
            out_manifest_full[0] = '\0';
        }
    }
}

static int stat_optional_sidecar_at(int dir_fd,
                                    const char *name,
                                    size_t max_bytes,
                                    bool *out_present,
                                    TriPiMkkvFileIdentity *out_id,
                                    char *err,
                                    size_t err_cap) {
    *out_present = false;
    memset(out_id, 0, sizeof(*out_id));
    if (!name || !name[0]) return 0;
    struct stat st;
    if (fstatat(dir_fd, name, &st, AT_SYMLINK_NOFOLLOW) != 0) {
        if (errno == ENOENT) return 0;
        cache_set_err(err, err_cap, "confined stat failed for MKKV sidecar '%s'", name);
        return -1;
    }
    if (S_ISLNK(st.st_mode)) {
        cache_set_err(err, err_cap, "refusing symlinked MKKV sidecar '%s'", name);
        return -1;
    }
    if (!S_ISREG(st.st_mode)) {
        cache_set_err(err, err_cap, "MKKV sidecar '%s' is not a regular file", name);
        return -1;
    }
    if (st.st_size < 0 || (uint64_t)st.st_size > (uint64_t)max_bytes) {
        cache_set_err(err, err_cap, "MKKV sidecar '%s' size exceeds %zu-byte limit", name, max_bytes);
        return -1;
    }
    *out_present = true;
    *out_id = make_file_identity(&st);
    return 0;
}

static int read_confined_leaf_fd_with_id(int dir_fd,
                                         const char *leaf,
                                         size_t max_bytes,
                                         bool optional,
                                         bool allow_empty,
                                         bool is_blob,
                                         bool *out_present,
                                         uint8_t **out_buf,
                                         size_t *out_len,
                                         TriPiMkkvFileIdentity *out_id,
                                         char *err,
                                         size_t err_cap) {
    if (out_present) *out_present = false;
    *out_buf = NULL;
    *out_len = 0u;
    memset(out_id, 0, sizeof(*out_id));

    if (!leaf || !leaf[0]) {
        if (optional) return 0;
        cache_set_err(err, err_cap, "empty confined filename");
        return -1;
    }
    int fd = openat(dir_fd, leaf, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
    if (fd < 0) {
        if (optional && errno == ENOENT) return 0;
        if (errno == ELOOP) {
            cache_set_err(err, err_cap, "refusing symlinked confined MKKV file '%s'", leaf);
        } else {
            cache_set_err(err, err_cap, "failed to open confined MKKV file '%s'", leaf);
        }
        return -1;
    }
    struct stat st_pre;
    if (fstat(fd, &st_pre) != 0 || !S_ISREG(st_pre.st_mode)) {
        close(fd);
        cache_set_err(err, err_cap, "confined MKKV path '%s' must reference a regular file", leaf);
        return -1;
    }
    if (st_pre.st_size < 0 || (!allow_empty && st_pre.st_size == 0)) {
        close(fd);
        cache_set_err(err, err_cap, "confined MKKV file '%s' is empty", leaf);
        return -1;
    }
    if ((uint64_t)st_pre.st_size > (uint64_t)max_bytes) {
        close(fd);
        if (is_blob) {
            if ((uint64_t)st_pre.st_size > (uint64_t)TRIPI_MKKV_HARD_MAX_BLOB_BYTES) {
                cache_set_err(err, err_cap,
                              "MKKV page file size %llu exceeds maximum blob limit %zu (exceeds hard maximum %zu bytes)",
                              (unsigned long long)st_pre.st_size, max_bytes,
                              (size_t)TRIPI_MKKV_HARD_MAX_BLOB_BYTES);
            } else {
                cache_set_err(err, err_cap,
                              "MKKV page file size %llu exceeds maximum blob limit %zu (set TRIPI_MKKV_MAX_BLOB_BYTES or MONGRELKV_MAX_BLOB_BYTES to at least %llu to override)",
                              (unsigned long long)st_pre.st_size, max_bytes,
                              (unsigned long long)st_pre.st_size);
            }
        } else {
            cache_set_err(err, err_cap, "MKKV sidecar '%s' size %llu exceeds limit %zu",
                          leaf, (unsigned long long)st_pre.st_size, max_bytes);
        }
        return -1;
    }
    TriPiMkkvFileIdentity id_pre = make_file_identity(&st_pre);
    size_t cap = (st_pre.st_size > 0) ? (size_t)st_pre.st_size : 1u;
    uint8_t *buf = (uint8_t *)malloc(cap);
    if (!buf) {
        close(fd);
        cache_set_err(err, err_cap, "out of memory reading confined MKKV file '%s'", leaf);
        return -1;
    }
    size_t total = 0u;
    for (;;) {
        if (total == cap) {
            uint8_t probe[1];
            ssize_t nr = read(fd, probe, 1u);
            if (nr < 0) {
                if (errno == EINTR) continue;
                free(buf);
                close(fd);
                cache_set_err(err, err_cap, "I/O error reading confined MKKV file '%s'", leaf);
                return -1;
            }
            if (nr == 0) break;
            if (total + 1u > max_bytes) {
                free(buf);
                close(fd);
                if (is_blob) {
                    size_t min_need = total + 1u;
                    if (min_need > TRIPI_MKKV_HARD_MAX_BLOB_BYTES) {
                        cache_set_err(err, err_cap,
                                      "MKKV page file grew past maximum blob limit %zu (exceeds hard maximum %zu bytes)",
                                      max_bytes, (size_t)TRIPI_MKKV_HARD_MAX_BLOB_BYTES);
                    } else {
                        cache_set_err(err, err_cap,
                                      "MKKV page file grew past maximum blob limit %zu (set TRIPI_MKKV_MAX_BLOB_BYTES or MONGRELKV_MAX_BLOB_BYTES to at least %zu to override)",
                                      max_bytes, min_need);
                    }
                } else {
                    cache_set_err(err, err_cap, "MKKV sidecar '%s' grew past %zu-byte limit", leaf, max_bytes);
                }
                return -1;
            }
            size_t ncap = cap * 2u;
            if (ncap < cap || ncap > max_bytes) ncap = max_bytes;
            uint8_t *nbuf = (uint8_t *)realloc(buf, ncap);
            if (!nbuf) {
                free(buf);
                close(fd);
                cache_set_err(err, err_cap, "out of memory growing buffer for '%s'", leaf);
                return -1;
            }
            buf = nbuf;
            cap = ncap;
            buf[total++] = probe[0];
            continue;
        }
        ssize_t nr = read(fd, buf + total, cap - total);
        if (nr < 0) {
            if (errno == EINTR) continue;
            free(buf);
            close(fd);
            cache_set_err(err, err_cap, "I/O error reading confined MKKV file '%s'", leaf);
            return -1;
        }
        if (nr == 0) break;
        total += (size_t)nr;
    }
    if (!allow_empty && total == 0u) {
        free(buf);
        close(fd);
        cache_set_err(err, err_cap, "confined MKKV file '%s' is empty", leaf);
        return -1;
    }
    struct stat st_post;
    if (fstat(fd, &st_post) != 0 || !S_ISREG(st_post.st_mode)) {
        free(buf);
        close(fd);
        cache_set_err(err, err_cap, "confined MKKV file '%s' failed post-read fstat", leaf);
        return -1;
    }
    TriPiMkkvFileIdentity id_post = make_file_identity(&st_post);
    if (!file_identity_eq(&id_pre, &id_post) || (uint64_t)total != id_post.size) {
        free(buf);
        close(fd);
        cache_set_err(err, err_cap,
                      "confined MKKV file '%s' changed concurrently during read (TOCTOU mismatch)",
                      leaf);
        return -1;
    }
    close(fd);
    if (out_present) *out_present = true;
    *out_id  = id_post;
    *out_buf = buf;
    *out_len = total;
    return 0;
}

static int verify_sidecar_manifest_digests(const uint8_t *m_json,
                                           size_t m_len,
                                           const char page_sha[65],
                                           uint32_t page_crc32,
                                           bool has_raw,
                                           const uint8_t *raw_bytes,
                                           size_t raw_len,
                                           const char raw_sha[65],
                                           const uint8_t *page_bytes,
                                           size_t page_len,
                                           char *err,
                                           size_t err_cap) {
    if (!m_json || m_len == 0u) {
        cache_set_err(err, err_cap, "MKKV sidecar manifest is empty");
        return -1;
    }
    enum {
        SM_SEEN_PAGE_SHA = 1u << 0,
        SM_SEEN_PAGE_CRC = 1u << 1,
        SM_SEEN_RAW_SHA  = 1u << 2,
        SM_SEEN_COMB_SHA = 1u << 3,
        SM_SEEN_PAGE_SZ  = 1u << 4,
    };
    unsigned seen_mask = 0u;

    MkkvJsonScan sc = { (const char *)m_json, (const char *)m_json + m_len, err, err_cap };
    jscan_ws(&sc);
    if (sc.p >= sc.end || *sc.p != '{') {
        cache_set_err(err, err_cap, "MKKV sidecar manifest must be a JSON object");
        return -1;
    }
    sc.p++;
    jscan_ws(&sc);
    if (sc.p < sc.end && *sc.p == '}') {
        sc.p++;
    } else {
        for (;;) {
            jscan_ws(&sc);
            char key_buf[64];
            size_t key_len = 0u;
            bool long_key = false;
            if (jscan_string(&sc, key_buf, sizeof(key_buf), &key_len, &long_key, true) != 0) {
                if (!err || !err[0]) cache_set_err(err, err_cap, "invalid JSON key in sidecar manifest");
                return -1;
            }
            jscan_ws(&sc);
            if (sc.p >= sc.end || *sc.p != ':') {
                cache_set_err(err, err_cap, "expected ':' in sidecar manifest JSON");
                return -1;
            }
            sc.p++;
            jscan_ws(&sc);

            if (!long_key && (strcmp(key_buf, "page_sha256") == 0 || strcmp(key_buf, "sha256") == 0)) {
                if ((seen_mask & SM_SEEN_PAGE_SHA) != 0u) {
                    cache_set_err(err, err_cap, "duplicate %s key in sidecar manifest", key_buf);
                    return -1;
                }
                seen_mask |= SM_SEEN_PAGE_SHA;
                char raw_v[128];
                bool vtrunc = false;
                if (jscan_string(&sc, raw_v, sizeof(raw_v), NULL, &vtrunc, true) != 0 || vtrunc) {
                    cache_set_err(err, err_cap, "invalid %s in sidecar manifest", key_buf);
                    return -1;
                }
                char want_sha[65];
                if (tripi_mkkv_parse_sha256_hex(raw_v, want_sha) != 0) {
                    cache_set_err(err, err_cap, "malformed %s in sidecar manifest", key_buf);
                    return -1;
                }
                if (!ct_eq_hex64(want_sha, page_sha)) {
                    cache_set_err(err, err_cap, "sidecar manifest %s mismatch against MKKV page", key_buf);
                    return -1;
                }
            } else if (!long_key && (strcmp(key_buf, "page_crc32") == 0 || strcmp(key_buf, "crc32") == 0)) {
                if ((seen_mask & SM_SEEN_PAGE_CRC) != 0u) {
                    cache_set_err(err, err_cap, "duplicate %s key in sidecar manifest", key_buf);
                    return -1;
                }
                seen_mask |= SM_SEEN_PAGE_CRC;
                uint32_t want_crc = 0u;
                if (sc.p < sc.end && *sc.p == '"') {
                    char raw_v[64];
                    bool vtrunc = false;
                    if (jscan_string(&sc, raw_v, sizeof(raw_v), NULL, &vtrunc, true) != 0 || vtrunc ||
                        tripi_mkkv_parse_crc32_hex(raw_v, &want_crc) != 0) {
                        cache_set_err(err, err_cap, "malformed %s in sidecar manifest", key_buf);
                        return -1;
                    }
                } else {
                    uint64_t u = 0u;
                    if (jscan_parse_u64_exact(&sc, 0xFFFFFFFFULL, &u) != 0) {
                        cache_set_err(err, err_cap, "invalid %s in sidecar manifest", key_buf);
                        return -1;
                    }
                    want_crc = (uint32_t)u;
                }
                if (want_crc != page_crc32) {
                    cache_set_err(err, err_cap, "sidecar manifest %s mismatch against MKKV page", key_buf);
                    return -1;
                }
            } else if (!long_key && strcmp(key_buf, "raw_sha256") == 0) {
                if ((seen_mask & SM_SEEN_RAW_SHA) != 0u) {
                    cache_set_err(err, err_cap, "duplicate raw_sha256 key in sidecar manifest");
                    return -1;
                }
                seen_mask |= SM_SEEN_RAW_SHA;
                char raw_v[128];
                bool vtrunc = false;
                if (jscan_string(&sc, raw_v, sizeof(raw_v), NULL, &vtrunc, true) != 0 || vtrunc) {
                    cache_set_err(err, err_cap, "invalid raw_sha256 in sidecar manifest");
                    return -1;
                }
                char want_sha[65];
                if (tripi_mkkv_parse_sha256_hex(raw_v, want_sha) != 0) {
                    cache_set_err(err, err_cap, "malformed raw_sha256 in sidecar manifest");
                    return -1;
                }
                if (!has_raw || !ct_eq_hex64(want_sha, raw_sha)) {
                    cache_set_err(err, err_cap, "sidecar manifest raw_sha256 mismatch or missing .raw sidecar");
                    return -1;
                }
            } else if (!long_key &&
                       (strcmp(key_buf, "combined_sha256") == 0 || strcmp(key_buf, "combined_checksum") == 0)) {
                if ((seen_mask & SM_SEEN_COMB_SHA) != 0u) {
                    cache_set_err(err, err_cap, "duplicate %s key in sidecar manifest", key_buf);
                    return -1;
                }
                seen_mask |= SM_SEEN_COMB_SHA;
                char raw_v[128];
                bool vtrunc = false;
                if (jscan_string(&sc, raw_v, sizeof(raw_v), NULL, &vtrunc, true) != 0 || vtrunc) {
                    cache_set_err(err, err_cap, "invalid %s in sidecar manifest", key_buf);
                    return -1;
                }
                char want_sha[65];
                if (tripi_mkkv_parse_sha256_hex(raw_v, want_sha) != 0) {
                    cache_set_err(err, err_cap, "malformed %s in sidecar manifest", key_buf);
                    return -1;
                }
                if (!has_raw) {
                    cache_set_err(err, err_cap, "sidecar manifest %s requires sibling .raw sidecar", key_buf);
                    return -1;
                }
                TriPiSha256 sh;
                tripi_sha256_init(&sh);
                if (raw_bytes && raw_len > 0u) tripi_sha256_update(&sh, raw_bytes, raw_len);
                if (page_bytes && page_len > 0u) tripi_sha256_update(&sh, page_bytes, page_len);
                uint8_t dig[TRIPI_SHA256_BYTES];
                char got_comb[65];
                tripi_sha256_final(&sh, dig);
                tripi_sha256_hex(dig, got_comb);
                if (!ct_eq_hex64(want_sha, got_comb)) {
                    cache_set_err(err, err_cap, "sidecar manifest %s mismatch", key_buf);
                    return -1;
                }
            } else if (!long_key && (strcmp(key_buf, "page_bytes") == 0 || strcmp(key_buf, "size_bytes") == 0)) {
                if ((seen_mask & SM_SEEN_PAGE_SZ) != 0u) {
                    cache_set_err(err, err_cap, "duplicate %s key in sidecar manifest", key_buf);
                    return -1;
                }
                seen_mask |= SM_SEEN_PAGE_SZ;
                uint64_t want_sz = 0u;
                if (jscan_parse_u64_exact(&sc, (uint64_t)SIZE_MAX, &want_sz) != 0) {
                    cache_set_err(err, err_cap, "invalid %s in sidecar manifest", key_buf);
                    return -1;
                }
                if (want_sz != (uint64_t)page_len) {
                    cache_set_err(err, err_cap, "sidecar manifest %s mismatch against MKKV page", key_buf);
                    return -1;
                }
            } else {
                if (jscan_skip_value(&sc, 1u) != 0) {
                    if (!err || !err[0]) cache_set_err(err, err_cap, "invalid JSON value in sidecar manifest");
                    return -1;
                }
            }

            jscan_ws(&sc);
            if (sc.p >= sc.end) {
                cache_set_err(err, err_cap, "unterminated sidecar manifest JSON object");
                return -1;
            }
            if (*sc.p == '}') {
                sc.p++;
                break;
            }
            if (*sc.p != ',') {
                cache_set_err(err, err_cap, "expected ',' or '}' in sidecar manifest JSON");
                return -1;
            }
            sc.p++;
        }
    }
    jscan_ws(&sc);
    if (sc.p != sc.end) {
        cache_set_err(err, err_cap, "unexpected trailing data in sidecar manifest JSON");
        return -1;
    }
    if ((seen_mask & (SM_SEEN_PAGE_SHA | SM_SEEN_COMB_SHA)) == 0u) {
        cache_set_err(err, err_cap,
                      "sidecar manifest must bind MKKV page via page_sha256/sha256 or combined_sha256");
        return -1;
    }
    if (has_raw && (seen_mask & (SM_SEEN_RAW_SHA | SM_SEEN_COMB_SHA)) == 0u) {
        cache_set_err(err, err_cap,
                      "sidecar manifest must bind sibling .raw via raw_sha256 or combined_sha256");
        return -1;
    }
    return 0;
}

static bool sidecar_bundle_stat_eq(const TriPiMkkvSidecarBundle *a, const TriPiMkkvSidecarBundle *b) {
    if (!a || !b) return false;
    if (a->has_manifest != b->has_manifest) return false;
    if (a->has_manifest) {
        if (strcmp(a->manifest_leaf, b->manifest_leaf) != 0 ||
            !file_identity_eq(&a->manifest_id, &b->manifest_id)) {
            return false;
        }
    }
    if (a->has_raw != b->has_raw) return false;
    if (a->has_raw) {
        if (strcmp(a->raw_leaf, b->raw_leaf) != 0 ||
            !file_identity_eq(&a->raw_id, &b->raw_id)) {
            return false;
        }
    }
    return true;
}

static int stat_confined_mkkv_bundle_dirfd(int dir_fd,
                                           const char *leaf,
                                           size_t max_blob,
                                           TriPiMkkvFileIdentity *out_page_id,
                                           TriPiMkkvSidecarBundle *out_sidecars,
                                           char *err,
                                           size_t err_cap) {
    memset(out_page_id, 0, sizeof(*out_page_id));
    memset(out_sidecars, 0, sizeof(*out_sidecars));

    struct stat st;
    if (fstatat(dir_fd, leaf, &st, AT_SYMLINK_NOFOLLOW) != 0) {
        cache_set_err(err, err_cap, "confined stat failed for MKKV page");
        return -1;
    }
    if (S_ISLNK(st.st_mode)) {
        cache_set_err(err, err_cap, "refusing symlinked MKKV page file");
        return -1;
    }
    if (!S_ISREG(st.st_mode)) {
        cache_set_err(err, err_cap, "MKKV page path is not a regular file");
        return -1;
    }
    if (st.st_size <= 0) {
        cache_set_err(err, err_cap, "MKKV page file is empty");
        return -1;
    }
    if ((uint64_t)st.st_size > (uint64_t)max_blob) {
        if ((uint64_t)st.st_size > (uint64_t)TRIPI_MKKV_HARD_MAX_BLOB_BYTES) {
            cache_set_err(err, err_cap,
                          "MKKV page file size %llu exceeds maximum blob limit %zu (exceeds hard maximum %zu bytes)",
                          (unsigned long long)st.st_size, max_blob, (size_t)TRIPI_MKKV_HARD_MAX_BLOB_BYTES);
        } else {
            cache_set_err(err, err_cap,
                          "MKKV page file size %llu exceeds maximum blob limit %zu (set TRIPI_MKKV_MAX_BLOB_BYTES or MONGRELKV_MAX_BLOB_BYTES to at least %llu to override)",
                          (unsigned long long)st.st_size, max_blob, (unsigned long long)st.st_size);
        }
        return -1;
    }
    *out_page_id = make_file_identity(&st);

    char raw_name[300], m_stem[300], m_full[300];
    derive_sidecar_names(leaf, raw_name, m_stem, m_full);

    if (m_stem[0]) {
        if (stat_optional_sidecar_at(dir_fd, m_stem, TRIPI_MKKV_MAX_MANIFEST_BYTES,
                                     &out_sidecars->has_manifest, &out_sidecars->manifest_id,
                                     err, err_cap) != 0) {
            return -1;
        }
        if (out_sidecars->has_manifest) {
            snprintf(out_sidecars->manifest_leaf, sizeof(out_sidecars->manifest_leaf), "%s", m_stem);
        }
    }
    if (!out_sidecars->has_manifest && m_full[0]) {
        if (stat_optional_sidecar_at(dir_fd, m_full, TRIPI_MKKV_MAX_MANIFEST_BYTES,
                                     &out_sidecars->has_manifest, &out_sidecars->manifest_id,
                                     err, err_cap) != 0) {
            return -1;
        }
        if (out_sidecars->has_manifest) {
            snprintf(out_sidecars->manifest_leaf, sizeof(out_sidecars->manifest_leaf), "%s", m_full);
        }
    }
    if (raw_name[0]) {
        if (stat_optional_sidecar_at(dir_fd, raw_name, max_blob,
                                     &out_sidecars->has_raw, &out_sidecars->raw_id,
                                     err, err_cap) != 0) {
            return -1;
        }
        if (out_sidecars->has_raw) {
            if (!out_sidecars->has_manifest) {
                cache_set_err(err, err_cap,
                              "orphan MKKV .raw sidecar '%s' requires sibling .manifest.json",
                              raw_name);
                return -1;
            }
            snprintf(out_sidecars->raw_leaf, sizeof(out_sidecars->raw_leaf), "%s", raw_name);
        }
    }
    return 0;
}

static bool verify_sidecar_digests_on_stat_hit(int dir_fd,
                                               size_t max_blob,
                                               const TriPiMkkvSidecarBundle *expected,
                                               char *err,
                                               size_t err_cap) {
    if (expected->has_manifest) {
        bool present = false;
        uint8_t *mb = NULL;
        size_t ml = 0u;
        TriPiMkkvFileIdentity mid;
        if (read_confined_leaf_fd_with_id(dir_fd, expected->manifest_leaf,
                                          TRIPI_MKKV_MAX_MANIFEST_BYTES, false, false, false,
                                          &present, &mb, &ml, &mid, err, err_cap) != 0) {
            return false;
        }
        char msha[65];
        tripi_sha256_bytes_hex(mb, ml, msha);
        free(mb);
        if (!present || !file_identity_eq(&mid, &expected->manifest_id) ||
            !ct_eq_hex64(msha, expected->manifest_sha256)) {
            return false;
        }
    }
    if (expected->has_raw) {
        bool present = false;
        uint8_t *rb = NULL;
        size_t rl = 0u;
        TriPiMkkvFileIdentity rid;
        if (read_confined_leaf_fd_with_id(dir_fd, expected->raw_leaf,
                                          max_blob, false, true, false,
                                          &present, &rb, &rl, &rid, err, err_cap) != 0) {
            return false;
        }
        char rsha[65];
        tripi_sha256_bytes_hex(rb, rl, rsha);
        free(rb);
        if (!present || !file_identity_eq(&rid, &expected->raw_id) ||
            !ct_eq_hex64(rsha, expected->raw_sha256)) {
            return false;
        }
    }
    return true;
}

static int read_confined_mkkv_bundle_with_id(const char *base_dir,
                                             const char *rel_path,
                                             size_t max_blob,
                                             uint8_t **out_blob,
                                             size_t *out_len,
                                             char *out_canon,
                                             size_t canon_cap,
                                             TriPiMkkvFileIdentity *out_id,
                                             TriPiMkkvSidecarBundle *out_sidecars,
                                             uint8_t **out_manifest_bytes,
                                             size_t *out_manifest_len,
                                             uint8_t **out_raw_bytes,
                                             size_t *out_raw_len,
                                             char *err,
                                             size_t err_cap) {
    *out_blob = NULL;
    *out_len = 0u;
    memset(out_id, 0, sizeof(*out_id));
    memset(out_sidecars, 0, sizeof(*out_sidecars));
    *out_manifest_bytes = NULL;
    *out_manifest_len   = 0u;
    *out_raw_bytes      = NULL;
    *out_raw_len        = 0u;

    int dir_fd = -1;
    char leaf[256];
    if (open_confined_parent_dirfd(base_dir, rel_path, &dir_fd,
                                   leaf, sizeof(leaf), out_canon, canon_cap,
                                   err, err_cap) != 0) {
        return -1;
    }

    bool page_present = false;
    if (read_confined_leaf_fd_with_id(dir_fd, leaf, max_blob, false, false, true,
                                      &page_present, out_blob, out_len, out_id,
                                      err, err_cap) != 0) {
        close(dir_fd);
        return -1;
    }

    char raw_name[300], m_stem[300], m_full[300];
    derive_sidecar_names(leaf, raw_name, m_stem, m_full);

    if (m_stem[0]) {
        if (read_confined_leaf_fd_with_id(dir_fd, m_stem, TRIPI_MKKV_MAX_MANIFEST_BYTES,
                                          true, false, false,
                                          &out_sidecars->has_manifest,
                                          out_manifest_bytes, out_manifest_len,
                                          &out_sidecars->manifest_id, err, err_cap) != 0) {
            close(dir_fd);
            free(*out_blob); *out_blob = NULL; *out_len = 0u;
            return -1;
        }
        if (out_sidecars->has_manifest) {
            snprintf(out_sidecars->manifest_leaf, sizeof(out_sidecars->manifest_leaf), "%s", m_stem);
            tripi_sha256_bytes_hex(*out_manifest_bytes, *out_manifest_len, out_sidecars->manifest_sha256);
        }
    }
    if (!out_sidecars->has_manifest && m_full[0]) {
        if (read_confined_leaf_fd_with_id(dir_fd, m_full, TRIPI_MKKV_MAX_MANIFEST_BYTES,
                                          true, false, false,
                                          &out_sidecars->has_manifest,
                                          out_manifest_bytes, out_manifest_len,
                                          &out_sidecars->manifest_id, err, err_cap) != 0) {
            close(dir_fd);
            free(*out_blob); *out_blob = NULL; *out_len = 0u;
            return -1;
        }
        if (out_sidecars->has_manifest) {
            snprintf(out_sidecars->manifest_leaf, sizeof(out_sidecars->manifest_leaf), "%s", m_full);
            tripi_sha256_bytes_hex(*out_manifest_bytes, *out_manifest_len, out_sidecars->manifest_sha256);
        }
    }
    if (raw_name[0]) {
        if (read_confined_leaf_fd_with_id(dir_fd, raw_name, max_blob,
                                          true, true, false,
                                          &out_sidecars->has_raw,
                                          out_raw_bytes, out_raw_len,
                                          &out_sidecars->raw_id, err, err_cap) != 0) {
            close(dir_fd);
            free(*out_manifest_bytes); *out_manifest_bytes = NULL; *out_manifest_len = 0u;
            free(*out_blob); *out_blob = NULL; *out_len = 0u;
            return -1;
        }
        if (out_sidecars->has_raw) {
            snprintf(out_sidecars->raw_leaf, sizeof(out_sidecars->raw_leaf), "%s", raw_name);
            tripi_sha256_bytes_hex(*out_raw_bytes, *out_raw_len, out_sidecars->raw_sha256);
        }
    }

    close(dir_fd);
    return 0;
}

static int path_meta_find_slot_locked(const TriPiMkkvCache *c,
                                      const char *tenant_id,
                                      const char *canonical_path,
                                      const char *model_fp) {
    if (!c->path_meta_slots) return -1;
    for (size_t i = 0u; i < c->path_meta_slot_cap; i++) {
        TriPiMkkvPathMetaEntry *e = c->path_meta_slots[i];
        if (e &&
            strcmp(e->tenant_id, tenant_id) == 0 &&
            strcmp(e->model_fp, model_fp) == 0 &&
            strcmp(e->canonical_path, canonical_path) == 0) {
            return (int)i;
        }
    }
    return -1;
}

static void path_meta_insert_locked(TriPiMkkvCache *c,
                                    const char *tenant_id,
                                    const char *canonical_path,
                                    const char *model_fp,
                                    const TriPiMkkvFileIdentity *fid,
                                    const TriPiMkkvSidecarBundle *sidecars,
                                    const char sha256_hex[65],
                                    uint32_t crc32_val,
                                    uint8_t scope_id,
                                    bool has_local,
                                    uint32_t n_tokens) {
    if (c->destroying || c->path_meta_max_entries == 0u || !c->path_meta_slots) return;
    int existing = path_meta_find_slot_locked(c, tenant_id, canonical_path, model_fp);
    if (existing >= 0) {
        TriPiMkkvPathMetaEntry *e = c->path_meta_slots[existing];
        e->file_id       = *fid;
        if (sidecars) e->sidecars = *sidecars;
        else          memset(&e->sidecars, 0, sizeof(e->sidecars));
        memcpy(e->content_sha256, sha256_hex, 65u);
        e->content_crc32 = crc32_val;
        e->scope_id      = scope_id;
        e->has_local     = has_local;
        e->n_tokens      = n_tokens;
        e->lru_seq       = ++c->path_meta_lru_clock;
        return;
    }
    int free_idx = -1;
    if (c->path_meta_n_entries < c->path_meta_max_entries) {
        for (size_t i = 0u; i < c->path_meta_slot_cap; i++) {
            if (!c->path_meta_slots[i]) {
                free_idx = (int)i;
                break;
            }
        }
    }
    if (free_idx < 0) {
        /* Evict LRU path-meta entry. */
        int best = -1;
        uint64_t best_seq = UINT64_MAX;
        for (size_t i = 0u; i < c->path_meta_slot_cap; i++) {
            TriPiMkkvPathMetaEntry *e = c->path_meta_slots[i];
            if (e && e->lru_seq < best_seq) {
                best_seq = e->lru_seq;
                best = (int)i;
            }
        }
        if (best < 0) return;
        path_meta_entry_free(c->path_meta_slots[best]);
        c->path_meta_slots[best] = NULL;
        if (c->path_meta_n_entries > 0u) c->path_meta_n_entries--;
        free_idx = best;
    }
    TriPiMkkvPathMetaEntry *ne = (TriPiMkkvPathMetaEntry *)calloc(1, sizeof(TriPiMkkvPathMetaEntry));
    if (!ne) return;
    size_t plen = strlen(canonical_path);
    ne->canonical_path = (char *)malloc(plen + 1u);
    if (!ne->canonical_path) {
        free(ne);
        return;
    }
    memcpy(ne->canonical_path, canonical_path, plen + 1u);
    strncpy(ne->tenant_id, tenant_id, sizeof(ne->tenant_id) - 1u);
    strncpy(ne->model_fp, model_fp, sizeof(ne->model_fp) - 1u);
    ne->file_id       = *fid;
    if (sidecars) ne->sidecars = *sidecars;
    memcpy(ne->content_sha256, sha256_hex, 65u);
    ne->content_crc32 = crc32_val;
    ne->scope_id      = scope_id;
    ne->has_local     = has_local;
    ne->n_tokens      = n_tokens;
    ne->lru_seq       = ++c->path_meta_lru_clock;
    c->path_meta_slots[free_idx] = ne;
    c->path_meta_n_entries++;
}

int tripi_mkkv_cache_set_path_meta_limit(TriPiMkkvCache *cache, size_t max_entries) {
    if (!cache || max_entries > (SIZE_MAX / sizeof(TriPiMkkvPathMetaEntry *))) return -1;
    pthread_mutex_lock(&cache->mu);
    if (cache->destroying) {
        pthread_mutex_unlock(&cache->mu);
        return -1;
    }
    if (max_entries > cache->path_meta_slot_cap) {
        TriPiMkkvPathMetaEntry **nslots = (TriPiMkkvPathMetaEntry **)calloc(
            max_entries, sizeof(TriPiMkkvPathMetaEntry *));
        if (!nslots) {
            pthread_mutex_unlock(&cache->mu);
            return -1;
        }
        size_t w = 0u;
        for (size_t i = 0u; i < cache->path_meta_slot_cap; i++) {
            if (cache->path_meta_slots[i]) nslots[w++] = cache->path_meta_slots[i];
        }
        free(cache->path_meta_slots);
        cache->path_meta_slots    = nslots;
        cache->path_meta_slot_cap = max_entries;
    }
    cache->path_meta_max_entries = max_entries;
    while (cache->path_meta_n_entries > max_entries) {
        int best = -1;
        uint64_t best_seq = UINT64_MAX;
        for (size_t i = 0u; i < cache->path_meta_slot_cap; i++) {
            TriPiMkkvPathMetaEntry *e = cache->path_meta_slots[i];
            if (e && e->lru_seq < best_seq) {
                best_seq = e->lru_seq;
                best = (int)i;
            }
        }
        if (best < 0) break;
        path_meta_entry_free(cache->path_meta_slots[best]);
        cache->path_meta_slots[best] = NULL;
        cache->path_meta_n_entries--;
    }
    pthread_mutex_unlock(&cache->mu);
    return 0;
}

size_t tripi_mkkv_cache_path_meta_clear(TriPiMkkvCache *cache) {
    if (!cache) return 0u;
    size_t removed = 0u;
    pthread_mutex_lock(&cache->mu);
    if (!cache->destroying) {
        removed = path_meta_clear_locked(cache);
    }
    pthread_mutex_unlock(&cache->mu);
    return removed;
}

size_t tripi_mkkv_cache_path_meta_wipe_tenant(TriPiMkkvCache *cache, const char *tenant_id) {
    if (!cache || !tenant_valid(tenant_id)) return 0u;
    size_t removed = 0u;
    pthread_mutex_lock(&cache->mu);
    if (!cache->destroying) {
        removed = path_meta_wipe_tenant_locked(cache, tenant_id);
    }
    pthread_mutex_unlock(&cache->mu);
    return removed;
}

size_t tripi_mkkv_cache_path_meta_wipe_path(TriPiMkkvCache *cache,
                                            const char *tenant_id,
                                            const char *canonical_path) {
    if (!cache || !canonical_path || !canonical_path[0]) return 0u;
    size_t removed = 0u;
    pthread_mutex_lock(&cache->mu);
    if (!cache->destroying && cache->path_meta_slots) {
        cache->path_meta_generation++;
        for (size_t i = 0u; i < cache->path_meta_slot_cap; i++) {
            TriPiMkkvPathMetaEntry *e = cache->path_meta_slots[i];
            if (e &&
                (!tenant_id || !tenant_id[0] || strcmp(e->tenant_id, tenant_id) == 0) &&
                strcmp(e->canonical_path, canonical_path) == 0) {
                path_meta_entry_free(e);
                cache->path_meta_slots[i] = NULL;
                if (cache->path_meta_n_entries > 0u) cache->path_meta_n_entries--;
                removed++;
            }
        }
    }
    pthread_mutex_unlock(&cache->mu);
    return removed;
}

int tripi_mkkv_cache_get_or_hydrate_path(TriPiMkkvCache *cache,
                                         const char *tenant_id,
                                         const char *base_dir,
                                         const char *rel_path,
                                         int32_t pos_offset,
                                         int64_t captured_token_origin,
                                         int rope_dim,
                                         double rope_base,
                                         const TriPiMkkvDigestPins *pins_opt,
                                         const TriPiMkkvPathLoadOpts *opts_opt,
                                         TriPiMkkvHydratedPage **out_page,
                                         bool *out_was_hit,
                                         TriPiMkkvPathLoadStats *out_stats,
                                         char *err,
                                         size_t err_cap) {
    if (out_page) *out_page = NULL;
    if (out_was_hit) *out_was_hit = false;
    if (out_stats) memset(out_stats, 0, sizeof(*out_stats));
    if (!base_dir || !rel_path || !out_page) {
        cache_set_err(err, err_cap, "invalid arguments to tripi_mkkv_cache_get_or_hydrate_path");
        return -1;
    }
    if (cache && !tenant_valid(tenant_id)) {
        cache_set_err(err, err_cap, "invalid tenant_id for hydrated MKKV path load");
        return -1;
    }

    int64_t delta_pos = 0;
    if (tripi_mkkv_compute_rope_delta_pos(pos_offset, captured_token_origin,
                                          &delta_pos, err, err_cap) != 0) {
        return -1;
    }
    if (validate_hydrate_rope_params(rope_dim, rope_base, err, err_cap) != 0) {
        return -1;
    }

    bool env_strict = false;
    if (resolve_strict_disk_reverify(&env_strict, err, err_cap) != 0) {
        return -1;
    }
    size_t max_blob = 0u;
    if (tripi_mkkv_resolve_max_blob_bytes(&max_blob, err, err_cap) != 0) {
        return -1;
    }
    const bool strict = (opts_opt && opts_opt->strict_disk_reverify) || env_strict;
    const bool imm_mode = (!strict && opts_opt && opts_opt->immutable_page_cache);
    const int32_t key_rope_dim = (delta_pos != 0) ? rope_dim : 0;
    const double  key_rope_base = (delta_pos != 0) ? rope_base : 0.0;
    const uint64_t key_rope_bits = f64_canon_bits(key_rope_base);

    char canon_path[TRIPI_MKKV_PATH_MAX_LEN];
    canon_path[0] = '\0';
    bool manifest_stat_verify_failed = false;

    if (cache && !strict) {
        int dir_fd = -1;
        char leaf[256];
        if (open_confined_parent_dirfd(base_dir, rel_path, &dir_fd,
                                       leaf, sizeof(leaf), canon_path, sizeof(canon_path),
                                       err, err_cap) != 0) {
            return -1;
        }
        TriPiMkkvFileIdentity cur_fid;
        TriPiMkkvSidecarBundle cur_sc;
        if (stat_confined_mkkv_bundle_dirfd(dir_fd, leaf, max_blob,
                                            &cur_fid, &cur_sc, err, err_cap) != 0) {
            close(dir_fd);
            return -1;
        }

        char meta_sha[65];
        uint32_t meta_crc = 0u;
        bool meta_has_local = false;
        bool meta_found = false;
        TriPiMkkvSidecarBundle meta_sc;
        memset(&meta_sc, 0, sizeof(meta_sc));
        char eff_model_fp[TRIPI_MKKV_CACHE_MODEL_ID_MAX_LEN + 1u];
        eff_model_fp[0] = '\0';

        pthread_mutex_lock(&cache->mu);
        if (cache->destroying) {
            pthread_mutex_unlock(&cache->mu);
            close(dir_fd);
            cache_set_err(err, err_cap, "MKKV cache is destroying");
            return -1;
        }
        memcpy(eff_model_fp, cache->active_model_fp, sizeof(eff_model_fp));
        if (cache->path_meta_max_entries > 0u && cache->hydrated_max_entries > 0u &&
            cache->hydrated_max_bytes > 0u) {
            int pidx = path_meta_find_slot_locked(cache, tenant_id, canon_path, eff_model_fp);
            if (pidx >= 0) {
                TriPiMkkvPathMetaEntry *pm = cache->path_meta_slots[pidx];
                if (!imm_mode &&
                    (!file_identity_eq(&pm->file_id, &cur_fid) ||
                     !sidecar_bundle_stat_eq(&pm->sidecars, &cur_sc))) {
                    /* Fail-closed stale eviction on ANY page or sidecar stat identity mismatch. */
                    path_meta_entry_free(pm);
                    cache->path_meta_slots[pidx] = NULL;
                    if (cache->path_meta_n_entries > 0u) cache->path_meta_n_entries--;
                    cache->stat_stale_evictions++;
                    cache->stat_fast_path_misses++;
                    if (out_stats) out_stats->stale_eviction = true;
                } else {
                    pm->lru_seq = ++cache->path_meta_lru_clock;
                    memcpy(meta_sha, pm->content_sha256, 65u);
                    meta_crc       = pm->content_crc32;
                    meta_has_local = pm->has_local;
                    meta_sc        = pm->sidecars;
                    meta_found     = true;
                }
            } else {
                cache->stat_fast_path_misses++;
            }
        }
        pthread_mutex_unlock(&cache->mu);

        /* Coarse-tick same-stat overwrite defense: when sibling .manifest.json or .raw
         * sidecars are present, verify their digest bytes from the same pinned dir_fd
         * before trusting a stat hit (0 reads/hashes of the multi-hundred-MiB .mkkv blob). */
        if (meta_found && !imm_mode && (meta_sc.has_manifest || meta_sc.has_raw)) {
            char sc_err[256] = {0};
            if (!verify_sidecar_digests_on_stat_hit(dir_fd, max_blob, &meta_sc,
                                                    sc_err, sizeof(sc_err))) {
                if (meta_sc.has_manifest) manifest_stat_verify_failed = true;
                pthread_mutex_lock(&cache->mu);
                if (!cache->destroying) {
                    int pidx = path_meta_find_slot_locked(cache, tenant_id, canon_path, eff_model_fp);
                    if (pidx >= 0) {
                        path_meta_entry_free(cache->path_meta_slots[pidx]);
                        cache->path_meta_slots[pidx] = NULL;
                        if (cache->path_meta_n_entries > 0u) cache->path_meta_n_entries--;
                    }
                    cache->stat_stale_evictions++;
                    cache->stat_fast_path_misses++;
                }
                pthread_mutex_unlock(&cache->mu);
                if (out_stats) out_stats->stale_eviction = true;
                meta_found = false;
            }
        }
        close(dir_fd);

        if (meta_found) {
            if (out_stats) out_stats->path_meta_hit = true;
            if (pins_opt && tripi_mkkv_verify_pins(meta_sha, meta_crc, pins_opt, err, err_cap) != 0) {
                return -1;
            }
            if ((pos_offset > 0 || delta_pos != 0) && meta_has_local) {
                cache_set_err(err, err_cap,
                              "MKKV nonzero pos_offset/delta_pos unsupported on scope with local SWA layers");
                return -1;
            }
            pthread_mutex_lock(&cache->mu);
            if (cache->destroying) {
                pthread_mutex_unlock(&cache->mu);
                cache_set_err(err, err_cap, "MKKV cache is destroying");
                return -1;
            }
            int hidx = hydrated_find_slot_locked(cache, tenant_id, meta_sha, meta_crc,
                                                 delta_pos, key_rope_dim, key_rope_bits,
                                                 eff_model_fp);
            if (hidx >= 0) {
                TriPiMkkvHydratedPage *hit = cache->hydrated_slots[hidx];
                if (validate_hydrated_page_rope_geometry(hit, rope_dim, delta_pos, err, err_cap) != 0) {
                    pthread_mutex_unlock(&cache->mu);
                    return -1;
                }
                hit->lru_seq = ++cache->hydrated_lru_clock;
                hit->refcount++;
                cache->hydrated_active_refs++;
                cache->hydrated_hits++;
                cache->stat_fast_path_hits++;
                pthread_mutex_unlock(&cache->mu);
                *out_page = hit;
                if (out_was_hit) *out_was_hit = true;
                if (out_stats) out_stats->hydrated_fast_path_hit = true;
                return 0;
            }
            cache->stat_fast_path_misses++;
            pthread_mutex_unlock(&cache->mu);
        }
    }

    /* Fallback: full confined disk read with pre/post fstat + SHA-256/CRC32 + sidecar verification. */
    uint64_t pm_gen_before = 0u;
    char eff_model_fp_read[TRIPI_MKKV_CACHE_MODEL_ID_MAX_LEN + 1u];
    eff_model_fp_read[0] = '\0';
    if (cache) {
        pthread_mutex_lock(&cache->mu);
        pm_gen_before = cache->path_meta_generation;
        memcpy(eff_model_fp_read, cache->active_model_fp, sizeof(eff_model_fp_read));
        pthread_mutex_unlock(&cache->mu);
    }

    uint8_t *blob = NULL;
    size_t blob_len = 0u;
    uint8_t *manifest_bytes = NULL;
    size_t manifest_len = 0u;
    uint8_t *raw_bytes = NULL;
    size_t raw_len = 0u;
    TriPiMkkvFileIdentity read_fid;
    TriPiMkkvSidecarBundle read_sc;
    if (read_confined_mkkv_bundle_with_id(base_dir, rel_path, max_blob,
                                          &blob, &blob_len,
                                          canon_path, sizeof(canon_path),
                                          &read_fid, &read_sc,
                                          &manifest_bytes, &manifest_len,
                                          &raw_bytes, &raw_len,
                                          err, err_cap) != 0) {
        return -1;
    }
    if (out_stats) {
        out_stats->file_read_count = 1u;
        out_stats->hash_count      = 1u;
    }
    if (cache) {
        pthread_mutex_lock(&cache->mu);
        cache->disk_reads++;
        pthread_mutex_unlock(&cache->mu);
    }

    char sha_hex[TRIPI_SHA256_HEX];
    tripi_sha256_bytes_hex(blob, blob_len, sha_hex);
    uint32_t crc_val = tripi_mkkv_crc32(blob, blob_len);

    if (read_sc.has_raw && !read_sc.has_manifest) {
        free(manifest_bytes);
        free(raw_bytes);
        free(blob);
        cache_set_err(err, err_cap, "orphan MKKV .raw sidecar requires sibling .manifest.json");
        return -1;
    }
    if (manifest_stat_verify_failed && !read_sc.has_manifest) {
        free(manifest_bytes);
        free(raw_bytes);
        free(blob);
        cache_set_err(err, err_cap,
                      "MKKV sidecar manifest disappeared after stat-hit digest mismatch");
        return -1;
    }
    if (read_sc.has_manifest) {
        if (verify_sidecar_manifest_digests(manifest_bytes, manifest_len,
                                            sha_hex, crc_val,
                                            read_sc.has_raw, raw_bytes, raw_len,
                                            read_sc.raw_sha256,
                                            blob, blob_len,
                                            err, err_cap) != 0) {
            free(manifest_bytes);
            free(raw_bytes);
            free(blob);
            return -1;
        }
    }
    free(manifest_bytes);
    free(raw_bytes);

    TriPiMkkvHydratedPage *hp = NULL;
    bool was_hit = false;
    int rc = hydrate_get_or_build_common(cache, tenant_id, blob, blob_len,
                                         sha_hex, crc_val, NULL,
                                         pos_offset, captured_token_origin,
                                         rope_dim, rope_base, pins_opt,
                                         &hp, &was_hit, err, err_cap);
    free(blob);
    if (rc != 0) return rc;

    if (cache && !strict && read_fid.valid) {
        pthread_mutex_lock(&cache->mu);
        if (!cache->destroying && cache->path_meta_generation == pm_gen_before) {
            path_meta_insert_locked(cache, tenant_id, canon_path, eff_model_fp_read,
                                    &read_fid, &read_sc, hp->content_sha256, hp->content_crc32,
                                    hp->scope_id, hp->has_local, hp->n_tokens);
        }
        pthread_mutex_unlock(&cache->mu);
    }

    *out_page = hp;
    if (out_was_hit) *out_was_hit = was_hit;
    return 0;
}

void tripi_mkkv_cache_hydrated_release(TriPiMkkvCache *cache, TriPiMkkvHydratedPage *page) {
    if (!page) return;
    if (!page->cache_owned || !cache) {
        hydrated_page_free(page);
        return;
    }
    bool should_free_page = false;
    bool should_free_cache = false;
    pthread_mutex_lock(&cache->mu);
    if (page->refcount > 0) {
        page->refcount--;
        if (cache->hydrated_active_refs > 0u) cache->hydrated_active_refs--;
        if (page->refcount == 0 && !page->in_cache) {
            should_free_page = true;
        }
        if (cache->destroying && cache->active_refs == 0u && cache->hydrated_active_refs == 0u) {
            should_free_cache = true;
        }
    }
    pthread_mutex_unlock(&cache->mu);

    if (should_free_page) hydrated_page_free(page);
    if (should_free_cache) cache_final_free(cache);
}

size_t tripi_mkkv_cache_hydrated_clear(TriPiMkkvCache *cache) {
    if (!cache) return 0u;
    size_t removed = 0u;
    TriPiMkkvHydratedPage *to_free = NULL;
    pthread_mutex_lock(&cache->mu);
    if (!cache->destroying) {
        removed = hydrated_clear_locked(cache, &to_free);
        (void)path_meta_clear_locked(cache);
    }
    pthread_mutex_unlock(&cache->mu);
    hydrated_page_free_list(to_free);
    return removed;
}

size_t tripi_mkkv_cache_hydrated_wipe_tenant(TriPiMkkvCache *cache, const char *tenant_id) {
    if (!cache || !tenant_valid(tenant_id)) return 0u;
    size_t removed = 0u;
    TriPiMkkvHydratedPage *to_free = NULL;
    pthread_mutex_lock(&cache->mu);
    if (!cache->destroying) {
        removed = hydrated_wipe_tenant_locked(cache, tenant_id, &to_free);
        (void)path_meta_wipe_tenant_locked(cache, tenant_id);
    }
    pthread_mutex_unlock(&cache->mu);
    hydrated_page_free_list(to_free);
    return removed;
}

void tripi_mkkv_cache_hydrated_stats(TriPiMkkvCache *cache, TriPiMkkvHydratedStats *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!cache) return;
    pthread_mutex_lock(&cache->mu);
    out->entries       = cache->hydrated_n_entries;
    out->bytes         = cache->hydrated_used_bytes;
    out->max_entries   = cache->hydrated_max_entries;
    out->max_bytes     = cache->hydrated_max_bytes;
    out->active_refs   = cache->hydrated_active_refs;
    out->hits          = cache->hydrated_hits;
    out->misses        = cache->hydrated_misses;
    out->evictions     = cache->hydrated_evictions;
    out->invalidations         = cache->hydrated_invalidations;
    out->hydrate_ops           = cache->hydrated_hydrate_ops;
    out->path_meta_entries     = cache->path_meta_n_entries;
    out->path_meta_max_entries = cache->path_meta_max_entries;
    out->stat_fast_path_hits   = cache->stat_fast_path_hits;
    out->stat_fast_path_misses = cache->stat_fast_path_misses;
    out->stat_stale_evictions  = cache->stat_stale_evictions;
    out->disk_reads            = cache->disk_reads;
    pthread_mutex_unlock(&cache->mu);
}

bool tripi_mkkv_cache_del(TriPiMkkvCache *cache,
                          const char *tenant_id,
                          const char *handle) {
    if (!cache || !tenant_valid(tenant_id) || !tripi_mkkv_cache_handle_valid(handle)) {
        return false;
    }
    bool found = false;
    TriPiMkkvCacheEntry *to_free = NULL;
    TriPiMkkvHydratedPage *hyd_to_free = NULL;
    pthread_mutex_lock(&cache->mu);
    if (!cache->destroying) {
        int idx = find_slot_locked(cache, tenant_id, handle);
        if (idx >= 0) {
            char del_sha[65];
            memcpy(del_sha, cache->slots[idx]->content_sha256, sizeof(del_sha));
            found = true;
            unlink_slot_locked(cache, (size_t)idx, &to_free);
            bool still_present = false;
            for (size_t i = 0u; i < cache->slot_cap; i++) {
                TriPiMkkvCacheEntry *e = cache->slots[i];
                if (e && strcmp(e->tenant_id, tenant_id) == 0 &&
                    strcmp(e->content_sha256, del_sha) == 0) {
                    still_present = true;
                    break;
                }
            }
            if (!still_present) {
                (void)hydrated_wipe_tenant_sha_locked(cache, tenant_id, del_sha, &hyd_to_free);
            }
        }
    }
    pthread_mutex_unlock(&cache->mu);
    entry_free_list(to_free);
    hydrated_page_free_list(hyd_to_free);
    return found;
}

size_t tripi_mkkv_cache_wipe_tenant(TriPiMkkvCache *cache, const char *tenant_id) {
    if (!cache || !tenant_valid(tenant_id)) return 0u;
    size_t removed = 0u;
    TriPiMkkvCacheEntry *to_free = NULL;
    TriPiMkkvHydratedPage *hyd_to_free = NULL;
    pthread_mutex_lock(&cache->mu);
    if (!cache->destroying) {
        for (size_t i = 0; i < cache->slot_cap; i++) {
            TriPiMkkvCacheEntry *e = cache->slots[i];
            if (e && strcmp(e->tenant_id, tenant_id) == 0) {
                unlink_slot_locked(cache, i, &to_free);
                removed++;
            }
        }
        (void)hydrated_wipe_tenant_locked(cache, tenant_id, &hyd_to_free);
        (void)path_meta_wipe_tenant_locked(cache, tenant_id);
    }
    pthread_mutex_unlock(&cache->mu);
    entry_free_list(to_free);
    hydrated_page_free_list(hyd_to_free);
    return removed;
}

size_t tripi_mkkv_cache_wipe_model(TriPiMkkvCache *cache, const char *model_fp) {
    if (!cache) return 0u;
    if (!model_fp || !model_fp[0]) {
        return tripi_mkkv_cache_clear(cache);
    }
    size_t removed = 0u;
    TriPiMkkvCacheEntry *to_free = NULL;
    TriPiMkkvHydratedPage *hyd_to_free = NULL;
    pthread_mutex_lock(&cache->mu);
    if (!cache->destroying) {
        for (size_t i = 0; i < cache->slot_cap; i++) {
            TriPiMkkvCacheEntry *e = cache->slots[i];
            if (e && strcmp(e->provenance.model_fp, model_fp) == 0) {
                unlink_slot_locked(cache, i, &to_free);
                removed++;
            }
        }
        (void)hydrated_wipe_model_locked(cache, model_fp, false, &hyd_to_free);
        (void)path_meta_wipe_model_locked(cache, model_fp, false);
        if (strcmp(cache->active_model_fp, model_fp) == 0) {
            cache->active_model_fp[0] = '\0';
        }
    }
    pthread_mutex_unlock(&cache->mu);
    entry_free_list(to_free);
    hydrated_page_free_list(hyd_to_free);
    return removed;
}

int tripi_mkkv_cache_set_model(TriPiMkkvCache *cache, const char *model_fp, size_t *out_wiped) {
    if (out_wiped) *out_wiped = 0u;
    if (!cache) return -1;
    if (!model_fp || !model_fp[0]) {
        size_t n = tripi_mkkv_cache_clear(cache);
        if (out_wiped) *out_wiped = n;
        return 0;
    }
    if (!tripi_mkkv_cache_model_fp_valid(model_fp)) return -1;
    size_t removed = 0u;
    TriPiMkkvCacheEntry *to_free = NULL;
    TriPiMkkvHydratedPage *hyd_to_free = NULL;
    pthread_mutex_lock(&cache->mu);
    if (!cache->destroying) {
        for (size_t i = 0; i < cache->slot_cap; i++) {
            TriPiMkkvCacheEntry *e = cache->slots[i];
            if (e && strcmp(e->provenance.model_fp, model_fp) != 0) {
                unlink_slot_locked(cache, i, &to_free);
                removed++;
            }
        }
        (void)hydrated_wipe_model_locked(cache, model_fp, true, &hyd_to_free);
        (void)path_meta_wipe_model_locked(cache, model_fp, true);
        memcpy(cache->active_model_fp, model_fp, strlen(model_fp) + 1u);
    }
    pthread_mutex_unlock(&cache->mu);
    entry_free_list(to_free);
    hydrated_page_free_list(hyd_to_free);
    if (out_wiped) *out_wiped = removed;
    return 0;
}

size_t tripi_mkkv_cache_clear(TriPiMkkvCache *cache) {
    if (!cache) return 0u;
    size_t removed = 0u;
    TriPiMkkvCacheEntry *to_free = NULL;
    TriPiMkkvHydratedPage *hyd_to_free = NULL;
    pthread_mutex_lock(&cache->mu);
    if (!cache->destroying) {
        for (size_t i = 0; i < cache->slot_cap; i++) {
            if (cache->slots[i]) {
                unlink_slot_locked(cache, i, &to_free);
                removed++;
            }
        }
        (void)hydrated_clear_locked(cache, &hyd_to_free);
        (void)path_meta_clear_locked(cache);
        cache->active_model_fp[0] = '\0';
    }
    pthread_mutex_unlock(&cache->mu);
    entry_free_list(to_free);
    hydrated_page_free_list(hyd_to_free);
    return removed;
}

void tripi_mkkv_cache_stats(TriPiMkkvCache *cache, TriPiMkkvCacheStats *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!cache) return;
    pthread_mutex_lock(&cache->mu);
    out->entries           = cache->n_entries;
    out->bytes             = cache->used_bytes;
    out->hits              = cache->hits;
    out->misses            = cache->misses;
    out->evictions         = cache->evictions;
    out->doc_index_entries = cache->doc_idx_count;
    out->active_refs       = cache->active_refs;
    out->auto_hits         = cache->auto_hits;
    out->auto_misses       = cache->auto_misses;
    pthread_mutex_unlock(&cache->mu);
}

size_t tripi_mkkv_cache_max_bytes(TriPiMkkvCache *cache) {
    if (!cache) return 0u;
    pthread_mutex_lock(&cache->mu);
    size_t mb = cache->max_bytes;
    pthread_mutex_unlock(&cache->mu);
    return mb;
}
