#ifndef TRIPI_HYBRID_CACHE_H
#define TRIPI_HYBRID_CACHE_H

/*
 * tripi_hybrid_cache.h - Shared hybrid-state control-plane helper.
 *
 * Pure C, zero external dependencies beyond tripi_hash.h (SHA-256) and libc/pthreads.
 * Owns:
 *   1. The 152-byte little-endian common envelope shared by the Cascade (CHSP) and
 *      Qwen4 (MHSP) hybrid-state page families.
 *   2. Handle / tenant / fingerprint validation.
 *   3. A tenant-scoped, bounded page cache keyed by (tenant_id, handle) with
 *      idempotent re-put, conflict detection, and byte/entry caps.
 *
 * This module never touches a live decode slot: it validates and stores bytes only.
 */

#include <limits.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "tripi_hash.h"

#ifdef __cplusplus
extern "C" {
#endif

#define TRIPI_HYBRID_ENVELOPE_BYTES           152u
#define TRIPI_HYBRID_VERSION_V1               1u
#define TRIPI_HYBRID_VERSION_V2               2u
#define TRIPI_HYBRID_VERSION_V3               3u
#define TRIPI_HYBRID_MHSP_MM_EXT_OFFSET       228u
#define TRIPI_HYBRID_MHSP_MM_EXT_BYTES        44u
#define TRIPI_HYBRID_MHSP_V3_HEADER_BYTES     272u
#define TRIPI_HYBRID_MM_FLAG_HAS_MEDIA        0x01u
#define TRIPI_HYBRID_MM_FLAG_HAS_CANVAS_MROPE 0x02u
#define TRIPI_HYBRID_MM_FLAG_MASK             0x03u
#define TRIPI_HYBRID_MM_MAX_IMAGES            16u
#define TRIPI_HYBRID_FLAG_ENABLE_THINKING     0x0001u
#define TRIPI_HYBRID_FLAG_RECURRENT_MASK   0x000Eu
#define TRIPI_HYBRID_FLAG_RECURRENT_INT8_G32 0x0002u
#define TRIPI_HYBRID_FLAG_RECURRENT_BF16   0x0004u
#define TRIPI_HYBRID_GROUP_SIZE            32u
#define TRIPI_HYBRID_MAX_PAGE_BYTES        (256u * 1024u * 1024u)
#if SIZE_MAX > 0xFFFFFFFFu
#define TRIPI_HYBRID_HARD_MAX_BLOB_BYTES    ((size_t)(2ULL * 1024ULL * 1024ULL * 1024ULL))
#define TRIPI_HYBRID_HARD_MAX_DECODED_BYTES ((size_t)(8ULL * 1024ULL * 1024ULL * 1024ULL))
#else
#define TRIPI_HYBRID_HARD_MAX_BLOB_BYTES    TRIPI_HYBRID_MAX_PAGE_BYTES
#define TRIPI_HYBRID_HARD_MAX_DECODED_BYTES ((size_t)(512u * 1024u * 1024u))
#endif
#define TRIPI_HYBRID_HANDLE_MAX_LEN        64u
#define TRIPI_HYBRID_TENANT_MAX_LEN        63u
#define TRIPI_HYBRID_CACHE_DEFAULT_MAX_BYTES   (128u * 1024u * 1024u)
#define TRIPI_HYBRID_CACHE_DEFAULT_MAX_ENTRIES 64u
#define TRIPI_HYBRID_MAX_TENANT_GENS           1024u

typedef enum {
    TRIPI_HYBRID_FAMILY_CASCADE = 0, /* magic "CHSP" */
    TRIPI_HYBRID_FAMILY_QWEN4   = 1, /* magic "MHSP" */
} TriPiHybridFamily;

typedef enum {
    TRIPI_HYBRID_RECURRENT_FP32     = 0, /* v1: exact FP32 recurrent state */
    TRIPI_HYBRID_RECURRENT_INT8_G32 = 1, /* v2: disk-only per-group-32 INT8 + FP16 scale */
    TRIPI_HYBRID_RECURRENT_BF16     = 2, /* v2: disk-only BF16 */
} TriPiHybridRecurrentQuant;

typedef enum {
    TRIPI_HYBRID_OK                 =  0,
    TRIPI_HYBRID_ERR_INVALID        = -1, /* envelope / argument violation            */
    TRIPI_HYBRID_ERR_CROSS_FAMILY   = -2, /* page magic does not match the route      */
    TRIPI_HYBRID_ERR_FINGERPRINT    = -3, /* model / tokenizer fingerprint mismatch   */
    TRIPI_HYBRID_ERR_CONFLICT       = -4, /* same (tenant, handle), different bytes   */
    TRIPI_HYBRID_ERR_FULL           = -5, /* byte cap or entry cap reached            */
    TRIPI_HYBRID_ERR_OOM            = -6,
    TRIPI_HYBRID_ERR_NOT_FOUND      = -7, /* no entry for (tenant, handle)            */
    TRIPI_HYBRID_ERR_TENANT         = -8, /* missing / invalid tenant                 */
    TRIPI_HYBRID_ERR_HANDLE         = -9, /* missing / invalid handle                 */
    TRIPI_HYBRID_ERR_NOT_CONFIGURED = -10, /* fingerprint policy absent (fail closed)  */
} TriPiHybridStatus;

typedef struct TriPiHybridMmMeta {
    bool     present;          /* true iff MHSP v3 (version == 3, header_bytes == 272) */
    int32_t  mrope_delta;      /* signed continuation offset; 0 if HAS_CANVAS_MROPE unset */
    uint16_t mrope_sec[3];     /* M-RoPE dimension sections (e.g. [11, 11, 10]) */
    uint8_t  mm_flags;         /* 0x01=HAS_MEDIA, 0x02=HAS_CANVAS_MROPE; bits 2..7 == 0 */
    uint8_t  next_image_idx;   /* 0..=16; 0 if !HAS_MEDIA, >=1 if HAS_MEDIA */
    uint8_t  media_digest[TRIPI_SHA256_BYTES]; /* full 256-bit canonical media digest */
} TriPiHybridMmMeta;

typedef struct TriPiHybridEnvelope {
    char              magic[5];  /* "CHSP" or "MHSP" (NUL-terminated) */
    TriPiHybridFamily family;
    uint16_t          version;
    uint16_t          flags;
    uint32_t          header_bytes;
    uint32_t          payload_bytes;
    uint32_t          n_pos;
    uint32_t          tmax;
    uint8_t           model_fingerprint[TRIPI_SHA256_BYTES];
    uint8_t           tokenizer_fingerprint[TRIPI_SHA256_BYTES];
    uint8_t           adapter_fingerprint[TRIPI_SHA256_BYTES];
    uint8_t           prefix_token_sha256[TRIPI_SHA256_BYTES];
    size_t            body_len;
    TriPiHybridMmMeta mm_meta;   /* populated iff MHSP v3 (version == 3, header_bytes == 272) */
} TriPiHybridEnvelope;

typedef struct TriPiHybridFingerprintPolicy {
    const char *model_fingerprint_hex;     /* 64 hex chars; NULL/empty = unconfigured */
    const char *tokenizer_fingerprint_hex; /* 64 hex chars; NULL/empty = unconfigured */
    /* Optional loaded-adapter fingerprint (64 hex chars). NULL/empty means no adapter is
     * loaded, so the page MUST carry an all-zero adapter fingerprint. */
    const char *adapter_fingerprint_hex;
} TriPiHybridFingerprintPolicy;

/* Optional family-codec validator supplied by the caller (served geometry, page tmax,
 * per-family payload invariants). Returns 0 when the page is acceptable. */
typedef struct TriPiHybridPageValidator {
    int  (*validate)(void *user, const uint8_t *page, size_t len, char *err, size_t err_cap);
    void *user;
} TriPiHybridPageValidator;

typedef struct TriPiHybridPageInfo {
    char              tenant_id[TRIPI_HYBRID_TENANT_MAX_LEN + 1u];
    char              handle[TRIPI_HYBRID_HANDLE_MAX_LEN + 1u];
    char              sha256_hex[TRIPI_SHA256_HEX];
    uint32_t          n_pos;
    uint32_t          tmax;
    uint16_t          version;
    TriPiHybridFamily family;
    size_t            len;
    /* Server-leased persistent handle metadata (additive tail): */
    uint64_t          generation;      /* monotonic creation generation (>= 1) */
    uint64_t          revocation_gen;  /* global revocation generation at snapshot */
    uint32_t          lease_count;     /* active explicit persistent client leases */
    uint32_t          active_refs;     /* in-flight zero-copy execution references */
    TriPiHybridMmMeta mm_meta;         /* MHSP v3 multimodal extension metadata */
} TriPiHybridPageInfo;

typedef struct TriPiHybridDeleteResult {
    bool     found;            /* entry existed for (tenant_id, handle) */
    bool     deleted;          /* entry unlinked from live cache (last lease or forced revoke) */
    bool     deferred_free;    /* unlinked entry kept alive until in-flight refs release */
    uint32_t remaining_leases; /* > 0 iff handle remained resident for other active lessees */
    uint64_t generation;       /* entry creation generation (0 if not found) */
    uint64_t revocation_gen;   /* cache revocation generation after operation */
} TriPiHybridDeleteResult;

typedef struct TriPiHybridTenantStats {
    size_t   entries;          /* live cached entries owned by tenant */
    size_t   bytes;            /* live cached bytes owned by tenant */
    uint64_t active_leases;    /* sum of lease_count across tenant's live entries */
    uint64_t active_refs;      /* in-flight execution refs across live + retired entries */
    uint64_t revocation_gen;   /* latest revocation generation affecting tenant */
} TriPiHybridTenantStats;

typedef struct TriPiHybridCacheStats {
    size_t   entries;
    size_t   bytes;
    size_t   max_bytes;
    size_t   max_entries;
    size_t   active_refs;       /* total in-flight zero-copy refs */
    size_t   retired_entries;   /* revoked entries awaiting final ref release */
    size_t   retired_bytes;     /* bytes held by retired entries awaiting release */
    uint64_t total_leases;      /* active explicit leases across live entries */
    uint64_t generation;        /* monotonic creation generation counter */
    uint64_t revocation_gen;    /* global monotonic revocation generation counter */
    uint64_t hits;
    uint64_t misses;
    uint64_t idempotent_reuses;
    uint64_t evictions;
    uint64_t revocations;
} TriPiHybridCacheStats;

typedef struct TriPiHybridCache TriPiHybridCache;
typedef struct TriPiHybridEntry TriPiHybridPageRef;

/* ---- Shared pure-C11 header-inline v1/v2 codec & security helpers ----
 * Header-inline so libtripi_runtime_int (CHSP), libtripi_v4 (MHSP), and server
 * modules share identical normative math with zero extra DSO exports and zero -lm dependency. */

static inline int tripi_hybrid_parse_strict_positive_size_env(const char *env_name,
                                                              const char *raw,
                                                              size_t hard_max,
                                                              size_t *out,
                                                              char *err,
                                                              size_t err_cap) {
    if (!raw || !out) return -1;
    if (raw[0] == '\0') {
        if (err && err_cap > 0u) {
            snprintf(err, err_cap, "invalid %s='': expected positive integer byte count", env_name);
        }
        return -1;
    }
    uint64_t acc = 0u;
    for (const unsigned char *p = (const unsigned char *)raw; *p != '\0'; ++p) {
        if (*p < '0' || *p > '9') {
            if (err && err_cap > 0u) {
                snprintf(err, err_cap, "invalid %s='%s': expected positive decimal integer", env_name, raw);
            }
            return -1;
        }
        uint64_t d = (uint64_t)(*p - '0');
        if (acc > ((uint64_t)hard_max - d) / 10u) {
            if (err && err_cap > 0u) {
                snprintf(err, err_cap, "invalid %s='%s': exceeds hard limit %zu bytes",
                         env_name, raw, hard_max);
            }
            return -1;
        }
        acc = acc * 10u + d;
    }
    if (acc == 0u || acc > (uint64_t)hard_max) {
        if (err && err_cap > 0u) {
            snprintf(err, err_cap, "invalid %s='%s': must be in 1..=%zu bytes",
                     env_name, raw, hard_max);
        }
        return -1;
    }
    *out = (size_t)acc;
    return 0;
}

static inline int tripi_hybrid_resolve_byte_limit_envs(const char *primary_env,
                                                       const char *compat_env,
                                                       size_t default_val,
                                                       size_t hard_max,
                                                       size_t *out,
                                                       char *err,
                                                       size_t err_cap) {
    if (!out) return -1;
    const char *v1 = primary_env ? getenv(primary_env) : NULL;
    const char *v2 = compat_env ? getenv(compat_env) : NULL;
    size_t p1 = 0u, p2 = 0u;
    bool has1 = false, has2 = false;
    if (v1 != NULL) {
        if (tripi_hybrid_parse_strict_positive_size_env(primary_env, v1, hard_max, &p1, err, err_cap) != 0) {
            return -1;
        }
        has1 = true;
    }
    if (v2 != NULL) {
        if (tripi_hybrid_parse_strict_positive_size_env(compat_env, v2, hard_max, &p2, err, err_cap) != 0) {
            return -1;
        }
        has2 = true;
    }
    if (has1 && has2 && p1 != p2) {
        if (err && err_cap > 0u) {
            snprintf(err, err_cap, "conflicting byte limit env vars %s=%zu and %s=%zu",
                     primary_env, p1, compat_env, p2);
        }
        return -1;
    }
    *out = has1 ? p1 : (has2 ? p2 : default_val);
    return 0;
}

static inline int tripi_hybrid_resolve_max_blob_bytes(size_t *out, char *err, size_t err_cap) {
    return tripi_hybrid_resolve_byte_limit_envs(
        "TRIPI_MKKV_MAX_BLOB_BYTES",
        "MONGRELKV_MAX_BLOB_BYTES",
        (size_t)TRIPI_HYBRID_MAX_PAGE_BYTES,
        TRIPI_HYBRID_HARD_MAX_BLOB_BYTES,
        out,
        err,
        err_cap);
}

static inline int tripi_hybrid_resolve_max_decoded_bytes(size_t *out, char *err, size_t err_cap) {
    return tripi_hybrid_resolve_byte_limit_envs(
        "TRIPI_MKKV_MAX_DECODED_BYTES",
        "MONGRELKV_MAX_DECODED_BYTES",
        (size_t)TRIPI_HYBRID_MAX_PAGE_BYTES,
        TRIPI_HYBRID_HARD_MAX_DECODED_BYTES,
        out,
        err,
        err_cap);
}

static inline int tripi_hybrid_check_blob_cap(uint64_t blob_bytes,
                                              size_t max_blob,
                                              const char *ctx,
                                              char *err,
                                              size_t err_cap) {
    if (blob_bytes <= (uint64_t)max_blob) return 0;
    const char *lbl = (ctx && ctx[0]) ? ctx : "hybrid page";
    if (err && err_cap > 0u) {
        if (blob_bytes > (uint64_t)TRIPI_HYBRID_HARD_MAX_BLOB_BYTES) {
            snprintf(err, err_cap,
                     "%s: blob size %llu exceeds max blob bytes %zu (exceeds hard maximum %zu bytes)",
                     lbl, (unsigned long long)blob_bytes, max_blob,
                     (size_t)TRIPI_HYBRID_HARD_MAX_BLOB_BYTES);
        } else {
            snprintf(err, err_cap,
                     "%s: blob size %llu exceeds max blob bytes %zu (set TRIPI_MKKV_MAX_BLOB_BYTES or MONGRELKV_MAX_BLOB_BYTES to at least %llu to override)",
                     lbl, (unsigned long long)blob_bytes, max_blob,
                     (unsigned long long)blob_bytes);
        }
    }
    return -1;
}

static inline int tripi_hybrid_check_decoded_cap(uint64_t decoded_bytes,
                                                 size_t max_decoded,
                                                 const char *ctx,
                                                 char *err,
                                                 size_t err_cap) {
    if (decoded_bytes <= (uint64_t)max_decoded) return 0;
    const char *lbl = (ctx && ctx[0]) ? ctx : "hybrid page";
    if (err && err_cap > 0u) {
        if (decoded_bytes > (uint64_t)TRIPI_HYBRID_HARD_MAX_DECODED_BYTES) {
            snprintf(err, err_cap,
                     "%s: expanded FP32 size %llu exceeds %zu-byte ceiling (exceeds hard maximum %zu bytes)",
                     lbl, (unsigned long long)decoded_bytes, max_decoded,
                     (size_t)TRIPI_HYBRID_HARD_MAX_DECODED_BYTES);
        } else {
            snprintf(err, err_cap,
                     "%s: expanded FP32 size %llu exceeds %zu-byte ceiling (set TRIPI_MKKV_MAX_DECODED_BYTES or MONGRELKV_MAX_DECODED_BYTES to at least %llu to override)",
                     lbl, (unsigned long long)decoded_bytes, max_decoded,
                     (unsigned long long)decoded_bytes);
        }
    }
    return -1;
}

static inline bool tripi_hybrid_ct_eq32(const uint8_t a[32], const uint8_t b[32]) {
    volatile uint8_t diff = 0u;
    for (size_t i = 0u; i < 32u; i++) {
        diff = (uint8_t)(diff | (uint8_t)(a[i] ^ b[i]));
    }
    return diff == 0u;
}

static inline uint16_t tripi_hybrid_recurrent_version(TriPiHybridRecurrentQuant rq) {
    return (rq == TRIPI_HYBRID_RECURRENT_FP32) ? (uint16_t)TRIPI_HYBRID_VERSION_V1
                                               : (uint16_t)TRIPI_HYBRID_VERSION_V2;
}

static inline uint16_t tripi_hybrid_recurrent_flags(TriPiHybridRecurrentQuant rq) {
    if (rq == TRIPI_HYBRID_RECURRENT_INT8_G32) return (uint16_t)TRIPI_HYBRID_FLAG_RECURRENT_INT8_G32;
    if (rq == TRIPI_HYBRID_RECURRENT_BF16)     return (uint16_t)TRIPI_HYBRID_FLAG_RECURRENT_BF16;
    return 0u;
}

/* Decode envelope (version, flags) -> TriPiHybridRecurrentQuant.
 * Enforces MHSP-v2.md / CHSP-v2.md §2 and MHSP-v3 strictly:
 *   - bit 0 (enable_thinking) MUST be 0
 *   - v1: flags MUST be 0x0000
 *   - v2: flags MUST be 0x0002 (Int8Group32) or 0x0004 (Bf16); no unknown bits
 *   - v3: flags MUST be 0x0000 (FP32), 0x0002 (Int8Group32), or 0x0004 (Bf16); no unknown bits */
static inline int tripi_hybrid_envelope_recurrent_quant(uint16_t version,
                                                        uint16_t flags,
                                                        TriPiHybridRecurrentQuant *out,
                                                        char *err,
                                                        size_t err_cap) {
    if ((flags & (uint16_t)TRIPI_HYBRID_FLAG_ENABLE_THINKING) != 0u) {
        if (err && err_cap > 0u) snprintf(err, err_cap, "enable_thinking must be 0 on a hybrid-state page");
        return -1;
    }
    if (version == (uint16_t)TRIPI_HYBRID_VERSION_V1) {
        if (flags != 0u) {
            if (err && err_cap > 0u) snprintf(err, err_cap, "reserved envelope flag bits must be zero");
            return -1;
        }
        if (out) *out = TRIPI_HYBRID_RECURRENT_FP32;
        return 0;
    }
    if (version == (uint16_t)TRIPI_HYBRID_VERSION_V2 ||
        version == (uint16_t)TRIPI_HYBRID_VERSION_V3) {
        const uint16_t known = (uint16_t)(TRIPI_HYBRID_FLAG_ENABLE_THINKING | TRIPI_HYBRID_FLAG_RECURRENT_MASK);
        if ((flags & (uint16_t)(~known)) != 0u) {
            if (err && err_cap > 0u) snprintf(err, err_cap, "reserved envelope flag bits must be zero");
            return -1;
        }
        uint16_t qbits = (uint16_t)(flags & (uint16_t)TRIPI_HYBRID_FLAG_RECURRENT_MASK);
        if (version == (uint16_t)TRIPI_HYBRID_VERSION_V3 && qbits == 0u) {
            if (out) *out = TRIPI_HYBRID_RECURRENT_FP32;
            return 0;
        }
        if (qbits == (uint16_t)TRIPI_HYBRID_FLAG_RECURRENT_INT8_G32) {
            if (out) *out = TRIPI_HYBRID_RECURRENT_INT8_G32;
            return 0;
        }
        if (qbits == (uint16_t)TRIPI_HYBRID_FLAG_RECURRENT_BF16) {
            if (out) *out = TRIPI_HYBRID_RECURRENT_BF16;
            return 0;
        }
        if (err && err_cap > 0u) {
            snprintf(err, err_cap,
                     version == (uint16_t)TRIPI_HYBRID_VERSION_V3
                         ? "v3 envelope requires valid recurrent quant flag (0x0000, 0x0002, or 0x0004)"
                         : "v2 envelope requires valid recurrent quant flag (0x0002 or 0x0004)");
        }
        return -1;
    }
    if (err && err_cap > 0u) snprintf(err, err_cap, "unsupported envelope version");
    return -1;
}

static inline int tripi_hybrid_mhsp_v3_validate_mm_meta(const TriPiHybridMmMeta *mm,
                                                        uint32_t n_pos,
                                                        uint32_t tmax,
                                                        char *err,
                                                        size_t err_cap) {
    if (!mm || !mm->present) {
        if (err && err_cap > 0u) snprintf(err, err_cap, "missing MHSP v3 multimodal extension metadata");
        return -1;
    }
    if ((mm->mm_flags & (uint8_t)(~TRIPI_HYBRID_MM_FLAG_MASK)) != 0u) {
        if (err && err_cap > 0u) snprintf(err, err_cap, "MHSP v3 reserved mm_flags bits must be zero");
        return -1;
    }
    if (mm->next_image_idx > (uint8_t)TRIPI_HYBRID_MM_MAX_IMAGES) {
        if (err && err_cap > 0u) snprintf(err, err_cap, "MHSP v3 next_image_idx exceeds maximum (16)");
        return -1;
    }
    uint8_t dig_or = 0u;
    for (size_t i = 0u; i < TRIPI_SHA256_BYTES; i++) dig_or = (uint8_t)(dig_or | mm->media_digest[i]);
    const bool has_media = ((mm->mm_flags & (uint8_t)TRIPI_HYBRID_MM_FLAG_HAS_MEDIA) != 0u);
    const bool has_mrope = ((mm->mm_flags & (uint8_t)TRIPI_HYBRID_MM_FLAG_HAS_CANVAS_MROPE) != 0u);
    if (has_media) {
        if (mm->next_image_idx == 0u) {
            if (err && err_cap > 0u) snprintf(err, err_cap, "MHSP v3 HAS_MEDIA requires next_image_idx >= 1");
            return -1;
        }
        if (dig_or == 0u) {
            if (err && err_cap > 0u) snprintf(err, err_cap, "MHSP v3 HAS_MEDIA requires non-zero 32-byte media_digest");
            return -1;
        }
    } else {
        if (mm->next_image_idx != 0u) {
            if (err && err_cap > 0u) snprintf(err, err_cap, "MHSP v3 next_image_idx must be 0 when HAS_MEDIA is unset");
            return -1;
        }
        if (dig_or != 0u) {
            if (err && err_cap > 0u) snprintf(err, err_cap, "MHSP v3 media_digest must be all-zero when HAS_MEDIA is unset");
            return -1;
        }
    }
    if (has_mrope) {
        if ((int64_t)mm->mrope_delta < -(int64_t)n_pos || (int64_t)mm->mrope_delta > (int64_t)tmax) {
            if (err && err_cap > 0u) snprintf(err, err_cap, "MHSP v3 mrope_delta outside [-n_pos, tmax]");
            return -1;
        }
        if (mm->mrope_sec[0] == 0u || mm->mrope_sec[1] == 0u || mm->mrope_sec[2] == 0u) {
            if (err && err_cap > 0u) snprintf(err, err_cap, "MHSP v3 HAS_CANVAS_MROPE requires non-zero mrope_sec");
            return -1;
        }
        uint32_t sec_sum = (uint32_t)mm->mrope_sec[0] + (uint32_t)mm->mrope_sec[1] + (uint32_t)mm->mrope_sec[2];
        if (sec_sum > 256u) {
            if (err && err_cap > 0u) snprintf(err, err_cap, "MHSP v3 mrope_sec sum exceeds 256");
            return -1;
        }
    } else {
        if (mm->mrope_delta != 0) {
            if (err && err_cap > 0u) snprintf(err, err_cap, "MHSP v3 mrope_delta must be 0 when HAS_CANVAS_MROPE is unset");
            return -1;
        }
        if (mm->mrope_sec[0] != 0u || mm->mrope_sec[1] != 0u || mm->mrope_sec[2] != 0u) {
            if (err && err_cap > 0u) snprintf(err, err_cap, "MHSP v3 mrope_sec must be [0,0,0] when HAS_CANVAS_MROPE is unset");
            return -1;
        }
    }
    return 0;
}

static inline int tripi_hybrid_mhsp_v3_parse_mm_ext(const uint8_t ext44[TRIPI_HYBRID_MHSP_MM_EXT_BYTES],
                                                    uint32_t n_pos,
                                                    uint32_t tmax,
                                                    TriPiHybridMmMeta *out,
                                                    char *err,
                                                    size_t err_cap) {
    if (!ext44 || !out) {
        if (err && err_cap > 0u) snprintf(err, err_cap, "null MHSP v3 extension block");
        return -1;
    }
    TriPiHybridMmMeta mm;
    memset(&mm, 0, sizeof(mm));
    mm.present = true;
    uint32_t delta_u = (uint32_t)ext44[0] | ((uint32_t)ext44[1] << 8) |
                       ((uint32_t)ext44[2] << 16) | ((uint32_t)ext44[3] << 24);
    memcpy(&mm.mrope_delta, &delta_u, sizeof(mm.mrope_delta));
    mm.mrope_sec[0]   = (uint16_t)((uint16_t)ext44[4] | ((uint16_t)ext44[5] << 8));
    mm.mrope_sec[1]   = (uint16_t)((uint16_t)ext44[6] | ((uint16_t)ext44[7] << 8));
    mm.mrope_sec[2]   = (uint16_t)((uint16_t)ext44[8] | ((uint16_t)ext44[9] << 8));
    mm.mm_flags       = ext44[10];
    mm.next_image_idx = ext44[11];
    memcpy(mm.media_digest, ext44 + 12, TRIPI_SHA256_BYTES);
    if (tripi_hybrid_mhsp_v3_validate_mm_meta(&mm, n_pos, tmax, err, err_cap) != 0) {
        return -1;
    }
    *out = mm;
    return 0;
}

static inline void tripi_hybrid_mhsp_v3_write_mm_ext(const TriPiHybridMmMeta *mm,
                                                     uint8_t out44[TRIPI_HYBRID_MHSP_MM_EXT_BYTES]) {
    uint32_t delta_u = 0u;
    memcpy(&delta_u, &mm->mrope_delta, sizeof(delta_u));
    out44[0]  = (uint8_t)(delta_u & 0xFFu);
    out44[1]  = (uint8_t)((delta_u >> 8) & 0xFFu);
    out44[2]  = (uint8_t)((delta_u >> 16) & 0xFFu);
    out44[3]  = (uint8_t)((delta_u >> 24) & 0xFFu);
    out44[4]  = (uint8_t)(mm->mrope_sec[0] & 0xFFu);
    out44[5]  = (uint8_t)((mm->mrope_sec[0] >> 8) & 0xFFu);
    out44[6]  = (uint8_t)(mm->mrope_sec[1] & 0xFFu);
    out44[7]  = (uint8_t)((mm->mrope_sec[1] >> 8) & 0xFFu);
    out44[8]  = (uint8_t)(mm->mrope_sec[2] & 0xFFu);
    out44[9]  = (uint8_t)((mm->mrope_sec[2] >> 8) & 0xFFu);
    out44[10] = mm->mm_flags;
    out44[11] = mm->next_image_idx;
    memcpy(out44 + 12, mm->media_digest, TRIPI_SHA256_BYTES);
}

static inline uint32_t tripi_hs_f32_bits(float f) {
    uint32_t u = 0u;
    memcpy(&u, &f, sizeof(u));
    return u;
}

static inline float tripi_hs_bits_f32(uint32_t u) {
    float f = 0.0f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static inline bool tripi_hs_f32_finite(float f) {
    return (tripi_hs_f32_bits(f) & 0x7F800000u) != 0x7F800000u;
}

static inline int tripi_hs_f16_to_f32_finite(uint16_t bits, float *out) {
    if ((bits & 0x7C00u) == 0x7C00u) return -1;
    uint32_t sign = ((uint32_t)(bits & 0x8000u)) << 16;
    uint32_t exp  = ((uint32_t)bits >> 10) & 0x1Fu;
    uint32_t mant = (uint32_t)(bits & 0x03FFu);
    uint32_t u;
    if (exp == 0u) {
        if (mant == 0u) {
            u = sign;
        } else {
            exp = 1u;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03FFu;
            u = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
        }
    } else {
        u = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }
    *out = tripi_hs_bits_f32(u);
    return 0;
}

static inline int tripi_hs_f32_to_f16_finite(float val, uint16_t *out) {
    uint32_t u = tripi_hs_f32_bits(val);
    if ((u & 0x7F800000u) == 0x7F800000u) return -1;
    uint16_t sign = (uint16_t)((u >> 16) & 0x8000u);
    int32_t  exp  = (int32_t)((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = u & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) {
            *out = sign;
            return 0;
        }
        mant |= 0x00800000u;
        uint32_t shift     = (uint32_t)(14 - exp);
        uint32_t round_bit = 1u << (shift - 1u);
        uint32_t sticky    = mant & (round_bit - 1u);
        uint32_t half_m    = mant >> shift;
        if ((mant & round_bit) != 0u && (sticky != 0u || (half_m & 1u) != 0u)) half_m++;
        *out = (uint16_t)(sign | (uint16_t)half_m);
        return 0;
    }
    if (exp >= 31) return -1; /* FP16 overflow */
    uint32_t round_bit = 0x00001000u;
    uint32_t sticky    = mant & 0x00000FFFu;
    uint32_t half_m    = mant >> 13;
    if ((mant & round_bit) != 0u && (sticky != 0u || (half_m & 1u) != 0u)) {
        half_m++;
        if (half_m == 0x0400u) {
            half_m = 0u;
            exp++;
            if (exp >= 31) return -1;
        }
    }
    *out = (uint16_t)(sign | ((uint16_t)exp << 10) | (uint16_t)half_m);
    return 0;
}

static inline int tripi_hs_bf16_to_f32_finite(uint16_t bits, float *out) {
    if ((bits & 0x7F80u) == 0x7F80u) return -1;
    *out = tripi_hs_bits_f32(((uint32_t)bits) << 16);
    return 0;
}

static inline int tripi_hs_f32_to_bf16_finite(float val, uint16_t *out) {
    uint32_t u = tripi_hs_f32_bits(val);
    if ((u & 0x7F800000u) == 0x7F800000u) return -1;
    uint32_t rounded = u + (0x7FFFu + ((u >> 16) & 1u));
    uint16_t bits = (uint16_t)(rounded >> 16);
    if ((bits & 0x7F80u) == 0x7F80u) return -1;
    *out = bits;
    return 0;
}

static inline int tripi_hs_round_ties_even_clamp_i8(float x) {
    if (x <= -127.0f) return -127;
    if (x >=  127.0f) return  127;
    if (x >= 0.0f) {
        int t = (int)x;
        float frac = x - (float)t;
        if (frac > 0.5f) return t + 1;
        if (frac < 0.5f) return t;
        return ((t & 1) != 0) ? (t + 1) : t;
    } else {
        float ax = -x;
        int t = (int)ax;
        float frac = ax - (float)t;
        int mag = (frac > 0.5f) ? (t + 1) : ((frac < 0.5f) ? t : (((t & 1) != 0) ? (t + 1) : t));
        return -mag;
    }
}

/* Validate every F16 element (kv_type=0) or Q8_0 block FP16 scale (kv_type=1) is finite. */
static inline int tripi_hybrid_kv_validate_finite(const uint8_t *kv,
                                                  uint64_t kv_bytes,
                                                  uint8_t kv_type,
                                                  char *err,
                                                  size_t err_cap) {
    if (kv_bytes == 0u) return 0;
    if (!kv) {
        if (err && err_cap > 0u) snprintf(err, err_cap, "null KV buffer");
        return -1;
    }
    if (kv_type == 0u) { /* F16 */
        if ((kv_bytes % 2u) != 0u) {
            if (err && err_cap > 0u) snprintf(err, err_cap, "misaligned F16 KV buffer");
            return -1;
        }
        uint64_t off = 0u;
#if defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__) && (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
        /* Pure-C11 64-bit SWAR: 32 little-endian FP16 lanes (1 cache line) per branch.
         * (lane & 0x7C00) == 0x7C00 iff ((lane & 0x7C00) + 0x0400) sets bit 15 (no cross-lane carry). */
        for (; off + 64u <= kv_bytes; off += 64u) {
            uint64_t bad = 0ULL;
            for (uint64_t k = 0u; k < 8u; k++) {
                uint64_t w = 0ULL;
                memcpy(&w, kv + off + k * 8u, sizeof(w));
                bad |= (w & 0x7C007C007C007C00ULL) + 0x0400040004000400ULL;
            }
            if ((bad & 0x8000800080008000ULL) != 0ULL) {
                if (err && err_cap > 0u) snprintf(err, err_cap, "non-finite F16 value in KV cache");
                return -1;
            }
        }
        for (; off + 8u <= kv_bytes; off += 8u) {
            uint64_t w = 0ULL;
            memcpy(&w, kv + off, sizeof(w));
            uint64_t exp = w & 0x7C007C007C007C00ULL;
            if (((exp + 0x0400040004000400ULL) & 0x8000800080008000ULL) != 0ULL) {
                if (err && err_cap > 0u) snprintf(err, err_cap, "non-finite F16 value in KV cache");
                return -1;
            }
        }
#endif
        for (; off < kv_bytes; off += 2u) {
            uint16_t bits = (uint16_t)((uint16_t)kv[off] | ((uint16_t)kv[off + 1u] << 8));
            if ((bits & 0x7C00u) == 0x7C00u) {
                if (err && err_cap > 0u) snprintf(err, err_cap, "non-finite F16 value in KV cache");
                return -1;
            }
        }
        return 0;
    }
    if (kv_type == 1u) { /* Q8_0: 2B LE FP16 scale + 32B i8 */
        if ((kv_bytes % 34u) != 0u) {
            if (err && err_cap > 0u) snprintf(err, err_cap, "misaligned Q8_0 KV buffer");
            return -1;
        }
        for (uint64_t off = 0u; off < kv_bytes; off += 34u) {
            uint16_t sb = (uint16_t)((uint16_t)kv[off] | ((uint16_t)kv[off + 1u] << 8));
            if ((sb & 0x7C00u) == 0x7C00u) {
                if (err && err_cap > 0u) snprintf(err, err_cap, "non-finite FP16 scale in Q8_0 KV cache");
                return -1;
            }
        }
        return 0;
    }
    if (err && err_cap > 0u) snprintf(err, err_cap, "unsupported hybrid kv_type");
    return -1;
}

static inline int tripi_hybrid_recurrent_wire_bytes(uint64_t n_elems,
                                                    TriPiHybridRecurrentQuant rq,
                                                    uint64_t *out_bytes) {
    if (!out_bytes) return -1;
    if (rq == TRIPI_HYBRID_RECURRENT_FP32) {
        if (n_elems > UINT64_MAX / 4u) return -1;
        *out_bytes = n_elems * 4u;
        return 0;
    }
    if (rq == TRIPI_HYBRID_RECURRENT_BF16) {
        if (n_elems > UINT64_MAX / 2u) return -1;
        *out_bytes = n_elems * 2u;
        return 0;
    }
    if (rq == TRIPI_HYBRID_RECURRENT_INT8_G32) {
        uint64_t n_groups = (n_elems == 0u) ? 0u : ((n_elems - 1u) / (uint64_t)TRIPI_HYBRID_GROUP_SIZE + 1u);
        if (n_groups > UINT64_MAX / 2u) return -1;
        uint64_t scale_bytes = n_groups * 2u;
        if (n_elems > UINT64_MAX - scale_bytes) return -1;
        *out_bytes = scale_bytes + n_elems;
        return 0;
    }
    return -1;
}

/* Validate and optionally decode (when dst != NULL) a recurrent state tensor (FP32 / BF16 / Int8Group32). */
static inline int tripi_hybrid_recurrent_decode_f32(const uint8_t *src,
                                                    uint64_t n_elems,
                                                    TriPiHybridRecurrentQuant rq,
                                                    float *dst,
                                                    char *err,
                                                    size_t err_cap) {
    if (n_elems == 0u) return 0;
    if (!src) {
        if (err && err_cap > 0u) snprintf(err, err_cap, "null recurrent state buffer");
        return -1;
    }
    if (rq == TRIPI_HYBRID_RECURRENT_FP32) {
        for (uint64_t i = 0u; i < n_elems; i++) {
            const uint8_t *p = src + i * 4u;
            uint32_t bits = (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
                            ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
            float v = tripi_hs_bits_f32(bits);
            if (!tripi_hs_f32_finite(v)) {
                if (err && err_cap > 0u) snprintf(err, err_cap, "non-finite FP32 in recurrent state");
                return -1;
            }
            if (dst) dst[i] = v;
        }
        return 0;
    }
    if (rq == TRIPI_HYBRID_RECURRENT_BF16) {
        for (uint64_t i = 0u; i < n_elems; i++) {
            uint16_t bits = (uint16_t)((uint16_t)src[i * 2u] | ((uint16_t)src[i * 2u + 1u] << 8));
            float v = 0.0f;
            if (tripi_hs_bf16_to_f32_finite(bits, &v) != 0) {
                if (err && err_cap > 0u) snprintf(err, err_cap, "non-finite BF16 in recurrent state");
                return -1;
            }
            if (dst) dst[i] = v;
        }
        return 0;
    }
    if (rq == TRIPI_HYBRID_RECURRENT_INT8_G32) {
        uint64_t cursor = 0u;
        uint64_t out_pos = 0u;
        uint64_t rem = n_elems;
        while (rem > 0u) {
            uint64_t glen = (rem < (uint64_t)TRIPI_HYBRID_GROUP_SIZE)
                          ? rem : (uint64_t)TRIPI_HYBRID_GROUP_SIZE;
            uint16_t sb = (uint16_t)((uint16_t)src[cursor] | ((uint16_t)src[cursor + 1u] << 8));
            cursor += 2u;
            if ((sb & 0x8000u) != 0u) {
                if (err && err_cap > 0u) snprintf(err, err_cap, "negative FP16 scale in Int8Group32 recurrent state");
                return -1;
            }
            float sc = 0.0f;
            if (tripi_hs_f16_to_f32_finite(sb, &sc) != 0) {
                if (err && err_cap > 0u) snprintf(err, err_cap, "non-finite FP16 scale in Int8Group32 recurrent state");
                return -1;
            }
            for (uint64_t j = 0u; j < glen; j++) {
                int8_t q = (int8_t)src[cursor + j];
                if (q == INT8_MIN) {
                    if (err && err_cap > 0u) snprintf(err, err_cap, "non-canonical q=-128 in Int8Group32 recurrent state");
                    return -1;
                }
                if (sb == 0u && q != 0) {
                    if (err && err_cap > 0u) snprintf(err, err_cap, "zero scale with non-zero q in Int8Group32 recurrent state");
                    return -1;
                }
                float v = (float)q * sc;
                if (!tripi_hs_f32_finite(v)) {
                    if (err && err_cap > 0u) snprintf(err, err_cap, "non-finite dequantized Int8Group32 recurrent value");
                    return -1;
                }
                if (dst) dst[out_pos + j] = v;
            }
            cursor  += glen;
            out_pos += glen;
            rem     -= glen;
        }
        return 0;
    }
    if (err && err_cap > 0u) snprintf(err, err_cap, "unsupported recurrent quantization mode");
    return -1;
}

static inline uint64_t tripi_hs_swar_has_neg128_u64(uint64_t w) {
    uint64_t x = w ^ 0x8080808080808080ULL;
    return (x - 0x0101010101010101ULL) & (~x) & 0x8080808080808080ULL;
}

static inline int tripi_hybrid_recurrent_validate(const uint8_t *src,
                                                  uint64_t n_elems,
                                                  TriPiHybridRecurrentQuant rq,
                                                  char *err,
                                                  size_t err_cap) {
    if (n_elems == 0u) return 0;
    if (!src) {
        if (err && err_cap > 0u) snprintf(err, err_cap, "null recurrent state buffer");
        return -1;
    }
    if (rq == TRIPI_HYBRID_RECURRENT_FP32) {
        uint64_t i = 0u;
#if defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__) && (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
        for (; i + 16u <= n_elems; i += 16u) {
            uint64_t bad = 0ULL;
            for (uint64_t k = 0u; k < 8u; k++) {
                uint64_t w = 0ULL;
                memcpy(&w, src + (i + k * 2u) * 4u, sizeof(w));
                bad |= (w & 0x7F8000007F800000ULL) + 0x0080000000800000ULL;
            }
            if ((bad & 0x8000000080000000ULL) != 0ULL) {
                if (err && err_cap > 0u) snprintf(err, err_cap, "non-finite FP32 in recurrent state");
                return -1;
            }
        }
        for (; i + 2u <= n_elems; i += 2u) {
            uint64_t w = 0ULL;
            memcpy(&w, src + i * 4u, sizeof(w));
            uint64_t exp = w & 0x7F8000007F800000ULL;
            if (((exp + 0x0080000000800000ULL) & 0x8000000080000000ULL) != 0ULL) {
                if (err && err_cap > 0u) snprintf(err, err_cap, "non-finite FP32 in recurrent state");
                return -1;
            }
        }
#endif
        for (; i < n_elems; i++) {
            const uint8_t *p = src + i * 4u;
            uint32_t bits = (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
                            ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
            if ((bits & 0x7F800000u) == 0x7F800000u) {
                if (err && err_cap > 0u) snprintf(err, err_cap, "non-finite FP32 in recurrent state");
                return -1;
            }
        }
        return 0;
    }
    if (rq == TRIPI_HYBRID_RECURRENT_BF16) {
        uint64_t i = 0u;
#if defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__) && (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
        for (; i + 32u <= n_elems; i += 32u) {
            uint64_t bad = 0ULL;
            for (uint64_t k = 0u; k < 8u; k++) {
                uint64_t w = 0ULL;
                memcpy(&w, src + (i + k * 4u) * 2u, sizeof(w));
                bad |= (w & 0x7F807F807F807F80ULL) + 0x0080008000800080ULL;
            }
            if ((bad & 0x8000800080008000ULL) != 0ULL) {
                if (err && err_cap > 0u) snprintf(err, err_cap, "non-finite BF16 in recurrent state");
                return -1;
            }
        }
        for (; i + 4u <= n_elems; i += 4u) {
            uint64_t w = 0ULL;
            memcpy(&w, src + i * 2u, sizeof(w));
            uint64_t exp = w & 0x7F807F807F807F80ULL;
            if (((exp + 0x0080008000800080ULL) & 0x8000800080008000ULL) != 0ULL) {
                if (err && err_cap > 0u) snprintf(err, err_cap, "non-finite BF16 in recurrent state");
                return -1;
            }
        }
#endif
        for (; i < n_elems; i++) {
            uint16_t bits = (uint16_t)((uint16_t)src[i * 2u] | ((uint16_t)src[i * 2u + 1u] << 8));
            if ((bits & 0x7F80u) == 0x7F80u) {
                if (err && err_cap > 0u) snprintf(err, err_cap, "non-finite BF16 in recurrent state");
                return -1;
            }
        }
        return 0;
    }
    if (rq == TRIPI_HYBRID_RECURRENT_INT8_G32) {
        /* Once scale is finite non-negative FP16 (<= 65504.0) and q != -128 (|q| <= 127),
         * |q * sc| <= 8.32e6 << FLT_MAX is mathematically guaranteed finite. */
        uint64_t cursor = 0u;
        uint64_t rem = n_elems;
        while (rem > 0u) {
            uint64_t glen = (rem < (uint64_t)TRIPI_HYBRID_GROUP_SIZE)
                          ? rem : (uint64_t)TRIPI_HYBRID_GROUP_SIZE;
            uint16_t sb = (uint16_t)((uint16_t)src[cursor] | ((uint16_t)src[cursor + 1u] << 8));
            cursor += 2u;
            if ((sb & 0x8000u) != 0u) {
                if (err && err_cap > 0u) snprintf(err, err_cap, "negative FP16 scale in Int8Group32 recurrent state");
                return -1;
            }
            if ((sb & 0x7C00u) == 0x7C00u) {
                if (err && err_cap > 0u) snprintf(err, err_cap, "non-finite FP16 scale in Int8Group32 recurrent state");
                return -1;
            }
            if (glen == 32u) {
                uint64_t w[4];
                memcpy(w, src + cursor, sizeof(w));
                uint64_t neg128 = tripi_hs_swar_has_neg128_u64(w[0]) | tripi_hs_swar_has_neg128_u64(w[1]) |
                                  tripi_hs_swar_has_neg128_u64(w[2]) | tripi_hs_swar_has_neg128_u64(w[3]);
                if (neg128 != 0ULL) {
                    if (err && err_cap > 0u) snprintf(err, err_cap, "non-canonical q=-128 in Int8Group32 recurrent state");
                    return -1;
                }
                if (sb == 0u && ((w[0] | w[1] | w[2] | w[3]) != 0ULL)) {
                    if (err && err_cap > 0u) snprintf(err, err_cap, "zero scale with non-zero q in Int8Group32 recurrent state");
                    return -1;
                }
            } else {
                for (uint64_t j = 0u; j < glen; j++) {
                    int8_t q = (int8_t)src[cursor + j];
                    if (q == INT8_MIN) {
                        if (err && err_cap > 0u) snprintf(err, err_cap, "non-canonical q=-128 in Int8Group32 recurrent state");
                        return -1;
                    }
                    if (sb == 0u && q != 0) {
                        if (err && err_cap > 0u) snprintf(err, err_cap, "zero scale with non-zero q in Int8Group32 recurrent state");
                        return -1;
                    }
                }
            }
            cursor += glen;
            rem    -= glen;
        }
        return 0;
    }
    if (err && err_cap > 0u) snprintf(err, err_cap, "unsupported recurrent quantization mode");
    return -1;
}

static inline int tripi_hybrid_recurrent_encode_f32(const float *src,
                                                    uint64_t n_elems,
                                                    TriPiHybridRecurrentQuant rq,
                                                    uint8_t *dst,
                                                    size_t dst_cap,
                                                    size_t *out_bytes,
                                                    char *err,
                                                    size_t err_cap) {
    if (out_bytes) *out_bytes = 0u;
    uint64_t need = 0u;
    if (tripi_hybrid_recurrent_wire_bytes(n_elems, rq, &need) != 0) {
        if (err && err_cap > 0u) snprintf(err, err_cap, "recurrent wire size overflow");
        return -1;
    }
    if ((uint64_t)dst_cap < need) {
        if (err && err_cap > 0u) snprintf(err, err_cap, "recurrent output buffer too small");
        return -1;
    }
    if (n_elems == 0u) return 0;
    if (!src || !dst) {
        if (err && err_cap > 0u) snprintf(err, err_cap, "null recurrent encode buffer");
        return -1;
    }
    if (rq == TRIPI_HYBRID_RECURRENT_FP32) {
#if defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__) && (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
        if (tripi_hybrid_recurrent_validate((const uint8_t *)src, n_elems,
                                            TRIPI_HYBRID_RECURRENT_FP32, err, err_cap) != 0) {
            return -1;
        }
        memcpy(dst, src, (size_t)need);
#else
        for (uint64_t i = 0u; i < n_elems; i++) {
            if (!tripi_hs_f32_finite(src[i])) {
                if (err && err_cap > 0u) snprintf(err, err_cap, "non-finite FP32 in recurrent state");
                return -1;
            }
            uint32_t u = tripi_hs_f32_bits(src[i]);
            dst[i * 4u + 0u] = (uint8_t)(u & 0xFFu);
            dst[i * 4u + 1u] = (uint8_t)((u >> 8) & 0xFFu);
            dst[i * 4u + 2u] = (uint8_t)((u >> 16) & 0xFFu);
            dst[i * 4u + 3u] = (uint8_t)((u >> 24) & 0xFFu);
        }
#endif
        if (out_bytes) *out_bytes = (size_t)need;
        return 0;
    }
    if (rq == TRIPI_HYBRID_RECURRENT_BF16) {
        for (uint64_t i = 0u; i < n_elems; i++) {
            uint16_t b = 0u;
            if (tripi_hs_f32_to_bf16_finite(src[i], &b) != 0) {
                if (err && err_cap > 0u) snprintf(err, err_cap, "non-finite or overflow BF16 in recurrent state");
                return -1;
            }
            dst[i * 2u + 0u] = (uint8_t)(b & 0xFFu);
            dst[i * 2u + 1u] = (uint8_t)((b >> 8) & 0xFFu);
        }
        if (out_bytes) *out_bytes = (size_t)need;
        return 0;
    }
    if (rq == TRIPI_HYBRID_RECURRENT_INT8_G32) {
        uint64_t pos = 0u;
        size_t woff = 0u;
        while (pos < n_elems) {
            uint64_t glen = ((n_elems - pos) < (uint64_t)TRIPI_HYBRID_GROUP_SIZE)
                          ? (n_elems - pos) : (uint64_t)TRIPI_HYBRID_GROUP_SIZE;
            const float *chunk = src + pos;
            float amax = 0.0f;
            for (uint64_t j = 0u; j < glen; j++) {
                if (!tripi_hs_f32_finite(chunk[j])) {
                    if (err && err_cap > 0u) snprintf(err, err_cap, "non-finite FP32 in recurrent state");
                    return -1;
                }
                float ax = tripi_hs_bits_f32(tripi_hs_f32_bits(chunk[j]) & 0x7FFFFFFFu);
                if (ax > amax) amax = ax;
            }
            if (amax == 0.0f) {
                dst[woff] = 0u;
                dst[woff + 1u] = 0u;
                memset(dst + woff + 2u, 0, (size_t)glen);
                woff += 2u + (size_t)glen;
                pos  += glen;
                continue;
            }
            uint16_t sb = 0u;
            float s_eff = 0.0f;
            if (tripi_hs_f32_to_f16_finite(amax / 127.0f, &sb) != 0 ||
                tripi_hs_f16_to_f32_finite(sb, &s_eff) != 0) {
                if (err && err_cap > 0u) snprintf(err, err_cap, "Int8Group32 scale overflow");
                return -1;
            }
            if (s_eff == 0.0f) {
                sb = 0x0001u; /* smallest positive FP16 subnormal 2^-24 */
                (void)tripi_hs_f16_to_f32_finite(sb, &s_eff);
            }
            uint8_t qbuf[TRIPI_HYBRID_GROUP_SIZE];
            bool any_nz = false;
            for (uint64_t j = 0u; j < glen; j++) {
                int qi = tripi_hs_round_ties_even_clamp_i8(chunk[j] / s_eff);
                if (qi != 0) any_nz = true;
                qbuf[j] = (uint8_t)(int8_t)qi;
            }
            if (!any_nz) {
                dst[woff] = 0u;
                dst[woff + 1u] = 0u;
                memset(dst + woff + 2u, 0, (size_t)glen);
            } else {
                dst[woff]      = (uint8_t)(sb & 0xFFu);
                dst[woff + 1u] = (uint8_t)((sb >> 8) & 0xFFu);
                memcpy(dst + woff + 2u, qbuf, (size_t)glen);
            }
            woff += 2u + (size_t)glen;
            pos  += glen;
        }
        if (out_bytes) *out_bytes = woff;
        return 0;
    }
    if (err && err_cap > 0u) snprintf(err, err_cap, "unsupported recurrent quantization mode");
    return -1;
}

/* ---- Field validators & labels ---- */

bool tripi_hybrid_handle_valid(const char *handle);   /* 1..64 ASCII [A-Za-z0-9._:-] */
bool tripi_hybrid_tenant_valid(const char *tenant_id); /* required, non-empty, bounded printable */
bool tripi_hybrid_sha256_hex_valid(const char *hex);   /* exactly 64 hex chars */

const char *tripi_hybrid_family_magic(TriPiHybridFamily family);
const char *tripi_hybrid_family_name(TriPiHybridFamily family);
const char *tripi_hybrid_status_str(TriPiHybridStatus st);
int         tripi_hybrid_status_http(TriPiHybridStatus st);

/* ---- Envelope parse / validate ---- */

/* Parse and bounds-check the 152-byte common envelope. Never copies payload bytes.
 * Returns TRIPI_HYBRID_OK or TRIPI_HYBRID_ERR_INVALID. */
TriPiHybridStatus tripi_hybrid_envelope_parse(const uint8_t *body,
                                              size_t body_len,
                                              TriPiHybridEnvelope *out,
                                              char *err,
                                              size_t err_cap);

/* Parse, then enforce route family and configured fingerprints (fail closed when
 * either fingerprint is unconfigured). The adapter fingerprint is always enforced:
 * a page must carry the configured adapter fingerprint, or an all-zero one when no
 * adapter is loaded. */
TriPiHybridStatus tripi_hybrid_envelope_validate(const uint8_t *body,
                                                 size_t body_len,
                                                 TriPiHybridFamily route_family,
                                                 const TriPiHybridFingerprintPolicy *policy,
                                                 TriPiHybridEnvelope *out,
                                                 char *err,
                                                 size_t err_cap);

/* Full control-plane admission for a page body: envelope + route family + model /
 * tokenizer / adapter fingerprints, then the optional caller-supplied family-codec
 * validator (served geometry, page tmax, payload invariants). Mutates nothing and
 * never stores anything, so a rejected page can never enter the cache. */
TriPiHybridStatus tripi_hybrid_admit_page(const uint8_t *body,
                                          size_t body_len,
                                          TriPiHybridFamily route_family,
                                          const TriPiHybridFingerprintPolicy *policy,
                                          const TriPiHybridPageValidator *validator,
                                          TriPiHybridEnvelope *out,
                                          char *err,
                                          size_t err_cap);

/* ---- Tenant-scoped bounded cache ---- */

TriPiHybridCache *tripi_hybrid_cache_create(size_t max_bytes, size_t max_entries);
/* Destroy cache. Immediately frees all unreferenced entries; if any external zero-copy
 * TriPiHybridPageRef* is still retained, defers freeing those entries and the cache struct
 * until the final tripi_hybrid_cache_release() drains active_refs to 0 (zero UAF). */
void              tripi_hybrid_cache_destroy(TriPiHybridCache *cache);

/* Configure optional per-tenant byte/entry caps (0 = unlimited up to global cache caps). */
void              tripi_hybrid_cache_set_tenant_limits(TriPiHybridCache *cache,
                                                       size_t max_bytes_per_tenant,
                                                       size_t max_entries_per_tenant);

/* Configure optional persistent-lease TTL in milliseconds (0 = disabled / no expiry, default).
 * When > 0, explicit leases that have not been renewed within lease_ttl_ms expire automatically
 * (lease_count cleared to 0) on put, lookup, release, eviction, and stats sweeps so abandoned
 * leases cannot permanently starve cache capacity. */
void              tripi_hybrid_cache_set_lease_ttl_ms(TriPiHybridCache *cache,
                                                      uint64_t lease_ttl_ms);

/* Validate (tenant, handle, envelope, family, fingerprints) then store a private copy.
 * Identical re-put is idempotent; same key with different bytes is a conflict.
 * Does not acquire a persistent lease and never evicts existing entries (507 on full). */
TriPiHybridStatus tripi_hybrid_cache_put(TriPiHybridCache *cache,
                                         const char *tenant_id,
                                         const char *handle,
                                         const uint8_t *body,
                                         size_t body_len,
                                         TriPiHybridFamily route_family,
                                         const TriPiHybridFingerprintPolicy *policy,
                                         TriPiHybridPageInfo *out_info,
                                         char *err,
                                         size_t err_cap);

/* Extended store supporting server-leased persistent handles and safe LRU eviction:
 * - Identical re-put sets *out_reused = true and increments lease_count if acquire_lease.
 * - When allow_lru_evict is true and capacity is full, atomically evicts ONLY unleased,
 *   unreferenced (lease_count == 0 && refcount == 0) LRU entries after confirming the new
 *   entry will fit and allocating its buffer; actively leased or in-flight entries are
 *   never evicted (fails closed with TRIPI_HYBRID_ERR_FULL). */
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
                                            size_t err_cap);

/* Idempotent store/renew variant (X-TriPi-Hybrid-Renew: true):
 * - On an identical resident entry whose lease_count >= 1, refreshes LRU + lease TTL
 *   WITHOUT incrementing lease_count (preventing lease accumulation across repeated probes).
 * - On an identical resident entry with lease_count == 0 (when acquire_lease is true),
 *   sets lease_count = 1 and refreshes TTL/LRU.
 * - On a new entry, identical to tripi_hybrid_cache_put_ex(). */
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
                                               size_t err_cap);

/* Attach an explicit persistent lease onto an already-resident handle without re-uploading
 * page bytes. Strictly validates route_family and model/tokenizer/adapter fingerprints against
 * the stored envelope (fail closed on mismatch). Returns TRIPI_HYBRID_ERR_NOT_FOUND if absent. */
TriPiHybridStatus tripi_hybrid_cache_lease_acquire(TriPiHybridCache *cache,
                                                   const char *tenant_id,
                                                   const char *handle,
                                                   TriPiHybridFamily route_family,
                                                   const TriPiHybridFingerprintPolicy *policy,
                                                   TriPiHybridPageInfo *out_info,
                                                   char *err,
                                                   size_t err_cap);

/* Idempotent lease renewal for an already-resident handle (X-TriPi-Hybrid-Renew: true).
 * Refreshes LRU recency and lease TTL WITHOUT incrementing lease_count when lease_count >= 1
 * (if resident with lease_count == 0, attaches lease_count = 1). Fails closed on cross-family,
 * fingerprint mismatch, or absent handle (TRIPI_HYBRID_ERR_NOT_FOUND). */
TriPiHybridStatus tripi_hybrid_cache_lease_renew(TriPiHybridCache *cache,
                                                 const char *tenant_id,
                                                 const char *handle,
                                                 TriPiHybridFamily route_family,
                                                 const TriPiHybridFingerprintPolicy *policy,
                                                 TriPiHybridPageInfo *out_info,
                                                 char *err,
                                                 size_t err_cap);

/* Lookup strictly by (tenant_id, handle). Never crosses tenants. */
bool tripi_hybrid_cache_get(TriPiHybridCache *cache,
                            const char *tenant_id,
                            const char *handle,
                            TriPiHybridPageInfo *out_info);

/* Zero-copy lookup of metadata + pre-parsed common envelope by (tenant_id, handle). */
bool tripi_hybrid_cache_get_envelope(TriPiHybridCache *cache,
                                     const char *tenant_id,
                                     const char *handle,
                                     TriPiHybridPageInfo *out_info,
                                     TriPiHybridEnvelope *out_env);

/* Acquire a zero-copy ref-counted execution lease on (tenant_id, handle).
 * Keeps immutable page bytes alive across concurrent DELETE / revoke / eviction / destroy
 * until tripi_hybrid_cache_release() (or tripi_hybrid_cache_release_cb()) is called. */
TriPiHybridPageRef *tripi_hybrid_cache_acquire(TriPiHybridCache *cache,
                                               const char *tenant_id,
                                               const char *handle,
                                               TriPiHybridPageInfo *out_info,
                                               TriPiHybridEnvelope *out_env);
void                tripi_hybrid_cache_release(TriPiHybridCache *cache,
                                               TriPiHybridPageRef *ref);
void                tripi_hybrid_cache_release_cb(void *ctx, void *ref);

/* Lock-free accessors on a retained TriPiHybridPageRef*. */
const uint8_t      *tripi_hybrid_ref_blob(const TriPiHybridPageRef *ref);
size_t              tripi_hybrid_ref_len(const TriPiHybridPageRef *ref);
uint64_t            tripi_hybrid_ref_generation(const TriPiHybridPageRef *ref);
bool                tripi_hybrid_ref_is_revoked(TriPiHybridCache *cache,
                                                const TriPiHybridPageRef *ref);

/* Lease-aware release / delete or forced revocation for (tenant_id, handle):
 * - When force_revoke == false and lease_count > 1: decrements lease_count and keeps the
 *   handle resident (prevents DELETE races on shared content-addressed handles; returns false).
 * - When force_revoke == true or lease_count <= 1: unlinks entry from live lookup, bumps
 *   revocation_gen, and defers freeing bytes if in-flight refs > 0 (returns true). */
bool tripi_hybrid_cache_release_or_delete(TriPiHybridCache *cache,
                                          const char *tenant_id,
                                          const char *handle,
                                          bool force_revoke,
                                          TriPiHybridDeleteResult *out_res);

/* Family-checked lease-aware release / delete or forced revocation for (tenant_id, handle).
 * Under cache->mu, verifies the resident entry's family equals expected_family before mutating
 * lease_count or unlinking. Returns TRIPI_HYBRID_ERR_CROSS_FAMILY without modifying the handle
 * when the resident entry belongs to another family, TRIPI_HYBRID_ERR_NOT_FOUND when absent,
 * or TRIPI_HYBRID_OK on success (inspect out_res->deleted / out_res->remaining_leases). */
TriPiHybridStatus tripi_hybrid_cache_release_or_delete_family(TriPiHybridCache *cache,
                                                              const char *tenant_id,
                                                              const char *handle,
                                                              TriPiHybridFamily expected_family,
                                                              bool force_revoke,
                                                              TriPiHybridDeleteResult *out_res);

/* Forced logical revocation of (tenant_id, handle) regardless of lease_count. */
bool tripi_hybrid_cache_revoke(TriPiHybridCache *cache,
                               const char *tenant_id,
                               const char *handle,
                               TriPiHybridDeleteResult *out_res);

/* Revoke all live entries owned by tenant_id (or all entries across tenants).
 * Retained execution refs stay readable until release. Returns count unlinked. */
size_t tripi_hybrid_cache_revoke_tenant(TriPiHybridCache *cache,
                                        const char *tenant_id,
                                        uint64_t *out_revocation_gen);
size_t tripi_hybrid_cache_revoke_all(TriPiHybridCache *cache,
                                     uint64_t *out_revocation_gen);

/* Delete (tenant_id, handle) (lease-aware wrapper over release_or_delete(force=false)). */
bool tripi_hybrid_cache_delete(TriPiHybridCache *cache, const char *tenant_id, const char *handle);

size_t   tripi_hybrid_cache_entries(TriPiHybridCache *cache);
size_t   tripi_hybrid_cache_bytes(TriPiHybridCache *cache);
size_t   tripi_hybrid_cache_max_bytes(TriPiHybridCache *cache);
size_t   tripi_hybrid_cache_active_refs(TriPiHybridCache *cache);
uint64_t tripi_hybrid_cache_revocation_gen(TriPiHybridCache *cache);
void     tripi_hybrid_cache_stats(TriPiHybridCache *cache, TriPiHybridCacheStats *out);
bool     tripi_hybrid_cache_tenant_stats(TriPiHybridCache *cache,
                                         const char *tenant_id,
                                         TriPiHybridTenantStats *out);

/* Effective per-route request-body cap for the hybrid-state page load routes.
 * Never exceeds the 256 MiB transport ceiling and never exceeds the hybrid cache byte
 * cap (a page the cache cannot hold must be rejected before the body is buffered).
 * Ordinary JSON routes keep their own (much smaller) default cap. */
size_t tripi_hybrid_route_max_body(size_t cache_max_bytes);

/* ---- Capture-side prefix split (pure, tokenizer-agnostic) ---- */

/* Locate the unique occurrence of needle in hay. Returns 0 and writes *out_end (byte offset
 * one past the occurrence) ONLY when exactly one occurrence exists; returns <0 when the
 * needle is empty, absent, or ambiguous. */
int tripi_hybrid_locate_unique(const char *hay, size_t hay_len,
                               const char *needle, size_t needle_len,
                               size_t *out_end);

/* Per-token byte decoder supplied by the caller. The returned pointer stays valid until the
 * next call for the same user pointer. Returns 0 on success. */
typedef struct TriPiHybridTokenDecoder {
    int  (*decode_one)(void *user, int32_t tok_id, const char **out_ptr, size_t *out_len);
    void *user;
} TriPiHybridTokenDecoder;

/* SHA-256 over ids[0..n) encoded as little-endian u32 values. */
void tripi_hybrid_prefix_token_sha256(const int32_t *ids, uint32_t n,
                                      uint8_t out[TRIPI_SHA256_BYTES]);

/* Accept a prefix split ONLY when the decoded bytes of ids[0..n_pos) end exactly at
 * target_end AND the last needle_len decoded bytes equal needle (fail closed on a mid-token
 * split, a short prefix, or a boundary mismatch). */
int tripi_hybrid_split_prefix(const int32_t *ids, int32_t n_ids,
                              const TriPiHybridTokenDecoder *dec,
                              const char *needle, size_t needle_len,
                              size_t target_end,
                              uint32_t *out_n_pos,
                              uint8_t out_prefix_sha[TRIPI_SHA256_BYTES]);

/* Same prefix split as tripi_hybrid_split_prefix, plus a byte-exact cross-check: the
 * decoded bytes of ids[0..n_pos) must equal rendered[0..target_end). Fails closed on a
 * renderer/decoder disagreement, a short rendered prompt, a mid-token split, or a
 * boundary mismatch. */
int tripi_hybrid_split_prefix_rendered(const int32_t *ids, int32_t n_ids,
                                       const TriPiHybridTokenDecoder *dec,
                                       const char *needle, size_t needle_len,
                                       const char *rendered, size_t rendered_len,
                                       size_t target_end,
                                       uint32_t *out_n_pos,
                                       uint8_t out_prefix_sha[TRIPI_SHA256_BYTES]);

/* Separator collision guard: returns 0 only when sep occurs exactly once in hay AND
 * that occurrence ends exactly at expect_end. Anything else (absent, ambiguous, or a
 * colliding occurrence elsewhere) fails closed. */
int tripi_hybrid_separator_unique(const char *hay, size_t hay_len,
                                  const char *sep, size_t sep_len,
                                  size_t expect_end);

/* Fail-closed context-budget gate: returns 0 only when
 * n_prompt + generation_budget <= tmax, computed without overflow.
 * Returns <0 for negative inputs, for a sum that does not fit, and for a budget that
 * exceeds tmax. */
int tripi_hybrid_budget_fits(int64_t n_prompt, int64_t generation_budget, int64_t tmax);

/* 64-hex (upper or lower case) -> 32 bytes. */
bool tripi_hybrid_fp_from_hex(const char *hex, uint8_t out[TRIPI_SHA256_BYTES]);

/* Strict (tenant_id, handle) lookup returning metadata, the parsed envelope, and an optional
 * private malloc'd copy of the page bytes (caller frees *out_blob; pass NULL to skip the copy). */
bool tripi_hybrid_cache_copy(TriPiHybridCache *cache,
                             const char *tenant_id,
                             const char *handle,
                             TriPiHybridPageInfo *out_info,
                             TriPiHybridEnvelope *out_env,
                             uint8_t **out_blob,
                             size_t *out_len);

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_HYBRID_CACHE_H */
