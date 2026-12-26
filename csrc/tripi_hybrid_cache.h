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

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "tripi_hash.h"

#ifdef __cplusplus
extern "C" {
#endif

#define TRIPI_HYBRID_ENVELOPE_BYTES        152u
#define TRIPI_HYBRID_VERSION_V1            1u
#define TRIPI_HYBRID_FLAG_ENABLE_THINKING  0x0001u
#define TRIPI_HYBRID_MAX_PAGE_BYTES        (256u * 1024u * 1024u)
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
