/*
 * tripi_mkkv_cache.h - Thread-safe bounded LRU cache of verified compressed MKKV blobs,
 *                      strictly scoped by (tenant_id, page_handle) with ref-counted entries,
 *                      byte-derived page geometry, immutable trusted provenance metadata,
 *                      and a synchronized secondary index for automatic document routing (R4).
 */
#ifndef TRIPI_MKKV_CACHE_H
#define TRIPI_MKKV_CACHE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "tripi_json.h"
#include "tripi_mkkv.h"

#ifdef __cplusplus
extern "C" {
#endif

#define TRIPI_MKKV_CACHE_DEFAULT_MAX_BYTES   (512u * 1024u * 1024u)
#define TRIPI_MKKV_CACHE_DEFAULT_MAX_ENTRIES 64u
#define TRIPI_MKKV_HYDRATED_DEFAULT_MAX_BYTES   (512u * 1024u * 1024u)
#define TRIPI_MKKV_HYDRATED_DEFAULT_MAX_ENTRIES 16u
#define TRIPI_MKKV_PATH_META_DEFAULT_MAX_ENTRIES 1024u
#define TRIPI_MKKV_PATH_MAX_LEN                 4096u
#define TRIPI_MKKV_MAX_MANIFEST_BYTES           (1024u * 1024u)
#define TRIPI_MKKV_CACHE_HANDLE_MAX_LEN      64u
#define TRIPI_MKKV_CACHE_TENANT_MAX_LEN      63u
#define TRIPI_MKKV_CACHE_DOC_ID_MAX_LEN      128u
#define TRIPI_MKKV_CACHE_DOC_REV_MAX_LEN     128u
#define TRIPI_MKKV_CACHE_MODEL_ID_MAX_LEN    128u
#define TRIPI_MKKV_CACHE_SHA256_HEX_LEN      64u

#define TRIPI_MKKV_CACHE_OK           0
#define TRIPI_MKKV_CACHE_ERR_INVALID -1
#define TRIPI_MKKV_CACHE_ERR_CONFLICT -2
#define TRIPI_MKKV_CACHE_ERR_FULL    -3
#define TRIPI_MKKV_CACHE_ERR_OOM     -4

/* Trust classification for MKKV provenance metadata.
 * Zero-initialized metadata defaults safely to TRIPI_MKKV_PROV_CLIENT_UNTRUSTED.
 * ONLY TRIPI_MKKV_PROV_SERVER_VERIFIED qualifies for automatic routing. */
typedef enum {
    TRIPI_MKKV_PROV_CLIENT_UNTRUSTED = 0,
    TRIPI_MKKV_PROV_SERVER_VERIFIED  = 1
} TriPiMkkvProvenanceTrust;

/* Position policy bound into ctx_compat_sha256. */
typedef enum {
    TRIPI_MKKV_POS_ZERO_OFFSET_EXACT   = 0, /* Complete prefix starting at pos_offset == 0 */
    TRIPI_MKKV_POS_GLOBAL_ROPE_REBASED = 1  /* Global-only layers rebased via proportional RoPE */
} TriPiMkkvPosPolicy;

/* Canonical context-compatibility inputs hashed into ctx_compat_sha256.
 * Binds model, tokenizer, adapter, template/renderer/thinking, tenant, document
 * identity & revision, actual token-prefix digest, position policy, and KV geometry. */
typedef struct TriPiMkkvCtxCompatInput {
    const char        *model_fp;                 /* required: model fingerprint / ID */
    const char        *tokenizer_fp;             /* required: tokenizer fingerprint / ID */
    const char        *adapter_digest;           /* optional: canonical adapter weights/scales digest */
    const char        *template_id;              /* optional: chat template ID */
    const char        *renderer_digest;          /* optional: renderer version/digest */
    bool               enable_thinking;          /* thinking mode toggle */
    const char        *tenant_id;                /* required: authenticated tenant ID */
    const char        *doc_id;                   /* optional: bounded safe document ID */
    const char        *doc_rev;                  /* optional: document revision/content digest */
    const char        *compatible_prefix_sha256; /* required: 64-hex actual token-prefix digest */
    TriPiMkkvPosPolicy pos_policy;               /* required: position policy */
    int32_t            pos_offset;               /* >= 0; MUST be 0 for ZERO_OFFSET_EXACT */
    uint8_t            scope_id;                 /* MKKV scope_id (0..7) */
    uint8_t            quant_mask;               /* byte-derived TRIPI_MKKV_QUANT_MASK_* (0 if unspecified) */
    int32_t            kv_window;                /* local SWA window (0 if unspecified) */
    int32_t            global_kv_ring;           /* global KV ring capacity (0 if unspecified) */
    int32_t            rope_dim;                 /* proportional RoPE dim (even, >= 0) */
    double             rope_base;                /* proportional RoPE base (0.0 or finite > 1.0) */
    int64_t            captured_token_origin;    /* >= 0; MUST be 0 for ZERO_OFFSET_EXACT */
} TriPiMkkvCtxCompatInput;

/* Optional immutable provenance metadata attached to a resident MKKV cache entry.
 * Value-typed with bounded inline storage so zero-init is always valid and leak-free. */
typedef struct TriPiMkkvProvenance {
    TriPiMkkvProvenanceTrust provenance_trust;
    TriPiMkkvPosPolicy       pos_policy;
    int32_t                  pos_offset;
    char                     model_fp[TRIPI_MKKV_CACHE_MODEL_ID_MAX_LEN + 1u];
    char                     doc_id[TRIPI_MKKV_CACHE_DOC_ID_MAX_LEN + 1u];
    char                     doc_rev[TRIPI_MKKV_CACHE_DOC_REV_MAX_LEN + 1u];
    char                     compatible_prefix_sha256[TRIPI_MKKV_CACHE_SHA256_HEX_LEN + 1u];
    char                     ctx_compat_sha256[TRIPI_MKKV_CACHE_SHA256_HEX_LEN + 1u];
    int64_t                  captured_token_origin;
} TriPiMkkvProvenance;

typedef TriPiMkkvProvenance TriPiMkkvPutMeta;

typedef struct TriPiMkkvCache TriPiMkkvCache;

typedef struct TriPiMkkvCacheEntry {
    /* Immutable fields once published (safe to read lock-free while holding a retained ref) */
    char                tenant_id[64];
    char                handle[68];
    char                content_sha256[65];
    uint32_t            content_crc32;    /* IEEE 802.3 CRC32 of validated blob bytes */
    uint8_t            *blob;
    size_t              len;
    uint32_t            n_tokens;         /* strictly derived from validated MKKV wire bytes */
    bool                has_local;        /* strictly derived from validated MKKV wire bytes */
    bool                numeric_validated;/* true once put_ex completed full numeric validation */
    bool                head_dims_uniform_glob;
    bool                head_dims_uniform_swa;
    uint16_t            head_dim_glob;    /* uniform global head_dim (0 if none or mixed) */
    uint16_t            head_dim_swa;     /* uniform local SWA head_dim (0 if none or mixed) */
    uint16_t            max_layer_id;     /* maximum layer_id present in validated bytes */
    uint16_t            mkkv_version;     /* 1 or 2 */
    bool                is_mixed_v2;
    uint8_t             scope_id;         /* TriPiMkkvScope derived from validated bytes */
    TriPiMkkvQuant      page_quant;       /* v1 quant or uniform v2 quant */
    bool                is_uniform_quant;
    uint8_t             quant_mask;       /* bitmask of TRIPI_MKKV_QUANT_MASK_* across layers */
    uint16_t            n_kv_heads;
    uint16_t            n_layers;
    uint64_t            layer_mask;       /* bit i set iff layer_id i present in validated bytes */
    TriPiMkkvProvenance provenance;
    /* Private cache bookkeeping (access strictly under cache->mu) */
    uint64_t            lru_seq;
    int32_t             refcount;
    bool                in_cache;
    bool                in_doc_index;
    struct TriPiMkkvCacheEntry *free_next;
} TriPiMkkvCacheEntry;

/* Immutable hydrated FP16 layer slice inside a TriPiMkkvHydratedPage. */
typedef struct TriPiMkkvHydratedLayer {
    uint16_t        layer_id;
    uint16_t        head_dim;
    bool            is_global;
    TriPiMkkvQuant  quant;
    uint16_t       *k_f16;       /* [n_tokens * n_kv_heads * head_dim] contiguous FP16 */
    uint16_t       *v_f16;       /* [n_tokens * n_kv_heads * head_dim] contiguous FP16 */
    size_t          layer_bytes; /* bytes per K (== bytes per V) */
} TriPiMkkvHydratedLayer;

/* Tenant-isolated, refcounted, immutable hydrated FP16 page (validated + dequantized +
 * RoPE-rebased ONCE for a specific delta_pos = pos_offset - captured_token_origin). */
typedef struct TriPiMkkvHydratedPage {
    char                   tenant_id[64];
    char                   content_sha256[65];
    uint32_t               content_crc32;
    char                   model_fp[TRIPI_MKKV_CACHE_MODEL_ID_MAX_LEN + 1u];
    uint8_t                scope_id;
    uint16_t               n_kv_heads;
    uint32_t               n_tokens;
    uint16_t               n_layers;
    uint64_t               layer_mask;
    bool                   has_local;
    int64_t                delta_pos;
    int32_t                rope_dim;
    double                 rope_base;
    uint64_t               rope_base_bits;
    uint16_t              *slab;          /* single contiguous allocation backing all layers */
    size_t                 total_bytes;   /* exact FP16 K+V slab byte size */
    TriPiMkkvHydratedLayer layers[TRIPI_MKKV_MAX_LAYERS];
    /* Private bookkeeping (access strictly under cache->mu when cache-owned) */
    uint64_t               lru_seq;
    int32_t                refcount;
    bool                   in_cache;
    bool                   cache_owned;
    struct TriPiMkkvHydratedPage *free_next;
} TriPiMkkvHydratedPage;

/* Retained reference handle alias returned by both manual get_ref and auto lookup. */
typedef TriPiMkkvCacheEntry TriPiMkkvPageRef;

/* ---- Field validators & canonical label helpers ---- */

/* Validate handle: 1..=64 ASCII chars in [A-Za-z0-9._:-]. */
bool tripi_mkkv_cache_handle_valid(const char *handle);

/* Validate doc_id: 1..=128 ASCII chars in [A-Za-z0-9._:/@-], no leading '/', no "..". */
bool tripi_mkkv_cache_doc_id_valid(const char *doc_id);

/* Validate doc_rev: 1..=128 ASCII chars in [A-Za-z0-9._:-]. */
bool tripi_mkkv_cache_doc_rev_valid(const char *doc_rev);

/* Validate model_fp: 1..=128 ASCII chars in [A-Za-z0-9._:/@-], no leading '/', no "..". */
bool tripi_mkkv_cache_model_fp_valid(const char *model_fp);

/* Validate canonical lowercase 64-hex SHA-256 digest. */
bool tripi_mkkv_cache_sha256_valid(const char *hex);

const char *tripi_mkkv_provenance_trust_name(TriPiMkkvProvenanceTrust trust);
const char *tripi_mkkv_pos_policy_name(TriPiMkkvPosPolicy policy);

/* Format canonical content-addressed handle "mkkv_<first 32 lowercase hex>" into out[48]. */
int tripi_mkkv_cache_make_content_handle(const char sha256_hex[65], char out_handle[48]);

/* ---- Provenance & context-compatibility digest helpers ---- */

/* Compute domain-separated SHA-256 digest of exact prompt token IDs. Returns 0 or -1. */
int tripi_mkkv_compute_token_prefix_sha256(const int32_t *tokens, size_t n_tokens,
                                           char out_hex[65]);

/* Compute domain-separated canonical ctx_compat_sha256 binding model, tokenizer, adapter,
 * template/renderer/thinking, tenant, doc_id/doc_rev, token-prefix digest, position policy,
 * and KV geometry. Returns 0 on success, -1 on invalid inputs. */
int tripi_mkkv_compute_ctx_compat_sha256(const TriPiMkkvCtxCompatInput *in,
                                         char out_hex[65]);

/* Initialize TriPiMkkvPutMeta to safe untrusted defaults. */
void tripi_mkkv_put_meta_init(TriPiMkkvPutMeta *meta);

/* Populate client-supplied untrusted metadata (always forces CLIENT_UNTRUSTED and empty ctx_compat).
 * Any NULL/empty optional field is left unset. Returns 0 on success, -1 on invalid format. */
int tripi_mkkv_put_meta_set_client(TriPiMkkvPutMeta *meta,
                                   const char *doc_id,
                                   const char *doc_rev,
                                   const char *compatible_prefix_sha256);

/* Populate server-verified metadata by computing ctx_compat_sha256 directly from ctx_in
 * and setting provenance_trust = TRIPI_MKKV_PROV_SERVER_VERIFIED. Returns 0 or -1. */
int tripi_mkkv_put_meta_set_server_verified(TriPiMkkvPutMeta *meta,
                                            const TriPiMkkvCtxCompatInput *ctx_in);

/* Copy byte-derived scope_id and quant_mask from a validated TriPiMkkvParsed into ctx_in. */
void tripi_mkkv_ctx_compat_bind_parsed(TriPiMkkvCtxCompatInput *ctx_in,
                                       const TriPiMkkvParsed *parsed);

/* ---- JSON metadata parser / serializer helpers for POST /v1/mongrelkv/pages ---- */

/* Parse optional client metadata (doc_id, doc_rev, compatible_prefix_sha256) from raw JSON
 * request body without external JSON library linkage. Strictly rejects malformed JSON,
 * embedded NULs, duplicate metadata keys, wrong types, invalid formats, and any client
 * attempt to specify provenance_trust or ctx_compat_sha256. Always sets CLIENT_UNTRUSTED.
 * Returns 0 on success, -1 on error. */
int tripi_mkkv_cache_parse_put_meta_json(const char *json, size_t json_len,
                                         TriPiMkkvPutMeta *out_meta,
                                         char *err, size_t err_cap);

/* Same strict validation operating directly on an already-parsed TriPiJson object
 * (inspects TriPiJson struct fields directly without calling external tripi_json.c symbols). */
int tripi_mkkv_cache_parse_put_meta_jobj(const TriPiJson *jobj,
                                         TriPiMkkvPutMeta *out_meta,
                                         char *err, size_t err_cap);

/* Serialize byte-derived geometry & provenance metadata of a retained entry to RFC-8259 JSON.
 * If wrap_object is true, writes a complete JSON object "{...}" including page_handle/sha256/
 * bytes/n_tokens/has_local. If wrap_object is false, writes comma-separated key/value fields
 * suitable for appending inside an existing JSON object response.
 * Lock-free on a retained entry (reads only immutable entry fields).
 * Always writes required byte length (excluding NUL) to *out_len when non-NULL.
 * Returns 0 on success, -1 on invalid arguments or insufficient out_cap. */
int tripi_mkkv_cache_format_meta_json(const TriPiMkkvCacheEntry *entry,
                                      bool wrap_object,
                                      char *out_buf,
                                      size_t out_cap,
                                      size_t *out_len);

/* ---- Cache lifecycle, storage, lookup & invalidation ---- */

TriPiMkkvCache *tripi_mkkv_cache_create(size_t max_bytes, size_t max_entries);

/* Destroy cache. Immediately unlinks and frees all unreferenced entries; if any external
 * TriPiMkkvPageRef* is still retained, defers freeing those entries and the cache object
 * until the final tripi_mkkv_cache_release() drains active_refs to 0 (zero UAF, zero abort).
 * Callers should drain active refs first and may verify tripi_mkkv_cache_active_refs() == 0. */
void            tripi_mkkv_cache_destroy(TriPiMkkvCache *cache);

/* Return count of currently retained external TriPiMkkvPageRef* references. */
size_t          tripi_mkkv_cache_active_refs(TriPiMkkvCache *cache);

/* Store a verified compressed MKKV blob under immutable (tenant_id, handle) with optional
 * provenance metadata (NULL = empty CLIENT_UNTRUSTED metadata).
 * Strictly parses and validates MKKV v1/v2 binary wire format and numeric finiteness/FP16 range;
 * derives scope, quantization, layer mask, has_local, and token count EXCLUSIVELY from the bytes.
 * Idempotent if (tenant_id, handle) already exists with identical bytes AND identical metadata;
 * returns TRIPI_MKKV_CACHE_ERR_CONFLICT on byte mismatch, metadata mismatch, reserved mkkv_
 * handle mismatch, or duplicate SERVER_VERIFIED secondary auto-routing key.
 * Returns TRIPI_MKKV_CACHE_OK (0), ERR_INVALID (-1), ERR_CONFLICT (-2), ERR_FULL (-3), ERR_OOM (-4). */
int tripi_mkkv_cache_put_ex(TriPiMkkvCache *cache,
                            const char *tenant_id,
                            const char *handle,
                            const uint8_t *blob,
                            size_t len,
                            const TriPiMkkvPutMeta *meta);

/* Legacy 7-argument wrapper preserved for existing callers.
 * Rejects n_tokens == 0; otherwise ignores caller-supplied n_tokens/has_local claims and
 * derives all page fields strictly from validated binary MKKV bytes with CLIENT_UNTRUSTED meta. */
int tripi_mkkv_cache_put(TriPiMkkvCache *cache,
                         const char *tenant_id,
                         const char *handle,
                         const uint8_t *blob,
                         size_t len,
                         uint32_t n_tokens,
                         bool has_local);

/* Manual handle lookup: look up (tenant_id, handle) and return a ref-counted handle
 * (caller MUST call tripi_mkkv_cache_release). NEVER silently reroutes to another entry.
 * Returns NULL if absent or owned by a different tenant. */
TriPiMkkvCacheEntry *tripi_mkkv_cache_get_ref(TriPiMkkvCache *cache,
                                              const char *tenant_id,
                                              const char *handle);

/* Verify optional request-level expected_crc32 / expected_sha256 pins against an
 * already-retained cache entry (constant-time, fail-closed). Returns 0 on match, -1 on mismatch. */
int tripi_mkkv_cache_verify_entry_pins(const TriPiMkkvCacheEntry *entry,
                                       const TriPiMkkvDigestPins *pins,
                                       char *err,
                                       size_t err_cap);

/* Manual handle lookup with fail-closed request-level expected_crc32 / expected_sha256 pin
 * enforcement. On pin mismatch sets *out_pin_mismatch = true (if non-NULL), releases the entry,
 * and returns NULL. */
TriPiMkkvCacheEntry *tripi_mkkv_cache_get_ref_verified(TriPiMkkvCache *cache,
                                                       const char *tenant_id,
                                                       const char *handle,
                                                       const TriPiMkkvDigestPins *pins,
                                                       bool *out_pin_mismatch,
                                                       char *err,
                                                       size_t err_cap);

/* ---- Bounded Tenant-Isolated Hydrated FP16 Cache ---- */

typedef struct {
    size_t   entries;
    size_t   bytes;
    size_t   max_entries;
    size_t   max_bytes;
    size_t   active_refs;
    uint64_t hits;
    uint64_t misses;
    uint64_t evictions;
    uint64_t invalidations;
    uint64_t hydrate_ops;
    size_t   path_meta_entries;
    size_t   path_meta_max_entries;
    uint64_t stat_fast_path_hits;
    uint64_t stat_fast_path_misses;
    uint64_t stat_stale_evictions;
    uint64_t disk_reads;
} TriPiMkkvHydratedStats;

typedef struct {
    bool     valid;
    uint64_t dev;
    uint64_t ino;
    uint64_t size;
    int64_t  mtime_sec;
    int64_t  mtime_nsec;
    int64_t  ctime_sec;
    int64_t  ctime_nsec;
} TriPiMkkvFileIdentity;

typedef struct {
    bool immutable_page_cache; /* default false (TOCTOU-safe) */
    bool strict_disk_reverify; /* default false; env TRIPI_MKKV_STRICT_DISK_REVERIFY=1 / MONGRELKV_STRICT_DISK_REVERIFY=1 */
} TriPiMkkvPathLoadOpts;

typedef struct {
    bool   path_meta_hit;
    bool   hydrated_fast_path_hit;
    bool   stale_eviction;
    size_t file_read_count;
    size_t hash_count;
} TriPiMkkvPathLoadStats;

/* Configure hydrated FP16 cache bounds (0 disables caching while still allowing single-pass
 * standalone hydration). Evicts excess unreferenced entries immediately. */
int tripi_mkkv_cache_set_hydrated_limits(TriPiMkkvCache *cache,
                                         size_t max_bytes,
                                         size_t max_entries);

/* Configure bounded LRU path-metadata cache entry cap (default 1024; 0 disables). */
int tripi_mkkv_cache_set_path_meta_limit(TriPiMkkvCache *cache, size_t max_entries);

/* Stat-verified hydrated-first confined path loader for .mkkv pages.
 * Under default immutable_page_cache=false and strict_disk_reverify=false:
 *   - Confines base_dir/rel_path via component-wise O_NOFOLLOW + fstatat(AT_SYMLINK_NOFOLLOW, S_ISREG).
 *   - If (dev, ino, size, mtime, ctime) matches lightweight cached metadata, verifies caller
 *     expected_crc32 / expected_sha256 pins in constant time and checks hydrated residency
 *     BEFORE reading the blob from disk (0 disk read / 0 re-hash on warm hydrated hit).
 *   - On any stat mismatch (including same-size in-place overwrite with restored mtime where
 *     ctime changes) or hydrated miss: evicts stale metadata fail-closed and falls back to full
 *     confined disk read with pre/post fstat(fd) verification + SHA-256/CRC32 hashing. */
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
                                         size_t err_cap);

size_t tripi_mkkv_cache_path_meta_clear(TriPiMkkvCache *cache);
size_t tripi_mkkv_cache_path_meta_wipe_tenant(TriPiMkkvCache *cache, const char *tenant_id);
size_t tripi_mkkv_cache_path_meta_wipe_path(TriPiMkkvCache *cache,
                                            const char *tenant_id,
                                            const char *canonical_path);

/* Single-pass validate + dequant + RoPE (at delta_pos = pos_offset - captured_token_origin)
 * backed by the bounded tenant-isolated hydrated FP16 cache (cache may be NULL for standalone
 * single-pass hydration). Enforces pins (expected_crc32 / expected_sha256) fail-closed on BOTH
 * hits and misses. Caller MUST release *out_page via tripi_mkkv_cache_hydrated_release(). */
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
                                         size_t err_cap);

/* Same as tripi_mkkv_cache_get_or_hydrate_blob, operating on a retained compressed cache entry
 * (reuses precomputed immutable SHA-256 & IEEE CRC32 without re-hashing, while still enforcing
 * request-level pins fail-closed on every hit). */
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
                                          size_t err_cap);

/* Release a retained hydrated FP16 page (safe when cache == NULL for standalone pages). */
void tripi_mkkv_cache_hydrated_release(TriPiMkkvCache *cache, TriPiMkkvHydratedPage *page);

/* Invalidate ALL hydrated FP16 cache entries (called automatically on clear/export).
 * Returns number of hydrated entries invalidated. */
size_t tripi_mkkv_cache_hydrated_clear(TriPiMkkvCache *cache);

/* Invalidate hydrated FP16 entries belonging to tenant_id. Returns number removed. */
size_t tripi_mkkv_cache_hydrated_wipe_tenant(TriPiMkkvCache *cache, const char *tenant_id);

void tripi_mkkv_cache_hydrated_stats(TriPiMkkvCache *cache, TriPiMkkvHydratedStats *out);

/* Automatic document-routing secondary index lookup by exact
 * (tenant_id, doc_id, ctx_compat_sha256, compatible_prefix_sha256).
 * Enforces trust invariant: ONLY entries with TRIPI_MKKV_PROV_SERVER_VERIFIED are ever
 * indexed or returned. Client-untrusted uploads NEVER match.
 * Returns a retained TriPiMkkvPageRef* (caller MUST call tripi_mkkv_cache_release), or NULL. */
TriPiMkkvPageRef *tripi_mkkv_cache_lookup_auto_by_doc(TriPiMkkvCache *cache,
                                                      const char *tenant_id,
                                                      const char *doc_id,
                                                      const char *ctx_compat_sha256,
                                                      const char *compatible_prefix_sha256);

void tripi_mkkv_cache_release(TriPiMkkvCache *cache, TriPiMkkvCacheEntry *entry);

/* Delete (tenant_id, handle) from primary table and secondary index. In-flight retained
 * references stay safely readable until release. Returns true if an entry was removed. */
bool tripi_mkkv_cache_del(TriPiMkkvCache *cache,
                          const char *tenant_id,
                          const char *handle);

/* Remove ALL entries (primary + secondary index) belonging to tenant_id.
 * Retained references stay readable until release. Returns number of entries removed. */
size_t tripi_mkkv_cache_wipe_tenant(TriPiMkkvCache *cache, const char *tenant_id);

/* Remove ALL entries (primary + secondary index) matching model_fp (or all entries if
 * model_fp is NULL/empty). Retained references stay readable until release. Returns count. */
size_t tripi_mkkv_cache_wipe_model(TriPiMkkvCache *cache, const char *model_fp);

/* Bind active model_fp on the cache and immediately wipe every entry (primary + secondary
 * index) whose model_fp does not match model_fp (including untagged legacy entries).
 * Subsequent untagged PUTs inherit model_fp. Passing NULL/empty wipes all entries and
 * unbinds active model_fp. Writes removed entry count to *out_wiped when non-NULL.
 * Returns 0 on success, -1 on invalid cache or invalid model_fp. */
int tripi_mkkv_cache_set_model(TriPiMkkvCache *cache, const char *model_fp, size_t *out_wiped);

/* Remove ALL entries from primary table and secondary index. Retained refs stay valid
 * until release. Returns number of entries removed. */
size_t tripi_mkkv_cache_clear(TriPiMkkvCache *cache);

typedef struct {
    size_t   entries;
    size_t   bytes;
    uint64_t hits;
    uint64_t misses;
    uint64_t evictions;
    size_t   doc_index_entries;
    size_t   active_refs;
    uint64_t auto_hits;
    uint64_t auto_misses;
} TriPiMkkvCacheStats;

void tripi_mkkv_cache_stats(TriPiMkkvCache *cache, TriPiMkkvCacheStats *out);

/* Return configured maximum compressed cache byte capacity (0 if cache is NULL). */
size_t tripi_mkkv_cache_max_bytes(TriPiMkkvCache *cache);

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_MKKV_CACHE_H */
