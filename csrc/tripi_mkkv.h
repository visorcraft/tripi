/*
 * tripi_mkkv.h - Canonical MKKV v1/v2 Wire Codec, Strict Validator, Dequantizer,
 *                and Gemma4 Proportional RoPE Rebaser for MongrelKV Pages.
 *
 * Matches mindfall/src/memory_page.rs and mindfall/src/kv_economics.rs bit-for-bit.
 */
#ifndef TRIPI_MKKV_H
#define TRIPI_MKKV_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#ifdef __cplusplus
extern "C" {
#endif

#define TRIPI_MKKV_MAGIC            "MKKV"
#define TRIPI_MKKV_VERSION_V1       1u
#define TRIPI_MKKV_VERSION_V2       2u
#define TRIPI_MKKV_QUANT_MIXED_V2   0xFFu
#define TRIPI_MKKV_HEADER_BYTES     20u
#define TRIPI_MKKV_V1_DESC_BYTES    22u
#define TRIPI_MKKV_V2_DESC_BYTES    24u
/* Default MKKV wire and worst-case FP32 decoded ceilings use TriPi's
 * conservative 16-32 GB ARM64/NPU unified-memory resource profile (512 MiB
 * wire / 2 GiB FP32 decoded, hard 2 GiB / 8 GiB, narrower than MongrelKV
 * v1.2.0's 1 GiB / 4 GiB defaults and 4 GiB / 16 GiB hard caps) while
 * supporting 30B-class models at 4K-12K+ tokens out of the box. Both ceilings
 * can be overridden fail-closed via TRIPI_MKKV_MAX_BLOB_BYTES /
 * MONGRELKV_MAX_BLOB_BYTES and TRIPI_MKKV_MAX_DECODED_BYTES /
 * MONGRELKV_MAX_DECODED_BYTES. */
#define TRIPI_MKKV_MAX_BLOB_BYTES          ((size_t)(512u * 1024u * 1024u))
#if SIZE_MAX > 0xFFFFFFFFu
#define TRIPI_MKKV_MAX_DECODED_BYTES       ((size_t)(2ULL * 1024ULL * 1024ULL * 1024ULL))
#define TRIPI_MKKV_HARD_MAX_BLOB_BYTES     ((size_t)(2ULL * 1024ULL * 1024ULL * 1024ULL))
#define TRIPI_MKKV_HARD_MAX_DECODED_BYTES  ((size_t)(8ULL * 1024ULL * 1024ULL * 1024ULL))
#else
#define TRIPI_MKKV_MAX_DECODED_BYTES       ((size_t)(512u * 1024u * 1024u))
#define TRIPI_MKKV_HARD_MAX_BLOB_BYTES     TRIPI_MKKV_MAX_BLOB_BYTES
#define TRIPI_MKKV_HARD_MAX_DECODED_BYTES  TRIPI_MKKV_MAX_DECODED_BYTES
#endif
#define TRIPI_MKKV_MAX_LAYERS              64u
#define TRIPI_MKKV_GENERIC_MAX_LAYERS      64u
#define TRIPI_MKKV_MAX_HEAD_DIM            65535u
#define TRIPI_MKKV_FWHT_MAX_HEAD_DIM       32768u
#define TRIPI_MKKV_ROPE_MAX_HEAD_DIM       65536u
#define TRIPI_MKKV_STACK_HEAD_DIM          1024u
#define TRIPI_MKKV_MLA_B512_ROT_DIM        512u
#define TRIPI_MKKV_MLA_B512_HEAD_DIM       576u
#ifndef TRIPI_MKKV_MAX_ROPE_DELTA_POS
#define TRIPI_MKKV_MAX_ROPE_DELTA_POS      9007199254740991LL /* 2^53 - 1 exact IEEE-754 FP64 bound */
#endif

static inline int tripi_mkkv_parse_strict_positive_size_env(const char *env_name,
                                                            const char *raw,
                                                            size_t hard_max,
                                                            size_t *out,
                                                            char *err,
                                                            size_t err_cap) {
    if (!raw || !out) return -1;
    if (raw[0] == '\0') {
        if (err && err_cap) {
            snprintf(err, err_cap, "invalid %s='': expected positive integer byte count", env_name);
        }
        return -1;
    }
    uint64_t acc = 0u;
    for (const unsigned char *p = (const unsigned char *)raw; *p != '\0'; ++p) {
        if (*p < '0' || *p > '9') {
            if (err && err_cap) {
                snprintf(err, err_cap, "invalid %s='%s': expected positive decimal integer", env_name, raw);
            }
            return -1;
        }
        uint64_t d = (uint64_t)(*p - '0');
        if (acc > ((uint64_t)hard_max - d) / 10u) {
            if (err && err_cap) {
                snprintf(err, err_cap, "invalid %s='%s': exceeds hard limit %zu bytes",
                         env_name, raw, hard_max);
            }
            return -1;
        }
        acc = acc * 10u + d;
    }
    if (acc == 0u || acc > (uint64_t)hard_max) {
        if (err && err_cap) {
            snprintf(err, err_cap, "invalid %s='%s': must be in 1..=%zu bytes",
                     env_name, raw, hard_max);
        }
        return -1;
    }
    *out = (size_t)acc;
    return 0;
}

static inline int tripi_mkkv_resolve_byte_limit_envs(const char *primary_env,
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
        if (tripi_mkkv_parse_strict_positive_size_env(primary_env, v1, hard_max, &p1, err, err_cap) != 0) {
            return -1;
        }
        has1 = true;
    }
    if (v2 != NULL) {
        if (tripi_mkkv_parse_strict_positive_size_env(compat_env, v2, hard_max, &p2, err, err_cap) != 0) {
            return -1;
        }
        has2 = true;
    }
    if (has1 && has2 && p1 != p2) {
        if (err && err_cap) {
            snprintf(err, err_cap, "conflicting byte limit env vars %s=%zu and %s=%zu",
                     primary_env, p1, compat_env, p2);
        }
        return -1;
    }
    *out = has1 ? p1 : (has2 ? p2 : default_val);
    return 0;
}

static inline int tripi_mkkv_resolve_max_blob_bytes(size_t *out, char *err, size_t err_cap) {
    return tripi_mkkv_resolve_byte_limit_envs(
        "TRIPI_MKKV_MAX_BLOB_BYTES",
        "MONGRELKV_MAX_BLOB_BYTES",
        TRIPI_MKKV_MAX_BLOB_BYTES,
        TRIPI_MKKV_HARD_MAX_BLOB_BYTES,
        out,
        err,
        err_cap);
}

static inline int tripi_mkkv_resolve_max_decoded_bytes(size_t *out, char *err, size_t err_cap) {
    return tripi_mkkv_resolve_byte_limit_envs(
        "TRIPI_MKKV_MAX_DECODED_BYTES",
        "MONGRELKV_MAX_DECODED_BYTES",
        TRIPI_MKKV_MAX_DECODED_BYTES,
        TRIPI_MKKV_HARD_MAX_DECODED_BYTES,
        out,
        err,
        err_cap);
}

/* Canonical normalized quant kinds matching MongrelKV v1.2.0 / mk_mkkv_quant_t. */
typedef enum {
    TRIPI_MKKV_QUANT_BF16                   = 0,
    TRIPI_MKKV_QUANT_INT8_G32               = 1,
    TRIPI_MKKV_QUANT_INT4_G32               = 2,
    TRIPI_MKKV_QUANT_K_INT8_V_INT4_G32_FWHT = 4,
    TRIPI_MKKV_QUANT_K_INT4_V_INT4_G32_FWHT = 5,
    TRIPI_MKKV_QUANT_MLA_INT4_G32_FWHT      = 6,
    TRIPI_MKKV_QUANT_MLA_INT4_G32_FWHT_B512 = 7
} TriPiMkkvQuant;

#define TRIPI_MKKV_QUANT_MASK_BF16                   (1u << TRIPI_MKKV_QUANT_BF16)
#define TRIPI_MKKV_QUANT_MASK_INT8_G32               (1u << TRIPI_MKKV_QUANT_INT8_G32)
#define TRIPI_MKKV_QUANT_MASK_INT4_G32               (1u << TRIPI_MKKV_QUANT_INT4_G32)
#define TRIPI_MKKV_QUANT_MASK_K_INT8_V_INT4_G32_FWHT (1u << TRIPI_MKKV_QUANT_K_INT8_V_INT4_G32_FWHT)
#define TRIPI_MKKV_QUANT_MASK_K_INT4_V_INT4_G32_FWHT (1u << TRIPI_MKKV_QUANT_K_INT4_V_INT4_G32_FWHT)
#define TRIPI_MKKV_QUANT_MASK_MLA_INT4_G32_FWHT      (1u << TRIPI_MKKV_QUANT_MLA_INT4_G32_FWHT)
#define TRIPI_MKKV_QUANT_MASK_MLA_INT4_G32_FWHT_B512 (1u << TRIPI_MKKV_QUANT_MLA_INT4_G32_FWHT_B512)
#define TRIPI_MKKV_QUANT_MASK_ALL                    ((uint8_t)( \
    TRIPI_MKKV_QUANT_MASK_BF16 | \
    TRIPI_MKKV_QUANT_MASK_INT8_G32 | \
    TRIPI_MKKV_QUANT_MASK_INT4_G32 | \
    TRIPI_MKKV_QUANT_MASK_K_INT8_V_INT4_G32_FWHT | \
    TRIPI_MKKV_QUANT_MASK_K_INT4_V_INT4_G32_FWHT | \
    TRIPI_MKKV_QUANT_MASK_MLA_INT4_G32_FWHT | \
    TRIPI_MKKV_QUANT_MASK_MLA_INT4_G32_FWHT_B512))

typedef enum {
    TRIPI_MKKV_SCOPE_FULL_0_23       = 0,
    TRIPI_MKKV_SCOPE_TOP_17_23       = 1,
    TRIPI_MKKV_SCOPE_DONOR_22_23     = 2,
    TRIPI_MKKV_SCOPE_DONOR_23_ONLY   = 3,
    TRIPI_MKKV_SCOPE_FA_5_11_17_23   = 4,
    TRIPI_MKKV_SCOPE_FA_PLUS_22      = 5,
    TRIPI_MKKV_SCOPE_FA_PLUS_TOP17   = 6,
    TRIPI_MKKV_SCOPE_TOP_11_23       = 7,
    TRIPI_MKKV_SCOPE_GENERIC_GLOBAL  = 8,
    TRIPI_MKKV_SCOPE_GENERIC_MLA     = 9
} TriPiMkkvScope;

/* Zero-copy view into one validated layer inside an MKKV v1 or v2 blob. */
typedef struct {
    uint16_t       layer_id;
    uint16_t       head_dim;
    bool           is_global;
    TriPiMkkvQuant quant;
    uint8_t        group_size;
    const uint8_t *k_data;
    size_t         k_len;
    const uint8_t *v_data;
    size_t         v_len;
    const uint8_t *k_scales_f16;
    size_t         k_scales_len;
    const uint8_t *v_scales_f16;
    size_t         v_scales_len;
} TriPiMkkvLayerView;

/* Internal runtime parsed MKKV v1/v2 view (up to 64 layers matching MKKV-v2).
 * Derive layer_mask/quant_mask/has_local via tripi_mkkv_summarize_parsed(). */
typedef struct {
    uint16_t           version;
    bool               is_mixed_v2;
    uint8_t            scope_id;
    TriPiMkkvQuant     page_quant;
    uint16_t           group_size;
    uint16_t           n_kv_heads;
    uint32_t           n_tokens;
    uint16_t           n_layers;
    TriPiMkkvLayerView layers[TRIPI_MKKV_MAX_LAYERS];
} TriPiMkkvParsed;

/* Byte-derived summary of a validated MKKV v1/v2 page (never from caller claims). */
typedef struct {
    uint16_t       version;
    bool           is_mixed_v2;
    uint8_t        scope_id;
    bool           has_local;
    bool           is_uniform_quant;
    TriPiMkkvQuant uniform_quant;
    uint8_t        quant_mask;
    uint16_t       n_kv_heads;
    uint16_t       n_layers;
    uint32_t       n_tokens;
    uint64_t       layer_mask;
} TriPiMkkvPageSummary;

/* Header-inline byte-derived summary & label helpers (no extra DSO exports required). */
static inline void tripi_mkkv_summarize_parsed(const TriPiMkkvParsed *p,
                                               TriPiMkkvPageSummary *out) {
    if (!out) return;
    out->version          = 0u;
    out->is_mixed_v2      = false;
    out->scope_id         = 0u;
    out->has_local        = false;
    out->is_uniform_quant = false;
    out->uniform_quant    = TRIPI_MKKV_QUANT_BF16;
    out->quant_mask       = 0u;
    out->n_kv_heads       = 0u;
    out->n_layers         = 0u;
    out->n_tokens         = 0u;
    out->layer_mask       = 0ULL;
    if (!p || p->n_layers == 0u || p->n_layers > TRIPI_MKKV_MAX_LAYERS) return;

    uint64_t lmask = 0ULL;
    uint8_t  qmask = 0u;
    bool     local = false;
    TriPiMkkvQuant first_q = p->layers[0].quant;
    bool     uniform = true;

    for (uint16_t i = 0; i < p->n_layers; i++) {
        const TriPiMkkvLayerView *lv = &p->layers[i];
        if (lv->layer_id < 64u) lmask |= (1ULL << lv->layer_id);
        if ((unsigned)lv->quant <= (unsigned)TRIPI_MKKV_QUANT_MLA_INT4_G32_FWHT_B512 &&
            (unsigned)lv->quant != 3u) {
            qmask |= (uint8_t)(1u << (unsigned)lv->quant);
        }
        if (!lv->is_global) local = true;
        if (lv->quant != first_q) uniform = false;
    }

    out->version          = p->version;
    out->is_mixed_v2      = p->is_mixed_v2;
    out->scope_id         = p->scope_id;
    out->has_local        = local;
    out->is_uniform_quant = uniform;
    out->uniform_quant    = uniform ? first_q : p->page_quant;
    out->quant_mask       = qmask;
    out->n_kv_heads       = p->n_kv_heads;
    out->n_layers         = p->n_layers;
    out->n_tokens         = p->n_tokens;
    out->layer_mask       = lmask;
}

static inline const char *tripi_mkkv_scope_name(uint8_t scope_id) {
    switch (scope_id) {
        case TRIPI_MKKV_SCOPE_FULL_0_23:     return "full_0_23";
        case TRIPI_MKKV_SCOPE_TOP_17_23:     return "top_17_23";
        case TRIPI_MKKV_SCOPE_DONOR_22_23:   return "donor_22_23";
        case TRIPI_MKKV_SCOPE_DONOR_23_ONLY: return "donor_23_only";
        case TRIPI_MKKV_SCOPE_FA_5_11_17_23: return "fa_5_11_17_23";
        case TRIPI_MKKV_SCOPE_FA_PLUS_22:    return "fa_plus_22";
        case TRIPI_MKKV_SCOPE_FA_PLUS_TOP17: return "fa_plus_top17";
        case TRIPI_MKKV_SCOPE_TOP_11_23:     return "top_11_23";
        case TRIPI_MKKV_SCOPE_GENERIC_GLOBAL: return "generic_global";
        case TRIPI_MKKV_SCOPE_GENERIC_MLA:    return "generic_mla";
        default:                             return "unknown";
    }
}

static inline const char *tripi_mkkv_quant_name(TriPiMkkvQuant q) {
    switch (q) {
        case TRIPI_MKKV_QUANT_BF16:                   return "bf16";
        case TRIPI_MKKV_QUANT_INT8_G32:               return "int8_g32";
        case TRIPI_MKKV_QUANT_INT4_G32:               return "int4_g32";
        case TRIPI_MKKV_QUANT_K_INT8_V_INT4_G32_FWHT: return "k_int8_v_int4_g32_fwht";
        case TRIPI_MKKV_QUANT_K_INT4_V_INT4_G32_FWHT: return "k_int4_v_int4_g32_fwht";
        case TRIPI_MKKV_QUANT_MLA_INT4_G32_FWHT:      return "mla_int4_g32_fwht";
        case TRIPI_MKKV_QUANT_MLA_INT4_G32_FWHT_B512: return "mla_int4_g32_fwht_b512";
        default:                                      return "unknown";
    }
}

static inline const char *tripi_mkkv_summary_quant_label(const TriPiMkkvPageSummary *s) {
    if (!s || s->quant_mask == 0u) return "unknown";
    if (!s->is_uniform_quant) return "mixed_v2";
    return tripi_mkkv_quant_name(s->uniform_quant);
}

/* Returns true if scope_id contains any local sliding-window layer. */
bool tripi_mkkv_scope_has_local(uint8_t scope_id);

/* Returns true if layer_id is a global full-attention layer on Bolt E4B (42L). */
bool tripi_mkkv_is_global_layer(uint16_t layer_id);

/* Strictly parse and validate an MKKV v1 or v2 blob without heap allocation.
 * Returns 0 on success, -1 on any format/bounds/reserved/length violation. */
int tripi_mkkv_parse(const uint8_t *buf, size_t len, TriPiMkkvParsed *out,
                     char *err, size_t err_cap);

/* Fail-closed completeness check against a model's KV-owning layer schedule:
 * verifies every layer in `p` is in `[0, own_lim)`, unique, matches `is_swa[lid] == 0`,
 * AND every KV-owning global layer (`is_swa[l] == 0` for `l in [0, own_lim)`) is covered.
 * Returns 0 on success, -1 on any missing global layer or schedule mismatch. */
int tripi_mkkv_validate_global_coverage(const TriPiMkkvParsed *p,
                                        const uint8_t *is_swa,
                                        int32_t own_lim,
                                        char *err,
                                        size_t err_cap);

/* Validate all BF16 values / F16 scales for non-finite values and FP16 narrowing overflow
 * before scheduling injection (enables HTTP 400 before streaming begins). */
int tripi_mkkv_validate_numeric(const TriPiMkkvParsed *p, char *err, size_t err_cap);

/* Same as tripi_mkkv_validate_numeric, plus checks global rotary K pairs after applying
 * proportional RoPE rotation at `pos_offset` (captured_token_origin == 0) so
 * position-dependent FP16 overflows fail closed during HTTP preflight. */
int tripi_mkkv_validate_numeric_at_offset(const TriPiMkkvParsed *p, int32_t pos_offset,
                                          int rope_dim, double rope_base,
                                          char *err, size_t err_cap);

/* Compute overflow-safe RoPE delta_pos = (int64_t)pos_offset - captured_token_origin,
 * failing closed on negative pos_offset, negative captured_token_origin, or |delta_pos| > 2^53-1. */
int tripi_mkkv_compute_rope_delta_pos(int32_t pos_offset,
                                      int64_t captured_token_origin,
                                      int64_t *out_delta_pos,
                                      char *err,
                                      size_t err_cap);

/* Offset + captured_token_origin aware numeric validator (uses delta_pos = pos_offset - origin). */
int tripi_mkkv_validate_numeric_at_delta(const TriPiMkkvParsed *p,
                                         int32_t pos_offset,
                                         int64_t captured_token_origin,
                                         int rope_dim,
                                         double rope_base,
                                         char *err,
                                         size_t err_cap);

/* Standard IEEE 802.3 CRC32 (polynomial 0xEDB88320, matches zlib.crc32 / MKKV-v2 spec). */
uint32_t tripi_mkkv_crc32(const uint8_t *data, size_t len);

/* Request-level integrity pins enforced fail-closed on every request (including cache hits). */
typedef struct TriPiMkkvDigestPins {
    bool     has_expected_crc32;
    uint32_t expected_crc32;
    bool     has_expected_sha256;
    char     expected_sha256[65]; /* canonical lowercase 64-hex */
} TriPiMkkvDigestPins;

/* Parse 8-hex (or 0x + 8-hex) IEEE CRC32 string. Returns 0 on success, -1 on invalid format. */
int tripi_mkkv_parse_crc32_hex(const char *s, uint32_t *out);

/* Parse 64-hex (or sha256: + 64-hex) SHA-256 string into lowercase hex[65]. Returns 0 or -1. */
int tripi_mkkv_parse_sha256_hex(const char *s, char out_lower[65]);

/* Constant-time verification of precomputed SHA-256 and IEEE CRC32 against request pins.
 * Returns 0 if all present pins match (or pins == NULL / empty), -1 on any mismatch. */
int tripi_mkkv_verify_pins(const char *got_sha256_hex,
                           uint32_t got_crc32,
                           const TriPiMkkvDigestPins *pins,
                           char *err,
                           size_t err_cap);

/* Per-layer DMA / FP16 target descriptor for atomic multi-layer hydration & F2 rollback scrub. */
typedef struct TriPiMkkvLayerDmaTarget {
    uint16_t *dst_k;
    uint16_t *dst_v;
    int32_t   ring_cap;
    size_t    ring_bytes; /* full K (and V) buffer byte capacity */
} TriPiMkkvLayerDmaTarget;

typedef void (*TriPiMkkvCacheCleanFn)(void *ptr, size_t len);

/* Fail-closed zero-scrub of ALL touched global AND local SWA DMA layer targets.
 * Local SWA layers are scrubbed across [0..ring_bytes); global layers across
 * [pos_offset..pos_offset+n_tokens) clamped to ring_bytes. Invokes fn_clean when non-NULL. */
void tripi_mkkv_scrub_layer_targets(const TriPiMkkvParsed *p,
                                    const TriPiMkkvLayerDmaTarget *targets,
                                    int32_t pos_offset,
                                    TriPiMkkvCacheCleanFn fn_clean);

/* Atomically hydrate all layers of a validated MKKV page into per-layer FP16 DMA targets
 * using delta_pos = pos_offset - captured_token_origin. On ANY layer error, zero-scrubs
 * and cache-cleans ALL touched global AND local SWA targets before returning -1. */
int tripi_mkkv_dequant_layers_to_f16_atomic(const TriPiMkkvParsed *p,
                                            const TriPiMkkvLayerDmaTarget *targets,
                                            int32_t pos_offset,
                                            int64_t captured_token_origin,
                                            int rope_dim,
                                            double rope_base,
                                            TriPiMkkvCacheCleanFn fn_clean,
                                            char *err,
                                            size_t err_cap);

/* In-place Gemma4 proportional split-half RoPE rebase on [n_vecs, head_dim] FP32 keys.
 * Pairs (j, j + head_dim/2) for j in 0..(rope_dim/2) with denominator head_dim.
 * Returns 0 on success, -1 on invalid arguments. */
int tripi_mkkv_rebase_proportional_rope_f32(float *keys, size_t n_vecs, int head_dim,
                                            int rope_dim, double rope_base, int64_t delta_pos);

/* In-place MLA k_pe-only RoPE rebase on [n_vecs, head_dim] FP32 latent rows [c_kv | k_pe].
 * Leaves the NoPE c_kv prefix [0 .. head_dim - rope_dim) bit-for-bit untouched and rotates
 * strictly the trailing k_pe slice [head_dim - rope_dim .. head_dim) with denominator rope_dim
 * (neox_style=false: DeepSeek NORM pairs (2j, 2j+1); neox_style=true: NeoX split-half pairs).
 * Atomic on error. Returns 0 on success, -1 on invalid/non-finite/overflow. */
int tripi_mkkv_rebase_mla_kpe_rope_f32(float *keys, size_t n_vecs, int head_dim,
                                       int rope_dim, double rope_base, int64_t delta_pos,
                                       bool neox_style);

/* Canonical orthonormal self-inverse FP64 Sylvester FWHT helpers (MKKV-v2.md §5.4).
 * Buffers must be identical (in_f32 == out_f32, atomic on error) or non-overlapping.
 * tripi_mkkv_fwht_f32_rows requires power-of-2 head_dim in [32, 32768].
 * tripi_mkkv_fwht_block512_f32_rows applies H_512 (+) I_64 across rows of width 576,
 * preserving [512..576) bit-for-bit. Returns 0 on success, -1 on invalid/non-finite. */
int tripi_mkkv_fwht_f32_rows(const float *in_f32, size_t n_rows, size_t head_dim, float *out_f32);
int tripi_mkkv_fwht_block512_f32_rows(const float *in_f32, size_t n_rows, float *out_f32);

/* Dequantize one validated layer directly to canonical IEEE-754 FP32 (matching
 * MongrelKV v1.2.0 mk_mkkv_dequantize_layer bit-for-bit, including inverse FWHT on
 * layer_quant_id 4..=7). For K-only generic_mla (scope_id=9), out_v_f32 MUST be NULL;
 * for scopes 0..=8, out_v_f32 MUST be non-NULL. Returns 0 on success, -1 on error. */
int tripi_mkkv_dequant_layer_to_f32(const TriPiMkkvParsed *p,
                                    size_t layer_idx,
                                    float *out_k_f32,
                                    float *out_v_f32,
                                    size_t out_elems,
                                    char *err,
                                    size_t err_cap);

/* Dequantize one validated layer's K and V tensors into caller-owned IEEE-754 FP16
 * ring buffers `[ring_cap, n_kv_heads, head_dim]` at slots `[pos_offset .. pos_offset + n_tokens)`.
 * For K-only MLA layers (v_len == 0), dst_v_f16 MUST be NULL; otherwise non-NULL.
 * Rejects non-finite BF16 values / F16 scales / outputs and nonzero delta_pos on local layers.
 * Returns 0 on success, -1 on error. */
int tripi_mkkv_dequant_layer_to_f16(const TriPiMkkvLayerView *layer,
                                    uint32_t n_tokens,
                                    uint16_t n_kv_heads,
                                    uint16_t *dst_k_f16,
                                    uint16_t *dst_v_f16,
                                    int32_t ring_cap,
                                    int32_t pos_offset,
                                    int64_t delta_pos,
                                    int rope_dim,
                                    double rope_base,
                                    char *err,
                                    size_t err_cap);

/* Portable IEEE-754 conversion helpers (exposed for unit tests). */
float    tripi_mkkv_bf16_to_f32(uint16_t bits);
float    tripi_mkkv_f16_to_f32(uint16_t bits);
uint16_t tripi_mkkv_f32_to_f16_bits(float val);

/* Return layer IDs for scope_id (0 on success, -1 on unknown scope_id). */
int tripi_mkkv_scope_layers(uint8_t scope_id, const uint16_t **out_ids, size_t *out_n);

/* Canonical MKKV v2 quantizers from IEEE-754 FP16 source elements (fail closed on non-finite). */
int tripi_mkkv_quantize_f16_to_bf16(const uint16_t *src_f16, size_t n_elems, uint8_t *dst_bf16);
int tripi_mkkv_quantize_f16_to_int8_g32(const uint16_t *src_f16, size_t n_elems,
                                        uint8_t *dst_i8, uint8_t *dst_scales_f16);
int tripi_mkkv_quantize_f16_to_int4_g32(const uint16_t *src_f16, size_t n_elems,
                                        uint8_t *dst_packed, uint8_t *dst_scales_f16);

/* Encode canonical MKKV v2 blob from per-layer IEEE-754 FP16 K/V ring pointers.
 * layer_quants_v2[i] uses MKKV v2 wire quant ids: 1=bf16, 2=int8_g32, 3=int4_g32.
 * Self-validates encoded blob with tripi_mkkv_parse before returning. Caller frees *out_blob. */
int tripi_mkkv_encode_v2_from_f16_layers(uint8_t scope_id,
                                         const uint8_t *layer_quants_v2,
                                         uint16_t n_kv_heads,
                                         uint32_t n_tokens,
                                         const uint16_t *const *src_k_f16,
                                         const uint16_t *const *src_v_f16,
                                         uint8_t **out_blob,
                                         size_t *out_len,
                                         char *err,
                                         size_t err_cap);

/* Encode canonical MKKV v2 `scope_id = 8` (`generic_global`) blob from explicit strictly
 * ascending global layer IDs and per-layer head_dims (v2 quant ids 1..=5). Self-validates. */
int tripi_mkkv_encode_v2_generic_global_from_f16_layers(const uint16_t *layer_ids,
                                                        const uint16_t *head_dims,
                                                        size_t n_layers,
                                                        const uint8_t *layer_quants_v2,
                                                        uint16_t n_kv_heads,
                                                        uint32_t n_tokens,
                                                        const uint16_t *const *src_k_f16,
                                                        const uint16_t *const *src_v_f16,
                                                        uint8_t **out_blob,
                                                        size_t *out_len,
                                                        char *err,
                                                        size_t err_cap);

/* Encode canonical MKKV v2 `scope_id = 9` (`generic_mla`, K-only 1-plane latent) blob from
 * explicit strictly ascending layer IDs and per-layer head_dims (v2 quant ids 1,2,3,6,7).
 * Self-validates with tripi_mkkv_parse before returning. Caller frees *out_blob. */
int tripi_mkkv_encode_v2_generic_mla_from_f16_layers(const uint16_t *layer_ids,
                                                     const uint16_t *head_dims,
                                                     size_t n_layers,
                                                     const uint8_t *layer_quants_v2,
                                                     uint16_t n_kv_heads,
                                                     uint32_t n_tokens,
                                                     const uint16_t *const *src_k_f16,
                                                     uint8_t **out_blob,
                                                     size_t *out_len,
                                                     char *err,
                                                     size_t err_cap);

/* ============================================================================
 * p10b MongrelKV Attention Sculpting & Live Post-Citation Cite-Lock
 *
 * Matches mindfall/train/approach2_p57_dual_channel.py and
 * approach2_p58_mongrel_kv.py bit-for-bit on Bolt E4B global attention layers
 * ([5, 11, 17, 23] owning + [29, 35, 41] shared upper consumers).
 * ============================================================================ */
#define TRIPI_MKKV_MAX_CHUNK_SPANS       64u
#define TRIPI_MKKV_CHUNK_ID_MAX_LEN      32u
#define TRIPI_MKKV_HEAD_RAMP_MAX_TOKENS  4096
#define TRIPI_MKKV_CITE_LOCK_MAX_TOK_CAP 512
#define TRIPI_MKKV_MAX_ABS_BIAS          64.0f

typedef struct {
    char    id[TRIPI_MKKV_CHUNK_ID_MAX_LEN + 1u];
    int32_t start; /* 0-based page-local start token index (inclusive) */
    int32_t end;   /* 0-based page-local end token index (exclusive) */
} TriPiMkkvChunkSpan;

typedef struct TriPiMkkvAttnSculpt {
    bool               enabled;
    bool               has_rank0_id;
    char               rank0_id[TRIPI_MKKV_CHUNK_ID_MAX_LEN + 1u];
    float              rank0_attn_bias;
    float              rank0_head_ramp;
    int32_t            head_ramp_tokens;       /* default 128, valid [1, 4096] */
    float              slot0_damp;
    float              other_damp;
    float              cite_lock_head_ramp;
    float              cite_lock_noncite_damp;
    int32_t            cite_lock_max_tokens;   /* default 48, valid [1, 512] */
    int32_t            decode_pos_shift;       /* default 0, valid >= 0 */
    uint32_t           n_chunks;
    TriPiMkkvChunkSpan chunks[TRIPI_MKKV_MAX_CHUNK_SPANS];
} TriPiMkkvAttnSculpt;

/* Allocation-free streaming 7-state DFA matching the FIRST [mem:(\d+)] occurrence
 * in decoded generated bytes (exact equivalence to Python re.search(r"\[mem:(\d+)\]")). */
typedef struct {
    int      dfa_state;
    char     cur_id[TRIPI_MKKV_CHUNK_ID_MAX_LEN + 1u];
    uint32_t cur_id_len;
    bool     cur_id_overflow;
    bool     done;
    bool     locked;
    char     locked_id[TRIPI_MKKV_CHUNK_ID_MAX_LEN + 1u];
} TriPiMkkvCiteLockState;

void tripi_mkkv_attn_sculpt_default(TriPiMkkvAttnSculpt *cfg);
bool tripi_mkkv_chunk_id_valid(const char *s, size_t len);
bool tripi_mkkv_attn_sculpt_has_static_bias(const TriPiMkkvAttnSculpt *cfg);
bool tripi_mkkv_attn_sculpt_has_cite_lock(const TriPiMkkvAttnSculpt *cfg);

/* Strictly validate a TriPiMkkvAttnSculpt config against page and runner bounds.
 * Computes *out_max_new_cap (safe max_new ceiling avoiding ring wrap, mid-request
 * rebase, and RoPE table OOB) when non-NULL. Returns 0 on success, -1 on error. */
int tripi_mkkv_attn_sculpt_validate(const TriPiMkkvAttnSculpt *cfg,
                                    uint32_t n_doc_tokens,
                                    int32_t pos_offset,
                                    int32_t n_prompt,
                                    int32_t global_kv_ring,
                                    int32_t global_kv_window,
                                    int32_t tmax,
                                    int32_t tmax_rope,
                                    int32_t *out_max_new_cap,
                                    char *err,
                                    size_t err_cap);

/* Build pre-citation doc logit bias vector [0 .. pos_offset + n_doc_tokens).
 * Sets *out_len = 0 if static bias is inactive (all zeros). Returns 0 on success. */
int tripi_mkkv_sculpt_build_precite_bias(const TriPiMkkvAttnSculpt *cfg,
                                         uint32_t n_doc_tokens,
                                         int32_t pos_offset,
                                         float *out_bias,
                                         size_t out_cap,
                                         int32_t *out_len);

/* Build post-citation cite-lock doc logit bias vector [0 .. pos_offset + n_doc_tokens),
 * replacing pre-citation bias from a fresh zeroed vector. Returns 0 on success. */
int tripi_mkkv_sculpt_build_postcite_bias(const TriPiMkkvAttnSculpt *cfg,
                                          const char *cited_id,
                                          uint32_t n_doc_tokens,
                                          int32_t pos_offset,
                                          float *out_bias,
                                          size_t out_cap,
                                          int32_t *out_len);

void tripi_mkkv_cite_lock_init(TriPiMkkvCiteLockState *st);

/* Feed decoded UTF-8 bytes from the token that brought generated count to total_gen_tokens.
 * Returns true ONLY on the exact call that locks onto a valid chunk_spans[*].id. */
bool tripi_mkkv_cite_lock_feed(TriPiMkkvCiteLockState *st,
                               const TriPiMkkvAttnSculpt *cfg,
                               int32_t total_gen_tokens,
                               const char *bytes,
                               size_t len);

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_MKKV_H */
