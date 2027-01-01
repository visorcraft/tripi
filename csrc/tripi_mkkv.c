/*
 * tripi_mkkv.c - Canonical MKKV v1/v2 Wire Codec, Strict Validator, Dequantizer,
 *                and Gemma4 Proportional RoPE Rebaser for MongrelKV Pages.
 */
#include "tripi_mkkv.h"

#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Exact IEEE-754 FP64 integer position delta bound (MKKV-v2.md §6: 2^53 - 1). */
#define TRIPI_MKKV_MAX_ROPE_DELTA_POS 9007199254740991LL

static inline int mkkv_round_ties_even_clamp(float x, int lo, int hi) {
    if (x <= (float)lo) return lo;
    if (x >= (float)hi) return hi;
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

#if defined(__LP64__)
_Static_assert(sizeof(TriPiMkkvParsed) == (24u + 64u * sizeof(TriPiMkkvLayerView)),
               "TriPiMkkvParsed LP64 size must match 24-byte header + 64 layer views");
_Static_assert(offsetof(TriPiMkkvParsed, layers) == 24u,
               "TriPiMkkvParsed LP64 layers offset must remain 24 bytes");
#endif

#if defined(__ARM_FEATURE_CRC32)
#include <arm_acle.h>
#endif

#if defined(__aarch64__) && defined(__ARM_NEON) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
#include <arm_neon.h>
#define TRIPI_MKKV_HAS_ARM64_FP16_NEON 1
#else
#define TRIPI_MKKV_HAS_ARM64_FP16_NEON 0
#endif

static void mkkv_set_err(char *err, size_t err_cap, const char *fmt, ...) {
    if (!err || err_cap == 0) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err, err_cap, fmt, ap);
    va_end(ap);
}

static inline uint16_t read_u16_le(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static inline uint32_t read_u32_le(const uint8_t *p) {
    return (uint32_t)p[0]
         | ((uint32_t)p[1] << 8)
         | ((uint32_t)p[2] << 16)
         | ((uint32_t)p[3] << 24);
}

static inline bool add_overflow_size(size_t a, size_t b, size_t *out) {
    if (b > SIZE_MAX - a) return true;
    *out = a + b;
    return false;
}

static inline bool mul_overflow_size(size_t a, size_t b, size_t *out) {
    if (a != 0 && b > SIZE_MAX / a) return true;
    *out = a * b;
    return false;
}

static const uint16_t k_scope_full_0_23[] = {
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23
};
static const uint16_t k_scope_top_17_23[]     = { 17, 18, 19, 20, 21, 22, 23 };
static const uint16_t k_scope_donor_22_23[]   = { 22, 23 };
static const uint16_t k_scope_donor_23_only[] = { 23 };
static const uint16_t k_scope_fa_5_11_17_23[] = { 5, 11, 17, 23 };
static const uint16_t k_scope_fa_plus_22[]    = { 5, 11, 17, 22, 23 };
static const uint16_t k_scope_fa_plus_top17[] = { 5, 11, 17, 18, 19, 20, 21, 22, 23 };
static const uint16_t k_scope_top_11_23[]     = { 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23 };

static int scope_layers(uint8_t scope_id, const uint16_t **out_ids, size_t *out_n) {
    switch (scope_id) {
        case TRIPI_MKKV_SCOPE_FULL_0_23:
            *out_ids = k_scope_full_0_23;
            *out_n = sizeof(k_scope_full_0_23) / sizeof(k_scope_full_0_23[0]);
            return 0;
        case TRIPI_MKKV_SCOPE_TOP_17_23:
            *out_ids = k_scope_top_17_23;
            *out_n = sizeof(k_scope_top_17_23) / sizeof(k_scope_top_17_23[0]);
            return 0;
        case TRIPI_MKKV_SCOPE_DONOR_22_23:
            *out_ids = k_scope_donor_22_23;
            *out_n = sizeof(k_scope_donor_22_23) / sizeof(k_scope_donor_22_23[0]);
            return 0;
        case TRIPI_MKKV_SCOPE_DONOR_23_ONLY:
            *out_ids = k_scope_donor_23_only;
            *out_n = sizeof(k_scope_donor_23_only) / sizeof(k_scope_donor_23_only[0]);
            return 0;
        case TRIPI_MKKV_SCOPE_FA_5_11_17_23:
            *out_ids = k_scope_fa_5_11_17_23;
            *out_n = sizeof(k_scope_fa_5_11_17_23) / sizeof(k_scope_fa_5_11_17_23[0]);
            return 0;
        case TRIPI_MKKV_SCOPE_FA_PLUS_22:
            *out_ids = k_scope_fa_plus_22;
            *out_n = sizeof(k_scope_fa_plus_22) / sizeof(k_scope_fa_plus_22[0]);
            return 0;
        case TRIPI_MKKV_SCOPE_FA_PLUS_TOP17:
            *out_ids = k_scope_fa_plus_top17;
            *out_n = sizeof(k_scope_fa_plus_top17) / sizeof(k_scope_fa_plus_top17[0]);
            return 0;
        case TRIPI_MKKV_SCOPE_TOP_11_23:
            *out_ids = k_scope_top_11_23;
            *out_n = sizeof(k_scope_top_11_23) / sizeof(k_scope_top_11_23[0]);
            return 0;
        default:
            return -1;
    }
}

bool tripi_mkkv_is_global_layer(uint16_t layer_id) {
    return layer_id == 5 || layer_id == 11 || layer_id == 17 ||
           layer_id == 23 || layer_id == 29 || layer_id == 35 || layer_id == 41;
}

bool tripi_mkkv_scope_has_local(uint8_t scope_id) {
    if (scope_id == TRIPI_MKKV_SCOPE_GENERIC_GLOBAL) return false;
    const uint16_t *ids = NULL;
    size_t n = 0;
    if (scope_layers(scope_id, &ids, &n) != 0) return true; /* fail closed */
    for (size_t i = 0; i < n; i++) {
        if (!tripi_mkkv_is_global_layer(ids[i])) return true;
    }
    return false;
}

static uint8_t quant_group_size(TriPiMkkvQuant q) {
    return (q == TRIPI_MKKV_QUANT_BF16) ? 0u : 32u;
}

static int quant_from_v1(uint8_t v, TriPiMkkvQuant *out) {
    switch (v) {
        case 0: *out = TRIPI_MKKV_QUANT_BF16; return 0;
        case 1: *out = TRIPI_MKKV_QUANT_INT8_G32; return 0;
        case 2: *out = TRIPI_MKKV_QUANT_INT4_G32; return 0;
        default: return -1;
    }
}

static int quant_from_v2(uint8_t v, TriPiMkkvQuant *out) {
    switch (v) {
        case 1: *out = TRIPI_MKKV_QUANT_BF16; return 0;
        case 2: *out = TRIPI_MKKV_QUANT_INT8_G32; return 0;
        case 3: *out = TRIPI_MKKV_QUANT_INT4_G32; return 0;
        default: return -1;
    }
}

static int expected_layer_lengths(TriPiMkkvQuant q, uint32_t n_tokens, uint16_t n_kv_heads,
                                  uint16_t head_dim, size_t *out_data_len, size_t *out_scales_len) {
    if (n_tokens == 0 || n_kv_heads == 0 || head_dim == 0) return -1;
    size_t t = 0, elems = 0;
    if (mul_overflow_size((size_t)n_tokens, (size_t)n_kv_heads, &t)) return -1;
    if (mul_overflow_size(t, (size_t)head_dim, &elems)) return -1;
    switch (q) {
        case TRIPI_MKKV_QUANT_BF16:
            if (mul_overflow_size(elems, 2u, out_data_len)) return -1;
            *out_scales_len = 0;
            return 0;
        case TRIPI_MKKV_QUANT_INT8_G32:
            if ((head_dim % 32u) != 0) return -1;
            *out_data_len = elems;
            if (mul_overflow_size(elems / 32u, 2u, out_scales_len)) return -1;
            return 0;
        case TRIPI_MKKV_QUANT_INT4_G32:
            if ((head_dim % 32u) != 0 || (elems % 2u) != 0) return -1;
            *out_data_len = elems / 2u;
            if (mul_overflow_size(elems / 32u, 2u, out_scales_len)) return -1;
            return 0;
        default:
            return -1;
    }
}

float tripi_mkkv_bf16_to_f32(uint16_t bits) {
    uint32_t u = ((uint32_t)bits) << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

float tripi_mkkv_f16_to_f32(uint16_t bits) {
    uint32_t sign = ((uint32_t)(bits & 0x8000u)) << 16;
    uint32_t exp  = (bits >> 10) & 0x1Fu;
    uint32_t mant = bits & 0x03FFu;
    uint32_t u;
    if (exp == 0) {
        if (mant == 0) {
            u = sign;
        } else {
            /* Subnormal FP16 -> normalized FP32 */
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03FFu;
            u = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
        }
    } else if (exp == 0x1Fu) {
        u = sign | 0x7F800000u | (mant << 13);
    } else {
        u = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

uint16_t tripi_mkkv_f32_to_f16_bits(float val) {
    uint32_t u;
    memcpy(&u, &val, sizeof(u));
    uint16_t sign = (uint16_t)((u >> 16) & 0x8000u);
    int32_t  exp  = (int32_t)((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = u & 0x007FFFFFu;

    if (((u >> 23) & 0xFFu) == 0xFFu) {
        /* NaN / Inf */
        if (mant != 0) return (uint16_t)(sign | 0x7E00u);
        return (uint16_t)(sign | 0x7C00u);
    }
    if (exp <= 0) {
        if (exp < -10) return sign; /* underflow to signed zero */
        mant |= 0x00800000u;
        uint32_t shift = (uint32_t)(14 - exp);
        uint32_t round_bit = 1u << (shift - 1u);
        uint32_t sticky = mant & (round_bit - 1u);
        uint32_t half_m = mant >> shift;
        if ((mant & round_bit) && (sticky || (half_m & 1u))) half_m++;
        return (uint16_t)(sign | (uint16_t)half_m);
    }
    if (exp >= 31) {
        /* Saturate finite overflow to +-65504.0 (max finite FP16) or Inf? Follow IEEE RNE -> Inf. */
        return (uint16_t)(sign | 0x7C00u);
    }
    uint32_t round_bit = 0x00001000u;
    uint32_t sticky = mant & 0x00000FFFu;
    uint32_t half_m = mant >> 13;
    if ((mant & round_bit) && (sticky || (half_m & 1u))) {
        half_m++;
        if (half_m == 0x0400u) {
            half_m = 0;
            exp++;
            if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
        }
    }
    return (uint16_t)(sign | ((uint16_t)exp << 10) | (uint16_t)half_m);
}

int tripi_mkkv_parse(const uint8_t *buf, size_t len, TriPiMkkvParsed *out,
                     char *err, size_t err_cap) {
    if (!buf || !out) {
        mkkv_set_err(err, err_cap, "MKKV null buffer or output");
        return -1;
    }
    memset(out, 0, sizeof(*out));
    size_t max_blob = 0u, max_decoded = 0u;
    if (tripi_mkkv_resolve_max_blob_bytes(&max_blob, err, err_cap) != 0 ||
        tripi_mkkv_resolve_max_decoded_bytes(&max_decoded, err, err_cap) != 0) {
        return -1;
    }
    if (len > max_blob) {
        if (len > TRIPI_MKKV_HARD_MAX_BLOB_BYTES) {
            mkkv_set_err(err, err_cap,
                         "MKKV blob length %zu exceeds limit %zu (exceeds hard maximum %zu bytes)",
                         len, max_blob, (size_t)TRIPI_MKKV_HARD_MAX_BLOB_BYTES);
        } else {
            mkkv_set_err(err, err_cap,
                         "MKKV blob length %zu exceeds limit %zu (set TRIPI_MKKV_MAX_BLOB_BYTES or MONGRELKV_MAX_BLOB_BYTES to at least %zu to override)",
                         len, max_blob, len);
        }
        return -1;
    }
    if (len < TRIPI_MKKV_HEADER_BYTES) {
        mkkv_set_err(err, err_cap, "MKKV blob truncated: %zu < %u", len, (unsigned)TRIPI_MKKV_HEADER_BYTES);
        return -1;
    }
    if (memcmp(buf, TRIPI_MKKV_MAGIC, 4) != 0) {
        mkkv_set_err(err, err_cap, "MKKV magic mismatch");
        return -1;
    }

    uint16_t version    = read_u16_le(buf + 4);
    uint8_t  scope_id   = buf[6];
    uint8_t  quant_byte = buf[7];
    uint16_t group_size = read_u16_le(buf + 8);
    uint16_t n_kv_heads = read_u16_le(buf + 10);
    uint32_t n_tokens   = read_u32_le(buf + 12);
    uint16_t n_layers   = read_u16_le(buf + 16);
    uint16_t flags      = read_u16_le(buf + 18);

    if (flags != 0) {
        mkkv_set_err(err, err_cap, "unsupported non-zero MKKV flags 0x%04x", (unsigned)flags);
        return -1;
    }
    if (n_tokens == 0) {
        mkkv_set_err(err, err_cap, "MKKV n_tokens must be >= 1");
        return -1;
    }

    const bool is_generic_global = (scope_id == TRIPI_MKKV_SCOPE_GENERIC_GLOBAL);
    const uint16_t *exp_ids = NULL;
    size_t exp_n_layers = 0;
    if (is_generic_global) {
        if (n_kv_heads == 0u) {
            mkkv_set_err(err, err_cap, "MKKV generic_global n_kv_heads must be >= 1");
            return -1;
        }
        if (n_layers == 0u || (size_t)n_layers > TRIPI_MKKV_MAX_LAYERS) {
            mkkv_set_err(err, err_cap, "MKKV generic_global n_layers (%u) must be in 1..=%u",
                         (unsigned)n_layers, (unsigned)TRIPI_MKKV_MAX_LAYERS);
            return -1;
        }
        exp_n_layers = (size_t)n_layers;
    } else {
        if (n_kv_heads != 2u) {
            mkkv_set_err(err, err_cap, "MKKV n_kv_heads (%u) != Bolt E4B (2)", (unsigned)n_kv_heads);
            return -1;
        }
        if (scope_layers(scope_id, &exp_ids, &exp_n_layers) != 0) {
            mkkv_set_err(err, err_cap, "unknown MKKV scope_id %u", (unsigned)scope_id);
            return -1;
        }
        if ((size_t)n_layers != exp_n_layers || exp_n_layers > TRIPI_MKKV_MAX_LAYERS) {
            mkkv_set_err(err, err_cap, "MKKV n_layers (%u) != expected %zu for scope %u",
                         (unsigned)n_layers, exp_n_layers, (unsigned)scope_id);
            return -1;
        }
    }

    bool is_v2 = false;
    TriPiMkkvQuant page_quant = TRIPI_MKKV_QUANT_BF16;
    if (version == TRIPI_MKKV_VERSION_V1) {
        if (quant_from_v1(quant_byte, &page_quant) != 0) {
            mkkv_set_err(err, err_cap, "unknown MKKV v1 quant_id %u", (unsigned)quant_byte);
            return -1;
        }
        if (group_size != (uint16_t)quant_group_size(page_quant)) {
            mkkv_set_err(err, err_cap, "MKKV v1 group_size (%u) != expected %u",
                         (unsigned)group_size, (unsigned)quant_group_size(page_quant));
            return -1;
        }
    } else if (version == TRIPI_MKKV_VERSION_V2) {
        is_v2 = true;
        if (quant_byte != TRIPI_MKKV_QUANT_MIXED_V2) {
            mkkv_set_err(err, err_cap, "MKKV v2 header quant_id (0x%02x) must be 0xFF", (unsigned)quant_byte);
            return -1;
        }
        if (group_size != 0u) {
            mkkv_set_err(err, err_cap, "MKKV v2 header group_size (%u) must be 0", (unsigned)group_size);
            return -1;
        }
    } else {
        mkkv_set_err(err, err_cap, "unsupported MKKV version %u", (unsigned)version);
        return -1;
    }

    size_t pos = TRIPI_MKKV_HEADER_BYTES;
    size_t expanded_fp32 = 0;
    const size_t desc_sz = is_v2 ? TRIPI_MKKV_V2_DESC_BYTES : TRIPI_MKKV_V1_DESC_BYTES;
    uint16_t prev_layer_id = 0u;
    for (size_t i = 0; i < exp_n_layers; i++) {
        size_t desc_end = 0;
        if (add_overflow_size(pos, desc_sz, &desc_end) || desc_end > len) {
            mkkv_set_err(err, err_cap, "MKKV truncated layer[%zu] descriptor", i);
            return -1;
        }
        const uint8_t *d = buf + pos;
        uint16_t layer_id = read_u16_le(d);
        uint16_t head_dim = read_u16_le(d + 2);
        bool exp_global = true;
        if (is_generic_global) {
            if (i > 0u && layer_id <= prev_layer_id) {
                mkkv_set_err(err, err_cap, "MKKV generic_global layer[%zu] id %u not strictly ascending after %u",
                             i, (unsigned)layer_id, (unsigned)prev_layer_id);
                return -1;
            }
            prev_layer_id = layer_id;
            if (head_dim == 0u || head_dim > TRIPI_MKKV_MAX_HEAD_DIM) {
                mkkv_set_err(err, err_cap, "MKKV generic_global layer %u head_dim %u out of range 1..=%u",
                             (unsigned)layer_id, (unsigned)head_dim, (unsigned)TRIPI_MKKV_MAX_HEAD_DIM);
                return -1;
            }
            exp_global = true;
        } else {
            if (layer_id != exp_ids[i]) {
                mkkv_set_err(err, err_cap, "MKKV layer[%zu] id %u != expected %u",
                             i, (unsigned)layer_id, (unsigned)exp_ids[i]);
                return -1;
            }
            exp_global = tripi_mkkv_is_global_layer(layer_id);
            uint16_t exp_hd = exp_global ? 512u : 256u;
            if (head_dim != exp_hd) {
                mkkv_set_err(err, err_cap, "MKKV layer %u head_dim %u != expected %u",
                             (unsigned)layer_id, (unsigned)head_dim, (unsigned)exp_hd);
                return -1;
            }
        }

        TriPiMkkvQuant lq = page_quant;
        uint8_t lgs = 0;
        size_t k_len = 0, v_len = 0, ks_len = 0, vs_len = 0;
        if (!is_v2) {
            if (d[4] > 1u || (d[4] == 1u) != exp_global) {
                mkkv_set_err(err, err_cap, "MKKV v1 layer %u invalid is_global %u",
                             (unsigned)layer_id, (unsigned)d[4]);
                return -1;
            }
            if (d[5] != 0u) {
                mkkv_set_err(err, err_cap, "MKKV v1 layer %u non-zero reserved byte 0x%02x",
                             (unsigned)layer_id, (unsigned)d[5]);
                return -1;
            }
            lgs    = quant_group_size(lq);
            k_len  = read_u32_le(d + 6);
            v_len  = read_u32_le(d + 10);
            ks_len = read_u32_le(d + 14);
            vs_len = read_u32_le(d + 18);
        } else {
            if (quant_from_v2(d[4], &lq) != 0) {
                mkkv_set_err(err, err_cap, "MKKV v2 layer %u invalid layer_quant_id %u",
                             (unsigned)layer_id, (unsigned)d[4]);
                return -1;
            }
            lgs = d[5];
            if (lgs != quant_group_size(lq)) {
                mkkv_set_err(err, err_cap, "MKKV v2 layer %u group_size %u != expected %u",
                             (unsigned)layer_id, (unsigned)lgs, (unsigned)quant_group_size(lq));
                return -1;
            }
            if (d[6] != 0u || d[7] != 0u) {
                mkkv_set_err(err, err_cap, "MKKV v2 layer %u non-zero reserved bytes", (unsigned)layer_id);
                return -1;
            }
            k_len  = read_u32_le(d + 8);
            v_len  = read_u32_le(d + 12);
            ks_len = read_u32_le(d + 16);
            vs_len = read_u32_le(d + 20);
        }

        size_t exp_data_len = 0, exp_scales_len = 0;
        if (expected_layer_lengths(lq, n_tokens, n_kv_heads, head_dim, &exp_data_len, &exp_scales_len) != 0) {
            mkkv_set_err(err, err_cap, "MKKV layer %u dimension overflow", (unsigned)layer_id);
            return -1;
        }
        size_t layer_elems = 0, layer_fp32_kv = 0;
        if (mul_overflow_size((size_t)n_tokens, (size_t)n_kv_heads, &layer_elems) ||
            mul_overflow_size(layer_elems, (size_t)head_dim, &layer_elems) ||
            mul_overflow_size(layer_elems, 8u, &layer_fp32_kv) ||
            add_overflow_size(expanded_fp32, layer_fp32_kv, &expanded_fp32)) {
            mkkv_set_err(err, err_cap,
                         "MKKV expanded FP32 K+V byte size overflow (exceeds hard maximum %zu bytes)",
                         (size_t)TRIPI_MKKV_HARD_MAX_DECODED_BYTES);
            return -1;
        }
        if (k_len != exp_data_len || v_len != exp_data_len) {
            mkkv_set_err(err, err_cap, "MKKV layer %u k/v len (%zu/%zu) != expected %zu",
                         (unsigned)layer_id, k_len, v_len, exp_data_len);
            return -1;
        }
        if (ks_len != exp_scales_len || vs_len != exp_scales_len) {
            mkkv_set_err(err, err_cap, "MKKV layer %u scale len (%zu/%zu) != expected %zu",
                         (unsigned)layer_id, ks_len, vs_len, exp_scales_len);
            return -1;
        }

        pos = desc_end;
        size_t p_end = 0;
        if (add_overflow_size(pos, k_len, &p_end) || p_end > len) {
            mkkv_set_err(err, err_cap, "MKKV layer %u truncated k_data", (unsigned)layer_id);
            return -1;
        }
        const uint8_t *k_ptr = buf + pos;
        pos = p_end;

        if (add_overflow_size(pos, v_len, &p_end) || p_end > len) {
            mkkv_set_err(err, err_cap, "MKKV layer %u truncated v_data", (unsigned)layer_id);
            return -1;
        }
        const uint8_t *v_ptr = buf + pos;
        pos = p_end;

        if (add_overflow_size(pos, ks_len, &p_end) || p_end > len) {
            mkkv_set_err(err, err_cap, "MKKV layer %u truncated k_scales", (unsigned)layer_id);
            return -1;
        }
        const uint8_t *ks_ptr = buf + pos;
        pos = p_end;

        if (add_overflow_size(pos, vs_len, &p_end) || p_end > len) {
            mkkv_set_err(err, err_cap, "MKKV layer %u truncated v_scales", (unsigned)layer_id);
            return -1;
        }
        const uint8_t *vs_ptr = buf + pos;
        pos = p_end;

        TriPiMkkvLayerView *lv = &out->layers[i];
        lv->layer_id     = layer_id;
        lv->head_dim     = head_dim;
        lv->is_global    = exp_global;
        lv->quant        = lq;
        lv->group_size   = lgs;
        lv->k_data       = k_ptr;
        lv->k_len        = k_len;
        lv->v_data       = v_ptr;
        lv->v_len        = v_len;
        lv->k_scales_f16 = ks_ptr;
        lv->k_scales_len = ks_len;
        lv->v_scales_f16 = vs_ptr;
        lv->v_scales_len = vs_len;
    }

    if (pos != len) {
        mkkv_set_err(err, err_cap, "MKKV trailing bytes: %zu unexpected byte(s)", len - pos);
        return -1;
    }
    if (expanded_fp32 > max_decoded) {
        if (expanded_fp32 > TRIPI_MKKV_HARD_MAX_DECODED_BYTES) {
            mkkv_set_err(err, err_cap,
                         "MKKV expanded FP32 K+V (%zu bytes) exceeds %zu-byte ceiling (exceeds hard maximum %zu bytes)",
                         expanded_fp32, max_decoded, (size_t)TRIPI_MKKV_HARD_MAX_DECODED_BYTES);
        } else {
            mkkv_set_err(err, err_cap,
                         "MKKV expanded FP32 K+V (%zu bytes) exceeds %zu-byte ceiling (set TRIPI_MKKV_MAX_DECODED_BYTES or MONGRELKV_MAX_DECODED_BYTES to at least %zu to override)",
                         expanded_fp32, max_decoded, expanded_fp32);
        }
        return -1;
    }

    out->version     = version;
    out->is_mixed_v2 = is_v2;
    out->scope_id    = scope_id;
    out->page_quant  = page_quant;
    out->group_size  = group_size;
    out->n_kv_heads  = n_kv_heads;
    out->n_tokens    = n_tokens;
    out->n_layers    = n_layers;
    return 0;
}

int tripi_mkkv_validate_global_coverage(const TriPiMkkvParsed *p,
                                        const uint8_t *is_swa,
                                        int32_t own_lim,
                                        char *err,
                                        size_t err_cap) {
    if (!p || !is_swa || own_lim <= 0 || own_lim > (int32_t)TRIPI_MKKV_GENERIC_MAX_LAYERS) {
        mkkv_set_err(err, err_cap, "invalid arguments to tripi_mkkv_validate_global_coverage");
        return -1;
    }
    if (p->n_layers == 0u || p->n_layers > TRIPI_MKKV_MAX_LAYERS) {
        mkkv_set_err(err, err_cap, "MKKV page has invalid n_layers=%u", (unsigned)p->n_layers);
        return -1;
    }
    bool covered[TRIPI_MKKV_GENERIC_MAX_LAYERS];
    memset(covered, 0, sizeof(covered));
    for (uint16_t i = 0; i < p->n_layers; i++) {
        const TriPiMkkvLayerView *lv = &p->layers[i];
        int32_t lid = (int32_t)lv->layer_id;
        if (lid < 0 || lid >= own_lim) {
            mkkv_set_err(err, err_cap, "MKKV layer %d out of range for own_lim=%d", lid, own_lim);
            return -1;
        }
        if (covered[lid]) {
            mkkv_set_err(err, err_cap, "MKKV duplicate layer %d", lid);
            return -1;
        }
        bool model_is_glob = (is_swa[lid] == 0u);
        if (lv->is_global != model_is_glob) {
            mkkv_set_err(err, err_cap, "MKKV layer %d is_global=%d mismatches model is_global=%d",
                         lid, lv->is_global ? 1 : 0, model_is_glob ? 1 : 0);
            return -1;
        }
        covered[lid] = true;
    }
    for (int32_t l = 0; l < own_lim; l++) {
        if (is_swa[l] == 0u && !covered[l]) {
            mkkv_set_err(err, err_cap,
                         "MKKV page omits required global attention layer %d (fail-closed: all owning global layers must be covered)",
                         l);
            return -1;
        }
    }
    return 0;
}

int tripi_mkkv_rebase_proportional_rope_f32(float *keys, size_t n_vecs, int head_dim,
                                            int rope_dim, double rope_base, int64_t delta_pos) {
    if (!keys || head_dim <= 0 || (head_dim % 2) != 0 || head_dim > (int)TRIPI_MKKV_MAX_HEAD_DIM) {
        return -1;
    }
    if (rope_dim < 0 || (rope_dim % 2) != 0 || rope_dim > head_dim) return -1;
    if (!isfinite(rope_base) || rope_base <= 1.0) return -1;
    if (delta_pos > TRIPI_MKKV_MAX_ROPE_DELTA_POS || delta_pos < -TRIPI_MKKV_MAX_ROPE_DELTA_POS) {
        return -1;
    }
    if (n_vecs == 0) return 0;

    /* Validate all input values are finite atomically before mutating any element. */
    for (size_t v = 0; v < n_vecs; v++) {
        const float *k = keys + v * (size_t)head_dim;
        for (int i = 0; i < head_dim; i++) {
            if (!isfinite(k[i])) return -1;
        }
    }
    if (delta_pos == 0 || rope_dim == 0) return 0;

    int half  = head_dim / 2;
    int pairs = rope_dim / 2;
    double cos_t[TRIPI_MKKV_MAX_HEAD_DIM / 2];
    double sin_t[TRIPI_MKKV_MAX_HEAD_DIM / 2];
    double dp = (double)delta_pos;
    for (int j = 0; j < pairs; j++) {
        double exponent = -(2.0 * (double)j) / (double)head_dim;
        double theta = dp * pow(rope_base, exponent);
        if (!isfinite(theta)) return -1;
        cos_t[j] = cos(theta);
        sin_t[j] = sin(theta);
        if (!isfinite(cos_t[j]) || !isfinite(sin_t[j])) return -1;
    }

    /* Pre-check all rotated outputs before narrowing to FP32 so failure is atomic. */
    const double f32_max = (double)FLT_MAX;
    for (size_t v = 0; v < n_vecs; v++) {
        const float *k = keys + v * (size_t)head_dim;
        for (int j = 0; j < pairs; j++) {
            double x0 = (double)k[j];
            double x1 = (double)k[j + half];
            double r0 = x0 * cos_t[j] - x1 * sin_t[j];
            double r1 = x0 * sin_t[j] + x1 * cos_t[j];
            if (!isfinite(r0) || fabs(r0) > f32_max || !isfinite(r1) || fabs(r1) > f32_max) {
                return -1;
            }
        }
    }

    for (size_t v = 0; v < n_vecs; v++) {
        float *k = keys + v * (size_t)head_dim;
        for (int j = 0; j < pairs; j++) {
            double x0 = (double)k[j];
            double x1 = (double)k[j + half];
            double c  = cos_t[j];
            double s  = sin_t[j];
            k[j]        = (float)(x0 * c - x1 * s);
            k[j + half] = (float)(x0 * s + x1 * c);
        }
    }
    return 0;
}

static int dequant_vec_to_f32(const uint8_t *data, const uint8_t *scales_f16,
                              TriPiMkkvQuant q, size_t elem_off, int head_dim,
                              float *out_vec, char *err, size_t err_cap, uint16_t layer_id) {
    if (q == TRIPI_MKKV_QUANT_BF16) {
        const uint8_t *p = data + elem_off * 2u;
        for (int i = 0; i < head_dim; i++) {
            uint16_t bits = read_u16_le(p + (size_t)i * 2u);
            if ((bits & 0x7F80u) == 0x7F80u) {
                mkkv_set_err(err, err_cap, "MKKV layer %u contains non-finite BF16 value", (unsigned)layer_id);
                return -1;
            }
            out_vec[i] = tripi_mkkv_bf16_to_f32(bits);
        }
        return 0;
    }
    if (q == TRIPI_MKKV_QUANT_INT8_G32) {
        int n_groups = head_dim / 32;
        size_t g_off = elem_off / 32u;
        for (int g = 0; g < n_groups; g++) {
            uint16_t sb = read_u16_le(scales_f16 + (g_off + (size_t)g) * 2u);
            if ((sb & 0x8000u) != 0u) {
                mkkv_set_err(err, err_cap, "MKKV layer %u contains negative F16 scale in int8_g32", (unsigned)layer_id);
                return -1;
            }
            if ((sb & 0x7C00u) == 0x7C00u) {
                mkkv_set_err(err, err_cap, "MKKV layer %u contains non-finite F16 scale", (unsigned)layer_id);
                return -1;
            }
            float sc = tripi_mkkv_f16_to_f32(sb);
            const int8_t *src = (const int8_t *)(data + elem_off + (size_t)g * 32u);
            for (int j = 0; j < 32; j++) {
                int8_t qi = src[j];
                if (qi == INT8_MIN) {
                    mkkv_set_err(err, err_cap, "MKKV layer %u contains non-canonical q=-128 in int8_g32", (unsigned)layer_id);
                    return -1;
                }
                if (sb == 0u && qi != 0) {
                    mkkv_set_err(err, err_cap, "MKKV layer %u contains zero scale with non-zero q in int8_g32", (unsigned)layer_id);
                    return -1;
                }
                float v = (float)qi * sc;
                if (!isfinite(v)) {
                    mkkv_set_err(err, err_cap, "MKKV layer %u non-finite int8_g32 output", (unsigned)layer_id);
                    return -1;
                }
                out_vec[g * 32 + j] = v;
            }
        }
        return 0;
    }
    if (q == TRIPI_MKKV_QUANT_INT4_G32) {
        int n_groups = head_dim / 32;
        size_t g_off = elem_off / 32u;
        for (int g = 0; g < n_groups; g++) {
            uint16_t sb = read_u16_le(scales_f16 + (g_off + (size_t)g) * 2u);
            if ((sb & 0x7C00u) == 0x7C00u) {
                mkkv_set_err(err, err_cap, "MKKV layer %u contains non-finite F16 scale", (unsigned)layer_id);
                return -1;
            }
            float sc = tripi_mkkv_f16_to_f32(sb);
            const uint8_t *src = data + (elem_off / 2u) + (size_t)g * 16u;
            for (int j = 0; j < 16; j++) {
                uint8_t packed = src[j];
                int8_t lo = (int8_t)((int8_t)(packed << 4) >> 4);
                int8_t hi = (int8_t)((int8_t)packed >> 4);
                float v0 = (float)lo * sc;
                float v1 = (float)hi * sc;
                if (!isfinite(v0) || !isfinite(v1)) {
                    mkkv_set_err(err, err_cap, "MKKV layer %u non-finite int4_g32 output", (unsigned)layer_id);
                    return -1;
                }
                out_vec[g * 32 + j * 2]     = v0;
                out_vec[g * 32 + j * 2 + 1] = v1;
            }
        }
        return 0;
    }
    mkkv_set_err(err, err_cap, "MKKV unknown quant %d", (int)q);
    return -1;
}

#if TRIPI_MKKV_HAS_ARM64_FP16_NEON
static int dequant_contiguous_to_f16_neon(const uint8_t *data, const uint8_t *scales_f16,
                                          TriPiMkkvQuant q, size_t total_elems,
                                          uint16_t *dst_f16, char *err, size_t err_cap,
                                          uint16_t layer_id) {
    if (q == TRIPI_MKKV_QUANT_BF16) {
        const uint16_t *src = (const uint16_t *)data;
        const uint16x8_t bf_exp_mask = vdupq_n_u16(0x7F80u);
        const uint16x8_t h_exp_mask  = vdupq_n_u16(0x7C00u);
        size_t i = 0;
        for (; i + 8u <= total_elems; i += 8u) {
            uint16x8_t b = vld1q_u16(src + i);
            uint16x8_t is_nf = vceqq_u16(vandq_u16(b, bf_exp_mask), bf_exp_mask);
            if (vmaxvq_u16(is_nf) != 0u) {
                mkkv_set_err(err, err_cap, "MKKV layer %u contains non-finite BF16 value", (unsigned)layer_id);
                return -1;
            }
            uint32x4_t lo_u = vshll_n_u16(vget_low_u16(b), 16);
            uint32x4_t hi_u = vshll_n_u16(vget_high_u16(b), 16);
            float16x4_t lo_h = vcvt_f16_f32(vreinterpretq_f32_u32(lo_u));
            float16x4_t hi_h = vcvt_f16_f32(vreinterpretq_f32_u32(hi_u));
            uint16x8_t out_h = vreinterpretq_u16_f16(vcombine_f16(lo_h, hi_h));
            if (vmaxvq_u16(vceqq_u16(vandq_u16(out_h, h_exp_mask), h_exp_mask)) != 0u) {
                mkkv_set_err(err, err_cap, "MKKV layer %u BF16 value overflows FP16", (unsigned)layer_id);
                return -1;
            }
            vst1q_u16(dst_f16 + i, out_h);
        }
        for (; i < total_elems; i++) {
            uint16_t bits = read_u16_le(data + i * 2u);
            if ((bits & 0x7F80u) == 0x7F80u) {
                mkkv_set_err(err, err_cap, "MKKV layer %u contains non-finite BF16 value", (unsigned)layer_id);
                return -1;
            }
            uint16_t hb = tripi_mkkv_f32_to_f16_bits(tripi_mkkv_bf16_to_f32(bits));
            if ((hb & 0x7C00u) == 0x7C00u) {
                mkkv_set_err(err, err_cap, "MKKV layer %u BF16 value overflows FP16", (unsigned)layer_id);
                return -1;
            }
            dst_f16[i] = hb;
        }
        return 0;
    }

    const size_t n_groups = total_elems / 32u;
    const uint16x8_t h_exp_mask = vdupq_n_u16(0x7C00u);
    if (q == TRIPI_MKKV_QUANT_INT8_G32) {
        const int8_t *src = (const int8_t *)data;
        const int8x16_t v_min_i8 = vdupq_n_s8(INT8_MIN);
        const int8x16_t v_zero_i8 = vdupq_n_s8(0);
        for (size_t g = 0; g < n_groups; g++) {
            uint16_t sb = read_u16_le(scales_f16 + g * 2u);
            if ((sb & 0x8000u) != 0u) {
                mkkv_set_err(err, err_cap, "MKKV layer %u contains negative F16 scale in int8_g32", (unsigned)layer_id);
                return -1;
            }
            if ((sb & 0x7C00u) == 0x7C00u) {
                mkkv_set_err(err, err_cap, "MKKV layer %u contains non-finite F16 scale", (unsigned)layer_id);
                return -1;
            }
            float sc = tripi_mkkv_f16_to_f32(sb);
            if (!isfinite(sc * 128.0f)) {
                mkkv_set_err(err, err_cap, "MKKV layer %u non-finite int8_g32 scale range", (unsigned)layer_id);
                return -1;
            }
            float32x4_t vs = vdupq_n_f32(sc);
            size_t base = g * 32u;
            for (int k = 0; k < 2; k++) {
                int8x16_t q8 = vld1q_s8(src + base + (size_t)k * 16u);
                if (vmaxvq_u8(vceqq_s8(q8, v_min_i8)) != 0u) {
                    mkkv_set_err(err, err_cap, "MKKV layer %u contains non-canonical q=-128 in int8_g32", (unsigned)layer_id);
                    return -1;
                }
                if (sb == 0u && vmaxvq_u8(vmvnq_u8(vceqq_s8(q8, v_zero_i8))) != 0u) {
                    mkkv_set_err(err, err_cap, "MKKV layer %u contains zero scale with non-zero q in int8_g32", (unsigned)layer_id);
                    return -1;
                }
                int16x8_t q16_lo = vmovl_s8(vget_low_s8(q8));
                int16x8_t q16_hi = vmovl_s8(vget_high_s8(q8));
                float32x4_t f0 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(q16_lo))), vs);
                float32x4_t f1 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(q16_lo))), vs);
                float32x4_t f2 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(q16_hi))), vs);
                float32x4_t f3 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(q16_hi))), vs);
                uint16x8_t h0 = vreinterpretq_u16_f16(vcombine_f16(vcvt_f16_f32(f0), vcvt_f16_f32(f1)));
                uint16x8_t h1 = vreinterpretq_u16_f16(vcombine_f16(vcvt_f16_f32(f2), vcvt_f16_f32(f3)));
                uint16x8_t nf = vorrq_u16(vceqq_u16(vandq_u16(h0, h_exp_mask), h_exp_mask),
                                          vceqq_u16(vandq_u16(h1, h_exp_mask), h_exp_mask));
                if (vmaxvq_u16(nf) != 0u) {
                    mkkv_set_err(err, err_cap, "MKKV layer %u int8_g32 value overflows FP16", (unsigned)layer_id);
                    return -1;
                }
                vst1q_u16(dst_f16 + base + (size_t)k * 16u, h0);
                vst1q_u16(dst_f16 + base + (size_t)k * 16u + 8u, h1);
            }
        }
        return 0;
    }

    if (q == TRIPI_MKKV_QUANT_INT4_G32) {
        for (size_t g = 0; g < n_groups; g++) {
            uint16_t sb = read_u16_le(scales_f16 + g * 2u);
            if ((sb & 0x7C00u) == 0x7C00u) {
                mkkv_set_err(err, err_cap, "MKKV layer %u contains non-finite F16 scale", (unsigned)layer_id);
                return -1;
            }
            float sc = tripi_mkkv_f16_to_f32(sb);
            if (!isfinite(sc * 8.0f)) {
                mkkv_set_err(err, err_cap, "MKKV layer %u non-finite int4_g32 scale range", (unsigned)layer_id);
                return -1;
            }
            float32x4_t vs = vdupq_n_f32(sc);
            int8x16_t pk = vreinterpretq_s8_u8(vld1q_u8(data + g * 16u));
            int8x16_t lo = vshrq_n_s8(vshlq_n_s8(pk, 4), 4);
            int8x16_t hi = vshrq_n_s8(pk, 4);
            int8x16_t ev = vzip1q_s8(lo, hi); /* elems 0..15 */
            int8x16_t od = vzip2q_s8(lo, hi); /* elems 16..31 */
            int8x16_t parts[2] = { ev, od };
            size_t base = g * 32u;
            for (int k = 0; k < 2; k++) {
                int16x8_t q16_lo = vmovl_s8(vget_low_s8(parts[k]));
                int16x8_t q16_hi = vmovl_s8(vget_high_s8(parts[k]));
                float32x4_t f0 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(q16_lo))), vs);
                float32x4_t f1 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(q16_lo))), vs);
                float32x4_t f2 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(q16_hi))), vs);
                float32x4_t f3 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(q16_hi))), vs);
                uint16x8_t h0 = vreinterpretq_u16_f16(vcombine_f16(vcvt_f16_f32(f0), vcvt_f16_f32(f1)));
                uint16x8_t h1 = vreinterpretq_u16_f16(vcombine_f16(vcvt_f16_f32(f2), vcvt_f16_f32(f3)));
                uint16x8_t nf = vorrq_u16(vceqq_u16(vandq_u16(h0, h_exp_mask), h_exp_mask),
                                          vceqq_u16(vandq_u16(h1, h_exp_mask), h_exp_mask));
                if (vmaxvq_u16(nf) != 0u) {
                    mkkv_set_err(err, err_cap, "MKKV layer %u int4_g32 value overflows FP16", (unsigned)layer_id);
                    return -1;
                }
                vst1q_u16(dst_f16 + base + (size_t)k * 16u, h0);
                vst1q_u16(dst_f16 + base + (size_t)k * 16u + 8u, h1);
            }
        }
        return 0;
    }

    mkkv_set_err(err, err_cap, "MKKV unknown quant %d", (int)q);
    return -1;
}
#endif

static inline uint64_t mkkv_swar_has_neg128_u64(uint64_t w) {
    uint64_t x = w ^ 0x8080808080808080ULL;
    return (x - 0x0101010101010101ULL) & (~x) & 0x8080808080808080ULL;
}

static int validate_tensor_numeric(const uint8_t *data, const uint8_t *scales_f16,
                                   TriPiMkkvQuant q, size_t n_elems, uint16_t layer_id,
                                   char *err, size_t err_cap) {
    if (q == TRIPI_MKKV_QUANT_BF16) {
        size_t i = 0;
#if defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__) && (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
        /* Vectorizable 64-element block max(|bf16_bits|) check; slow scan only on failure. */
        while (i + 64u <= n_elems) {
            uint16_t blk[64];
            memcpy(blk, data + i * 2u, sizeof(blk));
            uint16_t max_abs = 0u;
            for (int k = 0; k < 64; k++) {
                uint16_t a = blk[k] & 0x7FFFu;
                if (a > max_abs) max_abs = a;
            }
            if (max_abs > 0x477Fu) {
                for (int k = 0; k < 64; k++) {
                    uint16_t bits = blk[k];
                    if ((bits & 0x7FFFu) > 0x477Fu) {
                        if ((bits & 0x7F80u) == 0x7F80u) {
                            mkkv_set_err(err, err_cap, "MKKV layer %u contains non-finite BF16 value", (unsigned)layer_id);
                            return -1;
                        }
                        mkkv_set_err(err, err_cap, "MKKV layer %u BF16 value overflows FP16", (unsigned)layer_id);
                        return -1;
                    }
                }
            }
            i += 64u;
        }
#endif
        for (; i < n_elems; i++) {
            uint16_t bits = read_u16_le(data + i * 2u);
            uint16_t abs_bits = bits & 0x7FFFu;
            if (abs_bits > 0x477Fu) {
                if ((bits & 0x7F80u) == 0x7F80u) {
                    mkkv_set_err(err, err_cap, "MKKV layer %u contains non-finite BF16 value", (unsigned)layer_id);
                    return -1;
                }
                mkkv_set_err(err, err_cap, "MKKV layer %u BF16 value overflows FP16", (unsigned)layer_id);
                return -1;
            }
        }
        return 0;
    }
    const size_t n_groups = n_elems / 32u;
    if (q == TRIPI_MKKV_QUANT_INT8_G32) {
        const int8_t *src = (const int8_t *)data;
        for (size_t g = 0; g < n_groups; g++) {
            uint16_t sb = read_u16_le(scales_f16 + g * 2u);
            if ((sb & 0x8000u) != 0u) {
                mkkv_set_err(err, err_cap, "MKKV layer %u contains negative F16 scale in int8_g32", (unsigned)layer_id);
                return -1;
            }
            uint16_t abs_sb = sb & 0x7FFFu;
            if (abs_sb >= 0x7C00u) {
                mkkv_set_err(err, err_cap, "MKKV layer %u contains non-finite F16 scale", (unsigned)layer_id);
                return -1;
            }
            size_t base = g * 32u;
            uint64_t w[4];
            memcpy(w, src + base, sizeof(w));
            uint64_t neg128 = mkkv_swar_has_neg128_u64(w[0]) | mkkv_swar_has_neg128_u64(w[1]) |
                              mkkv_swar_has_neg128_u64(w[2]) | mkkv_swar_has_neg128_u64(w[3]);
            if (neg128 != 0ULL) {
                mkkv_set_err(err, err_cap, "MKKV layer %u contains non-canonical q=-128 in int8_g32", (unsigned)layer_id);
                return -1;
            }
            if (sb == 0u && ((w[0] | w[1] | w[2] | w[3]) != 0ULL)) {
                mkkv_set_err(err, err_cap, "MKKV layer %u contains zero scale with non-zero q in int8_g32", (unsigned)layer_id);
                return -1;
            }
            if (abs_sb <= 0x5FFFu) {
                continue;
            }
            float sc = tripi_mkkv_f16_to_f32(sb);
            for (int j = 0; j < 32; j++) {
                float v = (float)src[base + (size_t)j] * sc;
                uint16_t hb = tripi_mkkv_f32_to_f16_bits(v);
                if (!isfinite(v) || (hb & 0x7C00u) == 0x7C00u) {
                    mkkv_set_err(err, err_cap, "MKKV layer %u int8_g32 value overflows FP16", (unsigned)layer_id);
                    return -1;
                }
            }
        }
        return 0;
    }
    if (q == TRIPI_MKKV_QUANT_INT4_G32) {
        for (size_t g = 0; g < n_groups; g++) {
            uint16_t sb = read_u16_le(scales_f16 + g * 2u);
            uint16_t abs_sb = sb & 0x7FFFu;
            if (abs_sb >= 0x7C00u) {
                mkkv_set_err(err, err_cap, "MKKV layer %u contains non-finite F16 scale", (unsigned)layer_id);
                return -1;
            }
            if (abs_sb <= 0x6FFFu) {
                continue;
            }
            float sc = tripi_mkkv_f16_to_f32(sb);
            const uint8_t *src = data + g * 16u;
            for (int j = 0; j < 16; j++) {
                int8_t lo = (int8_t)((int8_t)(src[j] << 4) >> 4);
                int8_t hi = (int8_t)((int8_t)src[j] >> 4);
                float v0 = (float)lo * sc, v1 = (float)hi * sc;
                uint16_t h0 = tripi_mkkv_f32_to_f16_bits(v0);
                uint16_t h1 = tripi_mkkv_f32_to_f16_bits(v1);
                if (!isfinite(v0) || !isfinite(v1) || (h0 & 0x7C00u) == 0x7C00u || (h1 & 0x7C00u) == 0x7C00u) {
                    mkkv_set_err(err, err_cap, "MKKV layer %u int4_g32 value overflows FP16", (unsigned)layer_id);
                    return -1;
                }
            }
        }
        return 0;
    }
    mkkv_set_err(err, err_cap, "MKKV unknown quant %d", (int)q);
    return -1;
}

int tripi_mkkv_validate_numeric(const TriPiMkkvParsed *p, char *err, size_t err_cap) {
    if (!p || p->n_tokens == 0 || p->n_kv_heads == 0 || p->n_layers > TRIPI_MKKV_MAX_LAYERS) {
        mkkv_set_err(err, err_cap, "MKKV invalid parsed header");
        return -1;
    }
    for (uint16_t i = 0; i < p->n_layers; i++) {
        const TriPiMkkvLayerView *lv = &p->layers[i];
        size_t n_elems = (size_t)p->n_tokens * (size_t)p->n_kv_heads * (size_t)lv->head_dim;
        if (validate_tensor_numeric(lv->k_data, lv->k_scales_f16, lv->quant, n_elems,
                                    lv->layer_id, err, err_cap) != 0) {
            return -1;
        }
        if (validate_tensor_numeric(lv->v_data, lv->v_scales_f16, lv->quant, n_elems,
                                    lv->layer_id, err, err_cap) != 0) {
            return -1;
        }
    }
    return 0;
}

int tripi_mkkv_compute_rope_delta_pos(int32_t pos_offset,
                                      int64_t captured_token_origin,
                                      int64_t *out_delta_pos,
                                      char *err,
                                      size_t err_cap) {
    if (out_delta_pos) *out_delta_pos = 0;
    if (pos_offset < 0) {
        mkkv_set_err(err, err_cap, "MKKV negative pos_offset %d", pos_offset);
        return -1;
    }
    if (captured_token_origin < 0) {
        mkkv_set_err(err, err_cap, "MKKV negative captured_token_origin %lld",
                     (long long)captured_token_origin);
        return -1;
    }
    if (captured_token_origin > TRIPI_MKKV_MAX_ROPE_DELTA_POS) {
        mkkv_set_err(err, err_cap, "MKKV captured_token_origin exceeds exact FP64 bound (2^53-1)");
        return -1;
    }
    int64_t delta = (int64_t)pos_offset - captured_token_origin;
    if (delta > TRIPI_MKKV_MAX_ROPE_DELTA_POS || delta < -TRIPI_MKKV_MAX_ROPE_DELTA_POS) {
        mkkv_set_err(err, err_cap, "MKKV RoPE delta_pos exceeds exact FP64 bound (+/-2^53-1)");
        return -1;
    }
    if (out_delta_pos) *out_delta_pos = delta;
    return 0;
}

int tripi_mkkv_validate_numeric_at_delta(const TriPiMkkvParsed *p,
                                         int32_t pos_offset,
                                         int64_t captured_token_origin,
                                         int rope_dim,
                                         double rope_base,
                                         char *err,
                                         size_t err_cap) {
    if (tripi_mkkv_validate_numeric(p, err, err_cap) != 0) return -1;
    int64_t delta_pos = 0;
    if (tripi_mkkv_compute_rope_delta_pos(pos_offset, captured_token_origin,
                                          &delta_pos, err, err_cap) != 0) {
        return -1;
    }
    if ((pos_offset > 0 || delta_pos != 0) && tripi_mkkv_scope_has_local(p->scope_id)) {
        mkkv_set_err(err, err_cap,
                     "MKKV nonzero pos_offset/delta_pos (%d/%lld) unsupported on scope with local SWA layers",
                     pos_offset, (long long)delta_pos);
        return -1;
    }
    if (delta_pos == 0) return 0;
    if (rope_dim < 0 || (rope_dim % 2) != 0 || !isfinite(rope_base) || rope_base <= 1.0) {
        mkkv_set_err(err, err_cap, "MKKV invalid RoPE params (rope_dim=%d)", rope_dim);
        return -1;
    }
    if (rope_dim == 0) return 0;

    for (uint16_t li = 0; li < p->n_layers; li++) {
        const TriPiMkkvLayerView *lv = &p->layers[li];
        if (!lv->is_global) {
            mkkv_set_err(err, err_cap, "MKKV layer %u nonzero RoPE delta_pos unsupported on local SWA layer",
                         (unsigned)lv->layer_id);
            return -1;
        }
        int hd = (int)lv->head_dim;
        if (rope_dim > hd || hd > (int)TRIPI_MKKV_MAX_HEAD_DIM) {
            mkkv_set_err(err, err_cap, "MKKV invalid RoPE dim %d for head_dim %d", rope_dim, hd);
            return -1;
        }
        int half = hd / 2;
        int pairs = rope_dim / 2;
        double cos_t[TRIPI_MKKV_MAX_HEAD_DIM / 2];
        double sin_t[TRIPI_MKKV_MAX_HEAD_DIM / 2];
        double dp = (double)delta_pos;
        for (int j = 0; j < pairs; j++) {
            double theta = dp * pow(rope_base, -(2.0 * (double)j) / (double)hd);
            cos_t[j] = cos(theta);
            sin_t[j] = sin(theta);
        }
        float vec[TRIPI_MKKV_MAX_HEAD_DIM];
        for (uint32_t t = 0; t < p->n_tokens; t++) {
            for (uint16_t h = 0; h < p->n_kv_heads; h++) {
                size_t elem_off = ((size_t)t * (size_t)p->n_kv_heads + (size_t)h) * (size_t)hd;
                if (dequant_vec_to_f32(lv->k_data, lv->k_scales_f16, lv->quant,
                                       elem_off, hd, vec, err, err_cap, lv->layer_id) != 0) {
                    return -1;
                }
                for (int j = 0; j < pairs; j++) {
                    double x0 = (double)vec[j];
                    double x1 = (double)vec[j + half];
                    double r0 = x0 * cos_t[j] - x1 * sin_t[j];
                    double r1 = x0 * sin_t[j] + x1 * cos_t[j];
                    if (!isfinite(r0) || fabs(r0) > (double)FLT_MAX ||
                        !isfinite(r1) || fabs(r1) > (double)FLT_MAX) {
                        mkkv_set_err(err, err_cap, "MKKV layer %u non-finite K after RoPE at delta_pos %lld",
                                     (unsigned)lv->layer_id, (long long)delta_pos);
                        return -1;
                    }
                    uint16_t b0 = tripi_mkkv_f32_to_f16_bits((float)r0);
                    uint16_t b1 = tripi_mkkv_f32_to_f16_bits((float)r1);
                    if ((b0 & 0x7C00u) == 0x7C00u || (b1 & 0x7C00u) == 0x7C00u) {
                        mkkv_set_err(err, err_cap, "MKKV layer %u K overflows FP16 after RoPE at delta_pos %lld",
                                     (unsigned)lv->layer_id, (long long)delta_pos);
                        return -1;
                    }
                }
            }
        }
    }
    return 0;
}

int tripi_mkkv_validate_numeric_at_offset(const TriPiMkkvParsed *p, int32_t pos_offset,
                                          int rope_dim, double rope_base,
                                          char *err, size_t err_cap) {
    return tripi_mkkv_validate_numeric_at_delta(p, pos_offset, 0, rope_dim, rope_base, err, err_cap);
}

/* ============================================================================
 * Standard IEEE 802.3 CRC32 (0xEDB88320) & Constant-Time Integrity Pin Checks
 * ============================================================================ */

#if !defined(__ARM_FEATURE_CRC32)
static const uint32_t k_mkkv_ieee_crc32_tab[256] = {
    0x00000000u, 0x77073096u, 0xEE0E612Cu, 0x990951BAu, 0x076DC419u, 0x706AF48Fu, 0xE963A535u, 0x9E6495A3u,
    0x0EDB8832u, 0x79DCB8A4u, 0xE0D5E91Eu, 0x97D2D988u, 0x09B64C2Bu, 0x7EB17CBDu, 0xE7B82D07u, 0x90BF1D91u,
    0x1DB71064u, 0x6AB020F2u, 0xF3B97148u, 0x84BE41DEu, 0x1ADAD47Du, 0x6DDDE4EBu, 0xF4D4B551u, 0x83D385C7u,
    0x136C9856u, 0x646BA8C0u, 0xFD62F97Au, 0x8A65C9ECu, 0x14015C4Fu, 0x63066CD9u, 0xFA0F3D63u, 0x8D080DF5u,
    0x3B6E20C8u, 0x4C69105Eu, 0xD56041E4u, 0xA2677172u, 0x3C03E4D1u, 0x4B04D447u, 0xD20D85FDu, 0xA50AB56Bu,
    0x35B5A8FAu, 0x42B2986Cu, 0xDBBBC9D6u, 0xACBCF940u, 0x32D86CE3u, 0x45DF5C75u, 0xDCD60DCFu, 0xABD13D59u,
    0x26D930ACu, 0x51DE003Au, 0xC8D75180u, 0xBFD06116u, 0x21B4F4B5u, 0x56B3C423u, 0xCFBA9599u, 0xB8BDA50Fu,
    0x2802B89Eu, 0x5F058808u, 0xC60CD9B2u, 0xB10BE924u, 0x2F6F7C87u, 0x58684C11u, 0xC1611DABu, 0xB6662D3Du,
    0x76DC4190u, 0x01DB7106u, 0x98D220BCu, 0xEFD5102Au, 0x71B18589u, 0x06B6B51Fu, 0x9FBFE4A5u, 0xE8B8D433u,
    0x7807C9A2u, 0x0F00F934u, 0x9609A88Eu, 0xE10E9818u, 0x7F6A0DBBu, 0x086D3D2Du, 0x91646C97u, 0xE6635C01u,
    0x6B6B51F4u, 0x1C6C6162u, 0x856530D8u, 0xF262004Eu, 0x6C0695EDu, 0x1B01A57Bu, 0x8208F4C1u, 0xF50FC457u,
    0x65B0D9C6u, 0x12B7E950u, 0x8BBEB8EAu, 0xFCB9887Cu, 0x62DD1DDFu, 0x15DA2D49u, 0x8CD37CF3u, 0xFBD44C65u,
    0x4DB26158u, 0x3AB551CEu, 0xA3BC0074u, 0xD4BB30E2u, 0x4ADFA541u, 0x3DD895D7u, 0xA4D1C46Du, 0xD3D6F4FBu,
    0x4369E96Au, 0x346ED9FCu, 0xAD678846u, 0xDA60B8D0u, 0x44042D73u, 0x33031DE5u, 0xAA0A4C5Fu, 0xDD0D7CC9u,
    0x5005713Cu, 0x270241AAu, 0xBE0B1010u, 0xC90C2086u, 0x5768B525u, 0x206F85B3u, 0xB966D409u, 0xCE61E49Fu,
    0x5EDEF90Eu, 0x29D9C998u, 0xB0D09822u, 0xC7D7A8B4u, 0x59B33D17u, 0x2EB40D81u, 0xB7BD5C3Bu, 0xC0BA6CADu,
    0xEDB88320u, 0x9ABFB3B6u, 0x03B6E20Cu, 0x74B1D29Au, 0xEAD54739u, 0x9DD277AFu, 0x04DB2615u, 0x73DC1683u,
    0xE3630B12u, 0x94643B84u, 0x0D6D6A3Eu, 0x7A6A5AA8u, 0xE40ECF0Bu, 0x9309FF9Du, 0x0A00AE27u, 0x7D079EB1u,
    0xF00F9344u, 0x8708A3D2u, 0x1E01F268u, 0x6906C2FEu, 0xF762575Du, 0x806567CBu, 0x196C3671u, 0x6E6B06E7u,
    0xFED41B76u, 0x89D32BE0u, 0x10DA7A5Au, 0x67DD4ACCu, 0xF9B9DF6Fu, 0x8EBEEFF9u, 0x17B7BE43u, 0x60B08ED5u,
    0xD6D6A3E8u, 0xA1D1937Eu, 0x38D8C2C4u, 0x4FDFF252u, 0xD1BB67F1u, 0xA6BC5767u, 0x3FB506DDu, 0x48B2364Bu,
    0xD80D2BDAu, 0xAF0A1B4Cu, 0x36034AF6u, 0x41047A60u, 0xDF60EFC3u, 0xA867DF55u, 0x316E8EEFu, 0x4669BE79u,
    0xCB61B38Cu, 0xBC66831Au, 0x256FD2A0u, 0x5268E236u, 0xCC0C7795u, 0xBB0B4703u, 0x220216B9u, 0x5505262Fu,
    0xC5BA3BBEu, 0xB2BD0B28u, 0x2BB45A92u, 0x5CB36A04u, 0xC2D7FFA7u, 0xB5D0CF31u, 0x2CD99E8Bu, 0x5BDEAE1Du,
    0x9B64C2B0u, 0xEC63F226u, 0x756AA39Cu, 0x026D930Au, 0x9C0906A9u, 0xEB0E363Fu, 0x72076785u, 0x05005713u,
    0x95BF4A82u, 0xE2B87A14u, 0x7BB12BAEu, 0x0CB61B38u, 0x92D28E9Bu, 0xE5D5BE0Du, 0x7CDCEFB7u, 0x0BDBDF21u,
    0x86D3D2D4u, 0xF1D4E242u, 0x68DDB3F8u, 0x1FDA836Eu, 0x81BE16CDu, 0xF6B9265Bu, 0x6FB077E1u, 0x18B74777u,
    0x88085AE6u, 0xFF0F6A70u, 0x66063BCAu, 0x11010B5Cu, 0x8F659EFFu, 0xF862AE69u, 0x616BFFD3u, 0x166CCF45u,
    0xA00AE278u, 0xD70DD2EEu, 0x4E048354u, 0x3903B3C2u, 0xA7672661u, 0xD06016F7u, 0x4969474Du, 0x3E6E77DBu,
    0xAED16A4Au, 0xD9D65ADCu, 0x40DF0B66u, 0x37D83BF0u, 0xA9BCAE53u, 0xDEBB9EC5u, 0x47B2CF7Fu, 0x30B5FFE9u,
    0xBDBDF21Cu, 0xCABAC28Au, 0x53B39330u, 0x24B4A3A6u, 0xBAD03605u, 0xCDD70693u, 0x54DE5729u, 0x23D967BFu,
    0xB3667A2Eu, 0xC4614AB8u, 0x5D681B02u, 0x2A6F2B94u, 0xB40BBE37u, 0xC30C8EA1u, 0x5A05DF1Bu, 0x2D02EF8Du,
};
#endif

uint32_t tripi_mkkv_crc32(const uint8_t *data, size_t len) {
    uint32_t crc = 0xFFFFFFFFu;
    if (!data || len == 0u) return 0u;
    const uint8_t *p = data;
    size_t n = len;
#if defined(__ARM_FEATURE_CRC32)
    while (n >= 8u) {
        uint64_t v;
        memcpy(&v, p, sizeof(v));
        crc = __crc32d(crc, v);
        p += 8u;
        n -= 8u;
    }
    if (n >= 4u) {
        uint32_t v;
        memcpy(&v, p, sizeof(v));
        crc = __crc32w(crc, v);
        p += 4u;
        n -= 4u;
    }
    if (n >= 2u) {
        uint16_t v;
        memcpy(&v, p, sizeof(v));
        crc = __crc32h(crc, v);
        p += 2u;
        n -= 2u;
    }
    if (n > 0u) {
        crc = __crc32b(crc, *p);
    }
#else
    for (size_t i = 0u; i < n; i++) {
        crc = k_mkkv_ieee_crc32_tab[(crc ^ p[i]) & 0xFFu] ^ (crc >> 8);
    }
#endif
    return ~crc;
}

static int hex_nibble(unsigned char c) {
    if (c >= '0' && c <= '9') return (int)(c - '0');
    if (c >= 'a' && c <= 'f') return (int)(c - 'a' + 10);
    if (c >= 'A' && c <= 'F') return (int)(c - 'A' + 10);
    return -1;
}

int tripi_mkkv_parse_crc32_hex(const char *s, uint32_t *out) {
    if (!s || !out) return -1;
    if (s[0] == '0' && (s[1] == 'x' || s[1] == 'X')) s += 2;
    uint32_t v = 0u;
    for (size_t i = 0u; i < 8u; i++) {
        int nib = hex_nibble((unsigned char)s[i]);
        if (nib < 0) return -1;
        v = (v << 4) | (uint32_t)nib;
    }
    if (s[8] != '\0') return -1;
    *out = v;
    return 0;
}

int tripi_mkkv_parse_sha256_hex(const char *s, char out_lower[65]) {
    if (!s || !out_lower) return -1;
    out_lower[0] = '\0';
    if (strncmp(s, "sha256:", 7u) == 0 || strncmp(s, "SHA256:", 7u) == 0) {
        s += 7;
    }
    char tmp[65];
    for (size_t i = 0u; i < 64u; i++) {
        unsigned char c = (unsigned char)s[i];
        int nib = hex_nibble(c);
        if (nib < 0) return -1;
        tmp[i] = (c >= 'A' && c <= 'F') ? (char)(c - 'A' + 'a') : (char)c;
    }
    if (s[64] != '\0') return -1;
    tmp[64] = '\0';
    memcpy(out_lower, tmp, 65u);
    return 0;
}

int tripi_mkkv_verify_pins(const char *got_sha256_hex,
                           uint32_t got_crc32,
                           const TriPiMkkvDigestPins *pins,
                           char *err,
                           size_t err_cap) {
    if (!pins) return 0;
    if (pins->has_expected_sha256) {
        char norm_exp[65];
        char norm_got[65];
        if (tripi_mkkv_parse_sha256_hex(pins->expected_sha256, norm_exp) != 0 ||
            !got_sha256_hex || tripi_mkkv_parse_sha256_hex(got_sha256_hex, norm_got) != 0) {
            mkkv_set_err(err, err_cap, "MKKV expected_sha256 pin is malformed");
            return -1;
        }
        uint8_t diff = 0u;
        for (size_t i = 0u; i < 64u; i++) {
            diff |= (uint8_t)((uint8_t)norm_exp[i] ^ (uint8_t)norm_got[i]);
        }
        if (diff != 0u) {
            mkkv_set_err(err, err_cap, "MKKV expected_sha256 mismatch");
            return -1;
        }
    }
    if (pins->has_expected_crc32) {
        uint32_t diff = pins->expected_crc32 ^ got_crc32;
        if (diff != 0u) {
            mkkv_set_err(err, err_cap, "MKKV expected_crc32 mismatch (got %08x != expected %08x)",
                         (unsigned)got_crc32, (unsigned)pins->expected_crc32);
            return -1;
        }
    }
    return 0;
}

void tripi_mkkv_scrub_layer_targets(const TriPiMkkvParsed *p,
                                    const TriPiMkkvLayerDmaTarget *targets,
                                    int32_t pos_offset,
                                    TriPiMkkvCacheCleanFn fn_clean) {
    if (!p || !targets || p->n_layers == 0u || p->n_layers > TRIPI_MKKV_MAX_LAYERS) return;
    int32_t safe_off = (pos_offset > 0) ? pos_offset : 0;
    for (uint16_t j = 0u; j < p->n_layers; j++) {
        const TriPiMkkvLayerView *lv = &p->layers[j];
        const TriPiMkkvLayerDmaTarget *tg = &targets[j];
        if (!tg->dst_k || !tg->dst_v || tg->ring_bytes == 0u) continue;
        size_t row_b = (size_t)p->n_kv_heads * (size_t)lv->head_dim * sizeof(uint16_t);
        size_t wipe_off = 0u;
        size_t wipe_b = 0u;
        if (!lv->is_global) {
            /* Fail-closed: scrub ENTIRE local SWA DMA layer ring. */
            wipe_off = 0u;
            wipe_b   = tg->ring_bytes;
        } else {
            size_t off_b = 0u;
            size_t tok_b = 0u;
            if (mul_overflow_size((size_t)safe_off, row_b, &off_b) ||
                mul_overflow_size((size_t)p->n_tokens, row_b, &tok_b) ||
                off_b > tg->ring_bytes) {
                wipe_off = 0u;
                wipe_b   = tg->ring_bytes;
            } else {
                wipe_off = off_b;
                wipe_b   = (tok_b > tg->ring_bytes - off_b) ? (tg->ring_bytes - off_b) : tok_b;
            }
        }
        if (wipe_b > 0u) {
            uint8_t *kd = (uint8_t *)tg->dst_k + wipe_off;
            uint8_t *vd = (uint8_t *)tg->dst_v + wipe_off;
            memset(kd, 0, wipe_b);
            memset(vd, 0, wipe_b);
            if (fn_clean) {
                fn_clean(kd, wipe_b);
                fn_clean(vd, wipe_b);
            }
        }
    }
}

int tripi_mkkv_dequant_layers_to_f16_atomic(const TriPiMkkvParsed *p,
                                            const TriPiMkkvLayerDmaTarget *targets,
                                            int32_t pos_offset,
                                            int64_t captured_token_origin,
                                            int rope_dim,
                                            double rope_base,
                                            TriPiMkkvCacheCleanFn fn_clean,
                                            char *err,
                                            size_t err_cap) {
    if (!p || !targets || p->n_layers == 0u || p->n_layers > TRIPI_MKKV_MAX_LAYERS) {
        mkkv_set_err(err, err_cap, "MKKV atomic hydration invalid arguments");
        return -1;
    }
    int64_t delta_pos = 0;
    if (tripi_mkkv_compute_rope_delta_pos(pos_offset, captured_token_origin,
                                          &delta_pos, err, err_cap) != 0) {
        return -1;
    }
    if ((pos_offset > 0 || delta_pos != 0) && tripi_mkkv_scope_has_local(p->scope_id)) {
        mkkv_set_err(err, err_cap,
                     "MKKV nonzero pos_offset/delta_pos unsupported on scope with local SWA layers");
        return -1;
    }
    for (uint16_t i = 0u; i < p->n_layers; i++) {
        const TriPiMkkvLayerView *lv = &p->layers[i];
        const TriPiMkkvLayerDmaTarget *tg = &targets[i];
        if (!tg->dst_k || !tg->dst_v || tg->ring_cap <= 0 || tg->ring_bytes == 0u) {
            mkkv_set_err(err, err_cap, "MKKV layer %u missing target DMA buffer", (unsigned)lv->layer_id);
            return -1;
        }
        if ((uint64_t)pos_offset + (uint64_t)p->n_tokens > (uint64_t)tg->ring_cap) {
            mkkv_set_err(err, err_cap, "MKKV layer %u offset+tokens exceeds ring_cap %d",
                         (unsigned)lv->layer_id, tg->ring_cap);
            return -1;
        }
    }
    for (uint16_t i = 0u; i < p->n_layers; i++) {
        const TriPiMkkvLayerView *lv = &p->layers[i];
        const TriPiMkkvLayerDmaTarget *tg = &targets[i];
        int l_rope_dim = lv->is_global ? rope_dim : (int)lv->head_dim;
        if (tripi_mkkv_dequant_layer_to_f16(
                lv, p->n_tokens, p->n_kv_heads,
                tg->dst_k, tg->dst_v, tg->ring_cap,
                pos_offset, delta_pos,
                l_rope_dim, rope_base, err, err_cap) != 0) {
            tripi_mkkv_scrub_layer_targets(p, targets, pos_offset, fn_clean);
            return -1;
        }
        if (fn_clean) {
            size_t row_b     = (size_t)p->n_kv_heads * (size_t)lv->head_dim * sizeof(uint16_t);
            size_t write_off = (size_t)pos_offset * row_b;
            size_t write_b   = (size_t)p->n_tokens * row_b;
            fn_clean((uint8_t *)tg->dst_k + write_off, write_b);
            fn_clean((uint8_t *)tg->dst_v + write_off, write_b);
        }
    }
    return 0;
}

static inline void write_u16_le(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
}

static inline void write_u32_le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

int tripi_mkkv_scope_layers(uint8_t scope_id, const uint16_t **out_ids, size_t *out_n) {
    return scope_layers(scope_id, out_ids, out_n);
}

int tripi_mkkv_quantize_f16_to_bf16(const uint16_t *src_f16, size_t n_elems, uint8_t *dst_bf16) {
    if (!src_f16 || !dst_bf16) return -1;
    for (size_t i = 0; i < n_elems; i++) {
        uint16_t hb = src_f16[i];
        if ((hb & 0x7C00u) == 0x7C00u) return -1;
        float v = tripi_mkkv_f16_to_f32(hb);
        uint32_t u;
        memcpy(&u, &v, sizeof(u));
        uint32_t lsb = (u >> 16) & 1u;
        uint32_t rounded = u + (0x7FFFu + lsb);
        write_u16_le(dst_bf16 + i * 2u, (uint16_t)(rounded >> 16));
    }
    return 0;
}

int tripi_mkkv_quantize_f16_to_int8_g32(const uint16_t *src_f16, size_t n_elems,
                                        uint8_t *dst_i8, uint8_t *dst_scales_f16) {
    if (!src_f16 || !dst_i8 || !dst_scales_f16 || (n_elems % 32u) != 0) return -1;
    const size_t n_groups = n_elems / 32u;
    for (size_t g = 0; g < n_groups; g++) {
        float vals[32];
        float max_abs = 0.0f;
        for (int j = 0; j < 32; j++) {
            uint16_t hb = src_f16[g * 32u + (size_t)j];
            if ((hb & 0x7C00u) == 0x7C00u) return -1;
            float v = tripi_mkkv_f16_to_f32(hb);
            vals[j] = v;
            float av = fabsf(v);
            if (av > max_abs) max_abs = av;
        }
        if (max_abs == 0.0f) {
            write_u16_le(dst_scales_f16 + g * 2u, 0x3C00u); /* canonical 1.0 per MKKV-v2.md §5.2 */
            memset(dst_i8 + g * 32u, 0, 32u);
            continue;
        }
        uint16_t sb = tripi_mkkv_f32_to_f16_bits(max_abs / 127.0f);
        if ((sb & 0x7C00u) == 0x7C00u) return -1;
        float sc = tripi_mkkv_f16_to_f32(sb);
        if (sc == 0.0f) {
            sb = 0x0001u; /* smallest positive FP16 subnormal 2^-24 */
            sc = tripi_mkkv_f16_to_f32(sb);
        }
        write_u16_le(dst_scales_f16 + g * 2u, sb);
        for (int j = 0; j < 32; j++) {
            int q = mkkv_round_ties_even_clamp(vals[j] / sc, -127, 127);
            ((int8_t *)dst_i8)[g * 32u + (size_t)j] = (int8_t)q;
        }
    }
    return 0;
}

int tripi_mkkv_quantize_f16_to_int4_g32(const uint16_t *src_f16, size_t n_elems,
                                        uint8_t *dst_packed, uint8_t *dst_scales_f16) {
    if (!src_f16 || !dst_packed || !dst_scales_f16 || (n_elems % 32u) != 0) return -1;
    const size_t n_groups = n_elems / 32u;
    for (size_t g = 0; g < n_groups; g++) {
        float vals[32];
        float max_abs = 0.0f;
        for (int j = 0; j < 32; j++) {
            uint16_t hb = src_f16[g * 32u + (size_t)j];
            if ((hb & 0x7C00u) == 0x7C00u) return -1;
            float v = tripi_mkkv_f16_to_f32(hb);
            vals[j] = v;
            float av = fabsf(v);
            if (av > max_abs) max_abs = av;
        }
        if (max_abs == 0.0f) {
            write_u16_le(dst_scales_f16 + g * 2u, 0x3C00u); /* canonical 1.0 per MKKV-v2.md §5.3 */
            memset(dst_packed + g * 16u, 0, 16u);
            continue;
        }
        uint16_t sb = tripi_mkkv_f32_to_f16_bits(max_abs / 7.0f);
        if ((sb & 0x7C00u) == 0x7C00u) return -1;
        float sc = tripi_mkkv_f16_to_f32(sb);
        if (sc == 0.0f) {
            sb = 0x0001u; /* smallest positive FP16 subnormal 2^-24 */
            sc = tripi_mkkv_f16_to_f32(sb);
        }
        write_u16_le(dst_scales_f16 + g * 2u, sb);
        for (int j = 0; j < 16; j++) {
            int q0 = mkkv_round_ties_even_clamp(vals[j * 2] / sc, -8, 7);
            int q1 = mkkv_round_ties_even_clamp(vals[j * 2 + 1] / sc, -8, 7);
            dst_packed[g * 16u + (size_t)j] = (uint8_t)((q0 & 0x0F) | ((q1 & 0x0F) << 4));
        }
    }
    return 0;
}

int tripi_mkkv_encode_v2_from_f16_layers(uint8_t scope_id,
                                         const uint8_t *layer_quants_v2,
                                         uint16_t n_kv_heads,
                                         uint32_t n_tokens,
                                         const uint16_t *const *src_k_f16,
                                         const uint16_t *const *src_v_f16,
                                         uint8_t **out_blob,
                                         size_t *out_len,
                                         char *err,
                                         size_t err_cap) {
    if (out_blob) *out_blob = NULL;
    if (out_len) *out_len = 0;
    if (!layer_quants_v2 || !src_k_f16 || !src_v_f16 || !out_blob || !out_len) {
        mkkv_set_err(err, err_cap, "MKKV encode invalid arguments");
        return -1;
    }
    if (n_tokens == 0 || n_kv_heads != 2u) {
        mkkv_set_err(err, err_cap, "MKKV encode bad n_tokens=%u or n_kv_heads=%u",
                     (unsigned)n_tokens, (unsigned)n_kv_heads);
        return -1;
    }
    const uint16_t *ids = NULL;
    size_t n_layers = 0;
    if (scope_layers(scope_id, &ids, &n_layers) != 0 || n_layers > TRIPI_MKKV_MAX_LAYERS) {
        mkkv_set_err(err, err_cap, "MKKV encode unknown scope_id %u", (unsigned)scope_id);
        return -1;
    }

    size_t max_blob = 0u, max_decoded = 0u;
    if (tripi_mkkv_resolve_max_blob_bytes(&max_blob, err, err_cap) != 0 ||
        tripi_mkkv_resolve_max_decoded_bytes(&max_decoded, err, err_cap) != 0) {
        return -1;
    }

    size_t total = TRIPI_MKKV_HEADER_BYTES;
    size_t expanded_fp32 = 0;
    size_t d_lens[TRIPI_MKKV_MAX_LAYERS];
    size_t s_lens[TRIPI_MKKV_MAX_LAYERS];
    TriPiMkkvQuant lqs[TRIPI_MKKV_MAX_LAYERS];

    for (size_t i = 0; i < n_layers; i++) {
        if (!src_k_f16[i] || !src_v_f16[i]) {
            mkkv_set_err(err, err_cap, "MKKV encode null K/V buffer at layer[%zu]", i);
            return -1;
        }
        if (quant_from_v2(layer_quants_v2[i], &lqs[i]) != 0) {
            mkkv_set_err(err, err_cap, "MKKV encode invalid v2 layer_quant_id %u", (unsigned)layer_quants_v2[i]);
            return -1;
        }
        uint16_t hd = tripi_mkkv_is_global_layer(ids[i]) ? 512u : 256u;
        if (expected_layer_lengths(lqs[i], n_tokens, n_kv_heads, hd, &d_lens[i], &s_lens[i]) != 0) {
            mkkv_set_err(err, err_cap, "MKKV encode length overflow at layer %u", (unsigned)ids[i]);
            return -1;
        }
        size_t layer_elems = 0, layer_fp32_kv = 0;
        if (mul_overflow_size((size_t)n_tokens, (size_t)n_kv_heads, &layer_elems) ||
            mul_overflow_size(layer_elems, (size_t)hd, &layer_elems) ||
            mul_overflow_size(layer_elems, 8u, &layer_fp32_kv) ||
            add_overflow_size(expanded_fp32, layer_fp32_kv, &expanded_fp32)) {
            mkkv_set_err(err, err_cap,
                         "MKKV encode expanded FP32 K+V overflow (exceeds hard maximum %zu bytes)",
                         (size_t)TRIPI_MKKV_HARD_MAX_DECODED_BYTES);
            return -1;
        }
        if (add_overflow_size(total, TRIPI_MKKV_V2_DESC_BYTES, &total) ||
            add_overflow_size(total, d_lens[i], &total) ||
            add_overflow_size(total, d_lens[i], &total) ||
            add_overflow_size(total, s_lens[i], &total) ||
            add_overflow_size(total, s_lens[i], &total)) {
            mkkv_set_err(err, err_cap,
                         "MKKV encode blob size overflow (exceeds hard maximum %zu bytes)",
                         (size_t)TRIPI_MKKV_HARD_MAX_BLOB_BYTES);
            return -1;
        }
    }
    if (expanded_fp32 > max_decoded) {
        if (expanded_fp32 > TRIPI_MKKV_HARD_MAX_DECODED_BYTES) {
            mkkv_set_err(err, err_cap,
                         "MKKV encode expanded FP32 K+V (%zu bytes) exceeds %zu-byte ceiling (exceeds hard maximum %zu bytes)",
                         expanded_fp32, max_decoded, (size_t)TRIPI_MKKV_HARD_MAX_DECODED_BYTES);
        } else {
            mkkv_set_err(err, err_cap,
                         "MKKV encode expanded FP32 K+V (%zu bytes) exceeds %zu-byte ceiling (set TRIPI_MKKV_MAX_DECODED_BYTES or MONGRELKV_MAX_DECODED_BYTES to at least %zu to override)",
                         expanded_fp32, max_decoded, expanded_fp32);
        }
        return -1;
    }
    if (total > max_blob) {
        if (total > TRIPI_MKKV_HARD_MAX_BLOB_BYTES) {
            mkkv_set_err(err, err_cap,
                         "MKKV encode blob size %zu exceeds max blob bytes %zu (exceeds hard maximum %zu bytes)",
                         total, max_blob, (size_t)TRIPI_MKKV_HARD_MAX_BLOB_BYTES);
        } else {
            mkkv_set_err(err, err_cap,
                         "MKKV encode blob size %zu exceeds max blob bytes %zu (set TRIPI_MKKV_MAX_BLOB_BYTES or MONGRELKV_MAX_BLOB_BYTES to at least %zu to override)",
                         total, max_blob, total);
        }
        return -1;
    }

    uint8_t *buf = (uint8_t *)malloc(total);
    if (!buf) {
        mkkv_set_err(err, err_cap, "MKKV encode OOM (%zu bytes)", total);
        return -1;
    }
    memcpy(buf, TRIPI_MKKV_MAGIC, 4);
    write_u16_le(buf + 4, TRIPI_MKKV_VERSION_V2);
    buf[6] = scope_id;
    buf[7] = TRIPI_MKKV_QUANT_MIXED_V2;
    write_u16_le(buf + 8, 0u);
    write_u16_le(buf + 10, n_kv_heads);
    write_u32_le(buf + 12, n_tokens);
    write_u16_le(buf + 16, (uint16_t)n_layers);
    write_u16_le(buf + 18, 0u);

    size_t pos = TRIPI_MKKV_HEADER_BYTES;
    for (size_t i = 0; i < n_layers; i++) {
        uint16_t hd = tripi_mkkv_is_global_layer(ids[i]) ? 512u : 256u;
        size_t n_elems = (size_t)n_tokens * (size_t)n_kv_heads * (size_t)hd;
        uint8_t *d = buf + pos;
        memset(d, 0, TRIPI_MKKV_V2_DESC_BYTES);
        write_u16_le(d + 0, ids[i]);
        write_u16_le(d + 2, hd);
        d[4] = layer_quants_v2[i];
        d[5] = quant_group_size(lqs[i]);
        write_u32_le(d + 8,  (uint32_t)d_lens[i]);
        write_u32_le(d + 12, (uint32_t)d_lens[i]);
        write_u32_le(d + 16, (uint32_t)s_lens[i]);
        write_u32_le(d + 20, (uint32_t)s_lens[i]);
        pos += TRIPI_MKKV_V2_DESC_BYTES;

        uint8_t *kd = buf + pos; pos += d_lens[i];
        uint8_t *vd = buf + pos; pos += d_lens[i];
        uint8_t *ks = buf + pos; pos += s_lens[i];
        uint8_t *vs = buf + pos; pos += s_lens[i];
        int qrc = -1;
        if (lqs[i] == TRIPI_MKKV_QUANT_BF16) {
            qrc = (tripi_mkkv_quantize_f16_to_bf16(src_k_f16[i], n_elems, kd) == 0 &&
                   tripi_mkkv_quantize_f16_to_bf16(src_v_f16[i], n_elems, vd) == 0) ? 0 : -1;
        } else if (lqs[i] == TRIPI_MKKV_QUANT_INT8_G32) {
            qrc = (tripi_mkkv_quantize_f16_to_int8_g32(src_k_f16[i], n_elems, kd, ks) == 0 &&
                   tripi_mkkv_quantize_f16_to_int8_g32(src_v_f16[i], n_elems, vd, vs) == 0) ? 0 : -1;
        } else if (lqs[i] == TRIPI_MKKV_QUANT_INT4_G32) {
            qrc = (tripi_mkkv_quantize_f16_to_int4_g32(src_k_f16[i], n_elems, kd, ks) == 0 &&
                   tripi_mkkv_quantize_f16_to_int4_g32(src_v_f16[i], n_elems, vd, vs) == 0) ? 0 : -1;
        }
        if (qrc != 0) {
            mkkv_set_err(err, err_cap, "MKKV encode quantization failed (non-finite?) at layer %u", (unsigned)ids[i]);
            free(buf);
            return -1;
        }
    }

    TriPiMkkvParsed check;
    if (tripi_mkkv_parse(buf, total, &check, err, err_cap) != 0) {
        free(buf);
        return -1;
    }
    *out_blob = buf;
    *out_len = total;
    return 0;
}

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
                                                        size_t err_cap) {
    if (out_blob) *out_blob = NULL;
    if (out_len) *out_len = 0;
    if (!layer_ids || !head_dims || !layer_quants_v2 || !src_k_f16 || !src_v_f16 ||
        !out_blob || !out_len) {
        mkkv_set_err(err, err_cap, "MKKV generic_global encode invalid arguments");
        return -1;
    }
    if (n_tokens == 0u || n_kv_heads == 0u) {
        mkkv_set_err(err, err_cap, "MKKV generic_global encode bad n_tokens=%u or n_kv_heads=%u",
                     (unsigned)n_tokens, (unsigned)n_kv_heads);
        return -1;
    }
    if (n_layers == 0u || n_layers > TRIPI_MKKV_MAX_LAYERS) {
        mkkv_set_err(err, err_cap, "MKKV generic_global encode n_layers=%zu out of range 1..=%u",
                     n_layers, (unsigned)TRIPI_MKKV_MAX_LAYERS);
        return -1;
    }

    size_t max_blob = 0u, max_decoded = 0u;
    if (tripi_mkkv_resolve_max_blob_bytes(&max_blob, err, err_cap) != 0 ||
        tripi_mkkv_resolve_max_decoded_bytes(&max_decoded, err, err_cap) != 0) {
        return -1;
    }

    size_t total = TRIPI_MKKV_HEADER_BYTES;
    size_t expanded_fp32 = 0;
    size_t d_lens[TRIPI_MKKV_MAX_LAYERS];
    size_t s_lens[TRIPI_MKKV_MAX_LAYERS];
    TriPiMkkvQuant lqs[TRIPI_MKKV_MAX_LAYERS];

    for (size_t i = 0; i < n_layers; i++) {
        if (i > 0u && layer_ids[i] <= layer_ids[i - 1u]) {
            mkkv_set_err(err, err_cap, "MKKV generic_global encode layer_ids not strictly ascending");
            return -1;
        }
        if (head_dims[i] == 0u || head_dims[i] > TRIPI_MKKV_MAX_HEAD_DIM) {
            mkkv_set_err(err, err_cap, "MKKV generic_global encode invalid head_dim=%u",
                         (unsigned)head_dims[i]);
            return -1;
        }
        if (!src_k_f16[i] || !src_v_f16[i]) {
            mkkv_set_err(err, err_cap, "MKKV generic_global encode null K/V buffer at layer[%zu]", i);
            return -1;
        }
        if (quant_from_v2(layer_quants_v2[i], &lqs[i]) != 0) {
            mkkv_set_err(err, err_cap, "MKKV generic_global encode invalid v2 layer_quant_id %u",
                         (unsigned)layer_quants_v2[i]);
            return -1;
        }
        if (expected_layer_lengths(lqs[i], n_tokens, n_kv_heads, head_dims[i], &d_lens[i], &s_lens[i]) != 0) {
            mkkv_set_err(err, err_cap, "MKKV generic_global encode length overflow at layer %u",
                         (unsigned)layer_ids[i]);
            return -1;
        }
        size_t layer_elems = 0, layer_fp32_kv = 0;
        if (mul_overflow_size((size_t)n_tokens, (size_t)n_kv_heads, &layer_elems) ||
            mul_overflow_size(layer_elems, (size_t)head_dims[i], &layer_elems) ||
            mul_overflow_size(layer_elems, 8u, &layer_fp32_kv) ||
            add_overflow_size(expanded_fp32, layer_fp32_kv, &expanded_fp32)) {
            mkkv_set_err(err, err_cap,
                         "MKKV generic_global encode expanded FP32 K+V overflow (exceeds hard maximum %zu bytes)",
                         (size_t)TRIPI_MKKV_HARD_MAX_DECODED_BYTES);
            return -1;
        }
        if (add_overflow_size(total, TRIPI_MKKV_V2_DESC_BYTES, &total) ||
            add_overflow_size(total, d_lens[i], &total) ||
            add_overflow_size(total, d_lens[i], &total) ||
            add_overflow_size(total, s_lens[i], &total) ||
            add_overflow_size(total, s_lens[i], &total)) {
            mkkv_set_err(err, err_cap,
                         "MKKV generic_global encode blob size overflow (exceeds hard maximum %zu bytes)",
                         (size_t)TRIPI_MKKV_HARD_MAX_BLOB_BYTES);
            return -1;
        }
    }
    if (expanded_fp32 > max_decoded) {
        if (expanded_fp32 > TRIPI_MKKV_HARD_MAX_DECODED_BYTES) {
            mkkv_set_err(err, err_cap,
                         "MKKV generic_global encode expanded FP32 K+V (%zu bytes) exceeds %zu-byte ceiling (exceeds hard maximum %zu bytes)",
                         expanded_fp32, max_decoded, (size_t)TRIPI_MKKV_HARD_MAX_DECODED_BYTES);
        } else {
            mkkv_set_err(err, err_cap,
                         "MKKV generic_global encode expanded FP32 K+V (%zu bytes) exceeds %zu-byte ceiling (set TRIPI_MKKV_MAX_DECODED_BYTES or MONGRELKV_MAX_DECODED_BYTES to at least %zu to override)",
                         expanded_fp32, max_decoded, expanded_fp32);
        }
        return -1;
    }
    if (total > max_blob) {
        if (total > TRIPI_MKKV_HARD_MAX_BLOB_BYTES) {
            mkkv_set_err(err, err_cap,
                         "MKKV generic_global encode blob size %zu exceeds max blob bytes %zu (exceeds hard maximum %zu bytes)",
                         total, max_blob, (size_t)TRIPI_MKKV_HARD_MAX_BLOB_BYTES);
        } else {
            mkkv_set_err(err, err_cap,
                         "MKKV generic_global encode blob size %zu exceeds max blob bytes %zu (set TRIPI_MKKV_MAX_BLOB_BYTES or MONGRELKV_MAX_BLOB_BYTES to at least %zu to override)",
                         total, max_blob, total);
        }
        return -1;
    }

    uint8_t *buf = (uint8_t *)malloc(total);
    if (!buf) {
        mkkv_set_err(err, err_cap, "MKKV generic_global encode OOM (%zu bytes)", total);
        return -1;
    }
    memcpy(buf, TRIPI_MKKV_MAGIC, 4);
    write_u16_le(buf + 4, TRIPI_MKKV_VERSION_V2);
    buf[6] = TRIPI_MKKV_SCOPE_GENERIC_GLOBAL;
    buf[7] = TRIPI_MKKV_QUANT_MIXED_V2;
    write_u16_le(buf + 8, 0u);
    write_u16_le(buf + 10, n_kv_heads);
    write_u32_le(buf + 12, n_tokens);
    write_u16_le(buf + 16, (uint16_t)n_layers);
    write_u16_le(buf + 18, 0u);

    size_t pos = TRIPI_MKKV_HEADER_BYTES;
    for (size_t i = 0; i < n_layers; i++) {
        uint16_t hd = head_dims[i];
        size_t n_elems = (size_t)n_tokens * (size_t)n_kv_heads * (size_t)hd;
        uint8_t *d = buf + pos;
        memset(d, 0, TRIPI_MKKV_V2_DESC_BYTES);
        write_u16_le(d + 0, layer_ids[i]);
        write_u16_le(d + 2, hd);
        d[4] = layer_quants_v2[i];
        d[5] = quant_group_size(lqs[i]);
        write_u32_le(d + 8,  (uint32_t)d_lens[i]);
        write_u32_le(d + 12, (uint32_t)d_lens[i]);
        write_u32_le(d + 16, (uint32_t)s_lens[i]);
        write_u32_le(d + 20, (uint32_t)s_lens[i]);
        pos += TRIPI_MKKV_V2_DESC_BYTES;

        uint8_t *kd = buf + pos; pos += d_lens[i];
        uint8_t *vd = buf + pos; pos += d_lens[i];
        uint8_t *ks = buf + pos; pos += s_lens[i];
        uint8_t *vs = buf + pos; pos += s_lens[i];
        int qrc = -1;
        if (lqs[i] == TRIPI_MKKV_QUANT_BF16) {
            qrc = (tripi_mkkv_quantize_f16_to_bf16(src_k_f16[i], n_elems, kd) == 0 &&
                   tripi_mkkv_quantize_f16_to_bf16(src_v_f16[i], n_elems, vd) == 0) ? 0 : -1;
        } else if (lqs[i] == TRIPI_MKKV_QUANT_INT8_G32) {
            qrc = (tripi_mkkv_quantize_f16_to_int8_g32(src_k_f16[i], n_elems, kd, ks) == 0 &&
                   tripi_mkkv_quantize_f16_to_int8_g32(src_v_f16[i], n_elems, vd, vs) == 0) ? 0 : -1;
        } else if (lqs[i] == TRIPI_MKKV_QUANT_INT4_G32) {
            qrc = (tripi_mkkv_quantize_f16_to_int4_g32(src_k_f16[i], n_elems, kd, ks) == 0 &&
                   tripi_mkkv_quantize_f16_to_int4_g32(src_v_f16[i], n_elems, vd, vs) == 0) ? 0 : -1;
        }
        if (qrc != 0) {
            mkkv_set_err(err, err_cap, "MKKV generic_global encode quantization failed at layer %u",
                         (unsigned)layer_ids[i]);
            free(buf);
            return -1;
        }
    }

    TriPiMkkvParsed check;
    if (tripi_mkkv_parse(buf, total, &check, err, err_cap) != 0) {
        free(buf);
        return -1;
    }
    *out_blob = buf;
    *out_len = total;
    return 0;
}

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
                                    size_t err_cap) {
    if (!layer || !dst_k_f16 || !dst_v_f16 || n_tokens == 0 || n_kv_heads == 0 ||
        layer->head_dim == 0 || layer->head_dim > TRIPI_MKKV_MAX_HEAD_DIM ||
        ring_cap <= 0 || pos_offset < 0) {
        mkkv_set_err(err, err_cap, "MKKV dequant invalid arguments");
        return -1;
    }
    if ((uint64_t)pos_offset + (uint64_t)n_tokens > (uint64_t)ring_cap) {
        mkkv_set_err(err, err_cap, "MKKV layer %u offset+tokens (%u+%u) exceeds ring_cap %d",
                     (unsigned)layer->layer_id, (unsigned)pos_offset, (unsigned)n_tokens, ring_cap);
        return -1;
    }
    if (delta_pos != 0 && !layer->is_global) {
        mkkv_set_err(err, err_cap, "MKKV layer %u nonzero RoPE rebase unsupported on local SWA layer",
                     (unsigned)layer->layer_id);
        return -1;
    }
    const int hd = (int)layer->head_dim;
    const size_t row_elems = (size_t)n_kv_heads * (size_t)hd;
#if TRIPI_MKKV_HAS_ARM64_FP16_NEON
    /* Use NEON direct-to-FP16 fast path when delta_pos == 0; when delta_pos != 0,
     * fall through to the exact FP64-trig-before-FP16-narrowing loop below so ARM64
     * matches MKKV-v2.md §6 and portable x86/CPU at 0 ULP (no double FP16 rounding). */
    if (delta_pos == 0) {
        const size_t total_elems = (size_t)n_tokens * row_elems;
        const size_t dst_off = (size_t)pos_offset * row_elems;
        if (dequant_contiguous_to_f16_neon(layer->k_data, layer->k_scales_f16, layer->quant,
                                           total_elems, dst_k_f16 + dst_off, err, err_cap,
                                           layer->layer_id) != 0) {
            return -1;
        }
        if (dequant_contiguous_to_f16_neon(layer->v_data, layer->v_scales_f16, layer->quant,
                                           total_elems, dst_v_f16 + dst_off, err, err_cap,
                                           layer->layer_id) != 0) {
            return -1;
        }
        return 0;
    }
#endif
    double cos_t[TRIPI_MKKV_MAX_HEAD_DIM / 2];
    double sin_t[TRIPI_MKKV_MAX_HEAD_DIM / 2];
    int pairs = 0;
    int half = hd / 2;
    if (delta_pos != 0) {
        if (delta_pos > TRIPI_MKKV_MAX_ROPE_DELTA_POS || delta_pos < -TRIPI_MKKV_MAX_ROPE_DELTA_POS) {
            mkkv_set_err(err, err_cap, "MKKV RoPE delta_pos exceeds exact FP64 bound (+/-2^53-1)");
            return -1;
        }
        if (rope_dim < 0 || (rope_dim % 2) != 0 || rope_dim > hd ||
            !isfinite(rope_base) || rope_base <= 1.0) {
            mkkv_set_err(err, err_cap, "MKKV invalid RoPE params (rope_dim=%d hd=%d)", rope_dim, hd);
            return -1;
        }
        pairs = rope_dim / 2;
        double dp = (double)delta_pos;
        for (int j = 0; j < pairs; j++) {
            double theta = dp * pow(rope_base, -(2.0 * (double)j) / (double)hd);
            if (!isfinite(theta)) {
                mkkv_set_err(err, err_cap, "MKKV non-finite RoPE angle");
                return -1;
            }
            cos_t[j] = cos(theta);
            sin_t[j] = sin(theta);
        }
    }

    float vec[TRIPI_MKKV_MAX_HEAD_DIM];
    for (uint32_t t = 0; t < n_tokens; t++) {
        size_t dst_row = ((size_t)pos_offset + (size_t)t) * row_elems;
        for (uint16_t h = 0; h < n_kv_heads; h++) {
            size_t elem_off = ((size_t)t * (size_t)n_kv_heads + (size_t)h) * (size_t)hd;
            size_t dst_off  = dst_row + (size_t)h * (size_t)hd;

            /* K */
            if (dequant_vec_to_f32(layer->k_data, layer->k_scales_f16, layer->quant,
                                   elem_off, hd, vec, err, err_cap, layer->layer_id) != 0) {
                return -1;
            }
            if (delta_pos != 0) {
                const double f32_max = (double)FLT_MAX;
                for (int j = 0; j < pairs; j++) {
                    double x0 = (double)vec[j];
                    double x1 = (double)vec[j + half];
                    double c  = cos_t[j];
                    double s  = sin_t[j];
                    double r0 = x0 * c - x1 * s;
                    double r1 = x0 * s + x1 * c;
                    if (!isfinite(r0) || fabs(r0) > f32_max || !isfinite(r1) || fabs(r1) > f32_max) {
                        mkkv_set_err(err, err_cap, "MKKV layer %u non-finite/overflow K after RoPE",
                                     (unsigned)layer->layer_id);
                        return -1;
                    }
                    vec[j]        = (float)r0;
                    vec[j + half] = (float)r1;
                }
            }
            for (int i = 0; i < hd; i++) {
                if (!isfinite(vec[i])) {
                    mkkv_set_err(err, err_cap, "MKKV layer %u non-finite K after RoPE", (unsigned)layer->layer_id);
                    return -1;
                }
                uint16_t hb = tripi_mkkv_f32_to_f16_bits(vec[i]);
                if ((hb & 0x7C00u) == 0x7C00u) {
                    mkkv_set_err(err, err_cap, "MKKV layer %u K overflows FP16", (unsigned)layer->layer_id);
                    return -1;
                }
                dst_k_f16[dst_off + (size_t)i] = hb;
            }

            /* V */
            if (dequant_vec_to_f32(layer->v_data, layer->v_scales_f16, layer->quant,
                                   elem_off, hd, vec, err, err_cap, layer->layer_id) != 0) {
                return -1;
            }
            for (int i = 0; i < hd; i++) {
                uint16_t hb = tripi_mkkv_f32_to_f16_bits(vec[i]);
                if ((hb & 0x7C00u) == 0x7C00u) {
                    mkkv_set_err(err, err_cap, "MKKV layer %u V overflows FP16", (unsigned)layer->layer_id);
                    return -1;
                }
                dst_v_f16[dst_off + (size_t)i] = hb;
            }
        }
    }
    return 0;
}

/* ============================================================================
 * p10b MongrelKV Attention Sculpting & Live Post-Citation Cite-Lock
 * ============================================================================ */

void tripi_mkkv_attn_sculpt_default(TriPiMkkvAttnSculpt *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->head_ramp_tokens     = 128;
    cfg->cite_lock_max_tokens = 48;
}

bool tripi_mkkv_chunk_id_valid(const char *s, size_t len) {
    if (!s || len == 0u || len > TRIPI_MKKV_CHUNK_ID_MAX_LEN) return false;
    for (size_t i = 0; i < len; i++) {
        if (s[i] < '0' || s[i] > '9') return false;
    }
    return true;
}

bool tripi_mkkv_attn_sculpt_has_static_bias(const TriPiMkkvAttnSculpt *cfg) {
    if (!cfg || !cfg->enabled || cfg->n_chunks == 0u) return false;
    return (cfg->rank0_attn_bias != 0.0f ||
            cfg->rank0_head_ramp != 0.0f ||
            cfg->slot0_damp      != 0.0f ||
            cfg->other_damp      != 0.0f);
}

bool tripi_mkkv_attn_sculpt_has_cite_lock(const TriPiMkkvAttnSculpt *cfg) {
    if (!cfg || !cfg->enabled || cfg->n_chunks == 0u) return false;
    return (cfg->cite_lock_head_ramp    != 0.0f ||
            cfg->cite_lock_noncite_damp != 0.0f);
}

static bool mkkv_bias_float_ok(float v) {
    return isfinite(v) && fabsf(v) <= TRIPI_MKKV_MAX_ABS_BIAS;
}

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
                                    size_t err_cap) {
    if (out_max_new_cap) *out_max_new_cap = 0;
    if (!cfg) {
        mkkv_set_err(err, err_cap, "null mongrel_kv_attn_sculpt config");
        return -1;
    }
    if (!cfg->enabled) return 0;

    if (n_doc_tokens == 0u) {
        mkkv_set_err(err, err_cap, "mongrel_kv_attn_sculpt requires n_doc_tokens > 0");
        return -1;
    }
    if (pos_offset < 0 || n_prompt < 0) {
        mkkv_set_err(err, err_cap, "invalid negative pos_offset or n_prompt");
        return -1;
    }
    if (!mkkv_bias_float_ok(cfg->rank0_attn_bias) ||
        !mkkv_bias_float_ok(cfg->rank0_head_ramp) ||
        !mkkv_bias_float_ok(cfg->slot0_damp) ||
        !mkkv_bias_float_ok(cfg->other_damp) ||
        !mkkv_bias_float_ok(cfg->cite_lock_head_ramp) ||
        !mkkv_bias_float_ok(cfg->cite_lock_noncite_damp)) {
        mkkv_set_err(err, err_cap, "mongrel_kv_attn_sculpt bias values must be finite and within [-64, 64]");
        return -1;
    }
    if (cfg->head_ramp_tokens < 1 || cfg->head_ramp_tokens > TRIPI_MKKV_HEAD_RAMP_MAX_TOKENS) {
        mkkv_set_err(err, err_cap, "head_ramp_tokens must be in [1, %d]", TRIPI_MKKV_HEAD_RAMP_MAX_TOKENS);
        return -1;
    }
    if (cfg->cite_lock_max_tokens < 1 || cfg->cite_lock_max_tokens > TRIPI_MKKV_CITE_LOCK_MAX_TOK_CAP) {
        mkkv_set_err(err, err_cap, "cite_lock_max_tokens must be in [1, %d]", TRIPI_MKKV_CITE_LOCK_MAX_TOK_CAP);
        return -1;
    }
    if (cfg->n_chunks > TRIPI_MKKV_MAX_CHUNK_SPANS) {
        mkkv_set_err(err, err_cap, "chunk_spans length %u exceeds maximum %u",
                     (unsigned)cfg->n_chunks, (unsigned)TRIPI_MKKV_MAX_CHUNK_SPANS);
        return -1;
    }

    for (uint32_t i = 0; i < cfg->n_chunks; i++) {
        const TriPiMkkvChunkSpan *sp = &cfg->chunks[i];
        size_t ilen = strnlen(sp->id, TRIPI_MKKV_CHUNK_ID_MAX_LEN + 1u);
        if (!tripi_mkkv_chunk_id_valid(sp->id, ilen)) {
            mkkv_set_err(err, err_cap, "chunk_spans[%u].id must be 1..%u ASCII digits",
                         (unsigned)i, (unsigned)TRIPI_MKKV_CHUNK_ID_MAX_LEN);
            return -1;
        }
        if (sp->start < 0 || sp->end <= sp->start) {
            mkkv_set_err(err, err_cap, "chunk_spans[%u] has invalid range [%d, %d)",
                         (unsigned)i, sp->start, sp->end);
            return -1;
        }
        if ((uint64_t)sp->end > (uint64_t)n_doc_tokens) {
            mkkv_set_err(err, err_cap, "chunk_spans[%u].end=%d exceeds n_doc_tokens=%u",
                         (unsigned)i, sp->end, (unsigned)n_doc_tokens);
            return -1;
        }
    }
    for (uint32_t i = 0; i < cfg->n_chunks; i++) {
        for (uint32_t j = i + 1u; j < cfg->n_chunks; j++) {
            if (cfg->chunks[i].start < cfg->chunks[j].end &&
                cfg->chunks[j].start < cfg->chunks[i].end) {
                mkkv_set_err(err, err_cap, "chunk_spans[%u] [%d,%d) overlaps chunk_spans[%u] [%d,%d)",
                             (unsigned)i, cfg->chunks[i].start, cfg->chunks[i].end,
                             (unsigned)j, cfg->chunks[j].start, cfg->chunks[j].end);
                return -1;
            }
        }
    }

    if (cfg->has_rank0_id) {
        size_t rlen = strnlen(cfg->rank0_id, TRIPI_MKKV_CHUNK_ID_MAX_LEN + 1u);
        if (!tripi_mkkv_chunk_id_valid(cfg->rank0_id, rlen)) {
            mkkv_set_err(err, err_cap, "rank0_id must be 1..%u ASCII digits",
                         (unsigned)TRIPI_MKKV_CHUNK_ID_MAX_LEN);
            return -1;
        }
        bool found = false;
        for (uint32_t i = 0; i < cfg->n_chunks; i++) {
            if (strcmp(cfg->chunks[i].id, cfg->rank0_id) == 0) {
                found = true;
                break;
            }
        }
        if (!found) {
            mkkv_set_err(err, err_cap, "rank0_id '%s' not found in chunk_spans", cfg->rank0_id);
            return -1;
        }
    } else if (cfg->rank0_attn_bias != 0.0f || cfg->rank0_head_ramp != 0.0f) {
        mkkv_set_err(err, err_cap, "rank0_id is required when rank0_attn_bias or rank0_head_ramp is non-zero");
        return -1;
    }

    if (cfg->decode_pos_shift < 0) {
        mkkv_set_err(err, err_cap, "decode_pos_shift must be non-negative");
        return -1;
    }
    if (global_kv_ring <= 0) {
        mkkv_set_err(err, err_cap, "runner lacks bounded global KV ring for mongrel_kv_attn_sculpt");
        return -1;
    }
    if (cfg->decode_pos_shift >= global_kv_ring) {
        mkkv_set_err(err, err_cap, "decode_pos_shift=%d must be < global_kv_ring=%d",
                     cfg->decode_pos_shift, global_kv_ring);
        return -1;
    }

    int32_t cap = global_kv_ring;
    if (global_kv_window > 0 && global_kv_window < cap) cap = global_kv_window;
    if (tmax > 0 && tmax < cap) cap = tmax;
    if (tmax_rope > 64 && (tmax_rope - 64) < cap) cap = tmax_rope - 64;
    if (cap <= 17) {
        mkkv_set_err(err, err_cap, "effective KV/RoPE capacity %d too small for mongrel_kv_attn_sculpt", cap);
        return -1;
    }

    uint64_t base_pos = (uint64_t)pos_offset + (uint64_t)n_doc_tokens + (uint64_t)n_prompt;
    uint64_t need_min = base_pos + (uint64_t)cfg->decode_pos_shift + 17ULL;
    if (base_pos >= (uint64_t)global_kv_ring || need_min > (uint64_t)cap) {
        mkkv_set_err(err, err_cap,
                     "pos_offset(%d)+n_doc(%u)+n_prompt(%d)+decode_pos_shift(%d)+17 exceeds safe cap(%d)",
                     pos_offset, (unsigned)n_doc_tokens, n_prompt, cfg->decode_pos_shift, cap);
        return -1;
    }
    if (out_max_new_cap) {
        uint64_t avail = (uint64_t)cap - (base_pos + (uint64_t)cfg->decode_pos_shift + 16ULL);
        *out_max_new_cap = (avail > (uint64_t)INT32_MAX) ? INT32_MAX : (int32_t)avail;
    }
    return 0;
}

static inline float mkkv_linspace_ramp_val(float peak, int32_t k, int32_t r_lim) {
    if (r_lim <= 1) return peak;
    return (float)((double)peak * (double)(r_lim - 1 - k) / (double)(r_lim - 1));
}

int tripi_mkkv_sculpt_build_precite_bias(const TriPiMkkvAttnSculpt *cfg,
                                         uint32_t n_doc_tokens,
                                         int32_t pos_offset,
                                         float *out_bias,
                                         size_t out_cap,
                                         int32_t *out_len) {
    if (out_len) *out_len = 0;
    if (!cfg || !out_len) return -1;
    if (!tripi_mkkv_attn_sculpt_has_static_bias(cfg) || n_doc_tokens == 0u) {
        return 0;
    }
    if (pos_offset < 0) return -1;
    uint64_t total_u64 = (uint64_t)pos_offset + (uint64_t)n_doc_tokens;
    if (total_u64 > (uint64_t)INT32_MAX || (size_t)total_u64 > out_cap || !out_bias) return -1;

    memset(out_bias, 0, (size_t)total_u64 * sizeof(float));

    uint32_t slot0_idx = 0u;
    for (uint32_t i = 1u; i < cfg->n_chunks; i++) {
        if (cfg->chunks[i].start < cfg->chunks[slot0_idx].start) {
            slot0_idx = i;
        }
    }
    int32_t ramp_len = (cfg->head_ramp_tokens > 1) ? cfg->head_ramp_tokens : 1;

    for (uint32_t i = 0u; i < cfg->n_chunks; i++) {
        const TriPiMkkvChunkSpan *sp = &cfg->chunks[i];
        if (sp->start < 0 || sp->end <= sp->start || (uint32_t)sp->end > n_doc_tokens) return -1;
        bool is_rank0 = (cfg->has_rank0_id && strcmp(sp->id, cfg->rank0_id) == 0);
        if (is_rank0) {
            if (cfg->rank0_attn_bias != 0.0f) {
                for (int32_t p = sp->start; p < sp->end; p++) {
                    out_bias[(size_t)pos_offset + (size_t)p] += cfg->rank0_attn_bias;
                }
            }
            if (cfg->rank0_head_ramp != 0.0f) {
                int32_t span_len = sp->end - sp->start;
                int32_t r_lim = (span_len < ramp_len) ? span_len : ramp_len;
                for (int32_t k = 0; k < r_lim; k++) {
                    out_bias[(size_t)pos_offset + (size_t)(sp->start + k)] +=
                        mkkv_linspace_ramp_val(cfg->rank0_head_ramp, k, r_lim);
                }
            }
        } else if (cfg->n_chunks >= 2u && i == slot0_idx && cfg->slot0_damp != 0.0f) {
            for (int32_t p = sp->start; p < sp->end; p++) {
                out_bias[(size_t)pos_offset + (size_t)p] += cfg->slot0_damp;
            }
        } else if (cfg->other_damp != 0.0f) {
            for (int32_t p = sp->start; p < sp->end; p++) {
                out_bias[(size_t)pos_offset + (size_t)p] += cfg->other_damp;
            }
        }
    }
    *out_len = (int32_t)total_u64;
    return 0;
}

int tripi_mkkv_sculpt_build_postcite_bias(const TriPiMkkvAttnSculpt *cfg,
                                          const char *cited_id,
                                          uint32_t n_doc_tokens,
                                          int32_t pos_offset,
                                          float *out_bias,
                                          size_t out_cap,
                                          int32_t *out_len) {
    if (out_len) *out_len = 0;
    if (!cfg || !cited_id || !cited_id[0] || !out_len || pos_offset < 0 || n_doc_tokens == 0u) return -1;
    if (!tripi_mkkv_attn_sculpt_has_cite_lock(cfg)) return -1;

    uint64_t total_u64 = (uint64_t)pos_offset + (uint64_t)n_doc_tokens;
    if (total_u64 > (uint64_t)INT32_MAX || (size_t)total_u64 > out_cap || !out_bias) return -1;

    memset(out_bias, 0, (size_t)total_u64 * sizeof(float));

    int32_t ramp_len = (cfg->head_ramp_tokens > 1) ? cfg->head_ramp_tokens : 1;
    bool matched_any = false;
    for (uint32_t i = 0u; i < cfg->n_chunks; i++) {
        const TriPiMkkvChunkSpan *sp = &cfg->chunks[i];
        if (sp->start < 0 || sp->end <= sp->start || (uint32_t)sp->end > n_doc_tokens) return -1;
        if (strcmp(sp->id, cited_id) == 0) {
            matched_any = true;
            if (cfg->cite_lock_head_ramp != 0.0f) {
                int32_t span_len = sp->end - sp->start;
                int32_t r_lim = (span_len < ramp_len) ? span_len : ramp_len;
                for (int32_t k = 0; k < r_lim; k++) {
                    out_bias[(size_t)pos_offset + (size_t)(sp->start + k)] =
                        mkkv_linspace_ramp_val(cfg->cite_lock_head_ramp, k, r_lim);
                }
            }
        } else if (cfg->cite_lock_noncite_damp != 0.0f) {
            for (int32_t p = sp->start; p < sp->end; p++) {
                out_bias[(size_t)pos_offset + (size_t)p] = cfg->cite_lock_noncite_damp;
            }
        }
    }
    if (!matched_any) return -1;
    *out_len = (int32_t)total_u64;
    return 0;
}

void tripi_mkkv_cite_lock_init(TriPiMkkvCiteLockState *st) {
    if (!st) return;
    memset(st, 0, sizeof(*st));
}

bool tripi_mkkv_cite_lock_feed(TriPiMkkvCiteLockState *st,
                               const TriPiMkkvAttnSculpt *cfg,
                               int32_t total_gen_tokens,
                               const char *bytes,
                               size_t len) {
    if (!st || !cfg || st->done || !tripi_mkkv_attn_sculpt_has_cite_lock(cfg)) return false;
    if (total_gen_tokens > cfg->cite_lock_max_tokens) {
        st->done = true;
        return false;
    }
    if (!bytes || len == 0u) return false;

    for (size_t i = 0u; i < len; i++) {
        char c = bytes[i];
        switch (st->dfa_state) {
            case 0:
                if (c == '[') st->dfa_state = 1;
                break;
            case 1:
                if (c == 'm') st->dfa_state = 2;
                else st->dfa_state = (c == '[') ? 1 : 0;
                break;
            case 2:
                if (c == 'e') st->dfa_state = 3;
                else st->dfa_state = (c == '[') ? 1 : 0;
                break;
            case 3:
                if (c == 'm') st->dfa_state = 4;
                else st->dfa_state = (c == '[') ? 1 : 0;
                break;
            case 4:
                if (c == ':') {
                    st->dfa_state       = 5;
                    st->cur_id_len      = 0u;
                    st->cur_id_overflow = false;
                } else {
                    st->dfa_state = (c == '[') ? 1 : 0;
                }
                break;
            case 5:
                if (c >= '0' && c <= '9') {
                    st->cur_id[0]       = c;
                    st->cur_id_len      = 1u;
                    st->cur_id_overflow = false;
                    st->dfa_state       = 6;
                } else {
                    st->dfa_state = (c == '[') ? 1 : 0;
                }
                break;
            case 6:
                if (c >= '0' && c <= '9') {
                    if (st->cur_id_len < TRIPI_MKKV_CHUNK_ID_MAX_LEN) {
                        st->cur_id[st->cur_id_len++] = c;
                    } else {
                        st->cur_id_overflow = true;
                    }
                } else if (c == ']') {
                    /* First complete [mem:(\d+)] match — matches Python re.search(). */
                    st->done = true;
                    if (!st->cur_id_overflow && st->cur_id_len > 0u) {
                        st->cur_id[st->cur_id_len] = '\0';
                        for (uint32_t ci = 0u; ci < cfg->n_chunks; ci++) {
                            if (strcmp(cfg->chunks[ci].id, st->cur_id) == 0) {
                                st->locked = true;
                                memcpy(st->locked_id, st->cur_id, st->cur_id_len + 1u);
                                return true;
                            }
                        }
                    }
                    return false;
                } else {
                    st->cur_id_len      = 0u;
                    st->cur_id_overflow = false;
                    st->dfa_state       = (c == '[') ? 1 : 0;
                }
                break;
            default:
                st->dfa_state = 0;
                break;
        }
    }
    return false;
}
