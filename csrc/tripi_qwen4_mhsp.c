#include "tripi_qwen4_mhsp.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/*
 * Qwen4 `MHSP` v1 codec. Pure C11: no architecture-specific code, no global state,
 * no allocation on the serialize path, and no destination mutation before the whole
 * page has been validated.
 */

typedef struct {
    uint64_t head_bytes;
    uint64_t kv_bytes;
    uint64_t kv_f32_bytes;
    uint64_t ring_elems;
    uint64_t conv_elems;
    uint64_t gdn_elems;
    uint64_t ple_elems;
    uint64_t nextn_elems;
} MhspSizes;

typedef struct {
    const uint8_t *p;
    size_t         len;
    size_t         off;
} MhspReader;

typedef struct {
    uint16_t       layer_id;
    uint8_t        layer_type;
    uint8_t        presence;
    uint32_t       pool_stride;
    uint32_t       n_pool;
    uint32_t       reserved;
    const uint8_t *k;
    const uint8_t *v;
    const uint8_t *ring;
    const uint8_t *pool;
    const uint8_t *conv;
    const uint8_t *gdn;
} MhspRow;

typedef struct {
    TriPiHybridEnvelope       env;
    TriPiHybridRecurrentQuant rquant;
    TriPiHybridMmMeta         mm_ext;
    TriPiQ4MhspGeometry       geom;
    MhspSizes                 sz;
    uint64_t                  gdn_wire_bytes;
    uint32_t                  n_rows;
    MhspRow                  *rows;
    const uint8_t            *ple;
    const uint8_t            *tok;
    const uint8_t            *nextn;
} MhspPage;

static void mhsp_err(char *err, size_t cap, const char *msg) {
    if (!err || cap == 0u) return;
    snprintf(err, cap, "%s", msg ? msg : "mhsp error");
}

/* ---- overflow-safe checked math ---- */

static int mhsp_mul(uint64_t a, uint64_t b, uint64_t *out) {
    if (a != 0u && b > UINT64_MAX / a) return -1;
    *out = a * b;
    return 0;
}

static int mhsp_add(uint64_t a, uint64_t b, uint64_t *out) {
    if (b > UINT64_MAX - a) return -1;
    *out = a + b;
    return 0;
}

static int mhsp_mul_n(uint64_t *acc, uint64_t v) {
    return mhsp_mul(*acc, v, acc);
}

/* ---- little-endian primitives ---- */

static uint16_t mhsp_rd_u16(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] | (uint16_t)((uint16_t)p[1] << 8));
}

static uint32_t mhsp_rd_u32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static void mhsp_wr_u16(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
}

static void mhsp_wr_u32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

#if !(defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__) && (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__))
static float mhsp_rd_f32(const uint8_t *p) {
    uint32_t bits = mhsp_rd_u32(p);
    float    f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

static void mhsp_wr_f32(uint8_t *p, float f) {
    uint32_t bits;
    memcpy(&bits, &f, sizeof(bits));
    mhsp_wr_u32(p, bits);
}
#endif

static int mhsp_take(MhspReader *r, uint64_t n, const uint8_t **out) {
    if (r->off > r->len) return -1;
    if (n > (uint64_t)(r->len - r->off)) return -1;
    if (out) *out = r->p + r->off;
    r->off += (size_t)n;
    return 0;
}

/* Every FP32 in the page must be finite. */
static int mhsp_f32_span_finite(const uint8_t *p, uint64_t elems) {
    uint64_t i = 0u;
#if defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__) && (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
    for (; i + 16u <= elems; i += 16u) {
        uint64_t bad = 0ULL;
        for (uint64_t k = 0u; k < 8u; k++) {
            uint64_t w = 0ULL;
            memcpy(&w, p + (i + k * 2u) * 4u, sizeof(w));
            bad |= (w & 0x7F8000007F800000ULL) + 0x0080000000800000ULL;
        }
        if ((bad & 0x8000000080000000ULL) != 0ULL) return -1;
    }
    for (; i + 2u <= elems; i += 2u) {
        uint64_t w = 0ULL;
        memcpy(&w, p + i * 4u, sizeof(w));
        uint64_t exp = w & 0x7F8000007F800000ULL;
        if (((exp + 0x0080000000800000ULL) & 0x8000000080000000ULL) != 0ULL) return -1;
    }
#endif
    for (; i < elems; i++) {
        if ((mhsp_rd_u32(p + i * 4u) & 0x7F800000u) == 0x7F800000u) return -1;
    }
    return 0;
}

/* ---- geometry ---- */

static int mhsp_geom_valid(const TriPiQ4MhspGeometry *g, char *err, size_t cap) {
    if (!g) {
        mhsp_err(err, cap, "null geometry");
        return -1;
    }
    if (g->hidden == 0u || g->head_dim == 0u || g->n_kv_heads == 0u || g->vocab == 0u || g->hc == 0u) {
        mhsp_err(err, cap, "hidden, head_dim, n_kv_heads, hc, and vocab must be >= 1");
        return -1;
    }
    if (g->n_layers == 0u) {
        mhsp_err(err, cap, "n_layers must be >= 1");
        return -1;
    }
    if (g->has_mtp > 1u) {
        mhsp_err(err, cap, "has_mtp must be 0 or 1");
        return -1;
    }
    if (g->kv_type != TRIPI_Q4_MHSP_KV_TYPE_F16 && g->kv_type != TRIPI_Q4_MHSP_KV_TYPE_Q8_0) {
        mhsp_err(err, cap, "unknown kv_type");
        return -1;
    }
    if (g->kv_type == TRIPI_Q4_MHSP_KV_TYPE_Q8_0 && (g->head_dim % 32u) != 0u) {
        mhsp_err(err, cap, "Q8_0 head_dim must be a multiple of 32");
        return -1;
    }
    if (g->gdn_dconv == 0u || g->ple_conv_k == 0u) {
        mhsp_err(err, cap, "gdn_dconv and ple_conv_k must be >= 1");
        return -1;
    }
    if (g->ple_index >= g->n_layers) {
        mhsp_err(err, cap, "ple_index must be < n_layers");
        return -1;
    }
    if (g->ple_ngram > 64u) {
        mhsp_err(err, cap, "ple_ngram must be <= 64");
        return -1;
    }
    if ((uint64_t)g->n_qsa + (uint64_t)g->n_gdn != (uint64_t)g->n_layers) {
        mhsp_err(err, cap, "n_qsa + n_gdn must equal n_layers");
        return -1;
    }
    return 0;
}

static int mhsp_derive_sizes(const TriPiQ4MhspGeometry *g, uint32_t n_pos, MhspSizes *out,
                             char *err, size_t cap) {
    if (mhsp_geom_valid(g, err, cap) != 0) return -1;
    memset(out, 0, sizeof(*out));

    uint64_t head = 0u;
    if (g->kv_type == TRIPI_Q4_MHSP_KV_TYPE_Q8_0) {
        if (mhsp_mul((uint64_t)g->head_dim / 32u, 34u, &head) != 0) goto overflow;
    } else {
        if (mhsp_mul((uint64_t)g->head_dim, 2u, &head) != 0) goto overflow;
    }

    uint64_t gdn_c = 0u, tmp = 0u;
    if (mhsp_mul((uint64_t)g->gdn_nk, (uint64_t)g->gdn_dk, &tmp) != 0) goto overflow;
    if (mhsp_mul(tmp, 2u, &tmp) != 0) goto overflow;
    if (mhsp_mul((uint64_t)g->gdn_nv, (uint64_t)g->gdn_dv, &gdn_c) != 0) goto overflow;
    if (mhsp_add(tmp, gdn_c, &gdn_c) != 0) goto overflow;

    uint64_t conv = (uint64_t)(g->gdn_dconv - 1u);
    if (mhsp_mul_n(&conv, gdn_c) != 0) goto overflow;

    uint64_t gdn = (uint64_t)g->gdn_nv;
    if (mhsp_mul_n(&gdn, (uint64_t)g->gdn_dk) != 0) goto overflow;
    if (mhsp_mul_n(&gdn, (uint64_t)g->gdn_dv) != 0) goto overflow;

    uint64_t ple = (uint64_t)(g->ple_conv_k - 1u);
    if (mhsp_mul_n(&ple, (uint64_t)g->ple_ngram) != 0) goto overflow;
    if (mhsp_mul_n(&ple, (uint64_t)g->hc) != 0) goto overflow;
    if (mhsp_mul_n(&ple, (uint64_t)g->hidden) != 0) goto overflow;

    uint64_t nextn = (uint64_t)g->hc;
    if (mhsp_mul_n(&nextn, (uint64_t)g->hidden) != 0) goto overflow;

    uint64_t ring = (uint64_t)TRIPI_Q4_MHSP_INDEXER_RING_ENTRIES;
    if (mhsp_mul_n(&ring, (uint64_t)g->idx_hd) != 0) goto overflow;

    uint64_t kv = (uint64_t)n_pos;
    if (mhsp_mul_n(&kv, (uint64_t)g->n_kv_heads) != 0) goto overflow;
    if (mhsp_mul_n(&kv, head) != 0) goto overflow;

    uint64_t kv_f32 = (uint64_t)n_pos;
    if (mhsp_mul_n(&kv_f32, (uint64_t)g->n_kv_heads) != 0) goto overflow;
    if (mhsp_mul_n(&kv_f32, (uint64_t)g->head_dim) != 0) goto overflow;
    if (mhsp_mul_n(&kv_f32, 4u) != 0) goto overflow;

    out->head_bytes   = head;
    out->kv_bytes     = kv;
    out->kv_f32_bytes = kv_f32;
    out->ring_elems   = ring;
    out->conv_elems   = conv;
    out->gdn_elems    = gdn;
    out->ple_elems    = ple;
    out->nextn_elems  = nextn;
    return 0;

overflow:
    mhsp_err(err, cap, "MHSP derived size overflow");
    return -1;
}

int tripi_q4_mhsp_derive(const TriPiQ4MhspGeometry *geom,
                         uint32_t n_pos,
                         TriPiQ4MhspSizes *out,
                         char *err,
                         size_t err_cap) {
    if (!out) {
        mhsp_err(err, err_cap, "null size output");
        return -1;
    }
    MhspSizes s;
    if (mhsp_derive_sizes(geom, n_pos, &s, err, err_cap) != 0) return -1;
    out->head_bytes  = s.head_bytes;
    out->kv_bytes    = s.kv_bytes;
    out->ring_elems  = s.ring_elems;
    out->conv_elems  = s.conv_elems;
    out->gdn_elems   = s.gdn_elems;
    out->ple_elems   = s.ple_elems;
    out->nextn_elems = s.nextn_elems;
    return 0;
}

/* ---- per-row invariants (shared by capture and restore) ---- */

static int mhsp_row_valid(uint32_t expected_idx, uint16_t layer_id, uint8_t layer_type,
                          uint8_t presence, uint32_t pool_stride, uint32_t n_pool,
                          uint32_t reserved, uint32_t n_pos, const TriPiQ4MhspGeometry *g,
                          char *err, size_t cap) {
    const uint32_t n_layers = g->n_layers;
    if (layer_type != TRIPI_Q4_MHSP_LAYER_TYPE_GDN &&
        layer_type != TRIPI_Q4_MHSP_LAYER_TYPE_QSA &&
        layer_type != TRIPI_Q4_MHSP_LAYER_TYPE_MTP) {
        mhsp_err(err, cap, "row has unknown layer_type");
        return -1;
    }
    if ((uint32_t)layer_id != expected_idx) {
        mhsp_err(err, cap, "row layer_id must match canonical row index");
        return -1;
    }
    if (expected_idx == n_layers) {
        if (layer_type != TRIPI_Q4_MHSP_LAYER_TYPE_MTP) {
            mhsp_err(err, cap, "trailing row at n_layers must have MTP layer_type");
            return -1;
        }
    } else if (layer_type == TRIPI_Q4_MHSP_LAYER_TYPE_MTP) {
        mhsp_err(err, cap, "MTP row layer_id must equal n_layers");
        return -1;
    } else if ((uint32_t)layer_id >= n_layers) {
        mhsp_err(err, cap, "row layer_id out of range [0, n_layers)");
        return -1;
    }
    if (reserved != 0u) {
        mhsp_err(err, cap, "row reserved field must be 0");
        return -1;
    }
    if ((presence & (uint8_t)~TRIPI_Q4_MHSP_PRESENCE_ALL) != 0u) {
        mhsp_err(err, cap, "row has unknown presence bits");
        return -1;
    }
    uint8_t allowed_presence = 0u;
    if (layer_type == TRIPI_Q4_MHSP_LAYER_TYPE_GDN) {
        allowed_presence = (uint8_t)(TRIPI_Q4_MHSP_PRESENCE_CONV | TRIPI_Q4_MHSP_PRESENCE_GDN);
    } else if (layer_type == TRIPI_Q4_MHSP_LAYER_TYPE_QSA) {
        allowed_presence = (uint8_t)(TRIPI_Q4_MHSP_PRESENCE_KV | TRIPI_Q4_MHSP_PRESENCE_INDEXER);
    } else {
        allowed_presence = (uint8_t)TRIPI_Q4_MHSP_PRESENCE_KV;
    }
    if ((presence & (uint8_t)(~allowed_presence)) != 0u) {
        mhsp_err(err, cap, "row presence bits invalid for layer_type");
        return -1;
    }
    if (pool_stride == 0u) {
        mhsp_err(err, cap, "row pool_stride must be >= 1");
        return -1;
    }
    if ((presence & TRIPI_Q4_MHSP_PRESENCE_INDEXER) != 0u) {
        if (g->idx_hd == 0u) {
            mhsp_err(err, cap, "indexer row requires idx_hd >= 1");
            return -1;
        }
        if (g->idx_kpool == 0u || pool_stride > TRIPI_Q4_MHSP_INDEXER_RING_ENTRIES ||
            pool_stride != g->idx_kpool) {
            mhsp_err(err, cap, "indexer row pool_stride must be in [1, 64] and match idx_kpool");
            return -1;
        }
    }
    if ((uint64_t)n_pool != (uint64_t)n_pos / (uint64_t)pool_stride) {
        mhsp_err(err, cap, "row n_pool must equal n_pos / pool_stride");
        return -1;
    }
    return 0;
}

/* ---- capture ---- */

static int mhsp_view_check(const TriPiQ4MhspView *src, TriPiHybridRecurrentQuant rq,
                           MhspSizes *sz, uint64_t *gdn_wire_out, uint64_t *total_out,
                           char *err, size_t cap) {
    if (!src || !src->layers || !src->ple_conv || !src->tok_hist || !src->last_h_nextn) {
        mhsp_err(err, cap, "null view or view buffer");
        return -1;
    }
    if (rq != TRIPI_HYBRID_RECURRENT_FP32 &&
        rq != TRIPI_HYBRID_RECURRENT_INT8_G32 &&
        rq != TRIPI_HYBRID_RECURRENT_BF16) {
        mhsp_err(err, cap, "unsupported MHSP recurrent quantization");
        return -1;
    }
    if (src->n_pos == 0u) {
        mhsp_err(err, cap, "n_pos must be >= 1");
        return -1;
    }
    if (src->tmax == 0u || src->n_pos > src->tmax) {
        mhsp_err(err, cap, "n_pos must be within [1, tmax]");
        return -1;
    }
    if (src->mtp_pos != src->n_pos) {
        mhsp_err(err, cap, "mtp_pos must equal n_pos on capture");
        return -1;
    }
    if (mhsp_derive_sizes(&src->geom, src->n_pos, sz, err, cap) != 0) return -1;
    if ((uint64_t)src->n_rows != (uint64_t)src->geom.n_layers + (uint64_t)src->geom.has_mtp) {
        mhsp_err(err, cap, "row count must equal n_layers + has_mtp");
        return -1;
    }
    if (src->n_rows == 0u || src->n_rows > 4096u) {
        mhsp_err(err, cap, "implausible per-layer row count");
        return -1;
    }
    const bool is_v3 = src->mm_ext.present;
    if (is_v3) {
        if (tripi_hybrid_mhsp_v3_validate_mm_meta(&src->mm_ext, src->n_pos, src->tmax, err, cap) != 0) {
            return -1;
        }
        if ((src->mm_ext.mm_flags & (uint8_t)TRIPI_HYBRID_MM_FLAG_HAS_CANVAS_MROPE) != 0u) {
            uint32_t sec_sum = (uint32_t)src->mm_ext.mrope_sec[0] +
                               (uint32_t)src->mm_ext.mrope_sec[1] +
                               (uint32_t)src->mm_ext.mrope_sec[2];
            if (sec_sum > src->geom.head_dim / 2u) {
                mhsp_err(err, cap, "MHSP v3 mrope_sec sum exceeds head_dim / 2");
                return -1;
            }
        }
    }

    uint64_t gdn_wire = 0u, gdn_v1 = 0u;
    if (tripi_hybrid_recurrent_wire_bytes(sz->gdn_elems, rq, &gdn_wire) != 0 ||
        mhsp_mul(sz->gdn_elems, 4u, &gdn_v1) != 0) {
        goto overflow;
    }

    uint32_t qsa_rows = 0u, gdn_rows = 0u, mtp_rows = 0u;
    uint64_t payload = 0u, expanded_payload = 0u, tmp = 0u;
    if (mhsp_mul((uint64_t)src->n_rows, (uint64_t)TRIPI_Q4_MHSP_LAYER_ROW_BYTES, &payload) != 0) goto overflow;
    expanded_payload = payload;

    for (uint32_t i = 0u; i < src->n_rows; i++) {
        const TriPiQ4MhspLayer *L = &src->layers[i];
        uint32_t n_pool = 0u; /* derived on capture; pool_stride == 0 fails closed below */
        if (L->pool_stride != 0u) n_pool = src->n_pos / L->pool_stride;
        if (mhsp_row_valid(i, L->layer_id, L->layer_type, L->presence, L->pool_stride,
                           n_pool, 0u, src->n_pos, &src->geom, err, cap) != 0) {
            return -1;
        }
        if (L->layer_type == TRIPI_Q4_MHSP_LAYER_TYPE_QSA) qsa_rows++;
        else if (L->layer_type == TRIPI_Q4_MHSP_LAYER_TYPE_GDN) gdn_rows++;
        else if (L->layer_type == TRIPI_Q4_MHSP_LAYER_TYPE_MTP) mtp_rows++;
        if ((L->presence & TRIPI_Q4_MHSP_PRESENCE_KV) != 0u) {
            if (!L->k_bytes || !L->v_bytes) {
                mhsp_err(err, cap, "KV presence without K/V buffers");
                return -1;
            }
            if (tripi_hybrid_kv_validate_finite(L->k_bytes, sz->kv_bytes, src->geom.kv_type, err, cap) != 0 ||
                tripi_hybrid_kv_validate_finite(L->v_bytes, sz->kv_bytes, src->geom.kv_type, err, cap) != 0) {
                return -1;
            }
            if (mhsp_mul(sz->kv_bytes, 2u, &tmp) != 0) goto overflow;
            if (mhsp_add(payload, tmp, &payload) != 0) goto overflow;
            if (mhsp_mul(sz->kv_f32_bytes, 2u, &tmp) != 0) goto overflow;
            if (mhsp_add(expanded_payload, tmp, &expanded_payload) != 0) goto overflow;
        }
        if ((L->presence & TRIPI_Q4_MHSP_PRESENCE_INDEXER) != 0u) {
            if (!L->idx_ring || !L->idx_pooled) {
                mhsp_err(err, cap, "indexer presence without ring/pool buffers");
                return -1;
            }
            if (mhsp_mul(sz->ring_elems, 4u, &tmp) != 0) goto overflow;
            if (mhsp_add(payload, tmp, &payload) != 0) goto overflow;
            if (mhsp_add(expanded_payload, tmp, &expanded_payload) != 0) goto overflow;
            uint64_t pooled = (uint64_t)(src->n_pos / L->pool_stride) * (uint64_t)src->geom.idx_hd;
            if (mhsp_mul(pooled, 4u, &tmp) != 0) goto overflow;
            if (mhsp_add(payload, tmp, &payload) != 0) goto overflow;
            if (mhsp_add(expanded_payload, tmp, &expanded_payload) != 0) goto overflow;
            if (mhsp_f32_span_finite((const uint8_t *)L->idx_ring, sz->ring_elems) != 0 ||
                mhsp_f32_span_finite((const uint8_t *)L->idx_pooled, pooled) != 0) {
                mhsp_err(err, cap, "non-finite FP32 in indexer state");
                return -1;
            }
        }
        if ((L->presence & TRIPI_Q4_MHSP_PRESENCE_CONV) != 0u) {
            if (!L->conv_state) {
                mhsp_err(err, cap, "conv presence without conv buffer");
                return -1;
            }
            if (mhsp_mul(sz->conv_elems, 4u, &tmp) != 0) goto overflow;
            if (mhsp_add(payload, tmp, &payload) != 0) goto overflow;
            if (mhsp_add(expanded_payload, tmp, &expanded_payload) != 0) goto overflow;
            if (mhsp_f32_span_finite((const uint8_t *)L->conv_state, sz->conv_elems) != 0) {
                mhsp_err(err, cap, "non-finite FP32 in GDN conv state");
                return -1;
            }
        }
        if ((L->presence & TRIPI_Q4_MHSP_PRESENCE_GDN) != 0u) {
            if (!L->gdn_state) {
                mhsp_err(err, cap, "GDN presence without state buffer");
                return -1;
            }
            if (mhsp_add(payload, gdn_wire, &payload) != 0) goto overflow;
            if (mhsp_add(expanded_payload, gdn_v1, &expanded_payload) != 0) goto overflow;
            if (mhsp_f32_span_finite((const uint8_t *)L->gdn_state, sz->gdn_elems) != 0) {
                mhsp_err(err, cap, "non-finite FP32 in GDN state");
                return -1;
            }
        }
    }
    if (qsa_rows != src->geom.n_qsa || gdn_rows != src->geom.n_gdn ||
        mtp_rows != (uint32_t)src->geom.has_mtp) {
        mhsp_err(err, cap, "QSA/GDN/MTP row counts must match geometry");
        return -1;
    }

    if (mhsp_mul(sz->ple_elems, 4u, &tmp) != 0) goto overflow;
    if (mhsp_add(payload, tmp, &payload) != 0 || mhsp_add(expanded_payload, tmp, &expanded_payload) != 0) goto overflow;
    if (mhsp_mul((uint64_t)src->n_pos, 4u, &tmp) != 0) goto overflow;
    if (mhsp_add(payload, tmp, &payload) != 0 || mhsp_add(expanded_payload, tmp, &expanded_payload) != 0) goto overflow;
    if (mhsp_mul(sz->nextn_elems, 4u, &tmp) != 0) goto overflow;
    if (mhsp_add(payload, tmp, &payload) != 0 || mhsp_add(expanded_payload, tmp, &expanded_payload) != 0) goto overflow;

    if (mhsp_f32_span_finite((const uint8_t *)src->ple_conv, sz->ple_elems) != 0) {
        mhsp_err(err, cap, "non-finite FP32 in PLE conv state");
        return -1;
    }
    if (mhsp_f32_span_finite((const uint8_t *)src->last_h_nextn, sz->nextn_elems) != 0) {
        mhsp_err(err, cap, "non-finite FP32 in last_h_nextn");
        return -1;
    }
    for (uint32_t i = 0u; i < src->n_pos; i++) {
        if (src->tok_hist[i] < 0 || (uint64_t)src->tok_hist[i] >= (uint64_t)src->geom.vocab) {
            mhsp_err(err, cap, "tok_hist id outside [0, vocab)");
            return -1;
        }
    }
    {
        uint8_t want_sha[TRIPI_SHA256_BYTES];
        tripi_hybrid_prefix_token_sha256(src->tok_hist, src->n_pos, want_sha);
        if (!tripi_hybrid_ct_eq32(want_sha, src->prefix_token_sha256)) {
            mhsp_err(err, cap, "prefix_token_sha256 does not match SHA256(le32(tok_hist))");
            return -1;
        }
    }
    if (payload > (uint64_t)UINT32_MAX) {
        mhsp_err(err, cap, "payload_bytes does not fit in u32");
        return -1;
    }

    size_t max_blob = 0u, max_decoded = 0u;
    if (tripi_hybrid_resolve_max_blob_bytes(&max_blob, err, cap) != 0 ||
        tripi_hybrid_resolve_max_decoded_bytes(&max_decoded, err, cap) != 0) {
        return -1;
    }
    const uint64_t hdr_bytes = is_v3 ? (uint64_t)TRIPI_Q4_MHSP_HEADER_BYTES_V3
                                     : (uint64_t)TRIPI_Q4_MHSP_HEADER_BYTES;
    uint64_t total = hdr_bytes;
    uint64_t expanded_total = hdr_bytes;
    if (mhsp_add(total, payload, &total) != 0 ||
        mhsp_add(expanded_total, expanded_payload, &expanded_total) != 0) goto overflow;
    if (tripi_hybrid_check_blob_cap(total, max_blob, "MHSP", err, cap) != 0) {
        return -1;
    }
    if (tripi_hybrid_check_decoded_cap(expanded_total, max_decoded, "MHSP", err, cap) != 0) {
        return -1;
    }
    if (gdn_wire_out) *gdn_wire_out = gdn_wire;
    *total_out = total;
    return 0;

overflow:
    mhsp_err(err, cap, "MHSP page size overflow");
    return -1;
}

size_t tripi_q4_mhsp_size_ex(const TriPiQ4MhspView *src,
                             TriPiHybridRecurrentQuant rq,
                             char *err,
                             size_t err_cap) {
    MhspSizes sz;
    uint64_t  total = 0u;
    if (mhsp_view_check(src, rq, &sz, NULL, &total, err, err_cap) != 0) return 0u;
    return (size_t)total;
}

size_t tripi_q4_mhsp_size(const TriPiQ4MhspView *src, char *err, size_t err_cap) {
    return tripi_q4_mhsp_size_ex(src, TRIPI_HYBRID_RECURRENT_FP32, err, err_cap);
}

static void mhsp_put_f32_span(uint8_t *p, const float *f, uint64_t elems) {
    if (elems == 0u) return;
#if defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__) && (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
    memcpy(p, f, (size_t)elems * 4u);
#else
    for (uint64_t i = 0u; i < elems; i++) mhsp_wr_f32(p + i * 4u, f[i]);
#endif
}

int tripi_q4_mhsp_serialize_ex(const TriPiQ4MhspView *src,
                               TriPiHybridRecurrentQuant rq,
                               uint8_t *buf,
                               size_t buf_cap,
                               size_t *out_bytes,
                               char *err,
                               size_t err_cap) {
    if (out_bytes) *out_bytes = 0u;
    MhspSizes sz;
    uint64_t  gdn_wire = 0u;
    uint64_t  total = 0u;
    if (mhsp_view_check(src, rq, &sz, &gdn_wire, &total, err, err_cap) != 0) return -1;
    if (!buf) {
        mhsp_err(err, err_cap, "null output buffer");
        return -1;
    }
    if ((uint64_t)buf_cap < total) {
        mhsp_err(err, err_cap, "output buffer too small");
        return -1;
    }

    const bool     is_v3 = src->mm_ext.present;
    const uint32_t hdr_bytes = is_v3 ? TRIPI_Q4_MHSP_HEADER_BYTES_V3 : TRIPI_Q4_MHSP_HEADER_BYTES;
    const uint16_t version   = is_v3 ? (uint16_t)TRIPI_HYBRID_VERSION_V3 : tripi_hybrid_recurrent_version(rq);
    const uint64_t payload_bytes = total - (uint64_t)hdr_bytes;
    uint8_t *p = buf;

    /* Common envelope: magic, version, flags, sizes, positions, fingerprints. */
    memcpy(p, "MHSP", 4u);
    mhsp_wr_u16(p + 4, version);
    mhsp_wr_u16(p + 6, tripi_hybrid_recurrent_flags(rq));
    mhsp_wr_u32(p + 8, hdr_bytes);
    mhsp_wr_u32(p + 12, (uint32_t)payload_bytes);
    mhsp_wr_u32(p + 16, src->n_pos);
    mhsp_wr_u32(p + 20, src->tmax);
    memcpy(p + 24, src->model_fingerprint, TRIPI_SHA256_BYTES);
    memcpy(p + 56, src->tokenizer_fingerprint, TRIPI_SHA256_BYTES);
    memcpy(p + 88, src->adapter_fingerprint, TRIPI_SHA256_BYTES);
    memcpy(p + 120, src->prefix_token_sha256, TRIPI_SHA256_BYTES);
    p += TRIPI_HYBRID_ENVELOPE_BYTES;

    /* Family header. */
    const uint32_t g18[18] = {
        src->geom.hidden, src->geom.n_layers, src->geom.n_qsa, src->geom.n_gdn,
        src->geom.n_kv_heads, src->geom.head_dim, src->geom.idx_hd, src->geom.idx_kpool,
        src->geom.ple_index, src->geom.hc, src->geom.gdn_nk, src->geom.gdn_nv,
        src->geom.gdn_dk, src->geom.gdn_dv, src->geom.gdn_dconv, src->geom.ple_conv_k,
        src->geom.ple_ngram, src->geom.vocab
    };
    for (int i = 0; i < 18; i++) mhsp_wr_u32(p + 4 * i, g18[i]);
    p += 72;
    p[0] = src->geom.kv_type;
    p[1] = src->geom.has_mtp;
    p[2] = 0u; /* enable_thinking */
    p[3] = 0u; /* reserved */
    p += 4;

    /* Additive MHSP v3 multimodal extension block [228..272). */
    if (is_v3) {
        tripi_hybrid_mhsp_v3_write_mm_ext(&src->mm_ext, p);
        p += TRIPI_Q4_MHSP_MM_EXT_BYTES;
    }

    /* 1. per-layer table */
    for (uint32_t i = 0u; i < src->n_rows; i++) {
        const TriPiQ4MhspLayer *L = &src->layers[i];
        mhsp_wr_u16(p, L->layer_id);
        p[2] = L->layer_type;
        p[3] = L->presence;
        mhsp_wr_u32(p + 4, L->pool_stride);
        mhsp_wr_u32(p + 8, src->n_pos / L->pool_stride);
        mhsp_wr_u32(p + 12, 0u); /* reserved */
        p += TRIPI_Q4_MHSP_LAYER_ROW_BYTES;
    }
    /* 2. KV, K then V */
    for (uint32_t i = 0u; i < src->n_rows; i++) {
        const TriPiQ4MhspLayer *L = &src->layers[i];
        if ((L->presence & TRIPI_Q4_MHSP_PRESENCE_KV) == 0u) continue;
        memcpy(p, L->k_bytes, (size_t)sz.kv_bytes);
        p += sz.kv_bytes;
        memcpy(p, L->v_bytes, (size_t)sz.kv_bytes);
        p += sz.kv_bytes;
    }
    /* 3. indexer ring then pooled keys */
    for (uint32_t i = 0u; i < src->n_rows; i++) {
        const TriPiQ4MhspLayer *L = &src->layers[i];
        if ((L->presence & TRIPI_Q4_MHSP_PRESENCE_INDEXER) == 0u) continue;
        const uint64_t pooled = (uint64_t)(src->n_pos / L->pool_stride) * (uint64_t)src->geom.idx_hd;
        mhsp_put_f32_span(p, L->idx_ring, sz.ring_elems);
        p += sz.ring_elems * 4u;
        mhsp_put_f32_span(p, L->idx_pooled, pooled);
        p += pooled * 4u;
    }
    /* 4. conv state then GDN state, each gated by its own bit */
    for (uint32_t i = 0u; i < src->n_rows; i++) {
        const TriPiQ4MhspLayer *L = &src->layers[i];
        if ((L->presence & TRIPI_Q4_MHSP_PRESENCE_CONV) != 0u) {
            mhsp_put_f32_span(p, L->conv_state, sz.conv_elems);
            p += sz.conv_elems * 4u;
        }
        if ((L->presence & TRIPI_Q4_MHSP_PRESENCE_GDN) != 0u) {
            if (rq == TRIPI_HYBRID_RECURRENT_FP32) {
                /* mhsp_view_check already verified every float in L->gdn_state is finite. */
                mhsp_put_f32_span(p, L->gdn_state, sz.gdn_elems);
                p += gdn_wire;
            } else {
                size_t written = 0u;
                if (tripi_hybrid_recurrent_encode_f32(L->gdn_state, sz.gdn_elems, rq,
                                                      p, (size_t)gdn_wire, &written, err, err_cap) != 0 ||
                    (uint64_t)written != gdn_wire) {
                    return -1;
                }
                p += written;
            }
        }
    }
    /* 5. PLE conv state */
    mhsp_put_f32_span(p, src->ple_conv, sz.ple_elems);
    p += sz.ple_elems * 4u;
    /* 6. tok_hist */
#if defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__) && (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
    if (src->n_pos > 0u) {
        memcpy(p, src->tok_hist, (size_t)src->n_pos * 4u);
        p += (size_t)src->n_pos * 4u;
    }
#else
    for (uint32_t i = 0u; i < src->n_pos; i++) {
        mhsp_wr_u32(p, (uint32_t)src->tok_hist[i]);
        p += 4;
    }
#endif
    /* 7. last_h_nextn (always present) */
    mhsp_put_f32_span(p, src->last_h_nextn, sz.nextn_elems);
    p += sz.nextn_elems * 4u;

    if ((uint64_t)(p - buf) != total) {
        mhsp_err(err, err_cap, "internal page size mismatch");
        return -1;
    }
    if (out_bytes) *out_bytes = (size_t)total;
    return 0;
}

int tripi_q4_mhsp_serialize(const TriPiQ4MhspView *src,
                            uint8_t *buf,
                            size_t buf_cap,
                            size_t *out_bytes,
                            char *err,
                            size_t err_cap) {
    return tripi_q4_mhsp_serialize_ex(src, TRIPI_HYBRID_RECURRENT_FP32, buf, buf_cap,
                                      out_bytes, err, err_cap);
}

/* ---- parse + validate ---- */

static void mhsp_page_free(MhspPage *pg) {
    if (!pg) return;
    free(pg->rows);
    pg->rows = NULL;
}

static int mhsp_geom_equal(const TriPiQ4MhspGeometry *a, const TriPiQ4MhspGeometry *b) {
    return a->hidden == b->hidden && a->n_layers == b->n_layers && a->n_qsa == b->n_qsa &&
           a->n_gdn == b->n_gdn && a->n_kv_heads == b->n_kv_heads && a->head_dim == b->head_dim &&
           a->idx_hd == b->idx_hd && a->idx_kpool == b->idx_kpool && a->ple_index == b->ple_index &&
           a->hc == b->hc && a->gdn_nk == b->gdn_nk && a->gdn_nv == b->gdn_nv &&
           a->gdn_dk == b->gdn_dk && a->gdn_dv == b->gdn_dv && a->gdn_dconv == b->gdn_dconv &&
           a->ple_conv_k == b->ple_conv_k && a->ple_ngram == b->ple_ngram &&
           a->vocab == b->vocab && a->kv_type == b->kv_type && a->has_mtp == b->has_mtp;
}

static int mhsp_parse(const uint8_t *page, size_t len, const TriPiQ4MhspExpect *expect,
                      MhspPage *pg, char *err, size_t cap) {
    memset(pg, 0, sizeof(*pg));
    if (!page || !expect) {
        mhsp_err(err, cap, "null page or expectation");
        return -1;
    }
    size_t max_blob = 0u, max_decoded = 0u;
    if (tripi_hybrid_resolve_max_blob_bytes(&max_blob, err, cap) != 0 ||
        tripi_hybrid_resolve_max_decoded_bytes(&max_decoded, err, cap) != 0) {
        return -1;
    }
    if (tripi_hybrid_check_blob_cap((uint64_t)len, max_blob, "MHSP", err, cap) != 0) {
        return -1;
    }

    TriPiHybridStatus st = tripi_hybrid_envelope_parse(page, len, &pg->env, err, cap);
    if (st != TRIPI_HYBRID_OK) return -1;
    if (pg->env.family != TRIPI_HYBRID_FAMILY_QWEN4) {
        mhsp_err(err, cap, "page magic is not MHSP");
        return -1;
    }
    if (tripi_hybrid_envelope_recurrent_quant(pg->env.version, pg->env.flags, &pg->rquant, err, cap) != 0) {
        return -1;
    }
    const bool     is_v3 = (pg->env.version == (uint16_t)TRIPI_HYBRID_VERSION_V3);
    const uint32_t expect_hdr_bytes = is_v3 ? TRIPI_Q4_MHSP_HEADER_BYTES_V3 : TRIPI_Q4_MHSP_HEADER_BYTES;
    if (pg->env.header_bytes != expect_hdr_bytes) {
        mhsp_err(err, cap, is_v3 ? "MHSP v3 header_bytes must be 272" : "header_bytes must be 228");
        return -1;
    }
    pg->mm_ext = pg->env.mm_meta;
    if (pg->env.n_pos == 0u || pg->env.tmax == 0u || pg->env.n_pos > pg->env.tmax) {
        mhsp_err(err, cap, "n_pos must be within [1, tmax]");
        return -1;
    }

    /* Family header. */
    const uint8_t *fh = page + TRIPI_HYBRID_ENVELOPE_BYTES;
    uint32_t g18[18];
    for (int i = 0; i < 18; i++) g18[i] = mhsp_rd_u32(fh + 4 * i);
    TriPiQ4MhspGeometry g;
    memset(&g, 0, sizeof(g));
    g.hidden = g18[0]; g.n_layers = g18[1]; g.n_qsa = g18[2]; g.n_gdn = g18[3];
    g.n_kv_heads = g18[4]; g.head_dim = g18[5]; g.idx_hd = g18[6]; g.idx_kpool = g18[7];
    g.ple_index = g18[8]; g.hc = g18[9]; g.gdn_nk = g18[10]; g.gdn_nv = g18[11];
    g.gdn_dk = g18[12]; g.gdn_dv = g18[13]; g.gdn_dconv = g18[14]; g.ple_conv_k = g18[15];
    g.ple_ngram = g18[16]; g.vocab = g18[17];
    g.kv_type = fh[72];
    g.has_mtp = fh[73];
    const uint8_t enable_thinking = fh[74];
    const uint8_t reserved = fh[75];
    if (enable_thinking != 0u) {
        mhsp_err(err, cap, "enable_thinking must be 0");
        return -1;
    }
    if (reserved != 0u) {
        mhsp_err(err, cap, "family header reserved byte must be 0");
        return -1;
    }
    if (mhsp_derive_sizes(&g, pg->env.n_pos, &pg->sz, err, cap) != 0) return -1;
    uint64_t gdn_v1_bytes = 0u;
    if (tripi_hybrid_recurrent_wire_bytes(pg->sz.gdn_elems, pg->rquant, &pg->gdn_wire_bytes) != 0 ||
        mhsp_mul(pg->sz.gdn_elems, 4u, &gdn_v1_bytes) != 0) {
        mhsp_err(err, cap, "MHSP GDN wire size overflow");
        return -1;
    }
    pg->geom = g;

    /* Served-model expectations (constant-time fingerprint checks). */
    if (!mhsp_geom_equal(&g, &expect->geom)) {
        mhsp_err(err, cap, "page geometry does not match the served model");
        return -1;
    }
    if (pg->env.tmax != expect->tmax) {
        mhsp_err(err, cap, "page tmax does not match the served model");
        return -1;
    }
    if (!tripi_hybrid_ct_eq32(pg->env.model_fingerprint, expect->model_fingerprint) ||
        !tripi_hybrid_ct_eq32(pg->env.tokenizer_fingerprint, expect->tokenizer_fingerprint)) {
        mhsp_err(err, cap, "page fingerprint does not match the served model/tokenizer");
        return -1;
    }
    if (expect->check_adapter &&
        !tripi_hybrid_ct_eq32(pg->env.adapter_fingerprint, expect->adapter_fingerprint)) {
        mhsp_err(err, cap, "page adapter fingerprint mismatch");
        return -1;
    }
    if (is_v3 && (pg->mm_ext.mm_flags & (uint8_t)TRIPI_HYBRID_MM_FLAG_HAS_CANVAS_MROPE) != 0u) {
        uint32_t sec_sum = (uint32_t)pg->mm_ext.mrope_sec[0] +
                           (uint32_t)pg->mm_ext.mrope_sec[1] +
                           (uint32_t)pg->mm_ext.mrope_sec[2];
        if (sec_sum > g.head_dim / 2u) {
            mhsp_err(err, cap, "MHSP v3 mrope_sec sum exceeds head_dim / 2");
            return -1;
        }
        if (expect->check_mrope_sec) {
            if (pg->mm_ext.mrope_sec[0] != expect->expected_mrope_sec[0] ||
                pg->mm_ext.mrope_sec[1] != expect->expected_mrope_sec[1] ||
                pg->mm_ext.mrope_sec[2] != expect->expected_mrope_sec[2]) {
                mhsp_err(err, cap, "MHSP v3 mrope_sec does not match served model rope.dimension_sections");
                return -1;
            }
        }
    }

    const uint64_t n_rows64 = (uint64_t)g.n_layers + (uint64_t)g.has_mtp;
    if (n_rows64 == 0u || n_rows64 > 4096u) {
        mhsp_err(err, cap, "implausible per-layer row count");
        return -1;
    }
    pg->n_rows = (uint32_t)n_rows64;

    MhspReader r = { page + expect_hdr_bytes,
                     (size_t)(len - expect_hdr_bytes), 0u };

    pg->rows = (MhspRow *)calloc((size_t)pg->n_rows, sizeof(MhspRow));
    if (!pg->rows) {
        mhsp_err(err, cap, "out of memory parsing the per-layer table");
        return -1;
    }

    /* 1. per-layer table + upfront wire & expanded FP32 v1 size ceiling check (<= 256 MiB) */
    uint32_t qsa_rows = 0u, gdn_rows = 0u, mtp_rows = 0u;
    uint64_t exp_wire = (uint64_t)pg->n_rows * (uint64_t)TRIPI_Q4_MHSP_LAYER_ROW_BYTES;
    uint64_t exp_v1   = exp_wire;
    uint64_t tmp      = 0u;
    for (uint32_t i = 0u; i < pg->n_rows; i++) {
        const uint8_t *rp = NULL;
        if (mhsp_take(&r, TRIPI_Q4_MHSP_LAYER_ROW_BYTES, &rp) != 0) {
            mhsp_err(err, cap, "truncated per-layer table");
            goto fail;
        }
        MhspRow *row = &pg->rows[i];
        row->layer_id    = mhsp_rd_u16(rp);
        row->layer_type  = rp[2];
        row->presence    = rp[3];
        row->pool_stride = mhsp_rd_u32(rp + 4);
        row->n_pool      = mhsp_rd_u32(rp + 8);
        row->reserved    = mhsp_rd_u32(rp + 12);
        if (mhsp_row_valid(i, row->layer_id, row->layer_type, row->presence, row->pool_stride,
                           row->n_pool, row->reserved, pg->env.n_pos, &g, err, cap) != 0) goto fail;
        if (expect->layer_types && expect->layer_types[i] != row->layer_type) {
            mhsp_err(err, cap, "row layer_type does not match the served model");
            goto fail;
        }
        if (expect->expected_presence && expect->expected_presence[i] != row->presence) {
            mhsp_err(err, cap, "row presence does not match the served model");
            goto fail;
        }
        if (row->layer_type == TRIPI_Q4_MHSP_LAYER_TYPE_QSA) qsa_rows++;
        else if (row->layer_type == TRIPI_Q4_MHSP_LAYER_TYPE_GDN) gdn_rows++;
        else if (row->layer_type == TRIPI_Q4_MHSP_LAYER_TYPE_MTP) mtp_rows++;

        if ((row->presence & TRIPI_Q4_MHSP_PRESENCE_KV) != 0u) {
            uint64_t kv2_f32 = 0u;
            if (mhsp_mul(pg->sz.kv_bytes, 2u, &tmp) != 0 ||
                mhsp_mul(pg->sz.kv_f32_bytes, 2u, &kv2_f32) != 0 ||
                mhsp_add(exp_wire, tmp, &exp_wire) != 0 ||
                mhsp_add(exp_v1, kv2_f32, &exp_v1) != 0) {
                mhsp_err(err, cap, "MHSP KV payload size overflow");
                goto fail;
            }
        }
        if ((row->presence & TRIPI_Q4_MHSP_PRESENCE_INDEXER) != 0u) {
            uint64_t pooled = 0u;
            if (mhsp_mul((uint64_t)row->n_pool, (uint64_t)g.idx_hd, &pooled) != 0 ||
                mhsp_mul(pg->sz.ring_elems, 4u, &tmp) != 0 ||
                mhsp_add(exp_wire, tmp, &exp_wire) != 0 ||
                mhsp_add(exp_v1, tmp, &exp_v1) != 0 ||
                mhsp_mul(pooled, 4u, &tmp) != 0 ||
                mhsp_add(exp_wire, tmp, &exp_wire) != 0 ||
                mhsp_add(exp_v1, tmp, &exp_v1) != 0) {
                mhsp_err(err, cap, "MHSP indexer payload size overflow");
                goto fail;
            }
        }
        if ((row->presence & TRIPI_Q4_MHSP_PRESENCE_CONV) != 0u) {
            if (mhsp_mul(pg->sz.conv_elems, 4u, &tmp) != 0 ||
                mhsp_add(exp_wire, tmp, &exp_wire) != 0 ||
                mhsp_add(exp_v1, tmp, &exp_v1) != 0) {
                mhsp_err(err, cap, "MHSP conv payload size overflow");
                goto fail;
            }
        }
        if ((row->presence & TRIPI_Q4_MHSP_PRESENCE_GDN) != 0u) {
            if (mhsp_add(exp_wire, pg->gdn_wire_bytes, &exp_wire) != 0 ||
                mhsp_add(exp_v1, gdn_v1_bytes, &exp_v1) != 0) {
                mhsp_err(err, cap, "MHSP GDN payload size overflow");
                goto fail;
            }
        }
    }
    if (qsa_rows != g.n_qsa || gdn_rows != g.n_gdn || mtp_rows != (uint32_t)g.has_mtp) {
        mhsp_err(err, cap, "QSA/GDN/MTP row counts must match geometry");
        goto fail;
    }
    if (mhsp_mul(pg->sz.ple_elems, 4u, &tmp) != 0 ||
        mhsp_add(exp_wire, tmp, &exp_wire) != 0 || mhsp_add(exp_v1, tmp, &exp_v1) != 0 ||
        mhsp_mul((uint64_t)pg->env.n_pos, 4u, &tmp) != 0 ||
        mhsp_add(exp_wire, tmp, &exp_wire) != 0 || mhsp_add(exp_v1, tmp, &exp_v1) != 0 ||
        mhsp_mul(pg->sz.nextn_elems, 4u, &tmp) != 0 ||
        mhsp_add(exp_wire, tmp, &exp_wire) != 0 || mhsp_add(exp_v1, tmp, &exp_v1) != 0) {
        mhsp_err(err, cap, "MHSP aggregate payload size overflow");
        goto fail;
    }
    uint64_t exp_total_v1 = 0u;
    if (mhsp_add((uint64_t)expect_hdr_bytes, exp_v1, &exp_total_v1) != 0) {
        mhsp_err(err, cap, "MHSP expanded size overflow");
        goto fail;
    }
    if (tripi_hybrid_check_decoded_cap(exp_total_v1, max_decoded, "MHSP", err, cap) != 0) {
        goto fail;
    }
    if (exp_wire != (uint64_t)pg->env.payload_bytes) {
        mhsp_err(err, cap, "MHSP payload_bytes does not match derived section lengths");
        goto fail;
    }

    /* 2. KV (strictly validate F16 elements / Q8_0 FP16 scales are finite!) */
    for (uint32_t i = 0u; i < pg->n_rows; i++) {
        MhspRow *row = &pg->rows[i];
        if ((row->presence & TRIPI_Q4_MHSP_PRESENCE_KV) == 0u) continue;
        if (mhsp_take(&r, pg->sz.kv_bytes, &row->k) != 0 ||
            mhsp_take(&r, pg->sz.kv_bytes, &row->v) != 0) {
            mhsp_err(err, cap, "truncated KV payload");
            goto fail;
        }
        if (tripi_hybrid_kv_validate_finite(row->k, pg->sz.kv_bytes, g.kv_type, err, cap) != 0 ||
            tripi_hybrid_kv_validate_finite(row->v, pg->sz.kv_bytes, g.kv_type, err, cap) != 0) {
            goto fail;
        }
    }
    /* 3. indexer */
    for (uint32_t i = 0u; i < pg->n_rows; i++) {
        MhspRow *row = &pg->rows[i];
        if ((row->presence & TRIPI_Q4_MHSP_PRESENCE_INDEXER) == 0u) continue;
        uint64_t pooled = (uint64_t)row->n_pool * (uint64_t)g.idx_hd;
        if (mhsp_take(&r, pg->sz.ring_elems * 4u, &row->ring) != 0 ||
            mhsp_take(&r, pooled * 4u, &row->pool) != 0) {
            mhsp_err(err, cap, "truncated indexer payload");
            goto fail;
        }
        if (mhsp_f32_span_finite(row->ring, pg->sz.ring_elems) != 0 ||
            mhsp_f32_span_finite(row->pool, pooled) != 0) {
            mhsp_err(err, cap, "non-finite FP32 in indexer state");
            goto fail;
        }
    }
    /* 4. conv then GDN state, each gated by its own bit */
    for (uint32_t i = 0u; i < pg->n_rows; i++) {
        MhspRow *row = &pg->rows[i];
        if ((row->presence & TRIPI_Q4_MHSP_PRESENCE_CONV) != 0u) {
            if (mhsp_take(&r, pg->sz.conv_elems * 4u, &row->conv) != 0) {
                mhsp_err(err, cap, "truncated GDN conv payload");
                goto fail;
            }
            if (mhsp_f32_span_finite(row->conv, pg->sz.conv_elems) != 0) {
                mhsp_err(err, cap, "non-finite FP32 in GDN conv state");
                goto fail;
            }
        }
        if ((row->presence & TRIPI_Q4_MHSP_PRESENCE_GDN) != 0u) {
            if (mhsp_take(&r, pg->gdn_wire_bytes, &row->gdn) != 0) {
                mhsp_err(err, cap, "truncated GDN state payload");
                goto fail;
            }
            if (tripi_hybrid_recurrent_validate(row->gdn, pg->sz.gdn_elems, pg->rquant, err, cap) != 0) {
                goto fail;
            }
        }
    }
    /* 5. PLE conv state */
    if (mhsp_take(&r, pg->sz.ple_elems * 4u, &pg->ple) != 0) {
        mhsp_err(err, cap, "truncated PLE conv payload");
        goto fail;
    }
    if (mhsp_f32_span_finite(pg->ple, pg->sz.ple_elems) != 0) {
        mhsp_err(err, cap, "non-finite FP32 in PLE conv state");
        goto fail;
    }
    /* 6. tok_hist */
    if (mhsp_take(&r, (uint64_t)pg->env.n_pos * 4u, &pg->tok) != 0) {
        mhsp_err(err, cap, "truncated tok_hist payload");
        goto fail;
    }
    for (uint32_t i = 0u; i < pg->env.n_pos; i++) {
        int32_t tok = (int32_t)mhsp_rd_u32(pg->tok + (size_t)i * 4u);
        if (tok < 0 || (uint64_t)tok >= (uint64_t)g.vocab) {
            mhsp_err(err, cap, "tok_hist id outside [0, vocab)");
            goto fail;
        }
    }
    {
        uint8_t got_sha[TRIPI_SHA256_BYTES];
        TriPiSha256 shac;
        tripi_sha256_init(&shac);
        tripi_sha256_update(&shac, pg->tok, (size_t)pg->env.n_pos * 4u);
        tripi_sha256_final(&shac, got_sha);
        if (!tripi_hybrid_ct_eq32(got_sha, pg->env.prefix_token_sha256)) {
            mhsp_err(err, cap, "prefix_token_sha256 does not match SHA256(le32(tok_hist))");
            goto fail;
        }
    }
    /* 7. last_h_nextn (always present) */
    if (mhsp_take(&r, pg->sz.nextn_elems * 4u, &pg->nextn) != 0) {
        mhsp_err(err, cap, "truncated last_h_nextn payload");
        goto fail;
    }
    if (mhsp_f32_span_finite(pg->nextn, pg->sz.nextn_elems) != 0) {
        mhsp_err(err, cap, "non-finite FP32 in last_h_nextn");
        goto fail;
    }
    if (r.off != r.len) {
        mhsp_err(err, cap, "trailing bytes after the MHSP payload");
        goto fail;
    }
    return 0;

fail:
    mhsp_page_free(pg);
    return -1;
}

int tripi_q4_mhsp_validate(const uint8_t *page, size_t len, const TriPiQ4MhspExpect *expect,
                           char *err, size_t err_cap) {
    MhspPage pg;
    if (mhsp_parse(page, len, expect, &pg, err, err_cap) != 0) return -1;
    mhsp_page_free(&pg);
    return 0;
}

/* ---- restore ---- */

static int mhsp_dst_check(const MhspPage *pg, TriPiQ4MhspView *dst, char *err, size_t cap) {
    if (!dst || !dst->layers || !dst->ple_conv || !dst->tok_hist || !dst->last_h_nextn) {
        mhsp_err(err, cap, "null destination view or buffer");
        return -1;
    }
    if (dst->n_rows != pg->n_rows) {
        mhsp_err(err, cap, "destination row count does not match the page");
        return -1;
    }
    if (dst->kv_cap < pg->env.n_pos) {
        mhsp_err(err, cap, "destination capacity is below the page n_pos");
        return -1;
    }
    for (uint32_t i = 0u; i < pg->n_rows; i++) {
        const MhspRow *row = &pg->rows[i];
        const TriPiQ4MhspLayer *L = &dst->layers[i];
        if ((row->presence & TRIPI_Q4_MHSP_PRESENCE_KV) != 0u && (!L->k_bytes || !L->v_bytes)) {
            mhsp_err(err, cap, "destination lacks KV buffers for a KV row");
            return -1;
        }
        if ((row->presence & TRIPI_Q4_MHSP_PRESENCE_INDEXER) != 0u &&
            (!L->idx_ring || !L->idx_pooled)) {
            mhsp_err(err, cap, "destination lacks indexer buffers for an indexer row");
            return -1;
        }
        if ((row->presence & TRIPI_Q4_MHSP_PRESENCE_CONV) != 0u && !L->conv_state) {
            mhsp_err(err, cap, "destination lacks a conv buffer for a conv row");
            return -1;
        }
        if ((row->presence & TRIPI_Q4_MHSP_PRESENCE_GDN) != 0u && !L->gdn_state) {
            mhsp_err(err, cap, "destination lacks a GDN buffer for a GDN row");
            return -1;
        }
    }
    return 0;
}

static void mhsp_get_f32_span(float *dst, const uint8_t *p, uint64_t elems) {
    if (elems == 0u) return;
#if defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__) && (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
    memcpy(dst, p, (size_t)elems * 4u);
#else
    for (uint64_t i = 0u; i < elems; i++) dst[i] = mhsp_rd_f32(p + i * 4u);
#endif
}

/* Decode GDN recurrent state already validated by mhsp_parse (zero redundant checks). */
static void mhsp_decode_validated_gdn(const uint8_t *src, uint64_t n_elems,
                                      TriPiHybridRecurrentQuant rq, float *dst) {
    if (n_elems == 0u) return;
    if (rq == TRIPI_HYBRID_RECURRENT_FP32) {
        mhsp_get_f32_span(dst, src, n_elems);
        return;
    }
    if (rq == TRIPI_HYBRID_RECURRENT_BF16) {
        for (uint64_t i = 0u; i < n_elems; i++) {
            uint16_t bits = mhsp_rd_u16(src + i * 2u);
            dst[i] = tripi_hs_bits_f32(((uint32_t)bits) << 16);
        }
        return;
    }
    /* TRIPI_HYBRID_RECURRENT_INT8_G32 */
    uint64_t cursor = 0u;
    uint64_t out_pos = 0u;
    uint64_t rem = n_elems;
    while (rem > 0u) {
        uint64_t glen = (rem < (uint64_t)TRIPI_HYBRID_GROUP_SIZE)
                      ? rem : (uint64_t)TRIPI_HYBRID_GROUP_SIZE;
        uint16_t sb = mhsp_rd_u16(src + cursor);
        cursor += 2u;
        float sc = 0.0f;
        (void)tripi_hs_f16_to_f32_finite(sb, &sc);
        const int8_t *qs = (const int8_t *)(src + cursor);
        float *out = dst + out_pos;
        for (uint64_t j = 0u; j < glen; j++) {
            out[j] = (float)qs[j] * sc;
        }
        cursor  += glen;
        out_pos += glen;
        rem     -= glen;
    }
}

int tripi_q4_mhsp_restore(const uint8_t *page, size_t len, const TriPiQ4MhspExpect *expect,
                          TriPiQ4MhspView *dst, char *err, size_t err_cap) {
    MhspPage pg;
    if (mhsp_parse(page, len, expect, &pg, err, err_cap) != 0) return -1;
    if (mhsp_dst_check(&pg, dst, err, err_cap) != 0) {
        mhsp_page_free(&pg);
        return -1;
    }

    /* Every invariant passed: mutate the destination. */
    for (uint32_t i = 0u; i < pg.n_rows; i++) {
        const MhspRow *row = &pg.rows[i];
        TriPiQ4MhspLayer *L = &dst->layers[i];
        L->layer_id    = row->layer_id;
        L->layer_type  = row->layer_type;
        L->presence    = row->presence;
        L->pool_stride = row->pool_stride;

        if ((row->presence & TRIPI_Q4_MHSP_PRESENCE_KV) != 0u) {
            memcpy(L->k_bytes, row->k, (size_t)pg.sz.kv_bytes);
            memcpy(L->v_bytes, row->v, (size_t)pg.sz.kv_bytes);
        } else if (L->k_bytes && L->v_bytes) {
            /* Clear exactly the restored prefix; dst buffers are indexed by position. */
            memset(L->k_bytes, 0, (size_t)pg.sz.kv_bytes);
            memset(L->v_bytes, 0, (size_t)pg.sz.kv_bytes);
        }

        const uint64_t pooled = (uint64_t)row->n_pool * (uint64_t)pg.geom.idx_hd;
        if ((row->presence & TRIPI_Q4_MHSP_PRESENCE_INDEXER) != 0u) {
            mhsp_get_f32_span(L->idx_ring, row->ring, pg.sz.ring_elems);
            mhsp_get_f32_span(L->idx_pooled, row->pool, pooled);
        } else {
            if (L->idx_ring) memset(L->idx_ring, 0, (size_t)pg.sz.ring_elems * sizeof(float));
            if (L->idx_pooled) memset(L->idx_pooled, 0, (size_t)pooled * sizeof(float));
        }

        if ((row->presence & TRIPI_Q4_MHSP_PRESENCE_CONV) != 0u) {
            mhsp_get_f32_span(L->conv_state, row->conv, pg.sz.conv_elems);
        } else if (L->conv_state) {
            memset(L->conv_state, 0, (size_t)pg.sz.conv_elems * sizeof(float));
        }
        if ((row->presence & TRIPI_Q4_MHSP_PRESENCE_GDN) != 0u) {
            mhsp_decode_validated_gdn(row->gdn, pg.sz.gdn_elems, pg.rquant, L->gdn_state);
        } else if (L->gdn_state) {
            memset(L->gdn_state, 0, (size_t)pg.sz.gdn_elems * sizeof(float));
        }
    }

    mhsp_get_f32_span(dst->ple_conv, pg.ple, pg.sz.ple_elems);
#if defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__) && (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
    if (pg.env.n_pos > 0u) {
        memcpy(dst->tok_hist, pg.tok, (size_t)pg.env.n_pos * 4u);
    }
#else
    for (uint32_t i = 0u; i < pg.env.n_pos; i++) {
        dst->tok_hist[i] = (int32_t)mhsp_rd_u32(pg.tok + (size_t)i * 4u);
    }
#endif
    for (uint32_t i = pg.env.n_pos; i < dst->kv_cap; i++) dst->tok_hist[i] = -1;
    mhsp_get_f32_span(dst->last_h_nextn, pg.nextn, pg.sz.nextn_elems);

    dst->geom    = pg.geom;
    dst->n_pos   = pg.env.n_pos;
    dst->tmax    = pg.env.tmax;
    dst->mtp_pos = pg.env.n_pos;
    dst->mm_ext  = pg.mm_ext;
    memcpy(dst->model_fingerprint, pg.env.model_fingerprint, TRIPI_SHA256_BYTES);
    memcpy(dst->tokenizer_fingerprint, pg.env.tokenizer_fingerprint, TRIPI_SHA256_BYTES);
    memcpy(dst->adapter_fingerprint, pg.env.adapter_fingerprint, TRIPI_SHA256_BYTES);
    memcpy(dst->prefix_token_sha256, pg.env.prefix_token_sha256, TRIPI_SHA256_BYTES);

    mhsp_page_free(&pg);
    return 0;
}

int tripi_q4_mhsp_restore_qsa_only(const uint8_t *page, size_t len,
                                   const TriPiQ4MhspExpect *expect,
                                   TriPiQ4MhspView *dst, char *err, size_t err_cap) {
    MhspPage pg;
    if (mhsp_parse(page, len, expect, &pg, err, err_cap) != 0) return -1;
    if (mhsp_dst_check(&pg, dst, err, err_cap) != 0) {
        mhsp_page_free(&pg);
        return -1;
    }

    for (uint32_t i = 0u; i < pg.n_rows; i++) {
        const MhspRow *row = &pg.rows[i];
        TriPiQ4MhspLayer *L = &dst->layers[i];
        L->layer_id    = row->layer_id;
        L->layer_type  = row->layer_type;
        L->presence    = row->presence;
        L->pool_stride = row->pool_stride;

        const int is_qsa = (row->layer_type == TRIPI_Q4_MHSP_LAYER_TYPE_QSA);
        const uint64_t pooled = (uint64_t)row->n_pool * (uint64_t)pg.geom.idx_hd;

        if (is_qsa && (row->presence & TRIPI_Q4_MHSP_PRESENCE_KV) != 0u) {
            memcpy(L->k_bytes, row->k, (size_t)pg.sz.kv_bytes);
            memcpy(L->v_bytes, row->v, (size_t)pg.sz.kv_bytes);
        } else if (L->k_bytes && L->v_bytes) {
            memset(L->k_bytes, 0, (size_t)pg.sz.kv_bytes);
            memset(L->v_bytes, 0, (size_t)pg.sz.kv_bytes);
        }

        if (is_qsa && (row->presence & TRIPI_Q4_MHSP_PRESENCE_INDEXER) != 0u) {
            mhsp_get_f32_span(L->idx_ring, row->ring, pg.sz.ring_elems);
            mhsp_get_f32_span(L->idx_pooled, row->pool, pooled);
        } else {
            if (L->idx_ring) memset(L->idx_ring, 0, (size_t)pg.sz.ring_elems * sizeof(float));
            if (L->idx_pooled) memset(L->idx_pooled, 0, (size_t)pooled * sizeof(float));
        }

        /* No trunk recurrent state is restored: GDN state and conv state are zeroed. */
        if (L->conv_state) memset(L->conv_state, 0, (size_t)pg.sz.conv_elems * sizeof(float));
        if (L->gdn_state) memset(L->gdn_state, 0, (size_t)pg.sz.gdn_elems * sizeof(float));
    }

    memset(dst->ple_conv, 0, (size_t)pg.sz.ple_elems * sizeof(float));
    memset(dst->last_h_nextn, 0, (size_t)pg.sz.nextn_elems * sizeof(float));
    for (uint32_t i = 0u; i < dst->kv_cap; i++) dst->tok_hist[i] = -1;

    dst->geom    = pg.geom;
    dst->n_pos   = pg.env.n_pos;
    dst->tmax    = pg.env.tmax;
    dst->mtp_pos = pg.env.n_pos;
    dst->mm_ext  = pg.mm_ext;
    memcpy(dst->model_fingerprint, pg.env.model_fingerprint, TRIPI_SHA256_BYTES);
    memcpy(dst->tokenizer_fingerprint, pg.env.tokenizer_fingerprint, TRIPI_SHA256_BYTES);
    memcpy(dst->adapter_fingerprint, pg.env.adapter_fingerprint, TRIPI_SHA256_BYTES);
    memcpy(dst->prefix_token_sha256, pg.env.prefix_token_sha256, TRIPI_SHA256_BYTES);

    mhsp_page_free(&pg);
    return 0;
}

int tripi_q4_mhsp_read_tok_hist(const uint8_t *page,
                                size_t len,
                                int32_t *out_ids,
                                uint32_t cap,
                                uint32_t *out_n_pos,
                                char *err,
                                size_t err_cap) {
    if (out_n_pos) *out_n_pos = 0u;
    if (!page || !out_ids) {
        mhsp_err(err, err_cap, "null page or tok_hist output buffer");
        return -1;
    }
    TriPiHybridEnvelope env;
    if (tripi_hybrid_envelope_parse(page, len, &env, err, err_cap) != TRIPI_HYBRID_OK) return -1;
    if (env.family != TRIPI_HYBRID_FAMILY_QWEN4) {
        mhsp_err(err, err_cap, "page magic is not MHSP");
        return -1;
    }
    const bool is_v3 = (env.version == (uint16_t)TRIPI_HYBRID_VERSION_V3);
    const uint32_t expect_hdr = is_v3 ? TRIPI_Q4_MHSP_HEADER_BYTES_V3 : TRIPI_Q4_MHSP_HEADER_BYTES;
    if (env.header_bytes != expect_hdr || len < (size_t)expect_hdr) {
        mhsp_err(err, err_cap, "unexpected MHSP header_bytes");
        return -1;
    }
    if (cap < env.n_pos) {
        mhsp_err(err, err_cap, "tok_hist output capacity smaller than n_pos");
        return -1;
    }
    const uint8_t *fh = page + TRIPI_HYBRID_ENVELOPE_BYTES;
    const uint32_t hidden = mhsp_rd_u32(fh + 0);
    const uint32_t hc     = mhsp_rd_u32(fh + 36);
    const uint32_t vocab  = mhsp_rd_u32(fh + 68);
    if (hidden == 0u || hc == 0u || vocab == 0u) {
        mhsp_err(err, err_cap, "invalid MHSP geometry for tok_hist extraction");
        return -1;
    }
    uint64_t nextn_elems = 0u, nextn_bytes = 0u, tok_bytes = 0u, tail_bytes = 0u;
    if (mhsp_mul((uint64_t)hc, (uint64_t)hidden, &nextn_elems) != 0 ||
        mhsp_mul(nextn_elems, 4u, &nextn_bytes) != 0 ||
        mhsp_mul((uint64_t)env.n_pos, 4u, &tok_bytes) != 0 ||
        mhsp_add(nextn_bytes, tok_bytes, &tail_bytes) != 0 ||
        tail_bytes > (uint64_t)env.payload_bytes) {
        mhsp_err(err, err_cap, "MHSP payload too short for tok_hist and last_h_nextn");
        return -1;
    }
    const uint8_t *tok_p = page + (len - (size_t)tail_bytes);
    uint8_t got_sha[TRIPI_SHA256_BYTES];
    TriPiSha256 shac;
    tripi_sha256_init(&shac);
    tripi_sha256_update(&shac, tok_p, (size_t)tok_bytes);
    tripi_sha256_final(&shac, got_sha);
    if (!tripi_hybrid_ct_eq32(got_sha, env.prefix_token_sha256)) {
        mhsp_err(err, err_cap, "MHSP tok_hist does not match prefix_token_sha256");
        return -1;
    }
    for (uint32_t i = 0u; i < env.n_pos; i++) {
        int32_t tid = (int32_t)mhsp_rd_u32(tok_p + (size_t)i * 4u);
        if (tid < 0 || (uint64_t)tid >= (uint64_t)vocab) {
            mhsp_err(err, err_cap, "MHSP tok_hist id outside [0, vocab)");
            return -1;
        }
        out_ids[i] = tid;
    }
    if (out_n_pos) *out_n_pos = env.n_pos;
    return 0;
}