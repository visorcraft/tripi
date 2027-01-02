#include "tripi_qwen4_mhsp.h"
#include "tripi_hybrid_cache.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/*
 * Host unit test for the Qwen4 `MHSP` v1 pure-C codec.
 * ASan + UBSan + LSan, x86_64 host, no architecture-specific code.
 */

static int g_failures = 0;

#define CHECK(cond, msg)                                                              \
    do {                                                                              \
        if (!(cond)) {                                                                \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, (msg));           \
            g_failures++;                                                             \
        }                                                                             \
    } while (0)

#define ENV_BYTES   152u
#define FHDR_BYTES  76u
#define HDR_BYTES   (ENV_BYTES + FHDR_BYTES)
#define ROW_BYTES   16u
#define RING_ENTRIES 64u

typedef struct {
    TriPiQ4MhspView  v;
    TriPiQ4MhspLayer layers[3];
    uint8_t         *k[3];
    uint8_t         *vb[3];
    float           *ring[3];
    float           *pool[3];
    float           *conv[3];
    float           *gdn[3];
    float           *ple;
    int32_t         *tok;
    float           *nextn;
    TriPiQ4MhspSizes  sz;
    uint32_t          kv_cap;
} Fixture;

static TriPiQ4MhspGeometry make_geom(int has_mtp, int kv_type) {
    TriPiQ4MhspGeometry g;
    memset(&g, 0, sizeof(g));
    g.hidden     = 4;
    g.n_layers   = 2;
    g.n_qsa      = 1;
    g.n_gdn      = 1;
    g.n_kv_heads = 2;
    g.head_dim   = 64;
    g.idx_hd     = 2;
    g.idx_kpool  = 2;
    g.ple_index  = 0;
    g.hc         = 2;
    g.gdn_nk     = 1;
    g.gdn_nv     = 1;
    g.gdn_dk     = 2;
    g.gdn_dv     = 2;
    g.gdn_dconv  = 3;
    g.ple_conv_k = 2;
    g.ple_ngram  = 2;
    g.vocab      = 100;
    g.kv_type    = (uint8_t)kv_type;
    g.has_mtp    = (uint8_t)has_mtp;
    return g;
}

static void *xalloc(size_t n) {
    void *p = calloc(1u, n ? n : 1u);
    if (!p) {
        fprintf(stderr, "oom\n");
        exit(2);
    }
    return p;
}

/* Independent layout mirror: byte offsets the page must use. */
typedef struct {
    size_t rows, kv, idx, gdn, ple, tok, nextn, total;
    size_t kv_total, idx_total, gdn_total;
} Layout;

static Layout layout_of(const TriPiQ4MhspGeometry *g, const TriPiQ4MhspSizes *sz,
                        uint32_t n_pos, const TriPiQ4MhspLayer *layers, uint32_t n_rows) {
    Layout L;
    memset(&L, 0, sizeof(L));
    L.rows = HDR_BYTES;
    L.kv   = L.rows + (size_t)n_rows * ROW_BYTES;
    for (uint32_t i = 0; i < n_rows; i++) {
        if (layers[i].presence & TRIPI_Q4_MHSP_PRESENCE_KV) L.kv_total += 2u * (size_t)sz->kv_bytes;
    }
    L.idx = L.kv + L.kv_total;
    for (uint32_t i = 0; i < n_rows; i++) {
        if (layers[i].presence & TRIPI_Q4_MHSP_PRESENCE_INDEXER) {
            uint64_t pooled = (uint64_t)(n_pos / layers[i].pool_stride) * g->idx_hd;
            L.idx_total += (size_t)sz->ring_elems * 4u + (size_t)pooled * 4u;
        }
    }
    L.gdn = L.idx + L.idx_total;
    for (uint32_t i = 0; i < n_rows; i++) {
        if (layers[i].presence & TRIPI_Q4_MHSP_PRESENCE_CONV) L.gdn_total += (size_t)sz->conv_elems * 4u;
        if (layers[i].presence & TRIPI_Q4_MHSP_PRESENCE_GDN) L.gdn_total += (size_t)sz->gdn_elems * 4u;
    }
    L.ple   = L.gdn + L.gdn_total;
    L.tok   = L.ple + (size_t)sz->ple_elems * 4u;
    L.nextn = L.tok + (size_t)n_pos * 4u;
    L.total = L.nextn + (size_t)sz->nextn_elems * 4u;
    return L;
}

static void fixture_init(Fixture *f, uint32_t n_pos, int has_mtp, int kv_type) {
    memset(f, 0, sizeof(*f));
    f->v.geom   = make_geom(has_mtp, kv_type);
    f->v.n_pos  = n_pos;
    f->v.tmax   = 128;
    f->v.mtp_pos = n_pos;
    f->kv_cap   = n_pos + 3u;
    f->v.kv_cap = f->kv_cap;
    f->v.n_rows = f->v.geom.n_layers + f->v.geom.has_mtp;
    f->v.layers = f->layers;
    CHECK(tripi_q4_mhsp_derive(&f->v.geom, n_pos, &f->sz, NULL, 0) == 0, "derive");

    memset(f->v.model_fingerprint, 0x11, TRIPI_SHA256_BYTES);
    memset(f->v.tokenizer_fingerprint, 0x22, TRIPI_SHA256_BYTES);
    memset(f->v.adapter_fingerprint, 0x33, TRIPI_SHA256_BYTES);
    memset(f->v.prefix_token_sha256, 0x44, TRIPI_SHA256_BYTES);

    for (uint32_t i = 0; i < f->v.n_rows; i++) {
        TriPiQ4MhspLayer *L = &f->layers[i];
        L->layer_id = (uint16_t)i;
        if (i == 0) {
            L->layer_type  = TRIPI_Q4_MHSP_LAYER_TYPE_QSA;
            L->presence    = TRIPI_Q4_MHSP_PRESENCE_KV | TRIPI_Q4_MHSP_PRESENCE_INDEXER;
            L->pool_stride = 2;
        } else if (i == 1) {
            L->layer_type  = TRIPI_Q4_MHSP_LAYER_TYPE_GDN;
            L->presence    = TRIPI_Q4_MHSP_PRESENCE_CONV | TRIPI_Q4_MHSP_PRESENCE_GDN;
            L->pool_stride = 1;
        } else {
            L->layer_type  = TRIPI_Q4_MHSP_LAYER_TYPE_MTP;
            L->presence    = TRIPI_Q4_MHSP_PRESENCE_KV;
            L->pool_stride = 1;
        }
        const uint64_t pooled = (uint64_t)(n_pos / L->pool_stride) * f->v.geom.idx_hd;
        if (L->presence & TRIPI_Q4_MHSP_PRESENCE_KV) {
            f->k[i]  = (uint8_t *)xalloc((size_t)f->sz.kv_bytes);
            f->vb[i] = (uint8_t *)xalloc((size_t)f->sz.kv_bytes);
            L->k_bytes = f->k[i];
            L->v_bytes = f->vb[i];
        }
        if (L->presence & TRIPI_Q4_MHSP_PRESENCE_INDEXER) {
            f->ring[i] = (float *)xalloc((size_t)f->sz.ring_elems * sizeof(float));
            f->pool[i] = (float *)xalloc((size_t)pooled * sizeof(float));
            L->idx_ring   = f->ring[i];
            L->idx_pooled = f->pool[i];
        }
        if (L->presence & TRIPI_Q4_MHSP_PRESENCE_CONV) {
            f->conv[i] = (float *)xalloc((size_t)f->sz.conv_elems * sizeof(float));
            L->conv_state = f->conv[i];
        }
        if (L->presence & TRIPI_Q4_MHSP_PRESENCE_GDN) {
            f->gdn[i] = (float *)xalloc((size_t)f->sz.gdn_elems * sizeof(float));
            L->gdn_state = f->gdn[i];
        }
    }
    f->ple   = (float *)xalloc((size_t)f->sz.ple_elems * sizeof(float));
    f->tok   = (int32_t *)xalloc((size_t)f->kv_cap * sizeof(int32_t));
    f->nextn = (float *)xalloc((size_t)f->sz.nextn_elems * sizeof(float));
    f->v.ple_conv      = f->ple;
    f->v.tok_hist      = f->tok;
    f->v.last_h_nextn  = f->nextn;
    tripi_hybrid_prefix_token_sha256(f->tok, f->v.n_pos, f->v.prefix_token_sha256);
}

static void fixture_free(Fixture *f) {
    for (int i = 0; i < 3; i++) {
        free(f->k[i]); free(f->vb[i]); free(f->ring[i]); free(f->pool[i]);
        free(f->conv[i]); free(f->gdn[i]);
    }
    free(f->ple); free(f->tok); free(f->nextn);
    memset(f, 0, sizeof(*f));
}

/* Deterministic, finite, distinguishable content. */
static void fixture_fill(Fixture *f, unsigned seed) {
    for (uint32_t i = 0; i < f->v.n_rows; i++) {
        TriPiQ4MhspLayer *L = &f->layers[i];
        if (L->k_bytes) {
            if (f->v.geom.kv_type == TRIPI_Q4_MHSP_KV_TYPE_F16) {
                for (size_t b = 0; b + 1u < (size_t)f->sz.kv_bytes; b += 2u) {
                    uint8_t lo_k = (uint8_t)((seed + 7u * i + b) & 0xFFu);
                    uint8_t hi_k = (uint8_t)(((seed + 7u * i + b + 1u) & 0x3Bu) | 0x04u); /* finite FP16 exponent [1..14] */
                    uint8_t lo_v = (uint8_t)((seed + 13u * i + b * 3u) & 0xFFu);
                    uint8_t hi_v = (uint8_t)(((seed + 13u * i + (b + 1u) * 3u) & 0x3Bu) | 0x04u);
                    L->k_bytes[b] = lo_k; L->k_bytes[b + 1u] = hi_k;
                    L->v_bytes[b] = lo_v; L->v_bytes[b + 1u] = hi_v;
                }
            } else {
                for (size_t b = 0; b < (size_t)f->sz.kv_bytes; b++) {
                    size_t off = b % 34u;
                    uint8_t kv_k = (uint8_t)((seed + 7u * i + b) & 0xFFu);
                    uint8_t kv_v = (uint8_t)((seed + 13u * i + b * 3u) & 0xFFu);
                    if (off == 1u) {
                        kv_k = (uint8_t)((kv_k & 0x3Bu) | 0x04u); /* finite Q8_0 FP16 scale */
                        kv_v = (uint8_t)((kv_v & 0x3Bu) | 0x04u);
                    }
                    L->k_bytes[b] = kv_k;
                    L->v_bytes[b] = kv_v;
                }
            }
        }
        if (L->idx_ring) {
            const uint64_t pooled = (uint64_t)(f->v.n_pos / L->pool_stride) * f->v.geom.idx_hd;
            for (uint64_t e = 0; e < f->sz.ring_elems; e++) {
                L->idx_ring[e] = (float)(seed + i) * 0.25f + (float)e * 0.5f;
            }
            for (uint64_t e = 0; e < pooled; e++) {
                L->idx_pooled[e] = (float)(seed + i) * -0.125f + (float)e * 0.75f;
            }
        }
        if (L->conv_state) {
            for (uint64_t e = 0; e < f->sz.conv_elems; e++) L->conv_state[e] = (float)e * 1.5f - 3.0f;
        }
        if (L->gdn_state) {
            for (uint64_t e = 0; e < f->sz.gdn_elems; e++) L->gdn_state[e] = (float)e * -0.5f + 2.0f;
        }
    }
    for (uint64_t e = 0; e < f->sz.ple_elems; e++) f->ple[e] = (float)e * 0.375f + 1.0f;
    for (uint64_t e = 0; e < f->sz.nextn_elems; e++) f->nextn[e] = (float)e * -0.25f + 4.0f;
    for (uint32_t i = 0; i < f->kv_cap; i++) {
        f->tok[i] = (i < f->v.n_pos) ? (int32_t)((seed + i) % f->v.geom.vocab) : 12345;
    }
    tripi_hybrid_prefix_token_sha256(f->tok, f->v.n_pos, f->v.prefix_token_sha256);
}

static void fixture_expect(const Fixture *f, TriPiQ4MhspExpect *e) {
    memset(e, 0, sizeof(*e));
    e->geom = f->v.geom;
    e->tmax = f->v.tmax;
    memcpy(e->model_fingerprint, f->v.model_fingerprint, TRIPI_SHA256_BYTES);
    memcpy(e->tokenizer_fingerprint, f->v.tokenizer_fingerprint, TRIPI_SHA256_BYTES);
    memcpy(e->adapter_fingerprint, f->v.adapter_fingerprint, TRIPI_SHA256_BYTES);
    e->check_adapter = 1;
}

static int fixture_same_state(const Fixture *a, const Fixture *b, uint32_t n_pos) {
    for (uint32_t i = 0; i < a->v.n_rows; i++) {
        const TriPiQ4MhspLayer *A = &a->layers[i];
        const TriPiQ4MhspLayer *B = &b->layers[i];
        if (A->presence != B->presence || A->layer_type != B->layer_type ||
            A->pool_stride != B->pool_stride || A->layer_id != B->layer_id) return 0;
        if (A->k_bytes && memcmp(A->k_bytes, B->k_bytes, (size_t)a->sz.kv_bytes) != 0) return 0;
        if (A->v_bytes && memcmp(A->v_bytes, B->v_bytes, (size_t)a->sz.kv_bytes) != 0) return 0;
        if (A->idx_ring) {
            const uint64_t pooled = (uint64_t)(n_pos / A->pool_stride) * a->v.geom.idx_hd;
            if (memcmp(A->idx_ring, B->idx_ring, (size_t)a->sz.ring_elems * sizeof(float)) != 0) return 0;
            if (memcmp(A->idx_pooled, B->idx_pooled, (size_t)pooled * sizeof(float)) != 0) return 0;
        }
        if (A->conv_state &&
            memcmp(A->conv_state, B->conv_state, (size_t)a->sz.conv_elems * sizeof(float)) != 0) return 0;
        if (A->gdn_state &&
            memcmp(A->gdn_state, B->gdn_state, (size_t)a->sz.gdn_elems * sizeof(float)) != 0) return 0;
    }
    if (memcmp(a->ple, b->ple, (size_t)a->sz.ple_elems * sizeof(float)) != 0) return 0;
    if (memcmp(a->nextn, b->nextn, (size_t)a->sz.nextn_elems * sizeof(float)) != 0) return 0;
    if (memcmp(a->tok, b->tok, (size_t)n_pos * sizeof(int32_t)) != 0) return 0;
    return 1;
}

static uint8_t *capture(const Fixture *src, size_t *out_len) {
    char err[160];
    size_t need = tripi_q4_mhsp_size(&src->v, err, sizeof(err));
    CHECK(need > 0u, "size");
    if (need == 0u) return NULL;
    uint8_t *page = (uint8_t *)xalloc(need);
    size_t   got  = 0u;
    CHECK(tripi_q4_mhsp_serialize(&src->v, page, need, &got, err, sizeof(err)) == 0, "serialize");
    CHECK(got == need, "serialize length matches size");
    *out_len = got;
    return page;
}

/* ---- tests ---- */

static void test_roundtrip(uint32_t n_pos, int has_mtp, int kv_type) {
    Fixture src, dst;
    fixture_init(&src, n_pos, has_mtp, kv_type);
    fixture_init(&dst, n_pos, has_mtp, kv_type);
    fixture_fill(&src, 3u);
    fixture_fill(&dst, 99u);

    size_t   len  = 0u;
    uint8_t *page = capture(&src, &len);
    CHECK(page != NULL, "capture");
    if (!page) { fixture_free(&src); fixture_free(&dst); return; }

    TriPiQ4MhspExpect exp;
    fixture_expect(&src, &exp);
    char err[160];
    CHECK(tripi_q4_mhsp_validate(page, len, &exp, err, sizeof(err)) == 0, "validate accepts page");

    CHECK(tripi_q4_mhsp_restore(page, len, &exp, &dst.v, err, sizeof(err)) == 0, "restore");
    CHECK(dst.v.n_pos == n_pos, "dst n_pos");
    CHECK(dst.v.mtp_pos == n_pos, "dst mtp_pos == n_pos");
    CHECK(fixture_same_state(&src, &dst, n_pos), "bit-exact round trip");
    for (uint32_t i = n_pos; i < dst.kv_cap; i++) {
        CHECK(dst.tok[i] == -1, "unused tok_hist entry is -1");
    }

    /* Re-serializing the restored slot must reproduce the page byte-for-byte. */
    size_t   len2  = 0u;
    uint8_t *page2 = capture(&dst, &len2);
    CHECK(page2 != NULL && len2 == len && memcmp(page, page2, len) == 0, "re-encode is identical");
    free(page2);

    /* Layout: header_bytes, payload_bytes, and the always-present last_h_nextn tail. */
    Layout L = layout_of(&src.v.geom, &src.sz, n_pos, src.layers, src.v.n_rows);
    CHECK(L.total == len, "layout total matches page length");
    CHECK(page[0] == 'M' && page[1] == 'H' && page[2] == 'S' && page[3] == 'P', "magic");
    uint32_t header_bytes  = (uint32_t)page[8] | ((uint32_t)page[9] << 8) |
                             ((uint32_t)page[10] << 16) | ((uint32_t)page[11] << 24);
    uint32_t payload_bytes = (uint32_t)page[12] | ((uint32_t)page[13] << 8) |
                             ((uint32_t)page[14] << 16) | ((uint32_t)page[15] << 24);
    CHECK(header_bytes == HDR_BYTES, "header_bytes == 228");
    CHECK((size_t)header_bytes + (size_t)payload_bytes == len, "header + payload == len");
    CHECK(L.nextn + (size_t)src.sz.nextn_elems * 4u == len, "last_h_nextn is the page tail");
    CHECK(src.sz.nextn_elems == (uint64_t)src.v.geom.hc * src.v.geom.hidden,
          "last_h_nextn element count");
    if (kv_type == TRIPI_Q4_MHSP_KV_TYPE_Q8_0) {
        CHECK(src.sz.head_bytes == (uint64_t)(src.v.geom.head_dim / 32u) * 34u, "Q8_0 head bytes");
    } else {
        CHECK(src.sz.head_bytes == (uint64_t)src.v.geom.head_dim * 2u, "F16 head bytes");
    }

    free(page);
    fixture_free(&src);
    fixture_free(&dst);
}

static void test_sparse_threshold(void) {
    /* Crossing the dense/sparse indexer threshold must still carry the exact ring + pooled keys. */
    const uint32_t idx_top_k = 8u, kpool = 2u;
    const uint32_t n_pos = idx_top_k + kpool; /* > idx_top_k + kpool - 1 */
    CHECK(n_pos > idx_top_k + kpool - 1u, "sparse threshold crossed");

    Fixture src, dst;
    fixture_init(&src, n_pos, 1, TRIPI_Q4_MHSP_KV_TYPE_F16);
    fixture_init(&dst, n_pos, 1, TRIPI_Q4_MHSP_KV_TYPE_F16);
    fixture_fill(&src, 11u);
    fixture_fill(&dst, 77u);

    size_t   len  = 0u;
    uint8_t *page = capture(&src, &len);
    CHECK(page != NULL, "capture sparse");
    if (page) {
        TriPiQ4MhspExpect exp;
        fixture_expect(&src, &exp);
        char err[160];
        CHECK(tripi_q4_mhsp_restore(page, len, &exp, &dst.v, err, sizeof(err)) == 0, "restore sparse");
        const uint64_t pooled = (uint64_t)(n_pos / src.layers[0].pool_stride) * src.v.geom.idx_hd;
        CHECK(pooled == (uint64_t)(n_pos / kpool) * src.v.geom.idx_hd, "pooled key count");
        CHECK(memcmp(src.ring[0], dst.ring[0], (size_t)src.sz.ring_elems * sizeof(float)) == 0,
              "exact indexer ring");
        CHECK(memcmp(src.pool[0], dst.pool[0], (size_t)pooled * sizeof(float)) == 0,
              "exact pooled indexer keys");
        free(page);
    }
    fixture_free(&src);
    fixture_free(&dst);
}

static void put_f32(uint8_t *p, float f) {
    uint32_t bits;
    memcpy(&bits, &f, sizeof(bits));
    p[0] = (uint8_t)(bits & 0xFFu);
    p[1] = (uint8_t)((bits >> 8) & 0xFFu);
    p[2] = (uint8_t)((bits >> 16) & 0xFFu);
    p[3] = (uint8_t)((bits >> 24) & 0xFFu);
}

static void put_u32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

/* One fail-closed case: a mutated page must be rejected by validate and by restore,
 * and restore must leave the destination untouched. */
static void expect_reject(const uint8_t *page, size_t len, const Fixture *src,
                          const char *what) {
    TriPiQ4MhspExpect exp;
    fixture_expect(src, &exp);

    Fixture dst;
    fixture_init(&dst, src->v.n_pos, src->v.geom.has_mtp, src->v.geom.kv_type);
    fixture_fill(&dst, 42u);

    char err[160];
    err[0] = '\0';
    int v = tripi_q4_mhsp_validate(page, len, &exp, err, sizeof(err));
    if (v == 0) {
        fprintf(stderr, "FAIL: %s was accepted\n", what);
        g_failures++;
    }
    int r = tripi_q4_mhsp_restore(page, len, &exp, &dst.v, err, sizeof(err));
    if (r == 0) {
        fprintf(stderr, "FAIL: %s was restored\n", what);
        g_failures++;
    }
    /* Destination must be byte-identical to the pre-restore sentinel fill. */
    Fixture ref;
    fixture_init(&ref, src->v.n_pos, src->v.geom.has_mtp, src->v.geom.kv_type);
    fixture_fill(&ref, 42u);
    if (!fixture_same_state(&ref, &dst, src->v.n_pos)) {
        fprintf(stderr, "FAIL: %s mutated the destination before validating\n", what);
        g_failures++;
    }
    CHECK(dst.v.n_pos == src->v.n_pos && dst.v.mtp_pos == src->v.n_pos, "dst counters untouched");
    fixture_free(&ref);
    fixture_free(&dst);
}

static void test_fail_closed(void) {
    const uint32_t n_pos = 8u;
    Fixture src;
    fixture_init(&src, n_pos, 1, TRIPI_Q4_MHSP_KV_TYPE_F16);
    fixture_fill(&src, 5u);

    size_t   len  = 0u;
    uint8_t *page = capture(&src, &len);
    CHECK(page != NULL, "capture for mutations");
    if (!page) { fixture_free(&src); return; }

    Layout L = layout_of(&src.v.geom, &src.sz, n_pos, src.layers, src.v.n_rows);
    const size_t ring_off  = L.idx;                       /* row 0 indexer ring */
    const size_t pool_off  = ring_off + (size_t)src.sz.ring_elems * 4u;
    const size_t conv_off  = L.gdn;                       /* row 1 conv state */
    const size_t gdn_off   = conv_off + (size_t)src.sz.conv_elems * 4u;
    const size_t ple_off   = L.ple;
    const size_t tok_off   = L.tok;
    const size_t nextn_off = L.nextn;

    uint8_t *m = (uint8_t *)xalloc(len + 8u);

    memcpy(m, page, len); memcpy(m, "CHSP", 4u);
    expect_reject(m, len, &src, "CHSP magic");

    memcpy(m, page, len); m[4] = 2u; m[5] = 0u;
    expect_reject(m, len, &src, "version != 1");

    memcpy(m, page, len); m[6] = 1u; m[7] = 0u;
    expect_reject(m, len, &src, "flags != 0");

    memcpy(m, page, len); m[ENV_BYTES + 74] = 1u;
    expect_reject(m, len, &src, "family enable_thinking != 0");

    memcpy(m, page, len); m[ENV_BYTES + 75] = 1u;
    expect_reject(m, len, &src, "family reserved != 0");

    memcpy(m, page, len); put_u32(m + HDR_BYTES + 12, 1u);
    expect_reject(m, len, &src, "row reserved != 0");

    memcpy(m, page, len); put_u32(m + HDR_BYTES + 8, (n_pos / 2u) + 1u);
    expect_reject(m, len, &src, "n_pool != n_pos / pool_stride");

    memcpy(m, page, len); put_u32(m + HDR_BYTES + 4, 0u);
    expect_reject(m, len, &src, "pool_stride == 0");

    memcpy(m, page, len); m[HDR_BYTES + ROW_BYTES + 3] |= TRIPI_Q4_MHSP_PRESENCE_KV;
    expect_reject(m, len, &src, "KV bit on a GDN row");

    memcpy(m, page, len); m[HDR_BYTES + 3] |= 0x10u;
    expect_reject(m, len, &src, "unknown presence bit");

    memcpy(m, page, len); put_u32(m + tok_off, 0xFFFFFFFFu);
    expect_reject(m, len, &src, "tok_hist < 0");

    memcpy(m, page, len); put_u32(m + tok_off, src.v.geom.vocab);
    expect_reject(m, len, &src, "tok_hist >= vocab");

    memcpy(m, page, len); put_f32(m + ring_off, NAN);
    expect_reject(m, len, &src, "non-finite indexer ring");

    memcpy(m, page, len); put_f32(m + pool_off, INFINITY);
    expect_reject(m, len, &src, "non-finite pooled indexer key");

    memcpy(m, page, len); put_f32(m + conv_off, NAN);
    expect_reject(m, len, &src, "non-finite GDN conv state");

    memcpy(m, page, len); put_f32(m + gdn_off, -INFINITY);
    expect_reject(m, len, &src, "non-finite GDN state");

    memcpy(m, page, len); put_f32(m + ple_off, NAN);
    expect_reject(m, len, &src, "non-finite PLE conv state");

    memcpy(m, page, len); put_f32(m + nextn_off, NAN);
    expect_reject(m, len, &src, "non-finite last_h_nextn");

    memcpy(m, page, len); put_u32(m + 16, 0u);
    expect_reject(m, len, &src, "n_pos == 0");

    memcpy(m, page, len); put_u32(m + 16, src.v.tmax + 1u);
    expect_reject(m, len, &src, "n_pos > tmax");

    memcpy(m, page, len); put_u32(m + 20, src.v.tmax + 1u);
    expect_reject(m, len, &src, "tmax above the served tmax");

    memcpy(m, page, len); put_u32(m + 20, src.v.tmax - 1u);
    expect_reject(m, len, &src, "tmax below the served tmax");

    memcpy(m, page, len); put_u32(m + ENV_BYTES, 5u);
    expect_reject(m, len, &src, "geometry mismatch (hidden)");

    memcpy(m, page, len); m[24] ^= 0xFFu;
    expect_reject(m, len, &src, "model fingerprint mismatch");

    memcpy(m, page, len); m[56] ^= 0xFFu;
    expect_reject(m, len, &src, "tokenizer fingerprint mismatch");

    memcpy(m, page, len); m[88] ^= 0xFFu;
    expect_reject(m, len, &src, "adapter fingerprint mismatch");

    expect_reject(page, len - 1u, &src, "truncated page");
    expect_reject(page, len - (size_t)src.sz.nextn_elems * 4u, &src, "truncated last_h_nextn");

    memcpy(m, page, len); m[len] = 0u;
    expect_reject(m, len + 1u, &src, "trailing bytes");

    memcpy(m, page, len); memset(m + len, 0, 4u); put_u32(m + 12, (uint32_t)(len - HDR_BYTES + 4u));
    expect_reject(m, len + 4u, &src, "trailing bytes inside the declared payload");

    memcpy(m, page, len); put_u32(m + 8, HDR_BYTES + 4u);
    expect_reject(m, len, &src, "header_bytes != 228");

    free(m);
    free(page);
    fixture_free(&src);
}

static void test_capture_failures(void) {
    const uint32_t n_pos = 8u;
    Fixture src;
    fixture_init(&src, n_pos, 1, TRIPI_Q4_MHSP_KV_TYPE_F16);
    fixture_fill(&src, 9u);

    char   err[160];
    size_t need = tripi_q4_mhsp_size(&src.v, err, sizeof(err));
    uint8_t *buf = (uint8_t *)xalloc(need);
    size_t   got = 0u;

    src.v.mtp_pos = n_pos + 1u;
    CHECK(tripi_q4_mhsp_size(&src.v, err, sizeof(err)) == 0u, "size fails when mtp_pos != n_pos");
    CHECK(tripi_q4_mhsp_serialize(&src.v, buf, need, &got, err, sizeof(err)) != 0,
          "serialize fails when mtp_pos != n_pos");
    src.v.mtp_pos = n_pos;

    src.v.n_pos = 0u;
    CHECK(tripi_q4_mhsp_serialize(&src.v, buf, need, &got, err, sizeof(err)) != 0,
          "serialize fails when n_pos == 0");
    src.v.n_pos = n_pos;

    src.v.n_pos = src.v.tmax + 1u;
    CHECK(tripi_q4_mhsp_serialize(&src.v, buf, need, &got, err, sizeof(err)) != 0,
          "serialize fails when n_pos > tmax");
    src.v.n_pos = n_pos;

    src.tok[2] = -1;
    CHECK(tripi_q4_mhsp_serialize(&src.v, buf, need, &got, err, sizeof(err)) != 0,
          "serialize fails on tok_hist < 0");
    src.tok[2] = (int32_t)src.v.geom.vocab;
    CHECK(tripi_q4_mhsp_serialize(&src.v, buf, need, &got, err, sizeof(err)) != 0,
          "serialize fails on tok_hist >= vocab");
    src.tok[2] = (int32_t)src.v.geom.vocab - 1;
    tripi_hybrid_prefix_token_sha256(src.tok, src.v.n_pos, src.v.prefix_token_sha256);
    CHECK(tripi_q4_mhsp_serialize(&src.v, buf, need, &got, err, sizeof(err)) == 0,
          "tok_hist == vocab - 1 is legal");

    src.nextn[0] = NAN;
    CHECK(tripi_q4_mhsp_serialize(&src.v, buf, need, &got, err, sizeof(err)) != 0,
          "serialize fails on non-finite last_h_nextn");
    src.nextn[0] = 4.0f;

    src.ple[0] = INFINITY;
    CHECK(tripi_q4_mhsp_serialize(&src.v, buf, need, &got, err, sizeof(err)) != 0,
          "serialize fails on non-finite PLE conv");
    src.ple[0] = 1.0f;

    src.conv[1][0] = NAN;
    CHECK(tripi_q4_mhsp_serialize(&src.v, buf, need, &got, err, sizeof(err)) != 0,
          "serialize fails on non-finite GDN conv");
    src.conv[1][0] = 0.0f;

    src.gdn[1][0] = NAN;
    CHECK(tripi_q4_mhsp_serialize(&src.v, buf, need, &got, err, sizeof(err)) != 0,
          "serialize fails on non-finite GDN state");
    src.gdn[1][0] = 0.0f;

    src.ring[0][0] = NAN;
    CHECK(tripi_q4_mhsp_serialize(&src.v, buf, need, &got, err, sizeof(err)) != 0,
          "serialize fails on non-finite indexer ring");
    src.ring[0][0] = 0.0f;

    /* Q8_0 requires head_dim % 32 == 0 and must never silently fall back to F16. */
    TriPiQ4MhspGeometry bad = make_geom(1, TRIPI_Q4_MHSP_KV_TYPE_Q8_0);
    bad.head_dim = 48;
    TriPiQ4MhspSizes sz;
    CHECK(tripi_q4_mhsp_derive(&bad, n_pos, &sz, err, sizeof(err)) != 0,
          "Q8_0 head_dim % 32 != 0 fails closed");
    src.v.geom = bad;
    CHECK(tripi_q4_mhsp_size(&src.v, err, sizeof(err)) == 0u, "size fails for Q8_0 head_dim 48");
    CHECK(tripi_q4_mhsp_serialize(&src.v, buf, need, &got, err, sizeof(err)) != 0,
          "serialize fails for Q8_0 head_dim 48");

    /* Unknown kv_type fails closed as well. */
    src.v.geom = make_geom(1, 7);
    CHECK(tripi_q4_mhsp_size(&src.v, err, sizeof(err)) == 0u, "unknown kv_type fails closed");

    free(buf);
    fixture_free(&src);
}

static void test_qsa_only(void) {
    const uint32_t n_pos = 8u;
    Fixture src, dst;
    fixture_init(&src, n_pos, 1, TRIPI_Q4_MHSP_KV_TYPE_F16);
    fixture_init(&dst, n_pos, 1, TRIPI_Q4_MHSP_KV_TYPE_F16);
    fixture_fill(&src, 21u);
    fixture_fill(&dst, 64u);

    size_t   len  = 0u;
    uint8_t *page = capture(&src, &len);
    CHECK(page != NULL, "capture for qsa_only");
    if (page) {
        TriPiQ4MhspExpect exp;
        fixture_expect(&src, &exp);
        char err[160];
        CHECK(tripi_q4_mhsp_restore_qsa_only(page, len, &exp, &dst.v, err, sizeof(err)) == 0,
              "restore_qsa_only");

        const uint64_t pooled = (uint64_t)(n_pos / src.layers[0].pool_stride) * src.v.geom.idx_hd;
        CHECK(memcmp(src.k[0], dst.k[0], (size_t)src.sz.kv_bytes) == 0, "QSA K restored");
        CHECK(memcmp(src.vb[0], dst.vb[0], (size_t)src.sz.kv_bytes) == 0, "QSA V restored");
        CHECK(memcmp(src.ring[0], dst.ring[0], (size_t)src.sz.ring_elems * sizeof(float)) == 0,
              "exact indexer ring restored");
        CHECK(memcmp(src.pool[0], dst.pool[0], (size_t)pooled * sizeof(float)) == 0,
              "exact pooled indexer keys restored");

        for (uint64_t e = 0; e < src.sz.conv_elems; e++) {
            CHECK(dst.conv[1][e] == 0.0f, "GDN conv zeroed");
        }
        for (uint64_t e = 0; e < src.sz.gdn_elems; e++) {
            CHECK(dst.gdn[1][e] == 0.0f, "GDN state zeroed");
        }
        for (uint64_t e = 0; e < src.sz.ple_elems; e++) {
            CHECK(dst.ple[e] == 0.0f, "PLE conv zeroed");
        }
        for (uint64_t e = 0; e < src.sz.nextn_elems; e++) {
            CHECK(dst.nextn[e] == 0.0f, "last_h_nextn zeroed");
        }
        for (uint32_t i = 0; i < dst.kv_cap; i++) {
            CHECK(dst.tok[i] == -1, "every tok_hist entry is -1");
        }
        CHECK(dst.v.n_pos == n_pos && dst.v.mtp_pos == n_pos, "n_pos / mtp_pos set");
        free(page);
    }
    fixture_free(&src);
    fixture_free(&dst);
}

static void test_derive(void) {
    TriPiQ4MhspGeometry g = make_geom(1, TRIPI_Q4_MHSP_KV_TYPE_F16);
    TriPiQ4MhspSizes   sz;
    char err[160];
    CHECK(tripi_q4_mhsp_derive(&g, 8u, &sz, err, sizeof(err)) == 0, "derive");
    const uint64_t gdn_c = 2ull * g.gdn_nk * g.gdn_dk + (uint64_t)g.gdn_nv * g.gdn_dv;
    CHECK(gdn_c == 6u, "gdn_c");
    CHECK(sz.conv_elems == (uint64_t)(g.gdn_dconv - 1u) * gdn_c, "gdn_conv elements");
    CHECK(sz.gdn_elems == (uint64_t)g.gdn_nv * g.gdn_dk * g.gdn_dv, "gdn_state elements");
    CHECK(sz.ple_elems == (uint64_t)(g.ple_conv_k - 1u) * g.ple_ngram * g.hc * g.hidden,
          "ple_conv elements");
    CHECK(sz.nextn_elems == (uint64_t)g.hc * g.hidden, "nextn elements");
    CHECK(sz.kv_bytes == 8ull * g.n_kv_heads * g.head_dim * 2u, "F16 kv tensor bytes");
    CHECK(sz.ring_elems == RING_ENTRIES * (uint64_t)g.idx_hd, "ring elements");

    TriPiQ4MhspGeometry q8 = make_geom(1, TRIPI_Q4_MHSP_KV_TYPE_Q8_0);
    CHECK(tripi_q4_mhsp_derive(&q8, 8u, &sz, err, sizeof(err)) == 0, "derive Q8_0");
    CHECK(sz.head_bytes == (uint64_t)(q8.head_dim / 32u) * 34u, "Q8_0 head bytes");
}

/* ---- control-plane admission: rejected pages never enter the cache ---- */

static int q4_page_validator(void *user, const uint8_t *page, size_t len,
                             char *err, size_t err_cap) {
    const Fixture *src = (const Fixture *)user;
    if (!src) return -1;
    TriPiQ4MhspExpect exp;
    fixture_expect(src, &exp);
    return tripi_q4_mhsp_validate(page, len, &exp, err, err_cap);
}

/* Mirrors the load-route contract: admit first, store only on success. */
static TriPiHybridStatus admit_and_store(TriPiHybridCache *cache, const char *handle,
                                         const uint8_t *page, size_t len,
                                         TriPiHybridFamily family,
                                         const TriPiHybridFingerprintPolicy *pol,
                                         const TriPiHybridPageValidator *validator,
                                         char *err, size_t err_cap) {
    TriPiHybridEnvelope env;
    memset(&env, 0, sizeof(env));
    TriPiHybridStatus st = tripi_hybrid_admit_page(page, len, family, pol, validator,
                                                   &env, err, err_cap);
    if (st != TRIPI_HYBRID_OK) return st; /* rejected pages never reach the cache */
    TriPiHybridPageInfo info;
    memset(&info, 0, sizeof(info));
    return tripi_hybrid_cache_put(cache, "t1", handle, page, len, family, pol, &info,
                                  err, err_cap);
}

static void test_admission_never_caches(void) {
    const uint32_t n_pos = 8u;
    Fixture src;
    fixture_init(&src, n_pos, 1, TRIPI_Q4_MHSP_KV_TYPE_F16);
    fixture_fill(&src, 5u);

    size_t   len  = 0u;
    uint8_t *page = capture(&src, &len);
    CHECK(page != NULL, "capture for admission");
    if (!page) { fixture_free(&src); return; }

    char mhex[TRIPI_SHA256_HEX], thex[TRIPI_SHA256_HEX], ahex[TRIPI_SHA256_HEX];
    tripi_sha256_hex(src.v.model_fingerprint, mhex);
    tripi_sha256_hex(src.v.tokenizer_fingerprint, thex);
    tripi_sha256_hex(src.v.adapter_fingerprint, ahex);

    TriPiHybridFingerprintPolicy pol;
    pol.model_fingerprint_hex     = mhex;
    pol.tokenizer_fingerprint_hex = thex;
    pol.adapter_fingerprint_hex   = ahex;

    TriPiHybridPageValidator validator;
    validator.validate = q4_page_validator;
    validator.user     = &src;

    TriPiHybridCache *cache = tripi_hybrid_cache_create(0u, 0u);
    CHECK(cache != NULL, "cache for admission");
    if (!cache) { free(page); fixture_free(&src); return; }

    char err[160];
    uint8_t *m = (uint8_t *)xalloc(len + 8u);

    memcpy(m, page, len); memcpy(m, "CHSP", 4u);
    err[0] = '\0';
    CHECK(admit_and_store(cache, "bogus", m, len, TRIPI_HYBRID_FAMILY_QWEN4,
                          &pol, &validator, err, sizeof(err)) != TRIPI_HYBRID_OK,
          "bogus payload is rejected on load");
    CHECK(tripi_hybrid_cache_entries(cache) == 0u, "bogus payload was never cached");

    memcpy(m, page, len); put_u32(m + ENV_BYTES, 5u);
    err[0] = '\0';
    CHECK(admit_and_store(cache, "geom", m, len, TRIPI_HYBRID_FAMILY_QWEN4,
                          &pol, &validator, err, sizeof(err)) != TRIPI_HYBRID_OK,
          "wrong geometry is rejected on load");
    CHECK(tripi_hybrid_cache_entries(cache) == 0u, "wrong-geometry page was never cached");

    memcpy(m, page, len); put_u32(m + 20, src.v.tmax + 1u);
    err[0] = '\0';
    CHECK(admit_and_store(cache, "tmax", m, len, TRIPI_HYBRID_FAMILY_QWEN4,
                          &pol, &validator, err, sizeof(err)) != TRIPI_HYBRID_OK,
          "wrong tmax is rejected on load");
    CHECK(tripi_hybrid_cache_entries(cache) == 0u, "wrong-tmax page was never cached");

    memcpy(m, page, len); m[88] ^= 0xFFu;
    err[0] = '\0';
    CHECK(admit_and_store(cache, "adapter", m, len, TRIPI_HYBRID_FAMILY_QWEN4,
                          &pol, &validator, err, sizeof(err)) != TRIPI_HYBRID_OK,
          "adapter fingerprint mismatch is rejected on load");
    CHECK(tripi_hybrid_cache_entries(cache) == 0u, "adapter-mismatch page was never cached");

    err[0] = '\0';
    CHECK(admit_and_store(cache, "good", page, len, TRIPI_HYBRID_FAMILY_QWEN4,
                          &pol, &validator, err, sizeof(err)) == TRIPI_HYBRID_OK,
          "served page is admitted and stored");
    CHECK(tripi_hybrid_cache_entries(cache) == 1u, "only the admitted page is cached");

    free(m);
    tripi_hybrid_cache_destroy(cache);
    free(page);
    fixture_free(&src);
}

static void test_v2_and_kv_finiteness_conformance(void) {
    const uint32_t n_pos = 8u;
    char err[160];

    /* 1. F16 KV NaN and Q8_0 KV +Inf scale fail closed (v1 & v2) */
    for (int kvt = 0; kvt <= 1; kvt++) {
        Fixture src;
        fixture_init(&src, n_pos, 0, kvt);
        fixture_fill(&src, (kvt == 0) ? 31u : 41u);
        size_t len = 0u;
        uint8_t *page = capture(&src, &len);
        CHECK(page != NULL, "capture for KV finiteness test");
        if (page) {
            Layout L = layout_of(&src.v.geom, &src.sz, n_pos, src.layers, src.v.n_rows);
            uint8_t *m = (uint8_t *)xalloc(len);
            memcpy(m, page, len);
            /* Inject FP16 NaN (0x7E00) in K[0] (or Q8_0 block 0 FP16 scale) */
            m[L.kv + 0u] = 0x00u;
            m[L.kv + 1u] = (kvt == 0) ? 0x7Eu : 0x7Cu;
            expect_reject(m, len, &src, (kvt == 0) ? "MHSP F16 KV NaN" : "MHSP Q8_0 KV +Inf scale");
            /* Duplicate layer_id fails closed */
            memcpy(m, page, len);
            m[HDR_BYTES + ROW_BYTES + 0u] = 0u;
            m[HDR_BYTES + ROW_BYTES + 1u] = 0u;
            expect_reject(m, len, &src, "MHSP duplicate layer_id");
            /* Out-of-range layer_id fails closed */
            memcpy(m, page, len);
            m[HDR_BYTES + 0u] = 99u;
            m[HDR_BYTES + 1u] = 0u;
            expect_reject(m, len, &src, "MHSP out-of-range layer_id");
            /* H2: Permuted rows (swapping row 0 and row 1 descriptors -> layer_ids [1, 0]) fail closed! */
            memcpy(m, page, len);
            memcpy(m + HDR_BYTES, page + HDR_BYTES + ROW_BYTES, ROW_BYTES);
            memcpy(m + HDR_BYTES + ROW_BYTES, page + HDR_BYTES, ROW_BYTES);
            expect_reject(m, len, &src, "MHSP permuted layer rows [1, 0]");
            /* H2: Capture view with permuted layer_ids also fails closed */
            {
                TriPiQ4MhspLayer saved0 = src.layers[0], saved1 = src.layers[1];
                src.layers[0] = saved1;
                src.layers[1] = saved0;
                CHECK(tripi_q4_mhsp_size(&src.v, err, sizeof(err)) == 0u,
                      "MHSP size rejects permuted view layer_ids");
                size_t got_p = 0u;
                CHECK(tripi_q4_mhsp_serialize(&src.v, m, len, &got_p, err, sizeof(err)) != 0 &&
                      got_p == 0u,
                      "MHSP serialize rejects permuted view layer_ids");
                src.layers[0] = saved0;
                src.layers[1] = saved1;
            }
            free(m);
            free(page);
        }
        fixture_free(&src);
    }

    /* H2: Misplaced MTP row (at non-trailing index or non-MTP at n_layers) fails closed */
    {
        Fixture src;
        fixture_init(&src, n_pos, 1, TRIPI_Q4_MHSP_KV_TYPE_F16);
        fixture_fill(&src, 47u);
        size_t len = 0u;
        uint8_t *page = capture(&src, &len);
        CHECK(page != NULL, "capture for MTP row ordering test");
        if (page) {
            uint8_t *m = (uint8_t *)xalloc(len);
            /* Swap row 0 (QSA) and row 2 (MTP) -> layer_ids [2, 1, 0] */
            memcpy(m, page, len);
            memcpy(m + HDR_BYTES, page + HDR_BYTES + 2u * ROW_BYTES, ROW_BYTES);
            memcpy(m + HDR_BYTES + 2u * ROW_BYTES, page + HDR_BYTES, ROW_BYTES);
            expect_reject(m, len, &src, "MHSP swapped QSA and MTP rows");
            /* Change trailing row (id=2) from MTP to QSA */
            memcpy(m, page, len);
            m[HDR_BYTES + 2u * ROW_BYTES + 2u] = TRIPI_Q4_MHSP_LAYER_TYPE_QSA;
            expect_reject(m, len, &src, "MHSP non-MTP layer_type on trailing n_layers row");
            free(m);
            free(page);
        }
        fixture_free(&src);
    }

    /* 2. MHSP v2 Int8Group32 & Bf16 roundtrip + canonical Int8Group32 negative checks */
    const TriPiHybridRecurrentQuant rqs[2] = {
        TRIPI_HYBRID_RECURRENT_INT8_G32, TRIPI_HYBRID_RECURRENT_BF16
    };
    for (int ri = 0; ri < 2; ri++) {
        TriPiHybridRecurrentQuant rq = rqs[ri];
        Fixture src, dst;
        fixture_init(&src, n_pos, 1, (ri == 0) ? TRIPI_Q4_MHSP_KV_TYPE_Q8_0 : TRIPI_Q4_MHSP_KV_TYPE_F16);
        fixture_init(&dst, n_pos, 1, (ri == 0) ? TRIPI_Q4_MHSP_KV_TYPE_Q8_0 : TRIPI_Q4_MHSP_KV_TYPE_F16);
        fixture_fill(&src, (ri == 0) ? 51u : 61u);
        fixture_fill(&dst, 200u);

        size_t need = tripi_q4_mhsp_size_ex(&src.v, rq, err, sizeof(err));
        CHECK(need > 0u, "MHSP v2 size_ex > 0");
        uint8_t *page = (uint8_t *)xalloc(need);
        size_t len = 0u;
        CHECK(tripi_q4_mhsp_serialize_ex(&src.v, rq, page, need, &len, err, sizeof(err)) == 0 && len == need,
              "MHSP v2 serialize_ex succeeds");
        CHECK(page[4] == 2u && page[5] == 0u && page[6] == (uint8_t)tripi_hybrid_recurrent_flags(rq),
              "MHSP v2 envelope version=2 & exact quant flags");

        TriPiQ4MhspExpect exp;
        fixture_expect(&src, &exp);
        CHECK(tripi_q4_mhsp_validate(page, len, &exp, err, sizeof(err)) == 0, "MHSP v2 validate succeeds");
        CHECK(tripi_q4_mhsp_restore(page, len, &exp, &dst.v, err, sizeof(err)) == 0, "MHSP v2 restore succeeds");

        /* H8(b): Re-encoding restored FP32 state preserves exact length & validates cleanly.
         * Assert byte-exact re-encode ONLY for BF16; for Int8Group32 assert value tolerance
         * on GDN state and bit-exact preservation on non-GDN tensors. */
        uint8_t *reenc = (uint8_t *)xalloc(need);
        size_t rlen = 0u;
        CHECK(tripi_q4_mhsp_serialize_ex(&dst.v, rq, reenc, need, &rlen, err, sizeof(err)) == 0 &&
              rlen == len,
              "MHSP v2 restored state re-encodes with exact length");
        CHECK(tripi_q4_mhsp_validate(reenc, rlen, &exp, err, sizeof(err)) == 0,
              "MHSP v2 re-encoded page validates cleanly");
        CHECK(memcmp(src.ple, dst.ple, (size_t)src.sz.ple_elems * sizeof(float)) == 0 &&
              memcmp(src.nextn, dst.nextn, (size_t)src.sz.nextn_elems * sizeof(float)) == 0 &&
              memcmp(src.conv[1], dst.conv[1], (size_t)src.sz.conv_elems * sizeof(float)) == 0 &&
              memcmp(src.k[0], dst.k[0], (size_t)src.sz.kv_bytes) == 0 &&
              memcmp(src.vb[0], dst.vb[0], (size_t)src.sz.kv_bytes) == 0,
              "MHSP v2 preserves non-GDN tensors bit-identically");
        if (rq == TRIPI_HYBRID_RECURRENT_BF16) {
            CHECK(memcmp(reenc, page, len) == 0,
                  "MHSP v2 Bf16 restored state re-encodes byte-identically");
        } else {
            float amax = 0.0f;
            for (uint64_t e = 0u; e < src.sz.gdn_elems; e++) {
                float ax = fabsf(src.gdn[1][e]);
                if (ax > amax) amax = ax;
            }
            const float tol = (amax / 127.0f) * 1.05f + 1e-4f;
            for (uint64_t e = 0u; e < src.sz.gdn_elems; e++) {
                CHECK(fabsf(dst.gdn[1][e] - src.gdn[1][e]) <= tol,
                      "MHSP v2 Int8Group32 restored GDN value within quantization tolerance");
            }
        }
        free(reenc);

        /* Locate GDN state offset inside v2 page and test adversarial mutations */
        Layout L = layout_of(&src.v.geom, &src.sz, n_pos, src.layers, src.v.n_rows);
        const size_t gdn_off = L.gdn + (size_t)src.sz.conv_elems * 4u;
        uint8_t *m = (uint8_t *)xalloc(len);
        if (rq == TRIPI_HYBRID_RECURRENT_INT8_G32) {
            /* q == -128 */
            memcpy(m, page, len);
            m[gdn_off + 2u] = (uint8_t)(int8_t)-128;
            expect_reject(m, len, &src, "MHSP v2 Int8Group32 q == -128");
            /* negative FP16 scale */
            memcpy(m, page, len);
            m[gdn_off + 0u] = 0x00u; m[gdn_off + 1u] = 0xBCu; /* -1.0 */
            expect_reject(m, len, &src, "MHSP v2 Int8Group32 negative scale");
            /* zero scale with non-zero q */
            memcpy(m, page, len);
            m[gdn_off + 0u] = 0x00u; m[gdn_off + 1u] = 0x00u;
            m[gdn_off + 2u] = 1u;
            expect_reject(m, len, &src, "MHSP v2 Int8Group32 zero scale with non-zero q");
            /* NaN FP16 scale */
            memcpy(m, page, len);
            m[gdn_off + 0u] = 0x00u; m[gdn_off + 1u] = 0x7Eu;
            expect_reject(m, len, &src, "MHSP v2 Int8Group32 NaN scale");
        } else {
            /* BF16 NaN (0x7FC0) */
            memcpy(m, page, len);
            m[gdn_off + 0u] = 0xC0u; m[gdn_off + 1u] = 0x7Fu;
            expect_reject(m, len, &src, "MHSP v2 Bf16 NaN");
        }
        free(m);
        free(page);
        fixture_free(&src);
        fixture_free(&dst);
    }

    /* 3. H5: Explicit Int8Group32 (8,321,040.0f) & BF16 (3.3961775e38f) overflow boundary checks */
    {
        Fixture src;
        fixture_init(&src, n_pos, 1, TRIPI_Q4_MHSP_KV_TYPE_F16);
        fixture_fill(&src, 73u);

        /* Int8Group32 scale overflow at 8,321,040.0f (65520 * 127) */
        size_t need_i8 = tripi_q4_mhsp_size_ex(&src.v, TRIPI_HYBRID_RECURRENT_INT8_G32, err, sizeof(err));
        uint8_t *buf_i8 = (uint8_t *)xalloc(need_i8);
        size_t got = 999u;
        src.gdn[1][0] = 8321040.0f;
        CHECK(tripi_q4_mhsp_size_ex(&src.v, TRIPI_HYBRID_RECURRENT_INT8_G32, err, sizeof(err)) == need_i8,
              "MHSP size_ex is capacity-only for finite Int8Group32 overflow value");
        err[0] = '\0';
        CHECK(tripi_q4_mhsp_serialize_ex(&src.v, TRIPI_HYBRID_RECURRENT_INT8_G32,
                                         buf_i8, need_i8, &got, err, sizeof(err)) != 0 &&
              got == 0u && err[0] != '\0',
              "MHSP Int8Group32 rejects 8,321,040.0f with diagnostic and out_bytes=0");
        src.gdn[1][0] = 8321039.0f;
        CHECK(tripi_q4_mhsp_serialize_ex(&src.v, TRIPI_HYBRID_RECURRENT_INT8_G32,
                                         buf_i8, need_i8, &got, err, sizeof(err)) == 0 &&
              got == need_i8,
              "MHSP Int8Group32 accepts 8,321,039.0f just below FP16 scale overflow");
        free(buf_i8);

        /* BF16 overflow at +/- 3.3961775e38f (0x7F7F8000 rounds to +Inf) */
        size_t need_bf = tripi_q4_mhsp_size_ex(&src.v, TRIPI_HYBRID_RECURRENT_BF16, err, sizeof(err));
        uint8_t *buf_bf = (uint8_t *)xalloc(need_bf);
        src.gdn[1][0] = 3.3961775e38f;
        CHECK(tripi_q4_mhsp_size_ex(&src.v, TRIPI_HYBRID_RECURRENT_BF16, err, sizeof(err)) == need_bf,
              "MHSP size_ex is capacity-only for finite BF16 overflow value");
        err[0] = '\0';
        got = 999u;
        CHECK(tripi_q4_mhsp_serialize_ex(&src.v, TRIPI_HYBRID_RECURRENT_BF16,
                                         buf_bf, need_bf, &got, err, sizeof(err)) != 0 &&
              got == 0u && err[0] != '\0',
              "MHSP BF16 rejects +3.3961775e38f with diagnostic and out_bytes=0");
        src.gdn[1][0] = -3.3961775e38f;
        err[0] = '\0';
        got = 999u;
        CHECK(tripi_q4_mhsp_serialize_ex(&src.v, TRIPI_HYBRID_RECURRENT_BF16,
                                         buf_bf, need_bf, &got, err, sizeof(err)) != 0 &&
              got == 0u && err[0] != '\0',
              "MHSP BF16 rejects -3.3961775e38f with diagnostic and out_bytes=0");
        src.gdn[1][0] = 3.3961773e38f;
        CHECK(tripi_q4_mhsp_serialize_ex(&src.v, TRIPI_HYBRID_RECURRENT_BF16,
                                         buf_bf, need_bf, &got, err, sizeof(err)) == 0 &&
              got == need_bf,
              "MHSP BF16 accepts 3.3961773e38f just below BF16 overflow");
        free(buf_bf);
        fixture_free(&src);
    }

    /* 4. MHSP-v2.md §3/§4 strict conformance guards: prefix_token_sha256, ple_index,
     *    ple_ngram, layer_type<->presence matrix, and indexer idx_hd / pool_stride. */
    {
        Fixture src;
        fixture_init(&src, n_pos, 1, TRIPI_Q4_MHSP_KV_TYPE_F16);
        fixture_fill(&src, 89u);
        size_t need = tripi_q4_mhsp_size(&src.v, err, sizeof(err));
        CHECK(need > 0u, "MHSP v1 size for conformance checks");
        uint8_t *page = (uint8_t *)xalloc(need);
        size_t len = 0u;
        CHECK(tripi_q4_mhsp_serialize(&src.v, page, need, &len, err, sizeof(err)) == 0 && len == need,
              "MHSP v1 serialize for conformance checks");
        uint8_t *m = (uint8_t *)xalloc(len);

        /* prefix_token_sha256 mismatch on parse AND on capture */
        memcpy(m, page, len);
        m[120] ^= 0x01u;
        expect_reject(m, len, &src, "MHSP prefix_token_sha256 mismatch on parse");
        src.v.prefix_token_sha256[0] ^= 0x01u;
        CHECK(tripi_q4_mhsp_size(&src.v, err, sizeof(err)) == 0u,
              "MHSP capture rejects prefix_token_sha256 mismatch");
        src.v.prefix_token_sha256[0] ^= 0x01u;

        /* ple_index >= n_layers */
        src.v.geom.ple_index = src.v.geom.n_layers;
        CHECK(tripi_q4_mhsp_size(&src.v, err, sizeof(err)) == 0u,
              "MHSP rejects ple_index >= n_layers");
        src.v.geom.ple_index = 0u;

        /* ple_ngram > 64 */
        src.v.geom.ple_ngram = 65u;
        CHECK(tripi_q4_mhsp_size(&src.v, err, sizeof(err)) == 0u,
              "MHSP rejects ple_ngram > 64");
        src.v.geom.ple_ngram = 3u;

        /* QSA carrying GDN/CONV presence bit, MTP carrying INDEXER, GDN carrying INDEXER */
        src.layers[0].presence |= TRIPI_Q4_MHSP_PRESENCE_GDN;
        CHECK(tripi_q4_mhsp_size(&src.v, err, sizeof(err)) == 0u,
              "MHSP rejects QSA row with GDN presence");
        src.layers[0].presence &= (uint8_t)(~TRIPI_Q4_MHSP_PRESENCE_GDN);

        src.layers[2].presence |= TRIPI_Q4_MHSP_PRESENCE_INDEXER;
        CHECK(tripi_q4_mhsp_size(&src.v, err, sizeof(err)) == 0u,
              "MHSP rejects MTP row with INDEXER presence");
        src.layers[2].presence &= (uint8_t)(~TRIPI_Q4_MHSP_PRESENCE_INDEXER);

        /* PRESENCE_INDEXER with pool_stride != idx_kpool or idx_hd == 0 */
        src.layers[0].pool_stride = 4u; /* idx_kpool is 2 */
        CHECK(tripi_q4_mhsp_size(&src.v, err, sizeof(err)) == 0u,
              "MHSP rejects indexer pool_stride != idx_kpool");
        src.layers[0].pool_stride = 2u;

        src.v.geom.idx_hd = 0u;
        CHECK(tripi_q4_mhsp_size(&src.v, err, sizeof(err)) == 0u,
              "MHSP rejects PRESENCE_INDEXER with idx_hd == 0");
        src.v.geom.idx_hd = 8u;

        free(m);
        free(page);
        fixture_free(&src);
    }

    /* 5. SWAR cache-line & tail boundary checks for F16 KV, FP32, BF16, and Int8Group32 (>32 elems). */
    {
        /* gdn_nv=1, gdn_dk=7, gdn_dv=10 => 70 GDN elements = 2 full 32-elem groups + 6-elem tail!
         * F16 KV: n_pos=8, n_kv_heads=2, head_dim=64 => 2048 bytes (32 cache lines). */
        const TriPiHybridRecurrentQuant rqs3[3] = {
            TRIPI_HYBRID_RECURRENT_FP32,
            TRIPI_HYBRID_RECURRENT_INT8_G32,
            TRIPI_HYBRID_RECURRENT_BF16
        };
        for (int ri = 0; ri < 3; ri++) {
            TriPiHybridRecurrentQuant rq = rqs3[ri];
            Fixture src, dst;
            memset(&src, 0, sizeof(src));
            memset(&dst, 0, sizeof(dst));
            TriPiQ4MhspGeometry g = make_geom(0, TRIPI_Q4_MHSP_KV_TYPE_F16);
            g.gdn_nv = 1; g.gdn_dk = 7; g.gdn_dv = 10; /* 70 elems: covers 32-elem SWAR + 6-elem tail */
            src.v.geom = dst.v.geom = g;
            src.v.n_pos = dst.v.n_pos = n_pos;
            src.v.tmax = dst.v.tmax = 128u;
            src.v.mtp_pos = dst.v.mtp_pos = n_pos;
            src.kv_cap = dst.kv_cap = n_pos + 2u;
            src.v.kv_cap = dst.v.kv_cap = src.kv_cap;
            src.v.n_rows = dst.v.n_rows = g.n_layers;
            src.v.layers = src.layers;
            dst.v.layers = dst.layers;
            CHECK(tripi_q4_mhsp_derive(&g, n_pos, &src.sz, err, sizeof(err)) == 0, "swar derive");
            dst.sz = src.sz;
            CHECK(src.sz.gdn_elems == 70u, "swar gdn_elems == 70");
            for (uint32_t i = 0; i < 2u; i++) {
                src.layers[i].layer_id = dst.layers[i].layer_id = (uint16_t)i;
                if (i == 0u) {
                    src.layers[i].layer_type = dst.layers[i].layer_type = TRIPI_Q4_MHSP_LAYER_TYPE_QSA;
                    src.layers[i].presence = dst.layers[i].presence = TRIPI_Q4_MHSP_PRESENCE_KV | TRIPI_Q4_MHSP_PRESENCE_INDEXER;
                    src.layers[i].pool_stride = dst.layers[i].pool_stride = 2u;
                    src.k[0] = (uint8_t *)xalloc((size_t)src.sz.kv_bytes);
                    src.vb[0] = (uint8_t *)xalloc((size_t)src.sz.kv_bytes);
                    dst.k[0] = (uint8_t *)xalloc((size_t)src.sz.kv_bytes);
                    dst.vb[0] = (uint8_t *)xalloc((size_t)src.sz.kv_bytes);
                    src.layers[0].k_bytes = src.k[0]; src.layers[0].v_bytes = src.vb[0];
                    dst.layers[0].k_bytes = dst.k[0]; dst.layers[0].v_bytes = dst.vb[0];
                    uint64_t pooled = (uint64_t)(n_pos / 2u) * g.idx_hd;
                    src.ring[0] = (float *)xalloc((size_t)src.sz.ring_elems * sizeof(float));
                    src.pool[0] = (float *)xalloc((size_t)pooled * sizeof(float));
                    dst.ring[0] = (float *)xalloc((size_t)src.sz.ring_elems * sizeof(float));
                    dst.pool[0] = (float *)xalloc((size_t)pooled * sizeof(float));
                    src.layers[0].idx_ring = src.ring[0]; src.layers[0].idx_pooled = src.pool[0];
                    dst.layers[0].idx_ring = dst.ring[0]; dst.layers[0].idx_pooled = dst.pool[0];
                } else {
                    src.layers[1].layer_type = dst.layers[1].layer_type = TRIPI_Q4_MHSP_LAYER_TYPE_GDN;
                    src.layers[1].presence = dst.layers[1].presence = TRIPI_Q4_MHSP_PRESENCE_CONV | TRIPI_Q4_MHSP_PRESENCE_GDN;
                    src.layers[1].pool_stride = dst.layers[1].pool_stride = 1u;
                    src.conv[1] = (float *)xalloc((size_t)src.sz.conv_elems * sizeof(float));
                    dst.conv[1] = (float *)xalloc((size_t)src.sz.conv_elems * sizeof(float));
                    src.gdn[1] = (float *)xalloc((size_t)src.sz.gdn_elems * sizeof(float));
                    dst.gdn[1] = (float *)xalloc((size_t)src.sz.gdn_elems * sizeof(float));
                    src.layers[1].conv_state = src.conv[1]; dst.layers[1].conv_state = dst.conv[1];
                    src.layers[1].gdn_state = src.gdn[1];   dst.layers[1].gdn_state = dst.gdn[1];
                }
            }
            src.ple = (float *)xalloc((size_t)src.sz.ple_elems * sizeof(float));
            dst.ple = (float *)xalloc((size_t)src.sz.ple_elems * sizeof(float));
            src.tok = (int32_t *)xalloc((size_t)src.kv_cap * sizeof(int32_t));
            dst.tok = (int32_t *)xalloc((size_t)dst.kv_cap * sizeof(int32_t));
            src.nextn = (float *)xalloc((size_t)src.sz.nextn_elems * sizeof(float));
            dst.nextn = (float *)xalloc((size_t)src.sz.nextn_elems * sizeof(float));
            src.v.ple_conv = src.ple; dst.v.ple_conv = dst.ple;
            src.v.tok_hist = src.tok; dst.v.tok_hist = dst.tok;
            src.v.last_h_nextn = src.nextn; dst.v.last_h_nextn = dst.nextn;
            fixture_fill(&src, (unsigned)(101 + ri));
            fixture_fill(&dst, 222u);

            size_t need = tripi_q4_mhsp_size_ex(&src.v, rq, err, sizeof(err));
            CHECK(need > 0u, "swar size_ex");
            uint8_t *page = (uint8_t *)xalloc(need);
            size_t len = 0u;
            CHECK(tripi_q4_mhsp_serialize_ex(&src.v, rq, page, need, &len, err, sizeof(err)) == 0 && len == need,
                  "swar serialize_ex");
            TriPiQ4MhspExpect exp;
            fixture_expect(&src, &exp);
            CHECK(tripi_q4_mhsp_restore(page, len, &exp, &dst.v, err, sizeof(err)) == 0, "swar restore");

            Layout L = layout_of(&g, &src.sz, n_pos, src.layers, src.v.n_rows);
            uint8_t *m = (uint8_t *)xalloc(len);

            /* Inject non-finite F16 KV across cache-line SWAR positions (0, 6, 62, 64, tail) */
            static const size_t kv_offs[] = { 0u, 6u, 62u, 64u, 70u, 2046u };
            for (size_t ki = 0; ki < sizeof(kv_offs) / sizeof(kv_offs[0]); ki++) {
                memcpy(m, page, len);
                m[L.kv + kv_offs[ki] + 0u] = 0x00u;
                m[L.kv + kv_offs[ki] + 1u] = 0x7Cu; /* +Inf FP16 */
                CHECK(tripi_q4_mhsp_validate(m, len, &exp, err, sizeof(err)) != 0,
                      "swar F16 KV +Inf rejected at boundary");
            }

            /* Inject invalid GDN recurrent values across 32-elem SWAR + tail lanes */
            const size_t gdn_off = L.gdn + (size_t)src.sz.conv_elems * 4u;
            if (rq == TRIPI_HYBRID_RECURRENT_FP32) {
                static const size_t f32_idx[] = { 0u, 1u, 15u, 16u, 63u, 64u, 69u };
                for (size_t fi = 0; fi < sizeof(f32_idx) / sizeof(f32_idx[0]); fi++) {
                    memcpy(m, page, len);
                    put_f32(m + gdn_off + f32_idx[fi] * 4u, INFINITY);
                    CHECK(tripi_q4_mhsp_validate(m, len, &exp, err, sizeof(err)) != 0,
                          "swar FP32 GDN +Inf rejected at lane");
                }
            } else if (rq == TRIPI_HYBRID_RECURRENT_BF16) {
                static const size_t bf_idx[] = { 0u, 3u, 31u, 32u, 63u, 64u, 69u };
                for (size_t bi = 0; bi < sizeof(bf_idx) / sizeof(bf_idx[0]); bi++) {
                    memcpy(m, page, len);
                    m[gdn_off + bf_idx[bi] * 2u + 0u] = 0x80u;
                    m[gdn_off + bf_idx[bi] * 2u + 1u] = 0xFFu; /* -Inf BF16 */
                    CHECK(tripi_q4_mhsp_validate(m, len, &exp, err, sizeof(err)) != 0,
                          "swar BF16 GDN -Inf rejected at lane");
                }
            } else {
                /* Group 0 (32 elems) byte lanes 0, 7, 8, 15, 24, 31 + Group 2 tail (6 elems) lane 5 */
                static const size_t i8_offs[] = { 2u + 0u, 2u + 7u, 2u + 8u, 2u + 15u, 2u + 24u, 2u + 31u,
                                                  2u * 34u + 2u + 5u };
                for (size_t ii = 0; ii < sizeof(i8_offs) / sizeof(i8_offs[0]); ii++) {
                    memcpy(m, page, len);
                    m[gdn_off + i8_offs[ii]] = (uint8_t)(int8_t)-128;
                    CHECK(tripi_q4_mhsp_validate(m, len, &exp, err, sizeof(err)) != 0,
                          "swar Int8Group32 q=-128 rejected at lane/tail");
                }
                /* Zero scale with non-zero byte in group 1 lane 31 and tail lane 5 */
                memcpy(m, page, len);
                memset(m + gdn_off + 34u, 0, 34u);
                m[gdn_off + 34u + 2u + 31u] = 1u;
                CHECK(tripi_q4_mhsp_validate(m, len, &exp, err, sizeof(err)) != 0,
                      "swar Int8Group32 zero-scale non-zero q rejected in group 1");
                memcpy(m, page, len);
                memset(m + gdn_off + 68u, 0, 8u);
                m[gdn_off + 68u + 2u + 5u] = 1u;
                CHECK(tripi_q4_mhsp_validate(m, len, &exp, err, sizeof(err)) != 0,
                      "swar Int8Group32 zero-scale non-zero q rejected in tail");
            }

            free(m);
            free(page);
            fixture_free(&src);
            fixture_free(&dst);
        }
    }
}

static void clear_mkkv_limit_envs_q4(void) {
    unsetenv("TRIPI_MKKV_MAX_BLOB_BYTES");
    unsetenv("MONGRELKV_MAX_BLOB_BYTES");
    unsetenv("TRIPI_MKKV_MAX_DECODED_BYTES");
    unsetenv("MONGRELKV_MAX_DECODED_BYTES");
}

static void test_hybrid_env_caps_and_hints(void) {
    /* Cross-engine parity fix 1c: env-backed byte caps, blob-before-decoded priority,
     * fail-closed invalid/conflicting env vars, and exact-minimum override hints on MHSP. */
    clear_mkkv_limit_envs_q4();
    char err[256];
    size_t cap = 0u;

    /* 1. Default resolver values & fail-closed env validation */
    CHECK(tripi_hybrid_resolve_max_blob_bytes(&cap, err, sizeof(err)) == 0 &&
          cap == TRIPI_HYBRID_MAX_PAGE_BYTES, "default max_blob == 256 MiB");
    CHECK(tripi_hybrid_resolve_max_decoded_bytes(&cap, err, sizeof(err)) == 0 &&
          cap == TRIPI_HYBRID_MAX_PAGE_BYTES, "default max_decoded == 256 MiB");

    setenv("MONGRELKV_MAX_BLOB_BYTES", "123456", 1);
    CHECK(tripi_hybrid_resolve_max_blob_bytes(&cap, err, sizeof(err)) == 0 && cap == 123456u,
          "MONGRELKV_MAX_BLOB_BYTES accepted");
    setenv("TRIPI_MKKV_MAX_BLOB_BYTES", "123456", 1);
    CHECK(tripi_hybrid_resolve_max_blob_bytes(&cap, err, sizeof(err)) == 0 && cap == 123456u,
          "matching TRIPI_MKKV_MAX_BLOB_BYTES + MONGRELKV_MAX_BLOB_BYTES accepted");
    setenv("TRIPI_MKKV_MAX_BLOB_BYTES", "654321", 1);
    CHECK(tripi_hybrid_resolve_max_blob_bytes(&cap, err, sizeof(err)) != 0,
          "conflicting TRIPI_MKKV_MAX_BLOB_BYTES vs MONGRELKV_MAX_BLOB_BYTES rejected fail-closed");
    clear_mkkv_limit_envs_q4();

    const char *bad_vals[] = { "", "0", "-10", "abc", "123abc", "99999999999999999999" };
    for (size_t i = 0u; i < sizeof(bad_vals) / sizeof(bad_vals[0]); i++) {
        setenv("MONGRELKV_MAX_BLOB_BYTES", bad_vals[i], 1);
        CHECK(tripi_hybrid_resolve_max_blob_bytes(&cap, err, sizeof(err)) != 0,
              "invalid MONGRELKV_MAX_BLOB_BYTES rejected");
        clear_mkkv_limit_envs_q4();
        setenv("MONGRELKV_MAX_DECODED_BYTES", bad_vals[i], 1);
        CHECK(tripi_hybrid_resolve_max_decoded_bytes(&cap, err, sizeof(err)) != 0,
              "invalid MONGRELKV_MAX_DECODED_BYTES rejected");
        clear_mkkv_limit_envs_q4();
    }

    /* 2. Build a valid MHSP v2 Int8Group32 page so decoded_bytes > blob_bytes */
    Fixture src, dst;
    fixture_init(&src, 8u, 1, TRIPI_Q4_MHSP_KV_TYPE_F16);
    fixture_init(&dst, 8u, 1, TRIPI_Q4_MHSP_KV_TYPE_F16);
    fixture_fill(&src, 505u);
    fixture_fill(&dst, 606u);

    size_t need = tripi_q4_mhsp_size_ex(&src.v, TRIPI_HYBRID_RECURRENT_INT8_G32, err, sizeof(err));
    CHECK(need > 0u, "mhsp env cap size_ex");
    uint8_t *page = (uint8_t *)xalloc(need);
    size_t len = 0u;
    CHECK(tripi_q4_mhsp_serialize_ex(&src.v, TRIPI_HYBRID_RECURRENT_INT8_G32,
                                     page, need, &len, err, sizeof(err)) == 0 && len == need,
          "mhsp env cap baseline serialize");

    TriPiQ4MhspExpect exp;
    fixture_expect(&src, &exp);

    /* Blob cap tighter than page size + decoded cap also tight -> blob cap MUST fire FIRST with exact min hint! */
    char small_s[32], min_blob_s[64];
    snprintf(small_s, sizeof(small_s), "%zu", len - 1u);
    snprintf(min_blob_s, sizeof(min_blob_s), "at least %zu", len);
    setenv("MONGRELKV_MAX_BLOB_BYTES", small_s, 1);
    setenv("MONGRELKV_MAX_DECODED_BYTES", "16", 1);

    err[0] = '\0';
    size_t out_n = 0u;
    CHECK(tripi_q4_mhsp_serialize_ex(&src.v, TRIPI_HYBRID_RECURRENT_INT8_G32,
                                     page, need, &out_n, err, sizeof(err)) != 0,
          "mhsp serialize rejects when blob exceeds MONGRELKV_MAX_BLOB_BYTES");
    CHECK(strstr(err, "MONGRELKV_MAX_BLOB_BYTES") != NULL && strstr(err, min_blob_s) != NULL,
          "mhsp serialize blob-before-decoded priority & exact min hint");

    err[0] = '\0';
    CHECK(tripi_q4_mhsp_validate(page, len, &exp, err, sizeof(err)) != 0,
          "mhsp validate rejects when blob exceeds MONGRELKV_MAX_BLOB_BYTES");
    CHECK(strstr(err, "MONGRELKV_MAX_BLOB_BYTES") != NULL && strstr(err, min_blob_s) != NULL,
          "mhsp validate blob-before-decoded priority & exact min hint");

    /* Relax blob cap to exact len while keeping decoded cap at 16 -> decoded cap fires with exact hint */
    char exact_s[32];
    snprintf(exact_s, sizeof(exact_s), "%zu", len);
    setenv("MONGRELKV_MAX_BLOB_BYTES", exact_s, 1);
    err[0] = '\0';
    CHECK(tripi_q4_mhsp_validate(page, len, &exp, err, sizeof(err)) != 0,
          "mhsp validate rejects when decoded exceeds MONGRELKV_MAX_DECODED_BYTES");
    CHECK(strstr(err, "MONGRELKV_MAX_DECODED_BYTES") != NULL && strstr(err, "at least ") != NULL,
          "mhsp validate decoded cap emits exact min hint");

    /* Relax decoded cap sufficiently -> validate + restore succeed */
    setenv("MONGRELKV_MAX_DECODED_BYTES", "1048576", 1);
    CHECK(tripi_q4_mhsp_validate(page, len, &exp, err, sizeof(err)) == 0,
          "mhsp validate succeeds when env caps cover page & decoded");
    CHECK(tripi_q4_mhsp_restore(page, len, &exp, &dst.v, err, sizeof(err)) == 0,
          "mhsp restore succeeds when env caps cover page & decoded");

    clear_mkkv_limit_envs_q4();
    free(page);
    fixture_free(&src);
    fixture_free(&dst);
}

int main(void) {
    test_derive();
    test_roundtrip(8u, 1, TRIPI_Q4_MHSP_KV_TYPE_F16);
    test_roundtrip(8u, 0, TRIPI_Q4_MHSP_KV_TYPE_F16);
    test_roundtrip(8u, 1, TRIPI_Q4_MHSP_KV_TYPE_Q8_0);
    test_roundtrip(8u, 0, TRIPI_Q4_MHSP_KV_TYPE_Q8_0);
    test_sparse_threshold();
    test_fail_closed();
    test_capture_failures();
    test_qsa_only();
    test_admission_never_caches();
    test_v2_and_kv_finiteness_conformance();
    test_hybrid_env_caps_and_hints();

    if (g_failures != 0) {
        fprintf(stderr, "qwen4 hybrid unit: %d failure(s)\n", g_failures);
        return 1;
    }
    printf("qwen4 hybrid unit: all checks passed\n");
    return 0;
}