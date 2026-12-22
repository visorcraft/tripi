/*
 * test_mkkv_unit.c - Host ASan+UBSan+LSan unit tests for csrc/tripi_mkkv.c
 */
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "tripi_mkkv.h"
#include "tripi_mkkv_cache.h"
#include "tripi_pld.h"

static void put_u16_le(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
}

static void put_u32_le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static uint16_t f32_to_bf16_trunc(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    return (uint16_t)(u >> 16);
}

static size_t append_buf(uint8_t **buf, size_t *cap, size_t len, const void *src, size_t n) {
    if (len + n > *cap) {
        size_t nc = *cap ? (*cap * 2u) : 1024u;
        while (nc < len + n) nc *= 2u;
        *buf = (uint8_t *)realloc(*buf, nc);
        assert(*buf != NULL);
        *cap = nc;
    }
    memcpy(*buf + len, src, n);
    return len + n;
}

static uint8_t *build_fa4_v2_blob(uint32_t n_tokens, const TriPiMkkvQuant quants[4],
                                  size_t *out_len, bool inject_bad_scale) {
    static const uint16_t lids[4] = { 5, 11, 17, 23 };
    uint8_t *buf = NULL;
    size_t cap = 0, len = 0;

    uint8_t hdr[TRIPI_MKKV_HEADER_BYTES];
    memset(hdr, 0, sizeof(hdr));
    memcpy(hdr, TRIPI_MKKV_MAGIC, 4);
    put_u16_le(hdr + 4, TRIPI_MKKV_VERSION_V2);
    hdr[6] = TRIPI_MKKV_SCOPE_FA_5_11_17_23;
    hdr[7] = TRIPI_MKKV_QUANT_MIXED_V2;
    put_u16_le(hdr + 8, 0);
    put_u16_le(hdr + 10, 2);
    put_u32_le(hdr + 12, n_tokens);
    put_u16_le(hdr + 16, 4);
    put_u16_le(hdr + 18, 0);
    len = append_buf(&buf, &cap, len, hdr, sizeof(hdr));

    const size_t hd = 512, nkv = 2;
    const size_t elems = (size_t)n_tokens * nkv * hd;
    const size_t ng = elems / 32u;

    for (int li = 0; li < 4; li++) {
        TriPiMkkvQuant q = quants[li];
        uint8_t lq_id = (q == TRIPI_MKKV_QUANT_BF16) ? 1u : (q == TRIPI_MKKV_QUANT_INT8_G32 ? 2u : 3u);
        uint8_t gs    = (q == TRIPI_MKKV_QUANT_BF16) ? 0u : 32u;
        uint32_t dlen = (q == TRIPI_MKKV_QUANT_BF16) ? (uint32_t)(elems * 2u)
                      : (q == TRIPI_MKKV_QUANT_INT8_G32) ? (uint32_t)elems
                      : (uint32_t)(elems / 2u);
        uint32_t slen = (q == TRIPI_MKKV_QUANT_BF16) ? 0u : (uint32_t)(ng * 2u);

        uint8_t desc[TRIPI_MKKV_V2_DESC_BYTES];
        memset(desc, 0, sizeof(desc));
        put_u16_le(desc + 0, lids[li]);
        put_u16_le(desc + 2, (uint16_t)hd);
        desc[4] = lq_id;
        desc[5] = gs;
        put_u32_le(desc + 8, dlen);
        put_u32_le(desc + 12, dlen);
        put_u32_le(desc + 16, slen);
        put_u32_le(desc + 20, slen);
        len = append_buf(&buf, &cap, len, desc, sizeof(desc));

        uint8_t *kd = (uint8_t *)calloc(1, dlen);
        uint8_t *vd = (uint8_t *)calloc(1, dlen);
        uint8_t *ks = slen ? (uint8_t *)calloc(1, slen) : NULL;
        uint8_t *vs = slen ? (uint8_t *)calloc(1, slen) : NULL;
        assert(kd && vd);

        if (q == TRIPI_MKKV_QUANT_BF16) {
            for (size_t e = 0; e < elems; e++) {
                float fk = (float)((int)(e % 17) - 8) * 0.25f + (float)li * 0.5f;
                float fv = -fk * 0.5f;
                put_u16_le(kd + e * 2u, f32_to_bf16_trunc(fk));
                put_u16_le(vd + e * 2u, f32_to_bf16_trunc(fv));
            }
        } else if (q == TRIPI_MKKV_QUANT_INT8_G32) {
            for (size_t e = 0; e < elems; e++) {
                ((int8_t *)kd)[e] = (int8_t)((int)(e % 15) - 7);
                ((int8_t *)vd)[e] = (int8_t)(7 - (int)(e % 15));
            }
            for (size_t g = 0; g < ng; g++) {
                put_u16_le(ks + g * 2u, tripi_mkkv_f32_to_f16_bits(0.125f));
                put_u16_le(vs + g * 2u, tripi_mkkv_f32_to_f16_bits(0.25f));
            }
            if (inject_bad_scale && li == 0) {
                put_u16_le(ks, 0x7C00u); /* +Inf FP16 scale */
            }
        } else {
            for (size_t b = 0; b < dlen; b++) {
                int lo = -5; /* 0xB */
                int hi = 6;  /* 0x6 */
                kd[b] = (uint8_t)((lo & 0x0F) | ((hi & 0x0F) << 4));
                vd[b] = (uint8_t)((3 & 0x0F) | ((-4 & 0x0F) << 4));
            }
            for (size_t g = 0; g < ng; g++) {
                put_u16_le(ks + g * 2u, tripi_mkkv_f32_to_f16_bits(0.5f));
                put_u16_le(vs + g * 2u, tripi_mkkv_f32_to_f16_bits(0.25f));
            }
        }

        len = append_buf(&buf, &cap, len, kd, dlen);
        len = append_buf(&buf, &cap, len, vd, dlen);
        if (slen) {
            len = append_buf(&buf, &cap, len, ks, slen);
            len = append_buf(&buf, &cap, len, vs, slen);
        }
        free(kd); free(vd); free(ks); free(vs);
    }
    *out_len = len;
    return buf;
}

static void test_f16_bf16_roundtrip(void) {
    assert(fabsf(tripi_mkkv_f16_to_f32(tripi_mkkv_f32_to_f16_bits(0.0f))) == 0.0f);
    assert(fabsf(tripi_mkkv_f16_to_f32(tripi_mkkv_f32_to_f16_bits(1.5f)) - 1.5f) < 1e-6f);
    assert(fabsf(tripi_mkkv_f16_to_f32(tripi_mkkv_f32_to_f16_bits(-0.125f)) + 0.125f) < 1e-6f);
    assert(fabsf(tripi_mkkv_f16_to_f32(tripi_mkkv_f32_to_f16_bits(65504.0f)) - 65504.0f) < 1e-3f);
    assert(fabsf(tripi_mkkv_bf16_to_f32(0x3F80u) - 1.0f) < 1e-6f);
    printf("ok f16/bf16 conversion\n");
}

static void test_v2_mixed_parse_dequant_and_reject(void) {
    TriPiMkkvQuant q[4] = {
        TRIPI_MKKV_QUANT_INT4_G32,
        TRIPI_MKKV_QUANT_INT8_G32,
        TRIPI_MKKV_QUANT_INT4_G32,
        TRIPI_MKKV_QUANT_BF16
    };
    size_t len = 0;
    uint8_t *blob = build_fa4_v2_blob(3, q, &len, false);
    TriPiMkkvParsed p;
    char err[256] = {0};
    assert(tripi_mkkv_parse(blob, len, &p, err, sizeof(err)) == 0);
    assert(p.version == 2 && p.is_mixed_v2 && p.n_tokens == 3 && p.n_layers == 4);
    assert(!tripi_mkkv_scope_has_local(p.scope_id));
    assert(tripi_mkkv_scope_has_local(TRIPI_MKKV_SCOPE_FA_PLUS_22));
    assert(tripi_mkkv_scope_has_local(TRIPI_MKKV_SCOPE_FULL_0_23));

    const int32_t ring = 8;
    const size_t n_el = (size_t)ring * 2u * 512u;
    uint16_t *k_ring = (uint16_t *)calloc(n_el, sizeof(uint16_t));
    uint16_t *v_ring = (uint16_t *)calloc(n_el, sizeof(uint16_t));

    /* Layer 5: INT4_G32 at offset 2 -> check low=-5*0.5=-2.5, high=6*0.5=3.0 */
    assert(tripi_mkkv_dequant_layer_to_f16(&p.layers[0], p.n_tokens, p.n_kv_heads,
                                           k_ring, v_ring, ring, 2, 0, 128, 1e6,
                                           err, sizeof(err)) == 0);
    size_t row2 = 2u * 2u * 512u;
    assert(fabsf(tripi_mkkv_f16_to_f32(k_ring[row2 + 0]) - (-2.5f)) < 1e-3f);
    assert(fabsf(tripi_mkkv_f16_to_f32(k_ring[row2 + 1]) - 3.0f) < 1e-3f);
    assert(fabsf(tripi_mkkv_f16_to_f32(v_ring[row2 + 0]) - 0.75f) < 1e-3f);
    assert(fabsf(tripi_mkkv_f16_to_f32(v_ring[row2 + 1]) - (-1.0f)) < 1e-3f);
    /* Slot 0 remains zero */
    assert(k_ring[0] == 0 && v_ring[0] == 0);

    /* Layer 11: INT8_G32 */
    memset(k_ring, 0, n_el * sizeof(uint16_t));
    memset(v_ring, 0, n_el * sizeof(uint16_t));
    assert(tripi_mkkv_dequant_layer_to_f16(&p.layers[1], p.n_tokens, p.n_kv_heads,
                                           k_ring, v_ring, ring, 0, 0, 128, 1e6,
                                           err, sizeof(err)) == 0);
    assert(fabsf(tripi_mkkv_f16_to_f32(k_ring[0]) - (-7.0f * 0.125f)) < 1e-3f);
    assert(fabsf(tripi_mkkv_f16_to_f32(v_ring[0]) - (7.0f * 0.25f)) < 1e-3f);

    /* Layer 23: BF16 */
    memset(k_ring, 0, n_el * sizeof(uint16_t));
    memset(v_ring, 0, n_el * sizeof(uint16_t));
    assert(tripi_mkkv_dequant_layer_to_f16(&p.layers[3], p.n_tokens, p.n_kv_heads,
                                           k_ring, v_ring, ring, 0, 0, 128, 1e6,
                                           err, sizeof(err)) == 0);
    assert(fabsf(tripi_mkkv_f16_to_f32(k_ring[0]) - (-2.0f + 1.5f)) < 1e-3f);

    /* Reject malformed: trailing byte, truncated, bad flags, bad reserved, bad magic, bad version */
    uint8_t *trail = (uint8_t *)malloc(len + 1u);
    memcpy(trail, blob, len);
    trail[len] = 0;
    assert(tripi_mkkv_parse(trail, len + 1u, &p, err, sizeof(err)) != 0);
    free(trail);

    assert(tripi_mkkv_parse(blob, len - 1u, &p, err, sizeof(err)) != 0);

    blob[0] = 'X';
    assert(tripi_mkkv_parse(blob, len, &p, err, sizeof(err)) != 0);
    blob[0] = 'M';

    blob[18] = 1; /* non-zero flags */
    assert(tripi_mkkv_parse(blob, len, &p, err, sizeof(err)) != 0);
    blob[18] = 0;

    blob[20 + 6] = 1; /* reserved0 != 0 */
    assert(tripi_mkkv_parse(blob, len, &p, err, sizeof(err)) != 0);
    blob[20 + 6] = 0;

    blob[20 + 4] = 0; /* v2 layer_quant_id=0 must fail closed */
    assert(tripi_mkkv_parse(blob, len, &p, err, sizeof(err)) != 0);
    free(blob);

    /* Reject non-finite F16 scale */
    TriPiMkkvQuant q8[4] = {
        TRIPI_MKKV_QUANT_INT8_G32, TRIPI_MKKV_QUANT_INT8_G32,
        TRIPI_MKKV_QUANT_INT8_G32, TRIPI_MKKV_QUANT_INT8_G32
    };
    size_t blen = 0;
    uint8_t *bad_sc = build_fa4_v2_blob(1, q8, &blen, true);
    assert(tripi_mkkv_parse(bad_sc, blen, &p, err, sizeof(err)) == 0);
    assert(tripi_mkkv_dequant_layer_to_f16(&p.layers[0], p.n_tokens, p.n_kv_heads,
                                           k_ring, v_ring, ring, 0, 0, 128, 1e6,
                                           err, sizeof(err)) != 0);
    free(bad_sc);

    /* Reject nonzero RoPE rebase on local layer */
    TriPiMkkvLayerView local_lv = p.layers[0];
    local_lv.is_global = false;
    assert(tripi_mkkv_dequant_layer_to_f16(&local_lv, 1, 2, k_ring, v_ring, ring, 0, 16, 128, 1e6,
                                           err, sizeof(err)) != 0);

    /* Reject FP16 narrowing overflow: BF16 65536.0 -> +Inf in FP16, and INT8 127 * 1024 -> +Inf in FP16 */
    {
        TriPiMkkvQuant qbf[4] = {
            TRIPI_MKKV_QUANT_BF16, TRIPI_MKKV_QUANT_BF16,
            TRIPI_MKKV_QUANT_BF16, TRIPI_MKKV_QUANT_BF16
        };
        size_t olen = 0;
        uint8_t *ov_bf = build_fa4_v2_blob(1, qbf, &olen, false);
        /* Layer 0 k_data starts at header(20)+desc(24)=44; write BF16 65536.0 (0x4780) */
        put_u16_le(ov_bf + 20 + 24, 0x4780u);
        assert(tripi_mkkv_parse(ov_bf, olen, &p, err, sizeof(err)) == 0);
        assert(tripi_mkkv_validate_numeric(&p, err, sizeof(err)) != 0);
        assert(tripi_mkkv_dequant_layer_to_f16(&p.layers[0], 1, 2, k_ring, v_ring, ring, 0, 0, 128, 1e6,
                                               err, sizeof(err)) != 0);
        free(ov_bf);

        uint8_t *ov_i8 = build_fa4_v2_blob(1, q8, &olen, false);
        assert(tripi_mkkv_parse(ov_i8, olen, &p, err, sizeof(err)) == 0);
        /* Set first K element to 127 and first K scale to FP16 1024.0 */
        ((int8_t *)p.layers[0].k_data)[0] = 127;
        put_u16_le((uint8_t *)p.layers[0].k_scales_f16, tripi_mkkv_f32_to_f16_bits(1024.0f));
        assert(tripi_mkkv_validate_numeric(&p, err, sizeof(err)) != 0);
        assert(tripi_mkkv_dequant_layer_to_f16(&p.layers[0], 1, 2, k_ring, v_ring, ring, 0, 0, 128, 1e6,
                                               err, sizeof(err)) != 0);
        free(ov_i8);

        /* Reject offset-dependent RoPE FP16 overflow: pair (50000, 50000) fits unrotated in FP16
         * (max 65504) but overflows FP16 after rotation by +1 radian (50000*(cos1+sin1) ~= 69089). */
        uint8_t *ov_rot = build_fa4_v2_blob(1, qbf, &olen, false);
        assert(tripi_mkkv_parse(ov_rot, olen, &p, err, sizeof(err)) == 0);
        uint16_t bf_50k = 0x4743u; /* BF16 ~49920.0 */
        /* head_dim=512, half=256 */
        put_u16_le((uint8_t *)p.layers[0].k_data + 0u * 2u, bf_50k);
        put_u16_le((uint8_t *)p.layers[0].k_data + 256u * 2u, bf_50k);
        assert(tripi_mkkv_validate_numeric(&p, err, sizeof(err)) == 0);
        assert(tripi_mkkv_validate_numeric_at_offset(&p, 1, 128, 1000000.0, err, sizeof(err)) != 0);
        free(ov_rot);
    }

    free(k_ring);
    free(v_ring);
    printf("ok v2 mixed parse, dequant, and fail-closed rejections\n");
}

static void test_proportional_rope_rebase(void) {
    const int hd = 512, rope_dim = 128, half = hd / 2, pairs = rope_dim / 2;
    const double base = 1000000.0;
    float key[512], orig[512];
    for (int i = 0; i < hd; i++) {
        key[i] = sinf((float)i * 0.137f) * 2.0f + (float)i * 0.01f;
        orig[i] = key[i];
    }
    assert(tripi_mkkv_rebase_proportional_rope_f32(key, 1, hd, rope_dim, base, 64) == 0);
    /* Non-rotary slices [64..256) and [320..512) preserved bit-for-bit */
    for (int j = pairs; j < half; j++) {
        uint32_t a, b, c, d;
        memcpy(&a, &key[j], 4); memcpy(&b, &orig[j], 4);
        memcpy(&c, &key[j + half], 4); memcpy(&d, &orig[j + half], 4);
        assert(a == b && c == d);
    }
    /* Verify exact proportional formula */
    for (int j = 0; j < pairs; j++) {
        double theta = 64.0 * pow(base, -(2.0 * (double)j) / (double)hd);
        double cs = cos(theta), sn = sin(theta);
        float e0 = (float)((double)orig[j] * cs - (double)orig[j + half] * sn);
        float e1 = (float)((double)orig[j] * sn + (double)orig[j + half] * cs);
        assert(fabsf(key[j] - e0) < 1e-5f);
        assert(fabsf(key[j + half] - e1) < 1e-5f);
    }
    /* Exact round-trip with -64 */
    assert(tripi_mkkv_rebase_proportional_rope_f32(key, 1, hd, rope_dim, base, -64) == 0);
    for (int i = 0; i < hd; i++) {
        assert(fabsf(key[i] - orig[i]) < 1e-4f);
    }
    printf("ok Gemma4 proportional RoPE rebase\n");
}

static void test_encode_decode_roundtrip(void) {
    const uint32_t n_tok = 4;
    const uint16_t nkv = 2, hd = 512;
    const size_t n_elems = (size_t)n_tok * nkv * hd;
    uint16_t *k_src[4], *v_src[4];
    for (int li = 0; li < 4; li++) {
        k_src[li] = (uint16_t *)calloc(n_elems, sizeof(uint16_t));
        v_src[li] = (uint16_t *)calloc(n_elems, sizeof(uint16_t));
        for (size_t e = 0; e < n_elems; e++) {
            float fk = sinf((float)(e + (size_t)li * 31u) * 0.037f) * 1.5f;
            float fv = cosf((float)(e + (size_t)li * 17u) * 0.029f) * 1.25f;
            k_src[li][e] = tripi_mkkv_f32_to_f16_bits(fk);
            v_src[li][e] = tripi_mkkv_f32_to_f16_bits(fv);
        }
    }
    const uint8_t lqs[4] = { 3, 3, 2, 1 }; /* int4, int4, int8, bf16 */
    uint8_t *blob = NULL;
    size_t blob_len = 0;
    char err[256] = {0};
    const uint16_t *kc[4] = { k_src[0], k_src[1], k_src[2], k_src[3] };
    const uint16_t *vc[4] = { v_src[0], v_src[1], v_src[2], v_src[3] };
    assert(tripi_mkkv_encode_v2_from_f16_layers(TRIPI_MKKV_SCOPE_FA_5_11_17_23, lqs,
                                                nkv, n_tok, kc, vc, &blob, &blob_len,
                                                err, sizeof(err)) == 0);
    TriPiMkkvParsed p;
    assert(tripi_mkkv_parse(blob, blob_len, &p, err, sizeof(err)) == 0);

    uint16_t *kr = (uint16_t *)calloc(n_elems, sizeof(uint16_t));
    uint16_t *vr = (uint16_t *)calloc(n_elems, sizeof(uint16_t));
    const float max_tol[4] = { 0.25f, 0.25f, 0.02f, 0.01f };
    for (int li = 0; li < 4; li++) {
        memset(kr, 0, n_elems * sizeof(uint16_t));
        memset(vr, 0, n_elems * sizeof(uint16_t));
        assert(tripi_mkkv_dequant_layer_to_f16(&p.layers[li], n_tok, nkv, kr, vr,
                                               (int32_t)n_tok, 0, 0, 128, 1e6,
                                               err, sizeof(err)) == 0);
        float max_e = 0.0f;
        for (size_t e = 0; e < n_elems; e++) {
            float ek = fabsf(tripi_mkkv_f16_to_f32(kr[e]) - tripi_mkkv_f16_to_f32(k_src[li][e]));
            float ev = fabsf(tripi_mkkv_f16_to_f32(vr[e]) - tripi_mkkv_f16_to_f32(v_src[li][e]));
            if (ek > max_e) max_e = ek;
            if (ev > max_e) max_e = ev;
        }
        assert(max_e <= max_tol[li]);
    }
    free(kr); free(vr); free(blob);
    for (int li = 0; li < 4; li++) { free(k_src[li]); free(v_src[li]); }
    printf("ok MKKV v2 encode/decode round-trip (bf16/int8_g32/int4_g32)\n");
}

static void test_dequant_rope_rebase_all_quants(void) {
    const uint32_t n_tok = 4;
    const uint16_t nkv = 2, hd = 512, rope_dim = 128;
    const int half = hd / 2, pairs = rope_dim / 2;
    const double base = 1000000.0;
    const int64_t delta_pos = 64;
    const size_t n_elems = (size_t)n_tok * nkv * hd;
    uint16_t *k_src[4], *v_src[4];
    for (int li = 0; li < 4; li++) {
        k_src[li] = (uint16_t *)calloc(n_elems, sizeof(uint16_t));
        v_src[li] = (uint16_t *)calloc(n_elems, sizeof(uint16_t));
        for (size_t e = 0; e < n_elems; e++) {
            float fk = sinf((float)(e + (size_t)li * 29u) * 0.041f) * 1.25f;
            float fv = cosf((float)(e + (size_t)li * 13u) * 0.031f) * 1.10f;
            k_src[li][e] = tripi_mkkv_f32_to_f16_bits(fk);
            v_src[li][e] = tripi_mkkv_f32_to_f16_bits(fv);
        }
    }
    const uint8_t lqs[4] = { 1, 2, 3, 1 }; /* bf16, int8_g32, int4_g32, bf16 */
    uint8_t *blob = NULL;
    size_t blob_len = 0;
    char err[256] = {0};
    const uint16_t *kc[4] = { k_src[0], k_src[1], k_src[2], k_src[3] };
    const uint16_t *vc[4] = { v_src[0], v_src[1], v_src[2], v_src[3] };
    assert(tripi_mkkv_encode_v2_from_f16_layers(TRIPI_MKKV_SCOPE_FA_5_11_17_23, lqs,
                                                nkv, n_tok, kc, vc, &blob, &blob_len,
                                                err, sizeof(err)) == 0);
    TriPiMkkvParsed p;
    assert(tripi_mkkv_parse(blob, blob_len, &p, err, sizeof(err)) == 0);

    uint16_t *k0 = (uint16_t *)calloc(n_elems, sizeof(uint16_t));
    uint16_t *v0 = (uint16_t *)calloc(n_elems, sizeof(uint16_t));
    uint16_t *kr = (uint16_t *)calloc(n_elems, sizeof(uint16_t));
    uint16_t *vr = (uint16_t *)calloc(n_elems, sizeof(uint16_t));

    for (int li = 0; li < 3; li++) {
        memset(k0, 0, n_elems * sizeof(uint16_t));
        memset(v0, 0, n_elems * sizeof(uint16_t));
        memset(kr, 0, n_elems * sizeof(uint16_t));
        memset(vr, 0, n_elems * sizeof(uint16_t));
        assert(tripi_mkkv_dequant_layer_to_f16(&p.layers[li], n_tok, nkv, k0, v0,
                                               (int32_t)n_tok, 0, 0, rope_dim, base,
                                               err, sizeof(err)) == 0);
        assert(tripi_mkkv_dequant_layer_to_f16(&p.layers[li], n_tok, nkv, kr, vr,
                                               (int32_t)n_tok, 0, delta_pos, rope_dim, base,
                                               err, sizeof(err)) == 0);
        float max_e = 0.0f;
        for (uint32_t t = 0; t < n_tok; t++) {
            for (uint16_t h = 0; h < nkv; h++) {
                size_t base_off = ((size_t)t * nkv + h) * hd;
                for (int j = 0; j < pairs; j++) {
                    double theta = (double)delta_pos * pow(base, -(2.0 * (double)j) / (double)hd);
                    double c = cos(theta), s = sin(theta);
                    double x0 = (double)tripi_mkkv_f16_to_f32(k0[base_off + (size_t)j]);
                    double x1 = (double)tripi_mkkv_f16_to_f32(k0[base_off + (size_t)(half + j)]);
                    float e0 = (float)(x0 * c - x1 * s);
                    float e1 = (float)(x0 * s + x1 * c);
                    float d0 = fabsf(tripi_mkkv_f16_to_f32(kr[base_off + (size_t)j]) - e0);
                    float d1 = fabsf(tripi_mkkv_f16_to_f32(kr[base_off + (size_t)(half + j)]) - e1);
                    if (d0 > max_e) max_e = d0;
                    if (d1 > max_e) max_e = d1;
                }
                for (int j = pairs; j < half; j++) {
                    assert(kr[base_off + (size_t)j] == k0[base_off + (size_t)j]);
                    assert(kr[base_off + (size_t)(half + j)] == k0[base_off + (size_t)(half + j)]);
                }
                for (int i = 0; i < hd; i++) {
                    assert(vr[base_off + (size_t)i] == v0[base_off + (size_t)i]);
                }
            }
        }
        assert(max_e <= 2e-3f);
    }
    /* Reject invalid RoPE parameters and non-finite inputs */
    assert(tripi_mkkv_dequant_layer_to_f16(&p.layers[0], n_tok, nkv, kr, vr,
                                           (int32_t)n_tok, 0, delta_pos, 127, base,
                                           err, sizeof(err)) != 0);
    assert(tripi_mkkv_dequant_layer_to_f16(&p.layers[0], n_tok, nkv, kr, vr,
                                           (int32_t)n_tok, 0, delta_pos, rope_dim, 0.5,
                                           err, sizeof(err)) != 0);
    free(k0); free(v0); free(kr); free(vr); free(blob);
    for (int li = 0; li < 4; li++) { free(k_src[li]); free(v_src[li]); }
    printf("ok MKKV v2 dequant+RoPE rebase (bf16/int8_g32/int4_g32, delta=+64)\n");
}

static void test_pld_l2_only(void) {
    TriPiPld *pld = tripi_pld_create(2, 12, 2);
    assert(pld != NULL);
    /* L1 prompt contains [10, 11, 12, 13, 14] */
    const int32_t prompt[6] = { 10, 11, 12, 13, 14, 99 };
    /* L2 corpus contains two blocks separated by sentinel: [20, 21, 22, 23, 24] and [30, 31, 32, 33] */
    const int32_t blk1[5] = { 20, 21, 22, 23, 24 };
    const int32_t blk2[4] = { 30, 31, 32, 33 };
    assert(tripi_pld_add_corpus_block(pld, blk1, 5) == 5);
    assert(tripi_pld_add_corpus_block(pld, blk2, 4) == 4);
    tripi_pld_begin_request(pld);
    tripi_pld_prefill(pld, prompt, 6, 0);

    int32_t out[8] = {0};
    /* L1-only echo [10, 11] MUST NOT be proposed by propose_l2_only */
    tripi_pld_commit(pld, (const int32_t[]){ 10 }, 1);
    assert(tripi_pld_propose_l2_only(pld, 11, 3, out) == 0);

    /* L2 2-gram match [20, 21] -> [22, 23, 24] */
    tripi_pld_commit(pld, (const int32_t[]){ 11, 20 }, 2);
    assert(tripi_pld_propose_l2_only(pld, 21, 3, out) == 3);
    assert(out[0] == 22 && out[1] == 23 && out[2] == 24);

    /* L2 3-gram match [20, 21, 22] -> [23, 24] (stops at sentinel, never bleeds into 30) */
    tripi_pld_commit(pld, (const int32_t[]){ 21 }, 1);
    assert(tripi_pld_propose_l2_only(pld, 22, 3, out) == 2);
    assert(out[0] == 23 && out[1] == 24);

    TriPiPldStats ps;
    tripi_pld_get_stats(pld, &ps);
    assert(ps.l2_proposals == 2 && ps.l2_proposed_tokens == 5 && ps.misses == 1);
    tripi_pld_end_request(pld);
    tripi_pld_destroy(pld);
    printf("ok tripi_pld_propose_l2_only (ignores L1, 2/3-gram L2 hits, sentinel safe)\n");
}

static void test_mkkv_cache(void) {
    assert(tripi_mkkv_cache_handle_valid("page_01:v2-alpha.bin"));
    assert(!tripi_mkkv_cache_handle_valid(""));
    assert(!tripi_mkkv_cache_handle_valid("../escape"));
    assert(!tripi_mkkv_cache_handle_valid("has space"));

    TriPiMkkvCache *c = tripi_mkkv_cache_create(128, 2);
    assert(c != NULL);
    const uint8_t b1[64] = { 1, 2, 3, 4 };
    const uint8_t b2[64] = { 5, 6, 7, 8 };
    const uint8_t b3[64] = { 9, 10, 11, 12 };

    assert(tripi_mkkv_cache_put(c, "tenant_a", "p1", b1, sizeof(b1), 16, false) == TRIPI_MKKV_CACHE_OK);
    /* Idempotent re-PUT with identical content refreshes LRU and returns OK */
    assert(tripi_mkkv_cache_put(c, "tenant_a", "p1", b1, sizeof(b1), 16, false) == TRIPI_MKKV_CACHE_OK);
    /* Immutable conflict: different content under existing handle returns CONFLICT and preserves original */
    assert(tripi_mkkv_cache_put(c, "tenant_a", "p1", b2, sizeof(b2), 32, true) == TRIPI_MKKV_CACHE_ERR_CONFLICT);
    /* Cross-tenant isolation */
    assert(tripi_mkkv_cache_get_ref(c, "tenant_b", "p1") == NULL);
    assert(!tripi_mkkv_cache_del(c, "tenant_b", "p1"));

    /* Ref-counted delete stays valid until release */
    TriPiMkkvCacheEntry *e1 = tripi_mkkv_cache_get_ref(c, "tenant_a", "p1");
    assert(e1 != NULL && e1->blob[0] == 1 && e1->n_tokens == 16 && strlen(e1->content_sha256) == 64);
    assert(tripi_mkkv_cache_put(c, "tenant_a", "p2", b2, sizeof(b2), 32, true) == TRIPI_MKKV_CACHE_OK);
    /* When ALL entries are pinned and cache is full, put fails with FULL and preserves existing entries */
    TriPiMkkvCacheEntry *e2 = tripi_mkkv_cache_get_ref(c, "tenant_a", "p2");
    assert(e2 != NULL && e2->blob[0] == 5);
    assert(tripi_mkkv_cache_put(c, "tenant_a", "p3", b3, sizeof(b3), 48, false) == TRIPI_MKKV_CACHE_ERR_FULL);
    tripi_mkkv_cache_release(c, e2);
    /* Now p2 is unpinned -> inserting p3 evicts unlocked p2, NOT pinned p1! */
    assert(tripi_mkkv_cache_put(c, "tenant_a", "p3", b3, sizeof(b3), 48, false) == TRIPI_MKKV_CACHE_OK);
    assert(tripi_mkkv_cache_get_ref(c, "tenant_a", "p2") == NULL);
    assert(tripi_mkkv_cache_del(c, "tenant_a", "p1"));
    assert(e1->blob[0] == 1); /* still alive until release */
    tripi_mkkv_cache_release(c, e1);

    TriPiMkkvCacheEntry *e3 = tripi_mkkv_cache_get_ref(c, "tenant_a", "p3");
    assert(e3 != NULL && e3->blob[0] == 9 && e3->n_tokens == 48);
    char e3_sha[65];
    memcpy(e3_sha, e3->content_sha256, sizeof(e3_sha));
    tripi_mkkv_cache_release(c, e3);

    /* Reject blob > max_bytes */
    uint8_t big[129] = {0};
    assert(tripi_mkkv_cache_put(c, "tenant_a", "big", big, sizeof(big), 1, false) == TRIPI_MKKV_CACHE_ERR_FULL);

    /* Reserved mkkv_ content-addressed namespace: mismatched digest returns CONFLICT; matching succeeds */
    assert(tripi_mkkv_cache_put(c, "tenant_a", "mkkv_00000000000000000000000000000000",
                                b1, sizeof(b1), 16, false) == TRIPI_MKKV_CACHE_ERR_CONFLICT);
    assert(tripi_mkkv_cache_put(c, "tenant_a", "mkkv_short",
                                b1, sizeof(b1), 16, false) == TRIPI_MKKV_CACHE_ERR_CONFLICT);
    char valid_ca[48];
    snprintf(valid_ca, sizeof(valid_ca), "mkkv_%.32s", e3_sha);
    assert(tripi_mkkv_cache_del(c, "tenant_a", "p3"));
    assert(tripi_mkkv_cache_put(c, "tenant_a", valid_ca, b3, sizeof(b3), 48, false) == TRIPI_MKKV_CACHE_OK);

    /* Mixed pinned + unpinned capacity failure (Codex R19-P2-01):
     * 128-byte cache holding 80B pinned + 40B unpinned rejects 64B admission with FULL
     * WITHOUT evicting the 40B unpinned entry. */
    TriPiMkkvCache *mc = tripi_mkkv_cache_create(128, 4);
    assert(mc != NULL);
    uint8_t b80[80] = { 10 };
    uint8_t b40[40] = { 20 };
    uint8_t b64[64] = { 30 };
    assert(tripi_mkkv_cache_put(mc, "t1", "pin80", b80, sizeof(b80), 8, false) == TRIPI_MKKV_CACHE_OK);
    assert(tripi_mkkv_cache_put(mc, "t1", "free40", b40, sizeof(b40), 4, false) == TRIPI_MKKV_CACHE_OK);
    TriPiMkkvCacheEntry *ep80 = tripi_mkkv_cache_get_ref(mc, "t1", "pin80");
    assert(ep80 != NULL);
    assert(tripi_mkkv_cache_put(mc, "t1", "new64", b64, sizeof(b64), 6, false) == TRIPI_MKKV_CACHE_ERR_FULL);
    TriPiMkkvCacheEntry *ef40 = tripi_mkkv_cache_get_ref(mc, "t1", "free40");
    assert(ef40 != NULL && ef40->blob[0] == 20); /* MUST NOT have been evicted! */
    tripi_mkkv_cache_release(mc, ef40);
    tripi_mkkv_cache_release(mc, ep80);
    tripi_mkkv_cache_destroy(mc);

    tripi_mkkv_cache_destroy(c);
    printf("ok tripi_mkkv_cache (immutable conflict, reserved mkkv_, mixed-pin 507 preserve, LRU, cross-tenant)\n");
}

int main(void) {
    test_f16_bf16_roundtrip();
    test_v2_mixed_parse_dequant_and_reject();
    test_proportional_rope_rebase();
    test_encode_decode_roundtrip();
    test_dequant_rope_rebase_all_quants();
    test_pld_l2_only();
    test_mkkv_cache();
    printf("test_mkkv_unit: ALL PASS\n");
    return 0;
}
