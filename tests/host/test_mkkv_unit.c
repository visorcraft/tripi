/*
 * test_mkkv_unit.c - Host ASan+UBSan+LSan and TSan unit tests for csrc/tripi_mkkv.c
 *                    and csrc/tripi_mkkv_cache.c (including R4 trusted provenance).
 */
#include <assert.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "tripi_hash.h"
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

static void test_pld_hint_local_vs_private_guard(void) {
    const int32_t hint_toks[6] = { 41, 42, 43, 44, 45, 46 };
    const int32_t prompt[2]    = { 41, 99 };
    int32_t out[8] = {0};

    /* Shared-cache privacy guard: is_private=true must block corpus indexing. */
    TriPiPld *guarded = tripi_pld_create(2, 12, 2);
    assert(guarded != NULL);
    assert(tripi_pld_add_corpus_block_ex(guarded, hint_toks, 6, true) == 0);
    tripi_pld_begin_request_ex(guarded, true);
    tripi_pld_prefill(guarded, prompt, 2, 0);
    tripi_pld_commit(guarded, (const int32_t[]){ 41 }, 1);
    assert(tripi_pld_propose_l2_only(guarded, 42, 3, out) == 0);
    TriPiPldStats gs;
    tripi_pld_get_stats(guarded, &gs);
    assert(gs.private_corpus_blocked == 1 && gs.corpus_tokens == 0);
    tripi_pld_end_request(guarded);
    tripi_pld_destroy(guarded);

    /* Request-local hint_pld: add_corpus_block indexes hints; begin_request_ex(true) scrubs L1 on end. */
    TriPiPld *local = tripi_pld_create(2, 12, 2);
    assert(local != NULL);
    assert(tripi_pld_add_corpus_block(local, hint_toks, 6) == 6);
    tripi_pld_begin_request_ex(local, true);
    tripi_pld_prefill(local, prompt, 2, 0);
    tripi_pld_commit(local, (const int32_t[]){ 41 }, 1);
    int kd = tripi_pld_propose_l2_only(local, 42, 3, out);
    assert(kd >= 2 && kd == 3);
    assert(out[0] == 43 && out[1] == 44 && out[2] == 45);
    tripi_pld_end_request(local);
    /* After end_request, L1 history is scrubbed so a follow-up request cannot match prior L1 tokens. */
    tripi_pld_begin_request_ex(local, false);
    assert(tripi_pld_propose(local, 42, 3, out, NULL) == 0);
    tripi_pld_end_request(local);
    tripi_pld_destroy(local);
    printf("ok tripi_pld hint local indexing + shared privacy guard + L1 scrub\n");
}

/* Helper: build a valid MKKV v2 blob for any scope/tokens/uniform-or-mixed quant with a
 * deterministic salt byte so distinct blobs produce distinct SHA-256 digests. */
static uint8_t *build_scoped_v2_blob(uint8_t scope_id, uint32_t n_tokens,
                                     TriPiMkkvQuant quant, uint8_t salt,
                                     size_t *out_len) {
    const uint16_t *lids = NULL;
    size_t n_layers = 0;
    assert(tripi_mkkv_scope_layers(scope_id, &lids, &n_layers) == 0);
    assert(n_layers > 0 && n_layers <= TRIPI_MKKV_MAX_LAYERS);

    uint8_t *buf = NULL;
    size_t cap = 0, len = 0;
    uint8_t hdr[TRIPI_MKKV_HEADER_BYTES];
    memset(hdr, 0, sizeof(hdr));
    memcpy(hdr, TRIPI_MKKV_MAGIC, 4);
    put_u16_le(hdr + 4, TRIPI_MKKV_VERSION_V2);
    hdr[6] = scope_id;
    hdr[7] = TRIPI_MKKV_QUANT_MIXED_V2;
    put_u16_le(hdr + 8, 0);
    put_u16_le(hdr + 10, 2);
    put_u32_le(hdr + 12, n_tokens);
    put_u16_le(hdr + 16, (uint16_t)n_layers);
    put_u16_le(hdr + 18, 0);
    len = append_buf(&buf, &cap, len, hdr, sizeof(hdr));

    uint8_t lq_id = (quant == TRIPI_MKKV_QUANT_BF16) ? 1u
                  : (quant == TRIPI_MKKV_QUANT_INT8_G32 ? 2u : 3u);
    uint8_t gs = (quant == TRIPI_MKKV_QUANT_BF16) ? 0u : 32u;

    for (size_t li = 0; li < n_layers; li++) {
        uint16_t lid = lids[li];
        uint16_t hd  = tripi_mkkv_is_global_layer(lid) ? 512u : 256u;
        size_t elems = (size_t)n_tokens * 2u * (size_t)hd;
        size_t ng    = elems / 32u;
        uint32_t dlen = (quant == TRIPI_MKKV_QUANT_BF16) ? (uint32_t)(elems * 2u)
                      : (quant == TRIPI_MKKV_QUANT_INT8_G32) ? (uint32_t)elems
                      : (uint32_t)(elems / 2u);
        uint32_t slen = (quant == TRIPI_MKKV_QUANT_BF16) ? 0u : (uint32_t)(ng * 2u);

        uint8_t desc[TRIPI_MKKV_V2_DESC_BYTES];
        memset(desc, 0, sizeof(desc));
        put_u16_le(desc + 0, lid);
        put_u16_le(desc + 2, hd);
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

        if (quant == TRIPI_MKKV_QUANT_BF16) {
            for (size_t e = 0; e < elems; e++) {
                float fk = (float)((int)((e + salt) % 13) - 6) * 0.125f;
                float fv = -fk * 0.5f;
                put_u16_le(kd + e * 2u, f32_to_bf16_trunc(fk));
                put_u16_le(vd + e * 2u, f32_to_bf16_trunc(fv));
            }
        } else if (quant == TRIPI_MKKV_QUANT_INT8_G32) {
            for (size_t e = 0; e < elems; e++) {
                ((int8_t *)kd)[e] = (int8_t)((int)((e + salt) % 11) - 5);
                ((int8_t *)vd)[e] = (int8_t)(5 - (int)((e + salt) % 11));
            }
            for (size_t g = 0; g < ng; g++) {
                put_u16_le(ks + g * 2u, tripi_mkkv_f32_to_f16_bits(0.125f));
                put_u16_le(vs + g * 2u, tripi_mkkv_f32_to_f16_bits(0.25f));
            }
        } else {
            for (size_t b = 0; b < dlen; b++) {
                int lo = (int)((b + salt) % 7) - 3;
                int hi = (int)((b + salt + 2u) % 7) - 3;
                kd[b] = (uint8_t)((lo & 0x0F) | ((hi & 0x0F) << 4));
                vd[b] = (uint8_t)((hi & 0x0F) | ((lo & 0x0F) << 4));
            }
            for (size_t g = 0; g < ng; g++) {
                put_u16_le(ks + g * 2u, tripi_mkkv_f32_to_f16_bits(0.25f));
                put_u16_le(vs + g * 2u, tripi_mkkv_f32_to_f16_bits(0.125f));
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

/* Helper: build a valid MKKV v1 blob (uniform quant) for DONOR_23_ONLY. */
static uint8_t *build_donor23_v1_blob(uint32_t n_tokens, TriPiMkkvQuant quant, uint8_t salt,
                                      size_t *out_len) {
    uint8_t *buf = NULL;
    size_t cap = 0, len = 0;
    uint8_t q1 = (uint8_t)quant;
    uint16_t gs = (quant == TRIPI_MKKV_QUANT_BF16) ? 0u : 32u;

    uint8_t hdr[TRIPI_MKKV_HEADER_BYTES];
    memset(hdr, 0, sizeof(hdr));
    memcpy(hdr, TRIPI_MKKV_MAGIC, 4);
    put_u16_le(hdr + 4, TRIPI_MKKV_VERSION_V1);
    hdr[6] = TRIPI_MKKV_SCOPE_DONOR_23_ONLY;
    hdr[7] = q1;
    put_u16_le(hdr + 8, gs);
    put_u16_le(hdr + 10, 2);
    put_u32_le(hdr + 12, n_tokens);
    put_u16_le(hdr + 16, 1);
    put_u16_le(hdr + 18, 0);
    len = append_buf(&buf, &cap, len, hdr, sizeof(hdr));

    size_t elems = (size_t)n_tokens * 2u * 512u;
    size_t ng = elems / 32u;
    uint32_t dlen = (quant == TRIPI_MKKV_QUANT_BF16) ? (uint32_t)(elems * 2u)
                  : (quant == TRIPI_MKKV_QUANT_INT8_G32) ? (uint32_t)elems
                  : (uint32_t)(elems / 2u);
    uint32_t slen = (quant == TRIPI_MKKV_QUANT_BF16) ? 0u : (uint32_t)(ng * 2u);

    uint8_t desc[TRIPI_MKKV_V1_DESC_BYTES];
    memset(desc, 0, sizeof(desc));
    put_u16_le(desc + 0, 23);
    put_u16_le(desc + 2, 512);
    desc[4] = 1; /* is_global */
    desc[5] = 0; /* reserved */
    put_u32_le(desc + 6, dlen);
    put_u32_le(desc + 10, dlen);
    put_u32_le(desc + 14, slen);
    put_u32_le(desc + 18, slen);
    len = append_buf(&buf, &cap, len, desc, sizeof(desc));

    uint8_t *kd = (uint8_t *)calloc(1, dlen);
    uint8_t *vd = (uint8_t *)calloc(1, dlen);
    uint8_t *ks = slen ? (uint8_t *)calloc(1, slen) : NULL;
    uint8_t *vs = slen ? (uint8_t *)calloc(1, slen) : NULL;
    assert(kd && vd);
    if (quant == TRIPI_MKKV_QUANT_INT4_G32) {
        memset(kd, (uint8_t)(0x21u ^ salt), dlen);
        memset(vd, (uint8_t)(0x12u ^ salt), dlen);
        for (size_t g = 0; g < ng; g++) {
            put_u16_le(ks + g * 2u, tripi_mkkv_f32_to_f16_bits(0.25f));
            put_u16_le(vs + g * 2u, tripi_mkkv_f32_to_f16_bits(0.25f));
        }
    } else if (quant == TRIPI_MKKV_QUANT_INT8_G32) {
        memset(kd, (int)(salt % 7), dlen);
        memset(vd, (int)((salt + 1) % 7), dlen);
        for (size_t g = 0; g < ng; g++) {
            put_u16_le(ks + g * 2u, tripi_mkkv_f32_to_f16_bits(0.125f));
            put_u16_le(vs + g * 2u, tripi_mkkv_f32_to_f16_bits(0.125f));
        }
    } else {
        for (size_t e = 0; e < elems; e++) {
            put_u16_le(kd + e * 2u, f32_to_bf16_trunc(0.25f));
            put_u16_le(vd + e * 2u, f32_to_bf16_trunc(-0.25f));
        }
    }
    len = append_buf(&buf, &cap, len, kd, dlen);
    len = append_buf(&buf, &cap, len, vd, dlen);
    if (slen) {
        len = append_buf(&buf, &cap, len, ks, slen);
        len = append_buf(&buf, &cap, len, vs, slen);
    }
    free(kd); free(vd); free(ks); free(vs);
    *out_len = len;
    return buf;
}

static void test_mkkv_cache(void) {
    assert(tripi_mkkv_cache_handle_valid("page_01:v2-alpha.bin"));
    assert(!tripi_mkkv_cache_handle_valid(""));
    assert(!tripi_mkkv_cache_handle_valid("../escape"));
    assert(!tripi_mkkv_cache_handle_valid("has space"));

    /* Build compact valid MKKV v2 blobs (DONOR_23_ONLY INT4_G32 1 tok = 1196 bytes each) */
    size_t l1 = 0, l2 = 0, l3 = 0, lbig = 0;
    uint8_t *b1 = build_scoped_v2_blob(TRIPI_MKKV_SCOPE_DONOR_23_ONLY, 1, TRIPI_MKKV_QUANT_INT4_G32, 1, &l1);
    uint8_t *b2 = build_scoped_v2_blob(TRIPI_MKKV_SCOPE_DONOR_22_23,   1, TRIPI_MKKV_QUANT_INT4_G32, 2, &l2);
    uint8_t *b3 = build_scoped_v2_blob(TRIPI_MKKV_SCOPE_DONOR_23_ONLY, 1, TRIPI_MKKV_QUANT_INT4_G32, 3, &l3);
    uint8_t *bbig = build_scoped_v2_blob(TRIPI_MKKV_SCOPE_DONOR_23_ONLY, 4, TRIPI_MKKV_QUANT_INT4_G32, 4, &lbig);
    assert(l1 == 1196u && l2 == 1796u && l3 == 1196u && lbig > 3000u);

    TriPiMkkvCache *c = tripi_mkkv_cache_create(3000u, 2);
    assert(c != NULL);

    /* Reject non-MKKV garbage bytes with ERR_INVALID */
    const uint8_t garbage[64] = { 1, 2, 3, 4 };
    assert(tripi_mkkv_cache_put(c, "tenant_a", "bad", garbage, sizeof(garbage), 16, false) == TRIPI_MKKV_CACHE_ERR_INVALID);
    assert(tripi_mkkv_cache_put_ex(c, "tenant_a", "bad", garbage, sizeof(garbage), NULL) == TRIPI_MKKV_CACHE_ERR_INVALID);

    /* Legacy put with spoofed n_tokens=999, has_local=true MUST derive true byte header values (1, false)! */
    assert(tripi_mkkv_cache_put(c, "tenant_a", "p1", b1, l1, 999, true) == TRIPI_MKKV_CACHE_OK);
    /* Idempotent re-PUT with identical content refreshes LRU and returns OK */
    assert(tripi_mkkv_cache_put(c, "tenant_a", "p1", b1, l1, 1, false) == TRIPI_MKKV_CACHE_OK);
    /* Immutable conflict: different content under existing handle returns CONFLICT and preserves original */
    assert(tripi_mkkv_cache_put(c, "tenant_a", "p1", b2, l2, 1, true) == TRIPI_MKKV_CACHE_ERR_CONFLICT);
    /* Cross-tenant isolation */
    assert(tripi_mkkv_cache_get_ref(c, "tenant_b", "p1") == NULL);
    assert(!tripi_mkkv_cache_del(c, "tenant_b", "p1"));

    /* Verify byte-derived geometry strictly ignored caller's spoofed claims */
    TriPiMkkvCacheEntry *e1 = tripi_mkkv_cache_get_ref(c, "tenant_a", "p1");
    assert(e1 != NULL);
    assert(e1->n_tokens == 1u);
    assert(e1->has_local == false);
    assert(e1->scope_id == TRIPI_MKKV_SCOPE_DONOR_23_ONLY);
    assert(e1->mkkv_version == 2u && e1->is_mixed_v2 == true);
    assert(e1->is_uniform_quant == true && e1->page_quant == TRIPI_MKKV_QUANT_INT4_G32);
    assert(e1->quant_mask == TRIPI_MKKV_QUANT_MASK_INT4_G32);
    assert(e1->n_layers == 1u && e1->layer_mask == (1ULL << 23));
    assert(e1->provenance.provenance_trust == TRIPI_MKKV_PROV_CLIENT_UNTRUSTED);
    assert(strlen(e1->content_sha256) == 64u);

    /* p2 has local layer 22 + global layer 23 -> has_local derived as true even if caller claims false */
    assert(tripi_mkkv_cache_put(c, "tenant_a", "p2", b2, l2, 777, false) == TRIPI_MKKV_CACHE_OK);
    TriPiMkkvCacheEntry *e2 = tripi_mkkv_cache_get_ref(c, "tenant_a", "p2");
    assert(e2 != NULL && e2->n_tokens == 1u && e2->has_local == true);
    assert(e2->scope_id == TRIPI_MKKV_SCOPE_DONOR_22_23);
    assert(e2->layer_mask == ((1ULL << 22) | (1ULL << 23)));

    /* When ALL entries are pinned and cache is full, put fails with FULL and preserves existing entries */
    assert(tripi_mkkv_cache_put(c, "tenant_a", "p3", b3, l3, 1, false) == TRIPI_MKKV_CACHE_ERR_FULL);
    tripi_mkkv_cache_release(c, e2);
    /* Now p2 is unpinned -> inserting p3 evicts unlocked p2, NOT pinned p1! */
    assert(tripi_mkkv_cache_put(c, "tenant_a", "p3", b3, l3, 1, false) == TRIPI_MKKV_CACHE_OK);
    assert(tripi_mkkv_cache_get_ref(c, "tenant_a", "p2") == NULL);
    assert(tripi_mkkv_cache_del(c, "tenant_a", "p1"));
    assert(memcmp(e1->blob, b1, l1) == 0); /* still alive until release */
    tripi_mkkv_cache_release(c, e1);

    TriPiMkkvCacheEntry *e3 = tripi_mkkv_cache_get_ref(c, "tenant_a", "p3");
    assert(e3 != NULL && memcmp(e3->blob, b3, l3) == 0 && e3->n_tokens == 1u);
    char e3_sha[65];
    memcpy(e3_sha, e3->content_sha256, sizeof(e3_sha));
    tripi_mkkv_cache_release(c, e3);

    /* Reject valid blob > max_bytes with FULL (and CONFLICT if targeting an existing handle!) */
    assert(tripi_mkkv_cache_put(c, "tenant_a", "big", bbig, lbig, 4, false) == TRIPI_MKKV_CACHE_ERR_FULL);
    assert(tripi_mkkv_cache_put(c, "tenant_a", "p3", bbig, lbig, 4, false) == TRIPI_MKKV_CACHE_ERR_CONFLICT);

    /* Reserved mkkv_ content-addressed namespace: mismatched digest returns CONFLICT; matching succeeds */
    assert(tripi_mkkv_cache_put(c, "tenant_a", "mkkv_00000000000000000000000000000000",
                                b1, l1, 1, false) == TRIPI_MKKV_CACHE_ERR_CONFLICT);
    assert(tripi_mkkv_cache_put(c, "tenant_a", "mkkv_short",
                                b1, l1, 1, false) == TRIPI_MKKV_CACHE_ERR_CONFLICT);
    char valid_ca[48];
    assert(tripi_mkkv_cache_make_content_handle(e3_sha, valid_ca) == 0);
    assert(tripi_mkkv_cache_del(c, "tenant_a", "p3"));
    assert(tripi_mkkv_cache_put(c, "tenant_a", valid_ca, b3, l3, 1, false) == TRIPI_MKKV_CACHE_OK);

    /* Mixed pinned + unpinned capacity failure (Codex R19-P2-01):
     * 3200-byte cache holding ~1796B pinned + ~1196B unpinned rejects ~1796B admission with FULL
     * WITHOUT evicting the ~1196B unpinned entry. */
    TriPiMkkvCache *mc = tripi_mkkv_cache_create(3200u, 4);
    assert(mc != NULL);
    size_t l2b = 0;
    uint8_t *b2b = build_scoped_v2_blob(TRIPI_MKKV_SCOPE_DONOR_22_23, 1, TRIPI_MKKV_QUANT_INT4_G32, 9, &l2b);
    assert(tripi_mkkv_cache_put(mc, "t1", "pin_hi", b2, l2, 1, true) == TRIPI_MKKV_CACHE_OK);
    assert(tripi_mkkv_cache_put(mc, "t1", "free_lo", b1, l1, 1, false) == TRIPI_MKKV_CACHE_OK);
    TriPiMkkvCacheEntry *ep = tripi_mkkv_cache_get_ref(mc, "t1", "pin_hi");
    assert(ep != NULL);
    assert(tripi_mkkv_cache_put(mc, "t1", "new_hi", b2b, l2b, 1, true) == TRIPI_MKKV_CACHE_ERR_FULL);
    TriPiMkkvCacheEntry *ef = tripi_mkkv_cache_get_ref(mc, "t1", "free_lo");
    assert(ef != NULL && memcmp(ef->blob, b1, l1) == 0); /* MUST NOT have been evicted! */
    tripi_mkkv_cache_release(mc, ef);
    tripi_mkkv_cache_release(mc, ep);
    assert(tripi_mkkv_cache_active_refs(mc) == 0u);
    tripi_mkkv_cache_destroy(mc);
    free(b2b);

    assert(tripi_mkkv_cache_active_refs(c) == 0u);
    tripi_mkkv_cache_destroy(c);
    free(b1); free(b2); free(b3); free(bbig);
    printf("ok tripi_mkkv_cache (byte-derived geometry, immutable conflict, reserved mkkv_, mixed-pin FULL preserve, LRU, cross-tenant)\n");
}

static TriPiMkkvCtxCompatInput make_base_ctx_input(const char *tenant, const char *doc_id,
                                                   const char *doc_rev, const char *prefix_sha) {
    TriPiMkkvCtxCompatInput in;
    memset(&in, 0, sizeof(in));
    in.model_fp                 = "gemma4-e2b:sha256-model-v1";
    in.tokenizer_fp             = "tok-gemma4-v1";
    in.adapter_digest           = "";
    in.template_id              = "gemma4";
    in.renderer_digest          = "renderer-v1";
    in.enable_thinking          = false;
    in.tenant_id                = tenant;
    in.doc_id                   = doc_id;
    in.doc_rev                  = doc_rev;
    in.compatible_prefix_sha256 = prefix_sha;
    in.pos_policy               = TRIPI_MKKV_POS_ZERO_OFFSET_EXACT;
    in.pos_offset               = 0;
    in.scope_id                 = TRIPI_MKKV_SCOPE_FA_5_11_17_23;
    in.quant_mask               = TRIPI_MKKV_QUANT_MASK_INT4_G32;
    in.kv_window                = 1024;
    in.global_kv_ring           = 4096;
    in.rope_dim                 = 128;
    in.rope_base                = 1000000.0;
    return in;
}

static void test_mkkv_provenance_and_auto_routing(void) {
    /* 1. Compute canonical token-prefix digest & verify single-token / length sensitivity */
    const int32_t toks_v1[4] = { 2, 101, 202, 303 };
    const int32_t toks_v2[4] = { 2, 101, 202, 304 };
    const int32_t toks_sh[3] = { 2, 101, 202 };
    char pre_v1[65], pre_v2[65], pre_sh[65];
    assert(tripi_mkkv_compute_token_prefix_sha256(toks_v1, 4, pre_v1) == 0);
    assert(tripi_mkkv_compute_token_prefix_sha256(toks_v2, 4, pre_v2) == 0);
    assert(tripi_mkkv_compute_token_prefix_sha256(toks_sh, 3, pre_sh) == 0);
    assert(tripi_mkkv_cache_sha256_valid(pre_v1));
    assert(strcmp(pre_v1, pre_v2) != 0);
    assert(strcmp(pre_v1, pre_sh) != 0);
    assert(tripi_mkkv_compute_token_prefix_sha256(NULL, 4, pre_v1) != 0);
    assert(tripi_mkkv_compute_token_prefix_sha256(toks_v1, 0, pre_v1) != 0);
    assert(tripi_mkkv_compute_token_prefix_sha256(toks_v1, 4, pre_v1) == 0);

    /* 2. Build real mixed-quant v2 FA4 blob + v1 blob + local-layer blob */
    const TriPiMkkvQuant q_mixed[4] = {
        TRIPI_MKKV_QUANT_INT4_G32, TRIPI_MKKV_QUANT_INT8_G32,
        TRIPI_MKKV_QUANT_INT4_G32, TRIPI_MKKV_QUANT_BF16
    };
    size_t mixed_len = 0;
    uint8_t *mixed_blob = build_fa4_v2_blob(2, q_mixed, &mixed_len, false);
    TriPiMkkvParsed mp_mixed;
    char err[256] = {0};
    assert(tripi_mkkv_parse(mixed_blob, mixed_len, &mp_mixed, err, sizeof(err)) == 0);
    TriPiMkkvPageSummary sum_mixed;
    tripi_mkkv_summarize_parsed(&mp_mixed, &sum_mixed);
    assert(sum_mixed.layer_mask == ((1ULL << 5) | (1ULL << 11) | (1ULL << 17) | (1ULL << 23)));
    assert(sum_mixed.quant_mask == (TRIPI_MKKV_QUANT_MASK_BF16 |
                                    TRIPI_MKKV_QUANT_MASK_INT8_G32 |
                                    TRIPI_MKKV_QUANT_MASK_INT4_G32));
    assert(sum_mixed.has_local == false);
    assert(!sum_mixed.is_uniform_quant);
    assert(strcmp(tripi_mkkv_summary_quant_label(&sum_mixed), "mixed_v2") == 0);
    assert(strcmp(tripi_mkkv_scope_name(sum_mixed.scope_id), "fa_5_11_17_23") == 0);

    size_t v1_len = 0;
    uint8_t *v1_blob = build_donor23_v1_blob(2, TRIPI_MKKV_QUANT_INT8_G32, 7, &v1_len);
    size_t loc_len = 0;
    uint8_t *loc_blob = build_scoped_v2_blob(TRIPI_MKKV_SCOPE_DONOR_22_23, 2,
                                             TRIPI_MKKV_QUANT_INT4_G32, 11, &loc_len);
    size_t g1_len = 0, g2_len = 0;
    uint8_t *g1_blob = build_scoped_v2_blob(TRIPI_MKKV_SCOPE_FA_5_11_17_23, 2,
                                            TRIPI_MKKV_QUANT_INT4_G32, 13, &g1_len);
    uint8_t *g2_blob = build_scoped_v2_blob(TRIPI_MKKV_SCOPE_FA_5_11_17_23, 2,
                                            TRIPI_MKKV_QUANT_INT4_G32, 17, &g2_len);

    /* 3. Verify ctx_compat_sha256 changes for EVERY single bound dimension */
    TriPiMkkvCtxCompatInput base = make_base_ctx_input("tenant_alpha", "docs/arch.md", "rev-001", pre_v1);
    char ctx_base[65], ctx_alt[65];
    assert(tripi_mkkv_compute_ctx_compat_sha256(&base, ctx_base) == 0);
    assert(tripi_mkkv_cache_sha256_valid(ctx_base));

    /* Deterministic repeat */
    assert(tripi_mkkv_compute_ctx_compat_sha256(&base, ctx_alt) == 0);
    assert(strcmp(ctx_base, ctx_alt) == 0);

    /* Model mismatch */
    TriPiMkkvCtxCompatInput mod = base;
    mod.model_fp = "gemma4-e2b:sha256-model-v2";
    assert(tripi_mkkv_compute_ctx_compat_sha256(&mod, ctx_alt) == 0 && strcmp(ctx_base, ctx_alt) != 0);

    /* Tokenizer mismatch */
    mod = base;
    mod.tokenizer_fp = "tok-gemma4-v2";
    assert(tripi_mkkv_compute_ctx_compat_sha256(&mod, ctx_alt) == 0 && strcmp(ctx_base, ctx_alt) != 0);

    /* Adapter mismatch */
    mod = base;
    mod.adapter_digest = "lora:abc123@0.75";
    assert(tripi_mkkv_compute_ctx_compat_sha256(&mod, ctx_alt) == 0 && strcmp(ctx_base, ctx_alt) != 0);

    /* Template mismatch */
    mod = base;
    mod.template_id = "chatml";
    assert(tripi_mkkv_compute_ctx_compat_sha256(&mod, ctx_alt) == 0 && strcmp(ctx_base, ctx_alt) != 0);

    /* Renderer / thinking mismatch */
    mod = base;
    mod.renderer_digest = "renderer-v2";
    assert(tripi_mkkv_compute_ctx_compat_sha256(&mod, ctx_alt) == 0 && strcmp(ctx_base, ctx_alt) != 0);
    mod = base;
    mod.enable_thinking = true;
    assert(tripi_mkkv_compute_ctx_compat_sha256(&mod, ctx_alt) == 0 && strcmp(ctx_base, ctx_alt) != 0);

    /* Tenant mismatch */
    mod = base;
    mod.tenant_id = "tenant_beta";
    assert(tripi_mkkv_compute_ctx_compat_sha256(&mod, ctx_alt) == 0 && strcmp(ctx_base, ctx_alt) != 0);

    /* Document revision mismatch */
    mod = base;
    mod.doc_rev = "rev-002";
    assert(tripi_mkkv_compute_ctx_compat_sha256(&mod, ctx_alt) == 0 && strcmp(ctx_base, ctx_alt) != 0);

    /* Actual token-prefix digest mismatch */
    mod = base;
    mod.compatible_prefix_sha256 = pre_v2;
    assert(tripi_mkkv_compute_ctx_compat_sha256(&mod, ctx_alt) == 0 && strcmp(ctx_base, ctx_alt) != 0);

    /* Position policy mismatch (both policy kind AND offset) */
    mod = base;
    mod.pos_policy = TRIPI_MKKV_POS_GLOBAL_ROPE_REBASED;
    mod.pos_offset = 0; /* same offset=0, different pos_policy must still differ! */
    assert(tripi_mkkv_compute_ctx_compat_sha256(&mod, ctx_alt) == 0 && strcmp(ctx_base, ctx_alt) != 0);
    mod = base;
    mod.pos_policy = TRIPI_MKKV_POS_GLOBAL_ROPE_REBASED;
    mod.pos_offset = 64;
    assert(tripi_mkkv_compute_ctx_compat_sha256(&mod, ctx_alt) == 0 && strcmp(ctx_base, ctx_alt) != 0);

    /* Reject blob containing non-finite F16 scale inside cache put_ex (fail closed) */
    {
        const TriPiMkkvQuant q8[4] = {
            TRIPI_MKKV_QUANT_INT8_G32, TRIPI_MKKV_QUANT_INT8_G32,
            TRIPI_MKKV_QUANT_INT8_G32, TRIPI_MKKV_QUANT_INT8_G32
        };
        size_t bad_len = 0;
        uint8_t *bad_blob = build_fa4_v2_blob(1, q8, &bad_len, true);
        TriPiMkkvCache *tmpc = tripi_mkkv_cache_create(1024u * 1024u, 4);
        assert(tmpc != NULL);
        assert(tripi_mkkv_cache_put_ex(tmpc, "tenant_alpha", "bad_nf", bad_blob, bad_len, NULL) == TRIPI_MKKV_CACHE_ERR_INVALID);
        tripi_mkkv_cache_destroy(tmpc);
        free(bad_blob);
    }

    /* Inline blob path preserved alongside cache: offset-aware numeric check + local offset reject */
    {
        TriPiMkkvParsed p_g, p_l;
        assert(tripi_mkkv_parse(g1_blob, g1_len, &p_g, err, sizeof(err)) == 0);
        assert(tripi_mkkv_validate_numeric_at_offset(&p_g, 0, 128, 1000000.0, err, sizeof(err)) == 0);
        assert(tripi_mkkv_validate_numeric_at_offset(&p_g, 16, 128, 1000000.0, err, sizeof(err)) == 0);
        assert(tripi_mkkv_parse(loc_blob, loc_len, &p_l, err, sizeof(err)) == 0);
        assert(tripi_mkkv_validate_numeric_at_offset(&p_l, 0, 128, 1000000.0, err, sizeof(err)) == 0);
        assert(tripi_mkkv_validate_numeric_at_offset(&p_l, 16, 128, 1000000.0, err, sizeof(err)) != 0);
    }

    /* Invalid position policy combinations fail closed */
    mod = base;
    mod.pos_policy = TRIPI_MKKV_POS_ZERO_OFFSET_EXACT;
    mod.pos_offset = 16; /* nonzero offset with ZERO_OFFSET_EXACT must fail! */
    assert(tripi_mkkv_compute_ctx_compat_sha256(&mod, ctx_alt) != 0);
    mod = base;
    mod.pos_policy = TRIPI_MKKV_POS_GLOBAL_ROPE_REBASED;
    mod.scope_id   = TRIPI_MKKV_SCOPE_DONOR_22_23; /* local layer with GLOBAL_ROPE_REBASED must fail! */
    assert(tripi_mkkv_compute_ctx_compat_sha256(&mod, ctx_alt) != 0);

    /* 4. Trust invariant: forged client provenance claims NEVER qualify for auto-lookup! */
    TriPiMkkvCache *c = tripi_mkkv_cache_create(4u * 1024u * 1024u, 16);
    assert(c != NULL);

    /* Case A: Client-supplied doc_id + compatible_prefix_sha256 via client helper */
    TriPiMkkvPutMeta client_meta;
    assert(tripi_mkkv_put_meta_set_client(&client_meta, "docs/arch.md", "rev-001", pre_v1) == 0);
    /* Even if an attacker tries to forge the exact ctx_compat_sha256 on a CLIENT_UNTRUSTED entry: */
    memcpy(client_meta.ctx_compat_sha256, ctx_base, sizeof(ctx_base));
    assert(client_meta.provenance_trust == TRIPI_MKKV_PROV_CLIENT_UNTRUSTED);
    assert(tripi_mkkv_cache_put_ex(c, "tenant_alpha", "client_forged", g1_blob, g1_len, &client_meta) == TRIPI_MKKV_CACHE_OK);

    /* Auto-lookup MUST reject the forged CLIENT_UNTRUSTED page! */
    assert(tripi_mkkv_cache_lookup_auto_by_doc(c, "tenant_alpha", "docs/arch.md", ctx_base, pre_v1) == NULL);
    TriPiMkkvCacheStats st;
    tripi_mkkv_cache_stats(c, &st);
    assert(st.entries == 1u && st.doc_index_entries == 0u && st.auto_misses == 1u && st.auto_hits == 0u);

    /* Manual handle lookup for the client-uploaded page STILL works and is NEVER rerouted! */
    TriPiMkkvPageRef *mref = tripi_mkkv_cache_get_ref(c, "tenant_alpha", "client_forged");
    assert(mref != NULL && strcmp(mref->handle, "client_forged") == 0);
    assert(mref->provenance.provenance_trust == TRIPI_MKKV_PROV_CLIENT_UNTRUSTED);
    assert(strcmp(mref->provenance.doc_id, "docs/arch.md") == 0);
    tripi_mkkv_cache_release(c, mref);

    /* Case B: Server-verified provenance MUST succeed and qualify for auto-lookup */
    TriPiMkkvPutMeta verified_meta;
    assert(tripi_mkkv_put_meta_set_server_verified(&verified_meta, &base) == 0);
    assert(verified_meta.provenance_trust == TRIPI_MKKV_PROV_SERVER_VERIFIED);
    assert(strcmp(verified_meta.ctx_compat_sha256, ctx_base) == 0);

    /* SERVER_VERIFIED without digests OR without model_fp fails closed */
    TriPiMkkvPutMeta bad_verified = verified_meta;
    bad_verified.ctx_compat_sha256[0] = '\0';
    assert(tripi_mkkv_cache_put_ex(c, "tenant_alpha", "bad_v", g1_blob, g1_len, &bad_verified) == TRIPI_MKKV_CACHE_ERR_INVALID);
    bad_verified = verified_meta;
    bad_verified.model_fp[0] = '\0';
    assert(tripi_mkkv_cache_put_ex(c, "tenant_alpha", "bad_vm", g1_blob, g1_len, &bad_verified) == TRIPI_MKKV_CACHE_ERR_INVALID);

    /* Local-layer page with GLOBAL_ROPE_REBASED or nonzero pos_offset fails closed */
    TriPiMkkvPutMeta bad_pos = verified_meta;
    bad_pos.pos_policy = TRIPI_MKKV_POS_GLOBAL_ROPE_REBASED;
    bad_pos.pos_offset = 16;
    assert(tripi_mkkv_cache_put_ex(c, "tenant_alpha", "bad_loc", loc_blob, loc_len, &bad_pos) == TRIPI_MKKV_CACHE_ERR_INVALID);

    /* Admit verified page under handle "srv_v1" */
    assert(tripi_mkkv_cache_put_ex(c, "tenant_alpha", "srv_v1", g1_blob, g1_len, &verified_meta) == TRIPI_MKKV_CACHE_OK);
    tripi_mkkv_cache_stats(c, &st);
    assert(st.entries == 2u && st.doc_index_entries == 1u);

    /* Exact verified match returns retained ref pointing to "srv_v1" (NEVER "client_forged") */
    TriPiMkkvPageRef *aref = tripi_mkkv_cache_lookup_auto_by_doc(c, "tenant_alpha", "docs/arch.md", ctx_base, pre_v1);
    assert(aref != NULL);
    assert(strcmp(aref->handle, "srv_v1") == 0);
    assert(aref->provenance.provenance_trust == TRIPI_MKKV_PROV_SERVER_VERIFIED);
    assert(aref->n_tokens == 2u && aref->scope_id == TRIPI_MKKV_SCOPE_FA_5_11_17_23);
    assert(aref->layer_mask == ((1ULL << 5) | (1ULL << 11) | (1ULL << 17) | (1ULL << 23)));
    tripi_mkkv_cache_release(c, aref);

    /* Explicit manual handle lookup for "client_forged" STILL returns "client_forged" (never silently rerouted!) */
    mref = tripi_mkkv_cache_get_ref(c, "tenant_alpha", "client_forged");
    assert(mref != NULL && strcmp(mref->handle, "client_forged") == 0);
    tripi_mkkv_cache_release(c, mref);

    /* Wrong tenant, wrong doc_id, wrong ctx_compat_sha256, or wrong prefix_sha256 all miss! */
    assert(tripi_mkkv_cache_lookup_auto_by_doc(c, "tenant_beta",  "docs/arch.md",  ctx_base, pre_v1) == NULL);
    assert(tripi_mkkv_cache_lookup_auto_by_doc(c, "tenant_alpha", "docs/other.md", ctx_base, pre_v1) == NULL);
    assert(tripi_mkkv_cache_lookup_auto_by_doc(c, "tenant_alpha", "docs/arch.md",  ctx_alt,  pre_v1) == NULL);
    assert(tripi_mkkv_cache_lookup_auto_by_doc(c, "tenant_alpha", "docs/arch.md",  ctx_base, pre_v2) == NULL);

    /* 5. Metadata idempotence vs conflict checks */
    /* Identical bytes + identical metadata -> OK (idempotent) */
    assert(tripi_mkkv_cache_put_ex(c, "tenant_alpha", "srv_v1", g1_blob, g1_len, &verified_meta) == TRIPI_MKKV_CACHE_OK);

    /* Conflicting doc_id / doc_rev / prefix / ctx_compat / trust / pos_policy on SAME handle -> CONFLICT! */
    TriPiMkkvPutMeta diff = verified_meta;
    strcpy(diff.doc_id, "docs/other.md");
    assert(tripi_mkkv_cache_put_ex(c, "tenant_alpha", "srv_v1", g1_blob, g1_len, &diff) == TRIPI_MKKV_CACHE_ERR_CONFLICT);

    diff = verified_meta;
    strcpy(diff.doc_rev, "rev-999");
    assert(tripi_mkkv_cache_put_ex(c, "tenant_alpha", "srv_v1", g1_blob, g1_len, &diff) == TRIPI_MKKV_CACHE_ERR_CONFLICT);

    diff = verified_meta;
    memcpy(diff.compatible_prefix_sha256, pre_v2, sizeof(pre_v2));
    assert(tripi_mkkv_cache_put_ex(c, "tenant_alpha", "srv_v1", g1_blob, g1_len, &diff) == TRIPI_MKKV_CACHE_ERR_CONFLICT);

    diff = verified_meta;
    diff.provenance_trust = TRIPI_MKKV_PROV_CLIENT_UNTRUSTED;
    assert(tripi_mkkv_cache_put_ex(c, "tenant_alpha", "srv_v1", g1_blob, g1_len, &diff) == TRIPI_MKKV_CACHE_ERR_CONFLICT);

    /* Attempting to upgrade "client_forged" from CLIENT_UNTRUSTED to SERVER_VERIFIED -> CONFLICT! */
    assert(tripi_mkkv_cache_put_ex(c, "tenant_alpha", "client_forged", g1_blob, g1_len, &verified_meta) == TRIPI_MKKV_CACHE_ERR_CONFLICT);

    /* Duplicate SERVER_VERIFIED secondary key under a DIFFERENT handle -> CONFLICT! */
    assert(tripi_mkkv_cache_put_ex(c, "tenant_alpha", "srv_dup", g2_blob, g2_len, &verified_meta) == TRIPI_MKKV_CACHE_ERR_CONFLICT);

    /* Content-addressed mkkv_<sha> handle with identical bytes + different metadata -> CONFLICT! */
    char v1_sha[65], v1_ca[48];
    tripi_sha256_bytes_hex(v1_blob, v1_len, v1_sha);
    assert(tripi_mkkv_cache_make_content_handle(v1_sha, v1_ca) == 0);
    TriPiMkkvPutMeta ca_m1, ca_m2;
    assert(tripi_mkkv_put_meta_set_client(&ca_m1, "docs/v1.md", "r1", pre_v1) == 0);
    assert(tripi_mkkv_put_meta_set_client(&ca_m2, "docs/v1.md", "r2", pre_v1) == 0);
    assert(tripi_mkkv_cache_put_ex(c, "tenant_alpha", v1_ca, v1_blob, v1_len, &ca_m1) == TRIPI_MKKV_CACHE_OK);
    assert(tripi_mkkv_cache_put_ex(c, "tenant_alpha", v1_ca, v1_blob, v1_len, &ca_m1) == TRIPI_MKKV_CACHE_OK);
    assert(tripi_mkkv_cache_put_ex(c, "tenant_alpha", v1_ca, v1_blob, v1_len, &ca_m2) == TRIPI_MKKV_CACHE_ERR_CONFLICT);

    /* Verify MKKV v1 entry byte-derived fields */
    TriPiMkkvPageRef *v1_ref = tripi_mkkv_cache_get_ref(c, "tenant_alpha", v1_ca);
    assert(v1_ref != NULL && v1_ref->mkkv_version == 1u && !v1_ref->is_mixed_v2);
    assert(v1_ref->page_quant == TRIPI_MKKV_QUANT_INT8_G32 && v1_ref->quant_mask == TRIPI_MKKV_QUANT_MASK_INT8_G32);
    assert(v1_ref->layer_mask == (1ULL << 23) && v1_ref->n_tokens == 2u && !v1_ref->has_local);
    tripi_mkkv_cache_release(c, v1_ref);

    /* 6. Content / revision change coexists cleanly without returning stale rev-001! */
    TriPiMkkvCtxCompatInput rev2_in = make_base_ctx_input("tenant_alpha", "docs/arch.md", "rev-002", pre_v2);
    char ctx_rev2[65];
    assert(tripi_mkkv_compute_ctx_compat_sha256(&rev2_in, ctx_rev2) == 0);
    TriPiMkkvPutMeta rev2_meta;
    assert(tripi_mkkv_put_meta_set_server_verified(&rev2_meta, &rev2_in) == 0);
    assert(tripi_mkkv_cache_put_ex(c, "tenant_alpha", "srv_v2", g2_blob, g2_len, &rev2_meta) == TRIPI_MKKV_CACHE_OK);

    TriPiMkkvPageRef *r1 = tripi_mkkv_cache_lookup_auto_by_doc(c, "tenant_alpha", "docs/arch.md", ctx_base, pre_v1);
    TriPiMkkvPageRef *r2 = tripi_mkkv_cache_lookup_auto_by_doc(c, "tenant_alpha", "docs/arch.md", ctx_rev2, pre_v2);
    assert(r1 != NULL && strcmp(r1->handle, "srv_v1") == 0);
    assert(r2 != NULL && strcmp(r2->handle, "srv_v2") == 0);
    /* Deleting srv_v1 while holding r1 removes it from secondary index immediately, while r1 stays readable! */
    assert(tripi_mkkv_cache_del(c, "tenant_alpha", "srv_v1"));
    assert(tripi_mkkv_cache_lookup_auto_by_doc(c, "tenant_alpha", "docs/arch.md", ctx_base, pre_v1) == NULL);
    assert(memcmp(r1->blob, g1_blob, g1_len) == 0);
    /* Re-inserting srv_v1 after delete succeeds cleanly */
    assert(tripi_mkkv_cache_put_ex(c, "tenant_alpha", "srv_v1", g1_blob, g1_len, &verified_meta) == TRIPI_MKKV_CACHE_OK);
    tripi_mkkv_cache_release(c, r1);
    tripi_mkkv_cache_release(c, r2);

    /* 7. Mixed-quant v2 bind helper */
    TriPiMkkvCtxCompatInput mix_in = make_base_ctx_input("tenant_alpha", "docs/mixed.md", "rev-mix", pre_v1);
    tripi_mkkv_ctx_compat_bind_parsed(&mix_in, &mp_mixed);
    assert(mix_in.scope_id == TRIPI_MKKV_SCOPE_FA_5_11_17_23);
    assert(mix_in.quant_mask == sum_mixed.quant_mask);
    TriPiMkkvPutMeta mix_meta;
    assert(tripi_mkkv_put_meta_set_server_verified(&mix_meta, &mix_in) == 0);
    assert(tripi_mkkv_cache_put_ex(c, "tenant_alpha", "srv_mixed", mixed_blob, mixed_len, &mix_meta) == TRIPI_MKKV_CACHE_OK);
    TriPiMkkvPageRef *mix_ref = tripi_mkkv_cache_lookup_auto_by_doc(
        c, "tenant_alpha", "docs/mixed.md", mix_meta.ctx_compat_sha256, pre_v1);
    assert(mix_ref != NULL && !mix_ref->is_uniform_quant && mix_ref->quant_mask == sum_mixed.quant_mask);
    tripi_mkkv_cache_release(c, mix_ref);

    assert(tripi_mkkv_cache_active_refs(c) == 0u);
    tripi_mkkv_cache_destroy(c);
    free(mixed_blob); free(v1_blob); free(loc_blob); free(g1_blob); free(g2_blob);
    printf("ok R4 provenance trust, ctx_compat binding, auto-routing & conflict checks\n");
}

static void test_mkkv_wipes_eviction_and_secondary_index(void) {
    /* Verify LRU eviction, wipe_tenant, wipe_model, set_model, clear, and backward-shift hash delete */
    const int32_t toks[4] = { 10, 20, 30, 40 };
    char pre[65];
    assert(tripi_mkkv_compute_token_prefix_sha256(toks, 4, pre) == 0);

    size_t blen = 0;
    uint8_t *blob = build_scoped_v2_blob(TRIPI_MKKV_SCOPE_DONOR_23_ONLY, 1,
                                         TRIPI_MKKV_QUANT_INT4_G32, 21, &blen);

    /* A. LRU eviction MUST remove evicted entry from secondary index (zero stale hits!) */
    TriPiMkkvCache *lru = tripi_mkkv_cache_create(blen * 2u + 64u, 2);
    assert(lru != NULL);
    TriPiMkkvCtxCompatInput in1 = make_base_ctx_input("t1", "doc/1", "r1", pre);
    TriPiMkkvCtxCompatInput in2 = make_base_ctx_input("t1", "doc/2", "r1", pre);
    TriPiMkkvCtxCompatInput in3 = make_base_ctx_input("t1", "doc/3", "r1", pre);
    in1.scope_id = in2.scope_id = in3.scope_id = TRIPI_MKKV_SCOPE_DONOR_23_ONLY;
    TriPiMkkvPutMeta m1, m2, m3;
    assert(tripi_mkkv_put_meta_set_server_verified(&m1, &in1) == 0);
    assert(tripi_mkkv_put_meta_set_server_verified(&m2, &in2) == 0);
    assert(tripi_mkkv_put_meta_set_server_verified(&m3, &in3) == 0);

    assert(tripi_mkkv_cache_put_ex(lru, "t1", "h1", blob, blen, &m1) == TRIPI_MKKV_CACHE_OK);
    assert(tripi_mkkv_cache_put_ex(lru, "t1", "h2", blob, blen, &m2) == TRIPI_MKKV_CACHE_OK);
    /* Touch h1 via auto-lookup so h2 becomes the LRU victim */
    TriPiMkkvPageRef *r1 = tripi_mkkv_cache_lookup_auto_by_doc(lru, "t1", "doc/1", m1.ctx_compat_sha256, pre);
    assert(r1 != NULL);
    tripi_mkkv_cache_release(lru, r1);
    /* Insert h3 -> evicts h2 from BOTH primary table and secondary index! */
    assert(tripi_mkkv_cache_put_ex(lru, "t1", "h3", blob, blen, &m3) == TRIPI_MKKV_CACHE_OK);
    assert(tripi_mkkv_cache_lookup_auto_by_doc(lru, "t1", "doc/2", m2.ctx_compat_sha256, pre) == NULL);
    assert(tripi_mkkv_cache_get_ref(lru, "t1", "h2") == NULL);
    TriPiMkkvPageRef *r3 = tripi_mkkv_cache_lookup_auto_by_doc(lru, "t1", "doc/3", m3.ctx_compat_sha256, pre);
    assert(r3 != NULL && strcmp(r3->handle, "h3") == 0);
    tripi_mkkv_cache_release(lru, r3);
    TriPiMkkvCacheStats st;
    tripi_mkkv_cache_stats(lru, &st);
    assert(st.entries == 2u && st.doc_index_entries == 2u && st.evictions == 1u);
    tripi_mkkv_cache_destroy(lru);

    /* B. wipe_tenant, wipe_model, set_model, clear + retained ref safety */
    TriPiMkkvCache *c = tripi_mkkv_cache_create(blen * 64u, 32);
    assert(c != NULL);
    TriPiMkkvCtxCompatInput ma_t1 = make_base_ctx_input("tenant_1", "doc/shared", "r1", pre);
    TriPiMkkvCtxCompatInput ma_t2 = make_base_ctx_input("tenant_2", "doc/shared", "r1", pre);
    TriPiMkkvCtxCompatInput mb_t2 = make_base_ctx_input("tenant_2", "doc/shared", "r1", pre);
    ma_t1.scope_id = ma_t2.scope_id = mb_t2.scope_id = TRIPI_MKKV_SCOPE_DONOR_23_ONLY;
    ma_t1.model_fp = "model_A";
    ma_t2.model_fp = "model_A";
    mb_t2.model_fp = "model_B";
    TriPiMkkvPutMeta pm_a1, pm_a2, pm_b2;
    assert(tripi_mkkv_put_meta_set_server_verified(&pm_a1, &ma_t1) == 0);
    assert(tripi_mkkv_put_meta_set_server_verified(&pm_a2, &ma_t2) == 0);
    assert(tripi_mkkv_put_meta_set_server_verified(&pm_b2, &mb_t2) == 0);

    assert(tripi_mkkv_cache_put_ex(c, "tenant_1", "ha1", blob, blen, &pm_a1) == TRIPI_MKKV_CACHE_OK);
    assert(tripi_mkkv_cache_put_ex(c, "tenant_2", "ha2", blob, blen, &pm_a2) == TRIPI_MKKV_CACHE_OK);
    assert(tripi_mkkv_cache_put_ex(c, "tenant_2", "hb2", blob, blen, &pm_b2) == TRIPI_MKKV_CACHE_OK);

    /* Hold retained ref to ha1 while wiping tenant_1 */
    TriPiMkkvPageRef *held_a1 = tripi_mkkv_cache_lookup_auto_by_doc(c, "tenant_1", "doc/shared", pm_a1.ctx_compat_sha256, pre);
    assert(held_a1 != NULL);
    assert(tripi_mkkv_cache_wipe_tenant(c, "tenant_1") == 1u);
    assert(tripi_mkkv_cache_lookup_auto_by_doc(c, "tenant_1", "doc/shared", pm_a1.ctx_compat_sha256, pre) == NULL);
    assert(tripi_mkkv_cache_get_ref(c, "tenant_1", "ha1") == NULL);
    /* Retained ref stays safely readable until release! */
    assert(memcmp(held_a1->blob, blob, blen) == 0 && strcmp(held_a1->provenance.model_fp, "model_A") == 0);
    tripi_mkkv_cache_release(c, held_a1);

    /* tenant_2's entries are untouched; now wipe model_A while retaining ha2 */
    TriPiMkkvPageRef *held_a2 = tripi_mkkv_cache_lookup_auto_by_doc(c, "tenant_2", "doc/shared", pm_a2.ctx_compat_sha256, pre);
    assert(held_a2 != NULL);
    assert(tripi_mkkv_cache_wipe_model(c, "model_A") == 1u);
    assert(tripi_mkkv_cache_lookup_auto_by_doc(c, "tenant_2", "doc/shared", pm_a2.ctx_compat_sha256, pre) == NULL);
    /* model_B entry MUST survive wipe_model("model_A") */
    TriPiMkkvPageRef *live_b2 = tripi_mkkv_cache_lookup_auto_by_doc(c, "tenant_2", "doc/shared", pm_b2.ctx_compat_sha256, pre);
    assert(live_b2 != NULL && strcmp(live_b2->handle, "hb2") == 0);
    assert(memcmp(held_a2->blob, blob, blen) == 0);
    tripi_mkkv_cache_release(c, held_a2);
    tripi_mkkv_cache_release(c, live_b2);

    /* set_model switches active model to model_C -> wipes model_B, rejects stale model_B puts,
     * and tags untagged puts as model_C */
    size_t wiped = 0;
    assert(tripi_mkkv_cache_set_model(c, "../bad", &wiped) != 0);
    assert(tripi_mkkv_cache_set_model(c, "model_C", &wiped) == 0 && wiped == 1u);
    assert(tripi_mkkv_cache_lookup_auto_by_doc(c, "tenant_2", "doc/shared", pm_b2.ctx_compat_sha256, pre) == NULL);
    /* Stale in-flight capture from old model_B MUST be rejected with CONFLICT after switch to model_C */
    assert(tripi_mkkv_cache_put_ex(c, "tenant_2", "stale_b", blob, blen, &pm_b2) == TRIPI_MKKV_CACHE_ERR_CONFLICT);
    assert(tripi_mkkv_cache_lookup_auto_by_doc(c, "tenant_2", "doc/shared", pm_b2.ctx_compat_sha256, pre) == NULL);
    assert(tripi_mkkv_cache_get_ref(c, "tenant_2", "stale_b") == NULL);
    assert(tripi_mkkv_cache_put(c, "tenant_2", "untagged_c", blob, blen, 1, false) == TRIPI_MKKV_CACHE_OK);
    TriPiMkkvPageRef *rc = tripi_mkkv_cache_get_ref(c, "tenant_2", "untagged_c");
    assert(rc != NULL && strcmp(rc->provenance.model_fp, "model_C") == 0);
    tripi_mkkv_cache_release(c, rc);

    /* clear / wipe_model(NULL) / set_model(NULL) remove everything including secondary index */
    assert(tripi_mkkv_cache_wipe_model(c, NULL) == 1u);
    assert(tripi_mkkv_cache_put(c, "tenant_2", "untagged_c2", blob, blen, 1, false) == TRIPI_MKKV_CACHE_OK);
    assert(tripi_mkkv_cache_set_model(c, NULL, &wiped) == 0 && wiped == 1u);
    assert(tripi_mkkv_cache_clear(c) == 0u);
    tripi_mkkv_cache_stats(c, &st);
    assert(st.entries == 0u && st.bytes == 0u && st.doc_index_entries == 0u && st.active_refs == 0u);

    /* C. Hash table backward-shift deletion stress across 32 verified docs */
    TriPiMkkvPutMeta metas[32];
    char handles[32][32];
    char doc_ids[32][32];
    for (int i = 0; i < 32; i++) {
        snprintf(handles[i], sizeof(handles[i]), "h_%02d", i);
        snprintf(doc_ids[i], sizeof(doc_ids[i]), "repo/doc_%02d.c", i);
        TriPiMkkvCtxCompatInput in = make_base_ctx_input("t_hash", doc_ids[i], "r1", pre);
        in.scope_id = TRIPI_MKKV_SCOPE_DONOR_23_ONLY;
        assert(tripi_mkkv_put_meta_set_server_verified(&metas[i], &in) == 0);
        assert(tripi_mkkv_cache_put_ex(c, "t_hash", handles[i], blob, blen, &metas[i]) == TRIPI_MKKV_CACHE_OK);
    }
    /* Delete all odd entries -> verify all even entries remain reachable through backward shift */
    for (int i = 1; i < 32; i += 2) {
        assert(tripi_mkkv_cache_del(c, "t_hash", handles[i]));
    }
    for (int i = 0; i < 32; i++) {
        TriPiMkkvPageRef *r = tripi_mkkv_cache_lookup_auto_by_doc(
            c, "t_hash", doc_ids[i], metas[i].ctx_compat_sha256, pre);
        if (i % 2 == 0) {
            assert(r != NULL && strcmp(r->handle, handles[i]) == 0);
            tripi_mkkv_cache_release(c, r);
        } else {
            assert(r == NULL);
        }
    }
    tripi_mkkv_cache_stats(c, &st);
    assert(st.entries == 16u && st.doc_index_entries == 16u && st.active_refs == 0u);
    assert(tripi_mkkv_cache_clear(c) == 16u);
    tripi_mkkv_cache_stats(c, &st);
    assert(st.entries == 0u && st.doc_index_entries == 0u);

    tripi_mkkv_cache_destroy(c);
    free(blob);
    printf("ok R4 LRU eviction, wipe_tenant, wipe_model, set_model, clear & secondary index stress\n");
}

static void test_mkkv_json_meta_helpers(void) {
    const int32_t toks[3] = { 7, 8, 9 };
    char pre[65];
    assert(tripi_mkkv_compute_token_prefix_sha256(toks, 3, pre) == 0);

    /* 1. Valid POST /v1/mongrelkv/pages body with optional doc_id, doc_rev, compatible_prefix_sha256 */
    char body[1024];
    snprintf(body, sizeof(body),
             "{"
             "\"page_handle\":\"manual_1\","
             "\"tenant_id\":\"t1\","
             "\"mongrel_kv_v2_b64\":\"AAAA\","
             "\"extra_nested\":{\"arr\":[1,2,-3.5e+2,true,false,null,\"\\u0041\\uD83D\\uDE00\"]},"
             "\"very_long_ignored_key_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\":123,"
             "\"doc_id\":\"docs/guide_v1.md\","
             "\"doc_rev\":\"git:deadbeef\","
             "\"compatible_prefix_sha256\":\"%s\""
             "}", pre);

    TriPiMkkvPutMeta meta;
    char err[256] = {0};
    assert(tripi_mkkv_cache_parse_put_meta_json(body, strlen(body), &meta, err, sizeof(err)) == 0);
    assert(meta.provenance_trust == TRIPI_MKKV_PROV_CLIENT_UNTRUSTED);
    assert(meta.ctx_compat_sha256[0] == '\0');
    assert(strcmp(meta.doc_id, "docs/guide_v1.md") == 0);
    assert(strcmp(meta.doc_rev, "git:deadbeef") == 0);
    assert(strcmp(meta.compatible_prefix_sha256, pre) == 0);

    /* Explicit null optional fields are accepted and left unset */
    const char *null_body = "{\"doc_id\":null,\"doc_rev\":null,\"compatible_prefix_sha256\":null,\"provenance_trust\":null,\"ctx_compat_sha256\":null}";
    assert(tripi_mkkv_cache_parse_put_meta_json(null_body, strlen(null_body), &meta, err, sizeof(err)) == 0);
    assert(meta.doc_id[0] == '\0' && meta.doc_rev[0] == '\0' && meta.compatible_prefix_sha256[0] == '\0');
    assert(meta.provenance_trust == TRIPI_MKKV_PROV_CLIENT_UNTRUSTED);

    /* Reject forged provenance_trust or ctx_compat_sha256 in client JSON */
    const char *forged_trust = "{\"doc_id\":\"a/b\",\"provenance_trust\":\"server_verified\"}";
    assert(tripi_mkkv_cache_parse_put_meta_json(forged_trust, strlen(forged_trust), &meta, err, sizeof(err)) != 0);
    char forged_ctx[256];
    snprintf(forged_ctx, sizeof(forged_ctx), "{\"doc_id\":\"a/b\",\"ctx_compat_sha256\":\"%s\"}", pre);
    assert(tripi_mkkv_cache_parse_put_meta_json(forged_ctx, strlen(forged_ctx), &meta, err, sizeof(err)) != 0);

    /* Reject duplicate keys, embedded NUL, bad formats, uppercase hex, trailing garbage, malformed syntax */
    const char *bad_cases[] = {
        "{\"doc_id\":\"a\",\"doc_id\":\"b\"}",
        "{\"doc_id\":\"../etc/passwd\"}",
        "{\"doc_id\":\"/abs/path\"}",
        "{\"doc_id\":\"has space\"}",
        "{\"doc_id\":\"\"}",
        "{\"doc_id\":123}",
        "{\"doc_id\":\"abc\\u0000def\"}",
        "{\"doc_rev\":\"bad rev\"}",
        "{\"compatible_prefix_sha256\":\"0123456789ABCDEF0123456789abcdef0123456789abcdef0123456789abcdef\"}",
        "{\"compatible_prefix_sha256\":\"short\"}",
        "{\"doc_id\":\"ok\"} trailing",
        "{\"bad_num\":01}",
        "{\"lone_surr\":\"\\uD800\"}",
        "[]",
        "{",
    };
    for (size_t i = 0; i < sizeof(bad_cases) / sizeof(bad_cases[0]); i++) {
        assert(tripi_mkkv_cache_parse_put_meta_json(bad_cases[i], strlen(bad_cases[i]), &meta, err, sizeof(err)) != 0);
    }

    /* 2. Test tripi_mkkv_cache_parse_put_meta_jobj directly on stack TriPiJson (no tripi_json.c link needed) */
    TriPiJson j_doc = { .type = TRIPI_JSON_STRING, .v.str = { .s = "kb/spec.md", .len = 10 } };
    TriPiJson j_pre = { .type = TRIPI_JSON_STRING, .v.str = { .s = pre, .len = 64 } };
    char *keys[2] = { "doc_id", "compatible_prefix_sha256" };
    TriPiJson *vals[2] = { &j_doc, &j_pre };
    TriPiJson jobj = { .type = TRIPI_JSON_OBJECT, .v.obj = { .keys = keys, .vals = vals, .len = 2, .cap = 2 } };
    assert(tripi_mkkv_cache_parse_put_meta_jobj(&jobj, &meta, err, sizeof(err)) == 0);
    assert(meta.provenance_trust == TRIPI_MKKV_PROV_CLIENT_UNTRUSTED);
    assert(strcmp(meta.doc_id, "kb/spec.md") == 0 && strcmp(meta.compatible_prefix_sha256, pre) == 0);

    /* Reject forged provenance_trust and embedded NUL in TriPiJson path too */
    TriPiJson j_trust = { .type = TRIPI_JSON_STRING, .v.str = { .s = "server_verified", .len = 15 } };
    char *bad_keys[2] = { "doc_id", "provenance_trust" };
    TriPiJson *bad_vals[2] = { &j_doc, &j_trust };
    TriPiJson bad_jobj = { .type = TRIPI_JSON_OBJECT, .v.obj = { .keys = bad_keys, .vals = bad_vals, .len = 2, .cap = 2 } };
    assert(tripi_mkkv_cache_parse_put_meta_jobj(&bad_jobj, &meta, err, sizeof(err)) != 0);

    char nul_str[5] = { 'a', 'b', '\0', 'c', '\0' };
    TriPiJson j_nul = { .type = TRIPI_JSON_STRING, .v.str = { .s = nul_str, .len = 4 } };
    char *nul_keys[1] = { "doc_id" };
    TriPiJson *nul_vals[1] = { &j_nul };
    TriPiJson nul_jobj = { .type = TRIPI_JSON_OBJECT, .v.obj = { .keys = nul_keys, .vals = nul_vals, .len = 1, .cap = 1 } };
    assert(tripi_mkkv_cache_parse_put_meta_jobj(&nul_jobj, &meta, err, sizeof(err)) != 0);

    /* 3. Serializer helper (both wrapped full JSON object and embeddable fields fragment) */
    size_t blen = 0;
    uint8_t *blob = build_scoped_v2_blob(TRIPI_MKKV_SCOPE_DONOR_23_ONLY, 2,
                                         TRIPI_MKKV_QUANT_INT4_G32, 33, &blen);
    TriPiMkkvCache *c = tripi_mkkv_cache_create(blen * 4u, 4);
    assert(c != NULL);
    TriPiMkkvCtxCompatInput in = make_base_ctx_input("t1", "docs/guide_v1.md", "rev-7", pre);
    in.scope_id = TRIPI_MKKV_SCOPE_DONOR_23_ONLY;
    TriPiMkkvPutMeta sv;
    assert(tripi_mkkv_put_meta_set_server_verified(&sv, &in) == 0);
    assert(tripi_mkkv_cache_put_ex(c, "t1", "h_fmt", blob, blen, &sv) == TRIPI_MKKV_CACHE_OK);

    TriPiMkkvPageRef *ref = tripi_mkkv_cache_get_ref(c, "t1", "h_fmt");
    assert(ref != NULL);

    /* Size probe with out_cap=0 returns -1 and exact required length */
    size_t req_len = 0;
    assert(tripi_mkkv_cache_format_meta_json(ref, true, NULL, 0, &req_len) != 0);
    assert(req_len > 100u);
    char *jbuf = (char *)malloc(req_len + 1u);
    assert(jbuf != NULL);
    size_t written = 0;
    assert(tripi_mkkv_cache_format_meta_json(ref, true, jbuf, req_len + 1u, &written) == 0);
    assert(written == req_len);
    assert(jbuf[0] == '{' && jbuf[written - 1u] == '}');
    assert(strstr(jbuf, "\"scope\":\"donor_23_only\"") != NULL);
    assert(strstr(jbuf, "\"quant\":\"int4_g32\"") != NULL);
    assert(strstr(jbuf, "\"layer_mask\":8388608") != NULL); /* 1 << 23 */
    assert(strstr(jbuf, "\"provenance_trust\":\"server_verified\"") != NULL);
    assert(strstr(jbuf, "\"auto_routable\":true") != NULL);
    assert(strstr(jbuf, "\"doc_id\":\"docs/guide_v1.md\"") != NULL);
    assert(strstr(jbuf, "\"doc_rev\":\"rev-7\"") != NULL);
    free(jbuf);

    /* Fragment mode (wrap_object = false) */
    char frag[1024];
    assert(tripi_mkkv_cache_format_meta_json(ref, false, frag, sizeof(frag), &written) == 0);
    assert(frag[0] == '"' && frag[written - 1u] != '}');
    assert(strstr(frag, "\"pos_policy\":\"zero_offset_exact\"") != NULL);

    /* End-to-end JSON upload -> put_ex -> manual hit, auto miss, idempotence, conflict */
    assert(tripi_mkkv_cache_parse_put_meta_json(body, strlen(body), &meta, err, sizeof(err)) == 0);
    assert(tripi_mkkv_cache_put_ex(c, "t1", "json_client_h", blob, blen, &meta) == TRIPI_MKKV_CACHE_OK);
    assert(tripi_mkkv_cache_put_ex(c, "t1", "json_client_h", blob, blen, &meta) == TRIPI_MKKV_CACHE_OK);
    TriPiMkkvPageRef *jref = tripi_mkkv_cache_get_ref(c, "t1", "json_client_h");
    assert(jref != NULL && jref->provenance.provenance_trust == TRIPI_MKKV_PROV_CLIENT_UNTRUSTED);
    assert(strcmp(jref->provenance.doc_id, "docs/guide_v1.md") == 0);
    tripi_mkkv_cache_release(c, jref);
    /* Re-uploading same handle with altered doc_rev in JSON -> CONFLICT */
    TriPiMkkvPutMeta meta2;
    const char *body2 = "{\"doc_id\":\"docs/guide_v1.md\",\"doc_rev\":\"git:otherrev\"}";
    assert(tripi_mkkv_cache_parse_put_meta_json(body2, strlen(body2), &meta2, err, sizeof(err)) == 0);
    assert(tripi_mkkv_cache_put_ex(c, "t1", "json_client_h", blob, blen, &meta2) == TRIPI_MKKV_CACHE_ERR_CONFLICT);

    tripi_mkkv_cache_release(c, ref);
    tripi_mkkv_cache_destroy(c);
    free(blob);
    printf("ok R4 JSON metadata parser/serializer helpers (raw JSON + TriPiJson + anti-forgery)\n");
}

/* ---- Concurrent TSan + ASan Stress Tests ---- */

typedef struct {
    TriPiMkkvCache    *cache;
    uint8_t          **blobs;
    size_t            *blens;
    TriPiMkkvPutMeta  *verified_metas;
    TriPiMkkvPutMeta  *untrusted_metas;
    char               doc_ids[8][32];
    char               handles[8][32];
    char               prefix_sha[65];
    atomic_int         stop;
    atomic_ulong       auto_hits;
    atomic_ulong       manual_hits;
    atomic_ulong       puts_ok;
} MkkvStressCtx;

static void *stress_worker_fn(void *arg) {
    MkkvStressCtx *sc = (MkkvStressCtx *)arg;
    unsigned int seed = (unsigned int)(uintptr_t)pthread_self() ^ 0x9E3779B9u;

    for (int iter = 0; iter < 400; iter++) {
        seed = seed * 1664525u + 1013904223u;
        int slot = (int)((seed >> 16) & 7u);
        int op   = (int)((seed >> 24) & 15u);
        const char *tenant = (slot < 4) ? "tenant_0" : "tenant_1";

        if (op < 5) {
            /* Insert verified entry (may hit OK, CONFLICT, or FULL) */
            int rc = tripi_mkkv_cache_put_ex(sc->cache, tenant, sc->handles[slot],
                                             sc->blobs[slot], sc->blens[slot],
                                             &sc->verified_metas[slot]);
            if (rc == TRIPI_MKKV_CACHE_OK) {
                atomic_fetch_add_explicit(&sc->puts_ok, 1u, memory_order_relaxed);
            } else {
                assert(rc == TRIPI_MKKV_CACHE_ERR_CONFLICT || rc == TRIPI_MKKV_CACHE_ERR_FULL);
            }
        } else if (op == 5) {
            /* Insert untrusted client entry under distinct handle (NEVER returned by auto-lookup!) */
            char uh[40];
            snprintf(uh, sizeof(uh), "cli_%d", slot);
            int rc = tripi_mkkv_cache_put_ex(sc->cache, tenant, uh,
                                             sc->blobs[slot], sc->blens[slot],
                                             &sc->untrusted_metas[slot]);
            assert(rc == TRIPI_MKKV_CACHE_OK || rc == TRIPI_MKKV_CACHE_ERR_CONFLICT ||
                   rc == TRIPI_MKKV_CACHE_ERR_FULL);
        } else if (op < 10) {
            /* Auto-lookup by doc, validate immutable bytes & metadata while concurrent del/evict/wipe runs */
            TriPiMkkvPageRef *ref = tripi_mkkv_cache_lookup_auto_by_doc(
                sc->cache, tenant, sc->doc_ids[slot],
                sc->verified_metas[slot].ctx_compat_sha256, sc->prefix_sha);
            if (ref) {
                assert(ref->provenance.provenance_trust == TRIPI_MKKV_PROV_SERVER_VERIFIED);
                assert(strcmp(ref->handle, sc->handles[slot]) == 0);
                assert(ref->len == sc->blens[slot]);
                assert(memcmp(ref->blob, sc->blobs[slot], ref->len) == 0);
                assert(ref->n_tokens == 1u && ref->layer_mask == (1ULL << 23));
                char jbuf[1024];
                size_t jlen = 0;
                assert(tripi_mkkv_cache_format_meta_json(ref, true, jbuf, sizeof(jbuf), &jlen) == 0);
                assert(jlen > 0u);
                atomic_fetch_add_explicit(&sc->auto_hits, 1u, memory_order_relaxed);
                tripi_mkkv_cache_release(sc->cache, ref);
            }
        } else if (op < 12) {
            /* Manual handle lookup */
            TriPiMkkvPageRef *ref = tripi_mkkv_cache_get_ref(sc->cache, tenant, sc->handles[slot]);
            if (ref) {
                assert(ref->len == sc->blens[slot]);
                assert(memcmp(ref->blob, sc->blobs[slot], ref->len) == 0);
                atomic_fetch_add_explicit(&sc->manual_hits, 1u, memory_order_relaxed);
                tripi_mkkv_cache_release(sc->cache, ref);
            }
        } else if (op == 12) {
            (void)tripi_mkkv_cache_del(sc->cache, tenant, sc->handles[slot]);
        } else if (op == 13) {
            (void)tripi_mkkv_cache_wipe_tenant(sc->cache, tenant);
        } else if (op == 14) {
            const char *mfp = (slot & 1) ? "model_X" : "model_Y";
            (void)tripi_mkkv_cache_wipe_model(sc->cache, mfp);
        } else {
            TriPiMkkvCacheStats st;
            tripi_mkkv_cache_stats(sc->cache, &st);
            assert(st.doc_index_entries <= st.entries);
        }
    }
    return NULL;
}

typedef struct {
    TriPiMkkvCache   *cache;
    TriPiMkkvPageRef *held_ref;
    const uint8_t    *expected_blob;
    size_t            expected_len;
    pthread_mutex_t   mu;
    pthread_cond_t    cv;
    bool              destroyed_called;
} DeferredDrainCtx;

static void *deferred_drain_holder_fn(void *arg) {
    DeferredDrainCtx *dc = (DeferredDrainCtx *)arg;
    pthread_mutex_lock(&dc->mu);
    while (!dc->destroyed_called) {
        pthread_cond_wait(&dc->cv, &dc->mu);
    }
    pthread_mutex_unlock(&dc->mu);

    /* Even AFTER tripi_mkkv_cache_destroy() returned on main thread, held_ref MUST stay
     * completely valid and race-free until final release! */
    assert(dc->held_ref->len == dc->expected_len);
    assert(memcmp(dc->held_ref->blob, dc->expected_blob, dc->expected_len) == 0);
    assert(dc->held_ref->provenance.provenance_trust == TRIPI_MKKV_PROV_SERVER_VERIFIED);
    tripi_mkkv_cache_release(dc->cache, dc->held_ref);
    return NULL;
}

static void test_mkkv_cache_concurrency_tsan(void) {
    const int32_t toks[4] = { 42, 43, 44, 45 };
    MkkvStressCtx sc;
    memset(&sc, 0, sizeof(sc));
    assert(tripi_mkkv_compute_token_prefix_sha256(toks, 4, sc.prefix_sha) == 0);

    uint8_t *blobs[8];
    size_t blens[8];
    TriPiMkkvPutMeta vmetas[8];
    TriPiMkkvPutMeta umetas[8];
    for (int i = 0; i < 8; i++) {
        blobs[i] = build_scoped_v2_blob(TRIPI_MKKV_SCOPE_DONOR_23_ONLY, 1,
                                        TRIPI_MKKV_QUANT_INT4_G32, (uint8_t)(50 + i), &blens[i]);
        snprintf(sc.doc_ids[i], sizeof(sc.doc_ids[i]), "docs/s_%d.md", i);
        snprintf(sc.handles[i], sizeof(sc.handles[i]), "srv_%d", i);
        const char *tenant = (i < 4) ? "tenant_0" : "tenant_1";
        TriPiMkkvCtxCompatInput in = make_base_ctx_input(tenant, sc.doc_ids[i], "r1", sc.prefix_sha);
        in.scope_id = TRIPI_MKKV_SCOPE_DONOR_23_ONLY;
        in.model_fp = (i & 1) ? "model_X" : "model_Y";
        assert(tripi_mkkv_put_meta_set_server_verified(&vmetas[i], &in) == 0);
        assert(tripi_mkkv_put_meta_set_client(&umetas[i], sc.doc_ids[i], "r1", sc.prefix_sha) == 0);
        /* Deliberately plant matching ctx_compat on untrusted entry to verify it is NEVER returned */
        memcpy(umetas[i].ctx_compat_sha256, vmetas[i].ctx_compat_sha256, 65);
    }
    sc.blobs = blobs;
    sc.blens = blens;
    sc.verified_metas = vmetas;
    sc.untrusted_metas = umetas;
    /* Deliberately tight 4-slot cache to force heavy LRU eviction under concurrency */
    sc.cache = tripi_mkkv_cache_create(blens[0] * 4u + 128u, 4);
    assert(sc.cache != NULL);

    pthread_t th[6];
    for (int i = 0; i < 6; i++) {
        assert(pthread_create(&th[i], NULL, stress_worker_fn, &sc) == 0);
    }
    for (int i = 0; i < 6; i++) {
        assert(pthread_join(th[i], NULL) == 0);
    }

    assert(tripi_mkkv_cache_active_refs(sc.cache) == 0u);
    assert(atomic_load(&sc.puts_ok) > 0u);
    assert(atomic_load(&sc.auto_hits) > 0u);
    (void)tripi_mkkv_cache_clear(sc.cache);
    TriPiMkkvCacheStats st;
    tripi_mkkv_cache_stats(sc.cache, &st);
    assert(st.entries == 0u && st.doc_index_entries == 0u && st.active_refs == 0u);
    tripi_mkkv_cache_destroy(sc.cache);

    /* Deferred drain test: destroy cache while worker thread holds a retained TriPiMkkvPageRef* */
    TriPiMkkvCache *dc_cache = tripi_mkkv_cache_create(blens[0] * 4u, 4);
    assert(dc_cache != NULL);
    assert(tripi_mkkv_cache_put_ex(dc_cache, "tenant_0", "srv_0", blobs[0], blens[0], &vmetas[0]) == TRIPI_MKKV_CACHE_OK);
    TriPiMkkvPageRef *held = tripi_mkkv_cache_lookup_auto_by_doc(
        dc_cache, "tenant_0", sc.doc_ids[0], vmetas[0].ctx_compat_sha256, sc.prefix_sha);
    assert(held != NULL && tripi_mkkv_cache_active_refs(dc_cache) == 1u);

    DeferredDrainCtx dc;
    memset(&dc, 0, sizeof(dc));
    dc.cache = dc_cache;
    dc.held_ref = held;
    dc.expected_blob = blobs[0];
    dc.expected_len = blens[0];
    pthread_mutex_init(&dc.mu, NULL);
    pthread_cond_init(&dc.cv, NULL);

    pthread_t holder;
    assert(pthread_create(&holder, NULL, deferred_drain_holder_fn, &dc) == 0);

    /* Destroy while holder still owns ref -> must NOT UAF or leak! */
    tripi_mkkv_cache_destroy(dc_cache);

    pthread_mutex_lock(&dc.mu);
    dc.destroyed_called = true;
    pthread_cond_signal(&dc.cv);
    pthread_mutex_unlock(&dc.mu);

    assert(pthread_join(holder, NULL) == 0);
    pthread_cond_destroy(&dc.cv);
    pthread_mutex_destroy(&dc.mu);

    for (int i = 0; i < 8; i++) free(blobs[i]);
    printf("ok R4 concurrent TSan/ASan stress (puts=%lu auto_hits=%lu manual_hits=%lu + deferred drain)\n",
           (unsigned long)atomic_load(&sc.puts_ok),
           (unsigned long)atomic_load(&sc.auto_hits),
           (unsigned long)atomic_load(&sc.manual_hits));
}

static int validate_single_token_blob(TriPiMkkvQuant q, uint16_t bf16_val,
                                      uint16_t scale_f16, int8_t qval) {
    static const uint16_t lids[4] = { 5, 11, 17, 23 };
    TriPiMkkvQuant quants[4] = { q, q, q, q };
    size_t blen = 0;
    uint8_t *blob = build_fa4_v2_blob(1u, quants, &blen, false);
    assert(blob != NULL);

    TriPiMkkvParsed mp;
    char err[128] = {0};
    assert(tripi_mkkv_parse(blob, blen, &mp, err, sizeof(err)) == 0);
    const TriPiMkkvLayerView *lv = &mp.layers[0];
    size_t elems = (size_t)mp.n_tokens * (size_t)mp.n_kv_heads * (size_t)lv->head_dim;
    uint8_t *kd = (uint8_t *)lv->k_data;
    if (q == TRIPI_MKKV_QUANT_BF16) {
        put_u16_le(kd, bf16_val);
    } else if (q == TRIPI_MKKV_QUANT_INT8_G32) {
        uint8_t *ks = (uint8_t *)lv->k_scales_f16;
        put_u16_le(ks, scale_f16);
        memset(kd, 0, 32u);
        ((int8_t *)kd)[0] = qval;
    } else {
        uint8_t *ks = (uint8_t *)lv->k_scales_f16;
        put_u16_le(ks, scale_f16);
        uint8_t nib = (uint8_t)(qval & 0x0Fu);
        kd[0] = (uint8_t)(nib | (nib << 4));
    }
    (void)lids;
    (void)elems;
    err[0] = '\0';
    int rc = tripi_mkkv_validate_numeric(&mp, err, sizeof(err));
    free(blob);
    return rc;
}

static void test_mkkv_validate_numeric_bit_exact_fast_bounds(void) {
    /* Exhaustively prove BF16 threshold 0x477F matches exact bf16->f32->f16 finiteness. */
    for (uint32_t u = 0; u <= 0xFFFFu; u++) {
        uint16_t bits = (uint16_t)u;
        bool fast_ok = ((bits & 0x7FFFu) <= 0x477Fu);
        bool ref_ok = ((bits & 0x7F80u) != 0x7F80u) &&
                      ((tripi_mkkv_f32_to_f16_bits(tripi_mkkv_bf16_to_f32(bits)) & 0x7C00u) != 0x7C00u);
        assert(fast_ok == ref_ok);
    }

    /* Real MKKV blob BF16 boundary tests. */
    assert(validate_single_token_blob(TRIPI_MKKV_QUANT_BF16, 0x477Fu, 0u, 0) == 0);
    assert(validate_single_token_blob(TRIPI_MKKV_QUANT_BF16, 0x4780u, 0u, 0) != 0);
    assert(validate_single_token_blob(TRIPI_MKKV_QUANT_BF16, 0xC77Fu, 0u, 0) == 0);
    assert(validate_single_token_blob(TRIPI_MKKV_QUANT_BF16, 0xC780u, 0u, 0) != 0);
    assert(validate_single_token_blob(TRIPI_MKKV_QUANT_BF16, 0x7F80u, 0u, 0) != 0);
    assert(validate_single_token_blob(TRIPI_MKKV_QUANT_BF16, 0x7FC0u, 0u, 0) != 0);

    /* Real MKKV blob INT8_G32 boundary & canonical tests (MKKV-v2.md §5.2):
     * - Negative scale (bit 15 set, incl. -0.0 0x8000) MUST fail closed.
     * - Non-canonical q == -128 (INT8_MIN) MUST fail closed at EVERY scale.
     * - Zero scale (0x0000) with q != 0 MUST fail closed; (0x0000, q == 0) is valid.
     * - 0x6000 (512.0) * 127 = 65024.0 <= 65504.0 (valid); 0x6010 (516.0) * 127 > 65504.0 (overflow). */
    assert(validate_single_token_blob(TRIPI_MKKV_QUANT_INT8_G32, 0u, 0x5FFFu, -127) == 0);
    assert(validate_single_token_blob(TRIPI_MKKV_QUANT_INT8_G32, 0u, 0x5FFFu, -128) != 0);
    assert(validate_single_token_blob(TRIPI_MKKV_QUANT_INT8_G32, 0u, 0xDFFFu, -127) != 0);
    assert(validate_single_token_blob(TRIPI_MKKV_QUANT_INT8_G32, 0u, 0x8000u, 0) != 0);
    assert(validate_single_token_blob(TRIPI_MKKV_QUANT_INT8_G32, 0u, 0x0000u, 0) == 0);
    assert(validate_single_token_blob(TRIPI_MKKV_QUANT_INT8_G32, 0u, 0x0000u, 1) != 0);
    assert(validate_single_token_blob(TRIPI_MKKV_QUANT_INT8_G32, 0u, 0x6000u, 127) == 0);
    assert(validate_single_token_blob(TRIPI_MKKV_QUANT_INT8_G32, 0u, 0x6010u, 127) != 0);
    assert(validate_single_token_blob(TRIPI_MKKV_QUANT_INT8_G32, 0u, 0x6000u, -128) != 0);
    assert(validate_single_token_blob(TRIPI_MKKV_QUANT_INT8_G32, 0u, 0x7C00u, 0) != 0);

    /* Real MKKV blob INT4_G32 boundary scale tests (0x6FFF = 8188.0, 0x7000 = 8192.0). */
    assert(validate_single_token_blob(TRIPI_MKKV_QUANT_INT4_G32, 0u, 0x6FFFu, -8) == 0);
    assert(validate_single_token_blob(TRIPI_MKKV_QUANT_INT4_G32, 0u, 0xEFFFu, -8) == 0);
    assert(validate_single_token_blob(TRIPI_MKKV_QUANT_INT4_G32, 0u, 0x7000u, 7) == 0);
    assert(validate_single_token_blob(TRIPI_MKKV_QUANT_INT4_G32, 0u, 0x7000u, -8) != 0);
    assert(validate_single_token_blob(TRIPI_MKKV_QUANT_INT4_G32, 0u, 0x7E00u, 0) != 0);

    /* Multi-block BF16 (>64 elements) and INT8_G32 (all 4 u64 SWAR lanes) edge positions. */
    {
        TriPiMkkvQuant qbf[4] = {
            TRIPI_MKKV_QUANT_BF16, TRIPI_MKKV_QUANT_BF16,
            TRIPI_MKKV_QUANT_BF16, TRIPI_MKKV_QUANT_BF16
        };
        size_t blen = 0;
        uint8_t *blob = build_fa4_v2_blob(1u, qbf, &blen, false);
        TriPiMkkvParsed mp;
        char err[128] = {0};
        assert(tripi_mkkv_parse(blob, blen, &mp, err, sizeof(err)) == 0);
        assert(tripi_mkkv_validate_numeric(&mp, err, sizeof(err)) == 0);
        static const size_t bf_pos[] = { 0u, 1u, 62u, 63u, 64u, 65u, 511u, 1023u };
        uint8_t *kd = (uint8_t *)mp.layers[0].k_data;
        for (size_t pi = 0; pi < sizeof(bf_pos) / sizeof(bf_pos[0]); pi++) {
            size_t idx = bf_pos[pi];
            uint8_t saved0 = kd[idx * 2u], saved1 = kd[idx * 2u + 1u];
            put_u16_le(kd + idx * 2u, 0x4780u); /* FP16 overflow */
            assert(tripi_mkkv_validate_numeric(&mp, err, sizeof(err)) != 0);
            put_u16_le(kd + idx * 2u, 0x7FC0u); /* NaN */
            assert(tripi_mkkv_validate_numeric(&mp, err, sizeof(err)) != 0);
            kd[idx * 2u] = saved0; kd[idx * 2u + 1u] = saved1;
            assert(tripi_mkkv_validate_numeric(&mp, err, sizeof(err)) == 0);
        }
        free(blob);

        TriPiMkkvQuant qi8[4] = {
            TRIPI_MKKV_QUANT_INT8_G32, TRIPI_MKKV_QUANT_INT8_G32,
            TRIPI_MKKV_QUANT_INT8_G32, TRIPI_MKKV_QUANT_INT8_G32
        };
        blob = build_fa4_v2_blob(1u, qi8, &blen, false);
        assert(tripi_mkkv_parse(blob, blen, &mp, err, sizeof(err)) == 0);
        uint8_t *kd8 = (uint8_t *)mp.layers[0].k_data;
        uint8_t *ks8 = (uint8_t *)mp.layers[0].k_scales_f16;
        static const size_t i8_lanes[] = { 0u, 1u, 7u, 8u, 15u, 16u, 23u, 24u, 31u };
        for (size_t li = 0; li < sizeof(i8_lanes) / sizeof(i8_lanes[0]); li++) {
            size_t pos = i8_lanes[li];
            uint8_t saved = kd8[pos];
            kd8[pos] = (uint8_t)(int8_t)-128;
            assert(tripi_mkkv_validate_numeric(&mp, err, sizeof(err)) != 0);
            kd8[pos] = saved;
            assert(tripi_mkkv_validate_numeric(&mp, err, sizeof(err)) == 0);
        }
        /* Zero scale with single non-zero byte at each u64 lane edge */
        uint8_t orig_g0[32], orig_s0 = ks8[0], orig_s1 = ks8[1];
        memcpy(orig_g0, kd8, 32u);
        memset(kd8, 0, 32u);
        put_u16_le(ks8, 0x0000u);
        assert(tripi_mkkv_validate_numeric(&mp, err, sizeof(err)) == 0);
        for (size_t li = 0; li < sizeof(i8_lanes) / sizeof(i8_lanes[0]); li++) {
            size_t pos = i8_lanes[li];
            kd8[pos] = 1u;
            assert(tripi_mkkv_validate_numeric(&mp, err, sizeof(err)) != 0);
            kd8[pos] = 0u;
        }
        memcpy(kd8, orig_g0, 32u);
        ks8[0] = orig_s0; ks8[1] = orig_s1;
        assert(tripi_mkkv_validate_numeric(&mp, err, sizeof(err)) == 0);
        free(blob);
    }

    printf("ok validate_numeric bit-exact fast bounds (65536 BF16 + INT8/INT4 scale edges)\n");
}

/* Independent pure-C scalar SHA-256 reference for bit-exact verification against HW SHA-NI/SHA2. */
static void ref_sha256_scalar(const uint8_t *data, size_t len, uint8_t out[32]) {
    static const uint32_t k[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
    };
    uint32_t st[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    size_t rem = len;
    const uint8_t *p = data;
    uint8_t pad[128];
    size_t full_blocks = rem / 64u;
    size_t tail = rem % 64u;
    for (size_t b = 0; b <= full_blocks + ((tail >= 56u) ? 1u : 0u); b++) {
        const uint8_t *blk = NULL;
        if (b < full_blocks) {
            blk = p + b * 64u;
        } else if (b == full_blocks) {
            memset(pad, 0, sizeof(pad));
            if (tail > 0u) memcpy(pad, p + full_blocks * 64u, tail);
            pad[tail] = 0x80u;
            uint64_t bits = (uint64_t)len * 8ULL;
            size_t len_off = (tail >= 56u) ? 120u : 56u;
            for (int i = 0; i < 8; i++) pad[len_off + (size_t)i] = (uint8_t)(bits >> (56 - i * 8));
            blk = pad;
        } else {
            blk = pad + 64u;
        }
        uint32_t w[64];
        for (int i = 0; i < 16; i++) {
            w[i] = ((uint32_t)blk[i * 4] << 24) | ((uint32_t)blk[i * 4 + 1] << 16) |
                   ((uint32_t)blk[i * 4 + 2] << 8) | (uint32_t)blk[i * 4 + 3];
        }
        for (int i = 16; i < 64; i++) {
            uint32_t s0 = ((w[i - 15] >> 7) | (w[i - 15] << 25)) ^ ((w[i - 15] >> 18) | (w[i - 15] << 14)) ^ (w[i - 15] >> 3);
            uint32_t s1 = ((w[i - 2] >> 17) | (w[i - 2] << 15)) ^ ((w[i - 2] >> 19) | (w[i - 2] << 13)) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = st[0], bb = st[1], c = st[2], d = st[3], e = st[4], f = st[5], g = st[6], h = st[7];
        for (int i = 0; i < 64; i++) {
            uint32_t S1 = ((e >> 6) | (e << 26)) ^ ((e >> 11) | (e << 21)) ^ ((e >> 25) | (e << 7));
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t t1 = h + S1 + ch + k[i] + w[i];
            uint32_t S0 = ((a >> 2) | (a << 30)) ^ ((a >> 13) | (a << 19)) ^ ((a >> 22) | (a << 10));
            uint32_t maj = (a & bb) ^ (a & c) ^ (bb & c);
            uint32_t t2 = S0 + maj;
            h = g; g = f; f = e; e = d + t1;
            d = c; c = bb; bb = a; a = t1 + t2;
        }
        st[0] += a; st[1] += bb; st[2] += c; st[3] += d;
        st[4] += e; st[5] += f; st[6] += g; st[7] += h;
    }
    for (int i = 0; i < 8; i++) {
        out[i * 4 + 0] = (uint8_t)(st[i] >> 24);
        out[i * 4 + 1] = (uint8_t)(st[i] >> 16);
        out[i * 4 + 2] = (uint8_t)(st[i] >> 8);
        out[i * 4 + 3] = (uint8_t)(st[i]);
    }
}

static void test_sha256_hw_vs_scalar_bit_exact(void) {
    char hex[TRIPI_SHA256_HEX];
    /* FIPS 180-4 known test vectors */
    tripi_sha256_bytes_hex("", 0u, hex);
    assert(strcmp(hex, "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855") == 0);
    tripi_sha256_bytes_hex("abc", 3u, hex);
    assert(strcmp(hex, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad") == 0);
    const char *v2 = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
    tripi_sha256_bytes_hex(v2, strlen(v2), hex);
    assert(strcmp(hex, "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1") == 0);

    /* Exhaustive lengths 0..257 at unaligned offsets 0..7 */
    uint8_t buf[300];
    for (size_t i = 0; i < sizeof(buf); i++) buf[i] = (uint8_t)((i * 73u + 19u) & 0xFFu);
    for (size_t len = 0; len <= 257u; len++) {
        size_t off = len & 7u;
        uint8_t ref_dig[32], got_dig[32];
        ref_sha256_scalar(buf + off, len, ref_dig);
        TriPiSha256 ctx;
        tripi_sha256_init(&ctx);
        tripi_sha256_update(&ctx, buf + off, len);
        tripi_sha256_final(&ctx, got_dig);
        assert(memcmp(ref_dig, got_dig, 32u) == 0);
    }

    /* Multi-block 64 KiB streaming update with irregular prime chunk sizes */
    const size_t big_n = 65536u + 137u;
    uint8_t *big = (uint8_t *)malloc(big_n);
    assert(big != NULL);
    for (size_t i = 0; i < big_n; i++) big[i] = (uint8_t)((i * 131u + 37u) ^ (i >> 5));
    uint8_t ref_big[32], got_big[32], got_stream[32];
    ref_sha256_scalar(big, big_n, ref_big);
    TriPiSha256 c1, c2;
    tripi_sha256_init(&c1);
    tripi_sha256_update(&c1, big, big_n);
    tripi_sha256_final(&c1, got_big);
    assert(memcmp(ref_big, got_big, 32u) == 0);

    static const size_t chunks[] = { 1u, 7u, 13u, 63u, 64u, 65u, 131u, 509u, 1024u };
    tripi_sha256_init(&c2);
    size_t pos = 0u, ci = 0u;
    while (pos < big_n) {
        size_t take = chunks[ci++ % (sizeof(chunks) / sizeof(chunks[0]))];
        if (take > big_n - pos) take = big_n - pos;
        tripi_sha256_update(&c2, big + pos, take);
        pos += take;
    }
    tripi_sha256_final(&c2, got_stream);
    assert(memcmp(ref_big, got_stream, 32u) == 0);
    free(big);

    /* Token prefix SHA-256 batched vs manual LE32 reference */
    int32_t toks[1025];
    for (int i = 0; i < 1025; i++) toks[i] = (i * 997) - 500;
    static const size_t t_lens[] = { 1u, 15u, 16u, 17u, 64u, 1025u };
    for (size_t ti = 0; ti < sizeof(t_lens) / sizeof(t_lens[0]); ti++) {
        size_t nt = t_lens[ti];
        char got_hex[65], ref_hex[65];
        assert(tripi_mkkv_compute_token_prefix_sha256(toks, nt, got_hex) == 0);
        static const char k_dom[] = "tripi.mkkv.token_prefix.v1";
        size_t raw_len = sizeof(k_dom) + 8u + nt * 4u;
        uint8_t *raw = (uint8_t *)malloc(raw_len);
        assert(raw != NULL);
        memcpy(raw, k_dom, sizeof(k_dom));
        uint64_t n64 = (uint64_t)nt;
        for (int b = 0; b < 8; b++) raw[sizeof(k_dom) + (size_t)b] = (uint8_t)(n64 >> (b * 8));
        for (size_t k = 0; k < nt; k++) put_u32_le(raw + sizeof(k_dom) + 8u + k * 4u, (uint32_t)toks[k]);
        uint8_t rdig[32];
        ref_sha256_scalar(raw, raw_len, rdig);
        tripi_sha256_hex(rdig, ref_hex);
        assert(strcmp(got_hex, ref_hex) == 0);
        free(raw);
    }

    printf("ok SHA-256 HW/scalar bit-exactness (FIPS + 0..257B unaligned + 64KiB stream + token prefix)\n");
}

static void test_mkkv_attn_sculpt_and_cite_lock(void) {
    /* 1. Pre-citation bias exact math (u_shape Slot 7 rank0 + linspace head ramp) */
    TriPiMkkvAttnSculpt cfg;
    tripi_mkkv_attn_sculpt_default(&cfg);
    cfg.enabled                = true;
    cfg.has_rank0_id           = true;
    snprintf(cfg.rank0_id, sizeof(cfg.rank0_id), "59520");
    cfg.rank0_attn_bias        = 0.5f;
    cfg.rank0_head_ramp        = 1.2f;
    cfg.head_ramp_tokens       = 128;
    cfg.slot0_damp             = 0.0f;
    cfg.other_damp             = 0.0f;
    cfg.cite_lock_head_ramp    = 1.5f;
    cfg.cite_lock_noncite_damp = -1.0f;
    cfg.cite_lock_max_tokens   = 48;
    cfg.decode_pos_shift       = 1024;
    cfg.n_chunks               = 3u;
    snprintf(cfg.chunks[0].id, sizeof(cfg.chunks[0].id), "10001");
    cfg.chunks[0].start = 45;   cfg.chunks[0].end = 557;
    snprintf(cfg.chunks[1].id, sizeof(cfg.chunks[1].id), "20002");
    cfg.chunks[1].start = 560;  cfg.chunks[1].end = 1072;
    snprintf(cfg.chunks[2].id, sizeof(cfg.chunks[2].id), "59520");
    cfg.chunks[2].start = 3598; cfg.chunks[2].end = 4110;

    char err[256] = {0};
    int32_t max_new_cap = 0;
    assert(tripi_mkkv_attn_sculpt_has_static_bias(&cfg));
    assert(tripi_mkkv_attn_sculpt_has_cite_lock(&cfg));
    assert(tripi_mkkv_attn_sculpt_validate(&cfg, 4110u, 0, 200, 8192, 8192, 8192, 16384,
                                           &max_new_cap, err, sizeof(err)) == 0);
    /* cap = min(8192, 8192, 8192, 16384-64) = 8192; 8192 - (0+4110+200+1024+16) = 2842 */
    assert(max_new_cap == 2842);

    float bias[4200];
    int32_t blen = -1;
    assert(tripi_mkkv_sculpt_build_precite_bias(&cfg, 4110u, 0, bias, 4200u, &blen) == 0);
    assert(blen == 4110);
    for (int i = 0; i < 3598; i++) assert(bias[i] == 0.0f);
    for (int k = 0; k < 128; k++) {
        float exp_v = 0.5f + (float)(1.2 * (double)(127 - k) / 127.0);
        assert(fabsf(bias[3598 + k] - exp_v) < 1e-6f);
    }
    assert(fabsf(bias[3598] - 1.7f) < 1e-6f);
    assert(fabsf(bias[3598 + 127] - 0.5f) < 1e-6f);
    for (int i = 3598 + 128; i < 4110; i++) assert(fabsf(bias[i] - 0.5f) < 1e-6f);

    /* 2. Nonzero pos_offset + unsorted slot0_damp / other_damp + duplicate non-overlapping IDs + r_lim=1 */
    TriPiMkkvAttnSculpt cfg2;
    tripi_mkkv_attn_sculpt_default(&cfg2);
    cfg2.enabled          = true;
    cfg2.has_rank0_id     = true;
    snprintf(cfg2.rank0_id, sizeof(cfg2.rank0_id), "77");
    cfg2.rank0_attn_bias  = 0.5f;
    cfg2.rank0_head_ramp  = 1.0f;
    cfg2.head_ramp_tokens = 4;
    cfg2.slot0_damp       = -0.8f;
    cfg2.other_damp       = -0.3f;
    cfg2.n_chunks         = 4u;
    /* Deliberately put minimum-start span at index 2 to verify slot0 = min start */
    snprintf(cfg2.chunks[0].id, sizeof(cfg2.chunks[0].id), "77");
    cfg2.chunks[0].start = 20; cfg2.chunks[0].end = 21; /* length 1 -> r_lim == 1 -> ramp = 1.0 */
    snprintf(cfg2.chunks[1].id, sizeof(cfg2.chunks[1].id), "88");
    cfg2.chunks[1].start = 10; cfg2.chunks[1].end = 15;
    snprintf(cfg2.chunks[2].id, sizeof(cfg2.chunks[2].id), "99");
    cfg2.chunks[2].start = 2;  cfg2.chunks[2].end = 6;  /* slot0 (min start = 2) */
    snprintf(cfg2.chunks[3].id, sizeof(cfg2.chunks[3].id), "77");
    cfg2.chunks[3].start = 21; cfg2.chunks[3].end = 27; /* adjacent non-overlapping duplicate ID */

    assert(tripi_mkkv_attn_sculpt_validate(&cfg2, 30u, 16, 10, 4096, 4096, 4096, 8192, NULL, err, sizeof(err)) == 0);
    assert(tripi_mkkv_sculpt_build_precite_bias(&cfg2, 30u, 16, bias, 4200u, &blen) == 0);
    assert(blen == 46);
    for (int i = 0; i < 16; i++) assert(bias[i] == 0.0f);         /* [0..pos_offset) zero */
    assert(bias[16 + 0] == 0.0f && bias[16 + 1] == 0.0f);         /* gap before slot0 */
    for (int i = 2; i < 6; i++)   assert(fabsf(bias[16 + i] - (-0.8f)) < 1e-6f);
    for (int i = 10; i < 15; i++) assert(fabsf(bias[16 + i] - (-0.3f)) < 1e-6f);
    assert(fabsf(bias[16 + 20] - 1.5f) < 1e-6f);                  /* r_lim=1: 0.5 + 1.0 */
    assert(fabsf(bias[16 + 21] - 1.5f) < 1e-6f);                  /* dup span k=0: 0.5 + 1.0 */
    assert(fabsf(bias[16 + 22] - (0.5f + 2.0f / 3.0f)) < 1e-6f);  /* dup span k=1 */
    assert(fabsf(bias[16 + 23] - (0.5f + 1.0f / 3.0f)) < 1e-6f);  /* dup span k=2 */
    assert(fabsf(bias[16 + 24] - 0.5f) < 1e-6f);                  /* dup span k=3: ramp ends at 0.0 */
    assert(fabsf(bias[16 + 25] - 0.5f) < 1e-6f);                  /* tail after head ramp */

    /* 3. Post-citation cite-lock replaces pre-cite bias from fresh zeros */
    assert(tripi_mkkv_sculpt_build_postcite_bias(&cfg, "10001", 4110u, 0, bias, 4200u, &blen) == 0);
    assert(blen == 4110);
    for (int i = 0; i < 45; i++) assert(bias[i] == 0.0f);
    for (int k = 0; k < 128; k++) {
        float exp_v = (float)(1.5 * (double)(127 - k) / 127.0);
        assert(fabsf(bias[45 + k] - exp_v) < 1e-6f);
    }
    for (int i = 45 + 128; i < 557; i++) assert(bias[i] == 0.0f);
    for (int i = 557; i < 560; i++) assert(bias[i] == 0.0f);      /* unspanned gap */
    for (int i = 560; i < 1072; i++) assert(fabsf(bias[i] - (-1.0f)) < 1e-6f);
    for (int i = 3598; i < 4110; i++) assert(fabsf(bias[i] - (-1.0f)) < 1e-6f); /* former rank0 damped! */

    /* Duplicate cited ID ramps BOTH spans and damps non-cited spans */
    cfg2.cite_lock_head_ramp = 1.5f;
    cfg2.cite_lock_noncite_damp = -1.0f;
    assert(tripi_mkkv_sculpt_build_postcite_bias(&cfg2, "77", 30u, 16, bias, 4200u, &blen) == 0);
    assert(blen == 46);
    assert(fabsf(bias[16 + 2] - (-1.0f)) < 1e-6f);
    assert(fabsf(bias[16 + 10] - (-1.0f)) < 1e-6f);
    assert(fabsf(bias[16 + 20] - 1.5f) < 1e-6f);
    assert(fabsf(bias[16 + 21] - 1.5f) < 1e-6f);
    assert(fabsf(bias[16 + 24] - 0.0f) < 1e-6f);

    /* 4. Zero-value guards: all-zero static bias -> len 0; zero cite-lock -> disabled */
    TriPiMkkvAttnSculpt zcfg;
    tripi_mkkv_attn_sculpt_default(&zcfg);
    zcfg.enabled = true;
    zcfg.decode_pos_shift = 512;
    assert(!tripi_mkkv_attn_sculpt_has_static_bias(&zcfg));
    assert(!tripi_mkkv_attn_sculpt_has_cite_lock(&zcfg));
    assert(tripi_mkkv_sculpt_build_precite_bias(&zcfg, 100u, 0, bias, 4200u, &blen) == 0 && blen == 0);
    zcfg.n_chunks = 1u;
    snprintf(zcfg.chunks[0].id, sizeof(zcfg.chunks[0].id), "10001");
    zcfg.chunks[0].start = 0; zcfg.chunks[0].end = 50;
    assert(!tripi_mkkv_attn_sculpt_has_cite_lock(&zcfg)); /* 0.0 ramp + 0.0 damp => disabled! */

    /* 5. Streaming 7-state KMP DFA edge cases */
    TriPiMkkvCiteLockState st;
    /* Split across arbitrary chunks */
    tripi_mkkv_cite_lock_init(&st);
    const char *pieces[] = { "The answer is ", "[", "me", "m:", "59", "520", "] done" };
    bool fired[7] = { false };
    for (int i = 0; i < 7; i++) {
        fired[i] = tripi_mkkv_cite_lock_feed(&st, &cfg, i + 1, pieces[i], strlen(pieces[i]));
    }
    assert(!fired[0] && !fired[1] && !fired[2] && !fired[3] && !fired[4] && !fired[5] && fired[6]);
    assert(st.done && st.locked && strcmp(st.locked_id, "59520") == 0);
    /* Subsequent feed after lock never re-fires */
    assert(!tripi_mkkv_cite_lock_feed(&st, &cfg, 8, "[mem:10001]", 11));

    /* Tricky prefix overlaps: [[mem:, [me[mem:, [mem:abc[mem:, [mem:][mem: */
    const char *tricky[] = {
        "[[mem:59520]",
        "[me[mem:59520]",
        "[mem:abc[mem:59520]",
        "[mem:][mem:59520]",
        "[mem:12[mem:59520]",
    };
    for (size_t ti = 0; ti < sizeof(tricky) / sizeof(tricky[0]); ti++) {
        tripi_mkkv_cite_lock_init(&st);
        assert(tripi_mkkv_cite_lock_feed(&st, &cfg, 1, tricky[ti], strlen(tricky[ti])));
        assert(st.done && st.locked && strcmp(st.locked_id, "59520") == 0);
    }

    /* First-match semantics matching Python re.search: unknown first ID stops permanently! */
    tripi_mkkv_cite_lock_init(&st);
    assert(!tripi_mkkv_cite_lock_feed(&st, &cfg, 1, "[mem:99999] [mem:59520]", 23));
    assert(st.done && !st.locked);
    assert(!tripi_mkkv_cite_lock_feed(&st, &cfg, 2, "[mem:10001]", 11));
    assert(!st.locked);

    /* cite_lock_max_tokens boundary: inclusive at max, disabled past max */
    tripi_mkkv_cite_lock_init(&st);
    assert(tripi_mkkv_cite_lock_feed(&st, &cfg, 48, "[mem:10001]", 11));
    assert(st.locked && strcmp(st.locked_id, "10001") == 0);
    tripi_mkkv_cite_lock_init(&st);
    assert(!tripi_mkkv_cite_lock_feed(&st, &cfg, 49, "[mem:10001]", 11));
    assert(st.done && !st.locked);

    /* 33-digit overflow ID terminates cleanly without locking or OOB */
    tripi_mkkv_cite_lock_init(&st);
    const char *ovf = "[mem:123456789012345678901234567890123][mem:59520]";
    assert(!tripi_mkkv_cite_lock_feed(&st, &cfg, 1, ovf, strlen(ovf)));
    assert(st.done && !st.locked);

    /* 6. Strict validator rejection cases */
    TriPiMkkvAttnSculpt bad;
    /* n_doc_tokens == 0 */
    assert(tripi_mkkv_attn_sculpt_validate(&cfg, 0u, 0, 10, 8192, 8192, 8192, 16384, NULL, err, sizeof(err)) != 0);
    /* Non-finite / > 64 bias */
    bad = cfg; bad.rank0_attn_bias = NAN;
    assert(tripi_mkkv_attn_sculpt_validate(&bad, 4110u, 0, 10, 8192, 8192, 8192, 16384, NULL, err, sizeof(err)) != 0);
    bad = cfg; bad.rank0_attn_bias = INFINITY;
    assert(tripi_mkkv_attn_sculpt_validate(&bad, 4110u, 0, 10, 8192, 8192, 8192, 16384, NULL, err, sizeof(err)) != 0);
    bad = cfg; bad.cite_lock_head_ramp = 64.5f;
    assert(tripi_mkkv_attn_sculpt_validate(&bad, 4110u, 0, 10, 8192, 8192, 8192, 16384, NULL, err, sizeof(err)) != 0);
    /* Bad head_ramp_tokens / cite_lock_max_tokens / decode_pos_shift */
    bad = cfg; bad.head_ramp_tokens = 0;
    assert(tripi_mkkv_attn_sculpt_validate(&bad, 4110u, 0, 10, 8192, 8192, 8192, 16384, NULL, err, sizeof(err)) != 0);
    bad = cfg; bad.head_ramp_tokens = 4097;
    assert(tripi_mkkv_attn_sculpt_validate(&bad, 4110u, 0, 10, 8192, 8192, 8192, 16384, NULL, err, sizeof(err)) != 0);
    bad = cfg; bad.cite_lock_max_tokens = 0;
    assert(tripi_mkkv_attn_sculpt_validate(&bad, 4110u, 0, 10, 8192, 8192, 8192, 16384, NULL, err, sizeof(err)) != 0);
    bad = cfg; bad.cite_lock_max_tokens = 513;
    assert(tripi_mkkv_attn_sculpt_validate(&bad, 4110u, 0, 10, 8192, 8192, 8192, 16384, NULL, err, sizeof(err)) != 0);
    bad = cfg; bad.decode_pos_shift = -1;
    assert(tripi_mkkv_attn_sculpt_validate(&bad, 4110u, 0, 10, 8192, 8192, 8192, 16384, NULL, err, sizeof(err)) != 0);
    bad = cfg; bad.decode_pos_shift = 8192;
    assert(tripi_mkkv_attn_sculpt_validate(&bad, 4110u, 0, 10, 8192, 8192, 8192, 16384, NULL, err, sizeof(err)) != 0);
    /* Capacity overflow: 4110 + 200 + 3866 + 17 = 8193 > 8192 */
    bad = cfg; bad.decode_pos_shift = 3866;
    assert(tripi_mkkv_attn_sculpt_validate(&bad, 4110u, 0, 200, 8192, 8192, 8192, 16384, NULL, err, sizeof(err)) != 0);
    bad.decode_pos_shift = 3865; /* 4110 + 200 + 3865 + 17 = 8192 -> max_new_cap = 1 */
    assert(tripi_mkkv_attn_sculpt_validate(&bad, 4110u, 0, 200, 8192, 8192, 8192, 16384, &max_new_cap, err, sizeof(err)) == 0);
    assert(max_new_cap == 1);
    /* Bad spans: negative, inverted, OOB, overlapping, >64, invalid ID */
    bad = cfg; bad.chunks[0].start = -1;
    assert(tripi_mkkv_attn_sculpt_validate(&bad, 4110u, 0, 10, 8192, 8192, 8192, 16384, NULL, err, sizeof(err)) != 0);
    bad = cfg; bad.chunks[0].start = 500; bad.chunks[0].end = 500;
    assert(tripi_mkkv_attn_sculpt_validate(&bad, 4110u, 0, 10, 8192, 8192, 8192, 16384, NULL, err, sizeof(err)) != 0);
    bad = cfg; bad.chunks[2].end = 4111;
    assert(tripi_mkkv_attn_sculpt_validate(&bad, 4110u, 0, 10, 8192, 8192, 8192, 16384, NULL, err, sizeof(err)) != 0);
    bad = cfg; bad.chunks[1].start = 556; /* overlaps [45, 557) */
    assert(tripi_mkkv_attn_sculpt_validate(&bad, 4110u, 0, 10, 8192, 8192, 8192, 16384, NULL, err, sizeof(err)) != 0);
    bad = cfg; bad.n_chunks = TRIPI_MKKV_MAX_CHUNK_SPANS + 1u;
    assert(tripi_mkkv_attn_sculpt_validate(&bad, 4110u, 0, 10, 8192, 8192, 8192, 16384, NULL, err, sizeof(err)) != 0);
    bad = cfg; snprintf(bad.chunks[0].id, sizeof(bad.chunks[0].id), "12a");
    assert(tripi_mkkv_attn_sculpt_validate(&bad, 4110u, 0, 10, 8192, 8192, 8192, 16384, NULL, err, sizeof(err)) != 0);
    /* Missing rank0_id in chunk_spans, or nonzero rank0 bias without rank0_id */
    bad = cfg; snprintf(bad.rank0_id, sizeof(bad.rank0_id), "99999");
    assert(tripi_mkkv_attn_sculpt_validate(&bad, 4110u, 0, 10, 8192, 8192, 8192, 16384, NULL, err, sizeof(err)) != 0);
    bad = cfg; bad.has_rank0_id = false; bad.rank0_id[0] = '\0';
    assert(tripi_mkkv_attn_sculpt_validate(&bad, 4110u, 0, 10, 8192, 8192, 8192, 16384, NULL, err, sizeof(err)) != 0);

    printf("ok p10b MKKV attention sculpt math, post-cite lock, 7-state DFA & strict validation\n");
}

static void test_mkkv_v2_conformance_hardening(void) {
    /* 1. Canonical Int8Group32 quantizer: all-zero emits 0x3C00 (1.0); subnormal clamps to 0x0001. */
    uint16_t zeros[32] = {0};
    uint8_t q8[32] = {0}, sc8[2] = {0};
    assert(tripi_mkkv_quantize_f16_to_int8_g32(zeros, 32u, q8, sc8) == 0);
    assert(((uint16_t)sc8[0] | ((uint16_t)sc8[1] << 8)) == 0x3C00u);
    for (int i = 0; i < 32; i++) assert(q8[i] == 0u);

    uint16_t tiny[32] = {0};
    tiny[0] = 0x0001u; /* smallest positive FP16 subnormal 2^-24: /127 underflows -> clamp 0x0001 */
    assert(tripi_mkkv_quantize_f16_to_int8_g32(tiny, 32u, q8, sc8) == 0);
    assert(((uint16_t)sc8[0] | ((uint16_t)sc8[1] << 8)) == 0x0001u);
    assert((int8_t)q8[0] == 1);

    uint8_t q4[16] = {0}, sc4[2] = {0};
    assert(tripi_mkkv_quantize_f16_to_int4_g32(zeros, 32u, q4, sc4) == 0);
    assert(((uint16_t)sc4[0] | ((uint16_t)sc4[1] << 8)) == 0x3C00u);
    assert(tripi_mkkv_quantize_f16_to_int4_g32(tiny, 32u, q4, sc4) == 0);
    assert(((uint16_t)sc4[0] | ((uint16_t)sc4[1] << 8)) == 0x0001u);

    /* 2. RoPE delta_pos > 2^53 - 1 fails closed; NaN input fails closed atomically even at delta=0. */
    float keys[16];
    for (int i = 0; i < 16; i++) keys[i] = (float)(i + 1) * 0.25f;
    assert(tripi_mkkv_rebase_proportional_rope_f32(keys, 2u, 8, 4, 1e6, 9007199254740992LL) != 0);
    assert(tripi_mkkv_rebase_proportional_rope_f32(keys, 2u, 8, 4, 1e6, -9007199254740992LL) != 0);
    assert(tripi_mkkv_rebase_proportional_rope_f32(keys, 2u, 8, 4, 1e6, 9007199254740991LL) == 0);
    float orig0 = keys[0];
    keys[15] = NAN;
    assert(tripi_mkkv_rebase_proportional_rope_f32(keys, 2u, 8, 4, 1e6, 0) != 0);
    assert(tripi_mkkv_rebase_proportional_rope_f32(keys, 2u, 8, 4, 1e6, 4) != 0);
    assert(keys[0] == orig0);

    /* 3. Default ARM64/NPU caps (512 MiB wire / 2 GiB expanded FP32) allow > 256 MiB expanded
     * pages out of the box, while env overrides (TRIPI_MKKV_MAX_* / MONGRELKV_MAX_*) enforce
     * fail-closed bounds and reject malformed/non-positive/conflicting values. */
    /* fa_5_11_17_23: 4 layers * 2 kv_heads * 512 hd * 2(K+V) * 4B = 32,768 B/tok expanded FP32.
     * 8193 tokens => 268,468,224 B (> 256 MiB, < 2 GiB), wire INT4 ~35.6 MiB! */
    {
        const uint32_t n_tok = 8193u;
        const size_t elems = (size_t)n_tok * 2u * 512u;
        const size_t dlen = elems / 2u;
        const size_t slen = (elems / 32u) * 2u;
        const size_t total = TRIPI_MKKV_HEADER_BYTES + 4u * (TRIPI_MKKV_V2_DESC_BYTES + 2u * dlen + 2u * slen);
        assert(total < TRIPI_MKKV_MAX_BLOB_BYTES);
        uint8_t *bomb = (uint8_t *)calloc(1u, total);
        assert(bomb != NULL);
        memcpy(bomb, TRIPI_MKKV_MAGIC, 4u);
        put_u16_le(bomb + 4, TRIPI_MKKV_VERSION_V2);
        bomb[6] = TRIPI_MKKV_SCOPE_FA_5_11_17_23;
        bomb[7] = TRIPI_MKKV_QUANT_MIXED_V2;
        put_u16_le(bomb + 10, 2u);
        put_u32_le(bomb + 12, n_tok);
        put_u16_le(bomb + 16, 4u);
        static const uint16_t lids[4] = { 5, 11, 17, 23 };
        size_t pos = TRIPI_MKKV_HEADER_BYTES;
        for (int li = 0; li < 4; li++) {
            uint8_t *d = bomb + pos;
            put_u16_le(d + 0, lids[li]);
            put_u16_le(d + 2, 512u);
            d[4] = 3u;
            d[5] = 32u;
            put_u32_le(d + 8, (uint32_t)dlen);
            put_u32_le(d + 12, (uint32_t)dlen);
            put_u32_le(d + 16, (uint32_t)slen);
            put_u32_le(d + 20, (uint32_t)slen);
            pos += TRIPI_MKKV_V2_DESC_BYTES + 2u * dlen + 2u * slen;
        }
        TriPiMkkvParsed mp;
        char err[256] = {0};
        /* Default 512 MiB wire / 2 GiB decoded permits 268,468,224 B expanded page. */
        assert(tripi_mkkv_parse(bomb, total, &mp, err, sizeof(err)) == 0);
        assert(mp.n_tokens == n_tok);

        /* Enforcing 256 MiB via TRIPI_MKKV_MAX_DECODED_BYTES rejects it fail-closed with hint. */
        assert(setenv("TRIPI_MKKV_MAX_DECODED_BYTES", "268435456", 1) == 0);
        err[0] = '\0';
        assert(tripi_mkkv_parse(bomb, total, &mp, err, sizeof(err)) != 0);
        assert(strstr(err, "TRIPI_MKKV_MAX_DECODED_BYTES") != NULL);
        assert(unsetenv("TRIPI_MKKV_MAX_DECODED_BYTES") == 0);

        /* Enforcing smaller wire cap via MONGRELKV_MAX_BLOB_BYTES rejects it fail-closed with hint. */
        char blob_cap_str[32];
        snprintf(blob_cap_str, sizeof(blob_cap_str), "%zu", total - 1u);
        assert(setenv("MONGRELKV_MAX_BLOB_BYTES", blob_cap_str, 1) == 0);
        err[0] = '\0';
        assert(tripi_mkkv_parse(bomb, total, &mp, err, sizeof(err)) != 0);
        assert(strstr(err, "TRIPI_MKKV_MAX_BLOB_BYTES") != NULL);
        assert(unsetenv("MONGRELKV_MAX_BLOB_BYTES") == 0);

        /* Fail-closed rejection of malformed, zero, negative, suffixed, overflow, and conflicting envs. */
        static const char *bad_envs[] = {
            "", "0", "-1", "+1024", " 1024 ", "100MB", "abc", "99999999999999999999"
        };
        for (size_t bi = 0; bi < sizeof(bad_envs) / sizeof(bad_envs[0]); bi++) {
            size_t out_lim = 0u;
            assert(setenv("TRIPI_MKKV_MAX_BLOB_BYTES", bad_envs[bi], 1) == 0);
            assert(tripi_mkkv_resolve_max_blob_bytes(&out_lim, err, sizeof(err)) != 0);
            assert(unsetenv("TRIPI_MKKV_MAX_BLOB_BYTES") == 0);

            assert(setenv("MONGRELKV_MAX_DECODED_BYTES", bad_envs[bi], 1) == 0);
            assert(tripi_mkkv_resolve_max_decoded_bytes(&out_lim, err, sizeof(err)) != 0);
            assert(unsetenv("MONGRELKV_MAX_DECODED_BYTES") == 0);
        }
        {
            size_t out_lim = 0u;
            assert(setenv("TRIPI_MKKV_MAX_DECODED_BYTES", "536870912", 1) == 0);
            assert(setenv("MONGRELKV_MAX_DECODED_BYTES", "1073741824", 1) == 0);
            assert(tripi_mkkv_resolve_max_decoded_bytes(&out_lim, err, sizeof(err)) != 0);
            assert(unsetenv("TRIPI_MKKV_MAX_DECODED_BYTES") == 0);
            assert(unsetenv("MONGRELKV_MAX_DECODED_BYTES") == 0);
        }
        free(bomb);
    }

    printf("ok MKKV v2 conformance hardening (canonical int8, subnormal clamp, RoPE 2^53, configurable FP32/blob ceilings)\n");
}

static void test_mkkv_generic_global_and_completeness(void) {
    char err[256] = {0};

    assert(strcmp(tripi_mkkv_scope_name(TRIPI_MKKV_SCOPE_GENERIC_GLOBAL), "generic_global") == 0);
    assert(!tripi_mkkv_scope_has_local(TRIPI_MKKV_SCOPE_GENERIC_GLOBAL));

    /* 1. Gemma 4 30L (26B-A4B): global [5, 11, 17, 23, 29], 2 global KV heads, head_dim 512 */
    {
        static const uint16_t lids30[5] = { 5, 11, 17, 23, 29 };
        static const uint16_t hds30[5]  = { 512, 512, 512, 512, 512 };
        static const uint8_t  qs30[5]   = { 3, 3, 3, 2, 2 }; /* mixed INT4/INT8 */
        const size_t n_el = 2u * 2u * 512u;
        uint16_t *kbuf = (uint16_t *)calloc(n_el, sizeof(uint16_t));
        uint16_t *vbuf = (uint16_t *)calloc(n_el, sizeof(uint16_t));
        assert(kbuf && vbuf);
        for (size_t i = 0; i < n_el; i++) {
            kbuf[i] = tripi_mkkv_f32_to_f16_bits((float)((int)(i % 13) - 6) * 0.25f);
            vbuf[i] = tripi_mkkv_f32_to_f16_bits((float)((int)(i % 11) - 5) * 0.25f);
        }
        const uint16_t *sk[5] = { kbuf, kbuf, kbuf, kbuf, kbuf };
        const uint16_t *sv[5] = { vbuf, vbuf, vbuf, vbuf, vbuf };
        uint8_t *blob = NULL;
        size_t blen = 0;
        assert(tripi_mkkv_encode_v2_generic_global_from_f16_layers(
                   lids30, hds30, 5, qs30, 2, 2, sk, sv, &blob, &blen, err, sizeof(err)) == 0);

        TriPiMkkvParsed mp;
        assert(tripi_mkkv_parse(blob, blen, &mp, err, sizeof(err)) == 0);
        assert(mp.scope_id == TRIPI_MKKV_SCOPE_GENERIC_GLOBAL);
        assert(mp.n_layers == 5u && mp.n_kv_heads == 2u && mp.n_tokens == 2u);
        for (uint16_t i = 0; i < 5u; i++) {
            assert(mp.layers[i].layer_id == lids30[i]);
            assert(mp.layers[i].is_global == true);
        }
        /* RoPE rebasing allowed on generic_global */
        assert(tripi_mkkv_validate_numeric_at_offset(&mp, 16, 128, 1e6, err, sizeof(err)) == 0);

        uint8_t is_swa30[30];
        for (int l = 0; l < 30; l++) is_swa30[l] = ((l % 6) == 5) ? 0u : 1u;
        assert(tripi_mkkv_validate_global_coverage(&mp, is_swa30, 30, err, sizeof(err)) == 0);

        /* 30L page injected into 60L model MUST fail closed (layers 35..59 uncovered!) */
        uint8_t is_swa60[60];
        for (int l = 0; l < 60; l++) is_swa60[l] = ((l % 6) == 5) ? 0u : 1u;
        assert(tripi_mkkv_validate_global_coverage(&mp, is_swa60, 60, err, sizeof(err)) != 0);

        /* Legacy 24L fa_5_11_17_23 page injected into 30L or 60L MUST fail closed! */
        size_t flen = 0;
        TriPiMkkvQuant fq[4] = {
            TRIPI_MKKV_QUANT_INT4_G32, TRIPI_MKKV_QUANT_INT4_G32,
            TRIPI_MKKV_QUANT_INT4_G32, TRIPI_MKKV_QUANT_INT8_G32
        };
        uint8_t *fblob = build_fa4_v2_blob(2, fq, &flen, false);
        TriPiMkkvParsed fmp;
        assert(tripi_mkkv_parse(fblob, flen, &fmp, err, sizeof(err)) == 0);
        assert(tripi_mkkv_validate_global_coverage(&fmp, is_swa30, 30, err, sizeof(err)) != 0);
        assert(tripi_mkkv_validate_global_coverage(&fmp, is_swa60, 60, err, sizeof(err)) != 0);
        /* Same 24L page on 24L owning E4B succeeds */
        assert(tripi_mkkv_validate_global_coverage(&fmp, is_swa30, 24, err, sizeof(err)) == 0);
        free(fblob);

        /* Cache accepts scope_id = 8 and reports generic_global */
        TriPiMkkvCache *cache = tripi_mkkv_cache_create(8u * 1024u * 1024u, 16u);
        assert(cache != NULL);
        assert(tripi_mkkv_cache_put(cache, "t1", "g4_30l", blob, blen, 2, false) == TRIPI_MKKV_CACHE_OK);
        TriPiMkkvCacheEntry *ent = tripi_mkkv_cache_get_ref(cache, "t1", "g4_30l");
        assert(ent != NULL && ent->scope_id == TRIPI_MKKV_SCOPE_GENERIC_GLOBAL && !ent->has_local);
        tripi_mkkv_cache_release(cache, ent);
        tripi_mkkv_cache_destroy(cache);

        free(blob);
        free(kbuf);
        free(vbuf);
    }

    /* 2. Gemma 4 60L (31B): global [5,11,17,23,29,35,41,47,53,59], 4 global KV heads, head_dim 512 */
    {
        static const uint16_t lids60[10] = { 5, 11, 17, 23, 29, 35, 41, 47, 53, 59 };
        static const uint16_t hds60[10]  = { 512, 512, 512, 512, 512, 512, 512, 512, 512, 512 };
        static const uint8_t  qs60[10]   = { 3, 3, 3, 3, 3, 3, 3, 3, 2, 2 };
        const size_t n_el = 1u * 4u * 512u;
        uint16_t *kbuf = (uint16_t *)calloc(n_el, sizeof(uint16_t));
        uint16_t *vbuf = (uint16_t *)calloc(n_el, sizeof(uint16_t));
        assert(kbuf && vbuf);
        const uint16_t *sk[10], *sv[10];
        for (int i = 0; i < 10; i++) { sk[i] = kbuf; sv[i] = vbuf; }
        uint8_t *blob = NULL;
        size_t blen = 0;
        assert(tripi_mkkv_encode_v2_generic_global_from_f16_layers(
                   lids60, hds60, 10, qs60, 4, 1, sk, sv, &blob, &blen, err, sizeof(err)) == 0);
        TriPiMkkvParsed mp;
        assert(tripi_mkkv_parse(blob, blen, &mp, err, sizeof(err)) == 0);
        assert(mp.n_layers == 10u && mp.n_kv_heads == 4u && mp.layers[9].layer_id == 59u);
        uint8_t is_swa60[60];
        for (int l = 0; l < 60; l++) is_swa60[l] = ((l % 6) == 5) ? 0u : 1u;
        assert(tripi_mkkv_validate_global_coverage(&mp, is_swa60, 60, err, sizeof(err)) == 0);
        free(blob);
        free(kbuf);
        free(vbuf);
    }

    /* 3. Gemma 4 E2B: global [4, 9, 14], 1 global KV head, head_dim 512 + v1 is_global==0 rejection */
    {
        static const uint16_t lids_e2b[3] = { 4, 9, 14 };
        static const uint16_t hds_e2b[3]  = { 512, 512, 512 };
        static const uint8_t  qs_e2b[3]   = { 1, 1, 1 };
        const size_t n_el = 1u * 1u * 512u;
        uint16_t *kbuf = (uint16_t *)calloc(n_el, sizeof(uint16_t));
        uint16_t *vbuf = (uint16_t *)calloc(n_el, sizeof(uint16_t));
        const uint16_t *sk[3] = { kbuf, kbuf, kbuf };
        const uint16_t *sv[3] = { vbuf, vbuf, vbuf };
        uint8_t *blob = NULL;
        size_t blen = 0;
        assert(tripi_mkkv_encode_v2_generic_global_from_f16_layers(
                   lids_e2b, hds_e2b, 3, qs_e2b, 1, 1, sk, sv, &blob, &blen, err, sizeof(err)) == 0);
        TriPiMkkvParsed mp;
        assert(tripi_mkkv_parse(blob, blen, &mp, err, sizeof(err)) == 0);
        assert(mp.n_layers == 3u && mp.n_kv_heads == 1u);
        uint8_t is_swa_e2b[15];
        for (int l = 0; l < 15; l++) is_swa_e2b[l] = ((l % 5) == 4) ? 0u : 1u;
        assert(tripi_mkkv_validate_global_coverage(&mp, is_swa_e2b, 15, err, sizeof(err)) == 0);

        /* Non-ascending layer_id in scope_id=8 must fail closed */
        put_u16_le(blob + TRIPI_MKKV_HEADER_BYTES, 9u); /* [9, 9, 14] */
        assert(tripi_mkkv_parse(blob, blen, &mp, err, sizeof(err)) != 0);
        put_u16_le(blob + TRIPI_MKKV_HEADER_BYTES, 4u);

        /* n_layers == 0 must fail closed */
        put_u16_le(blob + 16, 0u);
        assert(tripi_mkkv_parse(blob, blen, &mp, err, sizeof(err)) != 0);
        free(blob);
        free(kbuf);
        free(vbuf);

        /* v1 generic_global with is_global==0 must fail closed, is_global==1 passes */
        size_t dlen = 1u * 1u * 64u * 2u; /* BF16 head_dim=64 */
        size_t v1_len = TRIPI_MKKV_HEADER_BYTES + TRIPI_MKKV_V1_DESC_BYTES + 2u * dlen;
        uint8_t *v1 = (uint8_t *)calloc(1u, v1_len);
        memcpy(v1, TRIPI_MKKV_MAGIC, 4u);
        put_u16_le(v1 + 4, TRIPI_MKKV_VERSION_V1);
        v1[6] = TRIPI_MKKV_SCOPE_GENERIC_GLOBAL;
        v1[7] = 0u; /* BF16 */
        put_u16_le(v1 + 10, 1u);
        put_u32_le(v1 + 12, 1u);
        put_u16_le(v1 + 16, 1u);
        uint8_t *d = v1 + TRIPI_MKKV_HEADER_BYTES;
        put_u16_le(d + 0, 14u);
        put_u16_le(d + 2, 64u);
        d[4] = 0u; /* invalid is_global=0 for generic_global */
        put_u32_le(d + 6, (uint32_t)dlen);
        put_u32_le(d + 10, (uint32_t)dlen);
        assert(tripi_mkkv_parse(v1, v1_len, &mp, err, sizeof(err)) != 0);
        d[4] = 1u; /* valid is_global=1 */
        assert(tripi_mkkv_parse(v1, v1_len, &mp, err, sizeof(err)) == 0);
        assert(mp.layers[0].layer_id == 14u && mp.layers[0].is_global == true);
        free(v1);
    }

    printf("ok MKKV scope_id=8 generic_global (E2B/30L/60L) & fail-closed global completeness\n");
}

typedef struct {
    void  *ptr;
    size_t len;
} CleanCallRec;

static CleanCallRec g_clean_recs[128];
static size_t       g_clean_rec_n = 0u;

static void test_record_clean_cb(void *ptr, size_t len) {
    if (g_clean_rec_n < 128u) {
        g_clean_recs[g_clean_rec_n].ptr = ptr;
        g_clean_recs[g_clean_rec_n].len = len;
    }
    g_clean_rec_n++;
}

static void test_f2_swa_and_global_rollback_scrub(void) {
    char err[256] = {0};

    /* 1. Build a FULL_0_23 (20 local SWA + 4 global) MKKV v2 INT8_G32 page, then poison
     *    layer 23 with non-canonical q=-128 so layers 0..22 (including ALL 20 local SWA
     *    layers) hydrate first and layer 23 fails mid-hydration. */
    const uint16_t *ids = NULL;
    size_t n_layers = 0u;
    assert(tripi_mkkv_scope_layers(TRIPI_MKKV_SCOPE_FULL_0_23, &ids, &n_layers) == 0);
    assert(n_layers == 24u);

    const uint32_t n_tokens = 2u;
    const uint16_t n_kv_heads = 2u;
    uint8_t lqs[24];
    uint16_t *src_k_arr[24], *src_v_arr[24];
    const uint16_t *sk[24], *sv[24];
    for (size_t i = 0u; i < n_layers; i++) {
        lqs[i] = 2u; /* int8_g32 */
        uint16_t hd = tripi_mkkv_is_global_layer(ids[i]) ? 512u : 256u;
        size_t n_el = (size_t)n_tokens * (size_t)n_kv_heads * (size_t)hd;
        src_k_arr[i] = (uint16_t *)malloc(n_el * sizeof(uint16_t));
        src_v_arr[i] = (uint16_t *)malloc(n_el * sizeof(uint16_t));
        assert(src_k_arr[i] && src_v_arr[i]);
        for (size_t e = 0u; e < n_el; e++) {
            src_k_arr[i][e] = tripi_mkkv_f32_to_f16_bits(1.25f + (float)(i + 1u) * 0.05f);
            src_v_arr[i][e] = tripi_mkkv_f32_to_f16_bits(-0.75f - (float)(i + 1u) * 0.05f);
        }
        sk[i] = src_k_arr[i];
        sv[i] = src_v_arr[i];
    }

    uint8_t *blob = NULL;
    size_t blen = 0u;
    assert(tripi_mkkv_encode_v2_from_f16_layers(
               TRIPI_MKKV_SCOPE_FULL_0_23, lqs, n_kv_heads, n_tokens,
               sk, sv, &blob, &blen, err, sizeof(err)) == 0);

    TriPiMkkvParsed mp;
    assert(tripi_mkkv_parse(blob, blen, &mp, err, sizeof(err)) == 0);
    /* Poison layer 23 k_data[0] with non-canonical INT8_MIN (-128 = 0x80). */
    size_t poison_off = (size_t)(mp.layers[23].k_data - blob);
    blob[poison_off] = 0x80u;
    assert(tripi_mkkv_parse(blob, blen, &mp, err, sizeof(err)) == 0);

    TriPiMkkvLayerDmaTarget targets[24];
    const int32_t local_ring = 4;
    const int32_t global_ring = 8;
    for (size_t i = 0u; i < n_layers; i++) {
        bool is_g = mp.layers[i].is_global;
        int32_t rcap = is_g ? global_ring : local_ring;
        size_t rbytes = (size_t)rcap * (size_t)n_kv_heads * (size_t)mp.layers[i].head_dim * sizeof(uint16_t);
        targets[i].dst_k = (uint16_t *)malloc(rbytes);
        targets[i].dst_v = (uint16_t *)malloc(rbytes);
        targets[i].ring_cap = rcap;
        targets[i].ring_bytes = rbytes;
        assert(targets[i].dst_k && targets[i].dst_v);
        memset(targets[i].dst_k, 0xA5, rbytes);
        memset(targets[i].dst_v, 0x5A, rbytes);
    }

    g_clean_rec_n = 0u;
    assert(tripi_mkkv_dequant_layers_to_f16_atomic(
               &mp, targets, 0, 0, 128, 1e6,
               test_record_clean_cb, err, sizeof(err)) != 0);

    /* Every local SWA layer MUST be 100% zero-scrubbed across full ring AND cache-cleaned;
     * every global layer MUST be zero-scrubbed across [0..n_tokens). */
    for (size_t i = 0u; i < n_layers; i++) {
        bool is_g = mp.layers[i].is_global;
        size_t check_b = is_g
                       ? ((size_t)n_tokens * (size_t)n_kv_heads * (size_t)mp.layers[i].head_dim * sizeof(uint16_t))
                       : targets[i].ring_bytes;
        const uint8_t *kb = (const uint8_t *)targets[i].dst_k;
        const uint8_t *vb = (const uint8_t *)targets[i].dst_v;
        for (size_t b = 0u; b < check_b; b++) {
            assert(kb[b] == 0u);
            assert(vb[b] == 0u);
        }
        bool cleaned_k = false, cleaned_v = false;
        for (size_t c = 0u; c < g_clean_rec_n && c < 128u; c++) {
            if (g_clean_recs[c].ptr == targets[i].dst_k && g_clean_recs[c].len == check_b) cleaned_k = true;
            if (g_clean_recs[c].ptr == targets[i].dst_v && g_clean_recs[c].len == check_b) cleaned_v = true;
        }
        assert(cleaned_k && cleaned_v);
        free(targets[i].dst_k);
        free(targets[i].dst_v);
        free(src_k_arr[i]);
        free(src_v_arr[i]);
    }
    free(blob);
    printf("ok F2 rollback scrub wipes ALL touched global AND local SWA DMA layers on mid-hydration error\n");
}

static void test_scope8_over24l_and_origin_and_pins_and_hydrated_cache(void) {
    char err[256] = {0};

    /* 1. scope_id=8 with >24 layers: 30L, 60L, and 64L (matching MKKV-v2 limit) */
    {
        uint16_t lids60[64], hds60[64];
        uint8_t  qs60[64];
        const uint16_t *sk[64], *sv[64];
        const size_t n_el = 1u * 2u * 64u; /* n_tokens=1, n_kv_heads=2, head_dim=64 */
        uint16_t *kbuf = (uint16_t *)calloc(n_el, sizeof(uint16_t));
        uint16_t *vbuf = (uint16_t *)calloc(n_el, sizeof(uint16_t));
        assert(kbuf && vbuf);
        for (size_t e = 0u; e < n_el; e++) {
            kbuf[e] = tripi_mkkv_f32_to_f16_bits(0.5f + (float)(e % 7u) * 0.1f);
            vbuf[e] = tripi_mkkv_f32_to_f16_bits(-0.25f - (float)(e % 5u) * 0.1f);
        }
        for (uint16_t i = 0u; i < 64u; i++) {
            lids60[i] = i;
            hds60[i]  = 64u;
            qs60[i]   = (i % 2u == 0u) ? 2u : 3u; /* mixed int8_g32 / int4_g32 */
            sk[i]     = kbuf;
            sv[i]     = vbuf;
        }
        /* 30L and 60L encode/parse/summarize/coverage */
        const size_t test_counts[3] = { 30u, 60u, 64u };
        for (size_t ci = 0u; ci < 3u; ci++) {
            size_t nl = test_counts[ci];
            uint8_t *blob = NULL;
            size_t blen = 0u;
            assert(tripi_mkkv_encode_v2_generic_global_from_f16_layers(
                       lids60, hds60, nl, qs60, 2u, 1u, sk, sv,
                       &blob, &blen, err, sizeof(err)) == 0);
            TriPiMkkvParsed mp;
            assert(tripi_mkkv_parse(blob, blen, &mp, err, sizeof(err)) == 0);
            assert(mp.scope_id == TRIPI_MKKV_SCOPE_GENERIC_GLOBAL);
            assert(mp.n_layers == (uint16_t)nl);
            assert(mp.layers[nl - 1u].layer_id == (uint16_t)(nl - 1u));
            TriPiMkkvPageSummary sum;
            tripi_mkkv_summarize_parsed(&mp, &sum);
            assert(sum.n_layers == (uint16_t)nl && !sum.has_local);
            uint64_t exp_mask = (nl == 64u) ? UINT64_MAX : ((1ULL << nl) - 1ULL);
            assert(sum.layer_mask == exp_mask);

            uint8_t is_swa[64];
            memset(is_swa, 0, sizeof(is_swa));
            assert(tripi_mkkv_validate_global_coverage(&mp, is_swa, (int32_t)nl, err, sizeof(err)) == 0);
            if (nl < 64u) {
                /* Missing trailing global layer must fail closed! */
                assert(tripi_mkkv_validate_global_coverage(&mp, is_swa, (int32_t)(nl + 1u), err, sizeof(err)) != 0);
            }
            free(blob);
        }
        /* 65 layers must fail closed */
        {
            uint8_t *bad_b = NULL;
            size_t bad_l = 0u;
            assert(tripi_mkkv_encode_v2_generic_global_from_f16_layers(
                       lids60, hds60, 65u, qs60, 2u, 1u, sk, sv,
                       &bad_b, &bad_l, err, sizeof(err)) != 0);
        }
        free(kbuf);
        free(vbuf);
    }

    /* 2. IEEE 802.3 CRC32 vector + pin parsers + constant-time pin checks */
    {
        static const uint8_t k_vec[] = "123456789";
        assert(tripi_mkkv_crc32(k_vec, 9u) == 0xCBF43926u);
        uint32_t pc = 0u;
        assert(tripi_mkkv_parse_crc32_hex("cbf43926", &pc) == 0 && pc == 0xCBF43926u);
        assert(tripi_mkkv_parse_crc32_hex("0xCBF43926", &pc) == 0 && pc == 0xCBF43926u);
        assert(tripi_mkkv_parse_crc32_hex("cbf4392", &pc) != 0);
        assert(tripi_mkkv_parse_crc32_hex("cbf439260", &pc) != 0);
        assert(tripi_mkkv_parse_crc32_hex("zzzzzzzz", &pc) != 0);

        char sh[65];
        assert(tripi_mkkv_parse_sha256_hex(
                   "SHA256:0123456789ABCDEF0123456789abcdef0123456789abcdef0123456789abcdef", sh) == 0);
        assert(strcmp(sh, "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef") == 0);
        assert(tripi_mkkv_parse_sha256_hex("0123456789abcdef", sh) != 0);
    }

    /* 3. captured_token_origin delta_pos = pos_offset - captured_token_origin +
     *    request-level CRC32/SHA-256 pins + bounded tenant-isolated hydrated FP16 cache */
    {
        int64_t dp = 0;
        assert(tripi_mkkv_compute_rope_delta_pos(64, 64, &dp, err, sizeof(err)) == 0 && dp == 0);
        assert(tripi_mkkv_compute_rope_delta_pos(100, 36, &dp, err, sizeof(err)) == 0 && dp == 64);
        assert(tripi_mkkv_compute_rope_delta_pos(20, 84, &dp, err, sizeof(err)) == 0 && dp == -64);
        assert(tripi_mkkv_compute_rope_delta_pos(-1, 0, &dp, err, sizeof(err)) != 0);
        assert(tripi_mkkv_compute_rope_delta_pos(0, -1, &dp, err, sizeof(err)) != 0);

        size_t blen = 0u;
        TriPiMkkvQuant fq[4] = {
            TRIPI_MKKV_QUANT_BF16, TRIPI_MKKV_QUANT_BF16,
            TRIPI_MKKV_QUANT_BF16, TRIPI_MKKV_QUANT_BF16
        };
        uint8_t *blob = build_fa4_v2_blob(4u, fq, &blen, false);
        assert(blob != NULL && blen > 0u);

        char sha_hex[TRIPI_SHA256_HEX];
        tripi_sha256_bytes_hex(blob, blen, sha_hex);
        uint32_t crc_val = tripi_mkkv_crc32(blob, blen);

        TriPiMkkvDigestPins good_pins;
        memset(&good_pins, 0, sizeof(good_pins));
        good_pins.has_expected_crc32  = true;
        good_pins.expected_crc32      = crc_val;
        good_pins.has_expected_sha256 = true;
        memcpy(good_pins.expected_sha256, sha_hex, 65u);

        TriPiMkkvDigestPins bad_crc_pins = good_pins;
        bad_crc_pins.expected_crc32 ^= 1u;

        TriPiMkkvDigestPins bad_sha_pins = good_pins;
        bad_sha_pins.expected_sha256[0] = (bad_sha_pins.expected_sha256[0] == 'a') ? 'b' : 'a';

        TriPiMkkvCache *cache = tripi_mkkv_cache_create(32u * 1024u * 1024u, 16u);
        assert(cache != NULL);
        {
            TriPiMkkvHydratedStats init_hst;
            tripi_mkkv_cache_hydrated_stats(cache, &init_hst);
            assert(init_hst.max_bytes == 512u * 1024u * 1024u);
            assert(init_hst.max_entries == 16u);
        }
        assert(tripi_mkkv_cache_put(cache, "tenant-A", "page1", blob, blen, 4u, false) == TRIPI_MKKV_CACHE_OK);

        /* Pin checks on compressed cache lookup */
        bool pin_mm = false;
        assert(tripi_mkkv_cache_get_ref_verified(cache, "tenant-A", "page1", &bad_crc_pins, &pin_mm, err, sizeof(err)) == NULL && pin_mm);
        pin_mm = false;
        assert(tripi_mkkv_cache_get_ref_verified(cache, "tenant-A", "page1", &bad_sha_pins, &pin_mm, err, sizeof(err)) == NULL && pin_mm);
        TriPiMkkvCacheEntry *ent = tripi_mkkv_cache_get_ref_verified(cache, "tenant-A", "page1", &good_pins, &pin_mm, err, sizeof(err));
        assert(ent != NULL && !pin_mm && ent->content_crc32 == crc_val && ent->numeric_validated);

        /* Hydrate at delta=0 (pos=0, origin=0) -> miss, then (pos=64, origin=64) -> HIT! */
        TriPiMkkvHydratedPage *hp0 = NULL, *hp_same = NULL;
        bool was_hit = false;
        assert(tripi_mkkv_cache_get_or_hydrate_blob(
                   cache, "tenant-A", blob, blen, 0, 0, 128, 1e6,
                   &good_pins, &hp0, &was_hit, err, sizeof(err)) == 0);
        assert(hp0 != NULL && !was_hit && hp0->delta_pos == 0);

        /* Second call with pos_offset == captured_token_origin == 64 has delta_pos == 0 -> CACHE HIT! */
        assert(tripi_mkkv_cache_get_or_hydrate_entry(
                   cache, ent, 64, 64, 128, 1e6,
                   &good_pins, &hp_same, &was_hit, err, sizeof(err)) == 0);
        assert(hp_same == hp0 && was_hit);

        /* Bad CRC32 or SHA-256 pin MUST fail closed even on a warm hydrated cache hit! */
        TriPiMkkvHydratedPage *hp_bad = NULL;
        assert(tripi_mkkv_cache_get_or_hydrate_entry(
                   cache, ent, 64, 64, 128, 1e6,
                   &bad_crc_pins, &hp_bad, &was_hit, err, sizeof(err)) != 0 && hp_bad == NULL);
        assert(tripi_mkkv_cache_get_or_hydrate_blob(
                   cache, "tenant-A", blob, blen, 64, 64, 128, 1e6,
                   &bad_sha_pins, &hp_bad, &was_hit, err, sizeof(err)) != 0 && hp_bad == NULL);

        /* Tenant isolation: tenant-B with identical blob & delta=0 MUST MISS tenant-A's entry! */
        TriPiMkkvHydratedPage *hp_b = NULL;
        assert(tripi_mkkv_cache_get_or_hydrate_blob(
                   cache, "tenant-B", blob, blen, 0, 0, 128, 1e6,
                   &good_pins, &hp_b, &was_hit, err, sizeof(err)) == 0);
        assert(hp_b != NULL && hp_b != hp0 && !was_hit);

        /* RoPE equivalence: (pos=100, origin=36) => delta=+64 matches (pos=64, origin=0) bit-for-bit! */
        TriPiMkkvHydratedPage *hp_p64_a = NULL, *hp_p64_b = NULL;
        assert(tripi_mkkv_cache_get_or_hydrate_blob(
                   cache, "tenant-A", blob, blen, 64, 0, 128, 1e6,
                   &good_pins, &hp_p64_a, &was_hit, err, sizeof(err)) == 0);
        assert(hp_p64_a != NULL && !was_hit && hp_p64_a->delta_pos == 64);
        assert(tripi_mkkv_cache_get_or_hydrate_blob(
                   cache, "tenant-A", blob, blen, 100, 36, 128, 1e6,
                   &good_pins, &hp_p64_b, &was_hit, err, sizeof(err)) == 0);
        assert(hp_p64_b == hp_p64_a && was_hit);
        assert(memcmp(hp_p64_a->layers[0].k_f16, hp0->layers[0].k_f16, hp0->layers[0].layer_bytes) != 0);

        /* Negative delta round-trip: re-encode delta=+64 hydrated FP16 -> hydrate at (pos=0, origin=64) => delta=-64 */
        {
            const uint16_t *rk[4], *rv[4];
            uint8_t rqs[4] = { 1u, 1u, 1u, 1u };
            for (int i = 0; i < 4; i++) {
                rk[i] = hp_p64_a->layers[i].k_f16;
                rv[i] = hp_p64_a->layers[i].v_f16;
            }
            uint8_t *rblob = NULL;
            size_t rlen = 0u;
            assert(tripi_mkkv_encode_v2_from_f16_layers(
                       TRIPI_MKKV_SCOPE_FA_5_11_17_23, rqs, 2u, 4u, rk, rv,
                       &rblob, &rlen, err, sizeof(err)) == 0);
            TriPiMkkvHydratedPage *hp_back = NULL;
            assert(tripi_mkkv_cache_get_or_hydrate_blob(
                       cache, "tenant-A", rblob, rlen, 0, 64, 128, 1e6,
                       NULL, &hp_back, &was_hit, err, sizeof(err)) == 0);
            assert(hp_back != NULL && hp_back->delta_pos == -64);
            size_t n_el = hp0->layers[0].layer_bytes / sizeof(uint16_t);
            for (size_t e = 0u; e < n_el; e++) {
                float orig = tripi_mkkv_f16_to_f32(hp0->layers[0].k_f16[e]);
                float rec  = tripi_mkkv_f16_to_f32(hp_back->layers[0].k_f16[e]);
                assert(fabsf(orig - rec) < 0.02f);
            }
            tripi_mkkv_cache_hydrated_release(cache, hp_back);
            free(rblob);
        }

        tripi_mkkv_cache_hydrated_release(cache, hp_same);
        tripi_mkkv_cache_hydrated_release(cache, hp_p64_b);
        tripi_mkkv_cache_hydrated_release(cache, hp_p64_a);
        tripi_mkkv_cache_hydrated_release(cache, hp_b);
        tripi_mkkv_cache_hydrated_release(cache, hp0);

        /* Bound & LRU eviction test */
        assert(tripi_mkkv_cache_set_hydrated_limits(cache, 32u * 1024u * 1024u, 2u) == 0);
        TriPiMkkvHydratedStats hst;
        tripi_mkkv_cache_hydrated_stats(cache, &hst);
        assert(hst.entries <= 2u && hst.evictions >= 1u && hst.hits >= 2u);

        /* Explicit invalidation on export/clear wipes hydrated entries */
        size_t inv_n = tripi_mkkv_cache_hydrated_clear(cache);
        assert(inv_n >= 1u);
        tripi_mkkv_cache_hydrated_stats(cache, &hst);
        assert(hst.entries == 0u && hst.bytes == 0u);

        /* Re-hydrate, then verify tripi_mkkv_cache_clear invalidates hydrated cache too */
        assert(tripi_mkkv_cache_get_or_hydrate_entry(
                   cache, ent, 0, 0, 128, 1e6,
                   &good_pins, &hp0, &was_hit, err, sizeof(err)) == 0 && !was_hit);
        tripi_mkkv_cache_hydrated_release(cache, hp0);
        tripi_mkkv_cache_release(cache, ent);
        (void)tripi_mkkv_cache_clear(cache);
        tripi_mkkv_cache_hydrated_stats(cache, &hst);
        assert(hst.entries == 0u && hst.active_refs == 0u);

        /* Deferred destroy while holding an active hydrated page ref (zero UAF/leak) */
        assert(tripi_mkkv_cache_get_or_hydrate_blob(
                   cache, "tenant-A", blob, blen, 0, 0, 128, 1e6,
                   &good_pins, &hp0, &was_hit, err, sizeof(err)) == 0);
        assert(tripi_mkkv_cache_active_refs(cache) == 1u);
        tripi_mkkv_cache_destroy(cache);
        tripi_mkkv_cache_hydrated_release(cache, hp0);
        free(blob);
    }

    printf("ok scope_id=8 (>24L 30L/60L/64L), captured_token_origin, CRC32/SHA-256 pins & hydrated FP16 cache\n");
}

static int write_file_all(const char *path, const uint8_t *data, size_t len) {
    int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (fd < 0) return -1;
    size_t off = 0u;
    while (off < len) {
        ssize_t nw = write(fd, data + off, len - off);
        if (nw <= 0) {
            close(fd);
            return -1;
        }
        off += (size_t)nw;
    }
    close(fd);
    return 0;
}

typedef struct {
    TriPiMkkvCache    *cache;
    const char        *base_dir;
    const char        *rel_path;
    TriPiMkkvDigestPins pins;
    int                iters;
} PathTsanArg;

static void *path_tsan_worker(void *arg) {
    PathTsanArg *a = (PathTsanArg *)arg;
    char err[256];
    for (int i = 0; i < a->iters; i++) {
        TriPiMkkvHydratedPage *hp = NULL;
        bool hit = false;
        TriPiMkkvPathLoadStats st;
        int rc = tripi_mkkv_cache_get_or_hydrate_path(
            a->cache, "tenant-A", a->base_dir, a->rel_path,
            0, 0, 128, 1e6, &a->pins, NULL, &hp, &hit, &st, err, sizeof(err));
        assert(rc == 0 && hp != NULL);
        tripi_mkkv_cache_hydrated_release(a->cache, hp);
        if ((i % 7) == 0) {
            (void)tripi_mkkv_cache_path_meta_wipe_tenant(a->cache, "tenant-B");
        }
    }
    return NULL;
}

static void test_mkkv_stat_verified_hydrated_first_fast_path(void) {
    char dir_tmpl[] = "/tmp/tripi_mkkv_statfp_XXXXXX";
    char *base_dir = mkdtemp(dir_tmpl);
    assert(base_dir != NULL);

    char page_path[512];
    char sym_path[512];
    (void)snprintf(page_path, sizeof(page_path), "%s/doc1.mkkv", base_dir);
    (void)snprintf(sym_path, sizeof(sym_path), "%s/sym_doc1.mkkv", base_dir);

    size_t blen = 0u;
    TriPiMkkvQuant fq[4] = {
        TRIPI_MKKV_QUANT_BF16, TRIPI_MKKV_QUANT_BF16,
        TRIPI_MKKV_QUANT_BF16, TRIPI_MKKV_QUANT_BF16
    };
    uint8_t *blob1 = build_fa4_v2_blob(4u, fq, &blen, false);
    assert(blob1 != NULL && blen > 0u);
    assert(write_file_all(page_path, blob1, blen) == 0);

    char sha1[TRIPI_SHA256_HEX];
    tripi_sha256_bytes_hex(blob1, blen, sha1);
    uint32_t crc1 = tripi_mkkv_crc32(blob1, blen);

    TriPiMkkvDigestPins good_pins;
    memset(&good_pins, 0, sizeof(good_pins));
    good_pins.has_expected_crc32  = true;
    good_pins.expected_crc32      = crc1;
    good_pins.has_expected_sha256 = true;
    memcpy(good_pins.expected_sha256, sha1, 65u);

    TriPiMkkvCache *cache = tripi_mkkv_cache_create(32u * 1024u * 1024u, 16u);
    assert(cache != NULL);
    TriPiMkkvHydratedStats hst;
    tripi_mkkv_cache_hydrated_stats(cache, &hst);
    assert(hst.path_meta_max_entries == TRIPI_MKKV_PATH_META_DEFAULT_MAX_ENTRIES);

    char err[256];
    TriPiMkkvHydratedPage *hp_cold = NULL;
    bool was_hit = false;
    TriPiMkkvPathLoadStats pst;

    /* Cold load reads disk once, hashes once, populates hydrated & path_meta caches. */
    assert(tripi_mkkv_cache_get_or_hydrate_path(
               cache, "tenant-A", base_dir, "doc1.mkkv",
               0, 0, 128, 1e6, &good_pins, NULL,
               &hp_cold, &was_hit, &pst, err, sizeof(err)) == 0);
    assert(hp_cold != NULL && !was_hit && pst.file_read_count == 1u && pst.hash_count == 1u);
    tripi_mkkv_cache_hydrated_stats(cache, &hst);
    assert(hst.path_meta_entries == 1u && hst.disk_reads == 1u && hst.stat_fast_path_hits == 0u);

    /* 1. Warm hydrated hit under default immutable_page_cache=false performs ZERO blob read
     *    and ZERO re-hash, returning exact same hydrated page! */
    TriPiMkkvHydratedPage *hp_warm = NULL;
    assert(tripi_mkkv_cache_get_or_hydrate_path(
               cache, "tenant-A", base_dir, "doc1.mkkv",
               0, 0, 128, 1e6, &good_pins, NULL,
               &hp_warm, &was_hit, &pst, err, sizeof(err)) == 0);
    assert(hp_warm == hp_cold && was_hit);
    assert(pst.path_meta_hit && pst.hydrated_fast_path_hit &&
           pst.file_read_count == 0u && pst.hash_count == 0u);
    tripi_mkkv_cache_hydrated_stats(cache, &hst);
    assert(hst.stat_fast_path_hits == 1u && hst.disk_reads == 1u);
    tripi_mkkv_cache_hydrated_release(cache, hp_warm);

    /* 2. Fail-closed digest-pin mismatch rejection on warm stat-verified hit! */
    TriPiMkkvDigestPins bad_sha = good_pins;
    bad_sha.expected_sha256[0] = (bad_sha.expected_sha256[0] == 'a') ? 'b' : 'a';
    TriPiMkkvHydratedPage *hp_bad = NULL;
    assert(tripi_mkkv_cache_get_or_hydrate_path(
               cache, "tenant-A", base_dir, "doc1.mkkv",
               0, 0, 128, 1e6, &bad_sha, NULL,
               &hp_bad, &was_hit, &pst, err, sizeof(err)) != 0);
    assert(hp_bad == NULL && pst.file_read_count == 0u);

    TriPiMkkvDigestPins bad_crc = good_pins;
    bad_crc.expected_crc32 ^= 1u;
    assert(tripi_mkkv_cache_get_or_hydrate_path(
               cache, "tenant-A", base_dir, "doc1.mkkv",
               0, 0, 128, 1e6, &bad_crc, NULL,
               &hp_bad, &was_hit, &pst, err, sizeof(err)) != 0);
    assert(hp_bad == NULL && pst.file_read_count == 0u);

    /* 2b. Zero-delta RoPE parameter & layer-geometry validation MUST fail closed on warm path cache hits too! */
    assert(tripi_mkkv_cache_get_or_hydrate_path(
               cache, "tenant-A", base_dir, "doc1.mkkv",
               0, 0, -1, 1e6, &good_pins, NULL,
               &hp_bad, &was_hit, &pst, err, sizeof(err)) != 0 && hp_bad == NULL);
    assert(tripi_mkkv_cache_get_or_hydrate_path(
               cache, "tenant-A", base_dir, "doc1.mkkv",
               0, 0, 128, NAN, &good_pins, NULL,
               &hp_bad, &was_hit, &pst, err, sizeof(err)) != 0 && hp_bad == NULL);
    assert(tripi_mkkv_cache_get_or_hydrate_path(
               cache, "tenant-A", base_dir, "doc1.mkkv",
               0, 0, 514, 1e6, &good_pins, NULL,
               &hp_bad, &was_hit, &pst, err, sizeof(err)) != 0 && hp_bad == NULL);

    /* 3. strict_disk_reverify=true (and env var) forces full re-read + re-hash! */
    TriPiMkkvPathLoadOpts strict_opts;
    memset(&strict_opts, 0, sizeof(strict_opts));
    strict_opts.strict_disk_reverify = true;
    TriPiMkkvHydratedPage *hp_strict = NULL;
    assert(tripi_mkkv_cache_get_or_hydrate_path(
               cache, "tenant-A", base_dir, "doc1.mkkv",
               0, 0, 128, 1e6, &good_pins, &strict_opts,
               &hp_strict, &was_hit, &pst, err, sizeof(err)) == 0);
    assert(hp_strict == hp_cold && pst.file_read_count == 1u && pst.hash_count == 1u);
    tripi_mkkv_cache_hydrated_release(cache, hp_strict);

    assert(setenv("TRIPI_MKKV_STRICT_DISK_REVERIFY", "1", 1) == 0);
    assert(tripi_mkkv_cache_get_or_hydrate_path(
               cache, "tenant-A", base_dir, "doc1.mkkv",
               0, 0, 128, 1e6, &good_pins, NULL,
               &hp_strict, &was_hit, &pst, err, sizeof(err)) == 0);
    assert(hp_strict == hp_cold && pst.file_read_count == 1u && pst.hash_count == 1u);
    tripi_mkkv_cache_hydrated_release(cache, hp_strict);
    assert(unsetenv("TRIPI_MKKV_STRICT_DISK_REVERIFY") == 0);

    /* 4. Symlink rejection (O_NOFOLLOW / AT_SYMLINK_NOFOLLOW)! */
    assert(symlink(page_path, sym_path) == 0);
    assert(tripi_mkkv_cache_get_or_hydrate_path(
               cache, "tenant-A", base_dir, "sym_doc1.mkkv",
               0, 0, 128, 1e6, &good_pins, NULL,
               &hp_bad, &was_hit, &pst, err, sizeof(err)) != 0);
    assert(hp_bad == NULL);
    (void)unlink(sym_path);

    /* Tenant isolation + wipe_tenant leaves tenant-A warm with 0 disk reads! */
    TriPiMkkvHydratedPage *hp_b = NULL;
    assert(tripi_mkkv_cache_get_or_hydrate_path(
               cache, "tenant-B", base_dir, "doc1.mkkv",
               0, 0, 128, 1e6, &good_pins, NULL,
               &hp_b, &was_hit, &pst, err, sizeof(err)) == 0);
    assert(hp_b != NULL && hp_b != hp_cold && !was_hit);
    tripi_mkkv_cache_hydrated_release(cache, hp_b);
    (void)tripi_mkkv_cache_wipe_tenant(cache, "tenant-B");
    assert(tripi_mkkv_cache_get_or_hydrate_path(
               cache, "tenant-A", base_dir, "doc1.mkkv",
               0, 0, 128, 1e6, &good_pins, NULL,
               &hp_warm, &was_hit, &pst, err, sizeof(err)) == 0);
    assert(hp_warm == hp_cold && pst.hydrated_fast_path_hit && pst.file_read_count == 0u);
    tripi_mkkv_cache_hydrated_release(cache, hp_warm);

    /* Concurrent TSan stress on warm stat-verified hits + sibling tenant invalidations. */
    {
        pthread_t th[4];
        PathTsanArg args[4];
        for (int t = 0; t < 4; t++) {
            args[t].cache    = cache;
            args[t].base_dir = base_dir;
            args[t].rel_path = "doc1.mkkv";
            args[t].pins     = good_pins;
            args[t].iters    = 32;
            assert(pthread_create(&th[t], NULL, path_tsan_worker, &args[t]) == 0);
        }
        for (int t = 0; t < 4; t++) {
            assert(pthread_join(th[t], NULL) == 0);
        }
    }

    /* 5. Same-size in-place O_WRONLY overwrite + utimensat() mtime restore -> ctime changes ->
     *    MUST evict stale path_meta, re-read disk, and detect corrupted bytes fail-closed! */
    struct stat st_orig;
    assert(stat(page_path, &st_orig) == 0);
    struct timespec slp = {0, 20 * 1000 * 1000L}; /* 20ms */
    (void)nanosleep(&slp, NULL);

    uint8_t *corrupt = (uint8_t *)malloc(blen);
    assert(corrupt != NULL);
    memcpy(corrupt, blob1, blen);
    corrupt[0] = 'X';
    corrupt[1] = 'X';
    corrupt[2] = 'X';
    corrupt[3] = 'X';
    int wfd = open(page_path, O_WRONLY);
    assert(wfd >= 0);
    size_t woff = 0u;
    while (woff < blen) {
        ssize_t nw = write(wfd, corrupt + woff, blen - woff);
        assert(nw > 0);
        woff += (size_t)nw;
    }
    close(wfd);
    free(corrupt);

    struct timespec orig_ts[2];
#if defined(__APPLE__)
    orig_ts[0] = st_orig.st_atimespec;
    orig_ts[1] = st_orig.st_mtimespec;
#else
    orig_ts[0] = st_orig.st_atim;
    orig_ts[1] = st_orig.st_mtim;
#endif
    assert(utimensat(AT_FDCWD, page_path, orig_ts, 0) == 0);

    struct stat st_after;
    assert(stat(page_path, &st_after) == 0);
    assert(st_after.st_ino == st_orig.st_ino && st_after.st_size == st_orig.st_size);
#if defined(__APPLE__)
    assert(st_after.st_mtimespec.tv_sec == st_orig.st_mtimespec.tv_sec &&
           st_after.st_mtimespec.tv_nsec == st_orig.st_mtimespec.tv_nsec);
    assert(st_after.st_ctimespec.tv_sec != st_orig.st_ctimespec.tv_sec ||
           st_after.st_ctimespec.tv_nsec != st_orig.st_ctimespec.tv_nsec);
#else
    assert(st_after.st_mtim.tv_sec == st_orig.st_mtim.tv_sec &&
           st_after.st_mtim.tv_nsec == st_orig.st_mtim.tv_nsec);
    assert(st_after.st_ctim.tv_sec != st_orig.st_ctim.tv_sec ||
           st_after.st_ctim.tv_nsec != st_orig.st_ctim.tv_nsec);
#endif

    tripi_mkkv_cache_hydrated_stats(cache, &hst);
    uint64_t stale_before = hst.stat_stale_evictions;
    assert(tripi_mkkv_cache_get_or_hydrate_path(
               cache, "tenant-A", base_dir, "doc1.mkkv",
               0, 0, 128, 1e6, &good_pins, NULL,
               &hp_bad, &was_hit, &pst, err, sizeof(err)) != 0);
    assert(hp_bad == NULL && pst.stale_eviction && pst.file_read_count == 1u);
    tripi_mkkv_cache_hydrated_stats(cache, &hst);
    assert(hst.stat_stale_evictions == stale_before + 1u);
    assert(hst.path_meta_entries == 0u);

    /* Without pins: corrupted magic still fails closed! */
    assert(tripi_mkkv_cache_get_or_hydrate_path(
               cache, "tenant-A", base_dir, "doc1.mkkv",
               0, 0, 128, 1e6, NULL, NULL,
               &hp_bad, &was_hit, &pst, err, sizeof(err)) != 0);
    assert(hp_bad == NULL);

    tripi_mkkv_cache_hydrated_release(cache, hp_cold);
    tripi_mkkv_cache_destroy(cache);
    free(blob1);
    (void)unlink(page_path);
    (void)rmdir(base_dir);
    printf("ok stat-verified hydrated-first path fast path (ASan+TSan)\n");
}

static uint32_t ref_crc32_ieee_bitwise(const uint8_t *p, size_t n) {
    uint32_t c = 0xFFFFFFFFu;
    for (size_t i = 0u; i < n; i++) {
        c ^= (uint32_t)p[i];
        for (int b = 0; b < 8; b++) {
            c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
        }
    }
    return c ^ 0xFFFFFFFFu;
}

static void test_crc32_unaligned_and_multi_kib_parity(void) {
    assert(tripi_mkkv_crc32(NULL, 0u) == 0u);
    assert(tripi_mkkv_crc32((const uint8_t *)"", 0u) == 0u);
    assert(tripi_mkkv_crc32((const uint8_t *)"123456789", 9u) == 0xCBF43926u);

    uint8_t buf[128];
    for (size_t i = 0u; i < sizeof(buf); i++) {
        buf[i] = (uint8_t)((i * 73u + 19u) ^ (i >> 2));
    }
    for (size_t off = 0u; off < 8u; off++) {
        for (size_t len = 0u; len <= 63u; len++) {
            uint32_t got = tripi_mkkv_crc32(buf + off, len);
            uint32_t ref = ref_crc32_ieee_bitwise(buf + off, len);
            assert(got == ref);
        }
    }

    const size_t big_n = 65537u;
    uint8_t *big = (uint8_t *)malloc(big_n + 8u);
    assert(big != NULL);
    for (size_t i = 0u; i < big_n + 8u; i++) {
        big[i] = (uint8_t)((i * 131u + 37u) ^ (i >> 5));
    }
    assert(tripi_mkkv_crc32(big + 3u, big_n) == ref_crc32_ieee_bitwise(big + 3u, big_n));
    free(big);
    printf("ok IEEE-802.3 CRC32 parity (NULL/empty + offsets 0..7 x len 0..63 + 64KiB unaligned)\n");
}

static uint8_t *read_file_all_test(const char *path, size_t *out_len) {
    *out_len = 0u;
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    long sz = ftell(f);
    if (sz < 0) { fclose(f); return NULL; }
    if (fseek(f, 0, SEEK_SET) != 0) { fclose(f); return NULL; }
    uint8_t *buf = (uint8_t *)malloc((size_t)sz + 1u);
    if (!buf) { fclose(f); return NULL; }
    if (sz > 0 && fread(buf, 1u, (size_t)sz, f) != (size_t)sz) {
        free(buf);
        fclose(f);
        return NULL;
    }
    fclose(f);
    *out_len = (size_t)sz;
    return buf;
}

static void sha256_update_f32_le(TriPiSha256 *ctx, const float *vals, size_t n) {
    uint8_t tmp[256];
    size_t i = 0u;
    while (i < n) {
        size_t chunk = n - i;
        if (chunk > 64u) chunk = 64u;
        for (size_t j = 0u; j < chunk; j++) {
            uint32_t u = 0u;
            memcpy(&u, &vals[i + j], sizeof(u));
            put_u32_le(tmp + j * 4u, u);
        }
        tripi_sha256_update(ctx, tmp, chunk * 4u);
        i += chunk;
    }
}

static void test_v120_fwht_swar_mla_and_conformance(void) {
    char err[256] = {0};

    /* 1. Zero-borrow SWAR int4_g32 unpack exhaustively verified across all 256 packed byte values. */
    {
        uint16_t lids[1] = { 0u };
        uint16_t hds[1]  = { 512u };
        uint8_t  qs[1]   = { 3u }; /* int4_g32 */
        uint16_t zeros[512] = {0};
        const uint16_t *sk[1] = { zeros };
        const uint16_t *sv[1] = { zeros };
        uint8_t *blob = NULL;
        size_t blen = 0u;
        assert(tripi_mkkv_encode_v2_generic_global_from_f16_layers(
                   lids, hds, 1u, qs, 1u, 1u, sk, sv, &blob, &blen, err, sizeof(err)) == 0);
        TriPiMkkvParsed mp;
        assert(tripi_mkkv_parse(blob, blen, &mp, err, sizeof(err)) == 0);
        uint8_t *kd = (uint8_t *)mp.layers[0].k_data;
        uint8_t *ks = (uint8_t *)mp.layers[0].k_scales_f16;
        for (size_t b = 0u; b < 256u; b++) kd[b] = (uint8_t)b;
        for (size_t g = 0u; g < 16u; g++) put_u16_le(ks + g * 2u, tripi_mkkv_f32_to_f16_bits(0.5f));
        float out_k[512], out_v[512];
        assert(tripi_mkkv_dequant_layer_to_f32(&mp, 0u, out_k, out_v, 512u, err, sizeof(err)) == 0);
        for (size_t b = 0u; b < 256u; b++) {
            int lo = (int)((b & 0x0Fu) >= 8u ? (int)(b & 0x0Fu) - 16 : (int)(b & 0x0Fu));
            int hi = (int)(((b >> 4) & 0x0Fu) >= 8u ? (int)((b >> 4) & 0x0Fu) - 16 : (int)((b >> 4) & 0x0Fu));
            assert(out_k[b * 2u]     == (float)lo * 0.5f);
            assert(out_k[b * 2u + 1] == (float)hi * 0.5f);
        }
        free(blob);
    }

    /* 2. Canonical Sylvester FWHT H_d and MLA block-FWHT (H_512 (+) I_64) invariants. */
    {
        static const size_t dims[] = { 32u, 64u, 128u, 256u, 512u, 1024u };
        float x[1024], y[1024], hx[1024], hy[1024], back[1024];
        for (size_t di = 0u; di < sizeof(dims) / sizeof(dims[0]); di++) {
            size_t d = dims[di];
            double dot_xy = 0.0, dot_h = 0.0;
            for (size_t i = 0u; i < d; i++) {
                x[i] = sinf((float)i * 0.173f) * 3.0f + ((i == 7u) ? 25.0f : 0.0f);
                y[i] = cosf((float)i * 0.211f) * 2.0f;
                dot_xy += (double)x[i] * (double)y[i];
            }
            assert(tripi_mkkv_fwht_f32_rows(x, 1u, d, hx) == 0);
            assert(tripi_mkkv_fwht_f32_rows(y, 1u, d, hy) == 0);
            for (size_t i = 0u; i < d; i++) dot_h += (double)hx[i] * (double)hy[i];
            assert(fabs(dot_xy - dot_h) < 1e-3);
            assert(tripi_mkkv_fwht_f32_rows(hx, 1u, d, back) == 0);
            for (size_t i = 0u; i < d; i++) assert(fabsf(back[i] - x[i]) < 1e-4f);
            /* In-place alias matches out-of-place bit-for-bit. */
            memcpy(back, x, d * sizeof(float));
            assert(tripi_mkkv_fwht_f32_rows(back, 1u, d, back) == 0);
            assert(memcmp(back, hx, d * sizeof(float)) == 0);
        }
        /* Reject non-power-of-2, too-small, partial overlap, and NaN atomically. */
        assert(tripi_mkkv_fwht_f32_rows(x, 1u, 16u, hx) != 0);
        assert(tripi_mkkv_fwht_f32_rows(x, 1u, 96u, hx) != 0);
        assert(tripi_mkkv_fwht_f32_rows(x, 1u, 64u, x + 1) != 0);
        float save0 = x[0];
        x[63] = NAN;
        assert(tripi_mkkv_fwht_f32_rows(x, 1u, 64u, x) != 0);
        assert(x[0] == save0);

        /* H_512 (+) I_64: [0..512) self-inverse, [512..576) preserved BIT-FOR-BIT (including -0.0f). */
        float mla_in[576], mla_rot[576], mla_back[576];
        for (size_t i = 0u; i < 576u; i++) {
            mla_in[i] = (i == 512u) ? -0.0f : (sinf((float)i * 0.071f) * 2.5f);
        }
        assert(tripi_mkkv_fwht_block512_f32_rows(mla_in, 1u, mla_rot) == 0);
        assert(memcmp(mla_rot + 512u, mla_in + 512u, 64u * sizeof(float)) == 0);
        assert(tripi_mkkv_fwht_block512_f32_rows(mla_rot, 1u, mla_back) == 0);
        for (size_t i = 0u; i < 512u; i++) assert(fabsf(mla_back[i] - mla_in[i]) < 1e-4f);
        assert(memcmp(mla_back + 512u, mla_in + 512u, 64u * sizeof(float)) == 0);
    }

    /* 3. v1.2.0 layer_quant_id 4..=5 (FA4 + generic_global) encode/parse/validate/dequant+RoPE round-trip. */
    {
        const uint32_t n_tok = 4u;
        const uint16_t nkv = 2u, hd = 512u;
        const size_t n_el = (size_t)n_tok * nkv * hd;
        uint16_t *ks[4], *vs[4];
        for (int li = 0; li < 4; li++) {
            ks[li] = (uint16_t *)calloc(n_el, sizeof(uint16_t));
            vs[li] = (uint16_t *)calloc(n_el, sizeof(uint16_t));
            assert(ks[li] && vs[li]);
            for (size_t e = 0u; e < n_el; e++) {
                float fk = sinf((float)(e + (size_t)li * 19u) * 0.031f) * 1.5f;
                float fv = cosf((float)(e + (size_t)li * 23u) * 0.027f) * 1.5f;
                if ((e % hd) == 13u) fv *= 8.0f; /* heavy-tailed V channel outlier */
                ks[li][e] = tripi_mkkv_f32_to_f16_bits(fk);
                vs[li][e] = tripi_mkkv_f32_to_f16_bits(fv);
            }
        }
        const uint8_t lqs[4] = { 4u, 5u, 4u, 2u }; /* k8_v4_fwht, k4_v4_fwht, k8_v4_fwht, int8_g32 */
        const uint16_t *kc[4] = { ks[0], ks[1], ks[2], ks[3] };
        const uint16_t *vc[4] = { vs[0], vs[1], vs[2], vs[3] };
        uint8_t *blob = NULL;
        size_t blen = 0u;
        assert(tripi_mkkv_encode_v2_from_f16_layers(
                   TRIPI_MKKV_SCOPE_FA_5_11_17_23, lqs, nkv, n_tok, kc, vc,
                   &blob, &blen, err, sizeof(err)) == 0);
        TriPiMkkvParsed mp;
        assert(tripi_mkkv_parse(blob, blen, &mp, err, sizeof(err)) == 0);
        assert(tripi_mkkv_validate_numeric(&mp, err, sizeof(err)) == 0);
        assert(tripi_mkkv_validate_numeric_at_delta(&mp, 64, 0, 128, 1e6, err, sizeof(err)) == 0);
        assert(mp.layers[0].quant == TRIPI_MKKV_QUANT_K_INT8_V_INT4_G32_FWHT);
        assert(mp.layers[0].k_len == n_el && mp.layers[0].v_len == n_el / 2u);
        assert(mp.layers[1].quant == TRIPI_MKKV_QUANT_K_INT4_V_INT4_G32_FWHT);
        assert(mp.layers[1].k_len == n_el / 2u && mp.layers[1].v_len == n_el / 2u);

        TriPiMkkvPageSummary sum;
        tripi_mkkv_summarize_parsed(&mp, &sum);
        assert(sum.quant_mask == (uint8_t)(TRIPI_MKKV_QUANT_MASK_K_INT8_V_INT4_G32_FWHT |
                                           TRIPI_MKKV_QUANT_MASK_K_INT4_V_INT4_G32_FWHT |
                                           TRIPI_MKKV_QUANT_MASK_INT8_G32));
        assert(strcmp(tripi_mkkv_quant_name(TRIPI_MKKV_QUANT_K_INT8_V_INT4_G32_FWHT), "k_int8_v_int4_g32_fwht") == 0);
        assert(strcmp(tripi_mkkv_quant_name(TRIPI_MKKV_QUANT_K_INT4_V_INT4_G32_FWHT), "k_int4_v_int4_g32_fwht") == 0);

        uint16_t *kr = (uint16_t *)calloc(n_el, sizeof(uint16_t));
        uint16_t *vr = (uint16_t *)calloc(n_el, sizeof(uint16_t));
        assert(kr && vr);
        for (int li = 0; li < 4; li++) {
            assert(tripi_mkkv_dequant_layer_to_f16(&mp.layers[li], n_tok, nkv, kr, vr,
                                                   (int32_t)n_tok, 0, 64, 128, 1e6,
                                                   err, sizeof(err)) == 0);
        }
        /* Reject MLA quant IDs 6/7 on non-MLA scope. */
        const uint8_t bad_lqs[4] = { 6u, 6u, 6u, 6u };
        uint8_t *bad_b = NULL;
        size_t bad_l = 0u;
        assert(tripi_mkkv_encode_v2_from_f16_layers(
                   TRIPI_MKKV_SCOPE_FA_5_11_17_23, bad_lqs, nkv, n_tok, kc, vc,
                   &bad_b, &bad_l, err, sizeof(err)) != 0);

        free(kr); free(vr); free(blob);
        for (int li = 0; li < 4; li++) { free(ks[li]); free(vs[li]); }
    }

    /* 4. v1.2.0 scope_id=9 (generic_mla) + layer_quant_id 6/7 encode, parse, validate, dequant, hydrate & negatives. */
    {
        const uint16_t lids[2] = { 0u, 1u };
        const uint16_t hds[2]  = { 512u, 576u };
        const uint8_t  lqs[2]  = { 6u, 7u }; /* mla_int4_g32_fwht, mla_int4_g32_fwht_b512 */
        const uint32_t n_tok   = 4u;
        uint16_t *k0 = (uint16_t *)calloc(n_tok * 512u, sizeof(uint16_t));
        uint16_t *k1 = (uint16_t *)calloc(n_tok * 576u, sizeof(uint16_t));
        assert(k0 && k1);
        for (size_t i = 0u; i < n_tok * 512u; i++) k0[i] = tripi_mkkv_f32_to_f16_bits(sinf((float)i * 0.043f) * 2.0f);
        for (size_t i = 0u; i < n_tok * 576u; i++) k1[i] = tripi_mkkv_f32_to_f16_bits(cosf((float)i * 0.037f) * 2.0f);
        const uint16_t *sk[2] = { k0, k1 };

        uint8_t *blob = NULL;
        size_t blen = 0u;
        assert(tripi_mkkv_encode_v2_generic_mla_from_f16_layers(
                   lids, hds, 2u, lqs, 1u, n_tok, sk, &blob, &blen, err, sizeof(err)) == 0);
        TriPiMkkvParsed mp;
        assert(tripi_mkkv_parse(blob, blen, &mp, err, sizeof(err)) == 0);
        assert(mp.scope_id == TRIPI_MKKV_SCOPE_GENERIC_MLA);
        assert(!tripi_mkkv_scope_has_local(mp.scope_id));
        assert(strcmp(tripi_mkkv_scope_name(mp.scope_id), "generic_mla") == 0);
        assert(strcmp(tripi_mkkv_quant_name(TRIPI_MKKV_QUANT_MLA_INT4_G32_FWHT), "mla_int4_g32_fwht") == 0);
        assert(strcmp(tripi_mkkv_quant_name(TRIPI_MKKV_QUANT_MLA_INT4_G32_FWHT_B512), "mla_int4_g32_fwht_b512") == 0);
        assert(mp.layers[0].v_data == NULL && mp.layers[0].v_len == 0u && mp.layers[0].v_scales_len == 0u);
        assert(mp.layers[1].v_data == NULL && mp.layers[1].v_len == 0u && mp.layers[1].v_scales_len == 0u);
        assert(tripi_mkkv_validate_numeric(&mp, err, sizeof(err)) == 0);
        assert(tripi_mkkv_validate_numeric_at_delta(&mp, 16, 0, 128, 1e6, err, sizeof(err)) != 0);

        /* Dequant F32 & F16 require NULL V plane on MLA; non-NULL V must fail closed. */
        float fk[4u * 576u], fv_dummy[4u * 576u];
        assert(tripi_mkkv_dequant_layer_to_f32(&mp, 0u, fk, fv_dummy, 4u * 512u, err, sizeof(err)) != 0);
        assert(tripi_mkkv_dequant_layer_to_f32(&mp, 0u, fk, NULL, 4u * 512u, err, sizeof(err)) == 0);
        assert(tripi_mkkv_dequant_layer_to_f32(&mp, 1u, fk, NULL, 4u * 576u, err, sizeof(err)) == 0);

        uint16_t hk[4u * 576u], hk_rot[4u * 576u], hv_dummy[4u * 576u];
        assert(tripi_mkkv_dequant_layer_to_f16(&mp.layers[1], n_tok, 1u, hk, hv_dummy, (int32_t)n_tok, 0, 0, 0, 1e6, err, sizeof(err)) != 0);
        assert(tripi_mkkv_dequant_layer_to_f16(&mp.layers[1], n_tok, 1u, hk, NULL, (int32_t)n_tok, 0, 0, 0, 1e6, err, sizeof(err)) == 0);
        /* v1.2.0 MLA k_pe-only RoPE rebasing: rope_dim=128 rejected on b512 (must be 64);
         * rope_dim=64 succeeds, preserves c_kv [0..512) bit-for-bit, and rotates k_pe [512..576). */
        assert(tripi_mkkv_dequant_layer_to_f16(&mp.layers[1], n_tok, 1u, hk_rot, NULL, (int32_t)n_tok, 0, 16, 128, 1e6, err, sizeof(err)) != 0);
        assert(tripi_mkkv_dequant_layer_to_f16(&mp.layers[1], n_tok, 1u, hk_rot, NULL, (int32_t)n_tok, 0, 16, 64, 1e6, err, sizeof(err)) == 0);
        int kpe_changed = 0;
        for (uint32_t ti = 0u; ti < n_tok; ti++) {
            for (size_t d = 0u; d < 512u; d++) {
                assert(hk_rot[ti * 576u + d] == hk[ti * 576u + d]);
            }
            for (size_t d = 512u; d < 576u; d++) {
                if (hk_rot[ti * 576u + d] != hk[ti * 576u + d]) kpe_changed = 1;
            }
        }
        assert(kpe_changed == 1);

        /* Hydrated cache 1-plane MLA support. */
        TriPiMkkvCache *mc = tripi_mkkv_cache_create(4u * 1024u * 1024u, 8u);
        assert(mc != NULL);
        assert(tripi_mkkv_cache_put(mc, "t-mla", "mla_page", blob, blen, n_tok, false) == TRIPI_MKKV_CACHE_OK);
        TriPiMkkvHydratedPage *hp = NULL;
        bool was_hit = false;
        assert(tripi_mkkv_cache_get_or_hydrate_blob(
                   mc, "t-mla", blob, blen, 0, 0, 0, 1e6, NULL, &hp, &was_hit, err, sizeof(err)) == 0);
        assert(hp != NULL && !was_hit && hp->scope_id == TRIPI_MKKV_SCOPE_GENERIC_MLA);
        assert(hp->layers[0].k_f16 != NULL && hp->layers[0].v_f16 == NULL);
        assert(hp->layers[1].k_f16 != NULL && hp->layers[1].v_f16 == NULL);
        tripi_mkkv_cache_hydrated_release(mc, hp);
        tripi_mkkv_cache_destroy(mc);

        /* Post-FWHT FP16 overflow detection: scale=2048.0 (0x6800) fits pre-FWHT (8*2048=16384 < 65504)
         * but constant -8 across 512 elements yields -16384 * sqrt(512) = -370727 -> overflows FP16! */
        {
            uint8_t *ov_blob = (uint8_t *)malloc(blen);
            assert(ov_blob != NULL);
            memcpy(ov_blob, blob, blen);
            TriPiMkkvParsed omp;
            assert(tripi_mkkv_parse(ov_blob, blen, &omp, err, sizeof(err)) == 0);
            memset((uint8_t *)omp.layers[0].k_data, 0x88u, omp.layers[0].k_len); /* all -8 nibbles */
            for (size_t g = 0u; g < omp.layers[0].k_scales_len / 2u; g++) {
                put_u16_le((uint8_t *)omp.layers[0].k_scales_f16 + g * 2u, 0x6800u); /* 2048.0 */
            }
            assert(tripi_mkkv_validate_numeric(&omp, err, sizeof(err)) != 0);
            free(ov_blob);
        }

        /* Reject bad quant/head_dim combos on generic_mla. */
        uint8_t *bad_b = NULL;
        size_t bad_l = 0u;
        const uint8_t bad_q4[2] = { 4u, 4u };
        const uint8_t bad_q8[2] = { 8u, 8u };
        const uint16_t bad_hd96[2] = { 96u, 576u };
        const uint16_t bad_hd512[2] = { 512u, 512u };
        assert(tripi_mkkv_encode_v2_generic_mla_from_f16_layers(lids, hds, 2u, bad_q4, 1u, n_tok, sk, &bad_b, &bad_l, err, sizeof(err)) != 0);
        assert(tripi_mkkv_encode_v2_generic_mla_from_f16_layers(lids, hds, 2u, bad_q8, 1u, n_tok, sk, &bad_b, &bad_l, err, sizeof(err)) != 0);
        assert(tripi_mkkv_encode_v2_generic_mla_from_f16_layers(lids, bad_hd96, 2u, lqs, 1u, n_tok, sk, &bad_b, &bad_l, err, sizeof(err)) != 0);
        assert(tripi_mkkv_encode_v2_generic_mla_from_f16_layers(lids, bad_hd512, 2u, lqs, 1u, n_tok, sk, &bad_b, &bad_l, err, sizeof(err)) != 0);

        free(blob);
        free(k0);
        free(k1);
    }

    /* 4b. Atomic DMA target ring_bytes capacity enforcement (MLA + 2-plane + offset-pushed). */
    {
        /* MLA (scope_id=9, quant=6): 1 token * 1 head * 32 hd = 64 bytes required; reject ring_bytes=62. */
        uint16_t k_src[32];
        for (size_t i = 0u; i < 32u; i++) k_src[i] = tripi_mkkv_f32_to_f16_bits((float)((int)i - 16) * 0.125f);
        const uint16_t *sk[1] = { k_src };
        const uint16_t lid[1] = { 1u };
        const uint16_t hd[1]  = { 32u };
        const uint8_t  lq[1]  = { 6u };
        uint8_t *blob = NULL;
        size_t blen = 0u;
        assert(tripi_mkkv_encode_v2_generic_mla_from_f16_layers(
                   lid, hd, 1u, lq, 1u, 1u, sk, &blob, &blen, err, sizeof(err)) == 0);
        TriPiMkkvParsed mp;
        assert(tripi_mkkv_parse(blob, blen, &mp, err, sizeof(err)) == 0);
        uint16_t dst_k[64];
        memset(dst_k, 0xAB, sizeof(dst_k));
        TriPiMkkvLayerDmaTarget tg_small = { dst_k, NULL, 1, 62u };
        assert(tripi_mkkv_dequant_layers_to_f16_atomic(
                   &mp, &tg_small, 0, 0, 0, 1e6, NULL, err, sizeof(err)) != 0);
        for (size_t i = 0u; i < 64u; i++) assert(dst_k[i] == 0xABABu);
        TriPiMkkvLayerDmaTarget tg_exact = { dst_k, NULL, 1, 64u };
        assert(tripi_mkkv_dequant_layers_to_f16_atomic(
                   &mp, &tg_exact, 0, 0, 0, 1e6, NULL, err, sizeof(err)) == 0);
        assert(dst_k[32] == 0xABABu);
        free(blob);

        /* 2-plane (scope_id=8, quant=4): 64 bytes required at offset 0, 128 bytes at offset 1. */
        uint16_t v_src[32];
        for (size_t i = 0u; i < 32u; i++) v_src[i] = tripi_mkkv_f32_to_f16_bits((float)((int)i - 10) * 0.25f);
        const uint16_t *sv[1] = { v_src };
        const uint8_t  lq4[1] = { 4u };
        blob = NULL;
        blen = 0u;
        assert(tripi_mkkv_encode_v2_generic_global_from_f16_layers(
                   lid, hd, 1u, lq4, 1u, 1u, sk, sv, &blob, &blen, err, sizeof(err)) == 0);
        assert(tripi_mkkv_parse(blob, blen, &mp, err, sizeof(err)) == 0);
        uint16_t dst_v[64];
        memset(dst_k, 0xCD, sizeof(dst_k));
        memset(dst_v, 0xEF, sizeof(dst_v));
        TriPiMkkvLayerDmaTarget tg2_small = { dst_k, dst_v, 2, 62u };
        assert(tripi_mkkv_dequant_layers_to_f16_atomic(
                   &mp, &tg2_small, 0, 0, 16, 1e6, NULL, err, sizeof(err)) != 0);
        for (size_t i = 0u; i < 64u; i++) assert(dst_k[i] == 0xCDCDu && dst_v[i] == 0xEFEFu);
        /* Offset=1 requires 128 bytes; ring_bytes=64 must fail without touching dst_k or dst_v. */
        TriPiMkkvLayerDmaTarget tg2_off_small = { dst_k, dst_v, 2, 64u };
        assert(tripi_mkkv_dequant_layers_to_f16_atomic(
                   &mp, &tg2_off_small, 1, 0, 16, 1e6, NULL, err, sizeof(err)) != 0);
        for (size_t i = 0u; i < 64u; i++) assert(dst_k[i] == 0xCDCDu && dst_v[i] == 0xEFEFu);
        /* Exact 128 bytes at offset=1 succeeds and leaves tail untouched. */
        TriPiMkkvLayerDmaTarget tg2_off_ok = { dst_k, dst_v, 2, 128u };
        assert(tripi_mkkv_dequant_layers_to_f16_atomic(
                   &mp, &tg2_off_ok, 1, 0, 16, 1e6, NULL, err, sizeof(err)) == 0);
        free(blob);
    }

    /* 4c. Valid FWHT head_dim > 1024 (head_dim=2048 dynamic scratch path for MLA & 2-plane). */
    {
        const uint16_t hd2048 = 2048u;
        const uint32_t n_tok = 2u;
        uint16_t *k_hi = (uint16_t *)malloc((size_t)n_tok * hd2048 * sizeof(uint16_t));
        uint16_t *v_hi = (uint16_t *)malloc((size_t)n_tok * hd2048 * sizeof(uint16_t));
        assert(k_hi != NULL && v_hi != NULL);
        for (size_t i = 0u; i < (size_t)n_tok * hd2048; i++) {
            k_hi[i] = tripi_mkkv_f32_to_f16_bits(sinf((float)i * 0.017f) * 1.5f);
            v_hi[i] = tripi_mkkv_f32_to_f16_bits(cosf((float)i * 0.023f) * 1.25f);
        }
        /* scope_id=9, layer_quant_id=6, head_dim=2048 */
        const uint16_t lid[1] = { 0u };
        const uint16_t hds[1] = { hd2048 };
        const uint8_t  lq6[1] = { 6u };
        const uint16_t *sk[1] = { k_hi };
        uint8_t *blob = NULL;
        size_t blen = 0u;
        assert(tripi_mkkv_encode_v2_generic_mla_from_f16_layers(
                   lid, hds, 1u, lq6, 1u, n_tok, sk, &blob, &blen, err, sizeof(err)) == 0);
        TriPiMkkvParsed mp;
        assert(tripi_mkkv_parse(blob, blen, &mp, err, sizeof(err)) == 0);
        assert(tripi_mkkv_validate_numeric(&mp, err, sizeof(err)) == 0);
        float *kf = (float *)malloc((size_t)n_tok * hd2048 * sizeof(float));
        uint16_t *dk = (uint16_t *)calloc((size_t)n_tok * hd2048, sizeof(uint16_t));
        assert(kf != NULL && dk != NULL);
        assert(tripi_mkkv_dequant_layer_to_f32(&mp, 0u, kf, NULL, (size_t)n_tok * hd2048, err, sizeof(err)) == 0);
        TriPiMkkvLayerDmaTarget tg_mla = { dk, NULL, (int32_t)n_tok, (size_t)n_tok * hd2048 * sizeof(uint16_t) };
        assert(tripi_mkkv_dequant_layers_to_f16_atomic(&mp, &tg_mla, 0, 0, 0, 1e6, NULL, err, sizeof(err)) == 0);
        for (size_t i = 0u; i < (size_t)n_tok * hd2048; i++) {
            assert(fabsf(tripi_mkkv_f16_to_f32(dk[i]) - kf[i]) < 0.02f);
        }
        free(blob);

        /* scope_id=8, layer_quant_id=4, head_dim=2048 with delta_pos=16 & rope_dim=1280 (>1024 trig scratch!) */
        const uint8_t lq4[1] = { 4u };
        const uint16_t *sv[1] = { v_hi };
        blob = NULL;
        blen = 0u;
        assert(tripi_mkkv_encode_v2_generic_global_from_f16_layers(
                   lid, hds, 1u, lq4, 1u, n_tok, sk, sv, &blob, &blen, err, sizeof(err)) == 0);
        assert(tripi_mkkv_parse(blob, blen, &mp, err, sizeof(err)) == 0);
        assert(tripi_mkkv_validate_numeric_at_delta(&mp, 16, 0, 1280, 1e6, err, sizeof(err)) == 0);
        uint16_t *dv = (uint16_t *)calloc((size_t)n_tok * hd2048, sizeof(uint16_t));
        uint16_t *dk2 = (uint16_t *)calloc((size_t)(16u + n_tok) * hd2048, sizeof(uint16_t));
        uint16_t *dv2 = (uint16_t *)calloc((size_t)(16u + n_tok) * hd2048, sizeof(uint16_t));
        assert(dv != NULL && dk2 != NULL && dv2 != NULL);
        TriPiMkkvLayerDmaTarget tg_2p = { dk2, dv2, (int32_t)(16u + n_tok),
                                          (size_t)(16u + n_tok) * hd2048 * sizeof(uint16_t) };
        assert(tripi_mkkv_dequant_layers_to_f16_atomic(&mp, &tg_2p, 16, 0, 1280, 1e6, NULL, err, sizeof(err)) == 0);
        assert(tripi_mkkv_rebase_proportional_rope_f32(kf, n_tok, (int)hd2048, 1280, 1e6, 16) == 0);
        free(dv2);
        free(dk2);
        free(dv);
        free(dk);
        free(kf);
        free(blob);
        free(v_hi);
        free(k_hi);
    }

    /* 4d. Wide generic non-FWHT geometries (>32768) & consistent RoPE parameter validation. */
    {
        /* BF16 head_dim=32769 (odd > 32768) and head_dim=65535 (max u16) + INT8_G32 head_dim=32800 */
        const uint16_t wide_hds[3] = { 32769u, 65535u, 32800u };
        const uint8_t  wide_qs[3]  = { 1u, 1u, 2u };
        for (size_t wi = 0u; wi < 3u; wi++) {
            uint16_t hd = wide_hds[wi];
            uint16_t *ka = (uint16_t *)calloc((size_t)hd, sizeof(uint16_t));
            uint16_t *va = (uint16_t *)calloc((size_t)hd, sizeof(uint16_t));
            assert(ka != NULL && va != NULL);
            ka[0] = tripi_mkkv_f32_to_f16_bits(1.5f);
            va[0] = tripi_mkkv_f32_to_f16_bits(-0.75f);
            ka[hd - 1u] = tripi_mkkv_f32_to_f16_bits(-2.0f);
            va[hd - 1u] = tripi_mkkv_f32_to_f16_bits(3.25f);
            const uint16_t *sk[1] = { ka };
            const uint16_t *sv[1] = { va };
            const uint16_t lid[1] = { 0u };
            uint8_t *blob = NULL;
            size_t blen = 0u;
            assert(tripi_mkkv_encode_v2_generic_global_from_f16_layers(
                       lid, &hd, 1u, &wide_qs[wi], 1u, 1u, sk, sv, &blob, &blen, err, sizeof(err)) == 0);
            TriPiMkkvParsed mp;
            assert(tripi_mkkv_parse(blob, blen, &mp, err, sizeof(err)) == 0);
            assert(tripi_mkkv_validate_numeric(&mp, err, sizeof(err)) == 0);
            /* NoPE (rope_dim=0, delta_pos=0) preserves odd-width BF16 wire support. */
            assert(tripi_mkkv_validate_numeric_at_delta(&mp, 0, 0, 0, 1e6, err, sizeof(err)) == 0);
            float *kf = (float *)malloc((size_t)hd * sizeof(float));
            float *vf = (float *)malloc((size_t)hd * sizeof(float));
            uint16_t *dk = (uint16_t *)calloc((size_t)hd, sizeof(uint16_t));
            uint16_t *dv = (uint16_t *)calloc((size_t)hd, sizeof(uint16_t));
            assert(kf != NULL && vf != NULL && dk != NULL && dv != NULL);
            assert(tripi_mkkv_dequant_layer_to_f32(&mp, 0u, kf, vf, (size_t)hd, err, sizeof(err)) == 0);
            assert(fabsf(kf[0] - 1.5f) < 0.05f && fabsf(vf[hd - 1u] - 3.25f) < 0.05f);
            assert(tripi_mkkv_dequant_layer_to_f16(&mp.layers[0], 1u, 1u, dk, dv, 1, 0, 0, 0, 1e6, err, sizeof(err)) == 0);
            assert(fabsf(tripi_mkkv_f16_to_f32(dk[hd - 1u]) - (-2.0f)) < 0.05f);
            free(dv); free(dk); free(vf); free(kf); free(blob); free(va); free(ka);
        }

        /* Consistent RoPE parameter validation across standalone helper, numeric validator & FP16 dequantizer. */
        uint16_t ka33[33] = { 0 }, va33[33] = { 0 }, dk33[33] = { 0 }, dv33[33] = { 0 };
        float f33[33] = { 0 };
        const uint16_t *sk33[1] = { ka33 }, *sv33[1] = { va33 };
        const uint16_t lid33[1] = { 0u }, hd33[1] = { 33u };
        const uint8_t  qbf16[1] = { 1u };
        uint8_t *blob33 = NULL;
        size_t blen33 = 0u;
        assert(tripi_mkkv_encode_v2_generic_global_from_f16_layers(
                   lid33, hd33, 1u, qbf16, 1u, 1u, sk33, sv33, &blob33, &blen33, err, sizeof(err)) == 0);
        TriPiMkkvParsed mp33;
        assert(tripi_mkkv_parse(blob33, blen33, &mp33, err, sizeof(err)) == 0);
        /* Odd head_dim=33 with rope_dim=2: ALL THREE reject! */
        assert(tripi_mkkv_rebase_proportional_rope_f32(f33, 1u, 33, 2, 1e6, 1) != 0);
        assert(tripi_mkkv_validate_numeric_at_delta(&mp33, 1, 0, 2, 1e6, err, sizeof(err)) != 0);
        assert(tripi_mkkv_dequant_layer_to_f16(&mp33.layers[0], 1u, 1u, dk33, dv33, 1, 0, 1, 2, 1e6, err, sizeof(err)) != 0);
        /* Odd head_dim=33 with rope_dim=0, delta_pos=0: wire validate/dequant accept, standalone RoPE helper rejects. */
        assert(tripi_mkkv_rebase_proportional_rope_f32(f33, 1u, 33, 0, 1e6, 0) != 0);
        assert(tripi_mkkv_validate_numeric_at_delta(&mp33, 0, 0, 0, 1e6, err, sizeof(err)) == 0);
        assert(tripi_mkkv_dequant_layer_to_f16(&mp33.layers[0], 1u, 1u, dk33, dv33, 1, 0, 0, 0, 1e6, err, sizeof(err)) == 0);
        /* Invalid rope_dim=-1 / rope_base=NAN at delta_pos=0: ALL THREE reject! */
        assert(tripi_mkkv_rebase_proportional_rope_f32(f33, 1u, 32, -1, NAN, 0) != 0);
        assert(tripi_mkkv_validate_numeric_at_delta(&mp33, 0, 0, -1, NAN, err, sizeof(err)) != 0);
        assert(tripi_mkkv_dequant_layer_to_f16(&mp33.layers[0], 1u, 1u, dk33, dv33, 1, 0, 0, -1, NAN, err, sizeof(err)) != 0);
        /* Overflow guard on n_vecs * head_dim * sizeof(float) in standalone RoPE helper. */
        assert(tripi_mkkv_rebase_proportional_rope_f32(f33, SIZE_MAX / 4u, 8, 4, 1e6, 0) != 0);
        /* Hydrated cache MUST enforce zero-delta RoPE validation on BOTH cold and warm lookups! */
        {
            TriPiMkkvCache *rc = tripi_mkkv_cache_create(4u * 1024u * 1024u, 8u);
            assert(rc != NULL);
            TriPiMkkvHydratedPage *hp_ok = NULL, *hp_bad = NULL;
            bool was_hit = false;
            /* Cold rejects invalid rope_dim / rope_base / odd-hd rope_dim=2 */
            assert(tripi_mkkv_cache_get_or_hydrate_blob(
                       rc, "t-rope", blob33, blen33, 0, 0, -1, 1e6, NULL, &hp_bad, &was_hit, err, sizeof(err)) != 0 && !hp_bad);
            assert(tripi_mkkv_cache_get_or_hydrate_blob(
                       rc, "t-rope", blob33, blen33, 0, 0, 0, NAN, NULL, &hp_bad, &was_hit, err, sizeof(err)) != 0 && !hp_bad);
            assert(tripi_mkkv_cache_get_or_hydrate_blob(
                       rc, "t-rope", blob33, blen33, 0, 0, 2, 1e6, NULL, &hp_bad, &was_hit, err, sizeof(err)) != 0 && !hp_bad);
            /* Valid cold hydrate (rope_dim=0, rope_base=1e6) populates warm cache */
            assert(tripi_mkkv_cache_get_or_hydrate_blob(
                       rc, "t-rope", blob33, blen33, 0, 0, 0, 1e6, NULL, &hp_ok, &was_hit, err, sizeof(err)) == 0 && hp_ok && !was_hit);
            /* Warm cache MUST ALSO reject rope_dim=-1, rope_base=NAN, odd-hd rope_dim=2, and rope_dim > head_dim! */
            assert(tripi_mkkv_cache_get_or_hydrate_blob(
                       rc, "t-rope", blob33, blen33, 0, 0, -1, 1e6, NULL, &hp_bad, &was_hit, err, sizeof(err)) != 0 && !hp_bad);
            assert(tripi_mkkv_cache_get_or_hydrate_blob(
                       rc, "t-rope", blob33, blen33, 0, 0, 0, NAN, NULL, &hp_bad, &was_hit, err, sizeof(err)) != 0 && !hp_bad);
            assert(tripi_mkkv_cache_get_or_hydrate_blob(
                       rc, "t-rope", blob33, blen33, 0, 0, 2, 1e6, NULL, &hp_bad, &was_hit, err, sizeof(err)) != 0 && !hp_bad);
            assert(tripi_mkkv_cache_get_or_hydrate_blob(
                       rc, "t-rope", blob33, blen33, 0, 0, 64, 1e6, NULL, &hp_bad, &was_hit, err, sizeof(err)) != 0 && !hp_bad);
            /* Valid warm hit still succeeds */
            TriPiMkkvHydratedPage *hp_warm = NULL;
            assert(tripi_mkkv_cache_get_or_hydrate_blob(
                       rc, "t-rope", blob33, blen33, 0, 0, 0, 1e6, NULL, &hp_warm, &was_hit, err, sizeof(err)) == 0 &&
                   hp_warm == hp_ok && was_hit);
            tripi_mkkv_cache_hydrated_release(rc, hp_warm);
            tripi_mkkv_cache_hydrated_release(rc, hp_ok);
            tripi_mkkv_cache_destroy(rc);
        }
        free(blob33);
    }

    /* 5. Official MongrelKV v1.2.0 MKKV conformance binary parity (9 positive + 20 negative) when fixture dir is present. */
    {
        const char *cdir = getenv("MONGRELKV_CONFORMANCE_DIR");
        bool explicit_dir = (cdir != NULL && cdir[0] != '\0');
        struct stat st;
        if (!explicit_dir) {
            if (stat("../mongrelkv/conformance/vectors.json", &st) == 0) {
                cdir = "../mongrelkv/conformance";
            } else if (stat("../../mongrelkv/conformance/vectors.json", &st) == 0) {
                cdir = "../../mongrelkv/conformance";
            }
        }
        if (cdir != NULL && cdir[0] != '\0') {
            static const struct {
                const char *id;
                const char *rel;
                size_t      byte_len;
                uint32_t    crc32;
                const char *sha256;
                const char *deq_sha256;
            } k_pos[] = {
                { "mkkv_v1_bf16", "positive/mkkv_v1_bf16.mkkv", 65644u, 0x3819A644u, "9fe679fa6717f90237d722b4c6845226fe9e743cb7ab10f126a493acd37dcf0c", "3edafa604180b8ea3e0bf22231df6434fcf9f13f033877ac840e7a3bb327178f" },
                { "mkkv_v1_int8_g32", "positive/mkkv_v1_int8_g32.mkkv", 34924u, 0xEE35FA9Du, "efdcc4e7d1e7dcb3f53cf3d2da3586ed760565e9f4cfe1cfad5d9e7828184775", "c8f03c35933af39972517d5f088f8808bdebe629590ff9cec87d268b5cc41f6c" },
                { "mkkv_v1_int4_g32", "positive/mkkv_v1_int4_g32.mkkv", 18540u, 0xE6BE6B97u, "ef7998b261a52f80c2d79f611a502f10e2332298dbfa3e096a6732d50e0317ab", "944eae0fcc0f8cc0c19f5d815a566e2f2be8df8bf6882d8819c3fdeb458ddc9e" },
                { "mkkv_v2_mixed_l23q8_restq4", "positive/mkkv_v2_mixed_l23q8_restq4.mkkv", 22644u, 0x4C54DC27u, "99fa206f7fbf42d3295463ea38b1cf5718bf473bd01eb88b2a16c18ae519b746", "6f893fc8f01c75b488d5d76a77c773e2e039218f7994a177664bd1a7492c1a85" },
                { "mkkv_v1_fa_plus_22_int4", "positive/mkkv_v1_fa_plus_22_int4.mkkv", 20866u, 0x1FF72017u, "ab0def03f571a17c5ac7f38e31fd8fb8efeaaa84c22b985c87e511fce89715b5", "776648e2aadfa36917174c99a6eefdebc293136b1ff126ffd8bf74ec27009af8" },
                { "mkkv_v2_fa_k8_v4_fwht", "positive/mkkv_v2_fa_k8_v4_fwht.mkkv", 28788u, 0x9981E5F3u, "2358ba1f61cb58d02c21c5e7e053726e082c51955c5cb2f805a060f50eaa30fa", "68184ca32ae0f0ec81ee15023e416513ae7517bd1d2a2ecdf879d3b68649ced9" },
                { "mkkv_v2_fa_k4_v4_fwht", "positive/mkkv_v2_fa_k4_v4_fwht.mkkv", 18548u, 0x1FF5BC44u, "76266b5c15f2afb171560f5b8869872906d28627ecf88b228d6938f4e68b099f", "32666b280ead1da3542272a7c1d0f916600560678116d9acb96e8b0f3afcc201" },
                { "mkkv_v2_mla_d512_int4_fwht", "positive/mkkv_v2_mla_d512_int4_fwht.mkkv", 2372u, 0x5CBF4BF6u, "5047759d23e4a9b2d703d1ac956080f8f650bb6b130fa5b4b84001c743eeb8e4", "7ac75ab4a13f062dc2e53349d3ecd4ce778e5e47af117c4d4ba878395afe7dd6" },
                { "mkkv_v2_mla_d576_int4_fwht_b512", "positive/mkkv_v2_mla_d576_int4_fwht_b512.mkkv", 2660u, 0x1659B778u, "4be22341f3b326cef90f5e4e7ec81f3d719d0f4d0013a072d46f88cde7ff2a63", "374612834d0afdf254a34ccc488505c882d8cc393f7b35f1a76d71d377e6c1ea" },
            };
            static const struct {
                const char *id;
                const char *rel;
                bool        expect_parse_fail;
            } k_neg[] = {
                { "mkkv_bad_version", "negative/mkkv_bad_version.mkkv", true },
                { "mkkv_truncated_header", "negative/mkkv_truncated_header.mkkv", true },
                { "mkkv_truncated_payload", "negative/mkkv_truncated_payload.mkkv", true },
                { "mkkv_trailing_bytes", "negative/mkkv_trailing_bytes.mkkv", true },
                { "mkkv_nonzero_flags", "negative/mkkv_nonzero_flags.mkkv", true },
                { "mkkv_v2_quant_id_zero", "negative/mkkv_v2_quant_id_zero.mkkv", true },
                { "mkkv_nan_bf16", "negative/mkkv_nan_bf16.mkkv", false },
                { "mkkv_nan_scale", "negative/mkkv_nan_scale.mkkv", false },
                { "mkkv_inf_scale", "negative/mkkv_inf_scale.mkkv", false },
                { "mkkv_out_of_range_layer", "negative/mkkv_out_of_range_layer.mkkv", true },
                { "mkkv_int8_q_min_i8", "negative/mkkv_int8_q_min_i8.mkkv", false },
                { "mkkv_int8_neg_scale", "negative/mkkv_int8_neg_scale.mkkv", false },
                { "mkkv_int8_neg_zero_scale", "negative/mkkv_int8_neg_zero_scale.mkkv", false },
                { "mkkv_int8_zero_scale_nonzero_q", "negative/mkkv_int8_zero_scale_nonzero_q.mkkv", false },
                { "mkkv_spoofed_is_global", "negative/mkkv_spoofed_is_global.mkkv", true },
                { "mkkv_v2_fwht_unknown_quant_id", "negative/mkkv_v2_fwht_unknown_quant_id.mkkv", true },
                { "mkkv_v2_fwht_mla_wrong_scope", "negative/mkkv_v2_fwht_mla_wrong_scope.mkkv", true },
                { "mkkv_v2_fwht_non_pow2_hd", "negative/mkkv_v2_fwht_non_pow2_hd.mkkv", true },
                { "mkkv_v2_fwht_b512_bad_hd", "negative/mkkv_v2_fwht_b512_bad_hd.mkkv", true },
                { "mkkv_v2_fwht_kv_on_mla_scope", "negative/mkkv_v2_fwht_kv_on_mla_scope.mkkv", true },
            };
            for (size_t i = 0u; i < sizeof(k_pos) / sizeof(k_pos[0]); i++) {
                char fpath[512];
                snprintf(fpath, sizeof(fpath), "%s/%s", cdir, k_pos[i].rel);
                size_t raw_len = 0u;
                uint8_t *raw = read_file_all_test(fpath, &raw_len);
                assert(raw != NULL);
                assert(raw_len == k_pos[i].byte_len);
                assert(tripi_mkkv_crc32(raw, raw_len) == k_pos[i].crc32);
                char got_sha[TRIPI_SHA256_HEX];
                tripi_sha256_bytes_hex(raw, raw_len, got_sha);
                assert(strcmp(got_sha, k_pos[i].sha256) == 0);

                TriPiMkkvParsed mp;
                assert(tripi_mkkv_parse(raw, raw_len, &mp, err, sizeof(err)) == 0);
                assert(tripi_mkkv_validate_numeric(&mp, err, sizeof(err)) == 0);

                TriPiSha256 dctx;
                tripi_sha256_init(&dctx);
                bool is_mla = (mp.scope_id == TRIPI_MKKV_SCOPE_GENERIC_MLA);
                for (uint16_t li = 0u; li < mp.n_layers; li++) {
                    size_t n_el = (size_t)mp.n_tokens * (size_t)mp.n_kv_heads * (size_t)mp.layers[li].head_dim;
                    float *kf = (float *)malloc(n_el * sizeof(float));
                    float *vf = is_mla ? NULL : (float *)malloc(n_el * sizeof(float));
                    assert(kf != NULL && (is_mla || vf != NULL));
                    assert(tripi_mkkv_dequant_layer_to_f32(&mp, li, kf, vf, n_el, err, sizeof(err)) == 0);
                    sha256_update_f32_le(&dctx, kf, n_el);
                    if (!is_mla) sha256_update_f32_le(&dctx, vf, n_el);
                    free(kf);
                    free(vf);
                }
                uint8_t ddig[TRIPI_SHA256_BYTES];
                char deq_hex[TRIPI_SHA256_HEX];
                tripi_sha256_final(&dctx, ddig);
                tripi_sha256_hex(ddig, deq_hex);
                assert(strcmp(deq_hex, k_pos[i].deq_sha256) == 0);
                free(raw);
            }
            for (size_t i = 0u; i < sizeof(k_neg) / sizeof(k_neg[0]); i++) {
                char fpath[512];
                snprintf(fpath, sizeof(fpath), "%s/%s", cdir, k_neg[i].rel);
                size_t raw_len = 0u;
                uint8_t *raw = read_file_all_test(fpath, &raw_len);
                assert(raw != NULL);
                TriPiMkkvParsed mp;
                int prc = tripi_mkkv_parse(raw, raw_len, &mp, err, sizeof(err));
                if (k_neg[i].expect_parse_fail) {
                    assert(prc != 0);
                } else {
                    assert(prc == 0);
                    assert(tripi_mkkv_validate_numeric(&mp, err, sizeof(err)) != 0);
                    /* Also confirm FP32 dequant rejects the invalid numeric payload. */
                    bool any_dq_fail = false;
                    bool is_mla = (mp.scope_id == TRIPI_MKKV_SCOPE_GENERIC_MLA);
                    for (uint16_t li = 0u; li < mp.n_layers; li++) {
                        size_t n_el = (size_t)mp.n_tokens * (size_t)mp.n_kv_heads * (size_t)mp.layers[li].head_dim;
                        float *kf = (float *)malloc(n_el * sizeof(float));
                        float *vf = is_mla ? NULL : (float *)malloc(n_el * sizeof(float));
                        assert(kf != NULL && (is_mla || vf != NULL));
                        if (tripi_mkkv_dequant_layer_to_f32(&mp, li, kf, vf, n_el, err, sizeof(err)) != 0) {
                            any_dq_fail = true;
                        }
                        free(kf);
                        free(vf);
                        if (any_dq_fail) break;
                    }
                    assert(any_dq_fail);
                }
                free(raw);
            }
            printf("ok MongrelKV v1.2.0 conformance binary fixtures (9/9 positive bit-exact FP32 SHA-256 + 13 structural + 7 numeric negative fail-closed)\n");
        }
    }

    printf("ok MongrelKV v1.2.0 FWHT (layer_quant_id 4..=7), generic_mla (scope_id=9), and zero-borrow SWAR int4_g32\n");
}

static void write_file_exact_test(const char *path, const void *data, size_t len) {
    FILE *f = fopen(path, "wb");
    assert(f != NULL);
    if (len > 0u) {
        assert(fwrite(data, 1u, len, f) == len);
    }
    assert(fclose(f) == 0);
}

static void test_cross_engine_parity_fixes(void) {
    char err[256] = {0};

    /* 1b. Encode blob-before-decoded priority + parse decoded-before-trailing-bytes ordering. */
    {
        unsetenv("TRIPI_MKKV_MAX_BLOB_BYTES");
        unsetenv("MONGRELKV_MAX_BLOB_BYTES");
        unsetenv("TRIPI_MKKV_MAX_DECODED_BYTES");
        unsetenv("MONGRELKV_MAX_DECODED_BYTES");

        uint16_t k_f16[4u * 2u * 512u];
        uint16_t v_f16[4u * 2u * 512u];
        for (size_t i = 0u; i < sizeof(k_f16) / sizeof(k_f16[0]); i++) {
            k_f16[i] = tripi_mkkv_f32_to_f16_bits(0.25f);
            v_f16[i] = tripi_mkkv_f32_to_f16_bits(-0.125f);
        }
        const uint16_t *sk1[1] = { k_f16 };
        const uint16_t *sv1[1] = { v_f16 };
        const uint8_t  lq1[1]  = { 3u }; /* int4_g32 */
        const uint16_t lid1[1] = { 0u };
        const uint16_t hd1[1]  = { 512u };

        /* Baseline valid encodes to learn exact blob lengths */
        uint8_t *b_sc = NULL, *b_gg = NULL;
        size_t len_sc = 0u, len_gg = 0u;
        assert(tripi_mkkv_encode_v2_from_f16_layers(
                   TRIPI_MKKV_SCOPE_DONOR_23_ONLY, lq1, 2u, 4u, sk1, sv1,
                   &b_sc, &len_sc, err, sizeof(err)) == 0 && b_sc != NULL);
        assert(tripi_mkkv_encode_v2_generic_global_from_f16_layers(
                   lid1, hd1, 1u, lq1, 2u, 4u, sk1, sv1,
                   &b_gg, &len_gg, err, sizeof(err)) == 0 && b_gg != NULL);

        /* Both blob & decoded caps exceeded -> blob cap MUST fire FIRST on BOTH encoders with exact min! */
        char small_sc[32], min_sc[64], small_gg[32], min_gg[64];
        snprintf(small_sc, sizeof(small_sc), "%zu", len_sc - 1u);
        snprintf(min_sc, sizeof(min_sc), "at least %zu", len_sc);
        snprintf(small_gg, sizeof(small_gg), "%zu", len_gg - 1u);
        snprintf(min_gg, sizeof(min_gg), "at least %zu", len_gg);

        setenv("MONGRELKV_MAX_BLOB_BYTES", small_sc, 1);
        setenv("MONGRELKV_MAX_DECODED_BYTES", "16", 1);
        uint8_t *tmp = NULL;
        size_t tlen = 0u;
        err[0] = '\0';
        assert(tripi_mkkv_encode_v2_from_f16_layers(
                   TRIPI_MKKV_SCOPE_DONOR_23_ONLY, lq1, 2u, 4u, sk1, sv1,
                   &tmp, &tlen, err, sizeof(err)) != 0 && tmp == NULL);
        assert(strstr(err, "MONGRELKV_MAX_BLOB_BYTES") != NULL && strstr(err, min_sc) != NULL);

        setenv("MONGRELKV_MAX_BLOB_BYTES", small_gg, 1);
        err[0] = '\0';
        assert(tripi_mkkv_encode_v2_generic_global_from_f16_layers(
                   lid1, hd1, 1u, lq1, 2u, 4u, sk1, sv1,
                   &tmp, &tlen, err, sizeof(err)) != 0 && tmp == NULL);
        assert(strstr(err, "MONGRELKV_MAX_BLOB_BYTES") != NULL && strstr(err, min_gg) != NULL);

        /* Parse decoded-cap MUST fire BEFORE trailing-bytes check when blob has trailing garbage! */
        uint8_t *with_trail = (uint8_t *)malloc(len_sc + 8u);
        assert(with_trail != NULL);
        memcpy(with_trail, b_sc, len_sc);
        memset(with_trail + len_sc, 0xAA, 8u);
        unsetenv("MONGRELKV_MAX_BLOB_BYTES");
        setenv("MONGRELKV_MAX_DECODED_BYTES", "16", 1);
        TriPiMkkvParsed mp;
        err[0] = '\0';
        assert(tripi_mkkv_parse(with_trail, len_sc + 8u, &mp, err, sizeof(err)) != 0);
        assert(strstr(err, "MONGRELKV_MAX_DECODED_BYTES") != NULL && strstr(err, "at least ") != NULL);

        unsetenv("MONGRELKV_MAX_DECODED_BYTES");
        free(with_trail);
        free(b_sc);
        free(b_gg);
    }

    /* 1e. Default cache byte budget raised to 512 MiB + tripi_mkkv_cache_max_bytes() accessor. */
    {
        assert(TRIPI_MKKV_CACHE_DEFAULT_MAX_BYTES == (512u * 1024u * 1024u));
        assert(tripi_mkkv_cache_max_bytes(NULL) == 0u);
        TriPiMkkvCache *c_def = tripi_mkkv_cache_create(0u, 4u);
        assert(c_def != NULL && tripi_mkkv_cache_max_bytes(c_def) == TRIPI_MKKV_CACHE_DEFAULT_MAX_BYTES);
        tripi_mkkv_cache_destroy(c_def);
        TriPiMkkvCache *c_exp = tripi_mkkv_cache_create(123456u, 4u);
        assert(c_exp != NULL && tripi_mkkv_cache_max_bytes(c_exp) == 123456u);
        tripi_mkkv_cache_destroy(c_exp);
    }

    /* 2b & 2c. Fail-closed strict_disk_reverify, ancestor-symlink base_dir canonicalization,
     *          and .manifest.json + .raw sidecar bundle confinement + coarse-tick overwrite defense. */
    {
        unsetenv("TRIPI_MKKV_STRICT_DISK_REVERIFY");
        unsetenv("MONGRELKV_STRICT_DISK_REVERIFY");

        char root_tmpl[] = "/tmp/tripi_parity_2bc_XXXXXX";
        char *root = mkdtemp(root_tmpl);
        assert(root != NULL);
        char real_parent[512], sub_base[600], link_parent[512], via_link_base[600], direct_link[512];
        snprintf(real_parent, sizeof(real_parent), "%s/real_parent", root);
        snprintf(sub_base, sizeof(sub_base), "%s/sub_base", real_parent);
        snprintf(link_parent, sizeof(link_parent), "%s/link_parent", root);
        snprintf(via_link_base, sizeof(via_link_base), "%s/sub_base", link_parent);
        snprintf(direct_link, sizeof(direct_link), "%s/direct_link", root);
        assert(mkdir(real_parent, 0700) == 0);
        assert(mkdir(sub_base, 0700) == 0);
        assert(symlink(real_parent, link_parent) == 0);
        assert(symlink(sub_base, direct_link) == 0);

        size_t blen = 0u;
        uint8_t *blob = build_scoped_v2_blob(TRIPI_MKKV_SCOPE_DONOR_23_ONLY, 2,
                                             TRIPI_MKKV_QUANT_INT8_G32, 42, &blen);
        assert(blob != NULL && blen > 0u);
        char page_sha[65];
        tripi_sha256_bytes_hex(blob, blen, page_sha);
        uint32_t page_crc = tripi_mkkv_crc32(blob, blen);

        const char raw_txt[] = "sidecar-raw-token-stream-payload-v1";
        size_t raw_len = sizeof(raw_txt) - 1u;
        char raw_sha[65];
        tripi_sha256_bytes_hex(raw_txt, raw_len, raw_sha);

        TriPiSha256 csh;
        tripi_sha256_init(&csh);
        tripi_sha256_update(&csh, raw_txt, raw_len);
        tripi_sha256_update(&csh, blob, blen);
        uint8_t cdig[TRIPI_SHA256_BYTES];
        char comb_sha[65];
        tripi_sha256_final(&csh, cdig);
        tripi_sha256_hex(cdig, comb_sha);

        char f_page[700], f_raw[700], f_man[700];
        snprintf(f_page, sizeof(f_page), "%s/bundle.mkkv", sub_base);
        snprintf(f_raw,  sizeof(f_raw),  "%s/bundle.raw", sub_base);
        snprintf(f_man,  sizeof(f_man),  "%s/bundle.manifest.json", sub_base);
        write_file_exact_test(f_page, blob, blen);
        write_file_exact_test(f_raw, raw_txt, raw_len);

        char man_json[1024];
        snprintf(man_json, sizeof(man_json),
                 "{\"page_sha256\":\"%s\",\"page_crc32\":\"%08x\","
                 "\"raw_sha256\":\"%s\",\"combined_sha256\":\"%s\",\"page_bytes\":%zu}",
                 page_sha, (unsigned)page_crc, raw_sha, comb_sha, blen);
        write_file_exact_test(f_man, man_json, strlen(man_json));

        TriPiMkkvCache *cache = tripi_mkkv_cache_create(8u * 1024u * 1024u, 8u);
        assert(cache != NULL);
        TriPiMkkvHydratedPage *hp1 = NULL, *hp2 = NULL, *hp_bad = NULL;
        bool was_hit = false;
        TriPiMkkvPathLoadStats pst;

        /* 2b: Final-component symlinked base_dir (including trailing slashes and "/.") MUST fail closed */
        char direct_link_slash[540], direct_link_slashes[540], sub_dot[620], via_link_slash[620];
        snprintf(direct_link_slash,   sizeof(direct_link_slash),   "%s/",   direct_link);
        snprintf(direct_link_slashes, sizeof(direct_link_slashes), "%s///", direct_link);
        snprintf(sub_dot,             sizeof(sub_dot),             "%s/.",  sub_base);
        snprintf(via_link_slash,      sizeof(via_link_slash),      "%s/",   via_link_base);

        assert(tripi_mkkv_cache_get_or_hydrate_path(
                   cache, "t-2bc", direct_link, "bundle.mkkv",
                   0, 0, 128, 1e6, NULL, NULL,
                   &hp_bad, &was_hit, &pst, err, sizeof(err)) != 0 && hp_bad == NULL);
        assert(tripi_mkkv_cache_get_or_hydrate_path(
                   cache, "t-2bc", direct_link_slash, "bundle.mkkv",
                   0, 0, 128, 1e6, NULL, NULL,
                   &hp_bad, &was_hit, &pst, err, sizeof(err)) != 0 && hp_bad == NULL);
        assert(tripi_mkkv_cache_get_or_hydrate_path(
                   cache, "t-2bc", direct_link_slashes, "bundle.mkkv",
                   0, 0, 128, 1e6, NULL, NULL,
                   &hp_bad, &was_hit, &pst, err, sizeof(err)) != 0 && hp_bad == NULL);
        assert(tripi_mkkv_cache_get_or_hydrate_path(
                   cache, "t-2bc", sub_dot, "bundle.mkkv",
                   0, 0, 128, 1e6, NULL, NULL,
                   &hp_bad, &was_hit, &pst, err, sizeof(err)) != 0 && hp_bad == NULL);

        /* 2b: Ancestor-symlinked base_dir (with or without trailing slash) canonicalizes via realpath()
         *     and shares exact warm cache entry with sub_base (0 blob reads)! */
        assert(tripi_mkkv_cache_get_or_hydrate_path(
                   cache, "t-2bc", via_link_base, "bundle.mkkv",
                   0, 0, 128, 1e6, NULL, NULL,
                   &hp1, &was_hit, &pst, err, sizeof(err)) == 0 && hp1 != NULL && !was_hit);
        assert(pst.file_read_count == 1u);

        assert(tripi_mkkv_cache_get_or_hydrate_path(
                   cache, "t-2bc", via_link_slash, "bundle.mkkv",
                   0, 0, 128, 1e6, NULL, NULL,
                   &hp2, &was_hit, &pst, err, sizeof(err)) == 0 &&
               hp2 == hp1 && was_hit && pst.hydrated_fast_path_hit &&
               pst.file_read_count == 0u && pst.hash_count == 0u);
        tripi_mkkv_cache_hydrated_release(cache, hp2);

        /* Warm hit via canonical real path shares exact same path_meta entry & does 0 blob reads! */
        assert(tripi_mkkv_cache_get_or_hydrate_path(
                   cache, "t-2bc", sub_base, "bundle.mkkv",
                   0, 0, 128, 1e6, NULL, NULL,
                   &hp2, &was_hit, &pst, err, sizeof(err)) == 0 &&
               hp2 == hp1 && was_hit && pst.hydrated_fast_path_hit &&
               pst.file_read_count == 0u && pst.hash_count == 0u);
        tripi_mkkv_cache_hydrated_release(cache, hp2);

        /* Execute-only (0111, traverse-only) ancestor directory MUST still traverse cleanly via O_PATH */
        if (geteuid() != 0) {
            assert(chmod(real_parent, 0111) == 0);
            int trc = tripi_mkkv_cache_get_or_hydrate_path(
                cache, "t-2bc", sub_base, "bundle.mkkv",
                0, 0, 128, 1e6, NULL, NULL,
                &hp2, &was_hit, &pst, err, sizeof(err));
            assert(chmod(real_parent, 0700) == 0);
            assert(trc == 0 && hp2 == hp1 && was_hit && pst.hydrated_fast_path_hit);
            tripi_mkkv_cache_hydrated_release(cache, hp2);
        }

        /* 2b: Fail-closed strict_disk_reverify env parsing (invalid/empty/conflict rejected; 1/true forces reread) */
        const char *bad_strict[] = { "", "maybe", "2", "yes_please" };
        for (size_t i = 0u; i < sizeof(bad_strict) / sizeof(bad_strict[0]); i++) {
            setenv("MONGRELKV_STRICT_DISK_REVERIFY", bad_strict[i], 1);
            assert(tripi_mkkv_cache_get_or_hydrate_path(
                       cache, "t-2bc", sub_base, "bundle.mkkv",
                       0, 0, 128, 1e6, NULL, NULL,
                       &hp_bad, &was_hit, &pst, err, sizeof(err)) != 0 && hp_bad == NULL);
            unsetenv("MONGRELKV_STRICT_DISK_REVERIFY");
        }
        setenv("TRIPI_MKKV_STRICT_DISK_REVERIFY", "1", 1);
        setenv("MONGRELKV_STRICT_DISK_REVERIFY", "0", 1);
        assert(tripi_mkkv_cache_get_or_hydrate_path(
                   cache, "t-2bc", sub_base, "bundle.mkkv",
                   0, 0, 128, 1e6, NULL, NULL,
                   &hp_bad, &was_hit, &pst, err, sizeof(err)) != 0 && hp_bad == NULL);

        setenv("MONGRELKV_STRICT_DISK_REVERIFY", "true", 1);
        assert(tripi_mkkv_cache_get_or_hydrate_path(
                   cache, "t-2bc", sub_base, "bundle.mkkv",
                   0, 0, 128, 1e6, NULL, NULL,
                   &hp2, &was_hit, &pst, err, sizeof(err)) == 0 &&
               hp2 == hp1 && pst.file_read_count == 1u && !pst.hydrated_fast_path_hit);
        tripi_mkkv_cache_hydrated_release(cache, hp2);
        unsetenv("TRIPI_MKKV_STRICT_DISK_REVERIFY");
        unsetenv("MONGRELKV_STRICT_DISK_REVERIFY");

        /* 2c (P2-05 non-vacuous): TRUE identical-stat (dev, ino, size, mtime_ns, ctime_ns ALL identical!)
         * in-place overwrite via pre-faulted MAP_SHARED PTE proves verify_sidecar_digests_on_stat_hit()
         * itself catches tampering on BOTH .raw AND .manifest.json when sidecar_bundle_stat_eq() matches! */
        {
            int rw_raw_fd = open(f_raw, O_RDWR);
            assert(rw_raw_fd >= 0);
            uint8_t *raw_map = (uint8_t *)mmap(NULL, raw_len, PROT_READ | PROT_WRITE, MAP_SHARED, rw_raw_fd, 0);
            assert(raw_map != MAP_FAILED);
            /* Fault page writable BEFORE re-warming path_meta so subsequent store does not touch ctime/mtime. */
            raw_map[0] = (uint8_t)raw_txt[0];

            (void)tripi_mkkv_cache_path_meta_clear(cache);
            assert(tripi_mkkv_cache_get_or_hydrate_path(
                       cache, "t-2bc", sub_base, "bundle.mkkv",
                       0, 0, 128, 1e6, NULL, NULL,
                       &hp2, &was_hit, &pst, err, sizeof(err)) == 0 && hp2 != NULL);
            tripi_mkkv_cache_hydrated_release(cache, hp2);

            struct stat st_r1, st_r2;
            assert(stat(f_raw, &st_r1) == 0);
            raw_map[0] ^= 0x01u;
            assert(stat(f_raw, &st_r2) == 0);
            assert(st_r1.st_dev == st_r2.st_dev && st_r1.st_ino == st_r2.st_ino && st_r1.st_size == st_r2.st_size);
#if defined(__APPLE__)
            assert(st_r1.st_mtimespec.tv_sec == st_r2.st_mtimespec.tv_sec &&
                   st_r1.st_mtimespec.tv_nsec == st_r2.st_mtimespec.tv_nsec &&
                   st_r1.st_ctimespec.tv_sec == st_r2.st_ctimespec.tv_sec &&
                   st_r1.st_ctimespec.tv_nsec == st_r2.st_ctimespec.tv_nsec);
#else
            assert(st_r1.st_mtim.tv_sec == st_r2.st_mtim.tv_sec &&
                   st_r1.st_mtim.tv_nsec == st_r2.st_mtim.tv_nsec &&
                   st_r1.st_ctim.tv_sec == st_r2.st_ctim.tv_sec &&
                   st_r1.st_ctim.tv_nsec == st_r2.st_ctim.tv_nsec);
#endif
            assert(tripi_mkkv_cache_get_or_hydrate_path(
                       cache, "t-2bc", sub_base, "bundle.mkkv",
                       0, 0, 128, 1e6, NULL, NULL,
                       &hp_bad, &was_hit, &pst, err, sizeof(err)) != 0 &&
                   hp_bad == NULL && pst.stale_eviction && pst.file_read_count == 1u);

            raw_map[0] = (uint8_t)raw_txt[0];
            assert(munmap(raw_map, raw_len) == 0);
            close(rw_raw_fd);
        }

        /* Repeat identical-stat MAP_SHARED tamper directly on .manifest.json! */
        {
            const size_t mlen = strlen(man_json);
            int rw_man_fd = open(f_man, O_RDWR);
            assert(rw_man_fd >= 0);
            char *man_map = (char *)mmap(NULL, mlen, PROT_READ | PROT_WRITE, MAP_SHARED, rw_man_fd, 0);
            assert(man_map != MAP_FAILED);
            man_map[0] = '{'; /* fault page writable before caching path_meta */

            (void)tripi_mkkv_cache_path_meta_clear(cache);
            assert(tripi_mkkv_cache_get_or_hydrate_path(
                       cache, "t-2bc", sub_base, "bundle.mkkv",
                       0, 0, 128, 1e6, NULL, NULL,
                       &hp2, &was_hit, &pst, err, sizeof(err)) == 0 && hp2 != NULL);
            tripi_mkkv_cache_hydrated_release(cache, hp2);

            char bad_sha[65];
            memcpy(bad_sha, page_sha, sizeof(bad_sha));
            bad_sha[0] = (bad_sha[0] == 'a') ? 'b' : 'a';
            char bad_man[1024];
            snprintf(bad_man, sizeof(bad_man),
                     "{\"page_sha256\":\"%s\",\"page_crc32\":\"%08x\","
                     "\"raw_sha256\":\"%s\",\"combined_sha256\":\"%s\",\"page_bytes\":%zu}",
                     bad_sha, (unsigned)page_crc, raw_sha, comb_sha, blen);
            assert(strlen(bad_man) == mlen);

            struct stat st_m1, st_m2;
            assert(stat(f_man, &st_m1) == 0);
            memcpy(man_map, bad_man, mlen);
            assert(stat(f_man, &st_m2) == 0);
            assert(st_m1.st_dev == st_m2.st_dev && st_m1.st_ino == st_m2.st_ino && st_m1.st_size == st_m2.st_size);
#if defined(__APPLE__)
            assert(st_m1.st_mtimespec.tv_sec == st_m2.st_mtimespec.tv_sec &&
                   st_m1.st_mtimespec.tv_nsec == st_m2.st_mtimespec.tv_nsec &&
                   st_m1.st_ctimespec.tv_sec == st_m2.st_ctimespec.tv_sec &&
                   st_m1.st_ctimespec.tv_nsec == st_m2.st_ctimespec.tv_nsec);
#else
            assert(st_m1.st_mtim.tv_sec == st_m2.st_mtim.tv_sec &&
                   st_m1.st_mtim.tv_nsec == st_m2.st_mtim.tv_nsec &&
                   st_m1.st_ctim.tv_sec == st_m2.st_ctim.tv_sec &&
                   st_m1.st_ctim.tv_nsec == st_m2.st_ctim.tv_nsec);
#endif
            assert(tripi_mkkv_cache_get_or_hydrate_path(
                       cache, "t-2bc", sub_base, "bundle.mkkv",
                       0, 0, 128, 1e6, NULL, NULL,
                       &hp_bad, &was_hit, &pst, err, sizeof(err)) != 0 &&
                   hp_bad == NULL && pst.stale_eviction && pst.file_read_count == 1u);

            memcpy(man_map, man_json, mlen);
            assert(munmap(man_map, mlen) == 0);
            close(rw_man_fd);
        }

        /* 2c (P1-03): Reject {}, null digest fields, duplicate keys, and missing raw binding when .raw present */
        {
            char dup_man[512], alias_dup_man[512], no_raw_bind[512];
            snprintf(dup_man, sizeof(dup_man),
                     "{\"page_sha256\":\"%s\",\"page_sha256\":\"%s\",\"raw_sha256\":\"%s\"}",
                     page_sha, page_sha, raw_sha);
            snprintf(alias_dup_man, sizeof(alias_dup_man),
                     "{\"page_sha256\":\"%s\",\"sha256\":\"%s\",\"raw_sha256\":\"%s\"}",
                     page_sha, page_sha, raw_sha);
            snprintf(no_raw_bind, sizeof(no_raw_bind),
                     "{\"page_sha256\":\"%s\"}", page_sha);
            const char *bad_manifests[] = {
                "{}",
                "{\"page_sha256\":null,\"raw_sha256\":null}",
                "{\"page_bytes\":123}",
                dup_man,
                alias_dup_man,
                no_raw_bind,
            };
            for (size_t bi = 0u; bi < sizeof(bad_manifests) / sizeof(bad_manifests[0]); bi++) {
                write_file_exact_test(f_man, bad_manifests[bi], strlen(bad_manifests[bi]));
                assert(tripi_mkkv_cache_get_or_hydrate_path(
                           cache, "t-2bc", sub_base, "bundle.mkkv",
                           0, 0, 128, 1e6, NULL, NULL,
                           &hp_bad, &was_hit, &pst, err, sizeof(err)) != 0 && hp_bad == NULL);
            }
            write_file_exact_test(f_man, man_json, strlen(man_json));
        }

        /* 2c (P1-04): Orphan .raw sidecar without .manifest.json MUST fail closed! */
        assert(unlink(f_man) == 0);
        assert(tripi_mkkv_cache_get_or_hydrate_path(
                   cache, "t-2bc", sub_base, "bundle.mkkv",
                   0, 0, 128, 1e6, NULL, NULL,
                   &hp_bad, &was_hit, &pst, err, sizeof(err)) != 0 && hp_bad == NULL);
        write_file_exact_test(f_man, man_json, strlen(man_json));

        /* 2c: Symlinked sidecar manifest MUST fail closed */
        char f_ext[700];
        snprintf(f_ext, sizeof(f_ext), "%s/ext.manifest.json", root);
        write_file_exact_test(f_ext, man_json, strlen(man_json));
        assert(unlink(f_man) == 0);
        assert(symlink(f_ext, f_man) == 0);
        assert(tripi_mkkv_cache_get_or_hydrate_path(
                   cache, "t-2bc", sub_base, "bundle.mkkv",
                   0, 0, 128, 1e6, NULL, NULL,
                   &hp_bad, &was_hit, &pst, err, sizeof(err)) != 0 && hp_bad == NULL);

        tripi_mkkv_cache_hydrated_release(cache, hp1);
        tripi_mkkv_cache_destroy(cache);
        free(blob);
        (void)unlink(f_man);
        (void)unlink(f_raw);
        (void)unlink(f_page);
        (void)unlink(f_ext);
        (void)unlink(direct_link);
        (void)unlink(link_parent);
        (void)rmdir(sub_base);
        (void)rmdir(real_parent);
        (void)rmdir(root);
    }

    /* 3c. MLA k_pe-only RoPE rebasing (NORM + NeoX, bit-exact c_kv invariance, round-trip, atomic on NaN)
     *     + scope_id=9 nonzero delta_pos validation, dequant, and hydrated cache. */
    {
        const int hd = 576, rd = 64, c_dim = 512;
        const size_t n_vecs = 3u;
        float orig[3 * 576], work[3 * 576], ref[3 * 576];
        for (size_t i = 0u; i < n_vecs * (size_t)hd; i++) {
            orig[i] = sinf((float)i * 0.03125f) * 1.5f;
        }

        for (int neox = 0; neox <= 1; neox++) {
            memcpy(work, orig, sizeof(orig));
            memcpy(ref, orig, sizeof(orig));
            const double base = 10000.0;
            const int64_t delta = 37;
            assert(tripi_mkkv_rebase_mla_kpe_rope_f32(work, n_vecs, hd, rd, base, delta, neox != 0) == 0);

            /* Reference FP64 k_pe rotation (c_kv untouched) */
            const int half = rd / 2;
            for (size_t v = 0u; v < n_vecs; v++) {
                float *row = ref + v * (size_t)hd + (size_t)c_dim;
                for (int j = 0; j < half; j++) {
                    double freq = pow(base, -2.0 * (double)j / (double)rd);
                    double ang = (double)delta * freq;
                    double c = cos(ang), s = sin(ang);
                    int i0 = neox ? j : (2 * j);
                    int i1 = neox ? (j + half) : (2 * j + 1);
                    double x0 = (double)row[i0], x1 = (double)row[i1];
                    row[i0] = (float)(x0 * c - x1 * s);
                    row[i1] = (float)(x0 * s + x1 * c);
                }
                /* c_kv [0..512) MUST be bit-for-bit identical! */
                assert(memcmp(work + v * (size_t)hd, orig + v * (size_t)hd,
                              (size_t)c_dim * sizeof(float)) == 0);
                /* k_pe [512..576) MUST match FP64 reference */
                for (int k = c_dim; k < hd; k++) {
                    assert(fabsf(work[v * (size_t)hd + (size_t)k] - ref[v * (size_t)hd + (size_t)k]) < 1e-5f);
                }
            }
            /* Round-trip -delta restores original k_pe */
            assert(tripi_mkkv_rebase_mla_kpe_rope_f32(work, n_vecs, hd, rd, base, -delta, neox != 0) == 0);
            for (size_t i = 0u; i < n_vecs * (size_t)hd; i++) {
                assert(fabsf(work[i] - orig[i]) < 1e-5f);
            }
        }

        /* Atomicity on NaN in k_pe: returns -1 and leaves entire buffer untouched */
        memcpy(work, orig, sizeof(orig));
        work[2 * hd + c_dim + 10] = NAN;
        memcpy(ref, work, sizeof(work));
        assert(tripi_mkkv_rebase_mla_kpe_rope_f32(work, n_vecs, hd, rd, 10000.0, 12, false) != 0);
        assert(memcmp(work, ref, sizeof(work)) == 0);

        /* End-to-end scope_id=9 nonzero delta_pos through parse, validate, dequant, and hydrated cache
         * across BF16 (hd=576), quant=6 (hd=512), and quant=7 b512 (hd=576). */
        static const struct {
            uint16_t hd;
            uint8_t  q;
        } mla_cases[] = {
            { 576u, 1u }, /* bf16 */
            { 512u, 6u }, /* mla_int4_g32_fwht */
            { 576u, 7u }, /* mla_int4_g32_fwht_b512 */
        };
        TriPiMkkvCache *mc = tripi_mkkv_cache_create(8u * 1024u * 1024u, 8u);
        assert(mc != NULL);
        for (size_t ci = 0u; ci < sizeof(mla_cases) / sizeof(mla_cases[0]); ci++) {
            const uint16_t lhd = mla_cases[ci].hd;
            const uint16_t lid[1] = { 0u };
            const uint16_t hds[1] = { lhd };
            const uint8_t  qs[1]  = { mla_cases[ci].q };
            const size_t n_el = 2u * (size_t)lhd;
            uint16_t *src_k = (uint16_t *)malloc(n_el * sizeof(uint16_t));
            assert(src_k != NULL);
            for (size_t i = 0u; i < n_el; i++) {
                src_k[i] = tripi_mkkv_f32_to_f16_bits(((float)((int)(i % 19u) - 9)) * 0.125f);
            }
            const uint16_t *sk[1] = { src_k };
            uint8_t *mblob = NULL;
            size_t mlen = 0u;
            assert(tripi_mkkv_encode_v2_generic_mla_from_f16_layers(
                       lid, hds, 1u, qs, 1u, 2u, sk, &mblob, &mlen, err, sizeof(err)) == 0);

            TriPiMkkvParsed mp;
            assert(tripi_mkkv_parse(mblob, mlen, &mp, err, sizeof(err)) == 0);
            assert(tripi_mkkv_validate_numeric_at_delta(&mp, 32, 0, 64, 10000.0, err, sizeof(err)) == 0);

            uint16_t *dk0 = (uint16_t *)calloc(n_el, sizeof(uint16_t));
            uint16_t *dk32 = (uint16_t *)calloc(n_el, sizeof(uint16_t));
            assert(dk0 != NULL && dk32 != NULL);
            assert(tripi_mkkv_dequant_layer_to_f16(&mp.layers[0], 2u, 1u, dk0, NULL, 2, 0, 0, 64, 10000.0, err, sizeof(err)) == 0);
            assert(tripi_mkkv_dequant_layer_to_f16(&mp.layers[0], 2u, 1u, dk32, NULL, 2, 0, 32, 64, 10000.0, err, sizeof(err)) == 0);
            /* c_kv [0..lhd-64) bit-identical across delta=0 and delta=32; k_pe [lhd-64..lhd) rotated! */
            const size_t c_n = (size_t)(lhd - 64u);
            for (size_t t = 0u; t < 2u; t++) {
                assert(memcmp(dk0 + t * (size_t)lhd, dk32 + t * (size_t)lhd, c_n * sizeof(uint16_t)) == 0);
                assert(memcmp(dk0 + t * (size_t)lhd + c_n, dk32 + t * (size_t)lhd + c_n, 64u * sizeof(uint16_t)) != 0);
            }

            TriPiMkkvHydratedPage *hp_cold = NULL, *hp_warm = NULL, *hp_bad = NULL;
            bool hit = false;
            assert(tripi_mkkv_cache_get_or_hydrate_blob(
                       mc, "t-mla", mblob, mlen, 32, 0, 64, 10000.0, NULL,
                       &hp_cold, &hit, err, sizeof(err)) == 0 && hp_cold != NULL && !hit);
            assert(tripi_mkkv_cache_get_or_hydrate_blob(
                       mc, "t-mla", mblob, mlen, 32, 0, 64, 10000.0, NULL,
                       &hp_warm, &hit, err, sizeof(err)) == 0 && hp_warm == hp_cold && hit);
            if (mla_cases[ci].q == 7u) {
                /* b512 requires rope_dim == 64; rope_dim == 128 MUST fail closed! */
                assert(tripi_mkkv_cache_get_or_hydrate_blob(
                           mc, "t-mla", mblob, mlen, 32, 0, 128, 10000.0, NULL,
                           &hp_bad, &hit, err, sizeof(err)) != 0 && hp_bad == NULL);
            }
            tripi_mkkv_cache_hydrated_release(mc, hp_warm);
            tripi_mkkv_cache_hydrated_release(mc, hp_cold);
            free(dk0); free(dk32); free(mblob); free(src_k);
        }
        tripi_mkkv_cache_destroy(mc);
    }

    /* 3e. captured_token_origin in put_meta JSON/TriPiJson parsing, ctx_compat_sha256, & server_verified. */
    {
        TriPiMkkvPutMeta meta;
        const char *orig_256 = "{\"doc_id\":\"d/1\",\"captured_token_origin\":256}";
        assert(tripi_mkkv_cache_parse_put_meta_json(
                   orig_256, strlen(orig_256), &meta, err, sizeof(err)) == 0);
        assert(meta.captured_token_origin == 256);

        const char *orig_null = "{\"doc_id\":\"d/1\",\"captured_token_origin\":null}";
        assert(tripi_mkkv_cache_parse_put_meta_json(
                   orig_null, strlen(orig_null), &meta, err, sizeof(err)) == 0);
        assert(meta.captured_token_origin == 0);

        const char *bad_origins[] = {
            "{\"captured_token_origin\":-1}",
            "{\"captured_token_origin\":1.5}",
            "{\"captured_token_origin\":\"128\"}",
            "{\"captured_token_origin\":9007199254740992}",
            "{\"captured_token_origin\":1,\"captured_token_origin\":2}",
        };
        for (size_t i = 0u; i < sizeof(bad_origins) / sizeof(bad_origins[0]); i++) {
            assert(tripi_mkkv_cache_parse_put_meta_json(
                       bad_origins[i], strlen(bad_origins[i]), &meta, err, sizeof(err)) != 0);
        }

        const int32_t toks[3] = { 11, 22, 33 };
        char pre[65];
        assert(tripi_mkkv_compute_token_prefix_sha256(toks, 3, pre) == 0);
        /* ZERO_OFFSET_EXACT MUST reject nonzero captured_token_origin fail-closed! */
        TriPiMkkvCtxCompatInput in_z = make_base_ctx_input("t-orig", "d/1", "r1", pre);
        in_z.captured_token_origin = 64;
        char hz[65];
        assert(tripi_mkkv_compute_ctx_compat_sha256(&in_z, hz) != 0);

        /* GLOBAL_ROPE_REBASED accepts nonzero captured_token_origin and partitions ctx_compat_sha256 */
        TriPiMkkvCtxCompatInput in0 = make_base_ctx_input("t-orig", "d/1", "r1", pre);
        in0.pos_policy = TRIPI_MKKV_POS_GLOBAL_ROPE_REBASED;
        in0.scope_id = TRIPI_MKKV_SCOPE_FA_5_11_17_23;
        in0.captured_token_origin = 0;
        TriPiMkkvCtxCompatInput in64 = in0;
        in64.captured_token_origin = 64;
        TriPiMkkvCtxCompatInput in128 = in0;
        in128.captured_token_origin = 128;

        char h0[65], h64[65], h128[65];
        assert(tripi_mkkv_compute_ctx_compat_sha256(&in0, h0) == 0);
        /* P1-01 golden pre-commit (4450ec2) backward-compatibility digest for captured_token_origin == 0 */
        assert(strcmp(h0, "759f31ea9094e3bcd6855b88b292c298d7ee7334081e4f6de95a2052ba07cb38") == 0);
        assert(tripi_mkkv_compute_ctx_compat_sha256(&in64, h64) == 0);
        assert(tripi_mkkv_compute_ctx_compat_sha256(&in128, h128) == 0);
        assert(strcmp(h0, h64) != 0 && strcmp(h64, h128) != 0 && strcmp(h0, h128) != 0);

        TriPiMkkvPutMeta sv;
        assert(tripi_mkkv_put_meta_set_server_verified(&sv, &in64) == 0);
        assert(sv.captured_token_origin == 64 && strcmp(sv.ctx_compat_sha256, h64) == 0);

        /* P2-01: normalize_and_validate_meta MUST reject ZERO_OFFSET_EXACT with nonzero origin */
        size_t p2_blen = 0u;
        uint8_t *p2_blob = build_scoped_v2_blob(TRIPI_MKKV_SCOPE_FA_5_11_17_23, 2,
                                                TRIPI_MKKV_QUANT_INT4_G32, 7, &p2_blen);
        assert(p2_blob != NULL);
        TriPiMkkvCache *p2_c = tripi_mkkv_cache_create(p2_blen * 4u, 4u);
        assert(p2_c != NULL);
        TriPiMkkvPutMeta bad_m;
        tripi_mkkv_put_meta_init(&bad_m);
        bad_m.pos_policy = TRIPI_MKKV_POS_ZERO_OFFSET_EXACT;
        bad_m.captured_token_origin = 64;
        assert(tripi_mkkv_cache_put_ex(p2_c, "t-orig", "bad_zero_origin", p2_blob, p2_blen, &bad_m) ==
               TRIPI_MKKV_CACHE_ERR_INVALID);
        tripi_mkkv_cache_destroy(p2_c);
        free(p2_blob);
    }

    printf("ok cross-engine parity fixes (1b/1e/2b/2c/3c/3e)\n");
}

int main(void) {
    test_sha256_hw_vs_scalar_bit_exact();
    test_crc32_unaligned_and_multi_kib_parity();
    test_f16_bf16_roundtrip();
    test_mkkv_validate_numeric_bit_exact_fast_bounds();
    test_v2_mixed_parse_dequant_and_reject();
    test_proportional_rope_rebase();
    test_encode_decode_roundtrip();
    test_dequant_rope_rebase_all_quants();
    test_v120_fwht_swar_mla_and_conformance();
    test_mkkv_v2_conformance_hardening();
    test_mkkv_generic_global_and_completeness();
    test_f2_swa_and_global_rollback_scrub();
    test_scope8_over24l_and_origin_and_pins_and_hydrated_cache();
    test_mkkv_stat_verified_hydrated_first_fast_path();
    test_pld_l2_only();
    test_pld_hint_local_vs_private_guard();
    test_mkkv_cache();
    test_mkkv_provenance_and_auto_routing();
    test_mkkv_wipes_eviction_and_secondary_index();
    test_mkkv_json_meta_helpers();
    test_mkkv_cache_concurrency_tsan();
    test_mkkv_attn_sculpt_and_cite_lock();
    test_cross_engine_parity_fixes();
    printf("test_mkkv_unit: ALL PASS\n");
    return 0;
}
