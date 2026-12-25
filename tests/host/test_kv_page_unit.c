/*
 * Host sanitizer unit test (ASan + UBSan + LSan) for TriPi KV-Page Scoring (Wave 7A + Wave 7B):
 *   - csrc/tripi_kv_page.{h,c} (page extrema F16/Q8_0, GQA query pooling, scalar +
 *     ARM64 NEON box scorer, deterministic top-K full-page selection, shadow-mode
 *     per-head retained softmax mass, cross-layer Jaccard/recall overlap)
 *   - M=1 paged attention parity vs dense (budget=1.0), trailing partial pages
 *     (seq_len = 1, 15, 16, 17, 63, 64, 71), and zero padding / skipped-page
 *     leakage (portable C11 kernel on x86_64 host, PLUS direct ARM64 NEON
 *     tripi_v4_attn_run_m1_paged vs tripi_v4_attn_run when compiled with -DTRIPI_KV_PAGE_TEST_V4_ATTN).
 */

#include "tripi_kv_page.h"

#ifdef TRIPI_KV_PAGE_TEST_V4_ATTN
#include "tripi_v4_families.h"
#endif

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, fmt, ...) do { \
    if (cond) { g_pass++; } \
    else { \
        fprintf(stderr, "FAIL %s:%d: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
        g_fail++; \
    } \
} while (0)

#ifdef TRIPI_KV_PAGE_TEST_V4_ATTN
static TriPiRuntime *kvp_make_rt(int nt) {
    TriPiRuntimeConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.abi_version  = TRIPI_V4_ABI_VERSION;
    cfg.struct_size  = sizeof(cfg);
    cfg.worker_count = (uint32_t)(nt > 0 ? nt : 1);
    for (int i = 0; i < TRIPI_V4_MAX_THREADS; i++) cfg.cpu_ids[i] = -1;
    TriPiRuntime *rt = NULL;
    if (tripi_runtime_create(&cfg, &rt) != TRIPI_OK) return NULL;
    return rt;
}
#endif

/* Deterministic xorshift64* PRNG */
static uint64_t rng_next(uint64_t *st) {
    uint64_t x = *st;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *st = x;
    return x * 2685821657736338717ULL;
}

static float rng_f32(uint64_t *st, float lo, float hi) {
    double u = (double)(rng_next(st) >> 11) * (1.0 / 9007199254740992.0);
    return (float)(lo + u * (hi - lo));
}

/* Portable IEEE-754 float32 -> float16 (round-to-nearest-even) for test fixtures */
static uint16_t f32_to_f16_bits(float f) {
    uint32_t u = 0u;
    memcpy(&u, &f, sizeof(u));
    uint32_t sign = (u >> 16) & 0x8000u;
    int32_t exp = (int32_t)((u >> 23) & 0xFFu) - 127;
    uint32_t mant = u & 0x007FFFFFu;

    if (exp == 128) {
        if (mant == 0u) return (uint16_t)(sign | 0x7C00u);
        return (uint16_t)(sign | 0x7E00u | (mant >> 13));
    }
    int32_t hexp = exp + 15;
    if (hexp >= 31) return (uint16_t)(sign | 0x7C00u);
    if (hexp <= 0) {
        if (hexp < -10) return (uint16_t)sign;
        mant |= 0x00800000u;
        uint32_t shift = (uint32_t)(14 - hexp);
        uint32_t round_bit = 1u << (shift - 1u);
        uint32_t rem = mant & ((1u << shift) - 1u);
        uint32_t hmant = mant >> shift;
        if (rem > round_bit || (rem == round_bit && (hmant & 1u))) hmant++;
        return (uint16_t)(sign | hmant);
    }
    uint32_t round_bit = 0x1000u;
    uint32_t rem = mant & 0x1FFFu;
    uint32_t hmant = mant >> 13;
    if (rem > round_bit || (rem == round_bit && (hmant & 1u))) {
        hmant++;
        if (hmant == 0x0400u) {
            hmant = 0u;
            hexp++;
            if (hexp >= 31) return (uint16_t)(sign | 0x7C00u);
        }
    }
    return (uint16_t)(sign | ((uint32_t)hexp << 10) | hmant);
}

static float f16_bits_to_f32(uint16_t bits) {
    uint32_t sign = (uint32_t)(bits & 0x8000u) << 16;
    uint32_t exp  = (uint32_t)(bits >> 10) & 0x1Fu;
    uint32_t mant = (uint32_t)(bits & 0x03FFu);
    uint32_t out_bits;
    if (exp == 0u) {
        if (mant == 0u) {
            out_bits = sign;
        } else {
            uint32_t e = 127u - 14u;
            while ((mant & 0x0400u) == 0u) { mant <<= 1; e--; }
            mant &= 0x03FFu;
            out_bits = sign | (e << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        out_bits = sign | 0x7F800000u | (mant ? ((mant << 13) | 0x00400000u) : 0u);
    } else {
        out_bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &out_bits, sizeof(f));
    return f;
}

/* Portable Q8_0 head quantizer matching v4 Q8_0 KV layout (34B / 32 dims) */
static void quant_head_q8_0(const float *src, uint32_t hd, uint8_t *dst) {
    uint32_t nb = hd / 32u;
    for (uint32_t b = 0u; b < nb; b++) {
        const float *x = src + (size_t)b * 32u;
        float amax = 0.0f;
        for (uint32_t i = 0u; i < 32u; i++) {
            float a = fabsf(x[i]);
            if (a > amax) amax = a;
        }
        float d = amax / 127.0f;
        float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
        uint16_t dh = f32_to_f16_bits(d);
        memcpy(dst, &dh, 2u);
        int8_t *qs = (int8_t *)(dst + 2u);
        for (uint32_t i = 0u; i < 32u; i++) {
            long v = lrintf(x[i] * id);
            if (v > 127) v = 127;
            else if (v < -127) v = -127;
            qs[i] = (int8_t)v;
        }
        dst += 34u;
    }
}

static float dot_f16_row(const float *q, const uint16_t *k_f16, uint32_t E) {
    float acc = 0.0f;
    for (uint32_t e = 0u; e < E; e++) acc += q[e] * f16_bits_to_f32(k_f16[e]);
    return acc;
}

static float dot_q8_0_block_scaled_row(const float *q, const uint8_t *k_q8, uint32_t nkv, uint32_t hd) {
    uint32_t total_blocks = nkv * (hd / 32u);
    float total = 0.0f;
    for (uint32_t b = 0u; b < total_blocks; b++, k_q8 += 34u) {
        uint16_t dh = 0u;
        memcpy(&dh, k_q8, 2u);
        float d = f16_bits_to_f32(dh);
        const int8_t *qs = (const int8_t *)(k_q8 + 2u);
        const float *qb = q + (size_t)b * 32u;
        float s = 0.0f;
        for (uint32_t i = 0u; i < 32u; i++) s += qb[i] * (float)qs[i];
        total += d * s;
    }
    return total;
}

/* =========================================================================
 * 1. Summarize F16 & Q8_0: page lengths 1..16, invalid dims/overflow/NaN
 * ========================================================================= */
static void test_summarize_f16_and_q8_0(void) {
    uint16_t f16_buf[16 * 64];
    uint8_t  q8_buf[16 * 2 * 34];
    float kmin[64], kmax[64];
    memset(f16_buf, 0, sizeof(f16_buf));
    memset(q8_buf, 0, sizeof(q8_buf));

    /* Invalid args & overflow checks for F16 */
    CHECK(tripi_kv_page_summarize_f16(NULL, 4, 2, 32, kmin, kmax) == TRIPI_KV_PAGE_ERR_INVALID, "f16 null k");
    CHECK(tripi_kv_page_summarize_f16(f16_buf, 4, 2, 32, NULL, kmax) == TRIPI_KV_PAGE_ERR_INVALID, "f16 null kmin");
    CHECK(tripi_kv_page_summarize_f16(f16_buf, 4, 2, 32, kmin, NULL) == TRIPI_KV_PAGE_ERR_INVALID, "f16 null kmax");
    CHECK(tripi_kv_page_summarize_f16(f16_buf, 4, 2, 32, kmin, kmin) == TRIPI_KV_PAGE_ERR_INVALID, "f16 alias kmin==kmax");
    CHECK(tripi_kv_page_summarize_f16(f16_buf, 0, 2, 32, kmin, kmax) == TRIPI_KV_PAGE_ERR_INVALID, "f16 n_toks==0");
    CHECK(tripi_kv_page_summarize_f16(f16_buf, 17, 2, 32, kmin, kmax) == TRIPI_KV_PAGE_ERR_INVALID, "f16 n_toks==17");
    CHECK(tripi_kv_page_summarize_f16(f16_buf, 4, 0, 32, kmin, kmax) == TRIPI_KV_PAGE_ERR_INVALID, "f16 nkv==0");
    CHECK(tripi_kv_page_summarize_f16(f16_buf, 4, 2, 0, kmin, kmax) == TRIPI_KV_PAGE_ERR_INVALID, "f16 hd==0");
    CHECK(tripi_kv_page_summarize_f16(f16_buf, 16, UINT32_MAX, UINT32_MAX, kmin, kmax) == TRIPI_KV_PAGE_ERR_INVALID, "f16 overflow");

    /* Invalid args & overflow checks for Q8_0 */
    CHECK(tripi_kv_page_summarize_q8_0(NULL, 4, 2, 32, kmin, kmax) == TRIPI_KV_PAGE_ERR_INVALID, "q8 null k");
    CHECK(tripi_kv_page_summarize_q8_0(q8_buf, 4, 2, 32, NULL, kmax) == TRIPI_KV_PAGE_ERR_INVALID, "q8 null kmin");
    CHECK(tripi_kv_page_summarize_q8_0(q8_buf, 4, 2, 32, kmin, NULL) == TRIPI_KV_PAGE_ERR_INVALID, "q8 null kmax");
    CHECK(tripi_kv_page_summarize_q8_0(q8_buf, 4, 2, 32, kmin, kmin) == TRIPI_KV_PAGE_ERR_INVALID, "q8 alias");
    CHECK(tripi_kv_page_summarize_q8_0(q8_buf, 0, 2, 32, kmin, kmax) == TRIPI_KV_PAGE_ERR_INVALID, "q8 n_toks==0");
    CHECK(tripi_kv_page_summarize_q8_0(q8_buf, 17, 2, 32, kmin, kmax) == TRIPI_KV_PAGE_ERR_INVALID, "q8 n_toks==17");
    CHECK(tripi_kv_page_summarize_q8_0(q8_buf, 4, 0, 32, kmin, kmax) == TRIPI_KV_PAGE_ERR_INVALID, "q8 nkv==0");
    CHECK(tripi_kv_page_summarize_q8_0(q8_buf, 4, 2, 0, kmin, kmax) == TRIPI_KV_PAGE_ERR_INVALID, "q8 hd==0");
    CHECK(tripi_kv_page_summarize_q8_0(q8_buf, 4, 2, 16, kmin, kmax) == TRIPI_KV_PAGE_ERR_INVALID, "q8 hd=16 not mult 32");
    CHECK(tripi_kv_page_summarize_q8_0(q8_buf, 4, 2, 48, kmin, kmax) == TRIPI_KV_PAGE_ERR_INVALID, "q8 hd=48 not mult 32");
    CHECK(tripi_kv_page_summarize_q8_0(q8_buf, 16, UINT32_MAX, 0xFFFFFFE0u, kmin, kmax) == TRIPI_KV_PAGE_ERR_INVALID, "q8 overflow");

    /* Exact IEEE-754 F16 subnormals, signed zero, max finite, and non-finite rejection */
    uint16_t special_rows[2 * 4] = {
        0x8000u, /* -0.0 */
        0x0001u, /* +2^-24 smallest subnormal */
        0xFBFFu, /* -65504.0 */
        0x3C00u, /* +1.0 */
        0x0000u, /* +0.0 */
        0x8001u, /* -2^-24 smallest neg subnormal */
        0x7BFFu, /* +65504.0 */
        0xBC00u  /* -1.0 */
    };
    float smin[4], smax[4];
    CHECK(tripi_kv_page_summarize_f16(special_rows, 2, 1, 4, smin, smax) == TRIPI_KV_PAGE_OK, "f16 special values ok");
    CHECK(smin[0] == 0.0f && smax[0] == 0.0f, "f16 signed zero extrema");
    CHECK(fabsf(smin[1] - (-5.960464477539063e-8f)) == 0.0f &&
          fabsf(smax[1] - (+5.960464477539063e-8f)) == 0.0f, "f16 exact subnormal extrema");
    CHECK(smin[2] == -65504.0f && smax[2] == 65504.0f, "f16 exact +-65504 extrema");
    CHECK(smin[3] == -1.0f && smax[3] == 1.0f, "f16 exact +-1 extrema");

    /* Non-finite F16 (+Inf, -Inf, qNaN, sNaN) in both token 0 and token 1 */
    const uint16_t bad_f16[4] = { 0x7C00u, 0xFC00u, 0x7E00u, 0x7C01u };
    for (int bi = 0; bi < 4; bi++) {
        uint16_t r[2 * 4];
        memcpy(r, special_rows, sizeof(r));
        r[0] = bad_f16[bi];
        CHECK(tripi_kv_page_summarize_f16(r, 2, 1, 4, smin, smax) == TRIPI_KV_PAGE_ERR_NONFINITE,
              "f16 non-finite tok0 bi=%d", bi);
        memcpy(r, special_rows, sizeof(r));
        r[4 + 3] = bad_f16[bi];
        CHECK(tripi_kv_page_summarize_f16(r, 2, 1, 4, smin, smax) == TRIPI_KV_PAGE_ERR_NONFINITE,
              "f16 non-finite tok1 bi=%d", bi);
    }

    /* Non-finite Q8_0 scale dh */
    for (int bi = 0; bi < 4; bi++) {
        uint8_t blk[2 * 34];
        memset(blk, 0, sizeof(blk));
        uint16_t one = 0x3C00u;
        memcpy(blk, &one, 2u);
        memcpy(blk + 34u, &bad_f16[bi], 2u);
        CHECK(tripi_kv_page_summarize_q8_0(blk, 2, 1, 32, kmin, kmax) == TRIPI_KV_PAGE_ERR_NONFINITE,
              "q8 non-finite dh bi=%d", bi);
    }

    /* Page lengths 1..16 exact extrema for BOTH F16 and Q8_0 */
    uint64_t rng = 0x123456789ABCDEF0ULL;
    for (uint32_t n_toks = 1u; n_toks <= 16u; n_toks++) {
        const uint32_t nkv = 2u, hd = 32u, E = nkv * hd;
        float exp_min_f16[64], exp_max_f16[64];
        float exp_min_q8[64], exp_max_q8[64];
        for (uint32_t t = 0u; t < n_toks; t++) {
            float raw[64];
            for (uint32_t e = 0u; e < E; e++) {
                raw[e] = rng_f32(&rng, -8.0f, 8.0f);
                uint16_t h = f32_to_f16_bits(raw[e]);
                f16_buf[t * E + e] = h;
                float fv = f16_bits_to_f32(h);
                if (t == 0u) { exp_min_f16[e] = fv; exp_max_f16[e] = fv; }
                else {
                    if (fv < exp_min_f16[e]) exp_min_f16[e] = fv;
                    if (fv > exp_max_f16[e]) exp_max_f16[e] = fv;
                }
            }
            for (uint32_t kvh = 0u; kvh < nkv; kvh++) {
                uint8_t *dst = q8_buf + ((size_t)t * nkv + kvh) * 34u;
                quant_head_q8_0(raw + kvh * hd, hd, dst);
                uint16_t dh = 0u;
                memcpy(&dh, dst, 2u);
                float d = f16_bits_to_f32(dh);
                const int8_t *qs = (const int8_t *)(dst + 2u);
                for (uint32_t i = 0u; i < 32u; i++) {
                    float qv = (float)qs[i] * d;
                    uint32_t e = kvh * hd + i;
                    if (t == 0u) { exp_min_q8[e] = qv; exp_max_q8[e] = qv; }
                    else {
                        if (qv < exp_min_q8[e]) exp_min_q8[e] = qv;
                        if (qv > exp_max_q8[e]) exp_max_q8[e] = qv;
                    }
                }
            }
        }
        CHECK(tripi_kv_page_summarize_f16(f16_buf, n_toks, nkv, hd, kmin, kmax) == TRIPI_KV_PAGE_OK,
              "f16 n_toks=%u ok", n_toks);
        int f16_exact = 1;
        for (uint32_t e = 0u; e < E; e++) {
            if (kmin[e] != exp_min_f16[e] || kmax[e] != exp_max_f16[e]) { f16_exact = 0; break; }
        }
        CHECK(f16_exact, "f16 exact extrema n_toks=%u", n_toks);

        CHECK(tripi_kv_page_summarize_q8_0(q8_buf, n_toks, nkv, hd, kmin, kmax) == TRIPI_KV_PAGE_OK,
              "q8 n_toks=%u ok", n_toks);
        int q8_exact = 1;
        for (uint32_t e = 0u; e < E; e++) {
            if (kmin[e] != exp_min_q8[e] || kmax[e] != exp_max_q8[e]) { q8_exact = 0; break; }
        }
        CHECK(q8_exact, "q8 exact extrema n_toks=%u", n_toks);
    }
}

/* =========================================================================
 * 2. Exact box-bound verification + scorer edge cases + scalar/NEON parity
 * ========================================================================= */
static void test_scorer_and_box_bound(void) {
    uint64_t rng = 0xCAFEBABE13370001ULL;

    /* Invalid dims, n_pages==0, NaN/Inf, inverted kmin>kmax, signed zero, overflow */
    float q4[16], sum4[2 * 16], sc4[2];
    for (int i = 0; i < 16; i++) { q4[i] = 1.0f; sum4[i] = -1.0f; sum4[16 + i] = 1.0f; }
    CHECK(tripi_kv_page_score_f32(q4, NULL, 0, 1, 16, NULL) == TRIPI_KV_PAGE_OK, "score n_pages==0 ok");
    CHECK(tripi_kv_page_score_f32_scalar(q4, NULL, 0, 1, 16, NULL) == TRIPI_KV_PAGE_OK, "scalar n_pages==0 ok");
    CHECK(tripi_kv_page_score_f32(NULL, sum4, 1, 1, 16, sc4) == TRIPI_KV_PAGE_ERR_INVALID, "score null q");
    CHECK(tripi_kv_page_score_f32(q4, NULL, 1, 1, 16, sc4) == TRIPI_KV_PAGE_ERR_INVALID, "score null sum");
    CHECK(tripi_kv_page_score_f32(q4, sum4, 1, 1, 16, NULL) == TRIPI_KV_PAGE_ERR_INVALID, "score null out");
    CHECK(tripi_kv_page_score_f32(q4, sum4, 1, 0, 16, sc4) == TRIPI_KV_PAGE_ERR_INVALID, "score nkv==0");
    CHECK(tripi_kv_page_score_f32(q4, sum4, 1, 1, 0, sc4) == TRIPI_KV_PAGE_ERR_INVALID, "score hd==0");
    CHECK(tripi_kv_page_score_f32(q4, sum4, 1, UINT32_MAX, 128, sc4) == TRIPI_KV_PAGE_ERR_INVALID, "score E overflow");
    CHECK(tripi_kv_page_score_f32(q4, sum4, UINT32_MAX, 65536u, 65535u, sc4) == TRIPI_KV_PAGE_ERR_INVALID, "score bytes overflow");

    /* Signed zero: q=-0.0, kmin=+0.0, kmax=-0.0 must succeed with score == 0.0 */
    float qz[13], sumz[26], scz[1];
    for (int i = 0; i < 13; i++) {
        qz[i] = (i & 1) ? -0.0f : +0.0f;
        sumz[i] = (i & 1) ? +0.0f : -0.0f;
        sumz[13 + i] = (i & 1) ? -0.0f : +0.0f;
    }
    CHECK(tripi_kv_page_score_f32_scalar(qz, sumz, 1, 1, 13, scz) == TRIPI_KV_PAGE_OK && scz[0] == 0.0f,
          "scalar signed-zero score == 0");
    CHECK(tripi_kv_page_score_f32(qz, sumz, 1, 1, 13, scz) == TRIPI_KV_PAGE_OK && scz[0] == 0.0f,
          "dispatch signed-zero score == 0");

    /* NaN / +-Inf in q_vec, kmin, kmax (both SIMD lane 2 and scalar tail lane 12 for E=13) */
    const float bads[3] = { NAN, INFINITY, -INFINITY };
    for (int bi = 0; bi < 3; bi++) {
        float qb[13], sb[26], outb[1];
        for (int i = 0; i < 13; i++) { qb[i] = 1.0f; sb[i] = -1.0f; sb[13 + i] = 1.0f; }
        qb[12] = bads[bi];
        CHECK(tripi_kv_page_score_f32(qb, sb, 1, 1, 13, outb) == TRIPI_KV_PAGE_ERR_NONFINITE, "bad q bi=%d", bi);
        CHECK(tripi_kv_page_score_f32_scalar(qb, sb, 1, 1, 13, outb) == TRIPI_KV_PAGE_ERR_NONFINITE, "bad q scalar bi=%d", bi);

        qb[12] = 1.0f;
        sb[2] = bads[bi]; /* inside SIMD body */
        CHECK(tripi_kv_page_score_f32(qb, sb, 1, 1, 13, outb) == TRIPI_KV_PAGE_ERR_NONFINITE, "bad kmin simd bi=%d", bi);
        sb[2] = -1.0f;
        sb[13 + 12] = bads[bi]; /* inside scalar tail */
        CHECK(tripi_kv_page_score_f32(qb, sb, 1, 1, 13, outb) == TRIPI_KV_PAGE_ERR_NONFINITE, "bad kmax tail bi=%d", bi);
    }

    /* Inverted kmin > kmax in SIMD body AND in scalar tail */
    {
        float qi[13], si[26], outi[1];
        for (int i = 0; i < 13; i++) { qi[i] = 1.0f; si[i] = -1.0f; si[13 + i] = 1.0f; }
        si[3] = 2.0f; si[13 + 3] = 1.0f;
        CHECK(tripi_kv_page_score_f32(qi, si, 1, 1, 13, outi) == TRIPI_KV_PAGE_ERR_CORRUPT, "inverted simd");
        CHECK(tripi_kv_page_score_f32_scalar(qi, si, 1, 1, 13, outi) == TRIPI_KV_PAGE_ERR_CORRUPT, "inverted scalar");
        si[3] = -1.0f;
        si[12] = 0.5f; si[13 + 12] = 0.499f;
        CHECK(tripi_kv_page_score_f32(qi, si, 1, 1, 13, outi) == TRIPI_KV_PAGE_ERR_CORRUPT, "inverted tail");
    }

    /* Accumulation overflow fail-closed */
    {
        float qo[16], so[32], outo[1];
        for (int i = 0; i < 16; i++) { qo[i] = 1.0e20f; so[i] = -1.0e20f; so[16 + i] = 1.0e20f; }
        CHECK(tripi_kv_page_score_f32(qo, so, 1, 1, 16, outo) == TRIPI_KV_PAGE_ERR_CORRUPT, "score mul overflow");
        CHECK(tripi_kv_page_score_f32_scalar(qo, so, 1, 1, 16, outo) == TRIPI_KV_PAGE_ERR_CORRUPT, "score mul overflow scalar");

        for (int i = 0; i < 16; i++) { qo[i] = 1.0e38f; so[i] = -2.0f; so[16 + i] = 2.0f; }
        CHECK(tripi_kv_page_score_f32(qo, so, 1, 1, 16, outo) == TRIPI_KV_PAGE_ERR_CORRUPT, "score acc overflow");
    }

    /* Exact box-bound verification for supplied q_vec on F16 & Q8_0 across varying E */
    const uint32_t test_dims[][2] = { {1, 32}, {4, 128}, {2, 64} };
    for (size_t ci = 0; ci < sizeof(test_dims) / sizeof(test_dims[0]); ci++) {
        const uint32_t nkv = test_dims[ci][0], hd = test_dims[ci][1], E = nkv * hd;
        const uint32_t n_pages = 12u;
        float *q_vec = (float *)malloc(E * sizeof(float));
        float *sum_f16 = (float *)malloc((size_t)n_pages * 2u * E * sizeof(float));
        float *sum_q8  = (float *)malloc((size_t)n_pages * 2u * E * sizeof(float));
        float *sc_f16_s = (float *)malloc(n_pages * sizeof(float));
        float *sc_f16_d = (float *)malloc(n_pages * sizeof(float));
        float *sc_q8_s  = (float *)malloc(n_pages * sizeof(float));
        float *sc_q8_d  = (float *)malloc(n_pages * sizeof(float));
        float *max_dot_f16 = (float *)malloc(n_pages * sizeof(float));
        float *max_dot_q8  = (float *)malloc(n_pages * sizeof(float));
        uint16_t *page_f16 = (uint16_t *)malloc(16u * E * sizeof(uint16_t));
        size_t q8_rb = (size_t)nkv * (size_t)(hd / 32u) * 34u;
        uint8_t *page_q8 = (uint8_t *)malloc(16u * q8_rb);
        float *raw = (float *)malloc(E * sizeof(float));

        for (uint32_t e = 0u; e < E; e++) q_vec[e] = rng_f32(&rng, -2.0f, 2.0f);

        for (uint32_t p = 0u; p < n_pages; p++) {
            uint32_t nt = (p == 0u) ? 1u : ((p == n_pages - 1u) ? 7u : 16u);
            float md_f16 = -INFINITY, md_q8 = -INFINITY;
            for (uint32_t t = 0u; t < nt; t++) {
                for (uint32_t e = 0u; e < E; e++) {
                    raw[e] = rng_f32(&rng, -3.0f, 3.0f);
                    page_f16[t * E + e] = f32_to_f16_bits(raw[e]);
                }
                for (uint32_t kvh = 0u; kvh < nkv; kvh++) {
                    quant_head_q8_0(raw + (size_t)kvh * hd, hd,
                                    page_q8 + (size_t)t * q8_rb + (size_t)kvh * (size_t)(hd / 32u) * 34u);
                }
                float df = dot_f16_row(q_vec, page_f16 + (size_t)t * E, E);
                float dq = dot_q8_0_block_scaled_row(q_vec, page_q8 + (size_t)t * q8_rb, nkv, hd);
                if (df > md_f16) md_f16 = df;
                if (dq > md_q8)  md_q8  = dq;
            }
            max_dot_f16[p] = md_f16;
            max_dot_q8[p]  = md_q8;
            CHECK(tripi_kv_page_summarize_f16(page_f16, nt, nkv, hd,
                    sum_f16 + (size_t)p * 2u * E, sum_f16 + (size_t)p * 2u * E + E) == TRIPI_KV_PAGE_OK,
                  "summarize f16 p=%u", p);
            CHECK(tripi_kv_page_summarize_q8_0(page_q8, nt, nkv, hd,
                    sum_q8 + (size_t)p * 2u * E, sum_q8 + (size_t)p * 2u * E + E) == TRIPI_KV_PAGE_OK,
                  "summarize q8 p=%u", p);
        }

        CHECK(tripi_kv_page_score_f32_scalar(q_vec, sum_f16, n_pages, nkv, hd, sc_f16_s) == TRIPI_KV_PAGE_OK, "score f16 scalar");
        CHECK(tripi_kv_page_score_f32(q_vec, sum_f16, n_pages, nkv, hd, sc_f16_d) == TRIPI_KV_PAGE_OK, "score f16 dispatch");
        CHECK(tripi_kv_page_score_f32_scalar(q_vec, sum_q8, n_pages, nkv, hd, sc_q8_s) == TRIPI_KV_PAGE_OK, "score q8 scalar");
        CHECK(tripi_kv_page_score_f32(q_vec, sum_q8, n_pages, nkv, hd, sc_q8_d) == TRIPI_KV_PAGE_OK, "score q8 dispatch");

        for (uint32_t p = 0u; p < n_pages; p++) {
            float tol_f16 = 1e-4f * (fabsf(sc_f16_s[p]) + 1.0f);
            float tol_q8  = 2e-4f * (fabsf(sc_q8_s[p]) + 1.0f);
            CHECK(sc_f16_s[p] >= max_dot_f16[p] - tol_f16, "f16 box bound p=%u (sc=%g md=%g)", p, sc_f16_s[p], max_dot_f16[p]);
            CHECK(sc_q8_s[p]  >= max_dot_q8[p]  - tol_q8,  "q8 box bound p=%u (sc=%g md=%g)", p, sc_q8_s[p], max_dot_q8[p]);
            CHECK(fabsf(sc_f16_s[p] - sc_f16_d[p]) <= tol_f16, "f16 scalar vs dispatch parity p=%u", p);
            CHECK(fabsf(sc_q8_s[p]  - sc_q8_d[p])  <= tol_q8,  "q8 scalar vs dispatch parity p=%u", p);
            if (p == 0u) {
                /* 1-token page: box score must equal true dot product within FP32 ULP tol */
                CHECK(fabsf(sc_f16_s[p] - max_dot_f16[p]) <= tol_f16, "f16 1-tok exact equality");
                CHECK(fabsf(sc_q8_s[p]  - max_dot_q8[p])  <= tol_q8,  "q8 1-tok exact equality");
            }
        }

        free(q_vec); free(sum_f16); free(sum_q8);
        free(sc_f16_s); free(sc_f16_d); free(sc_q8_s); free(sc_q8_d);
        free(max_dot_f16); free(max_dot_q8);
        free(page_f16); free(page_q8); free(raw);
    }

    /* Scalar vs dispatch parity on tail-heavy and large E (>4096 heap mask path on ARM64) */
    const uint32_t tail_Es[] = { 1u, 7u, 8u, 13u, 515u, 4104u };
    for (size_t ti = 0; ti < sizeof(tail_Es) / sizeof(tail_Es[0]); ti++) {
        uint32_t E = tail_Es[ti];
        float *qv = (float *)malloc(E * sizeof(float));
        float *sm = (float *)malloc(2u * 2u * E * sizeof(float));
        float ss[2], sd[2];
        for (uint32_t e = 0u; e < E; e++) {
            qv[e] = rng_f32(&rng, -2.0f, 2.0f);
            for (uint32_t p = 0u; p < 2u; p++) {
                float a = rng_f32(&rng, -2.0f, 2.0f);
                float b = rng_f32(&rng, -2.0f, 2.0f);
                sm[p * 2u * E + e]     = (a < b) ? a : b;
                sm[p * 2u * E + E + e] = (a < b) ? b : a;
            }
        }
        CHECK(tripi_kv_page_score_f32_scalar(qv, sm, 2, 1, E, ss) == TRIPI_KV_PAGE_OK, "tail scalar E=%u", E);
        CHECK(tripi_kv_page_score_f32(qv, sm, 2, 1, E, sd) == TRIPI_KV_PAGE_OK, "tail dispatch E=%u", E);
        for (int p = 0; p < 2; p++) {
            float tol = 1e-4f * (fabsf(ss[p]) + 1.0f);
            CHECK(fabsf(ss[p] - sd[p]) <= tol, "tail parity E=%u p=%d (%g vs %g)", E, p, ss[p], sd[p]);
        }
        free(qv); free(sm);
    }
}

/* =========================================================================
 * 3. GQA pooling + opposing query heads cancellation & shadow mass detection
 * ========================================================================= */
static void test_gqa_pooling_and_opposing_heads(void) {
    float q_bad[8] = {0}, qp[4] = {0};
    CHECK(tripi_kv_page_pool_query_gqa_m1(NULL, 2, 1, 4, qp) == TRIPI_KV_PAGE_ERR_INVALID, "pool null q");
    CHECK(tripi_kv_page_pool_query_gqa_m1(q_bad, 2, 1, 4, NULL) == TRIPI_KV_PAGE_ERR_INVALID, "pool null out");
    CHECK(tripi_kv_page_pool_query_gqa_m1(q_bad, 0, 1, 4, qp) == TRIPI_KV_PAGE_ERR_INVALID, "pool nh==0");
    CHECK(tripi_kv_page_pool_query_gqa_m1(q_bad, 2, 0, 4, qp) == TRIPI_KV_PAGE_ERR_INVALID, "pool nkv==0");
    CHECK(tripi_kv_page_pool_query_gqa_m1(q_bad, 2, 1, 0, qp) == TRIPI_KV_PAGE_ERR_INVALID, "pool hd==0");
    CHECK(tripi_kv_page_pool_query_gqa_m1(q_bad, 5, 2, 4, qp) == TRIPI_KV_PAGE_ERR_INVALID, "pool nh mod nkv != 0");
    CHECK(tripi_kv_page_pool_query_gqa_m1(q_bad, UINT32_MAX, 1, 128, qp) == TRIPI_KV_PAGE_ERR_INVALID, "pool overflow");

    /* Non-finite input */
    q_bad[3] = NAN;
    CHECK(tripi_kv_page_pool_query_gqa_m1(q_bad, 2, 1, 4, qp) == TRIPI_KV_PAGE_ERR_NONFINITE, "pool NaN");
    q_bad[3] = INFINITY;
    CHECK(tripi_kv_page_pool_query_gqa_m1(q_bad, 2, 1, 4, qp) == TRIPI_KV_PAGE_ERR_NONFINITE, "pool +Inf");

    /* Pooling FP32 accumulation overflow fail-closed */
    float q_ovf[8] = { 3.0e38f, 0, 0, 0, 3.0e38f, 0, 0, 0 };
    CHECK(tripi_kv_page_pool_query_gqa_m1(q_ovf, 2, 1, 4, qp) == TRIPI_KV_PAGE_ERR_CORRUPT, "pool sum overflow");

    /* Opposing GQA query heads counterexample (docs/KV_PAGE_SCORING.md §3.1):
     * NH=2, NKV=1, HD=32: q0[0] = +100, q1[0] = -100, q0[1] = q1[1] = +1.
     * Page 2 (needle) has k[0] = +1, k[1] = 0 -> head 0 logit = +100*scale, head 1 = -100*scale,
     *   but q_pool[0] == 0 so pooled heuristic score == 0!
     * Distractor pages have k[0] = 0, k[1] = +2 -> pooled heuristic score == +2 > 0!
     * Selecting budget=0.25 with pins 1/1 drops page 2; shadow mode MUST detect head 0 collapse! */
    const uint32_t nh = 2u, nkv = 1u, hd = 32u;
    const uint32_t n_full = 8u, seq_len = n_full * 16u + 3u;
    const float scale = 1.0f / sqrtf((float)hd);
    float q_opp[2 * 32];
    memset(q_opp, 0, sizeof(q_opp));
    q_opp[0] = +100.0f; q_opp[1] = +1.0f;
    q_opp[32] = -100.0f; q_opp[33] = +1.0f;

    float q_pool[32];
    CHECK(tripi_kv_page_pool_query_gqa_m1(q_opp, nh, nkv, hd, q_pool) == TRIPI_KV_PAGE_OK, "opposing pool ok");
    CHECK(q_pool[0] == 0.0f && q_pool[1] == 1.0f, "opposing heads cancel exactly in dim 0");

    uint16_t *k_f16 = (uint16_t *)calloc((size_t)seq_len * hd, sizeof(uint16_t));
    for (uint32_t t = 0u; t < seq_len; t++) {
        uint32_t pid = t / 16u;
        if (pid == 2u) {
            k_f16[(size_t)t * hd + 0u] = f32_to_f16_bits(1.0f);
            k_f16[(size_t)t * hd + 1u] = f32_to_f16_bits(0.0f);
        } else {
            k_f16[(size_t)t * hd + 0u] = f32_to_f16_bits(0.0f);
            k_f16[(size_t)t * hd + 1u] = f32_to_f16_bits(2.0f);
        }
    }

    float summaries[8 * 2 * 32];
    for (uint32_t p = 0u; p < n_full; p++) {
        CHECK(tripi_kv_page_summarize_f16(
                k_f16 + (size_t)p * 16u * hd, 16u, nkv, hd,
                summaries + (size_t)p * 64u, summaries + (size_t)p * 64u + 32u) == TRIPI_KV_PAGE_OK,
              "opposing summarize p=%u", p);
    }
    float scores[8];
    CHECK(tripi_kv_page_score_f32(q_pool, summaries, n_full, nkv, hd, scores) == TRIPI_KV_PAGE_OK, "opposing score ok");
    CHECK(scores[2] == 0.0f && scores[3] == 2.0f, "needle page scores 0 < distractor 2 (proving heuristic cancellation)");

    uint32_t sel[8];
    TriPiKvPageSelectStats st;
    CHECK(tripi_kv_page_select_full(scores, n_full, 0.375f, 1u, 1u, sel, 8u, &st) == TRIPI_KV_PAGE_OK, "opposing select ok");
    CHECK(st.n_selected == 3u, "opposing selected 3 of 8 pages");
    int needle_kept = 0;
    for (uint32_t i = 0u; i < st.n_selected; i++) if (sel[i] == 2u) needle_kept = 1;
    CHECK(!needle_kept, "heuristic drops cancelled needle page 2");

    float per_head[2];
    TriPiKvPageRetainedMass rm;
    CHECK(tripi_kv_page_measure_retained_mass(
            q_opp, k_f16, 0, seq_len, nh, nkv, hd, scale,
            sel, st.n_selected, per_head, &rm) == TRIPI_KV_PAGE_OK, "shadow retained mass ok");
    CHECK(rm.worst_head == 0u, "shadow catches worst_head == 0 (got %u)", rm.worst_head);
    CHECK(per_head[0] < 1e-4f && rm.min_mass < 1e-4f,
          "shadow detects catastrophic head-0 mass drop (h0=%g h1=%g)", per_head[0], per_head[1]);
    CHECK(per_head[1] > 0.35f, "head 1 retains substantial mass (%g)", per_head[1]);

    /* Cross-check against tripi_kv_page_measure_retained_mass_logits */
    float *dense_logits = (float *)malloc((size_t)nh * seq_len * sizeof(float));
    for (uint32_t h = 0u; h < nh; h++) {
        for (uint32_t t = 0u; t < seq_len; t++) {
            dense_logits[(size_t)h * seq_len + t] = dot_f16_row(q_opp + h * hd, k_f16 + t * hd, hd) * scale;
        }
    }
    TriPiKvPageRetainedMass rm_l;
    float per_head_l[2];
    CHECK(tripi_kv_page_measure_retained_mass_logits(dense_logits, nh, seq_len, sel, st.n_selected, per_head_l, &rm_l) == TRIPI_KV_PAGE_OK,
          "retained mass logits ok");
    CHECK(fabsf(rm.min_mass - rm_l.min_mass) < 1e-6f &&
          fabsf(rm.p5_mass - rm_l.p5_mass) < 1e-6f &&
          fabsf(rm.median_mass - rm_l.median_mass) < 1e-6f &&
          fabsf(rm.mean_mass - rm_l.mean_mass) < 1e-6f,
          "retained mass KV vs logits exact parity");

    /* Full selection must yield mass == 1.0f */
    uint32_t all_pages[8] = {0, 1, 2, 3, 4, 5, 6, 7};
    CHECK(tripi_kv_page_measure_retained_mass(
            q_opp, k_f16, 0, seq_len, nh, nkv, hd, scale,
            all_pages, n_full, NULL, &rm) == TRIPI_KV_PAGE_OK &&
          fabsf(rm.min_mass - 1.0f) < 1e-6f && fabsf(rm.median_mass - 1.0f) < 1e-6f,
          "full selection retains 1.0 mass");

    /* Trailing partial page retained even when n_selected_full == 0 */
    CHECK(tripi_kv_page_measure_retained_mass(
            q_opp, k_f16, 0, seq_len, nh, nkv, hd, scale,
            NULL, 0u, per_head, &rm) == TRIPI_KV_PAGE_OK &&
          rm.n_tail_tokens == 3u && per_head[1] > 0.0f,
          "trailing partial page retained with 0 full pages");

    free(k_f16);
    free(dense_logits);
}

/* =========================================================================
 * 4. Deterministic top-K selection + full-sort reference parity + overlap
 * ========================================================================= */
typedef struct { float score; uint32_t id; } RefRank;
static int cmp_ref_rank(const void *a, const void *b) {
    const RefRank *ra = (const RefRank *)a;
    const RefRank *rb = (const RefRank *)b;
    if (ra->score > rb->score) return -1;
    if (ra->score < rb->score) return +1;
    if (ra->id < rb->id) return -1;
    if (ra->id > rb->id) return +1;
    return 0;
}
static int cmp_u32(const void *a, const void *b) {
    uint32_t xa = *(const uint32_t *)a, xb = *(const uint32_t *)b;
    return (xa > xb) - (xa < xb);
}

static void test_selection_and_overlap(void) {
    TriPiKvPageSelectStats st;
    uint32_t out[64];

    /* Empty full pages */
    CHECK(tripi_kv_page_select_full(NULL, 0u, 0.20f, 4u, 8u, NULL, 0u, &st) == TRIPI_KV_PAGE_OK &&
          st.n_full_pages == 0u && st.n_selected == 0u && st.effective_selected_frac == 0.0f,
          "select n_full==0");

    /* Invalid budgets */
    float s4[4] = { 1.0f, 2.0f, 3.0f, 4.0f };
    CHECK(tripi_kv_page_select_full(s4, 4u, -0.01f, 0u, 0u, out, 4u, &st) == TRIPI_KV_PAGE_ERR_INVALID, "budget < 0");
    CHECK(tripi_kv_page_select_full(s4, 4u, 1.01f, 0u, 0u, out, 4u, &st) == TRIPI_KV_PAGE_ERR_INVALID, "budget > 1");
    CHECK(tripi_kv_page_select_full(s4, 4u, NAN, 0u, 0u, out, 4u, &st) == TRIPI_KV_PAGE_ERR_INVALID, "budget NaN");
    CHECK(tripi_kv_page_select_full(s4, 4u, INFINITY, 0u, 0u, out, 4u, &st) == TRIPI_KV_PAGE_ERR_INVALID, "budget +Inf");
    CHECK(tripi_kv_page_select_full(NULL, 4u, 0.5f, 0u, 0u, out, 4u, &st) == TRIPI_KV_PAGE_ERR_INVALID, "scores NULL");
    CHECK(tripi_kv_page_select_full(s4, 4u, 0.5f, 0u, 0u, out, 1u, &st) == TRIPI_KV_PAGE_ERR_INVALID, "out_cap too small");

    /* NaN/Inf scores rejected EVEN when budget==1.0 or all pages pinned */
    float s_bad[4] = { 1.0f, NAN, 3.0f, 4.0f };
    CHECK(tripi_kv_page_select_full(s_bad, 4u, 1.0f, 4u, 4u, out, 4u, &st) == TRIPI_KV_PAGE_ERR_NONFINITE, "NaN score rejected at b=1");
    s_bad[1] = -INFINITY;
    CHECK(tripi_kv_page_select_full(s_bad, 4u, 0.0f, 4u, 4u, out, 4u, &st) == TRIPI_KV_PAGE_ERR_NONFINITE, "-Inf score rejected when all pinned");

    /* Exact docs/KV_PAGE_SCORING.md §3.4 case: 32 pages, sink=4, recent=8, budget=0.20 -> 12/32 = 37.5% */
    float s32[32];
    for (int i = 0; i < 32; i++) s32[i] = -10.0f - (float)i; /* all negative */
    CHECK(tripi_kv_page_select_full(s32, 32u, 0.20f, 4u, 8u, out, 32u, &st) == TRIPI_KV_PAGE_OK, "32p budget<pins ok");
    CHECK(st.n_full_pages == 32u && st.n_pinned_unique == 12u && st.n_selected == 12u &&
          fabsf(st.requested_budget - 0.20f) < 1e-6f && fabsf(st.effective_selected_frac - 0.375f) < 1e-6f,
          "32p effective_selected_frac == 0.375 (got %g)", st.effective_selected_frac);
    const uint32_t exp_32[12] = { 0,1,2,3, 24,25,26,27,28,29,30,31 };
    CHECK(memcmp(out, exp_32, sizeof(exp_32)) == 0, "32p mandatory pins exact");

    /* Overlapping sink & recent pins: 10 pages, sink=6, recent=6 -> deduplicated 10 unique */
    CHECK(tripi_kv_page_select_full(s32, 10u, 0.10f, 6u, 6u, out, 10u, &st) == TRIPI_KV_PAGE_OK &&
          st.n_pinned_unique == 10u && st.n_selected == 10u && st.effective_selected_frac == 1.0f,
          "overlapping pins deduplicated");
    for (uint32_t i = 0u; i < 10u; i++) CHECK(out[i] == i, "overlapping pin id %u", i);

    /* budget == 0.0 with 0/0 pins -> 0 selected */
    CHECK(tripi_kv_page_select_full(s32, 10u, 0.0f, 0u, 0u, NULL, 0u, &st) == TRIPI_KV_PAGE_OK &&
          st.n_selected == 0u && st.effective_selected_frac == 0.0f,
          "budget=0 pins=0 selects 0");

    /* Deterministic tie-breaking (all equal negative scores and +-0.0 ties) */
    float s_tie[12];
    for (int i = 0; i < 12; i++) s_tie[i] = (i & 1) ? -0.0f : +0.0f;
    CHECK(tripi_kv_page_select_full(s_tie, 12u, 0.5f, 1u, 1u, out, 12u, &st) == TRIPI_KV_PAGE_OK && st.n_selected == 6u,
          "tie-break ok");
    const uint32_t exp_tie[6] = { 0, 1, 2, 3, 4, 11 }; /* sink 0, lowest unpinned {1,2,3,4}, recent 11 */
    CHECK(memcmp(out, exp_tie, sizeof(exp_tie)) == 0, "deterministic tie-break (smaller page_id wins)");

    /* Randomized full-sort reference parity (200 trials + 1 large heap-alloc trial n=5000) */
    uint64_t rng = 0xDEAD0000BEEF5555ULL;
    for (int trial = 0; trial < 201; trial++) {
        uint32_t n = (trial == 200) ? 5000u : (1u + (uint32_t)(rng_next(&rng) % 250u));
        uint32_t sink = (trial == 200) ? 4u : (uint32_t)(rng_next(&rng) % 16u);
        uint32_t rec  = (trial == 200) ? 8u : (uint32_t)(rng_next(&rng) % 16u);
        float budget  = (trial == 200) ? 0.50f : rng_f32(&rng, 0.0f, 1.0f);
        float *sc = (float *)malloc((size_t)n * sizeof(float));
        uint32_t *got = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
        uint32_t *ref = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
        RefRank *unp = (RefRank *)malloc((size_t)n * sizeof(RefRank));

        int tie_mode = (trial % 4 == 0);
        int neg_mode = (trial % 4 == 1);
        for (uint32_t i = 0u; i < n; i++) {
            if (tie_mode) sc[i] = (float)((int)(rng_next(&rng) % 7u) - 3);
            else if (neg_mode) sc[i] = rng_f32(&rng, -1000.0f, -0.001f);
            else sc[i] = rng_f32(&rng, -50.0f, 50.0f);
        }

        TriPiKvPageSelectStats tst;
        int rc = tripi_kv_page_select_full(sc, n, budget, sink, rec, got, n, &tst);
        CHECK(rc == TRIPI_KV_PAGE_OK, "rand select trial=%d", trial);

        /* Independent full-sort reference */
        uint32_t sink_end = (sink < n) ? sink : n;
        uint32_t rec_beg  = (rec < n) ? (n - rec) : 0u;
        uint32_t n_pin = 0u, n_unp = 0u;
        for (uint32_t p = 0u; p < n; p++) {
            if (p < sink_end || p >= rec_beg) ref[n_pin++] = p;
            else { unp[n_unp].score = sc[p]; unp[n_unp].id = p; n_unp++; }
        }
        qsort(unp, n_unp, sizeof(RefRank), cmp_ref_rank);
        uint32_t k_tgt = (budget >= 1.0f) ? n : ((budget > 0.0f) ? (uint32_t)ceilf(budget * (float)n) : 0u);
        if (k_tgt > n) k_tgt = n;
        uint32_t n_sel = (k_tgt > n_pin) ? k_tgt : n_pin;
        uint32_t k_ext = n_sel - n_pin;
        for (uint32_t i = 0u; i < k_ext; i++) ref[n_pin + i] = unp[i].id;
        qsort(ref, n_sel, sizeof(uint32_t), cmp_u32);

        int match = (tst.n_selected == n_sel && tst.n_pinned_unique == n_pin);
        for (uint32_t i = 0u; match && i < n_sel; i++) {
            if (got[i] != ref[i]) match = 0;
            if (i > 0u && got[i] <= got[i - 1u]) match = 0;
        }
        CHECK(match, "full-sort reference parity trial=%d (n=%u b=%.3f)", trial, n, budget);

        free(sc); free(got); free(ref); free(unp);
    }

    /* Cross-layer Jaccard / overlap diagnostics */
    TriPiKvPageOverlapStats ov;
    const uint32_t a[4] = { 0, 2, 4, 6 };
    const uint32_t b[4] = { 2, 3, 6, 7 };
    const uint32_t bad_unsorted[3] = { 1, 5, 3 };
    const uint32_t bad_dup[3] = { 1, 2, 2 };
    CHECK(tripi_kv_page_overlap(NULL, 0u, NULL, 0u, &ov) == TRIPI_KV_PAGE_OK &&
          ov.n_intersection == 0u && ov.n_union == 0u && ov.jaccard == 1.0f && ov.recall_a_in_b == 1.0f,
          "overlap empty/empty");
    CHECK(tripi_kv_page_overlap(a, 4u, a, 4u, &ov) == TRIPI_KV_PAGE_OK &&
          ov.n_intersection == 4u && ov.n_union == 4u && ov.jaccard == 1.0f && ov.recall_a_in_b == 1.0f,
          "overlap identical");
    CHECK(tripi_kv_page_overlap(a, 4u, b, 4u, &ov) == TRIPI_KV_PAGE_OK &&
          ov.n_intersection == 2u && ov.n_union == 6u &&
          fabsf(ov.jaccard - (1.0f / 3.0f)) < 1e-6f && fabsf(ov.recall_a_in_b - 0.5f) < 1e-6f,
          "overlap partial");
    CHECK(tripi_kv_page_overlap(bad_unsorted, 3u, b, 4u, &ov) == TRIPI_KV_PAGE_ERR_INVALID, "overlap unsorted rejected");
    CHECK(tripi_kv_page_overlap(a, 4u, bad_dup, 3u, &ov) == TRIPI_KV_PAGE_ERR_INVALID, "overlap duplicate rejected");
    CHECK(tripi_kv_page_overlap(a, 4u, b, 4u, NULL) == TRIPI_KV_PAGE_ERR_INVALID, "overlap null out");
}

/* =========================================================================
 * 5. Paged M=1 attention parity (budget=1.0 vs dense), trailing partial
 *    pages (seq_len = 1, 15, 16, 17, 63, 64, 71), zero padding/skip leakage!
 * ========================================================================= */
static void ref_dense_m1_attn_tokens(
    const float *q_all, const void *k_cache, const void *v_cache, int kv_type,
    uint32_t nh, uint32_t nkv, uint32_t hd, float scale,
    const uint32_t *tok_ids, uint32_t n_toks, float *out_all
) {
    const uint32_t gqa = nh / nkv;
    const size_t kv_hb = (kv_type == 1) ? ((size_t)(hd / 32u) * 34u) : ((size_t)hd * sizeof(uint16_t));
    const size_t kv_rb = (size_t)nkv * kv_hb;
    const uint8_t *k_base = (const uint8_t *)k_cache;
    const uint8_t *v_base = (const uint8_t *)v_cache;
    double *logits = (double *)malloc((size_t)n_toks * sizeof(double));
    double *acc = (double *)malloc((size_t)hd * sizeof(double));

    for (uint32_t h = 0u; h < nh; h++) {
        const uint32_t kvh = h / gqa;
        const float *qh = q_all + (size_t)h * hd;
        double max_s = -INFINITY;
        for (uint32_t i = 0u; i < n_toks; i++) {
            const uint8_t *kh = k_base + (size_t)tok_ids[i] * kv_rb + (size_t)kvh * kv_hb;
            float dot = (kv_type == 0)
                ? dot_f16_row(qh, (const uint16_t *)kh, hd)
                : dot_q8_0_block_scaled_row(qh, kh, 1u, hd);
            double s = (double)(dot * scale);
            logits[i] = s;
            if (s > max_s) max_s = s;
        }
        double z = 0.0;
        memset(acc, 0, (size_t)hd * sizeof(double));
        for (uint32_t i = 0u; i < n_toks; i++) {
            double w = exp(logits[i] - max_s);
            z += w;
            const uint8_t *vh = v_base + (size_t)tok_ids[i] * kv_rb + (size_t)kvh * kv_hb;
            if (kv_type == 0) {
                const uint16_t *v16 = (const uint16_t *)vh;
                for (uint32_t d = 0u; d < hd; d++) acc[d] += w * (double)f16_bits_to_f32(v16[d]);
            } else {
                uint32_t nb = hd / 32u;
                for (uint32_t b = 0u; b < nb; b++, vh += 34u) {
                    uint16_t dh = 0u;
                    memcpy(&dh, vh, 2u);
                    double wd = w * (double)f16_bits_to_f32(dh);
                    const int8_t *qs = (const int8_t *)(vh + 2u);
                    for (uint32_t j = 0u; j < 32u; j++) acc[b * 32u + j] += wd * (double)qs[j];
                }
            }
        }
        float *oh = out_all + (size_t)h * hd;
        for (uint32_t d = 0u; d < hd; d++) oh[d] = (float)(acc[d] / z);
    }
    free(logits);
    free(acc);
}

/* Portable C11 paged M=1 attention kernel mirroring tripi_v4_attn_run_m1_paged() tile-by-tile
 * (always tested on x86_64 host; with -DTRIPI_KV_PAGE_TEST_V4_ATTN we ALSO test tripi_v4_attn_run_m1_paged!) */
static int portable_paged_m1_attn(
    const float *q_all, const void *k_cache, const void *v_cache, float *out_all,
    uint32_t nh, uint32_t nkv, uint32_t hd, uint32_t pos0, float scale, int kv_type,
    const uint32_t *selected_full_pages, uint32_t n_selected_full
) {
    if (!q_all || !k_cache || !v_cache || !out_all) return -1;
    if (nh == 0u || nkv == 0u || (nh % nkv) != 0u || hd == 0u || (hd & 7u) != 0u) return -1;
    if (kv_type != 0 && kv_type != 1) return -1;
    if (kv_type == 1 && (hd % 32u) != 0u) return -1;

    const uint32_t seq_len = pos0 + 1u;
    const uint32_t n_full = seq_len / 16u;
    const uint32_t tail_beg = n_full * 16u;
    const uint32_t tail_len = seq_len - tail_beg;
    if (n_selected_full > 0u && !selected_full_pages) return -1;
    if (n_selected_full > n_full) return -1;
    for (uint32_t i = 0u; i < n_selected_full; i++) {
        if (selected_full_pages[i] >= n_full) return -1;
        if (i > 0u && selected_full_pages[i] <= selected_full_pages[i - 1u]) return -1;
    }
    const uint32_t full_toks = n_selected_full * 16u;
    const uint32_t total_kv = full_toks + tail_len;
    if (total_kv == 0u) return -1;

    const uint32_t gqa = nh / nkv;
    const size_t kv_hb = (kv_type == 1) ? ((size_t)(hd / 32u) * 34u) : ((size_t)hd * sizeof(uint16_t));
    const size_t kv_rb = (size_t)nkv * kv_hb;
    const uint8_t *k_base = (const uint8_t *)k_cache;
    const uint8_t *v_base = (const uint8_t *)v_cache;
    float tile_sc[128];

    for (uint32_t h = 0u; h < nh; h++) {
        const uint32_t kvh = h / gqa;
        const float *qh = q_all + (size_t)h * hd;
        float *oh = out_all + (size_t)h * hd;
        memset(oh, 0, (size_t)hd * sizeof(float));
        float m_run = -1e30f, l_run = 0.0f;

        for (uint32_t kb = 0u; kb < total_kv; kb += 128u) {
            uint32_t ke = (kb + 128u < total_kv) ? (kb + 128u) : total_kv;
            uint32_t tlen = ke - kb;
            float tmx = -1e30f;
            for (uint32_t i = 0u; i < tlen; i++) {
                uint32_t idx = kb + i;
                uint32_t kpos = (idx < full_toks)
                    ? (selected_full_pages[idx >> 4] * 16u + (idx & 15u))
                    : (tail_beg + (idx - full_toks));
                const uint8_t *kh = k_base + (size_t)kpos * kv_rb + (size_t)kvh * kv_hb;
                float s = ((kv_type == 0)
                    ? dot_f16_row(qh, (const uint16_t *)kh, hd)
                    : dot_q8_0_block_scaled_row(qh, kh, 1u, hd)) * scale;
                tile_sc[i] = s;
                if (s > tmx) tmx = s;
            }
            float new_m = (tmx > m_run) ? tmx : m_run;
            if (l_run > 0.0f && new_m > m_run) {
                float alpha = expf(m_run - new_m);
                l_run *= alpha;
                for (uint32_t d = 0u; d < hd; d++) oh[d] *= alpha;
            }
            float tsum = 0.0f;
            for (uint32_t i = 0u; i < tlen; i++) {
                float e = expf(tile_sc[i] - new_m);
                tile_sc[i] = e;
                tsum += e;
            }
            m_run = new_m;
            l_run += tsum;
            for (uint32_t i = 0u; i < tlen; i++) {
                float w = tile_sc[i];
                if (w < 1e-12f) continue;
                uint32_t idx = kb + i;
                uint32_t kpos = (idx < full_toks)
                    ? (selected_full_pages[idx >> 4] * 16u + (idx & 15u))
                    : (tail_beg + (idx - full_toks));
                const uint8_t *vh = v_base + (size_t)kpos * kv_rb + (size_t)kvh * kv_hb;
                if (kv_type == 0) {
                    const uint16_t *v16 = (const uint16_t *)vh;
                    for (uint32_t d = 0u; d < hd; d++) oh[d] += w * f16_bits_to_f32(v16[d]);
                } else {
                    uint32_t nb = hd / 32u;
                    for (uint32_t b = 0u; b < nb; b++, vh += 34u) {
                        uint16_t dh = 0u;
                        memcpy(&dh, vh, 2u);
                        float wd = w * f16_bits_to_f32(dh);
                        const int8_t *qs = (const int8_t *)(vh + 2u);
                        for (uint32_t j = 0u; j < 32u; j++) oh[b * 32u + j] += wd * (float)qs[j];
                    }
                }
            }
        }
        float inv = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
        for (uint32_t d = 0u; d < hd; d++) oh[d] *= inv;
    }
    return 0;
}

static void poison_kv_rows(void *k_cache, void *v_cache, int kv_type,
                           uint32_t nkv, uint32_t hd, uint32_t row_beg, uint32_t row_end) {
    const size_t kv_hb = (kv_type == 1) ? ((size_t)(hd / 32u) * 34u) : ((size_t)hd * sizeof(uint16_t));
    const size_t kv_rb = (size_t)nkv * kv_hb;
    uint8_t *kb = (uint8_t *)k_cache;
    uint8_t *vb = (uint8_t *)v_cache;
    const uint16_t qnan = 0x7E00u;
    for (uint32_t r = row_beg; r < row_end; r++) {
        for (uint32_t h = 0u; h < nkv; h++) {
            uint8_t *kh = kb + (size_t)r * kv_rb + (size_t)h * kv_hb;
            uint8_t *vh = vb + (size_t)r * kv_rb + (size_t)h * kv_hb;
            if (kv_type == 0) {
                uint16_t *k16 = (uint16_t *)kh, *v16 = (uint16_t *)vh;
                for (uint32_t d = 0u; d < hd; d++) { k16[d] = qnan; v16[d] = qnan; }
            } else {
                uint32_t nb = hd / 32u;
                for (uint32_t b = 0u; b < nb; b++) {
                    memcpy(kh + b * 34u, &qnan, 2u);
                    memset(kh + b * 34u + 2u, 0x7F, 32u);
                    memcpy(vh + b * 34u, &qnan, 2u);
                    memset(vh + b * 34u + 2u, 0x7F, 32u);
                }
            }
        }
    }
}

static void test_paged_m1_attention_parity(void) {
    uint64_t rng = 0x9E3779B97F4A7C15ULL;
    const uint32_t seq_lens[] = { 1u, 15u, 16u, 17u, 63u, 64u, 71u };
    const uint32_t configs[][3] = {
        { 8u, 2u, 64u },   /* GQA=4 */
        { 16u, 2u, 64u },  /* GQA=8 (Qwen3-30B ratio) */
        { 4u, 4u, 32u },   /* MHA GQA=1 */
    };

    for (size_t ci = 0; ci < sizeof(configs) / sizeof(configs[0]); ci++) {
        const uint32_t nh = configs[ci][0], nkv = configs[ci][1], hd = configs[ci][2];
        const float scale = 1.0f / sqrtf((float)hd);

        for (int kv_type = 0; kv_type <= 1; kv_type++) {
            const size_t kv_hb = (kv_type == 1) ? ((size_t)(hd / 32u) * 34u) : ((size_t)hd * sizeof(uint16_t));
            const size_t kv_rb = (size_t)nkv * kv_hb;

            for (size_t si = 0; si < sizeof(seq_lens) / sizeof(seq_lens[0]); si++) {
                const uint32_t seq_len = seq_lens[si];
                const uint32_t cap = seq_len + 32u; /* extra trailing padding rows */
                const uint32_t n_full = seq_len / 16u;

                float *q = (float *)malloc((size_t)nh * hd * sizeof(float));
                float *out_dense = (float *)malloc((size_t)nh * hd * sizeof(float));
                float *out_paged = (float *)malloc((size_t)nh * hd * sizeof(float));
                uint8_t *k_cache = (uint8_t *)calloc((size_t)cap, kv_rb);
                uint8_t *v_cache = (uint8_t *)calloc((size_t)cap, kv_rb);
                float *raw_k = (float *)malloc((size_t)nkv * hd * sizeof(float));
                float *raw_v = (float *)malloc((size_t)nkv * hd * sizeof(float));
                uint32_t *all_toks = (uint32_t *)malloc((size_t)seq_len * sizeof(uint32_t));
                uint32_t *all_pages = (uint32_t *)malloc((size_t)(n_full + 1u) * sizeof(uint32_t));

                for (uint32_t i = 0u; i < nh * hd; i++) q[i] = rng_f32(&rng, -1.5f, 1.5f);
                for (uint32_t t = 0u; t < seq_len; t++) {
                    all_toks[t] = t;
                    for (uint32_t e = 0u; e < nkv * hd; e++) {
                        raw_k[e] = rng_f32(&rng, -1.5f, 1.5f);
                        raw_v[e] = rng_f32(&rng, -1.5f, 1.5f);
                    }
                    if (kv_type == 0) {
                        uint16_t *kr = (uint16_t *)(k_cache + (size_t)t * kv_rb);
                        uint16_t *vr = (uint16_t *)(v_cache + (size_t)t * kv_rb);
                        for (uint32_t e = 0u; e < nkv * hd; e++) {
                            kr[e] = f32_to_f16_bits(raw_k[e]);
                            vr[e] = f32_to_f16_bits(raw_v[e]);
                        }
                    } else {
                        for (uint32_t h = 0u; h < nkv; h++) {
                            quant_head_q8_0(raw_k + (size_t)h * hd, hd, k_cache + (size_t)t * kv_rb + (size_t)h * kv_hb);
                            quant_head_q8_0(raw_v + (size_t)h * hd, hd, v_cache + (size_t)t * kv_rb + (size_t)h * kv_hb);
                        }
                    }
                }
                /* Poison ALL padding slots [seq_len .. cap) with NaN to catch any OOB read! */
                poison_kv_rows(k_cache, v_cache, kv_type, nkv, hd, seq_len, cap);

                for (uint32_t p = 0u; p < n_full; p++) all_pages[p] = p;

                /* Reference dense over [0..seq_len) */
                ref_dense_m1_attn_tokens(q, k_cache, v_cache, kv_type, nh, nkv, hd, scale,
                                         all_toks, seq_len, out_dense);

                /* Portable paged kernel at budget=1.0 */
                CHECK(portable_paged_m1_attn(q, k_cache, v_cache, out_paged, nh, nkv, hd,
                        seq_len - 1u, scale, kv_type, all_pages, n_full) == 0,
                      "portable paged budget=1 ok (kv=%d seq=%u)", kv_type, seq_len);
                float max_diff = 0.0f;
                int all_fin = 1;
                for (uint32_t i = 0u; i < nh * hd; i++) {
                    if (!isfinite(out_paged[i])) all_fin = 0;
                    float d = fabsf(out_paged[i] - out_dense[i]);
                    if (d > max_diff) max_diff = d;
                }
                CHECK(all_fin && max_diff < 1e-4f,
                      "portable paged b=1 matches dense (kv=%d ci=%zu seq=%u max_diff=%g)",
                      kv_type, ci, seq_len, max_diff);

#ifdef TRIPI_KV_PAGE_TEST_V4_ATTN
                /* Direct tripi_v4_attn_run_m1_paged vs tripi_v4_attn_run (1-thread & 4-thread!) */
                float *out_v4_dense = (float *)malloc((size_t)nh * hd * sizeof(float));
                float *out_v4_paged = (float *)malloc((size_t)nh * hd * sizeof(float));
                for (int nt_try = 0; nt_try < 2; nt_try++) {
                    int nt_cur = (nt_try == 0) ? 1 : 4;
                    TriPiRuntime *rt = kvp_make_rt(nt_cur);
                    CHECK(rt != NULL, "kvp_make_rt(%d)", nt_cur);
                    TriPiV4AttnParams ac_d;
                    memset(&ac_d, 0, sizeof(ac_d));
                    ac_d.q_all = q; ac_d.k_cache = k_cache; ac_d.v_cache = v_cache; ac_d.out_all = out_v4_dense;
                    ac_d.NH = (int)nh; ac_d.NKV = (int)nkv; ac_d.HD = (int)hd; ac_d.M = 1;
                    ac_d.pos0 = (int)(seq_len - 1u); ac_d.scale = scale; ac_d.kv_type = kv_type; ac_d.v_kv_type = -1;
                    TriPiV4AttnParams ac_p = ac_d;
                    ac_p.out_all = out_v4_paged;
                    CHECK(tripi_v4_attn_run(rt, &ac_d) == 0, "tripi_v4_attn_run ok");
                    CHECK(tripi_v4_attn_run_m1_paged(rt, &ac_p, all_pages, n_full) == 0,
                          "tripi_v4_attn_run_m1_paged b=1 ok (nt=%d kv=%d seq=%u)", nt_cur, kv_type, seq_len);
                    float d_v4 = 0.0f;
                    int fin_v4 = 1;
                    for (uint32_t i = 0u; i < nh * hd; i++) {
                        if (!isfinite(out_v4_paged[i])) fin_v4 = 0;
                        float df = fabsf(out_v4_paged[i] - out_v4_dense[i]);
                        if (df > d_v4) d_v4 = df;
                    }
                    CHECK(fin_v4 && d_v4 < 1e-5f,
                          "v4_attn_run_m1_paged vs v4_attn_run b=1 (nt=%d kv=%d ci=%zu seq=%u max_diff=%g)",
                          nt_cur, kv_type, ci, seq_len, d_v4);
                    tripi_runtime_destroy(rt);
                }
                free(out_v4_dense);
                free(out_v4_paged);
#endif

                /* Sparse subset test on seq_len == 71 (n_full = 4, tail = 7):
                 * Select pages {0, 2}, POISON skipped pages 1 (16..31) & 3 (48..63) with NaN! */
                if (seq_len == 71u) {
                    const uint32_t sel_pages[2] = { 0u, 2u };
                    poison_kv_rows(k_cache, v_cache, kv_type, nkv, hd, 16u, 32u);
                    poison_kv_rows(k_cache, v_cache, kv_type, nkv, hd, 48u, 64u);

                    uint32_t kept_toks[32 + 7];
                    uint32_t kt = 0u;
                    for (uint32_t t = 0u; t < 16u; t++) kept_toks[kt++] = t;
                    for (uint32_t t = 32u; t < 48u; t++) kept_toks[kt++] = t;
                    for (uint32_t t = 64u; t < 71u; t++) kept_toks[kt++] = t;

                    ref_dense_m1_attn_tokens(q, k_cache, v_cache, kv_type, nh, nkv, hd, scale,
                                             kept_toks, kt, out_dense);
                    CHECK(portable_paged_m1_attn(q, k_cache, v_cache, out_paged, nh, nkv, hd,
                            seq_len - 1u, scale, kv_type, sel_pages, 2u) == 0,
                          "portable sparse seq=71 ok");
                    float md_sp = 0.0f;
                    int fin_sp = 1;
                    for (uint32_t i = 0u; i < nh * hd; i++) {
                        if (!isfinite(out_paged[i])) fin_sp = 0;
                        float df = fabsf(out_paged[i] - out_dense[i]);
                        if (df > md_sp) md_sp = df;
                    }
                    CHECK(fin_sp && md_sp < 1e-4f,
                          "portable sparse skips poisoned pages & keeps tail (kv=%d ci=%zu md=%g)",
                          kv_type, ci, md_sp);

#ifdef TRIPI_KV_PAGE_TEST_V4_ATTN
                    TriPiRuntime *rt_sp = kvp_make_rt(4);
                    CHECK(rt_sp != NULL, "kvp_make_rt(4) sparse");
                    TriPiV4AttnParams ac_sp;
                    memset(&ac_sp, 0, sizeof(ac_sp));
                    ac_sp.q_all = q; ac_sp.k_cache = k_cache; ac_sp.v_cache = v_cache; ac_sp.out_all = out_paged;
                    ac_sp.NH = (int)nh; ac_sp.NKV = (int)nkv; ac_sp.HD = (int)hd; ac_sp.M = 1;
                    ac_sp.pos0 = (int)(seq_len - 1u); ac_sp.scale = scale; ac_sp.kv_type = kv_type; ac_sp.v_kv_type = -1;
                    CHECK(tripi_v4_attn_run_m1_paged(rt_sp, &ac_sp, sel_pages, 2u) == 0,
                          "v4 sparse seq=71 ok");
                    float md_v4sp = 0.0f;
                    int fin_v4sp = 1;
                    for (uint32_t i = 0u; i < nh * hd; i++) {
                        if (!isfinite(out_paged[i])) fin_v4sp = 0;
                        float df = fabsf(out_paged[i] - out_dense[i]);
                        if (df > md_v4sp) md_v4sp = df;
                    }
                    CHECK(fin_v4sp && md_v4sp < 2e-4f,
                          "v4 sparse matches exact subset+tail with zero skipped-page leakage (kv=%d ci=%zu md=%g)",
                          kv_type, ci, md_v4sp);
                    tripi_runtime_destroy(rt_sp);
#endif
                }

                free(q); free(out_dense); free(out_paged);
                free(k_cache); free(v_cache); free(raw_k); free(raw_v);
                free(all_toks); free(all_pages);
            }
        }
    }

#ifdef TRIPI_KV_PAGE_TEST_V4_ATTN
    /* Split-K Flash-Decoding parity (seq_len=600, NH=16, NKV=2, G=8, splits=4) + fail-closed checks */
    {
        const uint32_t nh = 16u, nkv = 2u, hd = 64u, seq_len = 600u, n_full = seq_len / 16u;
        const size_t kv_hb = (size_t)(hd / 32u) * 34u;
        const size_t kv_rb = (size_t)nkv * kv_hb;
        float *q = (float *)malloc((size_t)nh * hd * sizeof(float));
        float *od = (float *)malloc((size_t)nh * hd * sizeof(float));
        float *op = (float *)malloc((size_t)nh * hd * sizeof(float));
        uint8_t *kc = (uint8_t *)calloc((size_t)(seq_len + 16u), kv_rb);
        uint8_t *vc = (uint8_t *)calloc((size_t)(seq_len + 16u), kv_rb);
        float *rk = (float *)malloc((size_t)nkv * hd * sizeof(float));
        float *rv = (float *)malloc((size_t)nkv * hd * sizeof(float));
        uint32_t pages[64];
        for (uint32_t i = 0u; i < nh * hd; i++) q[i] = rng_f32(&rng, -1.0f, 1.0f);
        for (uint32_t t = 0u; t < seq_len; t++) {
            for (uint32_t e = 0u; e < nkv * hd; e++) {
                rk[e] = rng_f32(&rng, -1.0f, 1.0f);
                rv[e] = rng_f32(&rng, -1.0f, 1.0f);
            }
            for (uint32_t h = 0u; h < nkv; h++) {
                quant_head_q8_0(rk + (size_t)h * hd, hd, kc + (size_t)t * kv_rb + (size_t)h * kv_hb);
                quant_head_q8_0(rv + (size_t)h * hd, hd, vc + (size_t)t * kv_rb + (size_t)h * kv_hb);
            }
        }
        poison_kv_rows(kc, vc, 1, nkv, hd, seq_len, seq_len + 16u);
        for (uint32_t p = 0u; p < n_full; p++) pages[p] = p;

        TriPiRuntime *rt8 = kvp_make_rt(8); /* forces G=8, splits=4 Flash-Decoding path! */
        CHECK(rt8 != NULL, "kvp_make_rt(8)");
        TriPiV4AttnParams ac_d;
        memset(&ac_d, 0, sizeof(ac_d));
        ac_d.q_all = q; ac_d.k_cache = kc; ac_d.v_cache = vc; ac_d.out_all = od;
        ac_d.NH = (int)nh; ac_d.NKV = (int)nkv; ac_d.HD = (int)hd; ac_d.M = 1;
        ac_d.pos0 = (int)(seq_len - 1u); ac_d.scale = 1.0f / sqrtf((float)hd);
        ac_d.kv_type = 1; ac_d.v_kv_type = -1;
        TriPiV4AttnParams ac_p = ac_d;
        ac_p.out_all = op;
        CHECK(tripi_v4_attn_run(rt8, &ac_d) == 0, "v4 split-K dense ok");
        CHECK(tripi_v4_attn_run_m1_paged(rt8, &ac_p, pages, n_full) == 0, "v4 split-K G=8 Q8_0 ok");
        float md = 0.0f;
        for (uint32_t i = 0u; i < nh * hd; i++) {
            float df = fabsf(op[i] - od[i]);
            if (df > md) md = df;
        }
        CHECK(md < 1e-5f, "v4 split-K G=8 Q8_0 paged vs dense exact parity (md=%g)", md);

        /* Fail-closed precondition checks (must return -1 and leave out_all untouched) */
        op[0] = 42.5f;
        TriPiV4AttnParams bad = ac_p;
        bad.M = 2;
        CHECK(tripi_v4_attn_run_m1_paged(rt8, &bad, pages, n_full) == -1 && op[0] == 42.5f, "reject M!=1");
        bad = ac_p; bad.attn_mode = 1;
        CHECK(tripi_v4_attn_run_m1_paged(rt8, &bad, pages, n_full) == -1, "reject attn_mode!=0");
        bad = ac_p; bad.swa_window = 256;
        CHECK(tripi_v4_attn_run_m1_paged(rt8, &bad, pages, n_full) == -1, "reject swa_window!=0");
        bad = ac_p; bad.kv_ring_cap = 256;
        CHECK(tripi_v4_attn_run_m1_paged(rt8, &bad, pages, n_full) == -1, "reject kv_ring_cap!=0");
        bad = ac_p; bad.kv_type = 2;
        CHECK(tripi_v4_attn_run_m1_paged(rt8, &bad, pages, n_full) == -1, "reject kv_type!=0,1");
        uint32_t bad_ord[2] = { 3u, 2u };
        CHECK(tripi_v4_attn_run_m1_paged(rt8, &ac_p, bad_ord, 2u) == -1, "reject unsorted pages");
        uint32_t bad_dup[2] = { 2u, 2u };
        CHECK(tripi_v4_attn_run_m1_paged(rt8, &ac_p, bad_dup, 2u) == -1, "reject duplicate pages");
        uint32_t bad_oob[1] = { n_full };
        CHECK(tripi_v4_attn_run_m1_paged(rt8, &ac_p, bad_oob, 1u) == -1, "reject OOB page");
        bad = ac_p; bad.pos0 = 15; /* seq_len = 16, tail = 0, n_sel = 0 => total_kv == 0 */
        CHECK(tripi_v4_attn_run_m1_paged(rt8, &bad, NULL, 0u) == -1, "reject total_kv == 0");

        tripi_runtime_destroy(rt8);
        free(q); free(od); free(op); free(kc); free(vc); free(rk); free(rv);
    }
#endif
}

int main(void) {
    test_summarize_f16_and_q8_0();
    test_scorer_and_box_bound();
    test_gqa_pooling_and_opposing_heads();
    test_selection_and_overlap();
    test_paged_m1_attention_parity();

    printf("test_kv_page_unit: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
