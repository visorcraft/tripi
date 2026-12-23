/*
 * test_safetensors_portable_unit.c - Host-native ASan+UBSan+LSan unit tests for A7:
 *   1. Exhaustive IEEE-754 FP16 <-> FP32 conversion tests (all 65,536 half patterns,
 *      subnormals, finite limits, +/-0, +/-Inf, quiet/signaling NaNs, RNE ties,
 *      plus ARM64 hardware __fp16 parity check when compiled on ARM64).
 *   2. Portable buffer-open tests for tripi_st_open_buffer, tripi_lora_open_buffer,
 *      and tripi_detect_open_buffer (compiled with -DTRIPI_DETECT_STANDALONE).
 */
#define _GNU_SOURCE

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "tripi_safetensors.h"
#include "tripi_lora.h"
#include "tripi_detect.h"
#include "tripi_json.h"

/* Portable FP16 helpers implemented in csrc/tripi_safetensors.c (unconditionally compiled) */
extern float    tripi_st_fp16_to_f32_portable(uint16_t h);
extern uint16_t tripi_st_f32_to_fp16_portable(float f);

static int g_failures = 0;

#define CHECK(cond, fmt, ...) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
        g_failures++; \
    } \
} while (0)

static uint32_t f32_bits(float f) {
    uint32_t u = 0;
    memcpy(&u, &f, 4);
    return u;
}

static float bits_f32(uint32_t u) {
    float f = 0.0f;
    memcpy(&f, &u, 4);
    return f;
}

/* Independent mathematical double-precision reference for IEEE-754 binary16 -> binary32 bits */
static uint32_t ref_fp16_to_f32_bits(uint16_t h) {
    uint32_t sign = (h & 0x8000u) ? 0x80000000u : 0u;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    if (exp == 0u) {
        if (mant == 0u) return sign;
        double val = ldexp((double)mant, -24);
        if (sign) val = -val;
        return f32_bits((float)val);
    }
    if (exp == 0x1Fu) {
        if (mant == 0u) return sign | 0x7F800000u;
        /* IEEE-754 quietened NaN preserving sign & payload */
        return sign | 0x7FC00000u | (mant << 13);
    }
    double val = ldexp((double)(1024u + mant), (int)exp - 25);
    if (sign) val = -val;
    return f32_bits((float)val);
}

static void test_fp16_exhaustive(void) {
    /* 1. Exhaustive 65,536-value FP16 -> FP32 check + FP16 -> FP32 -> FP16 round-trip */
    for (uint32_t h32 = 0; h32 < 65536u; h32++) {
        uint16_t h = (uint16_t)h32;
        float got_f = tripi_st_fp16_to_f32_portable(h);
        uint32_t got_u = f32_bits(got_f);
        uint32_t exp_u = ref_fp16_to_f32_bits(h);
        if (got_u != exp_u) {
            CHECK(false, "fp16_to_f32 mismatch for h=0x%04x: got=0x%08x exp=0x%08x", h, got_u, exp_u);
            break;
        }

        uint32_t exp_field = (h >> 10) & 0x1Fu;
        uint32_t mant = h & 0x03FFu;
        uint16_t rt = tripi_st_f32_to_fp16_portable(got_f);
        if (exp_field == 0x1Fu && mant != 0u) {
            /* NaN: must be quiet FP16 NaN with matching sign and payload */
            uint16_t exp_qnan = (uint16_t)(h | 0x0200u);
            if (rt != exp_qnan) {
                CHECK(false, "NaN round-trip h=0x%04x: got=0x%04x exp=0x%04x", h, rt, exp_qnan);
                break;
            }
            CHECK(isnan(got_f) && (got_u & 0x00400000u) != 0u, "FP32 NaN must be quiet for h=0x%04x", h);
        } else {
            if (rt != h) {
                CHECK(false, "round-trip mismatch for h=0x%04x: got=0x%04x", h, rt);
                break;
            }
        }

#if defined(__aarch64__) || defined(__ARM_FP16_FORMAT_IEEE)
        /* On ARM64/FP16 hardware, confirm bit-exact parity with native __fp16 FCVT */
        __fp16 hv;
        memcpy(&hv, &h, 2);
        float hw_f = (float)hv;
        uint32_t hw_u = f32_bits(hw_f);
        if (exp_field == 0x1Fu && mant != 0u) {
            CHECK(isnan(hw_f) && isnan(got_f), "ARM64 NaN parity for h=0x%04x", h);
        } else if (got_u != hw_u) {
            CHECK(false, "ARM64 hw parity mismatch for h=0x%04x: sw=0x%08x hw=0x%08x", h, got_u, hw_u);
            break;
        }
#endif
    }

    /* 2. Spot-check key IEEE-754 binary16 values */
    CHECK(f32_bits(tripi_st_fp16_to_f32_portable(0x0000u)) == 0x00000000u, "+0.0");
    CHECK(f32_bits(tripi_st_fp16_to_f32_portable(0x8000u)) == 0x80000000u, "-0.0");
    CHECK(tripi_st_fp16_to_f32_portable(0x0001u) == ldexpf(1.0f, -24), "min pos subnormal 2^-24");
    CHECK(tripi_st_fp16_to_f32_portable(0x03FFu) == ldexpf(1023.0f, -24), "max pos subnormal");
    CHECK(tripi_st_fp16_to_f32_portable(0x0400u) == ldexpf(1.0f, -14), "min pos normal 2^-14");
    CHECK(tripi_st_fp16_to_f32_portable(0x7BFFu) == 65504.0f, "max finite +65504");
    CHECK(tripi_st_fp16_to_f32_portable(0xFBFFu) == -65504.0f, "min finite -65504");
    CHECK(isinf(tripi_st_fp16_to_f32_portable(0x7C00u)) && tripi_st_fp16_to_f32_portable(0x7C00u) > 0, "+Inf");
    CHECK(isinf(tripi_st_fp16_to_f32_portable(0xFC00u)) && tripi_st_fp16_to_f32_portable(0xFC00u) < 0, "-Inf");
    /* Signaling NaN (0x7C01, 0xFDFF) and quiet NaN (0x7E00, 0xFFFF) */
    CHECK(isnan(tripi_st_fp16_to_f32_portable(0x7C01u)), "+sNaN");
    CHECK(isnan(tripi_st_fp16_to_f32_portable(0xFDFFu)), "-sNaN");
    CHECK(isnan(tripi_st_fp16_to_f32_portable(0x7E00u)), "+qNaN");
    CHECK(isnan(tripi_st_fp16_to_f32_portable(0xFFFFu)), "-qNaN");

    /* 3. FP32 -> FP16 IEEE-754 RNE boundary & tie-to-even checks */
    CHECK(tripi_st_f32_to_fp16_portable(0.0f) == 0x0000u, "f32 +0 -> +0");
    CHECK(tripi_st_f32_to_fp16_portable(-0.0f) == 0x8000u, "f32 -0 -> -0");
    CHECK(tripi_st_f32_to_fp16_portable(1e-10f) == 0x0000u, "pos underflow -> +0");
    CHECK(tripi_st_f32_to_fp16_portable(-1e-10f) == 0x8000u, "neg underflow -> -0");

    /* Exact halfway to smallest subnormal: 2^-25 (even tie -> 0), nextafter -> 0x0001 */
    float half_min_sub = ldexpf(1.0f, -25);
    CHECK(tripi_st_f32_to_fp16_portable(half_min_sub) == 0x0000u, "2^-25 ties to even 0");
    CHECK(tripi_st_f32_to_fp16_portable(bits_f32(f32_bits(half_min_sub) + 1u)) == 0x0001u,
          "2^-25 + ulp rounds up to min subnormal 0x0001");
    CHECK(tripi_st_f32_to_fp16_portable(-half_min_sub) == 0x8000u, "-2^-25 ties to even -0");
    CHECK(tripi_st_f32_to_fp16_portable(-bits_f32(f32_bits(half_min_sub) + 1u)) == 0x8001u,
          "-(2^-25 + ulp) rounds to -min subnormal 0x8001");

    /* Subnormal ties-to-even */
    CHECK(tripi_st_f32_to_fp16_portable(ldexpf(1.5f, -24)) == 0x0002u, "1.5*2^-24 ties to even 0x0002");
    CHECK(tripi_st_f32_to_fp16_portable(ldexpf(2.5f, -24)) == 0x0002u, "2.5*2^-24 ties to even 0x0002");

    /* Subnormal-to-normal carry */
    float just_below_min_norm = bits_f32(f32_bits(ldexpf(1.0f, -14)) - 1u);
    CHECK(tripi_st_f32_to_fp16_portable(just_below_min_norm) == 0x0400u,
          "subnormal carry produces min normal 0x0400");

    /* Normal ties-to-even */
    CHECK(tripi_st_f32_to_fp16_portable(bits_f32(0x3F801000u)) == 0x3C00u, "1 + 2^-11 ties to even 0x3C00");
    CHECK(tripi_st_f32_to_fp16_portable(bits_f32(0x3F803000u)) == 0x3C02u, "1 + 3*2^-11 ties to even 0x3C02");

    /* Overflow boundary: 65519.996 -> max finite; 65520.0 -> +Inf */
    CHECK(tripi_st_f32_to_fp16_portable(bits_f32(0x477FEFFFu)) == 0x7BFFu, "65519.996 -> max finite 0x7BFF");
    CHECK(tripi_st_f32_to_fp16_portable(65520.0f) == 0x7C00u, "65520.0 -> +Inf");
    CHECK(tripi_st_f32_to_fp16_portable(-65520.0f) == 0xFC00u, "-65520.0 -> -Inf");
    CHECK(tripi_st_f32_to_fp16_portable(INFINITY) == 0x7C00u, "+Inf -> +Inf");
    CHECK(tripi_st_f32_to_fp16_portable(-INFINITY) == 0xFC00u, "-Inf -> -Inf");

    /* FP32 sNaN & qNaN -> quiet FP16 NaN */
    uint16_t q1 = tripi_st_f32_to_fp16_portable(bits_f32(0x7F800001u)); /* +sNaN */
    uint16_t q2 = tripi_st_f32_to_fp16_portable(bits_f32(0xFFC02000u)); /* -qNaN */
    CHECK((q1 & 0x7E00u) == 0x7E00u && (q1 & 0x8000u) == 0u, "+sNaN -> +qNaN (got 0x%04x)", q1);
    CHECK((q2 & 0xFE00u) == 0xFE00u, "-qNaN -> -qNaN (got 0x%04x)", q2);

    printf("ok (1) exhaustive IEEE-754 FP16 <-> FP32 conversion (all 65,536 bit patterns + RNE boundaries)\n");
}

/* ---- Minimal SafeTensors Builder for Buffer Open Tests ---- */

typedef struct {
    char     name[128];
    int      dtype_kind; /* 0=F32, 1=F16, 2=BF16 */
    int      ndims;
    uint64_t dims[2];
    size_t   nbytes;
    uint8_t *data;
} StEnt;

typedef struct {
    StEnt *items;
    size_t len;
    size_t cap;
} StBuf;

static void sb_free(StBuf *b) {
    for (size_t i = 0; i < b->len; i++) free(b->items[i].data);
    free(b->items);
    memset(b, 0, sizeof(*b));
}

static uint16_t f32_to_bf16_bits(float v) {
    uint32_t u = f32_bits(v);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

static int sb_add_raw(StBuf *b, const char *name, int dtype_kind, int ndims,
                      uint64_t d0, uint64_t d1, const void *raw_data, size_t nbytes) {
    if (b->len == b->cap) {
        size_t ncap = b->cap ? b->cap * 2 : 32;
        StEnt *ni = (StEnt *)realloc(b->items, ncap * sizeof(*ni));
        if (!ni) return -1;
        b->items = ni;
        b->cap = ncap;
    }
    StEnt *e = &b->items[b->len++];
    memset(e, 0, sizeof(*e));
    snprintf(e->name, sizeof(e->name), "%s", name);
    e->dtype_kind = dtype_kind;
    e->ndims = ndims;
    e->dims[0] = d0;
    e->dims[1] = d1;
    e->nbytes = nbytes;
    e->data = (uint8_t *)malloc(nbytes ? nbytes : 1);
    if (!e->data) return -1;
    if (nbytes > 0) memcpy(e->data, raw_data, nbytes);
    return 0;
}

static int sb_add_f32_as(StBuf *b, const char *name, int dtype_kind, int ndims,
                         uint64_t d0, uint64_t d1, const float *vals) {
    uint64_t ne = (ndims == 1) ? d0 : (d0 * d1);
    if (dtype_kind == 0) {
        return sb_add_raw(b, name, 0, ndims, d0, d1, vals, (size_t)ne * 4u);
    }
    uint16_t *tmp = (uint16_t *)malloc((size_t)ne * 2u);
    if (!tmp) return -1;
    for (uint64_t i = 0; i < ne; i++) {
        tmp[i] = (dtype_kind == 1) ? tripi_st_f32_to_fp16_portable(vals[i]) : f32_to_bf16_bits(vals[i]);
    }
    int rc = sb_add_raw(b, name, dtype_kind, ndims, d0, d1, tmp, (size_t)ne * 2u);
    free(tmp);
    return rc;
}

static uint8_t *sb_serialize(const StBuf *b, size_t pad_spaces, size_t *out_size) {
    static const char *const k_dt[] = { "F32", "F16", "BF16" };
    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 1024);
    tripi_jb_puts(&jb, "{\"__metadata__\":{\"format\":\"pt\"}");
    size_t off = 0;
    for (size_t i = 0; i < b->len; i++) {
        const StEnt *e = &b->items[i];
        tripi_jb_putc(&jb, ',');
        tripi_jb_cstr(&jb, e->name);
        tripi_jb_printf(&jb, ":{\"dtype\":\"%s\",\"shape\":[", k_dt[e->dtype_kind]);
        if (e->ndims == 1) tripi_jb_printf(&jb, "%llu", (unsigned long long)e->dims[0]);
        else tripi_jb_printf(&jb, "%llu,%llu", (unsigned long long)e->dims[0], (unsigned long long)e->dims[1]);
        tripi_jb_printf(&jb, "],\"data_offsets\":[%zu,%zu]}", off, off + e->nbytes);
        off += e->nbytes;
    }
    tripi_jb_putc(&jb, '}');
    for (size_t i = 0; i < pad_spaces; i++) tripi_jb_putc(&jb, ' ');

    uint64_t hlen = (uint64_t)jb.len;
    size_t total = 8u + jb.len + off;
    uint8_t *buf = (uint8_t *)malloc(total);
    if (!buf) { tripi_jb_free(&jb); return NULL; }
    memcpy(buf, &hlen, 8);
    memcpy(buf + 8, jb.buf, jb.len);
    size_t cur = 8u + jb.len;
    for (size_t i = 0; i < b->len; i++) {
        if (b->items[i].nbytes > 0) {
            memcpy(buf + cur, b->items[i].data, b->items[i].nbytes);
            cur += b->items[i].nbytes;
        }
    }
    tripi_jb_free(&jb);
    *out_size = total;
    return buf;
}

static uint8_t *make_raw_st(const char *hdr, const uint8_t *payload, size_t payload_len, size_t *out_sz) {
    uint64_t hlen = (uint64_t)strlen(hdr);
    size_t total = 8u + (size_t)hlen + payload_len;
    uint8_t *buf = (uint8_t *)malloc(total);
    if (!buf) return NULL;
    memcpy(buf, &hlen, 8);
    memcpy(buf + 8, hdr, (size_t)hlen);
    if (payload && payload_len > 0) memcpy(buf + 8 + hlen, payload, payload_len);
    *out_sz = total;
    return buf;
}

static void test_st_open_buffer_and_alloc(void) {
    char err[256] = {0};

    /* 1. Build F16 tensor containing ALL 65,536 bit patterns with ODD header length (unaligned offset test!) */
    uint16_t *all_f16 = (uint16_t *)malloc(65536u * sizeof(uint16_t));
    CHECK(all_f16 != NULL, "alloc 65536 f16");
    for (uint32_t i = 0; i < 65536u; i++) all_f16[i] = (uint16_t)i;

    float q8_in[64];
    for (int i = 0; i < 64; i++) q8_in[i] = (float)(i - 32) * 0.25f;
    q8_in[0] = NAN; /* ensure tripi_st_quant_q8_0 handles non-finite cleanly without UB */

    StBuf sb = {0};
    CHECK(sb_add_raw(&sb, "all_f16", 1, 1, 65536, 0, all_f16, 65536u * 2u) == 0, "add all_f16");
    CHECK(sb_add_f32_as(&sb, "mat_q8", 1, 2, 2, 32, q8_in) == 0, "add mat_q8");

    size_t st_sz = 0;
    /* Add 1 space padding to force odd/even check; ensure hdr_len is odd so t->ptr is unaligned! */
    uint8_t *st_buf = sb_serialize(&sb, 1, &st_sz);
    uint64_t hlen = 0;
    memcpy(&hlen, st_buf, 8);
    if ((hlen & 1ULL) == 0ULL) {
        free(st_buf);
        st_buf = sb_serialize(&sb, 2, &st_sz);
        memcpy(&hlen, st_buf, 8);
    }
    CHECK((hlen & 1ULL) == 1ULL, "header len is odd (%llu) to test unaligned F16 loads", (unsigned long long)hlen);
    sb_free(&sb);

    TriPiSafetensors *st = tripi_st_open_buffer(st_buf, st_sz, err, sizeof(err));
    CHECK(st != NULL, "tripi_st_open_buffer valid: %s", err);
    if (st) {
        CHECK(tripi_st_num_tensors(st) == 2, "2 tensors parsed");
        const TriPiStTensor *t = tripi_st_find(st, "all_f16");
        CHECK(t != NULL && t->dtype == TRIPI_ST_F16 && t->n_elems == 65536, "found all_f16");
        if (t) {
            float *f = tripi_st_alloc_f32(t);
            CHECK(f != NULL, "tripi_st_alloc_f32 on unaligned 65536 F16");
            if (f) {
                for (uint32_t i = 0; i < 65536u; i++) {
                    if (f32_bits(f[i]) != ref_fp16_to_f32_bits((uint16_t)i)) {
                        CHECK(false, "alloc_f32 mismatch at 0x%04x", i);
                        break;
                    }
                }
                free(f);
            }
        }
        const TriPiStTensor *tm = tripi_st_find(st, "mat_q8");
        int8_t *wq = NULL;
        uint16_t *ws = NULL;
        CHECK(tm && tripi_st_quant_q8_0(tm, &wq, &ws) == 0, "tripi_st_quant_q8_0 succeeded");
        free(wq);
        free(ws);
        tripi_st_close(st);
    }
    free(st_buf);
    free(all_f16);

    /* 2. Negative / regression cases (including the UAF regressions on bad shape & bad data_offsets!) */
    const uint8_t z4[4] = {0};
    const char *bad_hdrs[] = {
        /* bad shape element (regression for UAF on t.name in error path) */
        "{\"bad_shape\":{\"dtype\":\"F32\",\"shape\":[\"x\"],\"data_offsets\":[0,4]}}",
        /* >8 dims (regression for UAF on t.name) */
        "{\"too_many_dims\":{\"dtype\":\"F32\",\"shape\":[1,1,1,1,1,1,1,1,1],\"data_offsets\":[0,4]}}",
        /* bad data_offsets (regression for UAF on t.name) */
        "{\"bad_off\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[-1,4]}}",
        /* duplicate tensor key */
        "{\"a\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]},\"a\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}",
        /* duplicate dtype field */
        "{\"a\":{\"dtype\":\"F32\",\"dtype\":\"F16\",\"shape\":[1],\"data_offsets\":[0,4]}}",
        /* embedded NUL in tensor key */
        "{\"a\\u0000b\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}",
        /* trailing non-whitespace garbage in header */
        "{\"a\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}} garbage",
        /* offset out of bounds */
        "{\"a\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,8]}}",
        /* shape overflow */
        "{\"a\":{\"dtype\":\"F32\",\"shape\":[4294967296,4294967296],\"data_offsets\":[0,4]}}",
    };
    for (size_t i = 0; i < sizeof(bad_hdrs) / sizeof(bad_hdrs[0]); i++) {
        size_t sz = 0;
        uint8_t *b = make_raw_st(bad_hdrs[i], z4, sizeof(z4), &sz);
        CHECK(b != NULL, "alloc bad st %zu", i);
        err[0] = '\0';
        TriPiSafetensors *bad = tripi_st_open_buffer(b, sz, err, sizeof(err));
        CHECK(bad == NULL, "bad safetensors case %zu must fail", i);
        CHECK(err[0] != '\0', "bad safetensors case %zu populated error", i);
        tripi_st_close(bad);
        free(b);
    }

    printf("ok (2) tripi_st_open_buffer (unaligned 65536 F16, Q8_0, and UAF/strict rejections)\n");
}

static void fill_pattern(float *dst, size_t n, uint32_t seed, float scale) {
    uint32_t s = seed;
    for (size_t i = 0; i < n; i++) {
        s = s * 1664525u + 1013904223u;
        float v = ((float)(int32_t)(s >> 8) / (float)(1 << 23)) - 1.0f;
        dst[i] = v * scale;
    }
}

static void test_lora_and_detect_open_buffer(void) {
    char err[256] = {0};

    /* 1. tripi_lora_open_buffer with F16 weights */
    const int NL = 2, H = 16, FF = 32, R = 4;
    float a_w[4 * 16], b_w[16 * 4];
    fill_pattern(a_w, 64, 11, 0.5f);
    fill_pattern(b_w, 64, 22, 0.5f);

    StBuf sb = {0};
    CHECK(sb_add_f32_as(&sb, "model.layers.0.self_attn.q_proj.lora_A.weight", 1 /* F16 */, 2, R, H, a_w) == 0, "lora A");
    CHECK(sb_add_f32_as(&sb, "model.layers.0.self_attn.q_proj.lora_B.weight", 1 /* F16 */, 2, H, R, b_w) == 0, "lora B");
    size_t st_sz = 0;
    uint8_t *st_buf = sb_serialize(&sb, 0, &st_sz);
    sb_free(&sb);

    TriPiLoraAdapter *ad = tripi_lora_open_buffer(st_buf, st_sz, 8.0f, 0, 1.0f, NL, H, FF, err, sizeof(err));
    CHECK(ad != NULL, "tripi_lora_open_buffer F16 succeeded: %s", err);
    if (ad) {
        CHECK(tripi_lora_num_pairs(ad) == 1, "1 lora pair");
        const TriPiLoraMatrix *lm = &tripi_lora_spec(ad)->layers[0].slot[TRIPI_LORA_Q];
        float x[16], y[16] = {0};
        fill_pattern(x, 16, 33, 1.0f);
        tripi_lora_apply_f32(lm, x, 1, y, 16, 0, NULL);
        for (int i = 0; i < 16; i++) {
            CHECK(isfinite(y[i]), "lora_apply_f32 finite output[%d]", i);
        }
        /* Verify tripi_lora_apply_f32_scaled at 0.0, 0.5, 1.0, 2.0, NaN, Inf */
        float y0[16], y05[16], y10[16], y20[16], ynan[16], yinf[16];
        for (int i = 0; i < 16; i++) {
            y0[i] = y05[i] = y10[i] = y20[i] = ynan[i] = yinf[i] = 0.25f;
        }
        tripi_lora_apply_f32_scaled(lm, x, 1, y0,   16, 0, 0.0f,     NULL);
        tripi_lora_apply_f32_scaled(lm, x, 1, y05,  16, 0, 0.5f,     NULL);
        tripi_lora_apply_f32_scaled(lm, x, 1, y10,  16, 0, 1.0f,     NULL);
        tripi_lora_apply_f32_scaled(lm, x, 1, y20,  16, 0, 2.0f,     NULL);
        tripi_lora_apply_f32_scaled(lm, x, 1, ynan, 16, 0, NAN,      NULL);
        tripi_lora_apply_f32_scaled(lm, x, 1, yinf, 16, 0, INFINITY, NULL);
        int any_nz = 0;
        for (int i = 0; i < 16; i++) {
            if (fabsf(y[i]) > 1e-6f) any_nz = 1;
            CHECK(y0[i]   == 0.25f, "scale 0.0 leaves dst untouched[%d]", i);
            CHECK(ynan[i] == 0.25f, "scale NaN leaves dst untouched[%d]", i);
            CHECK(yinf[i] == 0.25f, "scale Inf leaves dst untouched[%d]", i);
            CHECK(fabsf((y10[i] - 0.25f) - y[i]) < 1e-6f, "scale 1.0 matches unscaled[%d]", i);
            CHECK(fabsf((y05[i] - 0.25f) - 0.5f * y[i]) < 1e-5f, "scale 0.5 matches 0.5x[%d]", i);
            CHECK(fabsf((y20[i] - 0.25f) - 2.0f * y[i]) < 1e-5f, "scale 2.0 matches 2.0x[%d]", i);
        }
        CHECK(any_nz, "lora_apply_f32 produced nonzero delta");
        tripi_lora_close(ad);
    }
    /* Negative check: wrong H fails closed */
    CHECK(tripi_lora_open_buffer(st_buf, st_sz, 8.0f, 0, 1.0f, NL, H + 4, FF, err, sizeof(err)) == NULL,
          "tripi_lora_open_buffer rejects mismatched H");
    free(st_buf);

    /* 2. tripi_detect_open_buffer with F16 weights */
    const int DH = 8, DM = 4;
    float w_h[8], w_mh[32], w_m[4], w_1m[4], w_1[1], w_3h[24], w_h3h[8 * 24], w_3m[12], w_3[3];
    fill_pattern(w_h,   8,     41, 0.4f);
    fill_pattern(w_mh,  32,    42, 0.3f);
    fill_pattern(w_m,   4,     43, 0.2f);
    fill_pattern(w_1m,  4,     44, 0.3f);
    fill_pattern(w_1,   1,     45, 0.1f);
    fill_pattern(w_3h,  24,    46, 0.4f);
    fill_pattern(w_h3h, 8 * 24,47, 0.2f);
    fill_pattern(w_3m,  12,    48, 0.3f);
    fill_pattern(w_3,   3,     49, 0.1f);

    StBuf dsb = {0};
    CHECK(sb_add_f32_as(&dsb, "pool.attn_proj.0.weight", 1, 1, DH, 0, w_h) == 0, "det 1");
    CHECK(sb_add_f32_as(&dsb, "pool.attn_proj.0.bias",   1, 1, DH, 0, w_h) == 0, "det 2");
    CHECK(sb_add_f32_as(&dsb, "pool.attn_proj.1.weight", 1, 2, DM, DH, w_mh) == 0, "det 3");
    CHECK(sb_add_f32_as(&dsb, "pool.attn_proj.1.bias",   1, 1, DM, 0, w_m) == 0, "det 4");
    CHECK(sb_add_f32_as(&dsb, "pool.attn_proj.3.weight", 1, 2, 1, DM, w_1m) == 0, "det 5");
    CHECK(sb_add_f32_as(&dsb, "pool.attn_proj.3.bias",   1, 1, 1, 0, w_1) == 0, "det 6");

    CHECK(sb_add_f32_as(&dsb, "pool.fuse.0.weight", 1, 1, 3 * DH, 0, w_3h) == 0, "det 7");
    CHECK(sb_add_f32_as(&dsb, "pool.fuse.0.bias",   1, 1, 3 * DH, 0, w_3h) == 0, "det 8");
    CHECK(sb_add_f32_as(&dsb, "pool.fuse.1.weight", 1, 2, DH, 3 * DH, w_h3h) == 0, "det 9");
    CHECK(sb_add_f32_as(&dsb, "pool.fuse.1.bias",   1, 1, DH, 0, w_h) == 0, "det 10");
    CHECK(sb_add_f32_as(&dsb, "pool.fuse.4.weight", 1, 1, DH, 0, w_h) == 0, "det 11");
    CHECK(sb_add_f32_as(&dsb, "pool.fuse.4.bias",   1, 1, DH, 0, w_h) == 0, "det 12");

    CHECK(sb_add_f32_as(&dsb, "head_gz5.net.0.weight", 1, 2, DM, DH, w_mh) == 0, "det 13");
    CHECK(sb_add_f32_as(&dsb, "head_gz5.net.0.bias",   1, 1, DM, 0, w_m) == 0, "det 14");
    CHECK(sb_add_f32_as(&dsb, "head_gz5.net.3.weight", 1, 2, 1, DM, w_1m) == 0, "det 15");
    CHECK(sb_add_f32_as(&dsb, "head_gz5.net.3.bias",   1, 1, 1, 0, w_1) == 0, "det 16");

    CHECK(sb_add_f32_as(&dsb, "head_pg41.net.0.weight", 1, 2, DM, DH, w_mh) == 0, "det 17");
    CHECK(sb_add_f32_as(&dsb, "head_pg41.net.0.bias",   1, 1, DM, 0, w_m) == 0, "det 18");
    CHECK(sb_add_f32_as(&dsb, "head_pg41.net.3.weight", 1, 2, 1, DM, w_1m) == 0, "det 19");
    CHECK(sb_add_f32_as(&dsb, "head_pg41.net.3.bias",   1, 1, 1, 0, w_1) == 0, "det 20");

    CHECK(sb_add_f32_as(&dsb, "head_origin.net.0.weight", 1, 2, DM, DH, w_mh) == 0, "det 21");
    CHECK(sb_add_f32_as(&dsb, "head_origin.net.0.bias",   1, 1, DM, 0, w_m) == 0, "det 22");
    CHECK(sb_add_f32_as(&dsb, "head_origin.net.3.weight", 1, 2, 3, DM, w_3m) == 0, "det 23");
    CHECK(sb_add_f32_as(&dsb, "head_origin.net.3.bias",   1, 1, 3, 0, w_3) == 0, "det 24");

    size_t det_sz = 0;
    uint8_t *det_buf = sb_serialize(&dsb, 0, &det_sz);
    sb_free(&dsb);

    TriPiDetector *det = tripi_detect_open_buffer(det_buf, det_sz, NULL, DH, err, sizeof(err));
    CHECK(det != NULL, "tripi_detect_open_buffer F16 succeeded: %s", err);
    if (det) {
        CHECK(tripi_detect_hidden_dim(det) == DH, "detector H matches");
        float h_all[3 * 8];
        fill_pattern(h_all, 24, 55, 0.8f);
        float gz5 = 0.0f, pg41 = 0.0f, orig[3] = {0};
        CHECK(tripi_detect_forward_hidden(det, h_all, 3, &gz5, &pg41, orig) == 0, "detect_forward_hidden");
        CHECK(isfinite(gz5) && isfinite(pg41) && isfinite(orig[0]) && isfinite(orig[1]) && isfinite(orig[2]),
              "detect outputs finite");
        tripi_detect_close(det);
    }
    CHECK(tripi_detect_open_buffer(det_buf, det_sz, NULL, DH + 4, err, sizeof(err)) == NULL,
          "tripi_detect_open_buffer rejects mismatched H");
    free(det_buf);

    printf("ok (3) tripi_lora_open_buffer & tripi_detect_open_buffer portable F16 checks\n");
}

int main(void) {
    test_fp16_exhaustive();
    test_st_open_buffer_and_alloc();
    test_lora_and_detect_open_buffer();

    if (g_failures != 0) {
        fprintf(stderr, "test_safetensors_portable_unit: %d FAILURE(S)\n", g_failures);
        return 1;
    }
    printf("test_safetensors_portable_unit: ALL PASS\n");
    return 0;
}
