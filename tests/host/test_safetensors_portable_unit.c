/*
 * test_safetensors_portable_unit.c - Host-native ASan+UBSan+LSan unit tests for A7:
 *   1. Exhaustive IEEE-754 FP16 <-> FP32 conversion tests (all 65,536 half patterns,
 *      subnormals, finite limits, +/-0, +/-Inf, quiet/signaling NaNs, RNE ties,
 *      plus ARM64 hardware __fp16 parity check when compiled on ARM64).
 *   2. Portable buffer-open tests for tripi_st_open_buffer, tripi_lora_open_buffer,
 *      and tripi_detect_open_buffer (compiled with -DTRIPI_DETECT_STANDALONE).
 */
#define _GNU_SOURCE

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "tripi_gguf.h"
#include "tripi_hash.h"
#include "tripi_safetensors.h"
#include "tripi_lora.h"
#include "tripi_detect.h"
#include "tripi_json.h"
#include "tripi_siphash.h"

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

/* ---- Phase 1.3a GGUF Hardening Regression Tests ---- */

typedef struct {
    uint8_t *data;
    size_t   len;
    size_t   cap;
} ByteVec;

static void bv_free(ByteVec *v) { free(v->data); v->data = NULL; v->len = v->cap = 0; }

static void bv_put(ByteVec *v, const void *src, size_t n) {
    if (n == 0) return;
    if (v->len + n > v->cap) {
        size_t ncap = v->cap ? v->cap * 2u : 256u;
        while (ncap < v->len + n) ncap *= 2u;
        uint8_t *nd = (uint8_t *)realloc(v->data, ncap);
        CHECK(nd != NULL, "bv_put realloc");
        v->data = nd;
        v->cap  = ncap;
    }
    memcpy(v->data + v->len, src, n);
    v->len += n;
}

static void bv_u32(ByteVec *v, uint32_t x) { bv_put(v, &x, 4); }
static void bv_u64(ByteVec *v, uint64_t x) { bv_put(v, &x, 8); }
static void bv_str(ByteVec *v, const char *s) {
    uint64_t n = (uint64_t)strlen(s);
    bv_u64(v, n);
    bv_put(v, s, (size_t)n);
}
static void bv_pad32(ByteVec *v) {
    size_t rem = v->len % 32u;
    if (rem != 0u) {
        uint8_t z[32] = {0};
        bv_put(v, z, 32u - rem);
    }
}

static int write_file_bytes(const char *path, const void *buf, size_t len) {
    int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (fd < 0) return -1;
    const uint8_t *p = (const uint8_t *)buf;
    size_t off = 0;
    while (off < len) {
        ssize_t w = write(fd, p + off, len - off);
        if (w < 0) {
            if (errno == EINTR) continue;
            close(fd);
            return -1;
        }
        off += (size_t)w;
    }
    return close(fd);
}

static void test_gguf_hardening_regressions(void) {
    char dir_tmpl[] = "/tmp/tripi_gguf_hard_XXXXXX";
    char *dir = mkdtemp(dir_tmpl);
    CHECK(dir != NULL, "mkdtemp gguf");
    char path[512];

    /* 1. Valid 2D + 3D + 4D + 1D F32 GGUF: open succeeds, alloc_f32 succeeds,
     *    alloc_f32_transpose succeeds ONLY for 2D (with exact transposed values) and rejects 1D/3D/4D! */
    {
        ByteVec b = {0};
        bv_put(&b, "GGUF", 4);
        bv_u32(&b, 3); /* version */
        bv_u64(&b, 4); /* n_tensors */
        bv_u64(&b, 1); /* n_kv */
        bv_str(&b, "general.architecture"); bv_u32(&b, TRIPI_GGUF_TYPE_STRING); bv_str(&b, "llama");

        /* t2d: cols=3 (dims[0]), rows=2 (dims[1]) => 6 f32 = 24 bytes at rel_off 0 */
        bv_str(&b, "t2d"); bv_u32(&b, 2); bv_u64(&b, 3); bv_u64(&b, 2); bv_u32(&b, 0); bv_u64(&b, 0);
        /* t3d: [2, 3, 4] => 24 f32 = 96 bytes at rel_off 32 */
        bv_str(&b, "t3d"); bv_u32(&b, 3); bv_u64(&b, 2); bv_u64(&b, 3); bv_u64(&b, 4); bv_u32(&b, 0); bv_u64(&b, 32);
        /* t4d: [2, 2, 2, 2] => 16 f32 = 64 bytes at rel_off 128 */
        bv_str(&b, "t4d"); bv_u32(&b, 4); bv_u64(&b, 2); bv_u64(&b, 2); bv_u64(&b, 2); bv_u64(&b, 2); bv_u32(&b, 0); bv_u64(&b, 128);
        /* t1d: [4] => 4 f32 = 16 bytes at rel_off 192 */
        bv_str(&b, "t1d"); bv_u32(&b, 1); bv_u64(&b, 4); bv_u32(&b, 0); bv_u64(&b, 192);
        bv_pad32(&b);

        float data[64];
        for (int i = 0; i < 64; i++) data[i] = (float)(i + 1);
        bv_put(&b, data, 208); /* covers [0..208) */

        snprintf(path, sizeof(path), "%s/valid_dims.gguf", dir);
        CHECK(write_file_bytes(path, b.data, b.len) == 0, "write valid_dims.gguf");
        bv_free(&b);

        TriPiGguf *g = tripi_gguf_open(path);
        CHECK(g != NULL, "valid_dims.gguf opens");
        if (g) {
            size_t tr = 0, tc = 0;
            float *ft2 = tripi_gguf_alloc_f32_transpose(g, "t2d", &tr, &tc);
            CHECK(ft2 != NULL && tr == 3 && tc == 2, "2D transpose succeeded (tr=%zu tc=%zu)", tr, tc);
            if (ft2) {
                /* Original [rows=2, cols=3]: [[1,2,3],[4,5,6]] -> Transposed [3, 2]: [[1,4],[2,5],[3,6]] */
                const float exp[6] = { 1.0f, 4.0f, 2.0f, 5.0f, 3.0f, 6.0f };
                for (int i = 0; i < 6; i++) CHECK(ft2[i] == exp[i], "2D transpose val[%d]", i);
                free(ft2);
            }
            size_t ne3 = 0, ne4 = 0;
            float *f3 = tripi_gguf_alloc_f32(g, "t3d", &ne3);
            float *f4 = tripi_gguf_alloc_f32(g, "t4d", &ne4);
            CHECK(f3 != NULL && ne3 == 24, "3D alloc_f32 valid");
            CHECK(f4 != NULL && ne4 == 16, "4D alloc_f32 valid");
            free(f3);
            free(f4);

            /* 3D, 4D, and 1D MUST be rejected by tripi_gguf_alloc_f32_transpose (no heap overflow!) */
            CHECK(tripi_gguf_alloc_f32_transpose(g, "t3d", &tr, &tc) == NULL, "3D transpose rejected");
            CHECK(tripi_gguf_alloc_f32_transpose(g, "t4d", &tr, &tc) == NULL, "4D transpose rejected");
            CHECK(tripi_gguf_alloc_f32_transpose(g, "t1d", &tr, &tc) == NULL, "1D transpose rejected");
            tripi_gguf_close(g);
        }

        /* 1b. Trailing-1 dimension normalization (llama-quantize 4D-padded GGUF parity)
         *     plus fail-closed rejection of non-1 extra dimensions! */
        {
            ByteVec bp = {0};
            bv_put(&bp, "GGUF", 4);
            bv_u32(&bp, 3); /* version */
            bv_u64(&bp, 8); /* n_tensors */
            bv_u64(&bp, 1); /* n_kv */
            bv_str(&bp, "general.architecture"); bv_u32(&bp, TRIPI_GGUF_TYPE_STRING); bv_str(&bp, "llama");

            /* p1d: [4, 1, 1, 1] -> normalized ndims=1 [4], 4 f32 = 16 B @ 0 */
            bv_str(&bp, "p1d"); bv_u32(&bp, 4); bv_u64(&bp, 4); bv_u64(&bp, 1); bv_u64(&bp, 1); bv_u64(&bp, 1); bv_u32(&bp, 0); bv_u64(&bp, 0);
            /* pscalar: [1, 1, 1, 1] -> normalized ndims=1 [1] (never < 1), 1 f32 = 4 B @ 32 */
            bv_str(&bp, "pscalar"); bv_u32(&bp, 4); bv_u64(&bp, 1); bv_u64(&bp, 1); bv_u64(&bp, 1); bv_u64(&bp, 1); bv_u32(&bp, 0); bv_u64(&bp, 32);
            /* p2d: [3, 2, 1, 1] -> normalized ndims=2 [3, 2], 6 f32 = 24 B @ 64 */
            bv_str(&bp, "p2d"); bv_u32(&bp, 4); bv_u64(&bp, 3); bv_u64(&bp, 2); bv_u64(&bp, 1); bv_u64(&bp, 1); bv_u32(&bp, 0); bv_u64(&bp, 64);
            /* p3d: [2, 3, 4, 1] -> normalized ndims=3 [2, 3, 4], 24 f32 = 96 B @ 96 */
            bv_str(&bp, "p3d"); bv_u32(&bp, 4); bv_u64(&bp, 2); bv_u64(&bp, 3); bv_u64(&bp, 4); bv_u64(&bp, 1); bv_u32(&bp, 0); bv_u64(&bp, 96);
            /* p2d_1row: [4, 1] -> normalized ndims=1 [4], still matches match_2d(4, 1)! @ 192 */
            bv_str(&bp, "p2d_1row"); bv_u32(&bp, 2); bv_u64(&bp, 4); bv_u64(&bp, 1); bv_u32(&bp, 0); bv_u64(&bp, 192);
            /* bad_3d: [3, 2, 2, 1] -> normalized ndims=3 [3, 2, 2], non-1 3rd dim MUST fail 2D checks! 12 f32 = 48 B @ 224 */
            bv_str(&bp, "bad_3d"); bv_u32(&bp, 4); bv_u64(&bp, 3); bv_u64(&bp, 2); bv_u64(&bp, 2); bv_u64(&bp, 1); bv_u32(&bp, 0); bv_u64(&bp, 224);
            /* bad_4d_2d: [3, 2, 1, 2] -> ndims=4 [3, 2, 1, 2], non-1 4th dim MUST fail 2D & 3D checks! 12 f32 = 48 B @ 288 */
            bv_str(&bp, "bad_4d_2d"); bv_u32(&bp, 4); bv_u64(&bp, 3); bv_u64(&bp, 2); bv_u64(&bp, 1); bv_u64(&bp, 2); bv_u32(&bp, 0); bv_u64(&bp, 288);
            /* bad_4d_3d: [2, 3, 4, 2] -> ndims=4 [2, 3, 4, 2], non-1 4th dim MUST fail 3D checks! 48 f32 = 192 B @ 352 */
            bv_str(&bp, "bad_4d_3d"); bv_u32(&bp, 4); bv_u64(&bp, 2); bv_u64(&bp, 3); bv_u64(&bp, 4); bv_u64(&bp, 2); bv_u32(&bp, 0); bv_u64(&bp, 352);
            bv_pad32(&bp);

            float pdata[160];
            for (int i = 0; i < 160; i++) pdata[i] = (float)(i + 1);
            /* Place 1..6 at byte offset 64 (float index 16) for p2d transpose verification */
            for (int i = 0; i < 6; i++) pdata[16 + i] = (float)(i + 1);
            bv_put(&bp, pdata, 544); /* covers [0..544) */

            char ppath[512];
            snprintf(ppath, sizeof(ppath), "%s/padded_trailing1.gguf", dir);
            CHECK(write_file_bytes(ppath, bp.data, bp.len) == 0, "write padded_trailing1.gguf");
            bv_free(&bp);

            TriPiGguf *gp = tripi_gguf_open(ppath);
            CHECK(gp != NULL, "padded_trailing1.gguf opens");
            if (gp) {
                const TriPiGgufTensor *t_p1  = tripi_gguf_find_tensor(gp, "p1d");
                const TriPiGgufTensor *t_sc  = tripi_gguf_find_tensor(gp, "pscalar");
                const TriPiGgufTensor *t_p2  = tripi_gguf_find_tensor(gp, "p2d");
                const TriPiGgufTensor *t_p3  = tripi_gguf_find_tensor(gp, "p3d");
                const TriPiGgufTensor *t_1r  = tripi_gguf_find_tensor(gp, "p2d_1row");
                const TriPiGgufTensor *t_b3  = tripi_gguf_find_tensor(gp, "bad_3d");
                const TriPiGgufTensor *t_b42 = tripi_gguf_find_tensor(gp, "bad_4d_2d");
                const TriPiGgufTensor *t_b43 = tripi_gguf_find_tensor(gp, "bad_4d_3d");

                CHECK(t_p1 && t_p1->ndims == 1u && t_p1->dims[0] == 4u && t_p1->dims[1] == 0u &&
                      tripi_gguf_tensor_match_1d(t_p1, 4u) && tripi_gguf_tensor_match_2d(t_p1, 4u, 1u) &&
                      !tripi_gguf_tensor_match_2d(t_p1, 4u, 2u),
                      "1D padded [4,1,1,1] normalized to ndims=1");
                CHECK(t_sc && t_sc->ndims == 1u && t_sc->dims[0] == 1u &&
                      tripi_gguf_tensor_match_1d(t_sc, 1u),
                      "scalar [1,1,1,1] normalized to ndims=1 (never 0)");
                CHECK(t_p2 && t_p2->ndims == 2u && t_p2->dims[0] == 3u && t_p2->dims[1] == 2u && t_p2->dims[2] == 0u &&
                      tripi_gguf_tensor_match_2d(t_p2, 3u, 2u) && tripi_gguf_tensor_match_3d(t_p2, 3u, 2u, 1u) &&
                      !tripi_gguf_tensor_match_1d(t_p2, 3u),
                      "2D padded [3,2,1,1] normalized to ndims=2");
                CHECK(t_p3 && t_p3->ndims == 3u && t_p3->dims[0] == 2u && t_p3->dims[1] == 3u &&
                      t_p3->dims[2] == 4u && t_p3->dims[3] == 0u &&
                      tripi_gguf_tensor_match_3d(t_p3, 2u, 3u, 4u) && !tripi_gguf_tensor_match_2d(t_p3, 2u, 3u),
                      "3D padded [2,3,4,1] normalized to ndims=3");
                CHECK(t_1r && t_1r->ndims == 1u && tripi_gguf_tensor_match_2d(t_1r, 4u, 1u) &&
                      !tripi_gguf_tensor_match_2d(t_1r, 4u, 2u),
                      "genuine 1-row [4,1] matches 2D(4,1) cleanly");

                /* Non-1 extra dimensions MUST fail closed! */
                CHECK(t_b3 && t_b3->ndims == 3u && t_b3->dims[2] == 2u &&
                      !tripi_gguf_tensor_match_2d(t_b3, 3u, 2u),
                      "non-1 3rd dim [3,2,2,1] rejected by 2D matcher");
                CHECK(t_b42 && t_b42->ndims == 4u && t_b42->dims[3] == 2u &&
                      !tripi_gguf_tensor_match_2d(t_b42, 3u, 2u) && !tripi_gguf_tensor_match_3d(t_b42, 3u, 2u, 1u),
                      "non-1 4th dim [3,2,1,2] rejected by 2D & 3D matchers");
                CHECK(t_b43 && t_b43->ndims == 4u && t_b43->dims[3] == 2u &&
                      !tripi_gguf_tensor_match_3d(t_b43, 2u, 3u, 4u),
                      "non-1 4th dim [2,3,4,2] rejected by 3D matcher");

                /* Dequant + transpose parity on padded 2D and fail-closed on padded 1D/3D/non-1 4D */
                size_t ptr = 0, ptc = 0, pne = 0;
                float *pft2 = tripi_gguf_alloc_f32_transpose(gp, "p2d", &ptr, &ptc);
                CHECK(pft2 != NULL && ptr == 3 && ptc == 2, "padded [3,2,1,1] transpose succeeded");
                if (pft2) {
                    const float exp2[6] = { 1.0f, 4.0f, 2.0f, 5.0f, 3.0f, 6.0f };
                    for (int i = 0; i < 6; i++) CHECK(pft2[i] == exp2[i], "padded 2D transpose val[%d]", i);
                    free(pft2);
                }
                float *pf3 = tripi_gguf_alloc_f32(gp, "p3d", &pne);
                CHECK(pf3 != NULL && pne == 24u, "padded 3D [2,3,4,1] alloc_f32 succeeds");
                free(pf3);
                CHECK(tripi_gguf_alloc_f32_transpose(gp, "p1d", &ptr, &ptc) == NULL, "padded 1D transpose rejected");
                CHECK(tripi_gguf_alloc_f32_transpose(gp, "p3d", &ptr, &ptc) == NULL, "padded 3D transpose rejected");
                CHECK(tripi_gguf_alloc_f32_transpose(gp, "bad_3d", &ptr, &ptc) == NULL, "non-1 3D transpose rejected");
                CHECK(tripi_gguf_alloc_f32_transpose(gp, "bad_4d_2d", &ptr, &ptc) == NULL, "non-1 4D transpose rejected");

                /* Hand-constructed unnormalized TriPiGgufTensor helper parity */
                TriPiGgufTensor raw4;
                memset(&raw4, 0, sizeof(raw4));
                raw4.ndims = 4u; raw4.dims[0] = 8u; raw4.dims[1] = 4u; raw4.dims[2] = 1u; raw4.dims[3] = 1u;
                CHECK(tripi_gguf_tensor_eff_ndims(&raw4) == 2u && tripi_gguf_tensor_match_2d(&raw4, 8u, 4u),
                      "inline helper normalizes hand-built 4D-padded struct");
                raw4.dims[3] = 2u;
                CHECK(tripi_gguf_tensor_eff_ndims(&raw4) == 4u && !tripi_gguf_tensor_match_2d(&raw4, 8u, 4u),
                      "inline helper rejects non-1 4th dim on hand-built struct");

                tripi_gguf_close(gp);
            }
            unlink(ppath);
        }

        /* 2. Symlink-to-regular allowed (HF cache / shared shards), FIFO & symlink-to-FIFO/dir rejected */
        char sym_path[512], fifo_path[512], sym_fifo[512], sym_dir[512];
        snprintf(sym_path, sizeof(sym_path), "%s/link.gguf", dir);
        CHECK(symlink(path, sym_path) == 0, "symlink gguf");
        {
            TriPiGguf *gs = tripi_gguf_open(sym_path);
            CHECK(gs != NULL && tripi_gguf_num_tensors(gs) == 4u, "GGUF symlink to regular file opens cleanly");
            tripi_gguf_close(gs);
        }
        unlink(sym_path);

        snprintf(fifo_path, sizeof(fifo_path), "%s/pipe.gguf", dir);
        CHECK(mkfifo(fifo_path, 0600) == 0, "mkfifo gguf");
        CHECK(tripi_gguf_open(fifo_path) == NULL, "GGUF FIFO rejected immediately via O_NONBLOCK + S_ISREG");

        snprintf(sym_fifo, sizeof(sym_fifo), "%s/link_pipe.gguf", dir);
        CHECK(symlink(fifo_path, sym_fifo) == 0, "symlink gguf fifo");
        CHECK(tripi_gguf_open(sym_fifo) == NULL, "GGUF symlink to FIFO rejected via O_NONBLOCK + S_ISREG");
        unlink(sym_fifo);
        unlink(fifo_path);

        snprintf(sym_dir, sizeof(sym_dir), "%s/link_dir.gguf", dir);
        CHECK(symlink(dir, sym_dir) == 0, "symlink gguf dir");
        CHECK(tripi_gguf_open(sym_dir) == NULL, "GGUF symlink to directory rejected via S_ISREG");
        unlink(sym_dir);

        CHECK(tripi_gguf_open(dir) == NULL, "GGUF directory rejected via S_ISREG");
        unlink(path);

        /* Standard GGML scalar types 24..28 (I8, I16, I32, I64, F64) must be recognized */
        {
            const uint32_t scalar_types[5] = { 24, 25, 26, 27, 28 };
            const uint32_t scalar_bytes[5] = { 1, 2, 4, 8, 8 };
            for (int si = 0; si < 5; si++) {
                uint32_t be = 0, bb = 0;
                const char *nm = NULL;
                CHECK(tripi_ggml_type_info((int32_t)scalar_types[si], &nm, &be, &bb) == 0 &&
                      nm != NULL && be == 1u && bb == scalar_bytes[si],
                      "GGML scalar type %u info valid", scalar_types[si]);
            }
            ByteVec gb = {0};
            uint8_t z32[32] = {0};
            bv_put(&gb, "GGUF", 4);
            bv_u32(&gb, 3);
            bv_u64(&gb, 1);
            bv_u64(&gb, 0);
            bv_str(&gb, "d2t"); bv_u32(&gb, 1); bv_u64(&gb, 4); bv_u32(&gb, 27 /* GGML_TYPE_I64 */); bv_u64(&gb, 0);
            bv_pad32(&gb);
            bv_put(&gb, z32, sizeof(z32));
            snprintf(path, sizeof(path), "%s/i64_scalar.gguf", dir);
            CHECK(write_file_bytes(path, gb.data, gb.len) == 0, "write i64_scalar.gguf");
            bv_free(&gb);
            TriPiGguf *gi = tripi_gguf_open(path);
            const TriPiGgufTensor *td = gi ? tripi_gguf_find_tensor(gi, "d2t") : NULL;
            CHECK(gi != NULL && tripi_gguf_num_tensors(gi) == 1u && td != NULL &&
                  td->ggml_type == 27 && td->nbytes == 32u,
                  "GGUF with GGML_TYPE_I64 tensor opens cleanly");
            tripi_gguf_close(gi);
            unlink(path);
        }
    }

    /* 3. dims[i] == 0 and ndims == 0 rejections */
    const struct {
        const char *tag;
        uint32_t    ndims;
        uint64_t    dims[4];
        uint32_t    gtype;
        size_t      data_len;
    } bad_tensors[] = {
        { "ndims0",        0, {0, 0, 0, 0},                    0 /* F32 */,  64 },
        { "dim0_zero",     1, {0, 0, 0, 0},                    0 /* F32 */,  64 },
        { "dim1_zero",     2, {4, 0, 0, 0},                    0 /* F32 */,  64 },
        { "dim_mid_zero",  3, {2, 0, 3, 0},                    0 /* F32 */,  64 },
        { "unknown_type",  1, {4, 0, 0, 0},                  999 /* bad */,  64 },
        { "neg_type",      1, {4, 0, 0, 0},           0xFFFFFFFFu /* bad */, 64 },
        { "q8_ne_unalign", 1, {30, 0, 0, 0},                   8 /* Q8_0 */, 64 },
        { "q8_d0_unalign", 2, {16, 2, 0, 0},                   8 /* Q8_0 */, 64 },
        { "q4k_unalign",   1, {128, 0, 0, 0},                 12 /* Q4_K */, 256 },
        { "ne_overflow",   2, {1ULL << 33, 1ULL << 33, 0, 0},  0 /* F32 */,  64 },
        { "f32_nb_ovf",    1, {(UINT64_MAX / 4ULL) + 1ULL, 0, 0, 0}, 0,      64 },
        { "q8_rb_ovf",     1, {((UINT64_MAX / 34ULL) + 1ULL) * 32ULL, 0, 0, 0}, 8, 64 },
    };
    for (size_t i = 0; i < sizeof(bad_tensors) / sizeof(bad_tensors[0]); i++) {
        ByteVec b = {0};
        bv_put(&b, "GGUF", 4);
        bv_u32(&b, 3);
        bv_u64(&b, 1);
        bv_u64(&b, 0);
        bv_str(&b, "w");
        bv_u32(&b, bad_tensors[i].ndims);
        for (uint32_t d = 0; d < bad_tensors[i].ndims; d++) bv_u64(&b, bad_tensors[i].dims[d]);
        bv_u32(&b, bad_tensors[i].gtype);
        bv_u64(&b, 0);
        bv_pad32(&b);
        uint8_t z[256] = {0};
        bv_put(&b, z, bad_tensors[i].data_len);
        snprintf(path, sizeof(path), "%s/bad_%s.gguf", dir, bad_tensors[i].tag);
        CHECK(write_file_bytes(path, b.data, b.len) == 0, "write %s", bad_tensors[i].tag);
        bv_free(&b);
        TriPiGguf *g = tripi_gguf_open(path);
        CHECK(g == NULL, "malformed GGUF '%s' must be rejected", bad_tensors[i].tag);
        tripi_gguf_close(g);
        unlink(path);
    }

    /* 4. Duplicate KV key rejection */
    {
        ByteVec b = {0};
        bv_put(&b, "GGUF", 4);
        bv_u32(&b, 3); bv_u64(&b, 0); bv_u64(&b, 2);
        bv_str(&b, "general.name"); bv_u32(&b, TRIPI_GGUF_TYPE_STRING); bv_str(&b, "a");
        bv_str(&b, "general.name"); bv_u32(&b, TRIPI_GGUF_TYPE_STRING); bv_str(&b, "b");
        snprintf(path, sizeof(path), "%s/dup_kv.gguf", dir);
        CHECK(write_file_bytes(path, b.data, b.len) == 0, "write dup_kv");
        bv_free(&b);
        CHECK(tripi_gguf_open(path) == NULL, "duplicate KV key rejected");
        unlink(path);
    }

    /* 5. Duplicate tensor name rejection */
    {
        ByteVec b = {0};
        bv_put(&b, "GGUF", 4);
        bv_u32(&b, 3); bv_u64(&b, 2); bv_u64(&b, 0);
        bv_str(&b, "dup.w"); bv_u32(&b, 1); bv_u64(&b, 4); bv_u32(&b, 0); bv_u64(&b, 0);
        bv_str(&b, "dup.w"); bv_u32(&b, 1); bv_u64(&b, 4); bv_u32(&b, 0); bv_u64(&b, 16);
        bv_pad32(&b);
        uint8_t z[64] = {0};
        bv_put(&b, z, sizeof(z));
        snprintf(path, sizeof(path), "%s/dup_t.gguf", dir);
        CHECK(write_file_bytes(path, b.data, b.len) == 0, "write dup_t");
        bv_free(&b);
        CHECK(tripi_gguf_open(path) == NULL, "duplicate tensor name rejected");
        unlink(path);
    }

    /* 6. Cumulative metadata allocation cap:
     *    (a) 10 KVs x 30 MiB UINT8 arrays in a sparse file (= 300 MiB > 256 MiB cap, each < 64 MiB)
     *    (b) String-array bomb: 10M empty strings in sparse file (10M * 33B > 256 MiB cap)
     *    (c) Valid 10,000-token tokenizer metadata succeeds cleanly */
    {
        snprintf(path, sizeof(path), "%s/meta_bomb_cumul.gguf", dir);
        int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0600);
        CHECK(fd >= 0, "create sparse cumul bomb");
        const uint64_t chunk_sz = 30ULL * 1024ULL * 1024ULL;
        const int n_kv_bomb = 10;
        ByteVec hdr = {0};
        bv_put(&hdr, "GGUF", 4);
        bv_u32(&hdr, 3); bv_u64(&hdr, 0); bv_u64(&hdr, (uint64_t)n_kv_bomb);
        CHECK(write(fd, hdr.data, hdr.len) == (ssize_t)hdr.len, "write hdr");
        off_t pos = (off_t)hdr.len;
        bv_free(&hdr);
        for (int i = 0; i < n_kv_bomb; i++) {
            ByteVec kh = {0};
            char kname[32];
            snprintf(kname, sizeof(kname), "blob.%d", i);
            bv_str(&kh, kname);
            bv_u32(&kh, TRIPI_GGUF_TYPE_ARRAY);
            bv_u32(&kh, TRIPI_GGUF_TYPE_UINT8);
            bv_u64(&kh, chunk_sz);
            CHECK(lseek(fd, pos, SEEK_SET) == pos, "lseek");
            CHECK(write(fd, kh.data, kh.len) == (ssize_t)kh.len, "write kv hdr");
            pos += (off_t)kh.len + (off_t)chunk_sz;
            bv_free(&kh);
        }
        CHECK(ftruncate(fd, pos) == 0, "ftruncate sparse cumul bomb");
        close(fd);
        CHECK(tripi_gguf_open(path) == NULL, "cumulative >256 MiB metadata bomb rejected without OOM");
        unlink(path);
    }
    {
        snprintf(path, sizeof(path), "%s/meta_bomb_strarr.gguf", dir);
        int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0600);
        CHECK(fd >= 0, "create sparse strarr bomb");
        const uint64_t cnt = 10000000ULL; /* 10M empty strings: 80 MB sparse, >330 MiB heap */
        ByteVec hdr = {0};
        bv_put(&hdr, "GGUF", 4);
        bv_u32(&hdr, 3); bv_u64(&hdr, 0); bv_u64(&hdr, 1);
        bv_str(&hdr, "tokenizer.ggml.tokens");
        bv_u32(&hdr, TRIPI_GGUF_TYPE_ARRAY);
        bv_u32(&hdr, TRIPI_GGUF_TYPE_STRING);
        bv_u64(&hdr, cnt);
        CHECK(write(fd, hdr.data, hdr.len) == (ssize_t)hdr.len, "write strarr hdr");
        off_t total_sz = (off_t)hdr.len + (off_t)(cnt * 8ULL);
        bv_free(&hdr);
        CHECK(ftruncate(fd, total_sz) == 0, "ftruncate strarr bomb");
        close(fd);
        CHECK(tripi_gguf_open(path) == NULL, "10M-element string-array metadata bomb rejected");
        unlink(path);
    }
    {
        ByteVec b = {0};
        bv_put(&b, "GGUF", 4);
        bv_u32(&b, 3); bv_u64(&b, 0); bv_u64(&b, 2);
        bv_str(&b, "tokenizer.ggml.tokens");
        bv_u32(&b, TRIPI_GGUF_TYPE_ARRAY);
        bv_u32(&b, TRIPI_GGUF_TYPE_STRING);
        bv_u64(&b, 10000);
        for (int i = 0; i < 10000; i++) {
            char tok[24];
            snprintf(tok, sizeof(tok), "tok_%05d", i);
            bv_str(&b, tok);
        }
        bv_str(&b, "tokenizer.ggml.scores");
        bv_u32(&b, TRIPI_GGUF_TYPE_ARRAY);
        bv_u32(&b, TRIPI_GGUF_TYPE_FLOAT32);
        bv_u64(&b, 10000);
        for (int i = 0; i < 10000; i++) {
            float sc = -(float)i * 0.01f;
            bv_put(&b, &sc, 4);
        }
        snprintf(path, sizeof(path), "%s/valid_vocab_10k.gguf", dir);
        CHECK(write_file_bytes(path, b.data, b.len) == 0, "write valid_vocab_10k");
        bv_free(&b);
        TriPiGguf *g = tripi_gguf_open(path);
        CHECK(g != NULL, "valid 10K tokenizer GGUF opens cleanly within cap");
        if (g) {
            const TriPiGgufKv *kv = tripi_gguf_find_kv(g, "tokenizer.ggml.tokens");
            CHECK(kv != NULL && kv->vtype == TRIPI_GGUF_TYPE_ARRAY && kv->v.arr.count == 10000,
                  "10K token array intact");
            tripi_gguf_close(g);
        }
        unlink(path);
    }

    CHECK(rmdir(dir) == 0, "rmdir gguf tmp");
    printf("ok (4) GGUF hardening: 3D/4D transpose, zero-dim, scalar I8-F64, unknown-type, block-align, overflow, dup-kv/tensor, meta-cap, symlink/FIFO S_ISREG\n");
}

/* ---- Phase 1.3a SafeTensors Hardening Regression Tests ---- */

static void test_st_hardening_regressions(void) {
    char err[256] = {0};
    const uint8_t z4[4] = {0};

    /* 1. Valid multi-byte UTF-8 tensor names & metadata (2-, 3-, 4-byte + surrogate pair) */
    {
        const char *valid_utf8_hdr =
            "{\"__metadata__\":{\"note\":\"caf\\u00e9 \xC3\xA9 \xE2\x82\xAC \xF0\x9F\x98\x80\"},"
            "\"w_\xC3\xA9_\xE4\xB8\xAD_\xF0\x9F\x98\x80\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}";
        size_t sz = 0;
        uint8_t *buf = make_raw_st(valid_utf8_hdr, z4, sizeof(z4), &sz);
        TriPiSafetensors *st = tripi_st_open_buffer(buf, sz, err, sizeof(err));
        CHECK(st != NULL, "valid UTF-8 safetensors accepted: %s", err);
        tripi_st_close(st);
        free(buf);
    }

    /* 2. Invalid raw UTF-8 sequences & escaped duplicate tensor names MUST be rejected */
    const struct {
        const char *tag;
        const char *hdr;
    } bad_utf8[] = {
        { "lone_cont",      "{\"a\x80\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}" },
        { "overlong_2_c0",  "{\"a\xC0\x80\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}" },
        { "overlong_2_c1",  "{\"a\xC1\xBF\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}" },
        { "trunc_2byte",    "{\"a\xC2\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}" },
        { "overlong_3byte", "{\"a\xE0\x80\x80\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}" },
        { "overlong_3_9f",  "{\"a\xE0\x9F\xBF\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}" },
        { "utf8_surr_hi",   "{\"a\xED\xA0\x80\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}" },
        { "utf8_surr_lo",   "{\"a\xED\xBF\xBF\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}" },
        { "trunc_3byte",    "{\"a\xE2\x82\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}" },
        { "overlong_4byte", "{\"a\xF0\x80\x80\x80\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}" },
        { "above_10ffff",   "{\"a\xF4\x90\x80\x80\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}" },
        { "bad_lead_f5",    "{\"a\xF5\x80\x80\x80\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}" },
        { "bad_byte_ff",    "{\"a\xFF\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}" },
        { "bad_utf8_meta",  "{\"__metadata__\":{\"k\":\"\xED\xA0\x80\"},\"a\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}" },
        { "escaped_dup",    "{\"a\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]},\"\\u0061\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}" },
    };
    for (size_t i = 0; i < sizeof(bad_utf8) / sizeof(bad_utf8[0]); i++) {
        size_t sz = 0;
        uint8_t *b = make_raw_st(bad_utf8[i].hdr, z4, sizeof(z4), &sz);
        err[0] = '\0';
        TriPiSafetensors *st = tripi_st_open_buffer(b, sz, err, sizeof(err));
        CHECK(st == NULL, "invalid UTF-8 / escaped dup '%s' rejected", bad_utf8[i].tag);
        tripi_st_close(st);
        free(b);
    }

    /* 3. Filesystem tests: symlink-to-regular allowed, FIFO & symlink-to-FIFO/dir rejected, multi-shard dup, snprintf truncation */
    char dir_tmpl[] = "/tmp/tripi_st_hard_XXXXXX";
    char *dir = mkdtemp(dir_tmpl);
    CHECK(dir != NULL, "mkdtemp st");

    size_t a_sz = 0, b_sz = 0;
    uint8_t *a_buf = make_raw_st("{\"t_a\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}", z4, 4, &a_sz);
    uint8_t *b_buf = make_raw_st("{\"t_b\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}", z4, 4, &b_sz);

    char shard1[512], shard2[512], sym_file[512], sym_dir[512], fifo_path[512], sym_fifo[512], sym_sub[512];
    snprintf(shard1, sizeof(shard1), "%s/model-00001.safetensors", dir);
    snprintf(shard2, sizeof(shard2), "%s/model-00002.safetensors", dir);
    CHECK(write_file_bytes(shard1, a_buf, a_sz) == 0, "write shard1");
    CHECK(write_file_bytes(shard2, b_buf, b_sz) == 0, "write shard2");

    /* Valid regular file and valid directory of shards both open cleanly */
    TriPiSafetensors *st_f = tripi_st_open(shard1, err, sizeof(err));
    CHECK(st_f != NULL && tripi_st_num_tensors(st_f) == 1, "regular safetensors file opens: %s", err);
    tripi_st_close(st_f);

    TriPiSafetensors *st_d = tripi_st_open(dir, err, sizeof(err));
    CHECK(st_d != NULL && tripi_st_num_tensors(st_d) == 2, "regular safetensors dir opens: %s", err);
    tripi_st_close(st_d);

    /* Symlink to regular file opens cleanly (supports HF Hub snapshots -> blobs) */
    snprintf(sym_file, sizeof(sym_file), "%s_link.safetensors", dir);
    CHECK(symlink(shard1, sym_file) == 0, "symlink shard1");
    {
        TriPiSafetensors *st_sym = tripi_st_open(sym_file, err, sizeof(err));
        CHECK(st_sym != NULL && tripi_st_num_tensors(st_sym) == 1, "symlink safetensors regular file opens: %s", err);
        tripi_st_close(st_sym);
    }
    unlink(sym_file);

    /* Symlink to directory opens cleanly (supports HF Hub snapshot dirs) */
    snprintf(sym_dir, sizeof(sym_dir), "%s_symlink_dir", dir);
    CHECK(symlink(dir, sym_dir) == 0, "symlink dir");
    {
        TriPiSafetensors *st_sdir = tripi_st_open(sym_dir, err, sizeof(err));
        CHECK(st_sdir != NULL && tripi_st_num_tensors(st_sdir) == 2, "symlink safetensors dir opens: %s", err);
        tripi_st_close(st_sdir);
    }
    unlink(sym_dir);

    /* FIFO, symlink-to-FIFO, and symlink-to-dir named *.safetensors rejected immediately without blocking */
    snprintf(fifo_path, sizeof(fifo_path), "%s/evil.safetensors", dir);
    CHECK(mkfifo(fifo_path, 0600) == 0, "mkfifo st");
    CHECK(tripi_st_open(fifo_path, err, sizeof(err)) == NULL, "FIFO safetensors rejected directly");
    CHECK(tripi_st_open(dir, err, sizeof(err)) == NULL, "FIFO shard inside dir rejected");

    snprintf(sym_fifo, sizeof(sym_fifo), "%s_link_fifo.safetensors", dir);
    CHECK(symlink(fifo_path, sym_fifo) == 0, "symlink fifo st");
    CHECK(tripi_st_open(sym_fifo, err, sizeof(err)) == NULL, "symlink to FIFO safetensors rejected");
    unlink(sym_fifo);
    unlink(fifo_path);

    snprintf(sym_sub, sizeof(sym_sub), "%s/dir_shard.safetensors", dir);
    CHECK(symlink(dir, sym_sub) == 0, "symlink dir as shard");
    CHECK(tripi_st_open(dir, err, sizeof(err)) == NULL, "dir containing symlink-to-dir *.safetensors rejected via S_ISREG");
    unlink(sym_sub);

    /* Multi-shard duplicate tensor name rejected across shards */
    CHECK(write_file_bytes(shard2, a_buf, a_sz) == 0, "overwrite shard2 with dup tensor");
    err[0] = '\0';
    CHECK(tripi_st_open(dir, err, sizeof(err)) == NULL && strstr(err, "duplicate") != NULL,
          "cross-shard duplicate tensor rejected (err=%s)", err);
    unlink(shard1);
    unlink(shard2);

    /* Directory + shard filename snprintf truncation (> 1024 bytes) rejected cleanly */
    {
        char nested[1400];
        char levels[6][1400];
        char seg[181];
        memset(seg, 'd', 180);
        seg[180] = '\0';
        snprintf(nested, sizeof(nested), "%s", dir);
        int depth = 0;
        for (int k = 0; k < 5; k++) {
            size_t cur_len = strlen(nested);
            int n = snprintf(nested + cur_len, sizeof(nested) - cur_len, "/%s", seg);
            CHECK(n > 0 && cur_len + (size_t)n < sizeof(nested), "build nested path");
            CHECK(mkdir(nested, 0700) == 0, "mkdir nested level %d", k);
            snprintf(levels[depth++], sizeof(levels[0]), "%s", nested);
        }
        /* nested is ~930 chars; shard name is 140 chars -> combined ~1071 >= 1024 */
        char long_name[160];
        memset(long_name, 's', 120);
        snprintf(long_name + 120, sizeof(long_name) - 120, ".safetensors");
        char long_shard[1600];
        snprintf(long_shard, sizeof(long_shard), "%s/%s", nested, long_name);
        CHECK(strlen(long_shard) >= 1024u, "combined path exceeds 1024 (%zu)", strlen(long_shard));
        CHECK(write_file_bytes(long_shard, a_buf, a_sz) == 0, "write deep shard");

        err[0] = '\0';
        TriPiSafetensors *st_trunc = tripi_st_open(nested, err, sizeof(err));
        CHECK(st_trunc == NULL && err[0] != '\0',
              "overlong dir+shard path rejected instead of truncating (err=%s)", err);
        tripi_st_close(st_trunc);

        unlink(long_shard);
        for (int k = depth - 1; k >= 0; k--) CHECK(rmdir(levels[k]) == 0, "rmdir nested %d", k);
    }

    free(a_buf);
    free(b_buf);
    CHECK(rmdir(dir) == 0, "rmdir st tmp");
    printf("ok (5) SafeTensors hardening: UTF-8 validation, escaped/cross-shard dups, snprintf truncation, symlink/FIFO S_ISREG\n");
}

/* ---- Phase 2a: CSPRNG, Keyed SipHash-2-4, JSON Hardening & Hash-Flooding Tests ---- */

static uint64_t test_ref_fnv1a64(const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; i++) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static uint64_t test_monotonic_ms(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0;
    return (uint64_t)ts.tv_sec * 1000ULL + (uint64_t)(ts.tv_nsec / 1000000L);
}

/*
 * Generate 2^11 = 2048 distinct 33-byte lowercase ASCII keys that ALL collide on
 * the low 14 bits of unkeyed FNV-1a-64 ((fnv1a(k) & 0x3FFF) identical).
 * In any FNV-1a power-of-two table of size <= 16384, all 2048 keys hit 1 bucket.
 */
#define FNV_FLOOD_STAGES 11
#define FNV_FLOOD_COUNT  (1u << FNV_FLOOD_STAGES) /* 2048 */
#define FNV_FLOOD_KEYLEN (FNV_FLOOD_STAGES * 3u)  /* 33 */
#define FNV_FLOOD_MOD    16384u                   /* 2^14 */
#define FNV_FLOOD_MASK   (FNV_FLOOD_MOD - 1u)

static void generate_fnv1a_colliding_keys(char keys[FNV_FLOOD_COUNT][FNV_FLOOD_KEYLEN + 1u]) {
    char blk[FNV_FLOOD_STAGES][2][3];
    uint64_t cur_h = 14695981039346656037ULL & (uint64_t)FNV_FLOOD_MASK;
    int seen[FNV_FLOOD_MOD];

    for (int st = 0; st < FNV_FLOOD_STAGES; st++) {
        for (uint32_t i = 0; i < FNV_FLOOD_MOD; i++) seen[i] = -1;
        bool found = false;
        for (int idx = 0; idx < 26 * 26 * 26; idx++) {
            char c0 = (char)('a' + (idx / (26 * 26)) % 26);
            char c1 = (char)('a' + (idx / 26) % 26);
            char c2 = (char)('a' + idx % 26);
            uint64_t h = cur_h;
            h = (h ^ (uint8_t)c0) * 1099511628211ULL;
            h = (h ^ (uint8_t)c1) * 1099511628211ULL;
            h = (h ^ (uint8_t)c2) * 1099511628211ULL;
            uint32_t rem = (uint32_t)(h & (uint64_t)FNV_FLOOD_MASK);
            if (seen[rem] >= 0) {
                int p = seen[rem];
                blk[st][0][0] = (char)('a' + (p / (26 * 26)) % 26);
                blk[st][0][1] = (char)('a' + (p / 26) % 26);
                blk[st][0][2] = (char)('a' + p % 26);
                blk[st][1][0] = c0;
                blk[st][1][1] = c1;
                blk[st][1][2] = c2;
                cur_h = rem;
                found = true;
                break;
            }
            seen[rem] = idx;
        }
        CHECK(found, "FNV-1a collision pair found at stage %d", st);
    }

    for (uint32_t m = 0; m < FNV_FLOOD_COUNT; m++) {
        for (int st = 0; st < FNV_FLOOD_STAGES; st++) {
            int bit = (int)((m >> st) & 1u);
            memcpy(keys[m] + (size_t)st * 3u, blk[st][bit], 3u);
        }
        keys[m][FNV_FLOOD_KEYLEN] = '\0';
    }
}

typedef struct {
    pthread_barrier_t *bar;
    uint64_t           out_hash;
    int                bad;
} SipProcThreadArg;

static void *siphash_proc_worker(void *arg) {
    SipProcThreadArg *a = (SipProcThreadArg *)arg;
    pthread_barrier_wait(a->bar);
    uint64_t h0 = tripi_siphash24_proc("tripi-concurrent-proc-key", 25u);
    for (int i = 0; i < 500; i++) {
        if (tripi_siphash24_proc("tripi-concurrent-proc-key", 25u) != h0) {
            a->bad = 1;
            break;
        }
        uint64_t k0 = 0, k1 = 0;
        tripi_siphash24_random_key(&k0, &k1);
        (void)tripi_siphash24("probe", 5u, k0, k1);
    }
    a->out_hash = h0;
    return NULL;
}

static void test_siphash_and_csprng(void) {
    /* 1. All 64 official Aumasson-Bernstein SipHash-2-4 test vectors (len=0..63). */
    static const uint8_t k_vectors[64][8] = {
        { 0x31, 0x0e, 0x0e, 0xdd, 0x47, 0xdb, 0x6f, 0x72 },
        { 0xfd, 0x67, 0xdc, 0x93, 0xc5, 0x39, 0xf8, 0x74 },
        { 0x5a, 0x4f, 0xa9, 0xd9, 0x09, 0x80, 0x6c, 0x0d },
        { 0x2d, 0x7e, 0xfb, 0xd7, 0x96, 0x66, 0x67, 0x85 },
        { 0xb7, 0x87, 0x71, 0x27, 0xe0, 0x94, 0x27, 0xcf },
        { 0x8d, 0xa6, 0x99, 0xcd, 0x64, 0x55, 0x76, 0x18 },
        { 0xce, 0xe3, 0xfe, 0x58, 0x6e, 0x46, 0xc9, 0xcb },
        { 0x37, 0xd1, 0x01, 0x8b, 0xf5, 0x00, 0x02, 0xab },
        { 0x62, 0x24, 0x93, 0x9a, 0x79, 0xf5, 0xf5, 0x93 },
        { 0xb0, 0xe4, 0xa9, 0x0b, 0xdf, 0x82, 0x00, 0x9e },
        { 0xf3, 0xb9, 0xdd, 0x94, 0xc5, 0xbb, 0x5d, 0x7a },
        { 0xa7, 0xad, 0x6b, 0x22, 0x46, 0x2f, 0xb3, 0xf4 },
        { 0xfb, 0xe5, 0x0e, 0x86, 0xbc, 0x8f, 0x1e, 0x75 },
        { 0x90, 0x3d, 0x84, 0xc0, 0x27, 0x56, 0xea, 0x14 },
        { 0xee, 0xf2, 0x7a, 0x8e, 0x90, 0xca, 0x23, 0xf7 },
        { 0xe5, 0x45, 0xbe, 0x49, 0x61, 0xca, 0x29, 0xa1 },
        { 0xdb, 0x9b, 0xc2, 0x57, 0x7f, 0xcc, 0x2a, 0x3f },
        { 0x94, 0x47, 0xbe, 0x2c, 0xf5, 0xe9, 0x9a, 0x69 },
        { 0x9c, 0xd3, 0x8d, 0x96, 0xf0, 0xb3, 0xc1, 0x4b },
        { 0xbd, 0x61, 0x79, 0xa7, 0x1d, 0xc9, 0x6d, 0xbb },
        { 0x98, 0xee, 0xa2, 0x1a, 0xf2, 0x5c, 0xd6, 0xbe },
        { 0xc7, 0x67, 0x3b, 0x2e, 0xb0, 0xcb, 0xf2, 0xd0 },
        { 0x88, 0x3e, 0xa3, 0xe3, 0x95, 0x67, 0x53, 0x93 },
        { 0xc8, 0xce, 0x5c, 0xcd, 0x8c, 0x03, 0x0c, 0xa8 },
        { 0x94, 0xaf, 0x49, 0xf6, 0xc6, 0x50, 0xad, 0xb8 },
        { 0xea, 0xb8, 0x85, 0x8a, 0xde, 0x92, 0xe1, 0xbc },
        { 0xf3, 0x15, 0xbb, 0x5b, 0xb8, 0x35, 0xd8, 0x17 },
        { 0xad, 0xcf, 0x6b, 0x07, 0x63, 0x61, 0x2e, 0x2f },
        { 0xa5, 0xc9, 0x1d, 0xa7, 0xac, 0xaa, 0x4d, 0xde },
        { 0x71, 0x65, 0x95, 0x87, 0x66, 0x50, 0xa2, 0xa6 },
        { 0x28, 0xef, 0x49, 0x5c, 0x53, 0xa3, 0x87, 0xad },
        { 0x42, 0xc3, 0x41, 0xd8, 0xfa, 0x92, 0xd8, 0x32 },
        { 0xce, 0x7c, 0xf2, 0x72, 0x2f, 0x51, 0x27, 0x71 },
        { 0xe3, 0x78, 0x59, 0xf9, 0x46, 0x23, 0xf3, 0xa7 },
        { 0x38, 0x12, 0x05, 0xbb, 0x1a, 0xb0, 0xe0, 0x12 },
        { 0xae, 0x97, 0xa1, 0x0f, 0xd4, 0x34, 0xe0, 0x15 },
        { 0xb4, 0xa3, 0x15, 0x08, 0xbe, 0xff, 0x4d, 0x31 },
        { 0x81, 0x39, 0x62, 0x29, 0xf0, 0x90, 0x79, 0x02 },
        { 0x4d, 0x0c, 0xf4, 0x9e, 0xe5, 0xd4, 0xdc, 0xca },
        { 0x5c, 0x73, 0x33, 0x6a, 0x76, 0xd8, 0xbf, 0x9a },
        { 0xd0, 0xa7, 0x04, 0x53, 0x6b, 0xa9, 0x3e, 0x0e },
        { 0x92, 0x59, 0x58, 0xfc, 0xd6, 0x42, 0x0c, 0xad },
        { 0xa9, 0x15, 0xc2, 0x9b, 0xc8, 0x06, 0x73, 0x18 },
        { 0x95, 0x2b, 0x79, 0xf3, 0xbc, 0x0a, 0xa6, 0xd4 },
        { 0xf2, 0x1d, 0xf2, 0xe4, 0x1d, 0x45, 0x35, 0xf9 },
        { 0x87, 0x57, 0x75, 0x19, 0x04, 0x8f, 0x53, 0xa9 },
        { 0x10, 0xa5, 0x6c, 0xf5, 0xdf, 0xcd, 0x9a, 0xdb },
        { 0xeb, 0x75, 0x09, 0x5c, 0xcd, 0x98, 0x6c, 0xd0 },
        { 0x51, 0xa9, 0xcb, 0x9e, 0xcb, 0xa3, 0x12, 0xe6 },
        { 0x96, 0xaf, 0xad, 0xfc, 0x2c, 0xe6, 0x66, 0xc7 },
        { 0x72, 0xfe, 0x52, 0x97, 0x5a, 0x43, 0x64, 0xee },
        { 0x5a, 0x16, 0x45, 0xb2, 0x76, 0xd5, 0x92, 0xa1 },
        { 0xb2, 0x74, 0xcb, 0x8e, 0xbf, 0x87, 0x87, 0x0a },
        { 0x6f, 0x9b, 0xb4, 0x20, 0x3d, 0xe7, 0xb3, 0x81 },
        { 0xea, 0xec, 0xb2, 0xa3, 0x0b, 0x22, 0xa8, 0x7f },
        { 0x99, 0x24, 0xa4, 0x3c, 0xc1, 0x31, 0x57, 0x24 },
        { 0xbd, 0x83, 0x8d, 0x3a, 0xaf, 0xbf, 0x8d, 0xb7 },
        { 0x0b, 0x1a, 0x2a, 0x32, 0x65, 0xd5, 0x1a, 0xea },
        { 0x13, 0x50, 0x79, 0xa3, 0x23, 0x1c, 0xe6, 0x60 },
        { 0x93, 0x2b, 0x28, 0x46, 0xe4, 0xd7, 0x06, 0x66 },
        { 0xe1, 0x91, 0x5f, 0x5c, 0xb1, 0xec, 0xa4, 0x6c },
        { 0xf3, 0x25, 0x96, 0x5c, 0xa1, 0x6d, 0x62, 0x9f },
        { 0x57, 0x5f, 0xf2, 0x8e, 0x60, 0x38, 0x1b, 0xe5 },
        { 0x72, 0x45, 0x06, 0xeb, 0x4c, 0x32, 0x8a, 0x95 }
    };
    const uint64_t ref_k0 = 0x0706050403020100ULL;
    const uint64_t ref_k1 = 0x0f0e0d0c0b0a0908ULL;
    uint8_t msg[67];
    for (int i = 0; i < 64; i++) msg[i + 3] = (uint8_t)i; /* unaligned +3 offset */
    for (int len = 0; len < 64; len++) {
        uint64_t got = tripi_siphash24(msg + 3, (size_t)len, ref_k0, ref_k1);
        uint64_t exp = tripi_siphash_load_le64(k_vectors[len]);
        CHECK(got == exp, "SipHash-2-4 vector len=%d: got=0x%016llx exp=0x%016llx",
              len, (unsigned long long)got, (unsigned long long)exp);
    }
    CHECK(tripi_siphash24(msg + 3, 15u, ref_k0, ref_k1) == 0xa129ca6149be45e5ULL,
          "SipHash-2-4 canonical 15-byte vector");
    CHECK(tripi_siphash24(NULL, 0u, ref_k0, ref_k1) == 0x726fdb47dd0e0e31ULL,
          "SipHash-2-4 NULL len=0 matches empty vector");

    /* 2. CSPRNG entropy, uniqueness, boundary args, and errno preservation */
    CHECK(tripi_csprng_bytes(NULL, 0u) == true, "csprng len=0 succeeds");
    CHECK(tripi_csprng_bytes(NULL, 16u) == false, "csprng NULL len>0 fails cleanly");
    errno = ENOENT;
    uint8_t samples[8][32];
    for (int i = 0; i < 8; i++) {
        memset(samples[i], 0, sizeof(samples[i]));
        CHECK(tripi_csprng_bytes(samples[i], sizeof(samples[i])) == true, "csprng sample %d", i);
        bool all_zero = true;
        for (size_t j = 0; j < sizeof(samples[i]); j++) {
            if (samples[i][j] != 0u) { all_zero = false; break; }
        }
        CHECK(!all_zero, "csprng sample %d non-zero", i);
        for (int p = 0; p < i; p++) {
            CHECK(memcmp(samples[i], samples[p], sizeof(samples[i])) != 0,
                  "csprng sample %d distinct from %d", i, p);
        }
    }
    CHECK(errno == ENOENT, "csprng preserves caller errno");

    uint8_t big_rnd[512];
    CHECK(tripi_csprng_bytes(big_rnd, sizeof(big_rnd)) == true, "csprng 512 bytes");
    bool seen_byte[256] = {0};
    int uniq_bytes = 0;
    for (size_t i = 0; i < sizeof(big_rnd); i++) {
        if (!seen_byte[big_rnd[i]]) { seen_byte[big_rnd[i]] = true; uniq_bytes++; }
    }
    CHECK(uniq_bytes > 150, "csprng 512B has high byte diversity (%d distinct bytes)", uniq_bytes);

    /* Fallback mixer produces non-zero distinct entropy across calls */
    uint8_t fb1[24] = {0}, fb2[24] = {0};
    tripi_csprng_fallback_fill(fb1, sizeof(fb1));
    tripi_csprng_fallback_fill(fb2, sizeof(fb2));
    CHECK(memcmp(fb1, fb2, sizeof(fb1)) != 0, "fallback entropy distinct across calls");

    /* 3. Per-table random key generation & key sensitivity */
    uint64_t rk0[8], rk1[8];
    for (int i = 0; i < 8; i++) {
        tripi_siphash24_random_key(&rk0[i], &rk1[i]);
        CHECK((rk0[i] | rk1[i]) != 0ULL, "random key %d non-zero", i);
        for (int p = 0; p < i; p++) {
            CHECK(rk0[i] != rk0[p] || rk1[i] != rk1[p], "random key %d distinct from %d", i, p);
        }
    }
    CHECK(tripi_siphash24("same-input", 10u, rk0[0], rk1[0]) !=
          tripi_siphash24("same-input", 10u, rk0[1], rk1[1]),
          "different random keys produce different SipHash-2-4 digests");

    /* 4. Concurrent tripi_siphash24_proc() initialization across 8 threads */
    pthread_barrier_t bar;
    CHECK(pthread_barrier_init(&bar, NULL, 8u) == 0, "pthread_barrier_init");
    pthread_t th[8];
    SipProcThreadArg args[8];
    for (int i = 0; i < 8; i++) {
        args[i].bar = &bar;
        args[i].out_hash = 0;
        args[i].bad = 0;
        CHECK(pthread_create(&th[i], NULL, siphash_proc_worker, &args[i]) == 0, "pthread_create %d", i);
    }
    for (int i = 0; i < 8; i++) pthread_join(th[i], NULL);
    pthread_barrier_destroy(&bar);
    for (int i = 0; i < 8; i++) {
        CHECK(args[i].bad == 0 && args[i].out_hash == args[0].out_hash,
              "concurrent tripi_siphash24_proc thread %d consistent", i);
    }

    /* 5. tripi_sha256_file_{full,fast} FIFO rejection without blocking */
    char dir_tmpl[] = "/tmp/tripi_hash_fifo_XXXXXX";
    char *dir = mkdtemp(dir_tmpl);
    CHECK(dir != NULL, "mkdtemp hash fifo");
    if (dir) {
        char fpath[512], fifo[512], hex[TRIPI_SHA256_HEX];
        snprintf(fpath, sizeof(fpath), "%s/reg.bin", dir);
        snprintf(fifo, sizeof(fifo), "%s/pipe.bin", dir);
        CHECK(write_file_bytes(fpath, "abc", 3u) == 0, "write reg.bin");
        CHECK(tripi_sha256_file_full(fpath, hex) == 0 &&
              strcmp(hex, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad") == 0,
              "sha256_file_full exact SHA-256('abc')");
        CHECK(tripi_sha256_file_fast(fpath, hex) == 0, "sha256_file_fast regular file");
        CHECK(mkfifo(fifo, 0600) == 0, "mkfifo hash");
        CHECK(tripi_sha256_file_full(fifo, hex) != 0, "sha256_file_full rejects FIFO without blocking");
        CHECK(tripi_sha256_file_fast(fifo, hex) != 0, "sha256_file_fast rejects FIFO without blocking");
        CHECK(tripi_sha256_file_full(dir, hex) != 0, "sha256_file_full rejects directory");
        unlink(fifo);
        unlink(fpath);
        CHECK(rmdir(dir) == 0, "rmdir hash fifo");
    }

    printf("ok (6) CSPRNG + SipHash-2-4 (all 64 official vectors, entropy, random keys, 8-thread proc, SHA-256 FIFO guard)\n");
}

static void test_json_and_loaders_phase2(void) {
    /* 1. Generate 2,048 distinct keys that ALL collide on FNV-1a-64 mod 16384 */
    char (*keys)[FNV_FLOOD_KEYLEN + 1u] = calloc(FNV_FLOOD_COUNT, sizeof(*keys));
    CHECK(keys != NULL, "alloc flood keys");
    generate_fnv1a_colliding_keys(keys);

    uint64_t fnv_bucket0 = test_ref_fnv1a64(keys[0], FNV_FLOOD_KEYLEN) & (uint64_t)FNV_FLOOD_MASK;
    uint64_t rk0 = 0, rk1 = 0;
    tripi_siphash24_random_key(&rk0, &rk1);
    uint16_t sip_counts[FNV_FLOOD_MOD];
    memset(sip_counts, 0, sizeof(sip_counts));
    uint32_t sip_distinct = 0, sip_max_chain = 0;
    for (uint32_t i = 0; i < FNV_FLOOD_COUNT; i++) {
        CHECK((test_ref_fnv1a64(keys[i], FNV_FLOOD_KEYLEN) & (uint64_t)FNV_FLOOD_MASK) == fnv_bucket0,
              "key %u collides in FNV-1a mod 16384", i);
        uint32_t sb = (uint32_t)(tripi_siphash24(keys[i], FNV_FLOOD_KEYLEN, rk0, rk1) & (uint64_t)FNV_FLOOD_MASK);
        if (sip_counts[sb] == 0u) sip_distinct++;
        sip_counts[sb]++;
        if (sip_counts[sb] > sip_max_chain) sip_max_chain = sip_counts[sb];
    }
    CHECK(sip_distinct > 1500u && sip_max_chain < 16u,
          "SipHash-2-4 breaks FNV-1a flooding (distinct=%u/2048, max_bucket=%u vs FNV 2048)",
          sip_distinct, sip_max_chain);

    /* 2. JSON KeySet hash-flooding resistance + duplicate detection */
    {
        TriPiJsonBuf jb;
        tripi_jb_init(&jb, FNV_FLOOD_COUNT * 44u);
        tripi_jb_putc(&jb, '{');
        for (uint32_t i = 0; i < FNV_FLOOD_COUNT; i++) {
            if (i > 0u) tripi_jb_putc(&jb, ',');
            tripi_jb_printf(&jb, "\"%s\":%u", keys[i], i);
        }
        tripi_jb_putc(&jb, '}');

        char err[128] = {0};
        uint64_t t0 = test_monotonic_ms();
        TriPiJson *j = tripi_json_parse_ex(jb.buf, jb.len, TRIPI_JSON_PARSE_STRICT, err, sizeof(err));
        uint64_t dt_ms = test_monotonic_ms() - t0;
        CHECK(j != NULL && j->type == TRIPI_JSON_OBJECT && tripi_json_len(j) == FNV_FLOOD_COUNT,
              "strict JSON parsed 2048 FNV-colliding keys (err=%s)", err);
        CHECK(dt_ms < 2000ULL, "strict JSON KeySet completed quickly (%llu ms)", (unsigned long long)dt_ms);
        tripi_json_free(j);

        /* Repeat key #0 at end: strict KeySet must reject duplicate even after SipHash migration */
        jb.len--; /* strip '}' */
        tripi_jb_printf(&jb, ",\"%s\":99999}", keys[0]);
        err[0] = '\0';
        TriPiJson *jdup = tripi_json_parse_ex(jb.buf, jb.len, TRIPI_JSON_PARSE_STRICT, err, sizeof(err));
        CHECK(jdup == NULL && strstr(err, "duplicate") != NULL,
              "strict JSON KeySet rejected duplicate colliding key (err=%s)", err);
        tripi_json_free(jdup);
        tripi_jb_free(&jb);

        /* Boundary around linear -> SipHash KeySet transition (16 -> 17 keys) */
        TriPiJsonBuf jb17;
        tripi_jb_init(&jb17, 512);
        tripi_jb_putc(&jb17, '{');
        for (int i = 0; i < 17; i++) {
            if (i > 0) tripi_jb_putc(&jb17, ',');
            tripi_jb_printf(&jb17, "\"k%d\":%d", i, i);
        }
        tripi_jb_puts(&jb17, ",\"k0\":99}");
        err[0] = '\0';
        TriPiJson *j17 = tripi_json_parse_ex(jb17.buf, jb17.len, TRIPI_JSON_PARSE_STRICT, err, sizeof(err));
        CHECK(j17 == NULL && strstr(err, "duplicate") != NULL,
              "strict JSON KeySet rejected dup across 16->17 rehash boundary (err=%s)", err);
        tripi_json_free(j17);
        tripi_jb_free(&jb17);
    }

    /* 3. >= 128-char RFC 8259 numbers in parse_number() */
    {
        char err[128] = {0};

        /* (a) 305-char tiny finite decimal: 0.000...<300 zeros>...1 == 1e-301 */
        char num305[320];
        num305[0] = '0'; num305[1] = '.';
        memset(num305 + 2, '0', 300u);
        num305[302] = '1'; num305[303] = '\0';
        TriPiJson *j = tripi_json_parse_ex(num305, strlen(num305), TRIPI_JSON_PARSE_STRICT, err, sizeof(err));
        double dval = 0.0;
        CHECK(j != NULL && tripi_json_as_f64_finite(j, &dval) && fabs(dval - 1e-301) < 1e-307,
              "304-char finite decimal 1e-301 parsed strictly (err=%s, val=%g)", err, dval);
        tripi_json_free(j);

        /* (b) 356-char scientific notation: 1000...<350 zeros>e-350 == 1.0 */
        char num356[384];
        num356[0] = '1';
        memset(num356 + 1, '0', 350u);
        memcpy(num356 + 351, "e-350", 6u);
        j = tripi_json_parse_ex(num356, strlen(num356), TRIPI_JSON_PARSE_STRICT, err, sizeof(err));
        dval = 0.0;
        CHECK(j != NULL && tripi_json_as_f64_finite(j, &dval) && fabs(dval - 1.0) < 1e-12,
              "356-char scientific 1e0 parsed strictly (err=%s, val=%g)", err, dval);
        tripi_json_free(j);

        /* (c) 1,076-char exact subnormal-scale fraction (heap buffer path, > 256 bytes) */
        char num1076[1100];
        num1076[0] = '0'; num1076[1] = '.';
        memset(num1076 + 2, '0', 1073u);
        num1076[1075] = '5'; num1076[1076] = '\0';
        j = tripi_json_parse_ex(num1076, strlen(num1076), TRIPI_JSON_PARSE_STRICT, err, sizeof(err));
        dval = -1.0;
        CHECK(j != NULL && tripi_json_as_f64_finite(j, &dval) && isfinite(dval),
              "1076-char RFC 8259 decimal parsed strictly (err=%s)", err);
        tripi_json_free(j);

        /* (d) 4096-char boundary accepted; 4097-char rejected cleanly */
        char *num4096 = (char *)malloc(4100u);
        CHECK(num4096 != NULL, "alloc num4096");
        num4096[0] = '1'; num4096[1] = '.';
        memset(num4096 + 2, '0', 4094u);
        num4096[4096] = '\0';
        j = tripi_json_parse_ex(num4096, 4096u, TRIPI_JSON_PARSE_STRICT, err, sizeof(err));
        dval = 0.0;
        CHECK(j != NULL && tripi_json_as_f64_finite(j, &dval) && dval == 1.0,
              "4096-char boundary number accepted strictly (err=%s)", err);
        tripi_json_free(j);

        num4096[4096] = '0';
        num4096[4097] = '\0';
        err[0] = '\0';
        j = tripi_json_parse_ex(num4096, 4097u, TRIPI_JSON_PARSE_STRICT, err, sizeof(err));
        CHECK(j == NULL && err[0] != '\0', "4097-char number rejected cleanly");
        tripi_json_free(j);
        free(num4096);

        /* (e) 200-digit integer (fits finite double, overflows int64/uint64) */
        char int200[210];
        int200[0] = '1';
        memset(int200 + 1, '0', 199u);
        int200[200] = '\0';
        j = tripi_json_parse_ex(int200, 200u, TRIPI_JSON_PARSE_STRICT, err, sizeof(err));
        int64_t iv = 0; uint64_t uv = 0; dval = 0.0;
        CHECK(j != NULL &&
              !tripi_json_as_i64_exact(j, &iv) &&
              !tripi_json_as_u64_exact(j, &uv) &&
              (j->num_flags & TRIPI_JSON_NUM_INT_OVERFLOW) != 0u &&
              tripi_json_as_f64_finite(j, &dval) && fabs(dval - 1e199) < 1e188,
              "200-digit integer sets INT_OVERFLOW and finite double 1e199");
        tripi_json_free(j);

        /* (f) 400-digit overflowing integer: rejected in STRICT_NUMBERS, marked F64_OVERFLOW in lenient */
        char int400[410];
        int400[0] = '1';
        memset(int400 + 1, '0', 399u);
        int400[400] = '\0';
        err[0] = '\0';
        TriPiJson *js400 = tripi_json_parse_ex(int400, 400u, TRIPI_JSON_PARSE_STRICT, err, sizeof(err));
        CHECK(js400 == NULL && strstr(err, "overflow") != NULL,
              "400-digit overflowing integer rejected in strict mode (err=%s)", err);
        tripi_json_free(js400);
        TriPiJson *jl400 = tripi_json_parse(int400, 400u);
        CHECK(jl400 != NULL && (jl400->num_flags & TRIPI_JSON_NUM_F64_OVERFLOW) != 0u &&
              !tripi_json_as_f64_finite(jl400, &dval),
              "400-digit overflowing integer sets F64_OVERFLOW in lenient mode");
        tripi_json_free(jl400);
    }

    /* 4. tripi_json_parse_file() TOCTOU / O_NOFOLLOW / O_NONBLOCK / S_ISREG hardening */
    {
        char dir_tmpl[] = "/tmp/tripi_json_file_XXXXXX";
        char *dir = mkdtemp(dir_tmpl);
        CHECK(dir != NULL, "mkdtemp json file");
        if (dir) {
            char reg[512], empty[512], sym[512], fifo[512], sym_fifo[512];
            snprintf(reg, sizeof(reg), "%s/ok.json", dir);
            snprintf(empty, sizeof(empty), "%s/empty.json", dir);
            snprintf(sym, sizeof(sym), "%s/link.json", dir);
            snprintf(fifo, sizeof(fifo), "%s/pipe.json", dir);
            snprintf(sym_fifo, sizeof(sym_fifo), "%s/link_pipe.json", dir);

            const char *payload = "{\"ok\":true,\"n\":42}";
            CHECK(write_file_bytes(reg, payload, strlen(payload)) == 0, "write ok.json");
            CHECK(write_file_bytes(empty, "", 0u) == 0, "write empty.json");
            CHECK(symlink(reg, sym) == 0, "symlink json");
            CHECK(mkfifo(fifo, 0600) == 0, "mkfifo json");
            CHECK(symlink(fifo, sym_fifo) == 0, "symlink json fifo");

            TriPiJson *jr = tripi_json_parse_file(reg);
            CHECK(jr != NULL && tripi_json_get_bool(jr, "ok", false) &&
                  tripi_json_get_i64(jr, "n", 0) == 42,
                  "tripi_json_parse_file accepts regular file");
            tripi_json_free(jr);

            CHECK(tripi_json_parse_file(sym) == NULL, "tripi_json_parse_file rejects symlink (O_NOFOLLOW)");
            CHECK(tripi_json_parse_file(fifo) == NULL, "tripi_json_parse_file rejects FIFO without blocking");
            CHECK(tripi_json_parse_file(sym_fifo) == NULL, "tripi_json_parse_file rejects symlink to FIFO");
            CHECK(tripi_json_parse_file(dir) == NULL, "tripi_json_parse_file rejects directory");
            CHECK(tripi_json_parse_file("/dev/null") == NULL, "tripi_json_parse_file rejects /dev/null char device");
            CHECK(tripi_json_parse_file(empty) == NULL, "tripi_json_parse_file rejects empty file");

            unlink(sym_fifo);
            unlink(fifo);
            unlink(sym);
            unlink(empty);
            unlink(reg);
            CHECK(rmdir(dir) == 0, "rmdir json tmp");
        }
    }

    /* 5. GGUF KV + Tensor SipHash-2-4 hash-flooding resistance + lookup + dup rejection */
    {
        char dir_tmpl[] = "/tmp/tripi_gguf_sip_XXXXXX";
        char *dir = mkdtemp(dir_tmpl);
        CHECK(dir != NULL, "mkdtemp gguf sip");
        if (dir) {
            char gpath[512];
            ByteVec b = {0};
            bv_put(&b, "GGUF", 4);
            bv_u32(&b, 3);
            bv_u64(&b, FNV_FLOOD_COUNT);
            bv_u64(&b, FNV_FLOOD_COUNT);
            for (uint32_t i = 0; i < FNV_FLOOD_COUNT; i++) {
                bv_str(&b, keys[i]);
                bv_u32(&b, TRIPI_GGUF_TYPE_UINT32);
                bv_u32(&b, i);
            }
            for (uint32_t i = 0; i < FNV_FLOOD_COUNT; i++) {
                bv_str(&b, keys[i]);
                bv_u32(&b, 1u);
                bv_u64(&b, 1u);
                bv_u32(&b, 0u); /* F32 */
                bv_u64(&b, (uint64_t)i * 4ULL);
            }
            bv_pad32(&b);
            for (uint32_t i = 0; i < FNV_FLOOD_COUNT; i++) {
                float v = (float)i;
                bv_put(&b, &v, 4u);
            }
            snprintf(gpath, sizeof(gpath), "%s/flood.gguf", dir);
            CHECK(write_file_bytes(gpath, b.data, b.len) == 0, "write flood.gguf");
            bv_free(&b);

            uint64_t t0 = test_monotonic_ms();
            TriPiGguf *g = tripi_gguf_open(gpath);
            uint64_t dt_ms = test_monotonic_ms() - t0;
            CHECK(g != NULL && tripi_gguf_num_tensors(g) == FNV_FLOOD_COUNT,
                  "GGUF with 2048 FNV-colliding KVs & tensors opened cleanly");
            CHECK(dt_ms < 2000ULL, "GGUF SipHash build completed quickly (%llu ms)", (unsigned long long)dt_ms);
            if (g) {
                for (uint32_t i = 0; i < FNV_FLOOD_COUNT; i++) {
                    if (tripi_gguf_get_u64(g, keys[i], UINT64_MAX) != (uint64_t)i) {
                        CHECK(false, "GGUF SipHash KV lookup mismatch at %u", i);
                        break;
                    }
                    const TriPiGgufTensor *t = tripi_gguf_find_tensor(g, keys[i]);
                    if (!t || t->nbytes != 4u) {
                        CHECK(false, "GGUF SipHash tensor lookup mismatch at %u", i);
                        break;
                    }
                }
                CHECK(tripi_gguf_find_kv(g, "nonexistent_key") == NULL, "GGUF missing KV NULL");
                CHECK(tripi_gguf_find_tensor(g, "nonexistent_tensor") == NULL, "GGUF missing tensor NULL");
                tripi_gguf_close(g);
            }
            unlink(gpath);
            CHECK(rmdir(dir) == 0, "rmdir gguf sip");
        }
    }

    /* 6. SafeTensors SipHash-2-4 hash-flooding resistance + lookup + dup rejection */
    {
        char err[256] = {0};
        TriPiJsonBuf jb;
        tripi_jb_init(&jb, FNV_FLOOD_COUNT * 96u);
        tripi_jb_putc(&jb, '{');
        for (uint32_t i = 0; i < FNV_FLOOD_COUNT; i++) {
            if (i > 0u) tripi_jb_putc(&jb, ',');
            tripi_jb_printf(&jb, "\"%s\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[%u,%u]}",
                            keys[i], i * 4u, (i + 1u) * 4u);
        }
        tripi_jb_putc(&jb, '}');

        size_t payload_sz = (size_t)FNV_FLOOD_COUNT * 4u;
        uint8_t *payload = (uint8_t *)calloc(1u, payload_sz);
        size_t st_sz = 0;
        uint8_t *st_buf = make_raw_st(jb.buf, payload, payload_sz, &st_sz);
        CHECK(payload != NULL && st_buf != NULL, "alloc flood safetensors");

        uint64_t t0 = test_monotonic_ms();
        TriPiSafetensors *st = tripi_st_open_buffer(st_buf, st_sz, err, sizeof(err));
        uint64_t dt_ms = test_monotonic_ms() - t0;
        CHECK(st != NULL && tripi_st_num_tensors(st) == FNV_FLOOD_COUNT,
              "SafeTensors with 2048 FNV-colliding tensors opened cleanly (err=%s)", err);
        CHECK(dt_ms < 2000ULL, "SafeTensors SipHash build completed quickly (%llu ms)", (unsigned long long)dt_ms);
        if (st) {
            for (uint32_t i = 0; i < FNV_FLOOD_COUNT; i++) {
                const TriPiStTensor *t = tripi_st_find(st, keys[i]);
                if (!t || t->nbytes != 4u) {
                    CHECK(false, "SafeTensors SipHash lookup mismatch at %u", i);
                    break;
                }
            }
            CHECK(tripi_st_find(st, "missing_tensor") == NULL, "SafeTensors missing tensor NULL");
            tripi_st_close(st);
        }
        free(st_buf);

        /* Duplicate colliding tensor name must still be rejected */
        jb.len--; /* strip '}' */
        tripi_jb_printf(&jb, ",\"%s\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}", keys[0]);
        st_buf = make_raw_st(jb.buf, payload, payload_sz, &st_sz);
        err[0] = '\0';
        TriPiSafetensors *st_dup = tripi_st_open_buffer(st_buf, st_sz, err, sizeof(err));
        CHECK(st_dup == NULL && strstr(err, "duplicate") != NULL,
              "SafeTensors SipHash rejected duplicate colliding tensor (err=%s)", err);
        tripi_st_close(st_dup);
        free(st_buf);
        free(payload);
        tripi_jb_free(&jb);
    }

    free(keys);
    printf("ok (7) Phase 2a JSON (>=128-char numbers, O_NOFOLLOW/FIFO parse_file, KeySet SipHash) + GGUF/ST FNV-1a flood resistance\n");
}

int main(void) {
    test_fp16_exhaustive();
    test_st_open_buffer_and_alloc();
    test_lora_and_detect_open_buffer();
    test_gguf_hardening_regressions();
    test_st_hardening_regressions();
    test_siphash_and_csprng();
    test_json_and_loaders_phase2();

    if (g_failures != 0) {
        fprintf(stderr, "test_safetensors_portable_unit: %d FAILURE(S)\n", g_failures);
        return 1;
    }
    printf("test_safetensors_portable_unit: ALL PASS\n");
    return 0;
}
