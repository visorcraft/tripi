/*
 * test_detect.c - Unit and optional board parity tests for EcoSlop-9B (dualdet-v3-9b)
 *                 MultiScalePool + 3 MLP heads + Platt calibration and runtime PEFT LoRA.
 */
#define _GNU_SOURCE
#include "test_harness.h"
#include "tripi_detect.h"
#include "tripi_lora.h"
#include "tripi_hash.h"
#include "tripi_json.h"
#ifndef TRIPI_DETECT_STANDALONE
#include "tripi_engine_c.h"
#include "tripi_tokenizer.h"
#endif /* TRIPI_DETECT_STANDALONE */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

/* ============================================================================
 * Minimal In-Memory SafeTensors Builder for Deterministic Unit Tests
 * ============================================================================ */

typedef struct {
    char      name[128];
    int       is_bf16;
    int       ndims;
    uint64_t  dims[2];
    size_t    nbytes;
    uint8_t  *data;
} StEntry;

typedef struct {
    StEntry *items;
    size_t   len;
    size_t   cap;
} StBuilder;

static void stb_free(StBuilder *b) {
    for (size_t i = 0; i < b->len; i++) free(b->items[i].data);
    free(b->items);
    memset(b, 0, sizeof(*b));
}

static uint16_t f32_to_bf16_bits(float v) {
    uint32_t u = 0;
    memcpy(&u, &v, sizeof(u));
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

static float bf16_to_f32_val(uint16_t h) {
    uint32_t u = (uint32_t)h << 16;
    float f = 0.0f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static int stb_add(StBuilder *b, const char *name, int is_bf16, int ndims,
                   uint64_t d0, uint64_t d1, const float *vals) {
    if (b->len >= b->cap) {
        size_t ncap = b->cap ? b->cap * 2 : 32;
        StEntry *ni = (StEntry *)realloc(b->items, ncap * sizeof(*ni));
        if (!ni) return -1;
        b->items = ni;
        b->cap = ncap;
    }
    StEntry *e = &b->items[b->len];
    memset(e, 0, sizeof(*e));
    snprintf(e->name, sizeof(e->name), "%s", name);
    e->is_bf16 = is_bf16;
    e->ndims   = ndims;
    e->dims[0] = d0;
    e->dims[1] = d1;
    uint64_t ne = (ndims == 1) ? d0 : (d0 * d1);
    e->nbytes = (size_t)ne * (is_bf16 ? 2u : 4u);
    e->data = (uint8_t *)malloc(e->nbytes);
    if (!e->data) return -1;
    if (is_bf16) {
        uint16_t *dst = (uint16_t *)e->data;
        for (uint64_t i = 0; i < ne; i++) dst[i] = f32_to_bf16_bits(vals[i]);
    } else {
        memcpy(e->data, vals, e->nbytes);
    }
    b->len++;
    return 0;
}

static uint8_t *stb_serialize(const StBuilder *b, size_t *out_size) {
    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 1024);
    tripi_jb_putc(&jb, '{');
    size_t off = 0;
    for (size_t i = 0; i < b->len; i++) {
        const StEntry *e = &b->items[i];
        if (i > 0) tripi_jb_putc(&jb, ',');
        tripi_jb_cstr(&jb, e->name);
        tripi_jb_printf(&jb, ":{\"dtype\":\"%s\",\"shape\":[", e->is_bf16 ? "BF16" : "F32");
        if (e->ndims == 1) {
            tripi_jb_printf(&jb, "%llu", (unsigned long long)e->dims[0]);
        } else {
            tripi_jb_printf(&jb, "%llu,%llu", (unsigned long long)e->dims[0], (unsigned long long)e->dims[1]);
        }
        tripi_jb_printf(&jb, "],\"data_offsets\":[%zu,%zu]}", off, off + e->nbytes);
        off += e->nbytes;
    }
    tripi_jb_putc(&jb, '}');

    uint64_t hlen = (uint64_t)jb.len;
    size_t total = 8u + jb.len + off;
    uint8_t *buf = (uint8_t *)malloc(total);
    if (!buf) {
        tripi_jb_free(&jb);
        return NULL;
    }
    memcpy(buf, &hlen, 8);
    memcpy(buf + 8, jb.buf, jb.len);
    size_t cur = 8u + jb.len;
    for (size_t i = 0; i < b->len; i++) {
        memcpy(buf + cur, b->items[i].data, b->items[i].nbytes);
        cur += b->items[i].nbytes;
    }
    tripi_jb_free(&jb);
    *out_size = total;
    return buf;
}

static void fill_det_pattern(float *dst, size_t n, uint32_t seed, float scale) {
    uint32_t s = seed;
    for (size_t i = 0; i < n; i++) {
        s = s * 1664525u + 1013904223u;
        float v = ((float)(int32_t)(s >> 8) / (float)(1 << 23)) - 1.0f;
        dst[i] = v * scale;
    }
}

/* ============================================================================
 * Independent FP64 Reference for MultiScalePool + 3 MLP Heads
 * ============================================================================ */

static void ref_ln_f64(const double *x, const float *w, const float *b, int d, double *out) {
    double mean = 0.0;
    for (int i = 0; i < d; i++) mean += x[i];
    mean /= (double)d;
    double var = 0.0;
    for (int i = 0; i < d; i++) {
        double df = x[i] - mean;
        var += df * df;
    }
    double inv = 1.0 / sqrt(var / (double)d + 1e-5);
    for (int i = 0; i < d; i++) {
        out[i] = (x[i] - mean) * inv * (double)w[i] + (double)b[i];
    }
}

static double ref_gelu_f64(double x) {
    return 0.5 * x * (1.0 + erf(x * 0.7071067811865475244));
}

int test_detect_pool_heads_unit(void) {
    const int H = 16;
    const int M = 8;
    const int L = 7;

    float attn_ln_w[16], attn_ln_b[16];
    float attn_l1_w[8 * 16], attn_l1_b[8];
    float attn_l2_w[1 * 8], attn_l2_b[1];
    float fuse_ln0_w[48], fuse_ln0_b[48];
    float fuse_l1_w[16 * 48], fuse_l1_b[16];
    float fuse_ln1_w[16], fuse_ln1_b[16];
    float gz5_l1_w[8 * 16], gz5_l1_b[8], gz5_l2_w[8], gz5_l2_b[1];
    float pg41_l1_w[8 * 16], pg41_l1_b[8], pg41_l2_w[8], pg41_l2_b[1];
    float orig_l1_w[8 * 16], orig_l1_b[8], orig_l2_w[3 * 8], orig_l2_b[3];
    float dummy_lora[4 * 16];

    fill_det_pattern(attn_ln_w, 16, 1, 0.5f);
    fill_det_pattern(attn_ln_b, 16, 2, 0.1f);
    fill_det_pattern(attn_l1_w, 128, 3, 0.3f);
    fill_det_pattern(attn_l1_b, 8, 4, 0.1f);
    fill_det_pattern(attn_l2_w, 8, 5, 0.4f);
    fill_det_pattern(attn_l2_b, 1, 6, 0.05f);
    fill_det_pattern(fuse_ln0_w, 48, 7, 0.5f);
    fill_det_pattern(fuse_ln0_b, 48, 8, 0.1f);
    fill_det_pattern(fuse_l1_w, 16 * 48, 9, 0.25f);
    fill_det_pattern(fuse_l1_b, 16, 10, 0.1f);
    fill_det_pattern(fuse_ln1_w, 16, 11, 0.5f);
    fill_det_pattern(fuse_ln1_b, 16, 12, 0.1f);
    fill_det_pattern(gz5_l1_w, 128, 13, 0.3f);
    fill_det_pattern(gz5_l1_b, 8, 14, 0.1f);
    fill_det_pattern(gz5_l2_w, 8, 15, 0.4f);
    fill_det_pattern(gz5_l2_b, 1, 16, 0.2f);
    fill_det_pattern(pg41_l1_w, 128, 17, 0.3f);
    fill_det_pattern(pg41_l1_b, 8, 18, 0.1f);
    fill_det_pattern(pg41_l2_w, 8, 19, 0.4f);
    fill_det_pattern(pg41_l2_b, 1, 20, -0.3f);
    fill_det_pattern(orig_l1_w, 128, 21, 0.3f);
    fill_det_pattern(orig_l1_b, 8, 22, 0.1f);
    fill_det_pattern(orig_l2_w, 24, 23, 0.4f);
    fill_det_pattern(orig_l2_b, 3, 24, 0.1f);
    fill_det_pattern(dummy_lora, 64, 25, 0.2f);

    StBuilder stb = {0};
    EXPECT(stb_add(&stb, "pool.attn_proj.0.weight", 0, 1, H, 0, attn_ln_w) == 0, "add attn_ln_w");
    EXPECT(stb_add(&stb, "pool.attn_proj.0.bias",   0, 1, H, 0, attn_ln_b) == 0, "add attn_ln_b");
    EXPECT(stb_add(&stb, "pool.attn_proj.1.weight", 0, 2, M, H, attn_l1_w) == 0, "add attn_l1_w");
    EXPECT(stb_add(&stb, "pool.attn_proj.1.bias",   0, 1, M, 0, attn_l1_b) == 0, "add attn_l1_b");
    EXPECT(stb_add(&stb, "pool.attn_proj.3.weight", 0, 2, 1, M, attn_l2_w) == 0, "add attn_l2_w");
    EXPECT(stb_add(&stb, "pool.attn_proj.3.bias",   0, 1, 1, 0, attn_l2_b) == 0, "add attn_l2_b");

    EXPECT(stb_add(&stb, "pool.fuse.0.weight", 0, 1, 3 * H, 0, fuse_ln0_w) == 0, "add fuse_ln0_w");
    EXPECT(stb_add(&stb, "pool.fuse.0.bias",   0, 1, 3 * H, 0, fuse_ln0_b) == 0, "add fuse_ln0_b");
    EXPECT(stb_add(&stb, "pool.fuse.1.weight", 0, 2, H, 3 * H, fuse_l1_w) == 0, "add fuse_l1_w");
    EXPECT(stb_add(&stb, "pool.fuse.1.bias",   0, 1, H, 0, fuse_l1_b) == 0, "add fuse_l1_b");
    EXPECT(stb_add(&stb, "pool.fuse.4.weight", 0, 1, H, 0, fuse_ln1_w) == 0, "add fuse_ln1_w");
    EXPECT(stb_add(&stb, "pool.fuse.4.bias",   0, 1, H, 0, fuse_ln1_b) == 0, "add fuse_ln1_b");

    EXPECT(stb_add(&stb, "head_gz5.net.0.weight", 0, 2, M, H, gz5_l1_w) == 0, "add gz5_l1_w");
    EXPECT(stb_add(&stb, "head_gz5.net.0.bias",   0, 1, M, 0, gz5_l1_b) == 0, "add gz5_l1_b");
    EXPECT(stb_add(&stb, "head_gz5.net.3.weight", 0, 2, 1, M, gz5_l2_w) == 0, "add gz5_l2_w");
    EXPECT(stb_add(&stb, "head_gz5.net.3.bias",   0, 1, 1, 0, gz5_l2_b) == 0, "add gz5_l2_b");

    EXPECT(stb_add(&stb, "head_pg41.net.0.weight", 0, 2, M, H, pg41_l1_w) == 0, "add pg41_l1_w");
    EXPECT(stb_add(&stb, "head_pg41.net.0.bias",   0, 1, M, 0, pg41_l1_b) == 0, "add pg41_l1_b");
    EXPECT(stb_add(&stb, "head_pg41.net.3.weight", 0, 2, 1, M, pg41_l2_w) == 0, "add pg41_l2_w");
    EXPECT(stb_add(&stb, "head_pg41.net.3.bias",   0, 1, 1, 0, pg41_l2_b) == 0, "add pg41_l2_b");

    EXPECT(stb_add(&stb, "head_origin.net.0.weight", 0, 2, M, H, orig_l1_w) == 0, "add orig_l1_w");
    EXPECT(stb_add(&stb, "head_origin.net.0.bias",   0, 1, M, 0, orig_l1_b) == 0, "add orig_l1_b");
    EXPECT(stb_add(&stb, "head_origin.net.3.weight", 0, 2, 3, M, orig_l2_w) == 0, "add orig_l2_w");
    EXPECT(stb_add(&stb, "head_origin.net.3.bias",   0, 1, 3, 0, orig_l2_b) == 0, "add orig_l2_b");

    /* Verify body.* LoRA tensor in the same file is ignored cleanly by tripi_detect_open */
    EXPECT(stb_add(&stb, "body.layers.0.self_attn.q_proj.lora_A.weight", 0, 2, 4, H, dummy_lora) == 0, "add dummy lora");

    size_t st_sz = 0;
    uint8_t *st_buf = stb_serialize(&stb, &st_sz);
    stb_free(&stb);
    EXPECT(st_buf != NULL && st_sz > 0, "serialize safetensors");

    char err[256] = {0};
    TriPiDetector *det = tripi_detect_open_buffer(st_buf, st_sz, NULL, H, err, sizeof(err));
    free(st_buf);
    EXPECT(det != NULL, "tripi_detect_open_buffer failed: %s", err);
    EXPECT(tripi_detect_hidden_dim(det) == H, "hidden dim mismatch");

    /* Deterministic hidden states [L, H] */
    float h_all[7 * 16];
    fill_det_pattern(h_all, (size_t)L * H, 99, 1.0f);

    float got_gz5 = 0.0f, got_pg41 = 0.0f, got_orig[3] = {0};
    EXPECT(tripi_detect_forward_hidden(det, h_all, L, &got_gz5, &got_pg41, got_orig) == 0, "forward_hidden");

    /* Independent FP64 reference */
    double ref_scores[7];
    for (int t = 0; t < L; t++) {
        double ht[16], hln[16], mid[8];
        for (int c = 0; c < H; c++) ht[c] = (double)h_all[t * H + c];
        ref_ln_f64(ht, attn_ln_w, attn_ln_b, H, hln);
        for (int r = 0; r < M; r++) {
            double s = (double)attn_l1_b[r];
            for (int c = 0; c < H; c++) s += (double)attn_l1_w[r * H + c] * hln[c];
            mid[r] = tanh(s);
        }
        double sc = (double)attn_l2_b[0];
        for (int r = 0; r < M; r++) sc += (double)attn_l2_w[r] * mid[r];
        ref_scores[t] = sc;
    }
    double max_s = ref_scores[0];
    for (int t = 1; t < L; t++) if (ref_scores[t] > max_s) max_s = ref_scores[t];
    double sum_e = 0.0;
    for (int t = 0; t < L; t++) { ref_scores[t] = exp(ref_scores[t] - max_s); sum_e += ref_scores[t]; }

    double concat[48] = {0};
    for (int t = 0; t < L; t++) {
        double wt = ref_scores[t] / sum_e;
        for (int c = 0; c < H; c++) {
            concat[c]     += wt * (double)h_all[t * H + c];
            concat[H + c] += (double)h_all[t * H + c] / (double)L;
        }
    }
    for (int c = 0; c < H; c++) concat[2 * H + c] = (double)h_all[(L - 1) * H + c];

    double fuse_in[48], fuse_mid[16], feat[16];
    ref_ln_f64(concat, fuse_ln0_w, fuse_ln0_b, 3 * H, fuse_in);
    for (int r = 0; r < H; r++) {
        double s = (double)fuse_l1_b[r];
        for (int c = 0; c < 3 * H; c++) s += (double)fuse_l1_w[r * 3 * H + c] * fuse_in[c];
        fuse_mid[r] = ref_gelu_f64(s);
    }
    ref_ln_f64(fuse_mid, fuse_ln1_w, fuse_ln1_b, H, feat);

    double htmp[8];
    for (int r = 0; r < M; r++) {
        double s = (double)gz5_l1_b[r];
        for (int c = 0; c < H; c++) s += (double)gz5_l1_w[r * H + c] * feat[c];
        htmp[r] = ref_gelu_f64(s);
    }
    double ref_gz5 = (double)gz5_l2_b[0];
    for (int r = 0; r < M; r++) ref_gz5 += (double)gz5_l2_w[r] * htmp[r];

    for (int r = 0; r < M; r++) {
        double s = (double)pg41_l1_b[r];
        for (int c = 0; c < H; c++) s += (double)pg41_l1_w[r * H + c] * feat[c];
        htmp[r] = ref_gelu_f64(s);
    }
    double ref_pg41 = (double)pg41_l2_b[0];
    for (int r = 0; r < M; r++) ref_pg41 += (double)pg41_l2_w[r] * htmp[r];

    for (int r = 0; r < M; r++) {
        double s = (double)orig_l1_b[r];
        for (int c = 0; c < H; c++) s += (double)orig_l1_w[r * H + c] * feat[c];
        htmp[r] = ref_gelu_f64(s);
    }
    double ref_orig[3];
    for (int k = 0; k < 3; k++) {
        double s = (double)orig_l2_b[k];
        for (int r = 0; r < M; r++) s += (double)orig_l2_w[k * M + r] * htmp[r];
        ref_orig[k] = s;
    }

    EXPECT(fabs((double)got_gz5  - ref_gz5)  < 1e-5, "gz5_logit err=%g",  fabs((double)got_gz5 - ref_gz5));
    EXPECT(fabs((double)got_pg41 - ref_pg41) < 1e-5, "pg41_logit err=%g", fabs((double)got_pg41 - ref_pg41));
    for (int k = 0; k < 3; k++) {
        EXPECT(fabs((double)got_orig[k] - ref_orig[k]) < 1e-5, "orig[%d] err=%g", k, fabs((double)got_orig[k] - ref_orig[k]));
    }

    /* Validation guard tests */
    EXPECT(tripi_detect_validate_text("", 0, err, sizeof(err)) != 0, "empty must fail");
    EXPECT(tripi_detect_validate_text("   \t\r\n  ", 8, err, sizeof(err)) != 0, "ws-only must fail");
    const char u3000[] = "\xE3\x80\x80\xE3\x80\x80";
    EXPECT(tripi_detect_validate_text(u3000, sizeof(u3000) - 1, err, sizeof(err)) != 0, "U+3000 ws-only must fail");
    const char bad_utf8[] = { 'a', (char)0xFF, 'b' };
    EXPECT(tripi_detect_validate_text(bad_utf8, sizeof(bad_utf8), err, sizeof(err)) != 0, "invalid utf8 must fail");
    const char overlong[] = { (char)0xC0, (char)0xAF };
    EXPECT(tripi_detect_validate_text(overlong, sizeof(overlong), err, sizeof(err)) != 0, "overlong utf8 must fail");
    const char surrogate[] = { (char)0xED, (char)0xA0, (char)0x80 };
    EXPECT(tripi_detect_validate_text(surrogate, sizeof(surrogate), err, sizeof(err)) != 0, "surrogate must fail");

    /* > 24000 UTF-16 code units (via 4-byte emoji = 2 UTF-16 units each -> 12001 emojis = 24002 units) */
    char *many_emoji = (char *)malloc(12001u * 4u);
    EXPECT(many_emoji != NULL, "alloc emoji");
    for (int i = 0; i < 12001; i++) {
        many_emoji[i * 4 + 0] = (char)0xF0;
        many_emoji[i * 4 + 1] = (char)0x9F;
        many_emoji[i * 4 + 2] = (char)0x98;
        many_emoji[i * 4 + 3] = (char)0x80;
    }
    EXPECT(tripi_detect_validate_text(many_emoji, 12000u * 4u, err, sizeof(err)) == 0, "24000 utf16 units valid: %s", err);
    EXPECT(tripi_detect_validate_text(many_emoji, 12001u * 4u, err, sizeof(err)) != 0, "24002 utf16 units must fail");
    free(many_emoji);

    /* > 4000 words */
    char *many_words = (char *)malloc(4001u * 2u);
    EXPECT(many_words != NULL, "alloc words");
    for (int i = 0; i < 4001; i++) {
        many_words[i * 2 + 0] = 'a';
        many_words[i * 2 + 1] = ' ';
    }
    EXPECT(tripi_detect_validate_text(many_words, 4000u * 2u, err, sizeof(err)) == 0, "4000 words valid: %s", err);
    EXPECT(tripi_detect_validate_text(many_words, 4001u * 2u, err, sizeof(err)) != 0, "4001 words must fail");
    free(many_words);

    /* Calibration thresholds, clamping, raw unstripped SHA-256, and JSON round-trip */
    TriPiDetectCalibration cal;
    tripi_detect_calibration_default(&cal);
    const char *raw_txt = "  hello world\n";
    char expected_sha[TRIPI_SHA256_HEX];
    tripi_sha256_bytes_hex(raw_txt, strlen(raw_txt), expected_sha);

    TriPiDetectResult r_hum, r_ai, r_mix;
    float o_hum[3] = { 100.0f, -100.0f, -100.0f };
    float o_ai[3]  = { -100.0f, 100.0f, -100.0f };
    float o_mix[3] = { 0.0f, 0.0f, 0.0f };
    tripi_detect_calibrate(&cal,  10.0f,  10.0f, o_hum, raw_txt, strlen(raw_txt), "cpu-q8", &r_hum);
    tripi_detect_calibrate(&cal, -10.0f, -10.0f, o_ai,  raw_txt, strlen(raw_txt), "cpu-q8", &r_ai);
    tripi_detect_calibrate(&cal,   0.0f,   0.0f, o_mix, raw_txt, strlen(raw_txt), "cpu-q8", &r_mix);

    EXPECT(strcmp(r_hum.label, "human") == 0 && r_hum.passes_both, "human label");
    EXPECT(strcmp(r_ai.label,  "ai")    == 0 && !r_ai.passes_gz5 && !r_ai.passes_pg41 && !r_ai.passes_both, "ai label");
    EXPECT(strcmp(r_mix.label, "mixed") == 0, "mixed label (p_human=%.4f)", r_mix.p_human);
    EXPECT(strcmp(r_hum.text_sha256, expected_sha) == 0, "sha256 must hash raw unstripped UTF-8");
    EXPECT(isfinite(r_hum.origin_probs[0]) && fabs(r_hum.origin_probs[0] - 1.0) < 1e-6, "clamped softmax");

    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 512);
    tripi_detect_format_json(&jb, &r_hum, true);
    TriPiJson *parsed = tripi_json_parse(jb.buf, jb.len);
    EXPECT(parsed != NULL && parsed->type == TRIPI_JSON_OBJECT, "formatted JSON must parse");
    EXPECT(strcmp(tripi_json_get_str(parsed, "label", ""), "human") == 0, "json label");
    EXPECT(strcmp(tripi_json_get_str(parsed, "text_sha256", ""), expected_sha) == 0, "json sha256");
    EXPECT(tripi_json_get(parsed, "origin_probs") != NULL, "json origin_probs");
    tripi_json_free(parsed);
    tripi_jb_free(&jb);

    tripi_detect_close(det);
    return 0;
}

int test_lora_qwen35_runtime_parity(void) {
    const int NL = 4;
    const int H  = 16;
    const int FF = 32;
    const int R  = 4;

    /* 1. Test all 5 PEFT prefixes, .default. suffix, all 12 modules, F32 + BF16, standard + rslora */
    float a_h[4 * 16], b_h[16 * 4], b_ff[32 * 4], a_ff[4 * 32], b_ab[8 * 4];
    fill_det_pattern(a_h,  64,  101, 0.5f);
    fill_det_pattern(b_h,  64,  102, 0.5f);
    fill_det_pattern(b_ff, 128, 103, 0.5f);
    fill_det_pattern(a_ff, 128, 104, 0.5f);
    fill_det_pattern(b_ab, 32,  105, 0.5f);

    /* Attention-only adapter (has_ffn_lora must be 0) */
    StBuilder stb = {0};
    EXPECT(stb_add(&stb, "body.layers.0.linear_attn.in_proj_qkv.lora_A.weight", 0, 2, R, H, a_h) == 0, "add qkv A");
    EXPECT(stb_add(&stb, "body.layers.0.linear_attn.in_proj_qkv.lora_B.weight", 0, 2, H, R, b_h) == 0, "add qkv B");
    EXPECT(stb_add(&stb, "base_model.model.model.layers.0.linear_attn.in_proj_z.lora_A.default.weight", 1, 2, R, H, a_h) == 0, "add z A");
    EXPECT(stb_add(&stb, "base_model.model.model.layers.0.linear_attn.in_proj_z.lora_B.default.weight", 1, 2, H, R, b_h) == 0, "add z B");
    EXPECT(stb_add(&stb, "base_model.model.layers.0.linear_attn.in_proj_a.lora_A.weight", 0, 2, R, H, a_h) == 0, "add a A");
    EXPECT(stb_add(&stb, "base_model.model.layers.0.linear_attn.in_proj_a.lora_B.weight", 0, 2, 8, R, b_ab) == 0, "add a B");
    EXPECT(stb_add(&stb, "model.layers.0.linear_attn.in_proj_b.lora_A.weight", 0, 2, R, H, a_h) == 0, "add b A");
    EXPECT(stb_add(&stb, "model.layers.0.linear_attn.in_proj_b.lora_B.weight", 0, 2, 8, R, b_ab) == 0, "add b B");
    EXPECT(stb_add(&stb, "layers.0.linear_attn.out_proj.lora_A.weight", 0, 2, R, H, a_h) == 0, "add o A");
    EXPECT(stb_add(&stb, "layers.0.linear_attn.out_proj.lora_B.weight", 0, 2, H, R, b_h) == 0, "add o B");
    EXPECT(stb_add(&stb, "body.layers.3.self_attn.q_proj.lora_A.weight", 0, 2, R, H, a_h) == 0, "add sq A");
    EXPECT(stb_add(&stb, "body.layers.3.self_attn.q_proj.lora_B.weight", 0, 2, H, R, b_h) == 0, "add sq B");
    EXPECT(stb_add(&stb, "body.layers.3.self_attn.k_proj.lora_A.weight", 0, 2, R, H, a_h) == 0, "add sk A");
    EXPECT(stb_add(&stb, "body.layers.3.self_attn.k_proj.lora_B.weight", 0, 2, H, R, b_h) == 0, "add sk B");
    EXPECT(stb_add(&stb, "body.layers.3.self_attn.v_proj.lora_A.weight", 0, 2, R, H, a_h) == 0, "add sv A");
    EXPECT(stb_add(&stb, "body.layers.3.self_attn.v_proj.lora_B.weight", 0, 2, H, R, b_h) == 0, "add sv B");
    EXPECT(stb_add(&stb, "body.layers.3.self_attn.o_proj.lora_A.weight", 0, 2, R, H, a_h) == 0, "add so A");
    EXPECT(stb_add(&stb, "body.layers.3.self_attn.o_proj.lora_B.weight", 0, 2, H, R, b_h) == 0, "add so B");

    size_t st_sz = 0;
    uint8_t *st_buf = stb_serialize(&stb, &st_sz);
    EXPECT(st_buf != NULL, "serialize attn lora");

    char err[256] = {0};
    TriPiLoraAdapter *ad = tripi_lora_open_buffer(st_buf, st_sz, 8.0f, 0, 1.0f, NL, H, FF, err, sizeof(err));
    EXPECT(ad != NULL, "open attn lora failed: %s", err);
    EXPECT(tripi_lora_num_pairs(ad) == 9, "expected 9 attn pairs, got %d", tripi_lora_num_pairs(ad));
    EXPECT(tripi_lora_spec(ad)->has_ffn_lora == 0, "attn-only must have has_ffn_lora=0");

    /* Verify exact pre-scaled B math Y += (X @ A^T) @ B_scaled^T against FP64 reference */
    const TriPiLoraMatrix *lm = &tripi_lora_spec(ad)->layers[0].slot[TRIPI_LORA_Q];
    const float *af = (const float *)lm->a;
    const float *bf = (const float *)lm->b;
    float x[16];
    fill_det_pattern(x, 16, 200, 1.0f);
    double mid[4] = {0}, got_y[16] = {0}, ref_y[16] = {0};
    for (int r = 0; r < R; r++) {
        for (int k = 0; k < H; k++) mid[r] += (double)x[k] * (double)af[r * H + k];
    }
    for (int n = 0; n < H; n++) {
        for (int r = 0; r < R; r++) got_y[n] += mid[r] * (double)bf[n * R + r];
    }
    /* Expected scale = alpha / r = 8.0 / 4.0 = 2.0 */
    for (int n = 0; n < H; n++) {
        double acc = 0.0;
        for (int r = 0; r < R; r++) {
            double t = 0.0;
            for (int k = 0; k < H; k++) t += (double)x[k] * (double)a_h[r * H + k];
            acc += t * (double)b_h[n * R + r] * 2.0;
        }
        ref_y[n] = acc;
        EXPECT(fabs(got_y[n] - ref_y[n]) < 1e-5, "lora math err[%d]=%g", n, fabs(got_y[n] - ref_y[n]));
    }

    /* Check BF16 slot conversion + rslora (alpha / sqrt(r) = 8 / 2 = 4.0) */
    TriPiLoraAdapter *ad_rs = tripi_lora_open_buffer(st_buf, st_sz, 8.0f, 1, 0.5f, NL, H, FF, err, sizeof(err));
    EXPECT(ad_rs != NULL, "open rslora failed: %s", err);
    const TriPiLoraMatrix *lm_bf = &tripi_lora_spec(ad_rs)->layers[0].slot[TRIPI_LORA_K];
    const float *bf_b = (const float *)lm_bf->b;
    float expected_b0 = bf16_to_f32_val(f32_to_bf16_bits(b_h[0])) * (8.0f / 2.0f) * 0.5f;
    EXPECT(fabsf(bf_b[0] - expected_b0) < 1e-5f, "rslora bf16 mismatch: got=%g exp=%g", bf_b[0], expected_b0);
    tripi_lora_close(ad_rs);
    tripi_lora_close(ad);
    free(st_buf);

    /* Add MLP FFN LoRA modules -> has_ffn_lora must become 1 */
    EXPECT(stb_add(&stb, "body.layers.1.mlp.gate_proj.lora_A.weight", 0, 2, R, H,  a_h)  == 0, "add gate A");
    EXPECT(stb_add(&stb, "body.layers.1.mlp.gate_proj.lora_B.weight", 0, 2, FF, R, b_ff) == 0, "add gate B");
    EXPECT(stb_add(&stb, "body.layers.1.mlp.up_proj.lora_A.weight",   0, 2, R, H,  a_h)  == 0, "add up A");
    EXPECT(stb_add(&stb, "body.layers.1.mlp.up_proj.lora_B.weight",   0, 2, FF, R, b_ff) == 0, "add up B");
    EXPECT(stb_add(&stb, "body.layers.1.mlp.down_proj.lora_A.weight", 0, 2, R, FF, a_ff) == 0, "add down A");
    EXPECT(stb_add(&stb, "body.layers.1.mlp.down_proj.lora_B.weight", 0, 2, H, R,  b_h)  == 0, "add down B");
    st_buf = stb_serialize(&stb, &st_sz);
    stb_free(&stb);
    EXPECT(st_buf != NULL, "serialize full lora");

    ad = tripi_lora_open_buffer(st_buf, st_sz, 8.0f, 0, 1.0f, NL, H, FF, err, sizeof(err));
    EXPECT(ad != NULL, "open full lora failed: %s", err);
    EXPECT(tripi_lora_num_pairs(ad) == 12, "expected 12 pairs, got %d", tripi_lora_num_pairs(ad));
    EXPECT(tripi_lora_spec(ad)->has_ffn_lora == 1, "expected has_ffn_lora=1");
    tripi_lora_close(ad);

    /* Negative: wrong expected_H / expected_FF must fail closed */
    EXPECT(tripi_lora_open_buffer(st_buf, st_sz, 8.0f, 0, 1.0f, NL, H + 4, FF, err, sizeof(err)) == NULL, "wrong H must fail");
    EXPECT(tripi_lora_open_buffer(st_buf, st_sz, 8.0f, 0, 1.0f, NL, H, FF + 4, err, sizeof(err)) == NULL, "wrong FF must fail");
    EXPECT(tripi_lora_open_buffer(st_buf, st_sz, 8.0f, 0, 1.0f, 2, H, FF, err, sizeof(err)) == NULL, "out-of-range layer must fail");
    free(st_buf);

    /* Negative: incomplete pair must fail closed */
    StBuilder stb_inc = {0};
    EXPECT(stb_add(&stb_inc, "body.layers.0.mlp.gate_proj.lora_A.weight", 0, 2, R, H, a_h) == 0, "add inc A");
    st_buf = stb_serialize(&stb_inc, &st_sz);
    stb_free(&stb_inc);
    EXPECT(tripi_lora_open_buffer(st_buf, st_sz, 8.0f, 0, 1.0f, NL, H, FF, err, sizeof(err)) == NULL, "incomplete pair must fail");
    free(st_buf);

    /* Negative: unsupported module name must fail closed */
    StBuilder stb_bad = {0};
    EXPECT(stb_add(&stb_bad, "body.layers.0.mlp.mystery_proj.lora_A.weight", 0, 2, R, H, a_h) == 0, "add bad A");
    EXPECT(stb_add(&stb_bad, "body.layers.0.mlp.mystery_proj.lora_B.weight", 0, 2, H, R, b_h) == 0, "add bad B");
    st_buf = stb_serialize(&stb_bad, &st_sz);
    stb_free(&stb_bad);
    EXPECT(tripi_lora_open_buffer(st_buf, st_sz, 8.0f, 0, 1.0f, NL, H, FF, err, sizeof(err)) == NULL, "unsupported module must fail");
    free(st_buf);

#ifndef TRIPI_DETECT_STANDALONE
    /* Optional board parity: unmerged Qwen3.5-9B-Base-Q8_0 + --lora vs offline-merged EcoSlop-9B-Q8_0 */
    char root[512], base_p[1024], merged_p[1024], st_p[1024];
    resolve_models_root(root, sizeof(root));
    snprintf(base_p,   sizeof(base_p),   "%s/ecoslop-9b/Qwen3.5-9B-Base-Q8_0.gguf", root);
    snprintf(merged_p, sizeof(merged_p), "%s/ecoslop-9b/EcoSlop-9B-Q8_0.gguf", root);
    snprintf(st_p,     sizeof(st_p),     "%s/ecoslop-9b/dualdet_v3.safetensors", root);
    if (path_is_file(base_p) && path_is_file(merged_p) && path_is_file(st_p)) {
        const char *sample = "The committee reviewed the quarterly budget and noted that regional transit ridership recovered steadily.";
        TriPiDetectResult r_merged, r_lora;
        TriPiEngineConfig cfg;
        tripi_engine_config_default(&cfg);
        cfg.gguf_path  = merged_p;
        cfg.n_threads  = 8;
        cfg.tmax       = 2048;
        cfg.npu_policy = TRIPI_POLICY_OFF;
        TriPiEngine *eng_m = tripi_engine_create(&cfg);
        EXPECT(eng_m != NULL, "merged EcoSlop-9B-Q8_0 create");
        TriPiEngineInfo info_m;
        tripi_engine_info(eng_m, &info_m);
        TriPiDetector *det = tripi_detect_open(st_p, NULL, info_m.H, err, sizeof(err));
        EXPECT(det != NULL, "detect open: %s", err);
        EXPECT(tripi_detect_score_text(eng_m, det, sample, strlen(sample), "cpu-q8", &r_merged, err, sizeof(err)) == 0,
               "merged score: %s", err);
        tripi_engine_destroy(eng_m);

        tripi_engine_config_default(&cfg);
        cfg.gguf_path  = base_p;
        cfg.lora_path  = st_p;
        cfg.lora_scale = 1.0f;
        cfg.n_threads  = 8;
        cfg.tmax       = 2048;
        cfg.npu_policy = TRIPI_POLICY_OFF;
        TriPiEngine *eng_l = tripi_engine_create(&cfg);
        EXPECT(eng_l != NULL, "lora Qwen3.5-9B-Base-Q8_0 create");
        EXPECT(tripi_detect_score_text(eng_l, det, sample, strlen(sample), "lora-q8", &r_lora, err, sizeof(err)) == 0,
               "lora score: %s", err);
        tripi_engine_destroy(eng_l);
        tripi_detect_close(det);

        double dp = fabs(r_merged.p_human - r_lora.p_human);
        EXPECT(dp <= 0.01, "runtime LoRA vs merged p_human drift %.5f > 0.01 (merged=%.4f lora=%.4f)",
               dp, r_merged.p_human, r_lora.p_human);
        EXPECT(strcmp(r_merged.label, r_lora.label) == 0, "label mismatch merged=%s lora=%s",
               r_merged.label, r_lora.label);
    } else {
        fprintf(stderr, "  [info] EcoSlop-9B board parity fixtures not staged; unit checks passed\n");
    }
#endif /* TRIPI_DETECT_STANDALONE */
    return 0;
}

#ifndef TRIPI_DETECT_STANDALONE
int test_detect_ecoslop_9b_board(void) {
    char root[512], gguf_p[1024], st_p[1024];
    resolve_models_root(root, sizeof(root));
    snprintf(gguf_p, sizeof(gguf_p), "%s/ecoslop-9b/EcoSlop-9B-Q8_0.gguf", root);
    snprintf(st_p,   sizeof(st_p),   "%s/ecoslop-9b/dualdet_v3.safetensors", root);
    if (!path_is_file(gguf_p) || !path_is_file(st_p)) {
        fprintf(stderr, "  [info] EcoSlop-9B board model not staged (%s); skipping live board check\n", gguf_p);
        return 0;
    }

    TriPiEngineConfig cfg;
    tripi_engine_config_default(&cfg);
    cfg.gguf_path  = gguf_p;
    cfg.n_threads  = 8;
    cfg.tmax       = 2048;
    cfg.npu_policy = TRIPI_POLICY_OFF;
    TriPiEngine *eng = tripi_engine_create(&cfg);
    EXPECT(eng != NULL, "EcoSlop-9B-Q8_0 engine create");
    TriPiEngineInfo info;
    tripi_engine_info(eng, &info);

    char err[256] = {0};
    TriPiDetector *det = tripi_detect_open(st_p, NULL, info.H, err, sizeof(err));
    EXPECT(det != NULL, "detect_open: %s", err);

    /* Verify tripi_engine_prefill_all_h_ex last row matches tripi_engine_prefill_ex */
    const int32_t ids[4] = { 9707, 11, 1879, 248044 };
    float *h_last = (float *)malloc((size_t)info.H * sizeof(float));
    float *h_all  = (float *)malloc((size_t)4 * (size_t)info.H * sizeof(float));
    EXPECT(h_last && h_all, "alloc h");
    tripi_engine_reset(eng);
    EXPECT(tripi_engine_prefill_ex(eng, ids, 4, 0, false, h_last, NULL) == 0, "prefill_ex");
    tripi_engine_reset(eng);
    EXPECT(tripi_engine_prefill_all_h_ex(eng, ids, 4, 0, h_all) == 0, "prefill_all_h_ex");

    double dot = 0.0, n1 = 0.0, n2 = 0.0;
    const float *last_row = h_all + (size_t)3 * (size_t)info.H;
    for (int i = 0; i < info.H; i++) {
        dot += (double)h_last[i] * (double)last_row[i];
        n1  += (double)h_last[i] * (double)h_last[i];
        n2  += (double)last_row[i] * (double)last_row[i];
    }
    double cos_sim = dot / (sqrt(n1) * sqrt(n2) + 1e-12);
    free(h_last);
    free(h_all);
    EXPECT(cos_sim > 0.99999, "prefill_all_h last-row cosine=%.7f", cos_sim);

    const char *sample = "We walked down to the harbor before sunrise to check the moorings after the storm.";
    TriPiDetectResult res;
    EXPECT(tripi_detect_score_text(eng, det, sample, strlen(sample), "cpu-q8", &res, err, sizeof(err)) == 0,
           "score_text: %s", err);
    EXPECT(isfinite(res.p_human) && res.p_human >= 0.0 && res.p_human <= 1.0, "p_human range");
    EXPECT(strlen(res.text_sha256) == 64, "text_sha256 len");

    tripi_detect_close(det);
    tripi_engine_destroy(eng);
    return 0;
}
#endif /* TRIPI_DETECT_STANDALONE */

/* ============================================================================
 * Universal & Modular Runtime LoRA Tests (PEFT + GGUF + Stacking + Kernel)
 * ============================================================================ */

static void write_u32_le(FILE *f, uint32_t v) { fwrite(&v, 4, 1, f); }
static void write_u64_le(FILE *f, uint64_t v) { fwrite(&v, 8, 1, f); }
static void write_f32_le(FILE *f, float v)    { fwrite(&v, 4, 1, f); }
static void write_gguf_str(FILE *f, const char *s) {
    uint64_t len = (uint64_t)strlen(s);
    write_u64_le(f, len);
    fwrite(s, 1, (size_t)len, f);
}

static uint16_t f32_to_f16_bits(float v) {
    uint32_t x = 0;
    memcpy(&x, &v, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t  exp  = (int32_t)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (mant >> 13));
}

static int write_synthetic_gguf_lora(const char *path, int H, int FF, int R, float alpha,
                                     const float *q_a, const float *q_b,
                                     const float *g_a, const float *g_b,
                                     const float *gu_a, const float *gu_b) {
    FILE *f = fopen(path, "wb");
    if (!f) return -1;

    /* GGUF v3 header: magic, version=3, n_tensors=6, n_kv=3 */
    fwrite("GGUF", 1, 4, f);
    write_u32_le(f, 3u);
    write_u64_le(f, 6u);
    write_u64_le(f, 3u);

    /* KV 1: general.type = "adapter" */
    write_gguf_str(f, "general.type");
    write_u32_le(f, 8u); /* STRING */
    write_gguf_str(f, "adapter");

    /* KV 2: adapter.type = "lora" */
    write_gguf_str(f, "adapter.type");
    write_u32_le(f, 8u); /* STRING */
    write_gguf_str(f, "lora");

    /* KV 3: adapter.lora.alpha = alpha */
    write_gguf_str(f, "adapter.lora.alpha");
    write_u32_le(f, 6u); /* FLOAT32 */
    write_f32_le(f, alpha);

    /* Tensor payloads (32-byte aligned offsets) */
    size_t sz_qa  = (size_t)R * (size_t)H * 4u;
    size_t sz_qb  = (size_t)H * (size_t)R * 4u;
    size_t sz_ga  = (size_t)R * (size_t)H * 2u;       /* F16 */
    size_t sz_gb  = (size_t)FF * (size_t)R * 2u;      /* F16 */
    size_t sz_gua = (size_t)R * (size_t)H * 4u;       /* F32 */
    size_t sz_gub = (size_t)(2 * FF) * (size_t)R * 4u;/* F32 fused gate_up via ffn_up */

    uint64_t off0 = 0;
    uint64_t off1 = (off0 + sz_qa  + 31u) & ~31ULL;
    uint64_t off2 = (off1 + sz_qb  + 31u) & ~31ULL;
    uint64_t off3 = (off2 + sz_ga  + 31u) & ~31ULL;
    uint64_t off4 = (off3 + sz_gb  + 31u) & ~31ULL;
    uint64_t off5 = (off4 + sz_gua + 31u) & ~31ULL;

    struct { const char *name; uint64_t d0, d1; uint32_t type; uint64_t off; } tdefs[6] = {
        { "blk.0.attn_q.weight.lora_a",   (uint64_t)H,  (uint64_t)R,        0u, off0 },
        { "blk.0.attn_q.weight.lora_b",   (uint64_t)R,  (uint64_t)H,        0u, off1 },
        { "blk.0.ffn_gate.weight.lora_a", (uint64_t)H,  (uint64_t)R,        1u, off2 },
        { "blk.0.ffn_gate.weight.lora_b", (uint64_t)R,  (uint64_t)FF,       1u, off3 },
        { "blk.0.ffn_up.weight.lora_a",   (uint64_t)H,  (uint64_t)R,        0u, off4 },
        { "blk.0.ffn_up.weight.lora_b",   (uint64_t)R,  (uint64_t)(2 * FF), 0u, off5 },
    };
    for (int i = 0; i < 6; i++) {
        write_gguf_str(f, tdefs[i].name);
        write_u32_le(f, 2u);
        write_u64_le(f, tdefs[i].d0);
        write_u64_le(f, tdefs[i].d1);
        write_u32_le(f, tdefs[i].type);
        write_u64_le(f, tdefs[i].off);
    }

    /* Pad header to 32-byte alignment */
    long cur = ftell(f);
    long data_start = (cur + 31L) & ~31L;
    uint8_t zero = 0;
    while (cur < data_start) { fwrite(&zero, 1, 1, f); cur++; }

    uint64_t total_data = off5 + sz_gub;
    uint8_t *blob = (uint8_t *)calloc(1, (size_t)total_data);
    if (!blob) { fclose(f); return -1; }
    memcpy(blob + off0, q_a, sz_qa);
    memcpy(blob + off1, q_b, sz_qb);
    uint16_t *ga16 = (uint16_t *)(blob + off2);
    for (size_t i = 0; i < (size_t)R * (size_t)H; i++) ga16[i] = f32_to_f16_bits(g_a[i]);
    uint16_t *gb16 = (uint16_t *)(blob + off3);
    for (size_t i = 0; i < (size_t)FF * (size_t)R; i++) gb16[i] = f32_to_f16_bits(g_b[i]);
    memcpy(blob + off4, gu_a, sz_gua);
    memcpy(blob + off5, gu_b, sz_gub);

    fwrite(blob, 1, (size_t)total_data, f);
    free(blob);
    fclose(f);
    return 0;
}

int test_lora_universal_modular(void) {
    const int NL = 2, H = 16, FF = 32, R1 = 4, R2 = 2;
    char err[256] = {0};

    /* 1. CLI "<path>[:<scale>]" parser */
    {
        char pbuf[256];
        float sc = 0.0f;
        bool has_sc = false;
        EXPECT(tripi_lora_parse_cli_arg("/tmp/nonexistent_lora.gguf:0.75", pbuf, sizeof(pbuf), &sc, &has_sc) == 0,
               "parse path:scale");
        EXPECT(strcmp(pbuf, "/tmp/nonexistent_lora.gguf") == 0 && has_sc && fabsf(sc - 0.75f) < 1e-6f,
               "parsed path=%s sc=%g", pbuf, sc);
        EXPECT(tripi_lora_parse_cli_arg("/tmp/dir:with:colon/adapter.safetensors", pbuf, sizeof(pbuf), &sc, &has_sc) == 0,
               "parse non-numeric colon");
        EXPECT(strcmp(pbuf, "/tmp/dir:with:colon/adapter.safetensors") == 0 && !has_sc,
               "non-numeric colon should stay intact");
    }

    /* 2. Cross-architecture PEFT SafeTensors + alpha_pattern + generic dir auto-discovery */
    char dir_st[] = "/tmp/tripi_lora_st_XXXXXX";
    char dir_gg[] = "/tmp/tripi_lora_gg_XXXXXX";
    EXPECT(mkdtemp(dir_st) != NULL, "mkdtemp st");
    EXPECT(mkdtemp(dir_gg) != NULL, "mkdtemp gg");

    char st_file[512], cfg_file[512], gg_file[512];
    snprintf(st_file,  sizeof(st_file),  "%s/my_custom_adapter.safetensors", dir_st);
    snprintf(cfg_file, sizeof(cfg_file), "%s/adapter_config.json", dir_st);
    snprintf(gg_file,  sizeof(gg_file),  "%s/my_custom_adapter.gguf", dir_gg);

    float a1_q[4 * 16], b1_q[16 * 4], b1_qkv[48 * 4], b1_ff[32 * 4], a1_ff[4 * 32], b1_gu[64 * 4];
    float b1_sh[16 * 4], a1_sh[4 * 16];
    fill_det_pattern(a1_q,   64,  301, 0.4f);
    fill_det_pattern(b1_q,   64,  302, 0.4f);
    fill_det_pattern(b1_qkv, 192, 303, 0.3f);
    fill_det_pattern(b1_ff,  128, 304, 0.3f);
    fill_det_pattern(a1_ff,  128, 305, 0.3f);
    fill_det_pattern(b1_gu,  256, 306, 0.25f);
    fill_det_pattern(b1_sh,  64,  307, 0.3f);
    fill_det_pattern(a1_sh,  64,  308, 0.3f);

    StBuilder stb = {0};
    EXPECT(stb_add(&stb, "transformer.h.0.attention.wq.lora_A.weight", 0, 2, R1, H, a1_q) == 0, "wq A");
    EXPECT(stb_add(&stb, "transformer.h.0.attention.wq.lora_B.weight", 0, 2, H, R1, b1_q) == 0, "wq B");
    EXPECT(stb_add(&stb, "transformer.h.0.attention.wk.lora_A.weight", 0, 2, R1, H, a1_q) == 0, "wk A");
    EXPECT(stb_add(&stb, "transformer.h.0.attention.wk.lora_B.weight", 0, 2, H, R1, b1_q) == 0, "wk B");
    EXPECT(stb_add(&stb, "transformer.h.0.attention.wv.lora_A.weight", 0, 2, R1, H, a1_q) == 0, "wv A");
    EXPECT(stb_add(&stb, "transformer.h.0.attention.wv.lora_B.weight", 0, 2, H, R1, b1_q) == 0, "wv B");
    EXPECT(stb_add(&stb, "transformer.h.0.attention.wo.lora_A.weight", 0, 2, R1, H, a1_q) == 0, "wo A");
    EXPECT(stb_add(&stb, "transformer.h.0.attention.wo.lora_B.weight", 0, 2, H, R1, b1_q) == 0, "wo B");
    EXPECT(stb_add(&stb, "backbone.layers.0.feed_forward.w1.lora_A.weight", 0, 2, R1, H, a1_q) == 0, "w1 A");
    EXPECT(stb_add(&stb, "backbone.layers.0.feed_forward.w1.lora_B.weight", 0, 2, FF, R1, b1_ff) == 0, "w1 B");
    EXPECT(stb_add(&stb, "backbone.layers.0.feed_forward.w3.lora_A.weight", 0, 2, R1, H, a1_q) == 0, "w3 A");
    EXPECT(stb_add(&stb, "backbone.layers.0.feed_forward.w3.lora_B.weight", 0, 2, FF, R1, b1_ff) == 0, "w3 B");
    EXPECT(stb_add(&stb, "backbone.layers.0.feed_forward.w2.lora_A.weight", 0, 2, R1, FF, a1_ff) == 0, "w2 A");
    EXPECT(stb_add(&stb, "backbone.layers.0.feed_forward.w2.lora_B.weight", 0, 2, H, R1, b1_q) == 0, "w2 B");
    EXPECT(stb_add(&stb, "model.layers.1.self_attn.qkv_proj.lora_A.weight", 0, 2, R1, H, a1_q) == 0, "qkv A");
    EXPECT(stb_add(&stb, "model.layers.1.self_attn.qkv_proj.lora_B.weight", 0, 2, 3 * H, R1, b1_qkv) == 0, "qkv B");
    EXPECT(stb_add(&stb, "model.layers.1.mlp.gate_up_proj.lora_A.weight", 0, 2, R1, H, a1_q) == 0, "gu A");
    EXPECT(stb_add(&stb, "model.layers.1.mlp.gate_up_proj.lora_B.weight", 0, 2, 2 * FF, R1, b1_gu) == 0, "gu B");
    EXPECT(stb_add(&stb, "model.layers.1.conv.in_proj.lora_A.weight", 0, 2, R1, H, a1_q) == 0, "conv_in A");
    EXPECT(stb_add(&stb, "model.layers.1.conv.in_proj.lora_B.weight", 0, 2, 3 * H, R1, b1_qkv) == 0, "conv_in B");
    EXPECT(stb_add(&stb, "model.layers.1.conv.out_proj.lora_A.weight", 0, 2, R1, H, a1_q) == 0, "conv_out A");
    EXPECT(stb_add(&stb, "model.layers.1.conv.out_proj.lora_B.weight", 0, 2, H, R1, b1_q) == 0, "conv_out B");
    EXPECT(stb_add(&stb, "model.layers.1.mlp.shared_expert.gate_proj.lora_A.weight", 0, 2, R1, H, a1_sh) == 0, "shg A");
    EXPECT(stb_add(&stb, "model.layers.1.mlp.shared_expert.gate_proj.lora_B.weight", 0, 2, H, R1, b1_sh) == 0, "shg B");

    size_t st_sz = 0;
    uint8_t *st_buf = stb_serialize(&stb, &st_sz);
    stb_free(&stb);
    EXPECT(st_buf != NULL, "serialize st");
    FILE *fs = fopen(st_file, "wb");
    EXPECT(fs != NULL, "open st_file");
    fwrite(st_buf, 1, st_sz, fs);
    fclose(fs);
    free(st_buf);

    /* Write adapter_config.json with default lora_alpha=8.0 and alpha_pattern override for attention.wq=16.0 */
    FILE *fc = fopen(cfg_file, "wb");
    EXPECT(fc != NULL, "open cfg_file");
    fprintf(fc, "{\"r\":4,\"lora_alpha\":8.0,\"alpha_pattern\":{\"attention.wq\":16.0}}\n");
    fclose(fc);

    /* Open via directory path (verifies generic directory auto-discovery) */
    TriPiLoraAdapter *ad_st = tripi_lora_open(dir_st, 1.0f, NL, H, FF, err, sizeof(err));
    EXPECT(ad_st != NULL, "open st dir failed: %s", err);
    EXPECT(tripi_lora_num_pairs(ad_st) == 12, "expected 12 pairs, got %d", tripi_lora_num_pairs(ad_st));
    /* Verify alpha_pattern: attention.wq got alpha=16 / r=4 -> scale=4.0; attention.wk got alpha=8 / r=4 -> scale=2.0 */
    const float *wq_b = (const float *)tripi_lora_spec(ad_st)->layers[0].slot[TRIPI_LORA_Q].b;
    const float *wk_b = (const float *)tripi_lora_spec(ad_st)->layers[0].slot[TRIPI_LORA_K].b;
    EXPECT(fabsf(wq_b[0] - b1_q[0] * 4.0f) < 1e-5f, "alpha_pattern wq mismatch");
    EXPECT(fabsf(wk_b[0] - b1_q[0] * 2.0f) < 1e-5f, "default alpha wk mismatch");
    tripi_lora_close(ad_st);

    /* 3. Synthetic GGUF v3 LoRA adapter (auto-discovered from dir_gg) */
    float a2_q[2 * 16], b2_q[16 * 2], a2_g[2 * 16], b2_g[32 * 2], a2_gu[2 * 16], b2_gu[64 * 2];
    fill_det_pattern(a2_q,  32,  401, 0.5f);
    fill_det_pattern(b2_q,  32,  402, 0.5f);
    fill_det_pattern(a2_g,  32,  403, 0.4f);
    fill_det_pattern(b2_g,  64,  404, 0.4f);
    fill_det_pattern(a2_gu, 32,  405, 0.3f);
    fill_det_pattern(b2_gu, 128, 406, 0.3f);
    EXPECT(write_synthetic_gguf_lora(gg_file, H, FF, R2, 12.0f, a2_q, b2_q, a2_g, b2_g, a2_gu, b2_gu) == 0,
           "write synthetic gguf lora");

    TriPiLoraAdapter *ad_gg = tripi_lora_open(dir_gg, 1.0f, NL, H, FF, err, sizeof(err));
    EXPECT(ad_gg != NULL, "open gguf dir failed: %s", err);
    EXPECT(tripi_lora_num_pairs(ad_gg) == 3, "expected 3 gguf pairs, got %d", tripi_lora_num_pairs(ad_gg));
    EXPECT(tripi_lora_spec(ad_gg)->layers[0].slot[TRIPI_LORA_Q].rank == R2, "gguf Q rank");
    EXPECT(tripi_lora_spec(ad_gg)->layers[0].slot[TRIPI_LORA_FFN_GATE].rank == R2, "gguf FFN_GATE rank");
    EXPECT(tripi_lora_spec(ad_gg)->layers[0].slot[TRIPI_LORA_FFN_GATE_UP].rank == R2,
           "gguf fused ffn_up [2*FF, H] must auto-promote to FFN_GATE_UP");
    tripi_lora_close(ad_gg);

    /* 4. Multi-adapter stacking (SafeTensors r=4 s=0.75 + GGUF r=2 s=1.25 -> combined r=6) */
    TriPiLoraLoadItem stack[2] = {
        { dir_st, 0.75f },
        { dir_gg, 1.25f },
    };
    TriPiLoraAdapter *ad_stack = tripi_lora_open_stack(stack, 2, NL, H, FF, err, sizeof(err));
    EXPECT(ad_stack != NULL, "open stack failed: %s", err);
    const TriPiLoraMatrix *sq = &tripi_lora_spec(ad_stack)->layers[0].slot[TRIPI_LORA_Q];
    EXPECT(sq->rank == R1 + R2 && sq->in_dim == H && sq->out_dim == H, "stacked rank=%d", sq->rank);

    /* Verify tripi_lora_apply_f32() into strided buffer with non-zero col_off against FP64 sum */
    const int M = 3;
    const int STRIDE = 48;
    const int COL_OFF = 16;
    float x[3 * 16];
    float dst[3 * 48];
    fill_det_pattern(x,   48,  501, 1.0f);
    fill_det_pattern(dst, 144, 502, 0.2f);
    float base_dst[3 * 48];
    memcpy(base_dst, dst, sizeof(dst));

    float scratch[16];
    tripi_lora_apply_f32(sq, x, M, dst, STRIDE, COL_OFF, scratch);

    /* Scale 1: (alpha_pattern 16.0 / 4.0) * 0.75 = 3.0; Scale 2: (12.0 / 2.0) * 1.25 = 7.5 */
    for (int t = 0; t < M; t++) {
        for (int c = 0; c < STRIDE; c++) {
            double expected = (double)base_dst[t * STRIDE + c];
            if (c >= COL_OFF && c < COL_OFF + H) {
                int o = c - COL_OFF;
                for (int r = 0; r < R1; r++) {
                    double dot = 0.0;
                    for (int k = 0; k < H; k++) dot += (double)x[t * H + k] * (double)a1_q[r * H + k];
                    expected += dot * (double)b1_q[o * R1 + r] * 3.0;
                }
                for (int r = 0; r < R2; r++) {
                    double dot = 0.0;
                    for (int k = 0; k < H; k++) dot += (double)x[t * H + k] * (double)a2_q[r * H + k];
                    expected += dot * (double)b2_q[o * R2 + r] * 7.5;
                }
            }
            double got = (double)dst[t * STRIDE + c];
            EXPECT(fabs(got - expected) < 1e-4, "stacked apply err[%d,%d]=%g (got=%g exp=%g)",
                   t, c, fabs(got - expected), got, expected);
        }
    }

    tripi_lora_close(ad_stack);
    unlink(st_file);
    unlink(cfg_file);
    unlink(gg_file);
    rmdir(dir_st);
    rmdir(dir_gg);
    return 0;
}
