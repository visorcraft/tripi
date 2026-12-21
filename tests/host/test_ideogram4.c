/*
 * test_ideogram4.c - Standalone host unit test suite for TriPi Ideogram 4 engine.
 *
 * Compile & run:
 *   cc -std=c11 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined \
 *      -I csrc tests/host/test_ideogram4.c csrc/tripi_ideogram4.c csrc/tripi_png.c csrc/tripi_json.c \
 *      -lm -lpthread -o /tmp/test_ideogram4 && /tmp/test_ideogram4
 */
#define _POSIX_C_SOURCE 200809L
#include "tripi_ideogram4.h"

#include <assert.h>
#include <math.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static int g_pass = 0;

#define CHECK(cond, msg) do {                                             \
    if (!(cond)) {                                                        \
        fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg)); \
        exit(1);                                                          \
    }                                                                     \
} while (0)

#define CHECK_NEAR(a, b, tol, msg) do {                                   \
    double _da = (double)(a), _db = (double)(b);                          \
    if (!isfinite(_da) || !isfinite(_db) || fabs(_da - _db) > (tol)) {    \
        fprintf(stderr, "FAIL [%s:%d]: %s (got %.8f, expected %.8f, tol %.2e)\n", \
                __FILE__, __LINE__, (msg), _da, _db, (double)(tol));      \
        exit(1);                                                          \
    }                                                                     \
} while (0)

static void test_fp8_and_nf4_dequant(void) {
    /* 1. FP8 E4M3FN exact edge cases */
    CHECK_NEAR(tripi_i4_fp8_e4m3fn_to_f32(0x00u),  0.0f,   1e-9, "fp8 +0");
    CHECK_NEAR(tripi_i4_fp8_e4m3fn_to_f32(0x80u),  0.0f,   1e-9, "fp8 -0");
    CHECK_NEAR(tripi_i4_fp8_e4m3fn_to_f32(0x38u),  1.0f,   1e-9, "fp8 1.0");
    CHECK_NEAR(tripi_i4_fp8_e4m3fn_to_f32(0xB8u), -1.0f,   1e-9, "fp8 -1.0");
    CHECK_NEAR(tripi_i4_fp8_e4m3fn_to_f32(0x7Eu),  448.0f, 1e-6, "fp8 max normal 448");
    CHECK_NEAR(tripi_i4_fp8_e4m3fn_to_f32(0xFEu), -448.0f, 1e-6, "fp8 min normal -448");
    CHECK_NEAR(tripi_i4_fp8_e4m3fn_to_f32(0x01u),  ldexpf(1.0f, -9), 1e-9, "fp8 min subnormal");
    CHECK(isnan(tripi_i4_fp8_e4m3fn_to_f32(0x7Fu)), "fp8 0x7F is NaN");
    CHECK(isnan(tripi_i4_fp8_e4m3fn_to_f32(0xFFu)), "fp8 0xFF is NaN");

    /* Roundtrip FP8 with per-row scale */
    const float src[8] = { -12.5f, -3.25f, 0.0f, 0.5f, 1.0f, 2.0f, 10.0f, 25.0f };
    float scales[2] = { 12.5f / 448.0f, 25.0f / 448.0f };
    uint8_t q[8];
    for (int r = 0; r < 2; r++) {
        for (int c = 0; c < 4; c++) {
            q[r * 4 + c] = tripi_i4_f32_to_fp8_e4m3fn(src[r * 4 + c] / scales[r]);
        }
    }
    float deq[8];
    tripi_i4_dequant_fp8_e4m3fn(q, scales, 2, 4, deq);
    for (int i = 0; i < 8; i++) {
        float tol = fabsf(src[i]) * 0.08f + 1e-3f;
        CHECK_NEAR(deq[i], src[i], tol, "fp8 row-scaled dequant accuracy");
    }

    /* 2. NF4 packed nibble order (high nibble = even idx, low nibble = odd idx) + multi-block absmax */
    uint8_t nf4_packed[4] = {
        (uint8_t)((0u << 4) | 15u), /* idx 0 -> -1.0, idx 1 -> +1.0 */
        (uint8_t)((7u << 4) |  8u), /* idx 2 ->  0.0, idx 3 -> +0.0795803 */
        (uint8_t)((1u << 4) | 14u), /* idx 4 -> -0.6961928, idx 5 -> +0.7229568 */
        (uint8_t)((5u << 4) | 10u), /* idx 6 -> -0.1847734, idx 7 -> +0.2461123 */
    };
    float absmax[2] = { 2.5f, 0.5f };
    float nf4_out[8];
    tripi_i4_dequant_nf4(nf4_packed, absmax, 8, 4, nf4_out);
    CHECK_NEAR(nf4_out[0], -2.5f, 1e-6, "nf4 idx 0");
    CHECK_NEAR(nf4_out[1],  2.5f, 1e-6, "nf4 idx 1");
    CHECK_NEAR(nf4_out[2],  0.0f, 1e-6, "nf4 idx 2");
    CHECK_NEAR(nf4_out[3],  TRIPI_I4_NF4_LUT[8]  * 2.5f, 1e-6, "nf4 idx 3");
    CHECK_NEAR(nf4_out[4],  TRIPI_I4_NF4_LUT[1]  * 0.5f, 1e-6, "nf4 idx 4");
    CHECK_NEAR(nf4_out[5],  TRIPI_I4_NF4_LUT[14] * 0.5f, 1e-6, "nf4 idx 5");
    CHECK_NEAR(nf4_out[6],  TRIPI_I4_NF4_LUT[5]  * 0.5f, 1e-6, "nf4 idx 6");
    CHECK_NEAR(nf4_out[7],  TRIPI_I4_NF4_LUT[10] * 0.5f, 1e-6, "nf4 idx 7");

    /* 3. BF16 & F16 roundtrip */
    const float vals[5] = { 0.0f, -1.5f, 3.140625f, 0.0009765625f, -42.25f };
    for (int i = 0; i < 5; i++) {
        CHECK_NEAR(tripi_i4_bf16_to_f32(tripi_i4_f32_to_bf16(vals[i])), vals[i], 0.02, "bf16 roundtrip");
        CHECK_NEAR(tripi_i4_f16_to_f32(tripi_i4_f32_to_f16(vals[i])),   vals[i], 0.02, "f16 roundtrip");
    }

    printf("[PASS] test_fp8_and_nf4_dequant\n");
    g_pass++;
}

static void test_qwen3_13layer_concat(void) {
    /* Verify exact 13-layer list and permute(1, 2, 3, 0) feature ordering */
    const int expected_layers[13] = { 0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 35 };
    for (int i = 0; i < 13; i++) {
        CHECK(TRIPI_I4_QWEN3_VL_LAYERS[i] == expected_layers[i], "qwen3 layer tap index");
    }

    const int K = 13, L = 3, H = 4;
    float storage[13][12];
    const float *ptrs[13];
    for (int k = 0; k < K; k++) {
        ptrs[k] = storage[k];
        for (int l = 0; l < L; l++) {
            for (int h = 0; h < H; h++) {
                storage[k][l * H + h] = (float)(k * 100 + l * 10 + h);
            }
        }
    }
    int32_t indic[3] = { TRIPI_I4_INDICATOR_LLM, TRIPI_I4_INDICATOR_LLM, TRIPI_I4_INDICATOR_IMAGE };
    float out[3 * 4 * 13];
    tripi_i4_concat_qwen3_layers(ptrs, K, L, H, indic, out);

    for (int l = 0; l < 2; l++) {
        for (int h = 0; h < H; h++) {
            for (int k = 0; k < K; k++) {
                float got = out[l * (H * K) + h * K + k];
                float exp = (float)(k * 100 + l * 10 + h);
                CHECK_NEAR(got, exp, 1e-6, "qwen3 concat permute(1,2,3,0)");
            }
        }
    }
    /* Non-LLM token must be zeroed */
    for (int i = 0; i < H * K; i++) {
        CHECK_NEAR(out[2 * (H * K) + i], 0.0f, 1e-9, "non-LLM token zeroed");
    }

    printf("[PASS] test_qwen3_13layer_concat\n");
    g_pass++;
}

static void test_mrope_3d_orthogonality(void) {
    const int head_dim = 256;
    const int mrope_section[3] = { 24, 20, 20 };
    const int num_text = 3, grid_h = 2, grid_w = 2;
    const int L = num_text + grid_h * grid_w;

    int32_t pos_ids[7 * 3];
    int32_t seg_ids[7];
    int32_t indic[7];
    tripi_i4_build_sequence_meta(num_text, grid_h, grid_w, pos_ids, seg_ids, indic);

    /* Verify text positions (i, i, i) and image positions (65536, r+65536, c+65536) */
    CHECK(pos_ids[2 * 3 + 0] == 2 && pos_ids[2 * 3 + 1] == 2 && pos_ids[2 * 3 + 2] == 2, "text pos_ids");
    CHECK(pos_ids[6 * 3 + 0] == 65536 && pos_ids[6 * 3 + 1] == 65537 && pos_ids[6 * 3 + 2] == 65537, "image pos_ids");
    CHECK(indic[0] == TRIPI_I4_INDICATOR_LLM && indic[3] == TRIPI_I4_INDICATOR_IMAGE, "indicators");

    float *cos_tbl = (float *)calloc((size_t)L * head_dim, sizeof(float));
    float *sin_tbl = (float *)calloc((size_t)L * head_dim, sizeof(float));
    tripi_i4_mrope_compute(pos_ids, L, head_dim, 5000000.0, mrope_section, cos_tbl, sin_tbl);

    /* cos^2 + sin^2 == 1 everywhere */
    for (int i = 0; i < L * head_dim; i++) {
        float c2s2 = cos_tbl[i] * cos_tbl[i] + sin_tbl[i] * sin_tbl[i];
        CHECK_NEAR(c2s2, 1.0f, 1e-5, "mrope unit circle");
    }

    /* Rotation preserves L2 norm */
    float *q = (float *)calloc((size_t)L * head_dim, sizeof(float));
    double norm_before[7];
    for (int l = 0; l < L; l++) {
        double ss = 0.0;
        for (int d = 0; d < head_dim; d++) {
            float v = sinf((float)(l * 13 + d) * 0.17f);
            q[l * head_dim + d] = v;
            ss += (double)v * (double)v;
        }
        norm_before[l] = sqrt(ss);
    }
    tripi_i4_apply_rope_inplace(q, 1, L, head_dim, cos_tbl, sin_tbl);
    for (int l = 0; l < L; l++) {
        double ss = 0.0;
        for (int d = 0; d < head_dim; d++) ss += (double)q[l * head_dim + d] * (double)q[l * head_dim + d];
        CHECK_NEAR(sqrt(ss), norm_before[l], 1e-4, "mrope norm preservation");
    }

    /* Relative-position inner product invariance: <R(p1) u, R(p2) v> == <R(p1-p2) u, v> */
    int32_t p_pair[3 * 3] = {
        65536, 65540, 65542,  /* p1 */
        65536, 65537, 65538,  /* p2 */
        0,     3,     4       /* p1 - p2 */
    };
    float c3[3 * 256], s3[3 * 256];
    tripi_i4_mrope_compute(p_pair, 3, head_dim, 5000000.0, mrope_section, c3, s3);

    float u1[256], v2[256], u_diff[256], v_orig[256];
    for (int d = 0; d < head_dim; d++) {
        u1[d] = u_diff[d] = cosf((float)d * 0.23f);
        v2[d] = v_orig[d] = sinf((float)d * 0.31f);
    }
    tripi_i4_apply_rope_inplace(u1,     1, 1, head_dim, c3 + 0 * 256, s3 + 0 * 256);
    tripi_i4_apply_rope_inplace(v2,     1, 1, head_dim, c3 + 1 * 256, s3 + 1 * 256);
    tripi_i4_apply_rope_inplace(u_diff, 1, 1, head_dim, c3 + 2 * 256, s3 + 2 * 256);
    double dot1 = 0.0, dot2 = 0.0;
    for (int d = 0; d < head_dim; d++) {
        dot1 += (double)u1[d] * (double)v2[d];
        dot2 += (double)u_diff[d] * (double)v_orig[d];
    }
    CHECK_NEAR(dot1, dot2, 1e-3, "mrope relative position invariance");

    free(cos_tbl); free(sin_tbl); free(q);
    printf("[PASS] test_mrope_3d_orthogonality\n");
    g_pass++;
}

static void test_latent_patchify_roundtrip(void) {
    const int ae_ch = 32, grid_h = 3, grid_w = 4, patch = 2;
    const int lat_h = grid_h * patch, lat_w = grid_w * patch;
    const int n_lat = ae_ch * lat_h * lat_w;

    float *orig  = (float *)malloc((size_t)n_lat * sizeof(float));
    float *toks  = (float *)malloc((size_t)n_lat * sizeof(float));
    float *rec   = (float *)malloc((size_t)n_lat * sizeof(float));
    float *normd = (float *)malloc((size_t)n_lat * sizeof(float));

    for (int i = 0; i < n_lat; i++) orig[i] = sinf((float)i * 0.07f) * 1.3f;

    tripi_i4_latent_patchify(orig, ae_ch, grid_h, grid_w, patch, toks);
    tripi_i4_latent_unpatchify(toks, ae_ch, grid_h, grid_w, patch, false, rec);
    for (int i = 0; i < n_lat; i++) {
        CHECK_NEAR(rec[i], orig[i], 1e-7, "2x2 latent patchify/unpatchify roundtrip");
    }

    /* Verify latent norm applies exact scale & shift */
    tripi_i4_latent_unpatchify(toks, ae_ch, grid_h, grid_w, patch, true, normd);
    /* Check token (0,0), patch (0,0), channel 0 -> norm idx 0 */
    CHECK_NEAR(normd[0], orig[0] * TRIPI_I4_LATENT_SCALE[0] + TRIPI_I4_LATENT_SHIFT[0], 1e-6, "latent norm ch 0");

    free(orig); free(toks); free(rec); free(normd);
    printf("[PASS] test_latent_patchify_roundtrip\n");
    g_pass++;
}

static void test_transformer_block_and_segment_mask(void) {
    TriPiIdeogram4Config cfg;
    tripi_i4_config_default(&cfg);
    cfg.emb_dim = 64;
    cfg.num_layers = 2;
    cfg.num_heads = 4;        /* head_dim = 16 */
    cfg.intermediate_size = 128;
    cfg.adaln_dim = 32;
    cfg.in_channels = 128;
    cfg.llm_features_dim = 52;
    cfg.mrope_section[0] = 2;
    cfg.mrope_section[1] = 2;
    cfg.mrope_section[2] = 2;

    char err[256] = {0};
    TriPiIdeogram4Dit *dit = tripi_i4_dit_create_synthetic(&cfg, 12345, 2, err, sizeof(err));
    CHECK(dit != NULL, "create synthetic mini DiT");

    const int L = 6, H = cfg.emb_dim, HD = H / cfg.num_heads;
    int32_t pos_ids[6 * 3] = {
        0,0,0,  1,1,1,  65536,65536,65536,
        0,0,0,  1,1,1,  65536,65536,65536
    };
    int32_t seg_ids[6] = { 1, 1, 1, 2, 2, 2 };
    float cos_tbl[6 * 16], sin_tbl[6 * 16];
    tripi_i4_mrope_compute(pos_ids, L, HD, cfg.rope_theta, cfg.mrope_section, cos_tbl, sin_tbl);

    float x1[6 * 64], x2[6 * 64], out1[6 * 64], out2[6 * 64], adaln[32];
    for (int i = 0; i < 32; i++) adaln[i] = 0.25f * sinf((float)i);
    for (int i = 0; i < 6 * 64; i++) x1[i] = x2[i] = 0.3f * cosf((float)i * 0.19f);
    /* Perturb segment 2 only in x2; segment 1 outputs must remain bit-identical! */
    for (int i = 3 * 64; i < 6 * 64; i++) x2[i] += 5.0f;

    CHECK(tripi_i4_dit_block_forward(dit, 0, x1, L, seg_ids, cos_tbl, sin_tbl, adaln, out1) == 0, "block fwd 1");
    CHECK(tripi_i4_dit_block_forward(dit, 0, x2, L, seg_ids, cos_tbl, sin_tbl, adaln, out2) == 0, "block fwd 2");

    for (int i = 0; i < 3 * 64; i++) {
        CHECK(isfinite(out1[i]), "block output finite");
        CHECK_NEAR(out1[i], out2[i], 1e-6, "segment_ids block-diagonal isolation");
    }
    /* Segment 2 must have changed */
    double diff_seg2 = 0.0;
    for (int i = 3 * 64; i < 6 * 64; i++) diff_seg2 += fabs((double)out1[i] - (double)out2[i]);
    CHECK(diff_seg2 > 1.0, "segment 2 perturbation changes segment 2 output");

    tripi_i4_dit_free(dit);
    printf("[PASS] test_transformer_block_and_segment_mask\n");
    g_pass++;
}

static void test_scheduler_cfg_and_teacache(void) {
    /* 1. LogitNormalSchedule monotonicity & resolution shift */
    TriPiI4Schedule s512  = tripi_i4_schedule_for_resolution(512,  512,  0.0, 1.75, -15.0, 18.0);
    TriPiI4Schedule s1024 = tripi_i4_schedule_for_resolution(1024, 1024, 0.0, 1.75, -15.0, 18.0);
    CHECK_NEAR(s512.mean, 0.0, 1e-9, "512x512 mean == known_mean");
    CHECK_NEAR(s1024.mean, 0.5 * log(4.0), 1e-9, "1024x1024 mean shift == ln(2)");

    float prev = 2.0f;
    for (int i = 0; i <= 20; i++) {
        float tv = tripi_i4_schedule_eval(&s1024, (double)i / 20.0);
        CHECK(tv > 0.0f && tv < 1.0f, "schedule in (0, 1)");
        CHECK(tv <= prev, "schedule monotonically non-increasing in u");
        prev = tv;
    }

    /* 2. Euler asymmetric CFG step */
    float z[4] = { 1.0f, -1.0f, 0.5f, 0.25f };
    float pv[4] = { 2.0f,  0.0f, 1.0f, -1.0f };
    float nv[4] = { 0.0f,  1.0f, 0.0f,  1.0f };
    tripi_i4_euler_cfg_step(z, pv, nv, 4, 7.0f, 0.8f, 0.6f);
    /* v[0] = 7*2 + (-6)*0 = 14; delta = -0.2; z[0] = 1 + 14*(-0.2) = -1.8 */
    CHECK_NEAR(z[0], -1.8f, 1e-6, "euler cfg step z[0]");
    /* v[1] = 7*0 + (-6)*1 = -6; delta = -0.2; z[1] = -1 + (-6)*(-0.2) = 0.2 */
    CHECK_NEAR(z[1],  0.2f, 1e-6, "euler cfg step z[1]");

    /* 3. TeaCache skip/compute gating */
    TriPiI4TeaCache tc;
    CHECK(tripi_i4_teacache_init(&tc, 0.15f, 4, 4) == 0, "teacache init");
    float sig0[4] = { 1.0f, 1.0f, 1.0f, 1.0f };
    float sig1[4] = { 1.05f, 1.05f, 1.05f, 1.05f }; /* rel_l1 = 0.05 < 0.15 -> skip */
    float sig2[4] = { 1.25f, 1.25f, 1.25f, 1.25f }; /* accum = 0.05 + 0.25 = 0.30 >= 0.15 -> compute */
    float v0[4]   = { 0.1f, 0.2f, 0.3f, 0.4f };

    /* First step (idx = num_steps - 1 = 4) never skips */
    CHECK(!tripi_i4_teacache_should_skip(&tc, sig0, 4, 5), "first step computes");
    tripi_i4_teacache_update(&tc, sig0, v0);
    /* Small delta skips */
    CHECK(tripi_i4_teacache_should_skip(&tc, sig1, 3, 5), "small delta skips");
    /* Large delta computes */
    CHECK(!tripi_i4_teacache_should_skip(&tc, sig2, 2, 5), "large delta computes");
    tripi_i4_teacache_update(&tc, sig2, v0);
    /* Last step (idx = 0) never skips even with identical signature */
    CHECK(!tripi_i4_teacache_should_skip(&tc, sig2, 0, 5), "last step always computes");

    tripi_i4_teacache_free(&tc);
    printf("[PASS] test_scheduler_cfg_and_teacache\n");
    g_pass++;
}

static void test_end_to_end_mini_pipeline_and_png(void) {
    TriPiIdeogram4Config cfg;
    tripi_i4_config_default(&cfg);
    /* Compact dimensions for fast ASan/UBSan host verification while preserving
     * exact Ideogram 4 architecture (32-ch VAE, 2x2 patching -> 128 latent ch). */
    cfg.emb_dim = 64;
    cfg.num_layers = 2;
    cfg.num_heads = 4;
    cfg.intermediate_size = 128;
    cfg.adaln_dim = 32;
    cfg.ae_channels = 32;
    cfg.patch_size = 2;
    cfg.in_channels = 128;
    cfg.ae_scale_factor = 8;
    cfg.qwen_hidden_size = 4;
    cfg.num_activation_layers = 13;
    cfg.llm_features_dim = 4 * 13;
    cfg.mrope_section[0] = 2;
    cfg.mrope_section[1] = 2;
    cfg.mrope_section[2] = 2;
    cfg.vae_ch = 8;
    cfg.vae_ch_mult[0] = 1;
    cfg.vae_ch_mult[1] = 1;
    cfg.vae_ch_mult[2] = 2;
    cfg.vae_ch_mult[3] = 2;
    cfg.vae_num_res_blocks = 1;
    cfg.vae_num_groups = 4;

    char err[256] = {0};
    TriPiIdeogram4Dit *cond   = tripi_i4_dit_create_synthetic(&cfg, 101, 2, err, sizeof(err));
    TriPiIdeogram4Dit *uncond = tripi_i4_dit_create_synthetic(&cfg, 202, 2, err, sizeof(err));
    TriPiIdeogram4Vae *vae    = tripi_i4_vae_create_synthetic(&cfg, 303, 2, err, sizeof(err));
    CHECK(cond && uncond && vae, "create synthetic pipeline components");

    TriPiIdeogram4 *pipe = tripi_i4_pipeline_create(&cfg, cond, uncond, vae);
    CHECK(pipe != NULL, "create pipeline");

    /* 3 text tokens x 52 features */
    float text_feat[3 * 52];
    for (int i = 0; i < 3 * 52; i++) text_feat[i] = 0.1f * sinf((float)i * 0.37f);

    TriPiIdeogram4GenConfig gcfg;
    tripi_i4_gen_config_preset(&gcfg, TRIPI_I4_PRESET_TURBO_12);
    gcfg.width = 16;   /* 1x1 patch grid -> 2x2 latent -> 16x16 RGB */
    gcfg.height = 16;
    gcfg.num_steps = 4;
    gcfg.guidance_schedule = NULL;
    gcfg.guidance_scale = 7.0f;
    gcfg.seed = 42;
    gcfg.teacache_thresh = 0.0f;

    uint8_t *rgb1 = NULL, *rgb2 = NULL, *rgb3 = NULL;
    int w1 = 0, h1 = 0, w2 = 0, h2 = 0, w3 = 0, h3 = 0;
    TriPiIdeogram4Stats st1, st2, st_tc;

    CHECK(tripi_i4_generate_from_features(pipe, text_feat, 3, &gcfg, &rgb1, &w1, &h1, &st1, err, sizeof(err)) == 0, "gen run 1");
    CHECK(tripi_i4_generate_from_features(pipe, text_feat, 3, &gcfg, &rgb2, &w2, &h2, &st2, err, sizeof(err)) == 0, "gen run 2");
    CHECK(w1 == 16 && h1 == 16 && w2 == 16 && h2 == 16, "output dimensions 16x16");
    CHECK(st1.steps_executed == 4 && st1.teacache_skipped_steps == 0, "all 4 steps executed");
    CHECK(memcmp(rgb1, rgb2, (size_t)(16 * 16 * 3)) == 0, "deterministic seeded generation");

    /* Different seed produces different image */
    gcfg.seed = 999;
    CHECK(tripi_i4_generate_from_features(pipe, text_feat, 3, &gcfg, &rgb3, &w3, &h3, NULL, err, sizeof(err)) == 0, "gen run 3");
    CHECK(memcmp(rgb1, rgb3, (size_t)(16 * 16 * 3)) != 0, "different seed changes output");

    /* TeaCache enabled with generous threshold skips intermediate steps + PNG export */
    gcfg.seed = 42;
    gcfg.teacache_thresh = 10.0f;
    uint8_t *png = NULL;
    size_t png_len = 0;
    CHECK(tripi_i4_generate_png_from_features(pipe, text_feat, 3, &gcfg, &png, &png_len, &st_tc, err, sizeof(err)) == 0, "gen png with teacache");
    CHECK(st_tc.teacache_skipped_steps == 2 && st_tc.steps_executed == 2, "teacache skipped 2 intermediate steps");
    CHECK(png != NULL && png_len > 24, "png non-empty");
    const uint8_t png_sig[8] = { 0x89, 'P', 'N', 'G', '\r', '\n', 0x1A, '\n' };
    CHECK(memcmp(png, png_sig, 8) == 0, "valid PNG signature");

    free(rgb1); free(rgb2); free(rgb3); free(png);
    tripi_i4_pipeline_free(pipe);
    printf("[PASS] test_end_to_end_mini_pipeline_and_png (steps=%d, tc_skipped=%d, png=%zu bytes)\n",
           st_tc.steps_executed, st_tc.teacache_skipped_steps, png_len);
    g_pass++;
}

/* Helper to write a minimal valid Safetensors file containing a 1-layer mini
 * Ideogram4Transformer with mixed FP8 E4M3FN, NF4, and F32 tensors. */
typedef struct {
    char     name[96];
    char     dtype[16];
    int      ndims;
    uint64_t dims[4];
    size_t   nbytes;
    uint8_t *data;
} StEntry;

static void add_f32_entry(StEntry *arr, int *cnt, const char *name, int nd, uint64_t d0, uint64_t d1, float fill) {
    StEntry *e = &arr[(*cnt)++];
    snprintf(e->name, sizeof(e->name), "%s", name);
    snprintf(e->dtype, sizeof(e->dtype), "F32");
    e->ndims = nd; e->dims[0] = d0; e->dims[1] = d1;
    size_t n = (size_t)d0 * (nd > 1 ? (size_t)d1 : 1u);
    e->nbytes = n * sizeof(float);
    e->data = (uint8_t *)malloc(e->nbytes);
    float *p = (float *)e->data;
    for (size_t i = 0; i < n; i++) p[i] = fill;
}

static void add_fp8_entry(StEntry *arr, int *cnt, const char *prefix, uint64_t out_f, uint64_t in_f) {
    char nm[96];
    snprintf(nm, sizeof(nm), "%s.weight", prefix);
    StEntry *ew = &arr[(*cnt)++];
    snprintf(ew->name, sizeof(ew->name), "%s", nm);
    snprintf(ew->dtype, sizeof(ew->dtype), "F8_E4M3");
    ew->ndims = 2; ew->dims[0] = out_f; ew->dims[1] = in_f;
    ew->nbytes = (size_t)(out_f * in_f);
    ew->data = (uint8_t *)malloc(ew->nbytes);
    for (size_t i = 0; i < ew->nbytes; i++) ew->data[i] = tripi_i4_f32_to_fp8_e4m3fn(1.0f);

    snprintf(nm, sizeof(nm), "%s.weight_scale", prefix);
    add_f32_entry(arr, cnt, nm, 1, out_f, 1, 0.05f);
}

static void add_nf4_entry(StEntry *arr, int *cnt, const char *prefix, uint64_t out_f, uint64_t in_f) {
    char nm[96];
    size_t ne = (size_t)(out_f * in_f);
    snprintf(nm, sizeof(nm), "%s.weight", prefix);
    StEntry *ew = &arr[(*cnt)++];
    snprintf(ew->name, sizeof(ew->name), "%s", nm);
    snprintf(ew->dtype, sizeof(ew->dtype), "U8");
    ew->ndims = 2; ew->dims[0] = ne / 2; ew->dims[1] = 1;
    ew->nbytes = ne / 2;
    ew->data = (uint8_t *)malloc(ew->nbytes);
    /* High nibble 8 (+0.0796), low nibble 6 (-0.0910) */
    memset(ew->data, (int)((8u << 4) | 6u), ew->nbytes);

    snprintf(nm, sizeof(nm), "%s.weight.absmax", prefix);
    uint64_t nb = (uint64_t)((ne + 63u) / 64u);
    add_f32_entry(arr, cnt, nm, 1, nb, 1, 0.1f);
}

static void test_safetensors_fp8_nf4_loader(void) {
    TriPiIdeogram4Config cfg;
    tripi_i4_config_default(&cfg);
    cfg.emb_dim = 16;
    cfg.num_layers = 1;
    cfg.num_heads = 2;
    cfg.intermediate_size = 32;
    cfg.adaln_dim = 8;
    cfg.in_channels = 8;
    cfg.llm_features_dim = 16;
    cfg.mrope_section[0] = 2;
    cfg.mrope_section[1] = 1;
    cfg.mrope_section[2] = 1;

    StEntry entries[64];
    int n = 0;
    add_fp8_entry(entries, &n, "input_proj", 16, 8);
    add_f32_entry(entries, &n, "input_proj.bias", 1, 16, 1, 0.0f);
    add_f32_entry(entries, &n, "llm_cond_norm.weight", 1, 16, 1, 1.0f);
    add_nf4_entry(entries, &n, "llm_cond_proj", 16, 16);
    add_f32_entry(entries, &n, "llm_cond_proj.bias", 1, 16, 1, 0.0f);
    add_fp8_entry(entries, &n, "t_embedding.mlp_in", 16, 16);
    add_f32_entry(entries, &n, "t_embedding.mlp_in.bias", 1, 16, 1, 0.0f);
    add_fp8_entry(entries, &n, "t_embedding.mlp_out", 16, 16);
    add_f32_entry(entries, &n, "t_embedding.mlp_out.bias", 1, 16, 1, 0.0f);
    add_f32_entry(entries, &n, "adaln_proj.weight", 2, 8, 16, 0.02f);
    add_f32_entry(entries, &n, "adaln_proj.bias", 1, 8, 1, 0.0f);
    add_f32_entry(entries, &n, "embed_image_indicator.weight", 2, 2, 16, 0.01f);

    add_fp8_entry(entries, &n, "layers.0.attention.qkv", 48, 16);
    add_f32_entry(entries, &n, "layers.0.attention.norm_q.weight", 1, 8, 1, 1.0f);
    add_f32_entry(entries, &n, "layers.0.attention.norm_k.weight", 1, 8, 1, 1.0f);
    add_nf4_entry(entries, &n, "layers.0.attention.o", 16, 16);
    add_fp8_entry(entries, &n, "layers.0.feed_forward.w1", 32, 16);
    add_nf4_entry(entries, &n, "layers.0.feed_forward.w2", 16, 32);
    add_fp8_entry(entries, &n, "layers.0.feed_forward.w3", 32, 16);
    add_f32_entry(entries, &n, "layers.0.attention_norm1.weight", 1, 16, 1, 1.0f);
    add_f32_entry(entries, &n, "layers.0.attention_norm2.weight", 1, 16, 1, 1.0f);
    add_f32_entry(entries, &n, "layers.0.ffn_norm1.weight", 1, 16, 1, 1.0f);
    add_f32_entry(entries, &n, "layers.0.ffn_norm2.weight", 1, 16, 1, 1.0f);
    add_f32_entry(entries, &n, "layers.0.adaln_modulation.weight", 2, 64, 8, 0.01f);
    add_f32_entry(entries, &n, "layers.0.adaln_modulation.bias", 1, 64, 1, 0.0f);

    add_f32_entry(entries, &n, "final_layer.adaln_modulation.weight", 2, 16, 8, 0.01f);
    add_f32_entry(entries, &n, "final_layer.adaln_modulation.bias", 1, 16, 1, 0.0f);
    add_f32_entry(entries, &n, "final_layer.linear.weight", 2, 8, 16, 0.05f);
    add_f32_entry(entries, &n, "final_layer.linear.bias", 1, 8, 1, 0.0f);

    /* Serialize safetensors JSON header + binary payload */
    char hdr[16384];
    size_t hp = 0;
    hp += (size_t)snprintf(hdr + hp, sizeof(hdr) - hp, "{");
    size_t data_off = 0;
    for (int i = 0; i < n; i++) {
        StEntry *e = &entries[i];
        hp += (size_t)snprintf(hdr + hp, sizeof(hdr) - hp, "%s\"%s\":{\"dtype\":\"%s\",\"shape\":[",
                               i ? "," : "", e->name, e->dtype);
        for (int d = 0; d < e->ndims; d++) {
            hp += (size_t)snprintf(hdr + hp, sizeof(hdr) - hp, "%s%llu", d ? "," : "", (unsigned long long)e->dims[d]);
        }
        hp += (size_t)snprintf(hdr + hp, sizeof(hdr) - hp, "],\"data_offsets\":[%zu,%zu]}",
                               data_off, data_off + e->nbytes);
        data_off += e->nbytes;
    }
    hp += (size_t)snprintf(hdr + hp, sizeof(hdr) - hp, "}");

    const char *path = "/tmp/test_ideogram4_mixed_fp8_nf4.safetensors";
    FILE *fp = fopen(path, "wb");
    CHECK(fp != NULL, "open temp safetensors");
    uint64_t hdr_len = (uint64_t)hp;
    CHECK(fwrite(&hdr_len, 8, 1, fp) == 1, "write hdr len");
    CHECK(fwrite(hdr, 1, hp, fp) == hp, "write hdr json");
    for (int i = 0; i < n; i++) {
        CHECK(fwrite(entries[i].data, 1, entries[i].nbytes, fp) == entries[i].nbytes, "write tensor");
        free(entries[i].data);
    }
    fclose(fp);

    char err[256] = {0};
    TriPiIdeogram4Dit *dit = tripi_i4_dit_load(path, &cfg, 2, err, sizeof(err));
    remove(path);
    CHECK(dit != NULL, "load mixed FP8+NF4 safetensors DiT");

    int32_t pos[3 * 3] = { 0,0,0,  65536,65536,65536,  65536,65536,65537 };
    int32_t seg[3] = { 1, 1, 1 };
    int32_t ind[3] = { TRIPI_I4_INDICATOR_LLM, TRIPI_I4_INDICATOR_IMAGE, TRIPI_I4_INDICATOR_IMAGE };
    float llm[3 * 16] = { 0 };
    float x[3 * 8] = { 0 };
    float out[3 * 8] = { 0 };
    for (int i = 0; i < 16; i++) llm[i] = 0.25f;
    for (int i = 8; i < 24; i++) x[i] = 0.5f;

    CHECK(tripi_i4_dit_forward(dit, llm, x, 3, 0.5f, pos, seg, ind, out) == 0, "mixed FP8+NF4 DiT forward");
    for (int i = 0; i < 24; i++) CHECK(isfinite(out[i]), "mixed FP8+NF4 output finite");

    tripi_i4_dit_free(dit);
    printf("[PASS] test_safetensors_fp8_nf4_loader\n");
    g_pass++;
}

static void test_undersized_tensor_rejection(void) {
    TriPiIdeogram4Config cfg;
    tripi_i4_config_default(&cfg);
    cfg.emb_dim = 16;
    cfg.num_layers = 1;
    cfg.num_heads = 2;
    cfg.intermediate_size = 32;
    cfg.adaln_dim = 8;
    cfg.in_channels = 8;
    cfg.llm_features_dim = 16;
    cfg.mrope_section[0] = 2;
    cfg.mrope_section[1] = 1;
    cfg.mrope_section[2] = 1;

    /* Create a safetensors file whose input_proj.weight is undersized (only 4 bytes vs 16*8=128 bytes FP8) */
    const char *hdr = "{\"input_proj.weight\":{\"dtype\":\"F8_E4M3\",\"shape\":[2,2],\"data_offsets\":[0,4]}}";
    const char *path = "/tmp/test_ideogram4_undersized.safetensors";
    FILE *fp = fopen(path, "wb");
    CHECK(fp != NULL, "open temp undersized safetensors");
    uint64_t hdr_len = (uint64_t)strlen(hdr);
    uint8_t tiny[4] = {0, 0, 0, 0};
    CHECK(fwrite(&hdr_len, 8, 1, fp) == 1, "write hdr len");
    CHECK(fwrite(hdr, 1, (size_t)hdr_len, fp) == (size_t)hdr_len, "write hdr");
    CHECK(fwrite(tiny, 1, sizeof(tiny), fp) == sizeof(tiny), "write tiny payload");
    fclose(fp);

    char err[256] = {0};
    TriPiIdeogram4Dit *dit = tripi_i4_dit_load(path, &cfg, 1, err, sizeof(err));
    remove(path);
    CHECK(dit == NULL, "undersized FP8 tensor rejected cleanly");
    CHECK(strstr(err, "truncated") != NULL, "error message reports truncated tensor");

    /* P0-5: Reject ae_scale_factor != 8 in VAE creation */
    TriPiIdeogram4Config bad_scale = cfg;
    bad_scale.vae_ch = 4;
    bad_scale.ae_channels = 4;
    bad_scale.ae_scale_factor = 4;
    err[0] = '\0';
    CHECK(tripi_i4_vae_create_synthetic(&bad_scale, 1, 1, err, sizeof(err)) == NULL,
          "ae_scale_factor != 8 rejected cleanly");
    CHECK(strstr(err, "ae_scale_factor") != NULL, "error message reports ae_scale_factor");

    printf("[PASS] test_undersized_tensor_rejection\n");
    g_pass++;
}

static uint32_t i4_test_lcg(uint32_t *s) {
    *s = (*s) * 1664525u + 1013904223u;
    return (*s) >> 16;
}

static void st_add(StEntry *arr, int *cnt, const char *name, const char *dtype,
                   int nd, const uint64_t *dims, const void *src, size_t nbytes) {
    StEntry *e = &arr[(*cnt)++];
    snprintf(e->name, sizeof(e->name), "%s", name);
    snprintf(e->dtype, sizeof(e->dtype), "%s", dtype);
    e->ndims = nd;
    e->dims[0] = nd > 0 ? dims[0] : 0;
    e->dims[1] = nd > 1 ? dims[1] : 0;
    e->nbytes = nbytes;
    e->data = (uint8_t *)malloc(nbytes);
    memcpy(e->data, src, nbytes);
}

static void test_cross_component_geometry_and_split_qkv_parity(void) {
    /* 1. Cross-component latent geometry mismatch rejected in config_from_dir & pipeline_load */
    char dir[256];
    snprintf(dir, sizeof(dir), "/tmp/test_i4_geom_%d", (int)getpid());
    char d_tr[300], d_vae[300], p_tr[320], p_vae[320];
    snprintf(d_tr, sizeof(d_tr), "%s/transformer", dir);
    snprintf(d_vae, sizeof(d_vae), "%s/vae", dir);
    snprintf(p_tr, sizeof(p_tr), "%s/config.json", d_tr);
    snprintf(p_vae, sizeof(p_vae), "%s/config.json", d_vae);
    (void)mkdir(dir, 0755);
    (void)mkdir(d_tr, 0755);
    (void)mkdir(d_vae, 0755);

    FILE *f = fopen(p_tr, "wb");
    CHECK(f != NULL, "write transformer/config.json");
    fprintf(f, "{\"in_channels\":128,\"patch_size\":2}\n");
    fclose(f);
    f = fopen(p_vae, "wb");
    CHECK(f != NULL, "write mismatched vae/config.json");
    fprintf(f, "{\"latent_channels\":16,\"in_channels\":3}\n");
    fclose(f);

    TriPiIdeogram4Config bad_cfg;
    CHECK(tripi_i4_config_from_dir(dir, &bad_cfg) != 0,
          "P0: mismatched DiT in_channels=128 vs VAE latent_channels=16*2^2=64 must fail config_from_dir");
    char err[256] = {0};
    CHECK(tripi_i4_pipeline_load(dir, NULL, 1, err, sizeof(err)) == NULL,
          "P0: pipeline_load must reject mismatched merged config");
    CHECK(strstr(err, "latent channel mismatch") != NULL, "P0 mismatch error");

    TriPiIdeogram4Config caller_bad;
    tripi_i4_config_default(&caller_bad);
    caller_bad.in_channels = 64;
    caller_bad.ae_channels = 32;
    caller_bad.patch_size  = 2;
    err[0] = '\0';
    CHECK(tripi_i4_pipeline_load(dir, &caller_bad, 1, err, sizeof(err)) == NULL,
          "P0: pipeline_load must reject caller-supplied invalid latent geometry");
    CHECK(strstr(err, "latent channel mismatch") != NULL, "P0 caller mismatch error");

    remove(p_tr); remove(p_vae); rmdir(d_tr); rmdir(d_vae); rmdir(dir);

    /* 2. Fused vs Split QKV numerical equivalence on identical weights */
    TriPiIdeogram4Config cfg;
    tripi_i4_config_default(&cfg);
    cfg.emb_dim = 16; cfg.num_layers = 1; cfg.num_heads = 2;
    cfg.intermediate_size = 32; cfg.adaln_dim = 8;
    cfg.ae_channels = 2; cfg.patch_size = 2; cfg.in_channels = 8;
    cfg.llm_features_dim = 16;
    cfg.mrope_section[0] = 2; cfg.mrope_section[1] = 1; cfg.mrope_section[2] = 1;

    StEntry fused[40], split[48];
    int nf = 0, ns = 0;
    uint32_t seed = 0xCAFEBABEu;
    const char *common_lin[][2] = {
        { "input_proj", NULL }, { "llm_cond_proj", NULL }, { "t_embedding.mlp_in", NULL },
        { "t_embedding.mlp_out", NULL }, { "adaln_proj", NULL },
        { "final_layer.adaln_modulation", NULL }, { "final_layer.linear", NULL }
    };
    const int common_dims[][2] = {
        { 16, 8 }, { 16, 16 }, { 16, 16 }, { 16, 16 }, { 8, 16 }, { 16, 8 }, { 8, 16 }
    };
    const bool common_bias[] = { true, true, true, true, true, true, true };
    for (int i = 0; i < 7; i++) {
        int r = common_dims[i][0], c = common_dims[i][1];
        float *w = (float *)malloc((size_t)(r * c) * sizeof(float));
        for (int k = 0; k < r * c; k++) w[k] = (float)((int)(i4_test_lcg(&seed) % 100) - 50) * 0.01f;
        char nw[128]; snprintf(nw, sizeof(nw), "%s.weight", common_lin[i][0]);
        uint64_t d2[2] = { (uint64_t)r, (uint64_t)c };
        st_add(fused, &nf, nw, "F32", 2, d2, w, (size_t)(r * c) * sizeof(float));
        st_add(split, &ns, nw, "F32", 2, d2, w, (size_t)(r * c) * sizeof(float));
        free(w);
        if (common_bias[i]) {
            float *b = (float *)calloc((size_t)r, sizeof(float));
            char nb[128]; snprintf(nb, sizeof(nb), "%s.bias", common_lin[i][0]);
            uint64_t d1[1] = { (uint64_t)r };
            st_add(fused, &nf, nb, "F32", 1, d1, b, (size_t)r * sizeof(float));
            st_add(split, &ns, nb, "F32", 1, d1, b, (size_t)r * sizeof(float));
            free(b);
        }
    }
    /* Shared vectors */
    {
        float v16[16]; for (int i = 0; i < 16; i++) v16[i] = 1.0f;
        float e2[32];  for (int i = 0; i < 32; i++) e2[i] = 0.05f * (float)(i % 5);
        uint64_t d1[1] = { 16 }, d2[2] = { 2, 16 };
        st_add(fused, &nf, "llm_cond_norm.weight", "F32", 1, d1, v16, sizeof(v16));
        st_add(split, &ns, "llm_cond_norm.weight", "F32", 1, d1, v16, sizeof(v16));
        st_add(fused, &nf, "embed_image_indicator.weight", "F32", 2, d2, e2, sizeof(e2));
        st_add(split, &ns, "embed_image_indicator.weight", "F32", 2, d2, e2, sizeof(e2));

        const char *lnames[] = {
            "layers.0.attention_norm1.weight", "layers.0.attention_norm2.weight",
            "layers.0.ffn_norm1.weight", "layers.0.ffn_norm2.weight"
        };
        for (int i = 0; i < 4; i++) {
            st_add(fused, &nf, lnames[i], "F32", 1, d1, v16, sizeof(v16));
            st_add(split, &ns, lnames[i], "F32", 1, d1, v16, sizeof(v16));
        }
        uint64_t dhd[1] = { 8 };
        float v8[8]; for (int i = 0; i < 8; i++) v8[i] = 1.0f;
        st_add(fused, &nf, "layers.0.attention.norm_q.weight", "F32", 1, dhd, v8, sizeof(v8));
        st_add(fused, &nf, "layers.0.attention.norm_k.weight", "F32", 1, dhd, v8, sizeof(v8));
        st_add(split, &ns, "layers.0.attention.norm_q.weight", "F32", 1, dhd, v8, sizeof(v8));
        st_add(split, &ns, "layers.0.attention.norm_k.weight", "F32", 1, dhd, v8, sizeof(v8));
    }
    /* Identical QKV weights: fused [48, 16] vs split to_q/to_k/to_v [16, 16] each */
    {
        float qkv[48 * 16];
        for (int i = 0; i < 48 * 16; i++) qkv[i] = (float)((int)(i4_test_lcg(&seed) % 100) - 50) * 0.01f;
        uint64_t df[2] = { 48, 16 }, ds[2] = { 16, 16 };
        st_add(fused, &nf, "layers.0.attention.qkv.weight", "F32", 2, df, qkv, sizeof(qkv));
        st_add(split, &ns, "layers.0.attention.to_q.weight", "F32", 2, ds, qkv, 16 * 16 * sizeof(float));
        st_add(split, &ns, "layers.0.attention.to_k.weight", "F32", 2, ds, qkv + 16 * 16, 16 * 16 * sizeof(float));
        st_add(split, &ns, "layers.0.attention.to_v.weight", "F32", 2, ds, qkv + 32 * 16, 16 * 16 * sizeof(float));

        float o_w[16 * 16];
        for (int i = 0; i < 16 * 16; i++) o_w[i] = (float)((int)(i4_test_lcg(&seed) % 100) - 50) * 0.01f;
        st_add(fused, &nf, "layers.0.attention.o.weight", "F32", 2, ds, o_w, sizeof(o_w));
        st_add(split, &ns, "layers.0.attention.to_out.0.weight", "F32", 2, ds, o_w, sizeof(o_w));

        float ada[64 * 8], adab[64];
        for (int i = 0; i < 64 * 8; i++) ada[i] = (float)((int)(i4_test_lcg(&seed) % 100) - 50) * 0.01f;
        memset(adab, 0, sizeof(adab));
        uint64_t da[2] = { 64, 8 }, dab[1] = { 64 };
        st_add(fused, &nf, "layers.0.adaln_modulation.weight", "F32", 2, da, ada, sizeof(ada));
        st_add(fused, &nf, "layers.0.adaln_modulation.bias",   "F32", 1, dab, adab, sizeof(adab));
        st_add(split, &ns, "layers.0.adaln_modulation.weight", "F32", 2, da, ada, sizeof(ada));
        st_add(split, &ns, "layers.0.adaln_modulation.bias",   "F32", 1, dab, adab, sizeof(adab));

        float w1[32 * 16], w3[32 * 16], w2[16 * 32];
        for (int i = 0; i < 32 * 16; i++) {
            w1[i] = (float)((int)(i4_test_lcg(&seed) % 100) - 50) * 0.01f;
            w3[i] = (float)((int)(i4_test_lcg(&seed) % 100) - 50) * 0.01f;
            w2[i] = (float)((int)(i4_test_lcg(&seed) % 100) - 50) * 0.01f;
        }
        uint64_t d32[2] = { 32, 16 }, d16[2] = { 16, 32 };
        st_add(fused, &nf, "layers.0.feed_forward.w1.weight", "F32", 2, d32, w1, sizeof(w1));
        st_add(fused, &nf, "layers.0.feed_forward.w3.weight", "F32", 2, d32, w3, sizeof(w3));
        st_add(fused, &nf, "layers.0.feed_forward.w2.weight", "F32", 2, d16, w2, sizeof(w2));
        st_add(split, &ns, "layers.0.feed_forward.w1.weight", "F32", 2, d32, w1, sizeof(w1));
        st_add(split, &ns, "layers.0.feed_forward.w3.weight", "F32", 2, d32, w3, sizeof(w3));
        st_add(split, &ns, "layers.0.feed_forward.w2.weight", "F32", 2, d16, w2, sizeof(w2));
    }

    char pf[256], ps[256];
    snprintf(pf, sizeof(pf), "/tmp/test_i4_fused_%d.safetensors", (int)getpid());
    snprintf(ps, sizeof(ps), "/tmp/test_i4_split_%d.safetensors", (int)getpid());
    StEntry *arrs[2] = { fused, split };
    int cnts[2] = { nf, ns };
    const char *paths[2] = { pf, ps };
    for (int k = 0; k < 2; k++) {
        char hdr[16384];
        size_t hp = 0, doff = 0;
        hp += (size_t)snprintf(hdr + hp, sizeof(hdr) - hp, "{");
        for (int i = 0; i < cnts[k]; i++) {
            StEntry *e = &arrs[k][i];
            hp += (size_t)snprintf(hdr + hp, sizeof(hdr) - hp, "%s\"%s\":{\"dtype\":\"%s\",\"shape\":[",
                                   i ? "," : "", e->name, e->dtype);
            for (int d = 0; d < e->ndims; d++) {
                hp += (size_t)snprintf(hdr + hp, sizeof(hdr) - hp, "%s%llu", d ? "," : "", (unsigned long long)e->dims[d]);
            }
            hp += (size_t)snprintf(hdr + hp, sizeof(hdr) - hp, "],\"data_offsets\":[%zu,%zu]}", doff, doff + e->nbytes);
            doff += e->nbytes;
        }
        hp += (size_t)snprintf(hdr + hp, sizeof(hdr) - hp, "}");
        FILE *fp = fopen(paths[k], "wb");
        CHECK(fp != NULL, "open fused/split safetensors");
        uint64_t hl = (uint64_t)hp;
        CHECK(fwrite(&hl, 8, 1, fp) == 1 && fwrite(hdr, 1, hp, fp) == hp, "write hdr");
        for (int i = 0; i < cnts[k]; i++) {
            CHECK(fwrite(arrs[k][i].data, 1, arrs[k][i].nbytes, fp) == arrs[k][i].nbytes, "write data");
            free(arrs[k][i].data);
        }
        fclose(fp);
    }

    TriPiIdeogram4Dit *df = tripi_i4_dit_load(pf, &cfg, 2, err, sizeof(err));
    TriPiIdeogram4Dit *ds = tripi_i4_dit_load(ps, &cfg, 2, err, sizeof(err));
    remove(pf); remove(ps);
    CHECK(df != NULL && ds != NULL, "load fused and split QKV DiTs");

    int32_t pos[3 * 3] = { 0,0,0,  65536,65536,65536,  65536,65536,65537 };
    int32_t seg[3] = { 1, 1, 1 };
    int32_t ind[3] = { TRIPI_I4_INDICATOR_LLM, TRIPI_I4_INDICATOR_IMAGE, TRIPI_I4_INDICATOR_IMAGE };
    float llm[3 * 16] = { 0 }, x[3 * 8] = { 0 }, out_f[3 * 8] = { 0 }, out_s[3 * 8] = { 0 };
    for (int i = 0; i < 16; i++) llm[i] = 0.25f * (float)(i + 1) * 0.1f;
    for (int i = 8; i < 24; i++) x[i] = 0.5f * (float)(i % 7) * 0.1f;

    CHECK(tripi_i4_dit_forward(df, llm, x, 3, 0.4f, pos, seg, ind, out_f) == 0, "fused forward");
    CHECK(tripi_i4_dit_forward(ds, llm, x, 3, 0.4f, pos, seg, ind, out_s) == 0, "split forward");
    float max_diff = 0.0f;
    for (int i = 0; i < 24; i++) {
        CHECK(isfinite(out_f[i]) && isfinite(out_s[i]), "fused and split QKV outputs finite");
        float d = fabsf(out_f[i] - out_s[i]);
        if (d > max_diff) max_diff = d;
    }
    CHECK(max_diff < 1e-5f, "fused vs split QKV numerical parity");
    tripi_i4_dit_free(df);
    tripi_i4_dit_free(ds);

    printf("[PASS] test_cross_component_geometry_and_split_qkv_parity\n");
    g_pass++;
}

extern int tripi_i4_test_linear_forward_dtype(
    TriPiI4WeightDtype dtype,
    int M,
    int N,
    int K,
    int n_threads,
    uint64_t seed,
    const float *x,
    float *y
);

static double i4_test_cosine(const float *a, const float *b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; i++) {
        double va = (double)a[i];
        double vb = (double)b[i];
        dot += va * vb;
        na  += va * va;
        nb  += vb * vb;
    }
    if (na == 0.0 && nb == 0.0) return 1.0;
    if (na == 0.0 || nb == 0.0) return 0.0;
    return dot / (sqrt(na) * sqrt(nb));
}

static void test_linear_parity_all_dtypes(void) {
    const TriPiI4WeightDtype dtypes[7] = {
        TRIPI_I4_DTYPE_NF4,
        TRIPI_I4_DTYPE_FP8_E4M3,
        TRIPI_I4_DTYPE_BF16,
        TRIPI_I4_DTYPE_F16,
        TRIPI_I4_DTYPE_Q8_0,
        TRIPI_I4_DTYPE_Q4_0,
        TRIPI_I4_DTYPE_F32
    };
    const int Ms[5] = { 1, 3, 8, 17, 64 };
    const int shapes[2][2] = {
        { 67, 192 }, /* multi-block K + non-multiple-of-4 N */
        { 35, 131 }  /* odd K tail (non-multiple of 64/32/8) + non-multiple-of-4 N */
    };

    double min_cos = 1.0;
    for (int si = 0; si < 2; si++) {
        int N = shapes[si][0];
        int K = shapes[si][1];
        for (int mi = 0; mi < 5; mi++) {
            int M = Ms[mi];
            float *x     = (float *)malloc((size_t)M * (size_t)K * sizeof(float));
            float *y_opt = (float *)malloc((size_t)M * (size_t)N * sizeof(float));
            float *y_ref = (float *)malloc((size_t)M * (size_t)N * sizeof(float));
            CHECK(x && y_opt && y_ref, "alloc parity buffers");
            for (int i = 0; i < M * K; i++) {
                x[i] = sinf((float)(i * 17 + mi * 7 + si * 3) * 0.031f) * 1.25f;
            }
            for (int di = 0; di < 7; di++) {
                uint64_t seed = 0x1000ULL + (uint64_t)si * 100ULL + (uint64_t)di * 13ULL + (uint64_t)M;
                unsetenv("TRIPI_I4_FP32_REF");
                CHECK(tripi_i4_test_linear_forward_dtype(dtypes[di], M, N, K, 4, seed, x, y_opt) == 0,
                      "fast linear forward");
                setenv("TRIPI_I4_FP32_REF", "1", 1);
                CHECK(tripi_i4_test_linear_forward_dtype(dtypes[di], M, N, K, 1, seed, x, y_ref) == 0,
                      "ref linear forward");
                unsetenv("TRIPI_I4_FP32_REF");

                size_t total = (size_t)M * (size_t)N;
                for (size_t i = 0; i < total; i++) {
                    CHECK(isfinite(y_opt[i]) && isfinite(y_ref[i]), "linear output finite");
                }
                double c = i4_test_cosine(y_opt, y_ref, total);
                if (c < min_cos) min_cos = c;
                CHECK(c >= 0.9999, "linear fast vs FP32_REF cosine >= 0.9999");
            }
            free(x); free(y_opt); free(y_ref);
        }
    }
    printf("[PASS] test_linear_parity_all_dtypes (7 dtypes x 5 M x 2 shapes, min_cos=%.6f)\n", min_cos);
    g_pass++;
}

static void test_vae_decode_parity_ref(void) {
    TriPiIdeogram4Config cfg;
    tripi_i4_config_default(&cfg);
    cfg.ae_channels = 32;
    cfg.ae_scale_factor = 8;
    cfg.vae_ch = 8;
    cfg.vae_ch_mult[0] = 1;
    cfg.vae_ch_mult[1] = 1;
    cfg.vae_ch_mult[2] = 2;
    cfg.vae_ch_mult[3] = 2;
    cfg.vae_num_res_blocks = 1;
    cfg.vae_num_groups = 4;

    char err[256] = {0};
    TriPiIdeogram4Vae *vae_mt  = tripi_i4_vae_create_synthetic(&cfg, 777, 4, err, sizeof(err));
    TriPiIdeogram4Vae *vae_ref = tripi_i4_vae_create_synthetic(&cfg, 777, 1, err, sizeof(err));
    CHECK(vae_mt != NULL && vae_ref != NULL, "create synthetic VAEs for parity");

    /* 4x4 latent -> 32x32 RGB (exercises both fast interior and boundary 3x3 im2col + 1x1 + GN + attn) */
    const int lat_h = 4, lat_w = 4;
    const int out_h = lat_h * 8, out_w = lat_w * 8;
    size_t n_lat = (size_t)cfg.ae_channels * (size_t)lat_h * (size_t)lat_w;
    size_t n_rgb = (size_t)3 * (size_t)out_h * (size_t)out_w;

    float *lat     = (float *)malloc(n_lat * sizeof(float));
    float *rgb_opt = (float *)malloc(n_rgb * sizeof(float));
    float *rgb_ref = (float *)malloc(n_rgb * sizeof(float));
    CHECK(lat && rgb_opt && rgb_ref, "alloc vae parity buffers");
    for (size_t i = 0; i < n_lat; i++) {
        lat[i] = cosf((float)i * 0.11f) * 0.7f;
    }

    unsetenv("TRIPI_I4_FP32_REF");
    CHECK(tripi_i4_vae_decode(vae_mt, lat, lat_h, lat_w, rgb_opt, NULL, err, sizeof(err)) == 0,
          "threaded VAE decode");
    setenv("TRIPI_I4_FP32_REF", "1", 1);
    CHECK(tripi_i4_vae_decode(vae_ref, lat, lat_h, lat_w, rgb_ref, NULL, err, sizeof(err)) == 0,
          "FP32_REF VAE decode");
    unsetenv("TRIPI_I4_FP32_REF");

    for (size_t i = 0; i < n_rgb; i++) {
        CHECK(isfinite(rgb_opt[i]) && isfinite(rgb_ref[i]), "VAE RGB finite");
    }
    double c = i4_test_cosine(rgb_opt, rgb_ref, n_rgb);
    CHECK(c >= 0.9999, "VAE threaded im2col+GEMM vs FP32_REF cosine >= 0.9999");

    free(lat); free(rgb_opt); free(rgb_ref);
    tripi_i4_vae_free(vae_mt);
    tripi_i4_vae_free(vae_ref);
    printf("[PASS] test_vae_decode_parity_ref (32x32 RGB, cos=%.6f)\n", c);
    g_pass++;
}

typedef struct {
    const TriPiIdeogram4Config *cfg;
    uint64_t                    seed;
    int                         n_threads;
    int                         ok;
} StressArg;

static void *stress_worker_fn(void *p) {
    StressArg *a = (StressArg *)p;
    char err[256] = {0};
    for (int iter = 0; iter < 3; iter++) {
        TriPiIdeogram4Dit *cond = tripi_i4_dit_create_synthetic(a->cfg, a->seed + (uint64_t)iter, a->n_threads, err, sizeof(err));
        TriPiIdeogram4Vae *vae  = tripi_i4_vae_create_synthetic(a->cfg, a->seed + 50u + (uint64_t)iter, a->n_threads, err, sizeof(err));
        if (!cond || !vae) {
            tripi_i4_dit_free(cond);
            tripi_i4_vae_free(vae);
            a->ok = 0;
            return NULL;
        }
        TriPiIdeogram4 *pipe = tripi_i4_pipeline_create(a->cfg, cond, NULL, vae);
        if (!pipe) {
            tripi_i4_dit_free(cond);
            tripi_i4_vae_free(vae);
            a->ok = 0;
            return NULL;
        }
        float text_feat[2 * 52];
        for (int i = 0; i < 2 * 52; i++) text_feat[i] = 0.05f * sinf((float)(i + iter));
        TriPiIdeogram4GenConfig gcfg;
        tripi_i4_gen_config_preset(&gcfg, TRIPI_I4_PRESET_TURBO_12);
        gcfg.width = 16;
        gcfg.height = 16;
        gcfg.num_steps = 2;
        gcfg.guidance_schedule = NULL;
        gcfg.guidance_scale = 1.0f;
        gcfg.seed = a->seed + (uint64_t)iter;
        uint8_t *rgb = NULL;
        int w = 0, h = 0;
        int rc = tripi_i4_generate_from_features(pipe, text_feat, 2, &gcfg, &rgb, &w, &h, NULL, err, sizeof(err));
        free(rgb);
        tripi_i4_pipeline_free(pipe);
        if (rc != 0 || w != 16 || h != 16) {
            a->ok = 0;
            return NULL;
        }
    }
    a->ok = 1;
    return NULL;
}

static void test_multithread_pipeline_vae_stress(void) {
    TriPiIdeogram4Config cfg;
    tripi_i4_config_default(&cfg);
    cfg.emb_dim = 32;
    cfg.num_layers = 1;
    cfg.num_heads = 2;
    cfg.intermediate_size = 64;
    cfg.adaln_dim = 16;
    cfg.ae_channels = 32;
    cfg.patch_size = 2;
    cfg.in_channels = 128;
    cfg.ae_scale_factor = 8;
    cfg.qwen_hidden_size = 4;
    cfg.num_activation_layers = 13;
    cfg.llm_features_dim = 52;
    cfg.mrope_section[0] = 2;
    cfg.mrope_section[1] = 2;
    cfg.mrope_section[2] = 2;
    cfg.vae_ch = 8;
    cfg.vae_ch_mult[0] = 1;
    cfg.vae_ch_mult[1] = 1;
    cfg.vae_ch_mult[2] = 2;
    cfg.vae_ch_mult[3] = 2;
    cfg.vae_num_res_blocks = 1;
    cfg.vae_num_groups = 4;

    /* Run 3 concurrent client threads creating/running/destroying pipelines with nt = {1, 2, 4} */
    pthread_t th[3];
    StressArg args[3] = {
        { &cfg, 1001, 1, 0 },
        { &cfg, 2002, 2, 0 },
        { &cfg, 3003, 4, 0 }
    };
    for (int i = 0; i < 3; i++) {
        CHECK(pthread_create(&th[i], NULL, stress_worker_fn, &args[i]) == 0, "spawn stress worker");
    }
    for (int i = 0; i < 3; i++) {
        pthread_join(th[i], NULL);
        CHECK(args[i].ok == 1, "stress worker succeeded cleanly");
    }
    printf("[PASS] test_multithread_pipeline_vae_stress (3 concurrent workers x 3 iters, nt={1,2,4})\n");
    g_pass++;
}

int main(void) {
    test_fp8_and_nf4_dequant();
    test_qwen3_13layer_concat();
    test_mrope_3d_orthogonality();
    test_latent_patchify_roundtrip();
    test_transformer_block_and_segment_mask();
    test_scheduler_cfg_and_teacache();
    test_end_to_end_mini_pipeline_and_png();
    test_safetensors_fp8_nf4_loader();
    test_undersized_tensor_rejection();
    test_cross_component_geometry_and_split_qkv_parity();
    test_linear_parity_all_dtypes();
    test_vae_decode_parity_ref();
    test_multithread_pipeline_vae_stress();
    printf("\nAll %d Ideogram 4 unit tests PASSED.\n", g_pass);
    return 0;
}
