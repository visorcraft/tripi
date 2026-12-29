/*
 * test_nemotron_cascade3.c - Standalone host unit test suite for TriPi Nemotron-H MoE
 * (nvidia/Nemotron-Labs-Cascade-3-30B-A3B, general.architecture = nemotron_h_moe).
 *
 * Build & run:
 *   cc -std=c11 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined \
 *      -Icsrc tests/host/test_nemotron_cascade3.c csrc/tripi_nemotron_h.c \
 *      csrc/tripi_gguf.c csrc/tripi_hash.c -lm -lpthread -o /tmp/test_nemotron_cascade3
 *   /tmp/test_nemotron_cascade3
 */
#include "tripi_nemotron_h.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg) do { \
    if (cond) { g_pass++; } \
    else { \
        g_fail++; \
        fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); \
    } \
} while (0)

#define CHECK_NEAR(a, b, tol, msg) do { \
    double _da = (double)(a), _db = (double)(b), _diff = fabs(_da - _db); \
    if (_diff <= (tol)) { g_pass++; } \
    else { \
        g_fail++; \
        fprintf(stderr, "FAIL [%s:%d]: %s (got %.8f, expected %.8f, diff %.8g > %.8g)\n", \
                __FILE__, __LINE__, msg, _da, _db, _diff, (double)(tol)); \
    } \
} while (0)

/* ============================================================================
 * 1. Layer-Pattern Detection ('M', 'E', '*')
 * ============================================================================ */
static void test_layer_pattern_detection(void) {
    printf("[1] Testing layer-pattern detection (M, E, *)...\n");

    TriPiNemotronHConfig cfg;
    tripi_nh_config_cascade3_default(&cfg);

    CHECK(cfg.n_layers == 52, "Cascade-3 has 52 layers");
    CHECK(cfg.n_mamba_layers == 23, "Cascade-3 has 23 Mamba-2 layers");
    CHECK(cfg.n_moe_layers == 23, "Cascade-3 has 23 Sparse MoE layers");
    CHECK(cfg.n_attn_layers == 6, "Cascade-3 has 6 GQA Attention layers");
    CHECK(cfg.rope_dim == 0, "Cascade-3 default attention is pure NoPE (rope_dim == 0)");

    /* Verify exact GGUF arrays from Cha0tikdxv/Nemotron-Labs-Cascade-3-30B-A3B-Q4_K_M-GGUF */
    const int32_t gguf_ff[52] = {
        0, 1856, 0, 1856, 0, 0, 1856, 0, 1856, 0, 1856, 0, 0, 1856, 0, 1856,
        0, 1856, 0, 0, 1856, 0, 1856, 0, 1856, 0, 0, 1856, 0, 1856, 0, 1856,
        0, 0, 1856, 0, 1856, 0, 1856, 0, 1856, 0, 0, 1856, 0, 1856, 0, 1856,
        0, 1856, 0, 1856
    };
    const int32_t gguf_kv[52] = {
        0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0,
        0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0,
        0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0,
        0, 0, 0, 0
    };

    TriPiNemotronHLayerType detected[52];
    int rc = tripi_nh_detect_layer_types(gguf_ff, gguf_kv, 52, NULL, detected);
    CHECK(rc == 0, "GGUF array layer detection succeeds");

    int exact_match = 1;
    for (int i = 0; i < 52; i++) {
        if (detected[i] != cfg.layer_types[i]) exact_match = 0;
    }
    CHECK(exact_match, "GGUF array detection matches hybrid_override_pattern 100%");

    /* Check exact attention indices: 5, 12, 19, 26, 33, 42 */
    const int expected_attn[6] = { 5, 12, 19, 26, 33, 42 };
    int a_cnt = 0;
    for (int i = 0; i < 52; i++) {
        if (detected[i] == TRIPI_NH_LAYER_ATTN) {
            CHECK(a_cnt < 6 && i == expected_attn[a_cnt], "Attention layer at expected index");
            a_cnt++;
        }
    }
    CHECK(a_cnt == 6, "Found all 6 attention layers");

    /* Error handling */
    CHECK(tripi_nh_detect_layer_types(NULL, NULL, 4, "MEX*", detected) < 0, "Invalid char rejected");
    CHECK(tripi_nh_detect_layer_types(NULL, NULL, 0, NULL, detected) < 0, "Zero layers rejected");
}

/* ============================================================================
 * 2. Mamba-2 SSM Conv1D + Selective Scan + Grouped Gated RMSNorm
 * ============================================================================ */
static double ref_silu(double x) { return x / (1.0 + exp(-x)); }
static double ref_softplus(double x) { return x > 20.0 ? x : log1p(exp(x)); }

static void test_mamba2_ssm(void) {
    printf("[2] Testing Mamba-2 conv1d + selective scan + gated RMSNorm...\n");

    const int32_t d_conv = 4;
    const int32_t n_heads = 4;
    const int32_t head_dim = 8;
    const int32_t inner_size = n_heads * head_dim; /* 32 */
    const int32_t n_groups = 2;
    const int32_t state_size = 16;
    const int32_t conv_dim = inner_size + 2 * n_groups * state_size; /* 32 + 64 = 96 */
    const int32_t steps = 6;

    float conv_w[96 * 4];
    float conv_b[96];
    float dt_bias[4] = { -0.5f, -0.2f, 0.1f, -0.8f };
    float ssm_a[4]   = { -1.2f, -0.4f, -2.5f, -0.15f }; /* negative A = -exp(A_log) */
    float ssm_d[4]   = { 1.0f, 0.8f, 1.2f, 0.5f };
    float norm_w[32];

    for (int i = 0; i < conv_dim * d_conv; i++) conv_w[i] = sinf((float)(i + 1) * 0.17f) * 0.3f;
    for (int i = 0; i < conv_dim; i++)          conv_b[i] = cosf((float)(i + 1) * 0.11f) * 0.1f;
    for (int i = 0; i < inner_size; i++)        norm_w[i] = 1.0f + 0.05f * sinf((float)i);

    /* Kernel states */
    float conv_state[3 * 96];
    float ssm_state[4 * 8 * 16];
    memset(conv_state, 0, sizeof(conv_state));
    memset(ssm_state,  0, sizeof(ssm_state));

    /* Double-precision reference states */
    double ref_conv_hist[3][96];
    double ref_ssm[4][8][16];
    memset(ref_conv_hist, 0, sizeof(ref_conv_hist));
    memset(ref_ssm,       0, sizeof(ref_ssm));

    float first_run_last_out[32];

    for (int t = 0; t < steps; t++) {
        float xbc_in[96], z_in[32], dt_raw[4];
        for (int c = 0; c < conv_dim; c++) xbc_in[c] = sinf((float)(t * 31 + c) * 0.23f);
        for (int i = 0; i < inner_size; i++) z_in[i] = cosf((float)(t * 17 + i) * 0.19f);
        for (int h = 0; h < n_heads; h++) dt_raw[h]  = 0.3f * sinf((float)(t * 5 + h));

        /* Run C kernel */
        float xbc_out[96], y_out[32], y_norm[32];
        tripi_nh_mamba2_conv1d_step(xbc_out, conv_state, xbc_in, conv_w, conv_b, conv_dim, d_conv);
        tripi_nh_mamba2_ssm_step(
            y_out, ssm_state,
            xbc_out,
            xbc_out + inner_size,
            xbc_out + inner_size + n_groups * state_size,
            dt_raw, dt_bias, ssm_a, ssm_d,
            n_heads, head_dim, state_size, n_groups, 0.0f, 0.0f
        );
        tripi_nh_gated_rms_norm_grouped(y_norm, y_out, z_in, norm_w, inner_size, n_groups, 1e-5f);

        /* Run double-precision reference */
        double ref_xbc[96];
        for (int c = 0; c < conv_dim; c++) {
            double acc = conv_b[c];
            for (int k = 0; k < 3; k++) acc += ref_conv_hist[k][c] * conv_w[c * 4 + k];
            acc += xbc_in[c] * conv_w[c * 4 + 3];
            ref_xbc[c] = ref_silu(acc);
        }
        for (int k = 0; k < 2; k++) memcpy(ref_conv_hist[k], ref_conv_hist[k + 1], sizeof(ref_conv_hist[0]));
        for (int c = 0; c < conv_dim; c++) ref_conv_hist[2][c] = xbc_in[c];

        double ref_y[32];
        for (int h = 0; h < n_heads; h++) {
            int g = h / (n_heads / n_groups);
            double dt = ref_softplus(dt_raw[h] + dt_bias[h]);
            double dA = exp(dt * ssm_a[h]);
            for (int p = 0; p < head_dim; p++) {
                double xp = ref_xbc[h * head_dim + p];
                double acc = 0.0;
                for (int n = 0; n < state_size; n++) {
                    double b = ref_xbc[inner_size + g * state_size + n];
                    double c_val = ref_xbc[inner_size + n_groups * state_size + g * state_size + n];
                    ref_ssm[h][p][n] = dA * ref_ssm[h][p][n] + dt * b * xp;
                    acc += ref_ssm[h][p][n] * c_val;
                }
                ref_y[h * head_dim + p] = acc + ssm_d[h] * xp;
            }
        }

        double ref_yn[32];
        int gsize = inner_size / n_groups;
        for (int g = 0; g < n_groups; g++) {
            double ss = 0.0;
            for (int i = 0; i < gsize; i++) {
                double v = ref_y[g * gsize + i] * ref_silu(z_in[g * gsize + i]);
                ref_yn[g * gsize + i] = v;
                ss += v * v;
            }
            double inv = 1.0 / sqrt(ss / (double)gsize + 1e-5);
            for (int i = 0; i < gsize; i++) {
                ref_yn[g * gsize + i] *= inv * norm_w[g * gsize + i];
            }
        }

        double max_err = 0.0;
        for (int i = 0; i < inner_size; i++) {
            double e = fabs((double)y_norm[i] - ref_yn[i]);
            if (e > max_err) max_err = e;
        }
        CHECK_NEAR(max_err, 0.0, 1e-5, "Mamba-2 step matches double-precision reference");
        if (t == steps - 1) memcpy(first_run_last_out, y_norm, sizeof(first_run_last_out));
    }

    /* Reset state and verify reproducibility */
    memset(conv_state, 0, sizeof(conv_state));
    memset(ssm_state,  0, sizeof(ssm_state));
    float second_run_last_out[32];
    for (int t = 0; t < steps; t++) {
        float xbc_in[96], z_in[32], dt_raw[4], xbc_out[96], y_out[32];
        for (int c = 0; c < conv_dim; c++) xbc_in[c] = sinf((float)(t * 31 + c) * 0.23f);
        for (int i = 0; i < inner_size; i++) z_in[i] = cosf((float)(t * 17 + i) * 0.19f);
        for (int h = 0; h < n_heads; h++) dt_raw[h]  = 0.3f * sinf((float)(t * 5 + h));
        tripi_nh_mamba2_conv1d_step(xbc_out, conv_state, xbc_in, conv_w, conv_b, conv_dim, d_conv);
        tripi_nh_mamba2_ssm_step(
            y_out, ssm_state, xbc_out, xbc_out + inner_size,
            xbc_out + inner_size + n_groups * state_size,
            dt_raw, dt_bias, ssm_a, ssm_d,
            n_heads, head_dim, state_size, n_groups, 0.0f, 0.0f
        );
        tripi_nh_gated_rms_norm_grouped(second_run_last_out, y_out, z_in, norm_w, inner_size, n_groups, 1e-5f);
    }
    CHECK(memcmp(first_run_last_out, second_run_last_out, sizeof(first_run_last_out)) == 0,
          "Mamba-2 state reset produces bit-exact replay");
}

/* ============================================================================
 * 3. ReLU2 Sparse MoE Sigmoid Router + e_score_correction_bias
 * ============================================================================ */
static void test_relu2_moe_router(void) {
    printf("[3] Testing ReLU2 MoE sigmoid router + e_score_correction_bias...\n");

    float logits[128];
    float bias[128];
    for (int e = 0; e < 128; e++) {
        logits[e] = -2.0f + 0.01f * (float)e; /* highest logit is e=127 (-0.73) */
        bias[e]   = 0.0f;
    }
    /* Boost expert 3 via e_score_correction_bias so it wins top-1 selection
     * even though its unbiased sigmoid weight is smaller! */
    bias[3] = 5.0f;

    int32_t idx[6];
    float   w[6];
    tripi_nh_moe_route_sigmoid(logits, bias, 128, 6, true, 2.5f, idx, w);

    CHECK(idx[0] == 3, "e_score_correction_bias promotes expert 3 to top-1");
    CHECK(idx[1] == 127, "Second expert is highest logit (127)");

    /* Sum of normalized weights * routed_scaling_factor(2.5) must equal 2.5 */
    float sum_w = 0.0f;
    for (int k = 0; k < 6; k++) sum_w += w[k];
    CHECK_NEAR(sum_w, 2.5f, 1e-5, "norm_topk_prob + routed_scaling_factor=2.5 sums to 2.5");

    /* Unbiased weight check: w[0] (expert 3, logit=-1.97) must be LESS than w[1] (expert 127, logit=-0.73) */
    CHECK(w[0] < w[1], "Expert weights use unbiased sigmoid scores, not biased selection scores");

    /* ReLU2 activation test */
    float act[6] = { -3.0f, -0.001f, 0.0f, 0.5f, 2.0f, 3.5f };
    tripi_nh_relu2_inplace(act, 6);
    CHECK_NEAR(act[0], 0.0f,  1e-6, "relu2(-3.0) == 0");
    CHECK_NEAR(act[1], 0.0f,  1e-6, "relu2(-0.001) == 0");
    CHECK_NEAR(act[2], 0.0f,  1e-6, "relu2(0.0) == 0");
    CHECK_NEAR(act[3], 0.25f, 1e-6, "relu2(0.5) == 0.25");
    CHECK_NEAR(act[4], 4.0f,  1e-6, "relu2(2.0) == 4.0");
    CHECK_NEAR(act[5], 12.25f, 1e-6, "relu2(3.5) == 12.25");
}

/* ============================================================================
 * 4. Partial-RoPE GQA Attention (rope_dim = 84 < head_dim = 128)
 * ============================================================================ */
static void test_partial_rope_gqa(void) {
    printf("[4] Testing partial-RoPE (84/128) + GQA attention...\n");

    const int32_t n_heads = 4;
    const int32_t head_dim = 128;
    const int32_t rope_dim = 84;
    float vec[4 * 128];
    float orig[4 * 128];
    for (int i = 0; i < 4 * 128; i++) {
        vec[i] = orig[i] = sinf((float)(i + 1) * 0.13f);
    }

    /* pos = 0 must be identity */
    tripi_nh_apply_partial_rope(vec, n_heads, head_dim, rope_dim, 0, 10000.0f);
    double max_p0 = 0.0;
    for (int i = 0; i < 4 * 128; i++) {
        double d = fabs(vec[i] - orig[i]);
        if (d > max_p0) max_p0 = d;
    }
    CHECK_NEAR(max_p0, 0.0, 1e-6, "Partial RoPE at pos=0 is identity");

    /* pos = 17: [0..83] rotated, [84..127] bit-exact untouched, L2 norm preserved */
    tripi_nh_apply_partial_rope(vec, n_heads, head_dim, rope_dim, 17, 10000.0f);
    int tail_exact = 1;
    int head_changed = 0;
    for (int h = 0; h < n_heads; h++) {
        double n0 = 0.0, n1 = 0.0;
        for (int d = 0; d < head_dim; d++) {
            float o = orig[h * head_dim + d];
            float v = vec[h * head_dim + d];
            n0 += (double)o * o;
            n1 += (double)v * v;
            if (d >= rope_dim && o != v) tail_exact = 0;
            if (d < rope_dim && fabsf(o - v) > 1e-3f) head_changed = 1;
        }
        CHECK_NEAR(n1, n0, 1e-4, "Partial RoPE preserves head L2 norm");
    }
    CHECK(tail_exact, "Unrotated dimensions [rope_dim..head_dim) are bit-exact unchanged");
    CHECK(head_changed, "Rotated dimensions [0..rope_dim) changed at pos=17");

    /* GQA attention step check (4 Q heads, 2 KV heads, seq_len=3, head_dim=8) */
    float q[4 * 8], k[3 * 2 * 8], v[3 * 2 * 8], out[4 * 8];
    for (int i = 0; i < 4 * 8; i++)     q[i] = sinf((float)(i + 1) * 0.2f);
    for (int i = 0; i < 3 * 2 * 8; i++) k[i] = cosf((float)(i + 1) * 0.17f);
    for (int i = 0; i < 3 * 2 * 8; i++) v[i] = sinf((float)(i + 1) * 0.31f);

    tripi_nh_gqa_attn_step(out, q, k, v, 3, 4, 2, 8);
    /* Verify head 0 and head 1 both attend to kv_head 0 */
    double inv_sqrt_d = 1.0 / sqrt(8.0);
    for (int h = 0; h < 4; h++) {
        int kvh = h / 2;
        double sc[3], max_s = -1e30, sum_e = 0.0;
        for (int t = 0; t < 3; t++) {
            double dot = 0.0;
            for (int d = 0; d < 8; d++) dot += q[h * 8 + d] * k[(t * 2 + kvh) * 8 + d];
            sc[t] = dot * inv_sqrt_d;
            if (sc[t] > max_s) max_s = sc[t];
        }
        for (int t = 0; t < 3; t++) { sc[t] = exp(sc[t] - max_s); sum_e += sc[t]; }
        for (int d = 0; d < 8; d++) {
            double ref = 0.0;
            for (int t = 0; t < 3; t++) ref += (sc[t] / sum_e) * v[(t * 2 + kvh) * 8 + d];
            CHECK_NEAR(out[h * 8 + d], ref, 1e-5, "GQA attention step matches reference");
        }
    }
}

/* ============================================================================
 * 5. End-to-End Synthetic Mini nemotron_h_moe (Prefill/Decode/Checkpoint/KV/MT)
 * ============================================================================ */
static void make_mini_cfg(TriPiNemotronHConfig *cfg) {
    memset(cfg, 0, sizeof(*cfg));
    cfg->n_layers              = 8;
    cfg->hidden_size           = 32;
    cfg->vocab_size            = 64;
    cfg->max_context           = 128;
    cfg->rms_norm_eps          = 1e-5f;

    cfg->n_heads               = 4;
    cfg->n_kv_heads            = 2;
    cfg->head_dim              = 32; /* multiple of 32 for Q8_0 KV test */
    cfg->rope_dim              = 0;  /* pure NoPE (matches real Cascade-3) */
    cfg->rope_theta            = 10000.0f;

    cfg->ssm_conv_kernel       = 4;
    cfg->ssm_state_size        = 16;
    cfg->ssm_n_groups          = 2;
    cfg->ssm_inner_size        = 64;
    cfg->ssm_n_heads           = 8;
    cfg->ssm_head_dim          = 8;

    cfg->n_experts             = 8;
    cfg->n_experts_used        = 2;
    cfg->moe_ff_size           = 24;
    cfg->shared_ff_size        = 32;
    cfg->n_shared_experts      = 1;
    cfg->norm_topk_prob        = true;
    cfg->routed_scaling_factor = 2.5f;

    tripi_nh_detect_layer_types(NULL, NULL, 8, "MEM*EM*E", cfg->layer_types);
}

static void test_synthetic_end_to_end(void) {
    printf("[5] Testing end-to-end synthetic mini nemotron_h_moe (prefill vs decode, MT, Q8 KV, checkpoint)...\n");

    TriPiNemotronHConfig cfg;
    make_mini_cfg(&cfg);
    char err[256] = {0};

    TriPiNemotronHOpts opts_f32 = { .max_seq_len = 64, .n_threads = 1, .kv_type = TRIPI_NH_KV_F32, .chunk_size = 4 };
    TriPiNemotronH *m1 = tripi_nh_create_synthetic(&cfg, &opts_f32, 42, err, sizeof(err));
    CHECK(m1 != NULL, "Synthetic model (F32 KV, 1T) created");
    if (!m1) return;

    const int32_t prompt[7] = { 3, 17, 5, 41, 12, 8, 29 };
    float logits_prefill[64], logits_decode[64];
    int32_t argmax_prefill = -1, argmax_decode = -1;

    CHECK(tripi_nh_prefill(m1, prompt, 7, logits_prefill, &argmax_prefill) == 0, "Prefill succeeds");
    CHECK(tripi_nh_pos(m1) == 7, "Position after 7-token prefill == 7");

    tripi_nh_reset(m1);
    CHECK(tripi_nh_pos(m1) == 0, "Position after reset == 0");

    for (int t = 0; t < 7; t++) {
        int rc = tripi_nh_decode_step(m1, prompt[t], (t == 6) ? logits_decode : NULL, (t == 6) ? &argmax_decode : NULL);
        CHECK(rc == 0, "Decode step succeeds");
    }

    double max_diff = 0.0;
    for (int v = 0; v < 64; v++) {
        double d = fabs(logits_prefill[v] - logits_decode[v]);
        if (d > max_diff) max_diff = d;
    }
    CHECK_NEAR(max_diff, 0.0, 1e-5, "Prefill vs sequential M=1 decode logits match");
    CHECK(argmax_prefill == argmax_decode, "Prefill vs decode argmax match");

    /* Checkpoint save/restore test */
    tripi_nh_reset(m1);
    CHECK(tripi_nh_prefill(m1, prompt, 4, NULL, NULL) == 0, "Prefill 4 tokens before checkpoint");
    TriPiNemotronHState *ckpt = tripi_nh_state_save(m1);
    CHECK(ckpt != NULL, "State checkpoint saved");

    float logits_branch_a[64], logits_branch_b[64];
    for (int t = 4; t < 7; t++) {
        tripi_nh_decode_step(m1, prompt[t], (t == 6) ? logits_branch_a : NULL, NULL);
    }
    CHECK(tripi_nh_state_restore(m1, ckpt) == 0, "State checkpoint restored");
    CHECK(tripi_nh_pos(m1) == 4, "Position restored to 4");
    for (int t = 4; t < 7; t++) {
        tripi_nh_decode_step(m1, prompt[t], (t == 6) ? logits_branch_b : NULL, NULL);
    }
    CHECK(memcmp(logits_branch_a, logits_branch_b, sizeof(logits_branch_a)) == 0,
          "Checkpoint restore produces bit-exact continuation");
    tripi_nh_state_free(ckpt);

    /* Multi-threaded (4T) + Q8_0 KV parity check */
    TriPiNemotronHOpts opts_mt_q8 = { .max_seq_len = 64, .n_threads = 4, .kv_type = TRIPI_NH_KV_Q8_0, .chunk_size = 4 };
    TriPiNemotronH *m2 = tripi_nh_create_synthetic(&cfg, &opts_mt_q8, 42, err, sizeof(err));
    CHECK(m2 != NULL, "Synthetic model (Q8_0 KV, 4T) created");
    if (m2) {
        float logits_q8[64];
        int32_t argmax_q8 = -1;
        CHECK(tripi_nh_prefill(m2, prompt, 7, logits_q8, &argmax_q8) == 0, "MT + Q8_0 KV prefill succeeds");
        double q8_diff = 0.0;
        for (int v = 0; v < 64; v++) {
            double d = fabs(logits_q8[v] - logits_prefill[v]);
            if (d > q8_diff) q8_diff = d;
        }
        CHECK_NEAR(q8_diff, 0.0, 2e-2, "MT + Q8_0 KV logits stay close to F32 reference");
        CHECK(argmax_q8 == argmax_prefill, "MT + Q8_0 KV preserves exact argmax");

        TriPiNemotronHStats st;
        tripi_nh_stats(m2, &st);
        CHECK(st.tokens_prefilled == 7, "Stats tracked tokens_prefilled");
        CHECK(st.ssm_state_bytes > 0 && st.kv_cache_bytes > 0, "Stats report state/KV memory");
        tripi_nh_close(m2);
    }

    tripi_nh_close(m1);
}

/* ============================================================================
 * 6. Cascade-3 Chat Template & <think> / <tool_call> XML Parser
 * ============================================================================ */
static void test_chat_and_tool_parser(void) {
    printf("[6] Testing Cascade-3 chat template, <think>, and <tool_call> parser...\n");

    TriPiNhChatMsg msgs[2] = {
        { "system", "You are Cascade-3." },
        { "user",   "Check weather in Tokyo." }
    };
    char prompt[2048];
    int n = tripi_nh_format_chat(msgs, 2, "<function><name>get_weather</name></function>", true, true, prompt, sizeof(prompt));
    CHECK(n > 0, "Chat formatting succeeded");
    CHECK(strstr(prompt, "<|im_start|>system\nYou are Cascade-3.") != NULL, "System block formatted");
    CHECK(strstr(prompt, "<tools>\n<function><name>get_weather</name></function>\n</tools>") != NULL, "Tools XML injected");
    CHECK(strstr(prompt, "<|im_start|>assistant\n<think>\n") != NULL, "Thinking prompt suffix formatted");

    const char *raw_resp =
        "<think>\nThe user wants Tokyo weather. I should call get_weather.\n</think>\n"
        "Let me look that up for you.\n"
        "<tool_call>\n"
        "<function=get_weather>\n"
        "<parameter=city>\nTokyo\n</parameter>\n"
        "<parameter=unit>\ncelsius\n</parameter>\n"
        "</function>\n"
        "</tool_call>\n"
        "<tool_call>\n"
        "<function=get_time>\n"
        "<parameter=tz>\nAsia/Tokyo\n</parameter>\n"
        "</function>\n"
        "</tool_call>";

    TriPiNhParsedResponse parsed;
    CHECK(tripi_nh_parse_response(raw_resp, &parsed) == 0, "Parsed Cascade-3 response");
    CHECK(parsed.thinking != NULL && strcmp(parsed.thinking, "The user wants Tokyo weather. I should call get_weather.") == 0,
          "Extracted <think> content");
    CHECK(parsed.content != NULL && strcmp(parsed.content, "Let me look that up for you.") == 0,
          "Extracted visible content outside tags");
    CHECK(parsed.n_tool_calls == 2, "Parsed 2 tool calls");
    CHECK(strcmp(parsed.tool_calls[0].function_name, "get_weather") == 0, "Tool 0 function name");
    CHECK(parsed.tool_calls[0].n_params == 2, "Tool 0 has 2 params");
    CHECK(strcmp(parsed.tool_calls[0].params[0].name, "city") == 0 &&
          strcmp(parsed.tool_calls[0].params[0].value, "Tokyo") == 0, "Tool 0 param 0");
    CHECK(strcmp(parsed.tool_calls[0].params[1].name, "unit") == 0 &&
          strcmp(parsed.tool_calls[0].params[1].value, "celsius") == 0, "Tool 0 param 1");
    CHECK(strcmp(parsed.tool_calls[1].function_name, "get_time") == 0 &&
          parsed.tool_calls[1].n_params == 1 &&
          strcmp(parsed.tool_calls[1].params[0].value, "Asia/Tokyo") == 0, "Tool 1 parsed");
    CHECK(!parsed.has_unclosed_think && !parsed.has_unclosed_tool_call, "No unclosed tags");
    tripi_nh_parsed_response_free(&parsed);

    /* Unclosed <think> handling */
    CHECK(tripi_nh_parse_response("<think>\nStill reasoning...", &parsed) == 0, "Parsed unclosed think");
    CHECK(parsed.has_unclosed_think, "Detected unclosed <think>");
    CHECK(parsed.thinking && strcmp(parsed.thinking, "Still reasoning...") == 0, "Captured partial thinking");
    tripi_nh_parsed_response_free(&parsed);
}

static void write_u32_le(FILE *f, uint32_t v) { fwrite(&v, 4, 1, f); }
static void write_u64_le(FILE *f, uint64_t v) { fwrite(&v, 8, 1, f); }
static void write_str_gguf(FILE *f, const char *s) {
    uint64_t l = (uint64_t)strlen(s);
    write_u64_le(f, l);
    fwrite(s, 1, (size_t)l, f);
}

static void test_truncated_tensor_rejection(void) {
    printf("[7] Testing undersized/truncated GGUF tensor rejection...\n");
    const char *path = "/tmp/test_nh_undersized.gguf";
    FILE *f = fopen(path, "wb");
    CHECK(f != NULL, "create temp undersized GGUF");
    fwrite("GGUF", 1, 4, f);
    write_u32_le(f, 3);
    write_u64_le(f, 2); /* token_embd.weight + undersized output_norm.weight */
    write_u64_le(f, 7); /* KV entries */

    write_str_gguf(f, "general.architecture"); write_u32_le(f, TRIPI_GGUF_TYPE_STRING); write_str_gguf(f, "nemotron_h_moe");
    write_str_gguf(f, "nemotron_h_moe.block_count"); write_u32_le(f, TRIPI_GGUF_TYPE_UINT32); write_u32_le(f, 1);
    write_str_gguf(f, "nemotron_h_moe.embedding_length"); write_u32_le(f, TRIPI_GGUF_TYPE_UINT32); write_u32_le(f, 16);
    write_str_gguf(f, "nemotron_h_moe.vocab_size"); write_u32_le(f, TRIPI_GGUF_TYPE_UINT32); write_u32_le(f, 8);
    write_str_gguf(f, "nemotron_h_moe.attention.head_count"); write_u32_le(f, TRIPI_GGUF_TYPE_UINT32); write_u32_le(f, 2);
    write_str_gguf(f, "nemotron_h_moe.attention.head_count_kv"); write_u32_le(f, TRIPI_GGUF_TYPE_ARRAY); write_u32_le(f, TRIPI_GGUF_TYPE_UINT32); write_u64_le(f, 1); write_u32_le(f, 1);
    write_str_gguf(f, "nemotron_h_moe.attention.key_length"); write_u32_le(f, TRIPI_GGUF_TYPE_UINT32); write_u32_le(f, 8);

    /* Tensor 0: token_embd.weight [16, 8] F32 = 512 bytes */
    write_str_gguf(f, "token_embd.weight"); write_u32_le(f, 2); write_u64_le(f, 16); write_u64_le(f, 8); write_u32_le(f, 0); write_u64_le(f, 0);
    /* Tensor 1: output_norm.weight [4] F32 (UNDERSIZED: expected 16!) */
    write_str_gguf(f, "output_norm.weight"); write_u32_le(f, 1); write_u64_le(f, 4); write_u32_le(f, 0); write_u64_le(f, 512);

    long pos = ftell(f);
    while (pos % 32 != 0) { fputc(0, f); pos++; }
    uint8_t zeros[512 + 32];
    memset(zeros, 0, sizeof(zeros));
    fwrite(zeros, 1, sizeof(zeros), f);
    fclose(f);

    TriPiGguf *g = tripi_gguf_open(path);
    CHECK(g != NULL, "open undersized GGUF");
    char err[256] = {0};
    TriPiNemotronH *m = tripi_nh_open_gguf(g, NULL, err, sizeof(err));
    CHECK(m == NULL, "undersized output_norm.weight rejected cleanly");
    CHECK(strstr(err, "element count") != NULL, "error reports element count mismatch");
    tripi_gguf_close(g);
    remove(path);

    /* Also verify GGUF backing-file EOF bounds reject a truncated shard at open time! */
    const char *trunc_path = "/tmp/test_nh_eof_trunc.gguf";
    FILE *tf = fopen(trunc_path, "wb");
    CHECK(tf != NULL, "create temp EOF-truncated GGUF");
    fwrite("GGUF", 1, 4, tf);
    write_u32_le(tf, 3);
    write_u64_le(tf, 1); /* 1 tensor declaring 512 bytes */
    write_u64_le(tf, 1);
    write_str_gguf(tf, "general.architecture"); write_u32_le(tf, TRIPI_GGUF_TYPE_STRING); write_str_gguf(tf, "nemotron_h_moe");
    write_str_gguf(tf, "token_embd.weight"); write_u32_le(tf, 2); write_u64_le(tf, 16); write_u64_le(tf, 8); write_u32_le(tf, 0); write_u64_le(tf, 0);
    long tpos = ftell(tf);
    while (tpos % 32 != 0) { fputc(0, tf); tpos++; }
    /* Write only 64 bytes instead of 512! */
    uint8_t short_pay[64];
    memset(short_pay, 0, sizeof(short_pay));
    fwrite(short_pay, 1, sizeof(short_pay), tf);
    fclose(tf);

    TriPiGguf *tg = tripi_gguf_open(trunc_path);
    CHECK(tg == NULL, "GGUF open rejects tensor extending past shard EOF");
    remove(trunc_path);
}

static void test_kquant_matvec_parity(void) {
    printf("[8] Testing Cascade-3 K-quant SIMD/scalar row-dot parity...\n");
    const int32_t n = 512;
    uint8_t q4[2 * 144];
    uint8_t q5[2 * 176];
    uint8_t q6[2 * 210];
    float x[512];
    uint32_t rng = 0xC0FFEEu;
    for (int i = 0; i < n; i++) {
        rng = rng * 1664525u + 1013904223u;
        x[i] = ((int)(rng >> 8) % 2001 - 1000) / 250.0f;
    }
    for (size_t i = 0; i < sizeof(q4); i++) {
        rng = rng * 1664525u + 1013904223u;
        q4[i] = (uint8_t)(rng >> 24);
    }
    for (size_t i = 0; i < sizeof(q5); i++) {
        rng = rng * 1664525u + 1013904223u;
        q5[i] = (uint8_t)(rng >> 24);
    }
    for (size_t i = 0; i < sizeof(q6); i++) {
        rng = rng * 1664525u + 1013904223u;
        q6[i] = (uint8_t)(rng >> 24);
    }
    /* Keep fp16 scales finite and modest so the dots stay well-conditioned. */
    q4[0] = 0x00; q4[1] = 0x3C; q4[2] = 0x00; q4[3] = 0x38;
    q4[144] = 0x00; q4[145] = 0x3C; q4[146] = 0x00; q4[147] = 0x38;
    q5[0] = 0x00; q5[1] = 0x3C; q5[2] = 0x00; q5[3] = 0x38;
    q5[176] = 0x00; q5[177] = 0x3C; q5[178] = 0x00; q5[179] = 0x38;
    q6[208] = 0x00; q6[209] = 0x3C;
    q6[210 + 208] = 0x00; q6[210 + 209] = 0x3C;

    float y4 = tripi_nh_dot_kquant_row(q4, 12, x, n);
    float s4 = tripi_nh_dot_kquant_row_scalar(q4, 12, x, n);
    float y5 = tripi_nh_dot_kquant_row(q5, 13, x, n);
    float s5 = tripi_nh_dot_kquant_row_scalar(q5, 13, x, n);
    float y6 = tripi_nh_dot_kquant_row(q6, 14, x, n);
    float s6 = tripi_nh_dot_kquant_row_scalar(q6, 14, x, n);
    CHECK_NEAR(y4, s4, 1e-3 * (1.0 + fabs(s4)), "Q4_K SIMD/scalar parity");
    CHECK_NEAR(y5, s5, 1e-3 * (1.0 + fabs(s5)), "Q5_K SIMD/scalar parity");
    CHECK_NEAR(y6, s6, 1e-3 * (1.0 + fabs(s6)), "Q6_K SIMD/scalar parity");

    /* Quantized-activation (Q8_K / Q8_0) exact scalar-vs-SDOT parity + 4-row parity */
    float q4_qa = tripi_nh_dot_quant_act_row(q4, 12, x, n);
    float q4_qr = tripi_nh_dot_quant_act_row_scalar(q4, 12, x, n);
    float q5_qa = tripi_nh_dot_quant_act_row(q5, 13, x, n);
    float q5_qr = tripi_nh_dot_quant_act_row_scalar(q5, 13, x, n);
    float q6_qa = tripi_nh_dot_quant_act_row(q6, 14, x, n);
    float q6_qr = tripi_nh_dot_quant_act_row_scalar(q6, 14, x, n);
    CHECK_NEAR(q4_qa, q4_qr, 1e-3 * (1.0 + fabs(q4_qr)), "Q4_K quant-act 1-row tolerance agreement");
    CHECK_NEAR(q5_qa, q5_qr, 1e-3 * (1.0 + fabs(q5_qr)), "Q5_K quant-act 1-row tolerance agreement");
    CHECK_NEAR(q6_qa, q6_qr, 1e-3 * (1.0 + fabs(q6_qr)), "Q6_K quant-act 1-row tolerance agreement");

    /* Direct 4-row quantized-activation tests for Q4_K, Q5_K, Q6_K */
    uint8_t q4_4[4 * 2 * 144];
    uint8_t q5_4[4 * 2 * 176];
    uint8_t q6_4[4 * 2 * 210];
    for (size_t i = 0; i < sizeof(q4_4); i++) { rng = rng * 1664525u + 1013904223u; q4_4[i] = (uint8_t)(rng >> 24); }
    for (size_t i = 0; i < sizeof(q5_4); i++) { rng = rng * 1664525u + 1013904223u; q5_4[i] = (uint8_t)(rng >> 24); }
    for (size_t i = 0; i < sizeof(q6_4); i++) { rng = rng * 1664525u + 1013904223u; q6_4[i] = (uint8_t)(rng >> 24); }
    for (int r = 0; r < 4; r++) {
        for (int b = 0; b < 2; b++) {
            q4_4[(r * 2 + b) * 144 + 0] = 0x00; q4_4[(r * 2 + b) * 144 + 1] = 0x3C;
            q4_4[(r * 2 + b) * 144 + 2] = 0x00; q4_4[(r * 2 + b) * 144 + 3] = 0x38;
            q5_4[(r * 2 + b) * 176 + 0] = 0x00; q5_4[(r * 2 + b) * 176 + 1] = 0x3C;
            q5_4[(r * 2 + b) * 176 + 2] = 0x00; q5_4[(r * 2 + b) * 176 + 3] = 0x38;
            q6_4[(r * 2 + b) * 210 + 208] = 0x00; q6_4[(r * 2 + b) * 210 + 209] = 0x3C;
        }
    }
    float out4k[4], out5k[4], out6k[4];
    tripi_nh_dot_quant_act_4rows(q4_4, 2u * 144u, 12, x, n, out4k);
    tripi_nh_dot_quant_act_4rows(q5_4, 2u * 176u, 13, x, n, out5k);
    tripi_nh_dot_quant_act_4rows(q6_4, 2u * 210u, 14, x, n, out6k);
    for (int r = 0; r < 4; r++) {
        float r4k = tripi_nh_dot_quant_act_row_scalar(q4_4 + (size_t)r * 2u * 144u, 12, x, n);
        float r5k = tripi_nh_dot_quant_act_row_scalar(q5_4 + (size_t)r * 2u * 176u, 13, x, n);
        float r6k = tripi_nh_dot_quant_act_row_scalar(q6_4 + (size_t)r * 2u * 210u, 14, x, n);
        CHECK_NEAR(out4k[r], r4k, 1e-3 * (1.0 + fabs(r4k)), "Q4_K quant-act 4-row tolerance agreement");
        CHECK_NEAR(out5k[r], r5k, 1e-3 * (1.0 + fabs(r5k)), "Q5_K quant-act 4-row tolerance agreement");
        CHECK_NEAR(out6k[r], r6k, 1e-3 * (1.0 + fabs(r6k)), "Q6_K quant-act 4-row tolerance agreement");
    }

    /* Q5_0, Q4_0, Q8_0 quantized-activation 1-row & 4-row tests (including zero activation) */
    uint8_t q50[4 * 16 * 22];
    uint8_t q40[4 * 16 * 18];
    uint8_t q80[4 * 16 * 34];
    for (size_t i = 0; i < sizeof(q50); i++) { rng = rng * 1664525u + 1013904223u; q50[i] = (uint8_t)(rng >> 24); }
    for (size_t i = 0; i < sizeof(q40); i++) { rng = rng * 1664525u + 1013904223u; q40[i] = (uint8_t)(rng >> 24); }
    for (size_t i = 0; i < sizeof(q80); i++) { rng = rng * 1664525u + 1013904223u; q80[i] = (uint8_t)(rng >> 24); }
    for (int r = 0; r < 4; r++) {
        for (int b = 0; b < 16; b++) {
            q50[(r * 16 + b) * 22 + 0] = 0x00; q50[(r * 16 + b) * 22 + 1] = 0x3C;
            q40[(r * 16 + b) * 18 + 0] = 0x00; q40[(r * 16 + b) * 18 + 1] = 0x3C;
            q80[(r * 16 + b) * 34 + 0] = 0x00; q80[(r * 16 + b) * 34 + 1] = 0x3C;
        }
    }
    float out50[4], out40[4], out80[4];
    tripi_nh_dot_quant_act_4rows(q50, 16u * 22u, 6, x, n, out50);
    tripi_nh_dot_quant_act_4rows(q40, 16u * 18u, 2, x, n, out40);
    tripi_nh_dot_quant_act_4rows(q80, 16u * 34u, 8, x, n, out80);
    for (int r = 0; r < 4; r++) {
        float r50 = tripi_nh_dot_quant_act_row_scalar(q50 + (size_t)r * 16u * 22u, 6, x, n);
        float r40 = tripi_nh_dot_quant_act_row_scalar(q40 + (size_t)r * 16u * 18u, 2, x, n);
        float r80 = tripi_nh_dot_quant_act_row_scalar(q80 + (size_t)r * 16u * 34u, 8, x, n);
        CHECK_NEAR(out50[r], r50, 1e-3 * (1.0 + fabs(r50)), "Q5_0 quant-act 4-row parity");
        CHECK_NEAR(out40[r], r40, 1e-3 * (1.0 + fabs(r40)), "Q4_0 quant-act 4-row parity");
        CHECK_NEAR(out80[r], r80, 1e-3 * (1.0 + fabs(r80)), "Q8_0 quant-act 4-row parity");
    }

    float zvec[512];
    memset(zvec, 0, sizeof(zvec));
    CHECK_NEAR(tripi_nh_dot_quant_act_row(q4, 12, zvec, n), 0.0f, 1e-6, "Q4_K zero activation");
    CHECK_NEAR(tripi_nh_dot_quant_act_row(q50, 6, zvec, n), 0.0f, 1e-6, "Q5_0 zero activation");

    /* Verify tripi_nh_normalize_output + tripi_nh_head_slice matches full logits argmax */
    TriPiNemotronHConfig scfg;
    memset(&scfg, 0, sizeof(scfg));
    scfg.n_layers = 3;
    scfg.hidden_size = 64;
    scfg.vocab_size = 137; /* non-multiple-of-4 vocab to test tail rows */
    scfg.max_context = 64;
    scfg.rms_norm_eps = 1e-5f;
    scfg.n_heads = 4; scfg.n_kv_heads = 2; scfg.head_dim = 16; scfg.rope_dim = 0; scfg.rope_theta = 10000.0f;
    scfg.ssm_conv_kernel = 4; scfg.ssm_state_size = 8; scfg.ssm_n_groups = 2;
    scfg.ssm_inner_size = 64; scfg.ssm_n_heads = 4; scfg.ssm_head_dim = 16;
    scfg.n_experts = 4; scfg.n_experts_used = 2; scfg.moe_ff_size = 32;
    scfg.shared_ff_size = 32; scfg.n_shared_experts = 1; scfg.norm_topk_prob = true; scfg.routed_scaling_factor = 1.0f;
    scfg.layer_types[0] = TRIPI_NH_LAYER_MAMBA2;
    scfg.layer_types[1] = TRIPI_NH_LAYER_MOE;
    scfg.layer_types[2] = TRIPI_NH_LAYER_ATTN;
    scfg.n_mamba_layers = 1; scfg.n_moe_layers = 1; scfg.n_attn_layers = 1;
    TriPiNemotronHOpts sopts = { .max_seq_len = 64, .n_threads = 2, .kv_type = TRIPI_NH_KV_F32, .chunk_size = 16 };
    char serr[128] = {0};
    TriPiNemotronH *sm = tripi_nh_create_synthetic(&scfg, &sopts, 0x1234ULL, serr, sizeof(serr));
    CHECK(sm != NULL, "synthetic model for head_slice test");
    if (sm) {
        int32_t tok_full = -1;
        float logits[137], hnorm[64];
        CHECK(tripi_nh_decode_step(sm, 5, logits, &tok_full) == 0, "decode_step full logits");
        const float *lh = tripi_nh_last_hidden(sm);
        CHECK(lh != NULL && tripi_nh_normalize_output(sm, lh, hnorm) == 0, "normalize_output");
        float bv = 0.0f;
        int32_t bi = -1;
        CHECK(tripi_nh_head_slice(sm, hnorm, 0, scfg.vocab_size, &bv, &bi) == 0, "head_slice full vocab");
        CHECK(bi == tok_full, "head_slice argmax matches full logits argmax");
        /* Split-slice boundary merge: [0, 35) + [35, 137) must match full [0, 137) exactly */
        float bv0 = -3.4e38f, bv1 = -3.4e38f;
        int32_t bi0 = -1, bi1 = -1;
        CHECK(tripi_nh_head_slice(sm, hnorm, 0, 35, &bv0, &bi0) == 0, "head_slice lower split");
        CHECK(tripi_nh_head_slice(sm, hnorm, 35, scfg.vocab_size, &bv1, &bi1) == 0, "head_slice upper split");
        int32_t merged_id = (bv0 > bv1 || (bv0 == bv1 && bi0 < bi1)) ? bi0 : bi1;
        CHECK(merged_id == tok_full, "split head_slice merge matches full vocab argmax");
        tripi_nh_close(sm);
    }
}

static void test_gguf_nope_ignores_legacy_rope_dim(void) {
    printf("[9] Testing GGUF pure-NoPE enforcement (ignoring legacy rope.dimension_count=84)...\n");

    const char *path = "/tmp/test_nh_legacy_rope84.gguf";
    FILE *f = fopen(path, "wb");
    CHECK(f != NULL, "create temp legacy-rope84 GGUF");
    if (!f) return;
    fwrite("GGUF", 1, 4, f);
    write_u32_le(f, 3);
    write_u64_le(f, 0); /* 0 tensors: config-only probe */
    write_u64_le(f, 8); /* KV entries */

    write_str_gguf(f, "general.architecture"); write_u32_le(f, TRIPI_GGUF_TYPE_STRING); write_str_gguf(f, "nemotron_h_moe");
    write_str_gguf(f, "nemotron_h_moe.block_count"); write_u32_le(f, TRIPI_GGUF_TYPE_UINT32); write_u32_le(f, 1);
    write_str_gguf(f, "nemotron_h_moe.embedding_length"); write_u32_le(f, TRIPI_GGUF_TYPE_UINT32); write_u32_le(f, 16);
    write_str_gguf(f, "nemotron_h_moe.vocab_size"); write_u32_le(f, TRIPI_GGUF_TYPE_UINT32); write_u32_le(f, 8);
    write_str_gguf(f, "nemotron_h_moe.attention.head_count"); write_u32_le(f, TRIPI_GGUF_TYPE_UINT32); write_u32_le(f, 4);
    write_str_gguf(f, "nemotron_h_moe.attention.head_count_kv"); write_u32_le(f, TRIPI_GGUF_TYPE_ARRAY); write_u32_le(f, TRIPI_GGUF_TYPE_UINT32); write_u64_le(f, 1); write_u32_le(f, 2);
    write_str_gguf(f, "nemotron_h_moe.attention.key_length"); write_u32_le(f, TRIPI_GGUF_TYPE_UINT32); write_u32_le(f, 128);
    write_str_gguf(f, "nemotron_h_moe.rope.dimension_count"); write_u32_le(f, TRIPI_GGUF_TYPE_UINT32); write_u32_le(f, 84);
    fclose(f);

    TriPiGguf *g = tripi_gguf_open(path);
    CHECK(g != NULL, "open legacy-rope84 GGUF");
    if (g) {
        TriPiNemotronHConfig cfg;
        char err[256] = {0};
        CHECK(tripi_nh_config_from_gguf(g, &cfg, err, sizeof(err)) == 0,
              "tripi_nh_config_from_gguf succeeds with legacy rope.dimension_count=84");
        CHECK(cfg.rope_dim == 0,
              "tripi_nh_config_from_gguf ignores legacy rope.dimension_count=84 and enforces pure NoPE (rope_dim == 0)");
        tripi_gguf_close(g);
    }
    remove(path);

    /* Pure-NoPE attention-only synthetic model: repeating the exact same token at
     * pos=0..15 yields identical softmax weights over identical K/V and therefore
     * bit-stable logits across all positions (whereas spurious RoPE rotates Q/K). */
    TriPiNemotronHConfig ncfg;
    memset(&ncfg, 0, sizeof(ncfg));
    ncfg.n_layers = 1; ncfg.hidden_size = 32; ncfg.vocab_size = 32; ncfg.max_context = 64;
    ncfg.rms_norm_eps = 1e-5f;
    ncfg.n_heads = 4; ncfg.n_kv_heads = 2; ncfg.head_dim = 16;
    ncfg.rope_dim = 0; ncfg.rope_theta = 10000.0f;
    ncfg.ssm_conv_kernel = 4; ncfg.ssm_state_size = 8; ncfg.ssm_n_groups = 2;
    ncfg.ssm_inner_size = 32; ncfg.ssm_n_heads = 4; ncfg.ssm_head_dim = 8;
    ncfg.n_experts = 4; ncfg.n_experts_used = 2; ncfg.moe_ff_size = 16; ncfg.shared_ff_size = 16;
    ncfg.n_shared_experts = 1; ncfg.norm_topk_prob = true; ncfg.routed_scaling_factor = 1.0f;
    ncfg.layer_types[0] = TRIPI_NH_LAYER_ATTN;
    ncfg.n_attn_layers = 1;

    TriPiNemotronHOpts nopts = { .max_seq_len = 64, .n_threads = 1, .kv_type = TRIPI_NH_KV_F32, .chunk_size = 8 };
    char err[256] = {0};
    TriPiNemotronH *nm = tripi_nh_create_synthetic(&ncfg, &nopts, 0xA11CEULL, err, sizeof(err));
    CHECK(nm != NULL, "pure-NoPE single-attention synthetic model created");
    if (nm) {
        float l0[32], l15[32];
        CHECK(tripi_nh_decode_step(nm, 7, l0, NULL) == 0, "NoPE decode step pos=0");
        for (int p = 1; p < 15; p++) {
            CHECK(tripi_nh_decode_step(nm, 7, NULL, NULL) == 0, "NoPE decode step intermediate");
        }
        CHECK(tripi_nh_decode_step(nm, 7, l15, NULL) == 0, "NoPE decode step pos=15");
        double max_diff = 0.0;
        for (int i = 0; i < 32; i++) {
            double d = fabs((double)l0[i] - (double)l15[i]);
            if (d > max_diff) max_diff = d;
        }
        CHECK_NEAR(max_diff, 0.0, 1e-5, "Pure-NoPE repeated-token attention logits are position-invariant");
        tripi_nh_close(nm);
    }
}

int main(void) {
    printf("=== TriPi Nemotron-Labs-Cascade-3-30B-A3B Unit Tests ===\n");
    test_layer_pattern_detection();
    test_mamba2_ssm();
    test_relu2_moe_router();
    test_partial_rope_gqa();
    test_synthetic_end_to_end();
    test_chat_and_tool_parser();
    test_truncated_tensor_rejection();
    test_kquant_matvec_parity();
    test_gguf_nope_ignores_legacy_rope_dim();

    printf("\nResult: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
