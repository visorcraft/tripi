/*
 * test_quant.c - V4 runtime, quantization kernels, GQA, top-k, router, and BFMMLA tests.
 */
#define _GNU_SOURCE

#include <dlfcn.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "tripi_arm_bfmmla.h"
#include "tripi_cix.h"
#include "tripi_engine_c.h"
#include "tripi_flung.h"
#include "tripi_npu.h"
#include "tripi_paths.h"
#include "tripi_v4_families.h"
#include "tripi_v4.h"
#include "test_harness.h"

static TriPiRuntime *tq_create_rt(int nt, const int *cpus) {
    TriPiRuntimeConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.abi_version  = TRIPI_V4_ABI_VERSION;
    cfg.struct_size  = sizeof(cfg);
    cfg.worker_count = (uint32_t)(nt > 0 ? nt : 1);
    for (int i = 0; i < TRIPI_V4_MAX_THREADS; i++) {
        cfg.cpu_ids[i] = (cpus && i < nt) ? cpus[i] : -1;
    }
    TriPiRuntime *rt = NULL;
    if (tripi_runtime_create(&cfg, &rt) != TRIPI_OK) return NULL;
    return rt;
}

/* ============================================================================
 * 3. TriPi v4 Runtime Lifecycle, Quant, and Tree Validation Tests
 * ============================================================================ */
int test_v4_runtime(void) {
    EXPECT(tripi_v4_abi_version() == TRIPI_V4_ABI_VERSION, "v4 ABI version");

    TriPiRuntimeConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.abi_version  = TRIPI_V4_ABI_VERSION;
    cfg.struct_size  = sizeof(cfg);
    cfg.worker_count = 4;
    cfg.cpu_ids[0] = 9; cfg.cpu_ids[1] = 10; cfg.cpu_ids[2] = 11; cfg.cpu_ids[3] = 5;

    TriPiRuntime *rt = NULL;
    EXPECT(tripi_runtime_create(&cfg, &rt) == TRIPI_OK && rt != NULL, "v4 runtime create");
    TriPiRuntimeStats st;
    EXPECT(tripi_runtime_stats(rt, &st) == TRIPI_OK, "v4 runtime stats");
    EXPECT(st.worker_count == 4 && st.live_models == 0, "v4 initial stats");

    /* MXFP4 dequant & dot check (all-zero block = 0.0) */
    uint8_t mxfp4_zero[17];
    memset(mxfp4_zero, 0, sizeof(mxfp4_zero));
    mxfp4_zero[0] = 127; /* E8M0 scale = 1.0 */
    float dst32[32], x32[32];
    for (int i = 0; i < 32; i++) x32[i] = 1.0f;
    EXPECT(tripi_v4_mxfp4_dequant_row(mxfp4_zero, 32, dst32) == TRIPI_OK, "mxfp4 dequant");
    EXPECT(fabsf(tripi_v4_mxfp4_dot_f32(mxfp4_zero, x32, 32)) < 1e-6f, "mxfp4 dot zero");

    /* FP8 E4M3 dequant check (0x38 = 1.0) */
    uint8_t fp8[4] = { 0x38, 0xB8, 0x00, 0x40 }; /* 1.0, -1.0, 0.0, 2.0 */
    float fp8_out[4];
    EXPECT(tripi_v4_fp8_e4m3_dequant(fp8, 4, 1.0f, fp8_out) == TRIPI_OK, "fp8 e4m3 dequant");
    EXPECT(fabsf(fp8_out[0] - 1.0f) < 1e-5f && fabsf(fp8_out[1] + 1.0f) < 1e-5f && fabsf(fp8_out[3] - 2.0f) < 1e-5f,
           "fp8 e4m3 values");

    /* Tree verify validator check */
    TriPiVerifyTree tree;
    memset(&tree, 0, sizeof(tree));
    tree.count = 4;
    tree.parent[0] = -1; tree.parent[1] = 0; tree.parent[2] = 1; tree.parent[3] = 0;
    tree.depth[0]  = 0;  tree.depth[1]  = 1; tree.depth[2]  = 2; tree.depth[3]  = 1;
    tree.ancestor_mask[0] = 0x1;
    tree.ancestor_mask[1] = 0x3;
    tree.ancestor_mask[2] = 0x7;
    tree.ancestor_mask[3] = 0x9;
    EXPECT(tripi_v4_verify_tree_validate(&tree) == TRIPI_OK, "valid verify tree");
    tree.parent[1] = 2; /* cycle / non-topological -> must reject */
    EXPECT(tripi_v4_verify_tree_validate(&tree) != TRIPI_OK, "invalid verify tree rejected");

    tripi_runtime_destroy(rt);
    return 0;
}


int test_q3k_fast_slice_alignment(void) {
    /* F2: Verify Q3K_FAST head slice handles both 4-aligned and unaligned [r0, r1) subranges bit-identically to Q3_K */
    const int V = 64, K = 256;
    const size_t q3k_rb = 110u; /* 1 Q3_K block = 110 bytes for K=256 */
    uint8_t *w_q3k = (uint8_t *)calloc((size_t)V, q3k_rb);
    uint8_t *w_q3kf = (uint8_t *)calloc((size_t)(V / 4), 464u);
    float *h = (float *)calloc((size_t)K, sizeof(float));
    float *ref_logits = (float *)calloc((size_t)V, sizeof(float));
    float *fast_logits = (float *)calloc((size_t)V, sizeof(float));
    float *out_norm = (float *)calloc((size_t)K, sizeof(float));
    EXPECT(w_q3k && w_q3kf && h && ref_logits && fast_logits && out_norm, "q3kf test alloc");

    /* Deterministic synthetic Q3_K blocks with valid fp16 scales (0x3400..0x3C00) */
    uint32_t rng = 0x12345678u;
    for (int r = 0; r < V; r++) {
        uint8_t *blk = w_q3k + (size_t)r * q3k_rb;
        for (int i = 0; i < 108; i++) {
            rng = rng * 1664525u + 1013904223u;
            blk[i] = (uint8_t)(rng >> 24);
        }
        uint16_t d = (uint16_t)(0x3400u + ((uint16_t)(r & 7) << 7));
        memcpy(blk + 108, &d, 2);
    }
    for (int k = 0; k < K; k++) {
        h[k] = sinf((float)(k + 1) * 0.17f) * 0.5f;
        out_norm[k] = 1.0f;
    }
    tripi_v4_pack_q3k_to_q3kfast(w_q3k, V, K, w_q3kf);

    TriPiV4DenseLayer dummy_layer;
    memset(&dummy_layer, 0, sizeof(dummy_layer));
    TriPiV4DenseSpec sp;
    memset(&sp, 0, sizeof(sp));
    sp.nl = 1; sp.H = K; sp.NH = 4; sp.NKV = 4; sp.HD = 64; sp.FF = 256; sp.vocab = V; sp.tmax = 16;
    sp.eps = 1e-6f; sp.rope_theta = 10000.0f;
    sp.out_norm = out_norm;
    sp.output_w = w_q3k; sp.output_type = 11; /* GGML_TYPE_Q3_K */
    sp.layers = &dummy_layer;
    int cpu_ids[2] = { 0, 5 };
    TriPiRuntime *rt = tq_create_rt(2, cpu_ids);
    EXPECT(rt != NULL, "q3kf runtime create");
    TriPiV4Dense *d_raw = NULL;
    EXPECT(tripi_v4_dense_create(rt, &sp, &d_raw) == 0 && d_raw != NULL, "dense init raw Q3_K");
    tripi_v4_dense_logits(d_raw, h, ref_logits);
    tripi_v4_dense_destroy(d_raw);

    sp.output_w = w_q3kf; sp.output_type = TRIPI_V4_FMT_Q3K_FAST;
    TriPiV4Dense *d_fast = NULL;
    EXPECT(tripi_v4_dense_create(rt, &sp, &d_fast) == 0 && d_fast != NULL, "dense init packed Q3K_FAST");
    tripi_v4_dense_logits(d_fast, h, fast_logits);
    for (int r = 0; r < V; r++) {
        EXPECT(fabsf(ref_logits[r] - fast_logits[r]) < 1e-3f, "Q3K_FAST full logit parity");
    }

    const int slices[][2] = { {0, 64}, {1, 63}, {3, 17}, {5, 9}, {61, 64}, {2, 3}, {4, 15}, {19, 41} };
    for (size_t s = 0; s < sizeof(slices) / sizeof(slices[0]); s++) {
        int r0 = slices[s][0], r1 = slices[s][1];
        int ref_i = r0;
        float ref_v = ref_logits[r0];
        for (int r = r0 + 1; r < r1; r++) {
            if (ref_logits[r] > ref_v) { ref_v = ref_logits[r]; ref_i = r; }
        }
        float got_v = -1e30f;
        int32_t got_i = -1;
        tripi_v4_dense_head_slice(d_fast, h, r0, r1, &got_v, &got_i);
        EXPECT(got_i == ref_i, "Q3K_FAST unaligned slice argmax ID mismatch");
        EXPECT(fabsf(got_v - ref_v) < 1e-3f, "Q3K_FAST unaligned slice max value mismatch");
    }
    tripi_v4_dense_destroy(d_fast);
    tripi_runtime_destroy(rt);
    free(w_q3k); free(w_q3kf); free(h); free(ref_logits); free(fast_logits); free(out_norm);
    return 0;
}

int test_iq1m_fast_and_q2k_smmla(void) {
    /* Verify lossless 304B IQ1M_FAST (M=1, M=16 SMMLA, unaligned head slice) and Q2_K (M=1, M=16 USMMLA) parity */
    const int V = 64, K = 512, nb = K / 256, M_tok = 16;
    const size_t iq1m_rb = (size_t)nb * 56u;
    const size_t iq1mf_qb = (size_t)nb * 304u;
    const size_t q2k_rb = (size_t)nb * 84u;

    uint8_t *w_iq1m  = (uint8_t *)calloc((size_t)V, iq1m_rb);
    uint8_t *w_iq1mf = (uint8_t *)calloc((size_t)(V / 4), iq1mf_qb);
    uint8_t *w_q2k   = (uint8_t *)calloc((size_t)V, q2k_rb);
    float *h_all     = (float *)calloc((size_t)M_tok * (size_t)K, sizeof(float));
    float *ref_m1    = (float *)calloc((size_t)V, sizeof(float));
    float *got_m1    = (float *)calloc((size_t)V, sizeof(float));
    float *out_norm  = (float *)calloc((size_t)K, sizeof(float));
    EXPECT(w_iq1m && w_iq1mf && w_q2k && h_all && ref_m1 && got_m1 && out_norm, "iq1mf/q2k test alloc");

    uint32_t rng = 0x51A7BEEFu;
    for (int r = 0; r < V; r++) {
        for (int b = 0; b < nb; b++) {
            uint8_t *blk = w_iq1m + ((size_t)r * (size_t)nb + (size_t)b) * 56u;
            for (int i = 0; i < 56; i++) {
                rng = rng * 1664525u + 1013904223u;
                blk[i] = (uint8_t)(rng >> 24);
            }
            /* Set finite positive fp16 super-block scale d (0x3400..0x3C00) in upper nibbles of sc[0..3] */
            uint16_t hd = (uint16_t)(0x3400u + ((uint16_t)((r + b) & 7) << 7));
            uint16_t sc[4];
            memcpy(sc, blk + 48, 8);
            for (int g = 0; g < 4; g++) {
                sc[g] = (uint16_t)((sc[g] & 0x0FFFu) | (((hd >> (4 * g)) & 0xFu) << 12));
            }
            memcpy(blk + 48, sc, 8);

            uint8_t *q2 = w_q2k + ((size_t)r * (size_t)nb + (size_t)b) * 84u;
            for (int i = 0; i < 80; i++) {
                rng = rng * 1664525u + 1013904223u;
                q2[i] = (uint8_t)(rng >> 24);
            }
            uint16_t d2 = (uint16_t)(0x3400u + ((uint16_t)(r & 7) << 6));
            uint16_t dm2 = (uint16_t)(0x3200u + ((uint16_t)(b & 3) << 6));
            memcpy(q2 + 80, &d2, 2);
            memcpy(q2 + 82, &dm2, 2);
        }
    }
    for (int m = 0; m < M_tok; m++) {
        for (int k = 0; k < K; k++) {
            h_all[(size_t)m * (size_t)K + (size_t)k] = sinf((float)(k + 1 + m * 13) * 0.13f) * 0.5f;
        }
    }
    for (int k = 0; k < K; k++) out_norm[k] = 1.0f;

    tripi_v4_pack_iq1m_to_iq1mfast(w_iq1m, V, K, w_iq1mf);

    TriPiV4MoeLayer dummy_layer;
    memset(&dummy_layer, 0, sizeof(dummy_layer));
    TriPiV4MoeSpec sp;
    memset(&sp, 0, sizeof(sp));
    sp.nl = 1; sp.H = K; sp.NH = 4; sp.NKV = 4; sp.HD = 128; sp.FF = 512; sp.vocab = V; sp.tmax = 32;
    sp.NE = 0; sp.TOPK = 0; sp.eps = 1e-6f; sp.rope_theta = 10000.0f;
    sp.out_norm = out_norm;
    sp.layers = &dummy_layer;

    int cpu_ids[2] = { 0, 5 };
    TriPiRuntime *rt = tq_create_rt(2, cpu_ids);
    EXPECT(rt != NULL, "iq1mf runtime create");

    /* 1. IQ1_M raw vs 304B IQ1M_FAST: M=1 full logits + M=16 batch argmax + unaligned slices */
    sp.output_w = w_iq1m; sp.output_type = 29; /* GGML_TYPE_IQ1_M */
    TriPiV4Moe *moe = NULL;
    EXPECT(tripi_v4_moe_create(rt, &sp, &moe) == 0 && moe != NULL, "moe init raw IQ1_M");
    tripi_v4_moe_logits(moe, h_all, ref_m1);
    float ref_bv[16]; int32_t ref_bi[16];
    tripi_v4_moe_head_batch_slice(moe, h_all, M_tok, 0, V, ref_bv, ref_bi);
    tripi_v4_moe_destroy(moe);
    moe = NULL;

    sp.output_w = w_iq1mf; sp.output_type = TRIPI_V4_FMT_IQ1M_FAST;
    EXPECT(tripi_v4_moe_create(rt, &sp, &moe) == 0 && moe != NULL, "moe init packed IQ1M_FAST");
    tripi_v4_moe_logits(moe, h_all, got_m1);
    for (int r = 0; r < V; r++) {
        EXPECT(fabsf(ref_m1[r] - got_m1[r]) < 1e-5f, "IQ1M_FAST M=1 logit bit-exact parity");
    }
    float got_bv[16]; int32_t got_bi[16];
    tripi_v4_moe_head_batch_slice(moe, h_all, M_tok, 0, V, got_bv, got_bi);
    for (int m = 0; m < M_tok; m++) {
        EXPECT(got_bi[m] == ref_bi[m], "IQ1M_FAST M=16 SMMLA argmax ID parity");
        EXPECT(fabsf(got_bv[m] - ref_bv[m]) < 1e-4f, "IQ1M_FAST M=16 SMMLA argmax value parity");
    }
    const int slices[][2] = { {0, 64}, {1, 63}, {3, 29}, {17, 45}, {60, 64} };
    for (size_t s = 0; s < sizeof(slices) / sizeof(slices[0]); s++) {
        int r0 = slices[s][0], r1 = slices[s][1];
        int ri = r0; float rv = ref_m1[r0];
        for (int r = r0 + 1; r < r1; r++) if (ref_m1[r] > rv) { rv = ref_m1[r]; ri = r; }
        float gv = -1e30f; int32_t gi = -1;
        tripi_v4_moe_head_slice(moe, h_all, r0, r1, &gv, &gi);
        EXPECT(gi == ri, "IQ1M_FAST unaligned slice argmax ID");
        EXPECT(fabsf(gv - rv) < 1e-5f, "IQ1M_FAST unaligned slice max val");
    }
    tripi_v4_moe_destroy(moe);
    moe = NULL;

    /* 2. Q2_K: M=1 4-row vs M=16 USMMLA 2-row cross-check across all 16 tokens */
    sp.output_w = w_q2k; sp.output_type = 10; /* GGML_TYPE_Q2_K */
    EXPECT(tripi_v4_moe_create(rt, &sp, &moe) == 0 && moe != NULL, "moe init Q2_K");
    tripi_v4_moe_head_batch_slice(moe, h_all, M_tok, 0, V, got_bv, got_bi);
    for (int m = 0; m < M_tok; m++) {
        float sv = -1e30f; int32_t si = -1;
        tripi_v4_moe_head_slice(moe, h_all + (size_t)m * (size_t)K, 0, V, &sv, &si);
        EXPECT(got_bi[m] == si, "Q2_K M=16 USMMLA vs M=1 argmax ID parity");
        EXPECT(fabsf(got_bv[m] - sv) < 1e-3f, "Q2_K M=16 USMMLA vs M=1 max val parity");
    }
    tripi_v4_moe_destroy(moe);
    tripi_runtime_destroy(rt);

    free(w_iq1m); free(w_iq1mf); free(w_q2k); free(h_all); free(ref_m1); free(got_m1); free(out_norm);
    return 0;
}


static uint16_t f22_f32_to_f16(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    uint32_t sign = (u >> 16) & 0x8000u;
    int32_t exp = (int32_t)((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = (u >> 13) & 0x03FFu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | mant);
}

static float f22_f16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t u = (exp == 0) ? sign : (sign | ((exp + 127u - 15u) << 23) | (mant << 13));
    float f;
    memcpy(&f, &u, 4);
    return f;
}

int test_f22_gqa_m1_flashdecoding(void) {
    /* F22: Verify grouped M=1 GQA KV reuse + FlashDecoding splits (G=2/4/8, splits=1..4, SWA+sinks) */
    int cpus[8] = { 0, 1, 2, 3, 4, 5, 6, 7 };
    TriPiRuntime *rt = tq_create_rt(8, cpus);
    EXPECT(rt != NULL, "f22 runtime create");

    typedef struct {
        int NH, NKV, HD, pos0, swa, sinks;
    } F22Case;
    const F22Case cases[] = {
        { 16, 2, 256, 1024, 0,   0 }, /* gqa=8, >=512 -> G=8, splits=4 */
        { 32, 4, 128,  768, 0,   0 }, /* gqa=8, >=512 -> G=8, splits=2 */
        { 16, 2, 256,  256, 0,   0 }, /* gqa=8, <512  -> unsplit G=2/4 */
        { 12, 2, 128, 1024, 0,   0 }, /* gqa=6, >=512 -> G=2, splits=2 */
        { 16, 2, 128, 1024, 256, 4 }, /* 2-segment SWA + sinks */
    };

    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ci++) {
        const int NH = cases[ci].NH, NKV = cases[ci].NKV, HD = cases[ci].HD;
        const int pos0 = cases[ci].pos0, swa = cases[ci].swa, sinks = cases[ci].sinks;
        const int gqa = NH / NKV;
        const int n_kv = pos0 + 1;
        const float scale = 1.0f / sqrtf((float)HD);

        float *q = (float *)malloc((size_t)NH * (size_t)HD * sizeof(float));
        uint16_t *kc = (uint16_t *)malloc((size_t)n_kv * (size_t)NKV * (size_t)HD * sizeof(uint16_t));
        uint16_t *vc = (uint16_t *)malloc((size_t)n_kv * (size_t)NKV * (size_t)HD * sizeof(uint16_t));
        float *got = (float *)calloc((size_t)NH * (size_t)HD, sizeof(float));
        float *ref = (float *)calloc((size_t)NH * (size_t)HD, sizeof(float));
        float *scores = (float *)malloc((size_t)n_kv * sizeof(float));
        EXPECT(q && kc && vc && got && ref && scores, "f22 alloc");

        uint32_t rng = 0x9E3779B9u ^ (uint32_t)(ci * 2654435761u);
        for (int i = 0; i < NH * HD; i++) {
            rng = rng * 1664525u + 1013904223u;
            q[i] = ((float)((int32_t)(rng >> 16) - 32768) / 32768.0f) * 1.5f;
        }
        for (int i = 0; i < n_kv * NKV * HD; i++) {
            rng = rng * 1664525u + 1013904223u;
            float kf = ((float)((int32_t)(rng >> 16) - 32768) / 32768.0f) * 1.2f;
            rng = rng * 1664525u + 1013904223u;
            float vf = ((float)((int32_t)(rng >> 16) - 32768) / 32768.0f) * 1.2f;
            kc[i] = f22_f32_to_f16(kf);
            vc[i] = f22_f32_to_f16(vf);
        }

        EXPECT(tripi_v4_attn_f16_run(rt, q, kc, vc, got, NH, NKV, HD, 1, pos0, swa, scale, sinks, NH * HD) == 0,
               "f22 attn run");

        const int act_sinks = (swa > 0 && sinks > 0 && sinks < swa && n_kv > swa) ? sinks : 0;
        const int kstart = (swa > 0 && n_kv > swa) ? (n_kv - (swa - act_sinks)) : 0;
        float max_err = 0.0f;
        for (int h = 0; h < NH; h++) {
            int kvh = h / gqa;
            const float *qh = q + (size_t)h * (size_t)HD;
            float *rh = ref + (size_t)h * (size_t)HD;
            float mx = -1e30f;
            int cnt = 0;
            for (int p = 0; p < n_kv; p++) {
                if (swa > 0 && n_kv > swa && !(p < act_sinks || p >= kstart)) continue;
                const uint16_t *kh = kc + ((size_t)p * (size_t)NKV + (size_t)kvh) * (size_t)HD;
                double acc = 0.0;
                for (int d = 0; d < HD; d++) acc += (double)qh[d] * (double)f22_f16_to_f32(kh[d]);
                float s = (float)(acc * (double)scale);
                scores[cnt++] = s;
                if (s > mx) mx = s;
            }
            double lsum = 0.0;
            for (int i = 0; i < cnt; i++) {
                float e = expf(scores[i] - mx);
                scores[i] = e;
                lsum += (double)e;
            }
            int idx = 0;
            for (int p = 0; p < n_kv; p++) {
                if (swa > 0 && n_kv > swa && !(p < act_sinks || p >= kstart)) continue;
                float w = scores[idx++];
                const uint16_t *vh = vc + ((size_t)p * (size_t)NKV + (size_t)kvh) * (size_t)HD;
                for (int d = 0; d < HD; d++) rh[d] += w * f22_f16_to_f32(vh[d]);
            }
            float inv = (float)(1.0 / lsum);
            for (int d = 0; d < HD; d++) {
                rh[d] *= inv;
                float err = fabsf(got[(size_t)h * (size_t)HD + (size_t)d] - rh[d]);
                if (err > max_err) max_err = err;
            }
        }
        EXPECT(max_err < 1e-4f, "f22 case %zu max_err=%.3e exceeds 1e-4", ci, max_err);
        free(q); free(kc); free(vc); free(got); free(ref); free(scores);
    }
    tripi_runtime_destroy(rt);
    return 0;
}

typedef struct {
    int32_t id;
    float   val;
} W2RefCand;

static int w2_ref_worse(float va, int32_t ia, float vb, int32_t ib) {
    int na = isnan(va), nb = isnan(vb);
    if (na != nb) return na;
    if (na) return ia > ib;
    return (va < vb) || (va == vb && ia > ib);
}

static int w2_ref_cmp_desc(const void *pa, const void *pb) {
    const W2RefCand *a = (const W2RefCand *)pa;
    const W2RefCand *b = (const W2RefCand *)pb;
    if (w2_ref_worse(a->val, a->id, b->val, b->id)) return 1;
    if (w2_ref_worse(b->val, b->id, a->val, a->id)) return -1;
    return 0;
}

static uint64_t w2_ref_splitmix64(uint64_t *st) {
    uint64_t z = (*st += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

/* Independent brute-force reference ranker + sampler for W2 parity verification */
static int w2_ref_rank_topk(const float *logits, int V, int k, float rp,
                            const int32_t *hist, int n_hist,
                            int32_t *out_ids, float *out_vals) {
    W2RefCand *all = (W2RefCand *)malloc((size_t)V * sizeof(W2RefCand));
    if (!all) return -1;
    int look = (hist && n_hist > 0) ? ((n_hist > 64) ? 64 : n_hist) : 0;
    for (int i = 0; i < V; i++) {
        float v = logits[i];
        if (rp > 1.0001f && look > 0) {
            for (int r = n_hist - look; r < n_hist; r++) {
                if (hist[r] == i) {
                    v = (v > 0.0f) ? (v / rp) : (v * rp);
                    break;
                }
            }
        }
        all[i].id = i;
        all[i].val = v;
    }
    qsort(all, (size_t)V, sizeof(W2RefCand), w2_ref_cmp_desc);
    int got = (k < V) ? k : V;
    for (int i = 0; i < got; i++) {
        out_ids[i]  = all[i].id;
        out_vals[i] = all[i].val;
    }
    free(all);
    return got;
}

static int32_t w2_ref_sample_topk(const int32_t *ids, const float *vals, int n,
                                  float temp, float top_p, uint64_t *rng) {
    if (temp <= 1e-6f || n == 1) {
        if (temp > 1e-6f) (void)w2_ref_splitmix64(rng);
        return ids[0];
    }
    if (!isfinite(vals[0])) {
        (void)w2_ref_splitmix64(rng);
        return ids[0];
    }
    float inv_t = 1.0f / temp;
    float probs[256];
    double sum = 0.0;
    for (int i = 0; i < n; i++) {
        float e = isnan(vals[i]) ? 0.0f : expf((vals[i] - vals[0]) * inv_t);
        if (!isfinite(e)) e = 0.0f;
        probs[i] = e;
        sum += (double)e;
    }
    if (!(sum > 0.0) || !isfinite(sum)) {
        (void)w2_ref_splitmix64(rng);
        return ids[0];
    }
    float inv_s = (float)(1.0 / sum);
    for (int i = 0; i < n; i++) probs[i] *= inv_s;
    int cut = n;
    if (top_p > 0.0f && top_p < 1.0f) {
        double acc = 0.0;
        for (int i = 0; i < n; i++) {
            acc += (double)probs[i];
            if (acc >= (double)top_p) { cut = i + 1; break; }
        }
    }
    double csum = 0.0;
    for (int i = 0; i < cut; i++) csum += (double)probs[i];
    double u = ((double)(w2_ref_splitmix64(rng) >> 11) * (1.0 / 9007199254740992.0)) * csum;
    double acc = 0.0;
    for (int i = 0; i < cut; i++) {
        acc += (double)probs[i];
        if (u <= acc) return ids[i];
    }
    return ids[cut - 1];
}

typedef struct {
    TriPiRuntime *rt;
    int           pin_cpu;
    cpu_set_t     before;
    cpu_set_t     after;
    int           rc_get0;
    int           rc_get1;
} W2AffProbe;

static void *w2_other_thread_restore_fn(void *arg) {
    W2AffProbe *pr = (W2AffProbe *)arg;
    CPU_ZERO(&pr->before);
    CPU_ZERO(&pr->after);
    /* Pin helper thread to pin_cpu so it differs from multi-CPU orig_cpus, then call restore */
    cpu_set_t pin0;
    CPU_ZERO(&pin0);
    CPU_SET(pr->pin_cpu, &pin0);
    (void)pthread_setaffinity_np(pthread_self(), sizeof(pin0), &pin0);
    pr->rc_get0 = pthread_getaffinity_np(pthread_self(), sizeof(pr->before), &pr->before);
    tripi_runtime_restore_caller_affinity(pr->rt);
    pr->rc_get1 = pthread_getaffinity_np(pthread_self(), sizeof(pr->after), &pr->after);
    return NULL;
}

/* Phase 9 W2: fused Q8_0 x FP32 top-k selection parity vs independent brute-force + full F1 logits */
int test_w2_fused_topk_parity(void) {
    const char *env_lib = getenv("TRIPI_TEST_CIX_LIB");
    void *dl = NULL;
    if (env_lib && env_lib[0]) {
        dl = dlopen(env_lib, RTLD_LAZY | RTLD_LOCAL | RTLD_NODELETE);
        EXPECT(dl != NULL, "W2 dlopen TRIPI_TEST_CIX_LIB=%s (%s)", env_lib, dlerror());
    } else {
        dl = tripi_dlopen_lib(NULL, "libtripi_cix.so", RTLD_LAZY | RTLD_LOCAL | RTLD_NODELETE);
        EXPECT(dl != NULL, "W2 dlopen libtripi_cix.so (%s)", dlerror());
    }

    typedef int  (*cix_init_fn)(int, const int *);
    typedef void (*cix_shut_fn)(void);
    typedef void (*cix_logits_fn)(const uint8_t *, const float *, int, int, float *);
    typedef int  (*cix_topk_fn)(const uint8_t *, const float *, int, int, int, float,
                                const int32_t *, int, int32_t *, float *);
    cix_init_fn   fn_init   = (cix_init_fn)dlsym(dl, "tripi_init_pool");
    cix_shut_fn   fn_shut   = (cix_shut_fn)dlsym(dl, "tripi_shutdown");
    cix_logits_fn fn_logits = (cix_logits_fn)dlsym(dl, "tripi_q8_0_fp32_logits");
    cix_topk_fn   fn_topk   = (cix_topk_fn)dlsym(dl, "tripi_q8_0_fp32_topk");
    EXPECT(fn_init && fn_shut && fn_logits && fn_topk, "W2 resolve libtripi_cix symbols");

    const int V = 4099; /* Deliberately non-multiple of 4 & worker count */
    const int H = 64;
    const int nb = H / 32;
    const size_t row_bytes = (size_t)nb * 34u;
    uint8_t *emb = (uint8_t *)calloc((size_t)V, row_bytes);
    float *hn    = (float *)calloc((size_t)H, sizeof(float));
    float *full  = (float *)calloc((size_t)V, sizeof(float));
    EXPECT(emb && hn && full, "W2 alloc");

    for (int i = 0; i < H; i++) hn[i] = (float)(((i * 7) % 13) - 6) * 0.125f;
    uint16_t one_h  = 0x3c00u; /* fp16 +1.0 */
    uint16_t sml_h  = 0x2e66u; /* fp16 ~0.1 */
    uint16_t qnan_h = 0x7e00u; /* fp16 qNaN */
    uint16_t pinf_h = 0x7c00u; /* fp16 +Inf */
    uint16_t ninf_h = 0xfc00u; /* fp16 -Inf */

    /* Invalid top_k values (0 and 257) must reject cleanly */
    int32_t bad_ids[4]; float bad_vals[4];
    EXPECT(fn_topk(emb, hn, V, H, 0, 1.0f, NULL, 0, bad_ids, bad_vals) < 0, "W2 reject k=0");
    EXPECT(fn_topk(emb, hn, V, H, 257, 1.0f, NULL, 0, bad_ids, bad_vals) < 0, "W2 reject k=257");

    /* History > 64 entries with duplicates, negative IDs, and >= V OOB IDs inside the last-64 window */
    int32_t hist[80];
    for (int i = 0; i < 80; i++) hist[i] = (i < 16) ? (10 + i) : ((i * 37) % V);
    hist[20] = -5;
    hist[21] = V + 10;
    hist[50] = -1;
    hist[51] = V;
    hist[78] = 5;
    hist[79] = 5; /* duplicate */

    const int ks[3] = { 1, 40, 256 };
    const float rps[2] = { 1.0f, 1.25f };
    const float temps[2] = { 0.0f, 0.7f };

    /* 1. Full parity vs independent brute-force reference + tripi_engine_sample across ST/MT & 3 distributions */
    for (int mt = 0; mt < 2; mt++) {
        if (mt == 1) EXPECT(fn_init(4, NULL) == 0, "W2 init 4-worker pool");
        for (int dist = 0; dist < 3; dist++) {
            for (int v = 0; v < V; v++) {
                uint8_t *row = emb + (size_t)v * row_bytes;
                for (int b = 0; b < nb; b++) {
                    uint8_t *blk = row + (size_t)b * 34u;
                    uint16_t sc = (dist == 1) ? sml_h : one_h;
                    memcpy(blk, &sc, 2);
                    int8_t *qs = (int8_t *)(blk + 2);
                    if (dist == 0) {
                        int8_t base = (v == 5 || v == 1337 || v == 3999) ? 90 : (int8_t)(((v * 17 + b * 31) % 61) - 30);
                        for (int j = 0; j < 32; j++) qs[j] = (int8_t)((base + ((j * 5 + v) % 7) - 3));
                    } else if (dist == 1) {
                        for (int j = 0; j < 32; j++) qs[j] = 12;
                    } else {
                        int8_t lvl = (int8_t)((v % 6) * 15 - 30);
                        for (int j = 0; j < 32; j++) qs[j] = lvl;
                    }
                }
            }
            fn_logits(emb, hn, V, H, full);

            for (int ki = 0; ki < 3; ki++) {
                int k = ks[ki];
                for (int ri = 0; ri < 2; ri++) {
                    float rp = rps[ri];
                    int32_t tids[256], ref_ids[256];
                    float   tvals[256], ref_vals[256];
                    int got = fn_topk(emb, hn, V, H, k, rp, hist, 80, tids, tvals);
                    int rgot = w2_ref_rank_topk(full, V, k, rp, hist, 80, ref_ids, ref_vals);
                    EXPECT(got == k && rgot == k, "W2 got=%d rgot=%d k=%d", got, rgot, k);
                    for (int j = 0; j < got; j++) {
                        EXPECT(tids[j] == ref_ids[j] &&
                               memcmp(&tvals[j], &ref_vals[j], sizeof(float)) == 0,
                               "W2 candidate bit mismatch mt=%d dist=%d k=%d rp=%.2f j=%d (id %d vs %d, val %.6g vs %.6g)",
                               mt, dist, k, rp, j, tids[j], ref_ids[j], tvals[j], ref_vals[j]);
                    }
                    for (int ti = 0; ti < 2; ti++) {
                        TriPiGenParams gp;
                        tripi_gen_params_default(&gp);
                        gp.temperature = temps[ti];
                        gp.top_k = k;
                        gp.top_p = 0.92f;
                        gp.repeat_penalty = rp;
                        for (uint64_t seed = 101; seed <= 105; seed++) {
                            uint64_t r_ref = seed, r_full = seed, r_fused = seed;
                            int32_t tok_ref   = w2_ref_sample_topk(ref_ids, ref_vals, rgot, gp.temperature, gp.top_p, &r_ref);
                            int32_t tok_full  = tripi_engine_sample(full, V, &gp, &r_full, hist, 80);
                            int32_t tok_fused = tripi_engine_sample_topk(tids, tvals, got, V, &gp, &r_fused);
                            EXPECT(tok_full == tok_ref && tok_fused == tok_ref &&
                                   r_full == r_ref && r_fused == r_ref,
                                   "W2 parity mismatch mt=%d dist=%d k=%d rp=%.2f T=%.1f seed=%llu (ref=%d full=%d fused=%d)",
                                   mt, dist, k, rp, temps[ti], (unsigned long long)seed, tok_ref, tok_full, tok_fused);
                        }
                    }
                }
            }
            for (int fk = 0; fk <= 257; fk += 257) {
                TriPiGenParams gp;
                tripi_gen_params_default(&gp);
                gp.temperature = 0.7f; gp.top_k = fk; gp.top_p = 0.95f; gp.repeat_penalty = 1.15f;
                uint64_t r1 = 777, r2 = 777;
                int32_t t1 = tripi_engine_sample(full, V, &gp, &r1, hist, 80);
                int32_t t2 = tripi_engine_sample(full, V, &gp, &r2, hist, 80);
                EXPECT(t1 == t2 && r1 == r2 && t1 >= 0 && t1 < V, "W2 full-path k=%d deterministic", fk);
            }
        }
        if (mt == 1) fn_shut();
    }

    /* 2. Small-V edge cases (V < k and V == k) */
    const int small_vs[2] = { 13, 40 };
    for (int si = 0; si < 2; si++) {
        int sv = small_vs[si];
        fn_logits(emb, hn, sv, H, full);
        int32_t tids[64], rids[64];
        float   tvals[64], rvals[64];
        int got  = fn_topk(emb, hn, sv, H, 40, 1.2f, hist, 80, tids, tvals);
        int rgot = w2_ref_rank_topk(full, sv, 40, 1.2f, hist, 80, rids, rvals);
        EXPECT(got == sv && rgot == sv, "W2 small-V sv=%d got=%d", sv, got);
        for (int j = 0; j < got; j++) {
            EXPECT(tids[j] == rids[j] && memcmp(&tvals[j], &rvals[j], sizeof(float)) == 0,
                   "W2 small-V bit mismatch sv=%d j=%d", sv, j);
        }
        TriPiGenParams gp;
        tripi_gen_params_default(&gp);
        gp.temperature = 0.7f; gp.top_k = 40; gp.top_p = 0.9f; gp.repeat_penalty = 1.2f;
        uint64_t rf = 999, rt = 999;
        int32_t tf = tripi_engine_sample(full, sv, &gp, &rf, hist, 80);
        int32_t tt = tripi_engine_sample_topk(tids, tvals, got, sv, &gp, &rt);
        EXPECT(tf == tt && rf == rt, "W2 small-V sample parity sv=%d (%d vs %d)", sv, tf, tt);
    }

    /* 3. Non-finite (mixed NaN, all NaN, +Inf/-Inf) total-order parity across fused + full + greedy + softmax */
    {
        float hn_pos[64];
        for (int i = 0; i < H; i++) hn_pos[i] = 1.0f;
        const int nv = 6;
        /* Case 3a: [NaN, 2.0, 1.0, NaN, 2.0, -1.0] -> exact order: id1(2.0), id4(2.0), id2(1.0), id5(-1.0), id0(NaN), id3(NaN) */
        const uint16_t sc_mix[6] = { qnan_h, one_h, one_h, qnan_h, one_h, one_h };
        const int8_t   qs_mix[6] = { 1, 2, 1, 1, 2, -1 };
        for (int v = 0; v < nv; v++) {
            uint8_t *row = emb + (size_t)v * row_bytes;
            for (int b = 0; b < nb; b++) {
                uint8_t *blk = row + (size_t)b * 34u;
                memcpy(blk, &sc_mix[v], 2);
                memset(blk + 2, (b == 0) ? (uint8_t)qs_mix[v] : 0, 32);
            }
        }
        fn_logits(emb, hn_pos, nv, H, full);
        int32_t tids[8], rids[8];
        float   tvals[8], rvals[8];
        int32_t nan_hist[2] = { 0, 1 };
        for (int ki = 0; ki < 2; ki++) {
            int k = (ki == 0) ? 1 : nv;
            int got  = fn_topk(emb, hn_pos, nv, H, k, 1.25f, nan_hist, 2, tids, tvals);
            int rgot = w2_ref_rank_topk(full, nv, k, 1.25f, nan_hist, 2, rids, rvals);
            EXPECT(got == k && rgot == k, "W2 mixed-NaN got=%d k=%d", got, k);
            for (int j = 0; j < got; j++) {
                EXPECT(tids[j] == rids[j] &&
                       ((isnan(tvals[j]) && isnan(rvals[j])) ||
                        memcmp(&tvals[j], &rvals[j], sizeof(float)) == 0),
                       "W2 mixed-NaN rank mismatch k=%d j=%d (%d vs %d)", k, j, tids[j], rids[j]);
            }
            for (int ti = 0; ti < 2; ti++) {
                TriPiGenParams gp;
                tripi_gen_params_default(&gp);
                gp.temperature = (ti == 0) ? 0.0f : 0.7f;
                gp.top_k = k; gp.top_p = 0.95f; gp.repeat_penalty = 1.25f;
                uint64_t r1 = 55, r2 = 55;
                int32_t t1 = tripi_engine_sample(full, nv, &gp, &r1, nan_hist, 2);
                int32_t t2 = tripi_engine_sample_topk(tids, tvals, got, nv, &gp, &r2);
                EXPECT(t1 == t2 && r1 == r2 &&
                       ((ti == 0 && t1 == rids[0]) || (ti == 1 && !isnan(full[t1]))),
                       "W2 mixed-NaN sample parity k=%d T=%.1f (%d vs %d)", k, gp.temperature, t1, t2);
            }
        }
        /* Case 3b: All-NaN & +Inf/-Inf deterministic smallest-ID fallback */
        const uint16_t edge_sc[3][4] = {
            { qnan_h, qnan_h, qnan_h, qnan_h },
            { pinf_h, pinf_h, one_h,  ninf_h },
            { ninf_h, ninf_h, ninf_h, ninf_h }
        };
        for (int ci = 0; ci < 3; ci++) {
            for (int v = 0; v < 4; v++) {
                uint8_t *row = emb + (size_t)v * row_bytes;
                for (int b = 0; b < nb; b++) {
                    uint8_t *blk = row + (size_t)b * 34u;
                    memcpy(blk, &edge_sc[ci][v], 2);
                    memset(blk + 2, 1, 32);
                }
            }
            fn_logits(emb, hn_pos, 4, H, full);
            int got = fn_topk(emb, hn_pos, 4, H, 4, 1.0f, NULL, 0, tids, tvals);
            EXPECT(got == 4 && tids[0] == 0, "W2 nonfinite ci=%d top0=%d", ci, tids[0]);
            for (int ti = 0; ti < 2; ti++) {
                TriPiGenParams gp;
                tripi_gen_params_default(&gp);
                gp.temperature = (ti == 0) ? 0.0f : 0.7f;
                gp.top_k = 4; gp.top_p = 0.95f; gp.repeat_penalty = 1.0f;
                uint64_t r1 = 88, r2 = 88;
                int32_t t1 = tripi_engine_sample(full, 4, &gp, &r1, NULL, 0);
                int32_t t2 = tripi_engine_sample_topk(tids, tvals, got, 4, &gp, &r2);
                EXPECT(t1 == 0 && t2 == 0 && r1 == r2, "W2 nonfinite sample ci=%d T=%.1f (%d vs %d)", ci, gp.temperature, t1, t2);
            }
            /* Full-vocab Case B (top_k=0) must also deterministically return 0 */
            TriPiGenParams gpf;
            tripi_gen_params_default(&gpf);
            gpf.temperature = 0.7f; gpf.top_k = 0; gpf.top_p = 0.95f;
            uint64_t r3 = 88;
            int32_t t3 = tripi_engine_sample(full, 4, &gpf, &r3, NULL, 0);
            EXPECT(t3 == 0 && r3 != 88, "W2 nonfinite full-vocab ci=%d tok=%d", ci, t3);
        }
        /* Case 3c: Leading NaN with exact zero RNG draw must NEVER select NaN token 0 */
        {
            float l_nan0[2] = { NAN, 1.0f };
            TriPiGenParams gp0;
            tripi_gen_params_default(&gp0);
            gp0.temperature = 1.0f; gp0.top_k = 0; gp0.top_p = 1.0f;
            uint64_t s0 = 0x61c8864680b583ebULL;
            int32_t t0 = tripi_engine_sample(l_nan0, 2, &gp0, &s0, NULL, 0);
            EXPECT(t0 == 1, "W2 leading NaN zero-draw must pick finite token 1 (got %d)", t0);
        }
        /* Case 3d: v4_verify_stochastic_batch top_k=100 strictly stays within top-100 & +Inf selects id=0 */
        {
            float v4l[2 * 320];
            for (int r = 0; r < 2; r++) {
                for (int v = 0; v < 320; v++) v4l[r * 320 + v] = (v < 100) ? 2.0f : 1.0f;
            }
            int32_t kd[1] = { 1 }, dtok[1] = { 250 }, tk100[1] = { 100 };
            int32_t nacc[1] = { 0 }, bonus[1] = { -1 };
            float tm[1] = { 1.0f }, tp[1] = { 1.0f };
            uint64_t vr[1] = { 12345ULL };
            /* Draft token 250 is outside top-100 -> must NEVER be accepted, bonus must be in [0..99]! */
            EXPECT(tripi_v4_verify_stochastic_batch_f32(NULL, 1, 320, 2, 1, 0, v4l, kd, dtok, NULL, NULL,
                                                        tm, tk100, tp, vr, nacc, bonus) == 0,
                   "W2 v4 stoch verify top_k=100 rc");
            EXPECT(nacc[0] == 0 && bonus[0] >= 0 && bonus[0] < 100,
                   "W2 v4 stoch top_k=100 leaked outside top-k (nacc=%d bonus=%d)", nacc[0], bonus[0]);

            float inf_l[2 * 8] = { INFINITY, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f,
                                   INFINITY, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
            int32_t d0[1] = { 1 }, tk4[1] = { 4 };
            nacc[0] = 0; bonus[0] = -1; vr[0] = 777ULL;
            EXPECT(tripi_v4_verify_stochastic_batch_f32(NULL, 1, 8, 2, 1, 0, inf_l, kd, d0, NULL, NULL,
                                                        tm, tk4, tp, vr, nacc, bonus) == 0,
                   "W2 v4 stoch +Inf rc");
            EXPECT(nacc[0] == 0 && bonus[0] == 0,
                   "W2 v4 stoch +Inf must select id=0 (nacc=%d bonus=%d)", nacc[0], bonus[0]);

            /* Leading NaN in wide full-vocab (V=320, top_k=0, top_p=1) must not poison rsum to V-1 */
            float nan_wide[2 * 320];
            for (int r = 0; r < 2; r++) {
                nan_wide[r * 320 + 0] = NAN;
                for (int v = 1; v < 320; v++) nan_wide[r * 320 + v] = 0.0f;
            }
            int32_t tk0[1] = { 0 }, dnan[1] = { 0 };
            int seen_non_last = 0;
            for (uint64_t sd = 1; sd <= 8; sd++) {
                nacc[0] = 0; bonus[0] = -1; vr[0] = sd;
                EXPECT(tripi_v4_verify_stochastic_batch_f32(NULL, 1, 320, 2, 1, 0, nan_wide, kd, dnan, NULL, NULL,
                                                            tm, tk0, tp, vr, nacc, bonus) == 0,
                       "W2 v4 stoch wide-NaN rc");
                EXPECT(nacc[0] == 0 && bonus[0] >= 1 && bonus[0] < 320,
                       "W2 v4 stoch wide-NaN picked invalid tok=%d", bonus[0]);
                if (bonus[0] != 319) seen_non_last = 1;
            }
            EXPECT(seen_non_last == 1, "W2 v4 stoch wide-NaN stuck on last token 319");
        }
    }

    /* 4. Owner-checked tripi_runtime_restore_caller_affinity() regression (M1) */
    {
        cpu_set_t orig_mask, after_mask;
        CPU_ZERO(&orig_mask); CPU_ZERO(&after_mask);
        if (pthread_getaffinity_np(pthread_self(), sizeof(orig_mask), &orig_mask) == 0 &&
            CPU_COUNT(&orig_mask) >= 2) {
            int cpus2[2] = { 0, 1 };
            int found = 0;
            for (int c = 0; c < CPU_SETSIZE && found < 2; c++) {
                if (CPU_ISSET(c, &orig_mask)) cpus2[found++] = c;
            }
            TriPiRuntime *rt_aff = tq_create_rt(2, cpus2);
            EXPECT(rt_aff != NULL, "W2 v4 runtime init for affinity check");
            tripi_runtime_pin_caller(rt_aff);
            /* Cross-thread restore call must NOT clobber helper thread's affinity */
            W2AffProbe pr;
            memset(&pr, 0, sizeof(pr));
            pr.rt      = rt_aff;
            pr.pin_cpu = cpus2[0];
            pthread_t th;
            EXPECT(pthread_create(&th, NULL, w2_other_thread_restore_fn, &pr) == 0, "W2 spawn aff probe");
            pthread_join(th, NULL);
            EXPECT(pr.rc_get0 == 0 && pr.rc_get1 == 0 && CPU_EQUAL(&pr.before, &pr.after),
                   "W2 cross-thread restore must not clobber other thread affinity");
            /* Owner restore must recover full original mask */
            tripi_runtime_restore_caller_affinity(rt_aff);
            EXPECT(pthread_getaffinity_np(pthread_self(), sizeof(after_mask), &after_mask) == 0 &&
                   CPU_EQUAL(&orig_mask, &after_mask),
                   "W2 owner restore recovered original CPU mask");
            tripi_runtime_destroy(rt_aff);
        }
    }

    /* 5. Direct GGUF Q4_K (type 12) fused FP32 logits & top-k parity vs tripi_v4_dequant_rows_f32 */
    {
        cix_logits_fn fn_q4k_logits = (cix_logits_fn)dlsym(dl, "tripi_q4_k_fp32_logits");
        cix_topk_fn   fn_q4k_topk   = (cix_topk_fn)dlsym(dl, "tripi_q4_k_fp32_topk");
        EXPECT(fn_q4k_logits && fn_q4k_topk, "W2 resolve Q4_K fused symbols");

        const int qV = 1027; /* non-multiple of 4 & worker count */
        const int qH = 512;  /* 2 Q4_K super-blocks per row */
        const int qnb = qH / 256;
        const size_t qrb = (size_t)qnb * 144u;
        uint8_t *qemb = (uint8_t *)calloc((size_t)qV, qrb);
        float *qhn    = (float *)calloc((size_t)qH, sizeof(float));
        float *qdeq   = (float *)calloc((size_t)qV * (size_t)qH, sizeof(float));
        float *qgot   = (float *)calloc((size_t)qV, sizeof(float));
        float *qref   = (float *)calloc((size_t)qV, sizeof(float));
        int32_t *qrows = (int32_t *)malloc((size_t)qV * sizeof(int32_t));
        EXPECT(qemb && qhn && qdeq && qgot && qref && qrows, "W2 Q4_K alloc");

        for (int i = 0; i < qH; i++) {
            qhn[i] = (float)(((i * 11) % 19) - 9) * 0.0625f;
        }
        uint16_t d_half    = 0x3000u; /* fp16 0.125 */
        uint16_t dmin_half = 0x2c00u; /* fp16 0.0625 */
        for (int v = 0; v < qV; v++) {
            qrows[v] = v;
            uint8_t *row = qemb + (size_t)v * qrb;
            for (int b = 0; b < qnb; b++) {
                uint8_t *blk = row + (size_t)b * 144u;
                memcpy(blk + 0, &d_half, 2);
                memcpy(blk + 2, &dmin_half, 2);
                /* Deterministic 6-bit packed scales/mins covering both j<4 and j>=4 */
                for (int s = 0; s < 12; s++) {
                    blk[4 + s] = (uint8_t)(((v * 13 + b * 29 + s * 7) & 0xFFu));
                }
                for (int q = 0; q < 128; q++) {
                    uint8_t lo = (uint8_t)((v * 3 + b * 5 + q) & 0x0Fu);
                    uint8_t hi = (uint8_t)((v * 7 + b * 2 + q * 3) & 0x0Fu);
                    blk[16 + q] = (uint8_t)(lo | (hi << 4));
                }
            }
            /* Force exact ties on rows 10 and 20 */
            if (v == 20) memcpy(qemb + (size_t)v * qrb, qemb + 10u * qrb, qrb);
        }

        tripi_v4_dequant_rows_f32(NULL, qemb, 12 /* TRIPI_GGML_Q4_K */, qrows, qV, qH, qdeq);
        for (int v = 0; v < qV; v++) {
            const float *dr = qdeq + (size_t)v * (size_t)qH;
            double acc = 0.0;
            for (int i = 0; i < qH; i++) acc += (double)dr[i] * (double)qhn[i];
            qref[v] = (float)acc;
        }

        int32_t qhist[6] = { 10, 10, 20, -1, qV + 5, 100 };
        for (int mt = 0; mt < 2; mt++) {
            if (mt == 1) EXPECT(fn_init(4, NULL) == 0, "W2 Q4_K init 4-worker pool");
            fn_q4k_logits(qemb, qhn, qV, qH, qgot);
            float max_diff = 0.0f;
            int has_pos = 0, has_neg = 0;
            for (int v = 0; v < qV; v++) {
                float d = fabsf(qgot[v] - qref[v]);
                if (d > max_diff) max_diff = d;
                if (qref[v] > 0.0f) has_pos = 1;
                if (qref[v] < 0.0f) has_neg = 1;
            }
            EXPECT(has_pos && has_neg, "W2 Q4_K spans positive and negative logits");
            EXPECT(max_diff < 1e-4f, "W2 Q4_K logits max_diff=%g mt=%d", max_diff, mt);

            /* Check top-k parity with repeat penalty & duplicate recent IDs against brute force */
            for (int ri = 0; ri < 2; ri++) {
                float rp = (ri == 0) ? 1.0f : 1.15f;
                int32_t got_ids[40], ref_ids[40];
                float   got_vals[40], ref_vals[40];
                int g = fn_q4k_topk(qemb, qhn, qV, qH, 40, rp, qhist, 6, got_ids, got_vals);
                int r = w2_ref_rank_topk(qgot, qV, 40, rp, qhist, 6, ref_ids, ref_vals);
                EXPECT(g == 40 && r == 40, "W2 Q4_K topk count %d vs %d", g, r);
                for (int j = 0; j < 40; j++) {
                    EXPECT(got_ids[j] == ref_ids[j] &&
                           memcmp(&got_vals[j], &ref_vals[j], sizeof(float)) == 0,
                           "W2 Q4_K topk mismatch mt=%d rp=%.2f j=%d (id %d vs %d, val %.6g vs %.6g)",
                           mt, rp, j, got_ids[j], ref_ids[j], got_vals[j], ref_vals[j]);
                }
            }
            if (mt == 1) fn_shut();
        }
        free(qemb); free(qhn); free(qdeq); free(qgot); free(qref); free(qrows);
    }

    /* 6. Direct GGUF Q6_K (type 14) fused FP32 logits & top-k parity vs tripi_v4_dequant_rows_f32 */
    {
        cix_logits_fn fn_q6k_logits = (cix_logits_fn)dlsym(dl, "tripi_q6_k_fp32_logits");
        cix_topk_fn   fn_q6k_topk   = (cix_topk_fn)dlsym(dl, "tripi_q6_k_fp32_topk");
        EXPECT(fn_q6k_logits && fn_q6k_topk, "W2 resolve Q6_K fused symbols");

        const int qV = 1027; /* non-multiple of 4 & worker count */
        const int qH = 512;  /* 2 Q6_K super-blocks per row */
        const int qnb = qH / 256;
        const size_t qrb = (size_t)qnb * 210u;
        uint8_t *qemb = (uint8_t *)calloc((size_t)qV, qrb);
        float *qhn    = (float *)calloc((size_t)qH, sizeof(float));
        float *qdeq   = (float *)calloc((size_t)qV * (size_t)qH, sizeof(float));
        float *qgot   = (float *)calloc((size_t)qV, sizeof(float));
        float *qref   = (float *)calloc((size_t)qV, sizeof(float));
        int32_t *qrows = (int32_t *)malloc((size_t)qV * sizeof(int32_t));
        EXPECT(qemb && qhn && qdeq && qgot && qref && qrows, "W2 Q6_K alloc");

        for (int i = 0; i < qH; i++) {
            qhn[i] = (float)(((i * 13) % 23) - 11) * 0.0625f;
        }
        uint16_t d_half = 0x2800u; /* fp16 0.03125 */
        for (int v = 0; v < qV; v++) {
            qrows[v] = v;
            uint8_t *row = qemb + (size_t)v * qrb;
            for (int b = 0; b < qnb; b++) {
                uint8_t *blk = row + (size_t)b * 210u;
                for (int q = 0; q < 128; q++) blk[q] = (uint8_t)((v * 17 + b * 31 + q * 5) & 0xFFu);
                for (int h = 0; h < 64; h++)  blk[128 + h] = (uint8_t)((v * 7 + b * 11 + h * 13) & 0xFFu);
                for (int s = 0; s < 16; s++)  blk[192 + s] = (uint8_t)((int8_t)(((v * 3 + b * 5 + s * 9) % 31) - 15));
                memcpy(blk + 208, &d_half, 2);
            }
            /* Force exact ties on rows 10 and 20 */
            if (v == 20) memcpy(qemb + (size_t)v * qrb, qemb + 10u * qrb, qrb);
        }

        tripi_v4_dequant_rows_f32(NULL, qemb, 14 /* TRIPI_GGML_Q6_K */, qrows, qV, qH, qdeq);
        for (int v = 0; v < qV; v++) {
            const float *dr = qdeq + (size_t)v * (size_t)qH;
            double acc = 0.0;
            for (int i = 0; i < qH; i++) acc += (double)dr[i] * (double)qhn[i];
            qref[v] = (float)acc;
        }

        int32_t qhist[6] = { 10, 10, 20, -1, qV + 5, 100 };
        for (int mt = 0; mt < 2; mt++) {
            if (mt == 1) EXPECT(fn_init(4, NULL) == 0, "W2 Q6_K init 4-worker pool");
            fn_q6k_logits(qemb, qhn, qV, qH, qgot);
            float max_diff = 0.0f;
            int has_pos = 0, has_neg = 0;
            for (int v = 0; v < qV; v++) {
                float d = fabsf(qgot[v] - qref[v]);
                if (d > max_diff) max_diff = d;
                if (qref[v] > 0.0f) has_pos = 1;
                if (qref[v] < 0.0f) has_neg = 1;
            }
            EXPECT(has_pos && has_neg, "W2 Q6_K spans positive and negative logits");
            EXPECT(max_diff < 1e-4f, "W2 Q6_K logits max_diff=%g mt=%d", max_diff, mt);

            for (int ri = 0; ri < 2; ri++) {
                float rp = (ri == 0) ? 1.0f : 1.15f;
                int32_t got_ids[40], ref_ids[40];
                float   got_vals[40], ref_vals[40];
                int g = fn_q6k_topk(qemb, qhn, qV, qH, 40, rp, qhist, 6, got_ids, got_vals);
                int r = w2_ref_rank_topk(qgot, qV, 40, rp, qhist, 6, ref_ids, ref_vals);
                EXPECT(g == 40 && r == 40, "W2 Q6_K topk count %d vs %d", g, r);
                for (int j = 0; j < 40; j++) {
                    EXPECT(got_ids[j] == ref_ids[j] &&
                           memcmp(&got_vals[j], &ref_vals[j], sizeof(float)) == 0,
                           "W2 Q6_K topk mismatch mt=%d rp=%.2f j=%d (id %d vs %d, val %.6g vs %.6g)",
                           mt, rp, j, got_ids[j], ref_ids[j], got_vals[j], ref_vals[j]);
                }
            }
            if (mt == 1) fn_shut();
        }
        free(qemb); free(qhn); free(qdeq); free(qgot); free(qref); free(qrows);
    }

    free(emb); free(hn); free(full);
    return 0;
}
/* ============================================================================
 * LoopRes Recurrent-Depth Router, Virtual A_FULL State, Aux Capture & Rollback
 * (100% synthetic, zero external files, ASan + UBSan verified)
 * ============================================================================ */
static float lr_test_val(uint64_t seed) {
    seed ^= seed >> 33;
    seed *= 0xff51afd7ed558ccdULL;
    seed ^= seed >> 33;
    seed *= 0xc4ceb9fe1a85ec53ULL;
    seed ^= seed >> 33;
    return ((float)(int32_t)(seed & 0xFFFFu) / 32768.0f - 1.0f) * 0.25f;
}

static void lr_ref_rmsnorm(const float *x, const float *w, int H, float eps, float *y) {
    double ss = 0.0;
    for (int i = 0; i < H; i++) ss += (double)x[i] * (double)x[i];
    float inv = 1.0f / sqrtf((float)(ss / (double)H) + eps);
    for (int i = 0; i < H; i++) y[i] = x[i] * inv * w[i];
}

static void lr_ref_route(
    const TriPiV4LoopResSpec *ls,
    int H, float eps,
    float *const *bank_v,
    int pass_idx, int site_idx, int n,
    float *out
) {
    const int S = (ls->loop_end - ls->loop_start) / 4;
    const int num_sites = S + (ls->exit_attn ? 1 : 0);
    const int num_pass_slots = (ls->max_loops > 1) ? (ls->max_loops - 1) : 1;
    const int num_key_ids = 1 + ls->max_loops * S;
    const int num_rel_slots = 1 + ls->max_loops * S;
    int slots[64], kids[64], rids[64], K = 0;

    if (ls->include_prelude) { slots[K] = 0; kids[K] = 0; rids[K] = 0; K++; }
    int r_start = (ls->window == 0) ? 1 : ((pass_idx > ls->window) ? (pass_idx - ls->window) : 1);
    for (int rp = r_start; rp < pass_idx; rp++) {
        int lag = pass_idx - rp;
        if (!ls->granularity_loop) {
            for (int sp = 0; sp < S; sp++) {
                int sl = 1 + (rp - 1) * S + sp;
                slots[K] = sl;
                kids[K]  = (sl < num_key_ids) ? sl : (num_key_ids - 1);
                rids[K]  = (1 + lag * S + sp < num_rel_slots) ? (1 + lag * S + sp) : (num_rel_slots - 1);
                K++;
            }
        } else {
            int sp = S - 1;
            int sl = 1 + (rp - 1) * S + sp;
            slots[K] = sl;
            kids[K]  = (sl < num_key_ids) ? sl : (num_key_ids - 1);
            rids[K]  = (1 + lag * S + sp < num_rel_slots) ? (1 + lag * S + sp) : (num_rel_slots - 1);
            K++;
        }
    }
    if (site_idx > 0) {
        if (!ls->granularity_loop) {
            int su = (site_idx >= S) ? S : site_idx;
            for (int sc = 0; sc < su; sc++) {
                int sl = 1 + (pass_idx - 1) * S + sc;
                slots[K] = sl;
                kids[K]  = (sl < num_key_ids) ? sl : (num_key_ids - 1);
                rids[K]  = (1 + sc < num_rel_slots) ? (1 + sc) : (num_rel_slots - 1);
                K++;
            }
        } else {
            int sc = S - 1;
            int sl = 1 + (pass_idx - 1) * S + sc;
            slots[K] = sl;
            kids[K]  = (sl < num_key_ids) ? sl : (num_key_ids - 1);
            rids[K]  = (1 + sc < num_rel_slots) ? (1 + sc) : (num_rel_slots - 1);
            K++;
        }
    }

    int p_idx = (pass_idx - 2 < num_pass_slots - 1) ? (pass_idx - 2) : (num_pass_slots - 1);
    const float *w_ps = ls->w_pseudo + ((size_t)p_idx * num_sites + site_idx) * H;
    const float *h_curr = bank_v[slots[K - 1]];
    int nh = ls->num_heads, dh = H / nh;
    float scale = 1.0f / sqrtf((float)dh);
    float q_row[128], hc_n[128], qm[64], kn[128], lg[64], al[64];

    for (int t = 0; t < n; t++) {
        memcpy(q_row, w_ps, (size_t)H * sizeof(float));
        if (ls->query_rank > 0) {
            lr_ref_rmsnorm(h_curr + (size_t)t * H, ls->norm_query, H, eps, hc_n);
            const float *aq = ls->a_q + (size_t)site_idx * ls->query_rank * H;
            const float *bq = ls->b_q + (size_t)site_idx * H * ls->query_rank;
            for (int r = 0; r < ls->query_rank; r++) {
                float s = 0.0f;
                for (int d = 0; d < H; d++) s += hc_n[d] * aq[(size_t)r * H + d];
                qm[r] = s / (1.0f + expf(-s));
            }
            for (int d = 0; d < H; d++) {
                float s = 0.0f;
                for (int r = 0; r < ls->query_rank; r++) s += qm[r] * bq[(size_t)d * ls->query_rank + r];
                q_row[d] += s;
            }
        }
        for (int h = 0; h < nh; h++) {
            float ml = -1e30f;
            for (int j = 0; j < K; j++) {
                lr_ref_rmsnorm(bank_v[slots[j]] + (size_t)t * H, ls->norm_key, H, eps, kn);
                const float *kl = ls->k_loop + (size_t)kids[j] * H;
                float dot = 0.0f;
                for (int i = 0; i < dh; i++) {
                    int idx = h * dh + i;
                    dot += q_row[idx] * (kn[idx] + kl[idx]);
                }
                float b = ls->rel_bias[((size_t)site_idx * nh + h) * num_rel_slots + rids[j]];
                lg[j] = dot * scale + b;
                if (lg[j] > ml) ml = lg[j];
            }
            float se = 0.0f;
            for (int j = 0; j < K; j++) { al[j] = expf(lg[j] - ml); se += al[j]; }
            for (int j = 0; j < K; j++) al[j] /= se;
            for (int i = 0; i < dh; i++) {
                int idx = h * dh + i;
                float acc = 0.0f;
                for (int j = 0; j < K; j++) acc += al[j] * bank_v[slots[j]][(size_t)t * H + idx];
                out[(size_t)t * H + idx] = acc;
            }
        }
    }
}

int test_loopres_router_and_state(void) {
    TriPiRuntime *rt = tq_create_rt(2, NULL);
    EXPECT(rt != NULL, "loopres init runtime");

    /* Build a miniature 16-layer Qwen3.5-style hybrid GDN + Full Gated Attn dense model */
    const int NL = 16, H = 64, NH = 2, NKV = 2, HD = 32, FF = 64, VOCAB = 32, TMAX = 96;
    const int GDN_NK = 2, GDN_NV = 4, GDN_DK = 16, GDN_DV = 16, GDN_DCONV = 4;
    const int GDN_C = 2 * GDN_NK * GDN_DK + GDN_NV * GDN_DV; /* 128 */
    const int GDN_Z = GDN_NV * GDN_DV;                       /* 64 */
    const int Q_DIM = NH * HD;                               /* 64 */
    const int KV_DIM = NKV * HD;                             /* 64 */

    float *tok_embd = (float *)calloc((size_t)VOCAB * H, sizeof(float));
    float *out_norm = (float *)calloc((size_t)H, sizeof(float));
    float *output_w = (float *)calloc((size_t)VOCAB * H, sizeof(float));
    TriPiV4MoeLayer *layers = (TriPiV4MoeLayer *)calloc((size_t)NL, sizeof(TriPiV4MoeLayer));
    float **l_allocs = (float **)calloc((size_t)NL * 18u, sizeof(float *));
    int n_allocs = 0;
    EXPECT(tok_embd && out_norm && output_w && layers && l_allocs, "loopres synth base alloc");

    uint64_t s = 1234567ULL;
    for (int i = 0; i < VOCAB * H; i++) tok_embd[i] = lr_test_val(++s);
    for (int i = 0; i < H; i++)         out_norm[i] = 1.0f + 0.05f * lr_test_val(++s);
    for (int i = 0; i < VOCAB * H; i++) output_w[i] = lr_test_val(++s);

    for (int l = 0; l < NL; l++) {
        TriPiV4MoeLayer *L = &layers[l];
        int is_gdn = ((l % 4) != 3) ? 1 : 0;
        L->is_conv = is_gdn ? 2 : 0;
        L->is_dense_ffn = 1;
        L->use_rope = is_gdn ? 0 : 1;
        L->ff_exp = FF;

        float *an = (float *)calloc((size_t)H, sizeof(float));
        float *fn = (float *)calloc((size_t)H, sizeof(float));
        for (int i = 0; i < H; i++) { an[i] = 1.0f + 0.05f * lr_test_val(++s); fn[i] = 1.0f + 0.05f * lr_test_val(++s); }
        L->attn_norm = l_allocs[n_allocs++] = an;
        L->ffn_norm  = l_allocs[n_allocs++] = fn;

        if (is_gdn) {
            float *wqkv = (float *)calloc((size_t)GDN_C * H, sizeof(float));
            float *wgt  = (float *)calloc((size_t)GDN_Z * H, sizeof(float));
            float *wo   = (float *)calloc((size_t)H * GDN_Z, sizeof(float));
            float *cw   = (float *)calloc((size_t)GDN_DCONV * GDN_C, sizeof(float));
            float *aw   = (float *)calloc((size_t)GDN_NV * H, sizeof(float));
            float *bw   = (float *)calloc((size_t)GDN_NV * H, sizeof(float));
            float *sa   = (float *)calloc((size_t)GDN_NV, sizeof(float));
            float *dt   = (float *)calloc((size_t)GDN_NV, sizeof(float));
            float *sn   = (float *)calloc((size_t)GDN_DV, sizeof(float));
            for (int i = 0; i < GDN_C * H; i++)         wqkv[i] = lr_test_val(++s) * 0.4f;
            for (int i = 0; i < GDN_Z * H; i++)         wgt[i]  = lr_test_val(++s) * 0.4f;
            for (int i = 0; i < H * GDN_Z; i++)         wo[i]   = lr_test_val(++s) * 0.4f;
            for (int i = 0; i < GDN_DCONV * GDN_C; i++) cw[i]   = lr_test_val(++s) * 0.5f;
            for (int i = 0; i < GDN_NV * H; i++)        { aw[i] = lr_test_val(++s) * 0.3f; bw[i] = lr_test_val(++s) * 0.3f; }
            for (int i = 0; i < GDN_NV; i++)            { sa[i] = -0.35f - 0.1f * (float)i; dt[i] = -0.2f + 0.1f * (float)i; }
            for (int i = 0; i < GDN_DV; i++)            sn[i] = 1.0f + 0.05f * lr_test_val(++s);
            L->wq = (const uint8_t *)(l_allocs[n_allocs++] = wqkv);
            L->wk = (const uint8_t *)(l_allocs[n_allocs++] = wgt);
            L->wo = (const uint8_t *)(l_allocs[n_allocs++] = wo);
            L->conv_w = l_allocs[n_allocs++] = cw;
            L->ssm_alpha_w = (const uint8_t *)(l_allocs[n_allocs++] = aw);
            L->ssm_beta_w  = (const uint8_t *)(l_allocs[n_allocs++] = bw);
            L->ssm_a       = l_allocs[n_allocs++] = sa;
            L->ssm_dt_bias = l_allocs[n_allocs++] = dt;
            L->ssm_norm    = l_allocs[n_allocs++] = sn;
        } else {
            float *qn = (float *)calloc((size_t)HD, sizeof(float));
            float *kn = (float *)calloc((size_t)HD, sizeof(float));
            float *wq = (float *)calloc((size_t)(2 * Q_DIM) * H, sizeof(float));
            float *wk = (float *)calloc((size_t)KV_DIM * H, sizeof(float));
            float *wv = (float *)calloc((size_t)KV_DIM * H, sizeof(float));
            float *wo = (float *)calloc((size_t)H * Q_DIM, sizeof(float));
            for (int i = 0; i < HD; i++)              { qn[i] = 1.0f + 0.05f * lr_test_val(++s); kn[i] = 1.0f + 0.05f * lr_test_val(++s); }
            for (int i = 0; i < 2 * Q_DIM * H; i++)   wq[i] = lr_test_val(++s) * 0.4f;
            for (int i = 0; i < KV_DIM * H; i++)      { wk[i] = lr_test_val(++s) * 0.4f; wv[i] = lr_test_val(++s) * 0.4f; }
            for (int i = 0; i < H * Q_DIM; i++)       wo[i] = lr_test_val(++s) * 0.4f;
            L->q_norm = l_allocs[n_allocs++] = qn;
            L->k_norm = l_allocs[n_allocs++] = kn;
            L->wq = (const uint8_t *)(l_allocs[n_allocs++] = wq);
            L->wk = (const uint8_t *)(l_allocs[n_allocs++] = wk);
            L->wv = (const uint8_t *)(l_allocs[n_allocs++] = wv);
            L->wo = (const uint8_t *)(l_allocs[n_allocs++] = wo);
        }
        float *wg = (float *)calloc((size_t)FF * H, sizeof(float));
        float *wu = (float *)calloc((size_t)FF * H, sizeof(float));
        float *wd = (float *)calloc((size_t)H * FF, sizeof(float));
        for (int i = 0; i < FF * H; i++) { wg[i] = lr_test_val(++s) * 0.35f; wu[i] = lr_test_val(++s) * 0.35f; wd[i] = lr_test_val(++s) * 0.35f; }
        L->wgate_exps = (const uint8_t *)(l_allocs[n_allocs++] = wg);
        L->wup_exps   = (const uint8_t *)(l_allocs[n_allocs++] = wu);
        L->wdown_exps = (const uint8_t *)(l_allocs[n_allocs++] = wd);
    }

    TriPiV4MoeSpec sp;
    memset(&sp, 0, sizeof(sp));
    sp.nl = NL; sp.H = H; sp.NH = NH; sp.NKV = NKV; sp.HD = HD; sp.FF = FF;
    sp.vocab = VOCAB; sp.tmax = TMAX;
    sp.rope_type = 1; sp.rope_dim = 16; sp.attn_q_gated = 1;
    sp.gdn_nk = GDN_NK; sp.gdn_nv = GDN_NV; sp.gdn_dk = GDN_DK; sp.gdn_dv = GDN_DV; sp.gdn_dconv = GDN_DCONV;
    sp.eps = 1e-6f; sp.rope_theta = 10000.0f;
    sp.tok_embd = (const uint8_t *)tok_embd; sp.tok_embd_type = 0;
    sp.out_norm = out_norm;
    sp.output_w = (const uint8_t *)output_w; sp.output_type = 0;
    sp.layers = layers;

    TriPiV4Moe *moe = NULL;
    EXPECT(tripi_v4_moe_create(rt, &sp, &moe) == 0 && moe != NULL, "loopres synth moe_create");
    uint64_t kv_r1 = tripi_v4_moe_get_kv_bytes(moe);

    /* 1. Baseline R=1 logits */
    int32_t seq[16] = { 1, 5, 3, 9, 2, 7, 4, 8, 6, 11, 13, 0, 15, 10, 12, 14 };
    float h_r1[64], logits_r1[32];
    tripi_v4_moe_reset_kv(moe);
    (void)tripi_v4_moe_prefill(moe, seq, 6, 0, h_r1, 0);
    tripi_v4_moe_logits(moe, h_r1, logits_r1);

    /* Allocate LoopRes weights covering max_loops=3, L4..12 (num_sb=2, num_sites=3, num_key_ids=7, heads=4, q_rank=8) */
    const int MAX_L = 3, LSTART = 4, LEND = 12, NUM_SITES = 3, PASS_SLOTS = 2, KEY_IDS = 7, HEADS = 4, QRANK = 8;
    float *lr_nk = (float *)calloc((size_t)H, sizeof(float));
    float *lr_nq = (float *)calloc((size_t)H, sizeof(float));
    float *lr_kl = (float *)calloc((size_t)KEY_IDS * H, sizeof(float));
    float *lr_wp = (float *)calloc((size_t)PASS_SLOTS * NUM_SITES * H, sizeof(float));
    float *lr_rb = (float *)calloc((size_t)NUM_SITES * HEADS * KEY_IDS, sizeof(float));
    float *lr_aq = (float *)calloc((size_t)NUM_SITES * QRANK * H, sizeof(float));
    float *lr_bq = (float *)calloc((size_t)NUM_SITES * H * QRANK, sizeof(float));
    EXPECT(lr_nk && lr_nq && lr_kl && lr_wp && lr_rb && lr_aq && lr_bq, "loopres weight alloc");

    for (int i = 0; i < H; i++)                             { lr_nk[i] = 1.0f + 0.1f * lr_test_val(++s); lr_nq[i] = 1.0f + 0.1f * lr_test_val(++s); }
    for (int i = 0; i < KEY_IDS * H; i++)                   lr_kl[i] = lr_test_val(++s);
    for (int i = 0; i < PASS_SLOTS * NUM_SITES * H; i++)    lr_wp[i] = lr_test_val(++s);
    for (int i = 0; i < NUM_SITES * HEADS * KEY_IDS; i++)   lr_rb[i] = lr_test_val(++s) * 2.0f;
    for (int i = 0; i < NUM_SITES * QRANK * H; i++)         lr_aq[i] = lr_test_val(++s);
    for (int i = 0; i < NUM_SITES * H * QRANK; i++)         lr_bq[i] = lr_test_val(++s);

    TriPiV4LoopResSpec lrs;
    memset(&lrs, 0, sizeof(lrs));
    lrs.num_loops = 2; lrs.max_loops = MAX_L; lrs.loop_start = LSTART; lrs.loop_end = LEND;
    lrs.window = 2; lrs.include_prelude = 1; lrs.query_rank = QRANK; lrs.exit_attn = 1;
    lrs.num_heads = HEADS; lrs.granularity_loop = 0;
    lrs.norm_key = lr_nk; lrs.norm_query = lr_nq; lrs.k_loop = lr_kl;
    lrs.w_pseudo = lr_wp; lrs.rel_bias = lr_rb; lrs.a_q = lr_aq; lrs.b_q = lr_bq;

    /* 2. Fail-closed validation checks */
    {
        TriPiV4LoopResSpec bad = lrs;
        bad.loop_end = 11; /* (11 - 4) % 4 != 0 */
        EXPECT(tripi_v4_moe_set_loopres(moe, &bad) < 0, "loopres reject non-multiple-of-4 core");
        bad = lrs; bad.num_heads = 3; /* 64 % 3 != 0 */
        EXPECT(tripi_v4_moe_set_loopres(moe, &bad) < 0, "loopres reject non-divisible heads");
        bad = lrs; bad.norm_key = NULL;
        EXPECT(tripi_v4_moe_set_loopres(moe, &bad) < 0, "loopres reject NULL norm_key");
        bad = lrs; bad.a_q = NULL;
        EXPECT(tripi_v4_moe_set_loopres(moe, &bad) < 0, "loopres reject NULL a_q when query_rank>0");
        bad = lrs; bad.loop_end = NL + 4;
        EXPECT(tripi_v4_moe_set_loopres(moe, &bad) < 0, "loopres reject loop_end > nl");
    }

    /* 3. Enable R=2 superblock LoopRes and verify metadata + 1.5x KV/state size */
    EXPECT(tripi_v4_moe_set_loopres(moe, &lrs) == 0, "loopres enable R=2 superblock");
    TriPiV4LoopResInfo lri;
    tripi_v4_moe_get_loopres_info(moe, &lri);
    EXPECT(lri.active == 1 && lri.num_loops == 2 && lri.nl_mem == 24 && lri.num_sb == 2,
           "loopres info mismatch (active=%d R=%d nl_mem=%d sb=%d)", lri.active, lri.num_loops, lri.nl_mem, lri.num_sb);
    uint64_t kv_r2 = tripi_v4_moe_get_kv_bytes(moe);
    EXPECT(kv_r2 > kv_r1 && kv_r2 * 2ULL == kv_r1 * 3ULL,
           "loopres kv_bytes must scale 1.5x for 16->24 layers (r1=%llu r2=%llu)",
           (unsigned long long)kv_r1, (unsigned long long)kv_r2);

    /* 4. Exact standalone FP32 router parity vs scalar reference (Config A: superblock, query_rank=8, heads=4, pre=1, exit=1) */
    {
        const int NT = 5;
        float *bank_v[5];
        for (int sl = 0; sl < 5; sl++) {
            bank_v[sl] = (float *)calloc((size_t)NT * H, sizeof(float));
            for (int i = 0; i < NT * H; i++) bank_v[sl][i] = lr_test_val(++s) * 2.0f;
            tripi_v4_moe_embed_override(moe, bank_v[sl], NT);
            EXPECT(tripi_v4_moe_loopres_store_bank(moe, sl, NT) == 0, "store bank slot %d", sl);
        }
        int32_t aux0[1] = { 0 };
        tripi_v4_moe_set_aux_layers(moe, aux0, 1);
        float *got_all = (float *)calloc((size_t)NT * H, sizeof(float));
        float *ref_all = (float *)calloc((size_t)NT * H, sizeof(float));
        for (int site = 0; site < NUM_SITES; site++) {
            EXPECT(tripi_v4_moe_loopres_route(moe, 2, site, NT) == 0, "route Config A site=%d", site);
            tripi_v4_moe_capture_aux_at(moe, 0, NT);
            tripi_v4_moe_get_aux(moe, got_all, NT);
            lr_ref_route(&lrs, H, sp.eps, bank_v, 2, site, NT, ref_all);
            float max_err = 0.0f;
            for (int i = 0; i < NT * H; i++) {
                float e = fabsf(got_all[i] - ref_all[i]);
                if (e > max_err) max_err = e;
            }
            EXPECT(max_err < 1e-5f, "loopres Config A site=%d max_err=%.2e", site, max_err);
        }
        /* M3 fail-closed checks: re-storing slot 0 invalidates slots 1..4; missing slot must fail route */
        tripi_v4_moe_embed_override(moe, bank_v[0], NT);
        EXPECT(tripi_v4_moe_loopres_store_bank(moe, 0, NT) == 0, "M3 re-store slot 0");
        EXPECT(tripi_v4_moe_loopres_route(moe, 2, 0, NT) < 0, "M3 stale/missing bank slots must fail closed");
        free(got_all); free(ref_all);
        for (int sl = 0; sl < 5; sl++) free(bank_v[sl]);
        tripi_v4_moe_set_aux_layers(moe, NULL, 0);
    }

    /* 5. Exact standalone FP32 router parity (Config B: R=3, granularity=loop, query_rank=0, pre=0, exit=1, window=0, heads=2) */
    {
        TriPiV4LoopResSpec lrs_b = lrs;
        lrs_b.num_loops = 3; lrs_b.max_loops = 3; lrs_b.window = 0;
        lrs_b.include_prelude = 0; lrs_b.query_rank = 0; lrs_b.exit_attn = 1;
        lrs_b.num_heads = 2; lrs_b.granularity_loop = 1;
        lrs_b.norm_query = NULL; lrs_b.a_q = NULL; lrs_b.b_q = NULL;
        EXPECT(tripi_v4_moe_set_loopres(moe, &lrs_b) == 0, "loopres enable Config B R=3");
        tripi_v4_moe_get_loopres_info(moe, &lri);
        EXPECT(lri.active == 1 && lri.nl_mem == 32, "Config B nl_mem=32 (got %d)", lri.nl_mem);
        const int NT = 3;
        float *bank_v[7];
        for (int sl = 0; sl < 7; sl++) {
            bank_v[sl] = (float *)calloc((size_t)NT * H, sizeof(float));
            for (int i = 0; i < NT * H; i++) bank_v[sl][i] = lr_test_val(++s) * 2.0f;
            tripi_v4_moe_embed_override(moe, bank_v[sl], NT);
            EXPECT(tripi_v4_moe_loopres_store_bank(moe, sl, NT) == 0, "Config B store bank %d", sl);
        }
        int32_t aux0[1] = { 0 };
        tripi_v4_moe_set_aux_layers(moe, aux0, 1);
        float *got_all = (float *)calloc((size_t)NT * H, sizeof(float));
        float *ref_all = (float *)calloc((size_t)NT * H, sizeof(float));
        for (int pass = 2; pass <= 3; pass++) {
            /* Test entry site=0 (window=0 unbounded) AND exit site=2 (granularity_loop=1 + exit_attn=1) */
            const int sites_b[2] = { 0, 2 };
            for (int si = 0; si < 2; si++) {
                int site = sites_b[si];
                EXPECT(tripi_v4_moe_loopres_route(moe, pass, site, NT) == 0, "route Config B pass=%d site=%d", pass, site);
                tripi_v4_moe_capture_aux_at(moe, 0, NT);
                tripi_v4_moe_get_aux(moe, got_all, NT);
                lr_ref_route(&lrs_b, H, sp.eps, bank_v, pass, site, NT, ref_all);
                float max_err = 0.0f;
                for (int i = 0; i < NT * H; i++) {
                    float e = fabsf(got_all[i] - ref_all[i]);
                    if (e > max_err) max_err = e;
                }
                EXPECT(max_err < 1e-5f, "loopres Config B pass=%d site=%d max_err=%.2e", pass, site, max_err);
            }
        }
        free(got_all); free(ref_all);
        for (int sl = 0; sl < 7; sl++) free(bank_v[sl]);
        tripi_v4_moe_set_aux_layers(moe, NULL, 0);
    }

    /* Restore Config A (R=2 superblock) for full forward, aux, rollback, and Q8_0 KV checks */
    EXPECT(tripi_v4_moe_set_loopres(moe, &lrs) == 0, "loopres restore Config A");

    /* 6. Batch prefill vs step-by-step M=1 parity + Pass-2 active check + aux capture parity */
    int32_t aux_ids[5] = { 0, 4, 8, 12, 16 };
    tripi_v4_moe_set_aux_layers(moe, aux_ids, 5);
    float *aux_batch = (float *)calloc(6u * 5u * H, sizeof(float));
    float *aux_step  = (float *)calloc(1u * 5u * H, sizeof(float));
    float h_batch[64], h_batch_next[64], logits_batch[32], logits_batch_next[32];
    float h_step[64],  h_step_next[64],  logits_step[32],  logits_step_next[32];

    tripi_v4_moe_reset_kv(moe);
    (void)tripi_v4_moe_prefill(moe, seq, 6, 0, h_batch, 0);
    tripi_v4_moe_get_aux(moe, aux_batch, 6);
    tripi_v4_moe_logits(moe, h_batch, logits_batch);
    (void)tripi_v4_moe_step(moe, seq[6], 6, h_batch_next, 0, -1, NULL);
    tripi_v4_moe_logits(moe, h_batch_next, logits_batch_next);

    /* Confirm Pass 2 actually changed logits vs R=1 */
    float diff_r1_r2 = 0.0f;
    for (int i = 0; i < VOCAB; i++) {
        float d = fabsf(logits_batch[i] - logits_r1[i]);
        if (d > diff_r1_r2) diff_r1_r2 = d;
    }
    EXPECT(diff_r1_r2 > 1e-2f, "LoopRes R=2 must materially differ from R=1 (diff=%.4e)", diff_r1_r2);

    /* Step-by-step M=1 over the exact same 7 tokens */
    tripi_v4_moe_reset_kv(moe);
    for (int t = 0; t < 6; t++) {
        (void)tripi_v4_moe_step(moe, seq[t], t, h_step, 0, -1, NULL);
        if (t == 5) tripi_v4_moe_get_aux(moe, aux_step, 1);
    }
    tripi_v4_moe_logits(moe, h_step, logits_step);
    (void)tripi_v4_moe_step(moe, seq[6], 6, h_step_next, 0, -1, NULL);
    tripi_v4_moe_logits(moe, h_step_next, logits_step_next);

    float max_pf_err = 0.0f, max_next_err = 0.0f, max_aux_err = 0.0f, max_emb_err = 0.0f;
    for (int i = 0; i < VOCAB; i++) {
        float e0 = fabsf(logits_batch[i] - logits_step[i]);
        float e1 = fabsf(logits_batch_next[i] - logits_step_next[i]);
        if (e0 > max_pf_err)   max_pf_err = e0;
        if (e1 > max_next_err) max_next_err = e1;
    }
    for (int i = 0; i < 5 * H; i++) {
        float ea = fabsf(aux_batch[5 * 5 * H + i] - aux_step[i]);
        if (ea > max_aux_err) max_aux_err = ea;
    }
    for (int i = 0; i < H; i++) {
        float ee = fabsf(aux_batch[5 * 5 * H + i] - tok_embd[(size_t)seq[5] * H + i]);
        if (ee > max_emb_err) max_emb_err = ee;
    }
    EXPECT(max_pf_err < 1e-4f && max_next_err < 1e-4f,
           "loopres batch-vs-step logits mismatch (pf=%.2e next=%.2e)", max_pf_err, max_next_err);
    EXPECT(max_aux_err < 1e-4f && max_emb_err < 1e-6f,
           "loopres aux capture mismatch (aux=%.2e emb=%.2e)", max_aux_err, max_emb_err);

    /* 7. Speculative snapshot -> verify_batch(M=5) -> commit_spec_state (partial accept n_acc=2 AND full accept n_acc=5) */
    {
        int32_t ver_part[5] = { seq[6], seq[7], 29, 30, 31 }; /* positions 6,7 accepted; 8,9,10 rejected! */
        int32_t ver_full[5] = { seq[6], seq[7], seq[8], seq[9], seq[10] };
        int32_t gids[5];
        float h_clean_p[64], h_spec_p[64], l_clean_p[32], l_spec_p[32];
        float h_clean_f[64], h_spec_f[64], l_clean_f[32], l_spec_f[32];

        /* Clean reference after seq[0..8] (for partial accept n_acc=2 -> next tok seq[8] at pos=8) */
        tripi_v4_moe_reset_kv(moe);
        for (int t = 0; t <= 8; t++) (void)tripi_v4_moe_step(moe, seq[t], t, h_clean_p, 0, -1, NULL);
        tripi_v4_moe_logits(moe, h_clean_p, l_clean_p);
        /* Continue to seq[11] at pos=11 (for full accept n_acc=5 -> next tok seq[11] at pos=11) */
        for (int t = 9; t <= 11; t++) (void)tripi_v4_moe_step(moe, seq[t], t, h_clean_f, 0, -1, NULL);
        tripi_v4_moe_logits(moe, h_clean_f, l_clean_f);

        /* Partial accept (n_acc=2 of M=5): exercises Pass-1 + Pass-2 GDN/KV rollback & replay! */
        tripi_v4_moe_reset_kv(moe);
        (void)tripi_v4_moe_prefill(moe, seq, 6, 0, NULL, 0);
        tripi_v4_moe_snapshot_state(moe);
        tripi_v4_moe_verify_batch(moe, ver_part, 5, 6, gids, NULL);
        tripi_v4_moe_commit_spec_state(moe, ver_part, 6, 2, 5);
        (void)tripi_v4_moe_step(moe, seq[8], 8, h_spec_p, 0, -1, NULL);
        tripi_v4_moe_logits(moe, h_spec_p, l_spec_p);

        float max_p_err = 0.0f;
        for (int i = 0; i < VOCAB; i++) {
            float e = fabsf(l_spec_p[i] - l_clean_p[i]);
            if (e > max_p_err) max_p_err = e;
        }
        EXPECT(max_p_err < 1e-4f, "loopres partial-accept rollback/replay mismatch (err=%.2e)", max_p_err);

        /* Full accept (n_acc=5 of M=5): exercises Pass-1 + Pass-2 O(1) GDN buffer swap! */
        tripi_v4_moe_reset_kv(moe);
        (void)tripi_v4_moe_prefill(moe, seq, 6, 0, NULL, 0);
        tripi_v4_moe_snapshot_state(moe);
        tripi_v4_moe_verify_batch(moe, ver_full, 5, 6, gids, NULL);
        tripi_v4_moe_commit_spec_state(moe, ver_full, 6, 5, 5);
        (void)tripi_v4_moe_step(moe, seq[11], 11, h_spec_f, 0, -1, NULL);
        tripi_v4_moe_logits(moe, h_spec_f, l_spec_f);

        float max_f_err = 0.0f;
        for (int i = 0; i < VOCAB; i++) {
            float e = fabsf(l_spec_f[i] - l_clean_f[i]);
            if (e > max_f_err) max_f_err = e;
        }
        EXPECT(max_f_err < 1e-4f, "loopres full-accept swap mismatch (err=%.2e)", max_f_err);

        /* Tree path commit (tripi_v4_moe_commit_spec_path) across Pass-1 + Pass-2 KV & GDN */
        int32_t tree_toks[4] = { seq[6], 29, seq[7], 31 };
        int32_t tree_pos[4]  = { 0, 1, 1, 2 }; /* relative offsets from pos0=6 */
        int32_t tree_par[4]  = { -1, 0, 0, 2 };
        uint8_t tree_mask[16] = {
            1, 0, 0, 0,
            1, 1, 0, 0,
            1, 0, 1, 0,
            1, 0, 1, 1
        };
        int32_t acc_path[2] = { 0, 2 }; /* seq[6] -> seq[7] */
        float h_tree[64], l_tree[32];
        tripi_v4_moe_reset_kv(moe);
        (void)tripi_v4_moe_prefill(moe, seq, 6, 0, NULL, 0);
        tripi_v4_moe_snapshot_state(moe);
        EXPECT(tripi_v4_moe_set_solospec_mask(moe, 2, 4, tree_mask, tree_pos, tree_par) == 0, "loopres set tree mask");
        tripi_v4_moe_verify_batch(moe, tree_toks, 4, 6, gids, NULL);
        tripi_v4_moe_set_solospec_mask(moe, 0, 0, NULL, NULL, NULL);
        tripi_v4_moe_commit_spec_path(moe, acc_path, 6, 2);
        (void)tripi_v4_moe_step(moe, seq[8], 8, h_tree, 0, -1, NULL);
        tripi_v4_moe_logits(moe, h_tree, l_tree);
        float max_t_err = 0.0f;
        for (int i = 0; i < VOCAB; i++) {
            float e = fabsf(l_tree[i] - l_clean_p[i]);
            if (e > max_t_err) max_t_err = e;
        }
        EXPECT(max_t_err < 1e-4f, "loopres commit_spec_path mismatch (err=%.2e)", max_t_err);
    }

    /* 7b. B1 regression (n > bank_cap=64 prefill + get_last_x) & M1 fail-closed batch/slot checks */
    {
        int32_t seq70[70];
        for (int i = 0; i < 70; i++) seq70[i] = (i * 7 + 3) % VOCAB;
        float h_pf70[64], h_lx70[64], h_lx0[64], x_raw0[64];
        tripi_v4_moe_reset_kv(moe);
        (void)tripi_v4_moe_prefill(moe, seq70, 70, 0, h_pf70, 0);
        tripi_v4_moe_get_last_x(moe, 70, NULL, h_lx70);
        tripi_v4_moe_get_last_x(moe, 0, x_raw0, h_lx0);
        float e70 = 0.0f, e0 = 0.0f;
        for (int i = 0; i < H; i++) {
            float d1 = fabsf(h_lx70[i] - h_pf70[i]);
            float d2 = fabsf(h_lx0[i]  - h_pf70[i]);
            if (d1 > e70) e70 = d1;
            if (d2 > e0)  e0  = d2;
        }
        EXPECT(e70 < 1e-6f && e0 < 1e-6f, "B1 n=70 get_last_x mismatch (e70=%.2e e0=%.2e)", e70, e0);

        /* M1 fail-closed checks on slot/batch APIs under LoopRes */
        int32_t sids[1] = { 0 }, pos0s[1] = { 0 }, lens[1] = { 1 }, fids[1] = { 1 };
        EXPECT(tripi_v4_moe_slot_save(moe, 0, 6) < 0, "M1 slot_save must reject LoopRes");
        EXPECT(tripi_v4_moe_batch_forward(moe, 1, sids, pos0s, lens, fids, 0, NULL, NULL) < 0,
               "M1 batch_forward must reject LoopRes");
        tripi_v4_moe_clear_error(moe);

        /* Verify aux[loop_end=12] directly captures post-exit-router state (differs when exit_attn=0) */
        TriPiV4LoopResSpec lrs_noexit = lrs;
        lrs_noexit.exit_attn = 0;
        EXPECT(tripi_v4_moe_set_loopres(moe, &lrs_noexit) == 0, "loopres disable exit_attn for aux check");
        float *aux_noexit = (float *)calloc(6u * 5u * H, sizeof(float));
        tripi_v4_moe_reset_kv(moe);
        (void)tripi_v4_moe_prefill(moe, seq, 6, 0, NULL, 0);
        tripi_v4_moe_get_aux(moe, aux_noexit, 6);
        float aux12_diff = 0.0f;
        for (int i = 0; i < H; i++) {
            float d = fabsf(aux_batch[(5 * 5 + 3) * H + i] - aux_noexit[(5 * 5 + 3) * H + i]);
            if (d > aux12_diff) aux12_diff = d;
        }
        free(aux_noexit);
        EXPECT(aux12_diff > 1e-2f, "aux[loop_end=12] must reflect exit_attn output (diff=%.2e)", aux12_diff);
        EXPECT(tripi_v4_moe_set_loopres(moe, &lrs) == 0, "loopres restore Config A after exit_attn check");
    }

    /* 8. Q8_0 KV reallocation preserves all nl_mem virtual KV slots cleanly */
    {
        EXPECT(tripi_v4_moe_configure_kv(moe, 1, 0, 0) == 0, "loopres configure Q8_0 KV");
        float h_q8[64], l_q8[32];
        tripi_v4_moe_reset_kv(moe);
        (void)tripi_v4_moe_prefill(moe, seq, 6, 0, h_q8, 0);
        tripi_v4_moe_logits(moe, h_q8, l_q8);
        float max_q8_err = 0.0f;
        for (int i = 0; i < VOCAB; i++) {
            float e = fabsf(l_q8[i] - logits_batch[i]);
            if (e > max_q8_err) max_q8_err = e;
        }
        EXPECT(max_q8_err < 5e-2f, "loopres Q8_0 KV logits error too large (err=%.2e)", max_q8_err);
    }

    /* 9. Disable LoopRes cleanly shrinks virtual states back to nl */
    EXPECT(tripi_v4_moe_set_loopres(moe, NULL) == 0, "loopres disable cleanly");
    tripi_v4_moe_get_loopres_info(moe, &lri);
    EXPECT(lri.active == 0 && lri.nl_mem == NL, "loopres post-disable nl_mem=%d", lri.nl_mem);

    free(aux_batch); free(aux_step);
    tripi_v4_moe_destroy(moe);
    tripi_runtime_destroy(rt);
    free(lr_nk); free(lr_nq); free(lr_kl); free(lr_wp); free(lr_rb); free(lr_aq); free(lr_bq);
    for (int i = 0; i < n_allocs; i++) free(l_allocs[i]);
    free(l_allocs); free(layers); free(output_w); free(out_norm); free(tok_embd);
    return 0;
}

int test_six_models_architectures(void) {
    uint32_t s = 0x51600001u;
    int32_t seq[8] = { 1, 4, 2, 7, 3, 6, 0, 5 };

    /* 1. LFM3-1.7B: 7-tap ShortConv + SWA/full GQA + sandwich norms + per-head scalar gate + rope_freqs */
    {
        const int NL = 2, H = 64, NH = 4, NKV = 2, HD = 16, FF = 128, VOCAB = 32, TMAX = 32;
        const int Q_DIM = NH * HD, KV_DIM = NKV * HD;
        TriPiRuntime *rt = tq_create_rt(2, NULL);
        EXPECT(rt != NULL, "lfm3 runtime");
        float *tok_embd = (float *)calloc((size_t)VOCAB * H, sizeof(float));
        float *out_norm = (float *)calloc((size_t)H, sizeof(float));
        float *output_w = (float *)calloc((size_t)VOCAB * H, sizeof(float));
        float *rfreqs   = (float *)calloc((size_t)(HD / 2), sizeof(float));
        EXPECT(tok_embd && out_norm && output_w && rfreqs, "lfm3 alloc");
        for (int i = 0; i < VOCAB * H; i++) { tok_embd[i] = lr_test_val(++s); output_w[i] = lr_test_val(++s); }
        for (int i = 0; i < H; i++) out_norm[i] = 1.0f + 0.05f * lr_test_val(++s);
        for (int i = 0; i < HD / 4; i++) rfreqs[i] = 1.0f; /* zero-tail partial RoPE on second half */

        TriPiV4MoeLayer layers[2];
        memset(layers, 0, sizeof(layers));
        void *allocs[64];
        int na = 0;
        for (int l = 0; l < NL; l++) {
            float *an = (float *)calloc(H, sizeof(float));
            float *fn = (float *)calloc(H, sizeof(float));
            float *pan = (float *)calloc(H, sizeof(float));
            float *pfn = (float *)calloc(H, sizeof(float));
            float *wg = (float *)calloc((size_t)FF * H, sizeof(float));
            float *wu = (float *)calloc((size_t)FF * H, sizeof(float));
            float *wd = (float *)calloc((size_t)H * FF, sizeof(float));
            for (int i = 0; i < H; i++) {
                an[i] = 1.0f + 0.05f * lr_test_val(++s);
                fn[i] = 1.0f + 0.05f * lr_test_val(++s);
                pan[i] = 1.0f + 0.05f * lr_test_val(++s);
                pfn[i] = 1.0f + 0.05f * lr_test_val(++s);
            }
            for (int i = 0; i < FF * H; i++) { wg[i] = lr_test_val(++s) * 0.3f; wu[i] = lr_test_val(++s) * 0.3f; wd[i] = lr_test_val(++s) * 0.3f; }
            layers[l].attn_norm = allocs[na++] = an;
            layers[l].ffn_norm  = allocs[na++] = fn;
            layers[l].post_attn_norm = allocs[na++] = pan;
            layers[l].post_ffw_norm  = allocs[na++] = pfn;
            layers[l].is_dense_ffn = 1;
            layers[l].ff_exp = FF;
            layers[l].wgate_exps = (const uint8_t *)(allocs[na++] = wg);
            layers[l].wup_exps   = (const uint8_t *)(allocs[na++] = wu);
            layers[l].wdown_exps = (const uint8_t *)(allocs[na++] = wd);
            if (l == 0) {
                layers[l].is_conv = 1;
                float *win = (float *)calloc((size_t)(3 * H) * H, sizeof(float));
                float *wout = (float *)calloc((size_t)H * H, sizeof(float));
                float *cw = (float *)calloc((size_t)7 * H, sizeof(float));
                for (int i = 0; i < 3 * H * H; i++) win[i] = lr_test_val(++s) * 0.3f;
                for (int i = 0; i < H * H; i++)     wout[i] = lr_test_val(++s) * 0.3f;
                for (int i = 0; i < 7 * H; i++)     cw[i] = lr_test_val(++s) * 0.5f;
                layers[l].wq = (const uint8_t *)(allocs[na++] = win);
                layers[l].wo = (const uint8_t *)(allocs[na++] = wout);
                layers[l].conv_w = allocs[na++] = cw;
            } else {
                layers[l].is_conv = 0;
                layers[l].use_rope = 1;
                float *qn = (float *)calloc(HD, sizeof(float));
                float *kn = (float *)calloc(HD, sizeof(float));
                float *wq = (float *)calloc((size_t)Q_DIM * H, sizeof(float));
                float *wk = (float *)calloc((size_t)KV_DIM * H, sizeof(float));
                float *wv = (float *)calloc((size_t)KV_DIM * H, sizeof(float));
                float *wo = (float *)calloc((size_t)H * Q_DIM, sizeof(float));
                float *ag = (float *)calloc((size_t)NH * H, sizeof(float));
                for (int i = 0; i < HD; i++) { qn[i] = 1.0f; kn[i] = 1.0f; }
                for (int i = 0; i < Q_DIM * H; i++)  { wq[i] = lr_test_val(++s) * 0.3f; wo[i] = lr_test_val(++s) * 0.3f; }
                for (int i = 0; i < KV_DIM * H; i++) { wk[i] = lr_test_val(++s) * 0.3f; wv[i] = lr_test_val(++s) * 0.3f; }
                for (int i = 0; i < NH * H; i++)     ag[i] = lr_test_val(++s) * 0.5f;
                layers[l].q_norm = allocs[na++] = qn;
                layers[l].k_norm = allocs[na++] = kn;
                layers[l].wq = (const uint8_t *)(allocs[na++] = wq);
                layers[l].wk = (const uint8_t *)(allocs[na++] = wk);
                layers[l].wv = (const uint8_t *)(allocs[na++] = wv);
                layers[l].wo = (const uint8_t *)(allocs[na++] = wo);
                layers[l].wattn_gate = (const uint8_t *)(allocs[na++] = ag);
            }
        }
        TriPiV4MoeSpec sp;
        memset(&sp, 0, sizeof(sp));
        sp.nl = NL; sp.H = H; sp.NH = NH; sp.NKV = NKV; sp.HD = HD; sp.FF = FF;
        sp.vocab = VOCAB; sp.tmax = TMAX;
        sp.rope_type = 1; sp.attn_q_gated = 3; sp.shortconv_l_cache = 7;
        sp.eps = 1e-5f; sp.rope_theta = 100000.0f;
        sp.rope_freq_factors = rfreqs;
        sp.tok_embd = (const uint8_t *)tok_embd; sp.out_norm = out_norm;
        sp.output_w = (const uint8_t *)output_w; sp.layers = layers;
        TriPiV4Moe *moe = NULL;
        EXPECT(tripi_v4_moe_create(rt, &sp, &moe) == 0 && moe != NULL, "lfm3 init");
        float hb[64], hs[64], lb[32], ls[32];
        tripi_v4_moe_reset_kv(moe);
        (void)tripi_v4_moe_prefill(moe, seq, 8, 0, hb, 0);
        tripi_v4_moe_logits(moe, hb, lb);
        tripi_v4_moe_reset_kv(moe);
        for (int t = 0; t < 8; t++) (void)tripi_v4_moe_step(moe, seq[t], t, hs, 0, -1, NULL);
        tripi_v4_moe_logits(moe, hs, ls);
        float err = 0.0f;
        for (int i = 0; i < VOCAB; i++) { float e = fabsf(lb[i] - ls[i]); if (e > err) err = e; }
        EXPECT(err < 1e-4f, "lfm3 7-tap/sandwich/scalar-gate prefill-vs-step err=%.2e", err);
        tripi_v4_moe_destroy(moe);
        tripi_runtime_destroy(rt);
        for (int i = 0; i < na; i++) free(allocs[i]);
        free(rfreqs); free(output_w); free(out_norm); free(tok_embd);
    }

    /* 2. Nanbeige4.3-3B (num_loops=2 + inter-loop norm) & Matilda Quokka 1 (F32 affine Relay) */
    {
        const int NL = 2, H = 64, NH = 4, NKV = 2, HD = 16, FF = 128, VOCAB = 32, TMAX = 32;
        const int Q_DIM = NH * HD, KV_DIM = NKV * HD;
        TriPiRuntime *rt = tq_create_rt(2, NULL);
        EXPECT(rt != NULL, "nb/qk runtime");
        float *tok_embd = (float *)calloc((size_t)VOCAB * H, sizeof(float));
        float *out_norm = (float *)calloc((size_t)H, sizeof(float));
        float *output_w = (float *)calloc((size_t)VOCAB * H, sizeof(float));
        float *relay_w  = (float *)calloc((size_t)H * H, sizeof(float));
        float *relay_b  = (float *)calloc((size_t)H, sizeof(float));
        EXPECT(tok_embd && out_norm && output_w && relay_w && relay_b, "nb/qk alloc");
        for (int i = 0; i < VOCAB * H; i++) { tok_embd[i] = lr_test_val(++s); output_w[i] = lr_test_val(++s); }
        for (int i = 0; i < H; i++) { out_norm[i] = 1.0f + 0.05f * lr_test_val(++s); relay_b[i] = lr_test_val(++s) * 0.2f; }
        for (int i = 0; i < H * H; i++) relay_w[i] = lr_test_val(++s) * 0.35f;

        TriPiV4MoeLayer layers[2];
        memset(layers, 0, sizeof(layers));
        void *allocs[64];
        int na = 0;
        for (int l = 0; l < NL; l++) {
            float *an = (float *)calloc(H, sizeof(float));
            float *fn = (float *)calloc(H, sizeof(float));
            float *wq = (float *)calloc((size_t)Q_DIM * H, sizeof(float));
            float *wk = (float *)calloc((size_t)KV_DIM * H, sizeof(float));
            float *wv = (float *)calloc((size_t)KV_DIM * H, sizeof(float));
            float *wo = (float *)calloc((size_t)H * Q_DIM, sizeof(float));
            float *wg = (float *)calloc((size_t)FF * H, sizeof(float));
            float *wu = (float *)calloc((size_t)FF * H, sizeof(float));
            float *wd = (float *)calloc((size_t)H * FF, sizeof(float));
            for (int i = 0; i < H; i++) { an[i] = 1.0f; fn[i] = 1.0f; }
            for (int i = 0; i < Q_DIM * H; i++)  { wq[i] = lr_test_val(++s) * 0.3f; wo[i] = lr_test_val(++s) * 0.3f; }
            for (int i = 0; i < KV_DIM * H; i++) { wk[i] = lr_test_val(++s) * 0.3f; wv[i] = lr_test_val(++s) * 0.3f; }
            for (int i = 0; i < FF * H; i++)     { wg[i] = lr_test_val(++s) * 0.3f; wu[i] = lr_test_val(++s) * 0.3f; wd[i] = lr_test_val(++s) * 0.3f; }
            layers[l].attn_norm = allocs[na++] = an;
            layers[l].ffn_norm  = allocs[na++] = fn;
            layers[l].use_rope = 1;
            layers[l].is_dense_ffn = 1;
            layers[l].ff_exp = FF;
            layers[l].wq = (const uint8_t *)(allocs[na++] = wq);
            layers[l].wk = (const uint8_t *)(allocs[na++] = wk);
            layers[l].wv = (const uint8_t *)(allocs[na++] = wv);
            layers[l].wo = (const uint8_t *)(allocs[na++] = wo);
            layers[l].wgate_exps = (const uint8_t *)(allocs[na++] = wg);
            layers[l].wup_exps   = (const uint8_t *)(allocs[na++] = wu);
            layers[l].wdown_exps = (const uint8_t *)(allocs[na++] = wd);
        }

        /* 2a. Nanbeige 2-loop with inter-loop norm and NORM RoPE */
        TriPiV4MoeSpec sp;
        memset(&sp, 0, sizeof(sp));
        sp.nl = NL; sp.H = H; sp.NH = NH; sp.NKV = NKV; sp.HD = HD; sp.FF = FF;
        sp.vocab = VOCAB; sp.tmax = TMAX;
        sp.rope_type = 0; sp.num_loops = 2; sp.skip_loop_final_norm = 0;
        sp.eps = 1e-6f; sp.rope_theta = 1000000.0f;
        sp.tok_embd = (const uint8_t *)tok_embd; sp.out_norm = out_norm;
        sp.output_w = (const uint8_t *)output_w; sp.layers = layers;
        TriPiV4Moe *moe = NULL;
        EXPECT(tripi_v4_moe_create(rt, &sp, &moe) == 0 && moe != NULL, "nanbeige 2-loop init");
        EXPECT(tripi_v4_moe_num_loops(moe) == 2 && tripi_v4_moe_skip_loop_final_norm(moe) == 0, "nanbeige loop accessors");
        float hb[64], hs[64], lb[32], ls[32], l_norelay[32];
        tripi_v4_moe_reset_kv(moe);
        (void)tripi_v4_moe_prefill(moe, seq, 6, 0, hb, 0);
        tripi_v4_moe_logits(moe, hb, lb);
        tripi_v4_moe_reset_kv(moe);
        for (int t = 0; t < 6; t++) (void)tripi_v4_moe_step(moe, seq[t], t, hs, 0, -1, NULL);
        tripi_v4_moe_logits(moe, hs, ls);
        float err = 0.0f;
        for (int i = 0; i < VOCAB; i++) { float e = fabsf(lb[i] - ls[i]); if (e > err) err = e; }
        EXPECT(err < 1e-4f, "nanbeige 2-loop prefill-vs-step err=%.2e", err);
        tripi_v4_moe_destroy(moe);
        moe = NULL;

        /* 2b. Quokka F32 Relay after layer 0 */
        sp.num_loops = 1; sp.rope_type = 1; sp.relay_w = NULL; sp.relay_b = NULL;
        EXPECT(tripi_v4_moe_create(rt, &sp, &moe) == 0 && moe != NULL, "quokka no-relay init");
        tripi_v4_moe_reset_kv(moe);
        (void)tripi_v4_moe_prefill(moe, seq, 6, 0, hb, 0);
        tripi_v4_moe_logits(moe, hb, l_norelay);
        tripi_v4_moe_destroy(moe);
        moe = NULL;

        sp.relay_after_layer = 0; sp.relay_w = (const uint8_t *)relay_w; sp.relay_type = 0; sp.relay_b = relay_b;
        EXPECT(tripi_v4_moe_create(rt, &sp, &moe) == 0 && moe != NULL, "quokka relay init");
        tripi_v4_moe_reset_kv(moe);
        (void)tripi_v4_moe_prefill(moe, seq, 6, 0, hb, 0);
        tripi_v4_moe_logits(moe, hb, lb);
        tripi_v4_moe_reset_kv(moe);
        for (int t = 0; t < 6; t++) (void)tripi_v4_moe_step(moe, seq[t], t, hs, 0, -1, NULL);
        tripi_v4_moe_logits(moe, hs, ls);
        err = 0.0f;
        float rdiff = 0.0f;
        for (int i = 0; i < VOCAB; i++) {
            float e = fabsf(lb[i] - ls[i]); if (e > err) err = e;
            float d = fabsf(lb[i] - l_norelay[i]); if (d > rdiff) rdiff = d;
        }
        EXPECT(err < 1e-4f, "quokka relay prefill-vs-step err=%.2e", err);
        EXPECT(rdiff > 1e-2f, "quokka relay must modify logits (diff=%.2e)", rdiff);
        tripi_v4_moe_destroy(moe);
        tripi_runtime_destroy(rt);
        for (int i = 0; i < na; i++) free(allocs[i]);
        free(relay_b); free(relay_w); free(output_w); free(out_norm); free(tok_embd);
    }

    /* 3. ZAYA1.5-8B-Diffusion: CCA + res_scale + nonlinear EDA router + skip expert + single_forward canvas commit */
    {
        const int NL = 2, H = 64, NH = 4, NKV = 2, HD = 16, NE = 4, TOPK = 1, FF = 64, R = 16, VOCAB = 32, TMAX = 32;
        const int Q_DIM = NH * HD, KV_DIM = NKV * HD, N_QK = (NH + NKV) * HD;
        TriPiRuntime *rt = tq_create_rt(2, NULL);
        EXPECT(rt != NULL, "zaya runtime");
        float *tok_embd = (float *)calloc((size_t)VOCAB * H, sizeof(float));
        float *out_norm = (float *)calloc((size_t)H, sizeof(float));
        float *output_w = (float *)calloc((size_t)VOCAB * H, sizeof(float));
        float *rs_in_w  = (float *)calloc((size_t)H, sizeof(float));
        float *rs_in_b  = (float *)calloc((size_t)H, sizeof(float));
        EXPECT(tok_embd && out_norm && output_w && rs_in_w && rs_in_b, "zaya alloc");
        for (int i = 0; i < VOCAB * H; i++) { tok_embd[i] = lr_test_val(++s); output_w[i] = lr_test_val(++s); }
        for (int i = 0; i < H; i++) { out_norm[i] = 1.0f; rs_in_w[i] = 0.9f + 0.1f * lr_test_val(++s); rs_in_b[i] = 0.05f * lr_test_val(++s); }

        TriPiV4MoeLayer layers[2];
        memset(layers, 0, sizeof(layers));
        void *allocs[128];
        int na = 0;
        for (int l = 0; l < NL; l++) {
            float *an = (float *)calloc(H, sizeof(float));
            float *fn = (float *)calloc(H, sizeof(float));
            float *wq = (float *)calloc((size_t)Q_DIM * H, sizeof(float));
            float *wk = (float *)calloc((size_t)KV_DIM * H, sizeof(float));
            float *wv = (float *)calloc((size_t)KV_DIM * H, sizeof(float));
            float *wo = (float *)calloc((size_t)H * Q_DIM, sizeof(float));
            float *dw = (float *)calloc((size_t)2 * N_QK, sizeof(float));
            float *dwb = (float *)calloc((size_t)N_QK, sizeof(float));
            float *gw = (float *)calloc((size_t)2 * (NH + NKV) * HD * HD, sizeof(float));
            float *gb = (float *)calloc((size_t)N_QK, sizeof(float));
            float *ct = (float *)calloc((size_t)NKV, sizeof(float));
            float *ahs = (float *)calloc(H, sizeof(float));
            float *ars = (float *)calloc(H, sizeof(float));
            float *arb = (float *)calloc(H, sizeof(float));
            float *fhs = (float *)calloc(H, sizeof(float));
            float *frs = (float *)calloc(H, sizeof(float));
            float *frb = (float *)calloc(H, sizeof(float));
            float *rw  = (float *)calloc((size_t)R * H, sizeof(float));
            float *rib = (float *)calloc(R, sizeof(float));
            float *red = (l > 0) ? (float *)calloc(R, sizeof(float)) : NULL;
            float *rn  = (float *)calloc(R, sizeof(float));
            float *fc1 = (float *)calloc((size_t)R * R, sizeof(float));
            float *fc1b = (float *)calloc(R, sizeof(float));
            float *fc2 = (float *)calloc((size_t)R * R, sizeof(float));
            float *fc2b = (float *)calloc(R, sizeof(float));
            float *rout = (float *)calloc((size_t)(NE + 1) * R, sizeof(float));
            float *rbias = (float *)calloc((size_t)(NE + 1), sizeof(float));
            float *wg = (float *)calloc((size_t)NE * FF * H, sizeof(float));
            float *wu = (float *)calloc((size_t)NE * FF * H, sizeof(float));
            float *wd = (float *)calloc((size_t)NE * H * FF, sizeof(float));
            for (int i = 0; i < H; i++) {
                an[i] = 1.0f; fn[i] = 1.0f;
                ahs[i] = 0.8f; ars[i] = 0.9f; arb[i] = 0.01f * lr_test_val(++s);
                fhs[i] = 0.8f; frs[i] = 0.9f; frb[i] = 0.01f * lr_test_val(++s);
            }
            for (int i = 0; i < Q_DIM * H; i++)  { wq[i] = lr_test_val(++s) * 0.3f; wo[i] = lr_test_val(++s) * 0.3f; }
            for (int i = 0; i < KV_DIM * H; i++) { wk[i] = lr_test_val(++s) * 0.3f; wv[i] = lr_test_val(++s) * 0.3f; }
            for (int i = 0; i < 2 * N_QK; i++)   dw[i] = lr_test_val(++s) * 0.4f;
            for (int i = 0; i < N_QK; i++)       { dwb[i] = lr_test_val(++s) * 0.1f; gb[i] = lr_test_val(++s) * 0.1f; }
            for (int i = 0; i < 2 * (NH + NKV) * HD * HD; i++) gw[i] = lr_test_val(++s) * 0.2f;
            for (int i = 0; i < NKV; i++)        ct[i] = 1.0f + 0.1f * (float)i;
            for (int i = 0; i < R * H; i++)      rw[i] = lr_test_val(++s) * 0.3f;
            for (int i = 0; i < R; i++)          { rib[i] = lr_test_val(++s) * 0.1f; rn[i] = 1.0f; fc1b[i] = 0.05f; fc2b[i] = 0.05f; if (red) red[i] = 0.5f; }
            for (int i = 0; i < R * R; i++)      { fc1[i] = lr_test_val(++s) * 0.3f; fc2[i] = lr_test_val(++s) * 0.3f; }
            for (int i = 0; i < (NE + 1) * R; i++) rout[i] = lr_test_val(++s) * 0.3f;
            if (l == 1) rbias[NE] = 5.0f; /* Force skip-expert class on layer 1 */
            for (int i = 0; i < NE * FF * H; i++) { wg[i] = lr_test_val(++s) * 0.3f; wu[i] = lr_test_val(++s) * 0.3f; wd[i] = lr_test_val(++s) * 0.3f; }

            layers[l].attn_norm = allocs[na++] = an; layers[l].ffn_norm = allocs[na++] = fn;
            layers[l].is_conv = 3; layers[l].use_rope = 1; layers[l].ff_exp = FF;
            layers[l].wq = (const uint8_t *)(allocs[na++] = wq); layers[l].wk = (const uint8_t *)(allocs[na++] = wk);
            layers[l].wv = (const uint8_t *)(allocs[na++] = wv); layers[l].wo = (const uint8_t *)(allocs[na++] = wo);
            layers[l].conv_w = allocs[na++] = dw; layers[l].cca_conv_dw_b = allocs[na++] = dwb;
            layers[l].cca_conv_grp_w = allocs[na++] = gw; layers[l].cca_conv_grp_b = allocs[na++] = gb;
            layers[l].cca_temp = allocs[na++] = ct;
            layers[l].attn_res_hs = allocs[na++] = ahs; layers[l].attn_res_s = allocs[na++] = ars; layers[l].attn_res_b = allocs[na++] = arb;
            layers[l].ffn_res_hs  = allocs[na++] = fhs; layers[l].ffn_res_s  = allocs[na++] = frs; layers[l].ffn_res_b  = allocs[na++] = frb;
            layers[l].router_w = allocs[na++] = rw; layers[l].router_inp_b = allocs[na++] = rib;
            if (red) layers[l].router_eda = allocs[na++] = red;
            layers[l].router_norm = allocs[na++] = rn;
            layers[l].router_fc1_w = allocs[na++] = fc1; layers[l].router_fc1_b = allocs[na++] = fc1b;
            layers[l].router_fc2_w = allocs[na++] = fc2; layers[l].router_fc2_b = allocs[na++] = fc2b;
            layers[l].router_out_w = allocs[na++] = rout; layers[l].router_bias = allocs[na++] = rbias;
            layers[l].wgate_exps = (const uint8_t *)(allocs[na++] = wg);
            layers[l].wup_exps   = (const uint8_t *)(allocs[na++] = wu);
            layers[l].wdown_exps = (const uint8_t *)(allocs[na++] = wd);
            layers[l].gate_stride = (uint64_t)FF * H * sizeof(float);
            layers[l].up_stride   = (uint64_t)FF * H * sizeof(float);
            layers[l].down_stride = (uint64_t)H * FF * sizeof(float);
        }
        TriPiV4MoeSpec sp;
        memset(&sp, 0, sizeof(sp));
        sp.nl = NL; sp.H = H; sp.NH = NH; sp.NKV = NKV; sp.HD = HD; sp.NE = NE; sp.TOPK = TOPK; sp.FF = FF;
        sp.vocab = VOCAB; sp.tmax = TMAX;
        sp.rope_type = 1; sp.rope_dim = 8; sp.router_type = 1; sp.router_hidden = R;
        sp.eps = 1e-5f; sp.rope_theta = 10000.0f;
        sp.res_scale_in_w = rs_in_w; sp.res_scale_in_b = rs_in_b;
        sp.tok_embd = (const uint8_t *)tok_embd; sp.out_norm = out_norm;
        sp.output_w = (const uint8_t *)output_w; sp.layers = layers;
        TriPiV4Moe *moe = NULL;
        EXPECT(tripi_v4_moe_create(rt, &sp, &moe) == 0 && moe != NULL, "zaya1 init");

        /* 3a. Prefill vs step-by-step AR parity */
        float hb[64], hs[64], lb[32], ls[32];
        tripi_v4_moe_reset_kv(moe);
        (void)tripi_v4_moe_prefill(moe, seq, 6, 0, hb, 0);
        tripi_v4_moe_logits(moe, hb, lb);
        tripi_v4_moe_reset_kv(moe);
        for (int t = 0; t < 6; t++) (void)tripi_v4_moe_step(moe, seq[t], t, hs, 0, -1, NULL);
        tripi_v4_moe_logits(moe, hs, ls);
        float err = 0.0f;
        for (int i = 0; i < VOCAB; i++) { float e = fabsf(lb[i] - ls[i]); if (e > err) err = e; }
        EXPECT(err < 1e-4f, "zaya1 CCA+EDA prefill-vs-step err=%.2e", err);

        /* 3b. single_forward canvas isolation + CCA commit matches exact AR */
        float h_ar6[64], h_ar7[64], l_ar6[32], l_ar7[32];
        tripi_v4_moe_reset_kv(moe);
        for (int t = 0; t < 4; t++) (void)tripi_v4_moe_step(moe, seq[t], t, hs, 0, -1, NULL);
        (void)tripi_v4_moe_step(moe, seq[4], 4, hs, 0, -1, NULL);
        (void)tripi_v4_moe_step(moe, seq[5], 5, h_ar6, 0, -1, NULL);
        tripi_v4_moe_logits(moe, h_ar6, l_ar6);
        (void)tripi_v4_moe_step(moe, seq[6], 6, h_ar7, 0, -1, NULL);
        tripi_v4_moe_logits(moe, h_ar7, l_ar7);

        tripi_v4_moe_reset_kv(moe);
        (void)tripi_v4_moe_prefill(moe, seq, 4, 0, hs, 0);
        int32_t sf_toks[7] = { seq[4], seq[5], 31, 4, 4, 4, 4 };
        int32_t sf_pos[7]  = { 0, 1, 2, 1, 2, 3, 4 }; /* Relative offsets from pos0=4 */
        uint8_t bm[49];
        memset(bm, 0, sizeof(bm));
        for (int i = 0; i < 3; i++) for (int j = 0; j <= i; j++) bm[i * 7 + j] = 1;
        for (int i = 3; i < 7; i++) { bm[i * 7 + 0] = 1; for (int j = 3; j < 7; j++) bm[i * 7 + j] = 1; }
        tripi_v4_moe_set_solospec_mask(moe, 2, 7, bm, sf_pos, NULL);
        tripi_v4_moe_set_zaya_canvas(moe, 3, 4, 0);
        (void)tripi_v4_moe_prefill(moe, sf_toks, 7, 4, NULL, 0);
        tripi_v4_moe_set_zaya_canvas(moe, 0, 0, 0);
        tripi_v4_moe_set_solospec_mask(moe, 0, 0, NULL, NULL, NULL);
        float h_sf[7 * 64], l_sf5[32], h_sf6[64], l_sf6[32];
        tripi_v4_moe_get_all_h_norm(moe, 7, h_sf);
        tripi_v4_moe_logits(moe, h_sf + 1 * H, l_sf5);
        /* Commit 2 accepted verify rows (seq[4], seq[5]) then advance seq[6] at pos=6 */
        tripi_v4_moe_zaya_commit_cca(moe, 2);
        (void)tripi_v4_moe_step(moe, seq[6], 6, h_sf6, 0, -1, NULL);
        tripi_v4_moe_logits(moe, h_sf6, l_sf6);
        float e_sf5 = 0.0f, e_sf6 = 0.0f;
        for (int i = 0; i < VOCAB; i++) {
            float d5 = fabsf(l_sf5[i] - l_ar6[i]); if (d5 > e_sf5) e_sf5 = d5;
            float d6 = fabsf(l_sf6[i] - l_ar7[i]); if (d6 > e_sf6) e_sf6 = d6;
        }
        EXPECT(e_sf5 < 1e-4f && e_sf6 < 1e-4f, "zaya1 single_forward canvas/commit parity err=(%.2e, %.2e)", e_sf5, e_sf6);

        tripi_v4_moe_destroy(moe);
        tripi_runtime_destroy(rt);
        for (int i = 0; i < na; i++) free(allocs[i]);
        free(rs_in_b); free(rs_in_w); free(output_w); free(out_norm); free(tok_embd);
    }

    /* 4. FLUNG-8B TextDiT synthetic lifecycle + Q5_1/Q4_1 dequant + deterministic generation */
    {
        const int NL = 2, H = 64, FF = 128, NH = 2, NKV = 2, HD = 32, VOCAB = 32, TD = 32, BLK = 8;
        TriPiFlungSpec fsp;
        tripi_flung_spec_default(&fsp);
        fsp.nl = NL; fsp.H = H; fsp.FF = FF; fsp.NH = NH; fsp.NKV = NKV; fsp.HD = HD;
        fsp.vocab = VOCAB; fsp.max_context = 64; fsp.max_kv = 64; fsp.time_embed_dim = TD;
        fsp.block_size = BLK; fsp.default_steps = 4; fsp.default_stable_stop = 2;
        fsp.eos_id = 30; fsp.eot_id = 31; fsp.n_threads = 2; fsp.prepack_weights = 0;

        void *fa[96];
        int nfa = 0;
#define FALLOC(n_el, sc) ({ \
    float *_p = (float *)calloc((size_t)(n_el), sizeof(float)); \
    for (int _i = 0; _i < (n_el); _i++) _p[_i] = lr_test_val(++s) * (sc); \
    fa[nfa++] = _p; _p; })
        float *te = FALLOC(VOCAB * H, 0.5f);
        float *scw = FALLOC(H * 2 * H, 0.2f), *scb = FALLOC(H, 0.05f);
        float *tiw = FALLOC(H * TD, 0.2f), *tib = FALLOC(H, 0.05f);
        float *tow = FALLOC(H * H, 0.2f), *tob = FALLOC(H, 0.05f);
        float *triw = FALLOC(H * TD, 0.2f), *trib = FALLOC(H, 0.05f);
        float *trow = FALLOC(H * H, 0.2f), *trob = FALLOC(H, 0.05f);
        float *fhw = FALLOC(H * H, 0.2f), *fhb = FALLOC(H, 0.05f);
        float *ow  = FALLOC(VOCAB * H, 0.2f), *ob = FALLOC(VOCAB, 0.05f);
        fsp.tok_embd       = (TriPiFlungTensor){ .ptr = (const uint8_t *)te,   .nbytes = (uint64_t)VOCAB * H * 4u,  .ggml_type = 0 };
        fsp.self_cond_w    = (TriPiFlungTensor){ .ptr = (const uint8_t *)scw,  .nbytes = (uint64_t)H * 2 * H * 4u,  .ggml_type = 0 }; fsp.self_cond_b    = scb;
        fsp.time_in_w      = (TriPiFlungTensor){ .ptr = (const uint8_t *)tiw,  .nbytes = (uint64_t)H * TD * 4u,     .ggml_type = 0 }; fsp.time_in_b      = tib;
        fsp.time_out_w     = (TriPiFlungTensor){ .ptr = (const uint8_t *)tow,  .nbytes = (uint64_t)H * H * 4u,      .ggml_type = 0 }; fsp.time_out_b     = tob;
        fsp.time_ref_in_w  = (TriPiFlungTensor){ .ptr = (const uint8_t *)triw, .nbytes = (uint64_t)H * TD * 4u,     .ggml_type = 0 }; fsp.time_ref_in_b  = trib;
        fsp.time_ref_out_w = (TriPiFlungTensor){ .ptr = (const uint8_t *)trow, .nbytes = (uint64_t)H * H * 4u,      .ggml_type = 0 }; fsp.time_ref_out_b = trob;
        fsp.flow_head_w    = (TriPiFlungTensor){ .ptr = (const uint8_t *)fhw,  .nbytes = (uint64_t)H * H * 4u,      .ggml_type = 0 }; fsp.flow_head_b    = fhb;
        fsp.output_w       = (TriPiFlungTensor){ .ptr = (const uint8_t *)ow,   .nbytes = (uint64_t)VOCAB * H * 4u,  .ggml_type = 0 }; fsp.output_b       = ob;

        TriPiFlungLayerSpec fl[2];
        memset(fl, 0, sizeof(fl));
        for (int l = 0; l < NL; l++) {
            float *am = FALLOC(3 * H * H, 0.2f), *fm = FALLOC(3 * H * H, 0.2f);
            float *qkv = FALLOC(3 * H * H, 0.2f), *ao = FALLOC(H * H, 0.2f);
            float *fu = FALLOC(2 * FF * H, 0.2f), *fd = FALLOC(H * FF, 0.2f);
            float *qn = FALLOC(HD, 0.05f), *kn = FALLOC(HD, 0.05f);
            for (int i = 0; i < HD; i++) { qn[i] += 1.0f; kn[i] += 1.0f; }
            fl[l].attn_mod    = (TriPiFlungTensor){ .ptr = (const uint8_t *)am,  .nbytes = (uint64_t)3 * H * H * 4u,  .ggml_type = 0 };
            fl[l].ffn_mod     = (TriPiFlungTensor){ .ptr = (const uint8_t *)fm,  .nbytes = (uint64_t)3 * H * H * 4u,  .ggml_type = 0 };
            fl[l].attn_qkv    = (TriPiFlungTensor){ .ptr = (const uint8_t *)qkv, .nbytes = (uint64_t)3 * H * H * 4u,  .ggml_type = 0 };
            fl[l].attn_output = (TriPiFlungTensor){ .ptr = (const uint8_t *)ao,  .nbytes = (uint64_t)H * H * 4u,      .ggml_type = 0 };
            fl[l].ffn_up      = (TriPiFlungTensor){ .ptr = (const uint8_t *)fu,  .nbytes = (uint64_t)2 * FF * H * 4u, .ggml_type = 0 };
            fl[l].ffn_down    = (TriPiFlungTensor){ .ptr = (const uint8_t *)fd,  .nbytes = (uint64_t)H * FF * 4u,     .ggml_type = 0 };
            fl[l].q_norm = qn; fl[l].k_norm = kn;
        }
#undef FALLOC
        fsp.layers = fl;
        char ferr[256] = {0};
        TriPiFlung *flung = tripi_flung_create(&fsp, ferr, sizeof(ferr));
        EXPECT(flung != NULL, "flung create failed: %s", ferr);
        TriPiFlungGenParams fgp;
        tripi_flung_gen_params_default(&fgp);
        fgp.max_new_tokens = 8; fgp.steps = 4; fgp.stable_stop = 2; fgp.seed = 1973;
        int32_t out1[16], out2[16];
        int n1 = 0, n2 = 0;
        TriPiFlungStats st1, st2;
        EXPECT(tripi_flung_generate(flung, seq, 4, &fgp, NULL, NULL, NULL, out1, 16, &n1, &st1) == 0, "flung gen1");
        EXPECT(tripi_flung_generate(flung, seq, 4, &fgp, NULL, NULL, NULL, out2, 16, &n2, &st2) == 0, "flung gen2");
        EXPECT(n1 > 0 && n1 == n2 && memcmp(out1, out2, (size_t)n1 * sizeof(int32_t)) == 0,
               "flung deterministic generation parity (n1=%d n2=%d)", n1, n2);
        tripi_flung_destroy(flung);
        for (int i = 0; i < nfa; i++) free(fa[i]);

        /* Verify Q5_1 (type 7) and Q4_1 (type 3) dequantizers */
        uint8_t q51[24] = {0};
        uint16_t one_f16 = 0x3C00u, half_f16 = 0x3800u; /* d=1.0, m=0.5 */
        memcpy(q51, &one_f16, 2); memcpy(q51 + 2, &half_f16, 2);
        uint32_t qh_bits = (1u << 0) | (1u << 16); /* +16 on elem 0 and elem 16 */
        memcpy(q51 + 4, &qh_bits, 4);
        q51[8] = 0x23u; /* lo=3 (+16=19), hi=2 (+16=18) */
        float dq[32];
        tripi_v4_dequant_rows_f32(NULL, q51, 7, (const int32_t[]){0}, 1, 32, dq);
        EXPECT(fabsf(dq[0] - 19.5f) < 1e-4f && fabsf(dq[16] - 18.5f) < 1e-4f && fabsf(dq[1] - 0.5f) < 1e-4f,
               "Q5_1 dequant mismatch: dq[0]=%.2f dq[16]=%.2f dq[1]=%.2f", dq[0], dq[16], dq[1]);
    }

    /* 5. Gemma-4 E4B TNPU0004 (Nemotron-3.5-Bolt-E4B) header validation & fail-closed rejection */
    {
        size_t bsz = sizeof(TriPiG4BundleHeaderV4) + 256u;
        uint8_t *buf = (uint8_t *)calloc(1, bsz);
        EXPECT(buf != NULL, "tnpu0004 alloc");
        TriPiG4BundleHeaderV4 *h = (TriPiG4BundleHeaderV4 *)buf;
        memcpy(h->magic, "TNPU0004", 8);
        h->version = 1u; h->header_bytes = sizeof(TriPiG4BundleHeaderV4);
        h->nl = 42; h->H = 2560; h->PLE = 256; h->vocab = 262144;
        h->n_kv_layers = 24; h->n_aux_layers = 5;
        h->NH = 8; h->NKV = 2; h->FF = 10240; h->ff_double_wide = 0;
        h->own_lim = 24; h->swa_stride = 6; h->kv_src_swa = 22; h->kv_src_glob = 23;
        h->vsame_glob = 0; h->w_swa = 512; h->hd_swa = 256; h->hd_glob = 512; h->max_ctx = 131072;
        h->final_logit_softcap = 30.0f;
        h->n_bufs = 1; h->n_graphs = 1; h->n_jobs = 1;
        h->off_bufs = sizeof(TriPiG4BundleHeaderV4);
        h->off_relocs = h->off_bufs + sizeof(TriPiNpuBufDesc);
        h->off_graphs = h->off_relocs;
        h->off_jobs = h->off_graphs + sizeof(TriPiG4GraphDesc);
        h->off_patches = h->off_jobs + sizeof(TriPiNpuJobDesc);
        h->off_chain_steps = h->off_patches;
        h->off_payload = h->off_chain_steps;
        h->bid_x_in = 0; h->bid_h_out = 0; h->bid_x_l14 = 0;
        h->bid_ple_in = 0; h->bid_req_lines = 0; h->bid_ack_word = 0; h->bid_head_out = 0;
        h->bid_gm = -1; h->preload_tcb_bid = -1;
        for (int i = 0; i < TRIPI_NPU_G4_MAX_KV_LAYERS; i++) { h->bid_kv_k[i] = (i < 24) ? 0 : -1; h->bid_kv_v[i] = (i < 24) ? 0 : -1; }
        for (int i = 0; i < 8; i++) { h->bid_aux[i] = (i < 5) ? 0 : -1; h->aux_layers[i] = (i < 5) ? (5 + i * 6) : -1; }
        TriPiNpuBufDesc *bd = (TriPiNpuBufDesc *)(buf + h->off_bufs);
        bd->nbytes = 4096;
        TriPiG4GraphDesc *gd = (TriPiG4GraphDesc *)(buf + h->off_graphs);
        gd->kind = TRIPI_G4_GRAPH_FULL_35L; gd->real_m = 1; gd->job_first = 0; gd->n_jobs = 1;
        TriPiNpuJobDesc *jd = (TriPiNpuJobDesc *)(buf + h->off_jobs);
        jd->tcb_bid = 0; jd->tcb_off = 0; jd->ntasks = 1;

        TriPiG4BundleHeaderV4 out_h;
        char err[256] = {0};
        EXPECT(tripi_npu_g4_validate_buffer_v4(buf, bsz, &out_h, err, sizeof(err)) == 0,
               "valid TNPU0004 E4B rejected: %s", err);
        EXPECT(out_h.nl == 42 && out_h.H == 2560 && out_h.FF == 10240 && out_h.own_lim == 24 &&
               out_h.vsame_glob == 0 && fabsf(out_h.final_logit_softcap - 30.0f) < 1e-5f,
               "TNPU0004 parsed E4B geometry mismatch");
        /* Fail-closed checks */
        h->own_lim = 45; /* > nl */
        EXPECT(tripi_npu_g4_validate_buffer_v4(buf, bsz, &out_h, err, sizeof(err)) != 0,
               "TNPU0004 must reject own_lim > nl");
        h->own_lim = 24;
        h->header_bytes = 128; /* truncated header_bytes */
        EXPECT(tripi_npu_g4_validate_buffer_v4(buf, bsz, &out_h, err, sizeof(err)) != 0,
               "TNPU0004 must reject invalid header_bytes");
        free(buf);
    }
    return 0;
}

/* refactor: kernels */
int test_bfmmla_4rows_m8(void) {
#ifdef __ARM_FEATURE_BF16_VECTOR_ARITHMETIC
    const int nk4_cases[] = { 0, 1, 2, 3, 4, 5, 7, 8, 9 };
    const size_t n_nk4 = sizeof(nk4_cases) / sizeof(nk4_cases[0]);
    for (size_t ci = 0; ci < n_nk4; ci++) {
        const int nk4 = nk4_cases[ci];
        const int K = nk4 * 4;
        uint16_t w_u16[4][36];
        uint16_t xp_u16[4 * 9 * 8];
        memset(w_u16, 0, sizeof(w_u16));
        memset(xp_u16, 0, sizeof(xp_u16));
        for (int r = 0; r < 4; r++) {
            for (int k = 0; k < K; k++) {
                float v = (float)(((r + 1) * 3 + (k % 7) - 3)) * 0.25f;
                uint32_t bits;
                memcpy(&bits, &v, sizeof(bits));
                w_u16[r][k] = (uint16_t)(bits >> 16);
            }
        }
        for (int mp = 0; mp < 4; mp++) {
            for (int g = 0; g < nk4; g++) {
                for (int lane = 0; lane < 2; lane++) {
                    int m = mp * 2 + lane;
                    for (int j = 0; j < 4; j++) {
                        int k = g * 4 + j;
                        float v = (float)(((m + 1) * 5 - (k % 5) - 2)) * 0.5f;
                        uint32_t bits;
                        memcpy(&bits, &v, sizeof(bits));
                        xp_u16[(mp * nk4 + g) * 8 + lane * 4 + j] = (uint16_t)(bits >> 16);
                    }
                }
            }
        }
        for (int mpairs = 1; mpairs <= 4; mpairs++) {
            const float sentinel = -1234.5f;
            float out[4][8];
            for (int r = 0; r < 4; r++) {
                for (int m = 0; m < 8; m++) out[r][m] = sentinel;
            }
            tripi_bfmmla_4rows_m8(
                (const bfloat16_t *)w_u16[0], (const bfloat16_t *)w_u16[1],
                (const bfloat16_t *)w_u16[2], (const bfloat16_t *)w_u16[3],
                (const bfloat16_t *)xp_u16, nk4, mpairs,
                out[0], out[1], out[2], out[3]
            );
            for (int r = 0; r < 4; r++) {
                for (int m = 0; m < mpairs * 2; m++) {
                    int mp = m / 2;
                    int lane = m & 1;
                    float ref = 0.0f;
                    for (int g = 0; g < nk4; g++) {
                        for (int j = 0; j < 4; j++) {
                            uint32_t wb = (uint32_t)w_u16[r][g * 4 + j] << 16;
                            uint32_t xb = (uint32_t)xp_u16[(mp * nk4 + g) * 8 + lane * 4 + j] << 16;
                            float wf, xf;
                            memcpy(&wf, &wb, sizeof(wf));
                            memcpy(&xf, &xb, sizeof(xf));
                            ref += wf * xf;
                        }
                    }
                    EXPECT(fabsf(out[r][m] - ref) <= 1e-4f,
                           "bfmmla_4rows_m8 mismatch nk4=%d mpairs=%d r=%d m=%d got=%.6f ref=%.6f",
                           nk4, mpairs, r, m, out[r][m], ref);
                }
                for (int m = mpairs * 2; m < 8; m++) {
                    EXPECT(out[r][m] == sentinel,
                           "bfmmla_4rows_m8 overwrote inactive lane nk4=%d mpairs=%d r=%d m=%d",
                           nk4, mpairs, r, m);
                }
            }
        }
    }
#endif
    return 0;
}
