/*
 * test_anima_dit.c - Unit & live parity tests for 40-layer CosmosTransformer3DModel DiT.
 */
#define _GNU_SOURCE
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "tripi_anima_dit.h"
#include "tripi_paths.h"
#include "test_harness.h"
#include <dlfcn.h>

static double cosine_sim(const float *a, const float *b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; i++) {
        dot += (double)a[i] * (double)b[i];
        na  += (double)a[i] * (double)a[i];
        nb  += (double)b[i] * (double)b[i];
    }
    if (na <= 0.0 || nb <= 0.0) return 0.0;
    return dot / (sqrt(na) * sqrt(nb));
}

int test_anima_dit_unit(void) {
    /* 1. FlowMatchEulerDiscreteScheduler shift=3.0 sigma schedule */
    float sigmas[29];
    tripi_anima_flow_sigmas(28, 3.0f, sigmas);
    EXPECT(fabsf(sigmas[0] - 1.0f) < 1e-5f, "sigmas[0]=%f expected 1.0", sigmas[0]);
    EXPECT(fabsf(sigmas[28] - 0.0f) < 1e-7f, "sigmas[28]=%f expected 0.0", sigmas[28]);
    for (int i = 0; i < 28; i++) {
        EXPECT(sigmas[i] > sigmas[i + 1], "sigmas not strictly decreasing at %d: %f <= %f",
               i, sigmas[i], sigmas[i + 1]);
    }
    /* Midpoint check: shift=3.0 pushes sigmas higher than linear (0.5 -> 0.75) */
    EXPECT(sigmas[14] > 0.65f && sigmas[14] < 0.85f, "sigmas[14]=%f out of shifted range", sigmas[14]);

    /* 2. Cosmos 3D RoPE cos/sin orthogonality & symmetry */
    const int hp = 8, wp = 8, M = hp * wp;
    float *rc = (float *)malloc((size_t)M * 128u * sizeof(float));
    float *rs = (float *)malloc((size_t)M * 128u * sizeof(float));
    EXPECT(rc && rs, "OOM allocating RoPE buffers");
    tripi_anima_cosmos_rope(1, hp, wp, rc, rs);
    for (int m = 0; m < M; m++) {
        for (int i = 0; i < 64; i++) {
            float c0 = rc[m * 128 + i], c1 = rc[m * 128 + i + 64];
            float s0 = rs[m * 128 + i], s1 = rs[m * 128 + i + 64];
            EXPECT(fabsf(c0 - c1) < 1e-6f && fabsf(s0 - s1) < 1e-6f, "RoPE half symmetry broken");
            float norm2 = c0 * c0 + s0 * s0;
            EXPECT(fabsf(norm2 - 1.0f) < 1e-5f, "RoPE unit circle broken: %f", norm2);
        }
    }
    /* Position (0,0,0) must have cos=1, sin=0 everywhere */
    for (int i = 0; i < 128; i++) {
        EXPECT(fabsf(rc[i] - 1.0f) < 1e-6f && fabsf(rs[i]) < 1e-6f, "RoPE pos 0 not identity");
    }
    free(rc); free(rs);

    /* 3. Deterministic Box-Muller PRNG */
    float r1[1024], r2[1024];
    tripi_anima_randn(12345ULL, r1, 1024);
    tripi_anima_randn(12345ULL, r2, 1024);
    EXPECT(memcmp(r1, r2, sizeof(r1)) == 0, "PRNG not deterministic");
    double mean = 0.0, var = 0.0;
    for (int i = 0; i < 1024; i++) { mean += r1[i]; var += (double)r1[i] * (double)r1[i]; }
    mean /= 1024.0; var = var / 1024.0 - mean * mean;
    EXPECT(fabs(mean) < 0.15 && var > 0.7 && var < 1.3, "PRNG stats out of range: mean=%.3f var=%.3f", mean, var);

    /* 4. Error handling on invalid model path */
    char err[256] = {0};
    TriPiAnimaDit *bad = tripi_anima_dit_open("/nonexistent/anima.safetensors",
                                              TRIPI_ANIMA_QUANT_Q8, NULL, NULL, err, sizeof(err));
    EXPECT(bad == NULL && err[0] != '\0', "expected NULL and error string for bad path");

    /* 4b. Mali-G720 GPU Vulkan FP16 Flash-Attention numerical parity (M=256, NH=16, HD=128) */
    if (path_is_file("build/valhall_anima_attn.spv")) {
        void *dl = tripi_dlopen_lib(NULL, "libtripi_cix.so", RTLD_LAZY | RTLD_LOCAL | RTLD_NODELETE);
        if (dl) {
            typedef int (*FnInit)(const char *, uint32_t, uint32_t, uint32_t);
            typedef int (*FnRun)(const float *, const float *, const float *, uint32_t, float, float *, double *);
            typedef void (*FnFree)(void);
            FnInit fn_init = (FnInit)dlsym(dl, "tripi_gpu_anima_attn_init");
            FnRun  fn_run  = (FnRun)dlsym(dl, "tripi_gpu_anima_attn_run");
            FnFree fn_free = (FnFree)dlsym(dl, "tripi_gpu_anima_attn_free");
            if (fn_init && fn_run && fn_free && fn_init("build", 16, 128, 1024) == 0) {
                const int M = 256, NH = 16, HD = 128, H = NH * HD;
                const size_t n = (size_t)M * (size_t)H;
                float *q = (float *)malloc(n * sizeof(float));
                float *k = (float *)malloc(n * sizeof(float));
                float *v = (float *)malloc(n * sizeof(float));
                float *o_gpu = (float *)malloc(n * sizeof(float));
                float *o_cpu = (float *)malloc(n * sizeof(float));
                EXPECT(q && k && v && o_gpu && o_cpu, "OOM in GPU attn test");
                tripi_anima_randn(101, q, n);
                tripi_anima_randn(202, k, n);
                tripi_anima_randn(303, v, n);
                const float sc = 1.0f / sqrtf((float)HD);
                double gms = 0.0;
                EXPECT(fn_run(q, k, v, (uint32_t)M, sc, o_gpu, &gms) == 0, "GPU anima attn run failed");
                /* Reference CPU bidirectional attention for head 0..15 */
                for (int h = 0; h < NH; h++) {
                    for (int qi = 0; qi < M; qi++) {
                        const float *qh = q + (size_t)qi * H + h * HD;
                        float scores[256];
                        float mx = -1e30f;
                        for (int ki = 0; ki < M; ki++) {
                            const float *kh = k + (size_t)ki * H + h * HD;
                            float s = 0.0f;
                            for (int d = 0; d < HD; d++) s += qh[d] * kh[d];
                            scores[ki] = s * sc;
                            if (scores[ki] > mx) mx = scores[ki];
                        }
                        float sum = 0.0f;
                        for (int ki = 0; ki < M; ki++) { scores[ki] = expf(scores[ki] - mx); sum += scores[ki]; }
                        float *oh = o_cpu + (size_t)qi * H + h * HD;
                        for (int d = 0; d < HD; d++) oh[d] = 0.0f;
                        float inv = 1.0f / sum;
                        for (int ki = 0; ki < M; ki++) {
                            float w = scores[ki] * inv;
                            const float *vh = v + (size_t)ki * H + h * HD;
                            for (int d = 0; d < HD; d++) oh[d] += w * vh[d];
                        }
                    }
                }
                double cos_gpu = cosine_sim(o_gpu, o_cpu, n);
                printf("    [anima-gpu-attn] Mali-G720 FP16 Flash-Attn (M=%d, NH=16, HD=128): cos=%.6f, %.2f ms\n",
                       M, cos_gpu, gms);
                fn_free();
                free(q); free(k); free(v); free(o_gpu); free(o_cpu);
                EXPECT(cos_gpu > 0.9999, "Mali-G720 Flash-Attn parity too low: cos=%.6f", cos_gpu);
            }
        }
    }

    /* 5. Optional live parity check when Anima-Gem-2.9B-v3 or v2 is present on board */
    char models_root[512], ckpt[1024];
    resolve_models_root(models_root, sizeof(models_root));
    bool is_v3 = false;
    snprintf(ckpt, sizeof(ckpt), "%s/anima-gem-2.9b/Anima-Gem-2.9B-v3.safetensors", models_root);
    if (path_is_file(ckpt)) {
        is_v3 = true;
    } else {
        snprintf(ckpt, sizeof(ckpt), "%s/anima-gem-2.9b/Anima-Gem-2.9B-v2.safetensors", models_root);
    }
    bool has_v2_ref = (!is_v3 && path_is_file("/tmp/anima_dit_ref/out_bf16.f32"));
    if (path_is_file(ckpt) && (is_v3 || has_v2_ref)) {
        const int lat_h = 16, lat_w = 16, ctx_len = 32;
        const size_t lat_n = 16u * (size_t)lat_h * (size_t)lat_w;
        float *lat_in = (float *)malloc(lat_n * sizeof(float));
        float *ctx_in = (float *)malloc((size_t)ctx_len * 1024u * sizeof(float));
        float *ref_out = (float *)malloc(lat_n * sizeof(float));
        float *got_out = (float *)malloc(lat_n * sizeof(float));
        EXPECT(lat_in && ctx_in && ref_out && got_out, "OOM in parity test");

        const char *ref_label = "PyTorch BF16 ref";
        if (has_v2_ref) {
            FILE *f1 = fopen("/tmp/anima_dit_ref/latent_in.f32", "rb");
            FILE *f2 = fopen("/tmp/anima_dit_ref/ctx_in.f32", "rb");
            FILE *f3 = fopen("/tmp/anima_dit_ref/out_bf16.f32", "rb");
            EXPECT(f1 && f2 && f3, "failed opening ref dumps");
            size_t n1 = fread(lat_in, sizeof(float), lat_n, f1);
            size_t n2 = fread(ctx_in, sizeof(float), (size_t)ctx_len * 1024u, f2);
            size_t n3 = fread(ref_out, sizeof(float), lat_n, f3);
            fclose(f1); fclose(f2); fclose(f3);
            EXPECT(n1 == lat_n && n2 == (size_t)ctx_len * 1024u && n3 == lat_n, "short read on ref dumps");
        } else {
            ref_label = "BF16 CPU ref (v3)";
            tripi_anima_randn(77, lat_in, lat_n);
            tripi_anima_randn(78, ctx_in, (size_t)ctx_len * 1024u);
            TriPiAnimaDit *dit_ref = tripi_anima_dit_open(ckpt, TRIPI_ANIMA_QUANT_BF16, NULL, NULL, err, sizeof(err));
            EXPECT(dit_ref != NULL, "tripi_anima_dit_open(BF16 ref) failed: %s", err);
            EXPECT(tripi_anima_dit_forward(dit_ref, lat_in, 1, lat_h, lat_w, 0.75f, ctx_in, ctx_len, ref_out) == 0,
                   "tripi_anima_dit_forward(BF16 ref) failed");
            tripi_anima_dit_close(dit_ref);
        }

        /* Test Q8_0 parity against BF16 reference */
        TriPiAnimaDit *dit = tripi_anima_dit_open(ckpt, TRIPI_ANIMA_QUANT_Q8, NULL, NULL, err, sizeof(err));
        EXPECT(dit != NULL, "tripi_anima_dit_open(Q8) failed: %s", err);
        EXPECT(tripi_anima_dit_forward(dit, lat_in, 1, lat_h, lat_w, 0.75f, ctx_in, ctx_len, got_out) == 0,
               "tripi_anima_dit_forward(Q8) failed");
        double cos_q8 = cosine_sim(got_out, ref_out, lat_n);
        printf("    [anima-dit] Q8 vs %s (128x128, 40L): cos=%.6f (w=%.2f GB)\n",
               ref_label, cos_q8, (double)tripi_anima_dit_weight_bytes(dit) / 1e9);
        tripi_anima_dit_close(dit);
        EXPECT(cos_q8 > 0.995, "Q8 DiT parity too low: cos=%.6f", cos_q8);

        /* Test Q4_t parity against BF16 reference */
        dit = tripi_anima_dit_open(ckpt, TRIPI_ANIMA_QUANT_Q4, NULL, NULL, err, sizeof(err));
        EXPECT(dit != NULL, "tripi_anima_dit_open(Q4) failed: %s", err);
        EXPECT(tripi_anima_dit_forward(dit, lat_in, 1, lat_h, lat_w, 0.75f, ctx_in, ctx_len, got_out) == 0,
               "tripi_anima_dit_forward(Q4) failed");
        double cos_q4 = cosine_sim(got_out, ref_out, lat_n);
        printf("    [anima-dit] Q4_t vs %s (128x128, 40L): cos=%.6f (w=%.2f GB)\n",
               ref_label, cos_q4, (double)tripi_anima_dit_weight_bytes(dit) / 1e9);
        tripi_anima_dit_close(dit);
        EXPECT(cos_q4 > 0.96, "Q4_t DiT parity too low: cos=%.6f", cos_q4);

        /* Test Zhouyi V3 NPU 3-Way N-split Q8 parity when npu_q8 cache is provisioned */
        char npu_q8_dir[1024], npu_q4_dir[1024];
        snprintf(npu_q8_dir, sizeof(npu_q8_dir), "%s/anima-gem-2.9b/npu_q8", models_root);
        snprintf(npu_q4_dir, sizeof(npu_q4_dir), "%s/anima-gem-2.9b/npu_q4t", models_root);
        if (path_is_dir(npu_q8_dir)) {
            dit = tripi_anima_dit_open(ckpt, TRIPI_ANIMA_QUANT_Q8, npu_q8_dir, "build", err, sizeof(err));
            EXPECT(dit != NULL, "tripi_anima_dit_open(NPU Q8) failed: %s", err);
            EXPECT(tripi_anima_dit_forward(dit, lat_in, 1, lat_h, lat_w, 0.75f, ctx_in, ctx_len, got_out) == 0,
                   "tripi_anima_dit_forward(NPU Q8) failed");
            double cos_npu_q8 = cosine_sim(got_out, ref_out, lat_n);
            printf("    [anima-dit] NPU+CPU Q8 vs %s (128x128, 40L): cos=%.6f\n", ref_label, cos_npu_q8);
            tripi_anima_dit_close(dit);
            EXPECT(cos_npu_q8 > 0.995, "NPU Q8 DiT parity too low: cos=%.6f", cos_npu_q8);
        }
        if (path_is_dir(npu_q4_dir)) {
            dit = tripi_anima_dit_open(ckpt, TRIPI_ANIMA_QUANT_Q4, npu_q4_dir, "build", err, sizeof(err));
            EXPECT(dit != NULL, "tripi_anima_dit_open(NPU Q4) failed: %s", err);
            EXPECT(tripi_anima_dit_forward(dit, lat_in, 1, lat_h, lat_w, 0.75f, ctx_in, ctx_len, got_out) == 0,
                   "tripi_anima_dit_forward(NPU Q4) failed");
            double cos_npu_q4 = cosine_sim(got_out, ref_out, lat_n);
            printf("    [anima-dit] NPU+CPU Q4_t vs %s (128x128, 40L): cos=%.6f\n", ref_label, cos_npu_q4);
            tripi_anima_dit_close(dit);
            EXPECT(cos_npu_q4 > 0.96, "NPU Q4_t DiT parity too low: cos=%.6f", cos_npu_q4);
        }

        /* 6. Large-tile CFG B=2 (256x256, M=512) NPU vs CPU parity guard */
        if (path_is_dir(npu_q8_dir) || path_is_dir(npu_q4_dir)) {
            const int b2 = 2, lh2 = 32, lw2 = 32, cl2 = 64;
            const size_t ln2 = (size_t)b2 * 16u * (size_t)lh2 * (size_t)lw2;
            float *li2 = (float *)malloc(ln2 * sizeof(float));
            float *ci2 = (float *)malloc((size_t)b2 * (size_t)cl2 * 1024u * sizeof(float));
            float *oc2 = (float *)malloc(ln2 * sizeof(float));
            float *on2 = (float *)malloc(ln2 * sizeof(float));
            EXPECT(li2 && ci2 && oc2 && on2, "OOM in M=512 NPU parity test");
            tripi_anima_randn(101, li2, ln2);
            tripi_anima_randn(102, ci2, (size_t)b2 * (size_t)cl2 * 1024u);

            if (path_is_dir(npu_q8_dir)) {
                dit = tripi_anima_dit_open(ckpt, TRIPI_ANIMA_QUANT_Q8, NULL, NULL, err, sizeof(err));
                EXPECT(dit != NULL && tripi_anima_dit_forward(dit, li2, b2, lh2, lw2, 0.75f, ci2, cl2, oc2) == 0,
                       "CPU Q8 M=512 forward failed");
                tripi_anima_dit_close(dit);
                dit = tripi_anima_dit_open(ckpt, TRIPI_ANIMA_QUANT_Q8, npu_q8_dir, NULL, err, sizeof(err));
                EXPECT(dit != NULL && tripi_anima_dit_forward(dit, li2, b2, lh2, lw2, 0.75f, ci2, cl2, on2) == 0,
                       "NPU Q8 M=512 forward failed");
                tripi_anima_dit_close(dit);
                double c8 = cosine_sim(oc2, on2, ln2);
                printf("    [anima-dit] NPU Q8 vs CPU Q8 (256x256 B=2 M=512, 40L): cos=%.6f\n", c8);
                EXPECT(c8 > 0.995, "NPU Q8 M=512 parity too low: cos=%.6f", c8);
            }
            if (path_is_dir(npu_q4_dir)) {
                dit = tripi_anima_dit_open(ckpt, TRIPI_ANIMA_QUANT_Q4, NULL, NULL, err, sizeof(err));
                EXPECT(dit != NULL && tripi_anima_dit_forward(dit, li2, b2, lh2, lw2, 0.75f, ci2, cl2, oc2) == 0,
                       "CPU Q4 M=512 forward failed");
                tripi_anima_dit_close(dit);
                dit = tripi_anima_dit_open(ckpt, TRIPI_ANIMA_QUANT_Q4, npu_q4_dir, NULL, err, sizeof(err));
                EXPECT(dit != NULL && tripi_anima_dit_forward(dit, li2, b2, lh2, lw2, 0.75f, ci2, cl2, on2) == 0,
                       "NPU Q4 M=512 forward failed");
                tripi_anima_dit_close(dit);
                double c4 = cosine_sim(oc2, on2, ln2);
                printf("    [anima-dit] NPU Q4_t vs CPU Q4_t (256x256 B=2 M=512, 40L): cos=%.6f\n", c4);
                EXPECT(c4 > 0.995, "NPU Q4_t M=512 parity too low: cos=%.6f", c4);
            }
            free(li2); free(ci2); free(oc2); free(on2);
        }

        free(lat_in); free(ctx_in); free(ref_out); free(got_out);
    }

    return 0;
}
