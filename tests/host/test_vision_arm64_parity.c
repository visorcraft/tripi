/*
 * test_vision_arm64_parity.c - Real AArch64 NEON + BFMMLA Gemma4V ViT parity test.
 *
 * Links directly against real production csrc/tripi_vision.c, csrc/tripi_executor.c,
 * csrc/tripi_cpu_topo.c, and csrc/tripi_vk_common.c, compiled with:
 *   zig cc -target aarch64-linux-gnu -mcpu=cortex_a720+fp16+bf16+i8mm+dotprod
 * and executed under qemu-aarch64!
 *
 * Exercises:
 *   - Packed 4-row interleaved BF16 weight cache (both F16 and BF16 weights)
 *   - Hoisted VisScratch::w_bf_s fallback (TRIPI_VIS_WEIGHT_CACHE_MB=0)
 *   - L2-aware K-blocked mb_step across K=96..4096 (incl. Gemma4V K=3072 ff_down!)
 *   - Non-multiple-of-4 N tail rows (N=67, N=70)
 *   - Weight-cache pointer-reuse content-fingerprint invalidation
 *   - 4-query / 2-query / 1-query tiled bidirectional attention + dh=16/24/32/64
 *   - Fused vis_norm_add_rows (attn_post_norm_w + ffn_post_norm_w)
 *   - Parallel NEON Gemma4V 2D pos-embd add + fused AvgPool2d + std + RMSNorm
 *   - QAT input/output clamping (has_clamp)
 *   - Single-threaded vs 4-threaded parity and tight accuracy vs independent FP32 reference!
 */
#define _GNU_SOURCE

#include <vulkan/vulkan.h>

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define TEST_CHECK(cond) do { \
    if (!(cond)) { \
        fprintf(stderr, "TEST_CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        abort(); \
    } \
} while (0)

#include "tripi_vision.h"
#include "tripi_vk_common.h"

/* Unused Vulkan symbol stubs (CPU-only vision parity tests never attach a GPU context). */
VkResult vkResetCommandBuffer(VkCommandBuffer cb, VkCommandBufferResetFlags flags) { (void)cb; (void)flags; return VK_ERROR_INITIALIZATION_FAILED; }
VkResult vkBeginCommandBuffer(VkCommandBuffer cb, const VkCommandBufferBeginInfo *info) { (void)cb; (void)info; return VK_ERROR_INITIALIZATION_FAILED; }
VkResult vkEndCommandBuffer(VkCommandBuffer cb) { (void)cb; return VK_ERROR_INITIALIZATION_FAILED; }
void vkCmdBindPipeline(VkCommandBuffer cb, VkPipelineBindPoint bp, VkPipeline p) { (void)cb; (void)bp; (void)p; }
void vkCmdBindDescriptorSets(VkCommandBuffer cb, VkPipelineBindPoint bp, VkPipelineLayout pl, uint32_t fs, uint32_t dsc, const VkDescriptorSet *ds, uint32_t doc, const uint32_t *doff) { (void)cb; (void)bp; (void)pl; (void)fs; (void)dsc; (void)ds; (void)doc; (void)doff; }
void vkCmdPushConstants(VkCommandBuffer cb, VkPipelineLayout pl, VkShaderStageFlags sf, uint32_t off, uint32_t sz, const void *pv) { (void)cb; (void)pl; (void)sf; (void)off; (void)sz; (void)pv; }
void vkCmdDispatch(VkCommandBuffer cb, uint32_t x, uint32_t y, uint32_t z) { (void)cb; (void)x; (void)y; (void)z; }
VkResult vkCreateFence(VkDevice dev, const VkFenceCreateInfo *ci, const VkAllocationCallbacks *ac, VkFence *f) { (void)dev; (void)ci; (void)ac; (void)f; return VK_ERROR_INITIALIZATION_FAILED; }
void vkDestroyFence(VkDevice dev, VkFence f, const VkAllocationCallbacks *ac) { (void)dev; (void)f; (void)ac; }
VkResult vkResetFences(VkDevice dev, uint32_t fc, const VkFence *f) { (void)dev; (void)fc; (void)f; return VK_ERROR_INITIALIZATION_FAILED; }
VkResult vkDeviceWaitIdle(VkDevice dev) { (void)dev; return VK_SUCCESS; }
TriPiVkStatus tripi_vk_ctx_native_handles(TriPiVkContext *ctx, TriPiVkNativeHandles *out) { (void)ctx; (void)out; return TRIPI_VK_ERR_NO_VULKAN; }
TriPiVkStatus tripi_vk_ctx_alloc_cmd_buf(TriPiVkContext *ctx, VkCommandBuffer *out_cb, TriPiVkError *err) { (void)ctx; (void)out_cb; (void)err; return TRIPI_VK_ERR_NO_VULKAN; }
void tripi_vk_ctx_free_cmd_buf(TriPiVkContext *ctx, VkCommandBuffer *cb) { (void)ctx; (void)cb; }
TriPiVkStatus tripi_vk_ctx_submit_async_native(TriPiVkContext *ctx, VkCommandBuffer cb, VkFence fence, uint32_t dom, int reason, TriPiVkError *err) { (void)ctx; (void)cb; (void)fence; (void)dom; (void)reason; (void)err; return TRIPI_VK_ERR_NO_VULKAN; }
TriPiVkStatus tripi_vk_ctx_wait_fence_native(TriPiVkContext *ctx, VkFence fence, uint64_t timeout_ns, bool spin_poll, uint32_t dom, int reason, TriPiVkError *err) { (void)ctx; (void)fence; (void)timeout_ns; (void)spin_poll; (void)dom; (void)reason; (void)err; return TRIPI_VK_ERR_NO_VULKAN; }

/* GGML type ids matching tripi_vision.c */
#define TEST_GGML_F32  0
#define TEST_GGML_F16  1
#define TEST_GGML_BF16 30

static uint32_t g_rng = 0x5A17C3E9u;
static float rng_f32(float scale) {
    g_rng = g_rng * 1664525u + 1013904223u;
    return (((float)(g_rng & 0xFFFFu) / 32768.0f) - 1.0f) * scale;
}

static uint16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

static float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f = 0.0f;
    memcpy(&f, &u, 4);
    return f;
}

static uint16_t f32_to_f16(float f) {
    uint32_t u = 0;
    memcpy(&u, &f, 4);
    uint32_t s = (u >> 16) & 0x8000u;
    int32_t  e = (int32_t)((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t m = u & 0x7FFFFFu;
    if (e <= 0) return (uint16_t)s;
    if (e >= 31) return (uint16_t)(s | 0x7C00u);
    uint32_t rm = (m + 0x0FFFu + ((m >> 13) & 1u)) >> 13;
    if (rm == 0x400u) { rm = 0; e++; if (e >= 31) return (uint16_t)(s | 0x7C00u); }
    return (uint16_t)(s | ((uint32_t)e << 10) | rm);
}

static float f16_to_f32(uint16_t h) {
    uint32_t s = (uint32_t)(h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x03FFu;
    uint32_t u = 0;
    if (e == 0) {
        if (m == 0) u = s;
        else {
            e = 1;
            while ((m & 0x0400u) == 0) { m <<= 1; e--; }
            m &= 0x03FFu;
            u = s | ((e + 112u) << 23) | (m << 13);
        }
    } else if (e == 31) {
        u = s | 0x7F800000u | (m << 13);
    } else {
        u = s | ((e + 112u) << 23) | (m << 13);
    }
    float f = 0.0f;
    memcpy(&f, &u, 4);
    return f;
}

/* ============================================================================
 * Independent Exact Scalar FP32 Reference Gemma4V ViT Forward Pass
 * ============================================================================ */
static float ref_w_elem(const TriPiVisLinear *lin, int r, int k, int K) {
    size_t idx = (size_t)r * (size_t)K + (size_t)k;
    if (lin->fmt == TEST_GGML_F32)  return ((const float *)lin->w)[idx];
    if (lin->fmt == TEST_GGML_F16)  return f16_to_f32(((const uint16_t *)lin->w)[idx]);
    if (lin->fmt == TEST_GGML_BF16) return bf16_to_f32(((const uint16_t *)lin->w)[idx]);
    abort();
}

static void ref_linear(const TriPiVisLinear *lin, const float *x, float *y, int M, int N, int K) {
    for (int m = 0; m < M; m++) {
        for (int r = 0; r < N; r++) {
            double acc = 0.0;
            for (int k = 0; k < K; k++) {
                float xv = x[(size_t)m * K + k];
                if (lin->has_clamp) {
                    if (xv < lin->in_min) xv = lin->in_min;
                    else if (xv > lin->in_max) xv = lin->in_max;
                }
                acc += (double)xv * (double)ref_w_elem(lin, r, k, K);
            }
            float v = (float)acc + (lin->b ? lin->b[r] : 0.0f);
            if (lin->has_clamp) {
                if (v < lin->out_min) v = lin->out_min;
                else if (v > lin->out_max) v = lin->out_max;
            }
            y[(size_t)m * N + r] = v;
        }
    }
}

static void ref_rmsnorm(const float *x, float *y, int M, int D, const float *w, float eps) {
    for (int m = 0; m < M; m++) {
        const float *xm = x + (size_t)m * D;
        float *ym = y + (size_t)m * D;
        double ss = 0.0;
        for (int d = 0; d < D; d++) ss += (double)xm[d] * (double)xm[d];
        float inv = 1.0f / sqrtf((float)(ss / (double)D) + eps);
        for (int d = 0; d < D; d++) ym[d] = xm[d] * inv * (w ? w[d] : 1.0f);
    }
}

static float ref_gelu_tanh(float x) {
    return 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
}

static void ref_gemma4v_encode(const TriPiVisSpec *spec, const float *img_chw, int img_w, int img_h, float *out_embeds) {
    const int ps = spec->patch_size, nm = spec->n_merge;
    const int nx = img_w / ps, ny = img_h / ps;
    const int n_pos = nx * ny;
    const int out_x = nx / nm, out_y = ny / nm, n_out = out_x * out_y;
    const int H = spec->H, FF = spec->FF, nh = spec->n_heads, dh = H / nh;
    const int patch_dim = 3 * ps * ps;

    float *patches = (float *)calloc((size_t)n_pos * patch_dim, sizeof(float));
    int   *px      = (int   *)calloc((size_t)n_pos, sizeof(int));
    int   *py      = (int   *)calloc((size_t)n_pos, sizeof(int));
    float *hid     = (float *)calloc((size_t)n_pos * H, sizeof(float));
    float *norm    = (float *)calloc((size_t)n_pos * H, sizeof(float));
    float *Q       = (float *)calloc((size_t)n_pos * H, sizeof(float));
    float *K       = (float *)calloc((size_t)n_pos * H, sizeof(float));
    float *V       = (float *)calloc((size_t)n_pos * H, sizeof(float));
    float *O       = (float *)calloc((size_t)n_pos * H, sizeof(float));
    float *tmp     = (float *)calloc((size_t)n_pos * (FF > H ? FF : H), sizeof(float));
    float *tmp2    = (float *)calloc((size_t)n_pos * (FF > H ? FF : H), sizeof(float));
    float *scores  = (float *)calloc((size_t)n_pos, sizeof(float));
    TEST_CHECK(patches && px && py && hid && norm && Q && K && V && O && tmp && tmp2 && scores);

    const size_t plane = (size_t)img_w * (size_t)img_h;
    int ptr = 0;
    for (int y = 0; y < ny; y++) {
        for (int x = 0; x < nx; x++) {
            px[ptr] = x; py[ptr] = y;
            float *dst = patches + (size_t)ptr * patch_dim;
            int idx = 0;
            for (int c = 0; c < 3; c++) {
                const float *ch = img_chw + (size_t)c * plane;
                for (int ky = 0; ky < ps; ky++) {
                    for (int kx = 0; kx < ps; kx++) {
                        dst[idx++] = ch[(size_t)(y * ps + ky) * img_w + (size_t)(x * ps + kx)];
                    }
                }
            }
            ptr++;
        }
    }

    TriPiVisLinear pl0 = { spec->patch_w0, spec->patch_b, spec->patch_w0_fmt, 0, 0, 0, 0, 0, 0, 0, UINT32_MAX };
    ref_linear(&pl0, patches, hid, n_pos, H, patch_dim);

    if (spec->pos_embd) {
        const float *tx = spec->pos_embd;
        const float *ty = spec->pos_embd + (size_t)spec->pos_grid_size * H;
        for (int p = 0; p < n_pos; p++) {
            for (int c = 0; c < H; c++) {
                hid[(size_t)p * H + c] += tx[(size_t)px[p] * H + c] + ty[(size_t)py[p] * H + c];
            }
        }
    }

    const int half = dh / 2, qtr = dh / 4;
    for (int il = 0; il < spec->n_layers; il++) {
        const TriPiVisLayer *L = &spec->layers[il];
        ref_rmsnorm(hid, norm, n_pos, H, L->ln1_w, spec->eps);
        ref_linear(&L->q, norm, Q, n_pos, H, H);
        ref_linear(&L->k, norm, K, n_pos, H, H);
        ref_linear(&L->v, norm, V, n_pos, H, H);
        if (L->q_norm_w) ref_rmsnorm(Q, Q, n_pos * nh, dh, L->q_norm_w, spec->eps);
        if (L->k_norm_w) ref_rmsnorm(K, K, n_pos * nh, dh, L->k_norm_w, spec->eps);
        ref_rmsnorm(V, V, n_pos * nh, dh, NULL, spec->eps);

        /* Gemma4V 2D NeoX RoPE */
        for (int p = 0; p < n_pos; p++) {
            for (int h = 0; h < nh; h++) {
                float *qp = Q + (size_t)p * H + (size_t)h * dh;
                float *kp = K + (size_t)p * H + (size_t)h * dh;
                for (int i = 0; i < qtr; i++) {
                    float invf = 1.0f / powf(spec->rope_theta, (2.0f * (float)i) / (float)half);
                    float ca = cosf((float)px[p] * invf), sa = sinf((float)px[p] * invf);
                    float cb = cosf((float)py[p] * invf), sb = sinf((float)py[p] * invf);
                    float qx0 = qp[i], qx1 = qp[i + qtr];
                    qp[i] = qx0 * ca - qx1 * sa; qp[i + qtr] = qx0 * sa + qx1 * ca;
                    float qy0 = qp[half + i], qy1 = qp[half + i + qtr];
                    qp[half + i] = qy0 * cb - qy1 * sb; qp[half + i + qtr] = qy0 * sb + qy1 * cb;
                    float kx0 = kp[i], kx1 = kp[i + qtr];
                    kp[i] = kx0 * ca - kx1 * sa; kp[i + qtr] = kx0 * sa + kx1 * ca;
                    float ky0 = kp[half + i], ky1 = kp[half + i + qtr];
                    kp[half + i] = ky0 * cb - ky1 * sb; kp[half + i + qtr] = ky0 * sb + ky1 * cb;
                }
            }
        }

        /* Bidirectional attention */
        for (int h = 0; h < nh; h++) {
            for (int i = 0; i < n_pos; i++) {
                const float *qi = Q + (size_t)i * H + (size_t)h * dh;
                float mx = -1e30f;
                for (int j = 0; j < n_pos; j++) {
                    const float *kj = K + (size_t)j * H + (size_t)h * dh;
                    double dot = 0.0;
                    for (int d = 0; d < dh; d++) dot += (double)qi[d] * (double)kj[d];
                    scores[j] = (float)dot * spec->kq_scale;
                    if (scores[j] > mx) mx = scores[j];
                }
                double sum = 0.0;
                for (int j = 0; j < n_pos; j++) { scores[j] = expf(scores[j] - mx); sum += scores[j]; }
                for (int j = 0; j < n_pos; j++) scores[j] /= (float)sum;
                float *oi = O + (size_t)i * H + (size_t)h * dh;
                for (int d = 0; d < dh; d++) {
                    double acc = 0.0;
                    for (int j = 0; j < n_pos; j++) acc += (double)scores[j] * (double)V[(size_t)j * H + (size_t)h * dh + d];
                    oi[d] = (float)acc;
                }
            }
        }

        ref_linear(&L->o, O, tmp, n_pos, H, H);
        if (L->attn_post_norm_w) ref_rmsnorm(tmp, tmp, n_pos, H, L->attn_post_norm_w, spec->eps);
        for (int i = 0; i < n_pos * H; i++) hid[i] += tmp[i];

        ref_rmsnorm(hid, norm, n_pos, H, L->ln2_w, spec->eps);
        ref_linear(&L->ff_gate, norm, tmp,  n_pos, FF, H);
        ref_linear(&L->ff_up,   norm, tmp2, n_pos, FF, H);
        for (int i = 0; i < n_pos * FF; i++) tmp[i] = ref_gelu_tanh(tmp[i]) * tmp2[i];
        ref_linear(&L->ff_down, tmp, O, n_pos, H, FF);
        if (L->ffn_post_norm_w) ref_rmsnorm(O, O, n_pos, H, L->ffn_post_norm_w, spec->eps);
        for (int i = 0; i < n_pos * H; i++) hid[i] += O[i];
    }

    if (spec->post_ln_w) ref_rmsnorm(hid, hid, n_pos, H, spec->post_ln_w, spec->eps);

    const float inv_area = sqrtf((float)H) / (float)(nm * nm);
    for (int oy = 0; oy < out_y; oy++) {
        for (int ox = 0; ox < out_x; ox++) {
            float *dst = tmp + ((size_t)oy * out_x + ox) * H;
            memset(dst, 0, (size_t)H * sizeof(float));
            for (int dy = 0; dy < nm; dy++) {
                for (int dx = 0; dx < nm; dx++) {
                    const float *src = hid + ((size_t)(oy * nm + dy) * nx + (ox * nm + dx)) * H;
                    for (int c = 0; c < H; c++) dst[c] += src[c];
                }
            }
            for (int c = 0; c < H; c++) {
                float v = dst[c] * inv_area;
                if (spec->std_bias && spec->std_scale) v = (v - spec->std_bias[c]) * spec->std_scale[c];
                dst[c] = v;
            }
        }
    }
    ref_rmsnorm(tmp, tmp2, n_out, H, NULL, spec->eps);
    ref_linear(&spec->mm0, tmp2, out_embeds, n_out, spec->proj_dim, H);

    free(patches); free(px); free(py); free(hid); free(norm);
    free(Q); free(K); free(V); free(O); free(tmp); free(tmp2); free(scores);
}

/* ============================================================================
 * Synthetic Gemma4V Spec Fixture Builder
 * ============================================================================ */
typedef struct {
    TriPiVisSpec   spec;
    TriPiVisLayer *layers;
    void         **allocs;
    int            n_allocs;
    int            cap_allocs;
} VisFixture;

static void *fx_alloc(VisFixture *fx, size_t nbytes) {
    if (fx->n_allocs >= fx->cap_allocs) {
        fx->cap_allocs = fx->cap_allocs ? fx->cap_allocs * 2 : 64;
        fx->allocs = (void **)realloc(fx->allocs, (size_t)fx->cap_allocs * sizeof(void *));
        TEST_CHECK(fx->allocs != NULL);
    }
    void *p = NULL;
    size_t aligned_bytes = (nbytes + 63u) & ~(size_t)63u;
    if (aligned_bytes == 0) aligned_bytes = 64u;
    int pm_rc = posix_memalign(&p, 64, aligned_bytes);
    TEST_CHECK(pm_rc == 0 && p != NULL);
    memset(p, 0, aligned_bytes);
    fx->allocs[fx->n_allocs++] = p;
    return p;
}

static void fx_free(VisFixture *fx) {
    for (int i = 0; i < fx->n_allocs; i++) free(fx->allocs[i]);
    free(fx->allocs);
    memset(fx, 0, sizeof(*fx));
}

static float *fx_rand_f32(VisFixture *fx, size_t n, float lo, float hi) {
    float *p = (float *)fx_alloc(fx, n * sizeof(float));
    for (size_t i = 0; i < n; i++) {
        float u = (rng_f32(1.0f) + 1.0f) * 0.5f;
        p[i] = lo + u * (hi - lo);
    }
    return p;
}

static void *fx_rand_mat(VisFixture *fx, int N, int K, int fmt, float scale) {
    size_t n = (size_t)N * (size_t)K;
    if (fmt == TEST_GGML_F32) {
        float *p = (float *)fx_alloc(fx, n * sizeof(float));
        for (size_t i = 0; i < n; i++) p[i] = rng_f32(scale);
        return p;
    }
    uint16_t *p = (uint16_t *)fx_alloc(fx, n * sizeof(uint16_t));
    for (size_t i = 0; i < n; i++) {
        float v = rng_f32(scale);
        p[i] = (fmt == TEST_GGML_F16) ? f32_to_f16(v) : f32_to_bf16(v);
    }
    return p;
}

static TriPiVisLinear fx_make_lin(VisFixture *fx, int N, int K, int fmt, bool with_bias, bool with_clamp) {
    TriPiVisLinear l;
    memset(&l, 0, sizeof(l));
    l.w = fx_rand_mat(fx, N, K, fmt, 0.25f / sqrtf((float)K));
    l.b = with_bias ? fx_rand_f32(fx, (size_t)N, -0.05f, 0.05f) : NULL;
    l.fmt = fmt;
    l.has_clamp = with_clamp ? 1 : 0;
    l.in_min = -4.0f;  l.in_max = 4.0f;
    l.out_min = -6.0f; l.out_max = 6.0f;
    l.gpu_b_off = UINT32_MAX;
    return l;
}

static void fx_build_gemma4v(VisFixture *fx, int n_layers, int H, int FF, int nh,
                             int ps, int nm, int proj_dim, int fmt, bool with_clamp, bool with_std) {
    memset(fx, 0, sizeof(*fx));
    TriPiVisSpec *s = &fx->spec;
    s->arch          = TRIPI_VIS_ARCH_GEMMA4V;
    s->n_layers      = n_layers;
    s->H             = H;
    s->FF            = FF;
    s->n_heads       = nh;
    s->patch_size    = ps;
    s->n_merge       = nm;
    s->proj_dim      = proj_dim;
    s->pos_grid_size = 32;
    s->ffn_act       = 0;
    s->norm_type     = 1;
    s->eps           = 1e-6f;
    s->rope_theta    = 100.0f;
    s->kq_scale      = 1.0f;
    s->n_threads     = 4;

    int patch_dim = 3 * ps * ps;
    s->patch_w0     = fx_rand_mat(fx, H, patch_dim, fmt, 0.2f);
    s->patch_w0_fmt = fmt;
    s->patch_b      = fx_rand_f32(fx, (size_t)H, -0.02f, 0.02f);
    s->pos_embd     = fx_rand_f32(fx, (size_t)(2 * s->pos_grid_size * H), -0.1f, 0.1f);
    s->post_ln_w    = fx_rand_f32(fx, (size_t)H, 0.8f, 1.2f);
    if (with_std) {
        s->std_bias  = fx_rand_f32(fx, (size_t)H, -0.05f, 0.05f);
        s->std_scale = fx_rand_f32(fx, (size_t)H, 0.7f, 1.3f);
    }
    s->mm0 = fx_make_lin(fx, proj_dim, H, fmt, false, false);

    fx->layers = (TriPiVisLayer *)fx_alloc(fx, (size_t)n_layers * sizeof(TriPiVisLayer));
    for (int il = 0; il < n_layers; il++) {
        TriPiVisLayer *L = &fx->layers[il];
        L->ln1_w            = fx_rand_f32(fx, (size_t)H, 0.8f, 1.2f);
        L->ln2_w            = fx_rand_f32(fx, (size_t)H, 0.8f, 1.2f);
        L->attn_post_norm_w = fx_rand_f32(fx, (size_t)H, 0.8f, 1.2f);
        L->ffn_post_norm_w  = fx_rand_f32(fx, (size_t)H, 0.8f, 1.2f);
        L->q_norm_w         = fx_rand_f32(fx, (size_t)(H / nh), 0.8f, 1.2f);
        L->k_norm_w         = fx_rand_f32(fx, (size_t)(H / nh), 0.8f, 1.2f);
        L->q                = fx_make_lin(fx, H,  H,  fmt, false, with_clamp);
        L->k                = fx_make_lin(fx, H,  H,  fmt, false, with_clamp);
        L->v                = fx_make_lin(fx, H,  H,  fmt, false, with_clamp);
        L->o                = fx_make_lin(fx, H,  H,  fmt, false, with_clamp);
        L->ff_gate          = fx_make_lin(fx, FF, H,  fmt, false, with_clamp);
        L->ff_up            = fx_make_lin(fx, FF, H,  fmt, false, with_clamp);
        L->ff_down          = fx_make_lin(fx, H,  FF, fmt, false, with_clamp);
    }
    s->layers = fx->layers;
}

static void compare_vecs(const char *label, const float *a, const float *b, int n,
                         double min_cos, double max_abs_tol) {
    double dot = 0.0, na = 0.0, nb = 0.0, max_abs = 0.0;
    for (int i = 0; i < n; i++) {
        TEST_CHECK(isfinite(a[i]) && isfinite(b[i]));
        double da = (double)a[i], db = (double)b[i];
        dot += da * db;
        na  += da * da;
        nb  += db * db;
        double d = fabs(da - db);
        if (d > max_abs) max_abs = d;
    }
    double cos_sim = (na > 0.0 && nb > 0.0) ? (dot / (sqrt(na) * sqrt(nb))) : 1.0;
    printf("  %-44s cos=%.7f max_abs=%.6f (tol cos>=%.5f abs<=%.5f)\n",
           label, cos_sim, max_abs, min_cos, max_abs_tol);
    TEST_CHECK(cos_sim >= min_cos);
    TEST_CHECK(max_abs <= max_abs_tol);
}

static void run_case(const char *name, int n_layers, int H, int FF, int nh,
                     int ps, int nm, int img_w, int img_h, int proj_dim,
                     int fmt, bool with_clamp, bool with_std) {
    printf("[Case] %s (H=%d FF=%d nh=%d dh=%d img=%dx%d proj=%d fmt=%d clamp=%d)\n",
           name, H, FF, nh, H / nh, img_w, img_h, proj_dim, fmt, with_clamp ? 1 : 0);

    VisFixture fx;
    fx_build_gemma4v(&fx, n_layers, H, FF, nh, ps, nm, proj_dim, fmt, with_clamp, with_std);

    const int n_out = (img_w / (ps * nm)) * (img_h / (ps * nm));
    float *img     = (float *)malloc(3u * (size_t)img_w * (size_t)img_h * sizeof(float));
    float *out_ref = (float *)calloc((size_t)n_out * proj_dim, sizeof(float));
    float *out_c4  = (float *)calloc((size_t)n_out * proj_dim, sizeof(float));
    float *out_c4b = (float *)calloc((size_t)n_out * proj_dim, sizeof(float));
    float *out_c1  = (float *)calloc((size_t)n_out * proj_dim, sizeof(float));
    float *out_nc  = (float *)calloc((size_t)n_out * proj_dim, sizeof(float));
    TEST_CHECK(img && out_ref && out_c4 && out_c4b && out_c1 && out_nc);
    for (size_t i = 0; i < 3u * (size_t)img_w * (size_t)img_h; i++) img[i] = rng_f32(1.0f);

    ref_gemma4v_encode(&fx.spec, img, img_w, img_h, out_ref);

    /* 1. Cached 4-thread cold pass + warm cache-hit pass */
    unsetenv("TRIPI_VIS_WEIGHT_CACHE_MB");
    TriPiVisionCtx *ctx4 = tripi_vision_ctx_create(4);
    TEST_CHECK(ctx4 != NULL);
    int rc = tripi_vision_encode_ctx(ctx4, &fx.spec, img, img_w, img_h, out_c4,  n_out);
    TEST_CHECK(rc == n_out);
    rc = tripi_vision_encode_ctx(ctx4, &fx.spec, img, img_w, img_h, out_c4b, n_out);
    TEST_CHECK(rc == n_out);

    /* 2. Cached 1-thread pass */
    TriPiVisionCtx *ctx1 = tripi_vision_ctx_create(1);
    TEST_CHECK(ctx1 != NULL);
    fx.spec.n_threads = 1;
    rc = tripi_vision_encode_ctx(ctx1, &fx.spec, img, img_w, img_h, out_c1, n_out);
    TEST_CHECK(rc == n_out);
    fx.spec.n_threads = 4;

    /* 3. Cache disabled (TRIPI_VIS_WEIGHT_CACHE_MB=0 -> hoisted VisScratch::w_bf_s fallback!) */
    setenv("TRIPI_VIS_WEIGHT_CACHE_MB", "0", 1);
    TriPiVisionCtx *ctx_nc = tripi_vision_ctx_create(4);
    TEST_CHECK(ctx_nc != NULL);
    rc = tripi_vision_encode_ctx(ctx_nc, &fx.spec, img, img_w, img_h, out_nc, n_out);
    TEST_CHECK(rc == n_out);
    unsetenv("TRIPI_VIS_WEIGHT_CACHE_MB");

    const int n_tot = n_out * proj_dim;
    /* Cold vs warm cache hit MUST be 100% bit-exact! */
    TEST_CHECK(memcmp(out_c4, out_c4b, (size_t)n_tot * sizeof(float)) == 0);
    /* 4-thread cached vs 1-thread cached vs hoisted uncached MUST match within 1e-5! */
    compare_vecs("cached(nt=4) vs cached(nt=1)", out_c4, out_c1, n_tot, 0.999999, 1e-5);
    compare_vecs("cached(nt=4) vs hoisted(cache=0)", out_c4, out_nc, n_tot, 0.999999, 1e-5);
    /* Compare against independent FP32 scalar reference (BF16 BFMMLA quantization noise ~1e-2) */
    compare_vecs("cached(nt=4) vs FP32 reference", out_c4, out_ref, n_tot, 0.9995, 0.05);

    /* 4. Small-budget LRU eviction check (TRIPI_VIS_WEIGHT_CACHE_MB=1) */
    if (fmt == TEST_GGML_F16 || fmt == TEST_GGML_BF16) {
        float *out_lru = (float *)calloc((size_t)n_tot, sizeof(float));
        TEST_CHECK(out_lru != NULL);
        setenv("TRIPI_VIS_WEIGHT_CACHE_MB", "1", 1);
        TriPiVisionCtx *ctx_lru = tripi_vision_ctx_create(4);
        TEST_CHECK(ctx_lru != NULL);
        rc = tripi_vision_encode_ctx(ctx_lru, &fx.spec, img, img_w, img_h, out_lru, n_out);
        TEST_CHECK(rc == n_out);
        unsetenv("TRIPI_VIS_WEIGHT_CACHE_MB");
        TEST_CHECK(memcmp(out_c4, out_lru, (size_t)n_tot * sizeof(float)) == 0);
        tripi_vision_ctx_destroy(ctx_lru);
        free(out_lru);
    }

    /* 4b. Garbage TRIPI_VIS_WEIGHT_CACHE_MB keeps default budget (matches cached output bit-identically) */
    if (fmt == TEST_GGML_F16 && (H / nh) == 64) {
        float *out_bad = (float *)calloc((size_t)n_tot, sizeof(float));
        TEST_CHECK(out_bad != NULL);
        setenv("TRIPI_VIS_WEIGHT_CACHE_MB", "not_a_number", 1);
        TriPiVisionCtx *ctx_bad = tripi_vision_ctx_create(4);
        TEST_CHECK(ctx_bad != NULL);
        rc = tripi_vision_encode_ctx(ctx_bad, &fx.spec, img, img_w, img_h, out_bad, n_out);
        TEST_CHECK(rc == n_out);
        unsetenv("TRIPI_VIS_WEIGHT_CACHE_MB");
        TEST_CHECK(memcmp(out_c4, out_bad, (size_t)n_tot * sizeof(float)) == 0);
        tripi_vision_ctx_destroy(ctx_bad);
        free(out_bad);
    }

    /* 5. Content-fingerprint invalidation test: mutate mm0 weight IN PLACE at the exact same pointer! */
    if (fmt == TEST_GGML_F16 || fmt == TEST_GGML_BF16) {
        uint16_t *mw = (uint16_t *)(uintptr_t)fx.spec.mm0.w;
        size_t cnt = (size_t)proj_dim * (size_t)H;
        for (size_t i = 0; i < cnt; i++) {
            float v = (fmt == TEST_GGML_F16) ? f16_to_f32(mw[i]) : bf16_to_f32(mw[i]);
            float nv = -v * 1.5f;
            mw[i] = (fmt == TEST_GGML_F16) ? f32_to_f16(nv) : f32_to_bf16(nv);
        }
        float *out_mut_ref = (float *)calloc((size_t)n_tot, sizeof(float));
        float *out_mut_got = (float *)calloc((size_t)n_tot, sizeof(float));
        TEST_CHECK(out_mut_ref && out_mut_got);
        ref_gemma4v_encode(&fx.spec, img, img_w, img_h, out_mut_ref);
        rc = tripi_vision_encode_ctx(ctx4, &fx.spec, img, img_w, img_h, out_mut_got, n_out);
        TEST_CHECK(rc == n_out);
        compare_vecs("mutated-in-place cache invalidation", out_mut_got, out_mut_ref, n_tot, 0.9995, 0.08);
        free(out_mut_ref);
        free(out_mut_got);
    }

    tripi_vision_ctx_destroy(ctx4);
    tripi_vision_ctx_destroy(ctx1);
    tripi_vision_ctx_destroy(ctx_nc);
    free(img); free(out_ref); free(out_c4); free(out_c4b); free(out_c1); free(out_nc);
    fx_free(&fx);
}

int main(void) {
#ifdef __ARM_FEATURE_BF16_VECTOR_ARITHMETIC
    printf("=== TriPi Gemma4V ViT Parity Test (AArch64 NEON + BFMMLA ACTIVE!) ===\n");
#else
    printf("=== TriPi Gemma4V ViT Parity Test (Portable Fallback) ===\n");
#endif

    /* 1. F16 standard Gemma4V (n_pos=36 -> 4-query quads, dh=32, QAT clamp + std_bias/scale) */
    run_case("Gemma4V F16 standard + clamp + std", 2, 128, 256, 4, 4, 3, 24, 24, 96,
             TEST_GGML_F16, true, true);

    /* 2. F16 odd n_pos=27 (9x3 grid -> exercises 4-query + 2-query + 1-query tails!) & dh=24 (d+16 + d+8!) & odd proj_dim=67! */
    run_case("Gemma4V F16 odd n_pos=27 dh=24 N=67", 2, 96, 192, 4, 4, 3, 36, 12, 67,
             TEST_GGML_F16, true, false);

    /* 3. F16 large K=3072 (exact Gemma4V ff_down K > 2048 -> L2 mb_step=32, n_pos=36 -> 2 mb tiles + m_blk=4 tail!) */
    run_case("Gemma4V F16 large K=3072 multi-mb", 1, 64, 3072, 4, 4, 2, 24, 24, 70,
             TEST_GGML_F16, false, true);

    /* 4. BF16 large K=4096 (L2 mb_step=16, n_pos=36 -> 3 mb tiles [16,16,4] & >1 MiB LRU eviction!) */
    run_case("Gemma4V BF16 large K=4096 multi-mb+LRU", 1, 64, 4096, 4, 4, 2, 24, 24, 64,
             TEST_GGML_BF16, true, true);

    /* 5. F16 dh=64 (exact Gemma4V head_dim=64 -> 4x d+16 unrolled 4-query P@V + invalid env fallback) */
    run_case("Gemma4V F16 dh=64 (4x d+16 P@V)", 2, 128, 256, 2, 4, 2, 24, 24, 64,
             TEST_GGML_F16, true, true);

    /* 6. F32 reference path check (exercises fused vis_norm_add_rows & 4-query attention with F32 weights) */
    run_case("Gemma4V F32 4-query attn + norm_add", 2, 128, 256, 4, 4, 2, 24, 24, 64,
             TEST_GGML_F32, false, true);

    printf("ALL GEMMA4V VIT PARITY TESTS PASSED!\n");
    return 0;
}
