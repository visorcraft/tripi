// Silicon-native Multi-Architecture Vision Encoder (Gemma 4V, Qwen3VL/Qwen4, SigLIP/LFM2)
// for TriPi CIX P1 Engine (ARMv9.2 NEON BF16/FP32/Q8_0/Q4_K 8-core Cortex-A720).
// Directly consumes CHW FP32 frames from Linlon VPU DMA-BUF (`libtripi_vpu.so`) or still images.

#define _GNU_SOURCE
#include <vulkan/vulkan.h>

#include "tripi_vision.h"
#include "tripi_arm_bfmmla.h"
#include "tripi_affinity.h"
#include "tripi_cpu_topo.h"
#include "tripi_executor.h"
#include "tripi_vk_common.h"
#include "tripi_quant.inc"

#include <errno.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// ============================================================================
// Mali-G720 Valhall Vulkan Co-Execution Context (Explicit TriPiVkContext)
// ============================================================================
typedef struct {
    TriPiVkContext       *vk;
    TriPiVkNativeHandles  vkh;
    VkCommandBuffer       cb;
    VkFence               fence;
    TriPiVkBuffer         bw, bx, bb, bsx, by;
    TriPiVkPipeline       pipe;
    int                   mode;       // 1 = BF16->FP32, 2 = W8A8 INT8 dotPacked4x8EXT
    int                   max_tokens;
    int                   max_K;
    int                   max_N_gpu;
    _Atomic int           faulted;
} TriPiVisionGpu;

/* S2: Persistent process-lifetime vision GPU quarantine latch and cross-DSO fault bridge.
 * Bit/reason values match TriPiLeaseDeviceDomain / TriPiDevFaultReason in tripi_device_lease.h. */
typedef void (*VisFaultNotifyFn)(uint32_t dom_mask, int reason, const char *detail);
#define VIS_DEV_GPU_VISION_BIT  (1u << 5)
#define VIS_FAULT_GPU_VISION_TO 4

static _Atomic int       g_vis_gpu_quarantined = 0;
static _Atomic uintptr_t g_vis_fault_cb        = 0;

static inline bool vis_gpu_is_faulted_ptr(const TriPiVisionGpu *g) {
    if (!g) return false;
    return atomic_load_explicit(&g->faulted, memory_order_acquire) != 0 ||
           tripi_vk_ctx_is_faulted(g->vk);
}

__attribute__((visibility("default")))
void tripi_vision_set_fault_callback(VisFaultNotifyFn cb) {
    uintptr_t raw = 0u;
    memcpy(&raw, &cb, sizeof(cb));
    atomic_store_explicit(&g_vis_fault_cb, raw, memory_order_release);
}

__attribute__((visibility("default")))
int tripi_vision_gpu_is_faulted(const TriPiVisSpec *spec) {
    if (atomic_load_explicit(&g_vis_gpu_quarantined, memory_order_acquire) != 0) return 1;
    if (spec && spec->gpu_ctx) {
        const TriPiVisionGpu *g = (const TriPiVisionGpu *)spec->gpu_ctx;
        return vis_gpu_is_faulted_ptr(g) ? 1 : 0;
    }
    return 0;
}

static void vis_notify_global_fault(uint32_t dom_mask, int reason, const char *detail) {
    atomic_store_explicit(&g_vis_gpu_quarantined, 1, memory_order_release);
    uintptr_t raw = atomic_load_explicit(&g_vis_fault_cb, memory_order_acquire);
    VisFaultNotifyFn cb = NULL;
    memcpy(&cb, &raw, sizeof(cb));
    if (cb) cb(dom_mask ? dom_mask : VIS_DEV_GPU_VISION_BIT,
               reason ? reason : VIS_FAULT_GPU_VISION_TO, detail);
}

static void vis_vk_fault_bridge(void *user, uint32_t dom_mask, int reason, const char *detail) {
    TriPiVisionGpu *gpu = (TriPiVisionGpu *)user;
    if (gpu) atomic_store_explicit(&gpu->faulted, 1, memory_order_release);
    vis_notify_global_fault(dom_mask, reason, detail);
}

static void vis_mark_gpu_faulted(TriPiVisionGpu *gpu, const char *detail) {
    if (gpu) {
        atomic_store_explicit(&gpu->faulted, 1, memory_order_release);
        if (gpu->vk) {
            /* Latch ctx->faulted and fire vis_vk_fault_bridge -> vis_notify_global_fault. */
            tripi_vk_ctx_record_fault(gpu->vk, VIS_DEV_GPU_VISION_BIT,
                                      VIS_FAULT_GPU_VISION_TO, 0, detail);
            return;
        }
    }
    vis_notify_global_fault(VIS_DEV_GPU_VISION_BIT, VIS_FAULT_GPU_VISION_TO, detail);
}

static int vis_vk_status_to_errno(TriPiVkStatus st) {
    switch (st) {
        case TRIPI_VK_OK:              return 0;
        case TRIPI_VK_ERR_INVALID_ARG: return -EINVAL;
        case TRIPI_VK_ERR_NO_VULKAN:
        case TRIPI_VK_ERR_NO_DEVICE:
        case TRIPI_VK_ERR_NO_QUEUE:
        case TRIPI_VK_ERR_NO_MEM_TYPE: return -ENODEV;
        case TRIPI_VK_ERR_OOM:
        case TRIPI_VK_ERR_MAP_FAILED:  return -ENOMEM;
        case TRIPI_VK_ERR_SPV_IO:      return -ENOENT;
        case TRIPI_VK_ERR_SPV_INVALID: return -EINVAL;
        case TRIPI_VK_ERR_TIMEOUT:     return -ETIMEDOUT;
        case TRIPI_VK_ERR_PIPELINE:
        case TRIPI_VK_ERR_VK_CALL:
        case TRIPI_VK_ERR_QUARANTINED:
        case TRIPI_VK_ERR_SUBMIT:      return -EIO;
    }
    return -EIO;
}

static void vis_gpu_destroy(TriPiVisionGpu *g);

static int vis_vk_fail_err(TriPiVisionGpu *g, TriPiVkStatus st, const TriPiVkError *vk_err, const char *op) {
    fprintf(stderr, "[tripi_vision] Vulkan %s failed (%s, VkResult=%d): %s\n",
            op, tripi_vk_status_str(st), vk_err ? (int)vk_err->vk_result : 0,
            (vk_err && vk_err->msg[0]) ? vk_err->msg : "");
    vis_gpu_destroy(g);
    return vis_vk_status_to_errno(st);
}

static void vis_gpu_destroy(TriPiVisionGpu *g) {
    if (!g) return;
    if (vis_gpu_is_faulted_ptr(g)) {
        /* S2 safety: after a vision GPU timeout/submit fault, never call vkDeviceWaitIdle()
         * or free potentially live Vulkan buffers/device (prevents PanVK hang/UAF).
         * tripi_vk_ctx_destroy() honors ctx->faulted and frees only host context memory. */
        fprintf(stderr, "[tripi_vision] skipping Vulkan teardown on quarantined vision GPU context\n");
        if (g->vk) {
            if (!tripi_vk_ctx_is_faulted(g->vk)) {
                tripi_vk_ctx_record_fault(g->vk, VIS_DEV_GPU_VISION_BIT,
                                          VIS_FAULT_GPU_VISION_TO, 0, "quarantined destroy");
            }
            tripi_vk_ctx_destroy(g->vk);
            g->vk = NULL;
        }
        free(g);
        return;
    }
    if (g->vk) {
        if (g->vkh.dev) {
            tripi_vk_ctx_lock_queue(g->vk);
            vkDeviceWaitIdle(g->vkh.dev);
            tripi_vk_ctx_unlock_queue(g->vk);
            if (g->fence) {
                vkDestroyFence(g->vkh.dev, g->fence, NULL);
                g->fence = VK_NULL_HANDLE;
            }
        }
        tripi_vk_ctx_free_cmd_buf(g->vk, &g->cb);
        tripi_vk_pipe_destroy(g->vk, &g->pipe);
        tripi_vk_buf_destroy(g->vk, &g->bw);
        tripi_vk_buf_destroy(g->vk, &g->bx);
        tripi_vk_buf_destroy(g->vk, &g->bb);
        tripi_vk_buf_destroy(g->vk, &g->bsx);
        tripi_vk_buf_destroy(g->vk, &g->by);
        tripi_vk_ctx_destroy(g->vk);
        g->vk = NULL;
    }
    free(g);
}

static int vis_gpu_fmt_enabled(int fmt) {
    if (fmt == TRIPI_GGML_BF16) return 1;
    if (fmt == TRIPI_GGML_F16) {
        const char *e = getenv("TRIPI_VIS_GPU_F16");
        return !(e && e[0] == '0' && e[1] == '\0');
    }
    if (fmt == TRIPI_GGML_Q8_0) {
        const char *e = getenv("TRIPI_VIS_GPU_Q80");
        return !(e && e[0] == '0' && e[1] == '\0');
    }
    return 0;
}

static int vis_gpu_plan_lin(TriPiVisLinear *lin, int N, int K, float frac, int mode,
                            size_t *w_v4_cur, size_t *b_f_cur, int *max_K, int *max_N_gpu) {
    lin->gpu_n_slice = 0;
    lin->gpu_w_off   = 0;
    lin->gpu_b_off   = UINT32_MAX;
    if (!lin->w || !vis_gpu_fmt_enabled(lin->fmt)) return 0;
    int k_align = (mode == 2) ? 32 : 16;
    if (N < 768 || K < 768 || (K % k_align) != 0 || (size_t)N * (size_t)K < 2000000ULL) return 0;
    int ng = ((int)((float)N * frac + 16.0f)) & ~31;
    if (ng < 128) ng = 0;
    if (N - ng < 256) ng = (N - 256) & ~31;
    if (ng <= 0) return 0;
    lin->gpu_n_slice = ng;
    lin->gpu_w_off   = (uint32_t)(*w_v4_cur);
    if (mode == 2) {
        // I8: 16 int8s per ivec4 -> (K / 16) * ng; wb_buf holds vec2(s_w, bias) -> ng vec2s
        *w_v4_cur += (size_t)(K / 16) * (size_t)ng;
        lin->gpu_b_off = (uint32_t)(*b_f_cur);
        *b_f_cur += (size_t)ng;
    } else {
        // BF16: 8 bf16s per uvec4 -> (K / 8) * ng
        *w_v4_cur += (size_t)(K / 8) * (size_t)ng;
        if (lin->b) {
            lin->gpu_b_off = (uint32_t)(*b_f_cur);
            *b_f_cur += (size_t)ng;
        }
    }
    if (K > *max_K) *max_K = K;
    if (ng > *max_N_gpu) *max_N_gpu = ng;
    return 1;
}

static inline float vis_bf16_to_f32_scalar(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static inline uint16_t vis_f32_to_bf16_rne(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

static int vis_gpu_pack_lin(const TriPiVisLinear *lin, int N, int K, int mode,
                            void *w_base, float *b_base) {
    if (!lin->w || lin->gpu_n_slice <= 0) return 0;
    const int ng = lin->gpu_n_slice;
    const int n0 = N - ng;
    const uint8_t *wraw = (const uint8_t *)lin->w;
    const size_t rb = tripi_ggml_row_bytes(lin->fmt, K);
    float *rtmp = NULL;
    if (lin->fmt != TRIPI_GGML_BF16) {
        rtmp = (float *)malloc((size_t)K * sizeof(float));
        if (!rtmp) return -ENOMEM;
    }
    if (mode == 2) {
        // Quantize each column to symmetric per-channel int8 and transpose into [K/16, ng, 16B]
        const int kv16 = K / 16;
        int8_t *wdst = (int8_t *)w_base + (size_t)lin->gpu_w_off * 16;
        float  *wb   = b_base + (size_t)lin->gpu_b_off * 2;
        for (int c = 0; c < ng; c++) {
            float amax = 0.0f;
            if (lin->fmt == TRIPI_GGML_BF16) {
                const uint16_t *row = (const uint16_t *)(wraw + (size_t)(n0 + c) * rb);
                for (int k = 0; k < K; k++) {
                    float v = fabsf(vis_bf16_to_f32_scalar(row[k]));
                    if (v > amax) amax = v;
                }
            } else {
                tripi_dequant_row(wraw + (size_t)(n0 + c) * rb, lin->fmt, K, rtmp);
                for (int k = 0; k < K; k++) {
                    float v = fabsf(rtmp[k]);
                    if (v > amax) amax = v;
                }
            }
            float sw = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
            float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
            wb[(size_t)c * 2 + 0] = sw;
            wb[(size_t)c * 2 + 1] = lin->b ? lin->b[n0 + c] : 0.0f;
            for (int g = 0; g < kv16; g++) {
                int8_t *dst = wdst + ((size_t)g * ng + c) * 16;
                if (lin->fmt == TRIPI_GGML_BF16) {
                    const uint16_t *row = (const uint16_t *)(wraw + (size_t)(n0 + c) * rb);
                    for (int j = 0; j < 16; j++) {
                        int qi = (int)lrintf(vis_bf16_to_f32_scalar(row[g * 16 + j]) * inv);
                        dst[j] = (int8_t)(qi > 127 ? 127 : (qi < -127 ? -127 : qi));
                    }
                } else {
                    for (int j = 0; j < 16; j++) {
                        int qi = (int)lrintf(rtmp[g * 16 + j] * inv);
                        dst[j] = (int8_t)(qi > 127 ? 127 : (qi < -127 ? -127 : qi));
                    }
                }
            }
        }
        free(rtmp);
        return 0;
    }
    const int kv4 = K / 8;
    uint16_t *wdst = (uint16_t *)w_base + (size_t)lin->gpu_w_off * 8;
    if (lin->fmt == TRIPI_GGML_BF16) {
        const uint16_t *wsrc = (const uint16_t *)lin->w;
        for (int g = 0; g < kv4; g++) {
            uint16_t *dg = wdst + (size_t)g * ng * 8;
            for (int c = 0; c < ng; c++) {
                memcpy(dg + (size_t)c * 8, wsrc + (size_t)(n0 + c) * K + (size_t)g * 8, 16);
            }
        }
    } else {
        for (int c = 0; c < ng; c++) {
            tripi_dequant_row(wraw + (size_t)(n0 + c) * rb, lin->fmt, K, rtmp);
            for (int g = 0; g < kv4; g++) {
                uint16_t *dc = wdst + ((size_t)g * ng + c) * 8;
                for (int j = 0; j < 8; j++) dc[j] = vis_f32_to_bf16_rne(rtmp[g * 8 + j]);
            }
        }
    }
    free(rtmp);
    if (lin->b && lin->gpu_b_off != UINT32_MAX) {
        memcpy(b_base + lin->gpu_b_off, lin->b + n0, (size_t)ng * sizeof(float));
    }
    return 0;
}

uint32_t tripi_vision_abi_version(void) {
    return TRIPI_VISION_ABI_VERSION;
}

static int vis_validate_spec(const TriPiVisSpec *spec) {
    if (!spec || !spec->layers || spec->n_layers <= 0 ||
        spec->H <= 0 || spec->FF <= 0 || spec->n_heads <= 0 ||
        spec->patch_size <= 0 || spec->proj_dim <= 0) {
        return -EINVAL;
    }
    const int nh = spec->n_heads;
    const int nkv = (spec->n_kv_heads > 0) ? spec->n_kv_heads : nh;
    if (nkv <= 0 || nkv > nh || (spec->H % nh) != 0 || (nh % nkv) != 0) {
        return -EINVAL;
    }
    const int dh = spec->H / nh;
    if ((spec->arch == TRIPI_VIS_ARCH_GEMMA4V || spec->arch == TRIPI_VIS_ARCH_QWEN3VL ||
         spec->arch == TRIPI_VIS_ARCH_MUSE_GLIMMER || spec->arch == TRIPI_VIS_ARCH_LFM3VL) &&
        ((dh % 4) != 0 || dh > 256)) {
        return -EINVAL;
    }
    for (int l = 0; l < spec->n_layers; l++) {
        const TriPiVisLayer *L = &spec->layers[l];
        if (L->conv2d_in_proj.w || L->conv2d_out_proj.w || L->conv2d_spatial_w) {
            if (!L->conv2d_in_proj.w || !L->conv2d_out_proj.w || !L->conv2d_spatial_w) return -EINVAL;
        } else {
            if ((!L->qkv.w && (!L->q.w || !L->k.w || !L->v.w)) || !L->o.w) return -EINVAL;
        }
        if (!L->ff_up.w || !L->ff_down.w) return -EINVAL;
    }
    if (!spec->mm0.w) return -EINVAL;
    if (spec->arch == TRIPI_VIS_ARCH_MUSE_GLIMMER && (!spec->mm1.w || !spec->mm2.w)) return -EINVAL;
    if (spec->arch == TRIPI_VIS_ARCH_MINICPMV47) {
        if (spec->n_merge != 2 && spec->n_merge != 4) return -EINVAL;
        if (!spec->pos_embd || spec->pos_grid_size <= 0) return -EINVAL;
        if (!spec->post_ln_w || !spec->mm_in_norm_w) return -EINVAL;
        if (!spec->mm2.w || spec->mm0_out_dim <= 0) return -EINVAL;
        if (spec->n_merge == 4) {
            if (spec->vit_merger_insert_layer < 0 || spec->vit_merger_insert_layer >= spec->n_layers) return -EINVAL;
            if (spec->vit_merger_ff <= 0) return -EINVAL;
            if (!spec->vit_merger_ln1_w || !spec->vit_merger_ds_ln_w ||
                !spec->vit_merger_q.w || !spec->vit_merger_k.w ||
                !spec->vit_merger_v.w || !spec->vit_merger_o.w ||
                !spec->vit_merger_ds_up.w || !spec->vit_merger_ds_down.w) {
                return -EINVAL;
            }
        }
    }
    return 0;
}

int tripi_vision_gpu_attach_ex(TriPiVisSpec *spec, const char *spv_path, float gpu_frac, int max_tokens, int gpu_mode) {
    if (!spec || !spv_path || !spec->layers || gpu_frac <= 0.01f) return -EINVAL;
    if (gpu_mode != 1 && gpu_mode != 2) return -EINVAL;
    if (atomic_load_explicit(&g_vis_gpu_quarantined, memory_order_acquire) != 0) {
        fprintf(stderr, "[tripi_vision] refusing GPU attach: vision GPU is quarantined after prior timeout/fault\n");
        return -EIO;
    }
    if (vis_validate_spec(spec) != 0) return -EINVAL;
    if (spec->gpu_ctx) tripi_vision_gpu_detach(spec);

    const int H = spec->H, FF = spec->FF, nm = spec->n_merge > 0 ? spec->n_merge : 1;
    const int nh = spec->n_heads;
    const int nkv = (spec->n_kv_heads > 0) ? spec->n_kv_heads : nh;
    const int kv_dim = nkv * (H / nh);
    const int qkv_dim = H + 2 * kv_dim;
    TriPiVisLayer *layers = (TriPiVisLayer *)spec->layers;

    // 1. Plan total GPU weight/bias footprint for trailing `gpu_frac` columns of all eligible BF16 linears
    size_t w_v4_tot = 0, b_f_tot = 0;
    int max_K = H, max_N_gpu = 0, n_attached = 0;
    for (int l = 0; l < spec->n_layers; l++) {
        TriPiVisLayer *L = &layers[l];
        if (L->conv2d_in_proj.w) {
            n_attached += vis_gpu_plan_lin(&L->conv2d_in_proj,  3 * H, H, gpu_frac, gpu_mode, &w_v4_tot, &b_f_tot, &max_K, &max_N_gpu);
            n_attached += vis_gpu_plan_lin(&L->conv2d_out_proj, H,     H, gpu_frac, gpu_mode, &w_v4_tot, &b_f_tot, &max_K, &max_N_gpu);
        } else {
            if (L->qkv.w) {
                n_attached += vis_gpu_plan_lin(&L->qkv, qkv_dim, H, gpu_frac, gpu_mode, &w_v4_tot, &b_f_tot, &max_K, &max_N_gpu);
            } else {
                n_attached += vis_gpu_plan_lin(&L->q, H,      H, gpu_frac, gpu_mode, &w_v4_tot, &b_f_tot, &max_K, &max_N_gpu);
                n_attached += vis_gpu_plan_lin(&L->k, kv_dim, H, gpu_frac, gpu_mode, &w_v4_tot, &b_f_tot, &max_K, &max_N_gpu);
                n_attached += vis_gpu_plan_lin(&L->v, kv_dim, H, gpu_frac, gpu_mode, &w_v4_tot, &b_f_tot, &max_K, &max_N_gpu);
            }
            n_attached += vis_gpu_plan_lin(&L->o, H, H, gpu_frac, gpu_mode, &w_v4_tot, &b_f_tot, &max_K, &max_N_gpu);
        }
        if (L->ff_gate.w) {
            n_attached += vis_gpu_plan_lin(&L->ff_gate, FF, H, gpu_frac, gpu_mode, &w_v4_tot, &b_f_tot, &max_K, &max_N_gpu);
        }
        n_attached += vis_gpu_plan_lin(&L->ff_up,   FF, H,  gpu_frac, gpu_mode, &w_v4_tot, &b_f_tot, &max_K, &max_N_gpu);
        n_attached += vis_gpu_plan_lin(&L->ff_down, H,  FF, gpu_frac, gpu_mode, &w_v4_tot, &b_f_tot, &max_K, &max_N_gpu);
    }
    if (spec->arch == TRIPI_VIS_ARCH_QWEN3VL || spec->arch == TRIPI_VIS_ARCH_LFM3VL) {
        int mdim = nm * nm * H;
        int mid  = spec->mm0_out_dim > 0 ? spec->mm0_out_dim : mdim;
        n_attached += vis_gpu_plan_lin(&spec->mm0, mid, mdim, gpu_frac, gpu_mode, &w_v4_tot, &b_f_tot, &max_K, &max_N_gpu);
        if (spec->mm2.w) {
            n_attached += vis_gpu_plan_lin(&spec->mm2, spec->proj_dim, mid, gpu_frac, gpu_mode, &w_v4_tot, &b_f_tot, &max_K, &max_N_gpu);
        }
    } else if (spec->arch == TRIPI_VIS_ARCH_MUSE_GLIMMER) {
        int mdim = nm * nm * H;
        int mid0 = spec->mm0_out_dim > 0 ? spec->mm0_out_dim : mdim;
        int mid1 = spec->mm1_out_dim > 0 ? spec->mm1_out_dim : mid0;
        n_attached += vis_gpu_plan_lin(&spec->mm0, mid0, mdim, gpu_frac, gpu_mode, &w_v4_tot, &b_f_tot, &max_K, &max_N_gpu);
        if (spec->mm1.w) {
            n_attached += vis_gpu_plan_lin(&spec->mm1, mid1, mid0, gpu_frac, gpu_mode, &w_v4_tot, &b_f_tot, &max_K, &max_N_gpu);
        }
        if (spec->mm2.w) {
            n_attached += vis_gpu_plan_lin(&spec->mm2, spec->proj_dim, spec->mm1.w ? mid1 : mid0, gpu_frac, gpu_mode, &w_v4_tot, &b_f_tot, &max_K, &max_N_gpu);
        }
    } else if (spec->arch == TRIPI_VIS_ARCH_MINICPMV47) {
        if (spec->n_merge == 4 && spec->vit_merger_insert_layer >= 0) {
            int mdim = 4 * H;
            int vff  = spec->vit_merger_ff;
            n_attached += vis_gpu_plan_lin(&spec->vit_merger_q,       H,   H,    gpu_frac, gpu_mode, &w_v4_tot, &b_f_tot, &max_K, &max_N_gpu);
            n_attached += vis_gpu_plan_lin(&spec->vit_merger_k,       H,   H,    gpu_frac, gpu_mode, &w_v4_tot, &b_f_tot, &max_K, &max_N_gpu);
            n_attached += vis_gpu_plan_lin(&spec->vit_merger_v,       H,   H,    gpu_frac, gpu_mode, &w_v4_tot, &b_f_tot, &max_K, &max_N_gpu);
            n_attached += vis_gpu_plan_lin(&spec->vit_merger_o,       H,   H,    gpu_frac, gpu_mode, &w_v4_tot, &b_f_tot, &max_K, &max_N_gpu);
            n_attached += vis_gpu_plan_lin(&spec->vit_merger_ds_up,   vff, mdim, gpu_frac, gpu_mode, &w_v4_tot, &b_f_tot, &max_K, &max_N_gpu);
            n_attached += vis_gpu_plan_lin(&spec->vit_merger_ds_down, H,   vff,  gpu_frac, gpu_mode, &w_v4_tot, &b_f_tot, &max_K, &max_N_gpu);
        }
        int mdim = 4 * H;
        int mid  = spec->mm0_out_dim > 0 ? spec->mm0_out_dim : mdim;
        n_attached += vis_gpu_plan_lin(&spec->mm0, mid, mdim, gpu_frac, gpu_mode, &w_v4_tot, &b_f_tot, &max_K, &max_N_gpu);
        if (spec->mm2.w) {
            n_attached += vis_gpu_plan_lin(&spec->mm2, spec->proj_dim, mid, gpu_frac, gpu_mode, &w_v4_tot, &b_f_tot, &max_K, &max_N_gpu);
        }
    }
    if (n_attached == 0 || w_v4_tot == 0) return -ENOTSUP;

    // 2. Initialize explicit TriPiVkContext compute handle + command buffer + fence
    TriPiVisionGpu *g = (TriPiVisionGpu *)calloc(1, sizeof(*g));
    if (!g) return -ENOMEM;
    g->mode       = gpu_mode;
    g->max_tokens = max_tokens > 0 ? max_tokens : 1024;
    g->max_K      = max_K;
    g->max_N_gpu  = max_N_gpu;
    atomic_init(&g->faulted, 0);

    TriPiVkError vk_err;
    TriPiVkContextConfig vk_cfg;
    memset(&vk_cfg, 0, sizeof(vk_cfg));
    vk_cfg.prefer_integrated       = true;
    vk_cfg.require_shader_dot_prod = (gpu_mode == 2);
    vk_cfg.descriptor_max_sets     = 4u;
    vk_cfg.descriptor_count        = 16u;
    vk_cfg.fault_cb                = vis_vk_fault_bridge;
    vk_cfg.fault_cb_user           = g;
    vk_cfg.fault_domain_mask       = VIS_DEV_GPU_VISION_BIT;

    TriPiVkStatus st = tripi_vk_ctx_create(&vk_cfg, &g->vk, &vk_err);
    if (st != TRIPI_VK_OK) return vis_vk_fail_err(g, st, &vk_err, "tripi_vk_ctx_create");

    st = tripi_vk_ctx_native_handles(g->vk, &g->vkh);
    if (st != TRIPI_VK_OK) return vis_vk_fail_err(g, st, NULL, "tripi_vk_ctx_native_handles");

    st = tripi_vk_ctx_alloc_cmd_buf(g->vk, &g->cb, &vk_err);
    if (st != TRIPI_VK_OK) return vis_vk_fail_err(g, st, &vk_err, "tripi_vk_ctx_alloc_cmd_buf");

    VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    VkResult vr = vkCreateFence(g->vkh.dev, &fci, NULL, &g->fence);
    if (vr != VK_SUCCESS) {
        vk_err.code = TRIPI_VK_ERR_OOM;
        vk_err.vk_result = (int32_t)vr;
        snprintf(vk_err.msg, sizeof(vk_err.msg), "vkCreateFence failed");
        return vis_vk_fail_err(g, TRIPI_VK_ERR_OOM, &vk_err, "vkCreateFence");
    }

    // 3. Allocate zero-copy Vulkan storage buffers via TriPiVkContext (4 for BF16: W,X,B,Y; 5 for I8: W,X,WB,SX,Y)
    size_t w_bytes  = w_v4_tot * 16u;
    size_t x_bytes  = (size_t)g->max_tokens * (size_t)g->max_K * (gpu_mode == 2 ? 1u : 2u);
    size_t b_bytes  = (b_f_tot > 0 ? b_f_tot : 64u) * (gpu_mode == 2 ? (2u * sizeof(float)) : sizeof(float));
    size_t sx_bytes = (size_t)g->max_tokens * sizeof(float);
    size_t y_bytes  = (size_t)g->max_tokens * (size_t)g->max_N_gpu * sizeof(float);
    if (w_bytes  < 256u) w_bytes  = 256u;
    if (x_bytes  < 256u) x_bytes  = 256u;
    if (b_bytes  < 256u) b_bytes  = 256u;
    if (sx_bytes < 256u) sx_bytes = 256u;
    if (y_bytes  < 256u) y_bytes  = 256u;

    if ((st = tripi_vk_buf_create(g->vk, w_bytes, &g->bw, &vk_err)) != TRIPI_VK_OK ||
        (st = tripi_vk_buf_create(g->vk, x_bytes, &g->bx, &vk_err)) != TRIPI_VK_OK ||
        (st = tripi_vk_buf_create(g->vk, b_bytes, &g->bb, &vk_err)) != TRIPI_VK_OK ||
        (gpu_mode == 2 && (st = tripi_vk_buf_create(g->vk, sx_bytes, &g->bsx, &vk_err)) != TRIPI_VK_OK) ||
        (st = tripi_vk_buf_create(g->vk, y_bytes, &g->by, &vk_err)) != TRIPI_VK_OK) {
        return vis_vk_fail_err(g, st, &vk_err, "tripi_vk_buf_create");
    }

    // 4. Load & validate SPIR-V compute shader + build pipeline & bound descriptor set via TriPiVkContext
    const int nb = (gpu_mode == 2) ? 5 : 4;
    const uint32_t pc_sz = (gpu_mode == 2) ? 32u : 40u;
    const TriPiVkBuffer *bufs_bf[4] = { &g->bw, &g->bx, &g->bb, &g->by };
    const TriPiVkBuffer *bufs_i8[5] = { &g->bw, &g->bx, &g->bb, &g->bsx, &g->by };
    const TriPiVkBuffer *const *bufs = (gpu_mode == 2) ? bufs_i8 : bufs_bf;
    st = tripi_vk_pipe_create_from_file(g->vk, spv_path, nb, bufs, pc_sz, &g->pipe, &vk_err);
    if (st != TRIPI_VK_OK) {
        return vis_vk_fail_err(g, st, &vk_err, "tripi_vk_pipe_create_from_file");
    }

    // 5. Pack trailing GPU columns once into coalesced Valhall layout
    void  *w_base = g->bw.mapped;
    float *b_base = (float *)g->bb.mapped;
    int pack_rc = 0;
    for (int l = 0; l < spec->n_layers && pack_rc == 0; l++) {
        const TriPiVisLayer *L = &layers[l];
        if (L->conv2d_in_proj.w) {
            if ((pack_rc = vis_gpu_pack_lin(&L->conv2d_in_proj,  3 * H, H, gpu_mode, w_base, b_base)) != 0) break;
            if ((pack_rc = vis_gpu_pack_lin(&L->conv2d_out_proj, H,     H, gpu_mode, w_base, b_base)) != 0) break;
        } else {
            if (L->qkv.w) {
                if ((pack_rc = vis_gpu_pack_lin(&L->qkv, qkv_dim, H, gpu_mode, w_base, b_base)) != 0) break;
            } else {
                if ((pack_rc = vis_gpu_pack_lin(&L->q, H,      H, gpu_mode, w_base, b_base)) != 0) break;
                if ((pack_rc = vis_gpu_pack_lin(&L->k, kv_dim, H, gpu_mode, w_base, b_base)) != 0) break;
                if ((pack_rc = vis_gpu_pack_lin(&L->v, kv_dim, H, gpu_mode, w_base, b_base)) != 0) break;
            }
            if ((pack_rc = vis_gpu_pack_lin(&L->o, H, H, gpu_mode, w_base, b_base)) != 0) break;
        }
        if (L->ff_gate.w && (pack_rc = vis_gpu_pack_lin(&L->ff_gate, FF, H, gpu_mode, w_base, b_base)) != 0) break;
        if ((pack_rc = vis_gpu_pack_lin(&L->ff_up,   FF, H,  gpu_mode, w_base, b_base)) != 0) break;
        if ((pack_rc = vis_gpu_pack_lin(&L->ff_down, H,  FF, gpu_mode, w_base, b_base)) != 0) break;
    }
    if (pack_rc == 0 && (spec->arch == TRIPI_VIS_ARCH_QWEN3VL || spec->arch == TRIPI_VIS_ARCH_LFM3VL)) {
        int mdim = nm * nm * H;
        int mid  = spec->mm0_out_dim > 0 ? spec->mm0_out_dim : mdim;
        pack_rc = vis_gpu_pack_lin(&spec->mm0, mid, mdim, gpu_mode, w_base, b_base);
        if (pack_rc == 0 && spec->mm2.w) {
            pack_rc = vis_gpu_pack_lin(&spec->mm2, spec->proj_dim, mid, gpu_mode, w_base, b_base);
        }
    } else if (pack_rc == 0 && spec->arch == TRIPI_VIS_ARCH_MUSE_GLIMMER) {
        int mdim = nm * nm * H;
        int mid0 = spec->mm0_out_dim > 0 ? spec->mm0_out_dim : mdim;
        int mid1 = spec->mm1_out_dim > 0 ? spec->mm1_out_dim : mid0;
        pack_rc = vis_gpu_pack_lin(&spec->mm0, mid0, mdim, gpu_mode, w_base, b_base);
        if (pack_rc == 0 && spec->mm1.w) {
            pack_rc = vis_gpu_pack_lin(&spec->mm1, mid1, mid0, gpu_mode, w_base, b_base);
        }
        if (pack_rc == 0 && spec->mm2.w) {
            pack_rc = vis_gpu_pack_lin(&spec->mm2, spec->proj_dim, spec->mm1.w ? mid1 : mid0, gpu_mode, w_base, b_base);
        }
    } else if (pack_rc == 0 && spec->arch == TRIPI_VIS_ARCH_MINICPMV47) {
        if (spec->n_merge == 4 && spec->vit_merger_insert_layer >= 0) {
            int mdim = 4 * H;
            int vff  = spec->vit_merger_ff;
            if (pack_rc == 0) pack_rc = vis_gpu_pack_lin(&spec->vit_merger_q,       H,   H,    gpu_mode, w_base, b_base);
            if (pack_rc == 0) pack_rc = vis_gpu_pack_lin(&spec->vit_merger_k,       H,   H,    gpu_mode, w_base, b_base);
            if (pack_rc == 0) pack_rc = vis_gpu_pack_lin(&spec->vit_merger_v,       H,   H,    gpu_mode, w_base, b_base);
            if (pack_rc == 0) pack_rc = vis_gpu_pack_lin(&spec->vit_merger_o,       H,   H,    gpu_mode, w_base, b_base);
            if (pack_rc == 0) pack_rc = vis_gpu_pack_lin(&spec->vit_merger_ds_up,   vff, mdim, gpu_mode, w_base, b_base);
            if (pack_rc == 0) pack_rc = vis_gpu_pack_lin(&spec->vit_merger_ds_down, H,   vff,  gpu_mode, w_base, b_base);
        }
        if (pack_rc == 0) {
            int mdim = 4 * H;
            int mid  = spec->mm0_out_dim > 0 ? spec->mm0_out_dim : mdim;
            pack_rc = vis_gpu_pack_lin(&spec->mm0, mid, mdim, gpu_mode, w_base, b_base);
            if (pack_rc == 0 && spec->mm2.w) {
                pack_rc = vis_gpu_pack_lin(&spec->mm2, spec->proj_dim, mid, gpu_mode, w_base, b_base);
            }
        }
    }
    if (pack_rc != 0) {
        spec->gpu_ctx = g;
        tripi_vision_gpu_detach(spec);
        return pack_rc;
    }

    spec->gpu_ctx = g;
    return 0;
}

int tripi_vision_gpu_attach(TriPiVisSpec *spec, const char *spv_path, float gpu_frac, int max_tokens) {
    return tripi_vision_gpu_attach_ex(spec, spv_path, gpu_frac, max_tokens, 1);
}

void tripi_vision_gpu_detach(TriPiVisSpec *spec) {
    if (!spec) return;
    if (spec->gpu_ctx) {
        vis_gpu_destroy((TriPiVisionGpu *)spec->gpu_ctx);
        spec->gpu_ctx = NULL;
    }
    if (spec->layers) {
        TriPiVisLayer *layers = (TriPiVisLayer *)spec->layers;
        for (int l = 0; l < spec->n_layers; l++) {
            layers[l].qkv.gpu_n_slice = 0;
            layers[l].q.gpu_n_slice   = 0;
            layers[l].k.gpu_n_slice   = 0;
            layers[l].v.gpu_n_slice   = 0;
            layers[l].o.gpu_n_slice   = 0;
            layers[l].ff_gate.gpu_n_slice = 0;
            layers[l].ff_up.gpu_n_slice   = 0;
            layers[l].ff_down.gpu_n_slice = 0;
            layers[l].conv2d_in_proj.gpu_n_slice  = 0;
            layers[l].conv2d_out_proj.gpu_n_slice = 0;
        }
    }
    spec->mm0.gpu_n_slice = 0;
    spec->mm1.gpu_n_slice = 0;
    spec->mm2.gpu_n_slice = 0;
    spec->vit_merger_q.gpu_n_slice       = 0;
    spec->vit_merger_k.gpu_n_slice       = 0;
    spec->vit_merger_v.gpu_n_slice       = 0;
    spec->vit_merger_o.gpu_n_slice       = 0;
    spec->vit_merger_ds_up.gpu_n_slice   = 0;
    spec->vit_merger_ds_down.gpu_n_slice = 0;
}

#define VIS_MAX_THREADS 8

typedef void (*VisTaskFn)(int tid, int nt, void *ctx);

#define VIS_WCACHE_MAX_ENTRIES 512

typedef struct {
    const void *w_ptr;
    int         fmt;
    int         N_cpu;
    int         K;
    uint64_t    fingerprint;
    uint64_t    last_used;
    size_t      nbytes;
    uint16_t   *packed; /* [n_quads, K/4, 16] interleaved BF16 + tail [N_cpu % 4, K] BF16 */
} VisWeightCacheEntry;

typedef struct {
    VisWeightCacheEntry entries[VIS_WCACHE_MAX_ENTRIES];
    int                 n_entries;
    size_t              used_bytes;
    size_t              max_bytes;
    uint64_t            clock;
    int                 inited;
} VisWeightCache;

// ============================================================================
// Persistent Scratch Arena + Per-Instance Vision Context (Zero File-Scope Pools!)
// ============================================================================
typedef struct {
    size_t         cap_patches, cap_pos, cap_nh, cap_nmax, cap_bf, cap_w_bf, cap_q80, cap_q8k, cap_rope, cap_scores, cap_w9;
    float         *patches;
    int           *pos_x, *pos_y;
    int           *sp_perm, *inv_perm, *win_lo, *win_hi;
    float         *hid, *norm, *q_buf, *k_buf, *v_buf, *o_buf, *kh_all, *vh_all, *pos_res;
    float         *buf_a, *buf_b, *clamp_s;
    uint16_t      *bf_s;
    uint16_t      *w_bf_s;
    TriPiQ80Block *q80_s;
    TriPiQ8KBlock *q8k_s;
    float         *rope_ca, *rope_sa, *rope_cb, *rope_sb;
    float         *scores_all;
    float         *w9_buf;
} VisScratch;

struct TriPiVisionCtx {
    TriPiExecutor       *ex;
    TriPiExecutorAdapter adapter;
    int                  nt;
    int                  inited;
    int                  cpu_ids[VIS_MAX_THREADS];
    VisScratch           scratch;
    VisWeightCache       wcache;
    pthread_mutex_t      mu;
};

static TriPiVisionCtx *g_default_vis_ctx = NULL;
static pthread_mutex_t g_default_vis_ctx_mu = PTHREAD_MUTEX_INITIALIZER;
static _Thread_local TriPiVisionCtx *g_tls_vis_ctx = NULL;

static inline void vis_split_range(const TriPiVisionCtx *vctx, int tid, int nt,
                                   int total, int align, int *lo, int *hi) {
    if (!vctx || !vctx->ex || nt <= 1) {
        *lo = 0;
        *hi = total;
        return;
    }
    vctx->adapter.split_fn(vctx->adapter.ex, tid, nt, total, align, lo, hi);
}

static void vis_ctx_ensure_executor(TriPiVisionCtx *vctx, int nt) {
    if (!vctx || vctx->inited) return;
    if (nt < 1) nt = 1;
    if (nt > VIS_MAX_THREADS) nt = VIS_MAX_THREADS;
    vctx->nt = nt;
    int a720_cpus[8] = { 0, 9, 10, 11, 5, 6, 7, 8 };
    if (tripi_cpu_topo()->valid) {
        a720_cpus[0] = tripi_cpu_topo()->host;
        for (int i = 0; i < 7; i++) a720_cpus[i + 1] = tripi_cpu_topo()->workers[i];
    }
    /* Avoid pinning a vision worker onto the same core as a single-core-pinned caller
     * (e.g. 7-thread NPU runtimes pin caller tid 0 to workers[0], which would otherwise
     * collide with vision worker tid 1 in spin-wait barriers). Put caller_cpu in slot 0. */
    cpu_set_t cur_aff;
    CPU_ZERO(&cur_aff);
    if (pthread_getaffinity_np(pthread_self(), sizeof(cur_aff), &cur_aff) == 0 &&
        CPU_COUNT(&cur_aff) == 1) {
        int caller_cpu = -1;
        for (int c = 0; c < CPU_SETSIZE; c++) {
            if (CPU_ISSET(c, &cur_aff)) { caller_cpu = c; break; }
        }
        if (caller_cpu >= 0) {
            for (int i = 1; i < 8; i++) {
                if (a720_cpus[i] == caller_cpu) {
                    int tmp = a720_cpus[0];
                    a720_cpus[0] = a720_cpus[i];
                    a720_cpus[i] = tmp;
                    break;
                }
            }
        }
    }
    for (int i = 0; i < nt; i++) {
        vctx->cpu_ids[i] = a720_cpus[i];
    }

    TriPiExecutorConfig cfg;
    tripi_executor_config_default(&cfg);
    cfg.n_threads  = nt;
    cfg.cpu_ids    = vctx->cpu_ids;
    cfg.spin_limit = 400000;
    cfg.pin_caller = false;

    vctx->ex = tripi_executor_create(&cfg);
    if (vctx->ex) {
        tripi_executor_make_adapter(vctx->ex, &vctx->adapter);
        vctx->inited = 1;
    } else {
        vctx->nt = 1;
    }
}

typedef struct {
#ifdef __linux__
    cpu_set_t mask;
#endif
    int       active;
} VisSavedAff;

static void vis_caller_pin_begin(const TriPiVisionCtx *vctx,
                                 VisSavedAff *saved_aff) {
    saved_aff->active = 0;
#ifdef __linux__
    if (!vctx || !vctx->inited || vctx->nt <= 1) return;
    CPU_ZERO(&saved_aff->mask);
    if (pthread_getaffinity_np(pthread_self(), sizeof(saved_aff->mask), &saved_aff->mask) != 0) return;
    TriPiAffinityMask mask;
    memset(&mask, 0, sizeof(mask));
    int limit = (CPU_SETSIZE < TRIPI_AFFINITY_MAX_CPUS) ? CPU_SETSIZE : TRIPI_AFFINITY_MAX_CPUS;
    for (int c = 0; c < limit; c++) {
        if (CPU_ISSET(c, &saved_aff->mask)) tripi_affinity_mask_set(&mask, c);
    }
    int target = tripi_vision_select_caller_pin_cpu(vctx->cpu_ids, vctx->nt, &mask,
                                                    tripi_cpu_topo()->valid);
    if (target < 0 || target >= CPU_SETSIZE) return;
    cpu_set_t want;
    CPU_ZERO(&want);
    CPU_SET(target, &want);
    if (pthread_setaffinity_np(pthread_self(), sizeof(want), &want) == 0) {
        saved_aff->active = 1;
    }
#else
    (void)vctx;
#endif
}

static void vis_caller_pin_end(const VisSavedAff *saved_aff) {
#ifdef __linux__
    if (saved_aff && saved_aff->active) {
        (void)pthread_setaffinity_np(pthread_self(), sizeof(saved_aff->mask), &saved_aff->mask);
    }
#else
    (void)saved_aff;
#endif
}

static void vis_parallel(TriPiVisionCtx *vctx, VisTaskFn fn, void *ctx) {
    if (!vctx || !vctx->inited || vctx->nt <= 1 || !vctx->ex) {
        fn(0, 1, ctx);
        return;
    }
    vctx->adapter.parallel_fn(vctx->adapter.ex, fn, ctx);
}

static void vis_wcache_free(VisWeightCache *wc) {
    if (!wc) return;
    for (int i = 0; i < wc->n_entries; i++) {
        free(wc->entries[i].packed);
    }
    memset(wc, 0, sizeof(*wc));
}

static void vis_scratch_free(VisScratch *s) {
    if (!s) return;
    free(s->patches); free(s->pos_x); free(s->pos_y);
    free(s->sp_perm); free(s->inv_perm); free(s->win_lo); free(s->win_hi);
    free(s->hid); free(s->norm); free(s->q_buf); free(s->k_buf); free(s->v_buf);
    free(s->o_buf); free(s->kh_all); free(s->vh_all); free(s->pos_res);
    free(s->buf_a); free(s->buf_b); free(s->clamp_s);
    free(s->bf_s); free(s->w_bf_s); free(s->q80_s); free(s->q8k_s);
    free(s->rope_ca); free(s->rope_sa); free(s->rope_cb); free(s->rope_sb);
    free(s->scores_all);
    free(s->w9_buf);
    memset(s, 0, sizeof(*s));
}

TriPiVisionCtx *tripi_vision_ctx_create(int n_threads) {
    TriPiVisionCtx *vctx = (TriPiVisionCtx *)calloc(1, sizeof(*vctx));
    if (!vctx) return NULL;
    if (pthread_mutex_init(&vctx->mu, NULL) != 0) {
        free(vctx);
        return NULL;
    }
    if (n_threads > 0) {
        vis_ctx_ensure_executor(vctx, n_threads);
    }
    return vctx;
}

void tripi_vision_ctx_destroy(TriPiVisionCtx *vctx) {
    if (!vctx) return;
    if (g_tls_vis_ctx == vctx) g_tls_vis_ctx = NULL;
    if (vctx->ex) {
        tripi_executor_destroy(vctx->ex);
        vctx->ex = NULL;
    }
    vis_wcache_free(&vctx->wcache);
    vis_scratch_free(&vctx->scratch);
    pthread_mutex_destroy(&vctx->mu);
    free(vctx);
}

static TriPiVisionCtx *vis_get_default_ctx(void) {
    pthread_mutex_lock(&g_default_vis_ctx_mu);
    if (!g_default_vis_ctx) {
        g_default_vis_ctx = tripi_vision_ctx_create(0);
    }
    TriPiVisionCtx *vctx = g_default_vis_ctx;
    pthread_mutex_unlock(&g_default_vis_ctx_mu);
    return vctx;
}

// ============================================================================
// Math Primitives (Parallel NEON RMSNorm, LayerNorm, Fast Vector GELU, BFMMLA)
// ============================================================================
static inline float32x4_t vis_fast_exp_f32x4(float32x4_t x) {
    // 5th-order Cephes minimax polynomial on [-ln2/2, ln2/2] (< 2e-7 relative error!)
    const float32x4_t max_x = vdupq_n_f32(88.3762626647949f);
    const float32x4_t min_x = vdupq_n_f32(-87.3365447505531f);
    x = vmaxq_f32(vminq_f32(x, max_x), min_x);
    const float32x4_t log2e = vdupq_n_f32(1.44269504088896341f);
    const float32x4_t ln2_hi = vdupq_n_f32(0.693359375f);
    const float32x4_t ln2_lo = vdupq_n_f32(-2.12194440e-4f);
    float32x4_t fx = vrndnq_f32(vmulq_f32(x, log2e));
    float32x4_t z  = vfmsq_f32(vfmsq_f32(x, fx, ln2_hi), fx, ln2_lo);
    float32x4_t y = vdupq_n_f32(1.9875691500e-4f);
    y = vfmaq_f32(vdupq_n_f32(1.3981999507e-3f), y, z);
    y = vfmaq_f32(vdupq_n_f32(8.3334519073e-3f), y, z);
    y = vfmaq_f32(vdupq_n_f32(4.1665795894e-2f), y, z);
    y = vfmaq_f32(vdupq_n_f32(1.6666665459e-1f), y, z);
    y = vfmaq_f32(vdupq_n_f32(5.0000001201e-1f), y, z);
    y = vfmaq_f32(z, y, vmulq_f32(z, z));
    y = vaddq_f32(y, vdupq_n_f32(1.0f));
    int32x4_t emm0 = vaddq_s32(vcvtq_s32_f32(fx), vdupq_n_s32(127));
    float32x4_t pow2n = vreinterpretq_f32_s32(vshlq_n_s32(emm0, 23));
    return vmulq_f32(y, pow2n);
}

static inline float32x4_t vis_gelu_tanh_f32x4(float32x4_t x) {
    // 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3))) = x / (1 + exp(-2 * k * (x + 0.044715 * x^3)))
    const float32x4_t k2 = vdupq_n_f32(-1.5957691216f); // -2 * sqrt(2/pi)
    const float32x4_t c  = vdupq_n_f32(0.044715f);
    const float32x4_t one = vdupq_n_f32(1.0f);
    float32x4_t x2 = vmulq_f32(x, x);
    float32x4_t arg = vmulq_f32(k2, vfmaq_f32(x, c, vmulq_f32(x2, x)));
    return vdivq_f32(x, vaddq_f32(one, vis_fast_exp_f32x4(arg)));
}

static inline float vis_gelu_tanh(float x) {
    const float k = 0.7978845608f; // sqrt(2 / pi)
    return 0.5f * x * (1.0f + tanhf(k * (x + 0.044715f * x * x * x)));
}

static inline float32x4_t vis_erf_f32x4(float32x4_t x) {
    // Abramowitz & Stegun 7.1.26 (max abs error 1.5e-7 across (-inf, +inf))
    const float32x4_t zero = vdupq_n_f32(0.0f);
    const float32x4_t one  = vdupq_n_f32(1.0f);
    float32x4_t z = vabsq_f32(x);
    float32x4_t t = vdivq_f32(one, vfmaq_f32(one, vdupq_n_f32(0.3275911f), z));
    float32x4_t p = vdupq_n_f32(1.061405429f);
    p = vfmaq_f32(vdupq_n_f32(-1.453152027f), p, t);
    p = vfmaq_f32(vdupq_n_f32( 1.421413741f), p, t);
    p = vfmaq_f32(vdupq_n_f32(-0.284496736f), p, t);
    p = vfmaq_f32(vdupq_n_f32( 0.254829592f), p, t);
    float32x4_t e = vis_fast_exp_f32x4(vnegq_f32(vmulq_f32(z, z)));
    float32x4_t r = vfmsq_f32(one, vmulq_f32(p, t), e);
    return vbslq_f32(vcltq_f32(x, zero), vnegq_f32(r), r);
}

static inline float32x4_t vis_gelu_erf_f32x4(float32x4_t x) {
    const float32x4_t half      = vdupq_n_f32(0.5f);
    const float32x4_t one       = vdupq_n_f32(1.0f);
    const float32x4_t inv_sqrt2 = vdupq_n_f32(0.7071067811865475f);
    float32x4_t e = vis_erf_f32x4(vmulq_f32(x, inv_sqrt2));
    return vmulq_f32(vmulq_f32(half, x), vaddq_f32(one, e));
}

static inline float vis_gelu_erf(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.7071067811865475f));
}

static inline float32x4_t vis_silu_f32x4(float32x4_t x) {
    const float32x4_t one = vdupq_n_f32(1.0f);
    return vdivq_f32(x, vaddq_f32(one, vis_fast_exp_f32x4(vnegq_f32(x))));
}

static inline float vis_silu(float x) {
    return x / (1.0f + expf(-x));
}

static inline float vis_act(float x, int act_id) {
    if (act_id == 1) return vis_gelu_erf(x);
    if (act_id == 2) return vis_silu(x);
    return vis_gelu_tanh(x);
}

typedef struct {
    float       *a;
    const float *b;
    size_t       n;
    int          act_id;
    int          gated;
} VisActCtx;

static void vis_act_task(int tid, int nt, void *p) {
    VisActCtx *c = (VisActCtx *)p;
    size_t i0 = ((c->n * (size_t)tid) / (size_t)nt) & ~(size_t)3;
    size_t i1 = (tid + 1 == nt) ? c->n : (((c->n * (size_t)(tid + 1)) / (size_t)nt) & ~(size_t)3);
    if (i0 >= i1) return;
    size_t i = i0;
    if (c->act_id == 0) {
        if (c->gated) {
            for (; i + 4 <= i1; i += 4) {
                float32x4_t g = vis_gelu_tanh_f32x4(vld1q_f32(c->a + i));
                vst1q_f32(c->a + i, vmulq_f32(g, vld1q_f32(c->b + i)));
            }
        } else {
            for (; i + 4 <= i1; i += 4) {
                vst1q_f32(c->a + i, vis_gelu_tanh_f32x4(vld1q_f32(c->a + i)));
            }
        }
    } else if (c->act_id == 1) {
        if (c->gated) {
            for (; i + 4 <= i1; i += 4) {
                float32x4_t g = vis_gelu_erf_f32x4(vld1q_f32(c->a + i));
                vst1q_f32(c->a + i, vmulq_f32(g, vld1q_f32(c->b + i)));
            }
        } else {
            for (; i + 4 <= i1; i += 4) {
                vst1q_f32(c->a + i, vis_gelu_erf_f32x4(vld1q_f32(c->a + i)));
            }
        }
    } else if (c->act_id == 2) {
        if (c->gated) {
            for (; i + 4 <= i1; i += 4) {
                float32x4_t g = vis_silu_f32x4(vld1q_f32(c->a + i));
                vst1q_f32(c->a + i, vmulq_f32(g, vld1q_f32(c->b + i)));
            }
        } else {
            for (; i + 4 <= i1; i += 4) {
                vst1q_f32(c->a + i, vis_silu_f32x4(vld1q_f32(c->a + i)));
            }
        }
    }
    for (; i < i1; i++) {
        float g = vis_act(c->a[i], c->act_id);
        c->a[i] = c->gated ? (g * c->b[i]) : g;
    }
}

static void vis_apply_act_parallel(TriPiVisionCtx *vctx, float *a, const float *b, size_t n, int act_id, int gated) {
    VisActCtx ac = { a, b, n, act_id, gated };
    vis_parallel(vctx, vis_act_task, &ac);
}

typedef struct {
    const float *x;
    float       *y;
    int          M, D, norm_type;
    const float *w, *b;
    float        eps;
} VisNormCtx;

static void vis_norm_task(int tid, int nt, void *p) {
    VisNormCtx *c = (VisNormCtx *)p;
    const int M = c->M, D = c->D;
    const int m0 = (M * tid) / nt;
    const int m1 = (M * (tid + 1)) / nt;
    const float *w = c->w, *b = c->b;
    const float eps = c->eps;
    for (int m = m0; m < m1; m++) {
        const float *xm = c->x + (size_t)m * D;
        float *ym = c->y + (size_t)m * D;
        if (c->norm_type == 1) {
            float32x4_t vs = vdupq_n_f32(0.0f);
            int i = 0;
            for (; i + 4 <= D; i += 4) { float32x4_t v = vld1q_f32(xm + i); vs = vfmaq_f32(vs, v, v); }
            float ss = vaddvq_f32(vs);
            for (; i < D; i++) ss += xm[i] * xm[i];
            float inv = 1.0f / sqrtf(ss / (float)D + eps);
            float32x4_t vinv = vdupq_n_f32(inv);
            int j = 0;
            if (w && b) {
                for (; j + 4 <= D; j += 4) vst1q_f32(ym + j, vfmaq_f32(vld1q_f32(b + j), vmulq_f32(vld1q_f32(xm + j), vinv), vld1q_f32(w + j)));
                for (; j < D; j++) ym[j] = xm[j] * inv * w[j] + b[j];
            } else if (w) {
                for (; j + 4 <= D; j += 4) vst1q_f32(ym + j, vmulq_f32(vmulq_f32(vld1q_f32(xm + j), vinv), vld1q_f32(w + j)));
                for (; j < D; j++) ym[j] = xm[j] * inv * w[j];
            } else {
                for (; j + 4 <= D; j += 4) vst1q_f32(ym + j, vmulq_f32(vld1q_f32(xm + j), vinv));
                for (; j < D; j++) ym[j] = xm[j] * inv;
            }
        } else {
            float32x4_t vsum = vdupq_n_f32(0.0f);
            int i = 0;
            for (; i + 4 <= D; i += 4) vsum = vaddq_f32(vsum, vld1q_f32(xm + i));
            float sum = vaddvq_f32(vsum);
            for (; i < D; i++) sum += xm[i];
            float mean = sum / (float)D;
            float32x4_t vmean = vdupq_n_f32(mean), vvar = vdupq_n_f32(0.0f);
            for (i = 0; i + 4 <= D; i += 4) { float32x4_t d = vsubq_f32(vld1q_f32(xm + i), vmean); vvar = vfmaq_f32(vvar, d, d); }
            float var = vaddvq_f32(vvar);
            for (; i < D; i++) { float d = xm[i] - mean; var += d * d; }
            float inv = 1.0f / sqrtf(var / (float)D + eps);
            float32x4_t vinv = vdupq_n_f32(inv);
            int j = 0;
            if (w && b) {
                for (; j + 4 <= D; j += 4) vst1q_f32(ym + j, vfmaq_f32(vld1q_f32(b + j), vmulq_f32(vsubq_f32(vld1q_f32(xm + j), vmean), vinv), vld1q_f32(w + j)));
                for (; j < D; j++) ym[j] = (xm[j] - mean) * inv * w[j] + b[j];
            } else if (w) {
                for (; j + 4 <= D; j += 4) vst1q_f32(ym + j, vmulq_f32(vmulq_f32(vsubq_f32(vld1q_f32(xm + j), vmean), vinv), vld1q_f32(w + j)));
                for (; j < D; j++) ym[j] = (xm[j] - mean) * inv * w[j];
            } else {
                for (; j + 4 <= D; j += 4) vst1q_f32(ym + j, vmulq_f32(vsubq_f32(vld1q_f32(xm + j), vmean), vinv));
                for (; j < D; j++) ym[j] = (xm[j] - mean) * inv;
            }
        }
    }
}

static void vis_norm_rows(
    TriPiVisionCtx *vctx,
    const float *x, float *y, int M, int D,
    const float *w, const float *b, int norm_type, float eps
) {
    VisNormCtx nc = { x, y, M, D, norm_type, w, b, eps };
    vis_parallel(vctx, vis_norm_task, &nc);
}

/* Fused norm + residual accumulate: dst[m, d] += norm(x[m, d], w, b).
 * Eliminates one full [n_pos, H] memory pass and one executor barrier per post-norm site. */
static void vis_norm_add_task(int tid, int nt, void *p) {
    VisNormCtx *c = (VisNormCtx *)p;
    const int M = c->M, D = c->D;
    const int m0 = (M * tid) / nt;
    const int m1 = (M * (tid + 1)) / nt;
    const float *w = c->w, *b = c->b;
    const float eps = c->eps;
    for (int m = m0; m < m1; m++) {
        const float *xm = c->x + (size_t)m * D;
        float *ym = c->y + (size_t)m * D;
        if (c->norm_type == 1) {
            float32x4_t vs0 = vdupq_n_f32(0.0f), vs1 = vdupq_n_f32(0.0f);
            int i = 0;
            for (; i + 8 <= D; i += 8) {
                float32x4_t v0 = vld1q_f32(xm + i);
                float32x4_t v1 = vld1q_f32(xm + i + 4);
                vs0 = vfmaq_f32(vs0, v0, v0);
                vs1 = vfmaq_f32(vs1, v1, v1);
            }
            for (; i + 4 <= D; i += 4) {
                float32x4_t v0 = vld1q_f32(xm + i);
                vs0 = vfmaq_f32(vs0, v0, v0);
            }
            float ss = vaddvq_f32(vaddq_f32(vs0, vs1));
            for (; i < D; i++) ss += xm[i] * xm[i];
            float inv = 1.0f / sqrtf(ss / (float)D + eps);
            float32x4_t vinv = vdupq_n_f32(inv);
            int j = 0;
            if (w && b) {
                for (; j + 4 <= D; j += 4) {
                    float32x4_t nrm = vfmaq_f32(vld1q_f32(b + j), vmulq_f32(vld1q_f32(xm + j), vinv), vld1q_f32(w + j));
                    vst1q_f32(ym + j, vaddq_f32(vld1q_f32(ym + j), nrm));
                }
                for (; j < D; j++) ym[j] += xm[j] * inv * w[j] + b[j];
            } else if (w) {
                for (; j + 8 <= D; j += 8) {
                    float32x4_t n0 = vmulq_f32(vmulq_f32(vld1q_f32(xm + j),     vinv), vld1q_f32(w + j));
                    float32x4_t n1 = vmulq_f32(vmulq_f32(vld1q_f32(xm + j + 4), vinv), vld1q_f32(w + j + 4));
                    vst1q_f32(ym + j,     vaddq_f32(vld1q_f32(ym + j),     n0));
                    vst1q_f32(ym + j + 4, vaddq_f32(vld1q_f32(ym + j + 4), n1));
                }
                for (; j + 4 <= D; j += 4) {
                    float32x4_t n0 = vmulq_f32(vmulq_f32(vld1q_f32(xm + j), vinv), vld1q_f32(w + j));
                    vst1q_f32(ym + j, vaddq_f32(vld1q_f32(ym + j), n0));
                }
                for (; j < D; j++) ym[j] += xm[j] * inv * w[j];
            } else {
                for (; j + 4 <= D; j += 4) {
                    vst1q_f32(ym + j, vfmaq_f32(vld1q_f32(ym + j), vld1q_f32(xm + j), vinv));
                }
                for (; j < D; j++) ym[j] += xm[j] * inv;
            }
        } else {
            float32x4_t vsum = vdupq_n_f32(0.0f);
            int i = 0;
            for (; i + 4 <= D; i += 4) vsum = vaddq_f32(vsum, vld1q_f32(xm + i));
            float sum = vaddvq_f32(vsum);
            for (; i < D; i++) sum += xm[i];
            float mean = sum / (float)D;
            float32x4_t vmean = vdupq_n_f32(mean), vvar = vdupq_n_f32(0.0f);
            for (i = 0; i + 4 <= D; i += 4) { float32x4_t d = vsubq_f32(vld1q_f32(xm + i), vmean); vvar = vfmaq_f32(vvar, d, d); }
            float var = vaddvq_f32(vvar);
            for (; i < D; i++) { float d = xm[i] - mean; var += d * d; }
            float inv = 1.0f / sqrtf(var / (float)D + eps);
            float32x4_t vinv = vdupq_n_f32(inv);
            int j = 0;
            if (w && b) {
                for (; j + 4 <= D; j += 4) {
                    float32x4_t nrm = vfmaq_f32(vld1q_f32(b + j), vmulq_f32(vsubq_f32(vld1q_f32(xm + j), vmean), vinv), vld1q_f32(w + j));
                    vst1q_f32(ym + j, vaddq_f32(vld1q_f32(ym + j), nrm));
                }
                for (; j < D; j++) ym[j] += (xm[j] - mean) * inv * w[j] + b[j];
            } else if (w) {
                for (; j + 4 <= D; j += 4) {
                    float32x4_t nrm = vmulq_f32(vmulq_f32(vsubq_f32(vld1q_f32(xm + j), vmean), vinv), vld1q_f32(w + j));
                    vst1q_f32(ym + j, vaddq_f32(vld1q_f32(ym + j), nrm));
                }
                for (; j < D; j++) ym[j] += (xm[j] - mean) * inv * w[j];
            } else {
                for (; j + 4 <= D; j += 4) {
                    float32x4_t nrm = vmulq_f32(vsubq_f32(vld1q_f32(xm + j), vmean), vinv);
                    vst1q_f32(ym + j, vaddq_f32(vld1q_f32(ym + j), nrm));
                }
                for (; j < D; j++) ym[j] += (xm[j] - mean) * inv;
            }
        }
    }
}

static void vis_norm_add_rows(
    TriPiVisionCtx *vctx,
    float *dst_res, const float *x, int M, int D,
    const float *w, const float *b, int norm_type, float eps
) {
    VisNormCtx nc = { x, dst_res, M, D, norm_type, w, b, eps };
    vis_parallel(vctx, vis_norm_add_task, &nc);
}

typedef struct {
    const TriPiVisionCtx *vctx;
    const TriPiVisLinear *lin;
    const float          *x;
    const uint16_t       *x_bf_pairs; // Pre-packed [n_mpairs, K/4, 8] bfloat16 tiles for BFMMLA!
    const uint16_t       *w_bf_packed;// Optional pre-packed [N_cpu/4, K/4, 16] + tail BF16 weights!
    float                *y;
    int                   M, N, N_cpu, K;
    const TriPiQ80Block  *xq80;
    const TriPiQ8KBlock  *xq8k;
    int                   stride_q80;
    int                   stride_q8k;
} VisGemmCtx;

#ifdef __ARM_FEATURE_BF16_VECTOR_ARITHMETIC
typedef struct {
    const float *x;
    uint16_t    *dst;
    uint16_t    *dst_lin; // Optional row-major [M, K] BF16 mirror for gpu_mode=1
    int8_t      *dst_i8;  // Optional row-major [M, K] INT8 mirror for gpu_mode=2
    float       *dst_sx;  // Optional [M] per-token INT8 scale for gpu_mode=2
    int          M, K, has_clamp;
    float        in_min, in_max;
} VisPackBfCtx;

static void vis_pack_bf_task(int tid, int nt, void *p) {
    VisPackBfCtx *c = (VisPackBfCtx *)p;
    const int mpairs = (c->M + 1) / 2;
    const int nk4 = c->K / 4;
    const int mp0 = (mpairs * tid) / nt;
    const int mp1 = (mpairs * (tid + 1)) / nt;
    const float32x4_t vlo = vdupq_n_f32(c->in_min);
    const float32x4_t vhi = vdupq_n_f32(c->in_max);
    for (int mp = mp0; mp < mp1; mp++) {
        const float *x0 = c->x + (size_t)(mp * 2) * c->K;
        const float *x1 = (mp * 2 + 1 < c->M) ? (c->x + (size_t)(mp * 2 + 1) * c->K) : NULL;
        bfloat16_t *out = (bfloat16_t *)(c->dst + (size_t)mp * (size_t)nk4 * 8);
        bfloat16_t *dl0 = c->dst_lin ? (bfloat16_t *)(c->dst_lin + (size_t)(mp * 2) * c->K) : NULL;
        bfloat16_t *dl1 = (c->dst_lin && x1) ? (bfloat16_t *)(c->dst_lin + (size_t)(mp * 2 + 1) * c->K) : NULL;

        if (c->dst_i8 && c->dst_sx) {
            float32x4_t vm0 = vdupq_n_f32(0.0f), vm1 = vdupq_n_f32(0.0f);
            for (int g = 0; g < nk4; g++) {
                float32x4_t v0 = vld1q_f32(x0 + g * 4);
                float32x4_t v1 = x1 ? vld1q_f32(x1 + g * 4) : vdupq_n_f32(0.0f);
                if (c->has_clamp) {
                    v0 = vminq_f32(vmaxq_f32(v0, vlo), vhi);
                    if (x1) v1 = vminq_f32(vmaxq_f32(v1, vlo), vhi);
                }
                vm0 = vmaxq_f32(vm0, vabsq_f32(v0));
                if (x1) vm1 = vmaxq_f32(vm1, vabsq_f32(v1));
                vst1q_bf16(out + (size_t)g * 8, vcvtq_high_bf16_f32(vcvtq_low_bf16_f32(v0), v1));
            }
            float am0 = vmaxvq_f32(vm0);
            float sx0 = (am0 > 1e-12f) ? (am0 / 127.0f) : 1.0f;
            float inv0 = (am0 > 1e-12f) ? (127.0f / am0) : 0.0f;
            c->dst_sx[mp * 2] = sx0;
            float32x4_t vinv0 = vdupq_n_f32(inv0);
            int8_t *q0 = c->dst_i8 + (size_t)(mp * 2) * c->K;
            for (int g = 0; g + 4 <= nk4; g += 4) {
                float32x4_t a0 = vld1q_f32(x0 + (g + 0) * 4);
                float32x4_t a1 = vld1q_f32(x0 + (g + 1) * 4);
                float32x4_t a2 = vld1q_f32(x0 + (g + 2) * 4);
                float32x4_t a3 = vld1q_f32(x0 + (g + 3) * 4);
                if (c->has_clamp) {
                    a0 = vminq_f32(vmaxq_f32(a0, vlo), vhi); a1 = vminq_f32(vmaxq_f32(a1, vlo), vhi);
                    a2 = vminq_f32(vmaxq_f32(a2, vlo), vhi); a3 = vminq_f32(vmaxq_f32(a3, vlo), vhi);
                }
                int16x8_t h0 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(a0, vinv0))),
                                            vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(a1, vinv0))));
                int16x8_t h1 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(a2, vinv0))),
                                            vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(a3, vinv0))));
                vst1q_s8(q0 + g * 4, vcombine_s8(vqmovn_s16(h0), vqmovn_s16(h1)));
            }
            if (x1) {
                float am1 = vmaxvq_f32(vm1);
                float sx1 = (am1 > 1e-12f) ? (am1 / 127.0f) : 1.0f;
                float inv1 = (am1 > 1e-12f) ? (127.0f / am1) : 0.0f;
                c->dst_sx[mp * 2 + 1] = sx1;
                float32x4_t vinv1 = vdupq_n_f32(inv1);
                int8_t *q1 = c->dst_i8 + (size_t)(mp * 2 + 1) * c->K;
                for (int g = 0; g + 4 <= nk4; g += 4) {
                    float32x4_t a0 = vld1q_f32(x1 + (g + 0) * 4);
                    float32x4_t a1 = vld1q_f32(x1 + (g + 1) * 4);
                    float32x4_t a2 = vld1q_f32(x1 + (g + 2) * 4);
                    float32x4_t a3 = vld1q_f32(x1 + (g + 3) * 4);
                    if (c->has_clamp) {
                        a0 = vminq_f32(vmaxq_f32(a0, vlo), vhi); a1 = vminq_f32(vmaxq_f32(a1, vlo), vhi);
                        a2 = vminq_f32(vmaxq_f32(a2, vlo), vhi); a3 = vminq_f32(vmaxq_f32(a3, vlo), vhi);
                    }
                    int16x8_t h0 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(a0, vinv1))),
                                                vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(a1, vinv1))));
                    int16x8_t h1 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(a2, vinv1))),
                                                vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(a3, vinv1))));
                    vst1q_s8(q1 + g * 4, vcombine_s8(vqmovn_s16(h0), vqmovn_s16(h1)));
                }
            }
            continue;
        }

        if (c->has_clamp) {
            for (int g = 0; g < nk4; g++) {
                float32x4_t v0 = vminq_f32(vmaxq_f32(vld1q_f32(x0 + g * 4), vlo), vhi);
                float32x4_t v1 = x1 ? vminq_f32(vmaxq_f32(vld1q_f32(x1 + g * 4), vlo), vhi) : vdupq_n_f32(0.0f);
                bfloat16x8_t pk = vcvtq_high_bf16_f32(vcvtq_low_bf16_f32(v0), v1);
                vst1q_bf16(out + (size_t)g * 8, pk);
                if (dl0) {
                    vst1_bf16(dl0 + g * 4, vget_low_bf16(pk));
                    if (dl1) vst1_bf16(dl1 + g * 4, vget_high_bf16(pk));
                }
            }
        } else {
            for (int g = 0; g < nk4; g++) {
                float32x4_t v0 = vld1q_f32(x0 + g * 4);
                float32x4_t v1 = x1 ? vld1q_f32(x1 + g * 4) : vdupq_n_f32(0.0f);
                bfloat16x8_t pk = vcvtq_high_bf16_f32(vcvtq_low_bf16_f32(v0), v1);
                vst1q_bf16(out + (size_t)g * 8, pk);
                if (dl0) {
                    vst1_bf16(dl0 + g * 4, vget_low_bf16(pk));
                    if (dl1) vst1_bf16(dl1 + g * 4, vget_high_bf16(pk));
                }
            }
        }
    }
}

static inline void vis_bfmmla_4rows_m16(
    const bfloat16_t * restrict w0, const bfloat16_t * restrict w1,
    const bfloat16_t * restrict w2, const bfloat16_t * restrict w3,
    const bfloat16_t * restrict x_pairs, int nk4, int mpairs,
    float out0[16], float out1[16], float out2[16], float out3[16]
) {
    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f), a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
    float32x4_t a4 = vdupq_n_f32(0.0f), a5 = vdupq_n_f32(0.0f), a6 = vdupq_n_f32(0.0f), a7 = vdupq_n_f32(0.0f);
    float32x4_t b0 = vdupq_n_f32(0.0f), b1 = vdupq_n_f32(0.0f), b2 = vdupq_n_f32(0.0f), b3 = vdupq_n_f32(0.0f);
    float32x4_t b4 = vdupq_n_f32(0.0f), b5 = vdupq_n_f32(0.0f), b6 = vdupq_n_f32(0.0f), b7 = vdupq_n_f32(0.0f);
    const size_t xstr = (size_t)nk4 * 8;
    const bfloat16_t *xp0 = x_pairs;
    const bfloat16_t *xp1 = (mpairs >= 2) ? (x_pairs + 1 * xstr) : xp0;
    const bfloat16_t *xp2 = (mpairs >= 3) ? (x_pairs + 2 * xstr) : xp0;
    const bfloat16_t *xp3 = (mpairs >= 4) ? (x_pairs + 3 * xstr) : xp0;
    const bfloat16_t *xp4 = (mpairs >= 5) ? (x_pairs + 4 * xstr) : xp0;
    const bfloat16_t *xp5 = (mpairs >= 6) ? (x_pairs + 5 * xstr) : xp0;
    const bfloat16_t *xp6 = (mpairs >= 7) ? (x_pairs + 6 * xstr) : xp0;
    const bfloat16_t *xp7 = (mpairs >= 8) ? (x_pairs + 7 * xstr) : xp0;

    int g = 0;
    if (mpairs == 8) {
        for (; g + 2 <= nk4; g += 2) {
            bfloat16x8_t rw0 = vld1q_bf16(w0 + g * 4), rw1 = vld1q_bf16(w1 + g * 4);
            bfloat16x8_t rw2 = vld1q_bf16(w2 + g * 4), rw3 = vld1q_bf16(w3 + g * 4);
            bfloat16x8_t alo0 = vcombine_bf16(vget_low_bf16(rw0),  vget_low_bf16(rw1));
            bfloat16x8_t ahi0 = vcombine_bf16(vget_high_bf16(rw0), vget_high_bf16(rw1));
            bfloat16x8_t alo1 = vcombine_bf16(vget_low_bf16(rw2),  vget_low_bf16(rw3));
            bfloat16x8_t ahi1 = vcombine_bf16(vget_high_bf16(rw2), vget_high_bf16(rw3));
            size_t go = (size_t)g * 8;
            bfloat16x8_t xl, xh;
            xl = vld1q_bf16(xp0 + go); xh = vld1q_bf16(xp0 + go + 8);
            a0 = vbfmmlaq_f32(a0, alo0, xl); a0 = vbfmmlaq_f32(a0, ahi0, xh);
            b0 = vbfmmlaq_f32(b0, alo1, xl); b0 = vbfmmlaq_f32(b0, ahi1, xh);
            xl = vld1q_bf16(xp1 + go); xh = vld1q_bf16(xp1 + go + 8);
            a1 = vbfmmlaq_f32(a1, alo0, xl); a1 = vbfmmlaq_f32(a1, ahi0, xh);
            b1 = vbfmmlaq_f32(b1, alo1, xl); b1 = vbfmmlaq_f32(b1, ahi1, xh);
            xl = vld1q_bf16(xp2 + go); xh = vld1q_bf16(xp2 + go + 8);
            a2 = vbfmmlaq_f32(a2, alo0, xl); a2 = vbfmmlaq_f32(a2, ahi0, xh);
            b2 = vbfmmlaq_f32(b2, alo1, xl); b2 = vbfmmlaq_f32(b2, ahi1, xh);
            xl = vld1q_bf16(xp3 + go); xh = vld1q_bf16(xp3 + go + 8);
            a3 = vbfmmlaq_f32(a3, alo0, xl); a3 = vbfmmlaq_f32(a3, ahi0, xh);
            b3 = vbfmmlaq_f32(b3, alo1, xl); b3 = vbfmmlaq_f32(b3, ahi1, xh);
            xl = vld1q_bf16(xp4 + go); xh = vld1q_bf16(xp4 + go + 8);
            a4 = vbfmmlaq_f32(a4, alo0, xl); a4 = vbfmmlaq_f32(a4, ahi0, xh);
            b4 = vbfmmlaq_f32(b4, alo1, xl); b4 = vbfmmlaq_f32(b4, ahi1, xh);
            xl = vld1q_bf16(xp5 + go); xh = vld1q_bf16(xp5 + go + 8);
            a5 = vbfmmlaq_f32(a5, alo0, xl); a5 = vbfmmlaq_f32(a5, ahi0, xh);
            b5 = vbfmmlaq_f32(b5, alo1, xl); b5 = vbfmmlaq_f32(b5, ahi1, xh);
            xl = vld1q_bf16(xp6 + go); xh = vld1q_bf16(xp6 + go + 8);
            a6 = vbfmmlaq_f32(a6, alo0, xl); a6 = vbfmmlaq_f32(a6, ahi0, xh);
            b6 = vbfmmlaq_f32(b6, alo1, xl); b6 = vbfmmlaq_f32(b6, ahi1, xh);
            xl = vld1q_bf16(xp7 + go); xh = vld1q_bf16(xp7 + go + 8);
            a7 = vbfmmlaq_f32(a7, alo0, xl); a7 = vbfmmlaq_f32(a7, ahi0, xh);
            b7 = vbfmmlaq_f32(b7, alo1, xl); b7 = vbfmmlaq_f32(b7, ahi1, xh);
        }
    } else {
        for (; g + 2 <= nk4; g += 2) {
            bfloat16x8_t rw0 = vld1q_bf16(w0 + g * 4), rw1 = vld1q_bf16(w1 + g * 4);
            bfloat16x8_t rw2 = vld1q_bf16(w2 + g * 4), rw3 = vld1q_bf16(w3 + g * 4);
            bfloat16x8_t alo0 = vcombine_bf16(vget_low_bf16(rw0),  vget_low_bf16(rw1));
            bfloat16x8_t ahi0 = vcombine_bf16(vget_high_bf16(rw0), vget_high_bf16(rw1));
            bfloat16x8_t alo1 = vcombine_bf16(vget_low_bf16(rw2),  vget_low_bf16(rw3));
            bfloat16x8_t ahi1 = vcombine_bf16(vget_high_bf16(rw2), vget_high_bf16(rw3));
            size_t go = (size_t)g * 8;
            bfloat16x8_t xl, xh;
            xl = vld1q_bf16(xp0 + go); xh = vld1q_bf16(xp0 + go + 8);
            a0 = vbfmmlaq_f32(a0, alo0, xl); a0 = vbfmmlaq_f32(a0, ahi0, xh);
            b0 = vbfmmlaq_f32(b0, alo1, xl); b0 = vbfmmlaq_f32(b0, ahi1, xh);
            if (mpairs >= 2) { xl = vld1q_bf16(xp1 + go); xh = vld1q_bf16(xp1 + go + 8); a1 = vbfmmlaq_f32(a1, alo0, xl); a1 = vbfmmlaq_f32(a1, ahi0, xh); b1 = vbfmmlaq_f32(b1, alo1, xl); b1 = vbfmmlaq_f32(b1, ahi1, xh); }
            if (mpairs >= 3) { xl = vld1q_bf16(xp2 + go); xh = vld1q_bf16(xp2 + go + 8); a2 = vbfmmlaq_f32(a2, alo0, xl); a2 = vbfmmlaq_f32(a2, ahi0, xh); b2 = vbfmmlaq_f32(b2, alo1, xl); b2 = vbfmmlaq_f32(b2, ahi1, xh); }
            if (mpairs >= 4) { xl = vld1q_bf16(xp3 + go); xh = vld1q_bf16(xp3 + go + 8); a3 = vbfmmlaq_f32(a3, alo0, xl); a3 = vbfmmlaq_f32(a3, ahi0, xh); b3 = vbfmmlaq_f32(b3, alo1, xl); b3 = vbfmmlaq_f32(b3, ahi1, xh); }
            if (mpairs >= 5) { xl = vld1q_bf16(xp4 + go); xh = vld1q_bf16(xp4 + go + 8); a4 = vbfmmlaq_f32(a4, alo0, xl); a4 = vbfmmlaq_f32(a4, ahi0, xh); b4 = vbfmmlaq_f32(b4, alo1, xl); b4 = vbfmmlaq_f32(b4, ahi1, xh); }
            if (mpairs >= 6) { xl = vld1q_bf16(xp5 + go); xh = vld1q_bf16(xp5 + go + 8); a5 = vbfmmlaq_f32(a5, alo0, xl); a5 = vbfmmlaq_f32(a5, ahi0, xh); b5 = vbfmmlaq_f32(b5, alo1, xl); b5 = vbfmmlaq_f32(b5, ahi1, xh); }
            if (mpairs >= 7) { xl = vld1q_bf16(xp6 + go); xh = vld1q_bf16(xp6 + go + 8); a6 = vbfmmlaq_f32(a6, alo0, xl); a6 = vbfmmlaq_f32(a6, ahi0, xh); b6 = vbfmmlaq_f32(b6, alo1, xl); b6 = vbfmmlaq_f32(b6, ahi1, xh); }
        }
    }
    for (; g < nk4; g++) {
        bfloat16x8_t aa = vcombine_bf16(vld1_bf16(w0 + g * 4), vld1_bf16(w1 + g * 4));
        bfloat16x8_t bb = vcombine_bf16(vld1_bf16(w2 + g * 4), vld1_bf16(w3 + g * 4));
        size_t go = (size_t)g * 8;
        bfloat16x8_t x = vld1q_bf16(xp0 + go); a0 = vbfmmlaq_f32(a0, aa, x); b0 = vbfmmlaq_f32(b0, bb, x);
        if (mpairs >= 2) { x = vld1q_bf16(xp1 + go); a1 = vbfmmlaq_f32(a1, aa, x); b1 = vbfmmlaq_f32(b1, bb, x); }
        if (mpairs >= 3) { x = vld1q_bf16(xp2 + go); a2 = vbfmmlaq_f32(a2, aa, x); b2 = vbfmmlaq_f32(b2, bb, x); }
        if (mpairs >= 4) { x = vld1q_bf16(xp3 + go); a3 = vbfmmlaq_f32(a3, aa, x); b3 = vbfmmlaq_f32(b3, bb, x); }
        if (mpairs >= 5) { x = vld1q_bf16(xp4 + go); a4 = vbfmmlaq_f32(a4, aa, x); b4 = vbfmmlaq_f32(b4, bb, x); }
        if (mpairs >= 6) { x = vld1q_bf16(xp5 + go); a5 = vbfmmlaq_f32(a5, aa, x); b5 = vbfmmlaq_f32(b5, bb, x); }
        if (mpairs >= 7) { x = vld1q_bf16(xp6 + go); a6 = vbfmmlaq_f32(a6, aa, x); b6 = vbfmmlaq_f32(b6, bb, x); }
        if (mpairs >= 8) { x = vld1q_bf16(xp7 + go); a7 = vbfmmlaq_f32(a7, aa, x); b7 = vbfmmlaq_f32(b7, bb, x); }
    }
    float t[4];
    #define VIS_UNPACK_M16(k, av, bv) do { \
        vst1q_f32(t, (av)); out0[2*(k)] = t[0]; out0[2*(k)+1] = t[1]; out1[2*(k)] = t[2]; out1[2*(k)+1] = t[3]; \
        vst1q_f32(t, (bv)); out2[2*(k)] = t[0]; out2[2*(k)+1] = t[1]; out3[2*(k)] = t[2]; out3[2*(k)+1] = t[3]; \
    } while (0)
    VIS_UNPACK_M16(0, a0, b0);
    if (mpairs >= 2) VIS_UNPACK_M16(1, a1, b1);
    if (mpairs >= 3) VIS_UNPACK_M16(2, a2, b2);
    if (mpairs >= 4) VIS_UNPACK_M16(3, a3, b3);
    if (mpairs >= 5) VIS_UNPACK_M16(4, a4, b4);
    if (mpairs >= 6) VIS_UNPACK_M16(5, a5, b5);
    if (mpairs >= 7) VIS_UNPACK_M16(6, a6, b6);
    if (mpairs >= 8) VIS_UNPACK_M16(7, a7, b7);
    #undef VIS_UNPACK_M16
}

static inline void vis_bfmmla_2rows_m8(
    const bfloat16_t * restrict w0, const bfloat16_t * restrict w1,
    const bfloat16_t * restrict x_pairs, int nk4, int mpairs,
    float out0[8], float out1[8]
) {
    float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = vdupq_n_f32(0.0f);
    float32x4_t acc2 = vdupq_n_f32(0.0f), acc3 = vdupq_n_f32(0.0f);
    const bfloat16_t *xp0 = x_pairs;
    const bfloat16_t *xp1 = (mpairs >= 2) ? (x_pairs + (size_t)1 * nk4 * 8) : xp0;
    const bfloat16_t *xp2 = (mpairs >= 3) ? (x_pairs + (size_t)2 * nk4 * 8) : xp0;
    const bfloat16_t *xp3 = (mpairs >= 4) ? (x_pairs + (size_t)3 * nk4 * 8) : xp0;

    int g = 0;
    for (; g + 2 <= nk4; g += 2) {
        bfloat16x8_t rw0 = vld1q_bf16(w0 + g * 4);
        bfloat16x8_t rw1 = vld1q_bf16(w1 + g * 4);
        bfloat16x8_t alo = vcombine_bf16(vget_low_bf16(rw0),  vget_low_bf16(rw1));
        bfloat16x8_t ahi = vcombine_bf16(vget_high_bf16(rw0), vget_high_bf16(rw1));
        acc0 = vbfmmlaq_f32(acc0, alo, vld1q_bf16(xp0 + (size_t)g * 8));
        acc0 = vbfmmlaq_f32(acc0, ahi, vld1q_bf16(xp0 + (size_t)(g + 1) * 8));
        if (mpairs >= 2) {
            acc1 = vbfmmlaq_f32(acc1, alo, vld1q_bf16(xp1 + (size_t)g * 8));
            acc1 = vbfmmlaq_f32(acc1, ahi, vld1q_bf16(xp1 + (size_t)(g + 1) * 8));
        }
        if (mpairs >= 3) {
            acc2 = vbfmmlaq_f32(acc2, alo, vld1q_bf16(xp2 + (size_t)g * 8));
            acc2 = vbfmmlaq_f32(acc2, ahi, vld1q_bf16(xp2 + (size_t)(g + 1) * 8));
        }
        if (mpairs >= 4) {
            acc3 = vbfmmlaq_f32(acc3, alo, vld1q_bf16(xp3 + (size_t)g * 8));
            acc3 = vbfmmlaq_f32(acc3, ahi, vld1q_bf16(xp3 + (size_t)(g + 1) * 8));
        }
    }
    for (; g < nk4; g++) {
        bfloat16x8_t a = vcombine_bf16(vld1_bf16(w0 + g * 4), vld1_bf16(w1 + g * 4));
        acc0 = vbfmmlaq_f32(acc0, a, vld1q_bf16(xp0 + (size_t)g * 8));
        if (mpairs >= 2) acc1 = vbfmmlaq_f32(acc1, a, vld1q_bf16(xp1 + (size_t)g * 8));
        if (mpairs >= 3) acc2 = vbfmmlaq_f32(acc2, a, vld1q_bf16(xp2 + (size_t)g * 8));
        if (mpairs >= 4) acc3 = vbfmmlaq_f32(acc3, a, vld1q_bf16(xp3 + (size_t)g * 8));
    }
    float t[4];
    vst1q_f32(t, acc0); out0[0] = t[0]; out0[1] = t[1]; out1[0] = t[2]; out1[1] = t[3];
    if (mpairs >= 2) { vst1q_f32(t, acc1); out0[2] = t[0]; out0[3] = t[1]; out1[2] = t[2]; out1[3] = t[3]; }
    if (mpairs >= 3) { vst1q_f32(t, acc2); out0[4] = t[0]; out0[5] = t[1]; out1[4] = t[2]; out1[5] = t[3]; }
    if (mpairs >= 4) { vst1q_f32(t, acc3); out0[6] = t[0]; out0[7] = t[1]; out1[6] = t[2]; out1[7] = t[3]; }
}
static inline void vis_f16_row_to_bf16(const uint16_t * restrict src, bfloat16_t * restrict dst, int K) {
    const __fp16 *h = (const __fp16 *)src;
    int k = 0;
    for (; k + 8 <= K; k += 8) {
        float32x4_t f0 = vcvt_f32_f16(vld1_f16(h + k));
        float32x4_t f1 = vcvt_f32_f16(vld1_f16(h + k + 4));
        vst1q_bf16(dst + k, vcvtq_high_bf16_f32(vcvtq_low_bf16_f32(f0), f1));
    }
    for (; k + 4 <= K; k += 4) {
        float32x4_t f0 = vcvt_f32_f16(vld1_f16(h + k));
        vst1_bf16(dst + k, vcvt_bf16_f32(f0));
    }
}

/* L2-aware M-blocking: keep packed BF16 X-tile (mb_step * K * 2 B) <= 192 KiB inside 512 KiB L2/core. */
static inline int vis_choose_mb_step(int K) {
    if (K <= 0) return 64;
    int mb = (int)((192u * 1024u) / (2u * (size_t)K));
    mb = (mb / 16) * 16;
    if (mb < 16)  mb = 16;
    if (mb > 128) mb = 128;
    return mb;
}

static uint64_t vis_weight_fingerprint(const uint8_t *w, size_t nbytes, int fmt, int N_cpu, int K) {
    uint64_t h = 0xcbf29ce484222325ULL;
    h ^= (uint64_t)(uint32_t)fmt;   h *= 0x100000001b3ULL;
    h ^= (uint64_t)(uint32_t)N_cpu; h *= 0x100000001b3ULL;
    h ^= (uint64_t)(uint32_t)K;     h *= 0x100000001b3ULL;
    h ^= (uint64_t)nbytes;          h *= 0x100000001b3ULL;
    if (!w || nbytes == 0u) return h;
    if (nbytes < 8u) {
        for (size_t i = 0; i < nbytes; i++) {
            h ^= (uint64_t)w[i];
            h *= 0x100000001b3ULL;
        }
        return h;
    }
    const size_t max_off = nbytes - 8u;
    const int n_samples = 32;
    for (int s = 0; s < n_samples; s++) {
        size_t off = (s == n_samples - 1) ? max_off : ((max_off * (size_t)s) / (size_t)(n_samples - 1));
        uint64_t v = 0u;
        memcpy(&v, w + off, sizeof(v));
        h ^= v;
        h *= 0x100000001b3ULL;
    }
    return h;
}

typedef struct {
    const TriPiVisionCtx *vctx;
    const uint8_t        *w_src;
    uint16_t             *w_dst;
    int                   fmt;
    int                   N_cpu;
    int                   K;
    size_t                rb;
} VisPackWTaskCtx;

static void vis_pack_w_bf16_task(int tid, int nt, void *p) {
    VisPackWTaskCtx *c = (VisPackWTaskCtx *)p;
    const int N_cpu = c->N_cpu, K = c->K, nk4 = K / 4;
    const int n_quads = N_cpu / 4;
    const int is_f16 = (c->fmt == TRIPI_GGML_F16);
    const size_t rb = c->rb;
    int q0 = 0, q1 = 0;
    vis_split_range(c->vctx, tid, nt, n_quads, 1, &q0, &q1);

    for (int q = q0; q < q1; q++) {
        const int r = q * 4;
        bfloat16_t *dst = (bfloat16_t *)(c->w_dst + (size_t)q * (size_t)nk4 * 16u);
        if (is_f16) {
            const __fp16 *s0 = (const __fp16 *)(c->w_src + (size_t)(r + 0) * rb);
            const __fp16 *s1 = (const __fp16 *)(c->w_src + (size_t)(r + 1) * rb);
            const __fp16 *s2 = (const __fp16 *)(c->w_src + (size_t)(r + 2) * rb);
            const __fp16 *s3 = (const __fp16 *)(c->w_src + (size_t)(r + 3) * rb);
            int g = 0;
            for (; g + 2 <= nk4; g += 2) {
                float32x4_t f0a = vcvt_f32_f16(vld1_f16(s0 + g * 4));
                float32x4_t f1a = vcvt_f32_f16(vld1_f16(s1 + g * 4));
                float32x4_t f2a = vcvt_f32_f16(vld1_f16(s2 + g * 4));
                float32x4_t f3a = vcvt_f32_f16(vld1_f16(s3 + g * 4));
                float32x4_t f0b = vcvt_f32_f16(vld1_f16(s0 + g * 4 + 4));
                float32x4_t f1b = vcvt_f32_f16(vld1_f16(s1 + g * 4 + 4));
                float32x4_t f2b = vcvt_f32_f16(vld1_f16(s2 + g * 4 + 4));
                float32x4_t f3b = vcvt_f32_f16(vld1_f16(s3 + g * 4 + 4));
                vst1q_bf16(dst + 0,  vcvtq_high_bf16_f32(vcvtq_low_bf16_f32(f0a), f1a));
                vst1q_bf16(dst + 8,  vcvtq_high_bf16_f32(vcvtq_low_bf16_f32(f2a), f3a));
                vst1q_bf16(dst + 16, vcvtq_high_bf16_f32(vcvtq_low_bf16_f32(f0b), f1b));
                vst1q_bf16(dst + 24, vcvtq_high_bf16_f32(vcvtq_low_bf16_f32(f2b), f3b));
                dst += 32;
            }
            for (; g < nk4; g++) {
                float32x4_t f0a = vcvt_f32_f16(vld1_f16(s0 + g * 4));
                float32x4_t f1a = vcvt_f32_f16(vld1_f16(s1 + g * 4));
                float32x4_t f2a = vcvt_f32_f16(vld1_f16(s2 + g * 4));
                float32x4_t f3a = vcvt_f32_f16(vld1_f16(s3 + g * 4));
                vst1q_bf16(dst + 0, vcvtq_high_bf16_f32(vcvtq_low_bf16_f32(f0a), f1a));
                vst1q_bf16(dst + 8, vcvtq_high_bf16_f32(vcvtq_low_bf16_f32(f2a), f3a));
                dst += 16;
            }
        } else {
            const bfloat16_t *s0 = (const bfloat16_t *)(c->w_src + (size_t)(r + 0) * rb);
            const bfloat16_t *s1 = (const bfloat16_t *)(c->w_src + (size_t)(r + 1) * rb);
            const bfloat16_t *s2 = (const bfloat16_t *)(c->w_src + (size_t)(r + 2) * rb);
            const bfloat16_t *s3 = (const bfloat16_t *)(c->w_src + (size_t)(r + 3) * rb);
            int g = 0;
            for (; g + 2 <= nk4; g += 2) {
                bfloat16x8_t rw0 = vld1q_bf16(s0 + g * 4), rw1 = vld1q_bf16(s1 + g * 4);
                bfloat16x8_t rw2 = vld1q_bf16(s2 + g * 4), rw3 = vld1q_bf16(s3 + g * 4);
                vst1q_bf16(dst + 0,  vcombine_bf16(vget_low_bf16(rw0),  vget_low_bf16(rw1)));
                vst1q_bf16(dst + 8,  vcombine_bf16(vget_low_bf16(rw2),  vget_low_bf16(rw3)));
                vst1q_bf16(dst + 16, vcombine_bf16(vget_high_bf16(rw0), vget_high_bf16(rw1)));
                vst1q_bf16(dst + 24, vcombine_bf16(vget_high_bf16(rw2), vget_high_bf16(rw3)));
                dst += 32;
            }
            for (; g < nk4; g++) {
                vst1q_bf16(dst + 0, vcombine_bf16(vld1_bf16(s0 + g * 4), vld1_bf16(s1 + g * 4)));
                vst1q_bf16(dst + 8, vcombine_bf16(vld1_bf16(s2 + g * 4), vld1_bf16(s3 + g * 4)));
                dst += 16;
            }
        }
    }

    if (tid == 0) {
        const int r_tail = n_quads * 4;
        for (int r = r_tail; r < N_cpu; r++) {
            bfloat16_t *dst = (bfloat16_t *)(c->w_dst + (size_t)r * (size_t)K);
            if (is_f16) {
                vis_f16_row_to_bf16((const uint16_t *)(c->w_src + (size_t)r * rb), dst, K);
            } else {
                memcpy(dst, c->w_src + (size_t)r * rb, (size_t)K * sizeof(uint16_t));
            }
        }
    }
}

static void vis_wcache_init_budget(VisWeightCache *wc) {
    if (wc->inited) return;
    wc->inited = 1;
    size_t mb = 384u;
    const char *env = getenv("TRIPI_VIS_WEIGHT_CACHE_MB");
    if (env && env[0]) {
        char *end = NULL;
        errno = 0;
        long v = strtol(env, &end, 10);
        if (errno == 0 && end != env && *end == '\0') {
            if (v <= 0) mb = 0u;
            else if (v > 4096) mb = 4096u;
            else mb = (size_t)v;
        }
    }
    wc->max_bytes = mb * 1024u * 1024u;
}

/* Lookup or populate packed 4-row interleaved BF16 weights (persistent LRU cache or hoisted VisScratch). */
static const uint16_t *vis_get_packed_bf16_weights(
    TriPiVisionCtx *vctx, const TriPiVisLinear *lin, int N_cpu, int K
) {
    if (!vctx || !lin || !lin->w || N_cpu <= 0 || K <= 0 || (K % 4) != 0) return NULL;
    if (lin->fmt != TRIPI_GGML_F16 && lin->fmt != TRIPI_GGML_BF16) return NULL;
    const size_t rb = tripi_ggml_row_bytes(lin->fmt, K);
    const size_t src_bytes = (size_t)N_cpu * rb;
    const size_t need_el   = (size_t)N_cpu * (size_t)K;
    const size_t need_bytes = need_el * sizeof(uint16_t);

    VisWeightCache *wc = &vctx->wcache;
    vis_wcache_init_budget(wc);
    if (wc->max_bytes > 0u && need_bytes <= wc->max_bytes) {
        const uint64_t fp = vis_weight_fingerprint((const uint8_t *)lin->w, src_bytes, lin->fmt, N_cpu, K);
        for (int i = 0; i < wc->n_entries; i++) {
            VisWeightCacheEntry *e = &wc->entries[i];
            if (e->w_ptr == lin->w && e->fmt == lin->fmt && e->N_cpu == N_cpu && e->K == K) {
                if (e->fingerprint == fp) {
                    e->last_used = ++wc->clock;
                    return e->packed;
                }
                /* Weight memory at this pointer changed contents: evict stale entry before repacking. */
                free(e->packed);
                wc->used_bytes -= e->nbytes;
                wc->entries[i] = wc->entries[--wc->n_entries];
                break;
            }
        }
        while (wc->n_entries > 0 &&
               (wc->n_entries >= VIS_WCACHE_MAX_ENTRIES || wc->used_bytes + need_bytes > wc->max_bytes)) {
            int lru = 0;
            for (int i = 1; i < wc->n_entries; i++) {
                if (wc->entries[i].last_used < wc->entries[lru].last_used) lru = i;
            }
            free(wc->entries[lru].packed);
            wc->used_bytes -= wc->entries[lru].nbytes;
            wc->entries[lru] = wc->entries[--wc->n_entries];
        }
        void *mem = NULL;
        if (posix_memalign(&mem, 64, need_bytes) == 0 && mem) {
            uint16_t *dst = (uint16_t *)mem;
            VisPackWTaskCtx pc = { vctx, (const uint8_t *)lin->w, dst, lin->fmt, N_cpu, K, rb };
            vis_parallel(vctx, vis_pack_w_bf16_task, &pc);
            VisWeightCacheEntry *ne = &wc->entries[wc->n_entries++];
            ne->w_ptr       = lin->w;
            ne->fmt         = lin->fmt;
            ne->N_cpu       = N_cpu;
            ne->K           = K;
            ne->fingerprint = fp;
            ne->last_used   = ++wc->clock;
            ne->nbytes      = need_bytes;
            ne->packed      = dst;
            wc->used_bytes += need_bytes;
            return dst;
        }
    }

    /* Cache disabled, oversized weight, or OOM: hoist pack ONCE into VisScratch::w_bf_s outside mb loop! */
    VisScratch *sc = &vctx->scratch;
    if (need_el > sc->cap_w_bf) {
        uint16_t *nw = (uint16_t *)realloc(sc->w_bf_s, need_bytes);
        if (!nw) return NULL;
        sc->w_bf_s = nw;
        sc->cap_w_bf = need_el;
    }
    VisPackWTaskCtx pc = { vctx, (const uint8_t *)lin->w, sc->w_bf_s, lin->fmt, N_cpu, K, rb };
    vis_parallel(vctx, vis_pack_w_bf16_task, &pc);
    return sc->w_bf_s;
}

static inline void vis_bfmmla_4rows_m16_packed(
    const bfloat16_t * restrict wp,
    const bfloat16_t * restrict x_pairs, int nk4, int mpairs,
    float out0[16], float out1[16], float out2[16], float out3[16]
) {
    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f), a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
    float32x4_t a4 = vdupq_n_f32(0.0f), a5 = vdupq_n_f32(0.0f), a6 = vdupq_n_f32(0.0f), a7 = vdupq_n_f32(0.0f);
    float32x4_t b0 = vdupq_n_f32(0.0f), b1 = vdupq_n_f32(0.0f), b2 = vdupq_n_f32(0.0f), b3 = vdupq_n_f32(0.0f);
    float32x4_t b4 = vdupq_n_f32(0.0f), b5 = vdupq_n_f32(0.0f), b6 = vdupq_n_f32(0.0f), b7 = vdupq_n_f32(0.0f);
    const size_t xstr = (size_t)nk4 * 8u;
    const bfloat16_t *xp0 = x_pairs;
    const bfloat16_t *xp1 = (mpairs >= 2) ? (x_pairs + 1 * xstr) : xp0;
    const bfloat16_t *xp2 = (mpairs >= 3) ? (x_pairs + 2 * xstr) : xp0;
    const bfloat16_t *xp3 = (mpairs >= 4) ? (x_pairs + 3 * xstr) : xp0;
    const bfloat16_t *xp4 = (mpairs >= 5) ? (x_pairs + 4 * xstr) : xp0;
    const bfloat16_t *xp5 = (mpairs >= 6) ? (x_pairs + 5 * xstr) : xp0;
    const bfloat16_t *xp6 = (mpairs >= 7) ? (x_pairs + 6 * xstr) : xp0;
    const bfloat16_t *xp7 = (mpairs >= 8) ? (x_pairs + 7 * xstr) : xp0;

    int g = 0;
    if (mpairs == 8) {
        for (; g + 2 <= nk4; g += 2) {
            __builtin_prefetch(wp + 128, 0, 1);
            bfloat16x8_t alo0 = vld1q_bf16(wp + 0);
            bfloat16x8_t alo1 = vld1q_bf16(wp + 8);
            bfloat16x8_t ahi0 = vld1q_bf16(wp + 16);
            bfloat16x8_t ahi1 = vld1q_bf16(wp + 24);
            wp += 32;
            size_t go = (size_t)g * 8u;
            bfloat16x8_t xl, xh;
            xl = vld1q_bf16(xp0 + go); xh = vld1q_bf16(xp0 + go + 8);
            a0 = vbfmmlaq_f32(a0, alo0, xl); a0 = vbfmmlaq_f32(a0, ahi0, xh);
            b0 = vbfmmlaq_f32(b0, alo1, xl); b0 = vbfmmlaq_f32(b0, ahi1, xh);
            xl = vld1q_bf16(xp1 + go); xh = vld1q_bf16(xp1 + go + 8);
            a1 = vbfmmlaq_f32(a1, alo0, xl); a1 = vbfmmlaq_f32(a1, ahi0, xh);
            b1 = vbfmmlaq_f32(b1, alo1, xl); b1 = vbfmmlaq_f32(b1, ahi1, xh);
            xl = vld1q_bf16(xp2 + go); xh = vld1q_bf16(xp2 + go + 8);
            a2 = vbfmmlaq_f32(a2, alo0, xl); a2 = vbfmmlaq_f32(a2, ahi0, xh);
            b2 = vbfmmlaq_f32(b2, alo1, xl); b2 = vbfmmlaq_f32(b2, ahi1, xh);
            xl = vld1q_bf16(xp3 + go); xh = vld1q_bf16(xp3 + go + 8);
            a3 = vbfmmlaq_f32(a3, alo0, xl); a3 = vbfmmlaq_f32(a3, ahi0, xh);
            b3 = vbfmmlaq_f32(b3, alo1, xl); b3 = vbfmmlaq_f32(b3, ahi1, xh);
            xl = vld1q_bf16(xp4 + go); xh = vld1q_bf16(xp4 + go + 8);
            a4 = vbfmmlaq_f32(a4, alo0, xl); a4 = vbfmmlaq_f32(a4, ahi0, xh);
            b4 = vbfmmlaq_f32(b4, alo1, xl); b4 = vbfmmlaq_f32(b4, ahi1, xh);
            xl = vld1q_bf16(xp5 + go); xh = vld1q_bf16(xp5 + go + 8);
            a5 = vbfmmlaq_f32(a5, alo0, xl); a5 = vbfmmlaq_f32(a5, ahi0, xh);
            b5 = vbfmmlaq_f32(b5, alo1, xl); b5 = vbfmmlaq_f32(b5, ahi1, xh);
            xl = vld1q_bf16(xp6 + go); xh = vld1q_bf16(xp6 + go + 8);
            a6 = vbfmmlaq_f32(a6, alo0, xl); a6 = vbfmmlaq_f32(a6, ahi0, xh);
            b6 = vbfmmlaq_f32(b6, alo1, xl); b6 = vbfmmlaq_f32(b6, ahi1, xh);
            xl = vld1q_bf16(xp7 + go); xh = vld1q_bf16(xp7 + go + 8);
            a7 = vbfmmlaq_f32(a7, alo0, xl); a7 = vbfmmlaq_f32(a7, ahi0, xh);
            b7 = vbfmmlaq_f32(b7, alo1, xl); b7 = vbfmmlaq_f32(b7, ahi1, xh);
        }
    } else {
        for (; g + 2 <= nk4; g += 2) {
            bfloat16x8_t alo0 = vld1q_bf16(wp + 0);
            bfloat16x8_t alo1 = vld1q_bf16(wp + 8);
            bfloat16x8_t ahi0 = vld1q_bf16(wp + 16);
            bfloat16x8_t ahi1 = vld1q_bf16(wp + 24);
            wp += 32;
            size_t go = (size_t)g * 8u;
            bfloat16x8_t xl, xh;
            xl = vld1q_bf16(xp0 + go); xh = vld1q_bf16(xp0 + go + 8);
            a0 = vbfmmlaq_f32(a0, alo0, xl); a0 = vbfmmlaq_f32(a0, ahi0, xh);
            b0 = vbfmmlaq_f32(b0, alo1, xl); b0 = vbfmmlaq_f32(b0, ahi1, xh);
            if (mpairs >= 2) { xl = vld1q_bf16(xp1 + go); xh = vld1q_bf16(xp1 + go + 8); a1 = vbfmmlaq_f32(a1, alo0, xl); a1 = vbfmmlaq_f32(a1, ahi0, xh); b1 = vbfmmlaq_f32(b1, alo1, xl); b1 = vbfmmlaq_f32(b1, ahi1, xh); }
            if (mpairs >= 3) { xl = vld1q_bf16(xp2 + go); xh = vld1q_bf16(xp2 + go + 8); a2 = vbfmmlaq_f32(a2, alo0, xl); a2 = vbfmmlaq_f32(a2, ahi0, xh); b2 = vbfmmlaq_f32(b2, alo1, xl); b2 = vbfmmlaq_f32(b2, ahi1, xh); }
            if (mpairs >= 4) { xl = vld1q_bf16(xp3 + go); xh = vld1q_bf16(xp3 + go + 8); a3 = vbfmmlaq_f32(a3, alo0, xl); a3 = vbfmmlaq_f32(a3, ahi0, xh); b3 = vbfmmlaq_f32(b3, alo1, xl); b3 = vbfmmlaq_f32(b3, ahi1, xh); }
            if (mpairs >= 5) { xl = vld1q_bf16(xp4 + go); xh = vld1q_bf16(xp4 + go + 8); a4 = vbfmmlaq_f32(a4, alo0, xl); a4 = vbfmmlaq_f32(a4, ahi0, xh); b4 = vbfmmlaq_f32(b4, alo1, xl); b4 = vbfmmlaq_f32(b4, ahi1, xh); }
            if (mpairs >= 6) { xl = vld1q_bf16(xp5 + go); xh = vld1q_bf16(xp5 + go + 8); a5 = vbfmmlaq_f32(a5, alo0, xl); a5 = vbfmmlaq_f32(a5, ahi0, xh); b5 = vbfmmlaq_f32(b5, alo1, xl); b5 = vbfmmlaq_f32(b5, ahi1, xh); }
            if (mpairs >= 7) { xl = vld1q_bf16(xp6 + go); xh = vld1q_bf16(xp6 + go + 8); a6 = vbfmmlaq_f32(a6, alo0, xl); a6 = vbfmmlaq_f32(a6, ahi0, xh); b6 = vbfmmlaq_f32(b6, alo1, xl); b6 = vbfmmlaq_f32(b6, ahi1, xh); }
        }
    }
    for (; g < nk4; g++) {
        bfloat16x8_t aa = vld1q_bf16(wp + 0);
        bfloat16x8_t bb = vld1q_bf16(wp + 8);
        wp += 16;
        size_t go = (size_t)g * 8u;
        bfloat16x8_t x = vld1q_bf16(xp0 + go); a0 = vbfmmlaq_f32(a0, aa, x); b0 = vbfmmlaq_f32(b0, bb, x);
        if (mpairs >= 2) { x = vld1q_bf16(xp1 + go); a1 = vbfmmlaq_f32(a1, aa, x); b1 = vbfmmlaq_f32(b1, bb, x); }
        if (mpairs >= 3) { x = vld1q_bf16(xp2 + go); a2 = vbfmmlaq_f32(a2, aa, x); b2 = vbfmmlaq_f32(b2, bb, x); }
        if (mpairs >= 4) { x = vld1q_bf16(xp3 + go); a3 = vbfmmlaq_f32(a3, aa, x); b3 = vbfmmlaq_f32(b3, bb, x); }
        if (mpairs >= 5) { x = vld1q_bf16(xp4 + go); a4 = vbfmmlaq_f32(a4, aa, x); b4 = vbfmmlaq_f32(b4, bb, x); }
        if (mpairs >= 6) { x = vld1q_bf16(xp5 + go); a5 = vbfmmlaq_f32(a5, aa, x); b5 = vbfmmlaq_f32(b5, bb, x); }
        if (mpairs >= 7) { x = vld1q_bf16(xp6 + go); a6 = vbfmmlaq_f32(a6, aa, x); b6 = vbfmmlaq_f32(b6, bb, x); }
        if (mpairs >= 8) { x = vld1q_bf16(xp7 + go); a7 = vbfmmlaq_f32(a7, aa, x); b7 = vbfmmlaq_f32(b7, bb, x); }
    }
    float t[4];
    #define VIS_UNPACK_M16P(k, av, bv) do { \
        vst1q_f32(t, (av)); out0[2*(k)] = t[0]; out0[2*(k)+1] = t[1]; out1[2*(k)] = t[2]; out1[2*(k)+1] = t[3]; \
        vst1q_f32(t, (bv)); out2[2*(k)] = t[0]; out2[2*(k)+1] = t[1]; out3[2*(k)] = t[2]; out3[2*(k)+1] = t[3]; \
    } while (0)
    VIS_UNPACK_M16P(0, a0, b0);
    if (mpairs >= 2) VIS_UNPACK_M16P(1, a1, b1);
    if (mpairs >= 3) VIS_UNPACK_M16P(2, a2, b2);
    if (mpairs >= 4) VIS_UNPACK_M16P(3, a3, b3);
    if (mpairs >= 5) VIS_UNPACK_M16P(4, a4, b4);
    if (mpairs >= 6) VIS_UNPACK_M16P(5, a5, b5);
    if (mpairs >= 7) VIS_UNPACK_M16P(6, a6, b6);
    if (mpairs >= 8) VIS_UNPACK_M16P(7, a7, b7);
    #undef VIS_UNPACK_M16P
}

static inline void vis_bfmmla_4rows_m8_packed(
    const bfloat16_t * restrict wp,
    const bfloat16_t * restrict x_pairs, int nk4, int mpairs,
    float out0[8], float out1[8], float out2[8], float out3[8]
) {
    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f), a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
    float32x4_t b0 = vdupq_n_f32(0.0f), b1 = vdupq_n_f32(0.0f), b2 = vdupq_n_f32(0.0f), b3 = vdupq_n_f32(0.0f);
    const size_t xstr = (size_t)nk4 * 8u;
    const bfloat16_t *xp0 = x_pairs;
    const bfloat16_t *xp1 = (mpairs >= 2) ? (x_pairs + 1 * xstr) : xp0;
    const bfloat16_t *xp2 = (mpairs >= 3) ? (x_pairs + 2 * xstr) : xp0;
    const bfloat16_t *xp3 = (mpairs >= 4) ? (x_pairs + 3 * xstr) : xp0;

    int g = 0;
    for (; g + 2 <= nk4; g += 2) {
        bfloat16x8_t alo0 = vld1q_bf16(wp + 0);
        bfloat16x8_t alo1 = vld1q_bf16(wp + 8);
        bfloat16x8_t ahi0 = vld1q_bf16(wp + 16);
        bfloat16x8_t ahi1 = vld1q_bf16(wp + 24);
        wp += 32;
        size_t go = (size_t)g * 8u;
        bfloat16x8_t xl, xh;
        xl = vld1q_bf16(xp0 + go); xh = vld1q_bf16(xp0 + go + 8);
        a0 = vbfmmlaq_f32(a0, alo0, xl); a0 = vbfmmlaq_f32(a0, ahi0, xh);
        b0 = vbfmmlaq_f32(b0, alo1, xl); b0 = vbfmmlaq_f32(b0, ahi1, xh);
        if (mpairs >= 2) { xl = vld1q_bf16(xp1 + go); xh = vld1q_bf16(xp1 + go + 8); a1 = vbfmmlaq_f32(a1, alo0, xl); a1 = vbfmmlaq_f32(a1, ahi0, xh); b1 = vbfmmlaq_f32(b1, alo1, xl); b1 = vbfmmlaq_f32(b1, ahi1, xh); }
        if (mpairs >= 3) { xl = vld1q_bf16(xp2 + go); xh = vld1q_bf16(xp2 + go + 8); a2 = vbfmmlaq_f32(a2, alo0, xl); a2 = vbfmmlaq_f32(a2, ahi0, xh); b2 = vbfmmlaq_f32(b2, alo1, xl); b2 = vbfmmlaq_f32(b2, ahi1, xh); }
        if (mpairs >= 4) { xl = vld1q_bf16(xp3 + go); xh = vld1q_bf16(xp3 + go + 8); a3 = vbfmmlaq_f32(a3, alo0, xl); a3 = vbfmmlaq_f32(a3, ahi0, xh); b3 = vbfmmlaq_f32(b3, alo1, xl); b3 = vbfmmlaq_f32(b3, ahi1, xh); }
    }
    for (; g < nk4; g++) {
        bfloat16x8_t aa = vld1q_bf16(wp + 0);
        bfloat16x8_t bb = vld1q_bf16(wp + 8);
        wp += 16;
        size_t go = (size_t)g * 8u;
        bfloat16x8_t x = vld1q_bf16(xp0 + go); a0 = vbfmmlaq_f32(a0, aa, x); b0 = vbfmmlaq_f32(b0, bb, x);
        if (mpairs >= 2) { x = vld1q_bf16(xp1 + go); a1 = vbfmmlaq_f32(a1, aa, x); b1 = vbfmmlaq_f32(b1, bb, x); }
        if (mpairs >= 3) { x = vld1q_bf16(xp2 + go); a2 = vbfmmlaq_f32(a2, aa, x); b2 = vbfmmlaq_f32(b2, bb, x); }
        if (mpairs >= 4) { x = vld1q_bf16(xp3 + go); a3 = vbfmmlaq_f32(a3, aa, x); b3 = vbfmmlaq_f32(b3, bb, x); }
    }
    float t[4];
    #define VIS_UNPACK_M8P(k, av, bv) do { \
        vst1q_f32(t, (av)); out0[2*(k)] = t[0]; out0[2*(k)+1] = t[1]; out1[2*(k)] = t[2]; out1[2*(k)+1] = t[3]; \
        vst1q_f32(t, (bv)); out2[2*(k)] = t[0]; out2[2*(k)+1] = t[1]; out3[2*(k)] = t[2]; out3[2*(k)+1] = t[3]; \
    } while (0)
    VIS_UNPACK_M8P(0, a0, b0);
    if (mpairs >= 2) VIS_UNPACK_M8P(1, a1, b1);
    if (mpairs >= 3) VIS_UNPACK_M8P(2, a2, b2);
    if (mpairs >= 4) VIS_UNPACK_M8P(3, a3, b3);
    #undef VIS_UNPACK_M8P
}
#endif

static void vis_gemm_task(int tid, int nt, void *p) {
    VisGemmCtx *c = (VisGemmCtx *)p;
    const int N = c->N, N_cpu = c->N_cpu, K = c->K, M = c->M;
    int r0, r1;
    vis_split_range(c->vctx, tid, nt, N_cpu, 4, &r0, &r1);
    if (r0 >= r1) return;

    const TriPiVisLinear *lin = c->lin;
    const uint8_t *w = (const uint8_t *)lin->w;
    const int fmt = lin->fmt;
    const size_t rb = tripi_ggml_row_bytes(fmt, K);
    const int nb256 = K / 256, nb32 = K / 32;
    const float *bias = lin->b;
    const int do_out_clamp = lin->has_clamp;
    const float omin = lin->out_min, omax = lin->out_max;

#ifdef __ARM_FEATURE_BF16_VECTOR_ARITHMETIC
    if ((fmt == TRIPI_GGML_BF16 || fmt == TRIPI_GGML_F16) && c->x_bf_pairs && (K % 4) == 0) {
        const int nk4 = K / 4;
        const int mb_step = vis_choose_mb_step(K);
        if (c->w_bf_packed) {
            const bfloat16_t *wpack = (const bfloat16_t *)c->w_bf_packed;
            const size_t quad_stride = (size_t)nk4 * 16u;
            for (int mb = 0; mb < M; mb += mb_step) {
                const int me = (mb + mb_step < M) ? (mb + mb_step) : M;
                int r = r0;
                for (; r + 4 <= r1; r += 4) {
                    const bfloat16_t *wp = wpack + (size_t)(r / 4) * quad_stride;
                    const float b0 = bias ? bias[r + 0] : 0.0f, b1 = bias ? bias[r + 1] : 0.0f;
                    const float b2 = bias ? bias[r + 2] : 0.0f, b3 = bias ? bias[r + 3] : 0.0f;
                    for (int m0 = mb; m0 < me; m0 += 16) {
                        const int mc = (me - m0 < 16) ? (me - m0) : 16;
                        const int mpairs = (mc + 1) / 2;
                        const bfloat16_t *xp = (const bfloat16_t *)(c->x_bf_pairs + (size_t)(m0 / 2) * (size_t)nk4 * 8u);
                        float o0[16], o1[16], o2[16], o3[16];
                        if (mc > 8) {
                            vis_bfmmla_4rows_m16_packed(wp, xp, nk4, mpairs, o0, o1, o2, o3);
                        } else {
                            vis_bfmmla_4rows_m8_packed(wp, xp, nk4, mpairs, o0, o1, o2, o3);
                        }
                        for (int t = 0; t < mc; t++) {
                            float v0 = o0[t] + b0, v1 = o1[t] + b1, v2 = o2[t] + b2, v3 = o3[t] + b3;
                            if (do_out_clamp) {
                                if (v0 < omin) v0 = omin; else if (v0 > omax) v0 = omax;
                                if (v1 < omin) v1 = omin; else if (v1 > omax) v1 = omax;
                                if (v2 < omin) v2 = omin; else if (v2 > omax) v2 = omax;
                                if (v3 < omin) v3 = omin; else if (v3 > omax) v3 = omax;
                            }
                            float *yt = c->y + (size_t)(m0 + t) * N + r;
                            yt[0] = v0; yt[1] = v1; yt[2] = v2; yt[3] = v3;
                        }
                    }
                }
                for (; r + 2 <= r1; r += 2) {
                    const bfloat16_t *w0 = wpack + (size_t)(r + 0) * (size_t)K;
                    const bfloat16_t *w1 = wpack + (size_t)(r + 1) * (size_t)K;
                    const float b0 = bias ? bias[r] : 0.0f;
                    const float b1 = bias ? bias[r + 1] : 0.0f;
                    for (int m0 = mb; m0 < me; m0 += 8) {
                        const int mc = (me - m0 < 8) ? (me - m0) : 8;
                        const int mpairs = (mc + 1) / 2;
                        const bfloat16_t *xp = (const bfloat16_t *)(c->x_bf_pairs + (size_t)(m0 / 2) * (size_t)nk4 * 8u);
                        float o0[8], o1[8];
                        vis_bfmmla_2rows_m8(w0, w1, xp, nk4, mpairs, o0, o1);
                        for (int t = 0; t < mc; t++) {
                            float v0 = o0[t] + b0, v1 = o1[t] + b1;
                            if (do_out_clamp) {
                                if (v0 < omin) v0 = omin; else if (v0 > omax) v0 = omax;
                                if (v1 < omin) v1 = omin; else if (v1 > omax) v1 = omax;
                            }
                            c->y[(size_t)(m0 + t) * N + r]     = v0;
                            c->y[(size_t)(m0 + t) * N + r + 1] = v1;
                        }
                    }
                }
                for (; r < r1; r++) {
                    const uint16_t *wr = c->w_bf_packed + (size_t)r * (size_t)K;
                    const float br = bias ? bias[r] : 0.0f;
                    for (int m0 = mb; m0 < me; m0 += 8) {
                        const int mc = (me - m0 < 8) ? (me - m0) : 8;
                        float out8[8];
                        tripi_gemm_bf16_m8(wr, c->x + (size_t)m0 * K, K, K, mc, out8);
                        for (int t = 0; t < mc; t++) {
                            float v = out8[t] + br;
                            if (do_out_clamp) { if (v < omin) v = omin; else if (v > omax) v = omax; }
                            c->y[(size_t)(m0 + t) * N + r] = v;
                        }
                    }
                }
            }
            return;
        }

        const int is_f16 = (fmt == TRIPI_GGML_F16);
        bfloat16_t f16_bf_stack[4][2048];
        bfloat16_t *f16_heap = NULL;
        bfloat16_t *f16_rows[4] = { f16_bf_stack[0], f16_bf_stack[1], f16_bf_stack[2], f16_bf_stack[3] };
        if (is_f16 && K > 2048) {
            f16_heap = (bfloat16_t *)malloc(4u * (size_t)K * sizeof(bfloat16_t));
            if (!f16_heap) goto vis_gemm_fallback;
            for (int ri = 0; ri < 4; ri++) f16_rows[ri] = f16_heap + (size_t)ri * (size_t)K;
        }
        /* Extreme-OOM uncached fallback with hoisted per-row-quad F16 conversion (outside mb loop). */
        int r = r0;
        for (; r + 4 <= r1; r += 4) {
            const bfloat16_t *w0, *w1, *w2, *w3;
            if (is_f16) {
                vis_f16_row_to_bf16((const uint16_t *)(w + (size_t)(r + 0) * rb), f16_rows[0], K);
                vis_f16_row_to_bf16((const uint16_t *)(w + (size_t)(r + 1) * rb), f16_rows[1], K);
                vis_f16_row_to_bf16((const uint16_t *)(w + (size_t)(r + 2) * rb), f16_rows[2], K);
                vis_f16_row_to_bf16((const uint16_t *)(w + (size_t)(r + 3) * rb), f16_rows[3], K);
                w0 = f16_rows[0]; w1 = f16_rows[1]; w2 = f16_rows[2]; w3 = f16_rows[3];
            } else {
                w0 = (const bfloat16_t *)(w + (size_t)(r + 0) * rb);
                w1 = (const bfloat16_t *)(w + (size_t)(r + 1) * rb);
                w2 = (const bfloat16_t *)(w + (size_t)(r + 2) * rb);
                w3 = (const bfloat16_t *)(w + (size_t)(r + 3) * rb);
            }
            const float b0 = bias ? bias[r + 0] : 0.0f, b1 = bias ? bias[r + 1] : 0.0f;
            const float b2 = bias ? bias[r + 2] : 0.0f, b3 = bias ? bias[r + 3] : 0.0f;
            for (int mb = 0; mb < M; mb += mb_step) {
                const int me = (mb + mb_step < M) ? (mb + mb_step) : M;
                for (int m0 = mb; m0 < me; m0 += 16) {
                    const int mc = (me - m0 < 16) ? (me - m0) : 16;
                    const int mpairs = (mc + 1) / 2;
                    const bfloat16_t *xp = (const bfloat16_t *)(c->x_bf_pairs + (size_t)(m0 / 2) * (size_t)nk4 * 8u);
                    float o0[16], o1[16], o2[16], o3[16];
                    if (mc > 8) {
                        vis_bfmmla_4rows_m16(w0, w1, w2, w3, xp, nk4, mpairs, o0, o1, o2, o3);
                    } else {
                        tripi_bfmmla_4rows_m8(w0, w1, w2, w3, xp, nk4, mpairs, o0, o1, o2, o3);
                    }
                    for (int t = 0; t < mc; t++) {
                        float v0 = o0[t] + b0, v1 = o1[t] + b1, v2 = o2[t] + b2, v3 = o3[t] + b3;
                        if (do_out_clamp) {
                            if (v0 < omin) v0 = omin; else if (v0 > omax) v0 = omax;
                            if (v1 < omin) v1 = omin; else if (v1 > omax) v1 = omax;
                            if (v2 < omin) v2 = omin; else if (v2 > omax) v2 = omax;
                            if (v3 < omin) v3 = omin; else if (v3 > omax) v3 = omax;
                        }
                        float *yt = c->y + (size_t)(m0 + t) * N + r;
                        yt[0] = v0; yt[1] = v1; yt[2] = v2; yt[3] = v3;
                    }
                }
            }
        }
        for (; r + 2 <= r1; r += 2) {
            const bfloat16_t *w0, *w1;
            if (is_f16) {
                vis_f16_row_to_bf16((const uint16_t *)(w + (size_t)(r + 0) * rb), f16_rows[0], K);
                vis_f16_row_to_bf16((const uint16_t *)(w + (size_t)(r + 1) * rb), f16_rows[1], K);
                w0 = f16_rows[0]; w1 = f16_rows[1];
            } else {
                w0 = (const bfloat16_t *)(w + (size_t)r * rb);
                w1 = (const bfloat16_t *)(w + (size_t)(r + 1) * rb);
            }
            const float b0 = bias ? bias[r] : 0.0f;
            const float b1 = bias ? bias[r + 1] : 0.0f;
            for (int m0 = 0; m0 < M; m0 += 8) {
                const int mc = (M - m0 < 8) ? (M - m0) : 8;
                const int mpairs = (mc + 1) / 2;
                const bfloat16_t *xp = (const bfloat16_t *)(c->x_bf_pairs + (size_t)(m0 / 2) * (size_t)nk4 * 8u);
                float o0[8], o1[8];
                vis_bfmmla_2rows_m8(w0, w1, xp, nk4, mpairs, o0, o1);
                for (int t = 0; t < mc; t++) {
                    float v0 = o0[t] + b0, v1 = o1[t] + b1;
                    if (do_out_clamp) {
                        if (v0 < omin) v0 = omin; else if (v0 > omax) v0 = omax;
                        if (v1 < omin) v1 = omin; else if (v1 > omax) v1 = omax;
                    }
                    c->y[(size_t)(m0 + t) * N + r]     = v0;
                    c->y[(size_t)(m0 + t) * N + r + 1] = v1;
                }
            }
        }
        for (; r < r1; r++) {
            const uint16_t *wr;
            if (is_f16) {
                vis_f16_row_to_bf16((const uint16_t *)(w + (size_t)r * rb), f16_rows[0], K);
                wr = (const uint16_t *)f16_rows[0];
            } else {
                wr = (const uint16_t *)(w + (size_t)r * rb);
            }
            const float br = bias ? bias[r] : 0.0f;
            for (int m0 = 0; m0 < M; m0 += 8) {
                const int mc = (M - m0 < 8) ? (M - m0) : 8;
                float out8[8];
                tripi_gemm_bf16_m8(wr, c->x + (size_t)m0 * K, K, K, mc, out8);
                for (int t = 0; t < mc; t++) {
                    float v = out8[t] + br;
                    if (do_out_clamp) { if (v < omin) v = omin; else if (v > omax) v = omax; }
                    c->y[(size_t)(m0 + t) * N + r] = v;
                }
            }
        }
        free(f16_heap);
        return;
    }
vis_gemm_fallback: ;
#endif

    float wtmp_stack[8192];
    float *wtmp = wtmp_stack;
    int wtmp_heap = 0;
    if (K > 8192 && fmt != TRIPI_GGML_BF16 && fmt != TRIPI_GGML_F32 &&
        fmt != TRIPI_GGML_Q8_0 && fmt != TRIPI_GGML_Q4_K &&
        fmt != TRIPI_GGML_Q5_K && fmt != TRIPI_GGML_Q6_K) {
        wtmp = (float *)malloc((size_t)K * sizeof(float));
        if (!wtmp) return;
        wtmp_heap = 1;
    }

    for (int m0 = 0; m0 < M; m0 += 8) {
        int mc = (M - m0 < 8) ? (M - m0) : 8;
        const float *xm = c->x + (size_t)m0 * K;
        for (int r = r0; r < r1; r++) {
            float out8[8];
            const uint8_t *wr = w + (size_t)r * rb;
            if (fmt == TRIPI_GGML_BF16) {
                tripi_gemm_bf16_m8((const uint16_t *)wr, xm, K, K, mc, out8);
            } else if (fmt == TRIPI_GGML_F32) {
                tripi_gemm_f32_m8((const float *)wr, xm, K, K, mc, out8);
            } else if (fmt == TRIPI_GGML_F16) {
                tripi_dequant_row(wr, TRIPI_GGML_F16, K, wtmp);
                tripi_gemm_f32_m8(wtmp, xm, K, K, mc, out8);
            } else if (fmt == TRIPI_GGML_Q8_0) {
                tripi_gemm_q8_0_m8(wr, c->xq80 + (size_t)m0 * c->stride_q80, c->stride_q80, nb32, mc, out8);
            } else if (fmt == TRIPI_GGML_Q4_K) {
                tripi_gemm_q4k_m8(wr, c->xq8k + (size_t)m0 * c->stride_q8k, c->stride_q8k, nb256, mc, out8);
            } else if (fmt == TRIPI_GGML_Q5_K) {
                tripi_gemm_q5k_m8(wr, c->xq8k + (size_t)m0 * c->stride_q8k, c->stride_q8k, nb256, mc, out8);
            } else if (fmt == TRIPI_GGML_Q6_K) {
                tripi_gemm_q6k_m8(wr, c->xq8k + (size_t)m0 * c->stride_q8k, c->stride_q8k, nb256, mc, out8);
            } else {
                tripi_dequant_row(wr, fmt, K, wtmp);
                tripi_gemm_f32_m8(wtmp, xm, K, K, mc, out8);
            }
            float br = bias ? bias[r] : 0.0f;
            for (int t = 0; t < mc; t++) {
                float v = out8[t] + br;
                if (do_out_clamp) {
                    if (v < omin) v = omin;
                    else if (v > omax) v = omax;
                }
                c->y[(size_t)(m0 + t) * N + r] = v;
            }
        }
    }
    if (wtmp_heap) free(wtmp);
}

static inline int vis_same_in_clamp(const TriPiVisLinear *a, const TriPiVisLinear *b) {
    if (a->fmt != b->fmt || a->has_clamp != b->has_clamp) return 0;
    if ((a->gpu_n_slice > 0) != (b->gpu_n_slice > 0)) return 0;
    if (!a->has_clamp) return 1;
    return (a->in_min == b->in_min && a->in_max == b->in_max);
}

typedef struct {
    const TriPiVisionCtx *vctx;
    const float          *x;
    float                *clamp_out;
    TriPiQ80Block        *q80_out;
    TriPiQ8KBlock        *q8k_out;
    uint16_t             *gpu_x_bf16;  // optional GPU mode=1 BF16 X-mirror [M, K]
    int8_t               *gpu_x_i8;    // optional GPU mode=2 INT8 X-mirror [M, K]
    float                *gpu_x_sx;    // optional GPU mode=2 per-row scale [M]
    int                   M, K, sq80, sq8k;
    int                   has_clamp;
    float                 in_min, in_max;
} VisPrepQuantCtx;

static void vis_prep_quant_task(int tid, int nt, void *p) {
    VisPrepQuantCtx *c = (VisPrepQuantCtx *)p;
    int m0 = 0, m1 = 0;
    vis_split_range(c->vctx, tid, nt, c->M, 1, &m0, &m1);
    if (m0 >= m1) return;
    const int K = c->K;
    const float32x4_t vlo = vdupq_n_f32(c->in_min);
    const float32x4_t vhi = vdupq_n_f32(c->in_max);

    for (int m = m0; m < m1; m++) {
        const float *src = c->x + (size_t)m * K;
        const float *row = src;
        if (c->has_clamp && c->clamp_out) {
            float *dst = c->clamp_out + (size_t)m * K;
            int k = 0;
            for (; k + 16 <= K; k += 16) {
                vst1q_f32(dst + k + 0,  vminq_f32(vmaxq_f32(vld1q_f32(src + k + 0),  vlo), vhi));
                vst1q_f32(dst + k + 4,  vminq_f32(vmaxq_f32(vld1q_f32(src + k + 4),  vlo), vhi));
                vst1q_f32(dst + k + 8,  vminq_f32(vmaxq_f32(vld1q_f32(src + k + 8),  vlo), vhi));
                vst1q_f32(dst + k + 12, vminq_f32(vmaxq_f32(vld1q_f32(src + k + 12), vlo), vhi));
            }
            for (; k + 4 <= K; k += 4) {
                vst1q_f32(dst + k, vminq_f32(vmaxq_f32(vld1q_f32(src + k), vlo), vhi));
            }
            for (; k < K; k++) {
                float v = src[k];
                if (v < c->in_min) v = c->in_min;
                else if (v > c->in_max) v = c->in_max;
                dst[k] = v;
            }
            row = dst;
        }
        if (c->q80_out) {
            tripi_quant_row_q8_0(row, K, c->q80_out + (size_t)m * c->sq80);
        } else if (c->q8k_out) {
            tripi_quant_row_q8_k(row, K, c->q8k_out + (size_t)m * c->sq8k);
        }
        if (c->gpu_x_bf16) {
            uint16_t *gd = c->gpu_x_bf16 + (size_t)m * K;
            int k = 0;
#ifdef __ARM_FEATURE_BF16_VECTOR_ARITHMETIC
            for (; k + 8 <= K; k += 8) {
                bfloat16x4_t b0 = vcvt_bf16_f32(vld1q_f32(row + k));
                bfloat16x4_t b1 = vcvt_bf16_f32(vld1q_f32(row + k + 4));
                vst1q_bf16((bfloat16_t *)(gd + k), vcombine_bf16(b0, b1));
            }
#endif
            for (; k < K; k++) gd[k] = vis_f32_to_bf16_rne(row[k]);
        } else if (c->gpu_x_i8 && c->gpu_x_sx) {
            float32x4_t vm = vdupq_n_f32(0.0f);
            int k = 0;
            for (; k + 4 <= K; k += 4) vm = vmaxq_f32(vm, vabsq_f32(vld1q_f32(row + k)));
            float amax = vmaxvq_f32(vm);
            for (; k < K; k++) {
                float a = fabsf(row[k]);
                if (a > amax) amax = a;
            }
            float sx = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
            float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
            c->gpu_x_sx[m] = sx;
            int8_t *gd = c->gpu_x_i8 + (size_t)m * K;
            float32x4_t vinv = vdupq_n_f32(inv);
            k = 0;
            for (; k + 16 <= K; k += 16) {
                int32x4_t q0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(row + k + 0),  vinv));
                int32x4_t q1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(row + k + 4),  vinv));
                int32x4_t q2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(row + k + 8),  vinv));
                int32x4_t q3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(row + k + 12), vinv));
                int16x8_t p0 = vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1));
                int16x8_t p1 = vcombine_s16(vqmovn_s32(q2), vqmovn_s32(q3));
                vst1q_s8(gd + k, vcombine_s8(vqmovn_s16(p0), vqmovn_s16(p1)));
            }
            for (; k < K; k++) {
                int qi = (int)lrintf(row[k] * inv);
                gd[k] = (int8_t)(qi > 127 ? 127 : (qi < -127 ? -127 : qi));
            }
        }
    }
}

typedef struct {
    const float *src;
    float       *dst;
    int          M, N_total, col_off, N_slice;
} VisGpuScatterCtx;

static void vis_gpu_scatter_task(int tid, int nt, void *p) {
    VisGpuScatterCtx *c = (VisGpuScatterCtx *)p;
    int m0 = (c->M * tid) / nt;
    int m1 = (c->M * (tid + 1)) / nt;
    const int ns = c->N_slice;
    for (int m = m0; m < m1; m++) {
        const float *src = c->src + (size_t)m * ns;
        float       *dst = c->dst + (size_t)m * c->N_total + c->col_off;
        int i = 0;
        // 64-byte NEON burst loads from PanVK WC (CACHED=0) memory!
        for (; i + 16 <= ns; i += 16) {
            float32x4_t v0 = vld1q_f32(src + i + 0);
            float32x4_t v1 = vld1q_f32(src + i + 4);
            float32x4_t v2 = vld1q_f32(src + i + 8);
            float32x4_t v3 = vld1q_f32(src + i + 12);
            vst1q_f32(dst + i + 0,  v0);
            vst1q_f32(dst + i + 4,  v1);
            vst1q_f32(dst + i + 8,  v2);
            vst1q_f32(dst + i + 12, v3);
        }
        for (; i + 4 <= ns; i += 4) vst1q_f32(dst + i, vld1q_f32(src + i));
        for (; i < ns; i++) dst[i] = src[i];
    }
}

static void vis_linear_ex(
    TriPiVisionCtx *vctx,
    const TriPiVisLinear *lin, const float *x, float *y, int M, int N, int K,
    float *clamp_scratch, uint16_t *bf_pairs_scratch, TriPiQ80Block *q80_buf, TriPiQ8KBlock *q8k_buf,
    int reuse_bf, TriPiVisionGpu *gpu
) {
    if (gpu != NULL && !vis_gpu_is_faulted_ptr(gpu) && lin->gpu_n_slice > 0 && lin->gpu_n_slice < N &&
        vis_gpu_fmt_enabled(lin->fmt) && K <= gpu->max_K && M > gpu->max_tokens) {
        const int step = gpu->max_tokens;
        for (int m0 = 0; m0 < M; m0 += step) {
            int mc = (M - m0 < step) ? (M - m0) : step;
            vis_linear_ex(vctx, lin, x + (size_t)m0 * K, y + (size_t)m0 * N, mc, N, K,
                          clamp_scratch, bf_pairs_scratch, q80_buf, q8k_buf, 0, gpu);
        }
        return;
    }
    const float *x_use = x;
    uint16_t *bf_pairs = NULL;
    int gpu_x_ready = 0;
    const int use_gpu = (gpu != NULL && !vis_gpu_is_faulted_ptr(gpu) && lin->gpu_n_slice > 0 && lin->gpu_n_slice < N &&
                         vis_gpu_fmt_enabled(lin->fmt) && M <= gpu->max_tokens && K <= gpu->max_K);
    /* Only mirror X into GPU buffer when GPU dispatch will actually run (Phase 7 F11) */
    const int can_mirror_x = use_gpu;
#ifdef __ARM_FEATURE_BF16_VECTOR_ARITHMETIC
    if ((lin->fmt == TRIPI_GGML_BF16 || lin->fmt == TRIPI_GGML_F16) && (K % 4) == 0 && bf_pairs_scratch) {
        if (!reuse_bf) {
            // Fuse QAT input clamping + BF16 pair packing + zero-copy GPU X mirror (BF16 or INT8) in ONE pass!
            uint16_t *x_lin = (can_mirror_x && gpu->mode == 1) ? (uint16_t *)gpu->bx.mapped : NULL;
            int8_t   *x_i8  = (can_mirror_x && gpu->mode == 2 && (K % 16) == 0) ? (int8_t *)gpu->bx.mapped : NULL;
            float    *x_sx  = x_i8 ? (float *)gpu->bsx.mapped : NULL;
            VisPackBfCtx pc = { x, bf_pairs_scratch, x_lin, x_i8, x_sx, M, K, lin->has_clamp, lin->in_min, lin->in_max };
            vis_parallel(vctx, vis_pack_bf_task, &pc);
        }
        bf_pairs = bf_pairs_scratch;
        if (can_mirror_x) gpu_x_ready = 1;
    }
#endif
    int sq80 = K / 32, sq8k = K / 256;
    const int want_q80 = (lin->fmt == TRIPI_GGML_Q8_0 && q80_buf && (K % 32) == 0);
    const int want_q8k = ((lin->fmt == TRIPI_GGML_Q4_K || lin->fmt == TRIPI_GGML_Q5_K || lin->fmt == TRIPI_GGML_Q6_K) &&
                          q8k_buf && (K % 256) == 0);
    const int want_clamp = (lin->has_clamp && clamp_scratch != NULL &&
                            (!bf_pairs || (N & 1) != 0));
    const int want_gpu_q = (!bf_pairs && can_mirror_x);
    if (want_clamp || want_q80 || want_q8k || want_gpu_q) {
        if (!reuse_bf) {
            uint16_t *x_lin = (want_gpu_q && gpu->mode == 1) ? (uint16_t *)gpu->bx.mapped : NULL;
            int8_t   *x_i8  = (want_gpu_q && gpu->mode == 2 && (K % 16) == 0) ? (int8_t *)gpu->bx.mapped : NULL;
            float    *x_sx  = x_i8 ? (float *)gpu->bsx.mapped : NULL;
            VisPrepQuantCtx qc = {
                vctx, x, want_clamp ? clamp_scratch : NULL,
                want_q80 ? q80_buf : NULL,
                want_q8k ? q8k_buf : NULL,
                x_lin, x_i8, x_sx,
                M, K, sq80, sq8k,
                lin->has_clamp, lin->in_min, lin->in_max
            };
            vis_parallel(vctx, vis_prep_quant_task, &qc);
        }
        if (want_clamp) x_use = clamp_scratch;
        if (want_gpu_q) gpu_x_ready = 1;
    }

    int N_cpu = N;
    int gpu_launched = 0;
    if (use_gpu && gpu_x_ready && !vis_gpu_is_faulted_ptr(gpu)) {
        const int ng = lin->gpu_n_slice;
        N_cpu = N - ng;
        // Launch Mali-G720 GPU asynchronously on trailing [N_cpu .. N) columns via TriPiVkContext!
        VkPipeline       vk_pipe = (VkPipeline)(uintptr_t)gpu->pipe.handle_pipe;
        VkPipelineLayout vk_pl   = (VkPipelineLayout)(uintptr_t)gpu->pipe.handle_pl;
        VkDescriptorSet  vk_ds   = (VkDescriptorSet)(uintptr_t)gpu->pipe.handle_ds;
        VkCommandBufferBeginInfo bi = {
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
        };
        if (vkResetCommandBuffer(gpu->cb, 0) == VK_SUCCESS &&
            vkBeginCommandBuffer(gpu->cb, &bi) == VK_SUCCESS) {
            vkCmdBindPipeline(gpu->cb, VK_PIPELINE_BIND_POINT_COMPUTE, vk_pipe);
            vkCmdBindDescriptorSets(gpu->cb, VK_PIPELINE_BIND_POINT_COMPUTE, vk_pl, 0, 1, &vk_ds, 0, NULL);
            if (gpu->mode == 2) {
                struct {
                    uint32_t w_off_v4, wb_off, N_slice, K, M, flags;
                    float out_min, out_max;
                } pc = {
                    lin->gpu_w_off,
                    lin->gpu_b_off,
                    (uint32_t)ng,
                    (uint32_t)K,
                    (uint32_t)M,
                    lin->has_clamp ? 1u : 0u,
                    lin->out_min,
                    lin->out_max,
                };
                vkCmdPushConstants(gpu->cb, vk_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            } else {
                struct {
                    uint32_t w_off_v4, b_off_f, N_slice, N_total, col_off, K, M, flags;
                    float out_min, out_max;
                } pc = {
                    lin->gpu_w_off,
                    (lin->gpu_b_off != UINT32_MAX) ? lin->gpu_b_off : 0u,
                    (uint32_t)ng,
                    (uint32_t)ng,   // write compact [M, ng] into gpu->by
                    0u,
                    (uint32_t)K,
                    (uint32_t)M,
                    ((lin->gpu_b_off != UINT32_MAX) ? 1u : 0u) | (lin->has_clamp ? 2u : 0u),
                    lin->out_min,
                    lin->out_max,
                };
                vkCmdPushConstants(gpu->cb, vk_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            }
            vkCmdDispatch(gpu->cb, (uint32_t)((ng + 127) / 128), (uint32_t)((M + 7) / 8), 1u);
            if (vkEndCommandBuffer(gpu->cb) == VK_SUCCESS) {
                TriPiVkError sub_err;
                if (tripi_vk_ctx_submit_async_native(gpu->vk, gpu->cb, gpu->fence,
                                                     VIS_DEV_GPU_VISION_BIT, VIS_FAULT_GPU_VISION_TO,
                                                     &sub_err) == TRIPI_VK_OK) {
                    gpu_launched = 1;
                }
            }
        }
        if (!gpu_launched) {
            /* Command reset/record/submit failed: quarantine GPU context and fall back to full CPU. */
            if (!vis_gpu_is_faulted_ptr(gpu)) {
                vis_mark_gpu_faulted(gpu, "vision GPU command record/submit failed");
            }
            N_cpu = N;
        }
    }

    // Run all 8 Cortex-A720 BFMMLA cores on [0 .. N_cpu) CONCURRENTLY with Mali-G720 GPU!
    const uint16_t *w_bf_packed = NULL;
#ifdef __ARM_FEATURE_BF16_VECTOR_ARITHMETIC
    if (bf_pairs && (lin->fmt == TRIPI_GGML_F16 || lin->fmt == TRIPI_GGML_BF16) && (K % 4) == 0) {
        w_bf_packed = vis_get_packed_bf16_weights(vctx, lin, N_cpu, K);
    }
#endif
    VisGemmCtx gc = { vctx, lin, x_use, bf_pairs, w_bf_packed, y, M, N, N_cpu, K, q80_buf, q8k_buf, sq80, sq8k };
    vis_parallel(vctx, vis_gemm_task, &gc);

    if (gpu_launched) {
        TriPiVkError wait_err;
        TriPiVkStatus wst = tripi_vk_ctx_wait_fence_native(
            gpu->vk, gpu->fence, 5000000000ull, true,
            VIS_DEV_GPU_VISION_BIT, VIS_FAULT_GPU_VISION_TO, &wait_err
        );
        bool gpu_ok = (wst == TRIPI_VK_OK);
        if (gpu_ok) {
            VkResult rvr = vkResetFences(gpu->vkh.dev, 1, &gpu->fence);
            if (rvr != VK_SUCCESS) {
                gpu_ok = false;
                vis_mark_gpu_faulted(gpu, "vision GPU fence reset error");
            }
        }
        if (gpu_ok) {
            VisGpuScatterCtx sc = { (const float *)gpu->by.mapped, y, M, N, N_cpu, lin->gpu_n_slice };
            vis_parallel(vctx, vis_gpu_scatter_task, &sc);
        } else {
            /* GPU fence/reset/timeout failed: quarantine GPU path (latched above) and fall back to full CPU. */
            if (!vis_gpu_is_faulted_ptr(gpu)) {
                vis_mark_gpu_faulted(gpu, (wst == TRIPI_VK_ERR_TIMEOUT) ? "vision GPU fence 5.0s timeout"
                                                                        : "vision GPU fence/reset error");
            }
            const uint16_t *w_bf_fb = NULL;
#ifdef __ARM_FEATURE_BF16_VECTOR_ARITHMETIC
            if (bf_pairs && (lin->fmt == TRIPI_GGML_F16 || lin->fmt == TRIPI_GGML_BF16) && (K % 4) == 0) {
                w_bf_fb = vis_get_packed_bf16_weights(vctx, lin, N, K);
            }
#endif
            VisGemmCtx gc_fb = { vctx, lin, x_use, bf_pairs, w_bf_fb, y, M, N, N, K, q80_buf, q8k_buf, sq80, sq8k };
            vis_parallel(vctx, vis_gemm_task, &gc_fb);
        }
    }
}

static inline void vis_linear(
    TriPiVisionCtx *vctx,
    const TriPiVisLinear *lin, const float *x, float *y, int M, int N, int K,
    float *clamp_scratch, uint16_t *bf_pairs_scratch, TriPiQ80Block *q80_buf, TriPiQ8KBlock *q8k_buf,
    TriPiVisionGpu *gpu
) {
    vis_linear_ex(vctx, lin, x, y, M, N, K, clamp_scratch, bf_pairs_scratch, q80_buf, q8k_buf, 0, gpu);
}

// ============================================================================
// Parallel Elementwise Helpers (NEON Residual Add, Fused QKV Split, KV Pack)
// ============================================================================
typedef struct {
    float       *dst;
    const float *src;
    size_t       n;
} VisAddCtx;

static void vis_add_task(int tid, int nt, void *p) {
    VisAddCtx *c = (VisAddCtx *)p;
    size_t i0 = ((c->n * (size_t)tid) / (size_t)nt) & ~(size_t)3;
    size_t i1 = (tid + 1 == nt) ? c->n : (((c->n * (size_t)(tid + 1)) / (size_t)nt) & ~(size_t)3);
    size_t i = i0;
    for (; i + 16 <= i1; i += 16) {
        vst1q_f32(c->dst + i + 0,  vaddq_f32(vld1q_f32(c->dst + i + 0),  vld1q_f32(c->src + i + 0)));
        vst1q_f32(c->dst + i + 4,  vaddq_f32(vld1q_f32(c->dst + i + 4),  vld1q_f32(c->src + i + 4)));
        vst1q_f32(c->dst + i + 8,  vaddq_f32(vld1q_f32(c->dst + i + 8),  vld1q_f32(c->src + i + 8)));
        vst1q_f32(c->dst + i + 12, vaddq_f32(vld1q_f32(c->dst + i + 12), vld1q_f32(c->src + i + 12)));
    }
    for (; i + 4 <= i1; i += 4) {
        vst1q_f32(c->dst + i, vaddq_f32(vld1q_f32(c->dst + i), vld1q_f32(c->src + i)));
    }
    for (; i < i1; i++) c->dst[i] += c->src[i];
}

static inline void vis_add_inplace(TriPiVisionCtx *vctx, float *dst, const float *src, size_t n) {
    VisAddCtx ac = { dst, src, n };
    vis_parallel(vctx, vis_add_task, &ac);
}

typedef struct {
    const float *qkv;
    float       *q, *k, *v;
    int          n_pos, H, kv_dim;
} VisQkvSplitCtx;

static void vis_qkv_split_task(int tid, int nt, void *p) {
    VisQkvSplitCtx *c = (VisQkvSplitCtx *)p;
    int p0 = (c->n_pos * tid) / nt;
    int p1 = (c->n_pos * (tid + 1)) / nt;
    const int qkv_stride = c->H + 2 * c->kv_dim;
    const size_t hb  = (size_t)c->H * sizeof(float);
    const size_t kvb = (size_t)c->kv_dim * sizeof(float);
    for (int pos = p0; pos < p1; pos++) {
        const float *src = c->qkv + (size_t)pos * qkv_stride;
        memcpy(c->q + (size_t)pos * c->H,      src,                     hb);
        memcpy(c->k + (size_t)pos * c->kv_dim, src + c->H,              kvb);
        memcpy(c->v + (size_t)pos * c->kv_dim, src + c->H + c->kv_dim,  kvb);
    }
}

// ============================================================================
// Bidirectional Multi-Head Attention (Balanced (head, q-block) + Reg-Tiled P@V)
// ============================================================================
typedef struct {
    const TriPiVisionCtx *vctx;
    const float *Q, *K, *V;
    float       *O;
    float       *kh_all, *vh_all;  // [n_kv_heads * n_pos * dh] pre-packed contiguous per KV head
    float       *scores_all;       // [VIS_MAX_THREADS * 4 * (n_pos + 8)]
    int          n_pos, n_heads, n_kv_heads, d_head, H, kv_dim, q_blk, n_qblks;
    float        kq_scale;
    const int   *win_lo;           // Optional per-query inclusive window start (NULL = global [0..n_pos))
    const int   *win_hi;           // Optional per-query exclusive window end
} VisAttnCtx;

static void vis_kv_pack_task(int tid, int nt, void *p) {
    VisAttnCtx *c = (VisAttnCtx *)p;
    const int n_pos = c->n_pos, nkv = (c->n_kv_heads > 0 ? c->n_kv_heads : c->n_heads);
    const int dh = c->d_head, kv_dim = (c->kv_dim > 0 ? c->kv_dim : c->H);
    for (int h = tid; h < nkv; h += nt) {
        float *kh = c->kh_all + (size_t)h * n_pos * dh;
        float *vh = c->vh_all + (size_t)h * n_pos * dh;
        for (int j = 0; j < n_pos; j++) {
            memcpy(kh + (size_t)j * dh, c->K + (size_t)j * kv_dim + (size_t)h * dh, (size_t)dh * sizeof(float));
            memcpy(vh + (size_t)j * dh, c->V + (size_t)j * kv_dim + (size_t)h * dh, (size_t)dh * sizeof(float));
        }
    }
}

static void vis_attn_task(int tid, int nt, void *p) {
    VisAttnCtx *c = (VisAttnCtx *)p;
    const int n_pos = c->n_pos, nh = c->n_heads, dh = c->d_head, H = c->H;
    const int nkv = (c->n_kv_heads > 0 && c->n_kv_heads <= nh) ? c->n_kv_heads : nh;
    const int n_rep = (nh / nkv > 0) ? (nh / nkv) : 1;
    const int qb = c->q_blk, nqb = c->n_qblks;
    const int total_tasks = nh * nqb;
    int t0, t1;
    vis_split_range(c->vctx, tid, nt, total_tasks, 1, &t0, &t1);
    if (t0 >= t1) return;

    const float sc = c->kq_scale;
    const float32x4_t vsc = vdupq_n_f32(sc);
    const size_t sc_stride = (size_t)(n_pos + 8);
    float *scores0 = c->scores_all + (size_t)tid * 4 * sc_stride;
    float *scores1 = scores0 + sc_stride;
    float *scores2 = scores1 + sc_stride;
    float *scores3 = scores2 + sc_stride;

    for (int task = t0; task < t1; task++) {
        const int h = task / nqb;
        const int kh_idx = h / n_rep;
        const int qi0 = (task % nqb) * qb;
        const int qi1 = (qi0 + qb < n_pos) ? (qi0 + qb) : n_pos;
        const float *kh = c->kh_all + (size_t)kh_idx * n_pos * dh;
        const float *vh = c->vh_all + (size_t)kh_idx * n_pos * dh;

        int i = qi0;
        // 4-Query / 2-Query NEON Register-Tiled ViT Attention (halves K and V memory traffic!)
        while (i < qi1) {
            const int w0 = c->win_lo ? c->win_lo[i] : 0;
            const int w1 = c->win_hi ? c->win_hi[i] : n_pos;
            const int wlen = w1 - w0;
            const float *kh_w = kh + (size_t)w0 * dh;
            const float *vh_w = vh + (size_t)w0 * dh;
            const int can_quad = (i + 3 < qi1) &&
                                 (!c->win_lo || (c->win_lo[i + 1] == w0 && c->win_hi[i + 1] == w1 &&
                                                 c->win_lo[i + 2] == w0 && c->win_hi[i + 2] == w1 &&
                                                 c->win_lo[i + 3] == w0 && c->win_hi[i + 3] == w1));
            const int can_pair = !can_quad && (i + 1 < qi1) &&
                                 (!c->win_lo || (c->win_lo[i + 1] == w0 && c->win_hi[i + 1] == w1));
            if (can_quad) {
                const float *q0 = c->Q + (size_t)(i + 0) * H + (size_t)h * dh;
                const float *q1 = c->Q + (size_t)(i + 1) * H + (size_t)h * dh;
                const float *q2 = c->Q + (size_t)(i + 2) * H + (size_t)h * dh;
                const float *q3 = c->Q + (size_t)(i + 3) * H + (size_t)h * dh;
                float mx0 = -1e30f, mx1 = -1e30f, mx2 = -1e30f, mx3 = -1e30f;
                int j = 0;
                for (; j + 2 <= wlen; j += 2) {
                    const float *k0 = kh_w + (size_t)(j + 0) * dh;
                    const float *k1 = kh_w + (size_t)(j + 1) * dh;
                    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
                    float32x4_t b0 = vdupq_n_f32(0.0f), b1 = vdupq_n_f32(0.0f);
                    float32x4_t c0 = vdupq_n_f32(0.0f), c1 = vdupq_n_f32(0.0f);
                    float32x4_t d0 = vdupq_n_f32(0.0f), d1 = vdupq_n_f32(0.0f);
                    int d = 0;
                    for (; d + 4 <= dh; d += 4) {
                        float32x4_t vk0 = vld1q_f32(k0 + d);
                        float32x4_t vk1 = vld1q_f32(k1 + d);
                        float32x4_t vq0 = vld1q_f32(q0 + d);
                        float32x4_t vq1 = vld1q_f32(q1 + d);
                        float32x4_t vq2 = vld1q_f32(q2 + d);
                        float32x4_t vq3 = vld1q_f32(q3 + d);
                        a0 = vfmaq_f32(a0, vk0, vq0); a1 = vfmaq_f32(a1, vk1, vq0);
                        b0 = vfmaq_f32(b0, vk0, vq1); b1 = vfmaq_f32(b1, vk1, vq1);
                        c0 = vfmaq_f32(c0, vk0, vq2); c1 = vfmaq_f32(c1, vk1, vq2);
                        d0 = vfmaq_f32(d0, vk0, vq3); d1 = vfmaq_f32(d1, vk1, vq3);
                    }
                    float s00 = vaddvq_f32(a0), s01 = vaddvq_f32(a1);
                    float s10 = vaddvq_f32(b0), s11 = vaddvq_f32(b1);
                    float s20 = vaddvq_f32(c0), s21 = vaddvq_f32(c1);
                    float s30 = vaddvq_f32(d0), s31 = vaddvq_f32(d1);
                    for (; d < dh; d++) {
                        float fk0 = k0[d], fk1 = k1[d];
                        s00 += fk0 * q0[d]; s01 += fk1 * q0[d];
                        s10 += fk0 * q1[d]; s11 += fk1 * q1[d];
                        s20 += fk0 * q2[d]; s21 += fk1 * q2[d];
                        s30 += fk0 * q3[d]; s31 += fk1 * q3[d];
                    }
                    s00 *= sc; s01 *= sc; s10 *= sc; s11 *= sc;
                    s20 *= sc; s21 *= sc; s30 *= sc; s31 *= sc;
                    scores0[j + 0] = s00; scores0[j + 1] = s01;
                    scores1[j + 0] = s10; scores1[j + 1] = s11;
                    scores2[j + 0] = s20; scores2[j + 1] = s21;
                    scores3[j + 0] = s30; scores3[j + 1] = s31;
                    if (s00 > mx0) mx0 = s00;
                    if (s01 > mx0) mx0 = s01;
                    if (s10 > mx1) mx1 = s10;
                    if (s11 > mx1) mx1 = s11;
                    if (s20 > mx2) mx2 = s20;
                    if (s21 > mx2) mx2 = s21;
                    if (s30 > mx3) mx3 = s30;
                    if (s31 > mx3) mx3 = s31;
                }
                for (; j < wlen; j++) {
                    const float *kj = kh_w + (size_t)j * dh;
                    float s0 = tripi_dot_f32_1row(q0, kj, dh) * sc;
                    float s1 = tripi_dot_f32_1row(q1, kj, dh) * sc;
                    float s2 = tripi_dot_f32_1row(q2, kj, dh) * sc;
                    float s3 = tripi_dot_f32_1row(q3, kj, dh) * sc;
                    scores0[j] = s0; scores1[j] = s1; scores2[j] = s2; scores3[j] = s3;
                    if (s0 > mx0) mx0 = s0;
                    if (s1 > mx1) mx1 = s1;
                    if (s2 > mx2) mx2 = s2;
                    if (s3 > mx3) mx3 = s3;
                }

                float32x4_t vmx0 = vdupq_n_f32(mx0), vsum0 = vdupq_n_f32(0.0f);
                float32x4_t vmx1 = vdupq_n_f32(mx1), vsum1 = vdupq_n_f32(0.0f);
                float32x4_t vmx2 = vdupq_n_f32(mx2), vsum2 = vdupq_n_f32(0.0f);
                float32x4_t vmx3 = vdupq_n_f32(mx3), vsum3 = vdupq_n_f32(0.0f);
                j = 0;
                for (; j + 4 <= wlen; j += 4) {
                    float32x4_t e0 = vis_fast_exp_f32x4(vsubq_f32(vld1q_f32(scores0 + j), vmx0));
                    float32x4_t e1 = vis_fast_exp_f32x4(vsubq_f32(vld1q_f32(scores1 + j), vmx1));
                    float32x4_t e2 = vis_fast_exp_f32x4(vsubq_f32(vld1q_f32(scores2 + j), vmx2));
                    float32x4_t e3 = vis_fast_exp_f32x4(vsubq_f32(vld1q_f32(scores3 + j), vmx3));
                    vst1q_f32(scores0 + j, e0); vsum0 = vaddq_f32(vsum0, e0);
                    vst1q_f32(scores1 + j, e1); vsum1 = vaddq_f32(vsum1, e1);
                    vst1q_f32(scores2 + j, e2); vsum2 = vaddq_f32(vsum2, e2);
                    vst1q_f32(scores3 + j, e3); vsum3 = vaddq_f32(vsum3, e3);
                }
                float sum0 = vaddvq_f32(vsum0), sum1 = vaddvq_f32(vsum1);
                float sum2 = vaddvq_f32(vsum2), sum3 = vaddvq_f32(vsum3);
                for (; j < wlen; j++) {
                    float e0 = expf(scores0[j] - mx0); scores0[j] = e0; sum0 += e0;
                    float e1 = expf(scores1[j] - mx1); scores1[j] = e1; sum1 += e1;
                    float e2 = expf(scores2[j] - mx2); scores2[j] = e2; sum2 += e2;
                    float e3 = expf(scores3[j] - mx3); scores3[j] = e3; sum3 += e3;
                }
                const float inv0 = 1.0f / sum0, inv1 = 1.0f / sum1;
                const float inv2 = 1.0f / sum2, inv3 = 1.0f / sum3;
                const float32x4_t vinv0 = vdupq_n_f32(inv0), vinv1 = vdupq_n_f32(inv1);
                const float32x4_t vinv2 = vdupq_n_f32(inv2), vinv3 = vdupq_n_f32(inv3);
                j = 0;
                for (; j + 4 <= wlen; j += 4) {
                    vst1q_f32(scores0 + j, vmulq_f32(vld1q_f32(scores0 + j), vinv0));
                    vst1q_f32(scores1 + j, vmulq_f32(vld1q_f32(scores1 + j), vinv1));
                    vst1q_f32(scores2 + j, vmulq_f32(vld1q_f32(scores2 + j), vinv2));
                    vst1q_f32(scores3 + j, vmulq_f32(vld1q_f32(scores3 + j), vinv3));
                }
                for (; j < wlen; j++) {
                    scores0[j] *= inv0; scores1[j] *= inv1;
                    scores2[j] *= inv2; scores3[j] *= inv3;
                }

                // 4-Query Register-Tiled P @ V: 16 floats x 4 queries = 16 NEON acc + 4 V + 4 w = 24/32 regs!
                float *o0 = c->O + (size_t)(i + 0) * H + (size_t)h * dh;
                float *o1 = c->O + (size_t)(i + 1) * H + (size_t)h * dh;
                float *o2 = c->O + (size_t)(i + 2) * H + (size_t)h * dh;
                float *o3 = c->O + (size_t)(i + 3) * H + (size_t)h * dh;
                int d = 0;
                for (; d + 16 <= dh; d += 16) {
                    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f), a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
                    float32x4_t b0 = vdupq_n_f32(0.0f), b1 = vdupq_n_f32(0.0f), b2 = vdupq_n_f32(0.0f), b3 = vdupq_n_f32(0.0f);
                    float32x4_t c0 = vdupq_n_f32(0.0f), c1 = vdupq_n_f32(0.0f), c2 = vdupq_n_f32(0.0f), c3 = vdupq_n_f32(0.0f);
                    float32x4_t d0 = vdupq_n_f32(0.0f), d1 = vdupq_n_f32(0.0f), d2 = vdupq_n_f32(0.0f), d3 = vdupq_n_f32(0.0f);
                    for (int jj = 0; jj < wlen; jj++) {
                        const float *vj = vh_w + (size_t)jj * dh + d;
                        float32x4_t x0 = vld1q_f32(vj + 0),  x1 = vld1q_f32(vj + 4);
                        float32x4_t x2 = vld1q_f32(vj + 8),  x3 = vld1q_f32(vj + 12);
                        float32x4_t w0v = vdupq_n_f32(scores0[jj]);
                        float32x4_t w1v = vdupq_n_f32(scores1[jj]);
                        float32x4_t w2v = vdupq_n_f32(scores2[jj]);
                        float32x4_t w3v = vdupq_n_f32(scores3[jj]);
                        a0 = vfmaq_f32(a0, x0, w0v); a1 = vfmaq_f32(a1, x1, w0v); a2 = vfmaq_f32(a2, x2, w0v); a3 = vfmaq_f32(a3, x3, w0v);
                        b0 = vfmaq_f32(b0, x0, w1v); b1 = vfmaq_f32(b1, x1, w1v); b2 = vfmaq_f32(b2, x2, w1v); b3 = vfmaq_f32(b3, x3, w1v);
                        c0 = vfmaq_f32(c0, x0, w2v); c1 = vfmaq_f32(c1, x1, w2v); c2 = vfmaq_f32(c2, x2, w2v); c3 = vfmaq_f32(c3, x3, w2v);
                        d0 = vfmaq_f32(d0, x0, w3v); d1 = vfmaq_f32(d1, x1, w3v); d2 = vfmaq_f32(d2, x2, w3v); d3 = vfmaq_f32(d3, x3, w3v);
                    }
                    vst1q_f32(o0 + d + 0, a0); vst1q_f32(o0 + d + 4, a1); vst1q_f32(o0 + d + 8, a2); vst1q_f32(o0 + d + 12, a3);
                    vst1q_f32(o1 + d + 0, b0); vst1q_f32(o1 + d + 4, b1); vst1q_f32(o1 + d + 8, b2); vst1q_f32(o1 + d + 12, b3);
                    vst1q_f32(o2 + d + 0, c0); vst1q_f32(o2 + d + 4, c1); vst1q_f32(o2 + d + 8, c2); vst1q_f32(o2 + d + 12, c3);
                    vst1q_f32(o3 + d + 0, d0); vst1q_f32(o3 + d + 4, d1); vst1q_f32(o3 + d + 8, d2); vst1q_f32(o3 + d + 12, d3);
                }
                for (; d + 8 <= dh; d += 8) {
                    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
                    float32x4_t b0 = vdupq_n_f32(0.0f), b1 = vdupq_n_f32(0.0f);
                    float32x4_t c0 = vdupq_n_f32(0.0f), c1 = vdupq_n_f32(0.0f);
                    float32x4_t d0 = vdupq_n_f32(0.0f), d1 = vdupq_n_f32(0.0f);
                    for (int jj = 0; jj < wlen; jj++) {
                        const float *vj = vh_w + (size_t)jj * dh + d;
                        float32x4_t x0 = vld1q_f32(vj + 0), x1 = vld1q_f32(vj + 4);
                        float32x4_t w0v = vdupq_n_f32(scores0[jj]), w1v = vdupq_n_f32(scores1[jj]);
                        float32x4_t w2v = vdupq_n_f32(scores2[jj]), w3v = vdupq_n_f32(scores3[jj]);
                        a0 = vfmaq_f32(a0, x0, w0v); a1 = vfmaq_f32(a1, x1, w0v);
                        b0 = vfmaq_f32(b0, x0, w1v); b1 = vfmaq_f32(b1, x1, w1v);
                        c0 = vfmaq_f32(c0, x0, w2v); c1 = vfmaq_f32(c1, x1, w2v);
                        d0 = vfmaq_f32(d0, x0, w3v); d1 = vfmaq_f32(d1, x1, w3v);
                    }
                    vst1q_f32(o0 + d + 0, a0); vst1q_f32(o0 + d + 4, a1);
                    vst1q_f32(o1 + d + 0, b0); vst1q_f32(o1 + d + 4, b1);
                    vst1q_f32(o2 + d + 0, c0); vst1q_f32(o2 + d + 4, c1);
                    vst1q_f32(o3 + d + 0, d0); vst1q_f32(o3 + d + 4, d1);
                }
                for (; d < dh; d++) {
                    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
                    for (int jj = 0; jj < wlen; jj++) {
                        float vv = vh_w[(size_t)jj * dh + d];
                        acc0 += scores0[jj] * vv; acc1 += scores1[jj] * vv;
                        acc2 += scores2[jj] * vv; acc3 += scores3[jj] * vv;
                    }
                    o0[d] = acc0; o1[d] = acc1; o2[d] = acc2; o3[d] = acc3;
                }
                i += 4;
            } else if (can_pair) {
                const float *qa = c->Q + (size_t)(i + 0) * H + (size_t)h * dh;
                const float *qb_p = c->Q + (size_t)(i + 1) * H + (size_t)h * dh;
                float mx0 = -1e30f, mx1 = -1e30f;
                int j = 0;
                for (; j + 2 <= wlen; j += 2) {
                    const float *k0 = kh_w + (size_t)(j + 0) * dh;
                    const float *k1 = kh_w + (size_t)(j + 1) * dh;
                    float32x4_t a00 = vdupq_n_f32(0.0f), a01 = vdupq_n_f32(0.0f);
                    float32x4_t a10 = vdupq_n_f32(0.0f), a11 = vdupq_n_f32(0.0f);
                    float32x4_t b00 = vdupq_n_f32(0.0f), b01 = vdupq_n_f32(0.0f);
                    float32x4_t b10 = vdupq_n_f32(0.0f), b11 = vdupq_n_f32(0.0f);
                    int d = 0;
                    for (; d + 8 <= dh; d += 8) {
                        float32x4_t vk00 = vld1q_f32(k0 + d), vk01 = vld1q_f32(k0 + d + 4);
                        float32x4_t vk10 = vld1q_f32(k1 + d), vk11 = vld1q_f32(k1 + d + 4);
                        float32x4_t vqa0 = vld1q_f32(qa + d), vqa1 = vld1q_f32(qa + d + 4);
                        float32x4_t vqb0 = vld1q_f32(qb_p + d), vqb1 = vld1q_f32(qb_p + d + 4);
                        a00 = vfmaq_f32(a00, vk00, vqa0); a01 = vfmaq_f32(a01, vk01, vqa1);
                        a10 = vfmaq_f32(a10, vk10, vqa0); a11 = vfmaq_f32(a11, vk11, vqa1);
                        b00 = vfmaq_f32(b00, vk00, vqb0); b01 = vfmaq_f32(b01, vk01, vqb1);
                        b10 = vfmaq_f32(b10, vk10, vqb0); b11 = vfmaq_f32(b11, vk11, vqb1);
                    }
                    float s00 = vaddvq_f32(vaddq_f32(a00, a01));
                    float s01 = vaddvq_f32(vaddq_f32(a10, a11));
                    float s10 = vaddvq_f32(vaddq_f32(b00, b01));
                    float s11 = vaddvq_f32(vaddq_f32(b10, b11));
                    for (; d < dh; d++) {
                        s00 += k0[d] * qa[d]; s01 += k1[d] * qa[d];
                        s10 += k0[d] * qb_p[d]; s11 += k1[d] * qb_p[d];
                    }
                    s00 *= sc; s01 *= sc; s10 *= sc; s11 *= sc;
                    scores0[j + 0] = s00; scores0[j + 1] = s01;
                    scores1[j + 0] = s10; scores1[j + 1] = s11;
                    if (s00 > mx0) mx0 = s00;
                    if (s01 > mx0) mx0 = s01;
                    if (s10 > mx1) mx1 = s10;
                    if (s11 > mx1) mx1 = s11;
                }
                for (; j < wlen; j++) {
                    const float *kj = kh_w + (size_t)j * dh;
                    float s0 = tripi_dot_f32_1row(qa, kj, dh) * sc;
                    float s1 = tripi_dot_f32_1row(qb_p, kj, dh) * sc;
                    scores0[j] = s0; scores1[j] = s1;
                    if (s0 > mx0) mx0 = s0;
                    if (s1 > mx1) mx1 = s1;
                }
                // Independent vectorized softmax for query i and i+1
                float32x4_t vmx0 = vdupq_n_f32(mx0), vsum0 = vdupq_n_f32(0.0f);
                float32x4_t vmx1 = vdupq_n_f32(mx1), vsum1 = vdupq_n_f32(0.0f);
                j = 0;
                for (; j + 4 <= wlen; j += 4) {
                    float32x4_t e0 = vis_fast_exp_f32x4(vsubq_f32(vld1q_f32(scores0 + j), vmx0));
                    float32x4_t e1 = vis_fast_exp_f32x4(vsubq_f32(vld1q_f32(scores1 + j), vmx1));
                    vst1q_f32(scores0 + j, e0); vsum0 = vaddq_f32(vsum0, e0);
                    vst1q_f32(scores1 + j, e1); vsum1 = vaddq_f32(vsum1, e1);
                }
                float sum0 = vaddvq_f32(vsum0), sum1 = vaddvq_f32(vsum1);
                for (; j < wlen; j++) {
                    float e0 = expf(scores0[j] - mx0); scores0[j] = e0; sum0 += e0;
                    float e1 = expf(scores1[j] - mx1); scores1[j] = e1; sum1 += e1;
                }
                const float inv0 = 1.0f / sum0, inv1 = 1.0f / sum1;
                const float32x4_t vinv0 = vdupq_n_f32(inv0), vinv1 = vdupq_n_f32(inv1);
                j = 0;
                for (; j + 4 <= wlen; j += 4) {
                    vst1q_f32(scores0 + j, vmulq_f32(vld1q_f32(scores0 + j), vinv0));
                    vst1q_f32(scores1 + j, vmulq_f32(vld1q_f32(scores1 + j), vinv1));
                }
                for (; j < wlen; j++) { scores0[j] *= inv0; scores1[j] *= inv1; }

                // 2-Query Register-Tiled P @ V: 16 floats x 2 queries = 8 NEON acc regs, loading each V ONCE!
                float *oa = c->O + (size_t)(i + 0) * H + (size_t)h * dh;
                float *ob = c->O + (size_t)(i + 1) * H + (size_t)h * dh;
                int d = 0;
                for (; d + 16 <= dh; d += 16) {
                    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f), a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
                    float32x4_t b0 = vdupq_n_f32(0.0f), b1 = vdupq_n_f32(0.0f), b2 = vdupq_n_f32(0.0f), b3 = vdupq_n_f32(0.0f);
                    int jj = 0;
                    for (; jj + 2 <= wlen; jj += 2) {
                        const float *v0 = vh_w + (size_t)(jj + 0) * dh + d;
                        const float *v1 = vh_w + (size_t)(jj + 1) * dh + d;
                        float32x4_t wa0 = vdupq_n_f32(scores0[jj + 0]), wb0 = vdupq_n_f32(scores1[jj + 0]);
                        float32x4_t wa1 = vdupq_n_f32(scores0[jj + 1]), wb1 = vdupq_n_f32(scores1[jj + 1]);
                        float32x4_t x0 = vld1q_f32(v0 + 0), x1 = vld1q_f32(v0 + 4), x2 = vld1q_f32(v0 + 8), x3 = vld1q_f32(v0 + 12);
                        a0 = vfmaq_f32(a0, x0, wa0); a1 = vfmaq_f32(a1, x1, wa0); a2 = vfmaq_f32(a2, x2, wa0); a3 = vfmaq_f32(a3, x3, wa0);
                        b0 = vfmaq_f32(b0, x0, wb0); b1 = vfmaq_f32(b1, x1, wb0); b2 = vfmaq_f32(b2, x2, wb0); b3 = vfmaq_f32(b3, x3, wb0);
                        float32x4_t y0 = vld1q_f32(v1 + 0), y1 = vld1q_f32(v1 + 4), y2 = vld1q_f32(v1 + 8), y3 = vld1q_f32(v1 + 12);
                        a0 = vfmaq_f32(a0, y0, wa1); a1 = vfmaq_f32(a1, y1, wa1); a2 = vfmaq_f32(a2, y2, wa1); a3 = vfmaq_f32(a3, y3, wa1);
                        b0 = vfmaq_f32(b0, y0, wb1); b1 = vfmaq_f32(b1, y1, wb1); b2 = vfmaq_f32(b2, y2, wb1); b3 = vfmaq_f32(b3, y3, wb1);
                    }
                    for (; jj < wlen; jj++) {
                        const float *vj = vh_w + (size_t)jj * dh + d;
                        float32x4_t wa = vdupq_n_f32(scores0[jj]), wb = vdupq_n_f32(scores1[jj]);
                        float32x4_t x0 = vld1q_f32(vj + 0), x1 = vld1q_f32(vj + 4), x2 = vld1q_f32(vj + 8), x3 = vld1q_f32(vj + 12);
                        a0 = vfmaq_f32(a0, x0, wa); a1 = vfmaq_f32(a1, x1, wa); a2 = vfmaq_f32(a2, x2, wa); a3 = vfmaq_f32(a3, x3, wa);
                        b0 = vfmaq_f32(b0, x0, wb); b1 = vfmaq_f32(b1, x1, wb); b2 = vfmaq_f32(b2, x2, wb); b3 = vfmaq_f32(b3, x3, wb);
                    }
                    vst1q_f32(oa + d + 0, a0); vst1q_f32(oa + d + 4, a1); vst1q_f32(oa + d + 8, a2); vst1q_f32(oa + d + 12, a3);
                    vst1q_f32(ob + d + 0, b0); vst1q_f32(ob + d + 4, b1); vst1q_f32(ob + d + 8, b2); vst1q_f32(ob + d + 12, b3);
                }
                for (; d + 8 <= dh; d += 8) {
                    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
                    float32x4_t b0 = vdupq_n_f32(0.0f), b1 = vdupq_n_f32(0.0f);
                    for (int jj = 0; jj < wlen; jj++) {
                        const float *vj = vh_w + (size_t)jj * dh + d;
                        float32x4_t wa = vdupq_n_f32(scores0[jj]), wb = vdupq_n_f32(scores1[jj]);
                        float32x4_t x0 = vld1q_f32(vj + 0), x1 = vld1q_f32(vj + 4);
                        a0 = vfmaq_f32(a0, x0, wa); a1 = vfmaq_f32(a1, x1, wa);
                        b0 = vfmaq_f32(b0, x0, wb); b1 = vfmaq_f32(b1, x1, wb);
                    }
                    vst1q_f32(oa + d + 0, a0); vst1q_f32(oa + d + 4, a1);
                    vst1q_f32(ob + d + 0, b0); vst1q_f32(ob + d + 4, b1);
                }
                for (; d < dh; d++) {
                    float acc0 = 0.0f, acc1 = 0.0f;
                    for (int jj = 0; jj < wlen; jj++) {
                        float vv = vh_w[(size_t)jj * dh + d];
                        acc0 += scores0[jj] * vv; acc1 += scores1[jj] * vv;
                    }
                    oa[d] = acc0; ob[d] = acc1;
                }
                i += 2;
            } else {
                float *scores = scores0;
                const float *qi = c->Q + (size_t)i * H + (size_t)h * dh;
                float mx = -1e30f;
                int j = 0;
                for (; j + 4 <= wlen; j += 4) {
                    float s4[4];
                    tripi_dot_f32_4rows(kh_w + (size_t)(j + 0) * dh, kh_w + (size_t)(j + 1) * dh,
                                        kh_w + (size_t)(j + 2) * dh, kh_w + (size_t)(j + 3) * dh, qi, dh, s4);
                    float32x4_t vs = vmulq_f32(vld1q_f32(s4), vsc);
                    vst1q_f32(scores + j, vs);
                    float m4 = vmaxvq_f32(vs);
                    if (m4 > mx) mx = m4;
                }
                for (; j < wlen; j++) {
                    float s = tripi_dot_f32_1row(qi, kh_w + (size_t)j * dh, dh) * sc;
                    scores[j] = s;
                    if (s > mx) mx = s;
                }
                float32x4_t vmx = vdupq_n_f32(mx), vsum = vdupq_n_f32(0.0f);
                j = 0;
                for (; j + 4 <= wlen; j += 4) {
                    float32x4_t e = vis_fast_exp_f32x4(vsubq_f32(vld1q_f32(scores + j), vmx));
                    vst1q_f32(scores + j, e);
                    vsum = vaddq_f32(vsum, e);
                }
                float sum = vaddvq_f32(vsum);
                for (; j < wlen; j++) { float e = expf(scores[j] - mx); scores[j] = e; sum += e; }
                const float inv = 1.0f / sum;
                const float32x4_t vinv = vdupq_n_f32(inv);
                j = 0;
                for (; j + 4 <= wlen; j += 4) {
                    vst1q_f32(scores + j, vmulq_f32(vld1q_f32(scores + j), vinv));
                }
                for (; j < wlen; j++) scores[j] *= inv;

                // Register-tiled P @ V: hold 32 floats (8 x f32x4) in NEON regs across all j!
                float *oi = c->O + (size_t)i * H + (size_t)h * dh;
                int d = 0;
                for (; d + 32 <= dh; d += 32) {
                    float32x4_t o0 = vdupq_n_f32(0.0f), o1 = vdupq_n_f32(0.0f);
                    float32x4_t o2 = vdupq_n_f32(0.0f), o3 = vdupq_n_f32(0.0f);
                    float32x4_t o4 = vdupq_n_f32(0.0f), o5 = vdupq_n_f32(0.0f);
                    float32x4_t o6 = vdupq_n_f32(0.0f), o7 = vdupq_n_f32(0.0f);
                    int jj = 0;
                    for (; jj + 4 <= wlen; jj += 4) {
                        const float *v0 = vh_w + (size_t)(jj + 0) * dh + d;
                        const float *v1 = vh_w + (size_t)(jj + 1) * dh + d;
                        const float *v2 = vh_w + (size_t)(jj + 2) * dh + d;
                        const float *v3 = vh_w + (size_t)(jj + 3) * dh + d;
                        float32x4_t w0v = vdupq_n_f32(scores[jj + 0]);
                        float32x4_t w1v = vdupq_n_f32(scores[jj + 1]);
                        float32x4_t w2v = vdupq_n_f32(scores[jj + 2]);
                        float32x4_t w3v = vdupq_n_f32(scores[jj + 3]);
                        o0 = vfmaq_f32(o0, vld1q_f32(v0 + 0),  w0v); o1 = vfmaq_f32(o1, vld1q_f32(v0 + 4),  w0v);
                        o2 = vfmaq_f32(o2, vld1q_f32(v0 + 8),  w0v); o3 = vfmaq_f32(o3, vld1q_f32(v0 + 12), w0v);
                        o4 = vfmaq_f32(o4, vld1q_f32(v0 + 16), w0v); o5 = vfmaq_f32(o5, vld1q_f32(v0 + 20), w0v);
                        o6 = vfmaq_f32(o6, vld1q_f32(v0 + 24), w0v); o7 = vfmaq_f32(o7, vld1q_f32(v0 + 28), w0v);

                        o0 = vfmaq_f32(o0, vld1q_f32(v1 + 0),  w1v); o1 = vfmaq_f32(o1, vld1q_f32(v1 + 4),  w1v);
                        o2 = vfmaq_f32(o2, vld1q_f32(v1 + 8),  w1v); o3 = vfmaq_f32(o3, vld1q_f32(v1 + 12), w1v);
                        o4 = vfmaq_f32(o4, vld1q_f32(v1 + 16), w1v); o5 = vfmaq_f32(o5, vld1q_f32(v1 + 20), w1v);
                        o6 = vfmaq_f32(o6, vld1q_f32(v1 + 24), w1v); o7 = vfmaq_f32(o7, vld1q_f32(v1 + 28), w1v);

                        o0 = vfmaq_f32(o0, vld1q_f32(v2 + 0),  w2v); o1 = vfmaq_f32(o1, vld1q_f32(v2 + 4),  w2v);
                        o2 = vfmaq_f32(o2, vld1q_f32(v2 + 8),  w2v); o3 = vfmaq_f32(o3, vld1q_f32(v2 + 12), w2v);
                        o4 = vfmaq_f32(o4, vld1q_f32(v2 + 16), w2v); o5 = vfmaq_f32(o5, vld1q_f32(v2 + 20), w2v);
                        o6 = vfmaq_f32(o6, vld1q_f32(v2 + 24), w2v); o7 = vfmaq_f32(o7, vld1q_f32(v2 + 28), w2v);

                        o0 = vfmaq_f32(o0, vld1q_f32(v3 + 0),  w3v); o1 = vfmaq_f32(o1, vld1q_f32(v3 + 4),  w3v);
                        o2 = vfmaq_f32(o2, vld1q_f32(v3 + 8),  w3v); o3 = vfmaq_f32(o3, vld1q_f32(v3 + 12), w3v);
                        o4 = vfmaq_f32(o4, vld1q_f32(v3 + 16), w3v); o5 = vfmaq_f32(o5, vld1q_f32(v3 + 20), w3v);
                        o6 = vfmaq_f32(o6, vld1q_f32(v3 + 24), w3v); o7 = vfmaq_f32(o7, vld1q_f32(v3 + 28), w3v);
                    }
                    for (; jj < wlen; jj++) {
                        const float *vj = vh_w + (size_t)jj * dh + d;
                        float32x4_t w = vdupq_n_f32(scores[jj]);
                        o0 = vfmaq_f32(o0, vld1q_f32(vj + 0),  w); o1 = vfmaq_f32(o1, vld1q_f32(vj + 4),  w);
                        o2 = vfmaq_f32(o2, vld1q_f32(vj + 8),  w); o3 = vfmaq_f32(o3, vld1q_f32(vj + 12), w);
                        o4 = vfmaq_f32(o4, vld1q_f32(vj + 16), w); o5 = vfmaq_f32(o5, vld1q_f32(vj + 20), w);
                        o6 = vfmaq_f32(o6, vld1q_f32(vj + 24), w); o7 = vfmaq_f32(o7, vld1q_f32(vj + 28), w);
                    }
                    vst1q_f32(oi + d + 0,  o0); vst1q_f32(oi + d + 4,  o1);
                    vst1q_f32(oi + d + 8,  o2); vst1q_f32(oi + d + 12, o3);
                    vst1q_f32(oi + d + 16, o4); vst1q_f32(oi + d + 20, o5);
                    vst1q_f32(oi + d + 24, o6); vst1q_f32(oi + d + 28, o7);
                }
                for (; d + 8 <= dh; d += 8) {
                    float32x4_t o0 = vdupq_n_f32(0.0f), o1 = vdupq_n_f32(0.0f);
                    for (int jj = 0; jj < wlen; jj++) {
                        const float *vj = vh_w + (size_t)jj * dh + d;
                        float32x4_t w = vdupq_n_f32(scores[jj]);
                        o0 = vfmaq_f32(o0, vld1q_f32(vj + 0), w);
                        o1 = vfmaq_f32(o1, vld1q_f32(vj + 4), w);
                    }
                    vst1q_f32(oi + d + 0, o0);
                    vst1q_f32(oi + d + 4, o1);
                }
                for (; d < dh; d++) {
                    float acc = 0.0f;
                    for (int jj = 0; jj < wlen; jj++) acc += scores[jj] * vh_w[(size_t)jj * dh + d];
                    oi[d] = acc;
                }
                i += 1;
            }
        }
    }
}

// ============================================================================
// Precomputed Parallel 2D RoPE (Gemma 4V NeoX & Qwen3VL/Qwen4 M-RoPE)
// ============================================================================
typedef struct {
    const float *qkv_src;   // non-NULL to read fused [n_pos, 3*H] directly (eliminating vis_qkv_split_task)
    float       *Q;         // [n_pos, H] (in/out if !qkv_src, output if qkv_src)
    const float *K_src;     // [n_pos, nkv*dh] (used if !qkv_src)
    const float *V_src;     // [n_pos, nkv*dh] (used if !qkv_src)
    float       *kh_all;    // [nkv, n_pos, dh] head-major K output (Phase 7 F27)
    float       *vh_all;    // [nkv, n_pos, dh] head-major V output (Phase 7 F27)
    const float *cos_a, *sin_a, *cos_b, *sin_b; // [n_pos * qtr]
    int          n_pos, nh, nkv, dh, arch;
    int          v_rmsnorm; // 1 = weightless per-head RMSNorm on V (Gemma4V)
    float        eps;
} VisRopeCtx;

static void vis_rope_precompute(
    int n_pos, int dh, const int *pos_x, const int *pos_y, float theta, int arch,
    float *cos_a, float *sin_a, float *cos_b, float *sin_b
) {
    const int half = dh / 2;
    const int qtr  = dh / 4;
    if (qtr <= 0 || qtr > 64) return;
    float inv_freq[64];
    for (int i = 0; i < qtr; i++) {
        inv_freq[i] = 1.0f / powf(theta, (2.0f * (float)i) / (float)half);
    }
    for (int p = 0; p < n_pos; p++) {
        // Muse-Glimmer: 1-indexed a=pos_x+1, b=pos_y+1; Gemma4: a=pos_x, b=pos_y; Qwen3VL: a=pos_y, b=pos_x
        float pa, pb;
        if (arch == TRIPI_VIS_ARCH_MUSE_GLIMMER) {
            pa = (float)(pos_x[p] + 1);
            pb = (float)(pos_y[p] + 1);
        } else if (arch == TRIPI_VIS_ARCH_GEMMA4V) {
            pa = (float)pos_x[p];
            pb = (float)pos_y[p];
        } else {
            pa = (float)pos_y[p];
            pb = (float)pos_x[p];
        }
        float *ca = cos_a + (size_t)p * qtr, *sa = sin_a + (size_t)p * qtr;
        float *cb = cos_b + (size_t)p * qtr, *sb = sin_b + (size_t)p * qtr;
        for (int i = 0; i < qtr; i++) {
            float aa = pa * inv_freq[i], ab = pb * inv_freq[i];
            ca[i] = cosf(aa); sa[i] = sinf(aa);
            cb[i] = cosf(ab); sb[i] = sinf(ab);
        }
    }
}

static void vis_rope_kv_pack_task(int tid, int nt, void *p) {
    VisRopeCtx *c = (VisRopeCtx *)p;
    const int n_pos = c->n_pos, nh = c->nh, dh = c->dh, H = nh * dh;
    const int nkv = (c->nkv > 0 && c->nkv <= nh) ? c->nkv : nh;
    const int kv_dim = nkv * dh;
    const int half = dh / 2, qtr = dh / 4;
    const int p0 = (n_pos * tid) / nt;
    const int p1 = (n_pos * (tid + 1)) / nt;
    const size_t dh_bytes = (size_t)dh * sizeof(float);

    for (int pos = p0; pos < p1; pos++) {
        const float *ca = c->cos_a + (size_t)pos * qtr;
        const float *sa = c->sin_a + (size_t)pos * qtr;
        const float *cb = c->cos_b + (size_t)pos * qtr;
        const float *sb = c->sin_b + (size_t)pos * qtr;

        const int qkv_stride = H + 2 * kv_dim;
        const float *q_in = c->qkv_src ? (c->qkv_src + (size_t)pos * qkv_stride) : (c->Q + (size_t)pos * H);
        const float *k_in = c->qkv_src ? (q_in + H) : (c->K_src + (size_t)pos * kv_dim);
        const float *v_in = c->qkv_src ? (k_in + kv_dim) : (c->V_src + (size_t)pos * kv_dim);
        float       *q_out = c->Q + (size_t)pos * H;

        if (c->arch == TRIPI_VIS_ARCH_GEMMA4V) {
            for (int h = 0; h < nh; h++) {
                const float *qs = q_in + (size_t)h * dh;
                float       *qd = q_out + (size_t)h * dh;
                const float *ks = k_in + (size_t)h * dh;
                float       *kd = c->kh_all + ((size_t)h * n_pos + (size_t)pos) * dh;
                const float *vs = v_in + (size_t)h * dh;
                float       *vd = c->vh_all + ((size_t)h * n_pos + (size_t)pos) * dh;

                int i = 0;
                for (; i + 4 <= qtr; i += 4) {
                    float32x4_t c0 = vld1q_f32(ca + i), s0 = vld1q_f32(sa + i);
                    float32x4_t c1 = vld1q_f32(cb + i), s1 = vld1q_f32(sb + i);

                    float32x4_t qx0 = vld1q_f32(qs + i),        qx1 = vld1q_f32(qs + i + qtr);
                    float32x4_t qy0 = vld1q_f32(qs + half + i), qy1 = vld1q_f32(qs + half + i + qtr);
                    vst1q_f32(qd + i,              vfmsq_f32(vmulq_f32(qx0, c0), qx1, s0));
                    vst1q_f32(qd + i + qtr,        vfmaq_f32(vmulq_f32(qx0, s0), qx1, c0));
                    vst1q_f32(qd + half + i,       vfmsq_f32(vmulq_f32(qy0, c1), qy1, s1));
                    vst1q_f32(qd + half + i + qtr, vfmaq_f32(vmulq_f32(qy0, s1), qy1, c1));

                    float32x4_t kx0 = vld1q_f32(ks + i),        kx1 = vld1q_f32(ks + i + qtr);
                    float32x4_t ky0 = vld1q_f32(ks + half + i), ky1 = vld1q_f32(ks + half + i + qtr);
                    vst1q_f32(kd + i,              vfmsq_f32(vmulq_f32(kx0, c0), kx1, s0));
                    vst1q_f32(kd + i + qtr,        vfmaq_f32(vmulq_f32(kx0, s0), kx1, c0));
                    vst1q_f32(kd + half + i,       vfmsq_f32(vmulq_f32(ky0, c1), ky1, s1));
                    vst1q_f32(kd + half + i + qtr, vfmaq_f32(vmulq_f32(ky0, s1), ky1, c1));
                }
                for (; i < qtr; i++) {
                    float qx0 = qs[i], qx1 = qs[i + qtr];
                    qd[i]              = qx0 * ca[i] - qx1 * sa[i];
                    qd[i + qtr]        = qx0 * sa[i] + qx1 * ca[i];
                    float qy0 = qs[half + i], qy1 = qs[half + i + qtr];
                    qd[half + i]       = qy0 * cb[i] - qy1 * sb[i];
                    qd[half + i + qtr] = qy0 * sb[i] + qy1 * cb[i];

                    float kx0 = ks[i], kx1 = ks[i + qtr];
                    kd[i]              = kx0 * ca[i] - kx1 * sa[i];
                    kd[i + qtr]        = kx0 * sa[i] + kx1 * ca[i];
                    float ky0 = ks[half + i], ky1 = ks[half + i + qtr];
                    kd[half + i]       = ky0 * cb[i] - ky1 * sb[i];
                    kd[half + i + qtr] = ky0 * sb[i] + ky1 * cb[i];
                }

                for (int i2 = 4 * qtr; i2 < dh; i2++) {
                    qd[i2] = qs[i2];
                    kd[i2] = ks[i2];
                }

                if (c->v_rmsnorm) {
                    float32x4_t vss = vdupq_n_f32(0.0f);
                    int j = 0;
                    for (; j + 4 <= dh; j += 4) {
                        float32x4_t vv = vld1q_f32(vs + j);
                        vss = vfmaq_f32(vss, vv, vv);
                    }
                    float ss = vaddvq_f32(vss);
                    for (; j < dh; j++) ss += vs[j] * vs[j];
                    float inv = 1.0f / sqrtf(ss / (float)dh + c->eps);
                    float32x4_t vinv = vdupq_n_f32(inv);
                    j = 0;
                    for (; j + 4 <= dh; j += 4) vst1q_f32(vd + j, vmulq_f32(vld1q_f32(vs + j), vinv));
                    for (; j < dh; j++) vd[j] = vs[j] * inv;
                } else {
                    for (int i2 = 4 * qtr; i2 < dh; i2++) {
                    qd[i2] = qs[i2];
                    kd[i2] = ks[i2];
                }

                memcpy(vd, vs, dh_bytes);
                }
            }
        } else if (c->arch == TRIPI_VIS_ARCH_MUSE_GLIMMER) {
            for (int h = 0; h < nh; h++) {
                const float *qs = q_in + (size_t)h * dh;
                float       *qd = q_out + (size_t)h * dh;
                const float *ks = k_in + (size_t)h * dh;
                float       *kd = c->kh_all + ((size_t)h * n_pos + (size_t)pos) * dh;
                const float *vs = v_in + (size_t)h * dh;
                float       *vd = c->vh_all + ((size_t)h * n_pos + (size_t)pos) * dh;

                int i = 0;
                for (; i + 4 <= qtr; i += 4) {
                    float32x4_t c0 = vld1q_f32(ca + i), s0 = vld1q_f32(sa + i);
                    float32x4_t c1 = vld1q_f32(cb + i), s1 = vld1q_f32(sb + i);

                    float32x4x2_t qx = vld2q_f32(qs + 2 * i);
                    float32x4x2_t qx_out;
                    qx_out.val[0] = vfmsq_f32(vmulq_f32(qx.val[0], c0), qx.val[1], s0);
                    qx_out.val[1] = vfmaq_f32(vmulq_f32(qx.val[0], s0), qx.val[1], c0);
                    vst2q_f32(qd + 2 * i, qx_out);

                    float32x4x2_t qy = vld2q_f32(qs + half + 2 * i);
                    float32x4x2_t qy_out;
                    qy_out.val[0] = vfmsq_f32(vmulq_f32(qy.val[0], c1), qy.val[1], s1);
                    qy_out.val[1] = vfmaq_f32(vmulq_f32(qy.val[0], s1), qy.val[1], c1);
                    vst2q_f32(qd + half + 2 * i, qy_out);

                    float32x4x2_t kx = vld2q_f32(ks + 2 * i);
                    float32x4x2_t kx_out;
                    kx_out.val[0] = vfmsq_f32(vmulq_f32(kx.val[0], c0), kx.val[1], s0);
                    kx_out.val[1] = vfmaq_f32(vmulq_f32(kx.val[0], s0), kx.val[1], c0);
                    vst2q_f32(kd + 2 * i, kx_out);

                    float32x4x2_t ky = vld2q_f32(ks + half + 2 * i);
                    float32x4x2_t ky_out;
                    ky_out.val[0] = vfmsq_f32(vmulq_f32(ky.val[0], c1), ky.val[1], s1);
                    ky_out.val[1] = vfmaq_f32(vmulq_f32(ky.val[0], s1), ky.val[1], c1);
                    vst2q_f32(kd + half + 2 * i, ky_out);
                }
                for (; i < qtr; i++) {
                    float qx0 = qs[2 * i], qx1 = qs[2 * i + 1];
                    qd[2 * i]            = qx0 * ca[i] - qx1 * sa[i];
                    qd[2 * i + 1]        = qx0 * sa[i] + qx1 * ca[i];
                    float qy0 = qs[half + 2 * i], qy1 = qs[half + 2 * i + 1];
                    qd[half + 2 * i]     = qy0 * cb[i] - qy1 * sb[i];
                    qd[half + 2 * i + 1] = qy0 * sb[i] + qy1 * cb[i];

                    float kx0 = ks[2 * i], kx1 = ks[2 * i + 1];
                    kd[2 * i]            = kx0 * ca[i] - kx1 * sa[i];
                    kd[2 * i + 1]        = kx0 * sa[i] + kx1 * ca[i];
                    float ky0 = ks[half + 2 * i], ky1 = ks[half + 2 * i + 1];
                    kd[half + 2 * i]     = ky0 * cb[i] - ky1 * sb[i];
                    kd[half + 2 * i + 1] = ky0 * sb[i] + ky1 * cb[i];
                }
                for (int i2 = 4 * qtr; i2 < dh; i2++) {
                    qd[i2] = qs[i2];
                    kd[i2] = ks[i2];
                }
                memcpy(vd, vs, dh_bytes);
            }
        } else {
            for (int h = 0; h < nh; h++) {
                const float *qs = q_in + (size_t)h * dh;
                float       *qd = q_out + (size_t)h * dh;

                int i = 0;
                for (; i + 4 <= qtr; i += 4) {
                    float32x4_t c0 = vld1q_f32(ca + i), s0 = vld1q_f32(sa + i);
                    float32x4_t c1 = vld1q_f32(cb + i), s1 = vld1q_f32(sb + i);

                    float32x4_t qa0 = vld1q_f32(qs + i),       qa1 = vld1q_f32(qs + i + half);
                    float32x4_t qb0 = vld1q_f32(qs + qtr + i), qb1 = vld1q_f32(qs + qtr + i + half);
                    vst1q_f32(qd + i,              vfmsq_f32(vmulq_f32(qa0, c0), qa1, s0));
                    vst1q_f32(qd + i + half,       vfmaq_f32(vmulq_f32(qa0, s0), qa1, c0));
                    vst1q_f32(qd + qtr + i,        vfmsq_f32(vmulq_f32(qb0, c1), qb1, s1));
                    vst1q_f32(qd + qtr + i + half, vfmaq_f32(vmulq_f32(qb0, s1), qb1, c1));
                }
                for (; i < qtr; i++) {
                    float qa0 = qs[i], qa1 = qs[i + half];
                    qd[i]              = qa0 * ca[i] - qa1 * sa[i];
                    qd[i + half]       = qa0 * sa[i] + qa1 * ca[i];
                    float qb0 = qs[qtr + i], qb1 = qs[qtr + i + half];
                    qd[qtr + i]        = qb0 * cb[i] - qb1 * sb[i];
                    qd[qtr + i + half] = qb0 * sb[i] + qb1 * cb[i];
                }
                for (int i2 = 4 * qtr; i2 < dh; i2++) qd[i2] = qs[i2];
            }
            for (int h = 0; h < nkv; h++) {
                const float *ks = k_in + (size_t)h * dh;
                float       *kd = c->kh_all + ((size_t)h * n_pos + (size_t)pos) * dh;
                const float *vs = v_in + (size_t)h * dh;
                float       *vd = c->vh_all + ((size_t)h * n_pos + (size_t)pos) * dh;

                int i = 0;
                for (; i + 4 <= qtr; i += 4) {
                    float32x4_t c0 = vld1q_f32(ca + i), s0 = vld1q_f32(sa + i);
                    float32x4_t c1 = vld1q_f32(cb + i), s1 = vld1q_f32(sb + i);

                    float32x4_t ka0 = vld1q_f32(ks + i),       ka1 = vld1q_f32(ks + i + half);
                    float32x4_t kb0 = vld1q_f32(ks + qtr + i), kb1 = vld1q_f32(ks + qtr + i + half);
                    vst1q_f32(kd + i,              vfmsq_f32(vmulq_f32(ka0, c0), ka1, s0));
                    vst1q_f32(kd + i + half,       vfmaq_f32(vmulq_f32(ka0, s0), ka1, c0));
                    vst1q_f32(kd + qtr + i,        vfmsq_f32(vmulq_f32(kb0, c1), kb1, s1));
                    vst1q_f32(kd + qtr + i + half, vfmaq_f32(vmulq_f32(kb0, s1), kb1, c1));
                }
                for (; i < qtr; i++) {
                    float ka0 = ks[i], ka1 = ks[i + half];
                    kd[i]              = ka0 * ca[i] - ka1 * sa[i];
                    kd[i + half]       = ka0 * sa[i] + ka1 * ca[i];
                    float kb0 = ks[qtr + i], kb1 = ks[qtr + i + half];
                    kd[qtr + i]        = kb0 * cb[i] - kb1 * sb[i];
                    kd[qtr + i + half] = kb0 * sb[i] + kb1 * cb[i];
                }
                for (int i2 = 4 * qtr; i2 < dh; i2++) kd[i2] = ks[i2];
                memcpy(vd, vs, dh_bytes);
            }
        }
    }
}

// ============================================================================
// LFM3-VL Hybrid Gated 3x3 Depthwise Conv2d (NEON Contiguous Channel-FMA)
// ============================================================================
typedef struct {
    const float *in_proj;  // [n_pos, 3*H]: [first | middle | third]
    float       *gated;    // [n_pos, H]:   first * third
    int          n_pos, H;
} VisLfm3GateCtx;

static void vis_lfm3vl_gate_task(int tid, int nt, void *p) {
    VisLfm3GateCtx *c = (VisLfm3GateCtx *)p;
    const int p0 = (c->n_pos * tid) / nt;
    const int p1 = (c->n_pos * (tid + 1)) / nt;
    const int H = c->H;
    for (int pos = p0; pos < p1; pos++) {
        const float *first = c->in_proj + (size_t)pos * 3 * H;
        const float *third = first + 2 * H;
        float       *dst   = c->gated + (size_t)pos * H;
        int ch = 0;
        for (; ch + 16 <= H; ch += 16) {
            vst1q_f32(dst + ch + 0,  vmulq_f32(vld1q_f32(first + ch + 0),  vld1q_f32(third + ch + 0)));
            vst1q_f32(dst + ch + 4,  vmulq_f32(vld1q_f32(first + ch + 4),  vld1q_f32(third + ch + 4)));
            vst1q_f32(dst + ch + 8,  vmulq_f32(vld1q_f32(first + ch + 8),  vld1q_f32(third + ch + 8)));
            vst1q_f32(dst + ch + 12, vmulq_f32(vld1q_f32(first + ch + 12), vld1q_f32(third + ch + 12)));
        }
        for (; ch + 4 <= H; ch += 4) {
            vst1q_f32(dst + ch, vmulq_f32(vld1q_f32(first + ch), vld1q_f32(third + ch)));
        }
        for (; ch < H; ch++) dst[ch] = first[ch] * third[ch];
    }
}

typedef struct {
    const float *in_proj;  // [n_pos, 3*H]: middle at +H
    const float *gated;    // [ny, nx, H]
    const float *w9;       // [9, H] transposed 3x3 depthwise weights
    float       *out;      // [ny, nx, H]: middle * dwconv3x3(gated)
    int          nx, ny, H;
} VisLfm3DwConvCtx;

static void vis_lfm3vl_dwconv_task(int tid, int nt, void *p) {
    VisLfm3DwConvCtx *c = (VisLfm3DwConvCtx *)p;
    const int nx = c->nx, ny = c->ny, H = c->H;
    if (nx <= 0 || ny <= 0 || H <= 0 || nt <= 0) return;
    int64_t n_pos64 = (int64_t)nx * (int64_t)ny;
    if (n_pos64 <= 0 || n_pos64 > INT32_MAX) return;
    const int p0 = (int)((n_pos64 * (int64_t)tid) / (int64_t)nt);
    const int p1 = (int)((n_pos64 * (int64_t)(tid + 1)) / (int64_t)nt);

    for (int pos = p0; pos < p1; pos++) {
        const int py = pos / nx;
        const int px = pos % nx;
        const float *nbr_g[9];
        const float *nbr_w[9];
        int nn = 0;
        for (int ky = 0; ky < 3; ky++) {
            const int sy = py + ky - 1;
            if (sy < 0 || sy >= ny) continue;
            for (int kx = 0; kx < 3; kx++) {
                const int sx = px + kx - 1;
                if (sx < 0 || sx >= nx) continue;
                nbr_g[nn] = c->gated + ((size_t)sy * nx + (size_t)sx) * H;
                nbr_w[nn] = c->w9 + (size_t)(ky * 3 + kx) * H;
                nn++;
            }
        }
        const float *mid = c->in_proj + (size_t)pos * 3 * H + H;
        float       *dst = c->out + (size_t)pos * H;

        int ch = 0;
        for (; ch + 16 <= H; ch += 16) {
            float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
            float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
            for (int k = 0; k < nn; k++) {
                const float *gp = nbr_g[k] + ch;
                const float *wp = nbr_w[k] + ch;
                a0 = vfmaq_f32(a0, vld1q_f32(gp + 0),  vld1q_f32(wp + 0));
                a1 = vfmaq_f32(a1, vld1q_f32(gp + 4),  vld1q_f32(wp + 4));
                a2 = vfmaq_f32(a2, vld1q_f32(gp + 8),  vld1q_f32(wp + 8));
                a3 = vfmaq_f32(a3, vld1q_f32(gp + 12), vld1q_f32(wp + 12));
            }
            vst1q_f32(dst + ch + 0,  vmulq_f32(a0, vld1q_f32(mid + ch + 0)));
            vst1q_f32(dst + ch + 4,  vmulq_f32(a1, vld1q_f32(mid + ch + 4)));
            vst1q_f32(dst + ch + 8,  vmulq_f32(a2, vld1q_f32(mid + ch + 8)));
            vst1q_f32(dst + ch + 12, vmulq_f32(a3, vld1q_f32(mid + ch + 12)));
        }
        for (; ch + 4 <= H; ch += 4) {
            float32x4_t a0 = vdupq_n_f32(0.0f);
            for (int k = 0; k < nn; k++) {
                a0 = vfmaq_f32(a0, vld1q_f32(nbr_g[k] + ch), vld1q_f32(nbr_w[k] + ch));
            }
            vst1q_f32(dst + ch, vmulq_f32(a0, vld1q_f32(mid + ch)));
        }
        for (; ch < H; ch++) {
            float acc = 0.0f;
            for (int k = 0; k < nn; k++) acc += nbr_g[k][ch] * nbr_w[k][ch];
            dst[ch] = acc * mid[ch];
        }
    }
}

static void resize_pos_embd_bilinear(
    const float *src, int g_src, float *dst, int nx, int ny, int H
) {
    // Align-corners bilinear interpolation of [g_src, g_src, H] -> [ny, nx, H]
    for (int y = 0; y < ny; y++) {
        float fy = (ny > 1) ? ((float)y * (float)(g_src - 1) / (float)(ny - 1)) : 0.0f;
        int y0 = (int)fy, y1 = (y0 + 1 < g_src) ? (y0 + 1) : y0;
        float wy = fy - (float)y0;
        for (int x = 0; x < nx; x++) {
            float fx = (nx > 1) ? ((float)x * (float)(g_src - 1) / (float)(nx - 1)) : 0.0f;
            int x0 = (int)fx, x1 = (x0 + 1 < g_src) ? (x0 + 1) : x0;
            float wx = fx - (float)x0;
            float w00 = (1.0f - wx) * (1.0f - wy);
            float w01 = wx * (1.0f - wy);
            float w10 = (1.0f - wx) * wy;
            float w11 = wx * wy;
            const float *p00 = src + ((size_t)y0 * g_src + x0) * H;
            const float *p01 = src + ((size_t)y0 * g_src + x1) * H;
            const float *p10 = src + ((size_t)y1 * g_src + x0) * H;
            const float *p11 = src + ((size_t)y1 * g_src + x1) * H;
            float *out = dst + ((size_t)y * nx + x) * H;
            for (int c = 0; c < H; c++) {
                out[c] = w00 * p00[c] + w01 * p01[c] + w10 * p10[c] + w11 * p11[c];
            }
        }
    }
}

static void resize_pos_embd_bilinear_halfpixel(
    const float *src, int g_src, float *dst, int nx, int ny, int H
) {
    // Half-pixel (align_corners=false) bilinear interpolation of [g_src, g_src, H] -> [ny, nx, H]
    const float sy = (float)g_src / (float)ny;
    const float sx = (float)g_src / (float)nx;
    const float hi = (float)(g_src - 1);
    for (int y = 0; y < ny; y++) {
        float fy = ((float)y + 0.5f) * sy - 0.5f;
        if (fy < 0.0f) fy = 0.0f;
        if (fy > hi)   fy = hi;
        int y0 = (int)floorf(fy);
        int y1 = (y0 + 1 < g_src) ? (y0 + 1) : y0;
        float wy = fy - (float)y0;
        for (int x = 0; x < nx; x++) {
            float fx = ((float)x + 0.5f) * sx - 0.5f;
            if (fx < 0.0f) fx = 0.0f;
            if (fx > hi)   fx = hi;
            int x0 = (int)floorf(fx);
            int x1 = (x0 + 1 < g_src) ? (x0 + 1) : x0;
            float wx = fx - (float)x0;
            float w00 = (1.0f - wx) * (1.0f - wy);
            float w01 = wx * (1.0f - wy);
            float w10 = (1.0f - wx) * wy;
            float w11 = wx * wy;
            const float *p00 = src + ((size_t)y0 * g_src + x0) * H;
            const float *p01 = src + ((size_t)y0 * g_src + x1) * H;
            const float *p10 = src + ((size_t)y1 * g_src + x0) * H;
            const float *p11 = src + ((size_t)y1 * g_src + x1) * H;
            float *out = dst + ((size_t)y * nx + x) * H;
            float32x4_t vw00 = vdupq_n_f32(w00), vw01 = vdupq_n_f32(w01);
            float32x4_t vw10 = vdupq_n_f32(w10), vw11 = vdupq_n_f32(w11);
            int c = 0;
            for (; c + 4 <= H; c += 4) {
                float32x4_t v = vmulq_f32(vld1q_f32(p00 + c), vw00);
                v = vfmaq_f32(v, vld1q_f32(p01 + c), vw01);
                v = vfmaq_f32(v, vld1q_f32(p10 + c), vw10);
                v = vfmaq_f32(v, vld1q_f32(p11 + c), vw11);
                vst1q_f32(out + c, v);
            }
            for (; c < H; c++) {
                out[c] = w00 * p00[c] + w01 * p01[c] + w10 * p10[c] + w11 * p11[c];
            }
        }
    }
}

void *tripi_vis_ctx_create(void) {
    return (void *)tripi_vision_ctx_create(0);
}
void *tripi_vis_ctx_bind(void *ctx) {
    void *prev = (void *)g_tls_vis_ctx;
    g_tls_vis_ctx = (TriPiVisionCtx *)ctx;
    return prev;
}
void tripi_vis_ctx_destroy(void *ctx) {
    tripi_vision_ctx_destroy((TriPiVisionCtx *)ctx);
}

static int vis_scratch_ensure(VisScratch *sc, int n_pos, int H, int patch_dim, int max_dim, int dh,
                              int n_ds, int ds_max_dim) {
    size_t need_patches = (size_t)n_pos * (size_t)patch_dim;
    size_t need_pos     = (size_t)n_pos;
    size_t need_nh      = (size_t)n_pos * (size_t)H;
    size_t need_nmax    = (size_t)n_pos * (size_t)max_dim;
    size_t need_bf      = (size_t)((n_pos + 1) / 2) * (size_t)((max_dim + 3) / 4) * 8;
    size_t need_q80     = (size_t)n_pos * (size_t)((max_dim + 31) / 32);
    size_t need_q8k     = (size_t)n_pos * (size_t)((max_dim + 255) / 256);
    if (n_ds > 0 && ds_max_dim > 0) {
        size_t ds_nmax = (size_t)n_ds * (size_t)ds_max_dim;
        size_t ds_bf   = (size_t)((n_ds + 1) / 2) * (size_t)((ds_max_dim + 3) / 4) * 8;
        size_t ds_q80  = (size_t)n_ds * (size_t)((ds_max_dim + 31) / 32);
        size_t ds_q8k  = (size_t)n_ds * (size_t)((ds_max_dim + 255) / 256);
        if (ds_nmax > need_nmax) need_nmax = ds_nmax;
        if (ds_bf   > need_bf)   need_bf   = ds_bf;
        if (ds_q80  > need_q80)  need_q80  = ds_q80;
        if (ds_q8k  > need_q8k)  need_q8k  = ds_q8k;
    }
    size_t need_rope    = (size_t)n_pos * (size_t)((dh / 4) > 1 ? (dh / 4) : 1);
    size_t need_scores  = (size_t)VIS_MAX_THREADS * 4 * (size_t)(n_pos + 8);

    #define VIS_GROW(field, cap, need, typ) do { \
        if ((need) > sc->cap) { \
            void *np = realloc(sc->field, (need) * sizeof(typ)); \
            if (!np) return -ENOMEM; \
            sc->field = (typ *)np; \
        } \
    } while (0)

    if (need_patches > sc->cap_patches) {
        VIS_GROW(patches, cap_patches, need_patches, float);
        sc->cap_patches = need_patches;
    }
    if (need_pos > sc->cap_pos) {
        VIS_GROW(pos_x,    cap_pos, need_pos, int);
        VIS_GROW(pos_y,    cap_pos, need_pos, int);
        VIS_GROW(sp_perm,  cap_pos, need_pos, int);
        VIS_GROW(inv_perm, cap_pos, need_pos, int);
        VIS_GROW(win_lo,   cap_pos, need_pos, int);
        VIS_GROW(win_hi,   cap_pos, need_pos, int);
        sc->cap_pos = need_pos;
    }
    if (need_nh > sc->cap_nh) {
        VIS_GROW(hid,     cap_nh, need_nh, float);
        VIS_GROW(norm,    cap_nh, need_nh, float);
        VIS_GROW(q_buf,   cap_nh, need_nh, float);
        VIS_GROW(k_buf,   cap_nh, need_nh, float);
        VIS_GROW(v_buf,   cap_nh, need_nh, float);
        VIS_GROW(o_buf,   cap_nh, need_nh, float);
        VIS_GROW(kh_all,  cap_nh, need_nh, float);
        VIS_GROW(vh_all,  cap_nh, need_nh, float);
        VIS_GROW(pos_res, cap_nh, need_nh, float);
        sc->cap_nh = need_nh;
    }
    if (need_nmax > sc->cap_nmax) {
        VIS_GROW(buf_a,   cap_nmax, need_nmax, float);
        VIS_GROW(buf_b,   cap_nmax, need_nmax, float);
        VIS_GROW(clamp_s, cap_nmax, need_nmax, float);
        sc->cap_nmax = need_nmax;
    }
    if (need_bf > sc->cap_bf) {
        VIS_GROW(bf_s, cap_bf, need_bf, uint16_t);
        sc->cap_bf = need_bf;
    }
    if (need_q80 > sc->cap_q80) {
        VIS_GROW(q80_s, cap_q80, need_q80, TriPiQ80Block);
        sc->cap_q80 = need_q80;
    }
    if (need_q8k > sc->cap_q8k) {
        VIS_GROW(q8k_s, cap_q8k, need_q8k, TriPiQ8KBlock);
        sc->cap_q8k = need_q8k;
    }
    if (need_rope > sc->cap_rope) {
        VIS_GROW(rope_ca, cap_rope, need_rope, float);
        VIS_GROW(rope_sa, cap_rope, need_rope, float);
        VIS_GROW(rope_cb, cap_rope, need_rope, float);
        VIS_GROW(rope_sb, cap_rope, need_rope, float);
        sc->cap_rope = need_rope;
    }
    if (need_scores > sc->cap_scores) {
        VIS_GROW(scores_all, cap_scores, need_scores, float);
        sc->cap_scores = need_scores;
    }
    #undef VIS_GROW
    return 0;
}

typedef struct {
    float       *hid;
    const float *tbl_x;
    const float *tbl_y;
    const int   *pos_x;
    const int   *pos_y;
    int          n_pos;
    int          H;
} VisGemma4vPosEmbdCtx;

static void vis_gemma4v_pos_embd_task(int tid, int nt, void *p) {
    VisGemma4vPosEmbdCtx *c = (VisGemma4vPosEmbdCtx *)p;
    const int p0 = (c->n_pos * tid) / nt;
    const int p1 = (c->n_pos * (tid + 1)) / nt;
    const int H  = c->H;
    for (int pos = p0; pos < p1; pos++) {
        const float *ex = c->tbl_x + (size_t)c->pos_x[pos] * H;
        const float *ey = c->tbl_y + (size_t)c->pos_y[pos] * H;
        float       *hp = c->hid   + (size_t)pos * H;
        int ch = 0;
        for (; ch + 16 <= H; ch += 16) {
            vst1q_f32(hp + ch + 0,  vaddq_f32(vld1q_f32(hp + ch + 0),  vaddq_f32(vld1q_f32(ex + ch + 0),  vld1q_f32(ey + ch + 0))));
            vst1q_f32(hp + ch + 4,  vaddq_f32(vld1q_f32(hp + ch + 4),  vaddq_f32(vld1q_f32(ex + ch + 4),  vld1q_f32(ey + ch + 4))));
            vst1q_f32(hp + ch + 8,  vaddq_f32(vld1q_f32(hp + ch + 8),  vaddq_f32(vld1q_f32(ex + ch + 8),  vld1q_f32(ey + ch + 8))));
            vst1q_f32(hp + ch + 12, vaddq_f32(vld1q_f32(hp + ch + 12), vaddq_f32(vld1q_f32(ex + ch + 12), vld1q_f32(ey + ch + 12))));
        }
        for (; ch + 4 <= H; ch += 4) {
            vst1q_f32(hp + ch, vaddq_f32(vld1q_f32(hp + ch), vaddq_f32(vld1q_f32(ex + ch), vld1q_f32(ey + ch))));
        }
        for (; ch < H; ch++) hp[ch] += ex[ch] + ey[ch];
    }
}

typedef struct {
    const float *hid;
    float       *out;
    const float *std_bias;
    const float *std_scale;
    int          nx, out_x, out_y, nm, H;
    float        inv_area, eps;
} VisGemma4vPoolNormCtx;

static void vis_gemma4v_pool_norm_task(int tid, int nt, void *p) {
    VisGemma4vPoolNormCtx *c = (VisGemma4vPoolNormCtx *)p;
    const int n_out = c->out_x * c->out_y;
    const int t0 = (n_out * tid) / nt;
    const int t1 = (n_out * (tid + 1)) / nt;
    const int H = c->H, nm = c->nm, nx = c->nx, out_x = c->out_x;
    const float inv_area = c->inv_area;
    const float32x4_t vinv_a = vdupq_n_f32(inv_area);
    const float *sb = c->std_bias;
    const float *ss_w = c->std_scale;
    const int has_std = (sb != NULL && ss_w != NULL);

    for (int t = t0; t < t1; t++) {
        const int oy = t / out_x;
        const int ox = t % out_x;
        float *dst = c->out + (size_t)t * H;
        memset(dst, 0, (size_t)H * sizeof(float));
        for (int dy = 0; dy < nm; dy++) {
            const size_t row_base = (size_t)(oy * nm + dy) * (size_t)nx + (size_t)(ox * nm);
            for (int dx = 0; dx < nm; dx++) {
                const float *src = c->hid + (row_base + (size_t)dx) * (size_t)H;
                int ch = 0;
                for (; ch + 16 <= H; ch += 16) {
                    vst1q_f32(dst + ch + 0,  vaddq_f32(vld1q_f32(dst + ch + 0),  vld1q_f32(src + ch + 0)));
                    vst1q_f32(dst + ch + 4,  vaddq_f32(vld1q_f32(dst + ch + 4),  vld1q_f32(src + ch + 4)));
                    vst1q_f32(dst + ch + 8,  vaddq_f32(vld1q_f32(dst + ch + 8),  vld1q_f32(src + ch + 8)));
                    vst1q_f32(dst + ch + 12, vaddq_f32(vld1q_f32(dst + ch + 12), vld1q_f32(src + ch + 12)));
                }
                for (; ch + 4 <= H; ch += 4) {
                    vst1q_f32(dst + ch, vaddq_f32(vld1q_f32(dst + ch), vld1q_f32(src + ch)));
                }
                for (; ch < H; ch++) dst[ch] += src[ch];
            }
        }

        float32x4_t vss0 = vdupq_n_f32(0.0f), vss1 = vdupq_n_f32(0.0f);
        int ch = 0;
        if (has_std) {
            for (; ch + 8 <= H; ch += 8) {
                float32x4_t v0 = vmulq_f32(vsubq_f32(vmulq_f32(vld1q_f32(dst + ch + 0), vinv_a), vld1q_f32(sb + ch + 0)), vld1q_f32(ss_w + ch + 0));
                float32x4_t v1 = vmulq_f32(vsubq_f32(vmulq_f32(vld1q_f32(dst + ch + 4), vinv_a), vld1q_f32(sb + ch + 4)), vld1q_f32(ss_w + ch + 4));
                vst1q_f32(dst + ch + 0, v0); vss0 = vfmaq_f32(vss0, v0, v0);
                vst1q_f32(dst + ch + 4, v1); vss1 = vfmaq_f32(vss1, v1, v1);
            }
            for (; ch + 4 <= H; ch += 4) {
                float32x4_t v0 = vmulq_f32(vsubq_f32(vmulq_f32(vld1q_f32(dst + ch), vinv_a), vld1q_f32(sb + ch)), vld1q_f32(ss_w + ch));
                vst1q_f32(dst + ch, v0); vss0 = vfmaq_f32(vss0, v0, v0);
            }
        } else {
            for (; ch + 8 <= H; ch += 8) {
                float32x4_t v0 = vmulq_f32(vld1q_f32(dst + ch + 0), vinv_a);
                float32x4_t v1 = vmulq_f32(vld1q_f32(dst + ch + 4), vinv_a);
                vst1q_f32(dst + ch + 0, v0); vss0 = vfmaq_f32(vss0, v0, v0);
                vst1q_f32(dst + ch + 4, v1); vss1 = vfmaq_f32(vss1, v1, v1);
            }
            for (; ch + 4 <= H; ch += 4) {
                float32x4_t v0 = vmulq_f32(vld1q_f32(dst + ch), vinv_a);
                vst1q_f32(dst + ch, v0); vss0 = vfmaq_f32(vss0, v0, v0);
            }
        }
        float sumsq = vaddvq_f32(vaddq_f32(vss0, vss1));
        for (; ch < H; ch++) {
            float v = dst[ch] * inv_area;
            if (has_std) v = (v - sb[ch]) * ss_w[ch];
            dst[ch] = v;
            sumsq += v * v;
        }
        float inv_rms = 1.0f / sqrtf(sumsq / (float)H + c->eps);
        float32x4_t vinv_r = vdupq_n_f32(inv_rms);
        ch = 0;
        for (; ch + 16 <= H; ch += 16) {
            vst1q_f32(dst + ch + 0,  vmulq_f32(vld1q_f32(dst + ch + 0),  vinv_r));
            vst1q_f32(dst + ch + 4,  vmulq_f32(vld1q_f32(dst + ch + 4),  vinv_r));
            vst1q_f32(dst + ch + 8,  vmulq_f32(vld1q_f32(dst + ch + 8),  vinv_r));
            vst1q_f32(dst + ch + 12, vmulq_f32(vld1q_f32(dst + ch + 12), vinv_r));
        }
        for (; ch + 4 <= H; ch += 4) {
            vst1q_f32(dst + ch, vmulq_f32(vld1q_f32(dst + ch), vinv_r));
        }
        for (; ch < H; ch++) dst[ch] *= inv_rms;
    }
}

// ============================================================================
// Main Vision Encoder Entry Points
// ============================================================================
int tripi_vision_encode_ctx(
    TriPiVisionCtx *vctx,
    const TriPiVisSpec *spec,
    const float *img_chw,
    int img_w,
    int img_h,
    float *out_embeds,
    int max_out_tokens
) {
    if (!vctx || !spec || !img_chw || !out_embeds || !spec->patch_w0 || !spec->layers) return -EINVAL;
    if (vis_validate_spec(spec) != 0) return -EINVAL;
    const int ps = spec->patch_size;
    const int nm = spec->n_merge > 0 ? spec->n_merge : 1;
    if (ps <= 0 || nm <= 0 || img_w <= 0 || img_h <= 0) return -EINVAL;
    int64_t step64 = (int64_t)ps * (int64_t)nm;
    if (step64 <= 0 || step64 > INT32_MAX) return -EINVAL;
    const int step = (int)step64;
    if ((img_w % step) != 0 || (img_h % step) != 0) {
        return -EINVAL;
    }

    const int nx = img_w / ps;
    const int ny = img_h / ps;
    const int64_t n_pos64 = (int64_t)nx * (int64_t)ny;
    const int out_x = nx / nm;
    const int out_y = ny / nm;
    const int64_t n_out64 = (int64_t)out_x * (int64_t)out_y;
    if (n_pos64 <= 0 || n_pos64 > INT32_MAX || n_out64 <= 0 || n_out64 > INT32_MAX) {
        return -EINVAL;
    }
    const int n_pos = (int)n_pos64;
    const int n_out = (int)n_out64;
    if (n_out > max_out_tokens) return -ENOBUFS;

    const int H  = spec->H;
    const int FF = spec->FF;
    const int nh = spec->n_heads;
    const int nkv = (spec->n_kv_heads > 0 && spec->n_kv_heads <= nh) ? spec->n_kv_heads : nh;
    const int dh = H / nh;
    const int kv_dim = nkv * dh;
    const int64_t patch_dim64 = 3LL * (int64_t)ps * (int64_t)ps;
    const int64_t merge_dim64 = (spec->arch == TRIPI_VIS_ARCH_MINICPMV47)
                              ? (4LL * (int64_t)H)
                              : ((int64_t)nm * (int64_t)nm * (int64_t)H);
    if (patch_dim64 <= 0 || patch_dim64 > INT32_MAX || merge_dim64 <= 0 || merge_dim64 > INT32_MAX) {
        return -EINVAL;
    }
    const int patch_dim = (int)patch_dim64;

    int max_dim = FF > (3 * H) ? FF : (3 * H);
    if ((int)merge_dim64 > max_dim) max_dim = (int)merge_dim64;
    if (spec->mm0_out_dim > max_dim) max_dim = spec->mm0_out_dim;
    if (spec->mm1_out_dim > max_dim) max_dim = spec->mm1_out_dim;
    if (spec->proj_dim > max_dim) max_dim = spec->proj_dim;
    if (patch_dim > max_dim) max_dim = patch_dim;

    const int n_ds_est   = (spec->arch == TRIPI_VIS_ARCH_MINICPMV47 && nm == 4) ? ((nx / 2) * (ny / 2)) : 0;
    const int ds_max_dim = (spec->arch == TRIPI_VIS_ARCH_MINICPMV47 && nm == 4) ? spec->vit_merger_ff : 0;

    pthread_mutex_lock(&vctx->mu);
    vis_ctx_ensure_executor(vctx, spec->n_threads > 0 ? spec->n_threads : 8);
    VisSavedAff saved_caller_aff;
    vis_caller_pin_begin(vctx, &saved_caller_aff);
    VisScratch *vsc = &vctx->scratch;
    if (vis_scratch_ensure(vsc, n_pos, H, patch_dim, max_dim, dh, n_ds_est, ds_max_dim) != 0) {
        vis_caller_pin_end(&saved_caller_aff);
        pthread_mutex_unlock(&vctx->mu);
        return -ENOMEM;
    }

    float *patches = vsc->patches;
    int   *pos_x   = vsc->pos_x;
    int   *pos_y   = vsc->pos_y;
    float *hid     = vsc->hid;
    float *norm    = vsc->norm;
    float *buf_a   = vsc->buf_a;
    float *buf_b   = vsc->buf_b;
    float *q_buf   = vsc->q_buf;
    float *k_buf   = vsc->k_buf;
    float *v_buf   = vsc->v_buf;
    float *o_buf   = vsc->o_buf;
    float *clamp_s = vsc->clamp_s;
    uint16_t *bf_s = vsc->bf_s;
    TriPiQ80Block *q80_s = vsc->q80_s;
    TriPiQ8KBlock *q8k_s = vsc->q8k_s;
    TriPiVisionGpu *gpu = (TriPiVisionGpu *)spec->gpu_ctx;

    // 1. Extract patches in architecture order & prepare 2D coordinates
    const size_t img_plane = (size_t)img_w * (size_t)img_h;
    int ptr = 0;
    if (spec->arch == TRIPI_VIS_ARCH_QWEN3VL) {
        // Spatial-merge patch order: (ty, tx, dy, dx)
        for (int ty = 0; ty < out_y; ty++) {
            for (int tx = 0; tx < out_x; tx++) {
                for (int dy = 0; dy < nm; dy++) {
                    for (int dx = 0; dx < nm; dx++) {
                        int py = ty * nm + dy, px = tx * nm + dx;
                        pos_x[ptr] = px; pos_y[ptr] = py;
                        float *dst = patches + (size_t)ptr * patch_dim;
                        int idx = 0;
                        for (int c = 0; c < 3; c++) {
                            const float *ch = img_chw + (size_t)c * img_plane;
                            for (int ky = 0; ky < ps; ky++) {
                                const float *row = ch + (size_t)(py * ps + ky) * img_w + (size_t)(px * ps);
                                memcpy(dst + idx, row, (size_t)ps * sizeof(float));
                                idx += ps;
                            }
                        }
                        ptr++;
                    }
                }
            }
        }
    } else if (spec->arch == TRIPI_VIS_ARCH_MUSE_GLIMMER) {
        // Sparse window order (win x win windows where win = pos_grid_size)
        const int win = (spec->pos_grid_size > 0) ? spec->pos_grid_size : 32;
        const int nwy = (ny + win - 1) / win;
        const int nwx = (nx + win - 1) / win;
        for (int wy = 0; wy < nwy; wy++) {
            const int y0 = wy * win;
            const int y1 = (y0 + win < ny) ? (y0 + win) : ny;
            for (int wx = 0; wx < nwx; wx++) {
                const int x0 = wx * win;
                const int x1 = (x0 + win < nx) ? (x0 + win) : nx;
                const int w_start = ptr;
                for (int py = y0; py < y1; py++) {
                    for (int px = x0; px < x1; px++) {
                        const int orig = py * nx + px;
                        vsc->sp_perm[ptr]   = orig;
                        vsc->inv_perm[orig] = ptr;
                        pos_x[ptr] = px;
                        pos_y[ptr] = py;
                        float *dst = patches + (size_t)ptr * patch_dim;
                        int idx = 0;
                        for (int c = 0; c < 3; c++) {
                            const float *ch = img_chw + (size_t)c * img_plane;
                            for (int ky = 0; ky < ps; ky++) {
                                const float *row = ch + (size_t)(py * ps + ky) * img_w + (size_t)(px * ps);
                                memcpy(dst + idx, row, (size_t)ps * sizeof(float));
                                idx += ps;
                            }
                        }
                        ptr++;
                    }
                }
                const int w_end = ptr;
                for (int k = w_start; k < w_end; k++) {
                    vsc->win_lo[k] = w_start;
                    vsc->win_hi[k] = w_end;
                }
            }
        }
    } else {
        // Raster scan order (py, px) for Gemma 4V and SigLIP/LFM2
        for (int py = 0; py < ny; py++) {
            for (int px = 0; px < nx; px++) {
                pos_x[ptr] = px; pos_y[ptr] = py;
                float *dst = patches + (size_t)ptr * patch_dim;
                int idx = 0;
                for (int c = 0; c < 3; c++) {
                    const float *ch = img_chw + (size_t)c * img_plane;
                    for (int ky = 0; ky < ps; ky++) {
                        const float *row = ch + (size_t)(py * ps + ky) * img_w + (size_t)(px * ps);
                        memcpy(dst + idx, row, (size_t)ps * sizeof(float));
                        idx += ps;
                    }
                }
                ptr++;
            }
        }
    }

    // Precompute 2D RoPE cos/sin tables ONCE per image!
    if (spec->arch == TRIPI_VIS_ARCH_GEMMA4V || spec->arch == TRIPI_VIS_ARCH_QWEN3VL ||
        spec->arch == TRIPI_VIS_ARCH_MUSE_GLIMMER || spec->arch == TRIPI_VIS_ARCH_LFM3VL) {
        vis_rope_precompute(n_pos, dh, pos_x, pos_y, spec->rope_theta, spec->arch,
                            vsc->rope_ca, vsc->rope_sa, vsc->rope_cb, vsc->rope_sb);
    }

    // 2. Patch embedding projection (GGUF conv2d weight [ps, ps, 3, H] == row-major [H, 3*ps*ps])
    TriPiVisLinear pl0 = { spec->patch_w0, spec->patch_b, spec->patch_w0_fmt, 0, 0, 0, 0, 0, 0, 0, UINT32_MAX };
    vis_linear(vctx, &pl0, patches, hid, n_pos, H, patch_dim, clamp_s, bf_s, q80_s, q8k_s, NULL);
    if (spec->patch_w1) {
        // Temporal conv sum for still images in Qwen3VL (same frame duplicated across T=2)
        TriPiVisLinear pl1 = { spec->patch_w1, NULL, spec->patch_w1_fmt, 0, 0, 0, 0, 0, 0, 0, UINT32_MAX };
        vis_linear_ex(vctx, &pl1, patches, buf_a, n_pos, H, patch_dim, clamp_s, bf_s, q80_s, q8k_s,
                      vis_same_in_clamp(&pl0, &pl1), NULL);
        vis_add_inplace(vctx, hid, buf_a, (size_t)n_pos * H);
    }

    // 3. Add positional embeddings
    if (spec->pos_embd) {
        if (spec->arch == TRIPI_VIS_ARCH_GEMMA4V) {
            const size_t pos_size = (size_t)spec->pos_grid_size;
            const float *tbl_x = spec->pos_embd;
            const float *tbl_y = spec->pos_embd + pos_size * (size_t)H;
            VisGemma4vPosEmbdCtx pc = { hid, tbl_x, tbl_y, pos_x, pos_y, n_pos, H };
            vis_parallel(vctx, vis_gemma4v_pos_embd_task, &pc);
        } else if (spec->arch == TRIPI_VIS_ARCH_MINICPMV47 && spec->pos_grid_size > 0) {
            /* Nearest-bucket 2D lookup into [g, g, H] matching get_vision_nearest_position_ids() */
            const int g = spec->pos_grid_size;
            for (int py = 0; py < ny; py++) {
                int bh = (int)floor(((double)g * (double)py) / (double)ny);
                if (bh < 0) bh = 0;
                if (bh >= g) bh = g - 1;
                for (int px = 0; px < nx; px++) {
                    int bw = (int)floor(((double)g * (double)px) / (double)nx);
                    if (bw < 0) bw = 0;
                    if (bw >= g) bw = g - 1;
                    const float *pe = spec->pos_embd + ((size_t)bh * (size_t)g + (size_t)bw) * (size_t)H;
                    float *hp = hid + ((size_t)py * (size_t)nx + (size_t)px) * (size_t)H;
                    for (int c = 0; c < H; c++) hp[c] += pe[c];
                }
            }
        } else if (spec->pos_grid_size > 0) {
            float *pos_res = vsc->pos_res;
            if (spec->pos_grid_size == nx && spec->pos_grid_size == ny) {
                memcpy(pos_res, spec->pos_embd, (size_t)n_pos * H * sizeof(float));
            } else if (spec->arch == TRIPI_VIS_ARCH_MUSE_GLIMMER) {
                resize_pos_embd_bilinear_halfpixel(spec->pos_embd, spec->pos_grid_size, pos_res, nx, ny, H);
            } else {
                resize_pos_embd_bilinear(spec->pos_embd, spec->pos_grid_size, pos_res, nx, ny, H);
            }
            for (int p = 0; p < n_pos; p++) {
                const float *pe = pos_res + ((size_t)pos_y[p] * nx + pos_x[p]) * H;
                float *hp = hid + (size_t)p * H;
                for (int c = 0; c < H; c++) hp[c] += pe[c];
            }
        }
    }

    if (spec->pre_ln_w) {
        vis_norm_rows(vctx, hid, hid, n_pos, H, spec->pre_ln_w, spec->pre_ln_b, spec->norm_type, spec->eps);
    }

    const int q_blk = 16;
    int cur_nx = nx;
    int cur_ny = ny;
    int cur_n_pos = n_pos;
    int n_qblks = (cur_n_pos + q_blk - 1) / q_blk;
    size_t tot_h = (size_t)cur_n_pos * H;

    // 4. ViT / Hybrid Conv2d Transformer Blocks
    const int qkv_dim = H + 2 * kv_dim;
    for (int il = 0; il < spec->n_layers; il++) {
        const TriPiVisLayer *L = &spec->layers[il];

        // LN1 / RMSNorm1
        vis_norm_rows(vctx, hid, norm, cur_n_pos, H, L->ln1_w, L->ln1_b, spec->norm_type, spec->eps);

        if (L->conv2d_in_proj.w && L->conv2d_spatial_w) {
            // LFM3-VL Hybrid Gated 3x3 Depthwise Conv2d block
            const size_t need_w9 = (size_t)9 * (size_t)H;
            if (need_w9 > vsc->cap_w9) {
                float *nw = (float *)realloc(vsc->w9_buf, need_w9 * sizeof(float));
                if (!nw) {
                    vis_caller_pin_end(&saved_caller_aff);
                    pthread_mutex_unlock(&vctx->mu);
                    return -ENOMEM;
                }
                vsc->w9_buf = nw;
                vsc->cap_w9 = need_w9;
            }
            float *w9_buf = vsc->w9_buf;
            vis_linear(vctx, &L->conv2d_in_proj, norm, buf_a, cur_n_pos, 3 * H, H, clamp_s, bf_s, q80_s, q8k_s, gpu);
            VisLfm3GateCtx gc = { buf_a, buf_b, cur_n_pos, H };
            vis_parallel(vctx, vis_lfm3vl_gate_task, &gc);
            // Transpose [H, 9] -> [9, H] into L1-resident w9_buf for contiguous NEON FMA
            for (int ch = 0; ch < H; ch++) {
                const float *sw = L->conv2d_spatial_w + (size_t)ch * 9;
                for (int k = 0; k < 9; k++) w9_buf[(size_t)k * H + ch] = sw[k];
            }
            VisLfm3DwConvCtx dc = { buf_a, buf_b, w9_buf, o_buf, cur_nx, cur_ny, H };
            vis_parallel(vctx, vis_lfm3vl_dwconv_task, &dc);
            vis_linear(vctx, &L->conv2d_out_proj, o_buf, buf_a, cur_n_pos, H, H, clamp_s, bf_s, q80_s, q8k_s, gpu);
            if (L->attn_post_norm_w) {
                vis_norm_add_rows(vctx, hid, buf_a, cur_n_pos, H, L->attn_post_norm_w, NULL, spec->norm_type, spec->eps);
            } else {
                vis_add_inplace(vctx, hid, buf_a, tot_h);
            }
        } else {
            // Q, K, V projections + Per-head norms + Fused 2D RoPE & direct head-major K/V pack (Phase 7 F27)
            const int is_rope_arch = ((spec->arch == TRIPI_VIS_ARCH_GEMMA4V ||
                                       spec->arch == TRIPI_VIS_ARCH_QWEN3VL ||
                                       spec->arch == TRIPI_VIS_ARCH_MUSE_GLIMMER ||
                                       spec->arch == TRIPI_VIS_ARCH_LFM3VL) &&
                                      (dh % 4 == 0) && dh <= 256);
            int kv_packed = 0;
            if (L->qkv.w) {
                vis_linear(vctx, &L->qkv, norm, buf_a, cur_n_pos, qkv_dim, H, clamp_s, bf_s, q80_s, q8k_s, gpu);
                if (is_rope_arch && !L->q_norm_w && !L->k_norm_w) {
                    /* Direct fused QKV-split + 2D RoPE + head-major K/V pack in ONE parallel pass! */
                    VisRopeCtx rc = {
                        buf_a, q_buf, NULL, NULL, vsc->kh_all, vsc->vh_all,
                        vsc->rope_ca, vsc->rope_sa, vsc->rope_cb, vsc->rope_sb,
                        cur_n_pos, nh, nkv, dh, spec->arch,
                        (spec->arch == TRIPI_VIS_ARCH_GEMMA4V) ? 1 : 0, spec->eps
                    };
                    vis_parallel(vctx, vis_rope_kv_pack_task, &rc);
                    kv_packed = 1;
                } else {
                    VisQkvSplitCtx sc = { buf_a, q_buf, k_buf, v_buf, cur_n_pos, H, kv_dim };
                    vis_parallel(vctx, vis_qkv_split_task, &sc);
                }
            } else if (gpu != NULL && !vis_gpu_is_faulted_ptr(gpu) && cur_n_pos > gpu->max_tokens && L->q.gpu_n_slice > 0) {
                /* Chunk Q, K, V together per <= gpu->max_tokens slice so packed BF16 + GPU X mirror are reused across Q/K/V! */
                const int step = gpu->max_tokens;
                const int reuse_k = vis_same_in_clamp(&L->q, &L->k);
                const int reuse_v = vis_same_in_clamp(&L->k, &L->v);
                for (int m0 = 0; m0 < cur_n_pos; m0 += step) {
                    int mc = (cur_n_pos - m0 < step) ? (cur_n_pos - m0) : step;
                    const float *nm_s = norm + (size_t)m0 * H;
                    vis_linear_ex(vctx, &L->q, nm_s, q_buf + (size_t)m0 * H,      mc, H,      H, clamp_s, bf_s, q80_s, q8k_s, 0,       gpu);
                    vis_linear_ex(vctx, &L->k, nm_s, k_buf + (size_t)m0 * kv_dim, mc, kv_dim, H, clamp_s, bf_s, q80_s, q8k_s, reuse_k, gpu);
                    vis_linear_ex(vctx, &L->v, nm_s, v_buf + (size_t)m0 * kv_dim, mc, kv_dim, H, clamp_s, bf_s, q80_s, q8k_s, reuse_v, gpu);
                }
            } else {
                vis_linear(vctx, &L->q, norm, q_buf, cur_n_pos, H, H, clamp_s, bf_s, q80_s, q8k_s, gpu);
                int reuse_k = vis_same_in_clamp(&L->q, &L->k);
                vis_linear_ex(vctx, &L->k, norm, k_buf, cur_n_pos, kv_dim, H, clamp_s, bf_s, q80_s, q8k_s, reuse_k, gpu);
                int reuse_v = vis_same_in_clamp(&L->k, &L->v);
                vis_linear_ex(vctx, &L->v, norm, v_buf, cur_n_pos, kv_dim, H, clamp_s, bf_s, q80_s, q8k_s, reuse_v, gpu);
            }

            if (!kv_packed) {
                // Per-head Q/K norms
                if (L->q_norm_w) vis_norm_rows(vctx, q_buf, q_buf, cur_n_pos * nh,  dh, L->q_norm_w, NULL, spec->norm_type, spec->eps);
                if (L->k_norm_w) vis_norm_rows(vctx, k_buf, k_buf, cur_n_pos * nkv, dh, L->k_norm_w, NULL, spec->norm_type, spec->eps);

                if (is_rope_arch) {
                    /* Fused 2D RoPE + Gemma4V V-RMSNorm + direct head-major K/V pack (eliminates vis_kv_pack_task) */
                    VisRopeCtx rc = {
                        NULL, q_buf, k_buf, v_buf, vsc->kh_all, vsc->vh_all,
                        vsc->rope_ca, vsc->rope_sa, vsc->rope_cb, vsc->rope_sb,
                        cur_n_pos, nh, nkv, dh, spec->arch,
                        (spec->arch == TRIPI_VIS_ARCH_GEMMA4V) ? 1 : 0, spec->eps
                    };
                    vis_parallel(vctx, vis_rope_kv_pack_task, &rc);
                    kv_packed = 1;
                }
            }

            // Bidirectional self-attention (balanced (head, q-block) reg-tiled P@V; sparse windows on Muse-Glimmer)
            int use_sparse = 0;
            if (spec->arch == TRIPI_VIS_ARCH_MUSE_GLIMMER) {
                const int sf = (spec->sparse_factor > 0) ? spec->sparse_factor : 4;
                use_sparse = (il != spec->n_layers - 1) && (((il + 1) % sf) != 0);
            }
            VisAttnCtx ac = { vctx, q_buf, k_buf, v_buf, o_buf, vsc->kh_all, vsc->vh_all,
                              vsc->scores_all, cur_n_pos, nh, nkv, dh, H, kv_dim, q_blk, n_qblks, spec->kq_scale,
                              use_sparse ? vsc->win_lo : NULL, use_sparse ? vsc->win_hi : NULL };
            if (!kv_packed) vis_parallel(vctx, vis_kv_pack_task, &ac);
            vis_parallel(vctx, vis_attn_task, &ac);

            // Attention output projection + optional fused post-norm + parallel NEON residual
            vis_linear(vctx, &L->o, o_buf, buf_a, cur_n_pos, H, H, clamp_s, bf_s, q80_s, q8k_s, gpu);
            if (L->attn_post_norm_w) {
                vis_norm_add_rows(vctx, hid, buf_a, cur_n_pos, H, L->attn_post_norm_w, NULL, spec->norm_type, spec->eps);
            } else {
                vis_add_inplace(vctx, hid, buf_a, tot_h);
            }
        }

        // LN2 / RMSNorm2 + FFN (reuse packed BF16 input between gate and up when clamp matches!)
        vis_norm_rows(vctx, hid, norm, cur_n_pos, H, L->ln2_w, L->ln2_b, spec->norm_type, spec->eps);
        if (L->ff_gate.w) {
            if (gpu != NULL && !vis_gpu_is_faulted_ptr(gpu) && cur_n_pos > gpu->max_tokens && L->ff_gate.gpu_n_slice > 0) {
                const int step = gpu->max_tokens;
                const int reuse_up = vis_same_in_clamp(&L->ff_gate, &L->ff_up);
                for (int m0 = 0; m0 < cur_n_pos; m0 += step) {
                    int mc = (cur_n_pos - m0 < step) ? (cur_n_pos - m0) : step;
                    const float *nm_s = norm + (size_t)m0 * H;
                    vis_linear_ex(vctx, &L->ff_gate, nm_s, buf_a + (size_t)m0 * FF, mc, FF, H, clamp_s, bf_s, q80_s, q8k_s, 0,        gpu);
                    vis_linear_ex(vctx, &L->ff_up,   nm_s, buf_b + (size_t)m0 * FF, mc, FF, H, clamp_s, bf_s, q80_s, q8k_s, reuse_up, gpu);
                }
            } else {
                vis_linear(vctx, &L->ff_gate, norm, buf_a, cur_n_pos, FF, H, clamp_s, bf_s, q80_s, q8k_s, gpu);
                int reuse_up = vis_same_in_clamp(&L->ff_gate, &L->ff_up);
                vis_linear_ex(vctx, &L->ff_up, norm, buf_b, cur_n_pos, FF, H, clamp_s, bf_s, q80_s, q8k_s, reuse_up, gpu);
            }
            vis_apply_act_parallel(vctx, buf_a, buf_b, (size_t)cur_n_pos * FF, spec->ffn_act, 1);
        } else {
            vis_linear(vctx, &L->ff_up, norm, buf_a, cur_n_pos, FF, H, clamp_s, bf_s, q80_s, q8k_s, gpu);
            vis_apply_act_parallel(vctx, buf_a, NULL, (size_t)cur_n_pos * FF, spec->ffn_act, 0);
        }
        vis_linear(vctx, &L->ff_down, buf_a, o_buf, cur_n_pos, H, FF, clamp_s, bf_s, q80_s, q8k_s, gpu);
        if (L->ffn_post_norm_w) {
            vis_norm_add_rows(vctx, hid, o_buf, cur_n_pos, H, L->ffn_post_norm_w, NULL, spec->norm_type, spec->eps);
        } else {
            vis_add_inplace(vctx, hid, o_buf, tot_h);
        }

        /* MiniCPM-V-4.7 intra-ViT 2x2 Window-Attention Merger (after insert_layer_id, 16x mode) */
        if (spec->arch == TRIPI_VIS_ARCH_MINICPMV47 && nm == 4 && il == spec->vit_merger_insert_layer) {
            const int half_x = cur_nx / 2;
            const int half_y = cur_ny / 2;
            const int n_ds   = half_x * half_y;

            /* 4a. LayerNorm1 -> 2x2 window-major reorder -> 4-token window self-attention + residual */
            vis_norm_rows(vctx, hid, norm, cur_n_pos, H,
                          spec->vit_merger_ln1_w, spec->vit_merger_ln1_b, 0, spec->eps);

            int dst_idx = 0;
            for (int wy = 0; wy < half_y; wy++) {
                for (int wx = 0; wx < half_x; wx++) {
                    const int w_start = dst_idx;
                    for (int dy = 0; dy < 2; dy++) {
                        for (int dx = 0; dx < 2; dx++) {
                            const int src_idx = (2 * wy + dy) * cur_nx + (2 * wx + dx);
                            memcpy(buf_b + (size_t)dst_idx * (size_t)H,
                                   norm + (size_t)src_idx * (size_t)H,
                                   (size_t)H * sizeof(float));
                            memcpy(vsc->pos_res + (size_t)dst_idx * (size_t)H,
                                   hid + (size_t)src_idx * (size_t)H,
                                   (size_t)H * sizeof(float));
                            vsc->win_lo[dst_idx] = w_start;
                            vsc->win_hi[dst_idx] = w_start + 4;
                            dst_idx++;
                        }
                    }
                }
            }

            const int vm_reuse_k = vis_same_in_clamp(&spec->vit_merger_q, &spec->vit_merger_k);
            const int vm_reuse_v = vis_same_in_clamp(&spec->vit_merger_k, &spec->vit_merger_v);
            if (gpu != NULL && !vis_gpu_is_faulted_ptr(gpu) && cur_n_pos > gpu->max_tokens &&
                spec->vit_merger_q.gpu_n_slice > 0) {
                const int gstep = gpu->max_tokens;
                for (int m0 = 0; m0 < cur_n_pos; m0 += gstep) {
                    int mc = (cur_n_pos - m0 < gstep) ? (cur_n_pos - m0) : gstep;
                    const float *ws = buf_b + (size_t)m0 * H;
                    vis_linear_ex(vctx, &spec->vit_merger_q, ws, q_buf + (size_t)m0 * H, mc, H, H, clamp_s, bf_s, q80_s, q8k_s, 0, gpu);
                    vis_linear_ex(vctx, &spec->vit_merger_k, ws, k_buf + (size_t)m0 * H, mc, H, H, clamp_s, bf_s, q80_s, q8k_s, vm_reuse_k, gpu);
                    vis_linear_ex(vctx, &spec->vit_merger_v, ws, v_buf + (size_t)m0 * H, mc, H, H, clamp_s, bf_s, q80_s, q8k_s, vm_reuse_v, gpu);
                }
            } else {
                vis_linear(vctx, &spec->vit_merger_q, buf_b, q_buf, cur_n_pos, H, H, clamp_s, bf_s, q80_s, q8k_s, gpu);
                vis_linear_ex(vctx, &spec->vit_merger_k, buf_b, k_buf, cur_n_pos, H, H, clamp_s, bf_s, q80_s, q8k_s, vm_reuse_k, gpu);
                vis_linear_ex(vctx, &spec->vit_merger_v, buf_b, v_buf, cur_n_pos, H, H, clamp_s, bf_s, q80_s, q8k_s, vm_reuse_v, gpu);
            }

            VisAttnCtx wac = { vctx, q_buf, k_buf, v_buf, o_buf, vsc->kh_all, vsc->vh_all,
                               vsc->scores_all, cur_n_pos, nh, nh, dh, H, H, q_blk, n_qblks, spec->kq_scale,
                               vsc->win_lo, vsc->win_hi };
            vis_parallel(vctx, vis_kv_pack_task, &wac);
            vis_parallel(vctx, vis_attn_task, &wac);

            vis_linear(vctx, &spec->vit_merger_o, o_buf, buf_a, cur_n_pos, H, H, clamp_s, bf_s, q80_s, q8k_s, gpu);
            vis_add_inplace(vctx, buf_a, vsc->pos_res, tot_h);

            /* 4b. 2x2 Spatial Downsample: mean residual + LN(4*H) -> linear_1(17216) -> GELU_TANH -> linear_2(H) + mean_res */
            for (int w = 0; w < n_ds; w++) {
                const float *p0 = buf_a + (size_t)(w * 4 + 0) * (size_t)H;
                const float *p1 = buf_a + (size_t)(w * 4 + 1) * (size_t)H;
                const float *p2 = buf_a + (size_t)(w * 4 + 2) * (size_t)H;
                const float *p3 = buf_a + (size_t)(w * 4 + 3) * (size_t)H;
                float *mr = vsc->pos_res + (size_t)w * (size_t)H;
                for (int c = 0; c < H; c++) mr[c] = 0.25f * (p0[c] + p1[c] + p2[c] + p3[c]);
            }

            const int mdim = 4 * H;
            const int vff  = spec->vit_merger_ff;
            vis_norm_rows(vctx, buf_a, buf_b, n_ds, mdim,
                          spec->vit_merger_ds_ln_w, spec->vit_merger_ds_ln_b, 0, spec->eps);
            vis_linear(vctx, &spec->vit_merger_ds_up, buf_b, buf_a, n_ds, vff, mdim, clamp_s, bf_s, q80_s, q8k_s, gpu);
            vis_apply_act_parallel(vctx, buf_a, NULL, (size_t)n_ds * (size_t)vff, 0 /* GELU_TANH */, 0);
            vis_linear(vctx, &spec->vit_merger_ds_down, buf_a, hid, n_ds, H, vff, clamp_s, bf_s, q80_s, q8k_s, gpu);
            vis_add_inplace(vctx, hid, vsc->pos_res, (size_t)n_ds * (size_t)H);

            cur_nx    = half_x;
            cur_ny    = half_y;
            cur_n_pos = n_ds;
            n_qblks   = (cur_n_pos + q_blk - 1) / q_blk;
            tot_h     = (size_t)cur_n_pos * (size_t)H;
        }
    }

    // 5. Post-ViT norm + Spatial Pooling / Merger + Multimodal Projector
    if (spec->post_ln_w) {
        vis_norm_rows(vctx, hid, hid, cur_n_pos, H, spec->post_ln_w, spec->post_ln_b, spec->norm_type, spec->eps);
    }

    if (spec->arch == TRIPI_VIS_ARCH_GEMMA4V) {
        // Fused parallel NEON AvgPool2d(nm, nm) * sqrt(H) + optional standardization + weightless RMSNorm
        const float inv_area = sqrtf((float)H) / (float)(nm * nm);
        VisGemma4vPoolNormCtx pnc = {
            hid, buf_b, spec->std_bias, spec->std_scale,
            nx, out_x, out_y, nm, H, inv_area, spec->eps
        };
        vis_parallel(vctx, vis_gemma4v_pool_norm_task, &pnc);
        vis_linear(vctx, &spec->mm0, buf_b, out_embeds, n_out, spec->proj_dim, H, clamp_s, bf_s, q80_s, q8k_s, NULL);
    } else if (spec->arch == TRIPI_VIS_ARCH_QWEN3VL) {
        // Patches are ALREADY in spatial-merge order -> reshape [n_out, nm*nm*H] directly!
        const int merged_dim = nm * nm * H;
        const int mid_dim = spec->mm0_out_dim > 0 ? spec->mm0_out_dim : merged_dim;
        if (spec->mm2.w) {
            vis_linear(vctx, &spec->mm0, hid, buf_a, n_out, mid_dim, merged_dim, clamp_s, bf_s, q80_s, q8k_s, gpu);
            vis_apply_act_parallel(vctx, buf_a, NULL, (size_t)n_out * mid_dim, 0, 0);
            vis_linear(vctx, &spec->mm2, buf_a, out_embeds, n_out, spec->proj_dim, mid_dim, clamp_s, bf_s, q80_s, q8k_s, gpu);
        } else {
            vis_linear(vctx, &spec->mm0, hid, out_embeds, n_out, spec->proj_dim, merged_dim, clamp_s, bf_s, q80_s, q8k_s, gpu);
        }
    } else if (spec->arch == TRIPI_VIS_ARCH_MUSE_GLIMMER) {
        // Single-pass inv_perm + channel-outer pixel-shuffle: out[c*(nm*nm) + s] = hid[inv_perm[orig], c]
        const int merged_dim = nm * nm * H;
        const int n2 = nm * nm;
        for (int oy = 0; oy < out_y; oy++) {
            for (int ox = 0; ox < out_x; ox++) {
                float *dst = buf_a + ((size_t)oy * out_x + ox) * merged_dim;
                const float *srcs[16];
                int s = 0;
                for (int dy = 0; dy < nm; dy++) {
                    for (int dx = 0; dx < nm; dx++) {
                        int orig = (oy * nm + dy) * nx + (ox * nm + dx);
                        srcs[s++] = hid + (size_t)vsc->inv_perm[orig] * H;
                    }
                }
                if (n2 == 4) {
                    const float *s0 = srcs[0], *s1 = srcs[1], *s2 = srcs[2], *s3 = srcs[3];
                    for (int c = 0; c < H; c++) {
                        float *dc = dst + (size_t)c * 4;
                        dc[0] = s0[c]; dc[1] = s1[c]; dc[2] = s2[c]; dc[3] = s3[c];
                    }
                } else {
                    for (int c = 0; c < H; c++) {
                        for (int k = 0; k < n2; k++) dst[(size_t)c * n2 + k] = srcs[k][c];
                    }
                }
            }
        }
        const int mid0 = spec->mm0_out_dim > 0 ? spec->mm0_out_dim : merged_dim;
        const int mid1 = spec->mm1_out_dim > 0 ? spec->mm1_out_dim : mid0;
        if (spec->mm1.w && spec->mm2.w) {
            vis_linear(vctx, &spec->mm0, buf_a, buf_b,      n_out, mid0,           merged_dim, clamp_s, bf_s, q80_s, q8k_s, gpu);
            vis_apply_act_parallel(vctx, buf_b, NULL, (size_t)n_out * mid0, 1, 0);
            vis_linear(vctx, &spec->mm1, buf_b, buf_a,      n_out, mid1,           mid0,       clamp_s, bf_s, q80_s, q8k_s, gpu);
            vis_apply_act_parallel(vctx, buf_a, NULL, (size_t)n_out * mid1, 1, 0);
            vis_linear(vctx, &spec->mm2, buf_a, out_embeds, n_out, spec->proj_dim, mid1,       clamp_s, bf_s, q80_s, q8k_s, gpu);
        } else if (spec->mm2.w) {
            vis_linear(vctx, &spec->mm0, buf_a, buf_b,      n_out, mid0,           merged_dim, clamp_s, bf_s, q80_s, q8k_s, gpu);
            vis_apply_act_parallel(vctx, buf_b, NULL, (size_t)n_out * mid0, 1, 0);
            vis_linear(vctx, &spec->mm2, buf_b, out_embeds, n_out, spec->proj_dim, mid0,       clamp_s, bf_s, q80_s, q8k_s, gpu);
        } else {
            vis_linear(vctx, &spec->mm0, buf_a, out_embeds, n_out, spec->proj_dim, merged_dim, clamp_s, bf_s, q80_s, q8k_s, gpu);
        }
    } else if (spec->arch == TRIPI_VIS_ARCH_LFM3VL) {
        // LFM3-VL: Per-patch LayerNorm(eps=1e-6) BEFORE 2x2 spatial merge -> mm0 -> GELU_ERF -> mm2
        if (spec->mm_in_norm_w) {
            vis_norm_rows(vctx, hid, hid, n_pos, H, spec->mm_in_norm_w, spec->mm_in_norm_b, 0, 1e-6f);
        }
        const int merged_dim = nm * nm * H;
        for (int oy = 0; oy < out_y; oy++) {
            for (int ox = 0; ox < out_x; ox++) {
                float *dst = buf_a + ((size_t)oy * out_x + ox) * merged_dim;
                int k = 0;
                for (int dy = 0; dy < nm; dy++) {
                    for (int dx = 0; dx < nm; dx++) {
                        const float *src = hid + ((size_t)(oy * nm + dy) * nx + (ox * nm + dx)) * H;
                        memcpy(dst + (size_t)k * H, src, (size_t)H * sizeof(float));
                        k++;
                    }
                }
            }
        }
        if (spec->mm2.w) {
            const int mid_dim = spec->mm0_out_dim > 0 ? spec->mm0_out_dim : merged_dim;
            vis_linear(vctx, &spec->mm0, buf_a, buf_b, n_out, mid_dim, merged_dim, clamp_s, bf_s, q80_s, q8k_s, gpu);
            vis_apply_act_parallel(vctx, buf_b, NULL, (size_t)n_out * mid_dim, 1, 0); // GELU_ERF
            vis_linear(vctx, &spec->mm2, buf_b, out_embeds, n_out, spec->proj_dim, mid_dim, clamp_s, bf_s, q80_s, q8k_s, gpu);
        } else {
            vis_linear(vctx, &spec->mm0, buf_a, out_embeds, n_out, spec->proj_dim, merged_dim, clamp_s, bf_s, q80_s, q8k_s, gpu);
        }
    } else if (spec->arch == TRIPI_VIS_ARCH_MINICPMV47) {
        // MiniCPM-V-4.7 Final Merger: 2x2 spatial concat -> LN(eps=1e-6) -> linear_1 -> GELU_ERF -> linear_2
        const int merged_dim = 4 * H;
        for (int oy = 0; oy < out_y; oy++) {
            for (int ox = 0; ox < out_x; ox++) {
                float *dst = buf_a + ((size_t)oy * (size_t)out_x + (size_t)ox) * (size_t)merged_dim;
                int k = 0;
                for (int dy = 0; dy < 2; dy++) {
                    for (int dx = 0; dx < 2; dx++) {
                        const float *src = hid + ((size_t)(oy * 2 + dy) * (size_t)cur_nx + (size_t)(ox * 2 + dx)) * (size_t)H;
                        memcpy(dst + (size_t)k * (size_t)H, src, (size_t)H * sizeof(float));
                        k++;
                    }
                }
            }
        }
        if (spec->mm_in_norm_w) {
            vis_norm_rows(vctx, buf_a, buf_a, n_out, merged_dim, spec->mm_in_norm_w, spec->mm_in_norm_b, 0, spec->eps);
        }
        const int mid_dim = spec->mm0_out_dim > 0 ? spec->mm0_out_dim : merged_dim;
        vis_linear(vctx, &spec->mm0, buf_a, buf_b, n_out, mid_dim, merged_dim, clamp_s, bf_s, q80_s, q8k_s, gpu);
        vis_apply_act_parallel(vctx, buf_b, NULL, (size_t)n_out * (size_t)mid_dim, 1 /* GELU_ERF */, 0);
        vis_linear(vctx, &spec->mm2, buf_b, out_embeds, n_out, spec->proj_dim, mid_dim, clamp_s, bf_s, q80_s, q8k_s, gpu);
    } else {
        // Generic SigLIP / LFM2 pixel-unshuffle + optional norm + 2-layer MLP
        const int merged_dim = nm * nm * H;
        for (int oy = 0; oy < out_y; oy++) {
            for (int ox = 0; ox < out_x; ox++) {
                float *dst = buf_a + ((size_t)oy * out_x + ox) * merged_dim;
                int k = 0;
                for (int dy = 0; dy < nm; dy++) {
                    for (int dx = 0; dx < nm; dx++) {
                        const float *src = hid + ((size_t)(oy * nm + dy) * nx + (ox * nm + dx)) * H;
                        memcpy(dst + (size_t)k * H, src, (size_t)H * sizeof(float));
                        k++;
                    }
                }
            }
        }
        if (spec->mm_in_norm_w) {
            vis_norm_rows(vctx, buf_a, buf_a, n_out, merged_dim, spec->mm_in_norm_w, spec->mm_in_norm_b, 0, 1e-5f);
        }
        if (spec->mm2.w) {
            const int mid_dim = spec->mm0_out_dim > 0 ? spec->mm0_out_dim : merged_dim;
            vis_linear(vctx, &spec->mm0, buf_a, buf_b, n_out, mid_dim, merged_dim, clamp_s, bf_s, q80_s, q8k_s, NULL);
            vis_apply_act_parallel(vctx, buf_b, NULL, (size_t)n_out * mid_dim, spec->ffn_act, 0);
            vis_linear(vctx, &spec->mm2, buf_b, out_embeds, n_out, spec->proj_dim, mid_dim, clamp_s, bf_s, q80_s, q8k_s, NULL);
        } else {
            vis_linear(vctx, &spec->mm0, buf_a, out_embeds, n_out, spec->proj_dim, merged_dim, clamp_s, bf_s, q80_s, q8k_s, NULL);
        }
    }

    vis_caller_pin_end(&saved_caller_aff);
    pthread_mutex_unlock(&vctx->mu);
    return n_out;
}

int tripi_vision_encode(
    const TriPiVisSpec *spec,
    const float *img_chw,
    int img_w,
    int img_h,
    float *out_embeds,
    int max_out_tokens
) {
    TriPiVisionCtx *vctx = g_tls_vis_ctx ? g_tls_vis_ctx : vis_get_default_ctx();
    if (!vctx) return -ENOMEM;
    return tripi_vision_encode_ctx(vctx, spec, img_chw, img_w, img_h, out_embeds, max_out_tokens);
}
