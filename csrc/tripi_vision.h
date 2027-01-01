#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC visibility push(default)
#endif

#define TRIPI_VISION_ABI_VERSION    0x00030000u /* v3: MiniCPM-V-4.7 intra-ViT window-attention merger */

#define TRIPI_VIS_ARCH_GEMMA4V      1  // Gemma 4 E2B / E4B Vision (RMSNorm + Q/K/V norm + 2D NeoX RoPE + QAT clamp + AvgPool)
#define TRIPI_VIS_ARCH_QWEN3VL      2  // Qwen4-35B-A3B / Qwen3.5-VL (LayerNorm + 2D M-RoPE + 2x2 spatial merger MLP)
#define TRIPI_VIS_ARCH_SIGLIP       3  // SigLIP / LFM2-VL / Gemma3 / ERNIE-VL (LayerNorm + pixel-unshuffle / avgpool / MLP)
#define TRIPI_VIS_ARCH_MUSE_GLIMMER 4  // Muse Glimmer 1.5 / SuperMuse (LayerNorm + 1-idx NORM 2D RoPE + sparse windows + 3-layer GELU_ERF MLP)
#define TRIPI_VIS_ARCH_LFM3VL       5  // LFM3-VL-2B (Hybrid 3x3 gated Conv2d + 2:1 GQA 2D RoPE Attention + RMSNorm + SwiGLU + 2x2 LN->GELU_ERF MLP)
#define TRIPI_VIS_ARCH_MINICPMV47   6  // MiniCPM-V-4.7 (SigLIP2 + nearest-bucket pos + intra-ViT 2x2 win-attn merger + 2x2 LN->GELU_ERF MLP)

typedef struct {
    const void *w;        // Raw GGUF tensor pointer (BF16 / F16 / F32 / Q8_0 / Q4_K / etc.)
    const float *b;       // Optional F32 bias [N] (NULL if none)
    int          fmt;     // GGML type id (0=F32, 1=F16, 8=Q8_0, 12=Q4_K, 30=BF16, ...)
    int          has_clamp;
    float        in_min;
    float        in_max;
    float        out_min;
    float        out_max;
    // Optional Mali-G720 GPU row-split offload for [N_cpu .. N) (auto-populated by tripi_vision_gpu_attach!)
    int          gpu_n_slice; // 0 = CPU-only; >0 = GPU computes trailing gpu_n_slice columns!
    uint32_t     gpu_w_off;   // Offset in uvec4 (16B) inside shared GPU weight buffer
    uint32_t     gpu_b_off;   // Offset in float inside shared GPU bias buffer (UINT32_MAX if no bias)
} TriPiVisLinear;

typedef struct {
    const float   *ln1_w, *ln1_b;
    const float   *ln2_w, *ln2_b;
    const float   *attn_post_norm_w;
    const float   *ffn_post_norm_w;
    const float   *q_norm_w, *k_norm_w;

    // Either fused qkv (qkv.w != NULL) or separate q, k, v
    TriPiVisLinear qkv;
    TriPiVisLinear q, k, v;
    TriPiVisLinear o;

    // Either gated FFN (ff_gate.w != NULL -> act(gate) * up) or standard MLP (act(up))
    TriPiVisLinear ff_gate;
    TriPiVisLinear ff_up;
    TriPiVisLinear ff_down;

    // v2 fields (TRIPI_VISION_ABI_VERSION 0x00020000u): LFM3-VL hybrid gated 3x3 depthwise Conv2d block
    TriPiVisLinear conv2d_in_proj;   // [3*H, H] (first, middle, third)
    TriPiVisLinear conv2d_out_proj;  // [H, H]
    const float   *conv2d_spatial_w; // F32 [H, 9] (GGML [3, 3, 1, H])
} TriPiVisLayer;

typedef struct {
    int   arch;           // TRIPI_VIS_ARCH_*
    int   n_layers;
    int   H;              // Vision embedding dim (768 for Gemma4, 1152 for Qwen4)
    int   FF;             // Vision FFN hidden dim (3072 for Gemma4, 4304 for Qwen4)
    int   n_heads;        // 12 for Gemma4, 16 for Qwen4
    int   patch_size;     // 16
    int   n_merge;        // 3 for Gemma4, 2 for Qwen4/LFM2
    int   proj_dim;       // Output LLM embedding dim (1536 for Gemma4 E2B, 2048 for Qwen4)
    int   pos_grid_size;  // For Qwen3VL/SigLIP: orig grid side (e.g., 48 for 2304); for Gemma4: pos_size (10240)
    int   ffn_act;        // 0 = GELU (tanh approx), 1 = GELU_ERF, 2 = SiLU
    int   norm_type;      // 0 = LayerNorm, 1 = RMSNorm
    float eps;            // 1e-6
    float rope_theta;     // 100.0 for Gemma4, 10000.0 for Qwen4
    float kq_scale;       // 1.0 for Gemma4, 1/sqrt(d_head) for Qwen4/SigLIP
    int   n_threads;      // Worker thread count (default 8 on CIX P1)

    // Patch & position embeddings
    const void  *patch_w0;        // [H, 3, patch, patch] (GGML [patch, patch, 3, H])
    int          patch_w0_fmt;
    const void  *patch_w1;        // Optional second temporal conv weight (Qwen3VL)
    int          patch_w1_fmt;
    const float *patch_b;         // Optional [H]
    const float *pos_embd;        // Gemma4: [2, pos_size, H]; Qwen3VL/SigLIP: [pos_grid*pos_grid, H]

    // Post-ViT norms & projector
    const float   *pre_ln_w, *pre_ln_b;
    const float   *post_ln_w, *post_ln_b;
    const float   *std_bias, *std_scale;        // Optional Gemma4 standardization
    const float   *mm_in_norm_w, *mm_in_norm_b; // Optional projector input norm
    TriPiVisLinear mm0;                         // Gemma4: [proj_dim, H]; Qwen3VL/LFM2: [mm_mid, merge^2 * H]
    int            mm0_out_dim;
    TriPiVisLinear mm2;                         // Qwen3VL/LFM2 second MLP layer: [proj_dim, mm_mid] (w=NULL if 1-layer)

    const TriPiVisLayer *layers;                // Array of length n_layers
    void                *gpu_ctx;               // Optional Mali-G720 GPU context from tripi_vision_gpu_attach()

    // v2 fields (TRIPI_VISION_ABI_VERSION 0x00020000u): 3-layer projector, sparse window cadence & GQA
    TriPiVisLinear       mm1;                   // Optional middle MLP layer [mm1_out_dim, mm0_out_dim]
    int                  mm1_out_dim;
    int                  sparse_factor;         // Global attention cadence (e.g., 4: every 4th + last layer global)
    int                  n_kv_heads;            // Optional GQA KV heads (0 -> defaults to n_heads; 8 for LFM3-VL)

    // v3 fields (TRIPI_VISION_ABI_VERSION 0x00030000u): MiniCPM-V-4.7 intra-ViT 2x2 window-attention merger
    int                  vit_merger_insert_layer; // Encoder layer index after which vit_merger runs (-1 = disabled / 4x mode)
    int                  vit_merger_ff;           // Downsample FFN hidden dim (e.g., 17216 = 4 * 4304)
    const float         *vit_merger_ln1_w, *vit_merger_ln1_b;
    TriPiVisLinear       vit_merger_q, vit_merger_k, vit_merger_v, vit_merger_o;
    const float         *vit_merger_ds_ln_w, *vit_merger_ds_ln_b;
    TriPiVisLinear       vit_merger_ds_up, vit_merger_ds_down;
} TriPiVisSpec;

// DSO ABI version handshake (checked by tripi_bind_vision_ops).
uint32_t tripi_vision_abi_version(void);

// Explicit per-instance vision execution context (owns TriPiExecutor + scratch arena).
typedef struct TriPiVisionCtx TriPiVisionCtx;
TriPiVisionCtx *tripi_vision_ctx_create(int n_threads);
void            tripi_vision_ctx_destroy(TriPiVisionCtx *ctx);

// Attach a Mali-G720 Valhall GPU co-execution context to `spec` (mutates spec->layers[*].*.gpu_* and spec->gpu_ctx).
// gpu_mode: 1 = bit-exact BF16->FP32 (valhall_vis_bf16.spv), 2 = W8A8 INT8 dotPacked4x8EXT (valhall_vis_i8.spv).
// Returns 0 on success, negative errno on failure (safe to continue CPU-only if it fails).
int  tripi_vision_gpu_attach_ex(TriPiVisSpec *spec, const char *spv_path, float gpu_frac, int max_tokens, int gpu_mode);
int  tripi_vision_gpu_attach(TriPiVisSpec *spec, const char *spv_path, float gpu_frac, int max_tokens);
void tripi_vision_gpu_detach(TriPiVisSpec *spec);

// Encode a normalized CHW FP32 image [3, img_h, img_w] -> soft visual embeddings [n_out_tokens, proj_dim].
// img_w and img_h must be positive multiples of (patch_size * n_merge).
// Returns number of output visual tokens (>0) on success, or negative errno on error.
int tripi_vision_encode_ctx(
    TriPiVisionCtx *ctx,
    const TriPiVisSpec *spec,
    const float *img_chw,
    int img_w,
    int img_h,
    float *out_embeds,
    int max_out_tokens
);

int tripi_vision_encode(
    const TriPiVisSpec *spec,
    const float *img_chw,
    int img_w,
    int img_h,
    float *out_embeds,
    int max_out_tokens
);

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC visibility pop
#endif

#ifdef __cplusplus
}
#endif
