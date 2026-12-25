/*
 * tripi_anima_dit.h - 40-Layer CosmosTransformer3DModel DiT Engine for Anima-Gem-2.9B.
 *
 * Pure GNU C11 implementation supporting:
 *   - Anima-Gem-2.9B-v2.safetensors (net.*), community Anima-2.9B .safetensors,
 *     and diffusers_merged/transformer/ checkpoints
 *   - Q8_0 (W8A8, ~2.6 GB), Q4_t (W4A8, ~1.3 GB), and BF16 reference paths
 *   - Batched CFG (B=2), precomputed & cached cross-attention K/V, bidirectional
 *     tiled Flash-Attention (Mali-G720 Vulkan FP16 + ARMv9.2 NEON fallback)
 *   - Optional Zhouyi V3 Direct-C NPU 3-Way N-split acceleration (TNPU0005)
 *   - FlowMatchEulerDiscreteScheduler (shift=3.0), DPM++ 2M, and opt-in TeaCache
 */
#ifndef TRIPI_ANIMA_DIT_H
#define TRIPI_ANIMA_DIT_H

#include <stddef.h>
#include <stdint.h>

#include "tripi_anima.h"

#ifdef __cplusplus
extern "C" {
#endif

#define TRIPI_ANIMA_NUM_LAYERS     40
#define TRIPI_ANIMA_HIDDEN_SIZE    2048
#define TRIPI_ANIMA_FF_SIZE        8192
#define TRIPI_ANIMA_NUM_HEADS      16
#define TRIPI_ANIMA_HEAD_DIM       128
#define TRIPI_ANIMA_ADALN_DIM      256
#define TRIPI_ANIMA_IN_CHANNELS    16
#define TRIPI_ANIMA_OUT_CHANNELS   16
#define TRIPI_ANIMA_PATCH_H        2
#define TRIPI_ANIMA_PATCH_W        2

typedef struct {
    int   width;            /* Output image width (divisible by 16, e.g. 512 or 896) */
    int   height;           /* Output image height (divisible by 16, e.g. 512 or 1152) */
    int   steps;            /* Denoising steps (default 28) */
    float cfg_scale;        /* Classifier-free guidance scale (default 4.5) */
    float shift;            /* FlowMatch shift (default 3.0) */
    int   sampler;          /* TRIPI_ANIMA_SAMPLER_* */
    float teacache_thresh;  /* 0.0 = disabled (exact parity) */
    uint64_t seed;          /* PRNG seed (used if latents_io == NULL or init_noise != 0) */
    int   init_noise;       /* If non-zero, fill latents_io with deterministic N(0,1) */
    void (*progress_cb)(int step, int total_steps, double step_ms, void *user);
    void *progress_user;
    /* Optional img2img & masked latent blending (NULL/0 = txt2img default): */
    const float *init_latents; /* [16, height/8, width/8] normalized source latent z_orig */
    const float *latent_mask;  /* [height/8, width/8] mask in [0=preserve, 1=replace] */
    float        strength;     /* Denoising strength in (0, 1] when init_latents != NULL (<=0 -> 1.0) */
} TriPiAnimaDitParams;

typedef struct {
    int      steps_run;
    int      teacache_skips;
    double   kv_cache_ms;
    double   denoise_total_ms;
    double   step_avg_ms;
    double   self_attn_ms;
    double   cross_attn_ms;
    double   gemm_ms;
    uint64_t npu_jobs;
    uint64_t npu_fallbacks;
    uint64_t gpu_attn_dispatches;
    uint64_t weight_bytes;
    uint64_t npu_wbuf_bytes;
    int      using_npu;
    int      using_gpu_attn;
    int      quant_mode;
} TriPiAnimaDitStats;

/* Open 40-layer Cosmos DiT from a .safetensors file or model directory.
 * npu_cache_dir: optional directory containing tripi_anima.tnpu + L{l}_{npu,cpu}.bin (NULL = CPU only).
 * spv_dir: optional directory containing valhall_anima_attn.spv for Mali-G720 GPU Flash-Attention. */
TriPiAnimaDit *tripi_anima_dit_open(
    const char *model_path,
    int         quant_mode,
    const char *npu_cache_dir,
    const char *spv_dir,
    char       *err_buf,
    size_t      err_cap
);

void tripi_anima_dit_close(TriPiAnimaDit *dit);

/* Toggle GPU Flash-Attention on/off at runtime (if initialized). */
int  tripi_anima_dit_set_gpu_attn(TriPiAnimaDit *dit, int enable);

/* Single DiT forward pass: latent_in [B, 16, lat_h, lat_w] -> vel_out [B, 16, lat_h, lat_w].
 * ctx_embeds: [B, ctx_len, 1024] FP32. */
int  tripi_anima_dit_forward(
    TriPiAnimaDit *dit,
    const float   *latent_in,
    int            batch_size,
    int            lat_h,
    int            lat_w,
    float          sigma,
    const float   *ctx_embeds,
    int            ctx_len,
    float         *vel_out
);

/* Full multi-step denoising loop with batched CFG (B=2 when cfg_scale > 1.0),
 * precomputed cross-attention K/V cache, FlowMatch Euler or DPM++ 2M, and opt-in TeaCache.
 * latents_io: [16, height/8, width/8] FP32 buffer (initialized from seed if params->init_noise != 0).
 * cond_embeds: [ctx_len, 1024] FP32; uncond_embeds: [ctx_len, 1024] FP32 (or NULL -> all zeros). */
int  tripi_anima_dit_denoise_ex(
    TriPiAnimaDit             *dit,
    const TriPiAnimaDitParams *params,
    const float               *cond_embeds,
    const float               *uncond_embeds,
    int                        ctx_len,
    float                     *latents_io,
    TriPiAnimaDitStats        *stats_out
);

/* Utility: FlowMatch shifted sigma schedule (writes steps + 1 values, sigmas_out[steps] = 0.0f). */
void tripi_anima_flow_sigmas(int steps, float shift, float *sigmas_out);

/* Utility: Compute img2img starting step index in [0, steps-1] for strength in (0, 1]. */
int  tripi_anima_dit_strength_start_step(int steps, float strength);

/* Utility: Apply exact FlowMatch per-step masked latent blending in-place on [16, lat_h, lat_w]:
 *   z_orig_next = (1 - sigma_next) * z_orig + sigma_next * eps   (exact z_orig at sigma_next <= 0)
 *   latents_io  = (1 - m) * z_orig_next + m * latents_io         (bit-exact z_orig_next for m <= 0) */
void tripi_anima_dit_blend_masked_latent(
    const float *z_orig,
    const float *eps,
    float        sigma_next,
    const float *latent_mask,
    int          lat_h,
    int          lat_w,
    float       *latents_io
);

/* Utility: Deterministic Box-Muller N(0,1) noise generator. */
void tripi_anima_randn(uint64_t seed, float *out, size_t n);

/* Utility: Compute Cosmos 3D RoPE cos/sin tables [t_p * h_p * w_p, 128] FP32. */
void tripi_anima_cosmos_rope(int t_p, int h_p, int w_p, float *cos_out, float *sin_out);

/* Query weight memory footprint in bytes (CPU RAM + NPU WBUF). */
uint64_t tripi_anima_dit_weight_bytes(const TriPiAnimaDit *dit);

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_ANIMA_DIT_H */
