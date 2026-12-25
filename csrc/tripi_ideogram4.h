/*
 * tripi_ideogram4.h - Native C11 Inference Engine for Ideogram 4 (9.3B Single-Stream DiT).
 *
 * Matches the Apache 2.0 upstream inference specification (github.com/ideogram-oss/ideogram4):
 *   - 34-layer single-stream Ideogram4Transformer (emb_dim=4608, num_heads=18, head_dim=256,
 *     intermediate=12288 SwiGLU MLP, adaln_dim=512, QK-RMSNorm, 3D interleaved MRoPE with
 *     rope_theta=5,000,000 and mrope_section=(24, 20, 20))
 *   - 13-layer Qwen3-VL-8B-Instruct hidden-state feature concatenation & projection
 *     (layers = {0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 35})
 *   - Weight loaders: Safetensors (single/sharded), FP8 E4M3FN (per-row float32 scale),
 *     bitsandbytes NF4 (4-bit NormalFloat LUT + blockwise absmax), BF16, F16, F32, GGUF v2/v3
 *   - Euler flow-matching sampler with resolution-aware logit-normal schedule,
 *     asymmetric CFG (optional unconditional transformer), and TeaCache step skipping
 *   - FLUX.2 32-channel KL VAE decoder + 128-ch latent norm + 2x2 patchify/unpatchify
 *   - Zero-dependency PNG export via tripi_png.h
 */
#ifndef TRIPI_IDEOGRAM4_H
#define TRIPI_IDEOGRAM4_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * 1. Architecture Constants & Indicators (ideogram4/constants.py)
 * ========================================================================= */

#define TRIPI_I4_DEFAULT_EMB_DIM          4608
#define TRIPI_I4_DEFAULT_NUM_LAYERS       34
#define TRIPI_I4_DEFAULT_NUM_HEADS        18
#define TRIPI_I4_DEFAULT_HEAD_DIM         256
#define TRIPI_I4_DEFAULT_INTERMEDIATE     12288
#define TRIPI_I4_DEFAULT_ADALN_DIM        512
#define TRIPI_I4_DEFAULT_AE_CHANNELS      32
#define TRIPI_I4_DEFAULT_PATCH_SIZE       2
#define TRIPI_I4_DEFAULT_IN_CHANNELS      128  /* 32 * 2^2 */
#define TRIPI_I4_DEFAULT_AE_SCALE         8
#define TRIPI_I4_DEFAULT_QWEN_DIM         4096
#define TRIPI_I4_NUM_ACTIVATION_LAYERS    13
#define TRIPI_I4_DEFAULT_LLM_DIM          (TRIPI_I4_DEFAULT_QWEN_DIM * TRIPI_I4_NUM_ACTIVATION_LAYERS)
#define TRIPI_I4_DEFAULT_ROPE_THETA       5000000.0
#define TRIPI_I4_DEFAULT_MAX_TEXT_TOKENS  2048

#define TRIPI_I4_INDICATOR_PADDING        (-1)
#define TRIPI_I4_INDICATOR_IMAGE          2
#define TRIPI_I4_INDICATOR_LLM            3
#define TRIPI_I4_IMAGE_POSITION_OFFSET    65536

/* Typed status code returned when required runtime assets (e.g. text encoder /
 * tokenizer) are unavailable and synthetic conditioning is not enabled. */
#define TRIPI_I4_ERR_UNSUPPORTED          (-2)

/* Qwen3-VL-8B-Instruct intermediate layers tapped for conditioning. */
extern const int TRIPI_I4_QWEN3_VL_LAYERS[TRIPI_I4_NUM_ACTIVATION_LAYERS];

/* Exact 128-channel latent denormalization constants (ideogram4/latent_norm.py). */
extern const float TRIPI_I4_LATENT_SHIFT[128];
extern const float TRIPI_I4_LATENT_SCALE[128];

/* Exact bitsandbytes 4-bit NormalFloat (NF4) 16-entry codebook. */
extern const float TRIPI_I4_NF4_LUT[16];

/* =========================================================================
 * 2. Configuration & Statistics Structs
 * ========================================================================= */

typedef enum {
    TRIPI_I4_DTYPE_F32     = 0,
    TRIPI_I4_DTYPE_F16     = 1,
    TRIPI_I4_DTYPE_BF16    = 2,
    TRIPI_I4_DTYPE_FP8_E4M3 = 3,
    TRIPI_I4_DTYPE_NF4     = 4,
    TRIPI_I4_DTYPE_Q8_0    = 5,
    TRIPI_I4_DTYPE_Q4_0    = 6,
} TriPiI4WeightDtype;

typedef enum {
    TRIPI_I4_PRESET_DEFAULT_20 = 0,  /* V4_DEFAULT_20: 20 steps, mu=0.0, std=1.75 */
    TRIPI_I4_PRESET_QUALITY_48 = 1,  /* V4_QUALITY_48: 48 steps, mu=0.0, std=1.50 */
    TRIPI_I4_PRESET_TURBO_12   = 2,  /* V4_TURBO_12:   12 steps, mu=0.5, std=1.75 */
} TriPiI4Preset;

typedef struct {
    int    emb_dim;
    int    num_layers;
    int    num_heads;
    int    intermediate_size;
    int    adaln_dim;
    int    in_channels;           /* ae_channels * patch_size * patch_size */
    int    ae_channels;           /* 32 for FLUX.2 KL VAE */
    int    patch_size;            /* 2 */
    int    ae_scale_factor;       /* 8 */
    int    llm_features_dim;      /* qwen_hidden * num_activation_layers */
    int    qwen_hidden_size;      /* 4096 */
    int    num_activation_layers; /* 13 */
    double rope_theta;            /* 5000000.0 */
    int    mrope_section[3];      /* {24, 20, 20} */
    float  norm_eps;              /* 1e-5f */
    int    max_text_tokens;       /* 2048 */
    /* VAE decoder architecture (FLUX.2 KL AutoEncoder) */
    int    vae_ch;                /* 128 */
    int    vae_ch_mult[4];        /* {1, 2, 4, 4} */
    int    vae_num_res_blocks;    /* 2 */
    int    vae_num_groups;        /* 32 */
} TriPiIdeogram4Config;

typedef struct {
    double mean;        /* Logit-normal mean (resolution-adjusted) */
    double std;         /* Logit-normal stddev */
    double logsnr_min;  /* Default -15.0 */
    double logsnr_max;  /* Default  18.0 */
} TriPiI4Schedule;

typedef struct {
    int           width;              /* Output width (divisible by patch_size*ae_scale, default 1024) */
    int           height;             /* Output height (divisible by patch_size*ae_scale, default 1024) */
    int           num_steps;          /* Denoising steps (default 20) */
    float         guidance_scale;     /* Default CFG scale if guidance_schedule == NULL (default 7.0) */
    const float  *guidance_schedule;  /* Optional [num_steps] in loop-index order (0 = final polish) */
    double        mu;                 /* Known logit-normal mean at 512x512 (default 0.0) */
    double        std;                /* Logit-normal stddev (default 1.75) */
    double        logsnr_min;         /* Default -15.0 */
    double        logsnr_max;         /* Default  18.0 */
    uint64_t      seed;               /* Deterministic PRNG seed (default 42) */
    float         teacache_thresh;    /* 0.0 = disabled, >0 enables TeaCache relative-L1 skip gating */
    int           n_threads;          /* 0 = auto */
    /* Optional img2img & masked latent conditioning (NULL/0 = txt2img default): */
    const float  *init_rgb_chw;       /* Optional [3, height, width] [-1,1] RGB image to encode via FLUX.2 VAE */
    const float  *init_latents;       /* Optional pre-encoded normalized [ae_ch, lat_h, lat_w] latents */
    const float  *latent_mask;        /* Optional [lat_h, lat_w] mask in [0=preserve, 1=replace] */
    float         strength;           /* Denoising strength in (0, 1] when conditioning set (<=0 -> 1.0) */
} TriPiIdeogram4GenConfig;

typedef struct {
    double   dit_total_ms;
    double   dit_step_avg_ms;
    double   vae_decode_ms;
    double   png_encode_ms;
    double   total_ms;
    int      steps_executed;
    int      teacache_skipped_steps;
    size_t   weight_bytes;
} TriPiIdeogram4Stats;

/* Populate Ideogram 4 9.3B DiT + FLUX.2 VAE defaults. */
void tripi_i4_config_default(TriPiIdeogram4Config *cfg);

/* Populate generation defaults for a named upstream preset. */
void tripi_i4_gen_config_preset(TriPiIdeogram4GenConfig *gcfg, TriPiI4Preset preset);

/* =========================================================================
 * 3. Low-Level Dequantization Primitives (FP8 E4M3FN, NF4, BF16, F16)
 * ========================================================================= */

/* Decode a single IEEE/OCP FP8 E4M3FN byte to float32 (max normal = 448.0, 0x7F/0xFF = NaN). */
float tripi_i4_fp8_e4m3fn_to_f32(uint8_t bits);

/* Encode float32 to FP8 E4M3FN (round-to-nearest-even, clamped to [-448, 448]). */
uint8_t tripi_i4_f32_to_fp8_e4m3fn(float x);

/* Decode a row-scaled FP8 E4M3FN matrix [rows, cols] -> float32 [rows, cols].
 * row_scales may be NULL (treated as 1.0f). */
void tripi_i4_dequant_fp8_e4m3fn(
    const uint8_t *src,
    const float *row_scales,
    int rows,
    int cols,
    float *dst
);

/* Decode bitsandbytes packed NF4 bytes (2 nibbles/byte, high nibble first)
 * with blockwise absmax scales into float32 [n_elems].
 *   blocksize: elements per absmax block (typically 64).
 *   nested_absmax / nested_quant_map / nested_offset: optional double-quantization
 *   parameters (pass NULL / 0 when compress_statistics=False). */
void tripi_i4_dequant_nf4(
    const uint8_t *packed,
    const float *absmax,
    int n_elems,
    int blocksize,
    float *dst
);

/* Portable IEEE 754 F16 / BF16 conversions. */
float    tripi_i4_f16_to_f32(uint16_t bits);
uint16_t tripi_i4_f32_to_f16(float x);
float    tripi_i4_bf16_to_f32(uint16_t bits);
uint16_t tripi_i4_f32_to_bf16(float x);

/* =========================================================================
 * 4. Text Conditioning, 3D MRoPE, Patchify/Unpatchify, and Scheduler Math
 * ========================================================================= */

/* Concatenate 13 Qwen3-VL intermediate layer hidden states in exact upstream order:
 *   layer_states[k] has shape [seq_len, qwen_hidden] for k in 0..num_layers-1.
 *   Output has shape [seq_len, qwen_hidden * num_layers] with layout (L, H, K)
 *   matching torch.stack(selected, 0).permute(1, 2, 3, 0).reshape(B, L, -1).
 *   Tokens where indicator[l] != TRIPI_I4_INDICATOR_LLM are zeroed (if indicator != NULL). */
void tripi_i4_concat_qwen3_layers(
    const float *const *layer_states,
    int num_layers,
    int seq_len,
    int qwen_hidden,
    const int32_t *indicator,
    float *out_features
);

/* Compute interleaved 3D MRoPE cos/sin tables for a sequence of 3D position_ids.
 *   position_ids: [seq_len, 3] (t, h, w)
 *   out_cos, out_sin: [seq_len, head_dim] float32 (second half duplicates first half). */
void tripi_i4_mrope_compute(
    const int32_t *position_ids,
    int seq_len,
    int head_dim,
    double rope_theta,
    const int mrope_section[3],
    float *out_cos,
    float *out_sin
);

/* Apply half-split rotary positional embedding in-place to Q or K [num_heads, seq_len, head_dim]. */
void tripi_i4_apply_rope_inplace(
    float *qk,
    int num_heads,
    int seq_len,
    int head_dim,
    const float *cos_tbl,
    const float *sin_tbl
);

/* Build single-stream [text_tokens, image_tokens] position_ids [L, 3], segment_ids [L],
 * and indicator [L] arrays matching Ideogram4Pipeline._build_inputs(). */
void tripi_i4_build_sequence_meta(
    int num_text_tokens,
    int grid_h,
    int grid_w,
    int32_t *out_position_ids,
    int32_t *out_segment_ids,
    int32_t *out_indicator
);

/* 2x2 latent patchify: [ae_ch, grid_h*patch, grid_w*patch] -> [grid_h*grid_w, ae_ch*patch*patch]. */
void tripi_i4_latent_patchify(
    const float *latent_chw,
    int ae_ch,
    int grid_h,
    int grid_w,
    int patch_size,
    float *out_tokens
);

/* 2x2 latent unpatchify: [grid_h*grid_w, ae_ch*patch*patch] -> [ae_ch, grid_h*patch, grid_w*patch].
 * If apply_latent_norm is true and ae_ch*patch*patch == 128, applies
 * z = z * TRIPI_I4_LATENT_SCALE + TRIPI_I4_LATENT_SHIFT before unpatching. */
void tripi_i4_latent_unpatchify(
    const float *tokens,
    int ae_ch,
    int grid_h,
    int grid_w,
    int patch_size,
    bool apply_latent_norm,
    float *out_latent_chw
);

/* Resolution-aware logit-normal schedule (ideogram4/scheduler.py). */
TriPiI4Schedule tripi_i4_schedule_for_resolution(
    int height,
    int width,
    double known_mean,
    double std,
    double logsnr_min,
    double logsnr_max
);

/* Evaluate logit-normal schedule at u in [0, 1]. */
float tripi_i4_schedule_eval(const TriPiI4Schedule *sched, double u);

/* Single Euler flow-matching step with asymmetric CFG:
 *   v = gw * pos_v + (1 - gw) * neg_v
 *   z = z + v * (s_val - t_val) */
void tripi_i4_euler_cfg_step(
    float *z,
    const float *pos_v,
    const float *neg_v,
    int n_elems,
    float guidance_scale,
    float t_val,
    float s_val
);

/* TeaCache step-skipping decision state. */
typedef struct {
    float  threshold;
    float  accum_rel_l1;
    bool   has_prev;
    int    dim;
    float *prev_sig;
    float *cached_v;
    int    cached_v_elems;
} TriPiI4TeaCache;

int  tripi_i4_teacache_init(TriPiI4TeaCache *tc, float threshold, int sig_dim, int v_elems);
void tripi_i4_teacache_free(TriPiI4TeaCache *tc);
void tripi_i4_teacache_reset(TriPiI4TeaCache *tc);
/* Returns true if current step can be skipped (reusing cached_v), false if full DiT must run. */
bool tripi_i4_teacache_should_skip(
    TriPiI4TeaCache *tc,
    const float *cur_sig,
    int step_idx,
    int num_steps
);
void tripi_i4_teacache_update(TriPiI4TeaCache *tc, const float *cur_sig, const float *v);

/* =========================================================================
 * 5. Ideogram4Transformer, FLUX.2 VAE Decoder, and Full Pipeline
 * ========================================================================= */

typedef struct TriPiIdeogram4Dit TriPiIdeogram4Dit;
typedef struct TriPiIdeogram4Vae TriPiIdeogram4Vae;
typedef struct TriPiIdeogram4    TriPiIdeogram4;

/* Create an Ideogram4Transformer initialized with deterministic synthetic weights
 * (intended for unit testing and architecture verification; never shipped as real weights). */
TriPiIdeogram4Dit *tripi_i4_dit_create_synthetic(
    const TriPiIdeogram4Config *cfg,
    uint64_t seed,
    int n_threads,
    char *err,
    size_t err_cap
);

/* Load Ideogram4Transformer from a Safetensors file/directory (FP8/NF4/BF16/F16/F32)
 * or GGUF v2/v3 file. */
TriPiIdeogram4Dit *tripi_i4_dit_load(
    const char *path,
    const TriPiIdeogram4Config *cfg,
    int n_threads,
    char *err,
    size_t err_cap
);
void tripi_i4_dit_free(TriPiIdeogram4Dit *dit);

/* Single forward pass of Ideogram4TransformerBlock (exposed for unit testing).
 *   x: [seq_len, emb_dim] (updated in-place into out_x [seq_len, emb_dim]).
 *   adaln_input: [adaln_dim]. */
int tripi_i4_dit_block_forward(
    const TriPiIdeogram4Dit *dit,
    int layer_idx,
    const float *x,
    int seq_len,
    const int32_t *segment_ids,
    const float *cos_tbl,
    const float *sin_tbl,
    const float *adaln_input,
    float *out_x
);

/* Full Ideogram4Transformer forward pass returning velocity prediction [seq_len, in_channels].
 *   llm_features: [seq_len, llm_features_dim] (may be NULL if all tokens are image tokens).
 *   x: [seq_len, in_channels].
 *   t_scalar: flow-matching time in [0, 1].
 *   position_ids: [seq_len, 3], segment_ids: [seq_len], indicator: [seq_len]. */
int tripi_i4_dit_forward(
    const TriPiIdeogram4Dit *dit,
    const float *llm_features,
    const float *x,
    int seq_len,
    float t_scalar,
    const int32_t *position_ids,
    const int32_t *segment_ids,
    const int32_t *indicator,
    float *out_velocity
);

/* Create FLUX.2 32-ch KL VAE decoder with synthetic weights (for unit testing). */
TriPiIdeogram4Vae *tripi_i4_vae_create_synthetic(
    const TriPiIdeogram4Config *cfg,
    uint64_t seed,
    int n_threads,
    char *err,
    size_t err_cap
);

/* Load FLUX.2 32-ch KL VAE (decoder + encoder when present) from diffusers or native Safetensors file. */
TriPiIdeogram4Vae *tripi_i4_vae_load(
    const char *path,
    const TriPiIdeogram4Config *cfg,
    int n_threads,
    char *err,
    size_t err_cap
);

/* Load FLUX.2 32-ch KL VAE with explicit encoder requirement.
 * If require_encoder is true, fails closed with a clear diagnostic when the
 * checkpoint omits encoder.* / quant_conv.* weights. */
TriPiIdeogram4Vae *tripi_i4_vae_load_ex(
    const char *path,
    const TriPiIdeogram4Config *cfg,
    int n_threads,
    bool require_encoder,
    char *err,
    size_t err_cap
);

void tripi_i4_vae_free(TriPiIdeogram4Vae *vae);

/* Query whether encoder.* + quant_conv.* weights / bn stats are loaded. */
bool tripi_i4_vae_has_encoder(const TriPiIdeogram4Vae *vae);
bool tripi_i4_vae_has_bn(const TriPiIdeogram4Vae *vae);

/* Encode [3, height, width] CHW float32 RGB in [-1, 1] into raw posterior mean mu
 * [ae_ch, height/8, width/8] CHW float32 (first ae_ch channels of 2*ae_ch quant_conv output).
 * Fails closed with a clear diagnostic if encoder weights are absent or dims invalid. */
int tripi_i4_vae_encode(
    const TriPiIdeogram4Vae *vae,
    const float *rgb_chw_f32,
    int height,
    int width,
    float *out_latents_chw,
    char *err,
    size_t err_cap
);

/* Patchify [ae_ch, lat_h, lat_w] -> [grid_h*grid_w, in_channels] AND normalize via
 * AutoencoderKLFlux2 bn.running_mean / sqrt(bn.running_var + 1e-4) (or fallback 128-ch norm). */
int tripi_i4_vae_normalize_latents(
    const TriPiIdeogram4Vae *vae,
    const float *latents_chw,
    int lat_h,
    int lat_w,
    float *out_tokens
);

/* Exact inverse of tripi_i4_vae_normalize_latents: denormalize & unpatchify
 * [grid_h*grid_w, in_channels] -> [ae_ch, lat_h, lat_w]. */
int tripi_i4_vae_denormalize_latents(
    const TriPiIdeogram4Vae *vae,
    const float *tokens,
    int grid_h,
    int grid_w,
    float *out_latents_chw
);

/* Normalize / denormalize [ae_ch, lat_h, lat_w] directly in CHW layout using the exact
 * 2x2-patched 128-ch bn.running_mean / sqrt(bn.running_var + 1e-4) (or fallback shift/scale). */
int tripi_i4_vae_norm_latents_chw(
    const TriPiIdeogram4Vae *vae,
    const float *latents_in_chw,
    int lat_h,
    int lat_w,
    float *latents_out_chw
);

int tripi_i4_vae_denorm_latents_chw(
    const TriPiIdeogram4Vae *vae,
    const float *latents_in_chw,
    int lat_h,
    int lat_w,
    float *latents_out_chw
);

/* Decode [ae_ch, lat_h, lat_w] float32 latents into RGB [8*lat_h, 8*lat_w].
 *   out_rgb_f32: optional [3, 8*lat_h, 8*lat_w] CHW float32 clamped to [-1, 1].
 *   out_rgb_u8:  optional [8*lat_h, 8*lat_w, 3] HWC uint8 in [0, 255]. */
int tripi_i4_vae_decode(
    const TriPiIdeogram4Vae *vae,
    const float *latents_chw,
    int lat_h,
    int lat_w,
    float *out_rgb_f32,
    uint8_t *out_rgb_u8,
    char *err,
    size_t err_cap
);

/* High-level pipeline handle combining conditional DiT, optional unconditional DiT, and VAE. */
TriPiIdeogram4 *tripi_i4_pipeline_create(
    const TriPiIdeogram4Config *cfg,
    TriPiIdeogram4Dit *cond_dit,
    TriPiIdeogram4Dit *uncond_dit, /* Optional: if NULL, asymmetric CFG reuses cond_dit */
    TriPiIdeogram4Vae *vae
);

/* Return true if path is an Ideogram 4 diffusers-layout model directory
 * (containing ideogram4_config.json or transformer/ + vae/diffusion_pytorch_model.safetensors). */
bool tripi_i4_is_model_dir(const char *path);

/* Load TriPiIdeogram4Config from model_dir/ideogram4_config.json (or transformer/config.json),
 * starting from tripi_i4_config_default(). Returns 0 if config loaded or defaulted cleanly, <0 on error. */
int tripi_i4_config_from_dir(const char *model_dir, TriPiIdeogram4Config *cfg);

/* Load full pipeline from a diffusers-layout model directory containing
 * transformer/, optional unconditional_transformer/, and vae/. */
TriPiIdeogram4 *tripi_i4_pipeline_load(
    const char *model_dir,
    const TriPiIdeogram4Config *cfg, /* Optional: NULL auto-loads config from dir or uses 9.3B spec */
    int n_threads,
    char *err,
    size_t err_cap
);

void tripi_i4_pipeline_free(TriPiIdeogram4 *pipe);

/* High-level one-shot text-to-image PNG generation from a model directory and text prompt.
 * Loads pipeline (auto-reading config JSON if present), synthesizes prompt conditioning features,
 * runs Euler flow-matching + FLUX.2 VAE decode + PNG encode, and frees pipeline resources. */
int tripi_i4_generate_png(
    const char *model_dir,
    const char *prompt,
    const TriPiIdeogram4GenConfig *gcfg,
    uint8_t **out_png,
    size_t *out_png_len,
    TriPiIdeogram4Stats *stats,
    char *err,
    size_t err_cap
);

/* Run Euler flow-matching denoising + latent unpatchify + FLUX.2 VAE decode.
 *   text_features: [num_text_tokens, llm_features_dim] float32 (from Qwen3-VL 13-layer tap).
 *   out_rgb_u8: caller-freed [height, width, 3] HWC uint8 buffer. */
int tripi_i4_generate_from_features(
    const TriPiIdeogram4 *pipe,
    const float *text_features,
    int num_text_tokens,
    const TriPiIdeogram4GenConfig *gcfg,
    uint8_t **out_rgb_u8,
    int *out_w,
    int *out_h,
    TriPiIdeogram4Stats *stats,
    char *err,
    size_t err_cap
);

/* Same as tripi_i4_generate_from_features, plus zero-dependency PNG encoding via tripi_png.h. */
int tripi_i4_generate_png_from_features(
    const TriPiIdeogram4 *pipe,
    const float *text_features,
    int num_text_tokens,
    const TriPiIdeogram4GenConfig *gcfg,
    uint8_t **out_png,
    size_t *out_png_len,
    TriPiIdeogram4Stats *stats,
    char *err,
    size_t err_cap
);

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_IDEOGRAM4_H */
