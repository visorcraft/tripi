/*
 * tripi_anima.h - Shared contract for Anima-Gem-2.9B Text-to-Image pipeline.
 *
 * Components:
 *   - HF tokenizer.json loader (Qwen2/3 byte-level BPE & T5 Unigram SentencePiece)
 *   - Qwen3-0.6B text encoder + 6-layer AnimaLLMAdapter (tripi_anima_text.c)
 *   - Wan 2.1 AutoencoderKLWan T=1 2D-collapsed VAE decoder (tripi_anima_vae.c)
 *   - 40-layer CosmosTransformer3DModel DiT + samplers + NPU/GPU (tripi_anima_dit.c)
 */
#ifndef TRIPI_ANIMA_H
#define TRIPI_ANIMA_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define TRIPI_ANIMA_TEXT_SEQ_LEN    512
#define TRIPI_ANIMA_TEXT_DIM        1024
#define TRIPI_ANIMA_LATENT_CHANNELS 16
#define TRIPI_ANIMA_VAE_SCALE       8

typedef enum {
    TRIPI_ANIMA_SAMPLER_EULER   = 0,
    TRIPI_ANIMA_SAMPLER_DPMPP2M = 1,
} TriPiAnimaSampler;

typedef enum {
    TRIPI_ANIMA_QUANT_Q8   = 0,  /* Q8_0 (W8A8) - default high quality */
    TRIPI_ANIMA_QUANT_Q4   = 1,  /* Q4_t (W4A8) - compact */
    TRIPI_ANIMA_QUANT_BF16 = 2,  /* BF16 reference */
} TriPiAnimaQuant;

typedef struct {
    const char        *prompt;
    const char        *negative_prompt;
    int                width;           /* Output width (divisible by 16, default 512) */
    int                height;          /* Output height (divisible by 16, default 512) */
    int                steps;           /* Denoising steps (default 28) */
    float              cfg_scale;       /* Classifier-free guidance scale (default 4.5) */
    float              shift;           /* FlowMatch time shift (default 3.0) */
    uint64_t           seed;            /* PRNG seed for initial noise (default 42) */
    TriPiAnimaSampler  sampler;         /* EULER or DPMPP2M */
    TriPiAnimaQuant    quant;           /* Q8, Q4, or BF16 */
    float              teacache_thresh; /* 0.0 = off (default), >0 enables TeaCache */
    bool               use_npu;         /* Enable Zhouyi V3 NPU acceleration */
    bool               use_gpu;         /* Enable Mali-G720 GPU FP16 attention */
    bool               vae_tiling;      /* Enable spatial VAE tiling for lower peak RAM */
    int                n_threads;       /* 0 = auto */
    const char        *dit_path;        /* Optional override for DiT .safetensors */
    const char        *npu_pack_dir;    /* Optional override for packed NPU/TNPU dir */
} TriPiAnimaGenConfig;

typedef struct {
    double   text_encode_ms;
    double   dit_total_ms;
    double   dit_step_avg_ms;
    double   vae_decode_ms;
    double   png_encode_ms;
    double   total_ms;
    int      steps_executed;
    int      teacache_skipped_steps;
    uint64_t npu_jobs;
    uint64_t npu_fallbacks;
    uint64_t gpu_dispatches;
    size_t   peak_rss_bytes;
} TriPiAnimaStats;

/* Populate config with recommended Anima-Gem-2.9B defaults. */
void tripi_anima_config_default(TriPiAnimaGenConfig *cfg);

/* Detect whether path is an Anima model directory or Anima .safetensors checkpoint. */
bool tripi_anima_is_model_dir(const char *path);

/* =========================================================================
 * 1. HuggingFace tokenizer.json Loader (Qwen2/3 BPE & T5 Unigram SPM)
 * ========================================================================= */

typedef struct TriPiHfTokenizer TriPiHfTokenizer;

TriPiHfTokenizer *tripi_hf_tok_load(const char *tokenizer_json_path, char *err, size_t err_cap);
void              tripi_hf_tok_free(TriPiHfTokenizer *tok);
int32_t           tripi_hf_tok_vocab_size(const TriPiHfTokenizer *tok);
int32_t           tripi_hf_tok_eos_id(const TriPiHfTokenizer *tok);
int32_t           tripi_hf_tok_pad_id(const TriPiHfTokenizer *tok);

/* Encode UTF-8 text into token IDs (matches HuggingFace PreTrainedTokenizerFast
 * with truncation=True, max_length=max_ids, add_special_tokens=True).
 * Returns number of tokens written, or -1 on error. */
int32_t tripi_hf_tok_encode(
    const TriPiHfTokenizer *tok,
    const char *text,
    size_t text_len,
    int32_t *out_ids,
    int32_t max_ids
);

/* =========================================================================
 * 2. Text Encoder (Qwen3-0.6B + 6-layer AnimaLLMAdapter)
 * ========================================================================= */

typedef struct TriPiAnimaTextEncoder TriPiAnimaTextEncoder;

/* Load Qwen3-0.6B, Qwen3/T5 tokenizers, and 6-layer AnimaLLMAdapter from
 * model_dir (supports both Anima-Gem-2.9B-v2.safetensors net.llm_adapter.*
 * and diffusers_merged/llm_adapter/diffusion_pytorch_model.safetensors). */
TriPiAnimaTextEncoder *tripi_anima_text_load(
    const char *model_dir,
    const char *dit_path_override,
    int n_threads,
    char *err,
    size_t err_cap
);
void tripi_anima_text_free(TriPiAnimaTextEncoder *enc);

/* Encode a prompt into [512, 1024] float32 embeddings (zero-padded to 512;
 * empty/whitespace-only prompt returns exact zeros, matching pipeline.py).
 * out_n_tokens (optional) receives the unpadded T5 token count.
 * Returns 0 on success, -1 on error. */
int tripi_anima_text_encode(
    TriPiAnimaTextEncoder *enc,
    const char *prompt,
    float *out_embeds_512x1024,
    int *out_n_tokens,
    char *err,
    size_t err_cap
);

/* Low-level forward passes for unit/numerical parity verification. */
int tripi_anima_qwen3_forward(
    TriPiAnimaTextEncoder *enc,
    const int32_t *input_ids,
    int n_tokens,
    float *out_hidden_Nx1024
);

int tripi_anima_adapter_forward(
    TriPiAnimaTextEncoder *enc,
    const float *qwen_hidden_Sx1024,
    int n_src_tokens,
    const int32_t *t5_ids,
    int n_tgt_tokens,
    float *out_adapted_Tx1024
);

const TriPiHfTokenizer *tripi_anima_text_qwen_tok(const TriPiAnimaTextEncoder *enc);
const TriPiHfTokenizer *tripi_anima_text_t5_tok(const TriPiAnimaTextEncoder *enc);

/* =========================================================================
 * 3. Wan 2.1 AutoencoderKLWan T=1 2D-Collapsed VAE Decoder
 * ========================================================================= */

typedef struct TriPiAnimaVae TriPiAnimaVae;

/* Load Wan 2.1 16-channel VAE decoder from a .safetensors file or model_dir. */
TriPiAnimaVae *tripi_anima_vae_load(
    const char *path,
    int n_threads,
    char *err,
    size_t err_cap
);
void tripi_anima_vae_free(TriPiAnimaVae *vae);

/* Decode [16, lat_h, lat_w] float32 latents (CHW) into an [8*lat_h, 8*lat_w] RGB image.
 *   unscale_latents: if true, applies latents = latents * latents_std + latents_mean
 *                    (matches pipeline.py: latents / (1/std) + mean).
 *   use_tiling:      if true, uses overlapping spatial tiles for lower peak RAM.
 *   out_rgb_f32:     optional [3, 8*lat_h, 8*lat_w] CHW float32 clamped to [-1, 1].
 *   out_rgb_u8:      optional [8*lat_h, 8*lat_w, 3] HWC uint8 in [0, 255].
 * Returns 0 on success, -1 on error. */
int tripi_anima_vae_decode(
    TriPiAnimaVae *vae,
    const float *latents_16xHxW,
    int lat_h,
    int lat_w,
    bool unscale_latents,
    bool use_tiling,
    float *out_rgb_f32,
    uint8_t *out_rgb_u8,
    char *err,
    size_t err_cap
);

/* =========================================================================
 * 4. 40-Layer CosmosTransformer3DModel DiT & End-to-End Generation
 *    (Implemented in csrc/tripi_anima_dit.c)
 * ========================================================================= */

typedef struct TriPiAnimaDit TriPiAnimaDit;

TriPiAnimaDit *tripi_anima_dit_load(
    const char *model_dir,
    const TriPiAnimaGenConfig *cfg,
    char *err,
    size_t err_cap
);
void tripi_anima_dit_free(TriPiAnimaDit *dit);

int tripi_anima_dit_denoise(
    TriPiAnimaDit *dit,
    const float *cond_512x1024,
    const float *uncond_512x1024,
    const TriPiAnimaGenConfig *cfg,
    float *out_latents_16xHxW,
    TriPiAnimaStats *stats,
    char *err,
    size_t err_cap
);

/* End-to-end Text -> DiT -> Wan VAE -> RGB u8 buffer (caller frees *out_rgb_u8). */
int tripi_anima_generate(
    const char *model_dir,
    const TriPiAnimaGenConfig *cfg,
    uint8_t **out_rgb_u8,
    int *out_w,
    int *out_h,
    TriPiAnimaStats *stats,
    char *err,
    size_t err_cap
);

/* End-to-end Text -> DiT -> Wan VAE -> PNG byte buffer (caller frees *out_png). */
int tripi_anima_generate_png(
    const char *model_dir,
    const TriPiAnimaGenConfig *cfg,
    uint8_t **out_png,
    size_t *out_png_len,
    TriPiAnimaStats *stats,
    char *err,
    size_t err_cap
);

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_ANIMA_H */
