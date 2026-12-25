/*
 * tripi_wan21.h - Real Wan 2.1 1.3B Text-to-Video Pipeline (Phase 5E-Video).
 *
 * Strict phase-sequential execution envelope (<= 24 GiB RSS, zero swap on 30 GiB CIX P1):
 *   Stage 1: UMT5-XXL Text Encoder (24L, H=4096, 64h, FF=10240, gated-GELU,
 *            per-layer relative_attention_bias; shard-by-shard BF16 conversion +
 *            on-demand vocab lookup -> ~9.3 GiB RAM) -> encode pos & neg -> UNLOAD/FREE.
 *   Stage 2: WanModel 1.3B 3D DiT (30L, H=1536, 12h, HD=128, FF=8960, patch [1,2,2],
 *            in/out=16, text_dim=4096, freq_dim=256, rms_norm_across_heads, 3D RoPE,
 *            CFG, FlowMatch UniPC/Euler shift=3.0, opt-in TeaCache, cooperative cancel,
 *            BF16 weights in RAM ~2.84 GiB, BFMMLA/NEON via TriPiExecutor) -> UNLOAD/FREE.
 *   Stage 3: Causal 3D AutoencoderKLWan VAE Decoder (csrc/tripi_wan21_vae.{h,c}) -> UNLOAD/FREE.
 *   Stage 4: Container muxing (pure-C11 MJPEG-in-AVI, PNG-sequence, opt-in --allow-ffmpeg-mux).
 *
 * Pure C11; zero abort()/exit() calls.
 */
#ifndef TRIPI_WAN21_H
#define TRIPI_WAN21_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "tripi_video_gen.h"
#include "tripi_wan21_vae.h"

#ifdef __cplusplus
extern "C" {
#endif

#define TRIPI_WAN21_DEFAULT_TEXT_LEN 512

typedef enum {
    TRIPI_WAN21_STAGE_NONE          = 0,
    TRIPI_WAN21_STAGE_UMT5_LOADED   = 1,
    TRIPI_WAN21_STAGE_UMT5_FREED    = 2,
    TRIPI_WAN21_STAGE_DIT_LOADED    = 3,
    TRIPI_WAN21_STAGE_DIT_FREED     = 4,
    TRIPI_WAN21_STAGE_VAE_LOADED    = 5,
    TRIPI_WAN21_STAGE_VAE_FREED     = 6,
} TriPiWan21StageEvent;

/* Optional residency audit observer invoked at every stage load/unload boundary. */
typedef void (*TriPiWan21StageObserverFn)(TriPiWan21StageEvent ev,
                                          uint64_t live_stage1_bytes,
                                          uint64_t live_stage2_bytes,
                                          uint64_t live_stage3_bytes,
                                          void *user);

typedef struct {
    const char               *prompt;
    const char               *negative_prompt;
    uint32_t                  width;            /* Divisible by 16 (default 480) */
    uint32_t                  height;           /* Divisible by 16 (default 320) */
    uint32_t                  n_frames;         /* 1 + 4*k (default 17) */
    uint32_t                  fps;              /* Default 16 */
    uint32_t                  steps;            /* Default 20 */
    float                     cfg_scale;        /* Default 5.0 */
    float                     flow_shift;       /* Default 3.0 */
    uint64_t                  seed;             /* Default 42 */
    bool                      use_unipc;        /* true = UniPC-BH2 (default), false = Euler */
    float                     teacache_thresh;  /* 0.0 = OFF (default), >0 enables TeaCache */
    bool                      vae_tiling;       /* Default true */
    uint32_t                  text_max_len;     /* 0 -> default 512 */
    int                       jpeg_quality;     /* 1..100 for MJPEG-in-AVI (default 85) */
    TriPiVideoContainerFormat format;           /* Default TRIPI_VIDEO_FMT_AVI_MJPEG */
    bool                      allow_ffmpeg_mux; /* Default FALSE (opt-in --allow-ffmpeg-mux) */
    const char               *ffmpeg_bin;       /* Optional override, default "ffmpeg" */
    const char               *output_dir;       /* Optional dir for PNG sequence / temp MP4 */
    int                       n_threads;        /* 0 = auto */
    TriPiVideoMemLimits       mem_limits;
    TriPiVideoCodecPolicy     codec_policy;
    const TriPiVideoCancelToken *cancel;
    TriPiVideoProgressFn      on_progress;
    void                     *progress_ctx;
    TriPiWan21StageObserverFn on_stage;
    void                     *stage_ctx;
} TriPiWan21GenConfig;

typedef struct {
    double   text_encode_ms;
    double   dit_ms;
    double   vae_ms;
    double   mux_ms;
    double   total_ms;
    uint64_t stage1_weight_bytes;
    uint64_t stage2_weight_bytes;
    uint64_t stage3_weight_bytes;
    uint64_t simultaneous_peak_weight_bytes;
    uint64_t peak_rss_stage1_bytes;
    uint64_t peak_rss_stage2_bytes;
    uint64_t peak_rss_stage3_bytes;
    uint32_t steps_executed;
    uint32_t teacache_skipped;
} TriPiWan21Stats;

void tripi_wan21_config_default(TriPiWan21GenConfig *cfg);
bool tripi_wan21_is_model_dir(const char *path);

/* ============================================================================
 * Stage 1: UMT5-XXL Text Encoder (Shard-by-Shard Streaming BF16)
 * ============================================================================ */

typedef struct {
    int   d_model;                        /* 4096 */
    int   d_ff;                           /* 10240 */
    int   d_kv;                           /* 64 */
    int   num_heads;                      /* 64 */
    int   num_layers;                     /* 24 */
    int   vocab_size;                     /* 256384 */
    int   relative_attention_num_buckets; /* 32 */
    int   relative_attention_max_distance;/* 128 */
    float layer_norm_epsilon;             /* 1e-6 */
} TriPiWan21Umt5Config;

typedef struct TriPiWan21Umt5 TriPiWan21Umt5;

TriPiWan21Umt5 *tripi_wan21_umt5_load(const char *model_or_encoder_dir,
                                      const char *tokenizer_dir_opt,
                                      int n_threads,
                                      char *err,
                                      size_t err_cap);
void     tripi_wan21_umt5_free(TriPiWan21Umt5 *enc);
void     tripi_wan21_umt5_get_config(const TriPiWan21Umt5 *enc, TriPiWan21Umt5Config *out);
uint64_t tripi_wan21_umt5_weight_bytes(const TriPiWan21Umt5 *enc);

/* Encode UTF-8 prompt into [max_seq_len, d_model] float32 embeddings (zero-padded past
 * actual token count). out_n_tokens (optional) receives the real token count. */
TriPiVideoError tripi_wan21_umt5_encode(const TriPiWan21Umt5 *enc,
                                        const char *prompt,
                                        int max_seq_len,
                                        const TriPiVideoCancelToken *cancel,
                                        float *out_embeds,
                                        int *out_n_tokens,
                                        char *err,
                                        size_t err_cap);

/* ============================================================================
 * Stage 2: WanModel 1.3B 3D DiT (Exact #157 Schema, 3D RoPE, UniPC/Euler, TeaCache)
 * ============================================================================ */

typedef struct {
    int   num_layers;          /* 30 */
    int   num_attention_heads; /* 12 */
    int   attention_head_dim;  /* 128 -> dim = 1536 */
    int   ffn_dim;             /* 8960 */
    int   patch_t;             /* 1 */
    int   patch_h;             /* 2 */
    int   patch_w;             /* 2 */
    int   in_channels;         /* 16 */
    int   out_channels;        /* 16 */
    int   text_dim;            /* 4096 */
    int   freq_dim;            /* 256 */
    float eps;                 /* 1e-6 */
    float rope_theta;          /* 10000.0 */
} TriPiWan21DitConfig;

typedef struct TriPiWan21Dit TriPiWan21Dit;

TriPiWan21Dit *tripi_wan21_dit_load(const char *model_or_dit_dir,
                                    int n_threads,
                                    char *err,
                                    size_t err_cap);
void     tripi_wan21_dit_free(TriPiWan21Dit *dit);
void     tripi_wan21_dit_get_config(const TriPiWan21Dit *dit, TriPiWan21DitConfig *out);
uint64_t tripi_wan21_dit_weight_bytes(const TriPiWan21Dit *dit);

/* Compute FlowMatch sigma schedule [steps + 1] ending at 0.0 (flow_shift=3.0, T=1000). */
void tripi_wan21_flow_sigmas(int steps, float flow_shift, float *sigmas_out);

/* Precompute 3D Factorized RoPE tables [t_p*h_p*w_p, head_dim/2] for WanModel. */
void tripi_wan21_rope_3d_precompute(int t_p, int h_p, int w_p,
                                    int head_dim, float theta,
                                    float *cos_out, float *sin_out);

/* Denoise initial noise into [out_channels, lat_t, lat_h, lat_w] float32 latents.
 * cond_embeds:   [text_len, text_dim]
 * uncond_embeds: optional [text_len, text_dim] (required when cfg_scale > 1.0) */
TriPiVideoError tripi_wan21_dit_denoise(const TriPiWan21Dit *dit,
                                        const float *cond_embeds,
                                        const float *uncond_embeds,
                                        int text_len,
                                        int lat_t,
                                        int lat_h,
                                        int lat_w,
                                        const TriPiWan21GenConfig *cfg,
                                        float *out_latents_cthw,
                                        TriPiWan21Stats *stats,
                                        char *err,
                                        size_t err_cap);

/* ============================================================================
 * Stage 4: Container Muxers (Pure-C11 MJPEG-in-AVI, PNG Sequence, Opt-In ffmpeg)
 * ============================================================================ */

/* Pure-C11 Baseline DCT JPEG encoder (4:4:4 YCbCr, Annex K tables, valid JFIF). */
TriPiVideoError tripi_wan21_jpeg_encode_rgb24(const uint8_t *rgb24,
                                              uint32_t width,
                                              uint32_t height,
                                              int quality,
                                              uint8_t **out_jpg,
                                              size_t *out_len,
                                              char *err,
                                              size_t err_cap);

/* Pure-C11 self-contained MJPEG-in-AVI muxer (valid RIFF/AVI1 + idx1, zero deps). */
TriPiVideoError tripi_wan21_mux_avi_mjpeg(const uint8_t *frames_rgb24,
                                          uint32_t n_frames,
                                          uint32_t width,
                                          uint32_t height,
                                          uint32_t fps,
                                          int jpeg_quality,
                                          const TriPiVideoCancelToken *cancel,
                                          uint8_t **out_avi,
                                          size_t *out_len,
                                          char *err,
                                          size_t err_cap);

/* Export [n_frames, height, width, 3] RGB24 frames as frame_0000.png.. into out_dir. */
TriPiVideoError tripi_wan21_export_png_sequence(const uint8_t *frames_rgb24,
                                                uint32_t n_frames,
                                                uint32_t width,
                                                uint32_t height,
                                                const char *out_dir,
                                                const TriPiVideoCancelToken *cancel,
                                                char *err,
                                                size_t err_cap);

/* Opt-in --allow-ffmpeg-mux H.264/MP4 muxer via fork()+execvp() (NO system()!).
 * Strictly fails closed unless allow_ffmpeg_mux == true. Preserves Linlon VPU
 * input-decode-only policy guard. */
TriPiVideoError tripi_wan21_mux_ffmpeg_mp4(const uint8_t *frames_rgb24,
                                           uint32_t n_frames,
                                           uint32_t width,
                                           uint32_t height,
                                           uint32_t fps,
                                           const char *out_mp4_path,
                                           const char *ffmpeg_bin_opt,
                                           bool allow_ffmpeg_mux,
                                           const TriPiVideoCodecPolicy *codec_policy,
                                           const TriPiVideoCancelToken *cancel,
                                           char *err,
                                           size_t err_cap);

/* ============================================================================
 * End-to-End Strict Phase-Sequential Generation & TriPiVideoJobQueue Adapter
 * ============================================================================ */

/* Run Stage 1 (UMT5 -> unload) -> Stage 2 (3D DiT -> unload) -> Stage 3 (3D VAE -> unload)
 * -> Stage 4 (container mux). Caller frees out via tripi_video_async_output_free(). */
TriPiVideoError tripi_wan21_generate(const char *model_dir,
                                     const TriPiWan21GenConfig *cfg,
                                     TriPiVideoAsyncOutput *out,
                                     TriPiWan21Stats *stats,
                                     char *err,
                                     size_t err_cap);

/* Context + TriPiVideoBackendExecFn adapter to wire Wan 2.1 into TriPiVideoJobQueue. */
typedef struct {
    char                      model_dir[TRIPI_VIDEO_PATH_MAX];
    char                      default_output_dir[TRIPI_VIDEO_PATH_MAX];
    char                      ffmpeg_bin[128];
    bool                      allow_ffmpeg_mux;
    bool                      vae_tiling_default;
    int                       n_threads;
    TriPiVideoMemLimits       mem_limits;
    TriPiVideoCodecPolicy     codec_policy;
    TriPiWan21StageObserverFn on_stage;
    void                     *stage_ctx;
} TriPiWan21QueueBackendCtx;

TriPiVideoError tripi_wan21_queue_backend_exec(const TriPiVideoAsyncReq *req,
                                               const TriPiVideoCancelToken *cancel,
                                               TriPiVideoProgressFn on_progress,
                                               void *progress_ctx,
                                               TriPiVideoAsyncOutput *out,
                                               void *backend_ctx,
                                               char *err,
                                               size_t err_cap);

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_WAN21_H */
