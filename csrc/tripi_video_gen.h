/*
 * tripi_video_gen.h - Short Video Generation Memory Budgeter, Temporal
 *                     Chunking, Spatial Tiling & Linlon Input-Only Guard
 *                     (Phase 10 Task X8).
 *
 * Designed for unified LPDDR5 memory envelopes (e.g. CIX P1 Sky1 / CD8180):
 *   1. Pre-load overflow-checked memory budget estimator rejecting clips
 *      exceeding available shared RAM BEFORE loading weights or allocating
 *      device buffers, recording the limiting tensor/component.
 *   2. Temporal chunking & overlap-add planner (raised-cosine / linear
 *      partition-of-unity cross-fade) plus spatial tiled VAE decode planner.
 *   3. Explicit Linlon VPU hardware guard treating Linlon VPU strictly as
 *      input-decode-only unless an independently verified output-encoder
 *      capability is explicitly registered (fail-closed with
 *      TRIPI_VIDEO_ERR_OUTPUT_ENCODER_UNVERIFIED).
 *   4. Bounded job runner with atomic cancellation token and temporal-coherence
 *      seam/PSNR diagnostic metrics.
 *
 * Pure C11 with C++17 header compatibility; no process-termination calls in library code.
 */
#ifndef TRIPI_VIDEO_GEN_H
#define TRIPI_VIDEO_GEN_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "tripi_hash.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Constants & Defaults
 * ============================================================================ */

#define TRIPI_VIDEO_MODEL_ID_MAX          128u
#define TRIPI_VIDEO_VERIFY_ID_MAX         64u
#define TRIPI_VIDEO_MAX_TEMPORAL_CHUNKS   256u
#define TRIPI_VIDEO_MAX_SPATIAL_TILES     256u

/* Codec FourCCs matching csrc/tripi_vpu.h (duplicated as portable constants so
 * callers need not pull V4L2 headers on non-board hosts). */
#define TRIPI_VIDEO_FOURCC_H264           0x34363248u /* 'H264' */
#define TRIPI_VIDEO_FOURCC_HEVC           0x43564548u /* 'HEVC' */
#define TRIPI_VIDEO_FOURCC_VP8            0x30385056u /* 'VP80' */
#define TRIPI_VIDEO_FOURCC_VP9            0x30395056u /* 'VP90' */
#define TRIPI_VIDEO_FOURCC_AV1            0x31305641u /* 'AV01' */
#define TRIPI_VIDEO_FOURCC_RAW_RGB24      0x33424752u /* 'RGB3' */

/* Input codec capability bitmask */
enum {
    TRIPI_VIDEO_CODEC_BIT_H264 = 1u << 0,
    TRIPI_VIDEO_CODEC_BIT_HEVC = 1u << 1,
    TRIPI_VIDEO_CODEC_BIT_VP8  = 1u << 2,
    TRIPI_VIDEO_CODEC_BIT_VP9  = 1u << 3,
    TRIPI_VIDEO_CODEC_BIT_AV1  = 1u << 4,
    TRIPI_VIDEO_CODEC_BIT_LINLON_INPUT_ALL = (TRIPI_VIDEO_CODEC_BIT_H264 |
                                              TRIPI_VIDEO_CODEC_BIT_HEVC |
                                              TRIPI_VIDEO_CODEC_BIT_VP8  |
                                              TRIPI_VIDEO_CODEC_BIT_VP9  |
                                              TRIPI_VIDEO_CODEC_BIT_AV1)
};

/* ============================================================================
 * Error Codes & Cooperative Cancellation Token
 * ============================================================================ */

typedef enum {
    TRIPI_VIDEO_OK                            =   0,
    TRIPI_VIDEO_ERR_INVALID_ARG               =  -1,
    TRIPI_VIDEO_ERR_OVERFLOW                  =  -2, /* Checked uint64/size_t arithmetic overflow */
    TRIPI_VIDEO_ERR_BUDGET_EXCEEDED           =  -3, /* Exceeds unified LPDDR5 RAM ceiling */
    TRIPI_VIDEO_ERR_OUTPUT_ENCODER_UNVERIFIED =  -4, /* Fail-closed: Linlon output encode unverified */
    TRIPI_VIDEO_ERR_CODEC_UNSUPPORTED         =  -5, /* Unsupported codec or disabled input path */
    TRIPI_VIDEO_ERR_INVALID_CHUNK_CFG         =  -6, /* Invalid temporal chunk/overlap geometry */
    TRIPI_VIDEO_ERR_INVALID_TILE_CFG          =  -7, /* Invalid spatial tile/overlap geometry */
    TRIPI_VIDEO_ERR_CANCELLED                 =  -8, /* Cooperative cancellation signaled */
    TRIPI_VIDEO_ERR_BACKEND_FAILED            =  -9, /* Injected chunk synth callback failed */
    TRIPI_VIDEO_ERR_OOM                       = -10  /* Allocation failure */
} TriPiVideoError;

const char *tripi_video_strerror(TriPiVideoError err);

/* TSan-safe cooperative cancellation token (C11 & C++17 compatible). */
typedef struct {
    int cancelled;
} TriPiVideoCancelToken;

static inline void tripi_video_cancel_init(TriPiVideoCancelToken *tok) {
    if (tok) __atomic_store_n(&tok->cancelled, 0, __ATOMIC_RELAXED);
}

static inline void tripi_video_cancel_signal(TriPiVideoCancelToken *tok) {
    if (tok) __atomic_store_n(&tok->cancelled, 1, __ATOMIC_RELEASE);
}

static inline bool tripi_video_cancel_is_set(const TriPiVideoCancelToken *tok) {
    if (!tok) return false;
    return __atomic_load_n(&tok->cancelled, __ATOMIC_ACQUIRE) != 0;
}

/* ============================================================================
 * 1. Pre-Load Unified LPDDR5 Memory-Budget Estimator
 * ============================================================================ */

typedef enum {
    TRIPI_VIDEO_LIMIT_NONE        = 0,
    TRIPI_VIDEO_LIMIT_LATENT      = 1,
    TRIPI_VIDEO_LIMIT_ATTENTION   = 2,
    TRIPI_VIDEO_LIMIT_ACTIVATIONS = 3,
    TRIPI_VIDEO_LIMIT_WEIGHTS     = 4,
    TRIPI_VIDEO_LIMIT_RGB_RING    = 5,
    TRIPI_VIDEO_LIMIT_OVERFLOW    = 6
} TriPiVideoLimitingComponent;

const char *tripi_video_limiting_component_name(TriPiVideoLimitingComponent c);

typedef struct {
    char     model_id[TRIPI_VIDEO_MODEL_ID_MAX];
    uint32_t latent_channels;        /* e.g. 16 (Wan 2.1 / CogVideoX) */
    uint32_t spatial_downsample;     /* e.g. 8 */
    uint32_t temporal_downsample;    /* e.g. 4 */
    uint32_t patch_t;                /* Temporal patch factor (e.g. 1) */
    uint32_t patch_h;                /* Spatial patch height (e.g. 2) */
    uint32_t patch_w;                /* Spatial patch width (e.g. 2) */
    uint32_t hidden_dim;             /* DiT hidden dim (e.g. 1536) */
    uint32_t n_heads;                /* Attention heads (e.g. 12) */
    uint32_t n_layers;               /* DiT blocks (e.g. 30) */
    uint32_t dtype_bytes;            /* 2 (FP16/BF16) or 4 (FP32) */
    uint32_t vae_peak_channels;      /* Peak VAE decoder intermediate channels (e.g. 512) */
    uint64_t resident_weights_bytes; /* Weights kept resident in LPDDR5 */
    uint64_t streaming_buffer_bytes; /* Layer-streaming / staging ring bytes */
    bool     attention_flash_tiled;  /* true: O(seq * block_q) workspace; false: O(heads * seq^2) */
    uint32_t attention_block_q;      /* Tile block size when attention_flash_tiled=true (def 128) */
} TriPiVideoModelSpec;

typedef struct {
    uint32_t width;                  /* Pixel width (>0, divisible by spatial_downsample) */
    uint32_t height;                 /* Pixel height (>0, divisible by spatial_downsample) */
    uint32_t n_frames;               /* Total pixel frames (>0) */
    uint32_t fps;                    /* Target frames per second (e.g. 8..24) */
    uint32_t temporal_window_frames; /* 0 = full clip in one pass, else bounded window */
    uint32_t temporal_overlap_frames;/* Overlap frames between adjacent temporal windows */
    uint32_t spatial_tile_w;         /* 0 = full frame VAE decode, else spatial tile width */
    uint32_t spatial_tile_h;         /* 0 = full frame VAE decode, else spatial tile height */
    uint32_t spatial_tile_overlap;   /* Spatial tile overlap in pixels */
    uint32_t rgb_ring_frames;        /* 0 = auto (min(n_frames, active_window)) */
    bool     use_cfg;                /* true = batch 2 (cond + uncond) during DiT */
} TriPiVideoJobRequest;

typedef struct {
    uint64_t total_unified_ram_bytes;  /* Total board LPDDR5 (e.g. 32 GiB) */
    uint64_t os_and_service_reserve;   /* Reserved for OS, PanVK/NPU, co-resident LLMs */
    uint64_t hard_ceiling_bytes;       /* Optional explicit ceiling (0 = total - reserve) */
} TriPiVideoMemLimits;

typedef struct {
    uint64_t latent_t;
    uint64_t latent_h;
    uint64_t latent_w;
    uint64_t seq_tokens;               /* DiT spatiotemporal sequence length per window */
    uint64_t latent_tensor_bytes;      /* Full-clip + active-window latent + velocity buffers */
    uint64_t attention_workspace_bytes;/* Temporal+spatial attention QKV + score workspace */
    uint64_t peak_activation_bytes;    /* Peak DiT MLP/norm + VAE decode feature maps */
    uint64_t weights_and_stream_bytes; /* Resident weights + streaming staging buffer */
    uint64_t rgb_frame_ring_bytes;     /* Decoded RGB frame ring + f32 tile staging */
    uint64_t total_required_bytes;     /* Exact overflow-checked sum of all 5 components */
    uint64_t available_budget_bytes;
    uint64_t headroom_bytes;
    bool     admitted;
    TriPiVideoLimitingComponent limiting_component;
} TriPiVideoMemBudget;

void tripi_video_model_spec_default_lowres(TriPiVideoModelSpec *spec);
void tripi_video_model_spec_wan21_1_3b(TriPiVideoModelSpec *spec);
void tripi_video_mem_limits_default(TriPiVideoMemLimits *limits);

/* Overflow-checked pre-load memory budget estimator.
 * Returns TRIPI_VIDEO_OK when admitted, TRIPI_VIDEO_ERR_BUDGET_EXCEEDED when
 * required bytes exceed available shared RAM, or TRIPI_VIDEO_ERR_OVERFLOW on
 * arithmetic overflow. Always populates out_budget with breakdown & limiter. */
TriPiVideoError tripi_video_estimate_budget(const TriPiVideoModelSpec *spec,
                                            const TriPiVideoJobRequest *req,
                                            const TriPiVideoMemLimits *limits,
                                            TriPiVideoMemBudget *out_budget,
                                            char *err,
                                            size_t err_cap);

/* ============================================================================
 * 2. Temporal Chunking, Overlap-Add Blending & Spatial Tiled VAE Planner
 * ============================================================================ */

typedef enum {
    TRIPI_VIDEO_BLEND_RAISED_COSINE = 0, /* Smooth Hann cross-fade (partition of unity) */
    TRIPI_VIDEO_BLEND_LINEAR        = 1  /* Linear ramp cross-fade (partition of unity) */
} TriPiVideoBlendMode;

typedef struct {
    uint32_t chunk_index;
    uint32_t start_frame;       /* Inclusive in [0, total_frames) */
    uint32_t end_frame;         /* Exclusive in (start_frame, total_frames] */
    uint32_t frame_count;       /* end_frame - start_frame */
    uint32_t overlap_prev;      /* Overlapping frames shared with chunk_index - 1 */
    uint32_t overlap_next;      /* Overlapping frames shared with chunk_index + 1 */
} TriPiVideoTemporalChunk;

/* Partition total_frames into bounded temporal chunks with pairwise-only overlap
 * (requires 2 * overlap_frames <= window_frames when total_frames > window_frames). */
TriPiVideoError tripi_video_plan_temporal_chunks(uint32_t total_frames,
                                                 uint32_t window_frames,
                                                 uint32_t overlap_frames,
                                                 TriPiVideoTemporalChunk *out_chunks,
                                                 size_t max_chunks,
                                                 size_t *out_n_chunks,
                                                 char *err,
                                                 size_t err_cap);

/* Compute cross-fade weights for overlap frame k in [0, overlap_frames):
 *   *w_prev + *w_next == 1.0 (exact partition of unity). */
TriPiVideoError tripi_video_overlap_weights(uint32_t k,
                                            uint32_t overlap_frames,
                                            TriPiVideoBlendMode mode,
                                            float *out_w_prev,
                                            float *out_w_next);

/* Cross-fade overlap_frames frames between prev_overlap and next_overlap into
 * out_blended (all laid out as [overlap_frames, frame_floats] contiguous f32).
 * Safe for in-place blending when out_blended == prev_overlap. */
TriPiVideoError tripi_video_blend_temporal_overlap(const float *prev_overlap,
                                                   const float *next_overlap,
                                                   float *out_blended,
                                                   uint32_t overlap_frames,
                                                   size_t frame_floats,
                                                   TriPiVideoBlendMode mode,
                                                   const TriPiVideoCancelToken *cancel);

/* Spatial tiled VAE decode planner. */
typedef struct {
    uint32_t tile_index;
    uint32_t row;
    uint32_t col;
    uint32_t x0;                /* Decode box inclusive */
    uint32_t y0;
    uint32_t x1;                /* Decode box exclusive */
    uint32_t y1;
    uint32_t core_x0;           /* Non-overlapping partition ownership box */
    uint32_t core_y0;
    uint32_t core_x1;
    uint32_t core_y1;
    uint32_t overlap_left;
    uint32_t overlap_right;
    uint32_t overlap_top;
    uint32_t overlap_bottom;
} TriPiVideoSpatialTile;

TriPiVideoError tripi_video_plan_spatial_tiles(uint32_t width,
                                               uint32_t height,
                                               uint32_t tile_w,
                                               uint32_t tile_h,
                                               uint32_t overlap_x,
                                               uint32_t overlap_y,
                                               TriPiVideoSpatialTile *out_tiles,
                                               size_t max_tiles,
                                               size_t *out_n_tiles,
                                               char *err,
                                               size_t err_cap);

/* ============================================================================
 * 3. Explicit Linlon VPU Input-Only Hardware Guard (TriPiVideoCodecPolicy)
 * ============================================================================ */

typedef enum {
    TRIPI_VIDEO_HW_CPU_RAW_FRAMES = 0, /* Raw RGB frame ring / CPU software path */
    TRIPI_VIDEO_HW_LINLON_VPU     = 1  /* Linlon VPU (/dev/video0): input-decode-only by default */
} TriPiVideoHardwarePath;

typedef struct {
    bool     linlon_vpu_input_decode_enabled; /* Default true */
    uint32_t linlon_input_codecs_mask;        /* Default TRIPI_VIDEO_CODEC_BIT_LINLON_INPUT_ALL */
    bool     linlon_vpu_output_encode_verified; /* Default FALSE (fail-closed!) */
    char     output_encoder_verification_id[TRIPI_VIDEO_VERIFY_ID_MAX];
    char     output_encoder_sha256[TRIPI_SHA256_HEX];
    TriPiVideoHardwarePath default_output_path; /* Default TRIPI_VIDEO_HW_CPU_RAW_FRAMES */
} TriPiVideoCodecPolicy;

/* Initialize policy: Linlon VPU is strictly INPUT-DECODE-ONLY (output unverified). */
void tripi_video_codec_policy_default(TriPiVideoCodecPolicy *policy);

/* Explicitly register an independently verified output encoder capability. */
TriPiVideoError tripi_video_codec_register_verified_output_encoder(
    TriPiVideoCodecPolicy *policy,
    const char *verification_id,
    const char *verification_sha256,
    char *err,
    size_t err_cap);

/* Check whether an input decode request is allowed on hw for codec_fourcc. */
TriPiVideoError tripi_video_codec_check_input_decode(const TriPiVideoCodecPolicy *policy,
                                                     TriPiVideoHardwarePath hw,
                                                     uint32_t codec_fourcc,
                                                     char *err,
                                                     size_t err_cap);

/* Check whether an output encode request is allowed on hw for codec_fourcc.
 * Fails closed with TRIPI_VIDEO_ERR_OUTPUT_ENCODER_UNVERIFIED if Linlon VPU
 * output encoding is requested without an independently verified capability. */
TriPiVideoError tripi_video_codec_check_output_encode(const TriPiVideoCodecPolicy *policy,
                                                      TriPiVideoHardwarePath hw,
                                                      uint32_t codec_fourcc,
                                                      char *err,
                                                      size_t err_cap);

/* ============================================================================
 * 4. Temporal-Coherence Seam/PSNR Diagnostics & Bounded Job Runner
 * ============================================================================ */

typedef struct {
    uint32_t n_seams_measured;
    double   max_seam_abs_err;          /* Max |clip - ref| on seam frames (or max boundary delta) */
    double   mean_seam_abs_err;         /* Mean |clip - ref| on seam frames (or mean boundary delta) */
    double   seam_mse;
    double   seam_psnr_db;              /* Finite PSNR in dB (120.0 when mse == 0) */
    double   full_clip_mse;             /* Valid when reference_rgb != NULL */
    double   full_clip_psnr_db;         /* Valid when reference_rgb != NULL */
    double   max_boundary_jump;         /* Max frame-to-frame L1 delta across chunk boundaries */
    double   mean_interior_jump;        /* Mean frame-to-frame L1 delta inside chunks */
    double   boundary_to_interior_ratio;/* Coherence jump ratio (~1.0 for smooth transitions) */
} TriPiVideoSeamMetrics;

/* Measure temporal-coherence seam error & PSNR on [n_frames, height, width, 3] f32 clip.
 * reference_rgb is optional: when non-NULL, computes exact seam & clip MSE/PSNR against
 * ground-truth reference; when NULL, computes inter-frame boundary jump coherence metrics. */
TriPiVideoError tripi_video_measure_seam_metrics(const float *clip_rgb,
                                                 uint32_t n_frames,
                                                 uint32_t width,
                                                 uint32_t height,
                                                 const TriPiVideoTemporalChunk *chunks,
                                                 size_t n_chunks,
                                                 const float *reference_rgb,
                                                 float peak_signal,
                                                 TriPiVideoSeamMetrics *out_metrics);

/* Injectable temporal-chunk synthesizer callback for bounded job runner. */
typedef struct {
    const TriPiVideoModelSpec     *model;
    const TriPiVideoJobRequest    *request;
    const TriPiVideoTemporalChunk *chunk;
    const TriPiVideoSpatialTile   *tiles;
    size_t                         n_tiles;
    const TriPiVideoCancelToken   *cancel;
} TriPiVideoChunkExec;

typedef TriPiVideoError (*TriPiVideoChunkSynthFn)(const TriPiVideoChunkExec *exec,
                                                  float *out_chunk_rgb_f32,
                                                  void *ctx,
                                                  char *err,
                                                  size_t err_cap);

typedef struct {
    float                   *clip_rgb_f32; /* Owned [n_frames, H, W, 3] float32 */
    size_t                   clip_floats;
    uint32_t                 n_frames;
    uint32_t                 width;
    uint32_t                 height;
    uint32_t                 chunks_executed;
    uint32_t                 spatial_tiles_per_frame;
    double                   wall_s;
    double                   ms_per_frame;
    TriPiVideoMemBudget      budget;
    TriPiVideoSeamMetrics    seam_metrics;
} TriPiVideoJobResult;

void tripi_video_job_result_free(TriPiVideoJobResult *res);

/* Execute bounded video generation job:
 *   1. Enforces pre-load unified LPDDR5 memory budget (rejects BEFORE loading/running).
 *   2. Enforces TriPiVideoCodecPolicy output-encode guard (fail-closed on unverified VPU).
 *   3. Plans temporal chunks + spatial tiles.
 *   4. Synthesizes chunks with cooperative cancellation + overlap-add blending.
 *   5. Computes temporal-coherence seam diagnostics. */
TriPiVideoError tripi_video_run_job(const TriPiVideoModelSpec *spec,
                                    const TriPiVideoJobRequest *req,
                                    const TriPiVideoMemLimits *limits,
                                    const TriPiVideoCodecPolicy *codec_policy,
                                    TriPiVideoHardwarePath output_hw,
                                    uint32_t output_codec_fourcc,
                                    TriPiVideoBlendMode blend_mode,
                                    TriPiVideoChunkSynthFn synth_fn,
                                    void *synth_ctx,
                                    const float *optional_reference_rgb,
                                    const TriPiVideoCancelToken *cancel,
                                    TriPiVideoJobResult *out_res,
                                    char *err,
                                    size_t err_cap);

/* ============================================================================
 * 5. Phase-Sequential Async Video Job Queue & Progress Tracking
 * ============================================================================ */

#define TRIPI_VIDEO_JOB_ID_MAX            64u
#define TRIPI_VIDEO_TENANT_ID_MAX         64u
#define TRIPI_VIDEO_ERR_MSG_MAX           256u
#define TRIPI_VIDEO_URL_MAX               256u
#define TRIPI_VIDEO_FILENAME_MAX          128u
#define TRIPI_VIDEO_CONTENT_TYPE_MAX      64u
#define TRIPI_VIDEO_PATH_MAX              512u
#define TRIPI_VIDEO_QUEUE_DEFAULT_MAX     64u

typedef enum {
    TRIPI_VIDEO_JOB_QUEUED    = 0,
    TRIPI_VIDEO_JOB_RUNNING   = 1,
    TRIPI_VIDEO_JOB_COMPLETED = 2,
    TRIPI_VIDEO_JOB_FAILED    = 3,
    TRIPI_VIDEO_JOB_CANCELLED = 4,
} TriPiVideoJobStatus;

typedef enum {
    TRIPI_VIDEO_PHASE_NONE        = 0,
    TRIPI_VIDEO_PHASE_TEXT_ENCODE = 1,
    TRIPI_VIDEO_PHASE_DENOISE     = 2,
    TRIPI_VIDEO_PHASE_VAE_DECODE  = 3,
    TRIPI_VIDEO_PHASE_MUX         = 4,
    TRIPI_VIDEO_PHASE_DONE        = 5,
} TriPiVideoJobPhase;

typedef enum {
    TRIPI_VIDEO_FMT_AVI_MJPEG  = 0, /* Pure-C11 self-contained MJPEG-in-AVI (default) */
    TRIPI_VIDEO_FMT_PNG_SEQ    = 1, /* PNG sequence export + frame-0 PNG */
    TRIPI_VIDEO_FMT_MP4_FFMPEG = 2, /* Opt-in --allow-ffmpeg-mux H.264/MP4 */
} TriPiVideoContainerFormat;

const char *tripi_video_job_status_str(TriPiVideoJobStatus st);
const char *tripi_video_job_phase_str(TriPiVideoJobPhase ph);
const char *tripi_video_format_str(TriPiVideoContainerFormat fmt);

typedef struct {
    TriPiVideoJobPhase phase;
    uint32_t           current_step;
    uint32_t           total_steps;
    double             progress; /* [0.0, 1.0] */
    uint64_t           stage_rss_bytes;
    uint64_t           peak_rss_bytes;
} TriPiVideoProgress;

typedef void (*TriPiVideoProgressFn)(const TriPiVideoProgress *prog, void *user);

typedef struct {
    const char               *prompt;
    const char               *negative_prompt;
    const char               *model_id;
    const char               *tenant_id;
    uint32_t                  width;
    uint32_t                  height;
    uint32_t                  n_frames;
    uint32_t                  fps;
    uint32_t                  steps;
    float                     cfg_scale;
    float                     flow_shift;
    uint64_t                  seed;
    float                     teacache_thresh;
    bool                      use_unipc;
    TriPiVideoContainerFormat format;
    bool                      allow_ffmpeg_mux;
    bool                      vae_tiling;
    int                       n_threads;
    const char               *output_dir; /* Optional output dir for PNG-seq/MP4 */
} TriPiVideoAsyncReq;

typedef struct {
    uint8_t  *data;
    size_t    data_len;
    char      content_type[TRIPI_VIDEO_CONTENT_TYPE_MAX];
    char      filename[TRIPI_VIDEO_FILENAME_MAX];
    char      sha256_hex[TRIPI_SHA256_HEX];
    uint8_t  *poster_png;
    size_t    poster_png_len;
    char      output_dir[TRIPI_VIDEO_PATH_MAX];
    uint32_t  width;
    uint32_t  height;
    uint32_t  n_frames;
    uint32_t  fps;
    double    text_encode_ms;
    double    dit_ms;
    double    vae_ms;
    double    mux_ms;
    double    total_ms;
    uint64_t  peak_rss_stage1_bytes;
    uint64_t  peak_rss_stage2_bytes;
    uint64_t  peak_rss_stage3_bytes;
    uint32_t  steps_executed;
    uint32_t  teacache_skipped;
} TriPiVideoAsyncOutput;

void tripi_video_async_output_free(TriPiVideoAsyncOutput *out);

typedef struct {
    char                      job_id[TRIPI_VIDEO_JOB_ID_MAX];
    char                      tenant_id[TRIPI_VIDEO_TENANT_ID_MAX];
    char                      model_id[TRIPI_VIDEO_MODEL_ID_MAX];
    TriPiVideoJobStatus       status;
    TriPiVideoJobPhase        phase;
    TriPiVideoContainerFormat format;
    uint32_t                  width;
    uint32_t                  height;
    uint32_t                  n_frames;
    uint32_t                  fps;
    uint32_t                  current_step;
    uint32_t                  total_steps;
    double                    progress;
    int64_t                   created_at;
    int64_t                   started_at;
    int64_t                   finished_at;
    char                      error_message[TRIPI_VIDEO_ERR_MSG_MAX];
    char                      artifact_id[TRIPI_VIDEO_JOB_ID_MAX];
    char                      download_url[TRIPI_VIDEO_URL_MAX];
    char                      poster_artifact_id[TRIPI_VIDEO_JOB_ID_MAX];
    char                      poster_url[TRIPI_VIDEO_URL_MAX];
    char                      content_type[TRIPI_VIDEO_CONTENT_TYPE_MAX];
    char                      filename[TRIPI_VIDEO_FILENAME_MAX];
    char                      sha256_hex[TRIPI_SHA256_HEX];
    size_t                    size_bytes;
    double                    text_encode_ms;
    double                    dit_ms;
    double                    vae_ms;
    double                    mux_ms;
    double                    total_ms;
    uint64_t                  peak_rss_stage1_bytes;
    uint64_t                  peak_rss_stage2_bytes;
    uint64_t                  peak_rss_stage3_bytes;
    uint32_t                  steps_executed;
    uint32_t                  teacache_skipped;
} TriPiVideoJobSnapshot;

typedef TriPiVideoError (*TriPiVideoBackendExecFn)(
    const TriPiVideoAsyncReq *req,
    const TriPiVideoCancelToken *cancel,
    TriPiVideoProgressFn on_progress,
    void *progress_ctx,
    TriPiVideoAsyncOutput *out,
    void *backend_ctx,
    char *err,
    size_t err_cap);

/* Optional hook run on worker thread immediately after backend succeeds and
 * BEFORE the job transitions to COMPLETED, allowing server routes to publish
 * the output into D4 TriPiArtifactStore and populate artifact_id/download_url. */
typedef void (*TriPiVideoOnCompleteFn)(
    const char *job_id,
    const char *tenant_id,
    const TriPiVideoAsyncOutput *out,
    char artifact_id[TRIPI_VIDEO_JOB_ID_MAX],
    char download_url[TRIPI_VIDEO_URL_MAX],
    char poster_artifact_id[TRIPI_VIDEO_JOB_ID_MAX],
    char poster_url[TRIPI_VIDEO_URL_MAX],
    void *user_ctx);

typedef struct {
    uint32_t                max_jobs;
    uint32_t                max_queued;
    TriPiVideoModelSpec     model_spec;
    TriPiVideoMemLimits     mem_limits;
    TriPiVideoCodecPolicy   codec_policy;
    TriPiVideoBackendExecFn exec_fn;
    void                   *backend_ctx;
    TriPiVideoOnCompleteFn  on_complete_fn;
    void                   *on_complete_ctx;
} TriPiVideoJobQueueConfig;

typedef struct TriPiVideoJobQueue TriPiVideoJobQueue;

void tripi_video_queue_config_default(TriPiVideoJobQueueConfig *cfg);

TriPiVideoJobQueue *tripi_video_queue_create(const TriPiVideoJobQueueConfig *cfg,
                                             char *err,
                                             size_t err_cap);
void tripi_video_queue_destroy(TriPiVideoJobQueue *q);

/* Submit an asynchronous video generation job (enforces pre-load LPDDR5 memory
 * budget and codec policy before queueing). Populates out_snap if non-NULL. */
TriPiVideoError tripi_video_queue_submit(TriPiVideoJobQueue *q,
                                         const TriPiVideoAsyncReq *req,
                                         TriPiVideoJobSnapshot *out_snap,
                                         char *err,
                                         size_t err_cap);

/* Submit and wait until terminal state (for "async": false smoke clips). */
TriPiVideoError tripi_video_queue_run_sync(TriPiVideoJobQueue *q,
                                           const TriPiVideoAsyncReq *req,
                                           TriPiVideoJobSnapshot *out_snap,
                                           char *err,
                                           size_t err_cap);

/* Tenant-authorized job status snapshot lookup. Returns TRIPI_VIDEO_OK or
 * TRIPI_VIDEO_ERR_INVALID_ARG if not found / wrong tenant. */
TriPiVideoError tripi_video_queue_get(TriPiVideoJobQueue *q,
                                      const char *job_id,
                                      const char *tenant_id,
                                      TriPiVideoJobSnapshot *out_snap);

/* Copy completed output bytes for direct download endpoint. Caller frees *out_data. */
TriPiVideoError tripi_video_queue_get_content(TriPiVideoJobQueue *q,
                                              const char *job_id,
                                              const char *tenant_id,
                                              uint8_t **out_data,
                                              size_t *out_len,
                                              char out_content_type[TRIPI_VIDEO_CONTENT_TYPE_MAX],
                                              char out_sha256[TRIPI_SHA256_HEX]);

/* Tenant-authorized cooperative cancellation (signals job's TriPiVideoCancelToken). */
TriPiVideoError tripi_video_queue_cancel(TriPiVideoJobQueue *q,
                                         const char *job_id,
                                         const char *tenant_id,
                                         TriPiVideoJobSnapshot *out_snap);

/* List jobs visible to tenant_id (most recent first, up to max_items). */
size_t tripi_video_queue_list(TriPiVideoJobQueue *q,
                              const char *tenant_id,
                              TriPiVideoJobSnapshot *out_items,
                              size_t max_items);

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_VIDEO_GEN_H */
