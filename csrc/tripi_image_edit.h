/*
 * tripi_image_edit.h - Image Conditioning, Masked Latent Editing, Variations,
 *                      and Bounded Streaming Multipart Parsing (Phase 10 Task D5).
 *
 * Pure C11 library with C++17-compatible headers (zero abort()/exit(), zero
 * libtripi_engine.map changes, zero modifications to existing text-to-image
 * pipelines). Composes cleanly atop:
 *   - csrc/tripi_artifacts.h  (D4 authenticated tenant-owned image URL delivery)
 *   - csrc/tripi_png.h        (PNG encoder & RFC 4648 Base64 codec)
 *   - csrc/tripi_json.h       (JSON builder & RFC 8259 string escaping)
 *   - csrc/tripi_hash.h       (SHA-256 integrity digests)
 *
 * Key Architectural & Safety Invariants:
 *   1. Explicit Image-Family Capability Matrix: distinguishes
 *      TRIPI_IMG_EDIT_MODE_MASKED_LATENT_BLEND (Anima Wan 2.1 VAE encode +
 *      strength/noise schedule + per-step latent mask blending) from
 *      TRIPI_IMG_EDIT_MODE_TRAINED_INPAINT, failing closed for unsupported
 *      families, unsupported modes, or missing/mismatched VAE encoder weights.
 *   2. Bounded Preprocessing & Mask Alignment: header-first PNG IHDR / CRC-32 /
 *      Adler-32 / DEFLATE decode enforcing strict dimension, pixel, EXIF
 *      orientation (1..8), and peak working-memory ceilings BEFORE allocation;
 *      aspect-preserving resize/pad alignment to latent stride (8/16); and
 *      alpha/luminance mask extraction to the latent grid (preserve = 0.0,
 *      replace = 1.0) with explicit zero/full/partial classification.
 *   3. Deterministic Conditioning & Blending: SplitMix64 + Box-Muller seeded
 *      N(0,1) noise matching tripi_anima_randn() bit-for-bit, Wan 2.1 latent
 *      normalization/denormalization, rectified-flow (FlowMatch) and DDIM
 *      strength-to-timestep schedules (strength in (0, 1]), step-by-step
 *      masked latent blending z_t = (1 - m) * z_orig_t + m * z_pred_t, and
 *      cooperative + lock-free atomic cancellation.
 *   4. Bounded Streaming multipart/form-data Parser: RFC 7578/2046 streaming
 *      state machine with O(1) boundary tail holdback (zero unbounded internal
 *      buffering), strict max_parts / max_total_bytes / max_part_bytes /
 *      filename / MIME enforcement for POST /v1/images/edits and
 *      POST /v1/images/variations, integrating D4 TriPiArtifactStore when
 *      response_format="url" while preserving b64_json as the unmodified default.
 */
#ifndef TRIPI_IMAGE_EDIT_H
#define TRIPI_IMAGE_EDIT_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "tripi_artifacts.h"
#include "tripi_hash.h"
#include "tripi_json.h"
#include "tripi_png.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Constants & Default Resource Ceilings
 * ============================================================================ */

#define TRIPI_IMGEDIT_DEFAULT_MAX_DIM             2048
#define TRIPI_IMGEDIT_HARD_MAX_DIM                4096
#define TRIPI_IMGEDIT_DEFAULT_MAX_PIXELS          (2048ULL * 2048ULL)
#define TRIPI_IMGEDIT_HARD_MAX_PIXELS             (4096ULL * 4096ULL)
#define TRIPI_IMGEDIT_DEFAULT_MAX_ENCODED_BYTES   (16ULL * 1024ULL * 1024ULL)  /* 16 MiB */
#define TRIPI_IMGEDIT_HARD_MAX_ENCODED_BYTES      (32ULL * 1024ULL * 1024ULL)  /* 32 MiB */
#define TRIPI_IMGEDIT_DEFAULT_MAX_WORK_MEM_BYTES  (256ULL * 1024ULL * 1024ULL) /* 256 MiB */
#define TRIPI_IMGEDIT_MAX_LATENT_CHANNELS         64
#define TRIPI_IMGEDIT_MAX_STEPS                   200
#define TRIPI_IMGEDIT_MAX_N                       8
#define TRIPI_IMGEDIT_DEFAULT_STEPS               28
#define TRIPI_IMGEDIT_DEFAULT_STRENGTH            0.75f
#define TRIPI_IMGEDIT_DEFAULT_SHIFT               3.0f
#define TRIPI_IMGEDIT_DEFAULT_SEED                42ULL

/* Multipart parser hard bounds */
#define TRIPI_MP_MAX_BOUNDARY_LEN                 70u
#define TRIPI_MP_MAX_NAME_LEN                     64u
#define TRIPI_MP_MAX_FILENAME_LEN                 255u
#define TRIPI_MP_MAX_CONTENT_TYPE_LEN             127u
#define TRIPI_MP_DEFAULT_MAX_PARTS                16u
#define TRIPI_MP_HARD_MAX_PARTS                   64u
#define TRIPI_MP_DEFAULT_MAX_HEADER_BYTES         8192u
#define TRIPI_MP_DEFAULT_MAX_PREAMBLE_BYTES       4096u
#define TRIPI_MP_DEFAULT_MAX_EPILOGUE_BYTES       512u
#define TRIPI_MP_DEFAULT_MAX_PART_BYTES           (16ULL * 1024ULL * 1024ULL)
#define TRIPI_MP_DEFAULT_MAX_TOTAL_BYTES          (36ULL * 1024ULL * 1024ULL)
#define TRIPI_MP_MAX_PROMPT_LEN                   32768u

/* ============================================================================
 * Error Codes & Enums
 * ============================================================================ */

typedef enum {
    TRIPI_IMGEDIT_OK                     =   0,
    TRIPI_IMGEDIT_ERR_INVALID_ARG        =  -1, /* HTTP 400 */
    TRIPI_IMGEDIT_ERR_UNSUPPORTED_FAMILY =  -2, /* HTTP 400: family cannot edit/vary */
    TRIPI_IMGEDIT_ERR_MISSING_ENCODER    =  -3, /* HTTP 501: VAE encoder weights missing/incompatible */
    TRIPI_IMGEDIT_ERR_UNSUPPORTED_MODE   =  -4, /* HTTP 400: requested mode unsupported by family */
    TRIPI_IMGEDIT_ERR_INVALID_IMAGE      =  -5, /* HTTP 400: corrupt PNG/DEFLATE/CRC/RGBA */
    TRIPI_IMGEDIT_ERR_DIM_LIMIT          =  -6, /* HTTP 400: width/height/pixel count ceiling */
    TRIPI_IMGEDIT_ERR_MASK_MISMATCH      =  -7, /* HTTP 400: mask dimensions/channels invalid */
    TRIPI_IMGEDIT_ERR_MEMORY_BUDGET      =  -8, /* HTTP 507: peak working memory > ceiling */
    TRIPI_IMGEDIT_ERR_CANCELLED          =  -9, /* HTTP 499: cooperative/atomic cancellation */
    TRIPI_IMGEDIT_ERR_MULTIPART_SYNTAX   = -10, /* HTTP 400: malformed boundary/headers/framing */
    TRIPI_IMGEDIT_ERR_MULTIPART_LIMIT    = -11, /* HTTP 413: max parts / bytes exceeded */
    TRIPI_IMGEDIT_ERR_UNSUPPORTED_MEDIA  = -12, /* HTTP 415: disallowed MIME or bad filename */
    TRIPI_IMGEDIT_ERR_BACKEND            = -13, /* HTTP 500: encode/denoise/decode failure */
    TRIPI_IMGEDIT_ERR_ARTIFACT           = -14, /* HTTP 500/mapped: D4 artifact store failure */
    TRIPI_IMGEDIT_ERR_OOM                = -15  /* HTTP 500: heap allocation failure */
} TriPiImageEditError;

typedef enum {
    TRIPI_IMG_FAMILY_UNKNOWN    = 0,
    TRIPI_IMG_FAMILY_ANIMA      = 1, /* Anima-Gem-2.9B (Wan 2.1 16-ch VAE + Cosmos DiT) */
    TRIPI_IMG_FAMILY_IDEOGRAM4  = 2, /* Ideogram 4 (FLUX.2 32-ch KL VAE + 9.3B Single-Stream DiT) */
    TRIPI_IMG_FAMILY_TEXT_LLM   = 3, /* Generative LLM (no image editing pipeline) */
    TRIPI_IMG_FAMILY_VISION_VLM = 4, /* Multimodal VLM (image input only, no image output) */
    TRIPI_IMG_FAMILY_DETECTOR   = 5  /* Object detector (no image editing pipeline) */
} TriPiImageFamily;

/* Explicitly distinguishes masked latent blending from trained inpainting. */
typedef enum {
    TRIPI_IMG_EDIT_MODE_UNSUPPORTED         = 0,
    TRIPI_IMG_EDIT_MODE_MASKED_LATENT_BLEND = 1, /* VAE encode + strength schedule + latent mask blend */
    TRIPI_IMG_EDIT_MODE_TRAINED_INPAINT     = 2  /* Dedicated trained inpainting network */
} TriPiImageEditMode;

typedef enum {
    TRIPI_IMG_SCHEDULE_RECTIFIED_FLOW = 0, /* FlowMatch: z_t = (1 - sigma)*z_0 + sigma*eps */
    TRIPI_IMG_SCHEDULE_DDIM           = 1  /* VP-DDIM:   z_t = sqrt(ab)*z_0 + sqrt(1-ab)*eps */
} TriPiImageScheduleKind;

typedef enum {
    TRIPI_IMG_OP_EDIT      = 0, /* POST /v1/images/edits */
    TRIPI_IMG_OP_VARIATION = 1  /* POST /v1/images/variations */
} TriPiImageEditOp;

/* EXIF TIFF orientation tag (0x0112) values 1..8. */
typedef enum {
    TRIPI_IMG_ORIENT_NORMAL       = 1, /* Identity */
    TRIPI_IMG_ORIENT_FLIP_H       = 2, /* Horizontal mirror */
    TRIPI_IMG_ORIENT_ROT_180      = 3, /* Rotate 180 deg */
    TRIPI_IMG_ORIENT_FLIP_V       = 4, /* Vertical mirror */
    TRIPI_IMG_ORIENT_TRANSPOSE    = 5, /* Transpose (swaps W/H) */
    TRIPI_IMG_ORIENT_ROT_90_CW    = 6, /* Rotate 90 deg CW (swaps W/H) */
    TRIPI_IMG_ORIENT_TRANSVERSE   = 7, /* Transverse (swaps W/H) */
    TRIPI_IMG_ORIENT_ROT_270_CW   = 8  /* Rotate 270 deg CW / 90 CCW (swaps W/H) */
} TriPiImageOrientation;

typedef enum {
    TRIPI_IMG_FIT_CONTAIN_PAD   = 0, /* Preserve aspect ratio, center-pad to aligned target */
    TRIPI_IMG_FIT_COVER_CROP    = 1, /* Preserve aspect ratio, center-crop to aligned target */
    TRIPI_IMG_FIT_EXACT_STRETCH = 2  /* Resize directly to aligned target */
} TriPiImageFitMode;

typedef enum {
    TRIPI_IMG_MASK_AUTO      = 0, /* Alpha (1 - A/255) for RGBA/GA; luminance (Y/255) for RGB/Gray */
    TRIPI_IMG_MASK_ALPHA     = 1, /* Strict OpenAI alpha mask: transparent (A=0) => replace=1.0 */
    TRIPI_IMG_MASK_LUMINANCE = 2  /* Luminance mask: white (255) => replace=1.0, black (0) => 0.0 */
} TriPiImageMaskSource;

typedef enum {
    TRIPI_IMG_MASK_CLASS_ZERO    = 0, /* Every latent cell == 0.0 (100% preserve) */
    TRIPI_IMG_MASK_CLASS_FULL    = 1, /* Every latent cell == 1.0 (100% replace) */
    TRIPI_IMG_MASK_CLASS_PARTIAL = 2  /* Mix of preserved and replaced regions */
} TriPiImageMaskClass;

/* ============================================================================
 * Capability Matrix, Encoder Weight Verification & Resource Limits
 * ============================================================================ */

typedef struct {
    TriPiImageFamily       family;
    const char            *family_name;
    TriPiImageEditMode     edit_mode;
    TriPiImageScheduleKind schedule_kind;
    bool                   supports_edits;
    bool                   supports_variations;
    bool                   supports_mask;
    bool                   is_trained_inpaint;
    bool                   requires_vae_encoder;
    int32_t                latent_channels;
    int32_t                vae_spatial_scale;
    int32_t                pixel_align_stride;
    int32_t                min_dim;
    int32_t                max_dim;
    float                  default_shift;
    int32_t                default_steps;
    float                  default_strength;
    const char            *notes;
} TriPiImageFamilyCaps;

typedef struct {
    int32_t  max_dim;                  /* Default 2048 (<= HARD_MAX_DIM) */
    uint64_t max_pixels;               /* Default 4,194,304 (<= HARD_MAX_PIXELS) */
    uint64_t max_encoded_bytes;        /* Default 16 MiB */
    uint64_t max_working_mem_bytes;    /* Default 256 MiB */
    uint64_t backend_workspace_bytes;  /* Extra activation reserve checked against budget */
    bool     allow_zero_mask;          /* Default true (zero mask preserves 100%) */
    bool     allow_full_mask;          /* Default true (full mask replaces 100%) */
    bool     preserve_unmasked_pixels; /* Default true for masked edits (exact border pixels) */
} TriPiImageEditLimits;

typedef struct {
    uint64_t decode_rgba_bytes;
    uint64_t aligned_image_bytes;
    uint64_t mask_bytes;
    uint64_t latent_workspace_bytes;
    uint64_t output_encode_bytes;
    uint64_t backend_workspace_bytes;
    uint64_t total_peak_bytes;
} TriPiImageWorkMemEstimate;

/* Lock-free atomic cancellation token + optional cooperative callback. */
typedef struct {
    int cancelled;
} TriPiImageEditCancelToken;

typedef bool (*TriPiImageCancelFn)(void *user);

void tripi_image_cancel_init(TriPiImageEditCancelToken *tok);
void tripi_image_cancel_signal(TriPiImageEditCancelToken *tok);
bool tripi_image_cancel_is_set(const TriPiImageEditCancelToken *tok);

/* Error helpers */
int         tripi_image_edit_error_http_status(TriPiImageEditError err);
const char *tripi_image_edit_error_str(TriPiImageEditError err);
const char *tripi_image_edit_mode_str(TriPiImageEditMode mode);
const char *tripi_image_family_str(TriPiImageFamily family);
const char *tripi_image_mask_class_str(TriPiImageMaskClass cls);

/* Default resource ceilings */
void tripi_image_edit_limits_default(TriPiImageEditLimits *limits);

/* Family lookup & capability query */
TriPiImageFamily    tripi_image_edit_family_from_name(const char *name);
TriPiImageEditError tripi_image_edit_family_caps(TriPiImageFamily family,
                                                 TriPiImageFamilyCaps *out_caps);

/* Strict capability gate: fails closed on unsupported family, unsupported mode
 * (e.g. requesting TRAINED_INPAINT on MASKED_LATENT_BLEND family), or missing /
 * dimension-mismatched VAE encoder weights. */
TriPiImageEditError tripi_image_edit_check_capability(TriPiImageFamily family,
                                                      TriPiImageEditOp op,
                                                      TriPiImageEditMode requested_mode,
                                                      bool encoder_ready,
                                                      int32_t encoder_latent_channels,
                                                      int32_t encoder_spatial_scale,
                                                      char *err_buf, size_t err_cap);

/* Verify required Wan 2.1 AutoencoderKLWan encoder tensors (84 encoder.* + 2 quant_conv.*)
 * exist in a checkpoint inventory before advertising Anima VAE-encode readiness. */
typedef bool (*TriPiImageHasTensorFn)(const char *tensor_name, void *ctx);

TriPiImageEditError tripi_image_edit_verify_wan_encoder_tensors(TriPiImageHasTensorFn has_tensor,
                                                                void *ctx,
                                                                char *out_missing,
                                                                size_t missing_cap,
                                                                char *err_buf,
                                                                size_t err_cap);

/* Verify required FLUX.2 AutoencoderKLFlux2 encoder tensors (106 encoder.* + 2 quant_conv.* +
 * bn.running_mean / bn.running_var) exist before advertising Ideogram 4 VAE-encode readiness. */
TriPiImageEditError tripi_image_edit_verify_flux2_encoder_tensors(TriPiImageHasTensorFn has_tensor,
                                                                  void *ctx,
                                                                  char *out_missing,
                                                                  size_t missing_cap,
                                                                  char *err_buf,
                                                                  size_t err_cap);

/* Overflow-checked peak working memory estimation (called BEFORE allocation). */
TriPiImageEditError tripi_image_edit_estimate_working_bytes(int32_t src_w,
                                                            int32_t src_h,
                                                            int32_t aligned_w,
                                                            int32_t aligned_h,
                                                            int32_t latent_channels,
                                                            int32_t vae_spatial_scale,
                                                            bool has_mask,
                                                            int32_t n_variants,
                                                            uint64_t backend_workspace_bytes,
                                                            TriPiImageWorkMemEstimate *out_est);

/* ============================================================================
 * Image Decoding, Orientation Normalization & Aspect-Preserving Alignment
 * ============================================================================ */

typedef struct {
    uint8_t              *rgba;            /* Always 4 bytes/pixel RGBA, row-major [H, W, 4] */
    int32_t               width;
    int32_t               height;
    int32_t               source_channels; /* Original channel count (1, 2, 3, or 4) */
    bool                  has_alpha;       /* True if source had alpha (ch=2/4 or PLTE+tRNS) */
    TriPiImageOrientation orientation;     /* Parsed from PNG eXIf tag 0x0112 or 1 (Normal) */
} TriPiImageBuf;

typedef struct {
    int32_t           src_w;
    int32_t           src_h;
    int32_t           aligned_w;  /* Multiple of align_stride */
    int32_t           aligned_h;  /* Multiple of align_stride */
    int32_t           lat_w;      /* aligned_w / vae_spatial_scale */
    int32_t           lat_h;      /* aligned_h / vae_spatial_scale */
    int32_t           align_stride;
    int32_t           vae_spatial_scale;
    TriPiImageFitMode fit_mode;
    /* Content rectangle inside aligned canvas (for CONTAIN_PAD) */
    int32_t           content_x;
    int32_t           content_y;
    int32_t           content_w;
    int32_t           content_h;
    /* Source crop rectangle (for COVER_CROP) */
    int32_t           crop_x;
    int32_t           crop_y;
    int32_t           crop_w;
    int32_t           crop_h;
    bool              is_identity; /* True when src == aligned with zero resize/pad/crop */
} TriPiImageAlignGeometry;

/* Header-only PNG IHDR inspection before decompression/allocation. */
TriPiImageEditError tripi_image_inspect_png_header(const uint8_t *png_bytes,
                                                   size_t png_len,
                                                   int32_t *out_w,
                                                   int32_t *out_h,
                                                   int32_t *out_channels,
                                                   TriPiImageOrientation *out_orient,
                                                   char *err_buf, size_t err_cap);

/* Bounded pure-C RFC 2083/1950/1951 PNG decoder (validates CRC-32, Adler-32,
 * IHDR ceilings, eXIf orientation, filters 0..4, stored/fixed/dynamic DEFLATE). */
TriPiImageEditError tripi_image_decode_png(const uint8_t *png_bytes,
                                           size_t png_len,
                                           const TriPiImageEditLimits *limits,
                                           TriPiImageBuf *out_img,
                                           char *err_buf, size_t err_cap);

/* Construct a validated TriPiImageBuf from raw 8-bit pixels (channels = 1, 2, 3, or 4). */
TriPiImageEditError tripi_image_buf_from_raw(const uint8_t *pixels,
                                             int32_t width,
                                             int32_t height,
                                             int32_t channels,
                                             TriPiImageOrientation orientation,
                                             const TriPiImageEditLimits *limits,
                                             TriPiImageBuf *out_img,
                                             char *err_buf, size_t err_cap);

void tripi_image_buf_free(TriPiImageBuf *img);

/* Normalize EXIF orientation 1..8 into upright orientation=1 (swaps W/H for 5..8). */
TriPiImageEditError tripi_image_normalize_orientation(const TriPiImageBuf *src,
                                                      TriPiImageBuf *dst,
                                                      char *err_buf, size_t err_cap);

/* Compute stride-aligned target geometry preserving aspect ratio. */
TriPiImageEditError tripi_image_compute_alignment(int32_t src_w,
                                                  int32_t src_h,
                                                  int32_t req_w,
                                                  int32_t req_h,
                                                  int32_t align_stride,
                                                  int32_t vae_spatial_scale,
                                                  int32_t min_dim,
                                                  int32_t max_dim,
                                                  uint64_t max_pixels,
                                                  TriPiImageFitMode fit_mode,
                                                  TriPiImageAlignGeometry *out_geom,
                                                  char *err_buf, size_t err_cap);

/* Apply computed geometric alignment to RGBA image (pad_rgba defaults to opaque black if NULL). */
TriPiImageEditError tripi_image_align_rgba(const TriPiImageBuf *src,
                                           const TriPiImageAlignGeometry *geom,
                                           const uint8_t pad_rgba[4],
                                           TriPiImageBuf *dst,
                                           char *err_buf, size_t err_cap);

/* Pixel conversions matching Wan 2.1 VAE [-1, 1] CHW <-> [0, 255] HWC RGB/RGBA. */
void tripi_image_rgba_to_chw_f32(const uint8_t *rgba, int32_t w, int32_t h, float *out_chw_3xhxw);
void tripi_image_chw_f32_to_rgb_u8(const float *chw_3xhxw, int32_t w, int32_t h, uint8_t *out_rgb_hwc);

/* ============================================================================
 * Mask Extraction, Alignment & Latent Grid Downsampling
 * ============================================================================ */

typedef struct {
    float               min_val;
    float               max_val;
    float               mean_val;
    size_t              zero_cells;
    size_t              full_cells;
    size_t              partial_cells;
    size_t              total_cells;
    TriPiImageMaskClass mask_class;
} TriPiImageMaskStats;

typedef struct {
    float              *pixel_mask;  /* [aligned_h * aligned_w] in [0.0=preserve, 1.0=replace] */
    float              *latent_mask; /* [lat_h * lat_w] in [0.0=preserve, 1.0=replace] */
    int32_t             aligned_w;
    int32_t             aligned_h;
    int32_t             lat_w;
    int32_t             lat_h;
    TriPiImageMaskStats stats;
} TriPiImageMask;

/* Extract pixel mask (aligned to geom) and latent-grid mask with explicit
 * zero/full/partial classification. Requires mask dims == (geom->src_w, geom->src_h).
 * binarize_thresh <= 0.0f keeps soft weights; > 0.0f binarizes at threshold. */
TriPiImageEditError tripi_image_prepare_mask(const TriPiImageBuf *mask_img,
                                             const TriPiImageAlignGeometry *geom,
                                             TriPiImageMaskSource source,
                                             float binarize_thresh,
                                             TriPiImageMask *out_mask,
                                             char *err_buf, size_t err_cap);

/* Build an explicit uniform mask (0.0f for zero-mask or 1.0f for full-mask/variations). */
TriPiImageEditError tripi_image_mask_uniform(int32_t aligned_w,
                                             int32_t aligned_h,
                                             int32_t lat_w,
                                             int32_t lat_h,
                                             float value,
                                             TriPiImageMask *out_mask,
                                             char *err_buf, size_t err_cap);

/* Classify and validate any latent mask buffer [lat_h * lat_w]. */
TriPiImageEditError tripi_image_mask_classify(const float *latent_mask,
                                              int32_t lat_w,
                                              int32_t lat_h,
                                              TriPiImageMaskStats *out_stats);

void tripi_image_mask_free(TriPiImageMask *mask);

/* ============================================================================
 * Deterministic Seeded Noise, Latent Scaling, Schedules & Masked Blending
 * ============================================================================ */

typedef struct {
    uint64_t seed;
    uint64_t state;
} TriPiImageEditSeed;

typedef struct {
    int32_t channels;
    float   mean[TRIPI_IMGEDIT_MAX_LATENT_CHANNELS];
    float   std[TRIPI_IMGEDIT_MAX_LATENT_CHANNELS];
} TriPiImageLatentNorm;

typedef struct {
    TriPiImageScheduleKind kind;
    int32_t                total_steps;   /* Full schedule length (e.g. 28) */
    int32_t                start_index;   /* First active step index [0..total_steps-1] */
    int32_t                active_steps;  /* Number of denoising steps executed [1..total_steps] */
    float                  strength;      /* Validated in (0, 1] */
    float                  shift;         /* FlowMatch shift (> 0) */
    float                  sigmas[TRIPI_IMGEDIT_MAX_STEPS + 1];     /* [0..total_steps], last = 0.0 */
    float                  alpha_bars[TRIPI_IMGEDIT_MAX_STEPS + 1]; /* DDIM alpha_bar, last = 1.0 */
} TriPiImageSchedule;

/* Deterministic SplitMix64 + Box-Muller RNG (matches tripi_anima_randn bit-for-bit). */
void     tripi_image_seed_init(TriPiImageEditSeed *rng, uint64_t seed);
uint64_t tripi_image_seed_next_u64(TriPiImageEditSeed *rng);
uint64_t tripi_image_seed_derive_variant(uint64_t base_seed, uint32_t variant_index);
void     tripi_image_seed_fill_randn(TriPiImageEditSeed *rng, float *out, size_t n);

/* Wan 2.1 16-channel latent normalization preset & scale/unscale helpers. */
void                tripi_image_latent_norm_wan21(TriPiImageLatentNorm *norm);
void                tripi_image_latent_norm_identity(TriPiImageLatentNorm *norm, int32_t channels);
TriPiImageEditError tripi_image_latent_normalize(const float *z_raw,
                                                 float *z_norm,
                                                 int32_t channels,
                                                 int32_t lat_h,
                                                 int32_t lat_w,
                                                 const TriPiImageLatentNorm *norm);
TriPiImageEditError tripi_image_latent_denormalize(const float *z_norm,
                                                   float *z_raw,
                                                   int32_t channels,
                                                   int32_t lat_h,
                                                   int32_t lat_w,
                                                   const TriPiImageLatentNorm *norm);

/* Build rectified-flow (FlowMatch) or DDIM strength-to-timestep schedule. */
TriPiImageEditError tripi_image_schedule_build(TriPiImageScheduleKind kind,
                                               int32_t total_steps,
                                               float strength,
                                               float shift,
                                               TriPiImageSchedule *out_sched,
                                               char *err_buf, size_t err_cap);

/* Compute forward-noised original latent z_orig_t at schedule index step_idx:
 *   Rectified Flow: (1 - sigma) * z_orig + sigma * eps
 *   DDIM:           sqrt(alpha_bar) * z_orig + sqrt(1 - alpha_bar) * eps */
TriPiImageEditError tripi_image_latent_forward_noise(const TriPiImageSchedule *sched,
                                                     int32_t step_idx,
                                                     const float *z_orig,
                                                     const float *eps,
                                                     size_t n_elems,
                                                     float *z_orig_t_out);

/* Step-by-step masked latent blend across [C, lat_h, lat_w]:
 *   z_out[c,y,x] = (1 - m[y,x]) * z_orig_t[c,y,x] + m[y,x] * z_pred_t[c,y,x]
 * Exact short-circuit for m == 0.0f (bit-identical z_orig_t) and m == 1.0f (z_pred_t). */
TriPiImageEditError tripi_image_latent_blend(const float *z_orig_t,
                                             const float *z_pred_t,
                                             const float *latent_mask_hxw,
                                             int32_t channels,
                                             int32_t lat_h,
                                             int32_t lat_w,
                                             float *z_out);

/* Advance one denoising step from z_curr at sched index step_idx using model prediction
 * (velocity v for RECTIFIED_FLOW; noise eps_pred for DDIM). */
TriPiImageEditError tripi_image_schedule_step(const TriPiImageSchedule *sched,
                                              int32_t step_idx,
                                              const float *z_curr,
                                              const float *model_pred,
                                              size_t n_elems,
                                              float *z_pred_next_out);

/* ============================================================================
 * Bounded Streaming multipart/form-data Parser & Edits/Variations Requests
 * ============================================================================ */

typedef struct {
    uint32_t max_parts;          /* Default 16 (<= HARD_MAX_PARTS) */
    uint64_t max_total_bytes;    /* Default 36 MiB */
    uint64_t max_part_bytes;     /* Default 16 MiB */
    uint32_t max_header_bytes;   /* Default 8 KiB per part */
    uint32_t max_preamble_bytes; /* Default 4 KiB */
    uint32_t max_epilogue_bytes; /* Default 512 B */
} TriPiMultipartLimits;

typedef struct {
    uint32_t part_index;
    char     name[TRIPI_MP_MAX_NAME_LEN + 1u];
    bool     has_filename;
    char     filename[TRIPI_MP_MAX_FILENAME_LEN + 1u];
    bool     has_content_type;
    char     content_type[TRIPI_MP_MAX_CONTENT_TYPE_LEN + 1u];
} TriPiMultipartPartMeta;

typedef struct {
    TriPiImageEditError (*on_part_begin)(const TriPiMultipartPartMeta *meta, void *user,
                                         char *err_buf, size_t err_cap);
    TriPiImageEditError (*on_part_data)(const TriPiMultipartPartMeta *meta,
                                        const uint8_t *data, size_t len, void *user,
                                        char *err_buf, size_t err_cap);
    TriPiImageEditError (*on_part_end)(const TriPiMultipartPartMeta *meta,
                                       uint64_t part_bytes, void *user,
                                       char *err_buf, size_t err_cap);
    void *user;
} TriPiMultipartCallbacks;

typedef struct TriPiMultipartParser TriPiMultipartParser;

void tripi_multipart_limits_default(TriPiMultipartLimits *limits);

/* Extract and strictly validate boundary from Content-Type: multipart/form-data; boundary=... */
TriPiImageEditError tripi_multipart_extract_boundary(const char *content_type,
                                                     char *out_boundary,
                                                     size_t out_cap,
                                                     char *err_buf, size_t err_cap);

/* Validate uploaded part filename (rejects empty, NUL, control chars, /, \, ..). */
bool tripi_multipart_filename_valid(const char *filename);

/* Validate image MIME type for image/mask parts (rejects HTML/SVG/JS/script types). */
bool tripi_multipart_image_mime_allowed(const char *content_type,
                                        char *out_norm, size_t out_cap);

/* Incremental streaming parser (O(1) internal boundary tail holdback). */
TriPiMultipartParser *tripi_multipart_init(const char *content_type,
                                           const TriPiMultipartLimits *limits,
                                           const TriPiMultipartCallbacks *cbs,
                                           TriPiImageEditError *out_err,
                                           char *err_buf, size_t err_cap);
TriPiImageEditError   tripi_multipart_feed(TriPiMultipartParser *p,
                                           const uint8_t *data, size_t len,
                                           char *err_buf, size_t err_cap);
TriPiImageEditError   tripi_multipart_finish(TriPiMultipartParser *p,
                                             char *err_buf, size_t err_cap);
uint32_t              tripi_multipart_part_count(const TriPiMultipartParser *p);
uint64_t              tripi_multipart_total_bytes(const TriPiMultipartParser *p);
void                  tripi_multipart_destroy(TriPiMultipartParser *p);

/* Bounded one-shot convenience wrapper streaming body through TriPiMultipartParser. */
TriPiImageEditError tripi_multipart_parse(const char *content_type,
                                          const uint8_t *body,
                                          size_t body_len,
                                          const TriPiMultipartLimits *limits,
                                          const TriPiMultipartCallbacks *cbs,
                                          char *err_buf, size_t err_cap);

/* Parsed POST /v1/images/edits or POST /v1/images/variations multipart request. */
typedef struct {
    TriPiImageEditOp         op;
    uint8_t                 *image_bytes;
    size_t                   image_len;
    char                     image_filename[TRIPI_MP_MAX_FILENAME_LEN + 1u];
    char                     image_content_type[TRIPI_MP_MAX_CONTENT_TYPE_LEN + 1u];
    uint8_t                 *mask_bytes;
    size_t                   mask_len;
    char                     mask_filename[TRIPI_MP_MAX_FILENAME_LEN + 1u];
    char                     mask_content_type[TRIPI_MP_MAX_CONTENT_TYPE_LEN + 1u];
    char                    *prompt; /* Required for EDIT; rejected for VARIATION */
    size_t                   prompt_len;
    char                     model[TRIPI_ART_MODEL_ID_MAX + 1u];
    int32_t                  n;      /* [1..TRIPI_IMGEDIT_MAX_N], default 1 */
    int32_t                  width;  /* 0 if size omitted (derive from source) */
    int32_t                  height; /* 0 if size omitted (derive from source) */
    float                    strength; /* (0, 1], default 0.75 */
    uint64_t                 seed;
    bool                     has_seed;
    TriPiImageResponseFormat response_format; /* Default TRIPI_IMG_RESP_FMT_B64_JSON */
} TriPiImageEditRequest;

TriPiImageEditError tripi_image_edit_parse_multipart_edits(const char *content_type,
                                                           const uint8_t *body,
                                                           size_t body_len,
                                                           const TriPiMultipartLimits *limits,
                                                           TriPiImageEditRequest *out_req,
                                                           char *err_buf, size_t err_cap);

TriPiImageEditError tripi_image_edit_parse_multipart_variations(const char *content_type,
                                                                const uint8_t *body,
                                                                size_t body_len,
                                                                const TriPiMultipartLimits *limits,
                                                                TriPiImageEditRequest *out_req,
                                                                char *err_buf, size_t err_cap);

void tripi_image_edit_request_free(TriPiImageEditRequest *req);

/* Incremental streaming multipart request collector for HTTP body sinks
 * (feeds wire slices directly into TriPiMultipartParser with zero full-body
 * raw multipart buffering). */
typedef struct TriPiImageEditStreamParser TriPiImageEditStreamParser;

TriPiImageEditStreamParser *tripi_image_edit_stream_init(TriPiImageEditOp op,
                                                         const char *content_type,
                                                         const TriPiMultipartLimits *limits,
                                                         TriPiImageEditError *out_err,
                                                         char *err_buf, size_t err_cap);
TriPiImageEditError         tripi_image_edit_stream_feed(TriPiImageEditStreamParser *sp,
                                                         const uint8_t *data, size_t len,
                                                         char *err_buf, size_t err_cap);
TriPiImageEditError         tripi_image_edit_stream_finish(TriPiImageEditStreamParser *sp,
                                                           TriPiImageEditRequest *out_req,
                                                           char *err_buf, size_t err_cap);
void                        tripi_image_edit_stream_destroy(TriPiImageEditStreamParser *sp);

/* ============================================================================
 * End-to-End Execution Pipeline & D4 Artifact Store Delivery
 * ============================================================================ */

typedef struct {
    TriPiImageFamily     family;
    TriPiImageEditMode   mode;
    bool                 encoder_ready;
    int32_t              latent_channels;
    int32_t              vae_spatial_scale;
    bool                 use_latent_norm;
    TriPiImageLatentNorm latent_norm;
    /* Encode [-1, 1] CHW FP32 [3, H, W] -> raw latents [C, lat_h, lat_w]. */
    int (*vae_encode)(const float *rgb_chw_f32, int32_t w, int32_t h,
                      float *out_latents, int32_t lat_w, int32_t lat_h,
                      void *ctx, char *err_buf, size_t err_cap);
    /* Denoise step at (z_curr, sigma): write predicted velocity (RECTIFIED_FLOW)
     * or noise (DDIM) into out_pred [C, lat_h, lat_w]. */
    int (*denoise_step)(const float *z_curr, int32_t channels, int32_t lat_h, int32_t lat_w,
                        float sigma, int32_t step_idx, int32_t total_steps,
                        const char *prompt,
                        float *out_pred, void *ctx, char *err_buf, size_t err_cap);
    /* Decode raw latents [C, lat_h, lat_w] -> [-1, 1] CHW FP32 [3, H, W]. */
    int (*vae_decode)(const float *latents, int32_t lat_w, int32_t lat_h,
                      float *out_rgb_chw_f32, int32_t w, int32_t h,
                      void *ctx, char *err_buf, size_t err_cap);
    void *ctx;
} TriPiImageEditBackend;

typedef void (*TriPiImageEditProgressCb)(int32_t variant_idx, int32_t step,
                                         int32_t active_steps, float sigma, void *user);

typedef struct {
    TriPiImageEditMode               requested_mode; /* UNSUPPORTED = auto from family caps */
    TriPiImageFitMode                fit_mode;       /* Default CONTAIN_PAD */
    TriPiImageMaskSource             mask_source;    /* Default AUTO */
    float                            mask_binarize_thresh; /* <= 0 keeps soft mask */
    int32_t                          steps;          /* <= 0 uses family default */
    float                            shift;          /* <= 0 uses family default */
    bool                             capture_final_latents; /* Optional diagnostic copy */
    TriPiImageEditLimits             limits;
    const TriPiImageEditCancelToken *cancel_token;   /* Optional lock-free atomic cancel */
    TriPiImageCancelFn               should_cancel;  /* Optional cooperative callback */
    void                            *cancel_user;
    TriPiImageEditProgressCb         on_progress;    /* Optional step progress callback */
    void                            *progress_user;
} TriPiImageEditExecOpts;

typedef struct {
    uint8_t *png_bytes;
    size_t   png_len;
    uint8_t *rgb_u8;          /* Optional [H * W * 3] decoded output pixels */
    float   *final_latents;   /* Populated when opts->capture_final_latents == true */
    size_t   final_latent_elems;
    int32_t  width;
    int32_t  height;
    uint64_t variant_seed;
    char     png_sha256[TRIPI_SHA256_HEX];
} TriPiImageEditVariant;

typedef struct {
    TriPiImageFamily          family;
    TriPiImageEditMode        effective_mode;
    TriPiImageAlignGeometry   geometry;
    TriPiImageMaskStats       mask_stats;
    TriPiImageWorkMemEstimate mem_estimate;
    int32_t                   steps_requested;
    int32_t                   steps_executed;
    int32_t                   variants_completed;
    bool                      cancelled;
    TriPiImageEditVariant     variants[TRIPI_IMGEDIT_MAX_N];
} TriPiImageEditResult;

void tripi_image_edit_exec_opts_default(TriPiImageEditExecOpts *opts);

/* Run full validated edit/variation pipeline (capability gate -> PNG decode ->
 * orientation normalize -> geometry alignment -> memory budget check -> mask
 * alignment -> VAE encode -> strength schedule -> masked latent blending ->
 * VAE decode -> PNG encode). */
TriPiImageEditError tripi_image_edit_execute(const TriPiImageEditRequest *req,
                                             const TriPiImageEditBackend *backend,
                                             const TriPiImageEditExecOpts *opts,
                                             TriPiImageEditResult *out_res,
                                             char *err_buf, size_t err_cap);

void tripi_image_edit_result_free(TriPiImageEditResult *res);

/* Format OpenAI-compatible JSON response for edits/variations:
 *   - b64_json (default): emits {"created":...,"data":[{"b64_json":"..."},...]}
 *     without touching TriPiArtifactStore.
 *   - url: publishes each variant via D4 tripi_artifact_publish_image() as a
 *     tenant-owned expiring img-<hex> artifact and emits URL metadata (rolling
 *     back any partial multi-variant publications on error). */
TriPiImageEditError tripi_image_edit_deliver_response(const TriPiImageEditResult *res,
                                                      TriPiImageResponseFormat response_format,
                                                      TriPiArtifactStore *artifact_store,
                                                      const TriPiAuthPrincipal *principal,
                                                      double url_ttl_sec_override,
                                                      int64_t created_at,
                                                      bool include_tripi_stats,
                                                      TriPiJsonBuf *out_json,
                                                      TriPiArtifactInfo *out_artifacts,
                                                      size_t out_artifacts_cap,
                                                      size_t *out_artifact_count,
                                                      char *err_buf, size_t err_cap);

/* ============================================================================
 * Real Anima (Wan 2.1 VAE + Cosmos DiT) & Ideogram 4 (FLUX.2 VAE + DiT)
 * Edit/Variation Backend Adapters & Thread-Safe Backend Registry
 * ============================================================================ */

#define TRIPI_IMGEDIT_REGISTRY_MAX 16u

/* Concrete adapter binding real Wan 2.1 AutoencoderKLWan VAE + Cosmos DiT +
 * optional Anima text encoder callbacks into a TriPiImageEditBackend without
 * creating hard link dependencies from standalone image-edit unit tests. */
typedef struct TriPiImageEditAnimaCtx {
    void  *vae;      /* TriPiAnimaVae * */
    void  *dit;      /* TriPiAnimaDit * (optional if custom denoise_step_override set) */
    void  *text_enc; /* Optional TriPiAnimaTextEncoder * */

    /* Bound Wan 2.1 VAE + Cosmos DiT + Text Encoder function pointers */
    bool (*vae_has_encoder)(const void *vae);
    int  (*vae_encode)(void *vae, const float *rgb_chw_f32, int height, int width,
                       bool normalize_latents, bool use_tiling,
                       float *out_latents_16xHxW, char *err, size_t err_cap);
    int  (*vae_decode)(void *vae, const float *latents_16xHxW, int lat_h, int lat_w,
                       bool unscale_latents, bool use_tiling,
                       float *out_rgb_f32, uint8_t *out_rgb_u8, char *err, size_t err_cap);
    int  (*dit_forward)(void *dit, const float *latent_in, int batch_size,
                        int lat_h, int lat_w, float sigma,
                        const float *ctx_embeds, int ctx_len, float *vel_out);
    int  (*text_encode)(void *text_enc, const char *prompt,
                        float *out_embeds, int *out_n_tokens, char *err, size_t err_cap);

    /* Optional precomputed embeddings [ctx_len, ctx_dim] (used when text_enc == NULL) */
    const float *cond_embeds;
    const float *uncond_embeds;
    int          ctx_len;  /* Default 512 (TRIPI_ANIMA_TEXT_SEQ_LEN) */
    int          ctx_dim;  /* Default 1024 (TRIPI_ANIMA_TEXT_DIM) */
    float        cfg_scale; /* Default 4.5; <= 1.0 disables CFG (B=1) */
    bool         vae_tiling;

    /* Internal prompt embedding cache (owned; freed via tripi_image_edit_anima_ctx_free_cache) */
    char  *cached_prompt;
    float *cached_cond;
    size_t cached_elems;
} TriPiImageEditAnimaCtx;

void tripi_image_edit_anima_ctx_init(TriPiImageEditAnimaCtx *ctx);
void tripi_image_edit_anima_ctx_free_cache(TriPiImageEditAnimaCtx *ctx);

/* Populate TriPiImageEditBackend for Anima-Gem-2.9B using real Wan 2.1 VAE + Cosmos DiT
 * callbacks. Sets encoder_ready = (ctx->vae && ctx->vae_has_encoder(ctx->vae)) so
 * decoder-only checkpoints fail closed cleanly with HTTP 501. */
TriPiImageEditError tripi_image_edit_backend_init_anima(TriPiImageEditAnimaCtx *ctx,
                                                        TriPiImageEditBackend *out_backend,
                                                        char *err_buf, size_t err_cap);

/* Concrete adapter binding real FLUX.2 32-ch KL VAE (with 2x2-patched 128-ch BN) +
 * Ideogram 4 Single-Stream DiT callbacks into a TriPiImageEditBackend. */
typedef struct TriPiImageEditIdeogram4Ctx {
    void  *vae;        /* TriPiIdeogram4Vae * */
    void  *cond_dit;   /* TriPiIdeogram4Dit * */
    void  *uncond_dit; /* Optional TriPiIdeogram4Dit * (NULL reuses cond_dit) */

    /* Bound FLUX.2 VAE + Ideogram 4 DiT function pointers */
    bool (*vae_has_encoder)(const void *vae);
    int  (*vae_encode)(const void *vae, const float *rgb_chw_f32, int height, int width,
                       float *out_latents_chw, char *err, size_t err_cap);
    int  (*vae_decode)(const void *vae, const float *latents_chw, int lat_h, int lat_w,
                       float *out_rgb_f32, uint8_t *out_rgb_u8, char *err, size_t err_cap);
    int  (*vae_norm_chw)(const void *vae, const float *lat_in_chw, int lat_h, int lat_w,
                         float *lat_out_chw);
    int  (*vae_denorm_chw)(const void *vae, const float *lat_in_chw, int lat_h, int lat_w,
                           float *lat_out_chw);
    int  (*dit_forward)(const void *dit, const float *llm_features, const float *x,
                        int seq_len, float t_scalar, const int32_t *position_ids,
                        const int32_t *segment_ids, const int32_t *indicator,
                        float *out_velocity);
    void (*patchify)(const float *latent_chw, int ae_ch, int grid_h, int grid_w,
                     int patch_size, float *out_tokens);
    void (*unpatchify)(const float *tokens, int ae_ch, int grid_h, int grid_w,
                       int patch_size, bool apply_latent_norm, float *out_latent_chw);
    void (*build_meta)(int num_text_tokens, int grid_h, int grid_w,
                       int32_t *out_pos_ids, int32_t *out_seg_ids, int32_t *out_indicator);

    /* Conditioning & architecture config */
    const float *text_features;   /* Optional [num_text_tokens, llm_features_dim] */
    int          num_text_tokens; /* 0 if unconditional / variation */
    int          llm_features_dim;
    int          ae_channels;     /* Default 32 */
    int          patch_size;      /* Default 2 */
    float        guidance_scale;  /* Default 7.0; <= 1.0 skips uncond branch */
} TriPiImageEditIdeogram4Ctx;

void tripi_image_edit_ideogram4_ctx_init(TriPiImageEditIdeogram4Ctx *ctx);

/* Populate TriPiImageEditBackend for Ideogram 4 using real FLUX.2 32-ch VAE +
 * Ideogram 4 DiT callbacks (applying 2x2-patched 128-ch BN eps=1e-4 and exact
 * t_i4 = 1 - sigma / v_fm = -v_i4 FlowMatch sign conversion).
 * Sets encoder_ready = (ctx->vae && ctx->vae_has_encoder(ctx->vae)) so checkpoints
 * omitting encoder.* fail closed cleanly with HTTP 501. */
TriPiImageEditError tripi_image_edit_backend_init_ideogram4(TriPiImageEditIdeogram4Ctx *ctx,
                                                            TriPiImageEditBackend *out_backend,
                                                            char *err_buf, size_t err_cap);

/* Thread-safe registry mapping model IDs / family names to TriPiImageEditBackend
 * instances (zero mutable globals; instance-owned mutex). */
typedef struct TriPiImageEditRegistry TriPiImageEditRegistry;

TriPiImageEditRegistry *tripi_image_edit_registry_create(void);
void                    tripi_image_edit_registry_destroy(TriPiImageEditRegistry *reg);

TriPiImageEditError tripi_image_edit_registry_register(TriPiImageEditRegistry *reg,
                                                       const char *model_id,
                                                       const TriPiImageEditBackend *backend,
                                                       bool is_default);
TriPiImageEditError tripi_image_edit_registry_unregister(TriPiImageEditRegistry *reg,
                                                         const char *model_id);
bool                tripi_image_edit_registry_resolve(const TriPiImageEditRegistry *reg,
                                                      const char *model_id_opt,
                                                      TriPiImageEditBackend *out_backend);
size_t              tripi_image_edit_registry_count(const TriPiImageEditRegistry *reg);

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_IMAGE_EDIT_H */
