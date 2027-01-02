/*
 * tripi_mm.h - Pure-C Multimodal Vision Encoder, Scoped Video Demuxers,
 *              Pipelined Linlon VPU -> ViT Runner, and Token/Embedding Splice.
 */
#ifndef TRIPI_MM_H
#define TRIPI_MM_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "tripi_gguf.h"
#include "tripi_json.h"
#include "tripi_tokenizer.h"

#ifdef __cplusplus
extern "C" {
#endif

#define TRIPI_MM_MAX_MEDIA_BYTES (32u * 1024u * 1024u)
#define TRIPI_MM_MAX_ITEMS       16
#define TRIPI_MM_MAX_FRAMES      8
#define TRIPI_MM_MAX_TILES       10 /* 1 overview + up to 9 slices (MiniCPM-V-4.7) */

typedef struct TriPiMmContext TriPiMmContext;

typedef struct {
    int   arch;            /* 1=GEMMA4V, 2=QWEN3VL, 3=SIGLIP, 4=MUSE_GLIMMER, 5=LFM3VL, 6=MINICPMV47 */
    int   n_layers;
    int   H;
    int   FF;
    int   n_heads;
    int   patch_size;
    int   n_merge;
    int   proj_dim;
    int   image_size;
    bool  gpu_active;
    bool  vpu_enabled;
    char  vpu_device[128];
    char  proj_type[64];
    char  mmproj_fp[32];
    int   max_slice_nums;
    float vis_gpu_frac;      /* Resolved Mali ViT fraction passed to GPU attach (0 = CPU-only) */
    bool  vis_gpu_frac_auto; /* true when gpu_frac was finite and < 0 (TRIPI_MM_VIS_GPU_FRAC_AUTO) */
    int   vit_weight_type;   /* Dominant GGML type of the ViT block linears (-1 if none) */
} TriPiMmInfo;

/* tripi_mm_open gpu_frac sentinel: any finite negative value resolves the Mali-G720 ViT fraction
 * from the mmproj ViT weight format via tripi_mm_resolve_vis_gpu_frac(). Non-finite values fail
 * closed to 0.0f (CPU-only). */
#define TRIPI_MM_VIS_GPU_FRAC_AUTO    (-1.0f)
/* Historical Mali-G720 hybrid split, still the auto choice for non-BF16 (e.g. Q8_0) mmproj. */
#define TRIPI_MM_VIS_GPU_FRAC_DEFAULT 0.24f

/* Auto Mali ViT fraction policy. Non-finite inputs fail closed to 0.0f (CPU-only). Explicit finite
 * fractions (requested >= 0) pass through unchanged. For auto (finite requested < 0), BF16 ViT
 * weights on a CPU with BFMMLA run CPU-only: on v3.2.1 CIX P1 the CPU BFMMLA ViT (2,504.5 ms)
 * beats the 0.24 Mali hybrid split (2,724.6 ms). Every other weight format keeps
 * TRIPI_MM_VIS_GPU_FRAC_DEFAULT. */
float tripi_mm_resolve_vis_gpu_frac(float requested, int vit_weight_ggml_type, bool cpu_bfmmla);

/* Most frequent GGML type among n weight types (ties keep the first seen); -1 when n == 0. */
int tripi_mm_dominant_ggml_type(const int *types, size_t n);

/* True when the vision kernels were built with BFMMLA and the running CPU reports BF16. */
bool tripi_mm_cpu_has_bfmmla(void);

typedef struct {
    uint32_t codec_fourcc;
    uint32_t width;
    uint32_t height;
    int      n_aus;
    uint8_t **au_data;
    size_t   *au_len;
    uint64_t *au_pts_us;
    uint8_t  *au_keyframe;
} TriPiVideoStream;

typedef struct {
    float   *embeds;         /* [n_tokens * proj_dim] float32 (caller frees) */
    int      n_tokens;
    int      proj_dim;
    int      img_w;
    int      img_h;
    int      n_frames;
    bool     used_vpu;
    bool     cache_hit;
    double   vpu_ms;
    double   prep_ms;
    double   encode_ms;
    uint32_t vpu_pixfmt;
    uint64_t frame_pts_us[TRIPI_MM_MAX_FRAMES];
    /* Multi-tile LLaVA-UHD slice metadata (MiniCPM-V-4.7) */
    int      slice_rows;
    int      slice_cols;
    int      n_tiles;
    int      tile_tok_counts[TRIPI_MM_MAX_TILES];
    int      tile_grid_h[TRIPI_MM_MAX_TILES];
    int      tile_grid_w[TRIPI_MM_MAX_TILES];
} TriPiMmEncodeResult;

typedef struct {
    bool     has_media;
    int      n_messages;
    TriPiChatMessage *text_msgs;      /* Rewritten messages with ordered markers */
    char   **owned_strings;           /* Owned message content strings */
    int      n_owned_strings;

    int      n_items;
    char     markers[TRIPI_MM_MAX_ITEMS][48];
    int      item_tok_counts[TRIPI_MM_MAX_ITEMS][TRIPI_MM_MAX_FRAMES];
    int      item_n_frames[TRIPI_MM_MAX_ITEMS];

    float   *vis_embeds;              /* [n_vis_tokens * proj_dim] float32 */
    int      n_vis_tokens;
    int      proj_dim;
    int      n_images;
    int      n_video_frames;
    bool     used_vpu;
    bool     any_cache_hit;
    double   vpu_ms;
    double   prep_ms;
    double   encode_ms;
    char     media_digest[32];        /* 24-hex SHA-256 identity for prefix cache keys */

    /* MiniCPM-V-4.7 architecture & per-item tile grid metadata (zero-init safe) */
    int      vis_arch;
    bool     item_is_video[TRIPI_MM_MAX_ITEMS];
    int      item_slice_rows[TRIPI_MM_MAX_ITEMS];
    int      item_slice_cols[TRIPI_MM_MAX_ITEMS];
    int      item_n_tiles[TRIPI_MM_MAX_ITEMS];
    int      item_tile_tok_counts[TRIPI_MM_MAX_ITEMS][TRIPI_MM_MAX_TILES];
    int      item_tile_grid_h[TRIPI_MM_MAX_ITEMS][TRIPI_MM_MAX_TILES];
    int      item_tile_grid_w[TRIPI_MM_MAX_ITEMS][TRIPI_MM_MAX_TILES];
} TriPiMmPrepared;

typedef struct {
    int overview_w;
    int overview_h;
    int slice_rows;  /* 0 when overview-only */
    int slice_cols;  /* 0 when overview-only */
    int refine_w;    /* slice_w * slice_cols, or 0 when overview-only */
    int refine_h;    /* slice_h * slice_rows, or 0 when overview-only */
    int slice_w;
    int slice_h;
} TriPiMinicpmSlicePlan;

/* Open mmproj GGUF, attach optional Mali-G720 GPU shaders, and configure Linlon VPU. */
TriPiMmContext *tripi_mm_open(
    const char *mmproj_path,
    const char *lib_dir,
    const char *spv_dir,
    int use_vpu,               /* -1=auto (/dev/video0), 0=off, 1=on */
    const char *vpu_device,    /* NULL -> "/dev/video0" */
    int n_threads,             /* 0 -> 8 */
    float gpu_frac,            /* e.g. 0.24f, 0.0f = CPU-only, < 0 = TRIPI_MM_VIS_GPU_FRAC_AUTO */
    int gpu_mode,              /* 1=bf16 (default), 2=i8 */
    int default_vision_size,   /* 0 -> projector default (240/256) */
    char *err_buf,
    size_t err_cap
);
void tripi_mm_close(TriPiMmContext *mm);
void tripi_mm_info(const TriPiMmContext *mm, TriPiMmInfo *out);

/* Align requested width/height to positive multiples of (patch_size * n_merge). */
void tripi_mm_align_resolution(const TriPiMmContext *mm, int req_w, int req_h, int *out_w, int *out_h);

/* Aspect-ratio-preserving smart grid sizing for Qwen3.5 / Bonsai-2 (2B/4B/9B) ViT. */
void tripi_mm_qwen3vl_grid_size(int src_w, int src_h, int step, int max_tokens, int *out_w, int *out_h);

/* Aspect-ratio-preserving smart grid sizing for LFM3-VL (min_tokens=64, max_tokens=256 default). */
void tripi_mm_lfm3vl_grid_size(int src_w, int src_h, int step, int min_tokens, int max_tokens, int *out_w, int *out_h);

/* Exact MiniCPM-V-4.7 LLaVA-UHD overview + slice geometry planner. */
void tripi_mm_minicpmv_slice_plan(
    int src_w, int src_h, int scale_resolution, int patch_size,
    int merge_factor, int max_slice_nums, bool slice_mode,
    TriPiMinicpmSlicePlan *out);

/* Count total spliced tokens emitted for prep item `item_idx` (matches tripi_mm_splice_prompt). */
int32_t tripi_mm_count_item_tokens(
    const TriPiTokenizer *tok, const TriPiMmPrepared *prep,
    int item_idx, int image_local_idx);

/* Compute exact MiniCPM-V-4.7 Canvas M-RoPE [3 * n_prompt] (T, H, W) positions and rope_delta.
 * Caller frees *out_pos_3xn. Returns 0 on success, negative errno on failure. */
int tripi_mm_compute_canvas_mrope(
    const TriPiTokenizer *tok, const TriPiMmPrepared *prep,
    const int32_t *prompt_ids, int32_t n_prompt,
    int32_t **out_pos_3xn, int32_t *out_rope_delta);

/* Apply PrismML inverse Hadamard (+ explicit sign vector) to dequantized token_embd rows.
 * Supports Bonsai-2 2B/4B (block_size=512), 9B (block_size=4096), and 27B (block_size=1024).
 * Returns 1 if transform applied, 0 if not applicable, negative errno on invalid metadata. */
int tripi_mm_apply_prism_inverse_hadamard(const TriPiGguf *gguf, float *embs, int n_rows, int H);

/* Scoped container demuxers (Annex-B H.264/HEVC, IVF AV1/VP9/VP8, nonfragmented unencrypted single-track MP4). */
int  tripi_mm_demux_annexb(const uint8_t *data, size_t len, uint32_t codec_fourcc,
                           uint32_t hint_w, uint32_t hint_h, TriPiVideoStream *out,
                           char *err_buf, size_t err_cap);
int  tripi_mm_demux_ivf(const uint8_t *data, size_t len, TriPiVideoStream *out,
                        char *err_buf, size_t err_cap);
int  tripi_mm_demux_mp4(const uint8_t *data, size_t len, TriPiVideoStream *out,
                        char *err_buf, size_t err_cap);
int  tripi_mm_demux_auto(const uint8_t *data, size_t len, const char *codec_hint,
                         uint32_t hint_w, uint32_t hint_h, TriPiVideoStream *out,
                         char *err_buf, size_t err_cap);
void tripi_mm_video_stream_free(TriPiVideoStream *vs);

/* Decode + encode still images (PNG/JPEG/BMP/PPM/GIF/TGA) or raw RGB888. */
int  tripi_mm_encode_rgb8(TriPiMmContext *mm, const uint8_t *rgb, int src_w, int src_h, int src_stride,
                          int target_w, int target_h, TriPiMmEncodeResult *out,
                          char *err_buf, size_t err_cap);
int  tripi_mm_encode_image_bytes(TriPiMmContext *mm, const uint8_t *raw, size_t raw_len,
                                 int target_w, int target_h, TriPiMmEncodeResult *out,
                                 char *err_buf, size_t err_cap);

/* Pipelined Linlon VPU decode + A520 prep + Mali/CPU ViT encode (PTS-based frame sampling). */
int  tripi_mm_encode_video_bytes(TriPiMmContext *mm, const uint8_t *raw, size_t raw_len,
                                 const char *codec_hint, int max_frames,
                                 int target_w, int target_h, TriPiMmEncodeResult *out,
                                 char *err_buf, size_t err_cap);

void tripi_mm_encode_result_free(TriPiMmEncodeResult *res);

/* Load raw media bytes from data:...;base64,..., file://..., or local filesystem path. */
int  tripi_mm_load_url(const char *url, size_t max_bytes,
                       uint8_t **out_bytes, size_t *out_len,
                       char *out_mime, size_t mime_cap,
                       char *out_ext, size_t ext_cap,
                       char *err_buf, size_t err_cap);

/* Fast check whether OpenAI JSON messages array contains image/video content parts. */
bool tripi_mm_messages_have_media(const TriPiJson *jmsgs);

/* Resolve model-specific vision boundary and placeholder token IDs. */
void tripi_mm_resolve_vision_tokens(const char *arch, const TriPiTokenizer *tok,
                                    int32_t *out_boi, int32_t *out_img, int32_t *out_eoi);

/* Extract and encode all interleaved media items in OpenAI JSON messages array. */
int  tripi_mm_prepare_messages(TriPiMmContext *mm, const TriPiJson *jmsgs, int expected_hidden_dim,
                               TriPiMmPrepared *out, char *err_buf, size_t err_cap);
void tripi_mm_prepared_free(TriPiMmPrepared *prep);

/* Splice visual placeholder tokens into rendered chat text, verify combined context bounds (< tmax),
 * dequantize text token embeddings (honoring Gemma-4 sqrt(H) and Bonsai inverse Hadamard), and
 * insert soft visual embeddings at img_id positions while preserving placeholder token IDs for PLE.
 */
int  tripi_mm_splice_prompt(
    const char *arch,
    const TriPiGguf *gguf,
    const TriPiTokenizer *tok,
    const char *rendered_prompt,
    size_t rendered_len,
    const TriPiMmPrepared *prep,
    int H,
    int tmax,
    int32_t **out_ids,
    float **out_embeds,
    int32_t *out_n_tokens,
    char *err_buf,
    size_t err_cap
);

/* Extended splice accepting explicit add_bos (-1=auto, 0=off, 1=force) matching prompt token count. */
int  tripi_mm_splice_prompt_ex(
    const char *arch,
    const TriPiGguf *gguf,
    const TriPiTokenizer *tok,
    const char *rendered_prompt,
    size_t rendered_len,
    const TriPiMmPrepared *prep,
    int add_bos,
    int H,
    int tmax,
    int32_t **out_ids,
    float **out_embeds,
    int32_t *out_n_tokens,
    char *err_buf,
    size_t err_cap
);

/* Composite an RGBA8 buffer in-place onto a white (255, 255, 255) background and
 * compact to tightly packed RGB8 (safe in-place because 3*i <= 4*i for all i >= 0). */
static inline void tripi_mm_composite_rgba_white_inplace(uint8_t *rgba, size_t n_pixels) {
    if (!rgba) return;
    for (size_t i = 0u; i < n_pixels; i++) {
        const uint8_t *src = rgba + i * 4u;
        uint8_t       *dst = rgba + i * 3u;
        uint32_t a = src[3];
        if (a == 255u) {
            dst[0] = src[0];
            dst[1] = src[1];
            dst[2] = src[2];
        } else if (a == 0u) {
            dst[0] = 255u;
            dst[1] = 255u;
            dst[2] = 255u;
        } else {
            uint32_t inv = 255u - a;
            dst[0] = (uint8_t)(((uint32_t)src[0] * a + 255u * inv + 127u) / 255u);
            dst[1] = (uint8_t)(((uint32_t)src[1] * a + 255u * inv + 127u) / 255u);
            dst[2] = (uint8_t)(((uint32_t)src[2] * a + 255u * inv + 127u) / 255u);
        }
    }
}

/* Thin TriPi-namespaced stb_image wrappers (hides raw stbi_* symbols from DSOs). */
unsigned char *tripi_stbi_load_from_memory(const unsigned char *buffer, int len,
                                           int *x, int *y, int *channels_in_file,
                                           int desired_channels);
/* Decode encoded image bytes (PNG/JPEG/BMP/PNM/GIF/TGA) into tightly packed RGB8,
 * alpha-compositing transparent/translucent inputs (RGBA/LA/tRNS/GIF) onto white (255,255,255).
 * Caller must free returned buffer via tripi_stbi_image_free(). */
unsigned char *tripi_mm_decode_rgb8_memory(const unsigned char *raw, size_t raw_len,
                                           int *out_w, int *out_h,
                                           char *err_buf, size_t err_cap);
void           tripi_stbi_image_free(void *retval_from_stbi_load);
const char    *tripi_stbi_failure_reason(void);

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_MM_H */
