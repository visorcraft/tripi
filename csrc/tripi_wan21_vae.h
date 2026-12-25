/*
 * tripi_wan21_vae.h - Full Causal 3D AutoencoderKLWan VAE Decoder (Phase 5E-Video).
 *
 * Implements the exact Wan 2.1 16-channel Causal 3D VAE decoder:
 *   - WanCausalConv3d with exact causal left-temporal padding (pad_t = 2, 0)
 *   - feat_cache streaming temporal chunking (frame 0 -> 1 pixel frame, then
 *     each latent frame -> 4 pixel frames via 2x WanResample upsample3d time_conv)
 *   - Matches unchunked full causal 3D decode numerically across arbitrary T_lat
 *   - Spatial tiling driven by tripi_video_plan_spatial_tiles() (tripi_video_gen.h)
 *   - Channel-wise latents_mean / latents_std denormalization (z * std + mean)
 *   - Shared TriPiExecutor parallelism + ARMv9.2 NEON/BFMMLA + portable fallback
 *   - Cooperative TriPiVideoCancelToken checks between temporal chunks & spatial tiles
 *
 * Pure C11; zero abort()/exit() calls.
 */
#ifndef TRIPI_WAN21_VAE_H
#define TRIPI_WAN21_VAE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "tripi_video_gen.h"

#ifdef __cplusplus
extern "C" {
#endif

#define TRIPI_WAN21_VAE_MAX_Z_DIM 64

typedef struct {
    int   z_dim;                   /* Default 16 */
    int   base_dim;                /* Default 96 */
    int   dim_mult[4];             /* Default {1, 2, 4, 4} */
    int   num_res_blocks;          /* Default 2 (decoder has num_res_blocks + 1 = 3 per up_block) */
    bool  temperal_downsample[3];  /* Default {false, true, true} -> decoder up {true, true, false} */
    int   scale_factor_spatial;    /* Default 8 */
    int   scale_factor_temporal;   /* Default 4 */
    float latents_mean[TRIPI_WAN21_VAE_MAX_Z_DIM];
    float latents_std[TRIPI_WAN21_VAE_MAX_Z_DIM];
} TriPiWan21VaeConfig;

typedef struct {
    bool                         unscale_latents;          /* Default true: z * std + mean */
    bool                         use_feat_cache;           /* Default true: 1 + chunked temporal decode */
    int                          temporal_chunk_lat;       /* Default 1 (1 latent -> 4 pixel frames) */
    bool                         use_spatial_tiling;       /* Default false (auto/opt-in for RAM cap) */
    uint32_t                     spatial_tile_lat_w;       /* 0 -> auto 32 latent (256 px) */
    uint32_t                     spatial_tile_lat_h;       /* 0 -> auto 32 latent (256 px) */
    uint32_t                     spatial_tile_lat_overlap; /* 0 -> auto 8 latent (64 px) */
    const TriPiVideoCancelToken *cancel;                   /* Optional cooperative cancel token */
} TriPiWan21VaeDecodeOpts;

typedef struct TriPiWan21Vae TriPiWan21Vae;

void tripi_wan21_vae_config_default(TriPiWan21VaeConfig *cfg);
void tripi_wan21_vae_decode_opts_default(TriPiWan21VaeDecodeOpts *opts);

/* Load AutoencoderKLWan decoder from a .safetensors file, a vae/ directory,
 * or a Wan 2.1 model root directory. Reads sibling config.json if present. */
TriPiWan21Vae *tripi_wan21_vae_load(const char *path,
                                    int n_threads,
                                    char *err,
                                    size_t err_cap);
void tripi_wan21_vae_free(TriPiWan21Vae *vae);

void     tripi_wan21_vae_get_config(const TriPiWan21Vae *vae, TriPiWan21VaeConfig *out);
uint64_t tripi_wan21_vae_weight_bytes(const TriPiWan21Vae *vae);

/* Output pixel frame count for lat_t latent frames: 1 + scale_factor_temporal * (lat_t - 1). */
int tripi_wan21_vae_output_frames(const TriPiWan21Vae *vae, int lat_t);

/* Decode [z_dim, lat_t, lat_h, lat_w] float32 latents into RGB video frames:
 *   out_rgb_f32_thwc: optional [out_t, 8*lat_h, 8*lat_w, 3] float32 clamped to [-1, 1]
 *   out_rgb_u8_thwc:  optional [out_t, 8*lat_h, 8*lat_w, 3] uint8 RGB24 in [0, 255]
 * Returns TRIPI_VIDEO_OK on success or TRIPI_VIDEO_ERR_* (incl. CANCELLED). */
TriPiVideoError tripi_wan21_vae_decode(const TriPiWan21Vae *vae,
                                       const float *latents_cthw,
                                       int lat_t,
                                       int lat_h,
                                       int lat_w,
                                       const TriPiWan21VaeDecodeOpts *opts,
                                       float *out_rgb_f32_thwc,
                                       uint8_t *out_rgb_u8_thwc,
                                       char *err,
                                       size_t err_cap);

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_WAN21_VAE_H */
