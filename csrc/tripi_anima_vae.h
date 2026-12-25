/*
 * tripi_anima_vae.h - Wan 2.1 AutoencoderKLWan T=1 2D-Collapsed VAE Encoder & Decoder.
 *
 * Composes atop csrc/tripi_anima.h (which declares TriPiAnimaVae and the
 * decoder API) to expose the real T=1 2D-collapsed Wan 2.1 VAE encoder
 * loading the exact 84 encoder.* + 2 quant_conv.* SafeTensors keys (BF16/F32/F16)
 * from AutoencoderKLWan checkpoints, outputting posterior mean mu (first 16
 * channels of 32) normalized via (z - latents_mean) / latents_std.
 *
 * Pure GNU C11, zero abort()/exit(), uses TriPiExecutor + ARMv9.2 BFMMLA/NEON
 * with portable x86_64 fallback and overlapping spatial tiling.
 */
#ifndef TRIPI_ANIMA_VAE_H
#define TRIPI_ANIMA_VAE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "tripi_anima.h"

#ifdef __cplusplus
extern "C" {
#endif

#define TRIPI_ANIMA_VAE_LATENT_CH        TRIPI_ANIMA_LATENT_CHANNELS /* 16 */
#define TRIPI_ANIMA_VAE_SCALE_SPATIAL    TRIPI_ANIMA_VAE_SCALE       /* 8  */
#define TRIPI_ANIMA_VAE_DEFAULT_BASE_DIM 96

/* Load Wan 2.1 16-channel VAE (decoder + encoder when present) from a
 * .safetensors file or model directory.
 *   require_encoder: if true, fails closed with a clear diagnostic when the
 *                    checkpoint omits encoder.* / quant_conv.* tensors.
 *                    If false, loads decoder-only when encoder keys are absent,
 *                    still failing closed if partial/corrupt encoder keys exist. */
TriPiAnimaVae *tripi_anima_vae_load_ex(
    const char *path,
    int         n_threads,
    bool        require_encoder,
    char       *err,
    size_t      err_cap
);

/* Return true if encoder.* + quant_conv.* weights are loaded and ready. */
bool tripi_anima_vae_has_encoder(const TriPiAnimaVae *vae);

/* Return the resolved base channel width (96 for full Wan 2.1 checkpoints). */
int tripi_anima_vae_base_dim(const TriPiAnimaVae *vae);

/* Copy the exact 16-channel AutoencoderKLWan latents_mean and latents_std.
 * If vae == NULL, populates the built-in Wan 2.1 reference constants. */
void tripi_anima_vae_latents_norm(
    const TriPiAnimaVae *vae,
    float                mean_out[TRIPI_ANIMA_VAE_LATENT_CH],
    float                std_out[TRIPI_ANIMA_VAE_LATENT_CH]
);

/* Encode an RGB image [3, height, width] CHW FP32 in [-1.0, 1.0] into
 * [16, height/8, width/8] CHW FP32 latents (posterior mean mu = first 16 of 32).
 *   normalize_latents: if true, applies (mu[c] - latents_mean[c]) / latents_std[c]
 *                      (exact inverse of tripi_anima_vae_decode(..., unscale=true)).
 *   use_tiling:        if true and (height > 256 || width > 256), uses overlapping
 *                      spatial tiling matching AutoencoderKLWan.tiled_encode.
 * Fails closed (returns -1 with diagnostic in err) if encoder weights are absent
 * or if height/width are not positive multiples of 8. */
int tripi_anima_vae_encode(
    TriPiAnimaVae *vae,
    const float   *rgb_chw_f32,
    int            height,
    int            width,
    bool           normalize_latents,
    bool           use_tiling,
    float         *out_latents_16xHxW,
    char          *err,
    size_t         err_cap
);

/* Convenience wrapper encoding [height, width, 3] HWC uint8 RGB [0, 255] ->
 * [16, height/8, width/8] CHW FP32 latents. */
int tripi_anima_vae_encode_rgb_u8(
    TriPiAnimaVae *vae,
    const uint8_t *rgb_hwc_u8,
    int            height,
    int            width,
    bool           normalize_latents,
    bool           use_tiling,
    float         *out_latents_16xHxW,
    char          *err,
    size_t         err_cap
);

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_ANIMA_VAE_H */
