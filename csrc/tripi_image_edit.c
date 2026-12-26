/*
 * tripi_image_edit.c - Image Conditioning, Masked Latent Editing, Variations,
 *                      and Bounded Streaming Multipart Parsing (Phase 10 Task D5).
 *
 * Pure GNU C11 / ISO C11 implementation (zero abort()/exit(), zero mutable
 * globals for full reentrancy and TSan safety, zero modifications to existing
 * text-to-image code).
 */
#define _POSIX_C_SOURCE 200809L

#include "tripi_image_edit.h"

#include <ctype.h>
#include <errno.h>
#include <inttypes.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* ============================================================================
 * Internal Utilities & Checked Arithmetic
 * ============================================================================ */

static void ie_set_err(char *buf, size_t cap, const char *fmt, ...) {
    if (!buf || cap == 0u) return;
    va_list ap;
    va_start(ap, fmt);
    (void)vsnprintf(buf, cap, fmt, ap);
    va_end(ap);
}

static bool ie_mul_u64(uint64_t a, uint64_t b, uint64_t *out) {
    if (a != 0u && b > UINT64_MAX / a) return false;
    *out = a * b;
    return true;
}

static bool ie_add_u64(uint64_t a, uint64_t b, uint64_t *out) {
    if (b > UINT64_MAX - a) return false;
    *out = a + b;
    return true;
}

static char ie_tolower(char c) {
    if (c >= 'A' && c <= 'Z') return (char)(c - 'A' + 'a');
    return c;
}

static bool ie_ascii_ieq_n(const char *a, size_t alen, const char *b) {
    size_t blen = strlen(b);
    if (alen != blen) return false;
    for (size_t i = 0; i < alen; i++) {
        if (ie_tolower(a[i]) != ie_tolower(b[i])) return false;
    }
    return true;
}

static bool ie_ascii_ieq(const char *a, const char *b) {
    if (!a || !b) return false;
    return ie_ascii_ieq_n(a, strlen(a), b);
}

static uint16_t ie_rd_be16(const uint8_t *p) {
    return (uint16_t)(((uint16_t)p[0] << 8) | (uint16_t)p[1]);
}

static uint32_t ie_rd_be32(const uint8_t *p) {
    return ((uint32_t)p[0] << 24) |
           ((uint32_t)p[1] << 16) |
           ((uint32_t)p[2] << 8)  |
           (uint32_t)p[3];
}

static uint16_t ie_rd_le16(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static uint32_t ie_rd_le32(const uint8_t *p) {
    return (uint32_t)p[0] |
           ((uint32_t)p[1] << 8)  |
           ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

/* Compile-time immutable nibble table for IEEE 802.3 CRC-32 (zero mutable globals). */
static const uint32_t k_crc32_nibble[16] = {
    0x00000000u, 0x1DB71064u, 0x3B6E20C8u, 0x26D930ACu,
    0x76DC4190u, 0x6B6B51F4u, 0x4DB26158u, 0x5005713Cu,
    0xEDB88320u, 0xF00F9344u, 0xD6D6A3E8u, 0xCB61B38Cu,
    0x9B64C2B0u, 0x86D3D2D4u, 0xA00AE278u, 0xBDBDF21Cu
};

static uint32_t ie_crc32(uint32_t crc, const uint8_t *data, size_t len) {
    uint32_t c = crc ^ 0xFFFFFFFFu;
    for (size_t i = 0; i < len; i++) {
        c ^= (uint32_t)data[i];
        c = (c >> 4) ^ k_crc32_nibble[c & 0x0Fu];
        c = (c >> 4) ^ k_crc32_nibble[c & 0x0Fu];
    }
    return c ^ 0xFFFFFFFFu;
}

static uint32_t ie_adler32(const uint8_t *data, size_t len) {
    const uint32_t MOD_ADLER = 65521u;
    uint32_t s1 = 1u;
    uint32_t s2 = 0u;
    size_t i = 0;
    while (i < len) {
        size_t chunk = len - i;
        if (chunk > 5552u) chunk = 5552u;
        for (size_t k = 0; k < chunk; k++) {
            s1 += data[i + k];
            s2 += s1;
        }
        s1 %= MOD_ADLER;
        s2 %= MOD_ADLER;
        i += chunk;
    }
    return (s2 << 16) | s1;
}

/* ============================================================================
 * Atomic Cancellation Token & Error Helpers
 * ============================================================================ */

void tripi_image_cancel_init(TriPiImageEditCancelToken *tok) {
    if (tok) __atomic_store_n(&tok->cancelled, 0, __ATOMIC_RELAXED);
}

void tripi_image_cancel_signal(TriPiImageEditCancelToken *tok) {
    if (tok) __atomic_store_n(&tok->cancelled, 1, __ATOMIC_RELEASE);
}

bool tripi_image_cancel_is_set(const TriPiImageEditCancelToken *tok) {
    if (!tok) return false;
    return __atomic_load_n(&tok->cancelled, __ATOMIC_ACQUIRE) != 0;
}

static bool ie_is_cancelled(const TriPiImageEditExecOpts *opts) {
    if (!opts) return false;
    if (opts->cancel_token && tripi_image_cancel_is_set(opts->cancel_token)) return true;
    if (opts->should_cancel && opts->should_cancel(opts->cancel_user)) return true;
    return false;
}

int tripi_image_edit_error_http_status(TriPiImageEditError err) {
    switch (err) {
        case TRIPI_IMGEDIT_OK:                     return 200;
        case TRIPI_IMGEDIT_ERR_INVALID_ARG:        return 400;
        case TRIPI_IMGEDIT_ERR_UNSUPPORTED_FAMILY: return 400;
        case TRIPI_IMGEDIT_ERR_MISSING_ENCODER:    return 501;
        case TRIPI_IMGEDIT_ERR_UNSUPPORTED_MODE:   return 400;
        case TRIPI_IMGEDIT_ERR_INVALID_IMAGE:      return 400;
        case TRIPI_IMGEDIT_ERR_DIM_LIMIT:          return 400;
        case TRIPI_IMGEDIT_ERR_MASK_MISMATCH:      return 400;
        case TRIPI_IMGEDIT_ERR_MEMORY_BUDGET:      return 507;
        case TRIPI_IMGEDIT_ERR_CANCELLED:          return 499;
        case TRIPI_IMGEDIT_ERR_MULTIPART_SYNTAX:   return 400;
        case TRIPI_IMGEDIT_ERR_MULTIPART_LIMIT:    return 413;
        case TRIPI_IMGEDIT_ERR_UNSUPPORTED_MEDIA:  return 415;
        case TRIPI_IMGEDIT_ERR_BACKEND:            return 500;
        case TRIPI_IMGEDIT_ERR_ARTIFACT:           return 500;
        case TRIPI_IMGEDIT_ERR_OOM:                return 500;
    }
    return 500;
}

const char *tripi_image_edit_error_str(TriPiImageEditError err) {
    switch (err) {
        case TRIPI_IMGEDIT_OK:                     return "ok";
        case TRIPI_IMGEDIT_ERR_INVALID_ARG:        return "invalid_argument";
        case TRIPI_IMGEDIT_ERR_UNSUPPORTED_FAMILY: return "unsupported_image_family";
        case TRIPI_IMGEDIT_ERR_MISSING_ENCODER:    return "missing_compatible_vae_encoder";
        case TRIPI_IMGEDIT_ERR_UNSUPPORTED_MODE:   return "unsupported_edit_mode";
        case TRIPI_IMGEDIT_ERR_INVALID_IMAGE:      return "invalid_image";
        case TRIPI_IMGEDIT_ERR_DIM_LIMIT:          return "dimension_or_pixel_limit_exceeded";
        case TRIPI_IMGEDIT_ERR_MASK_MISMATCH:      return "mask_mismatch";
        case TRIPI_IMGEDIT_ERR_MEMORY_BUDGET:      return "working_memory_budget_exceeded";
        case TRIPI_IMGEDIT_ERR_CANCELLED:          return "cancelled";
        case TRIPI_IMGEDIT_ERR_MULTIPART_SYNTAX:   return "multipart_syntax_error";
        case TRIPI_IMGEDIT_ERR_MULTIPART_LIMIT:    return "multipart_limit_exceeded";
        case TRIPI_IMGEDIT_ERR_UNSUPPORTED_MEDIA:  return "unsupported_media_type";
        case TRIPI_IMGEDIT_ERR_BACKEND:            return "backend_error";
        case TRIPI_IMGEDIT_ERR_ARTIFACT:           return "artifact_store_error";
        case TRIPI_IMGEDIT_ERR_OOM:                return "out_of_memory";
    }
    return "unknown_error";
}

const char *tripi_image_edit_mode_str(TriPiImageEditMode mode) {
    switch (mode) {
        case TRIPI_IMG_EDIT_MODE_UNSUPPORTED:         return "unsupported";
        case TRIPI_IMG_EDIT_MODE_MASKED_LATENT_BLEND: return "masked_latent_blend";
        case TRIPI_IMG_EDIT_MODE_TRAINED_INPAINT:     return "trained_inpaint";
    }
    return "unsupported";
}

const char *tripi_image_family_str(TriPiImageFamily family) {
    switch (family) {
        case TRIPI_IMG_FAMILY_UNKNOWN:    return "unknown";
        case TRIPI_IMG_FAMILY_ANIMA:      return "anima";
        case TRIPI_IMG_FAMILY_IDEOGRAM4:  return "ideogram4";
        case TRIPI_IMG_FAMILY_TEXT_LLM:   return "text_llm";
        case TRIPI_IMG_FAMILY_VISION_VLM: return "vision_vlm";
        case TRIPI_IMG_FAMILY_DETECTOR:   return "detector";
    }
    return "unknown";
}

const char *tripi_image_mask_class_str(TriPiImageMaskClass cls) {
    switch (cls) {
        case TRIPI_IMG_MASK_CLASS_ZERO:    return "zero";
        case TRIPI_IMG_MASK_CLASS_FULL:    return "full";
        case TRIPI_IMG_MASK_CLASS_PARTIAL: return "partial";
    }
    return "unknown";
}

/* ============================================================================
 * Image-Family Capability Matrix & Wan 2.1 Encoder Tensor Verification
 * ============================================================================ */

void tripi_image_edit_limits_default(TriPiImageEditLimits *limits) {
    if (!limits) return;
    memset(limits, 0, sizeof(*limits));
    limits->max_dim                  = TRIPI_IMGEDIT_DEFAULT_MAX_DIM;
    limits->max_pixels               = TRIPI_IMGEDIT_DEFAULT_MAX_PIXELS;
    limits->max_encoded_bytes        = TRIPI_IMGEDIT_DEFAULT_MAX_ENCODED_BYTES;
    limits->max_working_mem_bytes    = TRIPI_IMGEDIT_DEFAULT_MAX_WORK_MEM_BYTES;
    limits->backend_workspace_bytes  = 0u;
    limits->allow_zero_mask          = true;
    limits->allow_full_mask          = true;
    limits->preserve_unmasked_pixels = true;
}

static void ie_resolve_limits(const TriPiImageEditLimits *in, TriPiImageEditLimits *out) {
    tripi_image_edit_limits_default(out);
    if (!in) return;
    if (in->max_dim > 0) {
        out->max_dim = in->max_dim <= TRIPI_IMGEDIT_HARD_MAX_DIM ? in->max_dim : TRIPI_IMGEDIT_HARD_MAX_DIM;
    }
    if (in->max_pixels > 0u) {
        out->max_pixels = in->max_pixels <= TRIPI_IMGEDIT_HARD_MAX_PIXELS ? in->max_pixels : TRIPI_IMGEDIT_HARD_MAX_PIXELS;
    }
    if (in->max_encoded_bytes > 0u) {
        out->max_encoded_bytes = in->max_encoded_bytes <= TRIPI_IMGEDIT_HARD_MAX_ENCODED_BYTES
                                 ? in->max_encoded_bytes : TRIPI_IMGEDIT_HARD_MAX_ENCODED_BYTES;
    }
    if (in->max_working_mem_bytes > 0u) {
        out->max_working_mem_bytes = in->max_working_mem_bytes;
    }
    out->backend_workspace_bytes  = in->backend_workspace_bytes;
    out->allow_zero_mask          = in->allow_zero_mask;
    out->allow_full_mask          = in->allow_full_mask;
    out->preserve_unmasked_pixels = in->preserve_unmasked_pixels;
}

TriPiImageFamily tripi_image_edit_family_from_name(const char *name) {
    if (!name || !name[0]) return TRIPI_IMG_FAMILY_UNKNOWN;
    if (ie_ascii_ieq(name, "anima") ||
        ie_ascii_ieq(name, "anima-gem-2.9b") ||
        ie_ascii_ieq(name, "anima-2.9b") ||
        ie_ascii_ieq(name, "cosmos-anima")) {
        return TRIPI_IMG_FAMILY_ANIMA;
    }
    if (ie_ascii_ieq(name, "ideogram4") ||
        ie_ascii_ieq(name, "ideogram-4") ||
        ie_ascii_ieq(name, "ideogram_4")) {
        return TRIPI_IMG_FAMILY_IDEOGRAM4;
    }
    if (ie_ascii_ieq(name, "llm") || ie_ascii_ieq(name, "text_llm") ||
        ie_ascii_ieq(name, "qwen") || ie_ascii_ieq(name, "gemma4")) {
        return TRIPI_IMG_FAMILY_TEXT_LLM;
    }
    if (ie_ascii_ieq(name, "vlm") || ie_ascii_ieq(name, "vision_vlm")) {
        return TRIPI_IMG_FAMILY_VISION_VLM;
    }
    if (ie_ascii_ieq(name, "detector") || ie_ascii_ieq(name, "detect")) {
        return TRIPI_IMG_FAMILY_DETECTOR;
    }
    return TRIPI_IMG_FAMILY_UNKNOWN;
}

TriPiImageEditError tripi_image_edit_family_caps(TriPiImageFamily family,
                                                 TriPiImageFamilyCaps *out_caps) {
    if (!out_caps) return TRIPI_IMGEDIT_ERR_INVALID_ARG;
    memset(out_caps, 0, sizeof(*out_caps));
    out_caps->family      = family;
    out_caps->family_name = tripi_image_family_str(family);

    switch (family) {
        case TRIPI_IMG_FAMILY_ANIMA:
            out_caps->edit_mode            = TRIPI_IMG_EDIT_MODE_MASKED_LATENT_BLEND;
            out_caps->schedule_kind        = TRIPI_IMG_SCHEDULE_RECTIFIED_FLOW;
            out_caps->supports_edits       = true;
            out_caps->supports_variations  = true;
            out_caps->supports_mask        = true;
            out_caps->is_trained_inpaint   = false; /* Explicitly NOT trained inpainting */
            out_caps->requires_vae_encoder = true;
            out_caps->latent_channels      = 16;
            out_caps->vae_spatial_scale    = 8;
            out_caps->pixel_align_stride   = 16; /* vae_scale(8) * DiT patch(2) */
            out_caps->min_dim              = 16;
            out_caps->max_dim              = 2048;
            out_caps->default_shift        = 3.0f;
            out_caps->default_steps        = 28;
            out_caps->default_strength     = 0.75f;
            out_caps->notes =
                "Anima-Gem-2.9B: masked latent blending via Wan 2.1 16-ch VAE encoder + "
                "FlowMatch strength/noise schedule + per-step latent mask blend (NOT a "
                "trained inpainting network; fails closed if VAE encoder weights are absent).";
            return TRIPI_IMGEDIT_OK;

        case TRIPI_IMG_FAMILY_IDEOGRAM4:
            out_caps->edit_mode            = TRIPI_IMG_EDIT_MODE_MASKED_LATENT_BLEND;
            out_caps->schedule_kind        = TRIPI_IMG_SCHEDULE_RECTIFIED_FLOW;
            out_caps->supports_edits       = true;
            out_caps->supports_variations  = true;
            out_caps->supports_mask        = true;
            out_caps->is_trained_inpaint   = false;
            out_caps->requires_vae_encoder = true;
            out_caps->latent_channels      = 32;
            out_caps->vae_spatial_scale    = 8;
            out_caps->pixel_align_stride   = 16; /* vae_scale(8) * DiT patch(2) */
            out_caps->min_dim              = 16;
            out_caps->max_dim              = 2048;
            out_caps->default_shift        = 1.0f;
            out_caps->default_steps        = 20;
            out_caps->default_strength     = 0.75f;
            out_caps->notes =
                "Ideogram 4: masked latent blending via FLUX.2 32-ch KL VAE encoder + "
                "2x2-patched 128-ch BN (eps=1e-4) + rectified-flow strength/mask schedule "
                "(NOT a trained inpainting network; fails closed if VAE encoder weights are absent).";
            return TRIPI_IMGEDIT_OK;

        case TRIPI_IMG_FAMILY_TEXT_LLM:
        case TRIPI_IMG_FAMILY_VISION_VLM:
        case TRIPI_IMG_FAMILY_DETECTOR:
        case TRIPI_IMG_FAMILY_UNKNOWN:
            out_caps->edit_mode = TRIPI_IMG_EDIT_MODE_UNSUPPORTED;
            out_caps->notes = "Model family does not provide an image editing or variation backend.";
            return TRIPI_IMGEDIT_OK;
    }
    out_caps->family      = TRIPI_IMG_FAMILY_UNKNOWN;
    out_caps->family_name = "unknown";
    out_caps->edit_mode   = TRIPI_IMG_EDIT_MODE_UNSUPPORTED;
    out_caps->notes       = "Unknown model family.";
    return TRIPI_IMGEDIT_ERR_UNSUPPORTED_FAMILY;
}

TriPiImageEditError tripi_image_edit_check_capability(TriPiImageFamily family,
                                                      TriPiImageEditOp op,
                                                      TriPiImageEditMode requested_mode,
                                                      bool encoder_ready,
                                                      int32_t encoder_latent_channels,
                                                      int32_t encoder_spatial_scale,
                                                      char *err_buf, size_t err_cap) {
    TriPiImageFamilyCaps caps;
    if (tripi_image_edit_family_caps(family, &caps) != TRIPI_IMGEDIT_OK ||
        caps.edit_mode == TRIPI_IMG_EDIT_MODE_UNSUPPORTED) {
        ie_set_err(err_buf, err_cap,
                   "image family '%s' does not support /v1/images/%s (mode=%s)",
                   tripi_image_family_str(family),
                   (op == TRIPI_IMG_OP_EDIT) ? "edits" : "variations",
                   tripi_image_edit_mode_str(caps.edit_mode));
        return TRIPI_IMGEDIT_ERR_UNSUPPORTED_FAMILY;
    }

    if (op == TRIPI_IMG_OP_EDIT && !caps.supports_edits) {
        ie_set_err(err_buf, err_cap, "image family '%s' does not support edits", caps.family_name);
        return TRIPI_IMGEDIT_ERR_UNSUPPORTED_FAMILY;
    }
    if (op == TRIPI_IMG_OP_VARIATION && !caps.supports_variations) {
        ie_set_err(err_buf, err_cap, "image family '%s' does not support variations", caps.family_name);
        return TRIPI_IMGEDIT_ERR_UNSUPPORTED_FAMILY;
    }

    if (requested_mode != TRIPI_IMG_EDIT_MODE_UNSUPPORTED &&
        requested_mode != caps.edit_mode) {
        ie_set_err(err_buf, err_cap,
                   "family '%s' supports edit mode '%s' only, not '%s' (is_trained_inpaint=%s)",
                   caps.family_name,
                   tripi_image_edit_mode_str(caps.edit_mode),
                   tripi_image_edit_mode_str(requested_mode),
                   caps.is_trained_inpaint ? "true" : "false");
        return TRIPI_IMGEDIT_ERR_UNSUPPORTED_MODE;
    }

    if (caps.requires_vae_encoder) {
        if (!encoder_ready) {
            ie_set_err(err_buf, err_cap,
                       "compatible VAE encoder weights not loaded for family '%s' "
                       "(decoder-only checkpoint cannot serve /v1/images/%s)",
                       caps.family_name,
                       (op == TRIPI_IMG_OP_EDIT) ? "edits" : "variations");
            return TRIPI_IMGEDIT_ERR_MISSING_ENCODER;
        }
        if (encoder_latent_channels != caps.latent_channels ||
            encoder_spatial_scale != caps.vae_spatial_scale) {
            ie_set_err(err_buf, err_cap,
                       "VAE encoder geometry mismatch for '%s': got channels=%d scale=%d, "
                       "expected channels=%d scale=%d",
                       caps.family_name, encoder_latent_channels, encoder_spatial_scale,
                       caps.latent_channels, caps.vae_spatial_scale);
            return TRIPI_IMGEDIT_ERR_MISSING_ENCODER;
        }
    }

    return TRIPI_IMGEDIT_OK;
}

/* Exact AutoencoderKLWan 84 encoder.* + 2 quant_conv.* representative schema keys */
static const char *const k_wan21_required_encoder_tensors[] = {
    "encoder.conv_in.weight",
    "encoder.conv_in.bias",
    "encoder.down_blocks.0.conv1.weight",
    "encoder.down_blocks.1.conv2.weight",
    "encoder.down_blocks.2.resample.1.weight",
    "encoder.down_blocks.3.conv_shortcut.weight",
    "encoder.down_blocks.4.conv2.weight",
    "encoder.down_blocks.5.resample.1.weight",
    "encoder.down_blocks.5.time_conv.weight",
    "encoder.down_blocks.6.conv_shortcut.weight",
    "encoder.down_blocks.7.conv2.weight",
    "encoder.down_blocks.8.resample.1.weight",
    "encoder.down_blocks.8.time_conv.weight",
    "encoder.down_blocks.9.conv1.weight",
    "encoder.down_blocks.10.conv2.weight",
    "encoder.mid_block.resnets.0.conv1.weight",
    "encoder.mid_block.attentions.0.norm.gamma",
    "encoder.mid_block.attentions.0.to_qkv.weight",
    "encoder.mid_block.attentions.0.proj.weight",
    "encoder.mid_block.resnets.1.conv1.weight",
    "encoder.norm_out.gamma",
    "encoder.conv_out.weight",
    "encoder.conv_out.bias",
    "quant_conv.weight",
    "quant_conv.bias"
};

TriPiImageEditError tripi_image_edit_verify_wan_encoder_tensors(TriPiImageHasTensorFn has_tensor,
                                                                void *ctx,
                                                                char *out_missing,
                                                                size_t missing_cap,
                                                                char *err_buf,
                                                                size_t err_cap) {
    if (out_missing && missing_cap > 0u) out_missing[0] = '\0';
    if (!has_tensor) {
        ie_set_err(err_buf, err_cap, "invalid tensor probe callback");
        return TRIPI_IMGEDIT_ERR_INVALID_ARG;
    }
    const size_t n_req = sizeof(k_wan21_required_encoder_tensors) /
                         sizeof(k_wan21_required_encoder_tensors[0]);
    for (size_t i = 0; i < n_req; i++) {
        const char *tname = k_wan21_required_encoder_tensors[i];
        if (!has_tensor(tname, ctx)) {
            if (out_missing && missing_cap > 0u) {
                (void)snprintf(out_missing, missing_cap, "%s", tname);
            }
            ie_set_err(err_buf, err_cap,
                       "missing required Wan 2.1 VAE encoder tensor '%s' "
                       "(checkpoint appears decoder-only or incompatible)", tname);
            return TRIPI_IMGEDIT_ERR_MISSING_ENCODER;
        }
    }
    return TRIPI_IMGEDIT_OK;
}

/* Exact AutoencoderKLFlux2 106 encoder.* + 2 quant_conv.* + bn stats schema keys */
static const char *const k_flux2_required_encoder_tensors[] = {
    "encoder.conv_in.weight",
    "encoder.conv_in.bias",
    "encoder.down_blocks.0.resnets.0.conv1.weight",
    "encoder.down_blocks.0.downsamplers.0.conv.weight",
    "encoder.down_blocks.1.resnets.0.conv_shortcut.weight",
    "encoder.down_blocks.1.downsamplers.0.conv.weight",
    "encoder.down_blocks.2.resnets.0.conv_shortcut.weight",
    "encoder.down_blocks.2.downsamplers.0.conv.weight",
    "encoder.down_blocks.3.resnets.0.conv1.weight",
    "encoder.down_blocks.3.resnets.1.conv2.weight",
    "encoder.mid_block.resnets.0.conv1.weight",
    "encoder.mid_block.attentions.0.group_norm.weight",
    "encoder.mid_block.attentions.0.to_q.weight",
    "encoder.mid_block.attentions.0.to_k.weight",
    "encoder.mid_block.attentions.0.to_v.weight",
    "encoder.mid_block.attentions.0.to_out.0.weight",
    "encoder.mid_block.resnets.1.conv1.weight",
    "encoder.conv_norm_out.weight",
    "encoder.conv_norm_out.bias",
    "encoder.conv_out.weight",
    "encoder.conv_out.bias",
    "quant_conv.weight",
    "quant_conv.bias",
    "bn.running_mean",
    "bn.running_var"
};

TriPiImageEditError tripi_image_edit_verify_flux2_encoder_tensors(TriPiImageHasTensorFn has_tensor,
                                                                  void *ctx,
                                                                  char *out_missing,
                                                                  size_t missing_cap,
                                                                  char *err_buf,
                                                                  size_t err_cap) {
    if (out_missing && missing_cap > 0u) out_missing[0] = '\0';
    if (!has_tensor) {
        ie_set_err(err_buf, err_cap, "invalid tensor probe callback");
        return TRIPI_IMGEDIT_ERR_INVALID_ARG;
    }
    const size_t n_req = sizeof(k_flux2_required_encoder_tensors) /
                         sizeof(k_flux2_required_encoder_tensors[0]);
    for (size_t i = 0; i < n_req; i++) {
        const char *tname = k_flux2_required_encoder_tensors[i];
        if (!has_tensor(tname, ctx)) {
            if (out_missing && missing_cap > 0u) {
                (void)snprintf(out_missing, missing_cap, "%s", tname);
            }
            ie_set_err(err_buf, err_cap,
                       "missing required FLUX.2 VAE encoder tensor '%s' "
                       "(checkpoint appears decoder-only or incompatible)", tname);
            return TRIPI_IMGEDIT_ERR_MISSING_ENCODER;
        }
    }
    return TRIPI_IMGEDIT_OK;
}

/* ============================================================================
 * Overflow-Checked Working Memory Estimator
 * ============================================================================ */

TriPiImageEditError tripi_image_edit_estimate_working_bytes(int32_t src_w,
                                                            int32_t src_h,
                                                            int32_t aligned_w,
                                                            int32_t aligned_h,
                                                            int32_t latent_channels,
                                                            int32_t vae_spatial_scale,
                                                            bool has_mask,
                                                            int32_t n_variants,
                                                            uint64_t backend_workspace_bytes,
                                                            TriPiImageWorkMemEstimate *out_est) {
    if (!out_est || src_w <= 0 || src_h <= 0 || aligned_w <= 0 || aligned_h <= 0 ||
        latent_channels <= 0 || latent_channels > TRIPI_IMGEDIT_MAX_LATENT_CHANNELS ||
        vae_spatial_scale <= 0 || (aligned_w % vae_spatial_scale) != 0 ||
        (aligned_h % vae_spatial_scale) != 0 || n_variants <= 0 ||
        n_variants > TRIPI_IMGEDIT_MAX_N) {
        return TRIPI_IMGEDIT_ERR_INVALID_ARG;
    }

    memset(out_est, 0, sizeof(*out_est));
    uint64_t src_px = 0u, al_px = 0u, lat_px = 0u;
    uint64_t lat_w = (uint64_t)(aligned_w / vae_spatial_scale);
    uint64_t lat_h = (uint64_t)(aligned_h / vae_spatial_scale);

    if (!ie_mul_u64((uint64_t)src_w, (uint64_t)src_h, &src_px) ||
        !ie_mul_u64((uint64_t)aligned_w, (uint64_t)aligned_h, &al_px) ||
        !ie_mul_u64(lat_w, lat_h, &lat_px)) {
        return TRIPI_IMGEDIT_ERR_MEMORY_BUDGET;
    }

    uint64_t decode_bytes = 0u;
    if (!ie_mul_u64(src_px, has_mask ? 8u : 4u, &decode_bytes)) {
        return TRIPI_IMGEDIT_ERR_MEMORY_BUDGET;
    }

    /* Aligned RGBA (4) + src CHW FP32 (12) + out CHW FP32 (12) + out RGB u8 (3) = 31 B/px */
    uint64_t aligned_bytes = 0u;
    if (!ie_mul_u64(al_px, 31u, &aligned_bytes)) {
        return TRIPI_IMGEDIT_ERR_MEMORY_BUDGET;
    }

    /* Mask buffers: pixel mask (4 B/px) + latent mask (4 B/cell) */
    uint64_t mask_px_bytes = 0u, mask_lat_bytes = 0u, mask_bytes = 0u;
    if (!ie_mul_u64(al_px, 4u, &mask_px_bytes) ||
        !ie_mul_u64(lat_px, 4u, &mask_lat_bytes) ||
        !ie_add_u64(mask_px_bytes, mask_lat_bytes, &mask_bytes)) {
        return TRIPI_IMGEDIT_ERR_MEMORY_BUDGET;
    }

    /* 6 latent tensors (z_raw, z_orig, eps, z_curr, z_pred, model_pred) * C * lat_px * 4 */
    uint64_t lat_elems = 0u, lat_one_bytes = 0u, lat_total_bytes = 0u;
    if (!ie_mul_u64((uint64_t)latent_channels, lat_px, &lat_elems) ||
        !ie_mul_u64(lat_elems, sizeof(float), &lat_one_bytes) ||
        !ie_mul_u64(lat_one_bytes, 6u, &lat_total_bytes)) {
        return TRIPI_IMGEDIT_ERR_MEMORY_BUDGET;
    }

    /* Encoded PNG + RGB copy per output variant (~7 B/px + 1024 header overhead) */
    uint64_t out_per_var = 0u, out_total = 0u;
    if (!ie_mul_u64(al_px, 7u, &out_per_var) ||
        !ie_add_u64(out_per_var, 1024u, &out_per_var) ||
        !ie_mul_u64(out_per_var, (uint64_t)n_variants, &out_total)) {
        return TRIPI_IMGEDIT_ERR_MEMORY_BUDGET;
    }

    uint64_t total = 0u;
    if (!ie_add_u64(decode_bytes, aligned_bytes, &total) ||
        !ie_add_u64(total, mask_bytes, &total) ||
        !ie_add_u64(total, lat_total_bytes, &total) ||
        !ie_add_u64(total, out_total, &total) ||
        !ie_add_u64(total, backend_workspace_bytes, &total)) {
        return TRIPI_IMGEDIT_ERR_MEMORY_BUDGET;
    }

    out_est->decode_rgba_bytes       = decode_bytes;
    out_est->aligned_image_bytes     = aligned_bytes;
    out_est->mask_bytes              = mask_bytes;
    out_est->latent_workspace_bytes  = lat_total_bytes;
    out_est->output_encode_bytes     = out_total;
    out_est->backend_workspace_bytes = backend_workspace_bytes;
    out_est->total_peak_bytes        = total;
    return TRIPI_IMGEDIT_OK;
}

/* ============================================================================
 * Pure-C Bounded RFC 1950/1951 Inflate & RFC 2083 PNG Decoder + eXIf Parser
 * ============================================================================ */

static bool ie_parse_exif_orientation(const uint8_t *data, size_t len,
                                      TriPiImageOrientation *out_orient) {
    if (!data || len < 8u || !out_orient) return false;
    /* Allow optional 6-byte "Exif\0\0" wrapper in addition to raw TIFF header */
    if (len >= 14u && memcmp(data, "Exif\0\0", 6) == 0) {
        data += 6u;
        len -= 6u;
    }
    bool le = false;
    if (data[0] == 'I' && data[1] == 'I') {
        le = true;
    } else if (data[0] == 'M' && data[1] == 'M') {
        le = false;
    } else {
        return false;
    }
    uint16_t magic = le ? ie_rd_le16(data + 2u) : ie_rd_be16(data + 2u);
    if (magic != 42u) return false;
    uint32_t ifd_off = le ? ie_rd_le32(data + 4u) : ie_rd_be32(data + 4u);
    if ((size_t)ifd_off + 2u > len) return false;

    uint16_t n_entries = le ? ie_rd_le16(data + ifd_off) : ie_rd_be16(data + ifd_off);
    if (n_entries > 256u) n_entries = 256u;

    size_t pos = (size_t)ifd_off + 2u;
    for (uint16_t i = 0; i < n_entries; i++) {
        if (pos + 12u > len) break;
        uint16_t tag   = le ? ie_rd_le16(data + pos)      : ie_rd_be16(data + pos);
        uint16_t type  = le ? ie_rd_le16(data + pos + 2u) : ie_rd_be16(data + pos + 2u);
        uint32_t count = le ? ie_rd_le32(data + pos + 4u) : ie_rd_be32(data + pos + 4u);
        if (tag == 0x0112u && type == 3u && count == 1u) {
            uint16_t val = le ? ie_rd_le16(data + pos + 8u) : ie_rd_be16(data + pos + 8u);
            if (val >= 1u && val <= 8u) {
                *out_orient = (TriPiImageOrientation)val;
                return true;
            }
            return false;
        }
        pos += 12u;
    }
    return false;
}

typedef struct {
    const uint8_t *buf;
    size_t         len;
    size_t         pos;
    uint32_t       bitbuf;
    int            bitcnt;
    bool           err;
} IeBitReader;

static uint32_t ie_br_bits(IeBitReader *br, int n) {
    while (br->bitcnt < n) {
        if (br->pos >= br->len) {
            br->err = true;
            return 0u;
        }
        br->bitbuf |= (uint32_t)br->buf[br->pos++] << br->bitcnt;
        br->bitcnt += 8;
    }
    uint32_t val = br->bitbuf & ((1u << n) - 1u);
    br->bitbuf >>= n;
    br->bitcnt -= n;
    return val;
}

static void ie_br_align_byte(IeBitReader *br) {
    int rem = br->bitcnt & 7;
    br->bitbuf >>= rem;
    br->bitcnt -= rem;
}

typedef struct {
    int16_t count[16];
    int16_t sym[288];
    int     n_syms;
} IeHuffTable;

static bool ie_huff_build(IeHuffTable *t, const uint8_t *lengths, int n_syms,
                          bool allow_empty) {
    if (n_syms < 0 || n_syms > 288) return false;
    memset(t->count, 0, sizeof(t->count));
    t->n_syms = n_syms;

    for (int i = 0; i < n_syms; i++) {
        if (lengths[i] > 15u) return false;
        t->count[lengths[i]]++;
    }
    if (t->count[0] == n_syms) {
        return allow_empty;
    }

    int left = 1;
    for (int len = 1; len <= 15; len++) {
        left <<= 1;
        left -= t->count[len];
        if (left < 0) return false; /* Oversubscribed Huffman tree */
    }
    /* Reject incomplete trees except single-code trees allowed by RFC 1951 */
    if (left > 0) {
        int nonzero = n_syms - t->count[0];
        if (!(nonzero == 1 && t->count[1] == 1)) {
            return false;
        }
    }

    int16_t offs[16];
    offs[1] = 0;
    for (int len = 1; len < 15; len++) {
        offs[len + 1] = (int16_t)(offs[len] + t->count[len]);
    }
    for (int i = 0; i < n_syms; i++) {
        if (lengths[i] != 0u) {
            t->sym[offs[lengths[i]]++] = (int16_t)i;
        }
    }
    return true;
}

static int ie_huff_decode(IeBitReader *br, const IeHuffTable *t) {
    int code = 0;
    int first = 0;
    int index = 0;
    for (int len = 1; len <= 15; len++) {
        uint32_t bit = ie_br_bits(br, 1);
        if (br->err) return -1;
        code |= (int)bit;
        int cnt = t->count[len];
        if (code - cnt < first) {
            return (int)t->sym[index + (code - first)];
        }
        index += cnt;
        first += cnt;
        first <<= 1;
        code <<= 1;
    }
    return -1;
}

static bool ie_inflate_block_huff(IeBitReader *br,
                                  const IeHuffTable *litlen,
                                  const IeHuffTable *dist,
                                  uint8_t *out,
                                  size_t out_cap,
                                  size_t *out_pos,
                                  uint64_t *steps,
                                  uint64_t max_steps,
                                  bool *step_exceeded) {
    static const uint16_t k_len_base[29] = {
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31,
        35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258
    };
    static const uint8_t k_len_extra[29] = {
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2,
        3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0
    };
    static const uint16_t k_dist_base[30] = {
        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193,
        257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145,
        8193, 12289, 16385, 24577
    };
    static const uint8_t k_dist_extra[30] = {
        0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6,
        7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13
    };

    for (;;) {
        if (++(*steps) > max_steps) {
            if (step_exceeded) *step_exceeded = true;
            return false;
        }
        int sym = ie_huff_decode(br, litlen);
        if (sym < 0) return false;
        if (sym < 256) {
            if (*out_pos >= out_cap) return false;
            out[(*out_pos)++] = (uint8_t)sym;
        } else if (sym == 256) {
            return true;
        } else {
            int lidx = sym - 257;
            if (lidx < 0 || lidx >= 29) return false;
            size_t match_len = (size_t)k_len_base[lidx] + (size_t)ie_br_bits(br, k_len_extra[lidx]);
            if (br->err) return false;

            int dsym = ie_huff_decode(br, dist);
            if (dsym < 0 || dsym >= 30) return false;
            size_t match_dist = (size_t)k_dist_base[dsym] + (size_t)ie_br_bits(br, k_dist_extra[dsym]);
            if (br->err) return false;
            if (match_dist == 0u || match_dist > *out_pos) return false;
            if (match_len > out_cap - *out_pos) return false;

            if (match_len > max_steps - *steps) {
                if (step_exceeded) *step_exceeded = true;
                return false;
            }
            *steps += (uint64_t)match_len;
            for (size_t k = 0; k < match_len; k++) {
                out[*out_pos] = out[*out_pos - match_dist];
                (*out_pos)++;
            }
        }
    }
}

static bool ie_inflate_zlib(const uint8_t *zdata, size_t zlen,
                            uint8_t *out, size_t expected_out_len,
                            char *err_buf, size_t err_cap) {
    if (!zdata || zlen < 6u || !out) {
        ie_set_err(err_buf, err_cap, "truncated zlib stream");
        return false;
    }
    uint8_t cmf = zdata[0];
    uint8_t flg = zdata[1];
    if ((cmf & 0x0Fu) != 8u || (cmf >> 4) > 7u ||
        ((((uint32_t)cmf << 8) | (uint32_t)flg) % 31u) != 0u) {
        ie_set_err(err_buf, err_cap, "invalid zlib header");
        return false;
    }
    if ((flg & 0x20u) != 0u) {
        ie_set_err(err_buf, err_cap, "zlib preset dictionary unsupported in PNG");
        return false;
    }

    IeBitReader br;
    memset(&br, 0, sizeof(br));
    br.buf = zdata + 2u;
    br.len = zlen - 6u; /* Exclude 2-byte header and 4-byte trailing Adler-32 */

    /* Hard DEFLATE block-count, empty-block, and step caps to block empty-block CPU bombs */
    uint64_t max_blocks = 64ULL + ((uint64_t)expected_out_len / 64ULL);
    if (max_blocks > 16384ULL) max_blocks = 16384ULL;
    const uint64_t max_empty_blocks = 32ULL;
    uint64_t max_steps = 65536ULL + ((uint64_t)expected_out_len * 4ULL);
    if (max_steps > 268435456ULL) max_steps = 268435456ULL;

    uint64_t block_count = 0u;
    uint64_t empty_blocks = 0u;
    uint64_t steps = 0u;

    bool fixed_ready = false;
    IeHuffTable fixed_lit, fixed_dist;

    size_t out_pos = 0u;
    uint32_t bfinal = 0u;
    while (!bfinal) {
        if (++block_count > max_blocks) {
            ie_set_err(err_buf, err_cap,
                       "PNG DEFLATE block count exceeds hard cap (%" PRIu64 ")", max_blocks);
            return false;
        }
        if (steps > max_steps - 64u) {
            ie_set_err(err_buf, err_cap, "PNG DEFLATE step budget exceeded");
            return false;
        }
        steps += 64u;

        size_t block_start_out = out_pos;
        bfinal = ie_br_bits(&br, 1);
        uint32_t btype = ie_br_bits(&br, 2);
        if (br.err) {
            ie_set_err(err_buf, err_cap, "unexpected EOF in DEFLATE block header");
            return false;
        }
        if (btype == 0u) {
            ie_br_align_byte(&br);
            if (br.bitcnt != 0) {
                /* Drain whole buffered bytes back into pos */
                int bytes_in_buf = br.bitcnt / 8;
                br.pos -= (size_t)bytes_in_buf;
                br.bitbuf = 0u;
                br.bitcnt = 0;
            }
            if (br.pos + 4u > br.len) {
                ie_set_err(err_buf, err_cap, "truncated stored DEFLATE block");
                return false;
            }
            uint16_t blen  = ie_rd_le16(br.buf + br.pos);
            uint16_t bnlen = ie_rd_le16(br.buf + br.pos + 2u);
            br.pos += 4u;
            if ((uint16_t)(~blen) != bnlen) {
                ie_set_err(err_buf, err_cap, "corrupt stored DEFLATE block length check");
                return false;
            }
            if (br.pos + (size_t)blen > br.len || (size_t)blen > expected_out_len - out_pos) {
                ie_set_err(err_buf, err_cap, "stored DEFLATE block out of bounds");
                return false;
            }
            if ((uint64_t)blen > max_steps - steps) {
                ie_set_err(err_buf, err_cap, "PNG DEFLATE step budget exceeded");
                return false;
            }
            steps += (uint64_t)blen;
            if (blen > 0u) {
                memcpy(out + out_pos, br.buf + br.pos, (size_t)blen);
                br.pos += (size_t)blen;
                out_pos += (size_t)blen;
            }
        } else if (btype == 1u) {
            if (!fixed_ready) {
                uint8_t l_lens[288];
                uint8_t d_lens[32];
                for (int i = 0; i <= 143; i++) l_lens[i] = 8u;
                for (int i = 144; i <= 255; i++) l_lens[i] = 9u;
                for (int i = 256; i <= 279; i++) l_lens[i] = 7u;
                for (int i = 280; i <= 287; i++) l_lens[i] = 8u;
                for (int i = 0; i < 32; i++) d_lens[i] = 5u;
                if (!ie_huff_build(&fixed_lit, l_lens, 288, false) ||
                    !ie_huff_build(&fixed_dist, d_lens, 32, false)) {
                    ie_set_err(err_buf, err_cap, "invalid fixed Huffman DEFLATE table");
                    return false;
                }
                fixed_ready = true;
            }
            bool step_hit = false;
            if (!ie_inflate_block_huff(&br, &fixed_lit, &fixed_dist, out, expected_out_len,
                                       &out_pos, &steps, max_steps, &step_hit)) {
                ie_set_err(err_buf, err_cap, step_hit ? "PNG DEFLATE step budget exceeded"
                                                      : "invalid fixed Huffman DEFLATE stream");
                return false;
            }
        } else if (btype == 2u) {
            static const uint8_t k_cl_order[19] = {
                16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15
            };
            int hlit  = (int)ie_br_bits(&br, 5) + 257;
            int hdist = (int)ie_br_bits(&br, 5) + 1;
            int hclen = (int)ie_br_bits(&br, 4) + 4;
            if (br.err || hlit > 286 || hdist > 30 || hclen > 19) {
                ie_set_err(err_buf, err_cap, "invalid dynamic Huffman table sizes");
                return false;
            }
            uint8_t cl_lens[19];
            memset(cl_lens, 0, sizeof(cl_lens));
            for (int i = 0; i < hclen; i++) {
                cl_lens[k_cl_order[i]] = (uint8_t)ie_br_bits(&br, 3);
            }
            if (br.err) {
                ie_set_err(err_buf, err_cap, "truncated dynamic Huffman code lengths");
                return false;
            }
            IeHuffTable cl_t;
            if (!ie_huff_build(&cl_t, cl_lens, 19, false)) {
                ie_set_err(err_buf, err_cap, "invalid dynamic Huffman code-length tree");
                return false;
            }
            uint8_t all_lens[286 + 30];
            memset(all_lens, 0, sizeof(all_lens));
            int total = hlit + hdist;
            int idx = 0;
            while (idx < total) {
                if (++steps > max_steps) {
                    ie_set_err(err_buf, err_cap, "PNG DEFLATE step budget exceeded");
                    return false;
                }
                int sym = ie_huff_decode(&br, &cl_t);
                if (sym < 0) {
                    ie_set_err(err_buf, err_cap, "corrupt dynamic Huffman symbol");
                    return false;
                }
                if (sym < 16) {
                    all_lens[idx++] = (uint8_t)sym;
                } else {
                    uint8_t rep_val = 0u;
                    int rep_cnt = 0;
                    if (sym == 16) {
                        if (idx == 0) {
                            ie_set_err(err_buf, err_cap, "invalid dynamic Huffman repeat at index 0");
                            return false;
                        }
                        rep_val = all_lens[idx - 1];
                        rep_cnt = 3 + (int)ie_br_bits(&br, 2);
                    } else if (sym == 17) {
                        rep_val = 0u;
                        rep_cnt = 3 + (int)ie_br_bits(&br, 3);
                    } else if (sym == 18) {
                        rep_val = 0u;
                        rep_cnt = 11 + (int)ie_br_bits(&br, 7);
                    } else {
                        return false;
                    }
                    if (br.err || idx + rep_cnt > total) {
                        ie_set_err(err_buf, err_cap, "dynamic Huffman repeat exceeds table size");
                        return false;
                    }
                    for (int r = 0; r < rep_cnt; r++) all_lens[idx++] = rep_val;
                }
            }
            if (all_lens[256] == 0u) {
                ie_set_err(err_buf, err_cap, "dynamic Huffman table missing EOB symbol 256");
                return false;
            }
            IeHuffTable lit_t, dist_t;
            bool step_hit = false;
            if (!ie_huff_build(&lit_t, all_lens, hlit, false) ||
                !ie_huff_build(&dist_t, all_lens + hlit, hdist, true) ||
                !ie_inflate_block_huff(&br, &lit_t, &dist_t, out, expected_out_len,
                                       &out_pos, &steps, max_steps, &step_hit)) {
                ie_set_err(err_buf, err_cap, step_hit ? "PNG DEFLATE step budget exceeded"
                                                      : "invalid dynamic Huffman DEFLATE stream");
                return false;
            }
        } else {
            ie_set_err(err_buf, err_cap, "reserved DEFLATE block type 3");
            return false;
        }

        if (out_pos == block_start_out) {
            if (++empty_blocks > max_empty_blocks) {
                ie_set_err(err_buf, err_cap,
                           "PNG DEFLATE empty block count exceeds cap (%" PRIu64 ")",
                           max_empty_blocks);
                return false;
            }
        }
    }

    ie_br_align_byte(&br);
    {
        size_t unread_bytes = (br.len - br.pos) + (size_t)(br.bitcnt / 8);
        if (unread_bytes != 0u) {
            ie_set_err(err_buf, err_cap, "unexpected trailing bytes (%zu) in PNG zlib stream",
                       unread_bytes);
            return false;
        }
    }

    if (out_pos != expected_out_len) {
        ie_set_err(err_buf, err_cap,
                   "PNG decompressed byte count mismatch: got %zu expected %zu",
                   out_pos, expected_out_len);
        return false;
    }

    uint32_t want_adler = ie_rd_be32(zdata + zlen - 4u);
    uint32_t got_adler  = ie_adler32(out, expected_out_len);
    if (want_adler != got_adler) {
        ie_set_err(err_buf, err_cap, "PNG zlib Adler-32 checksum mismatch");
        return false;
    }
    return true;
}

static uint8_t ie_paeth(uint8_t a, uint8_t b, uint8_t c) {
    int p  = (int)a + (int)b - (int)c;
    int pa = p - (int)a; if (pa < 0) pa = -pa;
    int pb = p - (int)b; if (pb < 0) pb = -pb;
    int pc = p - (int)c; if (pc < 0) pc = -pc;
    if (pa <= pb && pa <= pc) return a;
    if (pb <= pc) return b;
    return c;
}

static bool ie_png_color_type_info(uint8_t color_type, int32_t *out_src_ch,
                                   size_t *out_bpp, bool *out_has_alpha) {
    switch (color_type) {
        case 0u: *out_src_ch = 1; *out_bpp = 1u; *out_has_alpha = false; return true; /* Gray */
        case 2u: *out_src_ch = 3; *out_bpp = 3u; *out_has_alpha = false; return true; /* RGB */
        case 3u: *out_src_ch = 3; *out_bpp = 1u; *out_has_alpha = false; return true; /* PLTE */
        case 4u: *out_src_ch = 2; *out_bpp = 2u; *out_has_alpha = true;  return true; /* Gray+A */
        case 6u: *out_src_ch = 4; *out_bpp = 4u; *out_has_alpha = true;  return true; /* RGBA */
        default: return false;
    }
}

TriPiImageEditError tripi_image_inspect_png_header(const uint8_t *png_bytes,
                                                   size_t png_len,
                                                   int32_t *out_w,
                                                   int32_t *out_h,
                                                   int32_t *out_channels,
                                                   TriPiImageOrientation *out_orient,
                                                   char *err_buf, size_t err_cap) {
    static const uint8_t k_png_sig[8] = { 137u, 80u, 78u, 71u, 13u, 10u, 26u, 10u };
    if (!png_bytes || png_len < 33u) {
        ie_set_err(err_buf, err_cap, "PNG buffer too small (%zu bytes)", png_len);
        return TRIPI_IMGEDIT_ERR_INVALID_IMAGE;
    }
    if (memcmp(png_bytes, k_png_sig, 8u) != 0) {
        ie_set_err(err_buf, err_cap, "invalid PNG signature");
        return TRIPI_IMGEDIT_ERR_INVALID_IMAGE;
    }
    uint32_t ihdr_len = ie_rd_be32(png_bytes + 8u);
    if (ihdr_len != 13u || memcmp(png_bytes + 12u, "IHDR", 4u) != 0) {
        ie_set_err(err_buf, err_cap, "missing or malformed PNG IHDR chunk");
        return TRIPI_IMGEDIT_ERR_INVALID_IMAGE;
    }
    uint32_t want_crc = ie_rd_be32(png_bytes + 29u);
    uint32_t got_crc  = ie_crc32(0u, png_bytes + 12u, 17u);
    if (want_crc != got_crc) {
        ie_set_err(err_buf, err_cap, "PNG IHDR CRC-32 mismatch");
        return TRIPI_IMGEDIT_ERR_INVALID_IMAGE;
    }

    uint32_t w = ie_rd_be32(png_bytes + 16u);
    uint32_t h = ie_rd_be32(png_bytes + 20u);
    uint8_t bit_depth  = png_bytes[24u];
    uint8_t color_type = png_bytes[25u];
    uint8_t comp       = png_bytes[26u];
    uint8_t filt       = png_bytes[27u];
    uint8_t interlace  = png_bytes[28u];

    if (w == 0u || h == 0u || w > (uint32_t)INT32_MAX || h > (uint32_t)INT32_MAX) {
        ie_set_err(err_buf, err_cap, "invalid PNG dimensions %ux%u", w, h);
        return TRIPI_IMGEDIT_ERR_DIM_LIMIT;
    }
    if (bit_depth != 8u) {
        ie_set_err(err_buf, err_cap, "unsupported PNG bit depth %u (expected 8)", bit_depth);
        return TRIPI_IMGEDIT_ERR_INVALID_IMAGE;
    }
    if (comp != 0u || filt != 0u || interlace != 0u) {
        ie_set_err(err_buf, err_cap, "unsupported PNG compression/filter/interlace flags");
        return TRIPI_IMGEDIT_ERR_INVALID_IMAGE;
    }
    int32_t src_ch = 0;
    size_t bpp = 0u;
    bool has_alpha = false;
    if (!ie_png_color_type_info(color_type, &src_ch, &bpp, &has_alpha)) {
        ie_set_err(err_buf, err_cap, "unsupported PNG color type %u", color_type);
        return TRIPI_IMGEDIT_ERR_INVALID_IMAGE;
    }

    TriPiImageOrientation orient = TRIPI_IMG_ORIENT_NORMAL;
    size_t pos = 33u;
    while (pos + 12u <= png_len) {
        uint32_t clen = ie_rd_be32(png_bytes + pos);
        if ((uint64_t)clen > (uint64_t)(png_len - pos - 12u)) break;
        const uint8_t *ctype = png_bytes + pos + 4u;
        const uint8_t *cdata = png_bytes + pos + 8u;
        if (memcmp(ctype, "eXIf", 4u) == 0) {
            uint32_t ccrc = ie_rd_be32(cdata + clen);
            if (ccrc == ie_crc32(0u, ctype, 4u + (size_t)clen)) {
                (void)ie_parse_exif_orientation(cdata, (size_t)clen, &orient);
            }
        } else if (memcmp(ctype, "tRNS", 4u) == 0 && color_type == 3u) {
            src_ch = 4;
        } else if (memcmp(ctype, "IEND", 4u) == 0) {
            break;
        }
        pos += 12u + (size_t)clen;
    }

    if (out_w) *out_w = (int32_t)w;
    if (out_h) *out_h = (int32_t)h;
    if (out_channels) *out_channels = src_ch;
    if (out_orient) *out_orient = orient;
    return TRIPI_IMGEDIT_OK;
}

TriPiImageEditError tripi_image_decode_png(const uint8_t *png_bytes,
                                           size_t png_len,
                                           const TriPiImageEditLimits *limits_in,
                                           TriPiImageBuf *out_img,
                                           char *err_buf, size_t err_cap) {
    if (!out_img) return TRIPI_IMGEDIT_ERR_INVALID_ARG;
    memset(out_img, 0, sizeof(*out_img));

    TriPiImageEditLimits lim;
    ie_resolve_limits(limits_in, &lim);

    if (!png_bytes || png_len == 0u) {
        ie_set_err(err_buf, err_cap, "empty PNG buffer");
        return TRIPI_IMGEDIT_ERR_INVALID_IMAGE;
    }
    if ((uint64_t)png_len > lim.max_encoded_bytes) {
        ie_set_err(err_buf, err_cap, "encoded PNG size %zu exceeds limit %" PRIu64,
                   png_len, lim.max_encoded_bytes);
        return TRIPI_IMGEDIT_ERR_MULTIPART_LIMIT;
    }

    int32_t w = 0, h = 0, hdr_ch = 0;
    TriPiImageOrientation orient = TRIPI_IMG_ORIENT_NORMAL;
    TriPiImageEditError rc = tripi_image_inspect_png_header(png_bytes, png_len,
                                                            &w, &h, &hdr_ch, &orient,
                                                            err_buf, err_cap);
    if (rc != TRIPI_IMGEDIT_OK) return rc;

    /* Enforce strict dimension, pixel, and memory ceilings BEFORE allocation! */
    if (w <= 0 || h <= 0 || w > lim.max_dim || h > lim.max_dim) {
        ie_set_err(err_buf, err_cap, "PNG dimensions %dx%d exceed max_dim %d", w, h, lim.max_dim);
        return TRIPI_IMGEDIT_ERR_DIM_LIMIT;
    }
    uint64_t n_pixels = 0u;
    if (!ie_mul_u64((uint64_t)w, (uint64_t)h, &n_pixels) || n_pixels > lim.max_pixels) {
        ie_set_err(err_buf, err_cap, "PNG pixel count %" PRIu64 " exceeds max_pixels %" PRIu64,
                   n_pixels, lim.max_pixels);
        return TRIPI_IMGEDIT_ERR_DIM_LIMIT;
    }

    uint8_t color_type = png_bytes[25u];
    int32_t src_ch = 0;
    size_t bpp = 0u;
    bool has_alpha = false;
    if (!ie_png_color_type_info(color_type, &src_ch, &bpp, &has_alpha)) {
        ie_set_err(err_buf, err_cap, "unsupported PNG color type %u", color_type);
        return TRIPI_IMGEDIT_ERR_INVALID_IMAGE;
    }

    uint64_t row_bytes_u64 = 0u, scanline_u64 = 0u, raw_len_u64 = 0u, rgba_bytes_u64 = 0u;
    if (!ie_mul_u64((uint64_t)w, (uint64_t)bpp, &row_bytes_u64) ||
        !ie_add_u64(row_bytes_u64, 1u, &scanline_u64) ||
        !ie_mul_u64(scanline_u64, (uint64_t)h, &raw_len_u64) ||
        !ie_mul_u64(n_pixels, 4u, &rgba_bytes_u64)) {
        ie_set_err(err_buf, err_cap, "PNG decoded buffer size overflow");
        return TRIPI_IMGEDIT_ERR_MEMORY_BUDGET;
    }
    uint64_t decode_peak = 0u;
    if (!ie_add_u64(raw_len_u64, rgba_bytes_u64, &decode_peak) ||
        decode_peak > lim.max_working_mem_bytes) {
        ie_set_err(err_buf, err_cap,
                   "PNG decode working memory %" PRIu64 " exceeds ceiling %" PRIu64,
                   decode_peak, lim.max_working_mem_bytes);
        return TRIPI_IMGEDIT_ERR_MEMORY_BUDGET;
    }

    /* Walk chunks, verify EVERY chunk CRC-32, gather PLTE/tRNS/eXIf/IDAT */
    uint8_t palette[256][3];
    uint8_t pal_alpha[256];
    memset(palette, 0, sizeof(palette));
    memset(pal_alpha, 255, sizeof(pal_alpha));
    size_t palette_entries = 0u;
    bool has_plte = false;
    bool has_trns = false;

    size_t idat_total = 0u;
    bool saw_idat = false;
    bool idat_closed = false;
    bool saw_iend = false;

    size_t pos = 33u; /* Right after IHDR */
    while (pos < png_len) {
        if (pos + 12u > png_len) {
            ie_set_err(err_buf, err_cap, "truncated PNG chunk header");
            return TRIPI_IMGEDIT_ERR_INVALID_IMAGE;
        }
        uint32_t clen = ie_rd_be32(png_bytes + pos);
        if ((uint64_t)clen > (uint64_t)(png_len - pos - 12u)) {
            ie_set_err(err_buf, err_cap, "truncated PNG chunk payload");
            return TRIPI_IMGEDIT_ERR_INVALID_IMAGE;
        }
        const uint8_t *ctype = png_bytes + pos + 4u;
        const uint8_t *cdata = png_bytes + pos + 8u;
        uint32_t want_crc = ie_rd_be32(cdata + clen);
        uint32_t got_crc  = ie_crc32(0u, ctype, 4u + (size_t)clen);
        if (want_crc != got_crc) {
            ie_set_err(err_buf, err_cap, "PNG chunk %.4s CRC-32 mismatch", (const char *)ctype);
            return TRIPI_IMGEDIT_ERR_INVALID_IMAGE;
        }

        if (memcmp(ctype, "IHDR", 4u) == 0) {
            ie_set_err(err_buf, err_cap, "duplicate PNG IHDR chunk");
            return TRIPI_IMGEDIT_ERR_INVALID_IMAGE;
        } else if (memcmp(ctype, "IDAT", 4u) == 0) {
            if (idat_closed) {
                ie_set_err(err_buf, err_cap, "non-contiguous PNG IDAT chunks");
                return TRIPI_IMGEDIT_ERR_INVALID_IMAGE;
            }
            saw_idat = true;
            if ((uint64_t)idat_total + (uint64_t)clen > lim.max_encoded_bytes) {
                ie_set_err(err_buf, err_cap, "PNG IDAT payload exceeds encoded byte limit");
                return TRIPI_IMGEDIT_ERR_MULTIPART_LIMIT;
            }
            idat_total += (size_t)clen;
        } else {
            if (saw_idat) idat_closed = true;
            if (memcmp(ctype, "PLTE", 4u) == 0) {
                if (clen == 0u || (clen % 3u) != 0u || clen > 768u) {
                    ie_set_err(err_buf, err_cap, "invalid PNG PLTE chunk length %u", clen);
                    return TRIPI_IMGEDIT_ERR_INVALID_IMAGE;
                }
                palette_entries = (size_t)(clen / 3u);
                for (size_t i = 0; i < palette_entries; i++) {
                    palette[i][0] = cdata[i * 3u + 0u];
                    palette[i][1] = cdata[i * 3u + 1u];
                    palette[i][2] = cdata[i * 3u + 2u];
                }
                has_plte = true;
            } else if (memcmp(ctype, "tRNS", 4u) == 0) {
                if (color_type == 3u) {
                    if (clen > 256u) {
                        ie_set_err(err_buf, err_cap, "invalid PNG tRNS chunk length");
                        return TRIPI_IMGEDIT_ERR_INVALID_IMAGE;
                    }
                    for (size_t i = 0; i < (size_t)clen; i++) pal_alpha[i] = cdata[i];
                    has_trns = true;
                    has_alpha = true;
                    src_ch = 4;
                }
            } else if (memcmp(ctype, "eXIf", 4u) == 0) {
                (void)ie_parse_exif_orientation(cdata, (size_t)clen, &orient);
            } else if (memcmp(ctype, "IEND", 4u) == 0) {
                if (clen != 0u) {
                    ie_set_err(err_buf, err_cap, "non-empty PNG IEND chunk");
                    return TRIPI_IMGEDIT_ERR_INVALID_IMAGE;
                }
                saw_iend = true;
                pos += 12u + (size_t)clen;
                break;
            }
        }
        pos += 12u + (size_t)clen;
    }

    if (!saw_idat || idat_total == 0u || !saw_iend) {
        ie_set_err(err_buf, err_cap, "incomplete PNG stream (missing IDAT or IEND)");
        return TRIPI_IMGEDIT_ERR_INVALID_IMAGE;
    }
    if (color_type == 3u && !has_plte) {
        ie_set_err(err_buf, err_cap, "indexed PNG missing PLTE chunk");
        return TRIPI_IMGEDIT_ERR_INVALID_IMAGE;
    }

    /* Account for idat_total alongside raw_buf and rgba in working-memory budget BEFORE malloc */
    {
        uint64_t full_decode_peak = 0u;
        if (!ie_add_u64(decode_peak, (uint64_t)idat_total, &full_decode_peak) ||
            full_decode_peak > lim.max_working_mem_bytes) {
            ie_set_err(err_buf, err_cap,
                       "PNG decode peak working memory %" PRIu64 " (incl. %zu IDAT) exceeds ceiling %" PRIu64,
                       full_decode_peak, idat_total, lim.max_working_mem_bytes);
            return TRIPI_IMGEDIT_ERR_MEMORY_BUDGET;
        }
    }

    uint8_t *idat_buf = (uint8_t *)malloc(idat_total);
    uint8_t *raw_buf  = (uint8_t *)malloc((size_t)raw_len_u64);
    uint8_t *rgba     = (uint8_t *)malloc((size_t)rgba_bytes_u64);
    if (!idat_buf || !raw_buf || !rgba) {
        free(idat_buf); free(raw_buf); free(rgba);
        ie_set_err(err_buf, err_cap, "OOM decoding PNG");
        return TRIPI_IMGEDIT_ERR_OOM;
    }

    /* Concatenate IDAT payloads */
    size_t idat_off = 0u;
    pos = 33u;
    while (pos + 12u <= png_len) {
        uint32_t clen = ie_rd_be32(png_bytes + pos);
        const uint8_t *ctype = png_bytes + pos + 4u;
        const uint8_t *cdata = png_bytes + pos + 8u;
        if (memcmp(ctype, "IDAT", 4u) == 0 && clen > 0u) {
            memcpy(idat_buf + idat_off, cdata, (size_t)clen);
            idat_off += (size_t)clen;
        } else if (memcmp(ctype, "IEND", 4u) == 0) {
            break;
        }
        pos += 12u + (size_t)clen;
    }

    bool ok = ie_inflate_zlib(idat_buf, idat_total, raw_buf, (size_t)raw_len_u64, err_buf, err_cap);
    free(idat_buf);
    if (!ok) {
        free(raw_buf); free(rgba);
        return TRIPI_IMGEDIT_ERR_INVALID_IMAGE;
    }

    /* Unfilter scanlines in-place (each scanline has 1 filter byte + row_bytes) */
    const size_t row_bytes = (size_t)row_bytes_u64;
    const size_t scanline  = (size_t)scanline_u64;
    for (int32_t y = 0; y < h; y++) {
        uint8_t *line = raw_buf + (size_t)y * scanline;
        uint8_t filt  = line[0];
        uint8_t *cur  = line + 1u;
        const uint8_t *prev = (y > 0) ? (raw_buf + (size_t)(y - 1) * scanline + 1u) : NULL;

        if (filt == 0u) {
            /* None */
        } else if (filt == 1u) {
            for (size_t x = bpp; x < row_bytes; x++) {
                cur[x] = (uint8_t)(cur[x] + cur[x - bpp]);
            }
        } else if (filt == 2u) {
            if (prev) {
                for (size_t x = 0; x < row_bytes; x++) {
                    cur[x] = (uint8_t)(cur[x] + prev[x]);
                }
            }
        } else if (filt == 3u) {
            for (size_t x = 0; x < row_bytes; x++) {
                uint8_t a = (x >= bpp) ? cur[x - bpp] : 0u;
                uint8_t b = prev ? prev[x] : 0u;
                cur[x] = (uint8_t)(cur[x] + (uint8_t)(((unsigned)a + (unsigned)b) >> 1));
            }
        } else if (filt == 4u) {
            for (size_t x = 0; x < row_bytes; x++) {
                uint8_t a = (x >= bpp) ? cur[x - bpp] : 0u;
                uint8_t b = prev ? prev[x] : 0u;
                uint8_t c = (prev && x >= bpp) ? prev[x - bpp] : 0u;
                cur[x] = (uint8_t)(cur[x] + ie_paeth(a, b, c));
            }
        } else {
            free(raw_buf); free(rgba);
            ie_set_err(err_buf, err_cap, "invalid PNG scanline filter type %u", filt);
            return TRIPI_IMGEDIT_ERR_INVALID_IMAGE;
        }

        uint8_t *dst_row = rgba + (size_t)y * (size_t)w * 4u;
        for (int32_t x = 0; x < w; x++) {
            uint8_t *dp = dst_row + (size_t)x * 4u;
            if (color_type == 0u) {
                uint8_t g = cur[x];
                dp[0] = g; dp[1] = g; dp[2] = g; dp[3] = 255u;
            } else if (color_type == 2u) {
                dp[0] = cur[(size_t)x * 3u + 0u];
                dp[1] = cur[(size_t)x * 3u + 1u];
                dp[2] = cur[(size_t)x * 3u + 2u];
                dp[3] = 255u;
            } else if (color_type == 3u) {
                uint8_t pi = cur[x];
                if ((size_t)pi >= palette_entries) {
                    free(raw_buf); free(rgba);
                    ie_set_err(err_buf, err_cap, "PNG palette index %u out of bounds", pi);
                    return TRIPI_IMGEDIT_ERR_INVALID_IMAGE;
                }
                dp[0] = palette[pi][0];
                dp[1] = palette[pi][1];
                dp[2] = palette[pi][2];
                dp[3] = has_trns ? pal_alpha[pi] : 255u;
            } else if (color_type == 4u) {
                uint8_t g = cur[(size_t)x * 2u + 0u];
                uint8_t a = cur[(size_t)x * 2u + 1u];
                dp[0] = g; dp[1] = g; dp[2] = g; dp[3] = a;
            } else { /* color_type == 6u */
                dp[0] = cur[(size_t)x * 4u + 0u];
                dp[1] = cur[(size_t)x * 4u + 1u];
                dp[2] = cur[(size_t)x * 4u + 2u];
                dp[3] = cur[(size_t)x * 4u + 3u];
            }
        }
    }

    free(raw_buf);
    out_img->rgba            = rgba;
    out_img->width           = w;
    out_img->height          = h;
    out_img->source_channels = src_ch;
    out_img->has_alpha       = has_alpha;
    out_img->orientation     = orient;
    return TRIPI_IMGEDIT_OK;
}

TriPiImageEditError tripi_image_buf_from_raw(const uint8_t *pixels,
                                             int32_t width,
                                             int32_t height,
                                             int32_t channels,
                                             TriPiImageOrientation orientation,
                                             const TriPiImageEditLimits *limits_in,
                                             TriPiImageBuf *out_img,
                                             char *err_buf, size_t err_cap) {
    if (!pixels || !out_img) {
        ie_set_err(err_buf, err_cap, "null pixel buffer or output image");
        return TRIPI_IMGEDIT_ERR_INVALID_ARG;
    }
    memset(out_img, 0, sizeof(*out_img));

    TriPiImageEditLimits lim;
    ie_resolve_limits(limits_in, &lim);

    if (width <= 0 || height <= 0 || width > lim.max_dim || height > lim.max_dim) {
        ie_set_err(err_buf, err_cap, "raw image dimensions %dx%d exceed limit %d",
                   width, height, lim.max_dim);
        return TRIPI_IMGEDIT_ERR_DIM_LIMIT;
    }
    if (channels != 1 && channels != 2 && channels != 3 && channels != 4) {
        ie_set_err(err_buf, err_cap, "unsupported channel count %d (expected 1, 2, 3, or 4)", channels);
        return TRIPI_IMGEDIT_ERR_INVALID_IMAGE;
    }
    if ((int)orientation < 1 || (int)orientation > 8) {
        ie_set_err(err_buf, err_cap, "invalid EXIF orientation %d (expected 1..8)", (int)orientation);
        return TRIPI_IMGEDIT_ERR_INVALID_ARG;
    }

    uint64_t n_pixels = 0u, rgba_bytes = 0u;
    if (!ie_mul_u64((uint64_t)width, (uint64_t)height, &n_pixels) || n_pixels > lim.max_pixels) {
        ie_set_err(err_buf, err_cap, "raw image pixels %" PRIu64 " exceed limit %" PRIu64,
                   n_pixels, lim.max_pixels);
        return TRIPI_IMGEDIT_ERR_DIM_LIMIT;
    }
    if (!ie_mul_u64(n_pixels, 4u, &rgba_bytes) || rgba_bytes > lim.max_working_mem_bytes) {
        ie_set_err(err_buf, err_cap, "raw image memory %" PRIu64 " exceeds ceiling %" PRIu64,
                   rgba_bytes, lim.max_working_mem_bytes);
        return TRIPI_IMGEDIT_ERR_MEMORY_BUDGET;
    }

    uint8_t *rgba = (uint8_t *)malloc((size_t)rgba_bytes);
    if (!rgba) {
        ie_set_err(err_buf, err_cap, "OOM allocating RGBA image");
        return TRIPI_IMGEDIT_ERR_OOM;
    }
    for (size_t i = 0; i < (size_t)n_pixels; i++) {
        uint8_t *dp = rgba + i * 4u;
        if (channels == 1) {
            uint8_t g = pixels[i];
            dp[0] = g; dp[1] = g; dp[2] = g; dp[3] = 255u;
        } else if (channels == 2) {
            uint8_t g = pixels[i * 2u + 0u];
            dp[0] = g; dp[1] = g; dp[2] = g; dp[3] = pixels[i * 2u + 1u];
        } else if (channels == 3) {
            dp[0] = pixels[i * 3u + 0u];
            dp[1] = pixels[i * 3u + 1u];
            dp[2] = pixels[i * 3u + 2u];
            dp[3] = 255u;
        } else {
            memcpy(dp, pixels + i * 4u, 4u);
        }
    }

    out_img->rgba            = rgba;
    out_img->width           = width;
    out_img->height          = height;
    out_img->source_channels = channels;
    out_img->has_alpha       = (channels == 2 || channels == 4);
    out_img->orientation     = orientation;
    return TRIPI_IMGEDIT_OK;
}

void tripi_image_buf_free(TriPiImageBuf *img) {
    if (!img) return;
    free(img->rgba);
    memset(img, 0, sizeof(*img));
}

/* ============================================================================
 * EXIF Orientation Normalization & Aspect-Preserving Alignment
 * ============================================================================ */

TriPiImageEditError tripi_image_normalize_orientation(const TriPiImageBuf *src,
                                                      TriPiImageBuf *dst,
                                                      char *err_buf, size_t err_cap) {
    if (!src || !src->rgba || src->width <= 0 || src->height <= 0 || !dst) {
        ie_set_err(err_buf, err_cap, "invalid source image for orientation normalization");
        return TRIPI_IMGEDIT_ERR_INVALID_ARG;
    }
    memset(dst, 0, sizeof(*dst));
    int orient = (int)src->orientation;
    if (orient < 1 || orient > 8) {
        ie_set_err(err_buf, err_cap, "invalid orientation value %d", orient);
        return TRIPI_IMGEDIT_ERR_INVALID_ARG;
    }

    int32_t sw = src->width;
    int32_t sh = src->height;
    bool swaps = (orient >= 5);
    int32_t dw = swaps ? sh : sw;
    int32_t dh = swaps ? sw : sh;

    uint64_t bytes = 0u;
    if (!ie_mul_u64((uint64_t)dw, (uint64_t)dh, &bytes) || !ie_mul_u64(bytes, 4u, &bytes)) {
        return TRIPI_IMGEDIT_ERR_MEMORY_BUDGET;
    }
    uint8_t *out = (uint8_t *)malloc((size_t)bytes);
    if (!out) {
        ie_set_err(err_buf, err_cap, "OOM normalizing orientation");
        return TRIPI_IMGEDIT_ERR_OOM;
    }

    if (orient == TRIPI_IMG_ORIENT_NORMAL) {
        memcpy(out, src->rgba, (size_t)bytes);
    } else {
        for (int32_t y = 0; y < sh; y++) {
            for (int32_t x = 0; x < sw; x++) {
                int32_t dx = x, dy = y;
                switch (orient) {
                    case TRIPI_IMG_ORIENT_FLIP_H:     dx = sw - 1 - x; dy = y;           break;
                    case TRIPI_IMG_ORIENT_ROT_180:    dx = sw - 1 - x; dy = sh - 1 - y;  break;
                    case TRIPI_IMG_ORIENT_FLIP_V:     dx = x;          dy = sh - 1 - y;  break;
                    case TRIPI_IMG_ORIENT_TRANSPOSE:  dx = y;          dy = x;           break;
                    case TRIPI_IMG_ORIENT_ROT_90_CW:  dx = sh - 1 - y; dy = x;           break;
                    case TRIPI_IMG_ORIENT_TRANSVERSE: dx = sh - 1 - y; dy = sw - 1 - x;  break;
                    case TRIPI_IMG_ORIENT_ROT_270_CW: dx = y;          dy = sw - 1 - x;  break;
                    default: break;
                }
                const uint8_t *sp = src->rgba + ((size_t)y * (size_t)sw + (size_t)x) * 4u;
                uint8_t       *dp = out       + ((size_t)dy * (size_t)dw + (size_t)dx) * 4u;
                memcpy(dp, sp, 4u);
            }
        }
    }

    dst->rgba            = out;
    dst->width           = dw;
    dst->height          = dh;
    dst->source_channels = src->source_channels;
    dst->has_alpha       = src->has_alpha;
    dst->orientation     = TRIPI_IMG_ORIENT_NORMAL;
    return TRIPI_IMGEDIT_OK;
}

static int32_t ie_round_up_stride(int32_t v, int32_t stride, int32_t min_d, int32_t max_d) {
    if (v < min_d) v = min_d;
    int32_t aligned = ((v + stride - 1) / stride) * stride;
    if (aligned > max_d) {
        aligned = (max_d / stride) * stride;
    }
    if (aligned < min_d) {
        aligned = ((min_d + stride - 1) / stride) * stride;
    }
    return aligned;
}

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
                                                  char *err_buf, size_t err_cap) {
    if (!out_geom || src_w <= 0 || src_h <= 0 || align_stride <= 0 ||
        vae_spatial_scale <= 0 || (align_stride % vae_spatial_scale) != 0 ||
        min_dim <= 0 || max_dim < min_dim || max_pixels == 0u) {
        ie_set_err(err_buf, err_cap, "invalid geometry alignment parameters");
        return TRIPI_IMGEDIT_ERR_INVALID_ARG;
    }
    if ((req_w < 0 || req_h < 0) || ((req_w == 0) != (req_h == 0))) {
        ie_set_err(err_buf, err_cap, "requested width and height must both be 0 or both positive");
        return TRIPI_IMGEDIT_ERR_INVALID_ARG;
    }

    int32_t eff_max = (max_dim / align_stride) * align_stride;
    int32_t eff_min = ((min_dim + align_stride - 1) / align_stride) * align_stride;
    if (eff_max < eff_min) {
        ie_set_err(err_buf, err_cap, "invalid min/max dimension bounds for stride %d", align_stride);
        return TRIPI_IMGEDIT_ERR_DIM_LIMIT;
    }

    int32_t target_w = 0, target_h = 0;
    bool explicit_req = (req_w > 0 && req_h > 0);
    if (explicit_req) {
        if (req_w > max_dim || req_h > max_dim) {
            ie_set_err(err_buf, err_cap, "requested size %dx%d exceeds max_dim %d", req_w, req_h, max_dim);
            return TRIPI_IMGEDIT_ERR_DIM_LIMIT;
        }
        target_w = ie_round_up_stride(req_w, align_stride, eff_min, eff_max);
        target_h = ie_round_up_stride(req_h, align_stride, eff_min, eff_max);
    } else {
        double sw = (double)src_w;
        double sh = (double)src_h;
        double scale = 1.0;
        if (sw > (double)eff_max) scale = fmin(scale, (double)eff_max / sw);
        if (sh > (double)eff_max) scale = fmin(scale, (double)eff_max / sh);
        if (sw * sh * scale * scale > (double)max_pixels) {
            scale = fmin(scale, sqrt((double)max_pixels / (sw * sh)));
        }
        int32_t scaled_w = (int32_t)llround(sw * scale);
        int32_t scaled_h = (int32_t)llround(sh * scale);
        if (scaled_w < 1) scaled_w = 1;
        if (scaled_h < 1) scaled_h = 1;
        target_w = ie_round_up_stride(scaled_w, align_stride, eff_min, eff_max);
        target_h = ie_round_up_stride(scaled_h, align_stride, eff_min, eff_max);
        /* Step down by stride if rounding up pushed pixel count over max_pixels */
        while ((uint64_t)target_w * (uint64_t)target_h > max_pixels) {
            if (target_w >= target_h && target_w - align_stride >= eff_min) {
                target_w -= align_stride;
            } else if (target_h - align_stride >= eff_min) {
                target_h -= align_stride;
            } else {
                break;
            }
        }
    }

    uint64_t aligned_pixels = 0u;
    if (!ie_mul_u64((uint64_t)target_w, (uint64_t)target_h, &aligned_pixels) ||
        aligned_pixels > max_pixels) {
        ie_set_err(err_buf, err_cap, "aligned size %dx%d exceeds max_pixels %" PRIu64,
                   target_w, target_h, max_pixels);
        return TRIPI_IMGEDIT_ERR_DIM_LIMIT;
    }

    memset(out_geom, 0, sizeof(*out_geom));
    out_geom->src_w             = src_w;
    out_geom->src_h             = src_h;
    out_geom->aligned_w         = target_w;
    out_geom->aligned_h         = target_h;
    out_geom->lat_w             = target_w / vae_spatial_scale;
    out_geom->lat_h             = target_h / vae_spatial_scale;
    out_geom->align_stride      = align_stride;
    out_geom->vae_spatial_scale = vae_spatial_scale;
    out_geom->fit_mode          = fit_mode;

    if (src_w == target_w && src_h == target_h) {
        out_geom->content_x   = 0;
        out_geom->content_y   = 0;
        out_geom->content_w   = target_w;
        out_geom->content_h   = target_h;
        out_geom->crop_x      = 0;
        out_geom->crop_y      = 0;
        out_geom->crop_w      = src_w;
        out_geom->crop_h      = src_h;
        out_geom->is_identity = true;
        return TRIPI_IMGEDIT_OK;
    }

    if (fit_mode == TRIPI_IMG_FIT_CONTAIN_PAD) {
        /* When auto-aligning a small unaligned source that already fits, preserve 1:1
         * pixel scale and pad to stride rather than blurring with slight upscaling. */
        if (!explicit_req && src_w <= target_w && src_h <= target_h) {
            out_geom->content_w = src_w;
            out_geom->content_h = src_h;
        } else {
            double sx = (double)target_w / (double)src_w;
            double sy = (double)target_h / (double)src_h;
            double sc = (sx < sy) ? sx : sy;
            int32_t cw = (int32_t)llround((double)src_w * sc);
            int32_t ch = (int32_t)llround((double)src_h * sc);
            if (cw < 1) cw = 1;
            if (ch < 1) ch = 1;
            if (cw > target_w) cw = target_w;
            if (ch > target_h) ch = target_h;
            out_geom->content_w = cw;
            out_geom->content_h = ch;
        }
        out_geom->content_x = (target_w - out_geom->content_w) / 2;
        out_geom->content_y = (target_h - out_geom->content_h) / 2;
        out_geom->crop_x    = 0;
        out_geom->crop_y    = 0;
        out_geom->crop_w    = src_w;
        out_geom->crop_h    = src_h;
    } else if (fit_mode == TRIPI_IMG_FIT_COVER_CROP) {
        double src_ar = (double)src_w / (double)src_h;
        double dst_ar = (double)target_w / (double)target_h;
        int32_t crop_w = src_w, crop_h = src_h;
        if (src_ar > dst_ar) {
            crop_w = (int32_t)llround((double)src_h * dst_ar);
            if (crop_w < 1) crop_w = 1;
            if (crop_w > src_w) crop_w = src_w;
        } else {
            crop_h = (int32_t)llround((double)src_w / dst_ar);
            if (crop_h < 1) crop_h = 1;
            if (crop_h > src_h) crop_h = src_h;
        }
        out_geom->crop_w    = crop_w;
        out_geom->crop_h    = crop_h;
        out_geom->crop_x    = (src_w - crop_w) / 2;
        out_geom->crop_y    = (src_h - crop_h) / 2;
        out_geom->content_x = 0;
        out_geom->content_y = 0;
        out_geom->content_w = target_w;
        out_geom->content_h = target_h;
    } else { /* TRIPI_IMG_FIT_EXACT_STRETCH */
        out_geom->crop_x    = 0;
        out_geom->crop_y    = 0;
        out_geom->crop_w    = src_w;
        out_geom->crop_h    = src_h;
        out_geom->content_x = 0;
        out_geom->content_y = 0;
        out_geom->content_w = target_w;
        out_geom->content_h = target_h;
    }
    return TRIPI_IMGEDIT_OK;
}

static void ie_bilinear_sample_rgba(const uint8_t *src, int32_t sw, int32_t sh,
                                    double sx, double sy, uint8_t out[4]) {
    if (sx < 0.0) sx = 0.0;
    if (sy < 0.0) sy = 0.0;
    if (sx > (double)(sw - 1)) sx = (double)(sw - 1);
    if (sy > (double)(sh - 1)) sy = (double)(sh - 1);

    int32_t x0 = (int32_t)floor(sx);
    int32_t y0 = (int32_t)floor(sy);
    int32_t x1 = (x0 + 1 < sw) ? (x0 + 1) : x0;
    int32_t y1 = (y0 + 1 < sh) ? (y0 + 1) : y0;
    double fx = sx - (double)x0;
    double fy = sy - (double)y0;

    const uint8_t *p00 = src + ((size_t)y0 * (size_t)sw + (size_t)x0) * 4u;
    const uint8_t *p10 = src + ((size_t)y0 * (size_t)sw + (size_t)x1) * 4u;
    const uint8_t *p01 = src + ((size_t)y1 * (size_t)sw + (size_t)x0) * 4u;
    const uint8_t *p11 = src + ((size_t)y1 * (size_t)sw + (size_t)x1) * 4u;

    for (int c = 0; c < 4; c++) {
        double top = (double)p00[c] * (1.0 - fx) + (double)p10[c] * fx;
        double bot = (double)p01[c] * (1.0 - fx) + (double)p11[c] * fx;
        double val = top * (1.0 - fy) + bot * fy;
        int iv = (int)llround(val);
        if (iv < 0) iv = 0;
        if (iv > 255) iv = 255;
        out[c] = (uint8_t)iv;
    }
}

TriPiImageEditError tripi_image_align_rgba(const TriPiImageBuf *src,
                                           const TriPiImageAlignGeometry *geom,
                                           const uint8_t pad_rgba[4],
                                           TriPiImageBuf *dst,
                                           char *err_buf, size_t err_cap) {
    if (!src || !src->rgba || !geom || !dst ||
        src->width != geom->src_w || src->height != geom->src_h) {
        ie_set_err(err_buf, err_cap, "source image dimensions do not match alignment geometry");
        return TRIPI_IMGEDIT_ERR_INVALID_ARG;
    }
    memset(dst, 0, sizeof(*dst));

    uint64_t n_px = 0u, n_bytes = 0u;
    if (!ie_mul_u64((uint64_t)geom->aligned_w, (uint64_t)geom->aligned_h, &n_px) ||
        !ie_mul_u64(n_px, 4u, &n_bytes)) {
        return TRIPI_IMGEDIT_ERR_MEMORY_BUDGET;
    }
    uint8_t *out = (uint8_t *)malloc((size_t)n_bytes);
    if (!out) {
        ie_set_err(err_buf, err_cap, "OOM allocating aligned RGBA canvas");
        return TRIPI_IMGEDIT_ERR_OOM;
    }

    if (geom->is_identity) {
        memcpy(out, src->rgba, (size_t)n_bytes);
    } else {
        uint8_t pad[4] = { 0u, 0u, 0u, 255u };
        if (pad_rgba) memcpy(pad, pad_rgba, 4u);
        for (size_t i = 0; i < (size_t)n_px; i++) {
            memcpy(out + i * 4u, pad, 4u);
        }

        if (geom->content_w == geom->crop_w && geom->content_h == geom->crop_h) {
            /* Exact 1:1 copy inside content rectangle (zero resampling blur) */
            for (int32_t y = 0; y < geom->content_h; y++) {
                const uint8_t *srow = src->rgba + ((size_t)(geom->crop_y + y) * (size_t)src->width +
                                                   (size_t)geom->crop_x) * 4u;
                uint8_t *drow = out + ((size_t)(geom->content_y + y) * (size_t)geom->aligned_w +
                                       (size_t)geom->content_x) * 4u;
                memcpy(drow, srow, (size_t)geom->content_w * 4u);
            }
        } else {
            for (int32_t y = 0; y < geom->content_h; y++) {
                double sy = (double)geom->crop_y +
                            (((double)y + 0.5) * (double)geom->crop_h / (double)geom->content_h) - 0.5;
                for (int32_t x = 0; x < geom->content_w; x++) {
                    double sx = (double)geom->crop_x +
                                (((double)x + 0.5) * (double)geom->crop_w / (double)geom->content_w) - 0.5;
                    uint8_t *dp = out + ((size_t)(geom->content_y + y) * (size_t)geom->aligned_w +
                                         (size_t)(geom->content_x + x)) * 4u;
                    ie_bilinear_sample_rgba(src->rgba, src->width, src->height, sx, sy, dp);
                }
            }
        }
    }

    dst->rgba            = out;
    dst->width           = geom->aligned_w;
    dst->height          = geom->aligned_h;
    dst->source_channels = src->source_channels;
    dst->has_alpha       = src->has_alpha;
    dst->orientation     = TRIPI_IMG_ORIENT_NORMAL;
    return TRIPI_IMGEDIT_OK;
}

void tripi_image_rgba_to_chw_f32(const uint8_t *rgba, int32_t w, int32_t h, float *out_chw_3xhxw) {
    if (!rgba || !out_chw_3xhxw || w <= 0 || h <= 0) return;
    size_t hw = (size_t)w * (size_t)h;
    float *r = out_chw_3xhxw;
    float *g = out_chw_3xhxw + hw;
    float *b = out_chw_3xhxw + 2u * hw;
    const float inv255_x2 = 2.0f / 255.0f;
    for (size_t i = 0; i < hw; i++) {
        r[i] = (float)rgba[i * 4u + 0u] * inv255_x2 - 1.0f;
        g[i] = (float)rgba[i * 4u + 1u] * inv255_x2 - 1.0f;
        b[i] = (float)rgba[i * 4u + 2u] * inv255_x2 - 1.0f;
    }
}

void tripi_image_chw_f32_to_rgb_u8(const float *chw_3xhxw, int32_t w, int32_t h, uint8_t *out_rgb_hwc) {
    if (!chw_3xhxw || !out_rgb_hwc || w <= 0 || h <= 0) return;
    size_t hw = (size_t)w * (size_t)h;
    const float *r = chw_3xhxw;
    const float *g = chw_3xhxw + hw;
    const float *b = chw_3xhxw + 2u * hw;
    for (size_t i = 0; i < hw; i++) {
        float vals[3] = { r[i], g[i], b[i] };
        for (int c = 0; c < 3; c++) {
            float v = vals[c];
            if (!isfinite(v) || v < -1.0f) v = -1.0f;
            else if (v > 1.0f) v = 1.0f;
            int iv = (int)((v * 0.5f + 0.5f) * 255.0f + 0.5f);
            if (iv < 0) iv = 0;
            if (iv > 255) iv = 255;
            out_rgb_hwc[i * 3u + (size_t)c] = (uint8_t)iv;
        }
    }
}

/* ============================================================================
 * Mask Extraction, Alignment & Latent Grid Downsampling
 * ============================================================================ */

static float ie_bilinear_sample_f32(const float *src, int32_t sw, int32_t sh,
                                    double sx, double sy) {
    if (sx < 0.0) sx = 0.0;
    if (sy < 0.0) sy = 0.0;
    if (sx > (double)(sw - 1)) sx = (double)(sw - 1);
    if (sy > (double)(sh - 1)) sy = (double)(sh - 1);

    int32_t x0 = (int32_t)floor(sx);
    int32_t y0 = (int32_t)floor(sy);
    int32_t x1 = (x0 + 1 < sw) ? (x0 + 1) : x0;
    int32_t y1 = (y0 + 1 < sh) ? (y0 + 1) : y0;
    double fx = sx - (double)x0;
    double fy = sy - (double)y0;

    double p00 = (double)src[(size_t)y0 * (size_t)sw + (size_t)x0];
    double p10 = (double)src[(size_t)y0 * (size_t)sw + (size_t)x1];
    double p01 = (double)src[(size_t)y1 * (size_t)sw + (size_t)x0];
    double p11 = (double)src[(size_t)y1 * (size_t)sw + (size_t)x1];

    double top = p00 * (1.0 - fx) + p10 * fx;
    double bot = p01 * (1.0 - fx) + p11 * fx;
    float v = (float)(top * (1.0 - fy) + bot * fy);
    if (v < 0.0f) v = 0.0f;
    if (v > 1.0f) v = 1.0f;
    return v;
}

TriPiImageEditError tripi_image_mask_classify(const float *latent_mask,
                                              int32_t lat_w,
                                              int32_t lat_h,
                                              TriPiImageMaskStats *out_stats) {
    if (!latent_mask || lat_w <= 0 || lat_h <= 0 || !out_stats) {
        return TRIPI_IMGEDIT_ERR_INVALID_ARG;
    }
    memset(out_stats, 0, sizeof(*out_stats));
    size_t total = (size_t)lat_w * (size_t)lat_h;
    float mn = 1.0f, mx = 0.0f;
    double sum = 0.0;
    size_t zc = 0u, fc = 0u, pc = 0u;

    for (size_t i = 0; i < total; i++) {
        float v = latent_mask[i];
        if (!isfinite(v) || v < 0.0f || v > 1.0f) {
            return TRIPI_IMGEDIT_ERR_MASK_MISMATCH;
        }
        if (v < mn) mn = v;
        if (v > mx) mx = v;
        sum += (double)v;
        if (v == 0.0f) zc++;
        else if (v == 1.0f) fc++;
        else pc++;
    }

    out_stats->min_val       = mn;
    out_stats->max_val       = mx;
    out_stats->mean_val      = (float)(sum / (double)total);
    out_stats->zero_cells    = zc;
    out_stats->full_cells    = fc;
    out_stats->partial_cells = pc;
    out_stats->total_cells   = total;
    if (zc == total) {
        out_stats->mask_class = TRIPI_IMG_MASK_CLASS_ZERO;
    } else if (fc == total) {
        out_stats->mask_class = TRIPI_IMG_MASK_CLASS_FULL;
    } else {
        out_stats->mask_class = TRIPI_IMG_MASK_CLASS_PARTIAL;
    }
    return TRIPI_IMGEDIT_OK;
}

TriPiImageEditError tripi_image_prepare_mask(const TriPiImageBuf *mask_img,
                                             const TriPiImageAlignGeometry *geom,
                                             TriPiImageMaskSource source,
                                             float binarize_thresh,
                                             TriPiImageMask *out_mask,
                                             char *err_buf, size_t err_cap) {
    if (!mask_img || !mask_img->rgba || !geom || !out_mask) {
        ie_set_err(err_buf, err_cap, "invalid arguments to tripi_image_prepare_mask");
        return TRIPI_IMGEDIT_ERR_INVALID_ARG;
    }
    memset(out_mask, 0, sizeof(*out_mask));

    if (mask_img->width != geom->src_w || mask_img->height != geom->src_h) {
        ie_set_err(err_buf, err_cap,
                   "mask dimensions %dx%d do not match source image %dx%d",
                   mask_img->width, mask_img->height, geom->src_w, geom->src_h);
        return TRIPI_IMGEDIT_ERR_MASK_MISMATCH;
    }
    if (source == TRIPI_IMG_MASK_ALPHA && !mask_img->has_alpha) {
        ie_set_err(err_buf, err_cap, "alpha mask mode requires an alpha channel in mask image");
        return TRIPI_IMGEDIT_ERR_MASK_MISMATCH;
    }
    if (!isfinite(binarize_thresh) || binarize_thresh > 1.0f) {
        ie_set_err(err_buf, err_cap, "invalid mask binarize threshold");
        return TRIPI_IMGEDIT_ERR_INVALID_ARG;
    }

    bool use_alpha = (source == TRIPI_IMG_MASK_ALPHA) ||
                     (source == TRIPI_IMG_MASK_AUTO && mask_img->has_alpha);

    size_t src_px = (size_t)geom->src_w * (size_t)geom->src_h;
    size_t al_px  = (size_t)geom->aligned_w * (size_t)geom->aligned_h;
    size_t lat_px = (size_t)geom->lat_w * (size_t)geom->lat_h;

    float *src_w_mask = (float *)malloc(src_px * sizeof(float));
    float *px_mask    = (float *)calloc(al_px, sizeof(float)); /* Pad border defaults to 0.0 (preserve) */
    float *lat_mask   = (float *)malloc(lat_px * sizeof(float));
    if (!src_w_mask || !px_mask || !lat_mask) {
        free(src_w_mask); free(px_mask); free(lat_mask);
        ie_set_err(err_buf, err_cap, "OOM allocating mask buffers");
        return TRIPI_IMGEDIT_ERR_OOM;
    }

    for (size_t i = 0; i < src_px; i++) {
        const uint8_t *p = mask_img->rgba + i * 4u;
        float w = 0.0f;
        if (use_alpha) {
            /* OpenAI convention: transparent (A=0) => replace=1.0, opaque (A=255) => preserve=0.0 */
            if (p[3] == 255u) w = 0.0f;
            else if (p[3] == 0u) w = 1.0f;
            else w = 1.0f - (float)p[3] / 255.0f;
        } else {
            /* Luminance convention: white (255) => replace=1.0, black (0) => preserve=0.0 */
            if (p[0] == 0u && p[1] == 0u && p[2] == 0u) w = 0.0f;
            else if (p[0] == 255u && p[1] == 255u && p[2] == 255u) w = 1.0f;
            else w = (0.299f * (float)p[0] + 0.587f * (float)p[1] + 0.114f * (float)p[2]) / 255.0f;
        }
        if (w < 0.0f) w = 0.0f;
        if (w > 1.0f) w = 1.0f;
        src_w_mask[i] = w;
    }

    if (geom->is_identity) {
        memcpy(px_mask, src_w_mask, src_px * sizeof(float));
    } else if (geom->content_w == geom->crop_w && geom->content_h == geom->crop_h) {
        for (int32_t y = 0; y < geom->content_h; y++) {
            const float *srow = src_w_mask + (size_t)(geom->crop_y + y) * (size_t)geom->src_w +
                                (size_t)geom->crop_x;
            float *drow = px_mask + (size_t)(geom->content_y + y) * (size_t)geom->aligned_w +
                          (size_t)geom->content_x;
            memcpy(drow, srow, (size_t)geom->content_w * sizeof(float));
        }
    } else {
        for (int32_t y = 0; y < geom->content_h; y++) {
            double sy = (double)geom->crop_y +
                        (((double)y + 0.5) * (double)geom->crop_h / (double)geom->content_h) - 0.5;
            for (int32_t x = 0; x < geom->content_w; x++) {
                double sx = (double)geom->crop_x +
                            (((double)x + 0.5) * (double)geom->crop_w / (double)geom->content_w) - 0.5;
                px_mask[(size_t)(geom->content_y + y) * (size_t)geom->aligned_w +
                        (size_t)(geom->content_x + x)] =
                    ie_bilinear_sample_f32(src_w_mask, geom->src_w, geom->src_h, sx, sy);
            }
        }
    }
    free(src_w_mask);

    if (binarize_thresh > 0.0f) {
        for (size_t i = 0; i < al_px; i++) {
            px_mask[i] = (px_mask[i] >= binarize_thresh) ? 1.0f : 0.0f;
        }
    }

    /* Area-average pixel mask [aligned_h, aligned_w] -> latent grid [lat_h, lat_w] */
    const int32_t sc = geom->vae_spatial_scale;
    const double inv_area = 1.0 / ((double)sc * (double)sc);
    for (int32_t ly = 0; ly < geom->lat_h; ly++) {
        for (int32_t lx = 0; lx < geom->lat_w; lx++) {
            double acc = 0.0;
            bool all_zero = true;
            bool all_one  = true;
            for (int32_t dy = 0; dy < sc; dy++) {
                const float *row = px_mask + (size_t)(ly * sc + dy) * (size_t)geom->aligned_w +
                                   (size_t)(lx * sc);
                for (int32_t dx = 0; dx < sc; dx++) {
                    float pv = row[dx];
                    if (pv != 0.0f) all_zero = false;
                    if (pv != 1.0f) all_one  = false;
                    acc += (double)pv;
                }
            }
            float lv;
            if (all_zero) lv = 0.0f;
            else if (all_one) lv = 1.0f;
            else {
                lv = (float)(acc * inv_area);
                if (lv < 0.0f) lv = 0.0f;
                if (lv > 1.0f) lv = 1.0f;
            }
            if (binarize_thresh > 0.0f) {
                lv = (lv >= binarize_thresh) ? 1.0f : 0.0f;
            }
            lat_mask[(size_t)ly * (size_t)geom->lat_w + (size_t)lx] = lv;
        }
    }

    TriPiImageEditError crc = tripi_image_mask_classify(lat_mask, geom->lat_w, geom->lat_h,
                                                        &out_mask->stats);
    if (crc != TRIPI_IMGEDIT_OK) {
        free(px_mask); free(lat_mask);
        ie_set_err(err_buf, err_cap, "latent mask validation failed");
        return crc;
    }

    out_mask->pixel_mask  = px_mask;
    out_mask->latent_mask = lat_mask;
    out_mask->aligned_w   = geom->aligned_w;
    out_mask->aligned_h   = geom->aligned_h;
    out_mask->lat_w       = geom->lat_w;
    out_mask->lat_h       = geom->lat_h;
    return TRIPI_IMGEDIT_OK;
}

TriPiImageEditError tripi_image_mask_uniform(int32_t aligned_w,
                                             int32_t aligned_h,
                                             int32_t lat_w,
                                             int32_t lat_h,
                                             float value,
                                             TriPiImageMask *out_mask,
                                             char *err_buf, size_t err_cap) {
    if (!out_mask || aligned_w <= 0 || aligned_h <= 0 || lat_w <= 0 || lat_h <= 0 ||
        !isfinite(value) || value < 0.0f || value > 1.0f) {
        ie_set_err(err_buf, err_cap, "invalid uniform mask arguments");
        return TRIPI_IMGEDIT_ERR_INVALID_ARG;
    }
    memset(out_mask, 0, sizeof(*out_mask));
    size_t al_px  = (size_t)aligned_w * (size_t)aligned_h;
    size_t lat_px = (size_t)lat_w * (size_t)lat_h;
    float *px_mask  = (float *)malloc(al_px * sizeof(float));
    float *lat_mask = (float *)malloc(lat_px * sizeof(float));
    if (!px_mask || !lat_mask) {
        free(px_mask); free(lat_mask);
        ie_set_err(err_buf, err_cap, "OOM allocating uniform mask");
        return TRIPI_IMGEDIT_ERR_OOM;
    }
    for (size_t i = 0; i < al_px; i++) px_mask[i] = value;
    for (size_t i = 0; i < lat_px; i++) lat_mask[i] = value;

    (void)tripi_image_mask_classify(lat_mask, lat_w, lat_h, &out_mask->stats);
    out_mask->pixel_mask  = px_mask;
    out_mask->latent_mask = lat_mask;
    out_mask->aligned_w   = aligned_w;
    out_mask->aligned_h   = aligned_h;
    out_mask->lat_w       = lat_w;
    out_mask->lat_h       = lat_h;
    return TRIPI_IMGEDIT_OK;
}

void tripi_image_mask_free(TriPiImageMask *mask) {
    if (!mask) return;
    free(mask->pixel_mask);
    free(mask->latent_mask);
    memset(mask, 0, sizeof(*mask));
}

/* ============================================================================
 * Deterministic Seeded Noise (SplitMix64 + Box-Muller), Latent Scaling & Math
 * ============================================================================ */

void tripi_image_seed_init(TriPiImageEditSeed *rng, uint64_t seed) {
    if (!rng) return;
    rng->seed  = seed;
    rng->state = seed;
}

uint64_t tripi_image_seed_next_u64(TriPiImageEditSeed *rng) {
    if (!rng) return 0u;
    uint64_t z = (rng->state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

uint64_t tripi_image_seed_derive_variant(uint64_t base_seed, uint32_t variant_index) {
    if (variant_index == 0u) return base_seed;
    TriPiImageEditSeed mix;
    tripi_image_seed_init(&mix, base_seed ^ ((uint64_t)variant_index * 0x9E3779B97F4A7C15ULL));
    return tripi_image_seed_next_u64(&mix);
}

void tripi_image_seed_fill_randn(TriPiImageEditSeed *rng, float *out, size_t n) {
    if (!rng || !out || n == 0u) return;
    size_t i = 0u;
    while (i < n) {
        /* Exact match with tripi_anima_randn() in csrc/tripi_anima_dit.c */
        double u1 = ((double)(tripi_image_seed_next_u64(rng) >> 11) + 0.5) *
                    (1.0 / 9007199254740992.0);
        double u2 = ((double)(tripi_image_seed_next_u64(rng) >> 11) + 0.5) *
                    (1.0 / 9007199254740992.0);
        double r = sqrt(-2.0 * log(u1));
        double theta = 6.28318530717958647692 * u2;
        out[i++] = (float)(r * cos(theta));
        if (i < n) out[i++] = (float)(r * sin(theta));
    }
}

void tripi_image_latent_norm_wan21(TriPiImageLatentNorm *norm) {
    if (!norm) return;
    static const float k_mean[16] = {
        -0.7571f, -0.7089f, -0.9113f,  0.1075f,
        -0.1745f,  0.9653f, -0.1517f,  1.5508f,
         0.4134f, -0.0715f,  0.5517f, -0.3632f,
        -0.1922f, -0.9497f,  0.2503f, -0.2921f
    };
    static const float k_std[16] = {
        2.8184f, 1.4541f, 2.3275f, 2.6558f,
        1.2196f, 1.7708f, 2.6052f, 2.0743f,
        3.2687f, 2.1526f, 2.8652f, 1.5579f,
        1.6382f, 1.1253f, 2.8251f, 1.9160f
    };
    memset(norm, 0, sizeof(*norm));
    norm->channels = 16;
    memcpy(norm->mean, k_mean, sizeof(k_mean));
    memcpy(norm->std,  k_std,  sizeof(k_std));
}

void tripi_image_latent_norm_identity(TriPiImageLatentNorm *norm, int32_t channels) {
    if (!norm) return;
    memset(norm, 0, sizeof(*norm));
    if (channels < 0) channels = 0;
    if (channels > TRIPI_IMGEDIT_MAX_LATENT_CHANNELS) channels = TRIPI_IMGEDIT_MAX_LATENT_CHANNELS;
    norm->channels = channels;
    for (int32_t c = 0; c < channels; c++) {
        norm->mean[c] = 0.0f;
        norm->std[c]  = 1.0f;
    }
}

TriPiImageEditError tripi_image_latent_normalize(const float *z_raw,
                                                 float *z_norm,
                                                 int32_t channels,
                                                 int32_t lat_h,
                                                 int32_t lat_w,
                                                 const TriPiImageLatentNorm *norm) {
    if (!z_raw || !z_norm || !norm || channels <= 0 || lat_h <= 0 || lat_w <= 0 ||
        channels != norm->channels || channels > TRIPI_IMGEDIT_MAX_LATENT_CHANNELS) {
        return TRIPI_IMGEDIT_ERR_INVALID_ARG;
    }
    size_t lhw = (size_t)lat_h * (size_t)lat_w;
    for (int32_t c = 0; c < channels; c++) {
        float m = norm->mean[c];
        float s = norm->std[c];
        if (!isfinite(m) || !isfinite(s) || s <= 0.0f) return TRIPI_IMGEDIT_ERR_INVALID_ARG;
        float inv_s = 1.0f / s;
        const float *src = z_raw  + (size_t)c * lhw;
        float       *dst = z_norm + (size_t)c * lhw;
        for (size_t i = 0; i < lhw; i++) {
            dst[i] = (src[i] - m) * inv_s;
        }
    }
    return TRIPI_IMGEDIT_OK;
}

TriPiImageEditError tripi_image_latent_denormalize(const float *z_norm,
                                                   float *z_raw,
                                                   int32_t channels,
                                                   int32_t lat_h,
                                                   int32_t lat_w,
                                                   const TriPiImageLatentNorm *norm) {
    if (!z_norm || !z_raw || !norm || channels <= 0 || lat_h <= 0 || lat_w <= 0 ||
        channels != norm->channels || channels > TRIPI_IMGEDIT_MAX_LATENT_CHANNELS) {
        return TRIPI_IMGEDIT_ERR_INVALID_ARG;
    }
    size_t lhw = (size_t)lat_h * (size_t)lat_w;
    for (int32_t c = 0; c < channels; c++) {
        float m = norm->mean[c];
        float s = norm->std[c];
        if (!isfinite(m) || !isfinite(s) || s <= 0.0f) return TRIPI_IMGEDIT_ERR_INVALID_ARG;
        const float *src = z_norm + (size_t)c * lhw;
        float       *dst = z_raw  + (size_t)c * lhw;
        for (size_t i = 0; i < lhw; i++) {
            dst[i] = src[i] * s + m;
        }
    }
    return TRIPI_IMGEDIT_OK;
}

TriPiImageEditError tripi_image_schedule_build(TriPiImageScheduleKind kind,
                                               int32_t total_steps,
                                               float strength,
                                               float shift,
                                               TriPiImageSchedule *out_sched,
                                               char *err_buf, size_t err_cap) {
    if (!out_sched) return TRIPI_IMGEDIT_ERR_INVALID_ARG;
    memset(out_sched, 0, sizeof(*out_sched));

    if (total_steps < 1 || total_steps > TRIPI_IMGEDIT_MAX_STEPS) {
        ie_set_err(err_buf, err_cap, "steps %d outside valid range [1, %d]",
                   total_steps, TRIPI_IMGEDIT_MAX_STEPS);
        return TRIPI_IMGEDIT_ERR_INVALID_ARG;
    }
    if (!isfinite(strength) || strength <= 0.0f || strength > 1.0f) {
        ie_set_err(err_buf, err_cap, "strength must be finite and in (0, 1]");
        return TRIPI_IMGEDIT_ERR_INVALID_ARG;
    }
    if (kind == TRIPI_IMG_SCHEDULE_RECTIFIED_FLOW) {
        if (!isfinite(shift) || shift <= 0.0f) {
            ie_set_err(err_buf, err_cap, "FlowMatch shift must be finite and > 0");
            return TRIPI_IMGEDIT_ERR_INVALID_ARG;
        }
        /* Exact match to tripi_anima_flow_sigmas() */
        const double t_max = 1000.0;
        const double s_min_init = 1.0 / 1000.0;
        const double sigma_min = (double)shift * s_min_init /
                                 (1.0 + ((double)shift - 1.0) * s_min_init);
        const double t_min = sigma_min * t_max;
        for (int32_t i = 0; i < total_steps; i++) {
            double frac = (total_steps > 1) ? ((double)i / (double)(total_steps - 1)) : 0.0;
            double t = t_max + frac * (t_min - t_max);
            double s = t / t_max;
            s = (double)shift * s / (1.0 + ((double)shift - 1.0) * s);
            out_sched->sigmas[i] = (float)s;
            out_sched->alpha_bars[i] = (float)((1.0 - s) * (1.0 - s));
        }
        out_sched->sigmas[total_steps]     = 0.0f;
        out_sched->alpha_bars[total_steps] = 1.0f;
    } else if (kind == TRIPI_IMG_SCHEDULE_DDIM) {
        /* Standard 1000-step scaled-linear VP-DDIM beta schedule */
        const int T = 1000;
        const double b0 = sqrt(0.00085);
        const double b1 = sqrt(0.012);
        double ab_tbl[1000];
        double prod = 1.0;
        for (int t = 0; t < T; t++) {
            double sb = b0 + ((double)t / (double)(T - 1)) * (b1 - b0);
            double beta = sb * sb;
            prod *= (1.0 - beta);
            ab_tbl[t] = prod;
        }
        for (int32_t i = 0; i < total_steps; i++) {
            int ti = (total_steps > 1)
                     ? (int)llround((double)(T - 1) * (double)(total_steps - 1 - i) /
                                    (double)(total_steps - 1))
                     : 0;
            if (ti < 0) ti = 0;
            if (ti >= T) ti = T - 1;
            double ab = ab_tbl[ti];
            out_sched->alpha_bars[i] = (float)ab;
            out_sched->sigmas[i]     = (float)sqrt(1.0 - ab);
        }
        out_sched->alpha_bars[total_steps] = 1.0f;
        out_sched->sigmas[total_steps]     = 0.0f;
    } else {
        ie_set_err(err_buf, err_cap, "unsupported noise schedule kind %d", (int)kind);
        return TRIPI_IMGEDIT_ERR_INVALID_ARG;
    }

    int32_t active = (strength >= 1.0f)
                     ? total_steps
                     : (int32_t)floor((double)total_steps * (double)strength);
    if (active < 1) active = 1;
    if (active > total_steps) active = total_steps;

    out_sched->kind         = kind;
    out_sched->total_steps  = total_steps;
    out_sched->active_steps = active;
    out_sched->start_index  = total_steps - active;
    out_sched->strength     = strength;
    out_sched->shift        = shift;
    return TRIPI_IMGEDIT_OK;
}

TriPiImageEditError tripi_image_latent_forward_noise(const TriPiImageSchedule *sched,
                                                     int32_t step_idx,
                                                     const float *z_orig,
                                                     const float *eps,
                                                     size_t n_elems,
                                                     float *z_orig_t_out) {
    if (!sched || !z_orig || !eps || !z_orig_t_out || n_elems == 0u ||
        step_idx < 0 || step_idx > sched->total_steps) {
        return TRIPI_IMGEDIT_ERR_INVALID_ARG;
    }

    if (sched->kind == TRIPI_IMG_SCHEDULE_RECTIFIED_FLOW) {
        float sigma = sched->sigmas[step_idx];
        if (sigma <= 0.0f) {
            memcpy(z_orig_t_out, z_orig, n_elems * sizeof(float));
        } else if (sigma >= 1.0f) {
            memcpy(z_orig_t_out, eps, n_elems * sizeof(float));
        } else {
            float one_minus = 1.0f - sigma;
            for (size_t i = 0; i < n_elems; i++) {
                z_orig_t_out[i] = one_minus * z_orig[i] + sigma * eps[i];
            }
        }
    } else if (sched->kind == TRIPI_IMG_SCHEDULE_DDIM) {
        float ab = sched->alpha_bars[step_idx];
        if (ab >= 1.0f) {
            memcpy(z_orig_t_out, z_orig, n_elems * sizeof(float));
        } else if (ab <= 0.0f) {
            memcpy(z_orig_t_out, eps, n_elems * sizeof(float));
        } else {
            float s_ab = sqrtf(ab);
            float s_1m = sqrtf(1.0f - ab);
            for (size_t i = 0; i < n_elems; i++) {
                z_orig_t_out[i] = s_ab * z_orig[i] + s_1m * eps[i];
            }
        }
    } else {
        return TRIPI_IMGEDIT_ERR_INVALID_ARG;
    }
    return TRIPI_IMGEDIT_OK;
}

TriPiImageEditError tripi_image_latent_blend(const float *z_orig_t,
                                             const float *z_pred_t,
                                             const float *latent_mask_hxw,
                                             int32_t channels,
                                             int32_t lat_h,
                                             int32_t lat_w,
                                             float *z_out) {
    if (!z_orig_t || !z_pred_t || !latent_mask_hxw || !z_out ||
        channels <= 0 || lat_h <= 0 || lat_w <= 0) {
        return TRIPI_IMGEDIT_ERR_INVALID_ARG;
    }
    size_t hw = (size_t)lat_h * (size_t)lat_w;
    for (size_t i = 0; i < hw; i++) {
        float m = latent_mask_hxw[i];
        if (!isfinite(m) || m < 0.0f || m > 1.0f) {
            return TRIPI_IMGEDIT_ERR_MASK_MISMATCH;
        }
    }
    for (int32_t c = 0; c < channels; c++) {
        size_t base = (size_t)c * hw;
        for (size_t i = 0; i < hw; i++) {
            float m = latent_mask_hxw[i];
            if (m <= 0.0f) {
                z_out[base + i] = z_orig_t[base + i];
            } else if (m >= 1.0f) {
                z_out[base + i] = z_pred_t[base + i];
            } else {
                z_out[base + i] = (1.0f - m) * z_orig_t[base + i] + m * z_pred_t[base + i];
            }
        }
    }
    return TRIPI_IMGEDIT_OK;
}

TriPiImageEditError tripi_image_schedule_step(const TriPiImageSchedule *sched,
                                              int32_t step_idx,
                                              const float *z_curr,
                                              const float *model_pred,
                                              size_t n_elems,
                                              float *z_pred_next_out) {
    if (!sched || !z_curr || !model_pred || !z_pred_next_out || n_elems == 0u ||
        step_idx < 0 || step_idx >= sched->total_steps) {
        return TRIPI_IMGEDIT_ERR_INVALID_ARG;
    }

    if (sched->kind == TRIPI_IMG_SCHEDULE_RECTIFIED_FLOW) {
        float dt = sched->sigmas[step_idx + 1] - sched->sigmas[step_idx];
        for (size_t i = 0; i < n_elems; i++) {
            z_pred_next_out[i] = z_curr[i] + dt * model_pred[i];
        }
    } else if (sched->kind == TRIPI_IMG_SCHEDULE_DDIM) {
        float ab      = sched->alpha_bars[step_idx];
        float ab_next = sched->alpha_bars[step_idx + 1];
        if (ab <= 1e-12f) return TRIPI_IMGEDIT_ERR_INVALID_ARG;
        float s_ab      = sqrtf(ab);
        float s_1m      = sqrtf(1.0f - ab);
        float s_ab_next = sqrtf(ab_next);
        float s_1m_next = (ab_next >= 1.0f) ? 0.0f : sqrtf(1.0f - ab_next);
        float inv_s_ab  = 1.0f / s_ab;
        for (size_t i = 0; i < n_elems; i++) {
            float x0 = (z_curr[i] - s_1m * model_pred[i]) * inv_s_ab;
            z_pred_next_out[i] = s_ab_next * x0 + s_1m_next * model_pred[i];
        }
    } else {
        return TRIPI_IMGEDIT_ERR_INVALID_ARG;
    }
    return TRIPI_IMGEDIT_OK;
}

/* ============================================================================
 * Bounded Streaming multipart/form-data Parser (RFC 2046 / RFC 7578)
 * ============================================================================ */

void tripi_multipart_limits_default(TriPiMultipartLimits *limits) {
    if (!limits) return;
    memset(limits, 0, sizeof(*limits));
    limits->max_parts          = TRIPI_MP_DEFAULT_MAX_PARTS;
    limits->max_total_bytes    = TRIPI_MP_DEFAULT_MAX_TOTAL_BYTES;
    limits->max_part_bytes     = TRIPI_MP_DEFAULT_MAX_PART_BYTES;
    limits->max_header_bytes   = TRIPI_MP_DEFAULT_MAX_HEADER_BYTES;
    limits->max_preamble_bytes = TRIPI_MP_DEFAULT_MAX_PREAMBLE_BYTES;
    limits->max_epilogue_bytes = TRIPI_MP_DEFAULT_MAX_EPILOGUE_BYTES;
}

static void ie_resolve_mp_limits(const TriPiMultipartLimits *in, TriPiMultipartLimits *out) {
    tripi_multipart_limits_default(out);
    if (!in) return;
    if (in->max_parts > 0u) {
        out->max_parts = (in->max_parts <= TRIPI_MP_HARD_MAX_PARTS)
                         ? in->max_parts : TRIPI_MP_HARD_MAX_PARTS;
    }
    if (in->max_total_bytes > 0u)    out->max_total_bytes    = in->max_total_bytes;
    if (in->max_part_bytes > 0u)     out->max_part_bytes     = in->max_part_bytes;
    if (in->max_header_bytes > 0u)   out->max_header_bytes   = in->max_header_bytes;
    if (in->max_preamble_bytes > 0u) out->max_preamble_bytes = in->max_preamble_bytes;
    if (in->max_epilogue_bytes > 0u) out->max_epilogue_bytes = in->max_epilogue_bytes;
}

static bool ie_boundary_char_ok(unsigned char c) {
    /* RFC 2046 bcharsnospace + space (space allowed inside, not trailing) */
    if ((c >= '0' && c <= '9') || (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z')) return true;
    switch (c) {
        case '\'': case '(': case ')': case '+': case '_': case ',':
        case '-':  case '.': case '/': case ':': case '=': case '?':
        case ' ':
            return true;
        default:
            return false;
    }
}

TriPiImageEditError tripi_multipart_extract_boundary(const char *content_type,
                                                     char *out_boundary,
                                                     size_t out_cap,
                                                     char *err_buf, size_t err_cap) {
    if (!content_type || !out_boundary || out_cap < 2u) {
        ie_set_err(err_buf, err_cap, "missing Content-Type header");
        return TRIPI_IMGEDIT_ERR_MULTIPART_SYNTAX;
    }
    out_boundary[0] = '\0';

    const char *p = content_type;
    while (*p == ' ' || *p == '\t') p++;
    const char *semi = strchr(p, ';');
    const char *m_end = semi ? semi : (p + strlen(p));
    while (m_end > p && (m_end[-1] == ' ' || m_end[-1] == '\t')) m_end--;
    if (!ie_ascii_ieq_n(p, (size_t)(m_end - p), "multipart/form-data")) {
        ie_set_err(err_buf, err_cap, "Content-Type is not multipart/form-data");
        return TRIPI_IMGEDIT_ERR_UNSUPPORTED_MEDIA;
    }
    if (!semi) {
        ie_set_err(err_buf, err_cap, "multipart Content-Type missing boundary parameter");
        return TRIPI_IMGEDIT_ERR_MULTIPART_SYNTAX;
    }

    bool found = false;
    p = semi + 1;
    while (*p) {
        while (*p == ' ' || *p == '\t' || *p == ';') p++;
        if (!*p) break;
        const char *kstart = p;
        while (*p && *p != '=' && *p != ';') p++;
        const char *kend = p;
        while (kend > kstart && (kend[-1] == ' ' || kend[-1] == '\t')) kend--;
        if (*p != '=') {
            ie_set_err(err_buf, err_cap, "malformed Content-Type parameter");
            return TRIPI_IMGEDIT_ERR_MULTIPART_SYNTAX;
        }
        p++; /* skip '=' */
        while (*p == ' ' || *p == '\t') p++;

        char val[TRIPI_MP_MAX_BOUNDARY_LEN + 8u];
        size_t vlen = 0u;
        bool quoted = false;
        if (*p == '"') {
            quoted = true;
            p++;
            while (*p && *p != '"') {
                if ((unsigned char)*p < 0x20u || (unsigned char)*p == 0x7Fu) {
                    ie_set_err(err_buf, err_cap, "control character in multipart boundary");
                    return TRIPI_IMGEDIT_ERR_MULTIPART_SYNTAX;
                }
                if (vlen + 1u >= sizeof(val)) {
                    ie_set_err(err_buf, err_cap, "multipart boundary exceeds RFC 2046 limit (70)");
                    return TRIPI_IMGEDIT_ERR_MULTIPART_SYNTAX;
                }
                val[vlen++] = *p++;
            }
            if (*p != '"') {
                ie_set_err(err_buf, err_cap, "unterminated quoted multipart boundary");
                return TRIPI_IMGEDIT_ERR_MULTIPART_SYNTAX;
            }
            p++;
            while (*p == ' ' || *p == '\t') p++;
            if (*p && *p != ';') {
                ie_set_err(err_buf, err_cap, "trailing characters after quoted parameter");
                return TRIPI_IMGEDIT_ERR_MULTIPART_SYNTAX;
            }
        } else {
            const char *vstart = p;
            while (*p && *p != ';') p++;
            const char *vend = p;
            while (vend > vstart && (vend[-1] == ' ' || vend[-1] == '\t')) vend--;
            vlen = (size_t)(vend - vstart);
            if (vlen >= sizeof(val)) {
                ie_set_err(err_buf, err_cap, "multipart boundary exceeds RFC 2046 limit (70)");
                return TRIPI_IMGEDIT_ERR_MULTIPART_SYNTAX;
            }
            memcpy(val, vstart, vlen);
        }
        val[vlen] = '\0';

        if (ie_ascii_ieq_n(kstart, (size_t)(kend - kstart), "boundary")) {
            if (found) {
                ie_set_err(err_buf, err_cap, "duplicate boundary parameter in Content-Type");
                return TRIPI_IMGEDIT_ERR_MULTIPART_SYNTAX;
            }
            if (vlen == 0u || vlen > TRIPI_MP_MAX_BOUNDARY_LEN || vlen + 1u > out_cap) {
                ie_set_err(err_buf, err_cap, "invalid multipart boundary length (%zu)", vlen);
                return TRIPI_IMGEDIT_ERR_MULTIPART_SYNTAX;
            }
            if (val[vlen - 1u] == ' ') {
                ie_set_err(err_buf, err_cap, "multipart boundary must not end with space");
                return TRIPI_IMGEDIT_ERR_MULTIPART_SYNTAX;
            }
            for (size_t i = 0; i < vlen; i++) {
                if (!ie_boundary_char_ok((unsigned char)val[i]) || (!quoted && val[i] == ' ')) {
                    ie_set_err(err_buf, err_cap, "invalid character in multipart boundary");
                    return TRIPI_IMGEDIT_ERR_MULTIPART_SYNTAX;
                }
            }
            memcpy(out_boundary, val, vlen + 1u);
            found = true;
        }
    }

    if (!found) {
        ie_set_err(err_buf, err_cap, "multipart Content-Type missing boundary parameter");
        return TRIPI_IMGEDIT_ERR_MULTIPART_SYNTAX;
    }
    return TRIPI_IMGEDIT_OK;
}

bool tripi_multipart_filename_valid(const char *filename) {
    if (!filename || !filename[0]) return false;
    size_t len = strlen(filename);
    if (len > TRIPI_MP_MAX_FILENAME_LEN) return false;
    if (strcmp(filename, ".") == 0 || strcmp(filename, "..") == 0) return false;
    for (size_t i = 0; i < len; i++) {
        unsigned char c = (unsigned char)filename[i];
        if (c < 0x20u || c == 0x7Fu || c == '/' || c == '\\') return false;
    }
    if (strstr(filename, "..") != NULL) return false;
    return true;
}

bool tripi_multipart_image_mime_allowed(const char *content_type,
                                        char *out_norm, size_t out_cap) {
    if (out_norm && out_cap > 0u) out_norm[0] = '\0';
    if (!content_type || !content_type[0]) return false;
    const char *p = content_type;
    while (*p == ' ' || *p == '\t') p++;
    const char *end = p;
    while (*end && *end != ';' && *end != ' ' && *end != '\t') end++;
    size_t mlen = (size_t)(end - p);
    if (mlen == 0u || mlen > TRIPI_MP_MAX_CONTENT_TYPE_LEN) return false;

    /* Explicitly allowlist safe raster PNG (and reject HTML/SVG/JS/script/etc.) */
    const char *canon = NULL;
    if (ie_ascii_ieq_n(p, mlen, "image/png")) {
        canon = "image/png";
    } else {
        return false;
    }
    if (out_norm && out_cap > 0u) {
        if (strlen(canon) + 1u > out_cap) return false;
        (void)snprintf(out_norm, out_cap, "%s", canon);
    }
    return true;
}

typedef enum {
    MP_ST_PREAMBLE = 0,
    MP_ST_HEADERS  = 1,
    MP_ST_BODY     = 2,
    MP_ST_EPILOGUE = 3,
    MP_ST_ERROR    = 4
} IeMpState;

#define TRIPI_MP_MAX_BOUNDARY_LWSP 128u

struct TriPiMultipartParser {
    TriPiMultipartLimits    limits;
    TriPiMultipartCallbacks cbs;
    char                    boundary[TRIPI_MP_MAX_BOUNDARY_LEN + 1u];
    size_t                  blen;
    /* Delimiter "\r\n--" + boundary (length = blen + 4) */
    char                    delim[TRIPI_MP_MAX_BOUNDARY_LEN + 5u];
    size_t                  dlen;
    IeMpState               state;
    TriPiImageEditError     err;

    uint64_t                total_wire_bytes;
    uint32_t                part_count;
    uint64_t                cur_part_bytes;
    TriPiMultipartPartMeta  cur_meta;

    /* Bounded preamble/header accumulation buffers (fixed ceilings) */
    uint8_t                *scratch;
    size_t                  scratch_len;
    size_t                  scratch_cap;

    /* Fixed O(1) sliding tail holdback buffer for body boundary + RFC 2046 LWSP detection */
    uint8_t                 tail[TRIPI_MP_MAX_BOUNDARY_LEN + TRIPI_MP_MAX_BOUNDARY_LWSP + 16u];
    size_t                  tail_len;

    uint64_t                epilogue_bytes;
    bool                    saw_close_boundary;
};

static bool ie_mp_parse_cd_param(const char *val, const char *param_name,
                                 char *out, size_t out_cap, bool *out_found) {
    *out_found = false;
    out[0] = '\0';
    const char *p = val;
    while (*p == ' ' || *p == '\t') p++;
    /* Require leading "form-data" */
    const char *semi = strchr(p, ';');
    const char *head_end = semi ? semi : (p + strlen(p));
    while (head_end > p && (head_end[-1] == ' ' || head_end[-1] == '\t')) head_end--;
    if (!ie_ascii_ieq_n(p, (size_t)(head_end - p), "form-data")) return false;
    if (!semi) return true;

    p = semi + 1;
    while (*p) {
        while (*p == ' ' || *p == '\t' || *p == ';') p++;
        if (!*p) break;
        const char *ks = p;
        while (*p && *p != '=' && *p != ';') p++;
        const char *ke = p;
        while (ke > ks && (ke[-1] == ' ' || ke[-1] == '\t')) ke--;
        if (*p != '=') return false;
        p++;
        while (*p == ' ' || *p == '\t') p++;

        char tmp[TRIPI_MP_MAX_FILENAME_LEN + 2u];
        size_t tlen = 0u;
        if (*p == '"') {
            p++;
            while (*p && *p != '"') {
                if (*p == '\\' && p[1] != '\0') {
                    p++;
                }
                if ((unsigned char)*p < 0x20u || (unsigned char)*p == 0x7Fu) return false;
                if (tlen + 1u >= sizeof(tmp)) return false;
                tmp[tlen++] = *p++;
            }
            if (*p != '"') return false;
            p++;
            while (*p == ' ' || *p == '\t') p++;
            if (*p && *p != ';') return false;
        } else {
            const char *vs = p;
            while (*p && *p != ';') p++;
            const char *ve = p;
            while (ve > vs && (ve[-1] == ' ' || ve[-1] == '\t')) ve--;
            tlen = (size_t)(ve - vs);
            if (tlen >= sizeof(tmp)) return false;
            for (size_t i = 0; i < tlen; i++) {
                if ((unsigned char)vs[i] < 0x20u || (unsigned char)vs[i] == 0x7Fu) return false;
            }
            memcpy(tmp, vs, tlen);
        }
        tmp[tlen] = '\0';

        if (ie_ascii_ieq_n(ks, (size_t)(ke - ks), param_name)) {
            if (*out_found) return false; /* Duplicate param */
            if (tlen + 1u > out_cap) return false;
            memcpy(out, tmp, tlen + 1u);
            *out_found = true;
        }
    }
    return true;
}

static TriPiImageEditError ie_mp_parse_headers(TriPiMultipartParser *p,
                                               const uint8_t *hdr, size_t hlen,
                                               char *err_buf, size_t err_cap) {
    /* Reject embedded NUL bytes inside part headers */
    if (memchr(hdr, '\0', hlen) != NULL) {
        ie_set_err(err_buf, err_cap, "embedded NUL in multipart part headers");
        return TRIPI_IMGEDIT_ERR_MULTIPART_SYNTAX;
    }

    if (p->part_count >= p->limits.max_parts) {
        ie_set_err(err_buf, err_cap, "multipart part count exceeds max_parts (%u)",
                   p->limits.max_parts);
        return TRIPI_IMGEDIT_ERR_MULTIPART_LIMIT;
    }

    TriPiMultipartPartMeta meta;
    memset(&meta, 0, sizeof(meta));
    meta.part_index = p->part_count;

    bool saw_cd = false;
    bool saw_ct = false;

    size_t pos = 0u;
    while (pos < hlen) {
        size_t line_end = pos;
        while (line_end + 1u < hlen && !(hdr[line_end] == '\r' && hdr[line_end + 1u] == '\n')) {
            line_end++;
        }
        if (line_end + 1u >= hlen || hdr[line_end] != '\r' || hdr[line_end + 1u] != '\n') {
            ie_set_err(err_buf, err_cap, "malformed multipart part header line ending");
            return TRIPI_IMGEDIT_ERR_MULTIPART_SYNTAX;
        }
        size_t line_len = line_end - pos;
        if (line_len == 0u) {
            pos = line_end + 2u;
            break;
        }

        const char *line = (const char *)(hdr + pos);
        const char *colon = (const char *)memchr(line, ':', line_len);
        if (!colon || colon == line) {
            ie_set_err(err_buf, err_cap, "malformed multipart header (missing colon)");
            return TRIPI_IMGEDIT_ERR_MULTIPART_SYNTAX;
        }
        size_t klen = (size_t)(colon - line);
        const char *vs = colon + 1;
        const char *ve = line + line_len;
        while (vs < ve && (*vs == ' ' || *vs == '\t')) vs++;
        while (ve > vs && (ve[-1] == ' ' || ve[-1] == '\t')) ve--;
        size_t vlen = (size_t)(ve - vs);

        if (ie_ascii_ieq_n(line, klen, "Content-Disposition")) {
            if (saw_cd) {
                ie_set_err(err_buf, err_cap, "duplicate Content-Disposition header in part");
                return TRIPI_IMGEDIT_ERR_MULTIPART_SYNTAX;
            }
            char vbuf[1024];
            if (vlen == 0u || vlen >= sizeof(vbuf)) {
                ie_set_err(err_buf, err_cap, "invalid Content-Disposition length");
                return TRIPI_IMGEDIT_ERR_MULTIPART_SYNTAX;
            }
            memcpy(vbuf, vs, vlen);
            vbuf[vlen] = '\0';

            bool found_name = false, found_fn = false;
            if (!ie_mp_parse_cd_param(vbuf, "name", meta.name, sizeof(meta.name), &found_name) ||
                !found_name || !meta.name[0]) {
                ie_set_err(err_buf, err_cap, "invalid or missing name in Content-Disposition");
                return TRIPI_IMGEDIT_ERR_MULTIPART_SYNTAX;
            }
            if (!ie_mp_parse_cd_param(vbuf, "filename", meta.filename, sizeof(meta.filename), &found_fn)) {
                ie_set_err(err_buf, err_cap, "malformed filename in Content-Disposition");
                return TRIPI_IMGEDIT_ERR_MULTIPART_SYNTAX;
            }
            if (found_fn) {
                if (!tripi_multipart_filename_valid(meta.filename)) {
                    ie_set_err(err_buf, err_cap, "unsafe or invalid filename in multipart part");
                    return TRIPI_IMGEDIT_ERR_UNSUPPORTED_MEDIA;
                }
                meta.has_filename = true;
            }
            saw_cd = true;
        } else if (ie_ascii_ieq_n(line, klen, "Content-Type")) {
            if (saw_ct) {
                ie_set_err(err_buf, err_cap, "duplicate Content-Type header in part");
                return TRIPI_IMGEDIT_ERR_MULTIPART_SYNTAX;
            }
            if (vlen == 0u || vlen > TRIPI_MP_MAX_CONTENT_TYPE_LEN) {
                ie_set_err(err_buf, err_cap, "invalid part Content-Type length");
                return TRIPI_IMGEDIT_ERR_MULTIPART_SYNTAX;
            }
            for (size_t ci = 0u; ci < vlen; ci++) {
                unsigned char c = (unsigned char)vs[ci];
                if (c < 0x20u || c == 0x7Fu) {
                    ie_set_err(err_buf, err_cap, "control character in part Content-Type");
                    return TRIPI_IMGEDIT_ERR_MULTIPART_SYNTAX;
                }
            }
            memcpy(meta.content_type, vs, vlen);
            meta.content_type[vlen] = '\0';
            meta.has_content_type = true;
            saw_ct = true;
        }
        pos = line_end + 2u;
    }

    if (!saw_cd) {
        ie_set_err(err_buf, err_cap, "multipart part missing Content-Disposition");
        return TRIPI_IMGEDIT_ERR_MULTIPART_SYNTAX;
    }

    p->cur_meta       = meta;
    p->part_count++;
    p->cur_part_bytes = 0u;
    p->tail_len       = 0u;

    if (p->cbs.on_part_begin) {
        TriPiImageEditError cb_rc = p->cbs.on_part_begin(&p->cur_meta, p->cbs.user, err_buf, err_cap);
        if (cb_rc != TRIPI_IMGEDIT_OK) return cb_rc;
    }
    return TRIPI_IMGEDIT_OK;
}

static TriPiImageEditError ie_mp_emit_body(TriPiMultipartParser *p,
                                           const uint8_t *data, size_t len,
                                           char *err_buf, size_t err_cap) {
    if (len == 0u) return TRIPI_IMGEDIT_OK;
    if ((uint64_t)len > p->limits.max_part_bytes - p->cur_part_bytes) {
        ie_set_err(err_buf, err_cap, "multipart part '%s' exceeds max_part_bytes (%" PRIu64 ")",
                   p->cur_meta.name, p->limits.max_part_bytes);
        return TRIPI_IMGEDIT_ERR_MULTIPART_LIMIT;
    }
    p->cur_part_bytes += (uint64_t)len;
    if (p->cbs.on_part_data) {
        return p->cbs.on_part_data(&p->cur_meta, data, len, p->cbs.user, err_buf, err_cap);
    }
    return TRIPI_IMGEDIT_OK;
}

TriPiMultipartParser *tripi_multipart_init(const char *content_type,
                                           const TriPiMultipartLimits *limits_in,
                                           const TriPiMultipartCallbacks *cbs,
                                           TriPiImageEditError *out_err,
                                           char *err_buf, size_t err_cap) {
    if (out_err) *out_err = TRIPI_IMGEDIT_OK;
    char boundary[TRIPI_MP_MAX_BOUNDARY_LEN + 1u];
    TriPiImageEditError rc = tripi_multipart_extract_boundary(content_type, boundary,
                                                              sizeof(boundary), err_buf, err_cap);
    if (rc != TRIPI_IMGEDIT_OK) {
        if (out_err) *out_err = rc;
        return NULL;
    }

    TriPiMultipartParser *p = (TriPiMultipartParser *)calloc(1, sizeof(*p));
    if (!p) {
        if (out_err) *out_err = TRIPI_IMGEDIT_ERR_OOM;
        ie_set_err(err_buf, err_cap, "OOM allocating multipart parser");
        return NULL;
    }

    ie_resolve_mp_limits(limits_in, &p->limits);
    if (cbs) p->cbs = *cbs;

    p->blen = strlen(boundary);
    memcpy(p->boundary, boundary, p->blen + 1u);
    p->delim[0] = '\r';
    p->delim[1] = '\n';
    p->delim[2] = '-';
    p->delim[3] = '-';
    memcpy(p->delim + 4u, boundary, p->blen + 1u);
    p->dlen = p->blen + 4u;

    size_t max_sc = p->limits.max_header_bytes;
    if (p->limits.max_preamble_bytes + p->dlen + TRIPI_MP_MAX_BOUNDARY_LWSP + 4u > max_sc) {
        max_sc = p->limits.max_preamble_bytes + p->dlen + TRIPI_MP_MAX_BOUNDARY_LWSP + 4u;
    }
    p->scratch_cap = max_sc;
    p->scratch = (uint8_t *)malloc(p->scratch_cap);
    if (!p->scratch) {
        free(p);
        if (out_err) *out_err = TRIPI_IMGEDIT_ERR_OOM;
        ie_set_err(err_buf, err_cap, "OOM allocating multipart header buffer");
        return NULL;
    }
    p->state = MP_ST_PREAMBLE;
    p->err   = TRIPI_IMGEDIT_OK;
    return p;
}

static TriPiImageEditError ie_mp_fail(TriPiMultipartParser *p, TriPiImageEditError err) {
    p->state = MP_ST_ERROR;
    p->err   = err;
    return err;
}

TriPiImageEditError tripi_multipart_feed(TriPiMultipartParser *p,
                                         const uint8_t *data, size_t len,
                                         char *err_buf, size_t err_cap) {
    if (!p || (!data && len > 0u)) {
        ie_set_err(err_buf, err_cap, "invalid arguments to tripi_multipart_feed");
        return TRIPI_IMGEDIT_ERR_INVALID_ARG;
    }
    if (p->state == MP_ST_ERROR) return p->err;
    if (len == 0u) return TRIPI_IMGEDIT_OK;

    if ((uint64_t)len > p->limits.max_total_bytes - p->total_wire_bytes) {
        ie_set_err(err_buf, err_cap, "multipart body exceeds max_total_bytes (%" PRIu64 ")",
                   p->limits.max_total_bytes);
        return ie_mp_fail(p, TRIPI_IMGEDIT_ERR_MULTIPART_LIMIT);
    }
    p->total_wire_bytes += (uint64_t)len;

    size_t pos = 0u;
    const size_t need = p->dlen + 2u; /* "\r\n--" + boundary + ("\r\n" or "--") */
    const size_t max_tail = p->dlen + TRIPI_MP_MAX_BOUNDARY_LWSP + 2u;

    while (pos < len) {
        if (p->state == MP_ST_PREAMBLE) {
            /* Accumulate until opening "--<boundary>([LWSP]\r\n|--)" or "\r\n--<boundary>([LWSP]\r\n|--)" */
            size_t max_pre = p->limits.max_preamble_bytes + p->dlen + TRIPI_MP_MAX_BOUNDARY_LWSP + 2u;
            if (max_pre > p->scratch_cap) max_pre = p->scratch_cap;

            while (pos < len) {
                if (p->scratch_len >= max_pre) {
                    ie_set_err(err_buf, err_cap, "multipart opening boundary not found within preamble limit");
                    return ie_mp_fail(p, TRIPI_IMGEDIT_ERR_MULTIPART_SYNTAX);
                }
                p->scratch[p->scratch_len++] = data[pos++];

                /* Case 1: body begins directly with "--<boundary>" + ("--" or *(SP/HTAB) "\r\n") */
                size_t open_hdr = p->blen + 2u; /* "--" + boundary */
                if (p->scratch_len > open_hdr &&
                    memcmp(p->scratch, p->delim + 2u, open_hdr) == 0) {
                    const uint8_t *suf = p->scratch + open_hdr;
                    size_t slen = p->scratch_len - open_hdr;
                    if (suf[0] == '-') {
                        if (slen == 1u) continue;
                        if (suf[1] == '-') {
                            p->scratch_len = 0u;
                            p->saw_close_boundary = true;
                            p->state = MP_ST_EPILOGUE;
                            break;
                        }
                        ie_set_err(err_buf, err_cap, "malformed opening multipart boundary delimiter");
                        return ie_mp_fail(p, TRIPI_IMGEDIT_ERR_MULTIPART_SYNTAX);
                    } else if (suf[0] == '\r' || suf[0] == ' ' || suf[0] == '\t') {
                        size_t lw = 0u;
                        while (lw < slen && (suf[lw] == ' ' || suf[lw] == '\t')) lw++;
                        if (lw > TRIPI_MP_MAX_BOUNDARY_LWSP) {
                            ie_set_err(err_buf, err_cap, "excessive trailing whitespace after opening boundary");
                            return ie_mp_fail(p, TRIPI_IMGEDIT_ERR_MULTIPART_SYNTAX);
                        }
                        if (lw == slen) continue; /* Need CRLF */
                        if (suf[lw] == '\r') {
                            if (lw + 1u == slen) continue; /* Need LF */
                            if (suf[lw + 1u] == '\n') {
                                p->scratch_len = 0u;
                                p->state = MP_ST_HEADERS;
                                break;
                            }
                        }
                        ie_set_err(err_buf, err_cap, "malformed opening multipart boundary delimiter");
                        return ie_mp_fail(p, TRIPI_IMGEDIT_ERR_MULTIPART_SYNTAX);
                    } else {
                        ie_set_err(err_buf, err_cap, "malformed opening multipart boundary delimiter");
                        return ie_mp_fail(p, TRIPI_IMGEDIT_ERR_MULTIPART_SYNTAX);
                    }
                }
                /* Case 2: optional preamble followed by "\r\n--<boundary>" + ("--" or *(SP/HTAB) "\r\n") */
                if (p->scratch_len >= need) {
                    if (p->scratch[p->scratch_len - 2u] == '-' &&
                        p->scratch[p->scratch_len - 1u] == '-' &&
                        memcmp(p->scratch + p->scratch_len - need, p->delim, p->dlen) == 0) {
                        p->scratch_len = 0u;
                        p->saw_close_boundary = true;
                        p->state = MP_ST_EPILOGUE;
                        break;
                    }
                    if (p->scratch[p->scratch_len - 2u] == '\r' &&
                        p->scratch[p->scratch_len - 1u] == '\n') {
                        size_t j = p->scratch_len - 2u;
                        size_t lw = 0u;
                        while (j > p->dlen && lw < TRIPI_MP_MAX_BOUNDARY_LWSP &&
                               (p->scratch[j - 1u] == ' ' || p->scratch[j - 1u] == '\t')) {
                            j--;
                            lw++;
                        }
                        if (j >= p->dlen &&
                            memcmp(p->scratch + j - p->dlen, p->delim, p->dlen) == 0) {
                            p->scratch_len = 0u;
                            p->state = MP_ST_HEADERS;
                            break;
                        }
                    }
                }
            }
        } else if (p->state == MP_ST_HEADERS) {
            while (pos < len) {
                if (p->scratch_len >= p->limits.max_header_bytes ||
                    p->scratch_len >= p->scratch_cap) {
                    ie_set_err(err_buf, err_cap, "multipart part headers exceed max_header_bytes (%u)",
                               p->limits.max_header_bytes);
                    return ie_mp_fail(p, TRIPI_IMGEDIT_ERR_MULTIPART_LIMIT);
                }
                p->scratch[p->scratch_len++] = data[pos++];

                /* Detect empty line terminating headers: "\r\n\r\n" (or "\r\n" at pos 0) */
                bool hdr_done = false;
                if (p->scratch_len == 2u && p->scratch[0] == '\r' && p->scratch[1] == '\n') {
                    hdr_done = true;
                } else if (p->scratch_len >= 4u &&
                           p->scratch[p->scratch_len - 4u] == '\r' &&
                           p->scratch[p->scratch_len - 3u] == '\n' &&
                           p->scratch[p->scratch_len - 2u] == '\r' &&
                           p->scratch[p->scratch_len - 1u] == '\n') {
                    hdr_done = true;
                }
                if (hdr_done) {
                    TriPiImageEditError hrc = ie_mp_parse_headers(p, p->scratch, p->scratch_len,
                                                                  err_buf, err_cap);
                    p->scratch_len = 0u;
                    if (hrc != TRIPI_IMGEDIT_OK) return ie_mp_fail(p, hrc);
                    p->state = MP_ST_BODY;
                    break;
                }
            }
        } else if (p->state == MP_ST_BODY) {
            /* Fast path: when tail holdback is empty, flush everything before first '\r' directly */
            if (p->tail_len == 0u) {
                const uint8_t *cr = (const uint8_t *)memchr(data + pos, '\r', len - pos);
                size_t safe_len = cr ? (size_t)(cr - (data + pos)) : (len - pos);
                if (safe_len > 0u) {
                    TriPiImageEditError erc = ie_mp_emit_body(p, data + pos, safe_len,
                                                              err_buf, err_cap);
                    if (erc != TRIPI_IMGEDIT_OK) return ie_mp_fail(p, erc);
                    pos += safe_len;
                    if (pos >= len) break;
                }
            }

            /* Fill fixed O(1) sliding tail holdback buffer (matching "\r\n--<boundary>" +
             * either "--" or RFC 2046 optional trailing linear whitespace *(SP/HTAB) + "\r\n"). */
            while (pos < len && p->tail_len < max_tail) {
                p->tail[p->tail_len++] = data[pos++];

                /* Check prefix against delim "\r\n--<boundary>" as soon as bytes arrive */
                size_t cmp_len = (p->tail_len <= p->dlen) ? p->tail_len : p->dlen;
                bool prefix_ok = (memcmp(p->tail, p->delim, cmp_len) == 0);

                if (prefix_ok && p->tail_len > p->dlen) {
                    const uint8_t *after = p->tail + p->dlen;
                    size_t alen = p->tail_len - p->dlen;
                    int matched = 0; /* 0 = pending, 1 = next part, 2 = close boundary */

                    if (after[0] == '-') {
                        if (alen == 2u) {
                            if (after[1] == '-') matched = 2;
                            else prefix_ok = false;
                        }
                    } else if (after[0] == '\r' || after[0] == ' ' || after[0] == '\t') {
                        uint8_t cur_b = after[alen - 1u];
                        if (alen >= 2u && after[alen - 2u] == '\r') {
                            if (cur_b == '\n') matched = 1;
                            else prefix_ok = false;
                        } else if (cur_b == ' ' || cur_b == '\t') {
                            if (alen > TRIPI_MP_MAX_BOUNDARY_LWSP) prefix_ok = false;
                        } else if (cur_b == '\r') {
                            /* Valid start of CRLF after optional LWSP; wait for LF */
                        } else {
                            prefix_ok = false;
                        }
                    } else {
                        /* False match inside binary body (e.g. "\r\n--boundaryX") */
                        prefix_ok = false;
                    }

                    if (matched != 0) {
                        p->tail_len = 0u;
                        if (p->cbs.on_part_end) {
                            TriPiImageEditError erc = p->cbs.on_part_end(&p->cur_meta,
                                                                         p->cur_part_bytes,
                                                                         p->cbs.user,
                                                                         err_buf, err_cap);
                            if (erc != TRIPI_IMGEDIT_OK) return ie_mp_fail(p, erc);
                        }
                        if (matched == 2) {
                            p->saw_close_boundary = true;
                            p->state = MP_ST_EPILOGUE;
                        } else {
                            p->state = MP_ST_HEADERS;
                        }
                        break;
                    }
                }

                if (!prefix_ok) {
                    /* tail[0] cannot start boundary; flush through just before next '\r' */
                    size_t flush_n = 1u;
                    while (flush_n < p->tail_len && p->tail[flush_n] != '\r') {
                        flush_n++;
                    }
                    TriPiImageEditError erc = ie_mp_emit_body(p, p->tail, flush_n,
                                                              err_buf, err_cap);
                    if (erc != TRIPI_IMGEDIT_OK) return ie_mp_fail(p, erc);
                    size_t rem = p->tail_len - flush_n;
                    if (rem > 0u) memmove(p->tail, p->tail + flush_n, rem);
                    p->tail_len = rem;
                    /* Re-check remaining tail in case it also starts with non-matching '\r' */
                    while (p->tail_len > 0u) {
                        size_t cl = (p->tail_len <= p->dlen) ? p->tail_len : p->dlen;
                        if (memcmp(p->tail, p->delim, cl) == 0) break;
                        size_t fn = 1u;
                        while (fn < p->tail_len && p->tail[fn] != '\r') fn++;
                        erc = ie_mp_emit_body(p, p->tail, fn, err_buf, err_cap);
                        if (erc != TRIPI_IMGEDIT_OK) return ie_mp_fail(p, erc);
                        size_t r2 = p->tail_len - fn;
                        if (r2 > 0u) memmove(p->tail, p->tail + fn, r2);
                        p->tail_len = r2;
                    }
                    if (p->tail_len == 0u) break; /* Return to fast memchr path */
                }
            }
        } else if (p->state == MP_ST_EPILOGUE) {
            size_t rem = len - pos;
            if ((uint64_t)rem > p->limits.max_epilogue_bytes - p->epilogue_bytes) {
                ie_set_err(err_buf, err_cap, "multipart epilogue exceeds limit (%u bytes)",
                           p->limits.max_epilogue_bytes);
                return ie_mp_fail(p, TRIPI_IMGEDIT_ERR_MULTIPART_LIMIT);
            }
            p->epilogue_bytes += (uint64_t)rem;
            pos = len;
        }
    }

    return TRIPI_IMGEDIT_OK;
}

TriPiImageEditError tripi_multipart_finish(TriPiMultipartParser *p,
                                           char *err_buf, size_t err_cap) {
    if (!p) return TRIPI_IMGEDIT_ERR_INVALID_ARG;
    if (p->state == MP_ST_ERROR) return p->err;
    if (p->state != MP_ST_EPILOGUE || !p->saw_close_boundary) {
        ie_set_err(err_buf, err_cap, "truncated multipart stream (missing closing --boundary--)");
        return ie_mp_fail(p, TRIPI_IMGEDIT_ERR_MULTIPART_SYNTAX);
    }
    return TRIPI_IMGEDIT_OK;
}

uint32_t tripi_multipart_part_count(const TriPiMultipartParser *p) {
    return p ? p->part_count : 0u;
}

uint64_t tripi_multipart_total_bytes(const TriPiMultipartParser *p) {
    return p ? p->total_wire_bytes : 0u;
}

void tripi_multipart_destroy(TriPiMultipartParser *p) {
    if (!p) return;
    free(p->scratch);
    free(p);
}

TriPiImageEditError tripi_multipart_parse(const char *content_type,
                                          const uint8_t *body,
                                          size_t body_len,
                                          const TriPiMultipartLimits *limits,
                                          const TriPiMultipartCallbacks *cbs,
                                          char *err_buf, size_t err_cap) {
    TriPiImageEditError init_err = TRIPI_IMGEDIT_OK;
    TriPiMultipartParser *p = tripi_multipart_init(content_type, limits, cbs,
                                                   &init_err, err_buf, err_cap);
    if (!p) return init_err;

    /* Stream in bounded 4 KiB chunks so one-shot callers exercise identical streaming path */
    size_t off = 0u;
    TriPiImageEditError rc = TRIPI_IMGEDIT_OK;
    while (off < body_len) {
        size_t chunk = body_len - off;
        if (chunk > 4096u) chunk = 4096u;
        rc = tripi_multipart_feed(p, body + off, chunk, err_buf, err_cap);
        if (rc != TRIPI_IMGEDIT_OK) {
            tripi_multipart_destroy(p);
            return rc;
        }
        off += chunk;
    }
    rc = tripi_multipart_finish(p, err_buf, err_cap);
    tripi_multipart_destroy(p);
    return rc;
}

/* ============================================================================
 * /v1/images/edits & /v1/images/variations Multipart Request Parsers
 * ============================================================================ */

typedef enum {
    REQ_FIELD_NONE = 0,
    REQ_FIELD_IMAGE,
    REQ_FIELD_MASK,
    REQ_FIELD_PROMPT,
    REQ_FIELD_MODEL,
    REQ_FIELD_N,
    REQ_FIELD_SIZE,
    REQ_FIELD_STRENGTH,
    REQ_FIELD_SEED,
    REQ_FIELD_RESPONSE_FORMAT
} IeReqFieldKind;

typedef struct {
    TriPiImageEditOp       op;
    TriPiImageEditRequest *req;
    TriPiMultipartLimits   limits;
    IeReqFieldKind         cur_field;
    uint32_t               seen_mask;
    uint8_t               *buf;
    size_t                 buf_len;
    size_t                 buf_cap;
    size_t                 cur_cap_limit;
} IeReqParseCtx;

static void ie_trim_ascii(const char *src, size_t len, const char **out_s, size_t *out_len) {
    while (len > 0u && (*src == ' ' || *src == '\t' || *src == '\r' || *src == '\n')) {
        src++;
        len--;
    }
    while (len > 0u && (src[len - 1u] == ' ' || src[len - 1u] == '\t' ||
                        src[len - 1u] == '\r' || src[len - 1u] == '\n')) {
        len--;
    }
    *out_s   = src;
    *out_len = len;
}

static bool ie_parse_u64_strict(const char *s, size_t len, uint64_t *out) {
    const char *p = NULL;
    size_t n = 0u;
    ie_trim_ascii(s, len, &p, &n);
    if (n == 0u || n > 20u) return false;
    uint64_t val = 0u;
    for (size_t i = 0; i < n; i++) {
        if (p[i] < '0' || p[i] > '9') return false;
        uint64_t d = (uint64_t)(p[i] - '0');
        if (val > (UINT64_MAX - d) / 10u) return false;
        val = val * 10u + d;
    }
    *out = val;
    return true;
}

static bool ie_parse_size_strict(const char *s, size_t len, int32_t *out_w, int32_t *out_h) {
    const char *p = NULL;
    size_t n = 0u;
    ie_trim_ascii(s, len, &p, &n);
    if (n < 3u || n > 31u) return false;
    const char *x = (const char *)memchr(p, 'x', n);
    if (!x) x = (const char *)memchr(p, 'X', n);
    if (!x || x == p || (size_t)(x - p) + 1u >= n) return false;
    uint64_t w = 0u, h = 0u;
    if (!ie_parse_u64_strict(p, (size_t)(x - p), &w) ||
        !ie_parse_u64_strict(x + 1, n - (size_t)(x - p) - 1u, &h)) {
        return false;
    }
    if (w == 0u || h == 0u || w > (uint64_t)TRIPI_IMGEDIT_HARD_MAX_DIM ||
        h > (uint64_t)TRIPI_IMGEDIT_HARD_MAX_DIM) {
        return false;
    }
    *out_w = (int32_t)w;
    *out_h = (int32_t)h;
    return true;
}

static TriPiImageEditError ie_req_on_part_begin(const TriPiMultipartPartMeta *meta,
                                                void *user,
                                                char *err_buf, size_t err_cap) {
    IeReqParseCtx *ctx = (IeReqParseCtx *)user;
    ctx->cur_field = REQ_FIELD_NONE;
    ctx->buf_len   = 0u;

    IeReqFieldKind fk = REQ_FIELD_NONE;
    size_t max_cap = 0u;
    bool is_file = false;

    if (strcmp(meta->name, "image") == 0) {
        fk = REQ_FIELD_IMAGE;
        max_cap = (size_t)ctx->limits.max_part_bytes;
        is_file = true;
    } else if (strcmp(meta->name, "mask") == 0) {
        if (ctx->op == TRIPI_IMG_OP_VARIATION) {
            ie_set_err(err_buf, err_cap, "field 'mask' is not supported by /v1/images/variations");
            return TRIPI_IMGEDIT_ERR_INVALID_ARG;
        }
        fk = REQ_FIELD_MASK;
        max_cap = (size_t)ctx->limits.max_part_bytes;
        is_file = true;
    } else if (strcmp(meta->name, "prompt") == 0) {
        if (ctx->op == TRIPI_IMG_OP_VARIATION) {
            ie_set_err(err_buf, err_cap, "field 'prompt' is not supported by /v1/images/variations");
            return TRIPI_IMGEDIT_ERR_INVALID_ARG;
        }
        fk = REQ_FIELD_PROMPT;
        max_cap = TRIPI_MP_MAX_PROMPT_LEN;
    } else if (strcmp(meta->name, "model") == 0) {
        fk = REQ_FIELD_MODEL;
        max_cap = TRIPI_ART_MODEL_ID_MAX;
    } else if (strcmp(meta->name, "n") == 0) {
        fk = REQ_FIELD_N;
        max_cap = 32u;
    } else if (strcmp(meta->name, "size") == 0) {
        fk = REQ_FIELD_SIZE;
        max_cap = 32u;
    } else if (strcmp(meta->name, "strength") == 0) {
        fk = REQ_FIELD_STRENGTH;
        max_cap = 64u;
    } else if (strcmp(meta->name, "seed") == 0) {
        fk = REQ_FIELD_SEED;
        max_cap = 32u;
    } else if (strcmp(meta->name, "response_format") == 0) {
        fk = REQ_FIELD_RESPONSE_FORMAT;
        max_cap = 32u;
    } else {
        ie_set_err(err_buf, err_cap, "unknown multipart form field '%s'", meta->name);
        return TRIPI_IMGEDIT_ERR_INVALID_ARG;
    }

    uint32_t bit = 1u << (unsigned)fk;
    if ((ctx->seen_mask & bit) != 0u) {
        ie_set_err(err_buf, err_cap, "duplicate multipart form field '%s'", meta->name);
        return TRIPI_IMGEDIT_ERR_MULTIPART_SYNTAX;
    }
    ctx->seen_mask |= bit;

    if (is_file) {
        char norm_mime[TRIPI_MP_MAX_CONTENT_TYPE_LEN + 1u];
        norm_mime[0] = '\0';
        if (meta->has_content_type) {
            if (!tripi_multipart_image_mime_allowed(meta->content_type, norm_mime, sizeof(norm_mime))) {
                ie_set_err(err_buf, err_cap, "disallowed Content-Type '%s' for '%s' (expected image/png)",
                           meta->content_type, meta->name);
                return TRIPI_IMGEDIT_ERR_UNSUPPORTED_MEDIA;
            }
        } else {
            (void)snprintf(norm_mime, sizeof(norm_mime), "image/png");
        }
        if (fk == REQ_FIELD_IMAGE) {
            if (meta->has_filename) {
                (void)snprintf(ctx->req->image_filename, sizeof(ctx->req->image_filename), "%s", meta->filename);
            }
            (void)snprintf(ctx->req->image_content_type, sizeof(ctx->req->image_content_type), "%s", norm_mime);
        } else {
            if (meta->has_filename) {
                (void)snprintf(ctx->req->mask_filename, sizeof(ctx->req->mask_filename), "%s", meta->filename);
            }
            (void)snprintf(ctx->req->mask_content_type, sizeof(ctx->req->mask_content_type), "%s", norm_mime);
        }
    }

    ctx->cur_field     = fk;
    ctx->cur_cap_limit = max_cap;
    return TRIPI_IMGEDIT_OK;
}

static TriPiImageEditError ie_req_on_part_data(const TriPiMultipartPartMeta *meta,
                                               const uint8_t *data, size_t len,
                                               void *user,
                                               char *err_buf, size_t err_cap) {
    IeReqParseCtx *ctx = (IeReqParseCtx *)user;
    if (len == 0u) return TRIPI_IMGEDIT_OK;
    if (len > ctx->cur_cap_limit - ctx->buf_len) {
        ie_set_err(err_buf, err_cap, "multipart field '%s' exceeds byte ceiling (%zu)",
                   meta->name, ctx->cur_cap_limit);
        return TRIPI_IMGEDIT_ERR_MULTIPART_LIMIT;
    }
    size_t need = ctx->buf_len + len + 1u;
    if (need > ctx->buf_cap) {
        size_t ncap = ctx->buf_cap ? ctx->buf_cap * 2u : 4096u;
        while (ncap < need) ncap *= 2u;
        if (ncap > ctx->cur_cap_limit + 1u) ncap = ctx->cur_cap_limit + 1u;
        uint8_t *nb = (uint8_t *)realloc(ctx->buf, ncap);
        if (!nb) {
            ie_set_err(err_buf, err_cap, "OOM growing multipart field buffer");
            return TRIPI_IMGEDIT_ERR_OOM;
        }
        ctx->buf     = nb;
        ctx->buf_cap = ncap;
    }
    memcpy(ctx->buf + ctx->buf_len, data, len);
    ctx->buf_len += len;
    ctx->buf[ctx->buf_len] = '\0';
    return TRIPI_IMGEDIT_OK;
}

static TriPiImageEditError ie_req_on_part_end(const TriPiMultipartPartMeta *meta,
                                              uint64_t part_bytes,
                                              void *user,
                                              char *err_buf, size_t err_cap) {
    (void)part_bytes;
    IeReqParseCtx *ctx = (IeReqParseCtx *)user;
    TriPiImageEditRequest *r = ctx->req;
    const char *sval = ctx->buf ? (const char *)ctx->buf : "";
    size_t slen = ctx->buf_len;

    if (ctx->cur_field != REQ_FIELD_IMAGE && ctx->cur_field != REQ_FIELD_MASK) {
        if (slen > 0u && memchr(sval, '\0', slen) != NULL) {
            ie_set_err(err_buf, err_cap, "embedded NUL byte in text field '%s'", meta->name);
            return TRIPI_IMGEDIT_ERR_INVALID_ARG;
        }
    }

    switch (ctx->cur_field) {
        case REQ_FIELD_IMAGE:
            if (slen == 0u) {
                ie_set_err(err_buf, err_cap, "empty 'image' part");
                return TRIPI_IMGEDIT_ERR_INVALID_IMAGE;
            }
            r->image_bytes = (uint8_t *)malloc(slen);
            if (!r->image_bytes) return TRIPI_IMGEDIT_ERR_OOM;
            memcpy(r->image_bytes, ctx->buf, slen);
            r->image_len = slen;
            break;

        case REQ_FIELD_MASK:
            if (slen == 0u) {
                ie_set_err(err_buf, err_cap, "empty 'mask' part");
                return TRIPI_IMGEDIT_ERR_INVALID_IMAGE;
            }
            r->mask_bytes = (uint8_t *)malloc(slen);
            if (!r->mask_bytes) return TRIPI_IMGEDIT_ERR_OOM;
            memcpy(r->mask_bytes, ctx->buf, slen);
            r->mask_len = slen;
            break;

        case REQ_FIELD_PROMPT:
            r->prompt = (char *)malloc(slen + 1u);
            if (!r->prompt) return TRIPI_IMGEDIT_ERR_OOM;
            if (slen > 0u) memcpy(r->prompt, sval, slen);
            r->prompt[slen] = '\0';
            r->prompt_len = slen;
            break;

        case REQ_FIELD_MODEL: {
            const char *ts = NULL;
            size_t tn = 0u;
            ie_trim_ascii(sval, slen, &ts, &tn);
            if (tn == 0u || tn > TRIPI_ART_MODEL_ID_MAX) {
                ie_set_err(err_buf, err_cap, "invalid 'model' field");
                return TRIPI_IMGEDIT_ERR_INVALID_ARG;
            }
            memcpy(r->model, ts, tn);
            r->model[tn] = '\0';
            break;
        }

        case REQ_FIELD_N: {
            uint64_t nv = 0u;
            if (!ie_parse_u64_strict(sval, slen, &nv) || nv < 1u || nv > (uint64_t)TRIPI_IMGEDIT_MAX_N) {
                ie_set_err(err_buf, err_cap, "invalid 'n' (expected integer in [1, %d])", TRIPI_IMGEDIT_MAX_N);
                return TRIPI_IMGEDIT_ERR_INVALID_ARG;
            }
            r->n = (int32_t)nv;
            break;
        }

        case REQ_FIELD_SIZE:
            if (!ie_parse_size_strict(sval, slen, &r->width, &r->height)) {
                ie_set_err(err_buf, err_cap, "invalid 'size' (expected WxH)");
                return TRIPI_IMGEDIT_ERR_INVALID_ARG;
            }
            break;

        case REQ_FIELD_STRENGTH: {
            const char *ts = NULL;
            size_t tn = 0u;
            ie_trim_ascii(sval, slen, &ts, &tn);
            if (tn == 0u || tn >= 64u) {
                ie_set_err(err_buf, err_cap, "invalid 'strength' value");
                return TRIPI_IMGEDIT_ERR_INVALID_ARG;
            }
            char tmp[64];
            memcpy(tmp, ts, tn);
            tmp[tn] = '\0';
            char *endp = NULL;
            errno = 0;
            double dv = strtod(tmp, &endp);
            if (errno != 0 || endp != tmp + tn || !isfinite(dv) || dv <= 0.0 || dv > 1.0) {
                ie_set_err(err_buf, err_cap, "invalid 'strength' (must be finite float in (0, 1])");
                return TRIPI_IMGEDIT_ERR_INVALID_ARG;
            }
            r->strength = (float)dv;
            break;
        }

        case REQ_FIELD_SEED: {
            uint64_t sv = 0u;
            if (!ie_parse_u64_strict(sval, slen, &sv)) {
                ie_set_err(err_buf, err_cap, "invalid 'seed' (expected unsigned 64-bit integer)");
                return TRIPI_IMGEDIT_ERR_INVALID_ARG;
            }
            r->seed     = sv;
            r->has_seed = true;
            break;
        }

        case REQ_FIELD_RESPONSE_FORMAT: {
            const char *ts = NULL;
            size_t tn = 0u;
            ie_trim_ascii(sval, slen, &ts, &tn);
            char tmp[33];
            if (tn >= sizeof(tmp)) {
                ie_set_err(err_buf, err_cap, "invalid 'response_format'");
                return TRIPI_IMGEDIT_ERR_INVALID_ARG;
            }
            memcpy(tmp, ts, tn);
            tmp[tn] = '\0';
            TriPiImageResponseFormat rf = TRIPI_IMG_RESP_FMT_B64_JSON;
            if (tripi_artifact_parse_image_response_format(tmp, &rf) != TRIPI_ART_OK) {
                ie_set_err(err_buf, err_cap, "unsupported 'response_format' (expected b64_json or url)");
                return TRIPI_IMGEDIT_ERR_INVALID_ARG;
            }
            r->response_format = rf;
            break;
        }

        case REQ_FIELD_NONE:
            break;
    }

    ctx->buf_len   = 0u;
    ctx->cur_field = REQ_FIELD_NONE;
    return TRIPI_IMGEDIT_OK;
}

static TriPiImageEditError ie_parse_multipart_req(TriPiImageEditOp op,
                                                  const char *content_type,
                                                  const uint8_t *body,
                                                  size_t body_len,
                                                  const TriPiMultipartLimits *limits_in,
                                                  TriPiImageEditRequest *out_req,
                                                  char *err_buf, size_t err_cap) {
    if (!out_req) return TRIPI_IMGEDIT_ERR_INVALID_ARG;
    memset(out_req, 0, sizeof(*out_req));
    out_req->op              = op;
    out_req->n               = 1;
    out_req->strength        = TRIPI_IMGEDIT_DEFAULT_STRENGTH;
    out_req->seed            = TRIPI_IMGEDIT_DEFAULT_SEED;
    out_req->response_format = TRIPI_IMG_RESP_FMT_B64_JSON;

    IeReqParseCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.op  = op;
    ctx.req = out_req;
    ie_resolve_mp_limits(limits_in, &ctx.limits);

    TriPiMultipartCallbacks cbs;
    cbs.on_part_begin = ie_req_on_part_begin;
    cbs.on_part_data  = ie_req_on_part_data;
    cbs.on_part_end   = ie_req_on_part_end;
    cbs.user          = &ctx;

    TriPiImageEditError rc = tripi_multipart_parse(content_type, body, body_len,
                                                   &ctx.limits, &cbs, err_buf, err_cap);
    free(ctx.buf);
    if (rc != TRIPI_IMGEDIT_OK) {
        tripi_image_edit_request_free(out_req);
        return rc;
    }

    if (!out_req->image_bytes || out_req->image_len == 0u) {
        tripi_image_edit_request_free(out_req);
        ie_set_err(err_buf, err_cap, "missing required 'image' multipart part");
        return TRIPI_IMGEDIT_ERR_INVALID_ARG;
    }
    if (op == TRIPI_IMG_OP_EDIT) {
        const char *pt = NULL;
        size_t ptl = 0u;
        if (out_req->prompt) ie_trim_ascii(out_req->prompt, out_req->prompt_len, &pt, &ptl);
        if (!out_req->prompt || ptl == 0u) {
            tripi_image_edit_request_free(out_req);
            ie_set_err(err_buf, err_cap, "missing or empty required 'prompt' part for /v1/images/edits");
            return TRIPI_IMGEDIT_ERR_INVALID_ARG;
        }
    }
    return TRIPI_IMGEDIT_OK;
}

TriPiImageEditError tripi_image_edit_parse_multipart_edits(const char *content_type,
                                                           const uint8_t *body,
                                                           size_t body_len,
                                                           const TriPiMultipartLimits *limits,
                                                           TriPiImageEditRequest *out_req,
                                                           char *err_buf, size_t err_cap) {
    return ie_parse_multipart_req(TRIPI_IMG_OP_EDIT, content_type, body, body_len,
                                  limits, out_req, err_buf, err_cap);
}

TriPiImageEditError tripi_image_edit_parse_multipart_variations(const char *content_type,
                                                                const uint8_t *body,
                                                                size_t body_len,
                                                                const TriPiMultipartLimits *limits,
                                                                TriPiImageEditRequest *out_req,
                                                                char *err_buf, size_t err_cap) {
    return ie_parse_multipart_req(TRIPI_IMG_OP_VARIATION, content_type, body, body_len,
                                  limits, out_req, err_buf, err_cap);
}

void tripi_image_edit_request_free(TriPiImageEditRequest *req) {
    if (!req) return;
    free(req->image_bytes);
    free(req->mask_bytes);
    free(req->prompt);
    memset(req, 0, sizeof(*req));
}

struct TriPiImageEditStreamParser {
    TriPiImageEditRequest req;
    IeReqParseCtx         ctx;
    TriPiMultipartParser *mp;
    bool                  finished;
};

TriPiImageEditStreamParser *tripi_image_edit_stream_init(TriPiImageEditOp op,
                                                         const char *content_type,
                                                         const TriPiMultipartLimits *limits_in,
                                                         TriPiImageEditError *out_err,
                                                         char *err_buf, size_t err_cap) {
    if (out_err) *out_err = TRIPI_IMGEDIT_OK;
    if (op != TRIPI_IMG_OP_EDIT && op != TRIPI_IMG_OP_VARIATION) {
        if (out_err) *out_err = TRIPI_IMGEDIT_ERR_INVALID_ARG;
        ie_set_err(err_buf, err_cap, "invalid image edit operation %d", (int)op);
        return NULL;
    }

    TriPiImageEditStreamParser *sp = (TriPiImageEditStreamParser *)calloc(1u, sizeof(*sp));
    if (!sp) {
        if (out_err) *out_err = TRIPI_IMGEDIT_ERR_OOM;
        ie_set_err(err_buf, err_cap, "OOM allocating streaming multipart request parser");
        return NULL;
    }

    sp->req.op              = op;
    sp->req.n               = 1;
    sp->req.strength        = TRIPI_IMGEDIT_DEFAULT_STRENGTH;
    sp->req.seed            = TRIPI_IMGEDIT_DEFAULT_SEED;
    sp->req.response_format = TRIPI_IMG_RESP_FMT_B64_JSON;

    sp->ctx.op  = op;
    sp->ctx.req = &sp->req;
    ie_resolve_mp_limits(limits_in, &sp->ctx.limits);

    TriPiMultipartCallbacks cbs;
    cbs.on_part_begin = ie_req_on_part_begin;
    cbs.on_part_data  = ie_req_on_part_data;
    cbs.on_part_end   = ie_req_on_part_end;
    cbs.user          = &sp->ctx;

    TriPiImageEditError init_err = TRIPI_IMGEDIT_OK;
    sp->mp = tripi_multipart_init(content_type, &sp->ctx.limits, &cbs, &init_err, err_buf, err_cap);
    if (!sp->mp) {
        if (out_err) *out_err = init_err;
        free(sp);
        return NULL;
    }
    return sp;
}

TriPiImageEditError tripi_image_edit_stream_feed(TriPiImageEditStreamParser *sp,
                                                 const uint8_t *data, size_t len,
                                                 char *err_buf, size_t err_cap) {
    if (!sp || !sp->mp || sp->finished) {
        ie_set_err(err_buf, err_cap, "invalid streaming multipart parser state");
        return TRIPI_IMGEDIT_ERR_INVALID_ARG;
    }
    return tripi_multipart_feed(sp->mp, data, len, err_buf, err_cap);
}

TriPiImageEditError tripi_image_edit_stream_finish(TriPiImageEditStreamParser *sp,
                                                   TriPiImageEditRequest *out_req,
                                                   char *err_buf, size_t err_cap) {
    if (!sp || !sp->mp || !out_req || sp->finished) {
        ie_set_err(err_buf, err_cap, "invalid arguments to tripi_image_edit_stream_finish");
        return TRIPI_IMGEDIT_ERR_INVALID_ARG;
    }
    memset(out_req, 0, sizeof(*out_req));
    sp->finished = true;

    TriPiImageEditError rc = tripi_multipart_finish(sp->mp, err_buf, err_cap);
    if (rc != TRIPI_IMGEDIT_OK) {
        return rc;
    }

    if (!sp->req.image_bytes || sp->req.image_len == 0u) {
        ie_set_err(err_buf, err_cap, "missing required 'image' multipart part");
        return TRIPI_IMGEDIT_ERR_INVALID_ARG;
    }
    if (sp->req.op == TRIPI_IMG_OP_EDIT) {
        const char *pt = NULL;
        size_t ptl = 0u;
        if (sp->req.prompt) ie_trim_ascii(sp->req.prompt, sp->req.prompt_len, &pt, &ptl);
        if (!sp->req.prompt || ptl == 0u) {
            ie_set_err(err_buf, err_cap,
                       "missing or empty required 'prompt' part for /v1/images/edits");
            return TRIPI_IMGEDIT_ERR_INVALID_ARG;
        }
    }

    /* Transfer ownership of parsed buffers to caller */
    *out_req = sp->req;
    memset(&sp->req, 0, sizeof(sp->req));
    return TRIPI_IMGEDIT_OK;
}

void tripi_image_edit_stream_destroy(TriPiImageEditStreamParser *sp) {
    if (!sp) return;
    tripi_multipart_destroy(sp->mp);
    free(sp->ctx.buf);
    tripi_image_edit_request_free(&sp->req);
    free(sp);
}

/* ============================================================================
 * End-to-End Execution Pipeline & D4 Artifact Store Delivery
 * ============================================================================ */

void tripi_image_edit_exec_opts_default(TriPiImageEditExecOpts *opts) {
    if (!opts) return;
    memset(opts, 0, sizeof(*opts));
    opts->requested_mode        = TRIPI_IMG_EDIT_MODE_UNSUPPORTED; /* Auto from family caps */
    opts->fit_mode              = TRIPI_IMG_FIT_CONTAIN_PAD;
    opts->mask_source           = TRIPI_IMG_MASK_AUTO;
    opts->mask_binarize_thresh  = 0.0f;
    opts->steps                 = 0;
    opts->shift                 = 0.0f;
    opts->capture_final_latents = false;
    tripi_image_edit_limits_default(&opts->limits);
}

void tripi_image_edit_result_free(TriPiImageEditResult *res) {
    if (!res) return;
    for (int i = 0; i < TRIPI_IMGEDIT_MAX_N; i++) {
        free(res->variants[i].png_bytes);
        free(res->variants[i].rgb_u8);
        free(res->variants[i].final_latents);
    }
    memset(res, 0, sizeof(*res));
}

static int ie_anima_denoise_step_cb(const float *z_curr, int32_t channels,
                                    int32_t lat_h, int32_t lat_w,
                                    float sigma, int32_t step_idx, int32_t total_steps,
                                    const char *prompt,
                                    float *out_pred, void *vctx,
                                    char *err_buf, size_t err_cap);

static int ie_i4_denoise_step_cb(const float *z_curr, int32_t channels,
                                 int32_t lat_h, int32_t lat_w,
                                 float sigma, int32_t step_idx, int32_t total_steps,
                                 const char *prompt,
                                 float *out_pred, void *vctx,
                                 char *err_buf, size_t err_cap);

TriPiImageEditError tripi_image_edit_execute(const TriPiImageEditRequest *req,
                                             const TriPiImageEditBackend *backend,
                                             const TriPiImageEditExecOpts *opts_in,
                                             TriPiImageEditResult *out_res,
                                             char *err_buf, size_t err_cap) {
    if (!req || !backend || !out_res) {
        ie_set_err(err_buf, err_cap, "invalid arguments to tripi_image_edit_execute");
        return TRIPI_IMGEDIT_ERR_INVALID_ARG;
    }
    memset(out_res, 0, sizeof(*out_res));

    TriPiImageEditExecOpts opts;
    if (opts_in) opts = *opts_in;
    else tripi_image_edit_exec_opts_default(&opts);

    TriPiImageEditLimits lim;
    ie_resolve_limits(&opts.limits, &lim);

    if (req->n < 1 || req->n > TRIPI_IMGEDIT_MAX_N) {
        ie_set_err(err_buf, err_cap, "invalid variant count n=%d", req->n);
        return TRIPI_IMGEDIT_ERR_INVALID_ARG;
    }
    if (!req->image_bytes || req->image_len == 0u) {
        ie_set_err(err_buf, err_cap, "missing input image payload");
        return TRIPI_IMGEDIT_ERR_INVALID_ARG;
    }
    if (req->op == TRIPI_IMG_OP_EDIT && (!req->prompt || !req->prompt[0])) {
        ie_set_err(err_buf, err_cap, "missing prompt for image edit");
        return TRIPI_IMGEDIT_ERR_INVALID_ARG;
    }
    if (req->op == TRIPI_IMG_OP_VARIATION && req->mask_bytes && req->mask_len > 0u) {
        ie_set_err(err_buf, err_cap, "mask is not allowed for image variations");
        return TRIPI_IMGEDIT_ERR_INVALID_ARG;
    }

    /* 1. Fail-closed capability & compatible VAE encoder check */
    TriPiImageEditError rc = tripi_image_edit_check_capability(
        backend->family, req->op, opts.requested_mode,
        backend->encoder_ready, backend->latent_channels, backend->vae_spatial_scale,
        err_buf, err_cap);
    if (rc != TRIPI_IMGEDIT_OK) return rc;

    if (!backend->vae_encode || !backend->denoise_step || !backend->vae_decode) {
        ie_set_err(err_buf, err_cap, "image edit backend callbacks are incomplete");
        return TRIPI_IMGEDIT_ERR_MISSING_ENCODER;
    }

    /* Fail closed on prompt-conditioned edits when text conditioning is unavailable,
     * while preserving unprompted /v1/images/variations. */
    if (req->op == TRIPI_IMG_OP_EDIT) {
        if (backend->denoise_step == ie_i4_denoise_step_cb) {
            const TriPiImageEditIdeogram4Ctx *ictx =
                (const TriPiImageEditIdeogram4Ctx *)backend->ctx;
            if (!ictx || !ictx->text_features ||
                ictx->num_text_tokens <= 0 || ictx->llm_features_dim <= 0) {
                ie_set_err(err_buf, err_cap,
                           "Ideogram 4 prompt-conditioned edits require text encoder features");
                return TRIPI_IMGEDIT_ERR_MISSING_ENCODER;
            }
        } else if (backend->denoise_step == ie_anima_denoise_step_cb) {
            const TriPiImageEditAnimaCtx *actx =
                (const TriPiImageEditAnimaCtx *)backend->ctx;
            bool has_cond = (actx != NULL) &&
                            (actx->cond_embeds != NULL ||
                             (actx->text_enc != NULL && actx->text_encode != NULL));
            if (!has_cond) {
                ie_set_err(err_buf, err_cap,
                           "Anima prompt-conditioned edits require text encoder or conditioning embeddings");
                return TRIPI_IMGEDIT_ERR_MISSING_ENCODER;
            }
        }
    }

    TriPiImageFamilyCaps caps;
    (void)tripi_image_edit_family_caps(backend->family, &caps);
    out_res->family         = backend->family;
    out_res->effective_mode = caps.edit_mode;

    if (ie_is_cancelled(&opts)) {
        out_res->cancelled = true;
        ie_set_err(err_buf, err_cap, "image edit cancelled before preprocessing");
        return TRIPI_IMGEDIT_ERR_CANCELLED;
    }

    /* 2. Decode and orientation-normalize input PNG (and optional mask PNG) */
    TriPiImageBuf raw_img, src_img, raw_mask, src_mask, aligned_img;
    TriPiImageMask mask;
    memset(&raw_img, 0, sizeof(raw_img));
    memset(&src_img, 0, sizeof(src_img));
    memset(&raw_mask, 0, sizeof(raw_mask));
    memset(&src_mask, 0, sizeof(src_mask));
    memset(&aligned_img, 0, sizeof(aligned_img));
    memset(&mask, 0, sizeof(mask));

    float *src_chw = NULL, *out_chw = NULL;
    float *z_raw = NULL, *z_orig = NULL, *eps = NULL;
    float *z_curr = NULL, *z_orig_t = NULL, *z_pred = NULL, *model_pred = NULL, *z_next = NULL;

    rc = tripi_image_decode_png(req->image_bytes, req->image_len, &lim, &raw_img, err_buf, err_cap);
    if (rc != TRIPI_IMGEDIT_OK) goto cleanup;

    rc = tripi_image_normalize_orientation(&raw_img, &src_img, err_buf, err_cap);
    tripi_image_buf_free(&raw_img);
    if (rc != TRIPI_IMGEDIT_OK) goto cleanup;

    bool has_mask = (req->op == TRIPI_IMG_OP_EDIT && req->mask_bytes && req->mask_len > 0u);
    if (has_mask) {
        rc = tripi_image_decode_png(req->mask_bytes, req->mask_len, &lim, &raw_mask, err_buf, err_cap);
        if (rc != TRIPI_IMGEDIT_OK) goto cleanup;
        rc = tripi_image_normalize_orientation(&raw_mask, &src_mask, err_buf, err_cap);
        tripi_image_buf_free(&raw_mask);
        if (rc != TRIPI_IMGEDIT_OK) goto cleanup;
        if (src_mask.width != src_img.width || src_mask.height != src_img.height) {
            ie_set_err(err_buf, err_cap,
                       "mask dimensions %dx%d do not match image dimensions %dx%d",
                       src_mask.width, src_mask.height, src_img.width, src_img.height);
            rc = TRIPI_IMGEDIT_ERR_MASK_MISMATCH;
            goto cleanup;
        }
    }

    /* 3. Compute stride-aligned geometry and enforce working-memory ceiling BEFORE allocation */
    int32_t eff_max_dim = (lim.max_dim < caps.max_dim) ? lim.max_dim : caps.max_dim;
    rc = tripi_image_compute_alignment(src_img.width, src_img.height,
                                       req->width, req->height,
                                       caps.pixel_align_stride, caps.vae_spatial_scale,
                                       caps.min_dim, eff_max_dim, lim.max_pixels,
                                       opts.fit_mode, &out_res->geometry, err_buf, err_cap);
    if (rc != TRIPI_IMGEDIT_OK) goto cleanup;

    rc = tripi_image_edit_estimate_working_bytes(src_img.width, src_img.height,
                                                 out_res->geometry.aligned_w,
                                                 out_res->geometry.aligned_h,
                                                 backend->latent_channels,
                                                 backend->vae_spatial_scale,
                                                 has_mask, req->n,
                                                 lim.backend_workspace_bytes,
                                                 &out_res->mem_estimate);
    if (rc != TRIPI_IMGEDIT_OK) {
        ie_set_err(err_buf, err_cap, "peak working memory calculation overflow");
        goto cleanup;
    }
    if (out_res->mem_estimate.total_peak_bytes > lim.max_working_mem_bytes) {
        ie_set_err(err_buf, err_cap,
                   "estimated peak working memory %" PRIu64 " bytes exceeds budget %" PRIu64 " bytes",
                   out_res->mem_estimate.total_peak_bytes, lim.max_working_mem_bytes);
        rc = TRIPI_IMGEDIT_ERR_MEMORY_BUDGET;
        goto cleanup;
    }

    /* 4. Build noise/strength schedule */
    int32_t total_steps = (opts.steps > 0) ? opts.steps : caps.default_steps;
    float   shift       = (opts.shift > 0.0f) ? opts.shift : caps.default_shift;
    float   strength    = (req->strength > 0.0f) ? req->strength : caps.default_strength;
    TriPiImageSchedule sched;
    rc = tripi_image_schedule_build(caps.schedule_kind, total_steps, strength, shift,
                                    &sched, err_buf, err_cap);
    if (rc != TRIPI_IMGEDIT_OK) goto cleanup;
    out_res->steps_requested = sched.active_steps;

    /* 5. Align source image & mask to latent stride */
    rc = tripi_image_align_rgba(&src_img, &out_res->geometry, NULL, &aligned_img, err_buf, err_cap);
    tripi_image_buf_free(&src_img);
    if (rc != TRIPI_IMGEDIT_OK) goto cleanup;

    if (has_mask) {
        rc = tripi_image_prepare_mask(&src_mask, &out_res->geometry,
                                      opts.mask_source, opts.mask_binarize_thresh,
                                      &mask, err_buf, err_cap);
        tripi_image_buf_free(&src_mask);
        if (rc != TRIPI_IMGEDIT_OK) goto cleanup;

        if (mask.stats.mask_class == TRIPI_IMG_MASK_CLASS_ZERO && !lim.allow_zero_mask) {
            ie_set_err(err_buf, err_cap, "zero-mask edit rejected by policy");
            rc = TRIPI_IMGEDIT_ERR_MASK_MISMATCH;
            goto cleanup;
        }
        if (mask.stats.mask_class == TRIPI_IMG_MASK_CLASS_FULL && !lim.allow_full_mask) {
            ie_set_err(err_buf, err_cap, "full-mask edit rejected by policy");
            rc = TRIPI_IMGEDIT_ERR_MASK_MISMATCH;
            goto cleanup;
        }
    } else {
        /* Unmasked edit or variation: implicit full-image mask (replace=1.0) */
        rc = tripi_image_mask_uniform(out_res->geometry.aligned_w, out_res->geometry.aligned_h,
                                      out_res->geometry.lat_w, out_res->geometry.lat_h,
                                      1.0f, &mask, err_buf, err_cap);
        if (rc != TRIPI_IMGEDIT_OK) goto cleanup;
    }
    out_res->mask_stats = mask.stats;

    /* 6. Allocate working buffers & encode aligned source image via VAE encoder */
    const int32_t aw = out_res->geometry.aligned_w;
    const int32_t ah = out_res->geometry.aligned_h;
    const int32_t lw = out_res->geometry.lat_w;
    const int32_t lh = out_res->geometry.lat_h;
    const int32_t lc = backend->latent_channels;
    const size_t  img_chw_elems = 3u * (size_t)aw * (size_t)ah;
    const size_t  lat_elems     = (size_t)lc * (size_t)lh * (size_t)lw;

    src_chw    = (float *)malloc(img_chw_elems * sizeof(float));
    out_chw    = (float *)malloc(img_chw_elems * sizeof(float));
    z_raw      = (float *)malloc(lat_elems * sizeof(float));
    z_orig     = (float *)malloc(lat_elems * sizeof(float));
    eps        = (float *)malloc(lat_elems * sizeof(float));
    z_curr     = (float *)malloc(lat_elems * sizeof(float));
    z_orig_t   = (float *)malloc(lat_elems * sizeof(float));
    z_pred     = (float *)malloc(lat_elems * sizeof(float));
    model_pred = (float *)malloc(lat_elems * sizeof(float));
    z_next     = (float *)malloc(lat_elems * sizeof(float));

    if (!src_chw || !out_chw || !z_raw || !z_orig || !eps ||
        !z_curr || !z_orig_t || !z_pred || !model_pred || !z_next) {
        ie_set_err(err_buf, err_cap, "OOM allocating latent conditioning buffers");
        rc = TRIPI_IMGEDIT_ERR_OOM;
        goto cleanup;
    }

    if (ie_is_cancelled(&opts)) {
        out_res->cancelled = true;
        ie_set_err(err_buf, err_cap, "image edit cancelled before VAE encode");
        rc = TRIPI_IMGEDIT_ERR_CANCELLED;
        goto cleanup;
    }

    tripi_image_rgba_to_chw_f32(aligned_img.rgba, aw, ah, src_chw);
    if (backend->vae_encode(src_chw, aw, ah, z_raw, lw, lh, backend->ctx, err_buf, err_cap) != 0) {
        if (err_buf && !err_buf[0]) ie_set_err(err_buf, err_cap, "VAE encoder callback failed");
        rc = TRIPI_IMGEDIT_ERR_BACKEND;
        goto cleanup;
    }

    if (backend->use_latent_norm) {
        rc = tripi_image_latent_normalize(z_raw, z_orig, lc, lh, lw, &backend->latent_norm);
        if (rc != TRIPI_IMGEDIT_OK) {
            ie_set_err(err_buf, err_cap, "latent normalization failed");
            goto cleanup;
        }
    } else {
        memcpy(z_orig, z_raw, lat_elems * sizeof(float));
    }

    /* 7. Execute deterministic masked latent denoising per requested output variant */
    uint64_t base_seed = req->has_seed ? req->seed : TRIPI_IMGEDIT_DEFAULT_SEED;
    for (int32_t vi = 0; vi < req->n; vi++) {
        uint64_t vseed = tripi_image_seed_derive_variant(base_seed, (uint32_t)vi);
        TriPiImageEditSeed rng;
        tripi_image_seed_init(&rng, vseed);
        tripi_image_seed_fill_randn(&rng, eps, lat_elems);

        rc = tripi_image_latent_forward_noise(&sched, sched.start_index, z_orig, eps,
                                              lat_elems, z_curr);
        if (rc != TRIPI_IMGEDIT_OK) goto cleanup;

        for (int32_t s = 0; s < sched.active_steps; s++) {
            if (ie_is_cancelled(&opts)) {
                out_res->cancelled = true;
                ie_set_err(err_buf, err_cap, "image edit cancelled at step %d/%d",
                           s, sched.active_steps);
                rc = TRIPI_IMGEDIT_ERR_CANCELLED;
                goto cleanup;
            }
            int32_t step_idx = sched.start_index + s;
            float sigma_curr = sched.sigmas[step_idx];

            if (backend->denoise_step(z_curr, lc, lh, lw, sigma_curr, step_idx,
                                      sched.total_steps, req->prompt,
                                      model_pred, backend->ctx, err_buf, err_cap) != 0) {
                if (err_buf && !err_buf[0]) ie_set_err(err_buf, err_cap, "denoiser callback failed");
                rc = TRIPI_IMGEDIT_ERR_BACKEND;
                goto cleanup;
            }

            rc = tripi_image_schedule_step(&sched, step_idx, z_curr, model_pred,
                                           lat_elems, z_pred);
            if (rc != TRIPI_IMGEDIT_OK) goto cleanup;

            rc = tripi_image_latent_forward_noise(&sched, step_idx + 1, z_orig, eps,
                                                  lat_elems, z_orig_t);
            if (rc != TRIPI_IMGEDIT_OK) goto cleanup;

            rc = tripi_image_latent_blend(z_orig_t, z_pred, mask.latent_mask,
                                          lc, lh, lw, z_next);
            if (rc != TRIPI_IMGEDIT_OK) goto cleanup;

            memcpy(z_curr, z_next, lat_elems * sizeof(float));
            out_res->steps_executed++;

            if (opts.on_progress) {
                opts.on_progress(vi, s + 1, sched.active_steps, sched.sigmas[step_idx + 1],
                                 opts.progress_user);
            }
            if (ie_is_cancelled(&opts)) {
                out_res->cancelled = true;
                ie_set_err(err_buf, err_cap, "image edit cancelled after step %d/%d",
                           s + 1, sched.active_steps);
                rc = TRIPI_IMGEDIT_ERR_CANCELLED;
                goto cleanup;
            }
        }

        /* Denormalize latents & decode through VAE decoder */
        if (backend->use_latent_norm) {
            rc = tripi_image_latent_denormalize(z_curr, z_raw, lc, lh, lw, &backend->latent_norm);
            if (rc != TRIPI_IMGEDIT_OK) goto cleanup;
        } else {
            memcpy(z_raw, z_curr, lat_elems * sizeof(float));
        }

        if (backend->vae_decode(z_raw, lw, lh, out_chw, aw, ah, backend->ctx, err_buf, err_cap) != 0) {
            if (err_buf && !err_buf[0]) ie_set_err(err_buf, err_cap, "VAE decoder callback failed");
            rc = TRIPI_IMGEDIT_ERR_BACKEND;
            goto cleanup;
        }

        size_t rgb_bytes = (size_t)aw * (size_t)ah * 3u;
        uint8_t *rgb_u8 = (uint8_t *)malloc(rgb_bytes);
        if (!rgb_u8) {
            ie_set_err(err_buf, err_cap, "OOM allocating decoded output RGB buffer");
            rc = TRIPI_IMGEDIT_ERR_OOM;
            goto cleanup;
        }
        tripi_image_chw_f32_to_rgb_u8(out_chw, aw, ah, rgb_u8);

        /* Optional exact unmasked pixel preservation for masked edits */
        if (has_mask && lim.preserve_unmasked_pixels) {
            size_t n_px = (size_t)aw * (size_t)ah;
            for (size_t i = 0; i < n_px; i++) {
                float pm = mask.pixel_mask[i];
                if (pm <= 0.0f) {
                    rgb_u8[i * 3u + 0u] = aligned_img.rgba[i * 4u + 0u];
                    rgb_u8[i * 3u + 1u] = aligned_img.rgba[i * 4u + 1u];
                    rgb_u8[i * 3u + 2u] = aligned_img.rgba[i * 4u + 2u];
                } else if (pm < 1.0f) {
                    for (int c = 0; c < 3; c++) {
                        float blended = (1.0f - pm) * (float)aligned_img.rgba[i * 4u + (size_t)c] +
                                        pm * (float)rgb_u8[i * 3u + (size_t)c];
                        int iv = (int)(blended + 0.5f);
                        if (iv < 0) iv = 0;
                        if (iv > 255) iv = 255;
                        rgb_u8[i * 3u + (size_t)c] = (uint8_t)iv;
                    }
                }
            }
        }

        uint8_t *png_buf = NULL;
        size_t   png_len = 0u;
        if (tripi_png_encode_mem(rgb_u8, aw, ah, 3, &png_buf, &png_len) != 0 ||
            !png_buf || png_len == 0u) {
            free(rgb_u8);
            free(png_buf);
            ie_set_err(err_buf, err_cap, "PNG encoding failed");
            rc = TRIPI_IMGEDIT_ERR_BACKEND;
            goto cleanup;
        }

        TriPiImageEditVariant *v = &out_res->variants[vi];
        v->png_bytes    = png_buf;
        v->png_len      = png_len;
        v->rgb_u8       = rgb_u8;
        v->width        = aw;
        v->height       = ah;
        v->variant_seed = vseed;
        tripi_sha256_bytes_hex(png_buf, png_len, v->png_sha256);

        if (opts.capture_final_latents) {
            v->final_latents = (float *)malloc(lat_elems * sizeof(float));
            if (!v->final_latents) {
                ie_set_err(err_buf, err_cap, "OOM capturing final latents");
                rc = TRIPI_IMGEDIT_ERR_OOM;
                goto cleanup;
            }
            memcpy(v->final_latents, z_curr, lat_elems * sizeof(float));
            v->final_latent_elems = lat_elems;
        }
        out_res->variants_completed = vi + 1;
    }

    rc = TRIPI_IMGEDIT_OK;

cleanup:
    free(src_chw);
    free(out_chw);
    free(z_raw);
    free(z_orig);
    free(eps);
    free(z_curr);
    free(z_orig_t);
    free(z_pred);
    free(model_pred);
    free(z_next);
    tripi_image_buf_free(&raw_img);
    tripi_image_buf_free(&src_img);
    tripi_image_buf_free(&raw_mask);
    tripi_image_buf_free(&src_mask);
    tripi_image_buf_free(&aligned_img);
    tripi_image_mask_free(&mask);

    if (rc != TRIPI_IMGEDIT_OK) {
        /* Preserve diagnostics (family, mode, steps_executed, cancelled, mem_estimate)
         * while releasing any partially allocated variant buffers so there are zero leaks. */
        for (int i = 0; i < TRIPI_IMGEDIT_MAX_N; i++) {
            free(out_res->variants[i].png_bytes);     out_res->variants[i].png_bytes = NULL;
            free(out_res->variants[i].rgb_u8);        out_res->variants[i].rgb_u8 = NULL;
            free(out_res->variants[i].final_latents); out_res->variants[i].final_latents = NULL;
            out_res->variants[i].png_len = 0u;
            out_res->variants[i].final_latent_elems = 0u;
        }
        out_res->variants_completed = 0;
    }
    return rc;
}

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
                                                      char *err_buf, size_t err_cap) {
    if (out_artifact_count) *out_artifact_count = 0u;
    if (!res || !out_json || res->variants_completed <= 0 ||
        res->variants_completed > TRIPI_IMGEDIT_MAX_N) {
        ie_set_err(err_buf, err_cap, "invalid image edit result for response delivery");
        return TRIPI_IMGEDIT_ERR_INVALID_ARG;
    }

    int64_t ts = (created_at > 0) ? created_at : (int64_t)time(NULL);

    if (response_format == TRIPI_IMG_RESP_FMT_B64_JSON) {
        tripi_jb_printf(out_json, "{\"created\":%" PRId64 ",\"data\":[", ts);
        for (int32_t i = 0; i < res->variants_completed; i++) {
            const TriPiImageEditVariant *v = &res->variants[i];
            if (!v->png_bytes || v->png_len == 0u) {
                ie_set_err(err_buf, err_cap, "missing PNG payload for variant %d", i);
                return TRIPI_IMGEDIT_ERR_INVALID_ARG;
            }
            size_t b64_len = 0u;
            char *b64 = tripi_base64_encode(v->png_bytes, v->png_len, &b64_len);
            if (!b64) {
                ie_set_err(err_buf, err_cap, "OOM encoding base64 image");
                return TRIPI_IMGEDIT_ERR_OOM;
            }
            if (i > 0) tripi_jb_putc(out_json, ',');
            tripi_jb_puts(out_json, "{\"b64_json\":\"");
            tripi_jb_raw(out_json, b64, b64_len);
            tripi_jb_puts(out_json, "\"}");
            free(b64);
        }
        tripi_jb_putc(out_json, ']');
    } else if (response_format == TRIPI_IMG_RESP_FMT_URL) {
        if (!artifact_store) {
            ie_set_err(err_buf, err_cap,
                       "response_format='url' requires an active D4 TriPiArtifactStore");
            return TRIPI_IMGEDIT_ERR_ARTIFACT;
        }
        TriPiArtifactInfo infos[TRIPI_IMGEDIT_MAX_N];
        memset(infos, 0, sizeof(infos));
        int32_t published = 0;

        for (int32_t i = 0; i < res->variants_completed; i++) {
            const TriPiImageEditVariant *v = &res->variants[i];
            TriPiArtError arc = tripi_artifact_publish_image(
                artifact_store, principal,
                v->png_bytes, v->png_len, "image/png",
                v->width, v->height, url_ttl_sec_override,
                &infos[i], err_buf, err_cap);
            if (arc != TRIPI_ART_OK) {
                /* Best-effort rollback of previously published variants in this request */
                for (int32_t j = 0; j < published; j++) {
                    (void)tripi_artifact_delete(artifact_store, principal,
                                                infos[j].artifact_id, NULL, 0u);
                }
                return TRIPI_IMGEDIT_ERR_ARTIFACT;
            }
            published++;
        }

        int64_t created_ts = (infos[0].created_at > 0) ? infos[0].created_at : ts;
        tripi_jb_printf(out_json, "{\"created\":%" PRId64 ",\"data\":[", created_ts);
        for (int32_t i = 0; i < published; i++) {
            if (i > 0) tripi_jb_putc(out_json, ',');
            tripi_jb_puts(out_json, "{\"url\":");
            tripi_jb_cstr(out_json, infos[i].download_url);
            tripi_jb_puts(out_json, ",\"artifact_id\":");
            tripi_jb_cstr(out_json, infos[i].artifact_id);
            tripi_jb_puts(out_json, ",\"content_type\":");
            tripi_jb_cstr(out_json, infos[i].content_type);
            tripi_jb_puts(out_json, ",\"sha256\":");
            tripi_jb_cstr(out_json, infos[i].sha256_hex);
            tripi_jb_printf(out_json, ",\"bytes\":%" PRIu64, infos[i].size_bytes);
            if (infos[i].expires_at > 0) {
                tripi_jb_printf(out_json, ",\"expires_at\":%" PRId64, infos[i].expires_at);
            } else {
                tripi_jb_puts(out_json, ",\"expires_at\":null");
            }
            if (infos[i].image_width > 0 && infos[i].image_height > 0) {
                tripi_jb_printf(out_json, ",\"width\":%d,\"height\":%d",
                                infos[i].image_width, infos[i].image_height);
            }
            tripi_jb_putc(out_json, '}');
        }
        tripi_jb_putc(out_json, ']');

        if (out_artifacts && out_artifacts_cap > 0u) {
            size_t copy_n = (size_t)published;
            if (copy_n > out_artifacts_cap) copy_n = out_artifacts_cap;
            for (size_t i = 0; i < copy_n; i++) out_artifacts[i] = infos[i];
        }
        if (out_artifact_count) *out_artifact_count = (size_t)published;
    } else {
        ie_set_err(err_buf, err_cap, "unsupported response_format enum %d", (int)response_format);
        return TRIPI_IMGEDIT_ERR_INVALID_ARG;
    }

    if (include_tripi_stats) {
        tripi_jb_puts(out_json, ",\"tripi_stats\":{\"family\":");
        tripi_jb_cstr(out_json, tripi_image_family_str(res->family));
        tripi_jb_puts(out_json, ",\"edit_mode\":");
        tripi_jb_cstr(out_json, tripi_image_edit_mode_str(res->effective_mode));
        tripi_jb_puts(out_json, ",\"mask_class\":");
        tripi_jb_cstr(out_json, tripi_image_mask_class_str(res->mask_stats.mask_class));
        tripi_jb_printf(out_json,
                        ",\"aligned_width\":%d,\"aligned_height\":%d"
                        ",\"steps_executed\":%d,\"variants\":%d"
                        ",\"estimated_peak_bytes\":%" PRIu64 "}",
                        res->geometry.aligned_w, res->geometry.aligned_h,
                        res->steps_executed, res->variants_completed,
                        res->mem_estimate.total_peak_bytes);
    }
    tripi_jb_putc(out_json, '}');
    return TRIPI_IMGEDIT_OK;
}

/* ============================================================================
 * Real Anima (Wan 2.1 VAE + Cosmos DiT) & Ideogram 4 (FLUX.2 VAE + DiT)
 * Callback Adapters & Thread-Safe Backend Registry
 * ============================================================================ */

void tripi_image_edit_anima_ctx_init(TriPiImageEditAnimaCtx *ctx) {
    if (!ctx) return;
    memset(ctx, 0, sizeof(*ctx));
    ctx->ctx_len   = 512;
    ctx->ctx_dim   = 1024;
    ctx->cfg_scale = 4.5f;
}

void tripi_image_edit_anima_ctx_free_cache(TriPiImageEditAnimaCtx *ctx) {
    if (!ctx) return;
    free(ctx->cached_prompt);
    free(ctx->cached_cond);
    ctx->cached_prompt = NULL;
    ctx->cached_cond   = NULL;
    ctx->cached_elems  = 0u;
}

static int ie_anima_vae_encode_cb(const float *rgb_chw_f32, int32_t w, int32_t h,
                                  float *out_latents, int32_t lat_w, int32_t lat_h,
                                  void *vctx, char *err_buf, size_t err_cap) {
    TriPiImageEditAnimaCtx *ctx = (TriPiImageEditAnimaCtx *)vctx;
    if (!ctx || !ctx->vae || !ctx->vae_encode) {
        ie_set_err(err_buf, err_cap, "Anima Wan 2.1 VAE encoder callback not bound");
        return -1;
    }
    if (lat_w * 8 != w || lat_h * 8 != h) {
        ie_set_err(err_buf, err_cap, "Anima VAE latent grid mismatch (%dx%d vs %dx%d)",
                   lat_w, lat_h, w, h);
        return -1;
    }
    /* Return raw posterior mean mu; tripi_image_edit_execute applies exact WAN_LATENTS_MEAN/STD */
    return ctx->vae_encode(ctx->vae, rgb_chw_f32, h, w, false, ctx->vae_tiling,
                           out_latents, err_buf, err_cap);
}

static int ie_anima_denoise_step_cb(const float *z_curr, int32_t channels,
                                    int32_t lat_h, int32_t lat_w,
                                    float sigma, int32_t step_idx, int32_t total_steps,
                                    const char *prompt,
                                    float *out_pred, void *vctx,
                                    char *err_buf, size_t err_cap) {
    (void)step_idx; (void)total_steps;
    TriPiImageEditAnimaCtx *ctx = (TriPiImageEditAnimaCtx *)vctx;
    if (!ctx || !ctx->dit || !ctx->dit_forward) {
        ie_set_err(err_buf, err_cap, "Anima Cosmos DiT forward callback not bound");
        return -1;
    }
    if (channels != 16 || lat_h <= 0 || lat_w <= 0) {
        ie_set_err(err_buf, err_cap, "invalid Anima DiT latent shape [%d,%d,%d]",
                   channels, lat_h, lat_w);
        return -1;
    }

    int ctx_len = (ctx->ctx_len > 0) ? ctx->ctx_len : 512;
    int ctx_dim = (ctx->ctx_dim > 0) ? ctx->ctx_dim : 1024;
    size_t emb_elems = (size_t)ctx_len * (size_t)ctx_dim;

    const float *cond_ptr = ctx->cond_embeds;
    if (!cond_ptr && ctx->text_enc && ctx->text_encode) {
        const char *pstr = prompt ? prompt : "";
        bool cache_hit = (ctx->cached_cond != NULL && ctx->cached_elems == emb_elems &&
                          ctx->cached_prompt != NULL && strcmp(ctx->cached_prompt, pstr) == 0);
        if (!cache_hit) {
            float *nb = (float *)calloc(emb_elems, sizeof(float));
            size_t plen = strlen(pstr);
            char *np = (char *)malloc(plen + 1u);
            if (!nb || !np) {
                free(nb);
                free(np);
                ie_set_err(err_buf, err_cap, "OOM allocating Anima prompt embedding buffer");
                return -1;
            }
            memcpy(np, pstr, plen + 1u);
            if (ctx->text_encode(ctx->text_enc, pstr, nb, NULL, err_buf, err_cap) != 0) {
                free(nb);
                free(np);
                return -1;
            }
            free(ctx->cached_cond);
            free(ctx->cached_prompt);
            ctx->cached_cond   = nb;
            ctx->cached_prompt = np;
            ctx->cached_elems  = emb_elems;
        }
        cond_ptr = ctx->cached_cond;
    }

    if (!cond_ptr && prompt && prompt[0] != '\0') {
        ie_set_err(err_buf, err_cap,
                   "Anima prompt-conditioned edits require text encoder or conditioning embeddings");
        return -1;
    }

    bool do_cfg = (ctx->cfg_scale > 1.0f);
    int B = do_cfg ? 2 : 1;
    size_t lat_elems = (size_t)channels * (size_t)lat_h * (size_t)lat_w;

    float *lat_b = (float *)malloc((size_t)B * lat_elems * sizeof(float));
    float *vel_b = (float *)malloc((size_t)B * lat_elems * sizeof(float));
    float *emb_b = (float *)calloc((size_t)B * emb_elems, sizeof(float));
    if (!lat_b || !vel_b || !emb_b) {
        free(lat_b); free(vel_b); free(emb_b);
        ie_set_err(err_buf, err_cap, "OOM allocating Anima DiT CFG buffers");
        return -1;
    }

    memcpy(lat_b, z_curr, lat_elems * sizeof(float));
    if (do_cfg) memcpy(lat_b + lat_elems, z_curr, lat_elems * sizeof(float));
    if (cond_ptr) memcpy(emb_b, cond_ptr, emb_elems * sizeof(float));
    if (do_cfg && ctx->uncond_embeds) {
        memcpy(emb_b + emb_elems, ctx->uncond_embeds, emb_elems * sizeof(float));
    }

    int rc = ctx->dit_forward(ctx->dit, lat_b, B, lat_h, lat_w, sigma, emb_b, ctx_len, vel_b);
    if (rc == 0) {
        if (do_cfg) {
            const float *v_cond = vel_b;
            const float *v_unc  = vel_b + lat_elems;
            float cfg = ctx->cfg_scale;
            for (size_t i = 0; i < lat_elems; i++) {
                out_pred[i] = v_unc[i] + cfg * (v_cond[i] - v_unc[i]);
            }
        } else {
            memcpy(out_pred, vel_b, lat_elems * sizeof(float));
        }
    } else {
        ie_set_err(err_buf, err_cap, "Anima Cosmos DiT forward failed at sigma=%.4f", (double)sigma);
    }

    free(lat_b);
    free(vel_b);
    free(emb_b);
    return rc;
}

static int ie_anima_vae_decode_cb(const float *latents, int32_t lat_w, int32_t lat_h,
                                  float *out_rgb_chw_f32, int32_t w, int32_t h,
                                  void *vctx, char *err_buf, size_t err_cap) {
    TriPiImageEditAnimaCtx *ctx = (TriPiImageEditAnimaCtx *)vctx;
    if (!ctx || !ctx->vae || !ctx->vae_decode) {
        ie_set_err(err_buf, err_cap, "Anima Wan 2.1 VAE decoder callback not bound");
        return -1;
    }
    if (lat_w * 8 != w || lat_h * 8 != h) {
        ie_set_err(err_buf, err_cap, "Anima VAE decode geometry mismatch (%dx%d vs %dx%d)",
                   lat_w, lat_h, w, h);
        return -1;
    }
    /* tripi_image_edit_execute already denormalized latents -> pass unscale_latents=false */
    return ctx->vae_decode(ctx->vae, latents, lat_h, lat_w, false, ctx->vae_tiling,
                           out_rgb_chw_f32, NULL, err_buf, err_cap);
}

TriPiImageEditError tripi_image_edit_backend_init_anima(TriPiImageEditAnimaCtx *ctx,
                                                        TriPiImageEditBackend *out_backend,
                                                        char *err_buf, size_t err_cap) {
    if (!ctx || !out_backend) {
        ie_set_err(err_buf, err_cap, "invalid arguments to tripi_image_edit_backend_init_anima");
        return TRIPI_IMGEDIT_ERR_INVALID_ARG;
    }
    memset(out_backend, 0, sizeof(*out_backend));
    out_backend->family            = TRIPI_IMG_FAMILY_ANIMA;
    out_backend->mode              = TRIPI_IMG_EDIT_MODE_MASKED_LATENT_BLEND;
    out_backend->encoder_ready     = (ctx->vae != NULL && ctx->vae_has_encoder != NULL &&
                                      ctx->vae_has_encoder(ctx->vae));
    out_backend->latent_channels   = 16;
    out_backend->vae_spatial_scale = 8;
    out_backend->use_latent_norm   = true;
    tripi_image_latent_norm_wan21(&out_backend->latent_norm);
    out_backend->vae_encode        = ie_anima_vae_encode_cb;
    out_backend->denoise_step      = ie_anima_denoise_step_cb;
    out_backend->vae_decode        = ie_anima_vae_decode_cb;
    out_backend->ctx               = ctx;
    return TRIPI_IMGEDIT_OK;
}

void tripi_image_edit_ideogram4_ctx_init(TriPiImageEditIdeogram4Ctx *ctx) {
    if (!ctx) return;
    memset(ctx, 0, sizeof(*ctx));
    ctx->ae_channels    = 32;
    ctx->patch_size     = 2;
    ctx->guidance_scale = 7.0f;
}

static int ie_i4_vae_encode_cb(const float *rgb_chw_f32, int32_t w, int32_t h,
                               float *out_latents, int32_t lat_w, int32_t lat_h,
                               void *vctx, char *err_buf, size_t err_cap) {
    TriPiImageEditIdeogram4Ctx *ctx = (TriPiImageEditIdeogram4Ctx *)vctx;
    if (!ctx || !ctx->vae || !ctx->vae_encode) {
        ie_set_err(err_buf, err_cap, "Ideogram 4 FLUX.2 VAE encoder callback not bound");
        return -1;
    }
    if (lat_w * 8 != w || lat_h * 8 != h) {
        ie_set_err(err_buf, err_cap, "FLUX.2 VAE encode geometry mismatch (%dx%d vs %dx%d)",
                   lat_w, lat_h, w, h);
        return -1;
    }
    int ae_ch = (ctx->ae_channels > 0) ? ctx->ae_channels : 32;
    size_t n = (size_t)ae_ch * (size_t)lat_h * (size_t)lat_w;
    float *raw = (float *)malloc(n * sizeof(float));
    if (!raw) {
        ie_set_err(err_buf, err_cap, "OOM allocating FLUX.2 VAE raw latent buffer");
        return -1;
    }
    int rc = ctx->vae_encode(ctx->vae, rgb_chw_f32, h, w, raw, err_buf, err_cap);
    if (rc == 0) {
        if (ctx->vae_norm_chw) {
            rc = ctx->vae_norm_chw(ctx->vae, raw, lat_h, lat_w, out_latents);
            if (rc != 0) ie_set_err(err_buf, err_cap, "FLUX.2 2x2-patched BN latent normalization failed");
        } else {
            memcpy(out_latents, raw, n * sizeof(float));
        }
    }
    free(raw);
    return rc;
}

static int ie_i4_denoise_step_cb(const float *z_curr, int32_t channels,
                                 int32_t lat_h, int32_t lat_w,
                                 float sigma, int32_t step_idx, int32_t total_steps,
                                 const char *prompt,
                                 float *out_pred, void *vctx,
                                 char *err_buf, size_t err_cap) {
    (void)step_idx; (void)total_steps;
    TriPiImageEditIdeogram4Ctx *ctx = (TriPiImageEditIdeogram4Ctx *)vctx;
    if (!ctx || !ctx->cond_dit || !ctx->dit_forward || !ctx->patchify || !ctx->unpatchify || !ctx->build_meta) {
        ie_set_err(err_buf, err_cap, "Ideogram 4 DiT forward callbacks not bound");
        return -1;
    }
    int ps = (ctx->patch_size > 0) ? ctx->patch_size : 2;
    if (channels <= 0 || (lat_h % ps) != 0 || (lat_w % ps) != 0) {
        ie_set_err(err_buf, err_cap, "Ideogram 4 latent dims (%dx%d) not divisible by patch_size=%d",
                   lat_h, lat_w, ps);
        return -1;
    }

    int grid_h = lat_h / ps;
    int grid_w = lat_w / ps;
    int num_img = grid_h * grid_w;
    int IC = channels * ps * ps;
    int n_txt = (ctx->text_features && ctx->num_text_tokens > 0 && ctx->llm_features_dim > 0)
                ? ctx->num_text_tokens : 0;
    if (prompt && prompt[0] != '\0' && n_txt == 0) {
        ie_set_err(err_buf, err_cap,
                   "Ideogram 4 prompt-conditioned edits require text encoder features");
        return -1;
    }
    int total_seq = n_txt + num_img;

    int32_t *pos_ids = (int32_t *)calloc((size_t)total_seq * 3u, sizeof(int32_t));
    int32_t *seg_ids = (int32_t *)calloc((size_t)total_seq, sizeof(int32_t));
    int32_t *indic   = (int32_t *)calloc((size_t)total_seq, sizeof(int32_t));
    float   *z_tok   = (float *)malloc((size_t)num_img * (size_t)IC * sizeof(float));
    float   *pos_x   = (float *)calloc((size_t)total_seq * (size_t)IC, sizeof(float));
    float   *pos_out = (float *)malloc((size_t)total_seq * (size_t)IC * sizeof(float));
    float   *neg_v   = (float *)malloc((size_t)num_img * (size_t)IC * sizeof(float));
    float   *comb_v  = (float *)malloc((size_t)num_img * (size_t)IC * sizeof(float));
    float   *full_llm = NULL;
    if (n_txt > 0) {
        full_llm = (float *)calloc((size_t)total_seq * (size_t)ctx->llm_features_dim, sizeof(float));
    }

    if (!pos_ids || !seg_ids || !indic || !z_tok || !pos_x || !pos_out || !neg_v || !comb_v ||
        (n_txt > 0 && !full_llm)) {
        free(pos_ids); free(seg_ids); free(indic); free(z_tok);
        free(pos_x); free(pos_out); free(neg_v); free(comb_v); free(full_llm);
        ie_set_err(err_buf, err_cap, "OOM allocating Ideogram 4 DiT step buffers");
        return -1;
    }

    ctx->build_meta(n_txt, grid_h, grid_w, pos_ids, seg_ids, indic);
    ctx->patchify(z_curr, channels, grid_h, grid_w, ps, z_tok);
    memcpy(pos_x + (size_t)n_txt * (size_t)IC, z_tok, (size_t)num_img * (size_t)IC * sizeof(float));
    if (full_llm) {
        memcpy(full_llm, ctx->text_features,
               (size_t)n_txt * (size_t)ctx->llm_features_dim * sizeof(float));
    }

    /* Map FlowMatch sigma in [1->0] to Ideogram 4 flow time t_i4 = 1 - sigma in [0->1].
     * Because z(t_i4) = t_i4 * z_orig + (1 - t_i4) * eps = (1 - sigma) * z_orig + sigma * eps,
     * v_fm = dz/dsigma = -dz/dt_i4 = -v_i4. */
    float t_i4 = 1.0f - sigma;
    if (t_i4 < 1e-4f) t_i4 = 1e-4f;
    if (t_i4 > 1.0f - 1e-4f) t_i4 = 1.0f - 1e-4f;

    int rc = ctx->dit_forward(ctx->cond_dit, full_llm, pos_x, total_seq, t_i4,
                              pos_ids, seg_ids, indic, pos_out);
    if (rc == 0) {
        const float *pos_v = pos_out + (size_t)n_txt * (size_t)IC;
        size_t n_elems = (size_t)num_img * (size_t)IC;
        if (ctx->guidance_scale > 1.0f && n_txt > 0) {
            const void *unc_dit = ctx->uncond_dit ? ctx->uncond_dit : ctx->cond_dit;
            rc = ctx->dit_forward(unc_dit, NULL, z_tok, num_img, t_i4,
                                  pos_ids + (size_t)n_txt * 3u,
                                  seg_ids + n_txt,
                                  indic + n_txt,
                                  neg_v);
            if (rc == 0) {
                float gw = ctx->guidance_scale;
                float wn = 1.0f - gw;
                for (size_t i = 0; i < n_elems; i++) {
                    comb_v[i] = -(gw * pos_v[i] + wn * neg_v[i]);
                }
            }
        } else {
            for (size_t i = 0; i < n_elems; i++) comb_v[i] = -pos_v[i];
        }
    }

    if (rc == 0) {
        ctx->unpatchify(comb_v, channels, grid_h, grid_w, ps, false, out_pred);
    } else {
        ie_set_err(err_buf, err_cap, "Ideogram 4 DiT forward failed at t=%.4f", (double)t_i4);
    }

    free(pos_ids); free(seg_ids); free(indic); free(z_tok);
    free(pos_x); free(pos_out); free(neg_v); free(comb_v); free(full_llm);
    return rc;
}

static int ie_i4_vae_decode_cb(const float *latents, int32_t lat_w, int32_t lat_h,
                               float *out_rgb_chw_f32, int32_t w, int32_t h,
                               void *vctx, char *err_buf, size_t err_cap) {
    TriPiImageEditIdeogram4Ctx *ctx = (TriPiImageEditIdeogram4Ctx *)vctx;
    if (!ctx || !ctx->vae || !ctx->vae_decode) {
        ie_set_err(err_buf, err_cap, "Ideogram 4 FLUX.2 VAE decoder callback not bound");
        return -1;
    }
    if (lat_w * 8 != w || lat_h * 8 != h) {
        ie_set_err(err_buf, err_cap, "FLUX.2 VAE decode geometry mismatch (%dx%d vs %dx%d)",
                   lat_w, lat_h, w, h);
        return -1;
    }
    int ae_ch = (ctx->ae_channels > 0) ? ctx->ae_channels : 32;
    size_t n = (size_t)ae_ch * (size_t)lat_h * (size_t)lat_w;
    float *denorm = (float *)malloc(n * sizeof(float));
    if (!denorm) {
        ie_set_err(err_buf, err_cap, "OOM allocating FLUX.2 VAE denorm latent buffer");
        return -1;
    }
    int rc = 0;
    if (ctx->vae_denorm_chw) {
        rc = ctx->vae_denorm_chw(ctx->vae, latents, lat_h, lat_w, denorm);
        if (rc != 0) ie_set_err(err_buf, err_cap, "FLUX.2 2x2-patched BN latent denormalization failed");
    } else {
        memcpy(denorm, latents, n * sizeof(float));
    }
    if (rc == 0) {
        rc = ctx->vae_decode(ctx->vae, denorm, lat_h, lat_w, out_rgb_chw_f32, NULL, err_buf, err_cap);
    }
    free(denorm);
    return rc;
}

TriPiImageEditError tripi_image_edit_backend_init_ideogram4(TriPiImageEditIdeogram4Ctx *ctx,
                                                            TriPiImageEditBackend *out_backend,
                                                            char *err_buf, size_t err_cap) {
    if (!ctx || !out_backend) {
        ie_set_err(err_buf, err_cap, "invalid arguments to tripi_image_edit_backend_init_ideogram4");
        return TRIPI_IMGEDIT_ERR_INVALID_ARG;
    }
    memset(out_backend, 0, sizeof(*out_backend));
    out_backend->family            = TRIPI_IMG_FAMILY_IDEOGRAM4;
    out_backend->mode              = TRIPI_IMG_EDIT_MODE_MASKED_LATENT_BLEND;
    out_backend->encoder_ready     = (ctx->vae != NULL && ctx->vae_has_encoder != NULL &&
                                      ctx->vae_has_encoder(ctx->vae));
    out_backend->latent_channels   = (ctx->ae_channels > 0) ? ctx->ae_channels : 32;
    out_backend->vae_spatial_scale = 8;
    /* 2x2-patched 128-ch BN is handled inside ie_i4_vae_encode_cb / ie_i4_vae_decode_cb */
    out_backend->use_latent_norm   = false;
    out_backend->vae_encode        = ie_i4_vae_encode_cb;
    out_backend->denoise_step      = ie_i4_denoise_step_cb;
    out_backend->vae_decode        = ie_i4_vae_decode_cb;
    out_backend->ctx               = ctx;
    return TRIPI_IMGEDIT_OK;
}

typedef struct {
    bool                  used;
    bool                  is_default;
    char                  model_id[TRIPI_ART_MODEL_ID_MAX + 1u];
    TriPiImageEditBackend backend;
} IeRegEntry;

struct TriPiImageEditRegistry {
    pthread_mutex_t mu;
    IeRegEntry      entries[TRIPI_IMGEDIT_REGISTRY_MAX];
};

TriPiImageEditRegistry *tripi_image_edit_registry_create(void) {
    TriPiImageEditRegistry *reg = (TriPiImageEditRegistry *)calloc(1u, sizeof(*reg));
    if (!reg) return NULL;
    if (pthread_mutex_init(&reg->mu, NULL) != 0) {
        free(reg);
        return NULL;
    }
    return reg;
}

void tripi_image_edit_registry_destroy(TriPiImageEditRegistry *reg) {
    if (!reg) return;
    pthread_mutex_destroy(&reg->mu);
    free(reg);
}

TriPiImageEditError tripi_image_edit_registry_register(TriPiImageEditRegistry *reg,
                                                       const char *model_id,
                                                       const TriPiImageEditBackend *backend,
                                                       bool is_default) {
    if (!reg || !model_id || !model_id[0] || strlen(model_id) > TRIPI_ART_MODEL_ID_MAX || !backend) {
        return TRIPI_IMGEDIT_ERR_INVALID_ARG;
    }
    pthread_mutex_lock(&reg->mu);

    if (is_default) {
        for (size_t i = 0; i < TRIPI_IMGEDIT_REGISTRY_MAX; i++) {
            reg->entries[i].is_default = false;
        }
    }

    size_t slot = TRIPI_IMGEDIT_REGISTRY_MAX;
    for (size_t i = 0; i < TRIPI_IMGEDIT_REGISTRY_MAX; i++) {
        if (reg->entries[i].used && ie_ascii_ieq(reg->entries[i].model_id, model_id)) {
            slot = i;
            break;
        }
    }
    if (slot == TRIPI_IMGEDIT_REGISTRY_MAX) {
        for (size_t i = 0; i < TRIPI_IMGEDIT_REGISTRY_MAX; i++) {
            if (!reg->entries[i].used) {
                slot = i;
                break;
            }
        }
    }
    if (slot == TRIPI_IMGEDIT_REGISTRY_MAX) {
        pthread_mutex_unlock(&reg->mu);
        return TRIPI_IMGEDIT_ERR_OOM;
    }

    reg->entries[slot].used       = true;
    reg->entries[slot].is_default = is_default;
    (void)snprintf(reg->entries[slot].model_id, sizeof(reg->entries[slot].model_id), "%s", model_id);
    reg->entries[slot].backend    = *backend;

    pthread_mutex_unlock(&reg->mu);
    return TRIPI_IMGEDIT_OK;
}

TriPiImageEditError tripi_image_edit_registry_unregister(TriPiImageEditRegistry *reg,
                                                         const char *model_id) {
    if (!reg || !model_id || !model_id[0]) return TRIPI_IMGEDIT_ERR_INVALID_ARG;
    pthread_mutex_lock(&reg->mu);
    for (size_t i = 0; i < TRIPI_IMGEDIT_REGISTRY_MAX; i++) {
        if (reg->entries[i].used && ie_ascii_ieq(reg->entries[i].model_id, model_id)) {
            memset(&reg->entries[i], 0, sizeof(reg->entries[i]));
            pthread_mutex_unlock(&reg->mu);
            return TRIPI_IMGEDIT_OK;
        }
    }
    pthread_mutex_unlock(&reg->mu);
    return TRIPI_IMGEDIT_ERR_INVALID_ARG;
}

bool tripi_image_edit_registry_resolve(const TriPiImageEditRegistry *reg_in,
                                       const char *model_id_opt,
                                       TriPiImageEditBackend *out_backend) {
    if (!reg_in || !out_backend) return false;
    TriPiImageEditRegistry *reg = (TriPiImageEditRegistry *)(uintptr_t)reg_in;
    pthread_mutex_lock(&reg->mu);

    bool found = false;
    if (model_id_opt && model_id_opt[0]) {
        /* 1. Exact (case-insensitive) model_id match */
        for (size_t i = 0; i < TRIPI_IMGEDIT_REGISTRY_MAX; i++) {
            if (reg->entries[i].used && ie_ascii_ieq(reg->entries[i].model_id, model_id_opt)) {
                *out_backend = reg->entries[i].backend;
                found = true;
                break;
            }
        }
        /* 2. Family-name match (e.g. "anima-gem-2.9b" -> registered TRIPI_IMG_FAMILY_ANIMA) */
        if (!found) {
            TriPiImageFamily fam = tripi_image_edit_family_from_name(model_id_opt);
            if (fam != TRIPI_IMG_FAMILY_UNKNOWN) {
                for (size_t i = 0; i < TRIPI_IMGEDIT_REGISTRY_MAX; i++) {
                    if (reg->entries[i].used && reg->entries[i].backend.family == fam) {
                        *out_backend = reg->entries[i].backend;
                        found = true;
                        break;
                    }
                }
            }
        }
    } else {
        /* Empty model_id: prefer explicit default, else first registered backend */
        size_t first = TRIPI_IMGEDIT_REGISTRY_MAX;
        for (size_t i = 0; i < TRIPI_IMGEDIT_REGISTRY_MAX; i++) {
            if (!reg->entries[i].used) continue;
            if (first == TRIPI_IMGEDIT_REGISTRY_MAX) first = i;
            if (reg->entries[i].is_default) {
                *out_backend = reg->entries[i].backend;
                found = true;
                break;
            }
        }
        if (!found && first < TRIPI_IMGEDIT_REGISTRY_MAX) {
            *out_backend = reg->entries[first].backend;
            found = true;
        }
    }

    pthread_mutex_unlock(&reg->mu);
    return found;
}

size_t tripi_image_edit_registry_count(const TriPiImageEditRegistry *reg_in) {
    if (!reg_in) return 0u;
    TriPiImageEditRegistry *reg = (TriPiImageEditRegistry *)(uintptr_t)reg_in;
    pthread_mutex_lock(&reg->mu);
    size_t n = 0u;
    for (size_t i = 0; i < TRIPI_IMGEDIT_REGISTRY_MAX; i++) {
        if (reg->entries[i].used) n++;
    }
    pthread_mutex_unlock(&reg->mu);
    return n;
}
