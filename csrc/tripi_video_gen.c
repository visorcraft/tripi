/*
 * tripi_video_gen.c - Short Video Generation Memory Budgeter, Temporal
 *                     Chunking, Spatial Tiling & Linlon Input-Only Guard
 *                     (Phase 10 Task X8).
 *
 * Pure C11; no process-termination calls; composes cleanly atop csrc/tripi_hash.h.
 */
#define _POSIX_C_SOURCE 200809L
#include "tripi_video_gen.h"

#include <dirent.h>
#include <errno.h>
#include <math.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define TRIPI_VIDEO_PI 3.14159265358979323846
#define TRIPI_VIDEO_PSNR_INF_CAP_DB 120.0

/* ============================================================================
 * Internal Checked Arithmetic & Helpers
 * ============================================================================ */

static void set_err(char *err, size_t err_cap, const char *fmt, ...) {
    if (!err || err_cap == 0) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err, err_cap, fmt, ap);
    va_end(ap);
}

static double monotonic_seconds(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0.0;
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static bool u64_add(uint64_t a, uint64_t b, uint64_t *out) {
    if (a > UINT64_MAX - b) return false;
    *out = a + b;
    return true;
}

static bool u64_mul(uint64_t a, uint64_t b, uint64_t *out) {
    if (a != 0u && b > UINT64_MAX / a) return false;
    *out = a * b;
    return true;
}

static bool u64_mul3(uint64_t a, uint64_t b, uint64_t c, uint64_t *out) {
    uint64_t ab = 0;
    return u64_mul(a, b, &ab) && u64_mul(ab, c, out);
}

static bool u64_mul4(uint64_t a, uint64_t b, uint64_t c, uint64_t d, uint64_t *out) {
    uint64_t abc = 0;
    return u64_mul3(a, b, c, &abc) && u64_mul(abc, d, out);
}

static bool u64_mul5(uint64_t a, uint64_t b, uint64_t c, uint64_t d, uint64_t e, uint64_t *out) {
    uint64_t abcd = 0;
    return u64_mul4(a, b, c, d, &abcd) && u64_mul(abcd, e, out);
}

static bool is_valid_sha256_hex(const char *hex) {
    if (!hex) return false;
    bool any_nonzero = false;
    for (size_t i = 0; i < 64u; i++) {
        unsigned char c = (unsigned char)hex[i];
        if (c == '\0') return false;
        bool is_hex = (c >= '0' && c <= '9') ||
                      (c >= 'a' && c <= 'f') ||
                      (c >= 'A' && c <= 'F');
        if (!is_hex) return false;
        if (c != '0') any_nonzero = true;
    }
    return hex[64] == '\0' && any_nonzero;
}

const char *tripi_video_strerror(TriPiVideoError err) {
    switch (err) {
        case TRIPI_VIDEO_OK:                            return "ok";
        case TRIPI_VIDEO_ERR_INVALID_ARG:               return "invalid argument";
        case TRIPI_VIDEO_ERR_OVERFLOW:                  return "memory budget arithmetic overflow";
        case TRIPI_VIDEO_ERR_BUDGET_EXCEEDED:           return "video job exceeds unified LPDDR5 memory ceiling";
        case TRIPI_VIDEO_ERR_OUTPUT_ENCODER_UNVERIFIED: return "Linlon VPU output encoder is unverified (input-decode-only guard)";
        case TRIPI_VIDEO_ERR_CODEC_UNSUPPORTED:         return "unsupported or disabled video codec";
        case TRIPI_VIDEO_ERR_INVALID_CHUNK_CFG:         return "invalid temporal chunk configuration";
        case TRIPI_VIDEO_ERR_INVALID_TILE_CFG:          return "invalid spatial tile configuration";
        case TRIPI_VIDEO_ERR_CANCELLED:                 return "video job cancelled";
        case TRIPI_VIDEO_ERR_BACKEND_FAILED:            return "video chunk synthesizer callback failed";
        case TRIPI_VIDEO_ERR_OOM:                       return "out of memory";
        default:                                        return "unknown video error";
    }
}

const char *tripi_video_limiting_component_name(TriPiVideoLimitingComponent c) {
    switch (c) {
        case TRIPI_VIDEO_LIMIT_NONE:        return "none";
        case TRIPI_VIDEO_LIMIT_LATENT:      return "latent_tensor";
        case TRIPI_VIDEO_LIMIT_ATTENTION:   return "attention_workspace";
        case TRIPI_VIDEO_LIMIT_ACTIVATIONS: return "peak_activations";
        case TRIPI_VIDEO_LIMIT_WEIGHTS:     return "weights_and_streaming";
        case TRIPI_VIDEO_LIMIT_RGB_RING:    return "rgb_frame_ring";
        case TRIPI_VIDEO_LIMIT_OVERFLOW:    return "arithmetic_overflow";
        default:                            return "unknown";
    }
}

/* ============================================================================
 * 1. Pre-Load Unified LPDDR5 Memory-Budget Estimator
 * ============================================================================ */

void tripi_video_model_spec_default_lowres(TriPiVideoModelSpec *spec) {
    if (!spec) return;
    memset(spec, 0, sizeof(*spec));
    snprintf(spec->model_id, sizeof(spec->model_id), "%s", "lowres-temporal-dit-prototype");
    spec->latent_channels        = 16u;
    spec->spatial_downsample     = 8u;
    spec->temporal_downsample    = 4u;
    spec->patch_t                = 1u;
    spec->patch_h                = 2u;
    spec->patch_w                = 2u;
    spec->hidden_dim             = 1536u;
    spec->n_heads                = 12u;
    spec->n_layers               = 30u;
    spec->dtype_bytes            = 2u;  /* FP16 / BF16 */
    spec->vae_peak_channels      = 256u;
    spec->resident_weights_bytes = 2560ULL * 1024ULL * 1024ULL; /* 2.5 GiB quantized/streamed resident */
    spec->streaming_buffer_bytes =  512ULL * 1024ULL * 1024ULL; /* 512 MiB layer streaming ring */
    spec->attention_flash_tiled  = true;
    spec->attention_block_q      = 128u;
}

void tripi_video_model_spec_wan21_1_3b(TriPiVideoModelSpec *spec) {
    if (!spec) return;
    memset(spec, 0, sizeof(*spec));
    snprintf(spec->model_id, sizeof(spec->model_id), "%s", "wan2.1-t2v-1.3b");
    spec->latent_channels        = 16u;
    spec->spatial_downsample     = 8u;
    spec->temporal_downsample    = 4u;
    spec->patch_t                = 1u;
    spec->patch_h                = 2u;
    spec->patch_w                = 2u;
    spec->hidden_dim             = 1536u;
    spec->n_heads                = 12u;
    spec->n_layers               = 30u;
    spec->dtype_bytes            = 2u;  /* BF16 weights in RAM */
    spec->vae_peak_channels      = 384u;
    /* Phase-sequential Stage 2 DiT BF16 resident (~2.84 GiB) + staging buffer;
     * Stage 1 UMT5-XXL (~9.3 GiB BF16 with on-demand embed lookup) is unloaded before Stage 2. */
    spec->resident_weights_bytes = 2910ULL * 1024ULL * 1024ULL;
    spec->streaming_buffer_bytes =  512ULL * 1024ULL * 1024ULL;
    spec->attention_flash_tiled  = true;
    spec->attention_block_q      = 128u;
}

void tripi_video_mem_limits_default(TriPiVideoMemLimits *limits) {
    if (!limits) return;
    memset(limits, 0, sizeof(*limits));
    limits->total_unified_ram_bytes = 32ULL * 1024ULL * 1024ULL * 1024ULL; /* 32 GiB CIX P1 profile */
    limits->os_and_service_reserve  =  8ULL * 1024ULL * 1024ULL * 1024ULL; /* 8 GiB OS/driver/LLM reserve */
    limits->hard_ceiling_bytes      =  0ULL;                                /* Derive total - reserve */
}

static uint64_t calc_causal_latent_t(uint32_t frames, uint32_t temporal_ds) {
    if (frames <= 1u) return 1ULL;
    uint64_t rem = (uint64_t)(frames - 1u);
    return 1ULL + (rem + (uint64_t)temporal_ds - 1ULL) / (uint64_t)temporal_ds;
}

TriPiVideoError tripi_video_estimate_budget(const TriPiVideoModelSpec *spec,
                                            const TriPiVideoJobRequest *req,
                                            const TriPiVideoMemLimits *limits,
                                            TriPiVideoMemBudget *out_budget,
                                            char *err,
                                            size_t err_cap) {
    if (!spec || !req || !limits || !out_budget) {
        set_err(err, err_cap, "null argument to tripi_video_estimate_budget");
        return TRIPI_VIDEO_ERR_INVALID_ARG;
    }
    memset(out_budget, 0, sizeof(*out_budget));

    /* Validate model & request invariants */
    if (spec->latent_channels == 0u || spec->spatial_downsample == 0u ||
        spec->temporal_downsample == 0u || spec->patch_t == 0u ||
        spec->patch_h == 0u || spec->patch_w == 0u ||
        spec->hidden_dim == 0u || spec->n_heads == 0u || spec->n_layers == 0u ||
        (spec->dtype_bytes != 2u && spec->dtype_bytes != 4u)) {
        set_err(err, err_cap, "invalid TriPiVideoModelSpec parameters");
        return TRIPI_VIDEO_ERR_INVALID_ARG;
    }
    if (req->width == 0u || req->height == 0u || req->n_frames == 0u) {
        set_err(err, err_cap, "video dimensions and frame count must be > 0");
        return TRIPI_VIDEO_ERR_INVALID_ARG;
    }
    if ((req->width % spec->spatial_downsample) != 0u ||
        (req->height % spec->spatial_downsample) != 0u) {
        set_err(err, err_cap, "resolution %ux%u must be divisible by spatial_downsample %u",
                req->width, req->height, spec->spatial_downsample);
        return TRIPI_VIDEO_ERR_INVALID_ARG;
    }
    if (req->temporal_window_frames > 0u &&
        req->temporal_overlap_frames >= req->temporal_window_frames) {
        set_err(err, err_cap, "temporal_overlap_frames %u >= temporal_window_frames %u",
                req->temporal_overlap_frames, req->temporal_window_frames);
        return TRIPI_VIDEO_ERR_INVALID_CHUNK_CFG;
    }

    /* Effective shared-RAM ceiling */
    uint64_t avail = 0;
    if (limits->total_unified_ram_bytes > limits->os_and_service_reserve) {
        avail = limits->total_unified_ram_bytes - limits->os_and_service_reserve;
    }
    if (limits->hard_ceiling_bytes > 0u && limits->hard_ceiling_bytes < avail) {
        avail = limits->hard_ceiling_bytes;
    }
    out_budget->available_budget_bytes = avail;

    uint32_t win_frames = (req->temporal_window_frames > 0u &&
                           req->temporal_window_frames < req->n_frames)
                              ? req->temporal_window_frames
                              : req->n_frames;

    uint64_t full_lat_t = calc_causal_latent_t(req->n_frames, spec->temporal_downsample);
    uint64_t win_lat_t  = calc_causal_latent_t(win_frames, spec->temporal_downsample);
    uint64_t lat_h      = (uint64_t)(req->height / spec->spatial_downsample);
    uint64_t lat_w      = (uint64_t)(req->width / spec->spatial_downsample);

    out_budget->latent_t = win_lat_t;
    out_budget->latent_h = lat_h;
    out_budget->latent_w = lat_w;

    /* Spatiotemporal sequence tokens per DiT window */
    uint64_t pt = (win_lat_t + (uint64_t)spec->patch_t - 1ULL) / (uint64_t)spec->patch_t;
    uint64_t ph = (lat_h + (uint64_t)spec->patch_h - 1ULL) / (uint64_t)spec->patch_h;
    uint64_t pw = (lat_w + (uint64_t)spec->patch_w - 1ULL) / (uint64_t)spec->patch_w;
    uint64_t seq_tokens = 0;
    if (!u64_mul3(pt, ph, pw, &seq_tokens)) goto overflow;
    out_budget->seq_tokens = seq_tokens;

    uint64_t batch = req->use_cfg ? 2ULL : 1ULL;
    uint64_t dt    = (uint64_t)spec->dtype_bytes;

    /* 1. Latent tensor bytes: full clip latent + active denoising window (x_t + v_pred) */
    uint64_t full_lat_bytes = 0;
    uint64_t win_lat_bytes  = 0;
    uint64_t win_lat_pair   = 0;
    uint64_t latent_bytes   = 0;
    if (!u64_mul5((uint64_t)spec->latent_channels, full_lat_t, lat_h, lat_w, dt, &full_lat_bytes) ||
        !u64_mul5((uint64_t)spec->latent_channels, win_lat_t, lat_h, lat_w, dt, &win_lat_bytes) ||
        !u64_mul3(2ULL, batch, win_lat_bytes, &win_lat_pair) ||
        !u64_add(full_lat_bytes, win_lat_pair, &latent_bytes)) {
        goto overflow;
    }

    /* 2. Temporal + spatial attention workspace bytes */
    uint64_t qkv_out_bytes = 0;
    uint64_t attn_scores   = 0;
    uint64_t attn_bytes    = 0;
    if (!u64_mul5(4ULL, batch, seq_tokens, (uint64_t)spec->hidden_dim, dt, &qkv_out_bytes)) {
        goto overflow;
    }
    if (spec->attention_flash_tiled) {
        uint64_t blk_q = spec->attention_block_q ? (uint64_t)spec->attention_block_q : 128ULL;
        if (blk_q > seq_tokens) blk_q = seq_tokens;
        if (!u64_mul5(batch, (uint64_t)spec->n_heads, blk_q, seq_tokens, 4ULL, &attn_scores)) {
            goto overflow;
        }
    } else {
        if (!u64_mul5(batch, (uint64_t)spec->n_heads, seq_tokens, seq_tokens, 4ULL, &attn_scores)) {
            goto overflow;
        }
    }
    if (!u64_add(qkv_out_bytes, attn_scores, &attn_bytes)) goto overflow;

    /* 3. Peak activations: DiT FFN/norm activations + spatial VAE decode feature maps */
    uint64_t dit_act_bytes = 0;
    if (!u64_mul5(6ULL, batch, seq_tokens, (uint64_t)spec->hidden_dim, dt, &dit_act_bytes)) {
        goto overflow;
    }

    uint32_t vae_w = (req->spatial_tile_w > 0u && req->spatial_tile_w < req->width)
                         ? req->spatial_tile_w
                         : req->width;
    uint32_t vae_h = (req->spatial_tile_h > 0u && req->spatial_tile_h < req->height)
                         ? req->spatial_tile_h
                         : req->height;
    uint64_t vae_ch = spec->vae_peak_channels ? (uint64_t)spec->vae_peak_channels : 256ULL;
    uint64_t half_h = (uint64_t)((vae_h + 1u) / 2u);
    uint64_t half_w = (uint64_t)((vae_w + 1u) / 2u);

    uint64_t vae_feat_spatial = 0;
    uint64_t vae_feat_bytes   = 0;
    uint64_t vae_rgb_stage    = 0;
    uint64_t vae_act_bytes    = 0;
    uint64_t peak_act_bytes   = 0;
    if (!u64_mul4(2ULL, win_lat_t, half_h, half_w, &vae_feat_spatial) ||
        !u64_mul3(vae_feat_spatial, vae_ch, dt, &vae_feat_bytes) ||
        !u64_mul4((uint64_t)win_frames, (uint64_t)vae_h, (uint64_t)vae_w, 12ULL, &vae_rgb_stage) ||
        !u64_add(vae_feat_bytes, vae_rgb_stage, &vae_act_bytes) ||
        !u64_add(dit_act_bytes, vae_act_bytes, &peak_act_bytes)) {
        goto overflow;
    }

    /* 4. Weight residency + streaming staging buffer */
    uint64_t weights_bytes = 0;
    if (!u64_add(spec->resident_weights_bytes, spec->streaming_buffer_bytes, &weights_bytes)) {
        goto overflow;
    }

    /* 5. Decoded RGB frame ring (uint8 RGB24 output + f32 overlap-add staging) */
    uint32_t ring_frames = req->rgb_ring_frames ? req->rgb_ring_frames : win_frames;
    uint64_t rgb_ring_bytes = 0;
    if (!u64_mul4((uint64_t)ring_frames, (uint64_t)req->width, (uint64_t)req->height, 15ULL,
                  &rgb_ring_bytes)) {
        goto overflow;
    }

    /* Total sum (overflow-checked) */
    uint64_t total = 0;
    if (!u64_add(latent_bytes, attn_bytes, &total) ||
        !u64_add(total, peak_act_bytes, &total) ||
        !u64_add(total, weights_bytes, &total) ||
        !u64_add(total, rgb_ring_bytes, &total)) {
        goto overflow;
    }

    out_budget->latent_tensor_bytes       = latent_bytes;
    out_budget->attention_workspace_bytes = attn_bytes;
    out_budget->peak_activation_bytes     = peak_act_bytes;
    out_budget->weights_and_stream_bytes  = weights_bytes;
    out_budget->rgb_frame_ring_bytes      = rgb_ring_bytes;
    out_budget->total_required_bytes      = total;

    if (total > avail) {
        /* Identify dominant limiting component for diagnostics */
        uint64_t best_val = latent_bytes;
        TriPiVideoLimitingComponent limiter = TRIPI_VIDEO_LIMIT_LATENT;
        if (attn_bytes > best_val)     { best_val = attn_bytes;     limiter = TRIPI_VIDEO_LIMIT_ATTENTION; }
        if (peak_act_bytes > best_val) { best_val = peak_act_bytes; limiter = TRIPI_VIDEO_LIMIT_ACTIVATIONS; }
        if (weights_bytes > best_val)  { best_val = weights_bytes;  limiter = TRIPI_VIDEO_LIMIT_WEIGHTS; }
        if (rgb_ring_bytes > best_val) { best_val = rgb_ring_bytes; limiter = TRIPI_VIDEO_LIMIT_RGB_RING; }

        out_budget->admitted           = false;
        out_budget->headroom_bytes     = 0;
        out_budget->limiting_component = limiter;
        set_err(err, err_cap,
                "pre-load budget exceeded: required %llu bytes > available %llu bytes (limiter: %s)",
                (unsigned long long)total, (unsigned long long)avail,
                tripi_video_limiting_component_name(limiter));
        return TRIPI_VIDEO_ERR_BUDGET_EXCEEDED;
    }

    out_budget->admitted           = true;
    out_budget->headroom_bytes     = avail - total;
    out_budget->limiting_component = TRIPI_VIDEO_LIMIT_NONE;
    return TRIPI_VIDEO_OK;

overflow:
    out_budget->admitted           = false;
    out_budget->limiting_component = TRIPI_VIDEO_LIMIT_OVERFLOW;
    set_err(err, err_cap, "arithmetic overflow while estimating video memory budget");
    return TRIPI_VIDEO_ERR_OVERFLOW;
}

/* ============================================================================
 * 2. Temporal Chunking, Overlap-Add Blending & Spatial Tiled VAE Planner
 * ============================================================================ */

TriPiVideoError tripi_video_plan_temporal_chunks(uint32_t total_frames,
                                                 uint32_t window_frames,
                                                 uint32_t overlap_frames,
                                                 TriPiVideoTemporalChunk *out_chunks,
                                                 size_t max_chunks,
                                                 size_t *out_n_chunks,
                                                 char *err,
                                                 size_t err_cap) {
    if (!out_chunks || !out_n_chunks || max_chunks == 0u) {
        set_err(err, err_cap, "invalid output array for temporal chunk planner");
        return TRIPI_VIDEO_ERR_INVALID_ARG;
    }
    *out_n_chunks = 0;

    if (total_frames == 0u || window_frames == 0u) {
        set_err(err, err_cap, "total_frames and window_frames must be > 0");
        return TRIPI_VIDEO_ERR_INVALID_CHUNK_CFG;
    }
    if (window_frames >= total_frames) {
        if (overlap_frames >= window_frames) {
            set_err(err, err_cap, "overlap_frames %u >= window_frames %u",
                    overlap_frames, window_frames);
            return TRIPI_VIDEO_ERR_INVALID_CHUNK_CFG;
        }
        TriPiVideoTemporalChunk *c = &out_chunks[0];
        memset(c, 0, sizeof(*c));
        c->chunk_index  = 0u;
        c->start_frame  = 0u;
        c->end_frame    = total_frames;
        c->frame_count  = total_frames;
        c->overlap_prev = 0u;
        c->overlap_next = 0u;
        *out_n_chunks   = 1u;
        return TRIPI_VIDEO_OK;
    }

    /* Enforce pairwise-only overlap (2 * overlap <= window) so partition-of-unity
     * blending never spans three chunks simultaneously. */
    if (overlap_frames > window_frames / 2u) {
        set_err(err, err_cap, "overlap_frames %u must be <= window_frames/2 (%u)",
                overlap_frames, window_frames / 2u);
        return TRIPI_VIDEO_ERR_INVALID_CHUNK_CFG;
    }

    uint32_t stride = window_frames - overlap_frames;
    if (stride == 0u) {
        set_err(err, err_cap, "temporal stride must be >= 1");
        return TRIPI_VIDEO_ERR_INVALID_CHUNK_CFG;
    }

    size_t count = 0;
    uint32_t start = 0;
    while (start < total_frames) {
        if (count >= max_chunks || count >= TRIPI_VIDEO_MAX_TEMPORAL_CHUNKS) {
            set_err(err, err_cap, "temporal chunk count exceeds capacity %zu", max_chunks);
            return TRIPI_VIDEO_ERR_INVALID_CHUNK_CFG;
        }
        uint32_t end = (total_frames - start > window_frames)
                           ? (start + window_frames)
                           : total_frames;

        TriPiVideoTemporalChunk *c = &out_chunks[count];
        memset(c, 0, sizeof(*c));
        c->chunk_index  = (uint32_t)count;
        c->start_frame  = start;
        c->end_frame    = end;
        c->frame_count  = end - start;
        c->overlap_prev = (count == 0u) ? 0u : (out_chunks[count - 1u].end_frame - start);
        c->overlap_next = 0u;
        if (count > 0u) {
            out_chunks[count - 1u].overlap_next = c->overlap_prev;
        }
        count++;
        if (end >= total_frames) break;
        start += stride;
    }

    *out_n_chunks = count;
    return TRIPI_VIDEO_OK;
}

TriPiVideoError tripi_video_overlap_weights(uint32_t k,
                                            uint32_t overlap_frames,
                                            TriPiVideoBlendMode mode,
                                            float *out_w_prev,
                                            float *out_w_next) {
    if (!out_w_prev || !out_w_next || overlap_frames == 0u || k >= overlap_frames) {
        return TRIPI_VIDEO_ERR_INVALID_ARG;
    }
    double alpha = (double)(k + 1u) / (double)(overlap_frames + 1u);
    double w_next = 0.0;
    if (mode == TRIPI_VIDEO_BLEND_LINEAR) {
        w_next = alpha;
    } else if (mode == TRIPI_VIDEO_BLEND_RAISED_COSINE) {
        w_next = 0.5 * (1.0 - cos(TRIPI_VIDEO_PI * alpha));
    } else {
        return TRIPI_VIDEO_ERR_INVALID_ARG;
    }
    double w_prev = 1.0 - w_next;
    *out_w_prev = (float)w_prev;
    *out_w_next = (float)w_next;
    return TRIPI_VIDEO_OK;
}

TriPiVideoError tripi_video_blend_temporal_overlap(const float *prev_overlap,
                                                   const float *next_overlap,
                                                   float *out_blended,
                                                   uint32_t overlap_frames,
                                                   size_t frame_floats,
                                                   TriPiVideoBlendMode mode,
                                                   const TriPiVideoCancelToken *cancel) {
    if (!prev_overlap || !next_overlap || !out_blended || frame_floats == 0u) {
        return TRIPI_VIDEO_ERR_INVALID_ARG;
    }
    if (overlap_frames == 0u) return TRIPI_VIDEO_OK;

    for (uint32_t k = 0; k < overlap_frames; k++) {
        if (tripi_video_cancel_is_set(cancel)) {
            return TRIPI_VIDEO_ERR_CANCELLED;
        }
        float wp = 0.0f;
        float wn = 0.0f;
        TriPiVideoError rc = tripi_video_overlap_weights(k, overlap_frames, mode, &wp, &wn);
        if (rc != TRIPI_VIDEO_OK) return rc;

        const float *p_row = prev_overlap + (size_t)k * frame_floats;
        const float *n_row = next_overlap + (size_t)k * frame_floats;
        float       *o_row = out_blended  + (size_t)k * frame_floats;
        for (size_t i = 0; i < frame_floats; i++) {
            o_row[i] = (float)((double)wp * (double)p_row[i] +
                               (double)wn * (double)n_row[i]);
        }
    }
    return TRIPI_VIDEO_OK;
}

/* Plan 1D intervals for spatial tiling with exact non-overlapping core boxes. */
static TriPiVideoError plan_1d_tiles(uint32_t dim,
                                     uint32_t tile,
                                     uint32_t overlap,
                                     uint32_t *starts,
                                     uint32_t *ends,
                                     uint32_t *core_starts,
                                     uint32_t *core_ends,
                                     size_t max_n,
                                     size_t *out_n) {
    if (dim == 0u || tile == 0u || max_n == 0u) return TRIPI_VIDEO_ERR_INVALID_TILE_CFG;
    if (tile >= dim) {
        if (overlap >= tile) return TRIPI_VIDEO_ERR_INVALID_TILE_CFG;
        starts[0]      = 0u;
        ends[0]        = dim;
        core_starts[0] = 0u;
        core_ends[0]   = dim;
        *out_n         = 1u;
        return TRIPI_VIDEO_OK;
    }
    if (overlap > tile / 2u) return TRIPI_VIDEO_ERR_INVALID_TILE_CFG;
    uint32_t stride = tile - overlap;
    if (stride == 0u) return TRIPI_VIDEO_ERR_INVALID_TILE_CFG;

    size_t n = 0;
    uint32_t s = 0;
    while (s < dim) {
        if (n >= max_n) return TRIPI_VIDEO_ERR_INVALID_TILE_CFG;
        uint32_t e = (dim - s > tile) ? (s + tile) : dim;
        starts[n] = s;
        ends[n]   = e;
        n++;
        if (e >= dim) break;
        s += stride;
    }

    for (size_t i = 0; i < n; i++) {
        core_starts[i] = (i == 0u) ? 0u : ((starts[i] + ends[i - 1u]) / 2u);
        core_ends[i]   = (i + 1u == n) ? dim : ((starts[i + 1u] + ends[i]) / 2u);
    }
    *out_n = n;
    return TRIPI_VIDEO_OK;
}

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
                                               size_t err_cap) {
    if (!out_tiles || !out_n_tiles || max_tiles == 0u) {
        set_err(err, err_cap, "invalid output array for spatial tile planner");
        return TRIPI_VIDEO_ERR_INVALID_ARG;
    }
    *out_n_tiles = 0;

    if (width == 0u || height == 0u) {
        set_err(err, err_cap, "frame width and height must be > 0");
        return TRIPI_VIDEO_ERR_INVALID_TILE_CFG;
    }
    uint32_t eff_tw = (tile_w == 0u) ? width : tile_w;
    uint32_t eff_th = (tile_h == 0u) ? height : tile_h;

    uint32_t xs[64], xe[64], cxs[64], cxe[64];
    uint32_t ys[64], ye[64], cys[64], cye[64];
    size_t nx = 0, ny = 0;

    if (plan_1d_tiles(width, eff_tw, overlap_x, xs, xe, cxs, cxe, 64u, &nx) != TRIPI_VIDEO_OK ||
        plan_1d_tiles(height, eff_th, overlap_y, ys, ye, cys, cye, 64u, &ny) != TRIPI_VIDEO_OK) {
        set_err(err, err_cap, "invalid spatial tile geometry (%ux%u, tile %ux%u, overlap %u,%u)",
                width, height, eff_tw, eff_th, overlap_x, overlap_y);
        return TRIPI_VIDEO_ERR_INVALID_TILE_CFG;
    }

    size_t total = nx * ny;
    if (total > max_tiles || total > TRIPI_VIDEO_MAX_SPATIAL_TILES) {
        set_err(err, err_cap, "spatial tile count %zu exceeds capacity %zu", total, max_tiles);
        return TRIPI_VIDEO_ERR_INVALID_TILE_CFG;
    }

    size_t idx = 0;
    for (size_t r = 0; r < ny; r++) {
        for (size_t c = 0; c < nx; c++) {
            TriPiVideoSpatialTile *t = &out_tiles[idx];
            memset(t, 0, sizeof(*t));
            t->tile_index     = (uint32_t)idx;
            t->row            = (uint32_t)r;
            t->col            = (uint32_t)c;
            t->x0             = xs[c];
            t->y0             = ys[r];
            t->x1             = xe[c];
            t->y1             = ye[r];
            t->core_x0        = cxs[c];
            t->core_y0        = cys[r];
            t->core_x1        = cxe[c];
            t->core_y1        = cye[r];
            t->overlap_left   = (c == 0u) ? 0u : (xe[c - 1u] - xs[c]);
            t->overlap_right  = (c + 1u == nx) ? 0u : (xe[c] - xs[c + 1u]);
            t->overlap_top    = (r == 0u) ? 0u : (ye[r - 1u] - ys[r]);
            t->overlap_bottom = (r + 1u == ny) ? 0u : (ye[r] - ys[r + 1u]);
            idx++;
        }
    }

    *out_n_tiles = idx;
    return TRIPI_VIDEO_OK;
}

/* ============================================================================
 * 3. Explicit Linlon VPU Input-Only Hardware Guard
 * ============================================================================ */

static uint32_t fourcc_to_codec_bit(uint32_t fourcc) {
    switch (fourcc) {
        case TRIPI_VIDEO_FOURCC_H264: return TRIPI_VIDEO_CODEC_BIT_H264;
        case TRIPI_VIDEO_FOURCC_HEVC: return TRIPI_VIDEO_CODEC_BIT_HEVC;
        case TRIPI_VIDEO_FOURCC_VP8:  return TRIPI_VIDEO_CODEC_BIT_VP8;
        case TRIPI_VIDEO_FOURCC_VP9:  return TRIPI_VIDEO_CODEC_BIT_VP9;
        case TRIPI_VIDEO_FOURCC_AV1:  return TRIPI_VIDEO_CODEC_BIT_AV1;
        default:                      return 0u;
    }
}

void tripi_video_codec_policy_default(TriPiVideoCodecPolicy *policy) {
    if (!policy) return;
    memset(policy, 0, sizeof(*policy));
    policy->linlon_vpu_input_decode_enabled  = true;
    policy->linlon_input_codecs_mask         = TRIPI_VIDEO_CODEC_BIT_LINLON_INPUT_ALL;
    policy->linlon_vpu_output_encode_verified = false; /* Strictly input-decode-only by default */
    policy->default_output_path              = TRIPI_VIDEO_HW_CPU_RAW_FRAMES;
}

TriPiVideoError tripi_video_codec_register_verified_output_encoder(
    TriPiVideoCodecPolicy *policy,
    const char *verification_id,
    const char *verification_sha256,
    char *err,
    size_t err_cap) {
    if (!policy || !verification_id || !verification_sha256) {
        set_err(err, err_cap, "null argument registering verified output encoder");
        return TRIPI_VIDEO_ERR_INVALID_ARG;
    }
    size_t id_len = strlen(verification_id);
    if (id_len == 0u || id_len >= TRIPI_VIDEO_VERIFY_ID_MAX) {
        set_err(err, err_cap, "verification_id empty or too long");
        return TRIPI_VIDEO_ERR_INVALID_ARG;
    }
    if (!is_valid_sha256_hex(verification_sha256)) {
        set_err(err, err_cap, "verified output encoder requires valid non-zero 64-hex SHA-256");
        return TRIPI_VIDEO_ERR_OUTPUT_ENCODER_UNVERIFIED;
    }
    snprintf(policy->output_encoder_verification_id,
             sizeof(policy->output_encoder_verification_id), "%s", verification_id);
    memcpy(policy->output_encoder_sha256, verification_sha256, 65u);
    policy->linlon_vpu_output_encode_verified = true;
    return TRIPI_VIDEO_OK;
}

TriPiVideoError tripi_video_codec_check_input_decode(const TriPiVideoCodecPolicy *policy,
                                                     TriPiVideoHardwarePath hw,
                                                     uint32_t codec_fourcc,
                                                     char *err,
                                                     size_t err_cap) {
    if (!policy) {
        set_err(err, err_cap, "codec policy is NULL");
        return TRIPI_VIDEO_ERR_INVALID_ARG;
    }
    if (hw == TRIPI_VIDEO_HW_CPU_RAW_FRAMES) {
        if (codec_fourcc == TRIPI_VIDEO_FOURCC_RAW_RGB24) return TRIPI_VIDEO_OK;
        set_err(err, err_cap, "CPU raw path only accepts RGB3 input (got 0x%08x)", codec_fourcc);
        return TRIPI_VIDEO_ERR_CODEC_UNSUPPORTED;
    }
    if (hw == TRIPI_VIDEO_HW_LINLON_VPU) {
        if (!policy->linlon_vpu_input_decode_enabled) {
            set_err(err, err_cap, "Linlon VPU input decode is disabled by policy");
            return TRIPI_VIDEO_ERR_CODEC_UNSUPPORTED;
        }
        uint32_t bit = fourcc_to_codec_bit(codec_fourcc);
        if (bit == 0u || (policy->linlon_input_codecs_mask & bit) == 0u) {
            set_err(err, err_cap, "codec FourCC 0x%08x not supported for Linlon VPU input decode",
                    codec_fourcc);
            return TRIPI_VIDEO_ERR_CODEC_UNSUPPORTED;
        }
        return TRIPI_VIDEO_OK;
    }
    set_err(err, err_cap, "unknown video hardware path %d", (int)hw);
    return TRIPI_VIDEO_ERR_INVALID_ARG;
}

TriPiVideoError tripi_video_codec_check_output_encode(const TriPiVideoCodecPolicy *policy,
                                                      TriPiVideoHardwarePath hw,
                                                      uint32_t codec_fourcc,
                                                      char *err,
                                                      size_t err_cap) {
    if (!policy) {
        set_err(err, err_cap, "codec policy is NULL");
        return TRIPI_VIDEO_ERR_INVALID_ARG;
    }
    if (hw == TRIPI_VIDEO_HW_CPU_RAW_FRAMES) {
        if (codec_fourcc == TRIPI_VIDEO_FOURCC_RAW_RGB24 || codec_fourcc == 0u) {
            return TRIPI_VIDEO_OK;
        }
        set_err(err, err_cap, "CPU raw frame output only supports RGB3/raw frames");
        return TRIPI_VIDEO_ERR_CODEC_UNSUPPORTED;
    }
    if (hw == TRIPI_VIDEO_HW_LINLON_VPU) {
        if (!policy->linlon_vpu_output_encode_verified ||
            policy->output_encoder_verification_id[0] == '\0' ||
            !is_valid_sha256_hex(policy->output_encoder_sha256)) {
            set_err(err, err_cap,
                    "Linlon VPU is input-decode-only: output encoder capability not independently verified");
            return TRIPI_VIDEO_ERR_OUTPUT_ENCODER_UNVERIFIED;
        }
        if (fourcc_to_codec_bit(codec_fourcc) == 0u) {
            set_err(err, err_cap, "unsupported output codec FourCC 0x%08x", codec_fourcc);
            return TRIPI_VIDEO_ERR_CODEC_UNSUPPORTED;
        }
        return TRIPI_VIDEO_OK;
    }
    set_err(err, err_cap, "unknown video hardware path %d", (int)hw);
    return TRIPI_VIDEO_ERR_INVALID_ARG;
}

/* ============================================================================
 * 4. Temporal-Coherence Seam/PSNR Diagnostics & Bounded Job Runner
 * ============================================================================ */

static double mse_to_psnr_db(double mse, double peak) {
    if (mse <= 1e-18) return TRIPI_VIDEO_PSNR_INF_CAP_DB;
    double psnr = 10.0 * log10((peak * peak) / mse);
    if (!isfinite(psnr)) return TRIPI_VIDEO_PSNR_INF_CAP_DB;
    if (psnr > TRIPI_VIDEO_PSNR_INF_CAP_DB) psnr = TRIPI_VIDEO_PSNR_INF_CAP_DB;
    return psnr;
}

TriPiVideoError tripi_video_measure_seam_metrics(const float *clip_rgb,
                                                 uint32_t n_frames,
                                                 uint32_t width,
                                                 uint32_t height,
                                                 const TriPiVideoTemporalChunk *chunks,
                                                 size_t n_chunks,
                                                 const float *reference_rgb,
                                                 float peak_signal,
                                                 TriPiVideoSeamMetrics *out_metrics) {
    if (!clip_rgb || !out_metrics || n_frames == 0u || width == 0u || height == 0u ||
        !isfinite(peak_signal) || peak_signal <= 0.0f) {
        return TRIPI_VIDEO_ERR_INVALID_ARG;
    }
    memset(out_metrics, 0, sizeof(*out_metrics));

    uint64_t ff_u64 = 0;
    if (!u64_mul3((uint64_t)width, (uint64_t)height, 3ULL, &ff_u64) ||
        ff_u64 > (uint64_t)SIZE_MAX) {
        return TRIPI_VIDEO_ERR_OVERFLOW;
    }
    size_t frame_floats = (size_t)ff_u64;

    /* Identify seam frames (overlap windows + chunk boundary transitions) */
    uint8_t *is_seam_frame = (uint8_t *)calloc(n_frames, 1u);
    uint8_t *is_bdy_pair   = (uint8_t *)calloc(n_frames, 1u);
    if (!is_seam_frame || !is_bdy_pair) {
        free(is_seam_frame);
        free(is_bdy_pair);
        return TRIPI_VIDEO_ERR_OOM;
    }

    uint32_t n_seams = 0;
    if (chunks && n_chunks > 1u) {
        for (size_t ci = 1u; ci < n_chunks; ci++) {
            uint32_t sf = chunks[ci].start_frame;
            uint32_t ov = chunks[ci].overlap_prev;
            n_seams++;
            if (ov > 0u) {
                for (uint32_t k = 0; k < ov && sf + k < n_frames; k++) {
                    is_seam_frame[sf + k] = 1u;
                }
                if (sf > 0u && sf < n_frames) is_bdy_pair[sf] = 1u;
                if (sf + ov < n_frames && sf + ov > 0u) is_bdy_pair[sf + ov] = 1u;
            } else {
                if (sf > 0u && sf < n_frames) {
                    is_seam_frame[sf - 1u] = 1u;
                    is_seam_frame[sf]      = 1u;
                    is_bdy_pair[sf]        = 1u;
                }
            }
        }
    }
    out_metrics->n_seams_measured = n_seams;

    /* Inter-frame temporal coherence jumps (boundary vs interior) */
    double max_bdy_jump = 0.0;
    double sum_int_jump = 0.0;
    size_t cnt_int_jump = 0;
    double sum_bdy_jump = 0.0;
    size_t cnt_bdy_jump = 0;

    for (uint32_t t = 1u; t < n_frames; t++) {
        const float *f_prev = clip_rgb + (size_t)(t - 1u) * frame_floats;
        const float *f_curr = clip_rgb + (size_t)t * frame_floats;
        double l1 = 0.0;
        for (size_t i = 0; i < frame_floats; i++) {
            l1 += fabs((double)f_curr[i] - (double)f_prev[i]);
        }
        double mean_delta = l1 / (double)frame_floats;
        if (is_bdy_pair[t]) {
            if (mean_delta > max_bdy_jump) max_bdy_jump = mean_delta;
            sum_bdy_jump += mean_delta;
            cnt_bdy_jump++;
        } else {
            sum_int_jump += mean_delta;
            cnt_int_jump++;
        }
    }

    out_metrics->max_boundary_jump  = max_bdy_jump;
    out_metrics->mean_interior_jump = (cnt_int_jump > 0u)
                                          ? (sum_int_jump / (double)cnt_int_jump)
                                          : 0.0;
    if (cnt_bdy_jump > 0u) {
        double denom = out_metrics->mean_interior_jump > 1e-9
                           ? out_metrics->mean_interior_jump
                           : 1e-9;
        out_metrics->boundary_to_interior_ratio =
            (out_metrics->max_boundary_jump <= 1e-9 && out_metrics->mean_interior_jump <= 1e-9)
                ? 1.0
                : (out_metrics->max_boundary_jump / denom);
    } else {
        out_metrics->boundary_to_interior_ratio = 1.0;
    }

    if (reference_rgb) {
        double seam_max_err = 0.0;
        double seam_abs_sum = 0.0;
        double seam_sq_sum  = 0.0;
        size_t seam_elems   = 0;

        double full_sq_sum  = 0.0;
        size_t full_elems   = 0;

        for (uint32_t t = 0; t < n_frames; t++) {
            const float *c_row = clip_rgb      + (size_t)t * frame_floats;
            const float *r_row = reference_rgb + (size_t)t * frame_floats;
            bool seam = (is_seam_frame[t] != 0u);
            for (size_t i = 0; i < frame_floats; i++) {
                double d = fabs((double)c_row[i] - (double)r_row[i]);
                double d2 = d * d;
                full_sq_sum += d2;
                full_elems++;
                if (seam) {
                    if (d > seam_max_err) seam_max_err = d;
                    seam_abs_sum += d;
                    seam_sq_sum  += d2;
                    seam_elems++;
                }
            }
        }

        double full_mse = (full_elems > 0u) ? (full_sq_sum / (double)full_elems) : 0.0;
        double seam_mse = (seam_elems > 0u) ? (seam_sq_sum / (double)seam_elems) : full_mse;
        out_metrics->max_seam_abs_err  = seam_max_err;
        out_metrics->mean_seam_abs_err = (seam_elems > 0u)
                                             ? (seam_abs_sum / (double)seam_elems)
                                             : 0.0;
        out_metrics->seam_mse          = seam_mse;
        out_metrics->seam_psnr_db      = mse_to_psnr_db(seam_mse, (double)peak_signal);
        out_metrics->full_clip_mse     = full_mse;
        out_metrics->full_clip_psnr_db = mse_to_psnr_db(full_mse, (double)peak_signal);
    } else {
        /* Reference-free mode reports boundary jump stats cleanly */
        out_metrics->max_seam_abs_err  = max_bdy_jump;
        out_metrics->mean_seam_abs_err = (cnt_bdy_jump > 0u)
                                             ? (sum_bdy_jump / (double)cnt_bdy_jump)
                                             : 0.0;
        out_metrics->seam_mse          = out_metrics->mean_seam_abs_err *
                                         out_metrics->mean_seam_abs_err;
        out_metrics->seam_psnr_db      = mse_to_psnr_db(out_metrics->seam_mse,
                                                        (double)peak_signal);
    }

    free(is_seam_frame);
    free(is_bdy_pair);
    return TRIPI_VIDEO_OK;
}

void tripi_video_job_result_free(TriPiVideoJobResult *res) {
    if (!res) return;
    free(res->clip_rgb_f32);
    memset(res, 0, sizeof(*res));
}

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
                                    size_t err_cap) {
    if (!out_res) {
        set_err(err, err_cap, "out_res is NULL");
        return TRIPI_VIDEO_ERR_INVALID_ARG;
    }
    memset(out_res, 0, sizeof(*out_res));

    /* 1. Pre-load unified LPDDR5 memory budget check BEFORE loading/running */
    TriPiVideoError rc = tripi_video_estimate_budget(spec, req, limits, &out_res->budget,
                                                     err, err_cap);
    if (rc != TRIPI_VIDEO_OK) return rc;

    /* 2. Fail-closed Linlon VPU input-only / output-encoder policy guard */
    TriPiVideoCodecPolicy default_policy;
    if (!codec_policy) {
        tripi_video_codec_policy_default(&default_policy);
        codec_policy = &default_policy;
    }
    rc = tripi_video_codec_check_output_encode(codec_policy, output_hw,
                                               output_codec_fourcc, err, err_cap);
    if (rc != TRIPI_VIDEO_OK) return rc;

    if (!synth_fn) {
        set_err(err, err_cap, "synth_fn callback is NULL");
        return TRIPI_VIDEO_ERR_INVALID_ARG;
    }
    if (tripi_video_cancel_is_set(cancel)) {
        set_err(err, err_cap, "video job cancelled before planning");
        return TRIPI_VIDEO_ERR_CANCELLED;
    }

    /* 3. Plan temporal chunks & spatial tiles */
    uint32_t win_frames = (req->temporal_window_frames > 0u)
                              ? req->temporal_window_frames
                              : req->n_frames;
    TriPiVideoTemporalChunk chunks[TRIPI_VIDEO_MAX_TEMPORAL_CHUNKS];
    size_t n_chunks = 0;
    rc = tripi_video_plan_temporal_chunks(req->n_frames, win_frames,
                                          req->temporal_overlap_frames,
                                          chunks, TRIPI_VIDEO_MAX_TEMPORAL_CHUNKS,
                                          &n_chunks, err, err_cap);
    if (rc != TRIPI_VIDEO_OK) return rc;

    TriPiVideoSpatialTile tiles[TRIPI_VIDEO_MAX_SPATIAL_TILES];
    size_t n_tiles = 0;
    rc = tripi_video_plan_spatial_tiles(req->width, req->height,
                                        req->spatial_tile_w, req->spatial_tile_h,
                                        req->spatial_tile_overlap, req->spatial_tile_overlap,
                                        tiles, TRIPI_VIDEO_MAX_SPATIAL_TILES,
                                        &n_tiles, err, err_cap);
    if (rc != TRIPI_VIDEO_OK) return rc;

    uint64_t ff_u64 = 0, clip_floats_u64 = 0, clip_bytes_u64 = 0;
    uint64_t max_chunk_floats_u64 = 0, max_chunk_bytes_u64 = 0;
    uint32_t max_chunk_frames = 0;
    for (size_t i = 0; i < n_chunks; i++) {
        if (chunks[i].frame_count > max_chunk_frames) {
            max_chunk_frames = chunks[i].frame_count;
        }
    }
    if (!u64_mul3((uint64_t)req->width, (uint64_t)req->height, 3ULL, &ff_u64) ||
        !u64_mul(ff_u64, (uint64_t)req->n_frames, &clip_floats_u64) ||
        !u64_mul(clip_floats_u64, sizeof(float), &clip_bytes_u64) ||
        !u64_mul(ff_u64, (uint64_t)max_chunk_frames, &max_chunk_floats_u64) ||
        !u64_mul(max_chunk_floats_u64, sizeof(float), &max_chunk_bytes_u64) ||
        clip_bytes_u64 > (uint64_t)SIZE_MAX ||
        max_chunk_bytes_u64 > (uint64_t)SIZE_MAX) {
        set_err(err, err_cap, "clip buffer byte size overflow");
        return TRIPI_VIDEO_ERR_OVERFLOW;
    }

    size_t frame_floats = (size_t)ff_u64;
    float *clip_buf  = (float *)calloc((size_t)clip_floats_u64, sizeof(float));
    float *chunk_buf = (float *)malloc((size_t)max_chunk_bytes_u64);
    if (!clip_buf || !chunk_buf) {
        free(clip_buf);
        free(chunk_buf);
        set_err(err, err_cap, "OOM allocating video clip/chunk buffers");
        return TRIPI_VIDEO_ERR_OOM;
    }

    double t0 = monotonic_seconds();
    uint32_t chunks_done = 0;

    /* 4. Synthesize each temporal chunk and blend overlaps */
    for (size_t ci = 0; ci < n_chunks; ci++) {
        if (tripi_video_cancel_is_set(cancel)) {
            rc = TRIPI_VIDEO_ERR_CANCELLED;
            set_err(err, err_cap, "video job cancelled at chunk %zu/%zu", ci, n_chunks);
            break;
        }
        const TriPiVideoTemporalChunk *ch = &chunks[ci];
        TriPiVideoChunkExec exec;
        memset(&exec, 0, sizeof(exec));
        exec.model   = spec;
        exec.request = req;
        exec.chunk   = ch;
        exec.tiles   = tiles;
        exec.n_tiles = n_tiles;
        exec.cancel  = cancel;

        rc = synth_fn(&exec, chunk_buf, synth_ctx, err, err_cap);
        if (rc != TRIPI_VIDEO_OK) {
            if (err && err_cap > 0 && err[0] == '\0') {
                set_err(err, err_cap, "chunk %zu synth failed (%s)",
                        ci, tripi_video_strerror(rc));
            }
            break;
        }

        if (ch->overlap_prev > 0u) {
            float *dst_ov = clip_buf + (size_t)ch->start_frame * frame_floats;
            rc = tripi_video_blend_temporal_overlap(dst_ov, chunk_buf, dst_ov,
                                                    ch->overlap_prev, frame_floats,
                                                    blend_mode, cancel);
            if (rc != TRIPI_VIDEO_OK) break;
        }

        uint32_t non_ov_frames = ch->frame_count - ch->overlap_prev;
        if (non_ov_frames > 0u) {
            float *dst_new = clip_buf + (size_t)(ch->start_frame + ch->overlap_prev) * frame_floats;
            const float *src_new = chunk_buf + (size_t)ch->overlap_prev * frame_floats;
            memcpy(dst_new, src_new, (size_t)non_ov_frames * frame_floats * sizeof(float));
        }
        chunks_done++;
    }

    free(chunk_buf);
    if (rc != TRIPI_VIDEO_OK) {
        free(clip_buf);
        return rc;
    }

    double wall_s = monotonic_seconds() - t0;
    if (wall_s < 0.0) wall_s = 0.0;

    /* 5. Temporal-coherence seam/PSNR diagnostics */
    (void)tripi_video_measure_seam_metrics(clip_buf, req->n_frames, req->width, req->height,
                                           chunks, n_chunks, optional_reference_rgb,
                                           1.0f, &out_res->seam_metrics);

    out_res->clip_rgb_f32            = clip_buf;
    out_res->clip_floats             = (size_t)clip_floats_u64;
    out_res->n_frames                = req->n_frames;
    out_res->width                   = req->width;
    out_res->height                  = req->height;
    out_res->chunks_executed         = chunks_done;
    out_res->spatial_tiles_per_frame = (uint32_t)n_tiles;
    out_res->wall_s                  = wall_s;
    out_res->ms_per_frame            = (wall_s * 1000.0) / (double)req->n_frames;
    return TRIPI_VIDEO_OK;
}

/* ============================================================================
 * 5. Phase-Sequential Async Video Job Queue & Progress Tracking
 * ============================================================================ */

const char *tripi_video_job_status_str(TriPiVideoJobStatus st) {
    switch (st) {
        case TRIPI_VIDEO_JOB_QUEUED:    return "queued";
        case TRIPI_VIDEO_JOB_RUNNING:   return "running";
        case TRIPI_VIDEO_JOB_COMPLETED: return "completed";
        case TRIPI_VIDEO_JOB_FAILED:    return "failed";
        case TRIPI_VIDEO_JOB_CANCELLED: return "cancelled";
        default:                        return "unknown";
    }
}

const char *tripi_video_job_phase_str(TriPiVideoJobPhase ph) {
    switch (ph) {
        case TRIPI_VIDEO_PHASE_NONE:        return "none";
        case TRIPI_VIDEO_PHASE_TEXT_ENCODE: return "text_encode";
        case TRIPI_VIDEO_PHASE_DENOISE:     return "denoise";
        case TRIPI_VIDEO_PHASE_VAE_DECODE:  return "vae_decode";
        case TRIPI_VIDEO_PHASE_MUX:         return "mux";
        case TRIPI_VIDEO_PHASE_DONE:        return "done";
        default:                            return "unknown";
    }
}

const char *tripi_video_format_str(TriPiVideoContainerFormat fmt) {
    switch (fmt) {
        case TRIPI_VIDEO_FMT_AVI_MJPEG:  return "avi";
        case TRIPI_VIDEO_FMT_PNG_SEQ:    return "png_sequence";
        case TRIPI_VIDEO_FMT_MP4_FFMPEG: return "mp4";
        default:                         return "unknown";
    }
}

void tripi_video_async_output_free(TriPiVideoAsyncOutput *out) {
    if (!out) return;
    free(out->data);
    free(out->poster_png);
    memset(out, 0, sizeof(*out));
}

void tripi_video_queue_config_default(TriPiVideoJobQueueConfig *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->max_jobs   = TRIPI_VIDEO_QUEUE_DEFAULT_MAX;
    cfg->max_queued = 32u;
    tripi_video_model_spec_wan21_1_3b(&cfg->model_spec);
    tripi_video_mem_limits_default(&cfg->mem_limits);
    tripi_video_codec_policy_default(&cfg->codec_policy);
}

typedef struct {
    bool                  in_use;
    bool                  completion_committed;
    bool                  owns_job_output_dir;
    uint32_t              waiter_pins;
    uint64_t              seq;
    TriPiVideoCancelToken cancel;

    /* Owned request copy */
    char                 *prompt;
    char                 *negative_prompt;
    char                  output_dir[TRIPI_VIDEO_PATH_MAX];
    TriPiVideoAsyncReq    req;

    /* Live metadata + terminal output */
    TriPiVideoJobSnapshot snap;
    TriPiVideoAsyncOutput output;
} VideoJobEntry;

struct TriPiVideoJobQueue {
    TriPiVideoJobQueueConfig cfg;
    VideoJobEntry           *jobs;
    uint32_t                 max_jobs;
    uint32_t                 max_queued;
    uint32_t                *pending_idx;
    uint32_t                 pending_head;
    uint32_t                 pending_tail;
    uint32_t                 pending_count;
    uint64_t                 next_seq;

    pthread_mutex_t          mu;
    pthread_cond_t           cv_work;
    pthread_cond_t           cv_done;
    pthread_t                worker;
    bool                     worker_started;
    bool                     stopping;
};

static void video_cleanup_png_seq_dir(const char *dir) {
    if (!dir || !dir[0] || strstr(dir, "..") != NULL) return;
    DIR *dp = opendir(dir);
    if (!dp) return;
    struct dirent *ent = NULL;
    char fpath[TRIPI_VIDEO_PATH_MAX + 260u];
    while ((ent = readdir(dp)) != NULL) {
        const char *name = ent->d_name;
        size_t nl = strlen(name);
        if (nl > 10u && strncmp(name, "frame_", 6u) == 0 &&
            strcmp(name + nl - 4u, ".png") == 0) {
            int n = snprintf(fpath, sizeof(fpath), "%s/%s", dir, name);
            if (n > 0 && (size_t)n < sizeof(fpath)) {
                (void)unlink(fpath);
            }
        }
    }
    closedir(dp);
    (void)rmdir(dir);
}

static void video_job_entry_clear(VideoJobEntry *e) {
    if (!e) return;
    free(e->prompt);
    free(e->negative_prompt);
    tripi_video_async_output_free(&e->output);
    memset(e, 0, sizeof(*e));
}

static void video_gen_job_id(uint64_t seq, char out[TRIPI_VIDEO_JOB_ID_MAX]) {
    uint8_t rnd[16];
    tripi_csprng_bytes(rnd, sizeof(rnd));
    struct timespec ts;
    memset(&ts, 0, sizeof(ts));
    (void)clock_gettime(CLOCK_MONOTONIC, &ts);
    char meta[128];
    int n = snprintf(meta, sizeof(meta), "tripi.vid.id.v1:%d:%llu:%ld:%ld",
                     (int)getpid(), (unsigned long long)seq,
                     (long)ts.tv_sec, (long)ts.tv_nsec);
    TriPiSha256 sha;
    uint8_t dig[TRIPI_SHA256_BYTES];
    char hex[TRIPI_SHA256_HEX];
    tripi_sha256_init(&sha);
    tripi_sha256_update(&sha, rnd, sizeof(rnd));
    tripi_sha256_update(&sha, meta, n > 0 ? (size_t)n : 0u);
    tripi_sha256_final(&sha, dig);
    tripi_sha256_hex(dig, hex);
    snprintf(out, TRIPI_VIDEO_JOB_ID_MAX, "vid-%.32s", hex);
}

static bool video_tenant_matches(const char *job_tenant, const char *req_tenant) {
    const char *jt = (job_tenant && job_tenant[0]) ? job_tenant : "default";
    const char *rt = (req_tenant && req_tenant[0]) ? req_tenant : "default";
    return strcmp(jt, rt) == 0;
}

typedef struct {
    TriPiVideoJobQueue *q;
    uint32_t            slot;
} VideoProgressGlue;

static void video_progress_cb(const TriPiVideoProgress *prog, void *user) {
    VideoProgressGlue *g = (VideoProgressGlue *)user;
    if (!g || !g->q || !prog) return;
    pthread_mutex_lock(&g->q->mu);
    VideoJobEntry *e = &g->q->jobs[g->slot];
    if (e->in_use && e->snap.status == TRIPI_VIDEO_JOB_RUNNING) {
        e->snap.phase        = prog->phase;
        e->snap.current_step = prog->current_step;
        if (prog->total_steps > 0u) e->snap.total_steps = prog->total_steps;
        double p = prog->progress;
        if (p < 0.0) p = 0.0;
        if (p > 1.0) p = 1.0;
        e->snap.progress = p;
        if (prog->phase == TRIPI_VIDEO_PHASE_TEXT_ENCODE &&
            prog->stage_rss_bytes > e->snap.peak_rss_stage1_bytes) {
            e->snap.peak_rss_stage1_bytes = prog->stage_rss_bytes;
        } else if (prog->phase == TRIPI_VIDEO_PHASE_DENOISE &&
                   prog->stage_rss_bytes > e->snap.peak_rss_stage2_bytes) {
            e->snap.peak_rss_stage2_bytes = prog->stage_rss_bytes;
        } else if (prog->phase == TRIPI_VIDEO_PHASE_VAE_DECODE &&
                   prog->stage_rss_bytes > e->snap.peak_rss_stage3_bytes) {
            e->snap.peak_rss_stage3_bytes = prog->stage_rss_bytes;
        }
    }
    pthread_mutex_unlock(&g->q->mu);
}

static void *video_queue_worker_main(void *arg) {
    TriPiVideoJobQueue *q = (TriPiVideoJobQueue *)arg;
    for (;;) {
        pthread_mutex_lock(&q->mu);
        while (!q->stopping && q->pending_count == 0u) {
            pthread_cond_wait(&q->cv_work, &q->mu);
        }
        if (q->stopping && q->pending_count == 0u) {
            pthread_mutex_unlock(&q->mu);
            break;
        }

        uint32_t slot = q->pending_idx[q->pending_head];
        q->pending_head = (q->pending_head + 1u) % q->max_queued;
        q->pending_count--;

        VideoJobEntry *e = &q->jobs[slot];
        if (!e->in_use || e->snap.status != TRIPI_VIDEO_JOB_QUEUED) {
            pthread_mutex_unlock(&q->mu);
            continue;
        }
        if (q->stopping || tripi_video_cancel_is_set(&e->cancel)) {
            e->snap.status      = TRIPI_VIDEO_JOB_CANCELLED;
            e->snap.finished_at = (int64_t)time(NULL);
            snprintf(e->snap.error_message, sizeof(e->snap.error_message), "%s", "video job cancelled");
            pthread_cond_broadcast(&q->cv_done);
            pthread_mutex_unlock(&q->mu);
            continue;
        }

        e->snap.status     = TRIPI_VIDEO_JOB_RUNNING;
        e->snap.phase      = TRIPI_VIDEO_PHASE_TEXT_ENCODE;
        e->snap.started_at = (int64_t)time(NULL);

        /* Snapshot request pointers (immutable while job is running) */
        TriPiVideoAsyncReq req_copy = e->req;
        bool owns_out_dir = e->owns_job_output_dir;
        char job_out_dir_copy[TRIPI_VIDEO_PATH_MAX];
        memcpy(job_out_dir_copy, e->output_dir, sizeof(job_out_dir_copy));
        TriPiVideoCancelToken *cancel_ptr = &e->cancel;
        char job_id_copy[TRIPI_VIDEO_JOB_ID_MAX];
        char tenant_copy[TRIPI_VIDEO_TENANT_ID_MAX];
        memcpy(job_id_copy, e->snap.job_id, sizeof(job_id_copy));
        memcpy(tenant_copy, e->snap.tenant_id, sizeof(tenant_copy));
        TriPiVideoBackendExecFn exec_fn = q->cfg.exec_fn;
        void *backend_ctx = q->cfg.backend_ctx;
        TriPiVideoOnCompleteFn on_complete_fn = q->cfg.on_complete_fn;
        void *on_complete_ctx = q->cfg.on_complete_ctx;
        pthread_mutex_unlock(&q->mu);

        TriPiVideoAsyncOutput out;
        memset(&out, 0, sizeof(out));
        char err_buf[TRIPI_VIDEO_ERR_MSG_MAX];
        err_buf[0] = '\0';
        VideoProgressGlue glue = { q, slot };

        TriPiVideoError rc = TRIPI_VIDEO_ERR_BACKEND_FAILED;
        if (exec_fn) {
            rc = exec_fn(&req_copy, cancel_ptr, video_progress_cb, &glue,
                         &out, backend_ctx, err_buf, sizeof(err_buf));
        } else {
            snprintf(err_buf, sizeof(err_buf), "%s", "no video backend configured");
        }

        /* Compute SHA-256 of output bytes if backend did not already populate it */
        if (rc == TRIPI_VIDEO_OK && out.data && out.data_len > 0u && out.sha256_hex[0] == '\0') {
            tripi_sha256_bytes_hex(out.data, out.data_len, out.sha256_hex);
        }

        char art_id[TRIPI_VIDEO_JOB_ID_MAX] = {0};
        char dl_url[TRIPI_VIDEO_URL_MAX]    = {0};
        char poster_id[TRIPI_VIDEO_JOB_ID_MAX] = {0};
        char poster_url[TRIPI_VIDEO_URL_MAX]   = {0};

        /* Atomically commit completion vs cancellation under q->mu BEFORE
         * invoking on_complete_fn so a late cancel can never orphan published
         * artifacts in TriPiArtifactStore. */
        pthread_mutex_lock(&q->mu);
        e = &q->jobs[slot];
        bool commit_ok = (rc == TRIPI_VIDEO_OK && !q->stopping &&
                          !tripi_video_cancel_is_set(&e->cancel));
        if (commit_ok) {
            e->completion_committed = true;
            if (on_complete_fn) {
                pthread_mutex_unlock(&q->mu);
                on_complete_fn(job_id_copy, tenant_copy, &out,
                               art_id, dl_url, poster_id, poster_url,
                               on_complete_ctx);
                pthread_mutex_lock(&q->mu);
                e = &q->jobs[slot];
            }
            e->snap.finished_at = (int64_t)time(NULL);
            tripi_video_async_output_free(&e->output);
            e->output = out;
            e->snap.status   = TRIPI_VIDEO_JOB_COMPLETED;
            e->snap.phase    = TRIPI_VIDEO_PHASE_DONE;
            e->snap.progress = 1.0;
            e->snap.current_step = e->snap.total_steps;
            e->snap.size_bytes   = e->output.data_len;
            snprintf(e->snap.content_type, sizeof(e->snap.content_type), "%s", e->output.content_type);
            snprintf(e->snap.filename, sizeof(e->snap.filename), "%s", e->output.filename);
            snprintf(e->snap.sha256_hex, sizeof(e->snap.sha256_hex), "%s", e->output.sha256_hex);
            snprintf(e->snap.artifact_id, sizeof(e->snap.artifact_id), "%s", art_id);
            if (dl_url[0]) {
                snprintf(e->snap.download_url, sizeof(e->snap.download_url), "%s", dl_url);
            } else {
                snprintf(e->snap.download_url, sizeof(e->snap.download_url),
                         "/v1/videos/generations/%s/content", e->snap.job_id);
            }
            snprintf(e->snap.poster_artifact_id, sizeof(e->snap.poster_artifact_id), "%s", poster_id);
            snprintf(e->snap.poster_url, sizeof(e->snap.poster_url), "%s", poster_url);
            e->snap.text_encode_ms        = e->output.text_encode_ms;
            e->snap.dit_ms                = e->output.dit_ms;
            e->snap.vae_ms                = e->output.vae_ms;
            e->snap.mux_ms                = e->output.mux_ms;
            e->snap.total_ms              = e->output.total_ms;
            e->snap.peak_rss_stage1_bytes = e->output.peak_rss_stage1_bytes;
            e->snap.peak_rss_stage2_bytes = e->output.peak_rss_stage2_bytes;
            e->snap.peak_rss_stage3_bytes = e->output.peak_rss_stage3_bytes;
            e->snap.steps_executed        = e->output.steps_executed;
            e->snap.teacache_skipped      = e->output.teacache_skipped;
            e->completion_committed       = false;
        } else {
            char cleanup_dir[TRIPI_VIDEO_PATH_MAX];
            cleanup_dir[0] = '\0';
            if (req_copy.format == TRIPI_VIDEO_FMT_PNG_SEQ) {
                if (out.output_dir[0]) {
                    snprintf(cleanup_dir, sizeof(cleanup_dir), "%s", out.output_dir);
                } else if (owns_out_dir && job_out_dir_copy[0]) {
                    snprintf(cleanup_dir, sizeof(cleanup_dir), "%s", job_out_dir_copy);
                }
            }
            bool was_cancelled = (rc == TRIPI_VIDEO_ERR_CANCELLED || q->stopping ||
                                  tripi_video_cancel_is_set(&e->cancel));
            tripi_video_async_output_free(&out);
            if (cleanup_dir[0]) {
                pthread_mutex_unlock(&q->mu);
                video_cleanup_png_seq_dir(cleanup_dir);
                pthread_mutex_lock(&q->mu);
                e = &q->jobs[slot];
            }
            e->snap.finished_at = (int64_t)time(NULL);
            if (was_cancelled || q->stopping || tripi_video_cancel_is_set(&e->cancel)) {
                e->snap.status = TRIPI_VIDEO_JOB_CANCELLED;
                snprintf(e->snap.error_message, sizeof(e->snap.error_message), "%s",
                         err_buf[0] ? err_buf : "video job cancelled");
            } else {
                e->snap.status = TRIPI_VIDEO_JOB_FAILED;
                snprintf(e->snap.error_message, sizeof(e->snap.error_message), "%s",
                         err_buf[0] ? err_buf : tripi_video_strerror(rc));
            }
        }
        pthread_cond_broadcast(&q->cv_done);
        pthread_mutex_unlock(&q->mu);
    }
    return NULL;
}

TriPiVideoJobQueue *tripi_video_queue_create(const TriPiVideoJobQueueConfig *cfg,
                                             char *err,
                                             size_t err_cap) {
    if (!cfg || !cfg->exec_fn) {
        set_err(err, err_cap, "video job queue requires exec_fn");
        return NULL;
    }
    uint32_t max_jobs = cfg->max_jobs ? cfg->max_jobs : TRIPI_VIDEO_QUEUE_DEFAULT_MAX;
    if (max_jobs > 1024u) max_jobs = 1024u;
    uint32_t max_queued = cfg->max_queued ? cfg->max_queued : max_jobs;
    if (max_queued > max_jobs) max_queued = max_jobs;

    TriPiVideoJobQueue *q = (TriPiVideoJobQueue *)calloc(1u, sizeof(*q));
    if (!q) {
        set_err(err, err_cap, "OOM allocating video job queue");
        return NULL;
    }
    q->cfg         = *cfg;
    q->max_jobs    = max_jobs;
    q->max_queued  = max_queued;
    q->jobs        = (VideoJobEntry *)calloc(max_jobs, sizeof(VideoJobEntry));
    q->pending_idx = (uint32_t *)calloc(max_queued, sizeof(uint32_t));
    if (!q->jobs || !q->pending_idx) {
        free(q->jobs);
        free(q->pending_idx);
        free(q);
        set_err(err, err_cap, "OOM allocating video job slots");
        return NULL;
    }
    if (pthread_mutex_init(&q->mu, NULL) != 0) {
        free(q->jobs);
        free(q->pending_idx);
        free(q);
        set_err(err, err_cap, "mutex init failed");
        return NULL;
    }
    if (pthread_cond_init(&q->cv_work, NULL) != 0 ||
        pthread_cond_init(&q->cv_done, NULL) != 0) {
        pthread_mutex_destroy(&q->mu);
        free(q->jobs);
        free(q->pending_idx);
        free(q);
        set_err(err, err_cap, "cond init failed");
        return NULL;
    }
    if (pthread_create(&q->worker, NULL, video_queue_worker_main, q) != 0) {
        pthread_cond_destroy(&q->cv_work);
        pthread_cond_destroy(&q->cv_done);
        pthread_mutex_destroy(&q->mu);
        free(q->jobs);
        free(q->pending_idx);
        free(q);
        set_err(err, err_cap, "failed to start video worker thread");
        return NULL;
    }
    q->worker_started = true;
    return q;
}

void tripi_video_queue_destroy(TriPiVideoJobQueue *q) {
    if (!q) return;
    pthread_mutex_lock(&q->mu);
    q->stopping = true;
    for (uint32_t i = 0u; i < q->max_jobs; i++) {
        if (q->jobs[i].in_use && !q->jobs[i].completion_committed) {
            tripi_video_cancel_signal(&q->jobs[i].cancel);
        }
    }
    pthread_cond_broadcast(&q->cv_work);
    pthread_cond_broadcast(&q->cv_done);
    pthread_mutex_unlock(&q->mu);

    if (q->worker_started) {
        pthread_join(q->worker, NULL);
        q->worker_started = false;
    }

    for (uint32_t i = 0u; i < q->max_jobs; i++) {
        if (q->jobs[i].in_use) video_job_entry_clear(&q->jobs[i]);
    }
    pthread_cond_destroy(&q->cv_work);
    pthread_cond_destroy(&q->cv_done);
    pthread_mutex_destroy(&q->mu);
    free(q->jobs);
    free(q->pending_idx);
    free(q);
}

static int video_queue_find_slot_locked(TriPiVideoJobQueue *q) {
    /* Prefer an unused slot; otherwise evict oldest unpinned terminal job. */
    for (uint32_t i = 0u; i < q->max_jobs; i++) {
        if (!q->jobs[i].in_use) return (int)i;
    }
    int best = -1;
    uint64_t best_seq = UINT64_MAX;
    for (uint32_t i = 0u; i < q->max_jobs; i++) {
        if (q->jobs[i].waiter_pins > 0u || q->jobs[i].completion_committed) continue;
        TriPiVideoJobStatus st = q->jobs[i].snap.status;
        if (st == TRIPI_VIDEO_JOB_COMPLETED ||
            st == TRIPI_VIDEO_JOB_FAILED ||
            st == TRIPI_VIDEO_JOB_CANCELLED) {
            if (q->jobs[i].seq < best_seq) {
                best_seq = q->jobs[i].seq;
                best = (int)i;
            }
        }
    }
    if (best >= 0) video_job_entry_clear(&q->jobs[best]);
    return best;
}

static TriPiVideoError video_queue_submit_internal(TriPiVideoJobQueue *q,
                                                   const TriPiVideoAsyncReq *req,
                                                   bool pin_for_sync,
                                                   uint32_t *out_slot,
                                                   uint64_t *out_seq,
                                                   TriPiVideoJobSnapshot *out_snap,
                                                   char *err,
                                                   size_t err_cap) {
    if (!q || !req || !req->prompt || req->width == 0u || req->height == 0u || req->n_frames == 0u) {
        set_err(err, err_cap, "invalid async video request");
        return TRIPI_VIDEO_ERR_INVALID_ARG;
    }
    if (req->format == TRIPI_VIDEO_FMT_MP4_FFMPEG && !req->allow_ffmpeg_mux) {
        set_err(err, err_cap, "mp4 output requires opt-in --allow-ffmpeg-mux");
        return TRIPI_VIDEO_ERR_CODEC_UNSUPPORTED;
    }

    char clean_out_base[TRIPI_VIDEO_PATH_MAX];
    clean_out_base[0] = '\0';
    if (req->output_dir && req->output_dir[0]) {
        if (strstr(req->output_dir, "..") != NULL) {
            set_err(err, err_cap, "invalid output_dir path traversal");
            return TRIPI_VIDEO_ERR_INVALID_ARG;
        }
        size_t olen = strlen(req->output_dir);
        while (olen > 1u && req->output_dir[olen - 1u] == '/') olen--;
        size_t reserve = (req->format == TRIPI_VIDEO_FMT_PNG_SEQ) ? 38u : 1u; /* "/vid-<32hex>\0" */
        if (olen >= TRIPI_VIDEO_PATH_MAX || olen + reserve > TRIPI_VIDEO_PATH_MAX) {
            set_err(err, err_cap, "output_dir path too long");
            return TRIPI_VIDEO_ERR_INVALID_ARG;
        }
        memcpy(clean_out_base, req->output_dir, olen);
        clean_out_base[olen] = '\0';
    }

    /* Pre-load unified LPDDR5 budget admission BEFORE queueing */
    TriPiVideoJobRequest breq;
    memset(&breq, 0, sizeof(breq));
    breq.width                  = req->width;
    breq.height                 = req->height;
    breq.n_frames               = req->n_frames;
    breq.fps                    = req->fps ? req->fps : 16u;
    breq.temporal_window_frames = req->n_frames;
    breq.spatial_tile_w         = req->vae_tiling ? 256u : 0u;
    breq.spatial_tile_h         = req->vae_tiling ? 256u : 0u;
    breq.use_cfg                = (req->cfg_scale > 1.0f);

    TriPiVideoMemBudget budget;
    TriPiVideoError brc = tripi_video_estimate_budget(&q->cfg.model_spec, &breq,
                                                      &q->cfg.mem_limits, &budget,
                                                      err, err_cap);
    if (brc != TRIPI_VIDEO_OK) return brc;

    char *prompt_dup = strdup(req->prompt);
    char *neg_dup    = strdup(req->negative_prompt ? req->negative_prompt : "");
    if (!prompt_dup || !neg_dup) {
        free(prompt_dup);
        free(neg_dup);
        set_err(err, err_cap, "OOM copying video prompts");
        return TRIPI_VIDEO_ERR_OOM;
    }

    pthread_mutex_lock(&q->mu);
    if (q->stopping) {
        pthread_mutex_unlock(&q->mu);
        free(prompt_dup);
        free(neg_dup);
        set_err(err, err_cap, "video job queue is shutting down");
        return TRIPI_VIDEO_ERR_CANCELLED;
    }
    if (q->pending_count >= q->max_queued) {
        pthread_mutex_unlock(&q->mu);
        free(prompt_dup);
        free(neg_dup);
        set_err(err, err_cap, "video job queue is full");
        return TRIPI_VIDEO_ERR_BUDGET_EXCEEDED;
    }

    int slot = video_queue_find_slot_locked(q);
    if (slot < 0) {
        pthread_mutex_unlock(&q->mu);
        free(prompt_dup);
        free(neg_dup);
        set_err(err, err_cap, "video job table is full");
        return TRIPI_VIDEO_ERR_BUDGET_EXCEEDED;
    }

    uint64_t seq = ++q->next_seq;
    VideoJobEntry *e = &q->jobs[slot];
    memset(e, 0, sizeof(*e));
    e->in_use          = true;
    e->waiter_pins     = pin_for_sync ? 1u : 0u;
    e->seq             = seq;
    e->prompt          = prompt_dup;
    e->negative_prompt = neg_dup;
    tripi_video_cancel_init(&e->cancel);

    e->req                 = *req;
    e->req.prompt          = e->prompt;
    e->req.negative_prompt = e->negative_prompt;

    video_gen_job_id(seq, e->snap.job_id);
    if (clean_out_base[0]) {
        if (req->format == TRIPI_VIDEO_FMT_PNG_SEQ) {
            size_t blen = strlen(clean_out_base);
            size_t jlen = strlen(e->snap.job_id);
            if (strcmp(clean_out_base, "/") == 0) {
                e->output_dir[0] = '/';
                memcpy(e->output_dir + 1u, e->snap.job_id, jlen + 1u);
            } else {
                memcpy(e->output_dir, clean_out_base, blen);
                e->output_dir[blen] = '/';
                memcpy(e->output_dir + blen + 1u, e->snap.job_id, jlen + 1u);
            }
            e->owns_job_output_dir = true;
        } else {
            size_t blen = strlen(clean_out_base);
            memcpy(e->output_dir, clean_out_base, blen + 1u);
            e->owns_job_output_dir = false;
        }
        e->req.output_dir = e->output_dir;
    } else {
        e->output_dir[0]       = '\0';
        e->owns_job_output_dir = false;
        e->req.output_dir      = NULL;
    }
    snprintf(e->snap.tenant_id, sizeof(e->snap.tenant_id), "%s",
             (req->tenant_id && req->tenant_id[0]) ? req->tenant_id : "default");
    snprintf(e->snap.model_id, sizeof(e->snap.model_id), "%s",
             (req->model_id && req->model_id[0]) ? req->model_id : q->cfg.model_spec.model_id);
    e->req.tenant_id    = e->snap.tenant_id;
    e->req.model_id     = e->snap.model_id;
    e->snap.status      = TRIPI_VIDEO_JOB_QUEUED;
    e->snap.phase       = TRIPI_VIDEO_PHASE_NONE;
    e->snap.format      = req->format;
    e->snap.width       = req->width;
    e->snap.height      = req->height;
    e->snap.n_frames    = req->n_frames;
    e->snap.fps         = req->fps ? req->fps : 16u;
    e->snap.total_steps = req->steps ? req->steps : 20u;
    e->snap.created_at  = (int64_t)time(NULL);

    q->pending_idx[q->pending_tail] = (uint32_t)slot;
    q->pending_tail = (q->pending_tail + 1u) % q->max_queued;
    q->pending_count++;

    if (out_slot) *out_slot = (uint32_t)slot;
    if (out_seq)  *out_seq  = seq;
    if (out_snap) *out_snap = e->snap;

    pthread_cond_signal(&q->cv_work);
    pthread_mutex_unlock(&q->mu);
    return TRIPI_VIDEO_OK;
}

TriPiVideoError tripi_video_queue_submit(TriPiVideoJobQueue *q,
                                         const TriPiVideoAsyncReq *req,
                                         TriPiVideoJobSnapshot *out_snap,
                                         char *err,
                                         size_t err_cap) {
    return video_queue_submit_internal(q, req, false, NULL, NULL, out_snap, err, err_cap);
}

TriPiVideoError tripi_video_queue_run_sync(TriPiVideoJobQueue *q,
                                           const TriPiVideoAsyncReq *req,
                                           TriPiVideoJobSnapshot *out_snap,
                                           char *err,
                                           size_t err_cap) {
    uint32_t slot = 0u;
    uint64_t seq  = 0u;
    TriPiVideoError rc = video_queue_submit_internal(q, req, true, &slot, &seq, out_snap, err, err_cap);
    if (rc != TRIPI_VIDEO_OK) return rc;

    pthread_mutex_lock(&q->mu);
    for (;;) {
        VideoJobEntry *e = &q->jobs[slot];
        if (!e->in_use || e->seq != seq) {
            pthread_mutex_unlock(&q->mu);
            set_err(err, err_cap, "video job evicted before completion");
            return TRIPI_VIDEO_ERR_CANCELLED;
        }
        if (e->snap.status == TRIPI_VIDEO_JOB_COMPLETED ||
            e->snap.status == TRIPI_VIDEO_JOB_FAILED ||
            e->snap.status == TRIPI_VIDEO_JOB_CANCELLED) {
            if (out_snap) *out_snap = e->snap;
            TriPiVideoJobStatus st = e->snap.status;
            if (st != TRIPI_VIDEO_JOB_COMPLETED && e->snap.error_message[0]) {
                set_err(err, err_cap, "%s", e->snap.error_message);
            }
            if (e->waiter_pins > 0u) e->waiter_pins--;
            pthread_mutex_unlock(&q->mu);
            if (st == TRIPI_VIDEO_JOB_COMPLETED) return TRIPI_VIDEO_OK;
            if (st == TRIPI_VIDEO_JOB_CANCELLED) return TRIPI_VIDEO_ERR_CANCELLED;
            return TRIPI_VIDEO_ERR_BACKEND_FAILED;
        }
        pthread_cond_wait(&q->cv_done, &q->mu);
    }
}

static VideoJobEntry *video_queue_lookup_locked(TriPiVideoJobQueue *q,
                                                const char *job_id,
                                                const char *tenant_id) {
    if (!q || !job_id || !job_id[0]) return NULL;
    for (uint32_t i = 0u; i < q->max_jobs; i++) {
        VideoJobEntry *e = &q->jobs[i];
        if (e->in_use && strcmp(e->snap.job_id, job_id) == 0) {
            if (!video_tenant_matches(e->snap.tenant_id, tenant_id)) return NULL;
            return e;
        }
    }
    return NULL;
}

TriPiVideoError tripi_video_queue_get(TriPiVideoJobQueue *q,
                                      const char *job_id,
                                      const char *tenant_id,
                                      TriPiVideoJobSnapshot *out_snap) {
    if (!q || !job_id || !out_snap) return TRIPI_VIDEO_ERR_INVALID_ARG;
    pthread_mutex_lock(&q->mu);
    VideoJobEntry *e = video_queue_lookup_locked(q, job_id, tenant_id);
    if (!e) {
        pthread_mutex_unlock(&q->mu);
        return TRIPI_VIDEO_ERR_INVALID_ARG;
    }
    *out_snap = e->snap;
    pthread_mutex_unlock(&q->mu);
    return TRIPI_VIDEO_OK;
}

TriPiVideoError tripi_video_queue_get_content(TriPiVideoJobQueue *q,
                                              const char *job_id,
                                              const char *tenant_id,
                                              uint8_t **out_data,
                                              size_t *out_len,
                                              char out_content_type[TRIPI_VIDEO_CONTENT_TYPE_MAX],
                                              char out_sha256[TRIPI_SHA256_HEX]) {
    if (!q || !job_id || !out_data || !out_len) return TRIPI_VIDEO_ERR_INVALID_ARG;
    *out_data = NULL;
    *out_len  = 0u;
    pthread_mutex_lock(&q->mu);
    VideoJobEntry *e = video_queue_lookup_locked(q, job_id, tenant_id);
    if (!e || e->snap.status != TRIPI_VIDEO_JOB_COMPLETED ||
        !e->output.data || e->output.data_len == 0u) {
        pthread_mutex_unlock(&q->mu);
        return TRIPI_VIDEO_ERR_INVALID_ARG;
    }
    uint8_t *copy = (uint8_t *)malloc(e->output.data_len);
    if (!copy) {
        pthread_mutex_unlock(&q->mu);
        return TRIPI_VIDEO_ERR_OOM;
    }
    memcpy(copy, e->output.data, e->output.data_len);
    *out_data = copy;
    *out_len  = e->output.data_len;
    if (out_content_type) {
        snprintf(out_content_type, TRIPI_VIDEO_CONTENT_TYPE_MAX, "%s", e->snap.content_type);
    }
    if (out_sha256) {
        snprintf(out_sha256, TRIPI_SHA256_HEX, "%s", e->snap.sha256_hex);
    }
    pthread_mutex_unlock(&q->mu);
    return TRIPI_VIDEO_OK;
}

TriPiVideoError tripi_video_queue_cancel(TriPiVideoJobQueue *q,
                                         const char *job_id,
                                         const char *tenant_id,
                                         TriPiVideoJobSnapshot *out_snap) {
    if (!q || !job_id) return TRIPI_VIDEO_ERR_INVALID_ARG;
    pthread_mutex_lock(&q->mu);
    VideoJobEntry *e = video_queue_lookup_locked(q, job_id, tenant_id);
    if (!e) {
        pthread_mutex_unlock(&q->mu);
        return TRIPI_VIDEO_ERR_INVALID_ARG;
    }
    if (e->completion_committed) {
        /* Completion has already linearized before this cancel; wait for
         * on_complete_fn publication (unless called on the worker thread) and
         * return the completed snapshot without orphaning artifacts. */
        if (!pthread_equal(pthread_self(), q->worker)) {
            e->waiter_pins++;
            while (e->completion_committed) {
                pthread_cond_wait(&q->cv_done, &q->mu);
            }
            if (out_snap) *out_snap = e->snap;
            if (e->waiter_pins > 0u) e->waiter_pins--;
            pthread_mutex_unlock(&q->mu);
            return TRIPI_VIDEO_OK;
        }
        if (out_snap) *out_snap = e->snap;
        pthread_mutex_unlock(&q->mu);
        return TRIPI_VIDEO_OK;
    }
    if (e->snap.status == TRIPI_VIDEO_JOB_QUEUED) {
        tripi_video_cancel_signal(&e->cancel);
        uint32_t slot = (uint32_t)(e - q->jobs);
        uint32_t write_k = 0u;
        for (uint32_t read_k = 0u; read_k < q->pending_count; read_k++) {
            uint32_t cur_slot = q->pending_idx[(q->pending_head + read_k) % q->max_queued];
            if (cur_slot == slot) continue;
            q->pending_idx[(q->pending_head + write_k) % q->max_queued] = cur_slot;
            write_k++;
        }
        q->pending_count = write_k;
        q->pending_tail  = (q->pending_head + q->pending_count) % q->max_queued;

        e->snap.status      = TRIPI_VIDEO_JOB_CANCELLED;
        e->snap.finished_at = (int64_t)time(NULL);
        snprintf(e->snap.error_message, sizeof(e->snap.error_message), "%s", "video job cancelled");
        pthread_cond_broadcast(&q->cv_done);
    } else if (e->snap.status == TRIPI_VIDEO_JOB_RUNNING) {
        tripi_video_cancel_signal(&e->cancel);
    }
    if (out_snap) *out_snap = e->snap;
    pthread_mutex_unlock(&q->mu);
    return TRIPI_VIDEO_OK;
}

size_t tripi_video_queue_list(TriPiVideoJobQueue *q,
                              const char *tenant_id,
                              TriPiVideoJobSnapshot *out_items,
                              size_t max_items) {
    if (!q || !out_items || max_items == 0u) return 0u;
    pthread_mutex_lock(&q->mu);
    size_t count = 0u;
    /* Collect matching slots sorted by seq descending */
    for (uint32_t pass = 0u; pass < q->max_jobs && count < max_items; pass++) {
        int best = -1;
        uint64_t best_seq = 0u;
        for (uint32_t i = 0u; i < q->max_jobs; i++) {
            VideoJobEntry *e = &q->jobs[i];
            if (!e->in_use || !video_tenant_matches(e->snap.tenant_id, tenant_id)) continue;
            bool already = false;
            for (size_t k = 0u; k < count; k++) {
                if (strcmp(out_items[k].job_id, e->snap.job_id) == 0) {
                    already = true;
                    break;
                }
            }
            if (!already && e->seq > best_seq) {
                best_seq = e->seq;
                best = (int)i;
            }
        }
        if (best < 0) break;
        out_items[count++] = q->jobs[best].snap;
    }
    pthread_mutex_unlock(&q->mu);
    return count;
}
