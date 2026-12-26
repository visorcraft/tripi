/*
 * tripi_kv_profile.c - Request-selectable KV precision profiles, heterogeneous
 *                      per-slot allocator, layout-aware batching predicates,
 *                      and checkpoint layout identity guards (X3).
 */
#ifndef _DEFAULT_SOURCE
#define _DEFAULT_SOURCE
#endif
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include "tripi_kv_profile.h"
#include "tripi_anon_kv.h"

#include <limits.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---- Internal helpers ---- */

static void set_err(char *buf, size_t cap, const char *fmt, ...) {
    if (!buf || cap == 0u || !fmt) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, cap, fmt, ap);
    va_end(ap);
}

static inline bool is_pow2_u32(uint32_t v) {
    return (v != 0u) && ((v & (v - 1u)) == 0u);
}

static inline bool checked_add_size(size_t a, size_t b, size_t *out) {
    if (a > SIZE_MAX - b) return false;
    *out = a + b;
    return true;
}

static inline bool checked_mul_size(size_t a, size_t b, size_t *out) {
    if (a != 0u && b > SIZE_MAX / a) return false;
    *out = a * b;
    return true;
}

static inline bool checked_add_u32(uint32_t a, uint32_t b, uint32_t *out) {
    if (a > UINT32_MAX - b) return false;
    *out = a + b;
    return true;
}

static inline uint32_t effective_layout_version(uint32_t v) {
    return (v == 0u) ? TRIPI_KV_PROFILE_LAYOUT_VERSION : v;
}

static void sha256_feed_u32_le(TriPiSha256 *ctx, uint32_t v) {
    uint8_t b[4];
    b[0] = (uint8_t)(v & 0xFFu);
    b[1] = (uint8_t)((v >> 8) & 0xFFu);
    b[2] = (uint8_t)((v >> 16) & 0xFFu);
    b[3] = (uint8_t)((v >> 24) & 0xFFu);
    tripi_sha256_update(ctx, b, sizeof(b));
}

static void sha256_feed_u64_le(TriPiSha256 *ctx, uint64_t v) {
    uint8_t b[8];
    for (int i = 0; i < 8; i++) {
        b[i] = (uint8_t)((v >> (i * 8)) & 0xFFu);
    }
    tripi_sha256_update(ctx, b, sizeof(b));
}

static void sha256_feed_str(TriPiSha256 *ctx, const char *s, size_t max_len) {
    size_t len = 0u;
    if (s) {
        while (len < max_len && s[len] != '\0') len++;
    }
    sha256_feed_u32_le(ctx, (uint32_t)len);
    if (len > 0u) {
        tripi_sha256_update(ctx, s, len);
    }
}

/* ---- Allocation-time vs per-slot configuration inventory ---- */

static const TriPiKvParamInventoryEntry g_kv_param_inventory[] = {
    {
        "model_id",
        TRIPI_KV_SCOPE_ALLOC_TIME,
        true,
        true,
        "Model / architecture identity fixed at load time."
    },
    {
        "n_layers",
        TRIPI_KV_SCOPE_ALLOC_TIME,
        true,
        true,
        "Total KV-bearing attention layers fixed by model weights."
    },
    {
        "n_swa_layers",
        TRIPI_KV_SCOPE_ALLOC_TIME,
        true,
        true,
        "Count of sliding-window attention layers fixed by model architecture."
    },
    {
        "kv_heads",
        TRIPI_KV_SCOPE_ALLOC_TIME,
        true,
        true,
        "Attention KV head count fixed by model weights."
    },
    {
        "head_dim",
        TRIPI_KV_SCOPE_ALLOC_TIME,
        true,
        true,
        "Attention head dimension fixed by model weights."
    },
    {
        "recurrent_state_bytes",
        TRIPI_KV_SCOPE_ALLOC_TIME,
        true,
        true,
        "Fixed per-slot recurrent (GDN/ShortConv/Mamba) state size."
    },
    {
        "fixed_graph_restricted",
        TRIPI_KV_SCOPE_ALLOC_TIME,
        true,
        true,
        "Static compiled graph flag (e.g. Gemma-4 .tnpu fixed ring)."
    },
    {
        "codec",
        TRIPI_KV_SCOPE_FIXED_GRAPH_LOCKED,
        true,
        true,
        "KV quantization codec (F16, Q8_0, K8V4_HAD, HAD4, HAD3); locked on fixed-graph backends."
    },
    {
        "tmax",
        TRIPI_KV_SCOPE_FIXED_GRAPH_LOCKED,
        true,
        true,
        "Per-slot logical context ceiling; locked on fixed-graph backends."
    },
    {
        "swa_window",
        TRIPI_KV_SCOPE_FIXED_GRAPH_LOCKED,
        true,
        true,
        "Per-slot sliding-window length (0 = full attention); locked on fixed-graph backends."
    },
    {
        "sink_tokens",
        TRIPI_KV_SCOPE_FIXED_GRAPH_LOCKED,
        true,
        true,
        "Per-slot pinned attention sink prefix length; locked on fixed-graph backends."
    },
    {
        "recent_bf16_cap",
        TRIPI_KV_SCOPE_FIXED_GRAPH_LOCKED,
        true,
        true,
        "Exact BF16 recent-token ring capacity paired with Hadamard cold archive."
    },
    {
        "profile_name",
        TRIPI_KV_SCOPE_PER_SLOT,
        false,
        false,
        "Human-readable profile label; does not affect physical layout or checkpoint digest."
    },
};

const TriPiKvParamInventoryEntry *tripi_kv_profile_param_inventory(size_t *out_count) {
    if (out_count) {
        *out_count = sizeof(g_kv_param_inventory) / sizeof(g_kv_param_inventory[0]);
    }
    return g_kv_param_inventory;
}

/* ---- Codec metadata & exact head-byte formulas (consistent with tripi_kv_hadamard.c) ---- */

const char *tripi_kv_codec_name(TriPiKvCodec codec) {
    switch (codec) {
        case TRIPI_KV_CODEC_F16:      return "f16";
        case TRIPI_KV_CODEC_Q8_0:     return "q8_0";
        case TRIPI_KV_CODEC_K8V4_HAD: return "k8v4_had";
        case TRIPI_KV_CODEC_HAD4:     return "had4";
        case TRIPI_KV_CODEC_HAD3:     return "had3";
        default:                      return "unknown";
    }
}

int tripi_kv_codec_parse(const char *name, TriPiKvCodec *out_codec) {
    if (!name || !out_codec) return TRIPI_KV_ERR_INVALID;
    if (strcmp(name, "f16") == 0 || strcmp(name, "F16") == 0) {
        *out_codec = TRIPI_KV_CODEC_F16;
        return TRIPI_KV_OK;
    }
    if (strcmp(name, "q8_0") == 0 || strcmp(name, "Q8_0") == 0 || strcmp(name, "q8") == 0) {
        *out_codec = TRIPI_KV_CODEC_Q8_0;
        return TRIPI_KV_OK;
    }
    if (strcmp(name, "k8v4_had") == 0 || strcmp(name, "K8V4_HAD") == 0) {
        *out_codec = TRIPI_KV_CODEC_K8V4_HAD;
        return TRIPI_KV_OK;
    }
    if (strcmp(name, "had4") == 0 || strcmp(name, "HAD4") == 0) {
        *out_codec = TRIPI_KV_CODEC_HAD4;
        return TRIPI_KV_OK;
    }
    if (strcmp(name, "had3") == 0 || strcmp(name, "HAD3") == 0) {
        *out_codec = TRIPI_KV_CODEC_HAD3;
        return TRIPI_KV_OK;
    }
    return TRIPI_KV_ERR_UNSUPPORTED;
}

uint32_t tripi_kv_codec_bit(TriPiKvCodec codec) {
    switch (codec) {
        case TRIPI_KV_CODEC_F16:      return TRIPI_KV_CODEC_BIT_F16;
        case TRIPI_KV_CODEC_Q8_0:     return TRIPI_KV_CODEC_BIT_Q8_0;
        case TRIPI_KV_CODEC_K8V4_HAD: return TRIPI_KV_CODEC_BIT_K8V4_HAD;
        case TRIPI_KV_CODEC_HAD4:     return TRIPI_KV_CODEC_BIT_HAD4;
        case TRIPI_KV_CODEC_HAD3:     return TRIPI_KV_CODEC_BIT_HAD3;
        default:                      return 0u;
    }
}

int tripi_kv_codec_to_format(TriPiKvCodec codec, TriPiKvFormat *out_k, TriPiKvFormat *out_v) {
    if (!out_k || !out_v) return TRIPI_KV_ERR_INVALID;
    switch (codec) {
        case TRIPI_KV_CODEC_F16:
            *out_k = TRIPI_KV_F16;
            *out_v = TRIPI_KV_F16;
            return TRIPI_KV_OK;
        case TRIPI_KV_CODEC_Q8_0:
            *out_k = TRIPI_KV_Q8_0;
            *out_v = TRIPI_KV_Q8_0;
            return TRIPI_KV_OK;
        case TRIPI_KV_CODEC_K8V4_HAD:
            *out_k = TRIPI_KV_Q8_0;
            *out_v = TRIPI_KV_HAD4;
            return TRIPI_KV_OK;
        case TRIPI_KV_CODEC_HAD4:
            *out_k = TRIPI_KV_HAD4;
            *out_v = TRIPI_KV_HAD4;
            return TRIPI_KV_OK;
        case TRIPI_KV_CODEC_HAD3:
            *out_k = TRIPI_KV_HAD3;
            *out_v = TRIPI_KV_HAD3;
            return TRIPI_KV_OK;
        default:
            return TRIPI_KV_ERR_UNSUPPORTED;
    }
}

const char *tripi_kv_profile_status_str(TriPiKvProfileStatus status) {
    switch (status) {
        case TRIPI_KV_OK:              return "ok";
        case TRIPI_KV_ERR_INVALID:     return "invalid_argument";
        case TRIPI_KV_ERR_UNSUPPORTED: return "unsupported";
        case TRIPI_KV_ERR_FIXED_GRAPH: return "fixed_graph_restricted";
        case TRIPI_KV_ERR_OVERFLOW:    return "integer_overflow";
        case TRIPI_KV_ERR_OOM:         return "out_of_memory";
        case TRIPI_KV_ERR_NO_MATCH:    return "no_matching_profile";
        case TRIPI_KV_ERR_BOUNDS:      return "position_out_of_bounds";
        case TRIPI_KV_ERR_STALE:       return "stale_slot_handle";
        case TRIPI_KV_ERR_EVICTED:     return "swa_evicted_position";
        case TRIPI_KV_ERR_LAYOUT_DIFF: return "checkpoint_layout_mismatch";
        default:                       return "unknown_error";
    }
}

static bool codec_head_kv_bytes(uint32_t head_dim, TriPiKvCodec codec,
                                size_t *out_k_bytes, size_t *out_v_bytes) {
    if (head_dim == 0u || !out_k_bytes || !out_v_bytes) return false;
    switch (codec) {
        case TRIPI_KV_CODEC_F16: {
            size_t b = 0u;
            if (!checked_mul_size((size_t)head_dim, 2u, &b)) return false;
            *out_k_bytes = b;
            *out_v_bytes = b;
            return true;
        }
        case TRIPI_KV_CODEC_Q8_0: {
            if ((head_dim % 32u) != 0u) return false;
            size_t b = 0u;
            if (!checked_mul_size((size_t)(head_dim / 32u), 34u, &b)) return false;
            *out_k_bytes = b;
            *out_v_bytes = b;
            return true;
        }
        case TRIPI_KV_CODEC_K8V4_HAD: {
            if (head_dim < 32u || !is_pow2_u32(head_dim)) return false;
            size_t kb = 0u, vb = 0u;
            if (!checked_mul_size((size_t)(head_dim / 32u), 34u, &kb)) return false;
            if (!checked_mul_size((size_t)(head_dim / 32u), 18u, &vb)) return false;
            *out_k_bytes = kb;
            *out_v_bytes = vb;
            return true;
        }
        case TRIPI_KV_CODEC_HAD4: {
            if (head_dim < 32u || !is_pow2_u32(head_dim)) return false;
            size_t b = 0u;
            if (!checked_mul_size((size_t)(head_dim / 32u), 18u, &b)) return false;
            *out_k_bytes = b;
            *out_v_bytes = b;
            return true;
        }
        case TRIPI_KV_CODEC_HAD3: {
            if (head_dim < 32u || !is_pow2_u32(head_dim)) return false;
            size_t bits = 0u, packed = 0u, b = 0u;
            if (!checked_mul_size((size_t)head_dim, 3u, &bits)) return false;
            if (!checked_add_size(bits, 7u, &packed)) return false;
            packed /= 8u;
            if (!checked_add_size(packed, 2u, &b)) return false;
            *out_k_bytes = b;
            *out_v_bytes = b;
            return true;
        }
        default:
            return false;
    }
}

static bool codec_is_hadamard(TriPiKvCodec codec) {
    return codec == TRIPI_KV_CODEC_K8V4_HAD ||
           codec == TRIPI_KV_CODEC_HAD4 ||
           codec == TRIPI_KV_CODEC_HAD3;
}

static uint32_t effective_fixed_flags(const TriPiKvAllocConfig *alloc) {
    uint32_t f = alloc->fixed_graph_flags;
    if (alloc->fixed_graph_restricted) {
        f |= TRIPI_KV_FIXED_GRAPH_RING |
             TRIPI_KV_FIXED_GRAPH_CODEC |
             TRIPI_KV_FIXED_GRAPH_TMAX |
             TRIPI_KV_FIXED_GRAPH_WINDOW |
             TRIPI_KV_FIXED_GRAPH_RECENT;
    } else if (f & TRIPI_KV_FIXED_GRAPH_RING) {
        f |= TRIPI_KV_FIXED_GRAPH_CODEC |
             TRIPI_KV_FIXED_GRAPH_TMAX |
             TRIPI_KV_FIXED_GRAPH_WINDOW |
             TRIPI_KV_FIXED_GRAPH_RECENT;
    }
    return f;
}

static int validate_profile_core(
    const TriPiKvAllocConfig *alloc,
    const TriPiKvSlotProfile *prof,
    bool check_fixed_locks,
    char *err_buf,
    size_t err_cap
) {
    if (!alloc || !prof) {
        set_err(err_buf, err_cap, "NULL alloc config or slot profile");
        return TRIPI_KV_ERR_INVALID;
    }

    uint32_t cbit = tripi_kv_codec_bit(prof->codec);
    if (cbit == 0u) {
        set_err(err_buf, err_cap, "unknown KV codec %d", (int)prof->codec);
        return TRIPI_KV_ERR_UNSUPPORTED;
    }
    if ((alloc->supported_codec_mask & cbit) == 0u) {
        set_err(err_buf, err_cap, "KV codec '%s' is not supported by backend '%s'",
                tripi_kv_codec_name(prof->codec), alloc->model_id);
        return TRIPI_KV_ERR_UNSUPPORTED;
    }

    uint32_t ver = effective_layout_version(prof->layout_version);
    if (ver != TRIPI_KV_PROFILE_LAYOUT_VERSION) {
        set_err(err_buf, err_cap, "unsupported KV layout_version %u", ver);
        return TRIPI_KV_ERR_UNSUPPORTED;
    }
    if ((prof->layout_flags & ~TRIPI_KV_LAYOUT_FLAG_FIXED_RING) != 0u) {
        set_err(err_buf, err_cap, "unknown KV layout_flags 0x%x", prof->layout_flags);
        return TRIPI_KV_ERR_UNSUPPORTED;
    }

    if (prof->tmax == 0u || prof->tmax > alloc->max_tmax) {
        set_err(err_buf, err_cap, "tmax=%u outside valid range [1, %u]",
                prof->tmax, alloc->max_tmax);
        return TRIPI_KV_ERR_INVALID;
    }
    if (prof->sink_tokens >= prof->tmax) {
        set_err(err_buf, err_cap, "sink_tokens=%u must be < tmax=%u",
                prof->sink_tokens, prof->tmax);
        return TRIPI_KV_ERR_INVALID;
    }
    if (prof->swa_window > 0u) {
        if (prof->sink_tokens >= prof->swa_window) {
            set_err(err_buf, err_cap, "sink_tokens=%u must be < swa_window=%u",
                    prof->sink_tokens, prof->swa_window);
            return TRIPI_KV_ERR_INVALID;
        }
    } else if (alloc->n_swa_layers > 0u && alloc->n_swa_layers == alloc->n_layers) {
        /* All layers are declared SWA, so swa_window=0 is allowed (full window = tmax). */
    }

    if (prof->recent_bf16_cap > 0u && !codec_is_hadamard(prof->codec)) {
        set_err(err_buf, err_cap, "recent_bf16_cap=%u requires a Hadamard codec (got %s)",
                prof->recent_bf16_cap, tripi_kv_codec_name(prof->codec));
        return TRIPI_KV_ERR_INVALID;
    }

    /* Validate head_dim compatibility with codec for full and SWA heads. */
    size_t kb = 0u, vb = 0u;
    if (!codec_head_kv_bytes(alloc->head_dim, prof->codec, &kb, &vb)) {
        set_err(err_buf, err_cap, "head_dim=%u is incompatible with codec '%s'",
                alloc->head_dim, tripi_kv_codec_name(prof->codec));
        return TRIPI_KV_ERR_UNSUPPORTED;
    }
    uint32_t swa_hd = (alloc->swa_head_dim > 0u) ? alloc->swa_head_dim : alloc->head_dim;
    if ((alloc->n_swa_layers > 0u || prof->swa_window > 0u) &&
        !codec_head_kv_bytes(swa_hd, prof->codec, &kb, &vb)) {
        set_err(err_buf, err_cap, "swa_head_dim=%u is incompatible with codec '%s'",
                swa_hd, tripi_kv_codec_name(prof->codec));
        return TRIPI_KV_ERR_UNSUPPORTED;
    }

    if (check_fixed_locks) {
        uint32_t locks = effective_fixed_flags(alloc);
        if (locks != TRIPI_KV_FIXED_GRAPH_NONE) {
            const TriPiKvSlotProfile *fp = &alloc->fixed_profile;
            if ((locks & TRIPI_KV_FIXED_GRAPH_CODEC) && prof->codec != fp->codec) {
                set_err(err_buf, err_cap,
                        "fixed-graph restriction on '%s': codec '%s' cannot override fixed '%s'",
                        alloc->model_id, tripi_kv_codec_name(prof->codec),
                        tripi_kv_codec_name(fp->codec));
                return TRIPI_KV_ERR_FIXED_GRAPH;
            }
            if ((locks & TRIPI_KV_FIXED_GRAPH_TMAX) && prof->tmax != fp->tmax) {
                set_err(err_buf, err_cap,
                        "fixed-graph restriction on '%s': tmax=%u cannot override fixed tmax=%u",
                        alloc->model_id, prof->tmax, fp->tmax);
                return TRIPI_KV_ERR_FIXED_GRAPH;
            }
            if ((locks & TRIPI_KV_FIXED_GRAPH_WINDOW) &&
                (prof->swa_window != fp->swa_window || prof->sink_tokens != fp->sink_tokens)) {
                set_err(err_buf, err_cap,
                        "fixed-graph restriction on '%s': (swa=%u, sinks=%u) cannot override fixed (%u, %u)",
                        alloc->model_id, prof->swa_window, prof->sink_tokens,
                        fp->swa_window, fp->sink_tokens);
                return TRIPI_KV_ERR_FIXED_GRAPH;
            }
            if ((locks & TRIPI_KV_FIXED_GRAPH_RECENT) &&
                prof->recent_bf16_cap != fp->recent_bf16_cap) {
                set_err(err_buf, err_cap,
                        "fixed-graph restriction on '%s': recent_bf16_cap=%u cannot override fixed %u",
                        alloc->model_id, prof->recent_bf16_cap, fp->recent_bf16_cap);
                return TRIPI_KV_ERR_FIXED_GRAPH;
            }
            if ((locks & TRIPI_KV_FIXED_GRAPH_RING) &&
                prof->layout_flags != fp->layout_flags) {
                set_err(err_buf, err_cap,
                        "fixed-graph restriction on '%s': layout_flags=0x%x must match fixed 0x%x",
                        alloc->model_id, prof->layout_flags, fp->layout_flags);
                return TRIPI_KV_ERR_FIXED_GRAPH;
            }
        }
    }

    return TRIPI_KV_OK;
}

int tripi_kv_alloc_config_validate(
    const TriPiKvAllocConfig *alloc,
    char *err_buf,
    size_t err_cap
) {
    if (!alloc) {
        set_err(err_buf, err_cap, "NULL TriPiKvAllocConfig");
        return TRIPI_KV_ERR_INVALID;
    }
    if (alloc->n_layers == 0u || alloc->kv_heads == 0u || alloc->head_dim == 0u) {
        set_err(err_buf, err_cap, "invalid KV geometry (n_layers=%u, kv_heads=%u, head_dim=%u)",
                alloc->n_layers, alloc->kv_heads, alloc->head_dim);
        return TRIPI_KV_ERR_INVALID;
    }
    if (alloc->n_swa_layers > alloc->n_layers) {
        set_err(err_buf, err_cap, "n_swa_layers=%u exceeds n_layers=%u",
                alloc->n_swa_layers, alloc->n_layers);
        return TRIPI_KV_ERR_INVALID;
    }
    if (alloc->max_tmax == 0u) {
        set_err(err_buf, err_cap, "max_tmax must be > 0");
        return TRIPI_KV_ERR_INVALID;
    }
    if ((alloc->supported_codec_mask & TRIPI_KV_CODEC_BIT_ALL) == 0u ||
        (alloc->supported_codec_mask & ~TRIPI_KV_CODEC_BIT_ALL) != 0u) {
        set_err(err_buf, err_cap, "invalid supported_codec_mask 0x%x", alloc->supported_codec_mask);
        return TRIPI_KV_ERR_INVALID;
    }
    if (effective_fixed_flags(alloc) != TRIPI_KV_FIXED_GRAPH_NONE) {
        int rc = validate_profile_core(alloc, &alloc->fixed_profile, false, err_buf, err_cap);
        if (rc != TRIPI_KV_OK) {
            return rc;
        }
    }
    return TRIPI_KV_OK;
}

int tripi_kv_profile_validate(
    const TriPiKvAllocConfig *alloc,
    const TriPiKvSlotProfile *prof,
    char *err_buf,
    size_t err_cap
) {
    int rc = tripi_kv_alloc_config_validate(alloc, err_buf, err_cap);
    if (rc != TRIPI_KV_OK) return rc;
    return validate_profile_core(alloc, prof, true, err_buf, err_cap);
}

static int compute_layer_group_bytes(
    uint32_t n_group_layers,
    uint32_t kv_heads,
    uint32_t head_dim,
    uint32_t phys_tokens,
    TriPiKvCodec codec,
    uint32_t recent_bf16_cap,
    size_t *out_bytes
) {
    if (n_group_layers == 0u || phys_tokens == 0u) {
        *out_bytes = 0u;
        return TRIPI_KV_OK;
    }
    size_t k_hb = 0u, v_hb = 0u;
    if (!codec_head_kv_bytes(head_dim, codec, &k_hb, &v_hb)) {
        return TRIPI_KV_ERR_UNSUPPORTED;
    }
    size_t kv_hb = 0u, cold_tok_bytes = 0u;
    if (!checked_add_size(k_hb, v_hb, &kv_hb)) return TRIPI_KV_ERR_OVERFLOW;
    if (!checked_mul_size(kv_hb, (size_t)kv_heads, &cold_tok_bytes)) return TRIPI_KV_ERR_OVERFLOW;

    uint32_t eff_recent = 0u;
    if (recent_bf16_cap > 0u && codec_is_hadamard(codec)) {
        eff_recent = (recent_bf16_cap < phys_tokens) ? recent_bf16_cap : phys_tokens;
    }
    uint32_t cold_tokens = phys_tokens - eff_recent;

    size_t cold_bytes = 0u;
    if (!checked_mul_size((size_t)cold_tokens, cold_tok_bytes, &cold_bytes)) {
        return TRIPI_KV_ERR_OVERFLOW;
    }

    size_t hot_bytes = 0u;
    if (eff_recent > 0u) {
        /* BF16 K + BF16 V = 4 bytes per head element */
        size_t hot_hb = 0u, hot_tok = 0u;
        if (!checked_mul_size((size_t)head_dim, 4u, &hot_hb)) return TRIPI_KV_ERR_OVERFLOW;
        if (!checked_mul_size(hot_hb, (size_t)kv_heads, &hot_tok)) return TRIPI_KV_ERR_OVERFLOW;
        if (!checked_mul_size((size_t)eff_recent, hot_tok, &hot_bytes)) return TRIPI_KV_ERR_OVERFLOW;
    }

    size_t per_layer = 0u;
    if (!checked_add_size(cold_bytes, hot_bytes, &per_layer)) return TRIPI_KV_ERR_OVERFLOW;
    if (!checked_mul_size(per_layer, (size_t)n_group_layers, out_bytes)) {
        return TRIPI_KV_ERR_OVERFLOW;
    }
    return TRIPI_KV_OK;
}

int tripi_kv_profile_slot_bytes(
    const TriPiKvAllocConfig *alloc,
    const TriPiKvSlotProfile *prof,
    size_t *out_bytes
) {
    if (!out_bytes) return TRIPI_KV_ERR_INVALID;
    *out_bytes = 0u;

    int rc = tripi_kv_profile_validate(alloc, prof, NULL, 0u);
    if (rc != TRIPI_KV_OK) return rc;

    uint32_t eff_swa_layers = 0u;
    if (prof->swa_window > 0u) {
        eff_swa_layers = (alloc->n_swa_layers > 0u) ? alloc->n_swa_layers : alloc->n_layers;
    }
    uint32_t eff_full_layers = alloc->n_layers - eff_swa_layers;

    uint32_t swa_phys_tokens = prof->tmax;
    if (prof->swa_window > 0u) {
        uint32_t swa_sum = 0u;
        if (checked_add_u32(prof->swa_window, prof->sink_tokens, &swa_sum) &&
            swa_sum < prof->tmax) {
            swa_phys_tokens = swa_sum;
        }
    }

    size_t full_bytes = 0u;
    rc = compute_layer_group_bytes(
        eff_full_layers, alloc->kv_heads, alloc->head_dim,
        prof->tmax, prof->codec, prof->recent_bf16_cap, &full_bytes
    );
    if (rc != TRIPI_KV_OK) return rc;

    uint32_t swa_heads = (alloc->swa_kv_heads > 0u) ? alloc->swa_kv_heads : alloc->kv_heads;
    uint32_t swa_hd    = (alloc->swa_head_dim > 0u) ? alloc->swa_head_dim : alloc->head_dim;
    size_t swa_bytes = 0u;
    rc = compute_layer_group_bytes(
        eff_swa_layers, swa_heads, swa_hd,
        swa_phys_tokens, prof->codec, prof->recent_bf16_cap, &swa_bytes
    );
    if (rc != TRIPI_KV_OK) return rc;

    size_t total = 0u;
    if (!checked_add_size(full_bytes, swa_bytes, &total)) return TRIPI_KV_ERR_OVERFLOW;
    if (!checked_add_size(total, alloc->recurrent_state_bytes, &total)) {
        return TRIPI_KV_ERR_OVERFLOW;
    }

    /* Align up to 64-byte cacheline boundary (overflow-checked). */
    size_t padded = 0u;
    if (!checked_add_size(total, 63u, &padded)) return TRIPI_KV_ERR_OVERFLOW;
    padded &= ~(size_t)63u;
    if (padded == 0u) padded = 64u;

    *out_bytes = padded;
    return TRIPI_KV_OK;
}

/* ---- Preallocated Profile Dispatcher ---- */

int tripi_kv_profile_select_prealloc(
    const TriPiKvAllocConfig *alloc,
    const TriPiKvSlotProfile *profiles,
    size_t n_profiles,
    const TriPiKvProfileRequest *req,
    size_t *out_index,
    size_t *out_slot_bytes,
    char *err_buf,
    size_t err_cap
) {
    if (!alloc || !profiles || n_profiles == 0u || !req || !out_index) {
        set_err(err_buf, err_cap, "invalid arguments to tripi_kv_profile_select_prealloc");
        return TRIPI_KV_ERR_INVALID;
    }
    int rc = tripi_kv_alloc_config_validate(alloc, err_buf, err_cap);
    if (rc != TRIPI_KV_OK) return rc;

    if (req->required_tmax == 0u) {
        set_err(err_buf, err_cap, "required_tmax must be > 0");
        return TRIPI_KV_ERR_INVALID;
    }
    if (tripi_kv_codec_bit(req->preferred_codec) == 0u) {
        set_err(err_buf, err_cap, "unknown preferred_codec %d", (int)req->preferred_codec);
        return TRIPI_KV_ERR_UNSUPPORTED;
    }

    /* Fail fast with TRIPI_KV_ERR_FIXED_GRAPH if fixed-graph locks explicitly forbid request. */
    uint32_t locks = effective_fixed_flags(alloc);
    if (locks != TRIPI_KV_FIXED_GRAPH_NONE) {
        const TriPiKvSlotProfile *fp = &alloc->fixed_profile;
        if ((locks & TRIPI_KV_FIXED_GRAPH_CODEC) && req->strict_codec &&
            req->preferred_codec != fp->codec) {
            set_err(err_buf, err_cap,
                    "fixed-graph backend '%s' forbids strict codec '%s' (fixed '%s')",
                    alloc->model_id, tripi_kv_codec_name(req->preferred_codec),
                    tripi_kv_codec_name(fp->codec));
            return TRIPI_KV_ERR_FIXED_GRAPH;
        }
        if ((locks & TRIPI_KV_FIXED_GRAPH_TMAX) && req->required_tmax > fp->tmax) {
            set_err(err_buf, err_cap,
                    "fixed-graph backend '%s' fixed tmax=%u < required_tmax=%u",
                    alloc->model_id, fp->tmax, req->required_tmax);
            return TRIPI_KV_ERR_FIXED_GRAPH;
        }
        if ((locks & TRIPI_KV_FIXED_GRAPH_WINDOW) && req->require_exact_window &&
            (req->required_swa_window != fp->swa_window ||
             req->required_sink_tokens != fp->sink_tokens)) {
            set_err(err_buf, err_cap,
                    "fixed-graph backend '%s' locks (swa=%u, sinks=%u)",
                    alloc->model_id, fp->swa_window, fp->sink_tokens);
            return TRIPI_KV_ERR_FIXED_GRAPH;
        }
    }

    bool   found = false;
    size_t best_idx = 0u;
    size_t best_bytes = SIZE_MAX;
    uint32_t best_tmax = UINT32_MAX;
    bool   best_codec_exact = false;
    bool   saw_fixed_reject = false;

    for (size_t i = 0u; i < n_profiles; i++) {
        const TriPiKvSlotProfile *p = &profiles[i];
        int vrc = tripi_kv_profile_validate(alloc, p, NULL, 0u);
        if (vrc != TRIPI_KV_OK) {
            if (vrc == TRIPI_KV_ERR_FIXED_GRAPH) saw_fixed_reject = true;
            continue;
        }
        if (p->tmax < req->required_tmax) continue;
        if (req->strict_codec && p->codec != req->preferred_codec) continue;

        if (req->require_exact_window) {
            if (p->swa_window != req->required_swa_window ||
                p->sink_tokens != req->required_sink_tokens) {
                continue;
            }
        } else {
            if (req->required_swa_window > 0u) {
                /* Full attention (swa_window==0) or >= requested window satisfies coverage. */
                if (p->swa_window != 0u && p->swa_window < req->required_swa_window) continue;
            }
            if (p->sink_tokens < req->required_sink_tokens) continue;
        }

        size_t p_bytes = 0u;
        if (tripi_kv_profile_slot_bytes(alloc, p, &p_bytes) != TRIPI_KV_OK) continue;
        if (req->max_bytes_budget > 0u && p_bytes > req->max_bytes_budget) continue;

        bool codec_exact = (p->codec == req->preferred_codec);
        bool better = false;
        if (!found) {
            better = true;
        } else if (codec_exact != best_codec_exact) {
            better = codec_exact;
        } else if (p_bytes != best_bytes) {
            better = (p_bytes < best_bytes);
        } else if (p->tmax != best_tmax) {
            better = (p->tmax < best_tmax);
        }

        if (better) {
            found = true;
            best_idx = i;
            best_bytes = p_bytes;
            best_tmax = p->tmax;
            best_codec_exact = codec_exact;
        }
    }

    if (!found) {
        if (saw_fixed_reject && locks != TRIPI_KV_FIXED_GRAPH_NONE) {
            set_err(err_buf, err_cap, "no preallocated profile satisfies fixed-graph backend '%s'",
                    alloc->model_id);
            return TRIPI_KV_ERR_FIXED_GRAPH;
        }
        set_err(err_buf, err_cap,
                "no preallocated profile matches required_tmax=%u codec=%s (strict=%d)",
                req->required_tmax, tripi_kv_codec_name(req->preferred_codec),
                req->strict_codec ? 1 : 0);
        return TRIPI_KV_ERR_NO_MATCH;
    }

    *out_index = best_idx;
    if (out_slot_bytes) *out_slot_bytes = best_bytes;
    return TRIPI_KV_OK;
}

/* ---- Layout-Aware Batching Predicates ---- */

bool tripi_kv_profiles_batch_compatible(
    const TriPiKvAllocConfig *alloc,
    const TriPiKvSlotProfile *a,
    const TriPiKvSlotProfile *b
) {
    if (!alloc || !a || !b) return false;
    if (tripi_kv_profile_validate(alloc, a, NULL, 0u) != TRIPI_KV_OK) return false;
    if (tripi_kv_profile_validate(alloc, b, NULL, 0u) != TRIPI_KV_OK) return false;

    if (a->codec != b->codec) return false;
    if (a->swa_window != b->swa_window) return false;
    if (a->sink_tokens != b->sink_tokens) return false;
    if (a->recent_bf16_cap != b->recent_bf16_cap) return false;
    if (a->layout_flags != b->layout_flags) return false;
    if (effective_layout_version(a->layout_version) !=
        effective_layout_version(b->layout_version)) {
        return false;
    }

    uint32_t locks = effective_fixed_flags(alloc);
    bool must_match_tmax = !alloc->allow_mixed_tmax_batch ||
                           (locks & (TRIPI_KV_FIXED_GRAPH_RING | TRIPI_KV_FIXED_GRAPH_TMAX)) != 0u ||
                           ((a->layout_flags & TRIPI_KV_LAYOUT_FLAG_FIXED_RING) != 0u);
    if (must_match_tmax && a->tmax != b->tmax) return false;

    return true;
}

bool tripi_kv_profiles_cobatch_all(
    const TriPiKvAllocConfig *alloc,
    const TriPiKvSlotProfile *const *profiles,
    size_t n_profiles
) {
    if (!alloc || !profiles || n_profiles == 0u) return false;
    if (tripi_kv_profile_validate(alloc, profiles[0], NULL, 0u) != TRIPI_KV_OK) return false;
    for (size_t i = 1u; i < n_profiles; i++) {
        if (!tripi_kv_profiles_batch_compatible(alloc, profiles[0], profiles[i])) {
            return false;
        }
    }
    return true;
}

/* ---- Checkpoint Layout Identity & Cross-Layout Restore Guard ---- */

int tripi_kv_profile_identity_hash(
    const TriPiKvAllocConfig *alloc,
    const TriPiKvSlotProfile *prof,
    char out_hex[TRIPI_SHA256_HEX]
) {
    if (!out_hex) return TRIPI_KV_ERR_INVALID;
    out_hex[0] = '\0';

    int rc = tripi_kv_profile_validate(alloc, prof, NULL, 0u);
    if (rc != TRIPI_KV_OK) return rc;

    uint32_t swa_heads = (alloc->swa_kv_heads > 0u) ? alloc->swa_kv_heads : alloc->kv_heads;
    uint32_t swa_hd    = (alloc->swa_head_dim > 0u) ? alloc->swa_head_dim : alloc->head_dim;

    TriPiSha256 sha;
    tripi_sha256_init(&sha);
    static const char tag[] = "tripi.kv.layout.v1";
    tripi_sha256_update(&sha, tag, sizeof(tag) - 1u);

    sha256_feed_str(&sha, alloc->model_id, sizeof(alloc->model_id));
    sha256_feed_u32_le(&sha, alloc->n_layers);
    sha256_feed_u32_le(&sha, alloc->n_swa_layers);
    sha256_feed_u32_le(&sha, alloc->kv_heads);
    sha256_feed_u32_le(&sha, alloc->head_dim);
    sha256_feed_u32_le(&sha, swa_heads);
    sha256_feed_u32_le(&sha, swa_hd);
    sha256_feed_u64_le(&sha, (uint64_t)alloc->recurrent_state_bytes);
    sha256_feed_u32_le(&sha, effective_fixed_flags(alloc));

    sha256_feed_u32_le(&sha, effective_layout_version(prof->layout_version));
    sha256_feed_u32_le(&sha, (uint32_t)prof->codec);
    sha256_feed_u32_le(&sha, prof->tmax);
    sha256_feed_u32_le(&sha, prof->swa_window);
    sha256_feed_u32_le(&sha, prof->sink_tokens);
    sha256_feed_u32_le(&sha, prof->recent_bf16_cap);
    sha256_feed_u32_le(&sha, prof->layout_flags);

    uint8_t digest[TRIPI_SHA256_BYTES];
    tripi_sha256_final(&sha, digest);
    tripi_sha256_hex(digest, out_hex);
    return TRIPI_KV_OK;
}

int tripi_kv_profile_make_ckpt_header(
    const TriPiKvAllocConfig *alloc,
    const TriPiKvSlotProfile *prof,
    uint32_t saved_tokens,
    TriPiKvCheckpointHeader *out_hdr
) {
    if (!out_hdr) return TRIPI_KV_ERR_INVALID;
    memset(out_hdr, 0, sizeof(*out_hdr));

    int rc = tripi_kv_profile_validate(alloc, prof, NULL, 0u);
    if (rc != TRIPI_KV_OK) return rc;
    if (saved_tokens > prof->tmax) return TRIPI_KV_ERR_BOUNDS;

    out_hdr->magic             = TRIPI_KV_CKPT_MAGIC;
    out_hdr->layout_version    = effective_layout_version(prof->layout_version);
    out_hdr->codec             = prof->codec;
    out_hdr->tmax              = prof->tmax;
    out_hdr->swa_window        = prof->swa_window;
    out_hdr->sink_tokens       = prof->sink_tokens;
    out_hdr->recent_bf16_cap   = prof->recent_bf16_cap;
    out_hdr->layout_flags      = prof->layout_flags;
    out_hdr->n_layers          = alloc->n_layers;
    out_hdr->n_swa_layers      = alloc->n_swa_layers;
    out_hdr->kv_heads          = alloc->kv_heads;
    out_hdr->head_dim          = alloc->head_dim;
    out_hdr->fixed_graph_flags = effective_fixed_flags(alloc);
    out_hdr->saved_tokens      = saved_tokens;

    return tripi_kv_profile_identity_hash(alloc, prof, out_hdr->layout_digest);
}

bool tripi_kv_profile_ckpt_compatible(
    const TriPiKvAllocConfig *alloc,
    const TriPiKvSlotProfile *dst_prof,
    const TriPiKvCheckpointHeader *ckpt,
    char *err_buf,
    size_t err_cap
) {
    if (!alloc || !dst_prof || !ckpt) {
        set_err(err_buf, err_cap, "NULL argument to checkpoint compatibility check");
        return false;
    }
    if (ckpt->magic != TRIPI_KV_CKPT_MAGIC) {
        set_err(err_buf, err_cap, "invalid checkpoint magic 0x%08x", ckpt->magic);
        return false;
    }
    if (ckpt->layout_version != TRIPI_KV_PROFILE_LAYOUT_VERSION) {
        set_err(err_buf, err_cap, "checkpoint layout_version=%u != %u",
                ckpt->layout_version, TRIPI_KV_PROFILE_LAYOUT_VERSION);
        return false;
    }
    if (tripi_kv_profile_validate(alloc, dst_prof, err_buf, err_cap) != TRIPI_KV_OK) {
        return false;
    }
    if (ckpt->saved_tokens > ckpt->tmax || ckpt->saved_tokens > dst_prof->tmax) {
        set_err(err_buf, err_cap, "checkpoint saved_tokens=%u exceeds tmax (%u / %u)",
                ckpt->saved_tokens, ckpt->tmax, dst_prof->tmax);
        return false;
    }
    if (ckpt->codec != dst_prof->codec) {
        set_err(err_buf, err_cap, "cross-layout checkpoint rejected: codec '%s' != '%s'",
                tripi_kv_codec_name(ckpt->codec), tripi_kv_codec_name(dst_prof->codec));
        return false;
    }
    if (ckpt->tmax != dst_prof->tmax) {
        set_err(err_buf, err_cap, "cross-layout checkpoint rejected: tmax %u != %u",
                ckpt->tmax, dst_prof->tmax);
        return false;
    }
    if (ckpt->swa_window != dst_prof->swa_window ||
        ckpt->sink_tokens != dst_prof->sink_tokens) {
        set_err(err_buf, err_cap,
                "cross-layout checkpoint rejected: (swa=%u, sinks=%u) != (%u, %u)",
                ckpt->swa_window, ckpt->sink_tokens,
                dst_prof->swa_window, dst_prof->sink_tokens);
        return false;
    }
    if (ckpt->recent_bf16_cap != dst_prof->recent_bf16_cap ||
        ckpt->layout_flags != dst_prof->layout_flags) {
        set_err(err_buf, err_cap, "cross-layout checkpoint rejected: recent_cap or layout_flags differ");
        return false;
    }
    if (ckpt->n_layers != alloc->n_layers ||
        ckpt->n_swa_layers != alloc->n_swa_layers ||
        ckpt->kv_heads != alloc->kv_heads ||
        ckpt->head_dim != alloc->head_dim ||
        ckpt->fixed_graph_flags != effective_fixed_flags(alloc)) {
        set_err(err_buf, err_cap, "cross-layout checkpoint rejected: model KV geometry mismatch");
        return false;
    }

    char expected[TRIPI_SHA256_HEX];
    if (tripi_kv_profile_identity_hash(alloc, dst_prof, expected) != TRIPI_KV_OK) {
        set_err(err_buf, err_cap, "failed to compute destination layout identity hash");
        return false;
    }
    /* Verify NUL termination and constant-time equality of 64-hex digest. */
    if (ckpt->layout_digest[TRIPI_SHA256_HEX - 1] != '\0') {
        set_err(err_buf, err_cap, "checkpoint layout_digest not NUL-terminated");
        return false;
    }
    unsigned diff = 0u;
    for (size_t i = 0u; i < TRIPI_SHA256_HEX - 1u; i++) {
        diff |= (unsigned)((uint8_t)ckpt->layout_digest[i] ^ (uint8_t)expected[i]);
    }
    if (diff != 0u) {
        set_err(err_buf, err_cap, "cross-layout checkpoint rejected: SHA-256 layout digest mismatch");
        return false;
    }
    return true;
}

/* ---- Heterogeneous Per-Slot Allocator (TriPiKvSlotPool) ---- */

typedef struct {
    bool               active;
    uint64_t           generation;
    TriPiKvSlotProfile profile;
    size_t             reserved_bytes;
    uint32_t           cur_pos;
    uint32_t           committed_pos;
    char               layout_digest[TRIPI_SHA256_HEX];
    uint8_t           *backing;
    size_t             backing_map_bytes;
    bool               backing_is_mmap;
} KvPoolSlot;

struct TriPiKvSlotPool {
    pthread_mutex_t       mu;
    TriPiKvAllocConfig    alloc;
    TriPiKvSlotPoolConfig cfg;
    KvPoolSlot           *slots;
    uint64_t              next_gen;

    uint32_t active_slots;
    size_t   reserved_bytes;
    size_t   high_water_bytes;
    uint64_t total_allocs;
    uint64_t total_frees;
    uint64_t oom_rejections;
    uint64_t fixed_graph_rejections;
    uint64_t bounds_rejections;
    uint64_t rollbacks;
    uint64_t rollback_rejections;
};

static uint32_t slot_min_valid_pos(const KvPoolSlot *s) {
    if (s->profile.swa_window == 0u) return 0u;
    uint32_t keep = 0u;
    if (!checked_add_u32(s->profile.swa_window, s->profile.sink_tokens, &keep)) {
        return 0u;
    }
    if (s->cur_pos <= keep) return 0u;
    return s->cur_pos - s->profile.swa_window;
}

static KvPoolSlot *lookup_live_slot_locked(TriPiKvSlotPool *pool, TriPiKvSlotHandle h) {
    if (!pool || h.generation == 0u || h.slot_id >= pool->cfg.max_slots) return NULL;
    KvPoolSlot *s = &pool->slots[h.slot_id];
    if (!s->active || s->generation != h.generation) return NULL;
    return s;
}

TriPiKvSlotPool *tripi_kv_slot_pool_create(
    const TriPiKvAllocConfig *alloc,
    const TriPiKvSlotPoolConfig *pool_cfg,
    char *err_buf,
    size_t err_cap
) {
    if (!alloc || !pool_cfg) {
        set_err(err_buf, err_cap, "NULL alloc or pool_cfg");
        return NULL;
    }
    if (tripi_kv_alloc_config_validate(alloc, err_buf, err_cap) != TRIPI_KV_OK) {
        return NULL;
    }
    if (pool_cfg->max_slots == 0u || pool_cfg->max_slots > TRIPI_KV_PROFILE_MAX_SLOTS) {
        set_err(err_buf, err_cap, "max_slots=%u outside [1, %u]",
                pool_cfg->max_slots, TRIPI_KV_PROFILE_MAX_SLOTS);
        return NULL;
    }
    if (pool_cfg->budget_bytes == 0u) {
        set_err(err_buf, err_cap, "budget_bytes must be > 0");
        return NULL;
    }
    if ((pool_cfg->custom_alloc != NULL) != (pool_cfg->custom_free != NULL)) {
        set_err(err_buf, err_cap, "custom_alloc and custom_free must both be set or both NULL");
        return NULL;
    }

    TriPiKvSlotPool *pool = (TriPiKvSlotPool *)calloc(1u, sizeof(TriPiKvSlotPool));
    if (!pool) {
        set_err(err_buf, err_cap, "OOM allocating TriPiKvSlotPool");
        return NULL;
    }
    if (pthread_mutex_init(&pool->mu, NULL) != 0) {
        free(pool);
        set_err(err_buf, err_cap, "failed to initialize pool mutex");
        return NULL;
    }

    pool->alloc = *alloc;
    pool->cfg   = *pool_cfg;
    pool->next_gen = 1u;
    pool->slots = (KvPoolSlot *)calloc(pool_cfg->max_slots, sizeof(KvPoolSlot));
    if (!pool->slots) {
        pthread_mutex_destroy(&pool->mu);
        free(pool);
        set_err(err_buf, err_cap, "OOM allocating slot table");
        return NULL;
    }
    return pool;
}

void tripi_kv_slot_pool_destroy(TriPiKvSlotPool *pool) {
    if (!pool) return;
    pthread_mutex_lock(&pool->mu);
    for (uint32_t i = 0u; i < pool->cfg.max_slots; i++) {
        if (pool->slots[i].backing) {
            if (pool->slots[i].backing_is_mmap) {
                tripi_anon_kv_free(pool->slots[i].backing, pool->slots[i].backing_map_bytes);
            } else if (pool->cfg.custom_free) {
                pool->cfg.custom_free(pool->slots[i].backing, pool->cfg.alloc_user);
            } else {
                free(pool->slots[i].backing);
            }
            pool->slots[i].backing = NULL;
            pool->slots[i].backing_map_bytes = 0u;
            pool->slots[i].backing_is_mmap = false;
        }
    }
    free(pool->slots);
    pool->slots = NULL;
    pthread_mutex_unlock(&pool->mu);
    pthread_mutex_destroy(&pool->mu);
    free(pool);
}

int tripi_kv_slot_pool_alloc(
    TriPiKvSlotPool *pool,
    const TriPiKvSlotProfile *prof,
    TriPiKvSlotHandle *out_handle,
    char *err_buf,
    size_t err_cap
) {
    if (!pool || !prof || !out_handle) {
        set_err(err_buf, err_cap, "NULL argument to tripi_kv_slot_pool_alloc");
        return TRIPI_KV_ERR_INVALID;
    }
    out_handle->slot_id = 0u;
    out_handle->generation = 0u;

    /* Validate profile & compute checked bytes outside lock first. */
    int rc = tripi_kv_profile_validate(&pool->alloc, prof, err_buf, err_cap);
    if (rc != TRIPI_KV_OK) {
        if (rc == TRIPI_KV_ERR_FIXED_GRAPH) {
            pthread_mutex_lock(&pool->mu);
            pool->fixed_graph_rejections++;
            pthread_mutex_unlock(&pool->mu);
        }
        return rc;
    }

    size_t slot_bytes = 0u;
    rc = tripi_kv_profile_slot_bytes(&pool->alloc, prof, &slot_bytes);
    if (rc != TRIPI_KV_OK) {
        set_err(err_buf, err_cap, "slot byte calculation failed (%s)",
                tripi_kv_profile_status_str((TriPiKvProfileStatus)rc));
        return rc;
    }

    char digest[TRIPI_SHA256_HEX];
    rc = tripi_kv_profile_identity_hash(&pool->alloc, prof, digest);
    if (rc != TRIPI_KV_OK) return rc;

    pthread_mutex_lock(&pool->mu);

    /* Find a free slot index before touching budget or allocating backing memory. */
    uint32_t free_idx = pool->cfg.max_slots;
    for (uint32_t i = 0u; i < pool->cfg.max_slots; i++) {
        if (!pool->slots[i].active) {
            free_idx = i;
            break;
        }
    }
    if (free_idx >= pool->cfg.max_slots) {
        pool->oom_rejections++;
        pthread_mutex_unlock(&pool->mu);
        set_err(err_buf, err_cap, "slot pool full (%u/%u active slots)",
                pool->cfg.max_slots, pool->cfg.max_slots);
        return TRIPI_KV_ERR_OOM;
    }

    size_t next_reserved = 0u;
    if (!checked_add_size(pool->reserved_bytes, slot_bytes, &next_reserved) ||
        next_reserved > pool->cfg.budget_bytes) {
        pool->oom_rejections++;
        pthread_mutex_unlock(&pool->mu);
        set_err(err_buf, err_cap,
                "KV budget exceeded: requested %zu B, reserved %zu B / budget %zu B",
                slot_bytes, pool->reserved_bytes, pool->cfg.budget_bytes);
        return TRIPI_KV_ERR_OOM;
    }

    /* Allocate backing storage before mutating pool state (never half-allocate). */
    uint8_t *backing = NULL;
    size_t backing_map_bytes = 0u;
    bool backing_is_mmap = false;
    if (pool->cfg.allocate_backing) {
        if (pool->cfg.custom_alloc) {
            backing = (uint8_t *)pool->cfg.custom_alloc(slot_bytes, pool->cfg.alloc_user);
        } else {
            backing = (uint8_t *)tripi_anon_kv_alloc(slot_bytes, &backing_map_bytes);
            backing_is_mmap = (backing != NULL);
        }
        if (!backing) {
            pool->oom_rejections++;
            pthread_mutex_unlock(&pool->mu);
            set_err(err_buf, err_cap, "backing allocation failed for %zu bytes", slot_bytes);
            return TRIPI_KV_ERR_OOM;
        }
        if (pool->cfg.custom_alloc) {
            memset(backing, 0, slot_bytes);
        }
    }

    /* Commit slot reservation atomically. */
    KvPoolSlot *s = &pool->slots[free_idx];
    memset(s, 0, sizeof(*s));
    s->active            = true;
    s->generation        = pool->next_gen++;
    if (pool->next_gen == 0u) pool->next_gen = 1u;
    s->profile           = *prof;
    s->profile.layout_version = effective_layout_version(prof->layout_version);
    s->reserved_bytes    = slot_bytes;
    s->cur_pos           = 0u;
    s->committed_pos     = 0u;
    memcpy(s->layout_digest, digest, sizeof(digest));
    s->backing           = backing;
    s->backing_map_bytes = backing_map_bytes;
    s->backing_is_mmap   = backing_is_mmap;

    pool->active_slots++;
    pool->reserved_bytes = next_reserved;
    if (pool->reserved_bytes > pool->high_water_bytes) {
        pool->high_water_bytes = pool->reserved_bytes;
    }
    pool->total_allocs++;

    out_handle->slot_id = free_idx;
    out_handle->generation = s->generation;

    pthread_mutex_unlock(&pool->mu);
    return TRIPI_KV_OK;
}

int tripi_kv_slot_pool_free(TriPiKvSlotPool *pool, TriPiKvSlotHandle handle) {
    if (!pool) return TRIPI_KV_ERR_INVALID;
    pthread_mutex_lock(&pool->mu);
    KvPoolSlot *s = lookup_live_slot_locked(pool, handle);
    if (!s) {
        pthread_mutex_unlock(&pool->mu);
        return TRIPI_KV_ERR_STALE;
    }

    uint8_t *backing = s->backing;
    size_t backing_map_bytes = s->backing_map_bytes;
    bool backing_is_mmap = s->backing_is_mmap;
    size_t freed_bytes = s->reserved_bytes;

    s->active = false;
    s->backing = NULL;
    s->backing_map_bytes = 0u;
    s->backing_is_mmap = false;
    s->reserved_bytes = 0u;
    s->cur_pos = 0u;
    s->committed_pos = 0u;
    s->layout_digest[0] = '\0';

    if (pool->active_slots > 0u) pool->active_slots--;
    if (pool->reserved_bytes >= freed_bytes) {
        pool->reserved_bytes -= freed_bytes;
    } else {
        pool->reserved_bytes = 0u;
    }
    pool->total_frees++;

    TriPiKvFreeFn custom_free = pool->cfg.custom_free;
    void *alloc_user = pool->cfg.alloc_user;
    pthread_mutex_unlock(&pool->mu);

    if (backing) {
        if (backing_is_mmap) tripi_anon_kv_free(backing, backing_map_bytes);
        else if (custom_free) custom_free(backing, alloc_user);
        else free(backing);
    }
    return TRIPI_KV_OK;
}

int tripi_kv_slot_pool_advance(
    TriPiKvSlotPool *pool,
    TriPiKvSlotHandle handle,
    uint32_t add_tokens,
    bool commit
) {
    if (!pool) return TRIPI_KV_ERR_INVALID;
    pthread_mutex_lock(&pool->mu);
    KvPoolSlot *s = lookup_live_slot_locked(pool, handle);
    if (!s) {
        pthread_mutex_unlock(&pool->mu);
        return TRIPI_KV_ERR_STALE;
    }
    uint32_t next_pos = 0u;
    if (!checked_add_u32(s->cur_pos, add_tokens, &next_pos) || next_pos > s->profile.tmax) {
        pool->bounds_rejections++;
        pthread_mutex_unlock(&pool->mu);
        return TRIPI_KV_ERR_BOUNDS;
    }
    s->cur_pos = next_pos;
    if (commit) {
        s->committed_pos = next_pos;
    }
    pthread_mutex_unlock(&pool->mu);
    return TRIPI_KV_OK;
}

int tripi_kv_slot_pool_rollback(
    TriPiKvSlotPool *pool,
    TriPiKvSlotHandle handle,
    uint32_t target_pos
) {
    if (!pool) return TRIPI_KV_ERR_INVALID;
    pthread_mutex_lock(&pool->mu);
    KvPoolSlot *s = lookup_live_slot_locked(pool, handle);
    if (!s) {
        pthread_mutex_unlock(&pool->mu);
        return TRIPI_KV_ERR_STALE;
    }
    if (target_pos > s->cur_pos) {
        pool->rollback_rejections++;
        pthread_mutex_unlock(&pool->mu);
        return TRIPI_KV_ERR_BOUNDS;
    }
    /* Reject rollback into non-sink tokens that have already been evicted from the SWA ring. */
    uint32_t floor_pos = slot_min_valid_pos(s);
    if (floor_pos > 0u && target_pos > s->profile.sink_tokens && target_pos < floor_pos) {
        pool->rollback_rejections++;
        pthread_mutex_unlock(&pool->mu);
        return TRIPI_KV_ERR_EVICTED;
    }
    s->cur_pos = target_pos;
    if (s->committed_pos > target_pos) {
        s->committed_pos = target_pos;
    }
    pool->rollbacks++;
    pthread_mutex_unlock(&pool->mu);
    return TRIPI_KV_OK;
}

int tripi_kv_slot_pool_reset_slot(TriPiKvSlotPool *pool, TriPiKvSlotHandle handle) {
    if (!pool) return TRIPI_KV_ERR_INVALID;
    pthread_mutex_lock(&pool->mu);
    KvPoolSlot *s = lookup_live_slot_locked(pool, handle);
    if (!s) {
        pthread_mutex_unlock(&pool->mu);
        return TRIPI_KV_ERR_STALE;
    }
    s->cur_pos = 0u;
    s->committed_pos = 0u;
    if (s->backing && s->reserved_bytes > 0u) {
        if (s->backing_is_mmap) {
            tripi_anon_kv_dontneed(s->backing, s->backing_map_bytes);
        } else {
            memset(s->backing, 0, s->reserved_bytes);
        }
    }
    pthread_mutex_unlock(&pool->mu);
    return TRIPI_KV_OK;
}

int tripi_kv_slot_pool_write_byte(
    TriPiKvSlotPool *pool,
    TriPiKvSlotHandle handle,
    size_t offset,
    uint8_t value
) {
    if (!pool) return TRIPI_KV_ERR_INVALID;
    pthread_mutex_lock(&pool->mu);
    KvPoolSlot *s = lookup_live_slot_locked(pool, handle);
    if (!s) {
        pthread_mutex_unlock(&pool->mu);
        return TRIPI_KV_ERR_STALE;
    }
    if (!s->backing || offset >= s->reserved_bytes) {
        pthread_mutex_unlock(&pool->mu);
        return TRIPI_KV_ERR_BOUNDS;
    }
    s->backing[offset] = value;
    pthread_mutex_unlock(&pool->mu);
    return TRIPI_KV_OK;
}

int tripi_kv_slot_pool_read_byte(
    TriPiKvSlotPool *pool,
    TriPiKvSlotHandle handle,
    size_t offset,
    uint8_t *out_value
) {
    if (!pool || !out_value) return TRIPI_KV_ERR_INVALID;
    pthread_mutex_lock(&pool->mu);
    KvPoolSlot *s = lookup_live_slot_locked(pool, handle);
    if (!s) {
        pthread_mutex_unlock(&pool->mu);
        return TRIPI_KV_ERR_STALE;
    }
    if (!s->backing || offset >= s->reserved_bytes) {
        pthread_mutex_unlock(&pool->mu);
        return TRIPI_KV_ERR_BOUNDS;
    }
    *out_value = s->backing[offset];
    pthread_mutex_unlock(&pool->mu);
    return TRIPI_KV_OK;
}

int tripi_kv_slot_pool_inspect(
    TriPiKvSlotPool *pool,
    TriPiKvSlotHandle handle,
    TriPiKvSlotInfo *out_info
) {
    if (!pool || !out_info) return TRIPI_KV_ERR_INVALID;
    memset(out_info, 0, sizeof(*out_info));
    pthread_mutex_lock(&pool->mu);
    KvPoolSlot *s = lookup_live_slot_locked(pool, handle);
    if (!s) {
        pthread_mutex_unlock(&pool->mu);
        return TRIPI_KV_ERR_STALE;
    }
    out_info->active         = true;
    out_info->slot_id        = handle.slot_id;
    out_info->generation     = s->generation;
    out_info->profile        = s->profile;
    out_info->reserved_bytes = s->reserved_bytes;
    out_info->cur_pos        = s->cur_pos;
    out_info->committed_pos  = s->committed_pos;
    out_info->min_valid_pos  = slot_min_valid_pos(s);
    memcpy(out_info->layout_digest, s->layout_digest, sizeof(out_info->layout_digest));
    out_info->has_backing    = (s->backing != NULL);
    pthread_mutex_unlock(&pool->mu);
    return TRIPI_KV_OK;
}

void tripi_kv_slot_pool_stats(TriPiKvSlotPool *pool, TriPiKvSlotPoolStats *out_stats) {
    if (!out_stats) return;
    memset(out_stats, 0, sizeof(*out_stats));
    if (!pool) return;
    pthread_mutex_lock(&pool->mu);
    out_stats->max_slots              = pool->cfg.max_slots;
    out_stats->active_slots           = pool->active_slots;
    out_stats->budget_bytes           = pool->cfg.budget_bytes;
    out_stats->reserved_bytes         = pool->reserved_bytes;
    out_stats->high_water_bytes       = pool->high_water_bytes;
    out_stats->total_allocs           = pool->total_allocs;
    out_stats->total_frees            = pool->total_frees;
    out_stats->oom_rejections         = pool->oom_rejections;
    out_stats->fixed_graph_rejections = pool->fixed_graph_rejections;
    out_stats->bounds_rejections      = pool->bounds_rejections;
    out_stats->rollbacks              = pool->rollbacks;
    out_stats->rollback_rejections    = pool->rollback_rejections;
    pthread_mutex_unlock(&pool->mu);
}
