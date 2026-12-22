/*
 * tripi_embed_static.c - Role-Aware Embedding Contract & Checked Static-Table Provider (V1).
 */
#define _GNU_SOURCE

#include "tripi_embed_static.h"

#include <ctype.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

struct TriPiEmbedStaticProvider {
    TriPiEmbedRole          role;
    char                    model_id[128];
    TriPiGguf              *owned_gguf;
    TriPiTokenizer         *owned_tok;
    const TriPiTokenizer   *tok;
    const uint8_t          *table_ptr;
    size_t                  table_nbytes;
    size_t                  row_bytes;
    int32_t                 ggml_type;
    int32_t                 hidden_dim;
    int32_t                 vocab_size;
    int32_t                 default_dim;
    int32_t                 allowed_dims[TRIPI_EMBED_MAX_ALLOWED_DIMS];
    size_t                  n_allowed_dims;
    int32_t                 max_tokens_per_input;
    size_t                  max_inputs;
    size_t                  max_total_tokens;
    size_t                  max_input_bytes;
    size_t                  max_total_bytes;
    size_t                  max_output_floats;
    size_t                  max_mem_bytes;
    TriPiEmbedAllocOps      alloc;
    TriPiEmbedDequantRowsFn dequant_rows_fn;
    void                   *dequant_ctx;
};

/* ============================================================================
 * Internal Helpers (Allocator, Error Formatting, Overflow-Safe Math)
 * ============================================================================ */
static void set_err(char *buf, size_t cap, const char *fmt, ...) {
    if (!buf || cap == 0u) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, cap, fmt, ap);
    va_end(ap);
}

static void *embed_alloc(const TriPiEmbedAllocOps *a, size_t nbytes) {
    if (nbytes == 0u) nbytes = 1u;
    if (a && a->malloc_fn) return a->malloc_fn(nbytes, a->ctx);
    return malloc(nbytes);
}

static void *embed_calloc(const TriPiEmbedAllocOps *a, size_t count, size_t elem_sz) {
    if (count > 0u && elem_sz > SIZE_MAX / count) return NULL;
    size_t total = count * elem_sz;
    void *p = embed_alloc(a, total ? total : 1u);
    if (p && total > 0u) memset(p, 0, total);
    return p;
}

static void embed_free(const TriPiEmbedAllocOps *a, void *ptr) {
    if (!ptr) return;
    if (a && a->free_fn) a->free_fn(ptr, a->ctx);
    else free(ptr);
}

static int64_t mono_ns(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0;
    return (int64_t)ts.tv_sec * 1000000000LL + (int64_t)ts.tv_nsec;
}

static bool model_id_valid(const char *s) {
    if (!s || !s[0]) return false;
    size_t len = strnlen(s, 128u);
    if (len == 0u || len >= 128u) return false;
    for (size_t i = 0; i < len; i++) {
        unsigned char c = (unsigned char)s[i];
        if (c < 0x21u || c == 0x7Fu) return false;
    }
    return true;
}

static bool ollama_model_matches(const char *requested, const char *served) {
    if (!requested || !requested[0] || !served || !served[0]) return false;
    if (strcmp(requested, served) == 0) return true;
    size_t rlen = strlen(requested);
    size_t slen = strlen(served);
    if (rlen > 7u && strcmp(requested + rlen - 7u, ":latest") == 0) {
        if (rlen - 7u == slen && memcmp(requested, served, slen) == 0) return true;
    }
    if (slen > 7u && strcmp(served + slen - 7u, ":latest") == 0) {
        if (slen - 7u == rlen && memcmp(served, requested, rlen) == 0) return true;
    }
    return false;
}

/* ============================================================================
 * Public Role / Status / Dtype Helpers
 * ============================================================================ */
const char *tripi_embed_role_name(TriPiEmbedRole role) {
    switch (role) {
        case TRIPI_EMBED_ROLE_STATIC:     return "static";
        case TRIPI_EMBED_ROLE_CONTEXTUAL: return "contextual";
        case TRIPI_EMBED_ROLE_NONE:
        default:                          return "none";
    }
}

const char *tripi_embed_status_name(TriPiEmbedStatus st) {
    switch (st) {
        case TRIPI_EMBED_OK:                    return "ok";
        case TRIPI_EMBED_ERR_INVALID_ARG:       return "invalid_argument";
        case TRIPI_EMBED_ERR_UNSUPPORTED_MODEL: return "embeddings_unsupported";
        case TRIPI_EMBED_ERR_MODEL_NOT_FOUND:   return "model_not_found";
        case TRIPI_EMBED_ERR_MISSING_MATRIX:    return "missing_embedding_matrix";
        case TRIPI_EMBED_ERR_UNSUPPORTED_DTYPE: return "unsupported_dtype";
        case TRIPI_EMBED_ERR_EMPTY_INPUT:       return "empty_input";
        case TRIPI_EMBED_ERR_INVALID_TOKEN_ID:  return "invalid_token_id";
        case TRIPI_EMBED_ERR_TOO_LONG:          return "input_too_long";
        case TRIPI_EMBED_ERR_DEGENERATE_NORM:   return "degenerate_vector_norm";
        case TRIPI_EMBED_ERR_BUDGET_EXCEEDED:   return "budget_exceeded";
        case TRIPI_EMBED_ERR_DIM_UNSUPPORTED:   return "unsupported_dimensions";
        case TRIPI_EMBED_ERR_OOM:               return "out_of_memory";
        case TRIPI_EMBED_ERR_TOKENIZE:          return "tokenization_failed";
        default:                                return "internal_error";
    }
}

int tripi_embed_status_http(TriPiEmbedStatus st) {
    switch (st) {
        case TRIPI_EMBED_OK:                    return 200;
        case TRIPI_EMBED_ERR_INVALID_ARG:       return 400;
        case TRIPI_EMBED_ERR_UNSUPPORTED_MODEL: return 400;
        case TRIPI_EMBED_ERR_UNSUPPORTED_DTYPE: return 400;
        case TRIPI_EMBED_ERR_EMPTY_INPUT:       return 400;
        case TRIPI_EMBED_ERR_INVALID_TOKEN_ID:  return 400;
        case TRIPI_EMBED_ERR_TOO_LONG:          return 400;
        case TRIPI_EMBED_ERR_DIM_UNSUPPORTED:   return 400;
        case TRIPI_EMBED_ERR_TOKENIZE:          return 400;
        case TRIPI_EMBED_ERR_MODEL_NOT_FOUND:   return 404;
        case TRIPI_EMBED_ERR_BUDGET_EXCEEDED:   return 413;
        case TRIPI_EMBED_ERR_DEGENERATE_NORM:   return 422;
        case TRIPI_EMBED_ERR_MISSING_MATRIX:    return 500;
        case TRIPI_EMBED_ERR_OOM:               return 500;
        default:                                return 500;
    }
}

static bool embed_ggml_type_info(int32_t ggml_type, uint32_t *out_blk_e, uint32_t *out_blk_b) {
    uint32_t be = 0u, bb = 0u;
    switch (ggml_type) {
        case 0:   be = 1u;   bb = 4u;   break; /* F32 */
        case 1:   be = 1u;   bb = 2u;   break; /* F16 */
        case 2:   be = 32u;  bb = 18u;  break; /* Q4_0 */
        case 8:   be = 32u;  bb = 34u;  break; /* Q8_0 */
        case 12:  be = 256u; bb = 144u; break; /* Q4_K */
        case 13:  be = 256u; bb = 176u; break; /* Q5_K */
        case 14:  be = 256u; bb = 210u; break; /* Q6_K */
        case 20:  be = 32u;  bb = 18u;  break; /* IQ4_NL */
        case 30:  be = 1u;   bb = 2u;   break; /* BF16 */
        case 34:  be = 256u; bb = 54u;  break; /* TQ1_0 */
        case 39:  be = 32u;  bb = 17u;  break; /* MXFP4 */
        case 42:  be = 64u;  bb = 18u;  break; /* Q2_0 */
        case 142: be = 128u; bb = 34u;  break; /* PQ2_0 */
        default:  return false;
    }
    if (out_blk_e) *out_blk_e = be;
    if (out_blk_b) *out_blk_b = bb;
    return true;
}

static inline float embed_fp16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            uint32_t e = 127u - 14u;
            while ((mant & 0x0400u) == 0u) { mant <<= 1; e--; }
            mant &= 0x03FFu;
            bits = sign | (e << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 127u - 15u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

static inline float embed_bf16_to_f32(uint16_t b) {
    uint32_t bits = ((uint32_t)b) << 16;
    float f = 0.0f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

static void embed_decode_k_scales(const uint8_t *sc, uint8_t scales[8], uint8_t mins[8]) {
    for (int j = 0; j < 4; j++) {
        scales[j] = sc[j] & 63u;
        mins[j]   = sc[j + 4] & 63u;
    }
    for (int j = 4; j < 8; j++) {
        scales[j] = (uint8_t)((sc[j + 4] & 0x0Fu) | ((sc[j - 4] >> 6) << 4));
        mins[j]   = (uint8_t)((sc[j + 4] >> 4)    | ((sc[j]     >> 6) << 4));
    }
}

static int embed_dequant_row_f32(const uint8_t *p, int32_t ggml_type, int32_t hidden_dim, float *out) {
    static const float kMxfp4[16] = {
        0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 6.0f, 8.0f, 12.0f,
        0.0f, -1.0f, -2.0f, -3.0f, -4.0f, -6.0f, -8.0f, -12.0f
    };
    static const int8_t kIq4nl[16] = {
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
    };
    if (!p || !out || hidden_dim <= 0) return -1;
    uint64_t ne = (uint64_t)hidden_dim;
    switch (ggml_type) {
        case 0:
            memcpy(out, p, (size_t)ne * sizeof(float));
            return 0;
        case 1:
            for (uint64_t i = 0; i < ne; i++) {
                uint16_t h = 0; memcpy(&h, p + i * 2u, 2u);
                out[i] = embed_fp16_to_f32(h);
            }
            return 0;
        case 30:
            for (uint64_t i = 0; i < ne; i++) {
                uint16_t b = 0; memcpy(&b, p + i * 2u, 2u);
                out[i] = embed_bf16_to_f32(b);
            }
            return 0;
        case 8: {
            uint64_t nb = ne / 32u;
            for (uint64_t b = 0; b < nb; b++) {
                const uint8_t *blk = p + b * 34u;
                uint16_t dh = 0; memcpy(&dh, blk, 2u);
                float d = embed_fp16_to_f32(dh);
                const int8_t *qs = (const int8_t *)(blk + 2u);
                float *dst = out + b * 32u;
                for (int i = 0; i < 32; i++) dst[i] = d * (float)qs[i];
            }
            return 0;
        }
        case 2: {
            uint64_t nb = ne / 32u;
            for (uint64_t b = 0; b < nb; b++) {
                const uint8_t *blk = p + b * 18u;
                uint16_t dh = 0; memcpy(&dh, blk, 2u);
                float d = embed_fp16_to_f32(dh);
                const uint8_t *qs = blk + 2u;
                float *dst = out + b * 32u;
                for (int i = 0; i < 16; i++) {
                    dst[i]      = d * (float)((int)(qs[i] & 0x0Fu) - 8);
                    dst[i + 16] = d * (float)((int)(qs[i] >> 4)    - 8);
                }
            }
            return 0;
        }
        case 20: {
            uint64_t nb = ne / 32u;
            for (uint64_t b = 0; b < nb; b++) {
                const uint8_t *blk = p + b * 18u;
                uint16_t dh = 0; memcpy(&dh, blk, 2u);
                float d = embed_fp16_to_f32(dh);
                const uint8_t *qs = blk + 2u;
                float *dst = out + b * 32u;
                for (int i = 0; i < 16; i++) {
                    dst[i]      = d * (float)kIq4nl[qs[i] & 0x0Fu];
                    dst[i + 16] = d * (float)kIq4nl[qs[i] >> 4];
                }
            }
            return 0;
        }
        case 39: {
            uint64_t nb = ne / 32u;
            for (uint64_t b = 0; b < nb; b++) {
                const uint8_t *blk = p + b * 17u;
                uint32_t e = blk[0];
                uint32_t bits = (e == 255u) ? 0u : ((e < 2u) ? (0x00200000u << e) : ((e - 1u) << 23));
                float d = 0.0f; memcpy(&d, &bits, 4u);
                const uint8_t *qs = blk + 1u;
                float *dst = out + b * 32u;
                for (int i = 0; i < 16; i++) {
                    dst[i]      = d * kMxfp4[qs[i] & 0x0Fu];
                    dst[i + 16] = d * kMxfp4[qs[i] >> 4];
                }
            }
            return 0;
        }
        case 34: {
            static const uint8_t pow3[5] = { 1, 3, 9, 27, 81 };
            uint64_t nb = ne / 256u;
            for (uint64_t b = 0; b < nb; b++) {
                const uint8_t *blk = p + b * 54u;
                const uint8_t *qs = blk, *qh = blk + 48u;
                uint16_t dh = 0; memcpy(&dh, blk + 52u, 2u);
                float d = embed_fp16_to_f32(dh);
                float *dst = out + b * 256u;
                for (int r = 0; r < 160; r++) {
                    uint8_t q = (uint8_t)(qs[r & 31] * pow3[r >> 5]);
                    dst[r] = d * (float)((int)(((uint32_t)q * 3u) >> 8) - 1);
                }
                for (int s = 0; s < 80; s++) {
                    uint8_t q = (uint8_t)(qs[32 + (s & 15)] * pow3[s >> 4]);
                    dst[160 + s] = d * (float)((int)(((uint32_t)q * 3u) >> 8) - 1);
                }
                for (int s = 0; s < 16; s++) {
                    uint8_t q = (uint8_t)(qh[s & 3] * pow3[s >> 2]);
                    dst[240 + s] = d * (float)((int)(((uint32_t)q * 3u) >> 8) - 1);
                }
            }
            return 0;
        }
        case 42:
        case 142: {
            uint32_t qk = (ggml_type == 42) ? 64u : 128u;
            uint32_t bb = (ggml_type == 42) ? 18u : 34u;
            uint64_t nb = ne / qk;
            for (uint64_t b = 0; b < nb; b++) {
                const uint8_t *blk = p + b * bb;
                uint16_t dh = 0; memcpy(&dh, blk, 2u);
                float d = embed_fp16_to_f32(dh);
                const uint8_t *qs = blk + 2u;
                float *dst = out + b * qk;
                for (uint32_t i = 0; i < qk / 4u; i++) {
                    uint8_t v = qs[i];
                    dst[i * 4u + 0u] = d * (float)((int)(v & 0x03u) - 1);
                    dst[i * 4u + 1u] = d * (float)((int)((v >> 2) & 0x03u) - 1);
                    dst[i * 4u + 2u] = d * (float)((int)((v >> 4) & 0x03u) - 1);
                    dst[i * 4u + 3u] = d * (float)((int)((v >> 6) & 0x03u) - 1);
                }
            }
            return 0;
        }
        case 12: {
            uint64_t nb = ne / 256u;
            for (uint64_t b = 0; b < nb; b++) {
                const uint8_t *blk = p + b * 144u;
                uint16_t dh = 0, dminh = 0;
                memcpy(&dh, blk, 2u); memcpy(&dminh, blk + 2u, 2u);
                float d = embed_fp16_to_f32(dh), dmin = embed_fp16_to_f32(dminh);
                uint8_t sc[8], mn[8];
                embed_decode_k_scales(blk + 4u, sc, mn);
                const uint8_t *qs = blk + 16u;
                float *dst = out + b * 256u;
                for (int g = 0; g < 4; g++) {
                    float d1 = d * sc[2 * g],     m1 = dmin * mn[2 * g];
                    float d2 = d * sc[2 * g + 1], m2 = dmin * mn[2 * g + 1];
                    const uint8_t *q = qs + g * 32;
                    for (int i = 0; i < 32; i++) {
                        dst[g * 64 + i]      = d1 * (float)(q[i] & 0x0Fu) - m1;
                        dst[g * 64 + 32 + i] = d2 * (float)(q[i] >> 4)    - m2;
                    }
                }
            }
            return 0;
        }
        case 13: {
            uint64_t nb = ne / 256u;
            for (uint64_t b = 0; b < nb; b++) {
                const uint8_t *blk = p + b * 176u;
                uint16_t dh = 0, dminh = 0;
                memcpy(&dh, blk, 2u); memcpy(&dminh, blk + 2u, 2u);
                float d = embed_fp16_to_f32(dh), dmin = embed_fp16_to_f32(dminh);
                uint8_t sc[8], mn[8];
                embed_decode_k_scales(blk + 4u, sc, mn);
                const uint8_t *qh = blk + 16u, *qs = blk + 48u;
                float *dst = out + b * 256u;
                for (int g = 0; g < 4; g++) {
                    float d1 = d * sc[2 * g],     m1 = dmin * mn[2 * g];
                    float d2 = d * sc[2 * g + 1], m2 = dmin * mn[2 * g + 1];
                    const uint8_t *q = qs + g * 32;
                    uint8_t u1 = (uint8_t)(1u << (2 * g));
                    uint8_t u2 = (uint8_t)(1u << (2 * g + 1));
                    for (int i = 0; i < 32; i++) {
                        int q1 = (int)(q[i] & 0x0Fu) + ((qh[i] & u1) ? 16 : 0);
                        int q2 = (int)(q[i] >> 4)    + ((qh[i] & u2) ? 16 : 0);
                        dst[g * 64 + i]      = d1 * (float)q1 - m1;
                        dst[g * 64 + 32 + i] = d2 * (float)q2 - m2;
                    }
                }
            }
            return 0;
        }
        case 14: {
            uint64_t nb = ne / 256u;
            for (uint64_t b = 0; b < nb; b++) {
                const uint8_t *blk = p + b * 210u;
                const uint8_t *ql = blk, *qh = blk + 128u;
                const int8_t  *sc = (const int8_t *)(blk + 192u);
                uint16_t dh = 0; memcpy(&dh, blk + 208u, 2u);
                float d = embed_fp16_to_f32(dh);
                float *dst = out + b * 256u;
                for (int n = 0; n < 2; n++) {
                    const uint8_t *qln = ql + n * 64;
                    const uint8_t *qhn = qh + n * 32;
                    const int8_t  *scn = sc + n * 8;
                    float *y = dst + n * 128;
                    for (int l = 0; l < 32; l++) {
                        int is = l / 16;
                        int q1 = (int)((qln[l]      & 0x0Fu) | (((qhn[l] >> 0) & 3u) << 4)) - 32;
                        int q2 = (int)((qln[l + 32] & 0x0Fu) | (((qhn[l] >> 2) & 3u) << 4)) - 32;
                        int q3 = (int)((qln[l]      >> 4)    | (((qhn[l] >> 4) & 3u) << 4)) - 32;
                        int q4 = (int)((qln[l + 32] >> 4)    | (((qhn[l] >> 6) & 3u) << 4)) - 32;
                        y[l +  0] = d * (float)scn[is + 0] * (float)q1;
                        y[l + 32] = d * (float)scn[is + 2] * (float)q2;
                        y[l + 64] = d * (float)scn[is + 4] * (float)q3;
                        y[l + 96] = d * (float)scn[is + 6] * (float)q4;
                    }
                }
            }
            return 0;
        }
        default:
            return -1;
    }
}

bool tripi_embed_static_dtype_supported(int32_t ggml_type, int32_t hidden_dim, size_t *out_row_bytes) {
    if (out_row_bytes) *out_row_bytes = 0u;
    if (hidden_dim <= 0) return false;
    uint32_t blk_e = 0u, blk_b = 0u;
    if (!embed_ggml_type_info(ggml_type, &blk_e, &blk_b) || blk_e == 0u || blk_b == 0u) {
        return false;
    }
    if (((uint32_t)hidden_dim % blk_e) != 0u) return false;
    size_t nblk = (size_t)hidden_dim / (size_t)blk_e;
    if (nblk > SIZE_MAX / (size_t)blk_b) return false;
    if (out_row_bytes) *out_row_bytes = nblk * (size_t)blk_b;
    return true;
}

/* ============================================================================
 * Provider Lifecycle
 * ============================================================================ */
static void add_allowed_dim(TriPiEmbedStaticProvider *p, int32_t d) {
    if (d <= 0 || d > p->hidden_dim || p->n_allowed_dims >= TRIPI_EMBED_MAX_ALLOWED_DIMS) return;
    for (size_t i = 0; i < p->n_allowed_dims; i++) {
        if (p->allowed_dims[i] == d) return;
    }
    p->allowed_dims[p->n_allowed_dims++] = d;
}

static TriPiEmbedStaticProvider *embed_static_init_common(
    const char *model_id,
    TriPiGguf *owned_gguf,
    TriPiTokenizer *owned_tok,
    const TriPiTokenizer *tok,
    const uint8_t *table_ptr,
    size_t table_nbytes,
    int32_t ggml_type,
    int32_t hidden_dim,
    int32_t vocab_size,
    const TriPiEmbedStaticConfig *cfg_opt,
    char *err_buf,
    size_t err_cap
) {
    TriPiEmbedStaticConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    if (cfg_opt) cfg = *cfg_opt;

    if (!model_id_valid(model_id)) {
        set_err(err_buf, err_cap, "static embedding provider requires a valid explicit model_id");
        return NULL;
    }
    if (!table_ptr || table_nbytes == 0u) {
        set_err(err_buf, err_cap, "missing embedding matrix (token_embd.weight)");
        return NULL;
    }
    if (hidden_dim <= 0 || hidden_dim > 65536 || vocab_size <= 0) {
        set_err(err_buf, err_cap, "invalid embedding matrix geometry (H=%d vocab=%d)",
                hidden_dim, vocab_size);
        return NULL;
    }
    size_t row_bytes = 0u;
    if (!tripi_embed_static_dtype_supported(ggml_type, hidden_dim, &row_bytes)) {
        set_err(err_buf, err_cap, "unsupported embedding dtype %d for H=%d", ggml_type, hidden_dim);
        return NULL;
    }
    if ((size_t)vocab_size > SIZE_MAX / row_bytes ||
        table_nbytes < (size_t)vocab_size * row_bytes) {
        set_err(err_buf, err_cap, "truncated embedding matrix (%zu bytes < required %zu)",
                table_nbytes, ((size_t)vocab_size <= SIZE_MAX / row_bytes)
                                  ? ((size_t)vocab_size * row_bytes) : (size_t)0);
        return NULL;
    }

    int32_t def_dim = (cfg.default_dim > 0) ? cfg.default_dim : hidden_dim;
    if (def_dim <= 0 || def_dim > hidden_dim) {
        set_err(err_buf, err_cap, "invalid default_dim %d (must be in [1, %d])", def_dim, hidden_dim);
        return NULL;
    }

    TriPiEmbedStaticProvider *p = (TriPiEmbedStaticProvider *)embed_calloc(
        &cfg.alloc, 1u, sizeof(TriPiEmbedStaticProvider));
    if (!p) {
        set_err(err_buf, err_cap, "out of memory allocating static embedding provider");
        return NULL;
    }

    p->role         = TRIPI_EMBED_ROLE_STATIC;
    snprintf(p->model_id, sizeof(p->model_id), "%s", model_id);
    p->owned_gguf   = owned_gguf;
    p->owned_tok    = owned_tok;
    p->tok          = tok;
    p->table_ptr    = table_ptr;
    p->table_nbytes = table_nbytes;
    p->row_bytes    = row_bytes;
    p->ggml_type    = ggml_type;
    p->hidden_dim   = hidden_dim;
    p->vocab_size   = vocab_size;
    p->default_dim  = def_dim;

    if (cfg.n_allowed_dims > 0u) {
        size_t lim = (cfg.n_allowed_dims < TRIPI_EMBED_MAX_ALLOWED_DIMS)
                   ? cfg.n_allowed_dims : TRIPI_EMBED_MAX_ALLOWED_DIMS;
        for (size_t i = 0; i < lim; i++) {
            if (cfg.allowed_dims[i] <= 0 || cfg.allowed_dims[i] > hidden_dim) {
                set_err(err_buf, err_cap, "allowed_dims[%zu]=%d out of range [1, %d]",
                        i, cfg.allowed_dims[i], hidden_dim);
                embed_free(&cfg.alloc, p);
                return NULL;
            }
            add_allowed_dim(p, cfg.allowed_dims[i]);
        }
        add_allowed_dim(p, def_dim);
    } else {
        add_allowed_dim(p, def_dim);
        add_allowed_dim(p, hidden_dim);
    }

    int32_t mt = (cfg.max_tokens_per_input > 0)
               ? cfg.max_tokens_per_input : TRIPI_EMBED_STATIC_DEFAULT_MAX_TOKENS;
    if (mt > TRIPI_EMBED_STATIC_HARD_MAX_TOKENS) mt = TRIPI_EMBED_STATIC_HARD_MAX_TOKENS;
    p->max_tokens_per_input = mt;

    size_t mi = cfg.max_inputs ? cfg.max_inputs : TRIPI_EMBED_DEFAULT_MAX_INPUTS;
    if (mi > TRIPI_EMBED_HARD_MAX_INPUTS) mi = TRIPI_EMBED_HARD_MAX_INPUTS;
    p->max_inputs        = mi;
    p->max_total_tokens  = cfg.max_total_tokens  ? cfg.max_total_tokens  : TRIPI_EMBED_DEFAULT_MAX_TOTAL_TOKENS;
    p->max_input_bytes   = cfg.max_input_bytes   ? cfg.max_input_bytes   : TRIPI_EMBED_DEFAULT_MAX_INPUT_BYTES;
    p->max_total_bytes   = cfg.max_total_bytes   ? cfg.max_total_bytes   : TRIPI_EMBED_DEFAULT_MAX_TOTAL_BYTES;
    p->max_output_floats = cfg.max_output_floats ? cfg.max_output_floats : TRIPI_EMBED_DEFAULT_MAX_OUTPUT_FLOATS;
    p->max_mem_bytes     = cfg.max_mem_bytes     ? cfg.max_mem_bytes     : TRIPI_EMBED_DEFAULT_MAX_MEM_BYTES;
    p->alloc             = cfg.alloc;
    p->dequant_rows_fn   = cfg.dequant_rows_fn;
    p->dequant_ctx       = cfg.dequant_ctx;
    return p;
}

TriPiEmbedStaticProvider *tripi_embed_static_open_gguf(
    const char *model_id,
    const char *gguf_path,
    const TriPiEmbedStaticConfig *cfg_opt,
    char *err_buf,
    size_t err_cap
) {
    if (!model_id_valid(model_id) || !gguf_path || !gguf_path[0]) {
        set_err(err_buf, err_cap, "invalid model_id or gguf_path");
        return NULL;
    }
    TriPiGguf *g = tripi_gguf_open(gguf_path);
    if (!g) {
        set_err(err_buf, err_cap, "failed to open GGUF file: %s", gguf_path);
        return NULL;
    }
    const TriPiGgufTensor *t = tripi_gguf_find_tensor(g, "token_embd.weight");
    if (!t || !t->ptr || t->ndims < 2u ||
        t->dims[0] == 0u || t->dims[0] > (uint64_t)INT32_MAX ||
        t->dims[1] == 0u || t->dims[1] > (uint64_t)INT32_MAX) {
        set_err(err_buf, err_cap, "GGUF missing valid 2D token_embd.weight tensor");
        tripi_gguf_close(g);
        return NULL;
    }
    TriPiTokenizer *tok = tripi_tok_from_gguf(g);
    if (!tok) {
        set_err(err_buf, err_cap, "GGUF missing valid tokenizer metadata");
        tripi_gguf_close(g);
        return NULL;
    }
    TriPiEmbedStaticProvider *p = embed_static_init_common(
        model_id, g, tok, tok,
        t->ptr, (size_t)t->nbytes, t->ggml_type,
        (int32_t)t->dims[0], (int32_t)t->dims[1],
        cfg_opt, err_buf, err_cap
    );
    if (!p) {
        tripi_tok_free(tok);
        tripi_gguf_close(g);
        return NULL;
    }
    return p;
}

TriPiEmbedStaticProvider *tripi_embed_static_create_borrowed(
    const char *model_id,
    const TriPiTokenizer *tok_opt,
    const uint8_t *table_ptr,
    size_t table_nbytes,
    int32_t ggml_type,
    int32_t hidden_dim,
    int32_t vocab_size,
    const TriPiEmbedStaticConfig *cfg_opt,
    char *err_buf,
    size_t err_cap
) {
    return embed_static_init_common(
        model_id, NULL, NULL, tok_opt,
        table_ptr, table_nbytes, ggml_type, hidden_dim, vocab_size,
        cfg_opt, err_buf, err_cap
    );
}

void tripi_embed_static_destroy(TriPiEmbedStaticProvider *prov) {
    if (!prov) return;
    if (prov->owned_tok)  tripi_tok_free(prov->owned_tok);
    if (prov->owned_gguf) tripi_gguf_close(prov->owned_gguf);
    TriPiEmbedAllocOps a = prov->alloc;
    embed_free(&a, prov);
}

TriPiEmbedRole tripi_embed_static_role(const TriPiEmbedStaticProvider *prov) {
    return prov ? prov->role : TRIPI_EMBED_ROLE_NONE;
}

const char *tripi_embed_static_model_id(const TriPiEmbedStaticProvider *prov) {
    return prov ? prov->model_id : "";
}

int32_t tripi_embed_static_hidden_dim(const TriPiEmbedStaticProvider *prov) {
    return prov ? prov->hidden_dim : 0;
}

int32_t tripi_embed_static_default_dim(const TriPiEmbedStaticProvider *prov) {
    return prov ? prov->default_dim : 0;
}

int32_t tripi_embed_static_vocab_size(const TriPiEmbedStaticProvider *prov) {
    return prov ? prov->vocab_size : 0;
}

bool tripi_embed_static_dim_allowed(const TriPiEmbedStaticProvider *prov, int32_t dim) {
    if (!prov || dim <= 0) return false;
    for (size_t i = 0; i < prov->n_allowed_dims; i++) {
        if (prov->allowed_dims[i] == dim) return true;
    }
    return false;
}

/* ============================================================================
 * Role-Aware Request Validation & Static Pooling Core
 * ============================================================================ */
void tripi_embed_request_init(TriPiEmbedRequest *req) {
    if (!req) return;
    memset(req, 0, sizeof(*req));
    req->required_role   = TRIPI_EMBED_ROLE_NONE;
    req->encoding_format = TRIPI_EMBED_FORMAT_FLOAT;
    req->truncation      = TRIPI_EMBED_TRUNC_FIRST_N;
    req->normalize       = true;
}

void tripi_embed_response_free(TriPiEmbedResponse *resp) {
    if (!resp) return;
    TriPiEmbedAllocOps a = resp->alloc;
    embed_free(&a, resp->vectors);
    embed_free(&a, resp->prompt_tokens);
    embed_free(&a, resp->used_tokens);
    embed_free(&a, resp->truncated);
    memset(resp, 0, sizeof(*resp));
}

TriPiEmbedStatus tripi_embed_check_model_role(
    const char *requested_model,
    const char *served_model_id,
    TriPiEmbedRole served_role,
    bool ollama_tag_match,
    char *err_buf,
    size_t err_cap
) {
    if (requested_model && requested_model[0] && served_model_id && served_model_id[0]) {
        bool matched = ollama_tag_match
                     ? ollama_model_matches(requested_model, served_model_id)
                     : (strcmp(requested_model, served_model_id) == 0);
        if (!matched) {
            set_err(err_buf, err_cap, "model \"%s\" not found", requested_model);
            return TRIPI_EMBED_ERR_MODEL_NOT_FOUND;
        }
    }
    if (served_role == TRIPI_EMBED_ROLE_NONE) {
        set_err(err_buf, err_cap, "this model does not support embeddings");
        return TRIPI_EMBED_ERR_UNSUPPORTED_MODEL;
    }
    if (served_role != TRIPI_EMBED_ROLE_STATIC && served_role != TRIPI_EMBED_ROLE_CONTEXTUAL) {
        set_err(err_buf, err_cap, "unsupported embedding role (%d)", (int)served_role);
        return TRIPI_EMBED_ERR_UNSUPPORTED_MODEL;
    }
    return TRIPI_EMBED_OK;
}

static int dequant_rows_checked(
    const TriPiEmbedStaticProvider *p,
    const int32_t *ids,
    int32_t n_rows,
    float *out_rows
) {
    if (p->dequant_rows_fn) {
        return p->dequant_rows_fn(p->table_ptr, p->ggml_type, ids, n_rows,
                                  p->hidden_dim, out_rows, p->dequant_ctx);
    }
    for (int32_t r = 0; r < n_rows; r++) {
        const uint8_t *row_ptr = p->table_ptr + (size_t)ids[r] * p->row_bytes;
        if (embed_dequant_row_f32(row_ptr, p->ggml_type, p->hidden_dim,
                                  out_rows + (size_t)r * (size_t)p->hidden_dim) != 0) {
            return -1;
        }
    }
    return 0;
}

TriPiEmbedStatus tripi_embed_static_encode(
    const TriPiEmbedStaticProvider *prov,
    const TriPiEmbedRequest *req,
    TriPiEmbedResponse *out_resp,
    char *err_buf,
    size_t err_cap
) {
    if (!out_resp) {
        set_err(err_buf, err_cap, "out_resp is NULL");
        return TRIPI_EMBED_ERR_INVALID_ARG;
    }
    memset(out_resp, 0, sizeof(*out_resp));

    if (!prov) {
        set_err(err_buf, err_cap, "this model does not support embeddings");
        return TRIPI_EMBED_ERR_UNSUPPORTED_MODEL;
    }
    if (!req) {
        set_err(err_buf, err_cap, "request is NULL");
        return TRIPI_EMBED_ERR_INVALID_ARG;
    }
    if (prov->role != TRIPI_EMBED_ROLE_STATIC) {
        set_err(err_buf, err_cap, "provider does not expose static embedding role");
        return TRIPI_EMBED_ERR_UNSUPPORTED_MODEL;
    }
    if (req->required_role != TRIPI_EMBED_ROLE_NONE && req->required_role != prov->role) {
        set_err(err_buf, err_cap, "requested role \"%s\" incompatible with provider role \"%s\"",
                tripi_embed_role_name(req->required_role), tripi_embed_role_name(prov->role));
        return TRIPI_EMBED_ERR_UNSUPPORTED_MODEL;
    }
    if (req->model && req->model[0] && strcmp(req->model, prov->model_id) != 0) {
        set_err(err_buf, err_cap, "model \"%s\" not found", req->model);
        return TRIPI_EMBED_ERR_MODEL_NOT_FOUND;
    }
    if (!prov->table_ptr || prov->hidden_dim <= 0 || prov->vocab_size <= 0) {
        set_err(err_buf, err_cap, "missing embedding matrix");
        return TRIPI_EMBED_ERR_MISSING_MATRIX;
    }
    if (!req->inputs || req->n_inputs == 0u) {
        set_err(err_buf, err_cap, "empty input list");
        return TRIPI_EMBED_ERR_EMPTY_INPUT;
    }
    if (req->n_inputs > prov->max_inputs) {
        set_err(err_buf, err_cap, "input count %zu exceeds limit %zu",
                req->n_inputs, prov->max_inputs);
        return TRIPI_EMBED_ERR_BUDGET_EXCEEDED;
    }
    if (req->encoding_format != TRIPI_EMBED_FORMAT_FLOAT &&
        req->encoding_format != TRIPI_EMBED_FORMAT_BASE64) {
        set_err(err_buf, err_cap, "unsupported encoding_format");
        return TRIPI_EMBED_ERR_INVALID_ARG;
    }
    if (req->truncation != TRIPI_EMBED_TRUNC_FIRST_N &&
        req->truncation != TRIPI_EMBED_TRUNC_REJECT) {
        set_err(err_buf, err_cap, "unsupported truncation policy");
        return TRIPI_EMBED_ERR_INVALID_ARG;
    }

    int32_t out_dim = (req->dimensions > 0) ? req->dimensions : prov->default_dim;
    if (req->dimensions < 0 || !tripi_embed_static_dim_allowed(prov, out_dim)) {
        set_err(err_buf, err_cap, "requested dimensions %d not supported (default=%d, native=%d)",
                req->dimensions, prov->default_dim, prov->hidden_dim);
        return TRIPI_EMBED_ERR_DIM_UNSUPPORTED;
    }

    int32_t max_tok = (req->max_tokens > 0) ? req->max_tokens : prov->max_tokens_per_input;
    if (req->max_tokens < 0 || max_tok > prov->max_tokens_per_input) {
        set_err(err_buf, err_cap, "max_tokens %d exceeds static limit %d",
                req->max_tokens, prov->max_tokens_per_input);
        return TRIPI_EMBED_ERR_INVALID_ARG;
    }

    /* Validate output element product & memory budget BEFORE allocating */
    if (req->n_inputs > SIZE_MAX / (size_t)out_dim) {
        set_err(err_buf, err_cap, "output element count overflow");
        return TRIPI_EMBED_ERR_BUDGET_EXCEEDED;
    }
    size_t out_floats = req->n_inputs * (size_t)out_dim;
    if (out_floats > prov->max_output_floats) {
        set_err(err_buf, err_cap, "output element count %zu exceeds limit %zu",
                out_floats, prov->max_output_floats);
        return TRIPI_EMBED_ERR_BUDGET_EXCEEDED;
    }
    if (out_floats > SIZE_MAX / sizeof(float)) {
        set_err(err_buf, err_cap, "output byte size overflow");
        return TRIPI_EMBED_ERR_BUDGET_EXCEEDED;
    }
    size_t vec_bytes = out_floats * sizeof(float);
    size_t row_scratch_elems = (size_t)max_tok * (size_t)prov->hidden_dim;
    if ((size_t)max_tok > SIZE_MAX / (size_t)prov->hidden_dim ||
        row_scratch_elems > SIZE_MAX / sizeof(float)) {
        set_err(err_buf, err_cap, "row scratch size overflow");
        return TRIPI_EMBED_ERR_BUDGET_EXCEEDED;
    }
    size_t scratch_bytes = row_scratch_elems * sizeof(float)
                         + (size_t)out_dim * sizeof(double)
                         + req->n_inputs * (2u * sizeof(int32_t) + sizeof(uint8_t));
    if (vec_bytes > SIZE_MAX - scratch_bytes ||
        vec_bytes + scratch_bytes > prov->max_mem_bytes) {
        set_err(err_buf, err_cap, "request memory estimate (%zu B) exceeds budget (%zu B)",
                (vec_bytes <= SIZE_MAX - scratch_bytes) ? (vec_bytes + scratch_bytes) : SIZE_MAX,
                prov->max_mem_bytes);
        return TRIPI_EMBED_ERR_BUDGET_EXCEEDED;
    }

    /* Validate aggregate input bytes up front */
    size_t total_text_bytes = 0u;
    for (size_t i = 0; i < req->n_inputs; i++) {
        const TriPiEmbedInput *in = &req->inputs[i];
        if (in->kind == TRIPI_EMBED_INPUT_TEXT) {
            if (!in->text || in->text_len == 0u) {
                set_err(err_buf, err_cap, "input[%zu] is empty text", i);
                return TRIPI_EMBED_ERR_EMPTY_INPUT;
            }
            if (in->text_len > prov->max_input_bytes) {
                set_err(err_buf, err_cap, "input[%zu] byte length %zu exceeds limit %zu",
                        i, in->text_len, prov->max_input_bytes);
                return TRIPI_EMBED_ERR_BUDGET_EXCEEDED;
            }
            if (in->text_len > prov->max_total_bytes - total_text_bytes) {
                set_err(err_buf, err_cap, "aggregate input bytes exceed limit %zu",
                        prov->max_total_bytes);
                return TRIPI_EMBED_ERR_BUDGET_EXCEEDED;
            }
            total_text_bytes += in->text_len;
        } else if (in->kind == TRIPI_EMBED_INPUT_TOKENS) {
            if (!in->token_ids || in->n_tokens == 0u) {
                set_err(err_buf, err_cap, "input[%zu] has empty token_ids", i);
                return TRIPI_EMBED_ERR_EMPTY_INPUT;
            }
            if (in->n_tokens > prov->max_total_tokens) {
                set_err(err_buf, err_cap, "input[%zu] token count %zu exceeds budget %zu",
                        i, in->n_tokens, prov->max_total_tokens);
                return TRIPI_EMBED_ERR_BUDGET_EXCEEDED;
            }
        } else {
            set_err(err_buf, err_cap, "input[%zu] has invalid kind %d", i, (int)in->kind);
            return TRIPI_EMBED_ERR_INVALID_ARG;
        }
    }

    TriPiEmbedStatus st = TRIPI_EMBED_OK;
    float   *vectors       = NULL;
    int32_t *prompt_tokens = NULL;
    int32_t *used_tokens   = NULL;
    uint8_t *truncated     = NULL;
    float   *row_scratch   = NULL;
    double  *acc           = NULL;
    int32_t *tok_ids_owned = NULL;

    vectors       = (float   *)embed_calloc(&prov->alloc, out_floats, sizeof(float));
    prompt_tokens = (int32_t *)embed_calloc(&prov->alloc, req->n_inputs, sizeof(int32_t));
    used_tokens   = (int32_t *)embed_calloc(&prov->alloc, req->n_inputs, sizeof(int32_t));
    truncated     = (uint8_t *)embed_calloc(&prov->alloc, req->n_inputs, sizeof(uint8_t));
    row_scratch   = (float   *)embed_alloc(&prov->alloc, row_scratch_elems * sizeof(float));
    acc           = (double  *)embed_alloc(&prov->alloc, (size_t)out_dim * sizeof(double));

    if (!vectors || !prompt_tokens || !used_tokens || !truncated || !row_scratch || !acc) {
        set_err(err_buf, err_cap, "out of memory during static embedding");
        st = TRIPI_EMBED_ERR_OOM;
        goto fail;
    }

    int64_t total_prompt = 0;
    int64_t total_used   = 0;

    for (size_t i = 0; i < req->n_inputs; i++) {
        const TriPiEmbedInput *in = &req->inputs[i];
        const int32_t *ids = NULL;
        size_t n_tok = 0u;

        free(tok_ids_owned);
        tok_ids_owned = NULL;

        if (in->kind == TRIPI_EMBED_INPUT_TEXT) {
            if (!prov->tok) {
                set_err(err_buf, err_cap, "tokenizer unavailable for text input[%zu]", i);
                st = TRIPI_EMBED_ERR_TOKENIZE;
                goto fail;
            }
            int32_t nt = tripi_tok_encode(prov->tok, in->text, in->text_len, 0, false, &tok_ids_owned);
            if (nt < 0) {
                set_err(err_buf, err_cap, "tokenization failed for input[%zu]", i);
                st = TRIPI_EMBED_ERR_TOKENIZE;
                goto fail;
            }
            if (nt == 0 || !tok_ids_owned) {
                set_err(err_buf, err_cap, "input[%zu] produced zero tokens", i);
                st = TRIPI_EMBED_ERR_EMPTY_INPUT;
                goto fail;
            }
            ids   = tok_ids_owned;
            n_tok = (size_t)nt;
        } else {
            ids   = in->token_ids;
            n_tok = in->n_tokens;
        }

        if ((size_t)total_prompt > prov->max_total_tokens ||
            n_tok > prov->max_total_tokens - (size_t)total_prompt) {
            set_err(err_buf, err_cap, "total token count exceeds CPU budget (%zu)",
                    prov->max_total_tokens);
            st = TRIPI_EMBED_ERR_BUDGET_EXCEEDED;
            goto fail;
        }

        bool is_trunc = false;
        size_t use_n = n_tok;
        if (use_n > (size_t)max_tok) {
            if (req->truncation == TRIPI_EMBED_TRUNC_REJECT) {
                set_err(err_buf, err_cap, "input[%zu] has %zu tokens (exceeds max_tokens=%d)",
                        i, n_tok, max_tok);
                st = TRIPI_EMBED_ERR_TOO_LONG;
                goto fail;
            }
            use_n = (size_t)max_tok;
            is_trunc = true;
        }

        /* Strictly validate EVERY token ID (both used and trailing if provided) */
        for (size_t r = 0; r < n_tok; r++) {
            if (ids[r] < 0 || ids[r] >= prov->vocab_size) {
                set_err(err_buf, err_cap, "input[%zu] token_id[%zu]=%d out of range [0, %d)",
                        i, r, ids[r], prov->vocab_size);
                st = TRIPI_EMBED_ERR_INVALID_TOKEN_ID;
                goto fail;
            }
        }

        if (dequant_rows_checked(prov, ids, (int32_t)use_n, row_scratch) != 0) {
            set_err(err_buf, err_cap, "row dequantization failed for input[%zu]", i);
            st = TRIPI_EMBED_ERR_UNSUPPORTED_DTYPE;
            goto fail;
        }

        memset(acc, 0, (size_t)out_dim * sizeof(double));
        for (size_t r = 0; r < use_n; r++) {
            const float *rv = row_scratch + r * (size_t)prov->hidden_dim;
            for (int32_t h = 0; h < prov->hidden_dim; h++) {
                float v = rv[h];
                if (!isfinite(v)) {
                    set_err(err_buf, err_cap, "non-finite embedding value at input[%zu] token %zu dim %d",
                            i, r, h);
                    st = TRIPI_EMBED_ERR_DEGENERATE_NORM;
                    goto fail;
                }
                int32_t d = h % out_dim;
                double sgn = (((h / out_dim) ^ (h * 13)) & 1) ? -1.0 : 1.0;
                acc[d] += sgn * (double)v;
            }
        }

        double ss = 0.0;
        for (int32_t d = 0; d < out_dim; d++) {
            if (!isfinite(acc[d])) {
                set_err(err_buf, err_cap, "non-finite pooled accumulator at input[%zu]", i);
                st = TRIPI_EMBED_ERR_DEGENERATE_NORM;
                goto fail;
            }
            ss += acc[d] * acc[d];
        }
        /* NEVER silently substitute a hash vector on zero/degenerate/nonfinite norm! */
        if (!isfinite(ss) || ss <= 1e-12) {
            set_err(err_buf, err_cap, "degenerate or zero vector norm at input[%zu] (ss=%.3e)", i, ss);
            st = TRIPI_EMBED_ERR_DEGENERATE_NORM;
            goto fail;
        }

        double scale = req->normalize ? (1.0 / sqrt(ss)) : (1.0 / (double)use_n);
        if (!isfinite(scale)) {
            set_err(err_buf, err_cap, "non-finite normalization scale at input[%zu]", i);
            st = TRIPI_EMBED_ERR_DEGENERATE_NORM;
            goto fail;
        }

        float *dst = vectors + i * (size_t)out_dim;
        for (int32_t d = 0; d < out_dim; d++) {
            float val = (float)(acc[d] * scale);
            if (!isfinite(val)) {
                set_err(err_buf, err_cap, "non-finite output float at input[%zu] dim %d", i, d);
                st = TRIPI_EMBED_ERR_DEGENERATE_NORM;
                goto fail;
            }
            dst[d] = val;
        }

        prompt_tokens[i] = (int32_t)n_tok;
        used_tokens[i]   = (int32_t)use_n;
        truncated[i]     = is_trunc ? 1u : 0u;
        total_prompt    += (int64_t)n_tok;
        total_used      += (int64_t)use_n;
    }

    free(tok_ids_owned);
    embed_free(&prov->alloc, row_scratch);
    embed_free(&prov->alloc, acc);

    out_resp->role                = prov->role;
    snprintf(out_resp->role_label, sizeof(out_resp->role_label), "%s", tripi_embed_role_name(prov->role));
    snprintf(out_resp->model,      sizeof(out_resp->model),      "%s", prov->model_id);
    out_resp->n_inputs            = req->n_inputs;
    out_resp->dim                 = out_dim;
    out_resp->vectors             = vectors;
    out_resp->prompt_tokens       = prompt_tokens;
    out_resp->used_tokens         = used_tokens;
    out_resp->truncated           = truncated;
    out_resp->total_prompt_tokens = total_prompt;
    out_resp->total_used_tokens   = total_used;
    out_resp->normalized          = req->normalize;
    out_resp->truncation          = req->truncation;
    out_resp->max_tokens          = max_tok;
    out_resp->encoding_format     = req->encoding_format;
    out_resp->alloc               = prov->alloc;
    return TRIPI_EMBED_OK;

fail:
    free(tok_ids_owned);
    embed_free(&prov->alloc, row_scratch);
    embed_free(&prov->alloc, acc);
    embed_free(&prov->alloc, vectors);
    embed_free(&prov->alloc, prompt_tokens);
    embed_free(&prov->alloc, used_tokens);
    embed_free(&prov->alloc, truncated);
    return st;
}

int tripi_embed_static_ollama_callback(
    void *user,
    const char *const *inputs,
    size_t n_inputs,
    float **out_vecs,
    int *out_dim,
    int *out_prompt_tokens,
    char *err_msg,
    size_t err_cap
) {
    if (!out_vecs || !out_dim) return -1;
    *out_vecs = NULL;
    *out_dim  = 0;
    if (out_prompt_tokens) *out_prompt_tokens = 0;

    const TriPiEmbedStaticProvider *prov = (const TriPiEmbedStaticProvider *)user;
    if (!prov || !inputs || n_inputs == 0u) {
        set_err(err_msg, err_cap, "this model does not support embeddings");
        return -1;
    }

    TriPiEmbedInput *in_arr = (TriPiEmbedInput *)calloc(n_inputs, sizeof(TriPiEmbedInput));
    if (!in_arr) {
        set_err(err_msg, err_cap, "out of memory");
        return -1;
    }
    for (size_t i = 0; i < n_inputs; i++) {
        in_arr[i].kind     = TRIPI_EMBED_INPUT_TEXT;
        in_arr[i].text     = inputs[i];
        in_arr[i].text_len = inputs[i] ? strlen(inputs[i]) : 0u;
    }

    TriPiEmbedRequest req;
    tripi_embed_request_init(&req);
    req.inputs   = in_arr;
    req.n_inputs = n_inputs;

    TriPiEmbedResponse resp;
    TriPiEmbedStatus st = tripi_embed_static_encode(prov, &req, &resp, err_msg, err_cap);
    free(in_arr);
    if (st != TRIPI_EMBED_OK) return -1;

    /* Copy into standard malloc buffer because tripi_ollama.c calls free(*out_vecs). */
    size_t n_floats = resp.n_inputs * (size_t)resp.dim;
    float *std_vecs = (float *)malloc(n_floats * sizeof(float));
    if (!std_vecs) {
        tripi_embed_response_free(&resp);
        set_err(err_msg, err_cap, "out of memory");
        return -1;
    }
    memcpy(std_vecs, resp.vectors, n_floats * sizeof(float));
    *out_vecs = std_vecs;
    *out_dim  = resp.dim;
    if (out_prompt_tokens) *out_prompt_tokens = (int)resp.total_prompt_tokens;
    tripi_embed_response_free(&resp);
    return 0;
}

/* ============================================================================
 * RFC 4648 Base64 IEEE-754 Little-Endian Float32 Helpers
 * ============================================================================ */
static const char kB64Enc[65] =
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

static int b64_dec_char(unsigned char c) {
    if (c >= 'A' && c <= 'Z') return (int)(c - 'A');
    if (c >= 'a' && c <= 'z') return (int)(c - 'a' + 26);
    if (c >= '0' && c <= '9') return (int)(c - '0' + 52);
    if (c == '+') return 62;
    if (c == '/') return 63;
    return -1;
}

char *tripi_embed_base64_encode_f32_le(const float *vals, size_t count, size_t *out_len) {
    if (out_len) *out_len = 0u;
    if (!vals && count > 0u) return NULL;
    if (count > SIZE_MAX / 4u) return NULL;
    size_t nbytes = count * 4u;
    if (nbytes > (SIZE_MAX - 4u) / 4u * 3u) return NULL;

    uint8_t *raw = nbytes ? (uint8_t *)malloc(nbytes) : NULL;
    if (nbytes > 0u && !raw) return NULL;
    for (size_t i = 0; i < count; i++) {
        uint32_t bits = 0u;
        memcpy(&bits, &vals[i], 4u);
        raw[i * 4u + 0u] = (uint8_t)(bits & 0xFFu);
        raw[i * 4u + 1u] = (uint8_t)((bits >> 8) & 0xFFu);
        raw[i * 4u + 2u] = (uint8_t)((bits >> 16) & 0xFFu);
        raw[i * 4u + 3u] = (uint8_t)((bits >> 24) & 0xFFu);
    }

    size_t enc_len = ((nbytes + 2u) / 3u) * 4u;
    char *out = (char *)malloc(enc_len + 1u);
    if (!out) { free(raw); return NULL; }

    size_t i = 0u, o = 0u;
    while (i + 3u <= nbytes) {
        uint32_t v = ((uint32_t)raw[i] << 16) | ((uint32_t)raw[i + 1u] << 8) | (uint32_t)raw[i + 2u];
        out[o++] = kB64Enc[(v >> 18) & 0x3Fu];
        out[o++] = kB64Enc[(v >> 12) & 0x3Fu];
        out[o++] = kB64Enc[(v >> 6)  & 0x3Fu];
        out[o++] = kB64Enc[v & 0x3Fu];
        i += 3u;
    }
    if (i + 1u == nbytes) {
        uint32_t v = (uint32_t)raw[i] << 16;
        out[o++] = kB64Enc[(v >> 18) & 0x3Fu];
        out[o++] = kB64Enc[(v >> 12) & 0x3Fu];
        out[o++] = '=';
        out[o++] = '=';
    } else if (i + 2u == nbytes) {
        uint32_t v = ((uint32_t)raw[i] << 16) | ((uint32_t)raw[i + 1u] << 8);
        out[o++] = kB64Enc[(v >> 18) & 0x3Fu];
        out[o++] = kB64Enc[(v >> 12) & 0x3Fu];
        out[o++] = kB64Enc[(v >> 6)  & 0x3Fu];
        out[o++] = '=';
    }
    out[o] = '\0';
    free(raw);
    if (out_len) *out_len = o;
    return out;
}

int tripi_embed_base64_decode_f32_le(
    const char *b64,
    size_t b64_len,
    float **out_vals,
    size_t *out_count
) {
    if (!out_vals || !out_count) return -1;
    *out_vals  = NULL;
    *out_count = 0u;
    if (!b64 || (b64_len % 4u) != 0u) return -1;
    if (b64_len == 0u) return 0;

    size_t pad = 0u;
    if (b64[b64_len - 1u] == '=') pad++;
    if (b64[b64_len - 2u] == '=') pad++;
    size_t nbytes = (b64_len / 4u) * 3u - pad;
    if ((nbytes % 4u) != 0u) return -1;

    uint8_t *raw = (uint8_t *)malloc(nbytes ? nbytes : 1u);
    if (!raw) return -1;

    size_t o = 0u;
    for (size_t i = 0u; i < b64_len; i += 4u) {
        int a = b64_dec_char((unsigned char)b64[i]);
        int b = b64_dec_char((unsigned char)b64[i + 1u]);
        bool p2 = (b64[i + 2u] == '=');
        bool p3 = (b64[i + 3u] == '=');
        int c = p2 ? 0 : b64_dec_char((unsigned char)b64[i + 2u]);
        int d = p3 ? 0 : b64_dec_char((unsigned char)b64[i + 3u]);
        if (a < 0 || b < 0 || c < 0 || d < 0 || (p2 && !p3) || ((p2 || p3) && i + 4u != b64_len)) {
            free(raw);
            return -1;
        }
        uint32_t v = ((uint32_t)a << 18) | ((uint32_t)b << 12) | ((uint32_t)c << 6) | (uint32_t)d;
        if (o < nbytes) raw[o++] = (uint8_t)((v >> 16) & 0xFFu);
        if (!p2 && o < nbytes) raw[o++] = (uint8_t)((v >> 8) & 0xFFu);
        if (!p3 && o < nbytes) raw[o++] = (uint8_t)(v & 0xFFu);
    }

    size_t cnt = nbytes / 4u;
    float *vals = (float *)malloc(cnt * sizeof(float));
    if (!vals) { free(raw); return -1; }
    for (size_t i = 0u; i < cnt; i++) {
        uint32_t bits = ((uint32_t)raw[i * 4u + 0u])
                      | ((uint32_t)raw[i * 4u + 1u] << 8)
                      | ((uint32_t)raw[i * 4u + 2u] << 16)
                      | ((uint32_t)raw[i * 4u + 3u] << 24);
        memcpy(&vals[i], &bits, 4u);
    }
    free(raw);
    *out_vals  = vals;
    *out_count = cnt;
    return 0;
}

/* ============================================================================
 * JSON Parsing & Response Serialization (OpenAI & Ollama)
 * ============================================================================ */
typedef struct {
    TriPiEmbedInput *inputs;
    size_t           n_inputs;
    int32_t        **owned_tok_bufs;
    size_t           n_owned_tok_bufs;
} ParsedEmbedInputs;

static void parsed_inputs_free(ParsedEmbedInputs *pi) {
    if (!pi) return;
    for (size_t i = 0; i < pi->n_owned_tok_bufs; i++) free(pi->owned_tok_bufs[i]);
    free(pi->owned_tok_bufs);
    free(pi->inputs);
    memset(pi, 0, sizeof(*pi));
}

static TriPiEmbedStatus parse_int_token_array(
    const TriPiJson *arr,
    int32_t **out_ids,
    size_t *out_len,
    char *err_buf,
    size_t err_cap
) {
    if (!arr || arr->type != TRIPI_JSON_ARRAY || arr->v.arr.len == 0u) {
        set_err(err_buf, err_cap, "token ID array must be non-empty");
        return TRIPI_EMBED_ERR_EMPTY_INPUT;
    }
    size_t n = arr->v.arr.len;
    int32_t *ids = (int32_t *)malloc(n * sizeof(int32_t));
    if (!ids) {
        set_err(err_buf, err_cap, "out of memory parsing token IDs");
        return TRIPI_EMBED_ERR_OOM;
    }
    for (size_t i = 0; i < n; i++) {
        int64_t v = 0;
        if (!tripi_json_as_i64_exact(arr->v.arr.items[i], &v) || v < 0 || v > INT32_MAX) {
            free(ids);
            set_err(err_buf, err_cap, "invalid token ID at index %zu (must be non-negative int32)", i);
            return TRIPI_EMBED_ERR_INVALID_TOKEN_ID;
        }
        ids[i] = (int32_t)v;
    }
    *out_ids = ids;
    *out_len = n;
    return TRIPI_EMBED_OK;
}

static TriPiEmbedStatus parse_json_inputs(
    const TriPiJson *jin,
    bool allow_token_ids,
    ParsedEmbedInputs *out,
    char *err_buf,
    size_t err_cap
) {
    memset(out, 0, sizeof(*out));
    if (!jin) {
        set_err(err_buf, err_cap, "missing 'input' field");
        return TRIPI_EMBED_ERR_EMPTY_INPUT;
    }
    if (jin->type == TRIPI_JSON_STRING) {
        if (!jin->v.str.s || jin->v.str.len == 0u) {
            set_err(err_buf, err_cap, "'input' string must be non-empty");
            return TRIPI_EMBED_ERR_EMPTY_INPUT;
        }
        out->inputs = (TriPiEmbedInput *)calloc(1u, sizeof(TriPiEmbedInput));
        if (!out->inputs) {
            set_err(err_buf, err_cap, "out of memory");
            return TRIPI_EMBED_ERR_OOM;
        }
        out->inputs[0].kind     = TRIPI_EMBED_INPUT_TEXT;
        out->inputs[0].text     = jin->v.str.s;
        out->inputs[0].text_len = jin->v.str.len;
        out->n_inputs = 1u;
        return TRIPI_EMBED_OK;
    }
    if (jin->type != TRIPI_JSON_ARRAY) {
        set_err(err_buf, err_cap, "'input' must be a string, array of strings, or token IDs");
        return TRIPI_EMBED_ERR_INVALID_ARG;
    }
    if (jin->v.arr.len == 0u) {
        set_err(err_buf, err_cap, "'input' array must not be empty");
        return TRIPI_EMBED_ERR_EMPTY_INPUT;
    }

    const TriPiJson *first = jin->v.arr.items[0];
    if (!first) {
        set_err(err_buf, err_cap, "invalid NULL element in 'input' array");
        return TRIPI_EMBED_ERR_INVALID_ARG;
    }

    if (first->type == TRIPI_JSON_STRING) {
        size_t n = jin->v.arr.len;
        out->inputs = (TriPiEmbedInput *)calloc(n, sizeof(TriPiEmbedInput));
        if (!out->inputs) { set_err(err_buf, err_cap, "out of memory"); return TRIPI_EMBED_ERR_OOM; }
        for (size_t i = 0; i < n; i++) {
            const TriPiJson *it = jin->v.arr.items[i];
            if (!it || it->type != TRIPI_JSON_STRING) {
                parsed_inputs_free(out);
                set_err(err_buf, err_cap, "'input' array elements must all be strings");
                return TRIPI_EMBED_ERR_INVALID_ARG;
            }
            if (!it->v.str.s || it->v.str.len == 0u) {
                parsed_inputs_free(out);
                set_err(err_buf, err_cap, "'input[%zu]' string must be non-empty", i);
                return TRIPI_EMBED_ERR_EMPTY_INPUT;
            }
            out->inputs[i].kind     = TRIPI_EMBED_INPUT_TEXT;
            out->inputs[i].text     = it->v.str.s;
            out->inputs[i].text_len = it->v.str.len;
        }
        out->n_inputs = n;
        return TRIPI_EMBED_OK;
    }

    if (allow_token_ids && first->type == TRIPI_JSON_NUMBER) {
        int32_t *ids = NULL;
        size_t n_tok = 0u;
        TriPiEmbedStatus st = parse_int_token_array(jin, &ids, &n_tok, err_buf, err_cap);
        if (st != TRIPI_EMBED_OK) return st;
        out->inputs         = (TriPiEmbedInput *)calloc(1u, sizeof(TriPiEmbedInput));
        out->owned_tok_bufs = (int32_t **)calloc(1u, sizeof(int32_t *));
        if (!out->inputs || !out->owned_tok_bufs) {
            free(ids);
            parsed_inputs_free(out);
            set_err(err_buf, err_cap, "out of memory");
            return TRIPI_EMBED_ERR_OOM;
        }
        out->owned_tok_bufs[0]  = ids;
        out->n_owned_tok_bufs   = 1u;
        out->inputs[0].kind     = TRIPI_EMBED_INPUT_TOKENS;
        out->inputs[0].token_ids = ids;
        out->inputs[0].n_tokens  = n_tok;
        out->n_inputs = 1u;
        return TRIPI_EMBED_OK;
    }

    if (allow_token_ids && first->type == TRIPI_JSON_ARRAY) {
        size_t n = jin->v.arr.len;
        out->inputs         = (TriPiEmbedInput *)calloc(n, sizeof(TriPiEmbedInput));
        out->owned_tok_bufs = (int32_t **)calloc(n, sizeof(int32_t *));
        if (!out->inputs || !out->owned_tok_bufs) {
            parsed_inputs_free(out);
            set_err(err_buf, err_cap, "out of memory");
            return TRIPI_EMBED_ERR_OOM;
        }
        for (size_t i = 0; i < n; i++) {
            const TriPiJson *sub = jin->v.arr.items[i];
            if (!sub || sub->type != TRIPI_JSON_ARRAY) {
                parsed_inputs_free(out);
                set_err(err_buf, err_cap, "'input[%zu]' must be a token ID array", i);
                return TRIPI_EMBED_ERR_INVALID_ARG;
            }
            int32_t *ids = NULL;
            size_t n_tok = 0u;
            TriPiEmbedStatus st = parse_int_token_array(sub, &ids, &n_tok, err_buf, err_cap);
            if (st != TRIPI_EMBED_OK) {
                parsed_inputs_free(out);
                return st;
            }
            out->owned_tok_bufs[out->n_owned_tok_bufs++] = ids;
            out->inputs[i].kind      = TRIPI_EMBED_INPUT_TOKENS;
            out->inputs[i].token_ids = ids;
            out->inputs[i].n_tokens  = n_tok;
        }
        out->n_inputs = n;
        return TRIPI_EMBED_OK;
    }

    set_err(err_buf, err_cap, "unsupported element type in 'input' array");
    return TRIPI_EMBED_ERR_INVALID_ARG;
}

static void format_openai_err_json(TriPiJsonBuf *jb, const char *code, const char *msg) {
    tripi_jb_puts(jb, "{\"error\":{\"message\":");
    tripi_jb_cstr(jb, msg ? msg : "embedding request failed");
    tripi_jb_puts(jb, ",\"type\":\"invalid_request_error\",\"code\":");
    tripi_jb_cstr(jb, code ? code : "invalid_request");
    tripi_jb_puts(jb, "}}");
}

static void format_ollama_err_json(TriPiJsonBuf *jb, const char *msg) {
    tripi_jb_puts(jb, "{\"error\":");
    tripi_jb_cstr(jb, msg ? msg : "embedding request failed");
    tripi_jb_putc(jb, '}');
}

int tripi_embed_format_openai_response(const TriPiEmbedResponse *resp, TriPiJsonBuf *jb) {
    if (!resp || !jb || !resp->vectors || resp->dim <= 0 || resp->n_inputs == 0u) return -1;

    tripi_jb_puts(jb, "{\"object\":\"list\",\"model\":");
    tripi_jb_cstr(jb, resp->model);
    tripi_jb_puts(jb, ",\"embedding_role\":");
    tripi_jb_cstr(jb, resp->role_label[0] ? resp->role_label : tripi_embed_role_name(resp->role));
    tripi_jb_puts(jb, ",\"tripi_metadata\":{\"role\":");
    tripi_jb_cstr(jb, resp->role_label[0] ? resp->role_label : tripi_embed_role_name(resp->role));
    char trunc_buf[32];
    if (resp->truncation == TRIPI_EMBED_TRUNC_REJECT) {
        snprintf(trunc_buf, sizeof(trunc_buf), "reject");
    } else {
        int32_t eff_max = (resp->max_tokens > 0) ? resp->max_tokens : TRIPI_EMBED_STATIC_DEFAULT_MAX_TOKENS;
        snprintf(trunc_buf, sizeof(trunc_buf), "first_%d", eff_max);
    }
    tripi_jb_printf(jb, ",\"normalized\":%s,\"truncation_policy\":\"%s\",\"max_tokens\":%d,\"dimensions\":%d,\"encoding_format\":\"%s\"}",
                    resp->normalized ? "true" : "false",
                    trunc_buf,
                    resp->max_tokens,
                    resp->dim,
                    (resp->encoding_format == TRIPI_EMBED_FORMAT_BASE64) ? "base64" : "float");

    tripi_jb_puts(jb, ",\"data\":[");
    for (size_t i = 0; i < resp->n_inputs; i++) {
        if (i > 0u) tripi_jb_putc(jb, ',');
        tripi_jb_printf(jb, "{\"object\":\"embedding\",\"index\":%zu,\"embedding\":", i);
        const float *vec = resp->vectors + i * (size_t)resp->dim;
        if (resp->encoding_format == TRIPI_EMBED_FORMAT_BASE64) {
            size_t b64_len = 0u;
            char *b64 = tripi_embed_base64_encode_f32_le(vec, (size_t)resp->dim, &b64_len);
            if (!b64) return -1;
            tripi_jb_str(jb, b64, b64_len);
            free(b64);
        } else {
            tripi_jb_putc(jb, '[');
            for (int32_t d = 0; d < resp->dim; d++) {
                if (!isfinite(vec[d])) return -1;
                if (d > 0) tripi_jb_putc(jb, ',');
                tripi_jb_printf(jb, "%.7g", (double)vec[d]);
            }
            tripi_jb_putc(jb, ']');
        }
        tripi_jb_putc(jb, '}');
    }
    tripi_jb_printf(jb, "],\"usage\":{\"prompt_tokens\":%lld,\"total_tokens\":%lld}}",
                    (long long)resp->total_prompt_tokens,
                    (long long)resp->total_prompt_tokens);
    return 0;
}

int tripi_embed_format_ollama_response(
    const TriPiEmbedResponse *resp,
    bool legacy_single,
    int64_t total_duration_ns,
    int64_t load_duration_ns,
    TriPiJsonBuf *jb
) {
    if (!resp || !jb || !resp->vectors || resp->dim <= 0 || resp->n_inputs == 0u) return -1;
    if (total_duration_ns < 0) total_duration_ns = 0;
    if (load_duration_ns  < 0) load_duration_ns  = 0;

    if (legacy_single) {
        tripi_jb_puts(jb, "{\"embedding\":[");
        for (int32_t d = 0; d < resp->dim; d++) {
            if (!isfinite(resp->vectors[d])) return -1;
            if (d > 0) tripi_jb_putc(jb, ',');
            tripi_jb_printf(jb, "%.7g", (double)resp->vectors[d]);
        }
        tripi_jb_puts(jb, "],\"embedding_role\":");
        tripi_jb_cstr(jb, resp->role_label[0] ? resp->role_label : tripi_embed_role_name(resp->role));
        tripi_jb_putc(jb, '}');
        return 0;
    }

    tripi_jb_puts(jb, "{\"model\":");
    tripi_jb_cstr(jb, resp->model);
    tripi_jb_puts(jb, ",\"embedding_role\":");
    tripi_jb_cstr(jb, resp->role_label[0] ? resp->role_label : tripi_embed_role_name(resp->role));
    tripi_jb_puts(jb, ",\"embeddings\":[");
    for (size_t i = 0; i < resp->n_inputs; i++) {
        if (i > 0u) tripi_jb_putc(jb, ',');
        tripi_jb_putc(jb, '[');
        const float *vec = resp->vectors + i * (size_t)resp->dim;
        for (int32_t d = 0; d < resp->dim; d++) {
            if (!isfinite(vec[d])) return -1;
            if (d > 0) tripi_jb_putc(jb, ',');
            tripi_jb_printf(jb, "%.7g", (double)vec[d]);
        }
        tripi_jb_putc(jb, ']');
    }
    tripi_jb_printf(jb, "],\"total_duration\":%lld,\"load_duration\":%lld,\"prompt_eval_count\":%lld}",
                    (long long)total_duration_ns,
                    (long long)load_duration_ns,
                    (long long)resp->total_prompt_tokens);
    return 0;
}

static bool embed_json_validate_strict(const TriPiJson *j, int depth) {
    if (!j || depth > 32) return false;
    switch (j->type) {
        case TRIPI_JSON_STRING:
            return !tripi_json_str_has_nul(j);
        case TRIPI_JSON_NUMBER:
            return (j->num_flags & (TRIPI_JSON_NUM_LEAD_ZERO | TRIPI_JSON_NUM_F64_OVERFLOW)) == 0u &&
                   isfinite(j->v.num);
        case TRIPI_JSON_ARRAY:
            for (size_t i = 0; i < j->v.arr.len; i++) {
                if (!embed_json_validate_strict(j->v.arr.items[i], depth + 1)) return false;
            }
            return true;
        case TRIPI_JSON_OBJECT:
            for (size_t i = 0; i < j->v.obj.len; i++) {
                if (!embed_json_validate_strict(j->v.obj.vals[i], depth + 1)) return false;
            }
            return true;
        default:
            return true;
    }
}

static TriPiJson *embed_parse_strict_json(const char *body, size_t body_len, char *err_buf, size_t err_cap) {
    if (!body || body_len == 0u) {
        set_err(err_buf, err_cap, "empty JSON request body");
        return NULL;
    }
    if (memchr(body, '\0', body_len) != NULL) {
        set_err(err_buf, err_cap, "embedded NUL byte in JSON request body");
        return NULL;
    }
    TriPiJson *j = tripi_json_parse(body, body_len);
    if (!j) {
        set_err(err_buf, err_cap, "invalid JSON request body");
        return NULL;
    }
    if (!embed_json_validate_strict(j, 0)) {
        tripi_json_free(j);
        set_err(err_buf, err_cap, "JSON contains forbidden NUL string or invalid number");
        return NULL;
    }
    return j;
}

TriPiEmbedStatus tripi_embed_handle_openai_json(
    const TriPiEmbedStaticProvider *prov_opt,
    const char *served_model_id,
    TriPiEmbedRole served_role,
    bool require_model_field,
    const char *body,
    size_t body_len,
    int *out_http_status,
    TriPiJsonBuf *out_jb
) {
    if (!out_http_status || !out_jb) return TRIPI_EMBED_ERR_INVALID_ARG;
    *out_http_status = 500;
    char emsg[256] = {0};

    TriPiJson *j = embed_parse_strict_json(body, body_len, emsg, sizeof(emsg));
    if (!j || j->type != TRIPI_JSON_OBJECT) {
        tripi_json_free(j);
        *out_http_status = 400;
        format_openai_err_json(out_jb, "invalid_json", emsg[0] ? emsg : "invalid JSON request body");
        return TRIPI_EMBED_ERR_INVALID_ARG;
    }

    const TriPiJson *jm = tripi_json_get(j, "model");
    const char *req_model = NULL;
    if (jm) {
        if (jm->type != TRIPI_JSON_STRING || !jm->v.str.s || jm->v.str.len == 0u) {
            tripi_json_free(j);
            *out_http_status = 400;
            format_openai_err_json(out_jb, "invalid_model", "'model' must be a non-empty string");
            return TRIPI_EMBED_ERR_INVALID_ARG;
        }
        req_model = jm->v.str.s;
    } else if (require_model_field) {
        tripi_json_free(j);
        *out_http_status = 400;
        format_openai_err_json(out_jb, "missing_model", "missing required 'model' field");
        return TRIPI_EMBED_ERR_INVALID_ARG;
    }

    const char *eff_served = (served_model_id && served_model_id[0])
                           ? served_model_id
                           : (prov_opt ? prov_opt->model_id : "");
    TriPiEmbedStatus role_st = tripi_embed_check_model_role(
        req_model, eff_served, served_role, false, emsg, sizeof(emsg));
    if (role_st != TRIPI_EMBED_OK) {
        tripi_json_free(j);
        *out_http_status = tripi_embed_status_http(role_st);
        format_openai_err_json(out_jb, tripi_embed_status_name(role_st), emsg);
        return role_st;
    }
    if (!prov_opt) {
        tripi_json_free(j);
        *out_http_status = 400;
        format_openai_err_json(out_jb, "embeddings_unsupported", "this model does not support embeddings");
        return TRIPI_EMBED_ERR_UNSUPPORTED_MODEL;
    }

    TriPiEmbedRequest ereq;
    tripi_embed_request_init(&ereq);
    ereq.model         = req_model;
    ereq.required_role = served_role;

    const TriPiJson *jfmt = tripi_json_get(j, "encoding_format");
    if (jfmt && jfmt->type != TRIPI_JSON_NULL) {
        if (jfmt->type != TRIPI_JSON_STRING || !jfmt->v.str.s) {
            tripi_json_free(j);
            *out_http_status = 400;
            format_openai_err_json(out_jb, "invalid_encoding_format", "'encoding_format' must be 'float' or 'base64'");
            return TRIPI_EMBED_ERR_INVALID_ARG;
        }
        if (strcmp(jfmt->v.str.s, "float") == 0) {
            ereq.encoding_format = TRIPI_EMBED_FORMAT_FLOAT;
        } else if (strcmp(jfmt->v.str.s, "base64") == 0) {
            ereq.encoding_format = TRIPI_EMBED_FORMAT_BASE64;
        } else {
            tripi_json_free(j);
            *out_http_status = 400;
            format_openai_err_json(out_jb, "invalid_encoding_format", "'encoding_format' must be 'float' or 'base64'");
            return TRIPI_EMBED_ERR_INVALID_ARG;
        }
    }

    const TriPiJson *jdim = tripi_json_get(j, "dimensions");
    if (jdim && jdim->type != TRIPI_JSON_NULL) {
        int64_t dv = 0;
        if (!tripi_json_as_i64_exact(jdim, &dv) || dv <= 0 || dv > INT32_MAX) {
            tripi_json_free(j);
            *out_http_status = 400;
            format_openai_err_json(out_jb, "unsupported_dimensions", "'dimensions' must be a positive integer");
            return TRIPI_EMBED_ERR_DIM_UNSUPPORTED;
        }
        ereq.dimensions = (int32_t)dv;
    }

    const TriPiJson *jtr = tripi_json_get(j, "truncate");
    if (jtr && jtr->type != TRIPI_JSON_NULL) {
        if (jtr->type != TRIPI_JSON_BOOL) {
            tripi_json_free(j);
            *out_http_status = 400;
            format_openai_err_json(out_jb, "invalid_truncate", "'truncate' must be a boolean");
            return TRIPI_EMBED_ERR_INVALID_ARG;
        }
        ereq.truncation = jtr->v.b ? TRIPI_EMBED_TRUNC_FIRST_N : TRIPI_EMBED_TRUNC_REJECT;
    }

    const TriPiJson *jin = tripi_json_get(j, "input");
    if (!jin && !require_model_field) {
        /* /embedding llama-server alias also accepts "content" */
        jin = tripi_json_get(j, "content");
    }
    ParsedEmbedInputs parsed;
    TriPiEmbedStatus pst = parse_json_inputs(jin, true, &parsed, emsg, sizeof(emsg));
    if (pst != TRIPI_EMBED_OK) {
        tripi_json_free(j);
        *out_http_status = tripi_embed_status_http(pst);
        format_openai_err_json(out_jb, tripi_embed_status_name(pst), emsg);
        return pst;
    }
    ereq.inputs   = parsed.inputs;
    ereq.n_inputs = parsed.n_inputs;

    TriPiEmbedResponse resp;
    TriPiEmbedStatus est = tripi_embed_static_encode(prov_opt, &ereq, &resp, emsg, sizeof(emsg));
    parsed_inputs_free(&parsed);
    tripi_json_free(j);

    if (est != TRIPI_EMBED_OK) {
        *out_http_status = tripi_embed_status_http(est);
        format_openai_err_json(out_jb, tripi_embed_status_name(est), emsg);
        return est;
    }

    if (tripi_embed_format_openai_response(&resp, out_jb) != 0) {
        tripi_embed_response_free(&resp);
        *out_http_status = 500;
        format_openai_err_json(out_jb, "serialization_failed", "failed to serialize embedding response");
        return TRIPI_EMBED_ERR_OOM;
    }
    tripi_embed_response_free(&resp);
    *out_http_status = 200;
    return TRIPI_EMBED_OK;
}

TriPiEmbedStatus tripi_embed_handle_ollama_json(
    const TriPiEmbedStaticProvider *prov_opt,
    const char *served_model_id,
    TriPiEmbedRole served_role,
    bool legacy_single,
    int64_t load_duration_ns,
    const char *body,
    size_t body_len,
    int *out_http_status,
    TriPiJsonBuf *out_jb
) {
    if (!out_http_status || !out_jb) return TRIPI_EMBED_ERR_INVALID_ARG;
    *out_http_status = 500;
    int64_t t0 = mono_ns();
    char emsg[256] = {0};

    TriPiJson *j = embed_parse_strict_json(body, body_len, emsg, sizeof(emsg));
    if (!j || j->type != TRIPI_JSON_OBJECT) {
        tripi_json_free(j);
        *out_http_status = 400;
        format_ollama_err_json(out_jb, emsg[0] ? emsg : "invalid JSON request body");
        return TRIPI_EMBED_ERR_INVALID_ARG;
    }

    const TriPiJson *jm = tripi_json_get(j, "model");
    if (!jm || jm->type != TRIPI_JSON_STRING || !jm->v.str.s || jm->v.str.len == 0u) {
        tripi_json_free(j);
        *out_http_status = 400;
        format_ollama_err_json(out_jb, "'model' must be a non-empty string");
        return TRIPI_EMBED_ERR_INVALID_ARG;
    }
    const char *req_model = jm->v.str.s;
    const char *eff_served = (served_model_id && served_model_id[0])
                           ? served_model_id
                           : (prov_opt ? prov_opt->model_id : "");
    TriPiEmbedStatus role_st = tripi_embed_check_model_role(
        req_model, eff_served, served_role, true, emsg, sizeof(emsg));
    if (role_st != TRIPI_EMBED_OK) {
        tripi_json_free(j);
        *out_http_status = tripi_embed_status_http(role_st);
        format_ollama_err_json(out_jb, emsg);
        return role_st;
    }
    if (!prov_opt) {
        tripi_json_free(j);
        *out_http_status = 400;
        format_ollama_err_json(out_jb, "this model does not support embeddings");
        return TRIPI_EMBED_ERR_UNSUPPORTED_MODEL;
    }

    TriPiEmbedRequest ereq;
    tripi_embed_request_init(&ereq);
    ereq.model         = NULL; /* already validated via ollama_model_matches */
    ereq.required_role = served_role;

    const TriPiJson *jtr = tripi_json_get(j, "truncate");
    if (jtr && jtr->type != TRIPI_JSON_NULL) {
        if (jtr->type != TRIPI_JSON_BOOL) {
            tripi_json_free(j);
            *out_http_status = 400;
            format_ollama_err_json(out_jb, "'truncate' must be a boolean");
            return TRIPI_EMBED_ERR_INVALID_ARG;
        }
        ereq.truncation = jtr->v.b ? TRIPI_EMBED_TRUNC_FIRST_N : TRIPI_EMBED_TRUNC_REJECT;
    }

    const TriPiJson *jdim = tripi_json_get(j, "dimensions");
    if (jdim && jdim->type != TRIPI_JSON_NULL) {
        int64_t dv = 0;
        if (!tripi_json_as_i64_exact(jdim, &dv) || dv <= 0 || dv > INT32_MAX) {
            tripi_json_free(j);
            *out_http_status = 400;
            format_ollama_err_json(out_jb, "'dimensions' must be a positive integer");
            return TRIPI_EMBED_ERR_DIM_UNSUPPORTED;
        }
        ereq.dimensions = (int32_t)dv;
    }

    ParsedEmbedInputs parsed;
    TriPiEmbedStatus pst;
    if (legacy_single) {
        const TriPiJson *jp = tripi_json_get(j, "prompt");
        if (!jp || jp->type != TRIPI_JSON_STRING) {
            tripi_json_free(j);
            *out_http_status = 400;
            format_ollama_err_json(out_jb, "missing 'prompt' string");
            return TRIPI_EMBED_ERR_INVALID_ARG;
        }
        pst = parse_json_inputs(jp, false, &parsed, emsg, sizeof(emsg));
    } else {
        const TriPiJson *jin = tripi_json_get(j, "input");
        pst = parse_json_inputs(jin, true, &parsed, emsg, sizeof(emsg));
    }
    if (pst != TRIPI_EMBED_OK) {
        tripi_json_free(j);
        *out_http_status = tripi_embed_status_http(pst);
        format_ollama_err_json(out_jb, emsg);
        return pst;
    }
    ereq.inputs   = parsed.inputs;
    ereq.n_inputs = parsed.n_inputs;

    TriPiEmbedResponse resp;
    TriPiEmbedStatus est = tripi_embed_static_encode(prov_opt, &ereq, &resp, emsg, sizeof(emsg));
    parsed_inputs_free(&parsed);

    if (est != TRIPI_EMBED_OK) {
        tripi_json_free(j);
        *out_http_status = tripi_embed_status_http(est);
        format_ollama_err_json(out_jb, emsg);
        return est;
    }

    if (req_model && req_model[0]) {
        snprintf(resp.model, sizeof(resp.model), "%s", req_model);
    }
    tripi_json_free(j);

    int64_t total_ns = mono_ns() - t0;
    if (tripi_embed_format_ollama_response(&resp, legacy_single, total_ns, load_duration_ns, out_jb) != 0) {
        tripi_embed_response_free(&resp);
        *out_http_status = 500;
        format_ollama_err_json(out_jb, "failed to serialize embedding response");
        return TRIPI_EMBED_ERR_OOM;
    }
    tripi_embed_response_free(&resp);
    *out_http_status = 200;
    return TRIPI_EMBED_OK;
}
