/*
 * tripi_bert_enc.c - Real Bidirectional BERT / RoBERTa / XLM-R Encoder (V7).
 */
#define _GNU_SOURCE

#include "tripi_bert_enc.h"

#include <ctype.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

/* Weak linkage for TriPiExecutor so tripi_bert_enc.o links cleanly into BOTH
 * tripi-server (linking libtripi_runtime_int.so with full parallel work-stealing)
 * AND standalone host unit tests that omit csrc/tripi_executor.c. */
#if defined(__GNUC__)
extern __typeof__(tripi_executor_config_default)     tripi_executor_config_default     __attribute__((weak));
extern __typeof__(tripi_executor_create)             tripi_executor_create             __attribute__((weak));
extern __typeof__(tripi_executor_destroy)            tripi_executor_destroy            __attribute__((weak));
extern __typeof__(tripi_executor_dispatch)           tripi_executor_dispatch           __attribute__((weak));
extern __typeof__(tripi_executor_split_range)        tripi_executor_split_range        __attribute__((weak));
extern __typeof__(tripi_executor_get_active_threads) tripi_executor_get_active_threads __attribute__((weak));
#endif

static inline bool bert_executor_linked(void) {
    return (tripi_executor_config_default != NULL &&
            tripi_executor_create != NULL &&
            tripi_executor_destroy != NULL &&
            tripi_executor_dispatch != NULL &&
            tripi_executor_split_range != NULL &&
            tripi_executor_get_active_threads != NULL);
}

#ifndef M_SQRT1_2
#define M_SQRT1_2 0.70710678118654752440
#endif

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* ============================================================================
 * Internal Helpers (Errors, IEEE-754 F16/Q8_0 Conversions, GGUF KV Access)
 * ============================================================================ */
static void set_err(char *buf, size_t cap, const char *fmt, ...) {
    if (!buf || cap == 0u) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, cap, fmt, ap);
    va_end(ap);
}

static inline float bert_fp16_to_f32(uint16_t h) {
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

static inline uint16_t bert_f32_to_fp16(float x) {
    uint32_t bits = 0u;
    memcpy(&bits, &x, sizeof(bits));
    uint16_t sign = (uint16_t)((bits >> 16) & 0x8000u);
    uint32_t exp  = (bits >> 23) & 0xFFu;
    uint32_t mant = bits & 0x007FFFFFu;

    if (exp == 255u) {
        if (mant != 0u) return (uint16_t)(sign | 0x7E00u); /* qNaN */
        return (uint16_t)(sign | 0x7C00u);                 /* Inf */
    }
    int32_t new_exp = (int32_t)exp - 127 + 15;
    if (new_exp >= 31) {
        return (uint16_t)(sign | 0x7C00u);
    }
    if (new_exp <= 0) {
        if (new_exp < -10) return sign;
        uint32_t m = mant | 0x00800000u;
        int shift = 14 - new_exp;
        uint32_t rounded = (m + (1u << (shift - 1))) >> shift;
        return (uint16_t)(sign | (uint16_t)rounded);
    }
    /* Round to nearest even */
    uint32_t half_m = mant >> 13;
    uint32_t rem    = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (half_m & 1u))) {
        half_m++;
        if (half_m == 0x0400u) {
            half_m = 0u;
            new_exp++;
            if (new_exp >= 31) return (uint16_t)(sign | 0x7C00u);
        }
    }
    return (uint16_t)(sign | ((uint16_t)new_exp << 10) | (uint16_t)half_m);
}

static inline float bert_bf16_to_f32(uint16_t b) {
    uint32_t bits = ((uint32_t)b) << 16;
    float f = 0.0f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

static const TriPiGgufKv *bert_kv_arch(const TriPiGguf *g, const char *arch, const char *suf) {
    if (!g || !arch || !arch[0] || !suf) return NULL;
    char key[192];
    int n = snprintf(key, sizeof(key), "%s.%s", arch, suf);
    if (n <= 0 || (size_t)n >= sizeof(key)) return NULL;
    return tripi_gguf_find_kv(g, key);
}

static int64_t bert_kv_i64(const TriPiGgufKv *kv, int64_t def) {
    if (!kv) return def;
    switch (kv->vtype) {
        case TRIPI_GGUF_TYPE_UINT8:
        case TRIPI_GGUF_TYPE_UINT16:
        case TRIPI_GGUF_TYPE_UINT32:
        case TRIPI_GGUF_TYPE_UINT64: return (int64_t)kv->v.u64;
        case TRIPI_GGUF_TYPE_INT8:
        case TRIPI_GGUF_TYPE_INT16:
        case TRIPI_GGUF_TYPE_INT32:
        case TRIPI_GGUF_TYPE_INT64:  return kv->v.i64;
        default:                     return def;
    }
}

static double bert_kv_f64(const TriPiGgufKv *kv, double def) {
    if (!kv) return def;
    switch (kv->vtype) {
        case TRIPI_GGUF_TYPE_FLOAT32:
        case TRIPI_GGUF_TYPE_FLOAT64: return kv->v.f64;
        default:                      return def;
    }
}

static bool bert_ascii_ieq(const char *a, const char *b) {
    if (!a || !b) return false;
    while (*a && *b) {
        if (tolower((unsigned char)*a) != tolower((unsigned char)*b)) return false;
        a++;
        b++;
    }
    return (*a == '\0' && *b == '\0');
}

/* Inspect GGUF tokenizer.ggml.model (when present) and tokenizer.ggml.merges so
 * unsupported byte-level BPE ("gpt2"/"bpe") RoBERTa models are rejected cleanly
 * at open time instead of silently tokenizing with SentencePiece Unigram. */
static TriPiBertStatus bert_resolve_gguf_tok_kind(
    const TriPiGguf *g,
    TriPiBertTokKind default_kind,
    const char *arch_s,
    TriPiBertTokKind *out_kind,
    char *err_buf,
    size_t err_cap
) {
    if (!g || !out_kind) {
        set_err(err_buf, err_cap, "NULL GGUF or output tok_kind");
        return TRIPI_BERT_ERR_INVALID_ARG;
    }
    TriPiBertTokKind resolved = default_kind;
    const TriPiGgufKv *kv_m = tripi_gguf_find_kv(g, "tokenizer.ggml.model");
    if (kv_m) {
        if (kv_m->vtype != TRIPI_GGUF_TYPE_STRING ||
            !kv_m->v.str.data || !kv_m->v.str.data[0]) {
            set_err(err_buf, err_cap,
                    "invalid non-string or empty tokenizer.ggml.model for arch '%s'",
                    arch_s ? arch_s : "");
            return TRIPI_BERT_ERR_UNSUPPORTED;
        }
        const char *tm = kv_m->v.str.data;
        if (bert_ascii_ieq(tm, "gpt2") || bert_ascii_ieq(tm, "bpe")) {
            set_err(err_buf, err_cap,
                    "unsupported GGUF tokenizer.ggml.model '%s' for arch '%s' "
                    "(byte-level BPE is not supported; supported: WordPiece and Unigram/SPM)",
                    tm, arch_s ? arch_s : "");
            return TRIPI_BERT_ERR_UNSUPPORTED;
        } else if (bert_ascii_ieq(tm, "bert") || bert_ascii_ieq(tm, "wordpiece") ||
                   bert_ascii_ieq(tm, "wpm")) {
            resolved = TRIPI_BERT_TOK_WORDPIECE;
        } else if (bert_ascii_ieq(tm, "spm") || bert_ascii_ieq(tm, "unigram") ||
                   bert_ascii_ieq(tm, "sentencepiece") || bert_ascii_ieq(tm, "t5") ||
                   bert_ascii_ieq(tm, "llama")) {
            resolved = TRIPI_BERT_TOK_UNIGRAM;
        } else {
            set_err(err_buf, err_cap,
                    "unsupported GGUF tokenizer.ggml.model '%s' for arch '%s' "
                    "(supported: bert/wordpiece, spm/t5/unigram)",
                    tm, arch_s ? arch_s : "");
            return TRIPI_BERT_ERR_UNSUPPORTED;
        }
    }
    const TriPiGgufKv *kv_merges = tripi_gguf_find_kv(g, "tokenizer.ggml.merges");
    if (kv_merges && kv_merges->vtype == TRIPI_GGUF_TYPE_ARRAY &&
        kv_merges->v.arr.count > 0u) {
        set_err(err_buf, err_cap,
                "unsupported BPE tokenizer.ggml.merges (%llu merges) for arch '%s' "
                "(byte-level BPE is not supported; supported: WordPiece and Unigram/SPM)",
                (unsigned long long)kv_merges->v.arr.count, arch_s ? arch_s : "");
        return TRIPI_BERT_ERR_UNSUPPORTED;
    }
    *out_kind = resolved;
    return TRIPI_BERT_OK;
}

static bool bert_kv_bool(const TriPiGgufKv *kv, bool def) {
    if (!kv) return def;
    switch (kv->vtype) {
        case TRIPI_GGUF_TYPE_BOOL:   return kv->v.b;
        case TRIPI_GGUF_TYPE_UINT8:
        case TRIPI_GGUF_TYPE_UINT16:
        case TRIPI_GGUF_TYPE_UINT32:
        case TRIPI_GGUF_TYPE_UINT64: return kv->v.u64 != 0u;
        case TRIPI_GGUF_TYPE_INT8:
        case TRIPI_GGUF_TYPE_INT16:
        case TRIPI_GGUF_TYPE_INT32:
        case TRIPI_GGUF_TYPE_INT64:  return kv->v.i64 != 0;
        default:                     return def;
    }
}

/* ============================================================================
 * Public Name, Geometry, Packer, Config & Capability Helpers
 * ============================================================================ */
const char *tripi_bert_arch_name(TriPiBertArch arch) {
    switch (arch) {
        case TRIPI_BERT_ARCH_BERT:        return "bert";
        case TRIPI_BERT_ARCH_ROBERTA:     return "roberta";
        case TRIPI_BERT_ARCH_XLM_ROBERTA: return "xlm-roberta";
        case TRIPI_BERT_ARCH_UNKNOWN:
        default:                          return "unknown";
    }
}

const char *tripi_bert_dtype_name(TriPiBertWeightDtype dt) {
    switch (dt) {
        case TRIPI_BERT_DTYPE_F32:  return "cpu_fp32";
        case TRIPI_BERT_DTYPE_F16:  return "cpu_f16";
        case TRIPI_BERT_DTYPE_Q8_0: return "cpu_q8_0";
        default:                    return "unsupported";
    }
}

const char *tripi_bert_pooling_name(TriPiBertPooling pool) {
    switch (pool) {
        case TRIPI_BERT_POOL_CLS:  return "cls";
        case TRIPI_BERT_POOL_MEAN: return "mean";
        case TRIPI_BERT_POOL_MAX:  return "max";
        default:                   return "unknown";
    }
}

const char *tripi_bert_status_name(TriPiBertStatus st) {
    switch (st) {
        case TRIPI_BERT_OK:                  return "ok";
        case TRIPI_BERT_ERR_INVALID_ARG:     return "invalid_arg";
        case TRIPI_BERT_ERR_INVALID_CONFIG:  return "invalid_config";
        case TRIPI_BERT_ERR_UNSUPPORTED:     return "unsupported";
        case TRIPI_BERT_ERR_BAD_WEIGHTS:     return "bad_weights";
        case TRIPI_BERT_ERR_BAD_TOKEN_ID:    return "bad_token_id";
        case TRIPI_BERT_ERR_SEQ_TOO_LONG:    return "seq_too_long";
        case TRIPI_BERT_ERR_EMPTY_MASK:      return "empty_attention_mask";
        case TRIPI_BERT_ERR_DEGENERATE_NORM: return "degenerate_norm";
        case TRIPI_BERT_ERR_OOM:             return "out_of_memory";
        default:                             return "error";
    }
}

size_t tripi_bert_matrix_nbytes(int32_t rows, int32_t cols, TriPiBertWeightDtype dtype) {
    if (rows <= 0 || cols <= 0) return 0u;
    size_t row_bytes = 0u;
    switch (dtype) {
        case TRIPI_BERT_DTYPE_F32:
            if ((size_t)cols > SIZE_MAX / 4u) return 0u;
            row_bytes = (size_t)cols * 4u;
            break;
        case TRIPI_BERT_DTYPE_F16:
            if ((size_t)cols > SIZE_MAX / 2u) return 0u;
            row_bytes = (size_t)cols * 2u;
            break;
        case TRIPI_BERT_DTYPE_Q8_0:
            if ((cols % 32) != 0) return 0u;
            if ((size_t)(cols / 32) > SIZE_MAX / 34u) return 0u;
            row_bytes = (size_t)(cols / 32) * 34u;
            break;
        default:
            return 0u;
    }
    if ((size_t)rows > SIZE_MAX / row_bytes) return 0u;
    return (size_t)rows * row_bytes;
}

int tripi_bert_pack_f16_matrix(const float *src, int32_t rows, int32_t cols, uint16_t *dst) {
    if (!src || !dst || rows <= 0 || cols <= 0) return -1;
    size_t n = (size_t)rows * (size_t)cols;
    for (size_t i = 0; i < n; i++) {
        dst[i] = bert_f32_to_fp16(src[i]);
    }
    return 0;
}

int tripi_bert_pack_q8_0_matrix(const float *src, int32_t rows, int32_t cols, uint8_t *dst) {
    if (!src || !dst || rows <= 0 || cols <= 0 || (cols % 32) != 0) return -1;
    int32_t nb = cols / 32;
    size_t row_bytes = (size_t)nb * 34u;
    for (int32_t r = 0; r < rows; r++) {
        const float *sr = src + (size_t)r * (size_t)cols;
        uint8_t *dr = dst + (size_t)r * row_bytes;
        for (int32_t b = 0; b < nb; b++) {
            const float *x = sr + (size_t)b * 32u;
            float amax = 0.0f;
            for (int i = 0; i < 32; i++) {
                float a = fabsf(x[i]);
                if (a > amax) amax = a;
            }
            float d  = amax / 127.0f;
            float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
            uint16_t dh = bert_f32_to_fp16(d);
            uint8_t *blk = dr + (size_t)b * 34u;
            memcpy(blk, &dh, 2u);
            int8_t *qs = (int8_t *)(blk + 2u);
            for (int i = 0; i < 32; i++) {
                long q = lrintf(x[i] * id);
                if (q > 127)  q = 127;
                if (q < -127) q = -127;
                qs[i] = (int8_t)q;
            }
        }
    }
    return 0;
}

void tripi_bert_config_init(TriPiBertConfig *cfg, TriPiBertArch arch) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->arch             = arch;
    cfg->gelu_mode        = TRIPI_BERT_GELU_EXACT;
    cfg->weight_dtype     = TRIPI_BERT_DTYPE_F32;
    cfg->is_bidirectional = true;
    cfg->layer_norm_eps   = 1e-12f;
    cfg->n_threads        = 1;

    if (arch == TRIPI_BERT_ARCH_XLM_ROBERTA || arch == TRIPI_BERT_ARCH_ROBERTA) {
        cfg->tok_kind        = TRIPI_BERT_TOK_UNIGRAM;
        cfg->default_pooling = TRIPI_BERT_POOL_CLS;
        cfg->cls_id          = 0; /* <s> */
        cfg->pad_id          = 1; /* <pad> */
        cfg->sep_id          = 2; /* </s> */
        cfg->unk_id          = 3; /* <unk> */
        cfg->pos_offset      = 2; /* pad_id + 1 */
        cfg->type_vocab_size = 1;
        cfg->lowercase       = false;
        cfg->layer_norm_eps  = 1e-5f;
    } else {
        cfg->tok_kind        = TRIPI_BERT_TOK_WORDPIECE;
        cfg->default_pooling = TRIPI_BERT_POOL_MEAN;
        cfg->pad_id          = 0;   /* [PAD] */
        cfg->unk_id          = 100; /* [UNK] */
        cfg->cls_id          = 101; /* [CLS] */
        cfg->sep_id          = 102; /* [SEP] */
        cfg->pos_offset      = 0;
        cfg->type_vocab_size = 2;
        cfg->lowercase       = true;
    }
}

TriPiBertStatus tripi_bert_validate_config(const TriPiBertConfig *cfg, char *err_buf, size_t err_cap) {
    if (!cfg) {
        set_err(err_buf, err_cap, "NULL TriPiBertConfig");
        return TRIPI_BERT_ERR_INVALID_ARG;
    }
    if (cfg->arch != TRIPI_BERT_ARCH_BERT &&
        cfg->arch != TRIPI_BERT_ARCH_ROBERTA &&
        cfg->arch != TRIPI_BERT_ARCH_XLM_ROBERTA) {
        set_err(err_buf, err_cap, "unsupported bidirectional encoder arch=%d", (int)cfg->arch);
        return TRIPI_BERT_ERR_INVALID_CONFIG;
    }
    if (!cfg->is_bidirectional) {
        set_err(err_buf, err_cap,
                "bidirectional encoder rejects causal configuration (is_bidirectional must be true)");
        return TRIPI_BERT_ERR_INVALID_CONFIG;
    }
    if (cfg->n_layers <= 0 || cfg->n_layers > TRIPI_BERT_MAX_LAYERS) {
        set_err(err_buf, err_cap, "invalid n_layers=%d (must be in [1, %d])",
                cfg->n_layers, TRIPI_BERT_MAX_LAYERS);
        return TRIPI_BERT_ERR_INVALID_CONFIG;
    }
    if (cfg->hidden_dim < 4 || cfg->hidden_dim > 8192 ||
        cfg->n_heads <= 0 || cfg->n_heads > 128 ||
        (cfg->hidden_dim % cfg->n_heads) != 0) {
        set_err(err_buf, err_cap, "invalid hidden_dim=%d / n_heads=%d",
                cfg->hidden_dim, cfg->n_heads);
        return TRIPI_BERT_ERR_INVALID_CONFIG;
    }
    if (cfg->ffn_dim < 4 || cfg->ffn_dim > 32768) {
        set_err(err_buf, err_cap, "invalid ffn_dim=%d", cfg->ffn_dim);
        return TRIPI_BERT_ERR_INVALID_CONFIG;
    }
    if (cfg->vocab_size < 4 || cfg->vocab_size > 512000) {
        set_err(err_buf, err_cap, "invalid vocab_size=%d", cfg->vocab_size);
        return TRIPI_BERT_ERR_INVALID_CONFIG;
    }
    if (cfg->max_position_embeddings < 4 || cfg->max_position_embeddings > TRIPI_BERT_MAX_SEQ) {
        set_err(err_buf, err_cap, "invalid max_position_embeddings=%d",
                cfg->max_position_embeddings);
        return TRIPI_BERT_ERR_INVALID_CONFIG;
    }
    if (cfg->type_vocab_size < 1 || cfg->type_vocab_size > 16) {
        set_err(err_buf, err_cap, "invalid type_vocab_size=%d", cfg->type_vocab_size);
        return TRIPI_BERT_ERR_INVALID_CONFIG;
    }
    if (cfg->pos_offset < 0 || cfg->pos_offset >= cfg->max_position_embeddings - 2) {
        set_err(err_buf, err_cap, "invalid pos_offset=%d for max_pos=%d",
                cfg->pos_offset, cfg->max_position_embeddings);
        return TRIPI_BERT_ERR_INVALID_CONFIG;
    }
    if (cfg->cls_id < 0 || cfg->cls_id >= cfg->vocab_size ||
        cfg->sep_id < 0 || cfg->sep_id >= cfg->vocab_size ||
        cfg->pad_id < 0 || cfg->pad_id >= cfg->vocab_size ||
        cfg->unk_id < 0 || cfg->unk_id >= cfg->vocab_size) {
        set_err(err_buf, err_cap, "special token IDs out of vocab range [0, %d)", cfg->vocab_size);
        return TRIPI_BERT_ERR_INVALID_CONFIG;
    }
    if (cfg->tok_kind != TRIPI_BERT_TOK_WORDPIECE &&
        cfg->tok_kind != TRIPI_BERT_TOK_UNIGRAM) {
        set_err(err_buf, err_cap, "unsupported tok_kind=%d", (int)cfg->tok_kind);
        return TRIPI_BERT_ERR_UNSUPPORTED;
    }
    if (!isfinite(cfg->layer_norm_eps) || cfg->layer_norm_eps <= 0.0f || cfg->layer_norm_eps >= 1.0f) {
        set_err(err_buf, err_cap, "invalid layer_norm_eps=%.3e", (double)cfg->layer_norm_eps);
        return TRIPI_BERT_ERR_INVALID_CONFIG;
    }
    if (cfg->gelu_mode != TRIPI_BERT_GELU_EXACT && cfg->gelu_mode != TRIPI_BERT_GELU_TANH) {
        set_err(err_buf, err_cap, "invalid gelu_mode=%d", (int)cfg->gelu_mode);
        return TRIPI_BERT_ERR_INVALID_CONFIG;
    }
    if (cfg->default_pooling != TRIPI_BERT_POOL_CLS &&
        cfg->default_pooling != TRIPI_BERT_POOL_MEAN &&
        cfg->default_pooling != TRIPI_BERT_POOL_MAX) {
        set_err(err_buf, err_cap, "invalid default_pooling=%d", (int)cfg->default_pooling);
        return TRIPI_BERT_ERR_INVALID_CONFIG;
    }
    if (cfg->weight_dtype != TRIPI_BERT_DTYPE_F32 &&
        cfg->weight_dtype != TRIPI_BERT_DTYPE_F16 &&
        cfg->weight_dtype != TRIPI_BERT_DTYPE_Q8_0) {
        set_err(err_buf, err_cap, "unsupported weight_dtype=%d", (int)cfg->weight_dtype);
        return TRIPI_BERT_ERR_UNSUPPORTED;
    }
    if (cfg->weight_dtype == TRIPI_BERT_DTYPE_Q8_0 &&
        ((cfg->hidden_dim % 32) != 0 || (cfg->ffn_dim % 32) != 0)) {
        set_err(err_buf, err_cap, "Q8_0 requires hidden_dim (%d) and ffn_dim (%d) multiples of 32",
                cfg->hidden_dim, cfg->ffn_dim);
        return TRIPI_BERT_ERR_INVALID_CONFIG;
    }
    if (cfg->n_threads < 0 || cfg->n_threads > 64) {
        set_err(err_buf, err_cap, "invalid n_threads=%d (must be in [0, 64])", cfg->n_threads);
        return TRIPI_BERT_ERR_INVALID_CONFIG;
    }
    return TRIPI_BERT_OK;
}

void tripi_bert_query_caps(const TriPiBertConfig *cfg_opt, TriPiBertCaps *out_caps) {
    if (!out_caps) return;
    memset(out_caps, 0, sizeof(*out_caps));
    /* Report ONLY genuinely demonstrated CPU execution modes. */
    out_caps->cpu_fp32           = true;
    out_caps->cpu_f16            = true;
    out_caps->cpu_q8_0           = true;
#if defined(__aarch64__) && defined(__ARM_NEON)
    out_caps->neon_simd          = true;
#else
    out_caps->neon_simd          = false;
#endif
    out_caps->npu_verified       = false;
    out_caps->npu_enabled        = false;
    out_caps->gpu_verified       = false;
    out_caps->is_bidirectional   = true;
    out_caps->supports_wordpiece = true;
    out_caps->supports_unigram   = true;
    out_caps->supports_cls_pool  = true;
    out_caps->supports_mean_pool = true;
    out_caps->supports_max_pool  = true;
    snprintf(out_caps->active_mode, sizeof(out_caps->active_mode), "%s",
             cfg_opt ? tripi_bert_dtype_name(cfg_opt->weight_dtype) : "cpu_fp32");
    snprintf(out_caps->npu_status_note, sizeof(out_caps->npu_status_note),
             "npu unverified/off pending post-CPU-parity CIX P1 qualification; "
             "historical ~667 tok/s in docs/SKY1_ACPI_TEST_REPORT.md must be re-measured locally");
}

static bool bert_arch_match(const TriPiArchProbe *p) {
    if (!p || !p->arch || p->expert_count > 0) return false;
    return (strcmp(p->arch, "bert") == 0 ||
            strcmp(p->arch, "roberta") == 0 ||
            strcmp(p->arch, "xlm-roberta") == 0);
}

TriPiArchDescriptor tripi_bert_arch_descriptor(void) {
    TriPiArchDescriptor d;
    memset(&d, 0, sizeof(d));
    d.name              = "bert_encoder";
    d.family            = 107; /* V7 dedicated bidirectional encoder family */
    d.caps              = TRIPI_CAP_PREFILL | TRIPI_CAP_PREFILL_ALL_H | TRIPI_CAP_STANDALONE;
    d.supported_kv_mask = TRIPI_KV_FMT_NONE; /* Encoders have no autoregressive KV cache */
    d.default_kv_type   = 0;
    d.drafter_caps      = TRIPI_DRAFT_CAP_NONE;
    d.max_batch         = 1;
    d.max_slots         = 1;
    d.match             = bert_arch_match;
    return d;
}

/* ============================================================================
 * WordPiece & Unigram Vocabulary / Token Preparation
 * ============================================================================ */
struct TriPiBertVocab {
    TriPiBertTokKind kind;
    int32_t          vocab_size;
    int32_t          unk_id;
    bool             lowercase;
    char           **tokens;
    size_t          *tok_lens;
    float           *scores;      /* [vocab_size] */
    int32_t         *hash_table;  /* open-addressed: stores (id + 1), 0 = empty */
    uint32_t         hash_mask;
    size_t           max_tok_len;
};

static uint64_t fnv1a_str(const char *s, size_t n) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < n; i++) {
        h ^= (uint8_t)s[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static uint32_t bert_next_pow2(size_t v) {
    size_t p = 16u;
    while (p < v && p < (1u << 28)) p <<= 1u;
    return (uint32_t)p;
}

static int32_t vocab_lookup(const TriPiBertVocab *v, const char *s, size_t len) {
    if (!v || !s || !v->hash_table) return -1;
    uint32_t slot = (uint32_t)(fnv1a_str(s, len) & (uint64_t)v->hash_mask);
    for (uint32_t step = 0; step <= v->hash_mask; step++) {
        int32_t e = v->hash_table[slot];
        if (e == 0) return -1;
        int32_t id = e - 1;
        if (v->tok_lens[id] == len && memcmp(v->tokens[id], s, len) == 0) {
            return id;
        }
        slot = (slot + 1u) & v->hash_mask;
    }
    return -1;
}

TriPiBertVocab *tripi_bert_vocab_create(
    TriPiBertTokKind kind,
    const char *const *tokens,
    const float *scores_opt,
    int32_t vocab_size,
    int32_t unk_id,
    bool lowercase,
    char *err_buf,
    size_t err_cap
) {
    if (!tokens || vocab_size <= 0 || vocab_size > 512000) {
        set_err(err_buf, err_cap, "invalid vocabulary arguments");
        return NULL;
    }
    if (unk_id < 0 || unk_id >= vocab_size) {
        set_err(err_buf, err_cap, "unk_id=%d out of range [0, %d)", unk_id, vocab_size);
        return NULL;
    }

    TriPiBertVocab *v = (TriPiBertVocab *)calloc(1u, sizeof(TriPiBertVocab));
    if (!v) { set_err(err_buf, err_cap, "OOM allocating vocab"); return NULL; }
    v->kind       = kind;
    v->vocab_size = vocab_size;
    v->unk_id     = unk_id;
    v->lowercase  = lowercase;

    uint32_t hcap = bert_next_pow2((size_t)vocab_size * 2u + 8u);
    v->hash_mask  = hcap - 1u;
    v->tokens     = (char   **)calloc((size_t)vocab_size, sizeof(char *));
    v->tok_lens   = (size_t  *)calloc((size_t)vocab_size, sizeof(size_t));
    v->scores     = (float   *)calloc((size_t)vocab_size, sizeof(float));
    v->hash_table = (int32_t *)calloc((size_t)hcap, sizeof(int32_t));
    if (!v->tokens || !v->tok_lens || !v->scores || !v->hash_table) {
        tripi_bert_vocab_destroy(v);
        set_err(err_buf, err_cap, "OOM allocating vocab tables");
        return NULL;
    }

    for (int32_t i = 0; i < vocab_size; i++) {
        const char *s = tokens[i] ? tokens[i] : "";
        size_t len = strlen(s);
        v->tokens[i] = (char *)malloc(len + 1u);
        if (!v->tokens[i]) {
            tripi_bert_vocab_destroy(v);
            set_err(err_buf, err_cap, "OOM copying vocab token %d", i);
            return NULL;
        }
        memcpy(v->tokens[i], s, len + 1u);
        v->tok_lens[i] = len;
        if (len > v->max_tok_len) v->max_tok_len = len;
        v->scores[i] = scores_opt ? scores_opt[i] : -((float)len + 1.0f);

        uint32_t slot = (uint32_t)(fnv1a_str(s, len) & (uint64_t)v->hash_mask);
        while (v->hash_table[slot] != 0) {
            int32_t existing = v->hash_table[slot] - 1;
            if (v->tok_lens[existing] == len && memcmp(v->tokens[existing], s, len) == 0) break;
            slot = (slot + 1u) & v->hash_mask;
        }
        if (v->hash_table[slot] == 0) v->hash_table[slot] = i + 1;
    }
    return v;
}

TriPiBertVocab *tripi_bert_vocab_from_gguf(
    const TriPiGguf *g,
    TriPiBertTokKind kind,
    bool lowercase,
    char *err_buf,
    size_t err_cap
) {
    if (!g) { set_err(err_buf, err_cap, "NULL GGUF"); return NULL; }
    TriPiBertTokKind resolved_kind = kind;
    if (bert_resolve_gguf_tok_kind(g, kind, tripi_gguf_arch(g),
                                   &resolved_kind, err_buf, err_cap) != TRIPI_BERT_OK) {
        return NULL;
    }
    const TriPiGgufKv *kv_t = tripi_gguf_find_kv(g, "tokenizer.ggml.tokens");
    if (!kv_t || kv_t->vtype != TRIPI_GGUF_TYPE_ARRAY ||
        kv_t->v.arr.elem_type != TRIPI_GGUF_TYPE_STRING ||
        kv_t->v.arr.count < 4u || kv_t->v.arr.count > 512000u) {
        set_err(err_buf, err_cap, "GGUF missing valid tokenizer.ggml.tokens array");
        return NULL;
    }
    int32_t vsz = (int32_t)kv_t->v.arr.count;
    int32_t unk = (int32_t)bert_kv_i64(tripi_gguf_find_kv(g, "tokenizer.ggml.unknown_token_id"),
                                       (resolved_kind == TRIPI_BERT_TOK_UNIGRAM) ? 3 : 0);
    if (unk < 0 || unk >= vsz) unk = 0;

    const char **ptrs = (const char **)calloc((size_t)vsz, sizeof(const char *));
    float *scores = NULL;
    if (!ptrs) { set_err(err_buf, err_cap, "OOM"); return NULL; }
    for (int32_t i = 0; i < vsz; i++) {
        ptrs[i] = kv_t->v.arr.data.strs[i].data ? kv_t->v.arr.data.strs[i].data : "";
    }
    const TriPiGgufKv *kv_s = tripi_gguf_find_kv(g, "tokenizer.ggml.scores");
    if (kv_s && kv_s->vtype == TRIPI_GGUF_TYPE_ARRAY && kv_s->v.arr.count == (uint64_t)vsz &&
        kv_s->v.arr.elem_type == TRIPI_GGUF_TYPE_FLOAT32 && kv_s->v.arr.data.f32) {
        scores = kv_s->v.arr.data.f32;
    }
    TriPiBertVocab *v = tripi_bert_vocab_create(resolved_kind, ptrs, scores, vsz, unk, lowercase, err_buf, err_cap);
    free(ptrs);
    return v;
}

void tripi_bert_vocab_destroy(TriPiBertVocab *v) {
    if (!v) return;
    if (v->tokens) {
        for (int32_t i = 0; i < v->vocab_size; i++) free(v->tokens[i]);
        free(v->tokens);
    }
    free(v->tok_lens);
    free(v->scores);
    free(v->hash_table);
    free(v);
}

static bool is_ascii_punct(unsigned char c) {
    return (c >= 33 && c <= 47) || (c >= 58 && c <= 64) ||
           (c >= 91 && c <= 96) || (c >= 123 && c <= 126);
}

static int push_id(int32_t **arr, int32_t *len, int32_t *cap, int32_t id) {
    if (*len >= *cap) {
        int32_t nc = (*cap > 0) ? (*cap * 2) : 64;
        int32_t *na = (int32_t *)realloc(*arr, (size_t)nc * sizeof(int32_t));
        if (!na) return -1;
        *arr = na;
        *cap = nc;
    }
    (*arr)[(*len)++] = id;
    return 0;
}

static int wordpiece_encode_word(
    const TriPiBertVocab *v,
    const char *word,
    size_t wlen,
    int32_t **out_arr,
    int32_t *out_len,
    int32_t *out_cap
) {
    if (wlen == 0u) return 0;
    int32_t tmp[128];
    int32_t n_tmp = 0;
    size_t start = 0u;
    bool bad = false;

    char *scratch = (char *)malloc(wlen + 4u);
    if (!scratch) return -1;

    while (start < wlen) {
        size_t end = wlen;
        int32_t found = -1;
        while (start < end) {
            size_t sub_len = end - start;
            size_t qlen = 0u;
            if (start > 0u) {
                scratch[0] = '#';
                scratch[1] = '#';
                memcpy(scratch + 2u, word + start, sub_len);
                qlen = sub_len + 2u;
            } else {
                memcpy(scratch, word + start, sub_len);
                qlen = sub_len;
            }
            int32_t id = vocab_lookup(v, scratch, qlen);
            if (id >= 0) { found = id; break; }
            end--;
        }
        if (found < 0 || n_tmp >= 128) {
            bad = true;
            break;
        }
        tmp[n_tmp++] = found;
        start = end;
    }
    free(scratch);

    if (bad) {
        return push_id(out_arr, out_len, out_cap, v->unk_id);
    }
    for (int32_t i = 0; i < n_tmp; i++) {
        if (push_id(out_arr, out_len, out_cap, tmp[i]) != 0) return -1;
    }
    return 0;
}

static int32_t encode_wordpiece(const TriPiBertVocab *v, const char *text, size_t len, int32_t **out_ids) {
    char *norm = (char *)malloc(len + 1u);
    if (!norm) return -1;
    for (size_t i = 0; i < len; i++) {
        unsigned char c = (unsigned char)text[i];
        norm[i] = v->lowercase ? (char)tolower(c) : (char)c;
    }
    norm[len] = '\0';

    int32_t *ids = NULL;
    int32_t n = 0, cap = 0;
    size_t i = 0u;
    while (i < len) {
        unsigned char c = (unsigned char)norm[i];
        if (isspace(c)) { i++; continue; }
        if (is_ascii_punct(c)) {
            if (wordpiece_encode_word(v, norm + i, 1u, &ids, &n, &cap) != 0) {
                free(norm); free(ids); return -1;
            }
            i++;
            continue;
        }
        size_t s = i;
        while (i < len && !isspace((unsigned char)norm[i]) && !is_ascii_punct((unsigned char)norm[i])) {
            i++;
        }
        if (wordpiece_encode_word(v, norm + s, i - s, &ids, &n, &cap) != 0) {
            free(norm); free(ids); return -1;
        }
    }
    free(norm);
    *out_ids = ids;
    return n;
}

/* SentencePiece Unigram Viterbi encoding with U+2581 ('▁') space normalization */
static int32_t encode_unigram(const TriPiBertVocab *v, const char *text, size_t len, int32_t **out_ids) {
    static const char kSpU[3] = { (char)0xE2, (char)0x96, (char)0x81 };
    if (len == 0u) { *out_ids = NULL; return 0; }

    /* Normalize leading space + ASCII whitespace runs to U+2581 */
    size_t cap_norm = len * 3u + 4u;
    char *norm = (char *)malloc(cap_norm);
    if (!norm) return -1;
    size_t nlen = 0u;
    bool prev_space = true; /* SentencePiece adds leading ▁ before first word */
    for (size_t i = 0; i < len; i++) {
        unsigned char c = (unsigned char)text[i];
        if (isspace(c)) {
            prev_space = true;
        } else {
            if (prev_space) {
                memcpy(norm + nlen, kSpU, 3u);
                nlen += 3u;
                prev_space = false;
            }
            norm[nlen++] = (char)c;
        }
    }
    if (nlen == 0u) { free(norm); *out_ids = NULL; return 0; }

    double  *best_score = (double  *)malloc((nlen + 1u) * sizeof(double));
    int32_t *best_prev  = (int32_t *)malloc((nlen + 1u) * sizeof(int32_t));
    int32_t *best_tok   = (int32_t *)malloc((nlen + 1u) * sizeof(int32_t));
    if (!best_score || !best_prev || !best_tok) {
        free(norm); free(best_score); free(best_prev); free(best_tok);
        return -1;
    }
    for (size_t i = 0; i <= nlen; i++) {
        best_score[i] = -1e30;
        best_prev[i]  = -1;
        best_tok[i]   = v->unk_id;
    }
    best_score[0] = 0.0;

    size_t max_piece = (v->max_tok_len > 0u) ? v->max_tok_len : 32u;
    for (size_t i = 0; i < nlen; i++) {
        if (best_score[i] <= -1e29) continue;
        bool matched_any = false;
        size_t lim = (i + max_piece < nlen) ? (i + max_piece) : nlen;
        for (size_t j = i + 1u; j <= lim; j++) {
            int32_t id = vocab_lookup(v, norm + i, j - i);
            if (id >= 0) {
                matched_any = true;
                double cand = best_score[i] + (double)v->scores[id];
                if (cand > best_score[j]) {
                    best_score[j] = cand;
                    best_prev[j]  = (int32_t)i;
                    best_tok[j]   = id;
                }
            }
        }
        if (!matched_any) {
            /* Advance one UTF-8 character as UNK */
            size_t adv = 1u;
            unsigned char c = (unsigned char)norm[i];
            if ((c & 0xE0u) == 0xC0u && i + 2u <= nlen) adv = 2u;
            else if ((c & 0xF0u) == 0xE0u && i + 3u <= nlen) adv = 3u;
            else if ((c & 0xF8u) == 0xF0u && i + 4u <= nlen) adv = 4u;
            size_t j = i + adv;
            double cand = best_score[i] - 100.0;
            if (cand > best_score[j]) {
                best_score[j] = cand;
                best_prev[j]  = (int32_t)i;
                best_tok[j]   = v->unk_id;
            }
        }
    }

    int32_t *rev = NULL;
    int32_t n = 0, cap = 0;
    size_t cur = nlen;
    while (cur > 0u) {
        if (best_prev[cur] < 0) { free(norm); free(best_score); free(best_prev); free(best_tok); free(rev); return -1; }
        if (push_id(&rev, &n, &cap, best_tok[cur]) != 0) {
            free(norm); free(best_score); free(best_prev); free(best_tok); free(rev); return -1;
        }
        cur = (size_t)best_prev[cur];
    }
    for (int32_t l = 0, r = n - 1; l < r; l++, r--) {
        int32_t t = rev[l]; rev[l] = rev[r]; rev[r] = t;
    }

    free(norm);
    free(best_score);
    free(best_prev);
    free(best_tok);
    *out_ids = rev;
    return n;
}

int32_t tripi_bert_vocab_encode(
    const TriPiBertVocab *vocab,
    const char *text,
    size_t text_len,
    int32_t **out_ids
) {
    if (!vocab || !out_ids) return -1;
    *out_ids = NULL;
    if (!text || text_len == 0u) return 0;
    if (vocab->kind == TRIPI_BERT_TOK_UNIGRAM) {
        return encode_unigram(vocab, text, text_len, out_ids);
    }
    return encode_wordpiece(vocab, text, text_len, out_ids);
}

TriPiBertStatus tripi_bert_prepare_tokens(
    const TriPiBertConfig *cfg,
    const int32_t *ids_a,
    int32_t n_a,
    const int32_t *ids_b_opt,
    int32_t n_b,
    int32_t max_seq_len,
    int32_t pad_to_len,
    TriPiBertPreparedSeq *out_seq,
    char *err_buf,
    size_t err_cap
) {
    if (!out_seq) { set_err(err_buf, err_cap, "out_seq is NULL"); return TRIPI_BERT_ERR_INVALID_ARG; }
    memset(out_seq, 0, sizeof(*out_seq));

    TriPiBertStatus cst = tripi_bert_validate_config(cfg, err_buf, err_cap);
    if (cst != TRIPI_BERT_OK) return cst;
    if ((!ids_a && n_a > 0) || n_a < 0 || (!ids_b_opt && n_b > 0) || n_b < 0) {
        set_err(err_buf, err_cap, "invalid input token arrays");
        return TRIPI_BERT_ERR_INVALID_ARG;
    }

    /* Validate all provided content token IDs */
    for (int32_t i = 0; i < n_a; i++) {
        if (ids_a[i] < 0 || ids_a[i] >= cfg->vocab_size) {
            set_err(err_buf, err_cap, "ids_a[%d]=%d out of vocab [0, %d)", i, ids_a[i], cfg->vocab_size);
            return TRIPI_BERT_ERR_BAD_TOKEN_ID;
        }
    }
    for (int32_t i = 0; i < n_b; i++) {
        if (ids_b_opt[i] < 0 || ids_b_opt[i] >= cfg->vocab_size) {
            set_err(err_buf, err_cap, "ids_b[%d]=%d out of vocab [0, %d)", i, ids_b_opt[i], cfg->vocab_size);
            return TRIPI_BERT_ERR_BAD_TOKEN_ID;
        }
    }

    int32_t max_pos_usable = cfg->max_position_embeddings - cfg->pos_offset;
    int32_t eff_max = (max_seq_len > 0) ? max_seq_len : max_pos_usable;
    if (eff_max > max_pos_usable) eff_max = max_pos_usable;

    bool has_pair = (ids_b_opt != NULL && n_b > 0);
    bool is_roberta = (cfg->arch == TRIPI_BERT_ARCH_ROBERTA || cfg->arch == TRIPI_BERT_ARCH_XLM_ROBERTA);
    /* BERT single: [CLS] A [SEP] (2 specials). Pair: [CLS] A [SEP] B [SEP] (3 specials).
     * RoBERTa/XLM-R single: <s> A </s> (2). Pair: <s> A </s> </s> B </s> (4 specials). */
    int32_t n_specials = has_pair ? (is_roberta ? 4 : 3) : 2;
    if (eff_max < n_specials) {
        set_err(err_buf, err_cap, "max_seq_len=%d too small for %d special tokens", eff_max, n_specials);
        return TRIPI_BERT_ERR_SEQ_TOO_LONG;
    }

    int32_t use_a = n_a;
    int32_t use_b = has_pair ? n_b : 0;
    bool truncated = false;
    int32_t budget = eff_max - n_specials;
    while (use_a + use_b > budget) {
        truncated = true;
        if (use_a >= use_b && use_a > 0) use_a--;
        else if (use_b > 0)              use_b--;
        else break;
    }

    int32_t active_len = n_specials + use_a + use_b;
    int32_t total_len  = active_len;
    if (pad_to_len > 0) {
        if (pad_to_len > max_pos_usable) {
            set_err(err_buf, err_cap, "pad_to_len=%d exceeds max usable positions %d",
                    pad_to_len, max_pos_usable);
            return TRIPI_BERT_ERR_SEQ_TOO_LONG;
        }
        if (pad_to_len > total_len) total_len = pad_to_len;
    }

    int32_t *tids  = (int32_t *)calloc((size_t)total_len, sizeof(int32_t));
    int32_t *ttype = (int32_t *)calloc((size_t)total_len, sizeof(int32_t));
    int32_t *pids  = (int32_t *)calloc((size_t)total_len, sizeof(int32_t));
    uint8_t *mask  = (uint8_t *)calloc((size_t)total_len, sizeof(uint8_t));
    if (!tids || !ttype || !pids || !mask) {
        free(tids); free(ttype); free(pids); free(mask);
        set_err(err_buf, err_cap, "OOM allocating prepared sequence");
        return TRIPI_BERT_ERR_OOM;
    }

    int32_t p = 0;
    tids[p] = cfg->cls_id; ttype[p] = 0; mask[p] = 1u; p++;
    for (int32_t i = 0; i < use_a; i++) {
        tids[p] = ids_a[i]; ttype[p] = 0; mask[p] = 1u; p++;
    }
    tids[p] = cfg->sep_id; ttype[p] = 0; mask[p] = 1u; p++;
    if (has_pair) {
        int32_t seg_b = (cfg->type_vocab_size > 1 && !is_roberta) ? 1 : 0;
        if (is_roberta) {
            tids[p] = cfg->sep_id; ttype[p] = 0; mask[p] = 1u; p++;
        }
        for (int32_t i = 0; i < use_b; i++) {
            tids[p] = ids_b_opt[i]; ttype[p] = seg_b; mask[p] = 1u; p++;
        }
        tids[p] = cfg->sep_id; ttype[p] = seg_b; mask[p] = 1u; p++;
    }
    for (int32_t i = 0; i < p; i++) {
        pids[i] = cfg->pos_offset + i;
    }
    for (int32_t i = p; i < total_len; i++) {
        tids[i]  = cfg->pad_id;
        ttype[i] = 0;
        pids[i]  = (cfg->pos_offset > 0) ? cfg->pad_id : i;
        mask[i]  = 0u;
    }

    out_seq->token_ids      = tids;
    out_seq->token_type_ids = ttype;
    out_seq->position_ids   = pids;
    out_seq->attention_mask = mask;
    out_seq->seq_len        = total_len;
    out_seq->active_len     = active_len;
    out_seq->truncated      = truncated;
    return TRIPI_BERT_OK;
}

TriPiBertStatus tripi_bert_tokenize_and_prepare(
    const TriPiBertConfig *cfg,
    const TriPiBertVocab *vocab,
    const char *text_a,
    size_t len_a,
    const char *text_b_opt,
    size_t len_b,
    int32_t max_seq_len,
    int32_t pad_to_len,
    TriPiBertPreparedSeq *out_seq,
    char *err_buf,
    size_t err_cap
) {
    if (!vocab) { set_err(err_buf, err_cap, "NULL vocab"); return TRIPI_BERT_ERR_INVALID_ARG; }
    int32_t *ids_a = NULL, *ids_b = NULL;
    int32_t na = tripi_bert_vocab_encode(vocab, text_a, len_a, &ids_a);
    if (na < 0) { set_err(err_buf, err_cap, "tokenization failed on text_a"); return TRIPI_BERT_ERR_OOM; }
    int32_t nb = 0;
    if (text_b_opt && len_b > 0u) {
        nb = tripi_bert_vocab_encode(vocab, text_b_opt, len_b, &ids_b);
        if (nb < 0) {
            free(ids_a);
            set_err(err_buf, err_cap, "tokenization failed on text_b");
            return TRIPI_BERT_ERR_OOM;
        }
    }
    TriPiBertStatus st = tripi_bert_prepare_tokens(
        cfg, ids_a, na, (nb > 0) ? ids_b : NULL, nb,
        max_seq_len, pad_to_len, out_seq, err_buf, err_cap);
    free(ids_a);
    free(ids_b);
    return st;
}

void tripi_bert_prepared_free(TriPiBertPreparedSeq *seq) {
    if (!seq) return;
    free(seq->token_ids);
    free(seq->token_type_ids);
    free(seq->position_ids);
    free(seq->attention_mask);
    memset(seq, 0, sizeof(*seq));
}

/* ============================================================================
 * Core Validated CPU Math Kernels (F32 / F16 / Q8_0, LayerNorm, GELU, Bidir Attn)
 * ============================================================================ */
static bool validate_matrix(const TriPiBertMatrix *m, int32_t exp_r, int32_t exp_c,
                            const char *label, char *err_buf, size_t err_cap) {
    if (!m || !m->data || m->rows != exp_r || m->cols != exp_c) {
        set_err(err_buf, err_cap, "matrix '%s' invalid shape (got %dx%d, expected %dx%d)",
                label, m ? m->rows : 0, m ? m->cols : 0, exp_r, exp_c);
        return false;
    }
    size_t req = tripi_bert_matrix_nbytes(exp_r, exp_c, m->dtype);
    if (req == 0u || m->nbytes < req) {
        set_err(err_buf, err_cap, "matrix '%s' unsupported dtype %d or truncated (%zu < %zu B)",
                label, (int)m->dtype, m->nbytes, req);
        return false;
    }
    return true;
}

static void mat_dequant_row(const TriPiBertMatrix *m, int32_t row, float *out) {
    const int32_t cols = m->cols;
    if (m->dtype == TRIPI_BERT_DTYPE_F32) {
        const float *p = (const float *)m->data + (size_t)row * (size_t)cols;
        memcpy(out, p, (size_t)cols * sizeof(float));
    } else if (m->dtype == TRIPI_BERT_DTYPE_F16) {
        const uint16_t *p = (const uint16_t *)m->data + (size_t)row * (size_t)cols;
        int32_t c = 0;
#if defined(__aarch64__) && defined(__ARM_NEON) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
        for (; c + 8 <= cols; c += 8) {
            float16x8_t vh = vreinterpretq_f16_u16(vld1q_u16(p + c));
            vst1q_f32(out + c,      vcvt_f32_f16(vget_low_f16(vh)));
            vst1q_f32(out + c + 4,  vcvt_f32_f16(vget_high_f16(vh)));
        }
#endif
        for (; c < cols; c++) out[c] = bert_fp16_to_f32(p[c]);
    } else { /* Q8_0 */
        const int32_t nb = cols / 32;
        const size_t rb  = (size_t)nb * 34u;
        const uint8_t *p = (const uint8_t *)m->data + (size_t)row * rb;
        for (int32_t b = 0; b < nb; b++) {
            const uint8_t *blk = p + (size_t)b * 34u;
            uint16_t dh = 0u;
            memcpy(&dh, blk, 2u);
            float d = bert_fp16_to_f32(dh);
            const int8_t *qs = (const int8_t *)(blk + 2u);
            float *dst = out + (size_t)b * 32u;
#if defined(__aarch64__) && defined(__ARM_NEON)
            float32x4_t vd = vdupq_n_f32(d);
            for (int off = 0; off < 32; off += 16) {
                int8x16_t q8 = vld1q_s8(qs + off);
                int16x8_t q16_lo = vmovl_s8(vget_low_s8(q8));
                int16x8_t q16_hi = vmovl_s8(vget_high_s8(q8));
                vst1q_f32(dst + off +  0, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(q16_lo))),  vd));
                vst1q_f32(dst + off +  4, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(q16_lo))), vd));
                vst1q_f32(dst + off +  8, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(q16_hi))),  vd));
                vst1q_f32(dst + off + 12, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(q16_hi))), vd));
            }
#else
            for (int i = 0; i < 32; i++) dst[i] = d * (float)qs[i];
#endif
        }
    }
}

/* Pre-quantized split-Q8 activation view for high-accuracy ARMv9.2 SDOT (vdotq_s32):
 * Represents each 32-element block as x[i] ≈ d[b] * (hi[i] + lo[i] / 128.0), achieving
 * ~15-bit activation precision (cos > 0.99999999 vs float32 scalar Q8_0) with zero
 * extra weight memory traffic. */
typedef struct {
    int8_t *hi;
    int8_t *lo;
    float  *d;
    int32_t nb;
} BertQ8Act;

#if defined(__aarch64__) && defined(__ARM_NEON)
static inline float bert_fp16_bytes_to_f32_neon(const uint8_t *p) {
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC) || defined(__ARM_FP16_FORMAT_IEEE)
    __fp16 h;
    memcpy(&h, p, sizeof(h));
    return (float)h;
#else
    uint16_t dh = 0u;
    memcpy(&dh, p, 2u);
    return bert_fp16_to_f32(dh);
#endif
}

static void bert_matvec_f32_range_neon(const float *wp, const float *bias_opt,
                                       const float *x, float *y,
                                       int32_t C, int32_t r0, int32_t r1) {
    int32_t r = r0;
    for (; r + 4 <= r1; r += 4) {
        const float *w0 = wp + (size_t)(r + 0) * (size_t)C;
        const float *w1 = wp + (size_t)(r + 1) * (size_t)C;
        const float *w2 = wp + (size_t)(r + 2) * (size_t)C;
        const float *w3 = wp + (size_t)(r + 3) * (size_t)C;
        float32x4_t a0_lo = vdupq_n_f32(0.0f), a0_hi = vdupq_n_f32(0.0f);
        float32x4_t a1_lo = vdupq_n_f32(0.0f), a1_hi = vdupq_n_f32(0.0f);
        float32x4_t a2_lo = vdupq_n_f32(0.0f), a2_hi = vdupq_n_f32(0.0f);
        float32x4_t a3_lo = vdupq_n_f32(0.0f), a3_hi = vdupq_n_f32(0.0f);
        int32_t c = 0;
        for (; c + 8 <= C; c += 8) {
            float32x4_t x0 = vld1q_f32(x + c);
            float32x4_t x1 = vld1q_f32(x + c + 4);
            a0_lo = vfmaq_f32(a0_lo, vld1q_f32(w0 + c), x0);
            a0_hi = vfmaq_f32(a0_hi, vld1q_f32(w0 + c + 4), x1);
            a1_lo = vfmaq_f32(a1_lo, vld1q_f32(w1 + c), x0);
            a1_hi = vfmaq_f32(a1_hi, vld1q_f32(w1 + c + 4), x1);
            a2_lo = vfmaq_f32(a2_lo, vld1q_f32(w2 + c), x0);
            a2_hi = vfmaq_f32(a2_hi, vld1q_f32(w2 + c + 4), x1);
            a3_lo = vfmaq_f32(a3_lo, vld1q_f32(w3 + c), x0);
            a3_hi = vfmaq_f32(a3_hi, vld1q_f32(w3 + c + 4), x1);
        }
        for (; c + 4 <= C; c += 4) {
            float32x4_t x0 = vld1q_f32(x + c);
            a0_lo = vfmaq_f32(a0_lo, vld1q_f32(w0 + c), x0);
            a1_lo = vfmaq_f32(a1_lo, vld1q_f32(w1 + c), x0);
            a2_lo = vfmaq_f32(a2_lo, vld1q_f32(w2 + c), x0);
            a3_lo = vfmaq_f32(a3_lo, vld1q_f32(w3 + c), x0);
        }
        double s0 = (double)vaddvq_f32(vaddq_f32(a0_lo, a0_hi)) + (bias_opt ? (double)bias_opt[r + 0] : 0.0);
        double s1 = (double)vaddvq_f32(vaddq_f32(a1_lo, a1_hi)) + (bias_opt ? (double)bias_opt[r + 1] : 0.0);
        double s2 = (double)vaddvq_f32(vaddq_f32(a2_lo, a2_hi)) + (bias_opt ? (double)bias_opt[r + 2] : 0.0);
        double s3 = (double)vaddvq_f32(vaddq_f32(a3_lo, a3_hi)) + (bias_opt ? (double)bias_opt[r + 3] : 0.0);
        for (; c < C; c++) {
            double xv = (double)x[c];
            s0 += (double)w0[c] * xv;
            s1 += (double)w1[c] * xv;
            s2 += (double)w2[c] * xv;
            s3 += (double)w3[c] * xv;
        }
        y[r + 0] = (float)s0;
        y[r + 1] = (float)s1;
        y[r + 2] = (float)s2;
        y[r + 3] = (float)s3;
    }
    for (; r < r1; r++) {
        const float *wr = wp + (size_t)r * (size_t)C;
        float32x4_t a_lo = vdupq_n_f32(0.0f), a_hi = vdupq_n_f32(0.0f);
        int32_t c = 0;
        for (; c + 8 <= C; c += 8) {
            a_lo = vfmaq_f32(a_lo, vld1q_f32(wr + c),     vld1q_f32(x + c));
            a_hi = vfmaq_f32(a_hi, vld1q_f32(wr + c + 4), vld1q_f32(x + c + 4));
        }
        for (; c + 4 <= C; c += 4) {
            a_lo = vfmaq_f32(a_lo, vld1q_f32(wr + c), vld1q_f32(x + c));
        }
        double acc = (double)vaddvq_f32(vaddq_f32(a_lo, a_hi)) + (bias_opt ? (double)bias_opt[r] : 0.0);
        for (; c < C; c++) acc += (double)wr[c] * (double)x[c];
        y[r] = (float)acc;
    }
}

#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
static void bert_matvec_f16_range_neon(const uint16_t *wp, const float *bias_opt,
                                       const float *x, float *y,
                                       int32_t C, int32_t r0, int32_t r1) {
    int32_t r = r0;
    for (; r + 4 <= r1; r += 4) {
        const uint16_t *w0 = wp + (size_t)(r + 0) * (size_t)C;
        const uint16_t *w1 = wp + (size_t)(r + 1) * (size_t)C;
        const uint16_t *w2 = wp + (size_t)(r + 2) * (size_t)C;
        const uint16_t *w3 = wp + (size_t)(r + 3) * (size_t)C;
        float32x4_t a0_lo = vdupq_n_f32(0.0f), a0_hi = vdupq_n_f32(0.0f);
        float32x4_t a1_lo = vdupq_n_f32(0.0f), a1_hi = vdupq_n_f32(0.0f);
        float32x4_t a2_lo = vdupq_n_f32(0.0f), a2_hi = vdupq_n_f32(0.0f);
        float32x4_t a3_lo = vdupq_n_f32(0.0f), a3_hi = vdupq_n_f32(0.0f);
        int32_t c = 0;
        for (; c + 8 <= C; c += 8) {
            float32x4_t x0 = vld1q_f32(x + c);
            float32x4_t x1 = vld1q_f32(x + c + 4);
            float16x8_t h0 = vreinterpretq_f16_u16(vld1q_u16(w0 + c));
            float16x8_t h1 = vreinterpretq_f16_u16(vld1q_u16(w1 + c));
            float16x8_t h2 = vreinterpretq_f16_u16(vld1q_u16(w2 + c));
            float16x8_t h3 = vreinterpretq_f16_u16(vld1q_u16(w3 + c));
            a0_lo = vfmaq_f32(a0_lo, vcvt_f32_f16(vget_low_f16(h0)),  x0);
            a0_hi = vfmaq_f32(a0_hi, vcvt_f32_f16(vget_high_f16(h0)), x1);
            a1_lo = vfmaq_f32(a1_lo, vcvt_f32_f16(vget_low_f16(h1)),  x0);
            a1_hi = vfmaq_f32(a1_hi, vcvt_f32_f16(vget_high_f16(h1)), x1);
            a2_lo = vfmaq_f32(a2_lo, vcvt_f32_f16(vget_low_f16(h2)),  x0);
            a2_hi = vfmaq_f32(a2_hi, vcvt_f32_f16(vget_high_f16(h2)), x1);
            a3_lo = vfmaq_f32(a3_lo, vcvt_f32_f16(vget_low_f16(h3)),  x0);
            a3_hi = vfmaq_f32(a3_hi, vcvt_f32_f16(vget_high_f16(h3)), x1);
        }
        for (; c + 4 <= C; c += 4) {
            float32x4_t x0 = vld1q_f32(x + c);
            a0_lo = vfmaq_f32(a0_lo, vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(w0 + c))), x0);
            a1_lo = vfmaq_f32(a1_lo, vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(w1 + c))), x0);
            a2_lo = vfmaq_f32(a2_lo, vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(w2 + c))), x0);
            a3_lo = vfmaq_f32(a3_lo, vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(w3 + c))), x0);
        }
        double s0 = (double)vaddvq_f32(vaddq_f32(a0_lo, a0_hi)) + (bias_opt ? (double)bias_opt[r + 0] : 0.0);
        double s1 = (double)vaddvq_f32(vaddq_f32(a1_lo, a1_hi)) + (bias_opt ? (double)bias_opt[r + 1] : 0.0);
        double s2 = (double)vaddvq_f32(vaddq_f32(a2_lo, a2_hi)) + (bias_opt ? (double)bias_opt[r + 2] : 0.0);
        double s3 = (double)vaddvq_f32(vaddq_f32(a3_lo, a3_hi)) + (bias_opt ? (double)bias_opt[r + 3] : 0.0);
        for (; c < C; c++) {
            double xv = (double)x[c];
            s0 += (double)bert_fp16_to_f32(w0[c]) * xv;
            s1 += (double)bert_fp16_to_f32(w1[c]) * xv;
            s2 += (double)bert_fp16_to_f32(w2[c]) * xv;
            s3 += (double)bert_fp16_to_f32(w3[c]) * xv;
        }
        y[r + 0] = (float)s0;
        y[r + 1] = (float)s1;
        y[r + 2] = (float)s2;
        y[r + 3] = (float)s3;
    }
    for (; r < r1; r++) {
        const uint16_t *wr = wp + (size_t)r * (size_t)C;
        float32x4_t a_lo = vdupq_n_f32(0.0f), a_hi = vdupq_n_f32(0.0f);
        int32_t c = 0;
        for (; c + 8 <= C; c += 8) {
            float16x8_t vh = vreinterpretq_f16_u16(vld1q_u16(wr + c));
            a_lo = vfmaq_f32(a_lo, vcvt_f32_f16(vget_low_f16(vh)),  vld1q_f32(x + c));
            a_hi = vfmaq_f32(a_hi, vcvt_f32_f16(vget_high_f16(vh)), vld1q_f32(x + c + 4));
        }
        for (; c + 4 <= C; c += 4) {
            a_lo = vfmaq_f32(a_lo, vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(wr + c))), vld1q_f32(x + c));
        }
        double acc = (double)vaddvq_f32(vaddq_f32(a_lo, a_hi)) + (bias_opt ? (double)bias_opt[r] : 0.0);
        for (; c < C; c++) acc += (double)bert_fp16_to_f32(wr[c]) * (double)x[c];
        y[r] = (float)acc;
    }
}
#endif

#if defined(__ARM_FEATURE_DOTPROD)
static void bert_quantize_x_split_q8_neon(const float *x, int32_t C, BertQ8Act *act) {
    const int32_t nb = C / 32;
    act->nb = nb;
    const float32x4_t v128 = vdupq_n_f32(128.0f);
    const int8x16_t vmin_q = vdupq_n_s8(-127);
    const int8x16_t vmax_q = vdupq_n_s8(127);

    for (int32_t b = 0; b < nb; b++) {
        const float *xb = x + (size_t)b * 32u;
        float32x4_t v0 = vld1q_f32(xb +  0), v1 = vld1q_f32(xb +  4);
        float32x4_t v2 = vld1q_f32(xb +  8), v3 = vld1q_f32(xb + 12);
        float32x4_t v4 = vld1q_f32(xb + 16), v5 = vld1q_f32(xb + 20);
        float32x4_t v6 = vld1q_f32(xb + 24), v7 = vld1q_f32(xb + 28);

        float32x4_t m0 = vmaxq_f32(vmaxq_f32(vabsq_f32(v0), vabsq_f32(v1)),
                                   vmaxq_f32(vabsq_f32(v2), vabsq_f32(v3)));
        float32x4_t m1 = vmaxq_f32(vmaxq_f32(vabsq_f32(v4), vabsq_f32(v5)),
                                   vmaxq_f32(vabsq_f32(v6), vabsq_f32(v7)));
        float amax = vmaxvq_f32(vmaxq_f32(m0, m1));
        float d  = amax / 127.0f;
        float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
        act->d[b] = d;
        float32x4_t vid = vdupq_n_f32(id);

        float32x4_t s0 = vmulq_f32(v0, vid), s1 = vmulq_f32(v1, vid);
        float32x4_t s2 = vmulq_f32(v2, vid), s3 = vmulq_f32(v3, vid);
        float32x4_t s4 = vmulq_f32(v4, vid), s5 = vmulq_f32(v5, vid);
        float32x4_t s6 = vmulq_f32(v6, vid), s7 = vmulq_f32(v7, vid);

        int32x4_t h0 = vcvtnq_s32_f32(s0), h1 = vcvtnq_s32_f32(s1);
        int32x4_t h2 = vcvtnq_s32_f32(s2), h3 = vcvtnq_s32_f32(s3);
        int32x4_t h4 = vcvtnq_s32_f32(s4), h5 = vcvtnq_s32_f32(s5);
        int32x4_t h6 = vcvtnq_s32_f32(s6), h7 = vcvtnq_s32_f32(s7);

        int8x16_t qhi_0 = vcombine_s8(vqmovn_s16(vcombine_s16(vqmovn_s32(h0), vqmovn_s32(h1))),
                                      vqmovn_s16(vcombine_s16(vqmovn_s32(h2), vqmovn_s32(h3))));
        int8x16_t qhi_1 = vcombine_s8(vqmovn_s16(vcombine_s16(vqmovn_s32(h4), vqmovn_s32(h5))),
                                      vqmovn_s16(vcombine_s16(vqmovn_s32(h6), vqmovn_s32(h7))));
        qhi_0 = vminq_s8(vmaxq_s8(qhi_0, vmin_q), vmax_q);
        qhi_1 = vminq_s8(vmaxq_s8(qhi_1, vmin_q), vmax_q);
        vst1q_s8(act->hi + (size_t)b * 32u,      qhi_0);
        vst1q_s8(act->hi + (size_t)b * 32u + 16, qhi_1);

        int32x4_t l0 = vcvtnq_s32_f32(vmulq_f32(vsubq_f32(s0, vcvtq_f32_s32(h0)), v128));
        int32x4_t l1 = vcvtnq_s32_f32(vmulq_f32(vsubq_f32(s1, vcvtq_f32_s32(h1)), v128));
        int32x4_t l2 = vcvtnq_s32_f32(vmulq_f32(vsubq_f32(s2, vcvtq_f32_s32(h2)), v128));
        int32x4_t l3 = vcvtnq_s32_f32(vmulq_f32(vsubq_f32(s3, vcvtq_f32_s32(h3)), v128));
        int32x4_t l4 = vcvtnq_s32_f32(vmulq_f32(vsubq_f32(s4, vcvtq_f32_s32(h4)), v128));
        int32x4_t l5 = vcvtnq_s32_f32(vmulq_f32(vsubq_f32(s5, vcvtq_f32_s32(h5)), v128));
        int32x4_t l6 = vcvtnq_s32_f32(vmulq_f32(vsubq_f32(s6, vcvtq_f32_s32(h6)), v128));
        int32x4_t l7 = vcvtnq_s32_f32(vmulq_f32(vsubq_f32(s7, vcvtq_f32_s32(h7)), v128));

        int8x16_t qlo_0 = vcombine_s8(vqmovn_s16(vcombine_s16(vqmovn_s32(l0), vqmovn_s32(l1))),
                                      vqmovn_s16(vcombine_s16(vqmovn_s32(l2), vqmovn_s32(l3))));
        int8x16_t qlo_1 = vcombine_s8(vqmovn_s16(vcombine_s16(vqmovn_s32(l4), vqmovn_s32(l5))),
                                      vqmovn_s16(vcombine_s16(vqmovn_s32(l6), vqmovn_s32(l7))));
        qlo_0 = vminq_s8(vmaxq_s8(qlo_0, vmin_q), vmax_q);
        qlo_1 = vminq_s8(vmaxq_s8(qlo_1, vmin_q), vmax_q);
        vst1q_s8(act->lo + (size_t)b * 32u,      qlo_0);
        vst1q_s8(act->lo + (size_t)b * 32u + 16, qlo_1);
    }
}

static void bert_matvec_q8_0_range_sdot(const uint8_t *wp, const float *bias_opt,
                                        const BertQ8Act *act, float *y,
                                        int32_t C, int32_t r0, int32_t r1) {
    const int32_t nb = C / 32;
    const size_t rb  = (size_t)nb * 34u;
    const int32x4_t vzero = vdupq_n_s32(0);
    const double kInv128 = 1.0 / 128.0;

    int32_t r = r0;
    for (; r + 4 <= r1; r += 4) {
        const uint8_t *wr0 = wp + (size_t)(r + 0) * rb;
        const uint8_t *wr1 = wp + (size_t)(r + 1) * rb;
        const uint8_t *wr2 = wp + (size_t)(r + 2) * rb;
        const uint8_t *wr3 = wp + (size_t)(r + 3) * rb;
        double acc0 = bias_opt ? (double)bias_opt[r + 0] : 0.0;
        double acc1 = bias_opt ? (double)bias_opt[r + 1] : 0.0;
        double acc2 = bias_opt ? (double)bias_opt[r + 2] : 0.0;
        double acc3 = bias_opt ? (double)bias_opt[r + 3] : 0.0;

        for (int32_t b = 0; b < nb; b++) {
            const double dx = (double)act->d[b];
            const int8_t *xh = act->hi + (size_t)b * 32u;
            const int8_t *xl = act->lo + (size_t)b * 32u;
            int8x16_t xh0 = vld1q_s8(xh),      xh1 = vld1q_s8(xh + 16);
            int8x16_t xl0 = vld1q_s8(xl),      xl1 = vld1q_s8(xl + 16);

            const uint8_t *b0 = wr0 + (size_t)b * 34u;
            const uint8_t *b1 = wr1 + (size_t)b * 34u;
            const uint8_t *b2 = wr2 + (size_t)b * 34u;
            const uint8_t *b3 = wr3 + (size_t)b * 34u;

            int8x16_t w0a = vld1q_s8((const int8_t *)(b0 + 2u));
            int8x16_t w0b = vld1q_s8((const int8_t *)(b0 + 18u));
            int32x4_t dh0 = vdotq_s32(vdotq_s32(vzero, w0a, xh0), w0b, xh1);
            int32x4_t dl0 = vdotq_s32(vdotq_s32(vzero, w0a, xl0), w0b, xl1);
            acc0 += (double)bert_fp16_bytes_to_f32_neon(b0) * dx *
                    ((double)vaddvq_s32(dh0) + (double)vaddvq_s32(dl0) * kInv128);

            int8x16_t w1a = vld1q_s8((const int8_t *)(b1 + 2u));
            int8x16_t w1b = vld1q_s8((const int8_t *)(b1 + 18u));
            int32x4_t dh1 = vdotq_s32(vdotq_s32(vzero, w1a, xh0), w1b, xh1);
            int32x4_t dl1 = vdotq_s32(vdotq_s32(vzero, w1a, xl0), w1b, xl1);
            acc1 += (double)bert_fp16_bytes_to_f32_neon(b1) * dx *
                    ((double)vaddvq_s32(dh1) + (double)vaddvq_s32(dl1) * kInv128);

            int8x16_t w2a = vld1q_s8((const int8_t *)(b2 + 2u));
            int8x16_t w2b = vld1q_s8((const int8_t *)(b2 + 18u));
            int32x4_t dh2 = vdotq_s32(vdotq_s32(vzero, w2a, xh0), w2b, xh1);
            int32x4_t dl2 = vdotq_s32(vdotq_s32(vzero, w2a, xl0), w2b, xl1);
            acc2 += (double)bert_fp16_bytes_to_f32_neon(b2) * dx *
                    ((double)vaddvq_s32(dh2) + (double)vaddvq_s32(dl2) * kInv128);

            int8x16_t w3a = vld1q_s8((const int8_t *)(b3 + 2u));
            int8x16_t w3b = vld1q_s8((const int8_t *)(b3 + 18u));
            int32x4_t dh3 = vdotq_s32(vdotq_s32(vzero, w3a, xh0), w3b, xh1);
            int32x4_t dl3 = vdotq_s32(vdotq_s32(vzero, w3a, xl0), w3b, xl1);
            acc3 += (double)bert_fp16_bytes_to_f32_neon(b3) * dx *
                    ((double)vaddvq_s32(dh3) + (double)vaddvq_s32(dl3) * kInv128);
        }
        y[r + 0] = (float)acc0;
        y[r + 1] = (float)acc1;
        y[r + 2] = (float)acc2;
        y[r + 3] = (float)acc3;
    }

    for (; r < r1; r++) {
        const uint8_t *wr = wp + (size_t)r * rb;
        double acc = bias_opt ? (double)bias_opt[r] : 0.0;
        for (int32_t b = 0; b < nb; b++) {
            const uint8_t *blk = wr + (size_t)b * 34u;
            const int8_t *xh = act->hi + (size_t)b * 32u;
            const int8_t *xl = act->lo + (size_t)b * 32u;
            int8x16_t wa = vld1q_s8((const int8_t *)(blk + 2u));
            int8x16_t wb = vld1q_s8((const int8_t *)(blk + 18u));
            int32x4_t dh = vdotq_s32(vdotq_s32(vzero, wa, vld1q_s8(xh)), wb, vld1q_s8(xh + 16));
            int32x4_t dl = vdotq_s32(vdotq_s32(vzero, wa, vld1q_s8(xl)), wb, vld1q_s8(xl + 16));
            acc += (double)bert_fp16_bytes_to_f32_neon(blk) * (double)act->d[b] *
                   ((double)vaddvq_s32(dh) + (double)vaddvq_s32(dl) * kInv128);
        }
        y[r] = (float)acc;
    }
}
#endif
#endif /* __aarch64__ && __ARM_NEON */

/* Row-range matvec kernel: y[r0..r1-1] = W[r0..r1-1, 0..C-1] * x[0..C-1] + bias_opt[r0..r1-1] */
static void matvec_linear_range(const TriPiBertMatrix *W, const float *bias_opt,
                                const float *x, const BertQ8Act *q8_act_opt,
                                float *y, int32_t r0, int32_t r1) {
    if (r0 >= r1) return;
    const int32_t C = W->cols;
    if (W->dtype == TRIPI_BERT_DTYPE_F32) {
        const float *wp = (const float *)W->data;
#if defined(__aarch64__) && defined(__ARM_NEON)
        bert_matvec_f32_range_neon(wp, bias_opt, x, y, C, r0, r1);
#else
        for (int32_t r = r0; r < r1; r++) {
            const float *wr = wp + (size_t)r * (size_t)C;
            double acc = bias_opt ? (double)bias_opt[r] : 0.0;
            for (int32_t c = 0; c < C; c++) acc += (double)wr[c] * (double)x[c];
            y[r] = (float)acc;
        }
#endif
    } else if (W->dtype == TRIPI_BERT_DTYPE_F16) {
        const uint16_t *wp = (const uint16_t *)W->data;
#if defined(__aarch64__) && defined(__ARM_NEON) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
        bert_matvec_f16_range_neon(wp, bias_opt, x, y, C, r0, r1);
#else
        for (int32_t r = r0; r < r1; r++) {
            const uint16_t *wr = wp + (size_t)r * (size_t)C;
            double acc = bias_opt ? (double)bias_opt[r] : 0.0;
            for (int32_t c = 0; c < C; c++) acc += (double)bert_fp16_to_f32(wr[c]) * (double)x[c];
            y[r] = (float)acc;
        }
#endif
    } else { /* Q8_0 */
        const uint8_t *wp = (const uint8_t *)W->data;
#if defined(__aarch64__) && defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
        if (q8_act_opt && q8_act_opt->hi && q8_act_opt->lo && q8_act_opt->d) {
            bert_matvec_q8_0_range_sdot(wp, bias_opt, q8_act_opt, y, C, r0, r1);
            return;
        }
#else
        (void)q8_act_opt;
#endif
        const int32_t nb = C / 32;
        const size_t rb  = (size_t)nb * 34u;
        for (int32_t r = r0; r < r1; r++) {
            const uint8_t *wr = wp + (size_t)r * rb;
            double acc = bias_opt ? (double)bias_opt[r] : 0.0;
            for (int32_t b = 0; b < nb; b++) {
                const uint8_t *blk = wr + (size_t)b * 34u;
                uint16_t dh = 0u;
                memcpy(&dh, blk, 2u);
                double d = (double)bert_fp16_to_f32(dh);
                const int8_t *qs = (const int8_t *)(blk + 2u);
                const float *xb  = x + (size_t)b * 32u;
                double bsum = 0.0;
                for (int i = 0; i < 32; i++) bsum += (double)qs[i] * (double)xb[i];
                acc += d * bsum;
            }
            y[r] = (float)acc;
        }
    }
}

typedef struct {
    TriPiExecutor         *exec;
    const TriPiBertMatrix *W;
    const float           *bias_opt;
    const float           *x;
    const BertQ8Act       *q8_act_opt;
    float                 *y;
} BertMatvecDispatchCtx;

static void bert_matvec_exec_task(int tid, int nt, void *p) {
    BertMatvecDispatchCtx *c = (BertMatvecDispatchCtx *)p;
    int lo = 0, hi = c->W->rows;
    if (nt > 1 && c->exec && bert_executor_linked()) {
        tripi_executor_split_range(c->exec, tid, nt, c->W->rows, 4, &lo, &hi);
    } else if (tid > 0) {
        return;
    }
    matvec_linear_range(c->W, c->bias_opt, c->x, c->q8_act_opt, c->y, lo, hi);
}

/* y[0..R-1] = W[R, C] * x[0..C-1] + bias_opt[0..R-1] (optional TriPiExecutor parallel split) */
static void matvec_linear_exec(TriPiExecutor *exec_opt,
                               const TriPiBertMatrix *W, const float *bias_opt,
                               const float *x, const BertQ8Act *q8_act_opt, float *y) {
    const int32_t R = W->rows;
    const BertQ8Act *act = q8_act_opt;
#if defined(__aarch64__) && defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
    int8_t  stk_hi[4096];
    int8_t  stk_lo[4096];
    float   stk_d[128];
    int8_t *heap_hi = NULL, *heap_lo = NULL;
    float  *heap_d  = NULL;
    BertQ8Act local_act;
    if (W->dtype == TRIPI_BERT_DTYPE_Q8_0 && !act) {
        int32_t C = W->cols;
        int32_t nb = C / 32;
        if (C <= 4096 && nb <= 128) {
            local_act.hi = stk_hi;
            local_act.lo = stk_lo;
            local_act.d  = stk_d;
        } else {
            heap_hi = (int8_t *)malloc((size_t)C);
            heap_lo = (int8_t *)malloc((size_t)C);
            heap_d  = (float  *)malloc((size_t)nb * sizeof(float));
            local_act.hi = heap_hi;
            local_act.lo = heap_lo;
            local_act.d  = heap_d;
        }
        if (local_act.hi && local_act.lo && local_act.d) {
            bert_quantize_x_split_q8_neon(x, C, &local_act);
            act = &local_act;
        }
    }
#endif

    if (exec_opt && bert_executor_linked() &&
        tripi_executor_get_active_threads(exec_opt) > 1 && R >= 32) {
        BertMatvecDispatchCtx dctx = {
            .exec       = exec_opt,
            .W          = W,
            .bias_opt   = bias_opt,
            .x          = x,
            .q8_act_opt = act,
            .y          = y,
        };
        tripi_executor_dispatch(exec_opt, bert_matvec_exec_task, &dctx);
    } else {
        matvec_linear_range(W, bias_opt, x, act, y, 0, R);
    }

#if defined(__aarch64__) && defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
    free(heap_hi);
    free(heap_lo);
    free(heap_d);
#endif
}

static void layer_norm_f32(
    const float *x,
    const float *w_opt,
    const float *b_opt,
    int32_t H,
    float eps,
    float *y
) {
    double mean = 0.0;
    for (int32_t d = 0; d < H; d++) mean += (double)x[d];
    mean /= (double)H;

    double var = 0.0;
    for (int32_t d = 0; d < H; d++) {
        double diff = (double)x[d] - mean;
        var += diff * diff;
    }
    var /= (double)H;
    double inv_std = 1.0 / sqrt(var + (double)eps);

    for (int32_t d = 0; d < H; d++) {
        double n = ((double)x[d] - mean) * inv_std;
        if (w_opt) n *= (double)w_opt[d];
        if (b_opt) n += (double)b_opt[d];
        y[d] = (float)n;
    }
}

static inline float apply_gelu(float x, TriPiBertGeluMode mode) {
    double xd = (double)x;
    if (mode == TRIPI_BERT_GELU_TANH) {
        const double kSqrt2OverPi = 0.79788456080286535588; /* sqrt(2 / pi) */
        double inner = kSqrt2OverPi * (xd + 0.044715 * xd * xd * xd);
        return (float)(0.5 * xd * (1.0 + tanh(inner)));
    }
    return (float)(0.5 * xd * (1.0 + erf(xd * M_SQRT1_2)));
}

/* ============================================================================
 * Encoder Struct & Lifecycle (In-Memory & GGUF)
 * ============================================================================ */
struct TriPiBertEncoder {
    TriPiBertConfig        cfg;
    TriPiBertWeights       w;
    TriPiBertLayerWeights *owned_layers;
    TriPiGguf             *owned_gguf;
    TriPiBertVocab        *owned_vocab;
    TriPiExecutor         *owned_exec;
    TriPiExecutor         *exec;
    void                 **keep_ptrs;
    size_t                 n_keep;
    size_t                 cap_keep;
};

static void bert_init_owned_executor(TriPiBertEncoder *e, int32_t n_threads) {
    if (!e) return;
    if (e->owned_exec && bert_executor_linked()) {
        if (e->exec == e->owned_exec) e->exec = NULL;
        tripi_executor_destroy(e->owned_exec);
        e->owned_exec = NULL;
    }
    if (n_threads > 1 && bert_executor_linked()) {
        int nt = n_threads;
        if (nt > TRIPI_EXEC_MAX_THREADS) nt = TRIPI_EXEC_MAX_THREADS;
        TriPiExecutorConfig ecfg;
        tripi_executor_config_default(&ecfg);
        ecfg.n_threads = nt;
        ecfg.pin_caller = false;
        e->owned_exec = tripi_executor_create(&ecfg);
        if (e->owned_exec) {
            e->exec = e->owned_exec;
        }
    }
}

static int keep_add(TriPiBertEncoder *e, void *p) {
    if (!p) return 0;
    if (e->n_keep >= e->cap_keep) {
        size_t nc = e->cap_keep ? (e->cap_keep * 2u) : 64u;
        void **np = (void **)realloc(e->keep_ptrs, nc * sizeof(void *));
        if (!np) return -1;
        e->keep_ptrs = np;
        e->cap_keep  = nc;
    }
    e->keep_ptrs[e->n_keep++] = p;
    return 0;
}

static float *gguf_tensor_to_f32_copy(TriPiBertEncoder *e, const TriPiGguf *g, const char *name, int32_t exp_ne) {
    const TriPiGgufTensor *t = tripi_gguf_find_tensor(g, name);
    if (!t || !t->ptr) return NULL;
    uint64_t ne = 1u;
    for (uint32_t i = 0; i < t->ndims; i++) ne *= t->dims[i];
    if (exp_ne > 0 && ne != (uint64_t)exp_ne) return NULL;
    float *buf = (float *)malloc((size_t)ne * sizeof(float));
    if (!buf) return NULL;
    if (t->ggml_type == 0) {
        memcpy(buf, t->ptr, (size_t)ne * sizeof(float));
    } else if (t->ggml_type == 1) {
        for (uint64_t i = 0; i < ne; i++) {
            uint16_t h = 0u; memcpy(&h, t->ptr + i * 2u, 2u);
            buf[i] = bert_fp16_to_f32(h);
        }
    } else if (t->ggml_type == 30) {
        for (uint64_t i = 0; i < ne; i++) {
            uint16_t b = 0u; memcpy(&b, t->ptr + i * 2u, 2u);
            buf[i] = bert_bf16_to_f32(b);
        }
    } else {
        free(buf);
        return NULL;
    }
    if (keep_add(e, buf) != 0) { free(buf); return NULL; }
    return buf;
}

static bool bind_gguf_mat(const TriPiGguf *g, const char *name, int32_t rows, int32_t cols,
                          TriPiBertMatrix *out, char *err_buf, size_t err_cap) {
    const TriPiGgufTensor *t = tripi_gguf_find_tensor(g, name);
    if (!t || !t->ptr || rows <= 0 || cols <= 0 ||
        !tripi_gguf_tensor_match_2d(t, (uint64_t)cols, (uint64_t)rows)) {
        set_err(err_buf, err_cap, "GGUF missing or mismatched 2D tensor '%s' (expected [%d, %d])",
                name, cols, rows);
        return false;
    }
    if (t->ggml_type != 0 && t->ggml_type != 1 && t->ggml_type != 8) {
        set_err(err_buf, err_cap, "tensor '%s' has unsupported dtype %d (demonstrated: F32, F16, Q8_0)",
                name, t->ggml_type);
        return false;
    }
    out->data   = t->ptr;
    out->nbytes = (size_t)t->nbytes;
    out->rows   = rows;
    out->cols   = cols;
    out->dtype  = (TriPiBertWeightDtype)t->ggml_type;
    return validate_matrix(out, rows, cols, name, err_buf, err_cap);
}

TriPiBertEncoder *tripi_bert_enc_create(
    const TriPiBertConfig *cfg,
    const TriPiBertWeights *weights,
    char *err_buf,
    size_t err_cap
) {
    if (tripi_bert_validate_config(cfg, err_buf, err_cap) != TRIPI_BERT_OK) return NULL;
    if (!weights || !weights->layers) {
        set_err(err_buf, err_cap, "NULL weights or layers");
        return NULL;
    }
    const int32_t H = cfg->hidden_dim, FF = cfg->ffn_dim;
    if (!validate_matrix(&weights->token_embd, cfg->vocab_size, H, "token_embd", err_buf, err_cap) ||
        !validate_matrix(&weights->pos_embd, cfg->max_position_embeddings, H, "pos_embd", err_buf, err_cap)) {
        return NULL;
    }
    if (weights->type_embd.data) {
        if (!validate_matrix(&weights->type_embd, cfg->type_vocab_size, H, "type_embd", err_buf, err_cap)) {
            return NULL;
        }
    }
    for (int32_t l = 0; l < cfg->n_layers; l++) {
        const TriPiBertLayerWeights *L = &weights->layers[l];
        char tag[64];
        snprintf(tag, sizeof(tag), "blk.%d.wq", l);
        if (!validate_matrix(&L->wq, H, H, tag, err_buf, err_cap)) return NULL;
        snprintf(tag, sizeof(tag), "blk.%d.wk", l);
        if (!validate_matrix(&L->wk, H, H, tag, err_buf, err_cap)) return NULL;
        snprintf(tag, sizeof(tag), "blk.%d.wv", l);
        if (!validate_matrix(&L->wv, H, H, tag, err_buf, err_cap)) return NULL;
        snprintf(tag, sizeof(tag), "blk.%d.wo", l);
        if (!validate_matrix(&L->wo, H, H, tag, err_buf, err_cap)) return NULL;
        snprintf(tag, sizeof(tag), "blk.%d.w_up", l);
        if (!validate_matrix(&L->w_up, FF, H, tag, err_buf, err_cap)) return NULL;
        snprintf(tag, sizeof(tag), "blk.%d.w_down", l);
        if (!validate_matrix(&L->w_down, H, FF, tag, err_buf, err_cap)) return NULL;
    }

    TriPiBertEncoder *e = (TriPiBertEncoder *)calloc(1u, sizeof(TriPiBertEncoder));
    if (!e) { set_err(err_buf, err_cap, "OOM allocating encoder"); return NULL; }
    e->cfg = *cfg;
    e->owned_layers = (TriPiBertLayerWeights *)calloc((size_t)cfg->n_layers, sizeof(TriPiBertLayerWeights));
    if (!e->owned_layers) {
        free(e);
        set_err(err_buf, err_cap, "OOM copying layer descriptors");
        return NULL;
    }
    memcpy(e->owned_layers, weights->layers, (size_t)cfg->n_layers * sizeof(TriPiBertLayerWeights));
    e->w        = *weights;
    e->w.layers = e->owned_layers;
    if (cfg->n_threads > 1) {
        bert_init_owned_executor(e, cfg->n_threads);
    }
    return e;
}

TriPiBertEncoder *tripi_bert_enc_open_gguf(const char *gguf_path, char *err_buf, size_t err_cap) {
    if (!gguf_path || !gguf_path[0]) {
        set_err(err_buf, err_cap, "empty gguf_path");
        return NULL;
    }
    TriPiGguf *g = tripi_gguf_open(gguf_path);
    if (!g) {
        set_err(err_buf, err_cap, "failed to open GGUF: %s", gguf_path);
        return NULL;
    }
    const char *arch_s = tripi_gguf_arch(g);
    TriPiBertArch arch = TRIPI_BERT_ARCH_UNKNOWN;
    if (arch_s && strcmp(arch_s, "bert") == 0) arch = TRIPI_BERT_ARCH_BERT;
    else if (arch_s && strcmp(arch_s, "roberta") == 0) arch = TRIPI_BERT_ARCH_ROBERTA;
    else if (arch_s && strcmp(arch_s, "xlm-roberta") == 0) arch = TRIPI_BERT_ARCH_XLM_ROBERTA;
    if (arch == TRIPI_BERT_ARCH_UNKNOWN) {
        set_err(err_buf, err_cap, "unsupported GGUF encoder architecture '%s'", arch_s ? arch_s : "");
        tripi_gguf_close(g);
        return NULL;
    }

    TriPiBertConfig cfg;
    tripi_bert_config_init(&cfg, arch);
    if (bert_resolve_gguf_tok_kind(g, cfg.tok_kind, arch_s,
                                   &cfg.tok_kind, err_buf, err_cap) != TRIPI_BERT_OK) {
        tripi_gguf_close(g);
        return NULL;
    }
    cfg.n_layers                = (int32_t)bert_kv_i64(bert_kv_arch(g, arch_s, "block_count"), 0);
    cfg.hidden_dim              = (int32_t)bert_kv_i64(bert_kv_arch(g, arch_s, "embedding_length"), 0);
    cfg.n_heads                 = (int32_t)bert_kv_i64(bert_kv_arch(g, arch_s, "attention.head_count"), 0);
    cfg.ffn_dim                 = (int32_t)bert_kv_i64(bert_kv_arch(g, arch_s, "feed_forward_length"), 0);
    cfg.max_position_embeddings = (int32_t)bert_kv_i64(bert_kv_arch(g, arch_s, "context_length"), 512);
    cfg.layer_norm_eps          = (float)bert_kv_f64(bert_kv_arch(g, arch_s, "attention.layer_norm_epsilon"),
                                                     (double)cfg.layer_norm_eps);

    const TriPiGgufTensor *t_emb = tripi_gguf_find_tensor(g, "token_embd.weight");
    const TriPiGgufTensor *t_pos = tripi_gguf_find_tensor(g, "position_embd.weight");
    const TriPiGgufTensor *t_typ = tripi_gguf_find_tensor(g, "token_types.weight");
    const TriPiGgufTensor *t_q0  = tripi_gguf_find_tensor(g, "blk.0.attn_q.weight");
    if (!t_emb || !t_pos || !t_q0) {
        set_err(err_buf, err_cap, "GGUF missing required BERT/XLM-R tensors (token_embd/position_embd/blk.0.attn_q)");
        tripi_gguf_close(g);
        return NULL;
    }
    cfg.vocab_size              = (int32_t)t_emb->dims[1];
    cfg.max_position_embeddings = (int32_t)t_pos->dims[1];
    cfg.type_vocab_size         = (t_typ && t_typ->ndims >= 2u) ? (int32_t)t_typ->dims[1] : 1;
    cfg.weight_dtype            = (TriPiBertWeightDtype)t_q0->ggml_type;

    /* Read tokenizer special IDs from GGUF if present */
    int64_t kv_cls = bert_kv_i64(tripi_gguf_find_kv(g, "tokenizer.ggml.cls_token_id"),
                                 bert_kv_i64(tripi_gguf_find_kv(g, "tokenizer.ggml.bos_token_id"), cfg.cls_id));
    int64_t kv_sep = bert_kv_i64(tripi_gguf_find_kv(g, "tokenizer.ggml.sep_token_id"),
                                 bert_kv_i64(tripi_gguf_find_kv(g, "tokenizer.ggml.eos_token_id"), cfg.sep_id));
    int64_t kv_pad = bert_kv_i64(tripi_gguf_find_kv(g, "tokenizer.ggml.padding_token_id"), cfg.pad_id);
    int64_t kv_unk = bert_kv_i64(tripi_gguf_find_kv(g, "tokenizer.ggml.unknown_token_id"), cfg.unk_id);
    cfg.cls_id = (int32_t)kv_cls;
    cfg.sep_id = (int32_t)kv_sep;
    cfg.pad_id = (int32_t)kv_pad;
    cfg.unk_id = (int32_t)kv_unk;
    /* llama.cpp GGUF converters typically remap position_embd to 0-based; honor explicit key if set */
    cfg.pos_offset = (int32_t)bert_kv_i64(bert_kv_arch(g, arch_s, "position_offset"), 0);

    /* Honor <arch>.attention.causal if present so causal GGUFs cannot silently open as bidirectional */
    const TriPiGgufKv *kv_causal = bert_kv_arch(g, arch_s, "attention.causal");
    if (kv_causal) {
        cfg.is_bidirectional = !bert_kv_bool(kv_causal, false);
    }

    if (tripi_bert_validate_config(&cfg, err_buf, err_cap) != TRIPI_BERT_OK) {
        tripi_gguf_close(g);
        return NULL;
    }

    TriPiBertEncoder *e = (TriPiBertEncoder *)calloc(1u, sizeof(TriPiBertEncoder));
    if (!e) { tripi_gguf_close(g); set_err(err_buf, err_cap, "OOM"); return NULL; }
    e->cfg          = cfg;
    e->owned_gguf   = g;
    e->owned_layers = (TriPiBertLayerWeights *)calloc((size_t)cfg.n_layers, sizeof(TriPiBertLayerWeights));
    if (!e->owned_layers) { tripi_bert_enc_destroy(e); set_err(err_buf, err_cap, "OOM"); return NULL; }
    e->w.layers     = e->owned_layers;

    if (!bind_gguf_mat(g, "token_embd.weight", cfg.vocab_size, cfg.hidden_dim, &e->w.token_embd, err_buf, err_cap) ||
        !bind_gguf_mat(g, "position_embd.weight", cfg.max_position_embeddings, cfg.hidden_dim, &e->w.pos_embd, err_buf, err_cap)) {
        tripi_bert_enc_destroy(e);
        return NULL;
    }
    if (t_typ && !bind_gguf_mat(g, "token_types.weight", cfg.type_vocab_size, cfg.hidden_dim, &e->w.type_embd, err_buf, err_cap)) {
        tripi_bert_enc_destroy(e);
        return NULL;
    }
    e->w.embd_norm_w = gguf_tensor_to_f32_copy(e, g, "token_embd_norm.weight", cfg.hidden_dim);
    e->w.embd_norm_b = gguf_tensor_to_f32_copy(e, g, "token_embd_norm.bias",   cfg.hidden_dim);

    const int32_t H = cfg.hidden_dim, FF = cfg.ffn_dim;
    for (int32_t l = 0; l < cfg.n_layers; l++) {
        TriPiBertLayerWeights *L = &e->owned_layers[l];
        char nm[96];
        snprintf(nm, sizeof(nm), "blk.%d.attn_q.weight", l);
        if (!bind_gguf_mat(g, nm, H, H, &L->wq, err_buf, err_cap)) { tripi_bert_enc_destroy(e); return NULL; }
        snprintf(nm, sizeof(nm), "blk.%d.attn_k.weight", l);
        if (!bind_gguf_mat(g, nm, H, H, &L->wk, err_buf, err_cap)) { tripi_bert_enc_destroy(e); return NULL; }
        snprintf(nm, sizeof(nm), "blk.%d.attn_v.weight", l);
        if (!bind_gguf_mat(g, nm, H, H, &L->wv, err_buf, err_cap)) { tripi_bert_enc_destroy(e); return NULL; }
        snprintf(nm, sizeof(nm), "blk.%d.attn_output.weight", l);
        if (!bind_gguf_mat(g, nm, H, H, &L->wo, err_buf, err_cap)) { tripi_bert_enc_destroy(e); return NULL; }
        snprintf(nm, sizeof(nm), "blk.%d.ffn_up.weight", l);
        if (!bind_gguf_mat(g, nm, FF, H, &L->w_up, err_buf, err_cap)) { tripi_bert_enc_destroy(e); return NULL; }
        snprintf(nm, sizeof(nm), "blk.%d.ffn_down.weight", l);
        if (!bind_gguf_mat(g, nm, H, FF, &L->w_down, err_buf, err_cap)) { tripi_bert_enc_destroy(e); return NULL; }

        snprintf(nm, sizeof(nm), "blk.%d.attn_q.bias", l);             L->bq          = gguf_tensor_to_f32_copy(e, g, nm, H);
        snprintf(nm, sizeof(nm), "blk.%d.attn_k.bias", l);             L->bk          = gguf_tensor_to_f32_copy(e, g, nm, H);
        snprintf(nm, sizeof(nm), "blk.%d.attn_v.bias", l);             L->bv          = gguf_tensor_to_f32_copy(e, g, nm, H);
        snprintf(nm, sizeof(nm), "blk.%d.attn_output.bias", l);        L->bo          = gguf_tensor_to_f32_copy(e, g, nm, H);
        snprintf(nm, sizeof(nm), "blk.%d.attn_output_norm.weight", l); L->attn_norm_w = gguf_tensor_to_f32_copy(e, g, nm, H);
        snprintf(nm, sizeof(nm), "blk.%d.attn_output_norm.bias", l);   L->attn_norm_b = gguf_tensor_to_f32_copy(e, g, nm, H);
        snprintf(nm, sizeof(nm), "blk.%d.ffn_up.bias", l);             L->b_up        = gguf_tensor_to_f32_copy(e, g, nm, FF);
        snprintf(nm, sizeof(nm), "blk.%d.ffn_down.bias", l);           L->b_down      = gguf_tensor_to_f32_copy(e, g, nm, H);
        snprintf(nm, sizeof(nm), "blk.%d.layer_output_norm.weight", l);L->ffn_norm_w  = gguf_tensor_to_f32_copy(e, g, nm, H);
        snprintf(nm, sizeof(nm), "blk.%d.layer_output_norm.bias", l);  L->ffn_norm_b  = gguf_tensor_to_f32_copy(e, g, nm, H);
    }

    char verr[128] = {0};
    e->owned_vocab = tripi_bert_vocab_from_gguf(g, cfg.tok_kind, cfg.lowercase, verr, sizeof(verr));
    return e;
}

void tripi_bert_enc_destroy(TriPiBertEncoder *enc) {
    if (!enc) return;
    if (enc->owned_exec && bert_executor_linked()) {
        tripi_executor_destroy(enc->owned_exec);
    }
    tripi_bert_vocab_destroy(enc->owned_vocab);
    for (size_t i = 0; i < enc->n_keep; i++) free(enc->keep_ptrs[i]);
    free(enc->keep_ptrs);
    free(enc->owned_layers);
    if (enc->owned_gguf) tripi_gguf_close(enc->owned_gguf);
    free(enc);
}

const TriPiBertConfig *tripi_bert_enc_config(const TriPiBertEncoder *enc) {
    return enc ? &enc->cfg : NULL;
}

const TriPiBertVocab *tripi_bert_enc_vocab(const TriPiBertEncoder *enc) {
    return enc ? enc->owned_vocab : NULL;
}

void tripi_bert_enc_caps(const TriPiBertEncoder *enc, TriPiBertCaps *out_caps) {
    tripi_bert_query_caps(enc ? &enc->cfg : NULL, out_caps);
}

int tripi_bert_enc_set_threads(TriPiBertEncoder *enc, int32_t n_threads) {
    if (!enc || n_threads < 0 || n_threads > 64) return -1;
    enc->cfg.n_threads = (n_threads <= 1) ? 1 : n_threads;
    bert_init_owned_executor(enc, enc->cfg.n_threads);
    return 0;
}

int tripi_bert_enc_set_executor(TriPiBertEncoder *enc, TriPiExecutor *borrowed_exec) {
    if (!enc) return -1;
    if (enc->owned_exec && bert_executor_linked()) {
        tripi_executor_destroy(enc->owned_exec);
        enc->owned_exec = NULL;
    }
    enc->exec = borrowed_exec;
    if (borrowed_exec && bert_executor_linked()) {
        enc->cfg.n_threads = tripi_executor_get_active_threads(borrowed_exec);
    } else if (!borrowed_exec) {
        enc->cfg.n_threads = 1;
    }
    return 0;
}

int32_t tripi_bert_enc_effective_threads(const TriPiBertEncoder *enc) {
    if (!enc) return 0;
    if (enc->exec && bert_executor_linked()) {
        int nt = tripi_executor_get_active_threads(enc->exec);
        return (nt > 1) ? (int32_t)nt : 1;
    }
    return 1;
}

/* ============================================================================
 * Genuine Unmasked Bidirectional Multi-Head Transformer Forward Pass
 * ============================================================================ */
TriPiBertStatus tripi_bert_enc_forward(
    const TriPiBertEncoder *enc,
    const TriPiBertPreparedSeq *seq,
    TriPiBertPooling pooling,
    bool l2_normalize,
    float *out_layer_hidden_opt,
    float *out_final_hidden_opt,
    float *out_pooled_opt,
    char *err_buf,
    size_t err_cap
) {
    if (!enc || !seq || !seq->token_ids || !seq->attention_mask || seq->seq_len <= 0) {
        set_err(err_buf, err_cap, "invalid encoder or prepared sequence");
        return TRIPI_BERT_ERR_INVALID_ARG;
    }
    const TriPiBertConfig *cfg = &enc->cfg;
    const int32_t S  = seq->seq_len;
    const int32_t H  = cfg->hidden_dim;
    const int32_t NH = cfg->n_heads;
    const int32_t HD = H / NH;
    const int32_t FF = cfg->ffn_dim;

    if (S > cfg->max_position_embeddings) {
        set_err(err_buf, err_cap, "seq_len=%d exceeds max_position_embeddings=%d",
                S, cfg->max_position_embeddings);
        return TRIPI_BERT_ERR_SEQ_TOO_LONG;
    }

    int32_t active_cnt = 0;
    for (int32_t t = 0; t < S; t++) {
        int32_t tid = seq->token_ids[t];
        int32_t pid = seq->position_ids ? seq->position_ids[t] : (cfg->pos_offset + t);
        int32_t sid = seq->token_type_ids ? seq->token_type_ids[t] : 0;
        if (tid < 0 || tid >= cfg->vocab_size) {
            set_err(err_buf, err_cap, "token_ids[%d]=%d out of vocab [0, %d)", t, tid, cfg->vocab_size);
            return TRIPI_BERT_ERR_BAD_TOKEN_ID;
        }
        if (pid < 0 || pid >= cfg->max_position_embeddings) {
            set_err(err_buf, err_cap, "position_ids[%d]=%d out of [0, %d)", t, pid, cfg->max_position_embeddings);
            return TRIPI_BERT_ERR_SEQ_TOO_LONG;
        }
        if (sid < 0 || sid >= cfg->type_vocab_size) {
            set_err(err_buf, err_cap, "token_type_ids[%d]=%d out of [0, %d)", t, sid, cfg->type_vocab_size);
            return TRIPI_BERT_ERR_BAD_TOKEN_ID;
        }
        if (seq->attention_mask[t] != 0u) active_cnt++;
    }
    if (active_cnt == 0) {
        set_err(err_buf, err_cap, "attention_mask has zero active tokens");
        return TRIPI_BERT_ERR_EMPTY_MASK;
    }

    /* Per-call scratch buffers (read-only on enc -> 100% thread-safe!) */
    size_t sh = (size_t)S * (size_t)H;
    float  *x        = (float  *)calloc(sh, sizeof(float));
    float  *q_buf    = (float  *)malloc(sh * sizeof(float));
    float  *k_buf    = (float  *)malloc(sh * sizeof(float));
    float  *v_buf    = (float  *)malloc(sh * sizeof(float));
    float  *ctx_buf  = (float  *)malloc(sh * sizeof(float));
    float  *h1_buf   = (float  *)malloc(sh * sizeof(float));
    float  *tmp_row  = (float  *)malloc((size_t)H * sizeof(float));
    float  *tmp_pos  = (float  *)malloc((size_t)H * sizeof(float));
    float  *tmp_typ  = (float  *)malloc((size_t)H * sizeof(float));
    float  *ff_mid   = (float  *)malloc((size_t)FF * sizeof(float));
    double *scores   = (double *)malloc((size_t)S * sizeof(double));
    double *probs    = (double *)malloc((size_t)S * sizeof(double));

    if (!x || !q_buf || !k_buf || !v_buf || !ctx_buf || !h1_buf ||
        !tmp_row || !tmp_pos || !tmp_typ || !ff_mid || !scores || !probs) {
        free(x); free(q_buf); free(k_buf); free(v_buf); free(ctx_buf); free(h1_buf);
        free(tmp_row); free(tmp_pos); free(tmp_typ); free(ff_mid); free(scores); free(probs);
        set_err(err_buf, err_cap, "OOM allocating BERT encoder forward scratch");
        return TRIPI_BERT_ERR_OOM;
    }

    /* 1. Token + Position + Segment Embeddings + Embedding LayerNorm */
    for (int32_t t = 0; t < S; t++) {
        int32_t tid = seq->token_ids[t];
        int32_t pid = seq->position_ids ? seq->position_ids[t] : (cfg->pos_offset + t);
        int32_t sid = seq->token_type_ids ? seq->token_type_ids[t] : 0;

        mat_dequant_row(&enc->w.token_embd, tid, tmp_row);
        mat_dequant_row(&enc->w.pos_embd, pid, tmp_pos);
        if (enc->w.type_embd.data) {
            mat_dequant_row(&enc->w.type_embd, sid, tmp_typ);
            for (int32_t d = 0; d < H; d++) tmp_row[d] += tmp_pos[d] + tmp_typ[d];
        } else {
            for (int32_t d = 0; d < H; d++) tmp_row[d] += tmp_pos[d];
        }

        float *xt = x + (size_t)t * (size_t)H;
        if (enc->w.embd_norm_w || enc->w.embd_norm_b) {
            layer_norm_f32(tmp_row, enc->w.embd_norm_w, enc->w.embd_norm_b, H, cfg->layer_norm_eps, xt);
        } else {
            memcpy(xt, tmp_row, (size_t)H * sizeof(float));
        }
    }

    const double inv_sqrt_hd = 1.0 / sqrt((double)HD);

    /* 2. Stacked Bidirectional Transformer Encoder Layers (Post-Norm) */
    TriPiExecutor *exec_opt = enc->exec;
    int32_t q8_max_c = (H > FF) ? H : FF;
    BertQ8Act q8_act = { NULL, NULL, NULL, 0 };
#if defined(__aarch64__) && defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
    if (cfg->weight_dtype == TRIPI_BERT_DTYPE_Q8_0 && (q8_max_c % 32) == 0) {
        q8_act.hi = (int8_t *)malloc((size_t)q8_max_c);
        q8_act.lo = (int8_t *)malloc((size_t)q8_max_c);
        q8_act.d  = (float  *)malloc((size_t)(q8_max_c / 32) * sizeof(float));
        if (!q8_act.hi || !q8_act.lo || !q8_act.d) {
            free(q8_act.hi); free(q8_act.lo); free(q8_act.d);
            q8_act.hi = NULL; q8_act.lo = NULL; q8_act.d = NULL;
        }
    }
#else
    (void)q8_max_c;
#endif

    for (int32_t l = 0; l < cfg->n_layers; l++) {
        const TriPiBertLayerWeights *L = &enc->w.layers[l];

        /* 2a. Q, K, V projections for all tokens (share Q8 activation quantization across Q/K/V) */
        for (int32_t t = 0; t < S; t++) {
            const float *xt = x + (size_t)t * (size_t)H;
            const BertQ8Act *qkv_act = NULL;
#if defined(__aarch64__) && defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
            if (q8_act.hi &&
                (L->wq.dtype == TRIPI_BERT_DTYPE_Q8_0 ||
                 L->wk.dtype == TRIPI_BERT_DTYPE_Q8_0 ||
                 L->wv.dtype == TRIPI_BERT_DTYPE_Q8_0)) {
                bert_quantize_x_split_q8_neon(xt, H, &q8_act);
                qkv_act = &q8_act;
            }
#endif
            matvec_linear_exec(exec_opt, &L->wq, L->bq, xt, qkv_act, q_buf + (size_t)t * (size_t)H);
            matvec_linear_exec(exec_opt, &L->wk, L->bk, xt, qkv_act, k_buf + (size_t)t * (size_t)H);
            matvec_linear_exec(exec_opt, &L->wv, L->bv, xt, qkv_act, v_buf + (size_t)t * (size_t)H);
        }

        /* 2b. TRUE UNMASKED BIDIRECTIONAL Multi-Head Self-Attention:
         *     Query i attends to EVERY key j in [0, S) where attention_mask[j] != 0
         *     (BOTH past j <= i AND future j > i). Padded keys (mask[j] == 0) receive -inf. */
        memset(ctx_buf, 0, sh * sizeof(float));
        for (int32_t h = 0; h < NH; h++) {
            const int32_t hoff = h * HD;
            for (int32_t i = 0; i < S; i++) {
                const float *qi = q_buf + (size_t)i * (size_t)H + hoff;
                double max_s = -INFINITY;
                for (int32_t j = 0; j < S; j++) {
                    if (seq->attention_mask[j] == 0u) {
                        scores[j] = -INFINITY;
                        continue;
                    }
                    const float *kj = k_buf + (size_t)j * (size_t)H + hoff;
                    double dot = 0.0;
                    for (int32_t d = 0; d < HD; d++) dot += (double)qi[d] * (double)kj[d];
                    double sc = dot * inv_sqrt_hd;
                    scores[j] = sc;
                    if (sc > max_s) max_s = sc;
                }

                double sum_exp = 0.0;
                for (int32_t j = 0; j < S; j++) {
                    if (seq->attention_mask[j] == 0u) {
                        probs[j] = 0.0;
                    } else {
                        double p = exp(scores[j] - max_s);
                        probs[j] = p;
                        sum_exp += p;
                    }
                }
                double inv_sum = (sum_exp > 0.0) ? (1.0 / sum_exp) : 0.0;
                float *ci = ctx_buf + (size_t)i * (size_t)H + hoff;
                for (int32_t d = 0; d < HD; d++) {
                    double acc = 0.0;
                    for (int32_t j = 0; j < S; j++) {
                        if (probs[j] == 0.0) continue;
                        const float *vj = v_buf + (size_t)j * (size_t)H + hoff;
                        acc += (probs[j] * inv_sum) * (double)vj[d];
                    }
                    ci[d] = (float)acc;
                }
            }
        }

        /* 2c. Output projection + residual + Post-Norm LayerNorm */
        for (int32_t t = 0; t < S; t++) {
            const float *xt  = x       + (size_t)t * (size_t)H;
            const float *ct  = ctx_buf + (size_t)t * (size_t)H;
            float       *h1t = h1_buf  + (size_t)t * (size_t)H;
            const BertQ8Act *o_act = NULL;
#if defined(__aarch64__) && defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
            if (q8_act.hi && L->wo.dtype == TRIPI_BERT_DTYPE_Q8_0) {
                bert_quantize_x_split_q8_neon(ct, H, &q8_act);
                o_act = &q8_act;
            }
#endif
            matvec_linear_exec(exec_opt, &L->wo, L->bo, ct, o_act, tmp_row);
            for (int32_t d = 0; d < H; d++) tmp_row[d] += xt[d];
            if (L->attn_norm_w || L->attn_norm_b) {
                layer_norm_f32(tmp_row, L->attn_norm_w, L->attn_norm_b, H, cfg->layer_norm_eps, h1t);
            } else {
                memcpy(h1t, tmp_row, (size_t)H * sizeof(float));
            }
        }

        /* 2d. FFN (Up -> GELU -> Down) + residual + Post-Norm LayerNorm */
        for (int32_t t = 0; t < S; t++) {
            const float *h1t = h1_buf + (size_t)t * (size_t)H;
            float       *xt  = x      + (size_t)t * (size_t)H;
            const BertQ8Act *up_act = NULL;
#if defined(__aarch64__) && defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
            if (q8_act.hi && L->w_up.dtype == TRIPI_BERT_DTYPE_Q8_0) {
                bert_quantize_x_split_q8_neon(h1t, H, &q8_act);
                up_act = &q8_act;
            }
#endif
            matvec_linear_exec(exec_opt, &L->w_up, L->b_up, h1t, up_act, ff_mid);
            for (int32_t f = 0; f < FF; f++) {
                ff_mid[f] = apply_gelu(ff_mid[f], cfg->gelu_mode);
            }
            const BertQ8Act *dn_act = NULL;
#if defined(__aarch64__) && defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
            if (q8_act.hi && L->w_down.dtype == TRIPI_BERT_DTYPE_Q8_0) {
                bert_quantize_x_split_q8_neon(ff_mid, FF, &q8_act);
                dn_act = &q8_act;
            }
#endif
            matvec_linear_exec(exec_opt, &L->w_down, L->b_down, ff_mid, dn_act, tmp_row);
            for (int32_t d = 0; d < H; d++) tmp_row[d] += h1t[d];
            if (L->ffn_norm_w || L->ffn_norm_b) {
                layer_norm_f32(tmp_row, L->ffn_norm_w, L->ffn_norm_b, H, cfg->layer_norm_eps, xt);
            } else {
                memcpy(xt, tmp_row, (size_t)H * sizeof(float));
            }
        }

        if (out_layer_hidden_opt) {
            memcpy(out_layer_hidden_opt + (size_t)l * sh, x, sh * sizeof(float));
        }
    }
    free(q8_act.hi);
    free(q8_act.lo);
    free(q8_act.d);

    if (out_final_hidden_opt) {
        memcpy(out_final_hidden_opt, x, sh * sizeof(float));
    }

    /* 3. Pooling (CLS / Attention-Masked Mean / Attention-Masked Max) + L2 Normalization */
    TriPiBertStatus st = TRIPI_BERT_OK;
    if (out_pooled_opt) {
        double *acc = (double *)calloc((size_t)H, sizeof(double));
        if (!acc) {
            set_err(err_buf, err_cap, "OOM allocating pooling buffer");
            st = TRIPI_BERT_ERR_OOM;
            goto cleanup;
        }
        if (pooling == TRIPI_BERT_POOL_CLS) {
            if (seq->attention_mask[0] == 0u) {
                free(acc);
                set_err(err_buf, err_cap, "token 0 masked out for CLS pooling");
                st = TRIPI_BERT_ERR_EMPTY_MASK;
                goto cleanup;
            }
            for (int32_t d = 0; d < H; d++) acc[d] = (double)x[d];
        } else if (pooling == TRIPI_BERT_POOL_MEAN) {
            for (int32_t t = 0; t < S; t++) {
                if (seq->attention_mask[t] == 0u) continue;
                const float *xt = x + (size_t)t * (size_t)H;
                for (int32_t d = 0; d < H; d++) acc[d] += (double)xt[d];
            }
            double inv = 1.0 / (double)active_cnt;
            for (int32_t d = 0; d < H; d++) acc[d] *= inv;
        } else if (pooling == TRIPI_BERT_POOL_MAX) {
            bool any = false;
            for (int32_t t = 0; t < S; t++) {
                if (seq->attention_mask[t] == 0u) continue;
                const float *xt = x + (size_t)t * (size_t)H;
                for (int32_t d = 0; d < H; d++) {
                    if (!any || (double)xt[d] > acc[d]) acc[d] = (double)xt[d];
                }
                any = true;
            }
        } else {
            free(acc);
            set_err(err_buf, err_cap, "unsupported pooling=%d", (int)pooling);
            st = TRIPI_BERT_ERR_INVALID_ARG;
            goto cleanup;
        }

        double ss = 0.0;
        for (int32_t d = 0; d < H; d++) {
            if (!isfinite(acc[d])) {
                free(acc);
                set_err(err_buf, err_cap, "non-finite pooled embedding at dim %d", d);
                st = TRIPI_BERT_ERR_DEGENERATE_NORM;
                goto cleanup;
            }
            ss += acc[d] * acc[d];
        }
        if (l2_normalize) {
            if (!isfinite(ss) || ss <= 1e-12) {
                free(acc);
                set_err(err_buf, err_cap, "degenerate/zero norm during L2 normalization (ss=%.3e)", ss);
                st = TRIPI_BERT_ERR_DEGENERATE_NORM;
                goto cleanup;
            }
            double inv_n = 1.0 / sqrt(ss);
            for (int32_t d = 0; d < H; d++) out_pooled_opt[d] = (float)(acc[d] * inv_n);
        } else {
            for (int32_t d = 0; d < H; d++) out_pooled_opt[d] = (float)acc[d];
        }
        free(acc);
    }

cleanup:
    free(x); free(q_buf); free(k_buf); free(v_buf); free(ctx_buf); free(h1_buf);
    free(tmp_row); free(tmp_pos); free(tmp_typ); free(ff_mid); free(scores); free(probs);
    return st;
}

/* Drop-in callback matching V2 TriPiEmbedBackendOps::forward_hidden */
int tripi_bert_enc_forward_hidden_cb(
    void *ctx,
    const int32_t *token_ids,
    const uint8_t *attention_mask_opt,
    int32_t n_tokens,
    bool want_all_hidden,
    float *out_hidden,
    char *err_buf,
    size_t err_cap
) {
    const TriPiBertEncoder *enc = (const TriPiBertEncoder *)ctx;
    if (!enc || !token_ids || n_tokens <= 0 || !out_hidden) {
        set_err(err_buf, err_cap, "invalid BERT backend callback args");
        return -1;
    }
    uint8_t *mask = (uint8_t *)malloc((size_t)n_tokens);
    int32_t *pids = (int32_t *)malloc((size_t)n_tokens * sizeof(int32_t));
    int32_t *sids = (int32_t *)calloc((size_t)n_tokens, sizeof(int32_t));
    if (!mask || !pids || !sids) {
        free(mask); free(pids); free(sids);
        set_err(err_buf, err_cap, "OOM in BERT backend callback");
        return -1;
    }
    int32_t active_pos = 0;
    for (int32_t t = 0; t < n_tokens; t++) {
        mask[t] = attention_mask_opt ? attention_mask_opt[t] : 1u;
        if (mask[t] != 0u) {
            pids[t] = enc->cfg.pos_offset + active_pos;
            active_pos++;
        } else {
            pids[t] = (enc->cfg.pos_offset > 0) ? enc->cfg.pad_id : t;
        }
    }

    TriPiBertPreparedSeq seq;
    seq.token_ids      = (int32_t *)token_ids; /* read-only in forward */
    seq.token_type_ids = sids;
    seq.position_ids   = pids;
    seq.attention_mask = mask;
    seq.seq_len        = n_tokens;
    seq.active_len     = active_pos;
    seq.truncated      = false;

    float *all_h = want_all_hidden ? out_hidden : (float *)malloc((size_t)n_tokens * (size_t)enc->cfg.hidden_dim * sizeof(float));
    if (!all_h) {
        free(mask); free(pids); free(sids);
        set_err(err_buf, err_cap, "OOM allocating hidden scratch");
        return -1;
    }

    TriPiBertStatus st = tripi_bert_enc_forward(
        enc, &seq, enc->cfg.default_pooling, false,
        NULL, all_h, NULL, err_buf, err_cap);
    if (st == TRIPI_BERT_OK && !want_all_hidden) {
        int32_t last_idx = n_tokens - 1;
        while (last_idx > 0 && mask[last_idx] == 0u) last_idx--;
        memcpy(out_hidden, all_h + (size_t)last_idx * (size_t)enc->cfg.hidden_dim,
               (size_t)enc->cfg.hidden_dim * sizeof(float));
    }

    if (!want_all_hidden) free(all_h);
    free(mask); free(pids); free(sids);
    return (st == TRIPI_BERT_OK) ? 0 : -1;
}
