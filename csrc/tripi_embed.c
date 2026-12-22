/*
 * tripi_embed.c - Genuine Contextual Embedding Runtime (V2).
 */
#define _GNU_SOURCE

#include "tripi_embed.h"

#include <ctype.h>
#include <errno.h>
#include <math.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* ============================================================================
 * Internal Helpers (Errors, Allocator, Time, GGUF KV Accessors)
 * ============================================================================ */
static void set_err(char *buf, size_t cap, const char *fmt, ...) {
    if (!buf || cap == 0u) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, cap, fmt, ap);
    va_end(ap);
}

static void *ctx_alloc(const TriPiEmbedAllocOps *a, size_t nbytes) {
    if (nbytes == 0u) nbytes = 1u;
    if (a && a->malloc_fn) return a->malloc_fn(nbytes, a->ctx);
    return malloc(nbytes);
}

static void *ctx_calloc(const TriPiEmbedAllocOps *a, size_t count, size_t elem_sz) {
    if (count > 0u && elem_sz > SIZE_MAX / count) return NULL;
    size_t total = count * elem_sz;
    void *p = ctx_alloc(a, total ? total : 1u);
    if (p && total > 0u) memset(p, 0, total);
    return p;
}

static void ctx_free(const TriPiEmbedAllocOps *a, void *ptr) {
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

/* GGUF KV readers using ONLY tripi_gguf_find_kv (keeps libtripi_engine.map minimal) */
static const TriPiGgufKv *kv_arch_find(const TriPiGguf *g, const char *arch, const char *suffix) {
    if (!g || !arch || !arch[0] || !suffix || !suffix[0]) return NULL;
    char key[192];
    int n = snprintf(key, sizeof(key), "%s.%s", arch, suffix);
    if (n <= 0 || (size_t)n >= sizeof(key)) return NULL;
    return tripi_gguf_find_kv(g, key);
}

static const char *kv_as_str(const TriPiGgufKv *kv, const char *def) {
    if (!kv || kv->vtype != TRIPI_GGUF_TYPE_STRING || !kv->v.str.data) return def;
    return kv->v.str.data;
}

static int64_t kv_as_i64(const TriPiGgufKv *kv, int64_t def) {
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
        case TRIPI_GGUF_TYPE_BOOL:   return kv->v.b ? 1 : 0;
        default:                     return def;
    }
}

static double kv_as_f64(const TriPiGgufKv *kv, double def) {
    if (!kv) return def;
    switch (kv->vtype) {
        case TRIPI_GGUF_TYPE_FLOAT32:
        case TRIPI_GGUF_TYPE_FLOAT64: return kv->v.f64;
        case TRIPI_GGUF_TYPE_UINT8:
        case TRIPI_GGUF_TYPE_UINT16:
        case TRIPI_GGUF_TYPE_UINT32:
        case TRIPI_GGUF_TYPE_UINT64:  return (double)kv->v.u64;
        case TRIPI_GGUF_TYPE_INT8:
        case TRIPI_GGUF_TYPE_INT16:
        case TRIPI_GGUF_TYPE_INT32:
        case TRIPI_GGUF_TYPE_INT64:   return (double)kv->v.i64;
        default:                      return def;
    }
}

static bool kv_as_bool(const TriPiGgufKv *kv, bool def) {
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

static int64_t kv_arr_at_i64(const TriPiGgufArray *arr, uint64_t idx) {
    if (!arr || idx >= arr->count || !arr->data.raw) return 0;
    switch (arr->elem_type) {
        case TRIPI_GGUF_TYPE_UINT8:  return (int64_t)arr->data.u8[idx];
        case TRIPI_GGUF_TYPE_INT8:   return (int64_t)arr->data.i8[idx];
        case TRIPI_GGUF_TYPE_UINT16: return (int64_t)arr->data.u16[idx];
        case TRIPI_GGUF_TYPE_INT16:  return (int64_t)arr->data.i16[idx];
        case TRIPI_GGUF_TYPE_UINT32: return (int64_t)arr->data.u32[idx];
        case TRIPI_GGUF_TYPE_INT32:  return (int64_t)arr->data.i32[idx];
        case TRIPI_GGUF_TYPE_UINT64: return (int64_t)arr->data.u64[idx];
        case TRIPI_GGUF_TYPE_INT64:  return arr->data.i64[idx];
        default:                     return 0;
    }
}

static const char *ggml_dtype_str(int32_t t) {
    switch (t) {
        case 0:   return "F32";
        case 1:   return "F16";
        case 2:   return "Q4_0";
        case 3:   return "Q4_1";
        case 6:   return "Q5_0";
        case 7:   return "Q5_1";
        case 8:   return "Q8_0";
        case 9:   return "Q8_1";
        case 10:  return "Q2_K";
        case 11:  return "Q3_K";
        case 12:  return "Q4_K";
        case 13:  return "Q5_K";
        case 14:  return "Q6_K";
        case 15:  return "Q8_K";
        case 20:  return "IQ4_NL";
        case 23:  return "IQ4_XS";
        case 30:  return "BF16";
        case 34:  return "TQ1_0";
        case 39:  return "MXFP4";
        default:  return "UNKNOWN";
    }
}

static bool str_contains_ci(const char *hay, const char *needle) {
    if (!hay || !needle || !needle[0]) return false;
    size_t nlen = strlen(needle);
    for (const char *p = hay; *p; p++) {
        size_t i = 0;
        while (i < nlen && p[i] &&
               tolower((unsigned char)p[i]) == tolower((unsigned char)needle[i])) {
            i++;
        }
        if (i == nlen) return true;
    }
    return false;
}

static void add_unique_dim(int32_t *dims, size_t *n_dims, int32_t d, int32_t max_d) {
    if (!dims || !n_dims || d <= 0 || d > max_d) return;
    if (*n_dims >= TRIPI_EMBED_MAX_ALLOWED_DIMS) return;
    for (size_t i = 0; i < *n_dims; i++) {
        if (dims[i] == d) return;
    }
    dims[(*n_dims)++] = d;
}

/* ============================================================================
 * Public Name Helpers & Instruction Formatter
 * ============================================================================ */
const char *tripi_embed_arch_kind_name(TriPiEmbedArchKind kind) {
    switch (kind) {
        case TRIPI_EMBED_ARCH_QWEN3:       return "qwen3";
        case TRIPI_EMBED_ARCH_QWEN2:       return "qwen2";
        case TRIPI_EMBED_ARCH_BERT:        return "bert";
        case TRIPI_EMBED_ARCH_NOMIC_BERT:  return "nomic-bert";
        case TRIPI_EMBED_ARCH_XLM_ROBERTA: return "xlm-roberta";
        case TRIPI_EMBED_ARCH_UNKNOWN:
        default:                           return "unknown";
    }
}

const char *tripi_embed_pooling_name(TriPiEmbedPooling pooling) {
    switch (pooling) {
        case TRIPI_EMBED_POOL_MEAN: return "mean";
        case TRIPI_EMBED_POOL_CLS:  return "cls";
        case TRIPI_EMBED_POOL_LAST: return "last_token";
        case TRIPI_EMBED_POOL_MAX:  return "max";
        case TRIPI_EMBED_POOL_RANK: return "rank";
        case TRIPI_EMBED_POOL_NONE:
        default:                    return "none";
    }
}

const char *tripi_embed_rope_type_name(TriPiEmbedRopeType rt) {
    switch (rt) {
        case TRIPI_EMBED_ROPE_NONE: return "none";
        case TRIPI_EMBED_ROPE_NORM: return "norm";
        case TRIPI_EMBED_ROPE_NEOX: return "neox";
        default:                    return "unknown";
    }
}

const char *tripi_embed_ctx_detail_name(TriPiEmbedCtxDetail d) {
    switch (d) {
        case TRIPI_EMBED_CTX_OK:                return "ok";
        case TRIPI_EMBED_CTX_ERR_INVALID_ARG:   return "invalid_argument";
        case TRIPI_EMBED_CTX_ERR_SENTINEL:      return "hidden_buffer_unwritten_sentinel";
        case TRIPI_EMBED_CTX_ERR_NONFINITE:     return "hidden_buffer_nonfinite";
        case TRIPI_EMBED_CTX_ERR_BACKEND:       return "backend_forward_failed";
        case TRIPI_EMBED_CTX_ERR_QUEUE_FULL:    return "embed_queue_full";
        case TRIPI_EMBED_CTX_ERR_CANCELLED:     return "request_cancelled";
        case TRIPI_EMBED_CTX_ERR_SHUTTING_DOWN: return "embed_owner_shutting_down";
        case TRIPI_EMBED_CTX_ERR_TIMEOUT:       return "request_timeout";
        default:                                return "internal_error";
    }
}

int tripi_embed_format_instruction(
    const char *template_opt,
    const char *instruction_opt,
    const char *query,
    char *out_buf,
    size_t out_cap
) {
    if (!query || !out_buf || out_cap == 0u) return -1;
    if (!instruction_opt || !instruction_opt[0]) {
        int n = snprintf(out_buf, out_cap, "%s", query);
        return (n < 0 || (size_t)n >= out_cap) ? -1 : n;
    }
    const char *tmpl = (template_opt && template_opt[0])
                     ? template_opt
                     : "Instruct: {task}\nQuery: {query}";

    /* Safe placeholder substitution for {task}/{instruction} and {query}/{text} */
    size_t out_len = 0u;
    size_t tlen = strlen(tmpl);
    bool substituted_query = false;
    for (size_t i = 0; i < tlen; ) {
        const char *rep = NULL;
        size_t adv = 0u;
        if (i + 6u <= tlen && memcmp(tmpl + i, "{task}", 6u) == 0) {
            rep = instruction_opt;
            adv = 6u;
        } else if (i + 13u <= tlen && memcmp(tmpl + i, "{instruction}", 13u) == 0) {
            rep = instruction_opt;
            adv = 13u;
        } else if (i + 7u <= tlen && memcmp(tmpl + i, "{query}", 7u) == 0) {
            rep = query;
            adv = 7u;
            substituted_query = true;
        } else if (i + 6u <= tlen && memcmp(tmpl + i, "{text}", 6u) == 0) {
            rep = query;
            adv = 6u;
            substituted_query = true;
        }
        if (rep) {
            size_t rlen = strlen(rep);
            if (rlen >= out_cap - out_len) return -1;
            memcpy(out_buf + out_len, rep, rlen);
            out_len += rlen;
            i += adv;
        } else {
            if (1u >= out_cap - out_len) return -1;
            out_buf[out_len++] = tmpl[i++];
        }
    }
    if (!substituted_query) {
        size_t qlen = strlen(query);
        if (qlen >= out_cap - out_len) return -1;
        memcpy(out_buf + out_len, query, qlen);
        out_len += qlen;
    }
    out_buf[out_len] = '\0';
    return (int)out_len;
}

/* ============================================================================
 * GGUF Contextual Embedding Architecture & Metadata Inspector
 * ============================================================================ */
static TriPiEmbedArchKind classify_arch(const char *arch) {
    if (!arch || !arch[0]) return TRIPI_EMBED_ARCH_UNKNOWN;
    if (strcmp(arch, "qwen3") == 0) return TRIPI_EMBED_ARCH_QWEN3;
    if (strcmp(arch, "qwen2") == 0) return TRIPI_EMBED_ARCH_QWEN2;
    if (strcmp(arch, "bert") == 0)  return TRIPI_EMBED_ARCH_BERT;
    if (strcmp(arch, "nomic-bert") == 0) return TRIPI_EMBED_ARCH_NOMIC_BERT;
    if (strcmp(arch, "xlm-roberta") == 0 || strcmp(arch, "roberta") == 0) {
        return TRIPI_EMBED_ARCH_XLM_ROBERTA;
    }
    return TRIPI_EMBED_ARCH_UNKNOWN;
}

static TriPiEmbedPooling parse_pooling_kv(const TriPiGgufKv *kv, bool *out_explicit) {
    if (out_explicit) *out_explicit = false;
    if (!kv) return TRIPI_EMBED_POOL_NONE;
    if (kv->vtype == TRIPI_GGUF_TYPE_STRING && kv->v.str.data) {
        if (out_explicit) *out_explicit = true;
        const char *s = kv->v.str.data;
        if (strcmp(s, "mean") == 0) return TRIPI_EMBED_POOL_MEAN;
        if (strcmp(s, "cls") == 0)  return TRIPI_EMBED_POOL_CLS;
        if (strcmp(s, "last") == 0 || strcmp(s, "last_token") == 0 || strcmp(s, "eos") == 0) {
            return TRIPI_EMBED_POOL_LAST;
        }
        if (strcmp(s, "max") == 0)  return TRIPI_EMBED_POOL_MAX;
        if (strcmp(s, "rank") == 0) return TRIPI_EMBED_POOL_RANK;
        return TRIPI_EMBED_POOL_NONE;
    }
    int64_t v = kv_as_i64(kv, -1);
    if (v >= 0) {
        if (out_explicit) *out_explicit = true;
        switch (v) {
            case 1:  return TRIPI_EMBED_POOL_MEAN;
            case 2:  return TRIPI_EMBED_POOL_CLS;
            case 3:  return TRIPI_EMBED_POOL_LAST;
            case 4:  return TRIPI_EMBED_POOL_RANK;
            default: return TRIPI_EMBED_POOL_NONE;
        }
    }
    return TRIPI_EMBED_POOL_NONE;
}

int tripi_embed_inspect_gguf(const TriPiGguf *g, TriPiEmbedModelMeta *out_meta) {
    if (!out_meta) return -1;
    memset(out_meta, 0, sizeof(*out_meta));
    out_meta->bos_id = -1;
    out_meta->eos_id = -1;
    out_meta->pad_id = -1;
    out_meta->cls_id = -1;
    out_meta->sep_id = -1;
    out_meta->embd_ggml_type   = -1;
    out_meta->weight_ggml_type = -1;
    out_meta->file_type        = -1;
    out_meta->hidden_state_verified = false; /* NEVER true from inspection alone! */

    if (!g) {
        set_err(out_meta->diagnostic, sizeof(out_meta->diagnostic), "NULL GGUF handle");
        return -1;
    }

    const char *arch = tripi_gguf_arch(g);
    if (!arch || !arch[0]) {
        set_err(out_meta->diagnostic, sizeof(out_meta->diagnostic),
                "missing general.architecture metadata");
        return -1;
    }
    snprintf(out_meta->arch_name, sizeof(out_meta->arch_name), "%s", arch);
    out_meta->arch_kind = classify_arch(arch);

    const char *gname = kv_as_str(tripi_gguf_find_kv(g, "general.name"), "");
    snprintf(out_meta->model_name, sizeof(out_meta->model_name), "%s", gname);

    if (out_meta->arch_kind == TRIPI_EMBED_ARCH_UNKNOWN) {
        set_err(out_meta->diagnostic, sizeof(out_meta->diagnostic),
                "unsupported contextual embedding architecture '%s' (supported: qwen3, qwen2, bert, nomic-bert, xlm-roberta)",
                arch);
        return -1;
    }

    /* Core geometry */
    out_meta->n_layers       = (int32_t)kv_as_i64(kv_arch_find(g, arch, "block_count"), 0);
    out_meta->hidden_dim     = (int32_t)kv_as_i64(kv_arch_find(g, arch, "embedding_length"), 0);
    out_meta->n_heads        = (int32_t)kv_as_i64(kv_arch_find(g, arch, "attention.head_count"), 0);
    out_meta->n_kv_heads     = (int32_t)kv_as_i64(kv_arch_find(g, arch, "attention.head_count_kv"),
                                                  out_meta->n_heads);
    int32_t def_hd           = (out_meta->n_heads > 0) ? (out_meta->hidden_dim / out_meta->n_heads) : 0;
    out_meta->head_dim       = (int32_t)kv_as_i64(kv_arch_find(g, arch, "attention.key_length"), def_hd);
    out_meta->ffn_dim        = (int32_t)kv_as_i64(kv_arch_find(g, arch, "feed_forward_length"), 0);
    out_meta->context_length = (int32_t)kv_as_i64(kv_arch_find(g, arch, "context_length"), 512);
    out_meta->file_type      = (int32_t)kv_as_i64(tripi_gguf_find_kv(g, "general.file_type"), -1);

    /* Architecture defaults for causality, RoPE, normalization, and pooling */
    bool arch_causal_def = (out_meta->arch_kind == TRIPI_EMBED_ARCH_QWEN3 ||
                            out_meta->arch_kind == TRIPI_EMBED_ARCH_QWEN2);
    const TriPiGgufKv *kv_causal = kv_arch_find(g, arch, "attention.causal");
    out_meta->is_causal = kv_causal ? kv_as_bool(kv_causal, arch_causal_def) : arch_causal_def;

    if (out_meta->arch_kind == TRIPI_EMBED_ARCH_BERT ||
        out_meta->arch_kind == TRIPI_EMBED_ARCH_XLM_ROBERTA) {
        if (out_meta->is_causal) {
            set_err(out_meta->diagnostic, sizeof(out_meta->diagnostic),
                    "encoder arch '%s' has invalid attention.causal=true (must be bidirectional)",
                    arch);
            return -1;
        }
        out_meta->rope_type      = TRIPI_EMBED_ROPE_NONE;
        out_meta->rope_freq_base = 0.0;
        out_meta->rope_dim       = 0;
        out_meta->uses_rms_norm  = false;
        out_meta->norm_eps       = kv_as_f64(kv_arch_find(g, arch, "attention.layer_norm_epsilon"), 1e-12);
    } else if (out_meta->arch_kind == TRIPI_EMBED_ARCH_NOMIC_BERT) {
        if (out_meta->is_causal) {
            set_err(out_meta->diagnostic, sizeof(out_meta->diagnostic),
                    "nomic-bert has invalid attention.causal=true (must be bidirectional)");
            return -1;
        }
        out_meta->rope_type      = TRIPI_EMBED_ROPE_NEOX;
        out_meta->rope_freq_base = kv_as_f64(kv_arch_find(g, arch, "rope.freq_base"), 1000.0);
        out_meta->rope_dim       = (int32_t)kv_as_i64(kv_arch_find(g, arch, "rope.dimension_count"),
                                                      out_meta->head_dim);
        out_meta->uses_rms_norm  = false;
        out_meta->norm_eps       = kv_as_f64(kv_arch_find(g, arch, "attention.layer_norm_epsilon"), 1e-12);
    } else {
        /* qwen3 / qwen2 causal contextual embedding models */
        out_meta->rope_type      = TRIPI_EMBED_ROPE_NEOX;
        out_meta->rope_freq_base = kv_as_f64(kv_arch_find(g, arch, "rope.freq_base"), 1000000.0);
        out_meta->rope_dim       = (int32_t)kv_as_i64(kv_arch_find(g, arch, "rope.dimension_count"),
                                                      out_meta->head_dim);
        out_meta->uses_rms_norm  = true;
        out_meta->norm_eps       = kv_as_f64(kv_arch_find(g, arch, "attention.layer_norm_rms_epsilon"), 1e-6);
    }

    /* Pooling policy */
    const TriPiGgufKv *kv_pool = kv_arch_find(g, arch, "pooling_type");
    if (!kv_pool) kv_pool = tripi_gguf_find_kv(g, "tripi.embed.pooling_type");
    out_meta->pooling = parse_pooling_kv(kv_pool, &out_meta->pooling_explicit);
    if (out_meta->pooling == TRIPI_EMBED_POOL_NONE) {
        if (out_meta->arch_kind == TRIPI_EMBED_ARCH_QWEN3 ||
            out_meta->arch_kind == TRIPI_EMBED_ARCH_QWEN2) {
            out_meta->pooling = TRIPI_EMBED_POOL_LAST;
        } else if (out_meta->arch_kind == TRIPI_EMBED_ARCH_XLM_ROBERTA) {
            out_meta->pooling = TRIPI_EMBED_POOL_CLS;
        } else {
            out_meta->pooling = TRIPI_EMBED_POOL_MEAN;
        }
    }
    if (out_meta->pooling == TRIPI_EMBED_POOL_RANK) {
        out_meta->is_reranker = true;
        set_err(out_meta->diagnostic, sizeof(out_meta->diagnostic),
                "model '%s' declares pooling_type=rank (reranker head, not a vector embedding model)",
                gname[0] ? gname : arch);
        return -1;
    }

    /* Tokenizer & BOS/EOS/PAD/CLS/SEP policy */
    out_meta->bos_id = (int32_t)kv_as_i64(tripi_gguf_find_kv(g, "tokenizer.ggml.bos_token_id"), -1);
    out_meta->eos_id = (int32_t)kv_as_i64(tripi_gguf_find_kv(g, "tokenizer.ggml.eos_token_id"), -1);
    out_meta->pad_id = (int32_t)kv_as_i64(tripi_gguf_find_kv(g, "tokenizer.ggml.padding_token_id"), -1);
    out_meta->cls_id = (int32_t)kv_as_i64(tripi_gguf_find_kv(g, "tokenizer.ggml.cls_token_id"), -1);
    out_meta->sep_id = (int32_t)kv_as_i64(tripi_gguf_find_kv(g, "tokenizer.ggml.sep_token_id"), -1);

    bool def_add_bos = (out_meta->arch_kind == TRIPI_EMBED_ARCH_BERT ||
                        out_meta->arch_kind == TRIPI_EMBED_ARCH_NOMIC_BERT ||
                        out_meta->arch_kind == TRIPI_EMBED_ARCH_XLM_ROBERTA);
    bool def_add_eos = (out_meta->arch_kind == TRIPI_EMBED_ARCH_QWEN3 ||
                        out_meta->arch_kind == TRIPI_EMBED_ARCH_QWEN2);
    out_meta->add_bos = kv_as_bool(tripi_gguf_find_kv(g, "tokenizer.ggml.add_bos_token"), def_add_bos);
    out_meta->add_eos = kv_as_bool(tripi_gguf_find_kv(g, "tokenizer.ggml.add_eos_token"), def_add_eos);
    out_meta->add_sep = kv_as_bool(tripi_gguf_find_kv(g, "tokenizer.ggml.add_sep_token"), def_add_bos);

    if (out_meta->is_causal && out_meta->pooling == TRIPI_EMBED_POOL_LAST) {
        out_meta->requires_eos_for_last_pool = out_meta->add_eos;
    }

    const TriPiGgufKv *kv_toks = tripi_gguf_find_kv(g, "tokenizer.ggml.tokens");
    if (kv_toks && kv_toks->vtype == TRIPI_GGUF_TYPE_ARRAY) {
        out_meta->vocab_size = (int32_t)kv_toks->v.arr.count;
    }

    /* Instruction prefix template inspection */
    const TriPiGgufKv *kv_tmpl = tripi_gguf_find_kv(g, "tripi.embed.instruction_template");
    if (!kv_tmpl) kv_tmpl = kv_arch_find(g, arch, "embed.instruction_template");
    if (!kv_tmpl) kv_tmpl = tripi_gguf_find_kv(g, "tokenizer.embed_template");
    if (!kv_tmpl) kv_tmpl = tripi_gguf_find_kv(g, "general.embed_instruction_prefix");
    if (kv_tmpl && kv_tmpl->vtype == TRIPI_GGUF_TYPE_STRING &&
        kv_tmpl->v.str.data && kv_tmpl->v.str.data[0]) {
        out_meta->has_instruction_template = true;
        snprintf(out_meta->instruction_template, sizeof(out_meta->instruction_template),
                 "%s", kv_tmpl->v.str.data);
    } else if (out_meta->arch_kind == TRIPI_EMBED_ARCH_QWEN3 &&
               str_contains_ci(out_meta->model_name, "embedding")) {
        out_meta->has_instruction_template = true;
        snprintf(out_meta->instruction_template, sizeof(out_meta->instruction_template),
                 "Instruct: {task}\nQuery: {query}");
    } else if (out_meta->arch_kind == TRIPI_EMBED_ARCH_NOMIC_BERT) {
        out_meta->has_instruction_template = true;
        snprintf(out_meta->instruction_template, sizeof(out_meta->instruction_template),
                 "{task}: {query}");
    }

    /* Tensor inspection (embedding table, layer 0 weights, Q/K norm, QKV bias, final norm) */
    const TriPiGgufTensor *t_emb = tripi_gguf_find_tensor(g, "token_embd.weight");
    if (t_emb && t_emb->ptr && t_emb->ndims >= 2u && t_emb->dims[0] > 0u && t_emb->dims[1] > 0u) {
        out_meta->has_token_embd = true;
        out_meta->embd_ggml_type = t_emb->ggml_type;
        snprintf(out_meta->embd_dtype_name, sizeof(out_meta->embd_dtype_name),
                 "%s", ggml_dtype_str(t_emb->ggml_type));
        if (out_meta->hidden_dim <= 0) out_meta->hidden_dim = (int32_t)t_emb->dims[0];
        if (out_meta->vocab_size <= 0) out_meta->vocab_size = (int32_t)t_emb->dims[1];
    }

    const TriPiGgufTensor *t_q   = tripi_gguf_find_tensor(g, "blk.0.attn_q.weight");
    const TriPiGgufTensor *t_qkv = tripi_gguf_find_tensor(g, "blk.0.attn_qkv.weight");
    const TriPiGgufTensor *t_w0  = t_q ? t_q : t_qkv;
    if (t_w0 && t_w0->ptr) {
        out_meta->has_layer0_weights = true;
        out_meta->weight_ggml_type   = t_w0->ggml_type;
        snprintf(out_meta->weight_dtype_name, sizeof(out_meta->weight_dtype_name),
                 "%s", ggml_dtype_str(t_w0->ggml_type));
    }

    out_meta->has_qk_norm = (tripi_gguf_find_tensor(g, "blk.0.attn_q_norm.weight") != NULL &&
                             tripi_gguf_find_tensor(g, "blk.0.attn_k_norm.weight") != NULL);
    out_meta->has_qkv_bias = (tripi_gguf_find_tensor(g, "blk.0.attn_q.bias") != NULL ||
                              tripi_gguf_find_tensor(g, "blk.0.attn_k.bias") != NULL ||
                              tripi_gguf_find_tensor(g, "blk.0.attn_v.bias") != NULL ||
                              tripi_gguf_find_tensor(g, "blk.0.attn_qkv.bias") != NULL);

    if (out_meta->is_causal) {
        out_meta->has_final_norm = (tripi_gguf_find_tensor(g, "output_norm.weight") != NULL);
    } else {
        if (out_meta->n_layers > 0) {
            char lname[64];
            snprintf(lname, sizeof(lname), "blk.%d.layer_output_norm.weight", out_meta->n_layers - 1);
            out_meta->has_final_norm = (tripi_gguf_find_tensor(g, lname) != NULL ||
                                        tripi_gguf_find_tensor(g, "output_norm.weight") != NULL);
        }
    }

    /* Matryoshka (MRL) capability metadata */
    const TriPiGgufKv *kv_mrl = tripi_gguf_find_kv(g, "tripi.embed.mrl_supported");
    if (!kv_mrl) kv_mrl = kv_arch_find(g, arch, "matryoshka");
    if (!kv_mrl) kv_mrl = tripi_gguf_find_kv(g, "general.matryoshka");
    out_meta->mrl_supported = kv_as_bool(kv_mrl, false);

    const TriPiGgufKv *kv_mmin = tripi_gguf_find_kv(g, "tripi.embed.mrl_min_dim");
    if (!kv_mmin) kv_mmin = kv_arch_find(g, arch, "matryoshka_min_dim");
    if (kv_mmin) {
        int64_t mv = kv_as_i64(kv_mmin, 0);
        if (mv > 0 && mv <= out_meta->hidden_dim) {
            out_meta->mrl_min_dim = (int32_t)mv;
        }
    }

    const TriPiGgufKv *kv_dims = tripi_gguf_find_kv(g, "tripi.embed.allowed_dims");
    if (!kv_dims) kv_dims = kv_arch_find(g, arch, "matryoshka_dims");
    if (kv_dims && kv_dims->vtype == TRIPI_GGUF_TYPE_ARRAY && out_meta->hidden_dim > 0) {
        for (uint64_t i = 0; i < kv_dims->v.arr.count; i++) {
            int64_t d = kv_arr_at_i64(&kv_dims->v.arr, i);
            if (d > 0 && d <= out_meta->hidden_dim) {
                add_unique_dim(out_meta->allowed_dims, &out_meta->n_allowed_dims,
                               (int32_t)d, out_meta->hidden_dim);
                if (d < out_meta->hidden_dim) out_meta->mrl_supported = true;
            }
        }
    }
    if (out_meta->hidden_dim > 0) {
        add_unique_dim(out_meta->allowed_dims, &out_meta->n_allowed_dims,
                       out_meta->hidden_dim, out_meta->hidden_dim);
    }

    /* Structural validation */
    if (out_meta->n_layers <= 0 || out_meta->n_layers > 256 ||
        out_meta->hidden_dim <= 0 || out_meta->hidden_dim > 65536 ||
        out_meta->n_heads <= 0 || out_meta->n_kv_heads <= 0 ||
        out_meta->head_dim <= 0 || (out_meta->n_heads % out_meta->n_kv_heads) != 0) {
        set_err(out_meta->diagnostic, sizeof(out_meta->diagnostic),
                "invalid transformer geometry for arch='%s' (L=%d H=%d NH=%d NKV=%d HD=%d)",
                arch, out_meta->n_layers, out_meta->hidden_dim, out_meta->n_heads,
                out_meta->n_kv_heads, out_meta->head_dim);
        return -1;
    }
    if (!out_meta->has_token_embd || !out_meta->has_layer0_weights) {
        set_err(out_meta->diagnostic, sizeof(out_meta->diagnostic),
                "GGUF missing required weights (token_embd=%d blk.0.attn_q/qkv=%d)",
                (int)out_meta->has_token_embd, (int)out_meta->has_layer0_weights);
        return -1;
    }
    if (out_meta->vocab_size <= 0) {
        set_err(out_meta->diagnostic, sizeof(out_meta->diagnostic), "invalid vocab_size=%d",
                out_meta->vocab_size);
        return -1;
    }
    if (!out_meta->has_final_norm) {
        set_err(out_meta->diagnostic, sizeof(out_meta->diagnostic),
                "missing final normalization tensor for arch='%s'", arch);
        return -1;
    }
    if (out_meta->arch_kind == TRIPI_EMBED_ARCH_QWEN2 && out_meta->has_qkv_bias) {
        set_err(out_meta->diagnostic, sizeof(out_meta->diagnostic),
                "qwen2 checkpoint contains QKV biases unsupported by dense_gqa loader");
        return -1;
    }
    if (out_meta->requires_eos_for_last_pool && out_meta->eos_id < 0) {
        set_err(out_meta->diagnostic, sizeof(out_meta->diagnostic),
                "last_token/eos pooling requires valid tokenizer.ggml.eos_token_id");
        return -1;
    }
    if (!isfinite(out_meta->norm_eps) || out_meta->norm_eps <= 0.0) {
        set_err(out_meta->diagnostic, sizeof(out_meta->diagnostic),
                "invalid normalization epsilon (%.3e)", out_meta->norm_eps);
        return -1;
    }

    out_meta->metadata_valid = true;
    set_err(out_meta->diagnostic, sizeof(out_meta->diagnostic),
            "metadata valid (arch=%s L=%d H=%d NH=%d NKV=%d HD=%d pool=%s qk_norm=%d mrl=%d); runtime sentinel probe still required",
            arch, out_meta->n_layers, out_meta->hidden_dim, out_meta->n_heads,
            out_meta->n_kv_heads, out_meta->head_dim,
            tripi_embed_pooling_name(out_meta->pooling),
            (int)out_meta->has_qk_norm, (int)out_meta->mrl_supported);
    return 0;
}

int tripi_embed_inspect_gguf_path(const char *gguf_path, TriPiEmbedModelMeta *out_meta) {
    if (!out_meta) return -1;
    memset(out_meta, 0, sizeof(*out_meta));
    if (!gguf_path || !gguf_path[0]) {
        set_err(out_meta->diagnostic, sizeof(out_meta->diagnostic), "empty gguf_path");
        return -1;
    }
    TriPiGguf *g = tripi_gguf_open(gguf_path);
    if (!g) {
        set_err(out_meta->diagnostic, sizeof(out_meta->diagnostic),
                "failed to open GGUF file: %s", gguf_path);
        return -1;
    }
    int rc = tripi_embed_inspect_gguf(g, out_meta);
    tripi_gguf_close(g);
    return rc;
}

/* ============================================================================
 * Hidden-Buffer Sentinel Verification (0x7FC0BEEF)
 * ============================================================================ */
void tripi_embed_fill_sentinel(float *buf, size_t count) {
    if (!buf || count == 0u) return;
    const uint32_t pat = TRIPI_EMBED_SENTINEL_U32;
    for (size_t i = 0; i < count; i++) {
        memcpy(&buf[i], &pat, sizeof(pat));
    }
}

bool tripi_embed_verify_sentinel(const float *buf, size_t count, TriPiEmbedSentinelReport *out_rep) {
    TriPiEmbedSentinelReport rep;
    memset(&rep, 0, sizeof(rep));
    if (!buf || count == 0u) {
        rep.ok = false;
        rep.unwritten_sentinel = true;
        if (out_rep) *out_rep = rep;
        return false;
    }
    bool first_recorded = false;
    for (size_t i = 0; i < count; i++) {
        uint32_t bits = 0u;
        memcpy(&bits, &buf[i], sizeof(bits));
        if (bits == TRIPI_EMBED_SENTINEL_U32) {
            if (!first_recorded) {
                rep.first_bad_index = i;
                first_recorded = true;
            }
            rep.unwritten_sentinel = true;
            rep.sentinel_count++;
        } else if (!isfinite(buf[i])) {
            if (!first_recorded) {
                rep.first_bad_index = i;
                first_recorded = true;
            }
            rep.nonfinite_value = true;
            rep.nonfinite_count++;
        }
    }
    rep.ok = (!rep.unwritten_sentinel && !rep.nonfinite_value);
    if (out_rep) *out_rep = rep;
    return rep.ok;
}

/* ============================================================================
 * Pooling + Matryoshka Reduced-Dim Truncation + L2 Re-Normalization
 * ============================================================================ */
TriPiEmbedStatus tripi_embed_pool_and_normalize(
    const float *hidden,
    int32_t n_tokens,
    int32_t hidden_dim,
    const uint8_t *attention_mask_opt,
    TriPiEmbedPooling pooling,
    bool single_row_last,
    int32_t out_dim,
    bool mrl_allowed,
    bool normalize,
    float *out_vec,
    char *err_buf,
    size_t err_cap
) {
    if (!hidden || !out_vec || n_tokens <= 0 || hidden_dim <= 0) {
        set_err(err_buf, err_cap, "invalid pooling arguments");
        return TRIPI_EMBED_ERR_INVALID_ARG;
    }
    if (out_dim <= 0 || out_dim > hidden_dim) {
        set_err(err_buf, err_cap, "requested out_dim=%d out of range [1, %d]", out_dim, hidden_dim);
        return TRIPI_EMBED_ERR_DIM_UNSUPPORTED;
    }
    if (out_dim < hidden_dim && !mrl_allowed) {
        set_err(err_buf, err_cap,
                "reduced dimensions=%d rejected: model does not declare Matryoshka (MRL) support (native=%d)",
                out_dim, hidden_dim);
        return TRIPI_EMBED_ERR_DIM_UNSUPPORTED;
    }

    double *pooled = (double *)calloc((size_t)hidden_dim, sizeof(double));
    if (!pooled) {
        set_err(err_buf, err_cap, "out of memory allocating pooling accumulator");
        return TRIPI_EMBED_ERR_OOM;
    }

    if (pooling == TRIPI_EMBED_POOL_LAST) {
        const float *row = NULL;
        if (single_row_last) {
            row = hidden;
        } else {
            int32_t last_idx = -1;
            if (attention_mask_opt) {
                for (int32_t t = n_tokens - 1; t >= 0; t--) {
                    if (attention_mask_opt[t] != 0u) { last_idx = t; break; }
                }
            } else {
                last_idx = n_tokens - 1;
            }
            if (last_idx < 0) {
                free(pooled);
                set_err(err_buf, err_cap, "attention mask has zero active tokens for last_token pooling");
                return TRIPI_EMBED_ERR_EMPTY_INPUT;
            }
            row = hidden + (size_t)last_idx * (size_t)hidden_dim;
        }
        for (int32_t d = 0; d < hidden_dim; d++) {
            if (!isfinite(row[d])) {
                free(pooled);
                set_err(err_buf, err_cap, "non-finite hidden value at dim %d", d);
                return TRIPI_EMBED_ERR_DEGENERATE_NORM;
            }
            pooled[d] = (double)row[d];
        }
    } else if (pooling == TRIPI_EMBED_POOL_CLS) {
        if (single_row_last) {
            free(pooled);
            set_err(err_buf, err_cap, "CLS pooling requires full sequence hidden states (not single_row_last)");
            return TRIPI_EMBED_ERR_INVALID_ARG;
        }
        if (attention_mask_opt && attention_mask_opt[0] == 0u) {
            free(pooled);
            set_err(err_buf, err_cap, "token 0 masked out for CLS pooling");
            return TRIPI_EMBED_ERR_EMPTY_INPUT;
        }
        for (int32_t d = 0; d < hidden_dim; d++) {
            if (!isfinite(hidden[d])) {
                free(pooled);
                set_err(err_buf, err_cap, "non-finite CLS hidden value at dim %d", d);
                return TRIPI_EMBED_ERR_DEGENERATE_NORM;
            }
            pooled[d] = (double)hidden[d];
        }
    } else if (pooling == TRIPI_EMBED_POOL_MEAN) {
        if (single_row_last) {
            free(pooled);
            set_err(err_buf, err_cap, "mean pooling requires all-token hidden states");
            return TRIPI_EMBED_ERR_INVALID_ARG;
        }
        int32_t active = 0;
        for (int32_t t = 0; t < n_tokens; t++) {
            if (attention_mask_opt && attention_mask_opt[t] == 0u) continue;
            const float *row = hidden + (size_t)t * (size_t)hidden_dim;
            for (int32_t d = 0; d < hidden_dim; d++) {
                if (!isfinite(row[d])) {
                    free(pooled);
                    set_err(err_buf, err_cap, "non-finite hidden value at token %d dim %d", t, d);
                    return TRIPI_EMBED_ERR_DEGENERATE_NORM;
                }
                pooled[d] += (double)row[d];
            }
            active++;
        }
        if (active <= 0) {
            free(pooled);
            set_err(err_buf, err_cap, "attention mask has zero active tokens for mean pooling");
            return TRIPI_EMBED_ERR_EMPTY_INPUT;
        }
        double inv = 1.0 / (double)active;
        for (int32_t d = 0; d < hidden_dim; d++) pooled[d] *= inv;
    } else if (pooling == TRIPI_EMBED_POOL_MAX) {
        if (single_row_last) {
            free(pooled);
            set_err(err_buf, err_cap, "max pooling requires all-token hidden states");
            return TRIPI_EMBED_ERR_INVALID_ARG;
        }
        bool any = false;
        for (int32_t t = 0; t < n_tokens; t++) {
            if (attention_mask_opt && attention_mask_opt[t] == 0u) continue;
            const float *row = hidden + (size_t)t * (size_t)hidden_dim;
            for (int32_t d = 0; d < hidden_dim; d++) {
                if (!isfinite(row[d])) {
                    free(pooled);
                    set_err(err_buf, err_cap, "non-finite hidden value at token %d dim %d", t, d);
                    return TRIPI_EMBED_ERR_DEGENERATE_NORM;
                }
                if (!any || (double)row[d] > pooled[d]) pooled[d] = (double)row[d];
            }
            any = true;
        }
        if (!any) {
            free(pooled);
            set_err(err_buf, err_cap, "attention mask has zero active tokens for max pooling");
            return TRIPI_EMBED_ERR_EMPTY_INPUT;
        }
    } else {
        free(pooled);
        set_err(err_buf, err_cap, "unsupported pooling mode (%d)", (int)pooling);
        return TRIPI_EMBED_ERR_INVALID_ARG;
    }

    /* Matryoshka truncation to pooled[0..out_dim-1] + L2 norm check & re-normalization */
    double ss = 0.0;
    for (int32_t d = 0; d < out_dim; d++) {
        if (!isfinite(pooled[d])) {
            free(pooled);
            set_err(err_buf, err_cap, "non-finite pooled coordinate at dim %d", d);
            return TRIPI_EMBED_ERR_DEGENERATE_NORM;
        }
        ss += pooled[d] * pooled[d];
    }
    if (!isfinite(ss) || ss <= 1e-12) {
        free(pooled);
        set_err(err_buf, err_cap, "degenerate or zero contextual vector norm (ss=%.3e)", ss);
        return TRIPI_EMBED_ERR_DEGENERATE_NORM;
    }

    double scale = normalize ? (1.0 / sqrt(ss)) : 1.0;
    if (!isfinite(scale)) {
        free(pooled);
        set_err(err_buf, err_cap, "non-finite normalization scale");
        return TRIPI_EMBED_ERR_DEGENERATE_NORM;
    }
    for (int32_t d = 0; d < out_dim; d++) {
        float v = (float)(pooled[d] * scale);
        if (!isfinite(v)) {
            free(pooled);
            set_err(err_buf, err_cap, "non-finite output float at dim %d", d);
            return TRIPI_EMBED_ERR_DEGENERATE_NORM;
        }
        out_vec[d] = v;
    }
    free(pooled);
    return TRIPI_EMBED_OK;
}

/* ============================================================================
 * Contextual Embedding Provider Lifecycle & Execution
 * ============================================================================ */
struct TriPiEmbedProvider {
    TriPiEmbedRole       role;
    char                 model_id[128];
    const TriPiTokenizer *tok;
    TriPiEmbedBackendOps ops;
    void                *backend_ctx;
    bool                 own_backend;
    TriPiEmbedModelMeta  meta;
    int32_t              default_dim;
    int32_t              max_tokens_per_input;
    size_t               max_inputs;
    size_t               max_total_tokens;
    size_t               max_input_bytes;
    size_t               max_total_bytes;
    size_t               max_output_floats;
    size_t               max_mem_bytes;
    TriPiEmbedAllocOps   alloc;
    bool                 hidden_verified;
};

void tripi_embed_config_init(TriPiEmbedConfig *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->meta.bos_id = -1;
    cfg->meta.eos_id = -1;
    cfg->meta.pad_id = -1;
    cfg->meta.cls_id = -1;
    cfg->meta.sep_id = -1;
}

static bool provider_dim_is_allowed_meta(const TriPiEmbedModelMeta *m, int32_t dim) {
    if (!m || dim <= 0 || dim > m->hidden_dim) return false;
    if (dim == m->hidden_dim) return true;
    if (!m->mrl_supported) return false;
    if (m->n_allowed_dims > 0u) {
        for (size_t i = 0; i < m->n_allowed_dims; i++) {
            if (m->allowed_dims[i] == dim) return true;
        }
        return false;
    }
    int32_t min_d = (m->mrl_min_dim > 0) ? m->mrl_min_dim : 1;
    return (dim >= min_d && dim <= m->hidden_dim);
}

TriPiEmbedProvider *tripi_embed_provider_create(
    const char *model_id,
    const TriPiTokenizer *tok_opt,
    const TriPiEmbedBackendOps *ops,
    void *backend_ctx,
    const TriPiEmbedConfig *cfg,
    char *err_buf,
    size_t err_cap
) {
    if (!model_id_valid(model_id)) {
        set_err(err_buf, err_cap, "contextual provider requires a valid explicit model_id");
        return NULL;
    }
    if (!ops || !ops->forward_hidden) {
        set_err(err_buf, err_cap, "contextual provider requires non-NULL forward_hidden callback");
        return NULL;
    }
    if (!cfg) {
        set_err(err_buf, err_cap, "contextual provider requires non-NULL config");
        return NULL;
    }
    const TriPiEmbedModelMeta *m = &cfg->meta;
    if (m->hidden_dim <= 0 || m->hidden_dim > 65536 || m->vocab_size <= 0) {
        set_err(err_buf, err_cap, "invalid contextual model geometry (H=%d vocab=%d)",
                m->hidden_dim, m->vocab_size);
        return NULL;
    }
    if (m->pooling != TRIPI_EMBED_POOL_LAST &&
        m->pooling != TRIPI_EMBED_POOL_MEAN &&
        m->pooling != TRIPI_EMBED_POOL_CLS &&
        m->pooling != TRIPI_EMBED_POOL_MAX) {
        set_err(err_buf, err_cap, "unsupported contextual pooling mode (%s)",
                tripi_embed_pooling_name(m->pooling));
        return NULL;
    }

    int32_t def_dim = (cfg->default_dim > 0) ? cfg->default_dim : m->hidden_dim;
    if (!provider_dim_is_allowed_meta(m, def_dim)) {
        set_err(err_buf, err_cap, "default_dim=%d not permitted by model MRL metadata (H=%d mrl=%d)",
                def_dim, m->hidden_dim, (int)m->mrl_supported);
        return NULL;
    }

    TriPiEmbedProvider *p = (TriPiEmbedProvider *)ctx_calloc(&cfg->alloc, 1u, sizeof(TriPiEmbedProvider));
    if (!p) {
        set_err(err_buf, err_cap, "out of memory allocating contextual embedding provider");
        return NULL;
    }

    p->role        = TRIPI_EMBED_ROLE_CONTEXTUAL;
    snprintf(p->model_id, sizeof(p->model_id), "%s", model_id);
    p->tok         = tok_opt;
    p->ops         = *ops;
    p->backend_ctx = backend_ctx;
    p->own_backend = cfg->own_backend;
    p->meta        = *m;
    p->meta.hidden_state_verified = false;
    p->default_dim = def_dim;

    int32_t mt = cfg->max_tokens_per_input;
    if (mt <= 0) {
        mt = (m->context_length > 0 && m->context_length < TRIPI_EMBED_CTX_DEFAULT_MAX_TOKENS)
           ? m->context_length : TRIPI_EMBED_CTX_DEFAULT_MAX_TOKENS;
    }
    if (mt > TRIPI_EMBED_CTX_HARD_MAX_TOKENS) mt = TRIPI_EMBED_CTX_HARD_MAX_TOKENS;
    if (m->context_length > 0 && mt > m->context_length) mt = m->context_length;
    p->max_tokens_per_input = mt;

    size_t mi = cfg->max_inputs ? cfg->max_inputs : TRIPI_EMBED_DEFAULT_MAX_INPUTS;
    if (mi > TRIPI_EMBED_HARD_MAX_INPUTS) mi = TRIPI_EMBED_HARD_MAX_INPUTS;
    p->max_inputs        = mi;
    p->max_total_tokens  = cfg->max_total_tokens  ? cfg->max_total_tokens  : TRIPI_EMBED_DEFAULT_MAX_TOTAL_TOKENS;
    p->max_input_bytes   = cfg->max_input_bytes   ? cfg->max_input_bytes   : TRIPI_EMBED_DEFAULT_MAX_INPUT_BYTES;
    p->max_total_bytes   = cfg->max_total_bytes   ? cfg->max_total_bytes   : TRIPI_EMBED_DEFAULT_MAX_TOTAL_BYTES;
    p->max_output_floats = cfg->max_output_floats ? cfg->max_output_floats : TRIPI_EMBED_DEFAULT_MAX_OUTPUT_FLOATS;
    p->max_mem_bytes     = cfg->max_mem_bytes     ? cfg->max_mem_bytes     : (64u * 1024u * 1024u);
    p->alloc             = cfg->alloc;
    p->hidden_verified   = false;

    if (cfg->probe_on_create) {
        TriPiEmbedSentinelReport srep;
        TriPiEmbedStatus pst = tripi_embed_provider_verify_sentinel_probe(p, &srep, err_buf, err_cap);
        if (pst != TRIPI_EMBED_OK) {
            /* Do NOT destroy caller's backend on failed create unless caller explicitly handed ownership
             * after creation; on create failure caller retains backend ownership. */
            p->own_backend = false;
            tripi_embed_provider_destroy(p);
            return NULL;
        }
    }
    return p;
}

void tripi_embed_provider_destroy(TriPiEmbedProvider *prov) {
    if (!prov) return;
    if (prov->own_backend && prov->ops.destroy && prov->backend_ctx) {
        prov->ops.destroy(prov->backend_ctx);
    }
    TriPiEmbedAllocOps a = prov->alloc;
    ctx_free(&a, prov);
}

TriPiEmbedRole tripi_embed_provider_role(const TriPiEmbedProvider *prov) {
    return prov ? prov->role : TRIPI_EMBED_ROLE_NONE;
}

const char *tripi_embed_provider_model_id(const TriPiEmbedProvider *prov) {
    return prov ? prov->model_id : "";
}

const TriPiEmbedModelMeta *tripi_embed_provider_meta(const TriPiEmbedProvider *prov) {
    return prov ? &prov->meta : NULL;
}

int32_t tripi_embed_provider_hidden_dim(const TriPiEmbedProvider *prov) {
    return prov ? prov->meta.hidden_dim : 0;
}

int32_t tripi_embed_provider_default_dim(const TriPiEmbedProvider *prov) {
    return prov ? prov->default_dim : 0;
}

bool tripi_embed_provider_dim_allowed(const TriPiEmbedProvider *prov, int32_t dim) {
    if (!prov) return false;
    return provider_dim_is_allowed_meta(&prov->meta, dim);
}

bool tripi_embed_provider_hidden_verified(const TriPiEmbedProvider *prov) {
    return prov ? prov->hidden_verified : false;
}

TriPiEmbedStatus tripi_embed_provider_verify_sentinel_probe(
    TriPiEmbedProvider *prov,
    TriPiEmbedSentinelReport *out_rep_opt,
    char *err_buf,
    size_t err_cap
) {
    if (!prov || !prov->ops.forward_hidden) {
        set_err(err_buf, err_cap, "invalid contextual provider");
        return TRIPI_EMBED_ERR_INVALID_ARG;
    }
    bool want_all = (prov->meta.pooling != TRIPI_EMBED_POOL_LAST);
    int32_t probe_ids[2];
    int32_t n_probe = 1;
    if (prov->meta.bos_id >= 0 && prov->meta.bos_id < prov->meta.vocab_size) {
        probe_ids[0] = prov->meta.bos_id;
    } else if (prov->meta.eos_id >= 0 && prov->meta.eos_id < prov->meta.vocab_size) {
        probe_ids[0] = prov->meta.eos_id;
    } else {
        probe_ids[0] = (prov->meta.vocab_size > 1) ? 1 : 0;
    }
    if (prov->meta.add_eos && prov->meta.eos_id >= 0 &&
        prov->meta.eos_id < prov->meta.vocab_size && probe_ids[0] != prov->meta.eos_id) {
        probe_ids[1] = prov->meta.eos_id;
        n_probe = 2;
    }
    uint8_t mask[2] = { 1u, 1u };

    size_t n_elems = (want_all ? (size_t)n_probe : 1u) * (size_t)prov->meta.hidden_dim;
    float *hbuf = (float *)ctx_alloc(&prov->alloc, n_elems * sizeof(float));
    if (!hbuf) {
        set_err(err_buf, err_cap, "out of memory allocating hidden sentinel probe buffer");
        return TRIPI_EMBED_ERR_OOM;
    }
    /* Pre-fill EVERY element with 0x7FC0BEEF before invoking backend forward! */
    tripi_embed_fill_sentinel(hbuf, n_elems);

    if (prov->ops.reset) prov->ops.reset(prov->backend_ctx);
    char berr[192] = {0};
    int rc = prov->ops.forward_hidden(prov->backend_ctx, probe_ids, mask, n_probe,
                                      want_all, hbuf, berr, sizeof(berr));
    if (rc != 0) {
        ctx_free(&prov->alloc, hbuf);
        prov->hidden_verified = false;
        prov->meta.hidden_state_verified = false;
        set_err(err_buf, err_cap, "hidden sentinel probe backend failed: %s",
                berr[0] ? berr : "forward_hidden error");
        return TRIPI_EMBED_ERR_MISSING_MATRIX;
    }

    TriPiEmbedSentinelReport rep;
    bool ok = tripi_embed_verify_sentinel(hbuf, n_elems, &rep);
    ctx_free(&prov->alloc, hbuf);
    if (out_rep_opt) *out_rep_opt = rep;

    if (!ok) {
        prov->hidden_verified = false;
        prov->meta.hidden_state_verified = false;
        if (rep.unwritten_sentinel) {
            uint64_t caps = prov->ops.query_caps ? prov->ops.query_caps(prov->backend_ctx) : 0ULL;
            set_err(err_buf, err_cap,
                    "hidden-buffer sentinel verification FAILED: %zu/%zu floats retained 0x7FC0BEEF "
                    "(first idx=%zu; TRIPI_CAP_LOGITS=%d does not prove hidden-state support)",
                    rep.sentinel_count, n_elems, rep.first_bad_index,
                    (caps & TRIPI_CAP_LOGITS) ? 1 : 0);
            return TRIPI_EMBED_ERR_MISSING_MATRIX;
        }
        set_err(err_buf, err_cap,
                "hidden-buffer sentinel verification FAILED: %zu non-finite floats (first idx=%zu)",
                rep.nonfinite_count, rep.first_bad_index);
        return TRIPI_EMBED_ERR_DEGENERATE_NORM;
    }

    prov->hidden_verified = true;
    prov->meta.hidden_state_verified = true;
    return TRIPI_EMBED_OK;
}

TriPiEmbedStatus tripi_embed_provider_encode(
    TriPiEmbedProvider *prov,
    const TriPiEmbedRequest *req,
    TriPiEmbedCancelFn cancel_fn,
    void *cancel_ctx,
    TriPiEmbedResponse *out_resp,
    TriPiEmbedCtxDetail *out_detail_opt,
    char *err_buf,
    size_t err_cap
) {
    if (out_detail_opt) *out_detail_opt = TRIPI_EMBED_CTX_OK;
    if (!out_resp) {
        if (out_detail_opt) *out_detail_opt = TRIPI_EMBED_CTX_ERR_INVALID_ARG;
        set_err(err_buf, err_cap, "out_resp is NULL");
        return TRIPI_EMBED_ERR_INVALID_ARG;
    }
    memset(out_resp, 0, sizeof(*out_resp));

    if (!prov) {
        set_err(err_buf, err_cap, "this model does not support embeddings");
        return TRIPI_EMBED_ERR_UNSUPPORTED_MODEL;
    }
    if (!req) {
        if (out_detail_opt) *out_detail_opt = TRIPI_EMBED_CTX_ERR_INVALID_ARG;
        set_err(err_buf, err_cap, "request is NULL");
        return TRIPI_EMBED_ERR_INVALID_ARG;
    }
    if (prov->role != TRIPI_EMBED_ROLE_CONTEXTUAL) {
        set_err(err_buf, err_cap, "provider does not expose contextual embedding role");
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
    if (req->dimensions < 0 || !tripi_embed_provider_dim_allowed(prov, out_dim)) {
        set_err(err_buf, err_cap,
                "requested dimensions %d unsupported (native=%d, mrl_supported=%s)",
                req->dimensions, prov->meta.hidden_dim,
                prov->meta.mrl_supported ? "true" : "false");
        return TRIPI_EMBED_ERR_DIM_UNSUPPORTED;
    }

    int32_t max_tok = (req->max_tokens > 0) ? req->max_tokens : prov->max_tokens_per_input;
    if (req->max_tokens < 0 || max_tok > prov->max_tokens_per_input) {
        set_err(err_buf, err_cap, "max_tokens %d exceeds contextual limit %d",
                req->max_tokens, prov->max_tokens_per_input);
        return TRIPI_EMBED_ERR_INVALID_ARG;
    }

    /* Validate output element product & memory budget BEFORE allocating */
    if (req->n_inputs > SIZE_MAX / (size_t)out_dim) {
        set_err(err_buf, err_cap, "output element count overflow");
        return TRIPI_EMBED_ERR_BUDGET_EXCEEDED;
    }
    size_t out_floats = req->n_inputs * (size_t)out_dim;
    if (out_floats > prov->max_output_floats || out_floats > SIZE_MAX / sizeof(float)) {
        set_err(err_buf, err_cap, "output element count %zu exceeds limit %zu",
                out_floats, prov->max_output_floats);
        return TRIPI_EMBED_ERR_BUDGET_EXCEEDED;
    }
    bool want_all_hidden = (prov->meta.pooling != TRIPI_EMBED_POOL_LAST);
    size_t hidden_rows_cap = want_all_hidden ? (size_t)max_tok : 1u;
    if (hidden_rows_cap > SIZE_MAX / (size_t)prov->meta.hidden_dim) {
        set_err(err_buf, err_cap, "hidden scratch overflow");
        return TRIPI_EMBED_ERR_BUDGET_EXCEEDED;
    }
    size_t hidden_elems_cap = hidden_rows_cap * (size_t)prov->meta.hidden_dim;
    if (hidden_elems_cap > SIZE_MAX / sizeof(float)) {
        set_err(err_buf, err_cap, "hidden scratch byte overflow");
        return TRIPI_EMBED_ERR_BUDGET_EXCEEDED;
    }
    size_t est_bytes = out_floats * sizeof(float)
                     + hidden_elems_cap * sizeof(float)
                     + req->n_inputs * (2u * sizeof(int32_t) + sizeof(uint8_t));
    if (est_bytes > prov->max_mem_bytes) {
        set_err(err_buf, err_cap, "request memory estimate (%zu B) exceeds budget (%zu B)",
                est_bytes, prov->max_mem_bytes);
        return TRIPI_EMBED_ERR_BUDGET_EXCEEDED;
    }

    /* Validate aggregate input bytes & token bounds up front */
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

    TriPiEmbedStatus    st     = TRIPI_EMBED_OK;
    TriPiEmbedCtxDetail detail = TRIPI_EMBED_CTX_OK;
    float   *vectors       = (float   *)ctx_calloc(&prov->alloc, out_floats, sizeof(float));
    int32_t *prompt_tokens = (int32_t *)ctx_calloc(&prov->alloc, req->n_inputs, sizeof(int32_t));
    int32_t *used_tokens   = (int32_t *)ctx_calloc(&prov->alloc, req->n_inputs, sizeof(int32_t));
    uint8_t *truncated     = (uint8_t *)ctx_calloc(&prov->alloc, req->n_inputs, sizeof(uint8_t));
    float   *hidden_buf    = (float   *)ctx_alloc(&prov->alloc, hidden_elems_cap * sizeof(float));
    int32_t *seq_ids       = (int32_t *)ctx_alloc(&prov->alloc, (size_t)max_tok * sizeof(int32_t));
    uint8_t *seq_mask      = (uint8_t *)ctx_alloc(&prov->alloc, (size_t)max_tok * sizeof(uint8_t));
    int32_t *tok_ids_owned = NULL;

    if (!vectors || !prompt_tokens || !used_tokens || !truncated ||
        !hidden_buf || !seq_ids || !seq_mask) {
        set_err(err_buf, err_cap, "out of memory during contextual embedding");
        st = TRIPI_EMBED_ERR_OOM;
        goto fail;
    }

    int64_t total_prompt = 0;
    int64_t total_used   = 0;

    for (size_t i = 0; i < req->n_inputs; i++) {
        if (cancel_fn && cancel_fn(cancel_ctx)) {
            set_err(err_buf, err_cap, "contextual embedding cancelled before input[%zu]", i);
            detail = TRIPI_EMBED_CTX_ERR_CANCELLED;
            st     = TRIPI_EMBED_ERR_INVALID_ARG;
            goto fail;
        }

        const TriPiEmbedInput *in = &req->inputs[i];
        const int32_t *raw_ids = NULL;
        size_t raw_n = 0u;

        free(tok_ids_owned);
        tok_ids_owned = NULL;

        if (in->kind == TRIPI_EMBED_INPUT_TEXT) {
            if (!prov->tok) {
                set_err(err_buf, err_cap, "tokenizer unavailable for text input[%zu]", i);
                st = TRIPI_EMBED_ERR_TOKENIZE;
                goto fail;
            }
            int add_bos_arg = prov->meta.add_bos ? 1 : 0;
            int32_t nt = tripi_tok_encode(prov->tok, in->text, in->text_len,
                                          add_bos_arg, false, &tok_ids_owned);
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
            raw_ids = tok_ids_owned;
            raw_n   = (size_t)nt;
        } else {
            raw_ids = in->token_ids;
            raw_n   = in->n_tokens;
        }

        /* Strictly validate EVERY token ID BEFORE truncation */
        for (size_t r = 0; r < raw_n; r++) {
            if (raw_ids[r] < 0 || raw_ids[r] >= prov->meta.vocab_size) {
                set_err(err_buf, err_cap, "input[%zu] token_id[%zu]=%d out of range [0, %d)",
                        i, r, raw_ids[r], prov->meta.vocab_size);
                st = TRIPI_EMBED_ERR_INVALID_TOKEN_ID;
                goto fail;
            }
        }

        /* Account for appended EOS on text inputs when add_eos policy is active */
        bool need_append_eos = (in->kind == TRIPI_EMBED_INPUT_TEXT &&
                                prov->meta.add_eos &&
                                prov->meta.eos_id >= 0 &&
                                prov->meta.eos_id < prov->meta.vocab_size &&
                                raw_ids[raw_n - 1u] != prov->meta.eos_id);
        size_t logical_n = raw_n + (need_append_eos ? 1u : 0u);

        if ((size_t)total_prompt > prov->max_total_tokens ||
            logical_n > prov->max_total_tokens - (size_t)total_prompt) {
            set_err(err_buf, err_cap, "total token count exceeds budget (%zu)",
                    prov->max_total_tokens);
            st = TRIPI_EMBED_ERR_BUDGET_EXCEEDED;
            goto fail;
        }

        bool is_trunc = false;
        size_t use_n = logical_n;
        if (use_n > (size_t)max_tok) {
            if (req->truncation == TRIPI_EMBED_TRUNC_REJECT) {
                set_err(err_buf, err_cap, "input[%zu] has %zu tokens (exceeds max_tokens=%d)",
                        i, logical_n, max_tok);
                st = TRIPI_EMBED_ERR_TOO_LONG;
                goto fail;
            }
            use_n = (size_t)max_tok;
            is_trunc = true;
        }

        if (need_append_eos) {
            if (use_n == 1u) {
                seq_ids[0] = prov->meta.eos_id;
            } else {
                size_t copy_n = (use_n - 1u < raw_n) ? (use_n - 1u) : raw_n;
                memcpy(seq_ids, raw_ids, copy_n * sizeof(int32_t));
                seq_ids[copy_n] = prov->meta.eos_id;
                use_n = copy_n + 1u;
            }
        } else {
            memcpy(seq_ids, raw_ids, use_n * sizeof(int32_t));
        }
        memset(seq_mask, 1u, use_n);
        size_t active_tokens = use_n;
        if (prov->meta.pad_id >= 0 && in->kind == TRIPI_EMBED_INPUT_TOKENS) {
            active_tokens = 0u;
            for (size_t r = 0; r < use_n; r++) {
                if (seq_ids[r] == prov->meta.pad_id) {
                    seq_mask[r] = 0u;
                } else {
                    active_tokens++;
                }
            }
        }
        if (active_tokens == 0u) {
            set_err(err_buf, err_cap, "input[%zu] contains only padding tokens (0 active tokens)", i);
            st = TRIPI_EMBED_ERR_EMPTY_INPUT;
            goto fail;
        }
        if (prov->meta.pooling == TRIPI_EMBED_POOL_CLS && seq_mask[0] == 0u) {
            set_err(err_buf, err_cap, "input[%zu] token 0 is masked as pad for CLS pooling", i);
            st = TRIPI_EMBED_ERR_EMPTY_INPUT;
            goto fail;
        }

        size_t hidden_elems = (want_all_hidden ? use_n : 1u) * (size_t)prov->meta.hidden_dim;
        /* CRITICAL V2 INVARIANT: pre-fill output hidden buffer with 0x7FC0BEEF sentinel! */
        tripi_embed_fill_sentinel(hidden_buf, hidden_elems);

        if (prov->ops.reset) prov->ops.reset(prov->backend_ctx);
        char berr[192] = {0};
        int frc = prov->ops.forward_hidden(prov->backend_ctx, seq_ids, seq_mask, (int32_t)use_n,
                                           want_all_hidden, hidden_buf, berr, sizeof(berr));
        if (frc != 0) {
            set_err(err_buf, err_cap, "contextual backend forward failed on input[%zu]: %s",
                    i, berr[0] ? berr : "forward_hidden error");
            detail = TRIPI_EMBED_CTX_ERR_BACKEND;
            st     = TRIPI_EMBED_ERR_MISSING_MATRIX;
            goto fail;
        }

        /* CRITICAL V2 INVARIANT: verify EVERY float in every active hidden row was overwritten and finite!
         * When want_all_hidden==true, check every element of every active row (seq_mask[t]!=0) so
         * backends that skip trailing pad rows (e.g. TriPiEngine prefill_all_h on active prefix)
         * succeed while still catching any unwritten/partial/non-finite float in any active row. */
        TriPiEmbedSentinelReport srep;
        memset(&srep, 0, sizeof(srep));
        srep.ok = true;
        size_t checked_elems = 0u;
        if (!want_all_hidden) {
            checked_elems = (size_t)prov->meta.hidden_dim;
            (void)tripi_embed_verify_sentinel(hidden_buf, checked_elems, &srep);
        } else {
            bool first_bad_set = false;
            const size_t Hsz = (size_t)prov->meta.hidden_dim;
            for (size_t t = 0; t < use_n; t++) {
                if (seq_mask[t] == 0u) continue;
                TriPiEmbedSentinelReport rrep;
                if (!tripi_embed_verify_sentinel(hidden_buf + t * Hsz, Hsz, &rrep)) {
                    srep.ok = false;
                    if (!first_bad_set) {
                        srep.first_bad_index = t * Hsz + rrep.first_bad_index;
                        first_bad_set = true;
                    }
                    if (rrep.unwritten_sentinel) {
                        srep.unwritten_sentinel = true;
                        srep.sentinel_count    += rrep.sentinel_count;
                    }
                    if (rrep.nonfinite_value) {
                        srep.nonfinite_value = true;
                        srep.nonfinite_count += rrep.nonfinite_count;
                    }
                }
                checked_elems += Hsz;
            }
        }
        if (!srep.ok) {
            if (srep.unwritten_sentinel) {
                set_err(err_buf, err_cap,
                        "input[%zu] hidden buffer retained sentinel 0x7FC0BEEF (%zu/%zu unwritten, first idx=%zu)",
                        i, srep.sentinel_count, checked_elems, srep.first_bad_index);
                detail = TRIPI_EMBED_CTX_ERR_SENTINEL;
                st     = TRIPI_EMBED_ERR_MISSING_MATRIX;
            } else {
                set_err(err_buf, err_cap,
                        "input[%zu] hidden buffer contains %zu non-finite float(s) (first idx=%zu)",
                        i, srep.nonfinite_count, srep.first_bad_index);
                detail = TRIPI_EMBED_CTX_ERR_NONFINITE;
                st     = TRIPI_EMBED_ERR_DEGENERATE_NORM;
            }
            goto fail;
        }
        prov->hidden_verified = true;
        prov->meta.hidden_state_verified = true;

        float *dst = vectors + i * (size_t)out_dim;
        st = tripi_embed_pool_and_normalize(
            hidden_buf, (int32_t)use_n, prov->meta.hidden_dim,
            seq_mask, prov->meta.pooling, !want_all_hidden,
            out_dim, prov->meta.mrl_supported, req->normalize,
            dst, err_buf, err_cap
        );
        if (st != TRIPI_EMBED_OK) goto fail;

        prompt_tokens[i] = (int32_t)logical_n;
        used_tokens[i]   = (int32_t)use_n;
        truncated[i]     = is_trunc ? 1u : 0u;
        total_prompt    += (int64_t)logical_n;
        total_used      += (int64_t)use_n;
    }

    free(tok_ids_owned);
    ctx_free(&prov->alloc, hidden_buf);
    ctx_free(&prov->alloc, seq_ids);
    ctx_free(&prov->alloc, seq_mask);

    out_resp->role                = TRIPI_EMBED_ROLE_CONTEXTUAL;
    snprintf(out_resp->role_label, sizeof(out_resp->role_label), "%s",
             tripi_embed_role_name(TRIPI_EMBED_ROLE_CONTEXTUAL));
    snprintf(out_resp->model, sizeof(out_resp->model), "%s", prov->model_id);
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
    if (out_detail_opt) *out_detail_opt = TRIPI_EMBED_CTX_OK;
    return TRIPI_EMBED_OK;

fail:
    free(tok_ids_owned);
    ctx_free(&prov->alloc, hidden_buf);
    ctx_free(&prov->alloc, seq_ids);
    ctx_free(&prov->alloc, seq_mask);
    ctx_free(&prov->alloc, vectors);
    ctx_free(&prov->alloc, prompt_tokens);
    ctx_free(&prov->alloc, used_tokens);
    ctx_free(&prov->alloc, truncated);
    if (out_detail_opt) *out_detail_opt = detail;
    return st;
}

/* ============================================================================
 * Dedicated Single-Owner Worker (TriPiEmbedOwner)
 * ============================================================================ */
struct TriPiEmbedOwnerJob {
    pthread_mutex_t     mu;
    pthread_cond_t      cv;
    int                 refcount; /* guarded by job->mu */

    /* Deep-copied owned request payload */
    char               *owned_model;
    TriPiEmbedInput    *owned_inputs;
    char              **owned_texts;
    int32_t           **owned_tok_bufs;
    size_t              n_inputs;
    TriPiEmbedRequest   req;

    /* Queue linkage (guarded by owner->mu) */
    struct TriPiEmbedOwnerJob *prev;
    struct TriPiEmbedOwnerJob *next;
    bool                in_queue;
    uint64_t            seq_id;

    /* Cooperative cancellation (lock-free atomic read inside worker) */
    atomic_bool         cancel_flag;

    /* Terminal result (written once before done=true under job->mu) */
    bool                done;
    bool                resp_moved;
    TriPiEmbedStatus    status;
    TriPiEmbedCtxDetail detail;
    char                err_msg[256];
    TriPiEmbedResponse  resp;
};

struct TriPiEmbedOwner {
    TriPiEmbedProvider *prov;
    bool                own_provider;
    size_t              max_queue_depth;

    pthread_mutex_t     mu;
    pthread_cond_t      cv;
    pthread_t           worker;
    bool                worker_started;
    bool                worker_joined;
    bool                stopping;
    bool                drain_on_stop;

    TriPiEmbedOwnerJob *q_head;
    TriPiEmbedOwnerJob *q_tail;
    size_t              q_len;
    uint64_t            next_seq;
    TriPiEmbedOwnerJob *active_job;

    TriPiEmbedOwnerStats stats;
};

static bool job_cancel_check(void *ctx) {
    const TriPiEmbedOwnerJob *j = (const TriPiEmbedOwnerJob *)ctx;
    return j ? atomic_load_explicit(&j->cancel_flag, memory_order_acquire) : false;
}

static void job_free_payload(TriPiEmbedOwnerJob *job) {
    if (!job) return;
    free(job->owned_model);
    if (job->owned_texts) {
        for (size_t i = 0; i < job->n_inputs; i++) free(job->owned_texts[i]);
        free(job->owned_texts);
    }
    if (job->owned_tok_bufs) {
        for (size_t i = 0; i < job->n_inputs; i++) free(job->owned_tok_bufs[i]);
        free(job->owned_tok_bufs);
    }
    free(job->owned_inputs);
    job->owned_model    = NULL;
    job->owned_texts    = NULL;
    job->owned_tok_bufs = NULL;
    job->owned_inputs   = NULL;
    job->n_inputs       = 0u;
}

static void job_unref(TriPiEmbedOwnerJob *job) {
    if (!job) return;
    pthread_mutex_lock(&job->mu);
    int left = --job->refcount;
    pthread_mutex_unlock(&job->mu);
    if (left == 0) {
        if (!job->resp_moved) tripi_embed_response_free(&job->resp);
        job_free_payload(job);
        pthread_cond_destroy(&job->cv);
        pthread_mutex_destroy(&job->mu);
        free(job);
    }
}

static void job_complete(
    TriPiEmbedOwnerJob *job,
    TriPiEmbedStatus st,
    TriPiEmbedCtxDetail detail,
    const char *emsg,
    const TriPiEmbedResponse *resp_opt
) {
    pthread_mutex_lock(&job->mu);
    if (!job->done) {
        job->status = st;
        job->detail = detail;
        if (emsg && emsg[0]) {
            snprintf(job->err_msg, sizeof(job->err_msg), "%s", emsg);
        }
        if (st == TRIPI_EMBED_OK && resp_opt) {
            job->resp       = *resp_opt;
            job->resp_moved = false;
        }
        job->done = true;
        pthread_cond_broadcast(&job->cv);
    } else if (st == TRIPI_EMBED_OK && resp_opt) {
        TriPiEmbedResponse tmp = *resp_opt;
        tripi_embed_response_free(&tmp);
    }
    pthread_mutex_unlock(&job->mu);
}

static void owner_queue_unlink_locked(TriPiEmbedOwner *o, TriPiEmbedOwnerJob *job) {
    if (!job || !job->in_queue) return;
    if (job->prev) job->prev->next = job->next;
    else           o->q_head       = job->next;
    if (job->next) job->next->prev = job->prev;
    else           o->q_tail       = job->prev;
    job->prev     = NULL;
    job->next     = NULL;
    job->in_queue = false;
    if (o->q_len > 0u) o->q_len--;
    o->stats.current_queue_depth = o->q_len;
}

static void *owner_worker_main(void *arg) {
    TriPiEmbedOwner *o = (TriPiEmbedOwner *)arg;
    for (;;) {
        pthread_mutex_lock(&o->mu);
        while (!o->q_head && !o->stopping) {
            pthread_cond_wait(&o->cv, &o->mu);
        }
        if (!o->q_head && o->stopping) {
            pthread_mutex_unlock(&o->mu);
            break;
        }
        if (o->stopping && !o->drain_on_stop) {
            pthread_mutex_unlock(&o->mu);
            break;
        }

        TriPiEmbedOwnerJob *job = o->q_head;
        owner_queue_unlink_locked(o, job);
        o->active_job = job;
        pthread_mutex_unlock(&o->mu);

        /* Execute strictly on this single owner thread */
        TriPiEmbedResponse  resp;
        memset(&resp, 0, sizeof(resp));
        TriPiEmbedCtxDetail detail = TRIPI_EMBED_CTX_OK;
        char emsg[256] = {0};
        TriPiEmbedStatus st;

        if (atomic_load_explicit(&job->cancel_flag, memory_order_acquire)) {
            st     = TRIPI_EMBED_ERR_INVALID_ARG;
            detail = TRIPI_EMBED_CTX_ERR_CANCELLED;
            snprintf(emsg, sizeof(emsg), "request cancelled before execution");
        } else {
            st = tripi_embed_provider_encode(o->prov, &job->req,
                                             job_cancel_check, job,
                                             &resp, &detail, emsg, sizeof(emsg));
        }

        pthread_mutex_lock(&o->mu);
        o->active_job = NULL;
        if (st == TRIPI_EMBED_OK) {
            o->stats.completed++;
            o->stats.total_inputs_encoded += (uint64_t)resp.n_inputs;
        } else if (detail == TRIPI_EMBED_CTX_ERR_CANCELLED) {
            o->stats.cancelled++;
        } else {
            o->stats.failed++;
            if (detail == TRIPI_EMBED_CTX_ERR_SENTINEL) o->stats.sentinel_failures++;
        }
        pthread_mutex_unlock(&o->mu);

        job_complete(job, st, detail, emsg, (st == TRIPI_EMBED_OK) ? &resp : NULL);
        job_unref(job); /* drop owner's reference */
    }
    return NULL;
}

static int cond_init_monotonic(pthread_cond_t *cv) {
    pthread_condattr_t attr;
    if (pthread_condattr_init(&attr) != 0) return -1;
    (void)pthread_condattr_setclock(&attr, CLOCK_MONOTONIC);
    int rc = pthread_cond_init(cv, &attr);
    pthread_condattr_destroy(&attr);
    return rc;
}

TriPiEmbedOwner *tripi_embed_owner_create(
    TriPiEmbedProvider *prov,
    const TriPiEmbedOwnerConfig *cfg_opt,
    char *err_buf,
    size_t err_cap
) {
    if (!prov) {
        set_err(err_buf, err_cap, "TriPiEmbedOwner requires non-NULL provider");
        return NULL;
    }
    TriPiEmbedOwnerConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    if (cfg_opt) cfg = *cfg_opt;

    size_t mq = cfg.max_queue_depth ? cfg.max_queue_depth : 64u;
    if (mq > 1024u) mq = 1024u;

    TriPiEmbedOwner *o = (TriPiEmbedOwner *)calloc(1u, sizeof(TriPiEmbedOwner));
    if (!o) {
        set_err(err_buf, err_cap, "out of memory allocating TriPiEmbedOwner");
        return NULL;
    }
    o->prov            = prov;
    o->own_provider    = cfg.own_provider;
    o->max_queue_depth = mq;

    if (pthread_mutex_init(&o->mu, NULL) != 0) {
        free(o);
        set_err(err_buf, err_cap, "mutex init failed");
        return NULL;
    }
    if (cond_init_monotonic(&o->cv) != 0) {
        pthread_mutex_destroy(&o->mu);
        free(o);
        set_err(err_buf, err_cap, "cond init failed");
        return NULL;
    }

    if (pthread_create(&o->worker, NULL, owner_worker_main, o) != 0) {
        pthread_cond_destroy(&o->cv);
        pthread_mutex_destroy(&o->mu);
        free(o);
        set_err(err_buf, err_cap, "failed to start embed owner worker thread");
        return NULL;
    }
    o->worker_started = true;
    return o;
}

void tripi_embed_owner_shutdown(TriPiEmbedOwner *owner, bool drain) {
    if (!owner) return;

    TriPiEmbedOwnerJob *detached_head = NULL;
    pthread_mutex_lock(&owner->mu);
    if (!owner->stopping) {
        owner->stopping            = true;
        owner->drain_on_stop       = drain;
        owner->stats.shutting_down = true;
    } else if (!drain) {
        owner->drain_on_stop = false;
    }

    if (!owner->drain_on_stop) {
        /* Detach all waiting jobs cleanly and notify in-flight job to stop */
        while (owner->q_head) {
            TriPiEmbedOwnerJob *j = owner->q_head;
            owner_queue_unlink_locked(owner, j);
            atomic_store_explicit(&j->cancel_flag, true, memory_order_release);
            j->next       = detached_head;
            detached_head = j;
            owner->stats.cancelled++;
        }
        if (owner->active_job) {
            atomic_store_explicit(&owner->active_job->cancel_flag, true, memory_order_release);
        }
    }
    pthread_cond_broadcast(&owner->cv);
    bool should_join = (owner->worker_started && !owner->worker_joined);
    if (should_join) owner->worker_joined = true;
    pthread_mutex_unlock(&owner->mu);

    /* Complete detached jobs outside owner->mu */
    while (detached_head) {
        TriPiEmbedOwnerJob *j = detached_head;
        detached_head = j->next;
        j->next = NULL;
        job_complete(j, TRIPI_EMBED_ERR_INVALID_ARG, TRIPI_EMBED_CTX_ERR_SHUTTING_DOWN,
                     "embed owner shutting down", NULL);
        job_unref(j);
    }

    if (should_join) {
        pthread_join(owner->worker, NULL);
    }
}

void tripi_embed_owner_destroy(TriPiEmbedOwner *owner) {
    if (!owner) return;
    tripi_embed_owner_shutdown(owner, true);
    if (owner->own_provider && owner->prov) {
        tripi_embed_provider_destroy(owner->prov);
        owner->prov = NULL;
    }
    pthread_cond_destroy(&owner->cv);
    pthread_mutex_destroy(&owner->mu);
    free(owner);
}

void tripi_embed_owner_stats(const TriPiEmbedOwner *owner, TriPiEmbedOwnerStats *out_stats) {
    if (!out_stats) return;
    memset(out_stats, 0, sizeof(*out_stats));
    if (!owner) return;
    TriPiEmbedOwner *o = (TriPiEmbedOwner *)owner;
    pthread_mutex_lock(&o->mu);
    *out_stats = o->stats;
    pthread_mutex_unlock(&o->mu);
}

const TriPiEmbedProvider *tripi_embed_owner_provider(const TriPiEmbedOwner *owner) {
    return owner ? owner->prov : NULL;
}

static TriPiEmbedOwnerJob *job_clone_request(
    const TriPiEmbedRequest *req,
    char *err_buf,
    size_t err_cap
) {
    TriPiEmbedOwnerJob *job = (TriPiEmbedOwnerJob *)calloc(1u, sizeof(TriPiEmbedOwnerJob));
    if (!job) {
        set_err(err_buf, err_cap, "out of memory allocating embed job");
        return NULL;
    }
    if (pthread_mutex_init(&job->mu, NULL) != 0) {
        free(job);
        set_err(err_buf, err_cap, "job mutex init failed");
        return NULL;
    }
    if (cond_init_monotonic(&job->cv) != 0) {
        pthread_mutex_destroy(&job->mu);
        free(job);
        set_err(err_buf, err_cap, "job cond init failed");
        return NULL;
    }
    job->refcount = 2; /* 1 for caller, 1 for owner queue/worker */
    atomic_init(&job->cancel_flag, false);
    job->req = *req;
    job->req.model  = NULL;
    job->req.inputs = NULL;

    if (req->model && req->model[0]) {
        size_t mlen = strlen(req->model);
        job->owned_model = (char *)malloc(mlen + 1u);
        if (!job->owned_model) goto oom;
        memcpy(job->owned_model, req->model, mlen + 1u);
        job->req.model = job->owned_model;
    }

    job->n_inputs = req->n_inputs;
    if (req->n_inputs > 0u && req->inputs) {
        job->owned_inputs   = (TriPiEmbedInput *)calloc(req->n_inputs, sizeof(TriPiEmbedInput));
        job->owned_texts    = (char **)calloc(req->n_inputs, sizeof(char *));
        job->owned_tok_bufs = (int32_t **)calloc(req->n_inputs, sizeof(int32_t *));
        if (!job->owned_inputs || !job->owned_texts || !job->owned_tok_bufs) goto oom;

        for (size_t i = 0; i < req->n_inputs; i++) {
            const TriPiEmbedInput *src = &req->inputs[i];
            TriPiEmbedInput *dst = &job->owned_inputs[i];
            dst->kind = src->kind;
            if (src->kind == TRIPI_EMBED_INPUT_TEXT) {
                if (src->text && src->text_len > 0u) {
                    char *cp = (char *)malloc(src->text_len + 1u);
                    if (!cp) goto oom;
                    memcpy(cp, src->text, src->text_len);
                    cp[src->text_len] = '\0';
                    job->owned_texts[i] = cp;
                    dst->text     = cp;
                    dst->text_len = src->text_len;
                }
            } else if (src->kind == TRIPI_EMBED_INPUT_TOKENS) {
                if (src->token_ids && src->n_tokens > 0u) {
                    if (src->n_tokens > SIZE_MAX / sizeof(int32_t)) goto oom;
                    int32_t *tp = (int32_t *)malloc(src->n_tokens * sizeof(int32_t));
                    if (!tp) goto oom;
                    memcpy(tp, src->token_ids, src->n_tokens * sizeof(int32_t));
                    job->owned_tok_bufs[i] = tp;
                    dst->token_ids = tp;
                    dst->n_tokens  = src->n_tokens;
                }
            }
        }
        job->req.inputs   = job->owned_inputs;
        job->req.n_inputs = req->n_inputs;
    }
    return job;

oom:
    job_free_payload(job);
    pthread_cond_destroy(&job->cv);
    pthread_mutex_destroy(&job->mu);
    free(job);
    set_err(err_buf, err_cap, "out of memory cloning embed request");
    return NULL;
}

TriPiEmbedCtxDetail tripi_embed_owner_submit(
    TriPiEmbedOwner *owner,
    const TriPiEmbedRequest *req,
    TriPiEmbedOwnerJob **out_job,
    char *err_buf,
    size_t err_cap
) {
    if (out_job) *out_job = NULL;
    if (!owner || !req || !out_job) {
        set_err(err_buf, err_cap, "invalid owner submit arguments");
        return TRIPI_EMBED_CTX_ERR_INVALID_ARG;
    }

    /* Fast-path check before deep-copying large buffers */
    pthread_mutex_lock(&owner->mu);
    if (owner->stopping) {
        owner->stats.rejected_shutdown++;
        pthread_mutex_unlock(&owner->mu);
        set_err(err_buf, err_cap, "embed owner is shutting down");
        return TRIPI_EMBED_CTX_ERR_SHUTTING_DOWN;
    }
    if (owner->q_len >= owner->max_queue_depth) {
        owner->stats.rejected_full++;
        pthread_mutex_unlock(&owner->mu);
        set_err(err_buf, err_cap, "embed owner queue saturated (%zu/%zu)",
                owner->q_len, owner->max_queue_depth);
        return TRIPI_EMBED_CTX_ERR_QUEUE_FULL;
    }
    pthread_mutex_unlock(&owner->mu);

    TriPiEmbedOwnerJob *job = job_clone_request(req, err_buf, err_cap);
    if (!job) return TRIPI_EMBED_CTX_ERR_INVALID_ARG;

    pthread_mutex_lock(&owner->mu);
    if (owner->stopping) {
        owner->stats.rejected_shutdown++;
        pthread_mutex_unlock(&owner->mu);
        /* Drop both refs cleanly */
        job->refcount = 1;
        job_unref(job);
        set_err(err_buf, err_cap, "embed owner is shutting down");
        return TRIPI_EMBED_CTX_ERR_SHUTTING_DOWN;
    }
    if (owner->q_len >= owner->max_queue_depth) {
        owner->stats.rejected_full++;
        pthread_mutex_unlock(&owner->mu);
        job->refcount = 1;
        job_unref(job);
        set_err(err_buf, err_cap, "embed owner queue saturated (%zu/%zu)",
                owner->q_len, owner->max_queue_depth);
        return TRIPI_EMBED_CTX_ERR_QUEUE_FULL;
    }

    job->seq_id   = ++owner->next_seq;
    job->prev     = owner->q_tail;
    job->next     = NULL;
    job->in_queue = true;
    if (owner->q_tail) owner->q_tail->next = job;
    else               owner->q_head       = job;
    owner->q_tail = job;
    owner->q_len++;
    owner->stats.submitted++;
    owner->stats.current_queue_depth = owner->q_len;
    if (owner->q_len > owner->stats.peak_queue_depth) {
        owner->stats.peak_queue_depth = owner->q_len;
    }
    pthread_cond_signal(&owner->cv);
    pthread_mutex_unlock(&owner->mu);

    *out_job = job;
    return TRIPI_EMBED_CTX_OK;
}

void tripi_embed_owner_cancel(TriPiEmbedOwner *owner, TriPiEmbedOwnerJob *job) {
    if (!owner || !job) return;
    bool unlinked = false;

    pthread_mutex_lock(&owner->mu);
    atomic_store_explicit(&job->cancel_flag, true, memory_order_release);
    if (job->in_queue) {
        owner_queue_unlink_locked(owner, job);
        owner->stats.cancelled++;
        unlinked = true;
    }
    pthread_mutex_unlock(&owner->mu);

    if (unlinked) {
        job_complete(job, TRIPI_EMBED_ERR_INVALID_ARG, TRIPI_EMBED_CTX_ERR_CANCELLED,
                     "request cancelled while queued", NULL);
        job_unref(job); /* drop owner's reference */
    }
}

TriPiEmbedStatus tripi_embed_owner_wait(
    TriPiEmbedOwnerJob *job,
    uint32_t timeout_ms,
    TriPiEmbedResponse *out_resp,
    TriPiEmbedCtxDetail *out_detail_opt,
    char *err_buf,
    size_t err_cap
) {
    if (out_detail_opt) *out_detail_opt = TRIPI_EMBED_CTX_OK;
    if (out_resp) memset(out_resp, 0, sizeof(*out_resp));
    if (!job || !out_resp) {
        if (out_detail_opt) *out_detail_opt = TRIPI_EMBED_CTX_ERR_INVALID_ARG;
        set_err(err_buf, err_cap, "invalid wait arguments");
        return TRIPI_EMBED_ERR_INVALID_ARG;
    }

    struct timespec dl;
    if (timeout_ms > 0u) {
        clock_gettime(CLOCK_MONOTONIC, &dl);
        dl.tv_sec  += (time_t)(timeout_ms / 1000u);
        dl.tv_nsec += (long)((timeout_ms % 1000u) * 1000000u);
        if (dl.tv_nsec >= 1000000000L) {
            dl.tv_sec  += 1;
            dl.tv_nsec -= 1000000000L;
        }
    }

    pthread_mutex_lock(&job->mu);
    while (!job->done) {
        if (timeout_ms > 0u) {
            int rc = pthread_cond_timedwait(&job->cv, &job->mu, &dl);
            if (rc == ETIMEDOUT && !job->done) {
                pthread_mutex_unlock(&job->mu);
                if (out_detail_opt) *out_detail_opt = TRIPI_EMBED_CTX_ERR_TIMEOUT;
                set_err(err_buf, err_cap, "timed out waiting for embed owner (%u ms)", timeout_ms);
                return TRIPI_EMBED_ERR_INVALID_ARG;
            }
        } else {
            pthread_cond_wait(&job->cv, &job->mu);
        }
    }

    TriPiEmbedStatus    st     = job->status;
    TriPiEmbedCtxDetail detail = job->detail;
    if (job->err_msg[0]) set_err(err_buf, err_cap, "%s", job->err_msg);
    if (st == TRIPI_EMBED_OK && !job->resp_moved) {
        *out_resp       = job->resp;
        memset(&job->resp, 0, sizeof(job->resp));
        job->resp_moved = true;
    }
    pthread_mutex_unlock(&job->mu);

    if (out_detail_opt) *out_detail_opt = detail;
    return st;
}

void tripi_embed_owner_job_release(TriPiEmbedOwnerJob *job) {
    job_unref(job);
}

TriPiEmbedStatus tripi_embed_owner_encode_sync(
    TriPiEmbedOwner *owner,
    const TriPiEmbedRequest *req,
    uint32_t timeout_ms,
    TriPiEmbedResponse *out_resp,
    TriPiEmbedCtxDetail *out_detail_opt,
    char *err_buf,
    size_t err_cap
) {
    if (out_detail_opt) *out_detail_opt = TRIPI_EMBED_CTX_OK;
    if (out_resp) memset(out_resp, 0, sizeof(*out_resp));

    TriPiEmbedOwnerJob *job = NULL;
    TriPiEmbedCtxDetail sd = tripi_embed_owner_submit(owner, req, &job, err_buf, err_cap);
    if (sd != TRIPI_EMBED_CTX_OK) {
        if (out_detail_opt) *out_detail_opt = sd;
        return TRIPI_EMBED_ERR_BUDGET_EXCEEDED;
    }

    TriPiEmbedCtxDetail wd = TRIPI_EMBED_CTX_OK;
    TriPiEmbedStatus st = tripi_embed_owner_wait(job, timeout_ms, out_resp, &wd, err_buf, err_cap);
    if (wd == TRIPI_EMBED_CTX_ERR_TIMEOUT) {
        tripi_embed_owner_cancel(owner, job);
    }
    tripi_embed_owner_job_release(job);
    if (out_detail_opt) *out_detail_opt = wd;
    return st;
}

/* ============================================================================
 * OpenAI & Ollama Contextual JSON Handlers (Reusing V1 Formatters & Statuses)
 * ============================================================================ */
typedef struct {
    TriPiEmbedInput *inputs;
    size_t           n_inputs;
    int32_t        **owned_tok_bufs;
    size_t           n_owned_tok_bufs;
} CtxParsedInputs;

static void ctx_parsed_inputs_free(CtxParsedInputs *pi) {
    if (!pi) return;
    for (size_t i = 0; i < pi->n_owned_tok_bufs; i++) free(pi->owned_tok_bufs[i]);
    free(pi->owned_tok_bufs);
    free(pi->inputs);
    memset(pi, 0, sizeof(*pi));
}

static bool ctx_json_validate_strict(const TriPiJson *j, int depth) {
    if (!j || depth > 32) return false;
    switch (j->type) {
        case TRIPI_JSON_STRING:
            return !tripi_json_str_has_nul(j);
        case TRIPI_JSON_NUMBER:
            return (j->num_flags & (TRIPI_JSON_NUM_LEAD_ZERO | TRIPI_JSON_NUM_F64_OVERFLOW)) == 0u &&
                   isfinite(j->v.num);
        case TRIPI_JSON_ARRAY:
            for (size_t i = 0; i < j->v.arr.len; i++) {
                if (!ctx_json_validate_strict(j->v.arr.items[i], depth + 1)) return false;
            }
            return true;
        case TRIPI_JSON_OBJECT:
            for (size_t i = 0; i < j->v.obj.len; i++) {
                if (!ctx_json_validate_strict(j->v.obj.vals[i], depth + 1)) return false;
            }
            return true;
        default:
            return true;
    }
}

static TriPiJson *ctx_parse_strict_json(const char *body, size_t body_len, char *err_buf, size_t err_cap) {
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
    if (!ctx_json_validate_strict(j, 0)) {
        tripi_json_free(j);
        set_err(err_buf, err_cap, "JSON contains forbidden NUL string or invalid number");
        return NULL;
    }
    return j;
}

static TriPiEmbedStatus ctx_parse_int_tokens(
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
            set_err(err_buf, err_cap, "invalid token ID at index %zu", i);
            return TRIPI_EMBED_ERR_INVALID_TOKEN_ID;
        }
        ids[i] = (int32_t)v;
    }
    *out_ids = ids;
    *out_len = n;
    return TRIPI_EMBED_OK;
}

static TriPiEmbedStatus ctx_parse_json_inputs(
    const TriPiJson *jin,
    bool allow_token_ids,
    CtxParsedInputs *out,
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
        if (!out->inputs) { set_err(err_buf, err_cap, "out of memory"); return TRIPI_EMBED_ERR_OOM; }
        out->inputs[0].kind     = TRIPI_EMBED_INPUT_TEXT;
        out->inputs[0].text     = jin->v.str.s;
        out->inputs[0].text_len = jin->v.str.len;
        out->n_inputs = 1u;
        return TRIPI_EMBED_OK;
    }
    if (jin->type != TRIPI_JSON_ARRAY || jin->v.arr.len == 0u) {
        set_err(err_buf, err_cap, "'input' must be a non-empty string or array");
        return (jin->type == TRIPI_JSON_ARRAY) ? TRIPI_EMBED_ERR_EMPTY_INPUT : TRIPI_EMBED_ERR_INVALID_ARG;
    }
    const TriPiJson *first = jin->v.arr.items[0];
    if (!first) {
        set_err(err_buf, err_cap, "NULL element in 'input' array");
        return TRIPI_EMBED_ERR_INVALID_ARG;
    }
    if (first->type == TRIPI_JSON_STRING) {
        size_t n = jin->v.arr.len;
        out->inputs = (TriPiEmbedInput *)calloc(n, sizeof(TriPiEmbedInput));
        if (!out->inputs) { set_err(err_buf, err_cap, "out of memory"); return TRIPI_EMBED_ERR_OOM; }
        for (size_t i = 0; i < n; i++) {
            const TriPiJson *it = jin->v.arr.items[i];
            if (!it || it->type != TRIPI_JSON_STRING) {
                ctx_parsed_inputs_free(out);
                set_err(err_buf, err_cap, "'input' array elements must all be strings");
                return TRIPI_EMBED_ERR_INVALID_ARG;
            }
            if (!it->v.str.s || it->v.str.len == 0u) {
                ctx_parsed_inputs_free(out);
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
        TriPiEmbedStatus st = ctx_parse_int_tokens(jin, &ids, &n_tok, err_buf, err_cap);
        if (st != TRIPI_EMBED_OK) return st;
        out->inputs         = (TriPiEmbedInput *)calloc(1u, sizeof(TriPiEmbedInput));
        out->owned_tok_bufs = (int32_t **)calloc(1u, sizeof(int32_t *));
        if (!out->inputs || !out->owned_tok_bufs) {
            free(ids); ctx_parsed_inputs_free(out);
            set_err(err_buf, err_cap, "out of memory");
            return TRIPI_EMBED_ERR_OOM;
        }
        out->owned_tok_bufs[0]   = ids;
        out->n_owned_tok_bufs    = 1u;
        out->inputs[0].kind      = TRIPI_EMBED_INPUT_TOKENS;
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
            ctx_parsed_inputs_free(out);
            set_err(err_buf, err_cap, "out of memory");
            return TRIPI_EMBED_ERR_OOM;
        }
        for (size_t i = 0; i < n; i++) {
            const TriPiJson *sub = jin->v.arr.items[i];
            if (!sub || sub->type != TRIPI_JSON_ARRAY) {
                ctx_parsed_inputs_free(out);
                set_err(err_buf, err_cap, "'input[%zu]' must be a token ID array", i);
                return TRIPI_EMBED_ERR_INVALID_ARG;
            }
            int32_t *ids = NULL;
            size_t n_tok = 0u;
            TriPiEmbedStatus st = ctx_parse_int_tokens(sub, &ids, &n_tok, err_buf, err_cap);
            if (st != TRIPI_EMBED_OK) { ctx_parsed_inputs_free(out); return st; }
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

static int ctx_map_http_status(TriPiEmbedStatus st, TriPiEmbedCtxDetail detail) {
    if (detail == TRIPI_EMBED_CTX_ERR_QUEUE_FULL ||
        detail == TRIPI_EMBED_CTX_ERR_SHUTTING_DOWN) {
        return 503;
    }
    if (detail == TRIPI_EMBED_CTX_ERR_TIMEOUT) return 408;
    if (detail == TRIPI_EMBED_CTX_ERR_SENTINEL ||
        detail == TRIPI_EMBED_CTX_ERR_BACKEND) {
        return 500;
    }
    return tripi_embed_status_http(st);
}

static void ctx_format_openai_err(TriPiJsonBuf *jb, const char *code, const char *msg) {
    tripi_jb_puts(jb, "{\"error\":{\"message\":");
    tripi_jb_cstr(jb, msg ? msg : "embedding request failed");
    tripi_jb_puts(jb, ",\"type\":\"invalid_request_error\",\"code\":");
    tripi_jb_cstr(jb, code ? code : "invalid_request");
    tripi_jb_puts(jb, "}}");
}

static void ctx_format_ollama_err(TriPiJsonBuf *jb, const char *msg) {
    tripi_jb_puts(jb, "{\"error\":");
    tripi_jb_cstr(jb, msg ? msg : "embedding request failed");
    tripi_jb_putc(jb, '}');
}

TriPiEmbedStatus tripi_embed_ctx_handle_openai_json(
    TriPiEmbedOwner *owner_opt,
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

    TriPiJson *j = ctx_parse_strict_json(body, body_len, emsg, sizeof(emsg));
    if (!j || j->type != TRIPI_JSON_OBJECT) {
        tripi_json_free(j);
        *out_http_status = 400;
        ctx_format_openai_err(out_jb, "invalid_json", emsg[0] ? emsg : "invalid JSON request body");
        return TRIPI_EMBED_ERR_INVALID_ARG;
    }

    const TriPiJson *jm = tripi_json_get(j, "model");
    const char *req_model = NULL;
    if (jm) {
        if (jm->type != TRIPI_JSON_STRING || !jm->v.str.s || jm->v.str.len == 0u) {
            tripi_json_free(j);
            *out_http_status = 400;
            ctx_format_openai_err(out_jb, "invalid_model", "'model' must be a non-empty string");
            return TRIPI_EMBED_ERR_INVALID_ARG;
        }
        req_model = jm->v.str.s;
    } else if (require_model_field) {
        tripi_json_free(j);
        *out_http_status = 400;
        ctx_format_openai_err(out_jb, "missing_model", "missing required 'model' field");
        return TRIPI_EMBED_ERR_INVALID_ARG;
    }

    const TriPiEmbedProvider *prov = owner_opt ? owner_opt->prov : NULL;
    const char *eff_served = (served_model_id && served_model_id[0])
                           ? served_model_id
                           : (prov ? prov->model_id : "");
    TriPiEmbedStatus role_st = tripi_embed_check_model_role(
        req_model, eff_served, served_role, false, emsg, sizeof(emsg));
    if (role_st != TRIPI_EMBED_OK) {
        tripi_json_free(j);
        *out_http_status = tripi_embed_status_http(role_st);
        ctx_format_openai_err(out_jb, tripi_embed_status_name(role_st), emsg);
        return role_st;
    }
    if (!owner_opt || !prov) {
        tripi_json_free(j);
        *out_http_status = 400;
        ctx_format_openai_err(out_jb, "embeddings_unsupported", "this model does not support embeddings");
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
            ctx_format_openai_err(out_jb, "invalid_encoding_format", "'encoding_format' must be 'float' or 'base64'");
            return TRIPI_EMBED_ERR_INVALID_ARG;
        }
        if (strcmp(jfmt->v.str.s, "float") == 0) ereq.encoding_format = TRIPI_EMBED_FORMAT_FLOAT;
        else if (strcmp(jfmt->v.str.s, "base64") == 0) ereq.encoding_format = TRIPI_EMBED_FORMAT_BASE64;
        else {
            tripi_json_free(j);
            *out_http_status = 400;
            ctx_format_openai_err(out_jb, "invalid_encoding_format", "'encoding_format' must be 'float' or 'base64'");
            return TRIPI_EMBED_ERR_INVALID_ARG;
        }
    }

    const TriPiJson *jdim = tripi_json_get(j, "dimensions");
    if (jdim && jdim->type != TRIPI_JSON_NULL) {
        int64_t dv = 0;
        if (!tripi_json_as_i64_exact(jdim, &dv) || dv <= 0 || dv > INT32_MAX) {
            tripi_json_free(j);
            *out_http_status = 400;
            ctx_format_openai_err(out_jb, "unsupported_dimensions", "'dimensions' must be a positive integer");
            return TRIPI_EMBED_ERR_DIM_UNSUPPORTED;
        }
        ereq.dimensions = (int32_t)dv;
    }

    const TriPiJson *jtr = tripi_json_get(j, "truncate");
    if (jtr && jtr->type != TRIPI_JSON_NULL) {
        if (jtr->type != TRIPI_JSON_BOOL) {
            tripi_json_free(j);
            *out_http_status = 400;
            ctx_format_openai_err(out_jb, "invalid_truncate", "'truncate' must be a boolean");
            return TRIPI_EMBED_ERR_INVALID_ARG;
        }
        ereq.truncation = jtr->v.b ? TRIPI_EMBED_TRUNC_FIRST_N : TRIPI_EMBED_TRUNC_REJECT;
    }

    const TriPiJson *jin = tripi_json_get(j, "input");
    if (!jin && !require_model_field) jin = tripi_json_get(j, "content");
    CtxParsedInputs parsed;
    TriPiEmbedStatus pst = ctx_parse_json_inputs(jin, true, &parsed, emsg, sizeof(emsg));
    if (pst != TRIPI_EMBED_OK) {
        tripi_json_free(j);
        *out_http_status = tripi_embed_status_http(pst);
        ctx_format_openai_err(out_jb, tripi_embed_status_name(pst), emsg);
        return pst;
    }
    ereq.inputs   = parsed.inputs;
    ereq.n_inputs = parsed.n_inputs;

    TriPiEmbedResponse  resp;
    TriPiEmbedCtxDetail detail = TRIPI_EMBED_CTX_OK;
    TriPiEmbedStatus est = tripi_embed_owner_encode_sync(
        owner_opt, &ereq, 0u, &resp, &detail, emsg, sizeof(emsg));
    ctx_parsed_inputs_free(&parsed);
    tripi_json_free(j);

    if (est != TRIPI_EMBED_OK) {
        *out_http_status = ctx_map_http_status(est, detail);
        const char *code = (detail != TRIPI_EMBED_CTX_OK)
                         ? tripi_embed_ctx_detail_name(detail)
                         : tripi_embed_status_name(est);
        ctx_format_openai_err(out_jb, code, emsg);
        return est;
    }

    if (tripi_embed_format_openai_response(&resp, out_jb) != 0) {
        tripi_embed_response_free(&resp);
        *out_http_status = 500;
        ctx_format_openai_err(out_jb, "serialization_failed", "failed to serialize embedding response");
        return TRIPI_EMBED_ERR_OOM;
    }
    tripi_embed_response_free(&resp);
    *out_http_status = 200;
    return TRIPI_EMBED_OK;
}

TriPiEmbedStatus tripi_embed_ctx_handle_ollama_json(
    TriPiEmbedOwner *owner_opt,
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

    TriPiJson *j = ctx_parse_strict_json(body, body_len, emsg, sizeof(emsg));
    if (!j || j->type != TRIPI_JSON_OBJECT) {
        tripi_json_free(j);
        *out_http_status = 400;
        ctx_format_ollama_err(out_jb, emsg[0] ? emsg : "invalid JSON request body");
        return TRIPI_EMBED_ERR_INVALID_ARG;
    }

    const TriPiJson *jm = tripi_json_get(j, "model");
    if (!jm || jm->type != TRIPI_JSON_STRING || !jm->v.str.s || jm->v.str.len == 0u) {
        tripi_json_free(j);
        *out_http_status = 400;
        ctx_format_ollama_err(out_jb, "'model' must be a non-empty string");
        return TRIPI_EMBED_ERR_INVALID_ARG;
    }
    const char *req_model = jm->v.str.s;
    const TriPiEmbedProvider *prov = owner_opt ? owner_opt->prov : NULL;
    const char *eff_served = (served_model_id && served_model_id[0])
                           ? served_model_id
                           : (prov ? prov->model_id : "");
    TriPiEmbedStatus role_st = tripi_embed_check_model_role(
        req_model, eff_served, served_role, true, emsg, sizeof(emsg));
    if (role_st != TRIPI_EMBED_OK) {
        tripi_json_free(j);
        *out_http_status = tripi_embed_status_http(role_st);
        ctx_format_ollama_err(out_jb, emsg);
        return role_st;
    }
    if (!owner_opt || !prov) {
        tripi_json_free(j);
        *out_http_status = 400;
        ctx_format_ollama_err(out_jb, "this model does not support embeddings");
        return TRIPI_EMBED_ERR_UNSUPPORTED_MODEL;
    }

    TriPiEmbedRequest ereq;
    tripi_embed_request_init(&ereq);
    ereq.model         = NULL;
    ereq.required_role = served_role;

    const TriPiJson *jtr = tripi_json_get(j, "truncate");
    if (jtr && jtr->type != TRIPI_JSON_NULL) {
        if (jtr->type != TRIPI_JSON_BOOL) {
            tripi_json_free(j);
            *out_http_status = 400;
            ctx_format_ollama_err(out_jb, "'truncate' must be a boolean");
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
            ctx_format_ollama_err(out_jb, "'dimensions' must be a positive integer");
            return TRIPI_EMBED_ERR_DIM_UNSUPPORTED;
        }
        ereq.dimensions = (int32_t)dv;
    }

    CtxParsedInputs parsed;
    TriPiEmbedStatus pst;
    if (legacy_single) {
        const TriPiJson *jp = tripi_json_get(j, "prompt");
        if (!jp || jp->type != TRIPI_JSON_STRING) {
            tripi_json_free(j);
            *out_http_status = 400;
            ctx_format_ollama_err(out_jb, "missing 'prompt' string");
            return TRIPI_EMBED_ERR_INVALID_ARG;
        }
        pst = ctx_parse_json_inputs(jp, false, &parsed, emsg, sizeof(emsg));
    } else {
        const TriPiJson *jin = tripi_json_get(j, "input");
        pst = ctx_parse_json_inputs(jin, true, &parsed, emsg, sizeof(emsg));
    }
    if (pst != TRIPI_EMBED_OK) {
        tripi_json_free(j);
        *out_http_status = tripi_embed_status_http(pst);
        ctx_format_ollama_err(out_jb, emsg);
        return pst;
    }
    ereq.inputs   = parsed.inputs;
    ereq.n_inputs = parsed.n_inputs;

    TriPiEmbedResponse  resp;
    TriPiEmbedCtxDetail detail = TRIPI_EMBED_CTX_OK;
    TriPiEmbedStatus est = tripi_embed_owner_encode_sync(
        owner_opt, &ereq, 0u, &resp, &detail, emsg, sizeof(emsg));
    ctx_parsed_inputs_free(&parsed);

    if (est != TRIPI_EMBED_OK) {
        tripi_json_free(j);
        *out_http_status = ctx_map_http_status(est, detail);
        ctx_format_ollama_err(out_jb, emsg);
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
        ctx_format_ollama_err(out_jb, "failed to serialize embedding response");
        return TRIPI_EMBED_ERR_OOM;
    }
    tripi_embed_response_free(&resp);
    *out_http_status = 200;
    return TRIPI_EMBED_OK;
}
