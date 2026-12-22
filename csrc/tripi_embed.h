/*
 * tripi_embed.h - Genuine Contextual Embedding Runtime (V2).
 *
 * Implements role-aware contextual transformer embeddings (TRIPI_EMBED_ROLE_CONTEXTUAL)
 * reusing V1's TriPiEmbedRole, TriPiEmbedRequest, TriPiEmbedResponse, status codes,
 * and OpenAI / Ollama JSON serialization.
 *
 * Critical Invariants:
 *   - Architecture & metadata verification via tripi_embed_inspect_gguf() inspects
 *     architecture (qwen3, qwen2, bert, nomic-bert, xlm-roberta), pooling policy
 *     (last_token/eos, mean, cls), instruction prefix template, BOS/EOS policy,
 *     attention/RoPE/Q-K-norm/final-norm parameters, Matryoshka (MRL) capability
 *     metadata, and quantization. Metadata inspection alone NEVER proves hidden-state
 *     execution.
 *   - Hidden-buffer sentinel verification: BEFORE every forward/prefill invocation,
 *     the output hidden buffer is filled with the unmistakable quiet-NaN sentinel
 *     pattern 0x7FC0BEEF (TRIPI_EMBED_SENTINEL_U32). After forward returns, EVERY
 *     element is verified to have been overwritten and to be finite. TRIPI_CAP_LOGITS
 *     alone NEVER establishes hidden-state support.
 *   - Matryoshka reduced-dimension truncation + L2 re-normalization is permitted ONLY
 *     when explicitly declared supported by the model; otherwise any reduced dimension
 *     is rejected with TRIPI_EMBED_ERR_DIM_UNSUPPORTED (HTTP 400).
 *   - Single-owner execution (TriPiEmbedOwner) serializes backend calls on a dedicated
 *     worker thread with bounded admission queue, deterministic ordering, cancellation,
 *     concurrent caller isolation, and clean drain/join shutdown.
 *   - Pure C11; never terminates the process on error (returns explicit error codes).
 */
#ifndef TRIPI_EMBED_H
#define TRIPI_EMBED_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#include "tripi_embed_static.h"
#include "tripi_gguf.h"
#include "tripi_json.h"
#include "tripi_registry.h"
#include "tripi_tokenizer.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Hidden-Buffer Sentinel Pattern (Quiet NaN with unmistakable 0xBEEF payload)
 * ============================================================================ */
#define TRIPI_EMBED_SENTINEL_U32 0x7FC0BEEFu

/* ============================================================================
 * Supported Contextual Embedding Architectures, Pooling & RoPE Types
 * ============================================================================ */
typedef enum {
    TRIPI_EMBED_ARCH_UNKNOWN     = 0,
    TRIPI_EMBED_ARCH_QWEN3       = 1, /* qwen3 (causal, NEOX RoPE, Q/K RMSNorm, default last_token/eos) */
    TRIPI_EMBED_ARCH_QWEN2       = 2, /* qwen2 (causal, NEOX RoPE, default last_token/eos) */
    TRIPI_EMBED_ARCH_BERT        = 3, /* bert (bidirectional, abs pos, LayerNorm, default mean/cls) */
    TRIPI_EMBED_ARCH_NOMIC_BERT  = 4, /* nomic-bert (bidirectional, RoPE, default mean) */
    TRIPI_EMBED_ARCH_XLM_ROBERTA = 5, /* xlm-roberta / roberta (bidirectional, abs pos, LayerNorm) */
} TriPiEmbedArchKind;

typedef enum {
    TRIPI_EMBED_POOL_NONE = 0, /* Unspecified / invalid */
    TRIPI_EMBED_POOL_MEAN = 1, /* Attention-masked mean over non-pad tokens */
    TRIPI_EMBED_POOL_CLS  = 2, /* Token 0 ([CLS] / <s>) */
    TRIPI_EMBED_POOL_LAST = 3, /* Last non-pad token (EOS when add_eos policy active) */
    TRIPI_EMBED_POOL_MAX  = 4, /* Attention-masked element-wise max over non-pad tokens */
    TRIPI_EMBED_POOL_RANK = 5, /* Reranker classification head (rejected as vector embedder) */
} TriPiEmbedPooling;

typedef enum {
    TRIPI_EMBED_ROPE_NONE = 0, /* Absolute positional embeddings (BERT / XLM-R) */
    TRIPI_EMBED_ROPE_NORM = 1, /* Standard interleaved RoPE */
    TRIPI_EMBED_ROPE_NEOX = 2, /* GPT-NeoX half-split RoPE (Qwen3 / Qwen2 / Nomic-BERT) */
} TriPiEmbedRopeType;

/* Detailed diagnostic outcome supplementing V1's TriPiEmbedStatus */
typedef enum {
    TRIPI_EMBED_CTX_OK                 = 0,
    TRIPI_EMBED_CTX_ERR_INVALID_ARG    = -1,
    TRIPI_EMBED_CTX_ERR_SENTINEL       = -2, /* Output hidden buffer retained 0x7FC0BEEF */
    TRIPI_EMBED_CTX_ERR_NONFINITE      = -3, /* Backend wrote NaN or +/-Inf */
    TRIPI_EMBED_CTX_ERR_BACKEND        = -4, /* Backend forward callback returned <0 */
    TRIPI_EMBED_CTX_ERR_QUEUE_FULL     = -5, /* TriPiEmbedOwner bounded queue saturated (HTTP 503) */
    TRIPI_EMBED_CTX_ERR_CANCELLED      = -6, /* Cancelled before or during execution */
    TRIPI_EMBED_CTX_ERR_SHUTTING_DOWN  = -7, /* Owner shutting down (HTTP 503) */
    TRIPI_EMBED_CTX_ERR_TIMEOUT        = -8, /* Wait deadline expired (HTTP 504/408) */
} TriPiEmbedCtxDetail;

/* ============================================================================
 * GGUF Contextual Embedding Model Inspection Report
 * ============================================================================ */
typedef struct {
    TriPiEmbedArchKind arch_kind;
    char               arch_name[64];
    char               model_name[128];

    TriPiEmbedPooling  pooling;
    bool               pooling_explicit; /* true iff GGUF explicitly set pooling_type */
    bool               is_reranker;      /* true iff pooling == RANK */

    /* Tokenizer & BOS/EOS policy */
    int32_t            vocab_size;
    int32_t            bos_id;
    int32_t            eos_id;
    int32_t            pad_id;
    int32_t            cls_id;
    int32_t            sep_id;
    bool               add_bos;
    bool               add_eos;          /* e.g. true for Qwen3-Embedding last-token pooling */
    bool               add_sep;
    bool               requires_eos_for_last_pool;

    /* Optional instruction prefix template (e.g. "Instruct: %s\nQuery: %s") */
    bool               has_instruction_template;
    char               instruction_template[256];

    /* Transformer geometry, attention, RoPE, Q-K norm, and final norm */
    int32_t            n_layers;
    int32_t            hidden_dim;
    int32_t            n_heads;
    int32_t            n_kv_heads;
    int32_t            head_dim;
    int32_t            ffn_dim;
    int32_t            context_length;
    bool               is_causal;
    TriPiEmbedRopeType rope_type;
    double             rope_freq_base;
    int32_t            rope_dim;
    bool               has_qk_norm;      /* blk.0.attn_{q,k}_norm.weight present */
    bool               has_qkv_bias;     /* blk.0.attn_{q,k,v}.bias present */
    bool               has_final_norm;   /* output_norm.weight or final layer_output_norm present */
    bool               uses_rms_norm;    /* true for Qwen3/Qwen2, false for LayerNorm encoders */
    double             norm_eps;

    /* Matryoshka (MRL) capability metadata */
    bool               mrl_supported;
    int32_t            mrl_min_dim;      /* minimum supported MRL dim if open range, else 0 */
    int32_t            allowed_dims[TRIPI_EMBED_MAX_ALLOWED_DIMS];
    size_t             n_allowed_dims;

    /* Quantization & tensor geometry */
    int32_t            file_type;
    int32_t            embd_ggml_type;
    char               embd_dtype_name[24];
    int32_t            weight_ggml_type;
    char               weight_dtype_name[24];
    bool               has_token_embd;
    bool               has_layer0_weights;

    /* Verification status (hidden_state_verified is ALWAYS false after inspect alone!) */
    bool               metadata_valid;
    bool               hidden_state_verified;
    char               diagnostic[256];
} TriPiEmbedModelMeta;

/* Inspect a GGUF file's contextual embedding metadata and tensors.
 * Returns 0 if metadata is structurally valid for a recognized embedding architecture,
 * or <0 if unsupported/invalid (always fills out_meta->diagnostic).
 * NOTE: Inspection alone NEVER sets out_meta->hidden_state_verified = true. */
int tripi_embed_inspect_gguf(const TriPiGguf *g, TriPiEmbedModelMeta *out_meta);
int tripi_embed_inspect_gguf_path(const char *gguf_path, TriPiEmbedModelMeta *out_meta);

const char *tripi_embed_arch_kind_name(TriPiEmbedArchKind kind);
const char *tripi_embed_pooling_name(TriPiEmbedPooling pooling);
const char *tripi_embed_rope_type_name(TriPiEmbedRopeType rt);
const char *tripi_embed_ctx_detail_name(TriPiEmbedCtxDetail d);

/* Format an optional task instruction + query using the model's instruction template.
 * Returns formatted byte length (excluding NUL), or -1 on invalid args/truncation. */
int tripi_embed_format_instruction(
    const char *template_opt,
    const char *instruction_opt,
    const char *query,
    char *out_buf,
    size_t out_cap
);

/* ============================================================================
 * Hidden-Buffer Sentinel Verification Primitives
 * ============================================================================ */
typedef struct {
    bool   ok;
    bool   unwritten_sentinel; /* true iff at least one element retained 0x7FC0BEEF */
    bool   nonfinite_value;    /* true iff at least one overwritten element was NaN/Inf */
    size_t first_bad_index;    /* element index of first sentinel or nonfinite float */
    size_t sentinel_count;     /* total elements still equal to 0x7FC0BEEF */
    size_t nonfinite_count;    /* total overwritten nonfinite elements */
} TriPiEmbedSentinelReport;

void tripi_embed_fill_sentinel(float *buf, size_t count);
bool tripi_embed_verify_sentinel(const float *buf, size_t count, TriPiEmbedSentinelReport *out_rep);

/* ============================================================================
 * Pooling + Matryoshka Truncation + L2 Re-Normalization Primitives
 * ============================================================================ */
/* Pool hidden states [n_rows, hidden_dim] -> out_vec[out_dim], applying optional
 * Matryoshka truncation (ONLY when out_dim == hidden_dim or mrl_allowed == true)
 * followed by L2 re-normalization over the truncated out_dim vector.
 *
 * When pooling == TRIPI_EMBED_POOL_LAST and single_row_last == true, hidden holds
 * a single [hidden_dim] row representing the last active token. Otherwise hidden
 * holds [n_tokens * hidden_dim]. */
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
);

/* ============================================================================
 * Contextual Embedding Backend Vtable & Provider
 * ============================================================================ */
typedef struct {
    /* Forward n_tokens IDs (optional binary attention_mask_opt[n_tokens]: 1=active, 0=pad).
     * out_hidden is pre-filled by TriPiEmbedProvider with TRIPI_EMBED_SENTINEL_U32 (0x7FC0BEEF)
     * BEFORE this callback is invoked:
     *   - want_all_hidden == false: must write [hidden_dim] floats for last active token.
     *   - want_all_hidden == true : must write [n_tokens * hidden_dim] floats.
     * Returns 0 on success, <0 on backend error. */
    int (*forward_hidden)(
        void *ctx,
        const int32_t *token_ids,
        const uint8_t *attention_mask_opt,
        int32_t n_tokens,
        bool want_all_hidden,
        float *out_hidden,
        char *err_buf,
        size_t err_cap
    );
    /* Optional TRIPI_CAP_* query (informational only; TRIPI_CAP_LOGITS never skips sentinel!). */
    uint64_t (*query_caps)(void *ctx);
    /* Optional reset between independent sequences. */
    void (*reset)(void *ctx);
    /* Optional destroy hook (invoked only when provider owns backend_ctx). */
    void (*destroy)(void *ctx);
} TriPiEmbedBackendOps;

#define TRIPI_EMBED_CTX_DEFAULT_MAX_TOKENS 512
#define TRIPI_EMBED_CTX_HARD_MAX_TOKENS    32768

typedef struct {
    TriPiEmbedModelMeta meta;                /* architecture, pooling, BOS/EOS, MRL, dims */
    int32_t             default_dim;         /* 0 -> meta.hidden_dim */
    int32_t             max_tokens_per_input;/* 0 -> min(meta.context_length, 512) or 512 */
    size_t              max_inputs;          /* 0 -> TRIPI_EMBED_DEFAULT_MAX_INPUTS */
    size_t              max_total_tokens;    /* 0 -> TRIPI_EMBED_DEFAULT_MAX_TOTAL_TOKENS */
    size_t              max_input_bytes;     /* 0 -> TRIPI_EMBED_DEFAULT_MAX_INPUT_BYTES */
    size_t              max_total_bytes;     /* 0 -> TRIPI_EMBED_DEFAULT_MAX_TOTAL_BYTES */
    size_t              max_output_floats;   /* 0 -> TRIPI_EMBED_DEFAULT_MAX_OUTPUT_FLOATS */
    size_t              max_mem_bytes;       /* 0 -> 64 MiB */
    bool                own_backend;         /* true -> destroy calls ops.destroy(backend_ctx) */
    bool                probe_on_create;     /* true -> run sentinel probe on dummy token at create */
    TriPiEmbedAllocOps  alloc;               /* optional allocator hooks */
} TriPiEmbedConfig;

typedef struct TriPiEmbedProvider TriPiEmbedProvider;

void tripi_embed_config_init(TriPiEmbedConfig *cfg);

TriPiEmbedProvider *tripi_embed_provider_create(
    const char *model_id,
    const TriPiTokenizer *tok_opt,
    const TriPiEmbedBackendOps *ops,
    void *backend_ctx,
    const TriPiEmbedConfig *cfg,
    char *err_buf,
    size_t err_cap
);

void tripi_embed_provider_destroy(TriPiEmbedProvider *prov);

/* Read-only provider metadata accessors */
TriPiEmbedRole             tripi_embed_provider_role(const TriPiEmbedProvider *prov);
const char                *tripi_embed_provider_model_id(const TriPiEmbedProvider *prov);
const TriPiEmbedModelMeta *tripi_embed_provider_meta(const TriPiEmbedProvider *prov);
int32_t                    tripi_embed_provider_hidden_dim(const TriPiEmbedProvider *prov);
int32_t                    tripi_embed_provider_default_dim(const TriPiEmbedProvider *prov);
bool                       tripi_embed_provider_dim_allowed(const TriPiEmbedProvider *prov, int32_t dim);
bool                       tripi_embed_provider_hidden_verified(const TriPiEmbedProvider *prov);

/* Run an explicit hidden-buffer sentinel verification probe against the backend.
 * Fills hidden buffer with 0x7FC0BEEF, calls forward_hidden on a valid probe token,
 * and verifies EVERY float was overwritten and finite. Never trusts TRIPI_CAP_LOGITS. */
TriPiEmbedStatus tripi_embed_provider_verify_sentinel_probe(
    TriPiEmbedProvider *prov,
    TriPiEmbedSentinelReport *out_rep_opt,
    char *err_buf,
    size_t err_cap
);

/* Optional cooperative cancellation predicate (must be thread-safe / atomic). */
typedef bool (*TriPiEmbedCancelFn)(void *ctx);

/* Direct single-caller contextual encode (NOT thread-safe across concurrent callers on a
 * stateful backend; wrap with TriPiEmbedOwner for concurrent serving!).
 * Optional cancel_fn (checked before each input item) allows cooperative cancellation. */
TriPiEmbedStatus tripi_embed_provider_encode(
    TriPiEmbedProvider *prov,
    const TriPiEmbedRequest *req,
    TriPiEmbedCancelFn cancel_fn,
    void *cancel_ctx,
    TriPiEmbedResponse *out_resp,
    TriPiEmbedCtxDetail *out_detail_opt,
    char *err_buf,
    size_t err_cap
);

/* ============================================================================
 * Dedicated Single-Owner Worker (TriPiEmbedOwner)
 *
 * Guarantees single-owner execution on a dedicated worker thread with:
 *   - Bounded admission queue (rejects with TRIPI_EMBED_CTX_ERR_QUEUE_FULL when saturated)
 *   - Deep-copied request payloads for safe concurrent caller isolation
 *   - Deterministic FIFO job execution and deterministic per-input output ordering
 *   - Safe cooperative cancellation (queued and mid-batch)
 *   - Clean drain or immediate-cancel + join shutdown
 * ============================================================================ */
typedef struct TriPiEmbedOwner    TriPiEmbedOwner;
typedef struct TriPiEmbedOwnerJob TriPiEmbedOwnerJob;

typedef struct {
    size_t max_queue_depth; /* 0 -> 64 (clamped to [1, 1024]) */
    bool   own_provider;    /* true -> owner_destroy destroys prov after joining worker */
} TriPiEmbedOwnerConfig;

typedef struct {
    uint64_t submitted;
    uint64_t completed;
    uint64_t failed;
    uint64_t cancelled;
    uint64_t rejected_full;
    uint64_t rejected_shutdown;
    uint64_t sentinel_failures;
    uint64_t total_inputs_encoded;
    size_t   current_queue_depth;
    size_t   peak_queue_depth;
    bool     shutting_down;
} TriPiEmbedOwnerStats;

TriPiEmbedOwner *tripi_embed_owner_create(
    TriPiEmbedProvider *prov,
    const TriPiEmbedOwnerConfig *cfg_opt,
    char *err_buf,
    size_t err_cap
);

/* Shutdown worker: if drain==true, completes already-queued jobs; if drain==false,
 * cancels still-queued jobs immediately. Always joins the worker thread before returning. */
void tripi_embed_owner_shutdown(TriPiEmbedOwner *owner, bool drain);
void tripi_embed_owner_destroy(TriPiEmbedOwner *owner);

void tripi_embed_owner_stats(const TriPiEmbedOwner *owner, TriPiEmbedOwnerStats *out_stats);
const TriPiEmbedProvider *tripi_embed_owner_provider(const TriPiEmbedOwner *owner);

/* Asynchronous job lifecycle (thread-safe across arbitrary concurrent callers) */
TriPiEmbedCtxDetail tripi_embed_owner_submit(
    TriPiEmbedOwner *owner,
    const TriPiEmbedRequest *req,
    TriPiEmbedOwnerJob **out_job,
    char *err_buf,
    size_t err_cap
);

void tripi_embed_owner_cancel(TriPiEmbedOwner *owner, TriPiEmbedOwnerJob *job);

/* Wait for job completion (timeout_ms == 0 waits indefinitely).
 * On TRIPI_EMBED_OK, moves ownership of the TriPiEmbedResponse into *out_resp. */
TriPiEmbedStatus tripi_embed_owner_wait(
    TriPiEmbedOwnerJob *job,
    uint32_t timeout_ms,
    TriPiEmbedResponse *out_resp,
    TriPiEmbedCtxDetail *out_detail_opt,
    char *err_buf,
    size_t err_cap
);

void tripi_embed_owner_job_release(TriPiEmbedOwnerJob *job);

/* Convenience synchronous call through the single-owner worker (thread-safe). */
TriPiEmbedStatus tripi_embed_owner_encode_sync(
    TriPiEmbedOwner *owner,
    const TriPiEmbedRequest *req,
    uint32_t timeout_ms,
    TriPiEmbedResponse *out_resp,
    TriPiEmbedCtxDetail *out_detail_opt,
    char *err_buf,
    size_t err_cap
);

/* ============================================================================
 * OpenAI (/v1/embeddings, /embedding) & Ollama (/api/embed, /api/embeddings)
 * Contextual JSON Handlers (Reusing V1 serialization & role checks)
 * ============================================================================ */
TriPiEmbedStatus tripi_embed_ctx_handle_openai_json(
    TriPiEmbedOwner *owner_opt,
    const char *served_model_id,
    TriPiEmbedRole served_role,
    bool require_model_field,
    const char *body,
    size_t body_len,
    int *out_http_status,
    TriPiJsonBuf *out_jb
);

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
);

/* ============================================================================
 * Optional Inline Adapter for TriPiEngine (enabled when tripi_engine_c.h included)
 * ============================================================================ */
#ifdef TRIPI_ENGINE_C_H
static inline int tripi_embed_engine_forward_hidden_adapter(
    void *ctx,
    const int32_t *token_ids,
    const uint8_t *attention_mask_opt,
    int32_t n_tokens,
    bool want_all_hidden,
    float *out_hidden,
    char *err_buf,
    size_t err_cap
) {
    TriPiEngine *eng = (TriPiEngine *)ctx;
    if (!eng || !token_ids || n_tokens <= 0 || !out_hidden) {
        if (err_buf && err_cap > 0u) snprintf(err_buf, err_cap, "invalid engine adapter args");
        return -1;
    }
    /* Compute active non-pad prefix length for causal engines */
    int32_t active_n = n_tokens;
    if (attention_mask_opt) {
        while (active_n > 0 && attention_mask_opt[active_n - 1] == 0u) active_n--;
        if (active_n <= 0) {
            if (err_buf && err_cap > 0u) snprintf(err_buf, err_cap, "all tokens masked as pad");
            return -1;
        }
    }
    tripi_engine_reset(eng);
    if (want_all_hidden) {
        int rc = tripi_engine_prefill_all_h_ex(eng, token_ids, (int)active_n, 0, out_hidden);
        if (rc != 0 && err_buf && err_cap > 0u) {
            snprintf(err_buf, err_cap, "engine prefill_all_h failed (rc=%d)", rc);
        }
        return rc;
    }
    int rc = tripi_engine_prefill_ex(eng, token_ids, (int)active_n, 0, false, out_hidden, NULL);
    if (rc != 0 && err_buf && err_cap > 0u) {
        snprintf(err_buf, err_cap, "engine prefill failed (rc=%d)", rc);
    }
    return rc;
}

static inline uint64_t tripi_embed_engine_query_caps_adapter(void *ctx) {
    const TriPiEngine *eng = (const TriPiEngine *)ctx;
    const TriPiArchDescriptor *d = eng ? tripi_engine_descriptor(eng) : NULL;
    return d ? d->caps : 0ULL;
}

static inline void tripi_embed_engine_reset_adapter(void *ctx) {
    TriPiEngine *eng = (TriPiEngine *)ctx;
    if (eng) tripi_engine_reset(eng);
}

static inline TriPiEmbedBackendOps tripi_embed_make_engine_ops(void) {
    TriPiEmbedBackendOps ops;
    ops.forward_hidden = tripi_embed_engine_forward_hidden_adapter;
    ops.query_caps     = tripi_embed_engine_query_caps_adapter;
    ops.reset          = tripi_embed_engine_reset_adapter;
    ops.destroy        = NULL;
    return ops;
}
#endif /* TRIPI_ENGINE_C_H */

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_EMBED_H */
