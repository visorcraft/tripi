/*
 * tripi_embed_static.h - Role-Aware Embedding Contract & Checked Static-Table Provider (V1).
 *
 * Exposes an explicit TRIPI_EMBED_ROLE_STATIC embedding role backed by a validated
 * GGUF token_embd.weight matrix using the existing TriPiTokenizer, portable/checked
 * GGML row dequantization, first-256-token truncation policy, deterministic signed
 * Johnson-Lindenstrauss fold, and L2 normalization.
 *
 * Critical Invariants:
 *   - Public embeddings NEVER silently substitute hash vectors (hash fallback is
 *     strictly confined to internal recall HNSW indexing/querying).
 *   - Fails explicitly on missing/truncated embedding matrices, unsupported GGML
 *     dtypes, invalid token IDs, empty input, nonfinite or zero/degenerate vector
 *     norms, undocumented dimensions, CPU/memory/product budget overflow, or OOM.
 *   - Generic generative models have TRIPI_EMBED_ROLE_NONE and ALWAYS return HTTP 400
 *     on /v1/embeddings, /embedding, /api/embed, and /api/embeddings.
 *   - Metadata explicitly labels static outputs with "static" (distinct from future
 *     V2 TRIPI_EMBED_ROLE_CONTEXTUAL transformer embeddings).
 */
#ifndef TRIPI_EMBED_STATIC_H
#define TRIPI_EMBED_STATIC_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "tripi_gguf.h"
#include "tripi_json.h"
#include "tripi_tokenizer.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Explicit Role, Format, Truncation & Status Types
 * ============================================================================ */
typedef enum {
    TRIPI_EMBED_ROLE_NONE       = 0, /* Incompatible / generic generative model -> HTTP 400 */
    TRIPI_EMBED_ROLE_STATIC     = 1, /* Checked static token-table pooling ("static") */
    TRIPI_EMBED_ROLE_CONTEXTUAL = 2, /* Reserved for V2 transformer embeddings ("contextual") */
} TriPiEmbedRole;

typedef enum {
    TRIPI_EMBED_FORMAT_FLOAT  = 0, /* JSON array of finite float numbers */
    TRIPI_EMBED_FORMAT_BASE64 = 1, /* RFC 4648 base64 of IEEE-754 little-endian float32 */
} TriPiEmbedEncodingFormat;

typedef enum {
    TRIPI_EMBED_TRUNC_FIRST_N = 0, /* Truncate to max_tokens (default 256) */
    TRIPI_EMBED_TRUNC_REJECT  = 1, /* Reject inputs exceeding max_tokens with ERR_TOO_LONG */
} TriPiEmbedTruncation;

typedef enum {
    TRIPI_EMBED_INPUT_TEXT   = 0,
    TRIPI_EMBED_INPUT_TOKENS = 1,
} TriPiEmbedInputKind;

typedef enum {
    TRIPI_EMBED_OK                    =   0,
    TRIPI_EMBED_ERR_INVALID_ARG       =  -1, /* HTTP 400 */
    TRIPI_EMBED_ERR_UNSUPPORTED_MODEL =  -2, /* HTTP 400: generative model / wrong role */
    TRIPI_EMBED_ERR_MODEL_NOT_FOUND   =  -3, /* HTTP 404 */
    TRIPI_EMBED_ERR_MISSING_MATRIX    =  -4, /* HTTP 500: missing/NULL/truncated token_embd */
    TRIPI_EMBED_ERR_UNSUPPORTED_DTYPE =  -5, /* HTTP 400: unsupported GGML dtype / unaligned H */
    TRIPI_EMBED_ERR_EMPTY_INPUT       =  -6, /* HTTP 400: empty input list, empty text, or 0 tokens */
    TRIPI_EMBED_ERR_INVALID_TOKEN_ID  =  -7, /* HTTP 400: token ID < 0 or >= vocab_size */
    TRIPI_EMBED_ERR_TOO_LONG          =  -8, /* HTTP 400: input exceeds max_tokens under REJECT */
    TRIPI_EMBED_ERR_DEGENERATE_NORM   =  -9, /* HTTP 422: zero, near-zero, or nonfinite norm */
    TRIPI_EMBED_ERR_BUDGET_EXCEEDED   = -10, /* HTTP 413: input count, token, product, or mem budget */
    TRIPI_EMBED_ERR_DIM_UNSUPPORTED   = -11, /* HTTP 400: requested dim not in documented set */
    TRIPI_EMBED_ERR_OOM               = -12, /* HTTP 500: allocation failure */
    TRIPI_EMBED_ERR_TOKENIZE          = -13, /* HTTP 400: tokenizer missing or failed */
} TriPiEmbedStatus;

#define TRIPI_EMBED_STATIC_DEFAULT_MAX_TOKENS  256
#define TRIPI_EMBED_STATIC_HARD_MAX_TOKENS     256
#define TRIPI_EMBED_DEFAULT_MAX_INPUTS         256u
#define TRIPI_EMBED_HARD_MAX_INPUTS            4096u
#define TRIPI_EMBED_DEFAULT_MAX_TOTAL_TOKENS   65536u
#define TRIPI_EMBED_DEFAULT_MAX_INPUT_BYTES    (1024u * 1024u)
#define TRIPI_EMBED_DEFAULT_MAX_TOTAL_BYTES    (8u * 1024u * 1024u)
#define TRIPI_EMBED_DEFAULT_MAX_OUTPUT_FLOATS  (4u * 1024u * 1024u)
#define TRIPI_EMBED_DEFAULT_MAX_MEM_BYTES      (32u * 1024u * 1024u)
#define TRIPI_EMBED_MAX_ALLOWED_DIMS           8u

/* Optional custom allocator hooks (defaults to standard malloc/free; enables deterministic OOM tests). */
typedef struct {
    void *(*malloc_fn)(size_t bytes, void *ctx);
    void  (*free_fn)(void *ptr, void *ctx);
    void   *ctx;
} TriPiEmbedAllocOps;

/* Optional accelerated row dequantizer callback (returns 0 on success, <0 on error). */
typedef int (*TriPiEmbedDequantRowsFn)(
    const uint8_t *table_ptr,
    int32_t ggml_type,
    const int32_t *row_ids,
    int32_t n_rows,
    int32_t hidden_dim,
    float *out_f32,
    void *ctx
);

/* Configuration for static-table embedding provider (zero-initialize for safe defaults). */
typedef struct {
    int32_t                 default_dim;          /* 0 -> hidden_dim; else must be in [1, hidden_dim] */
    int32_t                 allowed_dims[TRIPI_EMBED_MAX_ALLOWED_DIMS];
    size_t                  n_allowed_dims;       /* 0 -> { default_dim, hidden_dim } deduplicated */
    int32_t                 max_tokens_per_input; /* 0 -> 256 (clamped to [1, 256]) */
    size_t                  max_inputs;           /* 0 -> 256 */
    size_t                  max_total_tokens;     /* 0 -> 65536 */
    size_t                  max_input_bytes;      /* 0 -> 1 MiB */
    size_t                  max_total_bytes;      /* 0 -> 8 MiB */
    size_t                  max_output_floats;    /* 0 -> 4M floats */
    size_t                  max_mem_bytes;        /* 0 -> 32 MiB */
    TriPiEmbedAllocOps      alloc;                /* optional; NULL fn -> stdlib malloc/free */
    TriPiEmbedDequantRowsFn dequant_rows_fn;      /* optional; NULL -> portable tripi_gguf_dequant_f32 */
    void                   *dequant_ctx;
} TriPiEmbedStaticConfig;

typedef struct TriPiEmbedStaticProvider TriPiEmbedStaticProvider;

/* Role-aware encode request & response structs. */
typedef struct {
    TriPiEmbedInputKind kind;
    const char         *text;      /* valid when kind == TRIPI_EMBED_INPUT_TEXT */
    size_t              text_len;
    const int32_t      *token_ids; /* valid when kind == TRIPI_EMBED_INPUT_TOKENS */
    size_t              n_tokens;
} TriPiEmbedInput;

typedef struct {
    const char              *model;           /* requested model ID (optional if NULL/empty) */
    TriPiEmbedRole           required_role;   /* TRIPI_EMBED_ROLE_NONE = any embedding role, or explicit */
    const TriPiEmbedInput   *inputs;
    size_t                   n_inputs;
    int32_t                  dimensions;      /* 0 = provider default_dim; else documented dim */
    TriPiEmbedEncodingFormat encoding_format; /* FLOAT or BASE64 */
    TriPiEmbedTruncation     truncation;      /* FIRST_N (default) or REJECT */
    int32_t                  max_tokens;      /* 0 = provider default (256) */
    bool                     normalize;       /* true = L2-normalized unit vector */
} TriPiEmbedRequest;

typedef struct {
    TriPiEmbedRole           role;            /* TRIPI_EMBED_ROLE_STATIC */
    char                     role_label[32];  /* explicit "static" */
    char                     model[128];      /* resolved explicit static model ID */
    size_t                   n_inputs;
    int32_t                  dim;
    float                   *vectors;         /* [n_inputs * dim], owned */
    int32_t                 *prompt_tokens;   /* [n_inputs], pre-truncation token count */
    int32_t                 *used_tokens;     /* [n_inputs], tokens pooled (<= max_tokens) */
    uint8_t                 *truncated;       /* [n_inputs], 1 if truncated */
    int64_t                  total_prompt_tokens;
    int64_t                  total_used_tokens;
    bool                     normalized;
    TriPiEmbedTruncation     truncation;
    int32_t                  max_tokens;
    TriPiEmbedEncodingFormat encoding_format;
    /* Internal allocator binding so tripi_embed_response_free matches provider alloc */
    TriPiEmbedAllocOps       alloc;
} TriPiEmbedResponse;

/* ============================================================================
 * Metadata, Diagnostics & Dtype Validation Helpers
 * ============================================================================ */
const char *tripi_embed_role_name(TriPiEmbedRole role);
const char *tripi_embed_status_name(TriPiEmbedStatus st);
int         tripi_embed_status_http(TriPiEmbedStatus st);

/* Check whether a GGML tensor dtype and hidden width are supported by the checked static provider.
 * Writes row byte stride to *out_row_bytes (if non-NULL). */
bool tripi_embed_static_dtype_supported(int32_t ggml_type, int32_t hidden_dim, size_t *out_row_bytes);

/* ============================================================================
 * Provider Lifecycle
 * ============================================================================ */
/* Open a static-table embedding provider from a GGUF file (loads token_embd.weight + tokenizer).
 * model_id must be explicitly supplied (no generic generative model is implicitly enabled). */
TriPiEmbedStaticProvider *tripi_embed_static_open_gguf(
    const char *model_id,
    const char *gguf_path,
    const TriPiEmbedStaticConfig *cfg_opt,
    char *err_buf,
    size_t err_cap
);

/* Create a static-table embedding provider over a caller-owned embedding matrix and optional tokenizer.
 * Strictly validates table_ptr, table_nbytes, ggml_type, hidden_dim, vocab_size, and allowed_dims. */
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
);

void tripi_embed_static_destroy(TriPiEmbedStaticProvider *prov);

/* Provider read-only metadata accessors */
TriPiEmbedRole tripi_embed_static_role(const TriPiEmbedStaticProvider *prov);
const char    *tripi_embed_static_model_id(const TriPiEmbedStaticProvider *prov);
int32_t        tripi_embed_static_hidden_dim(const TriPiEmbedStaticProvider *prov);
int32_t        tripi_embed_static_default_dim(const TriPiEmbedStaticProvider *prov);
int32_t        tripi_embed_static_vocab_size(const TriPiEmbedStaticProvider *prov);
bool           tripi_embed_static_dim_allowed(const TriPiEmbedStaticProvider *prov, int32_t dim);

/* ============================================================================
 * Role-Aware Encoding Core (Thread-Safe / Read-Only on Provider)
 * ============================================================================ */
void tripi_embed_request_init(TriPiEmbedRequest *req);
void tripi_embed_response_free(TriPiEmbedResponse *resp);

/* Validate model ID and role compatibility BEFORE any encoding.
 * Returns TRIPI_EMBED_ERR_UNSUPPORTED_MODEL (HTTP 400) for TRIPI_EMBED_ROLE_NONE. */
TriPiEmbedStatus tripi_embed_check_model_role(
    const char *requested_model,
    const char *served_model_id,
    TriPiEmbedRole served_role,
    bool ollama_tag_match,
    char *err_buf,
    size_t err_cap
);

/* Encode inputs using the checked static-table provider.
 * NEVER falls back to hash vectors. Fails explicitly on any invalid input, invalid ID,
 * degenerate/zero/nonfinite norm, budget violation, or OOM. */
TriPiEmbedStatus tripi_embed_static_encode(
    const TriPiEmbedStaticProvider *prov,
    const TriPiEmbedRequest *req,
    TriPiEmbedResponse *out_resp,
    char *err_buf,
    size_t err_cap
);

/* Ollama TriPiOllamaBackend::embed-compatible callback adapter.
 * Pass TriPiEmbedStaticProvider* as `user`. */
int tripi_embed_static_ollama_callback(
    void *user,
    const char *const *inputs,
    size_t n_inputs,
    float **out_vecs,
    int *out_dim,
    int *out_prompt_tokens,
    char *err_msg,
    size_t err_cap
);

/* ============================================================================
 * IEEE-754 Little-Endian Float32 Base64 Serialization Helpers
 * ============================================================================ */
char *tripi_embed_base64_encode_f32_le(const float *vals, size_t count, size_t *out_len);
int   tripi_embed_base64_decode_f32_le(const char *b64, size_t b64_len,
                                       float **out_vals, size_t *out_count);

/* ============================================================================
 * OpenAI (/v1/embeddings, /embedding) & Ollama (/api/embed, /api/embeddings)
 * End-to-End JSON Request Validation, Execution & Serialization Helpers
 * ============================================================================ */

/* Format an already-computed TriPiEmbedResponse into OpenAI JSON (float or base64,
 * preserving exact order and explicit "static" metadata). */
int tripi_embed_format_openai_response(
    const TriPiEmbedResponse *resp,
    TriPiJsonBuf *jb
);

/* Format an already-computed TriPiEmbedResponse into Ollama /api/embed or /api/embeddings JSON. */
int tripi_embed_format_ollama_response(
    const TriPiEmbedResponse *resp,
    bool legacy_single,
    int64_t total_duration_ns,
    int64_t load_duration_ns,
    TriPiJsonBuf *jb
);

/* End-to-end OpenAI /v1/embeddings or /embedding JSON handler helper.
 * When served_role == TRIPI_EMBED_ROLE_NONE or prov_opt == NULL, preserves HTTP 400.
 * Writes HTTP status to *out_http_status and JSON response/error body into out_jb. */
TriPiEmbedStatus tripi_embed_handle_openai_json(
    const TriPiEmbedStaticProvider *prov_opt,
    const char *served_model_id,
    TriPiEmbedRole served_role,
    bool require_model_field,
    const char *body,
    size_t body_len,
    int *out_http_status,
    TriPiJsonBuf *out_jb
);

/* End-to-end Ollama /api/embed (legacy_single=false) or /api/embeddings (legacy_single=true)
 * JSON handler helper. Preserves HTTP 400 for incompatible generative models and HTTP 404
 * for unknown model names (with Ollama :latest tag matching). */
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
);

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_EMBED_STATIC_H */
