/*
 * tripi_bert_enc.h - Real Bidirectional BERT / RoBERTa / XLM-R Encoder (V7).
 *
 * Implements a genuine bidirectional transformer encoder in pure C11 (returns error codes, never terminates):
 *   - Architecture descriptor, strict config validator, and GGUF/in-memory loader
 *     for BERT, RoBERTa, and XLM-R (e.g. bge-m3, xlm-roberta-base/large).
 *   - WordPiece (`##` greedy longest-match) and Unigram (SentencePiece Viterbi)
 *     token preparation with [CLS]/[SEP] (BERT) and <s>/</s> (RoBERTa/XLM-R),
 *     segment/token-type IDs, learned absolute positional embeddings (including
 *     RoBERTa/XLM-R pad_id+1 position offsets), and explicit binary padding masks.
 *   - True UNMASKED BIDIRECTIONAL multi-head self-attention: every non-pad token
 *     attends to BOTH past and future non-pad tokens; padded keys receive -inf
 *     attention mask (proving it is NOT a causal decoder exposing hidden rows).
 *   - Post-norm LayerNorm + exact (erf) or tanh-approx GELU FFN + residuals.
 *   - CLS, attention-masked mean, and attention-masked max pooling + L2 normalization.
 *   - Validated CPU execution modes: cpu_fp32, cpu_f16, cpu_q8_0.
 *   - Capability metadata explicitly reports ONLY demonstrated modes; Zhouyi V3 NPU
 *     mode is explicitly marked unverified/off pending post-CPU-parity CIX P1
 *     qualification (noting the ~667 tok/s figure in docs/SKY1_ACPI_TEST_REPORT.md
 *     is historical and must be re-measured locally).
 */
#ifndef TRIPI_BERT_ENC_H
#define TRIPI_BERT_ENC_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "tripi_executor.h"
#include "tripi_gguf.h"
#include "tripi_registry.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    TRIPI_BERT_ARCH_UNKNOWN     = 0,
    TRIPI_BERT_ARCH_BERT        = 1, /* BERT: [CLS]/[SEP], WordPiece, pos 0..S-1, type_vocab>=1 */
    TRIPI_BERT_ARCH_ROBERTA     = 2, /* RoBERTa: <s>/</s>, pos offset pad_id+1 (byte-level BPE rejected at GGUF open) */
    TRIPI_BERT_ARCH_XLM_ROBERTA = 3, /* XLM-R / bge-m3: <s>/</s>, Unigram, pos offset pad_id+1 */
} TriPiBertArch;

typedef enum {
    TRIPI_BERT_TOK_WORDPIECE = 0, /* BERT WordPiece (## subword continuation) */
    TRIPI_BERT_TOK_UNIGRAM   = 1, /* XLM-R / SentencePiece Unigram Viterbi */
} TriPiBertTokKind;

typedef enum {
    TRIPI_BERT_GELU_EXACT = 0, /* 0.5 * x * (1 + erf(x / sqrt(2))) */
    TRIPI_BERT_GELU_TANH  = 1, /* 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3))) */
} TriPiBertGeluMode;

typedef enum {
    TRIPI_BERT_POOL_CLS  = 0, /* Token 0 ([CLS] / <s>) */
    TRIPI_BERT_POOL_MEAN = 1, /* Attention-masked mean over non-pad tokens */
    TRIPI_BERT_POOL_MAX  = 2, /* Attention-masked element-wise max over non-pad tokens */
} TriPiBertPooling;

typedef enum {
    TRIPI_BERT_DTYPE_F32  = 0, /* IEEE-754 float32 (GGML type 0) */
    TRIPI_BERT_DTYPE_F16  = 1, /* IEEE-754 float16 (GGML type 1) */
    TRIPI_BERT_DTYPE_Q8_0 = 8, /* GGML Q8_0 (32 elems/block, 34 bytes/block) */
} TriPiBertWeightDtype;

typedef enum {
    TRIPI_BERT_OK                  =  0,
    TRIPI_BERT_ERR_INVALID_ARG     = -1,
    TRIPI_BERT_ERR_INVALID_CONFIG  = -2,
    TRIPI_BERT_ERR_UNSUPPORTED     = -3,
    TRIPI_BERT_ERR_BAD_WEIGHTS     = -4,
    TRIPI_BERT_ERR_BAD_TOKEN_ID    = -5,
    TRIPI_BERT_ERR_SEQ_TOO_LONG    = -6,
    TRIPI_BERT_ERR_EMPTY_MASK      = -7,
    TRIPI_BERT_ERR_DEGENERATE_NORM = -8,
    TRIPI_BERT_ERR_OOM             = -9,
} TriPiBertStatus;

#define TRIPI_BERT_MAX_LAYERS 64
#define TRIPI_BERT_MAX_SEQ    32768

typedef struct {
    TriPiBertArch        arch;
    TriPiBertTokKind     tok_kind;
    TriPiBertGeluMode    gelu_mode;
    TriPiBertPooling     default_pooling;
    TriPiBertWeightDtype weight_dtype;

    int32_t              n_layers;
    int32_t              hidden_dim;
    int32_t              n_heads;
    int32_t              ffn_dim;
    int32_t              vocab_size;
    int32_t              max_position_embeddings;
    int32_t              type_vocab_size; /* >= 1 (BERT typically 2, RoBERTa/XLM-R typically 1) */

    /* Special token IDs & learned positional embedding offset */
    int32_t              cls_id;     /* BERT: 101, RoBERTa/XLM-R: 0 (<s>) */
    int32_t              sep_id;     /* BERT: 102, RoBERTa/XLM-R: 2 (</s>) */
    int32_t              pad_id;     /* BERT: 0,   RoBERTa/XLM-R: 1 (<pad>) */
    int32_t              unk_id;     /* BERT: 100, RoBERTa/XLM-R: 3 (<unk>) */
    int32_t              pos_offset; /* 0 for BERT/GGUF-remapped; pad_id+1 (=2) for HF RoBERTa/XLM-R */
    bool                 lowercase;  /* BERT uncased WordPiece */
    bool                 is_bidirectional; /* MUST be true; causal configs are rejected */
    float                layer_norm_eps;
    int32_t              n_threads;  /* 0 or 1 = single-threaded; >1 = TriPiExecutor parallel row split */
} TriPiBertConfig;

/* Explicit capability metadata reporting ONLY demonstrated execution modes. */
typedef struct {
    bool cpu_fp32;
    bool cpu_f16;
    bool cpu_q8_0;
    bool neon_simd;         /* true when compiled with ARMv9.2 NEON SDOT/F16/F32 kernels */
    bool npu_verified;      /* ALWAYS false until post-CPU-parity CIX P1 board qualification */
    bool npu_enabled;       /* ALWAYS false until verified */
    bool gpu_verified;      /* ALWAYS false until verified */
    bool is_bidirectional;  /* ALWAYS true */
    bool supports_wordpiece;
    bool supports_unigram;
    bool supports_cls_pool;
    bool supports_mean_pool;
    bool supports_max_pool;
    char active_mode[32];   /* "cpu_fp32", "cpu_f16", or "cpu_q8_0" */
    char npu_status_note[192];
} TriPiBertCaps;

/* Checked 2D weight matrix view [rows, cols] in F32, F16, or Q8_0 */
typedef struct {
    const void          *data;
    size_t               nbytes;
    int32_t              rows;
    int32_t              cols;
    TriPiBertWeightDtype dtype;
} TriPiBertMatrix;

typedef struct {
    TriPiBertMatrix wq;
    const float    *bq;               /* optional [H] */
    TriPiBertMatrix wk;
    const float    *bk;               /* optional [H] */
    TriPiBertMatrix wv;
    const float    *bv;               /* optional [H] */
    TriPiBertMatrix wo;
    const float    *bo;               /* optional [H] */
    const float    *attn_norm_w;      /* post-attn LayerNorm gamma [H] */
    const float    *attn_norm_b;      /* post-attn LayerNorm beta  [H] */

    TriPiBertMatrix w_up;             /* intermediate dense [FF, H] */
    const float    *b_up;             /* optional [FF] */
    TriPiBertMatrix w_down;           /* output dense [H, FF] */
    const float    *b_down;           /* optional [H] */
    const float    *ffn_norm_w;       /* post-FFN LayerNorm gamma [H] */
    const float    *ffn_norm_b;       /* post-FFN LayerNorm beta  [H] */
} TriPiBertLayerWeights;

typedef struct {
    TriPiBertMatrix              token_embd;      /* [vocab_size, H] */
    TriPiBertMatrix              pos_embd;        /* [max_position_embeddings, H] */
    TriPiBertMatrix              type_embd;       /* optional [type_vocab_size, H] */
    const float                 *embd_norm_w;     /* embedding LayerNorm gamma [H] */
    const float                 *embd_norm_b;     /* embedding LayerNorm beta  [H] */
    const TriPiBertLayerWeights *layers;          /* [n_layers] */
} TriPiBertWeights;

/* ============================================================================
 * WordPiece & Unigram-Compatible Vocabulary / Token Preparation
 * ============================================================================ */
typedef struct TriPiBertVocab TriPiBertVocab;

typedef struct {
    int32_t *token_ids;      /* [seq_len] */
    int32_t *token_type_ids; /* [seq_len] */
    int32_t *position_ids;   /* [seq_len] */
    uint8_t *attention_mask; /* [seq_len], 1 = active non-pad, 0 = pad */
    int32_t  seq_len;        /* total length including optional right padding */
    int32_t  active_len;     /* count of active non-pad tokens */
    bool     truncated;
} TriPiBertPreparedSeq;

/* Create an in-memory WordPiece or Unigram vocabulary (copies strings and optional scores). */
TriPiBertVocab *tripi_bert_vocab_create(
    TriPiBertTokKind kind,
    const char *const *tokens,
    const float *scores_opt, /* optional [vocab_size]; used by Unigram Viterbi */
    int32_t vocab_size,
    int32_t unk_id,
    bool lowercase,
    char *err_buf,
    size_t err_cap
);

/* Load a WordPiece or Unigram vocabulary from GGUF. Inspects tokenizer.ggml.model
 * when present and rejects unsupported byte-level BPE ("gpt2"/"bpe") models. */
TriPiBertVocab *tripi_bert_vocab_from_gguf(
    const TriPiGguf *g,
    TriPiBertTokKind kind,
    bool lowercase,
    char *err_buf,
    size_t err_cap
);

void tripi_bert_vocab_destroy(TriPiBertVocab *vocab);

/* Tokenize raw UTF-8 text into content token IDs (without [CLS]/[SEP]/<s>/</s> framing).
 * Returns token count >= 0, or <0 on error. Caller frees *out_ids via free(). */
int32_t tripi_bert_vocab_encode(
    const TriPiBertVocab *vocab,
    const char *text,
    size_t text_len,
    int32_t **out_ids
);

/* Prepare token_ids, token_type_ids, position_ids, and binary attention_mask for a single
 * sequence or pair (ids_b_opt != NULL) with architecture-exact [CLS]/[SEP] or <s>/</s> framing,
 * truncation to max_seq_len, and optional right-padding to pad_to_len. */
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
);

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
);

void tripi_bert_prepared_free(TriPiBertPreparedSeq *seq);

/* ============================================================================
 * Config Validation, Capabilities, Packing & Registry Descriptor Helpers
 * ============================================================================ */
void tripi_bert_config_init(TriPiBertConfig *cfg, TriPiBertArch arch);
TriPiBertStatus tripi_bert_validate_config(const TriPiBertConfig *cfg, char *err_buf, size_t err_cap);
void tripi_bert_query_caps(const TriPiBertConfig *cfg_opt, TriPiBertCaps *out_caps);

const char *tripi_bert_arch_name(TriPiBertArch arch);
const char *tripi_bert_dtype_name(TriPiBertWeightDtype dt);
const char *tripi_bert_pooling_name(TriPiBertPooling pool);
const char *tripi_bert_status_name(TriPiBertStatus st);

/* Compute exact required byte size of a [rows, cols] matrix for dtype, or 0 if invalid. */
size_t tripi_bert_matrix_nbytes(int32_t rows, int32_t cols, TriPiBertWeightDtype dtype);

/* Portable exact row packers for F16 and Q8_0 (used for model quantization & parity tests). */
int tripi_bert_pack_f16_matrix(const float *src, int32_t rows, int32_t cols, uint16_t *dst);
int tripi_bert_pack_q8_0_matrix(const float *src, int32_t rows, int32_t cols, uint8_t *dst);

/* Return a TriPiArchDescriptor for BERT/RoBERTa/XLM-R bidirectional encoders (for registry interop). */
TriPiArchDescriptor tripi_bert_arch_descriptor(void);

/* ============================================================================
 * Bidirectional Encoder Lifecycle & Forward Execution
 * ============================================================================ */
typedef struct TriPiBertEncoder TriPiBertEncoder;

/* Create a validated bidirectional encoder over caller-owned weights (borrowed; caller keeps
 * weight buffers alive for encoder lifetime). Validates every matrix shape, dtype, and byte size. */
TriPiBertEncoder *tripi_bert_enc_create(
    const TriPiBertConfig *cfg,
    const TriPiBertWeights *weights,
    char *err_buf,
    size_t err_cap
);

/* Load a real BERT / RoBERTa / XLM-R checkpoint from GGUF (owns GGUF mmap + norm copies).
 * Inspects tokenizer.ggml.model (when present) and rejects unsupported byte-level BPE
 * ("gpt2"/"bpe") models cleanly at open time while supporting WordPiece and Unigram/SPM. */
TriPiBertEncoder *tripi_bert_enc_open_gguf(
    const char *gguf_path,
    char *err_buf,
    size_t err_cap
);

void tripi_bert_enc_destroy(TriPiBertEncoder *enc);

const TriPiBertConfig *tripi_bert_enc_config(const TriPiBertEncoder *enc);
const TriPiBertVocab  *tripi_bert_enc_vocab(const TriPiBertEncoder *enc);
void                   tripi_bert_enc_caps(const TriPiBertEncoder *enc, TriPiBertCaps *out_caps);

/* Optional thread / executor configuration (configure BEFORE concurrent forward calls).
 * n_threads <= 1 disables parallel dispatch; > 1 enables TriPiExecutor parallel row split
 * when TriPiExecutor is linked. Borrowed executor stays owned by caller. */
int                    tripi_bert_enc_set_threads(TriPiBertEncoder *enc, int32_t n_threads);
int                    tripi_bert_enc_set_executor(TriPiBertEncoder *enc, TriPiExecutor *borrowed_exec);
int32_t                tripi_bert_enc_effective_threads(const TriPiBertEncoder *enc);

/* Execute the genuine unmasked bidirectional encoder forward pass on a prepared sequence.
 * Optional outputs (any may be NULL if not needed):
 *   - out_layer_hidden_opt : [n_layers * seq_len * H] float32 per-layer hidden states
 *   - out_final_hidden_opt : [seq_len * H] float32 final layer hidden states
 *   - out_pooled_opt       : [H] float32 pooled (and optionally L2-normalized) embedding
 *
 * Thread-safe: allocates per-call scratch cleanly with no mutable shared state on enc. */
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
);

/* Direct drop-in callback matching V2 TriPiEmbedBackendOps::forward_hidden so a real
 * bidirectional BERT/XLM-R encoder can be driven through TriPiEmbedProvider & TriPiEmbedOwner. */
int tripi_bert_enc_forward_hidden_cb(
    void *ctx,
    const int32_t *token_ids,
    const uint8_t *attention_mask_opt,
    int32_t n_tokens,
    bool want_all_hidden,
    float *out_hidden,
    char *err_buf,
    size_t err_cap
);

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_BERT_ENC_H */
