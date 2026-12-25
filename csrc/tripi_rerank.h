/*
 * tripi_rerank.h - Reference-Scored Cross-Encoder Reranking Engine & API (V4).
 *
 * Implements genuine cross-encoder reranking with strict invariants:
 *   - NEVER substitutes embedding cosine similarity for a trained cross-encoder score!
 *     Embedding-only models (TRIPI_RERANK_ROLE_EMBED_ONLY, TRIPI_MODEL_ROLE_EMBED,
 *     TRIPI_MODEL_ROLE_EMBED_STATIC, TRIPI_EMBED_ROLE_STATIC, TRIPI_EMBED_ROLE_CONTEXTUAL)
 *     are explicitly rejected with TRIPI_RERANK_ERR_EMBED_NOT_RERANKER (HTTP 400).
 *   - Supports documented cross-encoder scoring modes:
 *       (a) Sequence-classification head logit:
 *             - CLS_SIGMOID  : 1-logit head -> sigmoid(logit / temp)
 *             - CLS_SOFTMAX2 : 2-class head [neg, pos] -> softmax(pos) = sigmoid((pos - neg)/temp)
 *       (b) Generative yes/no label-logit rule:
 *             - LABEL_YESNO  : log P(yes) - log P(no) -> sigmoid((log P(yes) - log P(no)) / temp)
 *               computed from either direct (no_logit, yes_logit) or full-vocabulary logits
 *               with numerically stable double-precision logsumexp.
 *   - Deterministic pair formatting (query + sep + document) and query-preserving
 *     max-token truncation (documents are truncated before query budget is cut).
 *   - Deterministic score normalization and exact stable tie ordering:
 *       primary key   : relevance_score descending
 *       tie-break key : original_index ascending
 *   - Full Cohere/Jina-compatible `/v1/rerank` and `/rerank` strict JSON request
 *     parser & response serializer enforcing input/document count/byte bounds,
 *     `max_chunks_per_doc` validation/rejection, and mid-request cooperative cancellation.
 *   - Clean backend callback interface (TriPiRerankScorerFn) plus native adapters for
 *     tripi_bert_enc.h (bidirectional BERT/RoBERTa/XLM-R cross-encoder with linear head)
 *     and causal yes/no label-logit engines.
 *
 * Pure C11, C++17-header compatible; returns typed error codes and never terminates the process.
 */
#ifndef TRIPI_RERANK_H
#define TRIPI_RERANK_H

#include <stdbool.h>
#include <stddef.h>
#include <stdlib.h>
#include <stdint.h>

#include "tripi_bert_enc.h"
#include "tripi_embed_static.h"
#include "tripi_json.h"
#include "tripi_model_manager.h"
#include "tripi_tokenizer.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Bounds, Roles, Scoring Modes & Status Codes
 * ============================================================================ */
#define TRIPI_RERANK_DEFAULT_MAX_DOCS        256u
#define TRIPI_RERANK_HARD_MAX_DOCS           2048u
#define TRIPI_RERANK_DEFAULT_MAX_QUERY_BYTES (64u * 1024u)
#define TRIPI_RERANK_DEFAULT_MAX_DOC_BYTES   (256u * 1024u)
#define TRIPI_RERANK_DEFAULT_MAX_TOTAL_BYTES (8u * 1024u * 1024u)
#define TRIPI_RERANK_DEFAULT_MAX_SEQ_TOKENS  512
#define TRIPI_RERANK_HARD_MAX_SEQ_TOKENS     32768

typedef enum {
    TRIPI_RERANK_ROLE_NONE          = 0, /* Generic generative model (not a reranker) -> HTTP 400 */
    TRIPI_RERANK_ROLE_EMBED_ONLY    = 1, /* Static/contextual embedder (NEVER allowed as reranker!) -> HTTP 400 */
    TRIPI_RERANK_ROLE_CROSS_ENCODER = 2, /* Trained bidirectional cross-encoder with classification head */
    TRIPI_RERANK_ROLE_LABEL_LOGIT   = 3, /* Trained generative cross-encoder with yes/no label-logit rule */
} TriPiRerankRole;

typedef enum {
    TRIPI_RERANK_SCORE_CLS_SIGMOID  = 1, /* 1-logit head -> sigmoid(logit / temperature) */
    TRIPI_RERANK_SCORE_CLS_SOFTMAX2 = 2, /* 2-class head [neg, pos] -> softmax(pos) */
    TRIPI_RERANK_SCORE_LABEL_YESNO  = 3, /* log P(yes) - log P(no) -> sigmoid(diff / temperature) */
} TriPiRerankScoreMode;

typedef enum {
    TRIPI_RERANK_NORM_PROBABILITY = 0, /* Default: sigmoid / 2-class softmax probability in [0, 1] */
    TRIPI_RERANK_NORM_RAW_LOGIT   = 1, /* Opt-in: finite unnormalized logit / log-odds margin */
} TriPiRerankNormMode;

typedef enum {
    TRIPI_RERANK_PAIR_BERT    = 0, /* [CLS] + query + [SEP] + doc + [SEP] (seg 0 / seg 1) */
    TRIPI_RERANK_PAIR_ROBERTA = 1, /* <s> + query + </s> + </s> + doc + </s> (seg 0) */
    TRIPI_RERANK_PAIR_CAUSAL  = 2, /* prefix + query + sep + doc + suffix */
} TriPiRerankPairFormat;

typedef enum {
    TRIPI_RERANK_OK                     =   0,
    TRIPI_RERANK_ERR_INVALID_ARG        =  -1, /* HTTP 400 */
    TRIPI_RERANK_ERR_INVALID_JSON       =  -2, /* HTTP 400 */
    TRIPI_RERANK_ERR_UNSUPPORTED_MODEL  =  -3, /* HTTP 400: non-reranker model */
    TRIPI_RERANK_ERR_EMBED_NOT_RERANKER =  -4, /* HTTP 400: explicit refusal to substitute embedding cosine */
    TRIPI_RERANK_ERR_MODEL_NOT_FOUND    =  -5, /* HTTP 404 */
    TRIPI_RERANK_ERR_EMPTY_QUERY        =  -6, /* HTTP 400 */
    TRIPI_RERANK_ERR_EMPTY_DOCUMENTS    =  -7, /* HTTP 400 */
    TRIPI_RERANK_ERR_BUDGET_EXCEEDED    =  -8, /* HTTP 413: doc count / byte bounds exceeded */
    TRIPI_RERANK_ERR_UNSUPPORTED_OPTION =  -9, /* HTTP 400: e.g. max_chunks_per_doc > 1 */
    TRIPI_RERANK_ERR_NONFINITE          = -10, /* HTTP 422: NaN/Inf logit or score */
    TRIPI_RERANK_ERR_BACKEND            = -11, /* HTTP 500: backend scorer failure */
    TRIPI_RERANK_ERR_CANCELLED          = -12, /* HTTP 499: cancelled mid-request */
    TRIPI_RERANK_ERR_OOM                = -13, /* HTTP 500 */
} TriPiRerankStatus;

const char *tripi_rerank_role_name(TriPiRerankRole role);
const char *tripi_rerank_score_mode_name(TriPiRerankScoreMode mode);
const char *tripi_rerank_norm_mode_name(TriPiRerankNormMode mode);
const char *tripi_rerank_status_name(TriPiRerankStatus st);
int         tripi_rerank_status_http(TriPiRerankStatus st);

/* Explicitly reject embedding-only or generic generative roles as rerankers.
 * NEVER allows cosine similarity substitution. */
TriPiRerankStatus tripi_rerank_check_role(
    TriPiRerankRole rerank_role,
    char *err_buf,
    size_t err_cap
);

TriPiRerankStatus tripi_rerank_check_catalog_and_embed_role(
    TriPiModelRole catalog_role,
    TriPiEmbedRole embed_role,
    char *err_buf,
    size_t err_cap
);

/* ============================================================================
 * Deterministic Pair Formatting & Query-Preserving Truncation
 * ============================================================================ */
typedef struct {
    int32_t *token_ids;      /* [seq_len] */
    int32_t *token_type_ids; /* [seq_len] */
    uint8_t *attention_mask; /* [seq_len], 1 = active */
    int32_t  seq_len;
    int32_t  query_tokens_kept;
    int32_t  doc_tokens_kept;
    bool     query_truncated;
    bool     doc_truncated;
} TriPiRerankPreparedPair;

/* Format query + sep + document deterministically into UTF-8 buffer.
 * Preserves query bytes up to max_query_bytes (snapped to UTF-8 boundary) before truncating doc.
 * Returns byte length written (excluding NUL), or -1 on invalid args / insufficient buffer. */
int tripi_rerank_format_pair_text(
    const char *prefix_opt,
    const char *query,
    size_t query_len,
    const char *sep_opt,
    const char *doc,
    size_t doc_len,
    const char *suffix_opt,
    size_t max_total_bytes,
    size_t max_query_bytes,
    char *out_buf,
    size_t out_cap,
    bool *out_query_truncated,
    bool *out_doc_truncated
);

/* Prepare token pair with query-preserving max-token truncation:
 *   - BERT    : [CLS] + query + [SEP] + doc + [SEP]  (3 special tokens)
 *   - ROBERTA : <s> + query + </s> + </s> + doc + </s> (4 special tokens)
 *   - CAUSAL  : prefix_ids + query + sep_ids + doc + suffix_ids
 * Query tokens are preserved up to max_query_tokens (0 -> content_budget) before any query
 * token is truncated; document tokens fill remaining content budget and are truncated first. */
TriPiRerankStatus tripi_rerank_prepare_pair_tokens(
    TriPiRerankPairFormat format,
    const int32_t *query_ids,
    int32_t n_query,
    const int32_t *doc_ids,
    int32_t n_doc,
    int32_t cls_or_bos_id,
    int32_t sep_or_eos_id,
    const int32_t *prefix_ids_opt,
    int32_t n_prefix,
    const int32_t *sep_ids_opt,
    int32_t n_sep,
    const int32_t *suffix_ids_opt,
    int32_t n_suffix,
    int32_t max_seq_len,
    int32_t max_query_tokens,
    TriPiRerankPreparedPair *out_pair,
    char *err_buf,
    size_t err_cap
);

void tripi_rerank_prepared_pair_free(TriPiRerankPreparedPair *pair);

/* ============================================================================
 * Reference Cross-Encoder Scoring Math Primitives (Double Precision)
 * ============================================================================ */

/* Numerically stable sigmoid(x) in double precision; rejects non-finite x. */
TriPiRerankStatus tripi_rerank_score_cls_sigmoid(
    double logit,
    double temperature,
    TriPiRerankNormMode norm_mode,
    double *out_score,
    char *err_buf,
    size_t err_cap
);

/* 2-class softmax relevance score: softmax([neg_logit, pos_logit])[1] = sigmoid((pos - neg)/T). */
TriPiRerankStatus tripi_rerank_score_cls_softmax2(
    double neg_logit,
    double pos_logit,
    double temperature,
    TriPiRerankNormMode norm_mode,
    double *out_score,
    char *err_buf,
    size_t err_cap
);

/* Generative yes/no label-logit rule from pre-extracted (no_logit, yes_logit) or
 * log-probabilities: score = sigmoid((yes_logit - no_logit) / temperature). */
TriPiRerankStatus tripi_rerank_score_label_yesno(
    double no_logit,
    double yes_logit,
    double temperature,
    TriPiRerankNormMode norm_mode,
    double *out_score,
    char *err_buf,
    size_t err_cap
);

/* Generative yes/no label-logit rule directly from full-vocabulary logits:
 * computes log P(yes) and log P(no) via exact logsumexp over vocab_size,
 * verifies all vocab logits are finite, and returns sigmoid((log P(yes) - log P(no)) / T). */
TriPiRerankStatus tripi_rerank_score_label_yesno_vocab(
    const float *vocab_logits,
    int32_t vocab_size,
    int32_t yes_token_id,
    int32_t no_token_id,
    double temperature,
    TriPiRerankNormMode norm_mode,
    double *out_score,
    double *out_log_p_yes_opt,
    double *out_log_p_no_opt,
    char *err_buf,
    size_t err_cap
);

/* ============================================================================
 * Backend Callback Interface & Reranker Runtime
 * ============================================================================ */
typedef struct {
    size_t      doc_index;
    const char *query;
    size_t      query_len;
    const char *document;
    size_t      document_len;
    const char *formatted_pair;    /* optional deterministic "prefix + query + sep + doc + suffix" */
    size_t      formatted_pair_len;
    bool        query_truncated;
    bool        doc_truncated;
} TriPiRerankPairInput;

typedef struct {
    double       logits[2];         /* CLS_SIGMOID: logits[0]; CLS_SOFTMAX2: [neg, pos]; LABEL_YESNO: [no, yes] */
    int          n_logits;          /* 1 or 2 when direct logits provided; 0 if full_vocab_logits supplied */
    const float *full_vocab_logits; /* optional [vocab_size] borrowed buffer for exact vocab log-softmax */
    int32_t      vocab_size;
    int32_t      prompt_tokens;     /* tokens consumed scoring this pair (for usage accounting) */
    bool         truncated;         /* true if query or document was truncated by backend */
} TriPiRerankRawOutput;

typedef int (*TriPiRerankScorerFn)(
    void *ctx,
    const TriPiRerankPairInput *pair,
    TriPiRerankRawOutput *out_raw,
    char *err_buf,
    size_t err_cap
);

typedef bool (*TriPiRerankCancelFn)(void *ctx);

typedef struct {
    TriPiRerankRole       role;             /* MUST be CROSS_ENCODER or LABEL_LOGIT */
    TriPiRerankScoreMode  score_mode;       /* CLS_SIGMOID, CLS_SOFTMAX2, or LABEL_YESNO */
    TriPiRerankNormMode   norm_mode;        /* PROBABILITY (default) or RAW_LOGIT */
    double                temperature;      /* > 0 (default 1.0) */
    int32_t               yes_token_id;     /* used when score_mode == LABEL_YESNO with full_vocab_logits */
    int32_t               no_token_id;      /* used when score_mode == LABEL_YESNO with full_vocab_logits */

    /* Pair text formatting defaults passed to scorer callback */
    const char           *pair_prefix;      /* optional */
    const char           *pair_sep;         /* default "\n" */
    const char           *pair_suffix;      /* optional */

    /* Strict admission & safety bounds */
    size_t                max_documents;    /* 0 -> 256 (clamped [1, 2048]) */
    size_t                max_query_bytes;  /* 0 -> 64 KiB */
    size_t                max_doc_bytes;    /* 0 -> 256 KiB */
    size_t                max_total_bytes;  /* 0 -> 8 MiB */
    int32_t               max_chunks_per_doc_limit; /* 0 -> 1 (reject > 1 cleanly) */
    bool                  reject_empty_document;    /* false = score empty doc safely; true = HTTP 400 */
    bool                  own_backend;
    void                (*destroy_backend)(void *ctx);
} TriPiRerankConfig;

typedef struct {
    const char *text;
    size_t      len;
} TriPiRerankDocView;

typedef struct {
    const char               *model;              /* optional if not required by endpoint */
    const char               *query;
    size_t                    query_len;
    const TriPiRerankDocView *documents;
    size_t                    n_documents;
    size_t                    top_n;              /* 0 = return all n_documents */
    bool                      return_documents;
    int32_t                   max_chunks_per_doc; /* 0 = omitted (default 1); > limit rejected */
} TriPiRerankRequest;

typedef struct {
    size_t  index;           /* original document index (0 .. n_documents - 1) */
    double  relevance_score; /* finite normalized score */
    char   *document_text;   /* owned copy iff return_documents == true, else NULL */
    size_t  document_len;
} TriPiRerankResultItem;

typedef struct {
    char                   model[128];
    TriPiRerankRole        role;
    TriPiRerankScoreMode   score_mode;
    TriPiRerankResultItem *results;
    size_t                 n_results;
    size_t                 documents_scored;
    size_t                 documents_truncated;
    int64_t                total_tokens;
    bool                   return_documents;
} TriPiRerankResponse;

typedef struct TriPiReranker TriPiReranker;

void tripi_rerank_config_init(TriPiRerankConfig *cfg);
void tripi_rerank_request_init(TriPiRerankRequest *req);
void tripi_rerank_response_free(TriPiRerankResponse *resp);

TriPiReranker *tripi_reranker_create(
    const char *model_id,
    TriPiRerankScorerFn scorer_fn,
    void *scorer_ctx,
    const TriPiRerankConfig *cfg,
    char *err_buf,
    size_t err_cap
);

void tripi_reranker_destroy(TriPiReranker *rr);

const char          *tripi_reranker_model_id(const TriPiReranker *rr);
TriPiRerankRole      tripi_reranker_role(const TriPiReranker *rr);
TriPiRerankScoreMode tripi_reranker_score_mode(const TriPiReranker *rr);

/* Execute cross-encoder reranking with strict bounds, mid-request cancellation,
 * reference score normalization, stable tie ordering (score desc, index asc), and top_n. */
TriPiRerankStatus tripi_reranker_score(
    const TriPiReranker *rr,
    const TriPiRerankRequest *req,
    TriPiRerankCancelFn cancel_fn,
    void *cancel_ctx,
    TriPiRerankResponse *out_resp,
    char *err_buf,
    size_t err_cap
);

/* ============================================================================
 * Native Hook 1: Bidirectional Encoder (tripi_bert_enc.h) + Classification Head
 * ============================================================================ */
typedef struct {
    const TriPiBertEncoder *encoder;          /* validated bidirectional encoder (borrowed) */
    const TriPiBertVocab   *vocab_opt;        /* optional; defaults to tripi_bert_enc_vocab(encoder) */
    TriPiBertPooling        pooling;          /* default TRIPI_BERT_POOL_CLS */
    const float            *head_weight;      /* [num_classes * hidden_dim], row-major (borrowed) */
    const float            *head_bias_opt;    /* optional [num_classes] (borrowed) */
    int32_t                 hidden_dim;       /* must match encoder hidden_dim */
    int32_t                 num_classes;      /* 1 (CLS_SIGMOID) or 2 (CLS_SOFTMAX2: [neg, pos]) */
    int32_t                 max_seq_len;      /* 0 -> encoder max_position_embeddings */
    int32_t                 max_query_tokens; /* 0 -> preserve full query up to content budget */
    const float            *pooler_weight;    /* optional [hidden_dim * hidden_dim], row-major: tanh(W*h + b) (borrowed) */
    const float            *pooler_bias_opt;  /* optional [hidden_dim], applied when pooler_weight != NULL (borrowed) */
} TriPiRerankBertCtx;

/* Drop-in TriPiRerankScorerFn using a genuine bidirectional BERT/RoBERTa/XLM-R encoder
 * and a trained linear sequence-classification head. */
int tripi_rerank_bert_score_fn(
    void *ctx,
    const TriPiRerankPairInput *pair,
    TriPiRerankRawOutput *out_raw,
    char *err_buf,
    size_t err_cap
);

/* ============================================================================
 * Native Hook 2: Causal Yes/No Label-Logit Engine Adapter
 * ============================================================================ */
typedef int (*TriPiRerankCausalLogitsFn)(
    void *engine_ctx,
    const int32_t *token_ids,
    int32_t n_tokens,
    float *out_logits,
    int32_t vocab_size,
    char *err_buf,
    size_t err_cap
);

typedef struct {
    TriPiRerankCausalLogitsFn eval_logits_fn;
    void                     *engine_ctx;
    const TriPiTokenizer     *tok;              /* required to tokenize prefix/query/sep/doc/suffix */
    int32_t                   vocab_size;
    int32_t                   yes_token_id;
    int32_t                   no_token_id;
    const char               *pair_prefix_opt;
    const char               *pair_sep_opt;
    const char               *pair_suffix_opt;
    int32_t                   max_seq_len;      /* 0 -> 512 */
    int32_t                   max_query_tokens; /* 0 -> preserve query up to content budget */
    bool                      add_bos;
} TriPiRerankCausalCtx;

/* Drop-in TriPiRerankScorerFn computing exact log P(yes) and log P(no) from full-vocab logits. */
int tripi_rerank_causal_score_fn(
    void *ctx,
    const TriPiRerankPairInput *pair,
    TriPiRerankRawOutput *out_raw,
    char *err_buf,
    size_t err_cap
);

/* ============================================================================
 * Cohere / Jina-Compatible `/v1/rerank` & `/rerank` JSON Parser & Serializer
 * ============================================================================ */
int tripi_rerank_format_json_response(
    const TriPiRerankResponse *resp,
    const char *request_id_opt,
    TriPiJsonBuf *out_jb
);

/* End-to-end `/v1/rerank` and `/rerank` JSON handler.
 * Enforces explicit role check (rejecting TRIPI_RERANK_ROLE_EMBED_ONLY with HTTP 400),
 * strict JSON parsing, model matching, document/byte/chunk bounds, cancellation, and
 * Cohere/Jina response serialization. */
TriPiRerankStatus tripi_rerank_handle_json(
    const TriPiReranker *rr_opt,
    const char *served_model_id,
    TriPiRerankRole served_role,
    bool require_model_field,
    const char *body,
    size_t body_len,
    TriPiRerankCancelFn cancel_fn,
    void *cancel_ctx,
    int *out_http_status,
    TriPiJsonBuf *out_jb
);

/* Optional inline TriPiEngine adapter when tripi_engine_c.h is included */
#ifdef TRIPI_ENGINE_C_H
static inline int tripi_rerank_engine_eval_logits_adapter(
    void *engine_ctx,
    const int32_t *token_ids,
    int32_t n_tokens,
    float *out_logits,
    int32_t vocab_size,
    char *err_buf,
    size_t err_cap
) {
    TriPiEngine *eng = (TriPiEngine *)engine_ctx;
    if (!eng || !token_ids || n_tokens <= 0 || !out_logits || vocab_size <= 0) {
        if (err_buf && err_cap > 0u) snprintf(err_buf, err_cap, "invalid engine logits adapter args");
        return -1;
    }
    TriPiEngineInfo einfo;
    memset(&einfo, 0, sizeof(einfo));
    tripi_engine_info(eng, &einfo);
    if (einfo.H <= 0 || einfo.vocab <= 0 || einfo.vocab > vocab_size) {
        if (err_buf && err_cap > 0u) snprintf(err_buf, err_cap, "engine geometry mismatch for rerank logits");
        return -1;
    }
    float *h = (float *)malloc((size_t)einfo.H * sizeof(float));
    if (!h) {
        if (err_buf && err_cap > 0u) snprintf(err_buf, err_cap, "OOM allocating rerank hidden state");
        return -1;
    }
    tripi_engine_reset(eng);
    int rc = tripi_engine_prefill_ex(eng, token_ids, (int)n_tokens, 0, false, h, NULL);
    if (rc == 0) {
        rc = tripi_engine_logits(eng, h, out_logits);
    }
    free(h);
    if (rc != 0 && err_buf && err_cap > 0u) {
        snprintf(err_buf, err_cap, "engine prefill logits failed (rc=%d)", rc);
    }
    return rc;
}
#endif /* TRIPI_ENGINE_C_H */

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_RERANK_H */
