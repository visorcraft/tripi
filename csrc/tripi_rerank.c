/*
 * tripi_rerank.c - Reference-Scored Cross-Encoder Reranking Engine & API (V4).
 */
#define _GNU_SOURCE

#include "tripi_rerank.h"

#include <ctype.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ============================================================================
 * Internal Helpers (Errors, UTF-8 Snap, Stable Sigmoid, Validation)
 * ============================================================================ */
static void rr_set_err(char *buf, size_t cap, const char *fmt, ...) {
    if (!buf || cap == 0u) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, cap, fmt, ap);
    va_end(ap);
}

static bool rr_model_id_valid(const char *s) {
    if (!s || !s[0]) return false;
    size_t len = strnlen(s, 128u);
    if (len == 0u || len >= 128u) return false;
    for (size_t i = 0; i < len; i++) {
        unsigned char c = (unsigned char)s[i];
        if (c < 0x21u || c == 0x7Fu) return false;
    }
    return true;
}

static size_t rr_utf8_snap(const char *s, size_t len, size_t off) {
    if (!s || off >= len) return len;
    while (off > 0u && (((unsigned char)s[off] & 0xC0u) == 0x80u)) {
        off--;
    }
    return off;
}

static double rr_stable_sigmoid(double x) {
    if (x >= 0.0) {
        double z = exp(-x);
        return 1.0 / (1.0 + z);
    }
    double z = exp(x);
    return z / (1.0 + z);
}

/* ============================================================================
 * Enum Name Helpers, HTTP Mapping & Role Enforcement
 * ============================================================================ */
const char *tripi_rerank_role_name(TriPiRerankRole role) {
    switch (role) {
        case TRIPI_RERANK_ROLE_CROSS_ENCODER: return "cross_encoder";
        case TRIPI_RERANK_ROLE_LABEL_LOGIT:   return "label_logit";
        case TRIPI_RERANK_ROLE_EMBED_ONLY:    return "embed_only";
        case TRIPI_RERANK_ROLE_NONE:
        default:                              return "none";
    }
}

const char *tripi_rerank_score_mode_name(TriPiRerankScoreMode mode) {
    switch (mode) {
        case TRIPI_RERANK_SCORE_CLS_SIGMOID:  return "cls_sigmoid";
        case TRIPI_RERANK_SCORE_CLS_SOFTMAX2: return "cls_softmax2";
        case TRIPI_RERANK_SCORE_LABEL_YESNO:  return "label_yesno";
        default:                              return "unknown";
    }
}

const char *tripi_rerank_norm_mode_name(TriPiRerankNormMode mode) {
    switch (mode) {
        case TRIPI_RERANK_NORM_PROBABILITY: return "probability";
        case TRIPI_RERANK_NORM_RAW_LOGIT:   return "raw_logit";
        default:                            return "unknown";
    }
}

const char *tripi_rerank_status_name(TriPiRerankStatus st) {
    switch (st) {
        case TRIPI_RERANK_OK:                     return "ok";
        case TRIPI_RERANK_ERR_INVALID_ARG:        return "invalid_argument";
        case TRIPI_RERANK_ERR_INVALID_JSON:       return "invalid_json";
        case TRIPI_RERANK_ERR_UNSUPPORTED_MODEL:  return "unsupported_model";
        case TRIPI_RERANK_ERR_EMBED_NOT_RERANKER: return "embedding_model_cannot_rerank";
        case TRIPI_RERANK_ERR_MODEL_NOT_FOUND:    return "model_not_found";
        case TRIPI_RERANK_ERR_EMPTY_QUERY:        return "empty_query";
        case TRIPI_RERANK_ERR_EMPTY_DOCUMENTS:    return "empty_documents";
        case TRIPI_RERANK_ERR_BUDGET_EXCEEDED:    return "budget_exceeded";
        case TRIPI_RERANK_ERR_UNSUPPORTED_OPTION: return "unsupported_option";
        case TRIPI_RERANK_ERR_NONFINITE:          return "nonfinite_score";
        case TRIPI_RERANK_ERR_BACKEND:            return "backend_error";
        case TRIPI_RERANK_ERR_CANCELLED:          return "request_cancelled";
        case TRIPI_RERANK_ERR_OOM:                return "out_of_memory";
        default:                                  return "internal_error";
    }
}

int tripi_rerank_status_http(TriPiRerankStatus st) {
    switch (st) {
        case TRIPI_RERANK_OK:                     return 200;
        case TRIPI_RERANK_ERR_INVALID_ARG:
        case TRIPI_RERANK_ERR_INVALID_JSON:
        case TRIPI_RERANK_ERR_UNSUPPORTED_MODEL:
        case TRIPI_RERANK_ERR_EMBED_NOT_RERANKER:
        case TRIPI_RERANK_ERR_EMPTY_QUERY:
        case TRIPI_RERANK_ERR_EMPTY_DOCUMENTS:
        case TRIPI_RERANK_ERR_UNSUPPORTED_OPTION: return 400;
        case TRIPI_RERANK_ERR_MODEL_NOT_FOUND:    return 404;
        case TRIPI_RERANK_ERR_BUDGET_EXCEEDED:    return 413;
        case TRIPI_RERANK_ERR_NONFINITE:          return 422;
        case TRIPI_RERANK_ERR_CANCELLED:          return 499;
        case TRIPI_RERANK_ERR_BACKEND:
        case TRIPI_RERANK_ERR_OOM:
        default:                                  return 500;
    }
}

TriPiRerankStatus tripi_rerank_check_role(
    TriPiRerankRole rerank_role,
    char *err_buf,
    size_t err_cap
) {
    if (rerank_role == TRIPI_RERANK_ROLE_CROSS_ENCODER ||
        rerank_role == TRIPI_RERANK_ROLE_LABEL_LOGIT) {
        return TRIPI_RERANK_OK;
    }
    if (rerank_role == TRIPI_RERANK_ROLE_EMBED_ONLY) {
        rr_set_err(err_buf, err_cap,
                   "embedding-only model cannot be used as a reranker; "
                   "embedding cosine similarity is never substituted for a trained cross-encoder score");
        return TRIPI_RERANK_ERR_EMBED_NOT_RERANKER;
    }
    rr_set_err(err_buf, err_cap,
               "model role \"%s\" does not support cross-encoder reranking",
               tripi_rerank_role_name(rerank_role));
    return TRIPI_RERANK_ERR_UNSUPPORTED_MODEL;
}

static const char *rr_catalog_role_name(TriPiModelRole role) {
    switch (role) {
        case TRIPI_MODEL_ROLE_CHAT:         return "chat";
        case TRIPI_MODEL_ROLE_COMPLETION:   return "completion";
        case TRIPI_MODEL_ROLE_EMBED_STATIC: return "embed_static";
        case TRIPI_MODEL_ROLE_EMBED:        return "embed";
        case TRIPI_MODEL_ROLE_RERANK:       return "rerank";
        case TRIPI_MODEL_ROLE_VISION:       return "vision";
        case TRIPI_MODEL_ROLE_IMAGE:        return "image";
        case TRIPI_MODEL_ROLE_DETECT:       return "detect";
    }
    return "unknown";
}

static const char *rr_embed_role_name(TriPiEmbedRole role) {
    switch (role) {
        case TRIPI_EMBED_ROLE_STATIC:     return "static";
        case TRIPI_EMBED_ROLE_CONTEXTUAL: return "contextual";
        case TRIPI_EMBED_ROLE_NONE:
        default:                          return "none";
    }
}

TriPiRerankStatus tripi_rerank_check_catalog_and_embed_role(
    TriPiModelRole catalog_role,
    TriPiEmbedRole embed_role,
    char *err_buf,
    size_t err_cap
) {
    if (catalog_role == TRIPI_MODEL_ROLE_EMBED ||
        catalog_role == TRIPI_MODEL_ROLE_EMBED_STATIC ||
        embed_role == TRIPI_EMBED_ROLE_STATIC ||
        embed_role == TRIPI_EMBED_ROLE_CONTEXTUAL) {
        rr_set_err(err_buf, err_cap,
                   "embedding-only role (catalog=%s, embed=%s) is rejected for reranking; "
                   "cosine similarity is never substituted for a cross-encoder score",
                   rr_catalog_role_name(catalog_role),
                   rr_embed_role_name(embed_role));
        return TRIPI_RERANK_ERR_EMBED_NOT_RERANKER;
    }
    if (catalog_role != TRIPI_MODEL_ROLE_RERANK) {
        rr_set_err(err_buf, err_cap,
                   "catalog model role \"%s\" is not \"rerank\"",
                   rr_catalog_role_name(catalog_role));
        return TRIPI_RERANK_ERR_UNSUPPORTED_MODEL;
    }
    return TRIPI_RERANK_OK;
}

/* ============================================================================
 * Deterministic Pair Formatting & Query-Preserving Truncation
 * ============================================================================ */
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
) {
    if (out_query_truncated) *out_query_truncated = false;
    if (out_doc_truncated)   *out_doc_truncated   = false;
    if (!query || !out_buf || out_cap == 0u) return -1;
    if (doc_len > 0u && !doc) return -1;

    const char *prefix = prefix_opt ? prefix_opt : "";
    const char *sep    = sep_opt    ? sep_opt    : "\n";
    const char *suffix = suffix_opt ? suffix_opt : "";

    size_t pre_len = strlen(prefix);
    size_t sep_len = strlen(sep);
    size_t suf_len = strlen(suffix);
    if (pre_len > SIZE_MAX - sep_len || pre_len + sep_len > SIZE_MAX - suf_len) return -1;
    size_t overhead = pre_len + sep_len + suf_len;

    size_t hard_cap = out_cap - 1u;
    size_t eff_max  = (max_total_bytes > 0u && max_total_bytes < hard_cap)
                    ? max_total_bytes : hard_cap;
    if (eff_max < overhead) return -1;

    size_t content_budget = eff_max - overhead;
    size_t q_budget = (max_query_bytes > 0u && max_query_bytes < content_budget)
                    ? max_query_bytes : content_budget;

    size_t q_keep = query_len;
    bool q_trunc = false;
    if (q_keep > q_budget) {
        q_keep  = rr_utf8_snap(query, query_len, q_budget);
        q_trunc = true;
    }

    size_t d_budget = content_budget - q_keep;
    size_t d_keep   = doc_len;
    bool d_trunc    = false;
    if (d_keep > d_budget) {
        d_keep  = rr_utf8_snap(doc, doc_len, d_budget);
        d_trunc = true;
    }

    size_t pos = 0u;
    if (pre_len > 0u) { memcpy(out_buf + pos, prefix, pre_len); pos += pre_len; }
    if (q_keep > 0u)  { memcpy(out_buf + pos, query, q_keep);   pos += q_keep; }
    if (sep_len > 0u) { memcpy(out_buf + pos, sep, sep_len);    pos += sep_len; }
    if (d_keep > 0u)  { memcpy(out_buf + pos, doc, d_keep);     pos += d_keep; }
    if (suf_len > 0u) { memcpy(out_buf + pos, suffix, suf_len); pos += suf_len; }
    out_buf[pos] = '\0';

    if (out_query_truncated) *out_query_truncated = q_trunc;
    if (out_doc_truncated)   *out_doc_truncated   = d_trunc;
    if (pos > (size_t)INT32_MAX) return -1;
    return (int)pos;
}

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
) {
    if (!out_pair) {
        rr_set_err(err_buf, err_cap, "out_pair is NULL");
        return TRIPI_RERANK_ERR_INVALID_ARG;
    }
    memset(out_pair, 0, sizeof(*out_pair));

    if (n_query < 0 || n_doc < 0 || (n_query > 0 && !query_ids) || (n_doc > 0 && !doc_ids)) {
        rr_set_err(err_buf, err_cap, "invalid query or document token array");
        return TRIPI_RERANK_ERR_INVALID_ARG;
    }
    if (max_seq_len <= 0 || max_seq_len > TRIPI_RERANK_HARD_MAX_SEQ_TOKENS) {
        rr_set_err(err_buf, err_cap, "invalid max_seq_len=%d", max_seq_len);
        return TRIPI_RERANK_ERR_INVALID_ARG;
    }
    if (max_query_tokens < 0) {
        rr_set_err(err_buf, err_cap, "negative max_query_tokens=%d", max_query_tokens);
        return TRIPI_RERANK_ERR_INVALID_ARG;
    }

    int32_t overhead = 0;
    if (format == TRIPI_RERANK_PAIR_BERT) {
        overhead = 3; /* [CLS], [SEP], [SEP] */
    } else if (format == TRIPI_RERANK_PAIR_ROBERTA) {
        overhead = 4; /* <s>, </s>, </s>, </s> */
    } else if (format == TRIPI_RERANK_PAIR_CAUSAL) {
        if (n_prefix < 0 || n_sep < 0 || n_suffix < 0 ||
            (n_prefix > 0 && !prefix_ids_opt) ||
            (n_sep > 0 && !sep_ids_opt) ||
            (n_suffix > 0 && !suffix_ids_opt)) {
            rr_set_err(err_buf, err_cap, "invalid causal framing token arrays");
            return TRIPI_RERANK_ERR_INVALID_ARG;
        }
        int64_t ov = (int64_t)n_prefix + (int64_t)n_sep + (int64_t)n_suffix;
        if (ov > max_seq_len) {
            rr_set_err(err_buf, err_cap, "causal framing tokens (%lld) exceed max_seq_len (%d)",
                       (long long)ov, max_seq_len);
            return TRIPI_RERANK_ERR_INVALID_ARG;
        }
        overhead = (int32_t)ov;
    } else {
        rr_set_err(err_buf, err_cap, "unknown pair format %d", (int)format);
        return TRIPI_RERANK_ERR_INVALID_ARG;
    }

    if (max_seq_len <= overhead) {
        rr_set_err(err_buf, err_cap, "max_seq_len=%d leaves no room beyond %d framing tokens",
                   max_seq_len, overhead);
        return TRIPI_RERANK_ERR_INVALID_ARG;
    }

    int32_t content_budget = max_seq_len - overhead;
    /* Preserve query budget first: keep up to max_query_tokens (or full content_budget if 0),
     * then fill remaining content budget with document tokens (truncating doc first). */
    int32_t q_budget = (max_query_tokens > 0 && max_query_tokens < content_budget)
                     ? max_query_tokens : content_budget;

    int32_t q_keep  = n_query;
    bool    q_trunc = false;
    if (q_keep > q_budget) {
        q_keep  = q_budget;
        q_trunc = true;
    }

    int32_t d_budget = content_budget - q_keep;
    int32_t d_keep   = n_doc;
    bool    d_trunc  = false;
    if (d_keep > d_budget) {
        d_keep  = d_budget;
        d_trunc = true;
    }

    int32_t total = overhead + q_keep + d_keep;
    if (total <= 0) {
        rr_set_err(err_buf, err_cap, "prepared pair produced zero tokens");
        return TRIPI_RERANK_ERR_INVALID_ARG;
    }

    int32_t *ids  = (int32_t *)malloc((size_t)total * sizeof(int32_t));
    int32_t *tids = (int32_t *)calloc((size_t)total, sizeof(int32_t));
    uint8_t *mask = (uint8_t *)malloc((size_t)total * sizeof(uint8_t));
    if (!ids || !tids || !mask) {
        free(ids);
        free(tids);
        free(mask);
        rr_set_err(err_buf, err_cap, "out of memory preparing rerank token pair");
        return TRIPI_RERANK_ERR_OOM;
    }

    memset(mask, 1u, (size_t)total);
    int32_t pos = 0;

    if (format == TRIPI_RERANK_PAIR_BERT) {
        ids[pos] = cls_or_bos_id; tids[pos] = 0; pos++;
        for (int32_t i = 0; i < q_keep; i++) { ids[pos] = query_ids[i]; tids[pos] = 0; pos++; }
        ids[pos] = sep_or_eos_id; tids[pos] = 0; pos++;
        for (int32_t i = 0; i < d_keep; i++) { ids[pos] = doc_ids[i]; tids[pos] = 1; pos++; }
        ids[pos] = sep_or_eos_id; tids[pos] = 1; pos++;
    } else if (format == TRIPI_RERANK_PAIR_ROBERTA) {
        ids[pos++] = cls_or_bos_id;
        for (int32_t i = 0; i < q_keep; i++) ids[pos++] = query_ids[i];
        ids[pos++] = sep_or_eos_id;
        ids[pos++] = sep_or_eos_id;
        for (int32_t i = 0; i < d_keep; i++) ids[pos++] = doc_ids[i];
        ids[pos++] = sep_or_eos_id;
    } else {
        for (int32_t i = 0; i < n_prefix; i++) ids[pos++] = prefix_ids_opt[i];
        for (int32_t i = 0; i < q_keep; i++)   ids[pos++] = query_ids[i];
        for (int32_t i = 0; i < n_sep; i++)    ids[pos++] = sep_ids_opt[i];
        for (int32_t i = 0; i < d_keep; i++)   ids[pos++] = doc_ids[i];
        for (int32_t i = 0; i < n_suffix; i++) ids[pos++] = suffix_ids_opt[i];
    }

    out_pair->token_ids         = ids;
    out_pair->token_type_ids    = tids;
    out_pair->attention_mask    = mask;
    out_pair->seq_len           = pos;
    out_pair->query_tokens_kept = q_keep;
    out_pair->doc_tokens_kept   = d_keep;
    out_pair->query_truncated   = q_trunc;
    out_pair->doc_truncated     = d_trunc;
    return TRIPI_RERANK_OK;
}

void tripi_rerank_prepared_pair_free(TriPiRerankPreparedPair *pair) {
    if (!pair) return;
    free(pair->token_ids);
    free(pair->token_type_ids);
    free(pair->attention_mask);
    memset(pair, 0, sizeof(*pair));
}

/* ============================================================================
 * Reference Cross-Encoder Scoring Math Primitives
 * ============================================================================ */
static bool rr_valid_temp(double temperature) {
    return isfinite(temperature) && temperature > 0.0;
}

TriPiRerankStatus tripi_rerank_score_cls_sigmoid(
    double logit,
    double temperature,
    TriPiRerankNormMode norm_mode,
    double *out_score,
    char *err_buf,
    size_t err_cap
) {
    if (!out_score) {
        rr_set_err(err_buf, err_cap, "out_score is NULL");
        return TRIPI_RERANK_ERR_INVALID_ARG;
    }
    if (!rr_valid_temp(temperature)) {
        rr_set_err(err_buf, err_cap, "temperature must be finite and > 0");
        return TRIPI_RERANK_ERR_INVALID_ARG;
    }
    if (!isfinite(logit)) {
        rr_set_err(err_buf, err_cap, "classification head logit is non-finite");
        return TRIPI_RERANK_ERR_NONFINITE;
    }
    double val = (norm_mode == TRIPI_RERANK_NORM_RAW_LOGIT)
               ? logit
               : rr_stable_sigmoid(logit / temperature);
    if (!isfinite(val)) {
        rr_set_err(err_buf, err_cap, "computed sigmoid score is non-finite");
        return TRIPI_RERANK_ERR_NONFINITE;
    }
    *out_score = val;
    return TRIPI_RERANK_OK;
}

TriPiRerankStatus tripi_rerank_score_cls_softmax2(
    double neg_logit,
    double pos_logit,
    double temperature,
    TriPiRerankNormMode norm_mode,
    double *out_score,
    char *err_buf,
    size_t err_cap
) {
    if (!out_score) {
        rr_set_err(err_buf, err_cap, "out_score is NULL");
        return TRIPI_RERANK_ERR_INVALID_ARG;
    }
    if (!rr_valid_temp(temperature)) {
        rr_set_err(err_buf, err_cap, "temperature must be finite and > 0");
        return TRIPI_RERANK_ERR_INVALID_ARG;
    }
    if (!isfinite(neg_logit) || !isfinite(pos_logit)) {
        rr_set_err(err_buf, err_cap, "2-class classification logits are non-finite");
        return TRIPI_RERANK_ERR_NONFINITE;
    }
    double diff = pos_logit - neg_logit;
    if (!isfinite(diff)) {
        rr_set_err(err_buf, err_cap, "2-class logit difference overflowed");
        return TRIPI_RERANK_ERR_NONFINITE;
    }
    double val = (norm_mode == TRIPI_RERANK_NORM_RAW_LOGIT)
               ? diff
               : rr_stable_sigmoid(diff / temperature);
    if (!isfinite(val)) {
        rr_set_err(err_buf, err_cap, "computed 2-class softmax score is non-finite");
        return TRIPI_RERANK_ERR_NONFINITE;
    }
    *out_score = val;
    return TRIPI_RERANK_OK;
}

TriPiRerankStatus tripi_rerank_score_label_yesno(
    double no_logit,
    double yes_logit,
    double temperature,
    TriPiRerankNormMode norm_mode,
    double *out_score,
    char *err_buf,
    size_t err_cap
) {
    if (!out_score) {
        rr_set_err(err_buf, err_cap, "out_score is NULL");
        return TRIPI_RERANK_ERR_INVALID_ARG;
    }
    if (!rr_valid_temp(temperature)) {
        rr_set_err(err_buf, err_cap, "temperature must be finite and > 0");
        return TRIPI_RERANK_ERR_INVALID_ARG;
    }
    if (!isfinite(no_logit) || !isfinite(yes_logit)) {
        rr_set_err(err_buf, err_cap, "yes/no label logits are non-finite");
        return TRIPI_RERANK_ERR_NONFINITE;
    }
    double margin = yes_logit - no_logit;
    if (!isfinite(margin)) {
        rr_set_err(err_buf, err_cap, "yes/no log-odds margin overflowed");
        return TRIPI_RERANK_ERR_NONFINITE;
    }
    double val = (norm_mode == TRIPI_RERANK_NORM_RAW_LOGIT)
               ? margin
               : rr_stable_sigmoid(margin / temperature);
    if (!isfinite(val)) {
        rr_set_err(err_buf, err_cap, "computed yes/no label-logit score is non-finite");
        return TRIPI_RERANK_ERR_NONFINITE;
    }
    *out_score = val;
    return TRIPI_RERANK_OK;
}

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
) {
    if (!vocab_logits || vocab_size <= 0 || !out_score) {
        rr_set_err(err_buf, err_cap, "invalid vocab logits arguments");
        return TRIPI_RERANK_ERR_INVALID_ARG;
    }
    if (yes_token_id < 0 || yes_token_id >= vocab_size ||
        no_token_id < 0 || no_token_id >= vocab_size ||
        yes_token_id == no_token_id) {
        rr_set_err(err_buf, err_cap, "invalid yes_token_id=%d or no_token_id=%d (vocab=%d)",
                   yes_token_id, no_token_id, vocab_size);
        return TRIPI_RERANK_ERR_INVALID_ARG;
    }
    if (!rr_valid_temp(temperature)) {
        rr_set_err(err_buf, err_cap, "temperature must be finite and > 0");
        return TRIPI_RERANK_ERR_INVALID_ARG;
    }

    double max_z = -INFINITY;
    for (int32_t i = 0; i < vocab_size; i++) {
        double v = (double)vocab_logits[i];
        if (!isfinite(v)) {
            rr_set_err(err_buf, err_cap, "vocab_logits[%d] is non-finite", i);
            return TRIPI_RERANK_ERR_NONFINITE;
        }
        if (v > max_z) max_z = v;
    }

    double sum_exp = 0.0;
    for (int32_t i = 0; i < vocab_size; i++) {
        sum_exp += exp((double)vocab_logits[i] - max_z);
    }
    if (!isfinite(sum_exp) || sum_exp <= 0.0) {
        rr_set_err(err_buf, err_cap, "vocab logsumexp normalization failed");
        return TRIPI_RERANK_ERR_NONFINITE;
    }
    double lse       = max_z + log(sum_exp);
    double log_p_yes = (double)vocab_logits[yes_token_id] - lse;
    double log_p_no  = (double)vocab_logits[no_token_id]  - lse;

    if (out_log_p_yes_opt) *out_log_p_yes_opt = log_p_yes;
    if (out_log_p_no_opt)  *out_log_p_no_opt  = log_p_no;

    return tripi_rerank_score_label_yesno(log_p_no, log_p_yes, temperature, norm_mode,
                                          out_score, err_buf, err_cap);
}

/* ============================================================================
 * TriPiReranker Lifecycle & Core Execution
 * ============================================================================ */
struct TriPiReranker {
    char                 model_id[128];
    TriPiRerankScorerFn  scorer_fn;
    void                *scorer_ctx;
    bool                 own_backend;
    void               (*destroy_backend)(void *ctx);

    TriPiRerankRole      role;
    TriPiRerankScoreMode score_mode;
    TriPiRerankNormMode  norm_mode;
    double               temperature;
    int32_t              yes_token_id;
    int32_t              no_token_id;

    char                *pair_prefix;
    char                *pair_sep;
    char                *pair_suffix;

    size_t               max_documents;
    size_t               max_query_bytes;
    size_t               max_doc_bytes;
    size_t               max_total_bytes;
    int32_t              max_chunks_per_doc_limit;
    bool                 reject_empty_document;
};

void tripi_rerank_config_init(TriPiRerankConfig *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->role                     = TRIPI_RERANK_ROLE_CROSS_ENCODER;
    cfg->score_mode               = TRIPI_RERANK_SCORE_CLS_SIGMOID;
    cfg->norm_mode                = TRIPI_RERANK_NORM_PROBABILITY;
    cfg->temperature              = 1.0;
    cfg->yes_token_id             = -1;
    cfg->no_token_id              = -1;
    cfg->pair_sep                 = "\n";
    cfg->max_documents            = TRIPI_RERANK_DEFAULT_MAX_DOCS;
    cfg->max_query_bytes          = TRIPI_RERANK_DEFAULT_MAX_QUERY_BYTES;
    cfg->max_doc_bytes            = TRIPI_RERANK_DEFAULT_MAX_DOC_BYTES;
    cfg->max_total_bytes          = TRIPI_RERANK_DEFAULT_MAX_TOTAL_BYTES;
    cfg->max_chunks_per_doc_limit = 1;
    cfg->reject_empty_document    = false;
}

void tripi_rerank_request_init(TriPiRerankRequest *req) {
    if (!req) return;
    memset(req, 0, sizeof(*req));
}

void tripi_rerank_response_free(TriPiRerankResponse *resp) {
    if (!resp) return;
    if (resp->results) {
        for (size_t i = 0; i < resp->n_results; i++) {
            free(resp->results[i].document_text);
        }
        free(resp->results);
    }
    memset(resp, 0, sizeof(*resp));
}

TriPiReranker *tripi_reranker_create(
    const char *model_id,
    TriPiRerankScorerFn scorer_fn,
    void *scorer_ctx,
    const TriPiRerankConfig *cfg,
    char *err_buf,
    size_t err_cap
) {
    if (!rr_model_id_valid(model_id)) {
        rr_set_err(err_buf, err_cap, "reranker requires a valid explicit model_id");
        return NULL;
    }
    if (!scorer_fn || !cfg) {
        rr_set_err(err_buf, err_cap, "reranker requires non-NULL scorer_fn and cfg");
        return NULL;
    }
    if (tripi_rerank_check_role(cfg->role, err_buf, err_cap) != TRIPI_RERANK_OK) {
        return NULL;
    }
    if (cfg->score_mode != TRIPI_RERANK_SCORE_CLS_SIGMOID &&
        cfg->score_mode != TRIPI_RERANK_SCORE_CLS_SOFTMAX2 &&
        cfg->score_mode != TRIPI_RERANK_SCORE_LABEL_YESNO) {
        rr_set_err(err_buf, err_cap, "unsupported rerank score_mode=%d", (int)cfg->score_mode);
        return NULL;
    }
    if (cfg->norm_mode != TRIPI_RERANK_NORM_PROBABILITY &&
        cfg->norm_mode != TRIPI_RERANK_NORM_RAW_LOGIT) {
        rr_set_err(err_buf, err_cap, "unsupported rerank norm_mode=%d", (int)cfg->norm_mode);
        return NULL;
    }
    double temp = (cfg->temperature == 0.0) ? 1.0 : cfg->temperature;
    if (!rr_valid_temp(temp)) {
        rr_set_err(err_buf, err_cap, "reranker temperature must be finite and > 0");
        return NULL;
    }

    TriPiReranker *rr = (TriPiReranker *)calloc(1u, sizeof(*rr));
    if (!rr) {
        rr_set_err(err_buf, err_cap, "out of memory allocating TriPiReranker");
        return NULL;
    }

    snprintf(rr->model_id, sizeof(rr->model_id), "%s", model_id);
    rr->scorer_fn       = scorer_fn;
    rr->scorer_ctx      = scorer_ctx;
    rr->own_backend     = cfg->own_backend;
    rr->destroy_backend = cfg->destroy_backend;
    rr->role            = cfg->role;
    rr->score_mode      = cfg->score_mode;
    rr->norm_mode       = cfg->norm_mode;
    rr->temperature     = temp;
    rr->yes_token_id    = cfg->yes_token_id;
    rr->no_token_id     = cfg->no_token_id;

    rr->pair_prefix = strdup(cfg->pair_prefix ? cfg->pair_prefix : "");
    rr->pair_sep    = strdup(cfg->pair_sep    ? cfg->pair_sep    : "\n");
    rr->pair_suffix = strdup(cfg->pair_suffix ? cfg->pair_suffix : "");
    if (!rr->pair_prefix || !rr->pair_sep || !rr->pair_suffix) {
        free(rr->pair_prefix);
        free(rr->pair_sep);
        free(rr->pair_suffix);
        free(rr);
        rr_set_err(err_buf, err_cap, "out of memory copying reranker pair delimiters");
        return NULL;
    }

    size_t md = cfg->max_documents ? cfg->max_documents : TRIPI_RERANK_DEFAULT_MAX_DOCS;
    if (md > TRIPI_RERANK_HARD_MAX_DOCS) md = TRIPI_RERANK_HARD_MAX_DOCS;
    rr->max_documents            = md;
    rr->max_query_bytes          = cfg->max_query_bytes ? cfg->max_query_bytes : TRIPI_RERANK_DEFAULT_MAX_QUERY_BYTES;
    rr->max_doc_bytes            = cfg->max_doc_bytes   ? cfg->max_doc_bytes   : TRIPI_RERANK_DEFAULT_MAX_DOC_BYTES;
    rr->max_total_bytes          = cfg->max_total_bytes ? cfg->max_total_bytes : TRIPI_RERANK_DEFAULT_MAX_TOTAL_BYTES;
    rr->max_chunks_per_doc_limit = (cfg->max_chunks_per_doc_limit > 0) ? cfg->max_chunks_per_doc_limit : 1;
    rr->reject_empty_document    = cfg->reject_empty_document;
    return rr;
}

void tripi_reranker_destroy(TriPiReranker *rr) {
    if (!rr) return;
    if (rr->own_backend && rr->destroy_backend && rr->scorer_ctx) {
        rr->destroy_backend(rr->scorer_ctx);
    }
    free(rr->pair_prefix);
    free(rr->pair_sep);
    free(rr->pair_suffix);
    free(rr);
}

const char *tripi_reranker_model_id(const TriPiReranker *rr) {
    return rr ? rr->model_id : "";
}

TriPiRerankRole tripi_reranker_role(const TriPiReranker *rr) {
    return rr ? rr->role : TRIPI_RERANK_ROLE_NONE;
}

TriPiRerankScoreMode tripi_reranker_score_mode(const TriPiReranker *rr) {
    return rr ? rr->score_mode : TRIPI_RERANK_SCORE_CLS_SIGMOID;
}

typedef struct {
    size_t index;
    double score;
} ScoredEntry;

static int cmp_scored_entry_desc(const void *pa, const void *pb) {
    const ScoredEntry *a = (const ScoredEntry *)pa;
    const ScoredEntry *b = (const ScoredEntry *)pb;
    if (a->score > b->score) return -1;
    if (a->score < b->score) return  1;
    if (a->index < b->index) return -1;
    if (a->index > b->index) return  1;
    return 0;
}

TriPiRerankStatus tripi_reranker_score(
    const TriPiReranker *rr,
    const TriPiRerankRequest *req,
    TriPiRerankCancelFn cancel_fn,
    void *cancel_ctx,
    TriPiRerankResponse *out_resp,
    char *err_buf,
    size_t err_cap
) {
    if (!out_resp) {
        rr_set_err(err_buf, err_cap, "out_resp is NULL");
        return TRIPI_RERANK_ERR_INVALID_ARG;
    }
    memset(out_resp, 0, sizeof(*out_resp));

    if (!rr || !req) {
        rr_set_err(err_buf, err_cap, "reranker or request is NULL");
        return TRIPI_RERANK_ERR_INVALID_ARG;
    }
    TriPiRerankStatus rst = tripi_rerank_check_role(rr->role, err_buf, err_cap);
    if (rst != TRIPI_RERANK_OK) return rst;

    if (req->model && req->model[0] && strcmp(req->model, rr->model_id) != 0) {
        rr_set_err(err_buf, err_cap, "rerank model \"%s\" not found", req->model);
        return TRIPI_RERANK_ERR_MODEL_NOT_FOUND;
    }
    if (!req->query || req->query_len == 0u) {
        rr_set_err(err_buf, err_cap, "query must be a non-empty string");
        return TRIPI_RERANK_ERR_EMPTY_QUERY;
    }
    if (req->query_len > rr->max_query_bytes) {
        rr_set_err(err_buf, err_cap, "query length %zu exceeds max_query_bytes %zu",
                   req->query_len, rr->max_query_bytes);
        return TRIPI_RERANK_ERR_BUDGET_EXCEEDED;
    }
    if (!req->documents || req->n_documents == 0u) {
        rr_set_err(err_buf, err_cap, "documents array must be non-empty");
        return TRIPI_RERANK_ERR_EMPTY_DOCUMENTS;
    }
    if (req->n_documents > rr->max_documents) {
        rr_set_err(err_buf, err_cap, "document count %zu exceeds max_documents %zu",
                   req->n_documents, rr->max_documents);
        return TRIPI_RERANK_ERR_BUDGET_EXCEEDED;
    }
    if (req->max_chunks_per_doc < 0) {
        rr_set_err(err_buf, err_cap, "max_chunks_per_doc must be >= 1");
        return TRIPI_RERANK_ERR_INVALID_ARG;
    }
    if (req->max_chunks_per_doc > rr->max_chunks_per_doc_limit) {
        rr_set_err(err_buf, err_cap,
                   "max_chunks_per_doc=%d exceeds supported limit %d (multi-chunk splitting is unsupported)",
                   req->max_chunks_per_doc, rr->max_chunks_per_doc_limit);
        return TRIPI_RERANK_ERR_UNSUPPORTED_OPTION;
    }

    size_t total_bytes = req->query_len;
    if (total_bytes > rr->max_total_bytes) {
        rr_set_err(err_buf, err_cap, "payload exceeds max_total_bytes %zu", rr->max_total_bytes);
        return TRIPI_RERANK_ERR_BUDGET_EXCEEDED;
    }

    size_t max_doc_seen = 0u;
    for (size_t i = 0; i < req->n_documents; i++) {
        const TriPiRerankDocView *dv = &req->documents[i];
        if (dv->len > 0u && !dv->text) {
            rr_set_err(err_buf, err_cap, "documents[%zu] has NULL text with len=%zu", i, dv->len);
            return TRIPI_RERANK_ERR_INVALID_ARG;
        }
        if (dv->len == 0u && rr->reject_empty_document) {
            rr_set_err(err_buf, err_cap, "documents[%zu] is empty", i);
            return TRIPI_RERANK_ERR_EMPTY_DOCUMENTS;
        }
        if (dv->len > rr->max_doc_bytes) {
            rr_set_err(err_buf, err_cap, "documents[%zu] length %zu exceeds max_doc_bytes %zu",
                       i, dv->len, rr->max_doc_bytes);
            return TRIPI_RERANK_ERR_BUDGET_EXCEEDED;
        }
        if (dv->len > rr->max_total_bytes - total_bytes) {
            rr_set_err(err_buf, err_cap, "aggregate request bytes exceed max_total_bytes %zu",
                       rr->max_total_bytes);
            return TRIPI_RERANK_ERR_BUDGET_EXCEEDED;
        }
        total_bytes += dv->len;
        if (dv->len > max_doc_seen) max_doc_seen = dv->len;
    }

    size_t pair_buf_cap = strlen(rr->pair_prefix) + req->query_len +
                          strlen(rr->pair_sep) + max_doc_seen +
                          strlen(rr->pair_suffix) + 1u;
    char *pair_buf = (char *)malloc(pair_buf_cap);
    ScoredEntry *entries = (ScoredEntry *)calloc(req->n_documents, sizeof(ScoredEntry));
    if (!pair_buf || !entries) {
        free(pair_buf);
        free(entries);
        rr_set_err(err_buf, err_cap, "out of memory allocating rerank work buffers");
        return TRIPI_RERANK_ERR_OOM;
    }

    int64_t total_tokens = 0;
    size_t  docs_trunc   = 0u;

    for (size_t i = 0; i < req->n_documents; i++) {
        if (cancel_fn && cancel_fn(cancel_ctx)) {
            free(pair_buf);
            free(entries);
            rr_set_err(err_buf, err_cap, "rerank cancelled before document[%zu]", i);
            return TRIPI_RERANK_ERR_CANCELLED;
        }

        const char *doc_txt = req->documents[i].text ? req->documents[i].text : "";
        size_t      doc_len = req->documents[i].len;
        bool q_trunc = false, d_trunc = false;
        int plen = tripi_rerank_format_pair_text(
            rr->pair_prefix, req->query, req->query_len,
            rr->pair_sep, doc_txt, doc_len, rr->pair_suffix,
            0u, 0u, pair_buf, pair_buf_cap, &q_trunc, &d_trunc);
        if (plen < 0) {
            free(pair_buf);
            free(entries);
            rr_set_err(err_buf, err_cap, "failed to format query/document pair[%zu]", i);
            return TRIPI_RERANK_ERR_INVALID_ARG;
        }

        TriPiRerankPairInput pin;
        memset(&pin, 0, sizeof(pin));
        pin.doc_index          = i;
        pin.query              = req->query;
        pin.query_len          = req->query_len;
        pin.document           = doc_txt;
        pin.document_len       = doc_len;
        pin.formatted_pair     = pair_buf;
        pin.formatted_pair_len = (size_t)plen;
        pin.query_truncated    = q_trunc;
        pin.doc_truncated      = d_trunc;

        TriPiRerankRawOutput raw;
        memset(&raw, 0, sizeof(raw));
        char berr[192] = {0};
        int rc = rr->scorer_fn(rr->scorer_ctx, &pin, &raw, berr, sizeof(berr));
        if (rc != 0) {
            free(pair_buf);
            free(entries);
            rr_set_err(err_buf, err_cap, "cross-encoder scorer failed on document[%zu]: %s",
                       i, berr[0] ? berr : "scorer error");
            return TRIPI_RERANK_ERR_BACKEND;
        }

        double score = 0.0;
        TriPiRerankStatus sst = TRIPI_RERANK_OK;
        if (rr->score_mode == TRIPI_RERANK_SCORE_CLS_SIGMOID) {
            if (raw.n_logits < 1) {
                sst = TRIPI_RERANK_ERR_BACKEND;
                rr_set_err(err_buf, err_cap, "CLS_SIGMOID scorer returned n_logits=%d (expected >=1)",
                           raw.n_logits);
            } else {
                sst = tripi_rerank_score_cls_sigmoid(raw.logits[0], rr->temperature,
                                                     rr->norm_mode, &score, err_buf, err_cap);
            }
        } else if (rr->score_mode == TRIPI_RERANK_SCORE_CLS_SOFTMAX2) {
            if (raw.n_logits < 2) {
                sst = TRIPI_RERANK_ERR_BACKEND;
                rr_set_err(err_buf, err_cap, "CLS_SOFTMAX2 scorer returned n_logits=%d (expected 2)",
                           raw.n_logits);
            } else {
                sst = tripi_rerank_score_cls_softmax2(raw.logits[0], raw.logits[1], rr->temperature,
                                                      rr->norm_mode, &score, err_buf, err_cap);
            }
        } else { /* TRIPI_RERANK_SCORE_LABEL_YESNO */
            if (raw.full_vocab_logits && raw.vocab_size > 0) {
                sst = tripi_rerank_score_label_yesno_vocab(
                    raw.full_vocab_logits, raw.vocab_size,
                    rr->yes_token_id, rr->no_token_id,
                    rr->temperature, rr->norm_mode, &score, NULL, NULL, err_buf, err_cap);
            } else if (raw.n_logits >= 2) {
                sst = tripi_rerank_score_label_yesno(raw.logits[0], raw.logits[1], rr->temperature,
                                                     rr->norm_mode, &score, err_buf, err_cap);
            } else {
                sst = TRIPI_RERANK_ERR_BACKEND;
                rr_set_err(err_buf, err_cap,
                           "LABEL_YESNO scorer must supply 2 logits [no, yes] or full_vocab_logits");
            }
        }
        if (sst != TRIPI_RERANK_OK) {
            free(pair_buf);
            free(entries);
            return sst;
        }

        entries[i].index = i;
        entries[i].score = score;
        if (raw.prompt_tokens > 0) total_tokens += (int64_t)raw.prompt_tokens;
        if (raw.truncated || q_trunc || d_trunc) docs_trunc++;
    }

    free(pair_buf);

    /* Deterministic stable sort: relevance_score desc, then original_index asc */
    qsort(entries, req->n_documents, sizeof(ScoredEntry), cmp_scored_entry_desc);

    size_t n_out = (req->top_n > 0u && req->top_n < req->n_documents)
                 ? req->top_n : req->n_documents;

    TriPiRerankResultItem *items = (TriPiRerankResultItem *)calloc(n_out, sizeof(*items));
    if (!items) {
        free(entries);
        rr_set_err(err_buf, err_cap, "out of memory allocating rerank results");
        return TRIPI_RERANK_ERR_OOM;
    }

    for (size_t i = 0; i < n_out; i++) {
        size_t orig = entries[i].index;
        items[i].index           = orig;
        items[i].relevance_score = entries[i].score;
        if (req->return_documents) {
            size_t dlen = req->documents[orig].len;
            char *cp = (char *)malloc(dlen + 1u);
            if (!cp) {
                for (size_t k = 0; k < i; k++) free(items[k].document_text);
                free(items);
                free(entries);
                rr_set_err(err_buf, err_cap, "out of memory copying returned document");
                return TRIPI_RERANK_ERR_OOM;
            }
            if (dlen > 0u && req->documents[orig].text) {
                memcpy(cp, req->documents[orig].text, dlen);
            }
            cp[dlen] = '\0';
            items[i].document_text = cp;
            items[i].document_len  = dlen;
        }
    }

    free(entries);

    snprintf(out_resp->model, sizeof(out_resp->model), "%s", rr->model_id);
    out_resp->role                = rr->role;
    out_resp->score_mode          = rr->score_mode;
    out_resp->results             = items;
    out_resp->n_results           = n_out;
    out_resp->documents_scored    = req->n_documents;
    out_resp->documents_truncated = docs_trunc;
    out_resp->total_tokens        = total_tokens;
    out_resp->return_documents    = req->return_documents;
    return TRIPI_RERANK_OK;
}

/* ============================================================================
 * Native Hook 1: Bidirectional Encoder (tripi_bert_enc.h) + Classification Head
 * ============================================================================ */
int tripi_rerank_bert_score_fn(
    void *ctx,
    const TriPiRerankPairInput *pair,
    TriPiRerankRawOutput *out_raw,
    char *err_buf,
    size_t err_cap
) {
    const TriPiRerankBertCtx *bctx = (const TriPiRerankBertCtx *)ctx;
    if (!bctx || !bctx->encoder || !bctx->head_weight || !pair || !out_raw) {
        rr_set_err(err_buf, err_cap, "invalid BERT cross-encoder context");
        return -1;
    }
    const TriPiBertConfig *bcfg = tripi_bert_enc_config(bctx->encoder);
    const TriPiBertVocab  *voc  = bctx->vocab_opt ? bctx->vocab_opt : tripi_bert_enc_vocab(bctx->encoder);
    if (!bcfg || !voc) {
        rr_set_err(err_buf, err_cap, "BERT encoder config or vocabulary unavailable");
        return -1;
    }
    if (bctx->hidden_dim != bcfg->hidden_dim || bctx->hidden_dim <= 0) {
        rr_set_err(err_buf, err_cap, "head hidden_dim=%d does not match encoder hidden_dim=%d",
                   bctx->hidden_dim, bcfg->hidden_dim);
        return -1;
    }
    if (bctx->num_classes != 1 && bctx->num_classes != 2) {
        rr_set_err(err_buf, err_cap, "BERT classification head num_classes=%d must be 1 or 2",
                   bctx->num_classes);
        return -1;
    }

    int32_t max_seq = (bctx->max_seq_len > 0) ? bctx->max_seq_len : bcfg->max_position_embeddings;
    int32_t pos_cap = bcfg->max_position_embeddings - bcfg->pos_offset;
    if (max_seq > pos_cap) max_seq = pos_cap;
    int32_t overhead = (bcfg->arch == TRIPI_BERT_ARCH_BERT) ? 3 : 4;
    if (max_seq <= overhead) {
        rr_set_err(err_buf, err_cap, "BERT max_seq_len=%d too small for pair framing", max_seq);
        return -1;
    }

    int32_t *q_ids = NULL;
    int32_t *d_ids = NULL;
    int32_t n_q = tripi_bert_vocab_encode(voc, pair->query, pair->query_len, &q_ids);
    if (n_q < 0) {
        free(q_ids);
        rr_set_err(err_buf, err_cap, "failed to tokenize rerank query");
        return -1;
    }
    int32_t n_d = 0;
    if (pair->document_len > 0u) {
        n_d = tripi_bert_vocab_encode(voc, pair->document, pair->document_len, &d_ids);
        if (n_d < 0) {
            free(q_ids);
            free(d_ids);
            rr_set_err(err_buf, err_cap, "failed to tokenize rerank document");
            return -1;
        }
    }

    /* Enforce query-preserving budget BEFORE framing with tripi_bert_prepare_tokens */
    int32_t content_budget = max_seq - overhead;
    int32_t q_budget = (bctx->max_query_tokens > 0 && bctx->max_query_tokens < content_budget)
                     ? bctx->max_query_tokens : content_budget;
    int32_t q_keep  = n_q;
    bool    q_trunc = false;
    if (q_keep > q_budget) {
        q_keep  = q_budget;
        q_trunc = true;
    }
    int32_t d_budget = content_budget - q_keep;
    int32_t d_keep   = n_d;
    bool    d_trunc  = false;
    if (d_keep > d_budget) {
        d_keep  = d_budget;
        d_trunc = true;
    }

    static const int32_t kEmptyTok = 0;
    const int32_t *q_ptr = (q_keep > 0) ? q_ids : &kEmptyTok;
    const int32_t *d_ptr = (d_keep > 0) ? d_ids : &kEmptyTok;

    TriPiBertPreparedSeq bseq;
    memset(&bseq, 0, sizeof(bseq));
    TriPiBertStatus bst = tripi_bert_prepare_tokens(
        bcfg, q_ptr, q_keep, d_ptr, d_keep, max_seq, 0, &bseq, err_buf, err_cap);
    free(q_ids);
    free(d_ids);
    if (bst != TRIPI_BERT_OK) {
        return -1;
    }

    float *pooled = (float *)malloc((size_t)bcfg->hidden_dim * sizeof(float));
    if (!pooled) {
        tripi_bert_prepared_free(&bseq);
        rr_set_err(err_buf, err_cap, "out of memory allocating pooled BERT hidden buffer");
        return -1;
    }

    /* Note: l2_normalize == false because classification head projects raw pooled hidden state */
    bst = tripi_bert_enc_forward(
        bctx->encoder, &bseq, bctx->pooling, false,
        NULL, NULL, pooled, err_buf, err_cap);
    int32_t active_len = bseq.active_len;
    tripi_bert_prepared_free(&bseq);
    if (bst != TRIPI_BERT_OK) {
        free(pooled);
        return -1;
    }

    const float *feat = pooled;
    float *pooler_out = NULL;
    if (bctx->pooler_weight) {
        pooler_out = (float *)malloc((size_t)bctx->hidden_dim * sizeof(float));
        if (!pooler_out) {
            free(pooled);
            rr_set_err(err_buf, err_cap, "out of memory allocating BERT pooler buffer");
            return -1;
        }
        for (int32_t i = 0; i < bctx->hidden_dim; i++) {
            const float *prow = bctx->pooler_weight + (size_t)i * (size_t)bctx->hidden_dim;
            double acc = bctx->pooler_bias_opt ? (double)bctx->pooler_bias_opt[i] : 0.0;
            for (int32_t h = 0; h < bctx->hidden_dim; h++) {
                acc += (double)prow[h] * (double)pooled[h];
            }
            pooler_out[i] = tanhf((float)acc);
        }
        feat = pooler_out;
    }

    for (int32_t c = 0; c < bctx->num_classes; c++) {
        const float *wrow = bctx->head_weight + (size_t)c * (size_t)bctx->hidden_dim;
        double acc = bctx->head_bias_opt ? (double)bctx->head_bias_opt[c] : 0.0;
        for (int32_t h = 0; h < bctx->hidden_dim; h++) {
            acc += (double)wrow[h] * (double)feat[h];
        }
        out_raw->logits[c] = acc;
    }
    free(pooler_out);
    free(pooled);

    out_raw->n_logits          = bctx->num_classes;
    out_raw->full_vocab_logits = NULL;
    out_raw->vocab_size        = 0;
    out_raw->prompt_tokens     = active_len;
    out_raw->truncated         = (q_trunc || d_trunc);
    return 0;
}

/* ============================================================================
 * Native Hook 2: Causal Yes/No Label-Logit Engine Adapter
 * ============================================================================ */
static int encode_opt_segment(
    const TriPiTokenizer *tok,
    const char *text,
    size_t len,
    int add_bos,
    int32_t **out_ids,
    int32_t *out_n
) {
    *out_ids = NULL;
    *out_n   = 0;
    if (!text || len == 0u) return 0;
    int32_t n = tripi_tok_encode(tok, text, len, add_bos, false, out_ids);
    if (n < 0) return -1;
    *out_n = n;
    return 0;
}

int tripi_rerank_causal_score_fn(
    void *ctx,
    const TriPiRerankPairInput *pair,
    TriPiRerankRawOutput *out_raw,
    char *err_buf,
    size_t err_cap
) {
    const TriPiRerankCausalCtx *cctx = (const TriPiRerankCausalCtx *)ctx;
    if (!cctx || !cctx->eval_logits_fn || !cctx->tok || !pair || !out_raw) {
        rr_set_err(err_buf, err_cap, "invalid causal label-logit reranker context");
        return -1;
    }
    if (cctx->vocab_size <= 0 ||
        cctx->yes_token_id < 0 || cctx->yes_token_id >= cctx->vocab_size ||
        cctx->no_token_id < 0  || cctx->no_token_id >= cctx->vocab_size ||
        cctx->yes_token_id == cctx->no_token_id) {
        rr_set_err(err_buf, err_cap, "invalid yes/no token IDs (%d, %d) for vocab=%d",
                   cctx->yes_token_id, cctx->no_token_id, cctx->vocab_size);
        return -1;
    }

    const char *pre = cctx->pair_prefix_opt ? cctx->pair_prefix_opt : "";
    const char *sep = cctx->pair_sep_opt    ? cctx->pair_sep_opt    : "\n";
    const char *suf = cctx->pair_suffix_opt ? cctx->pair_suffix_opt : "";

    int32_t *pre_ids = NULL, *q_ids = NULL, *sep_ids = NULL, *d_ids = NULL, *suf_ids = NULL;
    int32_t  n_pre = 0, n_q = 0, n_sep = 0, n_d = 0, n_suf = 0;

    int bos_for_pre = (cctx->add_bos && pre[0] != '\0') ? 1 : 0;
    int bos_for_q   = (cctx->add_bos && pre[0] == '\0') ? 1 : 0;

    if (encode_opt_segment(cctx->tok, pre, strlen(pre), bos_for_pre, &pre_ids, &n_pre) != 0 ||
        encode_opt_segment(cctx->tok, pair->query, pair->query_len, bos_for_q, &q_ids, &n_q) != 0 ||
        encode_opt_segment(cctx->tok, sep, strlen(sep), 0, &sep_ids, &n_sep) != 0 ||
        encode_opt_segment(cctx->tok, pair->document, pair->document_len, 0, &d_ids, &n_d) != 0 ||
        encode_opt_segment(cctx->tok, suf, strlen(suf), 0, &suf_ids, &n_suf) != 0) {
        free(pre_ids); free(q_ids); free(sep_ids); free(d_ids); free(suf_ids);
        rr_set_err(err_buf, err_cap, "failed to tokenize causal rerank pair");
        return -1;
    }

    int32_t max_seq = (cctx->max_seq_len > 0) ? cctx->max_seq_len : TRIPI_RERANK_DEFAULT_MAX_SEQ_TOKENS;
    TriPiRerankPreparedPair prep;
    TriPiRerankStatus pst = tripi_rerank_prepare_pair_tokens(
        TRIPI_RERANK_PAIR_CAUSAL,
        q_ids, n_q, d_ids, n_d,
        0, 0,
        pre_ids, n_pre, sep_ids, n_sep, suf_ids, n_suf,
        max_seq, cctx->max_query_tokens,
        &prep, err_buf, err_cap);
    free(pre_ids); free(q_ids); free(sep_ids); free(d_ids); free(suf_ids);
    if (pst != TRIPI_RERANK_OK) return -1;

    float *logits = (float *)malloc((size_t)cctx->vocab_size * sizeof(float));
    if (!logits) {
        tripi_rerank_prepared_pair_free(&prep);
        rr_set_err(err_buf, err_cap, "out of memory allocating vocab logits buffer");
        return -1;
    }

    int rc = cctx->eval_logits_fn(cctx->engine_ctx, prep.token_ids, prep.seq_len,
                                  logits, cctx->vocab_size, err_buf, err_cap);
    int32_t seq_len = prep.seq_len;
    bool trunc = (prep.query_truncated || prep.doc_truncated);
    tripi_rerank_prepared_pair_free(&prep);
    if (rc != 0) {
        free(logits);
        return -1;
    }

    double dummy_score = 0.0, log_p_yes = 0.0, log_p_no = 0.0;
    TriPiRerankStatus lst = tripi_rerank_score_label_yesno_vocab(
        logits, cctx->vocab_size,
        cctx->yes_token_id, cctx->no_token_id,
        1.0, TRIPI_RERANK_NORM_PROBABILITY,
        &dummy_score, &log_p_yes, &log_p_no, err_buf, err_cap);
    free(logits);
    if (lst != TRIPI_RERANK_OK) return -1;

    out_raw->logits[0]         = log_p_no;
    out_raw->logits[1]         = log_p_yes;
    out_raw->n_logits          = 2;
    out_raw->full_vocab_logits = NULL;
    out_raw->vocab_size        = 0;
    out_raw->prompt_tokens     = seq_len;
    out_raw->truncated         = trunc;
    return 0;
}

/* ============================================================================
 * Cohere / Jina-Compatible `/v1/rerank` & `/rerank` JSON Handler & Serializer
 * ============================================================================ */
static void rr_format_error_json(TriPiRerankStatus st, const char *msg, TriPiJsonBuf *jb) {
    tripi_jb_puts(jb, "{\"error\":{\"message\":");
    tripi_jb_cstr(jb, (msg && msg[0]) ? msg : tripi_rerank_status_name(st));
    tripi_jb_puts(jb, ",\"type\":\"invalid_request_error\",\"code\":");
    tripi_jb_cstr(jb, tripi_rerank_status_name(st));
    tripi_jb_puts(jb, "}}");
}

int tripi_rerank_format_json_response(
    const TriPiRerankResponse *resp,
    const char *request_id_opt,
    TriPiJsonBuf *out_jb
) {
    if (!resp || !out_jb) return -1;

    tripi_jb_puts(out_jb, "{\"id\":");
    tripi_jb_cstr(out_jb, (request_id_opt && request_id_opt[0]) ? request_id_opt : "rerank-tripi");
    tripi_jb_puts(out_jb, ",\"model\":");
    tripi_jb_cstr(out_jb, resp->model);
    tripi_jb_puts(out_jb, ",\"scoring_mode\":");
    tripi_jb_cstr(out_jb, tripi_rerank_score_mode_name(resp->score_mode));
    tripi_jb_puts(out_jb, ",\"results\":[");

    for (size_t i = 0; i < resp->n_results; i++) {
        const TriPiRerankResultItem *it = &resp->results[i];
        if (!isfinite(it->relevance_score)) return -1;
        if (i > 0u) tripi_jb_putc(out_jb, ',');
        tripi_jb_printf(out_jb, "{\"index\":%zu,\"relevance_score\":%.12g",
                        it->index, it->relevance_score);
        if (resp->return_documents) {
            tripi_jb_puts(out_jb, ",\"document\":{\"text\":");
            tripi_jb_str(out_jb,
                         it->document_text ? it->document_text : "",
                         it->document_len);
            tripi_jb_putc(out_jb, '}');
        }
        tripi_jb_putc(out_jb, '}');
    }

    tripi_jb_puts(out_jb, "],\"meta\":{\"api_version\":{\"version\":\"1\"},"
                          "\"billed_units\":{\"search_units\":1}},\"usage\":{");
    tripi_jb_printf(out_jb,
                    "\"total_tokens\":%lld,\"prompt_tokens\":%lld,"
                    "\"documents_scored\":%zu,\"documents_truncated\":%zu}}",
                    (long long)resp->total_tokens,
                    (long long)resp->total_tokens,
                    resp->documents_scored,
                    resp->documents_truncated);
    return 0;
}

static bool rr_key_allowed(const char *k) {
    static const char *const kAllowed[] = {
        "model", "query", "documents", "top_n", "return_documents", "max_chunks_per_doc"
    };
    for (size_t i = 0; i < sizeof(kAllowed) / sizeof(kAllowed[0]); i++) {
        if (strcmp(k, kAllowed[i]) == 0) return true;
    }
    return false;
}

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
) {
    char err_msg[256] = {0};
    if (!out_http_status || !out_jb) return TRIPI_RERANK_ERR_INVALID_ARG;

    /* 1. Strict JSON parse BEFORE checking model state so malformed JSON always gets 400 */
    if (!body || body_len == 0u) {
        snprintf(err_msg, sizeof(err_msg), "empty JSON request body");
        *out_http_status = 400;
        rr_format_error_json(TRIPI_RERANK_ERR_INVALID_JSON, err_msg, out_jb);
        return TRIPI_RERANK_ERR_INVALID_JSON;
    }
    TriPiJson *root = tripi_json_parse_ex(body, body_len, TRIPI_JSON_PARSE_STRICT,
                                          err_msg, sizeof(err_msg));
    if (!root || root->type != TRIPI_JSON_OBJECT) {
        if (!err_msg[0]) snprintf(err_msg, sizeof(err_msg), "request body must be a valid JSON object");
        tripi_json_free(root);
        *out_http_status = 400;
        rr_format_error_json(TRIPI_RERANK_ERR_INVALID_JSON, err_msg, out_jb);
        return TRIPI_RERANK_ERR_INVALID_JSON;
    }

    for (size_t i = 0; i < root->v.obj.len; i++) {
        if (!rr_key_allowed(root->v.obj.keys[i])) {
            snprintf(err_msg, sizeof(err_msg), "unknown field \"%s\" in rerank request",
                     root->v.obj.keys[i]);
            tripi_json_free(root);
            *out_http_status = 400;
            rr_format_error_json(TRIPI_RERANK_ERR_INVALID_ARG, err_msg, out_jb);
            return TRIPI_RERANK_ERR_INVALID_ARG;
        }
    }

    /* 2. Extract and validate model field */
    const TriPiJson *jm = tripi_json_get(root, "model");
    const char *req_model = NULL;
    if (jm) {
        if (jm->type != TRIPI_JSON_STRING || jm->v.str.len == 0u) {
            snprintf(err_msg, sizeof(err_msg), "field \"model\" must be a non-empty string");
            tripi_json_free(root);
            *out_http_status = 400;
            rr_format_error_json(TRIPI_RERANK_ERR_INVALID_ARG, err_msg, out_jb);
            return TRIPI_RERANK_ERR_INVALID_ARG;
        }
        req_model = jm->v.str.s;
    } else if (require_model_field) {
        snprintf(err_msg, sizeof(err_msg), "missing required field \"model\"");
        tripi_json_free(root);
        *out_http_status = 400;
        rr_format_error_json(TRIPI_RERANK_ERR_INVALID_ARG, err_msg, out_jb);
        return TRIPI_RERANK_ERR_INVALID_ARG;
    }

    if (req_model && served_model_id && served_model_id[0] &&
        strcmp(req_model, served_model_id) != 0) {
        snprintf(err_msg, sizeof(err_msg), "model \"%s\" not found", req_model);
        tripi_json_free(root);
        *out_http_status = 404;
        rr_format_error_json(TRIPI_RERANK_ERR_MODEL_NOT_FOUND, err_msg, out_jb);
        return TRIPI_RERANK_ERR_MODEL_NOT_FOUND;
    }

    /* 3. Explicit cross-encoder role check (NEVER substitute embedding cosine similarity!) */
    TriPiRerankStatus role_st = tripi_rerank_check_role(served_role, err_msg, sizeof(err_msg));
    if (role_st != TRIPI_RERANK_OK) {
        tripi_json_free(root);
        *out_http_status = tripi_rerank_status_http(role_st);
        rr_format_error_json(role_st, err_msg, out_jb);
        return role_st;
    }
    if (!rr_opt) {
        snprintf(err_msg, sizeof(err_msg), "reranker runtime is unavailable");
        tripi_json_free(root);
        *out_http_status = 400;
        rr_format_error_json(TRIPI_RERANK_ERR_UNSUPPORTED_MODEL, err_msg, out_jb);
        return TRIPI_RERANK_ERR_UNSUPPORTED_MODEL;
    }

    /* 4. Parse query, documents[], top_n, return_documents, max_chunks_per_doc */
    const TriPiJson *jq = tripi_json_get(root, "query");
    if (!jq || jq->type != TRIPI_JSON_STRING || jq->v.str.len == 0u) {
        snprintf(err_msg, sizeof(err_msg), "field \"query\" must be a non-empty string");
        tripi_json_free(root);
        *out_http_status = 400;
        rr_format_error_json(TRIPI_RERANK_ERR_EMPTY_QUERY, err_msg, out_jb);
        return TRIPI_RERANK_ERR_EMPTY_QUERY;
    }

    const TriPiJson *jd = tripi_json_get(root, "documents");
    if (!jd || jd->type != TRIPI_JSON_ARRAY || jd->v.arr.len == 0u) {
        snprintf(err_msg, sizeof(err_msg), "field \"documents\" must be a non-empty array");
        tripi_json_free(root);
        *out_http_status = 400;
        rr_format_error_json(TRIPI_RERANK_ERR_EMPTY_DOCUMENTS, err_msg, out_jb);
        return TRIPI_RERANK_ERR_EMPTY_DOCUMENTS;
    }
    if (jd->v.arr.len > rr_opt->max_documents) {
        snprintf(err_msg, sizeof(err_msg), "documents array length %zu exceeds limit %zu",
                 jd->v.arr.len, rr_opt->max_documents);
        tripi_json_free(root);
        *out_http_status = 413;
        rr_format_error_json(TRIPI_RERANK_ERR_BUDGET_EXCEEDED, err_msg, out_jb);
        return TRIPI_RERANK_ERR_BUDGET_EXCEEDED;
    }

    size_t top_n = 0u;
    const TriPiJson *jtop = tripi_json_get(root, "top_n");
    if (jtop && jtop->type != TRIPI_JSON_NULL) {
        int64_t v = 0;
        if (!tripi_json_as_i64_exact(jtop, &v) || v < 1 || v > (int64_t)TRIPI_RERANK_HARD_MAX_DOCS) {
            snprintf(err_msg, sizeof(err_msg), "field \"top_n\" must be a positive integer");
            tripi_json_free(root);
            *out_http_status = 400;
            rr_format_error_json(TRIPI_RERANK_ERR_INVALID_ARG, err_msg, out_jb);
            return TRIPI_RERANK_ERR_INVALID_ARG;
        }
        top_n = (size_t)v;
    }

    bool return_docs = false;
    const TriPiJson *jret = tripi_json_get(root, "return_documents");
    if (jret && jret->type != TRIPI_JSON_NULL) {
        if (jret->type != TRIPI_JSON_BOOL) {
            snprintf(err_msg, sizeof(err_msg), "field \"return_documents\" must be a boolean");
            tripi_json_free(root);
            *out_http_status = 400;
            rr_format_error_json(TRIPI_RERANK_ERR_INVALID_ARG, err_msg, out_jb);
            return TRIPI_RERANK_ERR_INVALID_ARG;
        }
        return_docs = jret->v.b;
    }

    int32_t max_chunks = 0;
    const TriPiJson *jmc = tripi_json_get(root, "max_chunks_per_doc");
    if (jmc && jmc->type != TRIPI_JSON_NULL) {
        int64_t v = 0;
        if (!tripi_json_as_i64_exact(jmc, &v) || v < 1 || v > INT32_MAX) {
            snprintf(err_msg, sizeof(err_msg), "field \"max_chunks_per_doc\" must be an integer >= 1");
            tripi_json_free(root);
            *out_http_status = 400;
            rr_format_error_json(TRIPI_RERANK_ERR_INVALID_ARG, err_msg, out_jb);
            return TRIPI_RERANK_ERR_INVALID_ARG;
        }
        max_chunks = (int32_t)v;
    }

    size_t n_docs = jd->v.arr.len;
    TriPiRerankDocView *docs = (TriPiRerankDocView *)calloc(n_docs, sizeof(*docs));
    if (!docs) {
        snprintf(err_msg, sizeof(err_msg), "out of memory parsing documents array");
        tripi_json_free(root);
        *out_http_status = 500;
        rr_format_error_json(TRIPI_RERANK_ERR_OOM, err_msg, out_jb);
        return TRIPI_RERANK_ERR_OOM;
    }

    for (size_t i = 0; i < n_docs; i++) {
        const TriPiJson *el = jd->v.arr.items[i];
        if (!el) {
            snprintf(err_msg, sizeof(err_msg), "documents[%zu] is null", i);
            free(docs);
            tripi_json_free(root);
            *out_http_status = 400;
            rr_format_error_json(TRIPI_RERANK_ERR_INVALID_ARG, err_msg, out_jb);
            return TRIPI_RERANK_ERR_INVALID_ARG;
        }
        if (el->type == TRIPI_JSON_STRING) {
            docs[i].text = el->v.str.s ? el->v.str.s : "";
            docs[i].len  = el->v.str.len;
        } else if (el->type == TRIPI_JSON_OBJECT) {
            /* Cohere object form: {"text": "..."} */
            const TriPiJson *jt = tripi_json_get(el, "text");
            if (!jt || jt->type != TRIPI_JSON_STRING) {
                snprintf(err_msg, sizeof(err_msg),
                         "documents[%zu] object must contain string field \"text\"", i);
                free(docs);
                tripi_json_free(root);
                *out_http_status = 400;
                rr_format_error_json(TRIPI_RERANK_ERR_INVALID_ARG, err_msg, out_jb);
                return TRIPI_RERANK_ERR_INVALID_ARG;
            }
            docs[i].text = jt->v.str.s ? jt->v.str.s : "";
            docs[i].len  = jt->v.str.len;
        } else {
            snprintf(err_msg, sizeof(err_msg),
                     "documents[%zu] must be a string or {\"text\": \"...\"} object", i);
            free(docs);
            tripi_json_free(root);
            *out_http_status = 400;
            rr_format_error_json(TRIPI_RERANK_ERR_INVALID_ARG, err_msg, out_jb);
            return TRIPI_RERANK_ERR_INVALID_ARG;
        }
    }

    TriPiRerankRequest rreq;
    tripi_rerank_request_init(&rreq);
    rreq.model              = req_model;
    rreq.query              = jq->v.str.s;
    rreq.query_len          = jq->v.str.len;
    rreq.documents          = docs;
    rreq.n_documents        = n_docs;
    rreq.top_n              = top_n;
    rreq.return_documents   = return_docs;
    rreq.max_chunks_per_doc = max_chunks;

    TriPiRerankResponse resp;
    TriPiRerankStatus st = tripi_reranker_score(rr_opt, &rreq, cancel_fn, cancel_ctx,
                                                &resp, err_msg, sizeof(err_msg));
    free(docs);
    tripi_json_free(root);

    if (st != TRIPI_RERANK_OK) {
        *out_http_status = tripi_rerank_status_http(st);
        rr_format_error_json(st, err_msg, out_jb);
        return st;
    }

    if (tripi_rerank_format_json_response(&resp, NULL, out_jb) != 0) {
        tripi_rerank_response_free(&resp);
        *out_http_status = 500;
        rr_format_error_json(TRIPI_RERANK_ERR_NONFINITE, "failed to serialize rerank response", out_jb);
        return TRIPI_RERANK_ERR_NONFINITE;
    }

    tripi_rerank_response_free(&resp);
    *out_http_status = 200;
    return TRIPI_RERANK_OK;
}
