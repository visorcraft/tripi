/*
 * tripi_generate.c - High-level token generation orchestration (plain,
 *                    speculative MTP/PLD/Drafter/Eagle3/ZAYA, and FLUNG).
 */
#define _GNU_SOURCE
#include "tripi_engine_priv.h"
#if defined(__GNUC__)
extern __typeof__(tripi_engine_clear_mrope)             tripi_engine_clear_mrope             __attribute__((weak));
extern __typeof__(tripi_engine_get_phase_threads)       tripi_engine_get_phase_threads       __attribute__((weak));
extern __typeof__(tripi_eng_reset_kv_only)              tripi_eng_reset_kv_only              __attribute__((weak));
extern __typeof__(tripi_eng_apply_phase_threads)        tripi_eng_apply_phase_threads        __attribute__((weak));
extern __typeof__(tripi_eng_sync_dense27b_phase_threads) tripi_eng_sync_dense27b_phase_threads __attribute__((weak));
extern __typeof__(tripi_eng_prefill_moe_hetero_phase)   tripi_eng_prefill_moe_hetero_phase   __attribute__((weak));
#endif
static inline void gen_apply_phase_threads(TriPiEngine *eng, TriPiExecPhase phase) {
#if defined(__GNUC__)
    if (tripi_eng_apply_phase_threads) tripi_eng_apply_phase_threads(eng, phase);
#else
    tripi_eng_apply_phase_threads(eng, phase);
#endif
}
static inline void gen_sync_dense27b_phase_threads(TriPiEngine *eng) {
#if defined(__GNUC__)
    if (tripi_eng_sync_dense27b_phase_threads) tripi_eng_sync_dense27b_phase_threads(eng);
#else
    tripi_eng_sync_dense27b_phase_threads(eng);
#endif
}
#include "tripi_grammar.h"
#include "tripi_head_select.h"
#include "tripi_mkkv.h"
#include "tripi_req_opts.h"
#include "tripi_sampler_ext.h"
#include "tripi_spec_econ.h"
#include "tripi_spec_moe_mask.h"
#include "tripi_spec_prefill.h"
#include "tripi_stop_match.h"
#include "tripi_tools.h"

#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef TRIPI_FINISH_GRAMMAR_INCOMPLETE
#define TRIPI_FINISH_GRAMMAR_INCOMPLETE "incomplete"
#endif

/* Weak linkage for E5 grammar & X2 extended sampler symbols so legacy partial-linkage
 * host harnesses that omit tripi_grammar.c / tripi_sampler_ext.c link cleanly while
 * libtripi_engine.so, tripi-test, and test-gen-compat-unit resolve the strong definitions. */
#if defined(__GNUC__)
extern __typeof__(tripi_grammar_limits_default)          tripi_grammar_limits_default          __attribute__((weak));
extern __typeof__(tripi_grammar_compile)                 tripi_grammar_compile                 __attribute__((weak));
extern __typeof__(tripi_grammar_destroy)                 tripi_grammar_destroy                 __attribute__((weak));
extern __typeof__(tripi_grammar_validate_stops)          tripi_grammar_validate_stops          __attribute__((weak));
extern __typeof__(tripi_grammar_vocab_create_fn)         tripi_grammar_vocab_create_fn         __attribute__((weak));
extern __typeof__(tripi_grammar_vocab_destroy)           tripi_grammar_vocab_destroy           __attribute__((weak));
extern __typeof__(tripi_grammar_state_create)            tripi_grammar_state_create            __attribute__((weak));
extern __typeof__(tripi_grammar_state_clone)             tripi_grammar_state_clone             __attribute__((weak));
extern __typeof__(tripi_grammar_state_destroy)           tripi_grammar_state_destroy           __attribute__((weak));
extern __typeof__(tripi_grammar_state_advance_token)     tripi_grammar_state_advance_token     __attribute__((weak));
extern __typeof__(tripi_grammar_state_allow_single_token) tripi_grammar_state_allow_single_token __attribute__((weak));
extern __typeof__(tripi_grammar_can_accept_eos)          tripi_grammar_can_accept_eos          __attribute__((weak));
extern __typeof__(tripi_grammar_state_finish)            tripi_grammar_state_finish            __attribute__((weak));
extern __typeof__(tripi_grammar_allow_ctx_prepare)       tripi_grammar_allow_ctx_prepare       __attribute__((weak));
extern __typeof__(tripi_grammar_allow_token)             tripi_grammar_allow_token             __attribute__((weak));

extern __typeof__(tripi_penalty_window_init)             tripi_penalty_window_init             __attribute__((weak));
extern __typeof__(tripi_penalty_window_destroy)          tripi_penalty_window_destroy          __attribute__((weak));
extern __typeof__(tripi_penalty_window_push)             tripi_penalty_window_push             __attribute__((weak));
extern __typeof__(tripi_engine_sample_ex_window)         tripi_engine_sample_ex_window         __attribute__((weak));
extern __typeof__(tripi_advanced_sampler_params_default) tripi_advanced_sampler_params_default __attribute__((weak));
extern __typeof__(tripi_mirostat_v2_state_init)          tripi_mirostat_v2_state_init          __attribute__((weak));
extern __typeof__(tripi_engine_sample_advanced)          tripi_engine_sample_advanced          __attribute__((weak));
extern __typeof__(tripi_sampler_sparse_topk_exact)       tripi_sampler_sparse_topk_exact       __attribute__((weak));
extern __typeof__(tripi_spec_verify_ex)                  tripi_spec_verify_ex                  __attribute__((weak));

extern __typeof__(tripi_tok_vocab_size)                  tripi_tok_vocab_size                  __attribute__((weak));
extern __typeof__(tripi_tok_bos_id)                      tripi_tok_bos_id                      __attribute__((weak));
extern __typeof__(tripi_tok_pad_id)                      tripi_tok_pad_id                      __attribute__((weak));
extern __typeof__(tripi_tok_mask_id)                     tripi_tok_mask_id                     __attribute__((weak));
extern __typeof__(tripi_tok_mode)                        tripi_tok_mode                        __attribute__((weak));

extern __typeof__(tripi_mkkv_attn_sculpt_has_cite_lock)  tripi_mkkv_attn_sculpt_has_cite_lock  __attribute__((weak));
extern __typeof__(tripi_mkkv_cite_lock_init)             tripi_mkkv_cite_lock_init             __attribute__((weak));
extern __typeof__(tripi_mkkv_cite_lock_feed)             tripi_mkkv_cite_lock_feed             __attribute__((weak));
extern __typeof__(tripi_mkkv_sculpt_build_postcite_bias) tripi_mkkv_sculpt_build_postcite_bias __attribute__((weak));
extern __typeof__(tripi_gemma4_update_doc_bias)          tripi_gemma4_update_doc_bias          __attribute__((weak));
extern __typeof__(tripi_engine_gemma4_tmax_rope)         tripi_engine_gemma4_tmax_rope         __attribute__((weak));
extern __typeof__(tripi_v4_moe_kv_min_pos)               tripi_v4_moe_kv_min_pos               __attribute__((weak));
#endif

static bool gen_moe_mkkv_prefix_active(const TriPiEngine *eng) {
    if (!eng || !eng->v4_moe) return false;
#if defined(__GNUC__)
    if (!tripi_v4_moe_kv_min_pos) return false;
#endif
    return tripi_v4_moe_kv_min_pos(eng->v4_moe) > 0;
}

/* Live post-citation cite-lock controller (p10b). Zero allocations on idle/non-citing paths. */
typedef struct {
    bool                       active;
    const TriPiMkkvAttnSculpt *cfg;
    uint32_t                   doc_tokens;
    int32_t                    pos_offset;
    TriPiStreamDecoder         sdec;
    TriPiMkkvCiteLockState     state;
    bool                      *out_triggered;
    char                      *out_cited_id;
} GenCiteLockCtx;

static void gen_cite_lock_init(GenCiteLockCtx *cl, const TriPiEngine *eng,
                               bool g4_kv_active, const TriPiGenEmitHandoff *handoff_opt) {
    memset(cl, 0, sizeof(*cl));
    if (handoff_opt) {
        if (handoff_opt->out_cite_lock_triggered) *handoff_opt->out_cite_lock_triggered = false;
        if (handoff_opt->out_cited_chunk_id)      handoff_opt->out_cited_chunk_id[0] = '\0';
        cl->out_triggered = handoff_opt->out_cite_lock_triggered;
        cl->out_cited_id  = handoff_opt->out_cited_chunk_id;
    }
    if (!g4_kv_active || !eng || !eng->gemma4_runner || !eng->tok || !handoff_opt ||
        !handoff_opt->mkkv_attn_sculpt || !handoff_opt->mkkv_attn_sculpt->enabled ||
        handoff_opt->mkkv_doc_tokens <= 0 || handoff_opt->mkkv_pos_offset < 0) {
        return;
    }
    if (!tripi_mkkv_attn_sculpt_has_cite_lock || !tripi_mkkv_cite_lock_init ||
        !tripi_mkkv_cite_lock_feed || !tripi_mkkv_sculpt_build_postcite_bias ||
        !tripi_gemma4_update_doc_bias) {
        return;
    }
    if (!tripi_mkkv_attn_sculpt_has_cite_lock(handoff_opt->mkkv_attn_sculpt)) {
        return;
    }
    cl->active     = true;
    cl->cfg        = handoff_opt->mkkv_attn_sculpt;
    cl->doc_tokens = (uint32_t)handoff_opt->mkkv_doc_tokens;
    cl->pos_offset = handoff_opt->mkkv_pos_offset;
    tripi_sdec_init(&cl->sdec, eng->tok, true);
    tripi_mkkv_cite_lock_init(&cl->state);
}

/* Probe whether any accepted draft toks[1..a_commit-1] closes [mem:ID].
 * Returns the first triggering index j in [1, a_commit-1], or 0 if none triggers. */
static int gen_cite_lock_probe_verify_cut(const GenCiteLockCtx *cl,
                                          const int32_t *toks, int a_commit, int n_out_before) {
    if (!cl || !cl->active || cl->state.done || !toks || a_commit <= 1) return 0;
    TriPiStreamDecoder tmp_sdec = cl->sdec;
    TriPiMkkvCiteLockState tmp_st = cl->state;
    char piece[256];
    for (int j = 1; j < a_commit; j++) {
        size_t plen = tripi_sdec_push(&tmp_sdec, toks[j], piece, sizeof(piece));
        if (tripi_mkkv_cite_lock_feed(&tmp_st, cl->cfg, n_out_before + j, piece, plen)) {
            return j;
        }
        if (tmp_st.done) break;
    }
    return 0;
}

/* Feed one committed generated token into the live cite-lock DFA.
 * On the exact locking transition, rebuilds post-citation doc_bias and updates the
 * Gemma-4 runner immediately so the NEXT decode step attends under cite-lock.
 * Returns 0 on success, -1 on allocation/backend update failure. */
static int gen_cite_lock_on_token(GenCiteLockCtx *cl, TriPiEngine *eng,
                                  int32_t tok, int total_gen_tokens) {
    if (!cl || !cl->active || cl->state.done) return 0;
    char piece[256];
    size_t plen = tripi_sdec_push(&cl->sdec, tok, piece, sizeof(piece));
    if (!tripi_mkkv_cite_lock_feed(&cl->state, cl->cfg, total_gen_tokens, piece, plen)) {
        return 0;
    }
    if (cl->out_triggered) *cl->out_triggered = true;
    if (cl->out_cited_id) {
        snprintf(cl->out_cited_id, TRIPI_MKKV_CHUNK_ID_MAX_LEN + 1u, "%s", cl->state.locked_id);
    }
    size_t bias_cap = (size_t)cl->pos_offset + (size_t)cl->doc_tokens;
    if (bias_cap == 0u) return 0;
    float *bias = (float *)malloc(bias_cap * sizeof(float));
    if (!bias) return -1;
    int32_t bias_len = 0;
    int rc = tripi_mkkv_sculpt_build_postcite_bias(cl->cfg, cl->state.locked_id,
                                                   cl->doc_tokens, cl->pos_offset,
                                                   bias, bias_cap, &bias_len);
    if (rc == 0) {
        rc = tripi_gemma4_update_doc_bias(eng->gemma4_runner, bias, bias_len);
    }
    free(bias);
    return (rc == 0) ? 0 : -1;
}

/* ============================================================================
 * High-Level Generation (Plain, Qwen4 Native MTP / Hybrid PLD+MTP, MoE PLD, Eagle3)
 * ============================================================================ */
typedef struct {
    int32_t            token_id;
    char               raw_bytes[64];
    size_t             raw_len;
    TriPiSampleResult  sres;
    TriPiStreamDecoder sdec_before;
} PendingLpToken;

typedef struct {
    TriPiStreamDecoder  local_sdec;
    TriPiStreamDecoder *sdec;
    TriPiStopMatcher    local_stop_matcher;
    TriPiStopMatcher   *stop_matcher;
    bool                owns_stop_matcher;
    TriPiTokenCallback  cb;
    void               *cb_user;
    const TriPiGenParams *params;
    const TriPiReqOptions *opts;
    const char        **merged_stops;
    bool                stopped_by_str;
    bool                stop_err;
    bool                cancelled;
    int                 tool_closes;
    char                tool_carry[16];
    size_t              tool_carry_len;
    /* Deferred logprob queue for exact alignment across multi-token UTF-8 buffering & stop stripping */
    PendingLpToken     *pending_lp;
    int                 pending_lp_cnt;
    int                 pending_lp_cap;
    /* Per-token inter-token latency capture (ms) */
    double              last_tok_t;
    double             *itl_ms;
    int                 itl_cnt;
    int                 itl_cap;
    /* Per-decode-pass wall latency (ms) and emitted tokens per pass (I1) */
    double             *pass_ms;
    double             *pass_toks;
    int                 pass_cnt;
    int                 pass_cap;
} EmitCtx;

static void record_pass(EmitCtx *ec, double ms, double n_toks) {
    if (ec && ec->pass_ms && ec->pass_toks && ec->pass_cnt < ec->pass_cap) {
        ec->pass_ms[ec->pass_cnt]   = ms;
        ec->pass_toks[ec->pass_cnt] = n_toks;
        ec->pass_cnt++;
    }
}

static int cmp_double_asc(const void *a, const void *b) {
    double da = *(const double *)a, db = *(const double *)b;
    return (da < db) ? -1 : ((da > db) ? 1 : 0);
}

/* Extract exact raw byte delta contributed by a single token across streaming UTF-8 buffering. */
static void gen_decode_piece_delta(
    const TriPiStreamDecoder *sdec_before,
    const TriPiStreamDecoder *sdec_after,
    const char *emitted_piece,
    size_t emitted_len,
    int32_t tid,
    char *out_buf,
    size_t out_cap,
    size_t *out_len
) {
    if (out_len) *out_len = 0u;
    if (!out_buf || out_cap == 0u) return;
    out_buf[0] = '\0';

    char combined[1056];
    size_t comb_len = 0u;
    if (emitted_piece && emitted_len > 0u) {
        size_t cp = (emitted_len < sizeof(combined) - 1u) ? emitted_len : (sizeof(combined) - 1u);
        memcpy(combined, emitted_piece, cp);
        comb_len = cp;
    }
    if (sdec_after && sdec_after->pending_len > 0) {
        size_t plen = (size_t)sdec_after->pending_len;
        if (plen > sizeof(sdec_after->pending)) plen = sizeof(sdec_after->pending);
        if (comb_len + plen < sizeof(combined)) {
            memcpy(combined + comb_len, sdec_after->pending, plen);
            comb_len += plen;
        }
    }

    size_t before_len = (sdec_before && sdec_before->pending_len > 0)
                      ? (size_t)sdec_before->pending_len : 0u;
    if (before_len > sizeof(sdec_before->pending)) before_len = sizeof(sdec_before->pending);

    const char *src = combined;
    size_t slen = comb_len;
    char fallback[256];

    if (before_len > 0u) {
        if (comb_len >= before_len && memcmp(combined, sdec_before->pending, before_len) == 0) {
            src  = combined + before_len;
            slen = comb_len - before_len;
        } else if (sdec_before->tok) {
            /* Invalid continuation flushed old pending bytes as U+FFFD: decode tid standalone */
            TriPiStreamDecoder tmp;
            tripi_sdec_init(&tmp, sdec_before->tok, false);
            tmp.first_emitted = true;
            size_t fn = tripi_sdec_push(&tmp, tid, fallback, sizeof(fallback));
            if (tmp.pending_len > 0 && fn + (size_t)tmp.pending_len < sizeof(fallback)) {
                memcpy(fallback + fn, tmp.pending, (size_t)tmp.pending_len);
                fn += (size_t)tmp.pending_len;
            }
            src  = fallback;
            slen = fn;
        }
    }

    size_t copy_n = (slen < out_cap - 1u) ? slen : (out_cap - 1u);
    if (copy_n > 0u) memcpy(out_buf, src, copy_n);
    out_buf[copy_n] = '\0';
    if (out_len) *out_len = copy_n;
}

static bool gen_deliver_one_logprob(
    EmitCtx *ec,
    const TriPiStreamDecoder *sdec_before,
    int32_t tid,
    const char *raw_bytes,
    size_t raw_len,
    const TriPiSampleResult *sres
) {
    if (!ec || !ec->opts || !ec->opts->logprobs || !ec->opts->logprob_sink ||
        !sres || !sres->has_logprobs) {
        return false;
    }

    TriPiLogprobAltInfo alt_info[TRIPI_REQ_OPTS_MAX_TOP_LOGPROBS];
    char alt_bufs[TRIPI_REQ_OPTS_MAX_TOP_LOGPROBS][128];
    int32_t n_alt = sres->n_top_logprobs;
    if (n_alt < 0) n_alt = 0;
    if (n_alt > TRIPI_REQ_OPTS_MAX_TOP_LOGPROBS) n_alt = TRIPI_REQ_OPTS_MAX_TOP_LOGPROBS;

    for (int32_t k = 0; k < n_alt; k++) {
        int32_t atid = sres->top_logprobs[k].token_id;
        alt_info[k].token_id = atid;
        alt_info[k].logprob  = sres->top_logprobs[k].logprob;
        alt_bufs[k][0]       = '\0';
        size_t alen          = 0u;
        if (atid == tid && raw_bytes) {
            size_t cn = (raw_len < sizeof(alt_bufs[k]) - 1u) ? raw_len : (sizeof(alt_bufs[k]) - 1u);
            if (cn > 0u) memcpy(alt_bufs[k], raw_bytes, cn);
            alt_bufs[k][cn] = '\0';
            alen = cn;
        } else if (sdec_before && sdec_before->tok) {
            TriPiStreamDecoder alt_sdec = *sdec_before;
            alt_sdec.skip_special = false;
            char apiece[256];
            apiece[0] = '\0';
            size_t aplen = tripi_sdec_push(&alt_sdec, atid, apiece, sizeof(apiece));
            gen_decode_piece_delta(sdec_before, &alt_sdec,
                                   (aplen > 0u) ? apiece : NULL, aplen, atid,
                                   alt_bufs[k], sizeof(alt_bufs[k]), &alen);
        }
        alt_info[k].utf8_bytes = alt_bufs[k];
        alt_info[k].utf8_len   = alen;
    }

    TriPiTokenLogprob entry;
    memset(&entry, 0, sizeof(entry));
    entry.token_id           = tid;
    entry.utf8_bytes         = raw_bytes ? raw_bytes : "";
    entry.utf8_len           = raw_len;
    entry.logprob            = sres->logprob;
    entry.draw_prob          = sres->draw_prob;
    entry.top_alternatives   = (n_alt > 0) ? alt_info : NULL;
    entry.n_top_alternatives = n_alt;

    if (ec->opts->logprob_sink(&entry, ec->opts->logprob_sink_user) != 0) {
        ec->cancelled = true;
        return true;
    }
    return false;
}

static int gen_push_pending_lp(
    EmitCtx *ec,
    const TriPiStreamDecoder *sdec_before,
    int32_t tid,
    const char *raw_bytes,
    size_t raw_len,
    const TriPiSampleResult *sres
) {
    if (ec->pending_lp_cnt >= ec->pending_lp_cap) {
        int ncap = (ec->pending_lp_cap > 0) ? (ec->pending_lp_cap * 2) : 8;
        PendingLpToken *nb = (PendingLpToken *)realloc(
            ec->pending_lp, (size_t)ncap * sizeof(PendingLpToken));
        if (!nb) return -1;
        ec->pending_lp     = nb;
        ec->pending_lp_cap = ncap;
    }
    PendingLpToken *slot = &ec->pending_lp[ec->pending_lp_cnt++];
    memset(slot, 0, sizeof(*slot));
    slot->token_id = tid;
    size_t cn = (raw_len < sizeof(slot->raw_bytes) - 1u) ? raw_len : (sizeof(slot->raw_bytes) - 1u);
    if (cn > 0u && raw_bytes) memcpy(slot->raw_bytes, raw_bytes, cn);
    slot->raw_bytes[cn] = '\0';
    slot->raw_len       = cn;
    slot->sres          = *sres;
    if (sdec_before) slot->sdec_before = *sdec_before;
    return 0;
}

static bool gen_flush_pending_lp(EmitCtx *ec) {
    if (!ec || ec->pending_lp_cnt <= 0) return false;
    bool cancelled = false;
    for (int i = 0; i < ec->pending_lp_cnt; i++) {
        PendingLpToken *p = &ec->pending_lp[i];
        if (gen_deliver_one_logprob(ec, &p->sdec_before, p->token_id,
                                    p->raw_bytes, p->raw_len, &p->sres)) {
            cancelled = true;
            break;
        }
    }
    ec->pending_lp_cnt = 0;
    return cancelled;
}

static void gen_clear_pending_lp(EmitCtx *ec) {
    if (ec) ec->pending_lp_cnt = 0;
}

static void gen_free_pending_lp(EmitCtx *ec) {
    if (!ec) return;
    free(ec->pending_lp);
    ec->pending_lp     = NULL;
    ec->pending_lp_cnt = 0;
    ec->pending_lp_cap = 0;
}

static bool emit_token_ex(EmitCtx *ec, const TriPiTokenizer *tok, int32_t tid,
                          const TriPiSampleResult *sres_opt) {
    double now_t = tripi_eng_now_sec();
    if (ec->last_tok_t > 0.0 && ec->itl_ms && ec->itl_cnt < ec->itl_cap) {
        ec->itl_ms[ec->itl_cnt++] = (now_t - ec->last_tok_t) * 1e3;
    }
    ec->last_tok_t = now_t;
    if (tripi_tok_is_eos(tok, tid)) return true;

    const bool want_sink = (ec->opts && ec->opts->logprobs && ec->opts->logprob_sink &&
                            sres_opt && sres_opt->has_logprobs);
    TriPiStreamDecoder sdec_before;
    if (want_sink && ec->sdec) {
        sdec_before = *ec->sdec;
    } else {
        memset(&sdec_before, 0, sizeof(sdec_before));
    }

    char piece[1024];
    piece[0] = '\0';
    size_t plen = 0;
    TriPiStopDecStatus ds = tripi_stop_decode_token(ec->sdec, ec->stop_matcher, tid,
                                                    piece, sizeof(piece), &plen);
    if (ds == TRIPI_STOP_DEC_ERR) {
        gen_clear_pending_lp(ec);
        ec->stop_err = true;
        return true;
    }
    if (ds == TRIPI_STOP_DEC_MATCH) {
        /* Stop stripping: discard this token AND any buffered partial UTF-8 tokens that completed into it. */
        gen_clear_pending_lp(ec);
        ec->stopped_by_str = true;
        return true;
    }

    char raw_bytes[1024];
    size_t raw_len = 0u;
    if (want_sink) {
        gen_decode_piece_delta(&sdec_before, ec->sdec,
                               (plen > 0u) ? piece : NULL, plen, tid,
                               raw_bytes, sizeof(raw_bytes), &raw_len);
    }

    if (plen == 0) {
        if (want_sink) {
            if (ec->sdec && ec->sdec->pending_len > 0) {
                if (gen_push_pending_lp(ec, &sdec_before, tid, raw_bytes, raw_len, sres_opt) != 0) {
                    ec->stop_err = true;
                    return true;
                }
            } else {
                if (gen_flush_pending_lp(ec)) return true;
                if (gen_deliver_one_logprob(ec, &sdec_before, tid, raw_bytes, raw_len, sres_opt)) {
                    return true;
                }
            }
        }
        return false;
    }

    if (ec->cb && ec->cb(tid, piece, plen, ec->cb_user) != 0) {
        gen_clear_pending_lp(ec);
        ec->cancelled = true;
        return true;
    }
    if (want_sink) {
        if (gen_flush_pending_lp(ec)) return true;
        if (gen_deliver_one_logprob(ec, &sdec_before, tid, raw_bytes, raw_len, sres_opt)) {
            return true;
        }
    }
    if (ec->params && ec->params->stop_after_tool_calls > 0) {
        ec->tool_closes += tripi_tool_close_count(ec->tool_carry, &ec->tool_carry_len, piece, plen);
        if (ec->tool_closes >= ec->params->stop_after_tool_calls) {
            return true;
        }
    }
    return false;
}

static bool emit_token(EmitCtx *ec, const TriPiTokenizer *tok, int32_t tid) {
    return emit_token_ex(ec, tok, tid, NULL);
}

static bool emit_spec_accepted(
    EmitCtx *ec,
    const TriPiTokenizer *tok,
    const int32_t *tokens,
    int count,
    int32_t *out,
    int *n_out,
    int max_new
) {
    for (int j = 0; j < count && *n_out < max_new; j++) {
        out[(*n_out)++] = tokens[j];
        if (emit_token(ec, tok, tokens[j])) return true;
    }
    return false;
}

static void record_spec_accept(TriPiGenStats *st, int acc_now, int pld_src, bool fallback_mtp) {
    st->accepted += acc_now;
    if (pld_src == 1)      st->pld_l1_accepted += acc_now;
    else if (pld_src == 2) st->pld_l2_accepted += acc_now;
    else if (fallback_mtp) st->mtp_accepted    += acc_now;
}

/* Speculation auto-gate: bookkeeping shared by the gate's plain steps (calibration + backoff windows).
 * Commits the token the step produced, feeds the plain EWMA, then runs the same emit / yield checks a
 * speculative pass runs. Returns true when generation must stop (stop string, EOS, cancel or yield). */
static bool spec_gate_plain_tail(
    EmitCtx *ec,
    TriPiEngine *eng,
    TriPiGenStats *st,
    const TriPiGenParams *gp,
    TriPiYieldCheck yield_fn,
    void *yield_user,
    int32_t *out,
    int *n_out,
    int32_t *cur,
    int *pos,
    int32_t nt,
    double dt_ms,
    TriPiSpecEcon *econ,
    TriPiSpecPassKind pass_kind
) {
    *cur = nt;
    out[(*n_out)++] = *cur;
    (*pos)++;
    st->passes++;
    record_pass(ec, dt_ms, 1.0);
    bool term = emit_token(ec, eng->tok, *cur);
    TriPiSpecPassKind eff_kind = pass_kind;
    if (eff_kind != TRIPI_SPEC_PASS_TRANSITION && term) {
        eff_kind = TRIPI_SPEC_PASS_TRUNCATED;
    }
    if (econ->adaptive_k) {
        tripi_spec_econ_note_width_pass_ex(econ, 0, dt_ms, 1, 0, eff_kind);
    } else if (eff_kind == TRIPI_SPEC_PASS_TRANSITION || eff_kind == TRIPI_SPEC_PASS_TRUNCATED) {
        econ->plain_steps_since_probe++;
    } else {
        tripi_spec_econ_note_plain(econ, dt_ms);
    }
    if (term) {
        snprintf(st->finish_reason, sizeof(st->finish_reason), ec->cancelled ? "cancelled" : "stop");
        return true;
    }
    if (yield_fn && ec->sdec->pending_len == 0 && *n_out < gp->max_new && *pos < eng->info.tmax &&
        yield_fn(yield_user)) {
        snprintf(st->finish_reason, sizeof(st->finish_reason), "yield");
        return true;
    }
    return false;
}

static inline bool spec_gids_valid(const int32_t *g_ids, int n, int vocab) {
    if (!g_ids || n <= 0) return false;
    for (int i = 0; i < n; i++) {
        if (g_ids[i] < 0 || (vocab > 0 && g_ids[i] >= vocab)) return false;
    }
    return true;
}

static bool spec_adaptive_k_env_enabled(void) {
    /* Opt-in: iter 210 measured +0.67% over 4 pairs, below the 1.5% noise floor. */
    const char *v = getenv("TRIPI_SPEC_ADAPTIVE_K");
    if (!v || !v[0]) return false;
    if (v[0] == '1' || v[0] == 't' || v[0] == 'T' || v[0] == 'y' || v[0] == 'Y') return true;
    if ((v[0] == 'o' || v[0] == 'O') && (v[1] == 'n' || v[1] == 'N') && v[2] == '\0') return true;
    return false;
}

static bool spec_adaptive_ema_asym_env(void) {
    const char *v = getenv("TRIPI_SPEC_ADAPTIVE_EMA");
    if (!v || !v[0]) return false;
    return (strcmp(v, "asym") == 0 || strcmp(v, "ASYM") == 0);
}

static TriPiSpecEconPriorKey spec_build_prior_key(const TriPiEngine *eng,
                                                  const TriPiGenParams *gp,
                                                  int strategy_kind,
                                                  bool det_penalized) {
    uint32_t bflags = 0u;
    if (eng->npu_runner != NULL)                                  bflags |= (1u << 0);
    if (eng->dense27b_runner != NULL)                             bflags |= (1u << 1);
    if (eng->gemma4_runner != NULL)                               bflags |= (1u << 2);
    if (eng->gpu_head.active && eng->w2_dec_allow_gpu != 0)       bflags |= (1u << 3);
    if (eng->gpu_shared.active)                                   bflags |= (1u << 4);
    if (det_penalized)                                            bflags |= (1u << 5);
    int dv = (gp && gp->draft_vocab > 0 && gp->draft_vocab < eng->info.vocab)
           ? gp->draft_vocab : eng->info.vocab;
    int dt = 0;
#if defined(__GNUC__)
    if (tripi_engine_get_phase_threads) {
        tripi_engine_get_phase_threads(eng, NULL, &dt);
    }
#else
    tripi_engine_get_phase_threads(eng, NULL, &dt);
#endif
    if (dt <= 0) {
        dt = (eng->resolved_cfg.initialized && eng->resolved_cfg.model.decode_threads > 0)
           ? eng->resolved_cfg.model.decode_threads
           : ((eng->w2_dec_threads > 0) ? eng->w2_dec_threads : eng->cfg.n_threads);
    }
    TriPiSpecEconPriorKey key = {
        .strategy_kind = strategy_kind,
        .backend_flags = bflags,
        .has_stream    = eng->info.has_stream ? 1 : 0,
        .draft_vocab   = dv,
        .dec_threads   = dt,
        .lora_active   = (eng->lora != NULL) ? 1 : 0,
    };
    return key;
}

static void spec_init_adaptive_widths(TriPiSpecEcon *econ, TriPiEngine *eng,
                                      const TriPiGenParams *gp, int strategy_kind,
                                      bool det_penalized, int max_cap, int initial_k,
                                      bool allow_adaptive,
                                      TriPiSpecEconPriorKey *out_key, bool *out_has_key) {
    if (!allow_adaptive || max_cap < 1) return;
    int cands[TRIPI_SPEC_ECON_MAX_CANDS];
    int n = 0;
    cands[n++] = 0;
    if (eng->info.family == TRIPI_FAMILY_GEMMA4) {
        /* Compiled Gemma-4 NPU graph: M=4 (k=3) is the supported graph width */
        if (max_cap >= 3) cands[n++] = 3;
        else              cands[n++] = max_cap;
    } else if (eng->info.has_stream && eng->info.NE > 0) {
        /* Streamed MoE: bounded 0..2 */
        for (int k = 1; k <= 2 && k <= max_cap; k++) cands[n++] = k;
    } else if (eng->info.NE > 0) {
        /* Resident MoE (or NPU MoE): bounded 0..3 (0..2 if NPU graph capped) */
        int hi = (eng->npu_runner != NULL) ? 2 : 3;
        for (int k = 1; k <= hi && k <= max_cap; k++) cands[n++] = k;
    } else if (eng->dense27b_runner != NULL) {
        /* Compiled Dense-27B NPU: bounded 0..3 */
        for (int k = 1; k <= 3 && k <= max_cap; k++) cands[n++] = k;
    } else {
        /* Dense CPU: bounded 0, 2, 3, 4 (plus 1 if max_cap < 2) */
        if (max_cap < 2) cands[n++] = 1;
        for (int k = 2; k <= 4 && k <= max_cap; k++) cands[n++] = k;
    }
    if (n >= 2) {
        tripi_spec_econ_init_widths(econ, cands, n, initial_k);
        tripi_spec_econ_set_asym_ema(econ, spec_adaptive_ema_asym_env());
        TriPiSpecEconPriorKey key = spec_build_prior_key(eng, gp, strategy_kind, det_penalized);
        pthread_mutex_lock(&eng->spec_prior_mu);
        (void)tripi_spec_econ_seed_from_prior(econ, &eng->spec_prior, &key);
        pthread_mutex_unlock(&eng->spec_prior_mu);
        if (out_key) *out_key = key;
        if (out_has_key) *out_has_key = true;
    }
}

static inline int32_t gen_g4_live_pos(const TriPiEngine *eng) {
    if (!eng || !eng->gemma4_runner) return -1;
    return tripi_gemma4_phys_offset(eng->gemma4_runner) + tripi_gemma4_phys_pos(eng->gemma4_runner);
}

static inline void gen_g4_inval_cache(TriPiEngine *eng, TriPiG4CacheInvalReason reason) {
    if (!eng) return;
    eng->gemma4_logits_ready = false;
    if (tripi_g4_logits_cache_invalidate_eng) {
        tripi_g4_logits_cache_invalidate_eng(eng, reason);
    }
}

static void gen_query_head_caps(const TriPiEngine *eng,
                                bool is_mkkv,
                                bool has_prompt_embeds,
                                bool has_literal_hints,
                                TriPiFamilyPhaseCaps *out) {
    memset(out, 0, sizeof(*out));
    if (!eng) return;
    TriPiHeadRuntimeCaps rt;
    memset(&rt, 0, sizeof(rt));
    rt.has_fused_topk    = (eng->info.family == TRIPI_FAMILY_GEMMA4 && eng->gemma4_runner != NULL && !eng->ops)
                         ? tripi_gemma4_has_fused_topk(eng->gemma4_runner)
                         : eng->info.has_fused_topk;
    rt.has_mtp           = eng->info.has_mtp;
    rt.has_eagle3        = eng->info.has_eagle3;
    rt.has_drafter       = (eng->drafter != NULL) || eng->info.has_drafter;
    rt.has_dflash        = rt.has_drafter;
    rt.has_solospec      = (eng->solospec != NULL) || eng->info.has_solospec;
    rt.has_zaya_heads    = (eng->zaya_heads != NULL) || eng->info.has_zaya_heads;
    rt.has_pld           = (eng->pld != NULL) || (eng->info.family == TRIPI_FAMILY_PIXELLM);
    rt.has_literal_hints = has_literal_hints;
    rt.has_gpu_head      = eng->gpu_head.active || eng->info.has_gpu_head;
    rt.has_npu           = (eng->npu_runner != NULL) || (eng->dense27b_runner != NULL) ||
                           (eng->gemma4_runner != NULL) || eng->info.has_npu;
    rt.has_stream        = eng->info.has_stream;
    rt.has_loopres       = eng->info.has_loopres;
    rt.can_batch         = eng->info.can_batch;
    rt.is_mkkv           = is_mkkv;
    rt.has_prompt_embeds = has_prompt_embeds;
    if (eng->ops) {
        rt.has_dynamic_ops       = true;
        rt.dynamic_ops_caps      = eng->arch_desc ? eng->arch_desc->caps : 0ULL;
        rt.dynamic_drafter_caps  = eng->arch_desc ? eng->arch_desc->drafter_caps : 0u;
        rt.dynamic_has_logits_op = (eng->ops->logits != NULL);
        rt.dynamic_has_batch_op  = (eng->ops->batch_forward != NULL);
        rt.dynamic_has_verify_op = (eng->ops->verify_batch != NULL);
    }
    if (tripi_head_select_query_caps) {
        tripi_head_select_query_caps(&eng->info, &rt, out);
        return;
    }
    /* Conservative fallback for partial-linkage host harnesses that omit tripi_head_select.c */
    out->family = eng->info.family;
    out->max_topk_fast = 256;
    out->phase_caps = TRIPI_HPC_PREFILL | TRIPI_HPC_STEP | TRIPI_HPC_ARGMAX | TRIPI_HPC_FULL_LOGITS;
    if (eng->info.family == TRIPI_FAMILY_GEMMA4) {
        out->phase_caps |= TRIPI_HPC_DIRECT_PREFILL_LOGITS | TRIPI_HPC_DIRECT_STEP_LOGITS | TRIPI_HPC_CACHED_LOGITS;
        if (rt.has_fused_topk) out->phase_caps |= TRIPI_HPC_FUSED_TOPK;
    } else if (eng->info.family == TRIPI_FAMILY_FLUNG) {
        out->phase_caps = TRIPI_HPC_SPECIALIZED_GEN;
        out->max_topk_fast = 0;
    } else if (eng->info.family == TRIPI_FAMILY_PIXELLM) {
        out->phase_caps = TRIPI_HPC_PREFILL | TRIPI_HPC_STEP | TRIPI_HPC_FULL_LOGITS |
                          TRIPI_HPC_NATIVE_257_LOGITS | TRIPI_HPC_SPECIALIZED_GEN;
        out->max_topk_fast = 0;
    }
    out->spec_routes = TRIPI_SPEC_ROUTE_ALL_MASK;
    out->family_spec_routes = TRIPI_SPEC_ROUTE_ALL_MASK;
}

static bool gen_opts_has_ext_inline(const TriPiReqOptions *opts) {
    if (!opts) return false;
    return opts->min_p > 0.0f ||
           (opts->typical_p > 0.0f && opts->typical_p < 1.0f) ||
           fabsf(opts->presence_penalty) > 1e-6f ||
           fabsf(opts->frequency_penalty) > 1e-6f ||
           opts->penalty_window > 0 ||
           opts->dry_multiplier > 0.0f ||
           opts->xtc_probability > 0.0f ||
           opts->mirostat_mode != 0 ||
           opts->n_logit_biases > 0u ||
           opts->logprobs || opts->top_logprobs > 0 || opts->logprob_sink != NULL ||
           opts->constraint_kind != TRIPI_CONSTRAINT_NONE;
}

static bool gen_opts_use_sample_ex(const TriPiReqOptions *opts) {
    if (!opts) return false;
    return opts->min_p > 0.0f ||
           (opts->typical_p > 0.0f && opts->typical_p < 1.0f) ||
           opts->presence_penalty != 0.0f ||
           opts->frequency_penalty != 0.0f ||
           opts->penalty_window > 0 ||
           opts->n_logit_biases > 0u ||
           opts->logprobs || opts->top_logprobs > 0 ||
           opts->logprob_sink != NULL;
}

/* Exact RFC-3629 UTF-8 8-state FSM allow-mask hook for PixelLM 257-way logits (E4/E5 hook). */
static bool gen_pixel_utf8_allow_fn(int32_t c, void *user) {
    int state = *(const int *)user;
    if (state < 0 || state >= 8 || c < 0 || c >= 257) return false;
    if (state == 0) {
        if (c < 0x80 || c == TRIPI_PIXEL_EOS_ID) return true;
        return (c >= 0xC2 && c < 0xF5);
    }
    if (state == 1 || state == 2 || state == 3) return (c >= 0x80 && c < 0xC0);
    if (state == 4) return (c >= 0xA0 && c < 0xC0);
    if (state == 5) return (c >= 0x80 && c < 0xA0);
    if (state == 6) return (c >= 0x90 && c < 0xC0);
    if (state == 7) return (c >= 0x80 && c < 0x90);
    return false;
}

static TriPiHeadRoute gen_decide_head(const TriPiFamilyPhaseCaps *caps,
                                      const TriPiEngine *eng,
                                      TriPiHeadPhase phase,
                                      const TriPiGenParams *gp,
                                      const TriPiReqOptions *opts,
                                      bool allow_native_special,
                                      TriPiHeadSelectDecision *out) {
    TriPiHeadSelectInput in;
    memset(&in, 0, sizeof(in));
    in.phase                = phase;
    in.vocab                = eng ? eng->info.vocab : 0;
    in.gp                   = gp;
    in.opts                 = opts;
    in.allow_native_special = allow_native_special;
    if (tripi_head_select_route) {
        return tripi_head_select_route(caps, &in, out);
    }
    /* Conservative fallback for partial-linkage host harnesses */
    memset(out, 0, sizeof(*out));
    TriPiCanonSampler cs;
    tripi_canonicalize_sampler(gp, in.vocab, &cs);
    bool has_ext = gen_opts_has_ext_inline(opts);
    if (caps->family == TRIPI_FAMILY_FLUNG || caps->family == TRIPI_FAMILY_PIXELLM) {
        out->route = TRIPI_HEAD_ROUTE_NATIVE_SPECIAL;
        return out->route;
    }
    if (has_ext || !cs.greedy) {
        int eff_tk = (cs.temperature <= 1e-6f) ? 1 : cs.top_k;
        if (!has_ext && (caps->phase_caps & TRIPI_HPC_FUSED_TOPK) && eff_tk >= 1 && eff_tk <= 256) {
            out->route = TRIPI_HEAD_ROUTE_TOPK;
            out->eff_top_k = eff_tk;
        } else {
            out->route = TRIPI_HEAD_ROUTE_FULL_LOGITS;
            out->requires_full_logits = true;
            out->use_direct_logits = ((caps->phase_caps & TRIPI_HPC_DIRECT_PREFILL_LOGITS) != 0ULL);
        }
    } else {
        out->route = TRIPI_HEAD_ROUTE_ARGMAX;
    }
    return out->route;
}

/* ============================================================================
 * E5 Constrained Grammar + X2 Extended Sampler Request-Local State
 * (Strictly zero allocations / zero overhead when disabled!)
 * ============================================================================ */

typedef struct {
    bool                       has_grammar;
    TriPiGrammar              *grammar;
    TriPiGrammarVocab         *gvocab;
    TriPiGrammarState         *gstate;
    TriPiGrammarAllowCtx       gallow;
    bool                       grammar_hit_eos;
    double                     grammar_compile_ms;
    double                     grammar_mask_ms;
    uint64_t                   grammar_mask_calls;

    bool                       has_ext_win;
    TriPiPenaltyWindow         pwin;

    bool                       has_adv_sampler;
    TriPiAdvancedSamplerParams adv_params;
    TriPiMirostatV2State       mirostat_st;
} GenExtState;

typedef struct {
    const TriPiTokenizer *tok;
    int32_t               tok_vocab;
    int32_t               bos_id;
    int32_t               pad_id;
    int32_t               mask_id;
    TriPiTokMode          mode;
    char                  scratch[512];
} GenGrammarVocabFillCtx;

static bool gen_grammar_vocab_fill_cb(int32_t token_id, TriPiGrammarTokenInfo *out, void *user) {
    GenGrammarVocabFillCtx *ctx = (GenGrammarVocabFillCtx *)user;
    if (!ctx || !ctx->tok || !out) return false;
    memset(out, 0, sizeof(*out));

    if (token_id < 0 || token_id >= ctx->tok_vocab) {
        out->is_special = true;
        return true;
    }
    if (tripi_tok_is_eos(ctx->tok, token_id)) {
        out->is_eos     = true;
        out->is_special = true;
        return true;
    }
    if (ctx->mode == TRIPI_TOK_MODE_BYTES) {
        if (token_id < 256) {
            ctx->scratch[0] = (char)(uint8_t)token_id;
            out->bytes      = ctx->scratch;
            out->len        = 1u;
            return true;
        }
        out->is_special = true;
        return true;
    }
    if (token_id == ctx->bos_id || token_id == ctx->pad_id || token_id == ctx->mask_id) {
        out->is_special = true;
        return true;
    }

    TriPiStreamDecoder dec;
    tripi_sdec_init(&dec, ctx->tok, true);
    dec.first_emitted = true;
    size_t n = tripi_sdec_push(&dec, token_id, ctx->scratch, sizeof(ctx->scratch) - 16u);
    if (dec.pending_len > 0) {
        size_t pl = (size_t)dec.pending_len;
        if (pl > sizeof(dec.pending)) pl = sizeof(dec.pending);
        if (n + pl <= sizeof(ctx->scratch)) {
            memcpy(ctx->scratch + n, dec.pending, pl);
            n += pl;
        }
    }
    if (n == 0u) {
        out->is_special = true;
        return true;
    }
    out->bytes = ctx->scratch;
    out->len   = (uint32_t)n;
    return true;
}

static void gen_ext_destroy(GenExtState *ext) {
    if (!ext) return;
    if (ext->gstate && tripi_grammar_state_destroy) tripi_grammar_state_destroy(ext->gstate);
    if (ext->gvocab && tripi_grammar_vocab_destroy) tripi_grammar_vocab_destroy(ext->gvocab);
    if (ext->grammar && tripi_grammar_destroy)      tripi_grammar_destroy(ext->grammar);
    if (ext->has_ext_win && tripi_penalty_window_destroy) {
        tripi_penalty_window_destroy(&ext->pwin);
    }
    memset(ext, 0, sizeof(*ext));
}

static int gen_ext_init(GenExtState *ext,
                        TriPiEngine *eng,
                        const TriPiReqOptions *opts,
                        const TriPiStopMatcher *stop_matcher_opt) {
    if (!ext) return 0;
    memset(ext, 0, sizeof(*ext));
    if (!opts) return 0;

    bool want_grammar = (opts->constraint_kind != TRIPI_CONSTRAINT_NONE && opts->constraint_strict);
    bool want_adv     = (opts->dry_multiplier > 0.0f ||
                         opts->xtc_probability > 0.0f ||
                         opts->mirostat_mode != 0);
    bool want_ext_win = (opts->penalty_window > 64) || (want_adv && opts->dry_multiplier > 0.0f);

    /* Fast exit: zero heap allocations and zero overhead when disabled */
    if (!want_grammar && !want_adv && !want_ext_win) {
        return 0;
    }

    if (want_adv) {
        if (opts->mirostat_mode == 1) {
            if (tripi_head_select_engine_set_error) {
                tripi_head_select_engine_set_error(eng, "tripi-gen: only mirostat_mode=0 or 2 is supported");
            }
            eng->last_error = TRIPI_OPS_ERR_INVAL;
            return TRIPI_OPS_ERR_INVAL;
        }
        if (opts->xtc_probability > 0.0f && opts->mirostat_mode != 0) {
            if (tripi_head_select_engine_set_error) {
                tripi_head_select_engine_set_error(eng, "tripi-gen: xtc_probability and mirostat_mode are mutually exclusive");
            }
            eng->last_error = TRIPI_OPS_ERR_INVAL;
            return TRIPI_OPS_ERR_INVAL;
        }
        if (!tripi_engine_sample_advanced || !tripi_advanced_sampler_params_default) {
            if (tripi_head_select_engine_set_error) {
                tripi_head_select_engine_set_error(eng, "tripi-gen: X2 advanced sampler module is not linked");
            }
            eng->last_error = TRIPI_OPS_ERR_UNSUPPORTED;
            return TRIPI_OPS_ERR_UNSUPPORTED;
        }
        tripi_advanced_sampler_params_default(&ext->adv_params);
        ext->adv_params.dry.multiplier     = opts->dry_multiplier;
        ext->adv_params.dry.base           = (opts->dry_base > 0.0f) ? opts->dry_base : TRIPI_DRY_DEFAULT_BASE;
        ext->adv_params.dry.allowed_length = (opts->dry_allowed_length > 0) ? opts->dry_allowed_length : TRIPI_DRY_DEFAULT_ALLOWED_LENGTH;
        ext->adv_params.dry.penalty_last_n = (opts->penalty_window > 0) ? opts->penalty_window : TRIPI_DRY_DEFAULT_PENALTY_LAST_N;
        ext->adv_params.xtc.probability    = opts->xtc_probability;
        ext->adv_params.xtc.threshold      = (opts->xtc_probability > 0.0f)
                                           ? ((opts->xtc_threshold > 0.0f) ? opts->xtc_threshold : 0.1f)
                                           : 0.0f;
        ext->adv_params.mirostat_v2.enabled = (opts->mirostat_mode == 2);
        ext->adv_params.mirostat_v2.tau     = (opts->mirostat_tau > 0.0f) ? opts->mirostat_tau : 5.0f;
        ext->adv_params.mirostat_v2.eta     = (opts->mirostat_eta > 0.0f) ? opts->mirostat_eta : 0.1f;
        if (ext->adv_params.mirostat_v2.enabled) {
            if (!tripi_mirostat_v2_state_init ||
                tripi_mirostat_v2_state_init(&ext->mirostat_st, ext->adv_params.mirostat_v2.tau) != 0) {
                eng->last_error = TRIPI_OPS_ERR_INVAL;
                return TRIPI_OPS_ERR_INVAL;
            }
        }
        ext->has_adv_sampler = true;
    }

    if (want_ext_win && tripi_penalty_window_init && tripi_penalty_window_destroy) {
        int32_t wsz = (opts->penalty_window > 0) ? opts->penalty_window : TRIPI_DRY_DEFAULT_PENALTY_LAST_N;
        if (tripi_penalty_window_init(&ext->pwin, wsz, eng->info.vocab) != 0) {
            gen_ext_destroy(ext);
            eng->last_error = TRIPI_OPS_ERR_BACKEND;
            return TRIPI_OPS_ERR_BACKEND;
        }
        ext->has_ext_win = true;
    }

    if (want_grammar) {
        if (!tripi_grammar_compile || !tripi_grammar_limits_default || !tripi_grammar_vocab_create_fn ||
            !tripi_grammar_state_create || !tripi_grammar_allow_ctx_prepare || !tripi_grammar_allow_token ||
            !tripi_grammar_state_advance_token || !tripi_grammar_state_finish || !eng->tok) {
            gen_ext_destroy(ext);
            if (tripi_head_select_engine_set_error) {
                tripi_head_select_engine_set_error(
                    eng, eng->tok ? "tripi-gen: E5 grammar engine is not linked"
                                  : "tripi-gen: strict grammar requires an attached tokenizer");
            }
            eng->last_error = TRIPI_OPS_ERR_UNSUPPORTED;
            return TRIPI_OPS_ERR_UNSUPPORTED;
        }

        TriPiGrammarLimits glim;
        tripi_grammar_limits_default(&glim);
        glim.strict = true;
        TriPiGrammarStatus gst = TRIPI_GRAMMAR_OK;
        char gerr[256] = {0};
        double t0 = tripi_eng_now_sec();
        ext->grammar = tripi_grammar_compile(opts->constraint_kind,
                                             opts->constraint_spec,
                                             opts->constraint_spec_len,
                                             &glim, &gst, gerr, sizeof(gerr));
        ext->grammar_compile_ms = (tripi_eng_now_sec() - t0) * 1e3;
        if (!ext->grammar) {
            gen_ext_destroy(ext);
            if (tripi_head_select_engine_set_error) {
                tripi_head_select_engine_set_error(eng, gerr[0] ? gerr : "tripi-gen: grammar compilation failed");
            }
            eng->last_error = TRIPI_OPS_ERR_INVAL;
            return TRIPI_OPS_ERR_INVAL;
        }

        /* Validate active non-empty stop strings against compiled grammar before prefill */
        if (stop_matcher_opt && stop_matcher_opt->n_active > 0 && stop_matcher_opt->stops &&
            tripi_grammar_validate_stops) {
            const char *active_stops[TRIPI_REQ_OPTS_MAX_STOPS + 32u];
            size_t n_act = 0u;
            for (int si = 0; si < stop_matcher_opt->n_stops &&
                             n_act < sizeof(active_stops) / sizeof(active_stops[0]); si++) {
                if (stop_matcher_opt->stops[si] && stop_matcher_opt->stops[si][0]) {
                    active_stops[n_act++] = stop_matcher_opt->stops[si];
                }
            }
            if (n_act > 0u) {
                TriPiGrammarStatus sst = tripi_grammar_validate_stops(
                    ext->grammar, active_stops, n_act, gerr, sizeof(gerr));
                if (sst != TRIPI_GRAMMAR_OK) {
                    gen_ext_destroy(ext);
                    if (tripi_head_select_engine_set_error) {
                        tripi_head_select_engine_set_error(
                            eng, gerr[0] ? gerr : "tripi-gen: stop strings preclude valid constrained output");
                    }
                    eng->last_error = TRIPI_OPS_ERR_INVAL;
                    return TRIPI_OPS_ERR_INVAL;
                }
            }
        }

        int32_t tok_v = tripi_tok_vocab_size ? tripi_tok_vocab_size(eng->tok) : eng->info.vocab;
        int32_t gvocab_sz = (eng->info.vocab > 0) ? eng->info.vocab : tok_v;
        GenGrammarVocabFillCtx fctx;
        memset(&fctx, 0, sizeof(fctx));
        fctx.tok       = eng->tok;
        fctx.tok_vocab = tok_v;
        fctx.bos_id    = tripi_tok_bos_id ? tripi_tok_bos_id(eng->tok) : -1;
        fctx.pad_id    = tripi_tok_pad_id ? tripi_tok_pad_id(eng->tok) : -1;
        fctx.mask_id   = tripi_tok_mask_id ? tripi_tok_mask_id(eng->tok) : -1;
        fctx.mode      = tripi_tok_mode ? tripi_tok_mode(eng->tok) : TRIPI_TOK_MODE_BPE;

        ext->gvocab = tripi_grammar_vocab_create_fn(
            gvocab_sz, (uint64_t)(uintptr_t)eng->tok, gen_grammar_vocab_fill_cb, &fctx);
        if (!ext->gvocab) {
            gen_ext_destroy(ext);
            eng->last_error = TRIPI_OPS_ERR_BACKEND;
            return TRIPI_OPS_ERR_BACKEND;
        }

        ext->gstate = tripi_grammar_state_create(ext->grammar);
        if (!ext->gstate) {
            gen_ext_destroy(ext);
            eng->last_error = TRIPI_OPS_ERR_BACKEND;
            return TRIPI_OPS_ERR_BACKEND;
        }
        ext->has_grammar = true;
    }

    return 0;
}

/* Advance request-local penalty window and strict grammar state ONLY on committed tokens. */
static int gen_ext_commit_token(GenExtState *ext, const TriPiTokenizer *tok, int32_t tid) {
    if (!ext) return 0;
    bool is_eos = tok ? tripi_tok_is_eos(tok, tid) : false;
    if (ext->has_ext_win && !is_eos && tripi_penalty_window_push) {
        if (tripi_penalty_window_push(&ext->pwin, tid) != 0) return -1;
    }
    if (ext->has_grammar && ext->gstate && ext->gvocab && tripi_grammar_state_advance_token) {
        TriPiGrammarStatus ast = tripi_grammar_state_advance_token(ext->gstate, ext->gvocab, tid);
        if (ast != TRIPI_GRAMMAR_OK) return -1;
        if (is_eos) ext->grammar_hit_eos = true;
    }
    return 0;
}

typedef struct {
    int                   pixel_utf8_state;
    TriPiGrammarAllowCtx *gallow;
} GenPixelGrammarAllowCtx;

static bool gen_pixel_and_grammar_allow_fn(int32_t c, void *user) {
    GenPixelGrammarAllowCtx *ctx = (GenPixelGrammarAllowCtx *)user;
    if (!gen_pixel_utf8_allow_fn(c, &ctx->pixel_utf8_state)) return false;
    return tripi_grammar_allow_token(c, ctx->gallow);
}

/* Check whether exact sparse top-k fast path is provably safe without a single-logit callback:
 * all active transforms are non-positive (no unseen outsider can rise above raw top-M floor),
 * no logprobs / strict grammar / typical_p / X2 advanced samplers, and bounded top_k or greedy. */
static bool gen_sparse_topk_nonpos_eligible(const TriPiGenParams *p,
                                            const TriPiReqOptions *opts,
                                            const GenExtState *ext) {
    if (!tripi_sampler_sparse_topk_exact || !p || !opts) return false;
    if (opts->logprobs || opts->top_logprobs > 0 || opts->logprob_sink != NULL) return false;
    if (ext && (ext->has_grammar || ext->has_adv_sampler)) return false;
    if (opts->constraint_kind != TRIPI_CONSTRAINT_NONE && opts->constraint_strict) return false;
    if (opts->typical_p > 0.0f && opts->typical_p < 1.0f) return false;
    if (opts->min_p > 0.0f) return false;
    if (opts->presence_penalty < 0.0f || opts->frequency_penalty < 0.0f) return false;
    if (p->repeat_penalty < 1.0f) return false;
    bool has_any_sparse = (opts->n_logit_biases > 0u ||
                           opts->presence_penalty > 0.0f ||
                           opts->frequency_penalty > 0.0f ||
                           (opts->penalty_window > 0 && p->repeat_penalty > 1.0001f));
    if (!has_any_sparse) return false;
    for (size_t i = 0u; i < opts->n_logit_biases; i++) {
        if (opts->logit_biases[i].bias > 0.0f) return false;
    }
    if (p->temperature > 1e-6f && (p->top_k <= 0 || p->top_k > 256)) return false;
    return true;
}

/* Pluggable E5 TriPiGrammarState hooks for X2 tripi_spec_verify_ex() tentative snapshots. */
static void *gen_spec_gram_clone(const void *state, void *user) {
    (void)user;
    if (!state || !tripi_grammar_state_clone) return NULL;
    return (void *)tripi_grammar_state_clone((const TriPiGrammarState *)state);
}

static bool gen_spec_gram_allow(const void *state, int32_t token_id, void *user) {
    const TriPiGrammarVocab *v = (const TriPiGrammarVocab *)user;
    if (!state || !v || !tripi_grammar_state_allow_single_token) return false;
    return tripi_grammar_state_allow_single_token((const TriPiGrammarState *)state, v, token_id);
}

static int gen_spec_gram_advance(void *state, int32_t token_id, void *user) {
    const TriPiGrammarVocab *v = (const TriPiGrammarVocab *)user;
    if (!state || !v || !tripi_grammar_state_advance_token) return -1;
    return (tripi_grammar_state_advance_token((TriPiGrammarState *)state, v, token_id) == TRIPI_GRAMMAR_OK)
         ? 0 : -1;
}

static void gen_spec_gram_destroy(void *state, void *user) {
    (void)user;
    if (state && tripi_grammar_state_destroy) {
        tripi_grammar_state_destroy((TriPiGrammarState *)state);
    }
}

static bool gen_spec_verify_ex_env_enabled(void) {
    const char *v = getenv("TRIPI_SPEC_VERIFY_EX");
    if (!v || !v[0]) return false;
    return (v[0] == '1' || v[0] == 't' || v[0] == 'T' || v[0] == 'y' || v[0] == 'Y');
}

static int gen_sample_logits_buf_checked(TriPiEngine *eng,
                                         float *logits_ptr,
                                         int vocab,
                                         const TriPiGenParams *p,
                                         const TriPiReqOptions *opts,
                                         GenExtState *ext_opt,
                                         uint64_t *rng,
                                         const int32_t *out,
                                         int n_out,
                                         bool is_pixel_257,
                                         int pixel_utf8_state,
                                         int32_t *out_tok,
                                         TriPiSampleResult *out_sres_opt) {
    if (out_tok) *out_tok = -1;
    if (out_sres_opt) memset(out_sres_opt, 0, sizeof(*out_sres_opt));
    if (!eng || !logits_ptr || vocab <= 0 || !p || !out_tok) return TRIPI_OPS_ERR_INVAL;

    TriPiSamplerAllowFn allow_fn = NULL;
    void *allow_user             = NULL;
    int ustate                   = pixel_utf8_state;
    GenPixelGrammarAllowCtx px_g_ctx;

    if (ext_opt && ext_opt->has_grammar && ext_opt->gstate && ext_opt->gvocab &&
        tripi_grammar_allow_ctx_prepare && tripi_grammar_allow_token) {
        double tm0 = tripi_eng_now_sec();
        TriPiGrammarStatus mst = tripi_grammar_allow_ctx_prepare(
            &ext_opt->gallow, ext_opt->gstate, ext_opt->gvocab);
        ext_opt->grammar_mask_ms += (tripi_eng_now_sec() - tm0) * 1e3;
        ext_opt->grammar_mask_calls++;
        if (mst != TRIPI_GRAMMAR_OK) {
            if (tripi_head_select_engine_set_error) {
                tripi_head_select_engine_set_error(eng, "tripi-gen: impossible grammar continuation (0 allowed tokens)");
            }
            eng->last_error = TRIPI_OPS_ERR_BACKEND;
            return TRIPI_OPS_ERR_BACKEND;
        }
        if (is_pixel_257) {
            px_g_ctx.pixel_utf8_state = pixel_utf8_state;
            px_g_ctx.gallow           = &ext_opt->gallow;
            allow_fn                  = gen_pixel_and_grammar_allow_fn;
            allow_user                = &px_g_ctx;
        } else {
            allow_fn   = tripi_grammar_allow_token;
            allow_user = &ext_opt->gallow;
        }
    } else if (is_pixel_257) {
        allow_fn   = gen_pixel_utf8_allow_fn;
        allow_user = &ustate;
    }

    if (ext_opt && ext_opt->has_adv_sampler && tripi_engine_sample_advanced) {
        TriPiSampleResult sres;
        int src = tripi_engine_sample_advanced(
            logits_ptr, vocab, p, opts, &ext_opt->adv_params,
            ext_opt->adv_params.mirostat_v2.enabled ? &ext_opt->mirostat_st : NULL,
            ext_opt->has_ext_win ? &ext_opt->pwin : NULL,
            out, n_out, rng, allow_fn, allow_user, &sres);
        if (src != 0 || sres.token_id < 0 || sres.token_id >= vocab) {
            eng->last_error = TRIPI_OPS_ERR_BACKEND;
            return TRIPI_OPS_ERR_BACKEND;
        }
        *out_tok = sres.token_id;
        if (out_sres_opt) *out_sres_opt = sres;
        return 0;
    }

    if (ext_opt && ext_opt->has_ext_win && tripi_engine_sample_ex_window) {
        TriPiSampleResult sres;
        int src = tripi_engine_sample_ex_window(
            logits_ptr, vocab, p, opts, &ext_opt->pwin, rng, allow_fn, allow_user, &sres);
        if (src != 0 || sres.token_id < 0 || sres.token_id >= vocab) {
            eng->last_error = TRIPI_OPS_ERR_BACKEND;
            return TRIPI_OPS_ERR_BACKEND;
        }
        *out_tok = sres.token_id;
        if (out_sres_opt) *out_sres_opt = sres;
        return 0;
    }

    if (gen_opts_use_sample_ex(opts) || allow_fn != NULL) {
        TriPiSampleResult sres;
        int src = tripi_engine_sample_ex(logits_ptr, vocab, p, opts, rng,
                                         out, n_out, allow_fn, allow_user, &sres);
        if (src != 0 || sres.token_id < 0 || sres.token_id >= vocab) {
            eng->last_error = TRIPI_OPS_ERR_BACKEND;
            return TRIPI_OPS_ERR_BACKEND;
        }
        *out_tok = sres.token_id;
        if (out_sres_opt) *out_sres_opt = sres;
        return 0;
    }

    /* NULL / empty sampling options: preserve 100% A4-identical legacy tripi_engine_sample() path */
    int32_t tok = tripi_engine_sample(logits_ptr, vocab, p, rng, out, n_out);
    if (tok < 0 || tok >= vocab) {
        eng->last_error = TRIPI_OPS_ERR_BACKEND;
        return TRIPI_OPS_ERR_BACKEND;
    }
    *out_tok = tok;
    return 0;
}

static int sample_from_h_ex(TriPiEngine *eng,
                            const float *h,
                            int32_t greedy_tok,
                            const TriPiGenParams *p,
                            const TriPiReqOptions *opts,
                            const TriPiHeadSelectDecision *dec,
                            GenExtState *ext_opt,
                            uint64_t *rng,
                            const int32_t *out,
                            int n_out,
                            int32_t *out_tok,
                            TriPiSampleResult *out_sres_opt) {
    if (out_tok) *out_tok = -1;
    if (out_sres_opt) memset(out_sres_opt, 0, sizeof(*out_sres_opt));
    if (!eng || !p || !dec || !out_tok) return TRIPI_OPS_ERR_INVAL;
    if (dec->route == TRIPI_HEAD_ROUTE_REJECT) {
        eng->last_error = TRIPI_OPS_ERR_UNSUPPORTED;
        return TRIPI_OPS_ERR_UNSUPPORTED;
    }
    if (dec->route == TRIPI_HEAD_ROUTE_ARGMAX) {
        if (greedy_tok < 0 || (eng->info.vocab > 0 && greedy_tok >= eng->info.vocab)) {
            eng->last_error = TRIPI_OPS_ERR_BACKEND;
            return TRIPI_OPS_ERR_BACKEND;
        }
        *out_tok = greedy_tok;
        return 0;
    }

    /* X2 exact sparse top-k fast path when provable non-positive dominance bound holds */
    if (dec->route == TRIPI_HEAD_ROUTE_FULL_LOGITS && h != NULL &&
        eng->info.family != TRIPI_FAMILY_GEMMA4 && eng->info.vocab > 0 &&
        gen_sparse_topk_nonpos_eligible(p, opts, ext_opt)) {
        int32_t eff_k = (p->temperature <= 1e-6f) ? 1 : p->top_k;
        int32_t probe_m = eff_k + (int32_t)opts->n_logit_biases + 32;
        if (probe_m < 64) probe_m = 64;
        if (probe_m > 256) probe_m = 256;
        if (probe_m > eng->info.vocab) probe_m = eng->info.vocab;
        int32_t sp_ids[256];
        float   sp_vals[256];
        TriPiHeadTopkReq tk_req;
        memset(&tk_req, 0, sizeof(tk_req));
        tk_req.top_k          = probe_m;
        tk_req.repeat_penalty = 1.0f; /* Raw unpenalized top-M */
        tk_req.out_ids        = sp_ids;
        tk_req.out_vals       = sp_vals;
        if (tripi_engine_head_batch_topk(eng, h, 1, &tk_req) == 0 && tk_req.n_out > 0) {
            TriPiSparseTopkInput spin;
            memset(&spin, 0, sizeof(spin));
            spin.raw_top_ids  = sp_ids;
            spin.raw_top_vals = sp_vals;
            spin.n_raw_top    = tk_req.n_out;
            spin.penalty_win  = (ext_opt && ext_opt->has_ext_win) ? &ext_opt->pwin : NULL;
            spin.recent_ids   = out;
            spin.n_recent     = n_out;
            TriPiSampleResult sp_res;
            TriPiSparseTopkStatus sp_st = tripi_sampler_sparse_topk_exact(
                eng->info.vocab, p, opts, &spin, rng, &sp_res, NULL);
            if (sp_st == TRIPI_SPARSE_TOPK_OK &&
                sp_res.token_id >= 0 && sp_res.token_id < eng->info.vocab) {
                *out_tok = sp_res.token_id;
                if (out_sres_opt) *out_sres_opt = sp_res;
                return 0;
            }
            /* On TRIPI_SPARSE_TOPK_FALLBACK_FULL, rng is untouched; fall through to full logits */
        }
    }

    if (!eng->logits_buf || eng->info.vocab <= 0) {
        eng->last_error = TRIPI_OPS_ERR_BACKEND;
        return TRIPI_OPS_ERR_BACKEND;
    }
    int lrc = tripi_engine_logits(eng, h, eng->logits_buf);
    if (lrc != 0) {
        eng->last_error = lrc;
        return lrc;
    }
    return gen_sample_logits_buf_checked(eng, eng->logits_buf, eng->info.vocab,
                                         p, opts, ext_opt, rng, out, n_out, false, 0,
                                         out_tok, out_sres_opt);
}

typedef struct {
    EmitCtx              *ec;
    const TriPiTokenizer *tok;
    int32_t              *out;
    int                   n_out;
    int                   max_out;
    bool                  stopped;
} FlungEmitBridge;

static int flung_on_token_bridge(int32_t token_id, int32_t block_idx, void *user) {
    (void)block_idx;
    FlungEmitBridge *b = (FlungEmitBridge *)user;
    if (!b || b->stopped || b->n_out >= b->max_out) return 1;
    b->out[b->n_out++] = token_id;
    if (emit_token(b->ec, b->tok, token_id)) {
        b->stopped = true;
        return 1;
    }
    return 0;
}

static int init_local_stop_matcher(EmitCtx *ec, const TriPiGenParams *gp,
                                   const TriPiReqOptions *opts) {
    if (!ec || !gp) return -1;
    const char *const *base_stops = gp->stop_strings;
    int base_n = (base_stops && gp->n_stop_strings > 0) ? gp->n_stop_strings : 0;
    size_t extra_n = (opts && opts->stop_strings) ? opts->n_stop_strings : 0u;
    if (extra_n == 0u) {
        return tripi_stop_match_init(&ec->local_stop_matcher, base_stops, base_n);
    }
    size_t max_n = (size_t)base_n + extra_n;
    const char **merged = (const char **)calloc(max_n, sizeof(const char *));
    if (!merged) return -1;
    int n = 0;
    for (int i = 0; i < base_n; i++) {
        if (!base_stops[i]) continue;
        bool dup = false;
        for (int j = 0; j < n; j++) {
            if (strcmp(merged[j], base_stops[i]) == 0) { dup = true; break; }
        }
        if (!dup) merged[n++] = base_stops[i];
    }
    for (size_t i = 0; i < extra_n; i++) {
        if (!opts->stop_strings[i]) continue;
        bool dup = false;
        for (int j = 0; j < n; j++) {
            if (strcmp(merged[j], opts->stop_strings[i]) == 0) { dup = true; break; }
        }
        if (!dup) merged[n++] = opts->stop_strings[i];
    }
    if (tripi_stop_match_init(&ec->local_stop_matcher, merged, n) != 0) {
        free(merged);
        return -1;
    }
    ec->merged_stops = merged;
    return 0;
}

static void free_local_stop_matcher(EmitCtx *ec) {
    if (!ec) return;
    if (ec->owns_stop_matcher) {
        tripi_stop_match_free(ec->stop_matcher);
        ec->owns_stop_matcher = false;
    }
    free(ec->merged_stops);
    ec->merged_stops = NULL;
}

static int generate_flung_request(
    TriPiEngine *eng,
    const int32_t *prompt_ids,
    int n_prompt,
    const TriPiGenParams *gp,
    const TriPiReqOptions *opts,
    TriPiTokenCallback cb,
    void *cb_user,
    int32_t **out_ids_opt,
    int *out_n_ids_opt,
    TriPiGenStats *out_stats
) {
    if (!eng || !eng->flung) return -1;
    int need_cap = gp->max_new + 32;
    if (need_cap > eng->gen_out_cap) {
        int32_t *nb = (int32_t *)realloc(eng->gen_out_buf, (size_t)need_cap * sizeof(int32_t));
        if (!nb) return -1;
        eng->gen_out_buf = nb;
        eng->gen_out_cap = need_cap;
    }

    EmitCtx ec;
    memset(&ec, 0, sizeof(ec));
    tripi_sdec_init(&ec.local_sdec, eng->tok, true);
    ec.sdec = &ec.local_sdec;
    if (init_local_stop_matcher(&ec, gp, opts) != 0) {
        return -1;
    }
    ec.stop_matcher = &ec.local_stop_matcher;
    ec.owns_stop_matcher = true;
    ec.cb      = cb;
    ec.cb_user = cb_user;
    ec.params  = gp;
    ec.opts    = opts;

    FlungEmitBridge br;
    memset(&br, 0, sizeof(br));
    br.ec      = &ec;
    br.tok     = eng->tok;
    br.out     = eng->gen_out_buf;
    br.max_out = gp->max_new;

    TriPiFlungGenParams fp;
    tripi_flung_gen_params_default(&fp);
    fp.max_new_tokens = gp->max_new;
    if (gp->flung_steps >= 2)       fp.steps       = gp->flung_steps;
    if (gp->flung_stable_stop >= 0) fp.stable_stop = gp->flung_stable_stop;
    if (gp->temperature > 1e-6f)    fp.temperature = gp->temperature;
    if (gp->top_p > 0.0f && gp->top_p <= 1.0f) fp.top_p = gp->top_p;
    if (gp->seed != 0 && gp->seed != 42ULL) fp.seed = (int64_t)gp->seed;
    fp.stop_id = tripi_tok_eot_id(eng->tok);
    if (fp.stop_id < 0) fp.stop_id = tripi_tok_eos_id(eng->tok);

    TriPiFlungStats fst;
    memset(&fst, 0, sizeof(fst));
    int rc = tripi_flung_generate(eng->flung, prompt_ids, n_prompt, &fp,
                                  flung_on_token_bridge, NULL, &br,
                                  NULL, 0, NULL, &fst);
    if (ec.stop_err && rc == 0) rc = -1;
    free_local_stop_matcher(&ec);

    char tail_buf[64];
    size_t fl = tripi_sdec_finish(ec.sdec, tail_buf, sizeof(tail_buf));
    if (fl > 0 && cb && !ec.cancelled && rc == 0) cb(-1, tail_buf, fl, cb_user);
    if (fl > 0 && !ec.stopped_by_str && !ec.cancelled && !ec.stop_err && rc == 0) {
        (void)gen_flush_pending_lp(&ec);
    }
    gen_free_pending_lp(&ec);

    if (out_ids_opt) {
        int32_t *copy = (int32_t *)malloc((size_t)(br.n_out > 0 ? br.n_out : 1) * sizeof(int32_t));
        if (copy && br.n_out > 0) memcpy(copy, br.out, (size_t)br.n_out * sizeof(int32_t));
        *out_ids_opt = copy;
    }
    if (out_n_ids_opt) *out_n_ids_opt = br.n_out;
    if (out_stats) {
        TriPiGenStats st;
        memset(&st, 0, sizeof(st));
        st.prompt_tokens      = n_prompt;
        st.generated_tokens   = br.n_out;
        st.prefill_s          = fst.prefill_s;
        st.decode_s           = (fst.total_s > fst.prefill_s) ? (fst.total_s - fst.prefill_s) : fst.decode_s;
        st.pp_tps             = fst.prefill_tps;
        st.decode_tps         = fst.decode_tps;
        st.ttft_ms            = fst.ttft_ms;
        st.passes             = fst.n_forwards;
        st.toks_per_pass      = (fst.n_forwards > 0) ? ((double)br.n_out / (double)fst.n_forwards) : 0.0;
        st.npu_jobs_completed = fst.npu_jobs;
        st.npu_jobs_submitted = fst.npu_jobs;
        st.npu_exec_s         = fst.npu_exec_s;
        if (rc != 0) snprintf(st.finish_reason, sizeof(st.finish_reason), "error");
        else if (ec.cancelled) snprintf(st.finish_reason, sizeof(st.finish_reason), "cancelled");
        else if (fst.stopped_by_eot || ec.stopped_by_str || br.stopped) snprintf(st.finish_reason, sizeof(st.finish_reason), "stop");
        else snprintf(st.finish_reason, sizeof(st.finish_reason), "length");
        *out_stats = st;
    }
    return rc;
}

typedef struct {
    EmitCtx              *ec;
    const TriPiTokenizer *tok;
    int32_t              *out;
    int                   n_out;
    int                   max_out;
    bool                  stopped;
} PixelEmitBridge;

static int pixel_on_byte_bridge_ex(uint8_t byte_val, const TriPiSampleResult *sres_opt, void *user) {
    PixelEmitBridge *br = (PixelEmitBridge *)user;
    if (!br || br->stopped || br->n_out >= br->max_out) return 1;
    int32_t tok_id = (int32_t)byte_val;
    br->out[br->n_out++] = tok_id;
    if (emit_token_ex(br->ec, br->tok, tok_id, sres_opt)) {
        br->stopped = true;
        return 1;
    }
    return 0;
}

static int pixel_on_byte_bridge(uint8_t byte_val, void *user) {
    return pixel_on_byte_bridge_ex(byte_val, NULL, user);
}

static int generate_pixellm_request(
    TriPiEngine *eng,
    const int32_t *prompt_ids,
    int n_prompt,
    const TriPiGenParams *gp,
    const TriPiReqOptions *opts,
    const TriPiFamilyPhaseCaps *head_caps,
    const TriPiHeadSelectDecision *pf_dec,
    const TriPiHeadSelectDecision *dec_dec,
    uint64_t *io_rng_state,
    TriPiTokenCallback cb,
    void *cb_user,
    int32_t **out_ids_opt,
    int *out_n_ids_opt,
    TriPiGenStats *out_stats
) {
    if (out_ids_opt) *out_ids_opt = NULL;
    if (out_n_ids_opt) *out_n_ids_opt = 0;
    if (!eng || !eng->pixel_model || !eng->pixel_state) return -1;
    if (n_prompt < 0 || n_prompt >= eng->info.tmax) return -2;

    int need_cap = gp->max_new + 32;
    if (need_cap > eng->gen_out_cap) {
        int32_t *nb = (int32_t *)realloc(eng->gen_out_buf, (size_t)need_cap * sizeof(int32_t));
        if (!nb) return -1;
        eng->gen_out_buf = nb;
        eng->gen_out_cap = need_cap;
    }

    uint8_t prompt_bytes[TRIPI_PIXEL_DEFAULT_MAX_BYTES];
    uint8_t *pbuf = prompt_bytes;
    uint8_t *pheap = NULL;
    if (n_prompt > (int)sizeof(prompt_bytes)) {
        pheap = (uint8_t *)malloc((size_t)n_prompt);
        if (!pheap) return -1;
        pbuf = pheap;
    }
    for (int i = 0; i < n_prompt; i++) {
        int32_t id = prompt_ids[i];
        if (id < 0 || id > 255) {
            free(pheap);
            return -1;
        }
        pbuf[i] = (uint8_t)id;
    }

    EmitCtx ec;
    memset(&ec, 0, sizeof(ec));
    tripi_sdec_init(&ec.local_sdec, eng->tok, true);
    ec.sdec = &ec.local_sdec;
    if (init_local_stop_matcher(&ec, gp, opts) != 0) {
        free(pheap);
        return -1;
    }
    ec.stop_matcher = &ec.local_stop_matcher;
    ec.owns_stop_matcher = true;
    ec.cb      = cb;
    ec.cb_user = cb_user;
    ec.params  = gp;
    ec.opts    = opts;

    PixelEmitBridge br;
    memset(&br, 0, sizeof(br));
    br.ec      = &ec;
    br.tok     = eng->tok;
    br.out     = eng->gen_out_buf;
    br.max_out = gp->max_new;

    /* Capability-first speculation gate on PixelLM byte-level PLD */
    bool pld_req = (gp->pld_policy == TRIPI_POLICY_ON) ||
                   (gp->pld_policy == TRIPI_POLICY_OFF && gp->use_pld) ||
                   (gp->pld_policy == TRIPI_POLICY_AUTO);
    bool pld_forced = (gp->pld_policy == TRIPI_POLICY_ON) ||
                      (gp->pld_policy == TRIPI_POLICY_OFF && gp->use_pld);
    bool allow_pld = pld_req && !(opts && (opts->spec_disable_all == TRIPI_OPT_TRI_ON ||
                                           opts->spec_prefill_mode == TRIPI_SPEC_PREFILL_OFF));
    bool pld_bypassed = false;
    if (pld_req && tripi_spec_gate_caps && head_caps && pf_dec) {
        TriPiSpecGateInput sgin;
        memset(&sgin, 0, sizeof(sgin));
        sgin.requested_routes = TRIPI_SPEC_ROUTE_PLD;
        sgin.forced_on_routes = pld_forced ? TRIPI_SPEC_ROUTE_PLD : 0u;
        sgin.max_new          = gp->max_new;
        sgin.gp               = gp;
        sgin.opts             = opts;
        sgin.head_dec         = pf_dec;
        TriPiSpecGateDecision sgdec;
        double tg0 = tripi_eng_now_sec();
        (void)tripi_spec_gate_caps(head_caps, &sgin, &sgdec, NULL);
        double tg_us = (tripi_eng_now_sec() - tg0) * 1e6;
        if (tripi_head_select_engine_record_gate) {
            tripi_head_select_engine_record_gate(eng, &sgin, &sgdec, tg_us);
        }
        allow_pld = ((sgdec.allowed_routes & TRIPI_SPEC_ROUTE_PLD) != 0u);
        pld_bypassed = ((sgdec.bypassed_routes & TRIPI_SPEC_ROUTE_PLD) != 0u);
    }

    bool use_257_logits = (pf_dec && pf_dec->route == TRIPI_HEAD_ROUTE_FULL_LOGITS && pf_dec->use_native_257) ||
                          (dec_dec && dec_dec->route == TRIPI_HEAD_ROUTE_FULL_LOGITS && dec_dec->use_native_257);

    TriPiPixelStats pst;
    memset(&pst, 0, sizeof(pst));
    int rc = 0;

    GenExtState px_ext;
    memset(&px_ext, 0, sizeof(px_ext));
    if (use_257_logits) {
        rc = gen_ext_init(&px_ext, eng, opts, ec.stop_matcher);
    }

    if (rc == 0 && !use_257_logits) {
        TriPiPixelGenParams pp;
        tripi_pixel_gen_params_default(&pp);
        pp.max_new_bytes = gp->max_new;
        pp.temperature   = gp->temperature;
        pp.top_k         = (gp->temperature <= 1e-6f) ? 0 : gp->top_k;
        if (gp->top_p > 0.0f && gp->top_p <= 1.0f) pp.top_p = gp->top_p;
        pp.seed          = (io_rng_state && *io_rng_state != 0ULL) ? *io_rng_state : gp->seed;
        if (!allow_pld) {
            pp.use_pld = 0;
        } else if (gp->pld_policy == TRIPI_POLICY_ON || (gp->pld_policy == TRIPI_POLICY_OFF && gp->use_pld)) {
            pp.use_pld = 1;
        } else if (gp->pld_policy == TRIPI_POLICY_OFF) {
            pp.use_pld = 0;
        }

        int gen_n = tripi_pixel_generate(eng->pixel_model, eng->pixel_state,
                                         pbuf, (size_t)n_prompt, &pp,
                                         NULL, 0, pixel_on_byte_bridge, &br, &pst);
        rc = (gen_n < 0) ? -1 : 0;
    } else if (rc == 0) {
        /* Native 257-way logits path with exact RFC-3629 UTF-8 FSM + E5 grammar + EOS=256 */
        double t0 = tripi_eng_now_sec();
        pst.prompt_bytes = n_prompt;
        if (tripi_pixel_prefill(eng->pixel_model, eng->pixel_state, pbuf, (size_t)n_prompt) != 0) {
            rc = TRIPI_OPS_ERR_BACKEND;
            eng->last_error = rc;
        }
        double t1 = tripi_eng_now_sec();
        pst.prefill_s = t1 - t0;

        uint64_t rng = (io_rng_state && *io_rng_state != 0ULL)
                     ? *io_rng_state
                     : (gp->seed ? gp->seed : 42ULL);
        float local_logits[TRIPI_PIXEL_VOCAB_SIZE];
        float *lbuf = (eng->logits_buf && eng->info.vocab == TRIPI_PIXEL_VOCAB_SIZE)
                    ? eng->logits_buf : local_logits;
        double t_first = 0.0;
        double t_dec0 = t1;
        uint64_t plain_steps = 0;

        while (rc == 0 && br.n_out < gp->max_new && !br.stopped) {
            int cur_len = n_prompt + br.n_out;
            int ustate = 0;
            if (tripi_pixel_state_query_257) {
                (void)tripi_pixel_state_query_257(eng->pixel_state, &cur_len, &ustate);
            }
            if (cur_len >= eng->info.tmax) {
                pst.hit_context_limit = 1;
                break;
            }
            int lrc = tripi_engine_logits(eng, NULL, lbuf);
            if (lrc != 0) {
                rc = lrc;
                eng->last_error = lrc;
                break;
            }
            if (tripi_pixel_state_query_257) {
                (void)tripi_pixel_state_query_257(eng->pixel_state, NULL, &ustate);
            }
            int32_t cid = -1;
            TriPiSampleResult px_sres;
            int src = gen_sample_logits_buf_checked(eng, lbuf, TRIPI_PIXEL_VOCAB_SIZE,
                                                    gp, opts, &px_ext, &rng, br.out, br.n_out,
                                                    true, ustate, &cid, &px_sres);
            if (src != 0) {
                rc = src;
                break;
            }
            if (br.n_out == 0) t_first = tripi_eng_now_sec();
            pst.global_passes++;
            plain_steps++;

            if (cid == TRIPI_PIXEL_EOS_ID) {
                (void)gen_ext_commit_token(&px_ext, eng->tok, cid);
                pst.stopped_by_eos = 1;
                break;
            }
            if (cid < 0 || cid > 255) {
                rc = TRIPI_OPS_ERR_BACKEND;
                eng->last_error = rc;
                break;
            }
            if (!tripi_pixel_advance_byte_257 ||
                tripi_pixel_advance_byte_257(eng->pixel_model, eng->pixel_state, (uint8_t)cid, NULL, NULL) != 0) {
                rc = TRIPI_OPS_ERR_BACKEND;
                eng->last_error = rc;
                break;
            }
            int brc = pixel_on_byte_bridge_ex((uint8_t)cid, &px_sres, &br);
            if (!ec.stopped_by_str && !ec.stop_err) {
                if (gen_ext_commit_token(&px_ext, eng->tok, cid) != 0) {
                    rc = TRIPI_OPS_ERR_BACKEND;
                    eng->last_error = rc;
                    break;
                }
            }
            if (brc != 0) {
                break;
            }
        }
        double t2 = tripi_eng_now_sec();
        pst.generated_bytes = br.n_out;
        pst.decode_s = t2 - t_dec0;
        pst.ttft_ms = ((t_first > 0.0 ? t_first : t2) - t0) * 1e3;
        if (io_rng_state) *io_rng_state = rng;
        if (pld_bypassed && plain_steps > 0 && tripi_head_select_engine_record_fallback_cost) {
            tripi_head_select_engine_record_fallback_cost(eng, plain_steps, pst.decode_s * 1e3);
        }
    }

    bool px_grammar_incomplete = false;
    if (rc == 0 && px_ext.has_grammar && px_ext.gstate && !ec.cancelled) {
        if (!pst.stopped_by_eos && !px_ext.grammar_hit_eos) {
            if (!ec.stopped_by_str ||
                (tripi_grammar_can_accept_eos && !tripi_grammar_can_accept_eos(px_ext.gstate))) {
                if (tripi_grammar_state_finish(px_ext.gstate, false) == TRIPI_GRAMMAR_INCOMPLETE) {
                    px_grammar_incomplete = true;
                }
            }
        }
    }
    gen_ext_destroy(&px_ext);

    free(pheap);
    if (ec.stop_err && rc == 0) rc = -1;

    free_local_stop_matcher(&ec);

    char tail_buf[64];
    size_t fl = tripi_sdec_finish(ec.sdec, tail_buf, sizeof(tail_buf));
    if (fl > 0 && cb && !ec.cancelled && rc == 0) cb(-1, tail_buf, fl, cb_user);
    if (fl > 0 && !ec.stopped_by_str && !ec.cancelled && !ec.stop_err && rc == 0) {
        (void)gen_flush_pending_lp(&ec);
    }
    gen_free_pending_lp(&ec);

    if (out_ids_opt && rc == 0) {
        int32_t *copy = (int32_t *)malloc((size_t)(br.n_out > 0 ? br.n_out : 1) * sizeof(int32_t));
        if (copy && br.n_out > 0) memcpy(copy, br.out, (size_t)br.n_out * sizeof(int32_t));
        *out_ids_opt = copy;
    }
    if (out_n_ids_opt) *out_n_ids_opt = br.n_out;
    if (out_stats) {
        TriPiGenStats st;
        memset(&st, 0, sizeof(st));
        st.prompt_tokens      = pst.prompt_bytes;
        st.generated_tokens   = br.n_out;
        st.prefill_s          = pst.prefill_s;
        st.decode_s           = pst.decode_s;
        st.pp_tps             = (pst.prefill_s > 0.0) ? ((double)pst.prompt_bytes / pst.prefill_s) : 0.0;
        st.decode_tps         = (pst.decode_s > 0.0) ? ((double)br.n_out / pst.decode_s) : 0.0;
        st.ttft_ms            = pst.ttft_ms;
        st.passes             = pst.global_passes;
        st.drafted            = pst.pld_drafted;
        st.accepted           = pst.pld_accepted;
        st.pld_l1_accepted    = pst.pld_accepted;
        st.toks_per_pass      = (pst.global_passes > 0) ? ((double)br.n_out / (double)pst.global_passes) : 0.0;
        if (rc != 0) snprintf(st.finish_reason, sizeof(st.finish_reason), "error");
        else if (ec.cancelled) snprintf(st.finish_reason, sizeof(st.finish_reason), "cancelled");
        else if (px_grammar_incomplete) snprintf(st.finish_reason, sizeof(st.finish_reason), "%s", TRIPI_FINISH_GRAMMAR_INCOMPLETE);
        else if (pst.stopped_by_eos || ec.stopped_by_str || br.stopped) snprintf(st.finish_reason, sizeof(st.finish_reason), "stop");
        else snprintf(st.finish_reason, sizeof(st.finish_reason), "length");
        *out_stats = st;
    }
    return rc;
}

static int generate_embeds_handoff_impl(
    TriPiEngine *eng,
    const int32_t *prompt_ids,
    const float *prompt_embeds_opt,
    int n_prompt,
    int resume_pos,
    bool g4_from_kv,
    const TriPiGenParams *params,
    const TriPiReqOptions *opts,
    TriPiTokenCallback cb,
    void *cb_user,
    TriPiYieldCheck yield_fn,
    void *yield_user,
    uint64_t *io_rng_state,
    TriPiGenEmitHandoff *handoff_opt,
    int32_t **out_ids_opt,
    int *out_n_ids_opt,
    TriPiGenStats *out_stats
) {
    if (out_ids_opt) *out_ids_opt = NULL;
    if (out_n_ids_opt) *out_n_ids_opt = 0;
    if (!eng) return -1;
    if (tripi_head_select_engine_set_error) {
        tripi_head_select_engine_set_error(eng, NULL);
    }
    if (eng->info.family == TRIPI_FAMILY_PIXELLM) {
        if (n_prompt < 0 || (n_prompt > 0 && !prompt_ids)) return -1;
    } else {
        if (!prompt_ids || n_prompt <= 0) return -1;
    }
    if (opts && tripi_req_opts_validate(opts, eng->info.vocab, NULL, 0) != 0) {
        eng->last_error = -1;
        return -1;
    }
    TriPiGenParams gp;
    if (params) gp = *params; else tripi_gen_params_default(&gp);
    if (!tripi_policy_valid(gp.mtp_policy) ||
        !tripi_policy_valid(gp.pld_policy) ||
        !tripi_policy_valid(gp.eagle3_policy) ||
        !tripi_policy_valid(gp.drafter_policy)) {
        eng->last_error = -1;
        return -1;
    }
    if (opts && opts->spec_max_draft_k > 0) {
        int lim = opts->spec_max_draft_k;
        if (gp.drafter_k <= 0 || gp.drafter_k > lim) gp.drafter_k = lim;
        if (gp.mtp_k <= 0 || gp.mtp_k > lim)         gp.mtp_k     = lim;
        if (gp.pld_k <= 0 || gp.pld_k > lim)         gp.pld_k     = lim;
        if (gp.eagle3_k <= 0 || gp.eagle3_k > lim)   gp.eagle3_k  = lim;
    }
    if (gp.max_new <= 0) gp.max_new = 1;
    if (gp.max_new > INT_MAX - 64) {
        eng->last_error = -1;
        return -1;
    }
    /* T2B-1 hybrid-state continuation: a restored Cascade/Qwen4 hybrid page owns
     * positions [0, resume_pos), so prefill must run ONLY the continuation tokens at
     * pos0 = resume_pos and must never reset the restored state. Speculation stays off
     * for these turns so token parity with the restored state holds. */
    const bool hybrid_resume = (!g4_from_kv && resume_pos > 0 && resume_pos < n_prompt &&
                                ((prompt_embeds_opt == NULL &&
                                  (eng->info.family == TRIPI_FAMILY_NEMOTRON_H ||
                                   tripi_info_supports_q4_mhsp(&eng->info))) ||
                                 (prompt_embeds_opt != NULL &&
                                  eng->info.family == TRIPI_FAMILY_MOE &&
                                  tripi_info_supports_q4_mhsp(&eng->info))));
    int start_pos = 0;
    if (g4_from_kv) {
        const bool g4_ok = (eng->info.family == TRIPI_FAMILY_GEMMA4 && eng->gemma4_runner != NULL);
        const bool muse_ok = tripi_engine_info_is_muse_mkkv(&eng->info) && eng->v4_moe != NULL;
        if (!g4_ok && !muse_ok) return -1;
        if (resume_pos <= 0 || resume_pos >= eng->info.tmax || n_prompt >= eng->info.tmax - resume_pos) return -2;
        start_pos = resume_pos + n_prompt;
    } else {
        if (n_prompt >= eng->info.tmax) return -2;
        start_pos = n_prompt;
    }
    int rem_ctx = eng->info.tmax - start_pos;
    if (rem_ctx <= 0) return -2;
    if (g4_from_kv && handoff_opt && handoff_opt->mkkv_attn_sculpt &&
        handoff_opt->mkkv_attn_sculpt->enabled &&
        handoff_opt->mkkv_attn_sculpt->decode_pos_shift > 0) {
        int32_t shift = handoff_opt->mkkv_attn_sculpt->decode_pos_shift;
        int32_t cap = eng->info.tmax;
        if (eng->info.global_kv_ring > 0 && eng->info.global_kv_ring < cap) cap = eng->info.global_kv_ring;
        if (eng->info.global_kv_window > 0 && eng->info.global_kv_window < cap) cap = eng->info.global_kv_window;
        if (tripi_engine_gemma4_tmax_rope) {
            int32_t tr = tripi_engine_gemma4_tmax_rope(eng);
            if (tr > 64 && tr - 64 < cap) cap = tr - 64;
        }
        int64_t rem_shift = (int64_t)cap - (int64_t)start_pos - (int64_t)shift - 16;
        if (rem_shift <= 0) return -2;
        if (rem_shift < (int64_t)rem_ctx) rem_ctx = (int)rem_shift;
    }
    if (gp.max_new > rem_ctx) gp.max_new = rem_ctx;

    /* E3: Single pre-candidate-discard head routing decision BEFORE inference or specialized dispatch */
    bool has_lit_hints = (handoff_opt && handoff_opt->literal_hint_ids && handoff_opt->literal_hint_len > 0);
    TriPiFamilyPhaseCaps head_caps;
    gen_query_head_caps(eng, g4_from_kv, prompt_embeds_opt != NULL, has_lit_hints, &head_caps);
    TriPiHeadPhase pf_phase = (g4_from_kv || resume_pos > 0) ? TRIPI_HEAD_PHASE_RESUME : TRIPI_HEAD_PHASE_PREFILL;
    TriPiHeadSelectDecision pf_dec, dec_dec;
    gen_decide_head(&head_caps, eng, pf_phase, &gp, opts, true, &pf_dec);
    gen_decide_head(&head_caps, eng, TRIPI_HEAD_PHASE_STEP, &gp, opts, true, &dec_dec);

    if (pf_dec.route == TRIPI_HEAD_ROUTE_REJECT || dec_dec.route == TRIPI_HEAD_ROUTE_REJECT) {
        const TriPiHeadSelectDecision *rej = (pf_dec.route == TRIPI_HEAD_ROUTE_REJECT) ? &pf_dec : &dec_dec;
        eng->last_error = TRIPI_OPS_ERR_UNSUPPORTED;
        if (tripi_head_select_engine_set_error) {
            tripi_head_select_engine_set_error(eng, rej->error_msg);
        }
        fprintf(stderr, "%s\n", rej->error_msg[0] ? rej->error_msg : "tripi-gen: unsupported head/parameter combination");
        if (out_stats) {
            TriPiGenStats est;
            memset(&est, 0, sizeof(est));
            est.prompt_tokens = n_prompt;
            snprintf(est.finish_reason, sizeof(est.finish_reason), "error");
            *out_stats = est;
        }
        return TRIPI_OPS_ERR_UNSUPPORTED;
    }

    if (eng->info.family == TRIPI_FAMILY_FLUNG) {
        return generate_flung_request(eng, prompt_ids, n_prompt, &gp, opts, cb, cb_user,
                                      out_ids_opt, out_n_ids_opt, out_stats);
    }
    if (eng->info.family == TRIPI_FAMILY_PIXELLM) {
        return generate_pixellm_request(eng, prompt_ids, n_prompt, &gp, opts,
                                        &head_caps, &pf_dec, &dec_dec, io_rng_state,
                                        cb, cb_user, out_ids_opt, out_n_ids_opt, out_stats);
    }

    int need_cap = gp.max_new + 32;
    if (need_cap > eng->gen_out_cap) {
        int32_t *nb = (int32_t *)realloc(eng->gen_out_buf, (size_t)need_cap * sizeof(int32_t));
        if (!nb) return -1;
        eng->gen_out_buf = nb;
        eng->gen_out_cap = need_cap;
    }
    if (need_cap > eng->gen_itl_cap) {
        double *nb = (double *)realloc(eng->gen_itl_buf, (size_t)need_cap * sizeof(double));
        if (!nb) return -1;
        eng->gen_itl_buf = nb;
        eng->gen_itl_cap = need_cap;
    }
    if (need_cap > eng->gen_pass_cap) {
        double *nm = (double *)realloc(eng->gen_pass_ms_buf, (size_t)need_cap * sizeof(double));
        double *nt = (double *)realloc(eng->gen_pass_toks_buf, (size_t)need_cap * sizeof(double));
        if (!nm || !nt) {
            if (nm) eng->gen_pass_ms_buf = nm;
            if (nt) eng->gen_pass_toks_buf = nt;
            return -1;
        }
        eng->gen_pass_ms_buf   = nm;
        eng->gen_pass_toks_buf = nt;
        eng->gen_pass_cap      = need_cap;
    }
    int32_t *out = eng->gen_out_buf;
    int n_out = 0;

    TriPiGenStats st;
    memset(&st, 0, sizeof(st));
    st.prompt_tokens = n_prompt;
    snprintf(st.finish_reason, sizeof(st.finish_reason), "length");

    EmitCtx ec;
    memset(&ec, 0, sizeof(ec));
    if (handoff_opt && handoff_opt->sdec) {
        ec.sdec = handoff_opt->sdec;
    } else {
        tripi_sdec_init(&ec.local_sdec, eng->tok, true);
        ec.sdec = &ec.local_sdec;
    }
    if (handoff_opt && handoff_opt->stop_matcher) {
        ec.stop_matcher = handoff_opt->stop_matcher;
        ec.owns_stop_matcher = false;
    } else {
        if (init_local_stop_matcher(&ec, &gp, opts) != 0) {
            snprintf(st.finish_reason, sizeof(st.finish_reason), "error");
            if (out_stats) *out_stats = st;
            return -1;
        }
        ec.stop_matcher = &ec.local_stop_matcher;
        ec.owns_stop_matcher = true;
    }
    ec.cb      = cb;
    ec.cb_user = cb_user;
    ec.params  = &gp;
    ec.opts    = opts;
    ec.itl_cap   = need_cap;
    ec.itl_ms    = eng->gen_itl_buf;
    ec.pass_cap  = need_cap;
    ec.pass_ms   = eng->gen_pass_ms_buf;
    ec.pass_toks = eng->gen_pass_toks_buf;

    /* Initialize optional E5 strict grammar + X2 advanced sampler / penalty window
     * (strictly zero allocations & zero overhead when disabled!) */
    GenExtState ext;
    int ext_rc = gen_ext_init(&ext, eng, opts, ec.stop_matcher);
    if (ext_rc != 0) {
        free_local_stop_matcher(&ec);
        snprintf(st.finish_reason, sizeof(st.finish_reason), "error");
        if (out_stats) *out_stats = st;
        return ext_rc;
    }

    eng->run_npu_fallbacks       = 0;
    eng->run_gpu_head_dispatches = 0;
    eng->run_npu_exposed_wait_s  = 0.0;
    TriPiNpuMoeStats npu_st0;
    memset(&npu_st0, 0, sizeof(npu_st0));
    if (eng->npu_runner) tripi_npu_moe_stats(eng->npu_runner, &npu_st0);
    TriPiDense27BStats d27_st0;
    memset(&d27_st0, 0, sizeof(d27_st0));
    if (eng->dense27b_runner) tripi_dense27b_stats(eng->dense27b_runner, &d27_st0);
    TriPiGemma4Stats g4_st0;
    memset(&g4_st0, 0, sizeof(g4_st0));
    if (eng->gemma4_runner) tripi_gemma4_stats(eng->gemma4_runner, &g4_st0);

    uint64_t rng = (io_rng_state && *io_rng_state != 0ULL)
                 ? *io_rng_state
                 : (gp.seed ? gp.seed : 42ULL);
    bool greedy = (pf_dec.route == TRIPI_HEAD_ROUTE_ARGMAX && dec_dec.route == TRIPI_HEAD_ROUTE_ARGMAX);
    bool det_penalized = (gp.temperature <= 1e-6f && gp.repeat_penalty > 1.0001f);
    bool mtp_auto_want = (gp.mtp_policy == TRIPI_POLICY_AUTO && eng->info.has_mtp &&
                          eng->mtp_gguf == NULL && !eng->info.has_stream &&
                          (eng->info.family == TRIPI_FAMILY_QWEN4 ||
                           eng->info.family == TRIPI_FAMILY_MOE));
    bool mtp_raw_req   = (gp.mtp_policy == TRIPI_POLICY_ON) ||
                         (gp.mtp_policy == TRIPI_POLICY_OFF && gp.use_mtp) ||
                         mtp_auto_want;
    bool want_pld    = (gp.pld_policy == TRIPI_POLICY_ON)    || (gp.pld_policy == TRIPI_POLICY_OFF && gp.use_pld);
    bool want_eagle3 = (gp.eagle3_policy == TRIPI_POLICY_ON) || (gp.eagle3_policy == TRIPI_POLICY_OFF && gp.use_eagle3);
    bool want_draft  = (gp.drafter_policy == TRIPI_POLICY_ON)|| (gp.drafter_policy == TRIPI_POLICY_OFF && gp.use_drafter);
    /* Opt-in via TRIPI_G4_PEN_SPEC=1: on Q4_K/Q6_K full-vocab CPU scans, M=1 fused NEON top-k
     * (8.6 tok/s, lower TTFT) currently beats M=4 sequential penalized verify (5.7-7.6 tok/s)
     * until a fused multi-row penalized head kernel lands. */
    const char *g4_pen_env = getenv("TRIPI_G4_PEN_SPEC");
    bool g4_pen_env_on = (g4_pen_env && g4_pen_env[0] && atoi(g4_pen_env) > 0);
    TriPiRequestConfig req_cfg;
    {
        int sg_ov = -1;
        if (opts && opts->spec_gate_override == TRIPI_OPT_TRI_OFF) sg_ov = 0;
        else if (opts && opts->spec_gate_override == TRIPI_OPT_TRI_ON) sg_ov = 1;
        int tail_aux_ov = (opts && opts->spec_g4_tail_aux_set) ? opts->spec_g4_tail_aux : -1;
        TriPiConfigRequestInput req_in = {
            .spec_gate       = sg_ov,
            .spec_profile    = -1,
            .zaya_sf         = (gp.zaya_sf_policy == TRIPI_POLICY_ON) ? 1
                             : ((gp.zaya_sf_policy == TRIPI_POLICY_OFF && gp.use_zaya_sf) ? 1 : -1),
            .g4_tail_aux     = tail_aux_ov,
            .eagle3_stream_k = -1,
            .has_stream      = eng->info.has_stream,
        };
        tripi_config_request_resolve(&req_in, &req_cfg);
    }
    const bool hybrid_allow_drafter = (hybrid_resume &&
                                       eng->info.family == TRIPI_FAMILY_MOE &&
                                       tripi_info_supports_q4_mhsp(&eng->info) &&
                                       eng->drafter != NULL);
    bool opt_disable_spec = (hybrid_resume && !hybrid_allow_drafter) ||
                            (opts && (opts->spec_disable_all == TRIPI_OPT_TRI_ON ||
                                      opts->spec_prefill_mode == TRIPI_SPEC_PREFILL_OFF));
    bool zsf_env_on  = (req_cfg.src_zaya_sf == TRIPI_CFG_SRC_ENV && req_cfg.zaya_sf_override > 0);
    bool zsf_env_off = (req_cfg.src_zaya_sf == TRIPI_CFG_SRC_ENV && req_cfg.zaya_sf_override == 0);
    bool want_zaya_sf = !zsf_env_off &&
                        (zsf_env_on ||
                         (gp.zaya_sf_policy == TRIPI_POLICY_ON) ||
                         (gp.zaya_sf_policy == TRIPI_POLICY_AUTO && eng->cfg.draft_heads_path && eng->cfg.draft_heads_path[0]) ||
                         (gp.zaya_sf_policy == TRIPI_POLICY_OFF && gp.use_zaya_sf));

    /* E3: Capability-first speculation gate applied BEFORE economics policy.
     * Even forced ON policies CANNOT bypass correctness gates (transforms/masks/logprobs/stochastic). */
    uint32_t spec_req_mask    = 0u;
    uint32_t spec_forced_mask = 0u;
    if (want_draft) {
        spec_req_mask |= (TRIPI_SPEC_ROUTE_EXT_DRAFTER | TRIPI_SPEC_ROUTE_DFLASH);
        if (gp.drafter_policy == TRIPI_POLICY_ON || (gp.drafter_policy == TRIPI_POLICY_OFF && gp.use_drafter)) {
            spec_forced_mask |= (TRIPI_SPEC_ROUTE_EXT_DRAFTER | TRIPI_SPEC_ROUTE_DFLASH);
        }
        if (g4_pen_env_on && det_penalized) {
            spec_req_mask |= TRIPI_SPEC_ROUTE_PENALIZED_VERIFY;
            if (gp.drafter_policy == TRIPI_POLICY_ON) spec_forced_mask |= TRIPI_SPEC_ROUTE_PENALIZED_VERIFY;
        }
    }
    if (has_lit_hints) {
        spec_req_mask |= TRIPI_SPEC_ROUTE_PLD_HINTS;
    }
    if (want_zaya_sf) {
        spec_req_mask |= TRIPI_SPEC_ROUTE_ZAYA;
        if (gp.zaya_sf_policy == TRIPI_POLICY_ON || zsf_env_on) spec_forced_mask |= TRIPI_SPEC_ROUTE_ZAYA;
    }
    if (mtp_raw_req) {
        spec_req_mask |= TRIPI_SPEC_ROUTE_MTP;
        if (gp.mtp_policy == TRIPI_POLICY_ON || (gp.mtp_policy == TRIPI_POLICY_OFF && gp.use_mtp)) {
            spec_forced_mask |= TRIPI_SPEC_ROUTE_MTP;
        }
    }
    if (want_eagle3) {
        spec_req_mask |= TRIPI_SPEC_ROUTE_EAGLE3;
        if (gp.eagle3_policy == TRIPI_POLICY_ON || (gp.eagle3_policy == TRIPI_POLICY_OFF && gp.use_eagle3)) {
            spec_forced_mask |= TRIPI_SPEC_ROUTE_EAGLE3;
        }
    }
    if (want_pld) {
        spec_req_mask |= TRIPI_SPEC_ROUTE_PLD;
        if (gp.pld_policy == TRIPI_POLICY_ON || (gp.pld_policy == TRIPI_POLICY_OFF && gp.use_pld)) {
            spec_forced_mask |= TRIPI_SPEC_ROUTE_PLD;
        }
    }
    if (eng->solospec != NULL) {
        spec_req_mask |= TRIPI_SPEC_ROUTE_SOLOSPEC;
    }

    TriPiSpecGateDecision sg_dec;
    memset(&sg_dec, 0, sizeof(sg_dec));
    if (spec_req_mask != 0u) {
        if (tripi_spec_gate_caps) {
            TriPiSpecGateInput sg_in;
            memset(&sg_in, 0, sizeof(sg_in));
            sg_in.requested_routes = spec_req_mask;
            sg_in.forced_on_routes = spec_forced_mask;
            sg_in.max_new          = gp.max_new;
            sg_in.gp               = &gp;
            sg_in.opts             = opts;
            sg_in.head_dec         = &dec_dec;
            sg_in.is_multimodal    = (prompt_embeds_opt != NULL);
            sg_in.is_mkkv          = g4_from_kv;
            sg_in.has_kv_window    = (eng->info.kv_window > 0);
            sg_in.g4_pen_spec_env  = g4_pen_env_on;
            double tg0 = tripi_eng_now_sec();
            (void)tripi_spec_gate_caps(&head_caps, &sg_in, &sg_dec, NULL);
            double tg_us = (tripi_eng_now_sec() - tg0) * 1e6;
            if (tripi_head_select_engine_record_gate) {
                tripi_head_select_engine_record_gate(eng, &sg_in, &sg_dec, tg_us);
            }
        } else {
            /* Conservative fallback when tripi_head_select.c is unlinked in partial harnesses */
            bool can_spec = (greedy && gp.max_new > 1 && !opt_disable_spec);
            bool can_g4p = (det_penalized && gp.max_new > 1 && !opt_disable_spec && g4_pen_env_on &&
                            !gen_opts_has_ext_inline(opts) &&
                            eng->info.family == TRIPI_FAMILY_GEMMA4 && eng->drafter != NULL &&
                            tripi_gemma4_has_fused_topk(eng->gemma4_runner));
            if (can_spec) {
                sg_dec.allowed_routes = spec_req_mask & ~TRIPI_SPEC_ROUTE_PENALIZED_VERIFY;
                if (gp.mtp_policy == TRIPI_POLICY_AUTO && prompt_embeds_opt != NULL) {
                    sg_dec.allowed_routes &= ~TRIPI_SPEC_ROUTE_MTP;
                }
            } else if (can_g4p) {
                sg_dec.allowed_routes = TRIPI_SPEC_ROUTE_EXT_DRAFTER | TRIPI_SPEC_ROUTE_DFLASH | TRIPI_SPEC_ROUTE_PENALIZED_VERIFY;
            }
        }
    }

    if (hybrid_resume) {
        /* Keep MTP / PLD / Zaya / Eagle3 off on hybrid-state turns; allow lossless
         * external DSpark/DFlash drafting on eligible MoE/GDN hybrid models. */
        uint32_t keep_mask = hybrid_allow_drafter
                           ? (TRIPI_SPEC_ROUTE_EXT_DRAFTER | TRIPI_SPEC_ROUTE_DFLASH)
                           : 0u;
        sg_dec.allowed_routes  &= keep_mask;
        sg_dec.bypassed_routes &= keep_mask;
    }
    if (g4_from_kv && tripi_engine_info_is_muse_mkkv(&eng->info)) {
        /* No MTP / PLD / DFlash / external drafter on Muse MKKV prefix turns
         * until speculative drafting is verified with injected KV. */
        sg_dec.allowed_routes  = 0u;
        sg_dec.bypassed_routes = 0u;
    }
    bool can_spec_g4_pen = ((sg_dec.allowed_routes & TRIPI_SPEC_ROUTE_PENALIZED_VERIFY) != 0u) &&
                           eng->info.family == TRIPI_FAMILY_GEMMA4 && eng->drafter != NULL;
    bool use_drafter = (!opt_disable_spec && eng->drafter != NULL &&
                        ((sg_dec.allowed_routes & (TRIPI_SPEC_ROUTE_EXT_DRAFTER | TRIPI_SPEC_ROUTE_DFLASH)) != 0u) &&
                        (eng->info.family == TRIPI_FAMILY_MOE || eng->info.family == TRIPI_FAMILY_QWEN4 ||
                         eng->info.family == TRIPI_FAMILY_GEMMA4));
    bool use_hint_pld_allowed = ((sg_dec.allowed_routes & TRIPI_SPEC_ROUTE_PLD_HINTS) != 0u);
    bool use_zaya_sf = (!opt_disable_spec && !use_drafter && eng->zaya_heads != NULL &&
                        strcmp(eng->info.arch, "zaya1") == 0 &&
                        ((sg_dec.allowed_routes & TRIPI_SPEC_ROUTE_ZAYA) != 0u));
    bool use_q4_mtp  = (!opt_disable_spec && !use_drafter && !use_zaya_sf &&
                        eng->info.family == TRIPI_FAMILY_QWEN4 && eng->info.has_mtp &&
                        ((sg_dec.allowed_routes & TRIPI_SPEC_ROUTE_MTP) != 0u));
    bool use_moe_mtp = (!opt_disable_spec && !use_drafter && !use_zaya_sf &&
                        eng->info.family == TRIPI_FAMILY_MOE && eng->info.has_mtp &&
                        ((sg_dec.allowed_routes & TRIPI_SPEC_ROUTE_MTP) != 0u));
    bool use_eagle3  = (!opt_disable_spec && !use_drafter && !use_zaya_sf &&
                        eng->info.family == TRIPI_FAMILY_GPTOSS && eng->info.has_eagle3 &&
                        ((sg_dec.allowed_routes & TRIPI_SPEC_ROUTE_EAGLE3) != 0u));
    bool use_pld     = (!opt_disable_spec && !use_zaya_sf &&
                        ((sg_dec.allowed_routes & TRIPI_SPEC_ROUTE_PLD) != 0u) &&
                        (eng->info.family == TRIPI_FAMILY_QWEN4 ||
                         eng->info.family == TRIPI_FAMILY_MOE ||
                         eng->info.family == TRIPI_FAMILY_GPTOSS));
    bool spec_bypassed_to_plain = (sg_dec.bypassed_routes != 0u &&
                                   !use_drafter && !use_zaya_sf && !use_q4_mtp &&
                                   !use_moe_mtp && !use_eagle3 && !use_pld);
    (void)can_spec_g4_pen;

    bool g4_kv_active = (g4_from_kv && resume_pos > 0 && !prompt_embeds_opt &&
                         ((eng->info.family == TRIPI_FAMILY_GEMMA4 && eng->gemma4_runner != NULL) ||
                          (tripi_engine_info_is_muse_mkkv(&eng->info) && eng->v4_moe != NULL)));
    GenCiteLockCtx cite_lock;
    gen_cite_lock_init(&cite_lock, eng, g4_kv_active, handoff_opt);
    bool g4_resuming = (!g4_from_kv && resume_pos > 0 && resume_pos < n_prompt && !prompt_embeds_opt &&
                        eng->info.family == TRIPI_FAMILY_GEMMA4 && eng->gemma4_runner != NULL);
    bool state_resuming = (g4_resuming || hybrid_resume);
    int pf_start = state_resuming ? resume_pos : 0;
    int pf_len   = n_prompt - pf_start;
    if (use_drafter && hybrid_resume) {
        int dr_tmax = (eng->cfg.tmax > 4096) ? eng->cfg.tmax : 4096;
        if (pf_len <= 0 || pf_len > dr_tmax - gp.max_new - 32) {
            use_drafter = false;
        }
    }

    if (!state_resuming && !g4_kv_active) {
        if (tripi_eng_reset_kv_only) tripi_eng_reset_kv_only(eng);
        else                         tripi_engine_reset(eng);
    } else {
        gen_g4_inval_cache(eng, TRIPI_G4_INVAL_SLOT_CHANGE);
    }
    tripi_eng_clear_backend_err(eng);
    bool use_spec_verify_ex = (gen_spec_verify_ex_env_enabled() &&
                               tripi_spec_verify_ex != NULL &&
                               !opt_disable_spec && !ext.has_adv_sampler &&
                               !(ext.has_grammar && ec.stop_matcher && ec.stop_matcher->n_active > 0) &&
                               want_pld && gp.max_new > 1 &&
                               eng->ops != NULL && eng->ops->verify_batch != NULL &&
                               eng->ops->logits != NULL && eng->pld != NULL &&
                               !use_drafter && !use_zaya_sf && !use_q4_mtp &&
                               !use_moe_mtp && !use_eagle3 && !use_pld);

    bool pld_pinned = false;
    if ((use_pld || use_spec_verify_ex) && eng->pld) {
        tripi_pld_begin_request(eng->pld);
        pld_pinned = true;
        tripi_pld_prefill(eng->pld, prompt_ids, n_prompt, 0);
    }

    double t_pf0 = tripi_eng_now_sec();
    int32_t cur = -1;
    TriPiSampleResult pf_sres;
    memset(&pf_sres, 0, sizeof(pf_sres));
    int pos = g4_kv_active ? (resume_pos + n_prompt) : n_prompt;
    int gen_rc = 0;
    int dr_pos_off = 0;
    float *e3_g_last = NULL;

    /* T1: Optional per-request Gemma-4 speculative prefill phase profiler
     * (strictly NULL when !req_cfg.spec_profile -> zero overhead on default paths). */
    TriPiSpecPrefillProfile spf_storage;
    TriPiSpecPrefillProfile *spf_prof = NULL;
    if (req_cfg.spec_profile && eng->info.family == TRIPI_FAMILY_GEMMA4 && eng->gemma4_runner) {
        tripi_spec_prefill_profile_reset(&spf_storage);
        spf_storage.logical_prompt_tokens = n_prompt;
        spf_storage.cached_prefix_tokens  = pf_start;
        spf_storage.requested_tail_aux    = req_cfg.g4_tail_aux;
        tripi_spec_prefill_mark_request_start(&spf_storage, tripi_spec_prefill_now_ms());
        spf_prof = &spf_storage;
        tripi_gemma4_set_spec_prefill_profile(eng->gemma4_runner, spf_prof);
    }

    if (use_drafter) {
        /* Chunked prefill + aux hidden capture priming into Pure-C DSpark / DFlash2 KV cache */
        TriPiDrafterInfo di = {0};
        tripi_drafter_info(eng->drafter, &di);
        tripi_drafter_reset(eng->drafter);
        if (eng->info.family == TRIPI_FAMILY_GEMMA4) {
            int dr_tmax = (eng->cfg.tmax > 4096) ? eng->cfg.tmax : 4096;
            int eff_tail = req_cfg.g4_tail_aux;
            int dr_cap_t = (dr_tmax > 64 && gp.max_new < dr_tmax - 32) ? (dr_tmax - gp.max_new - 32) : 32;
            if (dr_cap_t < 32) dr_cap_t = 32;
            if (eff_tail > 0 && pf_len > eff_tail) {
                if (eff_tail > dr_cap_t) eff_tail = dr_cap_t;
            } else if (dr_tmax <= 64 || gp.max_new > dr_tmax - 32 || pf_len > dr_tmax - gp.max_new - 32) {
                eff_tail = dr_cap_t;
                if (eff_tail > 256) eff_tail = 256;
                if (eff_tail < 32)  eff_tail = 32;
            } else {
                eff_tail = 0;
            }
            int aux_cap = (eff_tail > 0 && pf_len > eff_tail) ? eff_tail : pf_len;
            size_t aux_stride = (size_t)di.n_aux * (size_t)eng->info.H;
            float *aux_pf = (float *)tripi_eng_aligned64_alloc((size_t)aux_cap * aux_stride * sizeof(float));
            int aux_rows = 0;
            if (!aux_pf) {
                gen_rc = -1;
            } else {
                bool need_std_head = !det_penalized;
                gen_g4_inval_cache(eng, TRIPI_G4_INVAL_NON_LOGITS);
                if (prompt_embeds_opt) {
                    gen_rc = tripi_gemma4_prefill_embeds(eng->gemma4_runner, prompt_embeds_opt, prompt_ids, n_prompt,
                                                         need_std_head, true, eff_tail, aux_pf, &aux_rows, NULL, need_std_head ? &cur : NULL);
                } else {
                    gen_rc = tripi_gemma4_prefill(eng->gemma4_runner, prompt_ids + pf_start, pf_len, need_std_head, true,
                                                  eff_tail, aux_pf, &aux_rows, NULL, need_std_head ? &cur : NULL);
                }
                if (gen_rc == 0 && (aux_rows < 0 || aux_rows > aux_cap)) {
                    fprintf(stderr, "tripi-gen: gemma4 aux_rows=%d out of bounds [0,%d]\n", aux_rows, aux_cap);
                    gen_rc = -1;
                }
                if (gen_rc == 0 && det_penalized) {
                    int32_t tk_ids[4];
                    float   tk_vals[4];
                    TriPiG4Topk tk = { 1, gp.repeat_penalty, out, n_out, tk_ids, tk_vals, 0 };
                    gen_rc = tripi_gemma4_head_last_topk(eng->gemma4_runner, &tk);
                    if (gen_rc == 0 && tk.n_out > 0) cur = tk.out_ids[0];
                    else if (gen_rc == 0) gen_rc = -1;
                }
                if (gen_rc == 0 && aux_rows > 0) {
                    /* Keep drafter context & anchor in local 0..aux_rows coordinates even when
                     * g4_kv_active resumes target pos at resume_pos + n_prompt (Codex R17 P0-01). */
                    dr_pos_off = pos - aux_rows;
                    tripi_spec_prefill_phase_push_now(spf_prof, TRIPI_SPF_PHASE_DRAFTER_PRIMING);
                    int dr_prime_rc = tripi_drafter_step_linear(eng->drafter, aux_pf, aux_rows, 0, 0, aux_rows, 0, 0, NULL);
                    tripi_spec_prefill_phase_pop_now(spf_prof, TRIPI_SPF_PHASE_DRAFTER_PRIMING);
                    if (dr_prime_rc < 0) {
                        gen_rc = -1;
                    }
                } else if (gen_rc == 0) {
                    if (pf_len > 0) {
                        fprintf(stderr, "tripi-gen: gemma4 aux prefill returned 0 rows for pf_len=%d; disabling drafter for request\n", pf_len);
                        use_drafter = false;
                    }
                    dr_pos_off = pos;
                }
            }
            free(aux_pf);
        } else {
            int eff_chunk = 512;
            if (eng->info.has_loopres) {
                TriPiV4LoopResInfo lri;
                tripi_v4_moe_get_loopres_info(eng->v4_moe, &lri);
                if (lri.bank_cap > 0 && lri.bank_cap < eff_chunk) eff_chunk = lri.bank_cap;
            }
            if (gp.max_pf_chunk > 0 && gp.max_pf_chunk < eff_chunk) eff_chunk = gp.max_pf_chunk;
            size_t aux_stride = (size_t)di.n_aux * (size_t)eng->info.H;
            float *aux_pf = (float *)tripi_eng_aligned64_alloc((size_t)eff_chunk * aux_stride * sizeof(float));
            if (!aux_pf) gen_rc = -1;
            dr_pos_off = pf_start;
            int done = 0;
            while (gen_rc == 0 && done < pf_len) {
                int cur_n = (pf_len - done > eff_chunk) ? eff_chunk : (pf_len - done);
                bool is_last = (done + cur_n == pf_len);
                int tpos = pf_start + done;
                const float *ce = prompt_embeds_opt ? (prompt_embeds_opt + (size_t)tpos * (size_t)eng->info.H) : NULL;
                int32_t nt = -1;
                if (pf_start == 0 && eng->info.family == TRIPI_FAMILY_MOE &&
                    !gen_moe_mkkv_prefix_active(eng) &&
                    (eng->dense27b_runner || tripi_eng_try_lazy_dense27b_init(eng)) &&
                    !tripi_dense27b_is_quarantined(eng->dense27b_runner)) {
                    gen_sync_dense27b_phase_threads(eng);
                    gen_rc = tripi_dense27b_prefill(eng->dense27b_runner, prompt_ids + tpos, ce, cur_n, tpos,
                                                    eng->x_raw_buf, eng->h_buf, NULL, aux_pf, di.n_aux);
                    if (gen_rc == 0 && is_last) nt = tripi_eng_run_moe_head(eng, eng->x_raw_buf, eng->h_buf);
                } else {
                    gen_rc = tripi_engine_prefill_embeds_ex(eng, prompt_ids + tpos, ce, cur_n, tpos, is_last, eng->h_buf, &nt);
                    if (gen_rc == 0) {
                        int got_aux = (eng->info.family == TRIPI_FAMILY_MOE)
                                    ? tripi_v4_moe_get_aux(eng->v4_moe, aux_pf, cur_n)
                                    : tripi_v4_q4_get_aux(eng->v4_q4, aux_pf, cur_n);
                        if (got_aux != cur_n) gen_rc = -1;
                    }
                }
                if (gen_rc != 0) break;
                tripi_spec_prefill_phase_push_now(spf_prof, TRIPI_SPF_PHASE_DRAFTER_PRIMING);
                if (tripi_drafter_step_linear(eng->drafter, aux_pf, cur_n, done, 0, done + cur_n, 0, 0, NULL) < 0) {
                    gen_rc = -1;
                }
                tripi_spec_prefill_phase_pop_now(spf_prof, TRIPI_SPF_PHASE_DRAFTER_PRIMING);
                if (gen_rc != 0) break;
                if (is_last) cur = nt;
                done += cur_n;
            }
            free(aux_pf);
        }
    } else if (use_q4_mtp) {
        /* Exact chunked prefill + MTP blk.40 seam feeding (arbitrary prompt length & physical chunk size!) */
        float *h_prev = eng->spec_h2;
        int eff_chunk = 512;
        if (eng->npu_runner) {
            TriPiNpuMoeInfo ni;
            tripi_npu_moe_info(eng->npu_runner, &ni);
            if (ni.chunk_m > 0 && ni.chunk_m < eff_chunk) eff_chunk = ni.chunk_m;
        }
        if (gp.max_pf_chunk > 0 && gp.max_pf_chunk < eff_chunk) eff_chunk = gp.max_pf_chunk;
        int done = 0;
        while (gen_rc == 0 && done < n_prompt) {
            int cur_n = (n_prompt - done > eff_chunk) ? eff_chunk : (n_prompt - done);
            bool is_last = (done + cur_n == n_prompt);
            const float *ce = prompt_embeds_opt ? (prompt_embeds_opt + (size_t)done * (size_t)eng->info.H) : NULL;
            if (done > 0) {
                int32_t seam_t = prompt_ids[done];
                tripi_v4_q4_mtp_feed_batch(eng->v4_q4, &seam_t, h_prev, 1, done - 1);
            }
            int32_t nt = -1;
            gen_rc = tripi_engine_prefill_embeds_ex(eng, prompt_ids + done, ce, cur_n, done, is_last, eng->h_buf, &nt);
            if (gen_rc != 0) break;
            if (cur_n > 1) {
                tripi_v4_q4_mtp_feed_batch(eng->v4_q4, prompt_ids + done + 1, NULL, cur_n - 1, done);
            }
            if (is_last) {
                tripi_v4_q4_get_h_nextn(eng->v4_q4, cur_n - 1, eng->h_nextn_buf);
                cur = nt;
            } else {
                tripi_v4_q4_get_h_nextn(eng->v4_q4, cur_n - 1, h_prev);
            }
            done += cur_n;
        }
    } else if (use_moe_mtp) {
        /* Chunked prefill + exact N-1 shifted-token MoE MTP priming (arbitrary length & chunk size >= 1!) */
        int H = eng->info.H;
        int eff_chunk = 512;
        if (eng->info.has_loopres) {
            TriPiV4LoopResInfo lri;
            tripi_v4_moe_get_loopres_info(eng->v4_moe, &lri);
            if (lri.bank_cap > 0 && lri.bank_cap < eff_chunk) eff_chunk = lri.bank_cap;
        }
        if (eng->npu_runner) {
            TriPiNpuMoeInfo ni;
            tripi_npu_moe_info(eng->npu_runner, &ni);
            int g_fold = (ni.TOPK > 0 && eng->info.TOPK > ni.TOPK && (eng->info.TOPK % ni.TOPK) == 0)
                       ? (eng->info.TOPK / ni.TOPK) : 1;
            int mc = ni.chunk_m / g_fold;
            if (mc > 0 && mc < eff_chunk) eff_chunk = mc;
        }
        if (gp.max_pf_chunk > 0 && gp.max_pf_chunk < eff_chunk) eff_chunk = gp.max_pf_chunk;
        float *h_prev  = eng->spec_h2;
        float *h_chunk = (float *)tripi_eng_aligned64_alloc((size_t)eff_chunk * (size_t)H * sizeof(float));
        if (!h_chunk) gen_rc = -1;
        int done = 0;
        while (gen_rc == 0 && done < n_prompt) {
            int cur_n = (n_prompt - done > eff_chunk) ? eff_chunk : (n_prompt - done);
            bool is_last = (done + cur_n == n_prompt);
            const float *ce = prompt_embeds_opt ? (prompt_embeds_opt + (size_t)done * (size_t)H) : NULL;
            if (done > 0) {
                int32_t seam_t = prompt_ids[done];
                tripi_v4_moe_mtp_append_kv(eng->v4_moe, &seam_t, h_prev, 1, done - 1);
            }
            int32_t nt = -1;
            if (!gen_moe_mkkv_prefix_active(eng) &&
                (eng->dense27b_runner || tripi_eng_try_lazy_dense27b_init(eng)) &&
                !tripi_dense27b_is_quarantined(eng->dense27b_runner)) {
                gen_sync_dense27b_phase_threads(eng);
                gen_rc = tripi_dense27b_prefill(eng->dense27b_runner, prompt_ids + done, ce, cur_n, done,
                                                eng->x_raw_buf, eng->h_buf, h_chunk, NULL, 0);
                if (gen_rc == 0 && is_last) nt = tripi_eng_run_moe_head(eng, eng->x_raw_buf, eng->h_buf);
            } else {
                gen_rc = tripi_engine_prefill_embeds_ex(eng, prompt_ids + done, ce, cur_n, done, is_last, eng->h_buf, &nt);
                if (gen_rc == 0) tripi_v4_moe_get_all_h_norm(eng->v4_moe, cur_n, h_chunk);
            }
            if (gen_rc != 0) break;
            if (cur_n > 1) {
                tripi_v4_moe_mtp_append_kv(eng->v4_moe, prompt_ids + done + 1, h_chunk, cur_n - 1, done);
            }
            if (is_last) {
                memcpy(eng->h_buf, h_chunk + (size_t)(cur_n - 1) * (size_t)H, (size_t)H * sizeof(float));
                cur = nt;
            } else {
                memcpy(h_prev, h_chunk + (size_t)(cur_n - 1) * (size_t)H, (size_t)H * sizeof(float));
            }
            done += cur_n;
        }
        free(h_chunk);
    } else if (use_eagle3) {
        /* Chunked prefill + tapped [24,30,36] feature encoding into Eagle3 KV */
        int H = eng->info.H;
        e3_g_last = (float *)tripi_eng_aligned64_alloc((size_t)H * sizeof(float));
        float *chunk_f = (float *)tripi_eng_aligned64_alloc(256u * 3u * (size_t)H * sizeof(float));
        float *chunk_g = (float *)tripi_eng_aligned64_alloc(256u * (size_t)H * sizeof(float));
        if (!e3_g_last || !chunk_f || !chunk_g) gen_rc = -1;
        int done = 0;
        while (gen_rc == 0 && done < n_prompt) {
            int clen = (n_prompt - done > 256) ? 256 : (n_prompt - done);
            bool is_last = (done + clen == n_prompt);
            int32_t nt = -1;
            gen_rc = tripi_engine_prefill_ex(eng, prompt_ids + done, clen, done, is_last, eng->h_buf, &nt);
            if (gen_rc != 0) break;
            for (int r = 0; r < clen; r++) {
                tripi_v4_gptoss_get_eagle3_feats(eng->v4_gptoss, r, chunk_f + (size_t)r * 3u * (size_t)H);
            }
            tripi_v4_eagle3_encode(eng->v4_eagle3, chunk_f, clen, chunk_g);
            if (done == 0 && clen > 1) {
                tripi_v4_eagle3_feed_batch(eng->v4_eagle3, prompt_ids + 1, chunk_g, clen - 1, 0);
            } else if (done > 0) {
                int32_t t_br = prompt_ids[done];
                tripi_v4_eagle3_feed_batch(eng->v4_eagle3, &t_br, e3_g_last, 1, done - 1);
                if (clen > 1) {
                    tripi_v4_eagle3_feed_batch(eng->v4_eagle3, prompt_ids + done + 1, chunk_g, clen - 1, done);
                }
            }
            memcpy(e3_g_last, chunk_g + (size_t)(clen - 1) * (size_t)H, (size_t)H * sizeof(float));
            if (is_last) cur = nt;
            done += clen;
        }
        free(chunk_f);
        free(chunk_g);
    } else {
        int32_t nt = -1;
        if (eng->info.family == TRIPI_FAMILY_GEMMA4 && eng->gemma4_runner != NULL && !eng->ops &&
            pf_dec.route != TRIPI_HEAD_ROUTE_ARGMAX) {
            if (pf_dec.route == TRIPI_HEAD_ROUTE_TOPK) {
                TriPiCanonSampler cs_pf;
                tripi_canonicalize_sampler(&gp, eng->info.vocab, &cs_pf);
                int32_t tk_ids[256];
                float   tk_vals[256];
                TriPiG4Topk tk = { pf_dec.eff_top_k, cs_pf.repeat_penalty, out, n_out, tk_ids, tk_vals, 0 };
                gen_g4_inval_cache(eng, TRIPI_G4_INVAL_NON_LOGITS);
                gen_rc = tripi_gemma4_prefill_topk(eng->gemma4_runner, prompt_embeds_opt,
                                                   prompt_ids + pf_start, pf_len, &tk);
                gen_g4_inval_cache(eng, TRIPI_G4_INVAL_NON_LOGITS);
                if (gen_rc == 0 && tk.n_out <= 0) {
                    gen_rc = TRIPI_OPS_ERR_BACKEND;
                    eng->last_error = gen_rc;
                }
                if (gen_rc == 0) {
                    if (gen_opts_use_sample_ex(opts)) {
                        gen_rc = tripi_engine_sample_topk_ex(tk.out_ids, tk.out_vals, tk.n_out,
                                                             eng->info.vocab, &gp, opts, &rng, &pf_sres);
                        if (gen_rc == 0) cur = pf_sres.token_id;
                        else eng->last_error = TRIPI_OPS_ERR_BACKEND;
                    } else {
                        cur = tripi_engine_sample_topk(tk.out_ids, tk.out_vals, tk.n_out,
                                                       eng->info.vocab, &gp, &rng);
                    }
                }
            } else {
                /* Direct full-logits Gemma-4 prefill: NEVER reads unwritten eng->h_buf */
                gen_g4_inval_cache(eng, TRIPI_G4_INVAL_NON_LOGITS);
                if (!eng->logits_buf || eng->info.vocab <= 0) {
                    gen_rc = TRIPI_OPS_ERR_BACKEND;
                    eng->last_error = gen_rc;
                } else if (prompt_embeds_opt) {
                    gen_rc = tripi_gemma4_prefill_embeds(eng->gemma4_runner, prompt_embeds_opt, prompt_ids, n_prompt,
                                                         true, false, 0, NULL, NULL, eng->logits_buf, &nt);
                } else {
                    gen_rc = tripi_gemma4_prefill(eng->gemma4_runner, prompt_ids + pf_start, pf_len, true, false, 0,
                                                  NULL, NULL, eng->logits_buf, &nt);
                }
                if (gen_rc != 0) {
                    if (eng->logits_buf && eng->info.vocab > 0) {
                        memset(eng->logits_buf, 0, (size_t)eng->info.vocab * sizeof(float));
                    }
                    gen_g4_inval_cache(eng, TRIPI_G4_INVAL_ERROR);
                    eng->last_error = gen_rc;
                } else {
                    int32_t live_pos = gen_g4_live_pos(eng);
                    uint64_t stamped_seq = tripi_g4_logits_cache_stamp_eng
                                         ? tripi_g4_logits_cache_stamp_eng(eng, -1, live_pos, eng->h_buf)
                                         : 0ULL;
                    eng->gemma4_logits_ready = true;
                    bool cache_ok = !tripi_g4_logits_cache_validate_seq_eng ||
                                    tripi_g4_logits_cache_validate_seq_eng(eng, -1, live_pos, stamped_seq, eng->h_buf);
                    if (!cache_ok) {
                        gen_rc = TRIPI_OPS_ERR_BACKEND;
                        eng->last_error = gen_rc;
                    } else {
                        gen_rc = gen_sample_logits_buf_checked(eng, eng->logits_buf, eng->info.vocab,
                                                               &gp, opts, &ext, &rng, out, n_out, false, 0,
                                                               &cur, &pf_sres);
                    }
                }
            }
        } else {
            int pf_pos0 = g4_kv_active ? resume_pos : pf_start;
            bool pf_do_head = (pf_dec.route == TRIPI_HEAD_ROUTE_ARGMAX);
            const float *pf_embeds = prompt_embeds_opt
                                   ? (prompt_embeds_opt + (size_t)pf_start * (size_t)eng->info.H)
                                   : NULL;
            gen_rc = tripi_engine_prefill_embeds_ex(eng, prompt_ids + pf_start, pf_embeds,
                                                    pf_len, pf_pos0, pf_do_head, eng->h_buf, &nt);
            if (gen_rc == 0) {
                gen_rc = sample_from_h_ex(eng, eng->h_buf, nt, &gp, opts, &pf_dec, &ext, &rng,
                                          out, n_out, &cur, &pf_sres);
            }
        }
    }
    if (gen_rc == 0 && (cur < 0 || (eng->info.vocab > 0 && cur >= eng->info.vocab))) {
        gen_rc = TRIPI_OPS_ERR_BACKEND;
        eng->last_error = gen_rc;
    }
    if (gen_rc != 0) {
        if (spf_prof) {
            tripi_spec_prefill_mark_complete(spf_prof, tripi_spec_prefill_now_ms());
            tripi_gemma4_set_spec_prefill_profile(eng->gemma4_runner, NULL);
        }
        if (pld_pinned) tripi_pld_end_request(eng->pld);
        free(e3_g_last);
        gen_ext_destroy(&ext);
        gen_free_pending_lp(&ec);
        free_local_stop_matcher(&ec);
        snprintf(st.finish_reason, sizeof(st.finish_reason), "error");
        if (out_stats) *out_stats = st;
        return gen_rc;
    }
    st.prefill_s = tripi_eng_now_sec() - t_pf0;
    st.ttft_ms   = st.prefill_s * 1e3;

    out[n_out++] = cur;
    bool stopped = emit_token_ex(&ec, eng->tok, cur, pf_sres.has_logprobs ? &pf_sres : NULL);
    if (!ec.stopped_by_str && !ec.stop_err) {
        if (gen_ext_commit_token(&ext, eng->tok, cur) != 0) {
            gen_rc = TRIPI_OPS_ERR_BACKEND;
            eng->last_error = gen_rc;
            stopped = true;
            snprintf(st.finish_reason, sizeof(st.finish_reason), "error");
        }
    }
    if (gen_rc == 0 && !ec.stop_err && gen_cite_lock_on_token(&cite_lock, eng, cur, n_out) != 0) {
        gen_rc = TRIPI_OPS_ERR_BACKEND;
        eng->last_error = gen_rc;
        stopped = true;
        snprintf(st.finish_reason, sizeof(st.finish_reason), "error");
    }
    if (spf_prof) {
        tripi_spec_prefill_mark_token_emitted(spf_prof, n_out, tripi_spec_prefill_now_ms());
    }
    if (gen_rc == 0 && stopped) {
        snprintf(st.finish_reason, sizeof(st.finish_reason), ec.cancelled ? "cancelled" : "stop");
    } else if (gen_rc == 0 && yield_fn && ec.sdec->pending_len == 0 && n_out < gp.max_new && pos < eng->info.tmax &&
               yield_fn(yield_user)) {
        stopped = true;
        snprintf(st.finish_reason, sizeof(st.finish_reason), "yield");
    }

    double t_dec0 = tripi_eng_now_sec();
    /* Phase-level timing accumulators (always-on, lightweight monotonic deltas) */
    double ph_draft_ms = 0.0, ph_verify_ms = 0.0, ph_rollback_ms = 0.0;
    int    ph_eff_k = 0;
    TriPiStreamStats strm0, ple0;
    memset(&strm0, 0, sizeof(strm0));
    memset(&ple0, 0, sizeof(ple0));
    if (eng->stream_store) tripi_stream_get_stats(eng->stream_store, &strm0);
    if (eng->ple_store)    tripi_stream_get_stats(eng->ple_store, &ple0);
    double dec_npu_wait0 = eng->run_npu_exposed_wait_s;
    TriPiDense27BStats d27_dec0;
    memset(&d27_dec0, 0, sizeof(d27_dec0));
    if (eng->dense27b_runner) tripi_dense27b_stats(eng->dense27b_runner, &d27_dec0);
    /* Speculation auto-gate: TRIPI_SPEC_GATE is read once per call ("0" = always-on for the five non-PLD
     * strategies); short generations keep the always-on behaviour as well. The controller lives on the stack
     * for this call and its counters are folded into eng->spec_gate after the decode loop. */
    bool spec_gate = req_cfg.spec_gate &&
                     gp.max_new >= TRIPI_SPEC_ECON_MIN_NEW;
    bool spec_adaptive_k = spec_gate && spec_adaptive_k_env_enabled();
    TriPiSpecEcon spec_econ;
    tripi_spec_econ_reset(&spec_econ);
    TriPiSpecEconPriorKey spec_prior_key;
    memset(&spec_prior_key, 0, sizeof(spec_prior_key));
    bool has_spec_prior_key = false;

    if (!stopped && use_drafter) {
        /* Pure-C External DSpark / DFlash2 Linear Speculative Decode (100% Exact Greedy Parity!) */
        TriPiDrafterInfo di = {0};
        tripi_drafter_info(eng->drafter, &di);
        int dr_cap = tripi_drafter_max_draft(eng->drafter);
        if (dr_cap < 1) dr_cap = 1;
        int eff_k = (gp.drafter_k > 0 && gp.drafter_k <= 15) ? gp.drafter_k : dr_cap;
        if (eff_k > dr_cap) eff_k = dr_cap;
        if (eng->info.family == TRIPI_FAMILY_GEMMA4 && eff_k > 11) eff_k = 11;
        if (gp.drafter_k <= 0) {
            /* Phase 3 F8 empirically optimal auto draft widths (V1-V3 board sweeps):
             * - Gemma-4: k=3 (M=4 fills 100% of M=4 NPU graph; +39-81% over k=11 across all 3 tiers)
             * - MoE (NE>0): k=2 (M=3 bounds 256-expert union explosion; turns Qwen3.5 GeoMean positive)
             * - Dense (NE==0): k=3 (M=4 beats k=7 by +15-26% on Qwen3.8-27B, Bonsai-27B, Loyal-6GB) */
            if (eng->info.family == TRIPI_FAMILY_GEMMA4) {
                if (eff_k > 3) eff_k = 3;
            } else if (eng->info.NE > 0) {
                if (eff_k > 2) eff_k = 2;
            } else if (strcmp(eng->info.arch, "nanbeige") == 0) {
                /* Nanbeige4.3-3B (3B dense + 2-loop + DFlash2 selector): full block width k=7 wins */
            } else if (di.kind == TRIPI_DRAFTER_DSPARK && eng->info.H <= 2048) {
                /* Small dense DSpark (e.g. MiniCPM-V-4.7-1B): k=7 (M=8) fills 1 Cortex-A720 NEON M=8 tile
                 * and matches the exact M=8 compact Zhouyi V3 NPU geometry with zero padding waste. */
                if (eff_k > 7) eff_k = 7;
            } else {
                /* Dense models (incl. LFM3-1.7B / LFM3-VL-2B DFlash2 B=16): k=3 (M=4) maximizes tok/s */
                if (eff_k > 3) eff_k = 3;
            }
            if (spec_adaptive_k && strcmp(eng->info.arch, "nanbeige") != 0) {
                spec_init_adaptive_widths(&spec_econ, eng, &gp, 1, det_penalized,
                                          dr_cap, eff_k, true,
                                          &spec_prior_key, &has_spec_prior_key);
            }
        }
        size_t aux_stride = (size_t)di.n_aux * (size_t)eng->info.H;
        float *aux_ver = (float *)tripi_eng_aligned64_alloc(17u * aux_stride * sizeof(float));
        int n_pend_aux = 0;
        int ctx_pos0 = pos - dr_pos_off;
        if (!aux_ver) { gen_rc = -1; }

        bool spec_prof = req_cfg.spec_profile;
        double p_draft_ms = 0.0, p_dr_ctx = 0.0, p_dr_body = 0.0, p_dr_head = 0.0, p_dr_sel = 0.0;
        double p_snap_ms = 0.0, p_ver_ms = 0.0, p_aux_ms = 0.0, p_commit_ms = 0.0, p_emit_ms = 0.0, p_tail_ms = 0.0;
        double p_full_acc_ver_ms = 0.0, p_part_acc_ver_ms = 0.0;
        int p_spec_passes = 0, p_full_acc_n = 0, p_part_acc_n = 0;
        uint64_t p_m_sum = 0;
        const bool mask_opt_in = tripi_spec_moe_mask_enabled() != 0;
        const bool mask_force  = tripi_spec_moe_mask_forced() != 0;
        const float mask_log_thresh = tripi_spec_moe_mask_log_threshold();
        const bool mask_capable = (eng->info.NE > 0 && !eng->dense27b_runner &&
                                   (eng->info.family == TRIPI_FAMILY_QWEN4 ||
                                    eng->info.family == TRIPI_FAMILY_MOE));
        TriPiSpecMoeMaskEcon mask_econ;
        tripi_spec_moe_mask_econ_init(&mask_econ);
        TriPiV4MoeProf mp0;
        memset(&mp0, 0, sizeof(mp0));
        if (spec_prof && eng->info.family == TRIPI_FAMILY_MOE) tripi_v4_moe_get_prof(eng->v4_moe, &mp0);

        bool prev_was_plain = false;
        TriPiPld *hint_pld = NULL;
        if (use_hint_pld_allowed && eng->info.family == TRIPI_FAMILY_GEMMA4 && handoff_opt &&
            handoff_opt->literal_hint_ids && handoff_opt->literal_hint_len > 0) {
            hint_pld = tripi_pld_create(2, 12, 2);
            if (hint_pld) {
                int32_t hi = 0;
                while (hi < handoff_opt->literal_hint_len) {
                    while (hi < handoff_opt->literal_hint_len && handoff_opt->literal_hint_ids[hi] < 0) hi++;
                    int32_t hstart = hi;
                    while (hi < handoff_opt->literal_hint_len && handoff_opt->literal_hint_ids[hi] >= 0) hi++;
                    int32_t hlen = hi - hstart;
                    if (hlen >= 2) {
                        (void)tripi_pld_add_corpus_block(hint_pld, handoff_opt->literal_hint_ids + hstart, hlen);
                    }
                }
                tripi_pld_begin_request(hint_pld);
                tripi_pld_prefill(hint_pld, prompt_ids, n_prompt, 0);
            }
        }

        while (gen_rc == 0 && n_out < gp.max_new && pos < eng->info.tmax) {
            double t_pass0 = tripi_eng_now_sec();
            int rem = gp.max_new - n_out;
            int step_k = eff_k;
            bool run_plain = false;
            TriPiSpecPassKind sel_kind = TRIPI_SPEC_PASS_STEADY;
            if (spec_gate) {
                if (spec_econ.adaptive_k) {
                    int sel_k = tripi_spec_econ_select_k_ex(&spec_econ, &sel_kind);
                    if (sel_k <= 0) run_plain = true;
                    else            step_k = sel_k;
                } else {
                    run_plain = tripi_spec_econ_gate_plain(&spec_econ);
                }
            }
            int max_vd = eng->info.tmax - pos - 1;
            if (max_vd > step_k) max_vd = step_k;
            if (max_vd > rem - 1) max_vd = rem - 1;
            if (!run_plain && max_vd <= 0) {
                if (hint_pld) tripi_pld_commit(hint_pld, &cur, 1);
                int32_t nt = -1;
                if (det_penalized && eng->info.family == TRIPI_FAMILY_GEMMA4) {
                    gen_g4_inval_cache(eng, TRIPI_G4_INVAL_NON_LOGITS);
                    gen_rc = tripi_gemma4_step_penalized(eng->gemma4_runner, cur, false, NULL,
                                                         gp.repeat_penalty, out, n_out, &nt);
                } else {
                    gen_rc = tripi_engine_step_ex(eng, cur, pos, eng->h_buf, &nt);
                }
                if (gen_rc != 0) { snprintf(st.finish_reason, sizeof(st.finish_reason), "error"); break; }
                cur = nt;
                out[n_out++] = cur;
                pos++;
                st.passes++;
                double dt_tail = (tripi_eng_now_sec() - t_pass0) * 1e3;
                if (spec_prof) p_tail_ms += dt_tail;
                record_pass(&ec, dt_tail, 1.0);
                if (emit_token(&ec, eng->tok, cur)) {
                    snprintf(st.finish_reason, sizeof(st.finish_reason), ec.cancelled ? "cancelled" : "stop");
                }
                if (!ec.stop_err && gen_cite_lock_on_token(&cite_lock, eng, cur, n_out) != 0) {
                    gen_rc = -1;
                    snprintf(st.finish_reason, sizeof(st.finish_reason), "error");
                }
                break;
            }

            /* W1 auto-gate / adaptive width k=0: timed calibration or plain step. */
            if (run_plain) {
                int pend_aux_before = n_pend_aux;
                float *aux_new = aux_ver + (size_t)n_pend_aux * aux_stride;
                int32_t nt = -1;
                if (eng->info.family == TRIPI_FAMILY_GEMMA4) {
                    gen_g4_inval_cache(eng, TRIPI_G4_INVAL_NON_LOGITS);
                    if (det_penalized) {
                        gen_rc = tripi_gemma4_step_penalized(eng->gemma4_runner, cur, true, aux_new,
                                                             gp.repeat_penalty, out, n_out, &nt);
                    } else {
                        gen_rc = tripi_gemma4_step(eng->gemma4_runner, cur, true, aux_new, NULL, &nt);
                    }
                } else {
                    gen_rc = tripi_engine_step_ex(eng, cur, pos, eng->h_buf, &nt);
                    if (gen_rc == 0) {
                        if (eng->info.family == TRIPI_FAMILY_QWEN4) tripi_v4_q4_get_aux(eng->v4_q4, aux_new, 1);
                        else                                      tripi_v4_moe_get_aux(eng->v4_moe, aux_new, 1);
                    }
                }
                /* Drafter catch-up: ingest the pending verify rows plus this step's aux row without drafting,
                 * i.e. exactly the context the next speculative pass would ingest at its start. */
                if (gen_rc == 0) {
                    tripi_spec_prefill_phase_push_now(spf_prof, TRIPI_SPF_PHASE_DRAFTER_PRIMING);
                    gen_rc = tripi_drafter_step_linear(eng->drafter, aux_ver, n_pend_aux + 1, ctx_pos0,
                                                       cur, pos - dr_pos_off, 0, 0, NULL);
                    tripi_spec_prefill_phase_pop_now(spf_prof, TRIPI_SPF_PHASE_DRAFTER_PRIMING);
                    ctx_pos0 += n_pend_aux + 1;
                    n_pend_aux = 0;
                }
                if (gen_rc != 0) { snprintf(st.finish_reason, sizeof(st.finish_reason), "error"); break; }
                prev_was_plain = true;
                if (hint_pld) tripi_pld_commit(hint_pld, &cur, 1);
                TriPiSpecPassKind plain_kind = (pend_aux_before > 0) ? TRIPI_SPEC_PASS_TRANSITION : sel_kind;
                int n_before_plain = n_out;
                bool plain_stop = spec_gate_plain_tail(&ec, eng, &st, &gp, yield_fn, yield_user, out, &n_out, &cur, &pos, nt,
                                                       (tripi_eng_now_sec() - t_pass0) * 1e3, &spec_econ, plain_kind);
                if (spf_prof && n_before_plain < 2 && n_out >= 2) {
                    tripi_spec_prefill_mark_token_emitted(spf_prof, 2, tripi_spec_prefill_now_ms());
                }
                if (!ec.stop_err && n_out > n_before_plain &&
                    gen_cite_lock_on_token(&cite_lock, eng, cur, n_out) != 0) {
                    gen_rc = -1;
                    snprintf(st.finish_reason, sizeof(st.finish_reason), "error");
                    break;
                }
                if (plain_stop) {
                    break;
                }
                continue;
            }

            bool resumed_after_plain = (prev_was_plain && n_pend_aux == 0);
            prev_was_plain = false;

            int32_t d_toks[16];
            double t_s0 = tripi_eng_now_sec();
            double d_ctx = 0.0, d_body = 0.0, d_head = 0.0, d_sel = 0.0;
            bool used_hint_pld = false;
            if (hint_pld && max_vd >= 2) {
                int got_p = tripi_pld_propose_l2_only(hint_pld, cur, max_vd, d_toks);
                if (got_p >= 2) {
                    if (n_pend_aux > 0) {
                        tripi_spec_prefill_phase_push_now(spf_prof, TRIPI_SPF_PHASE_DRAFTER_PRIMING);
                        int dr_catch_rc = tripi_drafter_step_linear(eng->drafter, aux_ver, n_pend_aux,
                                                                    ctx_pos0, cur, pos - dr_pos_off,
                                                                    0, 0, NULL);
                        tripi_spec_prefill_phase_pop_now(spf_prof, TRIPI_SPF_PHASE_DRAFTER_PRIMING);
                        if (dr_catch_rc < 0) {
                            gen_rc = -1;
                            snprintf(st.finish_reason, sizeof(st.finish_reason), "error");
                            break;
                        }
                        ctx_pos0 += n_pend_aux;
                        n_pend_aux = 0;
                    }
                    max_vd = got_p;
                    used_hint_pld = true;
                }
            }
            if (!used_hint_pld) {
                int got_d = tripi_drafter_step_linear_timed(
                    eng->drafter, n_pend_aux > 0 ? aux_ver : NULL, n_pend_aux,
                    ctx_pos0, cur, pos - dr_pos_off, max_vd, 1, d_toks,
                    spec_prof ? &d_ctx : NULL, spec_prof ? &d_body : NULL,
                    spec_prof ? &d_head : NULL, spec_prof ? &d_sel : NULL);
                if (got_d < 0) { gen_rc = -1; snprintf(st.finish_reason, sizeof(st.finish_reason), "error"); break; }
                if (got_d < max_vd) max_vd = got_d;
                ctx_pos0 += n_pend_aux;
                n_pend_aux = 0;
            }
            {
                double dt_dr = (tripi_eng_now_sec() - t_s0) * 1e3;
                ph_draft_ms += dt_dr;
                ph_eff_k = max_vd;
                if (spec_prof) {
                    p_draft_ms += dt_dr;
                    p_dr_ctx += d_ctx; p_dr_body += d_body; p_dr_head += d_head; p_dr_sel += d_sel;
                }
            }

            int32_t toks[17], g_ids[17];
            toks[0] = cur;
            for (int j = 0; j < max_vd; j++) toks[1 + j] = d_toks[j];
            int m_ver = 1 + max_vd;
            st.drafted += max_vd;
            p_m_sum += (uint64_t)m_ver;
            p_spec_passes++;

            /* Rec #5: confidence-gated lossless MoE routing mask (opt-in, caller-owned replay above authoritative head) */
            int keep_rows = m_ver;
            bool use_mask = false;
            if (mask_opt_in && mask_capable &&
                (eng->info.has_stream || mask_force) &&
                m_ver >= 3 && max_vd >= 2 &&
                tripi_spec_moe_mask_econ_admit(&mask_econ, m_ver)) {
                const float *dprobs = tripi_drafter_last_probs(eng->drafter);
                if (dprobs) {
                    float draft_logp[16];
                    bool probs_ok = true;
                    for (int j = 0; j < max_vd; j++) {
                        float pj = dprobs[j];
                        if (!isfinite(pj) || pj <= 0.0f || pj > 1.0f) { probs_ok = false; break; }
                        draft_logp[j] = logf(pj);
                    }
                    if (probs_ok) {
                        keep_rows = tripi_spec_moe_choose_keep_rows(draft_logp, max_vd, mask_log_thresh);
                        if (keep_rows >= 2 && keep_rows < m_ver) {
                            use_mask = true;
                        }
                    }
                }
            }

            bool mask_replayed = false;
            double t_v0 = 0.0;
            double masked_ms = 0.0, replay_ms = 0.0;
            if (eng->info.family == TRIPI_FAMILY_GEMMA4) {
                t_v0 = tripi_eng_now_sec();
                gen_g4_inval_cache(eng, TRIPI_G4_INVAL_ROLLBACK);
                if (det_penalized) {
                    gen_rc = tripi_gemma4_verify_batch_penalized(eng->gemma4_runner, toks, m_ver,
                                                                 gp.repeat_penalty, out, n_out,
                                                                 g_ids, aux_ver);
                } else {
                    gen_rc = tripi_gemma4_verify_batch(eng->gemma4_runner, toks, m_ver, g_ids, aux_ver, NULL);
                }
            } else if (eng->info.family == TRIPI_FAMILY_QWEN4) {
                double t_sn = tripi_eng_now_sec();
                tripi_v4_q4_snapshot_state(eng->v4_q4);
                t_v0 = tripi_eng_now_sec();
                {
                    double dt_sn = (t_v0 - t_sn) * 1e3;
                    ph_rollback_ms += dt_sn;
                    if (spec_prof) p_snap_ms += dt_sn;
                }
                tripi_v4_q4_set_next_verify_keep_rows(eng->v4_q4, use_mask ? keep_rows : 0);
                gen_apply_phase_threads(eng, TRIPI_PHASE_DECODE);
                tripi_v4_q4_verify_batch(eng->v4_q4, toks, m_ver, pos, g_ids, NULL);
                gen_rc = tripi_eng_check_backend_err(eng);
                masked_ms = (tripi_eng_now_sec() - t_v0) * 1e3;
                if (gen_rc == 0 && use_mask &&
                    spec_gids_valid(g_ids, keep_rows, eng->info.vocab) &&
                    tripi_spec_moe_prefix_survived(toks, g_ids, m_ver, keep_rows)) {
                    mask_replayed = true;
                    double t_rp0 = tripi_eng_now_sec();
                    tripi_v4_q4_restore_state(eng->v4_q4);
                    tripi_v4_q4_set_next_verify_keep_rows(eng->v4_q4, TRIPI_SPEC_MOE_KEEP_EXACT_REPLAY);
                    tripi_v4_q4_verify_batch(eng->v4_q4, toks, m_ver, pos, g_ids, NULL);
                    gen_rc = tripi_eng_check_backend_err(eng);
                    replay_ms = (tripi_eng_now_sec() - t_rp0) * 1e3;
                }
            } else {
                double t_sn = tripi_eng_now_sec();
                tripi_v4_moe_snapshot_state(eng->v4_moe);
                t_v0 = tripi_eng_now_sec();
                {
                    double dt_sn = (t_v0 - t_sn) * 1e3;
                    ph_rollback_ms += dt_sn;
                    if (spec_prof) p_snap_ms += dt_sn;
                }
                tripi_v4_moe_set_next_verify_keep_rows(eng->v4_moe, use_mask ? keep_rows : 0);
                gen_rc = tripi_eng_moe_verify_batch(eng, toks, m_ver, pos, g_ids, NULL);
                masked_ms = (tripi_eng_now_sec() - t_v0) * 1e3;
                if (gen_rc == 0 && use_mask &&
                    spec_gids_valid(g_ids, keep_rows, eng->info.vocab) &&
                    tripi_spec_moe_prefix_survived(toks, g_ids, m_ver, keep_rows)) {
                    mask_replayed = true;
                    double t_rp0 = tripi_eng_now_sec();
                    tripi_v4_moe_restore_state(eng->v4_moe);
                    tripi_v4_moe_set_next_verify_keep_rows(eng->v4_moe, TRIPI_SPEC_MOE_KEEP_EXACT_REPLAY);
                    gen_rc = tripi_eng_moe_verify_batch(eng, toks, m_ver, pos, g_ids, NULL);
                    replay_ms = (tripi_eng_now_sec() - t_rp0) * 1e3;
                }
            }
            double ver_ms_now = (tripi_eng_now_sec() - t_v0) * 1e3;
            ph_verify_ms += ver_ms_now;
            if (spec_prof) p_ver_ms += ver_ms_now;
            int n_gids_check = (use_mask && !mask_replayed) ? keep_rows : m_ver;
            if (gen_rc != 0 || !spec_gids_valid(g_ids, n_gids_check, eng->info.vocab)) {
                if (gen_rc == 0) gen_rc = -1;
                snprintf(st.finish_reason, sizeof(st.finish_reason), "error");
                break;
            }
            if (mask_opt_in && mask_capable && m_ver >= 3) {
                if (use_mask) {
                    tripi_spec_moe_mask_econ_observe_masked(&mask_econ, m_ver, masked_ms,
                                                            mask_replayed ? 1 : 0, replay_ms);
                } else {
                    tripi_spec_moe_mask_econ_observe_full(&mask_econ, m_ver, ver_ms_now);
                }
            }

            int a = 1;
            while (a < m_ver && toks[a] == g_ids[a - 1]) a++;

            int a_commit = a;
            bool hit_stop = false;
            bool cite_lock_cut = false;
            for (int j = 1; j < a; j++) {
                if (n_out + j >= gp.max_new || tripi_tok_is_eos(eng->tok, toks[j])) {
                    a_commit = j + 1;
                    hit_stop = true;
                    break;
                }
            }
            if (cite_lock.active && !cite_lock.state.done && a_commit > 1) {
                int cut_j = gen_cite_lock_probe_verify_cut(&cite_lock, toks, a_commit, n_out);
                if (cut_j > 0 && cut_j < a_commit) {
                    a_commit = cut_j;
                    hit_stop = false;
                    cite_lock_cut = true;
                }
            }
            if (spec_prof) {
                if (a_commit >= m_ver) { p_full_acc_n++; p_full_acc_ver_ms += ver_ms_now; }
                else                   { p_part_acc_n++; p_part_acc_ver_ms += ver_ms_now; }
            }

            double t_a0 = spec_prof ? tripi_eng_now_sec() : 0.0;
            double t_c0 = 0.0;
            if (eng->info.family == TRIPI_FAMILY_QWEN4) {
                tripi_v4_q4_get_aux(eng->v4_q4, aux_ver, a_commit);
                t_c0 = tripi_eng_now_sec();
                if (spec_prof) p_aux_ms += (t_c0 - t_a0) * 1e3;
                tripi_v4_q4_commit_spec_state(eng->v4_q4, toks, pos, a_commit, m_ver);
            } else if (eng->info.family != TRIPI_FAMILY_GEMMA4) {
                tripi_v4_moe_get_aux(eng->v4_moe, aux_ver, a_commit);
                t_c0 = tripi_eng_now_sec();
                if (spec_prof) p_aux_ms += (t_c0 - t_a0) * 1e3;
                tripi_v4_moe_commit_spec_state(eng->v4_moe, toks, pos, a_commit, m_ver);
            }
            if (eng->info.family != TRIPI_FAMILY_GEMMA4) {
                double dt_cm = (tripi_eng_now_sec() - t_c0) * 1e3;
                ph_rollback_ms += dt_cm;
                if (spec_prof) p_commit_ms += dt_cm;
            }
            int rows_verified = m_ver;
            int state_committed = a_commit;
            (void)rows_verified;
            n_pend_aux = state_committed;
            st.passes++;
            double pass_ms = (tripi_eng_now_sec() - t_pass0) * 1e3;

            double t_e0 = spec_prof ? tripi_eng_now_sec() : 0.0;
            int n_before = n_out;
            bool term = emit_spec_accepted(&ec, eng->tok, toks + 1, state_committed - 1, out, &n_out, gp.max_new);
            int n_acc_emitted = n_out - n_before;
            int g4_commit = term ? (1 + n_acc_emitted) : state_committed;
            if (hint_pld) {
                tripi_pld_commit(hint_pld, toks,
                                 (eng->info.family == TRIPI_FAMILY_GEMMA4) ? g4_commit : state_committed);
            }
            if (eng->info.family == TRIPI_FAMILY_GEMMA4) {
                t_c0 = tripi_eng_now_sec();
                tripi_spec_prefill_phase_push_now(spf_prof, TRIPI_SPF_PHASE_ROLLBACK);
                tripi_gemma4_commit_pos(eng->gemma4_runner, g4_commit);
                tripi_spec_prefill_phase_pop_now(spf_prof, TRIPI_SPF_PHASE_ROLLBACK);
                gen_g4_inval_cache(eng, TRIPI_G4_INVAL_ROLLBACK);
                double dt_cm = (tripi_eng_now_sec() - t_c0) * 1e3;
                ph_rollback_ms += dt_cm;
                pass_ms += dt_cm;
                if (spec_prof) p_commit_ms += dt_cm;
            }
            for (int ci = 0; ci < n_acc_emitted && gen_rc == 0; ci++) {
                if (gen_cite_lock_on_token(&cite_lock, eng, toks[1 + ci], n_before + 1 + ci) != 0) {
                    gen_rc = -1;
                    snprintf(st.finish_reason, sizeof(st.finish_reason), "error");
                }
            }
            if (gen_rc != 0) {
                pos += (eng->info.family == TRIPI_FAMILY_GEMMA4) ? g4_commit : state_committed;
                break;
            }
            if (!term && !hit_stop && n_out < gp.max_new) {
                int32_t bonus = g_ids[state_committed - 1];
                out[n_out++] = bonus;
                if (emit_token(&ec, eng->tok, bonus)) term = true;
                cur = bonus;
                if (!ec.stop_err && gen_cite_lock_on_token(&cite_lock, eng, bonus, n_out) != 0) {
                    gen_rc = -1;
                    snprintf(st.finish_reason, sizeof(st.finish_reason), "error");
                    pos += (eng->info.family == TRIPI_FAMILY_GEMMA4) ? g4_commit : state_committed;
                    break;
                }
            } else {
                cur = (n_acc_emitted > 0) ? toks[n_acc_emitted] : toks[0];
                if (hit_stop) term = true;
            }
            if (spf_prof && n_before < 2 && n_out >= 2) {
                tripi_spec_prefill_mark_token_emitted(spf_prof, 2, tripi_spec_prefill_now_ms());
            }
            if (spec_prof) p_emit_ms += (tripi_eng_now_sec() - t_e0) * 1e3;
            int tokens_emitted = n_out - n_before;
            int drafts_accepted = n_acc_emitted;
            record_spec_accept(&st, drafts_accepted, used_hint_pld ? 2 : 0, true);
            if (spec_gate) {
                bool truncated = (max_vd < step_k) || hit_stop || term || cite_lock_cut ||
                                 (tokens_emitted < state_committed);
                if (spec_econ.adaptive_k) {
                    TriPiSpecPassKind pk = truncated ? TRIPI_SPEC_PASS_TRUNCATED
                                         : (sel_kind == TRIPI_SPEC_PASS_WARMUP ? TRIPI_SPEC_PASS_WARMUP
                                         : (resumed_after_plain ? TRIPI_SPEC_PASS_TRANSITION : sel_kind));
                    if (max_vd == step_k || truncated) {
                        tripi_spec_econ_note_width_pass_ex(&spec_econ, step_k, pass_ms,
                                                           tokens_emitted, drafts_accepted, pk);
                    }
                    ph_eff_k = max_vd;
                } else if (!truncated && tokens_emitted > 0) {
                    tripi_spec_econ_note_pass(&spec_econ, pass_ms, tokens_emitted);
                    tripi_spec_econ_judge(&spec_econ);
                }
            }
            record_pass(&ec, (tripi_eng_now_sec() - t_pass0) * 1e3, (double)tokens_emitted);
            pos += (eng->info.family == TRIPI_FAMILY_GEMMA4) ? g4_commit : state_committed;
            if (term) {
                snprintf(st.finish_reason, sizeof(st.finish_reason), ec.cancelled ? "cancelled" : "stop");
                break;
            }
            if (yield_fn && ec.sdec->pending_len == 0 && n_out < gp.max_new && pos < eng->info.tmax &&
                yield_fn(yield_user)) {
                snprintf(st.finish_reason, sizeof(st.finish_reason), "yield");
                break;
            }
        }
        if (spec_prof && p_spec_passes > 0) {
            double loop_ms = (tripi_eng_now_sec() - t_dec0) * 1e3;
            double accounted = p_draft_ms + p_snap_ms + p_ver_ms + p_aux_ms + p_commit_ms + p_emit_ms + p_tail_ms;
            double avg_m = (double)p_m_sum / (double)p_spec_passes;
            fprintf(stderr,
                "[spec_prof] B=%d sa=%d cap=%d req_k=%d eff_k=%d spec_passes=%d total_passes=%d avg_M=%.2f "
                "loop=%.1fms (draft=%.1f [ctx=%.1f body=%.1f head=%.1f sel=%.1f] snap=%.1f verify=%.1f "
                "aux=%.1f commit=%.1f emit=%.1f tail=%.1f uncov=%.1f) full_acc=%d(ver=%.1fms/p) part_acc=%d(ver=%.1fms/p)\n",
                di.B, di.sample_from_anchor, dr_cap, gp.drafter_k, eff_k, p_spec_passes, st.passes, avg_m,
                loop_ms, p_draft_ms, p_dr_ctx, p_dr_body, p_dr_head, p_dr_sel,
                p_snap_ms, p_ver_ms, p_aux_ms, p_commit_ms, p_emit_ms, p_tail_ms, loop_ms - accounted,
                p_full_acc_n, p_full_acc_n ? (p_full_acc_ver_ms / p_full_acc_n) : 0.0,
                p_part_acc_n, p_part_acc_n ? (p_part_acc_ver_ms / p_part_acc_n) : 0.0);
            if (eng->info.family == TRIPI_FAMILY_MOE) {
                TriPiV4MoeProf mp1;
                tripi_v4_moe_get_prof(eng->v4_moe, &mp1);
                uint64_t dl = mp1.layers_exec - mp0.layers_exec;
                uint64_t du = mp1.unique_experts_sum - mp0.unique_experts_sum;
                uint64_t dt = mp1.tokens_exec - mp0.tokens_exec;
                uint64_t db = mp1.expert_bytes_sum - mp0.expert_bytes_sum;
                double avg_u = dl ? ((double)du / (double)dl) : 0.0;
                double rows_per_e = (du && eng->info.TOPK > 0) ? ((double)dt * (double)eng->info.TOPK * ((double)dl / (double)(mp1.calls - mp0.calls ? mp1.calls - mp0.calls : 1)) / (double)du) : 0.0;
                (void)rows_per_e;
                double avg_rpe = (avg_u > 0.0 && eng->info.TOPK > 0) ? (avg_m * (double)eng->info.TOPK / avg_u) : 0.0;
                fprintf(stderr,
                    "[spec_prof_moe] calls=%llu layers=%llu avg_distinct_exp/layer=%.2f/%d avg_rows/exp=%.2f "
                    "exp_mb/pass=%.1f ver_body=%.1fms ver_head=%.1fms commit(full=%llu fast_replay=%llu fallback=%llu)\n",
                    (unsigned long long)(mp1.calls - mp0.calls),
                    (unsigned long long)dl, avg_u, eng->info.NE, avg_rpe,
                    (double)db / (1024.0 * 1024.0 * (double)p_spec_passes),
                    (mp1.verify_body_s - mp0.verify_body_s) * 1e3,
                    (mp1.verify_head_s - mp0.verify_head_s) * 1e3,
                    (unsigned long long)(mp1.commit_full_accept - mp0.commit_full_accept),
                    (unsigned long long)(mp1.commit_fast_replay - mp0.commit_fast_replay),
                    (unsigned long long)(mp1.commit_full_fallback - mp0.commit_full_fallback));
            }
        }
        if (hint_pld) {
            tripi_pld_end_request(hint_pld);
            tripi_pld_destroy(hint_pld);
        }
        free(aux_ver);
    } else if (!stopped && !use_drafter && use_hint_pld_allowed &&
               eng->info.family == TRIPI_FAMILY_GEMMA4 && eng->gemma4_runner &&
               handoff_opt && handoff_opt->literal_hint_ids && handoff_opt->literal_hint_len > 0 &&
               tripi_gemma4_has_fused_topk(eng->gemma4_runner)) {
        /* Standalone KV-grounded L2 literal-hint speculative decode for Gemma-4 without a drafter. */
        TriPiPld *hint_pld = tripi_pld_create(2, 12, 2);
        if (hint_pld) {
            int32_t hi = 0;
            while (hi < handoff_opt->literal_hint_len) {
                while (hi < handoff_opt->literal_hint_len && handoff_opt->literal_hint_ids[hi] < 0) hi++;
                int32_t hstart = hi;
                while (hi < handoff_opt->literal_hint_len && handoff_opt->literal_hint_ids[hi] >= 0) hi++;
                int32_t hlen = hi - hstart;
                if (hlen >= 2) {
                    /* Request-local hint_pld is never shared across requests and is destroyed on exit;
                     * pass is_private=false so blocks index into this request's snapshot while
                     * tripi_pld_begin_request_ex(..., true) scrubs L1 history on end_request. */
                    (void)tripi_pld_add_corpus_block(hint_pld, handoff_opt->literal_hint_ids + hstart, hlen);
                }
            }
            tripi_pld_begin_request_ex(hint_pld, true);
            tripi_pld_prefill(hint_pld, prompt_ids, n_prompt, 0);
        }
        int base_k = (gp.pld_k > 0 && gp.pld_k <= 8) ? gp.pld_k : 3;
        TriPiSpecEcon *econ = &spec_econ;
        while (gen_rc == 0 && n_out < gp.max_new && pos < eng->info.tmax) {
            double t_pass0 = tripi_eng_now_sec();
            int rem = gp.max_new - n_out;
            int max_d = eng->info.tmax - pos - 1;
            if (max_d > base_k) max_d = base_k;
            if (max_d > rem - 1) max_d = rem - 1;
            int32_t d_toks[16];
            int kd = 0;
            if (hint_pld && !tripi_spec_econ_should_skip(econ) && max_d >= 2) {
                double t_dr0 = tripi_eng_now_sec();
                kd = tripi_pld_propose_l2_only(hint_pld, cur, max_d, d_toks);
                ph_draft_ms += (tripi_eng_now_sec() - t_dr0) * 1e3;
                if (kd > 0) ph_eff_k = kd;
            }
            if (kd < 2) {
                if (hint_pld) tripi_pld_commit(hint_pld, &cur, 1);
                double ts0 = tripi_eng_now_sec();
                int32_t nt = -1;
                gen_g4_inval_cache(eng, TRIPI_G4_INVAL_NON_LOGITS);
                if (det_penalized) {
                    gen_rc = tripi_gemma4_step_penalized(eng->gemma4_runner, cur, false, NULL,
                                                         gp.repeat_penalty, out, n_out, &nt);
                } else {
                    gen_rc = tripi_gemma4_step(eng->gemma4_runner, cur, false, NULL, NULL, &nt);
                }
                if (gen_rc != 0) { snprintf(st.finish_reason, sizeof(st.finish_reason), "error"); break; }
                double step_ms = (tripi_eng_now_sec() - ts0) * 1e3;
                double plain_ms = (tripi_eng_now_sec() - t_pass0) * 1e3;
                ph_verify_ms += step_ms;
                cur = nt;
                out[n_out++] = cur;
                pos++;
                st.passes++;
                record_pass(&ec, plain_ms, 1.0);
                bool term = emit_token(&ec, eng->tok, cur);
                if (!ec.stop_err && gen_cite_lock_on_token(&cite_lock, eng, cur, n_out) != 0) {
                    gen_rc = -1;
                    snprintf(st.finish_reason, sizeof(st.finish_reason), "error");
                    break;
                }
                if (!term) {
                    tripi_spec_econ_note_plain(econ, plain_ms);
                } else {
                    econ->plain_steps_since_probe++;
                    snprintf(st.finish_reason, sizeof(st.finish_reason), ec.cancelled ? "cancelled" : "stop");
                    break;
                }
                if (yield_fn && ec.sdec->pending_len == 0 && n_out < gp.max_new && pos < eng->info.tmax &&
                    yield_fn(yield_user)) {
                    snprintf(st.finish_reason, sizeof(st.finish_reason), "yield");
                    break;
                }
                continue;
            }
            int32_t toks[17], g_ids[17];
            toks[0] = cur;
            for (int j = 0; j < kd; j++) toks[1 + j] = d_toks[j];
            int m_ver = 1 + kd;
            st.drafted += kd;
            double t_v0 = tripi_eng_now_sec();
            gen_g4_inval_cache(eng, TRIPI_G4_INVAL_NON_LOGITS);
            if (det_penalized) {
                gen_rc = tripi_gemma4_verify_batch_penalized(eng->gemma4_runner, toks, m_ver,
                                                             gp.repeat_penalty, out, n_out, g_ids, NULL);
            } else {
                gen_rc = tripi_gemma4_verify_batch(eng->gemma4_runner, toks, m_ver, g_ids, NULL, NULL);
            }
            ph_verify_ms += (tripi_eng_now_sec() - t_v0) * 1e3;
            if (gen_rc != 0 || !spec_gids_valid(g_ids, m_ver, eng->info.vocab)) {
                if (gen_rc == 0) gen_rc = -1;
                snprintf(st.finish_reason, sizeof(st.finish_reason), "error");
                break;
            }
            int a = 1;
            while (a < m_ver && toks[a] == g_ids[a - 1]) a++;
            int a_commit = a;
            bool hit_stop = false;
            bool cite_lock_cut = false;
            for (int j = 1; j < a; j++) {
                if (n_out + j >= gp.max_new || tripi_tok_is_eos(eng->tok, toks[j])) {
                    a_commit = j + 1;
                    hit_stop = true;
                    break;
                }
            }
            if (cite_lock.active && !cite_lock.state.done && a_commit > 1) {
                int cut_j = gen_cite_lock_probe_verify_cut(&cite_lock, toks, a_commit, n_out);
                if (cut_j > 0 && cut_j < a_commit) {
                    a_commit = cut_j;
                    hit_stop = false;
                    cite_lock_cut = true;
                }
            }
            int n_before = n_out;
            bool term = emit_spec_accepted(&ec, eng->tok, toks + 1, a_commit - 1, out, &n_out, gp.max_new);
            int n_acc_emitted = n_out - n_before;
            int g4_commit = term ? (1 + n_acc_emitted) : a_commit;
            if (hint_pld) tripi_pld_commit(hint_pld, toks, g4_commit);
            double t_c0 = tripi_eng_now_sec();
            tripi_gemma4_commit_pos(eng->gemma4_runner, g4_commit);
            gen_g4_inval_cache(eng, TRIPI_G4_INVAL_ROLLBACK);
            ph_rollback_ms += (tripi_eng_now_sec() - t_c0) * 1e3;
            for (int ci = 0; ci < n_acc_emitted && gen_rc == 0; ci++) {
                if (gen_cite_lock_on_token(&cite_lock, eng, toks[1 + ci], n_before + 1 + ci) != 0) {
                    gen_rc = -1;
                    snprintf(st.finish_reason, sizeof(st.finish_reason), "error");
                }
            }
            if (gen_rc != 0) {
                pos += g4_commit;
                break;
            }
            if (!term && !hit_stop && n_out < gp.max_new) {
                int32_t bonus = g_ids[a_commit - 1];
                out[n_out++] = bonus;
                if (emit_token(&ec, eng->tok, bonus)) term = true;
                cur = bonus;
                if (!ec.stop_err && gen_cite_lock_on_token(&cite_lock, eng, bonus, n_out) != 0) {
                    gen_rc = -1;
                    snprintf(st.finish_reason, sizeof(st.finish_reason), "error");
                    pos += g4_commit;
                    break;
                }
            } else {
                cur = (n_acc_emitted > 0) ? toks[n_acc_emitted] : toks[0];
                if (hit_stop) term = true;
            }
            int tokens_emitted = n_out - n_before;
            record_spec_accept(&st, n_acc_emitted, 2, false);
            st.passes++;
            double pass_ms = (tripi_eng_now_sec() - t_pass0) * 1e3;
            bool truncated = hit_stop || term || cite_lock_cut || (tokens_emitted < a_commit);
            if (!truncated && tokens_emitted > 0) {
                TriPiSpecEconVerdict verdict = tripi_spec_econ_note_pass(econ, pass_ms, tokens_emitted);
                if (econ->zero_streak >= 2 || verdict == TRIPI_SPEC_ECON_LOSS) {
                    tripi_spec_econ_open_window(econ, 8);
                }
            }
            record_pass(&ec, pass_ms, (double)tokens_emitted);
            pos += g4_commit;
            if (term) {
                snprintf(st.finish_reason, sizeof(st.finish_reason), ec.cancelled ? "cancelled" : "stop");
                break;
            }
            if (yield_fn && ec.sdec->pending_len == 0 && n_out < gp.max_new && pos < eng->info.tmax &&
                yield_fn(yield_user)) {
                snprintf(st.finish_reason, sizeof(st.finish_reason), "yield");
                break;
            }
        }
        if (hint_pld) {
            tripi_pld_end_request(hint_pld);
            tripi_pld_destroy(hint_pld);
        }
    } else if (!stopped && use_q4_mtp) {
        /* Native C Qwen4 Hybrid (L1/L2 PLD -> MTP blk.40) Speculative Decode (zero-alloc scratch) */
        int D = eng->HC * eng->info.H;
        float *h_cur  = eng->spec_h0;
        float *h_next = eng->spec_h1;
        float *h_in   = eng->spec_h2;
        float *h_mf   = eng->spec_h3;
        memcpy(h_cur, eng->h_nextn_buf, (size_t)D * sizeof(float));
        int eff_k_mtp = (gp.mtp_k > 0 && gp.mtp_k <= 15) ? gp.mtp_k : 3;
        int eff_k_pld = (gp.pld_k > 0 && gp.pld_k <= 15) ? gp.pld_k : 6;
        int mtp_r1 = (gp.draft_vocab > 0 && gp.draft_vocab < eng->info.vocab) ? gp.draft_vocab : eng->info.vocab;
        const bool mtp_conf_prof = tripi_mtp_conf_prof_enabled() != 0;
        const bool mtp_mask_opt_in = tripi_spec_moe_mask_mtp_enabled() != 0;
        const bool mtp_mask_force = tripi_spec_moe_mask_forced() != 0;
        const float mtp_mask_log_thresh = tripi_spec_moe_mask_log_threshold();
        const int mtp_vocab_regime = tripi_mtp_conf_vocab_regime(mtp_r1, eng->info.vocab);
        TriPiMtpConfCalib mtp_calib;
        tripi_mtp_conf_calib_init(&mtp_calib);
        TriPiSpecMoeMaskEcon mtp_mask_econ;
        tripi_spec_moe_mask_econ_init(&mtp_mask_econ);
        if (gp.mtp_k <= 0 && spec_adaptive_k) {
            spec_init_adaptive_widths(&spec_econ, eng, &gp, 2, false,
                                      4, eff_k_mtp, true,
                                      &spec_prior_key, &has_spec_prior_key);
        }

        while (n_out < gp.max_new && pos < eng->info.tmax) {
            double t_pass0 = tripi_eng_now_sec();
            int rem = gp.max_new - n_out;
            int max_vd = eng->info.tmax - pos - 1;
            if (max_vd > 15) max_vd = 15;
            if (max_vd <= 0) {
                if (use_pld && eng->pld) tripi_pld_commit(eng->pld, &cur, 1);
                int32_t nt = -1;
                gen_rc = tripi_engine_step_ex(eng, cur, pos, eng->h_buf, &nt);
                if (gen_rc != 0) { snprintf(st.finish_reason, sizeof(st.finish_reason), "error"); break; }
                cur = nt;
                out[n_out++] = cur;
                pos++;
                st.passes++;
                record_pass(&ec, (tripi_eng_now_sec() - t_pass0) * 1e3, 1.0);
                if (emit_token(&ec, eng->tok, cur)) {
                    snprintf(st.finish_reason, sizeof(st.finish_reason), ec.cancelled ? "cancelled" : "stop");
                }
                break;
            }

            int step_k = eff_k_mtp;
            bool run_plain = false;
            TriPiSpecPassKind sel_kind = TRIPI_SPEC_PASS_STEADY;
            if (spec_gate) {
                if (spec_econ.adaptive_k) {
                    int sel_k = tripi_spec_econ_select_k_ex(&spec_econ, &sel_kind);
                    if (sel_k <= 0) run_plain = true;
                    else            step_k = sel_k;
                } else {
                    run_plain = tripi_spec_econ_gate_plain(&spec_econ);
                }
            }

            /* W1 auto-gate / adaptive width k=0: timed calibration or plain step. */
            if (run_plain) {
                if (use_pld && eng->pld) tripi_pld_commit(eng->pld, &cur, 1);
                /* MTP catch-up: commit (cur, h_cur) into the MTP KV at pos-1 (what a PLD-drafted pass does
                 * here and what the first MTP draft step would have written), then advance h_cur. */
                tripi_v4_q4_mtp_feed_batch(eng->v4_q4, &cur, h_cur, 1, pos - 1);
                int32_t nt = -1;
                gen_rc = tripi_engine_step_ex(eng, cur, pos, eng->h_buf, &nt);
                if (gen_rc != 0) { snprintf(st.finish_reason, sizeof(st.finish_reason), "error"); break; }
                tripi_v4_q4_get_h_nextn(eng->v4_q4, 0, h_cur);
                if (spec_gate_plain_tail(&ec, eng, &st, &gp, yield_fn, yield_user, out, &n_out, &cur, &pos, nt,
                                         (tripi_eng_now_sec() - t_pass0) * 1e3, &spec_econ, sel_kind)) {
                    break;
                }
                continue;
            }

            int32_t d_toks[16];
            int kd = 0;
            int pld_src = 0;
            double t_dr0 = tripi_eng_now_sec();
            if (use_pld && eng->pld && (!spec_gate || tripi_spec_econ_allow_pld(&spec_econ))) {
                int p_lim = eff_k_pld;
                if (rem < p_lim) p_lim = rem;
                if (max_vd < p_lim) p_lim = max_vd;
                kd = tripi_pld_propose(eng->pld, cur, p_lim, d_toks, &pld_src);
                if (kd > 0) {
                    tripi_v4_q4_mtp_feed_batch(eng->v4_q4, &cur, h_cur, 1, pos - 1);
                    if (spec_gate && spec_econ.adaptive_k) tripi_spec_econ_note_pld_skip(&spec_econ);
                }
            }
            float mtp_margins[16];
            bool mtp_has_margins = false;
            bool mtp_gpu_head_used = false;
            if (kd == 0) {
                kd = step_k;
                if (rem < kd) kd = rem;
                if (max_vd < kd) kd = max_vd;
                int32_t dt = cur;
                memcpy(h_in, h_cur, (size_t)D * sizeof(float));
                gen_apply_phase_threads(eng, TRIPI_PHASE_DECODE);
                for (int j = 0; j < kd; j++) {
                    int32_t pred;
                    mtp_margins[j] = NAN;
                    if (eng->gpu_head.active && mtp_r1 >= eng->info.vocab) {
                        mtp_gpu_head_used = true;
                        tripi_v4_q4_mtp_step(eng->v4_q4, dt, pos - 1 + j, h_in, h_next, h_mf, 0, -1, NULL);
                        pred = tripi_eng_run_q4_head(eng, h_mf);
                    } else if (mtp_conf_prof || mtp_mask_opt_in) {
                        pred = tripi_v4_q4_mtp_step_ex(eng->v4_q4, dt, pos - 1 + j, h_in, h_next, NULL, 0, mtp_r1, NULL, &mtp_margins[j]);
                    } else {
                        pred = tripi_v4_q4_mtp_step(eng->v4_q4, dt, pos - 1 + j, h_in, h_next, NULL, 0, mtp_r1, NULL);
                    }
                    d_toks[j] = pred;
                    dt = pred;
                    memcpy(h_in, h_next, (size_t)D * sizeof(float));
                }
                if (mtp_conf_prof || mtp_mask_opt_in) {
                    if (mtp_gpu_head_used) mtp_calib.gpu_head_skipped++;
                    else if (kd > 0)       mtp_has_margins = true;
                }
            }
            ph_draft_ms += (tripi_eng_now_sec() - t_dr0) * 1e3;
            ph_eff_k = kd;

            int32_t toks[17];
            toks[0] = cur;
            for (int j = 0; j < kd; j++) toks[1 + j] = d_toks[j];
            int m_ver = 1 + kd;
            st.drafted += kd;

            const bool mtp_ver_uses_gpu_head = (eng->gpu_head.active && !eng->gpu_head_faulted &&
                                                eng->w2_dec_allow_gpu != 0 && m_ver <= 8);
            int mtp_keep_rows = m_ver;
            bool use_mtp_mask = false;
            if (mtp_mask_opt_in && !mtp_gpu_head_used && !mtp_ver_uses_gpu_head &&
                mtp_has_margins && pld_src == 0 && eng->info.NE > 0 &&
                (eng->info.has_stream || mtp_mask_force) &&
                m_ver >= 3 && kd >= 2 &&
                tripi_spec_moe_mask_econ_admit(&mtp_mask_econ, m_ver)) {
                mtp_keep_rows = tripi_mtp_conf_choose_keep_rows(&mtp_calib, mtp_vocab_regime, 0,
                                                                mtp_margins, kd, mtp_mask_log_thresh);
                if (mtp_keep_rows >= 2 && mtp_keep_rows < m_ver) {
                    use_mtp_mask = true;
                }
            }
            bool mtp_mask_replayed = false;
            double mtp_masked_ms = 0.0, mtp_replay_ms = 0.0;

            int32_t g_ids[17];
            double t_sn0 = tripi_eng_now_sec();
            tripi_v4_q4_snapshot_state(eng->v4_q4);
            double t_vr0 = tripi_eng_now_sec();
            ph_rollback_ms += (t_vr0 - t_sn0) * 1e3;
            tripi_v4_q4_set_next_verify_keep_rows(eng->v4_q4, use_mtp_mask ? mtp_keep_rows : 0);
            gen_apply_phase_threads(eng, TRIPI_PHASE_DECODE);
            if (mtp_ver_uses_gpu_head) {
                float h_all[8 * 4096];
                tripi_v4_q4_verify_batch(eng->v4_q4, toks, m_ver, pos, NULL, h_all);
                gen_rc = tripi_eng_check_backend_err(eng);
                if (gen_rc != 0) {
                    ph_verify_ms += (tripi_eng_now_sec() - t_vr0) * 1e3;
                    snprintf(st.finish_reason, sizeof(st.finish_reason), "error");
                    break;
                }
                eng->gpu_head.head_launch(h_all, NULL, 0.0f, m_ver);
                float cval[8], gmax[8], cmax[8];
                int32_t cid[8], gid[8], cidl[8];
                double gms = 0, cms = 0;
                for (int i = 0; i < m_ver; i++) {
                    cval[i] = -3.4e38f; cid[i] = -1;
                    gmax[i] = -3.4e38f; gid[i] = -1;
                }
                if (eng->gpu_head.cpu_r0 < eng->gpu_head.cpu_r1) {
                    tripi_v4_q4_head_batch_slice(eng->v4_q4, h_all, m_ver, eng->gpu_head.cpu_r0, eng->gpu_head.cpu_r1, cval, cid);
                }
                eng->gpu_head.head_wait(m_ver, gmax, gid, cmax, cidl, &gms, &cms);
                bool gpu_failed = false;
                for (int i = 0; i < m_ver; i++) {
                    if (gid[i] < 0) { gpu_failed = true; break; }
                }
                if (gpu_failed) {
                    eng->gpu_head_faulted = true;
                    float full_val[8];
                    int32_t full_id[8];
                    tripi_v4_q4_head_batch_slice(eng->v4_q4, h_all, m_ver, 0, eng->info.vocab, full_val, full_id);
                    for (int i = 0; i < m_ver; i++) g_ids[i] = full_id[i];
                } else {
                    for (int i = 0; i < m_ver; i++) g_ids[i] = (cid[i] < 0 || gmax[i] > cval[i]) ? gid[i] : cid[i];
                }
            } else {
                tripi_v4_q4_verify_batch(eng->v4_q4, toks, m_ver, pos, g_ids, NULL);
                gen_rc = tripi_eng_check_backend_err(eng);
                mtp_masked_ms = (tripi_eng_now_sec() - t_vr0) * 1e3;
                if (gen_rc == 0 && use_mtp_mask &&
                    spec_gids_valid(g_ids, mtp_keep_rows, eng->info.vocab) &&
                    tripi_spec_moe_prefix_survived(toks, g_ids, m_ver, mtp_keep_rows)) {
                    mtp_mask_replayed = true;
                    double t_rp0 = tripi_eng_now_sec();
                    tripi_v4_q4_restore_state(eng->v4_q4);
                    tripi_v4_q4_set_next_verify_keep_rows(eng->v4_q4, TRIPI_SPEC_MOE_KEEP_EXACT_REPLAY);
                    tripi_v4_q4_verify_batch(eng->v4_q4, toks, m_ver, pos, g_ids, NULL);
                    gen_rc = tripi_eng_check_backend_err(eng);
                    mtp_replay_ms = (tripi_eng_now_sec() - t_rp0) * 1e3;
                }
            }
            double mtp_ver_ms = (tripi_eng_now_sec() - t_vr0) * 1e3;
            ph_verify_ms += mtp_ver_ms;
            int mtp_gids_check = (use_mtp_mask && !mtp_mask_replayed) ? mtp_keep_rows : m_ver;
            if (gen_rc != 0 || !spec_gids_valid(g_ids, mtp_gids_check, eng->info.vocab)) {
                if (gen_rc == 0) gen_rc = -1;
                snprintf(st.finish_reason, sizeof(st.finish_reason), "error");
                break;
            }
            if (mtp_mask_opt_in && !mtp_ver_uses_gpu_head && m_ver >= 3) {
                if (use_mtp_mask) {
                    tripi_spec_moe_mask_econ_observe_masked(&mtp_mask_econ, m_ver, mtp_masked_ms,
                                                            mtp_mask_replayed ? 1 : 0, mtp_replay_ms);
                } else {
                    tripi_spec_moe_mask_econ_observe_full(&mtp_mask_econ, m_ver, mtp_ver_ms);
                }
            }

            int a = 1;
            while (a < m_ver && toks[a] == g_ids[a - 1]) a++;

            if (mtp_has_margins && pld_src == 0 && (mtp_conf_prof || mtp_mask_opt_in)) {
                int obs_lim = (a - 1 < kd) ? a : kd;
                for (int j = 0; j < obs_lim; j++) {
                    tripi_mtp_conf_observe(&mtp_calib, mtp_vocab_regime, j,
                                           mtp_margins[j], (j < a - 1) ? 1 : 0);
                }
            }

            /* Check early stop within accepted draft tokens (distinguish EOS from max_new budget!) */
            int a_commit = a;
            bool hit_eos = false;
            bool hit_max = false;
            for (int j = 1; j < a; j++) {
                if (tripi_tok_is_eos(eng->tok, toks[j])) {
                    a_commit = j + 1;
                    hit_eos = true;
                    break;
                }
                if (n_out + j >= gp.max_new) {
                    a_commit = j + 1;
                    hit_max = true;
                    break;
                }
            }

            double t_cm0 = tripi_eng_now_sec();
            tripi_v4_q4_get_h_nextn(eng->v4_q4, a_commit - 1, h_cur);
            if (a_commit > 1) {
                tripi_v4_q4_mtp_feed_batch(eng->v4_q4, toks + 1, NULL, a_commit - 1, pos);
            }
            tripi_v4_q4_commit_spec_state(eng->v4_q4, toks, pos, a_commit, m_ver);
            if (use_pld && eng->pld) tripi_pld_commit(eng->pld, toks, a_commit);
            ph_rollback_ms += (tripi_eng_now_sec() - t_cm0) * 1e3;

            int rows_verified = m_ver;
            int state_committed = a_commit;
            (void)rows_verified;
            st.passes++;
            double pass_ms = (tripi_eng_now_sec() - t_pass0) * 1e3;

            int n_before = n_out;
            bool term = emit_spec_accepted(&ec, eng->tok, toks + 1, state_committed - 1, out, &n_out, gp.max_new);
            int n_acc_emitted = n_out - n_before;
            if (!term && !hit_eos && !hit_max && n_out < gp.max_new) {
                int32_t bonus = g_ids[state_committed - 1];
                out[n_out++] = bonus;
                if (emit_token(&ec, eng->tok, bonus)) term = true;
                cur = bonus;
            } else {
                cur = (n_acc_emitted > 0) ? toks[n_acc_emitted] : toks[0];
                if (hit_eos) term = true;
            }
            int tokens_emitted = n_out - n_before;
            int drafts_accepted = n_acc_emitted;
            record_spec_accept(&st, drafts_accepted, pld_src, true);
            if (spec_gate) {
                bool truncated = (pld_src == 0 && kd < step_k) || hit_eos || hit_max || term ||
                                 (tokens_emitted < state_committed);
                if (spec_econ.adaptive_k) {
                    if (pld_src == 0 && (kd == step_k || truncated)) {
                        tripi_spec_econ_note_width_pass_ex(&spec_econ, step_k, pass_ms,
                                                           tokens_emitted, drafts_accepted,
                                                           truncated ? TRIPI_SPEC_PASS_TRUNCATED : sel_kind);
                    }
                    ph_eff_k = kd;
                } else if (!truncated && tokens_emitted > 0) {
                    tripi_spec_econ_note_pass(&spec_econ, pass_ms, tokens_emitted);
                    tripi_spec_econ_judge(&spec_econ);
                }
            }
            record_pass(&ec, (tripi_eng_now_sec() - t_pass0) * 1e3, (double)tokens_emitted);
            pos += state_committed;
            if (term) {
                snprintf(st.finish_reason, sizeof(st.finish_reason), ec.cancelled ? "cancelled" : "stop");
                break;
            }
            if (yield_fn && ec.sdec->pending_len == 0 && n_out < gp.max_new && pos < eng->info.tmax &&
                yield_fn(yield_user)) {
                snprintf(st.finish_reason, sizeof(st.finish_reason), "yield");
                break;
            }
        }
        if (mtp_conf_prof) {
            tripi_mtp_conf_dump_prof(&mtp_calib, stderr);
        }
    } else if (!stopped && use_moe_mtp) {
        /* Native C MoE 1-Layer MTP (Qwen3.5 / Qwen3.8 / Bonsai) + Optional PLD Hybrid (zero-alloc scratch) */
        int H = eng->info.H;
        float *h_cur = eng->spec_h0;
        float *d_h   = eng->spec_h1;
        float *h_all = eng->spec_hall;
        memcpy(h_cur, eng->h_buf, (size_t)H * sizeof(float));
        int eff_k_mtp = (gp.mtp_k > 0 && gp.mtp_k <= 15) ? gp.mtp_k : 2;
        int eff_k_pld = (gp.pld_k > 0 && gp.pld_k <= 15) ? gp.pld_k : 6;
        int mtp_pos = pos - 1;
        if (gp.mtp_k <= 0 && spec_adaptive_k) {
            spec_init_adaptive_widths(&spec_econ, eng, &gp, 3, false,
                                      4, eff_k_mtp, true,
                                      &spec_prior_key, &has_spec_prior_key);
        }

        while (n_out < gp.max_new && pos < eng->info.tmax) {
            double t_pass0 = tripi_eng_now_sec();
            int rem = gp.max_new - n_out;
            int max_vd = eng->info.tmax - pos - 1;
            if (max_vd > 15) max_vd = 15;
            if (max_vd <= 0) {
                if (use_pld && eng->pld) tripi_pld_commit(eng->pld, &cur, 1);
                int32_t nt = -1;
                gen_rc = tripi_engine_step_ex(eng, cur, pos, eng->h_buf, &nt);
                if (gen_rc != 0) { snprintf(st.finish_reason, sizeof(st.finish_reason), "error"); break; }
                cur = nt;
                out[n_out++] = cur;
                pos++;
                st.passes++;
                record_pass(&ec, (tripi_eng_now_sec() - t_pass0) * 1e3, 1.0);
                if (emit_token(&ec, eng->tok, cur)) {
                    snprintf(st.finish_reason, sizeof(st.finish_reason), ec.cancelled ? "cancelled" : "stop");
                }
                break;
            }

            int step_k = eff_k_mtp;
            bool run_plain = false;
            TriPiSpecPassKind sel_kind = TRIPI_SPEC_PASS_STEADY;
            if (spec_gate) {
                if (spec_econ.adaptive_k) {
                    int sel_k = tripi_spec_econ_select_k_ex(&spec_econ, &sel_kind);
                    if (sel_k <= 0) run_plain = true;
                    else            step_k = sel_k;
                } else {
                    run_plain = tripi_spec_econ_gate_plain(&spec_econ);
                }
            }

            /* W1 auto-gate / adaptive width k=0: timed calibration or plain step. */
            if (run_plain) {
                if (use_pld && eng->pld) tripi_pld_commit(eng->pld, &cur, 1);
                /* MTP catch-up: append (cur, h_cur) at mtp_pos (what the pass start does when PLD drafts and
                 * what the first MTP draft step writes), then advance h_cur / mtp_pos with this step. */
                tripi_v4_moe_mtp_append_kv(eng->v4_moe, &cur, h_cur, 1, mtp_pos);
                int32_t nt = -1;
                gen_rc = tripi_engine_step_ex(eng, cur, pos, eng->h_buf, &nt);
                if (gen_rc != 0) { snprintf(st.finish_reason, sizeof(st.finish_reason), "error"); break; }
                memcpy(h_cur, eng->h_buf, (size_t)H * sizeof(float));
                mtp_pos++;
                if (spec_gate_plain_tail(&ec, eng, &st, &gp, yield_fn, yield_user, out, &n_out, &cur, &pos, nt,
                                         (tripi_eng_now_sec() - t_pass0) * 1e3, &spec_econ, sel_kind)) {
                    break;
                }
                continue;
            }

            int32_t d_toks[16];
            int kd = 0;
            int pld_src = 0;
            double t_dr0 = tripi_eng_now_sec();
            if (use_pld && eng->pld && (!spec_gate || tripi_spec_econ_allow_pld(&spec_econ))) {
                int p_lim = eff_k_pld;
                if (rem < p_lim) p_lim = rem;
                if (max_vd < p_lim) p_lim = max_vd;
                kd = tripi_pld_propose(eng->pld, cur, p_lim, d_toks, &pld_src);
                if (kd > 0) {
                    tripi_v4_moe_mtp_append_kv(eng->v4_moe, &cur, h_cur, 1, mtp_pos);
                    if (spec_gate && spec_econ.adaptive_k) tripi_spec_econ_note_pld_skip(&spec_econ);
                }
            }
            if (kd == 0) {
                kd = step_k;
                if (rem < kd) kd = rem;
                if (max_vd < kd) kd = max_vd;
                int32_t dt = cur;
                memcpy(d_h, h_cur, (size_t)H * sizeof(float));
                gen_apply_phase_threads(eng, TRIPI_PHASE_DECODE);
                for (int j = 0; j < kd; j++) {
                    int32_t pred;
                    if (eng->mtp_has_own_head) {
                        pred = tripi_v4_moe_mtp_step(eng->v4_moe, &dt, d_h, 1, mtp_pos + j, 1, d_h);
                    } else {
                        (void)tripi_v4_moe_mtp_step(eng->v4_moe, &dt, d_h, 1, mtp_pos + j, 0, d_h);
                        int top_n = (eng->info.vocab > 65536) ? 65536 : eng->info.vocab;
                        float v0 = -1e30f, v1 = -1e30f;
                        int32_t i0 = 0, i1 = 0;
                        tripi_v4_moe_head_slice(eng->v4_moe, d_h, 0, top_n, &v0, &i0);
                        int tail_r0 = (eng->info.vocab - 512 > top_n) ? (eng->info.vocab - 512) : top_n;
                        if (tail_r0 < eng->info.vocab) {
                            tripi_v4_moe_head_slice(eng->v4_moe, d_h, tail_r0, eng->info.vocab, &v1, &i1);
                            pred = (v0 >= v1) ? i0 : i1;
                        } else {
                            pred = i0;
                        }
                    }
                    d_toks[j] = pred;
                    dt = pred;
                }
            }
            ph_draft_ms += (tripi_eng_now_sec() - t_dr0) * 1e3;
            ph_eff_k = kd;

            int32_t toks[17], g_ids[17];
            toks[0] = cur;
            for (int j = 0; j < kd; j++) toks[1 + j] = d_toks[j];
            int m_ver = 1 + kd;
            st.drafted += kd;

            double t_sn0 = tripi_eng_now_sec();
            tripi_v4_moe_snapshot_state(eng->v4_moe);
            double t_vr0 = tripi_eng_now_sec();
            ph_rollback_ms += (t_vr0 - t_sn0) * 1e3;
            tripi_v4_moe_set_next_verify_keep_rows(eng->v4_moe, 0);
            gen_rc = tripi_eng_moe_verify_batch(eng, toks, m_ver, pos, g_ids, h_all);
            ph_verify_ms += (tripi_eng_now_sec() - t_vr0) * 1e3;
            if (gen_rc != 0 || !spec_gids_valid(g_ids, m_ver, eng->info.vocab)) {
                if (gen_rc == 0) gen_rc = -1;
                snprintf(st.finish_reason, sizeof(st.finish_reason), "error");
                break;
            }

            int a = 1;
            while (a < m_ver && toks[a] == g_ids[a - 1]) a++;

            /* Compute exact committed prefix BEFORE mutating KV/GDN/MTP/PLD state (distinguish EOS from max_new!) */
            int a_commit = a;
            bool hit_eos = false;
            bool hit_max = false;
            for (int j = 1; j < a; j++) {
                if (tripi_tok_is_eos(eng->tok, toks[j])) {
                    a_commit = j + 1;
                    hit_eos = true;
                    break;
                }
                if (n_out + j >= gp.max_new) {
                    a_commit = j + 1;
                    hit_max = true;
                    break;
                }
            }

            double t_cm0 = tripi_eng_now_sec();
            tripi_v4_moe_commit_spec_state(eng->v4_moe, toks, pos, a_commit, m_ver);
            if (a_commit > 1) {
                tripi_v4_moe_mtp_append_kv(eng->v4_moe, toks + 1, h_all, a_commit - 1, mtp_pos + 1);
            }
            if (use_pld && eng->pld) tripi_pld_commit(eng->pld, toks, a_commit);
            ph_rollback_ms += (tripi_eng_now_sec() - t_cm0) * 1e3;

            int rows_verified = m_ver;
            int state_committed = a_commit;
            (void)rows_verified;
            st.passes++;
            double pass_ms = (tripi_eng_now_sec() - t_pass0) * 1e3;

            int n_before = n_out;
            bool term = emit_spec_accepted(&ec, eng->tok, toks + 1, state_committed - 1, out, &n_out, gp.max_new);
            int n_acc_emitted = n_out - n_before;
            if (!term && !hit_eos && !hit_max && n_out < gp.max_new) {
                int32_t bonus = g_ids[state_committed - 1];
                out[n_out++] = bonus;
                if (emit_token(&ec, eng->tok, bonus)) term = true;
                cur = bonus;
            } else {
                cur = (n_acc_emitted > 0) ? toks[n_acc_emitted] : toks[0];
                if (hit_eos) term = true;
            }
            int tokens_emitted = n_out - n_before;
            int drafts_accepted = n_acc_emitted;
            record_spec_accept(&st, drafts_accepted, pld_src, true);
            if (spec_gate) {
                bool truncated = (pld_src == 0 && kd < step_k) || hit_eos || hit_max || term ||
                                 (tokens_emitted < state_committed);
                if (spec_econ.adaptive_k) {
                    if (pld_src == 0 && (kd == step_k || truncated)) {
                        tripi_spec_econ_note_width_pass_ex(&spec_econ, step_k, pass_ms,
                                                           tokens_emitted, drafts_accepted,
                                                           truncated ? TRIPI_SPEC_PASS_TRUNCATED : sel_kind);
                    }
                    ph_eff_k = kd;
                } else if (!truncated && tokens_emitted > 0) {
                    tripi_spec_econ_note_pass(&spec_econ, pass_ms, tokens_emitted);
                    tripi_spec_econ_judge(&spec_econ);
                }
            }
            record_pass(&ec, (tripi_eng_now_sec() - t_pass0) * 1e3, (double)tokens_emitted);
            memcpy(h_cur, h_all + (size_t)(state_committed - 1) * (size_t)H, (size_t)H * sizeof(float));
            pos += state_committed;
            mtp_pos += state_committed;
            if (term) {
                snprintf(st.finish_reason, sizeof(st.finish_reason), ec.cancelled ? "cancelled" : "stop");
                break;
            }
            if (yield_fn && ec.sdec->pending_len == 0 && n_out < gp.max_new && pos < eng->info.tmax &&
                yield_fn(yield_user)) {
                snprintf(st.finish_reason, sizeof(st.finish_reason), "yield");
                break;
            }
        }
    } else if (!stopped && use_eagle3 && e3_g_last) {
        /* Native C gpt-oss Eagle3 (+ optional PLD Hybrid) Speculative Decode */
        int H = eng->info.H;
        float *g_cur  = (float *)tripi_eng_aligned64_alloc((size_t)H * sizeof(float));
        float *g_in   = (float *)tripi_eng_aligned64_alloc((size_t)H * sizeof(float));
        float *h_next = (float *)tripi_eng_aligned64_alloc((size_t)H * sizeof(float));
        float *f_ver  = (float *)tripi_eng_aligned64_alloc(17u * 3u * (size_t)H * sizeof(float));
        float *g_ver  = (float *)tripi_eng_aligned64_alloc(17u * (size_t)H * sizeof(float));
        float *feed_g = (float *)tripi_eng_aligned64_alloc(17u * (size_t)H * sizeof(float));
        memcpy(g_cur, e3_g_last, (size_t)H * sizeof(float));
        int eff_k_e3  = (gp.eagle3_k > 0 && gp.eagle3_k <= 15) ? gp.eagle3_k : 4;
        int eff_k_pld = (gp.pld_k > 0 && gp.pld_k <= 15) ? gp.pld_k : 6;
        int e3_r1 = (gp.draft_vocab > 0 && gp.draft_vocab < eng->info.vocab) ? gp.draft_vocab : eng->info.vocab;
        /* Streaming (NVMe out-of-core) targets: cap Eagle3 k at 1 unless TRIPI_EAGLE3_STREAM_K > 0.
         * bench/gpt_oss_120b_streaming_results.json (geomean tps vs plain_pf0): eagle3_k1 -5.7%, k2 -22%,
         * k4 -42%: verify reads the union of experts for k+1 positions, so width costs far more than it accepts.
         * Adaptive widths must not reintroduce k=2 on streamed targets. */
        if (eng->info.has_stream) {
            eff_k_e3 = tripi_spec_eagle3_stream_cap_k(eff_k_e3, 1, req_cfg.eagle3_stream_k);
        }
        if (gp.eagle3_k <= 0 && spec_adaptive_k) {
            int e3_cap = eng->info.has_stream ? 1 : 4;
            spec_init_adaptive_widths(&spec_econ, eng, &gp, 4, false,
                                      e3_cap, eff_k_e3, true,
                                      &spec_prior_key, &has_spec_prior_key);
        }

        while (n_out < gp.max_new && pos < eng->info.tmax) {
            double t_pass0 = tripi_eng_now_sec();
            int rem = gp.max_new - n_out;
            int max_vd = eng->info.tmax - pos - 1;
            if (max_vd > 15) max_vd = 15;
            if (max_vd <= 0) {
                if (use_pld && eng->pld) tripi_pld_commit(eng->pld, &cur, 1);
                int32_t nt = -1;
                gen_rc = tripi_engine_step_ex(eng, cur, pos, eng->h_buf, &nt);
                if (gen_rc != 0) { snprintf(st.finish_reason, sizeof(st.finish_reason), "error"); break; }
                cur = nt;
                out[n_out++] = cur;
                pos++;
                st.passes++;
                record_pass(&ec, (tripi_eng_now_sec() - t_pass0) * 1e3, 1.0);
                if (emit_token(&ec, eng->tok, cur)) {
                    snprintf(st.finish_reason, sizeof(st.finish_reason), ec.cancelled ? "cancelled" : "stop");
                }
                break;
            }

            int step_k = eff_k_e3;
            bool run_plain = false;
            TriPiSpecPassKind sel_kind = TRIPI_SPEC_PASS_STEADY;
            if (spec_gate) {
                if (spec_econ.adaptive_k) {
                    int sel_k = tripi_spec_econ_select_k_ex(&spec_econ, &sel_kind);
                    if (sel_k <= 0) run_plain = true;
                    else            step_k = sel_k;
                } else {
                    run_plain = tripi_spec_econ_gate_plain(&spec_econ);
                }
            }

            /* W1 auto-gate / adaptive width k=0: timed calibration or plain step. */
            if (run_plain) {
                if (use_pld && eng->pld) tripi_pld_commit(eng->pld, &cur, 1);
                int32_t nt = -1;
                gen_rc = tripi_engine_step_ex(eng, cur, pos, eng->h_buf, &nt);
                if (gen_rc != 0) { snprintf(st.finish_reason, sizeof(st.finish_reason), "error"); break; }
                /* Eagle3 catch-up: the a == 1 case of the pass below (feed (cur, g_cur) at pos-1, roll g_cur). */
                tripi_v4_gptoss_get_eagle3_feats(eng->v4_gptoss, 0, f_ver);
                tripi_v4_eagle3_encode(eng->v4_eagle3, f_ver, 1, g_ver);
                memcpy(feed_g, g_cur, (size_t)H * sizeof(float));
                tripi_v4_eagle3_feed_batch(eng->v4_eagle3, &cur, feed_g, 1, pos - 1);
                memcpy(g_cur, g_ver, (size_t)H * sizeof(float));
                if (spec_gate_plain_tail(&ec, eng, &st, &gp, yield_fn, yield_user, out, &n_out, &cur, &pos, nt,
                                         (tripi_eng_now_sec() - t_pass0) * 1e3, &spec_econ, sel_kind)) {
                    break;
                }
                continue;
            }

            int32_t d_toks[16];
            int kd = 0;
            int pld_src = 0;
            double t_dr0 = tripi_eng_now_sec();
            if (use_pld && eng->pld && (!spec_gate || tripi_spec_econ_allow_pld(&spec_econ))) {
                int p_lim = eff_k_pld;
                if (rem < p_lim) p_lim = rem;
                if (max_vd < p_lim) p_lim = max_vd;
                int n_p_got = tripi_pld_propose(eng->pld, cur, p_lim, d_toks, &pld_src);
                if (n_p_got >= 2) {
                    kd = n_p_got;
                    if (spec_gate && spec_econ.adaptive_k) tripi_spec_econ_note_pld_skip(&spec_econ);
                } else {
                    pld_src = 0;
                }
            }
            if (kd == 0) {
                kd = step_k;
                if (rem < kd) kd = rem;
                if (max_vd < kd) kd = max_vd;
                int32_t dt = cur;
                memcpy(g_in, g_cur, (size_t)H * sizeof(float));
                gen_apply_phase_threads(eng, TRIPI_PHASE_DECODE);
                for (int j = 0; j < kd; j++) {
                    int32_t pred = tripi_v4_eagle3_step(eng->v4_eagle3, dt, pos - 1 + j, g_in, h_next, 0, e3_r1, NULL);
                    d_toks[j] = pred;
                    dt = pred;
                    memcpy(g_in, h_next, (size_t)H * sizeof(float));
                }
            }
            ph_draft_ms += (tripi_eng_now_sec() - t_dr0) * 1e3;
            ph_eff_k = kd;

            int32_t toks[17], g_ids[17];
            toks[0] = cur;
            for (int j = 0; j < kd; j++) toks[1 + j] = d_toks[j];
            int m_ver = 1 + kd;
            st.drafted += kd;

            double t_vr0 = tripi_eng_now_sec();
            gen_apply_phase_threads(eng, TRIPI_PHASE_DECODE);
            tripi_v4_gptoss_verify_batch(eng->v4_gptoss, toks, m_ver, pos, g_ids, NULL);
            gen_rc = tripi_eng_check_backend_err(eng);
            ph_verify_ms += (tripi_eng_now_sec() - t_vr0) * 1e3;
            if (gen_rc != 0 || !spec_gids_valid(g_ids, m_ver, eng->info.vocab)) {
                if (gen_rc == 0) gen_rc = -1;
                snprintf(st.finish_reason, sizeof(st.finish_reason), "error");
                break;
            }
            int a = 1;
            while (a < m_ver && toks[a] == g_ids[a - 1]) a++;

            /* Compute exact committed prefix BEFORE advancing Eagle3/PLD/economics (distinguish EOS from max_new) */
            int a_commit = a;
            bool hit_eos = false;
            bool hit_max = false;
            for (int j = 1; j < a; j++) {
                if (tripi_tok_is_eos(eng->tok, toks[j])) {
                    a_commit = j + 1;
                    hit_eos = true;
                    break;
                }
                if (n_out + j >= gp.max_new) {
                    a_commit = j + 1;
                    hit_max = true;
                    break;
                }
            }

            /* Emit accepted drafts and optional bonus BEFORE committing Eagle3/PLD/economics
             * so early stop-string/cancel termination never overcommits state or undercounts acceptance.
             * Measure emission time separately and subtract from pass_ms fed into spec_econ. */
            int rows_verified = m_ver;
            (void)rows_verified;
            double t_emit0 = tripi_eng_now_sec();
            int n_before = n_out;
            bool term = emit_spec_accepted(&ec, eng->tok, toks + 1, a_commit - 1, out, &n_out, gp.max_new);
            int n_acc_emitted = n_out - n_before;
            int n_bonus = 0;
            if (!term && !hit_eos && !hit_max && n_out < gp.max_new) {
                int32_t bonus = g_ids[a_commit - 1];
                out[n_out++] = bonus;
                n_bonus = 1;
                if (emit_token(&ec, eng->tok, bonus)) term = true;
                cur = bonus;
            } else {
                cur = (n_acc_emitted > 0) ? toks[n_acc_emitted] : toks[0];
                if (hit_eos) term = true;
            }
            double emit_ms = (tripi_eng_now_sec() - t_emit0) * 1e3;
            int tokens_emitted = n_acc_emitted + n_bonus;
            int drafts_accepted = n_acc_emitted;
            int a_state  = (tokens_emitted > 0) ? tokens_emitted : 1;
            if (a_state > a_commit) a_state = a_commit;
            int state_committed = a_state;

            double t_cm0 = tripi_eng_now_sec();
            for (int r = 0; r < state_committed; r++) {
                tripi_v4_gptoss_get_eagle3_feats(eng->v4_gptoss, r, f_ver + (size_t)r * 3u * (size_t)H);
            }
            tripi_v4_eagle3_encode(eng->v4_eagle3, f_ver, state_committed, g_ver);
            memcpy(feed_g, g_cur, (size_t)H * sizeof(float));
            if (state_committed > 1) memcpy(feed_g + H, g_ver, (size_t)(state_committed - 1) * (size_t)H * sizeof(float));
            tripi_v4_eagle3_feed_batch(eng->v4_eagle3, toks, feed_g, state_committed, pos - 1);
            memcpy(g_cur, g_ver + (size_t)(state_committed - 1) * (size_t)H, (size_t)H * sizeof(float));

            if (use_pld && eng->pld) tripi_pld_commit(eng->pld, toks, state_committed);
            ph_rollback_ms += (tripi_eng_now_sec() - t_cm0) * 1e3;

            record_spec_accept(&st, drafts_accepted, pld_src, true);
            st.passes++;
            double wall_ms = (tripi_eng_now_sec() - t_pass0) * 1e3;
            if (spec_gate) {
                double pass_ms = wall_ms - emit_ms;
                if (pass_ms < 1e-6) pass_ms = 1e-6;
                bool truncated = (pld_src == 0 && kd < step_k) || hit_eos || hit_max || term ||
                                 (tokens_emitted < a_commit);
                if (spec_econ.adaptive_k) {
                    if (pld_src == 0 && (kd == step_k || truncated)) {
                        tripi_spec_econ_note_width_pass_ex(&spec_econ, step_k, pass_ms,
                                                           tokens_emitted, drafts_accepted,
                                                           truncated ? TRIPI_SPEC_PASS_TRUNCATED : sel_kind);
                    }
                    ph_eff_k = kd;
                } else if (!truncated && tokens_emitted > 0) {
                    tripi_spec_econ_note_pass(&spec_econ, pass_ms, tokens_emitted);
                    tripi_spec_econ_judge(&spec_econ);
                }
            }
            record_pass(&ec, wall_ms, (double)tokens_emitted);
            pos += tokens_emitted;
            if (term) {
                snprintf(st.finish_reason, sizeof(st.finish_reason), ec.cancelled ? "cancelled" : "stop");
                break;
            }
            if (yield_fn && ec.sdec->pending_len == 0 && n_out < gp.max_new && pos < eng->info.tmax &&
                yield_fn(yield_user)) {
                snprintf(st.finish_reason, sizeof(st.finish_reason), "yield");
                break;
            }
        }
        free(g_cur); free(g_in); free(h_next); free(f_ver); free(g_ver); free(feed_g);
    } else if (!stopped && use_pld && eng->pld) {
        /* Pure-C Lossless Two-Level PLD with Committed-Token-Economics Adaptive k-Backoff */
        int base_k = (gp.pld_k > 0 && gp.pld_k <= 15) ? gp.pld_k : 6;
        int eff_k = base_k;
        int zero_streak = 0;
        /* k-halving stays local; the plain/spec EWMA and the 12-step backoff window live in the shared controller. */
        TriPiSpecEcon *econ = &spec_econ;
        while (n_out < gp.max_new && pos < eng->info.tmax) {
            double t_pass0 = tripi_eng_now_sec();
            int rem = gp.max_new - n_out;
            int max_d = eng->info.tmax - pos - 1;
            if (max_d > eff_k) max_d = eff_k;
            if (max_d > rem - 1) max_d = rem - 1;
            int32_t d_toks[16];
            int pld_src = 0;
            int kd = 0;
            if (tripi_spec_econ_should_skip(econ)) {
                /* backoff window open: fall through to the plain step below */
            } else if (max_d > 0) {
                double t_dr0 = tripi_eng_now_sec();
                kd = tripi_pld_propose(eng->pld, cur, max_d, d_toks, &pld_src);
                ph_draft_ms += (tripi_eng_now_sec() - t_dr0) * 1e3;
                if (kd > 0) ph_eff_k = kd;
            }
            if (kd <= 0) {
                double ts0 = tripi_eng_now_sec();
                tripi_pld_commit(eng->pld, &cur, 1);
                int32_t nt = -1;
                gen_rc = tripi_engine_step_ex(eng, cur, pos, eng->h_buf, &nt);
                if (gen_rc != 0) { snprintf(st.finish_reason, sizeof(st.finish_reason), "error"); break; }
                double step_ms = (tripi_eng_now_sec() - ts0) * 1e3;
                double plain_ms = (tripi_eng_now_sec() - t_pass0) * 1e3;
                ph_verify_ms += step_ms;
                cur = nt;
                out[n_out++] = cur;
                pos++;
                st.passes++;
                record_pass(&ec, plain_ms, 1.0);
                bool term = emit_token(&ec, eng->tok, cur);
                if (!term) {
                    tripi_spec_econ_note_plain(econ, plain_ms);
                } else {
                    econ->plain_steps_since_probe++;
                    snprintf(st.finish_reason, sizeof(st.finish_reason), ec.cancelled ? "cancelled" : "stop");
                    break;
                }
                if (yield_fn && ec.sdec->pending_len == 0 && n_out < gp.max_new && pos < eng->info.tmax &&
                    yield_fn(yield_user)) {
                    snprintf(st.finish_reason, sizeof(st.finish_reason), "yield");
                    break;
                }
                continue;
            }

            int32_t toks[17], g_ids[17];
            toks[0] = cur;
            for (int j = 0; j < kd; j++) toks[1 + j] = d_toks[j];
            int m_ver = 1 + kd;
            st.drafted += kd;

            double tv0 = tripi_eng_now_sec();
            double t_vr0 = tv0;
            if (eng->info.family == TRIPI_FAMILY_QWEN4) {
                tripi_v4_q4_snapshot_state(eng->v4_q4);
                t_vr0 = tripi_eng_now_sec();
                ph_rollback_ms += (t_vr0 - tv0) * 1e3;
                tripi_v4_q4_set_next_verify_keep_rows(eng->v4_q4, 0);
                gen_apply_phase_threads(eng, TRIPI_PHASE_DECODE);
                tripi_v4_q4_verify_batch(eng->v4_q4, toks, m_ver, pos, g_ids, NULL);
                gen_rc = tripi_eng_check_backend_err(eng);
            } else if (eng->info.family == TRIPI_FAMILY_MOE) {
                tripi_v4_moe_snapshot_state(eng->v4_moe);
                t_vr0 = tripi_eng_now_sec();
                ph_rollback_ms += (t_vr0 - tv0) * 1e3;
                tripi_v4_moe_set_next_verify_keep_rows(eng->v4_moe, 0);
                gen_rc = tripi_eng_moe_verify_batch(eng, toks, m_ver, pos, g_ids, NULL);
            } else {
                gen_apply_phase_threads(eng, TRIPI_PHASE_DECODE);
                tripi_v4_gptoss_verify_batch(eng->v4_gptoss, toks, m_ver, pos, g_ids, NULL);
                gen_rc = tripi_eng_check_backend_err(eng);
            }
            ph_verify_ms += (tripi_eng_now_sec() - t_vr0) * 1e3;
            if (gen_rc != 0 || !spec_gids_valid(g_ids, m_ver, eng->info.vocab)) {
                if (gen_rc == 0) gen_rc = -1;
                snprintf(st.finish_reason, sizeof(st.finish_reason), "error");
                break;
            }

            int a = 1;
            while (a < m_ver && toks[a] == g_ids[a - 1]) a++;

            /* Compute committed prefix BEFORE mutating recurrent/KV/PLD state (include stopping token j!) */
            int a_commit = a;
            bool hit_stop = false;
            for (int j = 1; j < a; j++) {
                if (n_out + j >= gp.max_new || tripi_tok_is_eos(eng->tok, toks[j])) {
                    a_commit = j + 1;
                    hit_stop = true;
                    break;
                }
            }

            double t_cm0 = tripi_eng_now_sec();
            if (eng->info.family == TRIPI_FAMILY_QWEN4) {
                tripi_v4_q4_commit_spec_state(eng->v4_q4, toks, pos, a_commit, m_ver);
            } else if (eng->info.family == TRIPI_FAMILY_MOE) {
                tripi_v4_moe_commit_spec_state(eng->v4_moe, toks, pos, a_commit, m_ver);
            }
            tripi_pld_commit(eng->pld, toks, a_commit);
            ph_rollback_ms += (tripi_eng_now_sec() - t_cm0) * 1e3;

            int rows_verified = m_ver;
            int state_committed = a_commit;
            (void)rows_verified;
            /* Include proposal lookup time (t_pass0) in pass_ms for parity with plain timing. */
            double pass_ms = (tripi_eng_now_sec() - t_pass0) * 1e3;
            st.passes++;

            int n_before = n_out;
            bool term = emit_spec_accepted(&ec, eng->tok, toks + 1, state_committed - 1, out, &n_out, gp.max_new);
            int n_acc_emitted = n_out - n_before;
            if (!term && !hit_stop && n_out < gp.max_new) {
                int32_t bonus = g_ids[state_committed - 1];
                out[n_out++] = bonus;
                if (emit_token(&ec, eng->tok, bonus)) term = true;
                cur = bonus;
            } else {
                cur = (n_acc_emitted > 0) ? toks[n_acc_emitted] : toks[0];
                if (hit_stop) term = true;
            }
            int tokens_emitted = n_out - n_before;
            int drafts_accepted = n_acc_emitted;
            record_spec_accept(&st, drafts_accepted, pld_src, false);

            bool truncated = hit_stop || term || (tokens_emitted < state_committed);
            if (!truncated && tokens_emitted > 0) {
                TriPiSpecEconVerdict verdict = tripi_spec_econ_note_pass(econ, pass_ms, tokens_emitted);

                /* Committed-token economics controller: back off k immediately if speculative pass loses */
                if (tokens_emitted == 1) {
                    zero_streak++;
                    if (eff_k > 2) eff_k = (eff_k + 1) / 2;
                    if (zero_streak >= 3 || verdict == TRIPI_SPEC_ECON_LOSS) {
                        tripi_spec_econ_open_window(econ, 12); /* Re-probe after 12 plain steps */
                        zero_streak = 0;
                    }
                } else {
                    zero_streak = 0;
                    if (eff_k < base_k && verdict == TRIPI_SPEC_ECON_WIN) {
                        eff_k++;
                    }
                }
            }
            record_pass(&ec, (tripi_eng_now_sec() - t_pass0) * 1e3, (double)tokens_emitted);
            pos += state_committed;
            if (term) {
                snprintf(st.finish_reason, sizeof(st.finish_reason), ec.cancelled ? "cancelled" : "stop");
                break;
            }
            if (yield_fn && ec.sdec->pending_len == 0 && n_out < gp.max_new && pos < eng->info.tmax &&
                yield_fn(yield_user)) {
                snprintf(st.finish_reason, sizeof(st.finish_reason), "yield");
                break;
            }
        }
    } else if (!stopped && use_zaya_sf) {
        /* ZAYA1.5-8B-Diffusion production single_forward (M = verify[1..8] + shared 16-mask canvas = 17..24).
         * Exact lossless greedy parity with AR; runs on CPU or TNPU0001 NPU when chunk_m >= 24. */
        enum { ZAYA_CANVAS = 16, ZAYA_MAX_D = 7, ZAYA_MAX_M = 24 };
        int32_t mask_id = tripi_tok_mask_id(eng->tok);
        if (mask_id < 0) mask_id = 4;
        float *h_all = (float *)tripi_eng_aligned64_alloc((size_t)ZAYA_MAX_M * (size_t)eng->info.H * sizeof(float));
        if (!h_all) {
            gen_rc = -1;
            snprintf(st.finish_reason, sizeof(st.finish_reason), "error");
        }
        bool npu_sf_ok = false;
        if (gen_rc == 0 && (eng->npu_runner || tripi_eng_try_lazy_npu_init(eng)) &&
            eng->npu_runner && !tripi_npu_moe_is_quarantined(eng->npu_runner)) {
            TriPiNpuMoeInfo ni;
            tripi_npu_moe_info(eng->npu_runner, &ni);
            /* For low-expert top-1 MoEs (ZAYA1.5 16E top-1), M<=24 only activates ~12/24 rows on NPU
             * while streaming all split experts; keep TNPU0001 on pp512 prefill and CPU on M<=24 single_forward. */
            if (ni.chunk_m >= ZAYA_MAX_M && !(eng->info.NE <= 16 && eng->info.TOPK == 1)) {
                npu_sf_ok = true;
            }
        }
        int32_t d_toks[ZAYA_MAX_D];
        int n_have_d = 0;
        double probe_extra_ms = 0.0; /* W1: unjudged priming pass (no drafts yet), folded into the next drafted pass */
        int probe_extra_tok = 0;

        while (gen_rc == 0 && n_out < gp.max_new && pos < eng->info.tmax) {
            double t_pass0 = tripi_eng_now_sec();
            int rem = gp.max_new - n_out;
            int room = eng->info.tmax - pos;
            /* Need room for verify + 16-row canvas inside tmax; fall back to M=1 tail if near tmax or rem <= 1 */
            if (rem <= 1 || room < ZAYA_MAX_M) {
                int32_t nt = -1;
                gen_rc = tripi_engine_step_ex(eng, cur, pos, eng->h_buf, &nt);
                if (gen_rc != 0) { snprintf(st.finish_reason, sizeof(st.finish_reason), "error"); break; }
                cur = nt;
                out[n_out++] = cur;
                pos++;
                st.passes++;
                record_pass(&ec, (tripi_eng_now_sec() - t_pass0) * 1e3, 1.0);
                if (emit_token(&ec, eng->tok, cur)) {
                    snprintf(st.finish_reason, sizeof(st.finish_reason), ec.cancelled ? "cancelled" : "stop");
                    break;
                }
                continue;
            }

            /* W1 auto-gate: one timed calibration step, then plain steps while a backoff window is open. */
            if (spec_gate && tripi_spec_econ_gate_plain(&spec_econ)) {
                int32_t nt = -1;
                gen_rc = tripi_engine_step_ex(eng, cur, pos, eng->h_buf, &nt);
                if (gen_rc != 0) { snprintf(st.finish_reason, sizeof(st.finish_reason), "error"); break; }
                n_have_d = 0; /* pending drafts no longer continue from this position: next pass re-primes */
                probe_extra_ms = 0.0; /* the cold warm-up priming pass must not weigh on the first judged pass */
                probe_extra_tok = 0;
                if (spec_gate_plain_tail(&ec, eng, &st, &gp, yield_fn, yield_user, out, &n_out, &cur, &pos, nt,
                                         (tripi_eng_now_sec() - t_pass0) * 1e3, &spec_econ, TRIPI_SPEC_PASS_STEADY)) {
                    break;
                }
                continue;
            }

            int use_d = n_have_d;
            if (use_d > ZAYA_MAX_D) use_d = ZAYA_MAX_D;
            if (use_d > rem - 1)    use_d = rem - 1;
            int cs = 1 + use_d;
            int M  = cs + ZAYA_CANVAS;

            int32_t toks[ZAYA_MAX_M];
            int32_t pos_arr[ZAYA_MAX_M];
            uint8_t bm[ZAYA_MAX_M * ZAYA_MAX_M];
            memset(bm, 0, (size_t)M * (size_t)M);

            toks[0] = cur;
            pos_arr[0] = 0; /* Relative offsets from pos0 (v4_ss_rope_pos adds pos0) */
            for (int j = 0; j < use_d; j++) {
                toks[1 + j]    = d_toks[j];
                pos_arr[1 + j] = 1 + j;
            }
            for (int r = 0; r < ZAYA_CANVAS; r++) {
                toks[cs + r]    = mask_id;
                pos_arr[cs + r] = 1 + r;
            }
            for (int i = 0; i < cs; i++) {
                for (int j = 0; j <= i; j++) bm[i * M + j] = 1;
            }
            for (int i = cs; i < M; i++) {
                bm[i * M + 0] = 1; /* Anchor row 0 */
                for (int j = cs; j < M; j++) bm[i * M + j] = 1; /* Shared bidirectional canvas */
            }

            double t_vr0 = tripi_eng_now_sec();
            tripi_v4_moe_set_solospec_mask(eng->v4_moe, 2, M, bm, pos_arr, NULL);
            tripi_v4_moe_set_zaya_canvas(eng->v4_moe, cs, ZAYA_CANVAS, 0);
            if (npu_sf_ok && !tripi_npu_moe_is_quarantined(eng->npu_runner)) {
#if defined(__GNUC__)
                if (tripi_eng_prefill_moe_hetero_phase) {
                    gen_rc = tripi_eng_prefill_moe_hetero_phase(eng, toks, NULL, M, pos, false,
                                                                TRIPI_PHASE_DECODE, eng->h_buf, NULL);
                } else {
                    gen_apply_phase_threads(eng, TRIPI_PHASE_DECODE);
                    gen_rc = tripi_eng_prefill_moe_hetero(eng, toks, NULL, M, pos, false, eng->h_buf, NULL);
                }
#else
                gen_rc = tripi_eng_prefill_moe_hetero_phase(eng, toks, NULL, M, pos, false,
                                                            TRIPI_PHASE_DECODE, eng->h_buf, NULL);
#endif
            } else {
                gen_apply_phase_threads(eng, TRIPI_PHASE_DECODE);
                (void)tripi_v4_moe_prefill(eng->v4_moe, toks, M, pos, NULL, 0);
                gen_rc = tripi_eng_check_backend_err(eng);
            }
            tripi_v4_moe_set_zaya_canvas(eng->v4_moe, 0, 0, 0);
            tripi_v4_moe_set_solospec_mask(eng->v4_moe, 0, 0, NULL, NULL, NULL);
            if (gen_rc != 0) { snprintf(st.finish_reason, sizeof(st.finish_reason), "error"); break; }

            tripi_v4_moe_get_all_h_norm(eng->v4_moe, M, h_all);
            int32_t g_ids[ZAYA_MAX_D + 1];
            tripi_eng_run_moe_head_batch(eng, h_all, cs, g_ids);
            ph_verify_ms += (tripi_eng_now_sec() - t_vr0) * 1e3;
            ph_eff_k = use_d;

            int a = 0;
            while (a < use_d && g_ids[a] == d_toks[a]) a++;
            int32_t t_new = g_ids[a];
            int n_commit = a + 1;
            double t_cm0 = tripi_eng_now_sec();
            tripi_v4_moe_zaya_commit_cca(eng->v4_moe, n_commit);
            ph_rollback_ms += (tripi_eng_now_sec() - t_cm0) * 1e3;

            st.drafted  += use_d;
            st.accepted += a;
            st.passes++;

            int n_before = n_out;
            bool term = emit_spec_accepted(&ec, eng->tok, d_toks, a, out, &n_out, gp.max_new);
            if (!term && n_out < gp.max_new) {
                out[n_out++] = t_new;
                if (emit_token(&ec, eng->tok, t_new)) term = true;
            }
            pos += n_commit;
            cur  = t_new;
            if (!term && n_out < gp.max_new) {
                int next_d = ZAYA_MAX_D;
                int rem_after = gp.max_new - n_out;
                if (next_d > rem_after - 1) next_d = rem_after - 1;
                if (next_d > 0) {
                    double t_dr0 = tripi_eng_now_sec();
                    const float *h_canv = h_all + (size_t)(cs + a + 1) * (size_t)eng->info.H;
                    tripi_zaya_heads_draft(eng->zaya_heads, h_canv, next_d, t_new,
                                           0.0f, 0.6f, &rng, d_toks, NULL, NULL, NULL);
                    ph_draft_ms += (tripi_eng_now_sec() - t_dr0) * 1e3;
                    n_have_d = next_d;
                } else {
                    n_have_d = 0;
                }
            }
            if (spec_gate) {
                /* A pass without drafts only primes the canvas: fold its cost into the next drafted pass. */
                double pass_ms = (tripi_eng_now_sec() - t_pass0) * 1e3;
                if (use_d > 0) {
                    tripi_spec_econ_note_pass(&spec_econ, probe_extra_ms + pass_ms, probe_extra_tok + n_commit);
                    tripi_spec_econ_judge(&spec_econ);
                    probe_extra_ms = 0.0;
                    probe_extra_tok = 0;
                } else {
                    probe_extra_ms += pass_ms;
                    probe_extra_tok += n_commit;
                }
            }
            record_pass(&ec, (tripi_eng_now_sec() - t_pass0) * 1e3, (double)(n_out - n_before));
            if (term) {
                snprintf(st.finish_reason, sizeof(st.finish_reason), ec.cancelled ? "cancelled" : "stop");
                break;
            }
            if (yield_fn && ec.sdec->pending_len == 0 && n_out < gp.max_new && pos < eng->info.tmax &&
                yield_fn(yield_user)) {
                snprintf(st.finish_reason, sizeof(st.finish_reason), "yield");
                break;
            }
        }
        free(h_all);
    } else if (!stopped && use_spec_verify_ex) {
        /* Opt-in X2 tentative-snapshot speculative verification (tripi_spec_verify_ex):
         * verifies PLD drafts with exact per-position E5 grammar + penalty snapshots,
         * atomic rollback on rejection, and bit-identical token/logprob/RNG parity. */
        int max_k = (gp.pld_k > 0 && gp.pld_k <= 15) ? gp.pld_k : 4;
        if (max_k > TRIPI_SPEC_VERIFY_MAX_K) max_k = TRIPI_SPEC_VERIFY_MAX_K;
        size_t max_m = (size_t)max_k + 1u;
        float *h_ver = (float *)tripi_eng_aligned64_alloc(max_m * (size_t)eng->info.H * sizeof(float));
        float *l_ver = (float *)malloc(max_m * (size_t)eng->info.vocab * sizeof(float));
        if (!h_ver || !l_ver) {
            free(h_ver);
            free(l_ver);
            gen_rc = -1;
            snprintf(st.finish_reason, sizeof(st.finish_reason), "error");
        } else {
            TriPiSpecGrammarHooks ghooks;
            memset(&ghooks, 0, sizeof(ghooks));
            ghooks.clone   = gen_spec_gram_clone;
            ghooks.allow   = gen_spec_gram_allow;
            ghooks.advance = gen_spec_gram_advance;
            ghooks.destroy = gen_spec_gram_destroy;
            ghooks.user    = (void *)ext.gvocab;

            while (n_out < gp.max_new && pos < eng->info.tmax) {
                double t_pass0 = tripi_eng_now_sec();
                int rem = gp.max_new - n_out;
                int room = eng->info.tmax - pos;
                int cap_k = max_k;
                if (cap_k > rem - 1)  cap_k = rem - 1;
                if (cap_k > room - 1) cap_k = room - 1;

                int32_t drafts[TRIPI_SPEC_VERIFY_MAX_K];
                int pld_src = 0;
                int k = (cap_k > 0) ? tripi_pld_propose(eng->pld, cur, cap_k, drafts, &pld_src) : 0;
                /* Never draft past an EOS token so tentative grammar/penalty state never runs post-EOS */
                for (int j = 0; j < k; j++) {
                    if (tripi_tok_is_eos(eng->tok, drafts[j])) {
                        k = j;
                        break;
                    }
                }

                if (k <= 0) {
                    /* Exact M=1 step when PLD has no candidate continuation */
                    tripi_pld_commit(eng->pld, &cur, 1);
                    int32_t next_tok = -1;
                    TriPiSampleResult step_sres;
                    memset(&step_sres, 0, sizeof(step_sres));
                    gen_rc = tripi_engine_body_step_ex(eng, cur, pos, eng->h_buf);
                    if (gen_rc == 0) {
                        gen_rc = sample_from_h_ex(eng, eng->h_buf, -1, &gp, opts, &dec_dec, &ext, &rng,
                                                  out, n_out, &next_tok, &step_sres);
                    }
                    if (gen_rc != 0) {
                        snprintf(st.finish_reason, sizeof(st.finish_reason), "error");
                        break;
                    }
                    cur = next_tok;
                    out[n_out++] = cur;
                    pos++;
                    st.passes++;
                    double dt_ms = (tripi_eng_now_sec() - t_pass0) * 1e3;
                    ph_verify_ms += dt_ms;
                    record_pass(&ec, dt_ms, 1.0);
                    bool term = emit_token_ex(&ec, eng->tok, cur, step_sres.has_logprobs ? &step_sres : NULL);
                    if (!ec.stopped_by_str && !ec.stop_err) {
                        if (gen_ext_commit_token(&ext, eng->tok, cur) != 0) {
                            gen_rc = TRIPI_OPS_ERR_BACKEND;
                            eng->last_error = gen_rc;
                            snprintf(st.finish_reason, sizeof(st.finish_reason), "error");
                            break;
                        }
                    }
                    if (term) {
                        snprintf(st.finish_reason, sizeof(st.finish_reason), ec.cancelled ? "cancelled" : "stop");
                        break;
                    }
                    if (yield_fn && ec.sdec->pending_len == 0 && n_out < gp.max_new && pos < eng->info.tmax &&
                        yield_fn(yield_user)) {
                        snprintf(st.finish_reason, sizeof(st.finish_reason), "yield");
                        break;
                    }
                    continue;
                }

                int m_ver = k + 1;
                int32_t toks[TRIPI_SPEC_VERIFY_MAX_K + 1];
                toks[0] = cur;
                for (int j = 0; j < k; j++) toks[1 + j] = drafts[j];

                gen_rc = eng->ops->verify_batch(eng->ops_ctx, toks, m_ver, pos, NULL, h_ver);
                if (gen_rc == 0) {
                    for (int j = 0; j < m_ver; j++) {
                        gen_rc = tripi_engine_logits(eng, h_ver + (size_t)j * (size_t)eng->info.H,
                                                     l_ver + (size_t)j * (size_t)eng->info.vocab);
                        if (gen_rc != 0) break;
                    }
                }
                if (gen_rc != 0) {
                    eng->last_error = gen_rc;
                    snprintf(st.finish_reason, sizeof(st.finish_reason), "error");
                    break;
                }

                TriPiSpecVerifyInput vin;
                memset(&vin, 0, sizeof(vin));
                vin.n_drafted          = k;
                vin.draft_tokens       = drafts;
                vin.target_logits      = l_ver;
                vin.vocab              = eng->info.vocab;
                vin.row_stride         = eng->info.vocab;
                vin.mode               = TRIPI_SPEC_VERIFY_SEEDED_EXACT;
                vin.commit_final_token = true;
                vin.recent_ids         = out;
                vin.n_recent           = n_out;

                TriPiSampleResult committed[TRIPI_SPEC_VERIFY_MAX_K + 1];
                TriPiSpecVerifySummary vsum;
                memset(&vsum, 0, sizeof(vsum));
                void *gstate_io = (void *)ext.gstate;
                int vrc = tripi_spec_verify_ex(
                    &vin, &gp, opts,
                    ext.has_ext_win ? &ext.pwin : NULL,
                    ext.has_grammar ? &ghooks : NULL,
                    ext.has_grammar ? &gstate_io : NULL,
                    &rng, committed, m_ver, &vsum);
                if (vrc != 0) {
                    gen_rc = TRIPI_OPS_ERR_BACKEND;
                    eng->last_error = gen_rc;
                    snprintf(st.finish_reason, sizeof(st.finish_reason), "error");
                    break;
                }
                if (ext.has_grammar) ext.gstate = (TriPiGrammarState *)gstate_io;

                tripi_pld_commit(eng->pld, toks, vsum.n_committed);
                st.drafted += k;
                record_spec_accept(&st, vsum.n_accepted, pld_src, false);
                st.passes++;

                int n_before = n_out;
                bool term = false;
                for (int j = 0; j < vsum.n_committed && n_out < gp.max_new; j++) {
                    int32_t ctok = committed[j].token_id;
                    out[n_out++] = ctok;
                    if (tripi_tok_is_eos(eng->tok, ctok)) ext.grammar_hit_eos = true;
                    if (emit_token_ex(&ec, eng->tok, ctok, committed[j].has_logprobs ? &committed[j] : NULL)) {
                        term = true;
                        break;
                    }
                }
                pos += vsum.n_committed;
                cur = vsum.correction_token;
                double dt_ms = (tripi_eng_now_sec() - t_pass0) * 1e3;
                ph_verify_ms += dt_ms;
                record_pass(&ec, dt_ms, (double)(n_out - n_before));
                if (term) {
                    snprintf(st.finish_reason, sizeof(st.finish_reason), ec.cancelled ? "cancelled" : "stop");
                    break;
                }
                if (yield_fn && ec.sdec->pending_len == 0 && n_out < gp.max_new && pos < eng->info.tmax &&
                    yield_fn(yield_user)) {
                    snprintf(st.finish_reason, sizeof(st.finish_reason), "yield");
                    break;
                }
            }
            free(h_ver);
            free(l_ver);
        }
    } else if (!stopped) {
        /* Standard M=1 autoregressive loop routed via E3 pre-candidate-discard head decision */
        TriPiCanonSampler cs_dec;
        tripi_canonicalize_sampler(&gp, eng->info.vocab, &cs_dec);
        bool g4_fused_tk = (eng->info.family == TRIPI_FAMILY_GEMMA4 && eng->gemma4_runner != NULL &&
                            !eng->ops && dec_dec.route == TRIPI_HEAD_ROUTE_TOPK &&
                            dec_dec.eff_top_k >= 1 && dec_dec.eff_top_k <= 256);
        uint64_t plain_fb_steps = 0;
        double   plain_fb_ms    = 0.0;
        while (n_out < gp.max_new && pos < eng->info.tmax) {
            double t_pass0 = tripi_eng_now_sec();
            int32_t nt = -1;
            int32_t next_tok = -1;
            TriPiSampleResult step_sres;
            memset(&step_sres, 0, sizeof(step_sres));
            if (dec_dec.route == TRIPI_HEAD_ROUTE_ARGMAX) {
                gen_rc = tripi_engine_step_ex(eng, cur, pos, eng->h_buf, &nt);
                if (gen_rc == 0) {
                    gen_rc = sample_from_h_ex(eng, eng->h_buf, nt, &gp, opts, &dec_dec, &ext, &rng,
                                              out, n_out, &next_tok, &step_sres);
                }
            } else if (g4_fused_tk) {
                int32_t tk_ids[256];
                float   tk_vals[256];
                TriPiG4Topk tk = { dec_dec.eff_top_k, cs_dec.repeat_penalty, out, n_out, tk_ids, tk_vals, 0 };
                gen_g4_inval_cache(eng, TRIPI_G4_INVAL_NON_LOGITS);
                gen_rc = tripi_gemma4_step_topk(eng->gemma4_runner, cur, &tk);
                gen_g4_inval_cache(eng, TRIPI_G4_INVAL_NON_LOGITS);
                if (gen_rc == 0 && tk.n_out <= 0) {
                    gen_rc = TRIPI_OPS_ERR_BACKEND;
                    eng->last_error = gen_rc;
                }
                if (gen_rc == 0) {
                    if (gen_opts_use_sample_ex(opts)) {
                        gen_rc = tripi_engine_sample_topk_ex(tk.out_ids, tk.out_vals, tk.n_out,
                                                             eng->info.vocab, &gp, opts, &rng, &step_sres);
                        if (gen_rc == 0) next_tok = step_sres.token_id;
                        else eng->last_error = TRIPI_OPS_ERR_BACKEND;
                    } else {
                        next_tok = tripi_engine_sample_topk(tk.out_ids, tk.out_vals, tk.n_out,
                                                            eng->info.vocab, &gp, &rng);
                    }
                }
            } else {
                gen_rc = tripi_engine_body_step_ex(eng, cur, pos, eng->h_buf);
                if (gen_rc == 0) {
                    gen_rc = sample_from_h_ex(eng, eng->h_buf, -1, &gp, opts, &dec_dec, &ext, &rng,
                                              out, n_out, &next_tok, &step_sres);
                }
            }
            if (gen_rc == 0 && (next_tok < 0 || (eng->info.vocab > 0 && next_tok >= eng->info.vocab))) {
                gen_rc = TRIPI_OPS_ERR_BACKEND;
                eng->last_error = gen_rc;
            }
            if (gen_rc != 0) {
                snprintf(st.finish_reason, sizeof(st.finish_reason), "error");
                break;
            }
            cur = next_tok;
            out[n_out++] = cur;
            pos++;
            st.passes++;
            double dt_plain_ms = (tripi_eng_now_sec() - t_pass0) * 1e3;
            ph_verify_ms += dt_plain_ms;
            plain_fb_steps++;
            plain_fb_ms += dt_plain_ms;
            record_pass(&ec, dt_plain_ms, 1.0);
            bool term = emit_token_ex(&ec, eng->tok, cur, step_sres.has_logprobs ? &step_sres : NULL);
            if (!ec.stopped_by_str && !ec.stop_err) {
                if (gen_ext_commit_token(&ext, eng->tok, cur) != 0) {
                    gen_rc = TRIPI_OPS_ERR_BACKEND;
                    eng->last_error = gen_rc;
                    snprintf(st.finish_reason, sizeof(st.finish_reason), "error");
                    break;
                }
            }
            if (!ec.stop_err && gen_cite_lock_on_token(&cite_lock, eng, cur, n_out) != 0) {
                gen_rc = TRIPI_OPS_ERR_BACKEND;
                eng->last_error = gen_rc;
                snprintf(st.finish_reason, sizeof(st.finish_reason), "error");
                break;
            }
            if (term) {
                snprintf(st.finish_reason, sizeof(st.finish_reason), ec.cancelled ? "cancelled" : "stop");
                break;
            }
            if (yield_fn && ec.sdec->pending_len == 0 && n_out < gp.max_new && pos < eng->info.tmax &&
                yield_fn(yield_user)) {
                snprintf(st.finish_reason, sizeof(st.finish_reason), "yield");
                break;
            }
        }
        if (spec_bypassed_to_plain && plain_fb_steps > 0 && tripi_head_select_engine_record_fallback_cost) {
            tripi_head_select_engine_record_fallback_cost(eng, plain_fb_steps, plain_fb_ms);
        }
    }

    /* E5 Grammar finalization: distinguish TRIPI_FINISH_GRAMMAR_INCOMPLETE ("incomplete")
     * on max_tokens/context exhaustion from completed accepting EOS ("stop"). */
    if (gen_rc == 0 && ext.has_grammar && ext.gstate && !ec.cancelled) {
        if (strcmp(st.finish_reason, "length") == 0) {
            if (tripi_grammar_state_finish(ext.gstate, ext.grammar_hit_eos) == TRIPI_GRAMMAR_INCOMPLETE) {
                snprintf(st.finish_reason, sizeof(st.finish_reason), "%s", TRIPI_FINISH_GRAMMAR_INCOMPLETE);
            }
        } else if (strcmp(st.finish_reason, "stop") == 0 && !ext.grammar_hit_eos) {
            if (tripi_grammar_can_accept_eos && !tripi_grammar_can_accept_eos(ext.gstate)) {
                snprintf(st.finish_reason, sizeof(st.finish_reason), "%s", TRIPI_FINISH_GRAMMAR_INCOMPLETE);
            }
        }
    }
    gen_ext_destroy(&ext);

    if (pld_pinned) tripi_pld_end_request(eng->pld);
    free(e3_g_last);
    /* Speculation auto-gate: fold this call's controller counters into the per-engine aggregate. */
    eng->spec_gate.passes        += spec_econ.passes;
    eng->spec_gate.committed     += spec_econ.committed;
    eng->spec_gate.skipped_steps += spec_econ.skipped_steps;
    eng->spec_gate.reprobes      += spec_econ.reprobes;
    eng->spec_gate.off_events    += spec_econ.off_events;
    if (spec_econ.last_ratio_x1000 > 0.0) {
        eng->spec_gate.last_ratio_x1000 = spec_econ.last_ratio_x1000;
    }
    if (ec.stop_err && gen_rc == 0) {
        gen_rc = -1;
        snprintf(st.finish_reason, sizeof(st.finish_reason), "error");
    }
    if (gen_rc == 0) gen_rc = tripi_eng_check_backend_err(eng);
    if (has_spec_prior_key && spec_econ.adaptive_k && gen_rc == 0 && tripi_eng_check_backend_err(eng) == 0) {
        pthread_mutex_lock(&eng->spec_prior_mu);
        tripi_spec_econ_commit_to_prior(&eng->spec_prior, &spec_prior_key, &spec_econ);
        pthread_mutex_unlock(&eng->spec_prior_mu);
    }
    free_local_stop_matcher(&ec);
    /* Flush trailing UTF-8 bytes (skip when yielding mid-stream into batch slot) */
    char tail_buf[64];
    size_t fl = (strcmp(st.finish_reason, "yield") == 0) ? 0u : tripi_sdec_finish(ec.sdec, tail_buf, sizeof(tail_buf));
    if (fl > 0 && cb && !ec.cancelled && gen_rc == 0) cb(-1, tail_buf, fl, cb_user);
    if (fl > 0 && !ec.stopped_by_str && !ec.cancelled && !ec.stop_err && gen_rc == 0 &&
        strcmp(st.finish_reason, "yield") != 0) {
        (void)gen_flush_pending_lp(&ec);
    }
    gen_free_pending_lp(&ec);

    st.decode_s         = tripi_eng_now_sec() - t_dec0;
    st.generated_tokens = n_out;
    int n_dec = (n_out > 1) ? (n_out - 1) : 0;
    st.pp_tps        = (st.prefill_s > 1e-9) ? ((double)n_prompt / st.prefill_s) : 0.0;
    st.decode_tps    = (st.decode_s  > 1e-9) ? ((double)n_dec    / st.decode_s)  : 0.0;
    st.toks_per_pass = (st.passes > 0) ? ((double)n_dec / (double)st.passes) : 0.0;

    st.npu_fallback_layers      = eng->run_npu_fallbacks;
    st.gpu_head_dispatches      = eng->run_gpu_head_dispatches;
    st.npu_exposed_wait_s       = eng->run_npu_exposed_wait_s;
    {
        double pass_b = eng->est_active_bytes_per_tok;
        if (use_drafter) pass_b += eng->drafter_bytes_per_pass;
        st.logical_bytes_per_pass = pass_b;
        st.logical_bytes_per_tok  = (st.toks_per_pass > 1e-9)
                                  ? (pass_b / st.toks_per_pass) : pass_b;
        st.est_active_bytes_per_tok = st.logical_bytes_per_tok;
    }
    if (eng->npu_runner) {
        TriPiNpuMoeStats npu_st1;
        tripi_npu_moe_stats(eng->npu_runner, &npu_st1);
        st.npu_jobs_submitted = npu_st1.jobs_submitted - npu_st0.jobs_submitted;
        st.npu_jobs_completed = npu_st1.jobs_completed - npu_st0.jobs_completed;
        st.npu_exec_s         = npu_st1.total_exec_s   - npu_st0.total_exec_s;
        st.npu_map_s          = npu_st1.total_map_s    - npu_st0.total_map_s;
        st.npu_wbuf_bytes     = npu_st1.wbuf_physical_bytes;
        st.npu_dma_bytes      = npu_st1.dma_physical_bytes;
    } else if (eng->dense27b_runner) {
        TriPiDense27BStats d27_st1;
        tripi_dense27b_stats(eng->dense27b_runner, &d27_st1);
        st.npu_jobs_submitted = d27_st1.npu_jobs_submitted - d27_st0.npu_jobs_submitted;
        st.npu_jobs_completed = d27_st1.npu_jobs_completed - d27_st0.npu_jobs_completed;
        st.npu_exec_s         = d27_st1.npu_exec_s         - d27_st0.npu_exec_s;
        st.npu_exposed_wait_s = d27_st1.exposed_npu_wait_s - d27_st0.exposed_npu_wait_s;
        st.npu_wbuf_bytes     = eng->npu_needed_wbuf_bytes;
        st.npu_dma_bytes      = eng->npu_needed_dma_bytes;
    } else if (eng->gemma4_runner) {
        TriPiGemma4Stats g4_st1;
        tripi_gemma4_stats(eng->gemma4_runner, &g4_st1);
        st.npu_jobs_submitted  = g4_st1.npu_jobs_submitted  - g4_st0.npu_jobs_submitted;
        st.npu_jobs_completed  = g4_st1.npu_jobs_completed  - g4_st0.npu_jobs_completed;
        st.npu_exec_s          = g4_st1.npu_exec_s          - g4_st0.npu_exec_s;
        st.gpu_head_dispatches = g4_st1.gpu_head_dispatches - g4_st0.gpu_head_dispatches;
        st.npu_wbuf_bytes      = eng->gemma4_wbuf_bytes;
    }
    if (ec.itl_ms && ec.itl_cnt > 0) {
        qsort(ec.itl_ms, (size_t)ec.itl_cnt, sizeof(double), cmp_double_asc);
        int i50 = (int)((ec.itl_cnt - 1) * 0.50);
        int i95 = (int)((ec.itl_cnt - 1) * 0.95);
        int i99 = (int)((ec.itl_cnt - 1) * 0.99);
        st.itl_p50_ms = ec.itl_ms[i50];
        st.itl_p95_ms = ec.itl_ms[i95];
        st.itl_p99_ms = ec.itl_ms[i99];
    }
    if (ec.pass_ms && ec.pass_cnt > 0) {
        double psum = 0.0;
        for (int i = 0; i < ec.pass_cnt; i++) psum += ec.pass_ms[i];
        st.pass_mean_ms = psum / (double)ec.pass_cnt;
        qsort(ec.pass_ms, (size_t)ec.pass_cnt, sizeof(double), cmp_double_asc);
        qsort(ec.pass_toks, (size_t)ec.pass_cnt, sizeof(double), cmp_double_asc);
        int i50 = (int)((ec.pass_cnt - 1) * 0.50);
        int i95 = (int)((ec.pass_cnt - 1) * 0.95);
        int i99 = (int)((ec.pass_cnt - 1) * 0.99);
        st.pass_p50_ms   = ec.pass_ms[i50];
        st.pass_p95_ms   = ec.pass_ms[i95];
        st.pass_p99_ms   = ec.pass_ms[i99];
        st.pass_toks_p50 = ec.pass_toks[i50];
    }

    if (io_rng_state) *io_rng_state = rng;
    double dec_npu_wait_s = eng->run_npu_exposed_wait_s - dec_npu_wait0;
    if (eng->dense27b_runner) {
        TriPiDense27BStats d27_dec1;
        tripi_dense27b_stats(eng->dense27b_runner, &d27_dec1);
        dec_npu_wait_s = d27_dec1.exposed_npu_wait_s - d27_dec0.exposed_npu_wait_s;
    }
    if (dec_npu_wait_s < 0.0) dec_npu_wait_s = 0.0;
    {
        TriPiStreamStats strm1, ple1;
        memset(&strm1, 0, sizeof(strm1));
        memset(&ple1, 0, sizeof(ple1));
        if (eng->stream_store) tripi_stream_get_stats(eng->stream_store, &strm1);
        if (eng->ple_store)    tripi_stream_get_stats(eng->ple_store, &ple1);
        uint64_t d_io_ns = (strm1.io_stall_ns >= strm0.io_stall_ns ? (strm1.io_stall_ns - strm0.io_stall_ns) : 0) +
                           (strm1.ple_io_ns   >= strm0.ple_io_ns   ? (strm1.ple_io_ns   - strm0.ple_io_ns)   : 0) +
                           ((eng->ple_store && eng->ple_store != eng->stream_store && ple1.ple_io_ns >= ple0.ple_io_ns)
                                ? (ple1.ple_io_ns - ple0.ple_io_ns) : 0);
        uint64_t d_bytes = (strm1.nvme_bytes_read >= strm0.nvme_bytes_read ? (strm1.nvme_bytes_read - strm0.nvme_bytes_read) : 0) +
                           (strm1.ple_bytes_read  >= strm0.ple_bytes_read  ? (strm1.ple_bytes_read  - strm0.ple_bytes_read)  : 0) +
                           ((eng->ple_store && eng->ple_store != eng->stream_store && ple1.ple_bytes_read >= ple0.ple_bytes_read)
                                ? (ple1.ple_bytes_read - ple0.ple_bytes_read) : 0);
        double exposed_io_ms = (double)d_io_ns * 1e-6 + dec_npu_wait_s * 1e3;
        double total_dec_ms = st.decode_s * 1e3;
        double inv_tok = (n_dec > 0) ? (1.0 / (double)n_dec) : 0.0;
        TriPiGenPhaseStats ph;
        memset(&ph, 0, sizeof(ph));
        ph.committed_tokens     = n_dec;
        ph.eff_draft_k          = ph_eff_k;
        ph.spec_gate_state      = !spec_gate ? 0
                                : ((spec_econ.backoff_skip > 0 || spec_econ.off) ? 2
                                : (spec_econ.ema_plain_ms <= 0.0 ? 3 : 1));
        ph.spec_skipped_steps   = spec_econ.skipped_steps;
        ph.spec_reprobes        = spec_econ.reprobes;
        ph.draft_ms             = ph_draft_ms;
        ph.verify_ms            = ph_verify_ms;
        ph.rollback_ms          = ph_rollback_ms;
        ph.exposed_io_ms        = exposed_io_ms;
        ph.total_decode_ms      = total_dec_ms;
        ph.draft_ms_per_tok     = ph_draft_ms * inv_tok;
        ph.verify_ms_per_tok    = ph_verify_ms * inv_tok;
        ph.rollback_ms_per_tok  = ph_rollback_ms * inv_tok;
        ph.exposed_io_ms_per_tok = exposed_io_ms * inv_tok;
        ph.total_ms_per_tok     = total_dec_ms * inv_tok;
        ph.stream_read_bytes    = d_bytes;
        ph.stream_bytes_per_tok = (double)d_bytes * inv_tok;
        ph.valid                = true;
        eng->last_phase_stats   = ph;
    }
    if (spf_prof) {
        tripi_spec_prefill_mark_complete(spf_prof, tripi_spec_prefill_now_ms());
        tripi_gemma4_set_spec_prefill_profile(eng->gemma4_runner, NULL);
    }
    if (out_stats) *out_stats = st;
    if (gen_rc != 0) {
        return gen_rc;
    }
    if (out_ids_opt) {
        int32_t *copy = (int32_t *)malloc((size_t)(n_out > 0 ? n_out : 1) * sizeof(int32_t));
        if (!copy) return -1;
        if (n_out > 0) memcpy(copy, out, (size_t)n_out * sizeof(int32_t));
        *out_ids_opt = copy;
        if (out_n_ids_opt) *out_n_ids_opt = n_out;
    }
    return 0;
}

int tripi_engine_generate_embeds_handoff_opts(
    TriPiEngine *eng,
    const int32_t *prompt_ids,
    const float *prompt_embeds_opt,
    int n_prompt,
    const TriPiGenParams *params,
    const TriPiReqOptions *opts,
    TriPiTokenCallback cb,
    void *cb_user,
    TriPiYieldCheck yield_fn,
    void *yield_user,
    uint64_t *io_rng_state,
    TriPiGenEmitHandoff *handoff_opt,
    int32_t **out_ids_opt,
    int *out_n_ids_opt,
    TriPiGenStats *out_stats
) {
    int rc = generate_embeds_handoff_impl(eng, prompt_ids, prompt_embeds_opt, n_prompt, 0, false,
                                          params, opts,
                                          cb, cb_user, yield_fn, yield_user, io_rng_state, handoff_opt,
                                          out_ids_opt, out_n_ids_opt, out_stats);
    if (tripi_engine_clear_mrope) tripi_engine_clear_mrope(eng);
    return rc;
}

int tripi_engine_generate_gemma4_resume_opts(
    TriPiEngine *eng,
    const int32_t *prompt_ids,
    int n_prompt,
    int resume_pos,
    const TriPiGenParams *params,
    const TriPiReqOptions *opts,
    TriPiTokenCallback cb,
    void *cb_user,
    TriPiYieldCheck yield_fn,
    void *yield_user,
    uint64_t *io_rng_state,
    TriPiGenEmitHandoff *handoff_opt,
    int32_t **out_ids_opt,
    int *out_n_ids_opt,
    TriPiGenStats *out_stats
) {
    int rc = generate_embeds_handoff_impl(eng, prompt_ids, NULL, n_prompt, resume_pos, false,
                                          params, opts,
                                          cb, cb_user, yield_fn, yield_user, io_rng_state, handoff_opt,
                                          out_ids_opt, out_n_ids_opt, out_stats);
    if (tripi_engine_clear_mrope) tripi_engine_clear_mrope(eng);
    return rc;
}

int tripi_engine_generate_embeds_resume_opts(
    TriPiEngine *eng,
    const int32_t *prompt_ids,
    const float *prompt_embeds_opt,
    int n_prompt,
    int resume_pos,
    const TriPiGenParams *params,
    const TriPiReqOptions *opts,
    TriPiTokenCallback cb,
    void *cb_user,
    TriPiYieldCheck yield_fn,
    void *yield_user,
    uint64_t *io_rng_state,
    TriPiGenEmitHandoff *handoff_opt,
    int32_t **out_ids_opt,
    int *out_n_ids_opt,
    TriPiGenStats *out_stats
) {
    int rc = generate_embeds_handoff_impl(eng, prompt_ids, prompt_embeds_opt, n_prompt, resume_pos, false,
                                          params, opts,
                                          cb, cb_user, yield_fn, yield_user, io_rng_state, handoff_opt,
                                          out_ids_opt, out_n_ids_opt, out_stats);
    if (tripi_engine_clear_mrope) tripi_engine_clear_mrope(eng);
    return rc;
}

int tripi_engine_generate_gemma4_from_kv_opts(
    TriPiEngine *eng,
    const int32_t *prompt_ids,
    int n_prompt,
    int kv_injected_pos,
    const TriPiGenParams *params,
    const TriPiReqOptions *opts,
    TriPiTokenCallback cb,
    void *cb_user,
    TriPiYieldCheck yield_fn,
    void *yield_user,
    uint64_t *io_rng_state,
    TriPiGenEmitHandoff *handoff_opt,
    int32_t **out_ids_opt,
    int *out_n_ids_opt,
    TriPiGenStats *out_stats
) {
    int rc = generate_embeds_handoff_impl(eng, prompt_ids, NULL, n_prompt, kv_injected_pos, true,
                                          params, opts,
                                          cb, cb_user, yield_fn, yield_user, io_rng_state, handoff_opt,
                                          out_ids_opt, out_n_ids_opt, out_stats);
    /* Muse continuation must not leak injected KV or kv_min_pos into a later unpaged request. */
    if (eng && tripi_engine_info_is_muse_mkkv(&eng->info)) {
        tripi_engine_reset(eng);
    }
    return rc;
}

int tripi_engine_generate_from_kv_opts(
    TriPiEngine *eng,
    const int32_t *prompt_ids,
    int n_prompt,
    int kv_injected_pos,
    const TriPiGenParams *params,
    const TriPiReqOptions *opts,
    TriPiTokenCallback cb,
    void *cb_user,
    TriPiYieldCheck yield_fn,
    void *yield_user,
    uint64_t *io_rng_state,
    TriPiGenEmitHandoff *handoff_opt,
    int32_t **out_ids_opt,
    int *out_n_ids_opt,
    TriPiGenStats *out_stats
) {
    return tripi_engine_generate_gemma4_from_kv_opts(eng, prompt_ids, n_prompt, kv_injected_pos,
                                                     params, opts, cb, cb_user, yield_fn, yield_user,
                                                     io_rng_state, handoff_opt,
                                                     out_ids_opt, out_n_ids_opt, out_stats);
}

int tripi_engine_generate_embeds_opts(
    TriPiEngine *eng,
    const int32_t *prompt_ids,
    const float *prompt_embeds_opt,
    int n_prompt,
    const TriPiGenParams *params,
    const TriPiReqOptions *opts,
    TriPiTokenCallback cb,
    void *cb_user,
    int32_t **out_ids_opt,
    int *out_n_ids_opt,
    TriPiGenStats *out_stats
) {
    return tripi_engine_generate_embeds_handoff_opts(eng, prompt_ids, prompt_embeds_opt, n_prompt,
                                                     params, opts,
                                                     cb, cb_user, NULL, NULL, NULL, NULL,
                                                     out_ids_opt, out_n_ids_opt, out_stats);
}

int tripi_engine_generate_ids_opts(
    TriPiEngine *eng,
    const int32_t *prompt_ids,
    int n_prompt,
    const TriPiGenParams *params,
    const TriPiReqOptions *opts,
    TriPiTokenCallback cb,
    void *cb_user,
    int32_t **out_ids_opt,
    int *out_n_ids_opt,
    TriPiGenStats *out_stats
) {
    return tripi_engine_generate_embeds_opts(eng, prompt_ids, NULL, n_prompt, params, opts,
                                             cb, cb_user, out_ids_opt, out_n_ids_opt, out_stats);
}

int tripi_engine_generate_embeds_handoff(
    TriPiEngine *eng,
    const int32_t *prompt_ids,
    const float *prompt_embeds_opt,
    int n_prompt,
    const TriPiGenParams *params,
    TriPiTokenCallback cb,
    void *cb_user,
    TriPiYieldCheck yield_fn,
    void *yield_user,
    uint64_t *io_rng_state,
    TriPiGenEmitHandoff *handoff_opt,
    int32_t **out_ids_opt,
    int *out_n_ids_opt,
    TriPiGenStats *out_stats
) {
    return tripi_engine_generate_embeds_handoff_opts(eng, prompt_ids, prompt_embeds_opt, n_prompt,
                                                     params, NULL,
                                                     cb, cb_user, yield_fn, yield_user,
                                                     io_rng_state, handoff_opt,
                                                     out_ids_opt, out_n_ids_opt, out_stats);
}

int tripi_engine_generate_gemma4_resume(
    TriPiEngine *eng,
    const int32_t *prompt_ids,
    int n_prompt,
    int resume_pos,
    const TriPiGenParams *params,
    TriPiTokenCallback cb,
    void *cb_user,
    TriPiYieldCheck yield_fn,
    void *yield_user,
    uint64_t *io_rng_state,
    TriPiGenEmitHandoff *handoff_opt,
    int32_t **out_ids_opt,
    int *out_n_ids_opt,
    TriPiGenStats *out_stats
) {
    return tripi_engine_generate_gemma4_resume_opts(eng, prompt_ids, n_prompt, resume_pos,
                                                    params, NULL,
                                                    cb, cb_user, yield_fn, yield_user,
                                                    io_rng_state, handoff_opt,
                                                    out_ids_opt, out_n_ids_opt, out_stats);
}

int tripi_engine_generate_gemma4_from_kv(
    TriPiEngine *eng,
    const int32_t *prompt_ids,
    int n_prompt,
    int kv_injected_pos,
    const TriPiGenParams *params,
    TriPiTokenCallback cb,
    void *cb_user,
    TriPiYieldCheck yield_fn,
    void *yield_user,
    uint64_t *io_rng_state,
    TriPiGenEmitHandoff *handoff_opt,
    int32_t **out_ids_opt,
    int *out_n_ids_opt,
    TriPiGenStats *out_stats
) {
    return tripi_engine_generate_gemma4_from_kv_opts(eng, prompt_ids, n_prompt, kv_injected_pos,
                                                     params, NULL,
                                                     cb, cb_user, yield_fn, yield_user,
                                                     io_rng_state, handoff_opt,
                                                     out_ids_opt, out_n_ids_opt, out_stats);
}

int tripi_engine_generate_embeds_ex(
    TriPiEngine *eng,
    const int32_t *prompt_ids,
    const float *prompt_embeds_opt,
    int n_prompt,
    const TriPiGenParams *params,
    TriPiTokenCallback cb,
    void *cb_user,
    TriPiYieldCheck yield_fn,
    void *yield_user,
    uint64_t *io_rng_state,
    int32_t **out_ids_opt,
    int *out_n_ids_opt,
    TriPiGenStats *out_stats
) {
    return tripi_engine_generate_embeds_handoff(eng, prompt_ids, prompt_embeds_opt, n_prompt, params,
                                                cb, cb_user, yield_fn, yield_user, io_rng_state, NULL,
                                                out_ids_opt, out_n_ids_opt, out_stats);
}

int tripi_engine_generate_embeds(
    TriPiEngine *eng,
    const int32_t *prompt_ids,
    const float *prompt_embeds_opt,
    int n_prompt,
    const TriPiGenParams *params,
    TriPiTokenCallback cb,
    void *cb_user,
    int32_t **out_ids_opt,
    int *out_n_ids_opt,
    TriPiGenStats *out_stats
) {
    return tripi_engine_generate_embeds_ex(eng, prompt_ids, prompt_embeds_opt, n_prompt, params,
                                           cb, cb_user, NULL, NULL, NULL,
                                           out_ids_opt, out_n_ids_opt, out_stats);
}

int tripi_engine_generate_ids(
    TriPiEngine *eng,
    const int32_t *prompt_ids,
    int n_prompt,
    const TriPiGenParams *params,
    TriPiTokenCallback cb,
    void *cb_user,
    int32_t **out_ids_opt,
    int *out_n_ids_opt,
    TriPiGenStats *out_stats
) {
    return tripi_engine_generate_embeds(eng, prompt_ids, NULL, n_prompt, params,
                                        cb, cb_user, out_ids_opt, out_n_ids_opt, out_stats);
}

bool tripi_engine_last_phase_stats(const TriPiEngine *eng, TriPiGenPhaseStats *out) {
    if (!eng || !out) return false;
    *out = eng->last_phase_stats;
    return eng->last_phase_stats.valid;
}
