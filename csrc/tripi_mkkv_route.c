/*
 * tripi_mkkv_route.c - Opt-In Automatic Resident MKKV Page Routing (R6).
 *
 * Server-only module: never exported in libtripi_engine.map, zero abort()/exit(),
 * thread-safe stats/telemetry under pthread_mutex_t.
 */
#include "tripi_mkkv_route.h"

#include <ctype.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct TriPiMkkvRouter {
    pthread_mutex_t      mu;
    TriPiMkkvRouteConfig cfg;
    TriPiMkkvRouteStats  stats;
};

/* ============================================================================
 * Helpers & Enum Parsing
 * ============================================================================ */

static void set_detail(char *buf, size_t cap, const char *fmt, ...) {
    if (!buf || cap == 0u || !fmt) return;
    va_list ap;
    va_start(ap, fmt);
    (void)vsnprintf(buf, cap, fmt, ap);
    va_end(ap);
}

static bool ascii_ieq(const char *a, const char *b) {
    if (!a || !b) return false;
    while (*a && *b) {
        if (tolower((unsigned char)*a) != tolower((unsigned char)*b)) return false;
        a++;
        b++;
    }
    return *a == '\0' && *b == '\0';
}

static double sanitize_nonneg(double v, double fallback) {
    if (!isfinite(v) || v < 0.0) return fallback;
    return v;
}

static double sanitize_pos(double v, double fallback) {
    if (!isfinite(v) || v <= 0.0) return fallback;
    return v;
}

bool tripi_mkkv_route_checked_add_u64(uint64_t a, uint64_t b, uint64_t *out) {
    if (b > UINT64_MAX - a) return true;
    if (out) *out = a + b;
    return false;
}

void tripi_mkkv_route_config_default(TriPiMkkvRouteConfig *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->mode                      = TRIPI_MKKV_ROUTE_MODE_OFF;
    cfg->allowed_modes             = TRIPI_MKKV_ROUTE_ALLOWED_PROVEN_MASK;
    cfg->allowed_quant_mask        = (uint8_t)(TRIPI_MKKV_QUANT_MASK_BF16 |
                                               TRIPI_MKKV_QUANT_MASK_INT8_G32 |
                                               TRIPI_MKKV_QUANT_MASK_INT4_G32);
    cfg->min_page_tokens           = TRIPI_MKKV_ROUTE_DEFAULT_MIN_TOKENS;
    cfg->max_page_tokens           = TRIPI_MKKV_ROUTE_DEFAULT_MAX_TOKENS;
    cfg->max_global_page_tokens    = TRIPI_MKKV_ROUTE_DEFAULT_MAX_GLOBAL_TOKENS;
    cfg->min_dominant_score        = TRIPI_MKKV_ROUTE_DEFAULT_MIN_SCORE;
    cfg->min_dominant_margin       = TRIPI_MKKV_ROUTE_DEFAULT_MIN_MARGIN;
    cfg->prefill_ms_per_tok        = TRIPI_MKKV_ROUTE_DEFAULT_PREFILL_MS_TOK;
    cfg->dequant_ms_per_tok_bf16   = 0.030;
    cfg->dequant_ms_per_tok_i8     = 0.045;
    cfg->dequant_ms_per_tok_i4     = 0.055;
    cfg->inject_fixed_ms           = 4.0;
    cfg->checkpoint_save_value_ms  = 25.0;
    cfg->batch_penalty_per_peer_ms = TRIPI_MKKV_ROUTE_DEFAULT_BATCH_PEN_MS;
    cfg->min_net_savings_ms        = TRIPI_MKKV_ROUTE_DEFAULT_MIN_SAVINGS_MS;
    cfg->min_rel_ttft_gain         = TRIPI_MKKV_ROUTE_DEFAULT_MIN_REL_GAIN;
}

int tripi_mkkv_route_mode_parse(const char *s, TriPiMkkvRouteMode *out) {
    if (!s || !s[0] || !out) return -1;
    if (ascii_ieq(s, "off") || strcmp(s, "0") == 0 || ascii_ieq(s, "false")) {
        *out = TRIPI_MKKV_ROUTE_MODE_OFF;
        return 0;
    }
    if (ascii_ieq(s, "shadow")) {
        *out = TRIPI_MKKV_ROUTE_MODE_SHADOW;
        return 0;
    }
    if (ascii_ieq(s, "on") || strcmp(s, "1") == 0 || ascii_ieq(s, "true")) {
        *out = TRIPI_MKKV_ROUTE_MODE_ON;
        return 0;
    }
    return -1;
}

const char *tripi_mkkv_route_mode_name(TriPiMkkvRouteMode mode) {
    switch (mode) {
        case TRIPI_MKKV_ROUTE_MODE_OFF:    return "off";
        case TRIPI_MKKV_ROUTE_MODE_SHADOW: return "shadow";
        case TRIPI_MKKV_ROUTE_MODE_ON:     return "on";
        default:                           return "unknown";
    }
}

const char *tripi_mkkv_route_reason_str(TriPiMkkvRouteReason r) {
    switch (r) {
        case TRIPI_MKKV_ROUTE_REASON_NONE:                    return "none";
        case TRIPI_MKKV_ROUTE_REASON_ROUTED:                  return "routed";
        case TRIPI_MKKV_ROUTE_REASON_SHADOW_WOULD_ROUTE:      return "shadow_would_route";
        case TRIPI_MKKV_ROUTE_REASON_DISABLED:                return "disabled";
        case TRIPI_MKKV_ROUTE_REASON_INVALID_INPUT:           return "invalid_input";
        case TRIPI_MKKV_ROUTE_REASON_UNSUPPORTED_MODEL:       return "unsupported_model";
        case TRIPI_MKKV_ROUTE_REASON_EXPLICIT_MANUAL_MKKV:    return "explicit_manual_mkkv";
        case TRIPI_MKKV_ROUTE_REASON_HAS_MEDIA:               return "has_media";
        case TRIPI_MKKV_ROUTE_REASON_COUNT_ONLY:              return "count_only";
        case TRIPI_MKKV_ROUTE_REASON_RECALL_DISABLED:         return "recall_disabled";
        case TRIPI_MKKV_ROUTE_REASON_INCOMPATIBLE_OPTIONS:    return "incompatible_options";
        case TRIPI_MKKV_ROUTE_REASON_UNAUTHORIZED:            return "unauthorized";
        case TRIPI_MKKV_ROUTE_REASON_NO_DOMINANT_DOC:         return "no_dominant_doc";
        case TRIPI_MKKV_ROUTE_REASON_APPROX_MODE_EXCLUDED:    return "approx_mode_excluded";
        case TRIPI_MKKV_ROUTE_REASON_PREFIX_MISMATCH:         return "prefix_mismatch";
        case TRIPI_MKKV_ROUTE_REASON_EMPTY_TAIL:              return "empty_tail";
        case TRIPI_MKKV_ROUTE_REASON_CACHE_MISS:              return "cache_miss";
        case TRIPI_MKKV_ROUTE_REASON_UNTRUSTED_PROVENANCE:    return "untrusted_provenance";
        case TRIPI_MKKV_ROUTE_REASON_QUANT_NOT_ALLOWED:       return "quant_not_allowed";
        case TRIPI_MKKV_ROUTE_REASON_SIZE_OUT_OF_RANGE:       return "size_out_of_range";
        case TRIPI_MKKV_ROUTE_REASON_CTX_MISMATCH:            return "ctx_mismatch";
        case TRIPI_MKKV_ROUTE_REASON_NUMERIC_OR_GEOM_INVALID: return "numeric_or_geom_invalid";
        case TRIPI_MKKV_ROUTE_REASON_CAPACITY_OVERFLOW:       return "capacity_overflow";
        case TRIPI_MKKV_ROUTE_REASON_CAPACITY_WINDOW:         return "capacity_window";
        case TRIPI_MKKV_ROUTE_REASON_CAPACITY_RING:           return "capacity_ring";
        case TRIPI_MKKV_ROUTE_REASON_CAPACITY_LOCAL_RING:     return "capacity_local_ring";
        case TRIPI_MKKV_ROUTE_REASON_CAPACITY_TMAX:           return "capacity_tmax";
        case TRIPI_MKKV_ROUTE_REASON_NO_GEN_ROOM:             return "no_gen_room";
        case TRIPI_MKKV_ROUTE_REASON_OPPORTUNITY_COST:        return "opportunity_cost";
        default:                                              return "unknown";
    }
}

int tripi_mkkv_route_resolve_mode(bool cli_on, bool cli_shadow,
                                  const char *env_val,
                                  TriPiMkkvRouteMode *out_mode) {
    if (!out_mode) return -1;
    if (cli_on && cli_shadow) return -1;
    if (cli_on) {
        *out_mode = TRIPI_MKKV_ROUTE_MODE_ON;
        return 0;
    }
    if (cli_shadow) {
        *out_mode = TRIPI_MKKV_ROUTE_MODE_SHADOW;
        return 0;
    }
    if (env_val && env_val[0]) {
        return tripi_mkkv_route_mode_parse(env_val, out_mode);
    }
    *out_mode = TRIPI_MKKV_ROUTE_MODE_OFF;
    return 0;
}

int tripi_mkkv_route_resolve_mode_env(bool cli_on, bool cli_shadow,
                                      const char *env_mongrelkv,
                                      const char *env_legacy_mkkv,
                                      TriPiMkkvRouteMode *out_mode) {
    if (!out_mode) return -1;
    if (cli_on && cli_shadow) return -1;
    if (cli_on) {
        *out_mode = TRIPI_MKKV_ROUTE_MODE_ON;
        return 0;
    }
    if (cli_shadow) {
        *out_mode = TRIPI_MKKV_ROUTE_MODE_SHADOW;
        return 0;
    }
    bool has_new = (env_mongrelkv && env_mongrelkv[0]);
    bool has_old = (env_legacy_mkkv && env_legacy_mkkv[0]);
    if (has_new && has_old) {
        TriPiMkkvRouteMode m_new = TRIPI_MKKV_ROUTE_MODE_OFF;
        TriPiMkkvRouteMode m_old = TRIPI_MKKV_ROUTE_MODE_OFF;
        if (tripi_mkkv_route_mode_parse(env_mongrelkv, &m_new) != 0) return -1;
        if (tripi_mkkv_route_mode_parse(env_legacy_mkkv, &m_old) != 0) return -1;
        if (m_new != m_old) return -1;
        *out_mode = m_new;
        return 0;
    }
    if (has_new) return tripi_mkkv_route_mode_parse(env_mongrelkv, out_mode);
    if (has_old) return tripi_mkkv_route_mode_parse(env_legacy_mkkv, out_mode);
    *out_mode = TRIPI_MKKV_ROUTE_MODE_OFF;
    return 0;
}

/* ============================================================================
 * Overflow-Safe Checked Capacity Verification
 * ============================================================================ */

TriPiMkkvRouteReason tripi_mkkv_route_check_capacity(
    int64_t pos_offset,
    uint64_t page_tokens,
    uint64_t tail_tokens,
    int64_t max_new,
    bool has_local,
    int32_t local_kv_ring,
    int32_t global_kv_ring,
    int32_t kv_window,
    int32_t tmax,
    char *detail,
    size_t detail_cap
) {
    if (pos_offset < 0 || page_tokens == 0u) {
        set_detail(detail, detail_cap, "invalid pos_offset=%lld or page_tokens=%llu",
                   (long long)pos_offset, (unsigned long long)page_tokens);
        return TRIPI_MKKV_ROUTE_REASON_CAPACITY_OVERFLOW;
    }
    if (tail_tokens == 0u) {
        set_detail(detail, detail_cap, "remaining tail_tokens must be >= 1");
        return TRIPI_MKKV_ROUTE_REASON_EMPTY_TAIL;
    }
    if (max_new <= 0) {
        set_detail(detail, detail_cap, "positive generation room (max_new >= 1) required");
        return TRIPI_MKKV_ROUTE_REASON_NO_GEN_ROOM;
    }
    if (global_kv_ring <= 0 || tmax <= 0) {
        set_detail(detail, detail_cap, "invalid runner ring=%d or tmax=%d", global_kv_ring, tmax);
        return TRIPI_MKKV_ROUTE_REASON_UNSUPPORTED_MODEL;
    }

    uint64_t u_off = (uint64_t)pos_offset;
    uint64_t u_gen = (uint64_t)max_new;
    uint64_t kv_end = 0u;
    uint64_t total_prompt = 0u;
    uint64_t total_with_gen = 0u;

    if (tripi_mkkv_route_checked_add_u64(u_off, page_tokens, &kv_end) ||
        tripi_mkkv_route_checked_add_u64(kv_end, tail_tokens, &total_prompt) ||
        tripi_mkkv_route_checked_add_u64(total_prompt, u_gen, &total_with_gen) ||
        u_off > (uint64_t)INT32_MAX ||
        u_gen > (uint64_t)INT32_MAX ||
        total_prompt > (uint64_t)INT32_MAX ||
        total_with_gen > (uint64_t)INT64_MAX) {
        set_detail(detail, detail_cap, "checked integer overflow in offset+page+tail+max_new");
        return TRIPI_MKKV_ROUTE_REASON_CAPACITY_OVERFLOW;
    }

    if (has_local) {
        if (local_kv_ring <= 0 || kv_end > (uint64_t)local_kv_ring) {
            set_detail(detail, detail_cap, "offset+page (%llu) exceeds local_kv_ring (%d)",
                       (unsigned long long)kv_end, local_kv_ring);
            return TRIPI_MKKV_ROUTE_REASON_CAPACITY_LOCAL_RING;
        }
    }

    if (kv_window > 0 && total_prompt > (uint64_t)kv_window) {
        set_detail(detail, detail_cap, "offset+page+tail (%llu) exceeds kv_window (%d)",
                   (unsigned long long)total_prompt, kv_window);
        return TRIPI_MKKV_ROUTE_REASON_CAPACITY_WINDOW;
    }

    /* Strict `< global_kv_ring`, matching tripi_gemma4_inject_mkkv_v2 and tripi_server.c. */
    if (total_prompt >= (uint64_t)global_kv_ring) {
        set_detail(detail, detail_cap, "offset+page+tail (%llu) must be strictly < global_kv_ring (%d)",
                   (unsigned long long)total_prompt, global_kv_ring);
        return TRIPI_MKKV_ROUTE_REASON_CAPACITY_RING;
    }

    /* Strict `< tmax` with positive generation room (`total_prompt + max_new <= tmax`). */
    if (total_prompt >= (uint64_t)tmax || total_with_gen > (uint64_t)tmax) {
        set_detail(detail, detail_cap, "offset+page+tail (%llu) + max_new (%llu) exceeds tmax (%d)",
                   (unsigned long long)total_prompt, (unsigned long long)u_gen, tmax);
        return TRIPI_MKKV_ROUTE_REASON_CAPACITY_TMAX;
    }

    return TRIPI_MKKV_ROUTE_REASON_NONE;
}

/* ============================================================================
 * Router Lifecycle
 * ============================================================================ */

TriPiMkkvRouter *tripi_mkkv_router_create(const TriPiMkkvRouteConfig *cfg) {
    TriPiMkkvRouter *r = (TriPiMkkvRouter *)calloc(1u, sizeof(TriPiMkkvRouter));
    if (!r) return NULL;
    if (pthread_mutex_init(&r->mu, NULL) != 0) {
        free(r);
        return NULL;
    }

    tripi_mkkv_route_config_default(&r->cfg);
    if (cfg) {
        r->cfg.mode = (cfg->mode == TRIPI_MKKV_ROUTE_MODE_ON ||
                       cfg->mode == TRIPI_MKKV_ROUTE_MODE_SHADOW ||
                       cfg->mode == TRIPI_MKKV_ROUTE_MODE_OFF)
                    ? cfg->mode : TRIPI_MKKV_ROUTE_MODE_OFF;
        /* Strictly mask allowed_modes to proven zero-offset Bolt E4B scopes only. */
        r->cfg.allowed_modes = (cfg->allowed_modes & TRIPI_MKKV_ROUTE_ALLOWED_PROVEN_MASK);
        /* Permit 2-plane quantization formats (legacy BF16/INT8/INT4 + opt-in FWHT IDs 4 & 5);
         * 1-plane MLA bits remain excluded from 2-plane Gemma-4 auto-routing. */
        uint8_t valid_qmask = (uint8_t)(TRIPI_MKKV_QUANT_MASK_BF16 |
                                        TRIPI_MKKV_QUANT_MASK_INT8_G32 |
                                        TRIPI_MKKV_QUANT_MASK_INT4_G32 |
                                        TRIPI_MKKV_QUANT_MASK_K_INT8_V_INT4_G32_FWHT |
                                        TRIPI_MKKV_QUANT_MASK_K_INT4_V_INT4_G32_FWHT);
        r->cfg.allowed_quant_mask        = (uint8_t)(cfg->allowed_quant_mask & valid_qmask);
        r->cfg.min_page_tokens           = (cfg->min_page_tokens > 0u) ? cfg->min_page_tokens : TRIPI_MKKV_ROUTE_DEFAULT_MIN_TOKENS;
        r->cfg.max_page_tokens           = (cfg->max_page_tokens >= r->cfg.min_page_tokens) ? cfg->max_page_tokens : r->cfg.min_page_tokens;
        uint32_t max_glob = (cfg->max_global_page_tokens > 0u)
                          ? cfg->max_global_page_tokens
                          : TRIPI_MKKV_ROUTE_DEFAULT_MAX_GLOBAL_TOKENS;
        if (max_glob < r->cfg.min_page_tokens) max_glob = r->cfg.min_page_tokens;
        r->cfg.max_global_page_tokens    = max_glob;
        r->cfg.min_dominant_score        = sanitize_nonneg(cfg->min_dominant_score, TRIPI_MKKV_ROUTE_DEFAULT_MIN_SCORE);
        r->cfg.min_dominant_margin       = sanitize_nonneg(cfg->min_dominant_margin, TRIPI_MKKV_ROUTE_DEFAULT_MIN_MARGIN);
        r->cfg.prefill_ms_per_tok        = sanitize_pos(cfg->prefill_ms_per_tok, TRIPI_MKKV_ROUTE_DEFAULT_PREFILL_MS_TOK);
        r->cfg.dequant_ms_per_tok_bf16   = sanitize_nonneg(cfg->dequant_ms_per_tok_bf16, 0.030);
        r->cfg.dequant_ms_per_tok_i8     = sanitize_nonneg(cfg->dequant_ms_per_tok_i8, 0.045);
        r->cfg.dequant_ms_per_tok_i4     = sanitize_nonneg(cfg->dequant_ms_per_tok_i4, 0.055);
        r->cfg.inject_fixed_ms           = sanitize_nonneg(cfg->inject_fixed_ms, 4.0);
        r->cfg.checkpoint_save_value_ms  = sanitize_nonneg(cfg->checkpoint_save_value_ms, 25.0);
        r->cfg.batch_penalty_per_peer_ms = sanitize_nonneg(cfg->batch_penalty_per_peer_ms, TRIPI_MKKV_ROUTE_DEFAULT_BATCH_PEN_MS);
        r->cfg.min_net_savings_ms        = sanitize_nonneg(cfg->min_net_savings_ms, TRIPI_MKKV_ROUTE_DEFAULT_MIN_SAVINGS_MS);
        r->cfg.min_rel_ttft_gain         = sanitize_nonneg(cfg->min_rel_ttft_gain, TRIPI_MKKV_ROUTE_DEFAULT_MIN_REL_GAIN);
    }
    r->stats.mode = r->cfg.mode;
    return r;
}

void tripi_mkkv_router_destroy(TriPiMkkvRouter *router) {
    if (!router) return;
    pthread_mutex_destroy(&router->mu);
    free(router);
}

TriPiMkkvRouteMode tripi_mkkv_router_mode(const TriPiMkkvRouter *router) {
    if (!router) return TRIPI_MKKV_ROUTE_MODE_OFF;
    return router->cfg.mode;
}

/* ============================================================================
 * Internal Decision Helpers
 * ============================================================================ */

static void record_decision_stats(TriPiMkkvRouter *router, const TriPiMkkvRouteDecision *d) {
    if (!router || !d) return;
    pthread_mutex_lock(&router->mu);
    router->stats.decisions_total++;
    if ((unsigned)d->reason < (unsigned)TRIPI_MKKV_ROUTE_REASON_COUNT) {
        router->stats.by_reason[d->reason]++;
    }
    if (d->use_mkkv) {
        router->stats.routed_total++;
        if (isfinite(d->net_savings_ms) && d->net_savings_ms > 0.0) {
            router->stats.total_expected_savings_ms += d->net_savings_ms;
        }
    } else if (d->mode == TRIPI_MKKV_ROUTE_MODE_SHADOW) {
        if (d->shadow_would_route) {
            router->stats.shadow_would_route_total++;
        } else {
            router->stats.shadow_fallback_total++;
        }
        router->stats.fallback_text_total++;
    } else {
        router->stats.fallback_text_total++;
    }
    double opp = d->lost_prefix_reuse_ms + d->lost_checkpoint_save_ms +
                 d->batching_opportunity_cost_ms + d->queue_delay_cost_ms;
    if (isfinite(opp) && opp > 0.0) {
        router->stats.total_opportunity_cost_ms += opp;
    }
    pthread_mutex_unlock(&router->mu);
}

static bool has_incompatible_req_opts(const TriPiMkkvRouteInput *in, char *detail, size_t cap) {
    if (in->has_incompatible_lora) {
        set_detail(detail, cap, "incompatible LoRA adapter active");
        return true;
    }
    if (in->has_beam_search) {
        set_detail(detail, cap, "beam search incompatible with resident MKKV auto-route");
        return true;
    }
    if (in->has_literal_hints) {
        set_detail(detail, cap, "literal hints incompatible with resident MKKV auto-route");
        return true;
    }
    if (in->n_choices > 1) {
        set_detail(detail, cap, "multi-choice n=%d incompatible with resident MKKV auto-route", in->n_choices);
        return true;
    }
    const TriPiReqOptions *opts = in->req_opts;
    if (!opts) return false;
    if (opts->constraint_kind != TRIPI_CONSTRAINT_NONE) {
        set_detail(detail, cap, "constrained decoding (grammar/schema/regex) excluded from MKKV auto-route");
        return true;
    }
    if (opts->n_adapters > 0u) {
        set_detail(detail, cap, "request-selected LoRA adapter(s) excluded from Gemma-4 MKKV auto-route");
        return true;
    }
    if (opts->choice_index > 0u) {
        set_detail(detail, cap, "secondary multi-choice branch excluded from MKKV auto-route");
        return true;
    }
    return false;
}

typedef struct {
    const char *doc_id;
    const char *doc_rev;
    double      max_score;
    bool        authorized;
} AggDoc;

/* Find single dominant authorized document across up to 64 distinct candidates.
 * Multiple chunks from the SAME doc_id aggregate by max score rather than competing.
 * Fails closed if the top-scoring document is unauthorized or lacks score dominance. */
static TriPiMkkvRouteReason select_dominant_doc(
    const TriPiMkkvRouteInput *in,
    const TriPiMkkvRouteConfig *cfg,
    const char **out_doc_id,
    const char **out_doc_rev,
    double *out_top_score,
    double *out_second_score,
    char *detail,
    size_t detail_cap
) {
    *out_doc_id       = NULL;
    *out_doc_rev      = NULL;
    *out_top_score    = 0.0;
    *out_second_score = 0.0;

    if (!in->candidates || in->n_candidates == 0u) {
        set_detail(detail, detail_cap, "no recall candidates available");
        return TRIPI_MKKV_ROUTE_REASON_NO_DOMINANT_DOC;
    }

    AggDoc docs[64];
    size_t n_docs = 0u;
    size_t scan_n = (in->n_candidates < 256u) ? in->n_candidates : 256u;

    for (size_t i = 0u; i < scan_n; i++) {
        const TriPiMkkvRouteDocCandidate *c = &in->candidates[i];
        if (!c->doc_id || !c->doc_id[0] || !tripi_mkkv_cache_doc_id_valid(c->doc_id)) {
            continue;
        }
        if (!isfinite(c->score) || c->score <= 0.0) continue;

        size_t found = n_docs;
        for (size_t j = 0u; j < n_docs; j++) {
            if (strcmp(docs[j].doc_id, c->doc_id) == 0) {
                found = j;
                break;
            }
        }
        if (found < n_docs) {
            if (c->score > docs[found].max_score) {
                docs[found].max_score = c->score;
                docs[found].doc_rev   = c->doc_rev;
            }
            /* Fail closed: if ANY record for this doc_id is unauthorized, treat doc unauthorized. */
            if (!c->authorized) docs[found].authorized = false;
        } else if (n_docs < 64u) {
            docs[n_docs].doc_id     = c->doc_id;
            docs[n_docs].doc_rev    = c->doc_rev;
            docs[n_docs].max_score  = c->score;
            docs[n_docs].authorized = c->authorized;
            n_docs++;
        }
    }

    if (n_docs == 0u) {
        set_detail(detail, detail_cap, "no valid scored document candidates");
        return TRIPI_MKKV_ROUTE_REASON_NO_DOMINANT_DOC;
    }

    size_t top_i = 0u;
    for (size_t i = 1u; i < n_docs; i++) {
        if (docs[i].max_score > docs[top_i].max_score) top_i = i;
    }
    double top_score = docs[top_i].max_score;
    double sec_score = 0.0;
    for (size_t i = 0u; i < n_docs; i++) {
        if (i == top_i) continue;
        if (docs[i].max_score > sec_score) sec_score = docs[i].max_score;
    }

    *out_top_score    = top_score;
    *out_second_score = sec_score;

    if (!docs[top_i].authorized) {
        set_detail(detail, detail_cap, "top document '%s' is not authorized for tenant", docs[top_i].doc_id);
        return TRIPI_MKKV_ROUTE_REASON_UNAUTHORIZED;
    }
    if (top_score < cfg->min_dominant_score) {
        set_detail(detail, detail_cap, "top score %.3f below dominance floor %.3f",
                   top_score, cfg->min_dominant_score);
        return TRIPI_MKKV_ROUTE_REASON_NO_DOMINANT_DOC;
    }
    if (n_docs > 1u && (top_score - sec_score) < cfg->min_dominant_margin) {
        set_detail(detail, detail_cap, "multi-doc margin %.3f below required %.3f",
                   top_score - sec_score, cfg->min_dominant_margin);
        return TRIPI_MKKV_ROUTE_REASON_NO_DOMINANT_DOC;
    }

    *out_doc_id  = docs[top_i].doc_id;
    *out_doc_rev = docs[top_i].doc_rev;
    return TRIPI_MKKV_ROUTE_REASON_NONE;
}

static uint16_t popcount_u64(uint64_t x) {
    uint16_t c = 0u;
    while (x != 0ULL) {
        x &= (x - 1ULL);
        c++;
    }
    return c;
}

static bool mask_within_own_lim(uint64_t mask, int32_t own_lim) {
    if (mask == 0ULL || own_lim <= 0 || own_lim > (int32_t)TRIPI_MKKV_GENERIC_MAX_LAYERS) {
        return false;
    }
    if (own_lim == 64) return true;
    uint64_t valid_bits = (1ULL << (unsigned)own_lim) - 1ULL;
    return (mask & ~valid_bits) == 0ULL;
}

static bool verify_page_geometry_and_numeric(
    const TriPiMkkvPageRef *ref,
    const TriPiMkkvRouteBackendCtx *b,
    uint8_t expected_scope,
    uint64_t expected_global_mask,
    bool *out_skipped_numeric_scan,
    char *detail,
    size_t detail_cap
) {
    if (out_skipped_numeric_scan) *out_skipped_numeric_scan = false;
    uint16_t exp_layers = 0u;
    uint64_t exp_mask   = 0ULL;
    bool     exp_local  = false;
    if (expected_scope == TRIPI_MKKV_SCOPE_FULL_0_23) {
        exp_layers = (uint16_t)TRIPI_MKKV_ROUTE_FULL_0_23_LAYERS;
        exp_mask   = TRIPI_MKKV_ROUTE_FULL_0_23_LAYER_MASK;
        exp_local  = true;
    } else if (expected_scope == TRIPI_MKKV_SCOPE_FA_5_11_17_23) {
        exp_layers = (uint16_t)TRIPI_MKKV_ROUTE_FA_5_11_17_23_LAYERS;
        exp_mask   = TRIPI_MKKV_ROUTE_FA_5_11_17_23_LAYER_MASK;
        exp_local  = false;
    } else if (expected_scope == TRIPI_MKKV_SCOPE_GENERIC_GLOBAL) {
        if (!mask_within_own_lim(expected_global_mask, b->own_lim)) {
            set_detail(detail, detail_cap, "invalid expected_global_layer_mask for generic_global");
            return false;
        }
        exp_mask   = expected_global_mask;
        exp_layers = popcount_u64(exp_mask);
        exp_local  = false;
    } else {
        set_detail(detail, detail_cap, "unexpected auto-route scope=%u", (unsigned)expected_scope);
        return false;
    }

    /* Fast path (Issue 6): TriPiMkkvCacheEntry is immutable once published by
     * tripi_mkkv_cache_put_ex(), which already ran tripi_mkkv_parse() and full
     * tripi_mkkv_validate_numeric() at offset 0. Skip re-running the full CPU
     * numeric scan when numeric_validated and uniform head_dims are recorded. */
    if (ref->numeric_validated &&
        ref->head_dims_uniform_glob &&
        (!ref->has_local || ref->head_dims_uniform_swa)) {
        if ((int32_t)ref->n_kv_heads != b->n_kv_heads) {
            set_detail(detail, detail_cap, "MKKV n_kv_heads=%u != backend %d",
                       (unsigned)ref->n_kv_heads, b->n_kv_heads);
            return false;
        }
        if (ref->scope_id != expected_scope || ref->n_layers != exp_layers) {
            set_detail(detail, detail_cap, "MKKV scope=%u layers=%u does not match expected %s (%u layers)",
                       (unsigned)ref->scope_id, (unsigned)ref->n_layers,
                       tripi_mkkv_scope_name(expected_scope), (unsigned)exp_layers);
            return false;
        }
        if ((int32_t)ref->max_layer_id >= b->own_lim || ref->layer_mask != exp_mask) {
            set_detail(detail, detail_cap, "MKKV layer mask 0x%llx != expected 0x%llx for %s",
                       (unsigned long long)ref->layer_mask, (unsigned long long)exp_mask,
                       tripi_mkkv_scope_name(expected_scope));
            return false;
        }
        if (!exp_local && ref->has_local) {
            set_detail(detail, detail_cap, "MKKV global-only scope %s contains local layer",
                       tripi_mkkv_scope_name(expected_scope));
            return false;
        }
        if (ref->head_dim_glob != 0u &&
            (b->hd_glob <= 0 || (int32_t)ref->head_dim_glob != b->hd_glob)) {
            set_detail(detail, detail_cap, "MKKV global head_dim=%u != backend %d",
                       (unsigned)ref->head_dim_glob, b->hd_glob);
            return false;
        }
        if (ref->has_local &&
            (b->hd_swa <= 0 || (int32_t)ref->head_dim_swa != b->hd_swa)) {
            set_detail(detail, detail_cap, "MKKV local head_dim=%u != backend %d",
                       (unsigned)ref->head_dim_swa, b->hd_swa);
            return false;
        }
        if (out_skipped_numeric_scan) *out_skipped_numeric_scan = true;
        return true;
    }

    TriPiMkkvParsed mp;
    char merr[192];
    merr[0] = '\0';
    if (tripi_mkkv_parse(ref->blob, ref->len, &mp, merr, sizeof(merr)) != 0) {
        set_detail(detail, detail_cap, "MKKV parse failed: %s", merr[0] ? merr : "corrupt");
        return false;
    }
    double eff_rope_base = (b->rope_dim == 0 && b->rope_base == 0.0) ? 10000.0 : b->rope_base;
    if (tripi_mkkv_validate_numeric_at_offset(&mp, 0, b->rope_dim, eff_rope_base,
                                              merr, sizeof(merr)) != 0) {
        set_detail(detail, detail_cap, "MKKV numeric check failed: %s", merr[0] ? merr : "nonfinite");
        return false;
    }
    if ((int32_t)mp.n_kv_heads != b->n_kv_heads) {
        set_detail(detail, detail_cap, "MKKV n_kv_heads=%u != backend %d",
                   (unsigned)mp.n_kv_heads, b->n_kv_heads);
        return false;
    }
    if (mp.scope_id != expected_scope || mp.n_layers != exp_layers) {
        set_detail(detail, detail_cap, "MKKV scope=%u layers=%u does not match expected %s (%u layers)",
                   (unsigned)mp.scope_id, (unsigned)mp.n_layers,
                   tripi_mkkv_scope_name(expected_scope), (unsigned)exp_layers);
        return false;
    }
    uint64_t seen_mask = 0ULL;
    for (uint16_t i = 0u; i < mp.n_layers; i++) {
        const TriPiMkkvLayerView *lv = &mp.layers[i];
        int32_t lid = (int32_t)lv->layer_id;
        if (lid < 0 || lid >= b->own_lim || lid >= 64) {
            set_detail(detail, detail_cap, "MKKV layer %d >= backend own_lim=%d", lid, b->own_lim);
            return false;
        }
        uint64_t lbit = (1ULL << (unsigned)lid);
        if ((seen_mask & lbit) != 0ULL) {
            set_detail(detail, detail_cap, "MKKV duplicate layer %d in %s",
                       lid, tripi_mkkv_scope_name(expected_scope));
            return false;
        }
        seen_mask |= lbit;
        if (!exp_local && !lv->is_global) {
            set_detail(detail, detail_cap, "MKKV global-only scope %s contains local layer %d",
                       tripi_mkkv_scope_name(expected_scope), lid);
            return false;
        }
        int32_t exp_hd = lv->is_global ? b->hd_glob : b->hd_swa;
        if (exp_hd <= 0 || (int32_t)lv->head_dim != exp_hd) {
            set_detail(detail, detail_cap, "MKKV layer %d head_dim=%u != backend %d",
                       lid, (unsigned)lv->head_dim, exp_hd);
            return false;
        }
    }
    if (seen_mask != exp_mask) {
        set_detail(detail, detail_cap, "MKKV layer mask 0x%llx != expected 0x%llx for %s",
                   (unsigned long long)seen_mask, (unsigned long long)exp_mask,
                   tripi_mkkv_scope_name(expected_scope));
        return false;
    }
    return true;
}

static double estimate_dequant_ms_per_tok(const TriPiMkkvRouteConfig *cfg, uint8_t quant_mask) {
    if (quant_mask == TRIPI_MKKV_QUANT_MASK_BF16)     return cfg->dequant_ms_per_tok_bf16;
    if (quant_mask == TRIPI_MKKV_QUANT_MASK_INT8_G32) return cfg->dequant_ms_per_tok_i8;
    if (quant_mask == TRIPI_MKKV_QUANT_MASK_INT4_G32) return cfg->dequant_ms_per_tok_i4;
    /* Mixed v2 and FWHT 2-plane formats: conservative upper bound across present formats. */
    double r = cfg->dequant_ms_per_tok_bf16;
    if ((quant_mask & (TRIPI_MKKV_QUANT_MASK_INT8_G32 |
                       TRIPI_MKKV_QUANT_MASK_K_INT8_V_INT4_G32_FWHT)) &&
        cfg->dequant_ms_per_tok_i8 > r) {
        r = cfg->dequant_ms_per_tok_i8;
    }
    if ((quant_mask & (TRIPI_MKKV_QUANT_MASK_INT4_G32 |
                       TRIPI_MKKV_QUANT_MASK_K_INT8_V_INT4_G32_FWHT |
                       TRIPI_MKKV_QUANT_MASK_K_INT4_V_INT4_G32_FWHT)) &&
        cfg->dequant_ms_per_tok_i4 > r) {
        r = cfg->dequant_ms_per_tok_i4;
    }
    return r;
}

/* ============================================================================
 * Core Pre-Merge Routing Decision
 * ============================================================================ */

int tripi_mkkv_route_decide(TriPiMkkvRouter *router,
                            const TriPiMkkvRouteInput *in,
                            TriPiMkkvRouteDecision *out) {
    if (!out) return -1;
    memset(out, 0, sizeof(*out));
    out->fallback_to_text = true;

    TriPiMkkvRouteConfig cfg;
    if (router) {
        pthread_mutex_lock(&router->mu);
        cfg = router->cfg;
        pthread_mutex_unlock(&router->mu);
    } else {
        tripi_mkkv_route_config_default(&cfg);
    }
    out->mode = cfg.mode;

    if (cfg.mode == TRIPI_MKKV_ROUTE_MODE_OFF) {
        out->reason = TRIPI_MKKV_ROUTE_REASON_DISABLED;
        set_detail(out->detail, sizeof(out->detail), "mkkv-auto-route is off (opt-in default)");
        record_decision_stats(router, out);
        return 0;
    }

    if (!in || !in->cache || !in->backend) {
        out->reason = TRIPI_MKKV_ROUTE_REASON_INVALID_INPUT;
        set_detail(out->detail, sizeof(out->detail), "missing cache or backend context");
        record_decision_stats(router, out);
        return 0;
    }

    /* Gate 1: Backend & proven-config allowlist */
    const TriPiMkkvRouteBackendCtx *b = in->backend;
    const bool full_mode_cfg    = ((cfg.allowed_modes & TRIPI_MKKV_ROUTE_ALLOWED_FULL_ZERO_OFFSET) != 0u);
    const bool fa4_mode_cfg     = ((cfg.allowed_modes & TRIPI_MKKV_ROUTE_ALLOWED_FA_5_11_17_23_ZERO) != 0u);
    const bool generic_mode_cfg = ((cfg.allowed_modes & TRIPI_MKKV_ROUTE_ALLOWED_GENERIC_GLOBAL_ZERO) != 0u);

    const bool has_explicit_glob_mask = (b->expected_global_layer_mask != 0ULL);
    const bool explicit_mask_valid    = has_explicit_glob_mask &&
                                        mask_within_own_lim(b->expected_global_layer_mask, b->own_lim);
    const bool is_bolt_24l_schedule   = (b->own_lim == (int32_t)TRIPI_MKKV_ROUTE_FULL_0_23_LAYERS) &&
                                        (!has_explicit_glob_mask ||
                                         b->expected_global_layer_mask == TRIPI_MKKV_ROUTE_FA_5_11_17_23_LAYER_MASK);
    const uint64_t eff_generic_global_mask = has_explicit_glob_mask
                                           ? (explicit_mask_valid ? b->expected_global_layer_mask : 0ULL)
                                           : (is_bolt_24l_schedule ? TRIPI_MKKV_ROUTE_FA_5_11_17_23_LAYER_MASK : 0ULL);

    const bool full_geom_ok    = (b->local_kv_ring > 0 && b->hd_swa > 0 && is_bolt_24l_schedule);
    const bool full_allowed    = (full_mode_cfg && full_geom_ok);
    const bool fa4_allowed     = (fa4_mode_cfg && is_bolt_24l_schedule);
    const bool generic_allowed = (generic_mode_cfg && eff_generic_global_mask != 0ULL);
    const bool any_glob_only   = (fa4_allowed || generic_allowed);

    const bool family_ok = (b->family == TRIPI_FAMILY_GEMMA4) ||
                           (b->family == TRIPI_FAMILY_MOE && generic_allowed &&
                            !full_allowed && !fa4_allowed);
    if (!family_ok ||
        (!full_allowed && !fa4_allowed && !generic_allowed) ||
        cfg.allowed_quant_mask == 0u ||
        b->global_kv_ring <= 0 || b->tmax <= 0 ||
        b->own_lim <= 0 || b->own_lim > (int32_t)TRIPI_MKKV_GENERIC_MAX_LAYERS ||
        b->n_kv_heads <= 0 || b->hd_glob <= 0 ||
        !b->model_fp || !tripi_mkkv_cache_model_fp_valid(b->model_fp) ||
        !b->tokenizer_fp || !b->tokenizer_fp[0]) {
        out->reason = TRIPI_MKKV_ROUTE_REASON_UNSUPPORTED_MODEL;
        set_detail(out->detail, sizeof(out->detail),
                   "model/geometry ineligible for proven zero-offset Gemma-4 or Muse Glimmer auto-route");
        record_decision_stats(router, out);
        return 0;
    }

    /* Gate 2: Request exclusion gates (evaluated BEFORE lookup & text merge) */
    if (in->has_manual_mkkv) {
        out->reason = TRIPI_MKKV_ROUTE_REASON_EXPLICIT_MANUAL_MKKV;
        set_detail(out->detail, sizeof(out->detail), "explicit manual MKKV handle/blob takes precedence");
        record_decision_stats(router, out);
        return 0;
    }
    if (in->has_media) {
        out->reason = TRIPI_MKKV_ROUTE_REASON_HAS_MEDIA;
        set_detail(out->detail, sizeof(out->detail), "multimodal media requests cannot auto-route MKKV");
        record_decision_stats(router, out);
        return 0;
    }
    if (in->count_only) {
        out->reason = TRIPI_MKKV_ROUTE_REASON_COUNT_ONLY;
        set_detail(out->detail, sizeof(out->detail), "count-only request skips MKKV auto-route");
        record_decision_stats(router, out);
        return 0;
    }
    if (in->recall_explicit_off) {
        out->reason = TRIPI_MKKV_ROUTE_REASON_RECALL_DISABLED;
        set_detail(out->detail, sizeof(out->detail), "recall explicitly disabled by request");
        record_decision_stats(router, out);
        return 0;
    }
    if (has_incompatible_req_opts(in, out->detail, sizeof(out->detail))) {
        out->reason = TRIPI_MKKV_ROUTE_REASON_INCOMPATIBLE_OPTIONS;
        record_decision_stats(router, out);
        return 0;
    }
    if (!in->tenant_id || !in->tenant_id[0] ||
        strlen(in->tenant_id) > TRIPI_MKKV_CACHE_TENANT_MAX_LEN) {
        out->reason = TRIPI_MKKV_ROUTE_REASON_UNAUTHORIZED;
        set_detail(out->detail, sizeof(out->detail), "missing or invalid authenticated tenant_id");
        record_decision_stats(router, out);
        return 0;
    }

    /* Gate 3: Exclude approximate modes upfront (nonzero offset / RoPE rebase) */
    if (in->requested_pos_policy != TRIPI_MKKV_POS_ZERO_OFFSET_EXACT ||
        in->requested_pos_offset != 0) {
        out->reason = TRIPI_MKKV_ROUTE_REASON_APPROX_MODE_EXCLUDED;
        set_detail(out->detail, sizeof(out->detail),
                   "approximate pos_policy=%s offset=%d strictly excluded from auto-route",
                   tripi_mkkv_pos_policy_name(in->requested_pos_policy),
                   in->requested_pos_offset);
        record_decision_stats(router, out);
        return 0;
    }

    /* Gate 4: Dominant authorized document */
    const char *doc_id = NULL;
    const char *doc_rev = NULL;
    double top_score = 0.0;
    double sec_score = 0.0;
    TriPiMkkvRouteReason doc_rc = select_dominant_doc(
        in, &cfg, &doc_id, &doc_rev, &top_score, &sec_score, out->detail, sizeof(out->detail));
    out->dominant_score   = top_score;
    out->second_doc_score = sec_score;
    out->score_margin     = (top_score > sec_score) ? (top_score - sec_score) : 0.0;
    if (doc_rc != TRIPI_MKKV_ROUTE_REASON_NONE) {
        out->reason = doc_rc;
        record_decision_stats(router, out);
        return 0;
    }
    (void)snprintf(out->doc_id, sizeof(out->doc_id), "%s", doc_id);

    /* Gate 5: Exact compatible replacement boundary (prefix token proof + non-empty tail) */
    if (!in->rendered_prefix_tokens || in->n_prefix_tokens == 0u) {
        out->reason = TRIPI_MKKV_ROUTE_REASON_PREFIX_MISMATCH;
        set_detail(out->detail, sizeof(out->detail), "missing rendered prefix token IDs for exact boundary proof");
        record_decision_stats(router, out);
        return 0;
    }
    if (in->tail_tokens == 0u) {
        out->reason = TRIPI_MKKV_ROUTE_REASON_EMPTY_TAIL;
        set_detail(out->detail, sizeof(out->detail), "non-empty remaining tail required after replaced prefix");
        record_decision_stats(router, out);
        return 0;
    }
    if (in->full_prompt_tokens) {
        /* Exact replacement check: full prompt must start with rendered_prefix_tokens
         * and leave exactly in->tail_tokens trailing tokens (zero missing, zero duplicate). */
        uint64_t expected_full = 0u;
        if (tripi_mkkv_route_checked_add_u64((uint64_t)in->n_prefix_tokens, in->tail_tokens, &expected_full) ||
            (uint64_t)in->n_full_prompt_tokens != expected_full ||
            memcmp(in->full_prompt_tokens, in->rendered_prefix_tokens,
                   in->n_prefix_tokens * sizeof(int32_t)) != 0) {
            out->reason = TRIPI_MKKV_ROUTE_REASON_PREFIX_MISMATCH;
            set_detail(out->detail, sizeof(out->detail),
                       "rendered prompt tokens do not match exact prefix+tail replacement boundary");
            record_decision_stats(router, out);
            return 0;
        }
    }

    char prefix_sha[65];
    if (tripi_mkkv_compute_token_prefix_sha256(in->rendered_prefix_tokens,
                                               in->n_prefix_tokens, prefix_sha) != 0) {
        out->reason = TRIPI_MKKV_ROUTE_REASON_PREFIX_MISMATCH;
        set_detail(out->detail, sizeof(out->detail), "failed to digest rendered prefix tokens");
        record_decision_stats(router, out);
        return 0;
    }
    if (in->expected_prefix_sha256 && in->expected_prefix_sha256[0]) {
        if (!tripi_mkkv_cache_sha256_valid(in->expected_prefix_sha256) ||
            strcmp(in->expected_prefix_sha256, prefix_sha) != 0) {
            out->reason = TRIPI_MKKV_ROUTE_REASON_PREFIX_MISMATCH;
            set_detail(out->detail, sizeof(out->detail), "computed prefix SHA-256 diverges from expected digest");
            record_decision_stats(router, out);
            return 0;
        }
    }
    memcpy(out->compatible_prefix_sha256, prefix_sha, sizeof(prefix_sha));

    /* Gate 6: Pre-lookup checked capacity validation (catches overflow/bounds even before cache touch).
     * Enforce local_kv_ring upfront only when FULL_0_23 is the sole enabled scope; when
     * global-only FA_5_11_17_23 or GENERIC_GLOBAL (scope_id=8) is also enabled, longer
     * prefixes (> local_kv_ring) still qualify up to global_kv_ring / kv_window / tmax /
     * max_global_page_tokens. */
    TriPiMkkvRouteReason cap_rc = tripi_mkkv_route_check_capacity(
        (int64_t)in->requested_pos_offset,
        (uint64_t)in->n_prefix_tokens,
        in->tail_tokens,
        in->max_new,
        (full_allowed && !any_glob_only),
        b->local_kv_ring,
        b->global_kv_ring,
        b->kv_window,
        b->tmax,
        out->detail,
        sizeof(out->detail));
    if (cap_rc != TRIPI_MKKV_ROUTE_REASON_NONE) {
        out->reason = cap_rc;
        record_decision_stats(router, out);
        return 0;
    }

    const uint64_t n_pref_u64 = (uint64_t)in->n_prefix_tokens;
    const bool can_try_full = full_allowed &&
                              n_pref_u64 >= (uint64_t)cfg.min_page_tokens &&
                              n_pref_u64 <= (uint64_t)cfg.max_page_tokens &&
                              n_pref_u64 <= (uint64_t)b->local_kv_ring;
    const bool can_try_fa4  = fa4_allowed &&
                              n_pref_u64 >= (uint64_t)cfg.min_page_tokens &&
                              n_pref_u64 <= (uint64_t)cfg.max_global_page_tokens;
    const bool can_try_generic = generic_allowed &&
                                 n_pref_u64 >= (uint64_t)cfg.min_page_tokens &&
                                 n_pref_u64 <= (uint64_t)cfg.max_global_page_tokens;
    if (!can_try_full && !can_try_fa4 && !can_try_generic) {
        uint32_t eff_max = any_glob_only
                         ? ((full_allowed && cfg.max_page_tokens > cfg.max_global_page_tokens)
                            ? cfg.max_page_tokens : cfg.max_global_page_tokens)
                         : cfg.max_page_tokens;
        out->reason = TRIPI_MKKV_ROUTE_REASON_SIZE_OUT_OF_RANGE;
        set_detail(out->detail, sizeof(out->detail),
                   "prefix tokens %zu outside allowed auto-route range [%u, %u]",
                   in->n_prefix_tokens, cfg.min_page_tokens, eff_max);
        record_decision_stats(router, out);
        return 0;
    }

    /* Gate 7: R4 secondary-index lookup by (tenant, doc_id, ctx_compat_sha256, prefix_sha256).
     * Probe permitted proven scopes (FULL_0_23 when fitting, then global-only FA_5_11_17_23,
     * then GENERIC_GLOBAL scope_id=8 for 30L/60L/E2B/general schedules) across uniform and
     * mixed-v2 quantization masks in bandwidth-efficient preference order. */
    uint8_t scope_probe[3];
    size_t n_scope_probe = 0u;
    if (can_try_full)    scope_probe[n_scope_probe++] = TRIPI_MKKV_SCOPE_FULL_0_23;
    if (can_try_fa4)     scope_probe[n_scope_probe++] = TRIPI_MKKV_SCOPE_FA_5_11_17_23;
    if (can_try_generic) scope_probe[n_scope_probe++] = TRIPI_MKKV_SCOPE_GENERIC_GLOBAL;

    static const uint8_t k_quant_probe[] = {
        TRIPI_MKKV_QUANT_MASK_K_INT4_V_INT4_G32_FWHT,
        TRIPI_MKKV_QUANT_MASK_K_INT8_V_INT4_G32_FWHT,
        (uint8_t)(TRIPI_MKKV_QUANT_MASK_K_INT8_V_INT4_G32_FWHT | TRIPI_MKKV_QUANT_MASK_K_INT4_V_INT4_G32_FWHT),
        TRIPI_MKKV_QUANT_MASK_INT4_G32,
        (uint8_t)(TRIPI_MKKV_QUANT_MASK_INT8_G32 | TRIPI_MKKV_QUANT_MASK_INT4_G32),
        TRIPI_MKKV_QUANT_MASK_INT8_G32,
        (uint8_t)(TRIPI_MKKV_QUANT_MASK_BF16 | TRIPI_MKKV_QUANT_MASK_INT4_G32),
        (uint8_t)(TRIPI_MKKV_QUANT_MASK_BF16 | TRIPI_MKKV_QUANT_MASK_INT8_G32 | TRIPI_MKKV_QUANT_MASK_INT4_G32),
        (uint8_t)(TRIPI_MKKV_QUANT_MASK_BF16 | TRIPI_MKKV_QUANT_MASK_INT8_G32),
        TRIPI_MKKV_QUANT_MASK_BF16,
        0u,
    };
    const uint8_t fwht_bits = (uint8_t)(TRIPI_MKKV_QUANT_MASK_K_INT8_V_INT4_G32_FWHT |
                                        TRIPI_MKKV_QUANT_MASK_K_INT4_V_INT4_G32_FWHT);

    TriPiMkkvCtxCompatInput cci;
    memset(&cci, 0, sizeof(cci));
    cci.model_fp                 = b->model_fp;
    cci.tokenizer_fp             = b->tokenizer_fp;
    cci.adapter_digest           = b->adapter_digest;
    cci.template_id              = in->template_id;
    cci.renderer_digest          = in->renderer_digest;
    cci.enable_thinking          = in->enable_thinking;
    cci.tenant_id                = in->tenant_id;
    cci.doc_id                   = doc_id;
    cci.doc_rev                  = doc_rev;
    cci.compatible_prefix_sha256 = prefix_sha;
    cci.pos_policy               = TRIPI_MKKV_POS_ZERO_OFFSET_EXACT;
    cci.pos_offset               = 0;
    cci.kv_window                = b->kv_window;
    cci.global_kv_ring           = b->global_kv_ring;
    cci.rope_dim                 = b->rope_dim;
    cci.rope_base                = b->rope_base;

    TriPiMkkvPageRef *ref = NULL;
    uint8_t matched_scope_id = 0u;
    char matched_ctx_sha[65];
    matched_ctx_sha[0] = '\0';

    for (size_t si = 0u; si < n_scope_probe && !ref; si++) {
        cci.scope_id = scope_probe[si];
        for (size_t qi = 0u; qi < sizeof(k_quant_probe) / sizeof(k_quant_probe[0]); qi++) {
            uint8_t qm = k_quant_probe[qi];
            if (qm != 0u && (qm & ~cfg.allowed_quant_mask) != 0u) continue;
            cci.quant_mask = qm;
            char ctx_sha[65];
            if (tripi_mkkv_compute_ctx_compat_sha256(&cci, ctx_sha) != 0) continue;
            TriPiMkkvPageRef *cand = tripi_mkkv_cache_lookup_auto_by_doc(
                in->cache, in->tenant_id, doc_id, ctx_sha, prefix_sha);
            if (cand) {
                ref = cand;
                matched_scope_id = scope_probe[si];
                memcpy(matched_ctx_sha, ctx_sha, sizeof(ctx_sha));
                break;
            }
        }
        /* When caller explicitly opted into 2-plane FWHT formats, enumerate EVERY remaining
         * nonempty subset of cfg.allowed_quant_mask (incl. mixed masks with FWHT ID 5 = 0x20,
         * e.g. 0x24 = INT4_G32 | K_INT4_V_INT4_G32_FWHT). */
        if (!ref && (cfg.allowed_quant_mask & fwht_bits) != 0u) {
            const uint8_t allowed = cfg.allowed_quant_mask;
            for (uint8_t qm = allowed; qm != 0u; qm = (uint8_t)((qm - 1u) & allowed)) {
                bool seen = false;
                for (size_t qi = 0u; qi < sizeof(k_quant_probe) / sizeof(k_quant_probe[0]); qi++) {
                    if (k_quant_probe[qi] == qm) { seen = true; break; }
                }
                if (seen) continue;
                cci.quant_mask = qm;
                char ctx_sha[65];
                if (tripi_mkkv_compute_ctx_compat_sha256(&cci, ctx_sha) != 0) continue;
                TriPiMkkvPageRef *cand = tripi_mkkv_cache_lookup_auto_by_doc(
                    in->cache, in->tenant_id, doc_id, ctx_sha, prefix_sha);
                if (cand) {
                    ref = cand;
                    matched_scope_id = scope_probe[si];
                    memcpy(matched_ctx_sha, ctx_sha, sizeof(ctx_sha));
                    break;
                }
            }
        }
    }

    if (!ref) {
        out->reason = TRIPI_MKKV_ROUTE_REASON_CACHE_MISS;
        set_detail(out->detail, sizeof(out->detail),
                   "no server-verified proven zero-offset resident page matched (tenant, doc_id, ctx_compat, prefix)");
        record_decision_stats(router, out);
        return 0;
    }

    /* Gate 8: Defense-in-depth verification on the retained page entry (release on ANY failure!) */
    if ((in->pins.has_expected_crc32 || in->pins.has_expected_sha256) &&
        tripi_mkkv_cache_verify_entry_pins(ref, &in->pins, out->detail, sizeof(out->detail)) != 0) {
        tripi_mkkv_cache_release(in->cache, ref);
        out->reason = TRIPI_MKKV_ROUTE_REASON_CTX_MISMATCH;
        record_decision_stats(router, out);
        return 0;
    }
    if (ref->provenance.provenance_trust != TRIPI_MKKV_PROV_SERVER_VERIFIED) {
        tripi_mkkv_cache_release(in->cache, ref);
        out->reason = TRIPI_MKKV_ROUTE_REASON_UNTRUSTED_PROVENANCE;
        set_detail(out->detail, sizeof(out->detail), "page provenance is not SERVER_VERIFIED");
        record_decision_stats(router, out);
        return 0;
    }
    bool scope_exact_ok = false;
    if (matched_scope_id == TRIPI_MKKV_SCOPE_FULL_0_23 && can_try_full) {
        scope_exact_ok = (ref->scope_id == TRIPI_MKKV_SCOPE_FULL_0_23 &&
                          ref->n_layers == TRIPI_MKKV_ROUTE_FULL_0_23_LAYERS &&
                          ref->layer_mask == TRIPI_MKKV_ROUTE_FULL_0_23_LAYER_MASK &&
                          ref->has_local);
    } else if (matched_scope_id == TRIPI_MKKV_SCOPE_FA_5_11_17_23 && can_try_fa4) {
        scope_exact_ok = (ref->scope_id == TRIPI_MKKV_SCOPE_FA_5_11_17_23 &&
                          ref->n_layers == TRIPI_MKKV_ROUTE_FA_5_11_17_23_LAYERS &&
                          ref->layer_mask == TRIPI_MKKV_ROUTE_FA_5_11_17_23_LAYER_MASK &&
                          !ref->has_local);
    } else if (matched_scope_id == TRIPI_MKKV_SCOPE_GENERIC_GLOBAL && can_try_generic) {
        scope_exact_ok = (ref->scope_id == TRIPI_MKKV_SCOPE_GENERIC_GLOBAL &&
                          ref->n_layers == popcount_u64(eff_generic_global_mask) &&
                          ref->layer_mask == eff_generic_global_mask &&
                          !ref->has_local);
    }
    if (!scope_exact_ok ||
        ref->provenance.pos_policy != TRIPI_MKKV_POS_ZERO_OFFSET_EXACT ||
        ref->provenance.pos_offset != 0) {
        tripi_mkkv_cache_release(in->cache, ref);
        out->reason = TRIPI_MKKV_ROUTE_REASON_APPROX_MODE_EXCLUDED;
        set_detail(out->detail, sizeof(out->detail),
                   "unapproved scope or nonzero-offset page (scope=%u layers=%u offset=%d) excluded",
                   (unsigned)ref->scope_id, (unsigned)ref->n_layers, ref->provenance.pos_offset);
        record_decision_stats(router, out);
        return 0;
    }
    if (ref->quant_mask == 0u || (ref->quant_mask & ~cfg.allowed_quant_mask) != 0u) {
        tripi_mkkv_cache_release(in->cache, ref);
        out->reason = TRIPI_MKKV_ROUTE_REASON_QUANT_NOT_ALLOWED;
        set_detail(out->detail, sizeof(out->detail),
                   "page quant_mask=0x%x outside allowed mask 0x%x",
                   (unsigned)ref->quant_mask, (unsigned)cfg.allowed_quant_mask);
        record_decision_stats(router, out);
        return 0;
    }
    if ((uint64_t)ref->n_tokens != (uint64_t)in->n_prefix_tokens) {
        tripi_mkkv_cache_release(in->cache, ref);
        out->reason = TRIPI_MKKV_ROUTE_REASON_PREFIX_MISMATCH;
        set_detail(out->detail, sizeof(out->detail),
                   "page byte-derived n_tokens=%u != rendered prefix length %zu",
                   (unsigned)ref->n_tokens, in->n_prefix_tokens);
        record_decision_stats(router, out);
        return 0;
    }
    if (strcmp(ref->provenance.ctx_compat_sha256, matched_ctx_sha) != 0 ||
        strcmp(ref->provenance.compatible_prefix_sha256, prefix_sha) != 0 ||
        strcmp(ref->tenant_id, in->tenant_id) != 0 ||
        strcmp(ref->provenance.doc_id, doc_id) != 0) {
        tripi_mkkv_cache_release(in->cache, ref);
        out->reason = TRIPI_MKKV_ROUTE_REASON_CTX_MISMATCH;
        set_detail(out->detail, sizeof(out->detail), "retained page identity mismatch");
        record_decision_stats(router, out);
        return 0;
    }

    /* Re-verify capacity directly against byte-derived ref->n_tokens & ref->has_local */
    cap_rc = tripi_mkkv_route_check_capacity(
        0,
        (uint64_t)ref->n_tokens,
        in->tail_tokens,
        in->max_new,
        ref->has_local,
        b->local_kv_ring,
        b->global_kv_ring,
        b->kv_window,
        b->tmax,
        out->detail,
        sizeof(out->detail));
    if (cap_rc != TRIPI_MKKV_ROUTE_REASON_NONE) {
        tripi_mkkv_cache_release(in->cache, ref);
        out->reason = cap_rc;
        record_decision_stats(router, out);
        return 0;
    }

    bool skipped_numeric_scan = false;
    if (!verify_page_geometry_and_numeric(ref, b, matched_scope_id, eff_generic_global_mask,
                                          &skipped_numeric_scan, out->detail, sizeof(out->detail))) {
        tripi_mkkv_cache_release(in->cache, ref);
        out->reason = TRIPI_MKKV_ROUTE_REASON_NUMERIC_OR_GEOM_INVALID;
        record_decision_stats(router, out);
        return 0;
    }
    if (skipped_numeric_scan && router) {
        pthread_mutex_lock(&router->mu);
        router->stats.numeric_scan_skipped_total++;
        pthread_mutex_unlock(&router->mu);
    }

    /* Gate 9: Opportunity-cost model (expected prefill savings vs dequant/inject +
     * lost split-prefix reuse + lost checkpoint save + batching + queue delay). */
    double pf_ms_tok = sanitize_pos(in->prefill_ms_per_tok_override, cfg.prefill_ms_per_tok);
    double page_toks = (double)ref->n_tokens;
    double warm_hit_toks = (double)((in->expected_warm_prefix_hit_tokens > (uint64_t)ref->n_tokens)
                                    ? (uint64_t)ref->n_tokens
                                    : in->expected_warm_prefix_hit_tokens);

    double gross_pf_savings_ms = page_toks * pf_ms_tok;
    double deq_ms = page_toks * estimate_dequant_ms_per_tok(&cfg, ref->quant_mask);
    double inj_ms = cfg.inject_fixed_ms + deq_ms; /* inject_ms includes dequant_ms (never double-counted) */
    double lost_prefix_ms = warm_hit_toks * pf_ms_tok;
    double lost_ckpt_save_ms = in->would_save_turn_checkpoint ? cfg.checkpoint_save_value_ms : 0.0;

    double batch_opp_ms = 0.0;
    if (b->can_batch) {
        int32_t peers = 0;
        if (b->active_batch_requests > 0) peers += b->active_batch_requests;
        if (b->queued_requests > 0)       peers += b->queued_requests;
        if (peers > 0) {
            batch_opp_ms = (double)peers * cfg.batch_penalty_per_peer_ms;
        }
    }
    double queue_cost_ms = sanitize_nonneg(in->expected_queue_delay_ms, 0.0);
    if (!isfinite(in->expected_queue_delay_ms) || in->expected_queue_delay_ms < 0.0) {
        /* Fail closed on poisoned/negative non-finite timing inputs. */
        tripi_mkkv_cache_release(in->cache, ref);
        out->reason = TRIPI_MKKV_ROUTE_REASON_OPPORTUNITY_COST;
        set_detail(out->detail, sizeof(out->detail), "invalid non-finite or negative queue delay input");
        record_decision_stats(router, out);
        return 0;
    }

    double net_savings_ms = gross_pf_savings_ms - inj_ms - lost_prefix_ms -
                            lost_ckpt_save_ms - batch_opp_ms - queue_cost_ms;
    /* Baseline text prefill time on this turn for the prompt (uncached text tokens + tail). */
    double text_uncached_toks = (page_toks - warm_hit_toks) + (double)in->tail_tokens;
    double text_prefill_base_ms = (text_uncached_toks > 0.0) ? (text_uncached_toks * pf_ms_tok) : 1.0;
    double rel_gain = net_savings_ms / text_prefill_base_ms;

    out->expected_prefill_savings_ms  = gross_pf_savings_ms;
    out->est_dequant_ms               = deq_ms;
    out->est_inject_ms                = inj_ms;
    out->lost_prefix_reuse_ms         = lost_prefix_ms;
    out->lost_checkpoint_save_ms      = lost_ckpt_save_ms;
    out->batching_opportunity_cost_ms = batch_opp_ms;
    out->queue_delay_cost_ms          = queue_cost_ms;
    out->net_savings_ms               = net_savings_ms;
    out->rel_ttft_gain                = rel_gain;

    if (!isfinite(net_savings_ms) ||
        net_savings_ms < cfg.min_net_savings_ms ||
        rel_gain < cfg.min_rel_ttft_gain) {
        tripi_mkkv_cache_release(in->cache, ref);
        out->reason = TRIPI_MKKV_ROUTE_REASON_OPPORTUNITY_COST;
        set_detail(out->detail, sizeof(out->detail),
                   "warm text wins: net_savings=%.1fms (<%.1fms) rel_gain=%.1f%% (<%.1f%%)",
                   net_savings_ms, cfg.min_net_savings_ms,
                   rel_gain * 100.0, cfg.min_rel_ttft_gain * 100.0);
        record_decision_stats(router, out);
        return 0;
    }

    /* Populate shared verified audit metadata */
    (void)snprintf(out->page_handle, sizeof(out->page_handle), "%s", ref->handle);
    memcpy(out->ctx_compat_sha256, matched_ctx_sha, sizeof(matched_ctx_sha));
    out->scope_id               = ref->scope_id;
    out->quant_mask             = ref->quant_mask;
    out->replaced_prefix_tokens = ref->n_tokens;
    out->tail_tokens            = in->tail_tokens;
    out->pos_offset             = 0;

    if (cfg.mode == TRIPI_MKKV_ROUTE_MODE_SHADOW) {
        /* Shadow mode NEVER retains a ref or mutates execution! */
        tripi_mkkv_cache_release(in->cache, ref);
        out->use_mkkv               = false;
        out->shadow_would_route     = true;
        out->fallback_to_text       = true;
        out->skip_recall_text_merge = false;
        out->disable_prefix_reuse   = false;
        out->disable_checkpoint_save= false;
        out->page_ref               = NULL;
        out->mkkv_blob              = NULL;
        out->mkkv_len               = 0u;
        out->reason                 = TRIPI_MKKV_ROUTE_REASON_SHADOW_WOULD_ROUTE;
        set_detail(out->detail, sizeof(out->detail),
                   "shadow: would route handle=%s (net_savings=%.1fms, rel=%.1f%%)",
                   out->page_handle, net_savings_ms, rel_gain * 100.0);
        record_decision_stats(router, out);
        return 0;
    }

    /* Active ON mode: transfer 1 retained ref to decision output. */
    out->use_mkkv                = true;
    out->shadow_would_route      = true;
    out->fallback_to_text        = false;
    out->skip_recall_text_merge  = true;
    out->disable_prefix_reuse    = true;
    out->disable_checkpoint_save = true;
    out->page_ref                = ref;
    out->mkkv_blob               = ref->blob;
    out->mkkv_len                = ref->len;
    out->reason                  = TRIPI_MKKV_ROUTE_REASON_ROUTED;
    set_detail(out->detail, sizeof(out->detail),
               "routed %s@0 handle=%s tokens=%u tail=%llu (net_savings=%.1fms)",
               tripi_mkkv_scope_name(ref->scope_id), out->page_handle, (unsigned)ref->n_tokens,
               (unsigned long long)in->tail_tokens, net_savings_ms);
    record_decision_stats(router, out);
    return 0;
}

/* ============================================================================
 * Shadow Comparison, Snapshot & Bounded Prometheus Exposition
 * ============================================================================ */

void tripi_mkkv_route_record_shadow_r5_compare(TriPiMkkvRouter *router,
                                               const TriPiMkkvRouteDecision *dec,
                                               bool r5_mkkv_won) {
    if (!router || !dec) return;
    bool predicted = dec->use_mkkv || dec->shadow_would_route;
    pthread_mutex_lock(&router->mu);
    if (predicted == r5_mkkv_won) {
        router->stats.shadow_r5_agreements++;
    } else {
        router->stats.shadow_r5_disagreements++;
    }
    pthread_mutex_unlock(&router->mu);
}

void tripi_mkkv_router_snapshot(TriPiMkkvRouter *router, TriPiMkkvRouteStats *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!router) return;
    pthread_mutex_lock(&router->mu);
    *out = router->stats;
    pthread_mutex_unlock(&router->mu);
}

static size_t append_fmt(char *out, size_t out_cap, size_t off, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    char *dst = (out && off < out_cap) ? (out + off) : NULL;
    size_t rem = (out && off < out_cap) ? (out_cap - off) : 0u;
    int n = vsnprintf(dst, rem, fmt, ap);
    va_end(ap);
    if (n < 0) return off;
    return off + (size_t)n;
}

size_t tripi_mkkv_route_format_prometheus(const TriPiMkkvRouteStats *snap,
                                          char *out, size_t out_cap) {
    if (!snap) {
        if (out && out_cap > 0u) out[0] = '\0';
        return 0u;
    }
    size_t off = 0u;
    off = append_fmt(out, out_cap, off,
                     "# HELP tripi_mkkv_auto_route_decisions_total Automatic MKKV routing decisions by bounded reason.\n"
                     "# TYPE tripi_mkkv_auto_route_decisions_total counter\n");
    for (int r = 1; r < (int)TRIPI_MKKV_ROUTE_REASON_COUNT; r++) {
        off = append_fmt(out, out_cap, off,
                         "tripi_mkkv_auto_route_decisions_total{reason=\"%s\"} %llu\n",
                         tripi_mkkv_route_reason_str((TriPiMkkvRouteReason)r),
                         (unsigned long long)snap->by_reason[r]);
    }
    off = append_fmt(out, out_cap, off,
                     "# HELP tripi_mkkv_auto_route_outcomes_total Automatic MKKV routing outcomes.\n"
                     "# TYPE tripi_mkkv_auto_route_outcomes_total counter\n"
                     "tripi_mkkv_auto_route_outcomes_total{outcome=\"routed\"} %llu\n"
                     "tripi_mkkv_auto_route_outcomes_total{outcome=\"shadow_would_route\"} %llu\n"
                     "tripi_mkkv_auto_route_outcomes_total{outcome=\"shadow_fallback\"} %llu\n"
                     "tripi_mkkv_auto_route_outcomes_total{outcome=\"fallback_text\"} %llu\n"
                     "# HELP tripi_mkkv_auto_route_shadow_r5_total Shadow decision agreement vs R5 ground truth.\n"
                     "# TYPE tripi_mkkv_auto_route_shadow_r5_total counter\n"
                     "tripi_mkkv_auto_route_shadow_r5_total{match=\"agree\"} %llu\n"
                     "tripi_mkkv_auto_route_shadow_r5_total{match=\"disagree\"} %llu\n"
                     "# HELP tripi_mkkv_auto_route_retries_total Post-mutation clean-state fallback reset outcomes.\n"
                     "# TYPE tripi_mkkv_auto_route_retries_total counter\n"
                     "tripi_mkkv_auto_route_retries_total{result=\"reset_ok\"} %llu\n"
                     "tripi_mkkv_auto_route_retries_total{result=\"reset_failed\"} %llu\n"
                     "tripi_mkkv_auto_route_retries_total{result=\"blocked_after_output\"} %llu\n",
                     (unsigned long long)snap->routed_total,
                     (unsigned long long)snap->shadow_would_route_total,
                     (unsigned long long)snap->shadow_fallback_total,
                     (unsigned long long)snap->fallback_text_total,
                     (unsigned long long)snap->shadow_r5_agreements,
                     (unsigned long long)snap->shadow_r5_disagreements,
                     (unsigned long long)snap->retry_resets_ok,
                     (unsigned long long)snap->retry_reset_failures,
                     (unsigned long long)snap->retry_blocked_after_output);
    return off;
}

/* ============================================================================
 * Leak-Free Reference Binding, Submit Wiring & Post-Mutation Clean-State Guard
 * ============================================================================ */

void tripi_mkkv_route_cache_release_cb(void *ctx, void *ref) {
    tripi_mkkv_cache_release((TriPiMkkvCache *)ctx, (TriPiMkkvCacheEntry *)ref);
}

void tripi_mkkv_route_binding_init(TriPiMkkvRouteBinding *b,
                                   TriPiMkkvCache *cache,
                                   TriPiMkkvRouteDecision *dec) {
    if (!b) return;
    memset(b, 0, sizeof(*b));
    b->cache = cache;
    b->phase = TRIPI_MKKV_EXEC_INIT;
    if (dec && dec->use_mkkv && dec->page_ref) {
        b->page_ref   = dec->page_ref;
        dec->page_ref = NULL; /* single owner: prevent double release */
    }
}

int tripi_mkkv_route_binding_apply_submit(const TriPiMkkvRouteBinding *b,
                                          TriPiSchedSubmit *sub,
                                          TriPiReqOptions *req_opts_opt) {
    if (!b || !sub || !b->cache || !b->page_ref || b->released || b->ref_transferred) {
        return -1;
    }
    sub->mkkv_v2_blob         = b->page_ref->blob;
    sub->mkkv_v2_len          = b->page_ref->len;
    sub->mkkv_pos_offset      = 0;
    sub->mkkv_v2_ref          = b->page_ref;
    sub->mkkv_v2_ref_ctx      = b->cache;
    sub->mkkv_v2_ref_release  = tripi_mkkv_route_cache_release_cb;
    sub->prefix_len           = 0;
    sub->pin_checkpoint       = false;
    sub->save_turn_checkpoint = false;
    if (req_opts_opt) {
        req_opts_opt->state_option_flags |= TRIPI_STATE_OPT_NO_PREFIX_REUSE;
    }
    return 0;
}

void tripi_mkkv_route_binding_on_submit_result(TriPiMkkvRouteBinding *b,
                                               bool submitted_ok) {
    if (!b) return;
    if (submitted_ok) {
        b->ref_transferred = true;
        b->page_ref        = NULL; /* owned by TriPiSchedReq now */
        b->phase           = TRIPI_MKKV_EXEC_SUBMITTED;
    } else {
        tripi_mkkv_route_binding_release(b);
        b->phase = TRIPI_MKKV_EXEC_FINISHED;
    }
}

void tripi_mkkv_route_binding_release(TriPiMkkvRouteBinding *b) {
    if (!b) return;
    if (!b->ref_transferred && !b->released && b->cache && b->page_ref) {
        tripi_mkkv_cache_release(b->cache, b->page_ref);
        b->page_ref = NULL;
        b->released = true;
    } else if (b->page_ref && (b->ref_transferred || b->released)) {
        b->page_ref = NULL;
    }
}

void tripi_mkkv_route_binding_on_kv_mutated(TriPiMkkvRouteBinding *b) {
    if (!b) return;
    if (b->phase == TRIPI_MKKV_EXEC_OUTPUT_EMITTED) return;
    b->kv_mutated    = true;
    b->kv_reset_done = false;
    b->phase         = TRIPI_MKKV_EXEC_KV_MUTATED;
}

void tripi_mkkv_route_binding_on_output_token(TriPiMkkvRouteBinding *b) {
    if (!b) return;
    if (b->output_tokens_emitted < UINT32_MAX) {
        b->output_tokens_emitted++;
    }
    b->phase = TRIPI_MKKV_EXEC_OUTPUT_EMITTED;
}

int tripi_mkkv_route_binding_prepare_fallback_retry(TriPiMkkvRouteBinding *b,
                                                    TriPiMkkvRouter *router_opt,
                                                    TriPiMkkvResetFn reset_fn,
                                                    void *reset_ctx,
                                                    char *err,
                                                    size_t err_cap) {
    if (!b) {
        set_detail(err, err_cap, "null binding");
        return -1;
    }
    if (b->output_tokens_emitted > 0u || b->phase == TRIPI_MKKV_EXEC_OUTPUT_EMITTED) {
        if (router_opt) {
            pthread_mutex_lock(&router_opt->mu);
            router_opt->stats.retry_blocked_after_output++;
            pthread_mutex_unlock(&router_opt->mu);
        }
        set_detail(err, err_cap,
                   "fallback retry forbidden after %u output token(s) emitted",
                   (unsigned)b->output_tokens_emitted);
        return -1;
    }

    if (b->kv_mutated && !b->kv_reset_done) {
        if (!reset_fn) {
            if (router_opt) {
                pthread_mutex_lock(&router_opt->mu);
                router_opt->stats.retry_reset_failures++;
                pthread_mutex_unlock(&router_opt->mu);
            }
            set_detail(err, err_cap, "clean-state reset callback required after KV mutation");
            return -1;
        }
        if (reset_fn(reset_ctx) != 0) {
            if (router_opt) {
                pthread_mutex_lock(&router_opt->mu);
                router_opt->stats.retry_reset_failures++;
                pthread_mutex_unlock(&router_opt->mu);
            }
            set_detail(err, err_cap, "post-mutation clean-state KV reset failed; refusing retry");
            return -1;
        }
        b->kv_mutated    = false;
        b->kv_reset_done = true;
        if (router_opt) {
            pthread_mutex_lock(&router_opt->mu);
            router_opt->stats.retry_resets_ok++;
            pthread_mutex_unlock(&router_opt->mu);
        }
    }

    tripi_mkkv_route_binding_release(b);
    b->phase = TRIPI_MKKV_EXEC_RESET_CLEAN;
    return 0;
}
