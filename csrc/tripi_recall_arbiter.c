/*
 * tripi_recall_arbiter.c - Cost-Aware Adaptive Recall Arbiter (R1).
 *
 * Server-only module. Never calls abort() or exit(). Thread-safe under TSan.
 */
#define _GNU_SOURCE

#include "tripi_recall_arbiter.h"

#include <ctype.h>
#include <math.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "tripi_time.h"

/* ============================================================================
 * Internal Per-Model EWMA & Arbiter State
 * ============================================================================ */

#define ARBITER_MIN_PREFILL_MS_PER_TOK 0.05
#define ARBITER_MAX_PREFILL_MS_PER_TOK 100.0
#define ARBITER_MIN_QUERY_MS           0.05
#define ARBITER_MAX_QUERY_MS           5000.0
#define ARBITER_MIN_PACK_MS_PER_TOK    0.001
#define ARBITER_MAX_PACK_MS_PER_TOK    5.0

typedef struct {
    bool     used;
    char     model_id[128];
    double   prefill_ms_per_tok;
    double   query_ms;
    double   pack_ms_per_tok;
    uint64_t prefill_samples;
    uint64_t query_samples;
    uint64_t pack_samples;
} ArbiterModelTiming;

struct TriPiRecallArbiter {
    pthread_mutex_t          mu;
    TriPiRecallArbiterConfig cfg;
    ArbiterModelTiming       models[TRIPI_RECALL_ARBITER_MAX_MODELS];
    uint32_t                 n_models;
    TriPiRecallArbiterStats  stats;
};

/* ============================================================================
 * Utility Helpers
 * ============================================================================ */

static double clamp_d(double v, double lo, double hi) {
    if (!isfinite(v)) return lo;
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

static bool ascii_ieq(const char *a, size_t alen, const char *b) {
    size_t blen = strlen(b);
    if (alen != blen) return false;
    for (size_t i = 0; i < alen; i++) {
        if (tolower((unsigned char)a[i]) != tolower((unsigned char)b[i])) return false;
    }
    return true;
}

static bool is_ident_char(unsigned char c) {
    return isalnum(c) || c == '_';
}

/* Bounded exact case-sensitive substring search */
static bool mem_contains_exact(const char *hay, size_t hay_len,
                               const char *ndl, size_t ndl_len) {
    if (!hay || !ndl || ndl_len == 0u || ndl_len > hay_len) return false;
    const char first = ndl[0];
    size_t limit = hay_len - ndl_len;
    for (size_t i = 0; i <= limit; i++) {
        if (hay[i] == first && memcmp(hay + i, ndl, ndl_len) == 0) {
            return true;
        }
    }
    return false;
}

/* Bounded exact case-sensitive word-bounded identifier match */
static bool mem_contains_ident_exact(const char *hay, size_t hay_len,
                                     const char *ndl, size_t ndl_len) {
    if (!hay || !ndl || ndl_len == 0u || ndl_len > hay_len) return false;
    const char first = ndl[0];
    size_t limit = hay_len - ndl_len;
    for (size_t i = 0; i <= limit; i++) {
        if (hay[i] == first && memcmp(hay + i, ndl, ndl_len) == 0) {
            bool left_ok  = (i == 0u) || !is_ident_char((unsigned char)hay[i - 1u]);
            bool right_ok = (i + ndl_len == hay_len) ||
                            !is_ident_char((unsigned char)hay[i + ndl_len]);
            if (left_ok && right_ok) return true;
        }
    }
    return false;
}

static uint64_t fnv1a_64(const char *s, size_t len) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; i++) {
        h ^= (uint64_t)(unsigned char)s[i];
        h *= 1099511628211ULL;
    }
    return h;
}

/* ============================================================================
 * Enum Parsers & String Converters
 * ============================================================================ */

void tripi_recall_arbiter_config_default(TriPiRecallArbiterConfig *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->mode                       = TRIPI_RECALL_ARBITER_OFF;
    cfg->min_score_balanced         = TRIPI_RECALL_ARBITER_BALANCED_FLOOR;
    cfg->min_score_strict           = TRIPI_RECALL_ARBITER_STRICT_FLOOR;
    cfg->min_margin_balanced        = TRIPI_RECALL_ARBITER_BALANCED_MARGIN;
    cfg->min_margin_strict          = TRIPI_RECALL_ARBITER_STRICT_MARGIN;
    cfg->visible_overlap_threshold  = TRIPI_RECALL_ARBITER_DEFAULT_OVERLAP;
    cfg->compact_max_tokens         = TRIPI_RECALL_ARBITER_COMPACT_MAX_TOKS;
    cfg->medium_max_tokens          = TRIPI_RECALL_ARBITER_MEDIUM_MAX_TOKS;
    cfg->default_prefill_ms_per_tok = 2.0;
    cfg->default_query_ms           = 15.0;
    cfg->default_pack_ms_per_tok    = 0.02;
    cfg->ewma_alpha                 = 0.20;
    cfg->evidence_value_ms_balanced = 160.0;
    cfg->evidence_value_ms_strict   = 155.0;
    cfg->strict_utility_margin_ms   = 20.0;
    cfg->explicit_min_score         = 0.0;
    cfg->explicit_min_score_set     = false;
}

int tripi_recall_arbiter_mode_parse(const char *s, TriPiRecallArbiterMode *out) {
    if (!s || !s[0] || !out) return -1;
    size_t len = strlen(s);
    if (ascii_ieq(s, len, "off") || ascii_ieq(s, len, "0") || ascii_ieq(s, len, "false")) {
        *out = TRIPI_RECALL_ARBITER_OFF;
        return 0;
    }
    if (ascii_ieq(s, len, "balanced")) {
        *out = TRIPI_RECALL_ARBITER_BALANCED;
        return 0;
    }
    if (ascii_ieq(s, len, "strict")) {
        *out = TRIPI_RECALL_ARBITER_STRICT;
        return 0;
    }
    return -1;
}

const char *tripi_recall_arbiter_mode_name(TriPiRecallArbiterMode mode) {
    switch (mode) {
        case TRIPI_RECALL_ARBITER_OFF:      return "off";
        case TRIPI_RECALL_ARBITER_BALANCED: return "balanced";
        case TRIPI_RECALL_ARBITER_STRICT:   return "strict";
        default:                            return "off";
    }
}

int tripi_recall_budget_mode_parse(const char *s, TriPiRecallBudgetMode *out) {
    if (!s || !s[0] || !out) return -1;
    size_t len = strlen(s);
    if (ascii_ieq(s, len, "auto"))    { *out = TRIPI_RECALL_BUDGET_AUTO;    return 0; }
    if (ascii_ieq(s, len, "skip"))    { *out = TRIPI_RECALL_BUDGET_SKIP;    return 0; }
    if (ascii_ieq(s, len, "compact")) { *out = TRIPI_RECALL_BUDGET_COMPACT; return 0; }
    if (ascii_ieq(s, len, "medium"))  { *out = TRIPI_RECALL_BUDGET_MEDIUM;  return 0; }
    if (ascii_ieq(s, len, "full"))    { *out = TRIPI_RECALL_BUDGET_FULL;    return 0; }
    return -1;
}

const char *tripi_recall_budget_mode_name(TriPiRecallBudgetMode bm) {
    switch (bm) {
        case TRIPI_RECALL_BUDGET_AUTO:    return "auto";
        case TRIPI_RECALL_BUDGET_SKIP:    return "skip";
        case TRIPI_RECALL_BUDGET_COMPACT: return "compact";
        case TRIPI_RECALL_BUDGET_MEDIUM:  return "medium";
        case TRIPI_RECALL_BUDGET_FULL:    return "full";
        default:                          return "auto";
    }
}

const char *tripi_recall_budget_tier_name(TriPiRecallBudgetTier tier) {
    switch (tier) {
        case TRIPI_RECALL_TIER_SKIP:    return "skip";
        case TRIPI_RECALL_TIER_COMPACT: return "compact";
        case TRIPI_RECALL_TIER_MEDIUM:  return "medium";
        case TRIPI_RECALL_TIER_FULL:    return "full";
        default:                        return "skip";
    }
}

const char *tripi_recall_arbiter_reason_str(TriPiRecallArbiterReason r) {
    switch (r) {
        case TRIPI_RECALL_REASON_NONE:              return "none";
        case TRIPI_RECALL_REASON_ARBITER_OFF:       return "arbiter_off";
        case TRIPI_RECALL_REASON_EXPLICIT_DISABLED: return "explicit_disabled";
        case TRIPI_RECALL_REASON_EXPLICIT_OVERRIDE: return "explicit_override";
        case TRIPI_RECALL_REASON_PRE_SKIP_ACK:      return "pre_skip_ack";
        case TRIPI_RECALL_REASON_PRE_SKIP_TRIVIAL:  return "pre_skip_trivial_fmt";
        case TRIPI_RECALL_REASON_NO_BUDGET:         return "no_budget";
        case TRIPI_RECALL_REASON_NO_HITS:           return "no_hits";
        case TRIPI_RECALL_REASON_LOW_SCORE:         return "low_score";
        case TRIPI_RECALL_REASON_NOISY_MARGIN:      return "noisy_margin";
        case TRIPI_RECALL_REASON_VISIBLE_OVERLAP:   return "visible_overlap";
        case TRIPI_RECALL_REASON_LOW_UTILITY:       return "low_utility";
        case TRIPI_RECALL_REASON_INJECT_COMPACT:    return "inject_compact";
        case TRIPI_RECALL_REASON_INJECT_MEDIUM:     return "inject_medium";
        case TRIPI_RECALL_REASON_INJECT_FULL:       return "inject_full";
        case TRIPI_RECALL_REASON_PACK_FAILED:       return "pack_failed";
        default:                                    return "unknown";
    }
}

/* ============================================================================
 * Lifecycle & Bounded Per-Model Timing Table
 * ============================================================================ */

TriPiRecallArbiter *tripi_recall_arbiter_create(const TriPiRecallArbiterConfig *cfg) {
    TriPiRecallArbiter *arb = (TriPiRecallArbiter *)calloc(1u, sizeof(TriPiRecallArbiter));
    if (!arb) return NULL;
    if (pthread_mutex_init(&arb->mu, NULL) != 0) {
        free(arb);
        return NULL;
    }
    if (cfg) {
        arb->cfg = *cfg;
    } else {
        tripi_recall_arbiter_config_default(&arb->cfg);
    }

    /* Sanitize numeric configuration bounds */
    if (!isfinite(arb->cfg.min_score_balanced) || arb->cfg.min_score_balanced < 0.0) {
        arb->cfg.min_score_balanced = TRIPI_RECALL_ARBITER_BALANCED_FLOOR;
    }
    if (!isfinite(arb->cfg.min_score_strict) || arb->cfg.min_score_strict < 0.0) {
        arb->cfg.min_score_strict = TRIPI_RECALL_ARBITER_STRICT_FLOOR;
    }
    if (!isfinite(arb->cfg.min_margin_balanced) || arb->cfg.min_margin_balanced < 0.0) {
        arb->cfg.min_margin_balanced = TRIPI_RECALL_ARBITER_BALANCED_MARGIN;
    }
    if (!isfinite(arb->cfg.min_margin_strict) || arb->cfg.min_margin_strict < 0.0) {
        arb->cfg.min_margin_strict = TRIPI_RECALL_ARBITER_STRICT_MARGIN;
    }
    if (!isfinite(arb->cfg.visible_overlap_threshold) ||
        arb->cfg.visible_overlap_threshold <= 0.0 ||
        arb->cfg.visible_overlap_threshold > 1.0) {
        arb->cfg.visible_overlap_threshold = TRIPI_RECALL_ARBITER_DEFAULT_OVERLAP;
    }
    if (arb->cfg.compact_max_tokens <= 0) {
        arb->cfg.compact_max_tokens = TRIPI_RECALL_ARBITER_COMPACT_MAX_TOKS;
    }
    if (arb->cfg.medium_max_tokens < arb->cfg.compact_max_tokens) {
        arb->cfg.medium_max_tokens = TRIPI_RECALL_ARBITER_MEDIUM_MAX_TOKS;
    }
    arb->cfg.default_prefill_ms_per_tok = clamp_d(
        arb->cfg.default_prefill_ms_per_tok > 0.0 ? arb->cfg.default_prefill_ms_per_tok : 2.0,
        ARBITER_MIN_PREFILL_MS_PER_TOK, ARBITER_MAX_PREFILL_MS_PER_TOK);
    arb->cfg.default_query_ms = clamp_d(
        arb->cfg.default_query_ms > 0.0 ? arb->cfg.default_query_ms : 15.0,
        ARBITER_MIN_QUERY_MS, ARBITER_MAX_QUERY_MS);
    arb->cfg.default_pack_ms_per_tok = clamp_d(
        arb->cfg.default_pack_ms_per_tok > 0.0 ? arb->cfg.default_pack_ms_per_tok : 0.02,
        ARBITER_MIN_PACK_MS_PER_TOK, ARBITER_MAX_PACK_MS_PER_TOK);
    if (!isfinite(arb->cfg.ewma_alpha) || arb->cfg.ewma_alpha <= 0.0 || arb->cfg.ewma_alpha > 1.0) {
        arb->cfg.ewma_alpha = 0.20;
    }
    if (!isfinite(arb->cfg.evidence_value_ms_balanced) || arb->cfg.evidence_value_ms_balanced <= 0.0) {
        arb->cfg.evidence_value_ms_balanced = 160.0;
    }
    if (!isfinite(arb->cfg.evidence_value_ms_strict) || arb->cfg.evidence_value_ms_strict <= 0.0) {
        arb->cfg.evidence_value_ms_strict = 155.0;
    }
    if (!isfinite(arb->cfg.strict_utility_margin_ms) || arb->cfg.strict_utility_margin_ms < 0.0) {
        arb->cfg.strict_utility_margin_ms = 20.0;
    }

    arb->stats.mode                         = arb->cfg.mode;
    arb->stats.last_prefill_ewma_ms_per_tok = arb->cfg.default_prefill_ms_per_tok;
    arb->stats.last_query_ewma_ms           = arb->cfg.default_query_ms;
    return arb;
}

void tripi_recall_arbiter_destroy(TriPiRecallArbiter *arb) {
    if (!arb) return;
    pthread_mutex_destroy(&arb->mu);
    free(arb);
}

TriPiRecallArbiterMode tripi_recall_arbiter_mode(const TriPiRecallArbiter *arb) {
    return arb ? arb->cfg.mode : TRIPI_RECALL_ARBITER_OFF;
}

static ArbiterModelTiming *find_or_alloc_model_locked(TriPiRecallArbiter *arb,
                                                      const char *model_id) {
    const char *key = (model_id && model_id[0]) ? model_id : "_default";
    for (uint32_t i = 0u; i < arb->n_models; i++) {
        if (arb->models[i].used && strcmp(arb->models[i].model_id, key) == 0) {
            return &arb->models[i];
        }
    }
    if (arb->n_models < TRIPI_RECALL_ARBITER_MAX_MODELS) {
        ArbiterModelTiming *mt = &arb->models[arb->n_models++];
        memset(mt, 0, sizeof(*mt));
        mt->used               = true;
        mt->prefill_ms_per_tok = arb->cfg.default_prefill_ms_per_tok;
        mt->query_ms           = arb->cfg.default_query_ms;
        mt->pack_ms_per_tok    = arb->cfg.default_pack_ms_per_tok;
        snprintf(mt->model_id, sizeof(mt->model_id), "%s", key);
        return mt;
    }
    /* Bounded overflow falls back to slot 0 so memory never grows unboundedly */
    return &arb->models[0];
}

void tripi_recall_arbiter_observe_prefill(TriPiRecallArbiter *arb,
                                          const char *model_id,
                                          int32_t uncached_tokens,
                                          double prefill_ms) {
    if (!arb) return;
    pthread_mutex_lock(&arb->mu);
    if (uncached_tokens <= 0 || !isfinite(prefill_ms) || prefill_ms <= 0.0 ||
        prefill_ms > 600000.0) {
        arb->stats.bad_timing_observations_total++;
        pthread_mutex_unlock(&arb->mu);
        return;
    }
    double ms_per_tok = prefill_ms / (double)uncached_tokens;
    if (!isfinite(ms_per_tok) || ms_per_tok <= 0.0) {
        arb->stats.bad_timing_observations_total++;
        pthread_mutex_unlock(&arb->mu);
        return;
    }
    ms_per_tok = clamp_d(ms_per_tok, ARBITER_MIN_PREFILL_MS_PER_TOK, ARBITER_MAX_PREFILL_MS_PER_TOK);
    ArbiterModelTiming *mt = find_or_alloc_model_locked(arb, model_id);
    if (mt->prefill_samples == 0u) {
        mt->prefill_ms_per_tok = ms_per_tok;
    } else {
        double a = arb->cfg.ewma_alpha;
        mt->prefill_ms_per_tok = (1.0 - a) * mt->prefill_ms_per_tok + a * ms_per_tok;
    }
    mt->prefill_samples++;
    arb->stats.last_prefill_ewma_ms_per_tok = mt->prefill_ms_per_tok;
    pthread_mutex_unlock(&arb->mu);
}

void tripi_recall_arbiter_observe_query(TriPiRecallArbiter *arb,
                                        const char *model_id,
                                        double query_ms) {
    if (!arb) return;
    pthread_mutex_lock(&arb->mu);
    if (!isfinite(query_ms) || query_ms < 0.0 || query_ms > 60000.0) {
        arb->stats.bad_timing_observations_total++;
        pthread_mutex_unlock(&arb->mu);
        return;
    }
    double q = clamp_d(query_ms, ARBITER_MIN_QUERY_MS, ARBITER_MAX_QUERY_MS);
    ArbiterModelTiming *mt = find_or_alloc_model_locked(arb, model_id);
    if (mt->query_samples == 0u) {
        mt->query_ms = q;
    } else {
        double a = arb->cfg.ewma_alpha;
        mt->query_ms = (1.0 - a) * mt->query_ms + a * q;
    }
    mt->query_samples++;
    arb->stats.last_query_ewma_ms = mt->query_ms;
    pthread_mutex_unlock(&arb->mu);
}

static void observe_pack_locked(TriPiRecallArbiter *arb, const char *model_id,
                                int32_t injected_toks, double pack_ms) {
    if (!arb || injected_toks <= 0 || !isfinite(pack_ms) || pack_ms < 0.0 || pack_ms > 60000.0) {
        return;
    }
    double ms_per_tok = clamp_d(pack_ms / (double)injected_toks,
                                ARBITER_MIN_PACK_MS_PER_TOK, ARBITER_MAX_PACK_MS_PER_TOK);
    ArbiterModelTiming *mt = find_or_alloc_model_locked(arb, model_id);
    if (mt->pack_samples == 0u) {
        mt->pack_ms_per_tok = ms_per_tok;
    } else {
        double a = arb->cfg.ewma_alpha;
        mt->pack_ms_per_tok = (1.0 - a) * mt->pack_ms_per_tok + a * ms_per_tok;
    }
    mt->pack_samples++;
}

void tripi_recall_arbiter_get_model_ewma(TriPiRecallArbiter *arb,
                                         const char *model_id,
                                         double *out_prefill_ms_per_tok,
                                         double *out_query_ms,
                                         double *out_pack_ms_per_tok) {
    double pf = 2.0, qm = 15.0, pk = 0.02;
    if (arb) {
        pthread_mutex_lock(&arb->mu);
        const char *key = (model_id && model_id[0]) ? model_id : "_default";
        pf = arb->cfg.default_prefill_ms_per_tok;
        qm = arb->cfg.default_query_ms;
        pk = arb->cfg.default_pack_ms_per_tok;
        for (uint32_t i = 0u; i < arb->n_models; i++) {
            if (arb->models[i].used && strcmp(arb->models[i].model_id, key) == 0) {
                pf = arb->models[i].prefill_ms_per_tok;
                qm = arb->models[i].query_ms;
                pk = arb->models[i].pack_ms_per_tok;
                break;
            }
        }
        pthread_mutex_unlock(&arb->mu);
    }
    if (out_prefill_ms_per_tok) *out_prefill_ms_per_tok = pf;
    if (out_query_ms)           *out_query_ms           = qm;
    if (out_pack_ms_per_tok)    *out_pack_ms_per_tok    = pk;
}

/* ============================================================================
 * Query Signal Classification & Pre-Search Protection (Fast-Skip Guard)
 * ============================================================================ */

static bool is_known_short_ack_word(const char *s, size_t len) {
    static const char *const k_acks[] = {
        "ok", "okay", "k", "kk", "yes", "yep", "yeah", "yup",
        "no", "nope", "nah", "sure", "thx", "ty", "thanks", "hi",
        "hey", "hello", "bye", "cheers", "cool", "nice", "great",
        "awesome", "perfect", "fine", "lgtm", "done", "understood"
    };
    for (size_t i = 0; i < sizeof(k_acks) / sizeof(k_acks[0]); i++) {
        if (ascii_ieq(s, len, k_acks[i])) return true;
    }
    return false;
}

/* Decode one UTF-8 codepoint (returns byte length 1..4, or 1 on invalid byte). */
static size_t decode_utf8_cp(const unsigned char *s, size_t len, uint32_t *out_cp) {
    if (len == 0u) { *out_cp = 0u; return 0u; }
    unsigned char c0 = s[0];
    if (c0 < 0x80u) {
        *out_cp = (uint32_t)c0;
        return 1u;
    }
    if ((c0 & 0xE0u) == 0xC0u && len >= 2u && (s[1] & 0xC0u) == 0x80u) {
        *out_cp = (((uint32_t)(c0 & 0x1Fu)) << 6) | (uint32_t)(s[1] & 0x3Fu);
        return 2u;
    }
    if ((c0 & 0xF0u) == 0xE0u && len >= 3u &&
        (s[1] & 0xC0u) == 0x80u && (s[2] & 0xC0u) == 0x80u) {
        *out_cp = (((uint32_t)(c0 & 0x0Fu)) << 12) |
                  (((uint32_t)(s[1] & 0x3Fu)) << 6) |
                  (uint32_t)(s[2] & 0x3Fu);
        return 3u;
    }
    if ((c0 & 0xF8u) == 0xF0u && len >= 4u &&
        (s[1] & 0xC0u) == 0x80u && (s[2] & 0xC0u) == 0x80u && (s[3] & 0xC0u) == 0x80u) {
        *out_cp = (((uint32_t)(c0 & 0x07u)) << 18) |
                  (((uint32_t)(s[1] & 0x3Fu)) << 12) |
                  (((uint32_t)(s[2] & 0x3Fu)) << 6) |
                  (uint32_t)(s[3] & 0x3Fu);
        return 4u;
    }
    *out_cp = 0xFFFDu;
    return 1u;
}

static bool query_has_non_english_utf8(const char *q, size_t len) {
    size_t scan = (len > 4096u) ? 4096u : len;
    size_t i = 0u;
    while (i < scan) {
        unsigned char c = (unsigned char)q[i];
        if (c < 0x80u) {
            i++;
            continue;
        }
        uint32_t cp = 0u;
        size_t adv = decode_utf8_cp((const unsigned char *)q + i, scan - i, &cp);
        i += (adv > 0u) ? adv : 1u;
        /* Protect ALL non-ASCII scripts & accented Latin letters (excluding pure ASCII
         * typography punctuation U+2000..U+206F like curly apostrophes/dashes). */
        if (cp >= 0x00C0u && !(cp >= 0x2000u && cp <= 0x206Fu)) {
            return true;
        }
    }
    return false;
}

static bool token_looks_like_path_or_file(const char *s, size_t len) {
    if (len < 2u) return false;
    for (size_t i = 0; i < len; i++) {
        if (s[i] == '/' || s[i] == '\\') return true;
    }
    /* Check extension pattern: <alnum/underscore/dash>.<1..6 alpha/alnum> */
    const char *dot = NULL;
    for (size_t i = len; i > 0u; i--) {
        if (s[i - 1u] == '.') { dot = s + (i - 1u); break; }
    }
    if (dot && dot > s && (size_t)(s + len - dot) >= 2u && (size_t)(s + len - dot) <= 7u) {
        size_t ext_len = (size_t)(s + len - dot - 1);
        bool all_alnum = true;
        bool has_alpha = false;
        for (size_t k = 0; k < ext_len; k++) {
            unsigned char c = (unsigned char)dot[1 + k];
            if (!isalnum(c)) { all_alnum = false; break; }
            if (isalpha(c)) has_alpha = true;
        }
        if (all_alnum && has_alpha) {
            /* Exclude trailing sentence period already stripped; ensure stem has alnum */
            if (isalnum((unsigned char)dot[-1])) return true;
        }
    }
    /* Well-known extensionless build filenames */
    if (ascii_ieq(s, len, "Makefile") || ascii_ieq(s, len, "Dockerfile") ||
        ascii_ieq(s, len, "CMakeLists")) {
        return true;
    }
    return false;
}

static bool token_is_protected_ident_or_error(const char *s, size_t len) {
    if (len == 0u) return false;
    bool has_upper = false, has_lower = false, has_digit = false, has_under = false;
    bool has_camel = false, has_dot_member = false;
    for (size_t i = 0; i < len; i++) {
        unsigned char c = (unsigned char)s[i];
        if (isupper(c)) {
            if (i > 0u && islower((unsigned char)s[i - 1u])) has_camel = true;
            has_upper = true;
        } else if (islower(c)) {
            has_lower = true;
        } else if (isdigit(c)) {
            has_digit = true;
        } else if (c == '_') {
            has_under = true;
        } else if (c == '.' && i > 0u && i + 1u < len &&
                   is_ident_char((unsigned char)s[i - 1u]) &&
                   is_ident_char((unsigned char)s[i + 1u])) {
            has_dot_member = true;
        }
    }
    if (has_under && (has_upper || has_lower || has_digit)) return true; /* snake_case / _private */
    if (has_camel) return true;                                          /* camelCase / TriPiAuth */
    if (has_dot_member) return true;                                     /* S.gc_faulted / a.b */
    if (has_digit) return true;                                          /* error numbers, hex, E2B, 404, L123 */
    if (len >= 2u && has_upper && !has_lower && !is_known_short_ack_word(s, len)) {
        /* ALL_CAPS identifier / errno / macro (ENOENT, SIGKILL, MKKV, NPU, KV, SSE) */
        return true;
    }
    return false;
}

static bool query_has_protected_code_or_symbol(const char *q, size_t len, bool *out_non_english) {
    if (out_non_english) *out_non_english = false;
    if (!q || len == 0u) return false;

    if (query_has_non_english_utf8(q, len)) {
        if (out_non_english) *out_non_english = true;
        return true;
    }

    size_t scan = (len > 4096u) ? 4096u : len;

    /* Immediate code/path/operator syntax checks */
    for (size_t i = 0; i < scan; i++) {
        char c = q[i];
        if (c == '`' || c == '{' || c == '}' || c == '[' || c == ']' ||
            c == ';' || c == '=' || c == '/' || c == '\\' || c == '#') {
            return true;
        }
        if (c == '(' && i + 1u < scan && q[i + 1u] == ')') return true;
        if (c == '-' && i + 1u < scan && q[i + 1u] == '>') return true;
        if (c == ':' && i + 1u < scan && q[i + 1u] == ':') return true;
        if (c == ':' && i + 1u < scan && isdigit((unsigned char)q[i + 1u])) return true; /* file:42 */
    }

    /* Token-level inspection */
    size_t i = 0u;
    int word_count = 0;
    while (i < scan) {
        while (i < scan && !(isalnum((unsigned char)q[i]) || q[i] == '_' ||
                             q[i] == '.' || q[i] == '-' || q[i] == '/' || q[i] == '\\')) {
            i++;
        }
        size_t s = i;
        while (i < scan && (isalnum((unsigned char)q[i]) || q[i] == '_' ||
                            q[i] == '.' || q[i] == '-' || q[i] == '/' || q[i] == '\\')) {
            i++;
        }
        size_t e = i;
        while (s < e && (q[s] == '.' || q[s] == '-')) s++;
        while (e > s && (q[e - 1u] == '.' || q[e - 1u] == '-')) e--;
        size_t l = e - s;
        if (l == 0u) continue;
        word_count++;

        if (token_looks_like_path_or_file(q + s, l)) return true;
        if (token_is_protected_ident_or_error(q + s, l)) return true;

        /* Protect explicit error / lookup / external-codebase keywords */
        if (ascii_ieq(q + s, l, "errno") || ascii_ieq(q + s, l, "sigkill") ||
            ascii_ieq(q + s, l, "sigterm") || ascii_ieq(q + s, l, "segfault") ||
            ascii_ieq(q + s, l, "traceback") || ascii_ieq(q + s, l, "stacktrace") ||
            ascii_ieq(q + s, l, "codebase") || ascii_ieq(q + s, l, "repository") ||
            ascii_ieq(q + s, l, "repo") || ascii_ieq(q + s, l, "commit") ||
            ascii_ieq(q + s, l, "function") || ascii_ieq(q + s, l, "struct") ||
            ascii_ieq(q + s, l, "typedef") || ascii_ieq(q + s, l, "header")) {
            return true;
        }
    }

    /* Protect a single-token unknown identifier (e.g. "mmap", "ioctl", "panvk") */
    if (word_count == 1) {
        size_t s = 0u;
        while (s < scan && isspace((unsigned char)q[s])) s++;
        size_t e = scan;
        while (e > s && (isspace((unsigned char)q[e - 1u]) ||
                         q[e - 1u] == '.' || q[e - 1u] == '!' || q[e - 1u] == '?')) {
            e--;
        }
        if (e > s && !is_known_short_ack_word(q + s, e - s) &&
            !ascii_ieq(q + s, e - s, "tldr") &&
            !ascii_ieq(q + s, e - s, "continue") &&
            !ascii_ieq(q + s, e - s, "proceed")) {
            return true;
        }
    }

    return false;
}

/* Normalize ASCII query to lowercase single-spaced words without outer punctuation. */
static size_t normalize_ascii_phrase(const char *q, size_t len, char *out, size_t cap) {
    if (!q || len == 0u || !out || cap == 0u) return 0u;
    size_t w = 0u;
    bool prev_space = true;
    for (size_t i = 0; i < len && w + 1u < cap; i++) {
        unsigned char c = (unsigned char)q[i];
        if (isalnum(c) || c == '\'') {
            out[w++] = (char)tolower(c);
            prev_space = false;
        } else if (isspace(c) || c == '.' || c == '!' || c == '?' || c == ',' || c == ':') {
            if (!prev_space && w + 1u < cap) {
                out[w++] = ' ';
                prev_space = true;
            }
        } else {
            /* Unexpected non-trivial punctuation -> keep verbatim so strict match fails safely */
            out[w++] = (char)c;
            prev_space = false;
        }
    }
    while (w > 0u && out[w - 1u] == ' ') w--;
    out[w] = '\0';
    return w;
}

static bool is_high_confidence_ack(const char *norm, size_t norm_len, TriPiRecallArbiterMode mode) {
    if (norm_len == 0u || norm_len > 48u) return false;
    static const char *const k_balanced_acks[] = {
        "ok", "okay", "k", "kk", "ok thanks", "okay thanks", "ok thank you",
        "yes", "yep", "yeah", "yup", "yes please", "yes thanks",
        "no", "nope", "nah", "no thanks", "no thank you",
        "sure", "sure thing", "of course",
        "thanks", "thank you", "thank you very much", "thank you so much",
        "thanks a lot", "many thanks", "thx", "ty",
        "got it", "got it thanks", "understood", "makes sense", "that makes sense",
        "sounds good", "sounds great", "looks good", "looks good to me", "lgtm",
        "great", "great thanks", "awesome", "awesome thanks", "perfect", "perfect thanks",
        "nice", "cool", "fine", "all good", "will do", "done", "cheers",
        "hi", "hello", "hey", "hi there", "hello there",
        "good morning", "good afternoon", "good evening",
        "bye", "goodbye", "see you", "take care"
    };
    for (size_t i = 0; i < sizeof(k_balanced_acks) / sizeof(k_balanced_acks[0]); i++) {
        if (strcmp(norm, k_balanced_acks[i]) == 0) return true;
    }
    if (mode == TRIPI_RECALL_ARBITER_STRICT) {
        static const char *const k_strict_acks[] = {
            "continue", "please continue", "go ahead", "proceed", "carry on", "next"
        };
        for (size_t i = 0; i < sizeof(k_strict_acks) / sizeof(k_strict_acks[0]); i++) {
            if (strcmp(norm, k_strict_acks[i]) == 0) return true;
        }
    }
    return false;
}

static bool is_trivial_formatting_request(const char *norm, size_t norm_len,
                                          TriPiRecallArbiterMode mode) {
    if (norm_len == 0u || norm_len > 96u) return false;
    /* Never pre-skip open-ended questions asking for external facts */
    if (strncmp(norm, "what ", 5) == 0 || strncmp(norm, "where ", 6) == 0 ||
        strncmp(norm, "which ", 6) == 0 || strncmp(norm, "why ", 4) == 0 ||
        strncmp(norm, "how ", 4) == 0 || strncmp(norm, "who ", 4) == 0 ||
        strncmp(norm, "when ", 5) == 0 || strncmp(norm, "find ", 5) == 0 ||
        strncmp(norm, "search ", 7) == 0 || strncmp(norm, "explain ", 8) == 0 ||
        strncmp(norm, "check ", 6) == 0 || strncmp(norm, "look up ", 8) == 0) {
        return false;
    }

    static const char *const k_exact_fmt[] = {
        "tldr", "tl dr", "json only", "yaml only", "markdown only",
        "bullet points please", "bulleted list please", "markdown table please",
        "make it shorter", "make that shorter", "shorten this", "shorten that",
        "make it concise", "make that more concise", "make it more concise",
        "rewrite more concisely", "rewrite this more concisely", "rewrite that more concisely",
        "fix grammar", "fix typos", "fix the typos", "fix spelling",
        "rephrase this", "rephrase that", "rewrite this more politely",
        "rewrite that more politely", "uppercase this", "uppercase that",
        "lowercase this", "lowercase that", "indent this", "indent that",
        "add bullet points", "summarize above", "summarize that",
        "summarize that in one sentence", "summarize this in one sentence",
        "format as json", "format that as json", "format this as json",
        "format as yaml", "format that as yaml", "format this as yaml",
        "format as markdown", "format that as markdown", "format this as markdown",
        "format as table", "format that as a table", "format this as a table",
        "convert to json", "convert that to json", "convert this to json",
        "convert to yaml", "convert that to yaml", "convert this to yaml",
        "convert to markdown", "convert that to markdown", "convert this to markdown",
        "convert to a table", "convert that to a table", "convert this to a table",
        "turn this into a table", "turn that into a table",
        "put this in a table", "put that in a table",
        "turn this into bullet points", "turn that into bullet points",
        "make it a bulleted list", "make that a bulleted list",
        "wrap in markdown", "wrap that in markdown", "wrap this in markdown"
    };
    for (size_t i = 0; i < sizeof(k_exact_fmt) / sizeof(k_exact_fmt[0]); i++) {
        if (strcmp(norm, k_exact_fmt[i]) == 0) return true;
    }

    /* Prefix pattern with strict short word count and NO external object nouns */
    int words = 1;
    for (size_t i = 0; i < norm_len; i++) {
        if (norm[i] == ' ') words++;
    }
    int max_words = (mode == TRIPI_RECALL_ARBITER_STRICT) ? 10 : 8;
    if (words > max_words) return false;

    static const char *const k_prefixes[] = {
        "please format ", "format that as ", "format this as ", "format it as ",
        "convert that to ", "convert this to ", "convert it to ",
        "turn that into ", "turn this into ", "rewrite that as ", "rewrite this as ",
        "please shorten ", "please rephrase ", "please make it ", "make this more "
    };
    bool has_pfx = false;
    for (size_t i = 0; i < sizeof(k_prefixes) / sizeof(k_prefixes[0]); i++) {
        size_t pl = strlen(k_prefixes[i]);
        if (norm_len > pl && strncmp(norm, k_prefixes[i], pl) == 0) {
            has_pfx = true;
            break;
        }
    }
    if (!has_pfx) return false;

    /* Must refer to a pure formatting target and NOT to an external file/code/memory topic */
    if (strstr(norm, "json") != NULL || strstr(norm, "yaml") != NULL ||
        strstr(norm, "markdown") != NULL || strstr(norm, "table") != NULL ||
        strstr(norm, "bullet") != NULL || strstr(norm, "csv") != NULL ||
        strstr(norm, "list") != NULL || strstr(norm, "concise") != NULL ||
        strstr(norm, "shorter") != NULL || strstr(norm, "polite") != NULL ||
        strstr(norm, "sentence") != NULL || strstr(norm, "paragraph") != NULL) {
        if (strstr(norm, "file") == NULL && strstr(norm, "code") == NULL &&
            strstr(norm, "config") == NULL && strstr(norm, "memory") == NULL &&
            strstr(norm, "doc") == NULL && strstr(norm, "error") == NULL &&
            strstr(norm, "log") == NULL) {
            return true;
        }
    }
    return false;
}

/* ============================================================================
 * Pre-Search Fast Skip Check
 * ============================================================================ */

static void record_decision_stats_locked(TriPiRecallArbiter *arb,
                                         const TriPiRecallArbiterDecision *dec) {
    if (!arb || !dec) return;
    arb->stats.decisions_total++;
    if ((int)dec->reason >= 0 && (int)dec->reason < (int)TRIPI_RECALL_REASON_COUNT) {
        arb->stats.by_reason[dec->reason]++;
    }
    if ((int)dec->chosen_tier >= 0 && (int)dec->chosen_tier < (int)TRIPI_RECALL_TIER_COUNT) {
        arb->stats.by_tier[dec->chosen_tier]++;
    }
    if (dec->explicit_override) arb->stats.explicit_overrides_total++;
    if (dec->search_executed)   arb->stats.searches_executed_total++;
    if (dec->pre_skipped)       arb->stats.pre_skips_total++;
    if (!dec->injected && !dec->pre_skipped && dec->reason != TRIPI_RECALL_REASON_EXPLICIT_DISABLED) {
        arb->stats.post_skips_total++;
    }
    if (dec->injected) {
        arb->stats.injections_total++;
        if (dec->actual_injected_tokens > 0) {
            arb->stats.injected_tokens_total += (uint64_t)dec->actual_injected_tokens;
        }
    }
    if (dec->reason == TRIPI_RECALL_REASON_VISIBLE_OVERLAP) arb->stats.overlap_skips_total++;
    if (dec->reason == TRIPI_RECALL_REASON_NOISY_MARGIN)    arb->stats.noisy_margin_skips_total++;
    if (dec->reason == TRIPI_RECALL_REASON_LOW_SCORE)       arb->stats.low_score_skips_total++;
    if (dec->reason == TRIPI_RECALL_REASON_LOW_UTILITY)     arb->stats.low_utility_skips_total++;
}

bool tripi_recall_arbiter_pre_check(TriPiRecallArbiter *arb,
                                    const TriPiRecallArbiterPreInput *in,
                                    TriPiRecallArbiterDecision *out) {
    TriPiRecallArbiterDecision local;
    memset(&local, 0, sizeof(local));
    if (out) memset(out, 0, sizeof(*out));
    if (!in) {
        if (out) {
            out->reason        = TRIPI_RECALL_REASON_NO_HITS;
            out->chosen_tier   = TRIPI_RECALL_TIER_SKIP;
            out->should_search = false;
        }
        return false;
    }

    TriPiRecallArbiterMode mode = arb ? arb->cfg.mode : TRIPI_RECALL_ARBITER_OFF;
    double pf_ewma = 2.0, q_ewma = 15.0;
    tripi_recall_arbiter_get_model_ewma(arb, in->model_id, &pf_ewma, &q_ewma, NULL);

    local.mode                    = mode;
    local.predicted_query_ms      = q_ewma;
    local.prefill_ewma_ms_per_tok = pf_ewma;

    /* 1. Explicit disable (`use_recall=false` or `recall_budget_mode="skip"`) */
    if ((in->use_recall_explicit && !in->use_recall) ||
        (in->budget_mode_explicit && in->budget_mode == TRIPI_RECALL_BUDGET_SKIP)) {
        local.reason        = TRIPI_RECALL_REASON_EXPLICIT_DISABLED;
        local.chosen_tier   = TRIPI_RECALL_TIER_SKIP;
        local.should_search = false;
        local.pre_skipped   = true;
        if (arb) {
            pthread_mutex_lock(&arb->mu);
            record_decision_stats_locked(arb, &local);
            pthread_mutex_unlock(&arb->mu);
        }
        if (out) *out = local;
        return false;
    }

    /* 2. Empty query cannot search */
    if (!in->query || in->query_len == 0u) {
        local.reason        = TRIPI_RECALL_REASON_NO_HITS;
        local.chosen_tier   = TRIPI_RECALL_TIER_SKIP;
        local.should_search = false;
        local.pre_skipped   = true;
        if (arb) {
            pthread_mutex_lock(&arb->mu);
            record_decision_stats_locked(arb, &local);
            pthread_mutex_unlock(&arb->mu);
        }
        if (out) *out = local;
        return false;
    }

    /* 3. Explicit positive override (`use_recall=true` or `recall_budget_mode="full"`)
     *    NEVER pre-skipped! Always proceeds to hard context budget + store search. */
    bool explicit_pos = (in->use_recall_explicit && in->use_recall) ||
                        (in->budget_mode_explicit && in->budget_mode != TRIPI_RECALL_BUDGET_AUTO &&
                         in->budget_mode != TRIPI_RECALL_BUDGET_SKIP);
    if (explicit_pos) {
        local.explicit_override = true;
        local.should_search     = true;
        local.reason            = TRIPI_RECALL_REASON_EXPLICIT_OVERRIDE;
        if (out) *out = local;
        return true;
    }

    /* 4. Arbiter OFF: preserve legacy behavior identically (always proceed to budget/search) */
    if (mode == TRIPI_RECALL_ARBITER_OFF) {
        local.should_search = true;
        local.reason        = TRIPI_RECALL_REASON_ARBITER_OFF;
        if (out) *out = local;
        return true;
    }

    /* 5. Strictly protect identifiers, paths, code, error numbers, and non-English queries */
    bool non_en = false;
    if (query_has_protected_code_or_symbol(in->query, in->query_len, &non_en)) {
        local.has_protected_signal = true;
        local.has_non_english      = non_en;
        local.should_search        = true;
        if (out) *out = local;
        return true;
    }

    /* 6. Fast-skip high-confidence acknowledgements and trivial formatting requests */
    char norm[160];
    size_t norm_len = normalize_ascii_phrase(in->query,
                                             in->query_len < 150u ? in->query_len : 150u,
                                             norm, sizeof(norm));
    if (in->query_len <= 128u && is_high_confidence_ack(norm, norm_len, mode)) {
        local.reason             = TRIPI_RECALL_REASON_PRE_SKIP_ACK;
        local.chosen_tier        = TRIPI_RECALL_TIER_SKIP;
        local.should_search      = false;
        local.pre_skipped        = true;
        local.false_skip_tracked = true;
        if (arb) {
            pthread_mutex_lock(&arb->mu);
            record_decision_stats_locked(arb, &local);
            pthread_mutex_unlock(&arb->mu);
        }
        if (out) *out = local;
        return false;
    }

    if (in->query_len <= 160u && is_trivial_formatting_request(norm, norm_len, mode)) {
        local.reason             = TRIPI_RECALL_REASON_PRE_SKIP_TRIVIAL;
        local.chosen_tier        = TRIPI_RECALL_TIER_SKIP;
        local.should_search      = false;
        local.pre_skipped        = true;
        local.false_skip_tracked = true;
        if (arb) {
            pthread_mutex_lock(&arb->mu);
            record_decision_stats_locked(arb, &local);
            pthread_mutex_unlock(&arb->mu);
        }
        if (out) *out = local;
        return false;
    }

    local.should_search = true;
    if (out) *out = local;
    return true;
}

/* ============================================================================
 * Case-Sensitive Exact Identifier Extraction & Visible-Window Answer Overlap
 * ============================================================================ */

typedef struct {
    const char *s;
    size_t      len;
} TokSlice;

static int extract_case_sensitive_query_idents(const char *q, size_t qlen,
                                               TokSlice out[16]) {
    if (!q || qlen == 0u) return 0;
    size_t scan = (qlen > 2048u) ? 2048u : qlen;
    int n = 0;
    size_t i = 0u;
    while (i < scan && n < 16) {
        while (i < scan && !(isalnum((unsigned char)q[i]) || q[i] == '_' ||
                             q[i] == '.' || q[i] == '-' || q[i] == '/')) {
            i++;
        }
        size_t s = i;
        while (i < scan && (isalnum((unsigned char)q[i]) || q[i] == '_' ||
                            q[i] == '.' || q[i] == '-' || q[i] == '/')) {
            i++;
        }
        size_t e = i;
        while (s < e && (q[s] == '.' || q[s] == '-')) s++;
        while (e > s && (q[e - 1u] == '.' || q[e - 1u] == '-')) e--;
        size_t l = e - s;
        if (l < 2u) continue;
        if (token_looks_like_path_or_file(q + s, l) ||
            token_is_protected_ident_or_error(q + s, l)) {
            out[n].s   = q + s;
            out[n].len = l;
            n++;
        }
    }
    return n;
}

static bool hit_has_exact_ident_match(const TriPiRecallHit *hit,
                                      const TokSlice *idents, int n_idents) {
    if (!hit || !hit->text || hit->text_len == 0u || !idents || n_idents <= 0) return false;
    size_t scan = (hit->text_len > 4096u) ? 4096u : hit->text_len;
    for (int i = 0; i < n_idents; i++) {
        if (mem_contains_ident_exact(hit->text, scan, idents[i].s, idents[i].len)) {
            return true;
        }
        if (hit->doc_id[0] &&
            mem_contains_exact(hit->doc_id, strlen(hit->doc_id), idents[i].s, idents[i].len)) {
            return true;
        }
    }
    return false;
}

/* Normalize a line for bounded case-sensitive comparison:
 * trim leading/trailing whitespace and collapse internal runs of spaces/tabs to one space,
 * STRICTLY preserving exact letter case and code punctuation! */
static size_t normalize_line_case_sensitive(const char *s, size_t len, char *out, size_t cap) {
    if (!s || len == 0u || !out || cap < 2u) return 0u;
    size_t a = 0u, b = len;
    while (a < b && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) a++;
    while (b > a && (s[b - 1u] == ' ' || s[b - 1u] == '\t' || s[b - 1u] == '\r' || s[b - 1u] == '\n')) b--;
    size_t w = 0u;
    bool in_ws = false;
    for (size_t i = a; i < b && w + 1u < cap; i++) {
        char c = s[i];
        if (c == ' ' || c == '\t') {
            if (!in_ws) {
                out[w++] = ' ';
                in_ws = true;
            }
        } else {
            out[w++] = c;
            in_ws = false;
        }
    }
    out[w] = '\0';
    return w;
}

static bool is_synthetic_header_or_trivial_line(const char *line, size_t len) {
    if (len < 8u) return true;
    /* Skip chunk provenance headers "[doc:L1-L2]" or "--- doc:L1-L2 ---" */
    if (line[0] == '[' && line[len - 1u] == ']' && strstr(line, ":L") != NULL) return true;
    if (len >= 6u && strncmp(line, "--- ", 4) == 0 && strncmp(line + len - 4u, " ---", 4) == 0) {
        return true;
    }
    /* Require at least 6 alphanumeric characters (skip pure punctuation/brace/separator lines) */
    size_t alnum_cnt = 0u;
    for (size_t i = 0; i < len; i++) {
        if (isalnum((unsigned char)line[i])) alnum_cnt++;
    }
    return alnum_cnt < 6u;
}

/* Verify that a candidate line carries substantive answer evidence BEYOND bare query tokens.
 * A bare symbol mention (e.g. "tripi_foo_bar" or "check tripi_foo_bar") MUST return false! */
static bool line_has_substantive_non_query_content(const char *line, size_t line_len,
                                                   const char *query, size_t query_len) {
    int non_query_tokens = 0;
    size_t non_query_chars = 0u;
    size_t i = 0u;
    while (i < line_len) {
        while (i < line_len && !is_ident_char((unsigned char)line[i])) i++;
        size_t s = i;
        while (i < line_len && is_ident_char((unsigned char)line[i])) i++;
        size_t l = i - s;
        if (l == 0u) continue;

        bool in_query = false;
        if (query && query_len > 0u) {
            /* Check if this token already appears in the query (case-insensitive check
             * so a line that merely echoes query words is not treated as novel evidence). */
            size_t qi = 0u;
            while (qi < query_len) {
                while (qi < query_len && !is_ident_char((unsigned char)query[qi])) qi++;
                size_t qs = qi;
                while (qi < query_len && is_ident_char((unsigned char)query[qi])) qi++;
                size_t ql = qi - qs;
                if (ql == l && strncasecmp(query + qs, line + s, l) == 0) {
                    in_query = true;
                    break;
                }
            }
        }
        if (!in_query) {
            /* Exclude trivial 1-2 char English glue words; keep digits/values/code types/identifiers */
            bool has_digit = false;
            for (size_t k = 0; k < l; k++) {
                if (isdigit((unsigned char)line[s + k])) { has_digit = true; break; }
            }
            if (l >= 3u || has_digit) {
                non_query_tokens++;
                non_query_chars += l;
            }
        }
    }
    return (non_query_tokens >= 2) || (non_query_tokens >= 1 && non_query_chars >= 4u);
}

typedef struct {
    uint64_t hash;
    uint32_t off;
    uint16_t len;
} VisLineEntry;

double tripi_recall_arbiter_compute_visible_overlap(const char *query, size_t query_len,
                                                    const char *visible_window, size_t visible_len,
                                                    const TriPiRecallHit *hits, int n_hits,
                                                    int *out_matched_lines,
                                                    int *out_total_lines) {
    if (out_matched_lines) *out_matched_lines = 0;
    if (out_total_lines)   *out_total_lines   = 0;
    if (!visible_window || visible_len == 0u || !hits || n_hits <= 0) return 0.0;

    /* Bound visible window to tail TRIPI_RECALL_ARBITER_MAX_VISIBLE_BYTES (recent active window) */
    const char *vis_ptr = visible_window;
    size_t vis_sz = visible_len;
    if (vis_sz > TRIPI_RECALL_ARBITER_MAX_VISIBLE_BYTES) {
        size_t skip = vis_sz - TRIPI_RECALL_ARBITER_MAX_VISIBLE_BYTES;
        /* Advance to next newline so we don't start mid-line */
        const char *nl = (const char *)memchr(vis_ptr + skip, '\n', vis_sz - skip);
        if (nl) {
            size_t adv = (size_t)(nl + 1 - vis_ptr);
            vis_ptr += adv;
            vis_sz  -= adv;
        } else {
            vis_ptr += skip;
            vis_sz  -= skip;
        }
    }

    /* Build bounded normalized case-sensitive line index of visible active window */
    VisLineEntry *vis_entries = (VisLineEntry *)malloc(
        TRIPI_RECALL_ARBITER_MAX_VISIBLE_LINES * sizeof(VisLineEntry));
    char *vis_pool = (char *)malloc(vis_sz + TRIPI_RECALL_ARBITER_MAX_VISIBLE_LINES + 16u);
    if (!vis_entries || !vis_pool) {
        free(vis_entries);
        free(vis_pool);
        return 0.0;
    }

    /* Index the newest bounded lines from the tail of the visible active window so recent
     * turns are ALWAYS captured even when the 64 KiB window contains >512 short lines. */
    size_t n_vis = 0u;
    size_t pool_used = 0u;
    size_t end_p = vis_sz;
    while (end_p > 0u && n_vis < TRIPI_RECALL_ARBITER_MAX_VISIBLE_LINES) {
        size_t line_end = end_p;
        if (vis_ptr[line_end - 1u] == '\n') line_end--;
        size_t line_start = line_end;
        while (line_start > 0u && vis_ptr[line_start - 1u] != '\n') {
            line_start--;
        }
        size_t raw_len = line_end - line_start;
        char norm_buf[512];
        size_t nlen = normalize_line_case_sensitive(vis_ptr + line_start, raw_len, norm_buf, sizeof(norm_buf));
        if (nlen >= 8u && pool_used + nlen + 1u <= vis_sz + TRIPI_RECALL_ARBITER_MAX_VISIBLE_LINES + 8u) {
            memcpy(vis_pool + pool_used, norm_buf, nlen);
            vis_pool[pool_used + nlen] = '\0';
            vis_entries[n_vis].hash = fnv1a_64(norm_buf, nlen);
            vis_entries[n_vis].off  = (uint32_t)pool_used;
            vis_entries[n_vis].len  = (uint16_t)nlen;
            pool_used += nlen + 1u;
            n_vis++;
        }
        end_p = line_start;
    }

    if (n_vis == 0u) {
        free(vis_entries);
        free(vis_pool);
        return 0.0;
    }

    /* Inspect substantive candidate answer lines from top hits (strictly bounded work!) */
    int max_hits = (n_hits < 4) ? n_hits : 4;
    int total_lines = 0;
    int matched_lines = 0;
    uint64_t seen_hashes[TRIPI_RECALL_ARBITER_MAX_HIT_LINES];
    int n_seen = 0;

    for (int h = 0; h < max_hits && total_lines < (int)TRIPI_RECALL_ARBITER_MAX_HIT_LINES; h++) {
        const char *txt = hits[h].text;
        size_t tlen = hits[h].text_len;
        if (!txt || tlen == 0u) continue;
        if (tlen > 4096u) tlen = 4096u;

        size_t hp = 0u;
        while (hp < tlen && total_lines < (int)TRIPI_RECALL_ARBITER_MAX_HIT_LINES) {
            const char *nl = (const char *)memchr(txt + hp, '\n', tlen - hp);
            size_t raw_len = nl ? (size_t)(nl - (txt + hp)) : (tlen - hp);
            char cand[512];
            size_t clen = normalize_line_case_sensitive(txt + hp, raw_len, cand, sizeof(cand));
            hp += raw_len + (nl ? 1u : 0u);

            if (is_synthetic_header_or_trivial_line(cand, clen)) continue;
            if (!line_has_substantive_non_query_content(cand, clen, query, query_len)) continue;

            uint64_t ch = fnv1a_64(cand, clen);
            bool dup = false;
            for (int k = 0; k < n_seen; k++) {
                if (seen_hashes[k] == ch) { dup = true; break; }
            }
            if (dup) continue;
            if (n_seen < (int)TRIPI_RECALL_ARBITER_MAX_HIT_LINES) {
                seen_hashes[n_seen++] = ch;
            }

            total_lines++;

            /* Exact case-sensitive line match OR bounded exact substring inside a visible line */
            bool found = false;
            for (size_t v = 0u; v < n_vis; v++) {
                if (vis_entries[v].len == (uint16_t)clen &&
                    vis_entries[v].hash == ch &&
                    memcmp(vis_pool + vis_entries[v].off, cand, clen) == 0) {
                    found = true;
                    break;
                }
            }
            if (!found && clen >= 16u) {
                for (size_t v = 0u; v < n_vis; v++) {
                    if (vis_entries[v].len > (uint16_t)clen &&
                        mem_contains_exact(vis_pool + vis_entries[v].off, vis_entries[v].len,
                                           cand, clen)) {
                        found = true;
                        break;
                    }
                }
            }
            if (found) matched_lines++;
        }
    }

    free(vis_entries);
    free(vis_pool);

    if (out_matched_lines) *out_matched_lines = matched_lines;
    if (out_total_lines)   *out_total_lines   = total_lines;
    if (total_lines <= 0) return 0.0;
    return (double)matched_lines / (double)total_lines;
}

/* ============================================================================
 * Per-Tier Utility Scoring & Bounded Packing
 * ============================================================================ */

static int count_distinct_docs(const TriPiRecallHit *hits, int n_hits) {
    int scan = (n_hits < TRIPI_RECALL_ARBITER_MAX_HITS_SCAN)
             ? n_hits : TRIPI_RECALL_ARBITER_MAX_HITS_SCAN;
    const char *seen[TRIPI_RECALL_ARBITER_MAX_HITS_SCAN];
    int n_seen = 0;
    for (int i = 0; i < scan; i++) {
        const char *d = hits[i].doc_id[0] ? hits[i].doc_id : "";
        bool found = false;
        for (int k = 0; k < n_seen; k++) {
            if (strcmp(seen[k], d) == 0) { found = true; break; }
        }
        if (!found) seen[n_seen++] = d;
    }
    return n_seen;
}

/* Estimate incremental evidence value (ms-equivalent) and expected extra tokens for a tier.
 * Search cost is STRICTLY SUNK and NOT included here! */
static void score_tier_utility(
    const TriPiRecallArbiterConfig *cfg,
    const TriPiRecallHit *hits,
    int n_hits,
    double score_floor,
    bool has_exact_ident,
    double visible_overlap,
    double prefill_ms_per_tok,
    double pack_ms_per_tok,
    double prefix_reuse_prob,
    int32_t tier_max_toks,
    size_t tier_max_chars,
    double *out_evidence_ms,
    double *out_cost_ms,
    double *out_utility
) {
    if (tier_max_toks <= 0 || tier_max_chars == 0u || !hits || n_hits <= 0) {
        *out_evidence_ms = 0.0;
        *out_cost_ms     = 0.0;
        *out_utility     = 0.0;
        return;
    }

    int scan = (n_hits < TRIPI_RECALL_ARBITER_MAX_HITS_SCAN)
             ? n_hits : TRIPI_RECALL_ARBITER_MAX_HITS_SCAN;
    double ev_scale = (cfg->mode == TRIPI_RECALL_ARBITER_STRICT)
                    ? cfg->evidence_value_ms_strict
                    : cfg->evidence_value_ms_balanced;
    double novelty = clamp_d(1.0 - visible_overlap, 0.0, 1.0);

    /* Walk ranked hits to estimate how much unique evidence fits inside tier_max_chars */
    size_t chars_budget_rem = tier_max_chars;
    size_t covered_chars = 0u;
    double ev_units = 0.0;
    const char *seen_docs[TRIPI_RECALL_ARBITER_MAX_HITS_SCAN];
    int n_seen_docs = 0;

    for (int i = 0; i < scan && chars_budget_rem > 0u; i++) {
        size_t hlen = (hits[i].text && hits[i].text_len > 0u) ? hits[i].text_len : 0u;
        if (hlen == 0u) continue;

        double sc = isfinite(hits[i].relevance_score) ? hits[i].relevance_score : 0.0;
        if (sc <= 0.0 && i > 0) continue;

        size_t take = (hlen <= chars_budget_rem) ? hlen : chars_budget_rem;
        double frac = (double)take / (double)hlen;
        /* Sublinear marginal coverage curve so partial snippets still convey anchor facts */
        double cov = sqrt(frac);

        /* Normalized hit strength relative to score floor */
        double floor_ref = (score_floor > 0.5) ? score_floor : 2.5;
        double rel_strength = clamp_d(sc / floor_ref, 0.25, 3.0);

        /* Rank decay */
        double rank_w = 1.0 / (1.0 + 0.35 * (double)i);

        /* Diversity bonus when this hit introduces a new distinct high-scoring document */
        bool new_doc = true;
        const char *did = hits[i].doc_id[0] ? hits[i].doc_id : "";
        for (int d = 0; d < n_seen_docs; d++) {
            if (strcmp(seen_docs[d], did) == 0) { new_doc = false; break; }
        }
        double div_w = 1.0;
        if (new_doc) {
            seen_docs[n_seen_docs++] = did;
            div_w = (i == 0) ? 1.0 : 1.25;
        } else {
            /* Same-doc continuation adds less marginal value than a new corroborating file */
            div_w = 0.55;
        }

        ev_units += rel_strength * rank_w * div_w * cov;
        covered_chars    += take;
        chars_budget_rem -= take;
    }

    if (has_exact_ident) {
        ev_units *= 1.30;
    }
    double evidence_ms = ev_units * ev_scale * novelty;

    /* Estimate actual incremental tokens for this tier (~3.2 chars/tok + ~24 header/wrapper toks) */
    int32_t est_toks = (int32_t)((covered_chars + 2u) / 3u) + 24;
    if (est_toks > tier_max_toks) est_toks = tier_max_toks;
    if (est_toks < 1) est_toks = 1;

    /* Incremental prefill & packing cost (search is SUNK -> NOT subtracted!).
     * Higher prefix_reuse_prob means the stable prefix before the user turn is cached,
     * so ONLY these incremental tail tokens pay prefill cost (no prefix invalidation).
     * When prefix_reuse_prob is low (cold prompt), prefill bandwidth is slightly more
     * amortized against full prompt compute, modeled via a gentle bounded factor [0.85, 1.0]. */
    double reuse_clamped = clamp_d(prefix_reuse_prob, 0.0, 1.0);
    double marginal_pf_factor = 0.85 + 0.15 * reuse_clamped;
    double prefill_cost_ms = (double)est_toks * prefill_ms_per_tok * marginal_pf_factor;
    double pack_cost_ms    = (double)est_toks * pack_ms_per_tok + 1.5;
    double total_cost_ms   = prefill_cost_ms + pack_cost_ms;

    *out_evidence_ms = evidence_ms;
    *out_cost_ms     = total_cost_ms;
    *out_utility     = evidence_ms - total_cost_ms;
}

static int pack_and_verify_tier(
    const TriPiRecallArbiterPostInput *in,
    int32_t tier_max_toks,
    size_t tier_max_chars,
    int32_t hard_max_prompt_toks,
    char **out_merged,
    size_t *out_merged_len,
    char *out_sources_csv,
    size_t sources_cap,
    int32_t *out_actual_injected_toks
) {
    *out_merged = NULL;
    *out_merged_len = 0u;
    if (out_sources_csv && sources_cap > 0u) out_sources_csv[0] = '\0';
    if (out_actual_injected_toks) *out_actual_injected_toks = 0;

    if (tier_max_toks <= 0 || tier_max_chars == 0u || hard_max_prompt_toks <= 0) return -1;

    int32_t tier_prompt_cap = hard_max_prompt_toks;
    if (in->base_tokens > 0 && tier_max_toks < hard_max_prompt_toks - in->base_tokens) {
        tier_prompt_cap = in->base_tokens + tier_max_toks;
    }
    if (tier_prompt_cap > hard_max_prompt_toks) tier_prompt_cap = hard_max_prompt_toks;
    if (tier_prompt_cap <= in->base_tokens) return -1;

    char *merged = NULL;
    size_t merged_len = 0u;
    int rc = tripi_recall_pack_user_turn_ex(
        in->store_opt,
        in->query, in->query_len,
        in->hits, in->n_hits,
        tier_max_chars,
        tier_prompt_cap,
        in->count_toks_fn,
        in->count_ctx,
        in->force_raw_fallback,
        &merged, &merged_len,
        out_sources_csv, sources_cap);
    if (rc != 0 || !merged || merged_len == 0u) {
        free(merged);
        return -1;
    }

    /* Final verification count: strictly enforce token cap & compute actual_injected_tokens */
    int32_t actual_extra = 0;
    if (in->count_toks_fn) {
        int32_t final_toks = in->count_toks_fn(merged, merged_len, in->count_ctx);
        if (final_toks <= 0 || final_toks > tier_prompt_cap || final_toks > hard_max_prompt_toks) {
            free(merged);
            return -1;
        }
        actual_extra = (final_toks > in->base_tokens) ? (final_toks - in->base_tokens) : 0;
    } else {
        size_t delta_bytes = (merged_len > in->query_len) ? (merged_len - in->query_len) : 0u;
        actual_extra = (int32_t)((delta_bytes + 2u) / 3u);
        if (actual_extra > tier_max_toks) actual_extra = tier_max_toks;
    }

    *out_merged = merged;
    *out_merged_len = merged_len;
    if (out_actual_injected_toks) *out_actual_injected_toks = actual_extra;
    return 0;
}

int tripi_recall_arbiter_evaluate_and_pack(TriPiRecallArbiter *arb,
                                           const TriPiRecallArbiterPostInput *in,
                                           TriPiRecallArbiterDecision *out_dec,
                                           char **out_merged,
                                           size_t *out_merged_len) {
    if (out_merged) *out_merged = NULL;
    if (out_merged_len) *out_merged_len = 0u;
    if (!in || !out_dec || !out_merged || !out_merged_len) return -1;

    memset(out_dec, 0, sizeof(*out_dec));

    TriPiRecallArbiterConfig cfg;
    if (arb) {
        pthread_mutex_lock(&arb->mu);
        cfg = arb->cfg;
        pthread_mutex_unlock(&arb->mu);
    } else {
        tripi_recall_arbiter_config_default(&cfg);
    }

    /* Learn from measured query latency (rejecting invalid/negative/NaN timings) */
    double pf_ewma = cfg.default_prefill_ms_per_tok;
    double q_ewma  = cfg.default_query_ms;
    double pk_ewma = cfg.default_pack_ms_per_tok;
    if (arb) {
        tripi_recall_arbiter_get_model_ewma(arb, in->model_id, &pf_ewma, &q_ewma, &pk_ewma);
        tripi_recall_arbiter_observe_query(arb, in->model_id, in->measured_query_ms);
    }

    out_dec->mode                    = cfg.mode;
    out_dec->should_search           = true;
    out_dec->search_executed         = true;
    out_dec->predicted_query_ms      = q_ewma;
    out_dec->measured_query_ms       = (isfinite(in->measured_query_ms) && in->measured_query_ms >= 0.0)
                                     ? in->measured_query_ms : 0.0;
    out_dec->prefill_ewma_ms_per_tok = pf_ewma;
    out_dec->base_tokens             = in->base_tokens;

    /* Explicit disable check (defensive) */
    if ((in->use_recall_explicit && !in->use_recall) ||
        (in->budget_mode_explicit && in->budget_mode == TRIPI_RECALL_BUDGET_SKIP)) {
        out_dec->reason      = TRIPI_RECALL_REASON_EXPLICIT_DISABLED;
        out_dec->chosen_tier = TRIPI_RECALL_TIER_SKIP;
        if (arb) {
            pthread_mutex_lock(&arb->mu);
            record_decision_stats_locked(arb, out_dec);
            pthread_mutex_unlock(&arb->mu);
        }
        return 0;
    }

    /* Hard context & headroom budget via tripi_recall_compute_budget */
    int32_t max_prompt_toks = 0;
    size_t  full_max_chars  = 0u;
    int32_t avail_toks = tripi_recall_compute_budget(
        in->tmax, in->effective_ctx, in->base_tokens, in->max_new,
        &max_prompt_toks, &full_max_chars);
    out_dec->max_prompt_tokens = max_prompt_toks;
    out_dec->avail_tokens      = avail_toks;

    if (avail_toks <= 0 || full_max_chars == 0u) {
        out_dec->reason             = TRIPI_RECALL_REASON_NO_BUDGET;
        out_dec->chosen_tier        = TRIPI_RECALL_TIER_SKIP;
        out_dec->false_skip_tracked = true;
        if (arb) {
            pthread_mutex_lock(&arb->mu);
            record_decision_stats_locked(arb, out_dec);
            pthread_mutex_unlock(&arb->mu);
        }
        return 0;
    }

    if (!in->hits || in->n_hits <= 0) {
        out_dec->reason             = TRIPI_RECALL_REASON_NO_HITS;
        out_dec->chosen_tier        = TRIPI_RECALL_TIER_SKIP;
        out_dec->false_skip_tracked = true;
        if (arb) {
            pthread_mutex_lock(&arb->mu);
            record_decision_stats_locked(arb, out_dec);
            pthread_mutex_unlock(&arb->mu);
        }
        return 0;
    }

    /* Extract calibrated post-search signals */
    double top_score = isfinite(in->hits[0].relevance_score) ? in->hits[0].relevance_score : 0.0;
    double second_score = 0.0;
    double second_distinct_score = -1.0;
    if (in->n_hits >= 2) {
        second_score = isfinite(in->hits[1].relevance_score) ? in->hits[1].relevance_score : 0.0;
        for (int i = 1; i < in->n_hits; i++) {
            double si = isfinite(in->hits[i].relevance_score) ? in->hits[i].relevance_score : 0.0;
            bool same_doc = (in->hits[0].doc_id[0] && in->hits[i].doc_id[0] &&
                             strcmp(in->hits[0].doc_id, in->hits[i].doc_id) == 0);
            if (!same_doc) {
                second_distinct_score = si;
                break;
            }
        }
    }
    double margin = (in->n_hits >= 2)
                  ? ((second_distinct_score >= 0.0) ? (top_score - second_distinct_score)
                                                    : (top_score - second_score))
                  : top_score;
    if (margin < 0.0) margin = 0.0;

    TokSlice qidents[16];
    int n_qidents = extract_case_sensitive_query_idents(in->query, in->query_len, qidents);
    bool exact_ident = false;
    int scan_id = (in->n_hits < 3) ? in->n_hits : 3;
    for (int i = 0; i < scan_id; i++) {
        if (hit_has_exact_ident_match(&in->hits[i], qidents, n_qidents)) {
            exact_ident = true;
            break;
        }
    }
    bool same_doc_corroborated = (in->n_hits >= 2 && in->hits[0].doc_id[0] &&
                                  in->hits[1].doc_id[0] &&
                                  strcmp(in->hits[0].doc_id, in->hits[1].doc_id) == 0);

    out_dec->top_score             = top_score;
    out_dec->second_score          = second_score;
    out_dec->score_margin          = margin;
    out_dec->distinct_docs         = count_distinct_docs(in->hits, in->n_hits);
    out_dec->has_exact_ident_match = exact_ident;
    out_dec->has_protected_signal  = (n_qidents > 0);

    bool explicit_pos = (in->use_recall_explicit && in->use_recall) ||
                        (in->budget_mode_explicit &&
                         in->budget_mode != TRIPI_RECALL_BUDGET_AUTO &&
                         in->budget_mode != TRIPI_RECALL_BUDGET_SKIP);
    out_dec->explicit_override = explicit_pos;

    /* ---- Legacy OFF mode: preserve exact historical behavior ---- */
    if (cfg.mode == TRIPI_RECALL_ARBITER_OFF && !in->budget_mode_explicit) {
        double eff_min = cfg.explicit_min_score_set
                       ? cfg.explicit_min_score
                       : (in->auto_triggered ? TRIPI_RECALL_DEFAULT_MIN_SCORE : 0.0);
        if (eff_min > 0.0 && top_score < eff_min) {
            out_dec->reason             = TRIPI_RECALL_REASON_LOW_SCORE;
            out_dec->chosen_tier        = TRIPI_RECALL_TIER_SKIP;
            out_dec->false_skip_tracked = true;
            if (arb) {
                pthread_mutex_lock(&arb->mu);
                record_decision_stats_locked(arb, out_dec);
                pthread_mutex_unlock(&arb->mu);
            }
            return 0;
        }
        double pt0 = tripi_mono_sec();
        int32_t act_toks = 0;
        int prc = pack_and_verify_tier(in, avail_toks, full_max_chars, max_prompt_toks,
                                       out_merged, out_merged_len,
                                       out_dec->sources_csv, sizeof(out_dec->sources_csv),
                                       &act_toks);
        out_dec->pack_ms = (tripi_mono_sec() - pt0) * 1e3;
        if (prc == 0) {
            out_dec->injected               = true;
            out_dec->chosen_tier            = TRIPI_RECALL_TIER_FULL;
            out_dec->tier_max_tokens        = avail_toks;
            out_dec->actual_injected_tokens = act_toks;
            out_dec->reason                 = TRIPI_RECALL_REASON_ARBITER_OFF;
        } else {
            out_dec->reason             = TRIPI_RECALL_REASON_PACK_FAILED;
            out_dec->chosen_tier        = TRIPI_RECALL_TIER_SKIP;
            out_dec->false_skip_tracked = true;
        }
        if (arb) {
            pthread_mutex_lock(&arb->mu);
            if (out_dec->injected) observe_pack_locked(arb, in->model_id, act_toks, out_dec->pack_ms);
            record_decision_stats_locked(arb, out_dec);
            pthread_mutex_unlock(&arb->mu);
        }
        return 0;
    }

    /* ---- Visible active window answer-line overlap check (bounded, case-sensitive) ---- */
    int matched_l = 0, total_l = 0;
    double overlap = tripi_recall_arbiter_compute_visible_overlap(
        in->query, in->query_len,
        in->visible_window, in->visible_window_len,
        in->hits, in->n_hits,
        &matched_l, &total_l);
    out_dec->visible_overlap      = overlap;
    out_dec->matched_answer_lines = matched_l;
    out_dec->total_answer_lines   = total_l;

    /* Calibrated score floor & separation margin */
    double score_floor = cfg.explicit_min_score_set
                       ? cfg.explicit_min_score
                       : ((cfg.mode == TRIPI_RECALL_ARBITER_STRICT)
                          ? cfg.min_score_strict : cfg.min_score_balanced);
    double min_margin = (cfg.mode == TRIPI_RECALL_ARBITER_STRICT)
                      ? cfg.min_margin_strict : cfg.min_margin_balanced;

    /* Apply calibrated filters unless caller explicitly overrode recall */
    if (!explicit_pos) {
        if (score_floor > 0.0 && top_score < score_floor) {
            out_dec->reason             = TRIPI_RECALL_REASON_LOW_SCORE;
            out_dec->chosen_tier        = TRIPI_RECALL_TIER_SKIP;
            out_dec->false_skip_tracked = true;
            if (arb) {
                pthread_mutex_lock(&arb->mu);
                record_decision_stats_locked(arb, out_dec);
                pthread_mutex_unlock(&arb->mu);
            }
            return 0;
        }

        /* Noisy separation margin gate: reject flat, ambiguous cross-doc scores near the floor
         * when there is NO exact case-sensitive identifier match and NO same-doc corroboration. */
        double relax_band = score_floor + ((cfg.mode == TRIPI_RECALL_ARBITER_STRICT) ? 2.5 : 1.5);
        if (in->n_hits >= 2 && second_distinct_score >= 0.0 &&
            top_score < relax_band && margin < min_margin &&
            !exact_ident && !same_doc_corroborated) {
            out_dec->reason             = TRIPI_RECALL_REASON_NOISY_MARGIN;
            out_dec->chosen_tier        = TRIPI_RECALL_TIER_SKIP;
            out_dec->false_skip_tracked = true;
            if (arb) {
                pthread_mutex_lock(&arb->mu);
                record_decision_stats_locked(arb, out_dec);
                pthread_mutex_unlock(&arb->mu);
            }
            return 0;
        }

        /* Visible active window answer-line overlap suppression (default >= 80%) */
        if (total_l > 0 && overlap >= cfg.visible_overlap_threshold) {
            out_dec->reason             = TRIPI_RECALL_REASON_VISIBLE_OVERLAP;
            out_dec->chosen_tier        = TRIPI_RECALL_TIER_SKIP;
            out_dec->false_skip_tracked = true;
            if (arb) {
                pthread_mutex_lock(&arb->mu);
                record_decision_stats_locked(arb, out_dec);
                pthread_mutex_unlock(&arb->mu);
            }
            return 0;
        }
    }

    /* ---- Compute tier token/char budgets strictly within tripi_recall_compute_budget ---- */
    int32_t tier_toks[TRIPI_RECALL_TIER_COUNT];
    size_t  tier_chars[TRIPI_RECALL_TIER_COUNT];

    tier_toks[TRIPI_RECALL_TIER_SKIP]    = 0;
    tier_chars[TRIPI_RECALL_TIER_SKIP]   = 0u;

    tier_toks[TRIPI_RECALL_TIER_COMPACT] = (avail_toks < cfg.compact_max_tokens)
                                         ? avail_toks : cfg.compact_max_tokens;
    tier_chars[TRIPI_RECALL_TIER_COMPACT] = (size_t)tier_toks[TRIPI_RECALL_TIER_COMPACT] * 3u;
    if (tier_chars[TRIPI_RECALL_TIER_COMPACT] > full_max_chars) {
        tier_chars[TRIPI_RECALL_TIER_COMPACT] = full_max_chars;
    }

    tier_toks[TRIPI_RECALL_TIER_MEDIUM]  = (avail_toks < cfg.medium_max_tokens)
                                         ? avail_toks : cfg.medium_max_tokens;
    tier_chars[TRIPI_RECALL_TIER_MEDIUM] = (size_t)tier_toks[TRIPI_RECALL_TIER_MEDIUM] * 3u;
    if (tier_chars[TRIPI_RECALL_TIER_MEDIUM] > full_max_chars) {
        tier_chars[TRIPI_RECALL_TIER_MEDIUM] = full_max_chars;
    }

    tier_toks[TRIPI_RECALL_TIER_FULL]    = avail_toks;
    tier_chars[TRIPI_RECALL_TIER_FULL]   = full_max_chars;

    double prefix_reuse = in->prefix_reuse_prob;
    if (!isfinite(prefix_reuse) || prefix_reuse < 0.0) {
        prefix_reuse = (in->stable_prefix_tokens >= 16) ? 0.85 : 0.0;
    } else {
        prefix_reuse = clamp_d(prefix_reuse, 0.0, 1.0);
    }

    /* Score all 4 tiers (search latency is SUNK and excluded!) */
    out_dec->tier_evidence_ms[TRIPI_RECALL_TIER_SKIP] = 0.0;
    out_dec->tier_cost_ms[TRIPI_RECALL_TIER_SKIP]     = 0.0;
    out_dec->tier_utility[TRIPI_RECALL_TIER_SKIP]     = 0.0;

    for (int t = TRIPI_RECALL_TIER_COMPACT; t <= TRIPI_RECALL_TIER_FULL; t++) {
        score_tier_utility(&cfg, in->hits, in->n_hits, score_floor,
                           exact_ident, overlap,
                           pf_ewma, pk_ewma, prefix_reuse,
                           tier_toks[t], tier_chars[t],
                           &out_dec->tier_evidence_ms[t],
                           &out_dec->tier_cost_ms[t],
                           &out_dec->tier_utility[t]);
    }

    /* Choose winning tier */
    TriPiRecallBudgetTier chosen = TRIPI_RECALL_TIER_SKIP;
    if (in->budget_mode_explicit && in->budget_mode == TRIPI_RECALL_BUDGET_FULL) {
        chosen = TRIPI_RECALL_TIER_FULL;
    } else if (in->budget_mode_explicit && in->budget_mode == TRIPI_RECALL_BUDGET_MEDIUM) {
        chosen = TRIPI_RECALL_TIER_MEDIUM;
    } else if (in->budget_mode_explicit && in->budget_mode == TRIPI_RECALL_BUDGET_COMPACT) {
        chosen = TRIPI_RECALL_TIER_COMPACT;
    } else {
        double min_util = (cfg.mode == TRIPI_RECALL_ARBITER_STRICT)
                        ? cfg.strict_utility_margin_ms : 0.0;
        double best_u = min_util;
        for (int t = TRIPI_RECALL_TIER_COMPACT; t <= TRIPI_RECALL_TIER_FULL; t++) {
            /* Prefer smaller tier on ties or negligible improvement (< 2.0 ms) */
            double tie_eps = (chosen == TRIPI_RECALL_TIER_SKIP) ? 0.0 : 2.0;
            if (out_dec->tier_utility[t] > best_u + tie_eps) {
                best_u = out_dec->tier_utility[t];
                chosen = (TriPiRecallBudgetTier)t;
            }
        }
        /* Explicit `use_recall=true` override guarantees injection if hits & headroom exist */
        if (explicit_pos && chosen == TRIPI_RECALL_TIER_SKIP) {
            chosen = TRIPI_RECALL_TIER_COMPACT;
            double best_any = out_dec->tier_utility[TRIPI_RECALL_TIER_COMPACT];
            for (int t = TRIPI_RECALL_TIER_MEDIUM; t <= TRIPI_RECALL_TIER_FULL; t++) {
                if (out_dec->tier_utility[t] > best_any + 2.0) {
                    best_any = out_dec->tier_utility[t];
                    chosen   = (TriPiRecallBudgetTier)t;
                }
            }
        }
    }

    if (chosen == TRIPI_RECALL_TIER_SKIP) {
        out_dec->reason             = TRIPI_RECALL_REASON_LOW_UTILITY;
        out_dec->chosen_tier        = TRIPI_RECALL_TIER_SKIP;
        out_dec->false_skip_tracked = true;
        if (arb) {
            pthread_mutex_lock(&arb->mu);
            record_decision_stats_locked(arb, out_dec);
            pthread_mutex_unlock(&arb->mu);
        }
        return 0;
    }

    /* Pack & verify exact final token count, char cap, headroom, and UTF-8 safety */
    double pt0 = tripi_mono_sec();
    int32_t act_toks = 0;
    int prc = pack_and_verify_tier(in, tier_toks[chosen], tier_chars[chosen], max_prompt_toks,
                                   out_merged, out_merged_len,
                                   out_dec->sources_csv, sizeof(out_dec->sources_csv),
                                   &act_toks);
    out_dec->pack_ms = (tripi_mono_sec() - pt0) * 1e3;

    if (prc != 0) {
        out_dec->reason             = TRIPI_RECALL_REASON_PACK_FAILED;
        out_dec->chosen_tier        = TRIPI_RECALL_TIER_SKIP;
        out_dec->injected           = false;
        out_dec->false_skip_tracked = true;
    } else {
        out_dec->injected               = true;
        out_dec->chosen_tier            = chosen;
        out_dec->tier_max_tokens        = tier_toks[chosen];
        out_dec->actual_injected_tokens = act_toks;
        if (explicit_pos && in->budget_mode_explicit && in->budget_mode == TRIPI_RECALL_BUDGET_FULL) {
            out_dec->reason = TRIPI_RECALL_REASON_EXPLICIT_OVERRIDE;
        } else if (chosen == TRIPI_RECALL_TIER_COMPACT) {
            out_dec->reason = TRIPI_RECALL_REASON_INJECT_COMPACT;
        } else if (chosen == TRIPI_RECALL_TIER_MEDIUM) {
            out_dec->reason = TRIPI_RECALL_REASON_INJECT_MEDIUM;
        } else {
            out_dec->reason = TRIPI_RECALL_REASON_INJECT_FULL;
        }
    }

    if (arb) {
        pthread_mutex_lock(&arb->mu);
        if (out_dec->injected) {
            observe_pack_locked(arb, in->model_id, act_toks, out_dec->pack_ms);
        }
        record_decision_stats_locked(arb, out_dec);
        pthread_mutex_unlock(&arb->mu);
    }
    return 0;
}

/* ============================================================================
 * False-Skip Tracking, H3 Metrics Mirroring & Bounded Prometheus Export
 * ============================================================================ */

void tripi_recall_arbiter_record_false_skip(TriPiRecallArbiter *arb,
                                            const TriPiRecallArbiterDecision *dec) {
    if (!arb || !dec || dec->injected) return;
    pthread_mutex_lock(&arb->mu);
    arb->stats.false_skips_total++;
    if (!dec->search_executed || dec->pre_skipped) {
        arb->stats.false_skips_pre_search_total++;
    } else {
        arb->stats.false_skips_post_search_total++;
    }
    pthread_mutex_unlock(&arb->mu);
}

void tripi_recall_arbiter_record_metrics(TriPiMetrics *metrics,
                                         const TriPiRecallArbiterDecision *dec) {
    if (!metrics || !dec) return;
    if (dec->search_executed) {
        if (isfinite(dec->measured_query_ms) && dec->measured_query_ms >= 0.0) {
            tripi_metrics_observe_recall_query_duration(metrics, dec->measured_query_ms * 1e-3);
        }
        /* Pass 0 tokens here when injected because inc_recall_auto_inject records injected_tokens
         * exactly once (avoiding double-counting recall_injected_tokens_total). */
        tripi_metrics_inc_recall_query(metrics, dec->injected, 0u);
    }
    if (dec->injected) {
        tripi_metrics_inc_recall_auto_inject(
            metrics,
            dec->actual_injected_tokens > 0 ? (uint64_t)dec->actual_injected_tokens : 0u);
    } else if (dec->reason != TRIPI_RECALL_REASON_EXPLICIT_DISABLED &&
               dec->reason != TRIPI_RECALL_REASON_NONE) {
        tripi_metrics_inc_recall_skipped(metrics, 1u);
    }
}

void tripi_recall_arbiter_snapshot(TriPiRecallArbiter *arb, TriPiRecallArbiterStats *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!arb) return;
    pthread_mutex_lock(&arb->mu);
    *out = arb->stats;
    pthread_mutex_unlock(&arb->mu);
}

typedef struct {
    char  *buf;
    size_t cap;
    size_t pos;
} ArbFmtBuf;

static void afb_printf(ArbFmtBuf *b, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    char *dst = (b->buf && b->pos < b->cap) ? (b->buf + b->pos) : NULL;
    size_t rem = (b->buf && b->pos < b->cap) ? (b->cap - b->pos) : 0u;
    int n = vsnprintf(dst, rem, fmt, ap);
    va_end(ap);
    if (n > 0) b->pos += (size_t)n;
}

size_t tripi_recall_arbiter_format_prometheus(const TriPiRecallArbiterStats *snap,
                                              char *out, size_t out_cap) {
    ArbFmtBuf fb = { out, out_cap, 0u };
    if (out && out_cap > 0u) out[0] = '\0';
    if (!snap) return 0u;

    afb_printf(&fb,
        "# HELP tripi_recall_arbiter_decisions_total Total recall arbiter decisions by bounded reason.\n"
        "# TYPE tripi_recall_arbiter_decisions_total counter\n");
    for (int r = 1; r < (int)TRIPI_RECALL_REASON_COUNT; r++) {
        afb_printf(&fb, "tripi_recall_arbiter_decisions_total{reason=\"%s\"} %llu\n",
                   tripi_recall_arbiter_reason_str((TriPiRecallArbiterReason)r),
                   (unsigned long long)snap->by_reason[r]);
    }

    afb_printf(&fb,
        "# HELP tripi_recall_arbiter_tier_total Total recall arbiter selections by budget tier.\n"
        "# TYPE tripi_recall_arbiter_tier_total counter\n");
    for (int t = 0; t < (int)TRIPI_RECALL_TIER_COUNT; t++) {
        afb_printf(&fb, "tripi_recall_arbiter_tier_total{tier=\"%s\"} %llu\n",
                   tripi_recall_budget_tier_name((TriPiRecallBudgetTier)t),
                   (unsigned long long)snap->by_tier[t]);
    }

    afb_printf(&fb,
        "# HELP tripi_recall_arbiter_false_skips_total Confirmed recall false skips by phase.\n"
        "# TYPE tripi_recall_arbiter_false_skips_total counter\n"
        "tripi_recall_arbiter_false_skips_total{phase=\"pre_search\"} %llu\n"
        "tripi_recall_arbiter_false_skips_total{phase=\"post_search\"} %llu\n",
        (unsigned long long)snap->false_skips_pre_search_total,
        (unsigned long long)snap->false_skips_post_search_total);

    afb_printf(&fb,
        "# HELP tripi_recall_arbiter_prefill_ewma_seconds Estimated prefill cost per token in seconds.\n"
        "# TYPE tripi_recall_arbiter_prefill_ewma_seconds gauge\n"
        "tripi_recall_arbiter_prefill_ewma_seconds %.9g\n",
        (isfinite(snap->last_prefill_ewma_ms_per_tok) && snap->last_prefill_ewma_ms_per_tok >= 0.0)
            ? (snap->last_prefill_ewma_ms_per_tok * 1e-3) : 0.0);

    if (out && out_cap > 0u) {
        size_t nul_pos = (fb.pos < out_cap) ? fb.pos : (out_cap - 1u);
        out[nul_pos] = '\0';
    }
    return fb.pos;
}
