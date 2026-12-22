/*
 * tripi_spec_study.c - Unified Speculation Economics Comparator, Confidence-Based
 *                      Tree Pruning, and Bounded Post-Commit Tenant-Scoped Recall
 *                      Utility Predictor (X6).
 *
 * Pure GNU C11, thread-safe (TSan clean), library-safe error returns (never terminates process).
 */
#define _GNU_SOURCE

#include "tripi_spec_study.h"

#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define TRIPI_RECALL_UTIL_DEFAULT_MAX_RAM (1024ULL * 1024ULL)

static void ss_set_err(char *err, size_t cap, const char *fmt, ...) {
    if (!err || cap == 0) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err, cap, fmt, ap);
    va_end(ap);
}

static void secure_zero(void *ptr, size_t n) {
    volatile uint8_t *p = (volatile uint8_t *)ptr;
    while (n--) *p++ = 0u;
}

static int cmp_double_asc(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

/* ============================================================================
 * 1. Unified Speculation Economics Comparator
 * ============================================================================ */

const char *tripi_spec_method_name(TriPiSpecMethod m) {
    switch (m) {
        case TRIPI_SPEC_METHOD_PLAIN:             return "plain";
        case TRIPI_SPEC_METHOD_PLD:               return "pld";
        case TRIPI_SPEC_METHOD_PLD_LITERAL_HINTS: return "pld_literal_hints";
        case TRIPI_SPEC_METHOD_MTP:               return "mtp";
        case TRIPI_SPEC_METHOD_DSPARK:            return "dspark";
        case TRIPI_SPEC_METHOD_DFLASH2:           return "dflash2";
        case TRIPI_SPEC_METHOD_EAGLE3:            return "eagle3";
        default:                                  return "unknown";
    }
}

bool tripi_spec_method_from_str(const char *s, TriPiSpecMethod *out) {
    if (!s || !out) return false;
    for (int i = 0; i < (int)TRIPI_SPEC_METHOD_COUNT; i++) {
        if (strcmp(s, tripi_spec_method_name((TriPiSpecMethod)i)) == 0) {
            *out = (TriPiSpecMethod)i;
            return true;
        }
    }
    if (strcmp(s, "eagle-3") == 0 || strcmp(s, "EAGLE3") == 0) {
        *out = TRIPI_SPEC_METHOD_EAGLE3;
        return true;
    }
    if (strcmp(s, "pld+hints") == 0 || strcmp(s, "literal_hints") == 0) {
        *out = TRIPI_SPEC_METHOD_PLD_LITERAL_HINTS;
        return true;
    }
    return false;
}

void tripi_spec_prefill_cost_from_profile(const TriPiSpecPrefillProfile *prof,
                                          double plain_prefill_ms,
                                          TriPiSpecPrefillCost *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!prof) {
        out->prefill_base_ms = (isfinite(plain_prefill_ms) && plain_prefill_ms > 0.0) ? plain_prefill_ms : 0.0;
        return;
    }
    double base = (isfinite(plain_prefill_ms) && plain_prefill_ms > 0.0)
                ? plain_prefill_ms
                : (prof->kv_only_prefix_ms + prof->full_depth_tail_ms + prof->target_head_ms);
    double measured_extra = prof->aux_capture_ms + prof->drafter_priming_ms + prof->sync_ms;
    double ttft_delta = (prof->ttft_ms > base && isfinite(prof->ttft_ms)) ? (prof->ttft_ms - base) : 0.0;
    double overhead = (ttft_delta > measured_extra) ? ttft_delta : measured_extra;
    if (!isfinite(overhead) || overhead < 0.0) overhead = 0.0;

    out->prefill_base_ms = (isfinite(base) && base >= 0.0) ? base : 0.0;
    out->priming_overhead_ms = overhead;
    out->aux_capture_ms = (isfinite(prof->aux_capture_ms) && prof->aux_capture_ms >= 0.0) ? prof->aux_capture_ms : 0.0;
    out->drafter_priming_ms = (isfinite(prof->drafter_priming_ms) && prof->drafter_priming_ms >= 0.0) ? prof->drafter_priming_ms : 0.0;
    out->uncached_prompt_tokens = prof->uncached_prompt_tokens;
    out->actual_aux_rows = prof->actual_aux_rows;
    out->drafter_state_reused = prof->drafter_state_reused;
}

void tripi_spec_prefill_cost_from_decision(const TriPiSpecPrefillDecision *dec,
                                           double plain_prefill_ms,
                                           TriPiSpecPrefillCost *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    out->prefill_base_ms = (isfinite(plain_prefill_ms) && plain_prefill_ms >= 0.0) ? plain_prefill_ms : 0.0;
    if (!dec) return;
    double oh = (dec->use_spec && isfinite(dec->estimated_overhead_ms) && dec->estimated_overhead_ms > 0.0)
              ? dec->estimated_overhead_ms : 0.0;
    out->priming_overhead_ms = oh;
    out->drafter_priming_ms = oh;
    out->uncached_prompt_tokens = dec->uncached_prompt_tokens;
    out->actual_aux_rows = dec->expected_aux_rows;
}

void tripi_spec_study_init(TriPiSpecStudy *study,
                           int32_t matched_prompt_tokens,
                           int32_t matched_output_tokens) {
    if (!study) return;
    memset(study, 0, sizeof(*study));
    study->matched_prompt_tokens = matched_prompt_tokens;
    study->matched_output_tokens = matched_output_tokens;
    for (int i = 0; i < (int)TRIPI_SPEC_METHOD_COUNT; i++) {
        study->methods[i].method = (TriPiSpecMethod)i;
    }
}

static bool valid_method(TriPiSpecMethod m) {
    return ((int)m >= 0 && (int)m < (int)TRIPI_SPEC_METHOD_COUNT);
}

int tripi_spec_study_set_prefill_cost(TriPiSpecStudy *study,
                                      TriPiSpecMethod method,
                                      const TriPiSpecPrefillCost *cost) {
    if (!study || !cost || !valid_method(method)) return -1;
    if (!isfinite(cost->prefill_base_ms) || cost->prefill_base_ms < 0.0 ||
        !isfinite(cost->priming_overhead_ms) || cost->priming_overhead_ms < 0.0) {
        return -1;
    }
    TriPiSpecMethodAccum *acc = &study->methods[method];
    acc->prefill = *cost;
    if (method == TRIPI_SPEC_METHOD_PLAIN) {
        acc->prefill.priming_overhead_ms = 0.0;
        acc->prefill.aux_capture_ms = 0.0;
        acc->prefill.drafter_priming_ms = 0.0;
    }
    return 0;
}

int tripi_spec_study_record_pass(TriPiSpecStudy *study,
                                 TriPiSpecMethod method,
                                 const TriPiSpecPassObs *obs) {
    if (!study || !obs || !valid_method(method)) return -1;
    if (obs->drafted_tokens < 0 || obs->accepted_tokens < 0 ||
        obs->accepted_tokens > obs->drafted_tokens ||
        obs->committed_tokens <= 0) {
        return -1;
    }
    if (obs->draft_ms < 0.0 || obs->verify_ms < 0.0 || obs->rollback_ms < 0.0 ||
        !isfinite(obs->draft_ms) || !isfinite(obs->verify_ms) || !isfinite(obs->rollback_ms)) {
        return -1;
    }
    double pass_ms = obs->total_pass_ms;
    if (pass_ms <= 0.0) {
        pass_ms = obs->draft_ms + obs->verify_ms + obs->rollback_ms;
    }
    if (!isfinite(pass_ms) || pass_ms <= 0.0) return -1;

    TriPiSpecMethodAccum *acc = &study->methods[method];
    acc->observed = true;
    acc->passes++;
    acc->drafted_tokens += (uint64_t)obs->drafted_tokens;
    acc->accepted_tokens += (uint64_t)obs->accepted_tokens;
    acc->rejected_tokens += (uint64_t)(obs->drafted_tokens - obs->accepted_tokens);
    acc->committed_tokens += (uint64_t)obs->committed_tokens;
    acc->draft_ms += obs->draft_ms;
    acc->verify_ms += obs->verify_ms;
    acc->rollback_ms += obs->rollback_ms;
    acc->total_decode_ms += pass_ms;

    acc->pass_ms_ring[acc->pass_ms_cursor] = pass_ms;
    acc->pass_ms_cursor = (acc->pass_ms_cursor + 1u) % TRIPI_SPEC_STUDY_LAT_RING;
    if (acc->pass_ms_count < TRIPI_SPEC_STUDY_LAT_RING) acc->pass_ms_count++;
    return 0;
}

int tripi_spec_study_record_literal_hint(TriPiSpecStudy *study,
                                         TriPiSpecMethod method,
                                         bool hit) {
    if (!study || !valid_method(method)) return -1;
    TriPiSpecMethodAccum *acc = &study->methods[method];
    acc->literal_hint_queries++;
    if (hit) acc->literal_hint_hits++;
    return 0;
}

int tripi_spec_study_set_peak_memory(TriPiSpecStudy *study,
                                     TriPiSpecMethod method,
                                     uint64_t peak_bytes) {
    if (!study || !valid_method(method)) return -1;
    if (peak_bytes > study->methods[method].peak_memory_bytes) {
        study->methods[method].peak_memory_bytes = peak_bytes;
    }
    return 0;
}

static double compute_p95(const double *ring, uint32_t count) {
    if (!ring || count == 0) return 0.0;
    double tmp[TRIPI_SPEC_STUDY_LAT_RING];
    if (count > TRIPI_SPEC_STUDY_LAT_RING) count = TRIPI_SPEC_STUDY_LAT_RING;
    memcpy(tmp, ring, (size_t)count * sizeof(double));
    qsort(tmp, count, sizeof(double), cmp_double_asc);
    uint32_t idx = (uint32_t)ceil(0.95 * (double)count);
    if (idx > 0) idx--;
    if (idx >= count) idx = count - 1u;
    return tmp[idx];
}

int tripi_spec_study_compare(const TriPiSpecStudy *study,
                             TriPiSpecComparison *out) {
    if (!study || !out) return -1;
    memset(out, 0, sizeof(*out));
    out->best_decode_method = TRIPI_SPEC_METHOD_PLAIN;
    out->best_e2e_method = TRIPI_SPEC_METHOD_PLAIN;
    out->best_decode_ms_per_tok = INFINITY;
    out->best_e2e_total_ms = INFINITY;

    /* Pass 1: summarize raw metrics per observed method */
    for (int i = 0; i < (int)TRIPI_SPEC_METHOD_COUNT; i++) {
        const TriPiSpecMethodAccum *acc = &study->methods[i];
        TriPiSpecMethodReport *rep = &out->reports[i];
        rep->method = (TriPiSpecMethod)i;
        rep->observed = acc->observed && acc->committed_tokens > 0 && acc->total_decode_ms > 0.0;
        rep->passes = acc->passes;
        rep->drafted_tokens = acc->drafted_tokens;
        rep->accepted_tokens = acc->accepted_tokens;
        rep->rejected_tokens = acc->rejected_tokens;
        rep->committed_tokens = acc->committed_tokens;
        rep->peak_memory_bytes = acc->peak_memory_bytes;
        rep->breakeven_tokens = INFINITY;

        if (!rep->observed) continue;

        rep->acceptance_rate = (acc->drafted_tokens > 0)
            ? ((double)acc->accepted_tokens / (double)acc->drafted_tokens)
            : 0.0;
        rep->rejected_work_ratio = (acc->drafted_tokens > 0)
            ? ((double)acc->rejected_tokens / (double)acc->drafted_tokens)
            : 0.0;
        rep->committed_per_pass = (acc->passes > 0)
            ? ((double)acc->committed_tokens / (double)acc->passes)
            : 1.0;
        rep->committed_ms_per_tok = acc->total_decode_ms / (double)acc->committed_tokens;
        rep->decode_tps = (rep->committed_ms_per_tok > 0.0) ? (1000.0 / rep->committed_ms_per_tok) : 0.0;
        rep->priming_overhead_ms = acc->prefill.priming_overhead_ms;
        rep->prefill_total_ms = acc->prefill.prefill_base_ms + acc->prefill.priming_overhead_ms;
        rep->total_request_ms = rep->prefill_total_ms + acc->total_decode_ms;
        rep->e2e_ms_per_tok = rep->total_request_ms / (double)acc->committed_tokens;
        rep->p95_pass_ms = compute_p95(acc->pass_ms_ring, acc->pass_ms_count);
        rep->literal_hint_hit_rate = (acc->literal_hint_queries > 0)
            ? ((double)acc->literal_hint_hits / (double)acc->literal_hint_queries)
            : 0.0;

        if (rep->committed_ms_per_tok < out->best_decode_ms_per_tok) {
            out->best_decode_ms_per_tok = rep->committed_ms_per_tok;
            out->best_decode_method = rep->method;
        }
        if (rep->total_request_ms < out->best_e2e_total_ms) {
            out->best_e2e_total_ms = rep->total_request_ms;
            out->best_e2e_method = rep->method;
        }
    }

    /* Pass 2: compute speedups and T1 break-even relative to PLAIN */
    const TriPiSpecMethodReport *plain = &out->reports[TRIPI_SPEC_METHOD_PLAIN];
    out->has_plain_baseline = plain->observed;
    if (plain->observed) {
        for (int i = 0; i < (int)TRIPI_SPEC_METHOD_COUNT; i++) {
            TriPiSpecMethodReport *rep = &out->reports[i];
            if (!rep->observed) continue;
            rep->speedup_decode_vs_plain = (rep->committed_ms_per_tok > 0.0)
                ? (plain->committed_ms_per_tok / rep->committed_ms_per_tok)
                : 0.0;
            rep->speedup_e2e_vs_plain = (rep->total_request_ms > 0.0)
                ? (plain->total_request_ms / rep->total_request_ms)
                : 0.0;
            rep->beats_plain_e2e = (rep->total_request_ms < plain->total_request_ms);
            if (i == (int)TRIPI_SPEC_METHOD_PLAIN) {
                rep->breakeven_tokens = 1.0;
            } else {
                rep->breakeven_tokens = tripi_spec_prefill_breakeven_tokens(
                    rep->priming_overhead_ms,
                    plain->committed_ms_per_tok,
                    rep->committed_ms_per_tok);
            }
        }
    }

    const TriPiSpecMethodReport *pld = &out->reports[TRIPI_SPEC_METHOD_PLD];
    const TriPiSpecMethodReport *pldh = &out->reports[TRIPI_SPEC_METHOD_PLD_LITERAL_HINTS];
    if (pld->observed && pldh->observed && pldh->total_request_ms > 0.0) {
        out->pld_hints_vs_pld_speedup = pld->total_request_ms / pldh->total_request_ms;
    }
    return 0;
}

size_t tripi_spec_study_format_json(const TriPiSpecComparison *cmp,
                                    char *buf, size_t cap) {
    if (!cmp || !buf || cap == 0) return 0;
    size_t pos = 0;
    int n = snprintf(buf + pos, cap - pos,
                     "{\"has_plain\":%s,\"best_decode\":\"%s\",\"best_e2e\":\"%s\","
                     "\"pld_hints_vs_pld_speedup\":%.4f,\"methods\":[",
                     cmp->has_plain_baseline ? "true" : "false",
                     tripi_spec_method_name(cmp->best_decode_method),
                     tripi_spec_method_name(cmp->best_e2e_method),
                     cmp->pld_hints_vs_pld_speedup);
    if (n < 0 || (size_t)n >= cap - pos) { buf[cap - 1] = '\0'; return cap - 1; }
    pos += (size_t)n;

    bool first = true;
    for (int i = 0; i < (int)TRIPI_SPEC_METHOD_COUNT; i++) {
        const TriPiSpecMethodReport *r = &cmp->reports[i];
        if (!r->observed) continue;
        double be = isfinite(r->breakeven_tokens) ? r->breakeven_tokens : -1.0;
        n = snprintf(buf + pos, cap - pos,
                     "%s{\"method\":\"%s\",\"decode_ms_tok\":%.4f,\"decode_tps\":%.3f,"
                     "\"priming_ms\":%.3f,\"total_ms\":%.3f,\"rej_ratio\":%.4f,"
                     "\"acc_rate\":%.4f,\"p95_pass_ms\":%.3f,\"breakeven_tok\":%.2f,"
                     "\"speedup_e2e\":%.4f}",
                     first ? "" : ",",
                     tripi_spec_method_name(r->method),
                     r->committed_ms_per_tok, r->decode_tps,
                     r->priming_overhead_ms, r->total_request_ms,
                     r->rejected_work_ratio, r->acceptance_rate,
                     r->p95_pass_ms, be, r->speedup_e2e_vs_plain);
        first = false;
        if (n < 0 || (size_t)n >= cap - pos) { buf[cap - 1] = '\0'; return cap - 1; }
        pos += (size_t)n;
    }

    n = snprintf(buf + pos, cap - pos, "]}");
    if (n > 0 && (size_t)n < cap - pos) pos += (size_t)n;
    else buf[cap - 1] = '\0';
    return pos;
}

/* ============================================================================
 * 2. Adaptive Confidence-Based Speculative Tree Pruning
 * ============================================================================ */

void tripi_spec_tree_prune_cfg_default(TriPiSpecTreePruneCfg *cfg) {
    if (!cfg) return;
    cfg->min_token_conf = 0.25f;
    cfg->min_cum_conf = 0.12f;
    cfg->depth_decay = 1.0f;
    cfg->max_verify_nodes = 0;
    cfg->always_keep_root = true;
}

int tripi_spec_prune_tree_by_conf(TriPiSpecTreeNode *nodes,
                                  int32_t n_nodes,
                                  const TriPiSpecTreePruneCfg *cfg,
                                  TriPiSpecTreePruneStats *out_stats) {
    if (out_stats) memset(out_stats, 0, sizeof(*out_stats));
    if (!nodes || n_nodes <= 0 || !cfg) return -1;
    if (!isfinite(cfg->min_token_conf) || cfg->min_token_conf < 0.0f || cfg->min_token_conf > 1.0f ||
        !isfinite(cfg->min_cum_conf)   || cfg->min_cum_conf < 0.0f   || cfg->min_cum_conf > 1.0f ||
        !isfinite(cfg->depth_decay)    || cfg->depth_decay <= 0.0f   || cfg->depth_decay > 1.0f ||
        cfg->max_verify_nodes < 0) {
        return -1;
    }

    double exp_acc_before = 0.0;
    int32_t best_root = -1;
    float best_root_conf = -1.0f;
    int32_t kept = 0;

    for (int32_t i = 0; i < n_nodes; i++) {
        int32_t p = nodes[i].parent_idx;
        if (p < -1 || p >= i) return -1; /* must be topological DAG/tree */
        float c = nodes[i].token_conf;
        if (!isfinite(c) || c < 0.0f || c > 1.0f) return -1;

        if (p == -1) {
            nodes[i].depth = 0;
            nodes[i].cum_conf = c;
            if (c > best_root_conf) {
                best_root_conf = c;
                best_root = i;
            }
        } else {
            nodes[i].depth = nodes[p].depth + 1;
            nodes[i].cum_conf = nodes[p].cum_conf * c * cfg->depth_decay;
        }
        exp_acc_before += (double)nodes[i].cum_conf;

        bool parent_ok = (p == -1) ? true : nodes[p].keep;
        bool pass = parent_ok && (c >= cfg->min_token_conf) && (nodes[i].cum_conf >= cfg->min_cum_conf);
        nodes[i].keep = pass;
        if (pass) kept++;
    }

    if (kept == 0 && cfg->always_keep_root && best_root >= 0) {
        nodes[best_root].keep = true;
        kept = 1;
    }

    /* Enforce hard verification budget cap while preserving parent-closed subtree */
    if (cfg->max_verify_nodes > 0 && kept > cfg->max_verify_nodes) {
        bool *eligible = (bool *)calloc((size_t)n_nodes, sizeof(bool));
        if (!eligible) return -1;
        for (int32_t i = 0; i < n_nodes; i++) {
            eligible[i] = nodes[i].keep;
            nodes[i].keep = false;
        }
        int32_t selected = 0;
        while (selected < cfg->max_verify_nodes) {
            int32_t pick = -1;
            float pick_score = -1.0f;
            for (int32_t i = 0; i < n_nodes; i++) {
                if (!eligible[i] || nodes[i].keep) continue;
                int32_t p = nodes[i].parent_idx;
                if (p != -1 && !nodes[p].keep) continue;
                if (nodes[i].cum_conf > pick_score) {
                    pick_score = nodes[i].cum_conf;
                    pick = i;
                }
            }
            if (pick < 0) break;
            nodes[pick].keep = true;
            selected++;
        }
        free(eligible);
        kept = selected;
    }

    double exp_acc_after = 0.0;
    for (int32_t i = 0; i < n_nodes; i++) {
        if (nodes[i].keep) exp_acc_after += (double)nodes[i].cum_conf;
    }

    if (out_stats) {
        double rej_before = (double)n_nodes - exp_acc_before;
        double rej_after = (double)kept - exp_acc_after;
        if (rej_before < 0.0) rej_before = 0.0;
        if (rej_after < 0.0) rej_after = 0.0;
        out_stats->input_nodes = n_nodes;
        out_stats->kept_nodes = kept;
        out_stats->pruned_nodes = n_nodes - kept;
        out_stats->expected_accepted_before = exp_acc_before;
        out_stats->expected_accepted_after = exp_acc_after;
        out_stats->expected_rejected_before = rej_before;
        out_stats->expected_rejected_after = rej_after;
        out_stats->rejection_reduction_frac = (rej_before > 1e-12)
            ? ((rej_before - rej_after) / rej_before)
            : 0.0;
    }
    return 0;
}

int32_t tripi_spec_recommend_verify_geom(int32_t kept_nodes,
                                         const int32_t *supported_geoms,
                                         int32_t n_geoms) {
    if (!supported_geoms || n_geoms <= 0) return (kept_nodes > 0) ? kept_nodes : 1;
    int32_t best = -1;
    int32_t largest = supported_geoms[0];
    for (int32_t i = 0; i < n_geoms; i++) {
        int32_t g = supported_geoms[i];
        if (g > largest) largest = g;
        if (g >= kept_nodes && (best < 0 || g < best)) best = g;
    }
    return (best > 0) ? best : largest;
}

/* ============================================================================
 * 3. Bounded Post-Commit Tenant-Scoped Recall Utility Predictor
 * ============================================================================ */

typedef struct {
    bool     active;
    char     tenant_id[TRIPI_RECALL_UTIL_TENANT_CAP];
    float    w[TRIPI_RECALL_UTIL_DIM];
    float    bias;
    uint32_t n_updates;
    uint64_t last_used_seq;
} RecallTenantSlot;

struct TriPiRecallUtilityModel {
    pthread_mutex_t          mu;
    TriPiRecallUtilityConfig cfg;
    RecallTenantSlot        *slots;
    uint32_t                 max_tenants;
    uint32_t                 active_tenants;
    uint64_t                 memory_bytes;
    uint64_t                 lru_clock;
    uint64_t                 total_post_commit_updates;
    uint64_t                 rejected_non_commit_updates;
    uint64_t                 tenant_erasures;
    uint64_t                 lru_evictions;
};

void tripi_recall_utility_config_default(TriPiRecallUtilityConfig *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->max_tenants = 64u;
    cfg->max_memory_bytes = TRIPI_RECALL_UTIL_DEFAULT_MAX_RAM;
    cfg->lr = 0.25f;
    cfg->l2_reg = 1e-3f;
    cfg->weight_clip = 8.0f;
    cfg->decision_threshold = 0.5f;
    cfg->min_updates_before_active = 1u;
}

uint64_t tripi_recall_utility_estimate_bytes(uint32_t max_tenants) {
    if (max_tenants == 0u || max_tenants > TRIPI_RECALL_UTIL_MAX_TENANTS) return 0u;
    return (uint64_t)sizeof(TriPiRecallUtilityModel) +
           (uint64_t)max_tenants * (uint64_t)sizeof(RecallTenantSlot);
}

TriPiRecallUtilityModel *tripi_recall_utility_create(const TriPiRecallUtilityConfig *cfg,
                                                     char *err, size_t err_cap) {
    TriPiRecallUtilityConfig eff;
    if (cfg) eff = *cfg;
    else tripi_recall_utility_config_default(&eff);

    if (eff.max_tenants == 0u || eff.max_tenants > TRIPI_RECALL_UTIL_MAX_TENANTS) {
        ss_set_err(err, err_cap, "tripi_recall_utility: max_tenants %u out of range [1,%u]",
                   eff.max_tenants, TRIPI_RECALL_UTIL_MAX_TENANTS);
        return NULL;
    }
    if (!isfinite(eff.lr) || eff.lr <= 0.0f ||
        !isfinite(eff.l2_reg) || eff.l2_reg < 0.0f ||
        !isfinite(eff.weight_clip) || eff.weight_clip <= 0.0f ||
        !isfinite(eff.decision_threshold) || eff.decision_threshold <= 0.0f || eff.decision_threshold >= 1.0f) {
        ss_set_err(err, err_cap, "tripi_recall_utility: invalid hyperparameters");
        return NULL;
    }

    uint64_t req_bytes = tripi_recall_utility_estimate_bytes(eff.max_tenants);
    uint64_t ceiling = (eff.max_memory_bytes > 0u) ? eff.max_memory_bytes : TRIPI_RECALL_UTIL_DEFAULT_MAX_RAM;
    if (req_bytes == 0u || req_bytes > ceiling) {
        ss_set_err(err, err_cap,
                   "tripi_recall_utility: memory budget exceeded (required=%llu B > limit=%llu B)",
                   (unsigned long long)req_bytes, (unsigned long long)ceiling);
        return NULL;
    }

    TriPiRecallUtilityModel *m = (TriPiRecallUtilityModel *)calloc(1, sizeof(*m));
    if (!m) {
        ss_set_err(err, err_cap, "tripi_recall_utility: OOM");
        return NULL;
    }
    m->slots = (RecallTenantSlot *)calloc(eff.max_tenants, sizeof(RecallTenantSlot));
    if (!m->slots) {
        free(m);
        ss_set_err(err, err_cap, "tripi_recall_utility: OOM allocating tenant slots");
        return NULL;
    }
    if (pthread_mutex_init(&m->mu, NULL) != 0) {
        free(m->slots);
        free(m);
        ss_set_err(err, err_cap, "tripi_recall_utility: mutex init failed");
        return NULL;
    }
    m->cfg = eff;
    m->max_tenants = eff.max_tenants;
    m->memory_bytes = req_bytes;
    return m;
}

void tripi_recall_utility_destroy(TriPiRecallUtilityModel *m) {
    if (!m) return;
    if (m->slots) {
        secure_zero(m->slots, (size_t)m->max_tenants * sizeof(RecallTenantSlot));
        free(m->slots);
    }
    pthread_mutex_destroy(&m->mu);
    secure_zero(m, sizeof(*m));
    free(m);
}

static bool valid_tenant_id(const char *tid) {
    if (!tid || !tid[0]) return false;
    size_t n = strnlen(tid, TRIPI_RECALL_UTIL_TENANT_CAP);
    return (n > 0u && n < TRIPI_RECALL_UTIL_TENANT_CAP);
}

static bool valid_features(const TriPiRecallUtilityFeatures *feat) {
    if (!feat) return false;
    for (int i = 0; i < TRIPI_RECALL_UTIL_DIM; i++) {
        if (!isfinite(feat->x[i])) return false;
    }
    return true;
}

static int find_tenant_locked(const TriPiRecallUtilityModel *m, const char *tid) {
    for (uint32_t i = 0; i < m->max_tenants; i++) {
        if (m->slots[i].active && strcmp(m->slots[i].tenant_id, tid) == 0) {
            return (int)i;
        }
    }
    return -1;
}

static int find_or_alloc_tenant_locked(TriPiRecallUtilityModel *m, const char *tid) {
    int idx = find_tenant_locked(m, tid);
    if (idx >= 0) return idx;

    /* First look for an empty slot */
    for (uint32_t i = 0; i < m->max_tenants; i++) {
        if (!m->slots[i].active) {
            RecallTenantSlot *s = &m->slots[i];
            secure_zero(s, sizeof(*s));
            s->active = true;
            snprintf(s->tenant_id, sizeof(s->tenant_id), "%s", tid);
            s->last_used_seq = ++m->lru_clock;
            m->active_tenants++;
            return (int)i;
        }
    }

    /* Bounded table full: evict LRU tenant and scrub its state before reuse */
    uint32_t victim = 0u;
    uint64_t oldest = UINT64_MAX;
    for (uint32_t i = 0; i < m->max_tenants; i++) {
        if (m->slots[i].last_used_seq < oldest) {
            oldest = m->slots[i].last_used_seq;
            victim = i;
        }
    }
    RecallTenantSlot *s = &m->slots[victim];
    secure_zero(s, sizeof(*s));
    s->active = true;
    snprintf(s->tenant_id, sizeof(s->tenant_id), "%s", tid);
    s->last_used_seq = ++m->lru_clock;
    m->lru_evictions++;
    return (int)victim;
}

static double sigmoid_safe(double z) {
    if (z >= 0.0) {
        double ez = exp(-z);
        return 1.0 / (1.0 + ez);
    }
    double ez = exp(z);
    return ez / (1.0 + ez);
}

static float clamp_f(float v, float lim) {
    if (v > lim) return lim;
    if (v < -lim) return -lim;
    return v;
}

int tripi_recall_utility_predict(TriPiRecallUtilityModel *m,
                                 const char *tenant_id,
                                 const TriPiRecallUtilityFeatures *feat,
                                 TriPiRecallUtilityPrediction *out) {
    if (!m || !out || !valid_tenant_id(tenant_id) || !valid_features(feat)) return -1;
    memset(out, 0, sizeof(*out));

    pthread_mutex_lock(&m->mu);
    int idx = find_tenant_locked(m, tenant_id);
    if (idx < 0 || m->slots[idx].n_updates < m->cfg.min_updates_before_active) {
        uint32_t upd = (idx >= 0) ? m->slots[idx].n_updates : 0u;
        float thresh = m->cfg.decision_threshold;
        pthread_mutex_unlock(&m->mu);
        out->logit = 0.0f;
        out->probability = 0.5f;
        out->recommend_recall = (0.5f >= thresh);
        out->used_learned_weights = false;
        out->tenant_updates = upd;
        return 0;
    }

    RecallTenantSlot *s = &m->slots[idx];
    s->last_used_seq = ++m->lru_clock;
    double z = (double)s->bias;
    for (int i = 0; i < TRIPI_RECALL_UTIL_DIM; i++) {
        z += (double)s->w[i] * (double)feat->x[i];
    }
    double p = sigmoid_safe(z);
    float thresh = m->cfg.decision_threshold;
    uint32_t upd = s->n_updates;
    pthread_mutex_unlock(&m->mu);

    out->logit = (float)z;
    out->probability = (float)p;
    out->recommend_recall = (out->probability >= thresh);
    out->used_learned_weights = true;
    out->tenant_updates = upd;
    return 0;
}

int tripi_recall_utility_update(TriPiRecallUtilityModel *m,
                                const char *tenant_id,
                                TriPiRecallCommitPhase phase,
                                const TriPiRecallUtilityFeatures *feat,
                                float utility_target) {
    if (!m || !valid_tenant_id(tenant_id) || !valid_features(feat) ||
        !isfinite(utility_target) || utility_target < 0.0f || utility_target > 1.0f) {
        return -1;
    }

    pthread_mutex_lock(&m->mu);
    /* STRICT SAFETY INVARIANT: never mutate weights outside post-commit! */
    if (phase != TRIPI_RECALL_PHASE_POST_COMMIT) {
        m->rejected_non_commit_updates++;
        pthread_mutex_unlock(&m->mu);
        return -1;
    }

    int idx = find_or_alloc_tenant_locked(m, tenant_id);
    RecallTenantSlot *s = &m->slots[idx];
    s->last_used_seq = ++m->lru_clock;

    double z = (double)s->bias;
    for (int i = 0; i < TRIPI_RECALL_UTIL_DIM; i++) {
        z += (double)s->w[i] * (double)feat->x[i];
    }
    double p = sigmoid_safe(z);
    double err = p - (double)utility_target; /* d/dz BCE(sigmoid(z), target) */
    double lr = (double)m->cfg.lr;
    double l2 = (double)m->cfg.l2_reg;
    float clip = m->cfg.weight_clip;

    for (int i = 0; i < TRIPI_RECALL_UTIL_DIM; i++) {
        double grad = err * (double)feat->x[i] + l2 * (double)s->w[i];
        double next_w = (double)s->w[i] - lr * grad;
        s->w[i] = clamp_f((float)next_w, clip);
    }
    s->bias = clamp_f((float)((double)s->bias - lr * err), clip);
    s->n_updates++;
    m->total_post_commit_updates++;

    pthread_mutex_unlock(&m->mu);
    return 0;
}

int tripi_recall_utility_erase_tenant(TriPiRecallUtilityModel *m,
                                      const char *tenant_id) {
    if (!m || !valid_tenant_id(tenant_id)) return -1;

    pthread_mutex_lock(&m->mu);
    int idx = find_tenant_locked(m, tenant_id);
    if (idx < 0) {
        pthread_mutex_unlock(&m->mu);
        return 0;
    }
    secure_zero(&m->slots[idx], sizeof(RecallTenantSlot));
    if (m->active_tenants > 0u) m->active_tenants--;
    m->tenant_erasures++;
    pthread_mutex_unlock(&m->mu);
    return 1;
}

int tripi_recall_utility_stats(TriPiRecallUtilityModel *m,
                               TriPiRecallUtilityStats *out) {
    if (!m || !out) return -1;
    pthread_mutex_lock(&m->mu);
    out->active_tenants = m->active_tenants;
    out->max_tenants = m->max_tenants;
    out->memory_bytes = m->memory_bytes;
    out->total_post_commit_updates = m->total_post_commit_updates;
    out->rejected_non_commit_updates = m->rejected_non_commit_updates;
    out->tenant_erasures = m->tenant_erasures;
    out->lru_evictions = m->lru_evictions;
    pthread_mutex_unlock(&m->mu);
    return 0;
}
