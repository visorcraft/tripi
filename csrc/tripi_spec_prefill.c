/*
 * tripi_spec_prefill.c - Speculative Prefill Cost Attribution, Break-Even Policy,
 *                        Priming Modes, Tail-Aux Clamping, and Drafter-State Reuse Validation (T1).
 */
#define _GNU_SOURCE

#include "tripi_spec_prefill.h"

#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/resource.h>
#include <time.h>

static void spf_copy_str(char *dst, size_t cap, const char *src) {
    if (!dst || cap == 0) return;
    if (!src) {
        dst[0] = '\0';
        return;
    }
    snprintf(dst, cap, "%s", src);
}

static bool spf_str_nonempty(const char *s) {
    return (s != NULL && s[0] != '\0');
}

static double *spf_phase_slot(TriPiSpecPrefillProfile *prof, TriPiSpecPrefillPhase ph) {
    if (!prof) return NULL;
    switch (ph) {
        case TRIPI_SPF_PHASE_PREFIX_RESTORE:  return &prof->prefix_restore_ms;
        case TRIPI_SPF_PHASE_KV_ONLY_PREFIX:  return &prof->kv_only_prefix_ms;
        case TRIPI_SPF_PHASE_FULL_DEPTH_TAIL: return &prof->full_depth_tail_ms;
        case TRIPI_SPF_PHASE_AUX_CAPTURE:     return &prof->aux_capture_ms;
        case TRIPI_SPF_PHASE_TARGET_HEAD:     return &prof->target_head_ms;
        case TRIPI_SPF_PHASE_DRAFTER_PRIMING: return &prof->drafter_priming_ms;
        case TRIPI_SPF_PHASE_SYNC:            return &prof->sync_ms;
        case TRIPI_SPF_PHASE_VERIFICATION:    return &prof->verification_ms;
        case TRIPI_SPF_PHASE_ROLLBACK:        return &prof->rollback_ms;
        case TRIPI_SPF_PHASE_NONE:
        case TRIPI_SPF_PHASE_COUNT:
        default:
            return NULL;
    }
}

double tripi_spec_prefill_now_ms(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0.0;
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

uint64_t tripi_spec_prefill_sample_peak_rss_bytes(void) {
    FILE *fp = fopen("/proc/self/status", "r");
    if (fp) {
        char line[256];
        uint64_t hwm_kib = 0, rss_kib = 0;
        while (fgets(line, sizeof(line), fp) != NULL) {
            unsigned long long val = 0;
            if (strncmp(line, "VmHWM:", 6) == 0 && sscanf(line + 6, "%llu", &val) == 1) {
                hwm_kib = (uint64_t)val;
            } else if (strncmp(line, "VmRSS:", 6) == 0 && sscanf(line + 6, "%llu", &val) == 1) {
                rss_kib = (uint64_t)val;
            }
        }
        fclose(fp);
        uint64_t best_kib = (hwm_kib > 0) ? hwm_kib : rss_kib;
        if (best_kib > 0) return best_kib * 1024ULL;
    }
    struct rusage ru;
    memset(&ru, 0, sizeof(ru));
    if (getrusage(RUSAGE_SELF, &ru) == 0 && ru.ru_maxrss > 0) {
        /* Linux reports ru_maxrss in KiB. */
        return (uint64_t)ru.ru_maxrss * 1024ULL;
    }
    return 0ULL;
}

const char *tripi_spec_prefill_policy_mode_name(TriPiSpecPrefillPolicyMode mode) {
    switch (mode) {
        case TRIPI_SPEC_PREFILL_POLICY_OFF:      return "off";
        case TRIPI_SPEC_PREFILL_POLICY_AUTO:     return "auto";
        case TRIPI_SPEC_PREFILL_POLICY_ADAPTIVE: return "adaptive";
    }
    return "off";
}

bool tripi_spec_prefill_policy_mode_from_str(const char *s, TriPiSpecPrefillPolicyMode *out) {
    if (!s || !s[0] || !out) return false;
    if (strcasecmp(s, "off") == 0 || strcmp(s, "0") == 0 || strcasecmp(s, "false") == 0) {
        *out = TRIPI_SPEC_PREFILL_POLICY_OFF;
        return true;
    }
    if (strcasecmp(s, "auto") == 0 || strcmp(s, "1") == 0) {
        *out = TRIPI_SPEC_PREFILL_POLICY_AUTO;
        return true;
    }
    if (strcasecmp(s, "adaptive") == 0 || strcmp(s, "2") == 0) {
        *out = TRIPI_SPEC_PREFILL_POLICY_ADAPTIVE;
        return true;
    }
    return false;
}

TriPiSpecPrefillPolicyMode tripi_spec_prefill_policy_mode_from_env(void) {
    const char *v = getenv("TRIPI_SPEC_PREFILL_POLICY");
    TriPiSpecPrefillPolicyMode mode = TRIPI_SPEC_PREFILL_POLICY_OFF;
    if (v && v[0] && tripi_spec_prefill_policy_mode_from_str(v, &mode)) {
        return mode;
    }
    return TRIPI_SPEC_PREFILL_POLICY_OFF;
}

const char *tripi_spec_priming_mode_name(TriPiSpecPrimingMode mode) {
    switch (mode) {
        case TRIPI_PRIMING_EAGER:             return "eager";
        case TRIPI_PRIMING_REDUCED_TAIL:      return "reduced_tail";
        case TRIPI_PRIMING_DEFERRED_AFTER_T1: return "deferred_after_t1";
    }
    return "eager";
}

bool tripi_spec_priming_mode_from_str(const char *s, TriPiSpecPrimingMode *out) {
    if (!s || !s[0] || !out) return false;
    if (strcasecmp(s, "eager") == 0) {
        *out = TRIPI_PRIMING_EAGER;
        return true;
    }
    if (strcasecmp(s, "reduced_tail") == 0 || strcasecmp(s, "reduced-tail") == 0) {
        *out = TRIPI_PRIMING_REDUCED_TAIL;
        return true;
    }
    if (strcasecmp(s, "deferred_after_t1") == 0 || strcasecmp(s, "deferred-after-t1") == 0) {
        *out = TRIPI_PRIMING_DEFERRED_AFTER_T1;
        return true;
    }
    return false;
}

TriPiSpecPrimingMode tripi_spec_priming_mode_from_env(void) {
    const char *v = getenv("TRIPI_SPEC_PRIMING_MODE");
    TriPiSpecPrimingMode mode = TRIPI_PRIMING_EAGER;
    if (v && v[0] && tripi_spec_priming_mode_from_str(v, &mode)) {
        return mode;
    }
    return TRIPI_PRIMING_EAGER;
}

const char *tripi_spec_prefill_reason_name(TriPiSpecPrefillReason reason) {
    switch (reason) {
        case TRIPI_SPF_REASON_POLICY_OFF_LEGACY:    return "policy_off_legacy";
        case TRIPI_SPF_REASON_INELIGIBLE:           return "ineligible";
        case TRIPI_SPF_REASON_DISABLED_ALL:         return "disabled_all";
        case TRIPI_SPF_REASON_TRIVIAL_OUTPUT_CAP:   return "trivial_output_cap";
        case TRIPI_SPF_REASON_EXPLICIT_DRAFTER_OFF: return "explicit_drafter_off";
        case TRIPI_SPF_REASON_EXPLICIT_DRAFTER_ON:  return "explicit_drafter_on";
        case TRIPI_SPF_REASON_EXPLICIT_PREFILL_OFF: return "explicit_prefill_off";
        case TRIPI_SPF_REASON_EXPLICIT_PREFILL_ON:  return "explicit_prefill_on";
        case TRIPI_SPF_REASON_SPEC_GATE_DISABLED:   return "spec_gate_disabled";
        case TRIPI_SPF_REASON_NO_DECODE_SAVINGS:    return "no_decode_savings";
        case TRIPI_SPF_REASON_CAP_BELOW_BREAKEVEN:  return "cap_below_breakeven";
        case TRIPI_SPF_REASON_ADAPTIVE_SHORT_EST:   return "adaptive_short_estimate";
        case TRIPI_SPF_REASON_AMORTIZED_SPEC:       return "amortized_spec";
    }
    return "unknown";
}

const char *tripi_drafter_reuse_result_name(TriPiDrafterReuseResult res) {
    switch (res) {
        case TRIPI_DRAFTER_REUSE_OK:                     return "ok";
        case TRIPI_DRAFTER_REUSE_ERR_NULL:               return "null_argument";
        case TRIPI_DRAFTER_REUSE_ERR_NO_DRAFTER_STATE:   return "no_drafter_state";
        case TRIPI_DRAFTER_REUSE_ERR_UNVERIFIED_STATE:   return "unverified_state";
        case TRIPI_DRAFTER_REUSE_ERR_MODEL_MISMATCH:     return "model_mismatch";
        case TRIPI_DRAFTER_REUSE_ERR_DRAFTER_MISMATCH:   return "drafter_mismatch";
        case TRIPI_DRAFTER_REUSE_ERR_TOKENIZER_MISMATCH: return "tokenizer_mismatch";
        case TRIPI_DRAFTER_REUSE_ERR_TENANT_MISMATCH:    return "tenant_mismatch";
        case TRIPI_DRAFTER_REUSE_ERR_PREFIX_MISMATCH:    return "prefix_mismatch";
        case TRIPI_DRAFTER_REUSE_ERR_KV_POS_MISMATCH:    return "kv_pos_mismatch";
        case TRIPI_DRAFTER_REUSE_ERR_ROLLBACK_EPOCH:     return "rollback_epoch_mismatch";
        case TRIPI_DRAFTER_REUSE_ERR_ALIGNMENT_MISMATCH: return "alignment_mismatch";
        case TRIPI_DRAFTER_REUSE_ERR_EMPTY_IDENTITY:     return "empty_identity";
    }
    return "unknown";
}

/* ============================================================================
 * Non-Overlapping Phase Profile Accounting
 * ============================================================================ */

void tripi_spec_prefill_profile_reset(TriPiSpecPrefillProfile *prof) {
    if (!prof) return;
    memset(prof, 0, sizeof(*prof));
}

void tripi_spec_prefill_mark_request_start(TriPiSpecPrefillProfile *prof, double now_ms) {
    if (!prof || !isfinite(now_ms)) return;
    prof->req_start_ms = now_ms;
    prof->has_req_start = true;
}

void tripi_spec_prefill_mark_token_emitted(TriPiSpecPrefillProfile *prof,
                                           int32_t token_index_1based,
                                           double now_ms) {
    if (!prof || !isfinite(now_ms) || token_index_1based <= 0) return;
    if (token_index_1based > prof->decoded_tokens) {
        prof->decoded_tokens = token_index_1based;
    }
    if (token_index_1based == 1 && !prof->has_t1) {
        prof->t1_ms = now_ms;
        prof->has_t1 = true;
        if (prof->has_req_start && now_ms >= prof->req_start_ms) {
            prof->ttft_ms = now_ms - prof->req_start_ms;
        }
    } else if (token_index_1based == 2 && !prof->has_t2) {
        prof->t2_ms = now_ms;
        prof->has_t2 = true;
        if (prof->has_t1 && now_ms >= prof->t1_ms) {
            prof->t2_minus_t1_ms = now_ms - prof->t1_ms;
        }
    }
}

void tripi_spec_prefill_mark_complete(TriPiSpecPrefillProfile *prof, double now_ms) {
    if (!prof) return;
    /* Close any still-open phases cleanly without losing or double-counting time. */
    if (isfinite(now_ms)) {
        while (prof->phase_depth > 0) {
            TriPiSpecPrefillPhase top = prof->phase_stack[prof->phase_depth - 1];
            (void)tripi_spec_prefill_phase_pop(prof, top, now_ms);
        }
        if (prof->has_req_start && now_ms >= prof->req_start_ms) {
            prof->total_completion_ms = now_ms - prof->req_start_ms;
        }
    }
    if (prof->drafted_tokens > 0) {
        double acc = (double)prof->accepted_tokens / (double)prof->drafted_tokens;
        if (acc < 0.0) acc = 0.0;
        if (acc > 1.0) acc = 1.0;
        prof->acceptance_rate = acc;
    } else {
        prof->acceptance_rate = 0.0;
    }
    if (prof->verify_passes > 0 && prof->committed_tokens > 0) {
        prof->committed_toks_per_pass = (double)prof->committed_tokens / (double)prof->verify_passes;
    } else if (prof->decoded_tokens > 0) {
        prof->committed_toks_per_pass = 1.0;
    } else {
        prof->committed_toks_per_pass = 0.0;
    }
    if (prof->peak_rss_bytes == 0ULL) {
        prof->peak_rss_bytes = tripi_spec_prefill_sample_peak_rss_bytes();
    }
    if (prof->peak_memory_bytes < prof->peak_rss_bytes) {
        prof->peak_memory_bytes = prof->peak_rss_bytes;
    }
}

int tripi_spec_prefill_phase_push(TriPiSpecPrefillProfile *prof,
                                  TriPiSpecPrefillPhase phase,
                                  double now_ms) {
    if (!prof) return 0;
    if (!isfinite(now_ms) || phase <= TRIPI_SPF_PHASE_NONE || phase >= TRIPI_SPF_PHASE_COUNT) {
        return -1;
    }
    if (prof->phase_depth >= TRIPI_SPF_PHASE_STACK_MAX) {
        prof->phase_mismatch_count++;
        return -1;
    }
    /* Pause enclosing phase and credit only its non-overlapping slice up to now_ms. */
    if (prof->phase_depth > 0) {
        TriPiSpecPrefillPhase outer = prof->phase_stack[prof->phase_depth - 1];
        double dt = now_ms - prof->active_start_ms;
        if (dt > 0.0) {
            double *slot = spf_phase_slot(prof, outer);
            if (slot) *slot += dt;
        }
    }
    prof->phase_stack[prof->phase_depth++] = phase;
    prof->active_start_ms = now_ms;
    return 0;
}

int tripi_spec_prefill_phase_pop(TriPiSpecPrefillProfile *prof,
                                 TriPiSpecPrefillPhase phase,
                                 double now_ms) {
    if (!prof) return 0;
    if (!isfinite(now_ms) || prof->phase_depth <= 0) {
        prof->phase_mismatch_count++;
        return -1;
    }
    TriPiSpecPrefillPhase top = prof->phase_stack[prof->phase_depth - 1];
    if (phase != TRIPI_SPF_PHASE_NONE && top != phase) {
        prof->phase_mismatch_count++;
        return -1;
    }
    double dt = now_ms - prof->active_start_ms;
    if (dt > 0.0) {
        double *slot = spf_phase_slot(prof, top);
        if (slot) *slot += dt;
    }
    prof->phase_depth--;
    prof->active_start_ms = now_ms;
    return 0;
}

void tripi_spec_prefill_phase_add_ms(TriPiSpecPrefillProfile *prof,
                                     TriPiSpecPrefillPhase phase,
                                     double delta_ms) {
    if (!prof || !isfinite(delta_ms) || delta_ms <= 0.0) return;
    double *slot = spf_phase_slot(prof, phase);
    if (slot) *slot += delta_ms;
}

void tripi_spec_prefill_record_verify_pass(TriPiSpecPrefillProfile *prof,
                                           int32_t drafted,
                                           int32_t accepted,
                                           int32_t committed) {
    if (!prof) return;
    if (drafted > 0)   prof->drafted_tokens += drafted;
    if (accepted > 0)  prof->accepted_tokens += accepted;
    if (committed > 0) prof->committed_tokens += committed;
    prof->verify_passes++;
    if (prof->drafted_tokens > 0) {
        double acc = (double)prof->accepted_tokens / (double)prof->drafted_tokens;
        if (acc < 0.0) acc = 0.0;
        if (acc > 1.0) acc = 1.0;
        prof->acceptance_rate = acc;
    }
    if (prof->verify_passes > 0 && prof->committed_tokens > 0) {
        prof->committed_toks_per_pass = (double)prof->committed_tokens / (double)prof->verify_passes;
    }
}

double tripi_spec_prefill_profile_sum_ms(const TriPiSpecPrefillProfile *prof) {
    if (!prof) return 0.0;
    return prof->prefix_restore_ms +
           prof->kv_only_prefix_ms +
           prof->full_depth_tail_ms +
           prof->target_head_ms +
           prof->aux_capture_ms +
           prof->drafter_priming_ms +
           prof->sync_ms +
           prof->verification_ms +
           prof->rollback_ms;
}

double tripi_spec_prefill_profile_unattributed_ms(const TriPiSpecPrefillProfile *prof) {
    if (!prof) return 0.0;
    double diff = prof->total_completion_ms - tripi_spec_prefill_profile_sum_ms(prof);
    return (diff > 0.0) ? diff : 0.0;
}

size_t tripi_spec_prefill_profile_format_json(const TriPiSpecPrefillProfile *prof, char *buf, size_t cap) {
    if (!prof) {
        if (buf && cap > 0) snprintf(buf, cap, "{}");
        return 2;
    }
    double sum_ms = tripi_spec_prefill_profile_sum_ms(prof);
    int n = snprintf(
        buf, cap,
        "{\"policy\":\"%s\",\"priming_mode\":\"%s\",\"reason\":\"%s\","
        "\"routed_plain\":%s,\"drafter_state_reused\":%s,"
        "\"phases_ms\":{\"prefix_restore\":%.3f,\"kv_only_prefix\":%.3f,"
        "\"full_depth_tail\":%.3f,\"target_head\":%.3f,\"aux_capture\":%.3f,"
        "\"drafter_priming\":%.3f,\"sync\":%.3f,\"verification\":%.3f,"
        "\"rollback\":%.3f,\"sum\":%.3f,\"unattributed\":%.3f},"
        "\"milestones_ms\":{\"ttft\":%.3f,\"t2_minus_t1\":%.3f,\"total_completion\":%.3f},"
        "\"tokens\":{\"logical_prompt\":%d,\"cached_prefix\":%d,\"uncached_prompt\":%d,"
        "\"kv_only\":%d,\"full_depth\":%d,\"requested_tail_aux\":%d,"
        "\"effective_tail_aux\":%d,\"actual_aux_rows\":%d,\"decoded\":%d},"
        "\"spec\":{\"drafted\":%d,\"accepted\":%d,\"committed\":%d,\"verify_passes\":%d,"
        "\"acceptance_rate\":%.4f,\"committed_toks_per_pass\":%.3f},"
        "\"memory\":{\"peak_rss_bytes\":%llu,\"peak_memory_bytes\":%llu}}",
        tripi_spec_prefill_policy_mode_name(prof->policy_mode),
        tripi_spec_priming_mode_name(prof->priming_mode),
        tripi_spec_prefill_reason_name(prof->decision_reason),
        prof->routed_plain ? "true" : "false",
        prof->drafter_state_reused ? "true" : "false",
        prof->prefix_restore_ms,
        prof->kv_only_prefix_ms,
        prof->full_depth_tail_ms,
        prof->target_head_ms,
        prof->aux_capture_ms,
        prof->drafter_priming_ms,
        prof->sync_ms,
        prof->verification_ms,
        prof->rollback_ms,
        sum_ms,
        tripi_spec_prefill_profile_unattributed_ms(prof),
        prof->ttft_ms,
        prof->t2_minus_t1_ms,
        prof->total_completion_ms,
        prof->logical_prompt_tokens,
        prof->cached_prefix_tokens,
        prof->uncached_prompt_tokens,
        prof->kv_only_tokens,
        prof->full_depth_tokens,
        prof->requested_tail_aux,
        prof->effective_tail_aux,
        prof->actual_aux_rows,
        prof->decoded_tokens,
        prof->drafted_tokens,
        prof->accepted_tokens,
        prof->committed_tokens,
        prof->verify_passes,
        prof->acceptance_rate,
        prof->committed_toks_per_pass,
        (unsigned long long)prof->peak_rss_bytes,
        (unsigned long long)prof->peak_memory_bytes
    );
    return (n > 0) ? (size_t)n : 0u;
}

/* ============================================================================
 * TRIPI_G4_TAIL_AUX Clamping Planner (matches csrc/tripi_generate.c + tripi_gemma4.c)
 * ============================================================================ */

int tripi_spec_prefill_plan_tail_aux(int32_t uncached_prompt_tokens,
                                     int32_t requested_tail_aux,
                                     int32_t drafter_tmax,
                                     int32_t max_new,
                                     TriPiG4TailAuxPlan *out_plan) {
    if (!out_plan) return -1;
    memset(out_plan, 0, sizeof(*out_plan));
    if (uncached_prompt_tokens <= 0) return -1;
    if (max_new < 0) max_new = 0;

    int32_t dr_tmax = (drafter_tmax > 4096) ? drafter_tmax : 4096;
    int32_t req_tail = (requested_tail_aux < 0) ? 0 : requested_tail_aux;
    int32_t eff_tail = req_tail;
    int32_t dr_cap_t = (dr_tmax > 64 && max_new < dr_tmax - 32) ? (dr_tmax - max_new - 32) : 32;
    if (dr_cap_t < 32) dr_cap_t = 32;

    bool clamped = false;
    if (eff_tail > 0 && uncached_prompt_tokens > eff_tail) {
        if (eff_tail > dr_cap_t) {
            eff_tail = dr_cap_t;
            clamped = true;
        }
    } else if (dr_tmax <= 64 || max_new > dr_tmax - 32 ||
               uncached_prompt_tokens > dr_tmax - max_new - 32) {
        eff_tail = dr_cap_t;
        if (eff_tail > 256) eff_tail = 256;
        if (eff_tail < 32)  eff_tail = 32;
        clamped = (eff_tail < uncached_prompt_tokens);
    } else {
        /* 0 means full available prompt where legal (NOT a zero-cost tail!). */
        eff_tail = 0;
    }

    int32_t actual_rows = (eff_tail > 0 && uncached_prompt_tokens > eff_tail)
                        ? eff_tail : uncached_prompt_tokens;
    int32_t kv_only_rows = uncached_prompt_tokens - actual_rows;

    out_plan->uncached_prompt_tokens = uncached_prompt_tokens;
    out_plan->requested_tail_aux     = req_tail;
    out_plan->effective_tail_aux     = eff_tail;
    out_plan->actual_aux_rows        = actual_rows;
    out_plan->kv_only_prefix_rows    = kv_only_rows;
    out_plan->full_depth_rows        = actual_rows;
    out_plan->clamped_by_capacity    = clamped;
    return 0;
}

/* ============================================================================
 * Break-Even Math & Opt-In Request-Level Policy
 * ============================================================================ */

double tripi_spec_prefill_breakeven_tokens(double overhead_ms,
                                           double plain_ms_per_tok,
                                           double spec_ms_per_tok) {
    if (!isfinite(overhead_ms) || !isfinite(plain_ms_per_tok) || !isfinite(spec_ms_per_tok)) {
        return INFINITY;
    }
    if (plain_ms_per_tok <= 0.0 || spec_ms_per_tok <= 0.0) {
        return INFINITY;
    }
    double savings = plain_ms_per_tok - spec_ms_per_tok;
    if (savings <= 1e-9) {
        return INFINITY;
    }
    if (overhead_ms <= 0.0) {
        return 2.0; /* Token 1 is in TTFT; any decode step (>=2 total tokens) gains. */
    }
    return 1.0 + (overhead_ms / savings);
}

int32_t tripi_spec_prefill_breakeven_ceil(double overhead_ms,
                                          double plain_ms_per_tok,
                                          double spec_ms_per_tok) {
    double exact = tripi_spec_prefill_breakeven_tokens(overhead_ms, plain_ms_per_tok, spec_ms_per_tok);
    if (!isfinite(exact) || exact >= (double)INT32_MAX) return INT32_MAX;
    if (exact <= 2.0) return 2;
    double c = ceil(exact);
    if (c >= (double)INT32_MAX) return INT32_MAX;
    return (int32_t)c;
}

void tripi_spec_prefill_policy_init(TriPiSpecPrefillPolicy *pol, TriPiSpecPrefillPolicyMode mode) {
    if (!pol) return;
    memset(pol, 0, sizeof(*pol));
    pol->mode                   = mode;
    pol->default_priming_mode   = TRIPI_PRIMING_EAGER;
    pol->min_realized_obs       = 3u;
    pol->ewma_alpha             = 0.20;
    pol->adaptive_safety_margin = (mode == TRIPI_SPEC_PREFILL_POLICY_ADAPTIVE) ? 1.05 : 1.00;
}

void tripi_spec_prefill_policy_init_from_env(TriPiSpecPrefillPolicy *pol) {
    if (!pol) return;
    tripi_spec_prefill_policy_init(pol, tripi_spec_prefill_policy_mode_from_env());
    pol->default_priming_mode = tripi_spec_priming_mode_from_env();
}

static bool spf_policy_identity_matches(const TriPiSpecPrefillPolicy *pol,
                                        const char *model_fp,
                                        const char *drafter_fp) {
    if (!pol) return false;
    if (spf_str_nonempty(pol->model_fp) && spf_str_nonempty(model_fp) &&
        strcmp(pol->model_fp, model_fp) != 0) {
        return false;
    }
    if (spf_str_nonempty(pol->drafter_fp) && spf_str_nonempty(drafter_fp) &&
        strcmp(pol->drafter_fp, drafter_fp) != 0) {
        return false;
    }
    return true;
}

static void spf_policy_reset_ewma_for_identity(TriPiSpecPrefillPolicy *pol,
                                               const char *model_fp,
                                               const char *drafter_fp) {
    if (!pol) return;
    TriPiSpecPrefillPolicyMode saved_mode = pol->mode;
    TriPiSpecPrimingMode saved_pm = pol->default_priming_mode;
    double saved_alpha = pol->ewma_alpha;
    double saved_margin = pol->adaptive_safety_margin;
    uint32_t saved_min_obs = pol->min_realized_obs;

    tripi_spec_prefill_policy_init(pol, saved_mode);
    pol->default_priming_mode   = saved_pm;
    pol->ewma_alpha             = (isfinite(saved_alpha) && saved_alpha > 0.0 && saved_alpha <= 1.0) ? saved_alpha : 0.20;
    pol->adaptive_safety_margin = (isfinite(saved_margin) && saved_margin >= 1.0) ? saved_margin : 1.0;
    pol->min_realized_obs       = (saved_min_obs > 0u) ? saved_min_obs : 3u;
    spf_copy_str(pol->model_fp, sizeof(pol->model_fp), model_fp);
    spf_copy_str(pol->drafter_fp, sizeof(pol->drafter_fp), drafter_fp);
}

void tripi_spec_prefill_policy_seed_model_prior(TriPiSpecPrefillPolicy *pol,
                                                const char *model_fp,
                                                const char *drafter_fp,
                                                double priming_fixed_ms,
                                                double priming_per_aux_tok_ms,
                                                double plain_ms_per_tok,
                                                double spec_ms_per_tok) {
    if (!pol) return;
    if (!isfinite(priming_fixed_ms) || priming_fixed_ms < 0.0) return;
    if (!isfinite(priming_per_aux_tok_ms) || priming_per_aux_tok_ms < 0.0) return;
    if (!isfinite(plain_ms_per_tok) || plain_ms_per_tok <= 0.0) return;
    if (!isfinite(spec_ms_per_tok) || spec_ms_per_tok <= 0.0) return;

    spf_copy_str(pol->model_fp, sizeof(pol->model_fp), model_fp);
    spf_copy_str(pol->drafter_fp, sizeof(pol->drafter_fp), drafter_fp);
    pol->priming_fixed_ms       = priming_fixed_ms;
    pol->priming_per_aux_tok_ms = priming_per_aux_tok_ms;
    pol->plain_ms_per_tok       = plain_ms_per_tok;
    pol->spec_ms_per_tok        = spec_ms_per_tok;
    pol->has_cost_model         = true;
}

double tripi_spec_prefill_estimate_overhead_ms(const TriPiSpecPrefillPolicy *pol,
                                               int32_t uncached_prompt_tokens,
                                               int32_t expected_aux_rows,
                                               bool drafter_state_reused) {
    if (!pol || !pol->has_cost_model) return 0.0;
    if (uncached_prompt_tokens <= 0) {
        return drafter_state_reused ? 0.0 : pol->priming_fixed_ms;
    }
    int32_t aux = (expected_aux_rows > 0) ? expected_aux_rows : 0;
    double fixed = drafter_state_reused ? 0.0 : pol->priming_fixed_ms;
    double oh = fixed +
                (double)aux * pol->priming_per_aux_tok_ms +
                (double)uncached_prompt_tokens * pol->priming_per_uncached_ms;
    return (isfinite(oh) && oh > 0.0) ? oh : 0.0;
}

void tripi_spec_prefill_decide(const TriPiSpecPrefillPolicy *pol,
                               const TriPiSpecPrefillRequest *req,
                               TriPiSpecPrefillDecision *out_dec) {
    if (!out_dec) return;
    memset(out_dec, 0, sizeof(*out_dec));
    out_dec->breakeven_tokens      = INFINITY;
    out_dec->breakeven_tokens_ceil = INT32_MAX;
    if (!req) {
        out_dec->use_spec = false;
        out_dec->reason   = TRIPI_SPF_REASON_INELIGIBLE;
        return;
    }

    int32_t logical = (req->logical_prompt_tokens > 0) ? req->logical_prompt_tokens : 0;
    int32_t cached  = (req->cached_prefix_tokens > 0) ? req->cached_prefix_tokens : 0;
    if (cached > logical) cached = logical;
    int32_t uncached = logical - cached;
    out_dec->uncached_prompt_tokens = uncached;

    TriPiG4TailAuxPlan tail_plan;
    memset(&tail_plan, 0, sizeof(tail_plan));
    if (uncached > 0) {
        (void)tripi_spec_prefill_plan_tail_aux(uncached, req->requested_tail_aux,
                                               req->drafter_tmax, req->max_new, &tail_plan);
    }
    out_dec->effective_tail_aux = tail_plan.effective_tail_aux;
    out_dec->expected_aux_rows  = tail_plan.actual_aux_rows;

    TriPiSpecPrimingMode chosen_pm = pol ? pol->default_priming_mode : TRIPI_PRIMING_EAGER;
    if (chosen_pm == TRIPI_PRIMING_EAGER && tail_plan.kv_only_prefix_rows > 0 && tail_plan.effective_tail_aux > 0) {
        chosen_pm = TRIPI_PRIMING_REDUCED_TAIL;
    }
    out_dec->priming_mode = chosen_pm;

    /* 1. Hard eligibility & global disable gates */
    if (req->spec_disable_all) {
        out_dec->use_spec = false;
        out_dec->reason   = TRIPI_SPF_REASON_DISABLED_ALL;
        return;
    }
    if (!req->drafter_loaded || !req->backend_compatible) {
        out_dec->use_spec = false;
        out_dec->reason   = TRIPI_SPF_REASON_INELIGIBLE;
        return;
    }
    if (req->max_new <= 1) {
        out_dec->use_spec = false;
        out_dec->reason   = TRIPI_SPF_REASON_TRIVIAL_OUTPUT_CAP;
        return;
    }

    /* 2. Explicit user / per-request choices (always respected!) */
    if (req->drafter_policy == TRIPI_SPF_DRAFTER_POLICY_OFF) {
        out_dec->use_spec = false;
        out_dec->reason   = TRIPI_SPF_REASON_EXPLICIT_DRAFTER_OFF;
        return;
    }
    if (req->spec_prefill_override == TRIPI_SPF_OVERRIDE_OFF) {
        out_dec->use_spec = false;
        out_dec->reason   = TRIPI_SPF_REASON_EXPLICIT_PREFILL_OFF;
        return;
    }
    if (req->drafter_policy == TRIPI_SPF_DRAFTER_POLICY_ON) {
        out_dec->use_spec = true;
        out_dec->reason   = TRIPI_SPF_REASON_EXPLICIT_DRAFTER_ON;
        return;
    }
    if (req->spec_prefill_override == TRIPI_SPF_OVERRIDE_ON) {
        out_dec->use_spec = true;
        out_dec->reason   = TRIPI_SPF_REASON_EXPLICIT_PREFILL_ON;
        return;
    }

    /* 3. Opt-in policy off (default): zero break-even overhead, preserve legacy behavior */
    if (!pol || pol->mode == TRIPI_SPEC_PREFILL_POLICY_OFF) {
        out_dec->use_spec = true;
        out_dec->reason   = TRIPI_SPF_REASON_POLICY_OFF_LEGACY;
        return;
    }

    /* 4. Respect existing decode governor (TRIPI_SPEC_GATE=0 disables automatic economics gating) */
    if (!req->spec_gate_enabled) {
        out_dec->use_spec = true;
        out_dec->reason   = TRIPI_SPF_REASON_SPEC_GATE_DISABLED;
        return;
    }
    if (req->decode_gate_off_prior) {
        out_dec->use_spec = false;
        out_dec->reason   = TRIPI_SPF_REASON_NO_DECODE_SAVINGS;
        return;
    }

    /* 5. No calibrated cost model for this model/drafter yet: fail safe to spec so measurements populate */
    if (!pol->has_cost_model || !spf_policy_identity_matches(pol, req->model_fp, req->drafter_fp)) {
        out_dec->use_spec = true;
        out_dec->reason   = TRIPI_SPF_REASON_AMORTIZED_SPEC;
        return;
    }

    double savings = pol->plain_ms_per_tok - pol->spec_ms_per_tok;
    double overhead = tripi_spec_prefill_estimate_overhead_ms(
        pol, uncached, tail_plan.actual_aux_rows, req->drafter_state_reused);
    out_dec->estimated_overhead_ms = overhead;
    out_dec->savings_ms_per_tok    = savings;
    out_dec->breakeven_tokens      = tripi_spec_prefill_breakeven_tokens(
        overhead, pol->plain_ms_per_tok, pol->spec_ms_per_tok);
    out_dec->breakeven_tokens_ceil = tripi_spec_prefill_breakeven_ceil(
        overhead, pol->plain_ms_per_tok, pol->spec_ms_per_tok);

    if (!isfinite(savings) || savings <= 1e-9) {
        out_dec->use_spec = false;
        out_dec->reason   = TRIPI_SPF_REASON_NO_DECODE_SAVINGS;
        return;
    }

    /* 6. Hard cap amortization check: overhead_ms > (max_new - 1) * savings_ms_per_tok -> plain! */
    double cap_savings = (double)(req->max_new - 1) * savings;
    out_dec->effective_expected_tokens = (double)req->max_new;
    out_dec->net_predicted_gain_ms     = cap_savings - overhead;
    if (overhead > cap_savings) {
        out_dec->use_spec = false;
        out_dec->reason   = TRIPI_SPF_REASON_CAP_BELOW_BREAKEVEN;
        return;
    }

    /* 7. ADAPTIVE mode: conservative realized-length estimator (never retains prompt text!) */
    if (pol->mode == TRIPI_SPEC_PREFILL_POLICY_ADAPTIVE) {
        double est_tokens = (double)req->max_new;
        bool has_est = false;
        if (req->expected_output_hint > 0) {
            if ((double)req->expected_output_hint < est_tokens) {
                est_tokens = (double)req->expected_output_hint;
            }
            has_est = true;
        } else if (pol->n_realized_obs >= pol->min_realized_obs &&
                   isfinite(pol->ema_realized_len) && pol->ema_realized_len > 0.0) {
            /* Conservative realized estimate bounded by max_new and ratio-scaled cap. */
            double by_len   = pol->ema_realized_len;
            double by_ratio = (isfinite(pol->ema_realized_ratio) && pol->ema_realized_ratio > 0.0)
                            ? ((double)req->max_new * pol->ema_realized_ratio) : est_tokens;
            double cons = (by_len > by_ratio) ? by_len : by_ratio;
            if (cons < 1.0) cons = 1.0;
            if (cons < est_tokens) est_tokens = cons;
            has_est = true;
        }
        if (has_est) {
            double margin = (isfinite(pol->adaptive_safety_margin) && pol->adaptive_safety_margin >= 1.0)
                          ? pol->adaptive_safety_margin : 1.0;
            double est_savings = (est_tokens > 1.0) ? ((est_tokens - 1.0) * savings) : 0.0;
            out_dec->effective_expected_tokens = est_tokens;
            out_dec->net_predicted_gain_ms     = est_savings - overhead * margin;
            if (overhead * margin > est_savings) {
                out_dec->use_spec = false;
                out_dec->reason   = TRIPI_SPF_REASON_ADAPTIVE_SHORT_EST;
                return;
            }
        }
    }

    out_dec->use_spec = true;
    out_dec->reason   = TRIPI_SPF_REASON_AMORTIZED_SPEC;
}

static void spf_update_realized_len(TriPiSpecPrefillPolicy *pol, int32_t decoded_tokens, int32_t max_new) {
    if (!pol || decoded_tokens <= 0) return;
    double alpha = (isfinite(pol->ewma_alpha) && pol->ewma_alpha > 0.0 && pol->ewma_alpha <= 1.0)
                 ? pol->ewma_alpha : 0.20;
    double len = (double)decoded_tokens;
    double ratio = (max_new > 0) ? (len / (double)max_new) : 1.0;
    if (ratio > 1.0) ratio = 1.0;
    if (ratio < 0.0) ratio = 0.0;

    if (pol->n_realized_obs == 0u) {
        pol->ema_realized_len   = len;
        pol->ema_realized_mad   = 0.0;
        pol->ema_realized_ratio = ratio;
    } else {
        double err = fabs(len - pol->ema_realized_len);
        pol->ema_realized_len   = (1.0 - alpha) * pol->ema_realized_len   + alpha * len;
        pol->ema_realized_mad   = (1.0 - alpha) * pol->ema_realized_mad   + alpha * err;
        pol->ema_realized_ratio = (1.0 - alpha) * pol->ema_realized_ratio + alpha * ratio;
    }
    pol->n_realized_obs++;
}

void tripi_spec_prefill_policy_observe_plain(TriPiSpecPrefillPolicy *pol,
                                             const char *model_fp,
                                             const char *drafter_fp,
                                             int32_t uncached_prompt_tokens,
                                             double prefill_ms,
                                             int32_t decoded_tokens,
                                             double decode_ms,
                                             int32_t max_new) {
    if (!pol) return;
    if (!spf_policy_identity_matches(pol, model_fp, drafter_fp)) {
        spf_policy_reset_ewma_for_identity(pol, model_fp, drafter_fp);
    } else {
        if (!spf_str_nonempty(pol->model_fp) && spf_str_nonempty(model_fp)) {
            spf_copy_str(pol->model_fp, sizeof(pol->model_fp), model_fp);
        }
        if (!spf_str_nonempty(pol->drafter_fp) && spf_str_nonempty(drafter_fp)) {
            spf_copy_str(pol->drafter_fp, sizeof(pol->drafter_fp), drafter_fp);
        }
    }

    double alpha = (isfinite(pol->ewma_alpha) && pol->ewma_alpha > 0.0 && pol->ewma_alpha <= 1.0)
                 ? pol->ewma_alpha : 0.20;

    if (uncached_prompt_tokens > 0 && isfinite(prefill_ms) && prefill_ms > 0.0) {
        double pf_per_tok = prefill_ms / (double)uncached_prompt_tokens;
        pol->plain_prefill_ms_per_tok = (pol->plain_prefill_ms_per_tok <= 0.0)
                                      ? pf_per_tok
                                      : ((1.0 - alpha) * pol->plain_prefill_ms_per_tok + alpha * pf_per_tok);
    }
    if (decoded_tokens > 1 && isfinite(decode_ms) && decode_ms > 0.0) {
        double ms_per_tok = decode_ms / (double)(decoded_tokens - 1);
        pol->plain_ms_per_tok = (pol->plain_ms_per_tok <= 0.0)
                              ? ms_per_tok
                              : ((1.0 - alpha) * pol->plain_ms_per_tok + alpha * ms_per_tok);
        pol->n_plain_obs++;
    }
    spf_update_realized_len(pol, decoded_tokens, max_new);
    if (pol->plain_ms_per_tok > 0.0 && pol->spec_ms_per_tok > 0.0) {
        pol->has_cost_model = true;
    }
}

void tripi_spec_prefill_policy_observe_spec(TriPiSpecPrefillPolicy *pol,
                                            const char *model_fp,
                                            const char *drafter_fp,
                                            const TriPiSpecPrefillProfile *prof,
                                            int32_t max_new) {
    if (!pol || !prof) return;
    if (!spf_policy_identity_matches(pol, model_fp, drafter_fp)) {
        spf_policy_reset_ewma_for_identity(pol, model_fp, drafter_fp);
    } else {
        if (!spf_str_nonempty(pol->model_fp) && spf_str_nonempty(model_fp)) {
            spf_copy_str(pol->model_fp, sizeof(pol->model_fp), model_fp);
        }
        if (!spf_str_nonempty(pol->drafter_fp) && spf_str_nonempty(drafter_fp)) {
            spf_copy_str(pol->drafter_fp, sizeof(pol->drafter_fp), drafter_fp);
        }
    }

    double alpha = (isfinite(pol->ewma_alpha) && pol->ewma_alpha > 0.0 && pol->ewma_alpha <= 1.0)
                 ? pol->ewma_alpha : 0.20;

    /* Estimate measured prefill priming overhead without double counting. */
    if (!prof->routed_plain && !prof->drafter_state_reused) {
        double direct_oh = prof->drafter_priming_ms + prof->aux_capture_ms;
        /* Add incremental full-depth tail cost above plain KV-only rate when plain prefill rate is known. */
        if (pol->plain_prefill_ms_per_tok > 0.0 && prof->full_depth_tokens > 1 &&
            isfinite(prof->full_depth_tail_ms) && prof->full_depth_tail_ms > 0.0) {
            double plain_equiv = (double)prof->full_depth_tokens * pol->plain_prefill_ms_per_tok;
            if (prof->full_depth_tail_ms > plain_equiv) {
                direct_oh += (prof->full_depth_tail_ms - plain_equiv);
            }
        }
        if (isfinite(direct_oh) && direct_oh > 0.0) {
            if (prof->actual_aux_rows > 0) {
                double pred_oh = pol->priming_fixed_ms +
                                 (double)prof->actual_aux_rows * pol->priming_per_aux_tok_ms;
                if (pred_oh <= 0.0) {
                    pol->priming_per_aux_tok_ms = direct_oh / (double)prof->actual_aux_rows;
                } else {
                    /* Exact proportional EWMA so both fixed and linear components converge up or down. */
                    double scale = (1.0 - alpha) + alpha * (direct_oh / pred_oh);
                    if (isfinite(scale) && scale > 0.0) {
                        pol->priming_fixed_ms       *= scale;
                        pol->priming_per_aux_tok_ms *= scale;
                    }
                }
            } else {
                pol->priming_fixed_ms = (pol->priming_fixed_ms <= 0.0)
                                      ? direct_oh
                                      : ((1.0 - alpha) * pol->priming_fixed_ms + alpha * direct_oh);
            }
            pol->n_priming_obs++;
        }
    }

    /* Update spec decode ms/tok from post-T1 decode wall time (excluding TTFT / deferred priming). */
    if (prof->decoded_tokens > 1 && isfinite(prof->total_completion_ms) && isfinite(prof->ttft_ms)) {
        double dec_ms = prof->total_completion_ms - prof->ttft_ms;
        if (prof->priming_mode == TRIPI_PRIMING_DEFERRED_AFTER_T1 &&
            isfinite(prof->drafter_priming_ms) && prof->drafter_priming_ms > 0.0 &&
            dec_ms > prof->drafter_priming_ms) {
            dec_ms -= prof->drafter_priming_ms;
        }
        if (dec_ms > 0.0) {
            double ms_per_tok = dec_ms / (double)(prof->decoded_tokens - 1);
            pol->spec_ms_per_tok = (pol->spec_ms_per_tok <= 0.0)
                                 ? ms_per_tok
                                 : ((1.0 - alpha) * pol->spec_ms_per_tok + alpha * ms_per_tok);
            pol->n_spec_obs++;
        }
    }

    spf_update_realized_len(pol, prof->decoded_tokens, max_new);
    if (pol->plain_ms_per_tok > 0.0 && pol->spec_ms_per_tok > 0.0) {
        pol->has_cost_model = true;
    }
}

/* ============================================================================
 * Validated Drafter-State Reuse Compatibility Checker
 * ============================================================================ */

int tripi_drafter_reuse_hash_tokens(const int32_t *tokens,
                                    int32_t n_tokens,
                                    char out_hex[TRIPI_SHA256_HEX]) {
    if (!out_hex) return -1;
    out_hex[0] = '\0';
    if (n_tokens < 0 || (n_tokens > 0 && !tokens)) return -1;

    TriPiSha256 ctx;
    tripi_sha256_init(&ctx);
    static const char tag[] = "tripi-drafter-prefix-v1:";
    tripi_sha256_update(&ctx, tag, sizeof(tag) - 1u);

    uint8_t nle[4] = {
        (uint8_t)((uint32_t)n_tokens & 0xFFu),
        (uint8_t)(((uint32_t)n_tokens >> 8) & 0xFFu),
        (uint8_t)(((uint32_t)n_tokens >> 16) & 0xFFu),
        (uint8_t)(((uint32_t)n_tokens >> 24) & 0xFFu),
    };
    tripi_sha256_update(&ctx, nle, sizeof(nle));

    for (int32_t i = 0; i < n_tokens; i++) {
        uint32_t v = (uint32_t)tokens[i];
        uint8_t le[4] = {
            (uint8_t)(v & 0xFFu),
            (uint8_t)((v >> 8) & 0xFFu),
            (uint8_t)((v >> 16) & 0xFFu),
            (uint8_t)((v >> 24) & 0xFFu),
        };
        tripi_sha256_update(&ctx, le, sizeof(le));
    }

    uint8_t digest[TRIPI_SHA256_BYTES];
    tripi_sha256_final(&ctx, digest);
    tripi_sha256_hex(digest, out_hex);
    return 0;
}

uint32_t tripi_drafter_reuse_hash_aux_layers(const int32_t *aux_layers, int32_t n_aux) {
    if (!aux_layers || n_aux <= 0) return 0u;
    uint32_t h = 2166136261u;
    for (int32_t i = 0; i < n_aux; i++) {
        uint32_t v = (uint32_t)aux_layers[i];
        for (int b = 0; b < 4; b++) {
            h ^= (v >> (b * 8)) & 0xFFu;
            h *= 16777619u;
        }
    }
    return (h == 0u) ? 1u : h;
}

bool tripi_drafter_reuse_is_compatible(const TriPiDrafterReuseKey *cached,
                                       const TriPiDrafterReuseKey *req,
                                       TriPiDrafterReuseResult *out_reason) {
    TriPiDrafterReuseResult res = TRIPI_DRAFTER_REUSE_OK;
    if (!cached || !req) {
        res = TRIPI_DRAFTER_REUSE_ERR_NULL;
        if (out_reason) *out_reason = res;
        return false;
    }

    /* Target KV checkpoint alone NEVER establishes valid drafter state. */
    if (!cached->drafter_state_captured) {
        res = TRIPI_DRAFTER_REUSE_ERR_NO_DRAFTER_STATE;
        if (out_reason) *out_reason = res;
        return false;
    }

    /* No speculative output or state may precede target verification. */
    if (!cached->target_verified || !req->target_verified) {
        res = TRIPI_DRAFTER_REUSE_ERR_UNVERIFIED_STATE;
        if (out_reason) *out_reason = res;
        return false;
    }

    /* Every identity field must be populated (fail closed on empty digests). */
    if (!spf_str_nonempty(cached->model_fp) || !spf_str_nonempty(req->model_fp) ||
        !spf_str_nonempty(cached->drafter_fp) || !spf_str_nonempty(req->drafter_fp) ||
        !spf_str_nonempty(cached->tokenizer_fp) || !spf_str_nonempty(req->tokenizer_fp) ||
        !spf_str_nonempty(cached->prefix_token_digest) || !spf_str_nonempty(req->prefix_token_digest)) {
        res = TRIPI_DRAFTER_REUSE_ERR_EMPTY_IDENTITY;
        if (out_reason) *out_reason = res;
        return false;
    }

    if (strcmp(cached->model_fp, req->model_fp) != 0) {
        res = TRIPI_DRAFTER_REUSE_ERR_MODEL_MISMATCH;
        if (out_reason) *out_reason = res;
        return false;
    }
    if (strcmp(cached->drafter_fp, req->drafter_fp) != 0) {
        res = TRIPI_DRAFTER_REUSE_ERR_DRAFTER_MISMATCH;
        if (out_reason) *out_reason = res;
        return false;
    }
    if (strcmp(cached->tokenizer_fp, req->tokenizer_fp) != 0) {
        res = TRIPI_DRAFTER_REUSE_ERR_TOKENIZER_MISMATCH;
        if (out_reason) *out_reason = res;
        return false;
    }

    /* Strict tenant isolation: scoped vs unscoped must match, scoped requires non-empty tenant. */
    if (cached->tenant_scoped != req->tenant_scoped) {
        res = TRIPI_DRAFTER_REUSE_ERR_TENANT_MISMATCH;
        if (out_reason) *out_reason = res;
        return false;
    }
    if (cached->tenant_scoped && (!spf_str_nonempty(cached->tenant_id) || !spf_str_nonempty(req->tenant_id))) {
        res = TRIPI_DRAFTER_REUSE_ERR_TENANT_MISMATCH;
        if (out_reason) *out_reason = res;
        return false;
    }
    if (strcmp(cached->tenant_id, req->tenant_id) != 0) {
        res = TRIPI_DRAFTER_REUSE_ERR_TENANT_MISMATCH;
        if (out_reason) *out_reason = res;
        return false;
    }

    if (strcmp(cached->prefix_token_digest, req->prefix_token_digest) != 0) {
        res = TRIPI_DRAFTER_REUSE_ERR_PREFIX_MISMATCH;
        if (out_reason) *out_reason = res;
        return false;
    }
    if (cached->kv_pos <= 0 || req->kv_pos <= 0 || cached->kv_pos != req->kv_pos) {
        res = TRIPI_DRAFTER_REUSE_ERR_KV_POS_MISMATCH;
        if (out_reason) *out_reason = res;
        return false;
    }
    if (cached->rollback_epoch != req->rollback_epoch) {
        res = TRIPI_DRAFTER_REUSE_ERR_ROLLBACK_EPOCH;
        if (out_reason) *out_reason = res;
        return false;
    }

    /* Complete state alignment: drafter_ctx_len, coordinate offset, tail_aux, rebase count, aux layers. */
    if (cached->drafter_ctx_len <= 0 || cached->drafter_ctx_len > cached->kv_pos ||
        cached->drafter_ctx_len != req->drafter_ctx_len ||
        cached->drafter_pos_offset != (cached->kv_pos - cached->drafter_ctx_len) ||
        cached->drafter_pos_offset != req->drafter_pos_offset ||
        cached->tail_aux_rows <= 0 || cached->tail_aux_rows != req->tail_aux_rows ||
        cached->kv_rebase_count != req->kv_rebase_count ||
        cached->aux_layer_hash == 0u || cached->aux_layer_hash != req->aux_layer_hash) {
        res = TRIPI_DRAFTER_REUSE_ERR_ALIGNMENT_MISMATCH;
        if (out_reason) *out_reason = res;
        return false;
    }

    if (out_reason) *out_reason = TRIPI_DRAFTER_REUSE_OK;
    return true;
}

void tripi_drafter_reuse_invalidate(TriPiDrafterReuseKey *cached) {
    if (!cached) return;
    uint64_t next_epoch = cached->rollback_epoch + 1ULL;
    memset(cached, 0, sizeof(*cached));
    cached->rollback_epoch = next_epoch;
}

bool tripi_drafter_reuse_validate_or_reset(TriPiDrafterReuseKey *cached,
                                           const TriPiDrafterReuseKey *req,
                                           bool *out_need_reset,
                                           TriPiDrafterReuseResult *out_reason) {
    if (out_need_reset) *out_need_reset = false;
    TriPiDrafterReuseResult res = TRIPI_DRAFTER_REUSE_OK;
    if (tripi_drafter_reuse_is_compatible(cached, req, &res)) {
        if (out_reason) *out_reason = TRIPI_DRAFTER_REUSE_OK;
        return true;
    }
    if (cached) {
        tripi_drafter_reuse_invalidate(cached);
    }
    if (out_need_reset) *out_need_reset = true;
    if (out_reason) *out_reason = res;
    return false;
}
