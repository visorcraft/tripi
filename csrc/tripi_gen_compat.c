/*
 * tripi_gen_compat.c - Unified Generation Parameter Validator, OpenAI & Ollama Request
 *                      Compat Parser, OpenAI Logprobs JSON Formatter (Non-Stream &
 *                      Stream), Programmatic Capability Matrix, and H3 Fallback/Mask
 *                      Metrics Recorder (Wave 6 / P2).
 *
 * Pure C11 library: zero abort()/exit() anywhere.
 */
#define _GNU_SOURCE

#include "tripi_gen_compat.h"
#include "tripi_grammar.h"
#include "tripi_prompt.h"
#include "tripi_tools.h"

#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* Weak linkage for server-only H3 metrics helpers so tripi_gen_compat.o links cleanly
 * into BOTH tripi-cli (without tripi_metrics.o) AND tripi-server (with tripi_metrics.o). */
#if defined(__GNUC__)
extern __typeof__(tripi_metrics_inc_spec_bypass)      tripi_metrics_inc_spec_bypass      __attribute__((weak));
extern __typeof__(tripi_metrics_guard_add_trace_attr) tripi_metrics_guard_add_trace_attr __attribute__((weak));
extern __typeof__(tripi_prompt_build_tool_grammar_schema) tripi_prompt_build_tool_grammar_schema __attribute__((weak));
#endif

/* ============================================================================
 * Internal Helpers
 * ============================================================================ */

static double compat_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

static void compat_set_err(TriPiGenCompatError *err,
                           int http_status,
                           const char *code,
                           const char *param,
                           const char *fmt, ...) {
    if (!err) return;
    memset(err, 0, sizeof(*err));
    err->http_status = http_status;
    snprintf(err->type, sizeof(err->type), "%s",
             (http_status >= 500) ? "server_error" : "invalid_request_error");
    snprintf(err->code, sizeof(err->code), "%s", (code && code[0]) ? code : "invalid_value");
    if (param && param[0]) {
        snprintf(err->param, sizeof(err->param), "%s", param);
    }
    if (fmt) {
        va_list ap;
        va_start(ap, fmt);
        (void)vsnprintf(err->message, sizeof(err->message), fmt, ap);
        va_end(ap);
    }
}

static bool compat_json_str_clean(const TriPiJson *node, const char **out_s, size_t *out_len) {
    if (!node || node->type != TRIPI_JSON_STRING || !node->v.str.s) return false;
    if (node->v.str.len > 0u && memchr(node->v.str.s, '\0', node->v.str.len) != NULL) return false;
    if (out_s) *out_s = node->v.str.s;
    if (out_len) *out_len = node->v.str.len;
    return true;
}

static bool compat_json_f64(const TriPiJson *node, double *out) {
    if (!node || node->type != TRIPI_JSON_NUMBER) return false;
    if ((node->num_flags & TRIPI_JSON_NUM_F64_OVERFLOW) != 0u) return false;
    double v = node->v.num;
    if (!isfinite(v)) return false;
    if (out) *out = v;
    return true;
}

static bool compat_json_i64(const TriPiJson *node, int64_t *out) {
    if (!node || node->type != TRIPI_JSON_NUMBER) return false;
    if ((node->num_flags & TRIPI_JSON_NUM_HAS_INT64) != 0u) {
        if (out) *out = node->num_exact.i64;
        return true;
    }
    /* Reject fractional or overflowing numbers when an integer is required. */
    if ((node->num_flags & (TRIPI_JSON_NUM_HAS_FRAC | TRIPI_JSON_NUM_HAS_EXP |
                            TRIPI_JSON_NUM_INT_OVERFLOW | TRIPI_JSON_NUM_F64_OVERFLOW)) != 0u) {
        return false;
    }
    double v = node->v.num;
    if (!isfinite(v) || floor(v) != v || v < (double)INT64_MIN || v >= 9223372036854775808.0) {
        return false;
    }
    if (out) *out = (int64_t)v;
    return true;
}

static bool compat_json_u64(const TriPiJson *node, uint64_t *out) {
    if (!node || node->type != TRIPI_JSON_NUMBER) return false;
    if ((node->num_flags & TRIPI_JSON_NUM_HAS_UINT64) != 0u) {
        if (out) *out = node->num_exact.u64;
        return true;
    }
    int64_t iv = 0;
    if (!compat_json_i64(node, &iv) || iv < 0) return false;
    if (out) *out = (uint64_t)iv;
    return true;
}

static bool compat_parse_strict_token_id_key(const char *key, int32_t *out_id) {
    if (!key || !key[0] || !out_id) return false;
    /* Require strictly digits (no leading/trailing whitespace, signs, hex, or garbage). */
    const char *p = key;
    while (*p) {
        if (*p < '0' || *p > '9') return false;
        p++;
    }
    errno = 0;
    char *end = NULL;
    long long v = strtoll(key, &end, 10);
    if (errno == ERANGE || end == key || *end != '\0' || v < 0 || v > INT32_MAX) return false;
    *out_id = (int32_t)v;
    return true;
}

static const char *compat_bypass_reason_str(TriPiSpecBypassReason reason) {
    switch (reason) {
        case TRIPI_SPEC_BYPASS_NONE:                 return "none";
        case TRIPI_SPEC_BYPASS_USER_DISABLED:        return "user_disabled";
        case TRIPI_SPEC_BYPASS_FAMILY_UNSUPPORTED:   return "family_unsupported";
        case TRIPI_SPEC_BYPASS_MISSING_ASSET:        return "missing_asset";
        case TRIPI_SPEC_BYPASS_STOCHASTIC_SAMPLING:  return "stochastic_sampling";
        case TRIPI_SPEC_BYPASS_PRE_RANK_TRANSFORM:   return "pre_rank_transform";
        case TRIPI_SPEC_BYPASS_REPEAT_PENALTY:       return "repeat_penalty";
        case TRIPI_SPEC_BYPASS_STRICT_MASK:          return "strict_mask";
        case TRIPI_SPEC_BYPASS_LOGPROBS_REQUIRED:    return "logprobs_required";
        case TRIPI_SPEC_BYPASS_FULL_LOGITS_REQUIRED: return "full_logits_required";
        case TRIPI_SPEC_BYPASS_PHASE_CONFLICT:       return "phase_conflict";
        case TRIPI_SPEC_BYPASS_HEAD_REJECTED:        return "head_rejected";
        case TRIPI_SPEC_BYPASS_REASON_COUNT:         break;
    }
    return "unknown";
}

/* ============================================================================
 * 1. Lifecycle & Policy Parsers
 * ============================================================================ */

void tripi_gen_compat_result_init(TriPiGenCompatResult *r) {
    if (!r) return;
    memset(r, 0, sizeof(*r));
    tripi_gen_params_default(&r->gp);
    tripi_req_opts_init_default(&r->opts);
    r->spec_prefill_policy = TRIPI_SPEC_PREFILL_POLICY_OFF;
}

void tripi_gen_compat_result_free(TriPiGenCompatResult *r) {
    if (!r) return;
    tripi_req_opts_destroy(&r->opts);
    memset(r, 0, sizeof(*r));
}

int tripi_gen_compat_parse_policy_str(const char *s, TriPiPolicy *out) {
    if (!s || !s[0] || !out) return -1;
    if (strcmp(s, "auto") == 0) { *out = TRIPI_POLICY_AUTO; return 0; }
    if (strcmp(s, "off") == 0)  { *out = TRIPI_POLICY_OFF;  return 0; }
    if (strcmp(s, "on") == 0)   { *out = TRIPI_POLICY_ON;   return 0; }
    return -1;
}

int tripi_gen_compat_parse_spec_prefill_policy(
    const char *s,
    TriPiSpecPrefillPolicyMode *out_policy,
    TriPiSpecPrefillMode *out_req_mode
) {
    if (!s || !s[0]) return -1;
    if (strcmp(s, "off") == 0) {
        if (out_policy)   *out_policy   = TRIPI_SPEC_PREFILL_POLICY_OFF;
        if (out_req_mode) *out_req_mode = TRIPI_SPEC_PREFILL_OFF;
        return 0;
    }
    if (strcmp(s, "auto") == 0) {
        if (out_policy)   *out_policy   = TRIPI_SPEC_PREFILL_POLICY_AUTO;
        if (out_req_mode) *out_req_mode = TRIPI_SPEC_PREFILL_AUTO;
        return 0;
    }
    if (strcmp(s, "adaptive") == 0) {
        if (out_policy)   *out_policy   = TRIPI_SPEC_PREFILL_POLICY_ADAPTIVE;
        if (out_req_mode) *out_req_mode = TRIPI_SPEC_PREFILL_ON;
        return 0;
    }
    return -1;
}

const char *tripi_gen_compat_finish_reason_str(const char *engine_finish_reason, bool has_tool_calls) {
    if (engine_finish_reason && strcmp(engine_finish_reason, TRIPI_FINISH_GRAMMAR_INCOMPLETE) == 0) {
        return TRIPI_FINISH_GRAMMAR_INCOMPLETE;
    }
    if (engine_finish_reason && strcmp(engine_finish_reason, "error") == 0) {
        return "error";
    }
    if (engine_finish_reason && strcmp(engine_finish_reason, "cancelled") == 0) {
        return "cancelled";
    }
    if (has_tool_calls) {
        return "tool_calls";
    }
    if (engine_finish_reason && strcmp(engine_finish_reason, "length") == 0) {
        return "length";
    }
    return "stop";
}

/* ============================================================================
 * 2. Shared E3 Capability & E5 Grammar/Stop Validation
 * ============================================================================ */

static int compat_parse_logit_bias_obj(const TriPiJson *jlb,
                                       int vocab_opt,
                                       TriPiReqOptions *opts,
                                       TriPiGenCompatError *err) {
    if (!jlb || jlb->type == TRIPI_JSON_NULL) return 0;
    if (jlb->type != TRIPI_JSON_OBJECT) {
        compat_set_err(err, 400, "invalid_value", "logit_bias",
                       "logit_bias must be a JSON object mapping token IDs to finite numbers in [-100, 100]");
        return -1;
    }
    if (jlb->v.obj.len == 0u) {
        /* Preserve accepted default: empty logit_bias {} is a no-op */
        return 0;
    }
    if (jlb->v.obj.len > TRIPI_REQ_OPTS_MAX_LOGIT_BIAS) {
        compat_set_err(err, 400, "invalid_value", "logit_bias",
                       "logit_bias contains %zu entries, exceeding maximum %u",
                       jlb->v.obj.len, TRIPI_REQ_OPTS_MAX_LOGIT_BIAS);
        return -1;
    }

    for (size_t i = 0u; i < jlb->v.obj.len; i++) {
        const char *k = jlb->v.obj.keys[i];
        const TriPiJson *v = jlb->v.obj.vals[i];
        int32_t tid = -1;
        if (!compat_parse_strict_token_id_key(k, &tid)) {
            compat_set_err(err, 400, "invalid_value", "logit_bias",
                           "logit_bias key '%s' must be a non-negative integer token ID",
                           k ? k : "");
            return -1;
        }
        if (vocab_opt > 0 && tid >= vocab_opt) {
            compat_set_err(err, 400, "invalid_value", "logit_bias",
                           "logit_bias token_id %d is out of vocabulary range [0, %d)",
                           tid, vocab_opt);
            return -1;
        }
        double bv = 0.0;
        if (!compat_json_f64(v, &bv) || bv < -100.0 || bv > 100.0) {
            compat_set_err(err, 400, "invalid_value", "logit_bias",
                           "logit_bias value for token_id %d must be a finite number in [-100, 100]",
                           tid);
            return -1;
        }
        /* Reject duplicate integer token IDs (e.g. "01" and "1") */
        for (size_t j = 0u; j < opts->n_logit_biases; j++) {
            if (opts->logit_biases[j].token_id == tid) {
                compat_set_err(err, 400, "invalid_value", "logit_bias",
                               "duplicate logit_bias token_id %d", tid);
                return -1;
            }
        }
        if (tripi_req_opts_add_logit_bias(opts, tid, (float)bv) != 0) {
            compat_set_err(err, 500, "internal_error", "logit_bias",
                           "failed to store logit_bias entry for token_id %d", tid);
            return -1;
        }
    }
    return 0;
}

static int compat_parse_policy_field(const TriPiJson *obj,
                                     const char *key,
                                     TriPiPolicy *io_pol,
                                     bool *io_legacy_flag,
                                     bool *out_explicit_on,
                                     TriPiGenCompatError *err) {
    if (out_explicit_on) *out_explicit_on = false;
    const TriPiJson *jv = tripi_json_get(obj, key);
    if (!jv || jv->type == TRIPI_JSON_NULL) return 0;
    const char *s = NULL;
    size_t slen = 0u;
    if (!compat_json_str_clean(jv, &s, &slen) || slen == 0u) {
        compat_set_err(err, 400, "invalid_value", key,
                       "%s must be one of \"auto\", \"off\", or \"on\"", key);
        return -1;
    }
    TriPiPolicy pol = TRIPI_POLICY_AUTO;
    if (tripi_gen_compat_parse_policy_str(s, &pol) != 0) {
        compat_set_err(err, 400, "invalid_value", key,
                       "invalid %s '%s' (expected \"auto\", \"off\", or \"on\")", key, s);
        return -1;
    }
    *io_pol = pol;
    if (io_legacy_flag) *io_legacy_flag = (pol == TRIPI_POLICY_ON);
    if (out_explicit_on) *out_explicit_on = (pol == TRIPI_POLICY_ON);
    return 0;
}

static int compat_parse_spec_prefill_field(const TriPiJson *obj,
                                           TriPiGenCompatResult *out,
                                           TriPiGenCompatError *err) {
    const TriPiJson *jv = tripi_json_get(obj, "spec_prefill_policy");
    if (!jv || jv->type == TRIPI_JSON_NULL) return 0;
    const char *s = NULL;
    size_t slen = 0u;
    if (!compat_json_str_clean(jv, &s, &slen) || slen == 0u) {
        compat_set_err(err, 400, "invalid_value", "spec_prefill_policy",
                       "spec_prefill_policy must be one of \"off\", \"auto\", or \"adaptive\"");
        return -1;
    }
    TriPiSpecPrefillPolicyMode pm = TRIPI_SPEC_PREFILL_POLICY_OFF;
    TriPiSpecPrefillMode rm = TRIPI_SPEC_PREFILL_AUTO;
    if (tripi_gen_compat_parse_spec_prefill_policy(s, &pm, &rm) != 0) {
        compat_set_err(err, 400, "invalid_value", "spec_prefill_policy",
                       "invalid spec_prefill_policy '%s' (expected \"off\", \"auto\", or \"adaptive\")", s);
        return -1;
    }
    out->spec_prefill_policy     = pm;
    out->spec_prefill_policy_set = true;
    out->opts.spec_prefill_mode  = rm;
    return 0;
}

typedef struct {
    bool xtc_t_set;
    bool mir_mode_explicit;
} CompatX2ParseState;

static int compat_parse_x2_fields_pass(const TriPiJson *obj,
                                       TriPiReqOptions *opts,
                                       CompatX2ParseState *st,
                                       TriPiGenCompatError *err) {
    if (!obj || obj->type != TRIPI_JSON_OBJECT) return 0;

    const TriPiJson *jdry_m = tripi_json_get(obj, "dry_multiplier");
    if (jdry_m && jdry_m->type != TRIPI_JSON_NULL) {
        double v = 0.0;
        if (!compat_json_f64(jdry_m, &v) || v < 0.0) {
            compat_set_err(err, 400, "invalid_value", "dry_multiplier",
                           "dry_multiplier must be a finite number >= 0");
            return -1;
        }
        opts->dry_multiplier = (float)v;
    }
    const TriPiJson *jdry_b = tripi_json_get(obj, "dry_base");
    if (jdry_b && jdry_b->type != TRIPI_JSON_NULL) {
        double v = 0.0;
        if (!compat_json_f64(jdry_b, &v) || v < 0.0 || (v > 0.0 && v < 1.0)) {
            compat_set_err(err, 400, "invalid_value", "dry_base",
                           "dry_base must be 0 (default) or a finite number >= 1.0");
            return -1;
        }
        opts->dry_base = (float)v;
    }
    const TriPiJson *jdry_al = tripi_json_get(obj, "dry_allowed_length");
    if (jdry_al && jdry_al->type != TRIPI_JSON_NULL) {
        int64_t iv = 0;
        if (!compat_json_i64(jdry_al, &iv) || iv < 0 || iv > 100000) {
            compat_set_err(err, 400, "invalid_value", "dry_allowed_length",
                           "dry_allowed_length must be an integer in [0, 100000]");
            return -1;
        }
        opts->dry_allowed_length = (int32_t)iv;
    }

    const TriPiJson *jxtc_p = tripi_json_get(obj, "xtc_probability");
    if (jxtc_p && jxtc_p->type != TRIPI_JSON_NULL) {
        double v = 0.0;
        if (!compat_json_f64(jxtc_p, &v) || v < 0.0 || v > 1.0) {
            compat_set_err(err, 400, "invalid_value", "xtc_probability",
                           "xtc_probability must be a finite number in [0.0, 1.0]");
            return -1;
        }
        opts->xtc_probability = (float)v;
    }
    const TriPiJson *jxtc_t = tripi_json_get(obj, "xtc_threshold");
    if (jxtc_t && jxtc_t->type != TRIPI_JSON_NULL) {
        double v = 0.0;
        if (!compat_json_f64(jxtc_t, &v) || v < 0.0 || v > 0.5) {
            compat_set_err(err, 400, "invalid_value", "xtc_threshold",
                           "xtc_threshold must be a finite number in [0.0, 0.5]");
            return -1;
        }
        opts->xtc_threshold = (float)v;
        st->xtc_t_set = true;
    }

    const TriPiJson *jmir_mode = tripi_json_get(obj, "mirostat_mode");
    const TriPiJson *jmir_alt  = tripi_json_get(obj, "mirostat");
    if (jmir_mode && jmir_mode->type != TRIPI_JSON_NULL &&
        jmir_alt && jmir_alt->type != TRIPI_JSON_NULL) {
        int64_t a = -1, b = -1;
        if (!compat_json_i64(jmir_mode, &a) || !compat_json_i64(jmir_alt, &b) || a != b) {
            compat_set_err(err, 400, "invalid_value", "mirostat_mode",
                           "conflicting mirostat and mirostat_mode values");
            return -1;
        }
    }
    const TriPiJson *jmir = (jmir_mode && jmir_mode->type != TRIPI_JSON_NULL) ? jmir_mode : jmir_alt;
    if (jmir && jmir->type != TRIPI_JSON_NULL) {
        int64_t mv = 0;
        if (!compat_json_i64(jmir, &mv) || (mv != 0 && mv != 2)) {
            compat_set_err(err, 400, "invalid_value",
                           (jmir == jmir_alt) ? "mirostat" : "mirostat_mode",
                           "mirostat mode must be 0 (off) or 2 (Mirostat v2)");
            return -1;
        }
        opts->mirostat_mode = (int32_t)mv;
        st->mir_mode_explicit = true;
    }
    const TriPiJson *jtau = tripi_json_get(obj, "mirostat_tau");
    if (jtau && jtau->type != TRIPI_JSON_NULL) {
        double v = 0.0;
        if (!compat_json_f64(jtau, &v) || v < 0.0) {
            compat_set_err(err, 400, "invalid_value", "mirostat_tau",
                           "mirostat_tau must be a finite number >= 0");
            return -1;
        }
        opts->mirostat_tau = (float)v;
        if (!st->mir_mode_explicit && v > 0.0) opts->mirostat_mode = 2;
    }
    const TriPiJson *jeta = tripi_json_get(obj, "mirostat_eta");
    if (jeta && jeta->type != TRIPI_JSON_NULL) {
        double v = 0.0;
        if (!compat_json_f64(jeta, &v) || v < 0.0) {
            compat_set_err(err, 400, "invalid_value", "mirostat_eta",
                           "mirostat_eta must be a finite number >= 0");
            return -1;
        }
        opts->mirostat_eta = (float)v;
        if (!st->mir_mode_explicit && v > 0.0) opts->mirostat_mode = 2;
    }
    return 0;
}

static int compat_finalize_x2_fields(TriPiReqOptions *opts,
                                     const CompatX2ParseState *st,
                                     TriPiGenCompatError *err) {
    if (opts->xtc_probability > 0.0f) {
        if (!st->xtc_t_set && opts->xtc_threshold <= 0.0f) {
            opts->xtc_threshold = 0.1f;
        } else if (opts->xtc_threshold <= 0.0f) {
            compat_set_err(err, 400, "invalid_value", "xtc_threshold",
                           "xtc_threshold must be in (0.0, 0.5] when xtc_probability > 0");
            return -1;
        }
    }
    if (opts->mirostat_mode == 2) {
        if (opts->mirostat_tau <= 0.0f) opts->mirostat_tau = 5.0f;
        if (opts->mirostat_eta <= 0.0f) opts->mirostat_eta = 0.1f;
    }
    if (opts->xtc_probability > 0.0f && opts->mirostat_mode != 0) {
        compat_set_err(err, 400, "invalid_value", "mirostat_mode",
                       "xtc_probability and mirostat_mode are mutually exclusive");
        return -1;
    }
    return 0;
}

static int compat_parse_x2_fields(const TriPiJson *obj,
                                  TriPiReqOptions *opts,
                                  TriPiGenCompatError *err) {
    CompatX2ParseState st;
    memset(&st, 0, sizeof(st));
    if (compat_parse_x2_fields_pass(obj, opts, &st, err) != 0) return -1;
    return compat_finalize_x2_fields(opts, &st, err);
}

static int compat_parse_explicit_grammar_regex(const TriPiJson *body,
                                               TriPiGenCompatResult *out,
                                               TriPiGenCompatError *err) {
    const TriPiJson *jgbnf  = tripi_json_get(body, "grammar");
    const TriPiJson *jregex = tripi_json_get(body, "regex");

    bool has_gbnf = false;
    const char *gbnf_s = NULL;
    size_t gbnf_len = 0u;
    if (jgbnf && jgbnf->type != TRIPI_JSON_NULL) {
        if (!compat_json_str_clean(jgbnf, &gbnf_s, &gbnf_len)) {
            compat_set_err(err, 400, "invalid_value", "grammar",
                           "grammar must be a UTF-8 GBNF string without embedded NUL bytes");
            return -1;
        }
        if (gbnf_len > 0u) has_gbnf = true;
    }

    bool has_regex = false;
    const char *regex_s = NULL;
    size_t regex_len = 0u;
    if (jregex && jregex->type != TRIPI_JSON_NULL) {
        if (!compat_json_str_clean(jregex, &regex_s, &regex_len)) {
            compat_set_err(err, 400, "invalid_value", "regex",
                           "regex must be a UTF-8 pattern string without embedded NUL bytes");
            return -1;
        }
        if (regex_len > 0u) has_regex = true;
    }

    if (has_gbnf && has_regex) {
        compat_set_err(err, 400, "invalid_value", "regex",
                       "grammar and regex cannot both be specified on the same request");
        return -1;
    }
    if (has_gbnf) {
        if (out->opts.constraint_kind != TRIPI_CONSTRAINT_NONE && out->opts.constraint_strict) {
            compat_set_err(err, 400, "invalid_value", "grammar",
                           "grammar cannot be combined with another strict output constraint");
            return -1;
        }
        if (tripi_req_opts_set_constraint(&out->opts, TRIPI_CONSTRAINT_GBNF,
                                          gbnf_s, gbnf_len, true) != 0) {
            compat_set_err(err, 400, "invalid_value", "grammar",
                           "grammar exceeds size bounds or contains invalid data");
            return -1;
        }
        out->constraint_origin = TRIPI_COMPAT_CONSTRAINT_EXPLICIT_GBNF;
    } else if (has_regex) {
        if (out->opts.constraint_kind != TRIPI_CONSTRAINT_NONE && out->opts.constraint_strict) {
            compat_set_err(err, 400, "invalid_value", "regex",
                           "regex cannot be combined with another strict output constraint");
            return -1;
        }
        if (tripi_req_opts_set_constraint(&out->opts, TRIPI_CONSTRAINT_REGEX,
                                          regex_s, regex_len, true) != 0) {
            compat_set_err(err, 400, "invalid_value", "regex",
                           "regex exceeds size bounds or contains invalid data");
            return -1;
        }
        out->constraint_origin = TRIPI_COMPAT_CONSTRAINT_EXPLICIT_REGEX;
    }
    return 0;
}

static int compat_maybe_apply_strict_tools(const TriPiJson *body,
                                           bool is_chat,
                                           TriPiGenCompatResult *out,
                                           TriPiGenCompatError *err) {
    if (!is_chat) return 0;
    const TriPiJson *jtools  = tripi_json_get(body, "tools");
    const TriPiJson *jchoice = tripi_json_get(body, "tool_choice");
    if ((!jtools || jtools->type == TRIPI_JSON_NULL) &&
        (!jchoice || jchoice->type == TRIPI_JSON_NULL)) {
        return 0;
    }
    if (!tripi_prompt_build_tool_grammar_schema) return 0;

    char *schema_json = NULL;
    size_t schema_len = 0u;
    char tname[256] = {0};
    char terr[256] = {0};
    int trc = tripi_prompt_build_tool_grammar_schema(
        jtools, jchoice, false,
        &schema_json, &schema_len,
        tname, sizeof(tname),
        terr, sizeof(terr));
    if (trc < 0) {
        compat_set_err(err, 400, "invalid_value", "tools", "%s",
                       terr[0] ? terr : "invalid strict tool definition or tool_choice");
        return -1;
    }
    if (trc == 1 && schema_json && schema_len > 0u) {
        if (out->opts.constraint_kind != TRIPI_CONSTRAINT_NONE && out->opts.constraint_strict) {
            free(schema_json);
            compat_set_err(err, 400, "invalid_value", "tools",
                           "strict tool constraint cannot be combined with another strict output constraint");
            return -1;
        }
        if (tripi_req_opts_set_constraint(&out->opts, TRIPI_CONSTRAINT_JSON_SCHEMA,
                                          schema_json, schema_len, true) != 0) {
            free(schema_json);
            compat_set_err(err, 400, "invalid_value", "tools",
                           "synthesized strict tool schema exceeds size limit");
            return -1;
        }
        free(schema_json);
        out->constraint_origin = TRIPI_COMPAT_CONSTRAINT_STRICT_TOOL_ARGS;
        if (tname[0]) {
            snprintf(out->constrained_tool_name, sizeof(out->constrained_tool_name), "%s", tname);
        }
    } else {
        free(schema_json);
    }
    return 0;
}

int tripi_gen_compat_validate_request(
    const TriPiEngineInfo *model_info_opt,
    const TriPiGenParams *gp,
    const TriPiReqOptions *opts,
    bool explicit_mtp_on,
    bool explicit_pld_on,
    bool explicit_drafter_on,
    bool explicit_eagle3_on,
    const char *const *stops_opt,
    int n_stops,
    TriPiGenCompatResult *out_opt,
    TriPiGenCompatError *err
) {
    if (!gp) {
        compat_set_err(err, 400, "invalid_value", "params", "missing generation parameters");
        return -1;
    }

    int vocab_opt = (model_info_opt && model_info_opt->vocab > 0) ? model_info_opt->vocab : 0;

    /* 1. Validate core TriPiGenParams ranges */
    if (!isfinite(gp->temperature) || gp->temperature < 0.0f) {
        compat_set_err(err, 400, "invalid_value", "temperature",
                       "temperature must be a finite number >= 0");
        return -1;
    }
    if (gp->top_k < 0) {
        compat_set_err(err, 400, "invalid_value", "top_k", "top_k must be >= 0");
        return -1;
    }
    if (!isfinite(gp->top_p) || gp->top_p <= 0.0f || gp->top_p > 1.0f) {
        compat_set_err(err, 400, "invalid_value", "top_p",
                       "top_p must be a finite number in (0.0, 1.0]");
        return -1;
    }
    if (!isfinite(gp->repeat_penalty) || gp->repeat_penalty < 0.0f) {
        compat_set_err(err, 400, "invalid_value", "repeat_penalty",
                       "repeat_penalty must be a finite number >= 0");
        return -1;
    }

    /* 2. Validate TriPiReqOptions + X2 consistency */
    if (opts) {
        char verr[256] = {0};
        if (tripi_req_opts_validate(opts, vocab_opt, verr, sizeof(verr)) != 0) {
            const char *pname = "options";
            if (strstr(verr, "min_p"))                  pname = "min_p";
            else if (strstr(verr, "typical_p"))         pname = "typical_p";
            else if (strstr(verr, "presence_penalty"))  pname = "presence_penalty";
            else if (strstr(verr, "frequency_penalty")) pname = "frequency_penalty";
            else if (strstr(verr, "penalty_window"))    pname = "penalty_window";
            else if (strstr(verr, "logit_bias"))        pname = "logit_bias";
            else if (strstr(verr, "top_logprobs"))      pname = "top_logprobs";
            else if (strstr(verr, "logprob"))           pname = "logprobs";
            else if (strstr(verr, "dry_"))              pname = "dry_multiplier";
            else if (strstr(verr, "xtc_"))              pname = "xtc_probability";
            else if (strstr(verr, "mirostat"))          pname = "mirostat_mode";
            else if (strstr(verr, "constraint"))        pname = "response_format";
            compat_set_err(err, 400, "invalid_value", pname, "%s",
                           verr[0] ? verr : "invalid request options");
            return -1;
        }
        if (opts->mirostat_mode == 1) {
            compat_set_err(err, 400, "invalid_value", "mirostat_mode",
                           "only mirostat_mode=0 (off) or mirostat_mode=2 (Mirostat v2) is supported");
            return -1;
        }
        if (opts->xtc_probability > 0.0f && opts->mirostat_mode != 0) {
            compat_set_err(err, 400, "invalid_value", "mirostat_mode",
                           "xtc_probability and mirostat_mode are mutually exclusive");
            return -1;
        }
        if (opts->xtc_probability > 0.0f &&
            (opts->xtc_threshold <= 0.0f || opts->xtc_threshold > 0.5f)) {
            compat_set_err(err, 400, "invalid_value", "xtc_threshold",
                           "xtc_threshold must be in (0.0, 0.5] when xtc_probability > 0");
            return -1;
        }
        if (opts->dry_base > 0.0f && opts->dry_base < 1.0f) {
            compat_set_err(err, 400, "invalid_value", "dry_base",
                           "dry_base must be 0 (default) or >= 1.0");
            return -1;
        }
    }

    /* 3. E3 Family-by-phase head capability check (rejects FLUNG etc. BEFORE headers!) */
    TriPiFamilyPhaseCaps caps;
    memset(&caps, 0, sizeof(caps));
    TriPiHeadSelectDecision hdec;
    memset(&hdec, 0, sizeof(hdec));
    if (model_info_opt) {
        tripi_head_select_query_caps(model_info_opt, NULL, &caps);
        TriPiHeadSelectInput hin;
        memset(&hin, 0, sizeof(hin));
        hin.phase                = TRIPI_HEAD_PHASE_PREFILL;
        hin.vocab                = vocab_opt;
        hin.gp                   = gp;
        hin.opts                 = opts;
        hin.allow_native_special = true;
        TriPiHeadRoute hr = tripi_head_select_route(&caps, &hin, &hdec);
        if (out_opt) out_opt->head_decision = hdec;
        if (hr == TRIPI_HEAD_ROUTE_REJECT) {
            const char *pname = hdec.unsupported_param[0] ? hdec.unsupported_param : "parameters";
            if (strcmp(pname, "strict_constraint") == 0 && opts) {
                if (opts->constraint_kind == TRIPI_CONSTRAINT_GBNF)       pname = "grammar";
                else if (opts->constraint_kind == TRIPI_CONSTRAINT_REGEX) pname = "regex";
                else                                                      pname = "response_format";
            }
            compat_set_err(err, 400, "unsupported_parameter", pname, "%s",
                           hdec.error_msg[0]
                               ? hdec.error_msg
                               : "model family does not support requested generation parameter");
            return -1;
        }

        /* 4. E3 Capability-first speculation checks */
        uint32_t req_routes = 0u;
        uint32_t forced_routes = 0u;
        if (explicit_mtp_on || gp->mtp_policy == TRIPI_POLICY_ON) {
            req_routes |= TRIPI_SPEC_ROUTE_MTP;
            forced_routes |= TRIPI_SPEC_ROUTE_MTP;
        } else if (gp->mtp_policy == TRIPI_POLICY_AUTO && model_info_opt->has_mtp) {
            req_routes |= TRIPI_SPEC_ROUTE_MTP;
        }
        if (explicit_pld_on || gp->pld_policy == TRIPI_POLICY_ON) {
            req_routes |= TRIPI_SPEC_ROUTE_PLD;
            forced_routes |= TRIPI_SPEC_ROUTE_PLD;
        }
        if (explicit_drafter_on || gp->drafter_policy == TRIPI_POLICY_ON) {
            req_routes |= TRIPI_SPEC_ROUTE_EXT_DRAFTER;
            forced_routes |= TRIPI_SPEC_ROUTE_EXT_DRAFTER;
        } else if (gp->drafter_policy == TRIPI_POLICY_AUTO && model_info_opt->has_drafter) {
            req_routes |= TRIPI_SPEC_ROUTE_EXT_DRAFTER;
        }
        if (explicit_eagle3_on || gp->eagle3_policy == TRIPI_POLICY_ON) {
            req_routes |= TRIPI_SPEC_ROUTE_EAGLE3;
            forced_routes |= TRIPI_SPEC_ROUTE_EAGLE3;
        } else if (gp->eagle3_policy == TRIPI_POLICY_AUTO && model_info_opt->has_eagle3) {
            req_routes |= TRIPI_SPEC_ROUTE_EAGLE3;
        }

        if (req_routes != 0u) {
            TriPiSpecGateInput sgin;
            memset(&sgin, 0, sizeof(sgin));
            sgin.requested_routes = req_routes;
            sgin.forced_on_routes = forced_routes;
            sgin.max_new          = (gp->max_new > 0) ? gp->max_new : 128;
            sgin.gp               = gp;
            sgin.opts             = opts;
            sgin.head_dec         = &hdec;
            sgin.has_kv_window    = (model_info_opt->kv_window > 0);

            TriPiSpecGateDecision sgdec;
            memset(&sgdec, 0, sizeof(sgdec));
            (void)tripi_spec_gate_caps(&caps, &sgin, &sgdec, NULL);
            if (out_opt) {
                out_opt->spec_decision       = sgdec;
                out_opt->spec_gate_evaluated = true;
                out_opt->spec_bypassed       = (sgdec.bypassed_routes != 0u);
                out_opt->spec_bypass_reason  = sgdec.primary_reason;
            }

            /* Explicitly forced speculation routes that the model family or loaded assets
             * fundamentally lack fail fast with a clear parameter-naming 400 error.
             * Correctness bypasses (strict mask, logprobs, pre-rank transforms, stochastic)
             * are NOT rejected: E3 cleanly routes them to plain exact decoding. */
            const struct {
                uint32_t    bit;
                int         idx;
                const char *param;
            } forced_checks[] = {
                { TRIPI_SPEC_ROUTE_MTP,         0, "mtp_policy"     },
                { TRIPI_SPEC_ROUTE_PLD,         1, "pld_policy"     },
                { TRIPI_SPEC_ROUTE_EXT_DRAFTER, 4, "drafter_policy" },
                { TRIPI_SPEC_ROUTE_EAGLE3,      5, "eagle3_policy"  },
            };
            for (size_t ci = 0u; ci < sizeof(forced_checks) / sizeof(forced_checks[0]); ci++) {
                if ((forced_routes & forced_checks[ci].bit) != 0u) {
                    TriPiSpecBypassReason r = sgdec.route_reason[forced_checks[ci].idx];
                    if (r == TRIPI_SPEC_BYPASS_FAMILY_UNSUPPORTED ||
                        r == TRIPI_SPEC_BYPASS_MISSING_ASSET ||
                        r == TRIPI_SPEC_BYPASS_HEAD_REJECTED) {
                        compat_set_err(err, 400, "unsupported_parameter", forced_checks[ci].param,
                                       "%s='on' is unsupported on model family '%s' (%s)",
                                       forced_checks[ci].param,
                                       caps.family_name[0] ? caps.family_name : "unknown",
                                       compat_bypass_reason_str(r));
                        return -1;
                    }
                }
            }
        }
    }

    /* 5. E5 Strict grammar pre-compilation & stop-sequence validation BEFORE headers */
    if (opts && opts->constraint_strict && opts->constraint_kind != TRIPI_CONSTRAINT_NONE) {
        TriPiGrammarLimits glim;
        tripi_grammar_limits_default(&glim);
        glim.strict = true;
        TriPiGrammarStatus gst = TRIPI_GRAMMAR_OK;
        char gerr[256] = {0};
        double t0 = compat_now_ms();
        TriPiGrammar *g = tripi_grammar_compile(opts->constraint_kind,
                                                opts->constraint_spec,
                                                opts->constraint_spec_len,
                                                &glim, &gst, gerr, sizeof(gerr));
        double compile_ms = compat_now_ms() - t0;
        if (out_opt) out_opt->grammar_compile_ms = compile_ms;
        if (!g) {
            const char *pname = (opts->constraint_kind == TRIPI_CONSTRAINT_GBNF)  ? "grammar"
                              : (opts->constraint_kind == TRIPI_CONSTRAINT_REGEX) ? "regex"
                              : "response_format";
            compat_set_err(err, 400, "invalid_grammar", pname, "%s",
                           gerr[0] ? gerr : tripi_grammar_status_str(gst));
            return -1;
        }
        /* Merge caller stops + opts->stop_strings and verify satisfiability */
        const char *merged_stops[TRIPI_REQ_OPTS_MAX_STOPS + 32u];
        size_t n_merged = 0u;
        if (stops_opt && n_stops > 0) {
            for (int i = 0; i < n_stops && n_merged < sizeof(merged_stops) / sizeof(merged_stops[0]); i++) {
                if (stops_opt[i]) merged_stops[n_merged++] = stops_opt[i];
            }
        }
        if (opts->stop_strings && opts->n_stop_strings > 0u) {
            for (size_t i = 0u; i < opts->n_stop_strings &&
                                n_merged < sizeof(merged_stops) / sizeof(merged_stops[0]); i++) {
                if (opts->stop_strings[i]) merged_stops[n_merged++] = opts->stop_strings[i];
            }
        }
        if (n_merged > 0u) {
            TriPiGrammarStatus sst = tripi_grammar_validate_stops(
                g, merged_stops, n_merged, gerr, sizeof(gerr));
            if (sst != TRIPI_GRAMMAR_OK) {
                tripi_grammar_destroy(g);
                compat_set_err(err, 400, "invalid_value", "stop", "%s",
                               gerr[0] ? gerr : "stop sequence precludes valid constrained output");
                return -1;
            }
        }
        tripi_grammar_destroy(g);
    }

    return 0;
}

/* ============================================================================
 * 3. Shared OpenAI Request Parser (/v1/chat/completions & /v1/completions)
 * ============================================================================ */

int tripi_gen_compat_parse_openai(
    const TriPiJson *body,
    bool is_chat,
    const TriPiEngineInfo *model_info_opt,
    const TriPiGenParams *default_gp_opt,
    const char *const *extra_stops_opt,
    int n_extra_stops,
    TriPiGenCompatResult *out,
    TriPiGenCompatError *err
) {
    if (!out) {
        compat_set_err(err, 400, "invalid_value", "out", "output result pointer is NULL");
        return -1;
    }
    tripi_gen_compat_result_init(out);
    if (default_gp_opt) out->gp = *default_gp_opt;
    if (!body || body->type != TRIPI_JSON_OBJECT) {
        compat_set_err(err, 400, "invalid_value", "body", "request body must be a JSON object");
        return -1;
    }

    /* 1. Retain unsupported-parameter rejections for genuinely unsupported OpenAI features */
    const TriPiJson *jn = tripi_json_get(body, "n");
    if (jn && jn->type != TRIPI_JSON_NULL) {
        int64_t nv = 0;
        if (!compat_json_i64(jn, &nv) || nv != 1) {
            compat_set_err(err, 400, "unsupported_parameter", "n", "only n=1 is supported");
            goto fail;
        }
    }
    const TriPiJson *jmod = tripi_json_get(body, "modalities");
    if (jmod && jmod->type != TRIPI_JSON_NULL) {
        compat_set_err(err, 400, "unsupported_parameter", "modalities", "modalities is not supported");
        goto fail;
    }
    const TriPiJson *jaud = tripi_json_get(body, "audio");
    if (jaud && jaud->type != TRIPI_JSON_NULL) {
        compat_set_err(err, 400, "unsupported_parameter", "audio", "audio is not supported");
        goto fail;
    }
    const TriPiJson *jpred = tripi_json_get(body, "prediction");
    if (jpred && jpred->type != TRIPI_JSON_NULL) {
        compat_set_err(err, 400, "unsupported_parameter", "prediction", "prediction is not supported");
        goto fail;
    }
    const TriPiJson *jbo = tripi_json_get(body, "best_of");
    if (jbo && jbo->type != TRIPI_JSON_NULL) {
        compat_set_err(err, 400, "unsupported_parameter", "best_of", "best_of is not supported");
        goto fail;
    }
    const TriPiJson *jecho = tripi_json_get(body, "echo");
    if (jecho && jecho->type != TRIPI_JSON_NULL) {
        if (jecho->type != TRIPI_JSON_BOOL) {
            compat_set_err(err, 400, "invalid_value", "echo", "echo must be a boolean");
            goto fail;
        }
        if (jecho->v.b) {
            compat_set_err(err, 400, "unsupported_parameter", "echo", "echo is not supported");
            goto fail;
        }
    }
    const TriPiJson *jsfx = tripi_json_get(body, "suffix");
    if (jsfx && jsfx->type != TRIPI_JSON_NULL) {
        if (jsfx->type != TRIPI_JSON_STRING) {
            compat_set_err(err, 400, "invalid_value", "suffix", "suffix must be a string");
            goto fail;
        }
        if (jsfx->v.str.len > 0u) {
            compat_set_err(err, 400, "unsupported_parameter", "suffix", "suffix is not supported");
            goto fail;
        }
    }

    /* 2. Core OpenAI sampling & budget fields */
    const TriPiJson *jmax_comp = tripi_json_get(body, "max_completion_tokens");
    const TriPiJson *jmax_toks = tripi_json_get(body, "max_tokens");
    const TriPiJson *jmax = (jmax_comp && jmax_comp->type != TRIPI_JSON_NULL) ? jmax_comp : jmax_toks;
    if (jmax && jmax->type != TRIPI_JSON_NULL) {
        int64_t mn = 0;
        if (!compat_json_i64(jmax, &mn) || mn < 1 || mn > INT32_MAX - 64) {
            compat_set_err(err, 400, "invalid_value",
                           (jmax == jmax_comp) ? "max_completion_tokens" : "max_tokens",
                           "max_tokens must be an integer >= 1");
            goto fail;
        }
        out->gp.max_new = (int)mn;
    }

    const TriPiJson *jtemp = tripi_json_get(body, "temperature");
    if (jtemp && jtemp->type != TRIPI_JSON_NULL) {
        double v = 0.0;
        if (!compat_json_f64(jtemp, &v) || v < 0.0) {
            compat_set_err(err, 400, "invalid_value", "temperature",
                           "temperature must be a finite number >= 0");
            goto fail;
        }
        out->gp.temperature = (float)v;
    }

    const TriPiJson *jtk = tripi_json_get(body, "top_k");
    if (jtk && jtk->type != TRIPI_JSON_NULL) {
        int64_t v = 0;
        if (!compat_json_i64(jtk, &v) || v < 0 || v > INT32_MAX) {
            compat_set_err(err, 400, "invalid_value", "top_k",
                           "top_k must be a non-negative integer");
            goto fail;
        }
        out->gp.top_k = (int)v;
    }

    const TriPiJson *jtp = tripi_json_get(body, "top_p");
    if (jtp && jtp->type != TRIPI_JSON_NULL) {
        double v = 0.0;
        if (!compat_json_f64(jtp, &v) || v <= 0.0 || v > 1.0) {
            compat_set_err(err, 400, "invalid_value", "top_p",
                           "top_p must be a finite number in (0.0, 1.0]");
            goto fail;
        }
        out->gp.top_p = (float)v;
    }

    const TriPiJson *jrp = tripi_json_get(body, "repeat_penalty");
    if (!jrp || jrp->type == TRIPI_JSON_NULL) jrp = tripi_json_get(body, "repetition_penalty");
    if (jrp && jrp->type != TRIPI_JSON_NULL) {
        double v = 0.0;
        if (!compat_json_f64(jrp, &v) || v < 0.0) {
            compat_set_err(err, 400, "invalid_value", "repeat_penalty",
                           "repeat_penalty must be a finite number >= 0");
            goto fail;
        }
        out->gp.repeat_penalty = (float)v;
    }

    const TriPiJson *jseed = tripi_json_get(body, "seed");
    if (jseed && jseed->type != TRIPI_JSON_NULL) {
        uint64_t sd = 0ULL;
        if (!compat_json_u64(jseed, &sd)) {
            compat_set_err(err, 400, "invalid_value", "seed",
                           "seed must be a non-negative integer");
            goto fail;
        }
        out->gp.seed = sd;
    }

    /* 3. E4 Extended sampler controls (preserving accepted defaults) */
    const TriPiJson *jminp = tripi_json_get(body, "min_p");
    if (jminp && jminp->type != TRIPI_JSON_NULL) {
        double v = 0.0;
        if (!compat_json_f64(jminp, &v) || v < 0.0 || v > 1.0) {
            compat_set_err(err, 400, "invalid_value", "min_p",
                           "min_p must be a finite number in [0.0, 1.0]");
            goto fail;
        }
        out->opts.min_p = (float)v;
    }

    const TriPiJson *jtypp = tripi_json_get(body, "typical_p");
    if (jtypp && jtypp->type != TRIPI_JSON_NULL) {
        double v = 0.0;
        if (!compat_json_f64(jtypp, &v) || v <= 0.0 || v > 1.0) {
            compat_set_err(err, 400, "invalid_value", "typical_p",
                           "typical_p must be a finite number in (0.0, 1.0]");
            goto fail;
        }
        /* Preserve accepted default: typical_p=1.0 is off (stored as 0.0f for canonical equality) */
        out->opts.typical_p = (v < 1.0) ? (float)v : 0.0f;
    }

    const TriPiJson *jpp = tripi_json_get(body, "presence_penalty");
    if (jpp && jpp->type != TRIPI_JSON_NULL) {
        double v = 0.0;
        if (!compat_json_f64(jpp, &v) || v < -2.0 || v > 2.0) {
            compat_set_err(err, 400, "invalid_value", "presence_penalty",
                           "presence_penalty must be a finite number in [-2.0, 2.0]");
            goto fail;
        }
        out->opts.presence_penalty = (float)v;
    }

    const TriPiJson *jfp = tripi_json_get(body, "frequency_penalty");
    if (jfp && jfp->type != TRIPI_JSON_NULL) {
        double v = 0.0;
        if (!compat_json_f64(jfp, &v) || v < -2.0 || v > 2.0) {
            compat_set_err(err, 400, "invalid_value", "frequency_penalty",
                           "frequency_penalty must be a finite number in [-2.0, 2.0]");
            goto fail;
        }
        out->opts.frequency_penalty = (float)v;
    }

    const TriPiJson *jpw = tripi_json_get(body, "penalty_window");
    if (jpw && jpw->type != TRIPI_JSON_NULL) {
        int64_t w = 0;
        if (!compat_json_i64(jpw, &w) || w < 0 || w > TRIPI_REQ_OPTS_MAX_PENALTY_WINDOW) {
            compat_set_err(err, 400, "invalid_value", "penalty_window",
                           "penalty_window must be an integer in [0, %d]",
                           TRIPI_REQ_OPTS_MAX_PENALTY_WINDOW);
            goto fail;
        }
        out->opts.penalty_window = (int32_t)w;
    }

    int vocab_opt = (model_info_opt && model_info_opt->vocab > 0) ? model_info_opt->vocab : 0;
    if (compat_parse_logit_bias_obj(tripi_json_get(body, "logit_bias"), vocab_opt,
                                    &out->opts, err) != 0) {
        goto fail;
    }

    /* 4. Logprobs & top_logprobs (0..20, top_logprobs requires logprobs=true) */
    const TriPiJson *jlp = tripi_json_get(body, "logprobs");
    if (jlp && jlp->type != TRIPI_JSON_NULL) {
        if (jlp->type == TRIPI_JSON_BOOL) {
            out->opts.logprobs = jlp->v.b;
        } else if (!is_chat && jlp->type == TRIPI_JSON_NUMBER) {
            /* Legacy /v1/completions allows integer logprobs 0..20 (0 preserves accepted off default) */
            int64_t nlp = 0;
            if (!compat_json_i64(jlp, &nlp) || nlp < 0 || nlp > TRIPI_REQ_OPTS_MAX_TOP_LOGPROBS) {
                compat_set_err(err, 400, "invalid_value", "logprobs",
                               "logprobs must be a boolean or integer in [0, %d]",
                               TRIPI_REQ_OPTS_MAX_TOP_LOGPROBS);
                goto fail;
            }
            if (nlp > 0) {
                out->opts.logprobs     = true;
                out->opts.top_logprobs = (int32_t)nlp;
            }
        } else {
            compat_set_err(err, 400, "invalid_value", "logprobs",
                           is_chat ? "logprobs must be a boolean"
                                   : "logprobs must be a boolean or integer in [0, 20]");
            goto fail;
        }
    }

    const TriPiJson *jtlp = tripi_json_get(body, "top_logprobs");
    if (jtlp && jtlp->type != TRIPI_JSON_NULL) {
        int64_t ntlp = 0;
        if (!compat_json_i64(jtlp, &ntlp) || ntlp < 0 || ntlp > TRIPI_REQ_OPTS_MAX_TOP_LOGPROBS) {
            compat_set_err(err, 400, "invalid_value", "top_logprobs",
                           "top_logprobs must be an integer in [0, %d]",
                           TRIPI_REQ_OPTS_MAX_TOP_LOGPROBS);
            goto fail;
        }
        if (!out->opts.logprobs) {
            compat_set_err(err, 400, "invalid_value", "top_logprobs",
                           "top_logprobs requires logprobs=true");
            goto fail;
        }
        out->opts.top_logprobs = (int32_t)ntlp;
    }

    /* 5. X2 opt-in advanced sampler fields (DRY / XTC / Mirostat v2) */
    if (compat_parse_x2_fields(body, &out->opts, err) != 0) goto fail;

    /* 6. Per-request speculation controls */
    bool exp_mtp = false, exp_pld = false, exp_dr = false, exp_e3 = false;
    if (compat_parse_policy_field(body, "mtp_policy", &out->gp.mtp_policy, &out->gp.use_mtp, &exp_mtp, err) != 0) goto fail;
    if (compat_parse_policy_field(body, "pld_policy", &out->gp.pld_policy, &out->gp.use_pld, &exp_pld, err) != 0) goto fail;
    if (compat_parse_policy_field(body, "drafter_policy", &out->gp.drafter_policy, &out->gp.use_drafter, &exp_dr, err) != 0) goto fail;
    if (compat_parse_policy_field(body, "eagle3_policy", &out->gp.eagle3_policy, &out->gp.use_eagle3, &exp_e3, err) != 0) goto fail;
    if (compat_parse_spec_prefill_field(body, out, err) != 0) goto fail;

    /* 7. OpenAI response_format (strict json_schema / json_object vs prompt-only when strict absent/false) */
    const TriPiJson *jrf = tripi_json_get(body, "response_format");
    if (jrf && jrf->type != TRIPI_JSON_NULL) {
        if (jrf->type != TRIPI_JSON_OBJECT) {
            compat_set_err(err, 400, "invalid_value", "response_format",
                           "response_format must be a JSON object");
            goto fail;
        }
        const char *rft = NULL;
        size_t rft_len = 0u;
        const TriPiJson *jrft = tripi_json_get(jrf, "type");
        if (!jrft || !compat_json_str_clean(jrft, &rft, &rft_len) || rft_len == 0u) {
            compat_set_err(err, 400, "invalid_value", "response_format",
                           "response_format.type must be \"text\", \"json_object\", or \"json_schema\"");
            goto fail;
        }
        if (strcmp(rft, "text") == 0) {
            /* Default unconstrained text */
        } else if (strcmp(rft, "json_object") == 0) {
            bool strict_obj = true;
            const TriPiJson *jstrict = tripi_json_get(jrf, "strict");
            if (jstrict && jstrict->type != TRIPI_JSON_NULL) {
                if (jstrict->type != TRIPI_JSON_BOOL) {
                    compat_set_err(err, 400, "invalid_value", "response_format",
                                   "response_format.strict must be a boolean");
                    goto fail;
                }
                strict_obj = jstrict->v.b;
            }
            if (strict_obj) {
                static const char k_json_obj_schema[] = "{\"type\":\"object\"}";
                if (tripi_req_opts_set_constraint(&out->opts, TRIPI_CONSTRAINT_JSON_SCHEMA,
                                                  k_json_obj_schema, sizeof(k_json_obj_schema) - 1u,
                                                  true) != 0) {
                    compat_set_err(err, 500, "internal_error", "response_format",
                                   "failed to attach json_object constraint");
                    goto fail;
                }
                out->constraint_origin = TRIPI_COMPAT_CONSTRAINT_OPENAI_JSON_OBJECT;
            } else {
                out->prompt_only_response_format = true;
                out->constraint_origin = TRIPI_COMPAT_CONSTRAINT_OPENAI_JSON_SCHEMA_PROMPT;
            }
        } else if (strcmp(rft, "json_schema") == 0) {
            const TriPiJson *jjs = tripi_json_get(jrf, "json_schema");
            if (!jjs || jjs->type != TRIPI_JSON_OBJECT) {
                compat_set_err(err, 400, "invalid_value", "response_format",
                               "response_format.json_schema must be a JSON object");
                goto fail;
            }
            const TriPiJson *jschema = tripi_json_get(jjs, "schema");
            if (!jschema || jschema->type != TRIPI_JSON_OBJECT) {
                compat_set_err(err, 400, "invalid_value", "response_format",
                               "response_format.json_schema.schema must be a JSON object");
                goto fail;
            }
            bool is_strict = false; /* Documented prompt-only when strict is absent or false! */
            const TriPiJson *jstrict = tripi_json_get(jjs, "strict");
            if (jstrict && jstrict->type != TRIPI_JSON_NULL) {
                if (jstrict->type != TRIPI_JSON_BOOL) {
                    compat_set_err(err, 400, "invalid_value", "response_format",
                                   "response_format.json_schema.strict must be a boolean");
                    goto fail;
                }
                is_strict = jstrict->v.b;
            }
            if (is_strict) {
                TriPiJsonBuf sjb;
                tripi_jb_init(&sjb, 256u);
                if (!sjb.buf) {
                    compat_set_err(err, 500, "internal_error", "response_format",
                                   "out of memory serializing json_schema");
                    goto fail;
                }
                tripi_jb_json(&sjb, jschema);
                int crc = tripi_req_opts_set_constraint(&out->opts, TRIPI_CONSTRAINT_JSON_SCHEMA,
                                                        sjb.buf, sjb.len, true);
                tripi_jb_free(&sjb);
                if (crc != 0) {
                    compat_set_err(err, 400, "invalid_value", "response_format",
                                   "response_format.json_schema.schema exceeds size limit");
                    goto fail;
                }
                out->constraint_origin = TRIPI_COMPAT_CONSTRAINT_OPENAI_JSON_SCHEMA_STRICT;
            } else {
                out->prompt_only_response_format = true;
                out->constraint_origin = TRIPI_COMPAT_CONSTRAINT_OPENAI_JSON_SCHEMA_PROMPT;
            }
        } else {
            compat_set_err(err, 400, "invalid_value", "response_format",
                           "unsupported response_format.type '%s'", rft);
            goto fail;
        }
    }

    /* 8. Explicit grammar (GBNF) / regex & strict constrained tool arguments */
    if (compat_parse_explicit_grammar_regex(body, out, err) != 0) goto fail;
    if (compat_maybe_apply_strict_tools(body, is_chat, out, err) != 0) goto fail;

    /* 9. Collect body stops (for E5 grammar stop validation) */
    const char *all_stops[TRIPI_REQ_OPTS_MAX_STOPS + 32u];
    int n_all_stops = 0;
    if (extra_stops_opt && n_extra_stops > 0) {
        for (int i = 0; i < n_extra_stops && n_all_stops < (int)(sizeof(all_stops) / sizeof(all_stops[0])); i++) {
            if (extra_stops_opt[i]) all_stops[n_all_stops++] = extra_stops_opt[i];
        }
    }
    const TriPiJson *jstop = tripi_json_get(body, "stop");
    if (jstop && jstop->type != TRIPI_JSON_NULL) {
        if (jstop->type == TRIPI_JSON_STRING) {
            const char *ss = NULL;
            size_t sl = 0u;
            if (!compat_json_str_clean(jstop, &ss, &sl)) {
                compat_set_err(err, 400, "invalid_value", "stop", "stop must not contain NUL bytes");
                goto fail;
            }
            if (n_all_stops < (int)(sizeof(all_stops) / sizeof(all_stops[0]))) {
                all_stops[n_all_stops++] = ss;
            }
        } else if (jstop->type == TRIPI_JSON_ARRAY) {
            for (size_t i = 0u; i < jstop->v.arr.len; i++) {
                const TriPiJson *it = jstop->v.arr.items[i];
                if (!it || it->type == TRIPI_JSON_NULL) continue;
                const char *ss = NULL;
                size_t sl = 0u;
                if (!compat_json_str_clean(it, &ss, &sl)) {
                    compat_set_err(err, 400, "invalid_value", "stop",
                                   "stop array elements must be strings without NUL bytes");
                    goto fail;
                }
                if (n_all_stops < (int)(sizeof(all_stops) / sizeof(all_stops[0]))) {
                    all_stops[n_all_stops++] = ss;
                }
            }
        } else {
            compat_set_err(err, 400, "invalid_value", "stop",
                           "stop must be a string or array of strings");
            goto fail;
        }
    }

    /* 10. Run unified E3 capability & E5 grammar/stop validation */
    if (tripi_gen_compat_validate_request(model_info_opt, &out->gp, &out->opts,
                                          exp_mtp, exp_pld, exp_dr, exp_e3,
                                          all_stops, n_all_stops, out, err) != 0) {
        goto fail;
    }

    return 0;

fail:
    tripi_gen_compat_result_free(out);
    return -1;
}

/* ============================================================================
 * 4. Shared Ollama Request Parser (/api/chat & /api/generate)
 * ============================================================================ */

int tripi_gen_compat_parse_ollama(
    const TriPiJson *body,
    bool is_chat,
    const TriPiEngineInfo *model_info_opt,
    const TriPiGenParams *default_gp_opt,
    const char *const *extra_stops_opt,
    int n_extra_stops,
    TriPiGenCompatResult *out,
    TriPiGenCompatError *err
) {
    if (!out) {
        compat_set_err(err, 400, "invalid_value", "out", "output result pointer is NULL");
        return -1;
    }
    tripi_gen_compat_result_init(out);
    if (default_gp_opt) out->gp = *default_gp_opt;
    if (!body || body->type != TRIPI_JSON_OBJECT) {
        compat_set_err(err, 400, "invalid_value", "body", "request body must be a JSON object");
        return -1;
    }

    const int model_tmax = (model_info_opt && model_info_opt->tmax > 0) ? model_info_opt->tmax : 4096;
    const int vocab_opt  = (model_info_opt && model_info_opt->vocab > 0) ? model_info_opt->vocab : 0;

    bool saw_top_lp = false;
    const char *top_lp_param = "top_logprobs";
    CompatX2ParseState x2_st;
    memset(&x2_st, 0, sizeof(x2_st));

    const TriPiJson *jopts = tripi_json_get(body, "options");
    if (jopts && jopts->type != TRIPI_JSON_NULL && jopts->type != TRIPI_JSON_OBJECT) {
        compat_set_err(err, 400, "invalid_value", "options", "'options' must be a JSON object");
        goto fail;
    }

    const char *all_stops[TRIPI_REQ_OPTS_MAX_STOPS + 32u];
    int n_all_stops = 0;
    if (extra_stops_opt && n_extra_stops > 0) {
        for (int i = 0; i < n_extra_stops && n_all_stops < (int)(sizeof(all_stops) / sizeof(all_stops[0])); i++) {
            if (extra_stops_opt[i]) all_stops[n_all_stops++] = extra_stops_opt[i];
        }
    }

    bool exp_mtp = false, exp_pld = false, exp_dr = false, exp_e3 = false;

    if (jopts && jopts->type == TRIPI_JSON_OBJECT) {
        const TriPiJson *jtemp = tripi_json_get(jopts, "temperature");
        if (jtemp && jtemp->type != TRIPI_JSON_NULL) {
            double v = 0.0;
            if (!compat_json_f64(jtemp, &v) || v < 0.0) {
                compat_set_err(err, 400, "invalid_value", "options.temperature",
                               "options.temperature must be a finite number >= 0");
                goto fail;
            }
            out->gp.temperature = (float)v;
        }
        const TriPiJson *jtk = tripi_json_get(jopts, "top_k");
        if (jtk && jtk->type != TRIPI_JSON_NULL) {
            int64_t v = 0;
            if (!compat_json_i64(jtk, &v) || v < 0 || v > INT32_MAX) {
                compat_set_err(err, 400, "invalid_value", "options.top_k",
                               "options.top_k must be a non-negative integer");
                goto fail;
            }
            out->gp.top_k = (int)v;
        }
        const TriPiJson *jtp = tripi_json_get(jopts, "top_p");
        if (jtp && jtp->type != TRIPI_JSON_NULL) {
            double v = 0.0;
            if (!compat_json_f64(jtp, &v) || v <= 0.0 || v > 1.0) {
                compat_set_err(err, 400, "invalid_value", "options.top_p",
                               "options.top_p must be a finite number in (0.0, 1.0]");
                goto fail;
            }
            out->gp.top_p = (float)v;
        }
        const TriPiJson *jrp = tripi_json_get(jopts, "repeat_penalty");
        if (jrp && jrp->type != TRIPI_JSON_NULL) {
            double v = 0.0;
            if (!compat_json_f64(jrp, &v) || v < 0.0) {
                compat_set_err(err, 400, "invalid_value", "options.repeat_penalty",
                               "options.repeat_penalty must be a finite number >= 0");
                goto fail;
            }
            out->gp.repeat_penalty = (float)v;
        }
        const TriPiJson *jseed = tripi_json_get(jopts, "seed");
        if (jseed && jseed->type != TRIPI_JSON_NULL) {
            int64_t sd = 0;
            uint64_t u = 0ULL;
            if (compat_json_i64(jseed, &sd)) {
                if (sd >= 0) out->gp.seed = (uint64_t)sd;
                else if (sd != -1) {
                    compat_set_err(err, 400, "invalid_value", "options.seed",
                                   "options.seed must be >= 0 or -1 (default)");
                    goto fail;
                }
            } else if (compat_json_u64(jseed, &u)) {
                out->gp.seed = u;
            } else {
                compat_set_err(err, 400, "invalid_value", "options.seed",
                               "options.seed must be an integer");
                goto fail;
            }
        }
        const TriPiJson *jnp = tripi_json_get(jopts, "num_predict");
        if (jnp && jnp->type != TRIPI_JSON_NULL) {
            int64_t np = 0;
            if (!compat_json_i64(jnp, &np) || np < -2 || np > INT32_MAX - 64) {
                compat_set_err(err, 400, "invalid_value", "options.num_predict",
                               "options.num_predict must be >= -2");
                goto fail;
            }
            if (np == -1 || np == -2) out->gp.max_new = model_tmax;
            else                      out->gp.max_new = (int)np;
        }
        const TriPiJson *jnc = tripi_json_get(jopts, "num_ctx");
        if (jnc && jnc->type != TRIPI_JSON_NULL) {
            int64_t nc = 0;
            if (!compat_json_i64(jnc, &nc) || nc < 1) {
                compat_set_err(err, 400, "invalid_value", "options.num_ctx",
                               "options.num_ctx must be an integer >= 1");
                goto fail;
            }
            if (nc < out->gp.max_new) out->gp.max_new = (int)nc;
        }

        /* E4 extended sampler options in Ollama `options` */
        const TriPiJson *jminp = tripi_json_get(jopts, "min_p");
        if (jminp && jminp->type != TRIPI_JSON_NULL) {
            double v = 0.0;
            if (!compat_json_f64(jminp, &v) || v < 0.0 || v > 1.0) {
                compat_set_err(err, 400, "invalid_value", "options.min_p",
                               "options.min_p must be a finite number in [0.0, 1.0]");
                goto fail;
            }
            out->opts.min_p = (float)v;
        }
        const TriPiJson *jtypp = tripi_json_get(jopts, "typical_p");
        if (jtypp && jtypp->type != TRIPI_JSON_NULL) {
            double v = 0.0;
            if (!compat_json_f64(jtypp, &v) || v <= 0.0 || v > 1.0) {
                compat_set_err(err, 400, "invalid_value", "options.typical_p",
                               "options.typical_p must be a finite number in (0.0, 1.0]");
                goto fail;
            }
            out->opts.typical_p = (v < 1.0) ? (float)v : 0.0f;
        }
        const TriPiJson *jpp = tripi_json_get(jopts, "presence_penalty");
        if (jpp && jpp->type != TRIPI_JSON_NULL) {
            double v = 0.0;
            if (!compat_json_f64(jpp, &v) || v < -2.0 || v > 2.0) {
                compat_set_err(err, 400, "invalid_value", "options.presence_penalty",
                               "options.presence_penalty must be a finite number in [-2.0, 2.0]");
                goto fail;
            }
            out->opts.presence_penalty = (float)v;
        }
        const TriPiJson *jfp = tripi_json_get(jopts, "frequency_penalty");
        if (jfp && jfp->type != TRIPI_JSON_NULL) {
            double v = 0.0;
            if (!compat_json_f64(jfp, &v) || v < -2.0 || v > 2.0) {
                compat_set_err(err, 400, "invalid_value", "options.frequency_penalty",
                               "options.frequency_penalty must be a finite number in [-2.0, 2.0]");
                goto fail;
            }
            out->opts.frequency_penalty = (float)v;
        }

        /* Ollama penalty window: supports `penalty_window` and Ollama native `repeat_last_n` */
        const TriPiJson *jpw  = tripi_json_get(jopts, "penalty_window");
        const TriPiJson *jrln = tripi_json_get(jopts, "repeat_last_n");
        int32_t eff_pw = -1;
        if (jpw && jpw->type != TRIPI_JSON_NULL) {
            int64_t w = 0;
            if (!compat_json_i64(jpw, &w) || w < 0 || w > TRIPI_REQ_OPTS_MAX_PENALTY_WINDOW) {
                compat_set_err(err, 400, "invalid_value", "options.penalty_window",
                               "options.penalty_window must be in [0, %d]",
                               TRIPI_REQ_OPTS_MAX_PENALTY_WINDOW);
                goto fail;
            }
            eff_pw = (int32_t)w;
        }
        if (jrln && jrln->type != TRIPI_JSON_NULL) {
            int64_t w = 0;
            if (!compat_json_i64(jrln, &w) || w < -1 || w > TRIPI_REQ_OPTS_MAX_PENALTY_WINDOW) {
                compat_set_err(err, 400, "invalid_value", "options.repeat_last_n",
                               "options.repeat_last_n must be -1 or in [0, %d]",
                               TRIPI_REQ_OPTS_MAX_PENALTY_WINDOW);
                goto fail;
            }
            int32_t mapped = (w == -1)
                           ? ((model_tmax <= TRIPI_REQ_OPTS_MAX_PENALTY_WINDOW)
                                  ? model_tmax : TRIPI_REQ_OPTS_MAX_PENALTY_WINDOW)
                           : (int32_t)w;
            if (eff_pw >= 0 && eff_pw != mapped) {
                compat_set_err(err, 400, "invalid_value", "options.repeat_last_n",
                               "conflicting options.penalty_window and options.repeat_last_n");
                goto fail;
            }
            eff_pw = mapped;
        }
        if (eff_pw >= 0) out->opts.penalty_window = eff_pw;

        if (compat_parse_logit_bias_obj(tripi_json_get(jopts, "logit_bias"), vocab_opt,
                                        &out->opts, err) != 0) {
            goto fail;
        }

        /* Optional logprobs in Ollama options (cross-level validated after top-level body below) */
        const TriPiJson *jlp = tripi_json_get(jopts, "logprobs");
        if (jlp && jlp->type != TRIPI_JSON_NULL) {
            if (jlp->type != TRIPI_JSON_BOOL) {
                compat_set_err(err, 400, "invalid_value", "options.logprobs",
                               "options.logprobs must be a boolean");
                goto fail;
            }
            out->opts.logprobs = jlp->v.b;
        }
        const TriPiJson *jtlp = tripi_json_get(jopts, "top_logprobs");
        if (jtlp && jtlp->type != TRIPI_JSON_NULL) {
            int64_t nt = 0;
            if (!compat_json_i64(jtlp, &nt) || nt < 0 || nt > TRIPI_REQ_OPTS_MAX_TOP_LOGPROBS) {
                compat_set_err(err, 400, "invalid_value", "options.top_logprobs",
                               "options.top_logprobs must be an integer in [0, %d]",
                               TRIPI_REQ_OPTS_MAX_TOP_LOGPROBS);
                goto fail;
            }
            out->opts.top_logprobs = (int32_t)nt;
            saw_top_lp = true;
            top_lp_param = "options.top_logprobs";
        }

        /* X2 advanced controls in Ollama `options` (merged with top-level body before finalizing) */
        if (compat_parse_x2_fields_pass(jopts, &out->opts, &x2_st, err) != 0) goto fail;

        /* Per-request speculation controls in Ollama `options` */
        if (compat_parse_policy_field(jopts, "mtp_policy", &out->gp.mtp_policy, &out->gp.use_mtp, &exp_mtp, err) != 0) goto fail;
        if (compat_parse_policy_field(jopts, "pld_policy", &out->gp.pld_policy, &out->gp.use_pld, &exp_pld, err) != 0) goto fail;
        if (compat_parse_policy_field(jopts, "drafter_policy", &out->gp.drafter_policy, &out->gp.use_drafter, &exp_dr, err) != 0) goto fail;
        if (compat_parse_policy_field(jopts, "eagle3_policy", &out->gp.eagle3_policy, &out->gp.use_eagle3, &exp_e3, err) != 0) goto fail;
        if (compat_parse_spec_prefill_field(jopts, out, err) != 0) goto fail;

        /* Collect Ollama options.stop for E5 grammar stop validation */
        const TriPiJson *jstop = tripi_json_get(jopts, "stop");
        if (jstop && jstop->type != TRIPI_JSON_NULL) {
            if (jstop->type == TRIPI_JSON_STRING) {
                const char *ss = NULL;
                size_t sl = 0u;
                if (!compat_json_str_clean(jstop, &ss, &sl)) {
                    compat_set_err(err, 400, "invalid_value", "options.stop",
                                   "options.stop must not contain NUL bytes");
                    goto fail;
                }
                if (n_all_stops < (int)(sizeof(all_stops) / sizeof(all_stops[0]))) {
                    all_stops[n_all_stops++] = ss;
                }
            } else if (jstop->type == TRIPI_JSON_ARRAY) {
                for (size_t i = 0u; i < jstop->v.arr.len; i++) {
                    const TriPiJson *it = jstop->v.arr.items[i];
                    if (!it || it->type == TRIPI_JSON_NULL) continue;
                    const char *ss = NULL;
                    size_t sl = 0u;
                    if (!compat_json_str_clean(it, &ss, &sl)) {
                        compat_set_err(err, 400, "invalid_value", "options.stop",
                                       "options.stop elements must be strings without NUL bytes");
                        goto fail;
                    }
                    if (n_all_stops < (int)(sizeof(all_stops) / sizeof(all_stops[0]))) {
                        all_stops[n_all_stops++] = ss;
                    }
                }
            } else {
                compat_set_err(err, 400, "invalid_value", "options.stop",
                               "options.stop must be a string or array of strings");
                goto fail;
            }
        }
    }

    /* Also accept top-level X2 controls, speculation controls, and logprobs on Ollama body */
    if (compat_parse_x2_fields_pass(body, &out->opts, &x2_st, err) != 0) goto fail;
    if (compat_finalize_x2_fields(&out->opts, &x2_st, err) != 0) goto fail;

    bool top_mtp = false, top_pld = false, top_dr = false, top_e3 = false;
    if (compat_parse_policy_field(body, "mtp_policy", &out->gp.mtp_policy, &out->gp.use_mtp, &top_mtp, err) != 0) goto fail;
    if (compat_parse_policy_field(body, "pld_policy", &out->gp.pld_policy, &out->gp.use_pld, &top_pld, err) != 0) goto fail;
    if (compat_parse_policy_field(body, "drafter_policy", &out->gp.drafter_policy, &out->gp.use_drafter, &top_dr, err) != 0) goto fail;
    if (compat_parse_policy_field(body, "eagle3_policy", &out->gp.eagle3_policy, &out->gp.use_eagle3, &top_e3, err) != 0) goto fail;
    exp_mtp = exp_mtp || top_mtp;
    exp_pld = exp_pld || top_pld;
    exp_dr  = exp_dr  || top_dr;
    exp_e3  = exp_e3  || top_e3;
    if (compat_parse_spec_prefill_field(body, out, err) != 0) goto fail;

    const TriPiJson *jtop_lp = tripi_json_get(body, "logprobs");
    if (jtop_lp && jtop_lp->type != TRIPI_JSON_NULL) {
        if (jtop_lp->type != TRIPI_JSON_BOOL) {
            compat_set_err(err, 400, "invalid_value", "logprobs", "logprobs must be a boolean");
            goto fail;
        }
        out->opts.logprobs = jtop_lp->v.b;
    }
    const TriPiJson *jtop_tlp = tripi_json_get(body, "top_logprobs");
    if (jtop_tlp && jtop_tlp->type != TRIPI_JSON_NULL) {
        int64_t nt = 0;
        if (!compat_json_i64(jtop_tlp, &nt) || nt < 0 || nt > TRIPI_REQ_OPTS_MAX_TOP_LOGPROBS) {
            compat_set_err(err, 400, "invalid_value", "top_logprobs",
                           "top_logprobs must be an integer in [0, %d]",
                           TRIPI_REQ_OPTS_MAX_TOP_LOGPROBS);
            goto fail;
        }
        out->opts.top_logprobs = (int32_t)nt;
        saw_top_lp = true;
        top_lp_param = "top_logprobs";
    }
    if (saw_top_lp && !out->opts.logprobs) {
        compat_set_err(err, 400, "invalid_value", top_lp_param,
                       "%s requires logprobs=true", top_lp_param);
        goto fail;
    }

    /* Ollama `format`: "json" -> strict json object, or JSON Schema object -> strict json_schema */
    const TriPiJson *jfmt = tripi_json_get(body, "format");
    if (jfmt && jfmt->type != TRIPI_JSON_NULL) {
        if (jfmt->type == TRIPI_JSON_STRING) {
            const char *fs = NULL;
            size_t fl = 0u;
            if (!compat_json_str_clean(jfmt, &fs, &fl)) {
                compat_set_err(err, 400, "invalid_value", "format",
                               "format must not contain embedded NUL bytes");
                goto fail;
            }
            if (fl > 0u) {
                if (strcmp(fs, "json") == 0) {
                    static const char k_obj[] = "{\"type\":\"object\"}";
                    if (tripi_req_opts_set_constraint(&out->opts, TRIPI_CONSTRAINT_JSON_SCHEMA,
                                                      k_obj, sizeof(k_obj) - 1u, true) != 0) {
                        compat_set_err(err, 500, "internal_error", "format",
                                       "failed to attach Ollama json constraint");
                        goto fail;
                    }
                    out->constraint_origin = TRIPI_COMPAT_CONSTRAINT_OLLAMA_FORMAT_JSON;
                } else {
                    compat_set_err(err, 400, "invalid_value", "format",
                                   "format must be \"json\" or a JSON Schema object");
                    goto fail;
                }
            }
        } else if (jfmt->type == TRIPI_JSON_OBJECT) {
            TriPiJsonBuf sjb;
            tripi_jb_init(&sjb, 256u);
            if (!sjb.buf) {
                compat_set_err(err, 500, "internal_error", "format",
                               "out of memory serializing Ollama format schema");
                goto fail;
            }
            tripi_jb_json(&sjb, jfmt);
            int crc = tripi_req_opts_set_constraint(&out->opts, TRIPI_CONSTRAINT_JSON_SCHEMA,
                                                    sjb.buf, sjb.len, true);
            tripi_jb_free(&sjb);
            if (crc != 0) {
                compat_set_err(err, 400, "invalid_value", "format",
                               "Ollama format schema exceeds size limit");
                goto fail;
            }
            out->constraint_origin = TRIPI_COMPAT_CONSTRAINT_OLLAMA_FORMAT_SCHEMA;
        } else {
            compat_set_err(err, 400, "invalid_value", "format",
                           "format must be \"json\" or a JSON Schema object");
            goto fail;
        }
    }

    if (compat_parse_explicit_grammar_regex(body, out, err) != 0) goto fail;
    if (compat_maybe_apply_strict_tools(body, is_chat, out, err) != 0) goto fail;

    if (tripi_gen_compat_validate_request(model_info_opt, &out->gp, &out->opts,
                                          exp_mtp, exp_pld, exp_dr, exp_e3,
                                          all_stops, n_all_stops, out, err) != 0) {
        goto fail;
    }

    return 0;

fail:
    tripi_gen_compat_result_free(out);
    return -1;
}

/* ============================================================================
 * 5. Shared OpenAI Logprobs Collector & JSON Formatter (Non-Stream + Stream)
 * ============================================================================ */

static char *compat_dup_bytes(const char *s, size_t n) {
    char *p = (char *)malloc(n + 1u);
    if (!p) return NULL;
    if (n > 0u && s) memcpy(p, s, n);
    p[n] = '\0';
    return p;
}

void tripi_openai_logprobs_init(TriPiOpenAiLogprobsBuf *buf) {
    if (!buf) return;
    memset(buf, 0, sizeof(*buf));
}

void tripi_openai_logprobs_clear(TriPiOpenAiLogprobsBuf *buf) {
    if (!buf) return;
    for (size_t i = 0u; i < buf->count; i++) {
        free(buf->items[i].bytes);
        for (int32_t k = 0; k < buf->items[i].n_top_logprobs; k++) {
            free(buf->items[i].top_logprobs[k].bytes);
        }
        free(buf->items[i].top_logprobs);
    }
    buf->count = 0u;
    buf->oom   = false;
}

void tripi_openai_logprobs_free(TriPiOpenAiLogprobsBuf *buf) {
    if (!buf) return;
    tripi_openai_logprobs_clear(buf);
    free(buf->items);
    memset(buf, 0, sizeof(*buf));
}

int tripi_openai_logprobs_push(TriPiOpenAiLogprobsBuf *buf, const TriPiTokenLogprob *entry) {
    if (!buf || !entry) return -1;
    if (buf->oom) return -1;
    if (buf->count >= buf->cap) {
        size_t ncap = (buf->cap > 0u) ? (buf->cap * 2u) : 64u;
        if (ncap < buf->cap) { buf->oom = true; return -1; }
        TriPiOpenAiLogprobEntry *nb = (TriPiOpenAiLogprobEntry *)realloc(
            buf->items, ncap * sizeof(TriPiOpenAiLogprobEntry));
        if (!nb) { buf->oom = true; return -1; }
        buf->items = nb;
        buf->cap   = ncap;
    }

    TriPiOpenAiLogprobEntry *dst = &buf->items[buf->count];
    memset(dst, 0, sizeof(*dst));
    dst->token_id  = entry->token_id;
    dst->len       = entry->utf8_len;
    dst->bytes     = compat_dup_bytes(entry->utf8_bytes, entry->utf8_len);
    if (!dst->bytes) { buf->oom = true; return -1; }
    dst->logprob   = entry->logprob;
    dst->draw_prob = entry->draw_prob;

    int32_t na = entry->n_top_alternatives;
    if (na > TRIPI_REQ_OPTS_MAX_TOP_LOGPROBS) na = TRIPI_REQ_OPTS_MAX_TOP_LOGPROBS;
    if (na > 0 && entry->top_alternatives) {
        dst->top_logprobs = (TriPiOpenAiLogprobAlt *)calloc((size_t)na, sizeof(TriPiOpenAiLogprobAlt));
        if (!dst->top_logprobs) {
            free(dst->bytes);
            memset(dst, 0, sizeof(*dst));
            buf->oom = true;
            return -1;
        }
        dst->n_top_logprobs = na;
        for (int32_t k = 0; k < na; k++) {
            dst->top_logprobs[k].token_id = entry->top_alternatives[k].token_id;
            dst->top_logprobs[k].logprob  = entry->top_alternatives[k].logprob;
            dst->top_logprobs[k].len      = entry->top_alternatives[k].utf8_len;
            dst->top_logprobs[k].bytes    = compat_dup_bytes(entry->top_alternatives[k].utf8_bytes,
                                                             entry->top_alternatives[k].utf8_len);
            if (!dst->top_logprobs[k].bytes) {
                for (int32_t j = 0; j < k; j++) free(dst->top_logprobs[j].bytes);
                free(dst->top_logprobs);
                free(dst->bytes);
                memset(dst, 0, sizeof(*dst));
                buf->oom = true;
                return -1;
            }
        }
    }

    buf->count++;
    return 0;
}

int tripi_openai_logprobs_sink_cb(const TriPiTokenLogprob *entry, void *user) {
    TriPiOpenAiLogprobsBuf *buf = (TriPiOpenAiLogprobsBuf *)user;
    if (!buf || !entry) return 0;
    return (tripi_openai_logprobs_push(buf, entry) == 0) ? 0 : 1;
}

size_t tripi_openai_logprobs_trim_trailing_bytes(TriPiOpenAiLogprobsBuf *buf, size_t n_bytes) {
    if (!buf || n_bytes == 0u || buf->count == 0u) return 0u;
    size_t stripped = 0u;
    while (n_bytes > 0u && buf->count > 0u) {
        TriPiOpenAiLogprobEntry *last = &buf->items[buf->count - 1u];
        if (last->len <= n_bytes) {
            n_bytes  -= last->len;
            stripped += last->len;
            free(last->bytes);
            for (int32_t k = 0; k < last->n_top_logprobs; k++) {
                free(last->top_logprobs[k].bytes);
            }
            free(last->top_logprobs);
            memset(last, 0, sizeof(*last));
            buf->count--;
        } else {
            last->len -= n_bytes;
            if (last->bytes) last->bytes[last->len] = '\0';
            stripped += n_bytes;
            n_bytes = 0u;
        }
    }
    return stripped;
}

/* Emit a valid RFC-8259 UTF-8 JSON string from possibly partial raw token bytes
 * (valid UTF-8 runs are emitted verbatim; orphan/invalid UTF-8 bytes become U+FFFD). */
static void compat_jb_utf8_safe_str(TriPiJsonBuf *jb, const char *raw, size_t len) {
    if (!raw || len == 0u) {
        tripi_jb_puts(jb, "\"\"");
        return;
    }
    /* Fast path: check if entire buffer is already valid UTF-8 */
    char stack_buf[256];
    char *san = stack_buf;
    size_t cap = sizeof(stack_buf);
    size_t slen = 0u;
    char *heap_buf = NULL;

    size_t max_out = len * 3u + 1u;
    if (max_out > cap) {
        heap_buf = (char *)malloc(max_out);
        if (!heap_buf) {
            tripi_jb_str(jb, raw, len);
            return;
        }
        san = heap_buf;
    }

    const uint8_t *u = (const uint8_t *)raw;
    size_t i = 0u;
    while (i < len) {
        uint8_t b0 = u[i];
        if (b0 < 0x80u) {
            san[slen++] = (char)b0;
            i += 1u;
        } else if (b0 >= 0xC2u && b0 <= 0xDFu && i + 1u < len &&
                   (u[i + 1u] & 0xC0u) == 0x80u) {
            san[slen++] = (char)u[i];
            san[slen++] = (char)u[i + 1u];
            i += 2u;
        } else if (b0 >= 0xE0u && b0 <= 0xEFu && i + 2u < len &&
                   (u[i + 1u] & 0xC0u) == 0x80u && (u[i + 2u] & 0xC0u) == 0x80u &&
                   !(b0 == 0xE0u && u[i + 1u] < 0xA0u) &&
                   !(b0 == 0xEDu && u[i + 1u] >= 0xA0u)) {
            san[slen++] = (char)u[i];
            san[slen++] = (char)u[i + 1u];
            san[slen++] = (char)u[i + 2u];
            i += 3u;
        } else if (b0 >= 0xF0u && b0 <= 0xF4u && i + 3u < len &&
                   (u[i + 1u] & 0xC0u) == 0x80u && (u[i + 2u] & 0xC0u) == 0x80u &&
                   (u[i + 3u] & 0xC0u) == 0x80u &&
                   !(b0 == 0xF0u && u[i + 1u] < 0x90u) &&
                   !(b0 == 0xF4u && u[i + 1u] >= 0x90u)) {
            san[slen++] = (char)u[i];
            san[slen++] = (char)u[i + 1u];
            san[slen++] = (char)u[i + 2u];
            san[slen++] = (char)u[i + 3u];
            i += 4u;
        } else {
            /* Invalid / partial UTF-8 byte -> U+FFFD (EF BF BD) in `token`; raw byte preserved in `bytes[]` */
            san[slen++] = (char)0xEFu;
            san[slen++] = (char)0xBFu;
            san[slen++] = (char)0xBDu;
            i += 1u;
        }
    }
    san[slen] = '\0';
    tripi_jb_str(jb, san, slen);
    free(heap_buf);
}

static void compat_jb_bytes_arr(TriPiJsonBuf *jb, const char *raw, size_t len) {
    tripi_jb_putc(jb, '[');
    for (size_t i = 0u; i < len; i++) {
        if (i > 0u) tripi_jb_putc(jb, ',');
        tripi_jb_printf(jb, "%u", (unsigned)(uint8_t)raw[i]);
    }
    tripi_jb_putc(jb, ']');
}

static void compat_jb_f32_or_null(TriPiJsonBuf *jb, float v) {
    if (isfinite(v)) tripi_jb_printf(jb, "%.6f", (double)v);
    else             tripi_jb_puts(jb, "null");
}

void tripi_openai_logprobs_format_entry_json(TriPiJsonBuf *jb, const TriPiTokenLogprob *entry) {
    if (!jb || !entry) return;
    const char *raw = entry->utf8_bytes ? entry->utf8_bytes : "";
    tripi_jb_puts(jb, "{\"token\":");
    compat_jb_utf8_safe_str(jb, raw, entry->utf8_len);
    tripi_jb_puts(jb, ",\"logprob\":");
    compat_jb_f32_or_null(jb, entry->logprob);
    tripi_jb_puts(jb, ",\"bytes\":");
    compat_jb_bytes_arr(jb, raw, entry->utf8_len);
    tripi_jb_puts(jb, ",\"top_logprobs\":[");
    int32_t na = entry->n_top_alternatives;
    if (na > TRIPI_REQ_OPTS_MAX_TOP_LOGPROBS) na = TRIPI_REQ_OPTS_MAX_TOP_LOGPROBS;
    for (int32_t k = 0; k < na && entry->top_alternatives; k++) {
        const TriPiLogprobAltInfo *alt = &entry->top_alternatives[k];
        const char *araw = alt->utf8_bytes ? alt->utf8_bytes : "";
        if (k > 0) tripi_jb_putc(jb, ',');
        tripi_jb_puts(jb, "{\"token\":");
        compat_jb_utf8_safe_str(jb, araw, alt->utf8_len);
        tripi_jb_puts(jb, ",\"logprob\":");
        compat_jb_f32_or_null(jb, alt->logprob);
        tripi_jb_puts(jb, ",\"bytes\":");
        compat_jb_bytes_arr(jb, araw, alt->utf8_len);
        tripi_jb_putc(jb, '}');
    }
    tripi_jb_puts(jb, "]}");
}

static void compat_format_owned_entry(TriPiJsonBuf *jb, const TriPiOpenAiLogprobEntry *e) {
    TriPiLogprobAltInfo alts[TRIPI_REQ_OPTS_MAX_TOP_LOGPROBS];
    int32_t na = e->n_top_logprobs;
    if (na > TRIPI_REQ_OPTS_MAX_TOP_LOGPROBS) na = TRIPI_REQ_OPTS_MAX_TOP_LOGPROBS;
    for (int32_t k = 0; k < na; k++) {
        alts[k].token_id   = e->top_logprobs[k].token_id;
        alts[k].utf8_bytes = e->top_logprobs[k].bytes;
        alts[k].utf8_len   = e->top_logprobs[k].len;
        alts[k].logprob    = e->top_logprobs[k].logprob;
    }
    TriPiTokenLogprob view;
    memset(&view, 0, sizeof(view));
    view.token_id           = e->token_id;
    view.utf8_bytes         = e->bytes;
    view.utf8_len           = e->len;
    view.logprob            = e->logprob;
    view.draw_prob          = e->draw_prob;
    view.top_alternatives   = (na > 0) ? alts : NULL;
    view.n_top_alternatives = na;
    tripi_openai_logprobs_format_entry_json(jb, &view);
}

void tripi_openai_logprobs_format_nonstream(TriPiJsonBuf *jb, const TriPiOpenAiLogprobsBuf *buf) {
    if (!jb) return;
    tripi_jb_puts(jb, "{\"content\":[");
    if (buf) {
        for (size_t i = 0u; i < buf->count; i++) {
            if (i > 0u) tripi_jb_putc(jb, ',');
            compat_format_owned_entry(jb, &buf->items[i]);
        }
    }
    tripi_jb_puts(jb, "]}");
}

void tripi_openai_logprobs_format_stream_chunk(TriPiJsonBuf *jb,
                                               const TriPiTokenLogprob *entries,
                                               size_t n_entries) {
    if (!jb) return;
    if (!entries || n_entries == 0u) {
        tripi_jb_puts(jb, "null");
        return;
    }
    tripi_jb_puts(jb, "{\"content\":[");
    for (size_t i = 0u; i < n_entries; i++) {
        if (i > 0u) tripi_jb_putc(jb, ',');
        tripi_openai_logprobs_format_entry_json(jb, &entries[i]);
    }
    tripi_jb_puts(jb, "]}");
}

void tripi_openai_logprobs_format_stream_slice(TriPiJsonBuf *jb,
                                               const TriPiOpenAiLogprobsBuf *buf,
                                               size_t start_idx,
                                               size_t count) {
    if (!jb) return;
    if (!buf || count == 0u || start_idx >= buf->count) {
        tripi_jb_puts(jb, "null");
        return;
    }
    size_t end_idx = start_idx + count;
    if (end_idx > buf->count) end_idx = buf->count;
    tripi_jb_puts(jb, "{\"content\":[");
    for (size_t i = start_idx; i < end_idx; i++) {
        if (i > start_idx) tripi_jb_putc(jb, ',');
        compat_format_owned_entry(jb, &buf->items[i]);
    }
    tripi_jb_puts(jb, "]}");
}

/* ============================================================================
 * 6. Programmatic Capability Matrix (CLI, C ABI, OpenAI, Ollama x Families)
 * ============================================================================ */

size_t tripi_gen_compat_matrix_json(char *out, size_t out_cap) {
    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 4096u);
    if (!jb.buf) {
        if (out && out_cap > 0u) out[0] = '\0';
        return 0u;
    }

    tripi_jb_puts(&jb,
        "{\"schema_version\":\"tripi-gen-compat-v1\","
        "\"logprob_scoring_policy\":\"unit_temp_post_mask_transform_pre_truncation\","
        "\"surfaces\":{"
          "\"cli\":{"
            "\"temperature\":true,\"top_k\":true,\"top_p\":true,\"min_p\":true,\"typical_p\":true,"
            "\"repeat_penalty\":true,\"presence_penalty\":true,\"frequency_penalty\":true,"
            "\"penalty_window\":true,\"logit_bias\":true,\"logprobs\":true,\"top_logprobs\":true,"
            "\"dry\":true,\"xtc\":true,\"mirostat_v2\":true,"
            "\"json_schema_strict\":true,\"grammar_gbnf\":true,\"regex\":true,"
            "\"strict_tool_args\":false,\"jinja_template\":true,"
            "\"spec_controls\":[\"mtp_policy\",\"pld_policy\",\"drafter_policy\",\"eagle3_policy\",\"spec_prefill_policy\"]"
          "},"
          "\"c_abi\":{"
            "\"abi_version\":\"1.3\","
            "\"temperature\":true,\"top_k\":true,\"top_p\":true,\"min_p\":true,\"typical_p\":true,"
            "\"repeat_penalty\":true,\"presence_penalty\":true,\"frequency_penalty\":true,"
            "\"penalty_window\":true,\"logit_bias\":true,\"logprobs\":true,\"top_logprobs\":true,"
            "\"dry\":false,\"xtc\":false,\"mirostat_v2\":false,"
            "\"json_schema_strict\":false,\"grammar_gbnf\":false,\"regex\":false,"
            "\"strict_tool_args\":false,\"jinja_template\":false,"
            "\"spec_controls\":[\"mtp_policy\",\"pld_policy\",\"drafter_policy\",\"eagle3_policy\"]"
          "},"
          "\"openai\":{"
            "\"endpoints\":[\"/v1/chat/completions\",\"/v1/completions\"],"
            "\"temperature\":true,\"top_k\":true,\"top_p\":true,\"min_p\":true,\"typical_p\":true,"
            "\"repeat_penalty\":true,\"presence_penalty\":true,\"frequency_penalty\":true,"
            "\"penalty_window\":true,\"logit_bias\":true,\"logprobs\":true,\"top_logprobs\":true,"
            "\"dry\":true,\"xtc\":true,\"mirostat_v2\":true,"
            "\"json_object_strict\":true,\"json_schema_strict\":true,\"json_schema_prompt_only\":true,"
            "\"grammar_gbnf\":true,\"regex\":true,\"strict_tool_args\":true,\"jinja_template\":true,"
            "\"spec_controls\":[\"mtp_policy\",\"pld_policy\",\"drafter_policy\",\"eagle3_policy\",\"spec_prefill_policy\"],"
            "\"rejected_unsupported\":[\"n!=1\",\"modalities\",\"audio\",\"prediction\",\"best_of\",\"echo=true\",\"suffix\"]"
          "},"
          "\"ollama\":{"
            "\"endpoints\":[\"/api/chat\",\"/api/generate\"],"
            "\"temperature\":true,\"top_k\":true,\"top_p\":true,\"min_p\":true,\"typical_p\":true,"
            "\"repeat_penalty\":true,\"presence_penalty\":true,\"frequency_penalty\":true,"
            "\"penalty_window\":true,\"repeat_last_n\":true,\"logit_bias\":true,\"logprobs\":true,\"top_logprobs\":true,"
            "\"dry\":true,\"xtc\":true,\"mirostat_v2\":true,"
            "\"format_json_strict\":true,\"format_schema_strict\":true,"
            "\"grammar_gbnf\":true,\"regex\":true,\"strict_tool_args\":true,\"jinja_template\":true,"
            "\"spec_controls\":[\"mtp_policy\",\"pld_policy\",\"drafter_policy\",\"eagle3_policy\",\"spec_prefill_policy\"]"
          "}"
        "},"
        "\"families\":[");

    static const struct {
        TriPiModelFamily family;
        const char      *arch;
    } k_fams[] = {
        { TRIPI_FAMILY_DENSE,      "dense"          },
        { TRIPI_FAMILY_MOE,        "qwen35moe"      },
        { TRIPI_FAMILY_QWEN4,      "qwen4exp"       },
        { TRIPI_FAMILY_GPTOSS,     "gpt-oss"        },
        { TRIPI_FAMILY_GEMMA4,     "gemma4"         },
        { TRIPI_FAMILY_FLUNG,      "flung"          },
        { TRIPI_FAMILY_PIXELLM,    "pixellm"        },
        { TRIPI_FAMILY_NEMOTRON_H, "nemotron_h_moe" },
    };

    for (size_t i = 0u; i < sizeof(k_fams) / sizeof(k_fams[0]); i++) {
        TriPiEngineInfo ei;
        memset(&ei, 0, sizeof(ei));
        ei.family = k_fams[i].family;
        snprintf(ei.arch, sizeof(ei.arch), "%s", k_fams[i].arch);
        ei.has_fused_topk = (k_fams[i].family == TRIPI_FAMILY_GEMMA4);
        ei.has_mtp        = (k_fams[i].family == TRIPI_FAMILY_MOE || k_fams[i].family == TRIPI_FAMILY_QWEN4);
        ei.has_eagle3     = (k_fams[i].family == TRIPI_FAMILY_GPTOSS);
        ei.has_drafter    = (k_fams[i].family == TRIPI_FAMILY_MOE ||
                             k_fams[i].family == TRIPI_FAMILY_QWEN4 ||
                             k_fams[i].family == TRIPI_FAMILY_GEMMA4);
        ei.can_batch      = (k_fams[i].family == TRIPI_FAMILY_MOE ||
                             k_fams[i].family == TRIPI_FAMILY_QWEN4 ||
                             k_fams[i].family == TRIPI_FAMILY_GEMMA4 ||
                             k_fams[i].family == TRIPI_FAMILY_PIXELLM);
        TriPiFamilyPhaseCaps caps;
        tripi_head_select_query_caps(&ei, NULL, &caps);

        if (i > 0u) tripi_jb_putc(&jb, ',');
        tripi_jb_puts(&jb, "{\"family\":");
        tripi_jb_cstr(&jb, caps.family_name);
        tripi_jb_puts(&jb, ",\"arch_profile\":");
        tripi_jb_cstr(&jb, caps.arch_profile);
        tripi_jb_printf(&jb,
            ",\"full_logits\":%s,\"pre_rank_transforms\":%s,\"strict_mask\":%s,\"logprobs\":%s"
            ",\"advanced_samplers\":%s,\"native_257_logits\":%s,\"max_batch_cap\":%d"
            ",\"spec_routes\":[",
            ((caps.phase_caps & TRIPI_HPC_FULL_LOGITS) != 0ULL) ? "true" : "false",
            caps.supports_pre_rank_transforms ? "true" : "false",
            caps.supports_strict_mask ? "true" : "false",
            caps.supports_logprobs ? "true" : "false",
            caps.supports_pre_rank_transforms ? "true" : "false",
            ((caps.phase_caps & TRIPI_HPC_NATIVE_257_LOGITS) != 0ULL) ? "true" : "false",
            caps.max_batch_cap);

        static const struct { uint32_t bit; const char *name; } k_routes[] = {
            { TRIPI_SPEC_ROUTE_MTP,              "mtp"              },
            { TRIPI_SPEC_ROUTE_PLD,              "pld"              },
            { TRIPI_SPEC_ROUTE_PLD_HINTS,        "pld_hints"        },
            { TRIPI_SPEC_ROUTE_DFLASH,           "dflash"           },
            { TRIPI_SPEC_ROUTE_EXT_DRAFTER,      "ext_drafter"      },
            { TRIPI_SPEC_ROUTE_EAGLE3,           "eagle3"           },
            { TRIPI_SPEC_ROUTE_SOLOSPEC,         "solospec"         },
            { TRIPI_SPEC_ROUTE_ZAYA,             "zaya"             },
            { TRIPI_SPEC_ROUTE_PENALIZED_VERIFY, "penalized_verify" },
            { TRIPI_SPEC_ROUTE_HANDOFF,          "handoff"          },
            { TRIPI_SPEC_ROUTE_BATCHED_VERIFY,   "batched_verify"   },
        };
        bool first_r = true;
        for (size_t ri = 0u; ri < sizeof(k_routes) / sizeof(k_routes[0]); ri++) {
            if ((caps.family_spec_routes & k_routes[ri].bit) != 0u) {
                if (!first_r) tripi_jb_putc(&jb, ',');
                tripi_jb_cstr(&jb, k_routes[ri].name);
                first_r = false;
            }
        }
        tripi_jb_puts(&jb, "]}");
    }

    tripi_jb_puts(&jb, "]}");

    size_t req = jb.len;
    if (out && out_cap > 0u) {
        size_t copy_n = (req < out_cap - 1u) ? req : (out_cap - 1u);
        if (copy_n > 0u) memcpy(out, jb.buf, copy_n);
        out[copy_n] = '\0';
    }
    tripi_jb_free(&jb);
    return req;
}

/* ============================================================================
 * 7. H3 Fallback & Grammar Mask Cost Metrics Bridge
 * ============================================================================ */

static pthread_mutex_t g_compat_metrics_mu = PTHREAD_MUTEX_INITIALIZER;
static TriPiGenCompatMetricSummary g_compat_metrics = {0};

TriPiMetricsSpecBypassReason tripi_gen_compat_map_bypass_to_h3(TriPiSpecBypassReason r) {
    switch (r) {
        case TRIPI_SPEC_BYPASS_USER_DISABLED:
            return TRIPI_METRICS_SPEC_BYPASS_DISABLED;
        case TRIPI_SPEC_BYPASS_FAMILY_UNSUPPORTED:
        case TRIPI_SPEC_BYPASS_MISSING_ASSET:
        case TRIPI_SPEC_BYPASS_HEAD_REJECTED:
            return TRIPI_METRICS_SPEC_BYPASS_CAPABILITY;
        case TRIPI_SPEC_BYPASS_STOCHASTIC_SAMPLING:
        case TRIPI_SPEC_BYPASS_PRE_RANK_TRANSFORM:
        case TRIPI_SPEC_BYPASS_REPEAT_PENALTY:
        case TRIPI_SPEC_BYPASS_STRICT_MASK:
        case TRIPI_SPEC_BYPASS_LOGPROBS_REQUIRED:
        case TRIPI_SPEC_BYPASS_FULL_LOGITS_REQUIRED:
            return TRIPI_METRICS_SPEC_BYPASS_INELIGIBLE;
        case TRIPI_SPEC_BYPASS_PHASE_CONFLICT:
            return TRIPI_METRICS_SPEC_BYPASS_POLICY;
        case TRIPI_SPEC_BYPASS_NONE:
        case TRIPI_SPEC_BYPASS_REASON_COUNT:
            break;
    }
    return TRIPI_METRICS_SPEC_BYPASS_OTHER;
}

void tripi_gen_compat_record_h3_metrics(
    TriPiMetrics *metrics_opt,
    TriPiMetricsGuard *guard_opt,
    const TriPiGenCompatMetricObs *obs
) {
    if (!obs) return;

    pthread_mutex_lock(&g_compat_metrics_mu);
    if (obs->spec_bypassed) {
        g_compat_metrics.total_fallback_events++;
        g_compat_metrics.total_fallback_plain_steps += obs->fallback_plain_steps;
        if (isfinite(obs->fallback_plain_ms) && obs->fallback_plain_ms > 0.0) {
            g_compat_metrics.total_fallback_plain_ms += obs->fallback_plain_ms;
        }
    }
    if (obs->grammar_active) {
        g_compat_metrics.total_grammar_requests++;
        if (isfinite(obs->grammar_compile_ms) && obs->grammar_compile_ms > 0.0) {
            g_compat_metrics.total_grammar_compile_ms += obs->grammar_compile_ms;
        }
        if (isfinite(obs->grammar_mask_ms) && obs->grammar_mask_ms > 0.0) {
            g_compat_metrics.total_grammar_mask_ms += obs->grammar_mask_ms;
        }
        g_compat_metrics.total_grammar_mask_calls        += obs->grammar_mask_calls;
        g_compat_metrics.total_grammar_mask_cache_hits   += obs->grammar_mask_cache_hits;
        g_compat_metrics.total_grammar_mask_cache_misses += obs->grammar_mask_cache_misses;
    }
    pthread_mutex_unlock(&g_compat_metrics_mu);

    if (obs->spec_bypassed && metrics_opt && tripi_metrics_inc_spec_bypass) {
        tripi_metrics_inc_spec_bypass(metrics_opt,
                                      tripi_gen_compat_map_bypass_to_h3(obs->spec_bypass_reason));
    }

    if (guard_opt && tripi_metrics_guard_add_trace_attr) {
        char val[64];
        if (obs->spec_bypassed) {
            tripi_metrics_guard_add_trace_attr(guard_opt, "gen.spec_bypass_reason",
                                               compat_bypass_reason_str(obs->spec_bypass_reason));
            snprintf(val, sizeof(val), "%llu", (unsigned long long)obs->fallback_plain_steps);
            tripi_metrics_guard_add_trace_attr(guard_opt, "gen.fallback_plain_steps", val);
            snprintf(val, sizeof(val), "%.3f",
                     isfinite(obs->fallback_plain_ms) ? obs->fallback_plain_ms : 0.0);
            tripi_metrics_guard_add_trace_attr(guard_opt, "gen.fallback_plain_ms", val);
        }
        if (obs->grammar_active) {
            snprintf(val, sizeof(val), "%.3f",
                     isfinite(obs->grammar_compile_ms) ? obs->grammar_compile_ms : 0.0);
            tripi_metrics_guard_add_trace_attr(guard_opt, "gen.grammar_compile_ms", val);
            snprintf(val, sizeof(val), "%.3f",
                     isfinite(obs->grammar_mask_ms) ? obs->grammar_mask_ms : 0.0);
            tripi_metrics_guard_add_trace_attr(guard_opt, "gen.grammar_mask_ms", val);
            snprintf(val, sizeof(val), "%llu", (unsigned long long)obs->grammar_mask_calls);
            tripi_metrics_guard_add_trace_attr(guard_opt, "gen.grammar_mask_calls", val);
            snprintf(val, sizeof(val), "%llu/%llu",
                     (unsigned long long)obs->grammar_mask_cache_hits,
                     (unsigned long long)obs->grammar_mask_cache_misses);
            tripi_metrics_guard_add_trace_attr(guard_opt, "gen.grammar_mask_cache", val);
        }
    }
}

void tripi_gen_compat_metrics_snapshot(TriPiGenCompatMetricSummary *out) {
    if (!out) return;
    pthread_mutex_lock(&g_compat_metrics_mu);
    *out = g_compat_metrics;
    pthread_mutex_unlock(&g_compat_metrics_mu);
}

void tripi_gen_compat_metrics_reset(void) {
    pthread_mutex_lock(&g_compat_metrics_mu);
    memset(&g_compat_metrics, 0, sizeof(g_compat_metrics));
    pthread_mutex_unlock(&g_compat_metrics_mu);
}
