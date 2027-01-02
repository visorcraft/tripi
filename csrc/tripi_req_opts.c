/*
 * tripi_req_opts.c - Immutable per-request execution options, validation,
 *                    ABI lowering, and canonical v2 context/prefix key encoding (E2).
 */
#include "tripi_req_opts.h"

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void set_err(char *err_buf, size_t err_cap, const char *fmt, ...) {
    if (!err_buf || err_cap == 0u || !fmt) return;
    va_list ap;
    va_start(ap, fmt);
    (void)vsnprintf(err_buf, err_cap, fmt, ap);
    va_end(ap);
}

static char *req_opts_dup_n(const char *s, size_t n) {
    char *p = (char *)malloc(n + 1u);
    if (!p) return NULL;
    if (n > 0u) memcpy(p, s, n);
    p[n] = '\0';
    return p;
}

static char *req_opts_dup_str(const char *s) {
    if (!s) return NULL;
    return req_opts_dup_n(s, strlen(s));
}

static int req_opts_replace_str(char **slot, const char *val, size_t max_len) {
    if (!slot) return -1;
    if (!val || !val[0]) {
        free(*slot);
        *slot = NULL;
        return 0;
    }
    size_t len = strlen(val);
    if (len > max_len) return -1;
    char *cp = req_opts_dup_n(val, len);
    if (!cp) return -1;
    free(*slot);
    *slot = cp;
    return 0;
}

static bool str_opt_eq(const char *a, const char *b) {
    const char *sa = (a && a[0]) ? a : "";
    const char *sb = (b && b[0]) ? b : "";
    return strcmp(sa, sb) == 0;
}

static bool f32_canon_eq(float a, float b) {
    if (a == 0.0f) a = 0.0f;
    if (b == 0.0f) b = 0.0f;
    uint32_t ua = 0, ub = 0;
    memcpy(&ua, &a, sizeof(ua));
    memcpy(&ub, &b, sizeof(ub));
    return ua == ub;
}

static int cmp_i32_asc(const void *pa, const void *pb) {
    int32_t a = *(const int32_t *)pa;
    int32_t b = *(const int32_t *)pb;
    return (a < b) ? -1 : ((a > b) ? 1 : 0);
}

static int cmp_logit_bias_asc(const void *pa, const void *pb) {
    const TriPiLogitBias *a = (const TriPiLogitBias *)pa;
    const TriPiLogitBias *b = (const TriPiLogitBias *)pb;
    return (a->token_id < b->token_id) ? -1 : ((a->token_id > b->token_id) ? 1 : 0);
}

static inline uint32_t read_u32_unaligned(const void *p) {
    uint32_t v = 0;
    memcpy(&v, p, sizeof(v));
    return v;
}

/* ============================================================================
 * Lifecycle & Validation
 * ============================================================================ */

void tripi_req_opts_init_default(TriPiReqOptions *opts) {
    if (!opts) return;
    memset(opts, 0, sizeof(*opts));
    opts->version = TRIPI_REQ_OPTS_VERSION;
}

void tripi_req_opts_destroy(TriPiReqOptions *opts) {
    if (!opts) return;
    free(opts->logit_biases);
    free(opts->constraint_spec);
    if (opts->stop_strings) {
        for (size_t i = 0; i < opts->n_stop_strings; i++) {
            free(opts->stop_strings[i]);
        }
        free(opts->stop_strings);
    }
    free(opts->model_namespace);
    free(opts->renderer_digest);
    if (opts->adapters) {
        for (size_t i = 0; i < opts->n_adapters; i++) {
            free(opts->adapters[i].adapter_digest);
        }
        free(opts->adapters);
    }
    free(opts->state_options_digest);
    free(opts->tenant_id);
    free(opts->conversation_id);
    free(opts->request_id);
    memset(opts, 0, sizeof(*opts));
}

int tripi_req_opts_validate(const TriPiReqOptions *opts, int vocab_opt,
                            char *err_buf, size_t err_cap) {
    if (err_buf && err_cap > 0u) err_buf[0] = '\0';
    if (!opts) return 0;

    if (opts->version != 0u && opts->version != TRIPI_REQ_OPTS_VERSION) {
        set_err(err_buf, err_cap, "unsupported TriPiReqOptions version %u", opts->version);
        return -1;
    }
    const uint64_t known_flags = TRIPI_REQ_OPT_FLAG_NONE;
    if ((opts->flags & ~known_flags) != 0ULL) {
        set_err(err_buf, err_cap, "unknown TriPiReqOptions flags 0x%llx",
                (unsigned long long)opts->flags);
        return -1;
    }

    /* Sampling extension bounds */
    if (!isfinite(opts->min_p) || opts->min_p < 0.0f || opts->min_p > 1.0f) {
        set_err(err_buf, err_cap, "min_p must be finite and in [0, 1]");
        return -1;
    }
    if (!isfinite(opts->typical_p) || opts->typical_p < 0.0f || opts->typical_p > 1.0f) {
        set_err(err_buf, err_cap, "typical_p must be finite and in [0, 1]");
        return -1;
    }
    if (!isfinite(opts->presence_penalty) ||
        opts->presence_penalty < -2.0f || opts->presence_penalty > 2.0f) {
        set_err(err_buf, err_cap, "presence_penalty must be finite and in [-2, 2]");
        return -1;
    }
    if (!isfinite(opts->frequency_penalty) ||
        opts->frequency_penalty < -2.0f || opts->frequency_penalty > 2.0f) {
        set_err(err_buf, err_cap, "frequency_penalty must be finite and in [-2, 2]");
        return -1;
    }
    if (opts->penalty_window < 0 || opts->penalty_window > TRIPI_REQ_OPTS_MAX_PENALTY_WINDOW) {
        set_err(err_buf, err_cap, "penalty_window out of range [0, %d]",
                TRIPI_REQ_OPTS_MAX_PENALTY_WINDOW);
        return -1;
    }
    if (!isfinite(opts->dry_multiplier) || opts->dry_multiplier < 0.0f) {
        set_err(err_buf, err_cap, "dry_multiplier must be finite and >= 0");
        return -1;
    }
    if (!isfinite(opts->dry_base) || opts->dry_base < 0.0f) {
        set_err(err_buf, err_cap, "dry_base must be finite and >= 0");
        return -1;
    }
    if (opts->dry_allowed_length < 0) {
        set_err(err_buf, err_cap, "dry_allowed_length must be >= 0");
        return -1;
    }
    if (!isfinite(opts->xtc_probability) ||
        opts->xtc_probability < 0.0f || opts->xtc_probability > 1.0f) {
        set_err(err_buf, err_cap, "xtc_probability must be finite and in [0, 1]");
        return -1;
    }
    if (!isfinite(opts->xtc_threshold) ||
        opts->xtc_threshold < 0.0f || opts->xtc_threshold > 1.0f) {
        set_err(err_buf, err_cap, "xtc_threshold must be finite and in [0, 1]");
        return -1;
    }
    if (opts->mirostat_mode < 0 || opts->mirostat_mode > 2) {
        set_err(err_buf, err_cap, "mirostat_mode must be in [0, 2]");
        return -1;
    }
    if (!isfinite(opts->mirostat_tau) || opts->mirostat_tau < 0.0f) {
        set_err(err_buf, err_cap, "mirostat_tau must be finite and >= 0");
        return -1;
    }
    if (!isfinite(opts->mirostat_eta) || opts->mirostat_eta < 0.0f) {
        set_err(err_buf, err_cap, "mirostat_eta must be finite and >= 0");
        return -1;
    }

    /* Logit bias pointer/count consistency, range, and uniqueness (zero heap alloc) */
    if (opts->n_logit_biases > TRIPI_REQ_OPTS_MAX_LOGIT_BIAS) {
        set_err(err_buf, err_cap, "logit_biases count %zu exceeds max %u",
                opts->n_logit_biases, TRIPI_REQ_OPTS_MAX_LOGIT_BIAS);
        return -1;
    }
    if ((opts->n_logit_biases > 0u && !opts->logit_biases) ||
        (opts->n_logit_biases == 0u && opts->logit_biases != NULL)) {
        set_err(err_buf, err_cap, "inconsistent logit_biases pointer/count");
        return -1;
    }
    if (opts->n_logit_biases > 0u) {
        int32_t seen[TRIPI_REQ_OPTS_MAX_LOGIT_BIAS];
        for (size_t i = 0; i < opts->n_logit_biases; i++) {
            int32_t tid = opts->logit_biases[i].token_id;
            float bias  = opts->logit_biases[i].bias;
            if (tid < 0 || (vocab_opt > 0 && tid >= vocab_opt)) {
                set_err(err_buf, err_cap, "logit_bias token_id %d out of range", tid);
                return -1;
            }
            if (!isfinite(bias) || bias < -100.0f || bias > 100.0f) {
                set_err(err_buf, err_cap, "logit_bias value for token %d must be in [-100, 100]", tid);
                return -1;
            }
            seen[i] = tid;
        }
        qsort(seen, opts->n_logit_biases, sizeof(seen[0]), cmp_i32_asc);
        for (size_t i = 1; i < opts->n_logit_biases; i++) {
            if (seen[i] == seen[i - 1u]) {
                set_err(err_buf, err_cap, "duplicate logit_bias token_id %d", seen[i]);
                return -1;
            }
        }
    }

    /* Logprobs */
    if (opts->top_logprobs < 0 || opts->top_logprobs > TRIPI_REQ_OPTS_MAX_TOP_LOGPROBS) {
        set_err(err_buf, err_cap, "top_logprobs out of range [0, %d]",
                TRIPI_REQ_OPTS_MAX_TOP_LOGPROBS);
        return -1;
    }
    if (opts->top_logprobs > 0 && !opts->logprobs) {
        set_err(err_buf, err_cap, "top_logprobs > 0 requires logprobs=true");
        return -1;
    }
    if (opts->logprob_sink != NULL && !opts->logprobs) {
        set_err(err_buf, err_cap, "logprob_sink requires logprobs=true");
        return -1;
    }

    /* Grammar / schema / regex constraint */
    if (opts->constraint_kind == TRIPI_CONSTRAINT_NONE) {
        if (opts->constraint_spec != NULL || opts->constraint_spec_len != 0u) {
            set_err(err_buf, err_cap, "constraint_spec must be NULL/0 when constraint_kind is NONE");
            return -1;
        }
    } else if (opts->constraint_kind == TRIPI_CONSTRAINT_JSON_SCHEMA ||
               opts->constraint_kind == TRIPI_CONSTRAINT_GBNF ||
               opts->constraint_kind == TRIPI_CONSTRAINT_REGEX) {
        if (!opts->constraint_spec || opts->constraint_spec_len == 0u ||
            opts->constraint_spec_len > TRIPI_REQ_OPTS_MAX_SPEC_BYTES) {
            set_err(err_buf, err_cap, "invalid constraint_spec length %zu",
                    opts->constraint_spec_len);
            return -1;
        }
        if (memchr(opts->constraint_spec, '\0', opts->constraint_spec_len) != NULL ||
            opts->constraint_spec[opts->constraint_spec_len] != '\0') {
            set_err(err_buf, err_cap, "constraint_spec contains embedded NUL or is not NUL-terminated");
            return -1;
        }
    } else {
        set_err(err_buf, err_cap, "invalid constraint_kind %d", (int)opts->constraint_kind);
        return -1;
    }

    /* Extra stop strings */
    if (opts->n_stop_strings > TRIPI_REQ_OPTS_MAX_STOPS) {
        set_err(err_buf, err_cap, "stop_strings count %zu exceeds max %u",
                opts->n_stop_strings, TRIPI_REQ_OPTS_MAX_STOPS);
        return -1;
    }
    if ((opts->n_stop_strings > 0u && !opts->stop_strings) ||
        (opts->n_stop_strings == 0u && opts->stop_strings != NULL)) {
        set_err(err_buf, err_cap, "inconsistent stop_strings pointer/count");
        return -1;
    }
    for (size_t i = 0; i < opts->n_stop_strings; i++) {
        if (!opts->stop_strings[i]) {
            set_err(err_buf, err_cap, "stop_strings[%zu] is NULL", i);
            return -1;
        }
        if (strlen(opts->stop_strings[i]) > TRIPI_REQ_OPTS_MAX_STOP_LEN) {
            set_err(err_buf, err_cap, "stop_strings[%zu] exceeds max length %u",
                    i, TRIPI_REQ_OPTS_MAX_STOP_LEN);
            return -1;
        }
    }

    /* Speculation / T1 controls */
    if (opts->spec_prefill_mode != TRIPI_SPEC_PREFILL_AUTO &&
        opts->spec_prefill_mode != TRIPI_SPEC_PREFILL_ON &&
        opts->spec_prefill_mode != TRIPI_SPEC_PREFILL_OFF) {
        set_err(err_buf, err_cap, "invalid spec_prefill_mode %d", (int)opts->spec_prefill_mode);
        return -1;
    }
    if (opts->spec_gate_override != TRIPI_OPT_TRI_DEFAULT &&
        opts->spec_gate_override != TRIPI_OPT_TRI_OFF &&
        opts->spec_gate_override != TRIPI_OPT_TRI_ON) {
        set_err(err_buf, err_cap, "invalid spec_gate_override %d", (int)opts->spec_gate_override);
        return -1;
    }
    if (opts->spec_disable_all != TRIPI_OPT_TRI_DEFAULT &&
        opts->spec_disable_all != TRIPI_OPT_TRI_OFF &&
        opts->spec_disable_all != TRIPI_OPT_TRI_ON) {
        set_err(err_buf, err_cap, "invalid spec_disable_all %d", (int)opts->spec_disable_all);
        return -1;
    }
    if (opts->spec_max_draft_k < 0 || opts->spec_max_draft_k > TRIPI_REQ_OPTS_MAX_DRAFT_K) {
        set_err(err_buf, err_cap, "spec_max_draft_k out of range [0, %d]",
                TRIPI_REQ_OPTS_MAX_DRAFT_K);
        return -1;
    }
    if (opts->spec_g4_tail_aux_set &&
        (opts->spec_g4_tail_aux < 0 || opts->spec_g4_tail_aux > TRIPI_REQ_OPTS_MAX_G4_TAIL_AUX)) {
        set_err(err_buf, err_cap, "spec_g4_tail_aux out of range [0, %d]",
                TRIPI_REQ_OPTS_MAX_G4_TAIL_AUX);
        return -1;
    }

    /* Effective adapters */
    if (opts->n_adapters > TRIPI_REQ_OPTS_MAX_ADAPTERS) {
        set_err(err_buf, err_cap, "adapters count %zu exceeds max %u",
                opts->n_adapters, TRIPI_REQ_OPTS_MAX_ADAPTERS);
        return -1;
    }
    if ((opts->n_adapters > 0u && !opts->adapters) ||
        (opts->n_adapters == 0u && opts->adapters != NULL)) {
        set_err(err_buf, err_cap, "inconsistent adapters pointer/count");
        return -1;
    }
    for (size_t i = 0; i < opts->n_adapters; i++) {
        const char *ad = opts->adapters[i].adapter_digest;
        if (!ad || !ad[0] || strlen(ad) > TRIPI_REQ_OPTS_MAX_DIGEST_LEN) {
            set_err(err_buf, err_cap, "invalid adapters[%zu].adapter_digest", i);
            return -1;
        }
        if (!isfinite(opts->adapters[i].scale)) {
            set_err(err_buf, err_cap, "adapters[%zu].scale must be finite", i);
            return -1;
        }
    }

    /* Bounded string identifiers & digests */
    if (opts->model_namespace && strlen(opts->model_namespace) > TRIPI_REQ_OPTS_MAX_DIGEST_LEN) {
        set_err(err_buf, err_cap, "model_namespace exceeds max length");
        return -1;
    }
    if (opts->renderer_digest && strlen(opts->renderer_digest) > TRIPI_REQ_OPTS_MAX_DIGEST_LEN) {
        set_err(err_buf, err_cap, "renderer_digest exceeds max length");
        return -1;
    }
    if (opts->state_options_digest &&
        strlen(opts->state_options_digest) > TRIPI_REQ_OPTS_MAX_DIGEST_LEN) {
        set_err(err_buf, err_cap, "state_options_digest exceeds max length");
        return -1;
    }
    if (opts->tenant_id && strlen(opts->tenant_id) > TRIPI_REQ_OPTS_MAX_ID_LEN) {
        set_err(err_buf, err_cap, "tenant_id exceeds max length %u", TRIPI_REQ_OPTS_MAX_ID_LEN);
        return -1;
    }
    if (opts->conversation_id && strlen(opts->conversation_id) > TRIPI_REQ_OPTS_MAX_ID_LEN) {
        set_err(err_buf, err_cap, "conversation_id exceeds max length %u",
                TRIPI_REQ_OPTS_MAX_ID_LEN);
        return -1;
    }
    if (opts->request_id && strlen(opts->request_id) > TRIPI_REQ_OPTS_MAX_ID_LEN) {
        set_err(err_buf, err_cap, "request_id exceeds max length %u", TRIPI_REQ_OPTS_MAX_ID_LEN);
        return -1;
    }
    if (opts->priority < TRIPI_REQ_OPTS_MIN_PRIORITY ||
        opts->priority > TRIPI_REQ_OPTS_MAX_PRIORITY) {
        set_err(err_buf, err_cap, "priority out of range [%d, %d]",
                TRIPI_REQ_OPTS_MIN_PRIORITY, TRIPI_REQ_OPTS_MAX_PRIORITY);
        return -1;
    }
    return 0;
}

int tripi_req_opts_clone(const TriPiReqOptions *src, TriPiReqOptions *dst) {
    if (!dst) return -1;
    if (src == dst) {
        return tripi_req_opts_validate(src, 0, NULL, 0);
    }
    tripi_req_opts_init_default(dst);
    if (!src) return 0;
    if (tripi_req_opts_validate(src, 0, NULL, 0) != 0) {
        memset(dst, 0, sizeof(*dst));
        return -1;
    }

    TriPiReqOptions tmp;
    tripi_req_opts_init_default(&tmp);
    tmp.version              = TRIPI_REQ_OPTS_VERSION;
    tmp.flags                = src->flags;
    tmp.min_p                = src->min_p;
    tmp.typical_p            = src->typical_p;
    tmp.presence_penalty     = src->presence_penalty;
    tmp.frequency_penalty    = src->frequency_penalty;
    tmp.penalty_window       = src->penalty_window;
    tmp.dry_multiplier       = src->dry_multiplier;
    tmp.dry_base             = src->dry_base;
    tmp.dry_allowed_length   = src->dry_allowed_length;
    tmp.xtc_probability      = src->xtc_probability;
    tmp.xtc_threshold        = src->xtc_threshold;
    tmp.mirostat_mode        = src->mirostat_mode;
    tmp.mirostat_tau         = src->mirostat_tau;
    tmp.mirostat_eta         = src->mirostat_eta;
    tmp.logprobs             = src->logprobs;
    tmp.top_logprobs         = src->top_logprobs;
    tmp.logprob_sink         = src->logprob_sink;
    tmp.logprob_sink_user    = src->logprob_sink_user;
    tmp.constraint_kind      = src->constraint_kind;
    tmp.constraint_strict    = src->constraint_strict;
    tmp.spec_prefill_mode    = src->spec_prefill_mode;
    tmp.spec_gate_override   = src->spec_gate_override;
    tmp.spec_disable_all     = src->spec_disable_all;
    tmp.spec_max_draft_k     = src->spec_max_draft_k;
    tmp.spec_g4_tail_aux_set = src->spec_g4_tail_aux_set;
    tmp.spec_g4_tail_aux     = src->spec_g4_tail_aux;
    tmp.state_option_flags   = src->state_option_flags;
    tmp.priority             = src->priority;
    tmp.timeout_ms           = src->timeout_ms;
    tmp.choice_index         = src->choice_index;

    if (src->n_logit_biases > 0u) {
        tmp.logit_biases = (TriPiLogitBias *)malloc(src->n_logit_biases * sizeof(TriPiLogitBias));
        if (!tmp.logit_biases) goto fail;
        memcpy(tmp.logit_biases, src->logit_biases, src->n_logit_biases * sizeof(TriPiLogitBias));
        tmp.n_logit_biases = src->n_logit_biases;
        qsort(tmp.logit_biases, tmp.n_logit_biases, sizeof(TriPiLogitBias), cmp_logit_bias_asc);
    }

    if (src->constraint_kind != TRIPI_CONSTRAINT_NONE && src->constraint_spec) {
        tmp.constraint_spec = req_opts_dup_n(src->constraint_spec, src->constraint_spec_len);
        if (!tmp.constraint_spec) goto fail;
        tmp.constraint_spec_len = src->constraint_spec_len;
    }

    if (src->n_stop_strings > 0u) {
        tmp.stop_strings = (char **)calloc(src->n_stop_strings, sizeof(char *));
        if (!tmp.stop_strings) goto fail;
        tmp.n_stop_strings = src->n_stop_strings;
        for (size_t i = 0; i < src->n_stop_strings; i++) {
            tmp.stop_strings[i] = req_opts_dup_str(src->stop_strings[i]);
            if (!tmp.stop_strings[i]) goto fail;
        }
    }

    if (src->model_namespace && src->model_namespace[0]) {
        tmp.model_namespace = req_opts_dup_str(src->model_namespace);
        if (!tmp.model_namespace) goto fail;
    }
    if (src->renderer_digest && src->renderer_digest[0]) {
        tmp.renderer_digest = req_opts_dup_str(src->renderer_digest);
        if (!tmp.renderer_digest) goto fail;
    }
    if (src->n_adapters > 0u) {
        tmp.adapters = (TriPiAdapterSpec *)calloc(src->n_adapters, sizeof(TriPiAdapterSpec));
        if (!tmp.adapters) goto fail;
        tmp.n_adapters = src->n_adapters;
        for (size_t i = 0; i < src->n_adapters; i++) {
            tmp.adapters[i].adapter_digest = req_opts_dup_str(src->adapters[i].adapter_digest);
            if (!tmp.adapters[i].adapter_digest) goto fail;
            tmp.adapters[i].scale = src->adapters[i].scale;
        }
    }
    if (src->state_options_digest && src->state_options_digest[0]) {
        tmp.state_options_digest = req_opts_dup_str(src->state_options_digest);
        if (!tmp.state_options_digest) goto fail;
    }
    if (src->tenant_id && src->tenant_id[0]) {
        tmp.tenant_id = req_opts_dup_str(src->tenant_id);
        if (!tmp.tenant_id) goto fail;
    }
    if (src->conversation_id && src->conversation_id[0]) {
        tmp.conversation_id = req_opts_dup_str(src->conversation_id);
        if (!tmp.conversation_id) goto fail;
    }
    if (src->request_id && src->request_id[0]) {
        tmp.request_id = req_opts_dup_str(src->request_id);
        if (!tmp.request_id) goto fail;
    }

    *dst = tmp;
    return 0;

fail:
    tripi_req_opts_destroy(&tmp);
    memset(dst, 0, sizeof(*dst));
    return -1;
}

int tripi_req_opts_from_abi(const TriPiAbiGenOptions *abi_opts,
                            const TriPiAbiGenParams *abi_params_opt,
                            TriPiReqOptions *out_opts) {
    if (!out_opts) return -1;
    tripi_req_opts_init_default(out_opts);

    if (abi_opts) {
        uint32_t opts_size = read_u32_unaligned(abi_opts);
        if (opts_size != TRIPI_ABI_GEN_OPTIONS_HEADER_SIZE &&
            opts_size != TRIPI_ABI_GEN_OPTIONS_V1_1_SIZE &&
            opts_size != TRIPI_ABI_GEN_OPTIONS_V1_3_SIZE) {
            goto fail;
        }
        TriPiAbiGenOptions resolved;
        memset(&resolved, 0, sizeof(resolved));
        resolved.struct_size = TRIPI_ABI_GEN_OPTIONS_V1_3_SIZE;
        resolved.abi_version = TRIPI_ENGINE_ABI_VERSION;
        resolved.flags       = TRIPI_ABI_GEN_OPT_FLAG_NONE;
        /* Copy only caller-defined bytes so omitted trailing fields keep defaults. */
        memcpy(&resolved, (const void *)abi_opts, opts_size);

        uint32_t opt_maj = (resolved.abi_version >> 16) & 0xFFFFu;
        uint32_t opt_min = resolved.abi_version & 0xFFFFu;
        if (opt_maj != TRIPI_ENGINE_ABI_MAJOR ||
            opt_min < 1u ||
            opt_min > TRIPI_ENGINE_ABI_MINOR) {
            goto fail;
        }
        if (opts_size == TRIPI_ABI_GEN_OPTIONS_V1_3_SIZE && opt_min < 3u) {
            goto fail;
        }
        const uint64_t known_abi_flags = TRIPI_ABI_GEN_OPT_FLAG_NONE;
        if ((resolved.flags & ~known_abi_flags) != 0ULL) {
            goto fail;
        }
        for (size_t i = 0; i < sizeof(resolved.reserved) / sizeof(resolved.reserved[0]); i++) {
            if (resolved.reserved[i] != 0ULL) {
                goto fail;
            }
        }
        if (resolved.reserved_v1_3 != 0ULL) {
            goto fail;
        }
        if (opts_size == TRIPI_ABI_GEN_OPTIONS_V1_3_SIZE) {
            if (resolved.logprobs > 1u) {
                goto fail;
            }
            if (resolved.logprob_cb != NULL && resolved.logprobs == 0u) {
                goto fail;
            }
            if (resolved.n_logit_biases > TRIPI_REQ_OPTS_MAX_LOGIT_BIAS) {
                goto fail;
            }
            if ((resolved.n_logit_biases > 0u && !resolved.logit_biases) ||
                (resolved.n_logit_biases == 0u && resolved.logit_biases != NULL)) {
                goto fail;
            }
            out_opts->min_p             = resolved.min_p;
            out_opts->typical_p         = resolved.typical_p;
            out_opts->presence_penalty  = resolved.presence_penalty;
            out_opts->frequency_penalty = resolved.frequency_penalty;
            out_opts->penalty_window    = resolved.penalty_window;
            out_opts->logprobs          = (resolved.logprobs != 0u);
            out_opts->top_logprobs      = resolved.top_logprobs;
            for (uint32_t i = 0; i < resolved.n_logit_biases; i++) {
                if (tripi_req_opts_add_logit_bias(out_opts,
                                                  resolved.logit_biases[i].token_id,
                                                  resolved.logit_biases[i].bias) != 0) {
                    goto fail;
                }
            }
        }
    }

    if (abi_params_opt) {
        uint32_t psize = read_u32_unaligned(abi_params_opt);
        if (psize != (uint32_t)sizeof(TriPiAbiGenParams)) {
            goto fail;
        }
        if (abi_params_opt->n_stop_strings < 0) {
            goto fail;
        }
        if (abi_params_opt->n_stop_strings > 0) {
            if (!abi_params_opt->stop_strings) goto fail;
            for (int32_t i = 0; i < abi_params_opt->n_stop_strings; i++) {
                if (abi_params_opt->stop_strings[i]) {
                    if (tripi_req_opts_add_stop(out_opts, abi_params_opt->stop_strings[i]) != 0) {
                        goto fail;
                    }
                }
            }
        }
    }

    if (tripi_req_opts_validate(out_opts, 0, NULL, 0) != 0) {
        goto fail;
    }
    return 0;

fail:
    tripi_req_opts_destroy(out_opts);
    return -1;
}

/* ============================================================================
 * Inspection & Builder Helpers
 * ============================================================================ */

bool tripi_req_opts_has_sampling_extensions(const TriPiReqOptions *opts) {
    if (!opts) return false;
    if (opts->min_p > 0.0f) return true;
    if (opts->typical_p > 0.0f && opts->typical_p < 1.0f) return true;
    if (opts->presence_penalty != 0.0f || opts->frequency_penalty != 0.0f) return true;
    if (opts->penalty_window > 0) return true;
    if (opts->dry_multiplier > 0.0f) return true;
    if (opts->xtc_probability > 0.0f) return true;
    if (opts->mirostat_mode != 0) return true;
    if (opts->n_logit_biases > 0u) return true;
    if (opts->logprobs || opts->top_logprobs > 0 || opts->logprob_sink != NULL) return true;
    if (opts->constraint_kind != TRIPI_CONSTRAINT_NONE) return true;
    return false;
}

bool tripi_req_opts_is_empty(const TriPiReqOptions *opts) {
    if (!opts) return true;
    if (opts->flags != 0ULL) return false;
    if (tripi_req_opts_has_sampling_extensions(opts)) return false;
    if (opts->dry_base != 0.0f || opts->dry_allowed_length != 0 ||
        opts->xtc_threshold != 0.0f || opts->mirostat_tau != 0.0f ||
        opts->mirostat_eta != 0.0f) {
        return false;
    }
    if (opts->constraint_strict) return false;
    if (opts->n_stop_strings > 0u) return false;
    if (opts->spec_prefill_mode != TRIPI_SPEC_PREFILL_AUTO ||
        opts->spec_gate_override != TRIPI_OPT_TRI_DEFAULT ||
        opts->spec_disable_all != TRIPI_OPT_TRI_DEFAULT ||
        opts->spec_max_draft_k != 0 ||
        opts->spec_g4_tail_aux_set) {
        return false;
    }
    if ((opts->model_namespace && opts->model_namespace[0]) ||
        (opts->renderer_digest && opts->renderer_digest[0]) ||
        opts->n_adapters > 0u ||
        opts->state_option_flags != 0ULL ||
        (opts->state_options_digest && opts->state_options_digest[0])) {
        return false;
    }
    if ((opts->tenant_id && opts->tenant_id[0]) ||
        (opts->conversation_id && opts->conversation_id[0]) ||
        (opts->request_id && opts->request_id[0]) ||
        opts->priority != 0 ||
        opts->timeout_ms != 0ULL ||
        opts->choice_index != 0u) {
        return false;
    }
    return true;
}

bool tripi_req_opts_equal(const TriPiReqOptions *a, const TriPiReqOptions *b) {
    TriPiReqOptions def;
    tripi_req_opts_init_default(&def);
    if (!a) a = &def;
    if (!b) b = &def;

    if (a->flags != b->flags) return false;
    if (!f32_canon_eq(a->min_p, b->min_p) ||
        !f32_canon_eq(a->typical_p, b->typical_p) ||
        !f32_canon_eq(a->presence_penalty, b->presence_penalty) ||
        !f32_canon_eq(a->frequency_penalty, b->frequency_penalty) ||
        a->penalty_window != b->penalty_window ||
        !f32_canon_eq(a->dry_multiplier, b->dry_multiplier) ||
        !f32_canon_eq(a->dry_base, b->dry_base) ||
        a->dry_allowed_length != b->dry_allowed_length ||
        !f32_canon_eq(a->xtc_probability, b->xtc_probability) ||
        !f32_canon_eq(a->xtc_threshold, b->xtc_threshold) ||
        a->mirostat_mode != b->mirostat_mode ||
        !f32_canon_eq(a->mirostat_tau, b->mirostat_tau) ||
        !f32_canon_eq(a->mirostat_eta, b->mirostat_eta)) {
        return false;
    }
    if (a->n_logit_biases != b->n_logit_biases) return false;
    for (size_t i = 0; i < a->n_logit_biases; i++) {
        if (a->logit_biases[i].token_id != b->logit_biases[i].token_id ||
            !f32_canon_eq(a->logit_biases[i].bias, b->logit_biases[i].bias)) {
            return false;
        }
    }
    if (a->logprobs != b->logprobs || a->top_logprobs != b->top_logprobs ||
        a->logprob_sink != b->logprob_sink ||
        a->logprob_sink_user != b->logprob_sink_user) return false;
    if (a->constraint_kind != b->constraint_kind ||
        a->constraint_strict != b->constraint_strict ||
        a->constraint_spec_len != b->constraint_spec_len) {
        return false;
    }
    if (a->constraint_spec_len > 0u &&
        memcmp(a->constraint_spec, b->constraint_spec, a->constraint_spec_len) != 0) {
        return false;
    }
    if (a->n_stop_strings != b->n_stop_strings) return false;
    for (size_t i = 0; i < a->n_stop_strings; i++) {
        if (strcmp(a->stop_strings[i], b->stop_strings[i]) != 0) return false;
    }
    if (a->spec_prefill_mode != b->spec_prefill_mode ||
        a->spec_gate_override != b->spec_gate_override ||
        a->spec_disable_all != b->spec_disable_all ||
        a->spec_max_draft_k != b->spec_max_draft_k ||
        a->spec_g4_tail_aux_set != b->spec_g4_tail_aux_set ||
        (a->spec_g4_tail_aux_set && a->spec_g4_tail_aux != b->spec_g4_tail_aux)) {
        return false;
    }
    if (!str_opt_eq(a->model_namespace, b->model_namespace) ||
        !str_opt_eq(a->renderer_digest, b->renderer_digest) ||
        a->state_option_flags != b->state_option_flags ||
        !str_opt_eq(a->state_options_digest, b->state_options_digest)) {
        return false;
    }
    if (a->n_adapters != b->n_adapters) return false;
    for (size_t i = 0; i < a->n_adapters; i++) {
        if (!str_opt_eq(a->adapters[i].adapter_digest, b->adapters[i].adapter_digest) ||
            !f32_canon_eq(a->adapters[i].scale, b->adapters[i].scale)) {
            return false;
        }
    }
    if (!str_opt_eq(a->tenant_id, b->tenant_id) ||
        !str_opt_eq(a->conversation_id, b->conversation_id) ||
        !str_opt_eq(a->request_id, b->request_id) ||
        a->priority != b->priority ||
        a->timeout_ms != b->timeout_ms ||
        a->choice_index != b->choice_index) {
        return false;
    }
    return true;
}

int tripi_req_opts_set_model_namespace(TriPiReqOptions *opts, const char *ns) {
    return opts ? req_opts_replace_str(&opts->model_namespace, ns, TRIPI_REQ_OPTS_MAX_DIGEST_LEN) : -1;
}

int tripi_req_opts_set_renderer_digest(TriPiReqOptions *opts, const char *digest) {
    return opts ? req_opts_replace_str(&opts->renderer_digest, digest, TRIPI_REQ_OPTS_MAX_DIGEST_LEN) : -1;
}

int tripi_req_opts_set_state_options_digest(TriPiReqOptions *opts, const char *digest) {
    return opts ? req_opts_replace_str(&opts->state_options_digest, digest, TRIPI_REQ_OPTS_MAX_DIGEST_LEN) : -1;
}

int tripi_req_opts_set_tenant_id(TriPiReqOptions *opts, const char *tenant_id) {
    return opts ? req_opts_replace_str(&opts->tenant_id, tenant_id, TRIPI_REQ_OPTS_MAX_ID_LEN) : -1;
}

int tripi_req_opts_set_conversation_id(TriPiReqOptions *opts, const char *conversation_id) {
    return opts ? req_opts_replace_str(&opts->conversation_id, conversation_id, TRIPI_REQ_OPTS_MAX_ID_LEN) : -1;
}

int tripi_req_opts_set_request_id(TriPiReqOptions *opts, const char *request_id) {
    return opts ? req_opts_replace_str(&opts->request_id, request_id, TRIPI_REQ_OPTS_MAX_ID_LEN) : -1;
}

int tripi_req_opts_set_constraint(TriPiReqOptions *opts, TriPiConstraintKind kind,
                                  const char *spec, size_t spec_len, bool strict) {
    if (!opts) return -1;
    if (kind == TRIPI_CONSTRAINT_NONE) {
        free(opts->constraint_spec);
        opts->constraint_spec     = NULL;
        opts->constraint_spec_len = 0u;
        opts->constraint_kind     = TRIPI_CONSTRAINT_NONE;
        opts->constraint_strict   = false;
        return 0;
    }
    if (kind != TRIPI_CONSTRAINT_JSON_SCHEMA &&
        kind != TRIPI_CONSTRAINT_GBNF &&
        kind != TRIPI_CONSTRAINT_REGEX) {
        return -1;
    }
    if (!spec || spec_len == 0u || spec_len > TRIPI_REQ_OPTS_MAX_SPEC_BYTES) return -1;
    if (memchr(spec, '\0', spec_len) != NULL) return -1;
    char *cp = req_opts_dup_n(spec, spec_len);
    if (!cp) return -1;
    free(opts->constraint_spec);
    opts->constraint_spec     = cp;
    opts->constraint_spec_len = spec_len;
    opts->constraint_kind     = kind;
    opts->constraint_strict   = strict;
    return 0;
}

int tripi_req_opts_add_stop(TriPiReqOptions *opts, const char *stop_str) {
    if (!opts || !stop_str) return -1;
    size_t len = strlen(stop_str);
    if (len > TRIPI_REQ_OPTS_MAX_STOP_LEN) return -1;
    if (opts->n_stop_strings >= TRIPI_REQ_OPTS_MAX_STOPS) return -1;
    char *cp = req_opts_dup_n(stop_str, len);
    if (!cp) return -1;
    char **arr = (char **)realloc(opts->stop_strings, (opts->n_stop_strings + 1u) * sizeof(char *));
    if (!arr) {
        free(cp);
        return -1;
    }
    arr[opts->n_stop_strings] = cp;
    opts->stop_strings = arr;
    opts->n_stop_strings++;
    return 0;
}

int tripi_req_opts_add_logit_bias(TriPiReqOptions *opts, int32_t token_id, float bias) {
    if (!opts || token_id < 0 || !isfinite(bias) || bias < -100.0f || bias > 100.0f) return -1;
    if (opts->n_logit_biases >= TRIPI_REQ_OPTS_MAX_LOGIT_BIAS) return -1;
    for (size_t i = 0; i < opts->n_logit_biases; i++) {
        if (opts->logit_biases[i].token_id == token_id) return -1; /* duplicate */
    }
    TriPiLogitBias *arr = (TriPiLogitBias *)realloc(
        opts->logit_biases, (opts->n_logit_biases + 1u) * sizeof(TriPiLogitBias));
    if (!arr) return -1;
    size_t pos = opts->n_logit_biases;
    while (pos > 0u && arr[pos - 1u].token_id > token_id) {
        arr[pos] = arr[pos - 1u];
        pos--;
    }
    arr[pos].token_id = token_id;
    arr[pos].bias     = bias;
    opts->logit_biases = arr;
    opts->n_logit_biases++;
    return 0;
}

int tripi_req_opts_add_adapter(TriPiReqOptions *opts, const char *adapter_digest, float scale) {
    if (!opts || !adapter_digest || !adapter_digest[0] || !isfinite(scale)) return -1;
    size_t len = strlen(adapter_digest);
    if (len > TRIPI_REQ_OPTS_MAX_DIGEST_LEN) return -1;
    if (opts->n_adapters >= TRIPI_REQ_OPTS_MAX_ADAPTERS) return -1;
    char *cp = req_opts_dup_n(adapter_digest, len);
    if (!cp) return -1;
    TriPiAdapterSpec *arr = (TriPiAdapterSpec *)realloc(
        opts->adapters, (opts->n_adapters + 1u) * sizeof(TriPiAdapterSpec));
    if (!arr) {
        free(cp);
        return -1;
    }
    arr[opts->n_adapters].adapter_digest = cp;
    arr[opts->n_adapters].scale          = scale;
    opts->adapters = arr;
    opts->n_adapters++;
    return 0;
}

/* ============================================================================
 * Canonical Versioned v2 Context & Prefix Key Encoders
 * ============================================================================ */

static void hash_u8(TriPiSha256 *h, uint8_t v) {
    tripi_sha256_update(h, &v, 1u);
}

static void hash_u32_le(TriPiSha256 *h, uint32_t v) {
    uint8_t b[4] = {
        (uint8_t)(v & 0xFFu),
        (uint8_t)((v >> 8) & 0xFFu),
        (uint8_t)((v >> 16) & 0xFFu),
        (uint8_t)((v >> 24) & 0xFFu),
    };
    tripi_sha256_update(h, b, sizeof(b));
}

static void hash_i32_le(TriPiSha256 *h, int32_t v) {
    hash_u32_le(h, (uint32_t)v);
}

static void hash_u64_le(TriPiSha256 *h, uint64_t v) {
    uint8_t b[8] = {
        (uint8_t)(v & 0xFFu),
        (uint8_t)((v >> 8) & 0xFFu),
        (uint8_t)((v >> 16) & 0xFFu),
        (uint8_t)((v >> 24) & 0xFFu),
        (uint8_t)((v >> 32) & 0xFFu),
        (uint8_t)((v >> 40) & 0xFFu),
        (uint8_t)((v >> 48) & 0xFFu),
        (uint8_t)((v >> 56) & 0xFFu),
    };
    tripi_sha256_update(h, b, sizeof(b));
}

static void hash_f32_canon_le(TriPiSha256 *h, float v) {
    if (v == 0.0f) v = 0.0f; /* normalize -0.0f -> +0.0f */
    uint32_t bits = 0;
    memcpy(&bits, &v, sizeof(bits));
    hash_u32_le(h, bits);
}

static void hash_str_lp(TriPiSha256 *h, const char *s) {
    if (!s || !s[0]) {
        hash_u32_le(h, 0u);
        return;
    }
    size_t len = strlen(s);
    uint32_t ulen = (len > 0xFFFFFFFFu) ? 0xFFFFFFFFu : (uint32_t)len;
    hash_u32_le(h, ulen);
    tripi_sha256_update(h, s, (size_t)ulen);
}

static void hash_ctx_core_v2(TriPiSha256 *h,
                             const TriPiEngineInfo *info,
                             const TriPiKeyIdentity *id,
                             const TriPiReqOptions *opts) {
    /* Encoding schema version */
    hash_u32_le(h, TRIPI_KEY_ENCODING_VERSION);

    /* Model, tokenizer, KV geometry, tmax & draft capability identity */
    hash_str_lp(h, info->model_fp);
    hash_str_lp(h, info->tok_fp);
    hash_i32_le(h, info->kv_type);
    hash_i32_le(h, info->kv_window);
    hash_i32_le(h, info->kv_sinks);
    hash_i32_le(h, info->tmax);
    int32_t draft_caps = (info->has_mtp ? 1 : 0) |
                         (info->has_drafter ? 2 : 0) |
                         (info->has_solospec ? 4 : 0);
    hash_i32_le(h, draft_caps);
    hash_u8(h, info->has_lora ? 1u : 0u);
    hash_i32_le(h, (int32_t)info->n_loras);

    /* Template, thinking, media, tenant, conversation & recall boundary identity */
    const char *tmpl = (id && id->template_id && id->template_id[0]) ? id->template_id : "";
    const char *media = (id && id->media_digest && id->media_digest[0]) ? id->media_digest : "";
    const char *tenant = (id && id->tenant_id && id->tenant_id[0])
                       ? id->tenant_id
                       : ((opts && opts->tenant_id && opts->tenant_id[0]) ? opts->tenant_id : "");
    const char *conv = (id && id->conversation_id && id->conversation_id[0])
                     ? id->conversation_id
                     : ((opts && opts->conversation_id && opts->conversation_id[0]) ? opts->conversation_id : "");
    const char *recall = (id && id->recall_digest && id->recall_digest[0]) ? id->recall_digest : "";

    hash_str_lp(h, tmpl);
    hash_u8(h, (id && id->enable_thinking) ? 1u : 0u);
    hash_str_lp(h, media);
    hash_str_lp(h, tenant);
    hash_str_lp(h, conv);
    hash_str_lp(h, recall);

    /* Extensible v2 state-affecting fields (strictly excludes downstream sampling/logprobs/routing) */
    hash_str_lp(h, (opts && opts->model_namespace) ? opts->model_namespace : "");
    hash_str_lp(h, (opts && opts->renderer_digest) ? opts->renderer_digest : "");

    uint32_t n_ad = (opts && opts->adapters && opts->n_adapters > 0u)
                  ? (uint32_t)opts->n_adapters : 0u;
    hash_u32_le(h, n_ad);
    for (uint32_t i = 0; i < n_ad; i++) {
        hash_str_lp(h, opts->adapters[i].adapter_digest);
        hash_f32_canon_le(h, opts->adapters[i].scale);
    }

    hash_u64_le(h, opts ? opts->state_option_flags : 0ULL);
    hash_str_lp(h, (opts && opts->state_options_digest) ? opts->state_options_digest : "");

    /* Prompt-cache salt isolation for nonzero captured_token_origin (zero preserves exact v2 hashes). */
    if (id && id->captured_token_origin != 0) {
        hash_u8(h, 0x4Fu);
        hash_u64_le(h, (uint64_t)id->captured_token_origin);
    }
}

int tripi_req_opts_hash_ctx_key_v2(const TriPiEngineInfo *info,
                                   const TriPiKeyIdentity *id,
                                   const TriPiReqOptions *opts,
                                   char out_hex[TRIPI_SHA256_HEX]) {
    if (!out_hex) return -1;
    out_hex[0] = '\0';
    if (!info) return -1;

    TriPiSha256 h;
    tripi_sha256_init(&h);
    static const char k_dom[] = "tripi.ctx_key.v2";
    tripi_sha256_update(&h, k_dom, sizeof(k_dom));
    hash_ctx_core_v2(&h, info, id, opts);

    uint8_t dig[TRIPI_SHA256_BYTES];
    tripi_sha256_final(&h, dig);
    tripi_sha256_hex(dig, out_hex);
    return 0;
}

int tripi_req_opts_hash_prefix_key_v2(const TriPiEngineInfo *info,
                                      const TriPiKeyIdentity *id,
                                      const TriPiReqOptions *opts,
                                      const int32_t *tokens,
                                      int32_t n_tokens,
                                      char out_hex[TRIPI_SHA256_HEX]) {
    if (!out_hex) return -1;
    out_hex[0] = '\0';
    if (!info || n_tokens < 0 || (n_tokens > 0 && !tokens)) return -1;

    TriPiSha256 h;
    tripi_sha256_init(&h);
    static const char k_dom[] = "tripi.prefix_key.v2";
    tripi_sha256_update(&h, k_dom, sizeof(k_dom));
    hash_ctx_core_v2(&h, info, id, opts);

    hash_u32_le(&h, (uint32_t)n_tokens);
    for (int32_t i = 0; i < n_tokens; i++) {
        hash_i32_le(&h, tokens[i]);
    }

    uint8_t dig[TRIPI_SHA256_BYTES];
    tripi_sha256_final(&h, dig);
    tripi_sha256_hex(dig, out_hex);
    return 0;
}
