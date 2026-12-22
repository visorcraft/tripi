/*
 * tripi_engine_abi.c - Public libtripi_engine ABI implementation and legacy
 *                      compatibility bridge (R4a).
 */
#include "tripi_engine_abi.h"
#include "tripi_engine_c.h"
#include "tripi_req_opts.h"
#include "tripi_config.h"
#include "tripi_registry.h"

#include <limits.h>
#include <stdlib.h>
#include <string.h>

/* Compile-time layout invariants for frozen ABI v1.0 structs and v1.1..v1.3 options. */
_Static_assert(sizeof(TriPiAbiGenOptions) == TRIPI_ABI_GEN_OPTIONS_V1_3_SIZE,
               "TriPiAbiGenOptions v1.3 size must be 128 bytes");
_Static_assert(offsetof(TriPiAbiGenOptions, struct_size) == 0u,
               "TriPiAbiGenOptions.struct_size must be at offset 0");
_Static_assert(offsetof(TriPiAbiGenOptions, abi_version) == 4u,
               "TriPiAbiGenOptions.abi_version must be at offset 4");
_Static_assert(offsetof(TriPiAbiGenOptions, flags) == 8u,
               "TriPiAbiGenOptions.flags must be at offset 8");
_Static_assert(offsetof(TriPiAbiGenOptions, reserved) == TRIPI_ABI_GEN_OPTIONS_HEADER_SIZE,
               "TriPiAbiGenOptions.reserved must start at offset 16");
_Static_assert(offsetof(TriPiAbiGenOptions, min_p) == TRIPI_ABI_GEN_OPTIONS_V1_1_SIZE,
               "TriPiAbiGenOptions v1.3 extension must start at offset 64");
_Static_assert(sizeof(TriPiAbiLogitBias) == 8u,
               "TriPiAbiLogitBias size must be 8 bytes");
#if defined(__LP64__)
_Static_assert(sizeof(TriPiAbiEngineConfig) == 64u,
               "TriPiAbiEngineConfig LP64 size is frozen at 64 bytes");
_Static_assert(sizeof(TriPiAbiGenParams) == 56u,
               "TriPiAbiGenParams LP64 size is frozen at 56 bytes");
_Static_assert(offsetof(TriPiAbiGenParams, n_stop_strings) == 48u,
               "TriPiAbiGenParams.n_stop_strings LP64 offset is frozen at 48 (tail padding 52..55)");
_Static_assert(sizeof(TriPiAbiEngineInfo) == 144u,
               "TriPiAbiEngineInfo LP64 size is frozen at 144 bytes");
_Static_assert(sizeof(TriPiAbiGenStats) == 88u,
               "TriPiAbiGenStats LP64 size is frozen at 88 bytes");
_Static_assert(sizeof(TriPiAbiLogprobAlt) == 24u,
               "TriPiAbiLogprobAlt LP64 size must be 24 bytes");
_Static_assert(sizeof(TriPiAbiTokenLogprob) == 48u,
               "TriPiAbiTokenLogprob LP64 size must be 48 bytes");
_Static_assert(offsetof(TriPiAbiGenOptions, logit_biases) == 96u,
               "TriPiAbiGenOptions.logit_biases LP64 offset must be 96");
_Static_assert(offsetof(TriPiAbiGenOptions, logprob_cb) == 104u,
               "TriPiAbiGenOptions.logprob_cb LP64 offset must be 104");
_Static_assert(offsetof(TriPiAbiGenOptions, logprob_user) == 112u,
               "TriPiAbiGenOptions.logprob_user LP64 offset must be 112");
_Static_assert(offsetof(TriPiAbiGenOptions, reserved_v1_3) == 120u,
               "TriPiAbiGenOptions.reserved_v1_3 LP64 offset must be 120");
#endif

static inline uint32_t abi_read_struct_size(const void *p) {
    uint32_t sz = 0;
    memcpy(&sz, p, sizeof(sz));
    return sz;
}

uint32_t tripi_engine_abi_version(void) {
    return TRIPI_ENGINE_ABI_VERSION;
}

int tripi_engine_check_abi(uint32_t expected_version, uint32_t *out_actual) {
    uint32_t actual = TRIPI_ENGINE_ABI_VERSION;
    if (out_actual) *out_actual = actual;
    uint32_t exp_maj = (expected_version >> 16) & 0xFFFFu;
    uint32_t exp_min = expected_version & 0xFFFFu;
    uint32_t act_maj = (actual >> 16) & 0xFFFFu;
    uint32_t act_min = actual & 0xFFFFu;
    /* Exact major match, runtime minor >= caller minor. */
    if (act_maj != exp_maj || act_min < exp_min) return -1;
    return 0;
}

const char *tripi_engine_version_string(void) {
    return TRIPI_VERSION;
}

void tripi_abi_config_default(TriPiAbiEngineConfig *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->struct_size       = (uint32_t)sizeof(*cfg);
    cfg->n_threads         = 0;
    cfg->tmax              = 4096;
    cfg->kv_type           = -1;
    cfg->kv_window         = 0;
    cfg->kv_sinks          = 0;
    cfg->gpu_head_frac     = 0.0f;
    cfg->npu_policy        = TRIPI_ABI_POLICY_AUTO;
    cfg->gpu_head_policy   = TRIPI_ABI_POLICY_OFF;
    cfg->bounded_kv_policy = TRIPI_ABI_POLICY_OFF;
    cfg->log_plan          = 0;
}

int tripi_abi_config_default_sized(TriPiAbiEngineConfig *cfg, size_t capacity) {
    if (!cfg || capacity < sizeof(*cfg)) return -1;
    tripi_abi_config_default(cfg);
    return 0;
}

void tripi_abi_gen_params_default(TriPiAbiGenParams *params) {
    if (!params) return;
    memset(params, 0, sizeof(*params));
    params->struct_size    = (uint32_t)sizeof(*params);
    params->max_new        = 128;
    params->temperature    = 0.0f;
    params->top_k          = 40;
    params->top_p          = 0.95f;
    params->repeat_penalty = 1.0f;
    params->seed           = 42ULL;
    params->mtp_policy     = TRIPI_ABI_POLICY_OFF;
    params->pld_policy     = TRIPI_ABI_POLICY_OFF;
    params->eagle3_policy  = TRIPI_ABI_POLICY_OFF;
    params->drafter_policy = TRIPI_ABI_POLICY_OFF;
}

int tripi_abi_gen_params_default_sized(TriPiAbiGenParams *params, size_t capacity) {
    if (!params || capacity < sizeof(*params)) return -1;
    tripi_abi_gen_params_default(params);
    return 0;
}

int tripi_abi_gen_options_default_sized(TriPiAbiGenOptions *opts, size_t capacity) {
    if (!opts) return -1;

    TriPiAbiGenOptions tmp;
    memset(&tmp, 0, sizeof(tmp));
    tmp.abi_version = TRIPI_ENGINE_ABI_VERSION;
    tmp.flags       = TRIPI_ABI_GEN_OPT_FLAG_NONE;
    tmp.typical_p   = 1.0f;

    if (capacity == TRIPI_ABI_GEN_OPTIONS_HEADER_SIZE) {
        tmp.struct_size = TRIPI_ABI_GEN_OPTIONS_HEADER_SIZE;
        memcpy((void *)opts, &tmp, TRIPI_ABI_GEN_OPTIONS_HEADER_SIZE);
        return 0;
    }
    if (capacity == TRIPI_ABI_GEN_OPTIONS_V1_1_SIZE) {
        tmp.struct_size = TRIPI_ABI_GEN_OPTIONS_V1_1_SIZE;
        memcpy((void *)opts, &tmp, TRIPI_ABI_GEN_OPTIONS_V1_1_SIZE);
        return 0;
    }
    if (capacity >= TRIPI_ABI_GEN_OPTIONS_V1_3_SIZE) {
        tmp.struct_size = TRIPI_ABI_GEN_OPTIONS_V1_3_SIZE;
        memcpy((void *)opts, &tmp, TRIPI_ABI_GEN_OPTIONS_V1_3_SIZE);
        return 0;
    }
    return -1;
}

static int tripi_abi_validate_gen_options(const TriPiAbiGenOptions *opts,
                                          TriPiAbiGenOptions *out_resolved) {
    if (!out_resolved) return -1;
    memset(out_resolved, 0, sizeof(*out_resolved));
    out_resolved->struct_size = TRIPI_ABI_GEN_OPTIONS_V1_3_SIZE;
    out_resolved->abi_version = TRIPI_ENGINE_ABI_VERSION;
    out_resolved->flags       = TRIPI_ABI_GEN_OPT_FLAG_NONE;
    out_resolved->typical_p   = 1.0f;

    if (!opts) return 0;

    uint32_t opts_size = abi_read_struct_size(opts);
    if (opts_size != TRIPI_ABI_GEN_OPTIONS_HEADER_SIZE &&
        opts_size != TRIPI_ABI_GEN_OPTIONS_V1_1_SIZE &&
        opts_size != TRIPI_ABI_GEN_OPTIONS_V1_3_SIZE) {
        return -1;
    }

    /* Copy only the caller-defined bytes so omitted trailing fields retain defaults. */
    memcpy(out_resolved, (const void *)opts, opts_size);

    uint32_t opt_maj = (out_resolved->abi_version >> 16) & 0xFFFFu;
    uint32_t opt_min = out_resolved->abi_version & 0xFFFFu;
    if (opt_maj != TRIPI_ENGINE_ABI_MAJOR ||
        opt_min < 1u ||
        opt_min > TRIPI_ENGINE_ABI_MINOR) {
        return -1;
    }
    if (opts_size == TRIPI_ABI_GEN_OPTIONS_V1_3_SIZE && opt_min < 3u) {
        return -1;
    }

    /* Reject any unknown option flags cleanly. */
    const uint64_t known_flags = TRIPI_ABI_GEN_OPT_FLAG_NONE;
    if ((out_resolved->flags & ~known_flags) != 0ULL) {
        return -1;
    }

    /* Reserved slots must be zero so future minor versions can adopt them safely. */
    for (size_t i = 0; i < sizeof(out_resolved->reserved) / sizeof(out_resolved->reserved[0]); i++) {
        if (out_resolved->reserved[i] != 0ULL) {
            return -1;
        }
    }
    if (out_resolved->reserved_v1_3 != 0ULL) {
        return -1;
    }
    if (opts_size == TRIPI_ABI_GEN_OPTIONS_V1_3_SIZE) {
        if (out_resolved->logprobs > 1u) return -1;
        if (out_resolved->logprob_cb != NULL && out_resolved->logprobs == 0u) return -1;
    }
    return 0;
}

typedef struct {
    TriPiAbiLogprobCallback cb;
    void                   *user;
} AbiLogprobBridge;

static int abi_logprob_sink_bridge(const TriPiTokenLogprob *entry, void *user) {
    AbiLogprobBridge *br = (AbiLogprobBridge *)user;
    if (!br || !br->cb || !entry) return 0;
    TriPiAbiLogprobAlt alts[TRIPI_REQ_OPTS_MAX_TOP_LOGPROBS];
    int32_t n_alt = entry->n_top_alternatives;
    if (n_alt < 0) n_alt = 0;
    if (n_alt > TRIPI_REQ_OPTS_MAX_TOP_LOGPROBS) n_alt = TRIPI_REQ_OPTS_MAX_TOP_LOGPROBS;
    for (int32_t i = 0; i < n_alt; i++) {
        alts[i].token_id   = entry->top_alternatives[i].token_id;
        alts[i].logprob    = entry->top_alternatives[i].logprob;
        alts[i].utf8_bytes = entry->top_alternatives[i].utf8_bytes;
        alts[i].utf8_len   = entry->top_alternatives[i].utf8_len;
    }
    TriPiAbiTokenLogprob aent;
    memset(&aent, 0, sizeof(aent));
    aent.struct_size        = (uint32_t)sizeof(aent);
    aent.token_id           = entry->token_id;
    aent.utf8_bytes         = entry->utf8_bytes;
    aent.utf8_len           = entry->utf8_len;
    aent.logprob            = entry->logprob;
    aent.draw_prob          = entry->draw_prob;
    aent.top_alternatives   = (n_alt > 0) ? alts : NULL;
    aent.n_top_alternatives = n_alt;
    aent.reserved           = 0u;
    return br->cb(&aent, br->user);
}

TriPiEngine *tripi_abi_engine_create(const TriPiAbiEngineConfig *cfg) {
    if (!cfg || abi_read_struct_size(cfg) != sizeof(*cfg)) return NULL;
    if (!cfg->gguf_path || !cfg->gguf_path[0]) return NULL;

    TriPiEngineConfig ecfg;
    tripi_engine_config_default(&ecfg);
    ecfg.gguf_path         = cfg->gguf_path;
    ecfg.npu_cache_dir     = cfg->npu_cache_dir;
    ecfg.spv_dir           = cfg->spv_dir;
    ecfg.n_threads         = cfg->n_threads;
    ecfg.tmax              = cfg->tmax;
    ecfg.kv_type           = cfg->kv_type;
    ecfg.kv_window         = cfg->kv_window;
    ecfg.kv_sinks          = cfg->kv_sinks;
    ecfg.gpu_head_frac     = cfg->gpu_head_frac;
    ecfg.npu_policy        = (TriPiPolicy)cfg->npu_policy;
    ecfg.gpu_head_policy   = (TriPiPolicy)cfg->gpu_head_policy;
    ecfg.bounded_kv_policy = (TriPiPolicy)cfg->bounded_kv_policy;
    ecfg.log_plan          = cfg->log_plan ? 1 : 0;
    return tripi_engine_create(&ecfg);
}

void tripi_abi_engine_destroy(TriPiEngine *eng) {
    tripi_engine_destroy(eng);
}

void tripi_abi_engine_reset(TriPiEngine *eng) {
    tripi_engine_reset(eng);
}

int tripi_abi_engine_last_error(const TriPiEngine *eng) {
    return tripi_engine_last_error(eng);
}

int tripi_abi_engine_info(const TriPiEngine *eng, TriPiAbiEngineInfo *out) {
    if (!eng || !out || abi_read_struct_size(out) != sizeof(*out)) return -1;
    TriPiEngineInfo info;
    memset(&info, 0, sizeof(info));
    tripi_engine_info(eng, &info);
    memset(out, 0, sizeof(*out));
    out->struct_size  = (uint32_t)sizeof(*out);
    out->family       = (int32_t)info.family;
    memcpy(out->arch, info.arch, sizeof(out->arch));
    out->arch[sizeof(out->arch) - 1] = '\0';
    out->nl           = info.nl;
    out->H            = info.H;
    out->NH           = info.NH;
    out->NKV          = info.NKV;
    out->HD           = info.HD;
    out->NE           = info.NE;
    out->TOPK         = info.TOPK;
    out->FF           = info.FF;
    out->vocab        = info.vocab;
    out->tmax         = info.tmax;
    out->kv_type      = info.kv_type;
    out->kv_bytes     = info.kv_bytes;
    out->has_npu      = info.has_npu;
    out->has_gpu_head = info.has_gpu_head;
    out->has_mtp      = info.has_mtp;
    out->can_batch    = info.can_batch;
    out->load_s       = info.load_s;
    return 0;
}

size_t tripi_abi_engine_resolved_config_json(const TriPiEngine *eng, char *buf, size_t cap) {
    const TriPiResolvedConfig *rc = eng ? tripi_engine_resolved_config(eng) : NULL;
    return tripi_config_format_json(rc, buf, cap);
}

size_t tripi_abi_registry_count(void) {
    return tripi_registry_count();
}

const char *tripi_abi_registry_name(size_t index) {
    const TriPiArchDescriptor *d = tripi_registry_get(index);
    return d ? d->name : NULL;
}

int tripi_abi_engine_prefill(TriPiEngine *eng, const int32_t *ids, int n, int pos0,
                             bool do_head, float *out_h, int32_t *out_tok) {
    return tripi_engine_prefill_ex(eng, ids, n, pos0, do_head, out_h, out_tok);
}

int tripi_abi_engine_step(TriPiEngine *eng, int32_t tok, int pos,
                          float *out_h, int32_t *out_tok) {
    return tripi_engine_step_ex(eng, tok, pos, out_h, out_tok);
}

int tripi_abi_engine_generate_ids(TriPiEngine *eng,
                                  const int32_t *prompt_ids, int n_prompt,
                                  const TriPiAbiGenParams *params,
                                  TriPiAbiTokenCallback cb, void *cb_user,
                                  int32_t **out_ids_opt, int *out_n_ids_opt,
                                  TriPiAbiGenStats *out_stats) {
    if (!eng || !prompt_ids || n_prompt <= 0) return -1;
    if (params && abi_read_struct_size(params) != sizeof(*params)) return -1;
    if (out_stats && abi_read_struct_size(out_stats) != sizeof(*out_stats)) return -1;

    TriPiGenParams gp;
    tripi_gen_params_default(&gp);
    if (params) {
        gp.max_new        = params->max_new;
        gp.temperature    = params->temperature;
        gp.top_k          = params->top_k;
        gp.top_p          = params->top_p;
        gp.repeat_penalty = params->repeat_penalty;
        gp.seed           = params->seed;
        gp.mtp_policy     = (TriPiPolicy)params->mtp_policy;
        gp.pld_policy     = (TriPiPolicy)params->pld_policy;
        gp.eagle3_policy  = (TriPiPolicy)params->eagle3_policy;
        gp.drafter_policy = (TriPiPolicy)params->drafter_policy;
        gp.stop_strings   = params->stop_strings;
        gp.n_stop_strings = params->n_stop_strings;
    }

    TriPiGenStats st;
    memset(&st, 0, sizeof(st));
    int rc = tripi_engine_generate_ids(eng, prompt_ids, n_prompt, &gp,
                                       (TriPiTokenCallback)cb, cb_user,
                                       out_ids_opt, out_n_ids_opt,
                                       out_stats ? &st : NULL);
    if (out_stats) {
        memset(out_stats, 0, sizeof(*out_stats));
        out_stats->struct_size      = (uint32_t)sizeof(*out_stats);
        out_stats->prompt_tokens    = st.prompt_tokens;
        out_stats->generated_tokens = st.generated_tokens;
        out_stats->prefill_s        = st.prefill_s;
        out_stats->decode_s         = st.decode_s;
        out_stats->pp_tps           = st.pp_tps;
        out_stats->decode_tps       = st.decode_tps;
        out_stats->ttft_ms          = st.ttft_ms;
        memcpy(out_stats->finish_reason, st.finish_reason, sizeof(out_stats->finish_reason));
        out_stats->finish_reason[sizeof(out_stats->finish_reason) - 1] = '\0';
    }
    return rc;
}

int tripi_abi_engine_generate_ids_ex(TriPiEngine *eng,
                                     const int32_t *prompt_ids, int n_prompt,
                                     const TriPiAbiGenParams *params,
                                     const TriPiAbiGenOptions *opts,
                                     TriPiAbiTokenCallback cb, void *cb_user,
                                     int32_t **out_ids_opt, int *out_n_ids_opt,
                                     TriPiAbiGenStats *out_stats) {
    if (!eng || !prompt_ids || n_prompt <= 0) return -1;
    if (params && abi_read_struct_size(params) != sizeof(*params)) return -1;
    if (out_stats && abi_read_struct_size(out_stats) != sizeof(*out_stats)) return -1;

    /* NULL opts strictly preserves exact v1.0 generation semantics. */
    if (!opts) {
        return tripi_abi_engine_generate_ids(eng, prompt_ids, n_prompt, params,
                                             cb, cb_user,
                                             out_ids_opt, out_n_ids_opt, out_stats);
    }

    TriPiAbiGenOptions resolved_opts;
    if (tripi_abi_validate_gen_options(opts, &resolved_opts) != 0) {
        return -1;
    }

    TriPiReqOptions req_opts;
    if (tripi_req_opts_from_abi(opts, NULL, &req_opts) != 0) {
        return -1;
    }
    if (req_opts.n_logit_biases > 0u) {
        TriPiEngineInfo einfo;
        memset(&einfo, 0, sizeof(einfo));
        tripi_engine_info(eng, &einfo);
        if (tripi_req_opts_validate(&req_opts, einfo.vocab, NULL, 0) != 0) {
            tripi_req_opts_destroy(&req_opts);
            return -1;
        }
    }

    AbiLogprobBridge lp_bridge;
    if (resolved_opts.logprob_cb != NULL) {
        lp_bridge.cb               = resolved_opts.logprob_cb;
        lp_bridge.user             = resolved_opts.logprob_user;
        req_opts.logprob_sink      = abi_logprob_sink_bridge;
        req_opts.logprob_sink_user = &lp_bridge;
    }

    TriPiGenParams gp;
    tripi_gen_params_default(&gp);
    if (params) {
        gp.max_new        = params->max_new;
        gp.temperature    = params->temperature;
        gp.top_k          = params->top_k;
        gp.top_p          = params->top_p;
        gp.repeat_penalty = params->repeat_penalty;
        gp.seed           = params->seed;
        gp.mtp_policy     = (TriPiPolicy)params->mtp_policy;
        gp.pld_policy     = (TriPiPolicy)params->pld_policy;
        gp.eagle3_policy  = (TriPiPolicy)params->eagle3_policy;
        gp.drafter_policy = (TriPiPolicy)params->drafter_policy;
        gp.stop_strings   = params->stop_strings;
        gp.n_stop_strings = params->n_stop_strings;
    }

    TriPiGenStats st;
    memset(&st, 0, sizeof(st));
    int rc = tripi_engine_generate_ids_opts(eng, prompt_ids, n_prompt, &gp, &req_opts,
                                            (TriPiTokenCallback)cb, cb_user,
                                            out_ids_opt, out_n_ids_opt,
                                            out_stats ? &st : NULL);
    tripi_req_opts_destroy(&req_opts);
    if (out_stats) {
        memset(out_stats, 0, sizeof(*out_stats));
        out_stats->struct_size      = (uint32_t)sizeof(*out_stats);
        out_stats->prompt_tokens    = st.prompt_tokens;
        out_stats->generated_tokens = st.generated_tokens;
        out_stats->prefill_s        = st.prefill_s;
        out_stats->decode_s         = st.decode_s;
        out_stats->pp_tps           = st.pp_tps;
        out_stats->decode_tps       = st.decode_tps;
        out_stats->ttft_ms          = st.ttft_ms;
        memcpy(out_stats->finish_reason, st.finish_reason, sizeof(out_stats->finish_reason));
        out_stats->finish_reason[sizeof(out_stats->finish_reason) - 1] = '\0';
    }
    return rc;
}

static const char ABI_SPIECE_UNDERLINE[3] = { (char)0xE2, (char)0x96, (char)0x81 };

static int abi_parse_hex_byte_token(const char *s, uint32_t len) {
    if (!s || len != 6u || s[0] != '<' || s[1] != '0' || s[2] != 'x' || s[5] != '>') {
        return -1;
    }
    int hi = -1, lo = -1;
    for (int k = 0; k < 2; k++) {
        char c = s[3 + k];
        int v = -1;
        if (c >= '0' && c <= '9') v = c - '0';
        else if (c >= 'a' && c <= 'f') v = 10 + (c - 'a');
        else if (c >= 'A' && c <= 'F') v = 10 + (c - 'A');
        if (v < 0) return -1;
        if (k == 0) hi = v; else lo = v;
    }
    return (hi << 4) | lo;
}

static size_t abi_utf8_decode_one(const char *s, size_t rem, uint32_t *out_cp) {
    uint8_t c0 = (uint8_t)s[0];
    if (c0 < 0x80u) {
        *out_cp = c0;
        return 1u;
    }
    if ((c0 & 0xE0u) == 0xC0u && rem >= 2u && (((uint8_t)s[1] & 0xC0u) == 0x80u)) {
        *out_cp = ((uint32_t)(c0 & 0x1Fu) << 6) | (uint32_t)((uint8_t)s[1] & 0x3Fu);
        return 2u;
    }
    if ((c0 & 0xF0u) == 0xE0u && rem >= 3u &&
        (((uint8_t)s[1] & 0xC0u) == 0x80u) && (((uint8_t)s[2] & 0xC0u) == 0x80u)) {
        *out_cp = ((uint32_t)(c0 & 0x0Fu) << 12) |
                  ((uint32_t)((uint8_t)s[1] & 0x3Fu) << 6) |
                  (uint32_t)((uint8_t)s[2] & 0x3Fu);
        return 3u;
    }
    if ((c0 & 0xF8u) == 0xF0u && rem >= 4u &&
        (((uint8_t)s[1] & 0xC0u) == 0x80u) && (((uint8_t)s[2] & 0xC0u) == 0x80u) &&
        (((uint8_t)s[3] & 0xC0u) == 0x80u)) {
        *out_cp = ((uint32_t)(c0 & 0x07u) << 18) |
                  ((uint32_t)((uint8_t)s[1] & 0x3Fu) << 12) |
                  ((uint32_t)((uint8_t)s[2] & 0x3Fu) << 6) |
                  (uint32_t)((uint8_t)s[3] & 0x3Fu);
        return 4u;
    }
    *out_cp = 0xFFFDu;
    return 1u;
}

/* Exact inverse of GPT-2 bytes_to_unicode() used by TRIPI_TOK_MODE_BPE (stateless, TSan-clean). */
static inline int16_t abi_gpt2_u2b(uint32_t cp) {
    if ((cp >= 0x21u && cp <= 0x7Eu) ||
        (cp >= 0xA1u && cp <= 0xACu) ||
        (cp >= 0xAEu && cp <= 0xFFu)) {
        return (int16_t)cp;
    }
    if (cp >= 256u && cp <= 288u) return (int16_t)(cp - 256u);
    if (cp >= 289u && cp <= 322u) return (int16_t)(0x7Fu + (cp - 289u));
    if (cp == 323u)               return (int16_t)0xAD;
    return -1;
}

int32_t tripi_abi_engine_vocab_size(const TriPiEngine *eng) {
    if (!eng) return -1;
    const TriPiTokenizer *tok = tripi_engine_tokenizer(eng);
    if (tok) {
        int32_t tv = tripi_tok_vocab_size(tok);
        if (tv > 0) return tv;
    }
    TriPiEngineInfo info;
    memset(&info, 0, sizeof(info));
    tripi_engine_info(eng, &info);
    return (info.vocab > 0) ? info.vocab : -1;
}

int tripi_abi_engine_encode(const TriPiEngine *eng,
                            const char *text, size_t text_len,
                            bool add_bos, bool parse_special,
                            int32_t *out_ids, int32_t out_cap,
                            int32_t *out_n_ids) {
    if (!out_n_ids) return TRIPI_ABI_ERR_INVALID_ARG;
    *out_n_ids = 0;

    if (!eng || out_cap < 0) return TRIPI_ABI_ERR_INVALID_ARG;
    if (!out_ids && out_cap > 0) return TRIPI_ABI_ERR_INVALID_ARG;
    if (!text && text_len > 0u) return TRIPI_ABI_ERR_INVALID_ARG;
    if (text_len > (size_t)(INT32_MAX - 1)) return TRIPI_ABI_ERR_OVERFLOW;

    const TriPiTokenizer *tok = tripi_engine_tokenizer(eng);
    if (!tok) return TRIPI_ABI_ERR_NO_TOKENIZER;

    int32_t *tmp_ids = NULL;
    int32_t n = tripi_tok_encode(tok, text ? text : "", text_len,
                                 add_bos ? 1 : 0, parse_special, &tmp_ids);
    if (n < 0 || (n > 0 && !tmp_ids)) {
        free(tmp_ids);
        return TRIPI_ABI_ERR_INTERNAL;
    }

    *out_n_ids = n;

    if (!out_ids) {
        /* Capacity query (out_ids == NULL && out_cap == 0) */
        free(tmp_ids);
        return TRIPI_ABI_OK;
    }
    if (out_cap < n) {
        /* Never silently truncate: write 0 entries, report required count in *out_n_ids */
        free(tmp_ids);
        return TRIPI_ABI_ERR_BUFFER_TOO_SMALL;
    }
    if (n > 0) {
        memcpy(out_ids, tmp_ids, (size_t)n * sizeof(int32_t));
    }
    free(tmp_ids);
    return TRIPI_ABI_OK;
}

int tripi_abi_engine_decode(const TriPiEngine *eng,
                            const int32_t *ids, int32_t n_ids,
                            bool skip_special,
                            char *out_utf8, size_t out_cap,
                            size_t *out_len) {
    if (!out_len) return TRIPI_ABI_ERR_INVALID_ARG;
    *out_len = 0u;

    if (!eng || n_ids < 0) return TRIPI_ABI_ERR_INVALID_ARG;
    if (n_ids > 0 && !ids) return TRIPI_ABI_ERR_INVALID_ARG;
    if (!out_utf8 && out_cap > 0u) return TRIPI_ABI_ERR_INVALID_ARG;

    const TriPiTokenizer *tok = tripi_engine_tokenizer(eng);
    if (!tok) return TRIPI_ABI_ERR_NO_TOKENIZER;

    int32_t vocab = tripi_tok_vocab_size(tok);
    if (vocab <= 0) return TRIPI_ABI_ERR_NO_TOKENIZER;

    for (int32_t i = 0; i < n_ids; i++) {
        if (ids[i] < 0 || ids[i] >= vocab) {
            return TRIPI_ABI_ERR_INVALID_TOKEN_ID;
        }
    }

    if (n_ids == 0) {
        if (out_utf8 && out_cap > 0u) out_utf8[0] = '\0';
        return TRIPI_ABI_OK;
    }

    size_t decoded_len = 0u;
    char *decoded = tripi_tok_decode(tok, ids, n_ids, skip_special, &decoded_len);
    if (!decoded) return TRIPI_ABI_ERR_INTERNAL;

    *out_len = decoded_len;

    if (!out_utf8) {
        /* Capacity query (out_utf8 == NULL && out_cap == 0) */
        free(decoded);
        return TRIPI_ABI_OK;
    }
    if (out_cap < decoded_len) {
        /* Never silently truncate: leave out_utf8 untouched, report exact byte length */
        free(decoded);
        return TRIPI_ABI_ERR_BUFFER_TOO_SMALL;
    }
    if (decoded_len > 0u) {
        memcpy(out_utf8, decoded, decoded_len);
    }
    if (out_cap > decoded_len) {
        out_utf8[decoded_len] = '\0';
    }
    free(decoded);
    return TRIPI_ABI_OK;
}

int tripi_abi_engine_decode_piece(const TriPiEngine *eng,
                                  int32_t token_id,
                                  char *out_bytes, size_t out_cap,
                                  size_t *out_len) {
    if (!out_len) return TRIPI_ABI_ERR_INVALID_ARG;
    *out_len = 0u;

    if (!eng) return TRIPI_ABI_ERR_INVALID_ARG;
    if (!out_bytes && out_cap > 0u) return TRIPI_ABI_ERR_INVALID_ARG;

    const TriPiTokenizer *tok = tripi_engine_tokenizer(eng);
    if (!tok) return TRIPI_ABI_ERR_NO_TOKENIZER;

    int32_t vocab = tripi_tok_vocab_size(tok);
    if (vocab <= 0) return TRIPI_ABI_ERR_NO_TOKENIZER;
    if (token_id < 0 || token_id >= vocab) return TRIPI_ABI_ERR_INVALID_TOKEN_ID;

    uint32_t slen = 0u;
    const char *s = tripi_tok_piece(tok, token_id, &slen);
    if (!s && slen > 0u) return TRIPI_ABI_ERR_INTERNAL;

    if (slen == 0u) {
        if (out_bytes && out_cap > 0u) out_bytes[0] = '\0';
        return TRIPI_ABI_OK;
    }

    char stack_raw[256];
    char *raw = (slen <= sizeof(stack_raw)) ? stack_raw : (char *)malloc((size_t)slen);
    if (!raw) return TRIPI_ABI_ERR_INTERNAL;

    size_t raw_len = 0u;
    TriPiTokMode mode = tripi_tok_mode(tok);

    if (mode == TRIPI_TOK_MODE_BYTES) {
        memcpy(raw, s, slen);
        raw_len = (size_t)slen;
    } else {
        int bv = abi_parse_hex_byte_token(s, slen);
        if (bv >= 0) {
            raw[0] = (char)(uint8_t)bv;
            raw_len = 1u;
        } else if (mode == TRIPI_TOK_MODE_BPE) {
            size_t p = 0u;
            while (p < (size_t)slen) {
                uint32_t cp = 0u;
                size_t cl = abi_utf8_decode_one(s + p, (size_t)slen - p, &cp);
                int16_t b = abi_gpt2_u2b(cp);
                if (b >= 0) {
                    raw[raw_len++] = (char)(uint8_t)b;
                } else {
                    memcpy(raw + raw_len, s + p, cl);
                    raw_len += cl;
                }
                p += cl;
            }
        } else {
            /* TRIPI_TOK_MODE_SPM / TRIPI_TOK_MODE_SPM_BPE */
            size_t p = 0u;
            while (p < (size_t)slen) {
                if (p + 3u <= (size_t)slen && memcmp(s + p, ABI_SPIECE_UNDERLINE, 3u) == 0) {
                    raw[raw_len++] = ' ';
                    p += 3u;
                } else {
                    raw[raw_len++] = s[p++];
                }
            }
        }
    }

    *out_len = raw_len;

    int rc = TRIPI_ABI_OK;
    if (!out_bytes) {
        /* Capacity query (out_bytes == NULL && out_cap == 0) */
        rc = TRIPI_ABI_OK;
    } else if (out_cap < raw_len) {
        /* Never silently truncate */
        rc = TRIPI_ABI_ERR_BUFFER_TOO_SMALL;
    } else {
        if (raw_len > 0u) {
            memcpy(out_bytes, raw, raw_len);
        }
        if (out_cap > raw_len) {
            out_bytes[raw_len] = '\0';
        }
        rc = TRIPI_ABI_OK;
    }

    if (raw != stack_raw) free(raw);
    return rc;
}

void tripi_abi_free(void *ptr) {
    free(ptr);
}
