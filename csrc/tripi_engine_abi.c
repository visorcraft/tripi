/*
 * tripi_engine_abi.c - Public libtripi_engine ABI implementation and legacy
 *                      compatibility bridge (R4a).
 */
#include "tripi_engine_abi.h"
#include "tripi_engine_c.h"
#include "tripi_config.h"
#include "tripi_registry.h"

#include <stdlib.h>
#include <string.h>

/* Compile-time layout invariants for frozen ABI v1.0 structs and v1.1 options. */
_Static_assert(sizeof(TriPiAbiGenOptions) == TRIPI_ABI_GEN_OPTIONS_V1_1_SIZE,
               "TriPiAbiGenOptions v1.1 size must be 64 bytes");
_Static_assert(offsetof(TriPiAbiGenOptions, struct_size) == 0u,
               "TriPiAbiGenOptions.struct_size must be at offset 0");
_Static_assert(offsetof(TriPiAbiGenOptions, abi_version) == 4u,
               "TriPiAbiGenOptions.abi_version must be at offset 4");
_Static_assert(offsetof(TriPiAbiGenOptions, flags) == 8u,
               "TriPiAbiGenOptions.flags must be at offset 8");
_Static_assert(offsetof(TriPiAbiGenOptions, reserved) == TRIPI_ABI_GEN_OPTIONS_HEADER_SIZE,
               "TriPiAbiGenOptions.reserved must start at offset 16");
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

    if (capacity == TRIPI_ABI_GEN_OPTIONS_HEADER_SIZE) {
        tmp.struct_size = TRIPI_ABI_GEN_OPTIONS_HEADER_SIZE;
        memcpy((void *)opts, &tmp, TRIPI_ABI_GEN_OPTIONS_HEADER_SIZE);
        return 0;
    }
    if (capacity >= TRIPI_ABI_GEN_OPTIONS_V1_1_SIZE) {
        tmp.struct_size = TRIPI_ABI_GEN_OPTIONS_V1_1_SIZE;
        memcpy((void *)opts, &tmp, TRIPI_ABI_GEN_OPTIONS_V1_1_SIZE);
        return 0;
    }
    return -1;
}

static int tripi_abi_validate_gen_options(const TriPiAbiGenOptions *opts,
                                          TriPiAbiGenOptions *out_resolved) {
    if (!out_resolved) return -1;
    memset(out_resolved, 0, sizeof(*out_resolved));
    out_resolved->struct_size = TRIPI_ABI_GEN_OPTIONS_V1_1_SIZE;
    out_resolved->abi_version = TRIPI_ENGINE_ABI_VERSION;
    out_resolved->flags       = TRIPI_ABI_GEN_OPT_FLAG_NONE;

    if (!opts) return 0;

    uint32_t opts_size = abi_read_struct_size(opts);
    if (opts_size != TRIPI_ABI_GEN_OPTIONS_HEADER_SIZE &&
        opts_size != TRIPI_ABI_GEN_OPTIONS_V1_1_SIZE) {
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

    /* Reject any unknown option flags cleanly. */
    const uint64_t known_flags = TRIPI_ABI_GEN_OPT_FLAG_NONE;
    if ((out_resolved->flags & ~known_flags) != 0ULL) {
        return -1;
    }

    /* Reserved slots must be zero in ABI v1.1 so future minor versions can adopt them safely. */
    for (size_t i = 0; i < sizeof(out_resolved->reserved) / sizeof(out_resolved->reserved[0]); i++) {
        if (out_resolved->reserved[i] != 0ULL) {
            return -1;
        }
    }
    return 0;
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

    TriPiAbiGenOptions resolved_opts;
    if (tripi_abi_validate_gen_options(opts, &resolved_opts) != 0) {
        return -1;
    }
    (void)resolved_opts;

    /* ABI v1.1 defines no active override flags; NULL and validated default options
     * execute with identical semantics to tripi_abi_engine_generate_ids(). */
    return tripi_abi_engine_generate_ids(eng, prompt_ids, n_prompt, params,
                                         cb, cb_user,
                                         out_ids_opt, out_n_ids_opt, out_stats);
}

void tripi_abi_free(void *ptr) {
    free(ptr);
}
