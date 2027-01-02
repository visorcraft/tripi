/*
 * tripi_config.c - Typed resolved runtime / model / request configuration (R7).
 */
#include "tripi_config.h"

#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

const char *tripi_cfg_source_name(TriPiCfgSource src) {
    switch (src) {
        case TRIPI_CFG_SRC_DEFAULT:  return "default";
        case TRIPI_CFG_SRC_ENV:      return "env";
        case TRIPI_CFG_SRC_EXPLICIT: return "explicit";
    }
    return "unknown";
}

static bool env_nonempty(const char *name, const char **out_val) {
    const char *v = getenv(name);
    if (v && v[0] != '\0') {
        if (out_val) *out_val = v;
        return true;
    }
    return false;
}

static bool parse_env_int(const char *name, int *out_val) {
    const char *v = NULL;
    if (!env_nonempty(name, &v)) return false;
    char *end = NULL;
    long parsed = strtol(v, &end, 10);
    if (end == v) return false;
    *out_val = (int)parsed;
    return true;
}

static bool parse_env_bool(const char *name, bool *out_val) {
    const char *v = NULL;
    if (!env_nonempty(name, &v)) return false;
    if (strcmp(v, "1") == 0 || strcasecmp(v, "true") == 0 || strcasecmp(v, "on") == 0 || strcasecmp(v, "yes") == 0) {
        *out_val = true;
        return true;
    }
    if (strcmp(v, "0") == 0 || strcasecmp(v, "false") == 0 || strcasecmp(v, "off") == 0 || strcasecmp(v, "no") == 0) {
        *out_val = false;
        return true;
    }
    int iv = 0;
    if (parse_env_int(name, &iv)) {
        *out_val = (iv != 0);
        return true;
    }
    return false;
}

static void copy_str(char *dst, size_t cap, const char *src) {
    if (!dst || cap == 0) return;
    if (!src) {
        dst[0] = '\0';
        return;
    }
    snprintf(dst, cap, "%s", src);
}

int tripi_config_parse_thread_count_strict(const char *s, int min_val, int max_val, int *out_val) {
    if (!s || s[0] == '\0' || !out_val || min_val > max_val) return -1;
    for (const char *p = s; *p != '\0'; p++) {
        if (*p < '0' || *p > '9') return -1;
    }
    errno = 0;
    char *end = NULL;
    long long parsed = strtoll(s, &end, 10);
    if (errno == ERANGE || !end || end == s || *end != '\0') return -1;
    if (parsed < (long long)min_val || parsed > (long long)max_val) return -1;
    *out_val = (int)parsed;
    return 0;
}

int tripi_config_parse_phase_threads_env_ex(bool skip_prefill,
                                            bool skip_decode,
                                            int *out_prefill_threads,
                                            int *out_decode_threads,
                                            char *err_buf, size_t err_cap) {
    if (out_prefill_threads) *out_prefill_threads = 0;
    if (out_decode_threads)  *out_decode_threads  = 0;
    if (err_buf && err_cap > 0) err_buf[0] = '\0';

    int pf = 0;
    int dec = 0;
    if (!skip_prefill) {
        const char *v = getenv("TRIPI_PREFILL_THREADS");
        if (v && v[0] != '\0') {
            if (tripi_config_parse_thread_count_strict(v, 1, TRIPI_PHASE_THREADS_MAX, &pf) != 0) {
                if (err_buf && err_cap > 0) {
                    snprintf(err_buf, err_cap,
                             "invalid TRIPI_PREFILL_THREADS='%s' (expected integer in [1, %d])",
                             v, TRIPI_PHASE_THREADS_MAX);
                }
                return -1;
            }
        }
    }
    if (!skip_decode) {
        const char *v = getenv("TRIPI_DECODE_THREADS");
        if (v && v[0] != '\0') {
            if (tripi_config_parse_thread_count_strict(v, 1, TRIPI_PHASE_THREADS_MAX, &dec) != 0) {
                if (err_buf && err_cap > 0) {
                    snprintf(err_buf, err_cap,
                             "invalid TRIPI_DECODE_THREADS='%s' (expected integer in [1, %d])",
                             v, TRIPI_PHASE_THREADS_MAX);
                }
                return -1;
            }
        }
    }
    if (out_prefill_threads) *out_prefill_threads = pf;
    if (out_decode_threads)  *out_decode_threads  = dec;
    return 0;
}

void tripi_config_runtime_default(TriPiResolvedRuntimeConfig *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    out->npu_cpu          = -1;
    out->f9_phase_threads = true;
    out->par_stats        = false;
    out->stream_f18       = true;
    out->sha256_scalar    = false;
}

void tripi_config_runtime_resolve(const TriPiResolvedRuntimeConfig *explicit_opt, TriPiResolvedRuntimeConfig *out) {
    if (!out) return;
    tripi_config_runtime_default(out);

    const char *v = NULL;
    if (env_nonempty("TRIPI_MODELS_DIR", &v)) {
        copy_str(out->models_dir, sizeof(out->models_dir), v);
        out->src_models_dir = TRIPI_CFG_SRC_ENV;
    }
    if (env_nonempty("TRIPI_PACK_CACHE_DIR", &v)) {
        copy_str(out->pack_cache_dir, sizeof(out->pack_cache_dir), v);
        out->src_pack_cache_dir = TRIPI_CFG_SRC_ENV;
    }
    if (env_nonempty("TRIPI_SPV_DIR", &v)) {
        copy_str(out->spv_dir, sizeof(out->spv_dir), v);
        out->src_spv_dir = TRIPI_CFG_SRC_ENV;
    }
    if (env_nonempty("TRIPI_LIB_DIR", &v)) {
        copy_str(out->lib_dir, sizeof(out->lib_dir), v);
        out->src_lib_dir = TRIPI_CFG_SRC_ENV;
    }
    if (env_nonempty("TRIPI_MONGRELDB_LIB", &v)) {
        copy_str(out->mongreldb_lib, sizeof(out->mongreldb_lib), v);
    }
    if (env_nonempty("TRIPI_RECALL_CPUS", &v)) {
        copy_str(out->recall_cpus, sizeof(out->recall_cpus), v);
    }
    if (parse_env_int("TRIPI_NPU_CPU", &out->npu_cpu)) {
        out->src_npu_cpu = TRIPI_CFG_SRC_ENV;
    }
    if (parse_env_bool("TRIPI_F9_PHASE_THREADS", &out->f9_phase_threads)) {
        out->src_f9_phase_threads = TRIPI_CFG_SRC_ENV;
    }
    (void)parse_env_bool("TRIPI_PAR_STATS", &out->par_stats);
    (void)parse_env_bool("TRIPI_STREAM_F18", &out->stream_f18);
    (void)parse_env_bool("TRIPI_SHA256_SCALAR", &out->sha256_scalar);

    /* Explicit API/CLI overrides beat environment variables. */
    if (explicit_opt) {
        if (explicit_opt->models_dir[0]) {
            copy_str(out->models_dir, sizeof(out->models_dir), explicit_opt->models_dir);
            out->src_models_dir = TRIPI_CFG_SRC_EXPLICIT;
        }
        if (explicit_opt->pack_cache_dir[0]) {
            copy_str(out->pack_cache_dir, sizeof(out->pack_cache_dir), explicit_opt->pack_cache_dir);
            out->src_pack_cache_dir = TRIPI_CFG_SRC_EXPLICIT;
        }
        if (explicit_opt->spv_dir[0]) {
            copy_str(out->spv_dir, sizeof(out->spv_dir), explicit_opt->spv_dir);
            out->src_spv_dir = TRIPI_CFG_SRC_EXPLICIT;
        }
        if (explicit_opt->lib_dir[0]) {
            copy_str(out->lib_dir, sizeof(out->lib_dir), explicit_opt->lib_dir);
            out->src_lib_dir = TRIPI_CFG_SRC_EXPLICIT;
        }
        if (explicit_opt->mongreldb_lib[0]) {
            copy_str(out->mongreldb_lib, sizeof(out->mongreldb_lib), explicit_opt->mongreldb_lib);
        }
        if (explicit_opt->recall_cpus[0]) {
            copy_str(out->recall_cpus, sizeof(out->recall_cpus), explicit_opt->recall_cpus);
        }
        if (explicit_opt->npu_cpu >= 0) {
            out->npu_cpu = explicit_opt->npu_cpu;
            out->src_npu_cpu = TRIPI_CFG_SRC_EXPLICIT;
        }
        if (explicit_opt->src_f9_phase_threads == TRIPI_CFG_SRC_EXPLICIT) {
            out->f9_phase_threads = explicit_opt->f9_phase_threads;
            out->src_f9_phase_threads = TRIPI_CFG_SRC_EXPLICIT;
        }
    }
}

void tripi_config_model_default(TriPiModelConfig *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    out->n_threads          = 0;
    out->prefill_threads    = 0;
    out->decode_threads     = 0;
    out->tmax               = 4096;
    out->kv_type            = 0;
    out->kv_window          = 0;
    out->kv_sinks           = 0;
    out->gpu_head_frac      = 0.0f;
    copy_str(out->gpu_head_fmt, sizeof(out->gpu_head_fmt), "auto");
    out->b6_auto_split      = false;
    out->d27_cpu_verify_max = 8;
    out->d27_m1_cpu         = -1;
    out->d27_profile        = false;
    out->qwen35_pack_attn   = -1;
    out->iq1m_fast          = -1;
    out->gpu_chain          = -1;
    out->g4_profile         = false;
    out->g4_split           = -1;
    out->kv_only_prefill    = false;
    out->w2_fused_topk      = -1;
    out->zaya_full_head     = false;
    out->lora_f32           = false;
    out->sched_mixed_pf_chunk = 0;
    out->sched_adaptive_b   = false;
}

void tripi_config_model_resolve(const TriPiConfigModelInput *explicit_opt,
                                int arch_default_kv_type,
                                TriPiModelConfig *out) {
    if (!out) return;
    tripi_config_model_default(out);

    out->kv_type = (arch_default_kv_type == 1) ? 1 : 0;
    out->src_kv_type = TRIPI_CFG_SRC_DEFAULT;

    const char *v = NULL;
    if (env_nonempty("TRIPI_GPU_HEAD_FMT", &v)) {
        copy_str(out->gpu_head_fmt, sizeof(out->gpu_head_fmt), v);
        out->src_gpu_head_fmt = TRIPI_CFG_SRC_ENV;
    }
    if (parse_env_bool("TRIPI_B6_AUTO_SPLIT", &out->b6_auto_split)) {
        out->src_b6_auto_split = TRIPI_CFG_SRC_ENV;
    }
    if (parse_env_int("TRIPI_D27_CPU_VERIFY_MAX", &out->d27_cpu_verify_max)) {
        if (out->d27_cpu_verify_max < 0) out->d27_cpu_verify_max = 0;
        out->src_d27_cpu_verify_max = TRIPI_CFG_SRC_ENV;
    }
    (void)parse_env_int("TRIPI_D27_M1_CPU", &out->d27_m1_cpu);
    (void)parse_env_bool("TRIPI_D27_PROFILE", &out->d27_profile);
    (void)parse_env_int("TRIPI_QWEN35_PACK_ATTN", &out->qwen35_pack_attn);
    (void)parse_env_int("TRIPI_IQ1M_FAST", &out->iq1m_fast);
    (void)parse_env_int("TRIPI_GPU_CHAIN", &out->gpu_chain);
    (void)parse_env_bool("TRIPI_G4_PROFILE", &out->g4_profile);
    (void)parse_env_int("TRIPI_G4_SPLIT", &out->g4_split);
    (void)parse_env_bool("TRIPI_KV_ONLY_PREFILL", &out->kv_only_prefill);
    (void)parse_env_int("TRIPI_W2_FUSED_TOPK", &out->w2_fused_topk);
    (void)parse_env_bool("TRIPI_ZAYA_FULL_HEAD", &out->zaya_full_head);
    if (env_nonempty("TRIPI_LORA_F32", &v)) {
        out->lora_f32 = true;
    }
    (void)parse_env_int("TRIPI_SCHED_MIXED_PF_CHUNK", &out->sched_mixed_pf_chunk);
    if (parse_env_bool("TRIPI_SCHED_ADAPTIVE_B", &out->sched_adaptive_b)) {
        out->src_sched_adaptive_b = TRIPI_CFG_SRC_ENV;
    }

    int env_kv = -1;
    if (parse_env_int("TRIPI_KV_TYPE", &env_kv) && (env_kv == 0 || env_kv == 1)) {
        out->kv_type = env_kv;
        out->src_kv_type = TRIPI_CFG_SRC_ENV;
    }
    int env_nt = 0;
    if (parse_env_int("TRIPI_N_THREADS", &env_nt) && env_nt > 0) {
        out->n_threads = env_nt;
        out->src_n_threads = TRIPI_CFG_SRC_ENV;
    }
    int env_pf = 0;
    if (env_nonempty("TRIPI_PREFILL_THREADS", &v) &&
        tripi_config_parse_thread_count_strict(v, 1, TRIPI_PHASE_THREADS_MAX, &env_pf) == 0) {
        out->prefill_threads = env_pf;
        out->src_prefill_threads = TRIPI_CFG_SRC_ENV;
    }
    int env_dec = 0;
    if (env_nonempty("TRIPI_DECODE_THREADS", &v) &&
        tripi_config_parse_thread_count_strict(v, 1, TRIPI_PHASE_THREADS_MAX, &env_dec) == 0) {
        out->decode_threads = env_dec;
        out->src_decode_threads = TRIPI_CFG_SRC_ENV;
    }
    int env_tmax = 0;
    if (parse_env_int("TRIPI_TMAX", &env_tmax) && env_tmax > 0) {
        out->tmax = env_tmax;
        out->src_tmax = TRIPI_CFG_SRC_ENV;
    }

    /* Explicit API/CLI values ALWAYS take precedence over env and defaults. */
    if (explicit_opt) {
        if (explicit_opt->n_threads > 0) {
            out->n_threads = explicit_opt->n_threads;
            out->src_n_threads = TRIPI_CFG_SRC_EXPLICIT;
        }
        if (explicit_opt->prefill_threads > 0) {
            out->prefill_threads = explicit_opt->prefill_threads;
            out->src_prefill_threads = TRIPI_CFG_SRC_EXPLICIT;
        }
        if (explicit_opt->decode_threads > 0) {
            out->decode_threads = explicit_opt->decode_threads;
            out->src_decode_threads = TRIPI_CFG_SRC_EXPLICIT;
        }
        if (explicit_opt->tmax > 0) {
            out->tmax = explicit_opt->tmax;
            out->src_tmax = TRIPI_CFG_SRC_EXPLICIT;
        }
        if (explicit_opt->kv_type == 0 || explicit_opt->kv_type == 1) {
            out->kv_type = explicit_opt->kv_type;
            out->src_kv_type = TRIPI_CFG_SRC_EXPLICIT;
        }
        if (explicit_opt->kv_window > 0) {
            out->kv_window = explicit_opt->kv_window;
        }
        if (explicit_opt->kv_sinks > 0) {
            out->kv_sinks = explicit_opt->kv_sinks;
        }
        if (explicit_opt->gpu_head_frac >= 0.0f) {
            out->gpu_head_frac = explicit_opt->gpu_head_frac;
            out->src_gpu_head_frac = TRIPI_CFG_SRC_EXPLICIT;
        }
    }
}

void tripi_config_request_default(TriPiRequestConfig *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    out->spec_gate        = true;
    out->spec_profile     = false;
    out->zaya_sf_override = -1;
    out->zaya_sf_enabled  = false;
    out->g4_tail_aux      = 128;
    out->eagle3_stream_k  = 1;
}

void tripi_config_request_resolve(const TriPiConfigRequestInput *explicit_opt,
                                  TriPiRequestConfig *out) {
    if (!out) return;
    tripi_config_request_default(out);

    bool env_b = false;
    int  env_i = 0;

    if (parse_env_bool("TRIPI_SPEC_GATE", &env_b)) {
        out->spec_gate = env_b;
        out->src_spec_gate = TRIPI_CFG_SRC_ENV;
    }
    if (parse_env_bool("TRIPI_SPEC_PROFILE", &env_b)) {
        out->spec_profile = env_b;
        out->src_spec_profile = TRIPI_CFG_SRC_ENV;
    }
    if (parse_env_int("TRIPI_ZAYA_SF", &env_i)) {
        out->zaya_sf_override = (env_i > 0) ? 1 : 0;
        out->zaya_sf_enabled  = (env_i > 0);
        out->src_zaya_sf      = TRIPI_CFG_SRC_ENV;
    }
    if (parse_env_int("TRIPI_G4_TAIL_AUX", &env_i)) {
        out->g4_tail_aux = env_i;
        out->src_g4_tail_aux = TRIPI_CFG_SRC_ENV;
    }
    if (parse_env_int("TRIPI_EAGLE3_STREAM_K", &env_i) && env_i > 0) {
        out->eagle3_stream_k = env_i;
        out->src_eagle3_stream_k = TRIPI_CFG_SRC_ENV;
    }

    /* Explicit API/CLI values beat env. */
    if (explicit_opt) {
        if (explicit_opt->spec_gate == 0 || explicit_opt->spec_gate == 1) {
            out->spec_gate = (explicit_opt->spec_gate != 0);
            out->src_spec_gate = TRIPI_CFG_SRC_EXPLICIT;
        }
        if (explicit_opt->spec_profile == 0 || explicit_opt->spec_profile == 1) {
            out->spec_profile = (explicit_opt->spec_profile != 0);
            out->src_spec_profile = TRIPI_CFG_SRC_EXPLICIT;
        }
        if (explicit_opt->zaya_sf == 0 || explicit_opt->zaya_sf == 1) {
            out->zaya_sf_override = explicit_opt->zaya_sf;
            out->zaya_sf_enabled  = (explicit_opt->zaya_sf != 0);
            out->src_zaya_sf      = TRIPI_CFG_SRC_EXPLICIT;
        }
        if (explicit_opt->g4_tail_aux >= 0) {
            out->g4_tail_aux = explicit_opt->g4_tail_aux;
            out->src_g4_tail_aux = TRIPI_CFG_SRC_EXPLICIT;
        }
        if (explicit_opt->eagle3_stream_k > 0) {
            out->eagle3_stream_k = explicit_opt->eagle3_stream_k;
            out->src_eagle3_stream_k = TRIPI_CFG_SRC_EXPLICIT;
        }
    }
}

void tripi_config_resolve_all(const TriPiResolvedRuntimeConfig *rt_explicit_opt,
                              const TriPiConfigModelInput *model_explicit_opt,
                              int arch_default_kv_type,
                              const TriPiConfigRequestInput *req_explicit_opt,
                              TriPiResolvedConfig *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    TriPiResolvedRuntimeConfig rt_exp;
    const TriPiResolvedRuntimeConfig *rt_ptr = rt_explicit_opt;
    if (model_explicit_opt && model_explicit_opt->spv_dir && model_explicit_opt->spv_dir[0]) {
        if (rt_explicit_opt) rt_exp = *rt_explicit_opt;
        else tripi_config_runtime_default(&rt_exp);
        if (!rt_exp.spv_dir[0]) {
            copy_str(rt_exp.spv_dir, sizeof(rt_exp.spv_dir), model_explicit_opt->spv_dir);
        }
        rt_ptr = &rt_exp;
    }
    tripi_config_runtime_resolve(rt_ptr, &out->runtime);
    tripi_config_model_resolve(model_explicit_opt, arch_default_kv_type, &out->model);
    tripi_config_request_resolve(req_explicit_opt, &out->request);
    out->initialized = true;
}

static size_t append_json_escaped(char *buf, size_t cap, size_t pos, const char *s) {
    if (!s) s = "";
    if (pos + 1 < cap) buf[pos] = '"';
    pos++;
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        unsigned char c = *p;
        if (c == '"' || c == '\\') {
            if (pos + 2 < cap) { buf[pos] = '\\'; buf[pos + 1] = (char)c; }
            pos += 2;
        } else if (c < 0x20) {
            char tmp[8];
            int n = snprintf(tmp, sizeof(tmp), "\\u%04x", (unsigned)c);
            if (n > 0) {
                if (pos + (size_t)n < cap) memcpy(buf + pos, tmp, (size_t)n);
                pos += (size_t)n;
            }
        } else {
            if (pos + 1 < cap) buf[pos] = (char)c;
            pos++;
        }
    }
    if (pos + 1 < cap) buf[pos] = '"';
    pos++;
    if (cap > 0) buf[pos < cap ? pos : cap - 1] = '\0';
    return pos;
}

size_t tripi_config_format_json(const TriPiResolvedConfig *cfg, char *buf, size_t cap) {
    if (!cfg) {
        if (buf && cap > 0) snprintf(buf, cap, "{}");
        return 2;
    }
    size_t pos = 0;
    int n = snprintf(buf ? buf + pos : NULL, (buf && pos < cap) ? cap - pos : 0,
        "{\"kv_type\":\"%s\",\"kv_src\":\"%s\",\"n_threads\":%d,\"n_threads_src\":\"%s\","
        "\"prefill_threads\":%d,\"prefill_threads_src\":\"%s\","
        "\"decode_threads\":%d,\"decode_threads_src\":\"%s\","
        "\"tmax\":%d,\"gpu_head_frac\":%.3f,\"gpu_head_fmt\":",
        cfg->model.kv_type == 1 ? "q8_0" : "f16",
        tripi_cfg_source_name(cfg->model.src_kv_type),
        cfg->model.n_threads,
        tripi_cfg_source_name(cfg->model.src_n_threads),
        cfg->model.prefill_threads,
        tripi_cfg_source_name(cfg->model.src_prefill_threads),
        cfg->model.decode_threads,
        tripi_cfg_source_name(cfg->model.src_decode_threads),
        cfg->model.tmax,
        (double)cfg->model.gpu_head_frac);
    if (n > 0) pos += (size_t)n;
    pos = append_json_escaped(buf, cap, pos, cfg->model.gpu_head_fmt);

    n = snprintf(buf && pos < cap ? buf + pos : NULL, (buf && pos < cap) ? cap - pos : 0,
        ",\"f9_phase_threads\":%s,\"b6_auto_split\":%s,\"d27_cpu_verify_max\":%d,"
        "\"sched_adaptive_b\":%s,\"spec_gate\":%s,\"spec_gate_src\":\"%s\","
        "\"spec_profile\":%s,\"g4_tail_aux\":%d,\"eagle3_stream_k\":%d}",
        cfg->runtime.f9_phase_threads ? "true" : "false",
        cfg->model.b6_auto_split ? "true" : "false",
        cfg->model.d27_cpu_verify_max,
        cfg->model.sched_adaptive_b ? "true" : "false",
        cfg->request.spec_gate ? "true" : "false",
        tripi_cfg_source_name(cfg->request.src_spec_gate),
        cfg->request.spec_profile ? "true" : "false",
        cfg->request.g4_tail_aux,
        cfg->request.eagle3_stream_k);
    if (n > 0) pos += (size_t)n;
    if (buf && cap > 0) buf[pos < cap ? pos : cap - 1] = '\0';
    return pos;
}

void tripi_config_log_summary(const char *arch, const TriPiResolvedConfig *cfg) {
    if (!cfg || !cfg->initialized) return;
    fprintf(stderr,
            "[tripi_cfg] arch=%s kv=%s(%s) nt=%d(%s) pf_nt=%d(%s) dec_nt=%d(%s) tmax=%d gpu_fmt=%s "
            "f9_phase=%d(%s) b6_auto=%d d27_cv=%d spec_gate=%d(%s) adaptive_b=%d\n",
            arch ? arch : "?",
            cfg->model.kv_type == 1 ? "q8_0" : "f16",
            tripi_cfg_source_name(cfg->model.src_kv_type),
            cfg->model.n_threads,
            tripi_cfg_source_name(cfg->model.src_n_threads),
            cfg->model.prefill_threads,
            tripi_cfg_source_name(cfg->model.src_prefill_threads),
            cfg->model.decode_threads,
            tripi_cfg_source_name(cfg->model.src_decode_threads),
            cfg->model.tmax,
            cfg->model.gpu_head_fmt,
            cfg->runtime.f9_phase_threads ? 1 : 0,
            tripi_cfg_source_name(cfg->runtime.src_f9_phase_threads),
            cfg->model.b6_auto_split ? 1 : 0,
            cfg->model.d27_cpu_verify_max,
            cfg->request.spec_gate ? 1 : 0,
            tripi_cfg_source_name(cfg->request.src_spec_gate),
            cfg->model.sched_adaptive_b ? 1 : 0);
}
