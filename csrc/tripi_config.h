/*
 * tripi_config.h - Typed resolved runtime / model / request configuration (R7).
 *
 * Parses environment compatibility overrides once into instance-owned typed
 * structs with explicit precedence:
 *   explicit API/CLI value > environment variable > architecture/library default.
 *
 * Exposes resolved values and their provenance for plan logging, /health,
 * /metrics, and the public libtripi_engine ABI.
 */
#ifndef TRIPI_CONFIG_H
#define TRIPI_CONFIG_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    TRIPI_CFG_SRC_DEFAULT  = 0,
    TRIPI_CFG_SRC_ENV      = 1,
    TRIPI_CFG_SRC_EXPLICIT = 2,
} TriPiCfgSource;

const char *tripi_cfg_source_name(TriPiCfgSource src);

typedef struct {
    char           models_dir[512];
    char           pack_cache_dir[512];
    char           spv_dir[512];
    char           lib_dir[512];
    char           mongreldb_lib[512];
    char           recall_cpus[64];
    int            npu_cpu;            /* -1 = auto */
    bool           f9_phase_threads;   /* default true */
    bool           par_stats;          /* default false */
    bool           stream_f18;         /* default true */
    bool           sha256_scalar;      /* default false */

    TriPiCfgSource src_models_dir;
    TriPiCfgSource src_pack_cache_dir;
    TriPiCfgSource src_spv_dir;
    TriPiCfgSource src_lib_dir;
    TriPiCfgSource src_f9_phase_threads;
    TriPiCfgSource src_npu_cpu;
} TriPiResolvedRuntimeConfig;

#define TRIPI_PHASE_THREADS_MAX 256

typedef struct {
    int            n_threads;          /* 0 = planner auto, >0 = explicit */
    int            prefill_threads;    /* 0 = unset/auto (uses n_threads/spawned), >0 = active prefill threads */
    int            decode_threads;     /* 0 = unset/auto (uses n_threads/spawned), >0 = active decode threads */
    int            tmax;               /* default 4096 */
    int            kv_type;            /* 0 = f16, 1 = q8_0 */
    int            kv_window;          /* 0 = unbounded */
    int            kv_sinks;           /* default 0 (64 when bounded) */
    float          gpu_head_frac;      /* 0.0 = CPU head */
    char           gpu_head_fmt[32];   /* "auto", "q4", "q8" */
    bool           b6_auto_split;      /* default false */
    int            d27_cpu_verify_max; /* default 0 (off) */
    int            d27_m1_cpu;         /* -1 = auto, 0 = off, 1 = force CPU */
    bool           d27_profile;        /* default false */
    int            qwen35_pack_attn;   /* -1 = auto, 0 = off, 1 = on */
    int            iq1m_fast;          /* -1 = auto, 0 = off, 1 = on */
    int            gpu_chain;          /* -1 = auto, 0 = off, 1 = on */
    bool           g4_profile;         /* default false */
    int            g4_split;           /* -1 = auto */
    bool           kv_only_prefill;    /* default false */
    int            w2_fused_topk;      /* -1 = auto, 0 = off, 1 = on */
    bool           zaya_full_head;     /* default false */
    bool           lora_f32;           /* default false */
    int            sched_mixed_pf_chunk; /* 0 = default */
    bool           sched_adaptive_b;   /* default false */

    TriPiCfgSource src_n_threads;
    TriPiCfgSource src_prefill_threads;
    TriPiCfgSource src_decode_threads;
    TriPiCfgSource src_tmax;
    TriPiCfgSource src_kv_type;
    TriPiCfgSource src_gpu_head_frac;
    TriPiCfgSource src_gpu_head_fmt;
    TriPiCfgSource src_b6_auto_split;
    TriPiCfgSource src_d27_cpu_verify_max;
    TriPiCfgSource src_sched_adaptive_b;
} TriPiModelConfig;

typedef struct {
    bool           spec_gate;          /* default true */
    bool           spec_profile;       /* default false */
    int            zaya_sf_override;   /* -1 = unset, 0 = force off, 1 = force on */
    bool           zaya_sf_enabled;    /* resolved boolean */
    int            g4_tail_aux;        /* default 128 */
    int            eagle3_stream_k;    /* default 1 when has_stream */

    TriPiCfgSource src_spec_gate;
    TriPiCfgSource src_spec_profile;
    TriPiCfgSource src_zaya_sf;
    TriPiCfgSource src_g4_tail_aux;
    TriPiCfgSource src_eagle3_stream_k;
} TriPiRequestConfig;

typedef struct {
    TriPiResolvedRuntimeConfig runtime;
    TriPiModelConfig   model;
    TriPiRequestConfig request;
    bool               initialized;
} TriPiResolvedConfig;

/* Explicit API/CLI input subset for model resolution (avoids header coupling). */
typedef struct {
    int         n_threads;       /* 0 = unset/auto */
    int         prefill_threads; /* <= 0 = unset/auto */
    int         decode_threads;  /* <= 0 = unset/auto */
    int         tmax;            /* <= 0 = unset/default */
    int         kv_type;         /* < 0 = unset/auto (use arch default), 0 = f16, 1 = q8_0 */
    int         kv_window;       /* <= 0 = unset */
    int         kv_sinks;        /* <= 0 = unset */
    float       gpu_head_frac;   /* < 0 = unset, >= 0 = explicit */
    const char *spv_dir;         /* NULL = unset */
} TriPiConfigModelInput;

/* Explicit API/CLI input subset for request resolution. */
typedef struct {
    int  spec_gate;              /* -1 = unset (use env/default), 0 = off, 1 = on */
    int  spec_profile;           /* -1 = unset, 0 = off, 1 = on */
    int  zaya_sf;                /* -1 = unset, 0 = off, 1 = on */
    int  g4_tail_aux;            /* < 0 = unset */
    int  eagle3_stream_k;        /* <= 0 = unset */
    bool has_stream;             /* model streams experts from NVMe */
} TriPiConfigRequestInput;

/* Strict positive decimal integer parser for thread counts: rejects NULL, empty,
 * signs (+/-), whitespace, trailing characters, overflow, or values outside
 * [min_val, max_val]. Returns 0 on success, -1 on failure. */
int tripi_config_parse_thread_count_strict(const char *s, int min_val, int max_val, int *out_val);

/* Strictly parse TRIPI_PREFILL_THREADS and TRIPI_DECODE_THREADS env vars.
 * Unset or empty env leaves corresponding out_* = 0. Non-empty invalid values
 * (zero, negative, non-numeric, whitespace, trailing garbage, overflow, > max)
 * fail closed (returns -1 with diagnostic in err_buf). Set skip_prefill or
 * skip_decode true when explicitly overridden by CLI/catalog/API. */
int tripi_config_parse_phase_threads_env_ex(bool skip_prefill,
                                            bool skip_decode,
                                            int *out_prefill_threads,
                                            int *out_decode_threads,
                                            char *err_buf, size_t err_cap);

/* Runtime config defaults and env resolution (explicit_opt fields beat env). */
void tripi_config_runtime_default(TriPiResolvedRuntimeConfig *out);
void tripi_config_runtime_resolve(const TriPiResolvedRuntimeConfig *explicit_opt, TriPiResolvedRuntimeConfig *out);

/* Model config defaults and env resolution (explicit_opt > env > arch_default_kv_type). */
void tripi_config_model_default(TriPiModelConfig *out);
void tripi_config_model_resolve(const TriPiConfigModelInput *explicit_opt,
                                int arch_default_kv_type,
                                TriPiModelConfig *out);

/* Request config defaults and env resolution (explicit_opt > env > default). */
void tripi_config_request_default(TriPiRequestConfig *out);
void tripi_config_request_resolve(const TriPiConfigRequestInput *explicit_opt,
                                  TriPiRequestConfig *out);

/* Resolve all three layers into a single TriPiResolvedConfig snapshot. */
void tripi_config_resolve_all(const TriPiResolvedRuntimeConfig *rt_explicit_opt,
                              const TriPiConfigModelInput *model_explicit_opt,
                              int arch_default_kv_type,
                              const TriPiConfigRequestInput *req_explicit_opt,
                              TriPiResolvedConfig *out);

/* Format resolved config as a compact JSON object into buf (NUL-terminated).
 * Returns number of bytes written (excluding NUL), or required size if truncated. */
size_t tripi_config_format_json(const TriPiResolvedConfig *cfg, char *buf, size_t cap);

/* Log resolved config summary to stderr alongside [tripi_plan]. */
void tripi_config_log_summary(const char *arch, const TriPiResolvedConfig *cfg);

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_CONFIG_H */
