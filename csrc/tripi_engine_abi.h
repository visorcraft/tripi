/*
 * tripi_engine_abi.h - Narrow, stable public C ABI for libtripi_engine (R4a).
 *
 * Self-contained installed header: depends only on standard C11 headers and
 * tripi_version.h. Uses an opaque TriPiEngine handle, explicit ABI versioning,
 * and size-stamped parameter/info/stats structs for forward compatibility.
 */
#ifndef TRIPI_ENGINE_ABI_H
#define TRIPI_ENGINE_ABI_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "tripi_version.h"

#ifdef __cplusplus
extern "C" {
#endif

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC visibility push(default)
#endif

#define TRIPI_ENGINE_ABI_MAJOR   1u
#define TRIPI_ENGINE_ABI_MINOR   0u
#define TRIPI_ENGINE_ABI_VERSION ((TRIPI_ENGINE_ABI_MAJOR << 16) | TRIPI_ENGINE_ABI_MINOR)

/* Signed policy values matching TriPiPolicy (-1=auto, 0=off, 1=on). */
enum {
    TRIPI_ABI_POLICY_AUTO = -1,
    TRIPI_ABI_POLICY_OFF  =  0,
    TRIPI_ABI_POLICY_ON   =  1,
};

/* Opaque engine handle. */
typedef struct TriPiEngine TriPiEngine;

/* Optional streaming token callback. Return non-zero to cancel generation. */
typedef int (*TriPiAbiTokenCallback)(int32_t token_id, const char *utf8_piece,
                                     size_t piece_len, void *user);

typedef struct {
    uint32_t    struct_size;       /* must be sizeof(TriPiAbiEngineConfig) */
    const char *gguf_path;
    const char *npu_cache_dir;     /* optional */
    const char *spv_dir;           /* optional */
    int32_t     n_threads;         /* 0 = auto */
    int32_t     tmax;              /* default 4096 */
    int32_t     kv_type;           /* -1 = auto, 0 = f16, 1 = q8_0 */
    int32_t     kv_window;         /* 0 = unbounded */
    int32_t     kv_sinks;          /* attention sinks when kv_window > 0 */
    float       gpu_head_frac;     /* 0.0 = CPU head */
    int8_t      npu_policy;        /* TRIPI_ABI_POLICY_* */
    int8_t      gpu_head_policy;   /* TRIPI_ABI_POLICY_* */
    int8_t      bounded_kv_policy; /* TRIPI_ABI_POLICY_* */
    int8_t      log_plan;          /* 1 = log resolved plan & config */
} TriPiAbiEngineConfig;

typedef struct {
    uint32_t    struct_size;       /* must be sizeof(TriPiAbiGenParams) */
    int32_t     max_new;           /* default 128 */
    float       temperature;       /* <= 0.0 for greedy */
    int32_t     top_k;             /* default 40 */
    float       top_p;             /* default 0.95 */
    float       repeat_penalty;    /* default 1.0 */
    uint64_t    seed;              /* default 42 */
    int8_t      mtp_policy;        /* TRIPI_ABI_POLICY_* */
    int8_t      pld_policy;        /* TRIPI_ABI_POLICY_* */
    int8_t      eagle3_policy;     /* TRIPI_ABI_POLICY_* */
    int8_t      drafter_policy;    /* TRIPI_ABI_POLICY_* */
    const char *const *stop_strings;
    int32_t     n_stop_strings;
} TriPiAbiGenParams;

typedef struct {
    uint32_t struct_size;          /* must be sizeof(TriPiAbiEngineInfo) */
    int32_t  family;
    char     arch[64];
    int32_t  nl, H, NH, NKV, HD, NE, TOPK, FF, vocab, tmax;
    int32_t  kv_type;
    uint64_t kv_bytes;
    bool     has_npu;
    bool     has_gpu_head;
    bool     has_mtp;
    bool     can_batch;
    double   load_s;
} TriPiAbiEngineInfo;

typedef struct {
    uint32_t struct_size;          /* must be sizeof(TriPiAbiGenStats) */
    int32_t  prompt_tokens;
    int32_t  generated_tokens;
    double   prefill_s;
    double   decode_s;
    double   pp_tps;
    double   decode_tps;
    double   ttft_ms;
    char     finish_reason[32];
} TriPiAbiGenStats;

/* ABI version & library identity */
uint32_t    tripi_engine_abi_version(void);
int         tripi_engine_check_abi(uint32_t expected_version, uint32_t *out_actual);
const char *tripi_engine_version_string(void);

/* Config / parameter defaults */
void tripi_abi_config_default(TriPiAbiEngineConfig *cfg);
void tripi_abi_gen_params_default(TriPiAbiGenParams *params);

/* Engine lifecycle */
TriPiEngine *tripi_abi_engine_create(const TriPiAbiEngineConfig *cfg);
void         tripi_abi_engine_destroy(TriPiEngine *eng);
void         tripi_abi_engine_reset(TriPiEngine *eng);
int          tripi_abi_engine_last_error(const TriPiEngine *eng);

/* Introspection & resolved config */
int    tripi_abi_engine_info(const TriPiEngine *eng, TriPiAbiEngineInfo *out);
size_t tripi_abi_engine_resolved_config_json(const TriPiEngine *eng, char *buf, size_t cap);
size_t tripi_abi_registry_count(void);
const char *tripi_abi_registry_name(size_t index);

/* Inference operations */
int tripi_abi_engine_prefill(TriPiEngine *eng, const int32_t *ids, int n, int pos0,
                             bool do_head, float *out_h, int32_t *out_tok);
int tripi_abi_engine_step(TriPiEngine *eng, int32_t tok, int pos,
                          float *out_h, int32_t *out_tok);
int tripi_abi_engine_generate_ids(TriPiEngine *eng,
                                  const int32_t *prompt_ids, int n_prompt,
                                  const TriPiAbiGenParams *params,
                                  TriPiAbiTokenCallback cb, void *cb_user,
                                  int32_t **out_ids_opt, int *out_n_ids_opt,
                                  TriPiAbiGenStats *out_stats);

/* Free buffers returned by libtripi_engine (e.g. *out_ids_opt). */
void tripi_abi_free(void *ptr);

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC visibility pop
#endif

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_ENGINE_ABI_H */
