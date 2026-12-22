/*
 * abi_v1_0_snapshot.h - Frozen TriPi ABI v1.0 (baseline v1.15.2) header snapshot
 *                       and LP64 (x86_64 & AArch64) layout/offset assertions.
 *
 * Dual-purpose verification header:
 *   1. Define TRIPI_ABI_V1_0_STANDALONE_CLIENT before including this header
 *      (without tripi_engine_abi.h) to compile an unmodified v1.0 legacy binary
 *      strictly against the frozen v1.0 surface and symbol set.
 *   2. Include after tripi_engine_abi.h, tripi_engine_c.h, and tripi_stream.h
 *      to compile-time assert that every frozen v1.0 narrow ABI struct, legacy
 *      engine struct, and 312-byte TriPiStreamStats preserves identical size,
 *      alignment, field offsets, and untouched padding on both x86_64 and AArch64.
 */
#ifndef TRIPI_ABI_V1_0_SNAPSHOT_H
#define TRIPI_ABI_V1_0_SNAPSHOT_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define TRIPI_ABI_V1_0_MAJOR   1u
#define TRIPI_ABI_V1_0_MINOR   0u
#define TRIPI_ABI_V1_0_VERSION ((TRIPI_ABI_V1_0_MAJOR << 16) | TRIPI_ABI_V1_0_MINOR)

/* Frozen v1.0 narrow ABI structs (exact copy of v1.15.2 csrc/tripi_engine_abi.h) */
typedef int (*TriPiAbiV1_0_TokenCallback)(int32_t token_id, const char *utf8_piece,
                                          size_t piece_len, void *user);

typedef struct {
    uint32_t    struct_size;
    const char *gguf_path;
    const char *npu_cache_dir;
    const char *spv_dir;
    int32_t     n_threads;
    int32_t     tmax;
    int32_t     kv_type;
    int32_t     kv_window;
    int32_t     kv_sinks;
    float       gpu_head_frac;
    int8_t      npu_policy;
    int8_t      gpu_head_policy;
    int8_t      bounded_kv_policy;
    int8_t      log_plan;
} TriPiAbiV1_0_EngineConfig;

typedef struct {
    uint32_t    struct_size;
    int32_t     max_new;
    float       temperature;
    int32_t     top_k;
    float       top_p;
    float       repeat_penalty;
    uint64_t    seed;
    int8_t      mtp_policy;
    int8_t      pld_policy;
    int8_t      eagle3_policy;
    int8_t      drafter_policy;
    const char *const *stop_strings;
    int32_t     n_stop_strings;
} TriPiAbiV1_0_GenParams;

typedef struct {
    uint32_t struct_size;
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
} TriPiAbiV1_0_EngineInfo;

typedef struct {
    uint32_t struct_size;
    int32_t  prompt_tokens;
    int32_t  generated_tokens;
    double   prefill_s;
    double   decode_s;
    double   pp_tps;
    double   decode_tps;
    double   ttft_ms;
    char     finish_reason[32];
} TriPiAbiV1_0_GenStats;

/* Standalone frozen v1.0 public API surface for legacy-binary compatibility builds. */
#ifdef TRIPI_ABI_V1_0_STANDALONE_CLIENT

#ifdef TRIPI_ENGINE_ABI_H
#error "Do not include tripi_engine_abi.h with TRIPI_ABI_V1_0_STANDALONE_CLIENT"
#endif

#define TRIPI_ENGINE_ABI_MAJOR   TRIPI_ABI_V1_0_MAJOR
#define TRIPI_ENGINE_ABI_MINOR   TRIPI_ABI_V1_0_MINOR
#define TRIPI_ENGINE_ABI_VERSION TRIPI_ABI_V1_0_VERSION

enum {
    TRIPI_ABI_POLICY_AUTO = -1,
    TRIPI_ABI_POLICY_OFF  =  0,
    TRIPI_ABI_POLICY_ON   =  1,
};

typedef struct TriPiEngine TriPiEngine;

typedef TriPiAbiV1_0_TokenCallback TriPiAbiTokenCallback;
typedef TriPiAbiV1_0_EngineConfig  TriPiAbiEngineConfig;
typedef TriPiAbiV1_0_GenParams     TriPiAbiGenParams;
typedef TriPiAbiV1_0_EngineInfo    TriPiAbiEngineInfo;
typedef TriPiAbiV1_0_GenStats      TriPiAbiGenStats;

uint32_t    tripi_engine_abi_version(void);
int         tripi_engine_check_abi(uint32_t expected_version, uint32_t *out_actual);
const char *tripi_engine_version_string(void);

void tripi_abi_config_default(TriPiAbiEngineConfig *cfg);
void tripi_abi_gen_params_default(TriPiAbiGenParams *params);

TriPiEngine *tripi_abi_engine_create(const TriPiAbiEngineConfig *cfg);
void         tripi_abi_engine_destroy(TriPiEngine *eng);
void         tripi_abi_engine_reset(TriPiEngine *eng);
int          tripi_abi_engine_last_error(const TriPiEngine *eng);

int         tripi_abi_engine_info(const TriPiEngine *eng, TriPiAbiEngineInfo *out);
size_t      tripi_abi_engine_resolved_config_json(const TriPiEngine *eng, char *buf, size_t cap);
size_t      tripi_abi_registry_count(void);
const char *tripi_abi_registry_name(size_t index);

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

void tripi_abi_free(void *ptr);

#endif /* TRIPI_ABI_V1_0_STANDALONE_CLIENT */

/* ============================================================================
 * Frozen LP64 (x86_64 & AArch64 Linux) size, alignment, and field offset checks
 * ============================================================================ */
#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L && defined(__LP64__)

#define TRIPI_ABI_ASSERT_STRUCT(T, sz, al) \
    _Static_assert(sizeof(T) == (sz), #T " sizeof mismatch"); \
    _Static_assert(_Alignof(T) == (al), #T " alignof mismatch")

#define TRIPI_ABI_ASSERT_FIELD(T, f, off, sz) \
    _Static_assert(offsetof(T, f) == (off), #T "." #f " offset mismatch"); \
    _Static_assert(sizeof(((T *)0)->f) == (sz), #T "." #f " size mismatch")

#define TRIPI_ABI_ASSERT_FIELD_MATCH(Tcur, Tsnap, f) \
    _Static_assert(offsetof(Tcur, f) == offsetof(Tsnap, f), #Tcur "." #f " offset drifted from v1.0"); \
    _Static_assert(sizeof(((Tcur *)0)->f) == sizeof(((Tsnap *)0)->f), #Tcur "." #f " size drifted from v1.0")

/* ---- Snapshot v1.0 structs themselves ---- */
TRIPI_ABI_ASSERT_STRUCT(TriPiAbiV1_0_EngineConfig, 64u, 8u);
TRIPI_ABI_ASSERT_FIELD(TriPiAbiV1_0_EngineConfig, struct_size,       0u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiAbiV1_0_EngineConfig, gguf_path,         8u,  8u);
TRIPI_ABI_ASSERT_FIELD(TriPiAbiV1_0_EngineConfig, npu_cache_dir,    16u,  8u);
TRIPI_ABI_ASSERT_FIELD(TriPiAbiV1_0_EngineConfig, spv_dir,          24u,  8u);
TRIPI_ABI_ASSERT_FIELD(TriPiAbiV1_0_EngineConfig, n_threads,        32u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiAbiV1_0_EngineConfig, tmax,             36u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiAbiV1_0_EngineConfig, kv_type,          40u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiAbiV1_0_EngineConfig, kv_window,        44u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiAbiV1_0_EngineConfig, kv_sinks,         48u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiAbiV1_0_EngineConfig, gpu_head_frac,    52u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiAbiV1_0_EngineConfig, npu_policy,       56u,  1u);
TRIPI_ABI_ASSERT_FIELD(TriPiAbiV1_0_EngineConfig, gpu_head_policy,  57u,  1u);
TRIPI_ABI_ASSERT_FIELD(TriPiAbiV1_0_EngineConfig, bounded_kv_policy,58u,  1u);
TRIPI_ABI_ASSERT_FIELD(TriPiAbiV1_0_EngineConfig, log_plan,         59u,  1u);
/* Frozen tail padding: bytes [60..63] MUST NOT be reused. */

TRIPI_ABI_ASSERT_STRUCT(TriPiAbiV1_0_GenParams, 56u, 8u);
TRIPI_ABI_ASSERT_FIELD(TriPiAbiV1_0_GenParams, struct_size,    0u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiAbiV1_0_GenParams, max_new,        4u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiAbiV1_0_GenParams, temperature,    8u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiAbiV1_0_GenParams, top_k,         12u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiAbiV1_0_GenParams, top_p,         16u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiAbiV1_0_GenParams, repeat_penalty,20u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiAbiV1_0_GenParams, seed,          24u,  8u);
TRIPI_ABI_ASSERT_FIELD(TriPiAbiV1_0_GenParams, mtp_policy,    32u,  1u);
TRIPI_ABI_ASSERT_FIELD(TriPiAbiV1_0_GenParams, pld_policy,    33u,  1u);
TRIPI_ABI_ASSERT_FIELD(TriPiAbiV1_0_GenParams, eagle3_policy, 34u,  1u);
TRIPI_ABI_ASSERT_FIELD(TriPiAbiV1_0_GenParams, drafter_policy,35u,  1u);
TRIPI_ABI_ASSERT_FIELD(TriPiAbiV1_0_GenParams, stop_strings,  40u,  8u);
TRIPI_ABI_ASSERT_FIELD(TriPiAbiV1_0_GenParams, n_stop_strings,48u,  4u);
/* Frozen tail padding: last 4 bytes [52..55] of 56-byte LP64 layout MUST NOT be reused. */

TRIPI_ABI_ASSERT_STRUCT(TriPiAbiV1_0_EngineInfo, 144u, 8u);
TRIPI_ABI_ASSERT_FIELD(TriPiAbiV1_0_EngineInfo, struct_size,  0u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiAbiV1_0_EngineInfo, family,       4u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiAbiV1_0_EngineInfo, arch,         8u, 64u);
TRIPI_ABI_ASSERT_FIELD(TriPiAbiV1_0_EngineInfo, nl,          72u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiAbiV1_0_EngineInfo, H,           76u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiAbiV1_0_EngineInfo, NH,          80u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiAbiV1_0_EngineInfo, NKV,         84u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiAbiV1_0_EngineInfo, HD,          88u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiAbiV1_0_EngineInfo, NE,          92u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiAbiV1_0_EngineInfo, TOPK,        96u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiAbiV1_0_EngineInfo, FF,         100u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiAbiV1_0_EngineInfo, vocab,      104u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiAbiV1_0_EngineInfo, tmax,       108u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiAbiV1_0_EngineInfo, kv_type,    112u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiAbiV1_0_EngineInfo, kv_bytes,   120u,  8u);
TRIPI_ABI_ASSERT_FIELD(TriPiAbiV1_0_EngineInfo, has_npu,    128u,  1u);
TRIPI_ABI_ASSERT_FIELD(TriPiAbiV1_0_EngineInfo, has_gpu_head,129u, 1u);
TRIPI_ABI_ASSERT_FIELD(TriPiAbiV1_0_EngineInfo, has_mtp,    130u,  1u);
TRIPI_ABI_ASSERT_FIELD(TriPiAbiV1_0_EngineInfo, can_batch,  131u,  1u);
TRIPI_ABI_ASSERT_FIELD(TriPiAbiV1_0_EngineInfo, load_s,     136u,  8u);

TRIPI_ABI_ASSERT_STRUCT(TriPiAbiV1_0_GenStats, 88u, 8u);
TRIPI_ABI_ASSERT_FIELD(TriPiAbiV1_0_GenStats, struct_size,      0u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiAbiV1_0_GenStats, prompt_tokens,    4u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiAbiV1_0_GenStats, generated_tokens, 8u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiAbiV1_0_GenStats, prefill_s,       16u,  8u);
TRIPI_ABI_ASSERT_FIELD(TriPiAbiV1_0_GenStats, decode_s,        24u,  8u);
TRIPI_ABI_ASSERT_FIELD(TriPiAbiV1_0_GenStats, pp_tps,          32u,  8u);
TRIPI_ABI_ASSERT_FIELD(TriPiAbiV1_0_GenStats, decode_tps,      40u,  8u);
TRIPI_ABI_ASSERT_FIELD(TriPiAbiV1_0_GenStats, ttft_ms,         48u,  8u);
TRIPI_ABI_ASSERT_FIELD(TriPiAbiV1_0_GenStats, finish_reason,   56u, 32u);

/* ---- Live narrow public ABI (tripi_engine_abi.h) vs v1.0 snapshot ---- */
#ifdef TRIPI_ENGINE_ABI_H
_Static_assert(sizeof(TriPiAbiEngineConfig) == sizeof(TriPiAbiV1_0_EngineConfig),
               "TriPiAbiEngineConfig size drifted from v1.0");
_Static_assert(_Alignof(TriPiAbiEngineConfig) == _Alignof(TriPiAbiV1_0_EngineConfig),
               "TriPiAbiEngineConfig alignment drifted from v1.0");
TRIPI_ABI_ASSERT_FIELD_MATCH(TriPiAbiEngineConfig, TriPiAbiV1_0_EngineConfig, struct_size);
TRIPI_ABI_ASSERT_FIELD_MATCH(TriPiAbiEngineConfig, TriPiAbiV1_0_EngineConfig, gguf_path);
TRIPI_ABI_ASSERT_FIELD_MATCH(TriPiAbiEngineConfig, TriPiAbiV1_0_EngineConfig, npu_cache_dir);
TRIPI_ABI_ASSERT_FIELD_MATCH(TriPiAbiEngineConfig, TriPiAbiV1_0_EngineConfig, spv_dir);
TRIPI_ABI_ASSERT_FIELD_MATCH(TriPiAbiEngineConfig, TriPiAbiV1_0_EngineConfig, n_threads);
TRIPI_ABI_ASSERT_FIELD_MATCH(TriPiAbiEngineConfig, TriPiAbiV1_0_EngineConfig, tmax);
TRIPI_ABI_ASSERT_FIELD_MATCH(TriPiAbiEngineConfig, TriPiAbiV1_0_EngineConfig, kv_type);
TRIPI_ABI_ASSERT_FIELD_MATCH(TriPiAbiEngineConfig, TriPiAbiV1_0_EngineConfig, kv_window);
TRIPI_ABI_ASSERT_FIELD_MATCH(TriPiAbiEngineConfig, TriPiAbiV1_0_EngineConfig, kv_sinks);
TRIPI_ABI_ASSERT_FIELD_MATCH(TriPiAbiEngineConfig, TriPiAbiV1_0_EngineConfig, gpu_head_frac);
TRIPI_ABI_ASSERT_FIELD_MATCH(TriPiAbiEngineConfig, TriPiAbiV1_0_EngineConfig, npu_policy);
TRIPI_ABI_ASSERT_FIELD_MATCH(TriPiAbiEngineConfig, TriPiAbiV1_0_EngineConfig, gpu_head_policy);
TRIPI_ABI_ASSERT_FIELD_MATCH(TriPiAbiEngineConfig, TriPiAbiV1_0_EngineConfig, bounded_kv_policy);
TRIPI_ABI_ASSERT_FIELD_MATCH(TriPiAbiEngineConfig, TriPiAbiV1_0_EngineConfig, log_plan);

_Static_assert(sizeof(TriPiAbiGenParams) == sizeof(TriPiAbiV1_0_GenParams),
               "TriPiAbiGenParams size drifted from v1.0");
_Static_assert(_Alignof(TriPiAbiGenParams) == _Alignof(TriPiAbiV1_0_GenParams),
               "TriPiAbiGenParams alignment drifted from v1.0");
TRIPI_ABI_ASSERT_FIELD_MATCH(TriPiAbiGenParams, TriPiAbiV1_0_GenParams, struct_size);
TRIPI_ABI_ASSERT_FIELD_MATCH(TriPiAbiGenParams, TriPiAbiV1_0_GenParams, max_new);
TRIPI_ABI_ASSERT_FIELD_MATCH(TriPiAbiGenParams, TriPiAbiV1_0_GenParams, temperature);
TRIPI_ABI_ASSERT_FIELD_MATCH(TriPiAbiGenParams, TriPiAbiV1_0_GenParams, top_k);
TRIPI_ABI_ASSERT_FIELD_MATCH(TriPiAbiGenParams, TriPiAbiV1_0_GenParams, top_p);
TRIPI_ABI_ASSERT_FIELD_MATCH(TriPiAbiGenParams, TriPiAbiV1_0_GenParams, repeat_penalty);
TRIPI_ABI_ASSERT_FIELD_MATCH(TriPiAbiGenParams, TriPiAbiV1_0_GenParams, seed);
TRIPI_ABI_ASSERT_FIELD_MATCH(TriPiAbiGenParams, TriPiAbiV1_0_GenParams, mtp_policy);
TRIPI_ABI_ASSERT_FIELD_MATCH(TriPiAbiGenParams, TriPiAbiV1_0_GenParams, pld_policy);
TRIPI_ABI_ASSERT_FIELD_MATCH(TriPiAbiGenParams, TriPiAbiV1_0_GenParams, eagle3_policy);
TRIPI_ABI_ASSERT_FIELD_MATCH(TriPiAbiGenParams, TriPiAbiV1_0_GenParams, drafter_policy);
TRIPI_ABI_ASSERT_FIELD_MATCH(TriPiAbiGenParams, TriPiAbiV1_0_GenParams, stop_strings);
TRIPI_ABI_ASSERT_FIELD_MATCH(TriPiAbiGenParams, TriPiAbiV1_0_GenParams, n_stop_strings);

_Static_assert(sizeof(TriPiAbiEngineInfo) == sizeof(TriPiAbiV1_0_EngineInfo),
               "TriPiAbiEngineInfo size drifted from v1.0");
_Static_assert(_Alignof(TriPiAbiEngineInfo) == _Alignof(TriPiAbiV1_0_EngineInfo),
               "TriPiAbiEngineInfo alignment drifted from v1.0");
TRIPI_ABI_ASSERT_FIELD_MATCH(TriPiAbiEngineInfo, TriPiAbiV1_0_EngineInfo, struct_size);
TRIPI_ABI_ASSERT_FIELD_MATCH(TriPiAbiEngineInfo, TriPiAbiV1_0_EngineInfo, family);
TRIPI_ABI_ASSERT_FIELD_MATCH(TriPiAbiEngineInfo, TriPiAbiV1_0_EngineInfo, arch);
TRIPI_ABI_ASSERT_FIELD_MATCH(TriPiAbiEngineInfo, TriPiAbiV1_0_EngineInfo, nl);
TRIPI_ABI_ASSERT_FIELD_MATCH(TriPiAbiEngineInfo, TriPiAbiV1_0_EngineInfo, H);
TRIPI_ABI_ASSERT_FIELD_MATCH(TriPiAbiEngineInfo, TriPiAbiV1_0_EngineInfo, NH);
TRIPI_ABI_ASSERT_FIELD_MATCH(TriPiAbiEngineInfo, TriPiAbiV1_0_EngineInfo, NKV);
TRIPI_ABI_ASSERT_FIELD_MATCH(TriPiAbiEngineInfo, TriPiAbiV1_0_EngineInfo, HD);
TRIPI_ABI_ASSERT_FIELD_MATCH(TriPiAbiEngineInfo, TriPiAbiV1_0_EngineInfo, NE);
TRIPI_ABI_ASSERT_FIELD_MATCH(TriPiAbiEngineInfo, TriPiAbiV1_0_EngineInfo, TOPK);
TRIPI_ABI_ASSERT_FIELD_MATCH(TriPiAbiEngineInfo, TriPiAbiV1_0_EngineInfo, FF);
TRIPI_ABI_ASSERT_FIELD_MATCH(TriPiAbiEngineInfo, TriPiAbiV1_0_EngineInfo, vocab);
TRIPI_ABI_ASSERT_FIELD_MATCH(TriPiAbiEngineInfo, TriPiAbiV1_0_EngineInfo, tmax);
TRIPI_ABI_ASSERT_FIELD_MATCH(TriPiAbiEngineInfo, TriPiAbiV1_0_EngineInfo, kv_type);
TRIPI_ABI_ASSERT_FIELD_MATCH(TriPiAbiEngineInfo, TriPiAbiV1_0_EngineInfo, kv_bytes);
TRIPI_ABI_ASSERT_FIELD_MATCH(TriPiAbiEngineInfo, TriPiAbiV1_0_EngineInfo, has_npu);
TRIPI_ABI_ASSERT_FIELD_MATCH(TriPiAbiEngineInfo, TriPiAbiV1_0_EngineInfo, has_gpu_head);
TRIPI_ABI_ASSERT_FIELD_MATCH(TriPiAbiEngineInfo, TriPiAbiV1_0_EngineInfo, has_mtp);
TRIPI_ABI_ASSERT_FIELD_MATCH(TriPiAbiEngineInfo, TriPiAbiV1_0_EngineInfo, can_batch);
TRIPI_ABI_ASSERT_FIELD_MATCH(TriPiAbiEngineInfo, TriPiAbiV1_0_EngineInfo, load_s);

_Static_assert(sizeof(TriPiAbiGenStats) == sizeof(TriPiAbiV1_0_GenStats),
               "TriPiAbiGenStats size drifted from v1.0");
_Static_assert(_Alignof(TriPiAbiGenStats) == _Alignof(TriPiAbiV1_0_GenStats),
               "TriPiAbiGenStats alignment drifted from v1.0");
TRIPI_ABI_ASSERT_FIELD_MATCH(TriPiAbiGenStats, TriPiAbiV1_0_GenStats, struct_size);
TRIPI_ABI_ASSERT_FIELD_MATCH(TriPiAbiGenStats, TriPiAbiV1_0_GenStats, prompt_tokens);
TRIPI_ABI_ASSERT_FIELD_MATCH(TriPiAbiGenStats, TriPiAbiV1_0_GenStats, generated_tokens);
TRIPI_ABI_ASSERT_FIELD_MATCH(TriPiAbiGenStats, TriPiAbiV1_0_GenStats, prefill_s);
TRIPI_ABI_ASSERT_FIELD_MATCH(TriPiAbiGenStats, TriPiAbiV1_0_GenStats, decode_s);
TRIPI_ABI_ASSERT_FIELD_MATCH(TriPiAbiGenStats, TriPiAbiV1_0_GenStats, pp_tps);
TRIPI_ABI_ASSERT_FIELD_MATCH(TriPiAbiGenStats, TriPiAbiV1_0_GenStats, decode_tps);
TRIPI_ABI_ASSERT_FIELD_MATCH(TriPiAbiGenStats, TriPiAbiV1_0_GenStats, ttft_ms);
TRIPI_ABI_ASSERT_FIELD_MATCH(TriPiAbiGenStats, TriPiAbiV1_0_GenStats, finish_reason);

/* v1.1..v1.3 TriPiAbiGenOptions layout (zero padding on LP64 x86_64 and AArch64;
 * frozen 16B header + 64B v1.1/v1.2 prefix preserved verbatim, v1.3 fields at 64..127) */
TRIPI_ABI_ASSERT_STRUCT(TriPiAbiLogitBias, 8u, 4u);
TRIPI_ABI_ASSERT_FIELD(TriPiAbiLogitBias, token_id,  0u, 4u);
TRIPI_ABI_ASSERT_FIELD(TriPiAbiLogitBias, bias,      4u, 4u);

TRIPI_ABI_ASSERT_STRUCT(TriPiAbiLogprobAlt, 24u, 8u);
TRIPI_ABI_ASSERT_FIELD(TriPiAbiLogprobAlt, token_id,    0u, 4u);
TRIPI_ABI_ASSERT_FIELD(TriPiAbiLogprobAlt, logprob,     4u, 4u);
TRIPI_ABI_ASSERT_FIELD(TriPiAbiLogprobAlt, utf8_bytes,  8u, 8u);
TRIPI_ABI_ASSERT_FIELD(TriPiAbiLogprobAlt, utf8_len,   16u, 8u);

TRIPI_ABI_ASSERT_STRUCT(TriPiAbiTokenLogprob, 48u, 8u);
TRIPI_ABI_ASSERT_FIELD(TriPiAbiTokenLogprob, struct_size,        0u, 4u);
TRIPI_ABI_ASSERT_FIELD(TriPiAbiTokenLogprob, token_id,           4u, 4u);
TRIPI_ABI_ASSERT_FIELD(TriPiAbiTokenLogprob, utf8_bytes,         8u, 8u);
TRIPI_ABI_ASSERT_FIELD(TriPiAbiTokenLogprob, utf8_len,          16u, 8u);
TRIPI_ABI_ASSERT_FIELD(TriPiAbiTokenLogprob, logprob,           24u, 4u);
TRIPI_ABI_ASSERT_FIELD(TriPiAbiTokenLogprob, draw_prob,         28u, 4u);
TRIPI_ABI_ASSERT_FIELD(TriPiAbiTokenLogprob, top_alternatives,  32u, 8u);
TRIPI_ABI_ASSERT_FIELD(TriPiAbiTokenLogprob, n_top_alternatives, 40u, 4u);
TRIPI_ABI_ASSERT_FIELD(TriPiAbiTokenLogprob, reserved,          44u, 4u);

TRIPI_ABI_ASSERT_STRUCT(TriPiAbiGenOptions, 128u, 8u);
TRIPI_ABI_ASSERT_FIELD(TriPiAbiGenOptions, struct_size,        0u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiAbiGenOptions, abi_version,        4u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiAbiGenOptions, flags,              8u,  8u);
TRIPI_ABI_ASSERT_FIELD(TriPiAbiGenOptions, reserved,          16u, 48u);
TRIPI_ABI_ASSERT_FIELD(TriPiAbiGenOptions, min_p,             64u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiAbiGenOptions, typical_p,         68u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiAbiGenOptions, presence_penalty,  72u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiAbiGenOptions, frequency_penalty, 76u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiAbiGenOptions, penalty_window,    80u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiAbiGenOptions, top_logprobs,      84u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiAbiGenOptions, logprobs,          88u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiAbiGenOptions, n_logit_biases,    92u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiAbiGenOptions, logit_biases,      96u,  8u);
TRIPI_ABI_ASSERT_FIELD(TriPiAbiGenOptions, logprob_cb,       104u,  8u);
TRIPI_ABI_ASSERT_FIELD(TriPiAbiGenOptions, logprob_user,     112u,  8u);
TRIPI_ABI_ASSERT_FIELD(TriPiAbiGenOptions, reserved_v1_3,    120u,  8u);
#endif /* TRIPI_ENGINE_ABI_H */

/* ---- Frozen legacy engine structs (tripi_engine_c.h) ---- */
#ifdef TRIPI_ENGINE_C_H
TRIPI_ABI_ASSERT_STRUCT(TriPiEngineConfig, 304u, 8u);
TRIPI_ABI_ASSERT_FIELD(TriPiEngineConfig, gguf_path,           0u,  8u);
TRIPI_ABI_ASSERT_FIELD(TriPiEngineConfig, eagle3_path,         8u,  8u);
TRIPI_ABI_ASSERT_FIELD(TriPiEngineConfig, mtp_gguf_path,      16u,  8u);
TRIPI_ABI_ASSERT_FIELD(TriPiEngineConfig, drafter_path,       24u,  8u);
TRIPI_ABI_ASSERT_FIELD(TriPiEngineConfig, solospec_dir,       32u,  8u);
TRIPI_ABI_ASSERT_FIELD(TriPiEngineConfig, draft_heads_path,   40u,  8u);
TRIPI_ABI_ASSERT_FIELD(TriPiEngineConfig, tstream_path,       48u,  8u);
TRIPI_ABI_ASSERT_FIELD(TriPiEngineConfig, npu_cache_dir,      56u,  8u);
TRIPI_ABI_ASSERT_FIELD(TriPiEngineConfig, spv_dir,            64u,  8u);
TRIPI_ABI_ASSERT_FIELD(TriPiEngineConfig, drafter_head_vocab, 72u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiEngineConfig, n_threads,          76u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiEngineConfig, tmax,               80u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiEngineConfig, kv_type,            84u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiEngineConfig, kv_window,          88u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiEngineConfig, kv_sinks,           92u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiEngineConfig, pack_attn,          96u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiEngineConfig, pack_experts,      100u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiEngineConfig, load_mtp,          104u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiEngineConfig, gpu_head_frac,     108u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiEngineConfig, split_e,           112u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiEngineConfig, npu_policy,        116u,  1u);
TRIPI_ABI_ASSERT_FIELD(TriPiEngineConfig, gpu_head_policy,   117u,  1u);
TRIPI_ABI_ASSERT_FIELD(TriPiEngineConfig, gpu_shared_policy, 118u,  1u);
TRIPI_ABI_ASSERT_FIELD(TriPiEngineConfig, bounded_kv_policy, 119u,  1u);
TRIPI_ABI_ASSERT_FIELD(TriPiEngineConfig, eager_npu,         120u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiEngineConfig, log_plan,          124u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiEngineConfig, stream_experts,    128u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiEngineConfig, cache_gib,         136u,  8u);
TRIPI_ABI_ASSERT_FIELD(TriPiEngineConfig, staging_mib,       144u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiEngineConfig, ple_cache_mib,     148u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiEngineConfig, io_backend,        152u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiEngineConfig, io_queue_depth,    156u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiEngineConfig, prefetch_mode,     160u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiEngineConfig, quarantine_pct,    164u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiEngineConfig, verify_crc32c,     168u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiEngineConfig, lora_path,         176u,  8u);
TRIPI_ABI_ASSERT_FIELD(TriPiEngineConfig, lora_scale,        184u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiEngineConfig, lora_paths,        192u, 64u);
TRIPI_ABI_ASSERT_FIELD(TriPiEngineConfig, lora_scales,       256u, 32u);
TRIPI_ABI_ASSERT_FIELD(TriPiEngineConfig, n_loras,           288u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiEngineConfig, pixel_quant_mode,  292u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiEngineConfig, pixel_strict_parity,296u, 4u);

TRIPI_ABI_ASSERT_STRUCT(TriPiGenParams, 112u, 8u);
TRIPI_ABI_ASSERT_FIELD(TriPiGenParams, max_new,              0u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiGenParams, temperature,          4u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiGenParams, top_k,                8u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiGenParams, top_p,               12u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiGenParams, repeat_penalty,      16u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiGenParams, seed,                24u,  8u);
TRIPI_ABI_ASSERT_FIELD(TriPiGenParams, use_mtp,             32u,  1u);
TRIPI_ABI_ASSERT_FIELD(TriPiGenParams, mtp_k,               36u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiGenParams, use_pld,             40u,  1u);
TRIPI_ABI_ASSERT_FIELD(TriPiGenParams, pld_k,               44u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiGenParams, pld_min_n,           48u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiGenParams, use_eagle3,          52u,  1u);
TRIPI_ABI_ASSERT_FIELD(TriPiGenParams, eagle3_k,            56u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiGenParams, use_drafter,         60u,  1u);
TRIPI_ABI_ASSERT_FIELD(TriPiGenParams, drafter_k,           64u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiGenParams, draft_vocab,         68u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiGenParams, mtp_policy,          72u,  1u);
TRIPI_ABI_ASSERT_FIELD(TriPiGenParams, pld_policy,          73u,  1u);
TRIPI_ABI_ASSERT_FIELD(TriPiGenParams, eagle3_policy,       74u,  1u);
TRIPI_ABI_ASSERT_FIELD(TriPiGenParams, drafter_policy,      75u,  1u);
TRIPI_ABI_ASSERT_FIELD(TriPiGenParams, zaya_sf_policy,      76u,  1u);
TRIPI_ABI_ASSERT_FIELD(TriPiGenParams, use_zaya_sf,         77u,  1u);
TRIPI_ABI_ASSERT_FIELD(TriPiGenParams, flung_steps,         80u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiGenParams, flung_stable_stop,   84u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiGenParams, max_pf_chunk,        88u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiGenParams, stop_strings,        96u,  8u);
TRIPI_ABI_ASSERT_FIELD(TriPiGenParams, n_stop_strings,     104u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiGenParams, stop_after_tool_calls,108u, 4u);

TRIPI_ABI_ASSERT_STRUCT(TriPiCanonSampler, 20u, 4u);
TRIPI_ABI_ASSERT_FIELD(TriPiCanonSampler, temperature,            0u, 4u);
TRIPI_ABI_ASSERT_FIELD(TriPiCanonSampler, top_k,                  4u, 4u);
TRIPI_ABI_ASSERT_FIELD(TriPiCanonSampler, top_p,                  8u, 4u);
TRIPI_ABI_ASSERT_FIELD(TriPiCanonSampler, repeat_penalty,        12u, 4u);
TRIPI_ABI_ASSERT_FIELD(TriPiCanonSampler, greedy,                16u, 1u);
TRIPI_ABI_ASSERT_FIELD(TriPiCanonSampler, stoch_verify_supported,17u, 1u);

TRIPI_ABI_ASSERT_STRUCT(TriPiGenStats, 272u, 8u);
TRIPI_ABI_ASSERT_FIELD(TriPiGenStats, prompt_tokens,            0u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiGenStats, generated_tokens,         4u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiGenStats, prefill_s,                8u,  8u);
TRIPI_ABI_ASSERT_FIELD(TriPiGenStats, decode_s,                16u,  8u);
TRIPI_ABI_ASSERT_FIELD(TriPiGenStats, pp_tps,                  24u,  8u);
TRIPI_ABI_ASSERT_FIELD(TriPiGenStats, decode_tps,              32u,  8u);
TRIPI_ABI_ASSERT_FIELD(TriPiGenStats, ttft_ms,                 40u,  8u);
TRIPI_ABI_ASSERT_FIELD(TriPiGenStats, passes,                  48u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiGenStats, drafted,                 52u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiGenStats, accepted,                56u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiGenStats, pld_l1_accepted,         60u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiGenStats, pld_l2_accepted,         64u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiGenStats, mtp_accepted,            68u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiGenStats, toks_per_pass,           72u,  8u);
TRIPI_ABI_ASSERT_FIELD(TriPiGenStats, npu_jobs_submitted,      80u,  8u);
TRIPI_ABI_ASSERT_FIELD(TriPiGenStats, npu_jobs_completed,      88u,  8u);
TRIPI_ABI_ASSERT_FIELD(TriPiGenStats, npu_fallback_layers,     96u,  8u);
TRIPI_ABI_ASSERT_FIELD(TriPiGenStats, gpu_head_dispatches,    104u,  8u);
TRIPI_ABI_ASSERT_FIELD(TriPiGenStats, npu_exec_s,             112u,  8u);
TRIPI_ABI_ASSERT_FIELD(TriPiGenStats, npu_map_s,              120u,  8u);
TRIPI_ABI_ASSERT_FIELD(TriPiGenStats, npu_exposed_wait_s,     128u,  8u);
TRIPI_ABI_ASSERT_FIELD(TriPiGenStats, itl_p50_ms,             136u,  8u);
TRIPI_ABI_ASSERT_FIELD(TriPiGenStats, itl_p95_ms,             144u,  8u);
TRIPI_ABI_ASSERT_FIELD(TriPiGenStats, itl_p99_ms,             152u,  8u);
TRIPI_ABI_ASSERT_FIELD(TriPiGenStats, pass_p50_ms,            160u,  8u);
TRIPI_ABI_ASSERT_FIELD(TriPiGenStats, pass_p95_ms,            168u,  8u);
TRIPI_ABI_ASSERT_FIELD(TriPiGenStats, pass_p99_ms,            176u,  8u);
TRIPI_ABI_ASSERT_FIELD(TriPiGenStats, pass_mean_ms,           184u,  8u);
TRIPI_ABI_ASSERT_FIELD(TriPiGenStats, pass_toks_p50,          192u,  8u);
TRIPI_ABI_ASSERT_FIELD(TriPiGenStats, npu_wbuf_bytes,         200u,  8u);
TRIPI_ABI_ASSERT_FIELD(TriPiGenStats, npu_dma_bytes,          208u,  8u);
TRIPI_ABI_ASSERT_FIELD(TriPiGenStats, logical_bytes_per_pass, 216u,  8u);
TRIPI_ABI_ASSERT_FIELD(TriPiGenStats, logical_bytes_per_tok,  224u,  8u);
TRIPI_ABI_ASSERT_FIELD(TriPiGenStats, est_active_bytes_per_tok,232u, 8u);
TRIPI_ABI_ASSERT_FIELD(TriPiGenStats, finish_reason,          240u, 32u);

TRIPI_ABI_ASSERT_STRUCT(TriPiLoadTimers, 88u, 8u);
TRIPI_ABI_ASSERT_FIELD(TriPiLoadTimers, gguf_open_ms,        0u, 8u);
TRIPI_ABI_ASSERT_FIELD(TriPiLoadTimers, tok_init_ms,         8u, 8u);
TRIPI_ABI_ASSERT_FIELD(TriPiLoadTimers, pack_cache_open_ms, 16u, 8u);
TRIPI_ABI_ASSERT_FIELD(TriPiLoadTimers, weight_pack_ms,     24u, 8u);
TRIPI_ABI_ASSERT_FIELD(TriPiLoadTimers, madvise_ms,         32u, 8u);
TRIPI_ABI_ASSERT_FIELD(TriPiLoadTimers, npu_validate_ms,    40u, 8u);
TRIPI_ABI_ASSERT_FIELD(TriPiLoadTimers, npu_open_ms,        48u, 8u);
TRIPI_ABI_ASSERT_FIELD(TriPiLoadTimers, npu_gm_preload_ms,  56u, 8u);
TRIPI_ABI_ASSERT_FIELD(TriPiLoadTimers, drafter_open_ms,    64u, 8u);
TRIPI_ABI_ASSERT_FIELD(TriPiLoadTimers, gpu_head_open_ms,   72u, 8u);
TRIPI_ABI_ASSERT_FIELD(TriPiLoadTimers, pack_cache_hit,     80u, 1u);

TRIPI_ABI_ASSERT_STRUCT(TriPiSpecGateStats, 48u, 8u);
TRIPI_ABI_ASSERT_FIELD(TriPiSpecGateStats, passes,           0u, 8u);
TRIPI_ABI_ASSERT_FIELD(TriPiSpecGateStats, committed,        8u, 8u);
TRIPI_ABI_ASSERT_FIELD(TriPiSpecGateStats, skipped_steps,   16u, 8u);
TRIPI_ABI_ASSERT_FIELD(TriPiSpecGateStats, reprobes,        24u, 8u);
TRIPI_ABI_ASSERT_FIELD(TriPiSpecGateStats, off_events,      32u, 8u);
TRIPI_ABI_ASSERT_FIELD(TriPiSpecGateStats, last_ratio_x1000,40u, 8u);

TRIPI_ABI_ASSERT_STRUCT(TriPiEngineInfo, 456u, 8u);
TRIPI_ABI_ASSERT_FIELD(TriPiEngineInfo, family,                    0u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiEngineInfo, arch,                      4u, 64u);
TRIPI_ABI_ASSERT_FIELD(TriPiEngineInfo, nl,                       68u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiEngineInfo, H,                        72u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiEngineInfo, NH,                       76u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiEngineInfo, NKV,                      80u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiEngineInfo, HD,                       84u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiEngineInfo, NE,                       88u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiEngineInfo, TOPK,                     92u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiEngineInfo, FF,                       96u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiEngineInfo, vocab,                   100u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiEngineInfo, tmax,                    104u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiEngineInfo, kv_type,                 108u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiEngineInfo, kv_window,               112u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiEngineInfo, kv_sinks,                116u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiEngineInfo, global_kv_window,        120u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiEngineInfo, global_kv_sinks,         124u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiEngineInfo, global_kv_ring,          128u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiEngineInfo, effective_context_window,132u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiEngineInfo, kv_bytes,                136u,  8u);
TRIPI_ABI_ASSERT_FIELD(TriPiEngineInfo, has_fused_topk,          144u,  1u);
TRIPI_ABI_ASSERT_FIELD(TriPiEngineInfo, has_mtp,                 145u,  1u);
TRIPI_ABI_ASSERT_FIELD(TriPiEngineInfo, has_eagle3,              146u,  1u);
TRIPI_ABI_ASSERT_FIELD(TriPiEngineInfo, has_drafter,             147u,  1u);
TRIPI_ABI_ASSERT_FIELD(TriPiEngineInfo, has_solospec,            148u,  1u);
TRIPI_ABI_ASSERT_FIELD(TriPiEngineInfo, has_zaya_heads,          149u,  1u);
TRIPI_ABI_ASSERT_FIELD(TriPiEngineInfo, has_gpu_head,            150u,  1u);
TRIPI_ABI_ASSERT_FIELD(TriPiEngineInfo, has_gpu_shared,          151u,  1u);
TRIPI_ABI_ASSERT_FIELD(TriPiEngineInfo, has_stream,              152u,  1u);
TRIPI_ABI_ASSERT_FIELD(TriPiEngineInfo, has_npu,                 153u,  1u);
TRIPI_ABI_ASSERT_FIELD(TriPiEngineInfo, has_lora,                154u,  1u);
TRIPI_ABI_ASSERT_FIELD(TriPiEngineInfo, n_loras,                 156u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiEngineInfo, can_batch,               160u,  1u);
TRIPI_ABI_ASSERT_FIELD(TriPiEngineInfo, max_batch_cap,           164u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiEngineInfo, has_recurrent,           168u,  1u);
TRIPI_ABI_ASSERT_FIELD(TriPiEngineInfo, has_loopres,             169u,  1u);
TRIPI_ABI_ASSERT_FIELD(TriPiEngineInfo, num_loops,               172u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiEngineInfo, loopres_num_loops,       176u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiEngineInfo, loopres_loop_start,      180u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiEngineInfo, loopres_loop_end,        184u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiEngineInfo, loopres_effective_nl,    188u,  4u);
TRIPI_ABI_ASSERT_FIELD(TriPiEngineInfo, model_fp,                192u, 65u);
TRIPI_ABI_ASSERT_FIELD(TriPiEngineInfo, tok_fp,                  257u, 65u);
TRIPI_ABI_ASSERT_FIELD(TriPiEngineInfo, load_s,                  328u,  8u);
TRIPI_ABI_ASSERT_FIELD(TriPiEngineInfo, load_timers,             336u, 88u);
TRIPI_ABI_ASSERT_FIELD(TriPiEngineInfo, default_template,        424u, 32u);

TRIPI_ABI_ASSERT_STRUCT(TriPiHeadTopkReq, 48u, 8u);
TRIPI_ABI_ASSERT_FIELD(TriPiHeadTopkReq, top_k,           0u, 4u);
TRIPI_ABI_ASSERT_FIELD(TriPiHeadTopkReq, repeat_penalty,  4u, 4u);
TRIPI_ABI_ASSERT_FIELD(TriPiHeadTopkReq, recent_ids,      8u, 8u);
TRIPI_ABI_ASSERT_FIELD(TriPiHeadTopkReq, n_recent,       16u, 4u);
TRIPI_ABI_ASSERT_FIELD(TriPiHeadTopkReq, out_ids,        24u, 8u);
TRIPI_ABI_ASSERT_FIELD(TriPiHeadTopkReq, out_vals,       32u, 8u);
TRIPI_ABI_ASSERT_FIELD(TriPiHeadTopkReq, n_out,          40u, 4u);
#endif /* TRIPI_ENGINE_C_H */

/* ---- Frozen 312-byte TriPiStreamStats contract (tripi_stream.h) ---- */
#ifdef TRIPI_STREAM_H
TRIPI_ABI_ASSERT_STRUCT(TriPiStreamStats, 312u, 8u);
TRIPI_ABI_ASSERT_FIELD(TriPiStreamStats, cache_hits,                    0u, 8u);
TRIPI_ABI_ASSERT_FIELD(TriPiStreamStats, cache_misses,                  8u, 8u);
TRIPI_ABI_ASSERT_FIELD(TriPiStreamStats, prefetch_issued,              16u, 8u);
TRIPI_ABI_ASSERT_FIELD(TriPiStreamStats, prefetch_hits,                24u, 8u);
TRIPI_ABI_ASSERT_FIELD(TriPiStreamStats, prefetch_wasted,              32u, 8u);
TRIPI_ABI_ASSERT_FIELD(TriPiStreamStats, nvme_bytes_read,              40u, 8u);
TRIPI_ABI_ASSERT_FIELD(TriPiStreamStats, nvme_read_ops,                48u, 8u);
TRIPI_ABI_ASSERT_FIELD(TriPiStreamStats, io_stall_ns,                  56u, 8u);
TRIPI_ABI_ASSERT_FIELD(TriPiStreamStats, io_submit_ns,                 64u, 8u);
TRIPI_ABI_ASSERT_FIELD(TriPiStreamStats, qd_sum,                       72u, 8u);
TRIPI_ABI_ASSERT_FIELD(TriPiStreamStats, qd_samples,                   80u, 8u);
TRIPI_ABI_ASSERT_FIELD(TriPiStreamStats, checksum_errors,              88u, 8u);
TRIPI_ABI_ASSERT_FIELD(TriPiStreamStats, io_errors,                    96u, 8u);
TRIPI_ABI_ASSERT_FIELD(TriPiStreamStats, ple_hits,                    104u, 8u);
TRIPI_ABI_ASSERT_FIELD(TriPiStreamStats, ple_misses,                  112u, 8u);
TRIPI_ABI_ASSERT_FIELD(TriPiStreamStats, ple_bytes_read,              120u, 8u);
TRIPI_ABI_ASSERT_FIELD(TriPiStreamStats, ple_io_ns,                   128u, 8u);
TRIPI_ABI_ASSERT_FIELD(TriPiStreamStats, arena_bytes,                 136u, 8u);
TRIPI_ABI_ASSERT_FIELD(TriPiStreamStats, staging_bytes,               144u, 8u);
TRIPI_ABI_ASSERT_FIELD(TriPiStreamStats, ple_cache_bytes,             152u, 8u);
TRIPI_ABI_ASSERT_FIELD(TriPiStreamStats, arena_slots,                 160u, 4u);
TRIPI_ABI_ASSERT_FIELD(TriPiStreamStats, staging_slots,               164u, 4u);
TRIPI_ABI_ASSERT_FIELD(TriPiStreamStats, active_backend,              168u, 4u);
TRIPI_ABI_ASSERT_FIELD(TriPiStreamStats, prefetch_ready_hits,         176u, 8u);
TRIPI_ABI_ASSERT_FIELD(TriPiStreamStats, prefetch_inflight_hits,      184u, 8u);
TRIPI_ABI_ASSERT_FIELD(TriPiStreamStats, prefetch_residual_wait_ns,   192u, 8u);
TRIPI_ABI_ASSERT_FIELD(TriPiStreamStats, prefetch_bytes_wasted,       200u, 8u);
TRIPI_ABI_ASSERT_FIELD(TriPiStreamStats, quarantine_drops,            208u, 8u);
TRIPI_ABI_ASSERT_FIELD(TriPiStreamStats, prefetch_requested_bytes,    216u, 8u);
TRIPI_ABI_ASSERT_FIELD(TriPiStreamStats, prefetch_completed_bytes,    224u, 8u);
TRIPI_ABI_ASSERT_FIELD(TriPiStreamStats, prefetch_useful_bytes,       232u, 8u);
TRIPI_ABI_ASSERT_FIELD(TriPiStreamStats, prefetch_late_bytes,         240u, 8u);
TRIPI_ABI_ASSERT_FIELD(TriPiStreamStats, prefetch_evicted_unused_bytes,248u,8u);
TRIPI_ABI_ASSERT_FIELD(TriPiStreamStats, foreground_io_wait_ns,       256u, 8u);
TRIPI_ABI_ASSERT_FIELD(TriPiStreamStats, wait_cqe_inflight_sum,       264u, 8u);
TRIPI_ABI_ASSERT_FIELD(TriPiStreamStats, wait_cqe_samples,            272u, 8u);
TRIPI_ABI_ASSERT_FIELD(TriPiStreamStats, demand_wakeups,              280u, 8u);
TRIPI_ABI_ASSERT_FIELD(TriPiStreamStats, demand_prioritized,          288u, 8u);
TRIPI_ABI_ASSERT_FIELD(TriPiStreamStats, prefetch_promoted,           296u, 8u);
TRIPI_ABI_ASSERT_FIELD(TriPiStreamStats, uring_active,                304u, 4u);
#endif /* TRIPI_STREAM_H */

#undef TRIPI_ABI_ASSERT_STRUCT
#undef TRIPI_ABI_ASSERT_FIELD
#undef TRIPI_ABI_ASSERT_FIELD_MATCH

#endif /* C11 && __LP64__ */

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_ABI_V1_0_SNAPSHOT_H */
