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
#define TRIPI_ENGINE_ABI_MINOR   3u
#define TRIPI_ENGINE_ABI_MAKE_VERSION(maj, min) ((((uint32_t)(maj)) << 16) | ((uint32_t)(min)))
#define TRIPI_ENGINE_ABI_VERSION TRIPI_ENGINE_ABI_MAKE_VERSION(TRIPI_ENGINE_ABI_MAJOR, TRIPI_ENGINE_ABI_MINOR)
#define TRIPI_ENGINE_ABI_V1_0    TRIPI_ENGINE_ABI_MAKE_VERSION(1u, 0u)
#define TRIPI_ENGINE_ABI_V1_1    TRIPI_ENGINE_ABI_MAKE_VERSION(1u, 1u)
#define TRIPI_ENGINE_ABI_V1_2    TRIPI_ENGINE_ABI_MAKE_VERSION(1u, 2u)
#define TRIPI_ENGINE_ABI_V1_3    TRIPI_ENGINE_ABI_MAKE_VERSION(1u, 3u)

/* Signed policy values matching TriPiPolicy (-1=auto, 0=off, 1=on). */
enum {
    TRIPI_ABI_POLICY_AUTO = -1,
    TRIPI_ABI_POLICY_OFF  =  0,
    TRIPI_ABI_POLICY_ON   =  1,
};

/* Status / error codes for narrow ABI v1.2+ wrappers (0 = ok, < 0 = error). */
enum {
    TRIPI_ABI_OK                   =  0,
    TRIPI_ABI_ERR_INVALID_ARG      = -1,
    TRIPI_ABI_ERR_BUFFER_TOO_SMALL = -2,
    TRIPI_ABI_ERR_OVERFLOW         = -3,
    TRIPI_ABI_ERR_NO_TOKENIZER     = -4,
    TRIPI_ABI_ERR_INVALID_TOKEN_ID = -5,
    TRIPI_ABI_ERR_INTERNAL         = -6,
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

/*
 * Versioned, size-stamped request options for tripi_abi_engine_generate_ids_ex() (ABI v1.1+).
 *
 * Recognized struct_size milestones:
 *   - TRIPI_ABI_GEN_OPTIONS_HEADER_SIZE (16 bytes): header-only prefix
 *     { struct_size, abi_version, flags }; omitted trailing fields take defaults.
 *   - TRIPI_ABI_GEN_OPTIONS_V1_1_SIZE (64 bytes): ABI v1.1/v1.2 layout including
 *     zero-checked reserved[6]; v1.3 trailing fields take defaults.
 *   - TRIPI_ABI_GEN_OPTIONS_V1_3_SIZE (128 bytes, == sizeof(TriPiAbiGenOptions)):
 *     full ABI v1.3 layout adding E4 sampler controls (min_p, typical_p,
 *     presence_penalty, frequency_penalty, penalty_window, logit_biases) and
 *     exact log-probability reporting (logprobs, top_logprobs, logprob_cb).
 *
 * Unknown sizes, unsupported abi_version values, unknown flag bits, or non-zero
 * reserved entries are rejected cleanly with an error. Passing opts == NULL
 * selects exact tripi_abi_engine_generate_ids() behavior.
 */
#define TRIPI_ABI_GEN_OPTIONS_HEADER_SIZE  16u
#define TRIPI_ABI_GEN_OPTIONS_V1_1_SIZE    64u
#define TRIPI_ABI_GEN_OPTIONS_V1_3_SIZE    128u

enum {
    TRIPI_ABI_GEN_OPT_FLAG_NONE = 0ULL,
};

/* ABI v1.3 logit bias entry (8 bytes, align 4, zero padding). */
typedef struct {
    int32_t token_id;              /* in-vocabulary token ID [0, vocab) */
    float   bias;                  /* finite additive bias in [-100.0, 100.0] */
} TriPiAbiLogitBias;

/* ABI v1.3 top-alternative logprob entry (24 bytes on LP64, align 8, zero padding). */
typedef struct {
    int32_t     token_id;
    float       logprob;           /* unit-temp post-mask/transform pre-truncation log-softmax */
    const char *utf8_bytes;        /* borrowed piece bytes valid during callback invocation */
    size_t      utf8_len;
} TriPiAbiLogprobAlt;

/* ABI v1.3 per-token logprob event delivered to TriPiAbiLogprobCallback (48 bytes on LP64). */
typedef struct {
    uint32_t                  struct_size;        /* sizeof(TriPiAbiTokenLogprob) */
    int32_t                   token_id;
    const char               *utf8_bytes;         /* borrowed piece bytes valid during callback */
    size_t                    utf8_len;
    float                     logprob;            /* chosen-token logprob (unit-temp, pre-truncation) */
    float                     draw_prob;          /* actual sampling draw prob (distinct from exp(logprob)) */
    const TriPiAbiLogprobAlt *top_alternatives;   /* [n_top_alternatives], desc by (logprob, -token_id) */
    int32_t                   n_top_alternatives;
    uint32_t                  reserved;           /* always 0 in v1.3 */
} TriPiAbiTokenLogprob;

/* Optional per-token logprob callback (ABI v1.3+). Return non-zero to cancel generation. */
typedef int (*TriPiAbiLogprobCallback)(const TriPiAbiTokenLogprob *entry, void *user);

typedef struct {
    /* Header milestone (16 bytes, offsets 0..15) */
    uint32_t                 struct_size;       /* 16, 64, or 128 (sizeof(TriPiAbiGenOptions)) */
    uint32_t                 abi_version;       /* caller ABI version (TRIPI_ENGINE_ABI_VERSION) */
    uint64_t                 flags;             /* bitmask of TRIPI_ABI_GEN_OPT_FLAG_* (must be 0) */
    /* ABI v1.1/v1.2 frozen prefix (48 bytes, offsets 16..63; total 64 bytes) */
    uint64_t                 reserved[6];       /* must be zero in v1.1..v1.3 */
    /* ABI v1.3 E4 sampler & logprob extensions (64 bytes, offsets 64..127; total 128 bytes) */
    float                    min_p;             /* 0.0 = off, valid [0.0, 1.0] */
    float                    typical_p;         /* 0.0 or 1.0 = off, valid [0.0, 1.0] */
    float                    presence_penalty;  /* 0.0 = off, valid [-2.0, 2.0] */
    float                    frequency_penalty; /* 0.0 = off, valid [-2.0, 2.0] */
    int32_t                  penalty_window;    /* 0 = default (64), valid [0, 131072] */
    int32_t                  top_logprobs;      /* 0..20 (requires logprobs == 1) */
    uint32_t                 logprobs;          /* 0 = off, 1 = on */
    uint32_t                 n_logit_biases;    /* 0..300 unique in-vocab entries */
    const TriPiAbiLogitBias *logit_biases;      /* borrowed array [n_logit_biases] */
    TriPiAbiLogprobCallback  logprob_cb;        /* optional per-token logprob callback */
    void                    *logprob_user;      /* optional opaque user pointer for logprob_cb */
    uint64_t                 reserved_v1_3;     /* must be zero in v1.3 */
} TriPiAbiGenOptions;

/* ABI version & library identity */
uint32_t    tripi_engine_abi_version(void);
int         tripi_engine_check_abi(uint32_t expected_version, uint32_t *out_actual);
const char *tripi_engine_version_string(void);

/* Config / parameter defaults (v1.0 exact-size + v1.1 capacity-checked sized variants) */
void tripi_abi_config_default(TriPiAbiEngineConfig *cfg);
void tripi_abi_gen_params_default(TriPiAbiGenParams *params);
int  tripi_abi_config_default_sized(TriPiAbiEngineConfig *cfg, size_t capacity);
int  tripi_abi_gen_params_default_sized(TriPiAbiGenParams *params, size_t capacity);
int  tripi_abi_gen_options_default_sized(TriPiAbiGenOptions *opts, size_t capacity);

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
int tripi_abi_engine_generate_ids_ex(TriPiEngine *eng,
                                     const int32_t *prompt_ids, int n_prompt,
                                     const TriPiAbiGenParams *params,
                                     const TriPiAbiGenOptions *opts,
                                     TriPiAbiTokenCallback cb, void *cb_user,
                                     int32_t **out_ids_opt, int *out_n_ids_opt,
                                     TriPiAbiGenStats *out_stats);

/* Tokenizer operations (ABI v1.2+)
 *
 * tripi_abi_engine_vocab_size:
 *   Returns the tokenizer vocabulary size (> 0), falling back to model vocab
 *   size if no tokenizer is attached, or -1 if eng is NULL/invalid.
 *
 * tripi_abi_engine_encode:
 *   Encodes UTF-8 text[0..text_len) into token IDs.
 *   - Capacity query: pass out_ids == NULL and out_cap == 0; sets *out_n_ids
 *     to required token count and returns TRIPI_ABI_OK (0).
 *   - Truncation/overflow protection: if out_ids != NULL and out_cap < required,
 *     sets *out_n_ids to required, writes 0 entries, and returns
 *     TRIPI_ABI_ERR_BUFFER_TOO_SMALL (-2). text_len > INT32_MAX - 1 returns
 *     TRIPI_ABI_ERR_OVERFLOW (-3).
 *
 * tripi_abi_engine_decode:
 *   Decodes ids[0..n_ids) into valid UTF-8 bytes with explicit byte length.
 *   - Rejects any token ID outside [0, vocab_size) with
 *     TRIPI_ABI_ERR_INVALID_TOKEN_ID (-5) without modifying out_utf8.
 *   - Reassembles multi-token UTF-8 sequences; incomplete/invalid trailing or
 *     orphan bytes are replaced with U+FFFD (EF BF BD) in BPE/SPM tokenizers
 *     (or omitted in byte-identity mode matching the streaming decoder).
 *   - Capacity query: pass out_utf8 == NULL and out_cap == 0; sets *out_len
 *     to exact decoded byte length (excluding any NUL) and returns TRIPI_ABI_OK.
 *   - Never truncates silently: if out_utf8 != NULL and out_cap < *out_len,
 *     writes 0 bytes, sets *out_len to required length, and returns
 *     TRIPI_ABI_ERR_BUFFER_TOO_SMALL (-2).
 *   - NUL-terminates out_utf8[*out_len] = '\0' when out_cap > *out_len; when
 *     out_cap == *out_len, copies exactly *out_len bytes without writing past out_cap.
 *
 * tripi_abi_engine_decode_piece:
 *   Decodes a single token_id into its raw unvalidated piece bytes (without
 *   U+FFFD replacement or leading-space stripping) for streaming partial UTF-8
 *   assembly across token boundaries. Shares the exact capacity query,
 *   no-silent-truncation, invalid-ID, and optional NUL-termination rules of
 *   tripi_abi_engine_decode().
 */
int32_t tripi_abi_engine_vocab_size(const TriPiEngine *eng);
int     tripi_abi_engine_encode(const TriPiEngine *eng,
                                const char *text, size_t text_len,
                                bool add_bos, bool parse_special,
                                int32_t *out_ids, int32_t out_cap,
                                int32_t *out_n_ids);
int     tripi_abi_engine_decode(const TriPiEngine *eng,
                                const int32_t *ids, int32_t n_ids,
                                bool skip_special,
                                char *out_utf8, size_t out_cap,
                                size_t *out_len);
int     tripi_abi_engine_decode_piece(const TriPiEngine *eng,
                                      int32_t token_id,
                                      char *out_bytes, size_t out_cap,
                                      size_t *out_len);

/* Free buffers returned by libtripi_engine (e.g. *out_ids_opt). */
void tripi_abi_free(void *ptr);

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC visibility pop
#endif

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_ENGINE_ABI_H */
