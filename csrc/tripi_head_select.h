/*
 * tripi_head_select.h - Authoritative family-by-phase head capability matrix,
 *                       single pre-candidate-discard head routing decision,
 *                       capability-first speculation gating, pre-ranking logit
 *                       transforms, and Gemma-4 cached logits row identity (E3).
 */
#ifndef TRIPI_HEAD_SELECT_H
#define TRIPI_HEAD_SELECT_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "tripi_engine_c.h"
#include "tripi_pixel.h"
#include "tripi_req_opts.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Weak linkage when consumed by partial-linkage host test harnesses that omit
 * tripi_head_select.c; strongly defined when TRIPI_HEAD_SELECT_IMPL is set. */
#if defined(__GNUC__) && !defined(TRIPI_HEAD_SELECT_IMPL)
#define TRIPI_HEAD_SELECT_DECL __attribute__((weak))
#else
#define TRIPI_HEAD_SELECT_DECL
#endif

/* Weak linkage for new PixelLM 257-way logits helpers implemented in tripi_pixel.c. */
#if defined(__GNUC__) && !defined(TRIPI_PIXEL_IMPL)
#define TRIPI_PIXEL_EXT_DECL __attribute__((weak))
#else
#define TRIPI_PIXEL_EXT_DECL
#endif

/* ============================================================================
 * 1. Family-by-Phase Capability Matrix (TriPiFamilyPhaseCaps)
 * ============================================================================ */

typedef enum {
    TRIPI_HEAD_PHASE_PREFILL       = 0,
    TRIPI_HEAD_PHASE_STEP          = 1,
    TRIPI_HEAD_PHASE_RESUME        = 2,
    TRIPI_HEAD_PHASE_BATCH_PREFILL = 3,
    TRIPI_HEAD_PHASE_BATCH_DECODE  = 4,
    TRIPI_HEAD_PHASE_VERIFY        = 5,
} TriPiHeadPhase;

/* Phase & head capability bitmask */
enum {
    TRIPI_HPC_NONE                  = 0ULL,
    TRIPI_HPC_PREFILL               = (1ULL << 0),  /* Supports prefill phase */
    TRIPI_HPC_STEP                  = (1ULL << 1),  /* Supports single-token decode step */
    TRIPI_HPC_RESUME                = (1ULL << 2),  /* Supports checkpoint / KV resume */
    TRIPI_HPC_FULL_HIDDEN_ROW       = (1ULL << 3),  /* Single-stream prefill/step writes usable [H] row */
    TRIPI_HPC_BATCH_HIDDEN_ROW      = (1ULL << 4),  /* batch_forward writes usable [B, H] rows */
    TRIPI_HPC_DIRECT_PREFILL_LOGITS = (1ULL << 5),  /* Prefill can request full [vocab] logits directly */
    TRIPI_HPC_DIRECT_STEP_LOGITS    = (1ULL << 6),  /* Step/body_step can request full [vocab] logits directly */
    TRIPI_HPC_CACHED_LOGITS         = (1ULL << 7),  /* Identity-validated cached logits row supported */
    TRIPI_HPC_BATCHED_TOPK          = (1ULL << 8),  /* tripi_engine_head_batch_topk supported */
    TRIPI_HPC_FUSED_TOPK            = (1ULL << 9),  /* Single-pass full-vocab fused top-k kernel (Gemma-4) */
    TRIPI_HPC_ARGMAX                = (1ULL << 10), /* Fast exact greedy argmax head supported */
    TRIPI_HPC_FULL_LOGITS           = (1ULL << 11), /* Can produce full [vocab] FP32 logits row */
    TRIPI_HPC_NATIVE_257_LOGITS     = (1ULL << 12), /* PixelLM native 257-way logits w/ RFC-3629 UTF-8 FSM */
    TRIPI_HPC_SPECIALIZED_GEN       = (1ULL << 13), /* Dedicated specialized generator (FLUNG / PixelLM) */
    TRIPI_HPC_BATCH_FORWARD         = (1ULL << 14), /* Multi-slot continuous batching supported */
    TRIPI_HPC_PREFILL_EMBEDS        = (1ULL << 15), /* Multimodal embedding prefill supported */
    TRIPI_HPC_DYNAMIC_OPS           = (1ULL << 16), /* Custom / synthetic TriPiBackendOps vtable */
};

/* Speculative draft / verify / migration routes (bitmask) */
enum {
    TRIPI_SPEC_ROUTE_NONE             = 0u,
    TRIPI_SPEC_ROUTE_MTP              = (1u << 0),  /* Built-in or standalone MTP drafting + verify */
    TRIPI_SPEC_ROUTE_PLD              = (1u << 1),  /* Two-level L1/L2 prompt lookup decoding */
    TRIPI_SPEC_ROUTE_PLD_HINTS        = (1u << 2),  /* Literal-hint L2 PLD drafting (e.g. Gemma-4) */
    TRIPI_SPEC_ROUTE_DFLASH           = (1u << 3),  /* DFlash / DFlash2 linear block drafter */
    TRIPI_SPEC_ROUTE_EXT_DRAFTER      = (1u << 4),  /* External DSpark / linear drafter */
    TRIPI_SPEC_ROUTE_EAGLE3           = (1u << 5),  /* GPT-OSS EAGLE-3 drafter */
    TRIPI_SPEC_ROUTE_SOLOSPEC         = (1u << 6),  /* SoloSpec LoRA self-speculation adapter */
    TRIPI_SPEC_ROUTE_ZAYA             = (1u << 7),  /* ZAYA1.5 single-forward diffusion canvas heads */
    TRIPI_SPEC_ROUTE_PENALIZED_VERIFY = (1u << 8),  /* Penalized greedy verify (Gemma-4 repeat_penalty only) */
    TRIPI_SPEC_ROUTE_HANDOFF          = (1u << 9),  /* Single-stream -> continuous-batch live handoff */
    TRIPI_SPEC_ROUTE_BATCHED_VERIFY   = (1u << 10), /* Continuous-batch L1 PLD speculative verify */
};

#define TRIPI_SPEC_ROUTE_COUNT 11
#define TRIPI_SPEC_ROUTE_ALL_MASK ((1u << TRIPI_SPEC_ROUTE_COUNT) - 1u)

/* Runtime-observed backend modifiers refined on top of static family capabilities. */
typedef struct {
    bool     has_fused_topk;
    bool     has_mtp;
    bool     has_eagle3;
    bool     has_drafter;
    bool     has_dflash;
    bool     has_solospec;
    bool     has_zaya_heads;
    bool     has_pld;
    bool     has_literal_hints;
    bool     has_gpu_head;
    bool     has_npu;
    bool     has_stream;
    bool     has_loopres;
    bool     can_batch;
    bool     is_mkkv;
    bool     has_prompt_embeds;
    bool     has_dynamic_ops;
    uint64_t dynamic_ops_caps;
    uint32_t dynamic_drafter_caps;
    bool     dynamic_has_logits_op;
    bool     dynamic_has_batch_op;
    bool     dynamic_has_verify_op;
} TriPiHeadRuntimeCaps;

/* Authoritative capability record for a model family / architecture profile. */
typedef struct {
    TriPiModelFamily family;
    char             family_name[32];
    char             arch_profile[64];
    uint64_t         phase_caps;
    uint32_t         family_spec_routes;  /* Static routes architectural family supports */
    uint32_t         spec_routes;         /* Effective routes given loaded runtime assets */
    int32_t          max_topk_fast;       /* Max K for provably adequate fast top-k (256 or 0) */
    int32_t          max_batch_cap;
    bool             has_recurrent;
    bool             has_loopres;
    bool             has_stream;
    bool             supports_pre_rank_transforms;
    bool             supports_strict_mask;
    bool             supports_logprobs;
} TriPiFamilyPhaseCaps;

/* ============================================================================
 * 2. Pre-Candidate-Discard Head Selection Decision
 * ============================================================================ */

typedef enum {
    TRIPI_HEAD_ROUTE_REJECT         = 0, /* Unsupported family + parameter combination */
    TRIPI_HEAD_ROUTE_ARGMAX         = 1, /* Fast exact greedy argmax head */
    TRIPI_HEAD_ROUTE_TOPK           = 2, /* Provably adequate fast top-k (1..256) */
    TRIPI_HEAD_ROUTE_FULL_LOGITS    = 3, /* Full [vocab] FP32 logits required before ranking */
    TRIPI_HEAD_ROUTE_NATIVE_SPECIAL = 4, /* Family native specialized generator (FLUNG/PixelLM) */
} TriPiHeadRoute;

/* Reason bitmask explaining why full logits or rejection was chosen. */
enum {
    TRIPI_HEAD_REASON_NONE              = 0u,
    TRIPI_HEAD_REASON_STOCHASTIC        = (1u << 0),
    TRIPI_HEAD_REASON_LOGIT_BIAS        = (1u << 1),
    TRIPI_HEAD_REASON_PRESENCE_PENALTY  = (1u << 2),
    TRIPI_HEAD_REASON_FREQUENCY_PENALTY = (1u << 3),
    TRIPI_HEAD_REASON_REPEAT_PENALTY    = (1u << 4),
    TRIPI_HEAD_REASON_PENALTY_WINDOW    = (1u << 5),
    TRIPI_HEAD_REASON_STRICT_MASK       = (1u << 6),
    TRIPI_HEAD_REASON_LOGPROBS          = (1u << 7),
    TRIPI_HEAD_REASON_FULL_NORM         = (1u << 8),
    TRIPI_HEAD_REASON_UNPROVEN_BOUND    = (1u << 9),
    TRIPI_HEAD_REASON_EXT_SAMPLER       = (1u << 10), /* min_p, typical_p, dry, xtc, mirostat */
    TRIPI_HEAD_REASON_NO_FAST_HEAD      = (1u << 11),
    TRIPI_HEAD_REASON_UNSUPPORTED_FAM   = (1u << 12),
};

typedef struct {
    TriPiHeadPhase         phase;
    int32_t                vocab;
    const TriPiGenParams  *gp;
    const TriPiReqOptions *opts;
    bool                   has_external_mask;
    bool                   unproven_candidate_bound;
    bool                   allow_native_special;
} TriPiHeadSelectInput;

typedef struct {
    TriPiHeadRoute route;
    uint32_t       reason_mask;
    int32_t        eff_top_k;
    bool           use_direct_logits; /* Gemma-4 prefill/step direct out_logits_opt */
    bool           use_native_257;    /* PixelLM native 257-way logits w/ UTF-8 FSM */
    bool           requires_full_logits;
    char           unsupported_param[64];
    char           error_msg[256];
} TriPiHeadSelectDecision;

/* ============================================================================
 * 3. Capability-First Speculation Gate (Applied BEFORE Economics Policy)
 * ============================================================================ */

typedef enum {
    TRIPI_SPEC_BYPASS_NONE = 0,
    TRIPI_SPEC_BYPASS_USER_DISABLED,
    TRIPI_SPEC_BYPASS_FAMILY_UNSUPPORTED,
    TRIPI_SPEC_BYPASS_MISSING_ASSET,
    TRIPI_SPEC_BYPASS_STOCHASTIC_SAMPLING,
    TRIPI_SPEC_BYPASS_PRE_RANK_TRANSFORM,
    TRIPI_SPEC_BYPASS_REPEAT_PENALTY,
    TRIPI_SPEC_BYPASS_STRICT_MASK,
    TRIPI_SPEC_BYPASS_LOGPROBS_REQUIRED,
    TRIPI_SPEC_BYPASS_FULL_LOGITS_REQUIRED,
    TRIPI_SPEC_BYPASS_PHASE_CONFLICT,
    TRIPI_SPEC_BYPASS_HEAD_REJECTED,
    TRIPI_SPEC_BYPASS_REASON_COUNT
} TriPiSpecBypassReason;

typedef struct {
    uint64_t total_checks;
    uint64_t total_allowed;
    uint64_t total_bypassed;
    uint64_t forced_on_bypassed;
    uint64_t by_reason[TRIPI_SPEC_BYPASS_REASON_COUNT];
    uint64_t by_route_allowed[TRIPI_SPEC_ROUTE_COUNT];
    uint64_t by_route_bypassed[TRIPI_SPEC_ROUTE_COUNT];
    uint64_t fallback_plain_steps;
    double   fallback_plain_ms;
    double   gate_overhead_us;
} TriPiSpecBypassStats;

typedef struct {
    uint32_t                       requested_routes;  /* Bitmask of TriPiSpecRoute */
    uint32_t                       forced_on_routes;  /* Subset explicitly forced ON */
    int32_t                        max_new;
    const TriPiGenParams          *gp;
    const TriPiReqOptions         *opts;
    const TriPiHeadSelectDecision *head_dec;
    bool                           is_multimodal;
    bool                           is_mkkv;
    bool                           is_batched;
    bool                           has_kv_window;
    bool                           g4_pen_spec_env;
} TriPiSpecGateInput;

typedef struct {
    uint32_t              allowed_routes;
    uint32_t              bypassed_routes;
    uint32_t              forced_on_bypassed_routes;
    TriPiSpecBypassReason route_reason[TRIPI_SPEC_ROUTE_COUNT];
    TriPiSpecBypassReason primary_reason;
    bool                  reject_request;
    char                  detail[256];
} TriPiSpecGateDecision;

/* ============================================================================
 * 4. Gemma-4 Cached Logits Row Identity Validation & Invalidation
 * ============================================================================ */

typedef enum {
    TRIPI_G4_INVAL_NONE        = 0,
    TRIPI_G4_INVAL_RESET       = 1,
    TRIPI_G4_INVAL_SLOT_CHANGE = 2,
    TRIPI_G4_INVAL_ROLLBACK    = 3,
    TRIPI_G4_INVAL_NON_LOGITS  = 4,
    TRIPI_G4_INVAL_MUTATED     = 5,
    TRIPI_G4_INVAL_ERROR       = 6,
} TriPiG4CacheInvalReason;

typedef struct {
    bool                    valid;
    int32_t                 slot_id;
    int32_t                 pos;
    uint64_t                seq_gen;
    const float            *sentinel_h;
    TriPiG4CacheInvalReason last_inval_reason;
    uint64_t                hits;
    uint64_t                misses;
    uint64_t                invalidations;
} TriPiG4LogitsCache;

/* Optional external token validity mask callback (returns true iff token_id is allowed). */
typedef bool (*TriPiLogitMaskFn)(int32_t token_id, void *user);

/* ============================================================================
 * Public API Functions
 * ============================================================================ */

/* Matrix query helpers */
void tripi_head_select_family_caps(TriPiModelFamily family, const char *arch_opt,
                                   TriPiFamilyPhaseCaps *out) TRIPI_HEAD_SELECT_DECL;
void tripi_head_select_query_caps(const TriPiEngineInfo *info,
                                  const TriPiHeadRuntimeCaps *rt_opt,
                                  TriPiFamilyPhaseCaps *out) TRIPI_HEAD_SELECT_DECL;
void tripi_head_select_caps_from_engine(const TriPiEngine *eng,
                                        bool is_mkkv,
                                        bool has_prompt_embeds,
                                        bool has_literal_hints,
                                        TriPiFamilyPhaseCaps *out) TRIPI_HEAD_SELECT_DECL;

/* Single pre-candidate-discard head routing decision */
TriPiHeadRoute tripi_head_select_route(const TriPiFamilyPhaseCaps *caps,
                                       const TriPiHeadSelectInput *in,
                                       TriPiHeadSelectDecision *out) TRIPI_HEAD_SELECT_DECL;

/* Capability-first speculation gate (applied BEFORE economics policy) */
int tripi_spec_gate_caps(const TriPiFamilyPhaseCaps *caps,
                         const TriPiSpecGateInput *in,
                         TriPiSpecGateDecision *out,
                         TriPiSpecBypassStats *stats_opt) TRIPI_HEAD_SELECT_DECL;

void tripi_spec_bypass_stats_reset(TriPiSpecBypassStats *stats) TRIPI_HEAD_SELECT_DECL;
void tripi_spec_bypass_note_fallback_cost(TriPiSpecBypassStats *stats,
                                          uint64_t plain_steps,
                                          double plain_ms) TRIPI_HEAD_SELECT_DECL;

/* Pre-ranking full-logits transform helper (repeat -> bias -> presence -> frequency -> mask).
 * Sets *out_applied_repeat_opt = true if repeat_penalty was already applied inside logits[]
 * (caller should pass repeat_penalty = 1.0f to tripi_engine_sample to avoid double application).
 * Returns 0 on success, <0 if invalid or all tokens masked out. */
bool tripi_head_opts_need_pre_rank_apply(const TriPiGenParams *gp,
                                         const TriPiReqOptions *opts,
                                         TriPiLogitMaskFn allow_mask_fn) TRIPI_HEAD_SELECT_DECL;
int  tripi_head_apply_pre_rank_transforms(float *logits,
                                          int vocab,
                                          const TriPiGenParams *gp,
                                          const TriPiReqOptions *opts,
                                          const int32_t *recent_ids,
                                          int n_recent,
                                          TriPiLogitMaskFn allow_mask_fn,
                                          void *allow_mask_user,
                                          bool *out_applied_repeat_opt) TRIPI_HEAD_SELECT_DECL;

/* Standalone Gemma-4 cached logits row identity object helpers */
void     tripi_g4_logits_cache_init(TriPiG4LogitsCache *c) TRIPI_HEAD_SELECT_DECL;
uint64_t tripi_g4_logits_cache_stamp(TriPiG4LogitsCache *c,
                                     int32_t slot_id,
                                     int32_t pos,
                                     const float *sentinel_h) TRIPI_HEAD_SELECT_DECL;
bool     tripi_g4_logits_cache_validate(TriPiG4LogitsCache *c,
                                        int32_t expected_slot_id,
                                        int32_t expected_pos,
                                        uint64_t expected_seq_gen,
                                        const float *h_ptr) TRIPI_HEAD_SELECT_DECL;
void     tripi_g4_logits_cache_invalidate(TriPiG4LogitsCache *c,
                                          TriPiG4CacheInvalReason reason) TRIPI_HEAD_SELECT_DECL;

/* Thread-safe per-engine Gemma-4 cache identity, bypass stats & error tracking */
uint64_t tripi_g4_logits_cache_stamp_eng(const TriPiEngine *eng,
                                         int32_t slot_id,
                                         int32_t pos,
                                         const float *sentinel_h) TRIPI_HEAD_SELECT_DECL;
bool     tripi_g4_logits_cache_validate_seq_eng(const TriPiEngine *eng,
                                                int32_t expected_slot_id,
                                                int32_t expected_pos,
                                                uint64_t expected_seq_gen,
                                                const float *h_ptr) TRIPI_HEAD_SELECT_DECL;
bool     tripi_g4_logits_cache_validate_eng(const TriPiEngine *eng,
                                            int32_t expected_slot_id,
                                            int32_t expected_pos,
                                            const float *h_ptr) TRIPI_HEAD_SELECT_DECL;
void     tripi_g4_logits_cache_invalidate_eng(const TriPiEngine *eng,
                                              TriPiG4CacheInvalReason reason) TRIPI_HEAD_SELECT_DECL;
bool     tripi_g4_logits_cache_snapshot_eng(const TriPiEngine *eng,
                                            TriPiG4LogitsCache *out) TRIPI_HEAD_SELECT_DECL;

void     tripi_head_select_engine_record_gate(const TriPiEngine *eng,
                                              const TriPiSpecGateInput *in,
                                              const TriPiSpecGateDecision *dec,
                                              double overhead_us) TRIPI_HEAD_SELECT_DECL;
void     tripi_head_select_engine_record_fallback_cost(const TriPiEngine *eng,
                                                       uint64_t plain_steps,
                                                       double plain_ms) TRIPI_HEAD_SELECT_DECL;
void     tripi_head_select_engine_bypass_stats(const TriPiEngine *eng,
                                               TriPiSpecBypassStats *out) TRIPI_HEAD_SELECT_DECL;
void     tripi_head_select_engine_reset_stats(const TriPiEngine *eng) TRIPI_HEAD_SELECT_DECL;
void     tripi_head_select_engine_set_error(const TriPiEngine *eng,
                                            const char *msg) TRIPI_HEAD_SELECT_DECL;
const char *tripi_head_select_engine_last_error(const TriPiEngine *eng,
                                                char *buf,
                                                size_t cap) TRIPI_HEAD_SELECT_DECL;
void     tripi_head_select_engine_cleanup(const TriPiEngine *eng) TRIPI_HEAD_SELECT_DECL;

/* Diagnostic string formatters */
const char *tripi_head_route_str(TriPiHeadRoute route) TRIPI_HEAD_SELECT_DECL;
const char *tripi_spec_route_str(uint32_t route_bit) TRIPI_HEAD_SELECT_DECL;
const char *tripi_spec_bypass_reason_str(TriPiSpecBypassReason reason) TRIPI_HEAD_SELECT_DECL;

/* Native PixelLM 257-way logits extraction & UTF-8 FSM mask helpers (implemented in tripi_pixel.c) */
void tripi_pixel_apply_utf8_mask_257(float logits[257], int utf8_state) TRIPI_PIXEL_EXT_DECL;
int  tripi_pixel_extract_logits_257(TriPiPixelModel *m,
                                    TriPiPixelState *st,
                                    bool apply_utf8_mask,
                                    float out_logits[257],
                                    int *out_utf8_state_opt) TRIPI_PIXEL_EXT_DECL;
int  tripi_pixel_sample_logits_257(const float logits[257],
                                   int utf8_state,
                                   const TriPiPixelGenParams *params,
                                   uint64_t *rng_state) TRIPI_PIXEL_EXT_DECL;
int  tripi_pixel_advance_byte_257(TriPiPixelModel *m,
                                  TriPiPixelState *st,
                                  uint8_t byte_val,
                                  int *out_len_opt,
                                  int *out_utf8_state_opt) TRIPI_PIXEL_EXT_DECL;
int  tripi_pixel_state_query_257(const TriPiPixelState *st,
                                 int *out_len_opt,
                                 int *out_utf8_state_opt) TRIPI_PIXEL_EXT_DECL;

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_HEAD_SELECT_H */
