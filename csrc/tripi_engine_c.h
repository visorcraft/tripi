/*
 * tripi_engine_c.h - Unified Pure-C Inference Engine for TriPi (Zero Python!).
 *
 * Drives libtripi_v4.so (Dense GQA, MoE, ShortConv, GDN, Qwen4 HC+PLE+QSA+MTP,
 * gpt-oss+Eagle3, Q8_0 KV, bounded KV rings, NVMe streaming), optional Mali-G720
 * GPU LM head (libtripi_cix.so), Pure-C Two-Level PLD, and optional direct C
 * Zhouyi V3 NPU runner (tripi_npu.c).
 */
#ifndef TRIPI_ENGINE_C_H
#define TRIPI_ENGINE_C_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "tripi_config.h"
#include "tripi_gguf.h"
#include "tripi_lora_types.h"
#include "tripi_planner.h"
#include "tripi_registry.h"
#include "tripi_stream.h"
#include "tripi_tokenizer.h"
#include "tripi_pld.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    TRIPI_FAMILY_DENSE      = 0,
    TRIPI_FAMILY_MOE        = 1,
    TRIPI_FAMILY_QWEN4      = 2,
    TRIPI_FAMILY_GPTOSS     = 3,
    TRIPI_FAMILY_GEMMA4     = 4,
    TRIPI_FAMILY_FLUNG      = 5,
    TRIPI_FAMILY_PIXELLM    = 6,
    TRIPI_FAMILY_NEMOTRON_H = 7,
} TriPiModelFamily;

typedef struct {
    const char *gguf_path;
    const char *eagle3_path;       /* optional Eagle3 GGUF for gpt-oss */
    const char *mtp_gguf_path;     /* optional standalone MTP GGUF for MoE/Dense-27B */
    const char *drafter_path;      /* optional external DSpark/DFlash/DFlash2 dir or GGUF */
    const char *solospec_dir;      /* optional SoloSpec LoRA adapter dir */
    const char *draft_heads_path;  /* optional ZAYA1.5 draft-heads.safetensors (auto-discovered if NULL) */
    const char *tstream_path;      /* optional .tstream pack for NVMe streaming */
    const char *npu_cache_dir;     /* optional Zhouyi V3 NPU pack directory (Phase 2) */
    const char *spv_dir;           /* optional SPIR-V shader dir for Mali-G720 GPU head */
    int         drafter_head_vocab;/* optional DSpark/DFlash2 hot head vocab size (0 = auto) */

    int         n_threads;         /* 0 = planner auto (6 tiny dense, 8 MoE, 7 coop), >0 = explicit */
    int         tmax;              /* max context length (default 4096) */
    int         kv_type;           /* -1 = planner auto, 0 = f16, 1 = q8_0 */
    int         kv_window;         /* 0 = unbounded, >0 = bounded global KV ring */
    int         kv_sinks;          /* attention sink tokens when kv_window > 0 */
    int         pack_attn;         /* -1 = auto, 0 = off, 1 = on */
    int         pack_experts;      /* -1 = auto, 0 = off, 1 = on */
    int         load_mtp;          /* 1 = load built-in MTP if present */
    float       gpu_head_frac;     /* 0.0 = CPU head, >0 = Mali-G720 Valhall slice */
    int         split_e;           /* optional NPU expert split (0 = auto) */

    /* Signed TriPiPolicy controls (0 = OFF for zero-init safety, -1 = AUTO, 1 = ON) */
    TriPiPolicy npu_policy;
    TriPiPolicy gpu_head_policy;
    TriPiPolicy gpu_shared_policy; /* Mali-G720 M=1-only shared-expert offload (W3a/W5b) */
    TriPiPolicy bounded_kv_policy;
    int         eager_npu;         /* 0 = lazy init on eligible prefill, 1 = eager at create */
    int         log_plan;          /* 1 = log resolved planner summary at startup */

    /* NVMe out-of-core streaming options */
    int         stream_experts;    /* 1 = enable Tiered NVMe expert store */
    double      cache_gib;         /* Tier-B expert cache budget in GiB (default 16.0) */
    int         staging_mib;       /* Prefill staging ring in MiB (default 128) */
    int         ple_cache_mib;     /* Resident or streaming PLE cache in MiB (default 0) */
    int         io_backend;        /* 0=io_uring_direct, 1=pread_direct, 2=pread_buf, 3=mmap */
    int         io_queue_depth;    /* default 32 */
    int         prefetch_mode;     /* 0=off, 1=early_router, 2=markov, 4=trans */
    int         quarantine_pct;    /* default 10 */
    int         verify_crc32c;     /* 0 or 1 */

    /* Universal runtime LoRA adapters (PEFT SafeTensors or GGUF, stackable up to TRIPI_MAX_LORAS) */
    const char *lora_path;                  /* legacy single-adapter path (used if n_loras == 0) */
    float       lora_scale;                 /* multiplier on (lora_alpha / denom), default 1.0 */
    const char *lora_paths[TRIPI_MAX_LORAS];
    float       lora_scales[TRIPI_MAX_LORAS];
    int         n_loras;

    /* PixelLM-10M (SafeTensors byte-level backend) options */
    int         pixel_quant_mode;    /* 0 = auto (Q8_0), 1 = BF16, 2 = Q8_0 */
    int         pixel_strict_parity; /* 0 = fast, 1 = strict PyTorch BF16 parity */
} TriPiEngineConfig;

typedef struct {
    int         max_new;
    float       temperature;       /* <= 0.0 for deterministic greedy argmax */
    int         top_k;             /* default 40 */
    float       top_p;             /* default 0.95 */
    float       repeat_penalty;    /* default 1.0 (off) */
    uint64_t    seed;
    bool        use_mtp;           /* legacy bool flag (synced with mtp_policy) */
    int         mtp_k;             /* MTP draft length (default 3) */
    bool        use_pld;           /* legacy bool flag (synced with pld_policy) */
    int         pld_k;             /* PLD draft length (default 6) */
    int         pld_min_n;         /* PLD min n-gram (default 3) */
    bool        use_eagle3;        /* legacy bool flag (synced with eagle3_policy) */
    int         eagle3_k;          /* default 4 */
    bool        use_drafter;       /* enable loaded external DSpark/DFlash2 linear spec decode */
    int         drafter_k;         /* 0 = drafter B-1 default, else 1..15 */
    int         draft_vocab;       /* Qwen4 MTP hot draft vocab slice (default 65536, 0=full) */
    TriPiPolicy mtp_policy;        /* -1 = auto, 0 = off, 1 = on */
    TriPiPolicy pld_policy;        /* -1 = auto, 0 = off, 1 = on */
    TriPiPolicy eagle3_policy;     /* -1 = auto, 0 = off, 1 = on */
    TriPiPolicy drafter_policy;    /* -1 = auto, 0 = off, 1 = on */
    TriPiPolicy zaya_sf_policy;    /* -1 = auto (on if draft-heads loaded), 0 = off, 1 = on */
    bool        use_zaya_sf;       /* explicit ZAYA1.5 single_forward toggle */
    int         flung_steps;       /* FLUNG-8B denoiser steps (0 = model default 64) */
    int         flung_stable_stop; /* FLUNG-8B early-stop streak (< 0 = model default 4, 0 = off) */
    int         max_pf_chunk;      /* 0 = backend physical chunk size, >0 = explicit chunk cap (e.g. 1 for seam tests) */
    const char *const *stop_strings;
    int         n_stop_strings;
    int         stop_after_tool_calls; /* 0 = off; N = stop once N </tool_call> tags have been emitted */
} TriPiGenParams;

typedef struct {
    float   temperature;
    int32_t top_k;                 /* 0 = full-vocab (no top-k cutoff), 1..vocab = exact top-k */
    float   top_p;                 /* (0, 1], 1.0 = disabled */
    float   repeat_penalty;        /* >= 1.0 (1.0 = off) */
    bool    greedy;
    bool    stoch_verify_supported;/* true iff compatible with tripi_v4_verify_stochastic_batch_* */
} TriPiCanonSampler;

typedef struct {
    int32_t  prompt_tokens;
    int32_t  generated_tokens;
    double   prefill_s;
    double   decode_s;
    double   pp_tps;
    double   decode_tps;
    double   ttft_ms;
    int32_t  passes;
    int32_t  drafted;
    int32_t  accepted;
    int32_t  pld_l1_accepted;
    int32_t  pld_l2_accepted;
    int32_t  mtp_accepted;
    double   toks_per_pass;
    /* Hardware execution, overlap, latency & bandwidth telemetry (Milestone 0B) */
    uint64_t npu_jobs_submitted;
    uint64_t npu_jobs_completed;
    uint64_t npu_fallback_layers;
    uint64_t gpu_head_dispatches;
    double   npu_exec_s;
    double   npu_map_s;
    double   npu_exposed_wait_s;
    double   itl_p50_ms;
    double   itl_p95_ms;
    double   itl_p99_ms;
    /* Per-decode-pass wall latency and tokens/pass (I1: unbiased across bursty speculative passes) */
    double   pass_p50_ms;
    double   pass_p95_ms;
    double   pass_p99_ms;
    double   pass_mean_ms;
    double   pass_toks_p50;
    uint64_t npu_wbuf_bytes;
    uint64_t npu_dma_bytes;
    /* Logical kernel weight bytes per pass and per committed token (I2; distinct from DRAM traffic) */
    double   logical_bytes_per_pass;
    double   logical_bytes_per_tok;
    double   est_active_bytes_per_tok;
    char     finish_reason[32];
} TriPiGenStats;

typedef struct {
    double   gguf_open_ms;
    double   tok_init_ms;
    double   pack_cache_open_ms;
    double   weight_pack_ms;
    double   madvise_ms;
    double   npu_validate_ms;
    double   npu_open_ms;
    double   npu_gm_preload_ms;
    double   drafter_open_ms;
    double   gpu_head_open_ms;
    bool     pack_cache_hit;
} TriPiLoadTimers;

/* Speculation auto-gate (csrc/tripi_spec_econ.h): per-engine aggregate over all generation calls.
 * passes/committed count measured speculative passes; skipped_steps are the plain steps a backoff
 * window forced; reprobes are the passes taken right after a window; off_events counts on->off
 * transitions; last_ratio_x1000 is 1000 x (spec ms per committed token) / (plain step ms). */
typedef struct {
    uint64_t passes, committed, skipped_steps, reprobes, off_events;
    double   last_ratio_x1000;
} TriPiSpecGateStats;

typedef struct {
    TriPiModelFamily family;
    char             arch[64];
    int32_t          nl, H, NH, NKV, HD, NE, TOPK, FF, vocab, tmax;
    int32_t          kv_type;
    int32_t          kv_window;
    int32_t          kv_sinks;
    int32_t          global_kv_window;
    int32_t          global_kv_sinks;
    int32_t          global_kv_ring;
    int32_t          effective_context_window;
    uint64_t         kv_bytes;
    bool             has_fused_topk;
    bool             has_mtp;
    bool             has_eagle3;
    bool             has_drafter;
    bool             has_solospec;
    bool             has_zaya_heads;
    bool             has_gpu_head;
    bool             has_gpu_shared;
    bool             has_stream;
    bool             has_npu;
    bool             has_lora;
    int              n_loras;
    bool             can_batch;
    int32_t          max_batch_cap; /* Backend max batch B (e.g. 64 for PixelLM, 8 for MoE/Qwen4/Dense-27B/Gemma-4, 1 otherwise) */
    bool             has_recurrent;
    bool             has_loopres;
    int32_t          num_loops;
    int32_t          loopres_num_loops;
    int32_t          loopres_loop_start;
    int32_t          loopres_loop_end;
    int32_t          loopres_effective_nl;
    char             model_fp[65];
    char             tok_fp[65];
    double           load_s;
    TriPiLoadTimers  load_timers;
    char             default_template[32];
} TriPiEngineInfo;

static inline bool tripi_info_supports_q4_mhsp(const TriPiEngineInfo *info) {
    if (!info) return false;
    if (info->family == TRIPI_FAMILY_QWEN4) return true;
    if (info->family != TRIPI_FAMILY_MOE || !info->has_recurrent ||
        info->has_loopres || info->num_loops > 1 || info->has_mtp ||
        info->kv_window != 0 || info->kv_sinks != 0 || info->global_kv_ring != 0 ||
        (info->kv_type != 0 && info->kv_type != 1)) {
        return false;
    }
    return (strcmp(info->arch, "qwen35") == 0 || strcmp(info->arch, "qwen35moe") == 0);
}

typedef struct TriPiEngine TriPiEngine;

/* Muse Glimmer is TRIPI_FAMILY_MOE with the documented 3:1 SWA / global-NoPE layout.
 * MongrelKV is opened only for this arch, never for arbitrary MoE models. */
static inline bool tripi_arch_is_muse_glimmer(const char *arch) {
    return arch && (strcmp(arch, "muse-glimmer") == 0 || strcmp(arch, "muse_glimmer") == 0);
}

static inline bool tripi_engine_info_is_muse_mkkv(const TriPiEngineInfo *info) {
    return info && info->family == TRIPI_FAMILY_MOE && tripi_arch_is_muse_glimmer(info->arch);
}

static inline bool tripi_engine_info_supports_mkkv(const TriPiEngineInfo *info) {
    if (!info) return false;
    if (info->family == TRIPI_FAMILY_GEMMA4 && info->global_kv_ring > 0) return true;
    return tripi_engine_info_is_muse_mkkv(info);
}

static inline int32_t tripi_engine_info_mkkv_ring(const TriPiEngineInfo *info) {
    if (!info) return 0;
    if (info->global_kv_ring > 0) return info->global_kv_ring;
    if (tripi_engine_info_is_muse_mkkv(info) && info->tmax > 0) return info->tmax;
    return 0;
}

/* Optional streaming callback invoked per newly decoded UTF-8 piece. Return non-zero to cancel. */
typedef int (*TriPiTokenCallback)(int32_t token_id, const char *utf8_piece, size_t piece_len, void *user);

/* Optional cooperative yield predicate checked at clean pass boundaries (e.g., scheduler migration). */
typedef bool (*TriPiYieldCheck)(void *user);

void         tripi_engine_config_default(TriPiEngineConfig *cfg);

/* Snapshot of the per-engine speculation auto-gate counters (see TriPiSpecGateStats). Values are
 * updated by the inference thread without a lock, so reads are racy-but-monotonic; meant for /metrics. */
void         tripi_engine_spec_gate_stats(const TriPiEngine *eng, TriPiSpecGateStats *out);
void         tripi_gen_params_default(TriPiGenParams *p);
bool         tripi_engine_mtp_enabled(const TriPiEngine *eng, const TriPiGenParams *gp);

/* Optional per-phase worker thread overrides passed to tripi_engine_create_ex().
 * Separate from ABI-frozen TriPiEngineConfig so struct size/offsets never change. */
typedef struct {
    int prefill_threads; /* 0 = unset (env/W2/spawned), >0 = explicit prefill active threads */
    int decode_threads;  /* 0 = unset (env/W2/spawned), >0 = explicit decode active threads */
} TriPiEnginePhaseThreads;

TriPiEngine *tripi_engine_create(const TriPiEngineConfig *cfg);
TriPiEngine *tripi_engine_create_ex(const TriPiEngineConfig *cfg,
                                    const TriPiEnginePhaseThreads *phase_opt);
/* Create an engine backed by a registered/synthetic TriPiArchDescriptor + ops vtable (R7). */
TriPiEngine *tripi_engine_create_synthetic(const TriPiArchDescriptor *desc,
                                           void *backend_ctx,
                                           const TriPiEngineInfo *info,
                                           const TriPiEngineConfig *cfg);
void         tripi_engine_destroy(TriPiEngine *eng);

const TriPiResolvedConfig  *tripi_engine_resolved_config(const TriPiEngine *eng);
const TriPiArchDescriptor  *tripi_engine_descriptor(const TriPiEngine *eng);

struct TriPiGemma4Runner;
struct TriPiPixelModel;
struct TriPiRuntime;
struct TriPiV4Dense;
struct TriPiV4Moe;
struct TriPiV4Q4;
struct TriPiV4GptOss;
struct TriPiV4Eagle3;
void                   tripi_engine_info(const TriPiEngine *eng, TriPiEngineInfo *out);
bool                   tripi_engine_has_kv_min_pos(const TriPiEngine *eng);
bool                   tripi_engine_has_mkkv_attn_sculpt(const TriPiEngine *eng);
int32_t                tripi_engine_gemma4_tmax_rope(const TriPiEngine *eng);
/* Explicit owned TLS context operations (S2): tripi_engine_info() is pure read-only with no
 * thread-binding side effects. Use tripi_engine_bind_context() to explicitly bind eng's CIX
 * drafter contexts on the calling thread (no-op for handle-based libtripi_v4 backends),
 * tripi_engine_unbind_context() to clear eng if bound on this thread, and
 * tripi_engine_free_family_slots() to safely free MoE/Qwen4 slots on ANY thread. */
int                    tripi_engine_bind_context(const TriPiEngine *eng);
void                   tripi_engine_unbind_context(const TriPiEngine *eng);
void                   tripi_engine_free_family_slots(TriPiEngine *eng);
bool                   tripi_engine_stream_stats(const TriPiEngine *eng, TriPiStreamStats *out);
const TriPiTokenizer  *tripi_engine_tokenizer(const TriPiEngine *eng);
const TriPiGguf       *tripi_engine_gguf(const TriPiEngine *eng);
TriPiPld              *tripi_engine_pld(TriPiEngine *eng);
struct TriPiGemma4Runner *tripi_engine_gemma4_runner(TriPiEngine *eng);
struct TriPiPixelModel   *tripi_engine_pixel_model(TriPiEngine *eng);
struct TriPiRuntime      *tripi_engine_v4_runtime(TriPiEngine *eng);
struct TriPiV4Dense      *tripi_engine_v4_dense(TriPiEngine *eng);
struct TriPiV4Moe        *tripi_engine_v4_moe(TriPiEngine *eng);
struct TriPiV4Q4         *tripi_engine_v4_q4(TriPiEngine *eng);
struct TriPiV4GptOss     *tripi_engine_v4_gptoss(TriPiEngine *eng);
struct TriPiV4Eagle3     *tripi_engine_v4_eagle3(TriPiEngine *eng);

/* Reset KV / recurrent state for a new sequence. */
void tripi_engine_reset(TriPiEngine *eng);

/* Attach optional external C Zhouyi V3 NPU runner (returns 0 on success, <0 on mismatch/error).
 * Preserves any existing attached runner if validation or scratch allocation fails. */
int tripi_engine_attach_npu(TriPiEngine *eng, void *npu_runner);

/* Last sticky error from prefill/step/generate (0 = ok, <0 = failure). */
int tripi_engine_last_error(const TriPiEngine *eng);

/* Set/query per-phase active worker thread overrides (prefill vs decode) without
 * changing TriPiEngineConfig ABI. Passing 0 clears that phase's override back to
 * W2/spawned default. Values < 0, > TRIPI_PHASE_THREADS_MAX, or exceeding explicit
 * cfg.n_threads fail closed with -1. Effective values > spawned workers clamp to spawned. */
int  tripi_engine_set_phase_threads(TriPiEngine *eng, int prefill_threads, int decode_threads);
void tripi_engine_get_phase_threads(const TriPiEngine *eng,
                                    int *out_prefill_threads,
                                    int *out_decode_threads);

/* Set/get active runtime LoRA scale multiplier in [0.0, 16.0] (default 1.0f).
 * Rejects non-finite/out-of-range values. When !info.has_lora (e.g. base model or
 * Gemma-4 fused TNPU graphs), returns 0 for 1.0f and -1 for any other scale. */
int   tripi_engine_set_lora_scale_mult(TriPiEngine *eng, float scale_mult);
float tripi_engine_get_lora_scale_mult(const TriPiEngine *eng);

/* Low-level prefill / decode / logits (explicit status separation via *_ex) */
int     tripi_engine_prefill_embeds_ex(TriPiEngine *eng, const int32_t *ids, const float *embeds_opt,
                                       int n, int pos0, bool do_head, float *out_h, int32_t *out_tok);
int     tripi_engine_prefill_ex(TriPiEngine *eng, const int32_t *ids, int n, int pos0, bool do_head,
                                float *out_h, int32_t *out_tok);
int     tripi_engine_prefill_all_h_ex(TriPiEngine *eng, const int32_t *ids, int n, int pos0,
                                      float *out_all_h);
int     tripi_engine_step_ex(TriPiEngine *eng, int32_t tok, int pos, float *out_h, int32_t *out_tok);
int     tripi_engine_body_step_ex(TriPiEngine *eng, int32_t tok, int pos, float *out_h);
int32_t tripi_engine_prefill(TriPiEngine *eng, const int32_t *ids, int n, int pos0, bool do_head, float *out_h);
int32_t tripi_engine_step(TriPiEngine *eng, int32_t tok, int pos, float *out_h);
const TriPiResolvedPlan *tripi_engine_plan(const TriPiEngine *eng);
int     tripi_engine_logits(TriPiEngine *eng, const float *h, float *out_logits);
int     tripi_engine_save_live_slot(TriPiEngine *eng, int slot_id, int n_pos);
/* Multi-slot batched forward (uses NPU dense27b + Mali-G720 GPU head when active, else CPU). */
int     tripi_engine_batch_forward(TriPiEngine *eng, int B, const int *slot_ids, const int *pos0s,
                                   const int *lens, const int32_t *flat_ids, int is_verify,
                                   int32_t *out_argmax_opt, float *out_h_final_opt);
/* Batched LM head argmax (routes to Mali-G720 GPU head when active, else CPU). */
int     tripi_engine_head_batch_argmax(TriPiEngine *eng, const float *h_rows, int M_tok, int32_t *out_ids);

/* W9.1: Generic batched LM-head top-k handoff (template: Gemma-4 fused top-k + tripi_engine_sample_topk). */
typedef struct {
    int32_t        top_k;          /* 1..256; <=0 or >256 signals full-vocab fallback */
    float          repeat_penalty; /* <= 1.0001f means none */
    const int32_t *recent_ids;
    int            n_recent;
    int32_t       *out_ids;        /* caller buffer [top_k], sorted desc by (val, -id) */
    float         *out_vals;       /* caller buffer [top_k], sorted desc by (val, -id) */
    int32_t        n_out;          /* output count written (0 if unsupported/fallback) */
} TriPiHeadTopkReq;

int     tripi_engine_head_batch_topk(TriPiEngine *eng, const float *h_rows, int M_tok,
                                     TriPiHeadTopkReq *reqs);
/* Batched MTP drafting across B slots (out_drafts stride k; out_n_drafts[b] in 0..k). */
int     tripi_engine_batch_mtp_draft(TriPiEngine *eng, int B, const int *slot_ids, const float *last_h,
                                     const int32_t *last_toks, int k, int32_t *out_drafts, int *out_n_drafts);
/* Optional sequence checkpoint serialization via backend coarse ops facade (R7). */
int     tripi_engine_checkpoint_save(TriPiEngine *eng, int slot_id, void *buf, size_t cap, size_t *out_len);
int     tripi_engine_checkpoint_load(TriPiEngine *eng, int slot_id, const void *buf, size_t len);
void    tripi_canonicalize_sampler(const TriPiGenParams *in, int vocab, TriPiCanonSampler *out);
int32_t tripi_engine_sample(const float *logits, int vocab, const TriPiGenParams *p, uint64_t *rng_state,
                            const int32_t *recent_ids, int n_recent);
/* Sample directly from pre-ranked descending top-k candidates (1..256, repeat penalty already applied). */
int32_t tripi_engine_sample_topk(const int32_t *top_ids, const float *top_vals, int n_top, int vocab,
                                 const TriPiGenParams *p, uint64_t *rng_state);

/* Extended generation with optional cooperative yield predicate and in/out sampler RNG state. */
int tripi_engine_generate_embeds_ex(
    TriPiEngine *eng,
    const int32_t *prompt_ids,
    const float *prompt_embeds_opt,
    int n_prompt,
    const TriPiGenParams *params,
    TriPiTokenCallback cb,
    void *cb_user,
    TriPiYieldCheck yield_fn,
    void *yield_user,
    uint64_t *io_rng_state,
    int32_t **out_ids_opt,
    int *out_n_ids_opt,
    TriPiGenStats *out_stats
);

/* High-level generation from token IDs + optional pre-spliced multimodal float embeddings [n_prompt, H] */
int tripi_engine_generate_embeds(
    TriPiEngine *eng,
    const int32_t *prompt_ids,
    const float *prompt_embeds_opt,
    int n_prompt,
    const TriPiGenParams *params,
    TriPiTokenCallback cb,
    void *cb_user,
    int32_t **out_ids_opt,
    int *out_n_ids_opt,
    TriPiGenStats *out_stats
);

/* High-level generation from token IDs (handles Plain, MTP, Hybrid PLD+MTP, PLD, Eagle3, stop strings, streaming) */
int tripi_engine_generate_ids(
    TriPiEngine *eng,
    const int32_t *prompt_ids,
    int n_prompt,
    const TriPiGenParams *params,
    TriPiTokenCallback cb,
    void *cb_user,
    int32_t **out_ids_opt,
    int *out_n_ids_opt,
    TriPiGenStats *out_stats
);

/* Optional Canvas M-RoPE 3D (T, H, W) positions + generation delta for MiniCPM-V-4.7 */
int     tripi_engine_set_mrope(TriPiEngine *eng, const int32_t *pos_3xn, int n_pos,
                               int rope_delta, const int32_t sec[3]);
void    tripi_engine_clear_mrope(TriPiEngine *eng);

/* Process RSS / HWM telemetry in MiB */
void tripi_proc_mem_mib(double *out_rss_mib, double *out_hwm_mib);

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_ENGINE_C_H */
