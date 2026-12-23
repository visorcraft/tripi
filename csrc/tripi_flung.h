/*
 * tripi_flung.h - Pure-C11 FLUNG-8B Continuous-Latent Semi-AR Block-Diffusion Engine.
 *
 * Implements the TextDiT continuous-latent flow-map language model with:
 *   - One-time batched precomputation of Q2_0 adaLN modulations across the fixed
 *     SDE-backtrack time schedule (stored in FP16, raw Q2_0 pages released via madvise)
 *   - Weight-stationary M=128 ARMv9.2 USMMLA (Q4_G32) and SMMLA (Q8_I8MM4) GEMM
 *     with portable C11 fallback
 *   - Head-major Q8_0 (default, ~253 KiB/tok) or FP16 clean KV cache with ephemeral
 *     bidirectional block attention during denoising
 *   - Optional Zhouyi V3 NPU (TNPU0002) and Mali-G720 GPU head cooperative split hooks
 *   - Exact semi-AR block-diffusion sampler (SDE backtrack, sparse top-p nucleus
 *     clean estimate with direct-mapped FP16 normalized embedding cache, stable_stop)
 */
#ifndef TRIPI_FLUNG_H
#define TRIPI_FLUNG_H

#include <stddef.h>
#include <stdint.h>

#include "tripi_gguf.h"
#include "tripi_lora_types.h"
#include "tripi_npu.h"

#ifdef __cplusplus
extern "C" {
#endif

#define TRIPI_FLUNG_DEFAULT_NL          34
#define TRIPI_FLUNG_DEFAULT_H           3584
#define TRIPI_FLUNG_DEFAULT_FF          9600
#define TRIPI_FLUNG_DEFAULT_NH          56
#define TRIPI_FLUNG_DEFAULT_NKV         56
#define TRIPI_FLUNG_DEFAULT_HD          64
#define TRIPI_FLUNG_DEFAULT_VOCAB       151936
#define TRIPI_FLUNG_DEFAULT_MAX_CONTEXT 16384
#define TRIPI_FLUNG_DEFAULT_ROPE_THETA  10000.0f
#define TRIPI_FLUNG_DEFAULT_LN_EPS      1e-6f
#define TRIPI_FLUNG_DEFAULT_RMS_EPS     1e-6f
#define TRIPI_FLUNG_DEFAULT_EMBED_SCALE 1.2f
#define TRIPI_FLUNG_DEFAULT_TIME_DIM    256
#define TRIPI_FLUNG_DEFAULT_BLOCK_SIZE  128
#define TRIPI_FLUNG_DEFAULT_SDE_GAMMA   5.0f
#define TRIPI_FLUNG_DEFAULT_T_MIN       0.01f
#define TRIPI_FLUNG_DEFAULT_EPS_MIN     0.001f
#define TRIPI_FLUNG_DEFAULT_FLOW_SCALE  1.0f
#define TRIPI_FLUNG_DEFAULT_STEPS       64
#define TRIPI_FLUNG_DEFAULT_STABLE_STOP 4
#define TRIPI_FLUNG_DEFAULT_TEMP        0.3f
#define TRIPI_FLUNG_DEFAULT_TOP_P       0.9f
#define TRIPI_FLUNG_DEFAULT_SEED        1973
#define TRIPI_FLUNG_DEFAULT_EOS_ID      151643
#define TRIPI_FLUNG_DEFAULT_EOT_ID      151645

enum {
    TRIPI_FLUNG_KV_Q8_0 = 0, /* 253 KiB/tok across 34 layers (~1.0 GiB at 4K context) */
    TRIPI_FLUNG_KV_F16  = 1, /* 476 KiB/tok across 34 layers (~1.95 GiB at 4K context) */
};

typedef struct TriPiFlung TriPiFlung;

typedef struct {
    const uint8_t *ptr;
    uint64_t       nbytes;
    int32_t        ggml_type;
} TriPiFlungTensor;

typedef struct {
    TriPiFlungTensor attn_mod;    /* [3*H, H] (e.g. Q2_0) */
    TriPiFlungTensor ffn_mod;     /* [3*H, H] (e.g. Q2_0) */
    TriPiFlungTensor attn_qkv;    /* [3*H, H] */
    const float     *q_norm;      /* [HD] FP32 */
    const float     *k_norm;      /* [HD] FP32 */
    TriPiFlungTensor attn_output; /* [H, H] */
    TriPiFlungTensor ffn_up;      /* [2*FF, H]: gate [0..FF), up [FF..2*FF) */
    TriPiFlungTensor ffn_down;    /* [H, FF] */

    /* Optional Heretic low-rank post-gate edits: y + b @ (a @ y); NULL when edit_rank == 0 */
    const float     *attn_edit_a; /* [edit_rank, H] FP32 or NULL */
    const float     *attn_edit_b; /* [H, edit_rank] FP32 or NULL */
    const float     *ffn_edit_a;  /* [edit_rank, H] FP32 or NULL */
    const float     *ffn_edit_b;  /* [H, edit_rank] FP32 or NULL */
} TriPiFlungLayerSpec;

typedef struct {
    int32_t nl;
    int32_t H;
    int32_t FF;
    int32_t NH;
    int32_t NKV;
    int32_t HD;
    int32_t vocab;
    int32_t max_context;
    int32_t time_embed_dim;
    int32_t block_size;
    int32_t edit_rank;
    int32_t default_steps;
    int32_t default_stable_stop;
    int32_t eos_id;
    int32_t eot_id;

    float   rope_theta;
    float   ln_eps;
    float   rms_eps;
    float   embed_scale;
    float   sde_gamma;
    float   t_min;
    float   eps_min;
    float   flow_residual_scale;
    float   default_temp;
    float   default_top_p;

    /* Runtime tuning */
    int32_t max_kv;           /* KV cache capacity in tokens (default 4096, <= max_context) */
    int32_t kv_type;          /* TRIPI_FLUNG_KV_Q8_0 (0) or TRIPI_FLUNG_KV_F16 (1) */
    int32_t n_threads;        /* 0 = auto (8 big cores on host) */
    int32_t prepack_weights;  /* 1 = prepack trunk/head into Q4_G32/Q8_I8MM4, 0 = raw */
    int32_t mod_is_file_mmap; /* 1 = raw tensor memory is file-backed mmap (safe for MADV_DONTNEED) */

    /* Global weights and biases */
    TriPiFlungTensor tok_embd;       /* [vocab, H] */
    TriPiFlungTensor self_cond_w;    /* [H, 2*H] */
    const float     *self_cond_b;    /* [H] FP32 */
    TriPiFlungTensor time_in_w;      /* [H, time_embed_dim] */
    const float     *time_in_b;      /* [H] FP32 */
    TriPiFlungTensor time_out_w;     /* [H, H] */
    const float     *time_out_b;     /* [H] FP32 */
    TriPiFlungTensor time_ref_in_w;  /* [H, time_embed_dim] */
    const float     *time_ref_in_b;  /* [H] FP32 */
    TriPiFlungTensor time_ref_out_w; /* [H, H] */
    const float     *time_ref_out_b; /* [H] FP32 */
    TriPiFlungTensor flow_head_w;    /* [H, H] */
    const float     *flow_head_b;    /* [H] FP32 */
    TriPiFlungTensor output_w;       /* [vocab, H] */
    const float     *output_b;       /* [vocab] FP32 */

    const TriPiFlungLayerSpec *layers; /* length = nl */
} TriPiFlungSpec;

typedef struct {
    int32_t max_kv;           /* 0 = default 4096 */
    int32_t kv_type;          /* TRIPI_FLUNG_KV_Q8_0 (0) or TRIPI_FLUNG_KV_F16 (1) */
    int32_t n_threads;        /* 0 = auto */
    int32_t prepack_weights;  /* -1 or 1 = on, 0 = off */
    int32_t precompute_steps; /* 0 = use GGUF default_steps (64), >0 = explicit */
} TriPiFlungConfig;

/* Optional Mali-G720 GPU head split callbacks for the M=128, V=151936 output projection.
 * Computes output_w[gpu_r0 .. gpu_r0+gpu_N) @ h2^T into out_logits[r * vocab + gpu_r0 .. +gpu_N)
 * asynchronously while CPU computes the complementary vocab rows in parallel. */
typedef int (*TriPiFlungGpuHeadSubmitFn)(
    void        *user,
    const float *h2,
    int          n_rows,
    int          H,
    int          gpu_r0,
    int          gpu_N,
    float       *out_logits,
    int          vocab
);
typedef int (*TriPiFlungGpuHeadWaitFn)(void *user, double *out_gpu_ms);

typedef struct {
    TriPiFlungGpuHeadSubmitFn submit_fn;
    TriPiFlungGpuHeadWaitFn   wait_fn;
    void                     *user;
    int32_t                   gpu_r0;        /* start vocab row (multiple of 4) */
    int32_t                   gpu_N;         /* vocab rows handled by GPU (multiple of 4) */
    int32_t                   gpu_adds_bias; /* 1 if GPU already added output_b, 0 if CPU adds it */
} TriPiFlungGpuHeadHooks;

typedef struct {
    int32_t max_new_tokens; /* default 2048 (capped by max_kv - prompt_len) */
    int32_t steps;          /* 0 = spec.default_steps (64); must be >= 2 */
    int32_t stable_stop;    /* < 0 = spec.default_stable_stop (4); 0 = disabled */
    float   temperature;    /* <= 0.0f = spec.default_temp (0.3f) */
    float   top_p;          /* <= 0.0f = spec.default_top_p (0.9f), in (0, 1] */
    int64_t seed;           /* >= 0 = deterministic seed (default 1973); < 0 = random */
    int32_t stop_id;        /* < 0 = spec.eot_id (151645 = <|im_end|>) */
} TriPiFlungGenParams;

/* Streaming per-token callback (invoked in order up to stop_id). Return non-zero to cancel. */
typedef int (*TriPiFlungTokenCb)(int32_t token_id, int32_t block_idx, void *user);

/* Optional per-block callback invoked after each denoised block. Return non-zero to cancel. */
typedef int (*TriPiFlungBlockCb)(
    const int32_t *token_ids,
    int32_t        n_emit,
    int32_t        block_idx,
    int32_t        n_forwards,
    double         block_s,
    void          *user
);

typedef struct {
    int32_t  prompt_tokens;
    int32_t  generated_tokens; /* reply tokens emitted (truncated before stop_id) */
    int32_t  raw_block_tokens; /* total denoised positions across all blocks */
    int32_t  n_blocks;
    int32_t  n_forwards;       /* denoiser forward passes */
    int32_t  n_clean_passes;   /* prefill chunks + clean block commits */
    double   nfe_per_block;
    double   total_s;
    double   prefill_s;
    double   decode_s;         /* denoiser forwards + clean commits */
    double   sampler_s;        /* host clean_estimate + noise + backtrack */
    double   ttft_ms;          /* wall time until first block completes */
    double   prefill_tps;
    double   decode_tps;       /* generated_tokens / max(1e-9, total_s - prefill_s) */
    double   overall_tps;      /* generated_tokens / max(1e-9, total_s) */
    double   npu_exec_s;
    double   gpu_head_s;
    uint64_t npu_jobs;
    int64_t  seed_used;
    int32_t  stopped_by_eot;
    int32_t  stopped_by_cb;
} TriPiFlungStats;

typedef struct {
    int32_t  nl, H, FF, NH, NKV, HD, vocab, max_context, block_size, edit_rank;
    int32_t  max_kv, kv_len, kv_type, n_threads;
    int32_t  mod_steps_cached;
    int32_t  prepacked;
    int32_t  has_npu;
    int32_t  has_gpu_head;
    uint64_t kv_bytes;
    uint64_t mod_cache_bytes;
    uint64_t prepack_bytes;
    double   load_s;
    double   mod_precompute_s;
} TriPiFlungInfo;

void tripi_flung_spec_default(TriPiFlungSpec *spec);
void tripi_flung_config_default(TriPiFlungConfig *cfg);
void tripi_flung_gen_params_default(TriPiFlungGenParams *p);

/* Create FLUNG runtime from explicit weight specification. */
TriPiFlung *tripi_flung_create(const TriPiFlungSpec *spec, char *err_buf, size_t err_cap);

/* Create FLUNG runtime directly from an opened GGUF handle (reads flung.* keys and tensors).
 * The caller must keep `gguf` alive until tripi_flung_destroy() is called. */
TriPiFlung *tripi_flung_open_gguf(
    const TriPiGguf        *gguf,
    const TriPiFlungConfig *cfg_opt,
    char                   *err_buf,
    size_t                  err_cap
);

void tripi_flung_destroy(TriPiFlung *f);
void tripi_flung_reset_kv(TriPiFlung *f);
int  tripi_flung_kv_len(const TriPiFlung *f);
void tripi_flung_info(const TriPiFlung *f, TriPiFlungInfo *out);
int  tripi_flung_set_threads(TriPiFlung *f, int n_threads);

/* Precompute all (steps + 1) time-conditioned adaLN modulations [nl][steps+1][2][3*H] in FP16
 * via a single batched multithreaded pass and release raw file-backed Q2_0 modulation pages.
 * Slot 0 = clean (t=0, t_ref=0); slot s = 1..steps = SDE-backtracked denoiser step (s - 1). */
int tripi_flung_precompute_mods(TriPiFlung *f, int steps);

/* Optional Zhouyi V3 NPU (TNPU0002) cooperative execution hooks (NULL/detach -> pure CPU). */
int  tripi_flung_attach_npu(TriPiFlung *f, TriPiNpuDense27B *npu, int take_ownership);
int  tripi_flung_attach_npu_dir(TriPiFlung *f, const char *npu_cache_dir, char *err_buf, size_t err_cap);
void tripi_flung_detach_npu(TriPiFlung *f);

/* Optional Mali-G720 GPU head split hook for the output projection (NULL/detach -> pure CPU). */
int  tripi_flung_attach_gpu_head(TriPiFlung *f, const TriPiFlungGpuHeadHooks *hooks);
void tripi_flung_detach_gpu_head(TriPiFlung *f);

/* Compute clean embedding states: out[r] = embed_scale * normalize_L2(E[ids[r]]) [n * H]. */
int tripi_flung_clean_state(TriPiFlung *f, const int32_t *ids, int n, float *out_f32);

/* Forward clean tokens at t = t_ref = 0 (hint = clean) and commit their K/V to the cache. */
int tripi_flung_run_clean(TriPiFlung *f, const int32_t *ids, const int32_t *positions, int n);

/* Execute one FLUNG TextDiT block forward pass for `n` tokens (`1 <= n <= block_size`).
 *   - x_t[n * H], hint[n * H]: continuous latent states and self-conditioning hints.
 *   - positions[n]: exact integer RoPE positions.
 *   - t, t_ref: flow time and reference time (used if mod_slot < 0 or uncached).
 *   - mod_slot: >= 0 selects precomputed modulation slot (0=clean, 1..steps=denoiser step),
 *               < 0 matches (t, t_ref) against the cache or evaluates modulations on the fly.
 *   - commit_kv: 0 = ephemeral K/V (denoising), 1 = commit K/V and advance kv_len += n.
 *   - out_flow_opt: if non-NULL, writes flow velocity residual [n * H] after first LayerNorm.
 *   - out_logits_opt: if non-NULL, writes logits [n * vocab] after second LayerNorm + output_b. */
int tripi_flung_forward_block(
    TriPiFlung    *f,
    const float   *x_t,
    const float   *hint,
    const int32_t *positions,
    int            n,
    float          t,
    float          t_ref,
    int            mod_slot,
    int            commit_kv,
    float         *out_flow_opt,
    float         *out_logits_opt
);

int tripi_flung_set_lora(TriPiFlung *f, const TriPiLoraSpec *spec);
int tripi_flung_set_lora_scale(TriPiFlung *f, float scale_mult);

/* Full semi-AR block-diffusion generation from rendered prompt token IDs.
 * Resets KV cache, prefills prompt in 128-aligned chunks with pad = (-prompt_len) % block_size,
 * denoises blocks via SDE backtrack + sparse top-p nucleus clean_estimate + stable_stop,
 * stops on stop_id (<|im_end|> = 151645), and streams tokens via on_token / on_block. */
int tripi_flung_generate(
    TriPiFlung                *f,
    const int32_t             *prompt_ids,
    int                        prompt_len,
    const TriPiFlungGenParams *params_opt,
    TriPiFlungTokenCb          on_token,
    TriPiFlungBlockCb          on_block,
    void                      *cb_user,
    int32_t                   *out_tokens_opt,
    int                        max_out_tokens,
    int                       *out_n_tokens_opt,
    TriPiFlungStats           *out_stats_opt
);

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_FLUNG_H */
