/*
 * tripi_lora_train.h - Offline Frozen-Backbone LoRA Trainer, Resource Budgeter,
 *                      Exact Analytic Backward, Full-Model Dense GQA & Hybrid GDN BPTT,
 *                      Deterministic AdamW & Atomic PEFT SafeTensors Export (X6 / Phase 5D).
 *
 * Pure GNU C11, C++17 header compatible, zero abort()/exit() in library code.
 * Supports:
 *   1. Single-projection frozen-backbone trainer (`TriPiLoraTrainer`) with finite-difference
 *      self-check and SafeTensors export.
 *   2. Full-model frozen-backbone GGUF trainer (`TriPiLoraModelTrainer`) with zero full-FP32
 *      weight duplication (on-the-fly row/block dequantization), JSONL dataset + assistant-only
 *      masking, per-layer activation checkpointing, chunked GDN BPTT state sub-checkpointing
 *      (seq_len <= 512, peak RSS <= 24 GiB on 30 GiB CIX P1), TriPiExecutor parallelism, and
 *      atomic multi-layer PEFT SafeTensors + adapter_config.json export (including exact qwen35
 *      V-head order matching csrc/tripi_lora.c).
 */
#ifndef TRIPI_LORA_TRAIN_H
#define TRIPI_LORA_TRAIN_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "tripi_lora_types.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Part 1: Shared Hyperparameter Types & Single-Layer Frozen-Backbone Trainer
 * ============================================================================ */

typedef enum {
    TRIPI_LORA_LOSS_MSE           = 0,
    TRIPI_LORA_LOSS_CROSS_ENTROPY = 1
} TriPiLoraLossKind;

typedef enum {
    TRIPI_LORA_LR_CONSTANT = 0,
    TRIPI_LORA_LR_LINEAR   = 1,
    TRIPI_LORA_LR_COSINE   = 2
} TriPiLoraLrSchedule;

typedef struct {
    int32_t             layer_idx;                   /* Target transformer layer [0, 255] */
    TriPiLoraSlot       slot;                        /* Target projection slot (e.g. TRIPI_LORA_Q) */
    int32_t             in_dim;                      /* K (> 0) */
    int32_t             out_dim;                     /* N (> 0) */
    int32_t             rank;                        /* r in [1, 1024] */
    float               alpha;                       /* LoRA alpha (> 0, default = rank) */
    bool                use_rslora;                  /* false: alpha/r, true: alpha/sqrt(r) */
    int32_t             batch_size;                  /* Max micro-batch size B (>= 1) */
    TriPiLoraLossKind   loss_kind;                   /* MSE or cross-entropy */
    TriPiLoraLrSchedule lr_schedule;                 /* constant, linear, or cosine */
    float               lr;                          /* Peak learning rate (> 0) */
    float               min_lr;                      /* Floor learning rate (>= 0, <= lr) */
    float               beta1;                       /* AdamW beta1 in [0, 1) (default 0.9) */
    float               beta2;                       /* AdamW beta2 in [0, 1) (default 0.999) */
    float               eps;                         /* AdamW epsilon (> 0, default 1e-8) */
    float               weight_decay;                /* Decoupled AdamW weight decay (>= 0) */
    float               grad_clip_norm;              /* Global L2 norm clip (<= 0 disables) */
    uint32_t            warmup_steps;                /* Linear warmup steps before decay */
    uint32_t            total_steps;                 /* Total planned optimizer steps (>= 1) */
    uint64_t            seed;                        /* Deterministic PRNG seed for A init */
    uint64_t            max_ram_bytes;               /* Hard RAM ceiling (0 -> default 512 MiB) */
    bool                include_frozen_in_budget;    /* Account for frozen backbone weight RAM */
    uint64_t            frozen_weight_bytes_override;/* Optional quantized frozen size override */
} TriPiLoraTrainConfig;

typedef struct {
    uint64_t param_bytes;           /* A [r, K] + B [N, r] FP32 parameters */
    uint64_t grad_bytes;            /* dA + dB FP32 gradients */
    uint64_t opt_m_bytes;           /* AdamW first moment m */
    uint64_t opt_v_bytes;           /* AdamW second moment v */
    uint64_t activation_bytes;      /* Forward/backward x, mid, dmid, y scratch */
    uint64_t frozen_backbone_bytes; /* Read-only frozen backbone weight bytes */
    uint64_t adapter_export_bytes;  /* Exact output SafeTensors file byte size */
    uint64_t total_ram_bytes;       /* Peak working RAM estimate */
    uint64_t max_ram_bytes;         /* Effective RAM ceiling checked */
    bool     fits_budget;           /* True iff total_ram_bytes <= max_ram_bytes */
} TriPiLoraTrainBudget;

typedef struct {
    uint32_t step;
    float    lr_used;
    double   grad_norm;
    bool     clipped;
} TriPiLoraStepMetrics;

typedef struct {
    double max_abs_err_a;
    double max_rel_err_a;
    double max_abs_err_b;
    double max_rel_err_b;
    double max_abs_err_x;
    double max_rel_err_x;
    double max_rel_err_all;
    bool   passed;
} TriPiLoraGradCheckResult;

typedef struct TriPiLoraTrainer TriPiLoraTrainer;

/* Populate deterministic defaults (K=16, N=16, r=4, alpha=8, AdamW cosine, 512 MiB cap). */
void tripi_lora_train_config_default(TriPiLoraTrainConfig *cfg);

/* Map TriPiLoraSlot <-> canonical HF PEFT module suffix (matching tripi_lora.c). */
const char *tripi_lora_train_slot_peft_name(TriPiLoraSlot slot);
bool        tripi_lora_train_slot_from_name(const char *name, TriPiLoraSlot *out_slot);

/*
 * Estimate activation, gradient, AdamW m/v optimizer state, frozen weight, and output
 * adapter bytes BEFORE allocation.
 * Populates `out` on any structurally valid config.
 * Returns 0 iff valid AND `out->fits_budget == true`; returns -1 (with reason in `err`)
 * on invalid config, arithmetic overflow, or RAM ceiling exceeded.
 */
int tripi_lora_train_budget(const TriPiLoraTrainConfig *cfg,
                            TriPiLoraTrainBudget *out,
                            char *err, size_t err_cap);

/*
 * Create a frozen-backbone LoRA trainer after enforcing `tripi_lora_train_budget()`.
 * `w_frozen_opt` is an optional caller-owned read-only [out_dim, in_dim] row-major FP32
 * matrix (never mutated); pass NULL for pure adapter delta (W_frozen = 0).
 * Initializes A deterministically from cfg->seed and B to exact 0.
 */
TriPiLoraTrainer *tripi_lora_train_create(const TriPiLoraTrainConfig *cfg,
                                          const float *w_frozen_opt,
                                          char *err, size_t err_cap);

void tripi_lora_train_destroy(TriPiLoraTrainer *tr);

/* Read-only / mutable accessors */
const TriPiLoraTrainConfig *tripi_lora_train_config(const TriPiLoraTrainer *tr);
const TriPiLoraTrainBudget *tripi_lora_train_budget_info(const TriPiLoraTrainer *tr);
float                       tripi_lora_train_scale(const TriPiLoraTrainer *tr);
float                       tripi_lora_train_lr_at_step(const TriPiLoraTrainConfig *cfg, uint32_t step);
uint32_t                    tripi_lora_train_step_count(const TriPiLoraTrainer *tr);

const float *tripi_lora_train_weight_a(const TriPiLoraTrainer *tr);
const float *tripi_lora_train_weight_b(const TriPiLoraTrainer *tr);
float       *tripi_lora_train_weight_a_mut(TriPiLoraTrainer *tr);
float       *tripi_lora_train_weight_b_mut(TriPiLoraTrainer *tr);
const float *tripi_lora_train_grad_a(const TriPiLoraTrainer *tr);
const float *tripi_lora_train_grad_b(const TriPiLoraTrainer *tr);

/*
 * Forward pass: out_y[b, o] = (W_frozen * x)[b, o] + scale * (B * (A * x))[b, o]
 * Caches x [batch, in_dim] and mid = A*x [batch, rank] inside trainer scratch for backward.
 * Returns 0 on success, -1 on invalid arguments or batch > cfg.batch_size.
 */
int tripi_lora_train_forward(TriPiLoraTrainer *tr,
                             const float *x, int32_t batch,
                             float *out_y);

/*
 * Loss functions computing scalar mean loss and exact analytic dL/dy [batch, out_dim].
 * - MSE: L = (1 / (B * N)) * sum_{b,o} (y[b,o] - target_y[b,o])^2
 * - Cross-Entropy: L = -(1 / B) * sum_b log softmax(y[b])[target_cls[b]]
 * `out_dy` may be NULL for evaluation-only loss computation.
 */
int tripi_lora_train_loss_mse(const float *y, const float *target_y,
                              int32_t batch, int32_t out_dim,
                              double *out_loss, float *out_dy);

int tripi_lora_train_loss_cross_entropy(const float *y, const int32_t *target_cls,
                                        int32_t batch, int32_t out_dim,
                                        double *out_loss, float *out_dy);

/* Clear accumulated gradients dA and dB. */
void tripi_lora_train_zero_grad(TriPiLoraTrainer *tr);

/*
 * Exact analytic backward pass accumulating into dA [rank, in_dim] and dB [out_dim, rank],
 * and optionally writing dL/dx [batch, in_dim] into `out_dx_opt`.
 * Requires a preceding tripi_lora_train_forward() with matching `batch`.
 */
int tripi_lora_train_backward(TriPiLoraTrainer *tr,
                              const float *dy, int32_t batch,
                              float *out_dx_opt);

/*
 * Deterministic AdamW optimizer step with global L2 gradient clipping and cosine/linear LR.
 * Fails closed (-1, no parameter mutation) if any gradient or parameter is non-finite.
 */
int tripi_lora_train_step(TriPiLoraTrainer *tr, TriPiLoraStepMetrics *out_metrics_opt);

/*
 * Central finite-difference numerical gradient self-check for dA, dB, and dx.
 * Evaluates (L(theta + eps) - L(theta - eps)) / (2 * eps) against analytic backward.
 * Does not permanently modify trainer weights or gradients.
 * `tol_rel` sets pass threshold (default 1e-4 if <= 0).
 */
int tripi_lora_train_gradcheck(TriPiLoraTrainer *tr,
                               const float *x,
                               const float *target_y_opt,
                               const int32_t *target_cls_opt,
                               int32_t batch,
                               double eps,
                               double tol_rel,
                               TriPiLoraGradCheckResult *out,
                               char *err, size_t err_cap);

/*
 * Export trained LoRA adapter as a validated standard SafeTensors buffer containing
 * `__metadata__` (alpha, rank, use_rslora, lora_a, lora_b) and F32 PEFT tensors
 * (`base_model.model.model.layers.<L>.<mod>.lora_A.weight` and `.lora_B.weight`),
 * directly readable back by `tripi_lora_open_buffer()`.
 * Caller frees `*out_buf`.
 */
int tripi_lora_train_export_safetensors(const TriPiLoraTrainer *tr,
                                        uint8_t **out_buf, size_t *out_len,
                                        char *err, size_t err_cap);

/*
 * Atomically write the exported SafeTensors adapter to `out_path` via temp file + fsync + rename.
 * If `write_adapter_config` is true, also atomically writes sibling `adapter_config.json`.
 */
int tripi_lora_train_save_atomic(const TriPiLoraTrainer *tr,
                                 const char *out_path,
                                 bool write_adapter_config,
                                 char *err, size_t err_cap);

/* ============================================================================
 * Part 2: Full-Model Offline Frozen-Backbone GGUF LoRA Trainer (Phase 5D)
 *   - Family 1: Dense GQA (llama, qwen2, qwen3, ernie4_5)
 *   - Family 2: Hybrid GDN + GQA (qwen35: SmolSwarm-9B / EcoSlop-9B / Qwen3.5)
 * ============================================================================ */

#define TRIPI_LORA_MODEL_MAX_SEQ_LEN      512
#define TRIPI_LORA_MODEL_DEFAULT_GDN_CHK  32
#define TRIPI_LORA_MODEL_MAX_GDN_CHK      64
#define TRIPI_LORA_MODEL_DEFAULT_MAX_RAM  (24ULL * 1024ULL * 1024ULL * 1024ULL)

typedef enum {
    TRIPI_LORA_MODEL_UNKNOWN    = 0,
    TRIPI_LORA_MODEL_DENSE_GQA  = 1,
    TRIPI_LORA_MODEL_HYBRID_GDN = 2
} TriPiLoraModelFamily;

typedef struct {
    const char         *model_path;          /* Path to frozen base GGUF (single or split) */
    uint32_t            target_slot_mask;    /* Bitmask of (1u << TriPiLoraSlot) */
    int32_t             layer_start;         /* Inclusive first layer index (default 0) */
    int32_t             layer_end;           /* Inclusive last layer index (-1 => nl - 1) */
    int32_t             rank;                /* LoRA rank r in [1, 1024] (default 8) */
    float               alpha;               /* LoRA alpha (> 0, default 16.0) */
    bool                use_rslora;          /* false: alpha/r, true: alpha/sqrt(r) */
    int32_t             seq_len;             /* Max sequence length in [2, 512] (default 256) */
    int32_t             grad_accum_steps;    /* Micro-batch sequences per optimizer step (>= 1) */
    int32_t             gdn_chunk_size;      /* GDN BPTT sub-checkpoint chunk C in [1, 64] (0 => 32) */
    int32_t             n_threads;           /* TriPiExecutor thread count (0 => 4, max 16) */
    TriPiLoraLrSchedule lr_schedule;         /* constant, linear, or cosine (default cosine) */
    float               lr;                  /* Peak learning rate (default 2e-4) */
    float               min_lr;              /* Floor learning rate (default 1e-5) */
    float               beta1;               /* AdamW beta1 in [0, 1) (default 0.9) */
    float               beta2;               /* AdamW beta2 in [0, 1) (default 0.999) */
    float               eps;                 /* AdamW epsilon (> 0, default 1e-8) */
    float               weight_decay;        /* Decoupled weight decay (>= 0, default 0.01) */
    float               grad_clip_norm;      /* Global L2 norm clip (<= 0 disables, default 1.0) */
    uint32_t            warmup_steps;        /* Linear warmup steps before decay */
    uint32_t            total_steps;         /* Planned total optimizer steps (>= 1) */
    uint64_t            seed;                /* Deterministic PRNG seed */
    uint64_t            max_ram_bytes;       /* Hard RSS/RAM cap (0 => 24 GiB default) */
    bool                assistant_only_loss; /* Mask non-assistant tokens in messages/prompt-completion */
} TriPiLoraModelConfig;

typedef struct {
    TriPiLoraModelFamily family;
    char                 arch[64];
    int32_t              nl;
    int32_t              n_gdn_layers;
    int32_t              n_attn_layers;
    int32_t              H;
    int32_t              NH;
    int32_t              NKV;
    int32_t              HD;
    int32_t              rope_dim;
    int32_t              rope_type;          /* 0 = interleaved, 1 = NeoX */
    int32_t              FF;
    int32_t              vocab;
    int32_t              gdn_nk;
    int32_t              gdn_nv;
    int32_t              gdn_dk;
    int32_t              gdn_dv;
    int32_t              gdn_dconv;
    int32_t              gdn_chunk_size;
    int32_t              num_lora_pairs;
    uint64_t             trainable_params;
    uint64_t             working_ram_bytes;
    uint64_t             mmap_weight_bytes;
    uint64_t             total_rss_est_bytes;
} TriPiLoraModelInfo;

typedef struct {
    int32_t       layer_idx;
    TriPiLoraSlot slot;
    bool          is_gdn_layer;
    int32_t       in_dim;
    int32_t       out_dim;
    int32_t       rank;
    float         scale;
    char          peft_module[64];
} TriPiLoraPairMeta;

typedef struct {
    int32_t *tokens;        /* [n_tokens] token IDs */
    uint8_t *loss_mask;     /* [n_tokens - 1] 1 = supervise target tokens[t+1], 0 = ignore */
    int32_t  n_tokens;      /* >= 2, <= max_seq_len + 1 */
    int32_t  n_active_loss; /* sum(loss_mask) >= 1 */
} TriPiLoraSample;

typedef struct {
    TriPiLoraSample *samples;
    int32_t          n_samples;
    uint64_t         total_tokens;
    uint64_t         total_loss_tokens;
} TriPiLoraDataset;

typedef struct {
    double  max_abs_err;
    double  max_rel_err;
    double  max_rel_err_a;
    double  max_rel_err_b;
    int32_t pairs_checked;
    int32_t elems_checked;
    bool    passed;
} TriPiLoraModelGradCheckResult;

typedef struct {
    double   loss;        /* Mean token NLL */
    double   perplexity;  /* exp(loss) */
    uint64_t loss_tokens;
    int32_t  samples_eval;
} TriPiLoraEvalMetrics;

typedef struct {
    uint32_t steps_run;
    int32_t  epochs_run;
    double   init_train_loss;
    double   init_train_ppl;
    double   final_train_loss;
    double   final_train_ppl;
    bool     has_val;
    double   init_val_loss;
    double   init_val_ppl;
    double   final_val_loss;
    double   final_val_ppl;
    double   last_grad_norm;
    float    last_lr;
} TriPiLoraTrainRunSummary;

typedef struct TriPiLoraModelTrainer TriPiLoraModelTrainer;

/* Defaults & CLI parsing helpers */
void tripi_lora_model_config_default(TriPiLoraModelConfig *cfg);
int  tripi_lora_parse_target_modules(const char *csv, uint32_t *out_mask,
                                     char *err, size_t err_cap);
int  tripi_lora_parse_layer_range(const char *spec, int32_t *out_start, int32_t *out_end,
                                  char *err, size_t err_cap);

/* Lifecycle: opens GGUF mmap + tokenizer + verifies arch/RAM budget (fails closed on MoE/Gemma4/etc.) */
TriPiLoraModelTrainer *tripi_lora_model_create(const TriPiLoraModelConfig *cfg,
                                               char *err, size_t err_cap);
void tripi_lora_model_destroy(TriPiLoraModelTrainer *mt);

/* Introspection & per-pair accessors */
const TriPiLoraModelInfo *tripi_lora_model_info(const TriPiLoraModelTrainer *mt);
uint32_t                  tripi_lora_model_step_count(const TriPiLoraModelTrainer *mt);
int32_t                   tripi_lora_model_pair_count(const TriPiLoraModelTrainer *mt);
int                       tripi_lora_model_pair_meta(const TriPiLoraModelTrainer *mt,
                                                     int32_t pair_idx,
                                                     TriPiLoraPairMeta *out);
const float              *tripi_lora_model_pair_a(const TriPiLoraModelTrainer *mt, int32_t pair_idx);
const float              *tripi_lora_model_pair_b(const TriPiLoraModelTrainer *mt, int32_t pair_idx);
float                    *tripi_lora_model_pair_a_mut(TriPiLoraModelTrainer *mt, int32_t pair_idx);
float                    *tripi_lora_model_pair_b_mut(TriPiLoraModelTrainer *mt, int32_t pair_idx);
const float              *tripi_lora_model_pair_grad_a(const TriPiLoraModelTrainer *mt, int32_t pair_idx);
const float              *tripi_lora_model_pair_grad_b(const TriPiLoraModelTrainer *mt, int32_t pair_idx);

/* JSONL dataset loader supporting {"text"}, {"messages"}, and {"prompt","completion"} */
int  tripi_lora_dataset_load_jsonl(const TriPiLoraModelTrainer *mt,
                                   const char *jsonl_path,
                                   int32_t max_seq_len,
                                   bool assistant_only_loss,
                                   TriPiLoraDataset *out,
                                   char *err, size_t err_cap);
void tripi_lora_dataset_free(TriPiLoraDataset *ds);

/* Forward, backward, evaluation, AdamW step, and multi-step training loop */
void tripi_lora_model_zero_grad(TriPiLoraModelTrainer *mt);

int  tripi_lora_model_forward_backward_sample(TriPiLoraModelTrainer *mt,
                                              const int32_t *tokens,
                                              const uint8_t *loss_mask_opt,
                                              int32_t n_tokens,
                                              float grad_scale,
                                              double *out_nll_sum,
                                              uint64_t *out_loss_tokens,
                                              char *err, size_t err_cap);

int  tripi_lora_model_eval_sample(TriPiLoraModelTrainer *mt,
                                  const int32_t *tokens,
                                  const uint8_t *loss_mask_opt,
                                  int32_t n_tokens,
                                  double *out_nll_sum,
                                  uint64_t *out_loss_tokens,
                                  char *err, size_t err_cap);

int  tripi_lora_model_eval_dataset(TriPiLoraModelTrainer *mt,
                                   const TriPiLoraDataset *ds,
                                   TriPiLoraEvalMetrics *out,
                                   char *err, size_t err_cap);

int  tripi_lora_model_step(TriPiLoraModelTrainer *mt, TriPiLoraStepMetrics *out_metrics_opt);

int  tripi_lora_model_train(TriPiLoraModelTrainer *mt,
                            const TriPiLoraDataset *train_ds,
                            const TriPiLoraDataset *val_ds_opt,
                            int32_t epochs,
                            uint32_t max_steps,
                            TriPiLoraTrainRunSummary *out,
                            char *err, size_t err_cap);

/*
 * Central finite-difference gradient self-check on all trainable LoRA A & B tensors.
 * `max_elems_per_mat <= 0` verifies EVERY element of EVERY trainable A & B matrix.
 * Does not permanently mutate trainer parameters or gradients.
 */
int  tripi_lora_model_gradcheck(TriPiLoraModelTrainer *mt,
                                const int32_t *tokens,
                                const uint8_t *loss_mask_opt,
                                int32_t n_tokens,
                                double eps,
                                double tol_rel,
                                int32_t max_elems_per_mat,
                                TriPiLoraModelGradCheckResult *out,
                                char *err, size_t err_cap);

/* Multi-layer PEFT SafeTensors buffer export & atomic disk save (+ sibling adapter_config.json).
 * Automatically converts qwen35 GDN V-head weights from GGUF tiled -> HF PEFT grouped order
 * so tripi_lora_open() / tripi_v4_moe_set_lora() reloads with exact weight/scale parity. */
int  tripi_lora_model_export_safetensors(const TriPiLoraModelTrainer *mt,
                                         uint8_t **out_buf, size_t *out_len,
                                         char *err, size_t err_cap);

int  tripi_lora_model_save_atomic(const TriPiLoraModelTrainer *mt,
                                  const char *out_path,
                                  bool write_adapter_config,
                                  char *err, size_t err_cap);

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_LORA_TRAIN_H */
