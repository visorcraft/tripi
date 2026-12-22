/*
 * tripi_lora_train.h - Offline Frozen-Backbone LoRA Trainer, Resource Budgeter,
 *                      Exact Analytic Backward, Deterministic AdamW & SafeTensors Export (X6).
 *
 * Pure GNU C11, C++17 header compatible, zero abort()/exit() in library code.
 * Trains a low-rank adapter y = W_frozen*x + (alpha / denom) * B*(A*x) on a frozen
 * backbone projection, supports finite-difference gradient self-checks, and exports
 * standard PEFT SafeTensors buffers readable directly by tripi_lora_open_buffer().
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

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_LORA_TRAIN_H */
