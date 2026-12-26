/*
 * tripi_lora_train_tool.c - Standalone Offline Frozen-Backbone LoRA Trainer CLI (X6 / Phase 5D).
 *
 * Modes:
 *   1. Real GGUF + JSONL Full-Model Mode (`--model <gguf> --dataset <train.jsonl> ...`):
 *      Offline frozen-backbone LoRA fine-tuning for Dense GQA (Llama, Qwen2/3, ERNIE-4.5) and
 *      Hybrid GDN+GQA (Qwen3.5 / SmolSwarm-9B / EcoSlop-9B) with chunked BPTT, optional
 *      `--val-dataset`, `--gradcheck`, and atomic PEFT SafeTensors + adapter_config.json export.
 *   2. Self-Check / Synthetic Single-Projection Mode (`--self-check` or when `--model` is omitted):
 *      Retains existing X6 resource budgeting, synthetic teacher convergence, finite-difference
 *      gradcheck, and SafeTensors export self-test.
 */
#define _GNU_SOURCE

#include "tripi_lora_train.h"

#include <errno.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void print_usage(FILE *f) {
    fprintf(f,
        "Usage: tripi-lora-train [options]\n"
        "\n"
        "Full-Model Frozen-Backbone GGUF Mode:\n"
        "  --model PATH           Frozen base GGUF model (Dense GQA or Qwen3.5 Hybrid GDN)\n"
        "  --dataset PATH         Training JSONL ({\"text\"}, {\"messages\"}, or {\"prompt\",\"completion\"})\n"
        "  --val-dataset PATH     Optional validation JSONL for held-out NLL & perplexity\n"
        "  --target-modules CSV   LoRA target modules (default: q_proj,k_proj,v_proj,o_proj;\n"
        "                         also supports gate_proj,up_proj,down_proj,in_proj_qkv,in_proj_z,\n"
        "                         in_proj_a,in_proj_b,out_proj,all)\n"
        "  --layers RANGE|all     Layer range to adapt: 'all', 'L', or 'L0-L1' (default: all)\n"
        "  --rank R               LoRA rank r (default: 8 for --model, 4 for --self-check)\n"
        "  --alpha A              LoRA alpha (default: 16.0 for --model, 8.0 for --self-check)\n"
        "  --rslora               Use rsLoRA scaling alpha/sqrt(r)\n"
        "  --seq-len L            Max sequence length in [2, 512] (default: 256)\n"
        "  --gdn-chunk C          GDN BPTT state sub-checkpoint chunk size in [1, 64] (default: 32)\n"
        "  --grad-accum G         Gradient accumulation sequences per step (default: 1)\n"
        "  --epochs E             Training epochs (default: 1 when --steps not set)\n"
        "  --steps S              Max optimizer steps (0 = run full --epochs)\n"
        "  --threads T            TriPiExecutor worker threads (default: 4)\n"
        "  --lr RATE              Peak learning rate\n"
        "  --min-lr RATE          Floor learning rate\n"
        "  --warmup W             Linear warmup steps\n"
        "  --weight-decay WD      AdamW decoupled weight decay\n"
        "  --grad-clip NORM       Global L2 gradient clip norm (default: 1.0)\n"
        "  --schedule MODE        LR schedule: constant|linear|cosine (default: cosine)\n"
        "  --assistant-only       Supervise only assistant/completion tokens (default: on)\n"
        "  --no-assistant-only    Supervise all tokens in prompt/messages\n"
        "  --max-ram-mb MB        Hard RAM ceiling in MiB (default: 24576 for --model, 512 self-check)\n"
        "  --max-ram-bytes B      Hard RAM ceiling in exact bytes (overrides --max-ram-mb)\n"
        "  --seed U64             Deterministic RNG seed\n"
        "  --budget-only          Inspect model & validate RAM budget without training\n"
        "  --gradcheck            Run central finite-difference gradient check\n"
        "  --out PATH             Atomically write PEFT SafeTensors adapter to PATH\n"
        "  --write-config         Atomically write sibling adapter_config.json (default: on)\n"
        "  --no-write-config      Skip writing sibling adapter_config.json\n"
        "\n"
        "Synthetic Single-Projection Self-Check Mode (--self-check or no --model):\n"
        "  --self-check           Run synthetic frozen-backbone self-check + gradcheck\n"
        "  --in-dim K             Input dimension K (default: 16)\n"
        "  --out-dim N            Output dimension N (default: 16)\n"
        "  --layer L              Target layer index (default: 0)\n"
        "  --slot NAME            Target slot (default: q)\n"
        "  --loss mse|ce          Loss function: mse or cross-entropy (default: mse)\n"
        "  --batch B              Micro-batch size (default: 8)\n"
        "  --val-samples V        Held-out validation sample count (default: 16)\n"
        "  -h, --help             Show this help\n");
}

static bool parse_i32_strict(const char *s, int32_t *out) {
    if (!s || !s[0] || !out) return false;
    errno = 0;
    char *end = NULL;
    long v = strtol(s, &end, 10);
    if (errno != 0 || !end || *end != '\0' || v < INT32_MIN || v > INT32_MAX) return false;
    *out = (int32_t)v;
    return true;
}

static bool parse_u64_strict(const char *s, uint64_t *out) {
    if (!s || !s[0] || s[0] == '-' || !out) return false;
    errno = 0;
    char *end = NULL;
    unsigned long long v = strtoull(s, &end, 10);
    if (errno != 0 || !end || *end != '\0') return false;
    *out = (uint64_t)v;
    return true;
}

static bool parse_f32_strict(const char *s, float *out) {
    if (!s || !s[0] || !out) return false;
    errno = 0;
    char *end = NULL;
    float v = strtof(s, &end);
    if (errno != 0 || !end || *end != '\0' || !isfinite(v)) return false;
    *out = v;
    return true;
}

static uint64_t splitmix64(uint64_t *st) {
    uint64_t z = (*st += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static float rand_sym(uint64_t *st, float amp) {
    uint64_t r = splitmix64(st) >> 11;
    double u = ((double)r * (1.0 / 9007199254740992.0)) * 2.0 - 1.0;
    return (float)(u * (double)amp);
}

static void print_json_escaped(const char *s) {
    putchar('"');
    for (; s && *s; s++) {
        unsigned char c = (unsigned char)*s;
        if (c == '"' || c == '\\') { putchar('\\'); putchar((char)c); }
        else if (c == '\n') fputs("\\n", stdout);
        else if (c < 0x20u) printf("\\u%04x", (unsigned)c);
        else putchar((char)c);
    }
    putchar('"');
}

/* ============================================================================
 * Synthetic Single-Projection Self-Check Mode
 * ============================================================================ */

static void synth_forward_teacher(const float *w_frozen, const float *a_true, const float *b_true,
                                  const float *x, int32_t n_samples, int32_t K, int32_t N, int32_t r,
                                  float *out_y, int32_t *out_cls) {
    for (int32_t s = 0; s < n_samples; s++) {
        const float *xs = x + (size_t)s * (size_t)K;
        float *ys = out_y + (size_t)s * (size_t)N;
        int32_t best_c = 0;
        float best_v = -INFINITY;
        for (int32_t o = 0; o < N; o++) {
            double acc = 0.0;
            for (int32_t k = 0; k < K; k++) {
                acc += (double)w_frozen[(size_t)o * (size_t)K + (size_t)k] * (double)xs[k];
            }
            for (int32_t j = 0; j < r; j++) {
                double mid = 0.0;
                for (int32_t k = 0; k < K; k++) {
                    mid += (double)a_true[(size_t)j * (size_t)K + (size_t)k] * (double)xs[k];
                }
                acc += (double)b_true[(size_t)o * (size_t)r + (size_t)j] * mid;
            }
            ys[o] = (float)acc;
            if (ys[o] > best_v) { best_v = ys[o]; best_c = o; }
        }
        if (out_cls) out_cls[s] = best_c;
    }
}

static int eval_dataset_loss(TriPiLoraTrainer *tr, const float *x, const float *target_y,
                             const int32_t *target_cls, int32_t n_samples, double *out_loss) {
    const TriPiLoraTrainConfig *cfg = tripi_lora_train_config(tr);
    int32_t B = cfg->batch_size;
    float *y_buf = (float *)malloc((size_t)B * (size_t)cfg->out_dim * sizeof(float));
    if (!y_buf) return -1;

    double total_loss = 0.0;
    int32_t done = 0;
    while (done < n_samples) {
        int32_t cur = n_samples - done;
        if (cur > B) cur = B;
        if (tripi_lora_train_forward(tr, x + (size_t)done * (size_t)cfg->in_dim, cur, y_buf) != 0) {
            free(y_buf);
            return -1;
        }
        double bl = 0.0;
        int rc = (cfg->loss_kind == TRIPI_LORA_LOSS_MSE)
            ? tripi_lora_train_loss_mse(y_buf, target_y + (size_t)done * (size_t)cfg->out_dim,
                                        cur, cfg->out_dim, &bl, NULL)
            : tripi_lora_train_loss_cross_entropy(y_buf, target_cls + done,
                                                  cur, cfg->out_dim, &bl, NULL);
        if (rc != 0) {
            free(y_buf);
            return -1;
        }
        total_loss += bl * (double)cur;
        done += cur;
    }
    free(y_buf);
    *out_loss = total_loss / (double)n_samples;
    return 0;
}

static int run_synthetic_mode(const TriPiLoraTrainConfig *cfg_in,
                              int32_t val_samples,
                              bool budget_only,
                              bool do_gradcheck,
                              bool write_cfg,
                              const char *out_path) {
    TriPiLoraTrainConfig cfg = *cfg_in;
    char err[256] = {0};
    TriPiLoraTrainBudget bud;
    int brc = tripi_lora_train_budget(&cfg, &bud, err, sizeof(err));
    if (budget_only || brc != 0) {
        printf("{\n"
               "  \"mode\": \"%s\",\n"
               "  \"fits_budget\": %s,\n"
               "  \"param_bytes\": %llu,\n"
               "  \"grad_bytes\": %llu,\n"
               "  \"opt_m_bytes\": %llu,\n"
               "  \"opt_v_bytes\": %llu,\n"
               "  \"activation_bytes\": %llu,\n"
               "  \"frozen_backbone_bytes\": %llu,\n"
               "  \"adapter_export_bytes\": %llu,\n"
               "  \"total_ram_bytes\": %llu,\n"
               "  \"max_ram_bytes\": %llu",
               budget_only ? "budget_only" : "budget_rejected",
               bud.fits_budget ? "true" : "false",
               (unsigned long long)bud.param_bytes,
               (unsigned long long)bud.grad_bytes,
               (unsigned long long)bud.opt_m_bytes,
               (unsigned long long)bud.opt_v_bytes,
               (unsigned long long)bud.activation_bytes,
               (unsigned long long)bud.frozen_backbone_bytes,
               (unsigned long long)bud.adapter_export_bytes,
               (unsigned long long)bud.total_ram_bytes,
               (unsigned long long)bud.max_ram_bytes);
        if (brc != 0) {
            printf(",\n  \"error\": ");
            print_json_escaped(err);
        }
        printf("\n}\n");
        return (brc == 0) ? 0 : 2;
    }

    const int32_t K = cfg.in_dim;
    const int32_t N = cfg.out_dim;
    const int32_t r = cfg.rank;
    const int32_t n_train = (cfg.batch_size * 4 > 32) ? (cfg.batch_size * 4) : 32;

    float   *w_frozen  = (float *)malloc((size_t)N * (size_t)K * sizeof(float));
    float   *a_true    = (float *)malloc((size_t)r * (size_t)K * sizeof(float));
    float   *b_true    = (float *)malloc((size_t)N * (size_t)r * sizeof(float));
    float   *x_train   = (float *)malloc((size_t)n_train * (size_t)K * sizeof(float));
    float   *y_train   = (float *)malloc((size_t)n_train * (size_t)N * sizeof(float));
    int32_t *c_train   = (int32_t *)malloc((size_t)n_train * sizeof(int32_t));
    float   *x_val     = (float *)malloc((size_t)val_samples * (size_t)K * sizeof(float));
    float   *y_val     = (float *)malloc((size_t)val_samples * (size_t)N * sizeof(float));
    int32_t *c_val     = (int32_t *)malloc((size_t)val_samples * sizeof(int32_t));
    float   *y_batch   = (float *)malloc((size_t)cfg.batch_size * (size_t)N * sizeof(float));
    float   *dy_batch  = (float *)malloc((size_t)cfg.batch_size * (size_t)N * sizeof(float));
    TriPiLoraTrainer *tr = NULL;
    int exit_rc = 1;

    if (!w_frozen || !a_true || !b_true || !x_train || !y_train || !c_train ||
        !x_val || !y_val || !c_val || !y_batch || !dy_batch) {
        fprintf(stderr, "tripi-lora-train: OOM allocating synthetic dataset\n");
        goto cleanup;
    }

    uint64_t rng = cfg.seed ^ 0xA5A5A5A55A5A5A5AULL;
    float w_amp = (float)(0.5 / sqrt((double)K));
    for (size_t i = 0; i < (size_t)N * (size_t)K; i++) w_frozen[i] = rand_sym(&rng, w_amp);
    for (size_t i = 0; i < (size_t)r * (size_t)K; i++) a_true[i]   = rand_sym(&rng, w_amp);
    for (size_t i = 0; i < (size_t)N * (size_t)r; i++) b_true[i]   = rand_sym(&rng, 0.5f);
    for (size_t i = 0; i < (size_t)n_train * (size_t)K; i++)     x_train[i] = rand_sym(&rng, 1.0f);
    for (size_t i = 0; i < (size_t)val_samples * (size_t)K; i++) x_val[i]   = rand_sym(&rng, 1.0f);

    synth_forward_teacher(w_frozen, a_true, b_true, x_train, n_train, K, N, r, y_train, c_train);
    synth_forward_teacher(w_frozen, a_true, b_true, x_val, val_samples, K, N, r, y_val, c_val);

    tr = tripi_lora_train_create(&cfg, w_frozen, err, sizeof(err));
    if (!tr) {
        fprintf(stderr, "tripi-lora-train: %s\n", err);
        goto cleanup;
    }

    double init_train_loss = 0.0, init_val_loss = 0.0;
    if (eval_dataset_loss(tr, x_train, y_train, c_train, n_train, &init_train_loss) != 0 ||
        eval_dataset_loss(tr, x_val, y_val, c_val, val_samples, &init_val_loss) != 0) {
        fprintf(stderr, "tripi-lora-train: initial evaluation failed\n");
        goto cleanup;
    }

    TriPiLoraStepMetrics last_m;
    memset(&last_m, 0, sizeof(last_m));
    for (uint32_t s = 0; s < cfg.total_steps; s++) {
        int32_t off = (int32_t)((s * (uint32_t)cfg.batch_size) % (uint32_t)n_train);
        int32_t cur = cfg.batch_size;
        if (off + cur > n_train) off = n_train - cur;
        if (off < 0) { off = 0; cur = n_train; }

        double bl = 0.0;
        if (tripi_lora_train_forward(tr, x_train + (size_t)off * (size_t)K, cur, y_batch) != 0) {
            fprintf(stderr, "tripi-lora-train: forward failed at step %u\n", s);
            goto cleanup;
        }
        int lrc = (cfg.loss_kind == TRIPI_LORA_LOSS_MSE)
            ? tripi_lora_train_loss_mse(y_batch, y_train + (size_t)off * (size_t)N, cur, N, &bl, dy_batch)
            : tripi_lora_train_loss_cross_entropy(y_batch, c_train + off, cur, N, &bl, dy_batch);
        if (lrc != 0) {
            fprintf(stderr, "tripi-lora-train: loss failed at step %u\n", s);
            goto cleanup;
        }
        tripi_lora_train_zero_grad(tr);
        if (tripi_lora_train_backward(tr, dy_batch, cur, NULL) != 0 ||
            tripi_lora_train_step(tr, &last_m) != 0) {
            fprintf(stderr, "tripi-lora-train: backward/step failed at step %u\n", s);
            goto cleanup;
        }
    }

    TriPiLoraGradCheckResult gc;
    memset(&gc, 0, sizeof(gc));
    if (do_gradcheck) {
        int32_t gc_b = (cfg.batch_size < 4) ? cfg.batch_size : 4;
        if (tripi_lora_train_gradcheck(tr, x_val, y_val, c_val, gc_b, 1e-5, 1e-4, &gc, err, sizeof(err)) != 0 || !gc.passed) {
            fprintf(stderr, "tripi-lora-train: gradcheck failed (max_rel=%.3e): %s\n", gc.max_rel_err_all, err);
            goto cleanup;
        }
    }

    double final_train_loss = 0.0, final_val_loss = 0.0;
    if (eval_dataset_loss(tr, x_train, y_train, c_train, n_train, &final_train_loss) != 0 ||
        eval_dataset_loss(tr, x_val, y_val, c_val, val_samples, &final_val_loss) != 0) {
        fprintf(stderr, "tripi-lora-train: final evaluation failed\n");
        goto cleanup;
    }

    if (out_path) {
        if (tripi_lora_train_save_atomic(tr, out_path, write_cfg, err, sizeof(err)) != 0) {
            fprintf(stderr, "tripi-lora-train: export failed: %s\n", err);
            goto cleanup;
        }
    }

    printf("{\n"
           "  \"status\": \"ok\",\n"
           "  \"mode\": \"self_check\",\n"
           "  \"layer_idx\": %d,\n"
           "  \"slot\": \"%s\",\n"
           "  \"in_dim\": %d,\n"
           "  \"out_dim\": %d,\n"
           "  \"rank\": %d,\n"
           "  \"alpha\": %.6f,\n"
           "  \"steps\": %u,\n"
           "  \"total_ram_bytes\": %llu,\n"
           "  \"adapter_export_bytes\": %llu,\n"
           "  \"init_train_loss\": %.8f,\n"
           "  \"final_train_loss\": %.8f,\n"
           "  \"init_val_loss\": %.8f,\n"
           "  \"final_val_loss\": %.8f,\n"
           "  \"last_lr\": %.8f,\n"
           "  \"last_grad_norm\": %.8f,\n"
           "  \"gradcheck_ran\": %s,\n"
           "  \"gradcheck_max_rel_err\": %.3e,\n"
           "  \"out_path\": ",
           cfg.layer_idx,
           tripi_lora_train_slot_peft_name(cfg.slot),
           K, N, r, (double)cfg.alpha,
           tripi_lora_train_step_count(tr),
           (unsigned long long)bud.total_ram_bytes,
           (unsigned long long)bud.adapter_export_bytes,
           init_train_loss, final_train_loss,
           init_val_loss, final_val_loss,
           (double)last_m.lr_used, last_m.grad_norm,
           do_gradcheck ? "true" : "false",
           gc.max_rel_err_all);
    if (out_path) print_json_escaped(out_path);
    else fputs("null", stdout);
    printf("\n}\n");
    exit_rc = 0;

cleanup:
    tripi_lora_train_destroy(tr);
    free(w_frozen);
    free(a_true);
    free(b_true);
    free(x_train);
    free(y_train);
    free(c_train);
    free(x_val);
    free(y_val);
    free(c_val);
    free(y_batch);
    free(dy_batch);
    return exit_rc;
}

/* ============================================================================
 * Real Full-Model Frozen-Backbone GGUF Mode
 * ============================================================================ */

static int run_model_mode(const TriPiLoraModelConfig *mcfg,
                          const char *dataset_path,
                          const char *val_dataset_path,
                          int32_t epochs,
                          uint32_t max_steps,
                          bool budget_only,
                          bool do_gradcheck,
                          bool write_cfg,
                          const char *out_path) {
    char err[512] = {0};
    TriPiLoraModelTrainer *mt = tripi_lora_model_create(mcfg, err, sizeof(err));
    if (!mt) {
        fprintf(stderr, "tripi-lora-train: %s\n", err);
        return 2;
    }
    const TriPiLoraModelInfo *info = tripi_lora_model_info(mt);

    if (budget_only) {
        printf("{\n"
               "  \"status\": \"ok\",\n"
               "  \"mode\": \"budget_only\",\n"
               "  \"arch\": \"%s\",\n"
               "  \"family\": \"%s\",\n"
               "  \"nl\": %d,\n"
               "  \"n_gdn_layers\": %d,\n"
               "  \"n_attn_layers\": %d,\n"
               "  \"H\": %d,\n"
               "  \"vocab\": %d,\n"
               "  \"num_lora_pairs\": %d,\n"
               "  \"trainable_params\": %llu,\n"
               "  \"mmap_weight_bytes\": %llu,\n"
               "  \"working_ram_bytes\": %llu,\n"
               "  \"total_rss_est_bytes\": %llu\n"
               "}\n",
               info->arch,
               (info->family == TRIPI_LORA_MODEL_HYBRID_GDN) ? "hybrid_gdn" : "dense_gqa",
               info->nl, info->n_gdn_layers, info->n_attn_layers,
               info->H, info->vocab, info->num_lora_pairs,
               (unsigned long long)info->trainable_params,
               (unsigned long long)info->mmap_weight_bytes,
               (unsigned long long)info->working_ram_bytes,
               (unsigned long long)info->total_rss_est_bytes);
        tripi_lora_model_destroy(mt);
        return 0;
    }

    if (!dataset_path || !dataset_path[0]) {
        fprintf(stderr, "tripi-lora-train: --dataset <train.jsonl> is required with --model\n");
        tripi_lora_model_destroy(mt);
        return 2;
    }

    TriPiLoraDataset train_ds, val_ds;
    memset(&train_ds, 0, sizeof(train_ds));
    memset(&val_ds, 0, sizeof(val_ds));
    int exit_rc = 1;

    if (tripi_lora_dataset_load_jsonl(mt, dataset_path, mcfg->seq_len,
                                      mcfg->assistant_only_loss, &train_ds, err, sizeof(err)) != 0) {
        fprintf(stderr, "tripi-lora-train: %s\n", err);
        goto cleanup;
    }
    if (val_dataset_path && val_dataset_path[0]) {
        if (tripi_lora_dataset_load_jsonl(mt, val_dataset_path, mcfg->seq_len,
                                          mcfg->assistant_only_loss, &val_ds, err, sizeof(err)) != 0) {
            fprintf(stderr, "tripi-lora-train: %s\n", err);
            goto cleanup;
        }
    }

    TriPiLoraTrainRunSummary sum;
    memset(&sum, 0, sizeof(sum));
    if (tripi_lora_model_train(mt, &train_ds,
                               (val_ds.n_samples > 0) ? &val_ds : NULL,
                               epochs, max_steps, &sum, err, sizeof(err)) != 0) {
        fprintf(stderr, "tripi-lora-train: %s\n", err);
        goto cleanup;
    }

    TriPiLoraModelGradCheckResult gc;
    memset(&gc, 0, sizeof(gc));
    if (do_gradcheck) {
        const TriPiLoraSample *s0 = (val_ds.n_samples > 0) ? &val_ds.samples[0] : &train_ds.samples[0];
        if (tripi_lora_model_gradcheck(mt, s0->tokens, s0->loss_mask, s0->n_tokens,
                                       1e-6, 1e-3, 16, &gc, err, sizeof(err)) != 0 || !gc.passed) {
            fprintf(stderr, "tripi-lora-train: gradcheck failed (max_rel=%.3e): %s\n",
                    gc.max_rel_err, err);
            goto cleanup;
        }
    }

    if (out_path && out_path[0]) {
        if (tripi_lora_model_save_atomic(mt, out_path, write_cfg, err, sizeof(err)) != 0) {
            fprintf(stderr, "tripi-lora-train: %s\n", err);
            goto cleanup;
        }
    }

    printf("{\n"
           "  \"status\": \"ok\",\n"
           "  \"mode\": \"model_train\",\n"
           "  \"arch\": \"%s\",\n"
           "  \"family\": \"%s\",\n"
           "  \"nl\": %d,\n"
           "  \"n_gdn_layers\": %d,\n"
           "  \"n_attn_layers\": %d,\n"
           "  \"num_lora_pairs\": %d,\n"
           "  \"trainable_params\": %llu,\n"
           "  \"rank\": %d,\n"
           "  \"alpha\": %.6f,\n"
           "  \"seq_len\": %d,\n"
           "  \"gdn_chunk_size\": %d,\n"
           "  \"train_samples\": %d,\n"
           "  \"val_samples\": %d,\n"
           "  \"epochs_run\": %d,\n"
           "  \"steps_run\": %u,\n"
           "  \"init_train_loss\": %.8f,\n"
           "  \"init_train_ppl\": %.6f,\n"
           "  \"final_train_loss\": %.8f,\n"
           "  \"final_train_ppl\": %.6f,\n"
           "  \"has_val\": %s,\n"
           "  \"init_val_loss\": %.8f,\n"
           "  \"init_val_ppl\": %.6f,\n"
           "  \"final_val_loss\": %.8f,\n"
           "  \"final_val_ppl\": %.6f,\n"
           "  \"last_lr\": %.8f,\n"
           "  \"last_grad_norm\": %.8f,\n"
           "  \"working_ram_bytes\": %llu,\n"
           "  \"total_rss_est_bytes\": %llu,\n"
           "  \"gradcheck_ran\": %s,\n"
           "  \"gradcheck_max_rel_err\": %.3e,\n"
           "  \"out_path\": ",
           info->arch,
           (info->family == TRIPI_LORA_MODEL_HYBRID_GDN) ? "hybrid_gdn" : "dense_gqa",
           info->nl, info->n_gdn_layers, info->n_attn_layers,
           info->num_lora_pairs, (unsigned long long)info->trainable_params,
           mcfg->rank, (double)mcfg->alpha, mcfg->seq_len, info->gdn_chunk_size,
           train_ds.n_samples, val_ds.n_samples,
           sum.epochs_run, sum.steps_run,
           sum.init_train_loss, sum.init_train_ppl,
           sum.final_train_loss, sum.final_train_ppl,
           sum.has_val ? "true" : "false",
           sum.init_val_loss, sum.init_val_ppl,
           sum.final_val_loss, sum.final_val_ppl,
           (double)sum.last_lr, sum.last_grad_norm,
           (unsigned long long)info->working_ram_bytes,
           (unsigned long long)info->total_rss_est_bytes,
           do_gradcheck ? "true" : "false",
           gc.max_rel_err);
    if (out_path) print_json_escaped(out_path);
    else fputs("null", stdout);
    printf("\n}\n");
    exit_rc = 0;

cleanup:
    tripi_lora_dataset_free(&train_ds);
    tripi_lora_dataset_free(&val_ds);
    tripi_lora_model_destroy(mt);
    return exit_rc;
}

int main(int argc, char **argv) {
    TriPiLoraTrainConfig scfg;
    tripi_lora_train_config_default(&scfg);
    scfg.lr = 0.03f;
    scfg.min_lr = 0.001f;
    scfg.weight_decay = 0.001f;
    scfg.total_steps = 80;
    scfg.seed = 1337ULL;

    TriPiLoraModelConfig mcfg;
    tripi_lora_model_config_default(&mcfg);

    const char *model_path = NULL;
    const char *dataset_path = NULL;
    const char *val_dataset_path = NULL;
    const char *out_path = NULL;
    int32_t val_samples = 16;
    int32_t epochs = 0;
    uint32_t max_steps_model = 0;
    bool self_check = false;
    bool budget_only = false;
    bool do_gradcheck = false;
    bool write_cfg = true;

    bool set_rank = false, set_alpha = false, set_lr = false, set_min_lr = false;
    bool set_wd = false, set_warmup = false, set_max_ram = false, set_seed = false;
    int32_t cli_rank = 0;
    float cli_alpha = 0.0f, cli_lr = 0.0f, cli_min_lr = 0.0f, cli_wd = 0.0f;
    uint32_t cli_warmup = 0;
    uint64_t cli_max_ram = 0, cli_seed = 0;

    char err[256] = {0};

    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        if (strcmp(a, "-h") == 0 || strcmp(a, "--help") == 0) {
            print_usage(stdout);
            return 0;
        } else if (strcmp(a, "--self-check") == 0) {
            self_check = true;
            do_gradcheck = true;
        } else if (strcmp(a, "--rslora") == 0) {
            scfg.use_rslora = true;
            mcfg.use_rslora = true;
        } else if (strcmp(a, "--budget-only") == 0) {
            budget_only = true;
        } else if (strcmp(a, "--gradcheck") == 0) {
            do_gradcheck = true;
        } else if (strcmp(a, "--write-config") == 0) {
            write_cfg = true;
        } else if (strcmp(a, "--no-write-config") == 0) {
            write_cfg = false;
        } else if (strcmp(a, "--assistant-only") == 0) {
            mcfg.assistant_only_loss = true;
        } else if (strcmp(a, "--no-assistant-only") == 0) {
            mcfg.assistant_only_loss = false;
        } else if (i + 1 < argc) {
            const char *v = argv[++i];
            int32_t iv = 0;
            uint64_t uv = 0;
            float fv = 0.0f;
            if (strcmp(a, "--model") == 0) { model_path = v; mcfg.model_path = v; }
            else if (strcmp(a, "--dataset") == 0) { dataset_path = v; }
            else if (strcmp(a, "--val-dataset") == 0) { val_dataset_path = v; }
            else if (strcmp(a, "--target-modules") == 0) {
                if (tripi_lora_parse_target_modules(v, &mcfg.target_slot_mask, err, sizeof(err)) != 0) {
                    fprintf(stderr, "%s\n", err);
                    return 2;
                }
            } else if (strcmp(a, "--layers") == 0) {
                if (tripi_lora_parse_layer_range(v, &mcfg.layer_start, &mcfg.layer_end, err, sizeof(err)) != 0) {
                    fprintf(stderr, "%s\n", err);
                    return 2;
                }
            } else if (strcmp(a, "--in-dim") == 0 && parse_i32_strict(v, &iv)) scfg.in_dim = iv;
            else if (strcmp(a, "--out-dim") == 0 && parse_i32_strict(v, &iv)) scfg.out_dim = iv;
            else if (strcmp(a, "--rank") == 0 && parse_i32_strict(v, &iv)) { set_rank = true; cli_rank = iv; }
            else if (strcmp(a, "--alpha") == 0 && parse_f32_strict(v, &fv)) { set_alpha = true; cli_alpha = fv; }
            else if (strcmp(a, "--layer") == 0 && parse_i32_strict(v, &iv)) scfg.layer_idx = iv;
            else if (strcmp(a, "--slot") == 0 && tripi_lora_train_slot_from_name(v, &scfg.slot)) {}
            else if (strcmp(a, "--seq-len") == 0 && parse_i32_strict(v, &iv)) mcfg.seq_len = iv;
            else if (strcmp(a, "--gdn-chunk") == 0 && parse_i32_strict(v, &iv)) mcfg.gdn_chunk_size = iv;
            else if (strcmp(a, "--grad-accum") == 0 && parse_i32_strict(v, &iv)) mcfg.grad_accum_steps = iv;
            else if (strcmp(a, "--epochs") == 0 && parse_i32_strict(v, &iv) && iv > 0) epochs = iv;
            else if (strcmp(a, "--threads") == 0 && parse_i32_strict(v, &iv) && iv > 0) mcfg.n_threads = iv;
            else if (strcmp(a, "--loss") == 0) {
                if (strcmp(v, "mse") == 0) scfg.loss_kind = TRIPI_LORA_LOSS_MSE;
                else if (strcmp(v, "ce") == 0 || strcmp(v, "cross_entropy") == 0) scfg.loss_kind = TRIPI_LORA_LOSS_CROSS_ENTROPY;
                else { fprintf(stderr, "invalid --loss '%s'\n", v); return 2; }
            } else if (strcmp(a, "--schedule") == 0) {
                TriPiLoraLrSchedule ls = TRIPI_LORA_LR_COSINE;
                if (strcmp(v, "constant") == 0) ls = TRIPI_LORA_LR_CONSTANT;
                else if (strcmp(v, "linear") == 0) ls = TRIPI_LORA_LR_LINEAR;
                else if (strcmp(v, "cosine") == 0) ls = TRIPI_LORA_LR_COSINE;
                else { fprintf(stderr, "invalid --schedule '%s'\n", v); return 2; }
                scfg.lr_schedule = ls;
                mcfg.lr_schedule = ls;
            } else if (strcmp(a, "--steps") == 0 && parse_u64_strict(v, &uv) && uv <= UINT32_MAX) {
                scfg.total_steps = (uint32_t)uv;
                max_steps_model  = (uint32_t)uv;
            } else if (strcmp(a, "--batch") == 0 && parse_i32_strict(v, &iv)) scfg.batch_size = iv;
            else if (strcmp(a, "--val-samples") == 0 && parse_i32_strict(v, &iv) && iv > 0) val_samples = iv;
            else if (strcmp(a, "--lr") == 0 && parse_f32_strict(v, &fv)) { set_lr = true; cli_lr = fv; }
            else if (strcmp(a, "--min-lr") == 0 && parse_f32_strict(v, &fv)) { set_min_lr = true; cli_min_lr = fv; }
            else if (strcmp(a, "--warmup") == 0 && parse_u64_strict(v, &uv) && uv <= UINT32_MAX) { set_warmup = true; cli_warmup = (uint32_t)uv; }
            else if (strcmp(a, "--weight-decay") == 0 && parse_f32_strict(v, &fv)) { set_wd = true; cli_wd = fv; }
            else if (strcmp(a, "--grad-clip") == 0 && parse_f32_strict(v, &fv)) { scfg.grad_clip_norm = fv; mcfg.grad_clip_norm = fv; }
            else if (strcmp(a, "--max-ram-mb") == 0 && parse_u64_strict(v, &uv)) { set_max_ram = true; cli_max_ram = uv * 1024ULL * 1024ULL; }
            else if (strcmp(a, "--max-ram-bytes") == 0 && parse_u64_strict(v, &uv)) { set_max_ram = true; cli_max_ram = uv; }
            else if (strcmp(a, "--seed") == 0 && parse_u64_strict(v, &uv)) { set_seed = true; cli_seed = uv; }
            else if (strcmp(a, "--out") == 0) out_path = v;
            else {
                fprintf(stderr, "invalid option or value: %s %s\n", a, v);
                print_usage(stderr);
                return 2;
            }
        } else {
            fprintf(stderr, "unknown or incomplete option: %s\n", a);
            print_usage(stderr);
            return 2;
        }
    }

    if (model_path && !self_check) {
        if (set_rank)    mcfg.rank = cli_rank;
        if (set_alpha)   mcfg.alpha = cli_alpha;
        if (set_lr)      mcfg.lr = cli_lr;
        if (set_min_lr)  mcfg.min_lr = cli_min_lr;
        else if (set_lr && mcfg.min_lr > mcfg.lr) mcfg.min_lr = mcfg.lr * 0.1f;
        if (set_wd)      mcfg.weight_decay = cli_wd;
        if (set_warmup)  mcfg.warmup_steps = cli_warmup;
        if (set_max_ram) mcfg.max_ram_bytes = cli_max_ram;
        if (set_seed)    mcfg.seed = cli_seed;
        return run_model_mode(&mcfg, dataset_path, val_dataset_path,
                              epochs, max_steps_model, budget_only,
                              do_gradcheck, write_cfg, out_path);
    }

    if (set_rank)    scfg.rank = cli_rank;
    if (set_alpha)   scfg.alpha = cli_alpha;
    if (set_lr)      scfg.lr = cli_lr;
    if (set_min_lr)  scfg.min_lr = cli_min_lr;
    if (set_wd)      scfg.weight_decay = cli_wd;
    if (set_warmup)  scfg.warmup_steps = cli_warmup;
    if (set_max_ram) scfg.max_ram_bytes = cli_max_ram;
    if (set_seed)    scfg.seed = cli_seed;
    return run_synthetic_mode(&scfg, val_samples, budget_only, do_gradcheck, write_cfg, out_path);
}
