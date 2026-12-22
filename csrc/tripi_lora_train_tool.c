/*
 * tripi_lora_train_tool.c - Standalone Offline Frozen-Backbone LoRA Trainer CLI (X6).
 *
 * Wraps tripi_lora_train_budget(), offline AdamW training loop, held-out validation
 * loss reporting, finite-difference gradient self-check, and atomic SafeTensors export.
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
        "  --in-dim K             Input dimension K (default: 16)\n"
        "  --out-dim N            Output dimension N (default: 16)\n"
        "  --rank R               LoRA rank r (default: 4)\n"
        "  --alpha A              LoRA alpha (default: 8.0)\n"
        "  --rslora               Use rsLoRA scaling alpha/sqrt(r)\n"
        "  --layer L              Target layer index (default: 0)\n"
        "  --slot NAME            Target slot (default: q; e.g. q,k,v,o,ffn_gate,ffn_up,ffn_down)\n"
        "  --loss mse|ce          Loss function: mse or cross-entropy (default: mse)\n"
        "  --schedule MODE        LR schedule: constant|linear|cosine (default: cosine)\n"
        "  --steps S              Optimizer steps (default: 80)\n"
        "  --batch B              Micro-batch size (default: 8)\n"
        "  --val-samples V        Held-out validation sample count (default: 16)\n"
        "  --lr RATE              Peak learning rate (default: 0.03)\n"
        "  --min-lr RATE          Floor learning rate (default: 0.001)\n"
        "  --warmup W             Linear warmup steps (default: 5)\n"
        "  --weight-decay WD      AdamW decoupled weight decay (default: 0.001)\n"
        "  --grad-clip NORM       Global L2 gradient clip norm (default: 1.0)\n"
        "  --max-ram-mb MB        Hard RAM ceiling in MiB (default: 512)\n"
        "  --max-ram-bytes B      Hard RAM ceiling in exact bytes (overrides --max-ram-mb)\n"
        "  --seed U64             Deterministic RNG seed (default: 1337)\n"
        "  --budget-only          Estimate & validate resource budget only (no allocation/training)\n"
        "  --gradcheck            Run central finite-difference gradient self-check\n"
        "  --out PATH             Atomically write trained SafeTensors adapter to PATH\n"
        "  --write-config         Also atomically write sibling adapter_config.json\n"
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

int main(int argc, char **argv) {
    TriPiLoraTrainConfig cfg;
    tripi_lora_train_config_default(&cfg);
    cfg.lr = 0.03f;
    cfg.min_lr = 0.001f;
    cfg.weight_decay = 0.001f;
    cfg.total_steps = 80;
    cfg.seed = 1337ULL;

    int32_t val_samples = 16;
    bool budget_only = false;
    bool do_gradcheck = false;
    bool write_cfg = false;
    const char *out_path = NULL;

    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        if (strcmp(a, "-h") == 0 || strcmp(a, "--help") == 0) {
            print_usage(stdout);
            return 0;
        } else if (strcmp(a, "--rslora") == 0) {
            cfg.use_rslora = true;
        } else if (strcmp(a, "--budget-only") == 0) {
            budget_only = true;
        } else if (strcmp(a, "--gradcheck") == 0) {
            do_gradcheck = true;
        } else if (strcmp(a, "--write-config") == 0) {
            write_cfg = true;
        } else if (i + 1 < argc) {
            const char *v = argv[++i];
            int32_t iv = 0;
            uint64_t uv = 0;
            float fv = 0.0f;
            if (strcmp(a, "--in-dim") == 0 && parse_i32_strict(v, &iv)) cfg.in_dim = iv;
            else if (strcmp(a, "--out-dim") == 0 && parse_i32_strict(v, &iv)) cfg.out_dim = iv;
            else if (strcmp(a, "--rank") == 0 && parse_i32_strict(v, &iv)) cfg.rank = iv;
            else if (strcmp(a, "--alpha") == 0 && parse_f32_strict(v, &fv)) cfg.alpha = fv;
            else if (strcmp(a, "--layer") == 0 && parse_i32_strict(v, &iv)) cfg.layer_idx = iv;
            else if (strcmp(a, "--slot") == 0 && tripi_lora_train_slot_from_name(v, &cfg.slot)) {}
            else if (strcmp(a, "--loss") == 0) {
                if (strcmp(v, "mse") == 0) cfg.loss_kind = TRIPI_LORA_LOSS_MSE;
                else if (strcmp(v, "ce") == 0 || strcmp(v, "cross_entropy") == 0) cfg.loss_kind = TRIPI_LORA_LOSS_CROSS_ENTROPY;
                else { fprintf(stderr, "invalid --loss '%s'\n", v); return 2; }
            } else if (strcmp(a, "--schedule") == 0) {
                if (strcmp(v, "constant") == 0) cfg.lr_schedule = TRIPI_LORA_LR_CONSTANT;
                else if (strcmp(v, "linear") == 0) cfg.lr_schedule = TRIPI_LORA_LR_LINEAR;
                else if (strcmp(v, "cosine") == 0) cfg.lr_schedule = TRIPI_LORA_LR_COSINE;
                else { fprintf(stderr, "invalid --schedule '%s'\n", v); return 2; }
            } else if (strcmp(a, "--steps") == 0 && parse_u64_strict(v, &uv) && uv <= UINT32_MAX) cfg.total_steps = (uint32_t)uv;
            else if (strcmp(a, "--batch") == 0 && parse_i32_strict(v, &iv)) cfg.batch_size = iv;
            else if (strcmp(a, "--val-samples") == 0 && parse_i32_strict(v, &iv) && iv > 0) val_samples = iv;
            else if (strcmp(a, "--lr") == 0 && parse_f32_strict(v, &fv)) cfg.lr = fv;
            else if (strcmp(a, "--min-lr") == 0 && parse_f32_strict(v, &fv)) cfg.min_lr = fv;
            else if (strcmp(a, "--warmup") == 0 && parse_u64_strict(v, &uv) && uv <= UINT32_MAX) cfg.warmup_steps = (uint32_t)uv;
            else if (strcmp(a, "--weight-decay") == 0 && parse_f32_strict(v, &fv)) cfg.weight_decay = fv;
            else if (strcmp(a, "--grad-clip") == 0 && parse_f32_strict(v, &fv)) cfg.grad_clip_norm = fv;
            else if (strcmp(a, "--max-ram-mb") == 0 && parse_u64_strict(v, &uv)) cfg.max_ram_bytes = uv * 1024ULL * 1024ULL;
            else if (strcmp(a, "--max-ram-bytes") == 0 && parse_u64_strict(v, &uv)) cfg.max_ram_bytes = uv;
            else if (strcmp(a, "--seed") == 0 && parse_u64_strict(v, &uv)) cfg.seed = uv;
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
