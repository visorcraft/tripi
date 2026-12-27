/*
 * test_perf_spec_train_unit.c - Host ASan+UBSan+LSan AND TSan unit suite for Wave 8 Track 4:
 *   - X6 Offline frozen-backbone LoRA trainer (`csrc/tripi_lora_train.{h,c}`)
 *   - X6 Speculation economics comparator, confidence tree pruning, and bounded
 *        post-commit tenant-scoped recall utility predictor (`csrc/tripi_spec_study.{h,c}`)
 *   - T2 Paired ABBA/BAAB single-stream bottleneck probe dry-run (`scripts/run_t2_bottleneck_probe.sh`)
 *
 * Build & run (ASan + UBSan + LSan):
 *   gcc -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter -fno-omit-frame-pointer \
 *       -fsanitize=address,undefined -Icsrc \
 *       tests/host/test_perf_spec_train_unit.c csrc/tripi_lora_train.c csrc/tripi_spec_study.c \
 *       csrc/tripi_spec_prefill.c csrc/tripi_lora.c csrc/tripi_safetensors.c \
 *       csrc/tripi_gguf.c csrc/tripi_hash.c csrc/tripi_json.c -lm -pthread -o /tmp/test_t2_x6_asan
 *
 * Build & run (TSan):
 *   gcc -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter -fno-omit-frame-pointer \
 *       -fsanitize=thread -Icsrc ... -lm -pthread -o /tmp/test_t2_x6_tsan
 */
#define _GNU_SOURCE

#include "tripi_lora.h"
#include "tripi_lora_train.h"
#include "tripi_spec_prefill.h"
#include "tripi_spec_study.h"

#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#define CHECK(cond) do {                                                                 \
    if (!(cond)) {                                                                       \
        fprintf(stderr, "FAIL %s:%d: condition failed: %s\n", __FILE__, __LINE__, #cond); \
        exit(1);                                                                         \
    }                                                                                    \
} while (0)

static uint64_t t_rng_next(uint64_t *st) {
    uint64_t z = (*st += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static float t_rand_sym(uint64_t *st, float amp) {
    uint64_t r = t_rng_next(st) >> 11;
    double u = ((double)r * (1.0 / 9007199254740992.0)) * 2.0 - 1.0;
    return (float)(u * (double)amp);
}

/* ============================================================================
 * 1. X6 LoRA Budget Refusal on Tight RAM & Overflow Protection
 * ============================================================================ */

static void test_lora_budget_enforcement(void) {
    TriPiLoraTrainConfig cfg;
    tripi_lora_train_config_default(&cfg);
    cfg.in_dim = 512;
    cfg.out_dim = 512;
    cfg.rank = 16;
    cfg.batch_size = 8;

    TriPiLoraTrainBudget bud;
    char err[256] = {0};
    CHECK(tripi_lora_train_budget(&cfg, &bud, err, sizeof(err)) == 0);
    CHECK(bud.fits_budget);
    CHECK(bud.param_bytes == (uint64_t)(16 * 512 + 512 * 16) * sizeof(float));
    CHECK(bud.grad_bytes == bud.param_bytes);
    CHECK(bud.opt_m_bytes == bud.param_bytes);
    CHECK(bud.opt_v_bytes == bud.param_bytes);
    CHECK(bud.frozen_backbone_bytes == (uint64_t)(512 * 512) * sizeof(float));
    CHECK(bud.activation_bytes > 0);
    CHECK(bud.adapter_export_bytes > bud.param_bytes);
    CHECK(bud.total_ram_bytes > bud.frozen_backbone_bytes + 4ULL * bud.param_bytes);

    /* Enforce tight RAM ceiling strictly below total_ram_bytes */
    cfg.max_ram_bytes = bud.total_ram_bytes - 1ULL;
    TriPiLoraTrainBudget tight_bud;
    memset(err, 0, sizeof(err));
    CHECK(tripi_lora_train_budget(&cfg, &tight_bud, err, sizeof(err)) == -1);
    CHECK(!tight_bud.fits_budget);
    CHECK(tight_bud.total_ram_bytes == bud.total_ram_bytes);
    CHECK(strstr(err, "RAM budget exceeded") != NULL);

    /* tripi_lora_train_create MUST refuse allocation before touching heap */
    memset(err, 0, sizeof(err));
    TriPiLoraTrainer *tr = tripi_lora_train_create(&cfg, NULL, err, sizeof(err));
    CHECK(tr == NULL);
    CHECK(strstr(err, "RAM budget exceeded") != NULL);

    /* Invalid rank / negative dims rejected cleanly */
    tripi_lora_train_config_default(&cfg);
    cfg.rank = 0;
    CHECK(tripi_lora_train_budget(&cfg, &tight_bud, err, sizeof(err)) == -1);
    cfg.rank = 4;
    cfg.in_dim = -8;
    CHECK(tripi_lora_train_budget(&cfg, &tight_bud, err, sizeof(err)) == -1);

    printf("[PASS] test_lora_budget_enforcement (req=%llu B, export=%llu B)\n",
           (unsigned long long)bud.total_ram_bytes,
           (unsigned long long)bud.adapter_export_bytes);
}

/* ============================================================================
 * 2. X6 LoRA Finite-Difference Numerical Gradient Parity (MSE + CE + rsLoRA)
 * ============================================================================ */

static void test_lora_finite_diff_gradcheck(void) {
    uint64_t rng = 0x123456789ABCDEF0ULL;
    const int32_t K = 12, N = 8, r = 4, B = 4;
    float w_frozen[8 * 12];
    float x[4 * 12];
    float target_y[4 * 8];
    int32_t target_cls[4] = { 1, 5, 0, 7 };

    for (int i = 0; i < N * K; i++) w_frozen[i] = t_rand_sym(&rng, 0.4f);
    for (int i = 0; i < B * K; i++) x[i] = t_rand_sym(&rng, 1.0f);
    for (int i = 0; i < B * N; i++) target_y[i] = t_rand_sym(&rng, 1.2f);

    /* 2a. MSE + standard scaling (alpha / r) */
    TriPiLoraTrainConfig cfg;
    tripi_lora_train_config_default(&cfg);
    cfg.in_dim = K;
    cfg.out_dim = N;
    cfg.rank = r;
    cfg.alpha = 8.0f;
    cfg.use_rslora = false;
    cfg.batch_size = B;
    cfg.loss_kind = TRIPI_LORA_LOSS_MSE;
    cfg.seed = 42ULL;

    char err[256] = {0};
    TriPiLoraTrainer *tr = tripi_lora_train_create(&cfg, w_frozen, err, sizeof(err));
    CHECK(tr != NULL);

    /* Populate non-zero B so dA, dB, and dx are ALL simultaneously non-trivial */
    float *bm = tripi_lora_train_weight_b_mut(tr);
    for (int i = 0; i < N * r; i++) bm[i] = t_rand_sym(&rng, 0.35f);

    TriPiLoraGradCheckResult gc_mse;
    CHECK(tripi_lora_train_gradcheck(tr, x, target_y, NULL, B, 1e-5, 1e-4, &gc_mse, err, sizeof(err)) == 0);
    CHECK(gc_mse.passed);
    CHECK(gc_mse.max_rel_err_a < 1e-4);
    CHECK(gc_mse.max_rel_err_b < 1e-4);
    CHECK(gc_mse.max_rel_err_x < 1e-4);
    tripi_lora_train_destroy(tr);

    /* 2b. Cross-Entropy + rsLoRA scaling (alpha / sqrt(r)) */
    cfg.loss_kind = TRIPI_LORA_LOSS_CROSS_ENTROPY;
    cfg.use_rslora = true;
    cfg.alpha = 6.0f;
    tr = tripi_lora_train_create(&cfg, w_frozen, err, sizeof(err));
    CHECK(tr != NULL);
    bm = tripi_lora_train_weight_b_mut(tr);
    for (int i = 0; i < N * r; i++) bm[i] = t_rand_sym(&rng, 0.35f);

    TriPiLoraGradCheckResult gc_ce;
    CHECK(tripi_lora_train_gradcheck(tr, x, NULL, target_cls, B, 1e-5, 1e-4, &gc_ce, err, sizeof(err)) == 0);
    CHECK(gc_ce.passed);
    CHECK(gc_ce.max_rel_err_a < 1e-4);
    CHECK(gc_ce.max_rel_err_b < 1e-4);
    CHECK(gc_ce.max_rel_err_x < 1e-4);
    tripi_lora_train_destroy(tr);

    printf("[PASS] test_lora_finite_diff_gradcheck (mse_rel=%.2e ce_rel=%.2e)\n",
           gc_mse.max_rel_err_all, gc_ce.max_rel_err_all);
}

/* ============================================================================
 * 3. X6 LoRA Convergence + Frozen Invariance + SafeTensors Reload Round-Trip
 * ============================================================================ */

static void compute_frozen_matmul(const float *w, const float *x, int32_t B, int32_t K, int32_t N, float *y) {
    for (int32_t b = 0; b < B; b++) {
        for (int32_t o = 0; o < N; o++) {
            double acc = 0.0;
            for (int32_t k = 0; k < K; k++) {
                acc += (double)w[(size_t)o * (size_t)K + (size_t)k] * (double)x[(size_t)b * (size_t)K + (size_t)k];
            }
            y[(size_t)b * (size_t)N + (size_t)o] = (float)acc;
        }
    }
}

static void test_lora_training_and_safetensors_reload(void) {
    const int32_t K = 16, N = 16, r = 4;
    const int32_t n_train = 32, n_val = 16;
    uint64_t rng = 0xCAFEBABE12345678ULL;

    float w_frozen[16 * 16];
    float w_frozen_copy[16 * 16];
    float a_true[4 * 16];
    float b_true[16 * 4];
    float x_train[32 * 16];
    float y_train[32 * 16];
    float x_val[16 * 16];
    float y_val[16 * 16];

    for (int i = 0; i < N * K; i++) w_frozen[i] = t_rand_sym(&rng, 0.35f);
    memcpy(w_frozen_copy, w_frozen, sizeof(w_frozen));
    for (int i = 0; i < r * K; i++) a_true[i] = t_rand_sym(&rng, 0.5f);
    for (int i = 0; i < N * r; i++) b_true[i] = t_rand_sym(&rng, 0.6f);
    for (int i = 0; i < n_train * K; i++) x_train[i] = t_rand_sym(&rng, 1.0f);
    for (int i = 0; i < n_val * K; i++)   x_val[i]   = t_rand_sym(&rng, 1.0f);

    /* Teacher targets: y = W_frozen*x + B_true*(A_true*x) */
    for (int s = 0; s < n_train; s++) {
        for (int o = 0; o < N; o++) {
            double acc = 0.0;
            for (int k = 0; k < K; k++) acc += (double)w_frozen[o * K + k] * (double)x_train[s * K + k];
            for (int j = 0; j < r; j++) {
                double mid = 0.0;
                for (int k = 0; k < K; k++) mid += (double)a_true[j * K + k] * (double)x_train[s * K + k];
                acc += (double)b_true[o * r + j] * mid;
            }
            y_train[s * N + o] = (float)acc;
        }
    }
    for (int s = 0; s < n_val; s++) {
        for (int o = 0; o < N; o++) {
            double acc = 0.0;
            for (int k = 0; k < K; k++) acc += (double)w_frozen[o * K + k] * (double)x_val[s * K + k];
            for (int j = 0; j < r; j++) {
                double mid = 0.0;
                for (int k = 0; k < K; k++) mid += (double)a_true[j * K + k] * (double)x_val[s * K + k];
                acc += (double)b_true[o * r + j] * mid;
            }
            y_val[s * N + o] = (float)acc;
        }
    }

    TriPiLoraTrainConfig cfg;
    tripi_lora_train_config_default(&cfg);
    cfg.layer_idx = 2;
    cfg.slot = TRIPI_LORA_Q;
    cfg.in_dim = K;
    cfg.out_dim = N;
    cfg.rank = r;
    cfg.alpha = 8.0f;
    cfg.use_rslora = false;
    cfg.batch_size = n_train;
    cfg.loss_kind = TRIPI_LORA_LOSS_MSE;
    cfg.lr_schedule = TRIPI_LORA_LR_COSINE;
    cfg.lr = 0.05f;
    cfg.min_lr = 0.002f;
    cfg.warmup_steps = 4;
    cfg.total_steps = 120;
    cfg.weight_decay = 1e-4f;
    cfg.grad_clip_norm = 2.0f;
    cfg.seed = 9001ULL;

    /* Check LR schedule shape (warmup then cosine decay) */
    CHECK(tripi_lora_train_lr_at_step(&cfg, 0) < tripi_lora_train_lr_at_step(&cfg, 3));
    CHECK(tripi_lora_train_lr_at_step(&cfg, 4) > tripi_lora_train_lr_at_step(&cfg, 60));
    CHECK(fabsf(tripi_lora_train_lr_at_step(&cfg, 120) - cfg.min_lr) < 1e-6f);

    char err[256] = {0};
    TriPiLoraTrainer *tr = tripi_lora_train_create(&cfg, w_frozen, err, sizeof(err));
    CHECK(tr != NULL);

    float pred_tr[32 * 16];
    float dy_tr[32 * 16];
    float pred_val[16 * 16];

    double prev_tr_loss = INFINITY, prev_val_loss = INFINITY;
    double init_tr_loss = 0.0, init_val_loss = 0.0;
    double final_tr_loss = 0.0, final_val_loss = 0.0;

    for (uint32_t step = 0; step <= cfg.total_steps; step++) {
        double tr_loss = 0.0, val_loss = 0.0;
        CHECK(tripi_lora_train_forward(tr, x_val, n_val, pred_val) == 0);
        CHECK(tripi_lora_train_loss_mse(pred_val, y_val, n_val, N, &val_loss, NULL) == 0);

        CHECK(tripi_lora_train_forward(tr, x_train, n_train, pred_tr) == 0);
        CHECK(tripi_lora_train_loss_mse(pred_tr, y_train, n_train, N, &tr_loss, dy_tr) == 0);

        if (step == 0) {
            init_tr_loss = tr_loss;
            init_val_loss = val_loss;
        }
        /* Check strict monotonic decrease across 30-step checkpoints */
        if (step % 30 == 0) {
            CHECK(tr_loss < prev_tr_loss);
            CHECK(val_loss < prev_val_loss);
            prev_tr_loss = tr_loss;
            prev_val_loss = val_loss;
        }
        final_tr_loss = tr_loss;
        final_val_loss = val_loss;

        if (step < cfg.total_steps) {
            tripi_lora_train_zero_grad(tr);
            CHECK(tripi_lora_train_backward(tr, dy_tr, n_train, NULL) == 0);
            TriPiLoraStepMetrics sm;
            CHECK(tripi_lora_train_step(tr, &sm) == 0);
            CHECK(sm.step == step + 1u);
            CHECK(isfinite(sm.grad_norm));
        }
    }

    /* Verify frozen backbone untouched and >20x loss drop on both train & held-out val */
    CHECK(memcmp(w_frozen, w_frozen_copy, sizeof(w_frozen)) == 0);
    CHECK(final_tr_loss < init_tr_loss * 0.05);
    CHECK(final_val_loss < init_val_loss * 0.05);

    /* Export SafeTensors buffer and reload DIRECTLY via tripi_lora_open_buffer()! */
    uint8_t *st_buf = NULL;
    size_t st_len = 0;
    CHECK(tripi_lora_train_export_safetensors(tr, &st_buf, &st_len, err, sizeof(err)) == 0);
    CHECK(st_buf != NULL && st_len > 64u);

    /* Verify SafeTensors JSON header carries alpha/rank/lora_a/lora_b metadata */
    uint64_t hdr_len = 0;
    for (int i = 0; i < 8; i++) hdr_len |= ((uint64_t)st_buf[i]) << (8 * i);
    CHECK(hdr_len > 0 && hdr_len + 8u < st_len);
    char *hdr_str = (char *)malloc((size_t)hdr_len + 1u);
    CHECK(hdr_str != NULL);
    memcpy(hdr_str, st_buf + 8u, (size_t)hdr_len);
    hdr_str[hdr_len] = '\0';
    CHECK(strstr(hdr_str, "\"__metadata__\"") != NULL);
    CHECK(strstr(hdr_str, "\"alpha\"") != NULL);
    CHECK(strstr(hdr_str, "\"rank\"") != NULL);
    CHECK(strstr(hdr_str, "\"lora_a\"") != NULL);
    CHECK(strstr(hdr_str, "\"lora_b\"") != NULL);
    free(hdr_str);

    TriPiLoraAdapter *reloaded = tripi_lora_open_buffer(
        st_buf, st_len, cfg.alpha, cfg.use_rslora ? 1 : 0, 1.0f,
        4 /* expected_nl > layer_idx=2 */, K /* expected_H */, 0 /* expected_FF */,
        err, sizeof(err));
    CHECK(reloaded != NULL);
    CHECK(tripi_lora_num_pairs(reloaded) == 1);

    const TriPiLoraSpec *spec = tripi_lora_spec(reloaded);
    CHECK(spec != NULL && spec->nl == 4);
    const TriPiLoraMatrix *lm = &spec->layers[cfg.layer_idx].slot[cfg.slot];
    CHECK(lm->rank == r && lm->in_dim == K && lm->out_dim == N);

    /* Compute inference output via frozen W + tripi_lora_apply_f32() and assert exact parity! */
    float y_infer[16 * 16];
    float y_trainer[16 * 16];
    float mid_scratch[16];
    compute_frozen_matmul(w_frozen, x_val, n_val, K, N, y_infer);
    tripi_lora_apply_f32(lm, x_val, n_val, y_infer, N, 0, mid_scratch);
    CHECK(tripi_lora_train_forward(tr, x_val, n_val, y_trainer) == 0);

    double max_diff = 0.0;
    for (int i = 0; i < n_val * N; i++) {
        double d = fabs((double)y_infer[i] - (double)y_trainer[i]);
        if (d > max_diff) max_diff = d;
    }
    CHECK(max_diff < 1e-5);

    /* Also verify atomic disk save + directory reload with sibling adapter_config.json */
    char tmp_dir[] = "/tmp/tripi_lora_train_ut_XXXXXX";
    CHECK(mkdtemp(tmp_dir) != NULL);
    char st_path[256], cfg_path[256];
    snprintf(st_path, sizeof(st_path), "%s/adapter_model.safetensors", tmp_dir);
    snprintf(cfg_path, sizeof(cfg_path), "%s/adapter_config.json", tmp_dir);
    CHECK(tripi_lora_train_save_atomic(tr, st_path, true, err, sizeof(err)) == 0);

    TriPiLoraAdapter *disk_ad = tripi_lora_open(tmp_dir, 1.0f, 4, K, 0, err, sizeof(err));
    CHECK(disk_ad != NULL);
    float y_disk[16 * 16];
    compute_frozen_matmul(w_frozen, x_val, n_val, K, N, y_disk);
    tripi_lora_apply_f32(&tripi_lora_spec(disk_ad)->layers[cfg.layer_idx].slot[cfg.slot],
                         x_val, n_val, y_disk, N, 0, mid_scratch);
    double max_disk_diff = 0.0;
    for (int i = 0; i < n_val * N; i++) {
        double d = fabs((double)y_disk[i] - (double)y_trainer[i]);
        if (d > max_disk_diff) max_disk_diff = d;
    }
    CHECK(max_disk_diff < 1e-5);

    tripi_lora_close(disk_ad);
    unlink(st_path);
    unlink(cfg_path);
    rmdir(tmp_dir);

    tripi_lora_close(reloaded);
    free(st_buf);
    tripi_lora_train_destroy(tr);

    printf("[PASS] test_lora_training_and_safetensors_reload "
           "(train %.4f->%.5f, val %.4f->%.5f, reload_diff=%.2e)\n",
           init_tr_loss, final_tr_loss, init_val_loss, final_val_loss, max_diff);
}

/* ============================================================================
 * 4. X6 Speculation Economics Comparator Across All 7 Methods + T1 Priming
 * ============================================================================ */

static void test_spec_study_7_methods(void) {
    /* Build a real T1 TriPiSpecPrefillProfile to test integration */
    TriPiSpecPrefillProfile prof;
    tripi_spec_prefill_profile_reset(&prof);
    tripi_spec_prefill_mark_request_start(&prof, 0.0);
    CHECK(tripi_spec_prefill_phase_push(&prof, TRIPI_SPF_PHASE_KV_ONLY_PREFIX, 0.0) == 0);
    CHECK(tripi_spec_prefill_phase_pop(&prof, TRIPI_SPF_PHASE_KV_ONLY_PREFIX, 600.0) == 0);
    CHECK(tripi_spec_prefill_phase_push(&prof, TRIPI_SPF_PHASE_FULL_DEPTH_TAIL, 600.0) == 0);
    CHECK(tripi_spec_prefill_phase_pop(&prof, TRIPI_SPF_PHASE_FULL_DEPTH_TAIL, 780.0) == 0);
    CHECK(tripi_spec_prefill_phase_push(&prof, TRIPI_SPF_PHASE_AUX_CAPTURE, 780.0) == 0);
    CHECK(tripi_spec_prefill_phase_pop(&prof, TRIPI_SPF_PHASE_AUX_CAPTURE, 860.0) == 0);
    CHECK(tripi_spec_prefill_phase_push(&prof, TRIPI_SPF_PHASE_DRAFTER_PRIMING, 860.0) == 0);
    CHECK(tripi_spec_prefill_phase_pop(&prof, TRIPI_SPF_PHASE_DRAFTER_PRIMING, 1260.0) == 0);
    tripi_spec_prefill_mark_token_emitted(&prof, 1, 1260.0);
    prof.uncached_prompt_tokens = 512;
    prof.actual_aux_rows = 128;

    TriPiSpecPrefillCost dspark_cost;
    tripi_spec_prefill_cost_from_profile(&prof, 780.0, &dspark_cost);
    CHECK(fabs(dspark_cost.prefill_base_ms - 780.0) < 1e-6);
    CHECK(fabs(dspark_cost.priming_overhead_ms - 480.0) < 1e-6);

    /* Matched 512-prompt, 128-output comparison across all 7 methods */
    TriPiSpecStudy study;
    tripi_spec_study_init(&study, 512, 128);

    const TriPiSpecPrefillCost zero_prime = { 780.0, 0.0, 0.0, 0.0, 512, 0, false };
    const TriPiSpecPrefillCost mtp_prime  = { 780.0, 20.0, 0.0, 20.0, 512, 0, false };
    const TriPiSpecPrefillCost df2_prime  = { 780.0, 140.0, 40.0, 100.0, 512, 128, false };
    const TriPiSpecPrefillCost e3_prime   = { 780.0, 110.0, 30.0, 80.0, 512, 128, false };

    CHECK(tripi_spec_study_set_prefill_cost(&study, TRIPI_SPEC_METHOD_PLAIN, &zero_prime) == 0);
    CHECK(tripi_spec_study_set_prefill_cost(&study, TRIPI_SPEC_METHOD_PLD, &zero_prime) == 0);
    CHECK(tripi_spec_study_set_prefill_cost(&study, TRIPI_SPEC_METHOD_PLD_LITERAL_HINTS, &zero_prime) == 0);
    CHECK(tripi_spec_study_set_prefill_cost(&study, TRIPI_SPEC_METHOD_MTP, &mtp_prime) == 0);
    CHECK(tripi_spec_study_set_prefill_cost(&study, TRIPI_SPEC_METHOD_DSPARK, &dspark_cost) == 0);
    CHECK(tripi_spec_study_set_prefill_cost(&study, TRIPI_SPEC_METHOD_DFLASH2, &df2_prime) == 0);
    CHECK(tripi_spec_study_set_prefill_cost(&study, TRIPI_SPEC_METHOD_EAGLE3, &e3_prime) == 0);

    /* PLAIN: 128 passes x 36.0 ms/tok -> 4608 ms decode, 5388 ms E2E */
    for (int i = 0; i < 128; i++) {
        TriPiSpecPassObs obs = { 0, 0, 1, 0.0, 36.0, 0.0, 36.0 };
        CHECK(tripi_spec_study_record_pass(&study, TRIPI_SPEC_METHOD_PLAIN, &obs) == 0);
    }
    /* PLD: 64 passes, 2 tok/pass (draft 4, accept 1), 60 ms/pass -> 30 ms/tok, 3840 ms decode */
    for (int i = 0; i < 64; i++) {
        TriPiSpecPassObs obs = { 4, 1, 2, 0.5, 59.0, 0.5, 60.0 };
        CHECK(tripi_spec_study_record_pass(&study, TRIPI_SPEC_METHOD_PLD, &obs) == 0);
    }
    /* PLD_LITERAL_HINTS: 32 passes, 4 tok/pass (draft 4, accept 3), 62 ms/pass -> 15.5 ms/tok, 1984 ms decode */
    for (int i = 0; i < 32; i++) {
        TriPiSpecPassObs obs = { 4, 3, 4, 0.8, 60.5, 0.7, 62.0 };
        CHECK(tripi_spec_study_record_pass(&study, TRIPI_SPEC_METHOD_PLD_LITERAL_HINTS, &obs) == 0);
        CHECK(tripi_spec_study_record_literal_hint(&study, TRIPI_SPEC_METHOD_PLD_LITERAL_HINTS, (i % 4) != 0) == 0);
    }
    /* MTP: 40 passes, 3.2 tok/pass (draft 4, accept 2.2 avg), 72 ms/pass -> 22.5 ms/tok */
    for (int i = 0; i < 40; i++) {
        int acc = (i % 5 == 0) ? 3 : 2;
        TriPiSpecPassObs obs = { 4, acc, acc + 1, 8.0, 63.0, 1.0, 72.0 };
        CHECK(tripi_spec_study_record_pass(&study, TRIPI_SPEC_METHOD_MTP, &obs) == 0);
    }
    /* DSPARK: 32 passes, 4 tok/pass (draft 5, accept 3), 94 ms/pass -> 23.5 ms/tok (+480 ms priming) */
    for (int i = 0; i < 32; i++) {
        TriPiSpecPassObs obs = { 5, 3, 4, 14.0, 78.0, 2.0, 94.0 };
        CHECK(tripi_spec_study_record_pass(&study, TRIPI_SPEC_METHOD_DSPARK, &obs) == 0);
    }
    /* DFLASH2: 32 passes, 4 tok/pass (draft 7, accept 3), 80 ms/pass -> 20.0 ms/tok (+140 ms priming) */
    for (int i = 0; i < 32; i++) {
        TriPiSpecPassObs obs = { 7, 3, 4, 9.0, 69.0, 2.0, 80.0 };
        CHECK(tripi_spec_study_record_pass(&study, TRIPI_SPEC_METHOD_DFLASH2, &obs) == 0);
    }
    /* EAGLE3: 32 passes, 4 tok/pass (draft 4, accept 3), 68 ms/pass -> 17.0 ms/tok (+110 ms priming) */
    for (int i = 0; i < 32; i++) {
        TriPiSpecPassObs obs = { 4, 3, 4, 6.0, 60.5, 1.5, 68.0 };
        CHECK(tripi_spec_study_record_pass(&study, TRIPI_SPEC_METHOD_EAGLE3, &obs) == 0);
    }

    TriPiSpecComparison cmp;
    CHECK(tripi_spec_study_compare(&study, &cmp) == 0);
    CHECK(cmp.has_plain_baseline);
    for (int m = 0; m < (int)TRIPI_SPEC_METHOD_COUNT; m++) {
        CHECK(cmp.reports[m].observed);
        CHECK(cmp.reports[m].committed_ms_per_tok > 0.0);
        CHECK(cmp.reports[m].p95_pass_ms > 0.0);
    }
    CHECK(cmp.best_decode_method == TRIPI_SPEC_METHOD_PLD_LITERAL_HINTS);
    CHECK(cmp.best_e2e_method == TRIPI_SPEC_METHOD_PLD_LITERAL_HINTS);
    CHECK(cmp.pld_hints_vs_pld_speedup > 1.5);
    CHECK(cmp.reports[TRIPI_SPEC_METHOD_PLD_LITERAL_HINTS].literal_hint_hit_rate == 0.75);
    CHECK(cmp.reports[TRIPI_SPEC_METHOD_EAGLE3].beats_plain_e2e);
    CHECK(cmp.reports[TRIPI_SPEC_METHOD_EAGLE3].rejected_work_ratio == 0.25);
    CHECK(cmp.reports[TRIPI_SPEC_METHOD_DSPARK].breakeven_tokens > 38.0 &&
          cmp.reports[TRIPI_SPEC_METHOD_DSPARK].breakeven_tokens < 41.0);

    char json[4096];
    size_t jn = tripi_spec_study_format_json(&cmp, json, sizeof(json));
    CHECK(jn > 0 && strstr(json, "\"eagle3\"") != NULL && strstr(json, "\"pld_literal_hints\"") != NULL);

    /* Short-output regime (8 tokens): high-priming DSPARK loses E2E to PLAIN even though decode is faster */
    TriPiSpecStudy short_study;
    tripi_spec_study_init(&short_study, 512, 8);
    CHECK(tripi_spec_study_set_prefill_cost(&short_study, TRIPI_SPEC_METHOD_PLAIN, &zero_prime) == 0);
    CHECK(tripi_spec_study_set_prefill_cost(&short_study, TRIPI_SPEC_METHOD_DSPARK, &dspark_cost) == 0);
    for (int i = 0; i < 8; i++) {
        TriPiSpecPassObs obs = { 0, 0, 1, 0.0, 36.0, 0.0, 36.0 };
        CHECK(tripi_spec_study_record_pass(&short_study, TRIPI_SPEC_METHOD_PLAIN, &obs) == 0);
    }
    for (int i = 0; i < 2; i++) {
        TriPiSpecPassObs obs = { 5, 3, 4, 14.0, 78.0, 2.0, 94.0 };
        CHECK(tripi_spec_study_record_pass(&short_study, TRIPI_SPEC_METHOD_DSPARK, &obs) == 0);
    }
    TriPiSpecComparison short_cmp;
    CHECK(tripi_spec_study_compare(&short_study, &short_cmp) == 0);
    CHECK(short_cmp.best_decode_method == TRIPI_SPEC_METHOD_DSPARK);
    CHECK(short_cmp.best_e2e_method == TRIPI_SPEC_METHOD_PLAIN);
    CHECK(!short_cmp.reports[TRIPI_SPEC_METHOD_DSPARK].beats_plain_e2e);

    printf("[PASS] test_spec_study_7_methods (7 methods verified, pld_hints_uplift=%.2fx, dspark_be=%.1f tok)\n",
           cmp.pld_hints_vs_pld_speedup, cmp.reports[TRIPI_SPEC_METHOD_DSPARK].breakeven_tokens);
}

/* ============================================================================
 * 5. X6 Confidence-Based Adaptive Tree Pruning & Verify Geometry Selection
 * ============================================================================ */

static void test_spec_tree_pruning(void) {
    /* 12-node speculative draft tree:
     *   0 (root, 0.95)
     *   ├── 1 (0.90) -> 3 (0.85) -> 6 (0.80) -> 9 (0.15 low!) -> 11 (0.95 descendant of pruned!)
     *   │             \-> 7 (0.20 low!)
     *   └── 2 (0.30) -> 4 (0.40 -> cum=0.114 < 0.20) -> 8 (0.90)
     *                 \-> 5 (0.10 low!) -> 10 (0.99)
     */
    TriPiSpecTreeNode nodes[12] = {
        { 100, -1, 0, 0.95f, 0.0f, false },
        { 101,  0, 0, 0.90f, 0.0f, false },
        { 102,  0, 0, 0.30f, 0.0f, false },
        { 103,  1, 0, 0.85f, 0.0f, false },
        { 104,  2, 0, 0.40f, 0.0f, false },
        { 105,  2, 0, 0.10f, 0.0f, false },
        { 106,  3, 0, 0.80f, 0.0f, false },
        { 107,  3, 0, 0.20f, 0.0f, false },
        { 108,  4, 0, 0.90f, 0.0f, false },
        { 109,  6, 0, 0.15f, 0.0f, false },
        { 110,  5, 0, 0.99f, 0.0f, false },
        { 111,  9, 0, 0.95f, 0.0f, false },
    };

    TriPiSpecTreePruneCfg cfg;
    tripi_spec_tree_prune_cfg_default(&cfg);
    cfg.min_token_conf = 0.25f;
    cfg.min_cum_conf = 0.20f;
    cfg.max_verify_nodes = 8;

    TriPiSpecTreePruneStats st;
    CHECK(tripi_spec_prune_tree_by_conf(nodes, 12, &cfg, &st) == 0);
    /* Surviving nodes should be {0, 1, 2, 3, 6} -> 5 nodes; low-conf branches & their children pruned! */
    CHECK(st.kept_nodes == 5);
    CHECK(st.pruned_nodes == 7);
    CHECK(nodes[0].keep && nodes[1].keep && nodes[2].keep && nodes[3].keep && nodes[6].keep);
    CHECK(!nodes[4].keep && !nodes[5].keep && !nodes[7].keep &&
          !nodes[8].keep && !nodes[9].keep && !nodes[10].keep && !nodes[11].keep);
    /* Pruned tree dramatically cuts expected rejected draft work */
    CHECK(st.expected_rejected_after < st.expected_rejected_before);
    CHECK(st.rejection_reduction_frac > 0.70);

    /* Enforce tight max_verify_nodes = 4 while preserving parent closure */
    cfg.max_verify_nodes = 4;
    CHECK(tripi_spec_prune_tree_by_conf(nodes, 12, &cfg, &st) == 0);
    CHECK(st.kept_nodes == 4);
    /* Top-4 parent-closed nodes are {0, 1, 3, 6} (cum_conf 0.95, 0.855, 0.727, 0.581 > node 2's 0.285) */
    CHECK(nodes[0].keep && nodes[1].keep && nodes[3].keep && nodes[6].keep && !nodes[2].keep);

    const int32_t geoms[4] = { 1, 4, 8, 12 };
    CHECK(tripi_spec_recommend_verify_geom(st.kept_nodes, geoms, 4) == 4);
    CHECK(tripi_spec_recommend_verify_geom(5, geoms, 4) == 8);

    /* Reject invalid non-topological parent_idx >= i */
    TriPiSpecTreeNode bad[2] = {
        { 1, 1, 0, 0.9f, 0.0f, false },
        { 2, 0, 0, 0.9f, 0.0f, false },
    };
    TriPiSpecTreePruneStats bad_st;
    CHECK(tripi_spec_prune_tree_by_conf(bad, 2, &cfg, &bad_st) == -1);

    /* When all nodes fall below floor and always_keep_root=true, highest-conf root survives */
    TriPiSpecTreeNode low_nodes[3] = {
        { 10, -1, 0, 0.05f, 0.0f, false },
        { 11, -1, 0, 0.12f, 0.0f, false },
        { 12,  1, 0, 0.10f, 0.0f, false },
    };
    TriPiSpecTreePruneStats low_st;
    CHECK(tripi_spec_prune_tree_by_conf(low_nodes, 3, &cfg, &low_st) == 0);
    CHECK(low_st.kept_nodes == 1 && !low_nodes[0].keep && low_nodes[1].keep && !low_nodes[2].keep);

    printf("[PASS] test_spec_tree_pruning (kept=%d/12, rej_reduction=%.1f%%)\n",
           st.kept_nodes, st.rejection_reduction_frac * 100.0);
}

/* ============================================================================
 * 6. X6 Post-Commit Recall Utility Predictor: Learning, Isolation, Erasure & TSan
 * ============================================================================ */

static void test_recall_utility_isolation_and_erasure(void) {
    /* 6a. Tight RAM budget refusal */
    TriPiRecallUtilityConfig cfg;
    tripi_recall_utility_config_default(&cfg);
    cfg.max_tenants = 16;
    cfg.max_memory_bytes = 64; /* far too small */
    char err[256] = {0};
    CHECK(tripi_recall_utility_create(&cfg, err, sizeof(err)) == NULL);
    CHECK(strstr(err, "memory budget exceeded") != NULL);

    /* 6b. Create bounded model */
    tripi_recall_utility_config_default(&cfg);
    cfg.max_tenants = 4;
    cfg.lr = 0.6f;
    cfg.l2_reg = 1e-4f;
    TriPiRecallUtilityModel *m = tripi_recall_utility_create(&cfg, err, sizeof(err));
    CHECK(m != NULL);

    /* High retrieval score + low visible overlap vs low score + high overlap */
    const TriPiRecallUtilityFeatures f_pos = {{ 1.0f, 0.8f, 1.0f, 0.0f, 0.3f, 0.2f, 0.5f, 0.2f }};
    const TriPiRecallUtilityFeatures f_neg = {{ 0.1f, 0.05f, 0.0f, 0.95f, 0.2f, 0.9f, 0.0f, 0.1f }};

    /* 6c. Strictly forbid updates during SPEC_DRAFT or RECURRENT_ROLLBACK */
    CHECK(tripi_recall_utility_update(m, "tenant_a", TRIPI_RECALL_PHASE_SPEC_DRAFT, &f_pos, 1.0f) == -1);
    CHECK(tripi_recall_utility_update(m, "tenant_a", TRIPI_RECALL_PHASE_RECURRENT_ROLLBACK, &f_pos, 1.0f) == -1);

    TriPiRecallUtilityStats st;
    CHECK(tripi_recall_utility_stats(m, &st) == 0);
    CHECK(st.rejected_non_commit_updates == 2u);
    CHECK(st.total_post_commit_updates == 0u);
    CHECK(st.active_tenants == 0u);

    /* 6d. Train tenant_a strictly POST_COMMIT */
    for (int i = 0; i < 40; i++) {
        CHECK(tripi_recall_utility_update(m, "tenant_a", TRIPI_RECALL_PHASE_POST_COMMIT, &f_pos, 1.0f) == 0);
        CHECK(tripi_recall_utility_update(m, "tenant_a", TRIPI_RECALL_PHASE_POST_COMMIT, &f_neg, 0.0f) == 0);
    }

    TriPiRecallUtilityPrediction pa_pos, pa_neg, pb_pos, pb_neg;
    CHECK(tripi_recall_utility_predict(m, "tenant_a", &f_pos, &pa_pos) == 0);
    CHECK(tripi_recall_utility_predict(m, "tenant_a", &f_neg, &pa_neg) == 0);
    CHECK(pa_pos.used_learned_weights && pa_pos.recommend_recall && pa_pos.probability > 0.90f);
    CHECK(pa_neg.used_learned_weights && !pa_neg.recommend_recall && pa_neg.probability < 0.10f);

    /* 6e. Strict 2-tenant isolation: tenant_b sees neutral prior (zero leakage!) */
    CHECK(tripi_recall_utility_predict(m, "tenant_b", &f_pos, &pb_pos) == 0);
    CHECK(tripi_recall_utility_predict(m, "tenant_b", &f_neg, &pb_neg) == 0);
    CHECK(!pb_pos.used_learned_weights && fabsf(pb_pos.probability - 0.5f) < 1e-6f);
    CHECK(!pb_neg.used_learned_weights && fabsf(pb_neg.probability - 0.5f) < 1e-6f);

    /* Train tenant_b with opposite targets and confirm tenant_a is bit-for-bit untouched */
    for (int i = 0; i < 40; i++) {
        CHECK(tripi_recall_utility_update(m, "tenant_b", TRIPI_RECALL_PHASE_POST_COMMIT, &f_pos, 0.0f) == 0);
        CHECK(tripi_recall_utility_update(m, "tenant_b", TRIPI_RECALL_PHASE_POST_COMMIT, &f_neg, 1.0f) == 0);
    }
    TriPiRecallUtilityPrediction pa_pos_after, pb_pos_after, pb_neg_after;
    CHECK(tripi_recall_utility_predict(m, "tenant_a", &f_pos, &pa_pos_after) == 0);
    CHECK(pa_pos_after.probability == pa_pos.probability);
    CHECK(pa_pos_after.logit == pa_pos.logit);
    CHECK(tripi_recall_utility_predict(m, "tenant_b", &f_pos, &pb_pos_after) == 0);
    CHECK(tripi_recall_utility_predict(m, "tenant_b", &f_neg, &pb_neg_after) == 0);
    CHECK(!pb_pos_after.recommend_recall && pb_pos_after.probability < 0.10f);
    CHECK(pb_neg_after.recommend_recall && pb_neg_after.probability > 0.90f);

    /* 6f. Complete instant tenant erasure */
    CHECK(tripi_recall_utility_erase_tenant(m, "tenant_a") == 1);
    CHECK(tripi_recall_utility_erase_tenant(m, "tenant_a") == 0);
    TriPiRecallUtilityPrediction pa_erased;
    CHECK(tripi_recall_utility_predict(m, "tenant_a", &f_pos, &pa_erased) == 0);
    CHECK(!pa_erased.used_learned_weights && pa_erased.tenant_updates == 0u);
    CHECK(fabsf(pa_erased.probability - 0.5f) < 1e-6f);

    /* tenant_b remains completely intact after tenant_a erasure */
    TriPiRecallUtilityPrediction pb_still_intact;
    CHECK(tripi_recall_utility_predict(m, "tenant_b", &f_neg, &pb_still_intact) == 0);
    CHECK(pb_still_intact.used_learned_weights && pb_still_intact.probability > 0.90f);

    /* 6g. Bounded LRU eviction when exceeding max_tenants = 4 */
    CHECK(tripi_recall_utility_update(m, "tenant_c", TRIPI_RECALL_PHASE_POST_COMMIT, &f_pos, 1.0f) == 0);
    CHECK(tripi_recall_utility_update(m, "tenant_d", TRIPI_RECALL_PHASE_POST_COMMIT, &f_pos, 1.0f) == 0);
    CHECK(tripi_recall_utility_update(m, "tenant_e", TRIPI_RECALL_PHASE_POST_COMMIT, &f_pos, 1.0f) == 0);
    CHECK(tripi_recall_utility_update(m, "tenant_f", TRIPI_RECALL_PHASE_POST_COMMIT, &f_pos, 1.0f) == 0);
    CHECK(tripi_recall_utility_stats(m, &st) == 0);
    CHECK(st.active_tenants == 4u);
    CHECK(st.lru_evictions == 1u);

    tripi_recall_utility_destroy(m);
    printf("[PASS] test_recall_utility_isolation_and_erasure "
           "(pa_pos=%.3f pb_pos=%.3f erased_prob=%.3f)\n",
           (double)pa_pos.probability, (double)pb_pos_after.probability, (double)pa_erased.probability);
}

typedef struct {
    TriPiRecallUtilityModel *model;
    int                      tid_idx;
    _Atomic int              ok_commits;
    _Atomic int              rej_rollbacks;
} UtilityWorkerCtx;

static void *utility_tsan_worker(void *arg) {
    UtilityWorkerCtx *ctx = (UtilityWorkerCtx *)arg;
    char tid_own[32], tid_ephemeral[32];
    snprintf(tid_own, sizeof(tid_own), "tsan_tenant_%d", ctx->tid_idx);
    snprintf(tid_ephemeral, sizeof(tid_ephemeral), "tsan_ephem_%d", ctx->tid_idx);

    const TriPiRecallUtilityFeatures f_pos = {{ 0.9f, 0.7f, 1.0f, 0.1f, 0.2f, 0.2f, 0.5f, 0.1f }};
    const TriPiRecallUtilityFeatures f_neg = {{ 0.1f, 0.1f, 0.0f, 0.9f, 0.2f, 0.8f, 0.0f, 0.2f }};

    for (int i = 0; i < 80; i++) {
        /* Reject non-commit phase safely under concurrency */
        if (tripi_recall_utility_update(ctx->model, tid_own, TRIPI_RECALL_PHASE_RECURRENT_ROLLBACK, &f_pos, 1.0f) == -1) {
            atomic_fetch_add(&ctx->rej_rollbacks, 1);
        }
        CHECK(tripi_recall_utility_update(ctx->model, tid_own, TRIPI_RECALL_PHASE_POST_COMMIT,
                                          (i & 1) ? &f_pos : &f_neg, (i & 1) ? 1.0f : 0.0f) == 0);
        atomic_fetch_add(&ctx->ok_commits, 1);

        TriPiRecallUtilityPrediction pred;
        CHECK(tripi_recall_utility_predict(ctx->model, tid_own, &f_pos, &pred) == 0);

        if ((i % 10) == 0) {
            CHECK(tripi_recall_utility_update(ctx->model, tid_ephemeral, TRIPI_RECALL_PHASE_POST_COMMIT, &f_pos, 1.0f) == 0);
            CHECK(tripi_recall_utility_erase_tenant(ctx->model, tid_ephemeral) >= 0);
        }
    }
    return NULL;
}

static void test_recall_utility_tsan_concurrency(void) {
    TriPiRecallUtilityConfig cfg;
    tripi_recall_utility_config_default(&cfg);
    cfg.max_tenants = 32;
    char err[256] = {0};
    TriPiRecallUtilityModel *m = tripi_recall_utility_create(&cfg, err, sizeof(err));
    CHECK(m != NULL);

    enum { N_THREADS = 4 };
    pthread_t th[N_THREADS];
    UtilityWorkerCtx ctx[N_THREADS];
    for (int i = 0; i < N_THREADS; i++) {
        ctx[i].model = m;
        ctx[i].tid_idx = i;
        atomic_init(&ctx[i].ok_commits, 0);
        atomic_init(&ctx[i].rej_rollbacks, 0);
        CHECK(pthread_create(&th[i], NULL, utility_tsan_worker, &ctx[i]) == 0);
    }
    int total_ok = 0, total_rej = 0;
    for (int i = 0; i < N_THREADS; i++) {
        CHECK(pthread_join(th[i], NULL) == 0);
        total_ok += atomic_load(&ctx[i].ok_commits);
        total_rej += atomic_load(&ctx[i].rej_rollbacks);
    }
    CHECK(total_ok == N_THREADS * 80);
    CHECK(total_rej == N_THREADS * 80);

    TriPiRecallUtilityStats st;
    CHECK(tripi_recall_utility_stats(m, &st) == 0);
    CHECK(st.rejected_non_commit_updates == (uint64_t)total_rej);
    CHECK(st.total_post_commit_updates >= (uint64_t)total_ok);

    tripi_recall_utility_destroy(m);
    printf("[PASS] test_recall_utility_tsan_concurrency (threads=%d commits=%d rejected_rollbacks=%d)\n",
           N_THREADS, total_ok, total_rej);
}

/* ============================================================================
 * 7. T2 Paired ABBA/BAAB Bottleneck Probe Dry-Run Verification
 * ============================================================================ */

static void test_t2_bottleneck_probe_dry_run(void) {
    struct stat st_before;
    bool existed_before = (stat("bench/t2_bottleneck_probe.json", &st_before) == 0);

    FILE *fp = popen("bash scripts/run_t2_bottleneck_probe.sh --dry-run", "r");
    CHECK(fp != NULL);
    size_t cap = 65536u, len = 0u;
    char *buf = (char *)malloc(cap);
    CHECK(buf != NULL);
    for (;;) {
        if (len + 4096u > cap) {
            cap *= 2u;
            buf = (char *)realloc(buf, cap);
            CHECK(buf != NULL);
        }
        size_t n = fread(buf + len, 1u, cap - len - 1u, fp);
        len += n;
        if (n == 0u) break;
    }
    buf[len] = '\0';
    int rc = pclose(fp);
    CHECK(rc == 0);

    CHECK(strstr(buf, "\"mode\": \"dry_run\"") != NULL);
    CHECK(strstr(buf, "\"measured\": false") != NULL);
    CHECK(strstr(buf, "\"status\": \"PENDING_BOARD_RUN\"") != NULL);
    CHECK(strstr(buf, "\"model_class\": \"dense\"") != NULL);
    CHECK(strstr(buf, "\"model_class\": \"resident_moe\"") != NULL);
    CHECK(strstr(buf, "\"model_class\": \"accelerated\"") != NULL);
    CHECK(strstr(buf, "\"self_check_attribution_math\": true") != NULL);
    CHECK(strstr(buf, "\"pass\": true") != NULL);
    free(buf);

    /* Ensure dry-run NEVER writes bench/t2_bottleneck_probe.json */
    if (!existed_before) {
        struct stat st_after;
        CHECK(stat("bench/t2_bottleneck_probe.json", &st_after) != 0);
    }

    printf("[PASS] test_t2_bottleneck_probe_dry_run\n");
}

/* ============================================================================
 * 8. Phase 5D Helpers: On-The-Fly Synthetic GGUF v3 Writer (F32/F16/BF16/Q8_0)
 * ============================================================================ */

static uint16_t t_f32_to_fp16(float f) {
    uint32_t u = 0;
    memcpy(&u, &f, 4);
    uint32_t sign = (u >> 16) & 0x8000u;
    int32_t exp = (int32_t)((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = u & 0x007FFFFFu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (mant >> 13));
}

static uint16_t t_f32_to_bf16(float f) {
    uint32_t u = 0;
    memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

typedef struct {
    uint8_t *data;
    size_t   len;
    size_t   cap;
} TestBuf;

static void tbuf_append(TestBuf *b, const void *src, size_t n) {
    if (n == 0) return;
    if (b->len + n > b->cap) {
        size_t nc = b->cap ? b->cap * 2u : 4096u;
        while (nc < b->len + n) nc *= 2u;
        b->data = (uint8_t *)realloc(b->data, nc);
        CHECK(b->data != NULL);
        b->cap = nc;
    }
    memcpy(b->data + b->len, src, n);
    b->len += n;
}

static void tbuf_u32(TestBuf *b, uint32_t v) { tbuf_append(b, &v, 4); }
static void tbuf_u64(TestBuf *b, uint64_t v) { tbuf_append(b, &v, 8); }
static void tbuf_f32(TestBuf *b, float v)    { tbuf_append(b, &v, 4); }
static void tbuf_str(TestBuf *b, const char *s) {
    uint64_t n = (uint64_t)strlen(s);
    tbuf_u64(b, n);
    tbuf_append(b, s, (size_t)n);
}
static void tbuf_pad32(TestBuf *b) {
    static const uint8_t zeros[32] = {0};
    size_t rem = b->len & 31u;
    if (rem) tbuf_append(b, zeros, 32u - rem);
}

typedef struct {
    char     name[96];
    uint32_t ndims;
    uint64_t dims[2];
    int32_t  ggml_type; /* 0=F32, 1=F16, 8=Q8_0, 30=BF16 */
    uint8_t *payload;
    size_t   nbytes;
    uint64_t data_off;
} SynthTensor;

typedef struct {
    TestBuf      kvs;
    uint64_t     n_kv;
    SynthTensor *tensors;
    size_t       n_tensors;
    size_t       cap_tensors;
} SynthGguf;

static void sgguf_init(SynthGguf *g) {
    memset(g, 0, sizeof(*g));
}

static void sgguf_free(SynthGguf *g) {
    free(g->kvs.data);
    for (size_t i = 0; i < g->n_tensors; i++) free(g->tensors[i].payload);
    free(g->tensors);
    memset(g, 0, sizeof(*g));
}

static void sgguf_kv_str(SynthGguf *g, const char *k, const char *v) {
    tbuf_str(&g->kvs, k);
    tbuf_u32(&g->kvs, 8u); /* STRING */
    tbuf_str(&g->kvs, v);
    g->n_kv++;
}

static void sgguf_kv_u32(SynthGguf *g, const char *k, uint32_t v) {
    tbuf_str(&g->kvs, k);
    tbuf_u32(&g->kvs, 4u); /* UINT32 */
    tbuf_u32(&g->kvs, v);
    g->n_kv++;
}

static void sgguf_kv_f32(SynthGguf *g, const char *k, float v) {
    tbuf_str(&g->kvs, k);
    tbuf_u32(&g->kvs, 6u); /* FLOAT32 */
    tbuf_f32(&g->kvs, v);
    g->n_kv++;
}

static void sgguf_kv_bool(SynthGguf *g, const char *k, bool v) {
    uint8_t b = v ? 1u : 0u;
    tbuf_str(&g->kvs, k);
    tbuf_u32(&g->kvs, 7u); /* BOOL */
    tbuf_append(&g->kvs, &b, 1);
    g->n_kv++;
}

static void sgguf_add_tiny_vocab(SynthGguf *g, int32_t vocab_size) {
    CHECK(vocab_size == 64);
    static const char *const k_toks[64] = {
        "<unk>", "<s>", "</s>", "<|im_start|>", "<|im_end|>", "\xE2\x96\x81",
        "a", "b", "c", "d", "e", "f", "g", "h", "i", "j",
        "k", "l", "m", "n", "o", "p", "q", "r", "s", "t",
        "u", "v", "w", "x", "y", "z", "0", "1", "2", "3",
        "4", "5", "6", "7", "8", "9", " ", "\n", ":", ".",
        ",", "!", "?", "-", "_", "/", "=", "+", "A", "B",
        "C", "D", "E", "F", "G", "H", "I", "J"
    };
    sgguf_kv_str(g, "tokenizer.ggml.model", "spm");
    sgguf_kv_bool(g, "tokenizer.ggml.add_space_prefix", false);
    sgguf_kv_bool(g, "tokenizer.ggml.add_bos_token", false);
    sgguf_kv_u32(g, "tokenizer.ggml.unknown_token_id", 0u);
    sgguf_kv_u32(g, "tokenizer.ggml.bos_token_id", 1u);
    sgguf_kv_u32(g, "tokenizer.ggml.eos_token_id", 2u);

    tbuf_str(&g->kvs, "tokenizer.ggml.tokens");
    tbuf_u32(&g->kvs, 9u); /* ARRAY */
    tbuf_u32(&g->kvs, 8u); /* STRING */
    tbuf_u64(&g->kvs, 64u);
    for (int i = 0; i < 64; i++) tbuf_str(&g->kvs, k_toks[i]);
    g->n_kv++;

    tbuf_str(&g->kvs, "tokenizer.ggml.scores");
    tbuf_u32(&g->kvs, 9u); /* ARRAY */
    tbuf_u32(&g->kvs, 6u); /* FLOAT32 */
    tbuf_u64(&g->kvs, 64u);
    for (int i = 0; i < 64; i++) tbuf_f32(&g->kvs, -1.0f);
    g->n_kv++;
}

static void sgguf_add_tensor(SynthGguf *g, const char *name, uint32_t ndims,
                             uint64_t d0, uint64_t d1, int32_t ggml_type,
                             const float *vals) {
    if (g->n_tensors == g->cap_tensors) {
        size_t nc = g->cap_tensors ? g->cap_tensors * 2u : 64u;
        g->tensors = (SynthTensor *)realloc(g->tensors, nc * sizeof(SynthTensor));
        CHECK(g->tensors != NULL);
        g->cap_tensors = nc;
    }
    SynthTensor *t = &g->tensors[g->n_tensors++];
    memset(t, 0, sizeof(*t));
    snprintf(t->name, sizeof(t->name), "%s", name);
    t->ndims = ndims;
    t->dims[0] = d0;
    t->dims[1] = (ndims == 2) ? d1 : 1u;
    t->ggml_type = ggml_type;

    size_t ne = (size_t)d0 * (size_t)((ndims == 2) ? d1 : 1u);
    if (ggml_type == 0) { /* F32 */
        t->nbytes = ne * 4u;
        t->payload = (uint8_t *)malloc(t->nbytes);
        CHECK(t->payload != NULL);
        memcpy(t->payload, vals, t->nbytes);
    } else if (ggml_type == 1) { /* F16 */
        t->nbytes = ne * 2u;
        t->payload = (uint8_t *)malloc(t->nbytes);
        CHECK(t->payload != NULL);
        uint16_t *dst = (uint16_t *)t->payload;
        for (size_t i = 0; i < ne; i++) dst[i] = t_f32_to_fp16(vals[i]);
    } else if (ggml_type == 30) { /* BF16 */
        t->nbytes = ne * 2u;
        t->payload = (uint8_t *)malloc(t->nbytes);
        CHECK(t->payload != NULL);
        uint16_t *dst = (uint16_t *)t->payload;
        for (size_t i = 0; i < ne; i++) dst[i] = t_f32_to_bf16(vals[i]);
    } else if (ggml_type == 8) { /* Q8_0 (32 elems -> 34 bytes) */
        CHECK((d0 % 32u) == 0u && (ne % 32u) == 0u);
        size_t nb = ne / 32u;
        t->nbytes = nb * 34u;
        t->payload = (uint8_t *)malloc(t->nbytes);
        CHECK(t->payload != NULL);
        for (size_t b = 0; b < nb; b++) {
            const float *src = vals + b * 32u;
            float amax = 0.0f;
            for (int i = 0; i < 32; i++) {
                float a = fabsf(src[i]);
                if (a > amax) amax = a;
            }
            float d = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
            uint16_t dh = t_f32_to_fp16(d);
            float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
            uint8_t *blk = t->payload + b * 34u;
            memcpy(blk, &dh, 2);
            int8_t *qs = (int8_t *)(blk + 2);
            for (int i = 0; i < 32; i++) {
                int q = (int)lrintf(src[i] * inv_d);
                if (q < -127) q = -127;
                if (q >  127) q =  127;
                qs[i] = (int8_t)q;
            }
        }
    } else {
        CHECK(0 && "unsupported synth ggml_type");
    }
}

static void sgguf_write(SynthGguf *g, const char *path) {
    uint64_t off = 0;
    for (size_t i = 0; i < g->n_tensors; i++) {
        g->tensors[i].data_off = off;
        off += g->tensors[i].nbytes;
        off = (off + 31u) & ~31ULL;
    }

    TestBuf out;
    memset(&out, 0, sizeof(out));
    tbuf_append(&out, "GGUF", 4);
    tbuf_u32(&out, 3u);
    tbuf_u64(&out, (uint64_t)g->n_tensors);
    tbuf_u64(&out, g->n_kv);
    tbuf_append(&out, g->kvs.data, g->kvs.len);

    for (size_t i = 0; i < g->n_tensors; i++) {
        SynthTensor *t = &g->tensors[i];
        tbuf_str(&out, t->name);
        tbuf_u32(&out, t->ndims);
        for (uint32_t d = 0; d < t->ndims; d++) tbuf_u64(&out, t->dims[d]);
        tbuf_u32(&out, (uint32_t)t->ggml_type);
        tbuf_u64(&out, t->data_off);
    }
    tbuf_pad32(&out);
    for (size_t i = 0; i < g->n_tensors; i++) {
        tbuf_append(&out, g->tensors[i].payload, g->tensors[i].nbytes);
        tbuf_pad32(&out);
    }

    FILE *fp = fopen(path, "wb");
    CHECK(fp != NULL);
    CHECK(fwrite(out.data, 1, out.len, fp) == out.len);
    CHECK(fclose(fp) == 0);
    free(out.data);
}

static void fill_rand_f32(float *dst, size_t n, uint64_t *rng, float amp) {
    for (size_t i = 0; i < n; i++) dst[i] = t_rand_sym(rng, amp);
}

static void fill_norm_f32(float *dst, size_t n, uint64_t *rng) {
    for (size_t i = 0; i < n; i++) dst[i] = 1.0f + t_rand_sym(rng, 0.15f);
}

static void write_text_file(const char *path, const char *content) {
    FILE *fp = fopen(path, "wb");
    CHECK(fp != NULL);
    size_t n = strlen(content);
    CHECK(fwrite(content, 1, n, fp) == n);
    CHECK(fclose(fp) == 0);
}

/* ============================================================================
 * 9. Phase 5D Family 1: Dense GQA (Qwen3 + Llama) Gradcheck, Training & Reload
 * ============================================================================ */

static void build_synth_dense_gqa_gguf(const char *path, const char *arch, int32_t nl,
                                       bool with_qk_norm, bool tied_head, uint64_t seed) {
    const int32_t H = 32, NH = 4, NKV = 2, HD = 8, FF = 64, V = 64;
    const int32_t q_dim = NH * HD, kv_dim = NKV * HD;
    uint64_t rng = seed;

    SynthGguf g;
    sgguf_init(&g);
    sgguf_kv_str(&g, "general.architecture", arch);
    sgguf_kv_u32(&g, "general.alignment", 32u);

    char key[96];
    snprintf(key, sizeof(key), "%s.block_count", arch);                      sgguf_kv_u32(&g, key, (uint32_t)nl);
    snprintf(key, sizeof(key), "%s.embedding_length", arch);                 sgguf_kv_u32(&g, key, (uint32_t)H);
    snprintf(key, sizeof(key), "%s.attention.head_count", arch);             sgguf_kv_u32(&g, key, (uint32_t)NH);
    snprintf(key, sizeof(key), "%s.attention.head_count_kv", arch);          sgguf_kv_u32(&g, key, (uint32_t)NKV);
    snprintf(key, sizeof(key), "%s.attention.key_length", arch);             sgguf_kv_u32(&g, key, (uint32_t)HD);
    snprintf(key, sizeof(key), "%s.feed_forward_length", arch);              sgguf_kv_u32(&g, key, (uint32_t)FF);
    snprintf(key, sizeof(key), "%s.attention.layer_norm_rms_epsilon", arch); sgguf_kv_f32(&g, key, 1e-5f);
    snprintf(key, sizeof(key), "%s.rope.freq_base", arch);                   sgguf_kv_f32(&g, key, 10000.0f);
    sgguf_add_tiny_vocab(&g, V);

    float tmp[64 * 64];
    fill_rand_f32(tmp, (size_t)V * (size_t)H, &rng, 0.35f);
    sgguf_add_tensor(&g, "token_embd.weight", 2, (uint64_t)H, (uint64_t)V, 1 /* F16 */, tmp);
    if (!tied_head) {
        fill_rand_f32(tmp, (size_t)V * (size_t)H, &rng, 0.25f);
        sgguf_add_tensor(&g, "output.weight", 2, (uint64_t)H, (uint64_t)V, 30 /* BF16 */, tmp);
    }
    fill_norm_f32(tmp, (size_t)H, &rng);
    sgguf_add_tensor(&g, "output_norm.weight", 1, (uint64_t)H, 1, 0, tmp);

    for (int32_t l = 0; l < nl; l++) {
        char tn[96];
        fill_norm_f32(tmp, (size_t)H, &rng);
        snprintf(tn, sizeof(tn), "blk.%d.attn_norm.weight", l); sgguf_add_tensor(&g, tn, 1, (uint64_t)H, 1, 0, tmp);
        fill_norm_f32(tmp, (size_t)H, &rng);
        snprintf(tn, sizeof(tn), "blk.%d.ffn_norm.weight", l);  sgguf_add_tensor(&g, tn, 1, (uint64_t)H, 1, 0, tmp);
        if (with_qk_norm) {
            fill_norm_f32(tmp, (size_t)HD, &rng);
            snprintf(tn, sizeof(tn), "blk.%d.attn_q_norm.weight", l); sgguf_add_tensor(&g, tn, 1, (uint64_t)HD, 1, 0, tmp);
            fill_norm_f32(tmp, (size_t)HD, &rng);
            snprintf(tn, sizeof(tn), "blk.%d.attn_k_norm.weight", l); sgguf_add_tensor(&g, tn, 1, (uint64_t)HD, 1, 0, tmp);
        }
        /* Use real Q8_0 quantized matrices on projections to verify on-the-fly dequantization! */
        fill_rand_f32(tmp, (size_t)q_dim * (size_t)H, &rng, 0.25f);
        snprintf(tn, sizeof(tn), "blk.%d.attn_q.weight", l);      sgguf_add_tensor(&g, tn, 2, (uint64_t)H, (uint64_t)q_dim, 8 /* Q8_0 */, tmp);
        fill_rand_f32(tmp, (size_t)kv_dim * (size_t)H, &rng, 0.25f);
        snprintf(tn, sizeof(tn), "blk.%d.attn_k.weight", l);      sgguf_add_tensor(&g, tn, 2, (uint64_t)H, (uint64_t)kv_dim, 8 /* Q8_0 */, tmp);
        fill_rand_f32(tmp, (size_t)kv_dim * (size_t)H, &rng, 0.25f);
        snprintf(tn, sizeof(tn), "blk.%d.attn_v.weight", l);      sgguf_add_tensor(&g, tn, 2, (uint64_t)H, (uint64_t)kv_dim, 8 /* Q8_0 */, tmp);
        fill_rand_f32(tmp, (size_t)H * (size_t)q_dim, &rng, 0.25f);
        snprintf(tn, sizeof(tn), "blk.%d.attn_output.weight", l); sgguf_add_tensor(&g, tn, 2, (uint64_t)q_dim, (uint64_t)H, 8 /* Q8_0 */, tmp);

        fill_rand_f32(tmp, (size_t)FF * (size_t)H, &rng, 0.22f);
        snprintf(tn, sizeof(tn), "blk.%d.ffn_gate.weight", l);    sgguf_add_tensor(&g, tn, 2, (uint64_t)H, (uint64_t)FF, 8 /* Q8_0 */, tmp);
        fill_rand_f32(tmp, (size_t)FF * (size_t)H, &rng, 0.22f);
        snprintf(tn, sizeof(tn), "blk.%d.ffn_up.weight", l);      sgguf_add_tensor(&g, tn, 2, (uint64_t)H, (uint64_t)FF, 8 /* Q8_0 */, tmp);
        fill_rand_f32(tmp, (size_t)H * (size_t)FF, &rng, 0.22f);
        snprintf(tn, sizeof(tn), "blk.%d.ffn_down.weight", l);    sgguf_add_tensor(&g, tn, 2, (uint64_t)FF, (uint64_t)H, 8 /* Q8_0 */, tmp);
    }

    sgguf_write(&g, path);
    sgguf_free(&g);
}

static void randomize_model_b(TriPiLoraModelTrainer *mt, uint64_t seed) {
    uint64_t rng = seed;
    int32_t np = tripi_lora_model_pair_count(mt);
    for (int32_t i = 0; i < np; i++) {
        TriPiLoraPairMeta pm;
        CHECK(tripi_lora_model_pair_meta(mt, i, &pm) == 0);
        float *b = tripi_lora_model_pair_b_mut(mt, i);
        CHECK(b != NULL);
        size_t nb = (size_t)pm.out_dim * (size_t)pm.rank;
        for (size_t k = 0; k < nb; k++) b[k] = t_rand_sym(&rng, 0.25f);
    }
}

static void test_phase5d_dense_gqa_gradcheck_train_reload(void) {
    char tmp_dir[] = "/tmp/tripi_p5d_dense_XXXXXX";
    CHECK(mkdtemp(tmp_dir) != NULL);

    char qwen3_path[256], llama_path[256], train_jsonl[256], val_jsonl[256], out_st[256], out_cfg[256];
    snprintf(qwen3_path,  sizeof(qwen3_path),  "%s/tiny_qwen3.gguf", tmp_dir);
    snprintf(llama_path,  sizeof(llama_path),  "%s/tiny_llama.gguf", tmp_dir);
    snprintf(train_jsonl, sizeof(train_jsonl), "%s/train.jsonl", tmp_dir);
    snprintf(val_jsonl,   sizeof(val_jsonl),   "%s/val.jsonl", tmp_dir);
    snprintf(out_st,      sizeof(out_st),      "%s/adapter_model.safetensors", tmp_dir);
    snprintf(out_cfg,     sizeof(out_cfg),     "%s/adapter_config.json", tmp_dir);

    build_synth_dense_gqa_gguf(qwen3_path, "qwen3", 2, true, false, 0x1111222233334444ULL);
    build_synth_dense_gqa_gguf(llama_path, "llama", 1, false, true, 0x5555666677778888ULL);

    write_text_file(train_jsonl,
        "{\"text\": \"abcde fghij abcde fghij\"}\n"
        "{\"prompt\": \"q: abc \", \"completion\": \"a: defg\"}\n"
        "{\"messages\": [{\"role\": \"user\", \"content\": \"abc\"}, {\"role\": \"assistant\", \"content\": \"defg\"}]}\n"
        "{\"text\": \"abcde defgh abcde defgh\"}\n");
    write_text_file(val_jsonl,
        "{\"prompt\": \"q: abc \", \"completion\": \"a: defg\"}\n"
        "{\"text\": \"abcde fghij abcde\"}\n");

    char err[512] = {0};

    /* 1. Qwen3 Dense GQA (QK-norm + NeoX RoPE + Q8_0/F16/BF16): exact gradcheck on ALL 14 LoRA pairs */
    TriPiLoraModelConfig cfg;
    tripi_lora_model_config_default(&cfg);
    cfg.model_path = qwen3_path;
    CHECK(tripi_lora_parse_target_modules("q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
                                          &cfg.target_slot_mask, err, sizeof(err)) == 0);
    cfg.rank = 2;
    cfg.alpha = 4.0f;
    cfg.seq_len = 32;
    cfg.grad_accum_steps = 2;
    cfg.n_threads = 4;
    cfg.lr = 2e-2f;
    cfg.min_lr = 2e-3f;
    cfg.warmup_steps = 2;
    cfg.weight_decay = 1e-4f;
    cfg.seed = 4242ULL;

    TriPiLoraModelTrainer *mt = tripi_lora_model_create(&cfg, err, sizeof(err));
    CHECK(mt != NULL);
    const TriPiLoraModelInfo *info = tripi_lora_model_info(mt);
    CHECK(info->family == TRIPI_LORA_MODEL_DENSE_GQA);
    CHECK(info->nl == 2 && info->n_attn_layers == 2 && info->n_gdn_layers == 0);
    CHECK(info->num_lora_pairs == 14);

    /* Non-zero B so both dA and dB are fully exercised */
    randomize_model_b(mt, 0xABCDEF0123456789ULL);
    const int32_t gc_toks[7] = { 6, 7, 8, 9, 10, 11, 2 };
    const uint8_t gc_mask[6] = { 0, 1, 1, 1, 1, 1 };
    TriPiLoraModelGradCheckResult gc_qwen3;
    CHECK(tripi_lora_model_gradcheck(mt, gc_toks, gc_mask, 7, 1e-6, 1e-3, 0, &gc_qwen3, err, sizeof(err)) == 0);
    CHECK(gc_qwen3.passed);
    CHECK(gc_qwen3.pairs_checked == 14);
    CHECK(gc_qwen3.max_rel_err < 1e-3);
    CHECK(gc_qwen3.max_abs_err < 1e-5);
    tripi_lora_model_destroy(mt);

    /* 2. Llama Dense GQA (Interleaved RoPE + Tied LM Head + No QK-norm): exact gradcheck */
    TriPiLoraModelConfig lcfg = cfg;
    lcfg.model_path = llama_path;
    TriPiLoraModelTrainer *mt_llama = tripi_lora_model_create(&lcfg, err, sizeof(err));
    CHECK(mt_llama != NULL);
    CHECK(tripi_lora_model_info(mt_llama)->rope_type == 0);
    CHECK(tripi_lora_model_pair_count(mt_llama) == 7);
    randomize_model_b(mt_llama, 0x13579BDF2468ACE0ULL);
    TriPiLoraModelGradCheckResult gc_llama;
    CHECK(tripi_lora_model_gradcheck(mt_llama, gc_toks, NULL, 7, 1e-6, 1e-3, 0, &gc_llama, err, sizeof(err)) == 0);
    CHECK(gc_llama.passed);
    CHECK(gc_llama.pairs_checked == 7);
    CHECK(gc_llama.max_rel_err < 1e-3);
    CHECK(gc_llama.max_abs_err < 1e-5);
    tripi_lora_model_destroy(mt_llama);

    /* 3. Real multi-step training on JSONL train + val datasets (fresh B=0 init) */
    mt = tripi_lora_model_create(&cfg, err, sizeof(err));
    CHECK(mt != NULL);
    TriPiLoraDataset train_ds, val_ds;
    CHECK(tripi_lora_dataset_load_jsonl(mt, train_jsonl, cfg.seq_len, true, &train_ds, err, sizeof(err)) == 0);
    CHECK(tripi_lora_dataset_load_jsonl(mt, val_jsonl,   cfg.seq_len, true, &val_ds,   err, sizeof(err)) == 0);
    CHECK(train_ds.n_samples == 4 && val_ds.n_samples == 2);
    /* Verify assistant-only masking masked prompt tokens in sample 1 ({"prompt","completion"}) */
    CHECK(train_ds.samples[1].n_active_loss < train_ds.samples[1].n_tokens - 1);

    TriPiLoraTrainRunSummary sum;
    CHECK(tripi_lora_model_train(mt, &train_ds, &val_ds, 10, 20, &sum, err, sizeof(err)) == 0);
    CHECK(sum.steps_run == 20u);
    CHECK(sum.has_val);
    CHECK(sum.final_train_loss < sum.init_train_loss * 0.75);
    CHECK(sum.final_val_loss   < sum.init_val_loss   * 0.85);
    CHECK(sum.final_train_ppl  < sum.init_train_ppl);
    CHECK(sum.final_val_ppl    < sum.init_val_ppl);

    /* 4. Atomic export -> reload via real tripi_lora_open() and verify exact weight/scale parity */
    CHECK(tripi_lora_model_save_atomic(mt, out_st, true, err, sizeof(err)) == 0);
    TriPiLoraAdapter *ad = tripi_lora_open(tmp_dir, 1.0f, 2, 32, 64, err, sizeof(err));
    CHECK(ad != NULL);
    CHECK(tripi_lora_num_pairs(ad) == 14);
    const TriPiLoraSpec *spec = tripi_lora_spec(ad);
    CHECK(spec != NULL && spec->source_is_peft == 1 && spec->has_ffn_lora == 1);

    double max_w_diff = 0.0;
    for (int32_t i = 0; i < tripi_lora_model_pair_count(mt); i++) {
        TriPiLoraPairMeta pm;
        CHECK(tripi_lora_model_pair_meta(mt, i, &pm) == 0);
        const TriPiLoraMatrix *lm = &spec->layers[pm.layer_idx].slot[pm.slot];
        CHECK(lm->rank == pm.rank && lm->in_dim == pm.in_dim && lm->out_dim == pm.out_dim && lm->fmt == 0);
        const float *ta = tripi_lora_model_pair_a(mt, i);
        const float *tb = tripi_lora_model_pair_b(mt, i);
        const float *ra = (const float *)lm->a;
        const float *rb = (const float *)lm->b;
        size_t na = (size_t)pm.rank * (size_t)pm.in_dim;
        size_t nb = (size_t)pm.out_dim * (size_t)pm.rank;
        for (size_t k = 0; k < na; k++) {
            double d = fabs((double)ta[k] - (double)ra[k]);
            if (d > max_w_diff) max_w_diff = d;
        }
        for (size_t k = 0; k < nb; k++) {
            double d = fabs((double)tb[k] * (double)pm.scale - (double)rb[k]);
            if (d > max_w_diff) max_w_diff = d;
        }
    }
    CHECK(max_w_diff < 1e-5);

    tripi_lora_close(ad);
    tripi_lora_dataset_free(&train_ds);
    tripi_lora_dataset_free(&val_ds);
    tripi_lora_model_destroy(mt);
    unlink(qwen3_path); unlink(llama_path); unlink(train_jsonl); unlink(val_jsonl);
    unlink(out_st); unlink(out_cfg); rmdir(tmp_dir);

    printf("[PASS] test_phase5d_dense_gqa_gradcheck_train_reload "
           "(qwen3_gc=%.2e llama_gc=%.2e train=%.3f->%.3f val=%.3f->%.3f reload_diff=%.2e)\n",
           gc_qwen3.max_rel_err, gc_llama.max_rel_err,
           sum.init_train_loss, sum.final_train_loss,
           sum.init_val_loss, sum.final_val_loss, max_w_diff);
}

/* ============================================================================
 * 10. Phase 5D Family 2: Hybrid GDN+GQA Chunked BPTT (seq_len=10 > C=3),
 *     Training, and Exact qwen35 V-Head Order PEFT Reload Parity
 * ============================================================================ */

static void build_synth_hybrid_gdn_gguf(const char *path, uint64_t seed) {
    /* 2-layer qwen35 hybrid: L0 = GDN (NK=2, NV=4 => n_vpk=2!), L1 = Gated Full-Attn (partial RoPE=4) */
    const int32_t nl = 2, H = 32, NH = 4, NKV = 2, HD = 8, rope_dim = 4, FF = 64, V = 64;
    const int32_t NK = 2, NV = 4, DK = 8, DV = 8, dconv = 4;
    const int32_t C = 2 * NK * DK + NV * DV; /* 2*16 + 32 = 64 */
    const int32_t Z = NV * DV;               /* 32 */
    const int32_t q_dim = NH * HD, kv_dim = NKV * HD;
    uint64_t rng = seed;

    SynthGguf g;
    sgguf_init(&g);
    sgguf_kv_str(&g, "general.architecture", "qwen35");
    sgguf_kv_u32(&g, "general.alignment", 32u);
    sgguf_kv_u32(&g, "qwen35.block_count", (uint32_t)nl);
    sgguf_kv_u32(&g, "qwen35.embedding_length", (uint32_t)H);
    sgguf_kv_u32(&g, "qwen35.attention.head_count", (uint32_t)NH);
    sgguf_kv_u32(&g, "qwen35.attention.head_count_kv", (uint32_t)NKV);
    sgguf_kv_u32(&g, "qwen35.attention.key_length", (uint32_t)HD);
    sgguf_kv_u32(&g, "qwen35.feed_forward_length", (uint32_t)FF);
    sgguf_kv_f32(&g, "qwen35.attention.layer_norm_rms_epsilon", 1e-6f);
    sgguf_kv_f32(&g, "qwen35.rope.freq_base", 1000000.0f);
    sgguf_kv_u32(&g, "qwen35.rope.dimension_count", (uint32_t)rope_dim);
    sgguf_kv_u32(&g, "qwen35.full_attention_interval", 2u); /* L0=GDN, L1=Full-Attn */
    sgguf_kv_u32(&g, "qwen35.ssm.conv_kernel", (uint32_t)dconv);
    sgguf_kv_u32(&g, "qwen35.ssm.state_size", (uint32_t)DK);
    sgguf_kv_u32(&g, "qwen35.ssm.group_count", (uint32_t)NK);
    sgguf_kv_u32(&g, "qwen35.ssm.time_step_rank", (uint32_t)NV);
    sgguf_kv_u32(&g, "qwen35.ssm.inner_size", (uint32_t)(NV * DV));
    sgguf_add_tiny_vocab(&g, V);

    float tmp[64 * 64];
    fill_rand_f32(tmp, (size_t)V * (size_t)H, &rng, 0.30f);
    sgguf_add_tensor(&g, "token_embd.weight", 2, (uint64_t)H, (uint64_t)V, 1 /* F16 */, tmp);
    fill_rand_f32(tmp, (size_t)V * (size_t)H, &rng, 0.25f);
    sgguf_add_tensor(&g, "output.weight", 2, (uint64_t)H, (uint64_t)V, 8 /* Q8_0 */, tmp);
    fill_norm_f32(tmp, (size_t)H, &rng);
    sgguf_add_tensor(&g, "output_norm.weight", 1, (uint64_t)H, 1, 0, tmp);

    /* Layer 0: Gated DeltaNet (GDN) */
    fill_norm_f32(tmp, (size_t)H, &rng);
    sgguf_add_tensor(&g, "blk.0.attn_norm.weight", 1, (uint64_t)H, 1, 0, tmp);
    fill_norm_f32(tmp, (size_t)H, &rng);
    sgguf_add_tensor(&g, "blk.0.post_attention_norm.weight", 1, (uint64_t)H, 1, 0, tmp);

    fill_rand_f32(tmp, (size_t)C * (size_t)H, &rng, 0.25f);
    sgguf_add_tensor(&g, "blk.0.attn_qkv.weight", 2, (uint64_t)H, (uint64_t)C, 8 /* Q8_0 */, tmp);
    fill_rand_f32(tmp, (size_t)Z * (size_t)H, &rng, 0.25f);
    sgguf_add_tensor(&g, "blk.0.attn_gate.weight", 2, (uint64_t)H, (uint64_t)Z, 8 /* Q8_0 */, tmp);
    fill_rand_f32(tmp, (size_t)NV * (size_t)H, &rng, 0.25f);
    sgguf_add_tensor(&g, "blk.0.ssm_alpha.weight", 2, (uint64_t)H, (uint64_t)NV, 0 /* F32 */, tmp);
    fill_rand_f32(tmp, (size_t)NV * (size_t)H, &rng, 0.25f);
    sgguf_add_tensor(&g, "blk.0.ssm_beta.weight", 2, (uint64_t)H, (uint64_t)NV, 0 /* F32 */, tmp);
    fill_rand_f32(tmp, (size_t)H * (size_t)Z, &rng, 0.25f);
    sgguf_add_tensor(&g, "blk.0.ssm_out.weight", 2, (uint64_t)Z, (uint64_t)H, 8 /* Q8_0 */, tmp);
    /* conv1d stored in GGUF as dims[0]=dconv, dims[1]=C */
    fill_rand_f32(tmp, (size_t)C * (size_t)dconv, &rng, 0.35f);
    sgguf_add_tensor(&g, "blk.0.ssm_conv1d.weight", 2, (uint64_t)dconv, (uint64_t)C, 0, tmp);
    for (int i = 0; i < NV; i++) tmp[i] = -0.4f - 0.15f * (float)i; /* negative decay rate */
    sgguf_add_tensor(&g, "blk.0.ssm_a", 1, (uint64_t)NV, 1, 0, tmp);
    fill_rand_f32(tmp, (size_t)NV, &rng, 0.2f);
    sgguf_add_tensor(&g, "blk.0.ssm_dt.bias", 1, (uint64_t)NV, 1, 0, tmp);
    fill_norm_f32(tmp, (size_t)DV, &rng);
    sgguf_add_tensor(&g, "blk.0.ssm_norm.weight", 1, (uint64_t)DV, 1, 0, tmp);

    fill_rand_f32(tmp, (size_t)FF * (size_t)H, &rng, 0.22f);
    sgguf_add_tensor(&g, "blk.0.ffn_gate.weight", 2, (uint64_t)H, (uint64_t)FF, 8, tmp);
    fill_rand_f32(tmp, (size_t)FF * (size_t)H, &rng, 0.22f);
    sgguf_add_tensor(&g, "blk.0.ffn_up.weight", 2, (uint64_t)H, (uint64_t)FF, 8, tmp);
    fill_rand_f32(tmp, (size_t)H * (size_t)FF, &rng, 0.22f);
    sgguf_add_tensor(&g, "blk.0.ffn_down.weight", 2, (uint64_t)FF, (uint64_t)H, 8, tmp);

    /* Layer 1: Qwen3.5 Gated Full-Attention (attn_q has 2 * NH * HD rows + QK-norm + partial RoPE) */
    fill_norm_f32(tmp, (size_t)H, &rng);
    sgguf_add_tensor(&g, "blk.1.attn_norm.weight", 1, (uint64_t)H, 1, 0, tmp);
    fill_norm_f32(tmp, (size_t)H, &rng);
    sgguf_add_tensor(&g, "blk.1.post_attention_norm.weight", 1, (uint64_t)H, 1, 0, tmp);
    fill_norm_f32(tmp, (size_t)HD, &rng);
    sgguf_add_tensor(&g, "blk.1.attn_q_norm.weight", 1, (uint64_t)HD, 1, 0, tmp);
    fill_norm_f32(tmp, (size_t)HD, &rng);
    sgguf_add_tensor(&g, "blk.1.attn_k_norm.weight", 1, (uint64_t)HD, 1, 0, tmp);

    fill_rand_f32(tmp, (size_t)(2 * q_dim) * (size_t)H, &rng, 0.22f);
    sgguf_add_tensor(&g, "blk.1.attn_q.weight", 2, (uint64_t)H, (uint64_t)(2 * q_dim), 8, tmp);
    fill_rand_f32(tmp, (size_t)kv_dim * (size_t)H, &rng, 0.22f);
    sgguf_add_tensor(&g, "blk.1.attn_k.weight", 2, (uint64_t)H, (uint64_t)kv_dim, 8, tmp);
    fill_rand_f32(tmp, (size_t)kv_dim * (size_t)H, &rng, 0.22f);
    sgguf_add_tensor(&g, "blk.1.attn_v.weight", 2, (uint64_t)H, (uint64_t)kv_dim, 8, tmp);
    fill_rand_f32(tmp, (size_t)H * (size_t)q_dim, &rng, 0.22f);
    sgguf_add_tensor(&g, "blk.1.attn_output.weight", 2, (uint64_t)q_dim, (uint64_t)H, 8, tmp);

    fill_rand_f32(tmp, (size_t)FF * (size_t)H, &rng, 0.22f);
    sgguf_add_tensor(&g, "blk.1.ffn_gate.weight", 2, (uint64_t)H, (uint64_t)FF, 8, tmp);
    fill_rand_f32(tmp, (size_t)FF * (size_t)H, &rng, 0.22f);
    sgguf_add_tensor(&g, "blk.1.ffn_up.weight", 2, (uint64_t)H, (uint64_t)FF, 8, tmp);
    fill_rand_f32(tmp, (size_t)H * (size_t)FF, &rng, 0.22f);
    sgguf_add_tensor(&g, "blk.1.ffn_down.weight", 2, (uint64_t)FF, (uint64_t)H, 8, tmp);

    sgguf_write(&g, path);
    sgguf_free(&g);
}

/* Mirrors v4_lora_reorder_rows_f32 / v4_lora_reorder_cols_f32 from csrc/tripi_v4_kernels.h */
static void test_peft_to_gguf_rows(const float *src, float *dst, int rows, int cols,
                                   int row_off, int nk, int n_vpk, int hd) {
    if (row_off > 0) memcpy(dst, src, (size_t)row_off * (size_t)cols * sizeof(float));
    for (int vs = 0; vs < n_vpk; vs++) {
        for (int kh = 0; kh < nk; kh++) {
            int new_h = vs * nk + kh;
            int old_h = kh * n_vpk + vs;
            memcpy(dst + (size_t)(row_off + new_h * hd) * (size_t)cols,
                   src + (size_t)(row_off + old_h * hd) * (size_t)cols,
                   (size_t)hd * (size_t)cols * sizeof(float));
        }
    }
}

static void test_peft_to_gguf_cols(const float *src, float *dst, int rows, int cols,
                                   int nk, int n_vpk, int hd) {
    for (int r = 0; r < rows; r++) {
        for (int vs = 0; vs < n_vpk; vs++) {
            for (int kh = 0; kh < nk; kh++) {
                int new_h = vs * nk + kh;
                int old_h = kh * n_vpk + vs;
                memcpy(dst + (size_t)r * (size_t)cols + (size_t)new_h * (size_t)hd,
                       src + (size_t)r * (size_t)cols + (size_t)old_h * (size_t)hd,
                       (size_t)hd * sizeof(float));
            }
        }
    }
}

static void test_phase5d_hybrid_gdn_chunked_bptt_gradcheck_train_reload(void) {
    char tmp_dir[] = "/tmp/tripi_p5d_gdn_XXXXXX";
    CHECK(mkdtemp(tmp_dir) != NULL);

    char gdn_path[256], train_jsonl[256], val_jsonl[256], out_st[256], out_cfg[256];
    snprintf(gdn_path,    sizeof(gdn_path),    "%s/tiny_qwen35.gguf", tmp_dir);
    snprintf(train_jsonl, sizeof(train_jsonl), "%s/train.jsonl", tmp_dir);
    snprintf(val_jsonl,   sizeof(val_jsonl),   "%s/val.jsonl", tmp_dir);
    snprintf(out_st,      sizeof(out_st),      "%s/adapter_model.safetensors", tmp_dir);
    snprintf(out_cfg,     sizeof(out_cfg),     "%s/adapter_config.json", tmp_dir);

    build_synth_hybrid_gdn_gguf(gdn_path, 0x9988776655443322ULL);
    write_text_file(train_jsonl,
        "{\"text\": \"abcdefghij abcdefghij\"}\n"
        "{\"messages\": [{\"role\": \"user\", \"content\": \"abcd\"}, {\"role\": \"assistant\", \"content\": \"efghij\"}]}\n"
        "{\"prompt\": \"abcd \", \"completion\": \"efghij\"}\n");
    write_text_file(val_jsonl,
        "{\"text\": \"abcdefghij abcd\"}\n");

    char err[512] = {0};
    TriPiLoraModelConfig cfg;
    tripi_lora_model_config_default(&cfg);
    cfg.model_path = gdn_path;
    CHECK(tripi_lora_parse_target_modules("all", &cfg.target_slot_mask, err, sizeof(err)) == 0);
    cfg.rank = 2;
    cfg.alpha = 4.0f;
    cfg.seq_len = 24;
    cfg.gdn_chunk_size = 3; /* Strictly < seq_len=10 (4 sub-chunks!) */
    cfg.n_threads = 4;
    cfg.lr = 2e-2f;
    cfg.min_lr = 2e-3f;
    cfg.warmup_steps = 2;
    cfg.weight_decay = 1e-4f;
    cfg.seed = 7777ULL;

    TriPiLoraModelTrainer *mt_chk = tripi_lora_model_create(&cfg, err, sizeof(err));
    CHECK(mt_chk != NULL);
    const TriPiLoraModelInfo *info = tripi_lora_model_info(mt_chk);
    CHECK(info->family == TRIPI_LORA_MODEL_HYBRID_GDN);
    CHECK(info->nl == 2 && info->n_gdn_layers == 1 && info->n_attn_layers == 1);
    CHECK(info->gdn_nk == 2 && info->gdn_nv == 4 && info->gdn_chunk_size == 3);
    /* Layer 0 GDN: Q, K, ALPHA, BETA, O, GATE, UP, DOWN = 8; Layer 1 Attn: Q, K, V, O, GATE, UP, DOWN = 7 => 15 */
    CHECK(info->num_lora_pairs == 15);

    randomize_model_b(mt_chk, 0xFEDCBA9876543210ULL);

    /* 1. Chunked BPTT gradcheck with seq_len=10 (11 tokens -> T=10 > C=3 => 4 sub-chunks) across ALL 15 pairs! */
    const int32_t seq10_toks[11] = { 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 2 };
    TriPiLoraModelGradCheckResult gc_gdn;
    CHECK(tripi_lora_model_gradcheck(mt_chk, seq10_toks, NULL, 11, 1e-6, 1e-3, 0, &gc_gdn, err, sizeof(err)) == 0);
    CHECK(gc_gdn.passed);
    CHECK(gc_gdn.pairs_checked == 15);
    CHECK(gc_gdn.max_rel_err < 1e-3);
    CHECK(gc_gdn.max_abs_err < 1e-5);

    /* 2. Exact chunked (C=3) vs unchunked (C=32) BPTT gradient equivalence check */
    TriPiLoraModelConfig cfg_unchk = cfg;
    cfg_unchk.gdn_chunk_size = 32;
    TriPiLoraModelTrainer *mt_unchk = tripi_lora_model_create(&cfg_unchk, err, sizeof(err));
    CHECK(mt_unchk != NULL);
    randomize_model_b(mt_unchk, 0xFEDCBA9876543210ULL);

    tripi_lora_model_zero_grad(mt_chk);
    tripi_lora_model_zero_grad(mt_unchk);
    double nll_c = 0.0, nll_u = 0.0;
    uint64_t tok_c = 0, tok_u = 0;
    CHECK(tripi_lora_model_forward_backward_sample(mt_chk,   seq10_toks, NULL, 11, 1.0f, &nll_c, &tok_c, err, sizeof(err)) == 0);
    CHECK(tripi_lora_model_forward_backward_sample(mt_unchk, seq10_toks, NULL, 11, 1.0f, &nll_u, &tok_u, err, sizeof(err)) == 0);
    CHECK(fabs(nll_c - nll_u) < 1e-6);

    double max_chk_diff = 0.0;
    for (int32_t i = 0; i < 15; i++) {
        TriPiLoraPairMeta pm;
        CHECK(tripi_lora_model_pair_meta(mt_chk, i, &pm) == 0);
        const float *ga1 = tripi_lora_model_pair_grad_a(mt_chk, i);
        const float *ga2 = tripi_lora_model_pair_grad_a(mt_unchk, i);
        const float *gb1 = tripi_lora_model_pair_grad_b(mt_chk, i);
        const float *gb2 = tripi_lora_model_pair_grad_b(mt_unchk, i);
        for (size_t k = 0; k < (size_t)pm.rank * (size_t)pm.in_dim; k++) {
            double d = fabs((double)ga1[k] - (double)ga2[k]);
            if (d > max_chk_diff) max_chk_diff = d;
        }
        for (size_t k = 0; k < (size_t)pm.out_dim * (size_t)pm.rank; k++) {
            double d = fabs((double)gb1[k] - (double)gb2[k]);
            if (d > max_chk_diff) max_chk_diff = d;
        }
    }
    CHECK(max_chk_diff < 1e-6);
    tripi_lora_model_destroy(mt_unchk);
    tripi_lora_model_destroy(mt_chk);

    /* 3. Real multi-step Hybrid GDN training run + val NLL decrease */
    TriPiLoraModelTrainer *mt = tripi_lora_model_create(&cfg, err, sizeof(err));
    CHECK(mt != NULL);
    TriPiLoraDataset train_ds, val_ds;
    CHECK(tripi_lora_dataset_load_jsonl(mt, train_jsonl, cfg.seq_len, true, &train_ds, err, sizeof(err)) == 0);
    CHECK(tripi_lora_dataset_load_jsonl(mt, val_jsonl,   cfg.seq_len, true, &val_ds,   err, sizeof(err)) == 0);

    TriPiLoraTrainRunSummary sum;
    CHECK(tripi_lora_model_train(mt, &train_ds, &val_ds, 10, 20, &sum, err, sizeof(err)) == 0);
    CHECK(sum.steps_run == 20u);
    CHECK(sum.final_train_loss < sum.init_train_loss * 0.70);
    CHECK(sum.final_val_loss   < sum.init_val_loss   * 0.85);

    /* 4. Atomic export -> real tripi_lora_open() -> exact qwen35 V-head order parity! */
    CHECK(tripi_lora_model_save_atomic(mt, out_st, true, err, sizeof(err)) == 0);
    TriPiLoraAdapter *ad = tripi_lora_open(tmp_dir, 1.0f, 2, 32, 64, err, sizeof(err));
    CHECK(ad != NULL);
    CHECK(tripi_lora_num_pairs(ad) == 15);
    const TriPiLoraSpec *spec = tripi_lora_spec(ad);
    CHECK(spec != NULL && spec->source_is_peft == 1);

    double max_peft_parity_diff = 0.0;
    int gdn_reordered_checked = 0;
    for (int32_t i = 0; i < 15; i++) {
        TriPiLoraPairMeta pm;
        CHECK(tripi_lora_model_pair_meta(mt, i, &pm) == 0);
        const TriPiLoraMatrix *lm = &spec->layers[pm.layer_idx].slot[pm.slot];
        CHECK(lm->rank == pm.rank && lm->in_dim == pm.in_dim && lm->out_dim == pm.out_dim);

        size_t na = (size_t)pm.rank * (size_t)pm.in_dim;
        size_t nb = (size_t)pm.out_dim * (size_t)pm.rank;
        float *ra_chk = (float *)malloc(na * sizeof(float));
        float *rb_chk = (float *)malloc(nb * sizeof(float));
        CHECK(ra_chk && rb_chk);
        memcpy(ra_chk, lm->a, na * sizeof(float));
        memcpy(rb_chk, lm->b, nb * sizeof(float));

        /* Apply the EXACT runtime PEFT->GGUF V-head reorder from tripi_v4_kernels.h */
        if (pm.is_gdn_layer) {
            if (pm.slot == TRIPI_LORA_Q) {
                test_peft_to_gguf_rows((const float *)lm->b, rb_chk, pm.out_dim, pm.rank, 2 * 2 * 8, 2, 2, 8);
                gdn_reordered_checked++;
            } else if (pm.slot == TRIPI_LORA_K) {
                test_peft_to_gguf_rows((const float *)lm->b, rb_chk, pm.out_dim, pm.rank, 0, 2, 2, 8);
                gdn_reordered_checked++;
            } else if (pm.slot == TRIPI_LORA_ALPHA || pm.slot == TRIPI_LORA_BETA) {
                test_peft_to_gguf_rows((const float *)lm->b, rb_chk, pm.out_dim, pm.rank, 0, 2, 2, 1);
                gdn_reordered_checked++;
            } else if (pm.slot == TRIPI_LORA_O) {
                test_peft_to_gguf_cols((const float *)lm->a, ra_chk, pm.rank, pm.in_dim, 2, 2, 8);
                gdn_reordered_checked++;
            }
        }

        const float *ta = tripi_lora_model_pair_a(mt, i);
        const float *tb = tripi_lora_model_pair_b(mt, i);
        for (size_t k = 0; k < na; k++) {
            double d = fabs((double)ta[k] - (double)ra_chk[k]);
            if (d > max_peft_parity_diff) max_peft_parity_diff = d;
        }
        for (size_t k = 0; k < nb; k++) {
            double d = fabs((double)tb[k] * (double)pm.scale - (double)rb_chk[k]);
            if (d > max_peft_parity_diff) max_peft_parity_diff = d;
        }
        free(ra_chk);
        free(rb_chk);
    }
    CHECK(gdn_reordered_checked == 5);
    CHECK(max_peft_parity_diff < 1e-5);

    tripi_lora_close(ad);
    tripi_lora_dataset_free(&train_ds);
    tripi_lora_dataset_free(&val_ds);
    tripi_lora_model_destroy(mt);
    unlink(gdn_path); unlink(train_jsonl); unlink(val_jsonl);
    unlink(out_st); unlink(out_cfg); rmdir(tmp_dir);

    printf("[PASS] test_phase5d_hybrid_gdn_chunked_bptt_gradcheck_train_reload "
           "(gdn_gc=%.2e chk_vs_unchk=%.2e train=%.3f->%.3f val=%.3f->%.3f vhead_diff=%.2e)\n",
           gc_gdn.max_rel_err, max_chk_diff,
           sum.init_train_loss, sum.final_train_loss,
           sum.init_val_loss, sum.final_val_loss, max_peft_parity_diff);
}

/* ============================================================================
 * 11. Phase 5D Fail-Closed Guards: Unsupported Archs (MoE/Gemma4), seq_len, RAM
 * ============================================================================ */

static void test_phase5d_fail_closed_guards(void) {
    char tmp_dir[] = "/tmp/tripi_p5d_fc_XXXXXX";
    CHECK(mkdtemp(tmp_dir) != NULL);

    char moe_path[256], gemma4_path[256], valid_path[256];
    snprintf(moe_path,    sizeof(moe_path),    "%s/moe.gguf", tmp_dir);
    snprintf(gemma4_path, sizeof(gemma4_path), "%s/gemma4.gguf", tmp_dir);
    snprintf(valid_path,  sizeof(valid_path),  "%s/valid.gguf", tmp_dir);

    /* Synthetic MoE GGUF (qwen3moe with expert_count=4) */
    {
        SynthGguf g;
        sgguf_init(&g);
        sgguf_kv_str(&g, "general.architecture", "qwen3moe");
        sgguf_kv_u32(&g, "qwen3moe.block_count", 1u);
        sgguf_kv_u32(&g, "qwen3moe.embedding_length", 32u);
        sgguf_kv_u32(&g, "qwen3moe.expert_count", 4u);
        sgguf_add_tiny_vocab(&g, 64);
        sgguf_write(&g, moe_path);
        sgguf_free(&g);
    }

    /* Synthetic Gemma4 GGUF */
    {
        SynthGguf g;
        sgguf_init(&g);
        sgguf_kv_str(&g, "general.architecture", "gemma4");
        sgguf_kv_u32(&g, "gemma4.block_count", 1u);
        sgguf_kv_u32(&g, "gemma4.embedding_length", 32u);
        sgguf_add_tiny_vocab(&g, 64);
        sgguf_write(&g, gemma4_path);
        sgguf_free(&g);
    }

    build_synth_dense_gqa_gguf(valid_path, "qwen3", 1, true, false, 0x3141592653589793ULL);

    char err[512] = {0};
    TriPiLoraModelConfig cfg;
    tripi_lora_model_config_default(&cfg);

    /* MoE must fail closed cleanly */
    cfg.model_path = moe_path;
    CHECK(tripi_lora_model_create(&cfg, err, sizeof(err)) == NULL);
    CHECK(strstr(err, "MoE") != NULL || strstr(err, "unsupported architecture") != NULL);

    /* Gemma4 must fail closed cleanly */
    memset(err, 0, sizeof(err));
    cfg.model_path = gemma4_path;
    CHECK(tripi_lora_model_create(&cfg, err, sizeof(err)) == NULL);
    CHECK(strstr(err, "unsupported architecture") != NULL);

    /* seq_len > 512 must fail closed cleanly */
    memset(err, 0, sizeof(err));
    cfg.model_path = valid_path;
    cfg.seq_len = 513;
    CHECK(tripi_lora_model_create(&cfg, err, sizeof(err)) == NULL);
    CHECK(strstr(err, "seq_len") != NULL);

    /* Tight RAM budget ceiling must fail closed cleanly BEFORE allocating */
    memset(err, 0, sizeof(err));
    cfg.seq_len = 16;
    cfg.max_ram_bytes = 1024ULL;
    CHECK(tripi_lora_model_create(&cfg, err, sizeof(err)) == NULL);
    CHECK(strstr(err, "RAM budget exceeded") != NULL);

    /* Target-module & layer-range parser edge checks */
    uint32_t mask = 0;
    CHECK(tripi_lora_parse_target_modules("q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
                                          &mask, err, sizeof(err)) == 0);
    CHECK(tripi_lora_parse_target_modules("bogus_proj", &mask, err, sizeof(err)) == -1);
    int32_t ls = -1, le = -1;
    CHECK(tripi_lora_parse_layer_range("all", &ls, &le, err, sizeof(err)) == 0 && ls == 0 && le == -1);
    CHECK(tripi_lora_parse_layer_range("1-3", &ls, &le, err, sizeof(err)) == 0 && ls == 1 && le == 3);
    CHECK(tripi_lora_parse_layer_range("5-2", &ls, &le, err, sizeof(err)) == -1);

    unlink(moe_path); unlink(gemma4_path); unlink(valid_path); rmdir(tmp_dir);
    printf("[PASS] test_phase5d_fail_closed_guards (MoE, Gemma4, seq_len>512, RAM cap)\n");
}

/* ============================================================================
 * 12. Codex Review S4-F10 / S4-F11 / S4-F12 Targeted Verification Tests
 * ============================================================================ */

static void build_synth_wide_norm_qwen35_gguf(const char *path, int32_t wide_dim, uint64_t seed) {
    /* 2-layer qwen35 Hybrid GDN + GQA with DK = wide_dim (>256) and HD = wide_dim (>256)
     * to verify pre-allocated norm backward scratch (S4-F11) without dynamic malloc! */
    const int32_t nl = 2, H = 32, NH = 1, NKV = 1, HD = wide_dim, FF = 32, V = 64;
    const int32_t q_dim = NH * HD, kv_dim = NKV * HD, rope_dim = 16;
    const int32_t NK = 1, NV = 1, DK = wide_dim, DV = 16, dconv = 2;
    const int32_t C = 2 * NK * DK + NV * DV, Z = NV * DV;
    uint64_t rng = seed;

    size_t max_elems = (size_t)(2 * q_dim) * (size_t)H;
    if ((size_t)C * (size_t)H > max_elems) max_elems = (size_t)C * (size_t)H;
    if ((size_t)V * (size_t)H > max_elems) max_elems = (size_t)V * (size_t)H;
    float *tmp = (float *)malloc(max_elems * sizeof(float));
    CHECK(tmp != NULL);

    SynthGguf g;
    sgguf_init(&g);
    sgguf_kv_str(&g, "general.architecture", "qwen35");
    sgguf_kv_u32(&g, "general.alignment", 32u);
    sgguf_kv_u32(&g, "qwen35.block_count", (uint32_t)nl);
    sgguf_kv_u32(&g, "qwen35.embedding_length", (uint32_t)H);
    sgguf_kv_u32(&g, "qwen35.attention.head_count", (uint32_t)NH);
    sgguf_kv_u32(&g, "qwen35.attention.head_count_kv", (uint32_t)NKV);
    sgguf_kv_u32(&g, "qwen35.attention.key_length", (uint32_t)HD);
    sgguf_kv_u32(&g, "qwen35.feed_forward_length", (uint32_t)FF);
    sgguf_kv_f32(&g, "qwen35.attention.layer_norm_rms_epsilon", 1e-6f);
    sgguf_kv_f32(&g, "qwen35.rope.freq_base", 1000000.0f);
    sgguf_kv_u32(&g, "qwen35.rope.dimension_count", (uint32_t)rope_dim);
    sgguf_kv_u32(&g, "qwen35.full_attention_interval", 2u);
    sgguf_kv_u32(&g, "qwen35.ssm.conv_kernel", (uint32_t)dconv);
    sgguf_kv_u32(&g, "qwen35.ssm.state_size", (uint32_t)DK);
    sgguf_kv_u32(&g, "qwen35.ssm.group_count", (uint32_t)NK);
    sgguf_kv_u32(&g, "qwen35.ssm.time_step_rank", (uint32_t)NV);
    sgguf_kv_u32(&g, "qwen35.ssm.inner_size", (uint32_t)(NV * DV));
    sgguf_add_tiny_vocab(&g, V);

    fill_rand_f32(tmp, (size_t)V * (size_t)H, &rng, 0.25f);
    sgguf_add_tensor(&g, "token_embd.weight", 2, (uint64_t)H, (uint64_t)V, 0, tmp);
    fill_rand_f32(tmp, (size_t)V * (size_t)H, &rng, 0.25f);
    sgguf_add_tensor(&g, "output.weight", 2, (uint64_t)H, (uint64_t)V, 0, tmp);
    fill_norm_f32(tmp, (size_t)H, &rng);
    sgguf_add_tensor(&g, "output_norm.weight", 1, (uint64_t)H, 1, 0, tmp);

    /* Layer 0: GDN with DK = wide_dim (> 256) */
    fill_norm_f32(tmp, (size_t)H, &rng);
    sgguf_add_tensor(&g, "blk.0.attn_norm.weight", 1, (uint64_t)H, 1, 0, tmp);
    fill_norm_f32(tmp, (size_t)H, &rng);
    sgguf_add_tensor(&g, "blk.0.post_attention_norm.weight", 1, (uint64_t)H, 1, 0, tmp);
    fill_rand_f32(tmp, (size_t)C * (size_t)H, &rng, 0.15f);
    sgguf_add_tensor(&g, "blk.0.attn_qkv.weight", 2, (uint64_t)H, (uint64_t)C, 0, tmp);
    fill_rand_f32(tmp, (size_t)Z * (size_t)H, &rng, 0.20f);
    sgguf_add_tensor(&g, "blk.0.attn_gate.weight", 2, (uint64_t)H, (uint64_t)Z, 0, tmp);
    fill_rand_f32(tmp, (size_t)NV * (size_t)H, &rng, 0.20f);
    sgguf_add_tensor(&g, "blk.0.ssm_alpha.weight", 2, (uint64_t)H, (uint64_t)NV, 0, tmp);
    fill_rand_f32(tmp, (size_t)NV * (size_t)H, &rng, 0.20f);
    sgguf_add_tensor(&g, "blk.0.ssm_beta.weight", 2, (uint64_t)H, (uint64_t)NV, 0, tmp);
    fill_rand_f32(tmp, (size_t)H * (size_t)Z, &rng, 0.20f);
    sgguf_add_tensor(&g, "blk.0.ssm_out.weight", 2, (uint64_t)Z, (uint64_t)H, 0, tmp);
    fill_rand_f32(tmp, (size_t)C * (size_t)dconv, &rng, 0.25f);
    sgguf_add_tensor(&g, "blk.0.ssm_conv1d.weight", 2, (uint64_t)dconv, (uint64_t)C, 0, tmp);
    tmp[0] = -0.5f;
    sgguf_add_tensor(&g, "blk.0.ssm_a", 1, (uint64_t)NV, 1, 0, tmp);
    tmp[0] = 0.1f;
    sgguf_add_tensor(&g, "blk.0.ssm_dt.bias", 1, (uint64_t)NV, 1, 0, tmp);
    fill_norm_f32(tmp, (size_t)DV, &rng);
    sgguf_add_tensor(&g, "blk.0.ssm_norm.weight", 1, (uint64_t)DV, 1, 0, tmp);
    fill_rand_f32(tmp, (size_t)FF * (size_t)H, &rng, 0.20f);
    sgguf_add_tensor(&g, "blk.0.ffn_gate.weight", 2, (uint64_t)H, (uint64_t)FF, 0, tmp);
    fill_rand_f32(tmp, (size_t)FF * (size_t)H, &rng, 0.20f);
    sgguf_add_tensor(&g, "blk.0.ffn_up.weight", 2, (uint64_t)H, (uint64_t)FF, 0, tmp);
    fill_rand_f32(tmp, (size_t)H * (size_t)FF, &rng, 0.20f);
    sgguf_add_tensor(&g, "blk.0.ffn_down.weight", 2, (uint64_t)FF, (uint64_t)H, 0, tmp);

    /* Layer 1: GQA with QK-norm and HD = wide_dim (> 256) */
    fill_norm_f32(tmp, (size_t)H, &rng);
    sgguf_add_tensor(&g, "blk.1.attn_norm.weight", 1, (uint64_t)H, 1, 0, tmp);
    fill_norm_f32(tmp, (size_t)H, &rng);
    sgguf_add_tensor(&g, "blk.1.post_attention_norm.weight", 1, (uint64_t)H, 1, 0, tmp);
    fill_norm_f32(tmp, (size_t)HD, &rng);
    sgguf_add_tensor(&g, "blk.1.attn_q_norm.weight", 1, (uint64_t)HD, 1, 0, tmp);
    fill_norm_f32(tmp, (size_t)HD, &rng);
    sgguf_add_tensor(&g, "blk.1.attn_k_norm.weight", 1, (uint64_t)HD, 1, 0, tmp);
    fill_rand_f32(tmp, (size_t)(2 * q_dim) * (size_t)H, &rng, 0.15f);
    sgguf_add_tensor(&g, "blk.1.attn_q.weight", 2, (uint64_t)H, (uint64_t)(2 * q_dim), 0, tmp);
    fill_rand_f32(tmp, (size_t)kv_dim * (size_t)H, &rng, 0.15f);
    sgguf_add_tensor(&g, "blk.1.attn_k.weight", 2, (uint64_t)H, (uint64_t)kv_dim, 0, tmp);
    fill_rand_f32(tmp, (size_t)kv_dim * (size_t)H, &rng, 0.15f);
    sgguf_add_tensor(&g, "blk.1.attn_v.weight", 2, (uint64_t)H, (uint64_t)kv_dim, 0, tmp);
    fill_rand_f32(tmp, (size_t)H * (size_t)q_dim, &rng, 0.15f);
    sgguf_add_tensor(&g, "blk.1.attn_output.weight", 2, (uint64_t)q_dim, (uint64_t)H, 0, tmp);
    fill_rand_f32(tmp, (size_t)FF * (size_t)H, &rng, 0.20f);
    sgguf_add_tensor(&g, "blk.1.ffn_gate.weight", 2, (uint64_t)H, (uint64_t)FF, 0, tmp);
    fill_rand_f32(tmp, (size_t)FF * (size_t)H, &rng, 0.20f);
    sgguf_add_tensor(&g, "blk.1.ffn_up.weight", 2, (uint64_t)H, (uint64_t)FF, 0, tmp);
    fill_rand_f32(tmp, (size_t)H * (size_t)FF, &rng, 0.20f);
    sgguf_add_tensor(&g, "blk.1.ffn_down.weight", 2, (uint64_t)FF, (uint64_t)H, 0, tmp);

    sgguf_write(&g, path);
    sgguf_free(&g);
    free(tmp);
}

static void test_codex_s4_lora_metadata_norm_io(void) {
    char tmp_dir[] = "/tmp/tripi_s4_fixes_XXXXXX";
    CHECK(mkdtemp(tmp_dir) != NULL);

    char err[512] = {0};

    /* 1. S4-F10: Reload SafeTensors WITHOUT sibling adapter_config.json preserves
     *    both non-default alpha (alpha != rank) AND use_rslora from __metadata__. */
    for (int mode = 0; mode < 2; mode++) {
        bool use_rs = (mode == 1);
        const int32_t K = 12, N = 12, r = 4, n_val = 4;
        float w_frozen[12 * 12];
        float x_val[4 * 12];
        uint64_t rng = 0x54F10000ULL + (uint64_t)mode;
        for (int i = 0; i < K * N; i++) w_frozen[i] = t_rand_sym(&rng, 0.3f);
        for (int i = 0; i < n_val * K; i++) x_val[i] = t_rand_sym(&rng, 0.7f);

        TriPiLoraTrainConfig cfg;
        tripi_lora_train_config_default(&cfg);
        cfg.layer_idx  = 1;
        cfg.slot       = TRIPI_LORA_Q;
        cfg.in_dim     = K;
        cfg.out_dim    = N;
        cfg.rank       = r;
        cfg.alpha      = 16.0f; /* 4x rank (std scale=4.0, rslora scale=8.0) */
        cfg.use_rslora = use_rs;
        cfg.batch_size = n_val;
        cfg.total_steps = 5;

        TriPiLoraTrainer *tr = tripi_lora_train_create(&cfg, w_frozen, err, sizeof(err));
        CHECK(tr != NULL);

        /* Non-zero B via one synthetic step so adapter contribution is non-trivial */
        float y_fwd[4 * 12], dy[4 * 12];
        CHECK(tripi_lora_train_forward(tr, x_val, n_val, y_fwd) == 0);
        for (int i = 0; i < n_val * N; i++) dy[i] = t_rand_sym(&rng, 0.5f);
        tripi_lora_train_zero_grad(tr);
        CHECK(tripi_lora_train_backward(tr, dy, n_val, NULL) == 0);
        TriPiLoraStepMetrics sm;
        CHECK(tripi_lora_train_step(tr, &sm) == 0);
        CHECK(tripi_lora_train_forward(tr, x_val, n_val, y_fwd) == 0);

        /* Save WITHOUT sibling adapter_config.json! */
        char st_path[320];
        snprintf(st_path, sizeof(st_path), "%s/meta_only_%d.safetensors", tmp_dir, mode);
        CHECK(tripi_lora_train_save_atomic(tr, st_path, false, err, sizeof(err)) == 0);

        TriPiLoraAdapter *ad = tripi_lora_open(st_path, 1.0f, 2, K, 0, err, sizeof(err));
        CHECK(ad != NULL);
        const TriPiLoraMatrix *lm = &tripi_lora_spec(ad)->layers[cfg.layer_idx].slot[cfg.slot];
        float y_infer[4 * 12], mid[16];
        compute_frozen_matmul(w_frozen, x_val, n_val, K, N, y_infer);
        tripi_lora_apply_f32(lm, x_val, n_val, y_infer, N, 0, mid);

        double max_diff = 0.0;
        for (int i = 0; i < n_val * N; i++) {
            double d = fabs((double)y_infer[i] - (double)y_fwd[i]);
            if (d > max_diff) max_diff = d;
        }
        CHECK(max_diff < 1e-5);
        tripi_lora_close(ad);

        /* Also verify tripi_lora_open_buffer(..., alpha_override=0, rslora=0) honors __metadata__ */
        uint8_t *st_buf = NULL;
        size_t st_len = 0;
        CHECK(tripi_lora_train_export_safetensors(tr, &st_buf, &st_len, err, sizeof(err)) == 0);
        TriPiLoraAdapter *ad_buf = tripi_lora_open_buffer(st_buf, st_len, 0.0f, 0, 1.0f, 2, K, 0, err, sizeof(err));
        CHECK(ad_buf != NULL);
        compute_frozen_matmul(w_frozen, x_val, n_val, K, N, y_infer);
        tripi_lora_apply_f32(&tripi_lora_spec(ad_buf)->layers[cfg.layer_idx].slot[cfg.slot],
                             x_val, n_val, y_infer, N, 0, mid);
        max_diff = 0.0;
        for (int i = 0; i < n_val * N; i++) {
            double d = fabs((double)y_infer[i] - (double)y_fwd[i]);
            if (d > max_diff) max_diff = d;
        }
        CHECK(max_diff < 1e-5);
        tripi_lora_close(ad_buf);
        free(st_buf);

        /* Verify sibling adapter_config.json still takes precedence over __metadata__ */
        if (mode == 0) {
            char cfg_path[320];
            snprintf(cfg_path, sizeof(cfg_path), "%s/adapter_config.json", tmp_dir);
            write_text_file(cfg_path, "{\"lora_alpha\": 32.0, \"use_rslora\": false}\n");
            TriPiLoraAdapter *ad_ovr = tripi_lora_open(st_path, 1.0f, 2, K, 0, err, sizeof(err));
            CHECK(ad_ovr != NULL);
            float y_base[4 * 12], y_ovr[4 * 12];
            compute_frozen_matmul(w_frozen, x_val, n_val, K, N, y_base);
            memcpy(y_ovr, y_base, sizeof(y_base));
            tripi_lora_apply_f32(&tripi_lora_spec(ad_ovr)->layers[cfg.layer_idx].slot[cfg.slot],
                                 x_val, n_val, y_ovr, N, 0, mid);
            /* Delta with alpha=32 should be exactly 2x delta with alpha=16 */
            double ratio_err = 0.0;
            for (int i = 0; i < n_val * N; i++) {
                double d_exp = 2.0 * ((double)y_fwd[i] - (double)y_base[i]);
                double d_got = (double)y_ovr[i] - (double)y_base[i];
                double e = fabs(d_exp - d_got);
                if (e > ratio_err) ratio_err = e;
            }
            CHECK(ratio_err < 1e-5);
            tripi_lora_close(ad_ovr);
            unlink(cfg_path);
        }

        unlink(st_path);
        tripi_lora_train_destroy(tr);
    }

    /* 2. S4-F11: Pre-allocated GDN L2-norm (DK=288 > 256) & GQA QK-norm (HD=288 > 256)
     *    backward scratch passes exact finite-difference gradcheck cleanly. */
    char wide_gguf[320];
    snprintf(wide_gguf, sizeof(wide_gguf), "%s/wide_norm_qwen35.gguf", tmp_dir);
    build_synth_wide_norm_qwen35_gguf(wide_gguf, 288, 0x54F11BEEFULL);

    TriPiLoraModelConfig mcfg;
    tripi_lora_model_config_default(&mcfg);
    mcfg.model_path = wide_gguf;
    CHECK(tripi_lora_parse_target_modules("q_proj,k_proj,v_proj,o_proj",
                                          &mcfg.target_slot_mask, err, sizeof(err)) == 0);
    mcfg.rank = 2;
    mcfg.alpha = 4.0f;
    mcfg.seq_len = 8;
    mcfg.gdn_chunk_size = 4;
    mcfg.n_threads = 2;

    TriPiLoraModelTrainer *mt = tripi_lora_model_create(&mcfg, err, sizeof(err));
    CHECK(mt != NULL);
    randomize_model_b(mt, 0x54F11C0DEULL);
    const int32_t wtoks[5] = { 6, 7, 8, 9, 2 };
    TriPiLoraModelGradCheckResult gc_wide;
    CHECK(tripi_lora_model_gradcheck(mt, wtoks, NULL, 5, 1e-6, 1e-3, 0, &gc_wide, err, sizeof(err)) == 0);
    CHECK(gc_wide.passed && gc_wide.max_rel_err < 1e-3);

    /* 3. S4-F12: ferror(fp) / I/O error check in tripi_lora_dataset_load_jsonl
     *    (opening a directory succeeds on Linux, then getline fails with EISDIR). */
    TriPiLoraDataset bad_ds;
    memset(err, 0, sizeof(err));
    CHECK(tripi_lora_dataset_load_jsonl(mt, tmp_dir, 8, true, &bad_ds, err, sizeof(err)) == -1);
    CHECK(strstr(err, "I/O error") != NULL);

    tripi_lora_model_destroy(mt);
    unlink(wide_gguf);
    rmdir(tmp_dir);
    printf("[PASS] test_codex_s4_lora_metadata_norm_io (S4-F10/F11/F12 wide_gc=%.2e)\n",
           gc_wide.max_rel_err);
}

/* ============================================================================
 * 13. M7 + B-E5: Exact Norm/Bias Element Counts, Overflow & Pre-Alloc RAM Cap
 * ============================================================================ */

/* Build a 1-layer dense Qwen3 GGUF with one targeted corruption mode:
 *   0: output_norm.weight wrong ne (H - 1)
 *   1: blk.0.attn_norm.weight wrong ne (H + 2)
 *   2: blk.0.ffn_norm.weight wrong ne (H - 2)
 *   3: blk.0.attn_q_norm.weight wrong ne (HD - 1)
 *   4: blk.0.attn_k_norm.weight wrong ne (HD + 1)
 *   5: blk.0.attn_q.bias wrong ne (q_dim - 1)
 *   6: blk.0.attn_output.bias wrong ne (H + 1)
 *   7: NH * HD int32 overflow in metadata (NH=65536, HD=65536)
 */
static void build_m7_bad_dense_gguf(const char *path, int mode) {
    const int32_t H = 32, NH = 4, NKV = 2, HD = 8, FF = 64, V = 64;
    const int32_t q_dim = NH * HD, kv_dim = NKV * HD;
    uint64_t rng = 0x4D370001ULL + (uint64_t)mode;
    float tmp[64 * 64];

    SynthGguf g;
    sgguf_init(&g);
    sgguf_kv_str(&g, "general.architecture", "qwen3");
    sgguf_kv_u32(&g, "general.alignment", 32u);
    sgguf_kv_u32(&g, "qwen3.block_count", 1u);
    sgguf_kv_u32(&g, "qwen3.embedding_length", (uint32_t)H);
    sgguf_kv_u32(&g, "qwen3.attention.head_count", (mode == 7) ? 65536u : (uint32_t)NH);
    sgguf_kv_u32(&g, "qwen3.attention.head_count_kv", (mode == 7) ? 65536u : (uint32_t)NKV);
    sgguf_kv_u32(&g, "qwen3.attention.key_length", (mode == 7) ? 65536u : (uint32_t)HD);
    sgguf_kv_u32(&g, "qwen3.feed_forward_length", (uint32_t)FF);
    sgguf_kv_f32(&g, "qwen3.attention.layer_norm_rms_epsilon", 1e-6f);
    sgguf_kv_f32(&g, "qwen3.rope.freq_base", 10000.0f);
    sgguf_kv_u32(&g, "qwen3.rope.dimension_count", (uint32_t)HD);
    sgguf_add_tiny_vocab(&g, V);

    fill_rand_f32(tmp, (size_t)V * (size_t)H, &rng, 0.2f);
    sgguf_add_tensor(&g, "token_embd.weight", 2, (uint64_t)H, (uint64_t)V, 0, tmp);
    sgguf_add_tensor(&g, "output.weight",     2, (uint64_t)H, (uint64_t)V, 0, tmp);

    fill_norm_f32(tmp, (size_t)(H + 4), &rng);
    sgguf_add_tensor(&g, "output_norm.weight", 1, (uint64_t)(mode == 0 ? H - 1 : H), 1, 0, tmp);
    sgguf_add_tensor(&g, "blk.0.attn_norm.weight", 1, (uint64_t)(mode == 1 ? H + 2 : H), 1, 0, tmp);
    sgguf_add_tensor(&g, "blk.0.ffn_norm.weight",  1, (uint64_t)(mode == 2 ? H - 2 : H), 1, 0, tmp);
    sgguf_add_tensor(&g, "blk.0.attn_q_norm.weight", 1, (uint64_t)(mode == 3 ? HD - 1 : HD), 1, 0, tmp);
    sgguf_add_tensor(&g, "blk.0.attn_k_norm.weight", 1, (uint64_t)(mode == 4 ? HD + 1 : HD), 1, 0, tmp);

    if (mode == 5) {
        sgguf_add_tensor(&g, "blk.0.attn_q.bias", 1, (uint64_t)(q_dim - 1), 1, 0, tmp);
    }
    if (mode == 6) {
        sgguf_add_tensor(&g, "blk.0.attn_output.bias", 1, (uint64_t)(H + 1), 1, 0, tmp);
    }

    fill_rand_f32(tmp, (size_t)q_dim * (size_t)H, &rng, 0.2f);
    sgguf_add_tensor(&g, "blk.0.attn_q.weight",      2, (uint64_t)H, (uint64_t)q_dim,  0, tmp);
    sgguf_add_tensor(&g, "blk.0.attn_k.weight",      2, (uint64_t)H, (uint64_t)kv_dim, 0, tmp);
    sgguf_add_tensor(&g, "blk.0.attn_v.weight",      2, (uint64_t)H, (uint64_t)kv_dim, 0, tmp);
    sgguf_add_tensor(&g, "blk.0.attn_output.weight", 2, (uint64_t)q_dim, (uint64_t)H,  0, tmp);
    sgguf_add_tensor(&g, "blk.0.ffn_gate.weight",    2, (uint64_t)H, (uint64_t)FF,     0, tmp);
    sgguf_add_tensor(&g, "blk.0.ffn_up.weight",      2, (uint64_t)H, (uint64_t)FF,     0, tmp);
    sgguf_add_tensor(&g, "blk.0.ffn_down.weight",    2, (uint64_t)FF, (uint64_t)H,     0, tmp);

    sgguf_write(&g, path);
    sgguf_free(&g);
}

static void test_m7_lora_tensor_ne_overflow_and_prealloc_budget(void) {
    char tmp_dir[] = "/tmp/tripi_m7_lora_XXXXXX";
    CHECK(mkdtemp(tmp_dir) != NULL);

    for (int mode = 0; mode < 8; mode++) {
        char gpath[320];
        snprintf(gpath, sizeof(gpath), "%s/bad_%d.gguf", tmp_dir, mode);
        build_m7_bad_dense_gguf(gpath, mode);

        char err[512] = {0};
        TriPiLoraModelConfig cfg;
        tripi_lora_model_config_default(&cfg);
        cfg.model_path = gpath;
        cfg.seq_len = 8;
        CHECK(tripi_lora_parse_target_modules("q_proj,k_proj,v_proj,o_proj",
                                              &cfg.target_slot_mask, err, sizeof(err)) == 0);
        TriPiLoraModelTrainer *mt = tripi_lora_model_create(&cfg, err, sizeof(err));
        CHECK(mt == NULL);
        CHECK(err[0] != '\0');
        unlink(gpath);
    }

    /* B-E5: Valid GGUF with tight ram_cap rejected strictly BEFORE allocating norms/layers */
    {
        char gpath[320];
        snprintf(gpath, sizeof(gpath), "%s/tight_cap.gguf", tmp_dir);
        build_synth_dense_gqa_gguf(gpath, "qwen3", 2, true, false, 0xBE5BEEF0ULL);
        char err[512] = {0};
        TriPiLoraModelConfig cfg;
        tripi_lora_model_config_default(&cfg);
        cfg.model_path = gpath;
        cfg.seq_len = 16;
        cfg.max_ram_bytes = 4096ULL;
        CHECK(tripi_lora_parse_target_modules("q_proj,o_proj",
                                              &cfg.target_slot_mask, err, sizeof(err)) == 0);
        CHECK(tripi_lora_model_create(&cfg, err, sizeof(err)) == NULL);
        CHECK(strstr(err, "RAM budget exceeded") != NULL);
        unlink(gpath);
    }

    rmdir(tmp_dir);
    printf("[PASS] test_m7_lora_tensor_ne_overflow_and_prealloc_budget (M7 + B-E5)\n");
}

int main(void) {
    printf("=== TriPi Wave 8 Track 4 + Phase 5D Unit Suite (T2 + X6) ===\n");
    test_lora_budget_enforcement();
    test_lora_finite_diff_gradcheck();
    test_lora_training_and_safetensors_reload();
    test_spec_study_7_methods();
    test_spec_tree_pruning();
    test_recall_utility_isolation_and_erasure();
    test_recall_utility_tsan_concurrency();
    test_t2_bottleneck_probe_dry_run();
    test_phase5d_dense_gqa_gradcheck_train_reload();
    test_phase5d_hybrid_gdn_chunked_bptt_gradcheck_train_reload();
    test_phase5d_fail_closed_guards();
    test_codex_s4_lora_metadata_norm_io();
    test_m7_lora_tensor_ne_overflow_and_prealloc_budget();
    printf("=== ALL T2+X6+P5D TESTS PASSED ===\n");
    return 0;
}
