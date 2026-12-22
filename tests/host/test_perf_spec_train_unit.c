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

int main(void) {
    printf("=== TriPi Wave 8 Track 4 Unit Suite (T2 + X6) ===\n");
    test_lora_budget_enforcement();
    test_lora_finite_diff_gradcheck();
    test_lora_training_and_safetensors_reload();
    test_spec_study_7_methods();
    test_spec_tree_pruning();
    test_recall_utility_isolation_and_erasure();
    test_recall_utility_tsan_concurrency();
    test_t2_bottleneck_probe_dry_run();
    printf("=== ALL T2+X6 TESTS PASSED ===\n");
    return 0;
}
