/*
 * Host unit test for lossless speculative MoE routing masking.
 */
#define _GNU_SOURCE
#include "tripi_spec_moe_mask.h"

#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, fmt, ...) do { \
    if (cond) { g_pass++; } \
    else { \
        fprintf(stderr, "FAIL %s:%d: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
        g_fail++; \
    } \
} while (0)

int main(void) {
    /* 1. Default environment must disable masking; explicit opt-in & force work */
    unsetenv("TRIPI_SPEC_MOE_MASK");
    CHECK(tripi_spec_moe_mask_enabled() == 0, "mask must default OFF");
    CHECK(tripi_spec_moe_mask_forced() == 0, "mask force must default OFF");
    setenv("TRIPI_SPEC_MOE_MASK", "1", 1);
    CHECK(tripi_spec_moe_mask_enabled() == 1, "TRIPI_SPEC_MOE_MASK=1 enables mask");
    CHECK(tripi_spec_moe_mask_forced() == 0, "TRIPI_SPEC_MOE_MASK=1 is not force");
    setenv("TRIPI_SPEC_MOE_MASK", "force", 1);
    CHECK(tripi_spec_moe_mask_enabled() == 1 && tripi_spec_moe_mask_forced() == 1,
          "TRIPI_SPEC_MOE_MASK=force enables mask+force");
    setenv("TRIPI_SPEC_MOE_MASK", "0", 1);
    CHECK(tripi_spec_moe_mask_enabled() == 0, "TRIPI_SPEC_MOE_MASK=0 disables mask");
    unsetenv("TRIPI_SPEC_MOE_MASK");

    /* 2. Confidence-based running-product prefix selection */
    float log_th = logf(0.10f);
    float hi_lp[4]  = { logf(0.98f), logf(0.97f), logf(0.95f), logf(0.92f) };
    float lo2_lp[4] = { logf(0.80f), logf(0.10f), logf(0.60f), logf(0.50f) };
    float lo3_lp[4] = { logf(0.95f), logf(0.80f), logf(0.10f), logf(0.60f) };
    float nan_lp[4] = { logf(0.80f), NAN,         logf(0.50f), logf(0.50f) };
    float pos_lp[4] = { logf(0.80f), 0.5f,        logf(0.50f), logf(0.50f) };
    CHECK(tripi_spec_moe_choose_keep_rows(hi_lp, 4, log_th) == 5, "high confidence must keep all 5 rows");
    CHECK(tripi_spec_moe_choose_keep_rows(lo2_lp, 4, log_th) == 2, "low confidence at j=2 must keep 2 rows");
    CHECK(tripi_spec_moe_choose_keep_rows(lo3_lp, 4, log_th) == 3, "low confidence at j=3 must keep 3 rows");
    CHECK(tripi_spec_moe_choose_keep_rows(NULL, 4, log_th) == 5, "missing confidence must keep all rows");
    CHECK(tripi_spec_moe_choose_keep_rows(nan_lp, 4, log_th) == 5, "NaN confidence must keep all rows");
    CHECK(tripi_spec_moe_choose_keep_rows(pos_lp, 4, log_th) == 5, "positive logp must keep all rows");

    /* 3. Packed strided masking reduces unique expert count cleanly */
    const int n = 5;
    const int topk = 2;
    const int n_experts = 16;
    int32_t ids[10] = { 1, 2,  3, 4,  5, 6,  7, 8,  9, 10 };
    float   wts[10] = { 0.6f, 0.4f,  0.7f, 0.3f,  0.5f, 0.5f,  0.8f, 0.2f,  0.9f, 0.1f };
    int before = tripi_spec_moe_unique_count(n, topk, ids, n_experts);
    CHECK(before == 10, "unmasked unique experts should be 10, got %d", before);

    int kept = tripi_spec_moe_mask_tail_strided(n, topk, topk, 2, ids, wts);
    CHECK(kept == 2, "kept rows should be 2, got %d", kept);
    CHECK(ids[0] == 1 && ids[1] == 2 && ids[2] == 3 && ids[3] == 4, "kept prefix rows unchanged");
    CHECK(ids[4] == 3 && ids[5] == 4 && ids[8] == 3 && ids[9] == 4, "masked tail reuses row keep-1");
    int after = tripi_spec_moe_unique_count(n, topk, ids, n_experts);
    CHECK(after == 4 && after < before, "masked unique experts should drop 10 -> 4, got %d", after);

    /* 4. GPT-OSS padded stride (row_stride = 16, topk = 4) must leave kept rows and padding untouched */
    enum { PAD_STRIDE = 16, GO_TOPK = 4, GO_ROWS = 5 };
    int32_t pad_ids[GO_ROWS][PAD_STRIDE];
    float   pad_wts[GO_ROWS][PAD_STRIDE];
    for (int t = 0; t < GO_ROWS; t++) {
        for (int c = 0; c < PAD_STRIDE; c++) {
            pad_ids[t][c] = (c < GO_TOPK) ? (t * 10 + c) : (77700 + t * 100 + c);
            pad_wts[t][c] = (c < GO_TOPK) ? (0.25f) : (-99.0f);
        }
    }
    int pad_kept = tripi_spec_moe_mask_tail_strided(GO_ROWS, GO_TOPK, PAD_STRIDE, 2,
                                                    &pad_ids[0][0], &pad_wts[0][0]);
    CHECK(pad_kept == 2, "padded strided mask kept rows == 2");
    bool pad_ok = true;
    for (int t = 0; t < GO_ROWS; t++) {
        for (int c = 0; c < PAD_STRIDE; c++) {
            if (c >= GO_TOPK) {
                if (pad_ids[t][c] != 77700 + t * 100 + c || pad_wts[t][c] != -99.0f) pad_ok = false;
            } else if (t < 2) {
                if (pad_ids[t][c] != t * 10 + c) pad_ok = false;
            } else {
                if (pad_ids[t][c] != 1 * 10 + c) pad_ok = false;
            }
        }
    }
    CHECK(pad_ok, "padded stride masking must preserve kept rows and sentinel padding");

    /* 5. Bounded exact-prefix survival check (never reads approximate tail rows) */
    int32_t toks[5] = { 11, 21, 22, 23, 24 };
    int32_t g_rej0[5] = { 99, 22, 23, 24, 0 }; /* first draft rejected -> no replay */
    int32_t g_rej1[5] = { 21, 99, 23, 24, 0 }; /* second draft rejected at last exact row -> no replay */
    int32_t g_surv[5] = { 21, 22, -1, -1, -1 }; /* exact prefix survived -> must replay even if tail is garbage */
    CHECK(tripi_spec_moe_prefix_survived(toks, g_rej0, 5, 2) == 0, "first-draft reject must not replay");
    CHECK(tripi_spec_moe_prefix_survived(toks, g_rej1, 5, 2) == 0, "last-exact reject must not replay");
    CHECK(tripi_spec_moe_prefix_survived(toks, g_surv, 5, 2) == 1, "surviving exact prefix must trigger replay");
    CHECK(tripi_spec_moe_prefix_survived(toks, g_surv, 5, 5) == 0, "full unmasked verify never replays");

    /* 6. Tail-row skipping (-1 / 0.0f) preserves kept rows and padding, drops unique experts */
    int32_t skip_ids[GO_ROWS][PAD_STRIDE];
    float   skip_wts[GO_ROWS][PAD_STRIDE];
    for (int t = 0; t < GO_ROWS; t++) {
        for (int c = 0; c < PAD_STRIDE; c++) {
            skip_ids[t][c] = (c < GO_TOPK) ? (t * 10 + c) : (88800 + t * 100 + c);
            skip_wts[t][c] = (c < GO_TOPK) ? (0.25f) : (-77.0f);
        }
    }
    int skip_before = tripi_spec_moe_unique_count_strided(GO_ROWS, GO_TOPK, PAD_STRIDE, &skip_ids[0][0], 128);
    CHECK(skip_before == 20, "unskipped unique experts should be 20, got %d", skip_before);
    CHECK(tripi_spec_moe_skip_tail_strided(GO_ROWS, GO_TOPK, PAD_STRIDE, 1, &skip_ids[0][0], &skip_wts[0][0]) == GO_ROWS,
          "keep_rows < 2 must be no-op");
    CHECK(tripi_spec_moe_skip_tail_strided(GO_ROWS, GO_TOPK, PAD_STRIDE, GO_ROWS, &skip_ids[0][0], &skip_wts[0][0]) == GO_ROWS,
          "keep_rows >= n_rows must be no-op");
    int skip_kept = tripi_spec_moe_skip_tail_strided(GO_ROWS, GO_TOPK, PAD_STRIDE, 2,
                                                     &skip_ids[0][0], &skip_wts[0][0]);
    CHECK(skip_kept == 2, "skip_tail kept rows == 2");
    bool skip_ok = true;
    for (int t = 0; t < GO_ROWS; t++) {
        for (int c = 0; c < PAD_STRIDE; c++) {
            if (c >= GO_TOPK) {
                if (skip_ids[t][c] != 88800 + t * 100 + c || skip_wts[t][c] != -77.0f) skip_ok = false;
            } else if (t < 2) {
                if (skip_ids[t][c] != t * 10 + c || skip_wts[t][c] != 0.25f) skip_ok = false;
            } else {
                if (skip_ids[t][c] != -1 || skip_wts[t][c] != 0.0f) skip_ok = false;
            }
        }
    }
    CHECK(skip_ok, "skip_tail must keep prefix, zero/neg1 tail, and preserve padding");
    int skip_after = tripi_spec_moe_unique_count_strided(GO_ROWS, GO_TOPK, PAD_STRIDE, &skip_ids[0][0], 128);
    CHECK(skip_after == 8, "skipped unique experts should drop 20 -> 8, got %d", skip_after);

    /* 7. Every rejection position through retained boundary & surviving prefix with invalid tail */
    {
        const int32_t dtoks[6] = { 10, 11, 12, 13, 14, 15 };
        for (int keep = 2; keep <= 5; keep++) {
            /* Reject at every exact index r in [0 .. keep - 1] -> must NOT replay */
            for (int r = 0; r < keep; r++) {
                int32_t g[6] = { 11, 12, 13, 14, 15, 16 };
                g[r] = 999; /* exact rejection at position r */
                /* Poison approximate tail outputs [keep .. 5] with invalid token IDs */
                for (int t = keep; t < 6; t++) g[t] = -999;
                CHECK(tripi_spec_moe_prefix_survived(dtoks, g, 6, keep) == 0,
                      "reject at r=%d with keep=%d must not replay", r, keep);
                CHECK(tripi_spec_greedy_accept(dtoks, g, 6) == r + 1,
                      "greedy accept at r=%d with keep=%d must be %d", r, keep, r + 1);
            }
            /* Survive entire exact prefix [0 .. keep - 1] even with invalid tail -> MUST replay */
            int32_t g_all[6] = { 11, 12, 13, 14, 15, 16 };
            for (int t = keep; t < 6; t++) g_all[t] = -12345;
            CHECK(tripi_spec_moe_prefix_survived(dtoks, g_all, 6, keep) == 1,
                  "surviving prefix keep=%d with invalid tail must trigger replay", keep);
        }
        /* No replay when keep == m_ver or keep < 2 */
        int32_t g_ok[6] = { 11, 12, 13, 14, 15, 16 };
        CHECK(tripi_spec_moe_prefix_survived(dtoks, g_ok, 6, 6) == 0, "keep == m_ver must not replay");
        CHECK(tripi_spec_moe_prefix_survived(dtoks, g_ok, 6, 1) == 0, "keep < 2 must not replay");
    }

    /* 8. Mutual exclusion between strict lossless masking and approximate pruning */
    CHECK(tripi_spec_moe_prune_allowed(0, 0, 0) == 1, "prune allowed when mask disabled and not active");
    CHECK(tripi_spec_moe_prune_allowed(2, 0, 0) == 0, "prune forbidden when spec_keep_rows active");
    CHECK(tripi_spec_moe_prune_allowed(0, 1, 0) == 0, "prune forbidden when mask_enabled");
    CHECK(tripi_spec_moe_prune_allowed(0, 0, 1) == 0, "prune forbidden on exact replay pass");
    CHECK(tripi_spec_moe_prune_allowed(3, 1, 1) == 0, "prune forbidden when all flags set");

    /* 9. Invalid confidence fallbacks (Inf, -Inf, NaN, >0, kd < 2, invalid threshold) */
    {
        float inf_lp[4] = { logf(0.8f), INFINITY, logf(0.5f), logf(0.5f) };
        float ninf_lp[4] = { logf(0.8f), -INFINITY, logf(0.5f), logf(0.5f) };
        CHECK(tripi_spec_moe_choose_keep_rows(inf_lp, 4, log_th) == 5, "+Inf logp must keep all");
        CHECK(tripi_spec_moe_choose_keep_rows(ninf_lp, 4, log_th) == 5, "-Inf logp must keep all");
        CHECK(tripi_spec_moe_choose_keep_rows(lo2_lp, 1, log_th) == 2, "kd < 2 must keep all");
        CHECK(tripi_spec_moe_choose_keep_rows(lo2_lp, 4, NAN) == 5, "NaN threshold must keep all");
    }

    /* 10. Economic replay gate (TriPiSpecMoeMaskEcon) */
    {
        /* 10a. Initial warmup hard cutoff (before C_full is observed): 3/4 replays -> reject */
        TriPiSpecMoeMaskEcon econ;
        tripi_spec_moe_mask_econ_init(&econ);
        CHECK(tripi_spec_moe_mask_econ_admit(&econ, 5) == 1, "fresh econ admits during warmup");
        tripi_spec_moe_mask_econ_observe_masked(&econ, 5, 40.0, 1, 100.0);
        tripi_spec_moe_mask_econ_observe_masked(&econ, 5, 40.0, 1, 100.0);
        tripi_spec_moe_mask_econ_observe_masked(&econ, 5, 40.0, 1, 100.0);
        CHECK(tripi_spec_moe_mask_econ_admit(&econ, 5) == 1, "under 4 attempts still admits in warmup");
        tripi_spec_moe_mask_econ_observe_masked(&econ, 5, 40.0, 0, 0.0);
        CHECK(tripi_spec_moe_mask_econ_admit(&econ, 5) == 0,
              "warmup cutoff rejects when attempts>=4 and replays*2 > attempts without C_full");

        /* 10b. Positive break-even savings: C_masked + p_replay * C_replay < C_full */
        TriPiSpecMoeMaskEcon econ_pos;
        tripi_spec_moe_mask_econ_init(&econ_pos);
        tripi_spec_moe_mask_econ_observe_full(&econ_pos, 5, 100.0);
        /* Even with 75% replay (>50%), if C_masked=15 and C_replay=100 -> 15 + 0.75*100 = 90 < 100 -> ADMIT */
        tripi_spec_moe_mask_econ_observe_masked(&econ_pos, 5, 15.0, 1, 100.0);
        tripi_spec_moe_mask_econ_observe_masked(&econ_pos, 5, 15.0, 1, 100.0);
        tripi_spec_moe_mask_econ_observe_masked(&econ_pos, 5, 15.0, 1, 100.0);
        tripi_spec_moe_mask_econ_observe_masked(&econ_pos, 5, 15.0, 0, 0.0);
        double exp_pos = tripi_spec_moe_mask_econ_expected_ms(&econ_pos, 5);
        CHECK(isfinite(exp_pos) && exp_pos < 100.0, "expected masked cost should be 90ms < 100ms, got %.2f", exp_pos);
        CHECK(tripi_spec_moe_mask_econ_admit(&econ_pos, 5) == 1,
              "break-even gate admits positive savings even when p_replay > 0.5");

        /* 10c. Negative break-even savings: C_masked + p_replay * C_replay >= C_full */
        TriPiSpecMoeMaskEcon econ_neg;
        tripi_spec_moe_mask_econ_init(&econ_neg);
        tripi_spec_moe_mask_econ_observe_full(&econ_neg, 5, 100.0);
        /* Even with 25% replay (<50%), if C_masked=80 and C_replay=100 -> 80 + 0.25*100 = 105 >= 100 -> REJECT */
        tripi_spec_moe_mask_econ_observe_masked(&econ_neg, 5, 80.0, 1, 100.0);
        tripi_spec_moe_mask_econ_observe_masked(&econ_neg, 5, 80.0, 0, 0.0);
        tripi_spec_moe_mask_econ_observe_masked(&econ_neg, 5, 80.0, 0, 0.0);
        tripi_spec_moe_mask_econ_observe_masked(&econ_neg, 5, 80.0, 0, 0.0);
        double exp_neg = tripi_spec_moe_mask_econ_expected_ms(&econ_neg, 5);
        CHECK(isfinite(exp_neg) && exp_neg >= 100.0, "expected masked cost should be 105ms >= 100ms, got %.2f", exp_neg);
        CHECK(tripi_spec_moe_mask_econ_admit(&econ_neg, 5) == 0,
              "break-even gate rejects negative savings even when p_replay < 0.5");
        /* Other width (m_ver=7) remains independent */
        CHECK(tripi_spec_moe_mask_econ_admit(&econ_neg, 7) == 1, "other width m_ver=7 remains independent");
        CHECK(tripi_spec_moe_mask_econ_admit(&econ_neg, 2) == 0, "m_ver < 3 ineligible");
    }

    /* 11. Experimental Qwen4 MTP margin calibration & telemetry helpers */
    {
        unsetenv("TRIPI_MTP_CONF_PROF");
        unsetenv("TRIPI_SPEC_MOE_MASK_MTP");
        CHECK(tripi_mtp_conf_prof_enabled() == 0, "TRIPI_MTP_CONF_PROF defaults OFF");
        CHECK(tripi_spec_moe_mask_mtp_enabled() == 0, "TRIPI_SPEC_MOE_MASK_MTP defaults OFF");
        setenv("TRIPI_MTP_CONF_PROF", "1", 1);
        setenv("TRIPI_SPEC_MOE_MASK_MTP", "1", 1);
        CHECK(tripi_mtp_conf_prof_enabled() == 1, "TRIPI_MTP_CONF_PROF=1 enables prof");
        CHECK(tripi_spec_moe_mask_mtp_enabled() == 1, "TRIPI_SPEC_MOE_MASK_MTP=1 enables MTP mask");
        unsetenv("TRIPI_MTP_CONF_PROF");
        unsetenv("TRIPI_SPEC_MOE_MASK_MTP");

        CHECK(tripi_mtp_conf_vocab_regime(151936, 151936) == TRIPI_MTP_VOCAB_FULL, "full vocab regime");
        CHECK(tripi_mtp_conf_vocab_regime(32768, 151936) == TRIPI_MTP_VOCAB_REDUCED, "reduced draft-vocab regime");
        CHECK(tripi_mtp_conf_margin_bin(NAN) == -1, "NaN margin invalid");
        CHECK(tripi_mtp_conf_margin_bin(-0.1f) == -1, "negative margin invalid");
        CHECK(tripi_mtp_conf_margin_bin(0.2f) == 0, "low margin bin 0");
        CHECK(tripi_mtp_conf_margin_bin(10.0f) == TRIPI_MTP_CONF_N_BINS - 1, "high margin top bin");

        TriPiMtpConfCalib calib;
        tripi_mtp_conf_calib_init(&calib);
        const float m_low[4]  = { 0.2f, 0.2f, 0.2f, 0.2f };
        const float m_high[4] = { 9.0f, 9.0f, 9.0f, 9.0f };
        const float m_nan[4]  = { 0.2f, NAN,  0.2f, 0.2f };

        /* Uncalibrated buckets must conservatively keep all rows */
        CHECK(tripi_mtp_conf_choose_keep_rows(&calib, TRIPI_MTP_VOCAB_FULL, 0, m_low, 4, log_th) == 5,
              "uncalibrated MTP must keep all rows");

        /* Populate FULL vocab regime only: low margin rejects, high margin accepts */
        for (int d = 0; d < 4; d++) {
            for (int i = 0; i < 16; i++) {
                tripi_mtp_conf_observe(&calib, TRIPI_MTP_VOCAB_FULL, d, 0.2f, 0);
                tripi_mtp_conf_observe(&calib, TRIPI_MTP_VOCAB_FULL, d, 9.0f, 1);
            }
        }
        /* Calibrated FULL vocab low margin -> truncates at keep_rows = 2 */
        CHECK(tripi_mtp_conf_choose_keep_rows(&calib, TRIPI_MTP_VOCAB_FULL, 0, m_low, 4, log_th) == 2,
              "calibrated FULL low margin must truncate to 2");
        /* Calibrated FULL vocab high margin -> keeps all 5 */
        CHECK(tripi_mtp_conf_choose_keep_rows(&calib, TRIPI_MTP_VOCAB_FULL, 0, m_high, 4, log_th) == 5,
              "calibrated FULL high margin must keep all 5");
        /* GPU head used -> always ineligible, keeps all 5 */
        CHECK(tripi_mtp_conf_choose_keep_rows(&calib, TRIPI_MTP_VOCAB_FULL, 1, m_low, 4, log_th) == 5,
              "GPU head must remain ineligible for MTP masking");
        /* NaN margin -> ineligible, keeps all 5 */
        CHECK(tripi_mtp_conf_choose_keep_rows(&calib, TRIPI_MTP_VOCAB_FULL, 0, m_nan, 4, log_th) == 5,
              "NaN margin must keep all 5");
        /* REDUCED draft-vocab regime was NOT calibrated -> must stay separate and keep all 5 */
        CHECK(tripi_mtp_conf_choose_keep_rows(&calib, TRIPI_MTP_VOCAB_REDUCED, 0, m_low, 4, log_th) == 5,
              "REDUCED vocab regime must remain separate from FULL calibration");
    }

    printf("test_spec_moe_mask_unit: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
