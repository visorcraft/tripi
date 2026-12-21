#define _GNU_SOURCE
#include "tripi_moe_prune.h"
#include "tripi_spec_moe_mask.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_tests_run = 0;
static int g_tests_failed = 0;

#define CHECK(cond, fmt, ...) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __func__, __LINE__, ##__VA_ARGS__); \
        g_tests_failed++; \
        return; \
    } \
} while (0)

#define RUN_TEST(fn) do { \
    int before = g_tests_failed; \
    g_tests_run++; \
    fn(); \
    if (g_tests_failed == before) { \
        printf("  PASS %s\n", #fn); \
    } \
} while (0)

static void test_env_parsing_defaults_and_modes(void) {
    unsetenv("TRIPI_MOE_PRUNE");
    unsetenv("TRIPI_MOE_PRUNE_KEEP_K");
    unsetenv("TRIPI_MOE_PRUNE_MIN_WT");

    CHECK(tripi_moe_prune_mode_from_env() == TRIPI_MOE_PRUNE_OFF, "default must be OFF");
    TriPiMoePruneConfig cfg = tripi_moe_prune_config_from_env(8);
    CHECK(cfg.mode == TRIPI_MOE_PRUNE_OFF, "default config mode must be OFF");
    CHECK(cfg.keep_k == 4, "default keep_k for topk=8 must be 4, got %d", cfg.keep_k);
    CHECK(fabsf(cfg.min_wt_frac - 0.05f) < 1e-6f, "default min_wt_frac must be 0.05");

    setenv("TRIPI_MOE_PRUNE", "0", 1);
    CHECK(tripi_moe_prune_mode_from_env() == TRIPI_MOE_PRUNE_OFF, "0 must be OFF");
    setenv("TRIPI_MOE_PRUNE", "off", 1);
    CHECK(tripi_moe_prune_mode_from_env() == TRIPI_MOE_PRUNE_OFF, "off must be OFF");
    setenv("TRIPI_MOE_PRUNE", "SINGLETON", 1);
    CHECK(tripi_moe_prune_mode_from_env() == TRIPI_MOE_PRUNE_SINGLETON, "SINGLETON must parse");
    setenv("TRIPI_MOE_PRUNE", "SafeHighK", 1);
    CHECK(tripi_moe_prune_mode_from_env() == TRIPI_MOE_PRUNE_SAFEHIGHK, "SafeHighK must parse");

    setenv("TRIPI_MOE_PRUNE_KEEP_K", "2", 1);
    setenv("TRIPI_MOE_PRUNE_MIN_WT", "0.12", 1);
    cfg = tripi_moe_prune_config_from_env(8);
    CHECK(cfg.mode == TRIPI_MOE_PRUNE_SAFEHIGHK, "mode must be safehighk");
    CHECK(cfg.keep_k == 2, "keep_k must be 2, got %d", cfg.keep_k);
    CHECK(fabsf(cfg.min_wt_frac - 0.12f) < 1e-6f, "min_wt_frac must be 0.12, got %f", cfg.min_wt_frac);

    /* Invalid overrides must fall back safely without crashing */
    setenv("TRIPI_MOE_PRUNE_KEEP_K", "0", 1);
    setenv("TRIPI_MOE_PRUNE_MIN_WT", "1.5", 1);
    cfg = tripi_moe_prune_config_from_env(6);
    CHECK(cfg.keep_k == 3, "invalid KEEP_K=0 must fall back to 3, got %d", cfg.keep_k);
    CHECK(fabsf(cfg.min_wt_frac - 0.05f) < 1e-6f, "invalid MIN_WT=1.5 must fall back to 0.05");

    unsetenv("TRIPI_MOE_PRUNE");
    unsetenv("TRIPI_MOE_PRUNE_KEEP_K");
    unsetenv("TRIPI_MOE_PRUNE_MIN_WT");
}

static void test_mode_off_is_exact_noop(void) {
    int32_t ids[3 * 4] = {
        0, 1, 2, 3,
        4, 5, 6, 7,
        8, 9, 10, 11
    };
    float wts[3 * 4] = {
        0.50f, 0.30f, 0.15f, 0.05f,
        0.50f, 0.30f, 0.15f, 0.05f,
        0.50f, 0.30f, 0.15f, 0.05f
    };
    int32_t ids_ref[12];
    float   wts_ref[12];
    memcpy(ids_ref, ids, sizeof(ids));
    memcpy(wts_ref, wts, sizeof(wts));

    TriPiMoePruneConfig cfg = { TRIPI_MOE_PRUNE_OFF, 1, 0.50f, 1 };
    TriPiMoePruneStats st;
    int pruned = tripi_moe_prune(3, 4, 32, ids, wts, &cfg, &st);
    CHECK(pruned == 0, "OFF mode must prune 0, got %d", pruned);
    CHECK(st.unique_before == 12 && st.unique_after == 12 && st.entries_pruned == 0,
          "unexpected stats: before=%d after=%d pruned=%d",
          st.unique_before, st.unique_after, st.entries_pruned);
    CHECK(memcmp(ids, ids_ref, sizeof(ids)) == 0, "OFF mode modified ids");
    CHECK(memcmp(wts, wts_ref, sizeof(wts)) == 0, "OFF mode modified wts");
}

static void test_anchor_invariance_and_consensus_preservation(void) {
    /* Row 0 (anchor): experts {0, 1, 2, 3} with tiny tail weight on 3 - MUST NEVER BE MODIFIED!
     * Row 1 (draft):  experts {10, 2, 11, 3} - {2, 3} are consensus (in row 0 & row 1), {10, 11} singletons.
     * Row 2 (draft):  experts {12, 13, 14, 15} - all singletons, keep_k=2 -> prunes {14, 15}. */
    int32_t ids[3 * 4] = {
        0,  1,  2,  3,
        10, 2,  11, 3,
        12, 13, 14, 15
    };
    float wts[3 * 4] = {
        0.70f, 0.25f, 0.04f, 0.01f,
        0.40f, 0.35f, 0.20f, 0.05f,
        0.50f, 0.30f, 0.15f, 0.05f
    };
    int32_t row0_ids[4];
    float   row0_wts[4];
    memcpy(row0_ids, ids, 4 * sizeof(int32_t));
    memcpy(row0_wts, wts, 4 * sizeof(float));

    TriPiMoePruneConfig cfg = { TRIPI_MOE_PRUNE_SINGLETON, 2, 0.10f, 1 };
    TriPiMoePruneStats st;
    int pruned = tripi_moe_prune(3, 4, 32, ids, wts, &cfg, &st);

    /* Anchor row 0 must be 100% bit-exact untouched */
    CHECK(memcmp(ids, row0_ids, 4 * sizeof(int32_t)) == 0, "anchor row 0 ids modified!");
    CHECK(memcmp(wts, row0_wts, 4 * sizeof(float)) == 0, "anchor row 0 wts modified!");

    /* Row 1: 10 (rank 0, kept), 2 (consensus, kept), 11 (rank 2 >= keep_k, singleton -> PRUNED),
     * 3 (rank 3 & wt=0.05 < 0.10, BUT consensus -> MUST BE KEPT!). */
    CHECK(ids[4 + 0] == 10 && ids[4 + 1] == 2 && ids[4 + 2] == -1 && ids[4 + 3] == 3,
          "row 1 unexpected ids: %d %d %d %d", ids[4], ids[5], ids[6], ids[7]);
    CHECK(wts[4 + 2] == 0.0f, "pruned weight must be 0.0f");
    float sum1 = wts[4 + 0] + wts[4 + 1] + wts[4 + 3];
    CHECK(fabsf(sum1 - 1.0f) < 1e-5f, "row 1 renorm sum=%.6f", sum1);
    CHECK(fabsf(wts[4 + 0] - 0.50f) < 1e-5f, "row 1 wt[0] expected 0.50, got %.6f", wts[4 + 0]);

    /* Row 2: 12, 13 kept; 14, 15 pruned. Renorm [0.50, 0.30] -> [0.625, 0.375] */
    CHECK(ids[8 + 0] == 12 && ids[8 + 1] == 13 && ids[8 + 2] == -1 && ids[8 + 3] == -1,
          "row 2 unexpected ids: %d %d %d %d", ids[8], ids[9], ids[10], ids[11]);
    CHECK(wts[8 + 2] == 0.0f && wts[8 + 3] == 0.0f, "row 2 pruned weights must be 0");
    CHECK(fabsf(wts[8 + 0] - 0.625f) < 1e-5f && fabsf(wts[8 + 1] - 0.375f) < 1e-5f,
          "row 2 renorm mismatch: %.6f %.6f", wts[8 + 0], wts[8 + 1]);

    CHECK(pruned == 3, "expected 3 pruned entries, got %d", pruned);
    CHECK(st.unique_before == 10 && st.unique_after == 7 && st.entries_pruned == 3,
          "stats mismatch: before=%d after=%d pruned=%d",
          st.unique_before, st.unique_after, st.entries_pruned);
}

static void test_singleton_keeps_at_least_one_and_min_wt(void) {
    /* Row 1 has all singletons with tiny weights below min_wt_frac=0.90; must still keep rank 0! */
    int32_t ids[2 * 4] = {
        0, 1, 2, 3,
        4, 5, 6, 7
    };
    float wts[2 * 4] = {
        0.4f, 0.3f, 0.2f, 0.1f,
        0.10f, 0.45f, 0.25f, 0.20f /* intentionally unsorted: idx 1 (0.45) is highest weight */
    };
    TriPiMoePruneConfig cfg = { TRIPI_MOE_PRUNE_SINGLETON, 4, 0.90f, 1 };
    TriPiMoePruneStats st;
    int pruned = tripi_moe_prune(2, 4, 16, ids, wts, &cfg, &st);

    CHECK(pruned == 3, "expected 3 pruned on row 1, got %d", pruned);
    CHECK(ids[4 + 0] == -1 && ids[4 + 1] == 5 && ids[4 + 2] == -1 && ids[4 + 3] == -1,
          "must keep highest-weight expert 5: got %d %d %d %d", ids[4], ids[5], ids[6], ids[7]);
    CHECK(fabsf(wts[4 + 1] - 1.0f) < 1e-5f, "sole survivor must renorm to 1.0, got %.6f", wts[5]);
    CHECK(st.unique_before == 8 && st.unique_after == 5, "stats: %d -> %d", st.unique_before, st.unique_after);
}

static void test_safehighk_distance_decay_and_consensus(void) {
    /* topk=4, min_k(keep_k)=1, decay=1:
     *   t=0 (anchor): exact (4 kept)
     *   t=1: k(1) = max(1, 4 - 1) = 3
     *   t=2: k(2) = max(1, 4 - 2) = 2
     *   t=3: k(3) = max(1, 4 - 3) = 1 (plus consensus expert 0 at rank 3 MUST survive!)
     *   t=4: k(4) = max(1, 4 - 4) = 1 */
    int32_t ids[5 * 4] = {
        0,  1,  2,  3,
        10, 11, 12, 13,
        20, 21, 22, 23,
        30, 31, 32, 0,   /* expert 0 is consensus with row 0 */
        40, 41, 42, 43
    };
    float wts[5 * 4];
    for (int t = 0; t < 5; t++) {
        wts[t * 4 + 0] = 0.40f;
        wts[t * 4 + 1] = 0.30f;
        wts[t * 4 + 2] = 0.20f;
        wts[t * 4 + 3] = 0.10f;
    }

    TriPiMoePruneConfig cfg = { TRIPI_MOE_PRUNE_SAFEHIGHK, 1, 0.0f, 1 };
    TriPiMoePruneStats st;
    int pruned = tripi_moe_prune(5, 4, 64, ids, wts, &cfg, &st);

    /* Row 0 untouched */
    CHECK(ids[0] == 0 && ids[1] == 1 && ids[2] == 2 && ids[3] == 3, "row 0 modified");
    /* Row 1: keep 3, prune 1 */
    CHECK(ids[4] == 10 && ids[5] == 11 && ids[6] == 12 && ids[7] == -1, "row 1 mismatch");
    /* Row 2: keep 2, prune 2 */
    CHECK(ids[8] == 20 && ids[9] == 21 && ids[10] == -1 && ids[11] == -1, "row 2 mismatch");
    /* Row 3: k(3)=1 -> keep rank 0 (30) + consensus (0 at rank 3); prune 31, 32 */
    CHECK(ids[12] == 30 && ids[13] == -1 && ids[14] == -1 && ids[15] == 0,
          "row 3 mismatch: %d %d %d %d", ids[12], ids[13], ids[14], ids[15]);
    /* Row 4: k(4)=1 -> keep rank 0 (40); prune 41, 42, 43 */
    CHECK(ids[16] == 40 && ids[17] == -1 && ids[18] == -1 && ids[19] == -1, "row 4 mismatch");

    /* Verify every draft row renormalized to 1.0 */
    for (int t = 0; t < 5; t++) {
        float s = 0.0f;
        for (int k = 0; k < 4; k++) s += wts[t * 4 + k];
        CHECK(fabsf(s - 1.0f) < 1e-5f, "row %d weight sum=%.6f", t, s);
    }
    CHECK(pruned == 1 + 2 + 2 + 3, "expected 8 pruned, got %d", pruned);
    CHECK(st.unique_before == 19 && st.unique_after == 11 && st.entries_pruned == 8,
          "stats mismatch: before=%d after=%d pruned=%d",
          st.unique_before, st.unique_after, st.entries_pruned);
}

static void test_premasked_rows_and_strided_padding_preserved(void) {
    /* 4 rows, topk=4, physical row_stride=8 with canary values in cols [4..7].
     * First skip row 3 via tripi_spec_moe_skip_tail_strided (sets row 3 to -1),
     * also put a pre-masked -1 on row 1 col 2, then run tripi_moe_prune_strided. */
    const int n_rows = 4, topk = 4, stride = 8;
    int32_t ids[4 * 8];
    float   wts[4 * 8];
    for (int t = 0; t < n_rows; t++) {
        for (int c = 0; c < stride; c++) {
            ids[t * stride + c] = 0x55AA0000 + t * 16 + c;
            wts[t * stride + c] = -999.0f - (float)(t * 16 + c);
        }
    }
    int32_t init_ids[4][4] = {
        { 1, 2, 3, 4 },
        { 5, 6, -1, 7 },
        { 8, 9, 10, 11 },
        { 12, 13, 14, 15 }
    };
    float init_wts[4][4] = {
        { 0.4f, 0.3f, 0.2f, 0.1f },
        { 0.5f, 0.3f, 0.0f, 0.2f },
        { 0.4f, 0.3f, 0.2f, 0.1f },
        { 0.4f, 0.3f, 0.2f, 0.1f }
    };
    for (int t = 0; t < n_rows; t++) {
        for (int k = 0; k < topk; k++) {
            ids[t * stride + k] = init_ids[t][k];
            wts[t * stride + k] = init_wts[t][k];
        }
    }

    /* Skip tail row 3 via tripi_spec_moe_mask.h */
    CHECK(tripi_spec_moe_skip_tail_strided(n_rows, topk, stride, 3, ids, wts) == 3, "skip_tail failed");

    TriPiMoePruneConfig cfg = { TRIPI_MOE_PRUNE_SINGLETON, 2, 0.0f, 1 };
    TriPiMoePruneStats st;
    int pruned = tripi_moe_prune_strided(n_rows, topk, stride, 64, ids, wts, &cfg, &st);

    /* Row 1 had 3 valid entries {5, 6, 7}; keep_k=2 prunes 7.
     * Row 2 had 4 valid entries {8, 9, 10, 11}; keep_k=2 prunes 10, 11.
     * Row 3 was all -1; stays all -1 without NaN/crash. */
    CHECK(pruned == 3, "expected 3 pruned, got %d", pruned);
    CHECK(ids[1 * stride + 0] == 5 && ids[1 * stride + 1] == 6 &&
          ids[1 * stride + 2] == -1 && ids[1 * stride + 3] == -1, "row 1 mismatch");
    CHECK(ids[2 * stride + 0] == 8 && ids[2 * stride + 1] == 9 &&
          ids[2 * stride + 2] == -1 && ids[2 * stride + 3] == -1, "row 2 mismatch");
    for (int k = 0; k < topk; k++) {
        CHECK(ids[3 * stride + k] == -1 && wts[3 * stride + k] == 0.0f, "skipped row 3 corrupted");
    }

    /* Verify canary padding columns [topk .. stride) are 100% untouched */
    for (int t = 0; t < n_rows; t++) {
        for (int c = topk; c < stride; c++) {
            int32_t exp_id = 0x55AA0000 + t * 16 + c;
            float   exp_wt = -999.0f - (float)(t * 16 + c);
            CHECK(ids[t * stride + c] == exp_id, "padding id corrupted at t=%d c=%d", t, c);
            CHECK(wts[t * stride + c] == exp_wt, "padding wt corrupted at t=%d c=%d", t, c);
        }
    }
}

static void test_large_expert_count_heap_path(void) {
    /* Exercise n_experts = 1024 (> 512 stack threshold) to verify heap allocation & cleanup under LSan */
    int32_t ids[2 * 4] = { 100, 200, 300, 900, 900, 700, 800, 950 };
    float   wts[2 * 4] = { 0.4f, 0.3f, 0.2f, 0.1f, 0.4f, 0.3f, 0.2f, 0.1f };
    TriPiMoePruneConfig cfg = { TRIPI_MOE_PRUNE_SINGLETON, 2, 0.0f, 1 };
    TriPiMoePruneStats st;
    int pruned = tripi_moe_prune(2, 4, 1024, ids, wts, &cfg, &st);
    CHECK(pruned == 2, "expected 2 pruned, got %d", pruned);
    CHECK(ids[4] == 900 && ids[5] == 700 && ids[6] == -1 && ids[7] == -1, "large n_experts mismatch");
    CHECK(st.unique_before == 7 && st.unique_after == 5, "large stats mismatch");
}

int main(void) {
    printf("Running MoE pruning unit tests...\n");
    RUN_TEST(test_env_parsing_defaults_and_modes);
    RUN_TEST(test_mode_off_is_exact_noop);
    RUN_TEST(test_anchor_invariance_and_consensus_preservation);
    RUN_TEST(test_singleton_keeps_at_least_one_and_min_wt);
    RUN_TEST(test_safehighk_distance_decay_and_consensus);
    RUN_TEST(test_premasked_rows_and_strided_padding_preserved);
    RUN_TEST(test_large_expert_count_heap_path);

    if (g_tests_failed == 0) {
        printf("ALL PASS (%d/%d tests)\n", g_tests_run, g_tests_run);
        return 0;
    }
    fprintf(stderr, "FAILED (%d failures across %d tests)\n", g_tests_failed, g_tests_run);
    return 1;
}
