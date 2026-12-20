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

    printf("test_spec_moe_mask_unit: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
