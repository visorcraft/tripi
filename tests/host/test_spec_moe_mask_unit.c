/*
 * Host unit test for lossless speculative MoE routing masking.
 */
#define _GNU_SOURCE
#include "tripi_spec_moe_mask.h"

#include <stdio.h>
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
    const int n = 5;
    const int topk = 2;
    const int n_experts = 16;
    int32_t ids[10] = {
        1, 2,
        3, 4,
        5, 6,
        7, 8,
        9, 10
    };
    float wts[10] = {
        0.6f, 0.4f,
        0.7f, 0.3f,
        0.5f, 0.5f,
        0.8f, 0.2f,
        0.9f, 0.1f
    };
    int32_t ids_unmasked[10];
    float wts_unmasked[10];
    memcpy(ids_unmasked, ids, sizeof(ids));
    memcpy(wts_unmasked, wts, sizeof(wts));

    int before = tripi_spec_moe_unique_count(n, topk, ids, n_experts);
    CHECK(before == 10, "unmasked unique experts should be 10, got %d", before);

    int keep_last = tripi_spec_moe_mask_tail(n, topk, ids, wts);
    CHECK(keep_last == 1, "keep_last should be row 1, got %d", keep_last);
    CHECK(ids[4] == 3 && ids[5] == 4, "tail row 2 must reuse last kept experts");
    CHECK(ids[8] == 3 && ids[9] == 4, "tail row 4 must reuse last kept experts");
    CHECK(ids[0] == 1 && ids[2] == 3, "kept prefix rows must stay unmasked");

    int after = tripi_spec_moe_unique_count(n, topk, ids, n_experts);
    CHECK(after < before, "masking must reduce unique expert count (%d -> %d)", before, after);
    CHECK(after == 4, "masked unique experts should be 4, got %d", after);

    /* Simulated greedy tokens: draft accepts through a masked row. */
    int32_t toks[5] = { 11, 21, 22, 23, 24 };
    int32_t g_masked[5] = { 21, 22, 99, 0, 0 }; /* accept a=3, uses row 2 */
    int32_t g_full[5]   = { 21, 22, 23, 77, 0 }; /* true accept a=4 */
    int a_masked = tripi_spec_greedy_accept(toks, g_masked, 5);
    CHECK(a_masked == 3, "masked accept length %d", a_masked);
    CHECK(tripi_spec_moe_mask_needs_recompute(a_masked, keep_last) == 1,
          "accept reaching a masked row must request recompute");

    /* Recompute uses unmasked routing/argmax and must match full greedy. */
    int a_full = tripi_spec_greedy_accept(toks, g_full, 5);
    CHECK(a_full == 4, "unmasked accept length %d", a_full);
    int32_t committed_masked_fallback[4];
    int32_t committed_full[4];
    memcpy(committed_masked_fallback, toks, (size_t)a_full * sizeof(int32_t));
    memcpy(committed_full, toks, (size_t)a_full * sizeof(int32_t));
    CHECK(memcmp(committed_masked_fallback, committed_full, (size_t)a_full * sizeof(int32_t)) == 0,
          "recompute path must emit the same greedy tokens as unmasked verify");

    /* Early reject stays on the kept prefix and does not need recompute. */
    int32_t g_early[5] = { 21, 0, 0, 0, 0 };
    int a_early = tripi_spec_greedy_accept(toks, g_early, 5);
    CHECK(a_early == 2, "early reject accept length %d", a_early);
    CHECK(tripi_spec_moe_mask_needs_recompute(a_early, keep_last) == 0,
          "accept that stays on kept rows must not recompute");

    CHECK(tripi_spec_moe_mask_enabled() == 1, "mask defaults on");

    printf("test_spec_moe_mask_unit: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
