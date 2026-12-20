/*
 * tripi_spec_moe_mask.h - Lossless speculative MoE routing mask for low-confidence
 * tail draft rows. Masked rows reuse the last kept row's expert IDs so unique-expert
 * loads drop. If greedy accept reaches a masked row, the caller recomputes the
 * unmasked verify so output tokens stay exact.
 */
#ifndef TRIPI_SPEC_MOE_MASK_H
#define TRIPI_SPEC_MOE_MASK_H

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

static inline int tripi_spec_moe_mask_enabled(void) {
    const char *v = getenv("TRIPI_SPEC_MOE_MASK");
    if (!v || !v[0]) return 1;
    if (v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') return 0;
    if ((v[0] == 'o' || v[0] == 'O') && (v[1] == 'f' || v[1] == 'F')) return 0;
    return 1;
}

static inline int tripi_spec_moe_mask_keep_rows(int n_rows) {
    if (n_rows <= 2) return n_rows;
    return 2; /* keep current token + first draft; mask the low-confidence tail */
}

static inline int tripi_spec_moe_unique_count(int n_rows, int topk, const int32_t *ids, int n_experts) {
    if (!ids || n_rows <= 0 || topk <= 0 || n_experts <= 0) return 0;
    int seen_cap = (n_experts + 63) / 64;
    uint64_t seen_stack[16];
    uint64_t *seen = seen_stack;
    if (seen_cap > 16) {
        seen = (uint64_t *)calloc((size_t)seen_cap, sizeof(uint64_t));
        if (!seen) return 0;
    } else {
        memset(seen_stack, 0, sizeof(seen_stack));
    }
    int ucnt = 0;
    for (int i = 0; i < n_rows * topk; i++) {
        int e = ids[i];
        if (e < 0 || e >= n_experts) continue;
        uint64_t bit = 1ULL << (e & 63);
        if (!(seen[e >> 6] & bit)) {
            seen[e >> 6] |= bit;
            ucnt++;
        }
    }
    if (seen != seen_stack) free(seen);
    return ucnt;
}

/* Copy last kept row experts onto masked tail rows. Returns last kept row index,
 * or n_rows-1 when no mask is applied. */
static inline int tripi_spec_moe_mask_tail(
    int n_rows,
    int topk,
    int32_t *top_ids,
    float *top_wts
) {
    if (!top_ids || n_rows <= 2 || topk <= 0) return (n_rows > 0) ? (n_rows - 1) : -1;
    int keep = tripi_spec_moe_mask_keep_rows(n_rows);
    if (keep >= n_rows) return n_rows - 1;
    int src = keep - 1;
    for (int t = keep; t < n_rows; t++) {
        memcpy(top_ids + (size_t)t * (size_t)topk,
               top_ids + (size_t)src * (size_t)topk,
               (size_t)topk * sizeof(int32_t));
        if (top_wts) {
            memcpy(top_wts + (size_t)t * (size_t)topk,
                   top_wts + (size_t)src * (size_t)topk,
                   (size_t)topk * sizeof(float));
        }
    }
    return src;
}

static inline int tripi_spec_greedy_accept(const int32_t *toks, const int32_t *g_ids, int m_ver) {
    int a = 1;
    if (!toks || !g_ids || m_ver <= 1) return a;
    while (a < m_ver && toks[a] == g_ids[a - 1]) a++;
    return a;
}

/* True when greedy accept used an argmax from a masked row (row index a-1). */
static inline int tripi_spec_moe_mask_needs_recompute(int accept_a, int keep_last) {
    if (keep_last < 0) return 0;
    return (accept_a - 1) > keep_last;
}

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_SPEC_MOE_MASK_H */
