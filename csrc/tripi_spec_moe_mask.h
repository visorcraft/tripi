/*
 * tripi_spec_moe_mask.h - Lossless speculative MoE routing mask for low-confidence
 * tail draft rows. Masked rows reuse the last kept row's expert IDs so unique-expert
 * loads drop. Replay ownership lives with the speculative generation caller above
 * the authoritative LM head: if the exact prefix survives, the caller restores state
 * and executes a full unmasked verification pass so output tokens stay exact.
 */
#ifndef TRIPI_SPEC_MOE_MASK_H
#define TRIPI_SPEC_MOE_MASK_H

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Opt-in by default (0 when unset/empty). Truthy: 1, t/T, y/Y, on/ON, force/FORCE. */
static inline int tripi_spec_moe_mask_enabled(void) {
    const char *v = getenv("TRIPI_SPEC_MOE_MASK");
    if (!v || !v[0]) return 0;
    if (v[0] == '1' || v[0] == 't' || v[0] == 'T' || v[0] == 'y' || v[0] == 'Y') return 1;
    if ((v[0] == 'o' || v[0] == 'O') && (v[1] == 'n' || v[1] == 'N') && v[2] == '\0') return 1;
    if ((v[0] == 'f' || v[0] == 'F') && (v[1] == 'o' || v[1] == 'O') &&
        (v[2] == 'r' || v[2] == 'R') && (v[3] == 'c' || v[3] == 'C') &&
        (v[4] == 'e' || v[4] == 'E') && v[5] == '\0') return 1;
    return 0;
}

/* True when TRIPI_SPEC_MOE_MASK=force (allows explicit benchmarking on resident MoE). */
static inline int tripi_spec_moe_mask_forced(void) {
    const char *v = getenv("TRIPI_SPEC_MOE_MASK");
    if (!v || !v[0]) return 0;
    if ((v[0] == 'f' || v[0] == 'F') && (v[1] == 'o' || v[1] == 'O') &&
        (v[2] == 'r' || v[2] == 'R') && (v[3] == 'c' || v[3] == 'C') &&
        (v[4] == 'e' || v[4] == 'E') && v[5] == '\0') return 1;
    return 0;
}

/* Log survival threshold for prefix truncation. Default prob threshold = 0.10. */
static inline float tripi_spec_moe_mask_log_threshold(void) {
    float p = 0.10f;
    const char *v = getenv("TRIPI_SPEC_MOE_MASK_THRESH");
    if (v && v[0]) {
        char *end = NULL;
        float parsed = strtof(v, &end);
        if (end && end != v && isfinite(parsed) && parsed > 1e-6f && parsed < 1.0f) {
            p = parsed;
        }
    }
    return logf(p);
}

/* Choose exact prefix row count keep_rows in [2, kd + 1] from draft log-probabilities.
 * draft_logp[0..kd-1] holds log(p_i) <= 0 for each drafted token i = 1..kd.
 * Returns m = kd + 1 (full exact verify) if confidence is missing, invalid, or stays
 * above log_threshold across all draft positions. */
static inline int tripi_spec_moe_choose_keep_rows(
    const float *draft_logp,
    int kd,
    float log_threshold
) {
    const int m = kd + 1;
    if (!draft_logp || kd < 2 || !isfinite(log_threshold)) return m;
    double log_survival = 0.0;
    for (int j = 1; j <= kd; j++) {
        float lp = draft_logp[j - 1];
        if (!isfinite(lp) || lp > 0.0f) return m;
        log_survival += (double)lp;
        if (j >= 2 && log_survival < (double)log_threshold) {
            return j;
        }
    }
    return m;
}

static inline int tripi_spec_moe_unique_count_strided(
    int n_rows,
    int topk,
    int row_stride,
    const int32_t *ids,
    int n_experts
) {
    if (!ids || n_rows <= 0 || topk <= 0 || row_stride < topk || n_experts <= 0) return 0;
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
    for (int t = 0; t < n_rows; t++) {
        const int32_t *row = ids + (size_t)t * (size_t)row_stride;
        for (int k = 0; k < topk; k++) {
            int e = row[k];
            if (e < 0 || e >= n_experts) continue;
            uint64_t bit = 1ULL << (e & 63);
            if (!(seen[e >> 6] & bit)) {
                seen[e >> 6] |= bit;
                ucnt++;
            }
        }
    }
    if (seen != seen_stack) free(seen);
    return ucnt;
}

static inline int tripi_spec_moe_unique_count(int n_rows, int topk, const int32_t *ids, int n_experts) {
    return tripi_spec_moe_unique_count_strided(n_rows, topk, topk, ids, n_experts);
}

/* Copy last kept row's topk experts (row keep_rows - 1) onto masked tail rows
 * [keep_rows .. n_rows - 1] using explicit physical row_stride >= topk.
 * Padding elements [topk .. row_stride) are never read or modified.
 * Returns effective keep_rows applied, or n_rows when no masking is applied. */
static inline int tripi_spec_moe_mask_tail_strided(
    int n_rows,
    int topk,
    int row_stride,
    int keep_rows,
    int32_t *top_ids,
    float *top_wts
) {
    if (!top_ids || n_rows <= 0) return (n_rows > 0) ? n_rows : 0;
    if (topk <= 0 || row_stride < topk || keep_rows < 2 || keep_rows >= n_rows) {
        return n_rows;
    }
    const int src = keep_rows - 1;
    const int32_t *src_ids = top_ids + (size_t)src * (size_t)row_stride;
    const float   *src_wts = top_wts ? (top_wts + (size_t)src * (size_t)row_stride) : NULL;
    for (int t = keep_rows; t < n_rows; t++) {
        memcpy(top_ids + (size_t)t * (size_t)row_stride,
               src_ids,
               (size_t)topk * sizeof(int32_t));
        if (src_wts) {
            memcpy(top_wts + (size_t)t * (size_t)row_stride,
                   src_wts,
                   (size_t)topk * sizeof(float));
        }
    }
    return keep_rows;
}

/* Skip masked tail rows [keep_rows .. n_rows - 1] by setting top_ids = -1 and
 * top_wts = 0.0f across [0 .. topk) using explicit physical row_stride >= topk.
 * Padding elements [topk .. row_stride) are never read or modified.
 * Unlike aliasing onto row keep_rows - 1, skipping avoids wasted FLOPs on
 * discarded tail rows and prevents artificial mc promotion on row keep_rows - 1.
 * Returns effective keep_rows applied, or n_rows when no skipping is applied. */
static inline int tripi_spec_moe_skip_tail_strided(
    int n_rows,
    int topk,
    int row_stride,
    int keep_rows,
    int32_t *top_ids,
    float *top_wts
) {
    if (!top_ids || n_rows <= 0) return (n_rows > 0) ? n_rows : 0;
    if (topk <= 0 || row_stride < topk || keep_rows < 2 || keep_rows >= n_rows) {
        return n_rows;
    }
    for (int t = keep_rows; t < n_rows; t++) {
        int32_t *dst_ids = top_ids + (size_t)t * (size_t)row_stride;
        float   *dst_wts = top_wts ? (top_wts + (size_t)t * (size_t)row_stride) : NULL;
        for (int k = 0; k < topk; k++) {
            dst_ids[k] = -1;
            if (dst_wts) dst_wts[k] = 0.0f;
        }
    }
    return keep_rows;
}

static inline int tripi_spec_greedy_accept(const int32_t *toks, const int32_t *g_ids, int m_ver) {
    int a = 1;
    if (!toks || !g_ids || m_ver <= 1) return a;
    while (a < m_ver && toks[a] == g_ids[a - 1]) a++;
    return a;
}

/* Bounded exact-prefix check: returns 1 iff masking was active (2 <= keep_rows < m_ver)
 * and every exact prediction in [0 .. keep_rows - 1] accepted its draft token, meaning
 * row keep_rows would be consumed and a full unmasked replay is required.
 * Never inspects approximate predictions at indices >= keep_rows. */
static inline int tripi_spec_moe_prefix_survived(
    const int32_t *toks,
    const int32_t *g_ids,
    int m_ver,
    int keep_rows
) {
    if (!toks || !g_ids || keep_rows < 2 || keep_rows >= m_ver) return 0;
    for (int i = 0; i < keep_rows; i++) {
        if (g_ids[i] != toks[i + 1]) return 0;
    }
    return 1;
}

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_SPEC_MOE_MASK_H */
