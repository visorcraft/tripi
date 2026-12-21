/*
 * tripi_moe_prune.h - Opt-in lossy streaming MoE draft-row pruning (DEFAULT OFF).
 *
 * Reduces unique NVMe expert loads during speculative verification bursts while
 * preserving exact anchor-row routing and cross-row consensus experts:
 *   - Anchor row t == 0 is NEVER modified (100% exact).
 *   - Any expert appearing in >= 2 rows (consensus) is NEVER pruned.
 *   - Mode `singleton`: on draft rows t >= 1, prune low-ranked tail experts
 *     (rank >= keep_k or weight < min_wt_frac * row_sum) that appear in only 1
 *     row, setting top_ids = -1 and top_wts = 0.0f, and renormalizing kept
 *     weights on row t (always keeping >= 1 expert on every non-empty row).
 *   - Mode `safehighk`: distance-decaying asymmetric draft routing keeping
 *     k(t) = max(min_k, topk - decay * t) on draft rows t >= 1 while always
 *     preserving consensus experts and exact anchor row 0, renormalizing kept
 *     weights.
 *   - Never reads or modifies padding columns [topk .. row_stride), and safely
 *     ignores pre-masked -1 entries (e.g., from tripi_spec_moe_mask.h).
 */
#ifndef TRIPI_MOE_PRUNE_H
#define TRIPI_MOE_PRUNE_H

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    TRIPI_MOE_PRUNE_OFF       = 0,
    TRIPI_MOE_PRUNE_SINGLETON = 1,
    TRIPI_MOE_PRUNE_SAFEHIGHK = 2,
} TriPiMoePruneMode;

typedef struct {
    TriPiMoePruneMode mode;
    int   keep_k;      /* singleton: keep top ranks < keep_k; safehighk: min_k floor (>= 1) */
    float min_wt_frac; /* singleton: prune singleton if wt < min_wt_frac * row_sum (0 disables) */
    int   decay;       /* safehighk: k(t) = max(min_k, topk - decay * t), default 1 */
} TriPiMoePruneConfig;

typedef struct {
    int unique_before;
    int unique_after;
    int entries_pruned;
} TriPiMoePruneStats;

static inline int tripi_moe_prune_streq_ci(const char *a, const char *b) {
    if (!a || !b) return 0;
    while (*a && *b) {
        unsigned char ca = (unsigned char)*a++;
        unsigned char cb = (unsigned char)*b++;
        if (ca >= 'A' && ca <= 'Z') ca = (unsigned char)(ca - 'A' + 'a');
        if (cb >= 'A' && cb <= 'Z') cb = (unsigned char)(cb - 'A' + 'a');
        if (ca != cb) return 0;
    }
    return (*a == '\0' && *b == '\0');
}

/* Parse TRIPI_MOE_PRUNE env var. Default OFF (0 / "off" / unset / unrecognized). */
static inline TriPiMoePruneMode tripi_moe_prune_mode_from_env(void) {
    const char *v = getenv("TRIPI_MOE_PRUNE");
    if (!v || !v[0]) return TRIPI_MOE_PRUNE_OFF;
    if (tripi_moe_prune_streq_ci(v, "singleton")) return TRIPI_MOE_PRUNE_SINGLETON;
    if (tripi_moe_prune_streq_ci(v, "safehighk")) return TRIPI_MOE_PRUNE_SAFEHIGHK;
    return TRIPI_MOE_PRUNE_OFF;
}

/* Build TriPiMoePruneConfig from environment variables:
 *   TRIPI_MOE_PRUNE        = 0 | off | singleton | safehighk (default off)
 *   TRIPI_MOE_PRUNE_KEEP_K = integer >= 1 (default max(1, topk / 2))
 *   TRIPI_MOE_PRUNE_MIN_WT = float in [0.0, 1.0) (default 0.05) */
static inline TriPiMoePruneConfig tripi_moe_prune_config_from_env(int topk) {
    TriPiMoePruneConfig cfg;
    cfg.mode = tripi_moe_prune_mode_from_env();
    cfg.keep_k = (topk > 1) ? (topk / 2) : 1;
    cfg.min_wt_frac = 0.05f;
    cfg.decay = 1;

    const char *vk = getenv("TRIPI_MOE_PRUNE_KEEP_K");
    if (vk && vk[0]) {
        char *end = NULL;
        long parsed = strtol(vk, &end, 10);
        if (end && end != vk && *end == '\0' && parsed >= 1 && parsed <= 1024) {
            cfg.keep_k = (int)parsed;
        }
    }
    if (topk > 0 && cfg.keep_k > topk) cfg.keep_k = topk;
    if (cfg.keep_k < 1) cfg.keep_k = 1;

    const char *vw = getenv("TRIPI_MOE_PRUNE_MIN_WT");
    if (vw && vw[0]) {
        char *end = NULL;
        float parsed = strtof(vw, &end);
        if (end && end != vw && *end == '\0' && isfinite(parsed) && parsed >= 0.0f && parsed < 1.0f) {
            cfg.min_wt_frac = parsed;
        }
    }
    return cfg;
}

static inline int tripi_moe_prune_unique_count_strided(
    int n_rows,
    int topk,
    int row_stride,
    const int32_t *ids,
    int n_experts
) {
    if (!ids || n_rows <= 0 || topk <= 0 || row_stride < topk || n_experts <= 0) return 0;
    int seen_words = (n_experts + 63) / 64;
    uint64_t seen_stack[16];
    uint64_t *seen = seen_stack;
    if (seen_words > 16) {
        seen = (uint64_t *)calloc((size_t)seen_words, sizeof(uint64_t));
        if (!seen) return 0;
    } else {
        memset(seen_stack, 0, (size_t)seen_words * sizeof(uint64_t));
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

/* Apply opt-in lossy MoE pruning on draft rows t >= 1 using explicit physical
 * row_stride >= topk. Padding columns [topk .. row_stride) are never read or
 * modified. Returns number of entries pruned (>= 0). */
static inline int tripi_moe_prune_strided(
    int n_rows,
    int topk,
    int row_stride,
    int n_experts,
    int32_t *top_ids,
    float *top_wts,
    const TriPiMoePruneConfig *cfg,
    TriPiMoePruneStats *stats_out
) {
    if (stats_out) {
        stats_out->unique_before = 0;
        stats_out->unique_after = 0;
        stats_out->entries_pruned = 0;
    }
    if (!top_ids || n_rows <= 0 || topk <= 0 || row_stride < topk || n_experts <= 0) {
        return 0;
    }

    int uniq_before = tripi_moe_prune_unique_count_strided(n_rows, topk, row_stride, top_ids, n_experts);
    if (stats_out) {
        stats_out->unique_before = uniq_before;
        stats_out->unique_after = uniq_before;
    }
    if (!cfg || cfg->mode == TRIPI_MOE_PRUNE_OFF || n_rows <= 1) {
        return 0;
    }

    /* Count distinct rows in which each expert appears (consensus iff count >= 2). */
    uint32_t row_cnt_stack[512];
    int32_t  last_row_stack[512];
    uint32_t *row_cnt = row_cnt_stack;
    int32_t  *last_row = last_row_stack;
    if (n_experts > 512) {
        row_cnt = (uint32_t *)calloc((size_t)n_experts, sizeof(uint32_t));
        last_row = (int32_t *)malloc((size_t)n_experts * sizeof(int32_t));
        if (!row_cnt || !last_row) {
            if (row_cnt != row_cnt_stack) free(row_cnt);
            if (last_row != last_row_stack) free(last_row);
            return 0;
        }
    } else {
        memset(row_cnt_stack, 0, (size_t)n_experts * sizeof(uint32_t));
    }
    for (int e = 0; e < n_experts; e++) last_row[e] = -1;

    for (int t = 0; t < n_rows; t++) {
        const int32_t *row = top_ids + (size_t)t * (size_t)row_stride;
        for (int k = 0; k < topk; k++) {
            int e = row[k];
            if (e < 0 || e >= n_experts) continue;
            if (last_row[e] != t) {
                last_row[e] = t;
                row_cnt[e]++;
            }
        }
    }

    int keep_k = cfg->keep_k;
    if (keep_k < 1) keep_k = 1;
    if (keep_k > topk) keep_k = topk;
    float min_wt_frac = (isfinite(cfg->min_wt_frac) && cfg->min_wt_frac > 0.0f && cfg->min_wt_frac < 1.0f)
        ? cfg->min_wt_frac : 0.0f;
    int decay = (cfg->decay >= 1) ? cfg->decay : 1;

    int order_stack[64];
    uint8_t prune_stack[64];
    int *order = order_stack;
    uint8_t *prune_flag = prune_stack;
    if (topk > 64) {
        order = (int *)malloc((size_t)topk * sizeof(int));
        prune_flag = (uint8_t *)malloc((size_t)topk * sizeof(uint8_t));
        if (!order || !prune_flag) {
            if (order != order_stack) free(order);
            if (prune_flag != prune_stack) free(prune_flag);
            if (row_cnt != row_cnt_stack) free(row_cnt);
            if (last_row != last_row_stack) free(last_row);
            return 0;
        }
    }

    int total_pruned = 0;

    /* Anchor row t == 0 is NEVER modified. Process draft rows t >= 1 only. */
    for (int t = 1; t < n_rows; t++) {
        int32_t *row = top_ids + (size_t)t * (size_t)row_stride;
        float   *wrow = top_wts ? (top_wts + (size_t)t * (size_t)row_stride) : NULL;

        /* Collect valid entries on row t and compute original weight sum. */
        int n_valid = 0;
        double orig_sum = 0.0;
        for (int k = 0; k < topk; k++) {
            prune_flag[k] = 0;
            int e = row[k];
            if (e < 0 || e >= n_experts) continue;
            order[n_valid++] = k;
            if (wrow) {
                float w = wrow[k];
                if (isfinite(w) && w > 0.0f) orig_sum += (double)w;
            }
        }
        if (n_valid <= 1) continue; /* Empty/pre-masked row or already single expert. */

        /* Insertion-sort valid indices by descending weight (ties preserve index order). */
        if (wrow) {
            for (int i = 1; i < n_valid; i++) {
                int idx = order[i];
                float wi = isfinite(wrow[idx]) ? wrow[idx] : -1e30f;
                int j = i - 1;
                while (j >= 0) {
                    int prev = order[j];
                    float wp = isfinite(wrow[prev]) ? wrow[prev] : -1e30f;
                    if (wp >= wi) break;
                    order[j + 1] = prev;
                    j--;
                }
                order[j + 1] = idx;
            }
        }

        int n_pruned_row = 0;
        if (cfg->mode == TRIPI_MOE_PRUNE_SINGLETON) {
            double wt_thresh = (wrow && orig_sum > 0.0 && min_wt_frac > 0.0f)
                ? ((double)min_wt_frac * orig_sum) : -1.0;
            for (int r = 0; r < n_valid; r++) {
                int k = order[r];
                int e = row[k];
                if (row_cnt[e] >= 2u) continue; /* Consensus expert: NEVER prune */
                int low_rank = (r >= keep_k);
                int low_wt = (wt_thresh > 0.0 && wrow && (double)wrow[k] < wt_thresh);
                if (low_rank || low_wt) {
                    prune_flag[k] = 1;
                    n_pruned_row++;
                }
            }
        } else if (cfg->mode == TRIPI_MOE_PRUNE_SAFEHIGHK) {
            int k_target = topk - decay * t;
            if (k_target < keep_k) k_target = keep_k;
            if (k_target < 1) k_target = 1;
            if (k_target > topk) k_target = topk;
            for (int r = k_target; r < n_valid; r++) {
                int k = order[r];
                int e = row[k];
                if (row_cnt[e] >= 2u) continue; /* Consensus expert: NEVER prune */
                prune_flag[k] = 1;
                n_pruned_row++;
            }
        }

        /* Hard invariant: always keep at least 1 expert on every non-empty row. */
        if (n_pruned_row >= n_valid) {
            prune_flag[order[0]] = 0;
            n_pruned_row--;
        }
        if (n_pruned_row <= 0) continue;

        double kept_sum = 0.0;
        for (int k = 0; k < topk; k++) {
            if (prune_flag[k]) {
                row[k] = -1;
                if (wrow) wrow[k] = 0.0f;
                total_pruned++;
            } else if (wrow) {
                int e = row[k];
                if (e >= 0 && e < n_experts && isfinite(wrow[k]) && wrow[k] > 0.0f) {
                    kept_sum += (double)wrow[k];
                }
            }
        }

        /* Renormalize kept weights on row t to preserve row weight sum (1.0 for normalized rows). */
        if (wrow && kept_sum > 0.0) {
            double scale = (orig_sum > 0.0) ? (orig_sum / kept_sum) : (1.0 / kept_sum);
            for (int k = 0; k < topk; k++) {
                int e = row[k];
                if (e >= 0 && e < n_experts && isfinite(wrow[k]) && wrow[k] > 0.0f) {
                    wrow[k] = (float)((double)wrow[k] * scale);
                }
            }
        }
    }

    if (order != order_stack) free(order);
    if (prune_flag != prune_stack) free(prune_flag);
    if (row_cnt != row_cnt_stack) free(row_cnt);
    if (last_row != last_row_stack) free(last_row);

    if (stats_out) {
        stats_out->unique_after = tripi_moe_prune_unique_count_strided(
            n_rows, topk, row_stride, top_ids, n_experts
        );
        stats_out->entries_pruned = total_pruned;
    }
    return total_pruned;
}

static inline int tripi_moe_prune(
    int n_rows,
    int topk,
    int n_experts,
    int32_t *top_ids,
    float *top_wts,
    const TriPiMoePruneConfig *cfg,
    TriPiMoePruneStats *stats_out
) {
    return tripi_moe_prune_strided(n_rows, topk, topk, n_experts, top_ids, top_wts, cfg, stats_out);
}

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_MOE_PRUNE_H */
