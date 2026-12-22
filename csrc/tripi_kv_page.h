#ifndef TRIPI_KV_PAGE_H
#define TRIPI_KV_PAGE_H

/*
 * TriPi KV-Page Scoring (Wave 7A/7B) — Stateless Min-Max KV-Page Extrema
 * Summarizer, Heuristic Box Scorer, Deterministic Top-K Selector, and
 * Shadow-Mode Diagnostics.
 *
 * MATHEMATICAL NOTE (see docs/KV_PAGE_SCORING.md §3.1):
 *   The coordinatewise box score sum_e max(q[e]*kmin[e], q[e]*kmax[e]) is a
 *   valid upper bound ONLY for the exact single query vector `q_vec` supplied
 *   to the scorer against enclosing page extrema (up to FP32 accumulation
 *   tolerance). After GQA query-head mean pooling (`tripi_kv_page_pool_query_gqa_m1`)
 *   and cross-KV-head summation, the resulting page score is strictly a
 *   HEURISTIC page-ranking function — NOT a per-query-head attention logit
 *   upper bound (opposing query heads in a GQA group can cancel in q_pool).
 *   Always validate sparse page selections via shadow-mode per-head retained
 *   softmax mass (`tripi_kv_page_measure_retained_mass`).
 *
 * Strictly internal, stateless, zero-dependency C11 library (no abort/exit,
 * no public ABI exports in Wave 7A/7B).
 */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define TRIPI_KV_PAGE_TOKENS         16u
#define TRIPI_KV_PAGE_OK              0
#define TRIPI_KV_PAGE_ERR_INVALID   (-1)
#define TRIPI_KV_PAGE_ERR_OOM       (-2)
#define TRIPI_KV_PAGE_ERR_NONFINITE (-3)
#define TRIPI_KV_PAGE_ERR_CORRUPT   (-4) /* inverted kmin > kmax or FP32 overflow */

/* Caller-owned metadata tag for one committed FP32 KV page summary:
 * page summary layout is [kmin[NKV * HD] | kmax[NKV * HD]] (stride = 2 * NKV * HD floats). */
typedef struct {
    uint32_t valid_tokens; /* 1..TRIPI_KV_PAGE_TOKENS (0 = invalid/empty) */
    uint32_t page_gen;     /* monotonic generation tag bound to committed KV page */
} TriPiKvPageMeta;

typedef struct {
    uint32_t n_full_pages;
    uint32_t n_pinned_unique;
    uint32_t n_selected;
    float    requested_budget;
    float    effective_selected_frac; /* n_selected / n_full_pages (0.0f if n_full_pages == 0) */
} TriPiKvPageSelectStats;

typedef struct {
    uint32_t n_heads;
    uint32_t seq_len;
    uint32_t n_selected_full_pages;
    uint32_t n_tail_tokens;
    float    min_mass;     /* minimum retained softmax probability mass across all NH heads */
    float    p5_mass;      /* 5th percentile retained softmax mass across NH heads */
    float    median_mass;  /* median retained softmax mass across NH heads */
    float    mean_mass;    /* arithmetic mean retained softmax mass across NH heads */
    uint32_t worst_head;   /* query head index achieving min_mass */
} TriPiKvPageRetainedMass;

typedef struct {
    uint32_t n_a;
    uint32_t n_b;
    uint32_t n_intersection;
    uint32_t n_union;
    float    jaccard;       /* |A ∩ B| / |A ∪ B| (1.0f if both empty) */
    float    recall_a_in_b; /* |A ∩ B| / |A| (1.0f if A is empty) */
} TriPiKvPageOverlapStats;

/* Build FP32 [NKV * HD] elementwise kmin/kmax for 1..16 native v2 KV rows.
 * Uses the exact dequantized values consumed by v2 attention (F16 or Q8_0).
 * Rejects non-finite inputs, invalid dims (HD == 0, HD % 32 != 0 for Q8_0, NKV == 0),
 * n_toks outside [1, 16], overlapping out_kmin == out_kmax, or integer overflow. */
int tripi_kv_page_summarize_f16(
    const uint16_t *k_rows_f16, uint32_t n_toks, uint32_t nkv, uint32_t hd,
    float *out_kmin_f32, float *out_kmax_f32);

int tripi_kv_page_summarize_q8_0(
    const uint8_t *k_rows_q8, uint32_t n_toks, uint32_t nkv, uint32_t hd,
    float *out_kmin_f32, float *out_kmax_f32);

/* Heuristic GQA head mean-pool for a single decode query q[NH, HD] -> q_pool[NKV * HD].
 * Explicitly approximate heuristic: NOT a per-query-head upper bound (see §3.1).
 * Rejects nh == 0 || nkv == 0 || hd == 0 || nh % nkv != 0, non-finite inputs,
 * integer overflow, or FP32 pooling accumulation overflow. */
int tripi_kv_page_pool_query_gqa_m1(
    const float *q_m1, uint32_t nh, uint32_t nkv, uint32_t hd, float *out_q_pool);

/* Score n_pages FP32 page summaries (each stride = 2 * nkv * hd floats: [kmin | kmax])
 * against q_vec[nkv * hd]. Validates finiteness of q_vec, kmin, kmax, ordering
 * kmin <= kmax (TRIPI_KV_PAGE_ERR_CORRUPT), and finite output scores.
 * Dispatches to branchless ARM64 NEON fast path on __aarch64__ with exact scalar tail
 * handling (or portable scalar reference via *_scalar). */
int tripi_kv_page_score_f32_scalar(
    const float *q_vec, const float *page_summaries_f32,
    uint32_t n_pages, uint32_t nkv, uint32_t hd, float *out_scores);

int tripi_kv_page_score_f32(
    const float *q_vec, const float *page_summaries_f32,
    uint32_t n_pages, uint32_t nkv, uint32_t hd, float *out_scores);

/* Deterministic top-K full-page selection (score desc, page_id asc), always retaining
 * the deduplicated union of [0 .. min(pin_sink, n_full)) and
 * [max(0, n_full - pin_recent) .. n_full).
 * Outputs strictly ascending full-page IDs; caller always attends the trailing partial
 * page [(seq_len / 16) * 16 .. seq_len) dense.
 * Rejects NaN/Inf scores, budget < 0.0f || budget > 1.0f || !isfinite(budget),
 * or insufficient out_cap. */
int tripi_kv_page_select_full(
    const float *scores, uint32_t n_full_pages, float budget,
    uint32_t pin_sink_pages, uint32_t pin_recent_pages,
    uint32_t *out_page_ids, uint32_t out_cap,
    TriPiKvPageSelectStats *out_stats);

/* Wave 7B shadow-mode diagnostic: compute per-query-head retained softmax probability
 * mass (min, p5, median, mean, worst_head) from precomputed dense logits[nh, seq_len]
 * over strictly ascending selected_full_pages + unconditionally dense trailing partial
 * page [(seq_len / 16) * 16 .. seq_len). */
int tripi_kv_page_measure_retained_mass_logits(
    const float *dense_logits, uint32_t nh, uint32_t seq_len,
    const uint32_t *selected_full_pages, uint32_t n_selected_full,
    float *out_per_head_mass_opt, TriPiKvPageRetainedMass *out_summary);

/* Wave 7B shadow-mode diagnostic: compute per-query-head retained softmax probability
 * mass directly from single-token decode query q_m1[nh, hd] and linear native v2 K cache
 * (kv_type: 0 = F16, 1 = Q8_0, rows [0 .. seq_len)). Uses O(1) memory in seq_len. */
int tripi_kv_page_measure_retained_mass(
    const float *q_m1, const void *k_cache, int kv_type,
    uint32_t seq_len, uint32_t nh, uint32_t nkv, uint32_t hd, float scale,
    const uint32_t *selected_full_pages, uint32_t n_selected_full,
    float *out_per_head_mass_opt, TriPiKvPageRetainedMass *out_summary);

/* Wave 7B cross-layer diagnostic: compute intersection, union, Jaccard similarity,
 * and recall between two strictly ascending full-page ID lists. */
int tripi_kv_page_overlap(
    const uint32_t *pages_a, uint32_t n_a,
    const uint32_t *pages_b, uint32_t n_b,
    TriPiKvPageOverlapStats *out_stats);

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_KV_PAGE_H */
