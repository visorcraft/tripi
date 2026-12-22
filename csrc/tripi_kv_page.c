/*
 * TriPi KV-Page Scoring (Wave 7A/7B) — Stateless Min-Max KV-Page Extrema Summarizer, Heuristic
 * Box Scorer (Scalar + ARM64 NEON), Deterministic Top-K Selector, and
 * Shadow-Mode Retained-Mass / Cross-Layer Overlap Diagnostics.
 *
 * Strictly internal C11 implementation: zero abort()/exit(), zero global
 * mutable state, overflow-checked dimensions, fail-closed on NaN/Inf/corrupt
 * extrema.
 */

#include "tripi_kv_page.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifdef __aarch64__
#include <arm_neon.h>
#endif

/* Checked size_t and uint32_t multiplications */
static inline bool kv_page_mul_size(size_t a, size_t b, size_t *out) {
    if (a != 0u && b > SIZE_MAX / a) return false;
    *out = a * b;
    return true;
}

static inline bool kv_page_mul_u32(uint32_t a, uint32_t b, uint32_t *out) {
    if (a != 0u && b > UINT32_MAX / a) return false;
    *out = a * b;
    return true;
}

/* Exact IEEE-754 binary16 -> binary32 conversion matching ARM64 __fp16 */
static inline float kv_page_f16_to_f32(uint16_t bits) {
#if defined(__aarch64__)
    __fp16 h;
    memcpy(&h, &bits, sizeof(h));
    return (float)h;
#else
    uint32_t sign = (uint32_t)(bits & 0x8000u) << 16;
    uint32_t exp  = (uint32_t)(bits >> 10) & 0x1Fu;
    uint32_t mant = (uint32_t)(bits & 0x03FFu);
    uint32_t out_bits;
    if (exp == 0u) {
        if (mant == 0u) {
            out_bits = sign;
        } else {
            uint32_t e = 127u - 14u;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1;
                e--;
            }
            mant &= 0x03FFu;
            out_bits = sign | (e << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        /* Preserve Inf (mant == 0) and emit canonical qNaN when mant != 0 */
        out_bits = sign | 0x7F800000u | (mant ? ((mant << 13) | 0x00400000u) : 0u);
    } else {
        out_bits = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &out_bits, sizeof(f));
    return f;
#endif
}

int tripi_kv_page_summarize_f16(
    const uint16_t *k_rows_f16, uint32_t n_toks, uint32_t nkv, uint32_t hd,
    float *out_kmin_f32, float *out_kmax_f32
) {
    if (!k_rows_f16 || !out_kmin_f32 || !out_kmax_f32 || out_kmin_f32 == out_kmax_f32) {
        return TRIPI_KV_PAGE_ERR_INVALID;
    }
    if (n_toks == 0u || n_toks > TRIPI_KV_PAGE_TOKENS || nkv == 0u || hd == 0u) {
        return TRIPI_KV_PAGE_ERR_INVALID;
    }
    uint32_t E32 = 0u;
    size_t E = 0u, total_elems = 0u, total_in_bytes = 0u, total_out_bytes = 0u;
    if (!kv_page_mul_u32(nkv, hd, &E32) ||
        !kv_page_mul_size((size_t)nkv, (size_t)hd, &E) ||
        !kv_page_mul_size((size_t)n_toks, E, &total_elems) ||
        !kv_page_mul_size(total_elems, sizeof(uint16_t), &total_in_bytes) ||
        !kv_page_mul_size(E, sizeof(float), &total_out_bytes)) {
        return TRIPI_KV_PAGE_ERR_INVALID;
    }
    (void)total_in_bytes;
    (void)total_out_bytes;

    /* Token 0 initializes extrema */
    for (size_t e = 0u; e < E; e++) {
        float v = kv_page_f16_to_f32(k_rows_f16[e]);
        if (!isfinite(v)) return TRIPI_KV_PAGE_ERR_NONFINITE;
        if (v == 0.0f) v = 0.0f;
        out_kmin_f32[e] = v;
        out_kmax_f32[e] = v;
    }

    /* Tokens 1..n_toks-1 widen extrema */
    for (uint32_t t = 1u; t < n_toks; t++) {
        const uint16_t *row = k_rows_f16 + (size_t)t * E;
        for (size_t e = 0u; e < E; e++) {
            float v = kv_page_f16_to_f32(row[e]);
            if (!isfinite(v)) return TRIPI_KV_PAGE_ERR_NONFINITE;
            if (v == 0.0f) v = 0.0f;
            if (v < out_kmin_f32[e]) out_kmin_f32[e] = v;
            if (v > out_kmax_f32[e]) out_kmax_f32[e] = v;
        }
    }
    return TRIPI_KV_PAGE_OK;
}

int tripi_kv_page_summarize_q8_0(
    const uint8_t *k_rows_q8, uint32_t n_toks, uint32_t nkv, uint32_t hd,
    float *out_kmin_f32, float *out_kmax_f32
) {
    if (!k_rows_q8 || !out_kmin_f32 || !out_kmax_f32 || out_kmin_f32 == out_kmax_f32) {
        return TRIPI_KV_PAGE_ERR_INVALID;
    }
    if (n_toks == 0u || n_toks > TRIPI_KV_PAGE_TOKENS ||
        nkv == 0u || hd == 0u || (hd % 32u) != 0u) {
        return TRIPI_KV_PAGE_ERR_INVALID;
    }
    uint32_t E32 = 0u;
    size_t E = 0u, blocks_per_row = 0u, row_bytes = 0u, total_bytes = 0u, out_bytes = 0u;
    const size_t nb_head = (size_t)(hd / 32u);
    if (!kv_page_mul_u32(nkv, hd, &E32) ||
        !kv_page_mul_size((size_t)nkv, (size_t)hd, &E) ||
        !kv_page_mul_size((size_t)nkv, nb_head, &blocks_per_row) ||
        !kv_page_mul_size(blocks_per_row, 34u, &row_bytes) ||
        !kv_page_mul_size((size_t)n_toks, row_bytes, &total_bytes) ||
        !kv_page_mul_size(E, sizeof(float), &out_bytes)) {
        return TRIPI_KV_PAGE_ERR_INVALID;
    }
    (void)total_bytes;
    (void)out_bytes;

    for (uint32_t t = 0u; t < n_toks; t++) {
        const uint8_t *blk = k_rows_q8 + (size_t)t * row_bytes;
        for (size_t b = 0u; b < blocks_per_row; b++, blk += 34u) {
            uint16_t dh_bits = 0u;
            memcpy(&dh_bits, blk, sizeof(dh_bits));
            float d = kv_page_f16_to_f32(dh_bits);
            if (!isfinite(d)) return TRIPI_KV_PAGE_ERR_NONFINITE;
            const int8_t *qs = (const int8_t *)(blk + 2u);
            const size_t base = b * 32u;
            if (t == 0u) {
                for (size_t i = 0u; i < 32u; i++) {
                    float v = (float)qs[i] * d;
                    if (!isfinite(v)) return TRIPI_KV_PAGE_ERR_CORRUPT;
                    if (v == 0.0f) v = 0.0f;
                    out_kmin_f32[base + i] = v;
                    out_kmax_f32[base + i] = v;
                }
            } else {
                for (size_t i = 0u; i < 32u; i++) {
                    float v = (float)qs[i] * d;
                    if (!isfinite(v)) return TRIPI_KV_PAGE_ERR_CORRUPT;
                    if (v == 0.0f) v = 0.0f;
                    if (v < out_kmin_f32[base + i]) out_kmin_f32[base + i] = v;
                    if (v > out_kmax_f32[base + i]) out_kmax_f32[base + i] = v;
                }
            }
        }
    }
    return TRIPI_KV_PAGE_OK;
}

int tripi_kv_page_pool_query_gqa_m1(
    const float *q_m1, uint32_t nh, uint32_t nkv, uint32_t hd, float *out_q_pool
) {
    if (!q_m1 || !out_q_pool) return TRIPI_KV_PAGE_ERR_INVALID;
    if (nh == 0u || nkv == 0u || hd == 0u || (nh % nkv) != 0u) {
        return TRIPI_KV_PAGE_ERR_INVALID;
    }
    uint32_t q32 = 0u, kv32 = 0u;
    size_t q_elems = 0u, kv_elems = 0u, q_bytes = 0u, kv_bytes = 0u;
    if (!kv_page_mul_u32(nh, hd, &q32) ||
        !kv_page_mul_u32(nkv, hd, &kv32) ||
        !kv_page_mul_size((size_t)nh, (size_t)hd, &q_elems) ||
        !kv_page_mul_size((size_t)nkv, (size_t)hd, &kv_elems) ||
        !kv_page_mul_size(q_elems, sizeof(float), &q_bytes) ||
        !kv_page_mul_size(kv_elems, sizeof(float), &kv_bytes)) {
        return TRIPI_KV_PAGE_ERR_INVALID;
    }
    (void)q_bytes;
    (void)kv_bytes;

    const uint32_t gqa = nh / nkv;
    const float inv_gqa = 1.0f / (float)gqa;

    for (uint32_t kvh = 0u; kvh < nkv; kvh++) {
        const size_t h0 = (size_t)kvh * (size_t)gqa;
        float *dst = out_q_pool + (size_t)kvh * (size_t)hd;
        for (uint32_t d = 0u; d < hd; d++) {
            float sum = 0.0f;
            for (uint32_t g = 0u; g < gqa; g++) {
                float qv = q_m1[(h0 + (size_t)g) * (size_t)hd + (size_t)d];
                if (!isfinite(qv)) return TRIPI_KV_PAGE_ERR_NONFINITE;
                sum += qv;
                if (!isfinite(sum)) return TRIPI_KV_PAGE_ERR_CORRUPT;
            }
            float pooled = sum * inv_gqa;
            if (!isfinite(pooled)) return TRIPI_KV_PAGE_ERR_CORRUPT;
            dst[d] = pooled;
        }
    }
    return TRIPI_KV_PAGE_OK;
}

static int kv_page_validate_score_dims(
    const float *q_vec, const float *page_summaries_f32,
    uint32_t n_pages, uint32_t nkv, uint32_t hd, float *out_scores,
    size_t *out_E, size_t *out_stride
) {
    if (!q_vec || nkv == 0u || hd == 0u) return TRIPI_KV_PAGE_ERR_INVALID;
    uint32_t E32 = 0u;
    size_t E = 0u, stride = 0u, total_sum_elems = 0u, total_sum_bytes = 0u;
    size_t q_bytes = 0u, out_bytes = 0u;
    if (!kv_page_mul_u32(nkv, hd, &E32) ||
        !kv_page_mul_size((size_t)nkv, (size_t)hd, &E) ||
        !kv_page_mul_size(E, 2u, &stride) ||
        !kv_page_mul_size(E, sizeof(float), &q_bytes) ||
        !kv_page_mul_size((size_t)n_pages, stride, &total_sum_elems) ||
        !kv_page_mul_size(total_sum_elems, sizeof(float), &total_sum_bytes) ||
        !kv_page_mul_size((size_t)n_pages, sizeof(float), &out_bytes)) {
        return TRIPI_KV_PAGE_ERR_INVALID;
    }
    (void)q_bytes;
    (void)total_sum_bytes;
    (void)out_bytes;

    if (n_pages > 0u && (!page_summaries_f32 || !out_scores)) {
        return TRIPI_KV_PAGE_ERR_INVALID;
    }
    for (size_t e = 0u; e < E; e++) {
        if (!isfinite(q_vec[e])) return TRIPI_KV_PAGE_ERR_NONFINITE;
    }
    *out_E = E;
    *out_stride = stride;
    return TRIPI_KV_PAGE_OK;
}

int tripi_kv_page_score_f32_scalar(
    const float *q_vec, const float *page_summaries_f32,
    uint32_t n_pages, uint32_t nkv, uint32_t hd, float *out_scores
) {
    size_t E = 0u, stride = 0u;
    int rc = kv_page_validate_score_dims(
        q_vec, page_summaries_f32, n_pages, nkv, hd, out_scores, &E, &stride);
    if (rc != TRIPI_KV_PAGE_OK) return rc;
    if (n_pages == 0u) return TRIPI_KV_PAGE_OK;

    for (uint32_t p = 0u; p < n_pages; p++) {
        const float *p_kmin = page_summaries_f32 + (size_t)p * stride;
        const float *p_kmax = p_kmin + E;
        float acc = 0.0f;
        for (size_t e = 0u; e < E; e++) {
            float kmin = p_kmin[e];
            float kmax = p_kmax[e];
            if (!isfinite(kmin) || !isfinite(kmax)) return TRIPI_KV_PAGE_ERR_NONFINITE;
            if (kmin > kmax) return TRIPI_KV_PAGE_ERR_CORRUPT;
            float q = q_vec[e];
            float k = (q < 0.0f) ? kmin : kmax;
            acc += q * k;
        }
        if (!isfinite(acc)) return TRIPI_KV_PAGE_ERR_CORRUPT;
        out_scores[p] = acc;
    }
    return TRIPI_KV_PAGE_OK;
}

int tripi_kv_page_score_f32(
    const float *q_vec, const float *page_summaries_f32,
    uint32_t n_pages, uint32_t nkv, uint32_t hd, float *out_scores
) {
#if defined(__aarch64__)
    size_t E = 0u, stride = 0u;
    int rc = kv_page_validate_score_dims(
        q_vec, page_summaries_f32, n_pages, nkv, hd, out_scores, &E, &stride);
    if (rc != TRIPI_KV_PAGE_OK) return rc;
    if (n_pages == 0u) return TRIPI_KV_PAGE_OK;

    uint32_t stack_mask[4096];
    uint32_t *q_neg_mask = stack_mask;
    if (E > 4096u) {
        q_neg_mask = (uint32_t *)malloc(E * sizeof(uint32_t));
        if (!q_neg_mask) return TRIPI_KV_PAGE_ERR_OOM;
    }
    for (size_t e = 0u; e < E; e++) {
        q_neg_mask[e] = (q_vec[e] < 0.0f) ? 0xFFFFFFFFu : 0u;
    }

    const uint32x4_t vexp_mask = vdupq_n_u32(0x7F800000u);
    int err = TRIPI_KV_PAGE_OK;

    for (uint32_t p = 0u; p < n_pages; p++) {
        const float *p_kmin = page_summaries_f32 + (size_t)p * stride;
        const float *p_kmax = p_kmin + E;
        float32x4_t acc0 = vdupq_n_f32(0.0f);
        float32x4_t acc1 = vdupq_n_f32(0.0f);
        uint32x4_t v_bad_nonfin = vdupq_n_u32(0u);
        uint32x4_t v_bad_inv    = vdupq_n_u32(0u);

        size_t e = 0u;
        for (; e + 8u <= E; e += 8u) {
            float32x4_t kmin0 = vld1q_f32(p_kmin + e);
            float32x4_t kmax0 = vld1q_f32(p_kmax + e);
            float32x4_t kmin1 = vld1q_f32(p_kmin + e + 4u);
            float32x4_t kmax1 = vld1q_f32(p_kmax + e + 4u);

            uint32x4_t nf0 = vorrq_u32(
                vceqq_u32(vandq_u32(vreinterpretq_u32_f32(kmin0), vexp_mask), vexp_mask),
                vceqq_u32(vandq_u32(vreinterpretq_u32_f32(kmax0), vexp_mask), vexp_mask));
            uint32x4_t nf1 = vorrq_u32(
                vceqq_u32(vandq_u32(vreinterpretq_u32_f32(kmin1), vexp_mask), vexp_mask),
                vceqq_u32(vandq_u32(vreinterpretq_u32_f32(kmax1), vexp_mask), vexp_mask));
            v_bad_nonfin = vorrq_u32(v_bad_nonfin, vorrq_u32(nf0, nf1));
            v_bad_inv    = vorrq_u32(v_bad_inv, vorrq_u32(vcgtq_f32(kmin0, kmax0), vcgtq_f32(kmin1, kmax1)));

            float32x4_t k0 = vbslq_f32(vld1q_u32(q_neg_mask + e),      kmin0, kmax0);
            float32x4_t k1 = vbslq_f32(vld1q_u32(q_neg_mask + e + 4u), kmin1, kmax1);
            acc0 = vfmaq_f32(acc0, vld1q_f32(q_vec + e),      k0);
            acc1 = vfmaq_f32(acc1, vld1q_f32(q_vec + e + 4u), k1);
        }

        if (vmaxvq_u32(v_bad_nonfin) != 0u) {
            err = TRIPI_KV_PAGE_ERR_NONFINITE;
            break;
        }
        if (vmaxvq_u32(v_bad_inv) != 0u) {
            err = TRIPI_KV_PAGE_ERR_CORRUPT;
            break;
        }

        float tail_acc = 0.0f;
        for (; e < E; e++) {
            float kmin = p_kmin[e];
            float kmax = p_kmax[e];
            if (!isfinite(kmin) || !isfinite(kmax)) {
                err = TRIPI_KV_PAGE_ERR_NONFINITE;
                break;
            }
            if (kmin > kmax) {
                err = TRIPI_KV_PAGE_ERR_CORRUPT;
                break;
            }
            float q = q_vec[e];
            float k = (q < 0.0f) ? kmin : kmax;
            tail_acc += q * k;
        }
        if (err != TRIPI_KV_PAGE_OK) break;

        float score = vaddvq_f32(vaddq_f32(acc0, acc1)) + tail_acc;
        if (!isfinite(score)) {
            err = TRIPI_KV_PAGE_ERR_CORRUPT;
            break;
        }
        out_scores[p] = score;
    }

    if (q_neg_mask != stack_mask) free(q_neg_mask);
    return err;
#else
    return tripi_kv_page_score_f32_scalar(
        q_vec, page_summaries_f32, n_pages, nkv, hd, out_scores);
#endif
}

typedef struct {
    float    score;
    uint32_t page_id;
} KvPageHeapItem;

/* Returns true iff `a` ranks strictly ahead of `b` under (score desc, page_id asc). */
static inline bool kv_page_rank_better(KvPageHeapItem a, KvPageHeapItem b) {
    if (a.score > b.score) return true;
    if (a.score < b.score) return false;
    return a.page_id < b.page_id;
}

/* Sift down in a worst-at-root min-heap (parent is worse than both children). */
static void kv_page_heap_sift_down(KvPageHeapItem *heap, uint32_t n, uint32_t idx) {
    for (;;) {
        uint32_t left = idx * 2u + 1u;
        if (left >= n) break;
        uint32_t right = left + 1u;
        uint32_t worst = left;
        if (right < n && kv_page_rank_better(heap[left], heap[right])) {
            worst = right;
        }
        if (!kv_page_rank_better(heap[idx], heap[worst])) break;
        KvPageHeapItem tmp = heap[idx];
        heap[idx] = heap[worst];
        heap[worst] = tmp;
        idx = worst;
    }
}

/* In-place deterministic ascending heapsort on uint32_t[n] (zero extra allocations). */
static void kv_page_sort_u32_asc(uint32_t *arr, uint32_t n) {
    if (n <= 1u) return;
    /* Build max-heap */
    for (uint32_t i = n / 2u; i > 0u; i--) {
        uint32_t idx = i - 1u;
        for (;;) {
            uint32_t left = idx * 2u + 1u;
            if (left >= n) break;
            uint32_t right = left + 1u;
            uint32_t largest = (right < n && arr[right] > arr[left]) ? right : left;
            if (arr[idx] >= arr[largest]) break;
            uint32_t tmp = arr[idx];
            arr[idx] = arr[largest];
            arr[largest] = tmp;
            idx = largest;
        }
    }
    /* Extract max */
    for (uint32_t end = n - 1u; end > 0u; end--) {
        uint32_t tmp = arr[0];
        arr[0] = arr[end];
        arr[end] = tmp;
        uint32_t idx = 0u;
        for (;;) {
            uint32_t left = idx * 2u + 1u;
            if (left >= end) break;
            uint32_t right = left + 1u;
            uint32_t largest = (right < end && arr[right] > arr[left]) ? right : left;
            if (arr[idx] >= arr[largest]) break;
            uint32_t t2 = arr[idx];
            arr[idx] = arr[largest];
            arr[largest] = t2;
            idx = largest;
        }
    }
}

int tripi_kv_page_select_full(
    const float *scores, uint32_t n_full_pages, float budget,
    uint32_t pin_sink_pages, uint32_t pin_recent_pages,
    uint32_t *out_page_ids, uint32_t out_cap,
    TriPiKvPageSelectStats *out_stats
) {
    if (!isfinite(budget) || budget < 0.0f || budget > 1.0f) {
        return TRIPI_KV_PAGE_ERR_INVALID;
    }
    if (n_full_pages == 0u) {
        if (out_stats) {
            out_stats->n_full_pages = 0u;
            out_stats->n_pinned_unique = 0u;
            out_stats->n_selected = 0u;
            out_stats->requested_budget = budget;
            out_stats->effective_selected_frac = 0.0f;
        }
        return TRIPI_KV_PAGE_OK;
    }
    if (!scores) return TRIPI_KV_PAGE_ERR_INVALID;

    /* Validate all scores fail-closed before any short-circuit. */
    for (uint32_t p = 0u; p < n_full_pages; p++) {
        if (!isfinite(scores[p])) return TRIPI_KV_PAGE_ERR_NONFINITE;
    }

    const uint32_t sink_end = (pin_sink_pages < n_full_pages) ? pin_sink_pages : n_full_pages;
    const uint32_t recent_beg = (pin_recent_pages < n_full_pages) ? (n_full_pages - pin_recent_pages) : 0u;
    const uint32_t n_pinned_unique = (sink_end >= recent_beg)
        ? n_full_pages
        : (sink_end + (n_full_pages - recent_beg));

    uint32_t k_target = 0u;
    if (budget >= 1.0f) {
        k_target = n_full_pages;
    } else if (budget > 0.0f) {
        if (n_full_pages <= 16777216u) {
            /* FP32 n_full_pages is exact; avoids (double)0.20f * 100.0 -> 20.0000003 -> 21. */
            float c = ceilf(budget * (float)n_full_pages);
            k_target = (c >= (float)n_full_pages) ? n_full_pages : (uint32_t)c;
        } else {
            double c = ceil((double)budget * (double)n_full_pages);
            k_target = (c >= (double)n_full_pages) ? n_full_pages : (uint32_t)c;
        }
    }

    uint32_t n_selected = (k_target > n_pinned_unique) ? k_target : n_pinned_unique;
    if (n_selected > n_full_pages) n_selected = n_full_pages;

    if (n_selected > 0u && (!out_page_ids || out_cap < n_selected)) {
        return TRIPI_KV_PAGE_ERR_INVALID;
    }

    const uint32_t k_extra = n_selected - n_pinned_unique;
    uint32_t out_pos = 0u;

    if (n_selected == n_full_pages) {
        for (uint32_t p = 0u; p < n_full_pages; p++) out_page_ids[out_pos++] = p;
    } else if (k_extra == 0u) {
        for (uint32_t p = 0u; p < sink_end; p++) out_page_ids[out_pos++] = p;
        for (uint32_t p = recent_beg; p < n_full_pages; p++) out_page_ids[out_pos++] = p;
    } else {
        /* 0 < k_extra < n_unpinned: select top k_extra from [sink_end .. recent_beg) */
        KvPageHeapItem stack_heap[2048];
        KvPageHeapItem *heap = stack_heap;
        if (k_extra > 2048u) {
            heap = (KvPageHeapItem *)malloc((size_t)k_extra * sizeof(KvPageHeapItem));
            if (!heap) return TRIPI_KV_PAGE_ERR_OOM;
        }

        for (uint32_t i = 0u; i < k_extra; i++) {
            uint32_t pid = sink_end + i;
            heap[i].score = scores[pid];
            heap[i].page_id = pid;
        }
        for (uint32_t i = k_extra / 2u; i > 0u; i--) {
            kv_page_heap_sift_down(heap, k_extra, i - 1u);
        }
        for (uint32_t pid = sink_end + k_extra; pid < recent_beg; pid++) {
            KvPageHeapItem cand = { scores[pid], pid };
            if (kv_page_rank_better(cand, heap[0])) {
                heap[0] = cand;
                kv_page_heap_sift_down(heap, k_extra, 0u);
            }
        }

        for (uint32_t p = 0u; p < sink_end; p++) out_page_ids[out_pos++] = p;
        uint32_t mid_beg = out_pos;
        for (uint32_t i = 0u; i < k_extra; i++) out_page_ids[out_pos++] = heap[i].page_id;
        kv_page_sort_u32_asc(out_page_ids + mid_beg, k_extra);
        for (uint32_t p = recent_beg; p < n_full_pages; p++) out_page_ids[out_pos++] = p;

        if (heap != stack_heap) free(heap);
    }

    if (out_stats) {
        out_stats->n_full_pages = n_full_pages;
        out_stats->n_pinned_unique = n_pinned_unique;
        out_stats->n_selected = n_selected;
        out_stats->requested_budget = budget;
        out_stats->effective_selected_frac = (float)n_selected / (float)n_full_pages;
    }
    return TRIPI_KV_PAGE_OK;
}

static void kv_page_sort_f32_asc(float *arr, uint32_t n) {
    if (n <= 1u) return;
    for (uint32_t i = n / 2u; i > 0u; i--) {
        uint32_t idx = i - 1u;
        for (;;) {
            uint32_t left = idx * 2u + 1u;
            if (left >= n) break;
            uint32_t right = left + 1u;
            uint32_t largest = (right < n && arr[right] > arr[left]) ? right : left;
            if (arr[idx] >= arr[largest]) break;
            float tmp = arr[idx];
            arr[idx] = arr[largest];
            arr[largest] = tmp;
            idx = largest;
        }
    }
    for (uint32_t end = n - 1u; end > 0u; end--) {
        float tmp = arr[0];
        arr[0] = arr[end];
        arr[end] = tmp;
        uint32_t idx = 0u;
        for (;;) {
            uint32_t left = idx * 2u + 1u;
            if (left >= end) break;
            uint32_t right = left + 1u;
            uint32_t largest = (right < end && arr[right] > arr[left]) ? right : left;
            if (arr[idx] >= arr[largest]) break;
            float t2 = arr[idx];
            arr[idx] = arr[largest];
            arr[largest] = t2;
            idx = largest;
        }
    }
}

static bool kv_page_validate_page_list(
    const uint32_t *pages, uint32_t n_pages, uint32_t max_exclusive, bool check_bound
) {
    if (n_pages > 0u && !pages) return false;
    if (check_bound && n_pages > max_exclusive) return false;
    for (uint32_t i = 0u; i < n_pages; i++) {
        if (check_bound && pages[i] >= max_exclusive) return false;
        if (i > 0u && pages[i] <= pages[i - 1u]) return false;
    }
    return true;
}

static int kv_page_summarize_head_masses(
    const float *head_mass, uint32_t nh, uint32_t seq_len,
    uint32_t n_selected_full, uint32_t n_tail,
    TriPiKvPageRetainedMass *out_summary
) {
    float stack_sorted[128];
    float *sorted = stack_sorted;
    if (nh > 128u) {
        sorted = (float *)malloc((size_t)nh * sizeof(float));
        if (!sorted) return TRIPI_KV_PAGE_ERR_OOM;
    }

    double sum = 0.0;
    float min_v = head_mass[0];
    uint32_t worst_h = 0u;
    for (uint32_t h = 0u; h < nh; h++) {
        float v = head_mass[h];
        sorted[h] = v;
        sum += (double)v;
        if (v < min_v) {
            min_v = v;
            worst_h = h;
        }
    }
    kv_page_sort_f32_asc(sorted, nh);

    double p5_pos = 0.05 * (double)(nh - 1u);
    uint32_t lo = (uint32_t)floor(p5_pos);
    uint32_t hi = (uint32_t)ceil(p5_pos);
    if (hi >= nh) hi = nh - 1u;
    double frac = p5_pos - (double)lo;
    float p5 = (float)((double)sorted[lo] * (1.0 - frac) + (double)sorted[hi] * frac);

    float med = ((nh & 1u) != 0u)
        ? sorted[nh / 2u]
        : (0.5f * (sorted[nh / 2u - 1u] + sorted[nh / 2u]));

    out_summary->n_heads = nh;
    out_summary->seq_len = seq_len;
    out_summary->n_selected_full_pages = n_selected_full;
    out_summary->n_tail_tokens = n_tail;
    out_summary->min_mass = sorted[0];
    out_summary->p5_mass = p5;
    out_summary->median_mass = med;
    out_summary->mean_mass = (float)(sum / (double)nh);
    out_summary->worst_head = worst_h;

    if (sorted != stack_sorted) free(sorted);
    return TRIPI_KV_PAGE_OK;
}

int tripi_kv_page_measure_retained_mass_logits(
    const float *dense_logits, uint32_t nh, uint32_t seq_len,
    const uint32_t *selected_full_pages, uint32_t n_selected_full,
    float *out_per_head_mass_opt, TriPiKvPageRetainedMass *out_summary
) {
    if (!dense_logits || !out_summary || nh == 0u || seq_len == 0u) {
        return TRIPI_KV_PAGE_ERR_INVALID;
    }
    size_t total_logits = 0u, total_bytes = 0u;
    if (!kv_page_mul_size((size_t)nh, (size_t)seq_len, &total_logits) ||
        !kv_page_mul_size(total_logits, sizeof(float), &total_bytes)) {
        return TRIPI_KV_PAGE_ERR_INVALID;
    }
    (void)total_bytes;

    const uint32_t n_full = seq_len / TRIPI_KV_PAGE_TOKENS;
    const uint32_t tail_beg = n_full * TRIPI_KV_PAGE_TOKENS;
    const uint32_t n_tail = seq_len - tail_beg;
    if (!kv_page_validate_page_list(selected_full_pages, n_selected_full, n_full, true)) {
        return TRIPI_KV_PAGE_ERR_INVALID;
    }

    float stack_hm[128];
    float *hm = stack_hm;
    if (nh > 128u) {
        hm = (float *)malloc((size_t)nh * sizeof(float));
        if (!hm) return TRIPI_KV_PAGE_ERR_OOM;
    }

    int err = TRIPI_KV_PAGE_OK;
    for (uint32_t h = 0u; h < nh; h++) {
        const float *row = dense_logits + (size_t)h * (size_t)seq_len;
        double max_s = -INFINITY;
        for (uint32_t t = 0u; t < seq_len; t++) {
            float s = row[t];
            if (!isfinite(s)) {
                err = TRIPI_KV_PAGE_ERR_NONFINITE;
                break;
            }
            if ((double)s > max_s) max_s = (double)s;
        }
        if (err != TRIPI_KV_PAGE_OK) break;

        double total_z = 0.0;
        for (uint32_t t = 0u; t < seq_len; t++) {
            total_z += exp((double)row[t] - max_s);
        }

        double kept_z = 0.0;
        for (uint32_t i = 0u; i < n_selected_full; i++) {
            uint32_t base = selected_full_pages[i] * TRIPI_KV_PAGE_TOKENS;
            for (uint32_t o = 0u; o < TRIPI_KV_PAGE_TOKENS; o++) {
                kept_z += exp((double)row[base + o] - max_s);
            }
        }
        for (uint32_t t = tail_beg; t < seq_len; t++) {
            kept_z += exp((double)row[t] - max_s);
        }

        double mass = (total_z > 0.0) ? (kept_z / total_z) : 0.0;
        if (mass < 0.0) mass = 0.0;
        if (mass > 1.0) mass = 1.0;
        hm[h] = (float)mass;
        if (out_per_head_mass_opt) out_per_head_mass_opt[h] = (float)mass;
    }

    if (err == TRIPI_KV_PAGE_OK) {
        err = kv_page_summarize_head_masses(hm, nh, seq_len, n_selected_full, n_tail, out_summary);
    }
    if (hm != stack_hm) free(hm);
    return err;
}

static inline int kv_page_dot_f16_checked(const float *q, const uint16_t *k_f16, uint32_t hd, float *out_dot) {
    float acc = 0.0f;
    for (uint32_t d = 0u; d < hd; d++) {
        float kv = kv_page_f16_to_f32(k_f16[d]);
        if (!isfinite(kv)) return TRIPI_KV_PAGE_ERR_NONFINITE;
        acc += q[d] * kv;
    }
    if (!isfinite(acc)) return TRIPI_KV_PAGE_ERR_CORRUPT;
    *out_dot = acc;
    return TRIPI_KV_PAGE_OK;
}

static inline int kv_page_dot_q8_0_checked(const float *q, const uint8_t *k_q8, uint32_t hd, float *out_dot) {
    const uint32_t nb = hd / 32u;
    float total = 0.0f;
    for (uint32_t b = 0u; b < nb; b++, k_q8 += 34u) {
        uint16_t dh_bits = 0u;
        memcpy(&dh_bits, k_q8, sizeof(dh_bits));
        float d = kv_page_f16_to_f32(dh_bits);
        if (!isfinite(d)) return TRIPI_KV_PAGE_ERR_NONFINITE;
        const int8_t *qs = (const int8_t *)(k_q8 + 2u);
        const float *qb = q + (size_t)b * 32u;
        float s = 0.0f;
        for (uint32_t i = 0u; i < 32u; i++) {
            s += qb[i] * (float)qs[i];
        }
        total += d * s;
    }
    if (!isfinite(total)) return TRIPI_KV_PAGE_ERR_CORRUPT;
    *out_dot = total;
    return TRIPI_KV_PAGE_OK;
}

int tripi_kv_page_measure_retained_mass(
    const float *q_m1, const void *k_cache, int kv_type,
    uint32_t seq_len, uint32_t nh, uint32_t nkv, uint32_t hd, float scale,
    const uint32_t *selected_full_pages, uint32_t n_selected_full,
    float *out_per_head_mass_opt, TriPiKvPageRetainedMass *out_summary
) {
    if (!q_m1 || !k_cache || !out_summary) return TRIPI_KV_PAGE_ERR_INVALID;
    if (seq_len == 0u || nh == 0u || nkv == 0u || hd == 0u || (nh % nkv) != 0u) {
        return TRIPI_KV_PAGE_ERR_INVALID;
    }
    if (kv_type != 0 && kv_type != 1) return TRIPI_KV_PAGE_ERR_INVALID;
    if (kv_type == 1 && (hd % 32u) != 0u) return TRIPI_KV_PAGE_ERR_INVALID;
    if (!isfinite(scale)) return TRIPI_KV_PAGE_ERR_NONFINITE;

    size_t q_elems = 0u, q_bytes = 0u, kv_hb = 0u, kv_rb = 0u, kv_total = 0u;
    kv_hb = (kv_type == 1) ? ((size_t)(hd / 32u) * 34u) : ((size_t)hd * sizeof(uint16_t));
    if (!kv_page_mul_size((size_t)nh, (size_t)hd, &q_elems) ||
        !kv_page_mul_size(q_elems, sizeof(float), &q_bytes) ||
        !kv_page_mul_size((size_t)nkv, kv_hb, &kv_rb) ||
        !kv_page_mul_size((size_t)seq_len, kv_rb, &kv_total)) {
        return TRIPI_KV_PAGE_ERR_INVALID;
    }
    (void)q_bytes;
    (void)kv_total;

    const uint32_t n_full = seq_len / TRIPI_KV_PAGE_TOKENS;
    const uint32_t tail_beg = n_full * TRIPI_KV_PAGE_TOKENS;
    const uint32_t n_tail = seq_len - tail_beg;
    if (!kv_page_validate_page_list(selected_full_pages, n_selected_full, n_full, true)) {
        return TRIPI_KV_PAGE_ERR_INVALID;
    }

    for (size_t i = 0u; i < q_elems; i++) {
        if (!isfinite(q_m1[i])) return TRIPI_KV_PAGE_ERR_NONFINITE;
    }

    const uint32_t gqa = nh / nkv;
    const uint8_t *k_base = (const uint8_t *)k_cache;

    float stack_hm[128];
    float *hm = stack_hm;
    if (nh > 128u) {
        hm = (float *)malloc((size_t)nh * sizeof(float));
        if (!hm) return TRIPI_KV_PAGE_ERR_OOM;
    }

    double stack_buf[64 * 3];
    double *gbuf = stack_buf;
    if (gqa > 64u) {
        gbuf = (double *)malloc((size_t)gqa * 3u * sizeof(double));
        if (!gbuf) {
            if (hm != stack_hm) free(hm);
            return TRIPI_KV_PAGE_ERR_OOM;
        }
    }
    double *max_s   = gbuf;
    double *total_z = gbuf + gqa;
    double *kept_z  = gbuf + (size_t)gqa * 2u;

    int err = TRIPI_KV_PAGE_OK;
    for (uint32_t kvh = 0u; kvh < nkv; kvh++) {
        const uint32_t h0 = kvh * gqa;
        for (uint32_t g = 0u; g < gqa; g++) {
            max_s[g] = -INFINITY;
            total_z[g] = 0.0;
            kept_z[g] = 0.0;
        }

        /* Pass 1: exact per-head max logit across [0 .. seq_len) */
        for (uint32_t t = 0u; t < seq_len; t++) {
            const uint8_t *kh_raw = k_base + (size_t)t * kv_rb + (size_t)kvh * kv_hb;
            for (uint32_t g = 0u; g < gqa; g++) {
                const float *qh = q_m1 + (size_t)(h0 + g) * (size_t)hd;
                float dot = 0.0f;
                int rc = (kv_type == 0)
                    ? kv_page_dot_f16_checked(qh, (const uint16_t *)kh_raw, hd, &dot)
                    : kv_page_dot_q8_0_checked(qh, kh_raw, hd, &dot);
                if (rc != TRIPI_KV_PAGE_OK) { err = rc; break; }
                float s = dot * scale;
                if (!isfinite(s)) { err = TRIPI_KV_PAGE_ERR_CORRUPT; break; }
                if ((double)s > max_s[g]) max_s[g] = (double)s;
            }
            if (err != TRIPI_KV_PAGE_OK) break;
        }
        if (err != TRIPI_KV_PAGE_OK) break;

        /* Pass 2: exact double softmax denominator & retained numerator */
        uint32_t sel_idx = 0u;
        for (uint32_t t = 0u; t < seq_len; t++) {
            const uint32_t pid = t / TRIPI_KV_PAGE_TOKENS;
            while (sel_idx < n_selected_full && selected_full_pages[sel_idx] < pid) {
                sel_idx++;
            }
            const bool is_kept = (t >= tail_beg) ||
                (sel_idx < n_selected_full && selected_full_pages[sel_idx] == pid);
            const uint8_t *kh_raw = k_base + (size_t)t * kv_rb + (size_t)kvh * kv_hb;
            for (uint32_t g = 0u; g < gqa; g++) {
                const float *qh = q_m1 + (size_t)(h0 + g) * (size_t)hd;
                float dot = 0.0f;
                int rc = (kv_type == 0)
                    ? kv_page_dot_f16_checked(qh, (const uint16_t *)kh_raw, hd, &dot)
                    : kv_page_dot_q8_0_checked(qh, kh_raw, hd, &dot);
                if (rc != TRIPI_KV_PAGE_OK) { err = rc; break; }
                double w = exp((double)(dot * scale) - max_s[g]);
                total_z[g] += w;
                if (is_kept) kept_z[g] += w;
            }
            if (err != TRIPI_KV_PAGE_OK) break;
        }
        if (err != TRIPI_KV_PAGE_OK) break;

        for (uint32_t g = 0u; g < gqa; g++) {
            double mass = (total_z[g] > 0.0) ? (kept_z[g] / total_z[g]) : 0.0;
            if (mass < 0.0) mass = 0.0;
            if (mass > 1.0) mass = 1.0;
            hm[h0 + g] = (float)mass;
            if (out_per_head_mass_opt) out_per_head_mass_opt[h0 + g] = (float)mass;
        }
    }

    if (err == TRIPI_KV_PAGE_OK) {
        err = kv_page_summarize_head_masses(hm, nh, seq_len, n_selected_full, n_tail, out_summary);
    }
    if (gbuf != stack_buf) free(gbuf);
    if (hm != stack_hm) free(hm);
    return err;
}

int tripi_kv_page_overlap(
    const uint32_t *pages_a, uint32_t n_a,
    const uint32_t *pages_b, uint32_t n_b,
    TriPiKvPageOverlapStats *out_stats
) {
    if (!out_stats) return TRIPI_KV_PAGE_ERR_INVALID;
    if (!kv_page_validate_page_list(pages_a, n_a, 0u, false) ||
        !kv_page_validate_page_list(pages_b, n_b, 0u, false)) {
        return TRIPI_KV_PAGE_ERR_INVALID;
    }

    uint32_t i = 0u, j = 0u, inter = 0u;
    while (i < n_a && j < n_b) {
        if (pages_a[i] == pages_b[j]) {
            inter++;
            i++;
            j++;
        } else if (pages_a[i] < pages_b[j]) {
            i++;
        } else {
            j++;
        }
    }
    const uint64_t uni64 = (uint64_t)n_a + (uint64_t)n_b - (uint64_t)inter;
    out_stats->n_a = n_a;
    out_stats->n_b = n_b;
    out_stats->n_intersection = inter;
    out_stats->n_union = (uni64 > (uint64_t)UINT32_MAX) ? UINT32_MAX : (uint32_t)uni64;
    out_stats->jaccard = (uni64 == 0u) ? 1.0f : (float)((double)inter / (double)uni64);
    out_stats->recall_a_in_b = (n_a == 0u) ? 1.0f : (float)((double)inter / (double)n_a);
    return TRIPI_KV_PAGE_OK;
}
