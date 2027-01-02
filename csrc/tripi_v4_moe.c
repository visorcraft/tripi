/*
 * tripi_v4_moe.c - Explicit Handle-Based TriPiV4Moe Core Engine:
 *   - Lifecycle, KV caches (FP16 / Q8_0 / bounded ring / SWA ring / Wave 7B opt-in KV-page scoring)
 *   - Runtime PEFT/GGUF LoRA & routing (softmax/sigmoid, WYN, block-shared, skip-stride, pruning, ZAYA EDA)
 *   - Standard MoE, Pre-Attn ReLU MoE + SWA, ShortConv, GDN, ZAYA CCA, Relay, Loop, LoopRes, Glimmer
 *   - M=1 2-phase work-stealing MoE, Small-M (2..8) LPT fine-grained MoE, batched token-grouped MoE
 *   - GPU shared-expert async hooks, NVMe tiered weight streaming / policy / tracer / transition table
 *   - Zero-copy Zhouyi V3 NPU prep/merge & 3-way cooperative Dense-27B FFN hooks
 *
 * ZERO file-scope mutable globals, ZERO TLS bindings, ZERO abort()/exit().
 * Dual-platform: ARMv9.2 NEON/FP16/USMMLA/SMMLA on AArch64 + clean scalar on x86_64.
 */
#include "tripi_v4_moe_internal.h"
#include "tripi_qwen4_mhsp.h"
#include "tripi_mkkv.h"
#include "tripi_mkkv_cache.h"

#include <limits.h>
#include <math.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ============================================================================
 * 1. Env Knob Parsing (Once per Handle Creation — Zero Static Mutable State)
 * ============================================================================ */

static void v4_moe_parse_env_knobs(TriPiV4Moe *m) {
    const char *e;

    e = getenv("TRIPI_NPU_NC_MAINT");
    m->env_npu_nc_maint = (e && atoi(e) != 0) ? 1 : 0;

    e = getenv("TRIPI_GDN_OVERLAP");
    m->env_gdn_overlap = (e && atoi(e) == 0) ? 0 : 1;

    e = getenv("TRIPI_GDN_TILE");
    {
        int t = e ? atoi(e) : 16;
        m->env_gdn_tile = (t == 1 || t == 4 || t == 8 || t == 16 || t == 32) ? t : 16;
    }

    e = getenv("TRIPI_GDN_WY");
    m->env_gdn_wy = (e && e[0] == '0' && e[1] == '\0') ? 0 : 1;

    e = getenv("TRIPI_SM_DET_REDUCE");
    m->env_sm_det_reduce = (!e || e[0] != '0') ? 1 : 0;

    e = getenv("TRIPI_EARLY_ROUTE_PF");
    m->env_early_route_pf = (!e || e[0] != '0') ? 1 : 0;

    e = getenv("TRIPI_SM_PACKED");
    m->env_sm_packed = e ? atoi(e) : 1;

    e = getenv("TRIPI_SM_FUSED_SINGLE");
    m->env_sm_fused_single = (e && e[0] == '1') ? 1 : 0;

    e = getenv("TRIPI_MOE_LPT");
    m->env_moe_lpt = (!e || e[0] != '0') ? 1 : 0;

    e = getenv("TRIPI_PQ48_BLOCK");
    {
        int parsed = e ? atoi(e) : 64;
        m->env_pq48_block = (parsed > 0 && (parsed & 1) == 0) ? parsed : 0;
    }

    e = getenv("TRIPI_PQ48_FUSE_SW");
    m->env_pq48_fuse_sw = (e && e[0] == '0') ? 0 : 1;
}

/* ============================================================================
 * 2. Wave 7B Opt-In KV-Page Scoring (Default OFF — Fail-Closed)
 * ============================================================================ */

static int v4_kv_page_parse_float_env(
    const char *name, float def_val, float min_val, float max_val, float *out
) {
    const char *s = getenv(name);
    if (!s || !s[0]) { *out = def_val; return 0; }
    char *end = NULL;
    float v = strtof(s, &end);
    if (end == s || (end && *end != '\0') || !isfinite(v) || v < min_val || v > max_val) {
        fprintf(stderr,
                "[kv-page] invalid %s='%s' (expected [%g, %g]); disabling KV-page scoring fail-closed\n",
                name, s, (double)min_val, (double)max_val);
        return -1;
    }
    *out = v;
    return 0;
}

static int v4_kv_page_parse_int_env(
    const char *name, int def_val, int min_val, int max_val, int *out
) {
    const char *s = getenv(name);
    if (!s || !s[0]) { *out = def_val; return 0; }
    char *end = NULL;
    long v = strtol(s, &end, 10);
    if (end == s || (end && *end != '\0') || v < (long)min_val || v > (long)max_val) {
        fprintf(stderr,
                "[kv-page] invalid %s='%s' (expected [%d, %d]); disabling KV-page scoring fail-closed\n",
                name, s, min_val, max_val);
        return -1;
    }
    *out = (int)v;
    return 0;
}

static inline void v4_kv_page_bump_gen(uint32_t *g) {
    if (++(*g) == 0u) *g = 1u;
}

static int v4_moe_kv_page_check_model_eligible(const TriPiV4Moe *m) {
    if (m->spec.nl <= 0 || m->spec.num_loops > 1 || m->loopres_active) return 0;
    if (m->spec.NH <= 0 || m->spec.NKV <= 0 || (m->spec.NH % m->spec.NKV) != 0) return 0;
    if (m->spec.HD <= 0 || (m->spec.HD & 7) != 0) return 0;
    if (m->kv_ring_cap != 0 || m->kv_window != 0 || m->kv_sinks != 0 || m->swa_ring_cap != 0) return 0;
    if (m->kv_type != 0 && !(m->kv_type == 1 && (m->spec.HD % 32) == 0)) return 0;
    for (int l = 0; l < m->spec.nl; l++) {
        if (m->layers[l].is_conv != 0 || m->layers[l].is_swa != 0) return 0;
    }
    return 1;
}

static void v4_moe_kv_page_log_shadow(const TriPiV4Moe *m, const char *tag) {
    if (m->kv_page.shadow_evals == 0u) return;
    const double inv_e = 1.0 / (double)m->kv_page.shadow_evals;
    const double avg_us = (m->kv_page.score_calls > 0u)
        ? (m->kv_page.sum_score_us / (double)m->kv_page.score_calls) : 0.0;
    const double avg_jac = (m->kv_page.overlap_evals > 0u)
        ? (m->kv_page.sum_jaccard / (double)m->kv_page.overlap_evals) : 1.0;
    const double avg_rec = (m->kv_page.overlap_evals > 0u)
        ? (m->kv_page.sum_recall / (double)m->kv_page.overlap_evals) : 1.0;
    fprintf(stderr,
            "[kv-page-shadow:%s] evals=%llu steps=%llu budget=%.2f stride=%d pins=%u/%u "
            "mass(worst_min=%.4f avg_min=%.4f avg_p5=%.4f avg_med=%.4f) "
            "overlap(n=%llu jac_avg=%.4f jac_min=%.4f rec_avg=%.4f) "
            "score_us(n=%llu avg=%.1f max=%.1f)\n",
            tag,
            (unsigned long long)m->kv_page.shadow_evals,
            (unsigned long long)m->kv_page.shadow_steps,
            (double)m->kv_page.budget,
            m->kv_page.stride,
            m->kv_page.pin_sink,
            m->kv_page.pin_recent,
            (double)m->kv_page.worst_min_mass,
            m->kv_page.sum_min_mass * inv_e,
            m->kv_page.sum_p5_mass * inv_e,
            m->kv_page.sum_med_mass * inv_e,
            (unsigned long long)m->kv_page.overlap_evals,
            avg_jac,
            (double)m->kv_page.min_jaccard,
            avg_rec,
            (unsigned long long)m->kv_page.score_calls,
            avg_us,
            m->kv_page.max_score_us);
}

static void v4_moe_kv_page_init_from_env(TriPiV4Moe *m) {
    memset(&m->kv_page, 0, sizeof(m->kv_page));
    m->kv_page.active_scored_layer = -1;
    m->kv_page.worst_min_mass = 1.0f;
    m->kv_page.min_jaccard = 1.0f;
    m->kv_page.kv_gen = 1u;

    const char *ms = getenv("TRIPI_KV_PAGE_MODE");
    if (!ms || !ms[0] || strcmp(ms, "0") == 0 || strcmp(ms, "off") == 0 ||
        strcmp(ms, "OFF") == 0 || strcmp(ms, "none") == 0 || strcmp(ms, "false") == 0) {
        return;
    }
    int mode = TRIPI_V4_KV_PAGE_MODE_OFF;
    if (strcmp(ms, "shadow") == 0 || strcmp(ms, "SHADOW") == 0) {
        mode = TRIPI_V4_KV_PAGE_MODE_SHADOW;
    } else if (strcmp(ms, "sparse") == 0 || strcmp(ms, "SPARSE") == 0) {
        mode = TRIPI_V4_KV_PAGE_MODE_SPARSE;
    } else {
        fprintf(stderr,
                "[kv-page] unknown TRIPI_KV_PAGE_MODE='%s' (expected off|shadow|sparse); disabled\n",
                ms);
        return;
    }

    float budget = 0.20f;
    int stride = 6, pin_sink = 4, pin_recent = 8, log_every = 64;
    if (v4_kv_page_parse_float_env("TRIPI_KV_PAGE_BUDGET", 0.20f, 0.10f, 1.00f, &budget) != 0 ||
        v4_kv_page_parse_int_env("TRIPI_KV_PAGE_STRIDE", 6, 1, 128, &stride) != 0 ||
        v4_kv_page_parse_int_env("TRIPI_KV_PAGE_PIN_SINK", 4, 0, 1024, &pin_sink) != 0 ||
        v4_kv_page_parse_int_env("TRIPI_KV_PAGE_PIN_RECENT", 8, 0, 1024, &pin_recent) != 0 ||
        v4_kv_page_parse_int_env("TRIPI_KV_PAGE_LOG_EVERY", 64, 1, 1000000, &log_every) != 0) {
        return;
    }

    m->kv_page.mode = mode;
    m->kv_page.model_eligible = v4_moe_kv_page_check_model_eligible(m);
    m->kv_page.budget = budget;
    m->kv_page.stride = stride;
    m->kv_page.pin_sink = (uint32_t)pin_sink;
    m->kv_page.pin_recent = (uint32_t)pin_recent;
    m->kv_page.log_every = (uint32_t)log_every;
}

void v4_moe_int_kv_page_invalidate_layer(TriPiV4Moe *m, int l) {
    if (!m || m->kv_page.mode == TRIPI_V4_KV_PAGE_MODE_OFF) return;
    if (l >= 0 && l < m->kv_page.n_layers) {
        if (m->kv_page.layer_gen) v4_kv_page_bump_gen(&m->kv_page.layer_gen[l]);
        if (m->kv_page.layer_hw)  m->kv_page.layer_hw[l] = 0;
    }
    m->kv_page.active_scored_layer = -1;
}

void v4_moe_int_kv_page_invalidate_all(TriPiV4Moe *m) {
    if (!m || m->kv_page.mode == TRIPI_V4_KV_PAGE_MODE_OFF) return;
    v4_kv_page_bump_gen(&m->kv_page.kv_gen);
    for (int l = 0; l < m->kv_page.n_layers; l++) {
        if (m->kv_page.layer_gen) v4_kv_page_bump_gen(&m->kv_page.layer_gen[l]);
        if (m->kv_page.layer_hw)  m->kv_page.layer_hw[l] = 0;
    }
    m->kv_page.active_scored_layer = -1;
    m->kv_page.active_n_pages = 0u;
    m->kv_page.active_seq_len = 0u;
}

static void v4_moe_kv_page_reset_state(TriPiV4Moe *m) {
    m->kv_page.approx_state = 0;
    v4_moe_int_kv_page_invalidate_all(m);
}

static void v4_moe_kv_page_free(TriPiV4Moe *m) {
    if (m->kv_page.mode == TRIPI_V4_KV_PAGE_MODE_SHADOW && m->kv_page.shadow_evals > 0u) {
        v4_moe_kv_page_log_shadow(m, "final");
    }
    if (m->kv_page.summaries) {
        for (int l = 0; l < m->kv_page.n_layers; l++) free(m->kv_page.summaries[l]);
        free(m->kv_page.summaries);
    }
    if (m->kv_page.page_meta) {
        for (int l = 0; l < m->kv_page.n_layers; l++) free(m->kv_page.page_meta[l]);
        free(m->kv_page.page_meta);
    }
    free(m->kv_page.layer_gen);
    free(m->kv_page.layer_hw);
    free(m->kv_page.layer_cap_pages);
    free(m->kv_page.q_pool_buf);
    free(m->kv_page.scores_buf);
    free(m->kv_page.active_pages);
    free(m->kv_page.own_pages);
    memset(&m->kv_page, 0, sizeof(m->kv_page));
    m->kv_page.active_scored_layer = -1;
}

static int v4_moe_kv_page_ensure_tables(TriPiV4Moe *m) {
    if (m->kv_page.summaries && m->kv_page.page_meta && m->kv_page.layer_gen &&
        m->kv_page.layer_hw && m->kv_page.layer_cap_pages && m->kv_page.q_pool_buf) {
        return 0;
    }
    const int nl = m->spec.nl;
    const size_t E = (size_t)m->spec.NKV * (size_t)m->spec.HD;
    if (nl <= 0 || E == 0u) return -1;
    uint32_t *lg = (uint32_t *)calloc((size_t)nl, sizeof(uint32_t));
    int *lhw = (int *)calloc((size_t)nl, sizeof(int));
    uint32_t *lcap = (uint32_t *)calloc((size_t)nl, sizeof(uint32_t));
    float **sums = (float **)calloc((size_t)nl, sizeof(float *));
    TriPiKvPageMeta **metas = (TriPiKvPageMeta **)calloc((size_t)nl, sizeof(TriPiKvPageMeta *));
    float *qpb = (float *)v4_aligned_alloc(E * sizeof(float));
    if (!lg || !lhw || !lcap || !sums || !metas || !qpb) {
        free(lg); free(lhw); free(lcap); free(sums); free(metas); free(qpb);
        return -1;
    }
    for (int l = 0; l < nl; l++) lg[l] = m->kv_page.kv_gen ? m->kv_page.kv_gen : 1u;
    m->kv_page.layer_gen       = lg;
    m->kv_page.layer_hw        = lhw;
    m->kv_page.layer_cap_pages = lcap;
    m->kv_page.summaries       = sums;
    m->kv_page.page_meta       = metas;
    m->kv_page.q_pool_buf      = qpb;
    m->kv_page.n_layers        = nl;
    return 0;
}

static int v4_moe_kv_page_ensure_layer_pages(TriPiV4Moe *m, int l, uint32_t need_pages) {
    if (v4_moe_kv_page_ensure_tables(m) != 0) return -1;
    if (l < 0 || l >= m->kv_page.n_layers) return -1;
    const uint32_t max_pages = (uint32_t)(m->spec.tmax / (int)TRIPI_KV_PAGE_TOKENS);
    if (need_pages == 0u) return 0;
    if (need_pages > max_pages) return -1;

    if (need_pages > m->kv_page.scratch_pages) {
        uint32_t nc = m->kv_page.scratch_pages ? m->kv_page.scratch_pages : 256u;
        while (nc < need_pages) {
            if (nc > max_pages / 2u) { nc = max_pages; break; }
            nc *= 2u;
        }
        if (nc > max_pages) nc = max_pages;
        float *ns = (float *)v4_aligned_alloc((size_t)nc * sizeof(float));
        uint32_t *na = (uint32_t *)v4_aligned_alloc((size_t)nc * sizeof(uint32_t));
        uint32_t *no = (m->kv_page.mode == TRIPI_V4_KV_PAGE_MODE_SHADOW)
            ? (uint32_t *)v4_aligned_alloc((size_t)nc * sizeof(uint32_t)) : NULL;
        if (!ns || !na || (m->kv_page.mode == TRIPI_V4_KV_PAGE_MODE_SHADOW && !no)) {
            free(ns); free(na); free(no);
            return -1;
        }
        if (m->kv_page.active_pages && m->kv_page.active_n_pages > 0u &&
            m->kv_page.active_n_pages <= m->kv_page.scratch_pages) {
            memcpy(na, m->kv_page.active_pages, (size_t)m->kv_page.active_n_pages * sizeof(uint32_t));
        }
        free(m->kv_page.scores_buf);
        free(m->kv_page.active_pages);
        free(m->kv_page.own_pages);
        m->kv_page.scores_buf = ns;
        m->kv_page.active_pages = na;
        m->kv_page.own_pages = no;
        m->kv_page.scratch_pages = nc;
    }

    if (need_pages > m->kv_page.layer_cap_pages[l]) {
        uint32_t old_cap = m->kv_page.layer_cap_pages[l];
        uint32_t nc = old_cap ? old_cap : 256u;
        while (nc < need_pages) {
            if (nc > max_pages / 2u) { nc = max_pages; break; }
            nc *= 2u;
        }
        if (nc > max_pages) nc = max_pages;
        const size_t stride = 2u * (size_t)m->spec.NKV * (size_t)m->spec.HD;
        if (stride == 0u || (size_t)nc > SIZE_MAX / (stride * sizeof(float))) return -1;
        float *new_sum = (float *)v4_aligned_alloc((size_t)nc * stride * sizeof(float));
        TriPiKvPageMeta *new_meta = (TriPiKvPageMeta *)calloc((size_t)nc, sizeof(TriPiKvPageMeta));
        if (!new_sum || !new_meta) {
            free(new_sum);
            free(new_meta);
            return -1;
        }
        if (old_cap > 0u && m->kv_page.summaries[l] && m->kv_page.page_meta[l]) {
            memcpy(new_sum, m->kv_page.summaries[l], (size_t)old_cap * stride * sizeof(float));
            memcpy(new_meta, m->kv_page.page_meta[l], (size_t)old_cap * sizeof(TriPiKvPageMeta));
        }
        free(m->kv_page.summaries[l]);
        free(m->kv_page.page_meta[l]);
        m->kv_page.summaries[l] = new_sum;
        m->kv_page.page_meta[l] = new_meta;
        m->kv_page.layer_cap_pages[l] = nc;
    }
    return 0;
}

void v4_moe_int_kv_page_note_kv_write(TriPiV4Moe *m, int l, int pos0, int n) {
    if (!m || m->kv_page.mode == TRIPI_V4_KV_PAGE_MODE_OFF) return;
    if (l < 0 || pos0 < 0 || n <= 0) return;

    if (!m->in_verify && !m->spec_capture && pos0 == 0 && l == 0) {
        m->kv_page.approx_state = 0;
    }

    if (m->in_verify || m->gdn_spec_active || m->spec_capture) {
        if (l < m->kv_page.n_layers && m->kv_page.page_meta && m->kv_page.page_meta[l]) {
            uint32_t first_p = (uint32_t)(pos0 / (int)TRIPI_KV_PAGE_TOKENS);
            uint32_t cap = m->kv_page.layer_cap_pages[l];
            for (uint32_t p = first_p; p < cap; p++) {
                m->kv_page.page_meta[l][p].valid_tokens = 0u;
                m->kv_page.page_meta[l][p].page_gen = 0u;
            }
        }
        m->kv_page.active_scored_layer = -1;
        return;
    }

    if (!m->kv_page.layer_hw || l >= m->kv_page.n_layers) return;

    if (pos0 < m->kv_page.layer_hw[l]) {
        if (pos0 == 0) {
            v4_kv_page_bump_gen(&m->kv_page.layer_gen[l]);
        } else if (m->kv_page.page_meta && m->kv_page.page_meta[l]) {
            uint32_t first_p = (uint32_t)(pos0 / (int)TRIPI_KV_PAGE_TOKENS);
            uint32_t cap = m->kv_page.layer_cap_pages[l];
            for (uint32_t p = first_p; p < cap; p++) {
                m->kv_page.page_meta[l][p].valid_tokens = 0u;
                m->kv_page.page_meta[l][p].page_gen = 0u;
            }
        }
        m->kv_page.active_scored_layer = -1;
    }
    m->kv_page.layer_hw[l] = pos0 + n;
}

static int v4_moe_kv_page_sync_and_select(
    TriPiV4Moe *m, int l, const float *q_m1, uint32_t n_full, int use_own_buf,
    TriPiKvPageSelectStats *out_stats, double *out_score_us
) {
    if (v4_moe_kv_page_ensure_layer_pages(m, l, n_full) != 0) return -1;
    uint32_t *out_ids = use_own_buf ? m->kv_page.own_pages : m->kv_page.active_pages;
    if (!out_ids || m->kv_page.scratch_pages < n_full) return -1;
    if (m->kv_page.layer_hw && m->kv_page.layer_hw[l] < (int)(n_full * TRIPI_KV_PAGE_TOKENS)) {
        m->kv_page.layer_hw[l] = (int)(n_full * TRIPI_KV_PAGE_TOKENS);
    }

    const uint32_t NH  = (uint32_t)m->spec.NH;
    const uint32_t NKV = (uint32_t)m->spec.NKV;
    const uint32_t HD  = (uint32_t)m->spec.HD;
    const size_t E = (size_t)NKV * (size_t)HD;
    const size_t stride = 2u * E;
    const size_t kv_rb = v4_kv_row_bytes(m->spec.NKV, m->spec.HD, m->kv_type);
    const uint32_t cur_gen = m->kv_page.layer_gen[l];
    float *sum_base = m->kv_page.summaries[l];
    TriPiKvPageMeta *meta = m->kv_page.page_meta[l];

    for (uint32_t p = 0u; p < n_full; p++) {
        if (meta[p].page_gen == cur_gen && meta[p].valid_tokens == TRIPI_KV_PAGE_TOKENS) {
            continue;
        }
        const uint8_t *k_page = m->k_cache[l] + (size_t)p * (size_t)TRIPI_KV_PAGE_TOKENS * kv_rb;
        float *kmin = sum_base + (size_t)p * stride;
        float *kmax = kmin + E;
        int rc = (m->kv_type == 0)
            ? tripi_kv_page_summarize_f16((const uint16_t *)k_page, TRIPI_KV_PAGE_TOKENS, NKV, HD, kmin, kmax)
            : tripi_kv_page_summarize_q8_0(k_page, TRIPI_KV_PAGE_TOKENS, NKV, HD, kmin, kmax);
        if (rc != TRIPI_KV_PAGE_OK) {
            meta[p].valid_tokens = 0u;
            meta[p].page_gen = 0u;
            return -1;
        }
        meta[p].valid_tokens = TRIPI_KV_PAGE_TOKENS;
        meta[p].page_gen = cur_gen;
    }

    double t0_us = v4_now_ms() * 1000.0;
    if (tripi_kv_page_pool_query_gqa_m1(q_m1, NH, NKV, HD, m->kv_page.q_pool_buf) != TRIPI_KV_PAGE_OK) return -1;
    if (tripi_kv_page_score_f32(m->kv_page.q_pool_buf, sum_base, n_full, NKV, HD, m->kv_page.scores_buf) != TRIPI_KV_PAGE_OK) return -1;
    if (tripi_kv_page_select_full(
            m->kv_page.scores_buf, n_full, m->kv_page.budget,
            m->kv_page.pin_sink, m->kv_page.pin_recent,
            out_ids, m->kv_page.scratch_pages, out_stats) != TRIPI_KV_PAGE_OK) {
        return -1;
    }
    if (out_score_us) *out_score_us = v4_now_ms() * 1000.0 - t0_us;
    return 0;
}

void v4_moe_int_kv_page_run_attn(
    TriPiV4Moe *m, int l, int l_w, const TriPiV4MoeLayer *L, int n,
    const TriPiV4AttnParams *ap, int ss_mode
) {
    if (!m->kv_page.model_eligible || n != 1 || ap->attn_mode != 0 || ss_mode != 0 ||
        m->in_verify || m->gdn_spec_active || m->spec_capture ||
        m->ss_has_pos_ids || m->ss_has_gdn_parents || m->ss_lora_active ||
        m->loopres_active || m->spec.num_loops > 1 ||
        l < 0 || l >= m->spec.nl || l != l_w ||
        L->is_conv != 0 || L->is_swa != 0 ||
        ap->swa_window != 0 || ap->kv_sinks != 0 || ap->kv_ring_cap != 0 || ap->kv_ring_sinks != 0 ||
        m->kv_ring_cap != 0 || m->kv_window != 0 || m->kv_sinks != 0 ||
        (ap->kv_type != 0 && ap->kv_type != 1) ||
        (ap->kv_type == 1 && (ap->HD % 32) != 0) ||
        ap->pos0 < 0 || ap->pos0 >= m->kv_phys_cap || ap->pos0 >= m->spec.tmax) {
        tripi_v4_attn_exec(m->rt, &m->fd, ap);
        return;
    }

    const uint32_t seq_len = (uint32_t)ap->pos0 + 1u;
    const uint32_t n_full = seq_len / TRIPI_KV_PAGE_TOKENS;
    if (n_full == 0u) {
        tripi_v4_attn_exec(m->rt, &m->fd, ap);
        return;
    }

    const int stride = m->kv_page.stride;
    const int group_anchor = l - (l % stride);
    const int is_scored = (l == group_anchor);

    if (m->kv_page.mode == TRIPI_V4_KV_PAGE_MODE_SHADOW) {
        tripi_v4_attn_exec(m->rt, &m->fd, ap);
        if (is_scored) {
            TriPiKvPageSelectStats st;
            double sc_us = 0.0;
            if (v4_moe_kv_page_sync_and_select(m, l, ap->q_all, n_full, 0, &st, &sc_us) != 0) {
                m->kv_page.active_scored_layer = -1;
                return;
            }
            m->kv_page.active_scored_layer = l;
            m->kv_page.active_seq_len = seq_len;
            m->kv_page.active_n_pages = st.n_selected;
            m->kv_page.score_calls++;
            m->kv_page.sum_score_us += sc_us;
            if (sc_us > m->kv_page.max_score_us) m->kv_page.max_score_us = sc_us;
        }
        if (m->kv_page.active_scored_layer == group_anchor && m->kv_page.active_seq_len == seq_len) {
            TriPiKvPageRetainedMass rm;
            if (tripi_kv_page_measure_retained_mass(
                    ap->q_all, ap->k_cache, ap->kv_type, seq_len,
                    (uint32_t)ap->NH, (uint32_t)ap->NKV, (uint32_t)ap->HD, ap->scale,
                    m->kv_page.active_pages, m->kv_page.active_n_pages, NULL, &rm) == TRIPI_KV_PAGE_OK) {
                m->kv_page.shadow_evals++;
                m->kv_page.sum_min_mass += (double)rm.min_mass;
                m->kv_page.sum_p5_mass  += (double)rm.p5_mass;
                m->kv_page.sum_med_mass += (double)rm.median_mass;
                if (rm.min_mass < m->kv_page.worst_min_mass) m->kv_page.worst_min_mass = rm.min_mass;
            }
            if (!is_scored) {
                TriPiKvPageSelectStats own_st;
                if (v4_moe_kv_page_sync_and_select(m, l, ap->q_all, n_full, 1, &own_st, NULL) == 0 &&
                    m->kv_page.own_pages) {
                    TriPiKvPageOverlapStats ov;
                    if (tripi_kv_page_overlap(
                            m->kv_page.active_pages, m->kv_page.active_n_pages,
                            m->kv_page.own_pages, own_st.n_selected, &ov) == TRIPI_KV_PAGE_OK) {
                        m->kv_page.overlap_evals++;
                        m->kv_page.sum_jaccard += (double)ov.jaccard;
                        m->kv_page.sum_recall  += (double)ov.recall_a_in_b;
                        if (ov.jaccard < m->kv_page.min_jaccard) m->kv_page.min_jaccard = ov.jaccard;
                    }
                }
            }
            if (l == m->spec.nl - 1) {
                m->kv_page.shadow_steps++;
                if (m->kv_page.log_every > 0u && (m->kv_page.shadow_steps % m->kv_page.log_every) == 0u) {
                    v4_moe_kv_page_log_shadow(m, "step");
                }
            }
        }
        return;
    }

    if (is_scored) {
        TriPiKvPageSelectStats st;
        double sc_us = 0.0;
        if (v4_moe_kv_page_sync_and_select(m, l, ap->q_all, n_full, 0, &st, &sc_us) != 0) {
            m->kv_page.active_scored_layer = -1;
            tripi_v4_attn_exec(m->rt, &m->fd, ap);
            return;
        }
        m->kv_page.active_scored_layer = l;
        m->kv_page.active_seq_len = seq_len;
        m->kv_page.active_n_pages = st.n_selected;
        m->kv_page.score_calls++;
        m->kv_page.sum_score_us += sc_us;
        if (sc_us > m->kv_page.max_score_us) m->kv_page.max_score_us = sc_us;
    } else if (m->kv_page.active_scored_layer != group_anchor || m->kv_page.active_seq_len != seq_len) {
        tripi_v4_attn_exec(m->rt, &m->fd, ap);
        return;
    }

    if (tripi_v4_attn_exec_m1_paged(m->rt, &m->fd, ap, m->kv_page.active_pages, m->kv_page.active_n_pages) != 0) {
        tripi_v4_attn_exec(m->rt, &m->fd, ap);
        return;
    }
    m->kv_page.sparse_calls++;
    m->kv_page.approx_state = 1;
}

/* ============================================================================
 * 3. Lifecycle, KV Cache Configuration & Runtime LoRA
 * ============================================================================ */

static inline void v4_moe_compute_kv_layout(
    int tmax, int max_pf, int window, int sinks,
    int *out_phys_cap, int *out_ring_cap, int *out_ring_sinks
) {
    if (window > 0 && window + max_pf < tmax) {
        const int sk = (sinks > 0 && sinks < window) ? sinks : 0;
        *out_phys_cap   = window + max_pf;
        *out_ring_cap   = window + max_pf;
        *out_ring_sinks = sk;
    } else {
        *out_phys_cap   = tmax;
        *out_ring_cap   = 0;
        *out_ring_sinks = 0;
    }
}

static uint16_t *v4_try_pack_exact_bf16(const float *src, size_t n_elems) {
    if (!src || n_elems == 0) return NULL;
    const uint32_t *u = (const uint32_t *)src;
    for (size_t i = 0; i < n_elems; i++) {
        if ((u[i] & 0xFFFFu) != 0u) return NULL;
    }
    uint16_t *dst = (uint16_t *)v4_aligned_alloc(n_elems * sizeof(uint16_t));
    if (!dst) return NULL;
    for (size_t i = 0; i < n_elems; i++) dst[i] = (uint16_t)(u[i] >> 16);
    return dst;
}

static int v4_moe_realloc_kv_caches(TriPiV4Moe *m, int kv_type, int window, int sinks) {
    if (!m || !m->active) return -1;
    const TriPiV4MoeSpec *s = &m->spec;
    if (kv_type != 0 && kv_type != 1) return -2;
    if (kv_type == 1 && (s->HD % 32) != 0) return -3;
    const int eff_win = (window > 0) ? window : 0;
    const int eff_sinks = (sinks > 0 && sinks < eff_win) ? sinks : 0;
    if (kv_type == m->kv_type && eff_win == m->kv_window && eff_sinks == m->kv_sinks) return 0;

    tripi_v4_moe_slot_free_all(m);

    int phys_cap = s->tmax, ring_cap = 0, ring_sinks = 0;
    v4_moe_compute_kv_layout(s->tmax, m->max_pf, eff_win, eff_sinks, &phys_cap, &ring_cap, &ring_sinks);
    const size_t rb = v4_kv_row_bytes(s->NKV, s->HD, kv_type);

    const int nl_mem = v4_moe_nl_mem(m);
    uint8_t **new_k = (uint8_t **)calloc((size_t)nl_mem, sizeof(uint8_t *));
    uint8_t **new_v = (uint8_t **)calloc((size_t)nl_mem, sizeof(uint8_t *));
    size_t   *new_mb = (size_t *)calloc((size_t)nl_mem, sizeof(size_t));
    if (!new_k || !new_v || !new_mb) {
        free(new_k);
        free(new_v);
        free(new_mb);
        return -4;
    }
    for (int l = 0; l < nl_mem; l++) {
        const int pl = v4_moe_phys_layer(m, l);
        if (!v4_moe_layer_has_kv(m->layers[pl].is_conv)) continue;
        const int cap_l = m->layers[pl].is_swa ? ((m->swa_ring_cap > 0) ? m->swa_ring_cap : s->tmax) : phys_cap;
        if (cap_l <= 0 || (size_t)cap_l > SIZE_MAX / rb) {
            for (int j = 0; j < l; j++) {
                tripi_anon_kv_free(new_k[j], new_mb[j]);
                tripi_anon_kv_free(new_v[j], new_mb[j]);
            }
            free(new_k); free(new_v); free(new_mb);
            return -4;
        }
        const size_t bytes_l = (size_t)cap_l * rb;
        size_t mb_k = 0u, mb_v = 0u;
        uint8_t *nk = (uint8_t *)tripi_anon_kv_alloc(bytes_l, &mb_k);
        uint8_t *nv = (uint8_t *)tripi_anon_kv_alloc(bytes_l, &mb_v);
        if (!nk || !nv) {
            tripi_anon_kv_free(nk, mb_k);
            tripi_anon_kv_free(nv, mb_v);
            for (int j = 0; j < l; j++) {
                tripi_anon_kv_free(new_k[j], new_mb[j]);
                tripi_anon_kv_free(new_v[j], new_mb[j]);
            }
            free(new_k); free(new_v); free(new_mb);
            return -4;
        }
        new_k[l] = nk;
        new_v[l] = nv;
        new_mb[l] = mb_k;
    }
    for (int l = 0; l < nl_mem; l++) {
        const int pl = v4_moe_phys_layer(m, l);
        if (!v4_moe_layer_has_kv(m->layers[pl].is_conv)) continue;
        size_t old_mb = m->kv_map_bytes ? m->kv_map_bytes[l] : 0u;
        tripi_anon_kv_free(m->k_cache[l], old_mb);
        tripi_anon_kv_free(m->v_cache[l], old_mb);
        m->k_cache[l] = new_k[l];
        m->v_cache[l] = new_v[l];
        if (m->kv_map_bytes) m->kv_map_bytes[l] = new_mb[l];
    }
    free(new_k);
    free(new_v);
    free(new_mb);
    m->kv_type = kv_type;
    m->kv_window = eff_win;
    m->kv_sinks = eff_sinks;
    m->kv_phys_cap = phys_cap;
    m->kv_ring_cap = ring_cap;
    m->kv_ring_sinks = ring_sinks;
    m->mhsp_n_pos = 0;
    m->mhsp_has_embeds = 0;
    m->mhsp_has_mrope = 0;
    v4_moe_kv_page_reset_state(m);
    if (m->kv_page.mode != TRIPI_V4_KV_PAGE_MODE_OFF) {
        m->kv_page.model_eligible = v4_moe_kv_page_check_model_eligible(m);
    }
    return 0;
}

int tripi_v4_moe_configure_kv(TriPiV4Moe *m, int kv_type, int window, int sinks) {
    if (!m || !m->active) return -1;
    return v4_moe_realloc_kv_caches(m, kv_type, window, sinks);
}

int tripi_v4_moe_get_kv_type(const TriPiV4Moe *m) {
    return (m && m->active) ? m->kv_type : 0;
}

uint64_t tripi_v4_moe_get_kv_bytes(const TriPiV4Moe *m) {
    if (!m || !m->active) return 0;
    const TriPiV4MoeSpec *s = &m->spec;
    const int nl_mem = v4_moe_nl_mem(m);
    const size_t rb = v4_kv_row_bytes(s->NKV, s->HD, m->kv_type);
    uint64_t total = 0;
    for (int l = 0; l < nl_mem; l++) {
        const int pl = v4_moe_phys_layer(m, l);
        if (v4_moe_layer_has_kv(m->layers[pl].is_conv) && m->k_cache[l] && m->v_cache[l]) {
            const int cap_l = v4_moe_layer_kv_cap(m, &m->layers[pl]);
            total += (uint64_t)cap_l * (uint64_t)rb * 2ULL;
        }
    }
    return total;
}

void tripi_v4_moe_destroy(TriPiV4Moe *m) {
    if (!m) return;
    free(m->mhsp_tok_hist);
    m->mhsp_tok_hist = NULL;
    m->mhsp_tok_cap  = 0;
    m->mhsp_n_pos    = 0;
    m->mhsp_has_embeds = 0;
    m->mhsp_has_mrope  = 0;
    free(m->mrope_pos);
    m->mrope_pos = NULL;
    m->mrope_active = 0;
    m->mrope_n_pos = 0;
    m->mrope_delta = 0;
    tripi_v4_moe_mtp_free(m);
    v4_moe_kv_page_free(m);
    tripi_v4_moe_slot_free_all(m);
    const int nl_mem = v4_moe_nl_mem(m);
    v4_moe_int_free_spec_and_snap(m, nl_mem);
    v4_moe_int_loopres_free_buffers(m);
    for (int l = 0; l < nl_mem; l++) {
        size_t mb = m->kv_map_bytes ? m->kv_map_bytes[l] : 0u;
        if (m->k_cache)        tripi_anon_kv_free(m->k_cache[l], mb);
        if (m->v_cache)        tripi_anon_kv_free(m->v_cache[l], mb);
        if (m->conv_state)     free(m->conv_state[l]);
        if (m->gdn_state)      free(m->gdn_state[l]);
        if (m->zaya_spec_qk)   free(m->zaya_spec_qk[l]);
        if (m->zaya_spec_vdel) free(m->zaya_spec_vdel[l]);
    }
    for (int l = 0; l < m->spec.nl; l++) {
        if (m->router_bf16) free(m->router_bf16[l]);
        if (m->cca_grp_f16) free(m->cca_grp_f16[l]);
    }
    free(m->k_cache); free(m->v_cache); free(m->kv_map_bytes); free(m->conv_state); free(m->gdn_state); free(m->router_bf16);
    free(m->cca_grp_f16); free(m->zaya_spec_qk); free(m->zaya_spec_vdel);
    free(m->cca_qk_raw); free(m->cca_dw_out); free(m->cca_grp_out); free(m->cca_v_tmp);
    free(m->zaya_router_state); free(m->zaya_router_tmp1); free(m->zaya_router_tmp2);
    free(m->aux_buf);
    free(m->conv_in); free(m->conv_mid); free(m->dense_gate); free(m->dense_up);
    free(m->gdn_qkv); free(m->gdn_z); free(m->gdn_alpha); free(m->gdn_beta); free(m->gdn_out); free(m->qg_buf);
    free(m->rope_cos); free(m->rope_sin);
    free(m->rope_cos_swa); free(m->rope_sin_swa);
    free(m->x_buf); free(m->h_buf); free(m->q_buf); free(m->k_buf); free(m->v_buf);
    free(m->attn_buf); free(m->o_buf); free(m->moe_out); free(m->router_in); free(m->router_logits);
    free(m->m_q8k); free(m->m_q80); free(m->thr_acc);
    free(m->moe_thr_out); free(m->moe_exp_tok); free(m->moe_exp_wt);
    free(m->npu_etok); free(m->npu_ek); free(m->npu_ewt);
    free(m->batch_top_ids); free(m->batch_top_wts);
    free(m->sm_mid_f32); free(m->sm_slot_out); free(m->sm_mid_q8k); free(m->sm_mid_q80);
    free(m->sm_xq_h); free(m->sm_xs_h); free(m->sm_xm_h);
    free(m->sm_xq_f); free(m->sm_xs_f); free(m->sm_xm_f);
    v4_moe_batch_scratch_free(&m->batch_scratch);
    free(m->tmp_h_buf); free(m->tmp_h2_buf);
    free(m->hdmd_layer_masks);
    for (int i = 0; i < m->hdmd_n_signs; i++) free(m->hdmd_sign_p[i]);
    free(m->hdmd_buf);
    free(m->ss_lora_a);
    free(m->ss_lora_b);
    free(m->ss_lora_mid);
    free(m->ss_lora_out);
    v4_lora_rt_free(&m->lora);
    free(m->layers);
    (void)tripi_v4_moe_set_transition_table(m, NULL, 0, 0, 0, 0);
    tripi_v4_moe_set_stream_store(m, NULL, 0, 1);
    if (m->trace_fp) { fclose(m->trace_fp); m->trace_fp = NULL; }
    free(m->mid_f32_buf);
    free(m->mid_q8k_buf);
    free(m->mid_q80_buf);
    tripi_v4_fd_scratch_free(&m->fd);
    free(m);
}

int tripi_v4_moe_create_kv(
    TriPiRuntime *rt, const TriPiV4MoeSpec *spec,
    int kv_type, int kv_window, int kv_sinks, TriPiV4Moe **out
) {
    if (!out) return -1;
    *out = NULL;
    if (!rt || !spec || !spec->layers) return -1;
    if (spec->nl <= 0 || spec->H <= 0 || spec->H > TRIPI_V4_MAX_K || (spec->H & 3) != 0) return -1;
    if (spec->NE < 0 || spec->NE > 512 || spec->TOPK < 0 || spec->TOPK > 32) return -1;
    if (spec->NE > 0 && spec->TOPK > spec->NE) return -1;
    if (spec->NH <= 0 || spec->NKV <= 0 || (spec->NH % spec->NKV) != 0) return -1;
    if (spec->HD <= 0 || (spec->HD & 7) != 0 || spec->NH > TRIPI_V4_MAX_K / spec->HD) return -1;
    if (spec->FF < 0 || spec->FF > TRIPI_V4_MAX_K || spec->tmax <= 0 || spec->vocab <= 0) return -1;
    if (kv_type != 0 && kv_type != 1) return -1;

    int has_gdn = 0;
    for (int l = 0; l < spec->nl; l++) {
        if (spec->layers[l].ff_exp < 0 || spec->layers[l].ff_exp > TRIPI_V4_MAX_K ||
            spec->layers[l].shexp_ff < 0 || spec->layers[l].shexp_ff > TRIPI_V4_MAX_K) return -1;
        if (spec->layers[l].is_conv == 2) has_gdn = 1;
    }
    if (has_gdn) {
        if (spec->gdn_dconv < 2) return -1;
        if (spec->gdn_nk <= 0 || spec->gdn_nv <= 0 || spec->gdn_dk <= 0 || spec->gdn_dv <= 0) return -1;
    } else if (spec->gdn_nv > 0 && spec->gdn_dconv < 1) {
        return -1;
    }
    if (spec->num_loops > TRIPI_V4_MOE_LOOPRES_MAX_LOOPS) return -1;

    const int rot_dim = (spec->rope_dim > 0) ? spec->rope_dim : spec->HD;
    if (rot_dim < 2 || (rot_dim & 1) != 0 || rot_dim > spec->HD) return -1;

    TriPiV4Moe *m = (TriPiV4Moe *)v4_aligned_calloc(sizeof(TriPiV4Moe));
    if (!m) return -1;
    m->rt = rt;
    m->stream_prefill_bypass = 1;
    v4_moe_parse_env_knobs(m);

    const int fd_nh = (spec->NH > TRIPI_V4_FD_MAX_NH) ? spec->NH : TRIPI_V4_FD_MAX_NH;
    const int fd_hd = (spec->HD > TRIPI_V4_FD_MAX_HD) ? spec->HD : TRIPI_V4_FD_MAX_HD;
    if (tripi_v4_fd_scratch_init(&m->fd, TRIPI_V4_FD_MAX_SPLITS, fd_nh, fd_hd) != 0) goto fail;

    m->spec = *spec;
    const int n_loops = (spec->num_loops > 1) ? spec->num_loops : 1;
    m->nl_mem = spec->nl * n_loops;
    m->layers = (TriPiV4MoeLayer *)malloc((size_t)spec->nl * sizeof(TriPiV4MoeLayer));
    if (!m->layers) goto fail;
    memcpy(m->layers, spec->layers, (size_t)spec->nl * sizeof(TriPiV4MoeLayer));
    m->spec.layers = m->layers;

    const int nl = spec->nl, nl_mem = m->nl_mem;
    const int H = spec->H, NH = spec->NH, NKV = spec->NKV, HD = spec->HD, tmax = spec->tmax;
    const int gdn_c = (spec->gdn_nv > 0) ? (2 * spec->gdn_nk * spec->gdn_dk + spec->gdn_nv * spec->gdn_dv) : 0;
    const int gdn_zdim = (spec->gdn_nv > 0) ? (spec->gdn_nv * spec->gdn_dv) : 0;
    m->shortconv_k_state = (spec->shortconv_l_cache > 1) ? (spec->shortconv_l_cache - 1) : 2;
    m->max_pf = 512;
    m->swa_ring_cap = (spec->swa_window > 0 && tmax > spec->swa_window + m->max_pf)
                      ? (spec->swa_window + m->max_pf) : 0;

    int has_cca = 0;
    for (int l = 0; l < nl; l++) {
        if (m->layers[l].is_conv == 3) { has_cca = 1; break; }
    }
    if (has_cca) {
        m->cca_qk_dim = (NH + NKV) * HD;
        m->cca_v_half = (NKV * HD) / 2;
        m->cca_state_floats = 2 * m->cca_qk_dim + m->cca_v_half;
        m->cca_v_tmp = (float *)v4_aligned_alloc((size_t)(m->cca_v_half > 0 ? m->cca_v_half : 1) * sizeof(float));
        if (!m->cca_v_tmp) goto fail;
    }

    m->kv_type   = (kv_type == 1 && (HD % 32) == 0) ? 1 : 0;
    m->kv_window = (kv_window > 0) ? kv_window : 0;
    m->kv_sinks  = (kv_sinks > 0 && kv_sinks < m->kv_window) ? kv_sinks : 0;
    v4_moe_compute_kv_layout(tmax, m->max_pf, m->kv_window, m->kv_sinks,
                             &m->kv_phys_cap, &m->kv_ring_cap, &m->kv_ring_sinks);

    m->k_cache      = (uint8_t  **)calloc((size_t)nl_mem, sizeof(uint8_t  *));
    m->v_cache      = (uint8_t  **)calloc((size_t)nl_mem, sizeof(uint8_t  *));
    m->kv_map_bytes = (size_t    *)calloc((size_t)nl_mem, sizeof(size_t));
    m->conv_state   = (float    **)calloc((size_t)nl_mem, sizeof(float    *));
    m->gdn_state    = (float    **)calloc((size_t)nl_mem, sizeof(float    *));
    m->router_bf16  = (uint16_t **)calloc((size_t)nl, sizeof(uint16_t *));
    if (!m->k_cache || !m->v_cache || !m->kv_map_bytes || !m->conv_state || !m->gdn_state || !m->router_bf16) goto fail;

    if (has_cca) {
        m->cca_grp_f16    = (uint16_t **)calloc((size_t)nl, sizeof(uint16_t *));
        m->zaya_spec_qk   = (float    **)calloc((size_t)nl_mem, sizeof(float *));
        m->zaya_spec_vdel = (float    **)calloc((size_t)nl_mem, sizeof(float *));
        if (!m->cca_grp_f16 || !m->zaya_spec_qk || !m->zaya_spec_vdel) goto fail;
    }

    const size_t kv_rb = v4_kv_row_bytes(NKV, HD, m->kv_type);
    int max_dense_ff = spec->FF;
    const char *cca_f32_env = getenv("TRIPI_ZAYA_CCA_F32");
    const int cca_keep_f32 = (cca_f32_env && atoi(cca_f32_env) != 0);

    for (int l = 0; l < nl; l++) {
        if (!m->layers[l].is_dense_ffn && m->layers[l].router_w && spec->NE > 0) {
            const size_t r_rows = (spec->router_type == 1 && spec->router_hidden > 0)
                                  ? (size_t)spec->router_hidden : (size_t)spec->NE;
            m->router_bf16[l] = v4_try_pack_exact_bf16(m->layers[l].router_w, r_rows * (size_t)H);
        }
        if (m->layers[l].ff_exp > max_dense_ff) max_dense_ff = m->layers[l].ff_exp;
        if (m->layers[l].shexp_ff > max_dense_ff) max_dense_ff = m->layers[l].shexp_ff;
        if (has_cca && !cca_keep_f32 && m->layers[l].is_conv == 3 && m->layers[l].cca_conv_grp_w) {
            const size_t n_grp_el = (size_t)2 * (size_t)(NH + NKV) * (size_t)HD * (size_t)HD;
            m->cca_grp_f16[l] = (uint16_t *)v4_aligned_alloc(n_grp_el * sizeof(uint16_t));
            if (m->cca_grp_f16[l]) {
                v4_f32_to_f16_vec(m->layers[l].cca_conv_grp_w, m->cca_grp_f16[l], (int)n_grp_el);
            }
        }
    }
    if (max_dense_ff < 1) max_dense_ff = 1;
    m->max_dense_ff = max_dense_ff;

    for (int l = 0; l < nl_mem; l++) {
        const int pl = l % nl;
        if (m->layers[pl].is_conv == 1) {
            const size_t csz = (size_t)m->shortconv_k_state * (size_t)H * sizeof(float);
            m->conv_state[l] = (float *)v4_aligned_alloc(csz);
            if (!m->conv_state[l]) goto fail;
            memset(m->conv_state[l], 0, csz);
        } else if (m->layers[pl].is_conv == 2) {
            const size_t conv_bytes = (size_t)(spec->gdn_dconv - 1) * (size_t)gdn_c * sizeof(float);
            const size_t gdn_bytes  = (size_t)spec->gdn_nv * (size_t)spec->gdn_dk * (size_t)spec->gdn_dv * sizeof(float);
            m->conv_state[l] = (float *)v4_aligned_alloc(conv_bytes);
            m->gdn_state[l]  = (float *)v4_aligned_alloc(gdn_bytes);
            if (!m->conv_state[l] || !m->gdn_state[l]) goto fail;
            memset(m->conv_state[l], 0, conv_bytes);
            memset(m->gdn_state[l],  0, gdn_bytes);
        } else {
            if (m->layers[pl].is_conv == 3) {
                const size_t csz = (size_t)m->cca_state_floats * sizeof(float);
                m->conv_state[l]     = (float *)v4_aligned_alloc(csz);
                m->zaya_spec_qk[l]   = (float *)v4_aligned_alloc((size_t)TRIPI_V4_MOE_SPEC_MAX_M * (size_t)m->cca_qk_dim * sizeof(float));
                m->zaya_spec_vdel[l] = (float *)v4_aligned_alloc((size_t)TRIPI_V4_MOE_SPEC_MAX_M * (size_t)m->cca_v_half * sizeof(float));
                if (!m->conv_state[l] || !m->zaya_spec_qk[l] || !m->zaya_spec_vdel[l]) goto fail;
                memset(m->conv_state[l], 0, csz);
            }
            const int cap_l = v4_moe_layer_kv_cap(m, &m->layers[pl]);
            if (cap_l <= 0 || (size_t)cap_l > SIZE_MAX / kv_rb) goto fail;
            const size_t kv_bytes_l = (size_t)cap_l * kv_rb;
            size_t mb_k = 0u, mb_v = 0u;
            m->k_cache[l] = (uint8_t *)tripi_anon_kv_alloc(kv_bytes_l, &mb_k);
            m->v_cache[l] = (uint8_t *)tripi_anon_kv_alloc(kv_bytes_l, &mb_v);
            m->kv_map_bytes[l] = mb_k ? mb_k : mb_v;
            if (!m->k_cache[l] || !m->v_cache[l]) goto fail;
        }
    }

    if (has_cca) {
        m->cca_qk_raw  = (float *)v4_aligned_alloc((size_t)m->max_pf * (size_t)m->cca_qk_dim * sizeof(float));
        m->cca_dw_out  = (float *)v4_aligned_alloc((size_t)(m->max_pf + 1) * (size_t)m->cca_qk_dim * sizeof(float));
        m->cca_grp_out = (float *)v4_aligned_alloc((size_t)m->max_pf * (size_t)m->cca_qk_dim * sizeof(float));
        if (!m->cca_qk_raw || !m->cca_dw_out || !m->cca_grp_out) goto fail;
    }
    if (spec->router_type == 1 && spec->router_hidden > 0) {
        m->zaya_router_state = (float *)v4_aligned_alloc((size_t)m->max_pf * (size_t)spec->router_hidden * sizeof(float));
        m->zaya_router_tmp1  = (float *)v4_aligned_alloc((size_t)m->max_pf * (size_t)spec->router_hidden * sizeof(float));
        m->zaya_router_tmp2  = (float *)v4_aligned_alloc((size_t)m->max_pf * (size_t)spec->router_hidden * sizeof(float));
        if (!m->zaya_router_state || !m->zaya_router_tmp1 || !m->zaya_router_tmp2) goto fail;
        memset(m->zaya_router_state, 0, (size_t)m->max_pf * (size_t)spec->router_hidden * sizeof(float));
    }

    m->conv_in  = (float *)v4_aligned_alloc((size_t)m->max_pf * 3u * (size_t)H * sizeof(float));
    m->conv_mid = (float *)v4_aligned_alloc((size_t)m->max_pf * (size_t)H * sizeof(float));
    if (!m->conv_in || !m->conv_mid) goto fail;

    if (gdn_c > 0) {
        const size_t z_alloc = (size_t)(gdn_zdim > NH * HD ? gdn_zdim : NH * HD);
        m->gdn_qkv   = (float *)v4_aligned_alloc((size_t)m->max_pf * (size_t)gdn_c * sizeof(float));
        m->gdn_z     = (float *)v4_aligned_alloc((size_t)m->max_pf * z_alloc * sizeof(float));
        m->gdn_alpha = (float *)v4_aligned_alloc((size_t)m->max_pf * (size_t)spec->gdn_nv * sizeof(float));
        m->gdn_beta  = (float *)v4_aligned_alloc((size_t)m->max_pf * (size_t)spec->gdn_nv * sizeof(float));
        m->gdn_out   = (float *)v4_aligned_alloc((size_t)m->max_pf * (size_t)gdn_zdim * sizeof(float));
        if (!m->gdn_qkv || !m->gdn_z || !m->gdn_alpha || !m->gdn_beta || !m->gdn_out) goto fail;
    }
    if (spec->attn_q_gated) {
        if (spec->attn_q_gated == 1) {
            m->qg_buf = (float *)v4_aligned_alloc((size_t)m->max_pf * 2u * (size_t)NH * (size_t)HD * sizeof(float));
            if (!m->qg_buf) goto fail;
        }
        if (!m->gdn_z) {
            m->gdn_z = (float *)v4_aligned_alloc((size_t)m->max_pf * (size_t)NH * (size_t)HD * sizeof(float));
            if (!m->gdn_z) goto fail;
        }
    }

    m->dense_gate = (float *)v4_aligned_alloc((size_t)m->max_pf * (size_t)max_dense_ff * sizeof(float));
    m->dense_up   = (float *)v4_aligned_alloc((size_t)m->max_pf * (size_t)max_dense_ff * sizeof(float));
    m->rope_cos   = (float *)v4_aligned_alloc((size_t)tmax * (size_t)(rot_dim / 2) * sizeof(float));
    m->rope_sin   = (float *)v4_aligned_alloc((size_t)tmax * (size_t)(rot_dim / 2) * sizeof(float));
    if (!m->dense_gate || !m->dense_up || !m->rope_cos || !m->rope_sin) goto fail;
    v4_build_rope_table_ex(tmax, rot_dim, spec->rope_theta, spec->rope_freq_factors, m->rope_cos, m->rope_sin);

    if (spec->swa_window > 0 && spec->rope_theta_swa > 0.0f &&
        (spec->rope_theta_swa != spec->rope_theta || spec->rope_freq_factors != NULL)) {
        m->rope_cos_swa = (float *)v4_aligned_alloc((size_t)tmax * (size_t)(rot_dim / 2) * sizeof(float));
        m->rope_sin_swa = (float *)v4_aligned_alloc((size_t)tmax * (size_t)(rot_dim / 2) * sizeof(float));
        if (!m->rope_cos_swa || !m->rope_sin_swa) goto fail;
        v4_build_rope_table_ex(tmax, rot_dim, spec->rope_theta_swa, NULL, m->rope_cos_swa, m->rope_sin_swa);
    }

    const size_t nb256_h = (size_t)((H + 255) / 256);
    const size_t nb32_h  = (size_t)((H + 31)  / 32);
    m->x_buf     = (float *)v4_aligned_alloc((size_t)m->max_pf * (size_t)H * sizeof(float));
    m->h_buf     = (float *)v4_aligned_alloc((size_t)m->max_pf * (size_t)H * sizeof(float));
    m->q_buf     = (float *)v4_aligned_alloc((size_t)m->max_pf * (size_t)NH * (size_t)HD * sizeof(float));
    m->k_buf     = (float *)v4_aligned_alloc((size_t)m->max_pf * (size_t)NKV * (size_t)HD * sizeof(float));
    m->v_buf     = (float *)v4_aligned_alloc((size_t)m->max_pf * (size_t)NKV * (size_t)HD * sizeof(float));
    m->attn_buf  = (float *)v4_aligned_alloc((size_t)m->max_pf * (size_t)NH * (size_t)HD * sizeof(float));
    m->o_buf     = (float *)v4_aligned_alloc((size_t)m->max_pf * (size_t)H * sizeof(float));
    m->moe_out   = (float *)v4_aligned_alloc((size_t)m->max_pf * (size_t)H * sizeof(float));
    m->router_in = (float *)v4_aligned_alloc((size_t)m->max_pf * (size_t)H * sizeof(float));
    const int rlog_cols = (spec->NE > 0) ? (spec->NE + (spec->router_type == 1 ? 1 : 0)) : 1;
    m->router_logits = (float *)v4_aligned_alloc((size_t)m->max_pf * (size_t)rlog_cols * sizeof(float));
    m->m_q8k         = (TriPiQ8KBlock *)v4_aligned_alloc((size_t)m->max_pf * nb256_h * sizeof(TriPiQ8KBlock));
    m->m_q80         = (TriPiQ80Block *)v4_aligned_alloc((size_t)m->max_pf * nb32_h  * sizeof(TriPiQ80Block));
    m->tmp_h_buf     = (float *)v4_aligned_alloc((size_t)H * sizeof(float));
    m->tmp_h2_buf    = (float *)v4_aligned_alloc((size_t)H * sizeof(float));
    {
        int acc_slots = (spec->TOPK > 32) ? spec->TOPK : 32;
        if (TRIPI_V4_MAX_THREADS > acc_slots) acc_slots = TRIPI_V4_MAX_THREADS;
        m->thr_acc = (float *)v4_aligned_alloc((size_t)acc_slots * (size_t)H * sizeof(float));
    }
    if (!m->x_buf || !m->h_buf || !m->q_buf || !m->k_buf || !m->v_buf || !m->attn_buf ||
        !m->o_buf || !m->moe_out || !m->router_in || !m->router_logits || !m->m_q8k || !m->m_q80 ||
        !m->tmp_h_buf || !m->tmp_h2_buf || !m->thr_acc) {
        goto fail;
    }

    if (spec->NE > 0) {
        int max_exp_ff = 0;
        for (int l = 0; l < nl; l++) {
            if (!m->layers[l].is_dense_ffn && m->layers[l].ff_exp > max_exp_ff) {
                max_exp_ff = m->layers[l].ff_exp;
            }
        }
        if (max_exp_ff < 256) max_exp_ff = 256;
        m->sm_max_ff = max_exp_ff;
        const size_t nb256_f = (size_t)((max_exp_ff + 255) / 256);
        const size_t nb32_f  = (size_t)((max_exp_ff + 31)  / 32);
        const size_t top_cap = (size_t)m->max_pf * (size_t)(spec->TOPK > 32 ? spec->TOPK : 32);
        m->moe_thr_out   = (float   *)v4_aligned_alloc((size_t)TRIPI_V4_MAX_THREADS * (size_t)m->max_pf * (size_t)H * sizeof(float));
        m->moe_exp_tok   = (int32_t *)v4_aligned_alloc(top_cap * sizeof(int32_t));
        m->moe_exp_wt    = (float   *)v4_aligned_alloc(top_cap * sizeof(float));
        m->npu_etok      = (int32_t *)v4_aligned_alloc(top_cap * sizeof(int32_t));
        m->npu_ek        = (int32_t *)v4_aligned_alloc(top_cap * sizeof(int32_t));
        m->npu_ewt       = (float   *)v4_aligned_alloc(top_cap * sizeof(float));
        m->batch_top_ids = (int32_t *)v4_aligned_alloc(top_cap * sizeof(int32_t));
        m->batch_top_wts = (float   *)v4_aligned_alloc(top_cap * sizeof(float));
        m->sm_mid_f32    = (float   *)v4_aligned_alloc((size_t)TRIPI_V4_MOE_SM_MAX_SLOTS * (size_t)max_exp_ff * sizeof(float));
        m->sm_slot_out   = (float   *)v4_aligned_alloc((size_t)TRIPI_V4_MOE_SM_MAX_SLOTS * (size_t)H * sizeof(float));
        m->sm_mid_q8k    = (TriPiQ8KBlock *)v4_aligned_alloc((size_t)TRIPI_V4_MOE_SM_MAX_SLOTS * nb256_f * sizeof(TriPiQ8KBlock));
        m->sm_mid_q80    = (TriPiQ80Block *)v4_aligned_alloc((size_t)TRIPI_V4_MOE_SM_MAX_SLOTS * nb32_f  * sizeof(TriPiQ80Block));
        m->sm_xq_h       = (int8_t  *)v4_aligned_alloc((size_t)TRIPI_V4_MOE_SM_MAX_PAIRS * 2u * (size_t)H * sizeof(int8_t));
        m->sm_xs_h       = (float   *)v4_aligned_alloc((size_t)TRIPI_V4_MOE_SM_MAX_PAIRS * nb32_h * 4u * sizeof(float));
        m->sm_xm_h       = (float   *)v4_aligned_alloc((size_t)TRIPI_V4_MOE_SM_MAX_PAIRS * nb32_h * 4u * sizeof(float));
        m->sm_xq_f       = (int8_t  *)v4_aligned_alloc((size_t)TRIPI_V4_MOE_SM_MAX_PAIRS * 2u * (size_t)max_exp_ff * sizeof(int8_t));
        m->sm_xs_f       = (float   *)v4_aligned_alloc((size_t)TRIPI_V4_MOE_SM_MAX_PAIRS * nb32_f * 4u * sizeof(float));
        m->sm_xm_f       = (float   *)v4_aligned_alloc((size_t)TRIPI_V4_MOE_SM_MAX_PAIRS * nb32_f * 4u * sizeof(float));
        if (!m->moe_thr_out || !m->moe_exp_tok || !m->moe_exp_wt || !m->npu_etok || !m->npu_ek || !m->npu_ewt ||
            !m->batch_top_ids || !m->batch_top_wts || !m->sm_mid_f32 || !m->sm_slot_out ||
            !m->sm_mid_q8k || !m->sm_mid_q80 || !m->sm_xq_h || !m->sm_xs_h || !m->sm_xm_h ||
            !m->sm_xq_f || !m->sm_xs_f || !m->sm_xm_f) {
            goto fail;
        }
        m->top_buf_cap = top_cap;
    }

    m->active = 1;
    v4_moe_kv_page_init_from_env(m);
    *out = m;
    return 0;

fail:
    tripi_v4_moe_destroy(m);
    return -1;
}

int tripi_v4_moe_create(TriPiRuntime *rt, const TriPiV4MoeSpec *spec, TriPiV4Moe **out) {
    return tripi_v4_moe_create_kv(rt, spec, 0, 0, 0, out);
}

int tripi_v4_moe_set_default_mrope_sec(TriPiV4Moe *m, const int32_t sec[3]) {
    if (!m) return -1;
    if (!sec) {
        m->has_default_mrope_sec = 0;
        m->default_mrope_sec[0]  = 0;
        m->default_mrope_sec[1]  = 0;
        m->default_mrope_sec[2]  = 0;
        return 0;
    }
    const int eff_rot = (m->spec.rope_dim > 0 && m->spec.rope_dim < m->spec.HD) ? m->spec.rope_dim : m->spec.HD;
    const int half    = eff_rot / 2;
    if (half <= 0 || half > 256) return -1;
    if (sec[0] <= 0 || sec[1] <= 0 || sec[2] <= 0) return -1;
    if ((int64_t)sec[0] + (int64_t)sec[1] + (int64_t)sec[2] > (int64_t)half) return -1;
    m->default_mrope_sec[0]  = sec[0];
    m->default_mrope_sec[1]  = sec[1];
    m->default_mrope_sec[2]  = sec[2];
    m->has_default_mrope_sec = 1;
    return 0;
}

int tripi_v4_moe_set_mrope(TriPiV4Moe *m, const int32_t *pos_3xn, int n_pos, int rope_delta, const int32_t sec[3]) {
    if (!m) return -1;
    free(m->mrope_pos);
    m->mrope_pos    = NULL;
    m->mrope_active = 0;
    m->mrope_n_pos  = 0;
    m->mrope_delta  = 0;
    /* Changing M-RoPE invalidates any previously recorded prefix provenance so a caller
     * cannot prefill pure text and then attach M-RoPE to forge an MHSP v3 header. */
    if (m->mhsp_n_pos > 0) {
        m->mhsp_n_pos      = 0;
        m->mhsp_has_embeds = 0;
        m->mhsp_has_mrope  = 0;
    }
    if ((!pos_3xn && n_pos > 0) || (pos_3xn && n_pos <= 0) || n_pos < 0) return -1;
    if (!pos_3xn && n_pos == 0) {
        /* Backward-compatible clear when both rope_delta == 0 and sec == NULL;
         * otherwise activate delta-only M-RoPE for suffix-only / MHSP v3 resume. */
        if (!sec && rope_delta == 0) return 0;
        const int eff_rot = (m->spec.rope_dim > 0 && m->spec.rope_dim < m->spec.HD) ? m->spec.rope_dim : m->spec.HD;
        const int half    = eff_rot / 2;
        if (half <= 0 || half > 256) return -1;
        int32_t s0 = m->has_default_mrope_sec ? m->default_mrope_sec[0] : 11;
        int32_t s1 = m->has_default_mrope_sec ? m->default_mrope_sec[1] : 11;
        int32_t s2 = m->has_default_mrope_sec ? m->default_mrope_sec[2] : 10;
        if (sec) {
            s0 = sec[0];
            s1 = sec[1];
            s2 = sec[2];
        }
        if (s0 <= 0 || s1 <= 0 || s2 <= 0) return -1;
        if ((int64_t)s0 + (int64_t)s1 + (int64_t)s2 > (int64_t)half) return -1;
        m->mrope_pos    = NULL;
        m->mrope_n_pos  = 0;
        m->mrope_delta  = rope_delta;
        m->mrope_sec[0] = s0;
        m->mrope_sec[1] = s1;
        m->mrope_sec[2] = s2;
        m->mrope_active = 1;
        return 0;
    }
    const int eff_rot = (m->spec.rope_dim > 0 && m->spec.rope_dim < m->spec.HD) ? m->spec.rope_dim : m->spec.HD;
    const int half    = eff_rot / 2;
    if (half <= 0 || half > 256) return -1;
    int32_t s0 = m->has_default_mrope_sec ? m->default_mrope_sec[0] : 11;
    int32_t s1 = m->has_default_mrope_sec ? m->default_mrope_sec[1] : 11;
    int32_t s2 = m->has_default_mrope_sec ? m->default_mrope_sec[2] : 10;
    if (sec) {
        s0 = sec[0];
        s1 = sec[1];
        s2 = sec[2];
    }
    if (s0 <= 0 || s1 <= 0 || s2 <= 0) return -1;
    if ((int64_t)s0 + (int64_t)s1 + (int64_t)s2 > (int64_t)half) return -1;
    if ((size_t)n_pos > SIZE_MAX / (3u * sizeof(int32_t))) return -1;
    size_t n_elems = 3u * (size_t)n_pos;
    int32_t *cp = (int32_t *)malloc(n_elems * sizeof(int32_t));
    if (!cp) return -1;
    memcpy(cp, pos_3xn, n_elems * sizeof(int32_t));
    m->mrope_pos    = cp;
    m->mrope_n_pos  = n_pos;
    m->mrope_delta  = rope_delta;
    m->mrope_sec[0] = s0;
    m->mrope_sec[1] = s1;
    m->mrope_sec[2] = s2;
    m->mrope_active = 1;
    return 0;
}

void tripi_v4_moe_clear_mrope(TriPiV4Moe *m) {
    if (!m) return;
    free(m->mrope_pos);
    m->mrope_pos    = NULL;
    m->mrope_active = 0;
    m->mrope_n_pos  = 0;
    m->mrope_delta  = 0;
    if (m->mhsp_n_pos > 0) {
        m->mhsp_n_pos      = 0;
        m->mhsp_has_embeds = 0;
        m->mhsp_has_mrope  = 0;
    }
}

static inline void v4_moe_apply_rope_token(
    const TriPiV4Moe *m, float *x, int n_heads, int HD, int rot_dim,
    int pos, int rope_type, const float *cos_tab, const float *sin_tab
) {
    if (!m->mrope_active || !cos_tab || !sin_tab) {
        v4_rope_apply_partial(x, n_heads, HD, rot_dim, pos, rope_type, cos_tab, sin_tab);
        return;
    }
    const int eff_rot = (rot_dim > 0 && rot_dim < HD) ? rot_dim : HD;
    const int half = eff_rot / 2;
    const int max_p = m->spec.tmax - 1;
    if (pos >= 0 && pos < m->mrope_n_pos && m->mrope_pos) {
        int pt = m->mrope_pos[(size_t)pos];
        int ph = m->mrope_pos[(size_t)m->mrope_n_pos + (size_t)pos];
        int pw = m->mrope_pos[2u * (size_t)m->mrope_n_pos + (size_t)pos];
        if (pt < 0) pt = 0; else if (pt > max_p) pt = max_p;
        if (ph < 0) ph = 0; else if (ph > max_p) ph = max_p;
        if (pw < 0) pw = 0; else if (pw > max_p) pw = max_p;
        if (pt == ph && pt == pw) {
            v4_rope_apply_partial(x, n_heads, HD, rot_dim, pt, rope_type, cos_tab, sin_tab);
            return;
        }
        if (half > 0 && half <= 256) {
            float cs_buf[256], sn_buf[256];
            const int64_t s1_lim = (int64_t)m->mrope_sec[1] * 3;
            const int64_t s2_lim = (int64_t)m->mrope_sec[2] * 3;
            for (int i = 0; i < half; i++) {
                int pi = pt;
                if ((i % 3) == 1 && (int64_t)i < s1_lim)      pi = ph;
                else if ((i % 3) == 2 && (int64_t)i < s2_lim) pi = pw;
                cs_buf[i] = cos_tab[(size_t)pi * (size_t)half + (size_t)i];
                sn_buf[i] = sin_tab[(size_t)pi * (size_t)half + (size_t)i];
            }
            tripi_rope_f32(x, (size_t)n_heads, (size_t)HD, (size_t)eff_rot, cs_buf, sn_buf,
                           rope_type == 0 ? TRIPI_ROPE_INTERLEAVED : TRIPI_ROPE_NEOX);
            return;
        }
    }
    int64_t p1d64 = (int64_t)pos + (int64_t)m->mrope_delta;
    if (p1d64 < 0) p1d64 = 0; else if (p1d64 > (int64_t)max_p) p1d64 = (int64_t)max_p;
    int p1d = (int)p1d64;
    v4_rope_apply_partial(x, n_heads, HD, rot_dim, p1d, rope_type, cos_tab, sin_tab);
}

void tripi_v4_moe_reset_kv(TriPiV4Moe *m) {
    if (!m || !m->active) return;
    m->mhsp_n_pos = 0;
    m->mhsp_has_embeds = 0;
    m->mhsp_has_mrope = 0;
    m->last_chunk_n = 0;
    m->kv_min_pos = 0;
    m->kv_seq_pos = 0;
    m->gdn_spec_active = 0;
    m->gdn_spec_written = 0;
    m->in_verify = 0;
    m->spec_capture = 0;
    m->next_verify_keep_rows = 0;
    m->spec_keep_rows = 0;
    m->spec_exact_replay = 0;
    const int nl_mem = v4_moe_nl_mem(m);
    const int gdn_c = (m->spec.gdn_nv > 0)
        ? (2 * m->spec.gdn_nk * m->spec.gdn_dk + m->spec.gdn_nv * m->spec.gdn_dv) : 0;
    for (int l = 0; l < nl_mem; l++) {
        const int pl = v4_moe_phys_layer(m, l);
        if (m->layers[pl].is_conv == 1 && m->conv_state[l]) {
            memset(m->conv_state[l], 0, (size_t)m->shortconv_k_state * (size_t)m->spec.H * sizeof(float));
        } else if (m->layers[pl].is_conv == 2) {
            if (m->conv_state[l]) memset(m->conv_state[l], 0, (size_t)(m->spec.gdn_dconv - 1) * (size_t)gdn_c * sizeof(float));
            if (m->gdn_state[l])  memset(m->gdn_state[l],  0, (size_t)m->spec.gdn_nv * (size_t)m->spec.gdn_dk * (size_t)m->spec.gdn_dv * sizeof(float));
        } else if (m->layers[pl].is_conv == 3 && m->conv_state[l]) {
            memset(m->conv_state[l], 0, (size_t)m->cca_state_floats * sizeof(float));
        }
        if (v4_moe_layer_has_kv(m->layers[pl].is_conv) && m->kv_map_bytes && m->kv_map_bytes[l] > 0u) {
            if (m->k_cache && m->k_cache[l]) tripi_anon_kv_dontneed(m->k_cache[l], m->kv_map_bytes[l]);
            if (m->v_cache && m->v_cache[l]) tripi_anon_kv_dontneed(m->v_cache[l], m->kv_map_bytes[l]);
        }
    }
    m->zaya_canvas_start = 0;
    m->zaya_canvas_rows  = 0;
    m->zaya_anchor_row   = 0;
    if (m->loopres_bank_n && m->loopres_num_bank > 0) {
        memset(m->loopres_bank_n, 0, (size_t)m->loopres_num_bank * sizeof(int32_t));
    }
    v4_moe_kv_page_reset_state(m);
}

static int v4_moe_kv_f16_validate(
    const TriPiV4Moe *m, int layer, int pos0, int n, const uint16_t *k_f16, const uint16_t *v_f16
) {
    if (!m || !m->active || !k_f16 || !v_f16 || n <= 0 || pos0 < 0) return -1;
    if (layer < 0 || layer >= v4_moe_nl_mem(m) || !m->k_cache || !m->v_cache) return -1;
    if (!m->k_cache[layer] || !m->v_cache[layer]) return -1;
    if (m->spec.NKV <= 0 || m->spec.HD <= 0) return -1;
    if (m->kv_type != 0 && m->kv_type != 1) return -1;
    if (m->kv_type == 1 && (m->spec.HD % 32) != 0) return -1;
    const int pl = v4_moe_phys_layer(m, layer);
    if (pl < 0 || pl >= m->spec.nl) return -1;
    if (!v4_moe_layer_has_kv(m->layers[pl].is_conv)) return -1;
    const int cap = v4_moe_layer_kv_cap(m, &m->layers[pl]);
    if (cap <= 0 || n > cap) return -1;
    if (pos0 > (INT32_MAX - n)) return -1;
    const int rcap = v4_moe_layer_rcap(m, &m->layers[pl]);
    if (rcap <= 0 && (pos0 + n) > cap) return -1;
    if (m->spec.tmax > 0 && rcap <= 0 && (pos0 + n) > m->spec.tmax) return -1;
    return 0;
}

int tripi_v4_moe_set_kv_f16_checked(
    TriPiV4Moe *m, int layer, int pos0, int n, const uint16_t *k_f16, const uint16_t *v_f16
) {
    if (v4_moe_kv_f16_validate(m, layer, pos0, n, k_f16, v_f16) != 0) return -1;
    v4_moe_int_kv_page_invalidate_layer(m, layer);
    const int NKV = m->spec.NKV, HD = m->spec.HD;
    const size_t kv_dim = (size_t)NKV * (size_t)HD;
    const int pl = v4_moe_phys_layer(m, layer);
    const int rcap = v4_moe_layer_rcap(m, &m->layers[pl]);
    const int rsinks = v4_moe_layer_rsinks(m, &m->layers[pl]);
    if (m->kv_type == 0) {
        uint16_t *kc = (uint16_t *)m->k_cache[layer];
        uint16_t *vc = (uint16_t *)m->v_cache[layer];
        for (int t = 0; t < n; t++) {
            const int pk = v4_kv_phys_pos(pos0 + t, rcap, rsinks);
            memcpy(kc + (size_t)pk * kv_dim, k_f16 + (size_t)t * kv_dim, kv_dim * sizeof(uint16_t));
            memcpy(vc + (size_t)pk * kv_dim, v_f16 + (size_t)t * kv_dim, kv_dim * sizeof(uint16_t));
        }
        return 0;
    }
    float *kt = (float *)malloc(kv_dim * sizeof(float));
    float *vt = (float *)malloc(kv_dim * sizeof(float));
    if (!kt || !vt) {
        free(kt);
        free(vt);
        return -1;
    }
    for (int t = 0; t < n; t++) {
        v4_f16_to_f32_vec(k_f16 + (size_t)t * kv_dim, kt, (int)kv_dim);
        v4_f16_to_f32_vec(v_f16 + (size_t)t * kv_dim, vt, (int)kv_dim);
        const int pk = v4_kv_phys_pos(pos0 + t, rcap, rsinks);
        v4_kv_store_row(m->k_cache[layer], m->v_cache[layer], pk, kt, vt, NKV, HD, m->kv_type);
    }
    free(kt);
    free(vt);
    return 0;
}

int tripi_v4_moe_get_kv_f16_checked(
    TriPiV4Moe *m, int layer, int pos0, int n, uint16_t *k_f16, uint16_t *v_f16
) {
    if (v4_moe_kv_f16_validate(m, layer, pos0, n, k_f16, v_f16) != 0) return -1;
    const int NKV = m->spec.NKV, HD = m->spec.HD;
    const size_t kv_dim = (size_t)NKV * (size_t)HD;
    const int pl = v4_moe_phys_layer(m, layer);
    const int rcap = v4_moe_layer_rcap(m, &m->layers[pl]);
    const int rsinks = v4_moe_layer_rsinks(m, &m->layers[pl]);
    if (m->kv_type == 0) {
        const uint16_t *kc = (const uint16_t *)m->k_cache[layer];
        const uint16_t *vc = (const uint16_t *)m->v_cache[layer];
        for (int t = 0; t < n; t++) {
            const int pk = v4_kv_phys_pos(pos0 + t, rcap, rsinks);
            memcpy(k_f16 + (size_t)t * kv_dim, kc + (size_t)pk * kv_dim, kv_dim * sizeof(uint16_t));
            memcpy(v_f16 + (size_t)t * kv_dim, vc + (size_t)pk * kv_dim, kv_dim * sizeof(uint16_t));
        }
        return 0;
    }
    const size_t hb = v4_kv_head_bytes(HD, m->kv_type);
    const size_t rb = (size_t)NKV * hb;
    float *tmp = (float *)malloc((size_t)HD * sizeof(float));
    if (!tmp) return -1;
    for (int t = 0; t < n; t++) {
        const int pk = v4_kv_phys_pos(pos0 + t, rcap, rsinks);
        const uint8_t *kr = m->k_cache[layer] + (size_t)pk * rb;
        const uint8_t *vr = m->v_cache[layer] + (size_t)pk * rb;
        for (int h = 0; h < NKV; h++) {
            v4_kv_dequant_head_q8_0(kr + (size_t)h * hb, HD, tmp);
            v4_f32_to_f16_vec(tmp, k_f16 + (size_t)t * kv_dim + (size_t)h * (size_t)HD, HD);
            v4_kv_dequant_head_q8_0(vr + (size_t)h * hb, HD, tmp);
            v4_f32_to_f16_vec(tmp, v_f16 + (size_t)t * kv_dim + (size_t)h * (size_t)HD, HD);
        }
    }
    free(tmp);
    return 0;
}

void tripi_v4_moe_set_kv_f16(
    TriPiV4Moe *m, int layer, int pos0, int n, const uint16_t *k_f16, const uint16_t *v_f16
) {
    (void)tripi_v4_moe_set_kv_f16_checked(m, layer, pos0, n, k_f16, v_f16);
}

void tripi_v4_moe_get_kv_f16(
    TriPiV4Moe *m, int layer, int pos0, int n, uint16_t *k_f16, uint16_t *v_f16
) {
    (void)tripi_v4_moe_get_kv_f16_checked(m, layer, pos0, n, k_f16, v_f16);
}

int tripi_v4_moe_set_lora(TriPiV4Moe *m, const TriPiLoraSpec *spec) {
    if (!m || !m->active) return -1;
    if (!spec || spec->nl <= 0 || !spec->layers) {
        v4_lora_rt_free(&m->lora);
        return 0;
    }
    if (spec->nl > m->spec.nl) return -1;

    const TriPiV4MoeSpec *ms = &m->spec;
    const int q_dim   = ms->NH * ms->HD;
    const int kv_dim  = ms->NKV * ms->HD;
    const int qkv_dim = q_dim + 2 * kv_dim;
    const int gdn_c   = 2 * ms->gdn_nk * ms->gdn_dk + ms->gdn_nv * ms->gdn_dv;
    const int gdn_z   = ms->gdn_nv * ms->gdn_dv;
    for (int l = 0; l < spec->nl; l++) {
        const TriPiV4MoeLayer *ml = &m->layers[l];
        const int is_sc  = (ml->is_conv == 1);
        const int is_gdn = (ml->is_conv == 2);
        const int dff    = (ml->ff_exp > 0) ? ml->ff_exp : ms->FF;
        const int sff    = ml->shexp_ff;
        for (int s = 0; s < TRIPI_LORA_SLOT_COUNT; s++) {
            const TriPiLoraMatrix *lm = &spec->layers[l].slot[s];
            if (lm->rank <= 0) continue;
            int exp_in = 0, exp_out = 0;
            switch (s) {
                case TRIPI_LORA_Q:
                    exp_in  = ms->H;
                    exp_out = is_sc ? (3 * ms->H) : (is_gdn ? gdn_c : ((ms->attn_q_gated == 1) ? (2 * q_dim) : q_dim));
                    break;
                case TRIPI_LORA_K:
                    exp_in  = ms->H;
                    exp_out = is_gdn ? gdn_z : kv_dim;
                    break;
                case TRIPI_LORA_V:
                    exp_in  = ms->H;
                    exp_out = kv_dim;
                    break;
                case TRIPI_LORA_QKV:
                    if (is_sc || is_gdn) return -1;
                    exp_in  = ms->H;
                    exp_out = qkv_dim;
                    break;
                case TRIPI_LORA_ATTN_GATE:
                    exp_in = ms->H;
                    if (is_gdn)                     exp_out = gdn_z;
                    else if (ms->attn_q_gated == 2) exp_out = q_dim;
                    else if (ms->attn_q_gated == 3) exp_out = ms->NH;
                    else return -1;
                    break;
                case TRIPI_LORA_O:
                    exp_in  = is_sc ? ms->H : (is_gdn ? gdn_z : q_dim);
                    exp_out = ms->H;
                    break;
                case TRIPI_LORA_ALPHA:
                case TRIPI_LORA_BETA:
                    if (!is_gdn) return -1;
                    exp_in  = ms->H;
                    exp_out = ms->gdn_nv;
                    break;
                case TRIPI_LORA_FFN_GATE:
                case TRIPI_LORA_FFN_UP:
                    if (!ml->is_dense_ffn) return -1;
                    exp_in  = ms->H;
                    exp_out = dff;
                    break;
                case TRIPI_LORA_FFN_GATE_UP:
                    if (!ml->is_dense_ffn) return -1;
                    exp_in  = ms->H;
                    exp_out = 2 * dff;
                    break;
                case TRIPI_LORA_FFN_DOWN:
                    if (!ml->is_dense_ffn) return -1;
                    exp_in  = dff;
                    exp_out = ms->H;
                    break;
                case TRIPI_LORA_SHEXP_GATE:
                case TRIPI_LORA_SHEXP_UP:
                    if (sff <= 0) return -1;
                    exp_in  = ms->H;
                    exp_out = sff;
                    break;
                case TRIPI_LORA_SHEXP_DOWN:
                    if (sff <= 0) return -1;
                    exp_in  = sff;
                    exp_out = ms->H;
                    break;
                default:
                    return -1;
            }
            if (exp_in <= 0 || exp_out <= 0 || lm->in_dim != exp_in || lm->out_dim != exp_out) {
                return -1;
            }
        }
    }
    const int gdn_tiled = (!m->hdmd_gdn_v_grouped && ms->gdn_nv > ms->gdn_nk && ms->gdn_nk > 0);
    uint8_t *is_gdn_l = NULL;
    if (gdn_tiled) {
        is_gdn_l = (uint8_t *)calloc((size_t)spec->nl, 1u);
        if (!is_gdn_l) return -1;
        for (int l = 0; l < spec->nl; l++) {
            is_gdn_l[l] = (m->layers[l].is_conv == 2) ? 1u : 0u;
        }
    }
    int rc = v4_lora_rt_init_ex(&m->lora, spec, m->spec.nl,
                                is_gdn_l, ms->gdn_nk, ms->gdn_nv, ms->gdn_dk, ms->gdn_dv);
    free(is_gdn_l);
    return rc;
}

int tripi_v4_moe_set_lora_scale(TriPiV4Moe *m, float scale_mult) {
    if (!m || !m->active) return -1;
    return v4_lora_rt_set_scale(&m->lora, scale_mult);
}

void tripi_v4_moe_set_routing(
    TriPiV4Moe *m, int topk_override, int wyn_mode, float global_alpha,
    int shared_block_routing, int skip_stride
) {
    if (!m) return;
    m->topk_override = topk_override;
    m->wyn_mode = wyn_mode;
    m->global_alpha = global_alpha;
    m->shared_block_routing = shared_block_routing;
    m->skip_stride = skip_stride;
}

void tripi_v4_moe_set_bounded_kv(TriPiV4Moe *m, int window, int sinks) {
    if (!m || !m->active) return;
    const int eff_win   = (window > 0) ? window : 0;
    const int eff_sinks = (sinks > 0 && sinks < eff_win) ? sinks : 0;
    int new_phys = m->spec.tmax, new_ring = 0, new_rsinks = 0;
    v4_moe_compute_kv_layout(m->spec.tmax, m->max_pf, eff_win, eff_sinks,
                             &new_phys, &new_ring, &new_rsinks);
    if (new_phys != m->kv_phys_cap || new_ring != m->kv_ring_cap || new_rsinks != m->kv_ring_sinks) {
        (void)v4_moe_realloc_kv_caches(m, m->kv_type, eff_win, eff_sinks);
    } else {
        m->kv_window = eff_win;
        m->kv_sinks  = eff_sinks;
        m->mhsp_n_pos = 0;
        m->mhsp_has_embeds = 0;
        m->mhsp_has_mrope = 0;
        v4_moe_int_kv_page_invalidate_all(m);
        if (m->kv_page.mode != TRIPI_V4_KV_PAGE_MODE_OFF) {
            m->kv_page.model_eligible = v4_moe_kv_page_check_model_eligible(m);
        }
    }
}

void tripi_v4_moe_set_gpu_shexp(
    TriPiV4Moe *m, TriPiV4GpuShexpSubmitFn submit_fn, TriPiV4GpuShexpWaitAddFn wait_add_fn,
    int min_m, int max_m
) {
    if (!m) return;
    m->gpu_sh_submit   = submit_fn;
    m->gpu_sh_wait_add = wait_add_fn;
    m->gpu_sh_min_m    = (min_m > 0) ? min_m : 1;
    m->gpu_sh_max_m    = (max_m > 0) ? max_m : 512;
}

void tripi_v4_moe_reset_prof(TriPiV4Moe *m) {
    if (!m) return;
    memset(&m->prof, 0, sizeof(m->prof));
}

void tripi_v4_moe_get_prof(const TriPiV4Moe *m, TriPiV4MoeProf *out) {
    if (!out) return;
    if (!m) { memset(out, 0, sizeof(*out)); return; }
    *out = m->prof;
}

/* ============================================================================
 * 4. MoE Routing (Softmax / Sigmoid / Bias / WYN / Block-Shared / ZAYA EDA)
 * ============================================================================ */

typedef struct {
    const TriPiV4Moe      *m;
    const TriPiV4MoeLayer *L;
    const float           *x_in;
    int                    n;
    int32_t               *top_ids;
    float                 *top_wts;
} V4MoeRouteCtx;

static void v4_moe_route_task(int tid, int nt, void *p) {
    V4MoeRouteCtx *c = (V4MoeRouteCtx *)p;
    const TriPiV4Moe *m = c->m;
    const TriPiV4MoeLayer *L = c->L;
    const int NE = m->spec.NE;
    const int k_train = m->spec.TOPK;
    const int TOPK = v4_moe_active_topk(m);
    const int k_sel = (m->wyn_mode == 1 && k_train > TOPK) ? k_train : TOPK;
    int t0 = (c->n * tid) / nt;
    int t1 = (c->n * (tid + 1)) / nt;
    float logits[512];
    for (int t = t0; t < t1; t++) {
        const float *lt = c->x_in + (size_t)t * (size_t)NE;
        float mx = -1e30f;
        for (int e = 0; e < NE; e++) {
            float s = lt[e];
            logits[e] = s;
            if (s > mx) mx = s;
        }
        if (m->spec.router_func == 1) {
            for (int e = 0; e < NE; e++) logits[e] = 1.0f / (1.0f + expf(-logits[e]));
        } else {
            float sum = 0.0f;
            for (int e = 0; e < NE; e++) { logits[e] = expf(logits[e] - mx); sum += logits[e]; }
            float inv = 1.0f / sum;
            for (int e = 0; e < NE; e++) logits[e] *= inv;
        }
        int32_t ti_all[64];
        float   tw_all[64];
        float   ts[64];
        for (int k = 0; k < k_sel; k++) { ti_all[k] = -1; ts[k] = -1e30f; tw_all[k] = 0.0f; }
        for (int e = 0; e < NE; e++) {
            float sel = logits[e] + (L->router_bias ? L->router_bias[e] : 0.0f);
            if (sel > ts[k_sel - 1]) {
                int p0 = k_sel - 1;
                while (p0 > 0 && sel > ts[p0 - 1]) {
                    ts[p0] = ts[p0 - 1]; tw_all[p0] = tw_all[p0 - 1]; ti_all[p0] = ti_all[p0 - 1];
                    p0--;
                }
                ts[p0] = sel; tw_all[p0] = logits[e]; ti_all[p0] = e;
            }
        }
        int32_t *ti = c->top_ids + (size_t)t * (size_t)TOPK;
        float   *tw = c->top_wts + (size_t)t * (size_t)TOPK;
        for (int k = 0; k < TOPK; k++) { ti[k] = ti_all[k]; tw[k] = tw_all[k]; }
        float sum_r = 0.0f;
        for (int k = 0; k < TOPK; k++) sum_r += tw[k];
        if (m->spec.norm_topk_prob) {
            float denom = (sum_r < 6.103515625e-5f) ? 6.103515625e-5f : sum_r;
            float inv = 1.0f / denom;
            for (int k = 0; k < TOPK; k++) tw[k] *= inv;
        }
        if (m->spec.expert_weights_scale > 0.0f && m->spec.expert_weights_scale != 1.0f) {
            for (int k = 0; k < TOPK; k++) tw[k] *= m->spec.expert_weights_scale;
        }
        if (m->wyn_mode == 1 && TOPK != k_train) {
            float sum_kt = 0.0f;
            for (int k = 0; k < k_train; k++) sum_kt += tw_all[k];
            if (sum_kt < 1e-8f) sum_kt = 1e-8f;
            float alpha = sum_r / sum_kt;
            for (int k = 0; k < TOPK; k++) tw[k] *= alpha;
        } else if (m->wyn_mode == 2 && m->global_alpha > 0.0f) {
            for (int k = 0; k < TOPK; k++) tw[k] *= m->global_alpha;
        }
    }
}

void v4_moe_int_route_tokens(
    TriPiV4Moe *m, const TriPiV4MoeLayer *L, const float *x_in,
    int n, int32_t *top_ids, float *top_wts
) {
    const int H = m->spec.H, NE = m->spec.NE;
    const int li = (int)(L - m->layers);
    if (m->spec.router_type == 1 && L->router_fc1_w && L->router_out_w) {
        v4_moe_int_zaya_route_tokens(m, L, li, x_in, n, top_ids, top_wts);
        return;
    }
    const uint16_t *w_bf16 = (m->router_bf16 && li >= 0 && li < m->spec.nl) ? m->router_bf16[li] : NULL;
    if (w_bf16) {
        v4_linear_batch(m->rt, &m->abuf, (const uint8_t *)w_bf16, TRIPI_GGML_BF16, NE, H, n, x_in, m->router_logits, NE);
    } else {
        v4_linear_batch(m->rt, &m->abuf, (const uint8_t *)L->router_w, TRIPI_GGML_F32, NE, H, n, x_in, m->router_logits, NE);
    }
    if (m->shared_block_routing && n > 1 && n <= 32) {
        const int TOPK = v4_moe_active_topk(m);
        float *probs = (float *)malloc((size_t)n * (size_t)NE * sizeof(float));
        if (probs) {
            float avg_p[512];
            memset(avg_p, 0, (size_t)NE * sizeof(float));
            for (int t = 0; t < n; t++) {
                const float *lt = m->router_logits + (size_t)t * (size_t)NE;
                float *pt = probs + (size_t)t * (size_t)NE;
                float mx = -1e30f;
                for (int e = 0; e < NE; e++) {
                    float s = lt[e];
                    pt[e] = s;
                    if (s > mx) mx = s;
                }
                if (m->spec.router_func == 1) {
                    for (int e = 0; e < NE; e++) {
                        pt[e] = 1.0f / (1.0f + expf(-pt[e]));
                        avg_p[e] += pt[e];
                    }
                } else {
                    float sum = 0.0f;
                    for (int e = 0; e < NE; e++) { pt[e] = expf(pt[e] - mx); sum += pt[e]; }
                    float inv = 1.0f / sum;
                    for (int e = 0; e < NE; e++) { pt[e] *= inv; avg_p[e] += pt[e]; }
                }
            }
            int32_t sh_ids[64];
            float   sh_sc[64];
            for (int k = 0; k < TOPK; k++) { sh_ids[k] = -1; sh_sc[k] = -1e30f; }
            for (int e = 0; e < NE; e++) {
                float sel = avg_p[e] / (float)n + (L->router_bias ? L->router_bias[e] : 0.0f);
                if (sel > sh_sc[TOPK - 1]) {
                    int p0 = TOPK - 1;
                    while (p0 > 0 && sel > sh_sc[p0 - 1]) {
                        sh_sc[p0] = sh_sc[p0 - 1]; sh_ids[p0] = sh_ids[p0 - 1];
                        p0--;
                    }
                    sh_sc[p0] = sel; sh_ids[p0] = e;
                }
            }
            for (int t = 0; t < n; t++) {
                const float *pt = probs + (size_t)t * (size_t)NE;
                int32_t *ti = top_ids + (size_t)t * (size_t)TOPK;
                float   *tw = top_wts + (size_t)t * (size_t)TOPK;
                float s = 0.0f;
                for (int k = 0; k < TOPK; k++) { ti[k] = sh_ids[k]; tw[k] = pt[sh_ids[k]]; s += tw[k]; }
                if (m->spec.norm_topk_prob) {
                    if (s < 6.103515625e-5f) s = 6.103515625e-5f;
                    float inv = 1.0f / s;
                    for (int k = 0; k < TOPK; k++) tw[k] *= inv;
                }
                if (m->spec.expert_weights_scale > 0.0f && m->spec.expert_weights_scale != 1.0f) {
                    for (int k = 0; k < TOPK; k++) tw[k] *= m->spec.expert_weights_scale;
                }
            }
            free(probs);
            return;
        }
    }
    V4MoeRouteCtx rc = { m, L, m->router_logits, n, top_ids, top_wts };
    if (n >= 4 && tripi_runtime_get_active_threads(m->rt) > 1) tripi_v4_parallel(m->rt, v4_moe_route_task, &rc);
    else v4_moe_route_task(0, 1, &rc);
}

/* ============================================================================
 * 5. M=1 Work-Stealing MoE, Packed USMMLA/SMMLA Microkernels & Batched MoE
 * ============================================================================ */

static inline void v4_moe_act_mul_row(const float *g, const float *u, float *dst, int n, int act_type) {
    int i = 0;
    if (act_type == 1) {
#if defined(__aarch64__)
        const float32x4_t zero = vdupq_n_f32(0.0f);
        for (; i + 4 <= n; i += 4) {
            vst1q_f32(dst + i, vmulq_f32(vmaxq_f32(vld1q_f32(g + i), zero), vld1q_f32(u + i)));
        }
#endif
        for (; i < n; i++) dst[i] = (g[i] > 0.0f ? g[i] : 0.0f) * u[i];
    } else {
#if defined(__aarch64__)
        for (; i + 4 <= n; i += 4) {
            float32x4_t vg = vld1q_f32(g + i);
            vst1q_f32(dst + i, vmulq_f32(tripi_silu_f32x4(vg), vld1q_f32(u + i)));
        }
#endif
        for (; i < n; i++) dst[i] = tripi_silu_f32(g[i]) * u[i];
    }
}

typedef struct {
    TriPiV4Moe            *m;
    const TriPiV4MoeLayer *L;
    const int32_t         *top_ids;
    const float           *top_wts;
    int                    n_exp;
    int                    phase;
    TriPiQ8KBlock         *mid_q8k;
    TriPiQ80Block         *mid_q80;
    float                 *mid_f32;
    int                    mid_q8k_stride;
    int                    mid_q80_stride;
    _Atomic int            next_job;
} V4MoeM1Ctx;

static void v4_moe_m1_task(int tid, int nt, void *p) {
    (void)tid; (void)nt;
    V4MoeM1Ctx *c = (V4MoeM1Ctx *)p;
    TriPiV4Moe *m = c->m;
    const TriPiV4MoeLayer *L = c->L;
    const int H = m->spec.H, FF = L->ff_exp;
    const size_t rb_g = tripi_ggml_row_bytes(L->tgate, H);
    const size_t rb_u = tripi_ggml_row_bytes(L->tup,   H);
    const size_t rb_d = tripi_ggml_row_bytes(L->tdown, FF);

    if (c->phase == 0) {
        const int down_f32 = v4_moe_fmt_uses_f32(L->tdown);
        const int down_q80 = (!down_f32 && v4_moe_fmt_uses_q80(L->tdown, FF));
        const int qblk = down_q80 ? 32 : 256;
        const int can_fuse = (!down_f32 && FF >= qblk && (FF % qblk) == 0);
        const int n_chunks = can_fuse ? ((FF / qblk <= 4) ? (FF / qblk) : 4) : ((FF >= 16) ? 4 : 1);
        const int nq_ff = FF / 4;
        const int total = c->n_exp * n_chunks;
        while (1) {
            int job = atomic_fetch_add_explicit(&c->next_job, 1, memory_order_relaxed);
            if (job >= total) break;
            int k = job / n_chunks;
            int h = job % n_chunks;
            int e = c->top_ids[k];
            if (e < 0 || e >= m->spec.NE) continue;
            int r0, r1;
            if (can_fuse) {
                int nb_tot = FF / qblk;
                r0 = ((nb_tot * h) / n_chunks) * qblk;
                r1 = ((nb_tot * (h + 1)) / n_chunks) * qblk;
            } else {
                r0 = (nq_ff * h / n_chunks) * 4;
                r1 = (h == n_chunks - 1) ? FF : ((nq_ff * (h + 1) / n_chunks) * 4);
            }
            const uint8_t *wg = L->wgate_exps + (size_t)e * (size_t)L->gate_stride;
            const uint8_t *wu = L->wup_exps   + (size_t)e * (size_t)L->up_stride;
            float *mid = c->mid_f32 + (size_t)k * (size_t)FF;
            int r = r0;
            for (; r + 4 <= r1; r += 4) {
                float g4[4], u4[4];
                v4_dot_4rows_quant(wg + (size_t)r * rb_g, wg + (size_t)(r + 1) * rb_g,
                                   wg + (size_t)(r + 2) * rb_g, wg + (size_t)(r + 3) * rb_g,
                                   L->tgate, H, m->h_buf, m->abuf.q8k, m->abuf.q80[0], g4);
                v4_dot_4rows_quant(wu + (size_t)r * rb_u, wu + (size_t)(r + 1) * rb_u,
                                   wu + (size_t)(r + 2) * rb_u, wu + (size_t)(r + 3) * rb_u,
                                   L->tup, H, m->h_buf, m->abuf.q8k, m->abuf.q80[0], u4);
                v4_moe_act_mul_row(g4, u4, mid + r, 4, m->spec.act_type);
            }
            for (; r < r1; r++) {
                float gv = v4_dot_1row_quant(wg + (size_t)r * rb_g, L->tgate, H, m->h_buf, m->abuf.q8k, m->abuf.q80[0]);
                float uv = v4_dot_1row_quant(wu + (size_t)r * rb_u, L->tup,   H, m->h_buf, m->abuf.q8k, m->abuf.q80[0]);
                mid[r] = (m->spec.act_type == 1) ? ((gv > 0.0f ? gv : 0.0f) * uv) : (tripi_silu_f32(gv) * uv);
            }
            if (can_fuse && r1 > r0) {
                if (down_q80) tripi_quant_row_q8_0(mid + r0, r1 - r0, c->mid_q80 + (size_t)k * (size_t)c->mid_q80_stride + r0 / 32);
                else          tripi_quant_row_q8_k(mid + r0, r1 - r0, c->mid_q8k + (size_t)k * (size_t)c->mid_q8k_stride + r0 / 256);
            }
        }
    } else {
        const int n_chunks = (H >= 16) ? 4 : 1;
        const int nq_h = H / 4;
        const int total = c->n_exp * n_chunks;
        while (1) {
            int job = atomic_fetch_add_explicit(&c->next_job, 1, memory_order_relaxed);
            if (job >= total) break;
            int k = job / n_chunks;
            int h = job % n_chunks;
            int e = c->top_ids[k];
            float wt = c->top_wts[k];
            int r0 = (nq_h * h / n_chunks) * 4;
            int r1 = (h == n_chunks - 1) ? H : ((nq_h * (h + 1) / n_chunks) * 4);
            float *dst = m->thr_acc + (size_t)k * (size_t)H;
            if (e < 0 || e >= m->spec.NE) {
                memset(dst + r0, 0, (size_t)(r1 - r0) * sizeof(float));
                continue;
            }
            const uint8_t *wd = L->wdown_exps + (size_t)e * (size_t)L->down_stride;
            const float         *mf  = c->mid_f32 + (size_t)k * (size_t)FF;
            const TriPiQ8KBlock *mq  = c->mid_q8k + (size_t)k * (size_t)c->mid_q8k_stride;
            const TriPiQ80Block *mq0 = c->mid_q80 + (size_t)k * (size_t)c->mid_q80_stride;
            int r = r0;
            for (; r + 4 <= r1; r += 4) {
                float d4[4];
                v4_dot_4rows_quant(wd + (size_t)r * rb_d, wd + (size_t)(r + 1) * rb_d,
                                   wd + (size_t)(r + 2) * rb_d, wd + (size_t)(r + 3) * rb_d,
                                   L->tdown, FF, mf, mq, mq0, d4);
                dst[r + 0] = wt * d4[0];
                dst[r + 1] = wt * d4[1];
                dst[r + 2] = wt * d4[2];
                dst[r + 3] = wt * d4[3];
            }
            for (; r < r1; r++) {
                dst[r] = wt * v4_dot_1row_quant(wd + (size_t)r * rb_d, L->tdown, FF, mf, mq, mq0);
            }
        }
    }
}

int v4_moe_int_run_m1_experts(
    TriPiV4Moe *m, const TriPiV4MoeLayer *L,
    const int32_t *top_ids, const float *top_wts, int topk
) {
    const int H = m->spec.H, FF = L->ff_exp;
    const int g_f32 = v4_moe_fmt_uses_f32(L->tgate);
    const int u_f32 = v4_moe_fmt_uses_f32(L->tup);
    const int g_q80 = (!g_f32 && v4_moe_fmt_uses_q80(L->tgate, H));
    const int u_q80 = (!u_f32 && v4_moe_fmt_uses_q80(L->tup,   H));
    const int need_q80 = (g_q80 || u_q80);
    const int need_q8k = ((!g_f32 && !g_q80) || (!u_f32 && !u_q80));

    if (need_q80 && H >= 32 && (H % 32) == 0) {
        tripi_quant_row_q8_0(m->h_buf, H, m->abuf.q80[0]);
    }
    if (need_q8k && H >= 256 && (H % 256) == 0) {
        tripi_quant_row_q8_k(m->h_buf, H, m->abuf.q8k);
    }

    const int need_ff = (FF > m->sm_max_ff) ? FF : ((m->sm_max_ff > 4096) ? m->sm_max_ff : 4096);
    if (!m->mid_f32_buf || !m->mid_q8k_buf || !m->mid_q80_buf || m->mid_cap_ff < need_ff) {
        const int q8k_st = (need_ff + 255) / 256;
        const int q80_st = (need_ff + 31) / 32;
        float         *nf = (float         *)v4_aligned_alloc(32u * (size_t)need_ff * sizeof(float));
        TriPiQ8KBlock *nk = (TriPiQ8KBlock *)v4_aligned_alloc(32u * (size_t)q8k_st  * sizeof(TriPiQ8KBlock));
        TriPiQ80Block *n0 = (TriPiQ80Block *)v4_aligned_alloc(32u * (size_t)q80_st  * sizeof(TriPiQ80Block));
        if (!nf || !nk || !n0) {
            free(nf); free(nk); free(n0);
            m->stream_last_err = -12;
            return -1;
        }
        free(m->mid_f32_buf);
        free(m->mid_q8k_buf);
        free(m->mid_q80_buf);
        m->mid_f32_buf    = nf;
        m->mid_q8k_buf    = nk;
        m->mid_q80_buf    = n0;
        m->mid_cap_ff     = need_ff;
        m->mid_q8k_stride = q8k_st;
        m->mid_q80_stride = q80_st;
    }

    V4MoeM1Ctx mc;
    memset(&mc, 0, sizeof(mc));
    mc.m = m; mc.L = L; mc.top_ids = top_ids; mc.top_wts = top_wts; mc.n_exp = topk;
    mc.mid_f32 = m->mid_f32_buf; mc.mid_q8k = m->mid_q8k_buf; mc.mid_q80 = m->mid_q80_buf;
    mc.mid_q8k_stride = m->mid_q8k_stride;
    mc.mid_q80_stride = m->mid_q80_stride;
    mc.phase = 0;
    atomic_store(&mc.next_job, 0);
    tripi_v4_parallel(m->rt, v4_moe_m1_task, &mc);

    const int down_f32 = v4_moe_fmt_uses_f32(L->tdown);
    if (!down_f32) {
        const int down_q80 = v4_moe_fmt_uses_q80(L->tdown, FF);
        const int qblk = down_q80 ? 32 : 256;
        if (!(FF >= qblk && (FF % qblk) == 0)) {
            if (down_q80) {
                for (int k = 0; k < topk; k++) {
                    if (top_ids[k] >= 0 && top_ids[k] < m->spec.NE) {
                        tripi_quant_row_q8_0(m->mid_f32_buf + (size_t)k * (size_t)FF, FF,
                                             m->mid_q80_buf + (size_t)k * (size_t)mc.mid_q80_stride);
                    }
                }
            } else {
                for (int k = 0; k < topk; k++) {
                    if (top_ids[k] >= 0 && top_ids[k] < m->spec.NE) {
                        tripi_quant_row_q8_k(m->mid_f32_buf + (size_t)k * (size_t)FF, FF,
                                             m->mid_q8k_buf + (size_t)k * (size_t)mc.mid_q8k_stride);
                    }
                }
            }
        }
    }

    mc.phase = 1;
    atomic_store(&mc.next_job, 0);
    tripi_v4_parallel(m->rt, v4_moe_m1_task, &mc);
    return 0;
}

void v4_moe_int_reduce_m1_acc(float *dst, const float *thr_acc, int topk, int H) {
    for (int k = 0; k < topk; k++) {
        v4_add_vec_f32(dst, thr_acc + (size_t)k * (size_t)H, H);
    }
}

static inline void v4_moe_usmmla_2rows_dispatch_m16(
    const uint8_t *w0, const uint8_t *w1, int fmt, int K, int mc,
    const int8_t *xq, const float *xs, const float *xm, float o0[16], float o1[16]
) {
    if (fmt == TRIPI_GGML_Q4_K) v4_q4k_usmmla_2rows_m16(w0, w1, K, mc, xq, xs, xm, o0, o1);
    else                        v4_q5k_usmmla_2rows_m16(w0, w1, K, mc, xq, xs, xm, o0, o1);
}

static __attribute__((noinline)) void v4_moe_gemm_q4g32_local_m4(
    const uint8_t * restrict w_base, int N, int K, int m_rows,
    const int8_t * restrict xq, const float * restrict xs_us, const float * restrict xsum_us,
    float * restrict y, int y_stride
) {
    const int nb = K / 32, n_b2 = nb / 2, nq = N / 4;
#if defined(__aarch64__)
    const int has_p1 = (m_rows > 2);
    const uint8x16_t vmask = vdupq_n_u8(0x0F);
    for (int q = 0; q < nq; q++) {
        const int r = q * 4;
        const uint8_t *wp = w_base + (size_t)q * (size_t)n_b2 * 160u;
        float32x4_t vf0_0 = vdupq_n_f32(0), vf0_1 = vdupq_n_f32(0);
        float32x4_t vf1_0 = vdupq_n_f32(0), vf1_1 = vdupq_n_f32(0);
        for (int b2 = 0; b2 < n_b2; b2++) {
            const uint8_t *p = wp + (size_t)b2 * 160u;
            __builtin_prefetch(p + 320, 0, 0);
            float16x8_t va16 = vld1q_f16((const __fp16 *)(p + 128));
            float16x8_t vb16 = vld1q_f16((const __fp16 *)(p + 144));
            float32x4_t aa = vcvt_f32_f16(vget_low_f16(va16));
            float32x4_t ab = vcvt_f32_f16(vget_high_f16(va16));
            float32x4_t ba = vcvt_f32_f16(vget_low_f16(vb16));
            float32x4_t bb = vcvt_f32_f16(vget_high_f16(vb16));
            for (int sub = 0; sub < 2; sub++) {
                __asm__ volatile("" : "+r"(sub));
                const int bi = b2 * 2 + sub;
                const uint8_t *ps = p + sub * 64;
                float32x4_t as = (sub == 0) ? aa : ab;
                float32x4_t bs = (sub == 0) ? ba : bb;
                float32x4_t a_lo = vzip1q_f32(as, as), a_hi = vzip2q_f32(as, as);
                float32x4_t b_lo = vzip1q_f32(bs, bs), b_hi = vzip2q_f32(bs, bs);
                uint8x16_t p0_01 = vld1q_u8(ps + 0),  p0_23 = vld1q_u8(ps + 16);
                uint8x16_t p1_01 = vld1q_u8(ps + 32), p1_23 = vld1q_u8(ps + 48);
                uint8x16_t u0 = vandq_u8(p0_01, vmask), u1 = vshrq_n_u8(p0_01, 4);
                uint8x16_t u2 = vandq_u8(p0_23, vmask), u3 = vshrq_n_u8(p0_23, 4);
                uint8x16_t v0 = vandq_u8(p1_01, vmask), v1 = vshrq_n_u8(p1_01, 4);
                uint8x16_t v2 = vandq_u8(p1_23, vmask), v3 = vshrq_n_u8(p1_23, 4);
                {
                    const int8_t *x = xq + (size_t)bi * 64u;
                    int8x16_t x0 = vld1q_s8(x + 0), x1 = vld1q_s8(x + 16), x2 = vld1q_s8(x + 32), x3 = vld1q_s8(x + 48);
                    int32x4_t d0 = vusmmlaq_s32(vusmmlaq_s32(vusmmlaq_s32(vusmmlaq_s32(vdupq_n_s32(0), u0, x0), u1, x1), u2, x2), u3, x3);
                    int32x4_t d1 = vusmmlaq_s32(vusmmlaq_s32(vusmmlaq_s32(vusmmlaq_s32(vdupq_n_s32(0), v0, x0), v1, x1), v2, x2), v3, x3);
                    float32x4_t xs  = vld1q_f32(xs_us   + (size_t)bi * 4u);
                    float32x4_t xsm = vld1q_f32(xsum_us + (size_t)bi * 4u);
                    vf0_0 = vaddq_f32(vf0_0, vfmaq_f32(vmulq_f32(b_lo, xsm), vcvtq_f32_s32(d0), vmulq_f32(a_lo, xs)));
                    vf1_0 = vaddq_f32(vf1_0, vfmaq_f32(vmulq_f32(b_hi, xsm), vcvtq_f32_s32(d1), vmulq_f32(a_hi, xs)));
                }
                if (has_p1) {
                    const int8_t *x = xq + (size_t)(nb + bi) * 64u;
                    int8x16_t x0 = vld1q_s8(x + 0), x1 = vld1q_s8(x + 16), x2 = vld1q_s8(x + 32), x3 = vld1q_s8(x + 48);
                    int32x4_t d0 = vusmmlaq_s32(vusmmlaq_s32(vusmmlaq_s32(vusmmlaq_s32(vdupq_n_s32(0), u0, x0), u1, x1), u2, x2), u3, x3);
                    int32x4_t d1 = vusmmlaq_s32(vusmmlaq_s32(vusmmlaq_s32(vusmmlaq_s32(vdupq_n_s32(0), v0, x0), v1, x1), v2, x2), v3, x3);
                    float32x4_t xs  = vld1q_f32(xs_us   + (size_t)(nb + bi) * 4u);
                    float32x4_t xsm = vld1q_f32(xsum_us + (size_t)(nb + bi) * 4u);
                    vf0_1 = vaddq_f32(vf0_1, vfmaq_f32(vmulq_f32(b_lo, xsm), vcvtq_f32_s32(d0), vmulq_f32(a_lo, xs)));
                    vf1_1 = vaddq_f32(vf1_1, vfmaq_f32(vmulq_f32(b_hi, xsm), vcvtq_f32_s32(d1), vmulq_f32(a_hi, xs)));
                }
            }
        }
        vst1q_f32(y + (size_t)0 * (size_t)y_stride + r, vuzp1q_f32(vf0_0, vf1_0));
        if (m_rows > 1) vst1q_f32(y + (size_t)1 * (size_t)y_stride + r, vuzp2q_f32(vf0_0, vf1_0));
        if (m_rows > 2) vst1q_f32(y + (size_t)2 * (size_t)y_stride + r, vuzp1q_f32(vf0_1, vf1_1));
        if (m_rows > 3) vst1q_f32(y + (size_t)3 * (size_t)y_stride + r, vuzp2q_f32(vf0_1, vf1_1));
    }
#else
    for (int q = 0; q < nq; q++) {
        const int r = q * 4;
        const uint8_t *wp = w_base + (size_t)q * (size_t)n_b2 * 160u;
        float acc[4][4];
        memset(acc, 0, sizeof(acc));
        for (int b2 = 0; b2 < n_b2; b2++) {
            const uint8_t *p = wp + (size_t)b2 * 160u;
            uint16_t pa[8], pb[8];
            memcpy(pa, p + 128, 16);
            memcpy(pb, p + 144, 16);
            for (int sub = 0; sub < 2; sub++) {
                const int bi = b2 * 2 + sub;
                const uint8_t *ps = p + sub * 64;
                uint8_t u4[4][32];
                for (int pair = 0; pair < 2; pair++) {
                    const uint8_t *pp = ps + pair * 32;
                    for (int k = 0; k < 8; k++) {
                        u4[pair * 2][0  + k]     = pp[0  + k] & 0x0Fu;
                        u4[pair * 2][8  + k]     = pp[0  + k] >> 4;
                        u4[pair * 2 + 1][0  + k] = pp[8  + k] & 0x0Fu;
                        u4[pair * 2 + 1][8  + k] = pp[8  + k] >> 4;
                        u4[pair * 2][16 + k]     = pp[16 + k] & 0x0Fu;
                        u4[pair * 2][24 + k]     = pp[16 + k] >> 4;
                        u4[pair * 2 + 1][16 + k] = pp[24 + k] & 0x0Fu;
                        u4[pair * 2 + 1][24 + k] = pp[24 + k] >> 4;
                    }
                }
                float af[4], bf[4];
                for (int ri = 0; ri < 4; ri++) {
                    af[ri] = tripi_fp16_to_f32(pa[sub * 4 + ri]);
                    bf[ri] = tripi_fp16_to_f32(pb[sub * 4 + ri]);
                }
                for (int m = 0; m < m_rows; m++) {
                    const int mp = m / 2, lane = m & 1;
                    const int8_t *xp = xq + ((size_t)mp * (size_t)nb + (size_t)bi) * 64u;
                    const float xs   = xs_us  [((size_t)mp * (size_t)nb + (size_t)bi) * 4u + (size_t)lane];
                    const float xsm  = xsum_us[((size_t)mp * (size_t)nb + (size_t)bi) * 4u + (size_t)lane];
                    int8_t xr[32];
                    for (int c = 0; c < 4; c++) memcpy(xr + c * 8, xp + c * 16 + lane * 8, 8);
                    for (int ri = 0; ri < 4; ri++) {
                        int32_t dot = 0;
                        for (int k = 0; k < 32; k++) dot += (int32_t)u4[ri][k] * (int32_t)xr[k];
                        acc[m][ri] += (float)dot * af[ri] * xs + bf[ri] * xsm;
                    }
                }
            }
        }
        for (int m = 0; m < m_rows; m++) {
            for (int ri = 0; ri < 4; ri++) y[(size_t)m * (size_t)y_stride + r + ri] = acc[m][ri];
        }
    }
#endif
}

static __attribute__((noinline)) void v4_moe_gemm_q8i8mm4_local_m8(
    const uint8_t * restrict w_base, int N, int K, int m_rows,
    const int8_t * restrict xq, const float * restrict xs_us,
    float * restrict y, int y_stride
) {
    const int nb = K / 32, n_b2 = nb / 2, nq = N / 4;
#if defined(__aarch64__)
    const int mpairs = (m_rows + 1) / 2;
    for (int q = 0; q < nq; q++) {
        const int r = q * 4;
        const uint8_t *wp = w_base + (size_t)q * (size_t)n_b2 * 272u;
        float32x4_t vf0_0 = vdupq_n_f32(0), vf0_1 = vdupq_n_f32(0), vf0_2 = vdupq_n_f32(0), vf0_3 = vdupq_n_f32(0);
        float32x4_t vf1_0 = vdupq_n_f32(0), vf1_1 = vdupq_n_f32(0), vf1_2 = vdupq_n_f32(0), vf1_3 = vdupq_n_f32(0);
        for (int b2 = 0; b2 < n_b2; b2++) {
            const uint8_t *p = wp + (size_t)b2 * 272u;
            __builtin_prefetch(p + 544, 0, 0);
            float16x8_t vs16 = vld1q_f16((const __fp16 *)(p + 256));
            float32x4_t sa = vcvt_f32_f16(vget_low_f16(vs16));
            float32x4_t sb = vcvt_f32_f16(vget_high_f16(vs16));
            for (int sub = 0; sub < 2; sub++) {
                __asm__ volatile("" : "+r"(sub));
                const int bi = b2 * 2 + sub;
                float32x4_t sc = (sub == 0) ? sa : sb;
                float32x4_t s0 = vcombine_f32(vget_low_f32(sc),  vget_low_f32(sc));
                float32x4_t s1 = vcombine_f32(vget_high_f32(sc), vget_high_f32(sc));
                const int8_t *w0 = (const int8_t *)(p + sub * 128);
                const int8_t *w1 = w0 + 64;
                int8x16_t u0 = vld1q_s8(w0 + 0), u1 = vld1q_s8(w0 + 16), u2 = vld1q_s8(w0 + 32), u3 = vld1q_s8(w0 + 48);
                int8x16_t v0 = vld1q_s8(w1 + 0), v1 = vld1q_s8(w1 + 16), v2 = vld1q_s8(w1 + 32), v3 = vld1q_s8(w1 + 48);
                for (int mp = 0; mp < mpairs; mp++) {
                    const int8_t *x = xq + ((size_t)mp * (size_t)nb + (size_t)bi) * 64u;
                    int8x16_t x0 = vld1q_s8(x + 0), x1 = vld1q_s8(x + 16), x2 = vld1q_s8(x + 32), x3 = vld1q_s8(x + 48);
                    int32x4_t a0 = vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), x0, u0), x1, u1), x2, u2), x3, u3);
                    int32x4_t a1 = vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), x0, v0), x1, v1), x2, v2), x3, v3);
                    float32x4_t xu = vld1q_f32(xs_us + ((size_t)mp * (size_t)nb + (size_t)bi) * 4u);
                    float32x4_t xs = vzip1q_f32(xu, xu);
                    if (mp == 0)      { vf0_0 = vfmaq_f32(vf0_0, vcvtq_f32_s32(a0), vmulq_f32(xs, s0)); vf1_0 = vfmaq_f32(vf1_0, vcvtq_f32_s32(a1), vmulq_f32(xs, s1)); }
                    else if (mp == 1) { vf0_1 = vfmaq_f32(vf0_1, vcvtq_f32_s32(a0), vmulq_f32(xs, s0)); vf1_1 = vfmaq_f32(vf1_1, vcvtq_f32_s32(a1), vmulq_f32(xs, s1)); }
                    else if (mp == 2) { vf0_2 = vfmaq_f32(vf0_2, vcvtq_f32_s32(a0), vmulq_f32(xs, s0)); vf1_2 = vfmaq_f32(vf1_2, vcvtq_f32_s32(a1), vmulq_f32(xs, s1)); }
                    else              { vf0_3 = vfmaq_f32(vf0_3, vcvtq_f32_s32(a0), vmulq_f32(xs, s0)); vf1_3 = vfmaq_f32(vf1_3, vcvtq_f32_s32(a1), vmulq_f32(xs, s1)); }
                }
            }
        }
        vst1q_f32(y + (size_t)0 * (size_t)y_stride + r, vcombine_f32(vget_low_f32(vf0_0),  vget_low_f32(vf1_0)));
        if (m_rows > 1) vst1q_f32(y + (size_t)1 * (size_t)y_stride + r, vcombine_f32(vget_high_f32(vf0_0), vget_high_f32(vf1_0)));
        if (m_rows > 2) vst1q_f32(y + (size_t)2 * (size_t)y_stride + r, vcombine_f32(vget_low_f32(vf0_1),  vget_low_f32(vf1_1)));
        if (m_rows > 3) vst1q_f32(y + (size_t)3 * (size_t)y_stride + r, vcombine_f32(vget_high_f32(vf0_1), vget_high_f32(vf1_1)));
        if (m_rows > 4) vst1q_f32(y + (size_t)4 * (size_t)y_stride + r, vcombine_f32(vget_low_f32(vf0_2),  vget_low_f32(vf1_2)));
        if (m_rows > 5) vst1q_f32(y + (size_t)5 * (size_t)y_stride + r, vcombine_f32(vget_high_f32(vf0_2), vget_high_f32(vf1_2)));
        if (m_rows > 6) vst1q_f32(y + (size_t)6 * (size_t)y_stride + r, vcombine_f32(vget_low_f32(vf0_3),  vget_low_f32(vf1_3)));
        if (m_rows > 7) vst1q_f32(y + (size_t)7 * (size_t)y_stride + r, vcombine_f32(vget_high_f32(vf0_3), vget_high_f32(vf1_3)));
    }
#else
    for (int q = 0; q < nq; q++) {
        const int r = q * 4;
        const uint8_t *wp = w_base + (size_t)q * (size_t)n_b2 * 272u;
        float acc[8][4];
        memset(acc, 0, sizeof(acc));
        for (int b2 = 0; b2 < n_b2; b2++) {
            const uint8_t *p = wp + (size_t)b2 * 272u;
            uint16_t ps[8];
            memcpy(ps, p + 256, 16);
            for (int sub = 0; sub < 2; sub++) {
                const int bi = b2 * 2 + sub;
                int8_t wq[4][32];
                for (int pair = 0; pair < 2; pair++) {
                    const int8_t *src = (const int8_t *)(p + sub * 128 + pair * 64);
                    for (int c = 0; c < 4; c++) {
                        memcpy(wq[pair * 2]     + c * 8, src + c * 16 + 0, 8);
                        memcpy(wq[pair * 2 + 1] + c * 8, src + c * 16 + 8, 8);
                    }
                }
                float sf[4];
                for (int ri = 0; ri < 4; ri++) sf[ri] = tripi_fp16_to_f32(ps[sub * 4 + ri]);
                for (int m = 0; m < m_rows; m++) {
                    const int mp = m / 2, lane = m & 1;
                    const int8_t *xp = xq + ((size_t)mp * (size_t)nb + (size_t)bi) * 64u;
                    const float xs   = xs_us[((size_t)mp * (size_t)nb + (size_t)bi) * 4u + (size_t)lane];
                    int8_t xr[32];
                    for (int c = 0; c < 4; c++) memcpy(xr + c * 8, xp + c * 16 + lane * 8, 8);
                    for (int ri = 0; ri < 4; ri++) {
                        int32_t dot = 0;
                        for (int k = 0; k < 32; k++) dot += (int32_t)wq[ri][k] * (int32_t)xr[k];
                        acc[m][ri] += (float)dot * sf[ri] * xs;
                    }
                }
            }
        }
        for (int m = 0; m < m_rows; m++) {
            for (int ri = 0; ri < 4; ri++) y[(size_t)m * (size_t)y_stride + r + ri] = acc[m][ri];
        }
    }
#endif
}

typedef struct {
    TriPiV4Moe            *m;
    const TriPiV4MoeLayer *L;
    const int32_t         *exp_off;
    const int32_t         *exp_tok;
    const float           *exp_wt;
    const int32_t         *act_exps;
    int                    n_act, exp_lo, exp_hi, n_tok;
    float                 *out_accum;
    const float           *m_in_f32;
    float                 *thr_out;
    _Atomic int            next_e;
    int                    det_static;
} V4MoeBatchCtx;

static void v4_moe_batch_task(int tid, int nt, void *p) {
    V4MoeBatchCtx *c = (V4MoeBatchCtx *)p;
    TriPiV4Moe *m = c->m;
    const TriPiV4MoeLayer *L = c->L;
    const int H = m->spec.H, FF = L->ff_exp;
    const int nb_H = H / 256, nb_FF = FF / 256;
    const int nb32_H = H / 32, nb32_FF = FF / 32;
    const size_t rb_g = tripi_ggml_row_bytes(L->tgate, H);
    const size_t rb_u = tripi_ggml_row_bytes(L->tup,   H);
    const size_t rb_d = tripi_ggml_row_bytes(L->tdown, FF);
    float *my_out = c->thr_out + (size_t)tid * (size_t)c->n_tok * (size_t)H;
    memset(my_out, 0, (size_t)c->n_tok * (size_t)H * sizeof(float));

    const int gu_packed    = (L->wgate_pf_exps && L->tgate_pf == TRIPI_V4_FMT_Q4_G32 &&
                              L->wup_pf_exps   && L->tup_pf   == TRIPI_V4_FMT_Q4_G32);
    const int dn_packed_q8 = (L->wdown_pf_exps && L->tdown_pf == TRIPI_V4_FMT_Q8_I8MM4);
    const int dn_packed_q4 = (L->wdown_pf_exps && L->tdown_pf == TRIPI_V4_FMT_Q4_G32);
    const int gu_usmmla    = (!gu_packed && (L->tgate == TRIPI_GGML_Q4_K || L->tgate == TRIPI_GGML_Q5_K) &&
                              (L->tup == TRIPI_GGML_Q4_K || L->tup == TRIPI_GGML_Q5_K) && (FF & 1) == 0);
    const int dn_usmmla    = (!dn_packed_q8 && !dn_packed_q4 &&
                              (L->tdown == TRIPI_GGML_Q4_K || L->tdown == TRIPI_GGML_Q5_K) && (H & 1) == 0);
    const int gu_f32       = (v4_moe_fmt_uses_f32(L->tgate) || v4_moe_fmt_uses_f32(L->tup));
    const int dn_f32       = v4_moe_fmt_uses_f32(L->tdown);
    const int gu_need_q80  = (!gu_packed && !gu_usmmla &&
                              (v4_moe_fmt_uses_q80(L->tgate, H) || v4_moe_fmt_uses_q80(L->tup, H)));
    const int gu_need_q8k  = (!gu_packed && !gu_usmmla &&
                              ((!v4_moe_fmt_uses_f32(L->tgate) && !v4_moe_fmt_uses_q80(L->tgate, H)) ||
                               (!v4_moe_fmt_uses_f32(L->tup)   && !v4_moe_fmt_uses_q80(L->tup, H))));
    const int dn_need_q80  = (!dn_packed_q8 && !dn_packed_q4 && !dn_usmmla && !dn_f32 &&
                              v4_moe_fmt_uses_q80(L->tdown, FF));
    const int dn_need_q8k  = (!dn_packed_q8 && !dn_packed_q4 && !dn_usmmla && !dn_f32 && !dn_need_q80);
    const int gu_iq_smmla  = (!gu_packed && !gu_usmmla && v4_fmt_uses_iq_smmla(L->tgate, H) &&
                              v4_fmt_uses_iq_smmla(L->tup, H) && (FF & 1) == 0);
    const int dn_iq_smmla  = (!dn_packed_q8 && !dn_packed_q4 && !dn_usmmla &&
                              v4_fmt_uses_iq_smmla(L->tdown, FF) && (H & 1) == 0);
    const int gu_iq4nl_m16 = (!gu_packed && !gu_usmmla && !gu_iq_smmla &&
                              L->tgate == TRIPI_GGML_IQ4_NL && L->tup == TRIPI_GGML_IQ4_NL && (FF & 1) == 0);
    const int dn_iq4nl_m16 = (!dn_packed_q8 && !dn_packed_q4 && !dn_usmmla && !dn_iq_smmla &&
                              L->tdown == TRIPI_GGML_IQ4_NL && (H & 1) == 0);
    const int step_m = (dn_packed_q4) ? 4 :
                       (((gu_iq_smmla || gu_usmmla || gu_iq4nl_m16) &&
                         (dn_iq_smmla || dn_usmmla || dn_iq4nl_m16)) ? 16 : 8);

    const TriPiV4MoeBatchScratch *bs = &m->batch_scratch;
    uint8_t *tbase = (uint8_t *)bs->slab + (size_t)tid * bs->per_thr_bytes;
    const int x8_stride  = bs->x8_stride;
    const int m8_stride  = bs->m8_stride;
    const int x80_stride = bs->x80_stride;
    const int m80_stride = bs->m80_stride;
    TriPiQ8KBlock *x8       = (TriPiQ8KBlock *)(tbase + bs->off_x8);
    TriPiQ8KBlock *m8       = (TriPiQ8KBlock *)(tbase + bs->off_m8);
    TriPiQ80Block *x80      = (TriPiQ80Block *)(tbase + bs->off_x80);
    TriPiQ80Block *m80      = (TriPiQ80Block *)(tbase + bs->off_m80);
    float         *x_f32_16 = (float         *)(tbase + bs->off_x_f32);
    int8_t        *xq_h     = (int8_t        *)(tbase + bs->off_xq_h);
    float         *xs_h     = (float         *)(tbase + bs->off_xs_h);
    float         *xm_h     = (float         *)(tbase + bs->off_xm_h);
    int8_t        *xq_f     = (int8_t        *)(tbase + bs->off_xq_f);
    float         *xs_f     = (float         *)(tbase + bs->off_xs_f);
    float         *xm_f     = (float         *)(tbase + bs->off_xm_f);
    float         *gate_b   = (float         *)(tbase + bs->off_gate_b);
    float         *up_b     = (float         *)(tbase + bs->off_up_b);
    float         *mid8     = (float         *)(tbase + bs->off_mid8);
    float         *dn_b     = (float         *)(tbase + bs->off_dn_b);

    int local_step = 0;
    while (1) {
        int idx_e;
        if (c->det_static) {
            int blk = local_step++;
            int lane = (blk & 1) ? (nt - 1 - tid) : tid;
            idx_e = blk * nt + lane;
        } else {
            idx_e = atomic_fetch_add_explicit(&c->next_e, 1, memory_order_relaxed);
        }
        int e;
        if (c->act_exps) {
            if (idx_e >= c->n_act) break;
            e = c->act_exps[idx_e];
        } else {
            if (idx_e >= c->exp_hi) break;
            e = idx_e;
        }
        const int s0 = c->exp_off[e], s1 = c->exp_off[e + 1];
        if (s0 >= s1) continue;
        const uint8_t *wg    = L->wgate_exps + (size_t)e * (size_t)L->gate_stride;
        const uint8_t *wu    = L->wup_exps   + (size_t)e * (size_t)L->up_stride;
        const uint8_t *wd    = L->wdown_exps + (size_t)e * (size_t)L->down_stride;
        const uint8_t *wg_pf = L->wgate_pf_exps ? (L->wgate_pf_exps + (size_t)e * (size_t)L->gate_pf_stride) : NULL;
        const uint8_t *wu_pf = L->wup_pf_exps   ? (L->wup_pf_exps   + (size_t)e * (size_t)L->up_pf_stride)   : NULL;
        const uint8_t *wd_pf = L->wdown_pf_exps ? (L->wdown_pf_exps + (size_t)e * (size_t)L->down_pf_stride) : NULL;

        for (int idx = s0; idx < s1; idx += step_m) {
            const int mc = (s1 - idx < step_m) ? (s1 - idx) : step_m;
            int toks[16];
            float wts[16];
            for (int t = 0; t < mc; t++) {
                toks[t] = c->exp_tok[idx + t];
                wts[t]  = c->exp_wt[idx + t];
                if (gu_packed || gu_usmmla || gu_f32) {
                    memcpy(x_f32_16 + (size_t)t * (size_t)H,
                           c->m_in_f32 + (size_t)toks[t] * (size_t)H, (size_t)H * sizeof(float));
                }
                if (gu_need_q8k && nb_H > 0) {
                    memcpy(x8 + (size_t)t * (size_t)x8_stride,
                           m->m_q8k + (size_t)toks[t] * (size_t)nb_H, (size_t)nb_H * sizeof(TriPiQ8KBlock));
                }
                if (gu_need_q80 && nb32_H > 0) {
                    tripi_quant_row_q8_0(c->m_in_f32 + (size_t)toks[t] * (size_t)H, H,
                                         x80 + (size_t)t * (size_t)x80_stride);
                }
            }

            if (gu_packed) {
                v4_quant_q4k_usmmla_acts(x_f32_16, mc, H, xq_h, xs_h, xm_h);
                const int m0 = (mc < 4) ? mc : 4;
                v4_moe_gemm_q4g32_local_m4(wg_pf, FF, H, m0, xq_h, xs_h, xm_h, gate_b, FF);
                v4_moe_gemm_q4g32_local_m4(wu_pf, FF, H, m0, xq_h, xs_h, xm_h, up_b,   FF);
                if (mc > 4) {
                    v4_moe_gemm_q4g32_local_m4(wg_pf, FF, H, mc - 4,
                                               xq_h + (size_t)2 * (size_t)nb32_H * 64u,
                                               xs_h + (size_t)2 * (size_t)nb32_H * 4u,
                                               xm_h + (size_t)2 * (size_t)nb32_H * 4u,
                                               gate_b + (size_t)4 * (size_t)FF, FF);
                    v4_moe_gemm_q4g32_local_m4(wu_pf, FF, H, mc - 4,
                                               xq_h + (size_t)2 * (size_t)nb32_H * 64u,
                                               xs_h + (size_t)2 * (size_t)nb32_H * 4u,
                                               xm_h + (size_t)2 * (size_t)nb32_H * 4u,
                                               up_b + (size_t)4 * (size_t)FF, FF);
                }
                for (int t = 0; t < mc; t++) {
                    v4_moe_act_mul_row(gate_b + (size_t)t * (size_t)FF, up_b + (size_t)t * (size_t)FF,
                                       mid8 + (size_t)t * (size_t)FF, FF, m->spec.act_type);
                }
            } else if (gu_usmmla) {
                v4_quant_q4k_usmmla_acts(x_f32_16, mc, H, xq_h, xs_h, xm_h);
                for (int r = 0; r < FF; r += 2) {
                    float g0[16], g1[16], u0[16], u1[16];
                    v4_moe_usmmla_2rows_dispatch_m16(wg + (size_t)r * rb_g, wg + (size_t)(r + 1) * rb_g, L->tgate, H, mc, xq_h, xs_h, xm_h, g0, g1);
                    v4_moe_usmmla_2rows_dispatch_m16(wu + (size_t)r * rb_u, wu + (size_t)(r + 1) * rb_u, L->tup,   H, mc, xq_h, xs_h, xm_h, u0, u1);
                    for (int t = 0; t < mc; t++) {
                        gate_b[(size_t)t * (size_t)FF + r]     = g0[t];
                        gate_b[(size_t)t * (size_t)FF + r + 1] = g1[t];
                        up_b[(size_t)t * (size_t)FF + r]       = u0[t];
                        up_b[(size_t)t * (size_t)FF + r + 1]   = u1[t];
                    }
                }
                for (int t = 0; t < mc; t++) {
                    v4_moe_act_mul_row(gate_b + (size_t)t * (size_t)FF, up_b + (size_t)t * (size_t)FF,
                                       mid8 + (size_t)t * (size_t)FF, FF, m->spec.act_type);
                }
            } else if (mc == 1 && (FF & 3) == 0) {
                float *mt = mid8;
                for (int r = 0; r < FF; r += 4) {
                    float g4[4], u4[4];
                    v4_dot_4rows_quant(wg + (size_t)r * rb_g, wg + (size_t)(r + 1) * rb_g,
                                       wg + (size_t)(r + 2) * rb_g, wg + (size_t)(r + 3) * rb_g,
                                       L->tgate, H, x_f32_16, x8, x80, g4);
                    v4_dot_4rows_quant(wu + (size_t)r * rb_u, wu + (size_t)(r + 1) * rb_u,
                                       wu + (size_t)(r + 2) * rb_u, wu + (size_t)(r + 3) * rb_u,
                                       L->tup, H, x_f32_16, x8, x80, u4);
                    v4_moe_act_mul_row(g4, u4, mt + r, 4, m->spec.act_type);
                }
            } else if (mc > 1 && gu_iq_smmla) {
                v4_pack_q8k_smmla_m16(x8, x8_stride, nb_H, mc, xq_h, xs_h);
                if (L->tgate == TRIPI_V4_FMT_Q3K_FAST && L->tup == TRIPI_V4_FMT_Q3K_FAST && (FF & 3) == 0) {
                    for (int r = 0; r < FF; r += 4) {
                        float g0[16], g1[16], g2[16], g3[16], u0[16], u1[16], u2[16], u3[16];
                        v4_q3kf_smmla_4rows_m16(wg + (size_t)r * rb_g, nb_H, mc, xq_h, xs_h, g0, g1, g2, g3);
                        v4_q3kf_smmla_4rows_m16(wu + (size_t)r * rb_u, nb_H, mc, xq_h, xs_h, u0, u1, u2, u3);
                        for (int t = 0; t < mc; t++) {
                            float *gt = gate_b + (size_t)t * (size_t)FF + r;
                            float *ut = up_b   + (size_t)t * (size_t)FF + r;
                            gt[0] = g0[t]; gt[1] = g1[t]; gt[2] = g2[t]; gt[3] = g3[t];
                            ut[0] = u0[t]; ut[1] = u1[t]; ut[2] = u2[t]; ut[3] = u3[t];
                        }
                    }
                } else {
                    for (int r = 0; r < FF; r += 2) {
                        float g0[16], g1[16], u0[16], u1[16];
                        v4_iq_smmla_2rows_dispatch(wg + (size_t)r * rb_g, wg + (size_t)(r + 1) * rb_g, L->tgate, nb_H, mc, xq_h, xs_h, g0, g1);
                        v4_iq_smmla_2rows_dispatch(wu + (size_t)r * rb_u, wu + (size_t)(r + 1) * rb_u, L->tup,   nb_H, mc, xq_h, xs_h, u0, u1);
                        for (int t = 0; t < mc; t++) {
                            gate_b[(size_t)t * (size_t)FF + r]     = g0[t];
                            gate_b[(size_t)t * (size_t)FF + r + 1] = g1[t];
                            up_b[(size_t)t * (size_t)FF + r]       = u0[t];
                            up_b[(size_t)t * (size_t)FF + r + 1]   = u1[t];
                        }
                    }
                }
                for (int t = 0; t < mc; t++) {
                    v4_moe_act_mul_row(gate_b + (size_t)t * (size_t)FF, up_b + (size_t)t * (size_t)FF,
                                       mid8 + (size_t)t * (size_t)FF, FF, m->spec.act_type);
                }
            } else if (mc > 1 && gu_iq4nl_m16) {
                v4_pack_q80_smmla_m8(x80, x80_stride, nb32_H, mc, xq_h, xs_h);
                for (int r = 0; r < FF; r += 2) {
                    float g0[16], g1[16], u0[16], u1[16];
                    v4_iq4nl_smmla_2rows_m16(wg + (size_t)r * rb_g, wg + (size_t)(r + 1) * rb_g, nb32_H, mc, xq_h, xs_h, g0, g1);
                    v4_iq4nl_smmla_2rows_m16(wu + (size_t)r * rb_u, wu + (size_t)(r + 1) * rb_u, nb32_H, mc, xq_h, xs_h, u0, u1);
                    for (int t = 0; t < mc; t++) {
                        gate_b[(size_t)t * (size_t)FF + r]     = g0[t];
                        gate_b[(size_t)t * (size_t)FF + r + 1] = g1[t];
                        up_b[(size_t)t * (size_t)FF + r]       = u0[t];
                        up_b[(size_t)t * (size_t)FF + r + 1]   = u1[t];
                    }
                }
                for (int t = 0; t < mc; t++) {
                    v4_moe_act_mul_row(gate_b + (size_t)t * (size_t)FF, up_b + (size_t)t * (size_t)FF,
                                       mid8 + (size_t)t * (size_t)FF, FF, m->spec.act_type);
                }
            } else {
                for (int r = 0; r < FF; r++) {
                    float g8[8], u8[8];
                    v4_gemm_1row_m8_quant(wg + (size_t)r * rb_g, L->tgate, H, mc, x_f32_16, x8, x8_stride, x80, x80_stride, g8);
                    v4_gemm_1row_m8_quant(wu + (size_t)r * rb_u, L->tup,   H, mc, x_f32_16, x8, x8_stride, x80, x80_stride, u8);
                    for (int t = 0; t < mc; t++) {
                        gate_b[(size_t)t * (size_t)FF + r] = g8[t];
                        up_b[(size_t)t * (size_t)FF + r]   = u8[t];
                    }
                }
                for (int t = 0; t < mc; t++) {
                    v4_moe_act_mul_row(gate_b + (size_t)t * (size_t)FF, up_b + (size_t)t * (size_t)FF,
                                       mid8 + (size_t)t * (size_t)FF, FF, m->spec.act_type);
                }
            }

            if (dn_packed_q8 || dn_packed_q4) {
                v4_quant_q4k_usmmla_acts(mid8, mc, FF, xq_f, xs_f, xm_f);
                if (dn_packed_q8) v4_moe_gemm_q8i8mm4_local_m8(wd_pf, H, FF, mc, xq_f, xs_f, dn_b, H);
                else              v4_moe_gemm_q4g32_local_m4(wd_pf, H, FF, mc, xq_f, xs_f, xm_f, dn_b, H);
                for (int t = 0; t < mc; t++) {
                    v4_add_vec_scaled_f32(my_out + (size_t)toks[t] * (size_t)H, dn_b + (size_t)t * (size_t)H, H, wts[t]);
                }
            } else if (dn_usmmla) {
                v4_quant_q4k_usmmla_acts(mid8, mc, FF, xq_f, xs_f, xm_f);
                for (int r = 0; r < H; r += 2) {
                    float d0[16], d1[16];
                    v4_moe_usmmla_2rows_dispatch_m16(wd + (size_t)r * rb_d, wd + (size_t)(r + 1) * rb_d, L->tdown, FF, mc, xq_f, xs_f, xm_f, d0, d1);
                    for (int t = 0; t < mc; t++) {
                        my_out[(size_t)toks[t] * (size_t)H + r]     += wts[t] * d0[t];
                        my_out[(size_t)toks[t] * (size_t)H + r + 1] += wts[t] * d1[t];
                    }
                }
            } else if (mc == 1 && (H & 3) == 0) {
                if (dn_need_q80)      tripi_quant_row_q8_0(mid8, FF, m80);
                else if (dn_need_q8k) tripi_quant_row_q8_k(mid8, FF, m8);
                float *dst = my_out + (size_t)toks[0] * (size_t)H;
                const float wt0 = wts[0];
                for (int r = 0; r < H; r += 4) {
                    float d4[4];
                    v4_dot_4rows_quant(wd + (size_t)r * rb_d, wd + (size_t)(r + 1) * rb_d,
                                       wd + (size_t)(r + 2) * rb_d, wd + (size_t)(r + 3) * rb_d,
                                       L->tdown, FF, mid8, m8, m80, d4);
                    dst[r + 0] += wt0 * d4[0];
                    dst[r + 1] += wt0 * d4[1];
                    dst[r + 2] += wt0 * d4[2];
                    dst[r + 3] += wt0 * d4[3];
                }
            } else if (mc > 1 && dn_iq_smmla) {
                for (int t = 0; t < mc; t++) tripi_quant_row_q8_k(mid8 + (size_t)t * (size_t)FF, FF, m8 + (size_t)t * (size_t)m8_stride);
                v4_pack_q8k_smmla_m16(m8, m8_stride, nb_FF, mc, xq_f, xs_f);
                if (L->tdown == TRIPI_V4_FMT_Q3K_FAST && (H & 3) == 0) {
                    for (int r = 0; r < H; r += 4) {
                        float d0[16], d1[16], d2[16], d3[16];
                        v4_q3kf_smmla_4rows_m16(wd + (size_t)r * rb_d, nb_FF, mc, xq_f, xs_f, d0, d1, d2, d3);
                        for (int t = 0; t < mc; t++) {
                            float *dst = my_out + (size_t)toks[t] * (size_t)H + r;
                            float wt = wts[t];
                            dst[0] += wt * d0[t]; dst[1] += wt * d1[t]; dst[2] += wt * d2[t]; dst[3] += wt * d3[t];
                        }
                    }
                } else {
                    for (int r = 0; r < H; r += 2) {
                        float d0[16], d1[16];
                        v4_iq_smmla_2rows_dispatch(wd + (size_t)r * rb_d, wd + (size_t)(r + 1) * rb_d, L->tdown, nb_FF, mc, xq_f, xs_f, d0, d1);
                        for (int t = 0; t < mc; t++) {
                            my_out[(size_t)toks[t] * (size_t)H + r]     += wts[t] * d0[t];
                            my_out[(size_t)toks[t] * (size_t)H + r + 1] += wts[t] * d1[t];
                        }
                    }
                }
            } else if (mc > 1 && dn_iq4nl_m16) {
                for (int t = 0; t < mc; t++) tripi_quant_row_q8_0(mid8 + (size_t)t * (size_t)FF, FF, m80 + (size_t)t * (size_t)m80_stride);
                v4_pack_q80_smmla_m8(m80, m80_stride, nb32_FF, mc, xq_f, xs_f);
                for (int r = 0; r < H; r += 2) {
                    float d0[16], d1[16];
                    v4_iq4nl_smmla_2rows_m16(wd + (size_t)r * rb_d, wd + (size_t)(r + 1) * rb_d, nb32_FF, mc, xq_f, xs_f, d0, d1);
                    for (int t = 0; t < mc; t++) {
                        my_out[(size_t)toks[t] * (size_t)H + r]     += wts[t] * d0[t];
                        my_out[(size_t)toks[t] * (size_t)H + r + 1] += wts[t] * d1[t];
                    }
                }
            } else {
                if (dn_need_q80) {
                    for (int t = 0; t < mc; t++) tripi_quant_row_q8_0(mid8 + (size_t)t * (size_t)FF, FF, m80 + (size_t)t * (size_t)m80_stride);
                } else if (dn_need_q8k) {
                    for (int t = 0; t < mc; t++) tripi_quant_row_q8_k(mid8 + (size_t)t * (size_t)FF, FF, m8  + (size_t)t * (size_t)m8_stride);
                }
                for (int r = 0; r < H; r++) {
                    float d8[8];
                    v4_gemm_1row_m8_quant(wd + (size_t)r * rb_d, L->tdown, FF, mc, mid8, m8, m8_stride, m80, m80_stride, d8);
                    for (int t = 0; t < mc; t++) {
                        my_out[(size_t)toks[t] * (size_t)H + r] += wts[t] * d8[t];
                    }
                }
            }
        }
    }
}

typedef struct {
    const float   *slot_out;
    const int32_t *rank_to_slot;
    float         *out_accum;
    int            n_tok, H, topk;
} V4MoeSlotReduceCtx;

static void v4_moe_slot_reduce_task(int tid, int nt, void *p) {
    const V4MoeSlotReduceCtx *c = (const V4MoeSlotReduceCtx *)p;
    const int H = c->H, topk = c->topk;
    const int n16 = H / 16;
    int h0, h1;
    if (n16 >= nt) {
        h0 = ((n16 * tid) / nt) * 16;
        h1 = (tid == nt - 1) ? H : (((n16 * (tid + 1)) / nt) * 16);
    } else {
        const int n4 = H / 4;
        h0 = ((n4 * tid) / nt) * 4;
        h1 = (tid == nt - 1) ? H : (((n4 * (tid + 1)) / nt) * 4);
    }
    if (h0 >= h1) return;
    for (int t = 0; t < c->n_tok; t++) {
        const int32_t *r2s = c->rank_to_slot + (size_t)t * (size_t)topk;
        float *dst = c->out_accum + (size_t)t * (size_t)H;
        int h = h0;
#if defined(__aarch64__)
        for (; h + 4 <= h1; h += 4) {
            float32x4_t acc = vld1q_f32(dst + h);
            for (int k = 0; k < topk; k++) {
                const int ps = r2s[k];
                if (ps >= 0) acc = vaddq_f32(acc, vld1q_f32(c->slot_out + (size_t)ps * (size_t)H + h));
            }
            vst1q_f32(dst + h, acc);
        }
#endif
        for (; h < h1; h++) {
            float acc = dst[h];
            for (int k = 0; k < topk; k++) {
                const int ps = r2s[k];
                if (ps >= 0) acc += c->slot_out[(size_t)ps * (size_t)H + h];
            }
            dst[h] = acc;
        }
    }
}

typedef struct {
    TriPiV4Moe            *m;
    const TriPiV4MoeLayer *L;
    const float           *m_in;
    const int32_t         *exp_tok;
    const float           *exp_wt;
    const int32_t         *act_e;
    const int32_t         *act_a;
    const int32_t         *act_mc;
    const int32_t         *act_mp_off;
    int                    n_act, n_multi, n_tok, phase;
    int                    gu_packed, dn_packed_q8, dn_packed_q4;
    int                    gu_usmmla, gu_iq_smmla, dn_usmmla, dn_iq_smmla, dn_need_q80;
    int                    fused_single, det_reduce;
    float                 *thr_out;
    float                 *slot_out;
    _Atomic int            next_job;
} V4MoeSmCtx;

static void v4_moe_sm_task(int tid, int nt, void *p) {
    V4MoeSmCtx *c = (V4MoeSmCtx *)p;
    TriPiV4Moe *m = c->m;
    const TriPiV4MoeLayer *L = c->L;
    const int H = m->spec.H, FF = L->ff_exp;
    const int nb_H = H / 256, nb32_H = H / 32, nb_ff = FF / 256, nb32_ff = FF / 32;
    const size_t rb_g = tripi_ggml_row_bytes(L->tgate, H);
    const size_t rb_u = tripi_ggml_row_bytes(L->tup,   H);
    const size_t rb_d = tripi_ggml_row_bytes(L->tdown, FF);

    if (c->phase == 0) {
        const int n_work = c->fused_single ? c->n_multi : c->n_act;
        if (n_work <= 0) return;
        const int n_chunks = (FF >= 256) ? 4 : 2;
        const int nq_ff = FF / 4;
        const int total_jobs = n_work * n_chunks;
        while (1) {
            int job = atomic_fetch_add_explicit(&c->next_job, 1, memory_order_relaxed);
            if (job >= total_jobs) break;
            int ae = job / n_chunks, ch = job % n_chunks;
            int e  = c->act_e[ae], a = c->act_a[ae], mc = c->act_mc[ae];
            int r0 = (nq_ff * ch / n_chunks) * 4, r1 = (nq_ff * (ch + 1) / n_chunks) * 4;
            const uint8_t *wg = L->wgate_exps + (size_t)e * (size_t)L->gate_stride;
            const uint8_t *wu = L->wup_exps   + (size_t)e * (size_t)L->up_stride;
            if (mc == 1) {
                int tok0 = c->exp_tok[a];
                const float         *xf_0  = c->m_in  + (size_t)tok0 * (size_t)H;
                const TriPiQ8KBlock *x8_0  = m->m_q8k + (size_t)tok0 * (size_t)nb_H;
                const TriPiQ80Block *x80_0 = m->m_q80 + (size_t)tok0 * (size_t)nb32_H;
                float *mid = m->sm_mid_f32 + (size_t)a * (size_t)FF;
                for (int r = r0; r < r1; r += 4) {
                    float g4[4], u4[4];
                    v4_dot_4rows_quant(wg + (size_t)r * rb_g, wg + (size_t)(r + 1) * rb_g,
                                       wg + (size_t)(r + 2) * rb_g, wg + (size_t)(r + 3) * rb_g,
                                       L->tgate, H, xf_0, x8_0, x80_0, g4);
                    v4_dot_4rows_quant(wu + (size_t)r * rb_u, wu + (size_t)(r + 1) * rb_u,
                                       wu + (size_t)(r + 2) * rb_u, wu + (size_t)(r + 3) * rb_u,
                                       L->tup, H, xf_0, x8_0, x80_0, u4);
                    v4_moe_act_mul_row(g4, u4, mid + r, 4, m->spec.act_type);
                }
            } else if (c->gu_packed) {
                int mp_off = c->act_mp_off[ae];
                const int rc = r1 - r0;
                const int8_t *xq = m->sm_xq_h + (size_t)mp_off * 2u * (size_t)H;
                const float  *xs = m->sm_xs_h + (size_t)mp_off * (size_t)nb32_H * 4u;
                const float  *xm = m->sm_xm_h + (size_t)mp_off * (size_t)nb32_H * 4u;
                const size_t qoff = (size_t)(r0 / 4) * (size_t)(H / 64) * 160u;
                const uint8_t *wgp = L->wgate_pf_exps + (size_t)e * (size_t)L->gate_pf_stride + qoff;
                const uint8_t *wup = L->wup_pf_exps   + (size_t)e * (size_t)L->up_pf_stride   + qoff;
                const TriPiV4MoeBatchScratch *bs = &m->batch_scratch;
                uint8_t *tbase = (uint8_t *)bs->slab + (size_t)tid * bs->per_thr_bytes;
                float *gb = (float *)(tbase + bs->off_gate_b);
                float *ub = (float *)(tbase + bs->off_up_b);
                const int m0 = (mc < 4) ? mc : 4;
                v4_moe_gemm_q4g32_local_m4(wgp, rc, H, m0, xq, xs, xm, gb, rc);
                v4_moe_gemm_q4g32_local_m4(wup, rc, H, m0, xq, xs, xm, ub, rc);
                if (mc > 4) {
                    v4_moe_gemm_q4g32_local_m4(wgp, rc, H, mc - 4,
                                               xq + (size_t)2 * (size_t)nb32_H * 64u,
                                               xs + (size_t)2 * (size_t)nb32_H * 4u,
                                               xm + (size_t)2 * (size_t)nb32_H * 4u,
                                               gb + (size_t)4 * (size_t)rc, rc);
                    v4_moe_gemm_q4g32_local_m4(wup, rc, H, mc - 4,
                                               xq + (size_t)2 * (size_t)nb32_H * 64u,
                                               xs + (size_t)2 * (size_t)nb32_H * 4u,
                                               xm + (size_t)2 * (size_t)nb32_H * 4u,
                                               ub + (size_t)4 * (size_t)rc, rc);
                }
                for (int t = 0; t < mc; t++) {
                    v4_moe_act_mul_row(gb + (size_t)t * (size_t)rc, ub + (size_t)t * (size_t)rc,
                                       m->sm_mid_f32 + (size_t)(a + t) * (size_t)FF + r0, rc, m->spec.act_type);
                }
            } else if (c->gu_usmmla) {
                int mp_off = c->act_mp_off[ae];
                const int8_t *xq = m->sm_xq_h + (size_t)mp_off * 2u * (size_t)H;
                const float  *xs = m->sm_xs_h + (size_t)mp_off * (size_t)nb32_H * 4u;
                const float  *xm = m->sm_xm_h + (size_t)mp_off * (size_t)nb32_H * 4u;
                for (int r = r0; r < r1; r += 4) {
                    float ga0[16], ga1[16], gb0[16], gb1[16], ua0[16], ua1[16], ub0[16], ub1[16];
                    v4_moe_usmmla_2rows_dispatch_m16(wg + (size_t)r * rb_g,       wg + (size_t)(r + 1) * rb_g, L->tgate, H, mc, xq, xs, xm, ga0, ga1);
                    v4_moe_usmmla_2rows_dispatch_m16(wg + (size_t)(r + 2) * rb_g, wg + (size_t)(r + 3) * rb_g, L->tgate, H, mc, xq, xs, xm, gb0, gb1);
                    v4_moe_usmmla_2rows_dispatch_m16(wu + (size_t)r * rb_u,       wu + (size_t)(r + 1) * rb_u, L->tup,   H, mc, xq, xs, xm, ua0, ua1);
                    v4_moe_usmmla_2rows_dispatch_m16(wu + (size_t)(r + 2) * rb_u, wu + (size_t)(r + 3) * rb_u, L->tup,   H, mc, xq, xs, xm, ub0, ub1);
                    for (int t = 0; t < mc; t++) {
                        float g4[4] = { ga0[t], ga1[t], gb0[t], gb1[t] };
                        float u4[4] = { ua0[t], ua1[t], ub0[t], ub1[t] };
                        v4_moe_act_mul_row(g4, u4, m->sm_mid_f32 + (size_t)(a + t) * (size_t)FF + r, 4, m->spec.act_type);
                    }
                }
            } else {
                int mp_off = c->act_mp_off[ae];
                const int8_t *xq = m->sm_xq_h + (size_t)mp_off * 2u * (size_t)H;
                const float  *xs = m->sm_xs_h + (size_t)mp_off * (size_t)nb_H * 4u;
                for (int r = r0; r < r1; r += 4) {
                    float ga0[16], ga1[16], gb0[16], gb1[16], ua0[16], ua1[16], ub0[16], ub1[16];
                    if (L->tgate == TRIPI_V4_FMT_Q3K_FAST) {
                        v4_q3kf_smmla_4rows_m16(wg + (size_t)r * rb_g, nb_H, mc, xq, xs, ga0, ga1, gb0, gb1);
                    } else {
                        v4_iq_smmla_2rows_dispatch(wg + (size_t)r * rb_g,       wg + (size_t)(r + 1) * rb_g, L->tgate, nb_H, mc, xq, xs, ga0, ga1);
                        v4_iq_smmla_2rows_dispatch(wg + (size_t)(r + 2) * rb_g, wg + (size_t)(r + 3) * rb_g, L->tgate, nb_H, mc, xq, xs, gb0, gb1);
                    }
                    if (L->tup == TRIPI_V4_FMT_Q3K_FAST) {
                        v4_q3kf_smmla_4rows_m16(wu + (size_t)r * rb_u, nb_H, mc, xq, xs, ua0, ua1, ub0, ub1);
                    } else {
                        v4_iq_smmla_2rows_dispatch(wu + (size_t)r * rb_u,       wu + (size_t)(r + 1) * rb_u, L->tup,   nb_H, mc, xq, xs, ua0, ua1);
                        v4_iq_smmla_2rows_dispatch(wu + (size_t)(r + 2) * rb_u, wu + (size_t)(r + 3) * rb_u, L->tup,   nb_H, mc, xq, xs, ub0, ub1);
                    }
                    for (int t = 0; t < mc; t++) {
                        float g4[4] = { ga0[t], ga1[t], gb0[t], gb1[t] };
                        float u4[4] = { ua0[t], ua1[t], ub0[t], ub1[t] };
                        v4_moe_act_mul_row(g4, u4, m->sm_mid_f32 + (size_t)(a + t) * (size_t)FF + r, 4, m->spec.act_type);
                    }
                }
            }
        }
    } else if (c->phase == 1) {
        const int n_work = c->fused_single ? c->n_multi : c->n_act;
        for (int ae = tid; ae < n_work; ae += nt) {
            int a = c->act_a[ae], mc = c->act_mc[ae];
            if (mc == 1) {
                if (c->dn_need_q80) tripi_quant_row_q8_0(m->sm_mid_f32 + (size_t)a * (size_t)FF, FF, m->sm_mid_q80 + (size_t)a * (size_t)nb32_ff);
                else                tripi_quant_row_q8_k(m->sm_mid_f32 + (size_t)a * (size_t)FF, FF, m->sm_mid_q8k + (size_t)a * (size_t)nb_ff);
            } else {
                int mp_off = c->act_mp_off[ae];
                if (c->dn_usmmla || c->dn_packed_q8 || c->dn_packed_q4) {
                    v4_quant_q4k_usmmla_acts(
                        m->sm_mid_f32 + (size_t)a * (size_t)FF, mc, FF,
                        m->sm_xq_f + (size_t)mp_off * 2u * (size_t)FF,
                        m->sm_xs_f + (size_t)mp_off * (size_t)nb32_ff * 4u,
                        m->sm_xm_f + (size_t)mp_off * (size_t)nb32_ff * 4u
                    );
                } else {
                    for (int t = 0; t < mc; t++) {
                        tripi_quant_row_q8_k(m->sm_mid_f32 + (size_t)(a + t) * (size_t)FF, FF,
                                             m->sm_mid_q8k + (size_t)(a + t) * (size_t)nb_ff);
                    }
                    v4_pack_q8k_smmla_m16(
                        m->sm_mid_q8k + (size_t)a * (size_t)nb_ff, nb_ff, nb_ff, mc,
                        m->sm_xq_f + (size_t)mp_off * 2u * (size_t)FF,
                        m->sm_xs_f + (size_t)mp_off * (size_t)nb_ff * 4u
                    );
                }
            }
        }
    } else {
        const int n_chunks = 4;
        const int nq_h = H / 4;
        const int multi_jobs = c->fused_single ? (c->n_multi * n_chunks) : (c->n_act * n_chunks);
        const int total_jobs = c->fused_single ? (multi_jobs + (c->n_act - c->n_multi)) : multi_jobs;
        const int det = c->det_reduce;
        float *my_out = det ? NULL : (c->thr_out + (size_t)tid * (size_t)c->n_tok * (size_t)H);
        if (!det) memset(my_out, 0, (size_t)c->n_tok * (size_t)H * sizeof(float));
        const TriPiV4MoeBatchScratch *bs = &m->batch_scratch;
        uint8_t *tbase = (uint8_t *)bs->slab + (size_t)tid * bs->per_thr_bytes;
        float         *mid_s = (float         *)(tbase + bs->off_mid8);
        TriPiQ8KBlock *mq_s  = (TriPiQ8KBlock *)(tbase + bs->off_m8);
        TriPiQ80Block *mq0_s = (TriPiQ80Block *)(tbase + bs->off_m80);
        float         *db    = (float         *)(tbase + bs->off_dn_b);
        while (1) {
            int job = atomic_fetch_add_explicit(&c->next_job, 1, memory_order_relaxed);
            if (job >= total_jobs) break;
            if (c->fused_single && job >= multi_jobs) {
                int ae = c->n_multi + (job - multi_jobs);
                int e  = c->act_e[ae], a = c->act_a[ae];
                int tok0 = c->exp_tok[a];
                float wt0 = c->exp_wt[a];
                const uint8_t *wg = L->wgate_exps + (size_t)e * (size_t)L->gate_stride;
                const uint8_t *wu = L->wup_exps   + (size_t)e * (size_t)L->up_stride;
                const uint8_t *wd = L->wdown_exps + (size_t)e * (size_t)L->down_stride;
                const float         *xf_0  = c->m_in  + (size_t)tok0 * (size_t)H;
                const TriPiQ8KBlock *x8_0  = m->m_q8k + (size_t)tok0 * (size_t)nb_H;
                const TriPiQ80Block *x80_0 = m->m_q80 + (size_t)tok0 * (size_t)nb32_H;
                for (int r = 0; r < FF; r += 4) {
                    float g4[4], u4[4];
                    v4_dot_4rows_quant(wg + (size_t)r * rb_g, wg + (size_t)(r + 1) * rb_g,
                                       wg + (size_t)(r + 2) * rb_g, wg + (size_t)(r + 3) * rb_g,
                                       L->tgate, H, xf_0, x8_0, x80_0, g4);
                    v4_dot_4rows_quant(wu + (size_t)r * rb_u, wu + (size_t)(r + 1) * rb_u,
                                       wu + (size_t)(r + 2) * rb_u, wu + (size_t)(r + 3) * rb_u,
                                       L->tup, H, xf_0, x8_0, x80_0, u4);
                    v4_moe_act_mul_row(g4, u4, mid_s + r, 4, m->spec.act_type);
                }
                if (c->dn_need_q80) tripi_quant_row_q8_0(mid_s, FF, mq0_s);
                else                tripi_quant_row_q8_k(mid_s, FF, mq_s);
                float *dst = det ? (c->slot_out + (size_t)a * (size_t)H) : (my_out + (size_t)tok0 * (size_t)H);
                for (int r = 0; r < H; r += 4) {
                    float d4[4];
                    v4_dot_4rows_quant(wd + (size_t)r * rb_d, wd + (size_t)(r + 1) * rb_d,
                                       wd + (size_t)(r + 2) * rb_d, wd + (size_t)(r + 3) * rb_d,
                                       L->tdown, FF, mid_s, mq_s, mq0_s, d4);
                    if (det) {
                        dst[r + 0] = d4[0] * wt0; dst[r + 1] = d4[1] * wt0;
                        dst[r + 2] = d4[2] * wt0; dst[r + 3] = d4[3] * wt0;
                    } else {
                        dst[r + 0] += d4[0] * wt0; dst[r + 1] += d4[1] * wt0;
                        dst[r + 2] += d4[2] * wt0; dst[r + 3] += d4[3] * wt0;
                    }
                }
                continue;
            }
            int ae = job / n_chunks, ch = job % n_chunks;
            int e  = c->act_e[ae], a = c->act_a[ae], mc = c->act_mc[ae];
            int r0 = (nq_h * ch / n_chunks) * 4, r1 = (nq_h * (ch + 1) / n_chunks) * 4;
            const uint8_t *wd = L->wdown_exps + (size_t)e * (size_t)L->down_stride;
            if (mc == 1) {
                int tok0 = c->exp_tok[a];
                float wt0 = c->exp_wt[a];
                const float         *mf  = m->sm_mid_f32 + (size_t)a * (size_t)FF;
                const TriPiQ8KBlock *mq  = m->sm_mid_q8k + (size_t)a * (size_t)nb_ff;
                const TriPiQ80Block *mq0 = m->sm_mid_q80 + (size_t)a * (size_t)nb32_ff;
                float *dst = det ? (c->slot_out + (size_t)a * (size_t)H) : (my_out + (size_t)tok0 * (size_t)H);
                for (int r = r0; r < r1; r += 4) {
                    float d4[4];
                    v4_dot_4rows_quant(wd + (size_t)r * rb_d, wd + (size_t)(r + 1) * rb_d,
                                       wd + (size_t)(r + 2) * rb_d, wd + (size_t)(r + 3) * rb_d,
                                       L->tdown, FF, mf, mq, mq0, d4);
                    if (det) {
                        dst[r + 0] = d4[0] * wt0; dst[r + 1] = d4[1] * wt0;
                        dst[r + 2] = d4[2] * wt0; dst[r + 3] = d4[3] * wt0;
                    } else {
                        dst[r + 0] += d4[0] * wt0; dst[r + 1] += d4[1] * wt0;
                        dst[r + 2] += d4[2] * wt0; dst[r + 3] += d4[3] * wt0;
                    }
                }
            } else {
                int mp_off = c->act_mp_off[ae];
                const int32_t *toks = c->exp_tok + a;
                const float   *wts  = c->exp_wt  + a;
                const int8_t  *xq   = m->sm_xq_f + (size_t)mp_off * 2u * (size_t)FF;
                if (c->dn_packed_q8 || c->dn_packed_q4) {
                    const int rc = r1 - r0;
                    const float *xs = m->sm_xs_f + (size_t)mp_off * (size_t)nb32_ff * 4u;
                    const float *xm = m->sm_xm_f + (size_t)mp_off * (size_t)nb32_ff * 4u;
                    const size_t qbytes = c->dn_packed_q8 ? (size_t)(FF / 64) * 272u : (size_t)(FF / 64) * 160u;
                    const uint8_t *wdp = L->wdown_pf_exps + (size_t)e * (size_t)L->down_pf_stride + (size_t)(r0 / 4) * qbytes;
                    if (c->dn_packed_q8) {
                        v4_moe_gemm_q8i8mm4_local_m8(wdp, rc, FF, mc, xq, xs, db, rc);
                    } else {
                        const int m0 = (mc < 4) ? mc : 4;
                        v4_moe_gemm_q4g32_local_m4(wdp, rc, FF, m0, xq, xs, xm, db, rc);
                        if (mc > 4) {
                            v4_moe_gemm_q4g32_local_m4(wdp, rc, FF, mc - 4,
                                                       xq + (size_t)2 * (size_t)nb32_ff * 64u,
                                                       xs + (size_t)2 * (size_t)nb32_ff * 4u,
                                                       xm + (size_t)2 * (size_t)nb32_ff * 4u,
                                                       db + (size_t)4 * (size_t)rc, rc);
                        }
                    }
                    for (int t = 0; t < mc; t++) {
                        float *dst = det ? (c->slot_out + (size_t)(a + t) * (size_t)H + r0)
                                         : (my_out + (size_t)toks[t] * (size_t)H + r0);
                        const float *src = db + (size_t)t * (size_t)rc;
                        if (det) {
                            for (int r = 0; r < rc; r++) dst[r] = src[r] * wts[t];
                        } else {
                            v4_add_vec_scaled_f32(dst, src, rc, wts[t]);
                        }
                    }
                } else if (c->dn_usmmla) {
                    const float *xs = m->sm_xs_f + (size_t)mp_off * (size_t)nb32_ff * 4u;
                    const float *xm = m->sm_xm_f + (size_t)mp_off * (size_t)nb32_ff * 4u;
                    for (int r = r0; r < r1; r += 2) {
                        float d0[16], d1[16];
                        v4_moe_usmmla_2rows_dispatch_m16(wd + (size_t)r * rb_d, wd + (size_t)(r + 1) * rb_d,
                                                         L->tdown, FF, mc, xq, xs, xm, d0, d1);
                        if (det) {
                            for (int t = 0; t < mc; t++) {
                                float *dst = c->slot_out + (size_t)(a + t) * (size_t)H;
                                dst[r]     = wts[t] * d0[t];
                                dst[r + 1] = wts[t] * d1[t];
                            }
                        } else {
                            for (int t = 0; t < mc; t++) {
                                my_out[(size_t)toks[t] * (size_t)H + r]     += wts[t] * d0[t];
                                my_out[(size_t)toks[t] * (size_t)H + r + 1] += wts[t] * d1[t];
                            }
                        }
                    }
                } else {
                    const float *xs = m->sm_xs_f + (size_t)mp_off * (size_t)nb_ff * 4u;
                    if (L->tdown == TRIPI_V4_FMT_Q3K_FAST) {
                        for (int r = r0; r < r1; r += 4) {
                            float d0[16], d1[16], d2[16], d3[16];
                            v4_q3kf_smmla_4rows_m16(wd + (size_t)r * rb_d, nb_ff, mc, xq, xs, d0, d1, d2, d3);
                            if (det) {
                                for (int t = 0; t < mc; t++) {
                                    float *dst = c->slot_out + (size_t)(a + t) * (size_t)H + r;
                                    float wt = wts[t];
                                    dst[0] = wt * d0[t]; dst[1] = wt * d1[t]; dst[2] = wt * d2[t]; dst[3] = wt * d3[t];
                                }
                            } else {
                                for (int t = 0; t < mc; t++) {
                                    float *dst = my_out + (size_t)toks[t] * (size_t)H + r;
                                    float wt = wts[t];
                                    dst[0] += wt * d0[t]; dst[1] += wt * d1[t]; dst[2] += wt * d2[t]; dst[3] += wt * d3[t];
                                }
                            }
                        }
                    } else {
                        for (int r = r0; r < r1; r += 2) {
                            float d0[16], d1[16];
                            v4_iq_smmla_2rows_dispatch(wd + (size_t)r * rb_d, wd + (size_t)(r + 1) * rb_d,
                                                       L->tdown, nb_ff, mc, xq, xs, d0, d1);
                            if (det) {
                                for (int t = 0; t < mc; t++) {
                                    float *dst = c->slot_out + (size_t)(a + t) * (size_t)H;
                                    dst[r]     = wts[t] * d0[t];
                                    dst[r + 1] = wts[t] * d1[t];
                                }
                            } else {
                                for (int t = 0; t < mc; t++) {
                                    my_out[(size_t)toks[t] * (size_t)H + r]     += wts[t] * d0[t];
                                    my_out[(size_t)toks[t] * (size_t)H + r + 1] += wts[t] * d1[t];
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

typedef struct {
    TriPiV4Moe  *m;
    const float *m_in;
    int          n_tok, H;
} V4MoePreqCtx;

static void v4_moe_preq_task(int tid, int nt, void *p) {
    V4MoePreqCtx *c = (V4MoePreqCtx *)p;
    const int nb_H = c->H / 256;
    for (int t = tid; t < c->n_tok; t += nt) {
        tripi_quant_row_q8_k(c->m_in + (size_t)t * (size_t)c->H, c->H,
                             c->m->m_q8k + (size_t)t * (size_t)nb_H);
    }
}

typedef struct {
    const float *thr_out;
    float       *out_accum;
    int          n_elems, n_thr;
} V4MoeReduceCtx;

static void v4_moe_reduce_task(int tid, int nt, void *p) {
    V4MoeReduceCtx *c = (V4MoeReduceCtx *)p;
    const int nq = c->n_elems / 4;
    const int i0 = ((nq * tid) / nt) * 4;
    const int i1 = (tid == nt - 1) ? c->n_elems : (((nq * (tid + 1)) / nt) * 4);
    int i = i0;
#if defined(__aarch64__)
    for (; i + 4 <= i1; i += 4) {
        float32x4_t acc = vld1q_f32(c->out_accum + i);
        for (int t = 0; t < c->n_thr; t++) {
            acc = vaddq_f32(acc, vld1q_f32(c->thr_out + (size_t)t * (size_t)c->n_elems + i));
        }
        vst1q_f32(c->out_accum + i, acc);
    }
#endif
    for (; i < i1; i++) {
        float acc = c->out_accum[i];
        for (int t = 0; t < c->n_thr; t++) acc += c->thr_out[(size_t)t * (size_t)c->n_elems + i];
        c->out_accum[i] = acc;
    }
}

static inline void v4_moe_reduce_thr_out(
    TriPiRuntime *rt, const float *thr_out, float *out_accum, int n_elems, int n_thr
) {
    if (n_thr < 1) n_thr = 1;
    if (n_elems >= 8192 && tripi_runtime_get_active_threads(rt) > 1) {
        V4MoeReduceCtx rc = { thr_out, out_accum, n_elems, n_thr };
        tripi_v4_parallel(rt, v4_moe_reduce_task, &rc);
    } else {
        for (int tid = 0; tid < n_thr; tid++) {
            v4_add_vec_f32(out_accum, thr_out + (size_t)tid * (size_t)n_elems, n_elems);
        }
    }
}

void tripi_v4_moe_run_experts_batch(
    TriPiV4Moe *m, int layer, const float *m_in, int n_tok,
    const int32_t *top_ids, const float *top_wts,
    int exp_lo, int exp_hi, float *out_accum
) {
    if (!m || !m->active || layer < 0 || layer >= m->spec.nl || !m_in || !top_ids || !top_wts || !out_accum || n_tok <= 0) return;
    const TriPiV4MoeLayer *L = &m->layers[layer];
    const int H = m->spec.H, NE = m->spec.NE, FF = L->ff_exp, TOPK = v4_moe_active_topk(m);
    const int nb_H = H / 256, nb32_H = H / 32;
    if (exp_lo < 0) exp_lo = 0;
    if (exp_hi <= 0 || exp_hi > NE) exp_hi = NE;

    const int gu_packed    = (L->wgate_pf_exps && L->tgate_pf == TRIPI_V4_FMT_Q4_G32 &&
                              L->wup_pf_exps   && L->tup_pf   == TRIPI_V4_FMT_Q4_G32);
    const int dn_packed_q8 = (L->wdown_pf_exps && L->tdown_pf == TRIPI_V4_FMT_Q8_I8MM4);
    const int dn_packed_q4 = (L->wdown_pf_exps && L->tdown_pf == TRIPI_V4_FMT_Q4_G32);
    const int dn_packed    = (dn_packed_q8 || dn_packed_q4);
    const int raw_gu_usmmla   = ((L->tgate == TRIPI_GGML_Q4_K || L->tgate == TRIPI_GGML_Q5_K) &&
                                 (L->tup   == TRIPI_GGML_Q4_K || L->tup   == TRIPI_GGML_Q5_K));
    const int raw_dn_usmmla   = (L->tdown == TRIPI_GGML_Q4_K || L->tdown == TRIPI_GGML_Q5_K);
    const int raw_gu_iq_smmla = (!raw_gu_usmmla && v4_fmt_uses_iq_smmla(L->tgate, H) &&
                                 v4_fmt_uses_iq_smmla(L->tup, H) && (FF & 3) == 0);
    const int raw_dn_iq_smmla = (!raw_dn_usmmla && v4_fmt_uses_iq_smmla(L->tdown, FF) && (H & 3) == 0);
    const int gu_usmmla       = (!gu_packed && raw_gu_usmmla);

    int32_t counts[512] = {0};
    int32_t exp_off[513];
    for (int i = 0; i < n_tok * TOPK; i++) {
        int e = top_ids[i];
        if (e >= exp_lo && e < exp_hi) counts[e]++;
    }
    exp_off[0] = 0;
    for (int e = 0; e < NE; e++) exp_off[e + 1] = exp_off[e] + counts[e];
    const int total = exp_off[NE];
    if (total == 0) return;

    if (v4_moe_batch_scratch_ensure(&m->batch_scratch, H, FF) != 0) {
        m->stream_last_err = -12;
        return;
    }

    int32_t *exp_tok = (m->moe_exp_tok && (size_t)total <= m->top_buf_cap) ? m->moe_exp_tok : (int32_t *)malloc((size_t)total * sizeof(int32_t));
    float   *exp_wt  = (m->moe_exp_wt  && (size_t)total <= m->top_buf_cap) ? m->moe_exp_wt  : (float   *)malloc((size_t)total * sizeof(float));
    float   *thr_out = (m->moe_thr_out && n_tok <= m->max_pf)
                       ? m->moe_thr_out
                       : (float *)v4_aligned_alloc((size_t)TRIPI_V4_MAX_THREADS * (size_t)n_tok * (size_t)H * sizeof(float));
    if (!exp_tok || !exp_wt || !thr_out) {
        if (thr_out && thr_out != m->moe_thr_out) free(thr_out);
        if (exp_tok && exp_tok != m->moe_exp_tok) free(exp_tok);
        if (exp_wt  && exp_wt  != m->moe_exp_wt)  free(exp_wt);
        m->stream_last_err = -12;
        return;
    }

    int32_t rank_to_slot[8 * 32];
    const int track_r2s = (n_tok <= 8 && TOPK <= 32);
    if (track_r2s) {
        for (int i = 0; i < n_tok * TOPK; i++) rank_to_slot[i] = -1;
    }
    int32_t cur[512];
    memcpy(cur, exp_off, (size_t)NE * sizeof(int32_t));
    for (int t = 0; t < n_tok; t++) {
        for (int k = 0; k < TOPK; k++) {
            int e = top_ids[t * TOPK + k];
            if (e >= exp_lo && e < exp_hi) {
                int p = cur[e]++;
                exp_tok[p] = t;
                exp_wt[p]  = top_wts[t * TOPK + k];
                if (track_r2s) rank_to_slot[t * TOPK + k] = p;
            }
        }
    }

    /* Fine-grained Small-M (2..8) MoE path */
    const int sm_pk_mode      = m->env_sm_packed;
    const int allow_sm_pk     = (sm_pk_mode == 1 && !m->in_verify);
    const int sm_gu_packed    = (allow_sm_pk && gu_packed);
    const int sm_dn_packed_q8 = (allow_sm_pk && dn_packed_q8);
    const int sm_dn_packed_q4 = (allow_sm_pk && dn_packed_q4);
    const int sm_gu_ok = (sm_pk_mode < 0) ? ((!gu_packed) && (raw_gu_usmmla || raw_gu_iq_smmla))
                                          : (sm_gu_packed || raw_gu_usmmla || raw_gu_iq_smmla);
    const int sm_dn_ok = (sm_pk_mode < 0) ? ((!dn_packed) && (raw_dn_usmmla || raw_dn_iq_smmla))
                                          : (sm_dn_packed_q8 || sm_dn_packed_q4 || raw_dn_usmmla || raw_dn_iq_smmla);
    if (n_tok >= 2 && n_tok <= 8 && total <= TRIPI_V4_MOE_SM_MAX_SLOTS && m->sm_mid_f32 &&
        FF <= m->sm_max_ff && (FF & 3) == 0 && (H & 3) == 0 && nb_H > 0 && sm_gu_ok && sm_dn_ok) {
        int32_t act_e[TRIPI_V4_MOE_SM_MAX_SLOTS], act_a[TRIPI_V4_MOE_SM_MAX_SLOTS];
        int32_t act_mc[TRIPI_V4_MOE_SM_MAX_SLOTS], act_mp_off[TRIPI_V4_MOE_SM_MAX_SLOTS];
        int n_act = 0, n_multi = 0, mp_sum = 0, max_mc = 0;
        for (int e = exp_lo; e < exp_hi; e++) {
            int mc = exp_off[e + 1] - exp_off[e];
            if (mc >= 2 && n_act < TRIPI_V4_MOE_SM_MAX_SLOTS) {
                act_e[n_act] = e; act_a[n_act] = exp_off[e]; act_mc[n_act] = mc; act_mp_off[n_act] = 0;
                if (mc > max_mc) max_mc = mc;
                n_act++; n_multi++;
            }
        }
        for (int i = 1; i < n_multi; i++) {
            int ke = act_e[i], ka = act_a[i], km = act_mc[i], j = i - 1;
            while (j >= 0 && act_mc[j] < km) {
                act_e[j + 1] = act_e[j]; act_a[j + 1] = act_a[j]; act_mc[j + 1] = act_mc[j];
                j--;
            }
            act_e[j + 1] = ke; act_a[j + 1] = ka; act_mc[j + 1] = km;
        }
        for (int i = 0; i < n_multi; i++) {
            act_mp_off[i] = mp_sum;
            mp_sum += (act_mc[i] + 1) / 2;
        }
        for (int e = exp_lo; e < exp_hi; e++) {
            int mc = exp_off[e + 1] - exp_off[e];
            if (mc == 1 && n_act < TRIPI_V4_MOE_SM_MAX_SLOTS) {
                act_e[n_act] = e; act_a[n_act] = exp_off[e]; act_mc[n_act] = 1; act_mp_off[n_act] = 0;
                n_act++;
            }
        }
        if (n_act > 0 && mp_sum <= TRIPI_V4_MOE_SM_MAX_PAIRS && max_mc <= 8) {
            const int sm_gu_usmmla   = (!sm_gu_packed && raw_gu_usmmla);
            const int sm_gu_iq_smmla = (!sm_gu_packed && !sm_gu_usmmla && raw_gu_iq_smmla);
            const int sm_dn_usmmla   = (!sm_dn_packed_q8 && !sm_dn_packed_q4 && raw_dn_usmmla);
            const int sm_dn_iq_smmla = (!sm_dn_packed_q8 && !sm_dn_packed_q4 && !sm_dn_usmmla && raw_dn_iq_smmla);
            const int n_single = n_act - n_multi;
            const int fused_single = (m->env_sm_fused_single && n_single >= tripi_runtime_get_active_threads(m->rt));

            for (int t = 0; t < n_tok; t++) {
                tripi_quant_row_q8_k(m_in + (size_t)t * (size_t)H, H, m->m_q8k + (size_t)t * (size_t)nb_H);
            }
            if (n_multi > 0) {
                const TriPiV4MoeBatchScratch *bs = &m->batch_scratch;
                uint8_t *tbase0 = (uint8_t *)bs->slab;
                if (sm_gu_packed || sm_gu_usmmla) {
                    float *xf = (float *)(tbase0 + bs->off_x_f32);
                    for (int ae = 0; ae < n_multi; ae++) {
                        int a = act_a[ae], mc = act_mc[ae], mp_off = act_mp_off[ae];
                        for (int t = 0; t < mc; t++) {
                            memcpy(xf + (size_t)t * (size_t)H, m_in + (size_t)exp_tok[a + t] * (size_t)H, (size_t)H * sizeof(float));
                        }
                        v4_quant_q4k_usmmla_acts(
                            xf, mc, H,
                            m->sm_xq_h + (size_t)mp_off * 2u * (size_t)H,
                            m->sm_xs_h + (size_t)mp_off * (size_t)nb32_H * 4u,
                            m->sm_xm_h + (size_t)mp_off * (size_t)nb32_H * 4u
                        );
                    }
                } else {
                    TriPiQ8KBlock *lx8 = (TriPiQ8KBlock *)(tbase0 + bs->off_x8);
                    const int x8_st = bs->x8_stride;
                    for (int ae = 0; ae < n_multi; ae++) {
                        int a = act_a[ae], mc = act_mc[ae], mp_off = act_mp_off[ae];
                        for (int t = 0; t < mc; t++) {
                            memcpy(lx8 + (size_t)t * (size_t)x8_st,
                                   m->m_q8k + (size_t)exp_tok[a + t] * (size_t)nb_H, (size_t)nb_H * sizeof(TriPiQ8KBlock));
                        }
                        v4_pack_q8k_smmla_m16(lx8, x8_st, nb_H, mc,
                                              m->sm_xq_h + (size_t)mp_off * 2u * (size_t)H,
                                              m->sm_xs_h + (size_t)mp_off * (size_t)nb_H * 4u);
                    }
                }
            }
            V4MoeSmCtx sc;
            memset(&sc, 0, sizeof(sc));
            sc.m = m; sc.L = L; sc.m_in = m_in; sc.exp_tok = exp_tok; sc.exp_wt = exp_wt;
            sc.act_e = act_e; sc.act_a = act_a; sc.act_mc = act_mc; sc.act_mp_off = act_mp_off;
            sc.n_act = n_act; sc.n_multi = n_multi; sc.n_tok = n_tok;
            sc.gu_packed = sm_gu_packed; sc.dn_packed_q8 = sm_dn_packed_q8; sc.dn_packed_q4 = sm_dn_packed_q4;
            sc.gu_usmmla = sm_gu_usmmla; sc.gu_iq_smmla = sm_gu_iq_smmla;
            sc.dn_usmmla = sm_dn_usmmla; sc.dn_iq_smmla = sm_dn_iq_smmla;
            sc.dn_need_q80 = (L->tdown == TRIPI_GGML_IQ4_NL);
            sc.fused_single = fused_single;
            const int use_det = (m->env_sm_det_reduce && track_r2s && m->sm_slot_out != NULL);
            sc.det_reduce = use_det;
            sc.thr_out = thr_out;
            sc.slot_out = m->sm_slot_out;
            if (!fused_single || n_multi > 0) {
                sc.phase = 0; atomic_store(&sc.next_job, 0);
                tripi_v4_parallel(m->rt, v4_moe_sm_task, &sc);
                sc.phase = 1;
                tripi_v4_parallel(m->rt, v4_moe_sm_task, &sc);
            }
            sc.phase = 2; atomic_store(&sc.next_job, 0);
            const int sm_nt = tripi_v4_parallel_nt(m->rt, v4_moe_sm_task, &sc);
            if (use_det) {
                V4MoeSlotReduceCtx rc = { m->sm_slot_out, rank_to_slot, out_accum, n_tok, H, TOPK };
                if (n_tok * H >= 2048 && tripi_runtime_get_active_threads(m->rt) > 1) {
                    tripi_v4_parallel(m->rt, v4_moe_slot_reduce_task, &rc);
                } else {
                    v4_moe_slot_reduce_task(0, 1, &rc);
                }
            } else {
                v4_moe_reduce_thr_out(m->rt, thr_out, out_accum, n_tok * H, sm_nt);
            }
            if (thr_out != m->moe_thr_out) free(thr_out);
            if (exp_tok != m->moe_exp_tok) free(exp_tok);
            if (exp_wt  != m->moe_exp_wt)  free(exp_wt);
            return;
        }
    }

    const int gu_need_q8k = (!gu_packed && !gu_usmmla &&
                             ((!v4_moe_fmt_uses_f32(L->tgate) && !v4_moe_fmt_uses_q80(L->tgate, H)) ||
                              (!v4_moe_fmt_uses_f32(L->tup)   && !v4_moe_fmt_uses_q80(L->tup, H))));
    if (gu_need_q8k && nb_H > 0) {
        if (n_tok >= 8 && tripi_runtime_get_active_threads(m->rt) > 1) {
            V4MoePreqCtx pc = { m, m_in, n_tok, H };
            tripi_v4_parallel(m->rt, v4_moe_preq_task, &pc);
        } else {
            for (int t = 0; t < n_tok; t++) {
                tripi_quant_row_q8_k(m_in + (size_t)t * (size_t)H, H, m->m_q8k + (size_t)t * (size_t)nb_H);
            }
        }
    }

    int32_t act_exps[512];
    int n_act_e = 0;
    for (int e = exp_lo; e < exp_hi; e++) {
        if (exp_off[e + 1] > exp_off[e]) act_exps[n_act_e++] = e;
    }
    if (m->env_moe_lpt) {
        for (int i = 1; i < n_act_e; i++) {
            int ke = act_exps[i];
            int kc = exp_off[ke + 1] - exp_off[ke];
            int j = i - 1;
            while (j >= 0 && (exp_off[act_exps[j] + 1] - exp_off[act_exps[j]]) < kc) {
                act_exps[j + 1] = act_exps[j];
                j--;
            }
            act_exps[j + 1] = ke;
        }
    }

    V4MoeBatchCtx bc;
    memset(&bc, 0, sizeof(bc));
    bc.m = m; bc.L = L; bc.exp_off = exp_off; bc.exp_tok = exp_tok; bc.exp_wt = exp_wt;
    bc.act_exps = act_exps; bc.n_act = n_act_e;
    bc.exp_lo = exp_lo; bc.exp_hi = exp_hi; bc.n_tok = n_tok;
    bc.out_accum = out_accum; bc.m_in_f32 = m_in; bc.thr_out = thr_out;
    bc.det_static = m->env_sm_det_reduce;
    atomic_store(&bc.next_e, 0);
    const int batch_nt = tripi_v4_parallel_nt(m->rt, v4_moe_batch_task, &bc);

    v4_moe_reduce_thr_out(m->rt, thr_out, out_accum, n_tok * H, batch_nt);
    if (thr_out != m->moe_thr_out) free(thr_out);
    if (exp_tok != m->moe_exp_tok) free(exp_tok);
    if (exp_wt  != m->moe_exp_wt)  free(exp_wt);
}

/* ============================================================================
 * 6. Attention / Mixer Execution, Single-Layer Runner & NVMe Streaming
 * ============================================================================ */

static inline int v4_kv_chunk_is_disjoint(int pos0, int n, int rcap, int rsinks) {
    if (n <= 1 || rcap <= 0) return 1;
    const int ring_len = rcap - rsinks;
    if (ring_len <= 0) return 1;
    const int first_ring = (pos0 < rsinks) ? rsinks : pos0;
    const int n_ring = (pos0 + n > first_ring) ? (pos0 + n - first_ring) : 0;
    return (n_ring <= ring_len);
}

typedef struct {
    const float *qg_buf;
    float       *q_buf;
    float       *gdn_z;
    int          n, NH, HD, q_dim;
} V4AttnQgSplitCtx;

static void v4_attn_qg_split_task(int tid, int nt, void *p) {
    const V4AttnQgSplitCtx *c = (const V4AttnQgSplitCtx *)p;
    const int t0 = (nt <= 1) ? 0 : (c->n * tid) / nt;
    const int t1 = (nt <= 1) ? c->n : (c->n * (tid + 1)) / nt;
    const int NH = c->NH, HD = c->HD, q_dim = c->q_dim;
    for (int t = t0; t < t1; t++) {
        const float *qg = c->qg_buf + (size_t)t * (size_t)(2 * q_dim);
        float *qt = c->q_buf + (size_t)t * (size_t)q_dim;
        float *gt = c->gdn_z + (size_t)t * (size_t)q_dim;
        for (int h = 0; h < NH; h++) {
            memcpy(qt + (size_t)h * (size_t)HD, qg + (size_t)h * (size_t)(2 * HD),      (size_t)HD * sizeof(float));
            memcpy(gt + (size_t)h * (size_t)HD, qg + (size_t)h * (size_t)(2 * HD) + HD, (size_t)HD * sizeof(float));
        }
    }
}

typedef struct {
    const TriPiV4Moe      *m;
    const TriPiV4MoeLayer *L;
    const float           *rc;
    const float           *rs;
    uint8_t               *k_cache;
    uint8_t               *v_cache;
    int                    n, pos0, NH, NKV, HD, q_dim, kv_dim, rcap, rsinks, kv_type;
    int                    fuse_qg_split;
} V4AttnQkRopeKvCtx;

static void v4_attn_qk_rope_kv_task(int tid, int nt, void *p) {
    const V4AttnQkRopeKvCtx *c = (const V4AttnQkRopeKvCtx *)p;
    const TriPiV4Moe *m = c->m;
    const TriPiV4MoeSpec *s = &m->spec;
    const TriPiV4MoeLayer *L = c->L;
    const int t0 = (nt <= 1) ? 0 : (c->n * tid) / nt;
    const int t1 = (nt <= 1) ? c->n : (c->n * (tid + 1)) / nt;
    const int NH = c->NH, NKV = c->NKV, HD = c->HD;
    const int q_dim = c->q_dim, kv_dim = c->kv_dim;
    for (int t = t0; t < t1; t++) {
        float *qt = m->q_buf + (size_t)t * (size_t)q_dim;
        float *kt = m->k_buf + (size_t)t * (size_t)kv_dim;
        float *vt = m->v_buf + (size_t)t * (size_t)kv_dim;
        if (c->fuse_qg_split) {
            const float *qg = m->qg_buf + (size_t)t * (size_t)(2 * q_dim);
            float *gt = m->gdn_z + (size_t)t * (size_t)q_dim;
            for (int h = 0; h < NH; h++) {
                memcpy(qt + (size_t)h * (size_t)HD, qg + (size_t)h * (size_t)(2 * HD),      (size_t)HD * sizeof(float));
                memcpy(gt + (size_t)h * (size_t)HD, qg + (size_t)h * (size_t)(2 * HD) + HD, (size_t)HD * sizeof(float));
            }
        }
        if (L->q_norm) {
            for (int h = 0; h < NH; h++) {
                v4_rmsnorm(qt + (size_t)h * (size_t)HD, L->q_norm, HD, s->eps, qt + (size_t)h * (size_t)HD);
            }
        }
        if (L->k_norm) {
            for (int h = 0; h < NKV; h++) {
                v4_rmsnorm(kt + (size_t)h * (size_t)HD, L->k_norm, HD, s->eps, kt + (size_t)h * (size_t)HD);
            }
        }
        if (L->use_rope) {
            const int rpos = v4_moe_ss_rope_pos(m, c->pos0, t);
            v4_moe_apply_rope_token(m, qt, NH,  HD, s->rope_dim, rpos, s->rope_type, c->rc, c->rs);
            v4_moe_apply_rope_token(m, kt, NKV, HD, s->rope_dim, rpos, s->rope_type, c->rc, c->rs);
        }
        const int pk = v4_kv_phys_pos(c->pos0 + t, c->rcap, c->rsinks);
        v4_kv_store_row(c->k_cache, c->v_cache, pk, kt, vt, NKV, HD, c->kv_type);
    }
}

typedef struct {
    const TriPiRuntime *rt;
    float              *attn_buf;
    const float        *gate_buf;
    int                 total;
    int                 mode; /* 0 = elemwise sigmoid, 1 = per-head scalar sigmoid */
    int                 n, NH, HD, q_dim;
} V4AttnGateCtx;

static void v4_attn_gate_task(int tid, int nt, void *p) {
    const V4AttnGateCtx *c = (const V4AttnGateCtx *)p;
    if (c->mode == 1) {
        const int t0 = (nt <= 1) ? 0 : (c->n * tid) / nt;
        const int t1 = (nt <= 1) ? c->n : (c->n * (tid + 1)) / nt;
        for (int t = t0; t < t1; t++) {
            const float *gt = c->gate_buf + (size_t)t * (size_t)c->NH;
            float *at = c->attn_buf + (size_t)t * (size_t)c->q_dim;
            for (int h = 0; h < c->NH; h++) {
                float sig = 1.0f / (1.0f + expf(-gt[h]));
                v4_scale_f32_vec(at + (size_t)h * (size_t)c->HD, sig, c->HD);
            }
        }
        return;
    }
    int lo, hi;
    tripi_v4_split_range_nt(c->rt, tid, nt, c->total, 4, &lo, &hi);
    int i = lo;
#if defined(__aarch64__)
    for (; i + 4 <= hi; i += 4) {
        float32x4_t sig = tripi_sigmoid_f32x4(vld1q_f32(c->gate_buf + i));
        vst1q_f32(c->attn_buf + i, vmulq_f32(vld1q_f32(c->attn_buf + i), sig));
    }
#endif
    for (; i < hi; i++) c->attn_buf[i] *= tripi_sigmoid_f32(c->gate_buf[i]);
}

static void v4_moe_run_layer_attn_ex(
    TriPiV4Moe *m, int l, int n, int pos0, const int32_t *early_top_ids, int skip_in_norm
) {
    const TriPiV4MoeSpec *s = &m->spec;
    const int l_w = v4_moe_phys_layer(m, l);
    const TriPiV4MoeLayer *L = &m->layers[l_w];
    const int H = s->H, NH = s->NH, NKV = s->NKV, HD = s->HD;
    const int q_dim = NH * HD, kv_dim = NKV * HD;
    const uint32_t lmask = v4_moe_int_hdmd_layer_mask(m, l_w);

    if (!m->loopres_active && m->n_aux > 0 && m->aux_buf) {
        for (int ai = 0; ai < m->n_aux; ai++) {
            if (m->aux_layers[ai] == l) {
                for (int t = 0; t < n; t++) {
                    memcpy(m->aux_buf + ((size_t)t * (size_t)m->n_aux + (size_t)ai) * (size_t)H,
                           m->x_buf + (size_t)t * (size_t)H, (size_t)H * sizeof(float));
                }
            }
        }
    }
    if (s->pre_attn_router && !early_top_ids) {
        memcpy(m->router_in, m->x_buf, (size_t)n * (size_t)H * sizeof(float));
    }
    if (!skip_in_norm) {
        v4_rmsnorm_batch(m->rt, m->x_buf, L->attn_norm, H, s->eps, m->h_buf, n);
    }

    if (L->is_conv == 1) {
        v4_moe_int_shortconv_run(m, L, l_w, l, n, pos0);
    } else if (L->is_conv == 3) {
        v4_moe_int_zaya_cca_run(m, L, l_w, l, n, pos0);
    } else if (L->is_conv == 2) {
        const int NK = s->gdn_nk, NV = s->gdn_nv, DK = s->gdn_dk, DV = s->gdn_dv;
        const int gdn_c = 2 * NK * DK + NV * DV;
        const int gdn_z = NV * DV;
        if (pos0 == 0) {
            memset(m->conv_state[l], 0, (size_t)(s->gdn_dconv - 1) * (size_t)gdn_c * sizeof(float));
            memset(m->gdn_state[l],  0, (size_t)NV * (size_t)DK * (size_t)DV * sizeof(float));
        }
        const uint8_t *wqkv = (n > 1 && L->wq_pf) ? L->wq_pf : L->wq;
        const int      tqkv = (n > 1 && L->wq_pf) ? L->tq_pf : L->tq;
        const uint8_t *wz   = (n > 1 && L->wk_pf) ? L->wk_pf : L->wk;
        const int      tz   = (n > 1 && L->wk_pf) ? L->tk_pf : L->tk;
        const uint8_t *wo   = (n > 1 && L->wo_pf) ? L->wo_pf : L->wo;
        const int      to   = (n > 1 && L->wo_pf) ? L->to_pf : L->to;
        const float *h_rot = m->h_buf;
        if (lmask & (TRIPI_V4_HDMD_WQ | TRIPI_V4_HDMD_WK)) {
            v4_moe_int_hdmd_transform_batch(m, m->h_buf, m->hdmd_buf, n, H, 0, 0, 0);
            h_rot = m->hdmd_buf;
        }
        const float *h_qkv = (lmask & TRIPI_V4_HDMD_WQ) ? h_rot : m->h_buf;
        const float *h_z   = (lmask & TRIPI_V4_HDMD_WK) ? h_rot : m->h_buf;
        if (tqkv == tz && h_qkv == h_z && !(tqkv == TRIPI_GGML_PQ2_0 && n == 48 && m->env_pq48_block > 0)) {
            const uint8_t *ws[2] = { wqkv, wz };
            float         *ys[2] = { m->gdn_qkv, m->gdn_z };
            const int      ns[2] = { gdn_c, gdn_z };
            const int      ss[2] = { gdn_c, gdn_z };
            v4_linear_multi_batch(m->rt, &m->abuf, 2, ws, ys, ns, ss, tqkv, H, n, h_qkv);
        } else {
            v4_linear_batch(m->rt, &m->abuf, wqkv, tqkv, gdn_c, H, n, h_qkv, m->gdn_qkv, gdn_c);
            v4_linear_batch(m->rt, &m->abuf, wz,   tz,   gdn_z, H, n, h_z,   m->gdn_z,   gdn_z);
        }
        if (L->t_alpha == TRIPI_GGML_F32 && L->t_beta == TRIPI_GGML_F32 && n > 1) {
            v4_f32_dual_proj_batch(
                m->rt, (const float *)L->ssm_alpha_w, (const float *)L->ssm_beta_w,
                NV, NV, H, n, m->h_buf, m->gdn_alpha, NV, m->gdn_beta, NV
            );
        } else if (L->t_alpha == L->t_beta) {
            const uint8_t *ws[2] = { L->ssm_alpha_w, L->ssm_beta_w };
            float         *ys[2] = { m->gdn_alpha, m->gdn_beta };
            const int      ns[2] = { NV, NV };
            const int      ss[2] = { NV, NV };
            v4_linear_multi_batch(m->rt, &m->abuf, 2, ws, ys, ns, ss, L->t_alpha, H, n, m->h_buf);
        } else {
            v4_linear_batch(m->rt, &m->abuf, L->ssm_alpha_w, L->t_alpha, NV, H, n, m->h_buf, m->gdn_alpha, NV);
            v4_linear_batch(m->rt, &m->abuf, L->ssm_beta_w,  L->t_beta,  NV, H, n, m->h_buf, m->gdn_beta,  NV);
        }
        v4_moe_apply_lora_slot(m, l_w, TRIPI_LORA_Q,         h_qkv,    H, n, m->gdn_qkv,   gdn_c);
        v4_moe_apply_lora_slot(m, l_w, TRIPI_LORA_K,         h_z,      H, n, m->gdn_z,     gdn_z);
        v4_moe_apply_lora_slot(m, l_w, TRIPI_LORA_ATTN_GATE, h_z,      H, n, m->gdn_z,     gdn_z);
        v4_moe_apply_lora_slot(m, l_w, TRIPI_LORA_ALPHA,     m->h_buf, H, n, m->gdn_alpha, NV);
        v4_moe_apply_lora_slot(m, l_w, TRIPI_LORA_BETA,      m->h_buf, H, n, m->gdn_beta,  NV);
        if (m->spec_capture && n <= m->spec_cap && m->spec_conv_in && m->spec_conv_in[l]) {
            memcpy(m->spec_conv_in[l], m->gdn_qkv, (size_t)n * (size_t)gdn_c * sizeof(float));
        }

        v4_moe_int_gdn_run_conv_silu(m, L, l, n, gdn_c);
        const int share_kq = (NK <= H && n <= m->max_pf);
        v4_moe_int_gdn_l2norm_qk_parallel(m->rt, m->gdn_qkv, n, NK, DK, gdn_c, s->eps, share_kq ? m->o_buf : NULL);

        if (m->spec_capture && n <= m->spec_cap && m->spec_gdn_qkv && m->spec_gdn_qkv[l]) {
            memcpy(m->spec_gdn_qkv[l],   m->gdn_qkv,   (size_t)n * (size_t)gdn_c * sizeof(float));
            memcpy(m->spec_gdn_alpha[l], m->gdn_alpha, (size_t)n * (size_t)NV    * sizeof(float));
            memcpy(m->spec_gdn_beta[l],  m->gdn_beta,  (size_t)n * (size_t)NV    * sizeof(float));
        }

        v4_moe_int_gdn_run_recurrence_impl(m, L, l, n, NK, NV, DK, DV, gdn_c, 0, share_kq ? m->o_buf : NULL);

        const float *o_in = m->gdn_out;
        if (lmask & TRIPI_V4_HDMD_WO) {
            const int rep = (m->hdmd_gdn_v_grouped && NK > 0 && NV > NK) ? (NV / NK) : 1;
            v4_moe_int_hdmd_transform_batch(m, m->gdn_out, m->hdmd_buf, n, gdn_z, DV, NK, rep);
            o_in = m->hdmd_buf;
        }
        v4_linear_batch(m->rt, &m->abuf, wo, to, H, gdn_z, n, o_in, m->o_buf, H);
        v4_moe_int_apply_solospec_lora(m, l_w, o_in, gdn_z, n, m->o_buf, H);
        v4_moe_apply_lora_slot(m, l_w, TRIPI_LORA_O, o_in, gdn_z, n, m->o_buf, H);
    } else {
        const uint8_t *wq = (n > 1 && L->wq_pf) ? L->wq_pf : L->wq;
        const int      tq = (n > 1 && L->wq_pf) ? L->tq_pf : L->tq;
        const uint8_t *wk = (n > 1 && L->wk_pf) ? L->wk_pf : L->wk;
        const int      tk = (n > 1 && L->wk_pf) ? L->tk_pf : L->tk;
        const uint8_t *wv = (n > 1 && L->wv_pf) ? L->wv_pf : L->wv;
        const int      tv = (n > 1 && L->wv_pf) ? L->tv_pf : L->tv;
        const uint8_t *wo = (n > 1 && L->wo_pf) ? L->wo_pf : L->wo;
        const int      to = (n > 1 && L->wo_pf) ? L->to_pf : L->to;
        const float *h_rot = m->h_buf;
        if (lmask & (TRIPI_V4_HDMD_WQ | TRIPI_V4_HDMD_WK | TRIPI_V4_HDMD_WV)) {
            v4_moe_int_hdmd_transform_batch(m, m->h_buf, m->hdmd_buf, n, H, 0, 0, 0);
            h_rot = m->hdmd_buf;
        }
        int kv_done = 0;
        int fuse_qg_split = 0;
        const int hq_bit = (lmask & TRIPI_V4_HDMD_WQ) != 0;
        const int hk_bit = (lmask & TRIPI_V4_HDMD_WK) != 0;
        const int hv_bit = (lmask & TRIPI_V4_HDMD_WV) != 0;
        if (s->attn_q_gated == 3 && L->wattn_gate) {
            const uint8_t *wg_a = (n > 1 && L->wattn_gate_pf) ? L->wattn_gate_pf : L->wattn_gate;
            const int      tg_a = (n > 1 && L->wattn_gate_pf) ? L->tattn_gate_pf : L->tattn_gate;
            v4_linear_batch(m->rt, &m->abuf, wq,   tq,   q_dim, H, n, hq_bit ? h_rot : m->h_buf, m->q_buf, q_dim);
            v4_moe_apply_lora_slot(m, l_w, TRIPI_LORA_Q, hq_bit ? h_rot : m->h_buf, H, n, m->q_buf, q_dim);
            v4_linear_batch(m->rt, &m->abuf, wg_a, tg_a, NH,    H, n, m->h_buf, m->gdn_z, NH);
            v4_moe_apply_lora_slot(m, l_w, TRIPI_LORA_ATTN_GATE, m->h_buf, H, n, m->gdn_z, NH);
        } else if (s->attn_q_gated == 2 && L->wattn_gate) {
            const uint8_t *wg_a = (n > 1 && L->wattn_gate_pf) ? L->wattn_gate_pf : L->wattn_gate;
            const int      tg_a = (n > 1 && L->wattn_gate_pf) ? L->tattn_gate_pf : L->tattn_gate;
            if (tq == tg_a && tg_a == tk && tk == tv &&
                !(lmask & (TRIPI_V4_HDMD_WQ | TRIPI_V4_HDMD_WK | TRIPI_V4_HDMD_WV))) {
                const uint8_t *ws[4] = { wq, wg_a, wk, wv };
                float         *ys[4] = { m->q_buf, m->gdn_z, m->k_buf, m->v_buf };
                const int      ns[4] = { q_dim, q_dim, kv_dim, kv_dim };
                const int      ss[4] = { q_dim, q_dim, kv_dim, kv_dim };
                v4_linear_multi_batch(m->rt, &m->abuf, 4, ws, ys, ns, ss, tq, H, n, m->h_buf);
                kv_done = 1;
            } else {
                v4_linear_batch(m->rt, &m->abuf, wq,   tq,   q_dim, H, n, hq_bit ? h_rot : m->h_buf, m->q_buf, q_dim);
                v4_linear_batch(m->rt, &m->abuf, wg_a, tg_a, q_dim, H, n, m->h_buf, m->gdn_z, q_dim);
            }
            v4_moe_apply_lora_slot(m, l_w, TRIPI_LORA_Q, hq_bit ? h_rot : m->h_buf, H, n, m->q_buf, q_dim);
            v4_moe_apply_lora_slot(m, l_w, TRIPI_LORA_ATTN_GATE, m->h_buf, H, n, m->gdn_z, q_dim);
        } else if (s->attn_q_gated == 1) {
            if (tq == tk && tk == tv && hq_bit == hk_bit && hk_bit == hv_bit &&
                !(tq == TRIPI_GGML_PQ2_0 && n == 48 && m->env_pq48_block > 0)) {
                const uint8_t *ws[3] = { wq, wk, wv };
                float         *ys[3] = { m->qg_buf, m->k_buf, m->v_buf };
                const int      ns[3] = { 2 * q_dim, kv_dim, kv_dim };
                const int      ss[3] = { 2 * q_dim, kv_dim, kv_dim };
                v4_linear_multi_batch(m->rt, &m->abuf, 3, ws, ys, ns, ss, tq, H, n, hq_bit ? h_rot : m->h_buf);
                kv_done = 1;
            } else {
                v4_linear_batch(m->rt, &m->abuf, wq, tq, 2 * q_dim, H, n, hq_bit ? h_rot : m->h_buf, m->qg_buf, 2 * q_dim);
            }
            v4_moe_apply_lora_slot(m, l_w, TRIPI_LORA_Q, hq_bit ? h_rot : m->h_buf, H, n, m->qg_buf, 2 * q_dim);
            if (v4_lora_rt_has(&m->lora, l_w, TRIPI_LORA_QKV)) {
                V4AttnQgSplitCtx sc = { m->qg_buf, m->q_buf, m->gdn_z, n, NH, HD, q_dim };
                if (n >= 4 && tripi_runtime_get_active_threads(m->rt) > 1) {
                    tripi_v4_parallel(m->rt, v4_attn_qg_split_task, &sc);
                } else {
                    v4_attn_qg_split_task(0, 1, &sc);
                }
            } else {
                fuse_qg_split = 1;
            }
        } else {
            if (tq == tk && tk == tv && hq_bit == hk_bit && hk_bit == hv_bit &&
                !(tq == TRIPI_GGML_PQ2_0 && n == 48 && m->env_pq48_block > 0)) {
                const uint8_t *ws[3] = { wq, wk, wv };
                float         *ys[3] = { m->q_buf, m->k_buf, m->v_buf };
                const int      ns[3] = { q_dim, kv_dim, kv_dim };
                const int      ss[3] = { q_dim, kv_dim, kv_dim };
                v4_linear_multi_batch(m->rt, &m->abuf, 3, ws, ys, ns, ss, tq, H, n, hq_bit ? h_rot : m->h_buf);
                kv_done = 1;
            } else {
                v4_linear_batch(m->rt, &m->abuf, wq, tq, q_dim, H, n, hq_bit ? h_rot : m->h_buf, m->q_buf, q_dim);
            }
            v4_moe_apply_lora_slot(m, l_w, TRIPI_LORA_Q, hq_bit ? h_rot : m->h_buf, H, n, m->q_buf, q_dim);
        }
        if (!kv_done) {
            if (tk == tv && hk_bit == hv_bit) {
                const uint8_t *ws[2] = { wk, wv };
                float         *ys[2] = { m->k_buf, m->v_buf };
                const int      ns[2] = { kv_dim, kv_dim };
                const int      ss[2] = { kv_dim, kv_dim };
                v4_linear_multi_batch(m->rt, &m->abuf, 2, ws, ys, ns, ss, tk, H, n, hk_bit ? h_rot : m->h_buf);
            } else {
                v4_linear_batch(m->rt, &m->abuf, wk, tk, kv_dim, H, n, hk_bit ? h_rot : m->h_buf, m->k_buf, kv_dim);
                v4_linear_batch(m->rt, &m->abuf, wv, tv, kv_dim, H, n, hv_bit ? h_rot : m->h_buf, m->v_buf, kv_dim);
            }
        }
        v4_moe_apply_lora_slot(m, l_w, TRIPI_LORA_K, hk_bit ? h_rot : m->h_buf, H, n, m->k_buf, kv_dim);
        v4_moe_apply_lora_slot(m, l_w, TRIPI_LORA_V, hv_bit ? h_rot : m->h_buf, H, n, m->v_buf, kv_dim);
        v4_lora_rt_apply_split3(m->rt, &m->abuf, &m->lora, l_w, TRIPI_LORA_QKV, m->h_buf, H, n,
                                m->q_buf, q_dim, q_dim, m->k_buf, kv_dim, kv_dim, m->v_buf, kv_dim, kv_dim);

        const float *rc = (L->is_swa && m->rope_cos_swa) ? m->rope_cos_swa : m->rope_cos;
        const float *rs = (L->is_swa && m->rope_sin_swa) ? m->rope_sin_swa : m->rope_sin;
        const int rcap   = v4_moe_layer_rcap(m, L);
        const int rsinks = v4_moe_layer_rsinks(m, L);
        V4AttnQkRopeKvCtx qkc = {
            m, L, rc, rs, m->k_cache[l], m->v_cache[l],
            n, pos0, NH, NKV, HD, q_dim, kv_dim, rcap, rsinks, m->kv_type, fuse_qg_split
        };
        if (n >= 4 && v4_kv_chunk_is_disjoint(pos0, n, rcap, rsinks) &&
            tripi_runtime_get_active_threads(m->rt) > 1) {
            tripi_v4_parallel(m->rt, v4_attn_qk_rope_kv_task, &qkc);
        } else {
            v4_attn_qk_rope_kv_task(0, 1, &qkc);
        }

        const int eff_win   = L->is_swa ? s->swa_window : m->kv_window;
        const int eff_sinks = L->is_swa ? 0 : m->kv_sinks;
        const int ss_mode   = (m->ss_attn_mode != 0 && n == m->ss_n_rows) ? m->ss_attn_mode : 0;
        TriPiV4AttnParams ap = {
            .q_all         = m->q_buf,
            .k_cache       = m->k_cache[l],
            .v_cache       = m->v_cache[l],
            .out_all       = m->attn_buf,
            .NH            = NH,
            .NKV           = NKV,
            .HD            = HD,
            .M             = n,
            .pos0          = pos0,
            .swa_window    = eff_win,
            .scale         = 1.0f / sqrtf((float)HD),
            .kv_sinks      = eff_sinks,
            .q_stride      = 0,
            .attn_mode     = ss_mode,
            .block_mask    = (ss_mode == 2) ? m->ss_block_mask : NULL,
            .bm_stride     = (ss_mode == 2) ? n : 0,
            .kv_type       = m->kv_type,
            .v_kv_type     = -1,
            .kv_ring_cap   = rcap,
            .kv_ring_sinks = rsinks,
            .kv_min_pos    = v4_moe_layer_kv_min_pos(m, L)
        };
        if (__builtin_expect(m->kv_page.mode != TRIPI_V4_KV_PAGE_MODE_OFF, 0)) {
            v4_moe_int_kv_page_note_kv_write(m, l, pos0, n);
            v4_moe_int_kv_page_run_attn(m, l, l_w, L, n, &ap, ss_mode);
        } else {
            tripi_v4_attn_exec(m->rt, &m->fd, &ap);
        }

        if (s->attn_q_gated == 3 && L->wattn_gate) {
            V4AttnGateCtx gc = { m->rt, m->attn_buf, m->gdn_z, n * q_dim, 1, n, NH, HD, q_dim };
            if (n >= 4 && tripi_runtime_get_active_threads(m->rt) > 1) {
                tripi_v4_parallel(m->rt, v4_attn_gate_task, &gc);
            } else {
                v4_attn_gate_task(0, 1, &gc);
            }
        } else if (s->attn_q_gated) {
            const int tot = n * q_dim;
            V4AttnGateCtx gc = { m->rt, m->attn_buf, m->gdn_z, tot, 0, n, NH, HD, q_dim };
            if (tot >= 4096 && tripi_runtime_get_active_threads(m->rt) > 1) {
                tripi_v4_parallel(m->rt, v4_attn_gate_task, &gc);
            } else {
                v4_attn_gate_task(0, 1, &gc);
            }
        }

        const float *o_in = m->attn_buf;
        if (lmask & TRIPI_V4_HDMD_WO) {
            v4_moe_int_hdmd_transform_batch(m, m->attn_buf, m->hdmd_buf, n, q_dim, 0, 0, 0);
            o_in = m->hdmd_buf;
        }
        if (early_top_ids && n == 1 && !L->is_dense_ffn && L->wgate_exps && L->wup_exps && m->env_early_route_pf) {
            const int tk = v4_moe_active_topk(m);
            for (int k = 0; k < tk; k++) {
                int e = early_top_ids[k];
                if (e < 0 || e >= s->NE) continue;
                const uint8_t *wg = L->wgate_exps + (size_t)e * (size_t)L->gate_stride;
                const uint8_t *wu = L->wup_exps   + (size_t)e * (size_t)L->up_stride;
                for (int off = 0; off < 4096; off += 256) {
                    __builtin_prefetch(wg + off, 0, 1);
                    __builtin_prefetch(wu + off, 0, 1);
                }
            }
        }
        v4_linear_batch(m->rt, &m->abuf, wo, to, H, q_dim, n, o_in, m->o_buf, H);
        v4_moe_int_apply_solospec_lora(m, l_w, o_in, q_dim, n, m->o_buf, H);
        v4_moe_apply_lora_slot(m, l_w, TRIPI_LORA_O, o_in, q_dim, n, m->o_buf, H);
    }

    if (L->attn_res_hs && L->attn_res_s) {
        for (int t = 0; t < n; t++) {
            float *xt = m->x_buf + (size_t)t * (size_t)H;
            const float *ot = m->o_buf + (size_t)t * (size_t)H;
            int i = 0;
#if defined(__aarch64__)
            for (; i + 4 <= H; i += 4) {
                float32x4_t v = vfmaq_f32(vmulq_f32(vld1q_f32(ot + i), vld1q_f32(L->attn_res_hs + i)),
                                          vld1q_f32(xt + i), vld1q_f32(L->attn_res_s + i));
                if (L->attn_res_b) v = vaddq_f32(v, vld1q_f32(L->attn_res_b + i));
                vst1q_f32(xt + i, v);
            }
#endif
            for (; i < H; i++) {
                float v = ot[i] * L->attn_res_hs[i] + xt[i] * L->attn_res_s[i];
                if (L->attn_res_b) v += L->attn_res_b[i];
                xt[i] = v;
            }
        }
        v4_rmsnorm_batch(m->rt, m->x_buf, L->ffn_norm, H, s->eps, m->h_buf, n);
    } else if (L->post_attn_norm) {
        const float pn_eps = (s->post_norm_eps > 0.0f) ? s->post_norm_eps : s->eps;
        v4_rmsnorm_batch(m->rt, m->o_buf, L->post_attn_norm, H, pn_eps, m->o_buf, n);
        v4_residual_add_rmsnorm_batch(m->rt, m->x_buf, m->o_buf, L->ffn_norm, H, s->eps, m->h_buf, n);
    } else {
        v4_residual_add_rmsnorm_batch(m->rt, m->x_buf, m->o_buf, L->ffn_norm, H, s->eps, m->h_buf, n);
    }
}

static inline void v4_moe_run_layer_attn(TriPiV4Moe *m, int l, int n, int pos0) {
    v4_moe_run_layer_attn_ex(m, l, n, pos0, NULL, 0);
}

/* NVMe Tiered Weight Streaming, Policy, Tracer & Transition Table */
void tripi_v4_moe_set_stream_store(
    TriPiV4Moe *m, TriPiStreamStore *store, int prefetch_mode, int prefill_bypass
) {
    if (!m) return;
    m->stream_store          = store;
    m->stream_prefetch_mode  = prefetch_mode;
    m->stream_prefill_bypass = prefill_bypass;
    memset(m->pf_pred_cnt, 0, sizeof(m->pf_pred_cnt));
    if (m->stream_policy) {
        tripi_stream_policy_destroy(m->stream_policy);
        m->stream_policy = NULL;
    }
    if (store && m->active && m->spec.nl > 0 && m->spec.NE > 0) {
        TriPiStreamStats st;
        tripi_stream_get_stats(store, &st);
        uint32_t exp_b = (st.arena_slots > 0 && st.arena_bytes > 0)
            ? (uint32_t)(st.arena_bytes / (uint64_t)st.arena_slots)
            : (2u * 1024u * 1024u);
        TriPiStreamPolicyConfig pcfg;
        tripi_stream_policy_config_default(
            &pcfg, TRIPI_STREAM_MODEL_MOE, m->spec.nl, m->spec.NE, v4_moe_active_topk(m), exp_b
        );
        tripi_stream_policy_apply_env(&pcfg);
        m->stream_policy = tripi_stream_policy_create(&pcfg);
        if (m->stream_policy && m->trans_table && m->trans_nl > 1) {
            tripi_stream_policy_set_transition_table(
                m->stream_policy,
                (const TriPiStreamTransitionEntry *)m->trans_table,
                m->trans_nl, m->trans_ne, m->trans_k, m->trans_min_prob_q15
            );
        }
    }
}

int tripi_v4_moe_set_transition_table(
    TriPiV4Moe *m, const TriPiV4TransitionEntry *entries,
    int n_layers, int n_experts, int top_k, uint16_t min_prob_q15
) {
    if (!m) return -1;
    free(m->trans_table);
    m->trans_table = NULL;
    m->trans_nl = m->trans_ne = m->trans_k = 0;
    m->trans_min_prob_q15 = 0;
    if (m->stream_policy) {
        tripi_stream_policy_set_transition_table(m->stream_policy, NULL, 0, 0, 0, 0);
    }
    if (!entries || n_layers <= 1 || n_experts <= 0 || top_k <= 0) return 0;
    size_t count = (size_t)(n_layers - 1) * (size_t)n_experts * (size_t)top_k;
    m->trans_table = (TriPiV4TransitionEntry *)malloc(count * sizeof(TriPiV4TransitionEntry));
    if (!m->trans_table) return -1;
    memcpy(m->trans_table, entries, count * sizeof(TriPiV4TransitionEntry));
    m->trans_nl = n_layers;
    m->trans_ne = n_experts;
    m->trans_k = top_k;
    m->trans_min_prob_q15 = min_prob_q15;
    if (m->stream_policy) {
        tripi_stream_policy_set_transition_table(
            m->stream_policy,
            (const TriPiStreamTransitionEntry *)m->trans_table,
            n_layers, n_experts, top_k, min_prob_q15
        );
    }
    return 0;
}

int tripi_v4_moe_get_last_error(const TriPiV4Moe *m) {
    return m ? m->stream_last_err : -1;
}

void tripi_v4_moe_clear_error(TriPiV4Moe *m) {
    if (m) m->stream_last_err = 0;
}

int tripi_v4_moe_set_trace(TriPiV4Moe *m, const char *path) {
    if (!m) return -1;
    if (m->trace_fp) { fclose(m->trace_fp); m->trace_fp = NULL; }
    if (!path || !path[0]) return 0;
    m->trace_fp = fopen(path, "wb");
    return m->trace_fp ? 0 : -1;
}

void tripi_v4_moe_get_prefetch_stats(
    const TriPiV4Moe *m, uint64_t *pred_total, uint64_t *pred_hits, uint64_t *actual_total
) {
    if (!m) {
        if (pred_total)   *pred_total   = 0;
        if (pred_hits)    *pred_hits    = 0;
        if (actual_total) *actual_total = 0;
        return;
    }
    if (m->stream_policy) {
        TriPiStreamPolicyStats ps;
        tripi_stream_policy_get_stats(m->stream_policy, &ps);
        if (pred_total)   *pred_total   = ps.pred_total;
        if (pred_hits)    *pred_hits    = ps.pred_hits;
        if (actual_total) *actual_total = ps.actual_total;
        return;
    }
    if (pred_total)   *pred_total   = m->pf_pred_total;
    if (pred_hits)    *pred_hits    = m->pf_pred_hits;
    if (actual_total) *actual_total = m->pf_actual_total;
}

void tripi_v4_moe_get_policy_stats(const TriPiV4Moe *m, TriPiStreamPolicyStats *out) {
    if (!out) return;
    if (m && m->stream_policy) {
        if (m->stream_store) {
            TriPiStreamStats ss;
            tripi_stream_get_stats(m->stream_store, &ss);
            tripi_stream_policy_sync_stats(m->stream_policy, &ss, -1.0);
        }
        tripi_stream_policy_get_stats(m->stream_policy, out);
    } else {
        memset(out, 0, sizeof(*out));
    }
}

void tripi_v4_moe_reset_prefetch_stats(TriPiV4Moe *m) {
    if (!m) return;
    m->pf_pred_total = m->pf_pred_hits = m->pf_actual_total = 0;
    memset(m->pf_pred_cnt, 0, sizeof(m->pf_pred_cnt));
    if (m->stream_policy) tripi_stream_policy_reset_stats(m->stream_policy);
    if (m->stream_store)  tripi_stream_reset_stall_window(m->stream_store);
}

static void v4_moe_stream_prefetch_next(
    TriPiV4Moe *m, int l, const float *x_res, const int32_t *cur_ids, int TOPK
) {
    if (!m->stream_store || m->stream_prefetch_mode == 0 || l + 1 >= m->spec.nl || l + 1 >= 128) return;
    const TriPiV4MoeLayer *Ln = &m->layers[l + 1];
    if (Ln->is_dense_ffn || !Ln->router_w) return;
    int32_t pids[32];
    float   pprobs[32];
    int np = 0;
    const int k_cap = (TOPK > 32) ? 32 : TOPK;
    if (m->stream_prefetch_mode == 4 && m->trans_table && l < m->trans_nl - 1 && cur_ids && m->spec.NE <= 512) {
        uint32_t score[512];
        memset(score, 0, (size_t)m->spec.NE * sizeof(uint32_t));
        const size_t loff = (size_t)l * (size_t)m->trans_ne * (size_t)m->trans_k;
        for (int ci = 0; ci < TOPK; ci++) {
            int32_t pe = cur_ids[ci];
            if (pe < 0 || pe >= m->trans_ne) continue;
            const TriPiV4TransitionEntry *row = m->trans_table + loff + (size_t)pe * (size_t)m->trans_k;
            for (int j = 0; j < m->trans_k; j++) {
                uint16_t ne = row[j].expert_id;
                uint16_t pq = row[j].prob_q15;
                if (pq == 0 || (int)ne >= m->spec.NE) continue;
                score[ne] += (uint32_t)pq;
            }
        }
        const uint32_t thr = (uint32_t)m->trans_min_prob_q15;
        for (int pick = 0; pick < k_cap; pick++) {
            int best_e = -1;
            uint32_t best_sc = thr;
            for (int e = 0; e < m->spec.NE; e++) {
                if (score[e] >= best_sc && score[e] > 0) { best_sc = score[e]; best_e = e; }
            }
            if (best_e < 0) break;
            pids[np] = best_e;
            float pr = (float)best_sc / 32768.0f;
            pprobs[np] = (pr > 0.95f) ? 0.95f : pr;
            np++;
            score[best_e] = 0;
        }
    } else {
        float *tmp_n = m->tmp_h_buf;
        float pwts[32];
        v4_rmsnorm(x_res, Ln->ffn_norm, m->spec.H, m->spec.eps, tmp_n);
        v4_moe_int_route_tokens(m, Ln, tmp_n, 1, pids, pwts);
        np = k_cap;
        for (int i = 0; i < np; i++) pprobs[i] = 0.78f;
    }
    if (np > 0 && m->stream_policy) {
        TriPiStreamStats ss;
        tripi_stream_get_stats(m->stream_store, &ss);
        tripi_stream_policy_sync_stats(m->stream_policy, &ss, tripi_stream_recent_io_stall_frac(m->stream_store));
        TriPiPrefetchCandidate cands[32], adm[32];
        int nc = 0;
        for (int i = 0; i < np; i++) {
            if (tripi_stream_is_resident(m->stream_store, l + 1, pids[i])) continue;
            cands[nc].target_layer   = l + 1;
            cands[nc].expert_id      = pids[i];
            cands[nc].lookahead_dist = 1;
            cands[nc].est_prob       = pprobs[i];
            nc++;
        }
        int na = (nc > 0) ? tripi_stream_policy_admit(m->stream_policy, cands, nc, adm, 32) : 0;
        if (na > 0) {
            int32_t adm_ids[32];
            for (int i = 0; i < na; i++) adm_ids[i] = adm[i].expert_id;
            m->pf_pred_cnt[l + 1] = na;
            memcpy(m->pf_pred_ids[l + 1], adm_ids, (size_t)na * sizeof(int32_t));
            tripi_stream_prefetch(m->stream_store, l + 1, adm_ids, na, 1);
        } else {
            m->pf_pred_cnt[l + 1] = 0;
        }
    } else if (np > 0) {
        m->pf_pred_cnt[l + 1] = np;
        memcpy(m->pf_pred_ids[l + 1], pids, (size_t)np * sizeof(int32_t));
        tripi_stream_prefetch(m->stream_store, l + 1, pids, np, 1);
    } else {
        m->pf_pred_cnt[l + 1] = 0;
    }
}

static void v4_moe_run_stream_layer(
    TriPiV4Moe *m, int l, int n, int pos0, const int32_t *top_ids, const float *top_wts
) {
    const TriPiV4MoeSpec *s = &m->spec;
    const TriPiV4MoeLayer *L = &m->layers[l];
    const int H = s->H, NE = s->NE, FF = L->ff_exp, TOPK = v4_moe_active_topk(m);

    if (n == 1) {
        if (m->stream_policy) {
            TriPiRouteEvent rev = { l, pos0, TOPK, 1, top_ids, top_wts, 0 };
            tripi_stream_policy_observe_route(m->stream_policy, &rev);
        }
        if (m->stream_prefetch_mode > 0 && l > 0 && l < 128) {
            int np = m->pf_pred_cnt[l];
            m->pf_actual_total += (uint64_t)TOPK;
            if (np > 0) {
                m->pf_pred_total += (uint64_t)np;
                for (int i = 0; i < np; i++) {
                    for (int j = 0; j < TOPK; j++) {
                        if (top_ids[j] == m->pf_pred_ids[l][i]) { m->pf_pred_hits++; break; }
                    }
                }
                m->pf_pred_cnt[l] = 0;
            }
        }
        if (m->trace_fp) {
            int32_t hdr[5] = { 0x4D4F4554, l, pos0, TOPK, 1 };
            fwrite(hdr, sizeof(int32_t), 5, m->trace_fp);
            fwrite(top_ids, sizeof(int32_t), (size_t)TOPK, m->trace_fp);
            fwrite(top_wts, sizeof(float),   (size_t)TOPK, m->trace_fp);
        }

        TriPiExpertView views[32];
        int n_hits = 0;
        (void)tripi_stream_expire_prefetch(m->stream_store, l, top_ids, TOPK);
        if (tripi_stream_begin_batch(m->stream_store, l, top_ids, TOPK, 0, views, &n_hits) != 0) {
            m->stream_last_err = -1;
            return;
        }
        v4_moe_stream_prefetch_next(m, l, m->x_buf, top_ids, TOPK);

        uint8_t consumed[32] = {0};
        int n_done = 0;
        for (int k = 0; k < TOPK; k++) {
            if (!views[k].was_hit) continue;
            v4_linear_batch(m->rt, &m->abuf, views[k].gate, L->tgate, FF, H, 1, m->h_buf, m->dense_gate, FF);
            v4_linear_batch(m->rt, &m->abuf, views[k].up,   L->tup,   FF, H, 1, m->h_buf, m->dense_up,   FF);
            v4_moe_act_mul_row(m->dense_gate, m->dense_up, m->dense_gate, FF, s->act_type);
            v4_linear_batch(m->rt, &m->abuf, views[k].down, L->tdown, H, FF, 1, m->dense_gate, m->thr_acc + (size_t)k * (size_t)H, H);
            consumed[k] = 1;
            n_done++;
        }
        while (n_done < TOPK) {
            uint8_t rmask[32] = {0};
            int n_ready = 0;
            int wrc = tripi_stream_wait_ready(m->stream_store, views, consumed, TOPK, rmask, &n_ready);
            if (wrc < 0) {
                (void)tripi_stream_wait_batch(m->stream_store, views, TOPK);
                tripi_stream_release_batch(m->stream_store, views, TOPK);
                m->stream_last_err = -2;
                return;
            }
            if (wrc > 0 || n_ready <= 0) break;
            for (int k = 0; k < TOPK; k++) {
                if (!rmask[k]) continue;
                v4_linear_batch(m->rt, &m->abuf, views[k].gate, L->tgate, FF, H, 1, m->h_buf, m->dense_gate, FF);
                v4_linear_batch(m->rt, &m->abuf, views[k].up,   L->tup,   FF, H, 1, m->h_buf, m->dense_up,   FF);
                v4_moe_act_mul_row(m->dense_gate, m->dense_up, m->dense_gate, FF, s->act_type);
                v4_linear_batch(m->rt, &m->abuf, views[k].down, L->tdown, H, FF, 1, m->dense_gate, m->thr_acc + (size_t)k * (size_t)H, H);
                consumed[k] = 1;
                n_done++;
            }
        }
        tripi_stream_release_batch(m->stream_store, views, TOPK);

        for (int k = 0; k < TOPK; k++) {
            v4_add_vec_scaled_f32(m->x_buf, m->thr_acc + (size_t)k * (size_t)H, H, top_wts[k]);
        }
        return;
    }

    int32_t counts[512] = {0}, exp_off[513], cur[512], act_exps[512];
    int n_active = 0;
    for (int i = 0; i < n * TOPK; i++) {
        int e = top_ids[i];
        if (e >= 0 && e < NE) counts[e]++;
    }
    exp_off[0] = 0;
    for (int e = 0; e < NE; e++) {
        if (counts[e] > 0) act_exps[n_active++] = e;
        exp_off[e + 1] = exp_off[e] + counts[e];
    }
    const int total = exp_off[NE];
    if (total == 0) return;

    int32_t *exp_tok  = (int32_t *)malloc((size_t)total * sizeof(int32_t));
    int32_t *exp_rank = (int32_t *)malloc((size_t)total * sizeof(int32_t));
    float   *exp_wt   = (float   *)malloc((size_t)total * sizeof(float));
    float   *e_in     = (float   *)v4_aligned_alloc((size_t)n * (size_t)H * sizeof(float));
    float   *e_gate   = (float   *)v4_aligned_alloc((size_t)n * (size_t)FF * sizeof(float));
    float   *e_up     = (float   *)v4_aligned_alloc((size_t)n * (size_t)FF * sizeof(float));
    float   *e_down   = (float   *)v4_aligned_alloc((size_t)n * (size_t)H * sizeof(float));
    const int use_det_rank = (n <= 64);
    float   *rank_out = use_det_rank ? (float *)v4_aligned_alloc((size_t)n * (size_t)TOPK * (size_t)H * sizeof(float)) : NULL;
    if (!exp_tok || !exp_rank || !exp_wt || !e_in || !e_gate || !e_up || !e_down) {
        m->stream_last_err = -12;
        goto cleanup;
    }

    memcpy(cur, exp_off, (size_t)NE * sizeof(int32_t));
    for (int t = 0; t < n; t++) {
        for (int k = 0; k < TOPK; k++) {
            int e = top_ids[t * TOPK + k];
            if (e < 0 || e >= NE) continue;
            int p = cur[e]++;
            exp_tok[p]  = t;
            exp_rank[p] = k;
            exp_wt[p]   = top_wts[t * TOPK + k];
        }
    }

    if (!rank_out) memset(m->moe_out, 0, (size_t)n * (size_t)H * sizeof(float));
    const int is_prefill = (n > 32);
    const int bypass = is_prefill ? m->stream_prefill_bypass : 0;
    const int wave_sz = is_prefill ? 4 : 32;

    if (is_prefill && n_active > wave_sz) {
        TriPiExpertView wviews[2][8];
        int wcnt[2] = {0, 0}, whits[2] = {0, 0}, wstart[2] = {0, 0}, cur_b = 0;
        wcnt[0] = wave_sz;
        wstart[0] = 0;
        if (tripi_stream_begin_batch(m->stream_store, l, act_exps, wcnt[0], bypass, wviews[0], &whits[0]) != 0) {
            m->stream_last_err = -3;
            goto cleanup;
        }
        for (int base = 0; base < n_active; base += wave_sz) {
            const int nxt_b = cur_b ^ 1;
            const int nxt_base = base + wave_sz;
            const int has_nxt = (nxt_base < n_active);
            if (has_nxt) {
                wcnt[nxt_b] = (n_active - nxt_base < wave_sz) ? (n_active - nxt_base) : wave_sz;
                wstart[nxt_b] = nxt_base;
                if (tripi_stream_begin_batch(m->stream_store, l, act_exps + nxt_base, wcnt[nxt_b], bypass, wviews[nxt_b], &whits[nxt_b]) != 0) {
                    tripi_stream_wait_batch(m->stream_store, wviews[cur_b], wcnt[cur_b]);
                    tripi_stream_release_batch(m->stream_store, wviews[cur_b], wcnt[cur_b]);
                    m->stream_last_err = -4;
                    goto cleanup;
                }
            }
            for (int pass = 0; pass < 2; pass++) {
                if (pass == 1 && whits[cur_b] < wcnt[cur_b]) {
                    if (tripi_stream_wait_batch(m->stream_store, wviews[cur_b], wcnt[cur_b]) != 0) {
                        tripi_stream_release_batch(m->stream_store, wviews[cur_b], wcnt[cur_b]);
                        if (has_nxt) {
                            tripi_stream_wait_batch(m->stream_store, wviews[nxt_b], wcnt[nxt_b]);
                            tripi_stream_release_batch(m->stream_store, wviews[nxt_b], wcnt[nxt_b]);
                        }
                        m->stream_last_err = -5;
                        goto cleanup;
                    }
                }
                for (int j = 0; j < wcnt[cur_b]; j++) {
                    if ((wviews[cur_b][j].was_hit != 0) != (pass == 0)) continue;
                    const int e = act_exps[wstart[cur_b] + j];
                    const int o0 = exp_off[e], cnt = counts[e];
                    for (int c = 0; c < cnt; c++) {
                        memcpy(e_in + (size_t)c * (size_t)H, m->h_buf + (size_t)exp_tok[o0 + c] * (size_t)H, (size_t)H * sizeof(float));
                    }
                    v4_linear_batch(m->rt, &m->abuf, wviews[cur_b][j].gate, L->tgate, FF, H, cnt, e_in, e_gate, FF);
                    v4_linear_batch(m->rt, &m->abuf, wviews[cur_b][j].up,   L->tup,   FF, H, cnt, e_in, e_up,   FF);
                    if (s->act_type == 1) {
                        for (int c = 0; c < cnt; c++) v4_moe_act_mul_row(e_gate + (size_t)c * (size_t)FF, e_up + (size_t)c * (size_t)FF, e_gate + (size_t)c * (size_t)FF, FF, 1);
                    } else {
                        v4_swiglu_batch(m->rt, NULL, e_gate, e_up, e_gate, cnt, FF, 0);
                    }
                    v4_linear_batch(m->rt, &m->abuf, wviews[cur_b][j].down, L->tdown, H, FF, cnt, e_gate, e_down, H);
                    for (int c = 0; c < cnt; c++) {
                        const float *src = e_down + (size_t)c * (size_t)H;
                        if (rank_out) {
                            float *dst = rank_out + ((size_t)exp_tok[o0 + c] * (size_t)TOPK + (size_t)exp_rank[o0 + c]) * (size_t)H;
                            memcpy(dst, src, (size_t)H * sizeof(float));
                        } else {
                            v4_add_vec_scaled_f32(m->moe_out + (size_t)exp_tok[o0 + c] * (size_t)H, src, H, exp_wt[o0 + c]);
                        }
                    }
                }
            }
            tripi_stream_release_batch(m->stream_store, wviews[cur_b], wcnt[cur_b]);
            cur_b = nxt_b;
        }
    } else {
        for (int base = 0; base < n_active; base += wave_sz) {
            const int cw = (n_active - base < wave_sz) ? (n_active - base) : wave_sz;
            TriPiExpertView views[32];
            int n_hits = 0;
            if (tripi_stream_begin_batch(m->stream_store, l, act_exps + base, cw, bypass, views, &n_hits) != 0) {
                m->stream_last_err = -6;
                goto cleanup;
            }
            if (!is_prefill && base + cw >= n_active) {
                const int pf_row = (m->in_verify && m->spec_keep_rows >= 2 && m->spec_keep_rows < n)
                                 ? (m->spec_keep_rows - 1) : (n - 1);
                v4_moe_stream_prefetch_next(m, l, m->x_buf + (size_t)pf_row * (size_t)H,
                                            top_ids + (size_t)pf_row * (size_t)TOPK, TOPK);
            }
            for (int pass = 0; pass < 2; pass++) {
                if (pass == 1 && n_hits < cw) {
                    if (tripi_stream_wait_batch(m->stream_store, views, cw) != 0) {
                        tripi_stream_release_batch(m->stream_store, views, cw);
                        m->stream_last_err = -7;
                        goto cleanup;
                    }
                }
                for (int j = 0; j < cw; j++) {
                    if ((views[j].was_hit != 0) != (pass == 0)) continue;
                    const int e = act_exps[base + j];
                    const int o0 = exp_off[e], cnt = counts[e];
                    for (int c = 0; c < cnt; c++) {
                        memcpy(e_in + (size_t)c * (size_t)H, m->h_buf + (size_t)exp_tok[o0 + c] * (size_t)H, (size_t)H * sizeof(float));
                    }
                    v4_linear_batch(m->rt, &m->abuf, views[j].gate, L->tgate, FF, H, cnt, e_in, e_gate, FF);
                    v4_linear_batch(m->rt, &m->abuf, views[j].up,   L->tup,   FF, H, cnt, e_in, e_up,   FF);
                    if (s->act_type == 1) {
                        for (int c = 0; c < cnt; c++) v4_moe_act_mul_row(e_gate + (size_t)c * (size_t)FF, e_up + (size_t)c * (size_t)FF, e_gate + (size_t)c * (size_t)FF, FF, 1);
                    } else {
                        v4_swiglu_batch(m->rt, NULL, e_gate, e_up, e_gate, cnt, FF, 0);
                    }
                    v4_linear_batch(m->rt, &m->abuf, views[j].down, L->tdown, H, FF, cnt, e_gate, e_down, H);
                    for (int c = 0; c < cnt; c++) {
                        const float *src = e_down + (size_t)c * (size_t)H;
                        if (rank_out) {
                            float *dst = rank_out + ((size_t)exp_tok[o0 + c] * (size_t)TOPK + (size_t)exp_rank[o0 + c]) * (size_t)H;
                            memcpy(dst, src, (size_t)H * sizeof(float));
                        } else {
                            v4_add_vec_scaled_f32(m->moe_out + (size_t)exp_tok[o0 + c] * (size_t)H, src, H, exp_wt[o0 + c]);
                        }
                    }
                }
            }
            tripi_stream_release_batch(m->stream_store, views, cw);
        }
    }

    if (rank_out) {
        for (int t = 0; t < n; t++) {
            float *xt = m->x_buf + (size_t)t * (size_t)H;
            for (int k = 0; k < TOPK; k++) {
                const int e = top_ids[t * TOPK + k];
                if (e < 0 || e >= NE) continue;
                const float *rk = rank_out + ((size_t)t * (size_t)TOPK + (size_t)k) * (size_t)H;
                v4_add_vec_scaled_f32(xt, rk, H, top_wts[t * TOPK + k]);
            }
        }
    } else {
        v4_add_vec_f32(m->x_buf, m->moe_out, n * H);
    }

cleanup:
    free(rank_out); free(exp_rank);
    free(exp_tok); free(exp_wt);
    free(e_in); free(e_gate); free(e_up); free(e_down);
}

static void v4_moe_run_cpu_shexp_add(
    TriPiV4Moe *m, int l_w, int n, float *dst_buf
) {
    const TriPiV4MoeLayer *L = &m->layers[l_w];
    const int H = m->spec.H, sff = L->shexp_ff;
    if (sff <= 0) return;
    const uint8_t *wg = (n > 1 && L->wshexp_gate_pf) ? L->wshexp_gate_pf : L->wshexp_gate;
    const int      tg = (n > 1 && L->wshexp_gate_pf) ? L->tshexp_gate_pf : L->tshexp_gate;
    const uint8_t *wu = (n > 1 && L->wshexp_up_pf)   ? L->wshexp_up_pf   : L->wshexp_up;
    const int      tu = (n > 1 && L->wshexp_up_pf)   ? L->tshexp_up_pf   : L->tshexp_up;
    const uint8_t *wd = (n > 1 && L->wshexp_down_pf) ? L->wshexp_down_pf : L->wshexp_down;
    const int      td = (n > 1 && L->wshexp_down_pf) ? L->tshexp_down_pf : L->tshexp_down;
    v4_linear_batch(m->rt, &m->abuf, wg, tg, sff, H, n, m->h_buf, m->dense_gate, sff);
    v4_linear_batch(m->rt, &m->abuf, wu, tu, sff, H, n, m->h_buf, m->dense_up,   sff);
    v4_moe_apply_lora_slot(m, l_w, TRIPI_LORA_SHEXP_GATE, m->h_buf, H, n, m->dense_gate, sff);
    v4_moe_apply_lora_slot(m, l_w, TRIPI_LORA_SHEXP_UP,   m->h_buf, H, n, m->dense_up,   sff);
    v4_swiglu_batch(m->rt, NULL, m->dense_gate, m->dense_up, m->dense_gate, n, sff, 0);
    v4_linear_batch(m->rt, &m->abuf, wd, td, H, sff, n, m->dense_gate, m->o_buf, H);
    v4_moe_apply_lora_slot(m, l_w, TRIPI_LORA_SHEXP_DOWN, m->dense_gate, sff, n, m->o_buf, H);
    for (int t = 0; t < n; t++) {
        const float *ht = m->h_buf + (size_t)t * (size_t)H;
        float sg = 1.0f;
        if (L->shexp_gate_inp) {
            float dot = 0.0f;
            int i = 0;
#if defined(__aarch64__)
            float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
            for (; i + 8 <= H; i += 8) {
                a0 = vfmaq_f32(a0, vld1q_f32(ht + i),     vld1q_f32(L->shexp_gate_inp + i));
                a1 = vfmaq_f32(a1, vld1q_f32(ht + i + 4), vld1q_f32(L->shexp_gate_inp + i + 4));
            }
            dot = vaddvq_f32(vaddq_f32(a0, a1));
#endif
            for (; i < H; i++) dot += ht[i] * L->shexp_gate_inp[i];
            sg = 1.0f / (1.0f + expf(-dot));
        }
        v4_add_vec_scaled_f32(dst_buf + (size_t)t * (size_t)H, m->o_buf + (size_t)t * (size_t)H, H, sg);
    }
}

static void v4_moe_run_single_layer_ex(
    TriPiV4Moe *m, int l_w, int l_m, int n, int pos0, int32_t *top_ids, float *top_wts,
    int skip_in_norm, const float *fuse_next_attn_norm, int *out_next_norm_done
) {
    if (out_next_norm_done) *out_next_norm_done = 0;
    const TriPiV4MoeSpec *s = &m->spec;
    const int H = s->H, TOPK = v4_moe_active_topk(m);
    const TriPiV4MoeLayer *L = &m->layers[l_w];
    const int skip_moe    = (!L->is_dense_ffn && m->skip_stride >= 2 && (l_w % m->skip_stride) == 1);
    const int early_route = (s->pre_attn_router && !L->is_dense_ffn && !skip_moe);
    if (early_route) {
        v4_moe_int_route_tokens(m, L, m->x_buf, n, top_ids, top_wts);
    }
    v4_moe_run_layer_attn_ex(m, l_m, n, pos0, early_route ? top_ids : NULL, skip_in_norm);

    if (L->is_dense_ffn) {
        const int dff = L->ff_exp;
        const uint32_t lmask = v4_moe_int_hdmd_layer_mask(m, l_w);
        const int use_ffn_pf = (n > 8 && !m->in_verify);
        const uint8_t *wg = (use_ffn_pf && L->wgate_pf_exps) ? L->wgate_pf_exps : L->wgate_exps;
        const int      tg = (use_ffn_pf && L->wgate_pf_exps) ? L->tgate_pf      : L->tgate;
        const uint8_t *wu = (use_ffn_pf && L->wup_pf_exps)   ? L->wup_pf_exps   : L->wup_exps;
        const int      tu = (use_ffn_pf && L->wup_pf_exps)   ? L->tup_pf        : L->tup;
        const uint8_t *wd = (use_ffn_pf && L->wdown_pf_exps) ? L->wdown_pf_exps : L->wdown_exps;
        const int      td = (use_ffn_pf && L->wdown_pf_exps) ? L->tdown_pf      : L->tdown;
        const float *h_rot = m->h_buf;
        if (lmask & (TRIPI_V4_HDMD_GATE | TRIPI_V4_HDMD_UP)) {
            v4_moe_int_hdmd_transform_batch(m, m->h_buf, m->hdmd_buf, n, H, 0, 0, 0);
            h_rot = m->hdmd_buf;
        }
        const float *xg = (lmask & TRIPI_V4_HDMD_GATE) ? h_rot : m->h_buf;
        const float *xu = (lmask & TRIPI_V4_HDMD_UP)   ? h_rot : m->h_buf;
        int ffn_down_done = 0;
        if (use_ffn_pf && tg == tu && xg == xu && s->act_type == 0 &&
            !v4_moe_layer_has_ffn_gu_lora(m, l_w) &&
            !v4_lora_rt_has(&m->lora, l_w, TRIPI_LORA_FFN_DOWN) &&
            !(lmask & TRIPI_V4_HDMD_DOWN) &&
            (tg == TRIPI_V4_FMT_Q8_I8MM4 || tg == TRIPI_GGML_Q8_0) &&
            (td == TRIPI_V4_FMT_Q8_I8MM4 || td == TRIPI_GGML_Q8_0) &&
            m->dense_gate && m->max_pf > 0 && m->max_dense_ff > 0) {
            const size_t scratch_b = (size_t)m->max_pf * (size_t)m->max_dense_ff * sizeof(float);
            ffn_down_done = v4_dense_ffn_q8_fused_batch(
                m->rt, &m->abuf, wg, wu, wd, tg, td, H, dff, n, xg, m->o_buf, m->dense_gate, scratch_b
            );
        }
        if (!ffn_down_done) {
            if (tg == tu && xg == xu && s->act_type == 0 && !v4_moe_layer_has_ffn_gu_lora(m, l_w) &&
                !(tg == TRIPI_GGML_PQ2_0 && n == 48 && m->env_pq48_block > 0)) {
                const int tile = (tg == TRIPI_V4_FMT_Q4_G32) ? 4 :
                                 ((tg == TRIPI_GGML_Q4_K || tg == TRIPI_GGML_Q5_K || tg == TRIPI_GGML_IQ4_NL ||
                                   v4_fmt_uses_m16_q8k_smmla(tg, H)) ? 16 : TRIPI_V4_MAX_M_TILE);
                for (int m0 = 0; m0 < n; m0 += tile) {
                    int mc = (n - m0 < tile) ? (n - m0) : tile;
                    v4_quant_act_for_fmt(m->rt, &m->abuf, xg + (size_t)m0 * (size_t)H, mc, H, tg);
                    TriPiV4LinSwiGluCtx sc = {
                        m->rt, &m->abuf, wg, wu,
                        m->dense_gate + (size_t)m0 * (size_t)dff,
                        m->dense_up   + (size_t)m0 * (size_t)dff,
                        tg, dff, H, mc, dff
                    };
                    tripi_v4_parallel(m->rt, v4_lin_swiglu_task, &sc);
                }
            } else {
                v4_linear_batch(m->rt, &m->abuf, wg, tg, dff, H, n, xg, m->dense_gate, dff);
                v4_linear_batch(m->rt, &m->abuf, wu, tu, dff, H, n, xu, m->dense_up,   dff);
                v4_moe_apply_lora_slot(m, l_w, TRIPI_LORA_FFN_GATE, xg, H, n, m->dense_gate, dff);
                v4_moe_apply_lora_slot(m, l_w, TRIPI_LORA_FFN_UP,   xu, H, n, m->dense_up,   dff);
                v4_lora_rt_apply_split2(m->rt, &m->abuf, &m->lora, l_w, TRIPI_LORA_FFN_GATE_UP, m->h_buf, H, n,
                                        m->dense_gate, dff, dff, m->dense_up, dff, dff);
                if (s->act_type == 1) {
                    for (int t = 0; t < n; t++) {
                        v4_moe_act_mul_row(m->dense_gate + (size_t)t * (size_t)dff,
                                           m->dense_up   + (size_t)t * (size_t)dff,
                                           m->dense_gate + (size_t)t * (size_t)dff, dff, 1);
                    }
                } else {
                    v4_swiglu_batch(m->rt, NULL, m->dense_gate, m->dense_up, m->dense_gate, n, dff, 0);
                }
            }
            if (lmask & TRIPI_V4_HDMD_DOWN) {
                v4_moe_int_hdmd_transform_batch(m, m->dense_gate, m->dense_gate, n, dff, 0, 0, 0);
            }
            v4_linear_batch(m->rt, &m->abuf, wd, td, H, dff, n, m->dense_gate, m->o_buf, H);
            v4_moe_apply_lora_slot(m, l_w, TRIPI_LORA_FFN_DOWN, m->dense_gate, dff, n, m->o_buf, H);
        }
        if (L->post_ffw_norm) {
            const float pn_eps = (s->post_norm_eps > 0.0f) ? s->post_norm_eps : s->eps;
            v4_rmsnorm_batch(m->rt, m->o_buf, L->post_ffw_norm, H, pn_eps, m->o_buf, n);
        }
        if (fuse_next_attn_norm && n >= 4) {
            v4_residual_add_rmsnorm_batch(m->rt, m->x_buf, m->o_buf, fuse_next_attn_norm, H, s->eps, m->h_buf, n);
            if (out_next_norm_done) *out_next_norm_done = 1;
        } else {
            v4_add_vec_f32_batch(m->rt, m->x_buf, m->o_buf, n, H);
        }
        return;
    }

    if (skip_moe) return;

    if (!early_route) {
        v4_moe_int_route_tokens(m, L, s->pre_attn_router ? m->router_in : m->h_buf, n, top_ids, top_wts);
    }
    if (m->in_verify && m->spec_keep_rows >= 2 && m->spec_keep_rows < n) {
        (void)tripi_spec_moe_skip_tail_strided(n, TOPK, TOPK, m->spec_keep_rows, top_ids, top_wts);
    }
    if (m->in_verify && m->stream_store && !L->wgate_exps && n >= 2 &&
        tripi_spec_moe_prune_allowed(m->spec_keep_rows, tripi_spec_moe_mask_enabled(), m->spec_exact_replay) &&
        tripi_moe_prune_mode_from_env() != TRIPI_MOE_PRUNE_OFF) {
        TriPiMoePruneConfig pcfg = tripi_moe_prune_config_from_env(TOPK);
        (void)tripi_moe_prune_strided(n, TOPK, TOPK, s->NE, top_ids, top_wts, &pcfg, NULL);
    }

    {
        uint64_t seen[8] = {0};
        uint64_t ucnt = 0;
        for (int ii = 0; ii < n * TOPK; ii++) {
            int e = top_ids[ii];
            if (e >= 0 && e < 512) {
                uint64_t bit = 1ULL << (unsigned)(e & 63);
                if (!(seen[e >> 6] & bit)) { seen[e >> 6] |= bit; ucnt++; }
            }
        }
        m->prof.layers_exec++;
        m->prof.unique_experts_sum += ucnt;
        m->prof.expert_bytes_sum += ucnt * (L->gate_stride + L->up_stride + L->down_stride);
    }

    int gpu_sh = (m->gpu_sh_submit && m->gpu_sh_wait_add && L->shexp_ff > 0 &&
                  !v4_moe_layer_has_shexp_lora(m, l_w) &&
                  n >= m->gpu_sh_min_m && n <= m->gpu_sh_max_m &&
                  m->gpu_sh_submit(l_w, m->h_buf, n) == 0);

    if (m->stream_store && !L->wgate_exps) {
        v4_moe_run_stream_layer(m, l_w, n, pos0, top_ids, top_wts);
        if (m->stream_last_err != 0) return;
    } else if (n == 1) {
        if (v4_moe_int_run_m1_experts(m, L, top_ids, top_wts, TOPK) != 0) return;
        if (L->ffn_res_hs && L->ffn_res_s) {
            for (int i = 0; i < H; i++) {
                float m_acc = 0.0f;
                for (int k = 0; k < TOPK; k++) m_acc += m->thr_acc[(size_t)k * (size_t)H + i];
                float v = m_acc * L->ffn_res_hs[i] + m->x_buf[i] * L->ffn_res_s[i];
                if (L->ffn_res_b) v += L->ffn_res_b[i];
                m->x_buf[i] = v;
            }
        } else {
            v4_moe_int_reduce_m1_acc(m->x_buf, m->thr_acc, TOPK, H);
        }
    } else {
        memset(m->moe_out, 0, (size_t)n * (size_t)H * sizeof(float));
        tripi_v4_moe_run_experts_batch(m, l_w, m->h_buf, n, top_ids, top_wts, 0, s->NE, m->moe_out);
        if (L->ffn_res_hs && L->ffn_res_s) {
            for (int t = 0; t < n; t++) {
                float *xt = m->x_buf + (size_t)t * (size_t)H;
                const float *mt = m->moe_out + (size_t)t * (size_t)H;
                for (int i = 0; i < H; i++) {
                    float v = mt[i] * L->ffn_res_hs[i] + xt[i] * L->ffn_res_s[i];
                    if (L->ffn_res_b) v += L->ffn_res_b[i];
                    xt[i] = v;
                }
            }
        } else {
            v4_add_vec_f32(m->x_buf, m->moe_out, n * H);
        }
    }

    int gpu_sh_ok = 0;
    if (gpu_sh) {
        if (m->gpu_sh_wait_add(n, m->x_buf) == 0) {
            gpu_sh_ok = 1;
        } else {
            fprintf(stderr,
                    "tripi_v4_moe: GPU shared-expert wait failed on layer %d; disabling GPU shared-expert and falling back to CPU\n",
                    l_w);
            m->gpu_sh_submit   = NULL;
            m->gpu_sh_wait_add = NULL;
            m->gpu_sh_min_m    = 0;
            m->gpu_sh_max_m    = 0;
        }
    }
    if (!gpu_sh_ok && L->shexp_ff > 0) {
        v4_moe_run_cpu_shexp_add(m, l_w, n, m->x_buf);
    }
}

static inline void v4_moe_run_single_layer(
    TriPiV4Moe *m, int l_w, int l_m, int n, int pos0, int32_t *top_ids, float *top_wts
) {
    v4_moe_run_single_layer_ex(m, l_w, l_m, n, pos0, top_ids, top_wts, 0, NULL, NULL);
}

/* ============================================================================
 * 7. Relay, Loop, Forward, Prefill, Step, Head & Logits
 * ============================================================================ */

void tripi_v4_moe_apply_relay_if_needed(TriPiV4Moe *m, int l_w, int n) {
    if (!m || !m->active || n <= 0) return;
    const TriPiV4MoeSpec *s = &m->spec;
    if (!s->relay_w || l_w != s->relay_after_layer) return;
    const int H = s->H;
    v4_linear_batch(m->rt, &m->abuf, s->relay_w, s->relay_type, H, H, n, m->x_buf, m->o_buf, H);
    if (s->relay_b) {
        for (int t = 0; t < n; t++) {
            float *xt = m->x_buf + (size_t)t * (size_t)H;
            const float *ot = m->o_buf + (size_t)t * (size_t)H;
            for (int i = 0; i < H; i++) xt[i] = ot[i] + s->relay_b[i];
        }
    } else {
        memcpy(m->x_buf, m->o_buf, (size_t)n * (size_t)H * sizeof(float));
    }
}

void tripi_v4_moe_apply_inter_loop_norm(TriPiV4Moe *m, int n) {
    if (!m || !m->active || n <= 0 || !m->spec.out_norm) return;
    const int H = m->spec.H;
    for (int t = 0; t < n; t++) {
        v4_rmsnorm(m->x_buf + (size_t)t * (size_t)H, m->spec.out_norm, H, m->spec.eps,
                   m->x_buf + (size_t)t * (size_t)H);
    }
}

int tripi_v4_moe_num_loops(const TriPiV4Moe *m) {
    if (!m || !m->active) return 1;
    return (m->spec.num_loops > 1) ? m->spec.num_loops : 1;
}

int tripi_v4_moe_skip_loop_final_norm(const TriPiV4Moe *m) {
    if (!m || !m->active) return 1;
    return m->spec.skip_loop_final_norm ? 1 : 0;
}

void tripi_v4_moe_capture_aux_at(TriPiV4Moe *m, int aux_id, int n) {
    if (!m || !m->active || m->n_aux <= 0 || !m->aux_buf || n <= 0) return;
    const int H = m->spec.H;
    if (n > m->max_pf) n = m->max_pf;
    for (int ai = 0; ai < m->n_aux; ai++) {
        if (m->aux_layers[ai] == aux_id) {
            for (int t = 0; t < n; t++) {
                memcpy(m->aux_buf + ((size_t)t * (size_t)m->n_aux + (size_t)ai) * (size_t)H,
                       m->x_buf + (size_t)t * (size_t)H, (size_t)H * sizeof(float));
            }
        }
    }
}

void tripi_v4_moe_capture_final_aux(TriPiV4Moe *m, int n) {
    if (!m || !m->active || n <= 0) return;
    tripi_v4_moe_capture_aux_at(m, v4_moe_nl_mem(m), n);
}

void tripi_v4_moe_get_all_h_norm(TriPiV4Moe *m, int n, float *out_h_norm) {
    if (!m || !m->active || !out_h_norm || n <= 0) return;
    const TriPiV4MoeSpec *s = &m->spec;
    for (int t = 0; t < n; t++) {
        v4_rmsnorm(m->x_buf + (size_t)t * (size_t)s->H, s->out_norm, s->H, s->eps,
                   out_h_norm + (size_t)t * (size_t)s->H);
    }
}

void v4_moe_int_forward_chunk_ex(
    TriPiV4Moe *m, const int32_t *ids, const float *embeds_opt, int n, int pos0
) {
    const TriPiV4MoeSpec *s = &m->spec;
    const int H = s->H, TOPK = v4_moe_active_topk(m);
    const size_t emb_rb = tripi_ggml_row_bytes(s->tok_embd_type, H);

    if (embeds_opt) {
        memcpy(m->x_buf, embeds_opt, (size_t)n * (size_t)H * sizeof(float));
        if (s->embd_rms_norm) {
            for (int t = 0; t < n; t++) {
                float *xt = m->x_buf + (size_t)t * (size_t)H;
                v4_rmsnorm(xt, NULL, H, s->eps, xt);
            }
        }
    } else {
        if (!ids) { m->stream_last_err = -22; return; }
        const int inv_emb = (m->hdmd_block_size > 0 && (m->hdmd_global_mask & TRIPI_V4_HDMD_EMBD));
        for (int t = 0; t < n; t++) {
            int32_t tid_tok = ids[t];
            if (tid_tok < 0 || tid_tok >= s->vocab) { m->stream_last_err = -22; return; }
            float *xt = m->x_buf + (size_t)t * (size_t)H;
            tripi_dequant_row(s->tok_embd + (size_t)tid_tok * emb_rb, s->tok_embd_type, H, xt);
            if (inv_emb) v4_moe_int_hdmd_inverse_row(m, xt, H);
            if (s->embd_rms_norm) v4_rmsnorm(xt, NULL, H, s->eps, xt);
        }
    }
    v4_moe_int_zaya_apply_res_scale_in(m, n);

    const size_t top_need = (TOPK > 0) ? (size_t)n * (size_t)TOPK : 0u;
    int32_t *top_ids = (top_need > 0u)
        ? ((m->batch_top_ids && top_need <= m->top_buf_cap) ? m->batch_top_ids : (int32_t *)malloc(top_need * sizeof(int32_t)))
        : NULL;
    float   *top_wts = (top_need > 0u)
        ? ((m->batch_top_wts && top_need <= m->top_buf_cap) ? m->batch_top_wts : (float   *)malloc(top_need * sizeof(float)))
        : NULL;
    if (top_need > 0u && (!top_ids || !top_wts)) {
        m->stream_last_err = -12;
        goto done_fwd;
    }

    m->last_chunk_n = n;
    m->prof.calls++;
    m->prof.tokens_exec += (uint64_t)n;

    if (!m->loopres_active) {
        const int n_loops = (s->num_loops > 1) ? s->num_loops : 1;
        for (int lp = 0; lp < n_loops; lp++) {
            int next_norm_done = 0;
            for (int l = 0; l < s->nl; l++) {
                const int can_fuse_next = (l + 1 < s->nl && (!s->relay_w || l != s->relay_after_layer));
                const float *next_an = can_fuse_next ? m->layers[l + 1].attn_norm : NULL;
                int produced_next = 0;
                v4_moe_run_single_layer_ex(
                    m, l, lp * s->nl + l, n, pos0, top_ids, top_wts,
                    next_norm_done, next_an, &produced_next
                );
                if (m->stream_last_err != 0) goto done_fwd;
                tripi_v4_moe_apply_relay_if_needed(m, l, n);
                next_norm_done = produced_next;
            }
            if (lp + 1 < n_loops && !s->skip_loop_final_norm) {
                tripi_v4_moe_apply_inter_loop_norm(m, n);
            }
        }
    } else {
        const TriPiV4LoopResSpec *ls = &m->loopres_spec;
        const int loop_start = ls->loop_start;
        const int loop_end   = ls->loop_end;
        const int R          = ls->num_loops;
        const int num_sb     = m->loopres_num_sb;

        tripi_v4_moe_capture_aux_at(m, 0, n);

        for (int l = 0; l < loop_start; l++) {
            v4_moe_run_single_layer(m, l, l, n, pos0, top_ids, top_wts);
            if (m->stream_last_err != 0) goto done_fwd;
            tripi_v4_moe_capture_aux_at(m, l + 1, n);
        }
        if (tripi_v4_moe_loopres_store_bank(m, 0, n) != 0) {
            m->stream_last_err = -14;
            goto done_fwd;
        }

        for (int sb = 0; sb < num_sb; sb++) {
            const int sb_base = loop_start + 4 * sb;
            for (int k = 0; k < 4; k++) {
                v4_moe_run_single_layer(m, sb_base + k, sb_base + k, n, pos0, top_ids, top_wts);
                if (m->stream_last_err != 0) goto done_fwd;
            }
            if (tripi_v4_moe_loopres_store_bank(m, 1 + sb, n) != 0) {
                m->stream_last_err = -14;
                goto done_fwd;
            }
        }

        for (int r = 2; r <= R; r++) {
            for (int sb = 0; sb < num_sb; sb++) {
                if (!ls->granularity_loop || sb == 0) {
                    if (tripi_v4_moe_loopres_route(m, r, sb, n) != 0) {
                        m->stream_last_err = -14;
                        goto done_fwd;
                    }
                }
                const int sb_base = loop_start + 4 * sb;
                for (int k = 0; k < 4; k++) {
                    const int il   = sb_base + k;
                    const int il_m = v4_moe_loopres_mem_layer(m, il, r);
                    v4_moe_run_single_layer(m, il, il_m, n, pos0, top_ids, top_wts);
                    if (m->stream_last_err != 0) goto done_fwd;
                    if (r == R && (il + 1) < loop_end) {
                        tripi_v4_moe_capture_aux_at(m, il + 1, n);
                    }
                }
                if (tripi_v4_moe_loopres_store_bank(m, 1 + (r - 1) * num_sb + sb, n) != 0) {
                    m->stream_last_err = -14;
                    goto done_fwd;
                }
            }
            if (r == R && ls->exit_attn) {
                if (tripi_v4_moe_loopres_route(m, r, num_sb, n) != 0) {
                    m->stream_last_err = -14;
                    goto done_fwd;
                }
            }
            if (r == R) {
                tripi_v4_moe_capture_aux_at(m, loop_end, n);
            }
        }

        for (int l = loop_end; l < s->nl; l++) {
            v4_moe_run_single_layer(m, l, l, n, pos0, top_ids, top_wts);
            if (m->stream_last_err != 0) goto done_fwd;
            tripi_v4_moe_capture_aux_at(m, l + 1, n);
        }
    }

done_fwd:
    if (top_ids && top_ids != m->batch_top_ids) free(top_ids);
    if (top_wts && top_wts != m->batch_top_wts) free(top_wts);
}

int32_t tripi_v4_moe_prefill_embeds(
    TriPiV4Moe *m, const int32_t *ids, const float *embeds, int n, int pos0, float *out_h_opt, int do_head
) {
    if (!m || !m->active || n <= 0) return -1;
    const TriPiV4MoeSpec *s = &m->spec;
    const int eff_max_pf = (m->loopres_active && m->loopres_bank_cap > 0) ? m->loopres_bank_cap : m->max_pf;
    int done = 0, last_n = 0;
    while (done < n) {
        int cur = (n - done < eff_max_pf) ? (n - done) : eff_max_pf;
        v4_moe_int_forward_chunk_ex(m, ids ? (ids + done) : NULL,
                                    embeds ? (embeds + (size_t)done * (size_t)s->H) : NULL,
                                    cur, pos0 + done);
        if (m->stream_last_err != 0) {
            m->mhsp_n_pos = 0;
            m->mhsp_has_embeds = 0;
            m->mhsp_has_mrope = 0;
            return -1;
        }
        done += cur;
        last_n = cur;
    }
    if (ids && tripi_v4_moe_supports_mhsp(m)) {
        if (tripi_v4_moe_mhsp_record_tokens(m, ids, n, pos0) == 0) {
            if (pos0 == 0) {
                m->mhsp_has_embeds = 0;
                m->mhsp_has_mrope  = 0;
            }
            if (embeds) m->mhsp_has_embeds = 1;
            if (m->mrope_active || m->mrope_delta != 0) m->mhsp_has_mrope = 1;
        } else {
            m->mhsp_has_embeds = 0;
            m->mhsp_has_mrope  = 0;
        }
    } else {
        m->mhsp_n_pos = 0;
        m->mhsp_has_embeds = 0;
        m->mhsp_has_mrope = 0;
    }
    m->kv_seq_pos = pos0 + n;
    float *h_last = m->tmp_h_buf;
    float *h_rot  = m->tmp_h2_buf;
    v4_rmsnorm(m->x_buf + (size_t)(last_n - 1) * (size_t)s->H, s->out_norm, s->H, s->eps, h_last);
    if (out_h_opt) memcpy(out_h_opt, h_last, (size_t)s->H * sizeof(float));
    if (!do_head) return -1;
    const float *h_in = v4_moe_int_hdmd_prep_head_row(m, h_last, h_rot, s->H);
    return v4_run_head_slice(m->rt, &m->abuf, s->output_w, s->output_type, s->vocab, s->H,
                             h_in, 0, s->vocab, NULL, NULL);
}

int32_t tripi_v4_moe_prefill(
    TriPiV4Moe *m, const int32_t *ids, int n, int pos0, float *out_h_opt, int do_head
) {
    return tripi_v4_moe_prefill_embeds(m, ids, NULL, n, pos0, out_h_opt, do_head);
}

int tripi_v4_moe_prefill_all_h(
    TriPiV4Moe *m, const int32_t *ids, int n, int pos0, float *out_all_h
) {
    if (!m || !m->active || !ids || !out_all_h || n <= 0) return -1;
    m->mhsp_n_pos = 0;
    m->mhsp_has_embeds = 0;
    m->mhsp_has_mrope = 0;
    const TriPiV4MoeSpec *s = &m->spec;
    const int eff_max_pf = (m->loopres_active && m->loopres_bank_cap > 0) ? m->loopres_bank_cap : m->max_pf;
    int done = 0;
    while (done < n) {
        int cur = (n - done < eff_max_pf) ? (n - done) : eff_max_pf;
        v4_moe_int_forward_chunk_ex(m, ids + done, NULL, cur, pos0 + done);
        if (m->stream_last_err != 0) return -1;
        for (int t = 0; t < cur; t++) {
            v4_rmsnorm(m->x_buf + (size_t)t * (size_t)s->H, s->out_norm, s->H, s->eps,
                       out_all_h + (size_t)(done + t) * (size_t)s->H);
        }
        done += cur;
    }
    m->kv_seq_pos = pos0 + n;
    return 0;
}

int32_t tripi_v4_moe_step(
    TriPiV4Moe *m, int32_t tok, int pos, float *out_h_opt, int head_r0, int head_r1, float *out_best_val
) {
    if (!m || !m->active) return -1;
    m->mhsp_n_pos = 0;
    m->mhsp_has_embeds = 0;
    m->mhsp_has_mrope = 0;
    const TriPiV4MoeSpec *s = &m->spec;
    v4_moe_int_forward_chunk_ex(m, &tok, NULL, 1, pos);
    if (m->stream_last_err != 0) return -1;
    m->kv_seq_pos = pos + 1;
    float *h_last = m->tmp_h_buf;
    float *h_rot  = m->tmp_h2_buf;
    v4_rmsnorm(m->x_buf, s->out_norm, s->H, s->eps, h_last);
    if (out_h_opt) memcpy(out_h_opt, h_last, (size_t)s->H * sizeof(float));
    if (head_r1 < 0) return -1;
    const float *h_in = v4_moe_int_hdmd_prep_head_row(m, h_last, h_rot, s->H);
    return v4_run_head_slice(m->rt, &m->abuf, s->output_w, s->output_type, s->vocab, s->H,
                             h_in, head_r0, head_r1, out_best_val, NULL);
}

void tripi_v4_moe_body_step(
    TriPiV4Moe *m, int32_t tok, int pos, float *out_x_raw, float *out_h_norm
) {
    if (!m || !m->active) return;
    m->mhsp_n_pos = 0;
    m->mhsp_has_embeds = 0;
    m->mhsp_has_mrope = 0;
    const TriPiV4MoeSpec *s = &m->spec;
    v4_moe_int_forward_chunk_ex(m, &tok, NULL, 1, pos);
    if (out_x_raw)  memcpy(out_x_raw, m->x_buf, (size_t)s->H * sizeof(float));
    if (out_h_norm) v4_rmsnorm(m->x_buf, s->out_norm, s->H, s->eps, out_h_norm);
}

void tripi_v4_moe_head_slice(
    TriPiV4Moe *m, const float *h_normed, int r0, int r1, float *out_val, int32_t *out_id
) {
    if (!m || !m->active || !h_normed || !out_id) return;
    const TriPiV4MoeSpec *s = &m->spec;
    float *h_rot = m->tmp_h2_buf;
    const float *h_in = v4_moe_int_hdmd_prep_head_row(m, h_normed, h_rot, s->H);
    *out_id = v4_run_head_slice(m->rt, &m->abuf, s->output_w, s->output_type, s->vocab, s->H,
                                h_in, r0, r1, out_val, NULL);
}

void tripi_v4_moe_head_batch_slice(
    TriPiV4Moe *m, const float *h_all, int M_tok, int r0, int r1, float *out_vals, int32_t *out_ids
) {
    if (!m || !m->active || !h_all || !out_ids || M_tok <= 0) return;
    const TriPiV4MoeSpec *s = &m->spec;
    int done = 0;
    while (done < M_tok) {
        int cur = (M_tok - done > m->max_pf) ? m->max_pf : (M_tok - done);
        const float *h_in = h_all + (size_t)done * (size_t)s->H;
        if (m->hdmd_block_size > 0 && (m->hdmd_global_mask & TRIPI_V4_HDMD_OUTPUT)) {
            v4_moe_int_hdmd_transform_batch(m, h_in, m->hdmd_buf, cur, s->H, 0, 0, 0);
            h_in = m->hdmd_buf;
        }
        v4_run_head_batch_argmax_slice(m->rt, &m->abuf, s->output_w, s->output_type, s->vocab, s->H,
                                       h_in, cur, r0, r1, out_vals ? (out_vals + done) : NULL, out_ids + done);
        done += cur;
    }
}

void tripi_v4_moe_prep_head_rows(TriPiV4Moe *m, const float *h_normed, int M_tok, float *out_h_rot) {
    if (!m || !m->active || !h_normed || !out_h_rot || M_tok <= 0) return;
    const int H = m->spec.H;
    if (m->hdmd_block_size > 0 && (m->hdmd_global_mask & TRIPI_V4_HDMD_OUTPUT)) {
        v4_moe_int_hdmd_transform_batch(m, h_normed, out_h_rot, M_tok, H, 0, 0, 0);
    } else if (out_h_rot != h_normed) {
        memcpy(out_h_rot, h_normed, (size_t)M_tok * (size_t)H * sizeof(float));
    }
}

void tripi_v4_moe_head_batch_topk(
    TriPiV4Moe *m, const float *h_all, int M_tok, int K, int mask_id,
    int32_t *out_ids, float *out_logp, float *out_lse_opt
) {
    if (!m || !m->active || !h_all || !out_ids || !out_logp || M_tok <= 0 || K <= 0) return;
    const TriPiV4MoeSpec *s = &m->spec;
    const float *h_in = h_all;
    if (m->hdmd_block_size > 0 && (m->hdmd_global_mask & TRIPI_V4_HDMD_OUTPUT)) {
        v4_moe_int_hdmd_transform_batch(m, h_all, m->hdmd_buf, M_tok, s->H, 0, 0, 0);
        h_in = m->hdmd_buf;
    }
    v4_run_head_batch_topk(m->rt, &m->abuf, s->output_w, s->output_type, s->vocab, s->H,
                           h_in, M_tok, K, mask_id, out_ids, out_logp, out_lse_opt);
}

void tripi_v4_moe_head_batch_argmax(TriPiV4Moe *m, const float *h_all, int M_tok, int32_t *out_ids) {
    if (!m || !m->active || M_tok <= 0 || !h_all || !out_ids) return;
    const TriPiV4MoeSpec *s = &m->spec;
    const float *h_in = h_all;
    if (m->hdmd_block_size > 0 && (m->hdmd_global_mask & TRIPI_V4_HDMD_OUTPUT)) {
        v4_moe_int_hdmd_transform_batch(m, h_all, m->hdmd_buf, M_tok, s->H, 0, 0, 0);
        h_in = m->hdmd_buf;
    }
    v4_run_head_batch_argmax(m->rt, &m->abuf, s->output_w, s->output_type, s->vocab, s->H, h_in, M_tok, out_ids);
}

void tripi_v4_moe_head_batch_logits_f16(
    TriPiV4Moe *m, const float *h_all, int M_tok, uint16_t *out_logits_f16
) {
    if (!m || !m->active || M_tok <= 0 || !h_all || !out_logits_f16) return;
    const TriPiV4MoeSpec *s = &m->spec;
    const float *h_in = h_all;
    if (m->hdmd_block_size > 0 && (m->hdmd_global_mask & TRIPI_V4_HDMD_OUTPUT)) {
        v4_moe_int_hdmd_transform_batch(m, h_all, m->hdmd_buf, M_tok, s->H, 0, 0, 0);
        h_in = m->hdmd_buf;
    }
    v4_run_head_batch_logits_f16(m->rt, &m->abuf, s->output_w, s->output_type, s->vocab, s->H,
                                 h_in, M_tok, out_logits_f16);
}

void tripi_v4_moe_logits(TriPiV4Moe *m, const float *h_normed, float *out_logits) {
    if (!m || !m->active || !h_normed || !out_logits) return;
    const TriPiV4MoeSpec *s = &m->spec;
    float *h_rot = m->tmp_h2_buf;
    const float *h_in = v4_moe_int_hdmd_prep_head_row(m, h_normed, h_rot, s->H);
    v4_run_head_slice(m->rt, &m->abuf, s->output_w, s->output_type, s->vocab, s->H,
                      h_in, 0, s->vocab, NULL, out_logits);
    if (s->logit_scale > 0.0f && s->logit_scale != 1.0f) {
        v4_scale_f32_vec(out_logits, s->logit_scale, s->vocab);
    }
    if (s->final_logit_softcapping > 0.0f) {
        const float cap = s->final_logit_softcapping;
        const float inv_cap = 1.0f / cap;
        for (int i = 0; i < s->vocab; i++) out_logits[i] = cap * tanhf(out_logits[i] * inv_cap);
    }
}

/* ============================================================================
 * 8. Zero-Copy Zhouyi V3 NPU Co-Execution & 3-Way Cooperative Dense-27B Hooks
 * ============================================================================ */

typedef struct {
    const float *x1_va;
    const float *ffn_norm;
    float       *out_h_norm;
    int          n, H;
    float        eps;
} V4RmsNpuCtx;

static void v4_rms_npu_task(int tid, int nt, void *p) {
    V4RmsNpuCtx *c = (V4RmsNpuCtx *)p;
    const int H = c->H;
    int t0 = (c->n * tid) / nt;
    int t1 = (c->n * (tid + 1)) / nt;
    if (t0 >= t1) return;
    v4_moe_dc_civac_range(c->x1_va + (size_t)t0 * (size_t)H, (size_t)(t1 - t0) * (size_t)H * sizeof(float));
    v4_moe_dsb_sy();
    for (int t = t0; t < t1; t++) {
        v4_rmsnorm(c->x1_va + (size_t)t * (size_t)H, c->ffn_norm, H, c->eps,
                   c->out_h_norm + (size_t)t * (size_t)H);
    }
}

void tripi_v4_moe_import_npu_kv_f32(
    TriPiV4Moe *m, int layer, int pos0, int n, const float *k_va, const float *v_va
) {
    if (!m || !m->active || m->loopres_active || layer < 0 || layer >= m->spec.nl || !k_va || !v_va || n <= 0) return;
    v4_moe_int_kv_page_invalidate_layer(m, layer);
    const int NKV = m->spec.NKV, HD = m->spec.HD;
    const size_t kv_dim = (size_t)NKV * (size_t)HD;
    const size_t elems = (size_t)n * kv_dim;
    const float *ks = k_va + (size_t)pos0 * kv_dim;
    const float *vs = v_va + (size_t)pos0 * kv_dim;
    tripi_v4_npu_inval(m->rt, (void *)ks, elems * sizeof(float));
    tripi_v4_npu_inval(m->rt, (void *)vs, elems * sizeof(float));
    const int rcap   = v4_moe_layer_rcap(m, &m->layers[layer]);
    const int rsinks = v4_moe_layer_rsinks(m, &m->layers[layer]);
    for (int t = 0; t < n; t++) {
        const int pk = v4_kv_phys_pos(pos0 + t, rcap, rsinks);
        v4_kv_store_row(m->k_cache[layer], m->v_cache[layer], pk,
                        ks + (size_t)t * kv_dim, vs + (size_t)t * kv_dim, NKV, HD, m->kv_type);
    }
}

int tripi_v4_moe_hybrid_prep(
    TriPiV4Moe *m, int layer, int n, int split_e, int ER, int SMAX, int Sg, int Sd, int zero_row,
    const float *x1_va, const float *rlog_va,
    int32_t *npu_tok_va, int32_t *npu_sg_va, int32_t *npu_sd_va,
    int32_t *npu_ent_va, float *npu_wrow_va,
    int32_t *out_top_ids, float *out_top_wts, float *out_h_norm
) {
    if (!m || !m->active || m->loopres_active || layer < 0 || layer >= m->spec.nl ||
        !rlog_va || !out_top_ids || !out_top_wts || n <= 0) return -1;
    const TriPiV4MoeSpec *s = &m->spec;
    const TriPiV4MoeLayer *L = &m->layers[layer];
    const int H = s->H, NE = s->NE, TOPK = s->TOPK;
    if (NE <= 0 || NE > 512 || TOPK <= 0) return -1;

    tripi_v4_npu_inval(m->rt, (void *)rlog_va, (size_t)n * (size_t)NE * sizeof(float));

    float probs[512];
    int32_t counts[512] = {0};
    for (int t = 0; t < n; t++) {
        const float *lg = rlog_va + (size_t)t * (size_t)NE;
        float mx = -1e30f;
        for (int e = 0; e < NE; e++) if (lg[e] > mx) mx = lg[e];
        float sm = 0.0f;
        for (int e = 0; e < NE; e++) { probs[e] = expf(lg[e] - mx); sm += probs[e]; }
        float inv = 1.0f / sm;
        for (int e = 0; e < NE; e++) probs[e] *= inv;

        int32_t *ti = out_top_ids + (size_t)t * (size_t)TOPK;
        float   *tw = out_top_wts + (size_t)t * (size_t)TOPK;
        for (int k = 0; k < TOPK; k++) { ti[k] = -1; tw[k] = -1e30f; }
        for (int e = 0; e < NE; e++) {
            float v = probs[e];
            if (v > tw[TOPK - 1]) {
                int p = TOPK - 1;
                while (p > 0 && v > tw[p - 1]) { tw[p] = tw[p - 1]; ti[p] = ti[p - 1]; p--; }
                tw[p] = v; ti[p] = e;
            }
        }
        float ws = 0.0f;
        for (int k = 0; k < TOPK; k++) ws += tw[k];
        float winv = 1.0f / ws;
        for (int k = 0; k < TOPK; k++) {
            tw[k] *= winv;
            if (ti[k] < split_e) counts[ti[k]]++;
        }
    }

    if (split_e < 0 || split_e > NE || ER <= 0 || SMAX < 0) return -1;
    int req_slots = 0;
    for (int e = 0; e < split_e; e++) {
        if (counts[e] > 0) req_slots += (counts[e] + ER - 1) / ER;
    }
    int s_run = ((req_slots + 15) / 16) * 16;
    if (s_run < 16) s_run = 16;
    if (req_slots > SMAX || s_run > SMAX || zero_row < 0) {
        if (out_h_norm && x1_va) {
            V4RmsNpuCtx rc = { x1_va, L->ffn_norm, out_h_norm, n, H, s->eps };
            if (n >= 16 && tripi_runtime_get_active_threads(m->rt) > 1) tripi_v4_parallel(m->rt, v4_rms_npu_task, &rc);
            else v4_rms_npu_task(0, 1, &rc);
        }
        return -(req_slots > s_run ? req_slots : s_run);
    }

    int32_t off[513];
    off[0] = 0;
    for (int e = 0; e < split_e; e++) off[e + 1] = off[e] + counts[e];
    const int tot_npu = off[split_e];
    int32_t cur[512];
    memcpy(cur, off, (size_t)split_e * sizeof(int32_t));
    int32_t *etok = (int32_t *)malloc((size_t)(tot_npu > 0 ? tot_npu : 1) * sizeof(int32_t));
    int32_t *ek   = (int32_t *)malloc((size_t)(tot_npu > 0 ? tot_npu : 1) * sizeof(int32_t));
    float   *ewt  = (float   *)malloc((size_t)(tot_npu > 0 ? tot_npu : 1) * sizeof(float));
    if (!etok || !ek || !ewt) {
        free(etok); free(ek); free(ewt);
        m->stream_last_err = -12;
        return -1;
    }

    for (int t = 0; t < n; t++) {
        for (int k = 0; k < TOPK; k++) {
            int e = out_top_ids[t * TOPK + k];
            if (e < split_e) {
                int p = cur[e]++;
                etok[p] = t;
                ek[p]   = k;
                ewt[p]  = out_top_wts[t * TOPK + k];
            } else {
                npu_ent_va[t * TOPK + k] = zero_row;
            }
        }
    }

    int slot = 0;
    for (int e = 0; e < split_e; e++) {
        int a = off[e], b = off[e + 1];
        for (int i0 = a; i0 < b; i0 += ER) {
            int cnt = (b - i0 < ER) ? (b - i0) : ER;
            int32_t *st = npu_tok_va  + (size_t)slot * (size_t)ER;
            float   *sw = npu_wrow_va + (size_t)slot * (size_t)ER;
            for (int j = 0; j < cnt; j++) {
                int t = etok[i0 + j], k = ek[i0 + j];
                st[j] = t;
                sw[j] = ewt[i0 + j];
                npu_ent_va[t * TOPK + k] = slot * ER + j;
            }
            for (int j = cnt; j < ER; j++) { st[j] = -1; sw[j] = 0.0f; }
            npu_sg_va[slot] = e * Sg;
            npu_sd_va[slot] = e * Sd;
            slot++;
        }
    }
    for (int s2 = slot; s2 < SMAX; s2++) {
        int32_t *st = npu_tok_va  + (size_t)s2 * (size_t)ER;
        float   *sw = npu_wrow_va + (size_t)s2 * (size_t)ER;
        for (int j = 0; j < ER; j++) { st[j] = -1; sw[j] = 0.0f; }
        npu_sg_va[s2] = 0;
        npu_sd_va[s2] = 0;
    }

    tripi_v4_npu_clean(m->rt, npu_tok_va,  (size_t)SMAX * (size_t)ER * sizeof(int32_t));
    tripi_v4_npu_clean(m->rt, npu_wrow_va, (size_t)SMAX * (size_t)ER * sizeof(float));
    tripi_v4_npu_clean(m->rt, npu_sg_va,   (size_t)SMAX * sizeof(int32_t));
    tripi_v4_npu_clean(m->rt, npu_sd_va,   (size_t)SMAX * sizeof(int32_t));
    tripi_v4_npu_clean(m->rt, npu_ent_va,  (size_t)n * (size_t)TOPK * sizeof(int32_t));

    if (out_h_norm && x1_va && split_e < NE) {
        V4RmsNpuCtx rc = { x1_va, L->ffn_norm, out_h_norm, n, H, s->eps };
        if (n >= 16 && tripi_runtime_get_active_threads(m->rt) > 1) tripi_v4_parallel(m->rt, v4_rms_npu_task, &rc);
        else v4_rms_npu_task(0, 1, &rc);
    }

    free(etok); free(ek); free(ewt);
    return s_run;
}

void tripi_v4_moe_embed_batch(TriPiV4Moe *m, const int32_t *ids, int n) {
    if (!m || !m->active || !ids || n <= 0) return;
    const TriPiV4MoeSpec *s = &m->spec;
    const int H = s->H;
    const size_t emb_rb = tripi_ggml_row_bytes(s->tok_embd_type, H);
    const int inv_emb = (m->hdmd_block_size > 0 && (m->hdmd_global_mask & TRIPI_V4_HDMD_EMBD));
    m->last_chunk_n = n;
    for (int t = 0; t < n; t++) {
        if (ids[t] < 0 || ids[t] >= s->vocab) { m->stream_last_err = -22; return; }
        float *xt = m->x_buf + (size_t)t * (size_t)H;
        tripi_dequant_row(s->tok_embd + (size_t)ids[t] * emb_rb, s->tok_embd_type, H, xt);
        if (inv_emb) v4_moe_int_hdmd_inverse_row(m, xt, H);
        if (s->embd_rms_norm) v4_rmsnorm(xt, NULL, H, s->eps, xt);
    }
    v4_moe_int_zaya_apply_res_scale_in(m, n);
}

void tripi_v4_moe_embed_override(TriPiV4Moe *m, const float *embeds, int n) {
    if (!m || !m->active || !embeds || n <= 0) return;
    m->last_chunk_n = n;
    memcpy(m->x_buf, embeds, (size_t)n * (size_t)m->spec.H * sizeof(float));
    if (m->spec.embd_rms_norm) {
        for (int t = 0; t < n; t++) {
            float *xt = m->x_buf + (size_t)t * (size_t)m->spec.H;
            v4_rmsnorm(xt, NULL, m->spec.H, m->spec.eps, xt);
        }
    }
    v4_moe_int_zaya_apply_res_scale_in(m, n);
}

typedef struct {
    float       *dst;
    const float *src;
    int          n_elems;
    int          do_clean;
} V4DenseCopyCtx;

static void v4_dense_copy_task(int tid, int nt, void *p) {
    V4DenseCopyCtx *c = (V4DenseCopyCtx *)p;
    int i0 = (((c->n_elems / 16) * tid) / nt) * 16;
    int i1 = (tid == nt - 1) ? c->n_elems : ((((c->n_elems / 16) * (tid + 1)) / nt) * 16);
    if (i0 >= i1) return;
    memcpy(c->dst + i0, c->src + i0, (size_t)(i1 - i0) * sizeof(float));
    if (c->do_clean) v4_moe_dc_cvac_range(c->dst + i0, (size_t)(i1 - i0) * sizeof(float));
    v4_moe_dsb_sy();
}

void tripi_v4_moe_dense_attn_prep(
    TriPiV4Moe *m, int layer, int n, int pos0, float *npu_hin_va, float *gpu_hin_opt
) {
    if (!m || !m->active || n <= 0) return;
    const int H = m->spec.H;
    const int l_w = v4_moe_phys_layer(m, layer);
    v4_moe_run_layer_attn(m, layer, n, pos0);
    const uint32_t lmask = v4_moe_int_hdmd_layer_mask(m, l_w);
    const float *x_in = m->h_buf;
    if (lmask & (TRIPI_V4_HDMD_GATE | TRIPI_V4_HDMD_UP)) {
        v4_moe_int_hdmd_transform_batch(m, m->h_buf, m->hdmd_buf, n, H, 0, 0, 0);
        x_in = m->hdmd_buf;
    }
    const int tot = n * H;
    if (npu_hin_va) {
        V4DenseCopyCtx cc = { npu_hin_va, x_in, tot, m->env_npu_nc_maint };
        if (tot >= 8192 && tripi_runtime_get_active_threads(m->rt) > 1) tripi_v4_parallel(m->rt, v4_dense_copy_task, &cc);
        else v4_dense_copy_task(0, 1, &cc);
    }
    if (gpu_hin_opt) {
        memcpy(gpu_hin_opt, x_in, (size_t)tot * sizeof(float));
    }
}

static inline void v4_nc_burst_copy_f32(float * restrict dst, const float * restrict src, int n) {
#if defined(__aarch64__)
    int i = 0;
    for (; i + 16 <= n; i += 16) vst1q_f32_x4(dst + i, vld1q_f32_x4(src + i));
    for (; i + 4 <= n; i += 4)   vst1q_f32(dst + i, vld1q_f32(src + i));
    for (; i < n; i++) dst[i] = src[i];
#else
    if (n > 0) memcpy(dst, src, (size_t)n * sizeof(float));
#endif
}

static inline void v4_nc_burst_add_inplace_f32(float * restrict dst, const float * restrict src, int n) {
    int i = 0;
#if defined(__aarch64__)
    for (; i + 16 <= n; i += 16) {
        float32x4x4_t s4 = vld1q_f32_x4(src + i);
        float32x4x4_t d4 = vld1q_f32_x4(dst + i);
        d4.val[0] = vaddq_f32(d4.val[0], s4.val[0]);
        d4.val[1] = vaddq_f32(d4.val[1], s4.val[1]);
        d4.val[2] = vaddq_f32(d4.val[2], s4.val[2]);
        d4.val[3] = vaddq_f32(d4.val[3], s4.val[3]);
        vst1q_f32_x4(dst + i, d4);
    }
    for (; i + 4 <= n; i += 4) {
        vst1q_f32(dst + i, vaddq_f32(vld1q_f32(dst + i), vld1q_f32(src + i)));
    }
#endif
    for (; i < n; i++) dst[i] += src[i];
}

static inline void v4_nc_burst_add2_inplace_f32(
    float * restrict dst, const float * restrict a, const float * restrict b, int n
) {
    int i = 0;
#if defined(__aarch64__)
    for (; i + 16 <= n; i += 16) {
        float32x4x4_t a4 = vld1q_f32_x4(a + i);
        float32x4x4_t b4 = vld1q_f32_x4(b + i);
        float32x4x4_t d4 = vld1q_f32_x4(dst + i);
        d4.val[0] = vaddq_f32(d4.val[0], vaddq_f32(a4.val[0], b4.val[0]));
        d4.val[1] = vaddq_f32(d4.val[1], vaddq_f32(a4.val[1], b4.val[1]));
        d4.val[2] = vaddq_f32(d4.val[2], vaddq_f32(a4.val[2], b4.val[2]));
        d4.val[3] = vaddq_f32(d4.val[3], vaddq_f32(a4.val[3], b4.val[3]));
        vst1q_f32_x4(dst + i, d4);
    }
    for (; i + 4 <= n; i += 4) {
        float32x4_t s = vaddq_f32(vld1q_f32(a + i), vld1q_f32(b + i));
        vst1q_f32(dst + i, vaddq_f32(vld1q_f32(dst + i), s));
    }
#endif
    for (; i < n; i++) dst[i] += a[i] + b[i];
}

static inline void v4_nc_burst_add2_store_f32(
    float * restrict dst, const float * restrict a, const float * restrict b, int n
) {
    int i = 0;
#if defined(__aarch64__)
    for (; i + 16 <= n; i += 16) {
        float32x4x4_t a4 = vld1q_f32_x4(a + i);
        float32x4x4_t b4 = vld1q_f32_x4(b + i);
        float32x4x4_t r4;
        r4.val[0] = vaddq_f32(a4.val[0], b4.val[0]);
        r4.val[1] = vaddq_f32(a4.val[1], b4.val[1]);
        r4.val[2] = vaddq_f32(a4.val[2], b4.val[2]);
        r4.val[3] = vaddq_f32(a4.val[3], b4.val[3]);
        vst1q_f32_x4(dst + i, r4);
    }
    for (; i + 4 <= n; i += 4) {
        vst1q_f32(dst + i, vaddq_f32(vld1q_f32(a + i), vld1q_f32(b + i)));
    }
#endif
    for (; i < n; i++) dst[i] = a[i] + b[i];
}

static inline void v4_nc_burst_add3_inplace_f32(
    float * restrict dst, const float * restrict co, const float * restrict nd, const float * restrict gd, int n
) {
    int i = 0;
#if defined(__aarch64__)
    for (; i + 16 <= n; i += 16) {
        float32x4x4_t n4 = vld1q_f32_x4(nd + i);
        float32x4x4_t g4 = vld1q_f32_x4(gd + i);
        float32x4x4_t o4 = vld1q_f32_x4(co + i);
        float32x4x4_t x4 = vld1q_f32_x4(dst + i);
        x4.val[0] = vaddq_f32(vaddq_f32(x4.val[0], o4.val[0]), vaddq_f32(n4.val[0], g4.val[0]));
        x4.val[1] = vaddq_f32(vaddq_f32(x4.val[1], o4.val[1]), vaddq_f32(n4.val[1], g4.val[1]));
        x4.val[2] = vaddq_f32(vaddq_f32(x4.val[2], o4.val[2]), vaddq_f32(n4.val[2], g4.val[2]));
        x4.val[3] = vaddq_f32(vaddq_f32(x4.val[3], o4.val[3]), vaddq_f32(n4.val[3], g4.val[3]));
        vst1q_f32_x4(dst + i, x4);
    }
    for (; i + 4 <= n; i += 4) {
        float32x4_t ng = vaddq_f32(vld1q_f32(nd + i), vld1q_f32(gd + i));
        float32x4_t xo = vaddq_f32(vld1q_f32(dst + i), vld1q_f32(co + i));
        vst1q_f32(dst + i, vaddq_f32(xo, ng));
    }
#endif
    for (; i < n; i++) dst[i] += co[i] + nd[i] + gd[i];
}

typedef struct {
    float       *dst;
    const float *src;
    int          n_rows, cols, dst_stride;
    int          do_inval;
} V4BurstReadCtx;

static void v4_burst_read_task(int tid, int nt, void *p) {
    V4BurstReadCtx *c = (V4BurstReadCtx *)p;
    const int tot = c->n_rows * c->cols;
    if (c->dst_stride == c->cols) {
        int i0 = (((tot / 16) * tid) / nt) * 16;
        int i1 = (tid == nt - 1) ? tot : ((((tot / 16) * (tid + 1)) / nt) * 16);
        if (i0 >= i1) return;
        if (c->do_inval) v4_moe_dc_civac_range(c->src + i0, (size_t)(i1 - i0) * sizeof(float));
        v4_moe_dsb_sy();
        v4_nc_burst_copy_f32(c->dst + i0, c->src + i0, i1 - i0);
    } else {
        int c0 = (((c->cols / 16) * tid) / nt) * 16;
        int c1 = (tid == nt - 1) ? c->cols : ((((c->cols / 16) * (tid + 1)) / nt) * 16);
        if (c0 >= c1) return;
        v4_moe_dsb_sy();
        for (int t = 0; t < c->n_rows; t++) {
            const float *sr = c->src + (size_t)t * (size_t)c->cols;
            float *dr = c->dst + (size_t)t * (size_t)c->dst_stride;
            if (c->do_inval) {
                v4_moe_dc_civac_range(sr + c0, (size_t)(c1 - c0) * sizeof(float));
                v4_moe_dsb_sy();
            }
            v4_nc_burst_copy_f32(dr + c0, sr + c0, c1 - c0);
        }
    }
}

typedef struct {
    float       *x_buf;
    const float *o_buf;
    const float *npu_wo;
    int          wo_npu;
    int          has_res;
    const float *norm_w;
    float       *h_buf;
    float       *hdmd_buf;
    const float *signs;
    int          hdmd_bs;
    int          do_hdmd;
    int          npu_uses_hdmd;
    float       *npu_hin;
    int          n;
    int          H;
    float        eps;
    int          do_maint;
} V4DenseNormHdmdCopyCtx;

static void v4_dense_norm_hdmd_copy_task(int tid, int nt, void *p) {
    const V4DenseNormHdmdCopyCtx *c = (const V4DenseNormHdmdCopyCtx *)p;
    const int H = c->H;
    for (int t = tid; t < c->n; t += nt) {
        float *xt = c->x_buf + (size_t)t * (size_t)H;
        if (c->has_res) {
            const float *ot = c->o_buf + (size_t)t * (size_t)H;
            int i = 0;
            if (c->wo_npu > 0 && c->npu_wo) {
                const float *nw = c->npu_wo + (size_t)t * (size_t)c->wo_npu;
                if (c->do_maint) {
                    v4_moe_dc_civac_range(nw, (size_t)c->wo_npu * sizeof(float));
                    v4_moe_dsb_sy();
                }
                v4_nc_burst_add_inplace_f32(xt, nw, c->wo_npu);
                i = c->wo_npu;
            }
            if (i < H) v4_nc_burst_add_inplace_f32(xt + i, ot + i, H - i);
        }
        float *ht = c->h_buf + (size_t)t * (size_t)H;
        v4_rmsnorm(xt, c->norm_w, H, c->eps, ht);
        const float *x_npu = ht;
        if (c->do_hdmd) {
            float *dt = c->hdmd_buf + (size_t)t * (size_t)H;
            if (c->signs) {
                for (int i = 0; i < H; i++) dt[i] = ht[i] * c->signs[i];
            } else {
                memcpy(dt, ht, (size_t)H * sizeof(float));
            }
            tripi_fwht_f32_inplace(dt, H, c->hdmd_bs);
            if (c->npu_uses_hdmd) x_npu = dt;
        }
        if (c->npu_hin) {
            float *nh = c->npu_hin + (size_t)t * (size_t)H;
            memcpy(nh, x_npu, (size_t)H * sizeof(float));
            if (c->do_maint) v4_moe_dc_cvac_range(nh, (size_t)H * sizeof(float));
        }
    }
    if (c->npu_hin) v4_moe_dsb_sy();
}

void tripi_v4_moe_dense_attn_start(TriPiV4Moe *m, int layer, int n, int pos0, float *npu_hin_va) {
    if (!m || !m->active || n <= 0) return;
    const TriPiV4MoeSpec *s = &m->spec;
    const int l_w = v4_moe_phys_layer(m, layer);
    const TriPiV4MoeLayer *L = &m->layers[l_w];
    const int H = s->H;
    const uint32_t lmask = v4_moe_int_hdmd_layer_mask(m, l_w);
    if (!m->loopres_active && m->n_aux > 0 && m->aux_buf) {
        for (int ai = 0; ai < m->n_aux; ai++) {
            if (m->aux_layers[ai] == layer) {
                for (int t = 0; t < n; t++) {
                    memcpy(m->aux_buf + ((size_t)t * (size_t)m->n_aux + (size_t)ai) * (size_t)H,
                           m->x_buf + (size_t)t * (size_t)H, (size_t)H * sizeof(float));
                }
            }
        }
    }
    int do_hdmd = 0, npu_hdmd = 0;
    if (L->is_conv == 2) {
        const int NK = s->gdn_nk, NV = s->gdn_nv, DK = s->gdn_dk, DV = s->gdn_dv;
        const int gdn_c = 2 * NK * DK + NV * DV;
        if (pos0 == 0) {
            memset(m->conv_state[layer], 0, (size_t)(s->gdn_dconv - 1) * (size_t)gdn_c * sizeof(float));
            memset(m->gdn_state[layer],  0, (size_t)NV * (size_t)DK * (size_t)DV * sizeof(float));
        }
        do_hdmd  = (lmask & (TRIPI_V4_HDMD_WQ | TRIPI_V4_HDMD_WK)) ? 1 : 0;
        npu_hdmd = (lmask & TRIPI_V4_HDMD_WK) ? 1 : 0;
    } else {
        do_hdmd  = (lmask & (TRIPI_V4_HDMD_WQ | TRIPI_V4_HDMD_WK | TRIPI_V4_HDMD_WV)) ? 1 : 0;
        npu_hdmd = (lmask & TRIPI_V4_HDMD_WQ) ? 1 : 0;
    }
    V4DenseNormHdmdCopyCtx nc = {
        m->x_buf, NULL, NULL, 0, 0, L->attn_norm, m->h_buf, m->hdmd_buf,
        do_hdmd ? v4_moe_int_hdmd_find_signs(m, H) : NULL, m->hdmd_block_size, do_hdmd, npu_hdmd,
        npu_hin_va, n, H, s->eps, m->env_npu_nc_maint
    };
    if (n >= 4 && tripi_runtime_get_active_threads(m->rt) > 1) tripi_v4_parallel(m->rt, v4_dense_norm_hdmd_copy_task, &nc);
    else v4_dense_norm_hdmd_copy_task(0, 1, &nc);
}

typedef struct {
    float       *dst_a;
    int          dst_a_stride;
    int          cols_a;
    float       *dst_b;
    int          dst_b_stride;
    int          cols_b;
    const float *src;
    int          src_stride;
    int          n_rows;
    int          do_inval;
} V4BurstSplitCtx;

static void v4_burst_split_task(int tid, int nt, void *p) {
    const V4BurstSplitCtx *c = (const V4BurstSplitCtx *)p;
    const int tot_cols = c->cols_a + c->cols_b;
    for (int t = tid; t < c->n_rows; t += nt) {
        const float *sr = c->src + (size_t)t * (size_t)c->src_stride;
        if (c->do_inval) {
            v4_moe_dc_civac_range(sr, (size_t)tot_cols * sizeof(float));
            v4_moe_dsb_sy();
        }
        v4_nc_burst_copy_f32(c->dst_a + (size_t)t * (size_t)c->dst_a_stride, sr, c->cols_a);
        if (c->dst_b && c->cols_b > 0) {
            v4_nc_burst_copy_f32(c->dst_b + (size_t)t * (size_t)c->dst_b_stride, sr + c->cols_a, c->cols_b);
        }
    }
}

void tripi_v4_moe_dense_attn_cpu(TriPiV4Moe *m, int layer, int n, int pos0, int attn_npu) {
    if (!m || !m->active || n <= 0) return;
    const TriPiV4MoeSpec *s = &m->spec;
    const int l_w = v4_moe_phys_layer(m, layer);
    const TriPiV4MoeLayer *L = &m->layers[l_w];
    const int H = s->H, NH = s->NH, NKV = s->NKV, HD = s->HD;
    const int q_dim = NH * HD, kv_dim = NKV * HD;
    const uint32_t lmask = v4_moe_int_hdmd_layer_mask(m, l_w);

    if (L->is_conv == 2) {
        const int NK = s->gdn_nk, NV = s->gdn_nv, DK = s->gdn_dk, DV = s->gdn_dv;
        const int gdn_c = 2 * NK * DK + NV * DV;
        const int gdn_z = NV * DV;
        const int extra_qkv = (attn_npu > gdn_z) ? (attn_npu - gdn_z) : 0;
        const int cpu_qkv = gdn_c - extra_qkv;
        const uint8_t *wqkv = (n > 1 && L->wq_pf) ? L->wq_pf : L->wq;
        const int      tqkv = (n > 1 && L->wq_pf) ? L->tq_pf : L->tq;
        const float *h_qkv = (lmask & TRIPI_V4_HDMD_WQ) ? m->hdmd_buf : m->h_buf;
        v4_linear_batch(m->rt, &m->abuf, wqkv, tqkv, cpu_qkv, H, n, h_qkv, m->gdn_qkv, gdn_c);
        if (L->t_alpha == TRIPI_GGML_F32 && L->t_beta == TRIPI_GGML_F32 && n > 1) {
            v4_f32_dual_proj_batch(
                m->rt, (const float *)L->ssm_alpha_w, (const float *)L->ssm_beta_w,
                NV, NV, H, n, m->h_buf, m->gdn_alpha, NV, m->gdn_beta, NV
            );
        } else {
            v4_linear_batch(m->rt, &m->abuf, L->ssm_alpha_w, L->t_alpha, NV, H, n, m->h_buf, m->gdn_alpha, NV);
            v4_linear_batch(m->rt, &m->abuf, L->ssm_beta_w,  L->t_beta,  NV, H, n, m->h_buf, m->gdn_beta,  NV);
        }
        if (extra_qkv > 0) return;
        if (m->spec_capture && n <= m->spec_cap && m->spec_conv_in && m->spec_conv_in[layer]) {
            memcpy(m->spec_conv_in[layer], m->gdn_qkv, (size_t)n * (size_t)gdn_c * sizeof(float));
        }
        v4_moe_int_gdn_run_conv_silu(m, L, layer, n, gdn_c);
        const int do_gdn_ov = m->env_gdn_overlap;
        const int share_kq = (do_gdn_ov && NK <= H);
        v4_moe_int_gdn_l2norm_qk_parallel(m->rt, m->gdn_qkv, n, NK, DK, gdn_c, s->eps, share_kq ? m->o_buf : NULL);
        if (m->spec_capture && n <= m->spec_cap && m->spec_gdn_qkv && m->spec_gdn_qkv[layer]) {
            memcpy(m->spec_gdn_qkv[layer],   m->gdn_qkv,   (size_t)n * (size_t)gdn_c * sizeof(float));
            memcpy(m->spec_gdn_alpha[layer], m->gdn_alpha, (size_t)n * (size_t)NV    * sizeof(float));
            memcpy(m->spec_gdn_beta[layer],  m->gdn_beta,  (size_t)n * (size_t)NV    * sizeof(float));
        }
        if (do_gdn_ov) {
            v4_moe_int_gdn_run_recurrence_impl(m, L, layer, n, NK, NV, DK, DV, gdn_c, 1, share_kq ? m->o_buf : NULL);
        }
    } else {
        const int tot_q = (s->attn_q_gated == 1) ? (2 * q_dim) : q_dim;
        const int rem_q = tot_q - attn_npu;
        const uint8_t *wq = (n > 1 && L->wq_pf && (attn_npu & 3) == 0) ? L->wq_pf : L->wq;
        const int      tq = (n > 1 && L->wq_pf && (attn_npu & 3) == 0) ? L->tq_pf : L->tq;
        const uint8_t *wk = (n > 1 && L->wk_pf) ? L->wk_pf : L->wk;
        const int      tk = (n > 1 && L->wk_pf) ? L->tk_pf : L->tk;
        const uint8_t *wv = (n > 1 && L->wv_pf) ? L->wv_pf : L->wv;
        const int      tv = (n > 1 && L->wv_pf) ? L->tv_pf : L->tv;
        int attn_fused_done = 0;
        if (s->attn_q_gated == 2 && L->wattn_gate) {
            const uint8_t *wg_a = (n > 1 && L->wattn_gate_pf) ? L->wattn_gate_pf : L->wattn_gate;
            const int      tg_a = (n > 1 && L->wattn_gate_pf) ? L->tattn_gate_pf : L->tattn_gate;
            if (rem_q == 0 && tg_a == tk && tk == tv && !(lmask & (TRIPI_V4_HDMD_WK | TRIPI_V4_HDMD_WV))) {
                const uint8_t *ws[3] = { wg_a, wk, wv };
                float         *ys[3] = { m->gdn_z, m->k_buf, m->v_buf };
                const int      ns[3] = { q_dim, kv_dim, kv_dim };
                const int      ss[3] = { q_dim, kv_dim, kv_dim };
                v4_linear_multi_batch(m->rt, &m->abuf, 3, ws, ys, ns, ss, tg_a, H, n, m->h_buf);
                attn_fused_done = 1;
            } else if (rem_q > 0 && tq == tg_a && tg_a == tk && tk == tv &&
                       !(lmask & (TRIPI_V4_HDMD_WQ | TRIPI_V4_HDMD_WK | TRIPI_V4_HDMD_WV))) {
                float *dst_q = m->q_buf + attn_npu;
                const size_t q_off_b = v4_fmt_is_packed4(tq)
                    ? ((size_t)(attn_npu / 4) * v4_packed4_quad_bytes(tq, H))
                    : ((size_t)attn_npu * tripi_ggml_row_bytes(tq, H));
                const uint8_t *ws[4] = { wq + q_off_b, wg_a, wk, wv };
                float         *ys[4] = { dst_q, m->gdn_z, m->k_buf, m->v_buf };
                const int      ns[4] = { rem_q, q_dim, kv_dim, kv_dim };
                const int      ss[4] = { tot_q, q_dim, kv_dim, kv_dim };
                v4_linear_multi_batch(m->rt, &m->abuf, 4, ws, ys, ns, ss, tg_a, H, n, m->h_buf);
                attn_fused_done = 1;
            }
        }
        if (!attn_fused_done) {
            if (rem_q > 0) {
                float *dst_q = (s->attn_q_gated == 1) ? (m->qg_buf + attn_npu) : (m->q_buf + attn_npu);
                const size_t q_off_b = v4_fmt_is_packed4(tq)
                    ? ((size_t)(attn_npu / 4) * v4_packed4_quad_bytes(tq, H))
                    : ((size_t)attn_npu * tripi_ggml_row_bytes(tq, H));
                v4_linear_batch(m->rt, &m->abuf, wq + q_off_b, tq, rem_q, H, n,
                                (lmask & TRIPI_V4_HDMD_WQ) ? m->hdmd_buf : m->h_buf, dst_q, tot_q);
            }
            if (s->attn_q_gated == 2 && L->wattn_gate) {
                const uint8_t *wg_a = (n > 1 && L->wattn_gate_pf) ? L->wattn_gate_pf : L->wattn_gate;
                const int      tg_a = (n > 1 && L->wattn_gate_pf) ? L->tattn_gate_pf : L->tattn_gate;
                v4_linear_batch(m->rt, &m->abuf, wg_a, tg_a, q_dim, H, n, m->h_buf, m->gdn_z, q_dim);
            }
            const int hk = (lmask & TRIPI_V4_HDMD_WK) != 0;
            const int hv = (lmask & TRIPI_V4_HDMD_WV) != 0;
            if (tk == tv && hk == hv) {
                const uint8_t *ws[2] = { wk, wv };
                float         *ys[2] = { m->k_buf, m->v_buf };
                const int      ns[2] = { kv_dim, kv_dim };
                const int      ss[2] = { kv_dim, kv_dim };
                v4_linear_multi_batch(m->rt, &m->abuf, 2, ws, ys, ns, ss, tk, H, n, hk ? m->hdmd_buf : m->h_buf);
            } else {
                v4_linear_batch(m->rt, &m->abuf, wk, tk, kv_dim, H, n, hk ? m->hdmd_buf : m->h_buf, m->k_buf, kv_dim);
                v4_linear_batch(m->rt, &m->abuf, wv, tv, kv_dim, H, n, hv ? m->hdmd_buf : m->h_buf, m->v_buf, kv_dim);
            }
        }
        const float *rc = (L->is_swa && m->rope_cos_swa) ? m->rope_cos_swa : m->rope_cos;
        const float *rs = (L->is_swa && m->rope_sin_swa) ? m->rope_sin_swa : m->rope_sin;
        const int rcap   = L->is_swa ? 0 : m->kv_ring_cap;
        const int rsinks = L->is_swa ? 0 : m->kv_ring_sinks;
        for (int t = 0; t < n; t++) {
            float *kt = m->k_buf + (size_t)t * (size_t)kv_dim;
            float *vt = m->v_buf + (size_t)t * (size_t)kv_dim;
            if (L->k_norm) for (int h = 0; h < NKV; h++) v4_rmsnorm(kt + (size_t)h * (size_t)HD, L->k_norm, HD, s->eps, kt + (size_t)h * (size_t)HD);
            if (L->use_rope) v4_moe_apply_rope_token(m, kt, NKV, HD, s->rope_dim, v4_moe_ss_rope_pos(m, pos0, t), s->rope_type, rc, rs);
            const int pk = v4_kv_phys_pos(pos0 + t, rcap, rsinks);
            v4_kv_store_row(m->k_cache[layer], m->v_cache[layer], pk, kt, vt, NKV, HD, m->kv_type);
        }
        if (__builtin_expect(m->kv_page.mode != TRIPI_V4_KV_PAGE_MODE_OFF, 0)) {
            v4_moe_int_kv_page_note_kv_write(m, layer, pos0, n);
        }
    }
}

static void v4_dense_attn_post_npu(
    TriPiV4Moe *m, int layer, int n, int pos0, int attn_npu,
    const float *npu_aout_va, int run_full_wo, float *npu_hin_va
) {
    if (!m || !m->active || n <= 0) return;
    const TriPiV4MoeSpec *s = &m->spec;
    const int l_w = v4_moe_phys_layer(m, layer);
    const TriPiV4MoeLayer *L = &m->layers[l_w];
    const int H = s->H, NH = s->NH, NKV = s->NKV, HD = s->HD;
    const int q_dim = NH * HD;
    const uint32_t lmask = v4_moe_int_hdmd_layer_mask(m, l_w);
    const int do_inval = m->env_npu_nc_maint;
    const float *o_in = NULL;
    int wo_k = 0;

    if (L->is_conv == 2) {
        const int NK = s->gdn_nk, NV = s->gdn_nv, DK = s->gdn_dk, DV = s->gdn_dv;
        const int gdn_c = 2 * NK * DK + NV * DV;
        const int gdn_z = NV * DV;
        const int extra_qkv = (attn_npu > gdn_z) ? (attn_npu - gdn_z) : 0;
        if (extra_qkv > 0) {
            const int cpu_qkv = gdn_c - extra_qkv;
            V4BurstSplitCtx sc = {
                m->gdn_z, gdn_z, gdn_z, m->gdn_qkv + cpu_qkv, gdn_c, extra_qkv,
                npu_aout_va, attn_npu, n, do_inval
            };
            if (n > 1 && tripi_runtime_get_active_threads(m->rt) > 1) tripi_v4_parallel(m->rt, v4_burst_split_task, &sc);
            else v4_burst_split_task(0, 1, &sc);
            if (m->spec_capture && n <= m->spec_cap && m->spec_conv_in && m->spec_conv_in[layer]) {
                memcpy(m->spec_conv_in[layer], m->gdn_qkv, (size_t)n * (size_t)gdn_c * sizeof(float));
            }
            v4_moe_int_gdn_run_conv_silu(m, L, layer, n, gdn_c);
            const int share_kq = (NK <= H);
            v4_moe_int_gdn_l2norm_qk_parallel(m->rt, m->gdn_qkv, n, NK, DK, gdn_c, s->eps, share_kq ? m->o_buf : NULL);
            if (m->spec_capture && n <= m->spec_cap && m->spec_gdn_qkv && m->spec_gdn_qkv[layer]) {
                memcpy(m->spec_gdn_qkv[layer],   m->gdn_qkv,   (size_t)n * (size_t)gdn_c * sizeof(float));
                memcpy(m->spec_gdn_alpha[layer], m->gdn_alpha, (size_t)n * (size_t)NV    * sizeof(float));
                memcpy(m->spec_gdn_beta[layer],  m->gdn_beta,  (size_t)n * (size_t)NV    * sizeof(float));
            }
            v4_moe_int_gdn_run_recurrence_impl(m, L, layer, n, NK, NV, DK, DV, gdn_c, 0, share_kq ? m->o_buf : NULL);
        } else {
            V4BurstReadCtx bc = { m->gdn_z, npu_aout_va, n, gdn_z, gdn_z, do_inval };
            if (n * gdn_z >= 4096 && tripi_runtime_get_active_threads(m->rt) > 1) tripi_v4_parallel(m->rt, v4_burst_read_task, &bc);
            else v4_burst_read_task(0, 1, &bc);
            if (m->env_gdn_overlap) {
                v4_moe_int_gdn_gate_parallel(m, m->gdn_out, m->gdn_z, n * gdn_z);
            } else {
                v4_moe_int_gdn_run_recurrence(m, L, layer, n, NK, NV, DK, DV, gdn_c);
            }
        }
        o_in = m->gdn_out;
        if (lmask & TRIPI_V4_HDMD_WO) {
            const int rep = (m->hdmd_gdn_v_grouped && NK > 0 && NV > NK) ? (NV / NK) : 1;
            v4_moe_int_hdmd_transform_batch(m, m->gdn_out, m->hdmd_buf, n, gdn_z, DV, NK, rep);
            o_in = m->hdmd_buf;
        }
        wo_k = gdn_z;
    } else {
        const int tot_q = (s->attn_q_gated == 1) ? (2 * q_dim) : q_dim;
        float *dst_q = (s->attn_q_gated == 1) ? m->qg_buf : m->q_buf;
        if (attn_npu > 0 && npu_aout_va) {
            V4BurstReadCtx bc = { dst_q, npu_aout_va, n, attn_npu, tot_q, do_inval };
            if (n * attn_npu >= 4096 && tripi_runtime_get_active_threads(m->rt) > 1) tripi_v4_parallel(m->rt, v4_burst_read_task, &bc);
            else v4_burst_read_task(0, 1, &bc);
        }
        if (s->attn_q_gated == 1) {
            for (int t = 0; t < n; t++) {
                const float *qg = m->qg_buf + (size_t)t * (size_t)(2 * q_dim);
                float *qt = m->q_buf + (size_t)t * (size_t)q_dim;
                float *gt = m->gdn_z + (size_t)t * (size_t)q_dim;
                for (int h = 0; h < NH; h++) {
                    memcpy(qt + (size_t)h * (size_t)HD, qg + (size_t)h * (size_t)(2 * HD),      (size_t)HD * sizeof(float));
                    memcpy(gt + (size_t)h * (size_t)HD, qg + (size_t)h * (size_t)(2 * HD) + HD, (size_t)HD * sizeof(float));
                }
            }
        }
        const float *rc = (L->is_swa && m->rope_cos_swa) ? m->rope_cos_swa : m->rope_cos;
        const float *rs = (L->is_swa && m->rope_sin_swa) ? m->rope_sin_swa : m->rope_sin;
        for (int t = 0; t < n; t++) {
            float *qt = m->q_buf + (size_t)t * (size_t)q_dim;
            if (L->q_norm) for (int h = 0; h < NH; h++) v4_rmsnorm(qt + (size_t)h * (size_t)HD, L->q_norm, HD, s->eps, qt + (size_t)h * (size_t)HD);
            if (L->use_rope) v4_moe_apply_rope_token(m, qt, NH, HD, s->rope_dim, v4_moe_ss_rope_pos(m, pos0, t), s->rope_type, rc, rs);
        }
        const int eff_win   = L->is_swa ? s->swa_window : m->kv_window;
        const int eff_sinks = L->is_swa ? 0 : m->kv_sinks;
        const int rcap      = L->is_swa ? 0 : m->kv_ring_cap;
        const int rsinks    = L->is_swa ? 0 : m->kv_ring_sinks;
        const int ss_mode   = (m->ss_attn_mode != 0 && n == m->ss_n_rows) ? m->ss_attn_mode : 0;
        TriPiV4AttnParams ap = {
            .q_all         = m->q_buf,
            .k_cache       = m->k_cache[layer],
            .v_cache       = m->v_cache[layer],
            .out_all       = m->attn_buf,
            .NH            = NH,
            .NKV           = NKV,
            .HD            = HD,
            .M             = n,
            .pos0          = pos0,
            .swa_window    = eff_win,
            .scale         = 1.0f / sqrtf((float)HD),
            .kv_sinks      = eff_sinks,
            .q_stride      = 0,
            .attn_mode     = ss_mode,
            .block_mask    = (ss_mode == 2) ? m->ss_block_mask : NULL,
            .bm_stride     = (ss_mode == 2) ? n : 0,
            .kv_type       = m->kv_type,
            .v_kv_type     = -1,
            .kv_ring_cap   = rcap,
            .kv_ring_sinks = rsinks,
            .kv_min_pos    = v4_moe_layer_kv_min_pos(m, L)
        };
        tripi_v4_attn_exec(m->rt, &m->fd, &ap);
        if (s->attn_q_gated) {
            const int tot = n * q_dim;
            int i = 0;
#if defined(__aarch64__)
            for (; i + 4 <= tot; i += 4) {
                float32x4_t sig = tripi_sigmoid_f32x4(vld1q_f32(m->gdn_z + i));
                vst1q_f32(m->attn_buf + i, vmulq_f32(vld1q_f32(m->attn_buf + i), sig));
            }
#endif
            for (; i < tot; i++) m->attn_buf[i] *= tripi_sigmoid_f32(m->gdn_z[i]);
        }
        o_in = m->attn_buf;
        if (lmask & TRIPI_V4_HDMD_WO) {
            v4_moe_int_hdmd_transform_batch(m, m->attn_buf, m->hdmd_buf, n, q_dim, 0, 0, 0);
            o_in = m->hdmd_buf;
        }
        wo_k = q_dim;
    }

    if (!run_full_wo) {
        if (npu_hin_va) {
            V4DenseCopyCtx cc = { npu_hin_va, o_in, n * wo_k, do_inval };
            if (n * wo_k >= 8192 && tripi_runtime_get_active_threads(m->rt) > 1) tripi_v4_parallel(m->rt, v4_dense_copy_task, &cc);
            else v4_dense_copy_task(0, 1, &cc);
        }
        return;
    }

    const uint8_t *wo = (n > 1 && L->wo_pf) ? L->wo_pf : L->wo;
    const int      to = (n > 1 && L->wo_pf) ? L->to_pf : L->to;
    v4_linear_batch(m->rt, &m->abuf, wo, to, H, wo_k, n, o_in, m->o_buf, H);
    v4_moe_int_apply_solospec_lora(m, l_w, o_in, wo_k, n, m->o_buf, H);
    if (L->post_attn_norm) {
        const float pn_eps = (s->post_norm_eps > 0.0f) ? s->post_norm_eps : s->eps;
        for (int t = 0; t < n; t++) {
            v4_rmsnorm(m->o_buf + (size_t)t * (size_t)H, L->post_attn_norm, H, pn_eps,
                       m->o_buf + (size_t)t * (size_t)H);
        }
    }
    const int do_hdmd = (lmask & (TRIPI_V4_HDMD_GATE | TRIPI_V4_HDMD_UP)) ? 1 : 0;
    V4DenseNormHdmdCopyCtx nc = {
        m->x_buf, m->o_buf, NULL, 0, 1, L->ffn_norm, m->h_buf, m->hdmd_buf,
        do_hdmd ? v4_moe_int_hdmd_find_signs(m, H) : NULL, m->hdmd_block_size, do_hdmd, do_hdmd,
        npu_hin_va, n, H, s->eps, do_inval
    };
    if (n >= 4 && tripi_runtime_get_active_threads(m->rt) > 1) tripi_v4_parallel(m->rt, v4_dense_norm_hdmd_copy_task, &nc);
    else v4_dense_norm_hdmd_copy_task(0, 1, &nc);
}

void tripi_v4_moe_dense_attn_finish_prep(
    TriPiV4Moe *m, int layer, int n, int pos0, int attn_npu, const float *npu_aout_va, float *npu_hin_va
) {
    v4_dense_attn_post_npu(m, layer, n, pos0, attn_npu, npu_aout_va, 1, npu_hin_va);
}

void tripi_v4_moe_dense_attn_finish_pre_wo(
    TriPiV4Moe *m, int layer, int n, int pos0, int attn_npu, const float *npu_aout_va, float *npu_hin_va
) {
    v4_dense_attn_post_npu(m, layer, n, pos0, attn_npu, npu_aout_va, 0, npu_hin_va);
}

void tripi_v4_moe_dense_attn_wo_cpu(TriPiV4Moe *m, int layer, int n, int wo_npu) {
    if (!m || !m->active || n <= 0) return;
    const TriPiV4MoeSpec *s = &m->spec;
    const int l_w = v4_moe_phys_layer(m, layer);
    const TriPiV4MoeLayer *L = &m->layers[l_w];
    const int H = s->H;
    const int wo_k = (L->is_conv == 2) ? (s->gdn_nv * s->gdn_dv) : (s->NH * s->HD);
    const uint32_t lmask = v4_moe_int_hdmd_layer_mask(m, l_w);
    const float *o_in = (lmask & TRIPI_V4_HDMD_WO) ? m->hdmd_buf : ((L->is_conv == 2) ? m->gdn_out : m->attn_buf);
    const int rem = H - wo_npu;
    if (rem > 0) {
        const uint8_t *wo = (n > 1 && L->wo_pf && (wo_npu & 3) == 0) ? L->wo_pf : L->wo;
        const int      to = (n > 1 && L->wo_pf && (wo_npu & 3) == 0) ? L->to_pf : L->to;
        const size_t wo_off_b = v4_fmt_is_packed4(to)
            ? ((size_t)(wo_npu / 4) * v4_packed4_quad_bytes(to, wo_k))
            : ((size_t)wo_npu * tripi_ggml_row_bytes(to, wo_k));
        v4_linear_batch(m->rt, &m->abuf, wo + wo_off_b, to, rem, wo_k, n, o_in, m->o_buf + wo_npu, H);
    }
    v4_moe_int_apply_solospec_lora(m, l_w, o_in, wo_k, n, m->x_buf, H);
}

void tripi_v4_moe_dense_attn_wo_merge_prep(
    TriPiV4Moe *m, int layer, int n, int wo_npu, const float *npu_wo_va, float *npu_hin_va
) {
    if (!m || !m->active || n <= 0) return;
    const TriPiV4MoeSpec *s = &m->spec;
    const int l_w = v4_moe_phys_layer(m, layer);
    const TriPiV4MoeLayer *L = &m->layers[l_w];
    const int H = s->H;
    const uint32_t lmask = v4_moe_int_hdmd_layer_mask(m, l_w);
    const int do_hdmd = (lmask & (TRIPI_V4_HDMD_GATE | TRIPI_V4_HDMD_UP)) ? 1 : 0;
    const int do_inval = m->env_npu_nc_maint;
    if (L->post_attn_norm) {
        if (wo_npu > 0 && npu_wo_va) {
            V4BurstReadCtx bc = { m->o_buf, npu_wo_va, n, wo_npu, H, do_inval };
            if (n * wo_npu >= 4096 && tripi_runtime_get_active_threads(m->rt) > 1) tripi_v4_parallel(m->rt, v4_burst_read_task, &bc);
            else v4_burst_read_task(0, 1, &bc);
        }
        const float pn_eps = (s->post_norm_eps > 0.0f) ? s->post_norm_eps : s->eps;
        for (int t = 0; t < n; t++) {
            v4_rmsnorm(m->o_buf + (size_t)t * (size_t)H, L->post_attn_norm, H, pn_eps,
                       m->o_buf + (size_t)t * (size_t)H);
        }
        wo_npu = 0;
        npu_wo_va = NULL;
    }
    V4DenseNormHdmdCopyCtx nc = {
        m->x_buf, m->o_buf, (wo_npu > 0) ? npu_wo_va : NULL, wo_npu, 1, L->ffn_norm, m->h_buf, m->hdmd_buf,
        do_hdmd ? v4_moe_int_hdmd_find_signs(m, H) : NULL, m->hdmd_block_size, do_hdmd, do_hdmd,
        npu_hin_va, n, H, s->eps, do_inval
    };
    if (n >= 4 && tripi_runtime_get_active_threads(m->rt) > 1) tripi_v4_parallel(m->rt, v4_dense_norm_hdmd_copy_task, &nc);
    else v4_dense_norm_hdmd_copy_task(0, 1, &nc);
}

#if defined(__aarch64__)
typedef struct {
    TriPiV4ActBuf *abuf;
    const float   *gate;
    const float   *up;
    const float   *signs;
    float         *scratch; /* [nt * 2048] heap-allocated, zero large stack arrays */
    int            K;
    int            do_hdmd;
} V4PQ48SwHdmdPackCtx;

static void v4_pq48_swiglu_hdmd_pack_task(int tid, int nt, void *p) {
    const V4PQ48SwHdmdPackCtx *c = (const V4PQ48SwHdmdPackCtx *)p;
    const int K = c->K;
    const int nb = K / 256;
    const int nh = K / 1024;
    const int jobs = 24 * nh;
    const int lo = (jobs * tid) / nt;
    const int hi = (jobs * (tid + 1)) / nt;
    float *b0 = c->scratch + (size_t)tid * 2048u;
    float *b1 = b0 + 1024u;
    TriPiQ8KBlock q0 __attribute__((aligned(64)));
    TriPiQ8KBlock q1 __attribute__((aligned(64)));
    for (int j = lo; j < hi; j++) {
        const int pair = j / nh;
        const int hb   = j % nh;
        const int tile = pair / 8;
        const int mp   = pair % 8;
        const int col0 = hb * 1024;
        const float *g0 = c->gate + (size_t)(2 * pair) * (size_t)K + col0;
        const float *u0 = c->up   + (size_t)(2 * pair) * (size_t)K + col0;
        const float *g1 = g0 + K;
        const float *u1 = u0 + K;
        if (c->signs) {
            const float *sg = c->signs + col0;
            for (int i = 0; i < 1024; i += 4) {
                float32x4_t vs = vld1q_f32(sg + i);
                vst1q_f32(b0 + i, vmulq_f32(vmulq_f32(tripi_silu_f32x4(vld1q_f32(g0 + i)), vld1q_f32(u0 + i)), vs));
                vst1q_f32(b1 + i, vmulq_f32(vmulq_f32(tripi_silu_f32x4(vld1q_f32(g1 + i)), vld1q_f32(u1 + i)), vs));
            }
        } else {
            for (int i = 0; i < 1024; i += 4) {
                vst1q_f32(b0 + i, vmulq_f32(tripi_silu_f32x4(vld1q_f32(g0 + i)), vld1q_f32(u0 + i)));
                vst1q_f32(b1 + i, vmulq_f32(tripi_silu_f32x4(vld1q_f32(g1 + i)), vld1q_f32(u1 + i)));
            }
        }
        if (c->do_hdmd) {
            tripi_fwht_f32_inplace(b0, 1024, 1024);
            tripi_fwht_f32_inplace(b1, 1024, 1024);
        }
        for (int sb = 0; sb < 4; sb++) {
            const int b = hb * 4 + sb;
            tripi_quant_row_q8_k(b0 + sb * 256, 256, &q0);
            tripi_quant_row_q8_k(b1 + sb * 256, 256, &q1);
            const size_t base = (size_t)(tile * nb + b) * 8u;
            tripi_pack_q8k_tern_usmmla_pair(
                &q0, &q1, 1, mp, 1, 8,
                c->abuf->xq_i8mm + base * 512u,
                c->abuf->xs_vec + base * 4u,
                c->abuf->xsum_i32 + base * 8u
            );
        }
    }
}
#endif

void tripi_v4_moe_dense_ffn_slice(TriPiV4Moe *m, int layer, int n, int ff_lo, int ff_hi) {
    if (!m || !m->active || n <= 0) return;
    const TriPiV4MoeSpec *s = &m->spec;
    const int l_w = v4_moe_phys_layer(m, layer);
    const TriPiV4MoeLayer *L = &m->layers[l_w];
    const int H = s->H, dff = L->ff_exp;
    if (ff_lo < 0) ff_lo = 0;
    if (ff_hi > dff) ff_hi = dff;
    if (ff_lo >= ff_hi) {
        memset(m->o_buf, 0, (size_t)n * (size_t)H * sizeof(float));
        return;
    }
    const int sub_ff = ff_hi - ff_lo;
    const uint32_t lmask = v4_moe_int_hdmd_layer_mask(m, l_w);
    const float *x_g = (lmask & TRIPI_V4_HDMD_GATE) ? m->hdmd_buf : m->h_buf;
    const float *x_u = (lmask & TRIPI_V4_HDMD_UP)   ? m->hdmd_buf : m->h_buf;
    const size_t rb_g = tripi_ggml_row_bytes(L->tgate, H);
    const size_t rb_u = tripi_ggml_row_bytes(L->tup,   H);
    const uint8_t *wg = L->wgate_exps + (size_t)ff_lo * rb_g;
    const uint8_t *wu = L->wup_exps   + (size_t)ff_lo * rb_u;

#if defined(__aarch64__)
    const int rblk48 = m->env_pq48_block;
    if (rblk48 > 0 && n == 48 && L->tgate == TRIPI_GGML_PQ2_0 && L->tup == TRIPI_GGML_PQ2_0 &&
        x_g == x_u && H <= 9216 && (H % 256) == 0 && (sub_ff % 16) == 0) {
        TriPiV4PQ48PackCtx pk = { &m->abuf, x_g, H };
        tripi_v4_parallel(m->rt, v4_pq48_pack_task, &pk);
        TriPiV4PQ48Ctx rc = { m->rt, &m->abuf, { wg, wu }, { m->dense_gate, m->dense_up }, sub_ff, H, sub_ff, 2, rblk48, rb_g };
        tripi_v4_parallel(m->rt, v4_pq48_rows_task, &rc);
    } else
#endif
    if (L->tgate == L->tup && x_g == x_u) {
        const uint8_t *ws[2] = { wg, wu };
        float         *ys[2] = { m->dense_gate, m->dense_up };
        const int      ns[2] = { sub_ff, sub_ff };
        const int      ss[2] = { sub_ff, sub_ff };
        v4_linear_multi_batch(m->rt, &m->abuf, 2, ws, ys, ns, ss, L->tgate, H, n, x_g);
    } else {
        v4_linear_batch(m->rt, &m->abuf, wg, L->tgate, sub_ff, H, n, x_g, m->dense_gate, sub_ff);
        v4_linear_batch(m->rt, &m->abuf, wu, L->tup,   sub_ff, H, n, x_u, m->dense_up,   sub_ff);
    }

    const size_t down_full_rb = tripi_ggml_row_bytes(L->tdown, dff);
    const size_t down_col_off = (ff_lo > 0)
        ? (v4_fmt_is_packed4(L->tdown) ? (4u * tripi_ggml_row_bytes(L->tdown, ff_lo))
                                       : tripi_ggml_row_bytes(L->tdown, ff_lo))
        : 0u;
    const int do_down_hdmd = (lmask & TRIPI_V4_HDMD_DOWN) ? 1 : 0;

#if defined(__aarch64__)
    if (rblk48 > 0 && m->env_pq48_fuse_sw && n == 48 && L->tdown == TRIPI_GGML_PQ2_0 &&
        sub_ff <= 9216 && (sub_ff % 1024) == 0 && (H % 16) == 0 &&
        (!do_down_hdmd || m->hdmd_block_size == 1024)) {
        const float *full_s = do_down_hdmd ? v4_moe_int_hdmd_find_signs(m, dff) : NULL;
        float *scr = (float *)v4_aligned_alloc((size_t)TRIPI_V4_MAX_THREADS * 2048u * sizeof(float));
        if (scr) {
            V4PQ48SwHdmdPackCtx spc = { &m->abuf, m->dense_gate, m->dense_up, full_s ? (full_s + ff_lo) : NULL, scr, sub_ff, do_down_hdmd };
            tripi_v4_parallel(m->rt, v4_pq48_swiglu_hdmd_pack_task, &spc);
            free(scr);
            TriPiV4PQ48Ctx dpc = { m->rt, &m->abuf, { L->wdown_exps + down_col_off, NULL }, { m->o_buf, NULL }, H, sub_ff, H, 1, rblk48, down_full_rb };
            tripi_v4_parallel(m->rt, v4_pq48_rows_task, &dpc);
            return;
        }
    }
#endif

    if (s->act_type == 1) {
        for (int t = 0; t < n; t++) {
            v4_moe_act_mul_row(m->dense_gate + (size_t)t * (size_t)sub_ff,
                               m->dense_up   + (size_t)t * (size_t)sub_ff,
                               m->dense_gate + (size_t)t * (size_t)sub_ff, sub_ff, 1);
        }
    } else {
        v4_swiglu_batch(m->rt, NULL, m->dense_gate, m->dense_up, m->dense_gate, n, sub_ff, 0);
    }
    if (do_down_hdmd) {
        v4_moe_int_hdmd_transform_slice_batch(m, m->dense_gate, m->dense_gate, n, ff_lo, sub_ff, dff);
    }
    v4_linear_batch_s(m->rt, &m->abuf, L->wdown_exps + down_col_off, L->tdown, H, sub_ff, n,
                      m->dense_gate, m->o_buf, H, down_full_rb);
}

typedef struct {
    float       *x_dst;
    const float *cpu_o;
    const float *npu_d;
    const float *gpu_d;
    int          n_elems;
    int          do_inval;
} V4DenseMergeCtx;

static void v4_dense_merge_task(int tid, int nt, void *p) {
    V4DenseMergeCtx *c = (V4DenseMergeCtx *)p;
    int i0 = (((c->n_elems / 16) * tid) / nt) * 16;
    int i1 = (tid == nt - 1) ? c->n_elems : ((((c->n_elems / 16) * (tid + 1)) / nt) * 16);
    if (i0 >= i1) return;
    if (c->npu_d) {
        if (c->do_inval) v4_moe_dc_civac_range(c->npu_d + i0, (size_t)(i1 - i0) * sizeof(float));
        v4_moe_dsb_sy();
    }
    float * restrict xd = c->x_dst + i0;
    const float * restrict co = c->cpu_o + i0;
    const float * restrict nd = c->npu_d ? (c->npu_d + i0) : NULL;
    const float * restrict gd = c->gpu_d ? (c->gpu_d + i0) : NULL;
    const int len = i1 - i0;
    if (nd && gd) {
        v4_nc_burst_add3_inplace_f32(xd, co, nd, gd, len);
    } else if (nd) {
        v4_nc_burst_add2_inplace_f32(xd, co, nd, len);
    } else if (gd) {
        v4_nc_burst_add2_inplace_f32(xd, co, gd, len);
    } else {
        v4_nc_burst_add_inplace_f32(xd, co, len);
    }
}

void tripi_v4_moe_dense_merge(
    TriPiV4Moe *m, int n, const float *npu_dout_va, const float *gpu_dout_opt
) {
    if (!m || !m->active || n <= 0) return;
    const int tot = n * m->spec.H;
    V4DenseMergeCtx mc = { m->x_buf, m->o_buf, npu_dout_va, gpu_dout_opt, tot, m->env_npu_nc_maint };
    if (tot >= 4096 && tripi_runtime_get_active_threads(m->rt) > 1) tripi_v4_parallel(m->rt, v4_dense_merge_task, &mc);
    else v4_dense_merge_task(0, 1, &mc);
}

void tripi_v4_moe_dense_merge_layer(
    TriPiV4Moe *m, int layer, int n, const float *npu_dout_va, const float *gpu_dout_opt
) {
    if (!m || !m->active || n <= 0) return;
    const TriPiV4MoeSpec *s = &m->spec;
    const int l_w = v4_moe_phys_layer(m, layer);
    const TriPiV4MoeLayer *L = &m->layers[l_w];
    if (!L->post_ffw_norm) {
        tripi_v4_moe_dense_merge(m, n, npu_dout_va, gpu_dout_opt);
        return;
    }
    const int H = s->H, tot = n * H;
    if (npu_dout_va && m->env_npu_nc_maint) {
        v4_moe_dc_civac_range(npu_dout_va, (size_t)tot * sizeof(float));
        v4_moe_dsb_sy();
    }
    if (npu_dout_va && gpu_dout_opt) {
        v4_nc_burst_add2_inplace_f32(m->o_buf, npu_dout_va, gpu_dout_opt, tot);
    } else if (npu_dout_va) {
        v4_nc_burst_add_inplace_f32(m->o_buf, npu_dout_va, tot);
    } else if (gpu_dout_opt) {
        v4_nc_burst_add_inplace_f32(m->o_buf, gpu_dout_opt, tot);
    }
    const float pn_eps = (s->post_norm_eps > 0.0f) ? s->post_norm_eps : s->eps;
    for (int t = 0; t < n; t++) {
        v4_rmsnorm(m->o_buf + (size_t)t * (size_t)H, L->post_ffw_norm, H, pn_eps,
                   m->o_buf + (size_t)t * (size_t)H);
    }
    v4_add_vec_f32(m->x_buf, m->o_buf, tot);
}

typedef struct {
    float       *npu_dst;
    const float *x_src;
    const float *ffn_norm;
    float       *h_dst;
    int          n, H, copy_normed;
    float        eps;
} V4CopyNormCtx;

static void v4_copy_clean_norm_task(int tid, int nt, void *p) {
    V4CopyNormCtx *c = (V4CopyNormCtx *)p;
    const int H = c->H;
    int t0 = (c->n * tid) / nt;
    int t1 = (c->n * (tid + 1)) / nt;
    if (t0 >= t1) return;
    for (int t = t0; t < t1; t++) {
        v4_rmsnorm(c->x_src + (size_t)t * (size_t)H, c->ffn_norm, H, c->eps, c->h_dst + (size_t)t * (size_t)H);
    }
    if (c->npu_dst) {
        size_t nb = (size_t)(t1 - t0) * (size_t)H * sizeof(float);
        float *dst = c->npu_dst + (size_t)t0 * (size_t)H;
        const float *src = c->copy_normed ? (c->h_dst + (size_t)t0 * (size_t)H) : (c->x_src + (size_t)t0 * (size_t)H);
        memcpy(dst, src, nb);
        v4_moe_dc_cvac_range(dst, nb);
        v4_moe_dsb_sy();
    }
}

typedef struct {
    TriPiV4Moe            *m;
    const TriPiV4MoeLayer *L;
    int                    layer, n, pos0;
} V4RopeKvCtx;

static void v4_moe_rope_kv_task(int tid, int nt, void *p) {
    V4RopeKvCtx *c = (V4RopeKvCtx *)p;
    TriPiV4Moe *m = c->m;
    const TriPiV4MoeSpec *s = &m->spec;
    const TriPiV4MoeLayer *L = c->L;
    const int NH = s->NH, NKV = s->NKV, HD = s->HD;
    const int q_dim = NH * HD, kv_dim = NKV * HD;
    const float *rc = (L->is_swa && m->rope_cos_swa) ? m->rope_cos_swa : m->rope_cos;
    const float *rs = (L->is_swa && m->rope_sin_swa) ? m->rope_sin_swa : m->rope_sin;
    int t0 = (c->n * tid) / nt;
    int t1 = (c->n * (tid + 1)) / nt;
    const int rcap   = v4_moe_layer_rcap(m, L);
    const int rsinks = v4_moe_layer_rsinks(m, L);
    for (int t = t0; t < t1; t++) {
        float *qt = m->q_buf + (size_t)t * (size_t)q_dim;
        float *kt = m->k_buf + (size_t)t * (size_t)kv_dim;
        float *vt = m->v_buf + (size_t)t * (size_t)kv_dim;
        if (L->q_norm) for (int h = 0; h < NH;  h++) v4_rmsnorm(qt + (size_t)h * (size_t)HD, L->q_norm, HD, s->eps, qt + (size_t)h * (size_t)HD);
        if (L->k_norm) for (int h = 0; h < NKV; h++) v4_rmsnorm(kt + (size_t)h * (size_t)HD, L->k_norm, HD, s->eps, kt + (size_t)h * (size_t)HD);
        if (L->use_rope) {
            const int rpos = v4_moe_ss_rope_pos(m, c->pos0, t);
            v4_moe_apply_rope_token(m, qt, NH,  HD, s->rope_dim, rpos, s->rope_type, rc, rs);
            v4_moe_apply_rope_token(m, kt, NKV, HD, s->rope_dim, rpos, s->rope_type, rc, rs);
        }
        const int pk = v4_kv_phys_pos(c->pos0 + t, rcap, rsinks);
        v4_kv_store_row(m->k_cache[c->layer], m->v_cache[c->layer], pk, kt, vt, NKV, HD, m->kv_type);
    }
}

typedef struct {
    const float *x_src;
    const float *w_norm;
    float       *h_dst;
    int          n, H;
    float        eps;
} V4NormOnlyCtx;

static void v4_norm_only_task(int tid, int nt, void *p) {
    V4NormOnlyCtx *c = (V4NormOnlyCtx *)p;
    int t0 = (c->n * tid) / nt;
    int t1 = (c->n * (tid + 1)) / nt;
    for (int t = t0; t < t1; t++) {
        v4_rmsnorm(c->x_src + (size_t)t * (size_t)c->H, c->w_norm, c->H, c->eps,
                   c->h_dst + (size_t)t * (size_t)c->H);
    }
}

typedef struct {
    float       *dst;
    const float *src;
    int          n, H;
} V4CopyCleanOnlyCtx;

static void v4_copy_clean_only_task(int tid, int nt, void *p) {
    V4CopyCleanOnlyCtx *c = (V4CopyCleanOnlyCtx *)p;
    int r0 = (c->n * tid) / nt;
    int r1 = (c->n * (tid + 1)) / nt;
    if (r1 <= r0) return;
    size_t off = (size_t)r0 * (size_t)c->H;
    size_t nb  = (size_t)(r1 - r0) * (size_t)c->H * sizeof(float);
    float *dst = c->dst + off;
    memcpy(dst, c->src + off, nb);
    v4_moe_dc_cvac_range(dst, nb);
    v4_moe_dsb_sy();
}

static int v4_pick_ladder_bucket(const int32_t *s_ladder, int n_ladder, int s_run, int SMAX) {
    if (!s_ladder || n_ladder <= 0) return SMAX;
    for (int i = 0; i < n_ladder; i++) {
        if (s_ladder[i] >= s_run && s_ladder[i] <= SMAX) return s_ladder[i];
    }
    return -1;
}

int tripi_v4_moe_cpu_layer_prep_npu_ex(
    TriPiV4Moe *m, int layer, int n, int pos0, int split_e, int ER, int SMAX, int Sg, int Sd, int zero_row,
    int copy_normed, const int32_t *s_ladder, int n_ladder,
    float *npu_in_va,
    int32_t *npu_tok_va, int32_t *npu_sg_va, int32_t *npu_sd_va,
    int32_t *npu_ent_va, float *npu_wrow_va,
    int32_t *out_top_ids, float *out_top_wts,
    TriPiV4NpuPrepTelemetry *tel_out
) {
    if (tel_out) memset(tel_out, 0, sizeof(*tel_out));
    if (!m || !m->active || m->loopres_active || layer < 0 || layer >= m->spec.nl || n <= 0) return -1;
    const TriPiV4MoeSpec *s = &m->spec;
    const TriPiV4MoeLayer *L = &m->layers[layer];
    const int H = s->H, NH = s->NH, NKV = s->NKV, HD = s->HD, TOPK = v4_moe_active_topk(m);
    const int q_dim = NH * HD, kv_dim = NKV * HD;

    if (m->n_aux > 0 && m->aux_buf) {
        for (int ai = 0; ai < m->n_aux; ai++) {
            if (m->aux_layers[ai] == layer) {
                for (int t = 0; t < n; t++) {
                    memcpy(m->aux_buf + ((size_t)t * (size_t)m->n_aux + (size_t)ai) * (size_t)H,
                           m->x_buf + (size_t)t * (size_t)H, (size_t)H * sizeof(float));
                }
            }
        }
    }

    {
        V4NormOnlyCtx nc = { m->x_buf, L->attn_norm, m->h_buf, n, H, s->eps };
        if (n >= 16 && tripi_runtime_get_active_threads(m->rt) > 1) tripi_v4_parallel(m->rt, v4_norm_only_task, &nc);
        else v4_norm_only_task(0, 1, &nc);
    }

    if (L->is_conv == 1) {
        v4_moe_int_shortconv_run(m, L, layer, layer, n, pos0);
    } else if (L->is_conv == 3) {
        v4_moe_int_zaya_cca_run(m, L, layer, layer, n, pos0);
    } else if (L->is_conv == 2) {
        const int NK = s->gdn_nk, NV = s->gdn_nv, DK = s->gdn_dk, DV = s->gdn_dv;
        const int gdn_c = 2 * NK * DK + NV * DV;
        const int gdn_z = NV * DV;
        if (pos0 == 0) {
            memset(m->conv_state[layer], 0, (size_t)(s->gdn_dconv - 1) * (size_t)gdn_c * sizeof(float));
            memset(m->gdn_state[layer],  0, (size_t)NV * (size_t)DK * (size_t)DV * sizeof(float));
        }
        const uint8_t *wqkv = (n > 1 && L->wq_pf) ? L->wq_pf : L->wq;
        const int      tqkv = (n > 1 && L->wq_pf) ? L->tq_pf : L->tq;
        const uint8_t *wz   = (n > 1 && L->wk_pf) ? L->wk_pf : L->wk;
        const int      tz   = (n > 1 && L->wk_pf) ? L->tk_pf : L->tk;
        const uint8_t *wo   = (n > 1 && L->wo_pf) ? L->wo_pf : L->wo;
        const int      to   = (n > 1 && L->wo_pf) ? L->to_pf : L->to;
        v4_linear_batch(m->rt, &m->abuf, wqkv, tqkv, gdn_c, H, n, m->h_buf, m->gdn_qkv,   gdn_c);
        v4_linear_batch(m->rt, &m->abuf, wz,   tz,   gdn_z, H, n, m->h_buf, m->gdn_z,     gdn_z);
        v4_linear_batch(m->rt, &m->abuf, L->ssm_alpha_w, L->t_alpha, NV, H, n, m->h_buf, m->gdn_alpha, NV);
        v4_linear_batch(m->rt, &m->abuf, L->ssm_beta_w,  L->t_beta,  NV, H, n, m->h_buf, m->gdn_beta,  NV);

        v4_moe_int_gdn_run_conv_silu(m, L, layer, n, gdn_c);
        v4_moe_int_gdn_l2norm_qk_parallel(m->rt, m->gdn_qkv, n, NK, DK, gdn_c, s->eps, NULL);
        v4_moe_int_gdn_run_recurrence(m, L, layer, n, NK, NV, DK, DV, gdn_c);
        v4_linear_batch(m->rt, &m->abuf, wo, to, H, gdn_z, n, m->gdn_out, m->o_buf, H);
        v4_moe_int_apply_solospec_lora(m, layer, m->gdn_out, gdn_z, n, m->o_buf, H);
    } else {
        const uint8_t *wq = (n > 1 && L->wq_pf) ? L->wq_pf : L->wq;
        const int      tq = (n > 1 && L->wq_pf) ? L->tq_pf : L->tq;
        const uint8_t *wk = (n > 1 && L->wk_pf) ? L->wk_pf : L->wk;
        const int      tk = (n > 1 && L->wk_pf) ? L->tk_pf : L->tk;
        const uint8_t *wv = (n > 1 && L->wv_pf) ? L->wv_pf : L->wv;
        const int      tv = (n > 1 && L->wv_pf) ? L->tv_pf : L->tv;
        const uint8_t *wo = (n > 1 && L->wo_pf) ? L->wo_pf : L->wo;
        const int      to = (n > 1 && L->wo_pf) ? L->to_pf : L->to;
        if (s->attn_q_gated == 3 && L->wattn_gate) {
            const uint8_t *wg_a = (n > 1 && L->wattn_gate_pf) ? L->wattn_gate_pf : L->wattn_gate;
            const int      tg_a = (n > 1 && L->wattn_gate_pf) ? L->tattn_gate_pf : L->tattn_gate;
            v4_linear_batch(m->rt, &m->abuf, wq,   tq,   q_dim, H, n, m->h_buf, m->q_buf, q_dim);
            v4_linear_batch(m->rt, &m->abuf, wg_a, tg_a, NH,    H, n, m->h_buf, m->gdn_z, NH);
            v4_moe_apply_lora_slot(m, layer, TRIPI_LORA_ATTN_GATE, m->h_buf, H, n, m->gdn_z, NH);
        } else if (s->attn_q_gated == 2 && L->wattn_gate) {
            const uint8_t *wg_a = (n > 1 && L->wattn_gate_pf) ? L->wattn_gate_pf : L->wattn_gate;
            const int      tg_a = (n > 1 && L->wattn_gate_pf) ? L->tattn_gate_pf : L->tattn_gate;
            v4_linear_batch(m->rt, &m->abuf, wq,   tq,   q_dim, H, n, m->h_buf, m->q_buf, q_dim);
            v4_linear_batch(m->rt, &m->abuf, wg_a, tg_a, q_dim, H, n, m->h_buf, m->gdn_z, q_dim);
        } else if (s->attn_q_gated == 1) {
            v4_linear_batch(m->rt, &m->abuf, wq, tq, 2 * q_dim, H, n, m->h_buf, m->qg_buf, 2 * q_dim);
            for (int t = 0; t < n; t++) {
                const float *qg = m->qg_buf + (size_t)t * (size_t)(2 * q_dim);
                float *qt = m->q_buf + (size_t)t * (size_t)q_dim;
                float *gt = m->gdn_z + (size_t)t * (size_t)q_dim;
                for (int h = 0; h < NH; h++) {
                    memcpy(qt + (size_t)h * (size_t)HD, qg + (size_t)h * (size_t)(2 * HD),      (size_t)HD * sizeof(float));
                    memcpy(gt + (size_t)h * (size_t)HD, qg + (size_t)h * (size_t)(2 * HD) + HD, (size_t)HD * sizeof(float));
                }
            }
        } else {
            v4_linear_batch(m->rt, &m->abuf, wq, tq, q_dim, H, n, m->h_buf, m->q_buf, q_dim);
        }
        v4_linear_batch(m->rt, &m->abuf, wk, tk, kv_dim, H, n, m->h_buf, m->k_buf, kv_dim);
        v4_linear_batch(m->rt, &m->abuf, wv, tv, kv_dim, H, n, m->h_buf, m->v_buf, kv_dim);

        {
            V4RopeKvCtx rkc = { m, L, layer, n, pos0 };
            if (n >= 16 && tripi_runtime_get_active_threads(m->rt) > 1) tripi_v4_parallel(m->rt, v4_moe_rope_kv_task, &rkc);
            else v4_moe_rope_kv_task(0, 1, &rkc);
        }
        if (__builtin_expect(m->kv_page.mode != TRIPI_V4_KV_PAGE_MODE_OFF, 0)) {
            v4_moe_int_kv_page_note_kv_write(m, layer, pos0, n);
        }
        const int eff_win   = L->is_swa ? s->swa_window : m->kv_window;
        const int eff_sinks = L->is_swa ? 0 : m->kv_sinks;
        const int rcap      = v4_moe_layer_rcap(m, L);
        const int rsinks    = v4_moe_layer_rsinks(m, L);
        const int ss_mode   = (m->ss_attn_mode != 0 && n == m->ss_n_rows) ? m->ss_attn_mode : 0;
        TriPiV4AttnParams ap = {
            .q_all         = m->q_buf,
            .k_cache       = m->k_cache[layer],
            .v_cache       = m->v_cache[layer],
            .out_all       = m->attn_buf,
            .NH            = NH,
            .NKV           = NKV,
            .HD            = HD,
            .M             = n,
            .pos0          = pos0,
            .swa_window    = eff_win,
            .scale         = 1.0f / sqrtf((float)HD),
            .kv_sinks      = eff_sinks,
            .q_stride      = 0,
            .attn_mode     = ss_mode,
            .block_mask    = (ss_mode == 2) ? m->ss_block_mask : NULL,
            .bm_stride     = (ss_mode == 2) ? n : 0,
            .kv_type       = m->kv_type,
            .v_kv_type     = -1,
            .kv_ring_cap   = rcap,
            .kv_ring_sinks = rsinks,
            .kv_min_pos    = v4_moe_layer_kv_min_pos(m, L)
        };
        tripi_v4_attn_exec(m->rt, &m->fd, &ap);
        if (s->attn_q_gated == 3 && L->wattn_gate) {
            for (int t = 0; t < n; t++) {
                const float *gt = m->gdn_z + (size_t)t * (size_t)NH;
                float *at = m->attn_buf + (size_t)t * (size_t)q_dim;
                for (int h = 0; h < NH; h++) {
                    float sig = 1.0f / (1.0f + expf(-gt[h]));
                    v4_scale_f32_vec(at + (size_t)h * (size_t)HD, sig, HD);
                }
            }
        } else if (s->attn_q_gated) {
            const int tot = n * q_dim;
            for (int i = 0; i < tot; i++) m->attn_buf[i] *= tripi_sigmoid_f32(m->gdn_z[i]);
        }
        v4_linear_batch(m->rt, &m->abuf, wo, to, H, q_dim, n, m->attn_buf, m->o_buf, H);
        v4_moe_int_apply_solospec_lora(m, layer, m->attn_buf, q_dim, n, m->o_buf, H);
    }

    if (L->attn_res_hs && L->attn_res_s) {
        for (int t = 0; t < n; t++) {
            float *xt = m->x_buf + (size_t)t * (size_t)H;
            const float *ot = m->o_buf + (size_t)t * (size_t)H;
            for (int i = 0; i < H; i++) {
                float v = ot[i] * L->attn_res_hs[i] + xt[i] * L->attn_res_s[i];
                if (L->attn_res_b) v += L->attn_res_b[i];
                xt[i] = v;
            }
        }
    } else {
        if (L->post_attn_norm) {
            const float pn_eps = (s->post_norm_eps > 0.0f) ? s->post_norm_eps : s->eps;
            for (int t = 0; t < n; t++) {
                v4_rmsnorm(m->o_buf + (size_t)t * (size_t)H, L->post_attn_norm, H, pn_eps,
                           m->o_buf + (size_t)t * (size_t)H);
            }
        }
        v4_add_vec_f32(m->x_buf, m->o_buf, n * H);
    }

    V4CopyNormCtx cnc = { NULL, m->x_buf, L->ffn_norm, m->h_buf, n, H, 0, s->eps };
    if (n >= 16 && tripi_runtime_get_active_threads(m->rt) > 1) tripi_v4_parallel(m->rt, v4_copy_clean_norm_task, &cnc);
    else v4_copy_clean_norm_task(0, 1, &cnc);
    if (L->is_dense_ffn) return 0;

    v4_moe_int_route_tokens(m, L, m->h_buf, n, out_top_ids, out_top_wts);
    if (split_e <= 0) return 0;

    if (split_e > s->NE || s->NE > 512 || ER <= 0 || SMAX < 0) return -1;
    int32_t counts[512] = {0};
    for (int i = 0; i < n * TOPK; i++) {
        int e = out_top_ids[i];
        if (e >= 0 && e < split_e) counts[e]++;
    }
    int req_slots = 0, distinct_e = 0, tot_npu = 0;
    for (int e = 0; e < split_e; e++) {
        if (counts[e] > 0) {
            distinct_e++;
            tot_npu += counts[e];
            req_slots += (counts[e] + ER - 1) / ER;
        }
    }
    const int sub16_ladder = (n_ladder > 0 && s_ladder && s_ladder[0] < 16);
    int s_run = sub16_ladder ? req_slots : (((req_slots + 15) / 16) * 16);
    if (!sub16_ladder && s_run < 16) s_run = 16;
    if (s_run < 1) s_run = 1;
    int s_bucket = v4_pick_ladder_bucket(s_ladder, n_ladder, s_run, SMAX);
    if (tel_out) {
        tel_out->distinct_npu_experts   = distinct_e;
        tel_out->npu_assignments        = tot_npu;
        tel_out->s_run                  = s_run;
        tel_out->s_bucket               = s_bucket;
        tel_out->assignment_utilization = (s_bucket > 0 && ER > 0)
                                        ? ((float)tot_npu / (float)(s_bucket * ER)) : 0.0f;
    }
    if (tot_npu == 0 || (n < 16 && tot_npu < 16)) {
        return 0;
    }
    if (req_slots > SMAX || s_run > SMAX || s_bucket <= 0 || zero_row < 0) {
        return -(req_slots > s_run ? req_slots : s_run);
    }

    if (npu_in_va) {
        V4CopyCleanOnlyCtx ccc = { npu_in_va, copy_normed ? m->h_buf : m->x_buf, n, H };
        if (n >= 16 && tripi_runtime_get_active_threads(m->rt) > 1) tripi_v4_parallel(m->rt, v4_copy_clean_only_task, &ccc);
        else v4_copy_clean_only_task(0, 1, &ccc);
    }

    int32_t off[513];
    off[0] = 0;
    for (int e = 0; e < split_e; e++) off[e + 1] = off[e] + counts[e];
    int32_t cur[512];
    memcpy(cur, off, (size_t)split_e * sizeof(int32_t));
    int32_t *etok = m->npu_etok;
    int32_t *ek   = m->npu_ek;
    float   *ewt  = m->npu_ewt;
    if (!etok || !ek || !ewt || (size_t)tot_npu > m->top_buf_cap) return -1;

    const int npu_k = (TOPK > 8 && (TOPK % 8) == 0) ? 8 : TOPK;
    for (int t = 0; t < n; t++) {
        for (int k = 0; k < TOPK; k++) {
            int e = out_top_ids[t * TOPK + k];
            int vr = t + (k / npu_k) * n;
            int vm = k % npu_k;
            if (e >= 0 && e < split_e) {
                int p = cur[e]++;
                etok[p] = t; ek[p] = k; ewt[p] = out_top_wts[t * TOPK + k];
            } else {
                npu_ent_va[vr * npu_k + vm] = zero_row;
            }
        }
    }
    int slot = 0;
    for (int e = 0; e < split_e; e++) {
        int a = off[e], b = off[e + 1];
        for (int i0 = a; i0 < b; i0 += ER) {
            int cnt = (b - i0 < ER) ? (b - i0) : ER;
            int32_t *st = npu_tok_va  + (size_t)slot * (size_t)ER;
            float   *sw = npu_wrow_va + (size_t)slot * (size_t)ER;
            for (int j = 0; j < cnt; j++) {
                int t = etok[i0 + j], k = ek[i0 + j];
                int vr = t + (k / npu_k) * n;
                int vm = k % npu_k;
                st[j] = t; sw[j] = ewt[i0 + j];
                npu_ent_va[vr * npu_k + vm] = slot * ER + j;
            }
            for (int j = cnt; j < ER; j++) { st[j] = -1; sw[j] = 0.0f; }
            npu_sg_va[slot] = e * Sg;
            npu_sd_va[slot] = e * Sd;
            slot++;
        }
    }
    const int s_clean = (s_bucket > 0 && s_bucket <= SMAX) ? s_bucket : SMAX;
    for (int s2 = slot; s2 < s_clean; s2++) {
        int32_t *st = npu_tok_va  + (size_t)s2 * (size_t)ER;
        float   *sw = npu_wrow_va + (size_t)s2 * (size_t)ER;
        for (int j = 0; j < ER; j++) { st[j] = -1; sw[j] = 0.0f; }
        npu_sg_va[s2] = 0; npu_sd_va[s2] = 0;
    }
    tripi_v4_npu_clean(m->rt, npu_tok_va,  (size_t)s_clean * (size_t)ER * sizeof(int32_t));
    tripi_v4_npu_clean(m->rt, npu_wrow_va, (size_t)s_clean * (size_t)ER * sizeof(float));
    tripi_v4_npu_clean(m->rt, npu_sg_va,   (size_t)s_clean * sizeof(int32_t));
    tripi_v4_npu_clean(m->rt, npu_sd_va,   (size_t)s_clean * sizeof(int32_t));
    tripi_v4_npu_clean(m->rt, npu_ent_va,  (size_t)n * (size_t)TOPK * sizeof(int32_t));
    return s_run;
}

int tripi_v4_moe_cpu_layer_prep_npu(
    TriPiV4Moe *m, int layer, int n, int pos0, int split_e, int ER, int SMAX, int Sg, int Sd, int zero_row,
    int copy_normed, float *npu_in_va,
    int32_t *npu_tok_va, int32_t *npu_sg_va, int32_t *npu_sd_va,
    int32_t *npu_ent_va, float *npu_wrow_va,
    int32_t *out_top_ids, float *out_top_wts
) {
    return tripi_v4_moe_cpu_layer_prep_npu_ex(
        m, layer, n, pos0, split_e, ER, SMAX, Sg, Sd, zero_row,
        copy_normed, NULL, 0, npu_in_va,
        npu_tok_va, npu_sg_va, npu_sd_va, npu_ent_va, npu_wrow_va,
        out_top_ids, out_top_wts, NULL
    );
}

int tripi_v4_moe_cpu_attn_prep_npu(
    TriPiV4Moe *m, int layer, int n, int pos0, int split_e, int ER, int SMAX, int Sg, int Sd, int zero_row,
    float *npu_x1_va,
    int32_t *npu_tok_va, int32_t *npu_sg_va, int32_t *npu_sd_va,
    int32_t *npu_ent_va, float *npu_wrow_va,
    int32_t *out_top_ids, float *out_top_wts
) {
    return tripi_v4_moe_cpu_layer_prep_npu(
        m, layer, n, pos0, split_e, ER, SMAX, Sg, Sd, zero_row,
        0, npu_x1_va, npu_tok_va, npu_sg_va, npu_sd_va, npu_ent_va, npu_wrow_va,
        out_top_ids, out_top_wts
    );
}

void tripi_v4_moe_run_cpu_exps_cur(
    TriPiV4Moe *m, int layer, int n, const int32_t *top_ids, const float *top_wts, int exp_lo, int exp_hi
) {
    if (!m || !m->active || layer < 0 || layer >= m->spec.nl || n <= 0) return;
    const TriPiV4MoeLayer *L = &m->layers[layer];
    const int H = m->spec.H;
    if (!L->is_dense_ffn && (m->stream_store != NULL || !L->wgate_exps || !L->wup_exps || !L->wdown_exps)) {
        m->stream_last_err = -7;
        memset(m->moe_out, 0, (size_t)n * (size_t)H * sizeof(float));
        return;
    }
    if (L->is_dense_ffn) {
        const int ff = L->ff_exp;
        const int use_ffn_pf = (n > 8 && !m->in_verify);
        const uint8_t *wg = (use_ffn_pf && L->wgate_pf_exps) ? L->wgate_pf_exps : L->wgate_exps;
        const int      tg = (use_ffn_pf && L->wgate_pf_exps) ? L->tgate_pf      : L->tgate;
        const uint8_t *wu = (use_ffn_pf && L->wup_pf_exps)   ? L->wup_pf_exps   : L->wup_exps;
        const int      tu = (use_ffn_pf && L->wup_pf_exps)   ? L->tup_pf        : L->tup;
        const uint8_t *wd = (use_ffn_pf && L->wdown_pf_exps) ? L->wdown_pf_exps : L->wdown_exps;
        const int      td = (use_ffn_pf && L->wdown_pf_exps) ? L->tdown_pf      : L->tdown;
        v4_linear_batch(m->rt, &m->abuf, wg, tg, ff, H, n, m->h_buf, m->dense_gate, ff);
        v4_linear_batch(m->rt, &m->abuf, wu, tu, ff, H, n, m->h_buf, m->dense_up,   ff);
        if (m->spec.act_type == 1) {
            for (int t = 0; t < n; t++) {
                v4_moe_act_mul_row(m->dense_gate + (size_t)t * (size_t)ff,
                                   m->dense_up   + (size_t)t * (size_t)ff,
                                   m->dense_gate + (size_t)t * (size_t)ff, ff, 1);
            }
        } else {
            v4_swiglu_batch(m->rt, NULL, m->dense_gate, m->dense_up, m->dense_gate, n, ff, 0);
        }
        v4_linear_batch(m->rt, &m->abuf, wd, td, H, ff, n, m->dense_gate, m->moe_out, H);
        return;
    }
    int gpu_sh = (m->gpu_sh_submit && m->gpu_sh_wait_add && L->shexp_ff > 0 &&
                  !v4_moe_layer_has_shexp_lora(m, layer) &&
                  n >= m->gpu_sh_min_m && n <= m->gpu_sh_max_m &&
                  m->gpu_sh_submit(layer, m->h_buf, n) == 0);
    memset(m->moe_out, 0, (size_t)n * (size_t)H * sizeof(float));
    if (exp_lo < exp_hi) {
        tripi_v4_moe_run_experts_batch(m, layer, m->h_buf, n, top_ids, top_wts, exp_lo, exp_hi, m->moe_out);
    }
    int gpu_sh_ok = 0;
    if (gpu_sh) {
        if (m->gpu_sh_wait_add(n, m->moe_out) == 0) {
            gpu_sh_ok = 1;
        } else {
            fprintf(stderr,
                    "tripi_v4_moe: GPU shared-expert wait failed on hybrid layer %d; disabling GPU shared-expert and falling back to CPU\n",
                    layer);
            m->gpu_sh_submit   = NULL;
            m->gpu_sh_wait_add = NULL;
            m->gpu_sh_min_m    = 0;
            m->gpu_sh_max_m    = 0;
        }
    }
    if (!gpu_sh_ok && L->shexp_ff > 0) {
        v4_moe_run_cpu_shexp_add(m, layer, n, m->moe_out);
    }
}

typedef struct {
    float       *x_dst;
    const float *npu_xb;
    const float *cpu_moe;
    int          n_elems;
    int          delta_mode;
} V4MergeCtx;

static void v4_merge_npu_task(int tid, int nt, void *p) {
    V4MergeCtx *c = (V4MergeCtx *)p;
    int i0 = (((c->n_elems / 16) * tid) / nt) * 16;
    int i1 = (tid == nt - 1) ? c->n_elems : ((((c->n_elems / 16) * (tid + 1)) / nt) * 16);
    if (i0 >= i1) return;
    const int len = i1 - i0;
    if (c->npu_xb) {
        v4_moe_dc_civac_range(c->npu_xb + i0, (size_t)len * sizeof(float));
        v4_moe_dsb_sy();
        if (c->delta_mode) {
            v4_nc_burst_add2_inplace_f32(c->x_dst + i0, c->npu_xb + i0, c->cpu_moe + i0, len);
        } else {
            v4_nc_burst_add2_store_f32(c->x_dst + i0, c->npu_xb + i0, c->cpu_moe + i0, len);
        }
    } else {
        v4_nc_burst_add_inplace_f32(c->x_dst + i0, c->cpu_moe + i0, len);
    }
}

void tripi_v4_moe_merge_npu_xb(TriPiV4Moe *m, int n, const float *npu_xb_va) {
    if (!m || !m->active || n <= 0) return;
    V4MergeCtx c = { m->x_buf, npu_xb_va, m->moe_out, n * m->spec.H, 0 };
    if (c.n_elems >= 4096 && tripi_runtime_get_active_threads(m->rt) > 1) tripi_v4_parallel(m->rt, v4_merge_npu_task, &c);
    else v4_merge_npu_task(0, 1, &c);
}

void tripi_v4_moe_merge_npu_delta(TriPiV4Moe *m, int n, const float *npu_delta_va) {
    if (!m || !m->active || n <= 0) return;
    V4MergeCtx c = { m->x_buf, npu_delta_va, m->moe_out, n * m->spec.H, 1 };
    if (c.n_elems >= 4096 && tripi_runtime_get_active_threads(m->rt) > 1) tripi_v4_parallel(m->rt, v4_merge_npu_task, &c);
    else v4_merge_npu_task(0, 1, &c);
}

typedef struct {
    float       *x_buf;
    const float *moe_out;
    const float *npu_delta;
    const float *ffn_res_hs;
    const float *ffn_res_s;
    const float *ffn_res_b;
    int          n;
    int          H;
} V4MergeLayerCtx;

static void v4_merge_npu_delta_layer_task(int tid, int nt, void *p) {
    const V4MergeLayerCtx *c = (const V4MergeLayerCtx *)p;
    const int t0 = (c->n * tid) / nt;
    const int t1 = (c->n * (tid + 1)) / nt;
    if (t0 >= t1) return;
    const int H = c->H;
    const float * restrict res_hs = c->ffn_res_hs;
    const float * restrict res_s  = c->ffn_res_s;
    const float * restrict res_b  = c->ffn_res_b;

    if (c->npu_delta) {
        v4_moe_dc_civac_range(c->npu_delta + (size_t)t0 * (size_t)H,
                              (size_t)(t1 - t0) * (size_t)H * sizeof(float));
        v4_moe_dsb_sy();
        for (int t = t0; t < t1; t++) {
            float * restrict xt       = c->x_buf + (size_t)t * (size_t)H;
            const float * restrict mt = c->moe_out + (size_t)t * (size_t)H;
            const float * restrict nd = c->npu_delta + (size_t)t * (size_t)H;
            int i = 0;
#if defined(__aarch64__)
            if (res_b) {
                for (; i + 16 <= H; i += 16) {
                    float32x4x4_t n4  = vld1q_f32_x4(nd + i);
                    float32x4x4_t m4  = vld1q_f32_x4(mt + i);
                    m4.val[0] = vaddq_f32(m4.val[0], n4.val[0]);
                    m4.val[1] = vaddq_f32(m4.val[1], n4.val[1]);
                    m4.val[2] = vaddq_f32(m4.val[2], n4.val[2]);
                    m4.val[3] = vaddq_f32(m4.val[3], n4.val[3]);
                    float32x4x4_t hs4 = vld1q_f32_x4(res_hs + i);
                    m4.val[0] = vmulq_f32(m4.val[0], hs4.val[0]);
                    m4.val[1] = vmulq_f32(m4.val[1], hs4.val[1]);
                    m4.val[2] = vmulq_f32(m4.val[2], hs4.val[2]);
                    m4.val[3] = vmulq_f32(m4.val[3], hs4.val[3]);
                    float32x4x4_t x4  = vld1q_f32_x4(xt + i);
                    float32x4x4_t s4  = vld1q_f32_x4(res_s + i);
                    m4.val[0] = vfmaq_f32(m4.val[0], x4.val[0], s4.val[0]);
                    m4.val[1] = vfmaq_f32(m4.val[1], x4.val[1], s4.val[1]);
                    m4.val[2] = vfmaq_f32(m4.val[2], x4.val[2], s4.val[2]);
                    m4.val[3] = vfmaq_f32(m4.val[3], x4.val[3], s4.val[3]);
                    float32x4x4_t b4  = vld1q_f32_x4(res_b + i);
                    m4.val[0] = vaddq_f32(m4.val[0], b4.val[0]);
                    m4.val[1] = vaddq_f32(m4.val[1], b4.val[1]);
                    m4.val[2] = vaddq_f32(m4.val[2], b4.val[2]);
                    m4.val[3] = vaddq_f32(m4.val[3], b4.val[3]);
                    vst1q_f32_x4(xt + i, m4);
                }
                for (; i + 4 <= H; i += 4) {
                    float32x4_t mv = vaddq_f32(vld1q_f32(mt + i), vld1q_f32(nd + i));
                    float32x4_t v  = vfmaq_f32(vmulq_f32(mv, vld1q_f32(res_hs + i)),
                                               vld1q_f32(xt + i), vld1q_f32(res_s + i));
                    vst1q_f32(xt + i, vaddq_f32(v, vld1q_f32(res_b + i)));
                }
            } else {
                for (; i + 16 <= H; i += 16) {
                    float32x4x4_t n4  = vld1q_f32_x4(nd + i);
                    float32x4x4_t m4  = vld1q_f32_x4(mt + i);
                    m4.val[0] = vaddq_f32(m4.val[0], n4.val[0]);
                    m4.val[1] = vaddq_f32(m4.val[1], n4.val[1]);
                    m4.val[2] = vaddq_f32(m4.val[2], n4.val[2]);
                    m4.val[3] = vaddq_f32(m4.val[3], n4.val[3]);
                    float32x4x4_t hs4 = vld1q_f32_x4(res_hs + i);
                    m4.val[0] = vmulq_f32(m4.val[0], hs4.val[0]);
                    m4.val[1] = vmulq_f32(m4.val[1], hs4.val[1]);
                    m4.val[2] = vmulq_f32(m4.val[2], hs4.val[2]);
                    m4.val[3] = vmulq_f32(m4.val[3], hs4.val[3]);
                    float32x4x4_t x4  = vld1q_f32_x4(xt + i);
                    float32x4x4_t s4  = vld1q_f32_x4(res_s + i);
                    m4.val[0] = vfmaq_f32(m4.val[0], x4.val[0], s4.val[0]);
                    m4.val[1] = vfmaq_f32(m4.val[1], x4.val[1], s4.val[1]);
                    m4.val[2] = vfmaq_f32(m4.val[2], x4.val[2], s4.val[2]);
                    m4.val[3] = vfmaq_f32(m4.val[3], x4.val[3], s4.val[3]);
                    vst1q_f32_x4(xt + i, m4);
                }
                for (; i + 4 <= H; i += 4) {
                    float32x4_t mv = vaddq_f32(vld1q_f32(mt + i), vld1q_f32(nd + i));
                    float32x4_t v  = vfmaq_f32(vmulq_f32(mv, vld1q_f32(res_hs + i)),
                                               vld1q_f32(xt + i), vld1q_f32(res_s + i));
                    vst1q_f32(xt + i, v);
                }
            }
#endif
            if (res_b) {
                for (; i < H; i++) {
                    float mv = mt[i] + nd[i];
                    xt[i] = mv * res_hs[i] + xt[i] * res_s[i] + res_b[i];
                }
            } else {
                for (; i < H; i++) {
                    float mv = mt[i] + nd[i];
                    xt[i] = mv * res_hs[i] + xt[i] * res_s[i];
                }
            }
        }
    } else {
        for (int t = t0; t < t1; t++) {
            float * restrict xt       = c->x_buf + (size_t)t * (size_t)H;
            const float * restrict mt = c->moe_out + (size_t)t * (size_t)H;
            int i = 0;
#if defined(__aarch64__)
            if (res_b) {
                for (; i + 16 <= H; i += 16) {
                    float32x4x4_t m4  = vld1q_f32_x4(mt + i);
                    float32x4x4_t hs4 = vld1q_f32_x4(res_hs + i);
                    m4.val[0] = vmulq_f32(m4.val[0], hs4.val[0]);
                    m4.val[1] = vmulq_f32(m4.val[1], hs4.val[1]);
                    m4.val[2] = vmulq_f32(m4.val[2], hs4.val[2]);
                    m4.val[3] = vmulq_f32(m4.val[3], hs4.val[3]);
                    float32x4x4_t x4  = vld1q_f32_x4(xt + i);
                    float32x4x4_t s4  = vld1q_f32_x4(res_s + i);
                    m4.val[0] = vfmaq_f32(m4.val[0], x4.val[0], s4.val[0]);
                    m4.val[1] = vfmaq_f32(m4.val[1], x4.val[1], s4.val[1]);
                    m4.val[2] = vfmaq_f32(m4.val[2], x4.val[2], s4.val[2]);
                    m4.val[3] = vfmaq_f32(m4.val[3], x4.val[3], s4.val[3]);
                    float32x4x4_t b4  = vld1q_f32_x4(res_b + i);
                    m4.val[0] = vaddq_f32(m4.val[0], b4.val[0]);
                    m4.val[1] = vaddq_f32(m4.val[1], b4.val[1]);
                    m4.val[2] = vaddq_f32(m4.val[2], b4.val[2]);
                    m4.val[3] = vaddq_f32(m4.val[3], b4.val[3]);
                    vst1q_f32_x4(xt + i, m4);
                }
                for (; i + 4 <= H; i += 4) {
                    float32x4_t v = vfmaq_f32(vmulq_f32(vld1q_f32(mt + i), vld1q_f32(res_hs + i)),
                                              vld1q_f32(xt + i), vld1q_f32(res_s + i));
                    vst1q_f32(xt + i, vaddq_f32(v, vld1q_f32(res_b + i)));
                }
            } else {
                for (; i + 16 <= H; i += 16) {
                    float32x4x4_t m4  = vld1q_f32_x4(mt + i);
                    float32x4x4_t hs4 = vld1q_f32_x4(res_hs + i);
                    m4.val[0] = vmulq_f32(m4.val[0], hs4.val[0]);
                    m4.val[1] = vmulq_f32(m4.val[1], hs4.val[1]);
                    m4.val[2] = vmulq_f32(m4.val[2], hs4.val[2]);
                    m4.val[3] = vmulq_f32(m4.val[3], hs4.val[3]);
                    float32x4x4_t x4  = vld1q_f32_x4(xt + i);
                    float32x4x4_t s4  = vld1q_f32_x4(res_s + i);
                    m4.val[0] = vfmaq_f32(m4.val[0], x4.val[0], s4.val[0]);
                    m4.val[1] = vfmaq_f32(m4.val[1], x4.val[1], s4.val[1]);
                    m4.val[2] = vfmaq_f32(m4.val[2], x4.val[2], s4.val[2]);
                    m4.val[3] = vfmaq_f32(m4.val[3], x4.val[3], s4.val[3]);
                    vst1q_f32_x4(xt + i, m4);
                }
                for (; i + 4 <= H; i += 4) {
                    float32x4_t v = vfmaq_f32(vmulq_f32(vld1q_f32(mt + i), vld1q_f32(res_hs + i)),
                                              vld1q_f32(xt + i), vld1q_f32(res_s + i));
                    vst1q_f32(xt + i, v);
                }
            }
#endif
            if (res_b) {
                for (; i < H; i++) {
                    xt[i] = mt[i] * res_hs[i] + xt[i] * res_s[i] + res_b[i];
                }
            } else {
                for (; i < H; i++) {
                    xt[i] = mt[i] * res_hs[i] + xt[i] * res_s[i];
                }
            }
        }
    }
}

void tripi_v4_moe_merge_npu_delta_layer(TriPiV4Moe *m, int layer, int n, const float *npu_delta_va) {
    if (!m || !m->active || layer < 0 || layer >= m->spec.nl || n <= 0) return;
    const TriPiV4MoeLayer *L = &m->layers[layer];
    if (!L->ffn_res_hs || !L->ffn_res_s) {
        tripi_v4_moe_merge_npu_delta(m, n, npu_delta_va);
        return;
    }
    V4MergeLayerCtx c = {
        m->x_buf, m->moe_out, npu_delta_va,
        L->ffn_res_hs, L->ffn_res_s, L->ffn_res_b,
        n, m->spec.H
    };
    if (n > 1 && tripi_runtime_get_active_threads(m->rt) > 1) {
        tripi_v4_parallel(m->rt, v4_merge_npu_delta_layer_task, &c);
    } else {
        v4_merge_npu_delta_layer_task(0, 1, &c);
    }
}

typedef struct {
    float       *x_dst;
    const float *npu_delta;
    const float *cpu_moe;
    int          n_elems;
    int          g_fold;
} V4MergeFoldedCtx;

static void v4_merge_npu_folded_task(int tid, int nt, void *p) {
    V4MergeFoldedCtx *c = (V4MergeFoldedCtx *)p;
    int i0 = (((c->n_elems / 16) * tid) / nt) * 16;
    int i1 = (tid == nt - 1) ? c->n_elems : ((((c->n_elems / 16) * (tid + 1)) / nt) * 16);
    if (i0 >= i1) return;
    for (int g = 0; g < c->g_fold; g++) {
        const float *bank = c->npu_delta + (size_t)g * (size_t)c->n_elems;
        v4_moe_dc_civac_range(bank + i0, (size_t)(i1 - i0) * sizeof(float));
    }
    v4_moe_dsb_sy();
    float * restrict xd = c->x_dst;
    const float * restrict cm = c->cpu_moe;
    const float * restrict nd = c->npu_delta;
    const int n_elems = c->n_elems;
    const int g_fold  = c->g_fold;
    int i = i0;
#if defined(__aarch64__)
    for (; i + 16 <= i1; i += 16) {
        float32x4x4_t acc = vld1q_f32_x4(xd + i);
        float32x4x4_t cm4 = vld1q_f32_x4(cm + i);
        acc.val[0] = vaddq_f32(acc.val[0], cm4.val[0]);
        acc.val[1] = vaddq_f32(acc.val[1], cm4.val[1]);
        acc.val[2] = vaddq_f32(acc.val[2], cm4.val[2]);
        acc.val[3] = vaddq_f32(acc.val[3], cm4.val[3]);
        for (int g = 0; g < g_fold; g++) {
            float32x4x4_t n4 = vld1q_f32_x4(nd + (size_t)g * (size_t)n_elems + i);
            acc.val[0] = vaddq_f32(acc.val[0], n4.val[0]);
            acc.val[1] = vaddq_f32(acc.val[1], n4.val[1]);
            acc.val[2] = vaddq_f32(acc.val[2], n4.val[2]);
            acc.val[3] = vaddq_f32(acc.val[3], n4.val[3]);
        }
        vst1q_f32_x4(xd + i, acc);
    }
    for (; i + 4 <= i1; i += 4) {
        float32x4_t acc = vaddq_f32(vld1q_f32(xd + i), vld1q_f32(cm + i));
        for (int g = 0; g < g_fold; g++) {
            acc = vaddq_f32(acc, vld1q_f32(nd + (size_t)g * (size_t)n_elems + i));
        }
        vst1q_f32(xd + i, acc);
    }
#endif
    for (; i < i1; i++) {
        float acc = xd[i] + cm[i];
        for (int g = 0; g < g_fold; g++) acc += nd[(size_t)g * (size_t)n_elems + i];
        xd[i] = acc;
    }
}

void tripi_v4_moe_merge_npu_delta_folded(TriPiV4Moe *m, int n, int g_fold, const float *npu_delta_va) {
    if (!m || !m->active || n <= 0) return;
    if (!npu_delta_va || g_fold <= 1) {
        tripi_v4_moe_merge_npu_delta(m, n, npu_delta_va);
        return;
    }
    V4MergeFoldedCtx c = { m->x_buf, npu_delta_va, m->moe_out, n * m->spec.H, g_fold };
    if (c.n_elems >= 4096 && tripi_runtime_get_active_threads(m->rt) > 1) tripi_v4_parallel(m->rt, v4_merge_npu_folded_task, &c);
    else v4_merge_npu_folded_task(0, 1, &c);
}

void tripi_v4_moe_get_last_x(TriPiV4Moe *m, int n, float *out_x_raw, float *out_h_norm) {
    if (!m || !m->active || !m->x_buf) return;
    int eff_n = (m->last_chunk_n > 0 && (n <= 0 || n > m->last_chunk_n)) ? m->last_chunk_n : n;
    if (eff_n < 1) eff_n = 1;
    if (eff_n > m->max_pf) eff_n = m->max_pf;
    const TriPiV4MoeSpec *s = &m->spec;
    const float *xl = m->x_buf + (size_t)(eff_n - 1) * (size_t)s->H;
    if (out_x_raw)  memcpy(out_x_raw, xl, (size_t)s->H * sizeof(float));
    if (out_h_norm) v4_rmsnorm(xl, s->out_norm, s->H, s->eps, out_h_norm);
}

/* ============================================================================
 * Linear GDN + Full-Attn MHSP v1/v2 Hybrid-State Page Support (e.g. qwen35)
 * ============================================================================ */

int tripi_v4_moe_supports_mhsp(const TriPiV4Moe *m) {
    if (!m || !m->active || !m->layers || !m->k_cache || !m->v_cache ||
        !m->conv_state || !m->gdn_state) {
        return 0;
    }
    const TriPiV4MoeSpec *s = &m->spec;
    if (m->loopres_active || s->num_loops > 1 || v4_moe_nl_mem(m) != s->nl) return 0;
    if (m->kv_ring_cap != 0 || m->kv_window != 0 || m->kv_sinks != 0 ||
        m->swa_ring_cap != 0 || m->kv_phys_cap < s->tmax) {
        return 0;
    }
    if (m->mtp.active) return 0;
    if (s->nl <= 0 || s->tmax <= 0 || s->H <= 0 || s->NKV <= 0 || s->HD <= 0 || s->vocab <= 0) return 0;
    if (s->gdn_dconv < 1 || s->gdn_nk <= 0 || s->gdn_nv <= 0 || s->gdn_dk <= 0 || s->gdn_dv <= 0) return 0;
    if (m->kv_type != (int)TRIPI_Q4_MHSP_KV_TYPE_F16 &&
        m->kv_type != (int)TRIPI_Q4_MHSP_KV_TYPE_Q8_0) {
        return 0;
    }
    if (m->kv_type == (int)TRIPI_Q4_MHSP_KV_TYPE_Q8_0 && (s->HD % 32) != 0) return 0;

    uint32_t n_qsa = 0u, n_gdn = 0u;
    for (int l = 0; l < s->nl; l++) {
        if (m->layers[l].is_conv == 0) {
            if (m->layers[l].is_swa || !m->k_cache[l] || !m->v_cache[l]) return 0;
            n_qsa++;
        } else if (m->layers[l].is_conv == 2) {
            if (!m->conv_state[l] || !m->gdn_state[l]) return 0;
            n_gdn++;
        } else {
            return 0;
        }
    }
    return (n_qsa > 0u && n_gdn > 0u && n_qsa + n_gdn == (uint32_t)s->nl) ? 1 : 0;
}

static int v4_moe_mhsp_ensure_tok_hist(TriPiV4Moe *m, int need_cap) {
    if (!m || need_cap <= 0 || need_cap > m->spec.tmax) return -1;
    if (m->mhsp_tok_hist && m->mhsp_tok_cap >= need_cap) return 0;
    int new_cap = (m->mhsp_tok_cap > 0) ? m->mhsp_tok_cap : 512;
    while (new_cap < need_cap) {
        if (new_cap > m->spec.tmax / 2) {
            new_cap = m->spec.tmax;
            break;
        }
        new_cap *= 2;
    }
    if (new_cap > m->spec.tmax) new_cap = m->spec.tmax;
    if (new_cap < need_cap) new_cap = need_cap;
    int32_t *nb = (int32_t *)realloc(m->mhsp_tok_hist, (size_t)new_cap * sizeof(int32_t));
    if (!nb) return -1;
    for (int i = m->mhsp_tok_cap; i < new_cap; i++) nb[i] = -1;
    m->mhsp_tok_hist = nb;
    m->mhsp_tok_cap  = new_cap;
    return 0;
}

int tripi_v4_moe_mhsp_record_tokens(TriPiV4Moe *m, const int32_t *ids, int n, int pos0) {
    if (!m || !ids || n <= 0 || pos0 < 0 || !tripi_v4_moe_supports_mhsp(m)) return -1;
    if (pos0 > m->spec.tmax - n) {
        m->mhsp_n_pos      = 0;
        m->mhsp_has_embeds = 0;
        m->mhsp_has_mrope  = 0;
        return -1;
    }
    if (pos0 == 0) {
        m->mhsp_n_pos      = 0;
        m->mhsp_has_embeds = 0;
        m->mhsp_has_mrope  = 0;
    } else if (pos0 != m->mhsp_n_pos) {
        m->mhsp_n_pos      = 0;
        m->mhsp_has_embeds = 0;
        m->mhsp_has_mrope  = 0;
        return -1;
    }
    const int end_pos = pos0 + n;
    if (v4_moe_mhsp_ensure_tok_hist(m, end_pos) != 0) {
        m->mhsp_n_pos      = 0;
        m->mhsp_has_embeds = 0;
        m->mhsp_has_mrope  = 0;
        return -1;
    }
    memcpy(m->mhsp_tok_hist + pos0, ids, (size_t)n * sizeof(int32_t));
    m->mhsp_n_pos = end_pos;
    return 0;
}

static void v4_moe_mhsp_geom_from_spec(const TriPiV4Moe *m, TriPiQ4MhspGeometry *g) {
    const TriPiV4MoeSpec *s = &m->spec;
    memset(g, 0, sizeof(*g));
    uint32_t n_qsa = 0u, n_gdn = 0u;
    for (int l = 0; l < s->nl; l++) {
        if (m->layers[l].is_conv == 2) n_gdn++;
        else                           n_qsa++;
    }
    g->hidden     = (uint32_t)s->H;
    g->n_layers   = (uint32_t)s->nl;
    g->n_qsa      = n_qsa;
    g->n_gdn      = n_gdn;
    g->n_kv_heads = (uint32_t)s->NKV;
    g->head_dim   = (uint32_t)s->HD;
    g->idx_hd     = 0u;
    g->idx_kpool  = 0u;
    g->ple_index  = 0u;
    g->hc         = 1u;
    g->gdn_nk     = (uint32_t)s->gdn_nk;
    g->gdn_nv     = (uint32_t)s->gdn_nv;
    g->gdn_dk     = (uint32_t)s->gdn_dk;
    g->gdn_dv     = (uint32_t)s->gdn_dv;
    g->gdn_dconv  = (uint32_t)s->gdn_dconv;
    g->ple_conv_k = 1u;
    g->ple_ngram  = 0u;
    g->vocab      = (uint32_t)s->vocab;
    g->kv_type    = (uint8_t)m->kv_type;
    g->has_mtp    = 0u;
}

static uint8_t v4_moe_mhsp_layer_type(const TriPiV4Moe *m, int l) {
    return (m->layers[l].is_conv == 2) ? TRIPI_Q4_MHSP_LAYER_TYPE_GDN
                                       : TRIPI_Q4_MHSP_LAYER_TYPE_QSA;
}

static void v4_moe_mhsp_view_from_live(
    const TriPiV4Moe *m, TriPiQ4MhspView *v, TriPiQ4MhspLayer *layers,
    float *dummy_ple, float *zero_nextn, int32_t *tok_hist, int kv_cap, int n_pos
) {
    const TriPiV4MoeSpec *s = &m->spec;
    memset(v, 0, sizeof(*v));
    v4_moe_mhsp_geom_from_spec(m, &v->geom);
    v->n_pos        = (uint32_t)n_pos;
    v->tmax         = (uint32_t)s->tmax;
    v->mtp_pos      = (uint32_t)n_pos;
    v->kv_cap       = (uint32_t)kv_cap;
    v->n_rows       = (uint32_t)s->nl;
    v->layers       = layers;
    v->ple_conv     = dummy_ple;
    v->tok_hist     = tok_hist;
    v->last_h_nextn = zero_nextn;
    for (int l = 0; l < s->nl; l++) {
        TriPiQ4MhspLayer *L = &layers[l];
        memset(L, 0, sizeof(*L));
        L->layer_id    = (uint16_t)l;
        L->layer_type  = v4_moe_mhsp_layer_type(m, l);
        L->pool_stride = 1u;
        if (m->layers[l].is_conv == 0 && m->k_cache[l] && m->v_cache[l] && n_pos > 0) {
            L->presence |= TRIPI_Q4_MHSP_PRESENCE_KV;
            L->k_bytes   = m->k_cache[l];
            L->v_bytes   = m->v_cache[l];
        }
        if (m->layers[l].is_conv == 2) {
            if (m->conv_state[l]) {
                L->presence  |= TRIPI_Q4_MHSP_PRESENCE_CONV;
                L->conv_state = m->conv_state[l];
            }
            if (m->gdn_state[l]) {
                L->presence |= TRIPI_Q4_MHSP_PRESENCE_GDN;
                L->gdn_state = m->gdn_state[l];
            }
        }
    }
    if (tok_hist && n_pos > 0) {
        tripi_hybrid_prefix_token_sha256(tok_hist, (uint32_t)n_pos, v->prefix_token_sha256);
    }
}

static uint8_t v4_moe_mhsp_required_presence(const TriPiV4Moe *m, int l) {
    return (m->layers[l].is_conv == 2)
         ? (uint8_t)(TRIPI_Q4_MHSP_PRESENCE_CONV | TRIPI_Q4_MHSP_PRESENCE_GDN)
         : (uint8_t)TRIPI_Q4_MHSP_PRESENCE_KV;
}

static int v4_moe_mhsp_check_mrope_dim(
    const TriPiV4Moe *m, const TriPiHybridEnvelope *env, char *err, size_t err_cap
) {
    if (env->version != TRIPI_HYBRID_VERSION_V3) return 0;
    if ((env->mm_meta.mm_flags & (uint8_t)TRIPI_HYBRID_MM_FLAG_HAS_CANVAS_MROPE) == 0u) return 0;
    const int eff_rot = (m->spec.rope_dim > 0 && m->spec.rope_dim < m->spec.HD) ? m->spec.rope_dim : m->spec.HD;
    const int half    = eff_rot / 2;
    if (half <= 0 || half > 256) {
        if (err && err_cap > 0u) snprintf(err, err_cap, "v4_moe MHSP v3: model rotary dim unsupported for Canvas M-RoPE");
        return -1;
    }
    const int64_t sec_sum = (int64_t)env->mm_meta.mrope_sec[0] +
                            (int64_t)env->mm_meta.mrope_sec[1] +
                            (int64_t)env->mm_meta.mrope_sec[2];
    if (sec_sum > (int64_t)half) {
        if (err && err_cap > 0u) {
            snprintf(err, err_cap, "v4_moe MHSP v3: mrope_sec sum %lld exceeds rotary half %d",
                     (long long)sec_sum, half);
        }
        return -1;
    }
    return 0;
}

static void v4_moe_mhsp_fill_expect(
    const TriPiV4Moe *m,
    const uint8_t *model_fp, const uint8_t *tokenizer_fp, const uint8_t *adapter_fp_opt,
    uint8_t *types, uint8_t *pres, TriPiQ4MhspExpect *expect
) {
    memset(expect, 0, sizeof(*expect));
    v4_moe_mhsp_geom_from_spec(m, &expect->geom);
    expect->tmax = (uint32_t)m->spec.tmax;
    memcpy(expect->model_fingerprint, model_fp, TRIPI_SHA256_BYTES);
    memcpy(expect->tokenizer_fingerprint, tokenizer_fp, TRIPI_SHA256_BYTES);
    if (adapter_fp_opt) memcpy(expect->adapter_fingerprint, adapter_fp_opt, TRIPI_SHA256_BYTES);
    expect->check_adapter = 1;
    for (int l = 0; l < m->spec.nl; l++) {
        types[l] = v4_moe_mhsp_layer_type(m, l);
        pres[l]  = v4_moe_mhsp_required_presence(m, l);
    }
    expect->layer_types       = types;
    expect->expected_presence = pres;
    /* Always enforce mrope_sec (matching TriPiV4Q4): when no GGUF rope.dimension_sections
     * were configured, expected_mrope_sec remains {0,0,0} so HAS_CANVAS_MROPE v3 pages
     * fail closed on non-M-RoPE models. */
    expect->check_mrope_sec = 1;
    if (m->has_default_mrope_sec) {
        expect->expected_mrope_sec[0] = (uint16_t)m->default_mrope_sec[0];
        expect->expected_mrope_sec[1] = (uint16_t)m->default_mrope_sec[1];
        expect->expected_mrope_sec[2] = (uint16_t)m->default_mrope_sec[2];
    }
}

static int v4_moe_mhsp_check_live_mm_ext(
    const TriPiV4Moe *m, int n_pos, const TriPiHybridMmMeta *mm_ext, char *err, size_t err_cap
) {
    if (!mm_ext) {
        if (err && err_cap > 0u) snprintf(err, err_cap, "v4_moe MHSP v3: null multimodal extension metadata");
        return -1;
    }
    TriPiHybridMmMeta norm = *mm_ext;
    norm.present = true;
    if (tripi_hybrid_mhsp_v3_validate_mm_meta(&norm, (uint32_t)n_pos, (uint32_t)m->spec.tmax, err, err_cap) != 0) {
        return -1;
    }
    const int has_media = ((mm_ext->mm_flags & (uint8_t)TRIPI_HYBRID_MM_FLAG_HAS_MEDIA) != 0u);
    const int has_mrope = ((mm_ext->mm_flags & (uint8_t)TRIPI_HYBRID_MM_FLAG_HAS_CANVAS_MROPE) != 0u);
    if (has_media != (m->mhsp_has_embeds != 0)) {
        if (err && err_cap > 0u) {
            snprintf(err, err_cap,
                     has_media ? "v4_moe MHSP v3: HAS_MEDIA requested without recorded multimodal embeddings"
                               : "v4_moe MHSP v3: recorded multimodal embeddings require HAS_MEDIA flag");
        }
        return -1;
    }
    if (has_mrope != (m->mhsp_has_mrope != 0)) {
        if (err && err_cap > 0u) {
            snprintf(err, err_cap,
                     has_mrope ? "v4_moe MHSP v3: HAS_CANVAS_MROPE requested without M-RoPE prefill provenance"
                               : "v4_moe MHSP v3: recorded M-RoPE prefill requires HAS_CANVAS_MROPE flag");
        }
        return -1;
    }
    if (has_mrope) {
        if (!m->mrope_active) {
            if (err && err_cap > 0u) snprintf(err, err_cap, "v4_moe MHSP v3: HAS_CANVAS_MROPE requested but live M-RoPE is inactive");
            return -1;
        }
        if (!m->has_default_mrope_sec) {
            if (err && err_cap > 0u) snprintf(err, err_cap, "v4_moe MHSP v3: model has no configured M-RoPE sections");
            return -1;
        }
        if (m->mrope_delta != mm_ext->mrope_delta ||
            m->mrope_sec[0] != (int)mm_ext->mrope_sec[0] ||
            m->mrope_sec[1] != (int)mm_ext->mrope_sec[1] ||
            m->mrope_sec[2] != (int)mm_ext->mrope_sec[2] ||
            m->default_mrope_sec[0] != (int)mm_ext->mrope_sec[0] ||
            m->default_mrope_sec[1] != (int)mm_ext->mrope_sec[1] ||
            m->default_mrope_sec[2] != (int)mm_ext->mrope_sec[2]) {
            if (err && err_cap > 0u) snprintf(err, err_cap, "v4_moe MHSP v3: mm_ext M-RoPE parameters mismatch live engine state");
            return -1;
        }
        const int eff_rot = (m->spec.rope_dim > 0 && m->spec.rope_dim < m->spec.HD) ? m->spec.rope_dim : m->spec.HD;
        const int half    = eff_rot / 2;
        if (half <= 0 || half > 256 ||
            (int64_t)mm_ext->mrope_sec[0] + (int64_t)mm_ext->mrope_sec[1] + (int64_t)mm_ext->mrope_sec[2] > (int64_t)half) {
            if (err && err_cap > 0u) snprintf(err, err_cap, "v4_moe MHSP v3: mrope_sec exceeds model rotary half");
            return -1;
        }
    } else {
        if (m->mrope_active || m->mrope_delta != 0) {
            if (err && err_cap > 0u) snprintf(err, err_cap, "v4_moe MHSP v3: live M-RoPE is active but HAS_CANVAS_MROPE flag is 0");
            return -1;
        }
    }
    return 0;
}

size_t tripi_v4_moe_mhsp_size_ex(const TriPiV4Moe *m, int n_pos, TriPiHybridRecurrentQuant rq) {
    if (!tripi_v4_moe_supports_mhsp(m) || n_pos <= 0 || n_pos > m->spec.tmax) return 0u;
    if (m->mrope_active || m->mrope_delta != 0 || m->mhsp_has_embeds || m->mhsp_has_mrope) return 0u;
    if (!m->mhsp_tok_hist || m->mhsp_n_pos != n_pos || m->mhsp_tok_cap < n_pos) return 0u;
    const int nl = m->spec.nl;
    TriPiQ4MhspLayer *layers = (TriPiQ4MhspLayer *)calloc((size_t)nl, sizeof(TriPiQ4MhspLayer));
    float *zero_nextn = (float *)calloc((size_t)m->spec.H, sizeof(float));
    if (!layers || !zero_nextn) {
        free(layers);
        free(zero_nextn);
        return 0u;
    }
    float dummy_ple = 0.0f;
    const int eff_kv_cap = (m->kv_phys_cap < m->mhsp_tok_cap) ? m->kv_phys_cap : m->mhsp_tok_cap;
    TriPiQ4MhspView v;
    v4_moe_mhsp_view_from_live(m, &v, layers, &dummy_ple, zero_nextn,
                               m->mhsp_tok_hist, eff_kv_cap, n_pos);
    size_t need = tripi_q4_mhsp_size_ex(&v, rq, NULL, 0u);
    free(layers);
    free(zero_nextn);
    return need;
}

int tripi_v4_moe_mhsp_serialize_ex(
    const TriPiV4Moe *m, int n_pos, TriPiHybridRecurrentQuant rq,
    const uint8_t *model_fp, const uint8_t *tokenizer_fp,
    const uint8_t *adapter_fp_opt, const uint8_t *prefix_sha_opt,
    void *buf, size_t buf_cap, size_t *out_bytes,
    char *err, size_t err_cap
) {
    if (out_bytes) *out_bytes = 0u;
    if (err && err_cap > 0u) err[0] = '\0';
    if (!tripi_v4_moe_supports_mhsp(m) || !buf || !model_fp || !tokenizer_fp ||
        n_pos <= 0 || n_pos > m->spec.tmax || m->mrope_active || m->mrope_delta != 0 ||
        m->mhsp_has_embeds || m->mhsp_has_mrope) {
        if (err && err_cap > 0u) snprintf(err, err_cap, "v4_moe MHSP serialize: invalid argument or unsupported model");
        return -1;
    }
    if (!m->mhsp_tok_hist || m->mhsp_n_pos != n_pos || m->mhsp_tok_cap < n_pos) {
        if (err && err_cap > 0u) snprintf(err, err_cap, "v4_moe MHSP serialize: recorded prefix token history mismatch");
        return -2;
    }
    const int nl = m->spec.nl;
    TriPiQ4MhspLayer *layers = (TriPiQ4MhspLayer *)calloc((size_t)nl, sizeof(TriPiQ4MhspLayer));
    float *zero_nextn = (float *)calloc((size_t)m->spec.H, sizeof(float));
    if (!layers || !zero_nextn) {
        free(layers);
        free(zero_nextn);
        if (err && err_cap > 0u) snprintf(err, err_cap, "v4_moe MHSP serialize: out of memory");
        return -3;
    }
    float dummy_ple = 0.0f;
    const int eff_kv_cap = (m->kv_phys_cap < m->mhsp_tok_cap) ? m->kv_phys_cap : m->mhsp_tok_cap;
    TriPiQ4MhspView v;
    v4_moe_mhsp_view_from_live(m, &v, layers, &dummy_ple, zero_nextn,
                               m->mhsp_tok_hist, eff_kv_cap, n_pos);
    memcpy(v.model_fingerprint, model_fp, TRIPI_SHA256_BYTES);
    memcpy(v.tokenizer_fingerprint, tokenizer_fp, TRIPI_SHA256_BYTES);
    if (adapter_fp_opt) memcpy(v.adapter_fingerprint, adapter_fp_opt, TRIPI_SHA256_BYTES);
    if (prefix_sha_opt) memcpy(v.prefix_token_sha256, prefix_sha_opt, TRIPI_SHA256_BYTES);
    int rc = tripi_q4_mhsp_serialize_ex(&v, rq, (uint8_t *)buf, buf_cap, out_bytes, err, err_cap);
    free(layers);
    free(zero_nextn);
    return (rc == 0) ? 0 : -4;
}

size_t tripi_v4_moe_mhsp_size_v3(
    const TriPiV4Moe *m, int n_pos, TriPiHybridRecurrentQuant rq,
    const TriPiHybridMmMeta *mm_ext
) {
    if (!tripi_v4_moe_supports_mhsp(m) || n_pos <= 0 || n_pos > m->spec.tmax) return 0u;
    if (!m->mhsp_tok_hist || m->mhsp_n_pos != n_pos || m->mhsp_tok_cap < n_pos) return 0u;
    if (v4_moe_mhsp_check_live_mm_ext(m, n_pos, mm_ext, NULL, 0u) != 0) return 0u;
    const int nl = m->spec.nl;
    TriPiQ4MhspLayer *layers = (TriPiQ4MhspLayer *)calloc((size_t)nl, sizeof(TriPiQ4MhspLayer));
    float *zero_nextn = (float *)calloc((size_t)m->spec.H, sizeof(float));
    if (!layers || !zero_nextn) {
        free(layers);
        free(zero_nextn);
        return 0u;
    }
    float dummy_ple = 0.0f;
    const int eff_kv_cap = (m->kv_phys_cap < m->mhsp_tok_cap) ? m->kv_phys_cap : m->mhsp_tok_cap;
    TriPiQ4MhspView v;
    v4_moe_mhsp_view_from_live(m, &v, layers, &dummy_ple, zero_nextn,
                               m->mhsp_tok_hist, eff_kv_cap, n_pos);
    v.mm_ext         = *mm_ext;
    v.mm_ext.present = true;
    size_t need = tripi_q4_mhsp_size_ex(&v, rq, NULL, 0u);
    free(layers);
    free(zero_nextn);
    return need;
}

int tripi_v4_moe_mhsp_serialize_v3(
    const TriPiV4Moe *m, int n_pos, TriPiHybridRecurrentQuant rq,
    const TriPiHybridMmMeta *mm_ext,
    const uint8_t *model_fp, const uint8_t *tokenizer_fp,
    const uint8_t *adapter_fp_opt, const uint8_t *prefix_sha_opt,
    void *buf, size_t buf_cap, size_t *out_bytes,
    char *err, size_t err_cap
) {
    if (out_bytes) *out_bytes = 0u;
    if (err && err_cap > 0u) err[0] = '\0';
    if (!tripi_v4_moe_supports_mhsp(m) || !buf || !model_fp || !tokenizer_fp ||
        n_pos <= 0 || n_pos > m->spec.tmax) {
        if (err && err_cap > 0u) snprintf(err, err_cap, "v4_moe MHSP v3 serialize: invalid argument or unsupported model");
        return -1;
    }
    if (v4_moe_mhsp_check_live_mm_ext(m, n_pos, mm_ext, err, err_cap) != 0) return -1;
    if (!m->mhsp_tok_hist || m->mhsp_n_pos != n_pos || m->mhsp_tok_cap < n_pos) {
        if (err && err_cap > 0u) snprintf(err, err_cap, "v4_moe MHSP v3 serialize: recorded prefix token history mismatch");
        return -2;
    }
    const int nl = m->spec.nl;
    TriPiQ4MhspLayer *layers = (TriPiQ4MhspLayer *)calloc((size_t)nl, sizeof(TriPiQ4MhspLayer));
    float *zero_nextn = (float *)calloc((size_t)m->spec.H, sizeof(float));
    if (!layers || !zero_nextn) {
        free(layers);
        free(zero_nextn);
        if (err && err_cap > 0u) snprintf(err, err_cap, "v4_moe MHSP v3 serialize: out of memory");
        return -3;
    }
    float dummy_ple = 0.0f;
    const int eff_kv_cap = (m->kv_phys_cap < m->mhsp_tok_cap) ? m->kv_phys_cap : m->mhsp_tok_cap;
    TriPiQ4MhspView v;
    v4_moe_mhsp_view_from_live(m, &v, layers, &dummy_ple, zero_nextn,
                               m->mhsp_tok_hist, eff_kv_cap, n_pos);
    v.mm_ext         = *mm_ext;
    v.mm_ext.present = true;
    memcpy(v.model_fingerprint, model_fp, TRIPI_SHA256_BYTES);
    memcpy(v.tokenizer_fingerprint, tokenizer_fp, TRIPI_SHA256_BYTES);
    if (adapter_fp_opt) memcpy(v.adapter_fingerprint, adapter_fp_opt, TRIPI_SHA256_BYTES);
    if (prefix_sha_opt) memcpy(v.prefix_token_sha256, prefix_sha_opt, TRIPI_SHA256_BYTES);
    int rc = tripi_q4_mhsp_serialize_ex(&v, rq, (uint8_t *)buf, buf_cap, out_bytes, err, err_cap);
    free(layers);
    free(zero_nextn);
    return (rc == 0) ? 0 : -4;
}

int tripi_v4_moe_mhsp_validate(
    const TriPiV4Moe *m, const void *page, size_t len,
    const uint8_t *model_fp, const uint8_t *tokenizer_fp,
    const uint8_t *adapter_fp_opt, char *err, size_t err_cap
) {
    if (err && err_cap > 0u) err[0] = '\0';
    if (!page || !model_fp || !tokenizer_fp) {
        if (err && err_cap > 0u) snprintf(err, err_cap, "v4_moe MHSP validate: null argument");
        return -1;
    }
    if (!tripi_v4_moe_supports_mhsp(m)) {
        if (err && err_cap > 0u) snprintf(err, err_cap, "v4_moe model does not support MHSP hybrid pages");
        return -1;
    }
    TriPiHybridEnvelope env;
    if (tripi_hybrid_envelope_parse((const uint8_t *)page, len, &env, err, err_cap) != 0) {
        return -3;
    }
    if (env.family != TRIPI_HYBRID_FAMILY_QWEN4) {
        if (err && err_cap > 0u) snprintf(err, err_cap, "v4_moe MHSP validate: unexpected page magic");
        return -3;
    }
    if (v4_moe_mhsp_check_mrope_dim(m, &env, err, err_cap) != 0) {
        return -3;
    }
    const int nl = m->spec.nl;
    uint8_t *types = (uint8_t *)calloc((size_t)nl, 1u);
    uint8_t *pres  = (uint8_t *)calloc((size_t)nl, 1u);
    if (!types || !pres) {
        free(types);
        free(pres);
        if (err && err_cap > 0u) snprintf(err, err_cap, "out of memory validating MHSP page");
        return -2;
    }
    TriPiQ4MhspExpect expect;
    v4_moe_mhsp_fill_expect(m, model_fp, tokenizer_fp, adapter_fp_opt, types, pres, &expect);
    int rc = tripi_q4_mhsp_validate((const uint8_t *)page, len, &expect, err, err_cap);
    free(types);
    free(pres);
    return (rc == 0) ? 0 : -3;
}

static int v4_moe_mhsp_restore_common(
    TriPiV4Moe *m, const void *page, size_t len,
    const uint8_t *model_fp, const uint8_t *tokenizer_fp,
    const uint8_t *adapter_fp_opt,
    uint8_t *out_prefix_sha_opt, int *out_n_pos, int qsa_only,
    char *err, size_t err_cap
) {
    if (out_n_pos) *out_n_pos = 0;
    if (err && err_cap > 0u) err[0] = '\0';
    if (!page || !model_fp || !tokenizer_fp || !tripi_v4_moe_supports_mhsp(m)) {
        if (err && err_cap > 0u) snprintf(err, err_cap, "v4_moe MHSP restore: invalid argument or unsupported model");
        return -1;
    }

    /* Single-pass P2 restore: O(1) header pre-check before growing mhsp_tok_hist,
     * then ONE full-page parse + verify + restore inside tripi_q4_mhsp_restore*(). */
    const uint8_t *p = (const uint8_t *)page;
    TriPiHybridEnvelope env;
    if (tripi_hybrid_envelope_parse(p, len, &env, err, err_cap) != 0) {
        return -3;
    }
    if (env.family != TRIPI_HYBRID_FAMILY_QWEN4) {
        if (err && err_cap > 0u) snprintf(err, err_cap, "v4_moe MHSP restore: unexpected page magic");
        return -3;
    }
    if (!tripi_hybrid_ct_eq32(env.model_fingerprint, model_fp) ||
        !tripi_hybrid_ct_eq32(env.tokenizer_fingerprint, tokenizer_fp)) {
        if (err && err_cap > 0u) snprintf(err, err_cap, "v4_moe MHSP restore: fingerprint mismatch");
        return -3;
    }
    uint8_t zero_fp[TRIPI_SHA256_BYTES];
    memset(zero_fp, 0, sizeof(zero_fp));
    if (!tripi_hybrid_ct_eq32(env.adapter_fingerprint, adapter_fp_opt ? adapter_fp_opt : zero_fp)) {
        if (err && err_cap > 0u) snprintf(err, err_cap, "v4_moe MHSP restore: adapter fingerprint mismatch");
        return -3;
    }
    if (env.n_pos == 0u || env.n_pos > (uint32_t)m->spec.tmax || env.n_pos > (uint32_t)m->kv_phys_cap ||
        env.tmax != (uint32_t)m->spec.tmax) {
        if (err && err_cap > 0u) snprintf(err, err_cap, "v4_moe MHSP restore: n_pos/tmax out of bounds");
        return -3;
    }
    if (v4_moe_mhsp_check_mrope_dim(m, &env, err, err_cap) != 0) {
        return -3;
    }

    const int nl = m->spec.nl;
    TriPiQ4MhspLayer *layers = (TriPiQ4MhspLayer *)calloc((size_t)nl, sizeof(TriPiQ4MhspLayer));
    uint8_t *types = (uint8_t *)calloc((size_t)nl, 1u);
    uint8_t *pres  = (uint8_t *)calloc((size_t)nl, 1u);
    float *nextn_sink = (float *)calloc((size_t)m->spec.H, sizeof(float));
    if (!layers || !types || !pres || !nextn_sink) {
        free(layers); free(types); free(pres); free(nextn_sink);
        if (err && err_cap > 0u) snprintf(err, err_cap, "v4_moe MHSP restore: out of memory");
        return -2;
    }

    if (v4_moe_mhsp_ensure_tok_hist(m, (int)env.n_pos) != 0) {
        free(layers); free(types); free(pres); free(nextn_sink);
        if (err && err_cap > 0u) snprintf(err, err_cap, "v4_moe MHSP restore: out of memory preparing token history");
        return -4;
    }

    TriPiQ4MhspExpect expect;
    v4_moe_mhsp_fill_expect(m, model_fp, tokenizer_fp, adapter_fp_opt, types, pres, &expect);

    float dummy_ple = 0.0f;
    const int eff_kv_cap = (m->kv_phys_cap < m->mhsp_tok_cap) ? m->kv_phys_cap : m->mhsp_tok_cap;
    TriPiQ4MhspView v;
    v4_moe_mhsp_view_from_live(m, &v, layers, &dummy_ple, nextn_sink,
                               m->mhsp_tok_hist, eff_kv_cap, (int)env.n_pos);
    int rc = qsa_only
           ? tripi_q4_mhsp_restore_qsa_only(p, len, &expect, &v, err, err_cap)
           : tripi_q4_mhsp_restore(p, len, &expect, &v, err, err_cap);
    if (rc != 0) {
        free(layers); free(types); free(pres); free(nextn_sink);
        return -5;
    }

    if (v.mm_ext.present && (v.mm_ext.mm_flags & (uint8_t)TRIPI_HYBRID_MM_FLAG_HAS_CANVAS_MROPE) != 0u) {
        const int32_t sec_i32[3] = {
            (int32_t)v.mm_ext.mrope_sec[0],
            (int32_t)v.mm_ext.mrope_sec[1],
            (int32_t)v.mm_ext.mrope_sec[2]
        };
        if (tripi_v4_moe_set_mrope(m, NULL, 0, v.mm_ext.mrope_delta, sec_i32) != 0) {
            tripi_v4_moe_reset_kv(m);
            tripi_v4_moe_clear_mrope(m);
            if (err && err_cap > 0u) snprintf(err, err_cap, "v4_moe MHSP v3 restore: failed to activate delta-only M-RoPE");
            free(layers); free(types); free(pres); free(nextn_sink);
            return -5;
        }
    } else {
        tripi_v4_moe_clear_mrope(m);
    }

    m->mhsp_n_pos            = qsa_only ? 0 : (int)v.n_pos;
    m->mhsp_has_embeds       = (!qsa_only && v.mm_ext.present &&
                                (v.mm_ext.mm_flags & (uint8_t)TRIPI_HYBRID_MM_FLAG_HAS_MEDIA) != 0u)
                             ? 1 : 0;
    m->mhsp_has_mrope        = (!qsa_only && v.mm_ext.present &&
                                (v.mm_ext.mm_flags & (uint8_t)TRIPI_HYBRID_MM_FLAG_HAS_CANVAS_MROPE) != 0u)
                             ? 1 : 0;
    m->last_chunk_n          = 0;
    m->gdn_spec_active       = 0;
    m->gdn_spec_written      = 0;
    m->in_verify             = 0;
    m->spec_capture          = 0;
    m->next_verify_keep_rows = 0;
    m->spec_keep_rows        = 0;
    m->spec_exact_replay     = 0;
    v4_moe_kv_page_reset_state(m);
    if (out_prefix_sha_opt) memcpy(out_prefix_sha_opt, v.prefix_token_sha256, TRIPI_SHA256_BYTES);
    if (out_n_pos) *out_n_pos = (int)v.n_pos;
    free(layers); free(types); free(pres); free(nextn_sink);
    return 0;
}

int tripi_v4_moe_mhsp_restore(
    TriPiV4Moe *m, const void *page, size_t len,
    const uint8_t *model_fp, const uint8_t *tokenizer_fp,
    const uint8_t *adapter_fp_opt,
    uint8_t *out_prefix_sha_opt, int *out_n_pos,
    char *err, size_t err_cap
) {
    return v4_moe_mhsp_restore_common(m, page, len, model_fp, tokenizer_fp, adapter_fp_opt,
                                      out_prefix_sha_opt, out_n_pos, 0, err, err_cap);
}

int tripi_v4_moe_mhsp_restore_qsa_only(
    TriPiV4Moe *m, const void *page, size_t len,
    const uint8_t *model_fp, const uint8_t *tokenizer_fp,
    const uint8_t *adapter_fp_opt,
    uint8_t *out_prefix_sha_opt, int *out_n_pos,
    char *err, size_t err_cap
) {
    return v4_moe_mhsp_restore_common(m, page, len, model_fp, tokenizer_fp, adapter_fp_opt,
                                      out_prefix_sha_opt, out_n_pos, 1, err, err_cap);
}

/* ============================================================================
 * MongrelKV scope_id=8 generic_global capture / inject (Muse Glimmer CPU path)
 * ============================================================================ */

static void v4_moe_mkkv_set_err(char *err, size_t err_cap, const char *fmt, ...) {
    if (!err || err_cap == 0u || !fmt) return;
    va_list ap;
    va_start(ap, fmt);
    (void)vsnprintf(err, err_cap, fmt, ap);
    va_end(ap);
}

static int v4_moe_layer_is_global_kv(const TriPiV4Moe *m, int layer) {
    if (!m || layer < 0 || layer >= m->spec.nl) return 0;
    const int pl = v4_moe_phys_layer(m, layer);
    if (!v4_moe_layer_has_kv(m->layers[pl].is_conv)) return 0;
    return m->layers[pl].is_swa ? 0 : 1;
}

static int v4_moe_fill_is_swa(const TriPiV4Moe *m, uint8_t *is_swa, int own_lim) {
    if (!m || !is_swa || own_lim <= 0 || own_lim > (int)TRIPI_MKKV_MAX_LAYERS) return -1;
    for (int l = 0; l < own_lim; l++) {
        /* Non-KV mixers are treated as non-global so coverage only requires real global KV layers. */
        is_swa[l] = v4_moe_layer_is_global_kv(m, l) ? 0u : 1u;
    }
    return 0;
}

static int v4_moe_mkkv_fp_ok(const TriPiV4Moe *m, const char *model_fp, char *err, size_t err_cap) {
    if (!m || !m->mkkv_model_fp[0]) {
        v4_moe_mkkv_set_err(err, err_cap, "MKKV model fingerprint is not bound on the MoE handle");
        return -1;
    }
    if (!model_fp || !model_fp[0]) {
        v4_moe_mkkv_set_err(err, err_cap, "MKKV model fingerprint is required");
        return -1;
    }
    if (strcmp(m->mkkv_model_fp, model_fp) != 0) {
        v4_moe_mkkv_set_err(err, err_cap, "MKKV model fingerprint mismatch");
        return -1;
    }
    return 0;
}

static void v4_moe_mkkv_fail_reset(TriPiV4Moe *m) {
    if (m) tripi_v4_moe_reset_kv(m);
}

int tripi_v4_moe_set_mkkv_model_fp(TriPiV4Moe *m, const char *model_fp) {
    if (!m || !m->active) return -1;
    memset(m->mkkv_model_fp, 0, sizeof(m->mkkv_model_fp));
    if (!model_fp || !model_fp[0]) return 0;
    if (strlen(model_fp) >= sizeof(m->mkkv_model_fp)) return -1;
    memcpy(m->mkkv_model_fp, model_fp, strlen(model_fp) + 1u);
    return 0;
}

const char *tripi_v4_moe_mkkv_model_fp(const TriPiV4Moe *m) {
    return (m && m->mkkv_model_fp[0]) ? m->mkkv_model_fp : "";
}

int tripi_v4_moe_kv_min_pos(const TriPiV4Moe *m) {
    return (m && m->active) ? m->kv_min_pos : 0;
}

int tripi_v4_moe_seq_pos(const TriPiV4Moe *m) {
    return (m && m->active) ? m->kv_seq_pos : 0;
}

int tripi_v4_moe_capture_mkkv_v2(
    TriPiV4Moe *m, uint8_t scope_id, const uint8_t *layer_quants_v2, int32_t n_tokens,
    uint8_t **out_blob, size_t *out_len, char *err, size_t err_cap
) {
    if (out_blob) *out_blob = NULL;
    if (out_len) *out_len = 0u;
    if (!m || !m->active || !layer_quants_v2 || !out_blob || !out_len || n_tokens <= 0) {
        v4_moe_mkkv_set_err(err, err_cap, "invalid arguments to tripi_v4_moe_capture_mkkv_v2");
        return -1;
    }
    if (scope_id != (uint8_t)TRIPI_MKKV_SCOPE_GENERIC_GLOBAL) {
        v4_moe_mkkv_set_err(err, err_cap, "Muse MoE capture requires scope_id=8 generic_global");
        return -1;
    }
    if (!m->mkkv_model_fp[0]) {
        v4_moe_mkkv_set_err(err, err_cap, "MKKV capture requires a bound model fingerprint");
        return -1;
    }
    if (m->kv_type != 0) {
        v4_moe_mkkv_set_err(err, err_cap, "MKKV capture requires FP16 KV");
        return -1;
    }
    if (n_tokens > m->kv_seq_pos || n_tokens > m->spec.tmax) {
        v4_moe_mkkv_set_err(err, err_cap, "capture n_tokens=%d out of bounds (seq_pos=%d tmax=%d)",
                            n_tokens, m->kv_seq_pos, m->spec.tmax);
        return -1;
    }
    if (m->spec.nl <= 0 || m->spec.nl > (int)TRIPI_MKKV_MAX_LAYERS) {
        v4_moe_mkkv_set_err(err, err_cap, "capture layer count %d exceeds MKKV max", m->spec.nl);
        return -1;
    }

    uint16_t gen_ids[TRIPI_MKKV_MAX_LAYERS];
    uint16_t gen_hds[TRIPI_MKKV_MAX_LAYERS];
    uint16_t *kbufs[TRIPI_MKKV_MAX_LAYERS];
    uint16_t *vbufs[TRIPI_MKKV_MAX_LAYERS];
    const uint16_t *src_k[TRIPI_MKKV_MAX_LAYERS];
    const uint16_t *src_v[TRIPI_MKKV_MAX_LAYERS];
    memset(kbufs, 0, sizeof(kbufs));
    memset(vbufs, 0, sizeof(vbufs));
    size_t n_layers = 0u;
    const size_t kv_dim = (size_t)m->spec.NKV * (size_t)m->spec.HD;
    const size_t layer_elems = (size_t)n_tokens * kv_dim;

    for (int lid = 0; lid < m->spec.nl; lid++) {
        if (!v4_moe_layer_is_global_kv(m, lid)) continue;
        if (n_layers >= TRIPI_MKKV_MAX_LAYERS) {
            v4_moe_mkkv_set_err(err, err_cap, "capture generic_global exceeds max layers");
            goto capture_fail;
        }
        kbufs[n_layers] = (uint16_t *)malloc(layer_elems * sizeof(uint16_t));
        vbufs[n_layers] = (uint16_t *)malloc(layer_elems * sizeof(uint16_t));
        if (!kbufs[n_layers] || !vbufs[n_layers]) {
            v4_moe_mkkv_set_err(err, err_cap, "capture OOM reading layer %d", lid);
            goto capture_fail;
        }
        if (tripi_v4_moe_get_kv_f16_checked(m, lid, 0, n_tokens, kbufs[n_layers], vbufs[n_layers]) != 0) {
            v4_moe_mkkv_set_err(err, err_cap, "capture failed reading global layer %d KV", lid);
            goto capture_fail;
        }
        gen_ids[n_layers] = (uint16_t)lid;
        gen_hds[n_layers] = (uint16_t)m->spec.HD;
        src_k[n_layers] = kbufs[n_layers];
        src_v[n_layers] = vbufs[n_layers];
        n_layers++;
    }
    if (n_layers == 0u) {
        v4_moe_mkkv_set_err(err, err_cap, "capture generic_global found zero global KV layers");
        goto capture_fail;
    }

    int erc = tripi_mkkv_encode_v2_generic_global_from_f16_layers(
        gen_ids, gen_hds, n_layers, layer_quants_v2,
        (uint16_t)m->spec.NKV, (uint32_t)n_tokens,
        src_k, src_v, out_blob, out_len, err, err_cap);
    for (size_t i = 0; i < n_layers; i++) {
        free(kbufs[i]);
        free(vbufs[i]);
    }
    return erc;

capture_fail:
    for (size_t i = 0; i < TRIPI_MKKV_MAX_LAYERS; i++) {
        free(kbufs[i]);
        free(vbufs[i]);
    }
    return -1;
}

static int v4_moe_mkkv_write_layer_f16(
    TriPiV4Moe *m, int lid, int n_tokens, const uint16_t *k_f16, const uint16_t *v_f16,
    char *err, size_t err_cap
) {
    if (tripi_v4_moe_set_kv_f16_checked(m, lid, 0, n_tokens, k_f16, v_f16) != 0) {
        v4_moe_mkkv_set_err(err, err_cap, "MKKV failed writing global layer %d KV", lid);
        return -1;
    }
    return 0;
}

int tripi_v4_moe_inject_mkkv_v2_ex(
    TriPiV4Moe *m, const uint8_t *blob, size_t blob_len, int32_t pos_offset,
    int64_t captured_token_origin, const char *model_fp,
    TriPiV4MoeMkkvInjectStats *out_stats, char *err, size_t err_cap
) {
    if (out_stats) memset(out_stats, 0, sizeof(*out_stats));
    if (!m || !m->active || !blob || blob_len == 0u) {
        v4_moe_mkkv_set_err(err, err_cap, "invalid arguments to tripi_v4_moe_inject_mkkv_v2_ex");
        if (m) v4_moe_mkkv_fail_reset(m);
        return -1;
    }
    if (v4_moe_mkkv_fp_ok(m, model_fp, err, err_cap) != 0) {
        v4_moe_mkkv_fail_reset(m);
        return -1;
    }
    if (pos_offset != 0 || captured_token_origin != 0) {
        v4_moe_mkkv_set_err(err, err_cap, "Muse MoE MKKV Stage 1 requires pos_offset=0 and origin=0");
        v4_moe_mkkv_fail_reset(m);
        return -1;
    }

    TriPiMkkvParsed parsed;
    if (tripi_mkkv_parse(blob, blob_len, &parsed, err, err_cap) != 0) {
        v4_moe_mkkv_fail_reset(m);
        return -1;
    }
    if (parsed.scope_id != (uint8_t)TRIPI_MKKV_SCOPE_GENERIC_GLOBAL) {
        v4_moe_mkkv_set_err(err, err_cap, "Muse MoE inject requires scope_id=8 generic_global");
        v4_moe_mkkv_fail_reset(m);
        return -1;
    }
    if ((int)parsed.n_kv_heads != m->spec.NKV) {
        v4_moe_mkkv_set_err(err, err_cap, "MKKV n_kv_heads=%u != MoE NKV=%d",
                            (unsigned)parsed.n_kv_heads, m->spec.NKV);
        v4_moe_mkkv_fail_reset(m);
        return -1;
    }
    if (parsed.n_tokens == 0u || (int)parsed.n_tokens > m->spec.tmax) {
        v4_moe_mkkv_set_err(err, err_cap, "MKKV n_tokens=%u exceeds tmax=%d",
                            (unsigned)parsed.n_tokens, m->spec.tmax);
        v4_moe_mkkv_fail_reset(m);
        return -1;
    }
    if (tripi_mkkv_validate_numeric(&parsed, err, err_cap) != 0) {
        v4_moe_mkkv_fail_reset(m);
        return -1;
    }

    uint8_t is_swa[TRIPI_MKKV_MAX_LAYERS];
    memset(is_swa, 0, sizeof(is_swa));
    if (v4_moe_fill_is_swa(m, is_swa, m->spec.nl) != 0 ||
        tripi_mkkv_validate_global_coverage(&parsed, is_swa, m->spec.nl, err, err_cap) != 0) {
        v4_moe_mkkv_fail_reset(m);
        return -1;
    }
    for (uint16_t i = 0; i < parsed.n_layers; i++) {
        const TriPiMkkvLayerView *lv = &parsed.layers[i];
        if ((int)lv->head_dim != m->spec.HD) {
            v4_moe_mkkv_set_err(err, err_cap, "MKKV layer %u head_dim=%u mismatches MoE HD=%d",
                                (unsigned)lv->layer_id, (unsigned)lv->head_dim, m->spec.HD);
            v4_moe_mkkv_fail_reset(m);
            return -1;
        }
        if (!lv->is_global || !v4_moe_layer_is_global_kv(m, (int)lv->layer_id)) {
            v4_moe_mkkv_set_err(err, err_cap, "MKKV layer %u is not a global KV layer",
                                (unsigned)lv->layer_id);
            v4_moe_mkkv_fail_reset(m);
            return -1;
        }
    }

    const double t0 = v4_now_ms();
    tripi_v4_moe_reset_kv(m);

    const size_t layer_elems = (size_t)parsed.n_tokens * (size_t)m->spec.NKV * (size_t)m->spec.HD;
    uint16_t *k_tmp = (uint16_t *)malloc(layer_elems * sizeof(uint16_t));
    uint16_t *v_tmp = (uint16_t *)malloc(layer_elems * sizeof(uint16_t));
    if (!k_tmp || !v_tmp) {
        free(k_tmp);
        free(v_tmp);
        v4_moe_mkkv_set_err(err, err_cap, "MKKV inject OOM");
        v4_moe_mkkv_fail_reset(m);
        return -1;
    }

    const double eff_rope_theta = (isfinite((double)m->spec.rope_theta) && (double)m->spec.rope_theta > 1.0)
                                ? (double)m->spec.rope_theta : 10000.0;
    const double td0 = v4_now_ms();
    for (uint16_t i = 0; i < parsed.n_layers; i++) {
        const TriPiMkkvLayerView *lv = &parsed.layers[i];
        if (tripi_mkkv_dequant_layer_to_f16(lv, parsed.n_tokens, parsed.n_kv_heads,
                                            k_tmp, v_tmp, (int32_t)parsed.n_tokens, 0, 0,
                                            0, eff_rope_theta, err, err_cap) != 0) {
            free(k_tmp);
            free(v_tmp);
            v4_moe_mkkv_fail_reset(m);
            return -1;
        }
        if (v4_moe_mkkv_write_layer_f16(m, (int)lv->layer_id, (int)parsed.n_tokens,
                                        k_tmp, v_tmp, err, err_cap) != 0) {
            free(k_tmp);
            free(v_tmp);
            v4_moe_mkkv_fail_reset(m);
            return -1;
        }
    }
    const double td1 = v4_now_ms();
    free(k_tmp);
    free(v_tmp);

    m->kv_min_pos = (int)parsed.n_tokens;
    m->kv_seq_pos = (int)parsed.n_tokens;
    if (out_stats) {
        out_stats->injected_tokens = (int32_t)parsed.n_tokens;
        out_stats->n_layers_written = (int32_t)parsed.n_layers;
        out_stats->dequant_ms = td1 - td0;
        out_stats->inject_ms = v4_now_ms() - t0;
    }
    return 0;
}

int tripi_v4_moe_inject_mkkv_v2(
    TriPiV4Moe *m, const uint8_t *blob, size_t blob_len, int32_t pos_offset,
    const char *model_fp, TriPiV4MoeMkkvInjectStats *out_stats, char *err, size_t err_cap
) {
    return tripi_v4_moe_inject_mkkv_v2_ex(m, blob, blob_len, pos_offset, 0, model_fp,
                                         out_stats, err, err_cap);
}

int tripi_v4_moe_inject_mkkv_hydrated(
    TriPiV4Moe *m, const struct TriPiMkkvHydratedPage *hp, int32_t pos_offset,
    TriPiV4MoeMkkvInjectStats *out_stats, char *err, size_t err_cap
) {
    if (out_stats) memset(out_stats, 0, sizeof(*out_stats));
    if (!m || !m->active || !hp || hp->n_tokens == 0u || hp->n_layers == 0u ||
        hp->n_layers > TRIPI_MKKV_MAX_LAYERS) {
        v4_moe_mkkv_set_err(err, err_cap, "invalid arguments to tripi_v4_moe_inject_mkkv_hydrated");
        if (m) v4_moe_mkkv_fail_reset(m);
        return -1;
    }
    if (v4_moe_mkkv_fp_ok(m, hp->model_fp, err, err_cap) != 0) {
        v4_moe_mkkv_fail_reset(m);
        return -1;
    }
    if (pos_offset != 0 || hp->delta_pos != 0) {
        v4_moe_mkkv_set_err(err, err_cap, "Muse MoE hydrated inject requires pos_offset=0 and delta_pos=0");
        v4_moe_mkkv_fail_reset(m);
        return -1;
    }
    if (hp->scope_id != (uint8_t)TRIPI_MKKV_SCOPE_GENERIC_GLOBAL || hp->has_local) {
        v4_moe_mkkv_set_err(err, err_cap, "Muse MoE hydrated inject requires scope_id=8 generic_global");
        v4_moe_mkkv_fail_reset(m);
        return -1;
    }
    if ((int)hp->n_kv_heads != m->spec.NKV) {
        v4_moe_mkkv_set_err(err, err_cap, "MKKV hydrated n_kv_heads=%u != MoE NKV=%d",
                            (unsigned)hp->n_kv_heads, m->spec.NKV);
        v4_moe_mkkv_fail_reset(m);
        return -1;
    }
    if ((int)hp->n_tokens > m->spec.tmax) {
        v4_moe_mkkv_set_err(err, err_cap, "MKKV hydrated n_tokens=%u exceeds tmax=%d",
                            (unsigned)hp->n_tokens, m->spec.tmax);
        v4_moe_mkkv_fail_reset(m);
        return -1;
    }

    uint8_t is_swa[TRIPI_MKKV_MAX_LAYERS];
    memset(is_swa, 0, sizeof(is_swa));
    if (v4_moe_fill_is_swa(m, is_swa, m->spec.nl) != 0) {
        v4_moe_mkkv_set_err(err, err_cap, "MKKV hydrated failed building SWA schedule");
        v4_moe_mkkv_fail_reset(m);
        return -1;
    }
    bool covered[TRIPI_MKKV_MAX_LAYERS];
    memset(covered, 0, sizeof(covered));
    for (uint16_t i = 0; i < hp->n_layers; i++) {
        const TriPiMkkvHydratedLayer *hl = &hp->layers[i];
        int lid = (int)hl->layer_id;
        if (lid < 0 || lid >= m->spec.nl) {
            v4_moe_mkkv_set_err(err, err_cap, "MKKV hydrated layer %d out of range", lid);
            v4_moe_mkkv_fail_reset(m);
            return -1;
        }
        if (covered[lid]) {
            v4_moe_mkkv_set_err(err, err_cap, "MKKV hydrated duplicate layer %d", lid);
            v4_moe_mkkv_fail_reset(m);
            return -1;
        }
        if (!hl->is_global || is_swa[lid] != 0u) {
            v4_moe_mkkv_set_err(err, err_cap, "MKKV hydrated layer %d is not a global KV layer", lid);
            v4_moe_mkkv_fail_reset(m);
            return -1;
        }
        if ((int)hl->head_dim != m->spec.HD) {
            v4_moe_mkkv_set_err(err, err_cap, "MKKV hydrated layer %d head_dim mismatch", lid);
            v4_moe_mkkv_fail_reset(m);
            return -1;
        }
        size_t exp_bytes = (size_t)hp->n_tokens * (size_t)hp->n_kv_heads * (size_t)m->spec.HD * sizeof(uint16_t);
        if (!hl->k_f16 || !hl->v_f16 || hl->layer_bytes != exp_bytes) {
            v4_moe_mkkv_set_err(err, err_cap, "MKKV hydrated layer %d invalid FP16 slice", lid);
            v4_moe_mkkv_fail_reset(m);
            return -1;
        }
        covered[lid] = true;
    }
    for (int l = 0; l < m->spec.nl; l++) {
        if (is_swa[l] == 0u && !covered[l]) {
            v4_moe_mkkv_set_err(err, err_cap, "MKKV hydrated page omits required global layer %d", l);
            v4_moe_mkkv_fail_reset(m);
            return -1;
        }
    }

    const double t0 = v4_now_ms();
    tripi_v4_moe_reset_kv(m);
    for (uint16_t i = 0; i < hp->n_layers; i++) {
        const TriPiMkkvHydratedLayer *hl = &hp->layers[i];
        if (v4_moe_mkkv_write_layer_f16(m, (int)hl->layer_id, (int)hp->n_tokens,
                                        hl->k_f16, hl->v_f16, err, err_cap) != 0) {
            v4_moe_mkkv_fail_reset(m);
            return -1;
        }
    }
    m->kv_min_pos = (int)hp->n_tokens;
    m->kv_seq_pos = (int)hp->n_tokens;
    if (out_stats) {
        out_stats->injected_tokens = (int32_t)hp->n_tokens;
        out_stats->n_layers_written = (int32_t)hp->n_layers;
        out_stats->dequant_ms = 0.0;
        out_stats->inject_ms = v4_now_ms() - t0;
    }
    return 0;
}
