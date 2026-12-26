/*
 * tripi_v4_gptoss.c - Explicit Handle-Based OpenAI GPT-OSS (MXFP4 + SWA/Full +
 *                     Attn Sinks + YaRN + Biases + NVMe Streaming + Transition
 *                     Prefetch + LoRA + Eagle3 Tapped Feats) & Native Eagle3
 *                     1-Layer Speculative Drafter for libtripi_v4.
 *
 * Design & Safety Guarantees:
 *   - 100% explicit handle ownership (TriPiV4GptOss *, TriPiV4Eagle3 *)
 *   - ZERO global mutable state, ZERO TLS bindings, ZERO #define GO / #define E3
 *   - ZERO abort()/exit(), full dimension/bounds/overflow checks, 64B-aligned heap
 *   - Dual-platform: full ARMv9.2 NEON/FP16/MXFP4/USMMLA/SMMLA fast paths on
 *     __aarch64__ and exact portable C11 scalar fallbacks on x86_64 hosts.
 */
#define _GNU_SOURCE
#include "tripi_v4_internal.h"
#include "tripi_v4_families.h"
#include "tripi_v4_kernels.h"
#include "tripi_anon_kv.h"
#include "tripi_spec_moe_mask.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define V4_GO_MAX_NL      64
#define V4_GO_MAX_NE      256
#define V4_GO_MAX_TOPK    16
#define V4_GO_MAX_PF      512
#define V4_GO_RANK_MAX_M  64

_Static_assert(sizeof(TriPiV4TransitionEntry) == sizeof(TriPiStreamTransitionEntry),
               "TriPiV4TransitionEntry must match TriPiStreamTransitionEntry size");
_Static_assert(offsetof(TriPiV4TransitionEntry, expert_id) == offsetof(TriPiStreamTransitionEntry, expert_id),
               "TriPiV4TransitionEntry.expert_id offset mismatch");
_Static_assert(offsetof(TriPiV4TransitionEntry, prob_q15) == offsetof(TriPiStreamTransitionEntry, prob_q15),
               "TriPiV4TransitionEntry.prob_q15 offset mismatch");

struct TriPiV4GptOss {
    TriPiRuntime             *rt;
    TriPiV4ActBuf             abuf;         /* 64B-aligned activation buffer */
    TriPiV4FlashDecodeScratch fd;           /* per-handle Flash-Decode scratch */

    int                       active;
    TriPiV4GptOssSpec         spec;
    TriPiV4GptOssLayer       *layers;
    int                       q_dim, kv_dim, n_rep, half_d;
    float                    *rope_cos;     /* [tmax, HD/2] (pre-scaled by YaRN mscale) */
    float                    *rope_sin;     /* [tmax, HD/2] (pre-scaled by YaRN mscale) */
    uint16_t                 *k_cache;      /* [nl, tmax, kv_dim] IEEE-754 binary16 */
    uint16_t                 *v_cache;      /* [nl, tmax, kv_dim] IEEE-754 binary16 */
    size_t                    kv_map_bytes;

    /* Working buffers (up to V4_GO_MAX_PF tokens), 64B-aligned heap */
    float                    *x_buf;        /* [V4_GO_MAX_PF, H] */
    float                    *xn_buf;       /* [V4_GO_MAX_PF, H] */
    float                    *q_buf;        /* [V4_GO_MAX_PF, q_dim] */
    float                    *k_buf;        /* [V4_GO_MAX_PF, kv_dim] */
    float                    *v_buf;        /* [V4_GO_MAX_PF, kv_dim] */
    float                    *attn_buf;     /* [V4_GO_MAX_PF, q_dim] */
    float                    *o_buf;        /* [V4_GO_MAX_PF, H] */
    float                    *moe_out;      /* [V4_GO_MAX_PF, H] */
    float                    *exp_gate;     /* [V4_GO_MAX_PF, FF] */
    float                    *exp_up;       /* [V4_GO_MAX_PF, FF] */
    float                    *exp_in;       /* [V4_GO_MAX_PF, H] */
    float                    *exp_down;     /* [V4_GO_MAX_PF, H] */
    float                    *exp_tmp;      /* [V4_GO_MAX_TOPK, H] (M=1 deterministic rank accumulation) */
    float                    *rank_out;     /* [V4_GO_RANK_MAX_M * TOPK, H] (bit-exact M<=64 accumulation) */
    float                    *scores_buf;   /* [TRIPI_V4_MAX_THREADS, tmax] */
    float                    *tmp_h_buf;    /* [H] scratch for prefetch/trace/output RMSNorm */
    int32_t                  *tok_eids_buf; /* [V4_GO_MAX_PF * V4_GO_MAX_TOPK] */
    float                    *tok_ewts_buf; /* [V4_GO_MAX_PF * V4_GO_MAX_TOPK] */
    int32_t                  *pair_tok_buf; /* [V4_GO_MAX_PF * V4_GO_MAX_TOPK] */
    int32_t                  *pair_rnk_buf; /* [V4_GO_MAX_PF * V4_GO_MAX_TOPK] */
    float                    *pair_wt_buf;  /* [V4_GO_MAX_PF * V4_GO_MAX_TOPK] */

    /* Heap-owned per-layer CSR & transition scoring scratch (avoids fixed stack arrays) */
    int32_t                   exp_cnt[V4_GO_MAX_NE];
    int32_t                   exp_off[V4_GO_MAX_NE + 1];
    int32_t                   exp_cur[V4_GO_MAX_NE];
    int32_t                   active_exps[V4_GO_MAX_NE];
    uint32_t                  trans_score[V4_GO_MAX_NE];

    /* Eagle3 tapped hidden states [V4_GO_MAX_PF, 3 * H] */
    float                    *tap_buf;
    int                       last_n;

    /* Tiered NVMe stream store + early-router prefetch + Phase 0 tracer */
    TriPiStreamStore         *stream_store;
    TriPiStreamPolicy        *stream_policy;
    int                       prefetch_mode;   /* 0=off, 1=early-router, 2=markov, 3=combined, 4=trans_table */
    int                       prefill_bypass;  /* 1=bypass Tier B during M>32 prefill */
    int                       last_err;
    int                       in_verify;
    int                       spec_keep_rows;  /* 0 = disabled (GPT-OSS lacks non-KV snapshot/restore) */
    FILE                     *trace_fp;

    /* Online Markov transition table [nl-1][NE] -> last top-0 -> next top-K */
    int32_t                   markov_next[V4_GO_MAX_NL][V4_GO_MAX_NE][V4_GO_MAX_TOPK];
    uint8_t                   markov_valid[V4_GO_MAX_NL][V4_GO_MAX_NE];
    int32_t                   pred_eids[V4_GO_MAX_NL][V4_GO_MAX_TOPK * 2];
    int                       pred_cnt[V4_GO_MAX_NL];
    uint64_t                  pf_pred_total;
    uint64_t                  pf_pred_hits;
    uint64_t                  pf_actual_total;

    /* Optional persisted conditional transition table (prefetch_mode == 4) */
    TriPiV4TransitionEntry   *trans_table;     /* [(nl-1) * NE * trans_k] */
    int                       trans_nl;
    int                       trans_ne;
    int                       trans_k;
    uint16_t                  trans_min_prob_q15;

    TriPiV4LoraRuntime        lora;
};

struct TriPiV4Eagle3 {
    TriPiRuntime             *rt;
    TriPiV4ActBuf             abuf;         /* 64B-aligned activation buffer */
    TriPiV4FlashDecodeScratch fd;           /* per-handle Flash-Decode scratch */

    int                       active;
    TriPiV4Eagle3Spec         spec;
    int                       q_dim, kv_dim, half_d;
    float                    *rope_cos;     /* [tmax, HD/2] */
    float                    *rope_sin;     /* [tmax, HD/2] */
    uint16_t                 *k_cache;      /* [tmax, kv_dim] IEEE-754 binary16 */
    uint16_t                 *v_cache;      /* [tmax, kv_dim] IEEE-754 binary16 */
    size_t                    kv_map_bytes;
    float                    *cat_buf;      /* [V4_GO_MAX_PF, 2 * H] */
    float                    *q_buf;        /* [V4_GO_MAX_PF, q_dim] */
    float                    *k_buf;        /* [V4_GO_MAX_PF, kv_dim] */
    float                    *v_buf;        /* [V4_GO_MAX_PF, kv_dim] */
    float                    *attn_buf;     /* [V4_GO_MAX_PF, q_dim] */
    float                    *h_buf;        /* [V4_GO_MAX_PF, H] */
    float                    *ff_gate;      /* [V4_GO_MAX_PF, FF] */
    float                    *ff_up;        /* [V4_GO_MAX_PF, FF] */
    float                    *enc_tmp;      /* [V4_GO_MAX_PF, H_in_enc] */
    float                    *scores_buf;   /* [TRIPI_V4_MAX_THREADS, tmax] */
    float                    *e_tmp;        /* [H] */
    float                    *ffn_inp;      /* [H] */
    float                    *h_norm;       /* [H] */
};

/* ============================================================================
 * 1. Shared Math Helpers: YaRN RoPE, Bias Add, OpenAI SwiGLU, SWA+Sinks Attn
 * ============================================================================ */

/* Exact YaRN RoPE cos/sin table matching llama.cpp (ggml_rope_yarn_corr_dims + rope_yarn) */
static int v4_go_build_yarn_tables(
    int tmax, int HD, float freq_base, float factor, int orig_ctx,
    float beta_fast, float beta_slow, float attn_factor, float log_mul,
    float *cos_tab, float *sin_tab
) {
    const int half = HD / 2;
    if (tmax <= 0 || half <= 0 || !cos_tab || !sin_tab) return -1;
    if (!isfinite(freq_base) || freq_base <= 0.0f) return -1;
    const float freq_scale = (factor > 1.0f) ? (1.0f / factor) : 1.0f;
    const float ext_factor = (factor > 1.0f) ? 1.0f : 0.0f;

    float yarn_mscale = 1.0f;
    if (factor > 1.0f) {
        const float lf = logf(factor);
        yarn_mscale = 0.1f * lf + 1.0f;
        if (log_mul != 0.0f) {
            const float denom_m = 0.1f * log_mul * lf + 1.0f;
            if (denom_m != 0.0f) yarn_mscale /= denom_m;
        }
    }
    const float mscale = yarn_mscale * ((attn_factor > 0.0f) ? attn_factor : 1.0f);

    const float pi2 = 2.0f * 3.14159265358979323846f;
    float corr_start = 0.0f, corr_end = (float)(HD - 1);
    if (ext_factor != 0.0f && orig_ctx > 0 && freq_base != 1.0f &&
        beta_fast > 0.0f && beta_slow > 0.0f) {
        const float denom = 2.0f * logf(freq_base);
        float s = floorf((float)HD * logf((float)orig_ctx / (beta_fast * pi2)) / denom);
        float e = ceilf((float)HD * logf((float)orig_ctx / (beta_slow * pi2)) / denom);
        corr_start = (s < 0.0f) ? 0.0f : s;
        corr_end   = (e > (float)(HD - 1)) ? (float)(HD - 1) : e;
    }

    float *eff_freq = (float *)malloc((size_t)half * sizeof(float));
    if (!eff_freq) return -1;
    const float denom_ramp = (corr_end - corr_start > 0.001f) ? (corr_end - corr_start) : 0.001f;
    for (int j = 0; j < half; j++) {
        const float inv_freq = powf(freq_base, -2.0f * (float)j / (float)HD);
        float ef = freq_scale * inv_freq;
        if (ext_factor != 0.0f) {
            float y = ((float)j - corr_start) / denom_ramp;
            if (y < 0.0f) y = 0.0f;
            else if (y > 1.0f) y = 1.0f;
            const float ramp_mix = (1.0f - y) * ext_factor;
            ef = (freq_scale * (1.0f - ramp_mix) + ramp_mix) * inv_freq;
        }
        eff_freq[j] = ef;
    }

    for (int p = 0; p < tmax; p++) {
        float *cp = cos_tab + (size_t)p * (size_t)half;
        float *sp = sin_tab + (size_t)p * (size_t)half;
        const float fp = (float)p;
        for (int j = 0; j < half; j++) {
            const float th = fp * eff_freq[j];
            cp[j] = cosf(th) * mscale;
            sp[j] = sinf(th) * mscale;
        }
    }
    free(eff_freq);
    return 0;
}

/* Norm (interleaved pairs 2*j, 2*j+1) RoPE in-place on [n_heads, HD] (used by Eagle3).
 * Matches csrc/tripi_gptoss.inc:go_apply_norm_rope FMA contraction order bit-for-bit. */
static inline void v4_go_apply_norm_rope(
    float * restrict vec, int n_heads, int HD, int pos,
    const float * restrict cos_tab, const float * restrict sin_tab
) {
    const int half = HD / 2;
    const float *cp = cos_tab + (size_t)pos * (size_t)half;
    const float *sp = sin_tab + (size_t)pos * (size_t)half;
    for (int h = 0; h < n_heads; h++) {
        float *vh = vec + (size_t)h * (size_t)HD;
        for (int j = 0; j < half; j++) {
            const float x0 = vh[2 * j];
            const float x1 = vh[2 * j + 1];
            const float c = cp[j];
            const float s = sp[j];
            vh[2 * j]     = x0 * c - x1 * s;
            vh[2 * j + 1] = x0 * s + x1 * c;
        }
    }
}

/* NeoX (split-half j, j+half) RoPE in-place on [n_heads, HD] (used by GPT-OSS).
 * Matches csrc/tripi_gptoss.inc:go_apply_neox_rope FMA operand order bit-for-bit. */
static inline void v4_go_apply_neox_rope(
    float * restrict vec, int n_heads, int HD, int pos,
    const float * restrict cos_tab, const float * restrict sin_tab
) {
    const int half = HD / 2;
    const float *cp = cos_tab + (size_t)pos * (size_t)half;
    const float *sp = sin_tab + (size_t)pos * (size_t)half;
    for (int h = 0; h < n_heads; h++) {
        float *vh = vec + (size_t)h * (size_t)HD;
        int j = 0;
#if defined(__aarch64__)
        for (; j + 4 <= half; j += 4) {
            float32x4_t x0 = vld1q_f32(vh + j);
            float32x4_t x1 = vld1q_f32(vh + j + half);
            float32x4_t cv = vld1q_f32(cp + j);
            float32x4_t sv = vld1q_f32(sp + j);
            vst1q_f32(vh + j,        vfmsq_f32(vmulq_f32(x0, cv), x1, sv));
            vst1q_f32(vh + j + half, vfmaq_f32(vmulq_f32(x0, sv), x1, cv));
        }
#endif
        for (; j < half; j++) {
            const float x0 = vh[j];
            const float x1 = vh[j + half];
            const float c = cp[j];
            const float s = sp[j];
            vh[j]        = x0 * c - x1 * s;
            vh[j + half] = x0 * s + x1 * c;
        }
    }
}

static inline void v4_go_add_bias_rows(float * restrict y, const float * restrict b, int M, int N) {
    if (!b) return;
    for (int t = 0; t < M; t++) {
        v4_add_vec_f32(y + (size_t)t * (size_t)N, b, N);
    }
}

/* SWIGLU_OAI_MOE: alpha=1.702, limit=7.0, (x / (1 + exp(-1.702*x))) * (y + 1) */
static inline void v4_go_swiglu_oai_vec(
    const float *gate, const float * restrict gb,
    const float *up,   const float * restrict ub,
    float *dst, int n
) {
    int i = 0;
#if defined(__aarch64__)
    const float32x4_t vlim  = vdupq_n_f32(7.0f);
    const float32x4_t vnlim = vdupq_n_f32(-7.0f);
    const float32x4_t valph = vdupq_n_f32(-1.702f);
    const float32x4_t vone  = vdupq_n_f32(1.0f);
    for (; i + 4 <= n; i += 4) {
        float32x4_t g = vld1q_f32(gate + i);
        float32x4_t u = vld1q_f32(up + i);
        if (gb) g = vaddq_f32(g, vld1q_f32(gb + i));
        if (ub) u = vaddq_f32(u, vld1q_f32(ub + i));
        g = vminq_f32(g, vlim);
        u = vmaxq_f32(vnlim, vminq_f32(u, vlim));
        float32x4_t glu = vdivq_f32(g, vaddq_f32(vone, tripi_fast_exp_f32x4(vmulq_f32(valph, g))));
        vst1q_f32(dst + i, vmulq_f32(glu, vaddq_f32(u, vone)));
    }
#endif
    for (; i < n; i++) {
        float g = gate[i] + (gb ? gb[i] : 0.0f);
        float u = up[i]   + (ub ? ub[i] : 0.0f);
        if (g > 7.0f) g = 7.0f;
        if (u > 7.0f) u = 7.0f; else if (u < -7.0f) u = -7.0f;
        dst[i] = (g / (1.0f + expf(-1.702f * g))) * (u + 1.0f);
    }
}

typedef struct {
    const float *gate, *gb, *up, *ub;
    float       *dst;
    int          M, FF;
} V4GoSwiGluCtx;

static void v4_go_swiglu_oai_task(int tid, int nt, void *p) {
    V4GoSwiGluCtx *c = (V4GoSwiGluCtx *)p;
    for (int t = tid; t < c->M; t += nt) {
        v4_go_swiglu_oai_vec(
            c->gate + (size_t)t * (size_t)c->FF, c->gb,
            c->up   + (size_t)t * (size_t)c->FF, c->ub,
            c->dst  + (size_t)t * (size_t)c->FF, c->FF
        );
    }
}

/* Parallel GQA Attention with SWA + learned attn_sinks (used by GPT-OSS & Eagle3) */
typedef struct {
    const float    *q_buf;      /* [M, NH * HD] */
    const uint16_t *k_layer;    /* [tmax, NKV * HD] */
    const uint16_t *v_layer;    /* [tmax, NKV * HD] */
    const float    *sinks;      /* [NH] optional learned sink logits */
    float          *out_buf;    /* [M, NH * HD] */
    float          *scores_buf; /* [TRIPI_V4_MAX_THREADS, tmax] */
    int             M, pos0, NH, NKV, HD, tmax, is_swa, swa_win;
    float           scale;
} V4GoAttnCtx;

static void v4_go_attn_task(int tid, int nt, void *p) {
    V4GoAttnCtx *c = (V4GoAttnCtx *)p;
    if (tid < 0 || tid >= TRIPI_V4_MAX_THREADS || nt <= 0) return;
    const int NH = c->NH, HD = c->HD, kv_dim = c->NKV * HD, q_dim = NH * HD;
    const int n_rep = NH / c->NKV;
    const int total = c->M * NH;
    float *sc = c->scores_buf + (size_t)tid * (size_t)c->tmax;
    const float scale = c->scale;

    for (int idx = tid; idx < total; idx += nt) {
        const int t_idx = idx / NH;
        const int qh = idx % NH;
        const int kvh = qh / n_rep;
        const int qpos = c->pos0 + t_idx;
        int t0 = 0;
        if (c->is_swa && c->swa_win > 0 && qpos - c->swa_win + 1 > 0) {
            t0 = qpos - c->swa_win + 1;
        }
        const int t1 = qpos;
        const float *qh_p = c->q_buf + (size_t)t_idx * (size_t)q_dim + (size_t)qh * (size_t)HD;
        float mx = c->sinks ? c->sinks[qh] : -1e30f;

        for (int kp = t0; kp <= t1; kp++) {
            const uint16_t *kh_p = c->k_layer + (size_t)kp * (size_t)kv_dim + (size_t)kvh * (size_t)HD;
            float s = v4_dot_f32_f16(qh_p, kh_p, HD) * scale;
            sc[kp - t0] = s;
            if (s > mx) mx = s;
        }

        const int len = t1 - t0 + 1;
        float sum = c->sinks ? expf(c->sinks[qh] - mx) : 0.0f;
        int i = 0;
#if defined(__aarch64__)
        const float32x4_t vmx = vdupq_n_f32(mx);
        float32x4_t vsum = vdupq_n_f32(0.0f);
        for (; i + 4 <= len; i += 4) {
            float32x4_t ev = tripi_fast_exp_f32x4(vsubq_f32(vld1q_f32(sc + i), vmx));
            vst1q_f32(sc + i, ev);
            vsum = vaddq_f32(vsum, ev);
        }
        sum += vaddvq_f32(vsum);
#endif
        for (; i < len; i++) {
            float ev = expf(sc[i] - mx);
            sc[i] = ev;
            sum += ev;
        }
        const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;

        float *oh_p = c->out_buf + (size_t)t_idx * (size_t)q_dim + (size_t)qh * (size_t)HD;
        memset(oh_p, 0, (size_t)HD * sizeof(float));
        for (int kp = t0; kp <= t1; kp++) {
            const float w = sc[kp - t0] * inv;
            const uint16_t *vh_p = c->v_layer + (size_t)kp * (size_t)kv_dim + (size_t)kvh * (size_t)HD;
            v4_axpy_f32_f16(oh_p, vh_p, w, HD);
        }
    }
}

/* Router: logits = W_router @ h + b_router -> top-TOPK descending -> softmax(top-TOPK) */
static void v4_go_route_one(
    const float * restrict h, const float * restrict rw, const float * restrict rb,
    int H, int NE, int TOPK, int32_t *out_ids, float *out_wts
) {
    float top_v[V4_GO_MAX_TOPK];
    int32_t top_i[V4_GO_MAX_TOPK];
    for (int k = 0; k < TOPK; k++) { top_v[k] = -1e30f; top_i[k] = 0; }

    for (int e = 0; e < NE; e++) {
        const float *w = rw + (size_t)e * (size_t)H;
        int i = 0;
        float s = 0.0f;
#if defined(__aarch64__)
        float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
        for (; i + 8 <= H; i += 8) {
            a0 = vfmaq_f32(a0, vld1q_f32(w + i),     vld1q_f32(h + i));
            a1 = vfmaq_f32(a1, vld1q_f32(w + i + 4), vld1q_f32(h + i + 4));
        }
        s = vaddvq_f32(vaddq_f32(a0, a1));
#endif
        for (; i < H; i++) s += w[i] * h[i];
        float v = s + (rb ? rb[e] : 0.0f);

        if (v > top_v[TOPK - 1]) {
            int p = TOPK - 1;
            while (p > 0 && v > top_v[p - 1]) {
                top_v[p] = top_v[p - 1];
                top_i[p] = top_i[p - 1];
                p--;
            }
            top_v[p] = v;
            top_i[p] = e;
        }
    }

    /* LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX_WEIGHT: softmax over selected top-K logits */
    float mx = top_v[0];
    float sum = 0.0f;
    for (int k = 0; k < TOPK; k++) {
        float ev = expf(top_v[k] - mx);
        out_ids[k] = top_i[k];
        out_wts[k] = ev;
        sum += ev;
    }
    const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
    for (int k = 0; k < TOPK; k++) out_wts[k] *= inv;
}

/* Deterministic rank-ordered residual accumulation: x[i] += sum_{j=0..TOPK-1} ewts[j] * rows[j][i] */
static inline void v4_go_accum_rank_residual(
    float * restrict x, const float * restrict rows, const float * restrict ewts, int TOPK, int H
) {
    int i = 0;
#if defined(__aarch64__)
    for (; i + 4 <= H; i += 4) {
        float32x4_t acc = vld1q_f32(x + i);
        for (int j = 0; j < TOPK; j++) {
            acc = vfmaq_f32(acc, vdupq_n_f32(ewts[j]), vld1q_f32(rows + (size_t)j * (size_t)H + i));
        }
        vst1q_f32(x + i, acc);
    }
#endif
    for (; i < H; i++) {
        float acc = x[i];
        for (int j = 0; j < TOPK; j++) {
            acc = fmaf(ewts[j], rows[(size_t)j * (size_t)H + (size_t)i], acc);
        }
        x[i] = acc;
    }
}

/* ============================================================================
 * 2. GPT-OSS Expert Execution, NVMe Streaming Prefetch & Routing Tracer
 * ============================================================================ */

/* Compute 1 expert on 1 token: h -> gate/up -> swiglu_oai -> down + db -> out_h[H] */
static void v4_go_run_expert_one(
    TriPiV4GptOss *go, const TriPiV4GptOssLayer *L, int H, int FF,
    const uint8_t *wg, const uint8_t *wu, const uint8_t *wd,
    const float *bg, const float *bu, const float *bd,
    const float *h, float *out_h
) {
    v4_linear_batch(go->rt, &go->abuf, wg, L->tgate, FF, H, 1, h, go->exp_gate, FF);
    v4_linear_batch(go->rt, &go->abuf, wu, L->tup,   FF, H, 1, h, go->exp_up,   FF);
    v4_go_swiglu_oai_vec(go->exp_gate, bg, go->exp_up, bu, go->exp_gate, FF);
    v4_linear_batch(go->rt, &go->abuf, wd, L->tdown, H, FF, 1, go->exp_gate, out_h, H);
    if (bd) v4_add_vec_f32(out_h, bd, H);
}

/* Compute 1 expert over `cnt` grouped tokens: exp_in[cnt, H] -> exp_down[cnt, H] */
static void v4_go_run_expert_batch(
    TriPiV4GptOss *go, const TriPiV4GptOssLayer *L, int H, int FF, int cnt,
    const uint8_t *wg, const uint8_t *wu, const uint8_t *wd,
    const float *bg, const float *bu, const float *bd
) {
    v4_linear_batch(go->rt, &go->abuf, wg, L->tgate, FF, H, cnt, go->exp_in, go->exp_gate, FF);
    v4_linear_batch(go->rt, &go->abuf, wu, L->tup,   FF, H, cnt, go->exp_in, go->exp_up,   FF);
    V4GoSwiGluCtx sc = { go->exp_gate, bg, go->exp_up, bu, go->exp_gate, cnt, FF };
    if (cnt >= 4) tripi_v4_parallel(go->rt, v4_go_swiglu_oai_task, &sc);
    else          v4_go_swiglu_oai_task(0, 1, &sc);
    v4_linear_batch(go->rt, &go->abuf, wd, L->tdown, H, FF, cnt, go->exp_gate, go->exp_down, H);
    if (bd) v4_go_add_bias_rows(go->exp_down, bd, cnt, H);
}

static int v4_go_stream_is_resident_cb(const void *ctx, int layer, int expert) {
    return tripi_stream_is_resident((const TriPiStreamStore *)ctx, layer, expert);
}

static void v4_go_issue_next_layer_prefetch(
    TriPiV4GptOss *go, int l, const float *ffn_inp, const int32_t *cur_eids, int cur_k
) {
    if (!go->stream_store || go->prefetch_mode == 0 || l < 0 || l + 1 >= go->spec.nl) return;
    const TriPiV4GptOssSpec *s = &go->spec;
    const int nl_next = l + 1;

    if (go->stream_policy) {
        TriPiStreamStats ss;
        tripi_stream_get_stats(go->stream_store, &ss);
        tripi_stream_policy_sync_stats(go->stream_policy, &ss,
                                       tripi_stream_recent_io_stall_frac(go->stream_store));

        int32_t early_ids[V4_GO_MAX_TOPK];
        float   early_probs[V4_GO_MAX_TOPK];
        int     n_early = 0;
        if ((go->prefetch_mode == 1 || go->prefetch_mode == 3) && ffn_inp && go->tmp_h_buf) {
            float *tmp_n = go->tmp_h_buf;
            float wts[V4_GO_MAX_TOPK];
            const TriPiV4GptOssLayer *Ln = &go->layers[nl_next];
            v4_rmsnorm(ffn_inp, Ln->post_attn_norm, s->H, s->eps, tmp_n);
            v4_go_route_one(tmp_n, Ln->router_w, Ln->router_b, s->H, s->NE, s->TOPK, early_ids, wts);
            n_early = s->TOPK;
            for (int k = 0; k < n_early; k++) early_probs[k] = 0.78f;
        }

        TriPiPrefetchCandidate adm[TRIPI_STREAM_POLICY_MAX_LOOKAHEAD * V4_GO_MAX_TOPK];
        int n_adm = tripi_stream_policy_plan_lookahead_filtered(
            go->stream_policy, l, cur_eids, cur_k,
            n_early > 0 ? early_ids : NULL,
            n_early > 0 ? early_probs : NULL,
            n_early,
            v4_go_stream_is_resident_cb, go->stream_store,
            adm, (int)(sizeof(adm) / sizeof(adm[0]))
        );

        go->pred_cnt[nl_next] = 0;
        if (n_adm > 0) {
            for (int d = 1; d <= TRIPI_STREAM_POLICY_MAX_LOOKAHEAD && l + d < s->nl; d++) {
                int32_t tl = l + d;
                int32_t layer_ids[V4_GO_MAX_TOPK * 2];
                int n_l = 0;
                for (int i = 0; i < n_adm && n_l < V4_GO_MAX_TOPK * 2; i++) {
                    if (adm[i].target_layer == tl) layer_ids[n_l++] = adm[i].expert_id;
                }
                if (n_l > 0) {
                    if (d == 1) {
                        go->pred_cnt[nl_next] = n_l;
                        memcpy(go->pred_eids[nl_next], layer_ids, (size_t)n_l * sizeof(int32_t));
                    }
                    tripi_stream_prefetch(go->stream_store, tl, layer_ids, n_l, 1);
                }
            }
        }
        return;
    }

    int32_t preds[V4_GO_MAX_TOPK * 2];
    int np = 0;
    const int32_t cur_top0 = (cur_eids && cur_k > 0) ? cur_eids[0] : -1;

    if ((go->prefetch_mode == 1 || go->prefetch_mode == 3) && ffn_inp && go->tmp_h_buf) {
        float *tmp_n = go->tmp_h_buf;
        int32_t ids[V4_GO_MAX_TOPK];
        float   wts[V4_GO_MAX_TOPK];
        const TriPiV4GptOssLayer *Ln = &go->layers[nl_next];
        v4_rmsnorm(ffn_inp, Ln->post_attn_norm, s->H, s->eps, tmp_n);
        v4_go_route_one(tmp_n, Ln->router_w, Ln->router_b, s->H, s->NE, s->TOPK, ids, wts);
        for (int k = 0; k < s->TOPK && np < V4_GO_MAX_TOPK * 2; k++) preds[np++] = ids[k];
    }
    if ((go->prefetch_mode == 2 || go->prefetch_mode == 3) && cur_top0 >= 0 && cur_top0 < V4_GO_MAX_NE) {
        if (go->markov_valid[l][cur_top0]) {
            for (int k = 0; k < s->TOPK; k++) {
                int32_t e = go->markov_next[l][cur_top0][k];
                int dup = 0;
                for (int j = 0; j < np; j++) if (preds[j] == e) { dup = 1; break; }
                if (!dup && np < V4_GO_MAX_TOPK * 2) preds[np++] = e;
            }
        }
    }
    if (go->prefetch_mode == 4 && go->trans_table && l < go->trans_nl - 1 && cur_eids && cur_k > 0) {
        uint32_t *score = go->trans_score;
        memset(score, 0, (size_t)s->NE * sizeof(uint32_t));
        const int ne_tab = go->trans_ne;
        const int tk_tab = go->trans_k;
        const size_t layer_off = (size_t)l * (size_t)ne_tab * (size_t)tk_tab;
        for (int ci = 0; ci < cur_k; ci++) {
            int32_t pe = cur_eids[ci];
            if (pe < 0 || pe >= ne_tab) continue;
            const TriPiV4TransitionEntry *row = go->trans_table + layer_off + (size_t)pe * (size_t)tk_tab;
            for (int j = 0; j < tk_tab; j++) {
                uint16_t ne = row[j].expert_id;
                uint16_t pq = row[j].prob_q15;
                if (pq == 0 || (int)ne >= s->NE) continue;
                score[ne] += (uint32_t)pq;
            }
        }
        const uint32_t thr = (uint32_t)go->trans_min_prob_q15;
        for (int pick = 0; pick < s->TOPK && np < V4_GO_MAX_TOPK * 2; pick++) {
            int best_e = -1;
            uint32_t best_sc = thr;
            for (int e = 0; e < s->NE; e++) {
                if (score[e] >= best_sc && score[e] > 0) {
                    best_sc = score[e];
                    best_e = e;
                }
            }
            if (best_e < 0) break;
            preds[np++] = best_e;
            score[best_e] = 0;
        }
    }
    if (np > 0) {
        go->pred_cnt[nl_next] = np;
        memcpy(go->pred_eids[nl_next], preds, (size_t)np * sizeof(int32_t));
        tripi_stream_prefetch(go->stream_store, nl_next, preds, np, 1);
    } else {
        go->pred_cnt[nl_next] = 0;
    }
}

static void v4_go_record_prefetch_accuracy(TriPiV4GptOss *go, int l, const int32_t *actual, int K) {
    if (go->prefetch_mode == 0 || l <= 0 || l >= V4_GO_MAX_NL) return;
    const int np = go->pred_cnt[l];
    go->pf_actual_total += (uint64_t)K;
    if (np <= 0) return;
    go->pf_pred_total += (uint64_t)np;
    for (int i = 0; i < np; i++) {
        int32_t pe = go->pred_eids[l][i];
        for (int j = 0; j < K; j++) {
            if (actual[j] == pe) { go->pf_pred_hits++; break; }
        }
    }
    go->pred_cnt[l] = 0;
}

static void v4_go_trace_record(
    TriPiV4GptOss *go, int l, int pos, const int32_t *ids, const float *wts, int K,
    const float *ffn_inp, int is_decode
) {
    if (!go->trace_fp) return;
    int32_t hdr[5] = { 0x474F5452, l, pos, K, is_decode };
    int32_t pids[V4_GO_MAX_TOPK];
    float   pwts[V4_GO_MAX_TOPK];
    memset(pids, -1, sizeof(pids));
    if (l + 1 < go->spec.nl && ffn_inp && go->tmp_h_buf) {
        float *tmp_n = go->tmp_h_buf;
        const TriPiV4GptOssLayer *Ln = &go->layers[l + 1];
        v4_rmsnorm(ffn_inp, Ln->post_attn_norm, go->spec.H, go->spec.eps, tmp_n);
        v4_go_route_one(tmp_n, Ln->router_w, Ln->router_b, go->spec.H, go->spec.NE, K, pids, pwts);
    }
    (void)fwrite(hdr, sizeof(int32_t), 5, go->trace_fp);
    (void)fwrite(ids, sizeof(int32_t), (size_t)K, go->trace_fp);
    (void)fwrite(wts, sizeof(float),   (size_t)K, go->trace_fp);
    (void)fwrite(pids, sizeof(int32_t), (size_t)K, go->trace_fp);
}

/* ============================================================================
 * 3. GPT-OSS Core Forward Chunk (1 <= M <= V4_GO_MAX_PF)
 * ============================================================================ */

static void v4_go_forward_chunk(TriPiV4GptOss *go, const int32_t *ids, int M, int pos0) {
    const TriPiV4GptOssSpec *s = &go->spec;
    const int H = s->H, NH = s->NH, NKV = s->NKV, HD = s->HD;
    const int NE = s->NE, TOPK = s->TOPK, FF = s->FF;
    const int q_dim = go->q_dim, kv_dim = go->kv_dim;
    const size_t emb_rb = tripi_ggml_row_bytes(s->tok_embd_type, H);

    /* Embed tokens */
    for (int t = 0; t < M; t++) {
        tripi_dequant_row(s->tok_embd + (size_t)ids[t] * emb_rb, s->tok_embd_type, H,
                          go->x_buf + (size_t)t * (size_t)H);
    }

    int32_t prev_top0 = -1;

    for (int l = 0; l < s->nl; l++) {
        const TriPiV4GptOssLayer *L = &go->layers[l];

        /* Capture Eagle3 tapped layer inputs (e.g. tap_layers = [24, 30, 36]) */
        for (int ti = 0; ti < 3; ti++) {
            if (s->tap_layers[ti] == l && go->tap_buf) {
                for (int t = 0; t < M; t++) {
                    memcpy(go->tap_buf + ((size_t)t * 3u + (size_t)ti) * (size_t)H,
                           go->x_buf + (size_t)t * (size_t)H,
                           (size_t)H * sizeof(float));
                }
            }
        }

        /* 1. Attention RMSNorm */
        for (int t = 0; t < M; t++) {
            v4_rmsnorm(go->x_buf + (size_t)t * (size_t)H, L->attn_norm, H, s->eps,
                       go->xn_buf + (size_t)t * (size_t)H);
        }

        /* 2. Q, K, V projections + LoRA + biases */
        v4_linear_batch(go->rt, &go->abuf, L->wq, L->tq, q_dim,  H, M, go->xn_buf, go->q_buf, q_dim);
        v4_linear_batch(go->rt, &go->abuf, L->wk, L->tk, kv_dim, H, M, go->xn_buf, go->k_buf, kv_dim);
        v4_linear_batch(go->rt, &go->abuf, L->wv, L->tv, kv_dim, H, M, go->xn_buf, go->v_buf, kv_dim);
        v4_lora_rt_apply(go->rt, &go->abuf, &go->lora, l, TRIPI_LORA_Q, go->xn_buf, H, M, go->q_buf, q_dim);
        v4_lora_rt_apply(go->rt, &go->abuf, &go->lora, l, TRIPI_LORA_K, go->xn_buf, H, M, go->k_buf, kv_dim);
        v4_lora_rt_apply(go->rt, &go->abuf, &go->lora, l, TRIPI_LORA_V, go->xn_buf, H, M, go->v_buf, kv_dim);
        v4_lora_rt_apply_split3(go->rt, &go->abuf, &go->lora, l, TRIPI_LORA_QKV, go->xn_buf, H, M,
                                go->q_buf, q_dim, q_dim, go->k_buf, kv_dim, kv_dim, go->v_buf, kv_dim, kv_dim);
        v4_go_add_bias_rows(go->q_buf, L->bq, M, q_dim);
        v4_go_add_bias_rows(go->k_buf, L->bk, M, kv_dim);
        v4_go_add_bias_rows(go->v_buf, L->bv, M, kv_dim);

        /* 3. YaRN NeoX RoPE + write KV cache */
        uint16_t *kl = go->k_cache + (size_t)l * (size_t)s->tmax * (size_t)kv_dim;
        uint16_t *vl = go->v_cache + (size_t)l * (size_t)s->tmax * (size_t)kv_dim;
        for (int t = 0; t < M; t++) {
            const int p = pos0 + t;
            v4_go_apply_neox_rope(go->q_buf + (size_t)t * (size_t)q_dim,  NH,  HD, p, go->rope_cos, go->rope_sin);
            v4_go_apply_neox_rope(go->k_buf + (size_t)t * (size_t)kv_dim, NKV, HD, p, go->rope_cos, go->rope_sin);
            v4_f32_to_f16_vec(go->k_buf + (size_t)t * (size_t)kv_dim, kl + (size_t)p * (size_t)kv_dim, kv_dim);
            v4_f32_to_f16_vec(go->v_buf + (size_t)t * (size_t)kv_dim, vl + (size_t)p * (size_t)kv_dim, kv_dim);
        }

        /* 4. GQA Attention with SWA + learned attn_sinks */
        V4GoAttnCtx ac = {
            go->q_buf, kl, vl, L->attn_sinks, go->attn_buf, go->scores_buf,
            M, pos0, NH, NKV, HD, s->tmax, L->is_swa, s->swa_window,
            1.0f / sqrtf((float)HD)
        };
        tripi_v4_parallel(go->rt, v4_go_attn_task, &ac);

        /* 5. Output projection + LoRA + bias + residual -> ffn_inp (stored in x_buf) */
        v4_linear_batch(go->rt, &go->abuf, L->wo, L->to, H, q_dim, M, go->attn_buf, go->o_buf, H);
        v4_lora_rt_apply(go->rt, &go->abuf, &go->lora, l, TRIPI_LORA_O, go->attn_buf, q_dim, M, go->o_buf, H);
        v4_go_add_bias_rows(go->o_buf, L->bo, M, H);
        for (int t = 0; t < M; t++) {
            v4_add_vec_f32(go->x_buf + (size_t)t * (size_t)H, go->o_buf + (size_t)t * (size_t)H, H);
        }

        /* 6. Post-attention RMSNorm */
        for (int t = 0; t < M; t++) {
            v4_rmsnorm(go->x_buf + (size_t)t * (size_t)H, L->post_attn_norm, H, s->eps,
                       go->xn_buf + (size_t)t * (size_t)H);
        }

        /* 7. MoE FFN (Decode M=1 | Verify M=2..32 | Prefill M>32) */
        if (M == 1) {
            int32_t eids[V4_GO_MAX_TOPK];
            float   ewts[V4_GO_MAX_TOPK];
            v4_go_route_one(go->xn_buf, L->router_w, L->router_b, H, NE, TOPK, eids, ewts);

            if (go->stream_policy) {
                TriPiRouteEvent rev = { l, pos0, TOPK, 1, eids, ewts, 0 };
                tripi_stream_policy_observe_route(go->stream_policy, &rev);
            }

            if (l > 0 && prev_top0 >= 0 && prev_top0 < V4_GO_MAX_NE) {
                for (int k = 0; k < TOPK; k++) go->markov_next[l - 1][prev_top0][k] = eids[k];
                go->markov_valid[l - 1][prev_top0] = 1;
            }
            v4_go_record_prefetch_accuracy(go, l, eids, TOPK);
            if (go->trace_fp) v4_go_trace_record(go, l, pos0, eids, ewts, TOPK, go->x_buf, 1);

            if (go->stream_store) {
                TriPiExpertView views[V4_GO_MAX_TOPK];
                int n_hits = 0;
                (void)tripi_stream_expire_prefetch(go->stream_store, l, eids, TOPK);
                if (tripi_stream_begin_batch(go->stream_store, l, eids, TOPK, 0, views, &n_hits) != 0) {
                    go->last_err = -1;
                    return;
                }
                v4_go_issue_next_layer_prefetch(go, l, go->x_buf, eids, TOPK);

                uint8_t consumed[V4_GO_MAX_TOPK] = {0};
                int n_done = 0;
                for (int j = 0; j < TOPK; j++) {
                    if (views[j].was_hit) {
                        v4_go_run_expert_one(
                            go, L, H, FF, views[j].gate, views[j].up, views[j].down,
                            (const float *)views[j].gate_b,
                            (const float *)views[j].up_b,
                            (const float *)views[j].down_b,
                            go->xn_buf, go->exp_tmp + (size_t)j * (size_t)H
                        );
                        consumed[j] = 1;
                        n_done++;
                    }
                }
                while (n_done < TOPK) {
                    uint8_t rmask[V4_GO_MAX_TOPK] = {0};
                    int n_ready = 0;
                    int wrc = tripi_stream_wait_ready(go->stream_store, views, consumed, TOPK, rmask, &n_ready);
                    if (wrc < 0) {
                        (void)tripi_stream_wait_batch(go->stream_store, views, TOPK);
                        tripi_stream_release_batch(go->stream_store, views, TOPK);
                        go->last_err = -2;
                        return;
                    }
                    if (wrc > 0 || n_ready <= 0) break;
                    for (int j = 0; j < TOPK; j++) {
                        if (!rmask[j]) continue;
                        v4_go_run_expert_one(
                            go, L, H, FF, views[j].gate, views[j].up, views[j].down,
                            (const float *)views[j].gate_b,
                            (const float *)views[j].up_b,
                            (const float *)views[j].down_b,
                            go->xn_buf, go->exp_tmp + (size_t)j * (size_t)H
                        );
                        consumed[j] = 1;
                        n_done++;
                    }
                }
                tripi_stream_release_batch(go->stream_store, views, TOPK);

                v4_go_accum_rank_residual(go->x_buf, go->exp_tmp, ewts, TOPK, H);
            } else {
                if (!L->wgate_exps || !L->wup_exps || !L->wdown_exps) {
                    go->last_err = -8;
                    return;
                }
                for (int j = 0; j < TOPK; j++) {
                    int e = eids[j];
                    v4_go_run_expert_one(
                        go, L, H, FF,
                        L->wgate_exps + (size_t)e * L->gate_stride,
                        L->wup_exps   + (size_t)e * L->up_stride,
                        L->wdown_exps + (size_t)e * L->down_stride,
                        L->bgate_exps ? L->bgate_exps + (size_t)e * (size_t)FF : NULL,
                        L->bup_exps   ? L->bup_exps   + (size_t)e * (size_t)FF : NULL,
                        L->bdown_exps ? L->bdown_exps + (size_t)e * (size_t)H  : NULL,
                        go->xn_buf, go->exp_tmp + (size_t)j * (size_t)H
                    );
                }
                v4_go_accum_rank_residual(go->x_buf, go->exp_tmp, ewts, TOPK, H);
            }
            prev_top0 = eids[0];
        } else {
            /* M >= 2: Expert-major grouped execution (Verify M=2..32 OR Wave-Streaming Prefill M>32) */
            int32_t *tok_eids = go->tok_eids_buf;
            float   *tok_ewts = go->tok_ewts_buf;
            int32_t *exp_cnt  = go->exp_cnt;
            int32_t *exp_off  = go->exp_off;
            memset(exp_cnt, 0, (size_t)NE * sizeof(int32_t));

            for (int t = 0; t < M; t++) {
                v4_go_route_one(go->xn_buf + (size_t)t * (size_t)H, L->router_w, L->router_b, H, NE, TOPK,
                                tok_eids + (size_t)t * V4_GO_MAX_TOPK, tok_ewts + (size_t)t * V4_GO_MAX_TOPK);
            }
            if (go->in_verify && go->spec_keep_rows >= 2 && go->spec_keep_rows < M) {
                (void)tripi_spec_moe_mask_tail_strided(M, TOPK, V4_GO_MAX_TOPK, go->spec_keep_rows,
                                                       tok_eids, tok_ewts);
            }
            for (int t = 0; t < M; t++) {
                const int32_t *te = tok_eids + (size_t)t * V4_GO_MAX_TOPK;
                const float   *tw = tok_ewts + (size_t)t * V4_GO_MAX_TOPK;
                for (int k = 0; k < TOPK; k++) exp_cnt[te[k]]++;
                if (go->trace_fp) v4_go_trace_record(go, l, pos0 + t, te, tw, TOPK,
                                                     go->x_buf + (size_t)t * (size_t)H, 0);
            }

            /* Build CSR list of (token, rank, weight) per expert */
            int32_t *active_exps = go->active_exps;
            int n_active = 0;
            int total_pairs = 0;
            for (int e = 0; e < NE; e++) {
                exp_off[e] = total_pairs;
                if (exp_cnt[e] > 0) active_exps[n_active++] = e;
                total_pairs += exp_cnt[e];
            }
            exp_off[NE] = total_pairs;

            int32_t *pair_tok = go->pair_tok_buf;
            int32_t *pair_rnk = go->pair_rnk_buf;
            float   *pair_wt  = go->pair_wt_buf;
            int32_t *exp_cur  = go->exp_cur;
            memcpy(exp_cur, exp_off, (size_t)NE * sizeof(int32_t));
            for (int t = 0; t < M; t++) {
                const int32_t *te = tok_eids + (size_t)t * V4_GO_MAX_TOPK;
                const float   *tw = tok_ewts + (size_t)t * V4_GO_MAX_TOPK;
                for (int k = 0; k < TOPK; k++) {
                    int e = te[k];
                    int p = exp_cur[e]++;
                    pair_tok[p] = t;
                    pair_rnk[p] = k;
                    pair_wt[p]  = tw[k];
                }
            }

            const int use_rank = (M <= V4_GO_RANK_MAX_M && go->rank_out != NULL);
            if (!use_rank) memset(go->moe_out, 0, (size_t)M * (size_t)H * sizeof(float));

            if (go->stream_store) {
                const int is_prefill = (M > 32);
                const int bypass = is_prefill ? go->prefill_bypass : 0;
                const int wave_sz = is_prefill ? 4 : 32;

                if (is_prefill && n_active > wave_sz) {
                    /* Double-buffered wave-streaming prefill */
                    TriPiExpertView wviews[2][8];
                    int wcnt[2] = {0, 0};
                    int whits[2] = {0, 0};
                    int wstart[2] = {0, 0};
                    int cur_b = 0;

                    wcnt[0] = (n_active < wave_sz) ? n_active : wave_sz;
                    wstart[0] = 0;
                    if (tripi_stream_begin_batch(go->stream_store, l, active_exps, wcnt[0],
                                                 bypass, wviews[0], &whits[0]) != 0) {
                        go->last_err = -3;
                        return;
                    }

                    for (int base = 0; base < n_active; base += wave_sz) {
                        const int nxt_b = cur_b ^ 1;
                        const int nxt_base = base + wave_sz;
                        const int has_nxt = (nxt_base < n_active);
                        if (has_nxt) {
                            wcnt[nxt_b] = (n_active - nxt_base < wave_sz) ? (n_active - nxt_base) : wave_sz;
                            wstart[nxt_b] = nxt_base;
                            if (tripi_stream_begin_batch(go->stream_store, l, active_exps + nxt_base, wcnt[nxt_b],
                                                         bypass, wviews[nxt_b], &whits[nxt_b]) != 0) {
                                (void)tripi_stream_wait_batch(go->stream_store, wviews[cur_b], wcnt[cur_b]);
                                tripi_stream_release_batch(go->stream_store, wviews[cur_b], wcnt[cur_b]);
                                go->last_err = -4;
                                return;
                            }
                        }

                        for (int pass = 0; pass < 2; pass++) {
                            if (pass == 1 && whits[cur_b] < wcnt[cur_b]) {
                                if (tripi_stream_wait_batch(go->stream_store, wviews[cur_b], wcnt[cur_b]) != 0) {
                                    tripi_stream_release_batch(go->stream_store, wviews[cur_b], wcnt[cur_b]);
                                    if (has_nxt) {
                                        (void)tripi_stream_wait_batch(go->stream_store, wviews[nxt_b], wcnt[nxt_b]);
                                        tripi_stream_release_batch(go->stream_store, wviews[nxt_b], wcnt[nxt_b]);
                                    }
                                    go->last_err = -5;
                                    return;
                                }
                            }
                            for (int j = 0; j < wcnt[cur_b]; j++) {
                                const int want_hit = (pass == 0);
                                if ((wviews[cur_b][j].was_hit != 0) != want_hit) continue;
                                const int e = active_exps[wstart[cur_b] + j];
                                const int o0 = exp_off[e], cnt = exp_cnt[e];
                                for (int c = 0; c < cnt; c++) {
                                    memcpy(go->exp_in + (size_t)c * (size_t)H,
                                           go->xn_buf + (size_t)pair_tok[o0 + c] * (size_t)H,
                                           (size_t)H * sizeof(float));
                                }
                                v4_go_run_expert_batch(
                                    go, L, H, FF, cnt,
                                    wviews[cur_b][j].gate, wviews[cur_b][j].up, wviews[cur_b][j].down,
                                    (const float *)wviews[cur_b][j].gate_b,
                                    (const float *)wviews[cur_b][j].up_b,
                                    (const float *)wviews[cur_b][j].down_b
                                );
                                for (int c = 0; c < cnt; c++) {
                                    const int tk = pair_tok[o0 + c];
                                    const float *src = go->exp_down + (size_t)c * (size_t)H;
                                    if (use_rank) {
                                        float *dst = go->rank_out + ((size_t)tk * (size_t)TOPK + (size_t)pair_rnk[o0 + c]) * (size_t)H;
                                        memcpy(dst, src, (size_t)H * sizeof(float));
                                    } else {
                                        float *dst = go->moe_out + (size_t)tk * (size_t)H;
                                        v4_add_vec_scaled_f32(dst, src, H, pair_wt[o0 + c]);
                                    }
                                }
                            }
                        }
                        tripi_stream_release_batch(go->stream_store, wviews[cur_b], wcnt[cur_b]);
                        cur_b = nxt_b;
                    }
                } else {
                    /* Batched union fetch (speculative verify M=2..32 or small active set) */
                    for (int base = 0; base < n_active; base += wave_sz) {
                        const int cnt_w = (n_active - base < wave_sz) ? (n_active - base) : wave_sz;
                        TriPiExpertView views[32];
                        int n_hits = 0;
                        if (tripi_stream_begin_batch(go->stream_store, l, active_exps + base, cnt_w,
                                                     bypass, views, &n_hits) != 0) {
                            go->last_err = -6;
                            return;
                        }
                        if (!is_prefill && base + cnt_w >= n_active) {
                            v4_go_issue_next_layer_prefetch(go, l, go->x_buf + (size_t)(M - 1) * (size_t)H,
                                                            tok_eids + (size_t)(M - 1) * V4_GO_MAX_TOPK, TOPK);
                        }
                        for (int pass = 0; pass < 2; pass++) {
                            if (pass == 1 && n_hits < cnt_w) {
                                if (tripi_stream_wait_batch(go->stream_store, views, cnt_w) != 0) {
                                    tripi_stream_release_batch(go->stream_store, views, cnt_w);
                                    go->last_err = -7;
                                    return;
                                }
                            }
                            for (int j = 0; j < cnt_w; j++) {
                                const int want_hit = (pass == 0);
                                if ((views[j].was_hit != 0) != want_hit) continue;
                                const int e = active_exps[base + j];
                                const int o0 = exp_off[e], cnt = exp_cnt[e];
                                for (int c = 0; c < cnt; c++) {
                                    memcpy(go->exp_in + (size_t)c * (size_t)H,
                                           go->xn_buf + (size_t)pair_tok[o0 + c] * (size_t)H,
                                           (size_t)H * sizeof(float));
                                }
                                v4_go_run_expert_batch(
                                    go, L, H, FF, cnt,
                                    views[j].gate, views[j].up, views[j].down,
                                    (const float *)views[j].gate_b,
                                    (const float *)views[j].up_b,
                                    (const float *)views[j].down_b
                                );
                                for (int c = 0; c < cnt; c++) {
                                    const int tk = pair_tok[o0 + c];
                                    const float *src = go->exp_down + (size_t)c * (size_t)H;
                                    if (use_rank) {
                                        float *dst = go->rank_out + ((size_t)tk * (size_t)TOPK + (size_t)pair_rnk[o0 + c]) * (size_t)H;
                                        memcpy(dst, src, (size_t)H * sizeof(float));
                                    } else {
                                        float *dst = go->moe_out + (size_t)tk * (size_t)H;
                                        v4_add_vec_scaled_f32(dst, src, H, pair_wt[o0 + c]);
                                    }
                                }
                            }
                        }
                        tripi_stream_release_batch(go->stream_store, views, cnt_w);
                    }
                }
            } else {
                /* Resident expert-major batch */
                if (!L->wgate_exps || !L->wup_exps || !L->wdown_exps) {
                    go->last_err = -8;
                    return;
                }
                for (int a = 0; a < n_active; a++) {
                    const int e = active_exps[a];
                    const int o0 = exp_off[e], cnt = exp_cnt[e];
                    for (int c = 0; c < cnt; c++) {
                        memcpy(go->exp_in + (size_t)c * (size_t)H,
                               go->xn_buf + (size_t)pair_tok[o0 + c] * (size_t)H,
                               (size_t)H * sizeof(float));
                    }
                    v4_go_run_expert_batch(
                        go, L, H, FF, cnt,
                        L->wgate_exps + (size_t)e * L->gate_stride,
                        L->wup_exps   + (size_t)e * L->up_stride,
                        L->wdown_exps + (size_t)e * L->down_stride,
                        L->bgate_exps ? L->bgate_exps + (size_t)e * (size_t)FF : NULL,
                        L->bup_exps   ? L->bup_exps   + (size_t)e * (size_t)FF : NULL,
                        L->bdown_exps ? L->bdown_exps + (size_t)e * (size_t)H  : NULL
                    );
                    for (int c = 0; c < cnt; c++) {
                        const int tk = pair_tok[o0 + c];
                        const float *src = go->exp_down + (size_t)c * (size_t)H;
                        if (use_rank) {
                            float *dst = go->rank_out + ((size_t)tk * (size_t)TOPK + (size_t)pair_rnk[o0 + c]) * (size_t)H;
                            memcpy(dst, src, (size_t)H * sizeof(float));
                        } else {
                            float *dst = go->moe_out + (size_t)tk * (size_t)H;
                            v4_add_vec_scaled_f32(dst, src, H, pair_wt[o0 + c]);
                        }
                    }
                }
            }

            /* Residual add (bit-exact rank order when M <= V4_GO_RANK_MAX_M) */
            if (use_rank) {
                for (int t = 0; t < M; t++) {
                    v4_go_accum_rank_residual(
                        go->x_buf + (size_t)t * (size_t)H,
                        go->rank_out + (size_t)t * (size_t)TOPK * (size_t)H,
                        tok_ewts + (size_t)t * V4_GO_MAX_TOPK,
                        TOPK, H
                    );
                }
            } else {
                for (int t = 0; t < M; t++) {
                    v4_add_vec_f32(go->x_buf + (size_t)t * (size_t)H,
                                   go->moe_out + (size_t)t * (size_t)H, H);
                }
            }
        }
    }

    /* Capture Eagle3 tapped layer == nl (output of last layer, before output_norm) */
    for (int ti = 0; ti < 3; ti++) {
        if (s->tap_layers[ti] == s->nl && go->tap_buf) {
            for (int t = 0; t < M; t++) {
                memcpy(go->tap_buf + ((size_t)t * 3u + (size_t)ti) * (size_t)H,
                       go->x_buf + (size_t)t * (size_t)H,
                       (size_t)H * sizeof(float));
            }
        }
    }
    go->last_n = M;
}

/* ============================================================================
 * 4. TriPiV4GptOss Public Handle Lifecycle & API
 * ============================================================================ */

static void v4_go_free_internals(TriPiV4GptOss *go) {
    if (!go) return;
    if (go->stream_policy) {
        tripi_stream_policy_destroy(go->stream_policy);
        go->stream_policy = NULL;
    }
    if (go->trace_fp) {
        fclose(go->trace_fp);
        go->trace_fp = NULL;
    }
    tripi_v4_fd_scratch_free(&go->fd);
    free(go->layers);
    free(go->rope_cos);     free(go->rope_sin);
    tripi_anon_kv_free(go->k_cache, go->kv_map_bytes);
    tripi_anon_kv_free(go->v_cache, go->kv_map_bytes);
    go->k_cache = NULL; go->v_cache = NULL; go->kv_map_bytes = 0u;
    free(go->x_buf);        free(go->xn_buf);
    free(go->q_buf);        free(go->k_buf);        free(go->v_buf);
    free(go->attn_buf);     free(go->o_buf);        free(go->moe_out);
    free(go->exp_gate);     free(go->exp_up);
    free(go->exp_in);       free(go->exp_down);     free(go->exp_tmp); free(go->rank_out);
    free(go->scores_buf);
    free(go->tmp_h_buf);
    free(go->tok_eids_buf); free(go->tok_ewts_buf);
    free(go->pair_tok_buf); free(go->pair_rnk_buf); free(go->pair_wt_buf);
    free(go->tap_buf);
    free(go->trans_table);
    v4_lora_rt_free(&go->lora);
    go->active = 0;
}

int tripi_v4_gptoss_create(TriPiRuntime *rt, const TriPiV4GptOssSpec *spec, TriPiV4GptOss **out) {
    if (!out) return TRIPI_EINVAL;
    *out = NULL;
    if (!spec || !spec->layers) return TRIPI_EINVAL;

    const int nl = spec->nl, H = spec->H, NH = spec->NH, NKV = spec->NKV, HD = spec->HD;
    const int FF = spec->FF, tmax = spec->tmax;
    if (nl <= 0 || nl > V4_GO_MAX_NL) return TRIPI_EINVAL;
    if (H <= 0 || H > TRIPI_V4_MAX_K || (H & 3) != 0) return TRIPI_EINVAL;
    if (HD <= 0 || (HD & 7) != 0) return TRIPI_EINVAL;
    if (NH <= 0 || NKV <= 0 || (NH % NKV) != 0 || NH > TRIPI_V4_MAX_K / HD) return TRIPI_EINVAL;
    if (FF <= 0 || FF > TRIPI_V4_MAX_K) return TRIPI_EINVAL;
    if (spec->NE <= 0 || spec->NE > V4_GO_MAX_NE) return TRIPI_EINVAL;
    if (spec->TOPK <= 0 || spec->TOPK > V4_GO_MAX_TOPK || spec->TOPK > spec->NE) return TRIPI_EINVAL;
    if (tmax <= 0 || spec->vocab <= 0) return TRIPI_EINVAL;
    if (!spec->tok_embd || !spec->output_w) return TRIPI_EINVAL;
    if (tripi_ggml_row_bytes(spec->tok_embd_type, H) == 0) return TRIPI_EINVAL;
    for (int l = 0; l < nl; l++) {
        const TriPiV4GptOssLayer *L = &spec->layers[l];
        if (!L->wq || !L->wk || !L->wv || !L->wo || !L->router_w) return TRIPI_EINVAL;
    }

    const int q_dim = NH * HD;
    const int kv_dim = NKV * HD;
    const int half_d = HD / 2;
    if ((size_t)tmax > SIZE_MAX / ((size_t)nl * (size_t)kv_dim * sizeof(uint16_t))) return TRIPI_ENOMEM;
    if ((size_t)tmax > SIZE_MAX / ((size_t)TRIPI_V4_MAX_THREADS * sizeof(float))) return TRIPI_ENOMEM;
    if ((size_t)tmax > SIZE_MAX / ((size_t)half_d * sizeof(float))) return TRIPI_ENOMEM;

    TriPiV4GptOss *go = (TriPiV4GptOss *)v4_aligned_calloc(sizeof(TriPiV4GptOss));
    if (!go) return TRIPI_ENOMEM;
    go->rt     = rt;
    go->spec   = *spec;
    go->q_dim  = q_dim;
    go->kv_dim = kv_dim;
    go->n_rep  = NH / NKV;
    go->half_d = half_d;

    if (tripi_v4_fd_scratch_init(&go->fd, TRIPI_V4_FD_MAX_SPLITS, NH, HD) != TRIPI_OK) goto fail;

    go->layers = (TriPiV4GptOssLayer *)calloc((size_t)nl, sizeof(TriPiV4GptOssLayer));
    if (!go->layers) goto fail;
    memcpy(go->layers, spec->layers, (size_t)nl * sizeof(TriPiV4GptOssLayer));
    go->spec.layers = go->layers;

    go->rope_cos = (float *)v4_aligned_alloc((size_t)tmax * (size_t)half_d * sizeof(float));
    go->rope_sin = (float *)v4_aligned_alloc((size_t)tmax * (size_t)half_d * sizeof(float));
    if (!go->rope_cos || !go->rope_sin) goto fail;
    if (v4_go_build_yarn_tables(
            tmax, HD, spec->rope_theta, spec->rope_factor, spec->rope_orig_ctx,
            spec->yarn_beta_fast, spec->yarn_beta_slow, spec->yarn_attn_factor, spec->yarn_log_mul,
            go->rope_cos, go->rope_sin
        ) != 0) goto fail;

    {
        size_t kv_bytes = (size_t)nl * (size_t)tmax * (size_t)kv_dim * sizeof(uint16_t);
        size_t mb_k = 0u, mb_v = 0u;
        go->k_cache  = (uint16_t *)tripi_anon_kv_alloc(kv_bytes, &mb_k);
        go->v_cache  = (uint16_t *)tripi_anon_kv_alloc(kv_bytes, &mb_v);
        go->kv_map_bytes = mb_k ? mb_k : mb_v;
    }
    go->x_buf        = (float *)v4_aligned_alloc((size_t)V4_GO_MAX_PF * (size_t)H * sizeof(float));
    go->xn_buf       = (float *)v4_aligned_alloc((size_t)V4_GO_MAX_PF * (size_t)H * sizeof(float));
    go->q_buf        = (float *)v4_aligned_alloc((size_t)V4_GO_MAX_PF * (size_t)q_dim * sizeof(float));
    go->k_buf        = (float *)v4_aligned_alloc((size_t)V4_GO_MAX_PF * (size_t)kv_dim * sizeof(float));
    go->v_buf        = (float *)v4_aligned_alloc((size_t)V4_GO_MAX_PF * (size_t)kv_dim * sizeof(float));
    go->attn_buf     = (float *)v4_aligned_alloc((size_t)V4_GO_MAX_PF * (size_t)q_dim * sizeof(float));
    go->o_buf        = (float *)v4_aligned_alloc((size_t)V4_GO_MAX_PF * (size_t)H * sizeof(float));
    go->moe_out      = (float *)v4_aligned_alloc((size_t)V4_GO_MAX_PF * (size_t)H * sizeof(float));
    go->exp_gate     = (float *)v4_aligned_alloc((size_t)V4_GO_MAX_PF * (size_t)FF * sizeof(float));
    go->exp_up       = (float *)v4_aligned_alloc((size_t)V4_GO_MAX_PF * (size_t)FF * sizeof(float));
    go->exp_in       = (float *)v4_aligned_alloc((size_t)V4_GO_MAX_PF * (size_t)H * sizeof(float));
    go->exp_down     = (float *)v4_aligned_alloc((size_t)V4_GO_MAX_PF * (size_t)H * sizeof(float));
    go->exp_tmp      = (float *)v4_aligned_alloc((size_t)V4_GO_MAX_TOPK * (size_t)H * sizeof(float));
    go->rank_out     = (float *)v4_aligned_alloc((size_t)V4_GO_RANK_MAX_M * (size_t)spec->TOPK * (size_t)H * sizeof(float));
    go->scores_buf   = (float *)v4_aligned_alloc((size_t)TRIPI_V4_MAX_THREADS * (size_t)tmax * sizeof(float));
    go->tmp_h_buf    = (float *)v4_aligned_alloc((size_t)H * sizeof(float));
    go->tok_eids_buf = (int32_t *)v4_aligned_alloc((size_t)V4_GO_MAX_PF * (size_t)V4_GO_MAX_TOPK * sizeof(int32_t));
    go->tok_ewts_buf = (float   *)v4_aligned_alloc((size_t)V4_GO_MAX_PF * (size_t)V4_GO_MAX_TOPK * sizeof(float));
    go->pair_tok_buf = (int32_t *)v4_aligned_alloc((size_t)V4_GO_MAX_PF * (size_t)V4_GO_MAX_TOPK * sizeof(int32_t));
    go->pair_rnk_buf = (int32_t *)v4_aligned_alloc((size_t)V4_GO_MAX_PF * (size_t)V4_GO_MAX_TOPK * sizeof(int32_t));
    go->pair_wt_buf  = (float   *)v4_aligned_alloc((size_t)V4_GO_MAX_PF * (size_t)V4_GO_MAX_TOPK * sizeof(float));
    if (!go->k_cache || !go->v_cache || !go->x_buf || !go->xn_buf || !go->q_buf ||
        !go->k_buf || !go->v_buf || !go->attn_buf || !go->o_buf || !go->moe_out ||
        !go->exp_gate || !go->exp_up || !go->exp_in || !go->exp_down || !go->exp_tmp ||
        !go->rank_out || !go->scores_buf || !go->tmp_h_buf ||
        !go->tok_eids_buf || !go->tok_ewts_buf || !go->pair_tok_buf || !go->pair_rnk_buf || !go->pair_wt_buf) {
        goto fail;
    }
    if (spec->tap_layers[0] >= 0 || spec->tap_layers[1] >= 0 || spec->tap_layers[2] >= 0) {
        go->tap_buf = (float *)v4_aligned_calloc((size_t)V4_GO_MAX_PF * 3u * (size_t)H * sizeof(float));
        if (!go->tap_buf) goto fail;
    }

    go->prefill_bypass = 1;
    go->active = 1;
    *out = go;
    return TRIPI_OK;

fail:
    v4_go_free_internals(go);
    free(go);
    return TRIPI_ENOMEM;
}

void tripi_v4_gptoss_destroy(TriPiV4GptOss *go) {
    if (!go) return;
    v4_go_free_internals(go);
    free(go);
}

void tripi_v4_gptoss_reset_kv(TriPiV4GptOss *go) {
    if (!go || !go->active) return;
    tripi_anon_kv_dontneed(go->k_cache, go->kv_map_bytes);
    tripi_anon_kv_dontneed(go->v_cache, go->kv_map_bytes);
    memset(go->markov_valid, 0, sizeof(go->markov_valid));
    memset(go->pred_cnt, 0, sizeof(go->pred_cnt));
    if (go->stream_policy) tripi_stream_policy_reset(go->stream_policy);
    go->last_err = 0;
    go->last_n = 0;
}

int tripi_v4_gptoss_set_lora(TriPiV4GptOss *go, const TriPiLoraSpec *spec) {
    if (!go || !go->active) return -1;
    if (!spec || spec->nl <= 0 || !spec->layers) {
        v4_lora_rt_free(&go->lora);
        return 0;
    }
    if (spec->nl > go->spec.nl) return -1;
    const TriPiV4GptOssSpec *gs = &go->spec;
    const int q_dim = go->q_dim, kv_dim = go->kv_dim, qkv_dim = q_dim + 2 * kv_dim;
    for (int l = 0; l < spec->nl; l++) {
        for (int s = 0; s < TRIPI_LORA_SLOT_COUNT; s++) {
            const TriPiLoraMatrix *lm = &spec->layers[l].slot[s];
            if (lm->rank <= 0) continue;
            int exp_in = 0, exp_out = 0;
            switch (s) {
                case TRIPI_LORA_Q:   exp_in = gs->H; exp_out = q_dim;   break;
                case TRIPI_LORA_K:   exp_in = gs->H; exp_out = kv_dim;  break;
                case TRIPI_LORA_V:   exp_in = gs->H; exp_out = kv_dim;  break;
                case TRIPI_LORA_QKV: exp_in = gs->H; exp_out = qkv_dim; break;
                case TRIPI_LORA_O:   exp_in = q_dim; exp_out = gs->H;   break;
                default: return -1;
            }
            if (lm->in_dim != exp_in || lm->out_dim != exp_out) return -1;
        }
    }
    return v4_lora_rt_init(&go->lora, spec, go->spec.nl);
}

int tripi_v4_gptoss_set_lora_scale(TriPiV4GptOss *go, float scale_mult) {
    if (!go || !go->active) return -1;
    return v4_lora_rt_set_scale(&go->lora, scale_mult);
}

void tripi_v4_gptoss_set_stream_store(
    TriPiV4GptOss *go, TriPiStreamStore *store, int prefetch_mode, int prefill_bypass
) {
    if (!go) return;
    go->stream_store = store;
    go->prefetch_mode = prefetch_mode;
    go->prefill_bypass = prefill_bypass;
    if (go->stream_policy) {
        tripi_stream_policy_destroy(go->stream_policy);
        go->stream_policy = NULL;
    }
    if (store && go->active && go->spec.nl > 0 && go->spec.NE > 0) {
        TriPiStreamStats st;
        tripi_stream_get_stats(store, &st);
        uint32_t exp_b = (st.arena_slots > 0 && st.arena_bytes > 0)
            ? (uint32_t)(st.arena_bytes / (uint64_t)st.arena_slots)
            : (13u * 1024u * 1024u);
        TriPiStreamPolicyConfig pcfg;
        tripi_stream_policy_config_default(
            &pcfg, TRIPI_STREAM_MODEL_GPTOSS, go->spec.nl, go->spec.NE, go->spec.TOPK, exp_b
        );
        tripi_stream_policy_apply_env(&pcfg);
        go->stream_policy = tripi_stream_policy_create(&pcfg);
        if (go->stream_policy && go->trans_table && go->trans_nl > 1) {
            tripi_stream_policy_set_transition_table(
                go->stream_policy,
                (const TriPiStreamTransitionEntry *)go->trans_table,
                go->trans_nl, go->trans_ne, go->trans_k, go->trans_min_prob_q15
            );
        }
    }
}

void tripi_v4_gptoss_set_prefetch_lookahead(TriPiV4GptOss *go, int max_lookahead) {
    if (!go) return;
    if (go->stream_policy) {
        tripi_stream_policy_set_max_lookahead(go->stream_policy, max_lookahead);
    }
}

int tripi_v4_gptoss_set_transition_table(
    TriPiV4GptOss *go, const TriPiV4TransitionEntry *entries,
    int n_layers, int n_experts, int top_k, uint16_t min_prob_q15
) {
    if (!go) return -1;
    free(go->trans_table);
    go->trans_table = NULL;
    go->trans_nl = go->trans_ne = go->trans_k = 0;
    go->trans_min_prob_q15 = 0;
    if (go->stream_policy) {
        tripi_stream_policy_set_transition_table(go->stream_policy, NULL, 0, 0, 0, 0);
    }
    if (!entries || n_layers <= 1 || n_experts <= 0 || top_k <= 0) return 0;
    size_t lcnt = (size_t)(n_layers - 1);
    size_t ecnt = (size_t)n_experts;
    size_t kcnt = (size_t)top_k;
    if (lcnt > SIZE_MAX / ecnt) return -1;
    size_t le = lcnt * ecnt;
    if (le > SIZE_MAX / kcnt) return -1;
    size_t count = le * kcnt;
    if (count > SIZE_MAX / sizeof(TriPiV4TransitionEntry)) return -1;
    go->trans_table = (TriPiV4TransitionEntry *)malloc(count * sizeof(TriPiV4TransitionEntry));
    if (!go->trans_table) return -1;
    memcpy(go->trans_table, entries, count * sizeof(TriPiV4TransitionEntry));
    go->trans_nl = n_layers;
    go->trans_ne = n_experts;
    go->trans_k = top_k;
    go->trans_min_prob_q15 = min_prob_q15;
    if (go->stream_policy) {
        tripi_stream_policy_set_transition_table(
            go->stream_policy,
            (const TriPiStreamTransitionEntry *)go->trans_table,
            n_layers, n_experts, top_k, min_prob_q15
        );
    }
    return 0;
}

int tripi_v4_gptoss_get_last_error(const TriPiV4GptOss *go) {
    return go ? go->last_err : -1;
}

void tripi_v4_gptoss_clear_error(TriPiV4GptOss *go) {
    if (go) go->last_err = 0;
}

int tripi_v4_gptoss_set_trace(TriPiV4GptOss *go, const char *path) {
    if (!go) return -1;
    if (go->trace_fp) {
        fclose(go->trace_fp);
        go->trace_fp = NULL;
    }
    if (!path || !path[0]) return 0;
    go->trace_fp = fopen(path, "wb");
    return go->trace_fp ? 0 : -1;
}

void tripi_v4_gptoss_get_prefetch_stats(
    const TriPiV4GptOss *go, uint64_t *pred_total, uint64_t *pred_hits, uint64_t *actual_total
) {
    if (!go) {
        if (pred_total)   *pred_total   = 0;
        if (pred_hits)    *pred_hits    = 0;
        if (actual_total) *actual_total = 0;
        return;
    }
    if (go->stream_policy) {
        TriPiStreamPolicyStats ps;
        tripi_stream_policy_get_stats(go->stream_policy, &ps);
        if (pred_total)   *pred_total   = ps.pred_total;
        if (pred_hits)    *pred_hits    = ps.pred_hits;
        if (actual_total) *actual_total = ps.actual_total;
        return;
    }
    if (pred_total)   *pred_total   = go->pf_pred_total;
    if (pred_hits)    *pred_hits    = go->pf_pred_hits;
    if (actual_total) *actual_total = go->pf_actual_total;
}

void tripi_v4_gptoss_get_policy_stats(const TriPiV4GptOss *go, TriPiStreamPolicyStats *out) {
    if (!out) return;
    if (go && go->stream_policy) {
        if (go->stream_store) {
            TriPiStreamStats ss;
            tripi_stream_get_stats(go->stream_store, &ss);
            tripi_stream_policy_sync_stats(go->stream_policy, &ss, -1.0);
        }
        tripi_stream_policy_get_stats(go->stream_policy, out);
    } else {
        memset(out, 0, sizeof(*out));
    }
}

void tripi_v4_gptoss_reset_prefetch_stats(TriPiV4GptOss *go) {
    if (!go) return;
    go->pf_pred_total = go->pf_pred_hits = go->pf_actual_total = 0;
    if (go->stream_policy) tripi_stream_policy_reset_stats(go->stream_policy);
    if (go->stream_store)  tripi_stream_reset_stall_window(go->stream_store);
}

int32_t tripi_v4_gptoss_prefill(
    TriPiV4GptOss *go, const int32_t *ids, int n, int pos0, float *out_h_opt, int do_head
) {
    if (!go) return -1;
    const TriPiV4GptOssSpec *s = &go->spec;
    if (!go->active || !ids || n <= 0 || pos0 < 0 || n > s->tmax - pos0) {
        go->last_err = -2;
        return -1;
    }
    for (int i = 0; i < n; i++) {
        if (ids[i] < 0 || ids[i] >= s->vocab) {
            go->last_err = -2;
            return -1;
        }
    }
    int done = 0;
    while (done < n) {
        int cur = n - done;
        if (cur > V4_GO_MAX_PF) cur = V4_GO_MAX_PF;
        v4_go_forward_chunk(go, ids + done, cur, pos0 + done);
        if (go->last_err != 0) return -1;
        done += cur;
    }
    const float *last_x = go->x_buf + (size_t)(go->last_n - 1) * (size_t)s->H;
    float *h_norm = go->tmp_h_buf;
    v4_rmsnorm(last_x, s->output_norm, s->H, s->eps, h_norm);
    if (out_h_opt) memcpy(out_h_opt, h_norm, (size_t)s->H * sizeof(float));
    if (!do_head) return -1;
    return v4_run_head_slice(go->rt, &go->abuf, s->output_w, s->output_type,
                             s->vocab, s->H, h_norm, 0, s->vocab, NULL, NULL);
}

int32_t tripi_v4_gptoss_step(
    TriPiV4GptOss *go, int32_t tok, int pos, float *out_h_opt, int head_r0, int head_r1, float *out_best_val
) {
    if (!go) return -1;
    const TriPiV4GptOssSpec *s = &go->spec;
    if (!go->active || pos < 0 || pos >= s->tmax || tok < 0 || tok >= s->vocab) {
        go->last_err = -2;
        return -1;
    }
    v4_go_forward_chunk(go, &tok, 1, pos);
    if (go->last_err != 0) return -1;
    float *h_norm = go->tmp_h_buf;
    v4_rmsnorm(go->x_buf, s->output_norm, s->H, s->eps, h_norm);
    if (out_h_opt) memcpy(out_h_opt, h_norm, (size_t)s->H * sizeof(float));
    if (head_r1 <= head_r0) return -1;
    return v4_run_head_slice(go->rt, &go->abuf, s->output_w, s->output_type,
                             s->vocab, s->H, h_norm, head_r0, head_r1, out_best_val, NULL);
}

void tripi_v4_gptoss_logits(TriPiV4GptOss *go, const float *h_final, float *out_logits) {
    if (!go || !go->active || !h_final || !out_logits) return;
    const TriPiV4GptOssSpec *s = &go->spec;
    v4_run_head_slice(go->rt, &go->abuf, s->output_w, s->output_type,
                      s->vocab, s->H, h_final, 0, s->vocab, NULL, out_logits);
}

void tripi_v4_gptoss_verify_batch(
    TriPiV4GptOss *go, const int32_t *ids, int M_tok, int pos0, int32_t *out_argmax, float *out_h_opt
) {
    if (!go) {
        if (out_argmax && M_tok > 0) {
            for (int i = 0; i < M_tok; i++) out_argmax[i] = -1;
        }
        return;
    }
    const TriPiV4GptOssSpec *s = &go->spec;
    if (!go->active || !ids || M_tok <= 0 || M_tok > V4_GO_MAX_PF || pos0 < 0 || M_tok > s->tmax - pos0) {
        go->last_err = -2;
        if (out_argmax && M_tok > 0) {
            for (int i = 0; i < M_tok; i++) out_argmax[i] = -1;
        }
        return;
    }
    for (int i = 0; i < M_tok; i++) {
        if (ids[i] < 0 || ids[i] >= s->vocab) {
            go->last_err = -2;
            if (out_argmax) {
                for (int j = 0; j < M_tok; j++) out_argmax[j] = -1;
            }
            return;
        }
    }
    go->in_verify = 1;
    go->spec_keep_rows = 0; /* GPT-OSS masking remains disabled until full non-KV snapshot/restore exists */
    v4_go_forward_chunk(go, ids, M_tok, pos0);
    go->in_verify = 0;
    go->spec_keep_rows = 0;
    if (go->last_err != 0) {
        if (out_argmax) {
            for (int i = 0; i < M_tok; i++) out_argmax[i] = -1;
        }
        return;
    }
    for (int t = 0; t < M_tok; t++) {
        v4_rmsnorm(go->x_buf + (size_t)t * (size_t)s->H, s->output_norm, s->H, s->eps,
                   go->xn_buf + (size_t)t * (size_t)s->H);
    }
    if (out_h_opt) memcpy(out_h_opt, go->xn_buf, (size_t)M_tok * (size_t)s->H * sizeof(float));
    if (out_argmax) {
        int done = 0;
        while (done < M_tok) {
            int cur = (M_tok - done > 16) ? 16 : (M_tok - done);
            v4_run_head_batch_argmax(go->rt, &go->abuf, s->output_w, s->output_type,
                                     s->vocab, s->H,
                                     go->xn_buf + (size_t)done * (size_t)s->H, cur,
                                     out_argmax + done);
            done += cur;
        }
    }
}

int tripi_v4_gptoss_get_eagle3_feats(const TriPiV4GptOss *go, int row, float *out_3h) {
    if (!go || !go->active || !go->tap_buf || !out_3h) return -1;
    if (row < 0) row = go->last_n - 1;
    if (row < 0 || row >= go->last_n) return -1;
    const size_t stride = 3u * (size_t)go->spec.H;
    memcpy(out_3h, go->tap_buf + (size_t)row * stride, stride * sizeof(float));
    return 0;
}

/* ============================================================================
 * 5. Native Eagle3 1-Layer Speculative Drafter (TriPiV4Eagle3)
 * ============================================================================ */

static void v4_e3_free_internals(TriPiV4Eagle3 *e3) {
    if (!e3) return;
    tripi_v4_fd_scratch_free(&e3->fd);
    free(e3->rope_cos); free(e3->rope_sin);
    tripi_anon_kv_free(e3->k_cache, e3->kv_map_bytes);
    tripi_anon_kv_free(e3->v_cache, e3->kv_map_bytes);
    e3->k_cache = NULL; e3->v_cache = NULL; e3->kv_map_bytes = 0u;
    free(e3->cat_buf);  free(e3->q_buf);   free(e3->k_buf); free(e3->v_buf);
    free(e3->attn_buf); free(e3->h_buf);
    free(e3->ff_gate);  free(e3->ff_up);
    free(e3->enc_tmp);  free(e3->scores_buf);
    free(e3->e_tmp);    free(e3->ffn_inp); free(e3->h_norm);
    e3->active = 0;
}

int tripi_v4_eagle3_create(TriPiRuntime *rt, const TriPiV4Eagle3Spec *spec, TriPiV4Eagle3 **out) {
    if (!out) return TRIPI_EINVAL;
    *out = NULL;
    if (!spec) return TRIPI_EINVAL;
    if (spec->H <= 0 || spec->H > TRIPI_V4_MAX_K / 2 || (spec->H & 3) != 0) return TRIPI_EINVAL;
    if (spec->H_in_enc <= 0 || spec->H_in_enc > TRIPI_V4_MAX_K) return TRIPI_EINVAL;
    if (spec->HD <= 0 || (spec->HD & 7) != 0) return TRIPI_EINVAL;
    if (spec->NH <= 0 || spec->NKV <= 0 || (spec->NH % spec->NKV) != 0 ||
        spec->NH > TRIPI_V4_MAX_K / spec->HD) return TRIPI_EINVAL;
    if (spec->FF <= 0 || spec->FF > TRIPI_V4_MAX_K) return TRIPI_EINVAL;
    if (spec->tmax <= 0 || spec->vocab <= 0) return TRIPI_EINVAL;
    if (!spec->tok_embd || !spec->fc_w || !spec->wq || !spec->wk || !spec->wv || !spec->wo ||
        !spec->wgate || !spec->wup || !spec->wdown || !spec->output_w) {
        return TRIPI_EINVAL;
    }
    if (tripi_ggml_row_bytes(spec->tok_embd_type, spec->H) == 0) return TRIPI_EINVAL;

    const int q_dim = spec->NH * spec->HD;
    const int kv_dim = spec->NKV * spec->HD;
    const int half_d = spec->HD / 2;
    if ((size_t)spec->tmax > SIZE_MAX / ((size_t)kv_dim * sizeof(uint16_t))) return TRIPI_ENOMEM;
    if ((size_t)spec->tmax > SIZE_MAX / ((size_t)TRIPI_V4_MAX_THREADS * sizeof(float))) return TRIPI_ENOMEM;
    if ((size_t)spec->tmax > SIZE_MAX / ((size_t)half_d * sizeof(float))) return TRIPI_ENOMEM;

    TriPiV4Eagle3 *e3 = (TriPiV4Eagle3 *)v4_aligned_calloc(sizeof(TriPiV4Eagle3));
    if (!e3) return TRIPI_ENOMEM;
    e3->rt     = rt;
    e3->spec   = *spec;
    e3->q_dim  = q_dim;
    e3->kv_dim = kv_dim;
    e3->half_d = half_d;

    if (tripi_v4_fd_scratch_init(&e3->fd, TRIPI_V4_FD_MAX_SPLITS, spec->NH, spec->HD) != TRIPI_OK) goto fail;

    e3->rope_cos = (float *)v4_aligned_alloc((size_t)spec->tmax * (size_t)half_d * sizeof(float));
    e3->rope_sin = (float *)v4_aligned_alloc((size_t)spec->tmax * (size_t)half_d * sizeof(float));
    if (!e3->rope_cos || !e3->rope_sin) goto fail;
    if (v4_go_build_yarn_tables(
            spec->tmax, spec->HD, spec->rope_theta, spec->rope_factor, spec->rope_orig_ctx,
            spec->yarn_beta_fast, spec->yarn_beta_slow, spec->yarn_attn_factor, spec->yarn_log_mul,
            e3->rope_cos, e3->rope_sin
        ) != 0) goto fail;

    {
        size_t kv_bytes = (size_t)spec->tmax * (size_t)kv_dim * sizeof(uint16_t);
        size_t mb_k = 0u, mb_v = 0u;
        e3->k_cache = (uint16_t *)tripi_anon_kv_alloc(kv_bytes, &mb_k);
        e3->v_cache = (uint16_t *)tripi_anon_kv_alloc(kv_bytes, &mb_v);
        e3->kv_map_bytes = mb_k ? mb_k : mb_v;
    }
    e3->cat_buf    = (float *)v4_aligned_alloc((size_t)V4_GO_MAX_PF * (size_t)(2 * spec->H) * sizeof(float));
    e3->q_buf      = (float *)v4_aligned_alloc((size_t)V4_GO_MAX_PF * (size_t)q_dim * sizeof(float));
    e3->k_buf      = (float *)v4_aligned_alloc((size_t)V4_GO_MAX_PF * (size_t)kv_dim * sizeof(float));
    e3->v_buf      = (float *)v4_aligned_alloc((size_t)V4_GO_MAX_PF * (size_t)kv_dim * sizeof(float));
    e3->attn_buf   = (float *)v4_aligned_alloc((size_t)V4_GO_MAX_PF * (size_t)q_dim * sizeof(float));
    e3->h_buf      = (float *)v4_aligned_alloc((size_t)V4_GO_MAX_PF * (size_t)spec->H * sizeof(float));
    e3->ff_gate    = (float *)v4_aligned_alloc((size_t)V4_GO_MAX_PF * (size_t)spec->FF * sizeof(float));
    e3->ff_up      = (float *)v4_aligned_alloc((size_t)V4_GO_MAX_PF * (size_t)spec->FF * sizeof(float));
    e3->enc_tmp    = (float *)v4_aligned_alloc((size_t)V4_GO_MAX_PF * (size_t)spec->H_in_enc * sizeof(float));
    e3->scores_buf = (float *)v4_aligned_alloc((size_t)TRIPI_V4_MAX_THREADS * (size_t)spec->tmax * sizeof(float));
    e3->e_tmp      = (float *)v4_aligned_alloc((size_t)spec->H * sizeof(float));
    e3->ffn_inp    = (float *)v4_aligned_alloc((size_t)spec->H * sizeof(float));
    e3->h_norm     = (float *)v4_aligned_alloc((size_t)spec->H * sizeof(float));
    if (!e3->k_cache || !e3->v_cache || !e3->cat_buf || !e3->q_buf || !e3->k_buf || !e3->v_buf ||
        !e3->attn_buf || !e3->h_buf || !e3->ff_gate || !e3->ff_up || !e3->enc_tmp || !e3->scores_buf ||
        !e3->e_tmp || !e3->ffn_inp || !e3->h_norm) {
        goto fail;
    }

    e3->active = 1;
    *out = e3;
    return TRIPI_OK;

fail:
    v4_e3_free_internals(e3);
    free(e3);
    return TRIPI_ENOMEM;
}

void tripi_v4_eagle3_destroy(TriPiV4Eagle3 *e3) {
    if (!e3) return;
    v4_e3_free_internals(e3);
    free(e3);
}

void tripi_v4_eagle3_reset_kv(TriPiV4Eagle3 *e3) {
    if (!e3 || !e3->active) return;
    tripi_anon_kv_dontneed(e3->k_cache, e3->kv_map_bytes);
    tripi_anon_kv_dontneed(e3->v_cache, e3->kv_map_bytes);
}

void tripi_v4_eagle3_encode(TriPiV4Eagle3 *e3, const float *feats_3h, int M, float *out_g) {
    if (!e3 || !e3->active || !feats_3h || !out_g || M <= 0) return;
    const TriPiV4Eagle3Spec *s = &e3->spec;
    int done = 0;
    while (done < M) {
        int cur = (M - done > V4_GO_MAX_PF) ? V4_GO_MAX_PF : (M - done);
        const float *inp = feats_3h + (size_t)done * (size_t)s->H_in_enc;
        if (s->norm_before_fc && s->enc_norm) {
            for (int t = 0; t < cur; t++) {
                v4_rmsnorm(inp + (size_t)t * (size_t)s->H_in_enc, s->enc_norm, s->H_in_enc, s->eps,
                           e3->enc_tmp + (size_t)t * (size_t)s->H_in_enc);
            }
            v4_linear_batch(e3->rt, &e3->abuf, s->fc_w, s->t_fc, s->H, s->H_in_enc, cur,
                            e3->enc_tmp, out_g + (size_t)done * (size_t)s->H, s->H);
        } else {
            v4_linear_batch(e3->rt, &e3->abuf, s->fc_w, s->t_fc, s->H, s->H_in_enc, cur,
                            inp, out_g + (size_t)done * (size_t)s->H, s->H);
        }
        done += cur;
    }
}

void tripi_v4_eagle3_feed_batch(TriPiV4Eagle3 *e3, const int32_t *toks, const float *g_rows, int M, int pos0) {
    if (!e3 || !e3->active || !toks || !g_rows || M <= 0) return;
    const TriPiV4Eagle3Spec *s = &e3->spec;
    if (pos0 < 0 || M > s->tmax - pos0) return;
    for (int i = 0; i < M; i++) {
        if (toks[i] < 0 || toks[i] >= s->vocab) return;
    }
    const int H = s->H, NKV = s->NKV, HD = s->HD;
    const size_t emb_rb = tripi_ggml_row_bytes(s->tok_embd_type, H);
    float *e_tmp = e3->e_tmp;
    int done = 0;
    while (done < M) {
        int cur = (M - done > V4_GO_MAX_PF) ? V4_GO_MAX_PF : (M - done);
        for (int t = 0; t < cur; t++) {
            tripi_dequant_row(s->tok_embd + (size_t)toks[done + t] * emb_rb, s->tok_embd_type, H, e_tmp);
            float *dst = e3->cat_buf + (size_t)t * (size_t)(2 * H);
            v4_rmsnorm(e_tmp, s->attn_norm, H, s->eps, dst);
            v4_rmsnorm(g_rows + (size_t)(done + t) * (size_t)H, s->attn_norm_2, H, s->eps, dst + H);
        }
        v4_linear_batch(e3->rt, &e3->abuf, s->wk, s->tk, e3->kv_dim, 2 * H, cur, e3->cat_buf, e3->k_buf, e3->kv_dim);
        v4_linear_batch(e3->rt, &e3->abuf, s->wv, s->tv, e3->kv_dim, 2 * H, cur, e3->cat_buf, e3->v_buf, e3->kv_dim);
        for (int t = 0; t < cur; t++) {
            const int p = pos0 + done + t;
            v4_go_apply_norm_rope(e3->k_buf + (size_t)t * (size_t)e3->kv_dim, NKV, HD, p, e3->rope_cos, e3->rope_sin);
            v4_f32_to_f16_vec(e3->k_buf + (size_t)t * (size_t)e3->kv_dim,
                              e3->k_cache + (size_t)p * (size_t)e3->kv_dim, e3->kv_dim);
            v4_f32_to_f16_vec(e3->v_buf + (size_t)t * (size_t)e3->kv_dim,
                              e3->v_cache + (size_t)p * (size_t)e3->kv_dim, e3->kv_dim);
        }
        done += cur;
    }
}

int32_t tripi_v4_eagle3_step(
    TriPiV4Eagle3 *e3, int32_t tok, int pos, const float *g_in, float *out_h_next,
    int head_r0, int head_r1, float *out_best_val
) {
    if (!e3 || !e3->active || !g_in) return -1;
    const TriPiV4Eagle3Spec *s = &e3->spec;
    if (pos < 0 || pos >= s->tmax || tok < 0 || tok >= s->vocab) return -1;
    const int H = s->H, NH = s->NH, NKV = s->NKV, HD = s->HD, FF = s->FF;
    const size_t emb_rb = tripi_ggml_row_bytes(s->tok_embd_type, H);
    float *e_tmp = e3->e_tmp, *ffn_inp = e3->ffn_inp, *h_norm = e3->h_norm;

    tripi_dequant_row(s->tok_embd + (size_t)tok * emb_rb, s->tok_embd_type, H, e_tmp);
    v4_rmsnorm(e_tmp, s->attn_norm,   H, s->eps, e3->cat_buf);
    v4_rmsnorm(g_in,  s->attn_norm_2, H, s->eps, e3->cat_buf + H);

    const float *inpSA = s->norm_before_residual ? (e3->cat_buf + H) : g_in;

    v4_linear_batch(e3->rt, &e3->abuf, s->wq, s->tq, e3->q_dim,  2 * H, 1, e3->cat_buf, e3->q_buf, e3->q_dim);
    v4_linear_batch(e3->rt, &e3->abuf, s->wk, s->tk, e3->kv_dim, 2 * H, 1, e3->cat_buf, e3->k_buf, e3->kv_dim);
    v4_linear_batch(e3->rt, &e3->abuf, s->wv, s->tv, e3->kv_dim, 2 * H, 1, e3->cat_buf, e3->v_buf, e3->kv_dim);

    v4_go_apply_norm_rope(e3->q_buf, NH,  HD, pos, e3->rope_cos, e3->rope_sin);
    v4_go_apply_norm_rope(e3->k_buf, NKV, HD, pos, e3->rope_cos, e3->rope_sin);
    v4_f32_to_f16_vec(e3->k_buf, e3->k_cache + (size_t)pos * (size_t)e3->kv_dim, e3->kv_dim);
    v4_f32_to_f16_vec(e3->v_buf, e3->v_cache + (size_t)pos * (size_t)e3->kv_dim, e3->kv_dim);

    V4GoAttnCtx ac = {
        e3->q_buf, e3->k_cache, e3->v_cache, NULL, e3->attn_buf, e3->scores_buf,
        1, pos, NH, NKV, HD, s->tmax, 0, 0,
        1.0f / sqrtf((float)HD)
    };
    tripi_v4_parallel(e3->rt, v4_go_attn_task, &ac);

    v4_linear_batch(e3->rt, &e3->abuf, s->wo, s->to, H, e3->q_dim, 1, e3->attn_buf, e3->h_buf, H);
    for (int i = 0; i < H; i++) ffn_inp[i] = e3->h_buf[i];
    v4_add_vec_f32(ffn_inp, inpSA, H);

    v4_rmsnorm(ffn_inp, s->ffn_norm, H, s->eps, h_norm);
    v4_linear_batch(e3->rt, &e3->abuf, s->wgate, s->tgate, FF, H, 1, h_norm, e3->ff_gate, FF);
    v4_linear_batch(e3->rt, &e3->abuf, s->wup,   s->tup,   FF, H, 1, h_norm, e3->ff_up,   FF);
    {
        int i = 0;
#if defined(__aarch64__)
        for (; i + 4 <= FF; i += 4) {
            float32x4_t g = vld1q_f32(e3->ff_gate + i);
            float32x4_t u = vld1q_f32(e3->ff_up + i);
            vst1q_f32(e3->ff_gate + i, vmulq_f32(tripi_silu_f32x4(g), u));
        }
#endif
        for (; i < FF; i++) {
            float g = e3->ff_gate[i];
            e3->ff_gate[i] = (g / (1.0f + expf(-g))) * e3->ff_up[i];
        }
    }
    v4_linear_batch(e3->rt, &e3->abuf, s->wdown, s->tdown, H, FF, 1, e3->ff_gate, e3->h_buf, H);
    v4_add_vec_f32(e3->h_buf, ffn_inp, H);
    if (out_h_next) memcpy(out_h_next, e3->h_buf, (size_t)H * sizeof(float));

    v4_rmsnorm(e3->h_buf, s->output_norm, H, s->eps, h_norm);
    if (head_r1 <= head_r0) return -1;
    return v4_run_head_slice(e3->rt, &e3->abuf, s->output_w, s->t_output,
                             s->vocab, H, h_norm, head_r0, head_r1, out_best_val, NULL);
}
