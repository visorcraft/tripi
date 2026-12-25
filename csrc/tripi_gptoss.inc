// ============================================================================
// Native gpt-oss (OpenAI MoE: MXFP4 + SWA/Full + Attn Sinks + YaRN + Biases)
// + Native Eagle3 1-Layer Speculative Drafter (Q8_0)
// Included inside csrc/tripi_v2.c (shares threadpool, NEON kernels, stream store)
// ============================================================================

#include <math.h>
#include <string.h>

#define GO_MAX_NL    64
#define GO_MAX_NE    256
#define GO_MAX_TOPK  16
#define GO_MAX_PF    512
#define GO_RANK_MAX_M 64

typedef struct {
    int               active;
    TriPiGptOssSpec   spec;
    TriPiGptOssLayer *layers;
    int               q_dim, kv_dim, n_rep, half_d;
    float            *rope_cos;   // [tmax, HD/2] (pre-scaled by YaRN mscale)
    float            *rope_sin;   // [tmax, HD/2] (pre-scaled by YaRN mscale)
    __fp16           *k_cache;    // [nl, tmax, kv_dim]
    __fp16           *v_cache;    // [nl, tmax, kv_dim]

    // Working buffers (up to GO_MAX_PF tokens)
    float            *x_buf;      // [GO_MAX_PF, H]
    float            *xn_buf;     // [GO_MAX_PF, H]
    float            *q_buf;      // [GO_MAX_PF, q_dim]
    float            *k_buf;      // [GO_MAX_PF, kv_dim]
    float            *v_buf;      // [GO_MAX_PF, kv_dim]
    float            *attn_buf;   // [GO_MAX_PF, q_dim]
    float            *o_buf;      // [GO_MAX_PF, H]
    float            *moe_out;    // [GO_MAX_PF, H]
    float            *exp_gate;   // [GO_MAX_PF, FF]
    float            *exp_up;     // [GO_MAX_PF, FF]
    float            *exp_in;     // [GO_MAX_PF, H]
    float            *exp_down;   // [GO_MAX_PF, H]
    float            *exp_tmp;    // [GO_MAX_TOPK, H] (M=1 deterministic rank accumulation)
    float            *rank_out;   // [GO_RANK_MAX_M * GO_MAX_TOPK, H] (bit-exact M<=64 rank accumulation)
    float            *scores_buf; // [V2_MAX_THREADS, tmax]
    float            *tmp_h_buf;  // [H] scratch for prefetch/trace/output RMSNorm
    int32_t          *tok_eids_buf; // [GO_MAX_PF * GO_MAX_TOPK]
    float            *tok_ewts_buf; // [GO_MAX_PF * GO_MAX_TOPK]
    int32_t          *pair_tok_buf; // [GO_MAX_PF * GO_MAX_TOPK]
    int32_t          *pair_rnk_buf; // [GO_MAX_PF * GO_MAX_TOPK]
    float            *pair_wt_buf;  // [GO_MAX_PF * GO_MAX_TOPK]

    // Eagle3 tapped hidden states [GO_MAX_PF, 3 * H]
    float            *tap_buf;
    int               last_n;

    // Tiered NVMe stream store + early-router prefetch + Phase 0 tracer
    TriPiStreamStore  *stream_store;
    TriPiStreamPolicy *stream_policy;
    int                prefetch_mode;   // 0=off, 1=early-router, 2=markov, 3=combined
    int                prefill_bypass;  // 1=bypass Tier B during M>32 prefill
    int               last_err;
    int               in_verify;
    int               spec_keep_rows;   // 0 = disabled (GPT-OSS lacks non-KV snapshot/restore)
    FILE             *trace_fp;

    // Online Markov transition table [nl-1][NE] -> last top-0 -> next top-4
    int32_t           markov_next[GO_MAX_NL][GO_MAX_NE][GO_MAX_TOPK];
    uint8_t           markov_valid[GO_MAX_NL][GO_MAX_NE];
    int32_t           pred_eids[GO_MAX_NL][GO_MAX_TOPK * 2];
    int               pred_cnt[GO_MAX_NL];
    uint64_t          pf_pred_total;
    uint64_t          pf_pred_hits;
    uint64_t          pf_actual_total;
    // Optional persisted conditional transition table (prefetch_mode == 4)
    TriPiTransitionEntry *trans_table; // [(nl-1) * NE * trans_k]
    int               trans_nl;
    int               trans_ne;
    int               trans_k;
    uint16_t          trans_min_prob_q15;
    V2LoraRuntime     lora;
} TriPiGptOssState;

struct TriPiV2GptOssCtx {
    TriPiGptOssState go;
    V2ActBuf         act_buf;
    void            *e3_buf; /* TriPiEagle3State */
};

static struct TriPiV2GptOssCtx g_default_go_ctx;
static _Thread_local struct TriPiV2GptOssCtx *g_cur_go_ctx = &g_default_go_ctx;
#define GO (g_cur_go_ctx->go)

// Exact YaRN RoPE cos/sin table matching llama.cpp (ggml_rope_yarn_corr_dims + rope_yarn)
static int go_build_yarn_tables(
    int tmax, int HD, float freq_base, float factor, int orig_ctx,
    float beta_fast, float beta_slow, float attn_factor, float log_mul,
    float *cos_tab, float *sin_tab
) {
    const int half = HD / 2;
    if (tmax <= 0 || half <= 0 || !cos_tab || !sin_tab) return -1;
    const float freq_scale = (factor > 1.0f) ? (1.0f / factor) : 1.0f;
    const float ext_factor = (factor > 1.0f) ? 1.0f : 0.0f;

    float yarn_mscale = 1.0f;
    if (factor > 1.0f) {
        const float lf = logf(factor);
        yarn_mscale = 0.1f * lf + 1.0f;
        if (log_mul != 0.0f) {
            yarn_mscale /= (0.1f * log_mul * lf + 1.0f);
        }
    }
    const float mscale = yarn_mscale * ((attn_factor > 0.0f) ? attn_factor : 1.0f);

    const float pi2 = 2.0f * 3.14159265358979323846f;
    float corr_start = 0.0f, corr_end = (float)(HD - 1);
    if (ext_factor != 0.0f && orig_ctx > 0) {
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
        float *cp = cos_tab + (size_t)p * half;
        float *sp = sin_tab + (size_t)p * half;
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

// Norm (interleaved pairs 2*j, 2*j+1) RoPE in-place on [n_heads, HD] (used by Eagle3)
static inline void go_apply_norm_rope(
    float * restrict vec, int n_heads, int HD, int pos,
    const float * restrict cos_tab, const float * restrict sin_tab
) {
    const int half = HD / 2;
    const float *cp = cos_tab + (size_t)pos * half;
    const float *sp = sin_tab + (size_t)pos * half;
    for (int h = 0; h < n_heads; h++) {
        float *vh = vec + h * HD;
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

// NeoX RoPE in-place on [n_heads, HD]
static inline void go_apply_neox_rope(
    float * restrict vec, int n_heads, int HD, int pos,
    const float * restrict cos_tab, const float * restrict sin_tab
) {
    const int half = HD / 2;
    const float *cp = cos_tab + (size_t)pos * half;
    const float *sp = sin_tab + (size_t)pos * half;
    for (int h = 0; h < n_heads; h++) {
        float *vh = vec + h * HD;
        for (int j = 0; j < half; j += 4) {
            float32x4_t x0 = vld1q_f32(vh + j);
            float32x4_t x1 = vld1q_f32(vh + j + half);
            float32x4_t cv = vld1q_f32(cp + j);
            float32x4_t sv = vld1q_f32(sp + j);
            vst1q_f32(vh + j,        vfmsq_f32(vmulq_f32(x0, cv), x1, sv));
            vst1q_f32(vh + j + half, vfmaq_f32(vmulq_f32(x0, sv), x1, cv));
        }
    }
}

static inline void go_add_bias_rows(float * restrict y, const float * restrict b, int M, int N) {
    if (!b) return;
    for (int t = 0; t < M; t++) {
        float *yt = y + (size_t)t * N;
        int i = 0;
        for (; i + 4 <= N; i += 4) {
            vst1q_f32(yt + i, vaddq_f32(vld1q_f32(yt + i), vld1q_f32(b + i)));
        }
        for (; i < N; i++) yt[i] += b[i];
    }
}

// SWIGLU_OAI_MOE: alpha=1.702, limit=7.0, (x / (1 + exp(-1.702*x))) * (y + 1)
static inline void go_swiglu_oai_vec(
    const float *gate, const float * restrict gb,
    const float *up,   const float * restrict ub,
    float *dst, int n
) {
    const float32x4_t vlim  = vdupq_n_f32(7.0f);
    const float32x4_t vnlim = vdupq_n_f32(-7.0f);
    const float32x4_t valph = vdupq_n_f32(-1.702f);
    const float32x4_t vone  = vdupq_n_f32(1.0f);
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        float32x4_t g = vld1q_f32(gate + i);
        float32x4_t u = vld1q_f32(up + i);
        if (gb) g = vaddq_f32(g, vld1q_f32(gb + i));
        if (ub) u = vaddq_f32(u, vld1q_f32(ub + i));
        g = vminq_f32(g, vlim);
        u = vmaxq_f32(vnlim, vminq_f32(u, vlim));
        float32x4_t glu = vdivq_f32(g, vaddq_f32(vone, v2_fast_exp_f32x4(vmulq_f32(valph, g))));
        vst1q_f32(dst + i, vmulq_f32(glu, vaddq_f32(u, vone)));
    }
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
} GoSwiGluCtx;

static void go_swiglu_oai_task(int tid, int nt, void *p) {
    GoSwiGluCtx *c = (GoSwiGluCtx *)p;
    for (int t = tid; t < c->M; t += nt) {
        go_swiglu_oai_vec(
            c->gate + (size_t)t * c->FF, c->gb,
            c->up   + (size_t)t * c->FF, c->ub,
            c->dst  + (size_t)t * c->FF, c->FF
        );
    }
}

// Parallel GQA Attention with SWA + learned attn_sinks
typedef struct {
    const float  *q_buf;      // [M, NH * HD]
    const __fp16 *k_layer;    // [tmax, NKV * HD]
    const __fp16 *v_layer;    // [tmax, NKV * HD]
    const float  *sinks;      // [NH]
    float        *out_buf;    // [M, NH * HD]
    float        *scores_buf; // [V2_MAX_THREADS, tmax]
    int           M, pos0, NH, NKV, HD, tmax, is_swa, swa_win;
    float         scale;
} GoAttnCtx;

static void go_attn_task(int tid, int nt, void *p) {
    GoAttnCtx *c = (GoAttnCtx *)p;
    const int NH = c->NH, HD = c->HD, kv_dim = c->NKV * HD, q_dim = NH * HD;
    const int n_rep = NH / c->NKV;
    const int total = c->M * NH;
    float *sc = c->scores_buf + (size_t)tid * c->tmax;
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
        const float *qh_p = c->q_buf + (size_t)t_idx * q_dim + qh * HD;
        float mx = c->sinks ? c->sinks[qh] : -1e30f;

        for (int kp = t0; kp <= t1; kp++) {
            const __fp16 *kh_p = c->k_layer + (size_t)kp * kv_dim + kvh * HD;
            float32x4_t acc0 = vdupq_n_f32(0), acc1 = vdupq_n_f32(0);
            for (int d = 0; d < HD; d += 8) {
                float16x8_t kv = vld1q_f16(kh_p + d);
                acc0 = vfmaq_f32(acc0, vld1q_f32(qh_p + d),     vcvt_f32_f16(vget_low_f16(kv)));
                acc1 = vfmaq_f32(acc1, vld1q_f32(qh_p + d + 4), vcvt_f32_f16(vget_high_f16(kv)));
            }
            float s = vaddvq_f32(vaddq_f32(acc0, acc1)) * scale;
            sc[kp - t0] = s;
            if (s > mx) mx = s;
        }

        const int len = t1 - t0 + 1;
        float sum = c->sinks ? expf(c->sinks[qh] - mx) : 0.0f;
        int i = 0;
        const float32x4_t vmx = vdupq_n_f32(mx);
        float32x4_t vsum = vdupq_n_f32(0.0f);
        for (; i + 4 <= len; i += 4) {
            float32x4_t ev = v2_fast_exp_f32x4(vsubq_f32(vld1q_f32(sc + i), vmx));
            vst1q_f32(sc + i, ev);
            vsum = vaddq_f32(vsum, ev);
        }
        sum += vaddvq_f32(vsum);
        for (; i < len; i++) {
            float ev = expf(sc[i] - mx);
            sc[i] = ev;
            sum += ev;
        }
        const float inv = 1.0f / sum;

        float *oh_p = c->out_buf + (size_t)t_idx * q_dim + qh * HD;
        for (int d = 0; d < HD; d += 4) vst1q_f32(oh_p + d, vdupq_n_f32(0.0f));
        for (int kp = t0; kp <= t1; kp++) {
            const float w = sc[kp - t0] * inv;
            const __fp16 *vh_p = c->v_layer + (size_t)kp * kv_dim + kvh * HD;
            const float32x4_t vw = vdupq_n_f32(w);
            for (int d = 0; d < HD; d += 8) {
                float16x8_t vv = vld1q_f16(vh_p + d);
                float32x4_t o0 = vld1q_f32(oh_p + d);
                float32x4_t o1 = vld1q_f32(oh_p + d + 4);
                vst1q_f32(oh_p + d,     vfmaq_f32(o0, vw, vcvt_f32_f16(vget_low_f16(vv))));
                vst1q_f32(oh_p + d + 4, vfmaq_f32(o1, vw, vcvt_f32_f16(vget_high_f16(vv))));
            }
        }
    }
}

// Router: logits = W_router @ h + b_router -> top-TOPK descending -> softmax(top-TOPK)
static void go_route_one(
    const float * restrict h, const float * restrict rw, const float * restrict rb,
    int H, int NE, int TOPK, int32_t *out_ids, float *out_wts
) {
    float logits[GO_MAX_NE];
    for (int e = 0; e < NE; e++) {
        const float *w = rw + (size_t)e * H;
        float32x4_t a0 = vdupq_n_f32(0), a1 = vdupq_n_f32(0);
        int i = 0;
        for (; i + 8 <= H; i += 8) {
            a0 = vfmaq_f32(a0, vld1q_f32(w + i),     vld1q_f32(h + i));
            a1 = vfmaq_f32(a1, vld1q_f32(w + i + 4), vld1q_f32(h + i + 4));
        }
        float s = vaddvq_f32(vaddq_f32(a0, a1));
        for (; i < H; i++) s += w[i] * h[i];
        logits[e] = s + (rb ? rb[e] : 0.0f);
    }

    float top_v[GO_MAX_TOPK];
    int32_t top_i[GO_MAX_TOPK];
    for (int k = 0; k < TOPK; k++) { top_v[k] = -1e30f; top_i[k] = 0; }
    for (int e = 0; e < NE; e++) {
        float v = logits[e];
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

    // LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX_WEIGHT: softmax over selected top-K logits
    float mx = top_v[0];
    float sum = 0.0f;
    for (int k = 0; k < TOPK; k++) {
        float ev = expf(top_v[k] - mx);
        out_ids[k] = top_i[k];
        out_wts[k] = ev;
        sum += ev;
    }
    const float inv = 1.0f / sum;
    for (int k = 0; k < TOPK; k++) out_wts[k] *= inv;
}

// Compute 1 expert on 1 token: h -> gate/up -> swiglu_oai -> down + db -> out[H]
static void go_run_expert_one(
    const TriPiGptOssLayer *L, int H, int FF,
    const uint8_t *wg, const uint8_t *wu, const uint8_t *wd,
    const float *bg, const float *bu, const float *bd,
    const float *h, float *out_h
) {
    v2_linear_batch(wg, L->tgate, FF, H, 1, h, GO.exp_gate, FF);
    v2_linear_batch(wu, L->tup,   FF, H, 1, h, GO.exp_up,   FF);
    go_swiglu_oai_vec(GO.exp_gate, bg, GO.exp_up, bu, GO.exp_gate, FF);
    v2_linear_batch(wd, L->tdown, H, FF, 1, GO.exp_gate, out_h, H);
    if (bd) {
        for (int i = 0; i < H; i += 4) {
            vst1q_f32(out_h + i, vaddq_f32(vld1q_f32(out_h + i), vld1q_f32(bd + i)));
        }
    }
}

// Compute 1 expert over `cnt` grouped tokens: exp_in[cnt, H] -> exp_down[cnt, H]
static void go_run_expert_batch(
    const TriPiGptOssLayer *L, int H, int FF, int cnt,
    const uint8_t *wg, const uint8_t *wu, const uint8_t *wd,
    const float *bg, const float *bu, const float *bd
) {
    v2_linear_batch(wg, L->tgate, FF, H, cnt, GO.exp_in, GO.exp_gate, FF);
    v2_linear_batch(wu, L->tup,   FF, H, cnt, GO.exp_in, GO.exp_up,   FF);
    GoSwiGluCtx sc = { GO.exp_gate, bg, GO.exp_up, bu, GO.exp_gate, cnt, FF };
    if (cnt >= 4) v2_parallel(go_swiglu_oai_task, &sc);
    else          go_swiglu_oai_task(0, 1, &sc);
    v2_linear_batch(wd, L->tdown, H, FF, cnt, GO.exp_gate, GO.exp_down, H);
    if (bd) go_add_bias_rows(GO.exp_down, bd, cnt, H);
}

static int go_stream_is_resident_cb(const void *ctx, int layer, int expert) {
    return tripi_stream_is_resident((const TriPiStreamStore *)ctx, layer, expert);
}

static void go_issue_next_layer_prefetch(int l, const float *ffn_inp, const int32_t *cur_eids, int cur_k) {
    if (!GO.stream_store || GO.prefetch_mode == 0 || l + 1 >= GO.spec.nl) return;
    const TriPiGptOssSpec *s = &GO.spec;
    const int nl_next = l + 1;

    if (GO.stream_policy) {
        TriPiStreamStats ss;
        tripi_stream_get_stats(GO.stream_store, &ss);
        tripi_stream_policy_sync_stats(GO.stream_policy, &ss, tripi_stream_recent_io_stall_frac(GO.stream_store));

        int32_t early_ids[GO_MAX_TOPK];
        float   early_probs[GO_MAX_TOPK];
        int     n_early = 0;
        if ((GO.prefetch_mode == 1 || GO.prefetch_mode == 3) && ffn_inp && GO.tmp_h_buf) {
            float *tmp_n = GO.tmp_h_buf;
            float wts[GO_MAX_TOPK];
            const TriPiGptOssLayer *Ln = &GO.layers[nl_next];
            v2_rmsnorm(ffn_inp, Ln->post_attn_norm, s->H, s->eps, tmp_n);
            go_route_one(tmp_n, Ln->router_w, Ln->router_b, s->H, s->NE, s->TOPK, early_ids, wts);
            n_early = s->TOPK;
            for (int k = 0; k < n_early; k++) early_probs[k] = 0.78f;
        }

        // Budgeted multi-layer speculative prefetch (l+1 .. l+D) gated by cost-aware policy;
        // residency-filter BOTH early-router and transition lookahead candidates before admission.
        TriPiPrefetchCandidate adm[TRIPI_STREAM_POLICY_MAX_LOOKAHEAD * GO_MAX_TOPK];
        int n_adm = tripi_stream_policy_plan_lookahead_filtered(
            GO.stream_policy, l, cur_eids, cur_k,
            n_early > 0 ? early_ids : NULL,
            n_early > 0 ? early_probs : NULL,
            n_early,
            go_stream_is_resident_cb, GO.stream_store,
            adm, (int)(sizeof(adm) / sizeof(adm[0]))
        );

        GO.pred_cnt[nl_next] = 0;
        if (n_adm > 0) {
            for (int d = 1; d <= TRIPI_STREAM_POLICY_MAX_LOOKAHEAD && l + d < s->nl; d++) {
                int32_t tl = l + d;
                int32_t layer_ids[GO_MAX_TOPK * 2];
                int n_l = 0;
                for (int i = 0; i < n_adm && n_l < GO_MAX_TOPK * 2; i++) {
                    if (adm[i].target_layer == tl) layer_ids[n_l++] = adm[i].expert_id;
                }
                if (n_l > 0) {
                    if (d == 1) {
                        GO.pred_cnt[nl_next] = n_l;
                        memcpy(GO.pred_eids[nl_next], layer_ids, (size_t)n_l * sizeof(int32_t));
                    }
                    tripi_stream_prefetch(GO.stream_store, tl, layer_ids, n_l, 1);
                }
            }
        }
        return;
    }

    int32_t preds[GO_MAX_TOPK * 2];
    int np = 0;
    const int32_t cur_top0 = (cur_eids && cur_k > 0) ? cur_eids[0] : -1;

    if ((GO.prefetch_mode == 1 || GO.prefetch_mode == 3) && ffn_inp && GO.tmp_h_buf) {
        // Early-router prediction: apply layer l+1's post_attn_norm & router to layer l's ffn_inp
        float *tmp_n = GO.tmp_h_buf;
        int32_t ids[GO_MAX_TOPK];
        float   wts[GO_MAX_TOPK];
        const TriPiGptOssLayer *Ln = &GO.layers[nl_next];
        v2_rmsnorm(ffn_inp, Ln->post_attn_norm, s->H, s->eps, tmp_n);
        go_route_one(tmp_n, Ln->router_w, Ln->router_b, s->H, s->NE, s->TOPK, ids, wts);
        for (int k = 0; k < s->TOPK; k++) preds[np++] = ids[k];
    }
    if ((GO.prefetch_mode == 2 || GO.prefetch_mode == 3) && cur_top0 >= 0 && cur_top0 < GO_MAX_NE) {
        if (GO.markov_valid[l][cur_top0]) {
            for (int k = 0; k < s->TOPK; k++) {
                int32_t e = GO.markov_next[l][cur_top0][k];
                int dup = 0;
                for (int j = 0; j < np; j++) if (preds[j] == e) { dup = 1; break; }
                if (!dup && np < GO_MAX_TOPK * 2) preds[np++] = e;
            }
        }
    }
    if (GO.prefetch_mode == 4 && GO.trans_table && l < GO.trans_nl - 1 && cur_eids && cur_k > 0) {
        // Opt-in persisted conditional transition table: aggregate P(e_next | e_cur) over ALL active experts
        uint32_t score[GO_MAX_NE];
        memset(score, 0, (size_t)s->NE * sizeof(uint32_t));
        const int ne_tab = GO.trans_ne;
        const int tk_tab = GO.trans_k;
        const size_t layer_off = (size_t)l * (size_t)ne_tab * (size_t)tk_tab;
        for (int ci = 0; ci < cur_k; ci++) {
            int32_t pe = cur_eids[ci];
            if (pe < 0 || pe >= ne_tab) continue;
            const TriPiTransitionEntry *row = GO.trans_table + layer_off + (size_t)pe * (size_t)tk_tab;
            for (int j = 0; j < tk_tab; j++) {
                uint16_t ne = row[j].expert_id;
                uint16_t pq = row[j].prob_q15;
                if (pq == 0 || (int)ne >= s->NE) continue;
                score[ne] += (uint32_t)pq;
            }
        }
        const uint32_t thr = (uint32_t)GO.trans_min_prob_q15;
        for (int pick = 0; pick < s->TOPK && np < GO_MAX_TOPK * 2; pick++) {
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
        GO.pred_cnt[nl_next] = np;
        memcpy(GO.pred_eids[nl_next], preds, (size_t)np * sizeof(int32_t));
        tripi_stream_prefetch(GO.stream_store, nl_next, preds, np, 1);
    } else {
        GO.pred_cnt[nl_next] = 0;
    }
}

static void go_record_prefetch_accuracy(int l, const int32_t *actual, int K) {
    if (GO.prefetch_mode == 0 || l <= 0) return;
    const int np = GO.pred_cnt[l];
    GO.pf_actual_total += (uint64_t)K;
    if (np <= 0) return;
    GO.pf_pred_total += (uint64_t)np;
    for (int i = 0; i < np; i++) {
        int32_t pe = GO.pred_eids[l][i];
        for (int j = 0; j < K; j++) {
            if (actual[j] == pe) { GO.pf_pred_hits++; break; }
        }
    }
    GO.pred_cnt[l] = 0;
}

static void go_trace_record(int l, int pos, const int32_t *ids, const float *wts, int K,
                            const float *ffn_inp, int is_decode) {
    if (!GO.trace_fp) return;
    // Compact binary record: magic(4) layer(4) pos(4) K(4) is_dec(4) ids[K] wts[K] pred_ids[K]
    int32_t hdr[5] = { 0x474F5452, l, pos, K, is_decode };
    int32_t pids[GO_MAX_TOPK];
    float   pwts[GO_MAX_TOPK];
    memset(pids, -1, sizeof(pids));
    if (l + 1 < GO.spec.nl && ffn_inp && GO.tmp_h_buf) {
        float *tmp_n = GO.tmp_h_buf;
        const TriPiGptOssLayer *Ln = &GO.layers[l + 1];
        v2_rmsnorm(ffn_inp, Ln->post_attn_norm, GO.spec.H, GO.spec.eps, tmp_n);
        go_route_one(tmp_n, Ln->router_w, Ln->router_b, GO.spec.H, GO.spec.NE, K, pids, pwts);
    }
    fwrite(hdr, sizeof(int32_t), 5, GO.trace_fp);
    fwrite(ids, sizeof(int32_t), (size_t)K, GO.trace_fp);
    fwrite(wts, sizeof(float),   (size_t)K, GO.trace_fp);
    fwrite(pids, sizeof(int32_t), (size_t)K, GO.trace_fp);
}

// Forward chunk of M tokens (1 <= M <= GO_MAX_PF) starting at pos0
static void go_forward_chunk(const int32_t *ids, int M, int pos0) {
    const TriPiGptOssSpec *s = &GO.spec;
    const int H = s->H, NH = s->NH, NKV = s->NKV, HD = s->HD;
    const int NE = s->NE, TOPK = s->TOPK, FF = s->FF;
    const int q_dim = GO.q_dim, kv_dim = GO.kv_dim;
    const size_t emb_rb = tripi_ggml_row_bytes(s->tok_embd_type, H);

    // Embed tokens
    for (int t = 0; t < M; t++) {
        tripi_dequant_row(s->tok_embd + (size_t)ids[t] * emb_rb, s->tok_embd_type, H, GO.x_buf + (size_t)t * H);
    }

    int32_t prev_top0 = -1;

    for (int l = 0; l < s->nl; l++) {
        const TriPiGptOssLayer *L = &GO.layers[l];

        // Capture Eagle3 tapped layer inputs (e.g. tap_layers = [24, 30, 36])
        for (int ti = 0; ti < 3; ti++) {
            if (s->tap_layers[ti] == l && GO.tap_buf) {
                for (int t = 0; t < M; t++) {
                    memcpy(GO.tap_buf + ((size_t)t * 3 + ti) * H, GO.x_buf + (size_t)t * H, (size_t)H * sizeof(float));
                }
            }
        }

        // 1. Attention RMSNorm
        for (int t = 0; t < M; t++) {
            v2_rmsnorm(GO.x_buf + (size_t)t * H, L->attn_norm, H, s->eps, GO.xn_buf + (size_t)t * H);
        }

        // 2. Q, K, V projections + biases
        v2_linear_batch(L->wq, L->tq, q_dim,  H, M, GO.xn_buf, GO.q_buf, q_dim);
        v2_linear_batch(L->wk, L->tk, kv_dim, H, M, GO.xn_buf, GO.k_buf, kv_dim);
        v2_linear_batch(L->wv, L->tv, kv_dim, H, M, GO.xn_buf, GO.v_buf, kv_dim);
        v2_lora_rt_apply(&GO.lora, l, TRIPI_LORA_Q, GO.xn_buf, H, M, GO.q_buf, q_dim);
        v2_lora_rt_apply(&GO.lora, l, TRIPI_LORA_K, GO.xn_buf, H, M, GO.k_buf, kv_dim);
        v2_lora_rt_apply(&GO.lora, l, TRIPI_LORA_V, GO.xn_buf, H, M, GO.v_buf, kv_dim);
        v2_lora_rt_apply_split3(&GO.lora, l, TRIPI_LORA_QKV, GO.xn_buf, H, M,
                                GO.q_buf, q_dim, q_dim, GO.k_buf, kv_dim, kv_dim, GO.v_buf, kv_dim, kv_dim);
        go_add_bias_rows(GO.q_buf, L->bq, M, q_dim);
        go_add_bias_rows(GO.k_buf, L->bk, M, kv_dim);
        go_add_bias_rows(GO.v_buf, L->bv, M, kv_dim);

        // 3. YaRN NeoX RoPE + write KV cache
        __fp16 *kl = GO.k_cache + (size_t)l * s->tmax * kv_dim;
        __fp16 *vl = GO.v_cache + (size_t)l * s->tmax * kv_dim;
        for (int t = 0; t < M; t++) {
            const int p = pos0 + t;
            go_apply_neox_rope(GO.q_buf + (size_t)t * q_dim,  NH,  HD, p, GO.rope_cos, GO.rope_sin);
            go_apply_neox_rope(GO.k_buf + (size_t)t * kv_dim, NKV, HD, p, GO.rope_cos, GO.rope_sin);
            v2_f32_to_f16_vec(GO.k_buf + (size_t)t * kv_dim, kl + (size_t)p * kv_dim, kv_dim);
            v2_f32_to_f16_vec(GO.v_buf + (size_t)t * kv_dim, vl + (size_t)p * kv_dim, kv_dim);
        }

        // 4. GQA Attention with SWA + attn_sinks
        GoAttnCtx ac = {
            GO.q_buf, kl, vl, L->attn_sinks, GO.attn_buf, GO.scores_buf,
            M, pos0, NH, NKV, HD, s->tmax, L->is_swa, s->swa_window,
            1.0f / sqrtf((float)HD)
        };
        v2_parallel(go_attn_task, &ac);

        // 5. Output projection + bias + residual -> ffn_inp (stored in x_buf)
        v2_linear_batch(L->wo, L->to, H, q_dim, M, GO.attn_buf, GO.o_buf, H);
        v2_lora_rt_apply(&GO.lora, l, TRIPI_LORA_O, GO.attn_buf, q_dim, M, GO.o_buf, H);
        go_add_bias_rows(GO.o_buf, L->bo, M, H);
        for (int t = 0; t < M; t++) {
            float *xt = GO.x_buf + (size_t)t * H;
            const float *ot = GO.o_buf + (size_t)t * H;
            for (int i = 0; i < H; i += 4) {
                vst1q_f32(xt + i, vaddq_f32(vld1q_f32(xt + i), vld1q_f32(ot + i)));
            }
        }

        // 6. Post-attention RMSNorm
        for (int t = 0; t < M; t++) {
            v2_rmsnorm(GO.x_buf + (size_t)t * H, L->post_attn_norm, H, s->eps, GO.xn_buf + (size_t)t * H);
        }

        // 7. MoE FFN (Decode M=1 | Verify M=2..32 | Prefill M>32)
        if (M == 1) {
            int32_t eids[GO_MAX_TOPK];
            float   ewts[GO_MAX_TOPK];
            go_route_one(GO.xn_buf, L->router_w, L->router_b, H, NE, TOPK, eids, ewts);

            // Publish routing event to shared observer/predictor (W10)
            if (GO.stream_policy) {
                TriPiRouteEvent rev = { l, pos0, TOPK, 1, eids, ewts, 0 };
                tripi_stream_policy_observe_route(GO.stream_policy, &rev);
            }

            // Update online Markov transition + prefetch stats + trace
            if (l > 0 && prev_top0 >= 0 && prev_top0 < GO_MAX_NE) {
                for (int k = 0; k < TOPK; k++) GO.markov_next[l - 1][prev_top0][k] = eids[k];
                GO.markov_valid[l - 1][prev_top0] = 1;
            }
            go_record_prefetch_accuracy(l, eids, TOPK);
            if (GO.trace_fp) go_trace_record(l, pos0, eids, ewts, TOPK, GO.x_buf, 1);

            if (GO.stream_store) {
                TriPiExpertView views[GO_MAX_TOPK];
                int n_hits = 0;
                (void)tripi_stream_expire_prefetch(GO.stream_store, l, eids, TOPK);
                if (tripi_stream_begin_batch(GO.stream_store, l, eids, TOPK, 0, views, &n_hits) != 0) {
                    GO.last_err = -1;
                    return;
                }
                // Queue layer l+1 prefetch right behind layer l misses on A520!
                go_issue_next_layer_prefetch(l, GO.x_buf, eids, TOPK);

                // Compute cache hits IMMEDIATELY while A520 fetches misses in parallel!
                uint8_t consumed[GO_MAX_TOPK] = {0};
                int n_done = 0;
                for (int j = 0; j < TOPK; j++) {
                    if (views[j].was_hit) {
                        go_run_expert_one(
                            L, H, FF, views[j].gate, views[j].up, views[j].down,
                            (const float *)views[j].gate_b, (const float *)views[j].up_b, (const float *)views[j].down_b,
                            GO.xn_buf, GO.exp_tmp + (size_t)j * H
                        );
                        consumed[j] = 1;
                        n_done++;
                    }
                }
                // Batched completion-driven execution: drain all currently ready missed experts per wave!
                while (n_done < TOPK) {
                    uint8_t rmask[GO_MAX_TOPK] = {0};
                    int n_ready = 0;
                    int wrc = tripi_stream_wait_ready(GO.stream_store, views, consumed, TOPK, rmask, &n_ready);
                    if (wrc < 0) {
                        (void)tripi_stream_wait_batch(GO.stream_store, views, TOPK);
                        tripi_stream_release_batch(GO.stream_store, views, TOPK);
                        GO.last_err = -2;
                        return;
                    }
                    if (wrc > 0 || n_ready <= 0) break;
                    for (int j = 0; j < TOPK; j++) {
                        if (!rmask[j]) continue;
                        go_run_expert_one(
                            L, H, FF, views[j].gate, views[j].up, views[j].down,
                            (const float *)views[j].gate_b, (const float *)views[j].up_b, (const float *)views[j].down_b,
                            GO.xn_buf, GO.exp_tmp + (size_t)j * H
                        );
                        consumed[j] = 1;
                        n_done++;
                    }
                }
                tripi_stream_release_batch(GO.stream_store, views, TOPK);

                // Deterministic rank-ordered FP32 accumulation + residual
                for (int i = 0; i < H; i += 4) {
                    float32x4_t acc = vld1q_f32(GO.x_buf + i);
                    for (int j = 0; j < TOPK; j++) {
                        acc = vfmaq_f32(acc, vdupq_n_f32(ewts[j]), vld1q_f32(GO.exp_tmp + (size_t)j * H + i));
                    }
                    vst1q_f32(GO.x_buf + i, acc);
                }
            } else {
                // Resident fallback (when all experts are mapped)
                for (int j = 0; j < TOPK; j++) {
                    int e = eids[j];
                    go_run_expert_one(
                        L, H, FF,
                        L->wgate_exps + (size_t)e * L->gate_stride,
                        L->wup_exps   + (size_t)e * L->up_stride,
                        L->wdown_exps + (size_t)e * L->down_stride,
                        L->bgate_exps ? L->bgate_exps + (size_t)e * FF : NULL,
                        L->bup_exps   ? L->bup_exps   + (size_t)e * FF : NULL,
                        L->bdown_exps ? L->bdown_exps + (size_t)e * H  : NULL,
                        GO.xn_buf, GO.exp_tmp + (size_t)j * H
                    );
                }
                for (int i = 0; i < H; i += 4) {
                    float32x4_t acc = vld1q_f32(GO.x_buf + i);
                    for (int j = 0; j < TOPK; j++) {
                        acc = vfmaq_f32(acc, vdupq_n_f32(ewts[j]), vld1q_f32(GO.exp_tmp + (size_t)j * H + i));
                    }
                    vst1q_f32(GO.x_buf + i, acc);
                }
            }
            prev_top0 = eids[0];
        } else {
            // M >= 2: Expert-major grouped execution (Verify M=2..32 OR Wave-Streaming Prefill M>32)
            int32_t *tok_eids = GO.tok_eids_buf;
            float   *tok_ewts = GO.tok_ewts_buf;
            int32_t exp_cnt[GO_MAX_NE];
            int32_t exp_off[GO_MAX_NE + 1];
            memset(exp_cnt, 0, (size_t)NE * sizeof(int32_t));

            for (int t = 0; t < M; t++) {
                go_route_one(GO.xn_buf + (size_t)t * H, L->router_w, L->router_b, H, NE, TOPK,
                             tok_eids + (size_t)t * GO_MAX_TOPK, tok_ewts + (size_t)t * GO_MAX_TOPK);
            }
            if (GO.in_verify && GO.spec_keep_rows >= 2 && GO.spec_keep_rows < M) {
                (void)tripi_spec_moe_mask_tail_strided(M, TOPK, GO_MAX_TOPK, GO.spec_keep_rows,
                                                       tok_eids, tok_ewts);
            }
            for (int t = 0; t < M; t++) {
                const int32_t *te = tok_eids + (size_t)t * GO_MAX_TOPK;
                const float   *tw = tok_ewts + (size_t)t * GO_MAX_TOPK;
                for (int k = 0; k < TOPK; k++) exp_cnt[te[k]]++;
                if (GO.trace_fp) go_trace_record(l, pos0 + t, te, tw, TOPK, GO.x_buf + (size_t)t * H, 0);
            }

            // Build CSR list of (token, weight) per expert
            int active_exps[GO_MAX_NE];
            int n_active = 0;
            int total_pairs = 0;
            for (int e = 0; e < NE; e++) {
                exp_off[e] = total_pairs;
                if (exp_cnt[e] > 0) active_exps[n_active++] = e;
                total_pairs += exp_cnt[e];
            }
            exp_off[NE] = total_pairs;

            int32_t *pair_tok = GO.pair_tok_buf;
            int32_t *pair_rnk = GO.pair_rnk_buf;
            float   *pair_wt  = GO.pair_wt_buf;
            int32_t exp_cur[GO_MAX_NE];
            memcpy(exp_cur, exp_off, (size_t)NE * sizeof(int32_t));
            for (int t = 0; t < M; t++) {
                const int32_t *te = tok_eids + (size_t)t * GO_MAX_TOPK;
                const float   *tw = tok_ewts + (size_t)t * GO_MAX_TOPK;
                for (int k = 0; k < TOPK; k++) {
                    int e = te[k];
                    int p = exp_cur[e]++;
                    pair_tok[p] = t;
                    pair_rnk[p] = k;
                    pair_wt[p]  = tw[k];
                }
            }

            const int use_rank = (M <= GO_RANK_MAX_M && GO.rank_out != NULL);
            if (!use_rank) memset(GO.moe_out, 0, (size_t)M * H * sizeof(float));

            if (GO.stream_store) {
                const int is_prefill = (M > 32);
                const int bypass = is_prefill ? GO.prefill_bypass : 0;
                // Wave size: for verify (M<=32), batch all active experts together (up to 32);
                // for prefill (M>32), double-buffered waves of W=4 experts (53 MB/wave) inside staging ring!
                const int wave_sz = is_prefill ? 4 : 32;

                if (is_prefill && n_active > wave_sz) {
                    // Double-buffered wave-streaming prefill: overlap NVMe read of wave w+1 with A720 compute of wave w!
                    TriPiExpertView wviews[2][8];
                    int wcnt[2] = {0, 0};
                    int whits[2] = {0, 0};
                    int wstart[2] = {0, 0};
                    int cur_b = 0;

                    wcnt[0] = (n_active < wave_sz) ? n_active : wave_sz;
                    wstart[0] = 0;
                    if (tripi_stream_begin_batch(GO.stream_store, l, active_exps, wcnt[0], bypass, wviews[0], &whits[0]) != 0) {
                        GO.last_err = -3;
                        return;
                    }

                    for (int base = 0; base < n_active; base += wave_sz) {
                        const int nxt_b = cur_b ^ 1;
                        const int nxt_base = base + wave_sz;
                        const int has_nxt = (nxt_base < n_active);
                        if (has_nxt) {
                            wcnt[nxt_b] = (n_active - nxt_base < wave_sz) ? (n_active - nxt_base) : wave_sz;
                            wstart[nxt_b] = nxt_base;
                            if (tripi_stream_begin_batch(GO.stream_store, l, active_exps + nxt_base, wcnt[nxt_b], bypass, wviews[nxt_b], &whits[nxt_b]) != 0) {
                                tripi_stream_wait_batch(GO.stream_store, wviews[cur_b], wcnt[cur_b]);
                                tripi_stream_release_batch(GO.stream_store, wviews[cur_b], wcnt[cur_b]);
                                GO.last_err = -4;
                                return;
                            }
                        }

                        // Compute any Tier-B hits in current wave first, then wait & compute misses!
                        for (int pass = 0; pass < 2; pass++) {
                            if (pass == 1 && whits[cur_b] < wcnt[cur_b]) {
                                if (tripi_stream_wait_batch(GO.stream_store, wviews[cur_b], wcnt[cur_b]) != 0) {
                                    tripi_stream_release_batch(GO.stream_store, wviews[cur_b], wcnt[cur_b]);
                                    if (has_nxt) {
                                        tripi_stream_wait_batch(GO.stream_store, wviews[nxt_b], wcnt[nxt_b]);
                                        tripi_stream_release_batch(GO.stream_store, wviews[nxt_b], wcnt[nxt_b]);
                                    }
                                    GO.last_err = -5;
                                    return;
                                }
                            }
                            for (int j = 0; j < wcnt[cur_b]; j++) {
                                const int want_hit = (pass == 0);
                                if ((wviews[cur_b][j].was_hit != 0) != want_hit) continue;
                                const int e = active_exps[wstart[cur_b] + j];
                                const int o0 = exp_off[e], cnt = exp_cnt[e];
                                for (int c = 0; c < cnt; c++) {
                                    memcpy(GO.exp_in + (size_t)c * H, GO.xn_buf + (size_t)pair_tok[o0 + c] * H, (size_t)H * sizeof(float));
                                }
                                go_run_expert_batch(
                                    L, H, FF, cnt,
                                    wviews[cur_b][j].gate, wviews[cur_b][j].up, wviews[cur_b][j].down,
                                    (const float *)wviews[cur_b][j].gate_b,
                                    (const float *)wviews[cur_b][j].up_b,
                                    (const float *)wviews[cur_b][j].down_b
                                );
                                for (int c = 0; c < cnt; c++) {
                                    const int tk = pair_tok[o0 + c];
                                    const float *src = GO.exp_down + (size_t)c * H;
                                    if (use_rank) {
                                        float *dst = GO.rank_out + ((size_t)tk * TOPK + pair_rnk[o0 + c]) * H;
                                        memcpy(dst, src, (size_t)H * sizeof(float));
                                    } else {
                                        float *dst = GO.moe_out + (size_t)tk * H;
                                        const float32x4_t vw = vdupq_n_f32(pair_wt[o0 + c]);
                                        for (int i = 0; i < H; i += 4) {
                                            vst1q_f32(dst + i, vfmaq_f32(vld1q_f32(dst + i), vw, vld1q_f32(src + i)));
                                        }
                                    }
                                }
                            }
                        }
                        tripi_stream_release_batch(GO.stream_store, wviews[cur_b], wcnt[cur_b]);
                        cur_b = nxt_b;
                    }
                } else {
                    // Batched union fetch (speculative verify M=2..32 or small active set)
                    for (int base = 0; base < n_active; base += wave_sz) {
                        const int cnt_w = (n_active - base < wave_sz) ? (n_active - base) : wave_sz;
                        TriPiExpertView views[32];
                        int n_hits = 0;
                        if (tripi_stream_begin_batch(GO.stream_store, l, active_exps + base, cnt_w, bypass, views, &n_hits) != 0) {
                            GO.last_err = -6;
                            return;
                        }
                        // On last chunk of verify batch, prefetch layer l+1 for last token!
                        if (!is_prefill && base + cnt_w >= n_active) {
                            go_issue_next_layer_prefetch(l, GO.x_buf + (size_t)(M - 1) * H,
                                                         tok_eids + (size_t)(M - 1) * GO_MAX_TOPK, TOPK);
                        }
                        for (int pass = 0; pass < 2; pass++) {
                            if (pass == 1 && n_hits < cnt_w) {
                                if (tripi_stream_wait_batch(GO.stream_store, views, cnt_w) != 0) {
                                    tripi_stream_release_batch(GO.stream_store, views, cnt_w);
                                    GO.last_err = -7;
                                    return;
                                }
                            }
                            for (int j = 0; j < cnt_w; j++) {
                                const int want_hit = (pass == 0);
                                if ((views[j].was_hit != 0) != want_hit) continue;
                                const int e = active_exps[base + j];
                                const int o0 = exp_off[e], cnt = exp_cnt[e];
                                for (int c = 0; c < cnt; c++) {
                                    memcpy(GO.exp_in + (size_t)c * H, GO.xn_buf + (size_t)pair_tok[o0 + c] * H, (size_t)H * sizeof(float));
                                }
                                go_run_expert_batch(
                                    L, H, FF, cnt,
                                    views[j].gate, views[j].up, views[j].down,
                                    (const float *)views[j].gate_b,
                                    (const float *)views[j].up_b,
                                    (const float *)views[j].down_b
                                );
                                for (int c = 0; c < cnt; c++) {
                                    const int tk = pair_tok[o0 + c];
                                    const float *src = GO.exp_down + (size_t)c * H;
                                    if (use_rank) {
                                        float *dst = GO.rank_out + ((size_t)tk * TOPK + pair_rnk[o0 + c]) * H;
                                        memcpy(dst, src, (size_t)H * sizeof(float));
                                    } else {
                                        float *dst = GO.moe_out + (size_t)tk * H;
                                        const float32x4_t vw = vdupq_n_f32(pair_wt[o0 + c]);
                                        for (int i = 0; i < H; i += 4) {
                                            vst1q_f32(dst + i, vfmaq_f32(vld1q_f32(dst + i), vw, vld1q_f32(src + i)));
                                        }
                                    }
                                }
                            }
                        }
                        tripi_stream_release_batch(GO.stream_store, views, cnt_w);
                    }
                }
            } else {
                // Resident expert-major batch
                for (int a = 0; a < n_active; a++) {
                    const int e = active_exps[a];
                    const int o0 = exp_off[e], cnt = exp_cnt[e];
                    for (int c = 0; c < cnt; c++) {
                        memcpy(GO.exp_in + (size_t)c * H, GO.xn_buf + (size_t)pair_tok[o0 + c] * H, (size_t)H * sizeof(float));
                    }
                    go_run_expert_batch(
                        L, H, FF, cnt,
                        L->wgate_exps + (size_t)e * L->gate_stride,
                        L->wup_exps   + (size_t)e * L->up_stride,
                        L->wdown_exps + (size_t)e * L->down_stride,
                        L->bgate_exps ? L->bgate_exps + (size_t)e * FF : NULL,
                        L->bup_exps   ? L->bup_exps   + (size_t)e * FF : NULL,
                        L->bdown_exps ? L->bdown_exps + (size_t)e * H  : NULL
                    );
                    for (int c = 0; c < cnt; c++) {
                        const int tk = pair_tok[o0 + c];
                        const float *src = GO.exp_down + (size_t)c * H;
                        if (use_rank) {
                            float *dst = GO.rank_out + ((size_t)tk * TOPK + pair_rnk[o0 + c]) * H;
                            memcpy(dst, src, (size_t)H * sizeof(float));
                        } else {
                            float *dst = GO.moe_out + (size_t)tk * H;
                            const float32x4_t vw = vdupq_n_f32(pair_wt[o0 + c]);
                            for (int i = 0; i < H; i += 4) {
                                vst1q_f32(dst + i, vfmaq_f32(vld1q_f32(dst + i), vw, vld1q_f32(src + i)));
                            }
                        }
                    }
                }
            }

            // Residual add (bit-exact rank order when M <= GO_RANK_MAX_M!)
            if (use_rank) {
                for (int t = 0; t < M; t++) {
                    float *xt = GO.x_buf + (size_t)t * H;
                    const float *tw = tok_ewts + (size_t)t * GO_MAX_TOPK;
                    for (int i = 0; i < H; i += 4) {
                        float32x4_t acc = vld1q_f32(xt + i);
                        for (int j = 0; j < TOPK; j++) {
                            const float *rj = GO.rank_out + ((size_t)t * TOPK + j) * H;
                            acc = vfmaq_f32(acc, vdupq_n_f32(tw[j]), vld1q_f32(rj + i));
                        }
                        vst1q_f32(xt + i, acc);
                    }
                }
            } else {
                for (int t = 0; t < M; t++) {
                    float *xt = GO.x_buf + (size_t)t * H;
                    const float *mt = GO.moe_out + (size_t)t * H;
                    for (int i = 0; i < H; i += 4) {
                        vst1q_f32(xt + i, vaddq_f32(vld1q_f32(xt + i), vld1q_f32(mt + i)));
                    }
                }
            }
        }
    }

    // Capture Eagle3 tapped layer == nl (output of last layer, before output_norm!)
    for (int ti = 0; ti < 3; ti++) {
        if (s->tap_layers[ti] == s->nl && GO.tap_buf) {
            for (int t = 0; t < M; t++) {
                memcpy(GO.tap_buf + ((size_t)t * 3 + ti) * H, GO.x_buf + (size_t)t * H, (size_t)H * sizeof(float));
            }
        }
    }
    GO.last_n = M;
}

static void go_free_partial(void) {
    if (GO.stream_policy) { tripi_stream_policy_destroy(GO.stream_policy); GO.stream_policy = NULL; }
    if (GO.trace_fp) { fclose(GO.trace_fp); GO.trace_fp = NULL; }
    free(GO.layers);
    free(GO.rope_cos); free(GO.rope_sin);
    free(GO.k_cache);  free(GO.v_cache);
    free(GO.x_buf);    free(GO.xn_buf);
    free(GO.q_buf);    free(GO.k_buf);    free(GO.v_buf);
    free(GO.attn_buf); free(GO.o_buf);    free(GO.moe_out);
    free(GO.exp_gate); free(GO.exp_up);
    free(GO.exp_in);   free(GO.exp_down); free(GO.exp_tmp); free(GO.rank_out);
    free(GO.scores_buf);
    free(GO.tmp_h_buf);
    free(GO.tok_eids_buf); free(GO.tok_ewts_buf);
    free(GO.pair_tok_buf); free(GO.pair_rnk_buf); free(GO.pair_wt_buf);
    free(GO.tap_buf);
    free(GO.trans_table);
    v2_lora_rt_free(&GO.lora);
    memset(&GO, 0, sizeof(GO));
}

int tripi_v2_gptoss_init(const TriPiGptOssSpec *spec) {
    if (!spec || !spec->layers) return -1;
    const int nl = spec->nl, H = spec->H, NH = spec->NH, NKV = spec->NKV, HD = spec->HD;
    const int FF = spec->FF, tmax = spec->tmax;
    if (nl <= 0 || nl > GO_MAX_NL) return -1;
    if (H <= 0 || H > V2_MAX_K || (H & 3) != 0) return -1;
    if (HD <= 0 || (HD & 7) != 0) return -1;
    if (NH <= 0 || NKV <= 0 || (NH % NKV) != 0 || NH > V2_MAX_K / HD) return -1;
    if (FF <= 0 || FF > V2_MAX_K) return -1;
    if (spec->NE <= 0 || spec->NE > GO_MAX_NE) return -1;
    if (spec->TOPK <= 0 || spec->TOPK > GO_MAX_TOPK || spec->TOPK > spec->NE) return -1;
    if (tmax <= 0 || spec->vocab <= 0) return -1;

    const int q_dim = NH * HD;
    const int kv_dim = NKV * HD;
    const int half_d = HD / 2;
    if ((size_t)tmax > SIZE_MAX / ((size_t)nl * (size_t)kv_dim * sizeof(__fp16))) return -1;
    if ((size_t)tmax > SIZE_MAX / ((size_t)V2_MAX_THREADS * sizeof(float))) return -1;

    tripi_v2_gptoss_free();
    memset(&GO, 0, sizeof(GO));
    GO.spec = *spec;
    GO.q_dim = q_dim;
    GO.kv_dim = kv_dim;
    GO.n_rep = NH / NKV;
    GO.half_d = half_d;

    GO.layers = (TriPiGptOssLayer *)calloc((size_t)nl, sizeof(TriPiGptOssLayer));
    if (!GO.layers) goto fail;
    memcpy(GO.layers, spec->layers, (size_t)nl * sizeof(TriPiGptOssLayer));
    GO.spec.layers = GO.layers;

    GO.rope_cos = (float *)v2_aligned_alloc((size_t)tmax * (size_t)GO.half_d * sizeof(float));
    GO.rope_sin = (float *)v2_aligned_alloc((size_t)tmax * (size_t)GO.half_d * sizeof(float));
    if (!GO.rope_cos || !GO.rope_sin) goto fail;
    if (go_build_yarn_tables(
            tmax, HD, spec->rope_theta, spec->rope_factor, spec->rope_orig_ctx,
            spec->yarn_beta_fast, spec->yarn_beta_slow, spec->yarn_attn_factor, spec->yarn_log_mul,
            GO.rope_cos, GO.rope_sin
        ) != 0) goto fail;

    GO.k_cache      = (__fp16 *)v2_aligned_alloc((size_t)nl * (size_t)tmax * (size_t)GO.kv_dim * sizeof(__fp16));
    GO.v_cache      = (__fp16 *)v2_aligned_alloc((size_t)nl * (size_t)tmax * (size_t)GO.kv_dim * sizeof(__fp16));
    GO.x_buf        = (float *)v2_aligned_alloc((size_t)GO_MAX_PF * (size_t)H * sizeof(float));
    GO.xn_buf       = (float *)v2_aligned_alloc((size_t)GO_MAX_PF * (size_t)H * sizeof(float));
    GO.q_buf        = (float *)v2_aligned_alloc((size_t)GO_MAX_PF * (size_t)GO.q_dim * sizeof(float));
    GO.k_buf        = (float *)v2_aligned_alloc((size_t)GO_MAX_PF * (size_t)GO.kv_dim * sizeof(float));
    GO.v_buf        = (float *)v2_aligned_alloc((size_t)GO_MAX_PF * (size_t)GO.kv_dim * sizeof(float));
    GO.attn_buf     = (float *)v2_aligned_alloc((size_t)GO_MAX_PF * (size_t)GO.q_dim * sizeof(float));
    GO.o_buf        = (float *)v2_aligned_alloc((size_t)GO_MAX_PF * (size_t)H * sizeof(float));
    GO.moe_out      = (float *)v2_aligned_alloc((size_t)GO_MAX_PF * (size_t)H * sizeof(float));
    GO.exp_gate     = (float *)v2_aligned_alloc((size_t)GO_MAX_PF * (size_t)FF * sizeof(float));
    GO.exp_up       = (float *)v2_aligned_alloc((size_t)GO_MAX_PF * (size_t)FF * sizeof(float));
    GO.exp_in       = (float *)v2_aligned_alloc((size_t)GO_MAX_PF * (size_t)H * sizeof(float));
    GO.exp_down     = (float *)v2_aligned_alloc((size_t)GO_MAX_PF * (size_t)H * sizeof(float));
    GO.exp_tmp      = (float *)v2_aligned_alloc((size_t)GO_MAX_TOPK * (size_t)H * sizeof(float));
    GO.rank_out     = (float *)v2_aligned_alloc((size_t)GO_RANK_MAX_M * (size_t)spec->TOPK * (size_t)H * sizeof(float));
    GO.scores_buf   = (float *)v2_aligned_alloc((size_t)V2_MAX_THREADS * (size_t)tmax * sizeof(float));
    GO.tmp_h_buf    = (float *)v2_aligned_alloc((size_t)H * sizeof(float));
    GO.tok_eids_buf = (int32_t *)v2_aligned_alloc((size_t)GO_MAX_PF * (size_t)GO_MAX_TOPK * sizeof(int32_t));
    GO.tok_ewts_buf = (float   *)v2_aligned_alloc((size_t)GO_MAX_PF * (size_t)GO_MAX_TOPK * sizeof(float));
    GO.pair_tok_buf = (int32_t *)v2_aligned_alloc((size_t)GO_MAX_PF * (size_t)GO_MAX_TOPK * sizeof(int32_t));
    GO.pair_rnk_buf = (int32_t *)v2_aligned_alloc((size_t)GO_MAX_PF * (size_t)GO_MAX_TOPK * sizeof(int32_t));
    GO.pair_wt_buf  = (float   *)v2_aligned_alloc((size_t)GO_MAX_PF * (size_t)GO_MAX_TOPK * sizeof(float));
    if (!GO.k_cache || !GO.v_cache || !GO.x_buf || !GO.xn_buf || !GO.q_buf ||
        !GO.k_buf || !GO.v_buf || !GO.attn_buf || !GO.o_buf || !GO.moe_out ||
        !GO.exp_gate || !GO.exp_up || !GO.exp_in || !GO.exp_down || !GO.exp_tmp ||
        !GO.rank_out || !GO.scores_buf || !GO.tmp_h_buf ||
        !GO.tok_eids_buf || !GO.tok_ewts_buf || !GO.pair_tok_buf || !GO.pair_rnk_buf || !GO.pair_wt_buf) {
        goto fail;
    }
    if (spec->tap_layers[0] >= 0) {
        GO.tap_buf = (float *)v2_aligned_alloc((size_t)GO_MAX_PF * 3u * (size_t)H * sizeof(float));
        if (!GO.tap_buf) goto fail;
    }

    GO.prefill_bypass = 1;
    GO.active = 1;
    return 0;

fail:
    go_free_partial();
    return -1;
}

void tripi_v2_gptoss_free(void) {
    if (!GO.active) return;
    go_free_partial();
}

int tripi_v2_gptoss_set_lora(const TriPiLoraSpec *spec) {
    if (!GO.active) return -1;
    if (!spec || spec->nl <= 0 || !spec->layers) { v2_lora_rt_free(&GO.lora); return 0; }
    if (spec->nl > GO.spec.nl) return -1;
    const TriPiGptOssSpec *gs = &GO.spec;
    const int q_dim = GO.q_dim, kv_dim = GO.kv_dim, qkv_dim = q_dim + 2 * kv_dim;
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
    return v2_lora_rt_init(&GO.lora, spec, GO.spec.nl);
}

int tripi_v2_gptoss_set_lora_scale(float scale_mult) {
    if (!GO.active) return -1;
    return v2_lora_rt_set_scale(&GO.lora, scale_mult);
}

void tripi_v2_gptoss_reset_kv(void) {
    if (!GO.active) return;
    memset(GO.markov_valid, 0, sizeof(GO.markov_valid));
    memset(GO.pred_cnt, 0, sizeof(GO.pred_cnt));
    if (GO.stream_policy) tripi_stream_policy_reset(GO.stream_policy);
    GO.last_err = 0;
    GO.last_n = 0;
}

void tripi_v2_gptoss_set_stream_store(TriPiStreamStore *store, int prefetch_mode, int prefill_bypass) {
    GO.stream_store = store;
    GO.prefetch_mode = prefetch_mode;
    GO.prefill_bypass = prefill_bypass;
    if (GO.stream_policy) {
        tripi_stream_policy_destroy(GO.stream_policy);
        GO.stream_policy = NULL;
    }
    if (store && GO.active && GO.spec.nl > 0 && GO.spec.NE > 0) {
        TriPiStreamStats st;
        tripi_stream_get_stats(store, &st);
        uint32_t exp_b = (st.arena_slots > 0 && st.arena_bytes > 0)
            ? (uint32_t)(st.arena_bytes / (uint64_t)st.arena_slots)
            : (13u * 1024u * 1024u);
        TriPiStreamPolicyConfig pcfg;
        tripi_stream_policy_config_default(
            &pcfg, TRIPI_STREAM_MODEL_GPTOSS, GO.spec.nl, GO.spec.NE, GO.spec.TOPK, exp_b
        );
        tripi_stream_policy_apply_env(&pcfg);
        GO.stream_policy = tripi_stream_policy_create(&pcfg);
        if (GO.stream_policy && GO.trans_table && GO.trans_nl > 1) {
            tripi_stream_policy_set_transition_table(
                GO.stream_policy,
                (const TriPiStreamTransitionEntry *)GO.trans_table,
                GO.trans_nl, GO.trans_ne, GO.trans_k, GO.trans_min_prob_q15
            );
        }
    }
}

void tripi_v2_gptoss_set_prefetch_lookahead(int max_lookahead) {
    if (GO.stream_policy) {
        tripi_stream_policy_set_max_lookahead(GO.stream_policy, max_lookahead);
    }
}

int tripi_v2_gptoss_set_transition_table(
    const TriPiTransitionEntry *entries, int n_layers, int n_experts, int top_k, uint16_t min_prob_q15
) {
    free(GO.trans_table);
    GO.trans_table = NULL;
    GO.trans_nl = GO.trans_ne = GO.trans_k = 0;
    GO.trans_min_prob_q15 = 0;
    if (GO.stream_policy) {
        tripi_stream_policy_set_transition_table(GO.stream_policy, NULL, 0, 0, 0, 0);
    }
    if (!entries || n_layers <= 1 || n_experts <= 0 || top_k <= 0) return 0;
    size_t count = (size_t)(n_layers - 1) * (size_t)n_experts * (size_t)top_k;
    GO.trans_table = (TriPiTransitionEntry *)malloc(count * sizeof(TriPiTransitionEntry));
    if (!GO.trans_table) return -1;
    memcpy(GO.trans_table, entries, count * sizeof(TriPiTransitionEntry));
    GO.trans_nl = n_layers;
    GO.trans_ne = n_experts;
    GO.trans_k = top_k;
    GO.trans_min_prob_q15 = min_prob_q15;
    if (GO.stream_policy) {
        tripi_stream_policy_set_transition_table(
            GO.stream_policy,
            (const TriPiStreamTransitionEntry *)GO.trans_table,
            n_layers, n_experts, top_k, min_prob_q15
        );
    }
    return 0;
}

int  tripi_v2_gptoss_get_last_error(void) { return GO.last_err; }
void tripi_v2_gptoss_clear_error(void) { GO.last_err = 0; }

int tripi_v2_gptoss_set_trace(const char *path) {
    if (GO.trace_fp) { fclose(GO.trace_fp); GO.trace_fp = NULL; }
    if (!path || !path[0]) return 0;
    GO.trace_fp = fopen(path, "wb");
    return GO.trace_fp ? 0 : -1;
}

void tripi_v2_gptoss_get_prefetch_stats(uint64_t *pred_total, uint64_t *pred_hits, uint64_t *actual_total) {
    if (GO.stream_policy) {
        TriPiStreamPolicyStats ps;
        tripi_stream_policy_get_stats(GO.stream_policy, &ps);
        if (pred_total)   *pred_total   = ps.pred_total;
        if (pred_hits)    *pred_hits    = ps.pred_hits;
        if (actual_total) *actual_total = ps.actual_total;
        return;
    }
    if (pred_total)   *pred_total   = GO.pf_pred_total;
    if (pred_hits)    *pred_hits    = GO.pf_pred_hits;
    if (actual_total) *actual_total = GO.pf_actual_total;
}

void tripi_v2_gptoss_get_policy_stats(TriPiStreamPolicyStats *out) {
    if (!out) return;
    if (GO.stream_policy) {
        if (GO.stream_store) {
            TriPiStreamStats ss;
            tripi_stream_get_stats(GO.stream_store, &ss);
            tripi_stream_policy_sync_stats(GO.stream_policy, &ss, -1.0);
        }
        tripi_stream_policy_get_stats(GO.stream_policy, out);
    } else {
        memset(out, 0, sizeof(*out));
    }
}

void tripi_v2_gptoss_reset_prefetch_stats(void) {
    GO.pf_pred_total = GO.pf_pred_hits = GO.pf_actual_total = 0;
    if (GO.stream_policy) tripi_stream_policy_reset_stats(GO.stream_policy);
    if (GO.stream_store)  tripi_stream_reset_stall_window(GO.stream_store);
}

int32_t tripi_v2_gptoss_prefill(const int32_t *ids, int n, int pos0, float *out_h_opt, int do_head) {
    const TriPiGptOssSpec *s = &GO.spec;
    if (!GO.active || !ids || n <= 0 || pos0 < 0 || n > s->tmax - pos0) {
        GO.last_err = -2;
        return -1;
    }
    for (int i = 0; i < n; i++) {
        if (ids[i] < 0 || ids[i] >= s->vocab) {
            GO.last_err = -2;
            return -1;
        }
    }
    int done = 0;
    while (done < n) {
        int cur = n - done;
        if (cur > GO_MAX_PF) cur = GO_MAX_PF;
        go_forward_chunk(ids + done, cur, pos0 + done);
        if (GO.last_err != 0) return -1;
        done += cur;
    }
    const float *last_x = GO.x_buf + (size_t)(GO.last_n - 1) * s->H;
    float *h_norm = GO.tmp_h_buf;
    v2_rmsnorm(last_x, s->output_norm, s->H, s->eps, h_norm);
    if (out_h_opt) memcpy(out_h_opt, h_norm, (size_t)s->H * sizeof(float));
    if (!do_head) return -1;
    return v2_run_head_slice(s->output_w, s->output_type, s->vocab, s->H, h_norm, 0, s->vocab, NULL, NULL);
}

int32_t tripi_v2_gptoss_step(int32_t tok, int pos, float *out_h_opt, int head_r0, int head_r1, float *out_best_val) {
    const TriPiGptOssSpec *s = &GO.spec;
    if (!GO.active || pos < 0 || pos >= s->tmax || tok < 0 || tok >= s->vocab) {
        GO.last_err = -2;
        return -1;
    }
    go_forward_chunk(&tok, 1, pos);
    if (GO.last_err != 0) return -1;
    float *h_norm = GO.tmp_h_buf;
    v2_rmsnorm(GO.x_buf, s->output_norm, s->H, s->eps, h_norm);
    if (out_h_opt) memcpy(out_h_opt, h_norm, (size_t)s->H * sizeof(float));
    if (head_r1 <= head_r0) return -1;
    return v2_run_head_slice(s->output_w, s->output_type, s->vocab, s->H, h_norm, head_r0, head_r1, out_best_val, NULL);
}

void tripi_v2_gptoss_logits(const float *h_final, float *out_logits) {
    const TriPiGptOssSpec *s = &GO.spec;
    v2_run_head_slice(s->output_w, s->output_type, s->vocab, s->H, h_final, 0, s->vocab, NULL, out_logits);
}

void tripi_v2_gptoss_verify_batch(const int32_t *ids, int M_tok, int pos0, int32_t *out_argmax, float *out_h_opt) {
    const TriPiGptOssSpec *s = &GO.spec;
    if (!GO.active || !ids || M_tok <= 0 || M_tok > GO_MAX_PF || pos0 < 0 || M_tok > s->tmax - pos0) {
        GO.last_err = -2;
        if (out_argmax && M_tok > 0) {
            for (int i = 0; i < M_tok; i++) out_argmax[i] = -1;
        }
        return;
    }
    for (int i = 0; i < M_tok; i++) {
        if (ids[i] < 0 || ids[i] >= s->vocab) {
            GO.last_err = -2;
            if (out_argmax) {
                for (int j = 0; j < M_tok; j++) out_argmax[j] = -1;
            }
            return;
        }
    }
    GO.in_verify = 1;
    GO.spec_keep_rows = 0; /* GPT-OSS masking remains disabled until full non-KV snapshot/restore exists */
    go_forward_chunk(ids, M_tok, pos0);
    GO.in_verify = 0;
    GO.spec_keep_rows = 0;
    if (GO.last_err != 0) {
        if (out_argmax) {
            for (int i = 0; i < M_tok; i++) out_argmax[i] = -1;
        }
        return;
    }
    for (int t = 0; t < M_tok; t++) {
        v2_rmsnorm(GO.x_buf + (size_t)t * s->H, s->output_norm, s->H, s->eps, GO.xn_buf + (size_t)t * s->H);
    }
    if (out_h_opt) memcpy(out_h_opt, GO.xn_buf, (size_t)M_tok * s->H * sizeof(float));
    if (out_argmax) {
        // Note: v2_run_head_batch_argmax handles up to M_tok <= 16 per chunk
        int done = 0;
        while (done < M_tok) {
            int cur = (M_tok - done > 16) ? 16 : (M_tok - done);
            v2_run_head_batch_argmax(s->output_w, s->output_type, s->vocab, s->H,
                                     GO.xn_buf + (size_t)done * s->H, cur, out_argmax + done);
            done += cur;
        }
    }
}

int tripi_v2_gptoss_get_eagle3_feats(int row, float *out_3h) {
    if (!GO.active || !GO.tap_buf || !out_3h) return -1;
    if (row < 0) row = GO.last_n - 1;
    if (row < 0 || row >= GO.last_n) return -1;
    memcpy(out_3h, GO.tap_buf + (size_t)row * (3 * GO.spec.H), (size_t)(3 * GO.spec.H) * sizeof(float));
    return 0;
}

// ============================================================================
// Native Eagle3 1-Layer Speculative Drafter (matching llama.cpp src/models/eagle3.cpp)
// ============================================================================
typedef struct {
    int             active;
    TriPiEagle3Spec spec;
    int             q_dim, kv_dim, half_d;
    float          *rope_cos;
    float          *rope_sin;
    __fp16         *k_cache;    // [tmax, kv_dim]
    __fp16         *v_cache;    // [tmax, kv_dim]
    float          *cat_buf;    // [GO_MAX_PF, 2 * H]
    float          *q_buf;      // [GO_MAX_PF, q_dim]
    float          *k_buf;      // [GO_MAX_PF, kv_dim]
    float          *v_buf;      // [GO_MAX_PF, kv_dim]
    float          *attn_buf;   // [GO_MAX_PF, q_dim]
    float          *h_buf;      // [GO_MAX_PF, H]
    float          *ff_gate;    // [GO_MAX_PF, FF]
    float          *ff_up;      // [GO_MAX_PF, FF]
    float          *enc_tmp;    // [GO_MAX_PF, H_in_enc]
    float          *scores_buf; // [V2_MAX_THREADS, tmax]
    float          *e_tmp;      // [H]
    float          *ffn_inp;    // [H]
    float          *h_norm;     // [H]
} TriPiEagle3State;

static TriPiEagle3State g_default_e3_state;
static _Thread_local TriPiEagle3State *g_cur_e3_state = &g_default_e3_state;
#define E3 (*g_cur_e3_state)

TriPiV2GptOssCtx *tripi_v2_gptoss_ctx_create(void) {
    TriPiV2GptOssCtx *ctx = (TriPiV2GptOssCtx *)v2_aligned_calloc(sizeof(TriPiV2GptOssCtx));
    if (!ctx) return NULL;
    ctx->e3_buf = calloc(1, sizeof(TriPiEagle3State));
    if (!ctx->e3_buf) {
        free(ctx);
        return NULL;
    }
    return ctx;
}

TriPiV2GptOssCtx *tripi_v2_gptoss_ctx_bind(TriPiV2GptOssCtx *ctx) {
    TriPiV2GptOssCtx *prev = (g_cur_go_ctx == &g_default_go_ctx) ? NULL : g_cur_go_ctx;
    g_cur_go_ctx   = ctx ? ctx : &g_default_go_ctx;
    g_cur_ABUF     = &g_cur_go_ctx->act_buf;
    g_cur_e3_state = (ctx && ctx->e3_buf) ? (TriPiEagle3State *)ctx->e3_buf : &g_default_e3_state;
    return prev;
}

void tripi_v2_gptoss_ctx_destroy(TriPiV2GptOssCtx *ctx) {
    if (!ctx) return;
    V2ActBuf *prev_abuf = g_cur_ABUF;
    TriPiV2GptOssCtx *prev = tripi_v2_gptoss_ctx_bind(ctx);
    tripi_v2_eagle3_free();
    tripi_v2_gptoss_free();
    tripi_v2_gptoss_ctx_bind(prev == ctx ? NULL : prev);
    if (prev_abuf && prev_abuf != &ctx->act_buf) {
        g_cur_ABUF = prev_abuf;
    }
    free(ctx->e3_buf);
    free(ctx);
}

static void e3_free_partial(void) {
    free(E3.rope_cos); free(E3.rope_sin);
    free(E3.k_cache);  free(E3.v_cache);
    free(E3.cat_buf);  free(E3.q_buf); free(E3.k_buf); free(E3.v_buf);
    free(E3.attn_buf); free(E3.h_buf);
    free(E3.ff_gate);  free(E3.ff_up);
    free(E3.enc_tmp);  free(E3.scores_buf);
    free(E3.e_tmp);    free(E3.ffn_inp); free(E3.h_norm);
    memset(&E3, 0, sizeof(E3));
}

int tripi_v2_eagle3_init(const TriPiEagle3Spec *spec) {
    if (!spec) return -1;
    if (spec->H <= 0 || spec->H > V2_MAX_K / 2 || (spec->H & 3) != 0) return -1;
    if (spec->H_in_enc <= 0 || spec->H_in_enc > V2_MAX_K) return -1;
    if (spec->HD <= 0 || (spec->HD & 7) != 0) return -1;
    if (spec->NH <= 0 || spec->NKV <= 0 || (spec->NH % spec->NKV) != 0 || spec->NH > V2_MAX_K / spec->HD) return -1;
    if (spec->FF <= 0 || spec->FF > V2_MAX_K) return -1;
    if (spec->tmax <= 0 || spec->vocab <= 0) return -1;

    const int q_dim = spec->NH * spec->HD;
    const int kv_dim = spec->NKV * spec->HD;
    if ((size_t)spec->tmax > SIZE_MAX / ((size_t)kv_dim * sizeof(__fp16))) return -1;
    if ((size_t)spec->tmax > SIZE_MAX / ((size_t)V2_MAX_THREADS * sizeof(float))) return -1;

    tripi_v2_eagle3_free();
    memset(&E3, 0, sizeof(E3));
    E3.spec = *spec;
    E3.q_dim = q_dim;
    E3.kv_dim = kv_dim;
    E3.half_d = spec->HD / 2;

    E3.rope_cos = (float *)v2_aligned_alloc((size_t)spec->tmax * (size_t)E3.half_d * sizeof(float));
    E3.rope_sin = (float *)v2_aligned_alloc((size_t)spec->tmax * (size_t)E3.half_d * sizeof(float));
    if (!E3.rope_cos || !E3.rope_sin) goto fail;
    if (go_build_yarn_tables(
            spec->tmax, spec->HD, spec->rope_theta, spec->rope_factor, spec->rope_orig_ctx,
            spec->yarn_beta_fast, spec->yarn_beta_slow, spec->yarn_attn_factor, spec->yarn_log_mul,
            E3.rope_cos, E3.rope_sin
        ) != 0) goto fail;

    E3.k_cache    = (__fp16 *)v2_aligned_alloc((size_t)spec->tmax * (size_t)E3.kv_dim * sizeof(__fp16));
    E3.v_cache    = (__fp16 *)v2_aligned_alloc((size_t)spec->tmax * (size_t)E3.kv_dim * sizeof(__fp16));
    E3.cat_buf    = (float *)v2_aligned_alloc((size_t)GO_MAX_PF * (size_t)(2 * spec->H) * sizeof(float));
    E3.q_buf      = (float *)v2_aligned_alloc((size_t)GO_MAX_PF * (size_t)E3.q_dim * sizeof(float));
    E3.k_buf      = (float *)v2_aligned_alloc((size_t)GO_MAX_PF * (size_t)E3.kv_dim * sizeof(float));
    E3.v_buf      = (float *)v2_aligned_alloc((size_t)GO_MAX_PF * (size_t)E3.kv_dim * sizeof(float));
    E3.attn_buf   = (float *)v2_aligned_alloc((size_t)GO_MAX_PF * (size_t)E3.q_dim * sizeof(float));
    E3.h_buf      = (float *)v2_aligned_alloc((size_t)GO_MAX_PF * (size_t)spec->H * sizeof(float));
    E3.ff_gate    = (float *)v2_aligned_alloc((size_t)GO_MAX_PF * (size_t)spec->FF * sizeof(float));
    E3.ff_up      = (float *)v2_aligned_alloc((size_t)GO_MAX_PF * (size_t)spec->FF * sizeof(float));
    E3.enc_tmp    = (float *)v2_aligned_alloc((size_t)GO_MAX_PF * (size_t)spec->H_in_enc * sizeof(float));
    E3.scores_buf = (float *)v2_aligned_alloc((size_t)V2_MAX_THREADS * (size_t)spec->tmax * sizeof(float));
    E3.e_tmp      = (float *)v2_aligned_alloc((size_t)spec->H * sizeof(float));
    E3.ffn_inp    = (float *)v2_aligned_alloc((size_t)spec->H * sizeof(float));
    E3.h_norm     = (float *)v2_aligned_alloc((size_t)spec->H * sizeof(float));
    if (!E3.k_cache || !E3.v_cache || !E3.cat_buf || !E3.q_buf || !E3.k_buf || !E3.v_buf ||
        !E3.attn_buf || !E3.h_buf || !E3.ff_gate || !E3.ff_up || !E3.enc_tmp || !E3.scores_buf ||
        !E3.e_tmp || !E3.ffn_inp || !E3.h_norm) {
        goto fail;
    }
    E3.active = 1;
    return 0;

fail:
    e3_free_partial();
    return -1;
}

void tripi_v2_eagle3_free(void) {
    if (!E3.active) return;
    e3_free_partial();
}

void tripi_v2_eagle3_reset_kv(void) {
    // Causal KV overwrites on next pos0=0 write
}

void tripi_v2_eagle3_encode(const float *feats_3h, int M, float *out_g) {
    if (!E3.active || !feats_3h || !out_g || M <= 0) return;
    const TriPiEagle3Spec *s = &E3.spec;
    int done = 0;
    while (done < M) {
        int cur = (M - done > GO_MAX_PF) ? GO_MAX_PF : (M - done);
        const float *inp = feats_3h + (size_t)done * s->H_in_enc;
        if (s->norm_before_fc && s->enc_norm) {
            for (int t = 0; t < cur; t++) {
                v2_rmsnorm(inp + (size_t)t * s->H_in_enc, s->enc_norm, s->H_in_enc, s->eps,
                           E3.enc_tmp + (size_t)t * s->H_in_enc);
            }
            v2_linear_batch(s->fc_w, s->t_fc, s->H, s->H_in_enc, cur, E3.enc_tmp, out_g + (size_t)done * s->H, s->H);
        } else {
            v2_linear_batch(s->fc_w, s->t_fc, s->H, s->H_in_enc, cur, inp, out_g + (size_t)done * s->H, s->H);
        }
        done += cur;
    }
}

void tripi_v2_eagle3_feed_batch(const int32_t *toks, const float *g_rows, int M, int pos0) {
    if (!E3.active || !toks || !g_rows || M <= 0) return;
    const TriPiEagle3Spec *s = &E3.spec;
    if (pos0 < 0 || M > s->tmax - pos0) return;
    for (int i = 0; i < M; i++) {
        if (toks[i] < 0 || toks[i] >= s->vocab) return;
    }
    const int H = s->H, NKV = s->NKV, HD = s->HD;
    const size_t emb_rb = tripi_ggml_row_bytes(s->tok_embd_type, H);
    float *e_tmp = E3.e_tmp;
    int done = 0;
    while (done < M) {
        int cur = (M - done > GO_MAX_PF) ? GO_MAX_PF : (M - done);
        for (int t = 0; t < cur; t++) {
            tripi_dequant_row(s->tok_embd + (size_t)toks[done + t] * emb_rb, s->tok_embd_type, H, e_tmp);
            float *dst = E3.cat_buf + (size_t)t * (2 * H);
            v2_rmsnorm(e_tmp, s->attn_norm, H, s->eps, dst);
            v2_rmsnorm(g_rows + (size_t)(done + t) * H, s->attn_norm_2, H, s->eps, dst + H);
        }
        v2_linear_batch(s->wk, s->tk, E3.kv_dim, 2 * H, cur, E3.cat_buf, E3.k_buf, E3.kv_dim);
        v2_linear_batch(s->wv, s->tv, E3.kv_dim, 2 * H, cur, E3.cat_buf, E3.v_buf, E3.kv_dim);
        for (int t = 0; t < cur; t++) {
            const int p = pos0 + done + t;
            go_apply_norm_rope(E3.k_buf + (size_t)t * E3.kv_dim, NKV, HD, p, E3.rope_cos, E3.rope_sin);
            v2_f32_to_f16_vec(E3.k_buf + (size_t)t * E3.kv_dim, E3.k_cache + (size_t)p * E3.kv_dim, E3.kv_dim);
            v2_f32_to_f16_vec(E3.v_buf + (size_t)t * E3.kv_dim, E3.v_cache + (size_t)p * E3.kv_dim, E3.kv_dim);
        }
        done += cur;
    }
}

int32_t tripi_v2_eagle3_step(
    int32_t tok, int pos, const float *g_in, float *out_h_next,
    int head_r0, int head_r1, float *out_best_val
) {
    if (!E3.active || !g_in) return -1;
    const TriPiEagle3Spec *s = &E3.spec;
    if (pos < 0 || pos >= s->tmax || tok < 0 || tok >= s->vocab) return -1;
    const int H = s->H, NH = s->NH, NKV = s->NKV, HD = s->HD, FF = s->FF;
    const size_t emb_rb = tripi_ggml_row_bytes(s->tok_embd_type, H);
    float *e_tmp = E3.e_tmp, *ffn_inp = E3.ffn_inp, *h_norm = E3.h_norm;

    tripi_dequant_row(s->tok_embd + (size_t)tok * emb_rb, s->tok_embd_type, H, e_tmp);
    v2_rmsnorm(e_tmp, s->attn_norm,   H, s->eps, E3.cat_buf);
    v2_rmsnorm(g_in,  s->attn_norm_2, H, s->eps, E3.cat_buf + H);

    const float *inpSA = s->norm_before_residual ? (E3.cat_buf + H) : g_in;

    v2_linear_batch(s->wq, s->tq, E3.q_dim,  2 * H, 1, E3.cat_buf, E3.q_buf, E3.q_dim);
    v2_linear_batch(s->wk, s->tk, E3.kv_dim, 2 * H, 1, E3.cat_buf, E3.k_buf, E3.kv_dim);
    v2_linear_batch(s->wv, s->tv, E3.kv_dim, 2 * H, 1, E3.cat_buf, E3.v_buf, E3.kv_dim);

    go_apply_norm_rope(E3.q_buf, NH,  HD, pos, E3.rope_cos, E3.rope_sin);
    go_apply_norm_rope(E3.k_buf, NKV, HD, pos, E3.rope_cos, E3.rope_sin);
    v2_f32_to_f16_vec(E3.k_buf, E3.k_cache + (size_t)pos * E3.kv_dim, E3.kv_dim);
    v2_f32_to_f16_vec(E3.v_buf, E3.v_cache + (size_t)pos * E3.kv_dim, E3.kv_dim);

    GoAttnCtx ac = {
        E3.q_buf, E3.k_cache, E3.v_cache, NULL, E3.attn_buf, E3.scores_buf,
        1, pos, NH, NKV, HD, s->tmax, 0, 0,
        1.0f / sqrtf((float)HD)
    };
    v2_parallel(go_attn_task, &ac);

    v2_linear_batch(s->wo, s->to, H, E3.q_dim, 1, E3.attn_buf, E3.h_buf, H);
    for (int i = 0; i < H; i += 4) {
        vst1q_f32(ffn_inp + i, vaddq_f32(vld1q_f32(E3.h_buf + i), vld1q_f32(inpSA + i)));
    }

    v2_rmsnorm(ffn_inp, s->ffn_norm, H, s->eps, h_norm);
    v2_linear_batch(s->wgate, s->tgate, FF, H, 1, h_norm, E3.ff_gate, FF);
    v2_linear_batch(s->wup,   s->tup,   FF, H, 1, h_norm, E3.ff_up,   FF);
    const float32x4_t one = vdupq_n_f32(1.0f);
    for (int i = 0; i < FF; i += 4) {
        float32x4_t g = vld1q_f32(E3.ff_gate + i);
        float32x4_t u = vld1q_f32(E3.ff_up + i);
        float32x4_t sig = vdivq_f32(g, vaddq_f32(one, v2_fast_exp_f32x4(vnegq_f32(g))));
        vst1q_f32(E3.ff_gate + i, vmulq_f32(sig, u));
    }
    v2_linear_batch(s->wdown, s->tdown, H, FF, 1, E3.ff_gate, E3.h_buf, H);
    for (int i = 0; i < H; i += 4) {
        vst1q_f32(E3.h_buf + i, vaddq_f32(vld1q_f32(E3.h_buf + i), vld1q_f32(ffn_inp + i)));
    }
    if (out_h_next) memcpy(out_h_next, E3.h_buf, (size_t)H * sizeof(float));

    v2_rmsnorm(E3.h_buf, s->output_norm, H, s->eps, h_norm);
    if (head_r1 <= head_r0) return -1;
    return v2_run_head_slice(s->output_w, s->t_output, s->vocab, H, h_norm, head_r0, head_r1, out_best_val, NULL);
}
