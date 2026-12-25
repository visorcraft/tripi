// TriPi v4 Composable Layer-Block Engine: Model Lifecycle, Continuous Batching, Logits & Tree Verify.
#define _GNU_SOURCE
#include "tripi_v4_internal.h"
#include "tripi_math_neon.h"
#include "tripi_attention.inc"
#include "tripi_moe.inc"
#include "tripi_mla.inc"
#include "tripi_spec.inc"

#include <arm_neon.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

static void v4_build_rope_table(uint32_t tmax, uint32_t rot_dim, float theta, float *cos_t, float *sin_t) {
    tripi_rope_precompute_f32(cos_t, sin_t, (size_t)tmax, (size_t)rot_dim, (double)theta);
}

static inline void v4_rmsnorm(const float *x, const float *w, uint32_t n, float eps, float *y) {
    tripi_rmsnorm_f32(y, x, w, (size_t)n, eps);
}

static inline void v4_rope_apply(
    float *vec, uint32_t n_heads, uint32_t hd, uint32_t rot_dim,
    uint32_t pos, uint32_t rope_type, const float *rope_cos, const float *rope_sin
) {
    const uint32_t half = rot_dim / 2u;
    const float *c = rope_cos + (size_t)pos * half;
    const float *s = rope_sin + (size_t)pos * half;
    tripi_rope_f32(vec, (size_t)n_heads, (size_t)hd, (size_t)rot_dim, c, s,
                   rope_type == 0u ? TRIPI_ROPE_INTERLEAVED : TRIPI_ROPE_NEOX);
}

int tripi_model_create(TriPiRuntime *rt, const TriPiModelSpec *spec, TriPiModel **out) {
    if (!rt || !spec || !out || !spec->layers) return TRIPI_EINVAL;
    *out = NULL;
    if (spec->struct_size != 0 && spec->struct_size != sizeof(TriPiModelSpec)) return TRIPI_EINVAL;
    if (spec->abi_version != 0 && spec->abi_version != TRIPI_V4_ABI_VERSION) return TRIPI_EINVAL;
    if (spec->n_layers == 0 || spec->hidden == 0 || spec->hidden > TRIPI_V4_MAX_K || (spec->hidden & 3u) != 0) {
        return TRIPI_EINVAL;
    }
    if (spec->vocab == 0 || spec->max_context == 0) return TRIPI_EINVAL;

    TriPiModel *m = (TriPiModel *)calloc(1, sizeof(TriPiModel));
    if (!m) return TRIPI_ENOMEM;
    m->rt = rt;
    m->spec = *spec;

    const uint32_t nl = spec->n_layers;
    m->layers = (TriPiLayerDesc *)calloc(nl, sizeof(TriPiLayerDesc));
    m->attn_w = (TriPiAttnWeights *)calloc(nl, sizeof(TriPiAttnWeights));
    m->ffn_w  = (TriPiFfnWeights *)calloc(nl, sizeof(TriPiFfnWeights));
    if (!m->layers || !m->attn_w || !m->ffn_w) {
        tripi_model_destroy(m);
        return TRIPI_ENOMEM;
    }

    int has_swa_theta = (spec->rope_theta_swa > 0.0f && spec->rope_theta_swa != spec->rope_theta);
    for (uint32_t l = 0; l < nl; l++) {
        const TriPiLayerDesc *src = &spec->layers[l];
        if (src->hidden != spec->hidden) { tripi_model_destroy(m); return TRIPI_EINVAL; }
        if (src->experts > TRIPI_V4_MAX_EXPERTS || src->topk > TRIPI_V4_MAX_TOPK) {
            tripi_model_destroy(m);
            return TRIPI_EUNSUPPORTED;
        }
        if (src->heads == 0 || src->kv_heads == 0 || (src->heads % src->kv_heads) != 0) {
            tripi_model_destroy(m);
            return TRIPI_EINVAL;
        }
        if (src->head_dim == 0 || (src->head_dim & 7u) != 0) {
            tripi_model_destroy(m);
            return TRIPI_EINVAL;
        }
        m->layers[l] = *src;
        if (src->attention_weights) {
            m->attn_w[l] = *src->attention_weights;
            m->layers[l].attention_weights = &m->attn_w[l];
        }
        if (src->ffn_weights) {
            m->ffn_w[l] = *src->ffn_weights;
            m->layers[l].ffn_weights = &m->ffn_w[l];
        }
        if (src->heads > m->max_heads) m->max_heads = src->heads;
        if (src->kv_heads > m->max_kv_heads) m->max_kv_heads = src->kv_heads;
        if (src->head_dim > m->max_head_dim) m->max_head_dim = src->head_dim;
        if (src->ff_dim > m->max_ff) m->max_ff = src->ff_dim;
        if (src->ffn_weights && src->ffn_weights->shexp_ff > m->max_ff) m->max_ff = src->ffn_weights->shexp_ff;
        if (src->experts > m->max_experts) m->max_experts = src->experts;
        if (src->topk > m->max_topk) m->max_topk = src->topk;
    }
    m->spec.layers = m->layers;

    uint32_t rot = (spec->rope_dim > 0) ? spec->rope_dim : m->max_head_dim;
    m->rope_rot_dim = rot;
    size_t rtab_sz = (((size_t)spec->max_context * (rot / 2u) * sizeof(float)) + 63u) & ~63u;
    uint64_t acct = 0;
    m->rope_cos = (float *)tripi_v4_alloc(rt, rtab_sz);
    m->rope_sin = (float *)tripi_v4_alloc(rt, rtab_sz);
    if (m->rope_cos) acct += rtab_sz;
    if (m->rope_sin) acct += rtab_sz;
    if (!m->rope_cos || !m->rope_sin) {
        m->allocated_bytes = acct;
        tripi_model_destroy(m);
        return TRIPI_ENOMEM;
    }
    v4_build_rope_table(spec->max_context, rot, spec->rope_theta > 0.0f ? spec->rope_theta : 10000.0f,
                        m->rope_cos, m->rope_sin);

    if (has_swa_theta) {
        m->rope_cos_swa = (float *)tripi_v4_alloc(rt, rtab_sz);
        m->rope_sin_swa = (float *)tripi_v4_alloc(rt, rtab_sz);
        if (m->rope_cos_swa) acct += rtab_sz;
        if (m->rope_sin_swa) acct += rtab_sz;
        if (!m->rope_cos_swa || !m->rope_sin_swa) {
            m->allocated_bytes = acct;
            tripi_model_destroy(m);
            return TRIPI_ENOMEM;
        }
        v4_build_rope_table(spec->max_context, rot, spec->rope_theta_swa, m->rope_cos_swa, m->rope_sin_swa);
    }

    m->allocated_bytes = acct;
    atomic_fetch_add_explicit(&rt->live_models, 1, memory_order_acq_rel);
    *out = m;
    return TRIPI_OK;
}

void tripi_model_destroy(TriPiModel *m) {
    if (!m) return;
    TriPiRuntime *rt = m->rt;
    uint64_t acct = m->allocated_bytes;
    free(m->rope_cos);
    free(m->rope_sin);
    free(m->rope_cos_swa);
    free(m->rope_sin_swa);
    free(m->layers);
    free(m->attn_w);
    free(m->ffn_w);
    if (rt) {
        if (acct > 0) atomic_fetch_sub_explicit(&rt->ram_used_bytes, acct, memory_order_acq_rel);
        uint32_t live = atomic_load_explicit(&rt->live_models, memory_order_acquire);
        if (live > 0) atomic_fetch_sub_explicit(&rt->live_models, 1, memory_order_acq_rel);
    }
    free(m);
}

typedef struct {
    const TriPiRuntime  *rt;
    const uint8_t       *w;
    int                  fmt, vocab, H, n_rows;
    size_t               rb;
    const float         *h_all;
    const TriPiQ8KBlock *q8k_all;
    const TriPiQ80Block *q80_all;
    uint32_t             q8k_stride;
    uint32_t             q80_stride;
    float               *out_f32;
    uint16_t            *out_f16;
    int32_t              best_i[TRIPI_V4_MAX_THREADS][TRIPI_V4_MAX_BATCH];
    float                best_v[TRIPI_V4_MAX_THREADS][TRIPI_V4_MAX_BATCH];
} V4HeadCtx;

static void v4_head_task(int tid, int nt, void *p) {
    V4HeadCtx *c = (V4HeadCtx *)p;
    int r0, r1;
    tripi_v4_split_range(c->rt, tid, c->vocab, 1, &r0, &r1);
    (void)nt;
    for (int m = 0; m < c->n_rows; m++) {
        const float *hm = c->h_all + (size_t)m * c->H;
        const TriPiQ8KBlock *q8k = c->q8k_all + (size_t)m * c->q8k_stride;
        const TriPiQ80Block *q80 = c->q80_all + (size_t)m * c->q80_stride;
        float bv = -1e30f;
        int32_t bi = r0;
        for (int r = r0; r < r1; r++) {
            float v = v4_dot_quant_row(c->w + (size_t)r * c->rb, c->fmt, c->H, hm, q8k, q80);
            if (c->out_f32) c->out_f32[(size_t)m * c->vocab + r] = v;
            if (c->out_f16) ((__fp16 *)c->out_f16)[(size_t)m * c->vocab + r] = (__fp16)v;
            if (v > bv) { bv = v; bi = r; }
        }
        if (m < TRIPI_V4_MAX_BATCH) {
            c->best_v[tid][m] = bv;
            c->best_i[tid][m] = bi;
        }
    }
}

static int v4_run_head(
    TriPiModel *m, const float *h_all, uint32_t n_rows,
    float *out_f32, uint16_t *out_f16, int32_t *out_argmax
) {
    if (!m || !h_all || n_rows == 0 || !m->spec.output_w) return TRIPI_EINVAL;
    const uint32_t H = m->spec.hidden, V = m->spec.vocab;
    const int fmt = m->spec.output_type;
    const uint32_t q8k_s = (H + 255u) / 256u;
    const uint32_t q80_s = (H + 31u)  / 32u;
    TriPiQ8KBlock *q8k = (TriPiQ8KBlock *)calloc((size_t)n_rows * q8k_s, sizeof(TriPiQ8KBlock));
    TriPiQ80Block *q80 = (TriPiQ80Block *)calloc((size_t)n_rows * q80_s, sizeof(TriPiQ80Block));
    if (!q8k || !q80) { free(q8k); free(q80); return TRIPI_ENOMEM; }

    for (uint32_t r = 0; r < n_rows; r++) {
        v4_prepare_row_quants(h_all + (size_t)r * H, (int)H, fmt, q8k + (size_t)r * q8k_s, q80 + (size_t)r * q80_s);
    }

    uint32_t done = 0;
    while (done < n_rows) {
        uint32_t chunk = n_rows - done;
        if (out_argmax && chunk > TRIPI_V4_MAX_BATCH) chunk = TRIPI_V4_MAX_BATCH;
        V4HeadCtx hc;
        memset(&hc, 0, sizeof(hc));
        hc.rt = m->rt;
        hc.w = m->spec.output_w;
        hc.fmt = fmt;
        hc.vocab = (int)V;
        hc.H = (int)H;
        hc.n_rows = (int)chunk;
        hc.rb = tripi_ggml_row_bytes(fmt, (int)H);
        hc.h_all = h_all + (size_t)done * H;
        hc.q8k_all = q8k + (size_t)done * q8k_s;
        hc.q80_all = q80 + (size_t)done * q80_s;
        hc.q8k_stride = q8k_s;
        hc.q80_stride = q80_s;
        hc.out_f32 = out_f32 ? (out_f32 + (size_t)done * V) : NULL;
        hc.out_f16 = out_f16 ? (out_f16 + (size_t)done * V) : NULL;
        if (m->rt && m->rt->nt > 1) tripi_v4_parallel(m->rt, v4_head_task, &hc);
        else v4_head_task(0, 1, &hc);
        if (out_argmax) {
            int nt = (m->rt && m->rt->nt > 1) ? m->rt->nt : 1;
            for (uint32_t j = 0; j < chunk; j++) {
                float bv = -1e30f;
                int32_t bi = 0;
                for (int t = 0; t < nt; t++) {
                    if (hc.best_v[t][j] > bv) { bv = hc.best_v[t][j]; bi = hc.best_i[t][j]; }
                }
                out_argmax[done + j] = bi;
            }
        }
        done += chunk;
    }
    free(q8k);
    free(q80);
    return TRIPI_OK;
}

int tripi_model_head_logits_f32(TriPiModel *model, const float *h_all, uint32_t n_rows, float *out_logits_f32) {
    if (!out_logits_f32) return TRIPI_EINVAL;
    return v4_run_head(model, h_all, n_rows, out_logits_f32, NULL, NULL);
}

int tripi_model_head_logits_f16(TriPiModel *model, const float *h_all, uint32_t n_rows, uint16_t *out_logits_f16) {
    if (!out_logits_f16) return TRIPI_EINVAL;
    return v4_run_head(model, h_all, n_rows, NULL, out_logits_f16, NULL);
}

static void v4_run_shortconv_seq(
    const TriPiLayerDesc *L, float *conv_st, const float *in_3h, int nb, float *out_h
) {
    const TriPiAttnWeights *aw = L->attention_weights;
    const int H = (int)L->hidden;
    float *s0 = conv_st;
    float *s1 = conv_st + H;
    for (int t = 0; t < nb; t++) {
        const float *bcg = in_3h + (size_t)t * (3 * H);
        const float *bv = bcg;
        const float *cv = bcg + H;
        const float *gv = bcg + 2 * H;
        float *ot = out_h + (size_t)t * H;
        for (int d = 0; d < H; d++) {
            float u2 = bv[d] * gv[d];
            const float *cw = aw->conv_w + (size_t)d * 3;
            float y = cw[0] * s0[d] + cw[1] * s1[d] + cw[2] * u2;
            s0[d] = s1[d];
            s1[d] = u2;
            ot[d] = y * cv[d];
        }
    }
}

static void v4_run_gdn_seq(
    const TriPiModel *m, const TriPiLayerDesc *L,
    float *conv_st, float *gdn_st,
    float *qkv, const float *z_all, const float *alpha, const float *beta,
    int nb, float *out_y
) {
    const TriPiAttnWeights *aw = L->attention_weights;
    const uint32_t NK = m->spec.gdn_nk, NV = m->spec.gdn_nv, DK = m->spec.gdn_dk, DV = m->spec.gdn_dv;
    const uint32_t dconv = m->spec.gdn_dconv > 0 ? m->spec.gdn_dconv : 4u;
    const uint32_t keep = dconv - 1u;
    const uint32_t C = 2u * NK * DK + NV * DV;
    const float eps = m->spec.eps;

    // 1. Causal depthwise conv1d + SiLU
    for (int t = 0; t < nb; t++) {
        float *row = qkv + (size_t)t * C;
        for (uint32_t c = 0; c < C; c++) {
            const float *cw = aw->conv_w + (size_t)c * dconv;
            float acc = cw[keep] * row[c];
            for (uint32_t k = 0; k < keep; k++) acc += cw[k] * conv_st[(size_t)k * C + c];
            for (uint32_t k = 0; k + 1u < keep; k++) conv_st[(size_t)k * C + c] = conv_st[(size_t)(k + 1u) * C + c];
            conv_st[(size_t)(keep - 1u) * C + c] = row[c];
            row[c] = acc / (1.0f + expf(-acc));
        }
        // L2-norm Q and K per head
        for (uint32_t hk = 0; hk < NK; hk++) {
            float *qh = row + (size_t)hk * DK;
            float *kh = row + (size_t)(NK + hk) * DK;
            float sq = v4_dot_f32_f32(qh, qh, (int)DK);
            float sk = v4_dot_f32_f32(kh, kh, (int)DK);
            float iq = 1.0f / sqrtf(sq + eps);
            float ik = 1.0f / sqrtf(sk + eps);
            for (uint32_t i = 0; i < DK; i++) { qh[i] *= iq; kh[i] *= ik; }
        }
    }

    // 2. DeltaNet state recurrence + RMSNorm + SiLU gate
    const uint32_t g_rep = NV / NK;
    const float q_scale = 1.0f / sqrtf((float)DK);
    for (int t = 0; t < nb; t++) {
        const float *row = qkv + (size_t)t * C;
        const float *zt  = z_all + (size_t)t * (NV * DV);
        const float *at  = alpha + (size_t)t * NV;
        const float *bt  = beta  + (size_t)t * NV;
        float *ot        = out_y + (size_t)t * (NV * DV);
        for (uint32_t hv = 0; hv < NV; hv++) {
            uint32_t hk = hv / g_rep;
            const float *qh = row + (size_t)hk * DK;
            const float *kh = row + (size_t)(NK + hk) * DK;
            const float *vh = row + (size_t)(2u * NK * DK) + (size_t)hv * DV;
            float *S = gdn_st + (size_t)hv * DK * DV;

            float dt_in = at[hv] + (aw->gdn_dt_bias ? aw->gdn_dt_bias[hv] : 0.0f);
            float sp = (dt_in > 20.0f) ? dt_in : log1pf(expf(dt_in));
            float decay = expf((aw->gdn_a_neg ? aw->gdn_a_neg[hv] : -1.0f) * sp);
            float b_gate = 1.0f / (1.0f + expf(-bt[hv]));

            float *yh = ot + (size_t)hv * DV;
            for (uint32_t j = 0; j < DV; j++) {
                float sk = 0.0f;
                for (uint32_t i = 0; i < DK; i++) {
                    S[(size_t)i * DV + j] *= decay;
                    sk += S[(size_t)i * DV + j] * kh[i];
                }
                float delta = (vh[j] - sk) * b_gate;
                float yj = 0.0f;
                for (uint32_t i = 0; i < DK; i++) {
                    float s_new = S[(size_t)i * DV + j] + kh[i] * delta;
                    S[(size_t)i * DV + j] = s_new;
                    yj += s_new * qh[i];
                }
                yh[j] = yj * q_scale;
            }
            v4_rmsnorm(yh, aw->gdn_norm_w, DV, eps, yh);
            const float *zh = zt + (size_t)hv * DV;
            for (uint32_t j = 0; j < DV; j++) {
                yh[j] *= zh[j] / (1.0f + expf(-zh[j]));
            }
        }
    }
}

static int v4_forward_internal(
    TriPiModel *m, TriPiWorkspace *ws, const TriPiBatch *batch,
    const TriPiVerifyTree *tree_opt,
    int32_t *out_argmax_opt, float *out_h_final_opt
) {
    if (!m || !ws || !batch || batch->batch_size == 0 || batch->batch_size > TRIPI_V4_MAX_BATCH) {
        return TRIPI_EINVAL;
    }
    if (!batch->sequences || !batch->positions || !batch->lengths) return TRIPI_EINVAL;
    if (!batch->tokens && !batch->embedding_override) return TRIPI_EINVAL;

    const uint32_t B = batch->batch_size;
    // Validate unique sequences & capacity
    uint32_t offs[TRIPI_V4_MAX_BATCH + 1];
    offs[0] = 0;
    for (uint32_t b = 0; b < B; b++) {
        TriPiSequence *sq = batch->sequences[b];
        if (!sq || sq->model != m) return TRIPI_EINVAL;
        for (uint32_t b2 = 0; b2 < b; b2++) {
            if (batch->sequences[b2] == sq) return TRIPI_EINVAL;
        }
        int32_t pos0 = batch->positions[b];
        int32_t len  = batch->lengths[b];
        if (pos0 < 0 || len <= 0) return TRIPI_EINVAL;
        if ((uint32_t)(pos0 + len) > sq->capacity || (uint32_t)(pos0 + len) > m->spec.max_context) {
            return TRIPI_ECAPACITY;
        }
        offs[b + 1] = offs[b] + (uint32_t)len;
    }
    const uint32_t total_n = offs[B];
    if (total_n > ws->max_tokens) return TRIPI_ECAPACITY;

    const uint32_t H = m->spec.hidden;
    // 1. Embeddings into ws->x_buf
    if (batch->embedding_override) {
        memcpy(ws->x_buf, batch->embedding_override, (size_t)total_n * H * sizeof(float));
    } else {
        const size_t emb_rb = tripi_ggml_row_bytes(m->spec.tok_embd_type, (int)H);
        for (uint32_t t = 0; t < total_n; t++) {
            int32_t tok = batch->tokens[t];
            if (tok < 0 || (uint32_t)tok >= m->spec.vocab) return TRIPI_EINVAL;
            tripi_dequant_row(m->spec.tok_embd + (size_t)tok * emb_rb, m->spec.tok_embd_type, (int)H,
                              ws->x_buf + (size_t)t * H);
        }
    }

    // 2. Composable layer-block execution
    for (uint32_t l = 0; l < m->spec.n_layers; l++) {
        const TriPiLayerDesc *L = &m->layers[l];
        const TriPiAttnWeights *aw = L->attention_weights;
        const TriPiFfnWeights  *fw = L->ffn_weights;

        if (L->flags & TRIPI_LAYER_FLAG_PRE_ATTN_ROUTER) {
            memcpy(ws->router_in, ws->x_buf, (size_t)total_n * H * sizeof(float));
        }

        // Pre-attention RMSNorm
        for (uint32_t t = 0; t < total_n; t++) {
            v4_rmsnorm(ws->x_buf + (size_t)t * H, aw->attn_norm, H, m->spec.eps, ws->h_buf + (size_t)t * H);
        }

        if (L->attention == TRIPI_ATTN_SHORTCONV) {
            v4_linear_batch(m->rt, ws, aw->conv_in_w, aw->t_conv_in, (int)(3u * H), (int)H, (int)total_n,
                            ws->h_buf, ws->conv_in, (int)(3u * H));
            for (uint32_t b = 0; b < B; b++) {
                TriPiSequence *sq = batch->sequences[b];
                if (batch->positions[b] == 0) memset(sq->conv_state[l], 0, (size_t)2u * H * sizeof(float));
                v4_run_shortconv_seq(L, sq->conv_state[l], ws->conv_in + (size_t)offs[b] * (3u * H),
                                     batch->lengths[b], ws->conv_mid + (size_t)offs[b] * H);
            }
            v4_linear_batch(m->rt, ws, aw->conv_out_w, aw->t_conv_out, (int)H, (int)H, (int)total_n,
                            ws->conv_mid, ws->o_buf, (int)H);
        } else if (L->attention == TRIPI_ATTN_GDN) {
            const uint32_t NK = m->spec.gdn_nk, NV = m->spec.gdn_nv, DK = m->spec.gdn_dk, DV = m->spec.gdn_dv;
            const uint32_t gdn_c = 2u * NK * DK + NV * DV;
            const uint32_t gdn_z = NV * DV;
            v4_linear_batch(m->rt, ws, aw->conv_in_w,   aw->t_conv_in,   (int)gdn_c, (int)H, (int)total_n, ws->h_buf, ws->gdn_qkv,   (int)gdn_c);
            v4_linear_batch(m->rt, ws, aw->gdn_z_w,     aw->t_gdn_z,     (int)gdn_z, (int)H, (int)total_n, ws->h_buf, ws->gdn_z,     (int)gdn_z);
            v4_linear_batch(m->rt, ws, aw->gdn_alpha_w, aw->t_gdn_alpha, (int)NV,    (int)H, (int)total_n, ws->h_buf, ws->gdn_alpha, (int)NV);
            v4_linear_batch(m->rt, ws, aw->gdn_beta_w,  aw->t_gdn_beta,  (int)NV,    (int)H, (int)total_n, ws->h_buf, ws->gdn_beta,  (int)NV);
            for (uint32_t b = 0; b < B; b++) {
                TriPiSequence *sq = batch->sequences[b];
                if (batch->positions[b] == 0) {
                    memset(sq->conv_state[l], 0, (size_t)(m->spec.gdn_dconv - 1u) * gdn_c * sizeof(float));
                    memset(sq->gdn_state[l],  0, (size_t)NV * DK * DV * sizeof(float));
                }
                v4_run_gdn_seq(m, L, sq->conv_state[l], sq->gdn_state[l],
                               ws->gdn_qkv + (size_t)offs[b] * gdn_c,
                               ws->gdn_z + (size_t)offs[b] * gdn_z,
                               ws->gdn_alpha + (size_t)offs[b] * NV,
                               ws->gdn_beta + (size_t)offs[b] * NV,
                               batch->lengths[b],
                               ws->gdn_out + (size_t)offs[b] * gdn_z);
            }
            v4_linear_batch(m->rt, ws, aw->conv_out_w, aw->t_conv_out, (int)H, (int)gdn_z, (int)total_n,
                            ws->gdn_out, ws->o_buf, (int)H);
        } else {
            // Standard GQA / SWA / Gated GQA
            const uint32_t NH = L->heads, NKV = L->kv_heads, HD = L->head_dim;
            const uint32_t q_dim = NH * HD, kv_dim = NKV * HD;
            const int gated = (L->attention == TRIPI_ATTN_GATED_GQA);
            if (gated) {
                v4_linear_batch(m->rt, ws, aw->wq, aw->tq, (int)(2u * q_dim), (int)H, (int)total_n,
                                ws->h_buf, ws->qg_buf, (int)(2u * q_dim));
                for (uint32_t t = 0; t < total_n; t++) {
                    const float *qg = ws->qg_buf + (size_t)t * (2u * q_dim);
                    float *qt = ws->q_buf + (size_t)t * q_dim;
                    float *gt = ws->gdn_z + (size_t)t * q_dim;
                    for (uint32_t h = 0; h < NH; h++) {
                        memcpy(qt + (size_t)h * HD, qg + (size_t)h * (2u * HD),      (size_t)HD * sizeof(float));
                        memcpy(gt + (size_t)h * HD, qg + (size_t)h * (2u * HD) + HD, (size_t)HD * sizeof(float));
                    }
                }
            } else {
                v4_linear_batch(m->rt, ws, aw->wq, aw->tq, (int)q_dim, (int)H, (int)total_n,
                                ws->h_buf, ws->q_buf, (int)q_dim);
            }
            v4_linear_batch(m->rt, ws, aw->wk, aw->tk, (int)kv_dim, (int)H, (int)total_n, ws->h_buf, ws->k_buf, (int)kv_dim);
            v4_linear_batch(m->rt, ws, aw->wv, aw->tv, (int)kv_dim, (int)H, (int)total_n, ws->h_buf, ws->v_buf, (int)kv_dim);

            if (aw->bq || aw->bk || aw->bv) {
                for (uint32_t t = 0; t < total_n; t++) {
                    if (aw->bq) for (uint32_t i = 0; i < q_dim; i++)  ws->q_buf[(size_t)t * q_dim + i]  += aw->bq[i];
                    if (aw->bk) for (uint32_t i = 0; i < kv_dim; i++) ws->k_buf[(size_t)t * kv_dim + i] += aw->bk[i];
                    if (aw->bv) for (uint32_t i = 0; i < kv_dim; i++) ws->v_buf[(size_t)t * kv_dim + i] += aw->bv[i];
                }
            }

            const float *rc = (L->attention == TRIPI_ATTN_SWA && m->rope_cos_swa) ? m->rope_cos_swa : m->rope_cos;
            const float *rs = (L->attention == TRIPI_ATTN_SWA && m->rope_sin_swa) ? m->rope_sin_swa : m->rope_sin;
            const float scale = 1.0f / sqrtf((float)HD);

            for (uint32_t b = 0; b < B; b++) {
                TriPiSequence *sq = batch->sequences[b];
                const uint32_t off = offs[b], nb = (uint32_t)batch->lengths[b], pos0 = (uint32_t)batch->positions[b];
                for (uint32_t t = 0; t < nb; t++) {
                    float *qt = ws->q_buf + (size_t)(off + t) * q_dim;
                    float *kt = ws->k_buf + (size_t)(off + t) * kv_dim;
                    float *vt = ws->v_buf + (size_t)(off + t) * kv_dim;
                    if (aw->q_norm) for (uint32_t h = 0; h < NH;  h++) v4_rmsnorm(qt + (size_t)h * HD, aw->q_norm, HD, m->spec.eps, qt + (size_t)h * HD);
                    if (aw->k_norm) for (uint32_t h = 0; h < NKV; h++) v4_rmsnorm(kt + (size_t)h * HD, aw->k_norm, HD, m->spec.eps, kt + (size_t)h * HD);
                    uint32_t rpos = (tree_opt && b == 0) ? (pos0 + tree_opt->depth[t]) : (pos0 + t);
                    if (L->flags & TRIPI_LAYER_FLAG_USE_ROPE) {
                        v4_rope_apply(qt, NH,  HD, m->rope_rot_dim, rpos, m->spec.rope_type, rc, rs);
                        v4_rope_apply(kt, NKV, HD, m->rope_rot_dim, rpos, m->spec.rope_type, rc, rs);
                    }
                    tripi_kv_cache_write_row(&sq->kv[l], pos0 + t, kt, vt);
                }
                int rc_attn = v4_run_kv_attention(
                    m->rt, &sq->kv[l],
                    ws->q_buf + (size_t)off * q_dim,
                    ws->attn_buf + (size_t)off * q_dim,
                    NH, nb, pos0, scale, 0, (b == 0) ? tree_opt : NULL
                );
                if (rc_attn != TRIPI_OK) return rc_attn;
            }
            if (gated) {
                for (uint32_t i = 0; i < total_n * q_dim; i++) {
                    float g = ws->gdn_z[i];
                    ws->attn_buf[i] *= 1.0f / (1.0f + expf(-g));
                }
            }
            v4_linear_batch(m->rt, ws, aw->wo, aw->to, (int)H, (int)q_dim, (int)total_n,
                            ws->attn_buf, ws->o_buf, (int)H);
        }

        // Attention residual + Pre-FFN RMSNorm
        for (uint32_t i = 0; i < total_n * H; i++) ws->x_buf[i] += ws->o_buf[i];
        for (uint32_t t = 0; t < total_n; t++) {
            v4_rmsnorm(ws->x_buf + (size_t)t * H, fw->ffn_norm, H, m->spec.eps, ws->h_buf + (size_t)t * H);
        }

        // Composable FFN (Dense / MoE / MoE+Shared) + Residual
        const float *r_in = (L->flags & TRIPI_LAYER_FLAG_PRE_ATTN_ROUTER) ? ws->router_in : ws->h_buf;
        v4_run_ffn_block(m->rt, ws, L, (int)total_n, ws->h_buf, r_in, ws->moe_out);
        for (uint32_t i = 0; i < total_n * H; i++) ws->x_buf[i] += ws->moe_out[i];
    }

    // 3. Final RMSNorm & sequence state update
    for (uint32_t t = 0; t < total_n; t++) {
        v4_rmsnorm(ws->x_buf + (size_t)t * H, m->spec.out_norm, H, m->spec.eps, ws->h_buf + (size_t)t * H);
    }
    for (uint32_t b = 0; b < B; b++) {
        TriPiSequence *sq = batch->sequences[b];
        uint32_t last_row = offs[b + 1] - 1u;
        memcpy(sq->last_hidden, ws->h_buf + (size_t)last_row * H, (size_t)H * sizeof(float));
        if (!tree_opt) {
            sq->position = (uint32_t)batch->positions[b] + (uint32_t)batch->lengths[b];
        }
    }
    if (out_h_final_opt) {
        memcpy(out_h_final_opt, ws->h_buf, (size_t)total_n * H * sizeof(float));
    }
    if (out_argmax_opt) {
        int rc = v4_run_head(m, ws->h_buf, total_n, NULL, NULL, out_argmax_opt);
        if (rc != TRIPI_OK) return rc;
    }
    return TRIPI_OK;
}

int tripi_model_forward_batch(
    TriPiModel *model, TriPiWorkspace *ws, const TriPiBatch *batch,
    int32_t *out_argmax_opt, float *out_h_final_opt
) {
    return v4_forward_internal(model, ws, batch, NULL, out_argmax_opt, out_h_final_opt);
}

int tripi_model_verify_tree(
    TriPiModel *model, TriPiWorkspace *ws, TriPiSequence *seq,
    const TriPiVerifyTree *tree, int32_t *out_argmax, float *out_h_opt
) {
    int vr = tripi_v4_verify_tree_validate(tree);
    if (vr != TRIPI_OK) return vr;
    if (!model || !ws || !seq) return TRIPI_EINVAL;
    // Reject recurrent models in shared-state tree mode unless single linear chain
    int is_linear = 1;
    for (uint32_t i = 1; i < tree->count; i++) {
        if (tree->parent[i] != (int16_t)(i - 1u)) { is_linear = 0; break; }
    }
    if (!is_linear) {
        for (uint32_t l = 0; l < model->spec.n_layers; l++) {
            uint32_t ak = model->layers[l].attention;
            if (ak == TRIPI_ATTN_GDN || ak == TRIPI_ATTN_SHORTCONV) return TRIPI_EUNSUPPORTED;
        }
    }
    int32_t pos0 = (int32_t)seq->position;
    int32_t len  = (int32_t)tree->count;
    int32_t off0 = 0;
    TriPiSequence *seqs[1] = { seq };
    TriPiBatch batch = { 1, seqs, &pos0, &len, &off0, tree->token, NULL, 1u };
    return v4_forward_internal(model, ws, &batch, tree, out_argmax, out_h_opt);
}
