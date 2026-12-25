// TriPi v4 Unified Tiled Online-Softmax Attention (FP16 / Q8_0 / Q4_0 KV + SWA + Sinks + Tree Masks)
#ifndef TRIPI_ATTENTION_INC
#define TRIPI_ATTENTION_INC

#include "tripi_v4_internal.h"
#include "tripi_math_neon.h"
#include "tripi_kv.inc"

#include <arm_neon.h>
#include <math.h>
#include <string.h>

#define V4_ATTN_TILE 256

static inline float32x4_t v4_fast_exp_f32x4(float32x4_t x) {
    return tripi_fast_exp_f32x4(x);
}

static inline void v4_scale_vec_f32(float *dst, float s, uint32_t n) {
    float32x4_t vs = vdupq_n_f32(s);
    uint32_t d = 0;
    for (; d + 8 <= n; d += 8) {
        vst1q_f32(dst + d,     vmulq_f32(vld1q_f32(dst + d),     vs));
        vst1q_f32(dst + d + 4, vmulq_f32(vld1q_f32(dst + d + 4), vs));
    }
    for (; d + 4 <= n; d += 4) vst1q_f32(dst + d, vmulq_f32(vld1q_f32(dst + d), vs));
    for (; d < n; d++) dst[d] *= s;
}

typedef struct {
    const TriPiKvCache *kv;
    const float        *q_all;
    float              *out_all;
    uint32_t            NH, M, pos0;
    float               scale;
    int32_t             q_stride;
    // Optional tree attention mode (when tree != NULL: M == tree->count, KV holds prefix [0..pos0) + tree [pos0..pos0+M))
    const TriPiVerifyTree *tree;
} V4AttnCtx;

static void v4_attn_task(int tid, int nt, void *p) {
    const V4AttnCtx *c = (const V4AttnCtx *)p;
    const TriPiKvCache *kv = c->kv;
    const uint32_t NH = c->NH, NKV = kv->k.kv_heads, HD = kv->k.head_dim, M = c->M;
    const uint32_t gqa = NH / NKV;
    const size_t q_row_stride = c->q_stride > 0 ? (size_t)c->q_stride : (size_t)NH * HD;
    const uint32_t total_jobs = M * NH;
    const uint8_t *k_base = (const uint8_t *)kv->k.data;
    const uint8_t *v_base = (const uint8_t *)kv->v.data;
    const size_t k_ts = kv->k.token_stride, k_hs = kv->k.head_stride;
    const size_t v_ts = kv->v.token_stride, v_hs = kv->v.head_stride;
    const TriPiKvFormat k_fmt = kv->k.format, v_fmt = kv->v.format;
    const float32x4_t vzero = vdupq_n_f32(0.0f);

    float scores[V4_ATTN_TILE] __attribute__((aligned(64)));

    for (uint32_t job = (uint32_t)tid; job < total_jobs; job += (uint32_t)nt) {
        const uint32_t t = job / NH;
        const uint32_t h = job % NH;
        const uint32_t kvh = h / gqa;
        const float *qh = c->q_all + (size_t)t * q_row_stride + (size_t)h * HD;
        float *oh = c->out_all + ((size_t)t * NH + h) * HD;
        memset(oh, 0, (size_t)HD * sizeof(float));

        if (c->tree != NULL) {
            // Tree verification attention: committed prefix [0..pos0) + ancestor nodes in [pos0..pos0+M)
            const uint32_t base_pos = c->pos0;
            const uint16_t mask = c->tree->ancestor_mask[t];
            float m_run = -1e30f;
            float l_run = 0.0f;

            // 1. Committed prefix [0..base_pos) with optional SWA/sinks relative to node's effective position
            const uint32_t eff_pos = base_pos + c->tree->depth[t];
            const uint32_t swa = kv->window;
            const uint32_t sinks = (swa > 0 && kv->sinks > 0 && kv->sinks < swa && (eff_pos + 1) > swa) ? kv->sinks : 0;
            const uint32_t pref_t0 = (swa > 0 && (eff_pos + 1) > swa) ? (eff_pos + 1 - (swa - sinks)) : 0;
            uint32_t seg_beg[2], seg_end[2], n_seg = 0;
            if (sinks > 0 && base_pos > 0) {
                seg_beg[n_seg] = 0;
                seg_end[n_seg] = (sinks < base_pos) ? sinks : base_pos;
                n_seg++;
            }
            if (pref_t0 < base_pos) {
                uint32_t sb = (pref_t0 < sinks) ? sinks : pref_t0;
                if (sb < base_pos) {
                    seg_beg[n_seg] = sb;
                    seg_end[n_seg] = base_pos;
                    n_seg++;
                }
            }
            for (uint32_t seg = 0; seg < n_seg; seg++) {
                for (uint32_t kb = seg_beg[seg]; kb < seg_end[seg]; kb += V4_ATTN_TILE) {
                    const uint32_t ke = (kb + V4_ATTN_TILE < seg_end[seg]) ? (kb + V4_ATTN_TILE) : seg_end[seg];
                    const uint32_t tlen = ke - kb;
                    float tmx = -1e30f;
                    for (uint32_t i = 0; i < tlen; i++) {
                        const void *kh = k_base + (size_t)(kb + i) * k_ts + (size_t)kvh * k_hs;
                        float s = v4_kv_dot_f32(qh, kh, HD, k_fmt) * c->scale;
                        scores[i] = s;
                        if (s > tmx) tmx = s;
                    }
                    const float new_m = (tmx > m_run) ? tmx : m_run;
                    if (l_run > 0.0f && new_m > m_run) {
                        const float alpha = expf(m_run - new_m);
                        l_run *= alpha;
                        v4_scale_vec_f32(oh, alpha, HD);
                    }
                    float tsum = 0.0f;
                    for (uint32_t i = 0; i < tlen; i++) {
                        float e = expf(scores[i] - new_m);
                        scores[i] = e;
                        tsum += e;
                    }
                    m_run = new_m;
                    l_run += tsum;
                    for (uint32_t i = 0; i < tlen; i++) {
                        if (scores[i] < 1e-12f) continue;
                        const void *vh = v_base + (size_t)(kb + i) * v_ts + (size_t)kvh * v_hs;
                        v4_kv_axpy_f32(oh, vh, scores[i], HD, v_fmt);
                    }
                }
            }

            // 2. Tree ancestor chain (including self, strictly isolated from siblings!)
            uint32_t anc_idx[TRIPI_V4_MAX_TREE];
            uint32_t n_anc = 0;
            float tmx = -1e30f;
            for (uint32_t j = 0; j < M; j++) {
                if ((mask & (uint16_t)(1u << j)) != 0) {
                    const void *kh = k_base + (size_t)(base_pos + j) * k_ts + (size_t)kvh * k_hs;
                    float s = v4_kv_dot_f32(qh, kh, HD, k_fmt) * c->scale;
                    anc_idx[n_anc] = j;
                    scores[n_anc] = s;
                    if (s > tmx) tmx = s;
                    n_anc++;
                }
            }
            if (n_anc > 0) {
                const float new_m = (tmx > m_run) ? tmx : m_run;
                if (l_run > 0.0f && new_m > m_run) {
                    const float alpha = expf(m_run - new_m);
                    l_run *= alpha;
                    v4_scale_vec_f32(oh, alpha, HD);
                }
                float tsum = 0.0f;
                for (uint32_t i = 0; i < n_anc; i++) {
                    float e = expf(scores[i] - new_m);
                    scores[i] = e;
                    tsum += e;
                }
                m_run = new_m;
                l_run += tsum;
                for (uint32_t i = 0; i < n_anc; i++) {
                    const void *vh = v_base + (size_t)(base_pos + anc_idx[i]) * v_ts + (size_t)kvh * v_hs;
                    v4_kv_axpy_f32(oh, vh, scores[i], HD, v_fmt);
                }
            }
            if (l_run > 0.0f) v4_scale_vec_f32(oh, 1.0f / l_run, HD);
            continue;
        }

        // Standard causal + optional SWA + optional permanent sinks with L1-tiled online softmax
        const uint32_t qpos = c->pos0 + t;
        const uint32_t swa = kv->window;
        const uint32_t sinks = (swa > 0 && kv->sinks > 0 && kv->sinks < swa && (qpos + 1) > swa) ? kv->sinks : 0;
        const uint32_t t0 = (swa > 0 && (qpos + 1) > swa) ? (qpos + 1 - (swa - sinks)) : 0;

        uint32_t seg_beg[2], seg_end[2], n_seg = 0;
        if (sinks > 0) { seg_beg[n_seg] = 0; seg_end[n_seg] = sinks; n_seg++; }
        if (t0 <= qpos) { seg_beg[n_seg] = t0; seg_end[n_seg] = qpos + 1; n_seg++; }

        float m_run = -1e30f;
        float l_run = 0.0f;
        for (uint32_t seg = 0; seg < n_seg; seg++) {
            for (uint32_t kb = seg_beg[seg]; kb < seg_end[seg]; kb += V4_ATTN_TILE) {
                const uint32_t ke = (kb + V4_ATTN_TILE < seg_end[seg]) ? (kb + V4_ATTN_TILE) : seg_end[seg];
                const uint32_t tlen = ke - kb;
                float tmx = -1e30f;
                for (uint32_t i = 0; i < tlen; i++) {
                    const void *kh = k_base + (size_t)(kb + i) * k_ts + (size_t)kvh * k_hs;
                    float s = v4_kv_dot_f32(qh, kh, HD, k_fmt) * c->scale;
                    scores[i] = s;
                    if (s > tmx) tmx = s;
                }
                const float new_m = (tmx > m_run) ? tmx : m_run;
                if (l_run > 0.0f && new_m > m_run) {
                    const float alpha = expf(m_run - new_m);
                    l_run *= alpha;
                    v4_scale_vec_f32(oh, alpha, HD);
                }
                float32x4_t vmx = vdupq_n_f32(new_m);
                float32x4_t vsum = vzero;
                uint32_t i = 0;
                for (; i + 4 <= tlen; i += 4) {
                    float32x4_t e = v4_fast_exp_f32x4(vsubq_f32(vld1q_f32(scores + i), vmx));
                    vst1q_f32(scores + i, e);
                    vsum = vaddq_f32(vsum, e);
                }
                float tsum = vaddvq_f32(vsum);
                for (; i < tlen; i++) {
                    float e = expf(scores[i] - new_m);
                    scores[i] = e;
                    tsum += e;
                }
                m_run = new_m;
                l_run += tsum;
                for (uint32_t i2 = 0; i2 < tlen; i2++) {
                    if (scores[i2] < 1e-12f) continue;
                    const void *vh = v_base + (size_t)(kb + i2) * v_ts + (size_t)kvh * v_hs;
                    v4_kv_axpy_f32(oh, vh, scores[i2], HD, v_fmt);
                }
            }
        }
        if (l_run > 0.0f) v4_scale_vec_f32(oh, 1.0f / l_run, HD);
    }
}

static int v4_run_kv_attention(
    TriPiRuntime *rt, const TriPiKvCache *kv, const float *q_all, float *out_all,
    uint32_t NH, uint32_t M, uint32_t pos0, float scale, int32_t q_stride,
    const TriPiVerifyTree *tree
) {
    if (!kv || !q_all || !out_all || NH == 0 || kv->k.kv_heads == 0 || (NH % kv->k.kv_heads) != 0 || M == 0) {
        return TRIPI_EINVAL;
    }
    if (pos0 + M > kv->k.capacity_tokens) return TRIPI_ECAPACITY;
    V4AttnCtx ac = { kv, q_all, out_all, NH, M, pos0, scale, q_stride, tree };
    if (rt && rt->nt > 1) tripi_v4_parallel(rt, v4_attn_task, &ac);
    else v4_attn_task(0, 1, &ac);
    return TRIPI_OK;
}

int tripi_v4_kv_attention(
    const TriPiKvCache *kv, const float *q_all, float *out_all,
    uint32_t NH, uint32_t M, uint32_t pos0, float scale, int32_t q_stride
) {
    return v4_run_kv_attention(NULL, kv, q_all, out_all, NH, M, pos0, scale, q_stride, NULL);
}

int tripi_v4_kv_attention_rt(
    TriPiRuntime *rt, const TriPiKvCache *kv, const float *q_all, float *out_all,
    uint32_t NH, uint32_t M, uint32_t pos0, float scale, int32_t q_stride
) {
    return v4_run_kv_attention(rt, kv, q_all, out_all, NH, M, pos0, scale, q_stride, NULL);
}

#endif // TRIPI_ATTENTION_INC
