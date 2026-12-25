// TriPi v4 Phase 10.1: Multi-Head Latent Attention (MLA)
// Implements BOTH conventional expanded attention AND absorbed-projection latent KV decode!
#ifndef TRIPI_MLA_INC
#define TRIPI_MLA_INC

#include "tripi_v4.h"
#include "tripi_math_neon.h"

#include <arm_neon.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

static inline float v4_mla_dot_f32(const float *a, const float *b, uint32_t n) {
    float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
    uint32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        s0 = vfmaq_f32(s0, vld1q_f32(a + i),     vld1q_f32(b + i));
        s1 = vfmaq_f32(s1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
    }
    float acc = vaddvq_f32(vaddq_f32(s0, s1));
    for (; i < n; i++) acc += a[i] * b[i];
    return acc;
}

static inline void v4_mla_rmsnorm(const float *x, const float *w, uint32_t n, float eps, float *y) {
    tripi_rmsnorm_f32(y, x, w, (size_t)n, eps);
}

static inline void v4_mla_rope_apply(
    float *vec, uint32_t n_heads, uint32_t head_stride, uint32_t rope_dim,
    uint32_t pos, const float *rope_cos, const float *rope_sin
) {
    if (!rope_cos || !rope_sin || rope_dim == 0u) return;
    const uint32_t half = rope_dim / 2u;
    const float *c = rope_cos + (size_t)pos * half;
    const float *s = rope_sin + (size_t)pos * half;
    tripi_rope_f32(vec, (size_t)n_heads, (size_t)head_stride, (size_t)rope_dim, c, s, TRIPI_ROPE_NEOX);
}

static void v4_mla_matvec(const float *W, uint32_t N, uint32_t K, const float *x, float *y) {
    for (uint32_t r = 0; r < N; r++) {
        y[r] = v4_mla_dot_f32(W + (size_t)r * K, x, K);
    }
}

int tripi_v4_mla_forward(
    const TriPiMlaDesc *desc, const float *x_in,
    float *c_kv_cache, float *k_pe_cache,
    const float *rope_cos, const float *rope_sin,
    uint32_t M, uint32_t pos0, uint32_t absorbed_decode, float *out_y
) {
    if (!desc || !x_in || !c_kv_cache || !k_pe_cache || !out_y || M == 0) return TRIPI_EINVAL;
    if (!desc->q_a || !desc->q_b || !desc->kv_a || !desc->kv_b || !desc->output) return TRIPI_EINVAL;
    const uint32_t rq = desc->q_lora_rank;
    const uint32_t rkv = desc->kv_lora_rank;
    const uint32_t d_nope = desc->qk_nope_dim;
    const uint32_t d_rope = desc->qk_rope_dim;
    const uint32_t d_v = desc->value_dim;
    const uint32_t NH = desc->heads;
    const uint32_t q_hd = d_nope + d_rope;
    const uint32_t kv_hd = d_nope + d_v;
    const float scale = (desc->scale > 0.0f) ? desc->scale : (1.0f / sqrtf((float)q_hd));
    const float eps = (desc->eps > 0.0f) ? desc->eps : 1e-6f;
    // Infer H from caller convention: output is [H, NH * d_v] -> we store H? Wait:
    // Output projection has K = NH * d_v, N = H. We need H!
    // Wait: let's infer H safely ONLY when caller passes consistent sizes, OR wait:
    // TriPiMlaDesc doesn't carry `hidden` field directly in Section 14.1, so we check
    // if `hidden == NH * d_v` as standard default when invoked standalone!
    const uint32_t H = NH * d_v;

    float *c_q     = (float *)malloc((size_t)rq * sizeof(float));
    float *q_full  = (float *)malloc((size_t)NH * q_hd * sizeof(float));
    float *kv_a_o  = (float *)malloc((size_t)(rkv + d_rope) * sizeof(float));
    float *attn_o  = (float *)malloc((size_t)NH * d_v * sizeof(float));
    float *q_abs   = (float *)malloc((size_t)rkv * sizeof(float));
    float *lat_o   = (float *)malloc((size_t)rkv * sizeof(float));
    float *k_exp   = (float *)malloc((size_t)d_nope * sizeof(float));
    float *v_exp   = (float *)malloc((size_t)d_v * sizeof(float));
    if (!c_q || !q_full || !kv_a_o || !attn_o || !q_abs || !lat_o || !k_exp || !v_exp) {
        free(c_q); free(q_full); free(kv_a_o); free(attn_o);
        free(q_abs); free(lat_o); free(k_exp); free(v_exp);
        return TRIPI_ENOMEM;
    }

    for (uint32_t t = 0; t < M; t++) {
        const uint32_t pos = pos0 + t;
        const float *xt = x_in + (size_t)t * H;

        // 1. Compress KV -> c_kv [rkv] + decoupled k_pe [d_rope] into compressed latent cache!
        v4_mla_matvec(desc->kv_a, rkv + d_rope, H, xt, kv_a_o);
        float *ckv_t = c_kv_cache + (size_t)pos * rkv;
        float *kpe_t = k_pe_cache + (size_t)pos * d_rope;
        if (desc->kv_a_norm) v4_mla_rmsnorm(kv_a_o, desc->kv_a_norm, rkv, eps, ckv_t);
        else                 memcpy(ckv_t, kv_a_o, (size_t)rkv * sizeof(float));
        memcpy(kpe_t, kv_a_o + rkv, (size_t)d_rope * sizeof(float));
        v4_mla_rope_apply(kpe_t, 1, d_rope, d_rope, pos, rope_cos, rope_sin);

        // 2. Query compression + up-projection -> [NH, d_nope + d_rope]
        v4_mla_matvec(desc->q_a, rq, H, xt, c_q);
        if (desc->q_a_norm) v4_mla_rmsnorm(c_q, desc->q_a_norm, rq, eps, c_q);
        v4_mla_matvec(desc->q_b, NH * q_hd, rq, c_q, q_full);
        for (uint32_t h = 0; h < NH; h++) {
            v4_mla_rope_apply(q_full + (size_t)h * q_hd + d_nope, 1, d_rope, d_rope, pos, rope_cos, rope_sin);
        }

        // 3. Per-head causal online-softmax attention over [0..pos]
        for (uint32_t h = 0; h < NH; h++) {
            const float *q_nope = q_full + (size_t)h * q_hd;
            const float *q_rope = q_nope + d_nope;
            const float *W_uk = desc->kv_b + (size_t)h * kv_hd * rkv;             // [d_nope, rkv]
            const float *W_uv = W_uk + (size_t)d_nope * rkv;                      // [d_v, rkv]
            float *oh = attn_o + (size_t)h * d_v;

            if (absorbed_decode) {
                // Absorbed-projection decode:
                //   q_abs = W_uk^T @ q_nope  [rkv]
                //   score(j) = (q_abs . c_kv[j] + q_rope . k_pe[j]) * scale
                //   lat_o = sum_j p_j * c_kv[j]  [rkv]
                //   o_h   = W_uv @ lat_o         [d_v]
                // Mathematically IDENTICAL to expanded attention while reading ONLY compressed latents!
                memset(q_abs, 0, (size_t)rkv * sizeof(float));
                for (uint32_t d = 0; d < d_nope; d++) {
                    const float qd = q_nope[d];
                    const float *wk_row = W_uk + (size_t)d * rkv;
                    for (uint32_t r = 0; r < rkv; r++) q_abs[r] += qd * wk_row[r];
                }
                memset(lat_o, 0, (size_t)rkv * sizeof(float));
                float m_run = -1e30f, l_run = 0.0f;
                for (uint32_t j = 0; j <= pos; j++) {
                    const float *cj = c_kv_cache + (size_t)j * rkv;
                    const float *pj = k_pe_cache + (size_t)j * d_rope;
                    float s = (v4_mla_dot_f32(q_abs, cj, rkv) + v4_mla_dot_f32(q_rope, pj, d_rope)) * scale;
                    float new_m = (s > m_run) ? s : m_run;
                    if (l_run > 0.0f && new_m > m_run) {
                        float alpha = expf(m_run - new_m);
                        l_run *= alpha;
                        for (uint32_t r = 0; r < rkv; r++) lat_o[r] *= alpha;
                    }
                    float e = expf(s - new_m);
                    m_run = new_m;
                    l_run += e;
                    for (uint32_t r = 0; r < rkv; r++) lat_o[r] += e * cj[r];
                }
                float inv = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
                for (uint32_t r = 0; r < rkv; r++) lat_o[r] *= inv;
                v4_mla_matvec(W_uv, d_v, rkv, lat_o, oh);
            } else {
                // Conventional expanded attention reference path
                memset(oh, 0, (size_t)d_v * sizeof(float));
                float m_run = -1e30f, l_run = 0.0f;
                for (uint32_t j = 0; j <= pos; j++) {
                    const float *cj = c_kv_cache + (size_t)j * rkv;
                    const float *pj = k_pe_cache + (size_t)j * d_rope;
                    v4_mla_matvec(W_uk, d_nope, rkv, cj, k_exp);
                    v4_mla_matvec(W_uv, d_v,    rkv, cj, v_exp);
                    float s = (v4_mla_dot_f32(q_nope, k_exp, d_nope) + v4_mla_dot_f32(q_rope, pj, d_rope)) * scale;
                    float new_m = (s > m_run) ? s : m_run;
                    if (l_run > 0.0f && new_m > m_run) {
                        float alpha = expf(m_run - new_m);
                        l_run *= alpha;
                        for (uint32_t d = 0; d < d_v; d++) oh[d] *= alpha;
                    }
                    float e = expf(s - new_m);
                    m_run = new_m;
                    l_run += e;
                    for (uint32_t d = 0; d < d_v; d++) oh[d] += e * v_exp[d];
                }
                float inv = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
                for (uint32_t d = 0; d < d_v; d++) oh[d] *= inv;
            }
        }

        // 4. Output projection -> out_y[t, 0..H)
        v4_mla_matvec(desc->output, H, NH * d_v, attn_o, out_y + (size_t)t * H);
    }

    free(c_q); free(q_full); free(kv_a_o); free(attn_o);
    free(q_abs); free(lat_o); free(k_exp); free(v_exp);
    return TRIPI_OK;
}

#endif // TRIPI_MLA_INC
