/*
 * tripi_v4_gdn.c - Explicit Handle-Based Recurrent/Specialty Subsystems for TriPiV4Moe:
 *   - PrismML Hadamard Activation Rotation (Ternary-Bonsai-2.5-27B PQ2_0 / Q2_0)
 *   - ShortConv (LFM2 3-tap, LFM3 7-tap, generic N-tap)
 *   - Gated DeltaNet (Qwen3.5 / SmolSwarm / EcoSlop / Quokka / Qwen3.8 / Bonsai / Loyal)
 *     including SoloSpec Tree Conv1D + Heavy-Path Tree Recurrence & Fast State Replay
 *   - ZAYA1.5 CCA (Depthwise + Grouped Conv1D + Delayed Value + QKNorm + Canvas)
 *     & Nonlinear Cross-Layer EDA Router + Input Residual Scaling
 *   - LoopRes Recurrent-Depth Routing (Sabi-Noema-1.5 / arXiv:2611.31094)
 *
 * ZERO globals, ZERO TLS bindings, ZERO abort()/exit().
 * Dual-platform: full ARMv9.2 NEON on __aarch64__ + clean portable scalar fallback on x86_64.
 */
#define _GNU_SOURCE
#include "tripi_v4_moe_internal.h"

#include <math.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

/* ============================================================================
 * 1. Exact PrismML Hadamard Activation Rotation (Normalized Sylvester FWHT)
 * ============================================================================ */

const float *v4_moe_int_hdmd_find_signs(const TriPiV4Moe *m, int K) {
    for (int i = 0; i < m->hdmd_n_signs; i++) {
        if (m->hdmd_sign_w[i] == K) return m->hdmd_sign_p[i];
    }
    return NULL;
}

uint32_t v4_moe_int_hdmd_layer_mask(const TriPiV4Moe *m, int layer) {
    if (m->hdmd_block_size <= 0 || !m->hdmd_layer_masks || layer < 0 || layer >= m->spec.nl) return 0;
    return m->hdmd_layer_masks[layer];
}

typedef struct {
    const float *src;
    float       *dst;
    const float *signs;
    int          n, K, bs;
    int          gdn_hd, gdn_nk, gdn_rep;
} V4HdmdCtx;

static void v4_hdmd_task(int tid, int nt, void *p) {
    V4HdmdCtx *c = (V4HdmdCtx *)p;
    const int K = c->K, bs = c->bs;
    for (int t = tid; t < c->n; t += nt) {
        const float *sr = c->src + (size_t)t * (size_t)K;
        float *dr = c->dst + (size_t)t * (size_t)K;
        if (c->gdn_rep > 1) {
            const int hd = c->gdn_hd, nk = c->gdn_nk, rep = c->gdn_rep;
            for (int r = 0; r < rep; r++) {
                for (int k = 0; k < nk; k++) {
                    const int src_hv = r * nk + k;
                    const int dst_hv = k * rep + r;
                    memcpy(dr + (size_t)dst_hv * (size_t)hd,
                           sr + (size_t)src_hv * (size_t)hd,
                           (size_t)hd * sizeof(float));
                }
            }
        } else if (dr != sr) {
            memcpy(dr, sr, (size_t)K * sizeof(float));
        }
        if (c->signs) {
            int i = 0;
#if defined(__aarch64__)
            for (; i + 4 <= K; i += 4) {
                vst1q_f32(dr + i, vmulq_f32(vld1q_f32(dr + i), vld1q_f32(c->signs + i)));
            }
#endif
            for (; i < K; i++) dr[i] *= c->signs[i];
        }
        tripi_fwht_f32_inplace(dr, K, bs);
    }
}

void v4_moe_int_hdmd_transform_batch(
    TriPiV4Moe *m, const float *src, float *dst, int n, int K, int gdn_hd, int gdn_nk, int gdn_rep
) {
    V4HdmdCtx c = {
        src, dst, v4_moe_int_hdmd_find_signs(m, K), n, K, m->hdmd_block_size, gdn_hd, gdn_nk, gdn_rep
    };
    if (n >= 4 && tripi_runtime_get_active_threads(m->rt) > 1) {
        tripi_v4_parallel(m->rt, v4_hdmd_task, &c);
    } else {
        v4_hdmd_task(0, 1, &c);
    }
}

void v4_moe_int_hdmd_transform_slice_batch(
    TriPiV4Moe *m, const float *src, float *dst, int n, int k_off, int k_len, int K_full
) {
    const float *full_s = v4_moe_int_hdmd_find_signs(m, K_full);
    V4HdmdCtx c = { src, dst, full_s ? (full_s + k_off) : NULL, n, k_len, m->hdmd_block_size, 0, 0, 0 };
    if (n >= 4 && tripi_runtime_get_active_threads(m->rt) > 1) {
        tripi_v4_parallel(m->rt, v4_hdmd_task, &c);
    } else {
        v4_hdmd_task(0, 1, &c);
    }
}

void v4_moe_int_hdmd_inverse_row(const TriPiV4Moe *m, float *x, int K) {
    if (m->hdmd_block_size <= 0) return;
    tripi_fwht_f32_inplace(x, K, m->hdmd_block_size);
    const float *signs = v4_moe_int_hdmd_find_signs(m, K);
    if (signs) {
        int i = 0;
#if defined(__aarch64__)
        for (; i + 4 <= K; i += 4) {
            vst1q_f32(x + i, vmulq_f32(vld1q_f32(x + i), vld1q_f32(signs + i)));
        }
#endif
        for (; i < K; i++) x[i] *= signs[i];
    }
}

const float *v4_moe_int_hdmd_prep_head_row(TriPiV4Moe *m, const float *h_in, float *tmp_buf, int H) {
    if (m->hdmd_block_size > 0 && (m->hdmd_global_mask & TRIPI_V4_HDMD_OUTPUT)) {
        v4_moe_int_hdmd_transform_batch(m, h_in, tmp_buf, 1, H, 0, 0, 0);
        return tmp_buf;
    }
    return h_in;
}

void tripi_v4_moe_set_hadamard(
    TriPiV4Moe *m, int block_size, int gdn_v_grouped, uint32_t global_mask,
    const uint32_t *layer_masks, int nl,
    int n_sign_widths, const int32_t *sign_widths, const float *const *sign_ptrs
) {
    if (!m || !m->active) return;
    free(m->hdmd_layer_masks);
    m->hdmd_layer_masks = NULL;
    for (int i = 0; i < m->hdmd_n_signs; i++) {
        free(m->hdmd_sign_p[i]);
        m->hdmd_sign_p[i] = NULL;
    }
    m->hdmd_n_signs = 0;
    free(m->hdmd_buf);
    m->hdmd_buf = NULL;
    m->hdmd_block_size = block_size;
    m->hdmd_gdn_v_grouped = gdn_v_grouped;
    m->hdmd_global_mask = global_mask;
    if (block_size <= 0) return;

    if (nl > m->spec.nl) nl = m->spec.nl;
    m->hdmd_layer_masks = (uint32_t *)calloc((size_t)m->spec.nl, sizeof(uint32_t));
    if (!m->hdmd_layer_masks) {
        m->hdmd_block_size = 0;
        m->hdmd_global_mask = 0;
        return;
    }
    if (layer_masks && nl > 0) {
        memcpy(m->hdmd_layer_masks, layer_masks, (size_t)nl * sizeof(uint32_t));
    }

    int max_k = m->spec.H;
    if (m->spec.NH * m->spec.HD > max_k) max_k = m->spec.NH * m->spec.HD;
    if (m->spec.gdn_nv * m->spec.gdn_dv > max_k) max_k = m->spec.gdn_nv * m->spec.gdn_dv;
    for (int l = 0; l < m->spec.nl; l++) {
        if (m->layers[l].ff_exp > max_k) max_k = m->layers[l].ff_exp;
        if (m->layers[l].shexp_ff > max_k) max_k = m->layers[l].shexp_ff;
    }
    if (n_sign_widths > 16) n_sign_widths = 16;
    for (int i = 0; i < n_sign_widths; i++) {
        if (!sign_widths || !sign_ptrs) break;
        int w = sign_widths[i];
        if (w <= 0 || !sign_ptrs[i]) continue;
        float *sp_buf = (float *)v4_aligned_alloc((size_t)w * sizeof(float));
        if (!sp_buf) goto hdmd_fail;
        m->hdmd_sign_w[m->hdmd_n_signs] = w;
        m->hdmd_sign_p[m->hdmd_n_signs] = sp_buf;
        memcpy(sp_buf, sign_ptrs[i], (size_t)w * sizeof(float));
        if (w > max_k) max_k = w;
        m->hdmd_n_signs++;
    }
    m->hdmd_buf = (float *)v4_aligned_alloc((size_t)m->max_pf * (size_t)max_k * sizeof(float));
    if (!m->hdmd_buf) goto hdmd_fail;
    return;

hdmd_fail:
    free(m->hdmd_layer_masks);
    m->hdmd_layer_masks = NULL;
    for (int i = 0; i < m->hdmd_n_signs; i++) {
        free(m->hdmd_sign_p[i]);
        m->hdmd_sign_p[i] = NULL;
    }
    m->hdmd_n_signs = 0;
    free(m->hdmd_buf);
    m->hdmd_buf = NULL;
    m->hdmd_block_size = 0;
    m->hdmd_global_mask = 0;
}

/* ============================================================================
 * 2. LFM2 (3-tap) / LFM3 (7-tap) / Generic ShortConv Mixer
 * ============================================================================ */

void v4_moe_int_shortconv_run(
    TriPiV4Moe *m, const TriPiV4MoeLayer *L, int l_w, int l, int n, int pos0
) {
    const int H = m->spec.H;
    const int k_st = m->shortconv_k_state;
    if (pos0 == 0) memset(m->conv_state[l], 0, (size_t)k_st * (size_t)H * sizeof(float));

    const uint8_t *wi = (n > 1 && L->wq_pf) ? L->wq_pf : L->wq;
    const int      ti = (n > 1 && L->wq_pf) ? L->tq_pf : L->tq;
    const uint8_t *wo = (n > 1 && L->wo_pf) ? L->wo_pf : L->wo;
    const int      to = (n > 1 && L->wo_pf) ? L->to_pf : L->to;

    v4_linear_batch(m->rt, &m->abuf, wi, ti, 3 * H, H, n, m->h_buf, m->conv_in, 3 * H);
    v4_moe_apply_lora_slot(m, l_w, TRIPI_LORA_Q, m->h_buf, H, n, m->conv_in, 3 * H);

    if (m->spec_capture && n <= m->spec_cap && m->spec_conv_in && m->spec_conv_in[l]) {
        memcpy(m->spec_conv_in[l], m->conv_in, (size_t)n * 3u * (size_t)H * sizeof(float));
    }

    if (k_st == 2) {
        const float *w0 = L->conv_w;
        const float *w1 = L->conv_w + H;
        const float *w2 = L->conv_w + 2 * H;
        float *st0 = m->conv_state[l];
        float *st1 = m->conv_state[l] + H;
        for (int t = 0; t < n; t++) {
            const float *bcg = m->conv_in + (size_t)t * (size_t)(3 * H);
            const float *bv = bcg, *cv = bcg + H, *gv = bcg + 2 * H;
            float *dst = m->conv_mid + (size_t)t * (size_t)H;
            int d = 0;
#if defined(__aarch64__)
            for (; d + 4 <= H; d += 4) {
                float32x4_t u2 = vmulq_f32(vld1q_f32(bv + d), vld1q_f32(gv + d));
                float32x4_t u0 = vld1q_f32(st0 + d);
                float32x4_t u1 = vld1q_f32(st1 + d);
                float32x4_t v = vfmaq_f32(
                    vfmaq_f32(vmulq_f32(u0, vld1q_f32(w0 + d)), u1, vld1q_f32(w1 + d)),
                    u2, vld1q_f32(w2 + d));
                vst1q_f32(dst + d, vmulq_f32(vld1q_f32(cv + d), v));
                vst1q_f32(st0 + d, u1);
                vst1q_f32(st1 + d, u2);
            }
#endif
            for (; d < H; d++) {
                float u2 = bv[d] * gv[d];
                float u0 = st0[d], u1 = st1[d];
                float v = u0 * w0[d] + u1 * w1[d] + u2 * w2[d];
                dst[d] = cv[d] * v;
                st0[d] = u1;
                st1[d] = u2;
            }
        }
    } else if (k_st == 6) {
        const float *w0 = L->conv_w,         *w1 = L->conv_w + H,     *w2 = L->conv_w + 2 * H;
        const float *w3 = L->conv_w + 3 * H, *w4 = L->conv_w + 4 * H, *w5 = L->conv_w + 5 * H;
        const float *w6 = L->conv_w + 6 * H;
        float *st0 = m->conv_state[l],         *st1 = m->conv_state[l] + H,     *st2 = m->conv_state[l] + 2 * H;
        float *st3 = m->conv_state[l] + 3 * H, *st4 = m->conv_state[l] + 4 * H, *st5 = m->conv_state[l] + 5 * H;
        for (int t = 0; t < n; t++) {
            const float *bcg = m->conv_in + (size_t)t * (size_t)(3 * H);
            const float *bv = bcg, *cv = bcg + H, *gv = bcg + 2 * H;
            float *dst = m->conv_mid + (size_t)t * (size_t)H;
            int d = 0;
#if defined(__aarch64__)
            for (; d + 4 <= H; d += 4) {
                float32x4_t u0 = vld1q_f32(st0 + d), u1 = vld1q_f32(st1 + d), u2 = vld1q_f32(st2 + d);
                float32x4_t u3 = vld1q_f32(st3 + d), u4 = vld1q_f32(st4 + d), u5 = vld1q_f32(st5 + d);
                float32x4_t u6 = vmulq_f32(vld1q_f32(bv + d), vld1q_f32(gv + d));
                float32x4_t v = vmulq_f32(u0, vld1q_f32(w0 + d));
                v = vfmaq_f32(v, u1, vld1q_f32(w1 + d));
                v = vfmaq_f32(v, u2, vld1q_f32(w2 + d));
                v = vfmaq_f32(v, u3, vld1q_f32(w3 + d));
                v = vfmaq_f32(v, u4, vld1q_f32(w4 + d));
                v = vfmaq_f32(v, u5, vld1q_f32(w5 + d));
                v = vfmaq_f32(v, u6, vld1q_f32(w6 + d));
                vst1q_f32(dst + d, vmulq_f32(vld1q_f32(cv + d), v));
                vst1q_f32(st0 + d, u1); vst1q_f32(st1 + d, u2); vst1q_f32(st2 + d, u3);
                vst1q_f32(st3 + d, u4); vst1q_f32(st4 + d, u5); vst1q_f32(st5 + d, u6);
            }
#endif
            for (; d < H; d++) {
                float u0 = st0[d], u1 = st1[d], u2 = st2[d];
                float u3 = st3[d], u4 = st4[d], u5 = st5[d];
                float u6 = bv[d] * gv[d];
                float v = u0 * w0[d] + u1 * w1[d] + u2 * w2[d] + u3 * w3[d]
                        + u4 * w4[d] + u5 * w5[d] + u6 * w6[d];
                dst[d] = cv[d] * v;
                st0[d] = u1; st1[d] = u2; st2[d] = u3;
                st3[d] = u4; st4[d] = u5; st5[d] = u6;
            }
        }
    } else {
        for (int t = 0; t < n; t++) {
            const float *bcg = m->conv_in + (size_t)t * (size_t)(3 * H);
            const float *bv = bcg, *cv = bcg + H, *gv = bcg + 2 * H;
            float *dst = m->conv_mid + (size_t)t * (size_t)H;
            int d = 0;
#if defined(__aarch64__)
            for (; d + 4 <= H; d += 4) {
                float32x4_t u_new = vmulq_f32(vld1q_f32(bv + d), vld1q_f32(gv + d));
                float32x4_t v = vmulq_f32(u_new, vld1q_f32(L->conv_w + (size_t)k_st * (size_t)H + d));
                for (int k = 0; k < k_st; k++) {
                    v = vfmaq_f32(v, vld1q_f32(m->conv_state[l] + (size_t)k * (size_t)H + d),
                                     vld1q_f32(L->conv_w + (size_t)k * (size_t)H + d));
                }
                vst1q_f32(dst + d, vmulq_f32(vld1q_f32(cv + d), v));
                for (int k = 0; k + 1 < k_st; k++) {
                    vst1q_f32(m->conv_state[l] + (size_t)k * (size_t)H + d,
                              vld1q_f32(m->conv_state[l] + (size_t)(k + 1) * (size_t)H + d));
                }
                vst1q_f32(m->conv_state[l] + (size_t)(k_st - 1) * (size_t)H + d, u_new);
            }
#endif
            for (; d < H; d++) {
                float u_new = bv[d] * gv[d];
                float v = u_new * L->conv_w[(size_t)k_st * (size_t)H + d];
                for (int k = 0; k < k_st; k++) {
                    v += m->conv_state[l][(size_t)k * (size_t)H + d] * L->conv_w[(size_t)k * (size_t)H + d];
                }
                dst[d] = cv[d] * v;
                for (int k = 0; k + 1 < k_st; k++) {
                    m->conv_state[l][(size_t)k * (size_t)H + d] =
                        m->conv_state[l][(size_t)(k + 1) * (size_t)H + d];
                }
                m->conv_state[l][(size_t)(k_st - 1) * (size_t)H + d] = u_new;
            }
        }
    }

    v4_linear_batch(m->rt, &m->abuf, wo, to, H, H, n, m->conv_mid, m->o_buf, H);
    v4_moe_apply_lora_slot(m, l_w, TRIPI_LORA_O, m->conv_mid, H, n, m->o_buf, H);
}

/* ============================================================================
 * 3. Gated DeltaNet: Conv1D+SiLU, L2Norm, Single-Pass / Tiled / Tree Recurrence
 * ============================================================================ */

void v4_moe_int_gdn_run_conv_silu(TriPiV4Moe *m, const TriPiV4MoeLayer *L, int layer, int n, int gdn_c) {
    if (m->ss_has_gdn_parents && n == m->ss_n_rows) {
        TriPiV4GdnTreeConvCtx tc = { L->conv_w, m->conv_state[layer], m->gdn_qkv, m->ss_gdn_parents, n, gdn_c };
        if (n >= 4 && tripi_runtime_get_active_threads(m->rt) > 1) {
            tripi_v4_parallel(m->rt, v4_gdn_tree_conv_silu_task, &tc);
        } else {
            v4_gdn_tree_conv_silu_task(0, 1, &tc);
        }
    } else {
        TriPiV4GdnConvCtx cc = { L->conv_w, m->conv_state[layer], m->gdn_qkv, n, gdn_c };
        if (n >= 4 && tripi_runtime_get_active_threads(m->rt) > 1) {
            tripi_v4_parallel(m->rt, v4_gdn_conv_silu_task, &cc);
        } else {
            v4_gdn_conv_silu_task(0, 1, &cc);
        }
    }
}

typedef struct {
    float *qkv;
    float *kq_out_opt;
    int    n, NK, DK, gdn_c;
    float  eps;
} V4GdnL2NormCtx;

static void v4_gdn_l2norm_qk_task(int tid, int nt, void *p) {
    const V4GdnL2NormCtx *c = (const V4GdnL2NormCtx *)p;
    const int n = c->n, NK = c->NK, DK = c->DK, gdn_c = c->gdn_c;
    const float eps = c->eps;
    const int total = n * NK;
    const int lo = (nt <= 1) ? 0 : (total * tid) / nt;
    const int hi = (nt <= 1) ? total : (total * (tid + 1)) / nt;
    const size_t k_off = (size_t)NK * (size_t)DK;
    for (int idx = lo; idx < hi; idx++) {
        const int t  = idx / NK;
        const int hk = idx % NK;
        float *qh = c->qkv + (size_t)t * (size_t)gdn_c + (size_t)hk * (size_t)DK;
        float *kh = qh + k_off;
        float sq_f = 0.0f, sk_f = 0.0f, sqk_f = 0.0f;
        int i = 0;
#if defined(__aarch64__)
        float32x4_t sq0 = vdupq_n_f32(0.0f), sq1 = vdupq_n_f32(0.0f);
        float32x4_t sk0 = vdupq_n_f32(0.0f), sk1 = vdupq_n_f32(0.0f);
        if (c->kq_out_opt) {
            float32x4_t sqk0 = vdupq_n_f32(0.0f), sqk1 = vdupq_n_f32(0.0f);
            for (; i + 8 <= DK; i += 8) {
                float32x4_t vq0 = vld1q_f32(qh + i),     vq1 = vld1q_f32(qh + i + 4);
                float32x4_t vk0 = vld1q_f32(kh + i),     vk1 = vld1q_f32(kh + i + 4);
                sq0  = vfmaq_f32(sq0,  vq0, vq0); sq1  = vfmaq_f32(sq1,  vq1, vq1);
                sk0  = vfmaq_f32(sk0,  vk0, vk0); sk1  = vfmaq_f32(sk1,  vk1, vk1);
                sqk0 = vfmaq_f32(sqk0, vq0, vk0); sqk1 = vfmaq_f32(sqk1, vq1, vk1);
            }
            for (; i + 4 <= DK; i += 4) {
                float32x4_t vq0 = vld1q_f32(qh + i);
                float32x4_t vk0 = vld1q_f32(kh + i);
                sq0  = vfmaq_f32(sq0,  vq0, vq0);
                sk0  = vfmaq_f32(sk0,  vk0, vk0);
                sqk0 = vfmaq_f32(sqk0, vq0, vk0);
            }
            sq_f  = vaddvq_f32(vaddq_f32(sq0,  sq1));
            sk_f  = vaddvq_f32(vaddq_f32(sk0,  sk1));
            sqk_f = vaddvq_f32(vaddq_f32(sqk0, sqk1));
        } else {
            for (; i + 8 <= DK; i += 8) {
                float32x4_t vq0 = vld1q_f32(qh + i), vq1 = vld1q_f32(qh + i + 4);
                float32x4_t vk0 = vld1q_f32(kh + i), vk1 = vld1q_f32(kh + i + 4);
                sq0 = vfmaq_f32(sq0, vq0, vq0); sq1 = vfmaq_f32(sq1, vq1, vq1);
                sk0 = vfmaq_f32(sk0, vk0, vk0); sk1 = vfmaq_f32(sk1, vk1, vk1);
            }
            for (; i + 4 <= DK; i += 4) {
                float32x4_t vq0 = vld1q_f32(qh + i);
                float32x4_t vk0 = vld1q_f32(kh + i);
                sq0 = vfmaq_f32(sq0, vq0, vq0);
                sk0 = vfmaq_f32(sk0, vk0, vk0);
            }
            sq_f = vaddvq_f32(vaddq_f32(sq0, sq1));
            sk_f = vaddvq_f32(vaddq_f32(sk0, sk1));
        }
#endif
        for (; i < DK; i++) {
            sq_f += qh[i] * qh[i];
            sk_f += kh[i] * kh[i];
            if (c->kq_out_opt) sqk_f += qh[i] * kh[i];
        }
        const float iq_s = 1.0f / sqrtf(sq_f + eps);
        const float ik_s = 1.0f / sqrtf(sk_f + eps);
        i = 0;
#if defined(__aarch64__)
        float32x4_t iq = vdupq_n_f32(iq_s);
        float32x4_t ik = vdupq_n_f32(ik_s);
        for (; i + 8 <= DK; i += 8) {
            vst1q_f32(qh + i,     vmulq_f32(vld1q_f32(qh + i),     iq));
            vst1q_f32(qh + i + 4, vmulq_f32(vld1q_f32(qh + i + 4), iq));
            vst1q_f32(kh + i,     vmulq_f32(vld1q_f32(kh + i),     ik));
            vst1q_f32(kh + i + 4, vmulq_f32(vld1q_f32(kh + i + 4), ik));
        }
        for (; i + 4 <= DK; i += 4) {
            vst1q_f32(qh + i, vmulq_f32(vld1q_f32(qh + i), iq));
            vst1q_f32(kh + i, vmulq_f32(vld1q_f32(kh + i), ik));
        }
#endif
        for (; i < DK; i++) {
            qh[i] *= iq_s;
            kh[i] *= ik_s;
        }
        if (c->kq_out_opt) {
            c->kq_out_opt[(size_t)idx] = sqk_f * (iq_s * ik_s);
        }
    }
}

void v4_moe_int_gdn_l2norm_qk(
    float *qkv, int n, int NK, int DK, int gdn_c, float eps, float *kq_out_opt
) {
    V4GdnL2NormCtx ctx = { qkv, kq_out_opt, n, NK, DK, gdn_c, eps };
    v4_gdn_l2norm_qk_task(0, 1, &ctx);
}

void v4_moe_int_gdn_l2norm_qk_parallel(
    TriPiRuntime *rt, float *qkv, int n, int NK, int DK, int gdn_c, float eps, float *kq_out_opt
) {
    V4GdnL2NormCtx ctx = { qkv, kq_out_opt, n, NK, DK, gdn_c, eps };
    if (rt && n * NK >= 64 && tripi_runtime_get_active_threads(rt) > 1) {
        tripi_v4_parallel(rt, v4_gdn_l2norm_qk_task, &ctx);
    } else {
        v4_gdn_l2norm_qk_task(0, 1, &ctx);
    }
}

typedef struct {
    const TriPiRuntime *rt;
    float              *out;
    const float        *z;
    int                 count;
} V4GdnGateCtx;

static void v4_gdn_gate_task(int tid, int nt, void *p) {
    const V4GdnGateCtx *c = (const V4GdnGateCtx *)p;
    int lo, hi;
    tripi_v4_split_range_nt(c->rt, tid, nt, c->count, 4, &lo, &hi);
    if (lo < hi) v4_gdn_gate_range(c->out + lo, c->z + lo, hi - lo);
}

void v4_moe_int_gdn_gate_parallel(TriPiV4Moe *m, float *out, const float *z, int count) {
    if (count >= 4096 && tripi_runtime_get_active_threads(m->rt) > 1) {
        V4GdnGateCtx gc = { m->rt, out, z, count };
        tripi_v4_parallel(m->rt, v4_gdn_gate_task, &gc);
    } else if (count > 0) {
        v4_gdn_gate_range(out, z, count);
    }
}

typedef struct {
    const TriPiV4MoeLayer *L;
    int                    layer, n, NK, NV, DK, DV, C;
    float                  eps;
    const float           *S_in;
    float                 *S_out;
    const float           *qkv;
    const float           *z_all;
    const float           *alpha;
    const float           *beta;
    const float           *kq_all;
    float                 *out_all;
    int                    row_tile;
    int                    use_wy;
    _Atomic int            next_hv;
} V4GdnRecCtx;

static inline void v4_gdn_wy_dot4x4_f32(
    const float *a0, const float *a1, const float *a2, const float *a3,
    const float *b0, const float *b1, const float *b2, const float *b3,
    int K, float out0[4], float out1[4], float out2[4], float out3[4]
) {
#if defined(__aarch64__)
    float32x4_t c00 = vdupq_n_f32(0.0f), c01 = vdupq_n_f32(0.0f), c02 = vdupq_n_f32(0.0f), c03 = vdupq_n_f32(0.0f);
    float32x4_t c10 = vdupq_n_f32(0.0f), c11 = vdupq_n_f32(0.0f), c12 = vdupq_n_f32(0.0f), c13 = vdupq_n_f32(0.0f);
    float32x4_t c20 = vdupq_n_f32(0.0f), c21 = vdupq_n_f32(0.0f), c22 = vdupq_n_f32(0.0f), c23 = vdupq_n_f32(0.0f);
    float32x4_t c30 = vdupq_n_f32(0.0f), c31 = vdupq_n_f32(0.0f), c32 = vdupq_n_f32(0.0f), c33 = vdupq_n_f32(0.0f);
    for (int k = 0; k < K; k += 4) {
        float32x4_t va0 = vld1q_f32(a0 + k);
        float32x4_t va1 = vld1q_f32(a1 + k);
        float32x4_t va2 = vld1q_f32(a2 + k);
        float32x4_t va3 = vld1q_f32(a3 + k);
        float32x4_t vb0 = vld1q_f32(b0 + k);
        float32x4_t vb1 = vld1q_f32(b1 + k);
        float32x4_t vb2 = vld1q_f32(b2 + k);
        float32x4_t vb3 = vld1q_f32(b3 + k);
        c00 = vfmaq_f32(c00, va0, vb0); c01 = vfmaq_f32(c01, va0, vb1); c02 = vfmaq_f32(c02, va0, vb2); c03 = vfmaq_f32(c03, va0, vb3);
        c10 = vfmaq_f32(c10, va1, vb0); c11 = vfmaq_f32(c11, va1, vb1); c12 = vfmaq_f32(c12, va1, vb2); c13 = vfmaq_f32(c13, va1, vb3);
        c20 = vfmaq_f32(c20, va2, vb0); c21 = vfmaq_f32(c21, va2, vb1); c22 = vfmaq_f32(c22, va2, vb2); c23 = vfmaq_f32(c23, va2, vb3);
        c30 = vfmaq_f32(c30, va3, vb0); c31 = vfmaq_f32(c31, va3, vb1); c32 = vfmaq_f32(c32, va3, vb2); c33 = vfmaq_f32(c33, va3, vb3);
    }
    vst1q_f32(out0, vpaddq_f32(vpaddq_f32(c00, c01), vpaddq_f32(c02, c03)));
    vst1q_f32(out1, vpaddq_f32(vpaddq_f32(c10, c11), vpaddq_f32(c12, c13)));
    vst1q_f32(out2, vpaddq_f32(vpaddq_f32(c20, c21), vpaddq_f32(c22, c23)));
    vst1q_f32(out3, vpaddq_f32(vpaddq_f32(c30, c31), vpaddq_f32(c32, c33)));
#else
    const float *as[4] = { a0, a1, a2, a3 };
    const float *bs[4] = { b0, b1, b2, b3 };
    float *os[4] = { out0, out1, out2, out3 };
    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 4; j++) {
            float acc = 0.0f;
            for (int k = 0; k < K; k++) acc += as[i][k] * bs[j][k];
            os[i][j] = acc;
        }
    }
#endif
}

static inline void v4_gdn_wy_apply_gate(float *out_h, const float *z, int DV, int gate_mode) {
    if (!z || gate_mode == 0) return;
    if (gate_mode == 1) {
        v4_gdn_gate_range(out_h, z, DV);
    } else if (gate_mode == 2) {
        int j = 0;
#if defined(__aarch64__)
        for (; j + 4 <= DV; j += 4) {
            float32x4_t vz = vld1q_f32(z + j);
            vst1q_f32(out_h + j, vmulq_f32(vld1q_f32(out_h + j), tripi_sigmoid_f32x4(vz)));
        }
#endif
        for (; j < DV; j++) out_h[j] *= tripi_sigmoid_f32(z[j]);
    }
}

/* Chunked WY / UT matrix-form GDN prefill (B=32).
 * Algebraically equivalent to the sequential recurrence:
 *   S^{(t+1)} = exp(g_t) S^{(t)} + d_t k_t^T
 *   d_t = beta_t * (v_t - exp(g_t) S^{(t)} k_t)
 *   o_t = (1/sqrt(DK)) * (exp(g_t) S^{(t)} q_t + d_t (k_t . q_t))
 * with state materialized once per 32-token block using register-blocked NEON GEMMs. */
int v4_gdn_wy_run_head(
    int hv, int hk, int off, int n, int NK, int NV, int DK, int DV, int C,
    float a_val, float dt_b, const float *ssm_norm, float eps, int gate_mode,
    const float *S_in0, float *S_out,
    const float *qkv, const float *z_all, const float *alpha, const float *beta,
    const float *kq_all, float *out_all,
    float *scratch
) {
    if (n < 16 || DK < 4 || DV < 4 || (DK & 3) != 0 || (DV & 3) != 0 || !scratch) return 0;
    if (!isfinite(a_val) || !isfinite(dt_b) || a_val > 0.0f) return 0;

    const float scale = 1.0f / sqrtf((float)DK);
    float *K_blk = scratch;
    float *Q_blk = K_blk + (size_t)TRIPI_V4_GDN_WY_B * (size_t)DK;
    float *D_buf = Q_blk + (size_t)TRIPI_V4_GDN_WY_B * (size_t)DK;
    float *P_buf = D_buf + (size_t)TRIPI_V4_GDN_WY_B * (size_t)DV;

    float  L_mat[TRIPI_V4_GDN_WY_B * TRIPI_V4_GDN_WY_B] __attribute__((aligned(64)));
    float  M_mat[TRIPI_V4_GDN_WY_B * TRIPI_V4_GDN_WY_B] __attribute__((aligned(64)));
    double G_cum[TRIPI_V4_GDN_WY_B];
    float  exp_G[TRIPI_V4_GDN_WY_B];
    float  beta_t[TRIPI_V4_GDN_WY_B];

    for (int t0 = 0; t0 < n; t0 += TRIPI_V4_GDN_WY_B) {
        const int tb = (t0 + TRIPI_V4_GDN_WY_B <= n) ? TRIPI_V4_GDN_WY_B : (n - t0);
        const float *S_rd = (t0 == 0) ? S_in0 : S_out;

        /* 1. Pack Q_blk / K_blk and accumulate log-decay prefix sums G_cum in double */
        double g_acc = 0.0;
        int chunk_ok = 1;
        for (int tt = 0; tt < tb; tt++) {
            const int gt = off + t0 + tt;
            const size_t ix = (size_t)gt * (size_t)NV + (size_t)hv;
            const float alp = alpha[ix] + dt_b;
            const float sp  = (alp > 20.0f) ? alp : log1pf(expf(alp));
            const float g_v = a_val * sp;
            if (!isfinite(g_v) || g_v > 0.0f) { chunk_ok = 0; break; }
            g_acc += (double)g_v;
            G_cum[tt]  = g_acc;
            exp_G[tt]  = (g_acc < -88.0) ? 0.0f : expf((float)g_acc);
            beta_t[tt] = 1.0f / (1.0f + expf(-beta[ix]));
            const float *q = qkv + (size_t)gt * (size_t)C + (size_t)hk * (size_t)DK;
            const float *k = qkv + (size_t)gt * (size_t)C + (size_t)(NK + hk) * (size_t)DK;
            memcpy(Q_blk + (size_t)tt * (size_t)DK, q, (size_t)DK * sizeof(float));
            memcpy(K_blk + (size_t)tt * (size_t)DK, k, (size_t)DK * sizeof(float));
        }
        if (!chunk_ok) {
            /* Safe exact sequential fallback for this chunk if non-finite or g_v > 0 */
            for (int tt = 0; tt < tb; tt++) {
                const int gt = off + t0 + tt;
                const float *S_step = (tt == 0) ? S_rd : S_out;
                const size_t ix = (size_t)gt * (size_t)NV + (size_t)hv;
                const float alp = alpha[ix] + dt_b;
                const float sp  = (alp > 20.0f) ? alp : log1pf(expf(alp));
                const float decay  = expf(a_val * sp);
                const float beta_v = 1.0f / (1.0f + expf(-beta[ix]));
                const float *q = qkv + (size_t)gt * (size_t)C + (size_t)hk * (size_t)DK;
                const float *k = qkv + (size_t)gt * (size_t)C + (size_t)(NK + hk) * (size_t)DK;
                const float *v = qkv + (size_t)gt * (size_t)C + (size_t)(2 * NK * DK) + (size_t)hv * (size_t)DV;
                float *out_h   = out_all + (size_t)gt * (size_t)(NV * DV) + (size_t)hv * (size_t)DV;
                const float kq = kq_all ? kq_all[(size_t)gt * (size_t)NK + (size_t)hk] : v4_gdn_kq(k, q, DK);
                for (int r = 0; r < DV; r++) {
                    const float *sr = S_step + (size_t)r * (size_t)DK;
                    float       *sw = S_out  + (size_t)r * (size_t)DK;
                    float sk = 0.0f, sq = 0.0f;
                    for (int i = 0; i < DK; i++) { sk += sr[i] * k[i]; sq += sr[i] * q[i]; }
                    const float dr = (v[r] - decay * sk) * beta_v;
                    out_h[r] = (decay * sq + dr * kq) * scale;
                    for (int i = 0; i < DK; i++) sw[i] = sr[i] * decay + dr * k[i];
                }
                v4_rmsnorm(out_h, ssm_norm, DV, eps, out_h);
                if (z_all && gate_mode != 0) {
                    const float *z = z_all + (size_t)gt * (size_t)(NV * DV) + (size_t)hv * (size_t)DV;
                    v4_gdn_wy_apply_gate(out_h, z, DV, gate_mode);
                }
            }
            continue;
        }

        /* 2. Build lower-triangular L_mat (j < i) and M_mat (j <= i; upper triangle zeroed) */
        memset(M_mat, 0, sizeof(M_mat));
        for (int i0 = 0; i0 < tb; i0 += 4) {
            const float *ki0 = K_blk + (size_t)i0 * (size_t)DK;
            const float *ki1 = (i0 + 1 < tb) ? (ki0 + DK) : ki0;
            const float *ki2 = (i0 + 2 < tb) ? (ki0 + 2 * DK) : ki0;
            const float *ki3 = (i0 + 3 < tb) ? (ki0 + 3 * DK) : ki0;
            const float *qi0 = Q_blk + (size_t)i0 * (size_t)DK;
            const float *qi1 = (i0 + 1 < tb) ? (qi0 + DK) : qi0;
            const float *qi2 = (i0 + 2 < tb) ? (qi0 + 2 * DK) : qi0;
            const float *qi3 = (i0 + 3 < tb) ? (qi0 + 3 * DK) : qi0;
            const int i_lim = (i0 + 4 <= tb) ? 4 : (tb - i0);
            for (int j0 = 0; j0 <= i0; j0 += 4) {
                const float *kj0 = K_blk + (size_t)j0 * (size_t)DK;
                const float *kj1 = (j0 + 1 < tb) ? (kj0 + DK) : kj0;
                const float *kj2 = (j0 + 2 < tb) ? (kj0 + 2 * DK) : kj0;
                const float *kj3 = (j0 + 3 < tb) ? (kj0 + 3 * DK) : kj0;
                float kk_t[4][4] __attribute__((aligned(64)));
                float qk_t[4][4] __attribute__((aligned(64)));
                v4_gdn_wy_dot4x4_f32(ki0, ki1, ki2, ki3, kj0, kj1, kj2, kj3, DK,
                                     kk_t[0], kk_t[1], kk_t[2], kk_t[3]);
                v4_gdn_wy_dot4x4_f32(qi0, qi1, qi2, qi3, kj0, kj1, kj2, kj3, DK,
                                     qk_t[0], qk_t[1], qk_t[2], qk_t[3]);
                for (int di = 0; di < i_lim; di++) {
                    const int i = i0 + di;
                    const int j_max = (j0 + 4 <= i + 1) ? (j0 + 4) : (i + 1);
                    for (int j = j0; j < j_max; j++) {
                        const int dj = j - j0;
                        if (j < i) {
                            const double dg = G_cum[i] - G_cum[j];
                            const float g_ij = (dg < -88.0) ? 0.0f : expf((float)dg);
                            L_mat[i * TRIPI_V4_GDN_WY_B + j] = beta_t[i] * g_ij * kk_t[di][dj];
                            M_mat[i * TRIPI_V4_GDN_WY_B + j] = g_ij * qk_t[di][dj];
                        } else {
                            M_mat[i * TRIPI_V4_GDN_WY_B + i] = kq_all
                                ? kq_all[(size_t)(off + t0 + i) * (size_t)NK + (size_t)hk]
                                : qk_t[di][dj];
                        }
                    }
                }
            }
        }

        /* 3. Single L1D-tiled pass over S_rd: compute R = beta*(v - e^G * K S_rd^T) -> D_buf
         *    and P = e^G * Q S_rd^T -> P_buf in 16-row state tiles (8 KiB at DK=128). */
        for (int r0 = 0; r0 < DV; r0 += 16) {
            const int r1 = (r0 + 16 <= DV) ? (r0 + 16) : DV;
            for (int r = r0; r < r1; r += 4) {
                const float *s0 = S_rd + (size_t)r * (size_t)DK;
                const float *s1 = s0 + DK;
                const float *s2 = s1 + DK;
                const float *s3 = s2 + DK;
                for (int t = 0; t < tb; t += 4) {
                    const int tc = (t + 4 <= tb) ? 4 : (tb - t);
                    const float *k0 = K_blk + (size_t)t * (size_t)DK;
                    const float *k1 = (tc > 1) ? (k0 + DK) : k0;
                    const float *k2 = (tc > 2) ? (k0 + 2 * DK) : k0;
                    const float *k3 = (tc > 3) ? (k0 + 3 * DK) : k0;
                    const float *q0 = Q_blk + (size_t)t * (size_t)DK;
                    const float *q1 = (tc > 1) ? (q0 + DK) : q0;
                    const float *q2 = (tc > 2) ? (q0 + 2 * DK) : q0;
                    const float *q3 = (tc > 3) ? (q0 + 3 * DK) : q0;
                    float u_t[4][4] __attribute__((aligned(64)));
                    float p_t[4][4] __attribute__((aligned(64)));
                    v4_gdn_wy_dot4x4_f32(k0, k1, k2, k3, s0, s1, s2, s3, DK,
                                         u_t[0], u_t[1], u_t[2], u_t[3]);
                    v4_gdn_wy_dot4x4_f32(q0, q1, q2, q3, s0, s1, s2, s3, DK,
                                         p_t[0], p_t[1], p_t[2], p_t[3]);
                    for (int dt = 0; dt < tc; dt++) {
                        const int tt = t + dt;
                        const int gt = off + t0 + tt;
                        const float *vh = qkv + (size_t)gt * (size_t)C + (size_t)(2 * NK * DK)
                                        + (size_t)hv * (size_t)DV + r;
                        float *dd = D_buf + (size_t)tt * (size_t)DV + r;
                        float *pd = P_buf + (size_t)tt * (size_t)DV + r;
                        const float eg = exp_G[tt];
                        const float bv = beta_t[tt];
#if defined(__aarch64__)
                        const float32x4_t veg = vdupq_n_f32(eg);
                        const float32x4_t vbv = vdupq_n_f32(bv);
                        float32x4_t vv = vld1q_f32(vh);
                        float32x4_t vu = vld1q_f32(u_t[dt]);
                        float32x4_t vp = vld1q_f32(p_t[dt]);
                        vst1q_f32(dd, vmulq_f32(vfmsq_f32(vv, veg, vu), vbv));
                        vst1q_f32(pd, vmulq_f32(veg, vp));
#else
                        for (int m = 0; m < 4; m++) {
                            dd[m] = (vh[m] - eg * u_t[dt][m]) * bv;
                            pd[m] = eg * p_t[dt][m];
                        }
#endif
                    }
                }
            }
        }

        /* 4. Solve unit lower-triangular L * D = R in-place on D_buf[tb, DV] */
        for (int i = 1; i < tb; i++) {
            const float *Li = L_mat + i * TRIPI_V4_GDN_WY_B;
            float *di = D_buf + (size_t)i * (size_t)DV;
            int r = 0;
#if defined(__aarch64__)
            for (; r + 16 <= DV; r += 16) {
                float32x4_t acc0 = vld1q_f32(di + r);
                float32x4_t acc1 = vld1q_f32(di + r + 4);
                float32x4_t acc2 = vld1q_f32(di + r + 8);
                float32x4_t acc3 = vld1q_f32(di + r + 12);
                for (int j = 0; j < i; j++) {
                    const float32x4_t vl = vdupq_n_f32(Li[j]);
                    const float *dj = D_buf + (size_t)j * (size_t)DV + r;
                    acc0 = vfmsq_f32(acc0, vld1q_f32(dj),      vl);
                    acc1 = vfmsq_f32(acc1, vld1q_f32(dj + 4),  vl);
                    acc2 = vfmsq_f32(acc2, vld1q_f32(dj + 8),  vl);
                    acc3 = vfmsq_f32(acc3, vld1q_f32(dj + 12), vl);
                }
                vst1q_f32(di + r,      acc0);
                vst1q_f32(di + r + 4,  acc1);
                vst1q_f32(di + r + 8,  acc2);
                vst1q_f32(di + r + 12, acc3);
            }
            for (; r + 4 <= DV; r += 4) {
                float32x4_t acc0 = vld1q_f32(di + r);
                for (int j = 0; j < i; j++) {
                    const float32x4_t vl = vdupq_n_f32(Li[j]);
                    acc0 = vfmsq_f32(acc0, vld1q_f32(D_buf + (size_t)j * (size_t)DV + r), vl);
                }
                vst1q_f32(di + r, acc0);
            }
#else
            for (; r < DV; r++) {
                float acc = di[r];
                for (int j = 0; j < i; j++) {
                    acc -= Li[j] * D_buf[(size_t)j * (size_t)DV + (size_t)r];
                }
                di[r] = acc;
            }
#endif
        }

        /* 5. Outputs O_i = scale * (P_buf[i] + sum_{j<=i} M[i,j] D[j]) + RMSNorm + Gate */
        int i0 = 0;
#if defined(__aarch64__)
        const float32x4_t vscale = vdupq_n_f32(scale);
        for (; i0 + 4 <= tb; i0 += 4) {
            float m4[TRIPI_V4_GDN_WY_B][4] __attribute__((aligned(64)));
            const int j_end = i0 + 4;
            for (int j = 0; j < j_end; j++) {
                m4[j][0] = M_mat[(i0 + 0) * TRIPI_V4_GDN_WY_B + j];
                m4[j][1] = M_mat[(i0 + 1) * TRIPI_V4_GDN_WY_B + j];
                m4[j][2] = M_mat[(i0 + 2) * TRIPI_V4_GDN_WY_B + j];
                m4[j][3] = M_mat[(i0 + 3) * TRIPI_V4_GDN_WY_B + j];
            }
            const float *p0 = P_buf + (size_t)(i0 + 0) * (size_t)DV;
            const float *p1 = P_buf + (size_t)(i0 + 1) * (size_t)DV;
            const float *p2 = P_buf + (size_t)(i0 + 2) * (size_t)DV;
            const float *p3 = P_buf + (size_t)(i0 + 3) * (size_t)DV;
            float *out0 = out_all + (size_t)(off + t0 + i0 + 0) * (size_t)(NV * DV) + (size_t)hv * (size_t)DV;
            float *out1 = out_all + (size_t)(off + t0 + i0 + 1) * (size_t)(NV * DV) + (size_t)hv * (size_t)DV;
            float *out2 = out_all + (size_t)(off + t0 + i0 + 2) * (size_t)(NV * DV) + (size_t)hv * (size_t)DV;
            float *out3 = out_all + (size_t)(off + t0 + i0 + 3) * (size_t)(NV * DV) + (size_t)hv * (size_t)DV;
            int r = 0;
            for (; r + 16 <= DV; r += 16) {
                float32x4_t o00 = vld1q_f32(p0 + r),      o01 = vld1q_f32(p0 + r + 4);
                float32x4_t o02 = vld1q_f32(p0 + r + 8),  o03 = vld1q_f32(p0 + r + 12);
                float32x4_t o10 = vld1q_f32(p1 + r),      o11 = vld1q_f32(p1 + r + 4);
                float32x4_t o12 = vld1q_f32(p1 + r + 8),  o13 = vld1q_f32(p1 + r + 12);
                float32x4_t o20 = vld1q_f32(p2 + r),      o21 = vld1q_f32(p2 + r + 4);
                float32x4_t o22 = vld1q_f32(p2 + r + 8),  o23 = vld1q_f32(p2 + r + 12);
                float32x4_t o30 = vld1q_f32(p3 + r),      o31 = vld1q_f32(p3 + r + 4);
                float32x4_t o32 = vld1q_f32(p3 + r + 8),  o33 = vld1q_f32(p3 + r + 12);
                for (int j = 0; j < j_end; j++) {
                    const float32x4_t vm = vld1q_f32(m4[j]);
                    const float *dj = D_buf + (size_t)j * (size_t)DV + r;
                    const float32x4_t d0 = vld1q_f32(dj),      d1 = vld1q_f32(dj + 4);
                    const float32x4_t d2 = vld1q_f32(dj + 8),  d3 = vld1q_f32(dj + 12);
                    o00 = vfmaq_laneq_f32(o00, d0, vm, 0); o01 = vfmaq_laneq_f32(o01, d1, vm, 0);
                    o02 = vfmaq_laneq_f32(o02, d2, vm, 0); o03 = vfmaq_laneq_f32(o03, d3, vm, 0);
                    o10 = vfmaq_laneq_f32(o10, d0, vm, 1); o11 = vfmaq_laneq_f32(o11, d1, vm, 1);
                    o12 = vfmaq_laneq_f32(o12, d2, vm, 1); o13 = vfmaq_laneq_f32(o13, d3, vm, 1);
                    o20 = vfmaq_laneq_f32(o20, d0, vm, 2); o21 = vfmaq_laneq_f32(o21, d1, vm, 2);
                    o22 = vfmaq_laneq_f32(o22, d2, vm, 2); o23 = vfmaq_laneq_f32(o23, d3, vm, 2);
                    o30 = vfmaq_laneq_f32(o30, d0, vm, 3); o31 = vfmaq_laneq_f32(o31, d1, vm, 3);
                    o32 = vfmaq_laneq_f32(o32, d2, vm, 3); o33 = vfmaq_laneq_f32(o33, d3, vm, 3);
                }
                vst1q_f32(out0 + r, vmulq_f32(o00, vscale)); vst1q_f32(out0 + r + 4, vmulq_f32(o01, vscale));
                vst1q_f32(out0 + r + 8, vmulq_f32(o02, vscale)); vst1q_f32(out0 + r + 12, vmulq_f32(o03, vscale));
                vst1q_f32(out1 + r, vmulq_f32(o10, vscale)); vst1q_f32(out1 + r + 4, vmulq_f32(o11, vscale));
                vst1q_f32(out1 + r + 8, vmulq_f32(o12, vscale)); vst1q_f32(out1 + r + 12, vmulq_f32(o13, vscale));
                vst1q_f32(out2 + r, vmulq_f32(o20, vscale)); vst1q_f32(out2 + r + 4, vmulq_f32(o21, vscale));
                vst1q_f32(out2 + r + 8, vmulq_f32(o22, vscale)); vst1q_f32(out2 + r + 12, vmulq_f32(o23, vscale));
                vst1q_f32(out3 + r, vmulq_f32(o30, vscale)); vst1q_f32(out3 + r + 4, vmulq_f32(o31, vscale));
                vst1q_f32(out3 + r + 8, vmulq_f32(o32, vscale)); vst1q_f32(out3 + r + 12, vmulq_f32(o33, vscale));
            }
            for (; r + 4 <= DV; r += 4) {
                float32x4_t o00 = vld1q_f32(p0 + r), o10 = vld1q_f32(p1 + r);
                float32x4_t o20 = vld1q_f32(p2 + r), o30 = vld1q_f32(p3 + r);
                for (int j = 0; j < j_end; j++) {
                    const float32x4_t vm = vld1q_f32(m4[j]);
                    const float32x4_t d0 = vld1q_f32(D_buf + (size_t)j * (size_t)DV + r);
                    o00 = vfmaq_laneq_f32(o00, d0, vm, 0);
                    o10 = vfmaq_laneq_f32(o10, d0, vm, 1);
                    o20 = vfmaq_laneq_f32(o20, d0, vm, 2);
                    o30 = vfmaq_laneq_f32(o30, d0, vm, 3);
                }
                vst1q_f32(out0 + r, vmulq_f32(o00, vscale));
                vst1q_f32(out1 + r, vmulq_f32(o10, vscale));
                vst1q_f32(out2 + r, vmulq_f32(o20, vscale));
                vst1q_f32(out3 + r, vmulq_f32(o30, vscale));
            }
            float *outs[4] = { out0, out1, out2, out3 };
            for (int di = 0; di < 4; di++) {
                const int gt = off + t0 + i0 + di;
                v4_rmsnorm(outs[di], ssm_norm, DV, eps, outs[di]);
                if (z_all && gate_mode != 0) {
                    const float *z = z_all + (size_t)gt * (size_t)(NV * DV) + (size_t)hv * (size_t)DV;
                    v4_gdn_wy_apply_gate(outs[di], z, DV, gate_mode);
                }
            }
        }
#endif
        for (; i0 < tb; i0++) {
            const float *Mi = M_mat + i0 * TRIPI_V4_GDN_WY_B;
            const float *pi = P_buf + (size_t)i0 * (size_t)DV;
            const int gt = off + t0 + i0;
            float *out_h = out_all + (size_t)gt * (size_t)(NV * DV) + (size_t)hv * (size_t)DV;
            int r = 0;
#if defined(__aarch64__)
            for (; r + 16 <= DV; r += 16) {
                float32x4_t o0 = vld1q_f32(pi + r),     o1 = vld1q_f32(pi + r + 4);
                float32x4_t o2 = vld1q_f32(pi + r + 8), o3 = vld1q_f32(pi + r + 12);
                for (int j = 0; j <= i0; j++) {
                    const float32x4_t vm = vdupq_n_f32(Mi[j]);
                    const float *dj = D_buf + (size_t)j * (size_t)DV + r;
                    o0 = vfmaq_f32(o0, vld1q_f32(dj),      vm);
                    o1 = vfmaq_f32(o1, vld1q_f32(dj + 4),  vm);
                    o2 = vfmaq_f32(o2, vld1q_f32(dj + 8),  vm);
                    o3 = vfmaq_f32(o3, vld1q_f32(dj + 12), vm);
                }
                vst1q_f32(out_h + r,      vmulq_f32(o0, vscale));
                vst1q_f32(out_h + r + 4,  vmulq_f32(o1, vscale));
                vst1q_f32(out_h + r + 8,  vmulq_f32(o2, vscale));
                vst1q_f32(out_h + r + 12, vmulq_f32(o3, vscale));
            }
            for (; r + 4 <= DV; r += 4) {
                float32x4_t o0 = vld1q_f32(pi + r);
                for (int j = 0; j <= i0; j++) {
                    o0 = vfmaq_f32(o0, vld1q_f32(D_buf + (size_t)j * (size_t)DV + r), vdupq_n_f32(Mi[j]));
                }
                vst1q_f32(out_h + r, vmulq_f32(o0, vscale));
            }
#else
            for (; r < DV; r++) {
                float acc = pi[r];
                for (int j = 0; j <= i0; j++) {
                    acc += Mi[j] * D_buf[(size_t)j * (size_t)DV + (size_t)r];
                }
                out_h[r] = acc * scale;
            }
#endif
            v4_rmsnorm(out_h, ssm_norm, DV, eps, out_h);
            if (z_all && gate_mode != 0) {
                const float *z = z_all + (size_t)gt * (size_t)(NV * DV) + (size_t)hv * (size_t)DV;
                v4_gdn_wy_apply_gate(out_h, z, DV, gate_mode);
            }
        }

        /* 6. Single end-of-chunk state update: S_out = exp(G_{tb-1}) * S_rd + D_tilde^T * K_blk */
        const double g_end = G_cum[tb - 1];
        for (int j = 0; j < tb - 1; j++) {
            const double dg = g_end - G_cum[j];
            const float fac = (dg < -88.0) ? 0.0f : expf((float)dg);
            v4_scale_f32_vec(D_buf + (size_t)j * (size_t)DV, fac, DV);
        }
        const float gamma_blk = exp_G[tb - 1];
#if defined(__aarch64__)
        const float32x4_t vgam = vdupq_n_f32(gamma_blk);
        for (int r = 0; r < DV; r += 4) {
            const float *sr0 = S_rd  + (size_t)r * (size_t)DK;
            const float *sr1 = sr0 + DK, *sr2 = sr1 + DK, *sr3 = sr2 + DK;
            float       *sw0 = S_out + (size_t)r * (size_t)DK;
            float       *sw1 = sw0 + DK, *sw2 = sw1 + DK, *sw3 = sw2 + DK;
            int k = 0;
            for (; k + 16 <= DK; k += 16) {
                float32x4_t s00 = vmulq_f32(vld1q_f32(sr0 + k),      vgam);
                float32x4_t s01 = vmulq_f32(vld1q_f32(sr0 + k + 4),  vgam);
                float32x4_t s02 = vmulq_f32(vld1q_f32(sr0 + k + 8),  vgam);
                float32x4_t s03 = vmulq_f32(vld1q_f32(sr0 + k + 12), vgam);
                float32x4_t s10 = vmulq_f32(vld1q_f32(sr1 + k),      vgam);
                float32x4_t s11 = vmulq_f32(vld1q_f32(sr1 + k + 4),  vgam);
                float32x4_t s12 = vmulq_f32(vld1q_f32(sr1 + k + 8),  vgam);
                float32x4_t s13 = vmulq_f32(vld1q_f32(sr1 + k + 12), vgam);
                float32x4_t s20 = vmulq_f32(vld1q_f32(sr2 + k),      vgam);
                float32x4_t s21 = vmulq_f32(vld1q_f32(sr2 + k + 4),  vgam);
                float32x4_t s22 = vmulq_f32(vld1q_f32(sr2 + k + 8),  vgam);
                float32x4_t s23 = vmulq_f32(vld1q_f32(sr2 + k + 12), vgam);
                float32x4_t s30 = vmulq_f32(vld1q_f32(sr3 + k),      vgam);
                float32x4_t s31 = vmulq_f32(vld1q_f32(sr3 + k + 4),  vgam);
                float32x4_t s32 = vmulq_f32(vld1q_f32(sr3 + k + 8),  vgam);
                float32x4_t s33 = vmulq_f32(vld1q_f32(sr3 + k + 12), vgam);
                for (int j = 0; j < tb; j++) {
                    const float32x4_t vd = vld1q_f32(D_buf + (size_t)j * (size_t)DV + r);
                    const float *kj = K_blk + (size_t)j * (size_t)DK + k;
                    const float32x4_t vk0 = vld1q_f32(kj),      vk1 = vld1q_f32(kj + 4);
                    const float32x4_t vk2 = vld1q_f32(kj + 8),  vk3 = vld1q_f32(kj + 12);
                    s00 = vfmaq_laneq_f32(s00, vk0, vd, 0); s01 = vfmaq_laneq_f32(s01, vk1, vd, 0);
                    s02 = vfmaq_laneq_f32(s02, vk2, vd, 0); s03 = vfmaq_laneq_f32(s03, vk3, vd, 0);
                    s10 = vfmaq_laneq_f32(s10, vk0, vd, 1); s11 = vfmaq_laneq_f32(s11, vk1, vd, 1);
                    s12 = vfmaq_laneq_f32(s12, vk2, vd, 1); s13 = vfmaq_laneq_f32(s13, vk3, vd, 1);
                    s20 = vfmaq_laneq_f32(s20, vk0, vd, 2); s21 = vfmaq_laneq_f32(s21, vk1, vd, 2);
                    s22 = vfmaq_laneq_f32(s22, vk2, vd, 2); s23 = vfmaq_laneq_f32(s23, vk3, vd, 2);
                    s30 = vfmaq_laneq_f32(s30, vk0, vd, 3); s31 = vfmaq_laneq_f32(s31, vk1, vd, 3);
                    s32 = vfmaq_laneq_f32(s32, vk2, vd, 3); s33 = vfmaq_laneq_f32(s33, vk3, vd, 3);
                }
                vst1q_f32(sw0 + k, s00); vst1q_f32(sw0 + k + 4, s01); vst1q_f32(sw0 + k + 8, s02); vst1q_f32(sw0 + k + 12, s03);
                vst1q_f32(sw1 + k, s10); vst1q_f32(sw1 + k + 4, s11); vst1q_f32(sw1 + k + 8, s12); vst1q_f32(sw1 + k + 12, s13);
                vst1q_f32(sw2 + k, s20); vst1q_f32(sw2 + k + 4, s21); vst1q_f32(sw2 + k + 8, s22); vst1q_f32(sw2 + k + 12, s23);
                vst1q_f32(sw3 + k, s30); vst1q_f32(sw3 + k + 4, s31); vst1q_f32(sw3 + k + 8, s32); vst1q_f32(sw3 + k + 12, s33);
            }
            for (; k + 4 <= DK; k += 4) {
                float32x4_t s00 = vmulq_f32(vld1q_f32(sr0 + k), vgam);
                float32x4_t s10 = vmulq_f32(vld1q_f32(sr1 + k), vgam);
                float32x4_t s20 = vmulq_f32(vld1q_f32(sr2 + k), vgam);
                float32x4_t s30 = vmulq_f32(vld1q_f32(sr3 + k), vgam);
                for (int j = 0; j < tb; j++) {
                    const float32x4_t vd = vld1q_f32(D_buf + (size_t)j * (size_t)DV + r);
                    const float32x4_t vk = vld1q_f32(K_blk + (size_t)j * (size_t)DK + k);
                    s00 = vfmaq_laneq_f32(s00, vk, vd, 0);
                    s10 = vfmaq_laneq_f32(s10, vk, vd, 1);
                    s20 = vfmaq_laneq_f32(s20, vk, vd, 2);
                    s30 = vfmaq_laneq_f32(s30, vk, vd, 3);
                }
                vst1q_f32(sw0 + k, s00);
                vst1q_f32(sw1 + k, s10);
                vst1q_f32(sw2 + k, s20);
                vst1q_f32(sw3 + k, s30);
            }
        }
#else
        for (int r = 0; r < DV; r++) {
            const float *sr = S_rd  + (size_t)r * (size_t)DK;
            float       *sw = S_out + (size_t)r * (size_t)DK;
            for (int k = 0; k < DK; k++) {
                float acc = sr[k] * gamma_blk;
                for (int j = 0; j < tb; j++) {
                    acc += D_buf[(size_t)j * (size_t)DV + (size_t)r] * K_blk[(size_t)j * (size_t)DK + (size_t)k];
                }
                sw[k] = acc;
            }
        }
#endif
    }
    return 1;
}

static void v4_gdn_recurrence_task(int tid, int nt, void *p) {
    V4GdnRecCtx *c = (V4GdnRecCtx *)p;
    const TriPiV4MoeLayer *L = c->L;
    const int n = c->n, NK = c->NK, NV = c->NV, DK = c->DK, DV = c->DV, C = c->C;
    const float scale = 1.0f / sqrtf((float)DK);
    const int rtile = (c->row_tile >= 2 && (c->row_tile & 1) == 0 && n > 1 && (DV & 1) == 0)
                      ? c->row_tile : 0;
    const int try_wy = (c->use_wy && n >= 16 && DK >= 4 && DV >= 4 && (DK & 3) == 0 && (DV & 3) == 0);
    float *wy_scratch = try_wy
        ? (float *)v4_aligned_alloc(v4_gdn_wy_scratch_floats(DK, DV) * sizeof(float))
        : NULL;
    float o_tmp_stk[256] __attribute__((aligned(64)));
    float *o_tmp = (DV <= 256) ? o_tmp_stk : (float *)v4_aligned_alloc((size_t)DV * sizeof(float));
    if (!o_tmp) { free(wy_scratch); return; }
    (void)tid; (void)nt;

    while (1) {
        int hv = atomic_fetch_add_explicit(&c->next_hv, 1, memory_order_relaxed);
        if (hv >= NV) break;
        const int hk = hv % NK; /* GGUF tiled V-head convention */
        const float *S_in0 = c->S_in  + (size_t)hv * (size_t)DV * (size_t)DK;
        float       *S_out = c->S_out + (size_t)hv * (size_t)DV * (size_t)DK;
        const float a_val = L->ssm_a[hv];
        const float dt_b  = L->ssm_dt_bias[hv];

        if (wy_scratch && v4_gdn_wy_run_head(
                hv, hk, 0, n, NK, NV, DK, DV, C,
                a_val, dt_b, L->ssm_norm, c->eps, c->z_all ? 1 : 0,
                S_in0, S_out, c->qkv, c->z_all, c->alpha, c->beta, c->kq_all, c->out_all,
                wy_scratch)) {
            continue;
        }

        if (rtile > 0) {
            float decay_t[TRIPI_V4_MOE_SPEC_MAX_M];
            float beta_t[TRIPI_V4_MOE_SPEC_MAX_M];
            float kq_t[TRIPI_V4_MOE_SPEC_MAX_M];
            for (int t0 = 0; t0 < n; t0 += TRIPI_V4_MOE_SPEC_MAX_M) {
                const int tb = (t0 + TRIPI_V4_MOE_SPEC_MAX_M <= n) ? TRIPI_V4_MOE_SPEC_MAX_M : (n - t0);
                for (int tt = 0; tt < tb; tt++) {
                    const int gt = t0 + tt;
                    const size_t ix = (size_t)gt * (size_t)NV + (size_t)hv;
                    const float alp = c->alpha[ix] + dt_b;
                    const float sp  = (alp > 20.0f) ? alp : log1pf(expf(alp));
                    decay_t[tt] = expf(a_val * sp);
                    beta_t[tt]  = 1.0f / (1.0f + expf(-c->beta[ix]));
                    if (c->kq_all) {
                        kq_t[tt] = c->kq_all[(size_t)gt * (size_t)NK + (size_t)hk];
                    } else {
                        const float *q = c->qkv + (size_t)gt * (size_t)C + (size_t)hk * (size_t)DK;
                        const float *k = c->qkv + (size_t)gt * (size_t)C + (size_t)(NK + hk) * (size_t)DK;
                        kq_t[tt] = v4_gdn_kq(k, q, DK);
                    }
                }
                for (int j0 = 0; j0 < DV; j0 += rtile) {
                    const int j1 = (j0 + rtile < DV) ? (j0 + rtile) : DV;
                    for (int tt = 0; tt < tb; tt++) {
                        const int gt = t0 + tt;
                        const float *S_rd  = (t0 == 0 && tt == 0) ? S_in0 : S_out;
                        const float decay  = decay_t[tt];
                        const float beta_v = beta_t[tt];
                        const float kq     = kq_t[tt];
                        const float *q = c->qkv + (size_t)gt * (size_t)C + (size_t)hk * (size_t)DK;
                        const float *k = c->qkv + (size_t)gt * (size_t)C + (size_t)(NK + hk) * (size_t)DK;
                        const float *v = c->qkv + (size_t)gt * (size_t)C + (size_t)(2 * NK * DK) + (size_t)hv * (size_t)DV;
                        float *out_h   = c->out_all + (size_t)gt * (size_t)(NV * DV) + (size_t)hv * (size_t)DV;
#if defined(__aarch64__)
                        const float32x4_t vdec = vdupq_n_f32(decay);
                        int j = j0;
                        for (; j + 4 <= j1; j += 4) {
                            const float *sr0 = S_rd  + (size_t)j * (size_t)DK;
                            const float *sr1 = sr0   + DK;
                            const float *sr2 = sr1   + DK;
                            const float *sr3 = sr2   + DK;
                            float       *sw0 = S_out + (size_t)j * (size_t)DK;
                            float       *sw1 = sw0   + DK;
                            float       *sw2 = sw1   + DK;
                            float       *sw3 = sw2   + DK;
                            float32x4_t sk0 = vdupq_n_f32(0.0f), sq0 = vdupq_n_f32(0.0f);
                            float32x4_t sk1 = vdupq_n_f32(0.0f), sq1 = vdupq_n_f32(0.0f);
                            float32x4_t sk2 = vdupq_n_f32(0.0f), sq2 = vdupq_n_f32(0.0f);
                            float32x4_t sk3 = vdupq_n_f32(0.0f), sq3 = vdupq_n_f32(0.0f);
                            int i = 0;
                            for (; i + 4 <= DK; i += 4) {
                                float32x4_t vk = vld1q_f32(k + i);
                                float32x4_t vq = vld1q_f32(q + i);
                                float32x4_t s0 = vld1q_f32(sr0 + i);
                                float32x4_t s1 = vld1q_f32(sr1 + i);
                                float32x4_t s2 = vld1q_f32(sr2 + i);
                                float32x4_t s3 = vld1q_f32(sr3 + i);
                                sk0 = vfmaq_f32(sk0, s0, vk); sq0 = vfmaq_f32(sq0, s0, vq);
                                sk1 = vfmaq_f32(sk1, s1, vk); sq1 = vfmaq_f32(sq1, s1, vq);
                                sk2 = vfmaq_f32(sk2, s2, vk); sq2 = vfmaq_f32(sq2, s2, vq);
                                sk3 = vfmaq_f32(sk3, s3, vk); sq3 = vfmaq_f32(sq3, s3, vq);
                            }
                            float fsk0 = vaddvq_f32(sk0), fsq0 = vaddvq_f32(sq0);
                            float fsk1 = vaddvq_f32(sk1), fsq1 = vaddvq_f32(sq1);
                            float fsk2 = vaddvq_f32(sk2), fsq2 = vaddvq_f32(sq2);
                            float fsk3 = vaddvq_f32(sk3), fsq3 = vaddvq_f32(sq3);
                            for (; i < DK; i++) {
                                fsk0 += sr0[i] * k[i]; fsq0 += sr0[i] * q[i];
                                fsk1 += sr1[i] * k[i]; fsq1 += sr1[i] * q[i];
                                fsk2 += sr2[i] * k[i]; fsq2 += sr2[i] * q[i];
                                fsk3 += sr3[i] * k[i]; fsq3 += sr3[i] * q[i];
                            }
                            const float d0 = (v[j]     - decay * fsk0) * beta_v;
                            const float d1 = (v[j + 1] - decay * fsk1) * beta_v;
                            const float d2 = (v[j + 2] - decay * fsk2) * beta_v;
                            const float d3 = (v[j + 3] - decay * fsk3) * beta_v;
                            out_h[j]     = (decay * fsq0 + d0 * kq) * scale;
                            out_h[j + 1] = (decay * fsq1 + d1 * kq) * scale;
                            out_h[j + 2] = (decay * fsq2 + d2 * kq) * scale;
                            out_h[j + 3] = (decay * fsq3 + d3 * kq) * scale;
                            const float32x4_t vd0 = vdupq_n_f32(d0);
                            const float32x4_t vd1 = vdupq_n_f32(d1);
                            const float32x4_t vd2 = vdupq_n_f32(d2);
                            const float32x4_t vd3 = vdupq_n_f32(d3);
                            i = 0;
                            for (; i + 4 <= DK; i += 4) {
                                float32x4_t vk = vld1q_f32(k + i);
                                vst1q_f32(sw0 + i, vfmaq_f32(vmulq_f32(vld1q_f32(sr0 + i), vdec), vd0, vk));
                                vst1q_f32(sw1 + i, vfmaq_f32(vmulq_f32(vld1q_f32(sr1 + i), vdec), vd1, vk));
                                vst1q_f32(sw2 + i, vfmaq_f32(vmulq_f32(vld1q_f32(sr2 + i), vdec), vd2, vk));
                                vst1q_f32(sw3 + i, vfmaq_f32(vmulq_f32(vld1q_f32(sr3 + i), vdec), vd3, vk));
                            }
                            for (; i < DK; i++) {
                                sw0[i] = sr0[i] * decay + d0 * k[i];
                                sw1[i] = sr1[i] * decay + d1 * k[i];
                                sw2[i] = sr2[i] * decay + d2 * k[i];
                                sw3[i] = sr3[i] * decay + d3 * k[i];
                            }
                        }
                        for (; j + 2 <= j1; j += 2) {
                            const float *sr0 = S_rd  + (size_t)j * (size_t)DK;
                            const float *sr1 = sr0   + DK;
                            float       *sw0 = S_out + (size_t)j * (size_t)DK;
                            float       *sw1 = sw0   + DK;
                            float32x4_t sk0 = vdupq_n_f32(0.0f), sq0 = vdupq_n_f32(0.0f);
                            float32x4_t sk1 = vdupq_n_f32(0.0f), sq1 = vdupq_n_f32(0.0f);
                            int i = 0;
                            for (; i + 4 <= DK; i += 4) {
                                float32x4_t vk = vld1q_f32(k + i);
                                float32x4_t vq = vld1q_f32(q + i);
                                float32x4_t s0 = vld1q_f32(sr0 + i);
                                float32x4_t s1 = vld1q_f32(sr1 + i);
                                sk0 = vfmaq_f32(sk0, s0, vk);
                                sq0 = vfmaq_f32(sq0, s0, vq);
                                sk1 = vfmaq_f32(sk1, s1, vk);
                                sq1 = vfmaq_f32(sq1, s1, vq);
                            }
                            float fsk0 = vaddvq_f32(sk0), fsq0 = vaddvq_f32(sq0);
                            float fsk1 = vaddvq_f32(sk1), fsq1 = vaddvq_f32(sq1);
                            for (; i < DK; i++) {
                                fsk0 += sr0[i] * k[i]; fsq0 += sr0[i] * q[i];
                                fsk1 += sr1[i] * k[i]; fsq1 += sr1[i] * q[i];
                            }
                            const float d0 = (v[j]     - decay * fsk0) * beta_v;
                            const float d1 = (v[j + 1] - decay * fsk1) * beta_v;
                            out_h[j]     = (decay * fsq0 + d0 * kq) * scale;
                            out_h[j + 1] = (decay * fsq1 + d1 * kq) * scale;
                            const float32x4_t vd0 = vdupq_n_f32(d0);
                            const float32x4_t vd1 = vdupq_n_f32(d1);
                            i = 0;
                            for (; i + 4 <= DK; i += 4) {
                                float32x4_t vk = vld1q_f32(k + i);
                                vst1q_f32(sw0 + i, vfmaq_f32(vmulq_f32(vld1q_f32(sr0 + i), vdec), vd0, vk));
                                vst1q_f32(sw1 + i, vfmaq_f32(vmulq_f32(vld1q_f32(sr1 + i), vdec), vd1, vk));
                            }
                            for (; i < DK; i++) {
                                sw0[i] = sr0[i] * decay + d0 * k[i];
                                sw1[i] = sr1[i] * decay + d1 * k[i];
                            }
                        }
                        for (; j < j1; j++) {
                            const float *sr = S_rd  + (size_t)j * (size_t)DK;
                            float       *sw = S_out + (size_t)j * (size_t)DK;
                            float32x4_t sk0 = vdupq_n_f32(0.0f), sq0 = vdupq_n_f32(0.0f);
                            int i = 0;
                            for (; i + 4 <= DK; i += 4) {
                                float32x4_t s0 = vld1q_f32(sr + i);
                                sk0 = vfmaq_f32(sk0, s0, vld1q_f32(k + i));
                                sq0 = vfmaq_f32(sq0, s0, vld1q_f32(q + i));
                            }
                            float fsk = vaddvq_f32(sk0), fsq = vaddvq_f32(sq0);
                            for (; i < DK; i++) { fsk += sr[i] * k[i]; fsq += sr[i] * q[i]; }
                            const float dj = (v[j] - decay * fsk) * beta_v;
                            out_h[j] = (decay * fsq + dj * kq) * scale;
                            const float32x4_t vdj = vdupq_n_f32(dj);
                            i = 0;
                            for (; i + 4 <= DK; i += 4) {
                                vst1q_f32(sw + i, vfmaq_f32(vmulq_f32(vld1q_f32(sr + i), vdec), vdj, vld1q_f32(k + i)));
                            }
                            for (; i < DK; i++) sw[i] = sr[i] * decay + dj * k[i];
                        }
#else
                        for (int j = j0; j < j1; j++) {
                            const float *sr = S_rd  + (size_t)j * (size_t)DK;
                            float       *sw = S_out + (size_t)j * (size_t)DK;
                            float sk = 0.0f, sq = 0.0f;
                            for (int i = 0; i < DK; i++) {
                                sk += sr[i] * k[i];
                                sq += sr[i] * q[i];
                            }
                            const float dj = (v[j] - decay * sk) * beta_v;
                            out_h[j] = (decay * sq + dj * kq) * scale;
                            for (int i = 0; i < DK; i++) sw[i] = sr[i] * decay + dj * k[i];
                        }
#endif
                    }
                }
                for (int tt = 0; tt < tb; tt++) {
                    const int gt = t0 + tt;
                    float *out_h = c->out_all + (size_t)gt * (size_t)(NV * DV) + (size_t)hv * (size_t)DV;
                    v4_rmsnorm(out_h, L->ssm_norm, DV, c->eps, out_h);
                    if (c->z_all) {
                        const float *z = c->z_all + (size_t)gt * (size_t)(NV * DV) + (size_t)hv * (size_t)DV;
                        v4_gdn_gate_range(out_h, z, DV);
                    }
                }
            }
            continue;
        }

        for (int t = 0; t < n; t++) {
            const float *S_rd = (t == 0) ? S_in0 : S_out;
            const float alp = c->alpha[(size_t)t * (size_t)NV + (size_t)hv] + dt_b;
            const float sp  = (alp > 20.0f) ? alp : log1pf(expf(alp));
            const float decay  = expf(a_val * sp);
            const float beta_v = 1.0f / (1.0f + expf(-c->beta[(size_t)t * (size_t)NV + (size_t)hv]));

            const float *q = c->qkv + (size_t)t * (size_t)C + (size_t)hk * (size_t)DK;
            const float *k = c->qkv + (size_t)t * (size_t)C + (size_t)(NK + hk) * (size_t)DK;
            const float *v = c->qkv + (size_t)t * (size_t)C + (size_t)(2 * NK * DK) + (size_t)hv * (size_t)DV;
            float *out_h   = c->out_all + (size_t)t * (size_t)(NV * DV) + (size_t)hv * (size_t)DV;
            const float kq = c->kq_all ? c->kq_all[(size_t)t * (size_t)NK + (size_t)hk] : v4_gdn_kq(k, q, DK);

            int j = 0;
#if defined(__aarch64__)
            const float32x4_t vdec = vdupq_n_f32(decay);
            for (; j + 2 <= DV; j += 2) {
                const float *sr0 = S_rd  + (size_t)j * (size_t)DK;
                const float *sr1 = sr0   + DK;
                float       *sw0 = S_out + (size_t)j * (size_t)DK;
                float       *sw1 = sw0   + DK;
                float32x4_t sk0 = vdupq_n_f32(0.0f), sq0 = vdupq_n_f32(0.0f);
                float32x4_t sk1 = vdupq_n_f32(0.0f), sq1 = vdupq_n_f32(0.0f);
                int i = 0;
                for (; i + 4 <= DK; i += 4) {
                    float32x4_t vk = vld1q_f32(k + i);
                    float32x4_t vq = vld1q_f32(q + i);
                    float32x4_t s0 = vld1q_f32(sr0 + i);
                    float32x4_t s1 = vld1q_f32(sr1 + i);
                    sk0 = vfmaq_f32(sk0, s0, vk);
                    sq0 = vfmaq_f32(sq0, s0, vq);
                    sk1 = vfmaq_f32(sk1, s1, vk);
                    sq1 = vfmaq_f32(sq1, s1, vq);
                }
                float fsk0 = vaddvq_f32(sk0), fsq0 = vaddvq_f32(sq0);
                float fsk1 = vaddvq_f32(sk1), fsq1 = vaddvq_f32(sq1);
                for (; i < DK; i++) {
                    fsk0 += sr0[i] * k[i]; fsq0 += sr0[i] * q[i];
                    fsk1 += sr1[i] * k[i]; fsq1 += sr1[i] * q[i];
                }
                const float d0 = (v[j]     - decay * fsk0) * beta_v;
                const float d1 = (v[j + 1] - decay * fsk1) * beta_v;
                o_tmp[j]     = (decay * fsq0 + d0 * kq) * scale;
                o_tmp[j + 1] = (decay * fsq1 + d1 * kq) * scale;
                const float32x4_t vd0 = vdupq_n_f32(d0);
                const float32x4_t vd1 = vdupq_n_f32(d1);
                i = 0;
                for (; i + 4 <= DK; i += 4) {
                    float32x4_t vk = vld1q_f32(k + i);
                    vst1q_f32(sw0 + i, vfmaq_f32(vmulq_f32(vld1q_f32(sr0 + i), vdec), vd0, vk));
                    vst1q_f32(sw1 + i, vfmaq_f32(vmulq_f32(vld1q_f32(sr1 + i), vdec), vd1, vk));
                }
                for (; i < DK; i++) {
                    sw0[i] = sr0[i] * decay + d0 * k[i];
                    sw1[i] = sr1[i] * decay + d1 * k[i];
                }
            }
#endif
            for (; j < DV; j++) {
                const float *sr = S_rd  + (size_t)j * (size_t)DK;
                float       *sw = S_out + (size_t)j * (size_t)DK;
                float sk = 0.0f, sq = 0.0f;
                for (int i = 0; i < DK; i++) {
                    sk += sr[i] * k[i];
                    sq += sr[i] * q[i];
                }
                const float dj = (v[j] - decay * sk) * beta_v;
                o_tmp[j] = (decay * sq + dj * kq) * scale;
                for (int i = 0; i < DK; i++) sw[i] = sr[i] * decay + dj * k[i];
            }

            v4_rmsnorm(o_tmp, L->ssm_norm, DV, c->eps, out_h);
            if (c->z_all) {
                const float *z = c->z_all + (size_t)t * (size_t)(NV * DV) + (size_t)hv * (size_t)DV;
                v4_gdn_gate_range(out_h, z, DV);
            }
        }
    }

    if (o_tmp != o_tmp_stk) free(o_tmp);
    free(wy_scratch);
}

typedef struct {
    const TriPiV4MoeLayer *L;
    int                    layer, n, NK, NV, DK, DV, C;
    float                  eps;
    const float           *S_in;
    const float           *qkv;
    const float           *z_all;
    const float           *alpha;
    const float           *beta;
    const float           *kq_all;
    float                 *out_all;
    int                    n_slots;
    int                    ord[TRIPI_V4_MOE_SPEC_MAX_M];
    int                    src_slot[TRIPI_V4_MOE_SPEC_MAX_M];
    int                    dst_slot[TRIPI_V4_MOE_SPEC_MAX_M];
    _Atomic int            next_hv;
} V4GdnTreeRecCtx;

static void v4_gdn_build_tree_plan(const int32_t *parents, int n, V4GdnTreeRecCtx *rc) {
    int sub_sz[TRIPI_V4_MOE_SPEC_MAX_M];
    int child_cnt[TRIPI_V4_MOE_SPEC_MAX_M];
    int child_off[TRIPI_V4_MOE_SPEC_MAX_M];
    int child_cur[TRIPI_V4_MOE_SPEC_MAX_M];
    int children[TRIPI_V4_MOE_SPEC_MAX_M];
    int roots[TRIPI_V4_MOE_SPEC_MAX_M], n_roots = 0;

    for (int i = 0; i < n; i++) { sub_sz[i] = 1; child_cnt[i] = 0; }
    for (int i = n - 1; i >= 0; i--) {
        int p = parents[i];
        if (p >= 0) {
            sub_sz[p] += sub_sz[i];
            child_cnt[p]++;
        } else {
            roots[n_roots++] = i;
        }
    }
    int tot_c = 0;
    for (int i = 0; i < n; i++) {
        child_off[i] = tot_c;
        child_cur[i] = tot_c;
        tot_c += child_cnt[i];
    }
    for (int i = 0; i < n; i++) {
        int p = parents[i];
        if (p >= 0) children[child_cur[p]++] = i;
    }
    for (int i = 0; i < n; i++) {
        int off = child_off[i], cnt = child_cnt[i];
        for (int a = 1; a < cnt; a++) {
            int key = children[off + a];
            int b = a - 1;
            while (b >= 0 && sub_sz[children[off + b]] < sub_sz[key]) {
                children[off + b + 1] = children[off + b];
                b--;
            }
            children[off + b + 1] = key;
        }
    }
    int stk[TRIPI_V4_MOE_SPEC_MAX_M], sp = 0, ord_len = 0;
    for (int r = 0; r < n_roots; r++) {
        stk[sp++] = roots[r];
        while (sp > 0) {
            int u = stk[--sp];
            rc->ord[ord_len++] = u;
            int off = child_off[u], cnt = child_cnt[u];
            for (int a = 0; a < cnt; a++) stk[sp++] = children[off + a];
        }
    }
    int slot_of[TRIPI_V4_MOE_SPEC_MAX_M], rem_ch[TRIPI_V4_MOE_SPEC_MAX_M], free_stk[TRIPI_V4_MOE_SPEC_MAX_M];
    int n_free = 0, max_slots = 0;
    for (int i = 0; i < n; i++) { slot_of[i] = -1; rem_ch[i] = child_cnt[i]; }
    for (int step = 0; step < ord_len; step++) {
        int u = rc->ord[step];
        int p = parents[u];
        int ss = (p < 0) ? -1 : slot_of[p];
        int p_done = 0;
        if (p >= 0) {
            rem_ch[p]--;
            if (rem_ch[p] == 0) p_done = 1;
        }
        int ds = -1;
        if (child_cnt[u] > 0) {
            if (p_done && ss >= 0) {
                ds = ss;
            } else {
                ds = (n_free > 0) ? free_stk[--n_free] : max_slots++;
            }
            slot_of[u] = ds;
        } else if (p_done && ss >= 0) {
            free_stk[n_free++] = ss;
        }
        rc->src_slot[step] = ss;
        rc->dst_slot[step] = ds;
    }
    rc->n_slots = max_slots;
}

static void v4_gdn_tree_recurrence_task(int tid, int nt, void *p) {
    V4GdnTreeRecCtx *c = (V4GdnTreeRecCtx *)p;
    const TriPiV4MoeLayer *L = c->L;
    const int n = c->n, NK = c->NK, NV = c->NV, DK = c->DK, DV = c->DV, C = c->C;
    const float scale = 1.0f / sqrtf((float)DK);
    const int n_slots = c->n_slots;
    int rtile = 16;
    if (n_slots <= 1)      rtile = 32;
    else if (n_slots <= 4) rtile = 16;
    else if (n_slots <= 8) rtile = 8;
    else                   rtile = 4;
    if (rtile > DV) rtile = DV;
    if ((rtile & 1) != 0 && rtile > 1) rtile &= ~1;
    const size_t tile_elems = (size_t)rtile * (size_t)DK;
    const size_t need_elems = (size_t)(n_slots > 0 ? n_slots : 1) * tile_elems;
    float stack_buf[2048] __attribute__((aligned(64)));
    float *slot_buf = (need_elems <= 2048u) ? stack_buf : (float *)v4_aligned_alloc(need_elems * sizeof(float));
    if (!slot_buf) return;
    (void)tid; (void)nt;

    while (1) {
        int hv = atomic_fetch_add_explicit(&c->next_hv, 1, memory_order_relaxed);
        if (hv >= NV) break;
        const int hk = hv % NK;
        const float *S_in0 = c->S_in + (size_t)hv * (size_t)DV * (size_t)DK;
        const float a_val = L->ssm_a[hv];
        const float dt_b  = L->ssm_dt_bias[hv];

        float decay_u[TRIPI_V4_MOE_SPEC_MAX_M];
        float beta_u[TRIPI_V4_MOE_SPEC_MAX_M];
        float kq_u[TRIPI_V4_MOE_SPEC_MAX_M];
        for (int t = 0; t < n; t++) {
            const size_t ix = (size_t)t * (size_t)NV + (size_t)hv;
            const float alp = c->alpha[ix] + dt_b;
            const float sp  = (alp > 20.0f) ? alp : log1pf(expf(alp));
            decay_u[t] = expf(a_val * sp);
            beta_u[t]  = 1.0f / (1.0f + expf(-c->beta[ix]));
            if (c->kq_all) {
                kq_u[t] = c->kq_all[(size_t)t * (size_t)NK + (size_t)hk];
            } else {
                const float *q = c->qkv + (size_t)t * (size_t)C + (size_t)hk * (size_t)DK;
                const float *k = c->qkv + (size_t)t * (size_t)C + (size_t)(NK + hk) * (size_t)DK;
                kq_u[t] = v4_gdn_kq(k, q, DK);
            }
        }

        for (int j0 = 0; j0 < DV; j0 += rtile) {
            const int j1 = (j0 + rtile < DV) ? (j0 + rtile) : DV;
            for (int step = 0; step < n; step++) {
                const int u = c->ord[step];
                const int ss = c->src_slot[step];
                const int ds = c->dst_slot[step];
                const float *src_base = (ss < 0) ? (S_in0 + (size_t)j0 * (size_t)DK) : (slot_buf + (size_t)ss * tile_elems);
                float *dst_base = (ds < 0) ? NULL : (slot_buf + (size_t)ds * tile_elems);
                const float decay  = decay_u[u];
                const float beta_v = beta_u[u];
                const float kq     = kq_u[u];
                const float *q = c->qkv + (size_t)u * (size_t)C + (size_t)hk * (size_t)DK;
                const float *k = c->qkv + (size_t)u * (size_t)C + (size_t)(NK + hk) * (size_t)DK;
                const float *v = c->qkv + (size_t)u * (size_t)C + (size_t)(2 * NK * DK) + (size_t)hv * (size_t)DV;
                float *out_h   = c->out_all + (size_t)u * (size_t)(NV * DV) + (size_t)hv * (size_t)DV;
                int j = j0;
#if defined(__aarch64__)
                const float32x4_t vdec = vdupq_n_f32(decay);
                for (; j + 2 <= j1; j += 2) {
                    const size_t off = (size_t)(j - j0) * (size_t)DK;
                    const float *sr0 = src_base + off;
                    const float *sr1 = sr0 + DK;
                    float32x4_t sk0 = vdupq_n_f32(0.0f), sq0 = vdupq_n_f32(0.0f);
                    float32x4_t sk1 = vdupq_n_f32(0.0f), sq1 = vdupq_n_f32(0.0f);
                    int i = 0;
                    for (; i + 4 <= DK; i += 4) {
                        float32x4_t vk = vld1q_f32(k + i);
                        float32x4_t vq = vld1q_f32(q + i);
                        float32x4_t s0 = vld1q_f32(sr0 + i);
                        float32x4_t s1 = vld1q_f32(sr1 + i);
                        sk0 = vfmaq_f32(sk0, s0, vk);
                        sq0 = vfmaq_f32(sq0, s0, vq);
                        sk1 = vfmaq_f32(sk1, s1, vk);
                        sq1 = vfmaq_f32(sq1, s1, vq);
                    }
                    float fsk0 = vaddvq_f32(sk0), fsq0 = vaddvq_f32(sq0);
                    float fsk1 = vaddvq_f32(sk1), fsq1 = vaddvq_f32(sq1);
                    for (; i < DK; i++) {
                        fsk0 += sr0[i] * k[i]; fsq0 += sr0[i] * q[i];
                        fsk1 += sr1[i] * k[i]; fsq1 += sr1[i] * q[i];
                    }
                    const float d0 = (v[j]     - decay * fsk0) * beta_v;
                    const float d1 = (v[j + 1] - decay * fsk1) * beta_v;
                    out_h[j]     = (decay * fsq0 + d0 * kq) * scale;
                    out_h[j + 1] = (decay * fsq1 + d1 * kq) * scale;
                    if (dst_base) {
                        float *sw0 = dst_base + off;
                        float *sw1 = sw0 + DK;
                        const float32x4_t vd0 = vdupq_n_f32(d0);
                        const float32x4_t vd1 = vdupq_n_f32(d1);
                        i = 0;
                        for (; i + 4 <= DK; i += 4) {
                            float32x4_t vk = vld1q_f32(k + i);
                            vst1q_f32(sw0 + i, vfmaq_f32(vmulq_f32(vld1q_f32(sr0 + i), vdec), vd0, vk));
                            vst1q_f32(sw1 + i, vfmaq_f32(vmulq_f32(vld1q_f32(sr1 + i), vdec), vd1, vk));
                        }
                        for (; i < DK; i++) {
                            sw0[i] = sr0[i] * decay + d0 * k[i];
                            sw1[i] = sr1[i] * decay + d1 * k[i];
                        }
                    }
                }
#endif
                for (; j < j1; j++) {
                    const size_t off = (size_t)(j - j0) * (size_t)DK;
                    const float *sr0 = src_base + off;
                    float fsk0 = 0.0f, fsq0 = 0.0f;
                    for (int i = 0; i < DK; i++) {
                        fsk0 += sr0[i] * k[i];
                        fsq0 += sr0[i] * q[i];
                    }
                    const float d0 = (v[j] - decay * fsk0) * beta_v;
                    out_h[j] = (decay * fsq0 + d0 * kq) * scale;
                    if (dst_base) {
                        float *sw0 = dst_base + off;
                        for (int i = 0; i < DK; i++) sw0[i] = sr0[i] * decay + d0 * k[i];
                    }
                }
            }
        }

        for (int t = 0; t < n; t++) {
            float *out_h = c->out_all + (size_t)t * (size_t)(NV * DV) + (size_t)hv * (size_t)DV;
            v4_rmsnorm(out_h, L->ssm_norm, DV, c->eps, out_h);
            if (c->z_all) {
                const float *z = c->z_all + (size_t)t * (size_t)(NV * DV) + (size_t)hv * (size_t)DV;
                v4_gdn_gate_range(out_h, z, DV);
            }
        }
    }
    if (slot_buf != stack_buf) free(slot_buf);
}

void v4_moe_int_gdn_run_recurrence_impl(
    TriPiV4Moe *m, const TriPiV4MoeLayer *L, int layer, int n,
    int NK, int NV, int DK, int DV, int gdn_c, int defer_gate, const float *kq_all
) {
    if (m->ss_has_gdn_parents && n == m->ss_n_rows) {
        V4GdnTreeRecCtx trc;
        memset(&trc, 0, sizeof(trc));
        trc.L = L; trc.layer = layer; trc.n = n; trc.NK = NK; trc.NV = NV; trc.DK = DK; trc.DV = DV; trc.C = gdn_c;
        trc.eps = m->spec.eps; trc.S_in = m->gdn_state[layer]; trc.qkv = m->gdn_qkv;
        trc.z_all = defer_gate ? NULL : m->gdn_z;
        trc.alpha = m->gdn_alpha; trc.beta = m->gdn_beta; trc.kq_all = kq_all; trc.out_all = m->gdn_out;
        v4_gdn_build_tree_plan(m->ss_gdn_parents, n, &trc);
        atomic_store(&trc.next_hv, 0);
        if (tripi_runtime_get_active_threads(m->rt) > 1) {
            tripi_v4_parallel(m->rt, v4_gdn_tree_recurrence_task, &trc);
        } else {
            v4_gdn_tree_recurrence_task(0, 1, &trc);
        }
        return;
    }
    V4GdnRecCtx rc;
    memset(&rc, 0, sizeof(rc));
    rc.L = L; rc.layer = layer; rc.n = n; rc.NK = NK; rc.NV = NV; rc.DK = DK; rc.DV = DV; rc.C = gdn_c;
    rc.eps = m->spec.eps; rc.qkv = m->gdn_qkv; rc.z_all = defer_gate ? NULL : m->gdn_z;
    rc.alpha = m->gdn_alpha; rc.beta = m->gdn_beta; rc.kq_all = kq_all; rc.out_all = m->gdn_out;
    rc.row_tile = m->env_gdn_tile;
    rc.use_wy   = m->env_gdn_wy;
    if (m->gdn_spec_active && m->in_verify && m->gdn_snap && m->gdn_snap[layer]) {
        rc.S_in  = m->gdn_state[layer];
        rc.S_out = m->gdn_snap[layer];
        m->gdn_spec_written = 1;
    } else {
        if (!m->in_verify) {
            m->gdn_spec_active = 0;
            m->gdn_spec_written = 0;
        }
        rc.S_in  = m->gdn_state[layer];
        rc.S_out = m->gdn_state[layer];
    }
    atomic_store(&rc.next_hv, 0);
    tripi_v4_parallel(m->rt, v4_gdn_recurrence_task, &rc);
}

void v4_moe_int_gdn_run_recurrence(
    TriPiV4Moe *m, const TriPiV4MoeLayer *L, int layer, int n,
    int NK, int NV, int DK, int DV, int gdn_c
) {
    v4_moe_int_gdn_run_recurrence_impl(m, L, layer, n, NK, NV, DK, DV, gdn_c, 0, NULL);
}

void v4_moe_int_gdn_run_recurrence_slot(
    TriPiV4Moe *m, const TriPiV4MoeLayer *L, int layer, int n,
    int NK, int NV, int DK, int DV, int gdn_c,
    const float *S_in, float *S_out,
    const float *qkv, const float *z_all, const float *alpha, const float *beta, float *out_all
) {
    V4GdnRecCtx rc;
    memset(&rc, 0, sizeof(rc));
    rc.L = L; rc.layer = layer; rc.n = n; rc.NK = NK; rc.NV = NV; rc.DK = DK; rc.DV = DV; rc.C = gdn_c;
    rc.eps = m->spec.eps; rc.S_in = S_in; rc.S_out = S_out;
    rc.qkv = qkv; rc.z_all = z_all; rc.alpha = alpha; rc.beta = beta;
    rc.kq_all = NULL; rc.out_all = out_all;
    rc.row_tile = m->env_gdn_tile;
    rc.use_wy   = m->env_gdn_wy;
    atomic_store(&rc.next_hv, 0);
    tripi_v4_parallel(m->rt, v4_gdn_recurrence_task, &rc);
}

typedef struct {
    const TriPiV4MoeLayer *L;
    float                 *S_base;
    int                    n, NK, NV, DK, DV, C;
    const float           *qkv, *alpha, *beta;
    const int32_t         *node_path; /* optional [n]; NULL => 0..n-1 */
    _Atomic int            next_hv;
} V4GdnReplayCtx;

static void v4_gdn_state_replay_task(int tid, int nt, void *p) {
    (void)tid; (void)nt;
    V4GdnReplayCtx *c = (V4GdnReplayCtx *)p;
    const TriPiV4MoeLayer *L = c->L;
    const int NK = c->NK, NV = c->NV, DK = c->DK, DV = c->DV, C = c->C, n = c->n;
    while (1) {
        int hv = atomic_fetch_add_explicit(&c->next_hv, 1, memory_order_relaxed);
        if (hv >= NV) break;
        const int hk = hv % NK;
        float *S = c->S_base + (size_t)hv * (size_t)DK * (size_t)DV;
        const float ssm_a = L->ssm_a[hv];
        const float dt_b  = L->ssm_dt_bias[hv];
        for (int s_idx = 0; s_idx < n; s_idx++) {
            const int t = c->node_path ? c->node_path[s_idx] : s_idx;
            const float *k = c->qkv + (size_t)t * (size_t)C + (size_t)(NK + hk) * (size_t)DK;
            const float *v = c->qkv + (size_t)t * (size_t)C + (size_t)(2 * NK) * (size_t)DK + (size_t)hv * (size_t)DV;
            float a_in = c->alpha[(size_t)t * (size_t)NV + (size_t)hv] + dt_b;
            float sp = (a_in > 20.0f) ? a_in : log1pf(expf(a_in));
            float decay = expf(ssm_a * sp);
            float beta = 1.0f / (1.0f + expf(-c->beta[(size_t)t * (size_t)NV + (size_t)hv]));
#if defined(__aarch64__)
            float32x4_t vdec = vdupq_n_f32(decay);
#endif
            for (int r = 0; r < DV; r++) {
                float *Sr = S + (size_t)r * (size_t)DK;
                float fsk = 0.0f;
                int j = 0;
#if defined(__aarch64__)
                float32x4_t sk = vdupq_n_f32(0.0f);
                for (; j + 4 <= DK; j += 4) {
                    sk = vfmaq_f32(sk, vld1q_f32(Sr + j), vld1q_f32(k + j));
                }
                fsk = vaddvq_f32(sk);
#endif
                for (; j < DK; j++) fsk += Sr[j] * k[j];
                const float delta = (v[r] - decay * fsk) * beta;
                j = 0;
#if defined(__aarch64__)
                const float32x4_t vd = vdupq_n_f32(delta);
                for (; j + 4 <= DK; j += 4) {
                    vst1q_f32(Sr + j, vfmaq_f32(vmulq_f32(vld1q_f32(Sr + j), vdec), vd, vld1q_f32(k + j)));
                }
#endif
                for (; j < DK; j++) Sr[j] = Sr[j] * decay + delta * k[j];
            }
        }
    }
}

void v4_moe_int_gdn_replay_state(
    TriPiV4Moe *m, const TriPiV4MoeLayer *L, float *S_base, int n,
    int NK, int NV, int DK, int DV, int gdn_c,
    const float *qkv, const float *alpha, const float *beta, const int32_t *node_path_opt
) {
    if (!m || !L || !S_base || n <= 0) return;
    V4GdnReplayCtx rc;
    rc.L = L; rc.S_base = S_base; rc.n = n;
    rc.NK = NK; rc.NV = NV; rc.DK = DK; rc.DV = DV; rc.C = gdn_c;
    rc.qkv = qkv; rc.alpha = alpha; rc.beta = beta;
    rc.node_path = node_path_opt;
    atomic_store(&rc.next_hv, 0);
    if (tripi_runtime_get_active_threads(m->rt) > 1) {
        tripi_v4_parallel(m->rt, v4_gdn_state_replay_task, &rc);
    } else {
        v4_gdn_state_replay_task(0, 1, &rc);
    }
}

/* ============================================================================
 * 4. ZAYA1.5 CCA + Nonlinear Cross-Layer EDA Router + Canvas + Residual Scaling
 * ============================================================================ */

typedef struct {
    const float    *dw;      /* [n_seg + 1, n_qk] */
    const uint16_t *w_f16;   /* [2, n_group, HD, HD] or NULL */
    const float    *w_f32;   /* [2, n_group, HD, HD] */
    const float    *b_grp;   /* [n_qk] */
    float          *out;     /* [n_seg, n_qk] */
    int             n_seg, n_group, HD, n_qk;
} V4ZayaGrpConvCtx;

static void v4_zaya_grp_conv_task(int tid, int nt, void *p) {
    const V4ZayaGrpConvCtx *c = (const V4ZayaGrpConvCtx *)p;
    const int n_seg = c->n_seg, n_group = c->n_group, HD = c->HD, n_qk = c->n_qk;
    const int total = n_seg * n_group;
    const int j0 = (total * tid) / nt;
    const int j1 = (total * (tid + 1)) / nt;
    const size_t g_stride = (size_t)HD * (size_t)HD;
    const size_t t_stride = (size_t)n_group * g_stride;

    for (int job = j0; job < j1; job++) {
        const int t = job / n_group;
        const int g = job % n_group;
        const float *x0 = c->dw + (size_t)t * (size_t)n_qk + (size_t)g * (size_t)HD;
        const float *x1 = c->dw + (size_t)(t + 1) * (size_t)n_qk + (size_t)g * (size_t)HD;
        float *dst = c->out + (size_t)t * (size_t)n_qk + (size_t)g * (size_t)HD;
        const float *bg = c->b_grp ? (c->b_grp + (size_t)g * (size_t)HD) : NULL;
        if (c->w_f16) {
            const uint16_t *w0g = c->w_f16 + (size_t)g * g_stride;
            const uint16_t *w1g = c->w_f16 + t_stride + (size_t)g * g_stride;
            for (int o = 0; o < HD; o++) {
                const uint16_t *r0 = w0g + (size_t)o * (size_t)HD;
                const uint16_t *r1 = w1g + (size_t)o * (size_t)HD;
                float sum = 0.0f;
                int i = 0;
#if defined(__aarch64__)
                const __fp16 *h0p = (const __fp16 *)r0;
                const __fp16 *h1p = (const __fp16 *)r1;
                float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
                for (; i + 8 <= HD; i += 8) {
                    float16x8_t h0 = vld1q_f16(h0p + i);
                    float16x8_t h1 = vld1q_f16(h1p + i);
                    float32x4_t xl0 = vld1q_f32(x0 + i), xh0 = vld1q_f32(x0 + i + 4);
                    float32x4_t xl1 = vld1q_f32(x1 + i), xh1 = vld1q_f32(x1 + i + 4);
                    a0 = vfmaq_f32(a0, vcvt_f32_f16(vget_low_f16(h0)),  xl0);
                    a1 = vfmaq_f32(a1, vcvt_f32_f16(vget_high_f16(h0)), xh0);
                    a0 = vfmaq_f32(a0, vcvt_f32_f16(vget_low_f16(h1)),  xl1);
                    a1 = vfmaq_f32(a1, vcvt_f32_f16(vget_high_f16(h1)), xh1);
                }
                sum = vaddvq_f32(vaddq_f32(a0, a1));
#endif
                for (; i < HD; i++) {
                    sum += tripi_fp16_to_f32(r0[i]) * x0[i] + tripi_fp16_to_f32(r1[i]) * x1[i];
                }
                dst[o] = sum + (bg ? bg[o] : 0.0f);
            }
        } else {
            const float *w0g = c->w_f32 + (size_t)g * g_stride;
            const float *w1g = c->w_f32 + t_stride + (size_t)g * g_stride;
            for (int o = 0; o < HD; o++) {
                const float *r0 = w0g + (size_t)o * (size_t)HD;
                const float *r1 = w1g + (size_t)o * (size_t)HD;
                float sum = 0.0f;
                int i = 0;
#if defined(__aarch64__)
                float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
                for (; i + 4 <= HD; i += 4) {
                    a0 = vfmaq_f32(a0, vld1q_f32(r0 + i), vld1q_f32(x0 + i));
                    a1 = vfmaq_f32(a1, vld1q_f32(r1 + i), vld1q_f32(x1 + i));
                }
                sum = vaddvq_f32(vaddq_f32(a0, a1));
#endif
                for (; i < HD; i++) sum += r0[i] * x0[i] + r1[i] * x1[i];
                dst[o] = sum + (bg ? bg[o] : 0.0f);
            }
        }
    }
}

static void v4_zaya_cca_depthwise_seg(
    const float *w_dw0, const float *w_dw1, const float *b_dw,
    const float *h0, const float *h1, const float *seq, int n_seg, int n_qk, float *dw_out
) {
    for (int u = 0; u <= n_seg; u++) {
        const float *p0 = (u == 0) ? h0 : ((u == 1) ? h1 : (seq + (size_t)(u - 2) * (size_t)n_qk));
        const float *p1 = (u == 0) ? h1 : (seq + (size_t)(u - 1) * (size_t)n_qk);
        float *dst = dw_out + (size_t)u * (size_t)n_qk;
        int c = 0;
#if defined(__aarch64__)
        for (; c + 4 <= n_qk; c += 4) {
            float32x4_t v = vfmaq_f32(vmulq_f32(vld1q_f32(w_dw0 + c), vld1q_f32(p0 + c)),
                                      vld1q_f32(w_dw1 + c), vld1q_f32(p1 + c));
            if (b_dw) v = vaddq_f32(v, vld1q_f32(b_dw + c));
            vst1q_f32(dst + c, v);
        }
#endif
        for (; c < n_qk; c++) {
            float v = w_dw0[c] * p0[c] + w_dw1[c] * p1[c];
            if (b_dw) v += b_dw[c];
            dst[c] = v;
        }
    }
}

void v4_moe_int_zaya_cca_run(
    TriPiV4Moe *m, const TriPiV4MoeLayer *L, int l_w, int l, int n, int pos0
) {
    const TriPiV4MoeSpec *s = &m->spec;
    const int H = s->H, NH = s->NH, NKV = s->NKV, HD = s->HD;
    const int q_dim = NH * HD, kv_dim = NKV * HD;
    const int n_qk = m->cca_qk_dim, v_half = m->cca_v_half;
    const int n_rep = NH / NKV, n_group = NH + NKV;

    if (pos0 == 0) memset(m->conv_state[l], 0, (size_t)m->cca_state_floats * sizeof(float));
    float *hist0 = m->conv_state[l];
    float *hist1 = hist0 + n_qk;
    float *v_st  = hist1 + n_qk;

    const uint8_t *wq = (n > 1 && L->wq_pf) ? L->wq_pf : L->wq;
    const int      tq = (n > 1 && L->wq_pf) ? L->tq_pf : L->tq;
    const uint8_t *wk = (n > 1 && L->wk_pf) ? L->wk_pf : L->wk;
    const int      tk = (n > 1 && L->wk_pf) ? L->tk_pf : L->tk;
    const uint8_t *wv = (n > 1 && L->wv_pf) ? L->wv_pf : L->wv;
    const int      tv = (n > 1 && L->wv_pf) ? L->tv_pf : L->tv;
    const uint8_t *wo = (n > 1 && L->wo_pf) ? L->wo_pf : L->wo;
    const int      to = (n > 1 && L->wo_pf) ? L->to_pf : L->to;

    v4_linear_batch(m->rt, &m->abuf, wq, tq, q_dim,  H, n, m->h_buf, m->q_buf, q_dim);
    v4_linear_batch(m->rt, &m->abuf, wk, tk, kv_dim, H, n, m->h_buf, m->k_buf, kv_dim);
    v4_linear_batch(m->rt, &m->abuf, wv, tv, kv_dim, H, n, m->h_buf, m->v_buf, kv_dim);

    const float inv_nrep = 1.0f / (float)n_rep;
    for (int t = 0; t < n; t++) {
        float *qt = m->q_buf + (size_t)t * (size_t)q_dim;
        float *kt = m->k_buf + (size_t)t * (size_t)kv_dim;
        float *qkr = m->cca_qk_raw + (size_t)t * (size_t)n_qk;
        memcpy(qkr, qt, (size_t)q_dim * sizeof(float));
        memcpy(qkr + q_dim, kt, (size_t)kv_dim * sizeof(float));
        for (int kv = 0; kv < NKV; kv++) {
            float *kh = kt + (size_t)kv * (size_t)HD;
            for (int r = 0; r < n_rep; r++) {
                float *qh = qt + (size_t)(kv * n_rep + r) * (size_t)HD;
                int d = 0;
#if defined(__aarch64__)
                for (; d + 4 <= HD; d += 4) {
                    vst1q_f32(qh + d, vmulq_n_f32(vaddq_f32(vld1q_f32(qh + d), vld1q_f32(kh + d)), 0.5f));
                }
#endif
                for (; d < HD; d++) qh[d] = 0.5f * (qh[d] + kh[d]);
            }
            int d = 0;
#if defined(__aarch64__)
            for (; d + 4 <= HD; d += 4) {
                float32x4_t acc = vdupq_n_f32(0.0f);
                for (int r = 0; r < n_rep; r++) {
                    acc = vaddq_f32(acc, vld1q_f32(qt + (size_t)(kv * n_rep + r) * (size_t)HD + d));
                }
                vst1q_f32(kh + d, vmulq_n_f32(acc, inv_nrep));
            }
#endif
            for (; d < HD; d++) {
                float acc = 0.0f;
                for (int r = 0; r < n_rep; r++) acc += qt[(size_t)(kv * n_rep + r) * (size_t)HD + d];
                kh[d] = acc * inv_nrep;
            }
        }
    }

    const int canvas_mode = (m->zaya_canvas_rows > 0 && n == m->zaya_canvas_start + m->zaya_canvas_rows);
    const int n_save = canvas_mode ? m->zaya_canvas_start : n;
    if ((canvas_mode || m->spec_capture) && n_save <= TRIPI_V4_MOE_SPEC_MAX_M &&
        m->zaya_spec_qk && m->zaya_spec_qk[l]) {
        memcpy(m->zaya_spec_qk[l], m->cca_qk_raw, (size_t)n_save * (size_t)n_qk * sizeof(float));
        for (int t = 0; t < n_save; t++) {
            memcpy(m->zaya_spec_vdel[l] + (size_t)t * (size_t)v_half,
                   m->v_buf + (size_t)t * (size_t)kv_dim + v_half,
                   (size_t)v_half * sizeof(float));
        }
    }

    const float *w_dw0 = L->conv_w;
    const float *w_dw1 = L->conv_w + n_qk;
    const uint16_t *w_f16 = (m->cca_grp_f16 && m->cca_grp_f16[l_w]) ? m->cca_grp_f16[l_w] : NULL;
    const int nt = tripi_runtime_get_active_threads(m->rt);

    if (!canvas_mode) {
        v4_zaya_cca_depthwise_seg(w_dw0, w_dw1, L->cca_conv_dw_b, hist0, hist1, m->cca_qk_raw, n, n_qk, m->cca_dw_out);
        V4ZayaGrpConvCtx gc = {
            m->cca_dw_out, w_f16, L->cca_conv_grp_w, L->cca_conv_grp_b,
            m->cca_grp_out, n, n_group, HD, n_qk
        };
        if (nt > 1) tripi_v4_parallel(m->rt, v4_zaya_grp_conv_task, &gc);
        else        v4_zaya_grp_conv_task(0, 1, &gc);

        if (n >= 2) {
            memcpy(hist0, m->cca_qk_raw + (size_t)(n - 2) * (size_t)n_qk, (size_t)n_qk * sizeof(float));
            memcpy(hist1, m->cca_qk_raw + (size_t)(n - 1) * (size_t)n_qk, (size_t)n_qk * sizeof(float));
        } else {
            memcpy(hist0, hist1, (size_t)n_qk * sizeof(float));
            memcpy(hist1, m->cca_qk_raw, (size_t)n_qk * sizeof(float));
        }
        memcpy(m->cca_v_tmp, m->v_buf + (size_t)(n - 1) * (size_t)kv_dim + v_half, (size_t)v_half * sizeof(float));
        for (int t = n - 1; t >= 1; t--) {
            memcpy(m->v_buf + (size_t)t * (size_t)kv_dim + v_half,
                   m->v_buf + (size_t)(t - 1) * (size_t)kv_dim + v_half,
                   (size_t)v_half * sizeof(float));
        }
        memcpy(m->v_buf + v_half, v_st, (size_t)v_half * sizeof(float));
        memcpy(v_st, m->cca_v_tmp, (size_t)v_half * sizeof(float));
    } else {
        const int cs = m->zaya_canvas_start;
        const int cr = m->zaya_canvas_rows;
        const int anc = m->zaya_anchor_row;
        v4_zaya_cca_depthwise_seg(w_dw0, w_dw1, L->cca_conv_dw_b, hist0, hist1, m->cca_qk_raw, cs, n_qk, m->cca_dw_out);
        V4ZayaGrpConvCtx gcv = {
            m->cca_dw_out, w_f16, L->cca_conv_grp_w, L->cca_conv_grp_b,
            m->cca_grp_out, cs, n_group, HD, n_qk
        };
        if (nt > 1) tripi_v4_parallel(m->rt, v4_zaya_grp_conv_task, &gcv);
        else        v4_zaya_grp_conv_task(0, 1, &gcv);

        v4_zaya_cca_depthwise_seg(w_dw0, w_dw1, L->cca_conv_dw_b, hist1, m->cca_qk_raw + (size_t)anc * (size_t)n_qk,
                                  m->cca_qk_raw + (size_t)cs * (size_t)n_qk, cr, n_qk, m->cca_dw_out);
        V4ZayaGrpConvCtx gcc = {
            m->cca_dw_out, w_f16, L->cca_conv_grp_w, L->cca_conv_grp_b,
            m->cca_grp_out + (size_t)cs * (size_t)n_qk, cr, n_group, HD, n_qk
        };
        if (nt > 1) tripi_v4_parallel(m->rt, v4_zaya_grp_conv_task, &gcc);
        else        v4_zaya_grp_conv_task(0, 1, &gcc);

        memcpy(m->cca_v_tmp, m->v_buf + (size_t)anc * (size_t)kv_dim + v_half, (size_t)v_half * sizeof(float));
        for (int r = cr - 1; r >= 1; r--) {
            memcpy(m->v_buf + (size_t)(cs + r) * (size_t)kv_dim + v_half,
                   m->v_buf + (size_t)(cs + r - 1) * (size_t)kv_dim + v_half,
                   (size_t)v_half * sizeof(float));
        }
        memcpy(m->v_buf + (size_t)cs * (size_t)kv_dim + v_half, m->cca_v_tmp, (size_t)v_half * sizeof(float));
        for (int t = cs - 1; t >= 1; t--) {
            memcpy(m->v_buf + (size_t)t * (size_t)kv_dim + v_half,
                   m->v_buf + (size_t)(t - 1) * (size_t)kv_dim + v_half,
                   (size_t)v_half * sizeof(float));
        }
        memcpy(m->v_buf + v_half, v_st, (size_t)v_half * sizeof(float));
    }

    const float head_scale = sqrtf((float)HD);
    const float *rc = (L->is_swa && m->rope_cos_swa) ? m->rope_cos_swa : m->rope_cos;
    const float *rs = (L->is_swa && m->rope_sin_swa) ? m->rope_sin_swa : m->rope_sin;
    const int rcap = v4_moe_layer_rcap(m, L);
    const int rsinks = v4_moe_layer_rsinks(m, L);

    for (int t = 0; t < n; t++) {
        float *qt = m->q_buf + (size_t)t * (size_t)q_dim;
        float *kt = m->k_buf + (size_t)t * (size_t)kv_dim;
        float *vt = m->v_buf + (size_t)t * (size_t)kv_dim;
        const float *cq = m->cca_grp_out + (size_t)t * (size_t)n_qk;
        const float *ck = cq + q_dim;
        v4_add_vec_f32(qt, cq, q_dim);
        v4_add_vec_f32(kt, ck, kv_dim);

        for (int h = 0; h < NH; h++) {
            float *qh = qt + (size_t)h * (size_t)HD;
            float n2 = sqrtf(tripi_sum_sq_f32(qh, (size_t)HD));
            float sc = head_scale / (n2 > 1e-6f ? n2 : 1e-6f);
            v4_scale_f32_vec(qh, sc, HD);
        }
        for (int kv = 0; kv < NKV; kv++) {
            float *kh = kt + (size_t)kv * (size_t)HD;
            float n2 = sqrtf(tripi_sum_sq_f32(kh, (size_t)HD));
            float temp_kv = L->cca_temp ? L->cca_temp[kv] : 1.0f;
            float sc = (head_scale / (n2 > 1e-6f ? n2 : 1e-6f)) * temp_kv;
            v4_scale_f32_vec(kh, sc, HD);
        }
        if (L->use_rope) {
            const int rpos = v4_moe_ss_rope_pos(m, pos0, t);
            v4_rope_apply_partial(qt, NH,  HD, s->rope_dim, rpos, s->rope_type, rc, rs);
            v4_rope_apply_partial(kt, NKV, HD, s->rope_dim, rpos, s->rope_type, rc, rs);
        }
        const int pk = v4_kv_phys_pos(pos0 + t, rcap, rsinks);
        v4_kv_store_row(m->k_cache[l], m->v_cache[l], pk, kt, vt, NKV, HD, m->kv_type);
    }

    const int eff_win = L->is_swa ? s->swa_window : m->kv_window;
    const int eff_sinks = L->is_swa ? 0 : m->kv_sinks;
    const int ss_mode = (m->ss_attn_mode != 0 && n == m->ss_n_rows) ? m->ss_attn_mode : 0;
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
        .scale         = 1.0f / head_scale,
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
    v4_linear_batch(m->rt, &m->abuf, wo, to, H, q_dim, n, m->attn_buf, m->o_buf, H);
    v4_moe_int_apply_solospec_lora(m, l_w, m->attn_buf, q_dim, n, m->o_buf, H);
}

void v4_moe_int_zaya_route_tokens(
    TriPiV4Moe *m, const TriPiV4MoeLayer *L, int li, const float *x_in,
    int n, int32_t *top_ids, float *top_wts
) {
    const int H = m->spec.H, NE = m->spec.NE, R = m->spec.router_hidden, TOPK = v4_moe_active_topk(m);
    const uint16_t *w_bf16 = (m->router_bf16 && li >= 0 && li < m->spec.nl) ? m->router_bf16[li] : NULL;
    float *r_buf = m->zaya_router_tmp1;
    float *z_buf = m->zaya_router_tmp2;

    if (w_bf16) {
        v4_linear_batch(m->rt, &m->abuf, (const uint8_t *)w_bf16, TRIPI_GGML_BF16, R, H, n, x_in, r_buf, R);
    } else {
        v4_linear_batch(m->rt, &m->abuf, (const uint8_t *)L->router_w, TRIPI_GGML_F32, R, H, n, x_in, r_buf, R);
    }
    for (int t = 0; t < n; t++) {
        float *rt = r_buf + (size_t)t * (size_t)R;
        float *st = m->zaya_router_state + (size_t)t * (size_t)R;
        if (L->router_inp_b) {
            v4_add_vec_f32(rt, L->router_inp_b, R);
        }
        if (li > 0 && L->router_eda) {
            int j = 0;
#if defined(__aarch64__)
            for (; j + 4 <= R; j += 4) {
                vst1q_f32(rt + j, vfmaq_f32(vld1q_f32(rt + j), vld1q_f32(st + j), vld1q_f32(L->router_eda + j)));
            }
#endif
            for (; j < R; j++) rt[j] += st[j] * L->router_eda[j];
        }
        memcpy(st, rt, (size_t)R * sizeof(float));
        v4_rmsnorm(rt, L->router_norm, R, m->spec.eps, z_buf + (size_t)t * (size_t)R);
    }

    v4_linear_batch(m->rt, &m->abuf, (const uint8_t *)L->router_fc1_w, TRIPI_GGML_F32, R, R, n, z_buf, r_buf, R);
    const float inv_sqrt2 = 0.7071067811865475244f;
    for (int t = 0; t < n; t++) {
        float *rt = r_buf + (size_t)t * (size_t)R;
        for (int j = 0; j < R; j++) {
            float v = rt[j] + (L->router_fc1_b ? L->router_fc1_b[j] : 0.0f);
            rt[j] = 0.5f * v * (1.0f + erff(v * inv_sqrt2));
        }
    }
    v4_linear_batch(m->rt, &m->abuf, (const uint8_t *)L->router_fc2_w, TRIPI_GGML_F32, R, R, n, r_buf, z_buf, R);
    for (int t = 0; t < n; t++) {
        float *zt = z_buf + (size_t)t * (size_t)R;
        for (int j = 0; j < R; j++) {
            float v = zt[j] + (L->router_fc2_b ? L->router_fc2_b[j] : 0.0f);
            zt[j] = 0.5f * v * (1.0f + erff(v * inv_sqrt2));
        }
    }

    const int n_cls = NE + 1;
    v4_linear_batch(m->rt, &m->abuf, (const uint8_t *)L->router_out_w, TRIPI_GGML_F32, n_cls, R, n, z_buf, m->router_logits, n_cls);
    float probs[513];
    for (int t = 0; t < n; t++) {
        const float *lt = m->router_logits + (size_t)t * (size_t)n_cls;
        float mx = lt[0];
        for (int e = 1; e < n_cls; e++) if (lt[e] > mx) mx = lt[e];
        float sum = 0.0f;
        for (int e = 0; e < n_cls; e++) {
            probs[e] = expf(lt[e] - mx);
            sum += probs[e];
        }
        float inv_sum = 1.0f / sum;
        for (int e = 0; e < n_cls; e++) probs[e] *= inv_sum;

        int best_e = 0;
        float best_sc = probs[0] + (L->router_bias ? L->router_bias[0] : 0.0f);
        for (int e = 1; e < NE; e++) {
            float sc = probs[e] + (L->router_bias ? L->router_bias[e] : 0.0f);
            if (sc > best_sc) { best_sc = sc; best_e = e; }
        }
        float skip_sc = probs[NE] + (L->router_bias ? L->router_bias[NE] : 0.0f);
        int32_t *ti = top_ids + (size_t)t * (size_t)TOPK;
        float   *tw = top_wts + (size_t)t * (size_t)TOPK;
        if (skip_sc > best_sc) {
            for (int k = 0; k < TOPK; k++) { ti[k] = -1; tw[k] = 0.0f; }
        } else {
            ti[0] = best_e;
            tw[0] = probs[best_e];
            for (int k = 1; k < TOPK; k++) { ti[k] = -1; tw[k] = 0.0f; }
        }
    }
}

void v4_moe_int_zaya_apply_res_scale_in(TriPiV4Moe *m, int n) {
    const TriPiV4MoeSpec *s = &m->spec;
    if (!s->res_scale_in_w) return;
    const int H = s->H;
    for (int t = 0; t < n; t++) {
        float *xt = m->x_buf + (size_t)t * (size_t)H;
        int i = 0;
#if defined(__aarch64__)
        for (; i + 4 <= H; i += 4) {
            float32x4_t v = vld1q_f32(xt + i);
            if (s->res_scale_in_b) v = vaddq_f32(v, vld1q_f32(s->res_scale_in_b + i));
            vst1q_f32(xt + i, vmulq_f32(v, vld1q_f32(s->res_scale_in_w + i)));
        }
#endif
        for (; i < H; i++) {
            float v = xt[i] + (s->res_scale_in_b ? s->res_scale_in_b[i] : 0.0f);
            xt[i] = v * s->res_scale_in_w[i];
        }
    }
}

void tripi_v4_moe_set_zaya_canvas(TriPiV4Moe *m, int canvas_start, int canvas_rows, int anchor_row) {
    if (!m || !m->active) return;
    m->zaya_canvas_start = (canvas_rows > 0) ? canvas_start : 0;
    m->zaya_canvas_rows  = (canvas_rows > 0) ? canvas_rows  : 0;
    m->zaya_anchor_row   = (canvas_rows > 0) ? anchor_row   : 0;
}

void tripi_v4_moe_zaya_commit_cca(TriPiV4Moe *m, int n_acc) {
    if (!m || !m->active || n_acc <= 0 || !m->zaya_spec_qk || !m->zaya_spec_vdel) return;
    const int nl_mem = v4_moe_nl_mem(m);
    const int n_qk = m->cca_qk_dim, v_half = m->cca_v_half;
    for (int l = 0; l < nl_mem; l++) {
        const int pl = v4_moe_phys_layer(m, l);
        if (m->layers[pl].is_conv != 3 || !m->conv_state[l] || !m->zaya_spec_qk[l]) continue;
        float *hist0 = m->conv_state[l];
        float *hist1 = hist0 + n_qk;
        float *v_st  = hist1 + n_qk;
        if (n_acc >= 2) {
            memcpy(hist0, m->zaya_spec_qk[l] + (size_t)(n_acc - 2) * (size_t)n_qk, (size_t)n_qk * sizeof(float));
            memcpy(hist1, m->zaya_spec_qk[l] + (size_t)(n_acc - 1) * (size_t)n_qk, (size_t)n_qk * sizeof(float));
        } else {
            memcpy(hist0, hist1, (size_t)n_qk * sizeof(float));
            memcpy(hist1, m->zaya_spec_qk[l], (size_t)n_qk * sizeof(float));
        }
        memcpy(v_st, m->zaya_spec_vdel[l] + (size_t)(n_acc - 1) * (size_t)v_half, (size_t)v_half * sizeof(float));
    }
}

/* ============================================================================
 * 5. LoopRes Recurrent-Depth Routing (Sabi-Noema-1.5 / arXiv:2611.31094)
 * ============================================================================ */

void v4_moe_int_loopres_free_buffers(TriPiV4Moe *m) {
    if (!m) return;
    if (m->loopres_bank_v) {
        for (int i = 0; i < m->loopres_num_bank; i++) free(m->loopres_bank_v[i]);
        free(m->loopres_bank_v);
        m->loopres_bank_v = NULL;
    }
    if (m->loopres_bank_kn) {
        for (int i = 0; i < m->loopres_num_bank; i++) free(m->loopres_bank_kn[i]);
        free(m->loopres_bank_kn);
        m->loopres_bank_kn = NULL;
    }
    free(m->loopres_bank_n);  m->loopres_bank_n  = NULL;
    free(m->loopres_q_buf);   m->loopres_q_buf   = NULL;
    free(m->loopres_hc_norm); m->loopres_hc_norm = NULL;
    free(m->loopres_q_mid);   m->loopres_q_mid   = NULL;
    m->loopres_bank_cap = 0;
    m->loopres_num_bank = 0;
}

static int v4_loopres_alloc_bank_buffers(TriPiV4Moe *m, int num_bank, int cap, int H, int query_rank) {
    float **bv = (float **)calloc((size_t)num_bank, sizeof(float *));
    float **bk = (float **)calloc((size_t)num_bank, sizeof(float *));
    int32_t *bn = (int32_t *)calloc((size_t)num_bank, sizeof(int32_t));
    float *qb = (float *)v4_aligned_alloc((size_t)cap * (size_t)H * sizeof(float));
    float *hn = (float *)v4_aligned_alloc((size_t)cap * (size_t)H * sizeof(float));
    int qr_eff = (query_rank > 0) ? query_rank : 1;
    float *qm = (float *)v4_aligned_alloc((size_t)cap * (size_t)qr_eff * sizeof(float));
    if (!bv || !bk || !bn || !qb || !hn || !qm) goto oom;
    for (int i = 0; i < num_bank; i++) {
        bv[i] = (float *)v4_aligned_alloc((size_t)cap * (size_t)H * sizeof(float));
        bk[i] = (float *)v4_aligned_alloc((size_t)cap * (size_t)H * sizeof(float));
        if (!bv[i] || !bk[i]) goto oom;
    }
    v4_moe_int_loopres_free_buffers(m);
    m->loopres_bank_v   = bv;
    m->loopres_bank_kn  = bk;
    m->loopres_bank_n   = bn;
    m->loopres_q_buf    = qb;
    m->loopres_hc_norm  = hn;
    m->loopres_q_mid    = qm;
    m->loopres_num_bank = num_bank;
    m->loopres_bank_cap = cap;
    return 0;

oom:
    if (bv) { for (int i = 0; i < num_bank; i++) free(bv[i]); free(bv); }
    if (bk) { for (int i = 0; i < num_bank; i++) free(bk[i]); free(bk); }
    free(bn); free(qb); free(hn); free(qm);
    return -1;
}

static int v4_loopres_ensure_cap(TriPiV4Moe *m, int n) {
    if (!m->loopres_active || n <= 0 || n > m->max_pf) return -1;
    if (n <= m->loopres_bank_cap) return 0;
    int new_cap = (m->loopres_bank_cap > 0) ? m->loopres_bank_cap : TRIPI_V4_MOE_LOOPRES_DEF_CAP;
    while (new_cap < n) new_cap *= 2;
    if (new_cap > m->max_pf) new_cap = m->max_pf;
    return v4_loopres_alloc_bank_buffers(m, m->loopres_num_bank, new_cap, m->spec.H, m->loopres_spec.query_rank);
}

void v4_moe_int_shrink_virtual_states(TriPiV4Moe *m) {
    if (!m || !m->active) return;
    const int nl = m->spec.nl;
    const int old_nl_mem = v4_moe_nl_mem(m);
    tripi_v4_moe_slot_free_all(m);
    v4_moe_int_free_spec_and_snap(m, old_nl_mem);
    v4_moe_int_loopres_free_buffers(m);
    if (old_nl_mem > nl) {
        for (int l = nl; l < old_nl_mem; l++) {
            size_t mb = m->kv_map_bytes ? m->kv_map_bytes[l] : 0u;
            if (m->k_cache)      { tripi_anon_kv_free(m->k_cache[l], mb); m->k_cache[l] = NULL; }
            if (m->v_cache)      { tripi_anon_kv_free(m->v_cache[l], mb); m->v_cache[l] = NULL; }
            if (m->kv_map_bytes) { m->kv_map_bytes[l] = 0u; }
            if (m->conv_state)   { free(m->conv_state[l]); m->conv_state[l] = NULL; }
            if (m->gdn_state)    { free(m->gdn_state[l]);  m->gdn_state[l]  = NULL; }
        }
    }
    m->nl_mem = nl;
    m->loopres_active = 0;
    memset(&m->loopres_spec, 0, sizeof(m->loopres_spec));
    m->loopres_num_sb = 0;
    m->loopres_num_sites = 0;
    m->loopres_num_pass_slots = 0;
    m->loopres_num_key_ids = 0;
    m->loopres_num_rel_slots = 0;
}

int tripi_v4_moe_set_loopres(TriPiV4Moe *m, const TriPiV4LoopResSpec *spec) {
    if (!m || !m->active) return -1;
    if (!spec || spec->num_loops < 2) {
        v4_moe_int_shrink_virtual_states(m);
        return 0;
    }

    const TriPiV4MoeSpec *s = &m->spec;
    const int nl = s->nl, H = s->H;
    const int R = spec->num_loops;
    const int max_loops = (spec->max_loops >= R) ? spec->max_loops : R;
    if (R > TRIPI_V4_MOE_LOOPRES_MAX_LOOPS || max_loops > TRIPI_V4_MOE_LOOPRES_MAX_LOOPS) return -1;
    if (spec->loop_start < 0 || spec->loop_start >= spec->loop_end || spec->loop_end > nl) return -1;
    const int core_len = spec->loop_end - spec->loop_start;
    if ((core_len % 4) != 0) return -1;
    if (spec->window < 0) return -1;
    if (spec->num_heads < 1 || (H % spec->num_heads) != 0) return -1;
    if (spec->query_rank < 0 || spec->query_rank > TRIPI_V4_MAX_K) return -1;
    if (!spec->norm_key || !spec->k_loop || !spec->w_pseudo || !spec->rel_bias) return -1;
    if (spec->query_rank > 0 && (!spec->norm_query || !spec->a_q || !spec->b_q)) return -1;

    const int num_sb = core_len / 4;
    const int num_sites = num_sb + (spec->exit_attn ? 1 : 0);
    const int num_pass_slots = (max_loops > 1) ? (max_loops - 1) : 1;
    const int num_key_ids = 1 + max_loops * num_sb;
    const int num_rel_slots = 1 + max_loops * num_sb;
    const int num_bank = 1 + R * num_sb;
    const int new_nl_mem = nl + (R - 1) * core_len;
    if (num_bank <= 0 || num_bank > TRIPI_V4_MOE_LOOPRES_MAX_BANK || new_nl_mem <= nl) return -1;

    v4_moe_int_shrink_virtual_states(m);

    const int gdn_c = (s->gdn_nv > 0) ? (2 * s->gdn_nk * s->gdn_dk + s->gdn_nv * s->gdn_dv) : 0;
    const size_t kv_rb = v4_kv_row_bytes(s->NKV, s->HD, m->kv_type);

    uint8_t **nk  = (uint8_t **)calloc((size_t)new_nl_mem, sizeof(uint8_t *));
    uint8_t **nv  = (uint8_t **)calloc((size_t)new_nl_mem, sizeof(uint8_t *));
    size_t   *nmb = (size_t   *)calloc((size_t)new_nl_mem, sizeof(size_t));
    float   **nc  = (float   **)calloc((size_t)new_nl_mem, sizeof(float   *));
    float   **ng  = (float   **)calloc((size_t)new_nl_mem, sizeof(float   *));
    if (!nk || !nv || !nmb || !nc || !ng) {
        free(nk); free(nv); free(nmb); free(nc); free(ng);
        return -1;
    }
    for (int l = 0; l < nl; l++) {
        nk[l]  = m->k_cache[l];
        nv[l]  = m->v_cache[l];
        nmb[l] = m->kv_map_bytes ? m->kv_map_bytes[l] : 0u;
        nc[l]  = m->conv_state[l];
        ng[l]  = m->gdn_state[l];
    }
    int alloc_err = 0;
    for (int lm = nl; lm < new_nl_mem; lm++) {
        const int pl = spec->loop_start + ((lm - nl) % core_len);
        if (m->layers[pl].is_conv == 1) {
            const size_t sz = (size_t)m->shortconv_k_state * (size_t)H * sizeof(float);
            nc[lm] = (float *)v4_aligned_alloc(sz);
            if (!nc[lm]) { alloc_err = 1; break; }
            memset(nc[lm], 0, sz);
        } else if (m->layers[pl].is_conv == 2) {
            const size_t csz = (size_t)(s->gdn_dconv - 1) * (size_t)gdn_c * sizeof(float);
            const size_t gsz = (size_t)s->gdn_nv * (size_t)s->gdn_dk * (size_t)s->gdn_dv * sizeof(float);
            nc[lm] = (float *)v4_aligned_alloc(csz);
            ng[lm] = (float *)v4_aligned_alloc(gsz);
            if (!nc[lm] || !ng[lm]) { alloc_err = 1; break; }
            memset(nc[lm], 0, csz);
            memset(ng[lm], 0, gsz);
        } else {
            const int cap_l = v4_moe_layer_kv_cap(m, &m->layers[pl]);
            const size_t kv_bytes_l = (size_t)cap_l * kv_rb;
            size_t mb_k = 0u, mb_v = 0u;
            nk[lm] = (uint8_t *)tripi_anon_kv_alloc(kv_bytes_l, &mb_k);
            nv[lm] = (uint8_t *)tripi_anon_kv_alloc(kv_bytes_l, &mb_v);
            nmb[lm] = mb_k ? mb_k : mb_v;
            if (!nk[lm] || !nv[lm]) { alloc_err = 1; break; }
        }
    }
    const int def_cap = (m->max_pf < TRIPI_V4_MOE_LOOPRES_DEF_CAP) ? m->max_pf : TRIPI_V4_MOE_LOOPRES_DEF_CAP;
    if (alloc_err || v4_loopres_alloc_bank_buffers(m, num_bank, def_cap, H, spec->query_rank) != 0) {
        for (int lm = nl; lm < new_nl_mem; lm++) {
            tripi_anon_kv_free(nk[lm], nmb[lm]);
            tripi_anon_kv_free(nv[lm], nmb[lm]);
            free(nc[lm]); free(ng[lm]);
        }
        free(nk); free(nv); free(nmb); free(nc); free(ng);
        v4_moe_int_loopres_free_buffers(m);
        return -1;
    }

    free(m->k_cache);      m->k_cache      = nk;
    free(m->v_cache);      m->v_cache      = nv;
    free(m->kv_map_bytes); m->kv_map_bytes = nmb;
    free(m->conv_state);   m->conv_state   = nc;
    free(m->gdn_state);    m->gdn_state    = ng;

    m->nl_mem                 = new_nl_mem;
    m->loopres_spec           = *spec;
    m->loopres_spec.max_loops = max_loops;
    m->loopres_num_sb         = num_sb;
    m->loopres_num_sites      = num_sites;
    m->loopres_num_pass_slots = num_pass_slots;
    m->loopres_num_key_ids    = num_key_ids;
    m->loopres_num_rel_slots  = num_rel_slots;
    m->loopres_active         = 1;
    return 0;
}

void tripi_v4_moe_get_loopres_info(const TriPiV4Moe *m, TriPiV4LoopResInfo *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!m || !m->active) return;
    out->nl_mem = v4_moe_nl_mem(m);
    if (!m->loopres_active) return;
    out->active           = 1;
    out->num_loops        = m->loopres_spec.num_loops;
    out->max_loops        = m->loopres_spec.max_loops;
    out->loop_start       = m->loopres_spec.loop_start;
    out->loop_end         = m->loopres_spec.loop_end;
    out->num_sb           = m->loopres_num_sb;
    out->window           = m->loopres_spec.window;
    out->include_prelude  = m->loopres_spec.include_prelude ? 1 : 0;
    out->query_rank       = m->loopres_spec.query_rank;
    out->exit_attn        = m->loopres_spec.exit_attn ? 1 : 0;
    out->num_heads        = m->loopres_spec.num_heads;
    out->granularity_loop = m->loopres_spec.granularity_loop ? 1 : 0;
    out->bank_cap         = m->loopres_bank_cap;
}

typedef struct {
    const float *src;
    float       *dst_v;
    float       *dst_kn;
    const float *norm_w;
    int          n, H;
    float        eps;
} V4LrStoreCtx;

static void v4_lr_store_task(int tid, int nt, void *p) {
    const V4LrStoreCtx *c = (const V4LrStoreCtx *)p;
    const int H = c->H;
    for (int t = tid; t < c->n; t += nt) {
        const float *sr = c->src + (size_t)t * (size_t)H;
        memcpy(c->dst_v + (size_t)t * (size_t)H, sr, (size_t)H * sizeof(float));
        v4_rmsnorm(sr, c->norm_w, H, c->eps, c->dst_kn + (size_t)t * (size_t)H);
    }
}

int tripi_v4_moe_loopres_store_bank(TriPiV4Moe *m, int slot, int n) {
    if (!m || !m->active || !m->loopres_active || slot < 0 || slot >= m->loopres_num_bank || n <= 0 || n > m->max_pf) {
        return -1;
    }
    if (slot == 0) {
        if (v4_loopres_ensure_cap(m, n) != 0) return -1;
        if (m->loopres_bank_n && m->loopres_num_bank > 1) {
            memset(m->loopres_bank_n + 1, 0, (size_t)(m->loopres_num_bank - 1) * sizeof(int32_t));
        }
    } else if (n > m->loopres_bank_cap) {
        return -1;
    }
    V4LrStoreCtx sc = {
        m->x_buf, m->loopres_bank_v[slot], m->loopres_bank_kn[slot],
        m->loopres_spec.norm_key, n, m->spec.H, m->spec.eps
    };
    if (n >= 4 && tripi_runtime_get_active_threads(m->rt) > 1) {
        tripi_v4_parallel(m->rt, v4_lr_store_task, &sc);
    } else {
        v4_lr_store_task(0, 1, &sc);
    }
    m->loopres_bank_n[slot] = n;
    return 0;
}

typedef struct {
    const float *src;
    const float *norm_w;
    float       *dst;
    int          n, H;
    float        eps;
} V4LrNormCtx;

static void v4_lr_norm_task(int tid, int nt, void *p) {
    const V4LrNormCtx *c = (const V4LrNormCtx *)p;
    const int H = c->H;
    for (int t = tid; t < c->n; t += nt) {
        v4_rmsnorm(c->src + (size_t)t * (size_t)H, c->norm_w, H, c->eps, c->dst + (size_t)t * (size_t)H);
    }
}

static inline float v4_lr_dot_f32(const float *a, const float *b, int len) {
    float acc = 0.0f;
    int i = 0;
#if defined(__aarch64__)
    float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
    float32x4_t s2 = vdupq_n_f32(0.0f), s3 = vdupq_n_f32(0.0f);
    for (; i + 16 <= len; i += 16) {
        s0 = vfmaq_f32(s0, vld1q_f32(a + i),      vld1q_f32(b + i));
        s1 = vfmaq_f32(s1, vld1q_f32(a + i + 4),  vld1q_f32(b + i + 4));
        s2 = vfmaq_f32(s2, vld1q_f32(a + i + 8),  vld1q_f32(b + i + 8));
        s3 = vfmaq_f32(s3, vld1q_f32(a + i + 12), vld1q_f32(b + i + 12));
    }
    s0 = vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3));
    for (; i + 4 <= len; i += 4) {
        s0 = vfmaq_f32(s0, vld1q_f32(a + i), vld1q_f32(b + i));
    }
    acc = vaddvq_f32(s0);
#endif
    for (; i < len; i++) acc += a[i] * b[i];
    return acc;
}

typedef struct {
    const float *hc_norm;
    const float *a_q;
    const float *b_q;
    const float *w_ps;
    float       *q_mid;
    float       *q_out;
    int          n, H, rank;
} V4LrQueryCtx;

static void v4_lr_aq_silu_task(int tid, int nt, void *p) {
    const V4LrQueryCtx *c = (const V4LrQueryCtx *)p;
    const int H = c->H, R = c->rank, n = c->n;
    const int r0 = (R * tid) / nt;
    const int r1 = (R * (tid + 1)) / nt;
    for (int r = r0; r < r1; r++) {
        const float *ar = c->a_q + (size_t)r * (size_t)H;
        int t = 0;
#if defined(__aarch64__)
        for (; t + 4 <= n; t += 4) {
            const float *x0 = c->hc_norm + (size_t)(t + 0) * (size_t)H;
            const float *x1 = c->hc_norm + (size_t)(t + 1) * (size_t)H;
            const float *x2 = c->hc_norm + (size_t)(t + 2) * (size_t)H;
            const float *x3 = c->hc_norm + (size_t)(t + 3) * (size_t)H;
            float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
            float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
            int i = 0;
            for (; i + 4 <= H; i += 4) {
                float32x4_t wv = vld1q_f32(ar + i);
                a0 = vfmaq_f32(a0, vld1q_f32(x0 + i), wv);
                a1 = vfmaq_f32(a1, vld1q_f32(x1 + i), wv);
                a2 = vfmaq_f32(a2, vld1q_f32(x2 + i), wv);
                a3 = vfmaq_f32(a3, vld1q_f32(x3 + i), wv);
            }
            float v0 = vaddvq_f32(a0), v1 = vaddvq_f32(a1), v2 = vaddvq_f32(a2), v3 = vaddvq_f32(a3);
            for (; i < H; i++) {
                const float w = ar[i];
                v0 += x0[i] * w; v1 += x1[i] * w; v2 += x2[i] * w; v3 += x3[i] * w;
            }
            c->q_mid[(size_t)(t + 0) * (size_t)R + r] = v0 / (1.0f + expf(-v0));
            c->q_mid[(size_t)(t + 1) * (size_t)R + r] = v1 / (1.0f + expf(-v1));
            c->q_mid[(size_t)(t + 2) * (size_t)R + r] = v2 / (1.0f + expf(-v2));
            c->q_mid[(size_t)(t + 3) * (size_t)R + r] = v3 / (1.0f + expf(-v3));
        }
#endif
        for (; t < n; t++) {
            const float v = v4_lr_dot_f32(c->hc_norm + (size_t)t * (size_t)H, ar, H);
            c->q_mid[(size_t)t * (size_t)R + r] = v / (1.0f + expf(-v));
        }
    }
}

static void v4_lr_bq_add_task(int tid, int nt, void *p) {
    const V4LrQueryCtx *c = (const V4LrQueryCtx *)p;
    const int H = c->H, R = c->rank, n = c->n;
    const int d0 = (H * tid) / nt;
    const int d1 = (H * (tid + 1)) / nt;
    for (int d = d0; d < d1; d++) {
        const float *bd = c->b_q + (size_t)d * (size_t)R;
        const float bp = c->w_ps[d];
        int t = 0;
#if defined(__aarch64__)
        for (; t + 4 <= n; t += 4) {
            const float *m0 = c->q_mid + (size_t)(t + 0) * (size_t)R;
            const float *m1 = c->q_mid + (size_t)(t + 1) * (size_t)R;
            const float *m2 = c->q_mid + (size_t)(t + 2) * (size_t)R;
            const float *m3 = c->q_mid + (size_t)(t + 3) * (size_t)R;
            float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
            float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
            int i = 0;
            for (; i + 4 <= R; i += 4) {
                float32x4_t wv = vld1q_f32(bd + i);
                a0 = vfmaq_f32(a0, vld1q_f32(m0 + i), wv);
                a1 = vfmaq_f32(a1, vld1q_f32(m1 + i), wv);
                a2 = vfmaq_f32(a2, vld1q_f32(m2 + i), wv);
                a3 = vfmaq_f32(a3, vld1q_f32(m3 + i), wv);
            }
            float v0 = vaddvq_f32(a0), v1 = vaddvq_f32(a1), v2 = vaddvq_f32(a2), v3 = vaddvq_f32(a3);
            for (; i < R; i++) {
                const float w = bd[i];
                v0 += m0[i] * w; v1 += m1[i] * w; v2 += m2[i] * w; v3 += m3[i] * w;
            }
            c->q_out[(size_t)(t + 0) * (size_t)H + d] = v0 + bp;
            c->q_out[(size_t)(t + 1) * (size_t)H + d] = v1 + bp;
            c->q_out[(size_t)(t + 2) * (size_t)H + d] = v2 + bp;
            c->q_out[(size_t)(t + 3) * (size_t)H + d] = v3 + bp;
        }
#endif
        for (; t < n; t++) {
            const float v = v4_lr_dot_f32(c->q_mid + (size_t)t * (size_t)R, bd, R);
            c->q_out[(size_t)t * (size_t)H + d] = v + bp;
        }
    }
}

typedef struct {
    const float  *q_buf;
    const float  *k_loop;
    const float  *rel_bias_site;
    float *const *bank_v;
    float *const *bank_kn;
    float        *out_buf;
    const int    *src_slots;
    const int    *key_ids;
    const int    *rel_ids;
    int           n, H, num_heads, d_h, K, num_rel_slots;
    float         scale;
} V4LrAttnCtx;

static void v4_lr_depth_attn_task(int tid, int nt, void *p) {
    const V4LrAttnCtx *c = (const V4LrAttnCtx *)p;
    const int H = c->H, NH = c->num_heads, dh = c->d_h, K = c->K;
    const int tot = c->n * NH;
    float logits[TRIPI_V4_MOE_LOOPRES_MAX_BANK];
    float alpha[TRIPI_V4_MOE_LOOPRES_MAX_BANK];

    for (int job = tid; job < tot; job += nt) {
        const int t = job / NH;
        const int h = job % NH;
        const size_t th_off = (size_t)t * (size_t)H + (size_t)h * (size_t)dh;
        const size_t h_off  = (size_t)h * (size_t)dh;
        const float *q_th = c->q_buf + th_off;
        const float *b_sh = c->rel_bias_site + (size_t)h * (size_t)c->num_rel_slots;

        float max_l = -1e30f;
        for (int j = 0; j < K; j++) {
            const float *kn = c->bank_kn[c->src_slots[j]] + th_off;
            const float *kl = c->k_loop + (size_t)c->key_ids[j] * (size_t)H + h_off;
            float dot = 0.0f;
            int i = 0;
#if defined(__aarch64__)
            float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
            for (; i + 8 <= dh; i += 8) {
                float32x4_t k0 = vaddq_f32(vld1q_f32(kn + i),     vld1q_f32(kl + i));
                float32x4_t k1 = vaddq_f32(vld1q_f32(kn + i + 4), vld1q_f32(kl + i + 4));
                s0 = vfmaq_f32(s0, vld1q_f32(q_th + i),     k0);
                s1 = vfmaq_f32(s1, vld1q_f32(q_th + i + 4), k1);
            }
            s0 = vaddq_f32(s0, s1);
            for (; i + 4 <= dh; i += 4) {
                s0 = vfmaq_f32(s0, vld1q_f32(q_th + i), vaddq_f32(vld1q_f32(kn + i), vld1q_f32(kl + i)));
            }
            dot = vaddvq_f32(s0);
#endif
            for (; i < dh; i++) dot += q_th[i] * (kn[i] + kl[i]);
            float lg = dot * c->scale + b_sh[c->rel_ids[j]];
            logits[j] = lg;
            if (lg > max_l) max_l = lg;
        }
        float sum_e = 0.0f;
        for (int j = 0; j < K; j++) {
            float e = expf(logits[j] - max_l);
            alpha[j] = e;
            sum_e += e;
        }
        const float inv_s = (sum_e > 0.0f) ? (1.0f / sum_e) : (1.0f / (float)K);
        for (int j = 0; j < K; j++) alpha[j] *= inv_s;

        float *out_th = c->out_buf + th_off;
        {
            const float a0 = alpha[0];
            const float *v0 = c->bank_v[c->src_slots[0]] + th_off;
            int i = 0;
#if defined(__aarch64__)
            const float32x4_t va = vdupq_n_f32(a0);
            for (; i + 16 <= dh; i += 16) {
                float32x4x4_t vv = vld1q_f32_x4(v0 + i);
                vv.val[0] = vmulq_f32(vv.val[0], va);
                vv.val[1] = vmulq_f32(vv.val[1], va);
                vv.val[2] = vmulq_f32(vv.val[2], va);
                vv.val[3] = vmulq_f32(vv.val[3], va);
                vst1q_f32_x4(out_th + i, vv);
            }
            for (; i + 4 <= dh; i += 4) vst1q_f32(out_th + i, vmulq_f32(vld1q_f32(v0 + i), va));
#endif
            for (; i < dh; i++) out_th[i] = a0 * v0[i];
        }
        for (int j = 1; j < K; j++) {
            const float aj = alpha[j];
            const float *vj = c->bank_v[c->src_slots[j]] + th_off;
            int i = 0;
#if defined(__aarch64__)
            const float32x4_t va = vdupq_n_f32(aj);
            for (; i + 16 <= dh; i += 16) {
                float32x4x4_t ao = vld1q_f32_x4(out_th + i);
                float32x4x4_t vv = vld1q_f32_x4(vj + i);
                ao.val[0] = vfmaq_f32(ao.val[0], va, vv.val[0]);
                ao.val[1] = vfmaq_f32(ao.val[1], va, vv.val[1]);
                ao.val[2] = vfmaq_f32(ao.val[2], va, vv.val[2]);
                ao.val[3] = vfmaq_f32(ao.val[3], va, vv.val[3]);
                vst1q_f32_x4(out_th + i, ao);
            }
            for (; i + 4 <= dh; i += 4) {
                vst1q_f32(out_th + i, vfmaq_f32(vld1q_f32(out_th + i), va, vld1q_f32(vj + i)));
            }
#endif
            for (; i < dh; i++) out_th[i] += aj * vj[i];
        }
    }
}

int tripi_v4_moe_loopres_route(TriPiV4Moe *m, int pass_idx, int site_idx, int n) {
    if (!m || !m->active || !m->loopres_active || n <= 0 || n > m->max_pf || n > m->loopres_bank_cap) return -1;
    const TriPiV4LoopResSpec *ls = &m->loopres_spec;
    if (pass_idx < 2 || pass_idx > ls->num_loops || site_idx < 0 || site_idx >= m->loopres_num_sites) return -1;

    const int S = m->loopres_num_sb;
    const int H = m->spec.H;
    const int num_key_ids = m->loopres_num_key_ids;
    const int num_rel_slots = m->loopres_num_rel_slots;
    int src_slots[TRIPI_V4_MOE_LOOPRES_MAX_BANK];
    int key_ids[TRIPI_V4_MOE_LOOPRES_MAX_BANK];
    int rel_ids[TRIPI_V4_MOE_LOOPRES_MAX_BANK];
    int K = 0;

#define V4_ADD_LR_SRC(SLOT, KID, RID) do { \
    int _sl = (SLOT); \
    if (_sl < 0 || _sl >= m->loopres_num_bank || m->loopres_bank_n[_sl] != n || K >= TRIPI_V4_MOE_LOOPRES_MAX_BANK) return -1; \
    int _kid = (KID); if (_kid >= num_key_ids) _kid = num_key_ids - 1; \
    int _rid = (RID); if (_rid >= num_rel_slots) _rid = num_rel_slots - 1; \
    src_slots[K] = _sl; key_ids[K] = _kid; rel_ids[K] = _rid; K++; \
} while (0)

    if (ls->include_prelude) {
        V4_ADD_LR_SRC(0, 0, 0);
    }
    const int r_start = (ls->window == 0) ? 1 : ((pass_idx > ls->window) ? (pass_idx - ls->window) : 1);
    for (int r_prev = r_start; r_prev < pass_idx; r_prev++) {
        const int lag = pass_idx - r_prev;
        if (!ls->granularity_loop) {
            for (int s_prev = 0; s_prev < S; s_prev++) {
                int sl = 1 + (r_prev - 1) * S + s_prev;
                V4_ADD_LR_SRC(sl, sl, 1 + lag * S + s_prev);
            }
        } else {
            int s_prev = S - 1;
            int sl = 1 + (r_prev - 1) * S + s_prev;
            V4_ADD_LR_SRC(sl, sl, 1 + lag * S + s_prev);
        }
    }
    if (site_idx > 0) {
        if (!ls->granularity_loop) {
            const int s_upper = (site_idx >= S) ? S : site_idx;
            for (int s_cur = 0; s_cur < s_upper; s_cur++) {
                int sl = 1 + (pass_idx - 1) * S + s_cur;
                V4_ADD_LR_SRC(sl, sl, 1 + s_cur);
            }
        } else {
            int s_cur = S - 1;
            int sl = 1 + (pass_idx - 1) * S + s_cur;
            V4_ADD_LR_SRC(sl, sl, 1 + s_cur);
        }
    }
#undef V4_ADD_LR_SRC
    if (K <= 0) return -1;

    const int p_idx = (pass_idx - 2 < m->loopres_num_pass_slots - 1) ? (pass_idx - 2) : (m->loopres_num_pass_slots - 1);
    const float *w_ps = ls->w_pseudo + ((size_t)p_idx * (size_t)m->loopres_num_sites + (size_t)site_idx) * (size_t)H;
    const float *h_curr = m->loopres_bank_v[src_slots[K - 1]];

    if (ls->query_rank > 0) {
        V4LrNormCtx nc = { h_curr, ls->norm_query, m->loopres_hc_norm, n, H, m->spec.eps };
        if (n >= 4 && tripi_runtime_get_active_threads(m->rt) > 1) {
            tripi_v4_parallel(m->rt, v4_lr_norm_task, &nc);
        } else {
            v4_lr_norm_task(0, 1, &nc);
        }
        const float *a_q_s = ls->a_q + (size_t)site_idx * (size_t)ls->query_rank * (size_t)H;
        const float *b_q_s = ls->b_q + (size_t)site_idx * (size_t)H * (size_t)ls->query_rank;
        V4LrQueryCtx qc = {
            m->loopres_hc_norm, a_q_s, b_q_s, w_ps, m->loopres_q_mid, m->loopres_q_buf, n, H, ls->query_rank
        };
        tripi_v4_parallel(m->rt, v4_lr_aq_silu_task, &qc);
        tripi_v4_parallel(m->rt, v4_lr_bq_add_task,  &qc);
    } else {
        for (int t = 0; t < n; t++) {
            memcpy(m->loopres_q_buf + (size_t)t * (size_t)H, w_ps, (size_t)H * sizeof(float));
        }
    }

    const int nh = ls->num_heads;
    const int dh = H / nh;
    const float *rel_bias_site = ls->rel_bias + (size_t)site_idx * (size_t)nh * (size_t)num_rel_slots;
    V4LrAttnCtx ac = {
        m->loopres_q_buf, ls->k_loop, rel_bias_site,
        m->loopres_bank_v, m->loopres_bank_kn, m->x_buf,
        src_slots, key_ids, rel_ids,
        n, H, nh, dh, K, num_rel_slots, 1.0f / sqrtf((float)dh)
    };
    tripi_v4_parallel(m->rt, v4_lr_depth_attn_task, &ac);
    return 0;
}
