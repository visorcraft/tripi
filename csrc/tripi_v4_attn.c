/*
 * tripi_v4_attn.c - Explicit-Runtime & Per-Workspace Flash-Decode Attention
 *                   for libtripi_v4.
 *
 * Supports:
 *   - FP16 (TRIPI_KV_F16), Q8_0 (TRIPI_KV_Q8_0), Q4_0 (TRIPI_KV_Q4_0),
 *     Hadamard HAD4 (TRIPI_KV_HAD4), HAD3 (TRIPI_KV_HAD3), and mixed K/V
 *     (including TRIPI_KV_K8V4_HAD: K=Q8_0, V=HAD4).
 *   - 4-query L1-resident tiled online-softmax prefill (M >= 4), single-query
 *     tiled online-softmax, grouped GQA M=1 Flash-Decode (G=2/4/8, splits=1..4),
 *     sliding-window attention (SWA) + permanent kv_sinks, custom block masks
 *     (attn_mode = 0/1/2), strided Q rows (q_stride), physically ring-bounded KV
 *     (kv_ring_cap / kv_ring_sinks), and opt-in paged M=1 decode.
 *
 * ZERO global g_v2_fd_{o,m,l}, ZERO global mutexes, ZERO TLS bindings.
 * Every Flash-Decode split writes exclusively into caller-provided
 * TriPiV4FlashDecodeScratch *fd (from TriPiWorkspace or per-family handle),
 * or an ephemeral per-call scratch if fd == NULL.
 */
#define _GNU_SOURCE

#include "tripi_v4_kernels.h"
#include "tripi_kv_hadamard.h"

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#define TRIPI_V4_F22_TILE TRIPI_V4_FD_TILE
_Static_assert(TRIPI_V4_F22_TILE == TRIPI_V4_ATTN_TILE,
               "M=1 GQA tile must match fast-path attention tile");

static inline int v4_attn_kv_min_pos(const TriPiV4AttnParams *c) {
    return (c && c->kv_min_pos > 0) ? c->kv_min_pos : 0;
}

static inline int v4_attn_clamp_start(int t0, int kv_min) {
    return (t0 < kv_min) ? kv_min : t0;
}

static inline int v4_attn_clamp_sinks(int sinks, int kv_min) {
    if (sinks <= 0) return 0;
    if (kv_min >= sinks) return 0;
    return sinks;
}

/* ============================================================================
 * 1. Flash-Decode Split-K Merge Helper (Explicit Scratch)
 * ============================================================================ */

void tripi_v4_fd_merge_heads(
    const TriPiV4FlashDecodeScratch *fd,
    float *out_all, int NH, int HD, int splits
) {
    if (!fd || !fd->o || !fd->m || !fd->l || !out_all || NH <= 0 || HD <= 0 || splits <= 0) return;
    for (int h = 0; h < NH; h++) {
        float m_all = -1e30f;
        for (int sp = 0; sp < splits; sp++) {
            const size_t idx = (size_t)sp * (size_t)NH + (size_t)h;
            if (fd->l[idx] > 0.0f && fd->m[idx] > m_all) {
                m_all = fd->m[idx];
            }
        }
        float *oh = out_all + (size_t)h * (size_t)HD;
        memset(oh, 0, (size_t)HD * sizeof(float));
        float l_all = 0.0f;
        for (int sp = 0; sp < splits; sp++) {
            const size_t idx = (size_t)sp * (size_t)NH + (size_t)h;
            float ls = fd->l[idx];
            if (ls <= 0.0f) continue;
            float alpha = expf(fd->m[idx] - m_all);
            l_all += alpha * ls;
            const float *os = fd->o + idx * (size_t)HD;
            int d = 0;
#if defined(__aarch64__)
            float32x4_t va = vdupq_n_f32(alpha);
            for (; d + 4 <= HD; d += 4) {
                vst1q_f32(oh + d, vfmaq_f32(vld1q_f32(oh + d), vld1q_f32(os + d), va));
            }
#endif
            for (; d < HD; d++) oh[d] += os[d] * alpha;
        }
        if (l_all > 0.0f) v4_scale_f32_vec(oh, 1.0f / l_all, HD);
    }
}

/* Softmax exp tile update helper (exact NEON + portable C11 parity). */
static inline float v4_attn_exp_tile(float *scores, int tlen, float new_m) {
    float tsum = 0.0f;
    int i = 0;
#if defined(__aarch64__)
    const float32x4_t vzero = vdupq_n_f32(0.0f);
    const float32x4_t vneg_lim = vdupq_n_f32(-1e29f);
    const float32x4_t vmx = vdupq_n_f32(new_m);
    float32x4_t vsum = vzero;
    for (; i + 4 <= tlen; i += 4) {
        float32x4_t vs = vld1q_f32(scores + i);
        uint32x4_t vm = vcgtq_f32(vs, vneg_lim);
        float32x4_t e = vbslq_f32(vm, tripi_fast_exp_f32x4(vsubq_f32(vs, vmx)), vzero);
        vst1q_f32(scores + i, e);
        vsum = vaddq_f32(vsum, e);
    }
    tsum = vaddvq_f32(vsum);
#endif
    for (; i < tlen; i++) {
        float e = (scores[i] > -1e29f) ? expf(scores[i] - new_m) : 0.0f;
        scores[i] = e;
        tsum += e;
    }
    return tsum;
}

/* ============================================================================
 * 2. Fast-Path Homogeneous FP16 / Q8_0 Attention Kernels
 * ============================================================================ */

static inline void v4_attn_single_query_fast(
    const TriPiV4AttnParams *c, int t, int h, float scores[TRIPI_V4_ATTN_TILE]
) {
    const int NH = c->NH, NKV = c->NKV, HD = c->HD, M = c->M;
    const int gqa = NH / NKV;
    const int kv_type = c->kv_type;
    const int ring_cap = c->kv_ring_cap;
    const int ring_sinks = c->kv_ring_sinks;
    const size_t kv_hb = v4_kv_head_bytes(HD, kv_type);
    const size_t kv_rb = (size_t)NKV * kv_hb;
    const uint8_t *k_base = (const uint8_t *)c->k_cache;
    const uint8_t *v_base = (const uint8_t *)c->v_cache;
    const size_t q_row_stride = c->q_stride ? (size_t)c->q_stride : (size_t)NH * (size_t)HD;
    const float scale = c->scale;
    const int kvh = h / gqa;
    const int amode = c->attn_mode;
    const int qpos = amode ? (c->pos0 + M - 1) : (c->pos0 + t);
    const int kv_min = v4_attn_kv_min_pos(c);
    int sinks = (c->swa_window > 0 && c->kv_sinks > 0 && c->kv_sinks < c->swa_window &&
                 (qpos + 1) > c->swa_window) ? c->kv_sinks : 0;
    int t0 = (c->swa_window > 0 && qpos + 1 > c->swa_window)
             ? (qpos + 1 - (c->swa_window - sinks)) : 0;
    sinks = v4_attn_clamp_sinks(sinks, kv_min);
    t0 = v4_attn_clamp_start(t0, kv_min);
    const uint8_t *bmt = (amode == 2 && c->block_mask)
                         ? (c->block_mask + (size_t)t * (size_t)c->bm_stride) : NULL;
    const float *qh = c->q_all + (size_t)t * q_row_stride + (size_t)h * (size_t)HD;
    float *oh = c->out_all + ((size_t)t * (size_t)NH + (size_t)h) * (size_t)HD;
    memset(oh, 0, (size_t)HD * sizeof(float));

    int seg_beg[2], seg_end[2], n_seg = 0;
    if (sinks > 0) { seg_beg[n_seg] = 0; seg_end[n_seg] = sinks; n_seg++; }
    if (t0 <= qpos) { seg_beg[n_seg] = t0; seg_end[n_seg] = qpos + 1; n_seg++; }

    float m_run = -1e30f;
    float l_run = 0.0f;

    for (int seg = 0; seg < n_seg; seg++) {
        for (int kb = seg_beg[seg]; kb < seg_end[seg]; kb += TRIPI_V4_ATTN_TILE) {
            const int ke = (kb + TRIPI_V4_ATTN_TILE < seg_end[seg])
                           ? (kb + TRIPI_V4_ATTN_TILE) : seg_end[seg];
            const int tlen = ke - kb;
            float tmx = -1e30f;
            for (int i = 0; i < tlen; i++) {
                const int kpos = kb + i;
                if (kpos < kv_min || (bmt && kpos >= c->pos0 && !bmt[kpos - c->pos0])) {
                    scores[i] = -1e30f;
                    continue;
                }
                const int pk = v4_kv_phys_pos(kpos, ring_cap, ring_sinks);
                const uint8_t *kh_raw = k_base + (size_t)pk * kv_rb + (size_t)kvh * kv_hb;
                float s = (kv_type == TRIPI_KV_F16)
                    ? (v4_dot_f32_f16(qh, (const uint16_t *)kh_raw, HD) * scale)
                    : (v4_dot_f32_q8_0(qh, kh_raw, HD) * scale);
                scores[i] = s;
                if (s > tmx) tmx = s;
            }
            if (tmx <= -1e29f) continue;
            const float new_m = (tmx > m_run) ? tmx : m_run;
            if (l_run > 0.0f && new_m > m_run) {
                const float alpha = expf(m_run - new_m);
                l_run *= alpha;
                v4_scale_f32_vec(oh, alpha, HD);
            }
            float tsum = v4_attn_exp_tile(scores, tlen, new_m);
            m_run = new_m;
            l_run += tsum;

            for (int i2 = 0; i2 < tlen; i2++) {
                float w = scores[i2];
                if (w < 1e-12f) continue;
                const int pk = v4_kv_phys_pos(kb + i2, ring_cap, ring_sinks);
                const uint8_t *vh_raw = v_base + (size_t)pk * kv_rb + (size_t)kvh * kv_hb;
                if (kv_type == TRIPI_KV_F16) v4_axpy_f32_f16(oh, (const uint16_t *)vh_raw, w, HD);
                else                         v4_axpy_f32_q8_0(oh, vh_raw, w, HD);
            }
        }
    }
    const float inv = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
    v4_scale_f32_vec(oh, inv, HD);
}

static void v4_attn_fast_task(int tid, int nt, void *p) {
    const TriPiV4AttnParams *c = (const TriPiV4AttnParams *)p;
    const int NH = c->NH, NKV = c->NKV, HD = c->HD, M = c->M;
    const int gqa = NH / NKV;
    const int kv_type = c->kv_type;
    const int ring_cap = c->kv_ring_cap;
    const int ring_sinks = c->kv_ring_sinks;
    const size_t kv_hb = v4_kv_head_bytes(HD, kv_type);
    const size_t kv_rb = (size_t)NKV * kv_hb;
    const uint8_t *k_base = (const uint8_t *)c->k_cache;
    const uint8_t *v_base = (const uint8_t *)c->v_cache;
    const size_t q_row_stride = c->q_stride ? (size_t)c->q_stride : (size_t)NH * (size_t)HD;
    const float scale = c->scale;

    if (M >= 4) {
        const int n_qblk = (M + 3) / 4;
        const int total_jobs = n_qblk * NH;
        float sc0[TRIPI_V4_ATTN_TILE] __attribute__((aligned(64)));
        float sc1[TRIPI_V4_ATTN_TILE] __attribute__((aligned(64)));
        float sc2[TRIPI_V4_ATTN_TILE] __attribute__((aligned(64)));
        float sc3[TRIPI_V4_ATTN_TILE] __attribute__((aligned(64)));
        float *scs[4] = { sc0, sc1, sc2, sc3 };

        for (int job = tid; job < total_jobs; job += nt) {
            const int qb = job / NH;
            const int h  = job % NH;
            const int kvh = h / gqa;
            const int t_start = qb * 4;
            const int tc = (M - t_start < 4) ? (M - t_start) : 4;
            const int amode = c->attn_mode;
            const int qpos_last = amode ? (c->pos0 + M - 1) : (c->pos0 + t_start + tc - 1);
            const int kv_min = v4_attn_kv_min_pos(c);

            int qpos_a[4] = { -1, -1, -1, -1 };
            int sinks_a[4] = { 0, 0, 0, 0 };
            int rect0_a[4] = { 0, 0, 0, 0 };
            int max_sinks = 0;
            int min_rect0 = qpos_last + 1;
            for (int q = 0; q < tc; q++) {
                const int qp = amode ? qpos_last : (c->pos0 + t_start + q);
                int sk = (c->swa_window > 0 && c->kv_sinks > 0 && c->kv_sinks < c->swa_window &&
                          (qp + 1) > c->swa_window) ? c->kv_sinks : 0;
                int rt0 = (c->swa_window > 0 && (qp + 1) > c->swa_window)
                          ? (qp + 1 - (c->swa_window - sk)) : 0;
                sk = v4_attn_clamp_sinks(sk, kv_min);
                rt0 = v4_attn_clamp_start(rt0, kv_min);
                qpos_a[q]  = qp;
                sinks_a[q] = sk;
                rect0_a[q] = rt0;
                if (sk > max_sinks) max_sinks = sk;
                if (rt0 < min_rect0) min_rect0 = rt0;
            }
            int swa_diverge = 0;
            for (int q = 1; q < tc; q++) {
                if (rect0_a[q] != rect0_a[0] || sinks_a[q] != sinks_a[0]) { swa_diverge = 1; break; }
            }
            if (swa_diverge) {
                for (int q = 0; q < tc; q++) v4_attn_single_query_fast(c, t_start + q, h, sc0);
                continue;
            }
            const uint8_t *bm0 = (amode == 2 && c->block_mask) ? (c->block_mask + (size_t)(t_start + 0) * (size_t)c->bm_stride) : NULL;
            const uint8_t *bm1 = (bm0 && tc > 1) ? (c->block_mask + (size_t)(t_start + 1) * (size_t)c->bm_stride) : NULL;
            const uint8_t *bm2 = (bm0 && tc > 2) ? (c->block_mask + (size_t)(t_start + 2) * (size_t)c->bm_stride) : NULL;
            const uint8_t *bm3 = (bm0 && tc > 3) ? (c->block_mask + (size_t)(t_start + 3) * (size_t)c->bm_stride) : NULL;

            int seg_beg[2], seg_end[2], n_seg = 0;
            if (max_sinks > 0 && min_rect0 > 0) {
                int s_end = (max_sinks < min_rect0) ? max_sinks : min_rect0;
                if (s_end > 0) { seg_beg[n_seg] = 0; seg_end[n_seg] = s_end; n_seg++; }
            }
            if (min_rect0 <= qpos_last) {
                seg_beg[n_seg] = min_rect0;
                seg_end[n_seg] = qpos_last + 1;
                n_seg++;
            }

            const float *q0 = c->q_all + (size_t)(t_start + 0) * q_row_stride + (size_t)h * (size_t)HD;
            const float *q1 = (tc > 1) ? (c->q_all + (size_t)(t_start + 1) * q_row_stride + (size_t)h * (size_t)HD) : q0;
            const float *q2 = (tc > 2) ? (c->q_all + (size_t)(t_start + 2) * q_row_stride + (size_t)h * (size_t)HD) : q0;
            const float *q3 = (tc > 3) ? (c->q_all + (size_t)(t_start + 3) * q_row_stride + (size_t)h * (size_t)HD) : q0;

            float *o0 = c->out_all + ((size_t)(t_start + 0) * (size_t)NH + (size_t)h) * (size_t)HD;
            float *o1 = (tc > 1) ? (c->out_all + ((size_t)(t_start + 1) * (size_t)NH + (size_t)h) * (size_t)HD) : NULL;
            float *o2 = (tc > 2) ? (c->out_all + ((size_t)(t_start + 2) * (size_t)NH + (size_t)h) * (size_t)HD) : NULL;
            float *o3 = (tc > 3) ? (c->out_all + ((size_t)(t_start + 3) * (size_t)NH + (size_t)h) * (size_t)HD) : NULL;
            float *os[4] = { o0, o1, o2, o3 };
            for (int q = 0; q < tc; q++) memset(os[q], 0, (size_t)HD * sizeof(float));

            float m_run[4] = { -1e30f, -1e30f, -1e30f, -1e30f };
            float l_run[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

            for (int seg = 0; seg < n_seg; seg++) {
                for (int kb = seg_beg[seg]; kb < seg_end[seg]; kb += TRIPI_V4_ATTN_TILE) {
                    const int ke = (kb + TRIPI_V4_ATTN_TILE < seg_end[seg])
                                   ? (kb + TRIPI_V4_ATTN_TILE) : seg_end[seg];
                    const int tlen = ke - kb;
                    float tmx0 = -1e30f, tmx1 = -1e30f, tmx2 = -1e30f, tmx3 = -1e30f;

                    for (int i = 0; i < tlen; i++) {
                        const int kpos = kb + i;
                        const int pk = v4_kv_phys_pos(kpos, ring_cap, ring_sinks);
                        const uint8_t *kh_raw = k_base + (size_t)pk * kv_rb + (size_t)kvh * kv_hb;
                        float d0, d1, d2, d3;
                        if (kv_type == TRIPI_KV_F16) {
#if defined(__aarch64__)
                            const __fp16 *kh = (const __fp16 *)kh_raw;
                            float32x4_t a0l = vdupq_n_f32(0), a0u = vdupq_n_f32(0);
                            float32x4_t a1l = vdupq_n_f32(0), a1u = vdupq_n_f32(0);
                            float32x4_t a2l = vdupq_n_f32(0), a2u = vdupq_n_f32(0);
                            float32x4_t a3l = vdupq_n_f32(0), a3u = vdupq_n_f32(0);
                            for (int d = 0; d < HD; d += 8) {
                                float16x8_t kh8 = vld1q_f16(kh + d);
                                float32x4_t kl = vcvt_f32_f16(vget_low_f16(kh8));
                                float32x4_t ku = vcvt_f32_f16(vget_high_f16(kh8));
                                a0l = vfmaq_f32(a0l, vld1q_f32(q0 + d), kl); a0u = vfmaq_f32(a0u, vld1q_f32(q0 + d + 4), ku);
                                a1l = vfmaq_f32(a1l, vld1q_f32(q1 + d), kl); a1u = vfmaq_f32(a1u, vld1q_f32(q1 + d + 4), ku);
                                a2l = vfmaq_f32(a2l, vld1q_f32(q2 + d), kl); a2u = vfmaq_f32(a2u, vld1q_f32(q2 + d + 4), ku);
                                a3l = vfmaq_f32(a3l, vld1q_f32(q3 + d), kl); a3u = vfmaq_f32(a3u, vld1q_f32(q3 + d + 4), ku);
                            }
                            d0 = vaddvq_f32(vaddq_f32(a0l, a0u));
                            d1 = vaddvq_f32(vaddq_f32(a1l, a1u));
                            d2 = vaddvq_f32(vaddq_f32(a2l, a2u));
                            d3 = vaddvq_f32(vaddq_f32(a3l, a3u));
#else
                            const uint16_t *kh = (const uint16_t *)kh_raw;
                            d0 = d1 = d2 = d3 = 0.0f;
                            for (int d = 0; d < HD; d++) {
                                float kv = tripi_fp16_to_f32(kh[d]);
                                d0 += q0[d] * kv;
                                d1 += q1[d] * kv;
                                d2 += q2[d] * kv;
                                d3 += q3[d] * kv;
                            }
#endif
                        } else {
                            float ds[4];
                            v4_dot4_f32_q8_0(q0, q1, q2, q3, kh_raw, HD, ds);
                            d0 = ds[0]; d1 = ds[1]; d2 = ds[2]; d3 = ds[3];
                        }
                        int v0, v1, v2, v3;
                        if (amode == 2 && kpos >= c->pos0) {
                            const int kj = kpos - c->pos0;
                            v0 = (kpos >= kv_min) && (bm0 != NULL) && (bm0[kj] != 0);
                            v1 = (tc > 1) && (kpos >= kv_min) && (bm1 != NULL) && (bm1[kj] != 0);
                            v2 = (tc > 2) && (kpos >= kv_min) && (bm2 != NULL) && (bm2[kj] != 0);
                            v3 = (tc > 3) && (kpos >= kv_min) && (bm3 != NULL) && (bm3[kj] != 0);
                        } else {
                            v0 = (kpos >= kv_min) && (kpos <= qpos_a[0]) && (kpos < sinks_a[0] || kpos >= rect0_a[0]);
                            v1 = (tc > 1) && (kpos >= kv_min) && (kpos <= qpos_a[1]) && (kpos < sinks_a[1] || kpos >= rect0_a[1]);
                            v2 = (tc > 2) && (kpos >= kv_min) && (kpos <= qpos_a[2]) && (kpos < sinks_a[2] || kpos >= rect0_a[2]);
                            v3 = (tc > 3) && (kpos >= kv_min) && (kpos <= qpos_a[3]) && (kpos < sinks_a[3] || kpos >= rect0_a[3]);
                        }
                        float s0 = v0 ? (d0 * scale) : -1e30f;
                        float s1 = v1 ? (d1 * scale) : -1e30f;
                        float s2 = v2 ? (d2 * scale) : -1e30f;
                        float s3 = v3 ? (d3 * scale) : -1e30f;
                        sc0[i] = s0; sc1[i] = s1; sc2[i] = s2; sc3[i] = s3;
                        if (s0 > tmx0) tmx0 = s0;
                        if (s1 > tmx1) tmx1 = s1;
                        if (s2 > tmx2) tmx2 = s2;
                        if (s3 > tmx3) tmx3 = s3;
                    }

                    float tmxs[4] = { tmx0, tmx1, tmx2, tmx3 };
                    for (int q = 0; q < tc; q++) {
                        float *sc = scs[q];
                        const int q_tlen = (!amode && qpos_a[q] + 1 < ke) ? (qpos_a[q] + 1 - kb) : tlen;
                        if (q_tlen <= 0 || tmxs[q] <= -1e29f) {
                            memset(sc, 0, (size_t)tlen * sizeof(float));
                            continue;
                        }
                        const float new_m = (tmxs[q] > m_run[q]) ? tmxs[q] : m_run[q];
                        if (l_run[q] > 0.0f && new_m > m_run[q]) {
                            const float alpha = expf(m_run[q] - new_m);
                            l_run[q] *= alpha;
                            v4_scale_f32_vec(os[q], alpha, HD);
                        }
                        float tsum = v4_attn_exp_tile(sc, q_tlen, new_m);
                        if (q_tlen < tlen) {
                            memset(sc + q_tlen, 0, (size_t)(tlen - q_tlen) * sizeof(float));
                        }
                        m_run[q] = new_m;
                        l_run[q] += tsum;
                    }

                    for (int i = 0; i < tlen; i++) {
                        const float w0 = sc0[i], w1 = (tc > 1) ? sc1[i] : 0.0f;
                        const float w2 = (tc > 2) ? sc2[i] : 0.0f, w3 = (tc > 3) ? sc3[i] : 0.0f;
                        const int use0 = (w0 >= 1e-12f);
                        const int use1 = (o1 != NULL && w1 >= 1e-12f);
                        const int use2 = (o2 != NULL && w2 >= 1e-12f);
                        const int use3 = (o3 != NULL && w3 >= 1e-12f);
                        if (!use0 && !use1 && !use2 && !use3) continue;
                        const int pk = v4_kv_phys_pos(kb + i, ring_cap, ring_sinks);
                        const uint8_t *vh_raw = v_base + (size_t)pk * kv_rb + (size_t)kvh * kv_hb;
                        if (kv_type == TRIPI_KV_F16) {
#if defined(__aarch64__)
                            const __fp16 *vh = (const __fp16 *)vh_raw;
                            float32x4_t vw0 = vdupq_n_f32(w0), vw1 = vdupq_n_f32(w1),
                                        vw2 = vdupq_n_f32(w2), vw3 = vdupq_n_f32(w3);
                            for (int d = 0; d < HD; d += 8) {
                                float16x8_t vh8 = vld1q_f16(vh + d);
                                float32x4_t vl = vcvt_f32_f16(vget_low_f16(vh8));
                                float32x4_t vu = vcvt_f32_f16(vget_high_f16(vh8));
                                if (use0) { vst1q_f32(o0 + d, vfmaq_f32(vld1q_f32(o0 + d), vl, vw0)); vst1q_f32(o0 + d + 4, vfmaq_f32(vld1q_f32(o0 + d + 4), vu, vw0)); }
                                if (use1) { vst1q_f32(o1 + d, vfmaq_f32(vld1q_f32(o1 + d), vl, vw1)); vst1q_f32(o1 + d + 4, vfmaq_f32(vld1q_f32(o1 + d + 4), vu, vw1)); }
                                if (use2) { vst1q_f32(o2 + d, vfmaq_f32(vld1q_f32(o2 + d), vl, vw2)); vst1q_f32(o2 + d + 4, vfmaq_f32(vld1q_f32(o2 + d + 4), vu, vw2)); }
                                if (use3) { vst1q_f32(o3 + d, vfmaq_f32(vld1q_f32(o3 + d), vl, vw3)); vst1q_f32(o3 + d + 4, vfmaq_f32(vld1q_f32(o3 + d + 4), vu, vw3)); }
                            }
#else
                            const uint16_t *vh = (const uint16_t *)vh_raw;
                            for (int d = 0; d < HD; d++) {
                                float vv = tripi_fp16_to_f32(vh[d]);
                                if (use0) o0[d] += w0 * vv;
                                if (use1) o1[d] += w1 * vv;
                                if (use2) o2[d] += w2 * vv;
                                if (use3) o3[d] += w3 * vv;
                            }
#endif
                        } else {
                            float *os8[8] = { o0, o1, o2, o3, NULL, NULL, NULL, NULL };
                            float  ws8[8] = {
                                use0 ? w0 : 0.0f, use1 ? w1 : 0.0f,
                                use2 ? w2 : 0.0f, use3 ? w3 : 0.0f,
                                0.0f, 0.0f, 0.0f, 0.0f
                            };
                            v4_axpyG_f32_q8_0(os8, ws8, tc, vh_raw, HD);
                        }
                    }
                }
            }

            for (int q = 0; q < tc; q++) {
                const float inv = (l_run[q] > 0.0f) ? (1.0f / l_run[q]) : 0.0f;
                v4_scale_f32_vec(os[q], inv, HD);
            }
        }
        return;
    }

    const int total_jobs = M * NH;
    float scores[TRIPI_V4_ATTN_TILE] __attribute__((aligned(64)));
    for (int job = tid; job < total_jobs; job += nt) {
        const int t = job / NH;
        const int h = job % NH;
        v4_attn_single_query_fast(c, t, h, scores);
    }
}

typedef struct {
    const TriPiV4AttnParams     *ac;
    TriPiV4FlashDecodeScratch   *fd;
    int                          G;
    int                          splits;
    int                          seg_beg[2];
    int                          seg_end[2];
    int                          n_seg;
    int                          total_kv;
} TriPiV4AttnM1GqaCtx;

static inline int v4_seg_kpos(const TriPiV4AttnM1GqaCtx *gc, int idx) {
    int len0 = gc->seg_end[0] - gc->seg_beg[0];
    if (idx < len0) return gc->seg_beg[0] + idx;
    return gc->seg_beg[1] + (idx - len0);
}

static void v4_attn_m1_gqa_task(int tid, int nt, void *p) {
    const TriPiV4AttnM1GqaCtx *gc = (const TriPiV4AttnM1GqaCtx *)p;
    const TriPiV4AttnParams *c = gc->ac;
    TriPiV4FlashDecodeScratch *fd = gc->fd;
    const int NH = c->NH, NKV = c->NKV, HD = c->HD, gqa = NH / NKV;
    const int G = gc->G, splits = gc->splits, total_kv = gc->total_kv;
    const int kv_type = c->kv_type;
    const int ring_cap = c->kv_ring_cap, ring_sinks = c->kv_ring_sinks;
    const size_t kv_hb = v4_kv_head_bytes(HD, kv_type);
    const size_t kv_rb = (size_t)NKV * kv_hb;
    const uint8_t *k_base = (const uint8_t *)c->k_cache;
    const uint8_t *v_base = (const uint8_t *)c->v_cache;
    const float scale = c->scale;
    const int n_groups = NH / G;
    const int total_jobs = n_groups * splits;
    float scores[8][TRIPI_V4_F22_TILE] __attribute__((aligned(64)));

    for (int job = tid; job < total_jobs; job += nt) {
        const int grp = job / splits;
        const int sp  = job % splits;
        const int h0  = grp * G;
        const int kvh = h0 / gqa;
        const int kv_lo = (total_kv * sp) / splits;
        const int kv_hi = (total_kv * (sp + 1)) / splits;

        const float *qs[8];
        float *os[8];
        float m_run[8], l_run[8];
        for (int g = 0; g < G; g++) {
            int h = h0 + g;
            qs[g] = c->q_all + (size_t)h * (size_t)HD;
            os[g] = (splits == 1)
                    ? (c->out_all + (size_t)h * (size_t)HD)
                    : (fd->o + ((size_t)sp * (size_t)NH + (size_t)h) * (size_t)HD);
            memset(os[g], 0, (size_t)HD * sizeof(float));
            m_run[g] = -1e30f;
            l_run[g] = 0.0f;
        }
        if (kv_lo >= kv_hi) {
            if (splits > 1) {
                for (int g = 0; g < G; g++) {
                    const size_t idx = (size_t)sp * (size_t)NH + (size_t)(h0 + g);
                    fd->m[idx] = -1e30f;
                    fd->l[idx] = 0.0f;
                }
            }
            continue;
        }
        for (int kb = kv_lo; kb < kv_hi; kb += TRIPI_V4_F22_TILE) {
            const int ke = (kb + TRIPI_V4_F22_TILE < kv_hi) ? (kb + TRIPI_V4_F22_TILE) : kv_hi;
            const int tlen = ke - kb;
            float tmx[8];
            for (int g = 0; g < G; g++) tmx[g] = -1e30f;
            for (int i = 0; i < tlen; i++) {
                const int kpos = v4_seg_kpos(gc, kb + i);
                if (kpos < v4_attn_kv_min_pos(c)) {
                    for (int g = 0; g < G; g++) scores[g][i] = -1e30f;
                    continue;
                }
                const int pk = v4_kv_phys_pos(kpos, ring_cap, ring_sinks);
                const uint8_t *kh_raw = k_base + (size_t)pk * kv_rb + (size_t)kvh * kv_hb;
                float ds[8];
                if (kv_type == TRIPI_KV_Q8_0) {
                    if (G == 4)      v4_dot4_f32_q8_0(qs[0], qs[1], qs[2], qs[3], kh_raw, HD, ds);
                    else if (G == 2) v4_dot2_f32_q8_0(qs[0], qs[1], kh_raw, HD, ds);
                    else             v4_dot8_f32_q8_0(qs, kh_raw, HD, ds);
                } else {
                    v4_dotG_f32_f16(qs, G, (const uint16_t *)kh_raw, HD, ds);
                }
                for (int g = 0; g < G; g++) {
                    float s = ds[g] * scale;
                    scores[g][i] = s;
                    if (s > tmx[g]) tmx[g] = s;
                }
            }
            for (int g = 0; g < G; g++) {
                if (tmx[g] <= -1e29f) continue;
                const float new_m = (tmx[g] > m_run[g]) ? tmx[g] : m_run[g];
                if (l_run[g] > 0.0f && new_m > m_run[g]) {
                    const float alpha = expf(m_run[g] - new_m);
                    l_run[g] *= alpha;
                    v4_scale_f32_vec(os[g], alpha, HD);
                }
                float tsum = v4_attn_exp_tile(scores[g], tlen, new_m);
                m_run[g] = new_m;
                l_run[g] += tsum;
            }
            for (int i2 = 0; i2 < tlen; i2++) {
                float ws[8];
                int any_active = 0;
                for (int g = 0; g < G; g++) {
                    ws[g] = scores[g][i2];
                    if (ws[g] >= 1e-12f) any_active = 1;
                }
                if (!any_active) continue;
                const int kpos = v4_seg_kpos(gc, kb + i2);
                const int pk = v4_kv_phys_pos(kpos, ring_cap, ring_sinks);
                const uint8_t *vh_raw = v_base + (size_t)pk * kv_rb + (size_t)kvh * kv_hb;
                if (kv_type == TRIPI_KV_Q8_0) v4_axpyG_f32_q8_0(os, ws, G, vh_raw, HD);
                else                          v4_axpyG_f32_f16(os, ws, G, (const uint16_t *)vh_raw, HD);
            }
        }
        if (splits == 1) {
            for (int g = 0; g < G; g++) {
                const float inv = (l_run[g] > 0.0f) ? (1.0f / l_run[g]) : 0.0f;
                v4_scale_f32_vec(os[g], inv, HD);
            }
        } else {
            for (int g = 0; g < G; g++) {
                const size_t idx = (size_t)sp * (size_t)NH + (size_t)(h0 + g);
                fd->m[idx] = m_run[g];
                fd->l[idx] = l_run[g];
            }
        }
    }
}

/* ============================================================================
 * 3. General Quantized / Hadamard / Mixed-K/V Attention (Q4_0, HAD4, HAD3, K8V4_HAD)
 * ============================================================================ */

typedef struct {
    const TriPiV4AttnParams   *ac;
    TriPiV4FlashDecodeScratch *fd;
    TriPiKvFormat              k_fmt;
    TriPiKvFormat              v_fmt;
    size_t                     k_hb;
    size_t                     v_hb;
    int                        splits;
    int                        seg_beg[2];
    int                        seg_end[2];
    int                        n_seg;
    int                        total_kv;
    _Atomic int                err;
} TriPiV4AttnGenCtx;

static inline int v4_gen_is_had(TriPiKvFormat fmt) {
    return (fmt == TRIPI_KV_HAD4 || fmt == TRIPI_KV_HAD3);
}

static void v4_attn_general_task(int tid, int nt, void *p) {
    TriPiV4AttnGenCtx *gc = (TriPiV4AttnGenCtx *)p;
    const TriPiV4AttnParams *c = gc->ac;
    const int NH = c->NH, NKV = c->NKV, HD = c->HD, M = c->M;
    const int gqa = NH / NKV;
    const int ring_cap = c->kv_ring_cap, ring_sinks = c->kv_ring_sinks;
    const size_t k_hb = gc->k_hb, v_hb = gc->v_hb;
    const size_t k_rb = (size_t)NKV * k_hb;
    const size_t v_rb = (size_t)NKV * v_hb;
    const uint8_t *k_base = (const uint8_t *)c->k_cache;
    const uint8_t *v_base = (const uint8_t *)c->v_cache;
    const size_t q_row_stride = c->q_stride ? (size_t)c->q_stride : (size_t)NH * (size_t)HD;
    const float scale = c->scale;
    const int k_had = v4_gen_is_had(gc->k_fmt);
    const int v_had = v4_gen_is_had(gc->v_fmt);

    float q_stk[256] __attribute__((aligned(64)));
    float *q_heap = NULL;
    float *q_rot = NULL;
    if (k_had) {
        if (HD <= 256) {
            q_rot = q_stk;
        } else {
            q_heap = (float *)malloc((size_t)HD * sizeof(float));
            if (!q_heap) {
                atomic_store_explicit(&gc->err, -2, memory_order_relaxed);
                return;
            }
            q_rot = q_heap;
        }
    }

    float scores[TRIPI_V4_ATTN_TILE] __attribute__((aligned(64)));
    const int total_jobs = M * NH;
    for (int job = tid; job < total_jobs; job += nt) {
        const int t = job / NH;
        const int h = job % NH;
        const int kvh = h / gqa;
        const int amode = c->attn_mode;
        const int qpos = amode ? (c->pos0 + M - 1) : (c->pos0 + t);
        const int kv_min = v4_attn_kv_min_pos(c);
        int sinks = (c->swa_window > 0 && c->kv_sinks > 0 && c->kv_sinks < c->swa_window &&
                     (qpos + 1) > c->swa_window) ? c->kv_sinks : 0;
        int t0 = (c->swa_window > 0 && qpos + 1 > c->swa_window)
                 ? (qpos + 1 - (c->swa_window - sinks)) : 0;
        sinks = v4_attn_clamp_sinks(sinks, kv_min);
        t0 = v4_attn_clamp_start(t0, kv_min);
        const uint8_t *bmt = (amode == 2 && c->block_mask)
                             ? (c->block_mask + (size_t)t * (size_t)c->bm_stride) : NULL;
        const float *qh = c->q_all + (size_t)t * q_row_stride + (size_t)h * (size_t)HD;
        const float *q_use = qh;
        if (k_had) {
            memcpy(q_rot, qh, (size_t)HD * sizeof(float));
            tripi_kv_had_rot_fwd(q_rot, HD);
            q_use = q_rot;
        }

        float *oh = c->out_all + ((size_t)t * (size_t)NH + (size_t)h) * (size_t)HD;
        memset(oh, 0, (size_t)HD * sizeof(float));

        int seg_beg[2], seg_end[2], n_seg = 0;
        if (sinks > 0) { seg_beg[n_seg] = 0; seg_end[n_seg] = sinks; n_seg++; }
        if (t0 <= qpos) { seg_beg[n_seg] = t0; seg_end[n_seg] = qpos + 1; n_seg++; }

        float m_run = -1e30f;
        float l_run = 0.0f;

        for (int seg = 0; seg < n_seg; seg++) {
            for (int kb = seg_beg[seg]; kb < seg_end[seg]; kb += TRIPI_V4_ATTN_TILE) {
                const int ke = (kb + TRIPI_V4_ATTN_TILE < seg_end[seg])
                               ? (kb + TRIPI_V4_ATTN_TILE) : seg_end[seg];
                const int tlen = ke - kb;
                float tmx = -1e30f;
                for (int i = 0; i < tlen; i++) {
                    const int kpos = kb + i;
                    if (kpos < kv_min || (bmt && kpos >= c->pos0 && !bmt[kpos - c->pos0])) {
                        scores[i] = -1e30f;
                        continue;
                    }
                    const int pk = v4_kv_phys_pos(kpos, ring_cap, ring_sinks);
                    const uint8_t *kh_raw = k_base + (size_t)pk * k_rb + (size_t)kvh * k_hb;
                    float s = tripi_kv_had_dot_q_k(q_use, kh_raw, HD, gc->k_fmt) * scale;
                    scores[i] = s;
                    if (s > tmx) tmx = s;
                }
                if (tmx <= -1e29f) continue;
                const float new_m = (tmx > m_run) ? tmx : m_run;
                if (l_run > 0.0f && new_m > m_run) {
                    const float alpha = expf(m_run - new_m);
                    l_run *= alpha;
                    v4_scale_f32_vec(oh, alpha, HD);
                }
                float tsum = v4_attn_exp_tile(scores, tlen, new_m);
                m_run = new_m;
                l_run += tsum;

                for (int i2 = 0; i2 < tlen; i2++) {
                    float w = scores[i2];
                    if (w < 1e-12f) continue;
                    const int pk = v4_kv_phys_pos(kb + i2, ring_cap, ring_sinks);
                    const uint8_t *vh_raw = v_base + (size_t)pk * v_rb + (size_t)kvh * v_hb;
                    tripi_kv_had_axpy_v(oh, w, vh_raw, HD, gc->v_fmt);
                }
            }
        }
        const float inv = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
        v4_scale_f32_vec(oh, inv, HD);
        if (v_had) tripi_kv_had_rot_inv(oh, HD);
    }

    free(q_heap);
}

static inline int v4_gen_seg_kpos(const TriPiV4AttnGenCtx *gc, int idx) {
    int len0 = gc->seg_end[0] - gc->seg_beg[0];
    if (idx < len0) return gc->seg_beg[0] + idx;
    return gc->seg_beg[1] + (idx - len0);
}

static void v4_attn_general_m1_split_task(int tid, int nt, void *p) {
    TriPiV4AttnGenCtx *gc = (TriPiV4AttnGenCtx *)p;
    const TriPiV4AttnParams *c = gc->ac;
    TriPiV4FlashDecodeScratch *fd = gc->fd;
    const int NH = c->NH, NKV = c->NKV, HD = c->HD;
    const int gqa = NH / NKV;
    const int splits = gc->splits, total_kv = gc->total_kv;
    const int ring_cap = c->kv_ring_cap, ring_sinks = c->kv_ring_sinks;
    const size_t k_hb = gc->k_hb, v_hb = gc->v_hb;
    const size_t k_rb = (size_t)NKV * k_hb;
    const size_t v_rb = (size_t)NKV * v_hb;
    const uint8_t *k_base = (const uint8_t *)c->k_cache;
    const uint8_t *v_base = (const uint8_t *)c->v_cache;
    const float scale = c->scale;
    const int k_had = v4_gen_is_had(gc->k_fmt);

    float q_stk[256] __attribute__((aligned(64)));
    float *q_heap = NULL;
    float *q_rot = NULL;
    if (k_had) {
        if (HD <= 256) {
            q_rot = q_stk;
        } else {
            q_heap = (float *)malloc((size_t)HD * sizeof(float));
            if (!q_heap) {
                atomic_store_explicit(&gc->err, -2, memory_order_relaxed);
                return;
            }
            q_rot = q_heap;
        }
    }

    float scores[TRIPI_V4_ATTN_TILE] __attribute__((aligned(64)));
    const int total_jobs = NH * splits;
    for (int job = tid; job < total_jobs; job += nt) {
        const int h  = job / splits;
        const int sp = job % splits;
        const int kvh = h / gqa;
        const int kv_lo = (total_kv * sp) / splits;
        const int kv_hi = (total_kv * (sp + 1)) / splits;
        const size_t fd_idx = (size_t)sp * (size_t)NH + (size_t)h;
        float *oh = fd->o + fd_idx * (size_t)HD;
        memset(oh, 0, (size_t)HD * sizeof(float));
        if (kv_lo >= kv_hi) {
            fd->m[fd_idx] = -1e30f;
            fd->l[fd_idx] = 0.0f;
            continue;
        }
        const float *qh = c->q_all + (size_t)h * (size_t)HD;
        const float *q_use = qh;
        if (k_had) {
            memcpy(q_rot, qh, (size_t)HD * sizeof(float));
            tripi_kv_had_rot_fwd(q_rot, HD);
            q_use = q_rot;
        }
        float m_run = -1e30f;
        float l_run = 0.0f;
        for (int kb = kv_lo; kb < kv_hi; kb += TRIPI_V4_ATTN_TILE) {
            const int ke = (kb + TRIPI_V4_ATTN_TILE < kv_hi) ? (kb + TRIPI_V4_ATTN_TILE) : kv_hi;
            const int tlen = ke - kb;
            float tmx = -1e30f;
            for (int i = 0; i < tlen; i++) {
                const int kpos = v4_gen_seg_kpos(gc, kb + i);
                if (kpos < v4_attn_kv_min_pos(c)) {
                    scores[i] = -1e30f;
                    continue;
                }
                const int pk = v4_kv_phys_pos(kpos, ring_cap, ring_sinks);
                const uint8_t *kh_raw = k_base + (size_t)pk * k_rb + (size_t)kvh * k_hb;
                float s = tripi_kv_had_dot_q_k(q_use, kh_raw, HD, gc->k_fmt) * scale;
                scores[i] = s;
                if (s > tmx) tmx = s;
            }
            if (tmx <= -1e29f) continue;
            const float new_m = (tmx > m_run) ? tmx : m_run;
            if (l_run > 0.0f && new_m > m_run) {
                const float alpha = expf(m_run - new_m);
                l_run *= alpha;
                v4_scale_f32_vec(oh, alpha, HD);
            }
            float tsum = v4_attn_exp_tile(scores, tlen, new_m);
            m_run = new_m;
            l_run += tsum;
            for (int i2 = 0; i2 < tlen; i2++) {
                float w = scores[i2];
                if (w < 1e-12f) continue;
                const int kpos = v4_gen_seg_kpos(gc, kb + i2);
                const int pk = v4_kv_phys_pos(kpos, ring_cap, ring_sinks);
                const uint8_t *vh_raw = v_base + (size_t)pk * v_rb + (size_t)kvh * v_hb;
                tripi_kv_had_axpy_v(oh, w, vh_raw, HD, gc->v_fmt);
            }
        }
        fd->m[fd_idx] = m_run;
        fd->l[fd_idx] = l_run;
    }

    free(q_heap);
}

/* ============================================================================
 * 4. Shared Flash-Decode Scratch Acquisition Helper (Zero Global State)
 * ============================================================================ */

static inline TriPiV4FlashDecodeScratch *v4_acquire_fd(
    TriPiV4FlashDecodeScratch *caller_fd,
    TriPiV4FlashDecodeScratch *tmp_fd,
    int *used_tmp,
    int splits, int NH, int HD
) {
    *used_tmp = 0;
    if (splits <= 1) return NULL;
    if (caller_fd) {
        if (tripi_v4_fd_scratch_ensure(caller_fd, splits, NH, HD) == 0) {
            return caller_fd;
        }
        return NULL;
    }
    if (tripi_v4_fd_scratch_init(tmp_fd, splits, NH, HD) == 0) {
        *used_tmp = 1;
        return tmp_fd;
    }
    return NULL;
}

static int v4_resolve_kv_formats(
    const TriPiV4AttnParams *params, TriPiKvFormat *k_out, TriPiKvFormat *v_out
) {
    if (params->v_kv_type < 0) {
        return tripi_kv_had_resolve_formats((TriPiKvFormat)params->kv_type, k_out, v_out);
    }
    if (params->kv_type == TRIPI_KV_K8V4_HAD || params->v_kv_type == TRIPI_KV_K8V4_HAD) {
        return -1;
    }
    TriPiKvFormat kf = (TriPiKvFormat)params->kv_type;
    TriPiKvFormat vf = (TriPiKvFormat)params->v_kv_type;
    if (tripi_kv_had_head_bytes((uint32_t)params->HD, kf) == 0u ||
        tripi_kv_had_head_bytes((uint32_t)params->HD, vf) == 0u) {
        return -1;
    }
    *k_out = kf;
    *v_out = vf;
    return 0;
}

int tripi_v4_attn_exec(
    TriPiRuntime *rt,
    TriPiV4FlashDecodeScratch *fd,
    const TriPiV4AttnParams *params
) {
    if (!params || !params->q_all || !params->k_cache || !params->v_cache || !params->out_all) return -1;
    if (params->NH <= 0 || params->NKV <= 0 || (params->NH % params->NKV) != 0) return -1;
    if (params->HD <= 0 || (params->HD & 7) != 0 || params->M <= 0 || params->pos0 < 0) return -1;
    if (!isfinite(params->scale)) return -1;
    if (params->attn_mode < 0 || params->attn_mode > 2) return -1;
    if (params->attn_mode == 2 && (!params->block_mask || params->bm_stride <= 0)) return -1;
    if (params->kv_ring_cap < 0 || params->kv_ring_sinks < 0) return -1;
    if (params->kv_ring_cap > 0 && params->kv_ring_sinks >= params->kv_ring_cap) return -1;
    if (params->kv_min_pos < 0) return -1;

    TriPiKvFormat k_fmt = TRIPI_KV_F16, v_fmt = TRIPI_KV_F16;
    if (v4_resolve_kv_formats(params, &k_fmt, &v_fmt) != 0) return -1;
    const size_t k_hb = tripi_kv_had_head_bytes((uint32_t)params->HD, k_fmt);
    const size_t v_hb = tripi_kv_had_head_bytes((uint32_t)params->HD, v_fmt);
    if (k_hb == 0u || v_hb == 0u) return -1;
    if ((k_fmt == TRIPI_KV_Q8_0 || v_fmt == TRIPI_KV_Q8_0) && (params->HD % 32) != 0) return -1;

    const int nt_raw = rt ? tripi_runtime_get_active_threads(rt) : 1;
    const int nt = (nt_raw > 0) ? nt_raw : 1;
    const int gqa = params->NH / params->NKV;

    /* Fast path: homogeneous FP16 or Q8_0 KV */
    if (k_fmt == v_fmt && (k_fmt == TRIPI_KV_F16 || k_fmt == TRIPI_KV_Q8_0)) {
        if (params->M == 1 && params->attn_mode == 0 && gqa >= 2 &&
            params->NH <= TRIPI_V4_FD_MAX_NH && params->HD <= TRIPI_V4_FD_MAX_HD &&
            (params->HD & 7) == 0) {
            const int qpos = params->pos0;
            const int kv_min = v4_attn_kv_min_pos(params);
            int sinks = (params->swa_window > 0 && params->kv_sinks > 0 &&
                         params->kv_sinks < params->swa_window &&
                         (qpos + 1) > params->swa_window) ? params->kv_sinks : 0;
            int kstart = (params->swa_window > 0 && qpos + 1 > params->swa_window)
                         ? (qpos + 1 - (params->swa_window - sinks)) : 0;
            sinks = v4_attn_clamp_sinks(sinks, kv_min);
            kstart = v4_attn_clamp_start(kstart, kv_min);
            TriPiV4AttnM1GqaCtx gc;
            gc.ac = params;
            gc.fd = NULL;
            gc.n_seg = 0;
            gc.total_kv = 0;
            if (sinks > 0) {
                gc.seg_beg[gc.n_seg] = 0;
                gc.seg_end[gc.n_seg] = sinks;
                gc.total_kv += sinks;
                gc.n_seg++;
            }
            if (kstart <= qpos) {
                gc.seg_beg[gc.n_seg] = kstart;
                gc.seg_end[gc.n_seg] = qpos + 1;
                gc.total_kv += (qpos + 1 - kstart);
                gc.n_seg++;
            }

            int G = 1, splits = 1;
            if ((gqa % 8) == 0 && gc.total_kv >= 512) {
                G = 8;
                int ng = params->NH / 8;
                splits = (ng < nt) ? ((nt + ng - 1) / ng) : 1;
                if (splits > TRIPI_V4_FD_MAX_SPLITS) splits = TRIPI_V4_FD_MAX_SPLITS;
            } else if ((gqa % 4) == 0) {
                G = 4;
                int ng = params->NH / 4;
                if (ng < nt && gc.total_kv >= 512) {
                    splits = (nt + ng - 1) / ng;
                    if (splits > TRIPI_V4_FD_MAX_SPLITS) splits = TRIPI_V4_FD_MAX_SPLITS;
                }
            } else if ((gqa % 2) == 0) {
                G = 2;
                int ng = params->NH / 2;
                if (ng < nt && gc.total_kv >= 512) {
                    splits = (nt + ng - 1) / ng;
                    if (splits > TRIPI_V4_FD_MAX_SPLITS) splits = TRIPI_V4_FD_MAX_SPLITS;
                }
            }
            if (G >= 2 && (params->NH / G) * splits < nt) {
                if ((gqa % 2) == 0 && (params->NH / 2) >= nt) { G = 2; splits = 1; }
                else { G = 1; splits = 1; }
            }
            if (G >= 2 && (splits == 1 || gc.total_kv >= splits * 128)) {
                TriPiV4FlashDecodeScratch tmp_fd;
                memset(&tmp_fd, 0, sizeof(tmp_fd));
                int used_tmp = 0;
                TriPiV4FlashDecodeScratch *use_fd = NULL;
                if (splits > 1) {
                    use_fd = v4_acquire_fd(fd, &tmp_fd, &used_tmp, splits, params->NH, params->HD);
                    if (!use_fd) splits = 1;
                }
                gc.fd = use_fd;
                gc.G = G;
                gc.splits = splits;
                if (nt > 1) tripi_v4_parallel(rt, v4_attn_m1_gqa_task, &gc);
                else        v4_attn_m1_gqa_task(0, 1, &gc);
                if (splits > 1) {
                    tripi_v4_fd_merge_heads(use_fd, params->out_all, params->NH, params->HD, splits);
                    if (used_tmp) tripi_v4_fd_scratch_free(&tmp_fd);
                }
                return 0;
            }
        }
        if (nt > 1) tripi_v4_parallel(rt, v4_attn_fast_task, (void *)params);
        else        v4_attn_fast_task(0, 1, (void *)params);
        return 0;
    }

    /* General path: Q4_0, HAD4, HAD3, and mixed K/V (e.g., K=Q8_0, V=HAD4) */
    TriPiV4AttnGenCtx gc;
    memset(&gc, 0, sizeof(gc));
    gc.ac    = params;
    gc.k_fmt = k_fmt;
    gc.v_fmt = v_fmt;
    gc.k_hb  = k_hb;
    gc.v_hb  = v_hb;
    atomic_store_explicit(&gc.err, 0, memory_order_relaxed);

    if (params->M == 1 && params->attn_mode == 0 && nt > 1 && params->NH < nt &&
        params->NH <= TRIPI_V4_FD_MAX_NH && params->HD <= TRIPI_V4_FD_MAX_HD) {
        const int qpos = params->pos0;
        const int kv_min = v4_attn_kv_min_pos(params);
        int sinks = (params->swa_window > 0 && params->kv_sinks > 0 &&
                     params->kv_sinks < params->swa_window &&
                     (qpos + 1) > params->swa_window) ? params->kv_sinks : 0;
        int kstart = (params->swa_window > 0 && qpos + 1 > params->swa_window)
                     ? (qpos + 1 - (params->swa_window - sinks)) : 0;
        sinks = v4_attn_clamp_sinks(sinks, kv_min);
        kstart = v4_attn_clamp_start(kstart, kv_min);
        if (sinks > 0) {
            gc.seg_beg[gc.n_seg] = 0;
            gc.seg_end[gc.n_seg] = sinks;
            gc.total_kv += sinks;
            gc.n_seg++;
        }
        if (kstart <= qpos) {
            gc.seg_beg[gc.n_seg] = kstart;
            gc.seg_end[gc.n_seg] = qpos + 1;
            gc.total_kv += (qpos + 1 - kstart);
            gc.n_seg++;
        }
        int splits = (nt + params->NH - 1) / params->NH;
        if (splits > TRIPI_V4_FD_MAX_SPLITS) splits = TRIPI_V4_FD_MAX_SPLITS;
        if (splits > 1 && gc.total_kv >= splits * 128) {
            TriPiV4FlashDecodeScratch tmp_fd;
            memset(&tmp_fd, 0, sizeof(tmp_fd));
            int used_tmp = 0;
            TriPiV4FlashDecodeScratch *use_fd =
                v4_acquire_fd(fd, &tmp_fd, &used_tmp, splits, params->NH, params->HD);
            if (use_fd) {
                gc.fd = use_fd;
                gc.splits = splits;
                tripi_v4_parallel(rt, v4_attn_general_m1_split_task, &gc);
                int rc = atomic_load_explicit(&gc.err, memory_order_relaxed);
                if (rc == 0) {
                    tripi_v4_fd_merge_heads(use_fd, params->out_all, params->NH, params->HD, splits);
                    if (v4_gen_is_had(v_fmt)) {
                        for (int h = 0; h < params->NH; h++) {
                            tripi_kv_had_rot_inv(params->out_all + (size_t)h * (size_t)params->HD, params->HD);
                        }
                    }
                }
                if (used_tmp) tripi_v4_fd_scratch_free(&tmp_fd);
                return rc;
            }
        }
    }

    if (nt > 1) tripi_v4_parallel(rt, v4_attn_general_task, &gc);
    else        v4_attn_general_task(0, 1, &gc);
    return atomic_load_explicit(&gc.err, memory_order_relaxed);
}

/* ============================================================================
 * 5. Opt-in Paged M=1 Decode Attention (Explicit Runtime + Scratch)
 * ============================================================================ */

typedef struct {
    const TriPiV4AttnParams   *ac;
    TriPiV4FlashDecodeScratch *fd;
    const uint32_t            *pages;
    uint32_t                   n_pages;
    uint32_t                   full_toks;
    uint32_t                   tail_beg;
    uint32_t                   total_kv;
    int                        G;
    int                        splits;
} TriPiV4AttnM1PagedCtx;

static inline uint32_t v4_paged_kpos(const TriPiV4AttnM1PagedCtx *pc, uint32_t idx) {
    if (idx < pc->full_toks) {
        return pc->pages[idx >> 4] * 16u + (idx & 15u);
    }
    return pc->tail_beg + (idx - pc->full_toks);
}

static void v4_attn_m1_paged_gqa_task(int tid, int nt, void *p) {
    const TriPiV4AttnM1PagedCtx *pc = (const TriPiV4AttnM1PagedCtx *)p;
    const TriPiV4AttnParams *c = pc->ac;
    TriPiV4FlashDecodeScratch *fd = pc->fd;
    const int NH = c->NH, NKV = c->NKV, HD = c->HD, gqa = NH / NKV;
    const int G = pc->G, splits = pc->splits;
    const uint32_t total_kv = pc->total_kv;
    const int kv_type = c->kv_type;
    const size_t kv_hb = v4_kv_head_bytes(HD, kv_type);
    const size_t kv_rb = (size_t)NKV * kv_hb;
    const uint8_t *k_base = (const uint8_t *)c->k_cache;
    const uint8_t *v_base = (const uint8_t *)c->v_cache;
    const float scale = c->scale;
    const int n_groups = NH / G;
    const int total_jobs = n_groups * splits;
    float scores[8][TRIPI_V4_F22_TILE] __attribute__((aligned(64)));

    for (int job = tid; job < total_jobs; job += nt) {
        const int grp = job / splits;
        const int sp  = job % splits;
        const int h0  = grp * G;
        const int kvh = h0 / gqa;
        const uint32_t kv_lo = (uint32_t)(((uint64_t)total_kv * (uint64_t)sp) / (uint64_t)splits);
        const uint32_t kv_hi = (uint32_t)(((uint64_t)total_kv * (uint64_t)(sp + 1)) / (uint64_t)splits);

        const float *qs[8];
        float *os[8];
        float m_run[8], l_run[8];
        for (int g = 0; g < G; g++) {
            int h = h0 + g;
            qs[g] = c->q_all + (size_t)h * (size_t)HD;
            os[g] = (splits == 1)
                    ? (c->out_all + (size_t)h * (size_t)HD)
                    : (fd->o + ((size_t)sp * (size_t)NH + (size_t)h) * (size_t)HD);
            memset(os[g], 0, (size_t)HD * sizeof(float));
            m_run[g] = -1e30f;
            l_run[g] = 0.0f;
        }
        if (kv_lo >= kv_hi) {
            if (splits > 1) {
                for (int g = 0; g < G; g++) {
                    const size_t idx = (size_t)sp * (size_t)NH + (size_t)(h0 + g);
                    fd->m[idx] = -1e30f;
                    fd->l[idx] = 0.0f;
                }
            }
            continue;
        }
        for (uint32_t kb = kv_lo; kb < kv_hi; kb += (uint32_t)TRIPI_V4_F22_TILE) {
            const uint32_t ke = (kb + (uint32_t)TRIPI_V4_F22_TILE < kv_hi)
                                ? (kb + (uint32_t)TRIPI_V4_F22_TILE) : kv_hi;
            const int tlen = (int)(ke - kb);
            float tmx[8];
            for (int g = 0; g < G; g++) tmx[g] = -1e30f;
            for (int i = 0; i < tlen; i++) {
                const uint32_t kpos = v4_paged_kpos(pc, kb + (uint32_t)i);
                if ((int)kpos < v4_attn_kv_min_pos(c)) {
                    for (int g = 0; g < G; g++) scores[g][i] = -1e30f;
                    continue;
                }
                const uint8_t *kh_raw = k_base + (size_t)kpos * kv_rb + (size_t)kvh * kv_hb;
                float ds[8];
                if (kv_type == TRIPI_KV_Q8_0) {
                    if (G == 4)      v4_dot4_f32_q8_0(qs[0], qs[1], qs[2], qs[3], kh_raw, HD, ds);
                    else if (G == 2) v4_dot2_f32_q8_0(qs[0], qs[1], kh_raw, HD, ds);
                    else             v4_dot8_f32_q8_0(qs, kh_raw, HD, ds);
                } else {
                    v4_dotG_f32_f16(qs, G, (const uint16_t *)kh_raw, HD, ds);
                }
                for (int g = 0; g < G; g++) {
                    float s = ds[g] * scale;
                    scores[g][i] = s;
                    if (s > tmx[g]) tmx[g] = s;
                }
            }
            for (int g = 0; g < G; g++) {
                if (tmx[g] <= -1e29f) continue;
                const float new_m = (tmx[g] > m_run[g]) ? tmx[g] : m_run[g];
                if (l_run[g] > 0.0f && new_m > m_run[g]) {
                    const float alpha = expf(m_run[g] - new_m);
                    l_run[g] *= alpha;
                    v4_scale_f32_vec(os[g], alpha, HD);
                }
                float tsum = v4_attn_exp_tile(scores[g], tlen, new_m);
                m_run[g] = new_m;
                l_run[g] += tsum;
            }
            for (int i2 = 0; i2 < tlen; i2++) {
                float ws[8];
                int any_active = 0;
                for (int g = 0; g < G; g++) {
                    ws[g] = scores[g][i2];
                    if (ws[g] >= 1e-12f) any_active = 1;
                }
                if (!any_active) continue;
                const uint32_t kpos = v4_paged_kpos(pc, kb + (uint32_t)i2);
                const uint8_t *vh_raw = v_base + (size_t)kpos * kv_rb + (size_t)kvh * kv_hb;
                if (kv_type == TRIPI_KV_Q8_0) v4_axpyG_f32_q8_0(os, ws, G, vh_raw, HD);
                else                          v4_axpyG_f32_f16(os, ws, G, (const uint16_t *)vh_raw, HD);
            }
        }
        if (splits == 1) {
            for (int g = 0; g < G; g++) {
                const float inv = (l_run[g] > 0.0f) ? (1.0f / l_run[g]) : 0.0f;
                v4_scale_f32_vec(os[g], inv, HD);
            }
        } else {
            for (int g = 0; g < G; g++) {
                const size_t idx = (size_t)sp * (size_t)NH + (size_t)(h0 + g);
                fd->m[idx] = m_run[g];
                fd->l[idx] = l_run[g];
            }
        }
    }
}

static void v4_attn_m1_paged_single_task(int tid, int nt, void *p) {
    const TriPiV4AttnM1PagedCtx *pc = (const TriPiV4AttnM1PagedCtx *)p;
    const TriPiV4AttnParams *c = pc->ac;
    const int NH = c->NH, NKV = c->NKV, HD = c->HD, gqa = NH / NKV;
    const uint32_t total_kv = pc->total_kv;
    const int kv_type = c->kv_type;
    const size_t kv_hb = v4_kv_head_bytes(HD, kv_type);
    const size_t kv_rb = (size_t)NKV * kv_hb;
    const uint8_t *k_base = (const uint8_t *)c->k_cache;
    const uint8_t *v_base = (const uint8_t *)c->v_cache;
    const float scale = c->scale;
    float scores[TRIPI_V4_ATTN_TILE] __attribute__((aligned(64)));

    for (int h = tid; h < NH; h += nt) {
        const int kvh = h / gqa;
        const float *qh = c->q_all + (size_t)h * (size_t)HD;
        float *oh = c->out_all + (size_t)h * (size_t)HD;
        memset(oh, 0, (size_t)HD * sizeof(float));
        float m_run = -1e30f;
        float l_run = 0.0f;

        for (uint32_t kb = 0u; kb < total_kv; kb += (uint32_t)TRIPI_V4_ATTN_TILE) {
            const uint32_t ke = (kb + (uint32_t)TRIPI_V4_ATTN_TILE < total_kv)
                                ? (kb + (uint32_t)TRIPI_V4_ATTN_TILE) : total_kv;
            const int tlen = (int)(ke - kb);
            float tmx = -1e30f;
            for (int i = 0; i < tlen; i++) {
                const uint32_t kpos = v4_paged_kpos(pc, kb + (uint32_t)i);
                if ((int)kpos < v4_attn_kv_min_pos(c)) {
                    scores[i] = -1e30f;
                    continue;
                }
                const uint8_t *kh_raw = k_base + (size_t)kpos * kv_rb + (size_t)kvh * kv_hb;
                float s = (kv_type == TRIPI_KV_F16)
                    ? (v4_dot_f32_f16(qh, (const uint16_t *)kh_raw, HD) * scale)
                    : (v4_dot_f32_q8_0(qh, kh_raw, HD) * scale);
                scores[i] = s;
                if (s > tmx) tmx = s;
            }
            if (tmx <= -1e29f) continue;
            const float new_m = (tmx > m_run) ? tmx : m_run;
            if (l_run > 0.0f && new_m > m_run) {
                const float alpha = expf(m_run - new_m);
                l_run *= alpha;
                v4_scale_f32_vec(oh, alpha, HD);
            }
            float tsum = v4_attn_exp_tile(scores, tlen, new_m);
            m_run = new_m;
            l_run += tsum;

            for (int i2 = 0; i2 < tlen; i2++) {
                float w = scores[i2];
                if (w < 1e-12f) continue;
                const uint32_t kpos = v4_paged_kpos(pc, kb + (uint32_t)i2);
                const uint8_t *vh_raw = v_base + (size_t)kpos * kv_rb + (size_t)kvh * kv_hb;
                if (kv_type == TRIPI_KV_F16) v4_axpy_f32_f16(oh, (const uint16_t *)vh_raw, w, HD);
                else                         v4_axpy_f32_q8_0(oh, vh_raw, w, HD);
            }
        }
        const float inv = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
        v4_scale_f32_vec(oh, inv, HD);
    }
}

int tripi_v4_attn_exec_m1_paged(
    TriPiRuntime *rt,
    TriPiV4FlashDecodeScratch *fd,
    const TriPiV4AttnParams *ac,
    const uint32_t *selected_full_pages,
    uint32_t n_selected_full
) {
    if (!ac || !ac->q_all || !ac->k_cache || !ac->v_cache || !ac->out_all) return -1;
    if (ac->M != 1 || ac->attn_mode != 0) return -1;
    if (ac->swa_window != 0 || ac->kv_sinks != 0 || ac->kv_ring_cap != 0 || ac->kv_ring_sinks != 0) return -1;
    if (ac->block_mask != NULL) return -1;
    if (ac->v_kv_type >= 0 && ac->v_kv_type != ac->kv_type) return -1;
    if (ac->kv_type != TRIPI_KV_F16 && ac->kv_type != TRIPI_KV_Q8_0) return -1;
    if (ac->NH <= 0 || ac->NKV <= 0 || (ac->NH % ac->NKV) != 0) return -1;
    if (ac->HD <= 0 || (ac->HD & 7) != 0) return -1;
    if (ac->kv_type == TRIPI_KV_Q8_0 && (ac->HD % 32) != 0) return -1;
    if (ac->pos0 < 0 || ac->kv_min_pos < 0 || !isfinite(ac->scale)) return -1;

    const uint32_t seq_len = (uint32_t)ac->pos0 + 1u;
    const uint32_t n_full = seq_len / 16u;
    const uint32_t tail_beg = n_full * 16u;
    const uint32_t tail_len = seq_len - tail_beg;
    if (n_selected_full > 0u && !selected_full_pages) return -1;
    if (n_selected_full > n_full) return -1;
    for (uint32_t i = 0u; i < n_selected_full; i++) {
        if (selected_full_pages[i] >= n_full) return -1;
        if (i > 0u && selected_full_pages[i] <= selected_full_pages[i - 1u]) return -1;
    }
    const uint32_t full_toks = n_selected_full * 16u;
    const uint32_t total_kv = full_toks + tail_len;
    if (total_kv == 0u) return -1;

    TriPiV4AttnM1PagedCtx pc;
    pc.ac        = ac;
    pc.fd        = NULL;
    pc.pages     = selected_full_pages;
    pc.n_pages   = n_selected_full;
    pc.full_toks = full_toks;
    pc.tail_beg  = tail_beg;
    pc.total_kv  = total_kv;
    pc.G         = 1;
    pc.splits    = 1;

    const int nt_raw = rt ? tripi_runtime_get_active_threads(rt) : 1;
    const int nt = (nt_raw > 0) ? nt_raw : 1;
    const int gqa = ac->NH / ac->NKV;
    if (gqa >= 2 && ac->NH <= TRIPI_V4_FD_MAX_NH && ac->HD <= TRIPI_V4_FD_MAX_HD) {
        int G = 1, splits = 1;
        if ((gqa % 8) == 0 && total_kv >= 512u) {
            G = 8;
            int ng = ac->NH / 8;
            splits = (ng < nt) ? ((nt + ng - 1) / ng) : 1;
            if (splits > TRIPI_V4_FD_MAX_SPLITS) splits = TRIPI_V4_FD_MAX_SPLITS;
        } else if ((gqa % 4) == 0) {
            G = 4;
            int ng = ac->NH / 4;
            if (ng < nt && total_kv >= 512u) {
                splits = (nt + ng - 1) / ng;
                if (splits > TRIPI_V4_FD_MAX_SPLITS) splits = TRIPI_V4_FD_MAX_SPLITS;
            }
        } else if ((gqa % 2) == 0) {
            G = 2;
            int ng = ac->NH / 2;
            if (ng < nt && total_kv >= 512u) {
                splits = (nt + ng - 1) / ng;
                if (splits > TRIPI_V4_FD_MAX_SPLITS) splits = TRIPI_V4_FD_MAX_SPLITS;
            }
        }
        if (G >= 2 && (ac->NH / G) * splits < nt) {
            if ((gqa % 2) == 0 && (ac->NH / 2) >= nt) { G = 2; splits = 1; }
            else { G = 1; splits = 1; }
        }
        if (G >= 2 && (splits == 1 || total_kv >= (uint32_t)(splits * 128))) {
            TriPiV4FlashDecodeScratch tmp_fd;
            memset(&tmp_fd, 0, sizeof(tmp_fd));
            int used_tmp = 0;
            TriPiV4FlashDecodeScratch *use_fd = NULL;
            if (splits > 1) {
                use_fd = v4_acquire_fd(fd, &tmp_fd, &used_tmp, splits, ac->NH, ac->HD);
                if (!use_fd) splits = 1;
            }
            pc.fd     = use_fd;
            pc.G      = G;
            pc.splits = splits;
            if (nt > 1) tripi_v4_parallel(rt, v4_attn_m1_paged_gqa_task, &pc);
            else        v4_attn_m1_paged_gqa_task(0, 1, &pc);
            if (splits > 1) {
                tripi_v4_fd_merge_heads(use_fd, ac->out_all, ac->NH, ac->HD, splits);
                if (used_tmp) tripi_v4_fd_scratch_free(&tmp_fd);
            }
            return 0;
        }
    }

    if (nt > 1) tripi_v4_parallel(rt, v4_attn_m1_paged_single_task, &pc);
    else        v4_attn_m1_paged_single_task(0, 1, &pc);
    return 0;
}

/* ============================================================================
 * 6. Public Entrypoints (tripi_v4_families.h)
 * ============================================================================ */

int tripi_v4_attn_run(TriPiRuntime *rt, const TriPiV4AttnParams *params) {
    return tripi_v4_attn_exec(rt, NULL, params);
}

int tripi_v4_attn_run_ws(TriPiRuntime *rt, TriPiWorkspace *ws, const TriPiV4AttnParams *params) {
    return tripi_v4_attn_exec(rt, ws ? &ws->fd : NULL, params);
}

int tripi_v4_attn_run_m1_paged(
    TriPiRuntime *rt, const TriPiV4AttnParams *params,
    const uint32_t *selected_full_pages, uint32_t n_selected_full
) {
    return tripi_v4_attn_exec_m1_paged(rt, NULL, params, selected_full_pages, n_selected_full);
}

int tripi_v4_attn_f16_run_masked(
    TriPiRuntime *rt,
    const float *q_all, const uint16_t *k_cache, const uint16_t *v_cache,
    float *out_all, int NH, int NKV, int HD, int M, int pos0,
    int swa_window, float scale, int kv_sinks, int q_stride,
    int attn_mode, const uint8_t *block_mask
) {
    if (!q_all || !k_cache || !v_cache || !out_all) return -1;
    if (NH <= 0 || NKV <= 0 || (NH % NKV) != 0 || HD <= 0 || (HD & 7) != 0 || M <= 0 || pos0 < 0) return -1;
    if (attn_mode < 0 || attn_mode > 2) return -1;
    if (attn_mode == 2 && !block_mask) return -1;
    TriPiV4AttnParams ap;
    memset(&ap, 0, sizeof(ap));
    ap.q_all      = q_all;
    ap.k_cache    = k_cache;
    ap.v_cache    = v_cache;
    ap.out_all    = out_all;
    ap.NH         = NH;
    ap.NKV        = NKV;
    ap.HD         = HD;
    ap.M          = M;
    ap.pos0       = pos0;
    ap.swa_window = swa_window;
    ap.scale      = scale;
    ap.kv_sinks   = kv_sinks;
    ap.q_stride   = q_stride;
    ap.attn_mode  = attn_mode;
    ap.block_mask = (attn_mode == 2) ? block_mask : NULL;
    ap.bm_stride  = (attn_mode == 2) ? M : 0;
    ap.kv_type    = TRIPI_KV_F16;
    ap.v_kv_type  = -1;
    return tripi_v4_attn_exec(rt, NULL, &ap);
}

int tripi_v4_attn_f16_run(
    TriPiRuntime *rt,
    const float *q_all, const uint16_t *k_cache, const uint16_t *v_cache,
    float *out_all, int NH, int NKV, int HD, int M, int pos0,
    int swa_window, float scale, int kv_sinks, int q_stride
) {
    return tripi_v4_attn_f16_run_masked(
        rt, q_all, k_cache, v_cache, out_all, NH, NKV, HD, M, pos0,
        swa_window, scale, kv_sinks, q_stride, 0, NULL
    );
}
