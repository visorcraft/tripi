// TriPi v2 Explicit-Input Attention & Flash-Decoding Kernels (FP16 / Q8_0 KV)
#define _GNU_SOURCE
#include "tripi_v2.h"
#include "tripi_v2_internal.h"
#include "tripi_v2_attn.h"

#include <float.h>
#include <math.h>
#include <string.h>

static void v2_attn_task(int tid, int nt, void *p) {
    V2AttnCtx *c = (V2AttnCtx *)p;
    const int NH = c->NH, NKV = c->NKV, HD = c->HD, M = c->M;
    const int gqa = NH / NKV;
    const int kv_type = c->kv_type;
    const int ring_cap = c->kv_ring_cap;
    const int ring_sinks = c->kv_ring_sinks;
    const size_t kv_hb = v2_kv_head_bytes(HD, kv_type);
    const size_t kv_rb = (size_t)NKV * kv_hb;
    const uint8_t *k_base = (const uint8_t *)c->k_cache;
    const uint8_t *v_base = (const uint8_t *)c->v_cache;
    const size_t q_row_stride = c->q_stride ? (size_t)c->q_stride : (size_t)NH * HD;
    const float scale = c->scale;
    const float32x4_t vzero = vdupq_n_f32(0.0f);
    const float32x4_t vneg_lim = vdupq_n_f32(-1e29f);

    if (M >= 4) {
        // 4-query L1-resident tiled online-softmax GQA prefill (supports arbitrary >8K/1M context + unified kv_sinks/SWA + FP16/Q8_0!)
        const int n_qblk = (M + 3) / 4;
        const int total_jobs = n_qblk * NH;
        float sc0[V2_ATTN_TILE] __attribute__((aligned(64)));
        float sc1[V2_ATTN_TILE] __attribute__((aligned(64)));
        float sc2[V2_ATTN_TILE] __attribute__((aligned(64)));
        float sc3[V2_ATTN_TILE] __attribute__((aligned(64)));
        float kv_tmp[512] __attribute__((aligned(64)));
        float *scs[4] = { sc0, sc1, sc2, sc3 };

        for (int job = tid; job < total_jobs; job += nt) {
            const int qb = job / NH;
            const int h  = job % NH;
            const int kvh = h / gqa;
            const int t_start = qb * 4;
            const int tc = (M - t_start < 4) ? (M - t_start) : 4;
            const int amode = c->attn_mode;
            const int qpos_last = amode ? (c->pos0 + M - 1) : (c->pos0 + t_start + tc - 1);

            int qpos_a[4] = { -1, -1, -1, -1 };
            int sinks_a[4] = { 0, 0, 0, 0 };
            int rect0_a[4] = { 0, 0, 0, 0 };
            int max_sinks = 0;
            int min_rect0 = qpos_last + 1;
            for (int q = 0; q < tc; q++) {
                const int qp = amode ? qpos_last : (c->pos0 + t_start + q);
                const int sk = (c->swa_window > 0 && c->kv_sinks > 0 && c->kv_sinks < c->swa_window && (qp + 1) > c->swa_window)
                               ? c->kv_sinks : 0;
                const int rt0 = (c->swa_window > 0 && (qp + 1) > c->swa_window)
                                ? (qp + 1 - (c->swa_window - sk)) : 0;
                qpos_a[q] = qp;
                sinks_a[q] = sk;
                rect0_a[q] = rt0;
                if (sk > max_sinks) max_sinks = sk;
                if (rt0 < min_rect0) min_rect0 = rt0;
            }
            const uint8_t *bm0 = (amode == 2 && c->block_mask) ? (c->block_mask + (size_t)(t_start + 0) * c->bm_stride) : NULL;
            const uint8_t *bm1 = (bm0 && tc > 1) ? (c->block_mask + (size_t)(t_start + 1) * c->bm_stride) : NULL;
            const uint8_t *bm2 = (bm0 && tc > 2) ? (c->block_mask + (size_t)(t_start + 2) * c->bm_stride) : NULL;
            const uint8_t *bm3 = (bm0 && tc > 3) ? (c->block_mask + (size_t)(t_start + 3) * c->bm_stride) : NULL;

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

            const float *q0 = c->q_all + (size_t)(t_start + 0) * q_row_stride + (size_t)h * HD;
            const float *q1 = (tc > 1) ? (c->q_all + (size_t)(t_start + 1) * q_row_stride + (size_t)h * HD) : q0;
            const float *q2 = (tc > 2) ? (c->q_all + (size_t)(t_start + 2) * q_row_stride + (size_t)h * HD) : q0;
            const float *q3 = (tc > 3) ? (c->q_all + (size_t)(t_start + 3) * q_row_stride + (size_t)h * HD) : q0;

            float *o0 = c->out_all + ((size_t)(t_start + 0) * NH + h) * HD;
            float *o1 = (tc > 1) ? (c->out_all + ((size_t)(t_start + 1) * NH + h) * HD) : NULL;
            float *o2 = (tc > 2) ? (c->out_all + ((size_t)(t_start + 2) * NH + h) * HD) : NULL;
            float *o3 = (tc > 3) ? (c->out_all + ((size_t)(t_start + 3) * NH + h) * HD) : NULL;
            float *os[4] = { o0, o1, o2, o3 };
            for (int q = 0; q < tc; q++) memset(os[q], 0, (size_t)HD * sizeof(float));

            float m_run[4] = { -1e30f, -1e30f, -1e30f, -1e30f };
            float l_run[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

            for (int seg = 0; seg < n_seg; seg++) {
                for (int kb = seg_beg[seg]; kb < seg_end[seg]; kb += V2_ATTN_TILE) {
                    const int ke = (kb + V2_ATTN_TILE < seg_end[seg]) ? (kb + V2_ATTN_TILE) : seg_end[seg];
                    const int tlen = ke - kb;
                    float tmx0 = -1e30f, tmx1 = -1e30f, tmx2 = -1e30f, tmx3 = -1e30f;

                    for (int i = 0; i < tlen; i++) {
                        const int kpos = kb + i;
                        const int pk = v2_kv_phys_pos(kpos, ring_cap, ring_sinks);
                        const uint8_t *kh_raw = k_base + (size_t)pk * kv_rb + (size_t)kvh * kv_hb;
                        float d0, d1, d2, d3;
                        if (kv_type == 0) {
                            const __fp16 *kh = (const __fp16 *)kh_raw;
                            float32x4_t a0 = vdupq_n_f32(0), a1 = vdupq_n_f32(0), a2 = vdupq_n_f32(0), a3 = vdupq_n_f32(0);
                            for (int d = 0; d < HD; d += 8) {
                                float16x8_t kh8 = vld1q_f16(kh + d);
                                float32x4_t kl = vcvt_f32_f16(vget_low_f16(kh8));
                                float32x4_t ku = vcvt_f32_f16(vget_high_f16(kh8));
                                a0 = vfmaq_f32(vfmaq_f32(a0, vld1q_f32(q0 + d), kl), vld1q_f32(q0 + d + 4), ku);
                                a1 = vfmaq_f32(vfmaq_f32(a1, vld1q_f32(q1 + d), kl), vld1q_f32(q1 + d + 4), ku);
                                a2 = vfmaq_f32(vfmaq_f32(a2, vld1q_f32(q2 + d), kl), vld1q_f32(q2 + d + 4), ku);
                                a3 = vfmaq_f32(vfmaq_f32(a3, vld1q_f32(q3 + d), kl), vld1q_f32(q3 + d + 4), ku);
                            }
                            d0 = vaddvq_f32(a0); d1 = vaddvq_f32(a1); d2 = vaddvq_f32(a2); d3 = vaddvq_f32(a3);
                        } else if (HD <= 512) {
                            v2_kv_dequant_head_q8_0(kh_raw, HD, kv_tmp);
                            float32x4_t a0 = vdupq_n_f32(0), a1 = vdupq_n_f32(0), a2 = vdupq_n_f32(0), a3 = vdupq_n_f32(0);
                            for (int d = 0; d < HD; d += 8) {
                                float32x4_t kl = vld1q_f32(kv_tmp + d);
                                float32x4_t ku = vld1q_f32(kv_tmp + d + 4);
                                a0 = vfmaq_f32(vfmaq_f32(a0, vld1q_f32(q0 + d), kl), vld1q_f32(q0 + d + 4), ku);
                                a1 = vfmaq_f32(vfmaq_f32(a1, vld1q_f32(q1 + d), kl), vld1q_f32(q1 + d + 4), ku);
                                a2 = vfmaq_f32(vfmaq_f32(a2, vld1q_f32(q2 + d), kl), vld1q_f32(q2 + d + 4), ku);
                                a3 = vfmaq_f32(vfmaq_f32(a3, vld1q_f32(q3 + d), kl), vld1q_f32(q3 + d + 4), ku);
                            }
                            d0 = vaddvq_f32(a0); d1 = vaddvq_f32(a1); d2 = vaddvq_f32(a2); d3 = vaddvq_f32(a3);
                        } else {
                            d0 = v2_dot_f32_q8_0(q0, kh_raw, HD);
                            d1 = (tc > 1) ? v2_dot_f32_q8_0(q1, kh_raw, HD) : 0.0f;
                            d2 = (tc > 2) ? v2_dot_f32_q8_0(q2, kh_raw, HD) : 0.0f;
                            d3 = (tc > 3) ? v2_dot_f32_q8_0(q3, kh_raw, HD) : 0.0f;
                        }
                        int v0, v1, v2, v3;
                        if (amode == 2 && kpos >= c->pos0) {
                            const int kj = kpos - c->pos0;
                            v0 = (bm0 != NULL) && (bm0[kj] != 0);
                            v1 = (bm1 != NULL) && (bm1[kj] != 0);
                            v2 = (bm2 != NULL) && (bm2[kj] != 0);
                            v3 = (bm3 != NULL) && (bm3[kj] != 0);
                        } else {
                            v0 = (kpos <= qpos_a[0]) && (kpos < sinks_a[0] || kpos >= rect0_a[0]);
                            v1 = (tc > 1) && (kpos <= qpos_a[1]) && (kpos < sinks_a[1] || kpos >= rect0_a[1]);
                            v2 = (tc > 2) && (kpos <= qpos_a[2]) && (kpos < sinks_a[2] || kpos >= rect0_a[2]);
                            v3 = (tc > 3) && (kpos <= qpos_a[3]) && (kpos < sinks_a[3] || kpos >= rect0_a[3]);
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
                        if (tmxs[q] <= -1e29f) {
                            memset(sc, 0, (size_t)tlen * sizeof(float));
                            continue;
                        }
                        const float new_m = (tmxs[q] > m_run[q]) ? tmxs[q] : m_run[q];
                        if (l_run[q] > 0.0f && new_m > m_run[q]) {
                            const float alpha = expf(m_run[q] - new_m);
                            l_run[q] *= alpha;
                            v2_scale_f32_vec(os[q], alpha, HD);
                        }
                        float32x4_t vmx = vdupq_n_f32(new_m);
                        float32x4_t vsum = vzero;
                        int i = 0;
                        for (; i + 4 <= tlen; i += 4) {
                            float32x4_t vs = vld1q_f32(sc + i);
                            uint32x4_t vm = vcgtq_f32(vs, vneg_lim);
                            float32x4_t e = vbslq_f32(vm, v2_fast_exp_f32x4(vsubq_f32(vs, vmx)), vzero);
                            vst1q_f32(sc + i, e);
                            vsum = vaddq_f32(vsum, e);
                        }
                        float tsum = vaddvq_f32(vsum);
                        for (; i < tlen; i++) {
                            float e = (sc[i] > -1e29f) ? expf(sc[i] - new_m) : 0.0f;
                            sc[i] = e;
                            tsum += e;
                        }
                        m_run[q] = new_m;
                        l_run[q] += tsum;
                    }

                    for (int i = 0; i < tlen; i++) {
                        const float w0 = sc0[i], w1 = (tc > 1) ? sc1[i] : 0.0f;
                        const float w2 = (tc > 2) ? sc2[i] : 0.0f, w3 = (tc > 3) ? sc3[i] : 0.0f;
                        if (w0 + w1 + w2 + w3 < 1e-12f) continue;
                        const int pk = v2_kv_phys_pos(kb + i, ring_cap, ring_sinks);
                        const uint8_t *vh_raw = v_base + (size_t)pk * kv_rb + (size_t)kvh * kv_hb;
                        float32x4_t vw0 = vdupq_n_f32(w0), vw1 = vdupq_n_f32(w1), vw2 = vdupq_n_f32(w2), vw3 = vdupq_n_f32(w3);
                        if (kv_type == 0) {
                            const __fp16 *vh = (const __fp16 *)vh_raw;
                            for (int d = 0; d < HD; d += 8) {
                                float16x8_t vh8 = vld1q_f16(vh + d);
                                float32x4_t vl = vcvt_f32_f16(vget_low_f16(vh8));
                                float32x4_t vu = vcvt_f32_f16(vget_high_f16(vh8));
                                vst1q_f32(o0 + d,     vfmaq_f32(vld1q_f32(o0 + d),     vl, vw0));
                                vst1q_f32(o0 + d + 4, vfmaq_f32(vld1q_f32(o0 + d + 4), vu, vw0));
                                if (o1) { vst1q_f32(o1 + d, vfmaq_f32(vld1q_f32(o1 + d), vl, vw1)); vst1q_f32(o1 + d + 4, vfmaq_f32(vld1q_f32(o1 + d + 4), vu, vw1)); }
                                if (o2) { vst1q_f32(o2 + d, vfmaq_f32(vld1q_f32(o2 + d), vl, vw2)); vst1q_f32(o2 + d + 4, vfmaq_f32(vld1q_f32(o2 + d + 4), vu, vw2)); }
                                if (o3) { vst1q_f32(o3 + d, vfmaq_f32(vld1q_f32(o3 + d), vl, vw3)); vst1q_f32(o3 + d + 4, vfmaq_f32(vld1q_f32(o3 + d + 4), vu, vw3)); }
                            }
                        } else if (HD <= 512) {
                            v2_kv_dequant_head_q8_0(vh_raw, HD, kv_tmp);
                            for (int d = 0; d < HD; d += 8) {
                                float32x4_t vl = vld1q_f32(kv_tmp + d);
                                float32x4_t vu = vld1q_f32(kv_tmp + d + 4);
                                vst1q_f32(o0 + d,     vfmaq_f32(vld1q_f32(o0 + d),     vl, vw0));
                                vst1q_f32(o0 + d + 4, vfmaq_f32(vld1q_f32(o0 + d + 4), vu, vw0));
                                if (o1) { vst1q_f32(o1 + d, vfmaq_f32(vld1q_f32(o1 + d), vl, vw1)); vst1q_f32(o1 + d + 4, vfmaq_f32(vld1q_f32(o1 + d + 4), vu, vw1)); }
                                if (o2) { vst1q_f32(o2 + d, vfmaq_f32(vld1q_f32(o2 + d), vl, vw2)); vst1q_f32(o2 + d + 4, vfmaq_f32(vld1q_f32(o2 + d + 4), vu, vw2)); }
                                if (o3) { vst1q_f32(o3 + d, vfmaq_f32(vld1q_f32(o3 + d), vl, vw3)); vst1q_f32(o3 + d + 4, vfmaq_f32(vld1q_f32(o3 + d + 4), vu, vw3)); }
                            }
                        } else {
                            if (w0 >= 1e-12f) v2_axpy_f32_q8_0(o0, vh_raw, w0, HD);
                            if (o1 && w1 >= 1e-12f) v2_axpy_f32_q8_0(o1, vh_raw, w1, HD);
                            if (o2 && w2 >= 1e-12f) v2_axpy_f32_q8_0(o2, vh_raw, w2, HD);
                            if (o3 && w3 >= 1e-12f) v2_axpy_f32_q8_0(o3, vh_raw, w3, HD);
                        }
                    }
                }
            }

            for (int q = 0; q < tc; q++) {
                const float inv = (l_run[q] > 0.0f) ? (1.0f / l_run[q]) : 0.0f;
                v2_scale_f32_vec(os[q], inv, HD);
            }
        }
        return;
    }

    const int total_jobs = M * NH;
    float scores[V2_ATTN_TILE] __attribute__((aligned(64)));

    for (int job = tid; job < total_jobs; job += nt) {
        const int t = job / NH;
        const int h = job % NH;
        const int kvh = h / gqa;
        const int amode = c->attn_mode;
        const int qpos = amode ? (c->pos0 + M - 1) : (c->pos0 + t);
        const int sinks = (c->swa_window > 0 && c->kv_sinks > 0 && c->kv_sinks < c->swa_window && (qpos + 1) > c->swa_window) ? c->kv_sinks : 0;
        const int t0 = (c->swa_window > 0 && qpos + 1 > c->swa_window) ? (qpos + 1 - (c->swa_window - sinks)) : 0;
        const uint8_t *bmt = (amode == 2 && c->block_mask) ? (c->block_mask + (size_t)t * c->bm_stride) : NULL;
        const float *qh = c->q_all + (size_t)t * q_row_stride + (size_t)h * HD;
        float *oh = c->out_all + ((size_t)t * NH + h) * HD;
        memset(oh, 0, (size_t)HD * sizeof(float));

        int seg_beg[2], seg_end[2], n_seg = 0;
        if (sinks > 0) { seg_beg[n_seg] = 0; seg_end[n_seg] = sinks; n_seg++; }
        if (t0 <= qpos) { seg_beg[n_seg] = t0; seg_end[n_seg] = qpos + 1; n_seg++; }

        float m_run = -1e30f;
        float l_run = 0.0f;

        for (int seg = 0; seg < n_seg; seg++) {
            for (int kb = seg_beg[seg]; kb < seg_end[seg]; kb += V2_ATTN_TILE) {
                const int ke = (kb + V2_ATTN_TILE < seg_end[seg]) ? (kb + V2_ATTN_TILE) : seg_end[seg];
                const int tlen = ke - kb;
                float tmx = -1e30f;
                for (int i = 0; i < tlen; i++) {
                    const int kpos = kb + i;
                    if (bmt && kpos >= c->pos0 && !bmt[kpos - c->pos0]) {
                        scores[i] = -1e30f;
                        continue;
                    }
                    const int pk = v2_kv_phys_pos(kpos, ring_cap, ring_sinks);
                    const uint8_t *kh_raw = k_base + (size_t)pk * kv_rb + (size_t)kvh * kv_hb;
                    float s = (kv_type == 0)
                        ? (v2_dot_f32_f16(qh, (const __fp16 *)kh_raw, HD) * scale)
                        : (v2_dot_f32_q8_0(qh, kh_raw, HD) * scale);
                    scores[i] = s;
                    if (s > tmx) tmx = s;
                }
                if (tmx <= -1e29f) continue;
                const float new_m = (tmx > m_run) ? tmx : m_run;
                if (l_run > 0.0f && new_m > m_run) {
                    const float alpha = expf(m_run - new_m);
                    l_run *= alpha;
                    v2_scale_f32_vec(oh, alpha, HD);
                }
                float32x4_t vmx = vdupq_n_f32(new_m);
                float32x4_t vsum = vzero;
                int i = 0;
                for (; i + 4 <= tlen; i += 4) {
                    float32x4_t vs = vld1q_f32(scores + i);
                    uint32x4_t vm = vcgtq_f32(vs, vneg_lim);
                    float32x4_t e = vbslq_f32(vm, v2_fast_exp_f32x4(vsubq_f32(vs, vmx)), vzero);
                    vst1q_f32(scores + i, e);
                    vsum = vaddq_f32(vsum, e);
                }
                float tsum = vaddvq_f32(vsum);
                for (; i < tlen; i++) {
                    float e = (scores[i] > -1e29f) ? expf(scores[i] - new_m) : 0.0f;
                    scores[i] = e;
                    tsum += e;
                }
                m_run = new_m;
                l_run += tsum;

                for (int i2 = 0; i2 < tlen; i2++) {
                    float w = scores[i2];
                    if (w < 1e-12f) continue;
                    const int pk = v2_kv_phys_pos(kb + i2, ring_cap, ring_sinks);
                    const uint8_t *vh_raw = v_base + (size_t)pk * kv_rb + (size_t)kvh * kv_hb;
                    if (kv_type == 0) v2_axpy_f32_f16(oh, (const __fp16 *)vh_raw, w, HD);
                    else              v2_axpy_f32_q8_0(oh, vh_raw, w, HD);
                }
            }
        }
        const float inv = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
        v2_scale_f32_vec(oh, inv, HD);
    }
}

float g_v2_fd_o[V2_FD_MAX_SPLITS * V2_FD_MAX_NH * V2_FD_MAX_HD] __attribute__((aligned(64)));
float g_v2_fd_m[V2_FD_MAX_SPLITS * V2_FD_MAX_NH] __attribute__((aligned(64)));
float g_v2_fd_l[V2_FD_MAX_SPLITS * V2_FD_MAX_NH] __attribute__((aligned(64)));

typedef struct {
    const V2AttnCtx *ac;
    int              G;
    int              splits;
    int              seg_beg[2];
    int              seg_end[2];
    int              n_seg;
    int              total_kv;
} V2AttnM1GqaCtx;

static inline int v2_seg_kpos(const V2AttnM1GqaCtx *gc, int idx) {
    int len0 = gc->seg_end[0] - gc->seg_beg[0];
    if (idx < len0) return gc->seg_beg[0] + idx;
    return gc->seg_beg[1] + (idx - len0);
}

static void v2_attn_m1_gqa_task(int tid, int nt, void *p) {
    const V2AttnM1GqaCtx *gc = (const V2AttnM1GqaCtx *)p;
    const V2AttnCtx *c = gc->ac;
    const int NH = c->NH, NKV = c->NKV, HD = c->HD, gqa = NH / NKV;
    const int G = gc->G, splits = gc->splits, total_kv = gc->total_kv;
    const int kv_type = c->kv_type;
    const int ring_cap = c->kv_ring_cap, ring_sinks = c->kv_ring_sinks;
    const size_t kv_hb = v2_kv_head_bytes(HD, kv_type);
    const size_t kv_rb = (size_t)NKV * kv_hb;
    const uint8_t *k_base = (const uint8_t *)c->k_cache;
    const uint8_t *v_base = (const uint8_t *)c->v_cache;
    const float scale = c->scale;
    const int n_groups = NH / G;
    const int total_jobs = n_groups * splits;
    const float32x4_t vzero = vdupq_n_f32(0.0f);
    const float32x4_t vneg_lim = vdupq_n_f32(-1e29f);
    float scores[8][V2_F22_TILE] __attribute__((aligned(64)));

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
            qs[g] = c->q_all + (size_t)h * HD;
            os[g] = (splits == 1) ? (c->out_all + (size_t)h * HD) : (g_v2_fd_o + ((size_t)sp * NH + h) * HD);
            memset(os[g], 0, (size_t)HD * sizeof(float));
            m_run[g] = -1e30f;
            l_run[g] = 0.0f;
        }
        if (kv_lo >= kv_hi) {
            if (splits > 1) {
                for (int g = 0; g < G; g++) {
                    g_v2_fd_m[sp * NH + h0 + g] = -1e30f;
                    g_v2_fd_l[sp * NH + h0 + g] = 0.0f;
                }
            }
            continue;
        }
        for (int kb = kv_lo; kb < kv_hi; kb += V2_F22_TILE) {
            const int ke = (kb + V2_F22_TILE < kv_hi) ? (kb + V2_F22_TILE) : kv_hi;
            const int tlen = ke - kb;
            float tmx[8];
            for (int g = 0; g < G; g++) tmx[g] = -1e30f;
            for (int i = 0; i < tlen; i++) {
                const int kpos = v2_seg_kpos(gc, kb + i);
                const int pk = v2_kv_phys_pos(kpos, ring_cap, ring_sinks);
                const uint8_t *kh_raw = k_base + (size_t)pk * kv_rb + (size_t)kvh * kv_hb;
                float ds[8];
                if (kv_type == 1) {
                    if (G == 4)      v2_dot4_f32_q8_0(qs[0], qs[1], qs[2], qs[3], kh_raw, HD, ds);
                    else if (G == 2) v2_dot2_f32_q8_0(qs[0], qs[1], kh_raw, HD, ds);
                    else             v2_dot8_f32_q8_0(qs, kh_raw, HD, ds);
                } else {
                    v2_dotG_f32_f16(qs, G, (const __fp16 *)kh_raw, HD, ds);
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
                    v2_scale_f32_vec(os[g], alpha, HD);
                }
                float32x4_t vmx = vdupq_n_f32(new_m);
                float32x4_t vsum = vzero;
                int i = 0;
                for (; i + 4 <= tlen; i += 4) {
                    float32x4_t vs = vld1q_f32(scores[g] + i);
                    uint32x4_t vm = vcgtq_f32(vs, vneg_lim);
                    float32x4_t e = vbslq_f32(vm, v2_fast_exp_f32x4(vsubq_f32(vs, vmx)), vzero);
                    vst1q_f32(scores[g] + i, e);
                    vsum = vaddq_f32(vsum, e);
                }
                float tsum = vaddvq_f32(vsum);
                for (; i < tlen; i++) {
                    float e = (scores[g][i] > -1e29f) ? expf(scores[g][i] - new_m) : 0.0f;
                    scores[g][i] = e;
                    tsum += e;
                }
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
                const int kpos = v2_seg_kpos(gc, kb + i2);
                const int pk = v2_kv_phys_pos(kpos, ring_cap, ring_sinks);
                const uint8_t *vh_raw = v_base + (size_t)pk * kv_rb + (size_t)kvh * kv_hb;
                if (kv_type == 1) v2_axpyG_f32_q8_0(os, ws, G, vh_raw, HD);
                else              v2_axpyG_f32_f16(os, ws, G, (const __fp16 *)vh_raw, HD);
            }
        }
        if (splits == 1) {
            for (int g = 0; g < G; g++) {
                const float inv = (l_run[g] > 0.0f) ? (1.0f / l_run[g]) : 0.0f;
                v2_scale_f32_vec(os[g], inv, HD);
            }
        } else {
            for (int g = 0; g < G; g++) {
                g_v2_fd_m[sp * NH + h0 + g] = m_run[g];
                g_v2_fd_l[sp * NH + h0 + g] = l_run[g];
            }
        }
    }
}

void v2_fd_merge_heads(float *out_all, int NH, int HD, int splits) {
    for (int h = 0; h < NH; h++) {
        float m_all = -1e30f;
        for (int sp = 0; sp < splits; sp++) {
            if (g_v2_fd_l[sp * NH + h] > 0.0f && g_v2_fd_m[sp * NH + h] > m_all) {
                m_all = g_v2_fd_m[sp * NH + h];
            }
        }
        float *oh = out_all + (size_t)h * HD;
        memset(oh, 0, (size_t)HD * sizeof(float));
        float l_all = 0.0f;
        for (int sp = 0; sp < splits; sp++) {
            float ls = g_v2_fd_l[sp * NH + h];
            if (ls <= 0.0f) continue;
            float alpha = expf(g_v2_fd_m[sp * NH + h] - m_all);
            l_all += alpha * ls;
            const float *os = g_v2_fd_o + ((size_t)sp * NH + h) * HD;
            float32x4_t va = vdupq_n_f32(alpha);
            for (int d = 0; d < HD; d += 4) {
                vst1q_f32(oh + d, vfmaq_f32(vld1q_f32(oh + d), vld1q_f32(os + d), va));
            }
        }
        if (l_all > 0.0f) v2_scale_f32_vec(oh, 1.0f / l_all, HD);
    }
}

void v2_run_attn(V2AttnCtx *ac) {
    const int gqa = (ac->NKV > 0) ? (ac->NH / ac->NKV) : 1;
    if (ac->M == 1 && ac->attn_mode == 0 && gqa >= 2 &&
        ac->NH <= V2_FD_MAX_NH && ac->HD <= V2_FD_MAX_HD && (ac->HD & 7) == 0) {
        const int qpos = ac->pos0;
        const int sinks = (ac->swa_window > 0 && ac->kv_sinks > 0 && ac->kv_sinks < ac->swa_window && (qpos + 1) > ac->swa_window) ? ac->kv_sinks : 0;
        const int kstart = (ac->swa_window > 0 && qpos + 1 > ac->swa_window) ? (qpos + 1 - (ac->swa_window - sinks)) : 0;
        V2AttnM1GqaCtx gc;
        gc.ac = ac;
        gc.n_seg = 0;
        gc.total_kv = 0;
        if (sinks > 0) { gc.seg_beg[gc.n_seg] = 0; gc.seg_end[gc.n_seg] = sinks; gc.total_kv += sinks; gc.n_seg++; }
        if (kstart <= qpos) { gc.seg_beg[gc.n_seg] = kstart; gc.seg_end[gc.n_seg] = qpos + 1; gc.total_kv += (qpos + 1 - kstart); gc.n_seg++; }

        const int nt = v2_pool_active_nt();
        int G = 1, splits = 1;
        if ((gqa % 8) == 0 && gc.total_kv >= 512) {
            G = 8;
            int ng = ac->NH / 8;
            splits = (ng < nt) ? ((nt + ng - 1) / ng) : 1;
            if (splits > V2_FD_MAX_SPLITS) splits = V2_FD_MAX_SPLITS;
        } else if ((gqa % 4) == 0) {
            G = 4;
            int ng = ac->NH / 4;
            if (ng < nt && gc.total_kv >= 512) {
                splits = (nt + ng - 1) / ng;
                if (splits > V2_FD_MAX_SPLITS) splits = V2_FD_MAX_SPLITS;
            }
        } else if ((gqa % 2) == 0) {
            G = 2;
            int ng = ac->NH / 2;
            if (ng < nt && gc.total_kv >= 512) {
                splits = (nt + ng - 1) / ng;
                if (splits > V2_FD_MAX_SPLITS) splits = V2_FD_MAX_SPLITS;
            }
        }
        if (G >= 2 && (ac->NH / G) * splits < nt) {
            if ((gqa % 2) == 0 && (ac->NH / 2) >= nt) { G = 2; splits = 1; }
            else { G = 1; splits = 1; }
        }
        if (G >= 2 && (splits == 1 || gc.total_kv >= splits * 128)) {
            gc.G = G;
            gc.splits = splits;
            if (v2_pool_active_nt() > 1) v2_parallel(v2_attn_m1_gqa_task, &gc);
            else v2_attn_m1_gqa_task(0, 1, &gc);
            if (splits > 1) v2_fd_merge_heads(ac->out_all, ac->NH, ac->HD, splits);
            return;
        }
    }
    if (v2_pool_active_nt() > 1) v2_parallel(v2_attn_task, ac);
    else v2_attn_task(0, 1, ac);
}

int tripi_v2_attn_f16_run_masked(
    const float *q_all, const uint16_t *k_cache, const uint16_t *v_cache,
    float *out_all, int NH, int NKV, int HD, int M, int pos0,
    int swa_window, float scale, int kv_sinks, int q_stride,
    int attn_mode, const uint8_t *block_mask
) {
    if (!q_all || !k_cache || !v_cache || !out_all) return -1;
    if (NH <= 0 || NKV <= 0 || (NH % NKV) != 0 || HD <= 0 || (HD & 7) != 0 || M <= 0 || pos0 < 0) return -1;
    if (attn_mode < 0 || attn_mode > 2) return -1;
    if (attn_mode == 2 && !block_mask) return -1;
    V2AttnCtx ac = {
        q_all, (const __fp16 *)k_cache, (const __fp16 *)v_cache, out_all,
        NH, NKV, HD, M, pos0, swa_window, scale, kv_sinks, q_stride,
        attn_mode, (attn_mode == 2) ? block_mask : NULL, (attn_mode == 2) ? M : 0,
        0, 0, 0
    };
    v2_run_attn(&ac);
    return 0;
}

int tripi_v2_attn_f16_run(
    const float *q_all, const uint16_t *k_cache, const uint16_t *v_cache,
    float *out_all, int NH, int NKV, int HD, int M, int pos0,
    int swa_window, float scale, int kv_sinks, int q_stride
) {
    return tripi_v2_attn_f16_run_masked(
        q_all, k_cache, v_cache, out_all, NH, NKV, HD, M, pos0,
        swa_window, scale, kv_sinks, q_stride, 0, NULL
    );
}
