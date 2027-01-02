/*
 * tripi_v4_spec.c - Speculative Verification, Aux Hidden Capture, Lossless
 *                   GDN/ShortConv/ZAYA Snapshot/Restore/Commit, SoloSpec
 *                   LoRA/Masks/Path-Commit, Native 1-Layer MTP Drafter, and
 *                   Continuous Batching (B=1..8) Multi-Slot Engine for
 *                   TriPiV4Moe.
 *
 * ZERO file-scope mutable globals, ZERO TLS bindings, ZERO abort()/exit().
 * Dual-platform: ARMv9.2 NEON on AArch64 + clean portable C11 on x86_64.
 */
#include "tripi_v4_moe_internal.h"
#include "tripi_qwen4_mhsp.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

/* ============================================================================
 * 1. Aux Hidden-State Capture (DSpark / DFlash / LoopRes)
 * ============================================================================ */

void tripi_v4_moe_set_aux_layers(TriPiV4Moe *m, const int32_t *layer_ids, int n_aux) {
    if (!m || !m->active) return;
    if (n_aux < 0) n_aux = 0;
    if (n_aux > 16) n_aux = 16;
    if (n_aux > 0 && !layer_ids) return;
    m->n_aux = n_aux;
    for (int i = 0; i < n_aux; i++) m->aux_layers[i] = layer_ids[i];
    if (n_aux > 0 && !m->aux_buf) {
        m->aux_buf = (float *)v4_aligned_alloc((size_t)m->max_pf * 16u * (size_t)m->spec.H * sizeof(float));
        if (!m->aux_buf) {
            m->n_aux = 0;
            m->stream_last_err = -12;
        }
    }
}

int tripi_v4_moe_get_aux(const TriPiV4Moe *m, float *out_aux, int n_rows) {
    if (!m || !m->active || m->n_aux <= 0 || !m->aux_buf || !out_aux || n_rows <= 0) return 0;
    if (n_rows > m->max_pf) n_rows = m->max_pf;
    memcpy(out_aux, m->aux_buf, (size_t)n_rows * (size_t)m->n_aux * (size_t)m->spec.H * sizeof(float));
    return n_rows;
}

/* ============================================================================
 * 2. SoloSpec Per-Layer LoRA & Custom Attention / RoPE / GDN Tree Masks
 * ============================================================================ */

void v4_moe_int_apply_solospec_lora(
    TriPiV4Moe *m, int layer, const float *o_in, int wo_k, int n, float *dst, int dst_stride
) {
    if (!m || !m->ss_lora_active || m->ss_lora_row0 >= m->ss_lora_row1) return;
    if (layer < 0 || layer >= m->ss_lora_nl || !m->ss_lora_a || !m->ss_lora_b) return;
    const uint8_t *wa = m->ss_lora_a[layer];
    const uint8_t *wb = m->ss_lora_b[layer];
    if (!wa || !wb || wo_k != m->ss_lora_wo_k) return;
    int r0 = m->ss_lora_row0;
    int r1 = m->ss_lora_row1;
    if (r0 < 0) r0 = 0;
    if (r1 > n) r1 = n;
    int nr = r1 - r0;
    if (nr <= 0 || nr > TRIPI_V4_MOE_SPEC_MAX_M) return;
    const int rank = m->ss_lora_rank;
    const int H = m->spec.H;
    v4_linear_batch(m->rt, &m->abuf, wa, m->ss_lora_fmt, rank, wo_k, nr,
                    o_in + (size_t)r0 * (size_t)wo_k, m->ss_lora_mid, rank);
    v4_linear_batch(m->rt, &m->abuf, wb, m->ss_lora_fmt, H, rank, nr,
                    m->ss_lora_mid, m->ss_lora_out, H);
    const float sc = m->ss_lora_scale;
    for (int t = 0; t < nr; t++) {
        v4_add_vec_scaled_f32(dst + (size_t)(r0 + t) * (size_t)dst_stride,
                              m->ss_lora_out + (size_t)t * (size_t)H, H, sc);
    }
}

int tripi_v4_moe_set_solospec_lora(
    TriPiV4Moe *m, int nl, int rank, int wo_k, float scale, int fmt,
    const uint8_t *const *lora_a, const uint8_t *const *lora_b
) {
    if (!m || !m->active) return -1;
    free(m->ss_lora_a);   m->ss_lora_a   = NULL;
    free(m->ss_lora_b);   m->ss_lora_b   = NULL;
    free(m->ss_lora_mid); m->ss_lora_mid = NULL;
    free(m->ss_lora_out); m->ss_lora_out = NULL;
    m->ss_lora_active = 0;
    m->ss_lora_nl     = 0;
    m->ss_lora_rank   = 0;
    m->ss_lora_wo_k   = 0;
    m->ss_lora_row0   = 0;
    m->ss_lora_row1   = 0;
    if (nl <= 0 || rank <= 0 || !lora_a || !lora_b) return 0;
    if (nl > m->spec.nl || rank > TRIPI_V4_MAX_K || wo_k <= 0 || wo_k > TRIPI_V4_MAX_K) return -1;
    if (fmt != TRIPI_GGML_BF16 && fmt != TRIPI_GGML_F32) return -1;
    m->ss_lora_a   = (const uint8_t **)calloc((size_t)nl, sizeof(const uint8_t *));
    m->ss_lora_b   = (const uint8_t **)calloc((size_t)nl, sizeof(const uint8_t *));
    m->ss_lora_mid = (float *)v4_aligned_alloc((size_t)TRIPI_V4_MOE_SPEC_MAX_M * (size_t)rank * sizeof(float));
    m->ss_lora_out = (float *)v4_aligned_alloc((size_t)TRIPI_V4_MOE_SPEC_MAX_M * (size_t)m->spec.H * sizeof(float));
    if (!m->ss_lora_a || !m->ss_lora_b || !m->ss_lora_mid || !m->ss_lora_out) {
        free(m->ss_lora_a);   m->ss_lora_a   = NULL;
        free(m->ss_lora_b);   m->ss_lora_b   = NULL;
        free(m->ss_lora_mid); m->ss_lora_mid = NULL;
        free(m->ss_lora_out); m->ss_lora_out = NULL;
        return -1;
    }
    for (int l = 0; l < nl; l++) {
        m->ss_lora_a[l] = lora_a[l];
        m->ss_lora_b[l] = lora_b[l];
    }
    m->ss_lora_nl     = nl;
    m->ss_lora_rank   = rank;
    m->ss_lora_wo_k   = wo_k;
    m->ss_lora_fmt    = fmt;
    m->ss_lora_scale  = scale;
    m->ss_lora_active = 1;
    return 0;
}

void tripi_v4_moe_set_solospec_lora_rows(TriPiV4Moe *m, int row0, int row1) {
    if (!m || !m->active) return;
    if (row0 < 0) row0 = 0;
    if (row1 < row0) row1 = row0;
    if (row1 > TRIPI_V4_MOE_SPEC_MAX_M) row1 = TRIPI_V4_MOE_SPEC_MAX_M;
    m->ss_lora_row0 = row0;
    m->ss_lora_row1 = row1;
}

int tripi_v4_moe_set_solospec_mask(
    TriPiV4Moe *m, int attn_mode, int n_rows,
    const uint8_t *block_mask, const int32_t *pos_ids, const int32_t *gdn_parents
) {
    if (!m || !m->active) return -1;
    if (attn_mode == 0 && n_rows == 0 && !block_mask && !pos_ids && !gdn_parents) {
        m->ss_attn_mode       = 0;
        m->ss_n_rows          = 0;
        m->ss_has_pos_ids     = 0;
        m->ss_has_gdn_parents = 0;
        return 0;
    }
    if (attn_mode < 0 || attn_mode > 2 || n_rows <= 0 || n_rows > TRIPI_V4_MOE_SPEC_MAX_M) return -1;
    if (attn_mode == 2 && !block_mask) return -1;
    if (gdn_parents) {
        for (int t = 0; t < n_rows; t++) {
            if (gdn_parents[t] < -1 || gdn_parents[t] >= t) return -1;
        }
    }
    m->ss_attn_mode = attn_mode;
    m->ss_n_rows    = n_rows;
    if (attn_mode == 2) {
        memcpy(m->ss_block_mask, block_mask, (size_t)n_rows * (size_t)n_rows);
    }
    if (pos_ids) {
        memcpy(m->ss_pos_ids, pos_ids, (size_t)n_rows * sizeof(int32_t));
        m->ss_has_pos_ids = 1;
    } else {
        m->ss_has_pos_ids = 0;
    }
    if (gdn_parents) {
        memcpy(m->ss_gdn_parents, gdn_parents, (size_t)n_rows * sizeof(int32_t));
        m->ss_has_gdn_parents = 1;
    } else {
        m->ss_has_gdn_parents = 0;
    }
    return 0;
}

/* ============================================================================
 * 3. Speculative Capture, Multi-Row Verify & Lossless State Snapshot/Commit
 * ============================================================================ */

void v4_moe_int_free_spec_and_snap(TriPiV4Moe *m, int n_slots) {
    if (!m) return;
    if (m->conv_snap) {
        for (int l = 0; l < n_slots; l++) free(m->conv_snap[l]);
        free(m->conv_snap);
        m->conv_snap = NULL;
    }
    if (m->gdn_snap) {
        for (int l = 0; l < n_slots; l++) free(m->gdn_snap[l]);
        free(m->gdn_snap);
        m->gdn_snap = NULL;
    }
    if (m->spec_conv_in) {
        for (int l = 0; l < n_slots; l++) {
            free(m->spec_conv_in[l]);
            if (m->spec_gdn_qkv)   free(m->spec_gdn_qkv[l]);
            if (m->spec_gdn_alpha) free(m->spec_gdn_alpha[l]);
            if (m->spec_gdn_beta)  free(m->spec_gdn_beta[l]);
        }
        free(m->spec_conv_in);   m->spec_conv_in   = NULL;
        free(m->spec_gdn_qkv);   m->spec_gdn_qkv   = NULL;
        free(m->spec_gdn_alpha); m->spec_gdn_alpha = NULL;
        free(m->spec_gdn_beta);  m->spec_gdn_beta  = NULL;
    }
    m->spec_cap              = 0;
    m->gdn_spec_active       = 0;
    m->gdn_spec_written      = 0;
    m->in_verify             = 0;
    m->spec_capture          = 0;
    m->next_verify_keep_rows = 0;
    m->spec_keep_rows        = 0;
    m->spec_exact_replay     = 0;
}

/* Returns: 0 = no recurrent layers, 1 = capture ready, -1 = invalid M_tok or OOM */
int v4_moe_int_ensure_spec_capture(TriPiV4Moe *m, int M_tok) {
    if (!m || !m->active || M_tok <= 0 || M_tok > TRIPI_V4_MOE_SPEC_MAX_M) return -1;
    const TriPiV4MoeSpec *s = &m->spec;
    int has_rec = 0;
    for (int l = 0; l < s->nl; l++) {
        if (m->layers[l].is_conv >= 1) { has_rec = 1; break; }
    }
    if (!has_rec) return 0;
    int want = (M_tok <= 16) ? 16 : ((M_tok <= 32) ? 32 : TRIPI_V4_MOE_SPEC_MAX_M);
    if (m->spec_cap >= want && m->spec_conv_in) return 1;

    const int nl = v4_moe_nl_mem(m);
    const int gdn_c = (s->gdn_nv > 0) ? (2 * s->gdn_nk * s->gdn_dk + s->gdn_nv * s->gdn_dv) : 0;
    float **n_ci    = (float **)calloc((size_t)nl, sizeof(float *));
    float **n_qkv   = (float **)calloc((size_t)nl, sizeof(float *));
    float **n_alpha = (float **)calloc((size_t)nl, sizeof(float *));
    float **n_beta  = (float **)calloc((size_t)nl, sizeof(float *));
    if (!n_ci || !n_qkv || !n_alpha || !n_beta) goto oom;

    for (int l = 0; l < nl; l++) {
        const int pl = v4_moe_phys_layer(m, l);
        if (m->layers[pl].is_conv == 1) {
            n_ci[l] = (float *)v4_aligned_alloc((size_t)want * 3u * (size_t)s->H * sizeof(float));
            if (!n_ci[l]) goto oom;
        } else if (m->layers[pl].is_conv == 2) {
            n_ci[l]    = (float *)v4_aligned_alloc((size_t)want * (size_t)gdn_c * sizeof(float));
            n_qkv[l]   = (float *)v4_aligned_alloc((size_t)want * (size_t)gdn_c * sizeof(float));
            n_alpha[l] = (float *)v4_aligned_alloc((size_t)want * (size_t)s->gdn_nv * sizeof(float));
            n_beta[l]  = (float *)v4_aligned_alloc((size_t)want * (size_t)s->gdn_nv * sizeof(float));
            if (!n_ci[l] || !n_qkv[l] || !n_alpha[l] || !n_beta[l]) goto oom;
        }
    }

    if (m->spec_conv_in) {
        for (int l = 0; l < nl; l++) {
            free(m->spec_conv_in[l]);
            if (m->spec_gdn_qkv)   free(m->spec_gdn_qkv[l]);
            if (m->spec_gdn_alpha) free(m->spec_gdn_alpha[l]);
            if (m->spec_gdn_beta)  free(m->spec_gdn_beta[l]);
        }
        free(m->spec_conv_in);
        free(m->spec_gdn_qkv);
        free(m->spec_gdn_alpha);
        free(m->spec_gdn_beta);
    }
    m->spec_conv_in   = n_ci;
    m->spec_gdn_qkv   = n_qkv;
    m->spec_gdn_alpha = n_alpha;
    m->spec_gdn_beta  = n_beta;
    m->spec_cap       = want;
    return 1;

oom:
    for (int l = 0; l < nl; l++) {
        if (n_ci)    free(n_ci[l]);
        if (n_qkv)   free(n_qkv[l]);
        if (n_alpha) free(n_alpha[l]);
        if (n_beta)  free(n_beta[l]);
    }
    free(n_ci); free(n_qkv); free(n_alpha); free(n_beta);
    return -1;
}

int tripi_v4_moe_set_spec_capture(TriPiV4Moe *m, int enable, int M_tok) {
    if (!m || !m->active) return -1;
    if (!enable) {
        m->spec_capture          = 0;
        m->in_verify             = 0;
        m->next_verify_keep_rows = 0;
        m->spec_keep_rows        = 0;
        m->spec_exact_replay     = 0;
        return 0;
    }
    if (enable == 2) {
        m->in_verify    = 1;
        m->spec_capture = 0;
        return 0;
    }
    int rc = v4_moe_int_ensure_spec_capture(m, M_tok);
    if (rc < 0) {
        m->stream_last_err = -12;
        return -1;
    }
    m->in_verify    = 1;
    m->spec_capture = (rc > 0) ? 1 : 0;
    return 0;
}

void tripi_v4_moe_set_next_verify_keep_rows(TriPiV4Moe *m, int keep_rows) {
    if (!m || !m->active) return;
    if (keep_rows >= 2) {
        m->next_verify_keep_rows = keep_rows;
    } else if (keep_rows < 0) {
        m->next_verify_keep_rows = TRIPI_SPEC_MOE_KEEP_EXACT_REPLAY;
    } else {
        m->next_verify_keep_rows = 0;
    }
}

void tripi_v4_moe_verify_batch(
    TriPiV4Moe *m, const int32_t *ids, int M_tok, int pos0,
    int32_t *out_argmax, float *out_h_norm_opt
) {
    if (!m || !m->active) return;
    const TriPiV4MoeSpec *s = &m->spec;
    int req_keep = m->next_verify_keep_rows;
    m->next_verify_keep_rows = 0;
    if (!ids || M_tok <= 0) {
        m->spec_keep_rows = 0;
        m->spec_exact_replay = 0;
        return;
    }
    if (M_tok > m->max_pf) M_tok = m->max_pf;
    int sc_rc = v4_moe_int_ensure_spec_capture(m, M_tok);
    if (sc_rc < 0) {
        m->stream_last_err = -12;
        m->spec_keep_rows = 0;
        m->spec_exact_replay = 0;
        return;
    }
    m->spec_capture      = (sc_rc > 0) ? 1 : 0;
    m->in_verify         = 1;
    m->spec_exact_replay = (req_keep < 0) ? 1 : 0;
    m->spec_keep_rows    = (s->NE > 0 && req_keep >= 2 && req_keep < M_tok) ? req_keep : 0;

    double t_vb0 = v4_now_ms();
    v4_moe_int_forward_chunk_ex(m, ids, NULL, M_tok, pos0);
    m->prof.verify_body_s += (v4_now_ms() - t_vb0) * 1e-3;
    m->spec_keep_rows    = 0;
    m->spec_exact_replay = 0;
    m->in_verify         = 0;
    m->spec_capture      = 0;

    if (m->stream_last_err != 0) {
        if (out_argmax) {
            for (int i = 0; i < M_tok; i++) out_argmax[i] = -1;
        }
        return;
    }
    if (!m->loopres_active && m->n_aux > 0 && m->aux_buf) {
        const int nl_end = v4_moe_nl_mem(m);
        for (int ai = 0; ai < m->n_aux; ai++) {
            if (m->aux_layers[ai] == nl_end) {
                for (int t = 0; t < M_tok; t++) {
                    memcpy(m->aux_buf + ((size_t)t * (size_t)m->n_aux + (size_t)ai) * (size_t)s->H,
                           m->x_buf + (size_t)t * (size_t)s->H, (size_t)s->H * sizeof(float));
                }
            }
        }
    }
    for (int t = 0; t < M_tok; t++) {
        v4_rmsnorm(m->x_buf + (size_t)t * (size_t)s->H, s->out_norm, s->H, s->eps,
                   m->h_buf + (size_t)t * (size_t)s->H);
    }
    if (out_h_norm_opt) {
        memcpy(out_h_norm_opt, m->h_buf, (size_t)M_tok * (size_t)s->H * sizeof(float));
    }
    if (out_argmax) {
        double t_vh0 = v4_now_ms();
        const float *h_in = m->h_buf;
        if (m->hdmd_block_size > 0 && (m->hdmd_global_mask & TRIPI_V4_HDMD_OUTPUT)) {
            v4_moe_int_hdmd_transform_batch(m, m->h_buf, m->hdmd_buf, M_tok, s->H, 0, 0, 0);
            h_in = m->hdmd_buf;
        }
        v4_run_head_batch_argmax(m->rt, &m->abuf, s->output_w, s->output_type, s->vocab, s->H,
                                 h_in, M_tok, out_argmax);
        m->prof.verify_head_s += (v4_now_ms() - t_vh0) * 1e-3;
    }
}

void tripi_v4_moe_snapshot_state(TriPiV4Moe *m) {
    if (!m || !m->active) return;
    const TriPiV4MoeSpec *s = &m->spec;
    const int nl_mem = v4_moe_nl_mem(m);
    const int gdn_c = (s->gdn_nv > 0) ? (2 * s->gdn_nk * s->gdn_dk + s->gdn_nv * s->gdn_dv) : 0;
    const size_t gdn_sz   = (s->gdn_nv > 0) ? ((size_t)s->gdn_nv * (size_t)s->gdn_dk * (size_t)s->gdn_dv * sizeof(float)) : 0u;
    const size_t conv2_sz = (s->gdn_nv > 0 && s->gdn_dconv > 1) ? ((size_t)(s->gdn_dconv - 1) * (size_t)gdn_c * sizeof(float)) : 0u;
    const size_t conv1_sz = (size_t)m->shortconv_k_state * (size_t)s->H * sizeof(float);
    const size_t conv3_sz = (size_t)m->cca_state_floats * sizeof(float);

    if (!m->conv_snap) m->conv_snap = (float **)calloc((size_t)nl_mem, sizeof(float *));
    if (!m->gdn_snap)  m->gdn_snap  = (float **)calloc((size_t)nl_mem, sizeof(float *));
    if (!m->conv_snap || !m->gdn_snap) {
        m->stream_last_err = -12;
        return;
    }
    for (int l = 0; l < nl_mem; l++) {
        const int pl = v4_moe_phys_layer(m, l);
        if (m->layers[pl].is_conv == 1 && m->conv_state[l]) {
            if (!m->conv_snap[l]) m->conv_snap[l] = (float *)v4_aligned_alloc(conv1_sz);
            if (!m->conv_snap[l]) { m->stream_last_err = -12; return; }
            memcpy(m->conv_snap[l], m->conv_state[l], conv1_sz);
        } else if (m->layers[pl].is_conv == 3 && m->conv_state[l]) {
            if (!m->conv_snap[l]) m->conv_snap[l] = (float *)v4_aligned_alloc(conv3_sz);
            if (!m->conv_snap[l]) { m->stream_last_err = -12; return; }
            memcpy(m->conv_snap[l], m->conv_state[l], conv3_sz);
        } else if (m->layers[pl].is_conv == 2) {
            if (m->conv_state[l] && conv2_sz > 0u) {
                if (!m->conv_snap[l]) m->conv_snap[l] = (float *)v4_aligned_alloc(conv2_sz);
                if (!m->conv_snap[l]) { m->stream_last_err = -12; return; }
                memcpy(m->conv_snap[l], m->conv_state[l], conv2_sz);
            }
            if (m->gdn_state[l] && gdn_sz > 0u) {
                if (!m->gdn_snap[l]) {
                    m->gdn_snap[l] = (float *)v4_aligned_alloc(gdn_sz);
                    if (!m->gdn_snap[l]) { m->stream_last_err = -12; return; }
                    memset(m->gdn_snap[l], 0, gdn_sz);
                }
            }
        }
    }
    m->gdn_spec_active       = 1;
    m->gdn_spec_written      = 0;
    m->next_verify_keep_rows = 0;
    m->spec_keep_rows        = 0;
    m->spec_exact_replay     = 0;
    v4_moe_int_kv_page_invalidate_all(m);
}

void tripi_v4_moe_restore_state(TriPiV4Moe *m) {
    if (!m || !m->active) return;
    const TriPiV4MoeSpec *s = &m->spec;
    const int nl_mem = v4_moe_nl_mem(m);
    const int gdn_c = (s->gdn_nv > 0) ? (2 * s->gdn_nk * s->gdn_dk + s->gdn_nv * s->gdn_dv) : 0;
    const size_t gdn_sz   = (s->gdn_nv > 0) ? ((size_t)s->gdn_nv * (size_t)s->gdn_dk * (size_t)s->gdn_dv * sizeof(float)) : 0u;
    const size_t conv2_sz = (s->gdn_nv > 0 && s->gdn_dconv > 1) ? ((size_t)(s->gdn_dconv - 1) * (size_t)gdn_c * sizeof(float)) : 0u;
    const size_t conv1_sz = (size_t)m->shortconv_k_state * (size_t)s->H * sizeof(float);
    const size_t conv3_sz = (size_t)m->cca_state_floats * sizeof(float);

    for (int l = 0; l < nl_mem; l++) {
        const int pl = v4_moe_phys_layer(m, l);
        if (m->layers[pl].is_conv == 1 && m->conv_state[l] && m->conv_snap && m->conv_snap[l]) {
            memcpy(m->conv_state[l], m->conv_snap[l], conv1_sz);
        } else if (m->layers[pl].is_conv == 3 && m->conv_state[l] && m->conv_snap && m->conv_snap[l]) {
            memcpy(m->conv_state[l], m->conv_snap[l], conv3_sz);
        } else if (m->layers[pl].is_conv == 2) {
            if (m->conv_state[l] && m->conv_snap && m->conv_snap[l]) {
                memcpy(m->conv_state[l], m->conv_snap[l], conv2_sz);
            }
            if (!m->gdn_spec_active && m->gdn_state[l] && m->gdn_snap && m->gdn_snap[l]) {
                memcpy(m->gdn_state[l], m->gdn_snap[l], gdn_sz);
            }
        }
    }
    m->gdn_spec_written      = 0;
    m->next_verify_keep_rows = 0;
    m->spec_keep_rows        = 0;
    m->spec_exact_replay     = 0;
    v4_moe_int_kv_page_invalidate_all(m);
}

static void v4_shortconv_replay_rows(
    float *conv_state, int k_st, int H, const float *spec_conv_in,
    int n_rows, const int32_t *node_path_opt, int max_u
) {
    if (!conv_state || k_st <= 0 || H <= 0 || !spec_conv_in || n_rows <= 0) return;
    for (int j = 0; j < n_rows; j++) {
        const int u = node_path_opt ? node_path_opt[j] : j;
        if (u < 0 || u >= max_u) continue;
        const float *bcg = spec_conv_in + (size_t)u * (size_t)(3 * H);
        const float *bv = bcg, *gv = bcg + 2 * H;
        for (int k = 0; k + 1 < k_st; k++) {
            memcpy(conv_state + (size_t)k * (size_t)H,
                   conv_state + (size_t)(k + 1) * (size_t)H, (size_t)H * sizeof(float));
        }
        float *st_last = conv_state + (size_t)(k_st - 1) * (size_t)H;
        int d = 0;
#if defined(__aarch64__)
        for (; d + 4 <= H; d += 4) {
            vst1q_f32(st_last + d, vmulq_f32(vld1q_f32(bv + d), vld1q_f32(gv + d)));
        }
#endif
        for (; d < H; d++) st_last[d] = bv[d] * gv[d];
    }
}

void tripi_v4_moe_commit_spec_state(
    TriPiV4Moe *m, const int32_t *accepted_ids, int pos0, int n_acc, int M_verified
) {
    if (!m || !m->active) return;
    v4_moe_int_kv_page_invalidate_all(m);
    const TriPiV4MoeSpec *s = &m->spec;
    const int nl_mem = v4_moe_nl_mem(m);

    if (n_acc >= M_verified) {
        m->prof.commit_full_accept++;
        if (m->gdn_spec_active && m->gdn_spec_written && m->gdn_snap) {
            for (int l = 0; l < nl_mem; l++) {
                const int pl = v4_moe_phys_layer(m, l);
                if (m->layers[pl].is_conv == 2 && m->gdn_state[l] && m->gdn_snap[l]) {
                    float *tmp = m->gdn_state[l];
                    m->gdn_state[l] = m->gdn_snap[l];
                    m->gdn_snap[l]  = tmp;
                }
            }
        }
        m->gdn_spec_active  = 0;
        m->gdn_spec_written = 0;
        return;
    }

    int has_rec = 0;
    for (int l = 0; l < s->nl; l++) {
        if (m->layers[l].is_conv >= 1) { has_rec = 1; break; }
    }
    if (!has_rec) {
        m->gdn_spec_active  = 0;
        m->gdn_spec_written = 0;
        return;
    }

    tripi_v4_moe_restore_state(m);
    m->gdn_spec_active  = 0;
    m->gdn_spec_written = 0;
    if (n_acc <= 0) return;

    if (M_verified <= m->spec_cap && m->spec_conv_in) {
        m->prof.commit_fast_replay++;
        const int H = s->H;
        const int NK = s->gdn_nk, NV = s->gdn_nv, DK = s->gdn_dk, DV = s->gdn_dv;
        const int gdn_c = (NV > 0) ? (2 * NK * DK + NV * DV) : 0;
        for (int l = 0; l < nl_mem; l++) {
            const TriPiV4MoeLayer *L = &m->layers[v4_moe_phys_layer(m, l)];
            if (L->is_conv == 1 && m->spec_conv_in[l]) {
                v4_shortconv_replay_rows(m->conv_state[l], m->shortconv_k_state, H,
                                         m->spec_conv_in[l], n_acc, NULL, m->spec_cap);
            } else if (L->is_conv == 3 && m->zaya_spec_qk && m->zaya_spec_qk[l]) {
                const int n_qk = m->cca_qk_dim, v_half = m->cca_v_half;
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
            } else if (L->is_conv == 2 && m->spec_conv_in[l] && m->spec_gdn_qkv[l]) {
                const int keep = s->gdn_dconv - 1;
                if (keep > 0 && m->conv_state[l]) {
                    for (int t = 0; t < n_acc; t++) {
                        const float *raw = m->spec_conv_in[l] + (size_t)t * (size_t)gdn_c;
                        for (int k = 0; k + 1 < keep; k++) {
                            memcpy(m->conv_state[l] + (size_t)k * (size_t)gdn_c,
                                   m->conv_state[l] + (size_t)(k + 1) * (size_t)gdn_c,
                                   (size_t)gdn_c * sizeof(float));
                        }
                        memcpy(m->conv_state[l] + (size_t)(keep - 1) * (size_t)gdn_c,
                               raw, (size_t)gdn_c * sizeof(float));
                    }
                }
                v4_moe_int_gdn_replay_state(m, L, m->gdn_state[l], n_acc, NK, NV, DK, DV, gdn_c,
                                            m->spec_gdn_qkv[l], m->spec_gdn_alpha[l], m->spec_gdn_beta[l], NULL);
            }
        }
        return;
    }

    m->prof.commit_full_fallback++;
    if (accepted_ids) v4_moe_int_forward_chunk_ex(m, accepted_ids, NULL, n_acc, pos0);
}

void tripi_v4_moe_commit_spec_path(TriPiV4Moe *m, const int32_t *node_path, int pos0, int path_len) {
    if (!m || !m->active || !node_path || pos0 < 0 || path_len <= 0) return;
    v4_moe_int_kv_page_invalidate_all(m);
    const TriPiV4MoeSpec *s = &m->spec;
    const int nl_mem = v4_moe_nl_mem(m);
    const size_t kv_rb = v4_kv_row_bytes(s->NKV, s->HD, m->kv_type);
    const int NK = s->gdn_nk, NV = s->gdn_nv, DK = s->gdn_dk, DV = s->gdn_dv;
    const int gdn_c = (NV > 0) ? (2 * NK * DK + NV * DV) : 0;

    int safe_inplace = 1;
    for (int j = 0; j < path_len; j++) {
        if (node_path[j] < j) { safe_inplace = 0; break; }
    }
    uint8_t *kv_tmp = NULL;
    if (!safe_inplace) {
        kv_tmp = (uint8_t *)v4_aligned_alloc(2u * (size_t)path_len * kv_rb);
        if (!kv_tmp) {
            m->stream_last_err = -12;
            return;
        }
    }

    if (m->gdn_spec_active) {
        tripi_v4_moe_restore_state(m);
        m->gdn_spec_active  = 0;
        m->gdn_spec_written = 0;
    }

    for (int l = 0; l < nl_mem; l++) {
        const TriPiV4MoeLayer *L = &m->layers[v4_moe_phys_layer(m, l)];
        if (v4_moe_layer_has_kv(L->is_conv) && m->k_cache[l] && m->v_cache[l]) {
            const int rcap   = v4_moe_layer_rcap(m, L);
            const int rsinks = v4_moe_layer_rsinks(m, L);
            if (safe_inplace) {
                for (int j = 0; j < path_len; j++) {
                    const int src = node_path[j];
                    if (src == j) continue;
                    const int pd = v4_kv_phys_pos(pos0 + j, rcap, rsinks);
                    const int ps = v4_kv_phys_pos(pos0 + src, rcap, rsinks);
                    memcpy(m->k_cache[l] + (size_t)pd * kv_rb, m->k_cache[l] + (size_t)ps * kv_rb, kv_rb);
                    memcpy(m->v_cache[l] + (size_t)pd * kv_rb, m->v_cache[l] + (size_t)ps * kv_rb, kv_rb);
                }
            } else if (kv_tmp) {
                uint8_t *ktmp = kv_tmp;
                uint8_t *vtmp = kv_tmp + (size_t)path_len * kv_rb;
                for (int j = 0; j < path_len; j++) {
                    const int ps = v4_kv_phys_pos(pos0 + node_path[j], rcap, rsinks);
                    memcpy(ktmp + (size_t)j * kv_rb, m->k_cache[l] + (size_t)ps * kv_rb, kv_rb);
                    memcpy(vtmp + (size_t)j * kv_rb, m->v_cache[l] + (size_t)ps * kv_rb, kv_rb);
                }
                for (int j = 0; j < path_len; j++) {
                    const int pd = v4_kv_phys_pos(pos0 + j, rcap, rsinks);
                    memcpy(m->k_cache[l] + (size_t)pd * kv_rb, ktmp + (size_t)j * kv_rb, kv_rb);
                    memcpy(m->v_cache[l] + (size_t)pd * kv_rb, vtmp + (size_t)j * kv_rb, kv_rb);
                }
            }
            if (L->is_conv == 3 && m->zaya_spec_qk && m->zaya_spec_qk[l]) {
                const int n_qk = m->cca_qk_dim, v_half = m->cca_v_half;
                float *hist0 = m->conv_state[l];
                float *hist1 = hist0 + n_qk;
                float *v_st  = hist1 + n_qk;
                for (int j = 0; j < path_len; j++) {
                    const int u = node_path[j];
                    if (u < 0 || u >= TRIPI_V4_MOE_SPEC_MAX_M) continue;
                    memcpy(hist0, hist1, (size_t)n_qk * sizeof(float));
                    memcpy(hist1, m->zaya_spec_qk[l] + (size_t)u * (size_t)n_qk, (size_t)n_qk * sizeof(float));
                    memcpy(v_st,  m->zaya_spec_vdel[l] + (size_t)u * (size_t)v_half, (size_t)v_half * sizeof(float));
                }
            }
        } else if (L->is_conv == 1 && m->spec_conv_in && m->spec_conv_in[l]) {
            v4_shortconv_replay_rows(m->conv_state[l], m->shortconv_k_state, s->H,
                                     m->spec_conv_in[l], path_len, node_path, m->spec_cap);
        } else if (L->is_conv == 2 && m->spec_conv_in && m->spec_conv_in[l] && m->spec_gdn_qkv && m->spec_gdn_qkv[l]) {
            const int keep = s->gdn_dconv - 1;
            int path_valid = 1;
            for (int j = 0; j < path_len; j++) {
                const int u = node_path[j];
                if (u < 0 || u >= m->spec_cap) { path_valid = 0; continue; }
                if (keep > 0 && m->conv_state[l]) {
                    const float *raw = m->spec_conv_in[l] + (size_t)u * (size_t)gdn_c;
                    for (int k = 0; k + 1 < keep; k++) {
                        memcpy(m->conv_state[l] + (size_t)k * (size_t)gdn_c,
                               m->conv_state[l] + (size_t)(k + 1) * (size_t)gdn_c,
                               (size_t)gdn_c * sizeof(float));
                    }
                    memcpy(m->conv_state[l] + (size_t)(keep - 1) * (size_t)gdn_c,
                           raw, (size_t)gdn_c * sizeof(float));
                }
            }
            if (path_valid) {
                v4_moe_int_gdn_replay_state(m, L, m->gdn_state[l], path_len, NK, NV, DK, DV, gdn_c,
                                            m->spec_gdn_qkv[l], m->spec_gdn_alpha[l], m->spec_gdn_beta[l], node_path);
            }
        }
    }
    free(kv_tmp);
}

/* ============================================================================
 * 4. Native 1-Layer MTP Drafter (Qwen3.5 / Qwen3.8 / Ternary-Bonsai-2.5)
 * ============================================================================ */

static void v4_moe_mtp_free_partial(TriPiV4Moe *m) {
    TriPiV4MoeMtp *mtp = &m->mtp;
    tripi_anon_kv_free(mtp->k_cache, mtp->kv_map_bytes);
    tripi_anon_kv_free(mtp->v_cache, mtp->kv_map_bytes);
    free(mtp->eh_in);
    free(mtp->x);
    free(mtp->e_tmp);
    free(mtp->h_last);
    free(mtp->h_rot);
    memset(mtp, 0, sizeof(*mtp));
}

void tripi_v4_moe_mtp_free(TriPiV4Moe *m) {
    if (!m || !m->mtp.active) return;
    v4_moe_mtp_free_partial(m);
}

int tripi_v4_moe_mtp_init(TriPiV4Moe *m, const TriPiV4MoeMtpSpec *spec) {
    if (!m) return -1;
    tripi_v4_moe_mtp_free(m);
    if (!m->active || !spec || m->spec.attn_q_gated == 2) return -1;
    if (spec->ff <= 0 || spec->ff > TRIPI_V4_MAX_K) return -1;
    if (spec->ff > m->max_dense_ff) {
        float *ng = (float *)v4_aligned_alloc((size_t)m->max_pf * (size_t)spec->ff * sizeof(float));
        float *nu = (float *)v4_aligned_alloc((size_t)m->max_pf * (size_t)spec->ff * sizeof(float));
        if (!ng || !nu) { free(ng); free(nu); return -1; }
        free(m->dense_gate); free(m->dense_up);
        m->dense_gate = ng;  m->dense_up = nu;
        m->max_dense_ff = spec->ff;
    }
    const size_t kv_row = (size_t)m->spec.NKV * (size_t)m->spec.HD;
    if ((size_t)m->spec.tmax > SIZE_MAX / (kv_row * sizeof(uint16_t))) return -1;
    const size_t kv_elems = (size_t)m->spec.tmax * kv_row;

    TriPiV4MoeMtp *mtp = &m->mtp;
    mtp->spec    = *spec;
    {
        size_t mb_k = 0u, mb_v = 0u;
        mtp->k_cache = (uint16_t *)tripi_anon_kv_alloc(kv_elems * sizeof(uint16_t), &mb_k);
        mtp->v_cache = (uint16_t *)tripi_anon_kv_alloc(kv_elems * sizeof(uint16_t), &mb_v);
        mtp->kv_map_bytes = mb_k ? mb_k : mb_v;
    }
    mtp->eh_in   = (float    *)v4_aligned_alloc((size_t)m->max_pf * 2u * (size_t)m->spec.H * sizeof(float));
    mtp->x       = (float    *)v4_aligned_alloc((size_t)m->max_pf * (size_t)m->spec.H * sizeof(float));
    mtp->e_tmp   = (float    *)v4_aligned_alloc((size_t)m->spec.H * sizeof(float));
    mtp->h_last  = (float    *)v4_aligned_alloc((size_t)m->spec.H * sizeof(float));
    mtp->h_rot   = (float    *)v4_aligned_alloc((size_t)m->spec.H * sizeof(float));
    if (!mtp->k_cache || !mtp->v_cache || !mtp->eh_in || !mtp->x ||
        !mtp->e_tmp || !mtp->h_last || !mtp->h_rot) {
        v4_moe_mtp_free_partial(m);
        return -1;
    }
    mtp->active = 1;
    return 0;
}

void tripi_v4_moe_mtp_reset_kv(TriPiV4Moe *m) {
    if (!m || !m->mtp.active) return;
    tripi_anon_kv_dontneed(m->mtp.k_cache, m->mtp.kv_map_bytes);
    tripi_anon_kv_dontneed(m->mtp.v_cache, m->mtp.kv_map_bytes);
}

int32_t tripi_v4_moe_mtp_step(
    TriPiV4Moe *m, const int32_t *toks, const float *h_in, int n, int pos0, int do_head, float *out_h_opt
) {
    if (!m || !m->mtp.active || !m->active || !toks || !h_in || n <= 0) return -1;
    const TriPiV4MoeSpec *s = &m->spec;
    if (pos0 < 0 || n > s->tmax - pos0) return -1;
    for (int i = 0; i < n; i++) {
        if (toks[i] < 0 || toks[i] >= s->vocab) return -1;
    }
    TriPiV4MoeMtp *mtp = &m->mtp;
    const TriPiV4MoeMtpSpec *ms = &mtp->spec;
    const int H = s->H, NH = s->NH, NKV = s->NKV, HD = s->HD;
    const int q_dim = NH * HD, kv_dim = NKV * HD, dff = ms->ff;
    const size_t emb_rb = tripi_ggml_row_bytes(s->tok_embd_type, H);
    const int inv_emb = (m->hdmd_block_size > 0 && (m->hdmd_global_mask & TRIPI_V4_HDMD_EMBD));

    float *e_tmp = mtp->e_tmp;
    int done = 0, last_n = 0;
    while (done < n) {
        int cur = (n - done < m->max_pf) ? (n - done) : m->max_pf;
        for (int t = 0; t < cur; t++) {
            tripi_dequant_row(s->tok_embd + (size_t)toks[done + t] * emb_rb, s->tok_embd_type, H, e_tmp);
            if (inv_emb) v4_moe_int_hdmd_inverse_row(m, e_tmp, H);
            float *dst = mtp->eh_in + (size_t)t * (size_t)(2 * H);
            v4_rmsnorm(e_tmp, ms->enorm, H, s->eps, dst);
            v4_rmsnorm(h_in + (size_t)(done + t) * (size_t)H, ms->hnorm, H, s->eps, dst + H);
        }
        v4_linear_batch(m->rt, &m->abuf, ms->eh_proj, ms->t_eh_proj, H, 2 * H, cur, mtp->eh_in, mtp->x, H);

        for (int t = 0; t < cur; t++) {
            v4_rmsnorm(mtp->x + (size_t)t * (size_t)H, ms->attn_norm, H, s->eps, m->h_buf + (size_t)t * (size_t)H);
        }
        if (s->attn_q_gated == 1) {
            v4_linear_batch(m->rt, &m->abuf, ms->wq, ms->tq, 2 * q_dim, H, cur, m->h_buf, m->qg_buf, 2 * q_dim);
            for (int t = 0; t < cur; t++) {
                const float *qg = m->qg_buf + (size_t)t * (size_t)(2 * q_dim);
                float *qt = m->q_buf + (size_t)t * (size_t)q_dim;
                float *gt = m->gdn_z + (size_t)t * (size_t)q_dim;
                for (int h = 0; h < NH; h++) {
                    memcpy(qt + (size_t)h * (size_t)HD, qg + (size_t)h * (size_t)(2 * HD),      (size_t)HD * sizeof(float));
                    memcpy(gt + (size_t)h * (size_t)HD, qg + (size_t)h * (size_t)(2 * HD) + HD, (size_t)HD * sizeof(float));
                }
            }
        } else {
            v4_linear_batch(m->rt, &m->abuf, ms->wq, ms->tq, q_dim, H, cur, m->h_buf, m->q_buf, q_dim);
        }
        v4_linear_batch(m->rt, &m->abuf, ms->wk, ms->tk, kv_dim, H, cur, m->h_buf, m->k_buf, kv_dim);
        v4_linear_batch(m->rt, &m->abuf, ms->wv, ms->tv, kv_dim, H, cur, m->h_buf, m->v_buf, kv_dim);
        for (int t = 0; t < cur; t++) {
            float *qt = m->q_buf + (size_t)t * (size_t)q_dim;
            float *kt = m->k_buf + (size_t)t * (size_t)kv_dim;
            float *vt = m->v_buf + (size_t)t * (size_t)kv_dim;
            if (ms->q_norm) for (int h = 0; h < NH;  h++) v4_rmsnorm(qt + (size_t)h * (size_t)HD, ms->q_norm, HD, s->eps, qt + (size_t)h * (size_t)HD);
            if (ms->k_norm) for (int h = 0; h < NKV; h++) v4_rmsnorm(kt + (size_t)h * (size_t)HD, ms->k_norm, HD, s->eps, kt + (size_t)h * (size_t)HD);
            v4_rope_apply_partial(qt, NH,  HD, s->rope_dim, pos0 + done + t, s->rope_type, m->rope_cos, m->rope_sin);
            v4_rope_apply_partial(kt, NKV, HD, s->rope_dim, pos0 + done + t, s->rope_type, m->rope_cos, m->rope_sin);
            v4_f32_to_f16_vec(kt, mtp->k_cache + (size_t)(pos0 + done + t) * (size_t)kv_dim, kv_dim);
            v4_f32_to_f16_vec(vt, mtp->v_cache + (size_t)(pos0 + done + t) * (size_t)kv_dim, kv_dim);
        }
        TriPiV4AttnParams ap = {
            .q_all         = m->q_buf,
            .k_cache       = mtp->k_cache,
            .v_cache       = mtp->v_cache,
            .out_all       = m->attn_buf,
            .NH            = NH,
            .NKV           = NKV,
            .HD            = HD,
            .M             = cur,
            .pos0          = pos0 + done,
            .swa_window    = 0,
            .scale         = 1.0f / sqrtf((float)HD),
            .kv_sinks      = 0,
            .q_stride      = 0,
            .attn_mode     = 0,
            .block_mask    = NULL,
            .bm_stride     = 0,
            .kv_type       = 0,
            .v_kv_type     = -1,
            .kv_ring_cap   = 0,
            .kv_ring_sinks = 0
        };
        tripi_v4_attn_exec(m->rt, &m->fd, &ap);
        if (s->attn_q_gated == 1) {
            const int tot = cur * q_dim;
            int i = 0;
#if defined(__aarch64__)
            for (; i + 4 <= tot; i += 4) {
                float32x4_t sig = tripi_sigmoid_f32x4(vld1q_f32(m->gdn_z + i));
                vst1q_f32(m->attn_buf + i, vmulq_f32(vld1q_f32(m->attn_buf + i), sig));
            }
#endif
            for (; i < tot; i++) m->attn_buf[i] *= tripi_sigmoid_f32(m->gdn_z[i]);
        }
        v4_linear_batch(m->rt, &m->abuf, ms->wo, ms->to, H, q_dim, cur, m->attn_buf, m->o_buf, H);
        v4_add_vec_f32(mtp->x, m->o_buf, cur * H);

        for (int t = 0; t < cur; t++) {
            v4_rmsnorm(mtp->x + (size_t)t * (size_t)H, ms->ffn_norm, H, s->eps, m->h_buf + (size_t)t * (size_t)H);
        }
        v4_linear_batch(m->rt, &m->abuf, ms->wgate, ms->tgate, dff, H, cur, m->h_buf, m->dense_gate, dff);
        v4_linear_batch(m->rt, &m->abuf, ms->wup,   ms->tup,   dff, H, cur, m->h_buf, m->dense_up,   dff);
        v4_swiglu_batch(m->rt, NULL, m->dense_gate, m->dense_up, m->dense_gate, cur, dff, 0);
        v4_linear_batch(m->rt, &m->abuf, ms->wdown, ms->tdown, H, dff, cur, m->dense_gate, m->o_buf, H);
        v4_add_vec_f32(mtp->x, m->o_buf, cur * H);
        done += cur;
        last_n = cur;
    }

    float *h_last = mtp->h_last;
    float *h_rot  = mtp->h_rot;
    const float *sh_norm = ms->shared_head_norm ? ms->shared_head_norm : s->out_norm;
    v4_rmsnorm(mtp->x + (size_t)(last_n - 1) * (size_t)H, sh_norm, H, s->eps, h_last);
    if (out_h_opt) memcpy(out_h_opt, h_last, (size_t)H * sizeof(float));
    if (!do_head) return -1;
    const uint8_t *hw = ms->head_w_opt ? ms->head_w_opt : s->output_w;
    const int      ht = ms->head_w_opt ? ms->head_type_opt : s->output_type;
    const float *h_in_head = h_last;
    if (ms->head_use_hdmd && m->hdmd_block_size > 0) {
        v4_moe_int_hdmd_transform_batch(m, h_last, h_rot, 1, H, 0, 0, 0);
        h_in_head = h_rot;
    }
    return v4_run_head_slice(m->rt, &m->abuf, hw, ht, s->vocab, H, h_in_head, 0, s->vocab, NULL, NULL);
}

void tripi_v4_moe_mtp_append_kv(
    TriPiV4Moe *m, const int32_t *toks, const float *h_in, int n, int pos0
) {
    if (!m || !m->mtp.active || !m->active || !toks || !h_in || n <= 0) return;
    const TriPiV4MoeSpec *s = &m->spec;
    if (pos0 < 0 || n > s->tmax - pos0) return;
    for (int i = 0; i < n; i++) {
        if (toks[i] < 0 || toks[i] >= s->vocab) return;
    }
    TriPiV4MoeMtp *mtp = &m->mtp;
    const TriPiV4MoeMtpSpec *ms = &mtp->spec;
    const int H = s->H, NKV = s->NKV, HD = s->HD;
    const int kv_dim = NKV * HD;
    const size_t emb_rb = tripi_ggml_row_bytes(s->tok_embd_type, H);
    const int inv_emb = (m->hdmd_block_size > 0 && (m->hdmd_global_mask & TRIPI_V4_HDMD_EMBD));

    float *e_tmp = mtp->e_tmp;
    int done = 0;
    while (done < n) {
        int cur = (n - done < m->max_pf) ? (n - done) : m->max_pf;
        for (int t = 0; t < cur; t++) {
            tripi_dequant_row(s->tok_embd + (size_t)toks[done + t] * emb_rb, s->tok_embd_type, H, e_tmp);
            if (inv_emb) v4_moe_int_hdmd_inverse_row(m, e_tmp, H);
            float *dst = mtp->eh_in + (size_t)t * (size_t)(2 * H);
            v4_rmsnorm(e_tmp, ms->enorm, H, s->eps, dst);
            v4_rmsnorm(h_in + (size_t)(done + t) * (size_t)H, ms->hnorm, H, s->eps, dst + H);
        }
        v4_linear_batch(m->rt, &m->abuf, ms->eh_proj, ms->t_eh_proj, H, 2 * H, cur, mtp->eh_in, mtp->x, H);
        for (int t = 0; t < cur; t++) {
            v4_rmsnorm(mtp->x + (size_t)t * (size_t)H, ms->attn_norm, H, s->eps, m->h_buf + (size_t)t * (size_t)H);
        }
        v4_linear_batch(m->rt, &m->abuf, ms->wk, ms->tk, kv_dim, H, cur, m->h_buf, m->k_buf, kv_dim);
        v4_linear_batch(m->rt, &m->abuf, ms->wv, ms->tv, kv_dim, H, cur, m->h_buf, m->v_buf, kv_dim);
        for (int t = 0; t < cur; t++) {
            float *kt = m->k_buf + (size_t)t * (size_t)kv_dim;
            float *vt = m->v_buf + (size_t)t * (size_t)kv_dim;
            if (ms->k_norm) for (int h = 0; h < NKV; h++) v4_rmsnorm(kt + (size_t)h * (size_t)HD, ms->k_norm, HD, s->eps, kt + (size_t)h * (size_t)HD);
            v4_rope_apply_partial(kt, NKV, HD, s->rope_dim, pos0 + done + t, s->rope_type, m->rope_cos, m->rope_sin);
            v4_f32_to_f16_vec(kt, mtp->k_cache + (size_t)(pos0 + done + t) * (size_t)kv_dim, kv_dim);
            v4_f32_to_f16_vec(vt, mtp->v_cache + (size_t)(pos0 + done + t) * (size_t)kv_dim, kv_dim);
        }
        done += cur;
    }
}

/* ============================================================================
 * 5. Continuous Batching B=1..8 Multi-Slot MoE (Decode, Prefill & Rollback)
 * ============================================================================ */

static void v4_moe_slot_free_spec(TriPiV4MoeSlot *sl, int nl) {
    if (sl->conv_snap)      { for (int l = 0; l < nl; l++) free(sl->conv_snap[l]);      free(sl->conv_snap);      sl->conv_snap = NULL; }
    if (sl->gdn_snap)       { for (int l = 0; l < nl; l++) free(sl->gdn_snap[l]);       free(sl->gdn_snap);       sl->gdn_snap = NULL; }
    if (sl->spec_conv_in)   { for (int l = 0; l < nl; l++) free(sl->spec_conv_in[l]);   free(sl->spec_conv_in);   sl->spec_conv_in = NULL; }
    if (sl->spec_gdn_qkv)   { for (int l = 0; l < nl; l++) free(sl->spec_gdn_qkv[l]);   free(sl->spec_gdn_qkv);   sl->spec_gdn_qkv = NULL; }
    if (sl->spec_gdn_alpha) { for (int l = 0; l < nl; l++) free(sl->spec_gdn_alpha[l]); free(sl->spec_gdn_alpha); sl->spec_gdn_alpha = NULL; }
    if (sl->spec_gdn_beta)  { for (int l = 0; l < nl; l++) free(sl->spec_gdn_beta[l]);  free(sl->spec_gdn_beta);  sl->spec_gdn_beta = NULL; }
    sl->has_spec = 0;
}

static void v4_moe_slot_free_one(TriPiV4MoeSlot *sl, int nl) {
    if (!sl->allocated && !sl->k_cache && !sl->v_cache && !sl->conv_state && !sl->gdn_state && !sl->conv_snap) return;
    if (sl->k_cache) {
        for (int l = 0; l < nl; l++) {
            tripi_anon_kv_free(sl->k_cache[l], sl->kv_map_bytes ? sl->kv_map_bytes[l] : 0u);
        }
        free(sl->k_cache);
    }
    if (sl->v_cache) {
        for (int l = 0; l < nl; l++) {
            tripi_anon_kv_free(sl->v_cache[l], sl->kv_map_bytes ? sl->kv_map_bytes[l] : 0u);
        }
        free(sl->v_cache);
    }
    free(sl->kv_map_bytes);
    if (sl->conv_state) { for (int l = 0; l < nl; l++) free(sl->conv_state[l]); free(sl->conv_state); }
    if (sl->gdn_state)  { for (int l = 0; l < nl; l++) free(sl->gdn_state[l]);  free(sl->gdn_state); }
    v4_moe_slot_free_spec(sl, nl);
    memset(sl, 0, sizeof(*sl));
}

void tripi_v4_moe_slot_free_all(TriPiV4Moe *m) {
    if (!m) return;
    const int nl = m->spec.nl;
    for (int i = 0; i < TRIPI_V4_MOE_MAX_SLOTS; i++) {
        v4_moe_slot_free_one(&m->slots[i], nl);
    }
}

static int v4_moe_slot_ensure_internal(TriPiV4Moe *m, int slot_id, int min_cap, int need_spec) {
    if (!m || !m->active || m->loopres_active || slot_id < 0 || slot_id >= TRIPI_V4_MOE_MAX_SLOTS) return -1;
    const TriPiV4MoeSpec *s = &m->spec;
    const int nl = s->nl, H = s->H;
    for (int l = 0; l < nl; l++) {
        if (m->layers[l].is_conv == 3) return -1;
    }
    const size_t kv_rb = v4_kv_row_bytes(s->NKV, s->HD, m->kv_type);
    const int gdn_c = (s->gdn_nv > 0) ? (2 * s->gdn_nk * s->gdn_dk + s->gdn_nv * s->gdn_dv) : 0;
    const size_t gdn_sz   = (s->gdn_nv > 0) ? ((size_t)s->gdn_nv * (size_t)s->gdn_dk * (size_t)s->gdn_dv * sizeof(float)) : 0u;
    const size_t conv2_sz = (s->gdn_nv > 0 && s->gdn_dconv > 1) ? ((size_t)(s->gdn_dconv - 1) * (size_t)gdn_c * sizeof(float)) : 0u;
    const size_t conv1_sz = (size_t)m->shortconv_k_state * (size_t)H * sizeof(float);

    const int max_cap = (m->kv_ring_cap > 0) ? m->kv_phys_cap : s->tmax;
    if (min_cap < 256) min_cap = 256;
    if (min_cap > max_cap) min_cap = max_cap;

    TriPiV4MoeSlot *sl = &m->slots[slot_id];
    if (!sl->allocated) {
        sl->k_cache      = (uint8_t **)calloc((size_t)nl, sizeof(uint8_t *));
        sl->v_cache      = (uint8_t **)calloc((size_t)nl, sizeof(uint8_t *));
        sl->kv_map_bytes = (size_t   *)calloc((size_t)nl, sizeof(size_t));
        sl->conv_state   = (float   **)calloc((size_t)nl, sizeof(float   *));
        sl->gdn_state    = (float   **)calloc((size_t)nl, sizeof(float   *));
        if (!sl->k_cache || !sl->v_cache || !sl->kv_map_bytes || !sl->conv_state || !sl->gdn_state) {
            v4_moe_slot_free_one(sl, nl);
            return -2;
        }
        for (int l = 0; l < nl; l++) {
            if (m->layers[l].is_conv == 0) {
                const int cap_l = m->layers[l].is_swa ? ((min_cap < s->tmax) ? min_cap : s->tmax) : min_cap;
                size_t mb_k = 0u, mb_v = 0u;
                sl->k_cache[l] = (uint8_t *)tripi_anon_kv_alloc((size_t)cap_l * kv_rb, &mb_k);
                sl->v_cache[l] = (uint8_t *)tripi_anon_kv_alloc((size_t)cap_l * kv_rb, &mb_v);
                sl->kv_map_bytes[l] = mb_k ? mb_k : mb_v;
                if (!sl->k_cache[l] || !sl->v_cache[l]) {
                    v4_moe_slot_free_one(sl, nl);
                    return -2;
                }
            } else if (m->layers[l].is_conv == 1) {
                sl->conv_state[l] = (float *)v4_aligned_alloc(conv1_sz);
                if (!sl->conv_state[l]) {
                    v4_moe_slot_free_one(sl, nl);
                    return -2;
                }
                memset(sl->conv_state[l], 0, conv1_sz);
            } else if (m->layers[l].is_conv == 2) {
                if (conv2_sz == 0u || gdn_sz == 0u) {
                    v4_moe_slot_free_one(sl, nl);
                    return -2;
                }
                sl->conv_state[l] = (float *)v4_aligned_alloc(conv2_sz);
                sl->gdn_state[l]  = (float *)v4_aligned_alloc(gdn_sz);
                if (!sl->conv_state[l] || !sl->gdn_state[l]) {
                    v4_moe_slot_free_one(sl, nl);
                    return -2;
                }
                memset(sl->conv_state[l], 0, conv2_sz);
                memset(sl->gdn_state[l],  0, gdn_sz);
            }
        }
        sl->kv_cap    = min_cap;
        sl->n_pos     = 0;
        sl->allocated = 1;
    } else if (sl->kv_cap < min_cap) {
        int new_cap = sl->kv_cap * 2;
        if (new_cap < min_cap) new_cap = min_cap;
        if (new_cap > max_cap) new_cap = max_cap;
        uint8_t **new_k = (uint8_t **)calloc((size_t)nl, sizeof(uint8_t *));
        uint8_t **new_v = (uint8_t **)calloc((size_t)nl, sizeof(uint8_t *));
        size_t   *new_mb = (size_t *)calloc((size_t)nl, sizeof(size_t));
        if (!new_k || !new_v || !new_mb) { free(new_k); free(new_v); free(new_mb); return -2; }
        const int keep_rows = (sl->n_pos <= 0) ? 0
                            : ((sl->n_pos < sl->kv_cap) ? sl->n_pos : sl->kv_cap);
        const size_t keep_bytes = (size_t)keep_rows * kv_rb;
        for (int l = 0; l < nl; l++) {
            if (m->layers[l].is_conv == 0) {
                size_t mb_k = 0u, mb_v = 0u;
                uint8_t *nk = (uint8_t *)tripi_anon_kv_alloc((size_t)new_cap * kv_rb, &mb_k);
                uint8_t *nv = (uint8_t *)tripi_anon_kv_alloc((size_t)new_cap * kv_rb, &mb_v);
                if (!nk || !nv) {
                    tripi_anon_kv_free(nk, mb_k);
                    tripi_anon_kv_free(nv, mb_v);
                    for (int j = 0; j < l; j++) {
                        tripi_anon_kv_free(new_k[j], new_mb[j]);
                        tripi_anon_kv_free(new_v[j], new_mb[j]);
                    }
                    free(new_k); free(new_v); free(new_mb);
                    return -2;
                }
                if (keep_bytes > 0u) {
                    memcpy(nk, sl->k_cache[l], keep_bytes);
                    memcpy(nv, sl->v_cache[l], keep_bytes);
                }
                new_k[l] = nk;
                new_v[l] = nv;
                new_mb[l] = mb_k;
            }
        }
        for (int l = 0; l < nl; l++) {
            if (m->layers[l].is_conv == 0) {
                size_t old_mb = sl->kv_map_bytes ? sl->kv_map_bytes[l] : 0u;
                tripi_anon_kv_free(sl->k_cache[l], old_mb);
                tripi_anon_kv_free(sl->v_cache[l], old_mb);
                sl->k_cache[l] = new_k[l];
                sl->v_cache[l] = new_v[l];
                if (sl->kv_map_bytes) sl->kv_map_bytes[l] = new_mb[l];
            }
        }
        free(new_k); free(new_v); free(new_mb);
        sl->kv_cap = new_cap;
    }

    if (need_spec && !sl->has_spec) {
        sl->conv_snap      = (float **)calloc((size_t)nl, sizeof(float *));
        sl->gdn_snap       = (float **)calloc((size_t)nl, sizeof(float *));
        sl->spec_conv_in   = (float **)calloc((size_t)nl, sizeof(float *));
        sl->spec_gdn_qkv   = (float **)calloc((size_t)nl, sizeof(float *));
        sl->spec_gdn_alpha = (float **)calloc((size_t)nl, sizeof(float *));
        sl->spec_gdn_beta  = (float **)calloc((size_t)nl, sizeof(float *));
        if (!sl->conv_snap || !sl->gdn_snap || !sl->spec_conv_in ||
            !sl->spec_gdn_qkv || !sl->spec_gdn_alpha || !sl->spec_gdn_beta) {
            v4_moe_slot_free_spec(sl, nl);
            return -2;
        }
        for (int l = 0; l < nl; l++) {
            if (m->layers[l].is_conv == 1) {
                sl->conv_snap[l]    = (float *)v4_aligned_alloc(conv1_sz);
                sl->spec_conv_in[l] = (float *)v4_aligned_alloc(16u * 3u * (size_t)H * sizeof(float));
                if (!sl->conv_snap[l] || !sl->spec_conv_in[l]) {
                    v4_moe_slot_free_spec(sl, nl);
                    return -2;
                }
            } else if (m->layers[l].is_conv == 2) {
                sl->conv_snap[l]      = (float *)v4_aligned_alloc(conv2_sz);
                sl->gdn_snap[l]       = (float *)v4_aligned_alloc(gdn_sz);
                sl->spec_conv_in[l]   = (float *)v4_aligned_alloc(16u * (size_t)gdn_c * sizeof(float));
                sl->spec_gdn_qkv[l]   = (float *)v4_aligned_alloc(16u * (size_t)gdn_c * sizeof(float));
                sl->spec_gdn_alpha[l] = (float *)v4_aligned_alloc(16u * (size_t)s->gdn_nv * sizeof(float));
                sl->spec_gdn_beta[l]  = (float *)v4_aligned_alloc(16u * (size_t)s->gdn_nv * sizeof(float));
                if (!sl->conv_snap[l] || !sl->gdn_snap[l] || !sl->spec_conv_in[l] ||
                    !sl->spec_gdn_qkv[l] || !sl->spec_gdn_alpha[l] || !sl->spec_gdn_beta[l]) {
                    v4_moe_slot_free_spec(sl, nl);
                    return -2;
                }
                memset(sl->gdn_snap[l], 0, gdn_sz);
            }
        }
        sl->has_spec = 1;
    }
    return 0;
}

int tripi_v4_moe_slot_ensure(TriPiV4Moe *m, int slot_id, int min_cap, int need_spec) {
    return v4_moe_slot_ensure_internal(m, slot_id, min_cap, need_spec);
}

int tripi_v4_moe_slot_reset(TriPiV4Moe *m, int slot_id) {
    if (!m || !m->active || slot_id < 0 || slot_id >= TRIPI_V4_MOE_MAX_SLOTS) return -1;
    TriPiV4MoeSlot *sl = &m->slots[slot_id];
    if (!sl->allocated) return 0;
    const TriPiV4MoeSpec *s = &m->spec;
    const int nl = s->nl, H = s->H;
    const int gdn_c = (s->gdn_nv > 0) ? (2 * s->gdn_nk * s->gdn_dk + s->gdn_nv * s->gdn_dv) : 0;
    const size_t gdn_sz   = (s->gdn_nv > 0) ? ((size_t)s->gdn_nv * (size_t)s->gdn_dk * (size_t)s->gdn_dv * sizeof(float)) : 0u;
    const size_t conv2_sz = (s->gdn_nv > 0 && s->gdn_dconv > 1) ? ((size_t)(s->gdn_dconv - 1) * (size_t)gdn_c * sizeof(float)) : 0u;
    const size_t conv1_sz = (size_t)m->shortconv_k_state * (size_t)H * sizeof(float);
    for (int l = 0; l < nl; l++) {
        if (m->layers[l].is_conv == 0 && sl->kv_map_bytes && sl->kv_map_bytes[l] > 0u) {
            if (sl->k_cache && sl->k_cache[l]) tripi_anon_kv_dontneed(sl->k_cache[l], sl->kv_map_bytes[l]);
            if (sl->v_cache && sl->v_cache[l]) tripi_anon_kv_dontneed(sl->v_cache[l], sl->kv_map_bytes[l]);
        } else if (m->layers[l].is_conv == 1 && sl->conv_state[l]) {
            memset(sl->conv_state[l], 0, conv1_sz);
        } else if (m->layers[l].is_conv == 2) {
            if (sl->conv_state[l]) memset(sl->conv_state[l], 0, conv2_sz);
            if (sl->gdn_state[l])  memset(sl->gdn_state[l],  0, gdn_sz);
        }
    }
    sl->n_pos = 0;
    sl->gdn_spec_active  = 0;
    sl->gdn_spec_written = 0;
    sl->mrope_active     = 0;
    sl->mrope_delta      = 0;
    sl->mrope_sec[0]     = 0;
    sl->mrope_sec[1]     = 0;
    sl->mrope_sec[2]     = 0;
    return 0;
}

int tripi_v4_moe_slot_copy(TriPiV4Moe *m, int dst_slot, int src_slot) {
    if (!m || !m->active || dst_slot < 0 || dst_slot >= TRIPI_V4_MOE_MAX_SLOTS ||
        src_slot < 0 || src_slot >= TRIPI_V4_MOE_MAX_SLOTS) return -1;
    if (dst_slot == src_slot) return 0;
    TriPiV4MoeSlot *src = &m->slots[src_slot];
    if (!src->allocated) return -2;
    if (v4_moe_slot_ensure_internal(m, dst_slot, src->kv_cap, src->has_spec) != 0) return -3;
    TriPiV4MoeSlot *dst = &m->slots[dst_slot];
    const TriPiV4MoeSpec *s = &m->spec;
    const int nl = s->nl, H = s->H;
    const size_t kv_rb = v4_kv_row_bytes(s->NKV, s->HD, m->kv_type);
    const int gdn_c = (s->gdn_nv > 0) ? (2 * s->gdn_nk * s->gdn_dk + s->gdn_nv * s->gdn_dv) : 0;
    const size_t gdn_sz   = (s->gdn_nv > 0) ? ((size_t)s->gdn_nv * (size_t)s->gdn_dk * (size_t)s->gdn_dv * sizeof(float)) : 0u;
    const size_t conv2_sz = (s->gdn_nv > 0 && s->gdn_dconv > 1) ? ((size_t)(s->gdn_dconv - 1) * (size_t)gdn_c * sizeof(float)) : 0u;
    const size_t conv1_sz = (size_t)m->shortconv_k_state * (size_t)H * sizeof(float);
    const int n_copy = (src->n_pos < src->kv_cap) ? src->n_pos : src->kv_cap;
    const size_t kv_copy = (size_t)n_copy * kv_rb;
    for (int l = 0; l < nl; l++) {
        if (m->layers[l].is_conv == 0) {
            if (kv_copy > 0u) {
                memcpy(dst->k_cache[l], src->k_cache[l], kv_copy);
                memcpy(dst->v_cache[l], src->v_cache[l], kv_copy);
            }
        } else if (m->layers[l].is_conv == 1) {
            memcpy(dst->conv_state[l], src->conv_state[l], conv1_sz);
        } else if (m->layers[l].is_conv == 2) {
            memcpy(dst->conv_state[l], src->conv_state[l], conv2_sz);
            memcpy(dst->gdn_state[l],  src->gdn_state[l],  gdn_sz);
        }
    }
    dst->n_pos            = src->n_pos;
    dst->gdn_spec_active  = 0;
    dst->gdn_spec_written = 0;
    dst->mrope_active     = src->mrope_active;
    dst->mrope_delta      = src->mrope_delta;
    dst->mrope_sec[0]     = src->mrope_sec[0];
    dst->mrope_sec[1]     = src->mrope_sec[1];
    dst->mrope_sec[2]     = src->mrope_sec[2];
    return 0;
}

int tripi_v4_moe_slot_save(TriPiV4Moe *m, int slot_id, int n_pos) {
    if (!m || !m->active || m->loopres_active || slot_id < 0 || slot_id >= TRIPI_V4_MOE_MAX_SLOTS ||
        n_pos < 0 || n_pos > m->spec.tmax) return -1;
    if (m->kv_ring_cap > 0 || (m->swa_ring_cap > 0 && n_pos > m->swa_ring_cap)) return -2;
    if (v4_moe_kv_page_is_approx(m) != 0) return -4;
    if (v4_moe_slot_ensure_internal(m, slot_id, n_pos + 16, 0) != 0) return -3;
    TriPiV4MoeSlot *dst = &m->slots[slot_id];
    const TriPiV4MoeSpec *s = &m->spec;
    const int nl = s->nl, H = s->H;
    const size_t kv_rb = v4_kv_row_bytes(s->NKV, s->HD, m->kv_type);
    const int gdn_c = (s->gdn_nv > 0) ? (2 * s->gdn_nk * s->gdn_dk + s->gdn_nv * s->gdn_dv) : 0;
    const size_t gdn_sz   = (s->gdn_nv > 0) ? ((size_t)s->gdn_nv * (size_t)s->gdn_dk * (size_t)s->gdn_dv * sizeof(float)) : 0u;
    const size_t conv2_sz = (s->gdn_nv > 0 && s->gdn_dconv > 1) ? ((size_t)(s->gdn_dconv - 1) * (size_t)gdn_c * sizeof(float)) : 0u;
    const size_t conv1_sz = (size_t)m->shortconv_k_state * (size_t)H * sizeof(float);
    const size_t kv_copy  = (size_t)n_pos * kv_rb;
    for (int l = 0; l < nl; l++) {
        if (m->layers[l].is_conv == 0) {
            if (kv_copy > 0u && m->k_cache[l] && m->v_cache[l]) {
                memcpy(dst->k_cache[l], m->k_cache[l], kv_copy);
                memcpy(dst->v_cache[l], m->v_cache[l], kv_copy);
            }
        } else if (m->layers[l].is_conv == 1) {
            if (m->conv_state[l]) memcpy(dst->conv_state[l], m->conv_state[l], conv1_sz);
        } else if (m->layers[l].is_conv == 2) {
            if (m->conv_state[l]) memcpy(dst->conv_state[l], m->conv_state[l], conv2_sz);
            if (m->gdn_state[l])  memcpy(dst->gdn_state[l],  m->gdn_state[l],  gdn_sz);
        }
    }
    dst->n_pos            = n_pos;
    dst->gdn_spec_active  = 0;
    dst->gdn_spec_written = 0;
    dst->mrope_active     = m->mrope_active ? 1 : 0;
    dst->mrope_delta      = m->mrope_active ? m->mrope_delta : 0;
    if (m->mrope_active) {
        dst->mrope_sec[0] = m->mrope_sec[0];
        dst->mrope_sec[1] = m->mrope_sec[1];
        dst->mrope_sec[2] = m->mrope_sec[2];
    } else {
        dst->mrope_sec[0] = 0;
        dst->mrope_sec[1] = 0;
        dst->mrope_sec[2] = 0;
    }
    return 0;
}

int tripi_v4_moe_slot_load(TriPiV4Moe *m, int slot_id, int *out_n_pos) {
    if (out_n_pos) *out_n_pos = 0;
    if (!m || !m->active || m->loopres_active || slot_id < 0 || slot_id >= TRIPI_V4_MOE_MAX_SLOTS) return -1;
    const TriPiV4MoeSlot *src = &m->slots[slot_id];
    if (!src->allocated || src->n_pos < 0 || src->n_pos > m->spec.tmax || src->n_pos > m->kv_phys_cap) return -2;
    if (m->kv_ring_cap > 0 || (m->swa_ring_cap > 0 && src->n_pos > m->swa_ring_cap)) return -2;
    const TriPiV4MoeSpec *s = &m->spec;
    const int nl = s->nl, H = s->H;
    for (int l = 0; l < nl; l++) {
        if (m->layers[l].is_conv == 3) return -3;
    }
    if (src->mrope_active) {
        if (tripi_v4_moe_set_mrope(m, NULL, 0, src->mrope_delta, src->mrope_sec) != 0) return -4;
    } else {
        tripi_v4_moe_clear_mrope(m);
    }
    const size_t kv_rb = v4_kv_row_bytes(s->NKV, s->HD, m->kv_type);
    const int gdn_c = (s->gdn_nv > 0) ? (2 * s->gdn_nk * s->gdn_dk + s->gdn_nv * s->gdn_dv) : 0;
    const size_t gdn_sz   = (s->gdn_nv > 0) ? ((size_t)s->gdn_nv * (size_t)s->gdn_dk * (size_t)s->gdn_dv * sizeof(float)) : 0u;
    const size_t conv2_sz = (s->gdn_nv > 0 && s->gdn_dconv > 1) ? ((size_t)(s->gdn_dconv - 1) * (size_t)gdn_c * sizeof(float)) : 0u;
    const size_t conv1_sz = (size_t)m->shortconv_k_state * (size_t)H * sizeof(float);
    const size_t kv_copy  = (size_t)src->n_pos * kv_rb;
    for (int l = 0; l < nl; l++) {
        if (m->layers[l].is_conv == 0) {
            if (kv_copy > 0u && m->k_cache[l] && m->v_cache[l] && src->k_cache[l] && src->v_cache[l]) {
                memcpy(m->k_cache[l], src->k_cache[l], kv_copy);
                memcpy(m->v_cache[l], src->v_cache[l], kv_copy);
            }
        } else if (m->layers[l].is_conv == 1) {
            if (m->conv_state[l] && src->conv_state[l]) memcpy(m->conv_state[l], src->conv_state[l], conv1_sz);
        } else if (m->layers[l].is_conv == 2) {
            if (m->conv_state[l] && src->conv_state[l]) memcpy(m->conv_state[l], src->conv_state[l], conv2_sz);
            if (m->gdn_state[l]  && src->gdn_state[l])  memcpy(m->gdn_state[l],  src->gdn_state[l],  gdn_sz);
        }
    }
    m->mhsp_n_pos            = 0;
    m->mhsp_has_embeds       = 0;
    m->mhsp_has_mrope        = 0;
    m->last_chunk_n          = 0;
    m->gdn_spec_active       = 0;
    m->gdn_spec_written      = 0;
    m->in_verify             = 0;
    m->spec_capture          = 0;
    m->next_verify_keep_rows = 0;
    m->spec_keep_rows        = 0;
    m->spec_exact_replay     = 0;
    v4_moe_int_kv_page_invalidate_all(m);
    if (out_n_pos) *out_n_pos = src->n_pos;
    return 0;
}

int tripi_v4_moe_slot_get_pos(const TriPiV4Moe *m, int slot_id) {
    if (!m || !m->active || slot_id < 0 || slot_id >= TRIPI_V4_MOE_MAX_SLOTS ||
        !m->slots[slot_id].allocated) return -1;
    return m->slots[slot_id].n_pos;
}

static size_t v4_moe_slot_blob_size_for_pos(const TriPiV4Moe *m, int n_pos) {
    if (!m || !m->active || m->kv_ring_cap > 0 || n_pos < 0 || n_pos > m->spec.tmax) return 0;
    const TriPiV4MoeSpec *s = &m->spec;
    const int nl = s->nl, H = s->H;
    for (int l = 0; l < nl; l++) {
        if (m->layers[l].is_conv == 3) return 0;
    }
    const size_t kv_rb = v4_kv_row_bytes(s->NKV, s->HD, m->kv_type);
    const int gdn_c = (s->gdn_nv > 0) ? (2 * s->gdn_nk * s->gdn_dk + s->gdn_nv * s->gdn_dv) : 0;
    const size_t gdn_sz   = (s->gdn_nv > 0) ? ((size_t)s->gdn_nv * (size_t)s->gdn_dk * (size_t)s->gdn_dv * sizeof(float)) : 0u;
    const size_t conv2_sz = (s->gdn_nv > 0 && s->gdn_dconv > 1) ? ((size_t)(s->gdn_dconv - 1) * (size_t)gdn_c * sizeof(float)) : 0u;
    const size_t conv1_sz = (size_t)m->shortconv_k_state * (size_t)H * sizeof(float);
    size_t total = 16u; /* int32_t hdr[4] = { n_pos, nl, kv_type, H } */
    for (int l = 0; l < nl; l++) {
        if (m->layers[l].is_conv == 0)      total += 2u * (size_t)n_pos * kv_rb;
        else if (m->layers[l].is_conv == 1) total += conv1_sz;
        else if (m->layers[l].is_conv == 2) total += conv2_sz + gdn_sz;
    }
    return total;
}

size_t tripi_v4_moe_slot_serialized_size(const TriPiV4Moe *m, int slot_id) {
    if (!m || !m->active || slot_id < 0 || slot_id >= TRIPI_V4_MOE_MAX_SLOTS ||
        !m->slots[slot_id].allocated) return 0;
    if (v4_moe_kv_page_is_approx(m) != 0) return 0;
    return v4_moe_slot_blob_size_for_pos(m, m->slots[slot_id].n_pos);
}

int tripi_v4_moe_slot_serialize(
    const TriPiV4Moe *m, int slot_id, void *buf, size_t buf_cap, size_t *out_bytes
) {
    if (out_bytes) *out_bytes = 0;
    if (!m || !m->active || m->loopres_active || !buf || slot_id < 0 ||
        slot_id >= TRIPI_V4_MOE_MAX_SLOTS || !m->slots[slot_id].allocated) return -1;
    if (m->kv_ring_cap > 0) return -2;
    if (v4_moe_kv_page_is_approx(m) != 0) return -4;
    const TriPiV4MoeSlot *src = &m->slots[slot_id];
    const int n_pos = src->n_pos;
    size_t need = v4_moe_slot_blob_size_for_pos(m, n_pos);
    if (need == 0u || buf_cap < need) return -3;

    const TriPiV4MoeSpec *s = &m->spec;
    const int nl = s->nl, H = s->H;
    const size_t kv_rb = v4_kv_row_bytes(s->NKV, s->HD, m->kv_type);
    const int gdn_c = (s->gdn_nv > 0) ? (2 * s->gdn_nk * s->gdn_dk + s->gdn_nv * s->gdn_dv) : 0;
    const size_t gdn_sz   = (s->gdn_nv > 0) ? ((size_t)s->gdn_nv * (size_t)s->gdn_dk * (size_t)s->gdn_dv * sizeof(float)) : 0u;
    const size_t conv2_sz = (s->gdn_nv > 0 && s->gdn_dconv > 1) ? ((size_t)(s->gdn_dconv - 1) * (size_t)gdn_c * sizeof(float)) : 0u;
    const size_t conv1_sz = (size_t)m->shortconv_k_state * (size_t)H * sizeof(float);
    const size_t kv_copy  = (size_t)n_pos * kv_rb;

    uint8_t *p = (uint8_t *)buf;
    int32_t hdr[4] = { n_pos, nl, m->kv_type, H };
    memcpy(p, hdr, sizeof(hdr));
    p += sizeof(hdr);
    for (int l = 0; l < nl; l++) {
        if (m->layers[l].is_conv == 0) {
            if (kv_copy > 0u) {
                memcpy(p, src->k_cache[l], kv_copy); p += kv_copy;
                memcpy(p, src->v_cache[l], kv_copy); p += kv_copy;
            }
        } else if (m->layers[l].is_conv == 1) {
            memcpy(p, src->conv_state[l], conv1_sz); p += conv1_sz;
        } else if (m->layers[l].is_conv == 2) {
            memcpy(p, src->conv_state[l], conv2_sz); p += conv2_sz;
            memcpy(p, src->gdn_state[l],  gdn_sz);   p += gdn_sz;
        }
    }
    if (out_bytes) *out_bytes = need;
    return 0;
}

int tripi_v4_moe_slot_deserialize(
    TriPiV4Moe *m, int slot_id, const void *buf, size_t len, int *out_n_pos
) {
    if (out_n_pos) *out_n_pos = 0;
    if (!m || !m->active || m->loopres_active || !buf || len < 16u ||
        slot_id < 0 || slot_id >= TRIPI_V4_MOE_MAX_SLOTS) return -1;
    if (m->kv_ring_cap > 0) return -2;

    const uint8_t *p = (const uint8_t *)buf;
    int32_t hdr[4];
    memcpy(hdr, p, sizeof(hdr));
    p += sizeof(hdr);
    const int n_pos = hdr[0], nl = hdr[1], kv_type = hdr[2], H = hdr[3];
    const TriPiV4MoeSpec *s = &m->spec;
    if (n_pos < 0 || n_pos > s->tmax || nl != s->nl || kv_type != m->kv_type || H != s->H) return -3;
    size_t expect = v4_moe_slot_blob_size_for_pos(m, n_pos);
    if (expect == 0u || len != expect) return -4;
    if (v4_moe_slot_ensure_internal(m, slot_id, n_pos + 16, 0) != 0) return -5;

    TriPiV4MoeSlot *dst = &m->slots[slot_id];
    const size_t kv_rb = v4_kv_row_bytes(s->NKV, s->HD, m->kv_type);
    const int gdn_c = (s->gdn_nv > 0) ? (2 * s->gdn_nk * s->gdn_dk + s->gdn_nv * s->gdn_dv) : 0;
    const size_t gdn_sz   = (s->gdn_nv > 0) ? ((size_t)s->gdn_nv * (size_t)s->gdn_dk * (size_t)s->gdn_dv * sizeof(float)) : 0u;
    const size_t conv2_sz = (s->gdn_nv > 0 && s->gdn_dconv > 1) ? ((size_t)(s->gdn_dconv - 1) * (size_t)gdn_c * sizeof(float)) : 0u;
    const size_t conv1_sz = (size_t)m->shortconv_k_state * (size_t)H * sizeof(float);
    const size_t kv_copy  = (size_t)n_pos * kv_rb;

    for (int l = 0; l < nl; l++) {
        if (m->layers[l].is_conv == 0) {
            if (kv_copy > 0u) {
                memcpy(dst->k_cache[l], p, kv_copy); p += kv_copy;
                memcpy(dst->v_cache[l], p, kv_copy); p += kv_copy;
            }
        } else if (m->layers[l].is_conv == 1) {
            memcpy(dst->conv_state[l], p, conv1_sz); p += conv1_sz;
        } else if (m->layers[l].is_conv == 2) {
            memcpy(dst->conv_state[l], p, conv2_sz); p += conv2_sz;
            memcpy(dst->gdn_state[l],  p, gdn_sz);   p += gdn_sz;
        }
    }
    dst->n_pos            = n_pos;
    dst->gdn_spec_active  = 0;
    dst->gdn_spec_written = 0;
    dst->mrope_active     = 0;
    dst->mrope_delta      = 0;
    dst->mrope_sec[0]     = 0;
    dst->mrope_sec[1]     = 0;
    dst->mrope_sec[2]     = 0;
    if (out_n_pos) *out_n_pos = n_pos;
    return 0;
}

int tripi_v4_moe_batch_snapshot(TriPiV4Moe *m, int B, const int32_t *slot_ids) {
    if (!m || !m->active || m->loopres_active ||
        v4_validate_batch_slots(B, TRIPI_V4_MOE_MAX_BATCH, TRIPI_V4_MOE_MAX_SLOTS, slot_ids) != 0) return -1;
    const TriPiV4MoeSpec *s = &m->spec;
    const int nl = s->nl, H = s->H;
    const int gdn_c = (s->gdn_nv > 0) ? (2 * s->gdn_nk * s->gdn_dk + s->gdn_nv * s->gdn_dv) : 0;
    const size_t conv2_sz = (s->gdn_nv > 0 && s->gdn_dconv > 1) ? ((size_t)(s->gdn_dconv - 1) * (size_t)gdn_c * sizeof(float)) : 0u;
    const size_t conv1_sz = (size_t)m->shortconv_k_state * (size_t)H * sizeof(float);

    for (int b = 0; b < B; b++) {
        int sid = slot_ids[b];
        if (v4_moe_slot_ensure_internal(m, sid, m->slots[sid].kv_cap, 1) != 0) return -2;
        TriPiV4MoeSlot *sl = &m->slots[sid];
        for (int l = 0; l < nl; l++) {
            if (m->layers[l].is_conv == 1 && sl->conv_state[l] && sl->conv_snap[l]) {
                memcpy(sl->conv_snap[l], sl->conv_state[l], conv1_sz);
            } else if (m->layers[l].is_conv == 2 && sl->conv_state[l] && sl->conv_snap[l]) {
                memcpy(sl->conv_snap[l], sl->conv_state[l], conv2_sz);
            }
        }
        sl->gdn_spec_active  = 1;
        sl->gdn_spec_written = 0;
    }
    return 0;
}

int tripi_v4_moe_batch_commit(
    TriPiV4Moe *m, int B, const int32_t *slot_ids, const int32_t *pos0s,
    const int32_t *n_accs, const int32_t *m_vers
) {
    if (!m || !m->active || m->loopres_active ||
        v4_validate_batch_slots(B, TRIPI_V4_MOE_MAX_BATCH, TRIPI_V4_MOE_MAX_SLOTS, slot_ids) != 0 ||
        !pos0s || !n_accs || !m_vers) return -1;
    const TriPiV4MoeSpec *s = &m->spec;
    const int nl = s->nl, H = s->H;
    const int NK = s->gdn_nk, NV = s->gdn_nv, DK = s->gdn_dk, DV = s->gdn_dv;
    const int gdn_c = (NV > 0) ? (2 * NK * DK + NV * DV) : 0;
    const size_t conv2_sz = (NV > 0 && s->gdn_dconv > 1) ? ((size_t)(s->gdn_dconv - 1) * (size_t)gdn_c * sizeof(float)) : 0u;
    const size_t conv1_sz = (size_t)m->shortconv_k_state * (size_t)H * sizeof(float);

    for (int b = 0; b < B; b++) {
        TriPiV4MoeSlot *sl = &m->slots[slot_ids[b]];
        if (!sl->allocated) return -2;
        const int n_acc = n_accs[b], m_ver = m_vers[b];
        if (n_acc < 0 || m_ver < 0 || (n_acc < m_ver && n_acc > 16)) return -1;
        if (n_acc >= m_ver) {
            if (sl->gdn_spec_active && sl->gdn_spec_written && sl->gdn_snap) {
                for (int l = 0; l < nl; l++) {
                    if (m->layers[l].is_conv == 2 && sl->gdn_state[l] && sl->gdn_snap[l]) {
                        float *tmp = sl->gdn_state[l];
                        sl->gdn_state[l] = sl->gdn_snap[l];
                        sl->gdn_snap[l]  = tmp;
                    }
                }
            }
        } else if (sl->has_spec) {
            for (int l = 0; l < nl; l++) {
                const TriPiV4MoeLayer *L = &m->layers[l];
                if (L->is_conv == 1 && sl->conv_state[l] && sl->conv_snap[l]) {
                    memcpy(sl->conv_state[l], sl->conv_snap[l], conv1_sz);
                    if (n_acc > 0 && sl->spec_conv_in[l]) {
                        v4_shortconv_replay_rows(sl->conv_state[l], m->shortconv_k_state, H,
                                                 sl->spec_conv_in[l], n_acc, NULL, 16);
                    }
                } else if (L->is_conv == 2 && sl->conv_state[l] && sl->conv_snap[l]) {
                    memcpy(sl->conv_state[l], sl->conv_snap[l], conv2_sz);
                    if (n_acc > 0 && sl->spec_conv_in[l]) {
                        const int keep = s->gdn_dconv - 1;
                        if (n_acc >= keep) {
                            memcpy(sl->conv_state[l],
                                   sl->spec_conv_in[l] + (size_t)(n_acc - keep) * (size_t)gdn_c,
                                   (size_t)keep * (size_t)gdn_c * sizeof(float));
                        } else {
                            memmove(sl->conv_state[l],
                                    sl->conv_state[l] + (size_t)n_acc * (size_t)gdn_c,
                                    (size_t)(keep - n_acc) * (size_t)gdn_c * sizeof(float));
                            memcpy(sl->conv_state[l] + (size_t)(keep - n_acc) * (size_t)gdn_c,
                                   sl->spec_conv_in[l],
                                   (size_t)n_acc * (size_t)gdn_c * sizeof(float));
                        }
                    }
                    if (n_acc > 0 && sl->gdn_state[l] && sl->spec_gdn_qkv[l]) {
                        v4_moe_int_gdn_replay_state(m, L, sl->gdn_state[l], n_acc, NK, NV, DK, DV, gdn_c,
                                                    sl->spec_gdn_qkv[l], sl->spec_gdn_alpha[l], sl->spec_gdn_beta[l], NULL);
                    }
                }
            }
        }
        sl->n_pos            = pos0s[b] + n_acc;
        sl->gdn_spec_active  = 0;
        sl->gdn_spec_written = 0;
    }
    return 0;
}

static void v4_moe_batch_attn_and_ffn_norm(
    TriPiV4Moe *m, int l, int B, const int32_t *slot_ids, const int32_t *pos0s, const int32_t *lens,
    const int32_t *offs, int total_n, int is_verify
) {
    const TriPiV4MoeSpec *s = &m->spec;
    const TriPiV4MoeLayer *L = &m->layers[l];
    const int H = s->H, NH = s->NH, NKV = s->NKV, HD = s->HD;
    const int q_dim = NH * HD, kv_dim = NKV * HD;
    const uint32_t lmask = v4_moe_int_hdmd_layer_mask(m, l);

    if (s->pre_attn_router) {
        memcpy(m->router_in, m->x_buf, (size_t)total_n * (size_t)H * sizeof(float));
    }
    for (int t = 0; t < total_n; t++) {
        v4_rmsnorm(m->x_buf + (size_t)t * (size_t)H, L->attn_norm, H, s->eps, m->h_buf + (size_t)t * (size_t)H);
    }

    if (L->is_conv == 1) {
        const int k_st = m->shortconv_k_state;
        const uint8_t *wi = (total_n > 1 && L->wq_pf) ? L->wq_pf : L->wq;
        const int      ti = (total_n > 1 && L->wq_pf) ? L->tq_pf : L->tq;
        const uint8_t *wo = (total_n > 1 && L->wo_pf) ? L->wo_pf : L->wo;
        const int      to = (total_n > 1 && L->wo_pf) ? L->to_pf : L->to;
        v4_linear_batch(m->rt, &m->abuf, wi, ti, 3 * H, H, total_n, m->h_buf, m->conv_in, 3 * H);
        for (int b = 0; b < B; b++) {
            TriPiV4MoeSlot *sl = &m->slots[slot_ids[b]];
            const int off = offs[b], nb = lens[b], pos0 = pos0s[b];
            if (pos0 == 0) memset(sl->conv_state[l], 0, (size_t)k_st * (size_t)H * sizeof(float));
            if (is_verify && sl->has_spec && sl->spec_conv_in[l]) {
                memcpy(sl->spec_conv_in[l], m->conv_in + (size_t)off * (size_t)(3 * H),
                       (size_t)nb * 3u * (size_t)H * sizeof(float));
            }
            if (k_st == 2) {
                const float *w0 = L->conv_w, *w1 = L->conv_w + H, *w2 = L->conv_w + 2 * H;
                float *st0 = sl->conv_state[l], *st1 = sl->conv_state[l] + H;
                for (int t = 0; t < nb; t++) {
                    const float *bcg = m->conv_in + (size_t)(off + t) * (size_t)(3 * H);
                    const float *bv = bcg, *cv = bcg + H, *gv = bcg + 2 * H;
                    float *dst = m->conv_mid + (size_t)(off + t) * (size_t)H;
                    int d = 0;
#if defined(__aarch64__)
                    for (; d + 4 <= H; d += 4) {
                        float32x4_t u2 = vmulq_f32(vld1q_f32(bv + d), vld1q_f32(gv + d));
                        float32x4_t u0 = vld1q_f32(st0 + d), u1 = vld1q_f32(st1 + d);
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
                float *st0 = sl->conv_state[l],         *st1 = sl->conv_state[l] + H,     *st2 = sl->conv_state[l] + 2 * H;
                float *st3 = sl->conv_state[l] + 3 * H, *st4 = sl->conv_state[l] + 4 * H, *st5 = sl->conv_state[l] + 5 * H;
                for (int t = 0; t < nb; t++) {
                    const float *bcg = m->conv_in + (size_t)(off + t) * (size_t)(3 * H);
                    const float *bv = bcg, *cv = bcg + H, *gv = bcg + 2 * H;
                    float *dst = m->conv_mid + (size_t)(off + t) * (size_t)H;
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
                for (int t = 0; t < nb; t++) {
                    const float *bcg = m->conv_in + (size_t)(off + t) * (size_t)(3 * H);
                    const float *bv = bcg, *cv = bcg + H, *gv = bcg + 2 * H;
                    float *dst = m->conv_mid + (size_t)(off + t) * (size_t)H;
                    for (int d = 0; d < H; d++) {
                        float u_new = bv[d] * gv[d];
                        float v = 0.0f;
                        for (int k = 0; k < k_st; k++) {
                            v += sl->conv_state[l][(size_t)k * (size_t)H + d] * L->conv_w[(size_t)k * (size_t)H + d];
                        }
                        v += u_new * L->conv_w[(size_t)k_st * (size_t)H + d];
                        dst[d] = cv[d] * v;
                        for (int k = 0; k + 1 < k_st; k++) {
                            sl->conv_state[l][(size_t)k * (size_t)H + d] = sl->conv_state[l][(size_t)(k + 1) * (size_t)H + d];
                        }
                        sl->conv_state[l][(size_t)(k_st - 1) * (size_t)H + d] = u_new;
                    }
                }
            }
        }
        v4_linear_batch(m->rt, &m->abuf, wo, to, H, H, total_n, m->conv_mid, m->o_buf, H);
    } else if (L->is_conv == 2) {
        const int NK = s->gdn_nk, NV = s->gdn_nv, DK = s->gdn_dk, DV = s->gdn_dv;
        const int gdn_c = 2 * NK * DK + NV * DV;
        const int gdn_z = NV * DV;
        const uint8_t *wqkv = (total_n > 1 && L->wq_pf) ? L->wq_pf : L->wq;
        const int      tqkv = (total_n > 1 && L->wq_pf) ? L->tq_pf : L->tq;
        const uint8_t *wz   = (total_n > 1 && L->wk_pf) ? L->wk_pf : L->wk;
        const int      tz   = (total_n > 1 && L->wk_pf) ? L->tk_pf : L->tk;
        const uint8_t *wo   = (total_n > 1 && L->wo_pf) ? L->wo_pf : L->wo;
        const int      to   = (total_n > 1 && L->wo_pf) ? L->to_pf : L->to;
        const float *h_rot = m->h_buf;
        if (lmask & (TRIPI_V4_HDMD_WQ | TRIPI_V4_HDMD_WK)) {
            v4_moe_int_hdmd_transform_batch(m, m->h_buf, m->hdmd_buf, total_n, H, 0, 0, 0);
            h_rot = m->hdmd_buf;
        }
        v4_linear_batch(m->rt, &m->abuf, wqkv, tqkv, gdn_c, H, total_n, (lmask & TRIPI_V4_HDMD_WQ) ? h_rot : m->h_buf, m->gdn_qkv, gdn_c);
        v4_linear_batch(m->rt, &m->abuf, wz,   tz,   gdn_z, H, total_n, (lmask & TRIPI_V4_HDMD_WK) ? h_rot : m->h_buf, m->gdn_z,   gdn_z);
        v4_linear_batch(m->rt, &m->abuf, L->ssm_alpha_w, L->t_alpha, NV, H, total_n, m->h_buf, m->gdn_alpha, NV);
        v4_linear_batch(m->rt, &m->abuf, L->ssm_beta_w,  L->t_beta,  NV, H, total_n, m->h_buf, m->gdn_beta,  NV);

        for (int b = 0; b < B; b++) {
            TriPiV4MoeSlot *sl = &m->slots[slot_ids[b]];
            const int off = offs[b], nb = lens[b], pos0 = pos0s[b];
            if (pos0 == 0) {
                memset(sl->conv_state[l], 0, (size_t)(s->gdn_dconv - 1) * (size_t)gdn_c * sizeof(float));
                memset(sl->gdn_state[l],  0, (size_t)NV * (size_t)DK * (size_t)DV * sizeof(float));
            }
            float *qkv_b   = m->gdn_qkv   + (size_t)off * (size_t)gdn_c;
            float *z_b     = m->gdn_z     + (size_t)off * (size_t)gdn_z;
            float *alpha_b = m->gdn_alpha + (size_t)off * (size_t)NV;
            float *beta_b  = m->gdn_beta  + (size_t)off * (size_t)NV;
            float *out_b   = m->gdn_out   + (size_t)off * (size_t)gdn_z;
            if (is_verify && sl->has_spec && sl->spec_conv_in[l]) {
                memcpy(sl->spec_conv_in[l], qkv_b, (size_t)nb * (size_t)gdn_c * sizeof(float));
            }
            TriPiV4GdnConvCtx cc = { L->conv_w, sl->conv_state[l], qkv_b, nb, gdn_c };
            if (nb >= 4 && tripi_runtime_get_active_threads(m->rt) > 1) tripi_v4_parallel(m->rt, v4_gdn_conv_silu_task, &cc);
            else v4_gdn_conv_silu_task(0, 1, &cc);

            v4_moe_int_gdn_l2norm_qk(qkv_b, nb, NK, DK, gdn_c, s->eps, NULL);

            if (is_verify && sl->has_spec && sl->spec_gdn_qkv[l]) {
                memcpy(sl->spec_gdn_qkv[l],   qkv_b,   (size_t)nb * (size_t)gdn_c * sizeof(float));
                memcpy(sl->spec_gdn_alpha[l], alpha_b, (size_t)nb * (size_t)NV    * sizeof(float));
                memcpy(sl->spec_gdn_beta[l],  beta_b,  (size_t)nb * (size_t)NV    * sizeof(float));
            }

            float *S_in  = sl->gdn_state[l];
            float *S_out = sl->gdn_state[l];
            if (is_verify && sl->gdn_spec_active && sl->gdn_snap && sl->gdn_snap[l]) {
                S_out = sl->gdn_snap[l];
                sl->gdn_spec_written = 1;
            }
            v4_moe_int_gdn_run_recurrence_slot(m, L, l, nb, NK, NV, DK, DV, gdn_c,
                                               S_in, S_out, qkv_b, z_b, alpha_b, beta_b, out_b);
        }

        const float *o_in = m->gdn_out;
        if (lmask & TRIPI_V4_HDMD_WO) {
            const int rep = (m->hdmd_gdn_v_grouped && NK > 0 && NV > NK) ? (NV / NK) : 1;
            v4_moe_int_hdmd_transform_batch(m, m->gdn_out, m->hdmd_buf, total_n, gdn_z, DV, NK, rep);
            o_in = m->hdmd_buf;
        }
        v4_linear_batch(m->rt, &m->abuf, wo, to, H, gdn_z, total_n, o_in, m->o_buf, H);
    } else {
        const uint8_t *wq = (total_n > 1 && L->wq_pf) ? L->wq_pf : L->wq;
        const int      tq = (total_n > 1 && L->wq_pf) ? L->tq_pf : L->tq;
        const uint8_t *wk = (total_n > 1 && L->wk_pf) ? L->wk_pf : L->wk;
        const int      tk = (total_n > 1 && L->wk_pf) ? L->tk_pf : L->tk;
        const uint8_t *wv = (total_n > 1 && L->wv_pf) ? L->wv_pf : L->wv;
        const int      tv = (total_n > 1 && L->wv_pf) ? L->tv_pf : L->tv;
        const uint8_t *wo = (total_n > 1 && L->wo_pf) ? L->wo_pf : L->wo;
        const int      to = (total_n > 1 && L->wo_pf) ? L->to_pf : L->to;
        const float *h_rot = m->h_buf;
        if (lmask & (TRIPI_V4_HDMD_WQ | TRIPI_V4_HDMD_WK | TRIPI_V4_HDMD_WV)) {
            v4_moe_int_hdmd_transform_batch(m, m->h_buf, m->hdmd_buf, total_n, H, 0, 0, 0);
            h_rot = m->hdmd_buf;
        }
        if (s->attn_q_gated == 3 && L->wattn_gate) {
            const uint8_t *wg_a = (total_n > 1 && L->wattn_gate_pf) ? L->wattn_gate_pf : L->wattn_gate;
            const int      tg_a = (total_n > 1 && L->wattn_gate_pf) ? L->tattn_gate_pf : L->tattn_gate;
            v4_linear_batch(m->rt, &m->abuf, wq,   tq,   q_dim, H, total_n, (lmask & TRIPI_V4_HDMD_WQ) ? h_rot : m->h_buf, m->q_buf, q_dim);
            v4_linear_batch(m->rt, &m->abuf, wg_a, tg_a, NH,    H, total_n, m->h_buf, m->gdn_z, NH);
        } else if (s->attn_q_gated == 2 && L->wattn_gate) {
            const uint8_t *wg_a = (total_n > 1 && L->wattn_gate_pf) ? L->wattn_gate_pf : L->wattn_gate;
            const int      tg_a = (total_n > 1 && L->wattn_gate_pf) ? L->tattn_gate_pf : L->tattn_gate;
            v4_linear_batch(m->rt, &m->abuf, wq,   tq,   q_dim, H, total_n, (lmask & TRIPI_V4_HDMD_WQ) ? h_rot : m->h_buf, m->q_buf, q_dim);
            v4_linear_batch(m->rt, &m->abuf, wg_a, tg_a, q_dim, H, total_n, m->h_buf, m->gdn_z, q_dim);
        } else if (s->attn_q_gated == 1) {
            v4_linear_batch(m->rt, &m->abuf, wq, tq, 2 * q_dim, H, total_n, (lmask & TRIPI_V4_HDMD_WQ) ? h_rot : m->h_buf, m->qg_buf, 2 * q_dim);
            for (int t = 0; t < total_n; t++) {
                const float *qg = m->qg_buf + (size_t)t * (size_t)(2 * q_dim);
                float *qt = m->q_buf + (size_t)t * (size_t)q_dim;
                float *gt = m->gdn_z + (size_t)t * (size_t)q_dim;
                for (int h = 0; h < NH; h++) {
                    memcpy(qt + (size_t)h * (size_t)HD, qg + (size_t)h * (size_t)(2 * HD),      (size_t)HD * sizeof(float));
                    memcpy(gt + (size_t)h * (size_t)HD, qg + (size_t)h * (size_t)(2 * HD) + HD, (size_t)HD * sizeof(float));
                }
            }
        } else {
            v4_linear_batch(m->rt, &m->abuf, wq, tq, q_dim, H, total_n, (lmask & TRIPI_V4_HDMD_WQ) ? h_rot : m->h_buf, m->q_buf, q_dim);
        }
        v4_linear_batch(m->rt, &m->abuf, wk, tk, kv_dim, H, total_n, (lmask & TRIPI_V4_HDMD_WK) ? h_rot : m->h_buf, m->k_buf, kv_dim);
        v4_linear_batch(m->rt, &m->abuf, wv, tv, kv_dim, H, total_n, (lmask & TRIPI_V4_HDMD_WV) ? h_rot : m->h_buf, m->v_buf, kv_dim);

        const float *rc = (L->is_swa && m->rope_cos_swa) ? m->rope_cos_swa : m->rope_cos;
        const float *rs = (L->is_swa && m->rope_sin_swa) ? m->rope_sin_swa : m->rope_sin;
        const int eff_win   = L->is_swa ? s->swa_window : m->kv_window;
        const int eff_sinks = L->is_swa ? 0 : m->kv_sinks;
        const int rcap      = L->is_swa ? 0 : m->kv_ring_cap;
        const int rsinks    = L->is_swa ? 0 : m->kv_ring_sinks;
        for (int b = 0; b < B; b++) {
            TriPiV4MoeSlot *sl = &m->slots[slot_ids[b]];
            const int off = offs[b], nb = lens[b], pos0 = pos0s[b];
            for (int t = 0; t < nb; t++) {
                float *qt = m->q_buf + (size_t)(off + t) * (size_t)q_dim;
                float *kt = m->k_buf + (size_t)(off + t) * (size_t)kv_dim;
                float *vt = m->v_buf + (size_t)(off + t) * (size_t)kv_dim;
                if (L->q_norm) for (int h = 0; h < NH;  h++) v4_rmsnorm(qt + (size_t)h * (size_t)HD, L->q_norm, HD, s->eps, qt + (size_t)h * (size_t)HD);
                if (L->k_norm) for (int h = 0; h < NKV; h++) v4_rmsnorm(kt + (size_t)h * (size_t)HD, L->k_norm, HD, s->eps, kt + (size_t)h * (size_t)HD);
                if (L->use_rope) {
                    int rp = pos0 + t;
                    if (sl->mrope_active) {
                        int64_t rp64 = (int64_t)rp + (int64_t)sl->mrope_delta;
                        if (rp64 < 0) rp64 = 0;
                        else if (rp64 >= (int64_t)s->tmax) rp64 = (int64_t)(s->tmax - 1);
                        rp = (int)rp64;
                    }
                    v4_rope_apply_partial(qt, NH,  HD, s->rope_dim, rp, s->rope_type, rc, rs);
                    v4_rope_apply_partial(kt, NKV, HD, s->rope_dim, rp, s->rope_type, rc, rs);
                }
                const int pk = v4_kv_phys_pos(pos0 + t, rcap, rsinks);
                v4_kv_store_row(sl->k_cache[l], sl->v_cache[l], pk, kt, vt, NKV, HD, m->kv_type);
            }
            TriPiV4AttnParams ap = {
                .q_all         = m->q_buf + (size_t)off * (size_t)q_dim,
                .k_cache       = sl->k_cache[l],
                .v_cache       = sl->v_cache[l],
                .out_all       = m->attn_buf + (size_t)off * (size_t)q_dim,
                .NH            = NH,
                .NKV           = NKV,
                .HD            = HD,
                .M             = nb,
                .pos0          = pos0,
                .swa_window    = eff_win,
                .scale         = 1.0f / sqrtf((float)HD),
                .kv_sinks      = eff_sinks,
                .q_stride      = 0,
                .attn_mode     = 0,
                .block_mask    = NULL,
                .bm_stride     = 0,
                .kv_type       = m->kv_type,
                .v_kv_type     = -1,
                .kv_ring_cap   = rcap,
                .kv_ring_sinks = rsinks,
                .kv_min_pos    = v4_moe_layer_kv_min_pos(m, L)
            };
            tripi_v4_attn_exec(m->rt, &m->fd, &ap);
        }
        if (s->attn_q_gated == 3 && L->wattn_gate) {
            for (int t = 0; t < total_n; t++) {
                const float *gt = m->gdn_z + (size_t)t * (size_t)NH;
                float *at = m->attn_buf + (size_t)t * (size_t)q_dim;
                for (int h = 0; h < NH; h++) {
                    float sig = 1.0f / (1.0f + expf(-gt[h]));
                    v4_scale_f32_vec(at + (size_t)h * (size_t)HD, sig, HD);
                }
            }
        } else if (s->attn_q_gated == 1 || (s->attn_q_gated == 2 && L->wattn_gate)) {
            const int tot = total_n * q_dim;
            int i = 0;
#if defined(__aarch64__)
            for (; i + 4 <= tot; i += 4) {
                float32x4_t sig = tripi_sigmoid_f32x4(vld1q_f32(m->gdn_z + i));
                vst1q_f32(m->attn_buf + i, vmulq_f32(vld1q_f32(m->attn_buf + i), sig));
            }
#endif
            for (; i < tot; i++) m->attn_buf[i] *= tripi_sigmoid_f32(m->gdn_z[i]);
        }
        const float *o_in = m->attn_buf;
        if (lmask & TRIPI_V4_HDMD_WO) {
            v4_moe_int_hdmd_transform_batch(m, m->attn_buf, m->hdmd_buf, total_n, q_dim, 0, 0, 0);
            o_in = m->hdmd_buf;
        }
        v4_linear_batch(m->rt, &m->abuf, wo, to, H, q_dim, total_n, o_in, m->o_buf, H);
    }

    if (L->post_attn_norm) {
        const float pn_eps = (s->post_norm_eps > 0.0f) ? s->post_norm_eps : s->eps;
        for (int t = 0; t < total_n; t++) {
            v4_rmsnorm(m->o_buf + (size_t)t * (size_t)H, L->post_attn_norm, H, pn_eps,
                       m->o_buf + (size_t)t * (size_t)H);
        }
    }
    v4_add_vec_f32(m->x_buf, m->o_buf, total_n * H);
    for (int t = 0; t < total_n; t++) {
        v4_rmsnorm(m->x_buf + (size_t)t * (size_t)H, L->ffn_norm, H, s->eps, m->h_buf + (size_t)t * (size_t)H);
    }
}

int tripi_v4_moe_batch_begin(
    TriPiV4Moe *m, int B, const int32_t *slot_ids, const int32_t *pos0s, const int32_t *lens,
    const int32_t *flat_ids, int is_verify
) {
    if (!m || !m->active ||
        v4_validate_batch_slots(B, TRIPI_V4_MOE_MAX_BATCH, TRIPI_V4_MOE_MAX_SLOTS, slot_ids) != 0 ||
        !pos0s || !lens || !flat_ids) return -1;
    if (m->loopres_active || m->stream_store != NULL) {
        m->stream_last_err = -7;
        return -7;
    }
    const TriPiV4MoeSpec *s = &m->spec;
    const int H = s->H;
    const size_t emb_rb = tripi_ggml_row_bytes(s->tok_embd_type, H);
    int total_n = 0;
    for (int b = 0; b < B; b++) {
        if (pos0s[b] < 0 || lens[b] <= 0 || pos0s[b] + lens[b] > s->tmax) return -2;
        if (is_verify && lens[b] > 16) return -3;
        int cap_req = pos0s[b] + lens[b] + 16;
        if (cap_req > s->tmax) cap_req = s->tmax;
        if (v4_moe_slot_ensure_internal(m, slot_ids[b], cap_req, is_verify ? 1 : 0) != 0) return -4;
        total_n += lens[b];
    }
    if (total_n <= 0 || total_n > m->max_pf) return -5;
    for (int t = 0; t < total_n; t++) {
        if (flat_ids[t] < 0 || flat_ids[t] >= s->vocab) return -6;
    }
    const int inv_emb = (m->hdmd_block_size > 0 && (m->hdmd_global_mask & TRIPI_V4_HDMD_EMBD));
    for (int t = 0; t < total_n; t++) {
        float *xt = m->x_buf + (size_t)t * (size_t)H;
        tripi_dequant_row(s->tok_embd + (size_t)flat_ids[t] * emb_rb, s->tok_embd_type, H, xt);
        if (inv_emb) v4_moe_int_hdmd_inverse_row(m, xt, H);
        if (s->embd_rms_norm) v4_rmsnorm(xt, NULL, H, s->eps, xt);
    }
    m->prof.calls++;
    m->prof.tokens_exec += (uint64_t)total_n;
    return total_n;
}

void tripi_v4_moe_batch_attn_prep(
    TriPiV4Moe *m, int layer, int B, const int32_t *slot_ids, const int32_t *pos0s, const int32_t *lens,
    int is_verify, float *npu_hin_va
) {
    if (!m || !m->active || layer < 0 || layer >= m->spec.nl ||
        v4_validate_batch_slots(B, TRIPI_V4_MOE_MAX_BATCH, TRIPI_V4_MOE_MAX_SLOTS, slot_ids) != 0 ||
        !pos0s || !lens) return;
    int32_t offs[TRIPI_V4_MOE_MAX_BATCH + 1];
    offs[0] = 0;
    for (int b = 0; b < B; b++) {
        if (!m->slots[slot_ids[b]].allocated || lens[b] <= 0) return;
        offs[b + 1] = offs[b] + lens[b];
    }
    const int total_n = offs[B];
    if (total_n <= 0 || total_n > m->max_pf) return;
    v4_moe_batch_attn_and_ffn_norm(m, layer, B, slot_ids, pos0s, lens, offs, total_n, is_verify);
    if (npu_hin_va) {
        const size_t bytes = (size_t)total_n * (size_t)m->spec.H * sizeof(float);
        memcpy(npu_hin_va, m->h_buf, bytes);
        if (m->env_npu_nc_maint) {
            v4_moe_dc_cvac_range(npu_hin_va, bytes);
            v4_moe_dsb_sy();
        }
    }
}

void tripi_v4_moe_batch_end(
    TriPiV4Moe *m, int B, const int32_t *slot_ids, const int32_t *pos0s, const int32_t *lens,
    int is_verify, int emit_all_h, float *out_h_final_opt, int32_t *out_argmax_opt
) {
    if (!m || !m->active ||
        v4_validate_batch_slots(B, TRIPI_V4_MOE_MAX_BATCH, TRIPI_V4_MOE_MAX_SLOTS, slot_ids) != 0 ||
        !pos0s || !lens) return;
    const TriPiV4MoeSpec *s = &m->spec;
    const int H = s->H;
    int32_t offs[TRIPI_V4_MOE_MAX_BATCH + 1];
    offs[0] = 0;
    for (int b = 0; b < B; b++) {
        if (!m->slots[slot_ids[b]].allocated || lens[b] <= 0) return;
        offs[b + 1] = offs[b] + lens[b];
    }
    const int total_n = offs[B];
    if (total_n <= 0 || total_n > m->max_pf) return;
    if (!is_verify) {
        for (int b = 0; b < B; b++) {
            m->slots[slot_ids[b]].n_pos = pos0s[b] + lens[b];
        }
    }
    for (int t = 0; t < total_n; t++) {
        v4_rmsnorm(m->x_buf + (size_t)t * (size_t)H, s->out_norm, H, s->eps, m->h_buf + (size_t)t * (size_t)H);
    }
    if (out_h_final_opt) {
        if (!is_verify && !emit_all_h && !out_argmax_opt) {
            for (int b = 0; b < B; b++) {
                memcpy(out_h_final_opt + (size_t)b * (size_t)H,
                       m->h_buf + (size_t)(offs[b + 1] - 1) * (size_t)H, (size_t)H * sizeof(float));
            }
        } else {
            memcpy(out_h_final_opt, m->h_buf, (size_t)total_n * (size_t)H * sizeof(float));
        }
    }
    if (out_argmax_opt) {
        const float *h_in = m->h_buf;
        if (m->hdmd_block_size > 0 && (m->hdmd_global_mask & TRIPI_V4_HDMD_OUTPUT)) {
            v4_moe_int_hdmd_transform_batch(m, m->h_buf, m->hdmd_buf, total_n, H, 0, 0, 0);
            h_in = m->hdmd_buf;
        }
        v4_run_head_batch_argmax(m->rt, &m->abuf, s->output_w, s->output_type, s->vocab, H,
                                 h_in, total_n, out_argmax_opt);
    }
}

int tripi_v4_moe_batch_forward(
    TriPiV4Moe *m, int B, const int32_t *slot_ids, const int32_t *pos0s, const int32_t *lens,
    const int32_t *flat_ids, int is_verify,
    int32_t *out_argmax_opt, float *out_h_final_opt
) {
    if (!m || !m->active ||
        v4_validate_batch_slots(B, TRIPI_V4_MOE_MAX_BATCH, TRIPI_V4_MOE_MAX_SLOTS, slot_ids) != 0 ||
        !pos0s || !lens || !flat_ids) return -1;
    if (m->loopres_active || m->stream_store != NULL) {
        m->stream_last_err = -7;
        return -7;
    }
    const TriPiV4MoeSpec *s = &m->spec;
    for (int l = 0; l < s->nl; l++) {
        if (!m->layers[l].is_dense_ffn && s->NE > 0 &&
            (!m->layers[l].wgate_exps || !m->layers[l].wup_exps || !m->layers[l].wdown_exps)) {
            m->stream_last_err = -7;
            return -7;
        }
    }
    const int H = s->H;
    const int TOPK = v4_moe_active_topk(m);

    int32_t offs[TRIPI_V4_MOE_MAX_BATCH + 1];
    offs[0] = 0;
    for (int b = 0; b < B; b++) offs[b + 1] = offs[b] + lens[b];

    const int total_n = tripi_v4_moe_batch_begin(m, B, slot_ids, pos0s, lens, flat_ids, is_verify);
    if (total_n < 0) return total_n;

    int32_t *top_ids = (TOPK > 0) ? m->batch_top_ids : NULL;
    float   *top_wts = (TOPK > 0) ? m->batch_top_wts : NULL;
    if (TOPK > 0 && (!top_ids || !top_wts || (size_t)total_n * (size_t)TOPK > m->top_buf_cap)) return -6;

    for (int l = 0; l < s->nl; l++) {
        const TriPiV4MoeLayer *L = &m->layers[l];
        const uint32_t lmask = v4_moe_int_hdmd_layer_mask(m, l);

        v4_moe_batch_attn_and_ffn_norm(m, l, B, slot_ids, pos0s, lens, offs, total_n, is_verify);

        if (L->is_dense_ffn) {
            const int dff = L->ff_exp;
            const uint8_t *wg = (total_n > 1 && L->wgate_pf_exps) ? L->wgate_pf_exps : L->wgate_exps;
            const int      tg = (total_n > 1 && L->wgate_pf_exps) ? L->tgate_pf      : L->tgate;
            const uint8_t *wu = (total_n > 1 && L->wup_pf_exps)   ? L->wup_pf_exps   : L->wup_exps;
            const int      tu = (total_n > 1 && L->wup_pf_exps)   ? L->tup_pf        : L->tup;
            const uint8_t *wd = (total_n > 1 && L->wdown_pf_exps) ? L->wdown_pf_exps : L->wdown_exps;
            const int      td = (total_n > 1 && L->wdown_pf_exps) ? L->tdown_pf      : L->tdown;
            const float *h_rot = m->h_buf;
            if (lmask & (TRIPI_V4_HDMD_GATE | TRIPI_V4_HDMD_UP)) {
                v4_moe_int_hdmd_transform_batch(m, m->h_buf, m->hdmd_buf, total_n, H, 0, 0, 0);
                h_rot = m->hdmd_buf;
            }
            v4_linear_batch(m->rt, &m->abuf, wg, tg, dff, H, total_n, (lmask & TRIPI_V4_HDMD_GATE) ? h_rot : m->h_buf, m->dense_gate, dff);
            v4_linear_batch(m->rt, &m->abuf, wu, tu, dff, H, total_n, (lmask & TRIPI_V4_HDMD_UP)   ? h_rot : m->h_buf, m->dense_up,   dff);
            if (s->act_type == 1) {
                for (int t = 0; t < total_n; t++) {
                    float *gt = m->dense_gate + (size_t)t * (size_t)dff;
                    const float *ut = m->dense_up + (size_t)t * (size_t)dff;
                    for (int i = 0; i < dff; i++) gt[i] = (gt[i] > 0.0f ? gt[i] : 0.0f) * ut[i];
                }
            } else {
                v4_swiglu_batch(m->rt, NULL, m->dense_gate, m->dense_up, m->dense_gate, total_n, dff, 0);
            }
            if (lmask & TRIPI_V4_HDMD_DOWN) {
                v4_moe_int_hdmd_transform_batch(m, m->dense_gate, m->dense_gate, total_n, dff, 0, 0, 0);
            }
            v4_linear_batch(m->rt, &m->abuf, wd, td, H, dff, total_n, m->dense_gate, m->o_buf, H);
            if (L->post_ffw_norm) {
                const float pn_eps = (s->post_norm_eps > 0.0f) ? s->post_norm_eps : s->eps;
                for (int t = 0; t < total_n; t++) {
                    v4_rmsnorm(m->o_buf + (size_t)t * (size_t)H, L->post_ffw_norm, H, pn_eps,
                               m->o_buf + (size_t)t * (size_t)H);
                }
            }
            v4_add_vec_f32(m->x_buf, m->o_buf, total_n * H);
            continue;
        }

        v4_moe_int_route_tokens(m, L, s->pre_attn_router ? m->router_in : m->h_buf, total_n, top_ids, top_wts);
        if (total_n == 1) {
            if (v4_moe_int_run_m1_experts(m, L, top_ids, top_wts, TOPK) != 0) return -1;
            v4_moe_int_reduce_m1_acc(m->x_buf, m->thr_acc, TOPK, H);
        } else {
            memset(m->moe_out, 0, (size_t)total_n * (size_t)H * sizeof(float));
            tripi_v4_moe_run_experts_batch(m, l, m->h_buf, total_n, top_ids, top_wts, 0, s->NE, m->moe_out);
            if (m->stream_last_err != 0) return -1;
            v4_add_vec_f32(m->x_buf, m->moe_out, total_n * H);
        }

        if (L->shexp_ff > 0) {
            const int sff = L->shexp_ff;
            const uint8_t *wg = (total_n > 1 && L->wshexp_gate_pf) ? L->wshexp_gate_pf : L->wshexp_gate;
            const int      tg = (total_n > 1 && L->wshexp_gate_pf) ? L->tshexp_gate_pf : L->tshexp_gate;
            const uint8_t *wu = (total_n > 1 && L->wshexp_up_pf)   ? L->wshexp_up_pf   : L->wshexp_up;
            const int      tu = (total_n > 1 && L->wshexp_up_pf)   ? L->tshexp_up_pf   : L->tshexp_up;
            const uint8_t *wd = (total_n > 1 && L->wshexp_down_pf) ? L->wshexp_down_pf : L->wshexp_down;
            const int      td = (total_n > 1 && L->wshexp_down_pf) ? L->tshexp_down_pf : L->tshexp_down;
            v4_linear_batch(m->rt, &m->abuf, wg, tg, sff, H, total_n, m->h_buf, m->dense_gate, sff);
            v4_linear_batch(m->rt, &m->abuf, wu, tu, sff, H, total_n, m->h_buf, m->dense_up,   sff);
            v4_swiglu_batch(m->rt, NULL, m->dense_gate, m->dense_up, m->dense_gate, total_n, sff, 0);
            v4_linear_batch(m->rt, &m->abuf, wd, td, H, sff, total_n, m->dense_gate, m->o_buf, H);
            for (int t = 0; t < total_n; t++) {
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
                v4_add_vec_scaled_f32(m->x_buf + (size_t)t * (size_t)H, m->o_buf + (size_t)t * (size_t)H, H, sg);
            }
        }
    }

    tripi_v4_moe_batch_end(m, B, slot_ids, pos0s, lens, is_verify, 0, out_h_final_opt, out_argmax_opt);
    return 0;
}
