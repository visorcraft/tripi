/*
 * tripi_pixel_batch.inc - Stage-grouped continuous batching (Q8_0 I8MM SMMLA)
 * for pixelLM-10M.
 *
 * Included directly by csrc/tripi_pixel.c.
 *
 * Groups concurrent independent TriPiPixelState streams by execution stage:
 *   1. Global-ready streams: batched M x 448 SMMLA across 24 virtual global layers
 *   2. Local-AdaLN-ready streams: batched (3*M) x 256 SMMLA across 2 local blocks
 *   3. Local pixel-0 & pixel-1 streams: batched M x 256 SMMLA across 6 virtual local layers
 *   4. Channel-head streams (R/G/B): batched M x 256 SMMLA per channel head
 */

#define PX_BATCH_TILE 32

typedef struct {
    const float *x_mat;
    const float *norm_w;
    const float *shift;      /* shared if per_row_mod == NULL */
    const float *scale;
    TriPiPixelState **sts;   /* non-NULL for local per-stream mod */
    int          mod_off;    /* float offset into st->local_mod */
    int          M;
    int          H;
    int          K_pad;
    int          ng;
    int8_t      *xq;
    float       *xs;
} PxBatchNormQuantJob;

static void px_job_batch_norm_quant(int tid, int na, void *arg) {
    PxBatchNormQuantJob *j = (PxBatchNormQuantJob *)arg;
    for (int mi = tid; mi < j->M; mi += na) {
        const float *s = j->sts ? (j->sts[mi]->local_mod + j->mod_off) : j->shift;
        const float *sc = j->sts ? (j->sts[mi]->local_mod + j->mod_off + j->H) : j->scale;
        px_rmsnorm_mod_q8_0(j->x_mat + (size_t)mi * (size_t)j->H, j->norm_w, s, sc, j->H,
                            j->xq + (size_t)mi * (size_t)j->K_pad,
                            j->xs + (size_t)mi * (size_t)j->ng);
    }
}

typedef struct {
    const float *w12_mat;
    int          M;
    int          inter;
    int          K_pad;
    int          ng;
    int8_t      *xq;
    float       *xs;
} PxBatchSwigluQuantJob;

static void px_job_batch_swiglu_quant(int tid, int na, void *arg) {
    PxBatchSwigluQuantJob *j = (PxBatchSwigluQuantJob *)arg;
    float sw[PX_MAX_GINTER];
    for (int mi = tid; mi < j->M; mi += na) {
        const float *wm = j->w12_mat + (size_t)mi * (size_t)(2 * j->inter);
        for (int i = 0; i < j->inter; i++) sw[i] = px_silu(wm[i]) * wm[j->inter + i];
        px_quant_x_q8_0(sw, j->inter, j->K_pad,
                        j->xq + (size_t)mi * (size_t)j->K_pad,
                        j->xs + (size_t)mi * (size_t)j->ng);
    }
}

typedef struct {
    const PxBlock  *blk;
    TriPiPixelState **sts;
    const int      *positions;
    float          *qkv_mat;
    float          *attn_mat;
    const float   (*rope_cos)[PX_HD];
    const float   (*rope_sin)[PX_HD];
    int             M;
    int             H;
    int             NH;
    int             vdepth;
    int             is_local;
} PxBatchAttnJob;

static void px_job_batch_attn(int tid, int na, void *arg) {
    PxBatchAttnJob *j = (PxBatchAttnJob *)arg;
    int total = j->M * j->NH;
    for (int idx = tid; idx < total; idx += na) {
        int mi = idx / j->NH;
        int h  = idx % j->NH;
        TriPiPixelState *st = j->sts[mi];
        int pos = j->positions[mi];
        int seq_len = pos + 1;

        float *qkv = j->qkv_mat + (size_t)mi * (size_t)(3 * j->H);
        float *qh = qkv + h * PX_HD;
        float *kh = qkv + j->H + h * PX_HD;
        float *vh = qkv + 2 * j->H + h * PX_HD;
        float *yh = j->attn_mat + (size_t)mi * (size_t)j->H + h * PX_HD;

        uint16_t *kv_k = j->is_local ? st->local_k : st->global_k;
        uint16_t *kv_v = j->is_local ? st->local_v : st->global_v;
        uint16_t *k_dst = j->is_local ? px_lkv_ptr(kv_k, j->vdepth, h, pos)
                                      : px_gkv_ptr(kv_k, j->vdepth, h, pos);
        uint16_t *v_dst = j->is_local ? px_lkv_ptr(kv_v, j->vdepth, h, pos)
                                      : px_gkv_ptr(kv_v, j->vdepth, h, pos);

        const float *cos_p = j->rope_cos[pos];
        const float *sin_p = j->rope_sin[pos];

        px_rmsnorm(kh, j->blk->k_norm_f32, kh, PX_HD, 0);
        px_rope_apply(kh, cos_p, sin_p, PX_HD, 0);
        px_f32_to_bf16_vec(kh, k_dst, PX_HD);
        px_f32_to_bf16_vec(vh, v_dst, PX_HD);

        if (seq_len == 1) {
            memcpy(yh, vh, PX_HD * sizeof(float));
            continue;
        }

        px_rmsnorm(qh, j->blk->q_norm_f32, qh, PX_HD, 0);
        px_rope_apply(qh, cos_p, sin_p, PX_HD, 0);
        uint16_t q_bf[PX_HD] __attribute__((aligned(64)));
        px_f32_to_bf16_vec(qh, q_bf, PX_HD);

        if (j->is_local && seq_len == 2) {
            const uint16_t *k0 = px_lkv_ptr(kv_k, j->vdepth, h, 0);
            const uint16_t *v0 = px_lkv_ptr(kv_v, j->vdepth, h, 0);
            float dot0 = px_dot_bf16_64(q_bf, k0);
            float dot1 = px_dot_bf16_64(q_bf, k_dst);
            float a = 1.0f / (1.0f + expf(-((dot0 - dot1) * PX_ATTN_SCALE)));
            float b = 1.0f - a;
            for (int d = 0; d < PX_HD; d++) {
                yh[d] = a * px_bf16_to_f32(v0[d]) + b * vh[d];
            }
            continue;
        }

        float scores[PX_MAX_PATCHES];
        float max_s = -1e30f;
        for (int t = 0; t < seq_len; t++) {
            const uint16_t *kt = j->is_local ? px_lkv_ptr(kv_k, j->vdepth, h, t)
                                             : px_gkv_ptr(kv_k, j->vdepth, h, t);
            float sc = px_dot_bf16_64(q_bf, kt) * PX_ATTN_SCALE;
            scores[t] = sc;
            if (sc > max_s) max_s = sc;
        }
        float sum_e = 0.0f;
        for (int t = 0; t < seq_len; t++) {
            scores[t] = expf(scores[t] - max_s);
            sum_e += scores[t];
        }
        float inv_e = 1.0f / sum_e;
        memset(yh, 0, PX_HD * sizeof(float));
        for (int t = 0; t < seq_len; t++) {
            const uint16_t *vt = j->is_local ? px_lkv_ptr(kv_v, j->vdepth, h, t)
                                             : px_gkv_ptr(kv_v, j->vdepth, h, t);
            px_axpy_bf16_64(yh, scores[t] * inv_e, vt);
        }
    }
}

/* Stage 1: Run one global patch for M independent streams together via Q8_0 I8MM SMMLA. */
static void px_batch_stage_global_q8(const TriPiPixelModel *m, TriPiPixelState **sts, int M) {
    int gd = m->info.global_dim;
    int ld = m->info.local_dim;
    int NH = m->info.global_heads;
    int inter = m->g_inter;
    int n_act = m->pool->n_threads;

    for (int off = 0; off < M; off += PX_BATCH_TILE) {
        int cur_M = M - off;
        if (cur_M > PX_BATCH_TILE) cur_M = PX_BATCH_TILE;
        TriPiPixelState **sub = sts + off;

        int positions[PX_BATCH_TILE];
        float  gx[PX_BATCH_TILE * PX_MAX_GD] __attribute__((aligned(64)));
        int8_t xq[PX_BATCH_TILE * (PX_MAX_GINTER + 32)] __attribute__((aligned(64)));
        float  xs[PX_BATCH_TILE * ((PX_MAX_GINTER + 32) / 32)] __attribute__((aligned(64)));
        int8_t xp[(PX_BATCH_TILE / 2) * ((PX_MAX_GINTER + 32) / 32) * 64] __attribute__((aligned(64)));
        float  qkv[PX_BATCH_TILE * 3 * PX_MAX_GD] __attribute__((aligned(64)));
        float  attn_out[PX_BATCH_TILE * PX_MAX_GD] __attribute__((aligned(64)));
        float  proj_out[PX_BATCH_TILE * PX_MAX_GD] __attribute__((aligned(64)));
        float  w12_out[PX_BATCH_TILE * 2 * PX_MAX_GINTER] __attribute__((aligned(64)));

        for (int mi = 0; mi < cur_M; mi++) {
            int p_idx = sub[mi]->g_kv_len;
            positions[mi] = p_idx;
            float *gxm = gx + (size_t)mi * (size_t)gd;
            if (p_idx == 0) {
                memcpy(gxm, m->bos_patch_f32, (size_t)gd * sizeof(float));
            } else {
                const uint8_t *prev_bytes = sub[mi]->raw + (p_idx - 1) * PX_BPP;
                uint16_t emb_cat[PX_BPP * PX_BYTE_EMB] __attribute__((aligned(64)));
                for (int b = 0; b < PX_BPP; b++) {
                    memcpy(emb_cat + b * PX_BYTE_EMB,
                           m->byte_embed_w + (size_t)prev_bytes[b] * PX_BYTE_EMB,
                           PX_BYTE_EMB * sizeof(uint16_t));
                }
                px_bf16_matvec_rows(m->patch_proj_w, NULL, emb_cat, gxm, 0, gd,
                                    PX_BPP * PX_BYTE_EMB, 0);
            }
        }

        int gl = m->info.global_loops;
        int gb = m->info.global_layers;
        for (int loop = 0; loop < gl; loop++) {
            for (int blk_i = 0; blk_i < gb; blk_i++) {
                const PxBlock *blk = &m->g_blocks[blk_i];
                int vdepth = loop * gb + blk_i;
                const float *mod6 = m->global_mod + (size_t)vdepth * (size_t)(6 * gd);
                const float *s1 = mod6 + 0 * gd, *sc1 = mod6 + 1 * gd, *g1 = mod6 + 2 * gd;
                const float *s2 = mod6 + 3 * gd, *sc2 = mod6 + 4 * gd, *g2 = mod6 + 5 * gd;

                PxBatchNormQuantJob n1_j = {
                    gx, blk->n1_f32, s1, sc1, NULL, 0,
                    cur_M, gd, blk->qkv_q8.K_pad, blk->qkv_q8.ng, xq, xs
                };
                px_pool_dispatch(m->pool, px_job_batch_norm_quant, &n1_j, n_act);
                px_q8_pack_x_pairs(xq, cur_M, blk->qkv_q8.K_pad, xp);
                PxQ8SmmlaJob qkv_j = { m->pool, &blk->qkv_q8, NULL, xp, xs, qkv, cur_M };
                px_pool_dispatch(m->pool, px_job_q8_smmla, &qkv_j, n_act);

                PxBatchAttnJob aj = {
                    blk, sub, positions, qkv, attn_out,
                    m->g_rope_cos, m->g_rope_sin, cur_M, gd, NH, vdepth, 0
                };
                px_pool_dispatch(m->pool, px_job_batch_attn, &aj, n_act);

                for (int mi = 0; mi < cur_M; mi++) {
                    px_quant_x_q8_0(attn_out + (size_t)mi * (size_t)gd, gd, blk->out_q8.K_pad,
                                    xq + (size_t)mi * (size_t)blk->out_q8.K_pad,
                                    xs + (size_t)mi * (size_t)blk->out_q8.ng);
                }
                px_q8_pack_x_pairs(xq, cur_M, blk->out_q8.K_pad, xp);
                PxQ8SmmlaJob out_j = { m->pool, &blk->out_q8, NULL, xp, xs, proj_out, cur_M };
                px_pool_dispatch(m->pool, px_job_q8_smmla, &out_j, n_act);
                for (int mi = 0; mi < cur_M; mi++) {
                    float *gxm = gx + (size_t)mi * (size_t)gd;
                    const float *pm = proj_out + (size_t)mi * (size_t)gd;
                    for (int i = 0; i < gd; i++) gxm[i] += g1[i] * pm[i];
                }

                PxBatchNormQuantJob n2_j = {
                    gx, blk->n2_f32, s2, sc2, NULL, 0,
                    cur_M, gd, blk->w12_q8.K_pad, blk->w12_q8.ng, xq, xs
                };
                px_pool_dispatch(m->pool, px_job_batch_norm_quant, &n2_j, n_act);
                px_q8_pack_x_pairs(xq, cur_M, blk->w12_q8.K_pad, xp);
                PxQ8SmmlaJob w12_j = { m->pool, &blk->w12_q8, NULL, xp, xs, w12_out, cur_M };
                px_pool_dispatch(m->pool, px_job_q8_smmla, &w12_j, n_act);

                PxBatchSwigluQuantJob sq_j = {
                    w12_out, cur_M, inter, blk->w3_q8.K_pad, blk->w3_q8.ng, xq, xs
                };
                px_pool_dispatch(m->pool, px_job_batch_swiglu_quant, &sq_j, n_act);
                px_q8_pack_x_pairs(xq, cur_M, blk->w3_q8.K_pad, xp);
                PxQ8SmmlaJob w3_j = { m->pool, &blk->w3_q8, NULL, xp, xs, proj_out, cur_M };
                px_pool_dispatch(m->pool, px_job_q8_smmla, &w3_j, n_act);
                for (int mi = 0; mi < cur_M; mi++) {
                    float *gxm = gx + (size_t)mi * (size_t)gd;
                    const float *pm = proj_out + (size_t)mi * (size_t)gd;
                    for (int i = 0; i < gd; i++) gxm[i] += g2[i] * pm[i];
                }
            }
        }

        float pctx_out[PX_BATCH_TILE * PX_MAX_LD] __attribute__((aligned(64)));
        for (int mi = 0; mi < cur_M; mi++) {
            float gh[PX_MAX_GD];
            px_rmsnorm(gx + (size_t)mi * (size_t)gd, m->global_norm_f32, gh, gd, 0);
            px_quant_x_q8_0(gh, gd, m->global_to_local_q8.K_pad,
                            xq + (size_t)mi * (size_t)m->global_to_local_q8.K_pad,
                            xs + (size_t)mi * (size_t)m->global_to_local_q8.ng);
        }
        px_q8_pack_x_pairs(xq, cur_M, m->global_to_local_q8.K_pad, xp);
        PxQ8SmmlaJob g2l_j = {
            m->pool, &m->global_to_local_q8, m->global_to_local_b_f32,
            xp, xs, pctx_out, cur_M
        };
        px_pool_dispatch(m->pool, px_job_q8_smmla, &g2l_j, n_act);
        for (int mi = 0; mi < cur_M; mi++) {
            int p_idx = positions[mi];
            memcpy(sub[mi]->pctx_cache + (size_t)p_idx * (size_t)ld,
                   pctx_out + (size_t)mi * (size_t)ld, (size_t)ld * sizeof(float));
            sub[mi]->g_kv_len = p_idx + 1;
        }
    }
}

/* Stage 2: Batched local AdaLN across M streams starting a new patch (3*M rows per block). */
static void px_batch_stage_local_adaln_q8(const TriPiPixelModel *m, TriPiPixelState **sts,
                                          const int *p_idxs, int M) {
    int ld = m->info.local_dim;
    int ll = m->info.local_loops;
    int lb = m->info.local_layers;
    int ng = ld / 32;
    int n_act = m->pool->n_threads;

    for (int off = 0; off < M; off += 16) {
        int cur_M = M - off;
        if (cur_M > 16) cur_M = 16;
        int total_rows = cur_M * ll; /* <= 48 */

        int8_t xq[48 * PX_MAX_LD] __attribute__((aligned(64)));
        float  xs[48 * (PX_MAX_LD / 32)] __attribute__((aligned(64)));
        int8_t xp[24 * (PX_MAX_LD / 32) * 64] __attribute__((aligned(64)));
        float  ymat[48 * 6 * PX_MAX_LD] __attribute__((aligned(64)));

        for (int mi = 0; mi < cur_M; mi++) {
            const float *pctx = sts[off + mi]->pctx_cache + (size_t)p_idxs[off + mi] * (size_t)ld;
            for (int loop = 0; loop < ll; loop++) {
                int r = mi * ll + loop;
                const float *llc = m->local_loop_cond_f32 + (size_t)loop * (size_t)ld;
                float u[PX_MAX_LD];
                for (int i = 0; i < ld; i++) u[i] = px_silu(pctx[i] + llc[i]);
                px_quant_x_q8_0(u, ld, ld, xq + (size_t)r * (size_t)ld, xs + (size_t)r * (size_t)ng);
            }
        }
        px_q8_pack_x_pairs(xq, total_rows, ld, xp);

        for (int blk = 0; blk < lb; blk++) {
            PxQ8SmmlaJob j = { m->pool, &m->l_blocks[blk].adaln_q8,
                               m->l_blocks[blk].adaln_b_f32, xp, xs, ymat, total_rows };
            px_pool_dispatch(m->pool, px_job_q8_smmla, &j, n_act);
            for (int mi = 0; mi < cur_M; mi++) {
                for (int loop = 0; loop < ll; loop++) {
                    int r = mi * ll + loop;
                    float *dst = sts[off + mi]->local_mod +
                                 ((size_t)loop * (size_t)lb + (size_t)blk) * (size_t)(6 * ld);
                    memcpy(dst, ymat + (size_t)r * (size_t)(6 * ld), (size_t)(6 * ld) * sizeof(float));
                }
            }
        }
        for (int mi = 0; mi < cur_M; mi++) {
            sts[off + mi]->l_patch = p_idxs[off + mi];
            sts[off + mi]->l_kv_len = 0;
        }
    }
}

/* Stage 3: Batched local pixel (all l_idx==0 or all l_idx==1) across M streams via SMMLA. */
static void px_batch_stage_local_pixel_q8(const TriPiPixelModel *m, TriPiPixelState **sts,
                                          const int *p_idxs, int l_idx, int M) {
    int ld = m->info.local_dim;
    int NH = m->info.local_heads;
    int inter = m->l_inter;
    int n_act = m->pool->n_threads;

    for (int off = 0; off < M; off += PX_BATCH_TILE) {
        int cur_M = M - off;
        if (cur_M > PX_BATCH_TILE) cur_M = PX_BATCH_TILE;
        TriPiPixelState **sub = sts + off;
        const int *sub_p = p_idxs + off;

        int positions[PX_BATCH_TILE];
        float  lx[PX_BATCH_TILE * PX_MAX_LD] __attribute__((aligned(64)));
        int8_t xq[PX_BATCH_TILE * (PX_MAX_LINTER + 32)] __attribute__((aligned(64)));
        float  xs[PX_BATCH_TILE * ((PX_MAX_LINTER + 32) / 32)] __attribute__((aligned(64)));
        int8_t xp[(PX_BATCH_TILE / 2) * ((PX_MAX_LINTER + 32) / 32) * 64] __attribute__((aligned(64)));
        float  qkv[PX_BATCH_TILE * 3 * PX_MAX_LD] __attribute__((aligned(64)));
        float  attn_out[PX_BATCH_TILE * PX_MAX_LD] __attribute__((aligned(64)));
        float  proj_out[PX_BATCH_TILE * PX_MAX_LD] __attribute__((aligned(64)));
        float  w12_out[PX_BATCH_TILE * 2 * PX_MAX_LINTER] __attribute__((aligned(64)));

        for (int mi = 0; mi < cur_M; mi++) {
            positions[mi] = l_idx;
            int p_idx = sub_p[mi];
            float *lxm = lx + (size_t)mi * (size_t)ld;
            const float *pctx = sub[mi]->pctx_cache + (size_t)p_idx * (size_t)ld;
            if (l_idx == 0 && p_idx == 0) {
                memcpy(lxm, m->bos_pixel_f32, (size_t)ld * sizeof(float));
            } else {
                const uint8_t *src_pix = (l_idx == 0) ? (sub[mi]->raw + p_idx * PX_BPP - 3)
                                                      : (sub[mi]->raw + p_idx * PX_BPP);
                uint16_t emb3[3 * PX_BYTE_EMB] __attribute__((aligned(64)));
                for (int b = 0; b < 3; b++) {
                    memcpy(emb3 + b * PX_BYTE_EMB,
                           m->byte_embed_w + (size_t)src_pix[b] * PX_BYTE_EMB,
                           PX_BYTE_EMB * sizeof(uint16_t));
                }
                px_bf16_matvec_rows(m->pixel_in_w, NULL, emb3, lxm, 0, ld, 3 * PX_BYTE_EMB, 0);
            }
            for (int i = 0; i < ld; i++) lxm[i] += pctx[i];
        }

        int ll = m->info.local_loops;
        int lb = m->info.local_layers;
        for (int loop = 0; loop < ll; loop++) {
            for (int blk_i = 0; blk_i < lb; blk_i++) {
                const PxBlock *blk = &m->l_blocks[blk_i];
                int vdepth = loop * lb + blk_i;

                PxBatchNormQuantJob n1_j = {
                    lx, blk->n1_f32, NULL, NULL, sub, vdepth * 6 * ld + 0 * ld,
                    cur_M, ld, blk->qkv_q8.K_pad, blk->qkv_q8.ng, xq, xs
                };
                px_pool_dispatch(m->pool, px_job_batch_norm_quant, &n1_j, n_act);
                px_q8_pack_x_pairs(xq, cur_M, blk->qkv_q8.K_pad, xp);
                PxQ8SmmlaJob qkv_j = { m->pool, &blk->qkv_q8, NULL, xp, xs, qkv, cur_M };
                px_pool_dispatch(m->pool, px_job_q8_smmla, &qkv_j, n_act);

                PxBatchAttnJob aj = {
                    blk, sub, positions, qkv, attn_out,
                    m->l_rope_cos, m->l_rope_sin, cur_M, ld, NH, vdepth, 1
                };
                px_pool_dispatch(m->pool, px_job_batch_attn, &aj, n_act);

                for (int mi = 0; mi < cur_M; mi++) {
                    px_quant_x_q8_0(attn_out + (size_t)mi * (size_t)ld, ld, blk->out_q8.K_pad,
                                    xq + (size_t)mi * (size_t)blk->out_q8.K_pad,
                                    xs + (size_t)mi * (size_t)blk->out_q8.ng);
                }
                px_q8_pack_x_pairs(xq, cur_M, blk->out_q8.K_pad, xp);
                PxQ8SmmlaJob out_j = { m->pool, &blk->out_q8, NULL, xp, xs, proj_out, cur_M };
                px_pool_dispatch(m->pool, px_job_q8_smmla, &out_j, n_act);
                for (int mi = 0; mi < cur_M; mi++) {
                    const float *g1 = sub[mi]->local_mod + (size_t)vdepth * (size_t)(6 * ld) + 2 * ld;
                    float *lxm = lx + (size_t)mi * (size_t)ld;
                    const float *pm = proj_out + (size_t)mi * (size_t)ld;
                    for (int i = 0; i < ld; i++) lxm[i] += g1[i] * pm[i];
                }

                PxBatchNormQuantJob n2_j = {
                    lx, blk->n2_f32, NULL, NULL, sub, vdepth * 6 * ld + 3 * ld,
                    cur_M, ld, blk->w12_q8.K_pad, blk->w12_q8.ng, xq, xs
                };
                px_pool_dispatch(m->pool, px_job_batch_norm_quant, &n2_j, n_act);
                px_q8_pack_x_pairs(xq, cur_M, blk->w12_q8.K_pad, xp);
                PxQ8SmmlaJob w12_j = { m->pool, &blk->w12_q8, NULL, xp, xs, w12_out, cur_M };
                px_pool_dispatch(m->pool, px_job_q8_smmla, &w12_j, n_act);

                PxBatchSwigluQuantJob sq_j = {
                    w12_out, cur_M, inter, blk->w3_q8.K_pad, blk->w3_q8.ng, xq, xs
                };
                px_pool_dispatch(m->pool, px_job_batch_swiglu_quant, &sq_j, n_act);
                px_q8_pack_x_pairs(xq, cur_M, blk->w3_q8.K_pad, xp);
                PxQ8SmmlaJob w3_j = { m->pool, &blk->w3_q8, NULL, xp, xs, proj_out, cur_M };
                px_pool_dispatch(m->pool, px_job_q8_smmla, &w3_j, n_act);
                for (int mi = 0; mi < cur_M; mi++) {
                    const float *g2 = sub[mi]->local_mod + (size_t)vdepth * (size_t)(6 * ld) + 5 * ld;
                    float *lxm = lx + (size_t)mi * (size_t)ld;
                    const float *pm = proj_out + (size_t)mi * (size_t)ld;
                    for (int i = 0; i < ld; i++) lxm[i] += g2[i] * pm[i];
                }
            }
        }

        for (int mi = 0; mi < cur_M; mi++) {
            px_rmsnorm(lx + (size_t)mi * (size_t)ld, m->local_norm_f32, sub[mi]->hp[l_idx], ld, 0);
            sub[mi]->l_kv_len = l_idx + 1;
        }
    }
}

/* Stage-grouped batch step across n_batch active states (caller holds px_pool_enter). */
static int px_step_batch_q8_locked(TriPiPixelModel *m, TriPiPixelState **states,
                                   const TriPiPixelGenParams *params, int n_batch,
                                   int *out_class_ids) {
    int ld = m->info.local_dim;
    int n_act = m->pool->n_threads;

    /* Scratch pointer lists on heap only if n_batch > 64 */
    TriPiPixelState *g_list[64], *a_list[64], *l0_list[64], *l1_list[64];
    int a_pidxs[64], l0_pidxs[64], l1_pidxs[64];
    int ch_idxs[3][64];
    int ch_cnt[3] = { 0, 0, 0 };

    if (n_batch > 64) {
        /* Chunk into batches of 64 */
        for (int off = 0; off < n_batch; off += 64) {
            int sub = n_batch - off;
            if (sub > 64) sub = 64;
            if (px_step_batch_q8_locked(m, states + off, params ? params + off : NULL,
                                        sub, out_class_ids + off) != 0) {
                return -1;
            }
        }
        return 0;
    }

    /* 1. Global stage: loop until all active streams have g_kv_len > p_idx */
    for (;;) {
        int ng = 0;
        for (int i = 0; i < n_batch; i++) {
            TriPiPixelState *st = states[i];
            if (st->raw_len >= m->info.max_bytes) continue;
            int p_idx = st->raw_len / PX_BPP;
            if (st->g_kv_len <= p_idx) g_list[ng++] = st;
        }
        if (ng == 0) break;
        if (ng == 1) px_compute_global_patch(m, g_list[0], g_list[0]->g_kv_len);
        else px_batch_stage_global_q8(m, g_list, ng);
    }

    /* 2. Local AdaLN stage: streams whose l_patch != p_idx */
    int na = 0;
    for (int i = 0; i < n_batch; i++) {
        TriPiPixelState *st = states[i];
        if (st->raw_len >= m->info.max_bytes) continue;
        int p_idx = st->raw_len / PX_BPP;
        if (st->l_patch != p_idx) {
            a_list[na] = st;
            a_pidxs[na] = p_idx;
            na++;
        }
    }
    if (na == 1) px_prepare_local_patch(m, a_list[0], a_pidxs[0]);
    else if (na > 1) px_batch_stage_local_adaln_q8(m, a_list, a_pidxs, na);

    /* 3a. Local pixel-0 stage */
    int nl0 = 0;
    for (int i = 0; i < n_batch; i++) {
        TriPiPixelState *st = states[i];
        if (st->raw_len >= m->info.max_bytes) continue;
        int p_idx = st->raw_len / PX_BPP;
        if (st->l_kv_len == 0) {
            l0_list[nl0] = st;
            l0_pidxs[nl0] = p_idx;
            nl0++;
        }
    }
    if (nl0 == 1) px_compute_local_pixel(m, l0_list[0], l0_pidxs[0], 0);
    else if (nl0 > 1) px_batch_stage_local_pixel_q8(m, l0_list, l0_pidxs, 0, nl0);

    /* 3b. Local pixel-1 stage */
    int nl1 = 0;
    for (int i = 0; i < n_batch; i++) {
        TriPiPixelState *st = states[i];
        if (st->raw_len >= m->info.max_bytes) continue;
        int p_idx = st->raw_len / PX_BPP;
        int l_idx = (st->raw_len % PX_BPP) / 3;
        if (l_idx == 1 && st->l_kv_len <= 1) {
            l1_list[nl1] = st;
            l1_pidxs[nl1] = p_idx;
            nl1++;
        }
    }
    if (nl1 == 1) px_compute_local_pixel(m, l1_list[0], l1_pidxs[0], 1);
    else if (nl1 > 1) px_batch_stage_local_pixel_q8(m, l1_list, l1_pidxs, 1, nl1);

    /* 4. Channel-head stage grouped by channel ci = 0, 1, 2 */
    for (int i = 0; i < n_batch; i++) {
        TriPiPixelState *st = states[i];
        if (st->raw_len >= m->info.max_bytes) {
            out_class_ids[i] = TRIPI_PIXEL_EOS_ID;
            continue;
        }
        int ci = st->raw_len % 3;
        ch_idxs[ci][ch_cnt[ci]++] = i;
    }

    for (int ci = 0; ci < 3; ci++) {
        int cnt = ch_cnt[ci];
        if (cnt == 0) continue;
        if (cnt == 1) {
            int idx = ch_idxs[ci][0];
            TriPiPixelState *st = states[idx];
            float logits[257];
            px_compute_logits_ready(m, st, logits);
            int cid = px_sample_class(logits, st->utf8_state, params ? &params[idx] : NULL, &st->rng_state);
            out_class_ids[idx] = cid;
            if (cid >= 0 && cid < 256) {
                st->raw[st->raw_len++] = (uint8_t)cid;
                int nxt = tripi_pixel_utf8_next_state(st->utf8_state, cid);
                st->utf8_state = (nxt >= 0) ? nxt : 0;
            }
            continue;
        }

        for (int off = 0; off < cnt; off += PX_BATCH_TILE) {
            int cur_M = cnt - off;
            if (cur_M > PX_BATCH_TILE) cur_M = PX_BATCH_TILE;

            int8_t xq[PX_BATCH_TILE * PX_MAX_LD] __attribute__((aligned(64)));
            float  xs[PX_BATCH_TILE * (PX_MAX_LD / 32)] __attribute__((aligned(64)));
            int8_t xp[(PX_BATCH_TILE / 2) * (PX_MAX_LD / 32) * 64] __attribute__((aligned(64)));
            float  logits_mat[PX_BATCH_TILE * 257] __attribute__((aligned(64)));
            int ng = ld / 32;

            for (int mi = 0; mi < cur_M; mi++) {
                TriPiPixelState *st = states[ch_idxs[ci][off + mi]];
                int l_idx = (st->raw_len % PX_BPP) / 3;
                const float *hp = st->hp[l_idx];
                float vec[PX_MAX_LD];
                if (ci == 0) {
                    memcpy(vec, hp, (size_t)ld * sizeof(float));
                } else if (ci == 1) {
                    const uint16_t *cr = m->cond_r_w + (size_t)st->raw[st->raw_len - 1] * (size_t)ld;
                    for (int k = 0; k < ld; k++) vec[k] = hp[k] + px_bf16_to_f32(cr[k]);
                } else {
                    const uint16_t *cr = m->cond_r_w + (size_t)st->raw[st->raw_len - 2] * (size_t)ld;
                    const uint16_t *cg = m->cond_g_w + (size_t)st->raw[st->raw_len - 1] * (size_t)ld;
                    for (int k = 0; k < ld; k++) {
                        vec[k] = hp[k] + px_bf16_to_f32(cr[k]) + px_bf16_to_f32(cg[k]);
                    }
                }
                px_quant_x_q8_0(vec, ld, ld, xq + (size_t)mi * (size_t)ld,
                                xs + (size_t)mi * (size_t)ng);
            }
            px_q8_pack_x_pairs(xq, cur_M, ld, xp);
            PxQ8SmmlaJob ch_j = {
                m->pool, &m->ch_head_q8[ci], m->ch_head_b_f32[ci],
                xp, xs, logits_mat, cur_M
            };
            px_pool_dispatch(m->pool, px_job_q8_smmla, &ch_j, n_act < 4 ? n_act : 4);

            for (int mi = 0; mi < cur_M; mi++) {
                int idx = ch_idxs[ci][off + mi];
                TriPiPixelState *st = states[idx];
                const float *lg = logits_mat + (size_t)mi * 257u;
                int cid = px_sample_class(lg, st->utf8_state, params ? &params[idx] : NULL, &st->rng_state);
                out_class_ids[idx] = cid;
                if (cid >= 0 && cid < 256) {
                    st->raw[st->raw_len++] = (uint8_t)cid;
                    int nxt = tripi_pixel_utf8_next_state(st->utf8_state, cid);
                    st->utf8_state = (nxt >= 0) ? nxt : 0;
                }
            }
        }
    }
    return 0;
}
