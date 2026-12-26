/*
 * tripi_v4_dense.c - Explicit Handle-Based Dense GQA Transformer Engine
 *                    for libtripi_v4 (ERNIE-4.5, Llama, Qwen2/3 Dense).
 *
 * 100% explicit handle-based:
 *   - ZERO file-scope mutable globals
 *   - ZERO TLS bindings, ZERO #define D
 *   - ZERO abort()/exit()
 *   - Dynamic 64B-aligned heap scratch, per-instance TriPiV4ActBuf &
 *     per-instance TriPiV4FlashDecodeScratch
 *   - Full feature parity with TriPiDenseSpec: fused wqkv_pf / wgu_pf /
 *     wo_pf / wdown_pf, q_norm / k_norm, NORM & NEOX RoPE, LoRA + scale,
 *     prefill, prefill_embeds, step, body_step, head_slice, logits, reset_kv.
 */
#define _GNU_SOURCE

#include "tripi_v4_kernels.h"
#include "tripi_anon_kv.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

struct TriPiV4Dense {
    TriPiRuntime             *rt;
    TriPiV4DenseSpec          spec;
    TriPiV4DenseLayer        *layers;
    uint16_t                **k_cache;
    uint16_t                **v_cache;
    size_t                    kv_map_bytes;
    float                    *rope_cos;
    float                    *rope_sin;
    int                       max_pf;
    int                       m1_native;
    float                    *x_buf;      /* [max_pf, H] */
    float                    *h_buf;      /* [max_pf, H] */
    float                    *q_buf;      /* [max_pf, NH * HD] */
    float                    *k_buf;      /* [max_pf, NKV * HD] */
    float                    *v_buf;      /* [max_pf, NKV * HD] */
    float                    *qkv_buf;    /* [max_pf, (NH + 2 * NKV) * HD] */
    float                    *attn_buf;   /* [max_pf, NH * HD] */
    float                    *o_buf;      /* [max_pf, H] */
    float                    *gu_buf;     /* [max_pf, 2 * FF] */
    float                    *gate_buf;   /* [max_pf, FF] */
    float                    *up_buf;     /* [max_pf, FF] */
    float                    *h_last_buf; /* [H] */
    TriPiV4ActBuf            *abuf;
    TriPiV4FlashDecodeScratch fd;
    TriPiV4LoraRuntime        lora;
};

static inline int v4_mul_overflow_sz(size_t a, size_t b, size_t *out) {
    if (a != 0u && b > SIZE_MAX / a) return 1;
    *out = a * b;
    return 0;
}

static void v4_dense_free_inner(TriPiV4Dense *d) {
    if (!d) return;
    if (d->k_cache || d->v_cache) {
        for (int l = 0; l < d->spec.nl; l++) {
            if (d->k_cache) tripi_anon_kv_free(d->k_cache[l], d->kv_map_bytes);
            if (d->v_cache) tripi_anon_kv_free(d->v_cache[l], d->kv_map_bytes);
        }
    }
    free(d->k_cache);
    free(d->v_cache);
    free(d->rope_cos);
    free(d->rope_sin);
    free(d->x_buf);
    free(d->h_buf);
    free(d->q_buf);
    free(d->k_buf);
    free(d->v_buf);
    free(d->qkv_buf);
    free(d->attn_buf);
    free(d->o_buf);
    free(d->gu_buf);
    free(d->gate_buf);
    free(d->up_buf);
    free(d->h_last_buf);
    free(d->abuf);
    tripi_v4_fd_scratch_free(&d->fd);
    v4_lora_rt_free(&d->lora);
    free(d->layers);
    free(d);
}

int tripi_v4_dense_create(TriPiRuntime *rt, const TriPiV4DenseSpec *spec, TriPiV4Dense **out) {
    if (out) *out = NULL;
    if (!rt || !spec || !out || !spec->layers || !spec->out_norm || !spec->output_w) {
        return -1;
    }
    if (spec->nl <= 0 || spec->H <= 0 || spec->H > TRIPI_V4_MAX_K || (spec->H & 3) != 0) return -1;
    if (spec->NH <= 0 || spec->NKV <= 0 || (spec->NH % spec->NKV) != 0) return -1;
    if (spec->HD <= 0 || (spec->HD & 7) != 0 || spec->NH > TRIPI_V4_MAX_K / spec->HD) return -1;
    if (spec->FF <= 0 || spec->FF > TRIPI_V4_MAX_K || spec->tmax <= 0 || spec->vocab <= 0) return -1;
    if (spec->rope_type != 0 && spec->rope_type != 1) return -1;
    if (spec->tok_embd && !tripi_ggml_row_type_supported(spec->tok_embd_type, spec->H)) return -1;

    TriPiV4Dense *d = (TriPiV4Dense *)calloc(1u, sizeof(TriPiV4Dense));
    if (!d) return -2;

    d->rt = rt;
    d->spec = *spec;
    d->max_pf = 512;
    {
        const char *e = getenv("TRIPI_DENSE_M1_NATIVE");
        d->m1_native = (e && atoi(e) != 0) ? 1 : 0;
    }

    d->layers = (TriPiV4DenseLayer *)malloc((size_t)spec->nl * sizeof(TriPiV4DenseLayer));
    if (!d->layers) goto oom;
    memcpy(d->layers, spec->layers, (size_t)spec->nl * sizeof(TriPiV4DenseLayer));
    d->spec.layers = d->layers;

    const int nl = spec->nl, H = spec->H, NH = spec->NH, NKV = spec->NKV;
    const int HD = spec->HD, FF = spec->FF, tmax = spec->tmax;

    size_t kv_row_elems = 0, kv_elems = 0, kv_bytes = 0;
    if (v4_mul_overflow_sz((size_t)NKV, (size_t)HD, &kv_row_elems) ||
        v4_mul_overflow_sz((size_t)tmax, kv_row_elems, &kv_elems) ||
        v4_mul_overflow_sz(kv_elems, sizeof(uint16_t), &kv_bytes)) {
        goto oom;
    }

    d->k_cache = (uint16_t **)calloc((size_t)nl, sizeof(uint16_t *));
    d->v_cache = (uint16_t **)calloc((size_t)nl, sizeof(uint16_t *));
    if (!d->k_cache || !d->v_cache) goto oom;
    for (int l = 0; l < nl; l++) {
        size_t mb_k = 0u, mb_v = 0u;
        d->k_cache[l] = (uint16_t *)tripi_anon_kv_alloc(kv_bytes, &mb_k);
        d->v_cache[l] = (uint16_t *)tripi_anon_kv_alloc(kv_bytes, &mb_v);
        size_t mb = mb_k ? mb_k : mb_v;
        if (mb > 0u) d->kv_map_bytes = mb;
        if (!d->k_cache[l] || !d->v_cache[l]) goto oom;
    }

    size_t rope_bytes = 0;
    if (v4_mul_overflow_sz((size_t)tmax, (size_t)(HD / 2) * sizeof(float), &rope_bytes)) goto oom;
    d->rope_cos = (float *)v4_aligned_alloc(rope_bytes);
    d->rope_sin = (float *)v4_aligned_alloc(rope_bytes);
    if (!d->rope_cos || !d->rope_sin) goto oom;
    v4_build_rope_table(tmax, HD, spec->rope_theta, d->rope_cos, d->rope_sin);

    const size_t q_dim = (size_t)NH * (size_t)HD;
    const size_t kv_dim = (size_t)NKV * (size_t)HD;
    const size_t qkv_dim = q_dim + 2u * kv_dim;
    d->x_buf      = (float *)v4_aligned_alloc((size_t)d->max_pf * (size_t)H * sizeof(float));
    d->h_buf      = (float *)v4_aligned_alloc((size_t)d->max_pf * (size_t)H * sizeof(float));
    d->q_buf      = (float *)v4_aligned_alloc((size_t)d->max_pf * q_dim * sizeof(float));
    d->k_buf      = (float *)v4_aligned_alloc((size_t)d->max_pf * kv_dim * sizeof(float));
    d->v_buf      = (float *)v4_aligned_alloc((size_t)d->max_pf * kv_dim * sizeof(float));
    d->qkv_buf    = (float *)v4_aligned_alloc((size_t)d->max_pf * qkv_dim * sizeof(float));
    d->attn_buf   = (float *)v4_aligned_alloc((size_t)d->max_pf * q_dim * sizeof(float));
    d->o_buf      = (float *)v4_aligned_alloc((size_t)d->max_pf * (size_t)H * sizeof(float));
    d->gu_buf     = (float *)v4_aligned_alloc((size_t)d->max_pf * 2u * (size_t)FF * sizeof(float));
    d->gate_buf   = (float *)v4_aligned_alloc((size_t)d->max_pf * (size_t)FF * sizeof(float));
    d->up_buf     = (float *)v4_aligned_alloc((size_t)d->max_pf * (size_t)FF * sizeof(float));
    d->h_last_buf = (float *)v4_aligned_alloc((size_t)H * sizeof(float));
    d->abuf       = (TriPiV4ActBuf *)v4_aligned_calloc(sizeof(TriPiV4ActBuf));
    if (!d->x_buf || !d->h_buf || !d->q_buf || !d->k_buf || !d->v_buf || !d->qkv_buf ||
        !d->attn_buf || !d->o_buf || !d->gu_buf || !d->gate_buf || !d->up_buf ||
        !d->h_last_buf || !d->abuf) {
        goto oom;
    }

    *out = d;
    return 0;

oom:
    v4_dense_free_inner(d);
    return -2;
}

void tripi_v4_dense_destroy(TriPiV4Dense *d) {
    v4_dense_free_inner(d);
}

int tripi_v4_dense_set_lora(TriPiV4Dense *d, const TriPiLoraSpec *spec) {
    if (!d) return -1;
    if (!spec || spec->nl <= 0 || !spec->layers) {
        v4_lora_rt_free(&d->lora);
        return 0;
    }
    if (spec->nl > d->spec.nl) return -1;
    const TriPiV4DenseSpec *ds = &d->spec;
    const int q_dim = ds->NH * ds->HD;
    const int kv_dim = ds->NKV * ds->HD;
    const int qkv_dim = q_dim + 2 * kv_dim;
    for (int l = 0; l < spec->nl; l++) {
        for (int s = 0; s < TRIPI_LORA_SLOT_COUNT; s++) {
            const TriPiLoraMatrix *lm = &spec->layers[l].slot[s];
            if (lm->rank <= 0) continue;
            int exp_in = 0, exp_out = 0;
            switch (s) {
                case TRIPI_LORA_Q:           exp_in = ds->H;  exp_out = q_dim;      break;
                case TRIPI_LORA_K:           exp_in = ds->H;  exp_out = kv_dim;     break;
                case TRIPI_LORA_V:           exp_in = ds->H;  exp_out = kv_dim;     break;
                case TRIPI_LORA_QKV:         exp_in = ds->H;  exp_out = qkv_dim;    break;
                case TRIPI_LORA_O:           exp_in = q_dim;  exp_out = ds->H;      break;
                case TRIPI_LORA_FFN_GATE:    exp_in = ds->H;  exp_out = ds->FF;     break;
                case TRIPI_LORA_FFN_UP:      exp_in = ds->H;  exp_out = ds->FF;     break;
                case TRIPI_LORA_FFN_GATE_UP: exp_in = ds->H;  exp_out = 2 * ds->FF; break;
                case TRIPI_LORA_FFN_DOWN:    exp_in = ds->FF; exp_out = ds->H;      break;
                default: return -1;
            }
            if (lm->in_dim != exp_in || lm->out_dim != exp_out) return -1;
        }
    }
    return v4_lora_rt_init(&d->lora, spec, d->spec.nl);
}

int tripi_v4_dense_set_lora_scale(TriPiV4Dense *d, float scale_mult) {
    if (!d) return -1;
    return v4_lora_rt_set_scale(&d->lora, scale_mult);
}

void tripi_v4_dense_reset_kv(TriPiV4Dense *d) {
    if (!d) return;
    for (int l = 0; l < d->spec.nl; l++) {
        if (d->k_cache && d->k_cache[l]) tripi_anon_kv_dontneed(d->k_cache[l], d->kv_map_bytes);
        if (d->v_cache && d->v_cache[l]) tripi_anon_kv_dontneed(d->v_cache[l], d->kv_map_bytes);
    }
}

typedef struct {
    TriPiV4Dense            *d;
    const TriPiV4DenseLayer *L;
    int                      l, n, pos0, q_dim, kv_dim, qkv_dim, fused_qkv;
} TriPiV4DensePrepCtx;

static void v4_dense_qkv_prep_task(int tid, int nt, void *p) {
    TriPiV4DensePrepCtx *c = (TriPiV4DensePrepCtx *)p;
    TriPiV4Dense *d = c->d;
    const TriPiV4DenseSpec *s = &d->spec;
    const TriPiV4DenseLayer *L = c->L;
    const int NH = s->NH, NKV = s->NKV, HD = s->HD;
    for (int t = tid; t < c->n; t += nt) {
        float *qt, *kt, *vt;
        if (c->fused_qkv) {
            float *base = d->qkv_buf + (size_t)t * (size_t)c->qkv_dim;
            qt = base;
            kt = base + c->q_dim;
            vt = base + c->q_dim + c->kv_dim;
        } else {
            qt = d->q_buf + (size_t)t * (size_t)c->q_dim;
            kt = d->k_buf + (size_t)t * (size_t)c->kv_dim;
            vt = d->v_buf + (size_t)t * (size_t)c->kv_dim;
        }
        if (L->q_norm) {
            for (int h = 0; h < NH; h++) {
                v4_rmsnorm(qt + (size_t)h * (size_t)HD, L->q_norm, HD, s->eps, qt + (size_t)h * (size_t)HD);
            }
        }
        if (L->k_norm) {
            for (int h = 0; h < NKV; h++) {
                v4_rmsnorm(kt + (size_t)h * (size_t)HD, L->k_norm, HD, s->eps, kt + (size_t)h * (size_t)HD);
            }
        }
        v4_rope_apply(qt, NH,  HD, c->pos0 + t, s->rope_type, d->rope_cos, d->rope_sin);
        v4_rope_apply(kt, NKV, HD, c->pos0 + t, s->rope_type, d->rope_cos, d->rope_sin);
        v4_f32_to_f16_vec(kt, d->k_cache[c->l] + (size_t)(c->pos0 + t) * (size_t)c->kv_dim, c->kv_dim);
        v4_f32_to_f16_vec(vt, d->v_cache[c->l] + (size_t)(c->pos0 + t) * (size_t)c->kv_dim, c->kv_dim);
    }
}

typedef struct {
    const float *x;
    const float *w;
    float       *out;
    int          n, H;
    float        eps;
} TriPiV4DenseNormCtx;

static void v4_dense_rmsnorm_task(int tid, int nt, void *p) {
    TriPiV4DenseNormCtx *c = (TriPiV4DenseNormCtx *)p;
    for (int t = tid; t < c->n; t += nt) {
        v4_rmsnorm(c->x + (size_t)t * (size_t)c->H, c->w, c->H, c->eps, c->out + (size_t)t * (size_t)c->H);
    }
}

static inline void v4_dense_add_residual(float * restrict x, const float * restrict o, int n_elems) {
    int i = 0;
#if defined(__aarch64__)
    for (; i + 4 <= n_elems; i += 4) {
        vst1q_f32(x + i, vaddq_f32(vld1q_f32(x + i), vld1q_f32(o + i)));
    }
#endif
    for (; i < n_elems; i++) x[i] += o[i];
}

static void v4_dense_forward_chunk_ex(
    TriPiV4Dense *d, const int32_t *ids, const float *embeds_opt, int n, int pos0
) {
    const TriPiV4DenseSpec *s = &d->spec;
    TriPiRuntime *rt = d->rt;
    TriPiV4ActBuf *abuf = d->abuf;
    const int H = s->H, NH = s->NH, NKV = s->NKV, HD = s->HD, FF = s->FF;
    const int q_dim = NH * HD, kv_dim = NKV * HD, qkv_dim = q_dim + 2 * kv_dim;
    const int allow_pf = (n > 1 || !d->m1_native);

    if (embeds_opt) {
        memcpy(d->x_buf, embeds_opt, (size_t)n * (size_t)H * sizeof(float));
    } else {
        if (!s->tok_embd || !ids) return;
        const size_t emb_rb = tripi_ggml_row_bytes(s->tok_embd_type, H);
        for (int t = 0; t < n; t++) {
            int32_t tok = ids[t];
            if (tok < 0 || tok >= s->vocab) tok = 0;
            tripi_dequant_row(s->tok_embd + (size_t)tok * emb_rb, s->tok_embd_type, H,
                              d->x_buf + (size_t)t * (size_t)H);
        }
    }

    for (int l = 0; l < s->nl; l++) {
        const TriPiV4DenseLayer *L = &d->layers[l];
        if (n >= 32) {
            TriPiV4DenseNormCtx nc = { d->x_buf, L->attn_norm, d->h_buf, n, H, s->eps };
            tripi_v4_parallel(rt, v4_dense_rmsnorm_task, &nc);
        } else {
            for (int t = 0; t < n; t++) {
                v4_rmsnorm(d->x_buf + (size_t)t * (size_t)H, L->attn_norm, H, s->eps,
                           d->h_buf + (size_t)t * (size_t)H);
            }
        }

        const int use_fused_qkv = (L->wqkv_pf != NULL && allow_pf);
        if (use_fused_qkv) {
            v4_linear_batch(rt, abuf, L->wqkv_pf, L->tqkv_pf, qkv_dim, H, n, d->h_buf, d->qkv_buf, qkv_dim);
            v4_lora_rt_apply_off(rt, abuf, &d->lora, l, TRIPI_LORA_QKV, d->h_buf, H, n, d->qkv_buf, qkv_dim, 0);
            v4_lora_rt_apply_off(rt, abuf, &d->lora, l, TRIPI_LORA_Q,   d->h_buf, H, n, d->qkv_buf, qkv_dim, 0);
            v4_lora_rt_apply_off(rt, abuf, &d->lora, l, TRIPI_LORA_K,   d->h_buf, H, n, d->qkv_buf, qkv_dim, q_dim);
            v4_lora_rt_apply_off(rt, abuf, &d->lora, l, TRIPI_LORA_V,   d->h_buf, H, n, d->qkv_buf, qkv_dim, q_dim + kv_dim);
        } else {
            v4_linear_batch(rt, abuf, L->wq, L->tq, q_dim,  H, n, d->h_buf, d->q_buf, q_dim);
            v4_linear_batch(rt, abuf, L->wk, L->tk, kv_dim, H, n, d->h_buf, d->k_buf, kv_dim);
            v4_linear_batch(rt, abuf, L->wv, L->tv, kv_dim, H, n, d->h_buf, d->v_buf, kv_dim);
            v4_lora_rt_apply(rt, abuf, &d->lora, l, TRIPI_LORA_Q, d->h_buf, H, n, d->q_buf, q_dim);
            v4_lora_rt_apply(rt, abuf, &d->lora, l, TRIPI_LORA_K, d->h_buf, H, n, d->k_buf, kv_dim);
            v4_lora_rt_apply(rt, abuf, &d->lora, l, TRIPI_LORA_V, d->h_buf, H, n, d->v_buf, kv_dim);
            v4_lora_rt_apply_split3(rt, abuf, &d->lora, l, TRIPI_LORA_QKV, d->h_buf, H, n,
                                    d->q_buf, q_dim, q_dim,
                                    d->k_buf, kv_dim, kv_dim,
                                    d->v_buf, kv_dim, kv_dim);
        }

        TriPiV4DensePrepCtx pc = { d, L, l, n, pos0, q_dim, kv_dim, qkv_dim, use_fused_qkv };
        if (n >= 32) tripi_v4_parallel(rt, v4_dense_qkv_prep_task, &pc);
        else         v4_dense_qkv_prep_task(0, 1, &pc);

        TriPiV4AttnParams ap;
        memset(&ap, 0, sizeof(ap));
        ap.q_all     = use_fused_qkv ? d->qkv_buf : d->q_buf;
        ap.k_cache   = d->k_cache[l];
        ap.v_cache   = d->v_cache[l];
        ap.out_all   = d->attn_buf;
        ap.NH        = NH;
        ap.NKV       = NKV;
        ap.HD        = HD;
        ap.M         = n;
        ap.pos0      = pos0;
        ap.scale     = 1.0f / sqrtf((float)HD);
        ap.q_stride  = use_fused_qkv ? qkv_dim : 0;
        ap.kv_type   = TRIPI_KV_F16;
        ap.v_kv_type = -1;
        tripi_v4_attn_exec(rt, &d->fd, &ap);

        if (L->wo_pf && allow_pf) v4_linear_batch(rt, abuf, L->wo_pf, L->to_pf, H, q_dim, n, d->attn_buf, d->o_buf, H);
        else                      v4_linear_batch(rt, abuf, L->wo,    L->to,    H, q_dim, n, d->attn_buf, d->o_buf, H);
        v4_lora_rt_apply(rt, abuf, &d->lora, l, TRIPI_LORA_O, d->attn_buf, q_dim, n, d->o_buf, H);
        v4_dense_add_residual(d->x_buf, d->o_buf, n * H);

        if (n >= 32) {
            TriPiV4DenseNormCtx nc = { d->x_buf, L->ffn_norm, d->h_buf, n, H, s->eps };
            tripi_v4_parallel(rt, v4_dense_rmsnorm_task, &nc);
        } else {
            for (int t = 0; t < n; t++) {
                v4_rmsnorm(d->x_buf + (size_t)t * (size_t)H, L->ffn_norm, H, s->eps,
                           d->h_buf + (size_t)t * (size_t)H);
            }
        }

        if (L->wgu_pf && allow_pf) {
            v4_linear_batch(rt, abuf, L->wgu_pf, L->tgu_pf, 2 * FF, H, n, d->h_buf, d->gu_buf, 2 * FF);
            v4_lora_rt_apply_off(rt, abuf, &d->lora, l, TRIPI_LORA_FFN_GATE_UP, d->h_buf, H, n, d->gu_buf, 2 * FF, 0);
            v4_lora_rt_apply_off(rt, abuf, &d->lora, l, TRIPI_LORA_FFN_GATE,    d->h_buf, H, n, d->gu_buf, 2 * FF, 0);
            v4_lora_rt_apply_off(rt, abuf, &d->lora, l, TRIPI_LORA_FFN_UP,      d->h_buf, H, n, d->gu_buf, 2 * FF, FF);
            v4_swiglu_batch(rt, d->gu_buf, NULL, NULL, d->gate_buf, n, FF, 1);
        } else {
            v4_linear_batch(rt, abuf, L->wgate, L->tgate, FF, H, n, d->h_buf, d->gate_buf, FF);
            v4_linear_batch(rt, abuf, L->wup,   L->tup,   FF, H, n, d->h_buf, d->up_buf,   FF);
            v4_lora_rt_apply(rt, abuf, &d->lora, l, TRIPI_LORA_FFN_GATE, d->h_buf, H, n, d->gate_buf, FF);
            v4_lora_rt_apply(rt, abuf, &d->lora, l, TRIPI_LORA_FFN_UP,   d->h_buf, H, n, d->up_buf,   FF);
            v4_lora_rt_apply_split2(rt, abuf, &d->lora, l, TRIPI_LORA_FFN_GATE_UP, d->h_buf, H, n,
                                    d->gate_buf, FF, FF, d->up_buf, FF, FF);
            v4_swiglu_batch(rt, NULL, d->gate_buf, d->up_buf, d->gate_buf, n, FF, 0);
        }

        if (L->wdown_pf && n > 1) v4_linear_batch(rt, abuf, L->wdown_pf, L->tdown_pf, H, FF, n, d->gate_buf, d->o_buf, H);
        else                      v4_linear_batch(rt, abuf, L->wdown,    L->tdown,    H, FF, n, d->gate_buf, d->o_buf, H);
        v4_lora_rt_apply(rt, abuf, &d->lora, l, TRIPI_LORA_FFN_DOWN, d->gate_buf, FF, n, d->o_buf, H);
        v4_dense_add_residual(d->x_buf, d->o_buf, n * H);
    }
}

int32_t tripi_v4_dense_prefill_embeds(
    TriPiV4Dense *d, const int32_t *ids, const float *embeds,
    int n, int pos0, float *out_h_opt, int do_head
) {
    if (!d || (!ids && !embeds) || n <= 0 || pos0 < 0 || pos0 > d->spec.tmax - n) return -1;
    if (!embeds && !d->spec.tok_embd) return -1;
    const TriPiV4DenseSpec *s = &d->spec;
    int done = 0;
    int last_n = 0;
    while (done < n) {
        int cur = (n - done < d->max_pf) ? (n - done) : d->max_pf;
        v4_dense_forward_chunk_ex(
            d,
            ids ? (ids + done) : NULL,
            embeds ? (embeds + (size_t)done * (size_t)s->H) : NULL,
            cur,
            pos0 + done
        );
        done += cur;
        last_n = cur;
    }
    float *h_last = d->h_last_buf;
    v4_rmsnorm(d->x_buf + (size_t)(last_n - 1) * (size_t)s->H, s->out_norm, s->H, s->eps, h_last);
    if (out_h_opt) memcpy(out_h_opt, h_last, (size_t)s->H * sizeof(float));
    if (!do_head) return -1;
    return v4_run_head_slice(d->rt, d->abuf, s->output_w, s->output_type, s->vocab, s->H, h_last, 0, s->vocab, NULL, NULL);
}

int32_t tripi_v4_dense_prefill(
    TriPiV4Dense *d, const int32_t *ids, int n, int pos0, float *out_h_opt, int do_head
) {
    return tripi_v4_dense_prefill_embeds(d, ids, NULL, n, pos0, out_h_opt, do_head);
}

int32_t tripi_v4_dense_step(
    TriPiV4Dense *d, int32_t tok, int pos, float *out_h_opt,
    int head_r0, int head_r1, float *out_best_val
) {
    if (!d || !d->spec.tok_embd || tok < 0 || tok >= d->spec.vocab || pos < 0 || pos >= d->spec.tmax) return -1;
    const TriPiV4DenseSpec *s = &d->spec;
    v4_dense_forward_chunk_ex(d, &tok, NULL, 1, pos);
    float *h_last = d->h_last_buf;
    v4_rmsnorm(d->x_buf, s->out_norm, s->H, s->eps, h_last);
    if (out_h_opt) memcpy(out_h_opt, h_last, (size_t)s->H * sizeof(float));
    if (head_r1 < 0) return -1;
    return v4_run_head_slice(d->rt, d->abuf, s->output_w, s->output_type, s->vocab, s->H, h_last,
                             head_r0, head_r1, out_best_val, NULL);
}

void tripi_v4_dense_body_step(
    TriPiV4Dense *d, int32_t tok, int pos, float *out_x_raw, float *out_h_norm
) {
    if (!d || !d->spec.tok_embd || tok < 0 || tok >= d->spec.vocab || pos < 0 || pos >= d->spec.tmax) return;
    const TriPiV4DenseSpec *s = &d->spec;
    v4_dense_forward_chunk_ex(d, &tok, NULL, 1, pos);
    if (out_x_raw) memcpy(out_x_raw, d->x_buf, (size_t)s->H * sizeof(float));
    if (out_h_norm) v4_rmsnorm(d->x_buf, s->out_norm, s->H, s->eps, out_h_norm);
}

void tripi_v4_dense_head_slice(
    TriPiV4Dense *d, const float *h_normed, int r0, int r1, float *out_val, int32_t *out_id
) {
    if (!d || !h_normed) {
        if (out_val) *out_val = -1e30f;
        if (out_id) *out_id = -1;
        return;
    }
    const TriPiV4DenseSpec *s = &d->spec;
    int32_t bi = v4_run_head_slice(d->rt, d->abuf, s->output_w, s->output_type, s->vocab, s->H, h_normed,
                                   r0, r1, out_val, NULL);
    if (out_id) *out_id = bi;
}

void tripi_v4_dense_logits(TriPiV4Dense *d, const float *h_normed, float *out_logits) {
    if (!d || !h_normed || !out_logits) return;
    const TriPiV4DenseSpec *s = &d->spec;
    v4_run_head_slice(d->rt, d->abuf, s->output_w, s->output_type, s->vocab, s->H, h_normed,
                      0, s->vocab, NULL, out_logits);
}
