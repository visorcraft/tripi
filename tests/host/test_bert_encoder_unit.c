/*
 * Host-native ASan+UBSan+LSan + TSan unit tests for V7 (csrc/tripi_bert_enc.{h,c}):
 *   - Full real synthetic multi-layer BERT (WordPiece, exact GELU, segment embeddings)
 *     and XLM-R (Unigram Viterbi, tanh GELU, RoBERTa/XLM-R pad_id+1 pos offset) forward
 *     passes comparing EVERY layer hidden state AND CLS/MEAN/MAX pooled L2-normalized
 *     outputs to an independent naive float64 reference (max_err < 1e-5, cosine > 0.999999)
 *   - Explicit bidirectionality proof: mutating the LAST token strictly changes token 0's
 *     hidden state (proving unmasked bidirectional attention, NOT a causal decoder!)
 *   - Padding-mask invariance proof: changing padded token IDs does NOT change non-pad
 *     hidden states (at any layer) or pooled embeddings, matching unpadded execution!
 *   - Demonstrated CPU weight modes: cpu_fp32, cpu_f16, and cpu_q8_0 parity
 *   - Real BERT GGUF v3 file loading via tripi_bert_enc_open_gguf()
 *   - Config validator rejections & capability metadata verification (NPU unverified/off,
 *     historical ~667 tok/s SKY1_ACPI_TEST_REPORT.md note)
 *   - Multi-threaded concurrent read-only forward execution (TSan) & V2 sentinel bridge.
 */
#define _GNU_SOURCE

#include "tripi_bert_enc.h"
#include "tripi_embed.h"
#include "tripi_gguf.h"

#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#ifndef M_SQRT1_2
#define M_SQRT1_2 0.70710678118654752440
#endif

static atomic_int g_pass = 0;
static atomic_int g_fail = 0;

#define CHECK(cond, fmt, ...) do { \
    if (cond) { atomic_fetch_add(&g_pass, 1); } \
    else { \
        fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
        atomic_fetch_add(&g_fail, 1); \
    } \
} while (0)

/* ============================================================================
 * Deterministic Synthetic Multi-Layer BERT / XLM-R Weight Builder
 * ============================================================================ */
typedef struct {
    float *wq, *bq, *wk, *bk, *wv, *bv, *wo, *bo;
    float *attn_nw, *attn_nb;
    float *w_up, *b_up, *w_down, *b_down;
    float *ffn_nw, *ffn_nb;
} SynthLayerBuf;

typedef struct {
    TriPiBertConfig        cfg;
    float                 *tok_embd;
    float                 *pos_embd;
    float                 *typ_embd;
    float                 *embd_nw;
    float                 *embd_nb;
    SynthLayerBuf         *lbufs;
    TriPiBertLayerWeights *layers;
    TriPiBertWeights       w;
} SynthBertModel;

static float det_val(uint32_t seed, size_t idx, float scale) {
    uint64_t x = ((uint64_t)seed * 6364136223846793005ULL) ^ ((uint64_t)(idx + 1u) * 1442695040888963407ULL);
    x ^= x >> 33; x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33;
    double u = ((double)(x & 0xFFFFFFu) / (double)0x1000000u) * 2.0 - 1.0;
    return (float)(u * (double)scale);
}

static float *alloc_det_f32(size_t n, uint32_t seed, float scale, float offset) {
    float *p = (float *)malloc(n * sizeof(float));
    if (!p) return NULL;
    for (size_t i = 0; i < n; i++) p[i] = det_val(seed, i, scale) + offset;
    return p;
}

static TriPiBertMatrix make_f32_mat(const float *p, int32_t r, int32_t c) {
    TriPiBertMatrix m = { p, (size_t)r * (size_t)c * sizeof(float), r, c, TRIPI_BERT_DTYPE_F32 };
    return m;
}

static void synth_model_init(SynthBertModel *m, const TriPiBertConfig *cfg, uint32_t seed_base) {
    memset(m, 0, sizeof(*m));
    m->cfg = *cfg;
    const int32_t H = cfg->hidden_dim, FF = cfg->ffn_dim;
    const int32_t V = cfg->vocab_size, P = cfg->max_position_embeddings, TV = cfg->type_vocab_size;

    m->tok_embd = alloc_det_f32((size_t)V * (size_t)H,  seed_base + 1u, 0.35f, 0.0f);
    m->pos_embd = alloc_det_f32((size_t)P * (size_t)H,  seed_base + 2u, 0.20f, 0.0f);
    m->typ_embd = alloc_det_f32((size_t)TV * (size_t)H, seed_base + 3u, 0.15f, 0.0f);
    m->embd_nw  = alloc_det_f32((size_t)H,              seed_base + 4u, 0.10f, 1.0f);
    m->embd_nb  = alloc_det_f32((size_t)H,              seed_base + 5u, 0.05f, 0.0f);

    m->lbufs  = (SynthLayerBuf *)calloc((size_t)cfg->n_layers, sizeof(SynthLayerBuf));
    m->layers = (TriPiBertLayerWeights *)calloc((size_t)cfg->n_layers, sizeof(TriPiBertLayerWeights));

    for (int32_t l = 0; l < cfg->n_layers; l++) {
        uint32_t s = seed_base + 100u * (uint32_t)(l + 1);
        SynthLayerBuf *b = &m->lbufs[l];
        b->wq      = alloc_det_f32((size_t)H * (size_t)H,  s + 1u,  0.22f, 0.0f);
        b->bq      = alloc_det_f32((size_t)H,              s + 2u,  0.04f, 0.0f);
        b->wk      = alloc_det_f32((size_t)H * (size_t)H,  s + 3u,  0.22f, 0.0f);
        b->bk      = alloc_det_f32((size_t)H,              s + 4u,  0.04f, 0.0f);
        b->wv      = alloc_det_f32((size_t)H * (size_t)H,  s + 5u,  0.22f, 0.0f);
        b->bv      = alloc_det_f32((size_t)H,              s + 6u,  0.04f, 0.0f);
        b->wo      = alloc_det_f32((size_t)H * (size_t)H,  s + 7u,  0.22f, 0.0f);
        b->bo      = alloc_det_f32((size_t)H,              s + 8u,  0.04f, 0.0f);
        b->attn_nw = alloc_det_f32((size_t)H,              s + 9u,  0.10f, 1.0f);
        b->attn_nb = alloc_det_f32((size_t)H,              s + 10u, 0.05f, 0.0f);
        b->w_up    = alloc_det_f32((size_t)FF * (size_t)H, s + 11u, 0.20f, 0.0f);
        b->b_up    = alloc_det_f32((size_t)FF,             s + 12u, 0.04f, 0.0f);
        b->w_down  = alloc_det_f32((size_t)H * (size_t)FF, s + 13u, 0.20f, 0.0f);
        b->b_down  = alloc_det_f32((size_t)H,              s + 14u, 0.04f, 0.0f);
        b->ffn_nw  = alloc_det_f32((size_t)H,              s + 15u, 0.10f, 1.0f);
        b->ffn_nb  = alloc_det_f32((size_t)H,              s + 16u, 0.05f, 0.0f);

        TriPiBertLayerWeights *L = &m->layers[l];
        L->wq = make_f32_mat(b->wq, H, H);       L->bq = b->bq;
        L->wk = make_f32_mat(b->wk, H, H);       L->bk = b->bk;
        L->wv = make_f32_mat(b->wv, H, H);       L->bv = b->bv;
        L->wo = make_f32_mat(b->wo, H, H);       L->bo = b->bo;
        L->attn_norm_w = b->attn_nw;             L->attn_norm_b = b->attn_nb;
        L->w_up = make_f32_mat(b->w_up, FF, H);  L->b_up = b->b_up;
        L->w_down = make_f32_mat(b->w_down, H, FF); L->b_down = b->b_down;
        L->ffn_norm_w = b->ffn_nw;               L->ffn_norm_b = b->ffn_nb;
    }

    m->w.token_embd  = make_f32_mat(m->tok_embd, V, H);
    m->w.pos_embd    = make_f32_mat(m->pos_embd, P, H);
    m->w.type_embd   = make_f32_mat(m->typ_embd, TV, H);
    m->w.embd_norm_w = m->embd_nw;
    m->w.embd_norm_b = m->embd_nb;
    m->w.layers      = m->layers;
}

static void synth_model_free(SynthBertModel *m) {
    if (!m) return;
    free(m->tok_embd); free(m->pos_embd); free(m->typ_embd);
    free(m->embd_nw);  free(m->embd_nb);
    if (m->lbufs) {
        for (int32_t l = 0; l < m->cfg.n_layers; l++) {
            SynthLayerBuf *b = &m->lbufs[l];
            free(b->wq); free(b->bq); free(b->wk); free(b->bk);
            free(b->wv); free(b->bv); free(b->wo); free(b->bo);
            free(b->attn_nw); free(b->attn_nb);
            free(b->w_up); free(b->b_up); free(b->w_down); free(b->b_down);
            free(b->ffn_nw); free(b->ffn_nb);
        }
        free(m->lbufs);
    }
    free(m->layers);
    memset(m, 0, sizeof(*m));
}

/* ============================================================================
 * Independent Naive Float64 Reference Forward Pass
 * ============================================================================ */
static void ref_ln_f64(const double *x, const float *w, const float *b, int32_t H, double eps, double *y) {
    double mean = 0.0;
    for (int32_t d = 0; d < H; d++) mean += x[d];
    mean /= (double)H;
    double var = 0.0;
    for (int32_t d = 0; d < H; d++) { double df = x[d] - mean; var += df * df; }
    var /= (double)H;
    double inv = 1.0 / sqrt(var + eps);
    for (int32_t d = 0; d < H; d++) {
        double v = (x[d] - mean) * inv;
        if (w) v *= (double)w[d];
        if (b) v += (double)b[d];
        y[d] = v;
    }
}

static void ref_matvec_f64(const float *W, const float *b, int32_t R, int32_t C, const double *x, double *y) {
    for (int32_t r = 0; r < R; r++) {
        double acc = b ? (double)b[r] : 0.0;
        const float *wr = W + (size_t)r * (size_t)C;
        for (int32_t c = 0; c < C; c++) acc += (double)wr[c] * x[c];
        y[r] = acc;
    }
}

static double ref_gelu_f64(double x, TriPiBertGeluMode mode) {
    if (mode == TRIPI_BERT_GELU_TANH) {
        return 0.5 * x * (1.0 + tanh(0.79788456080286535588 * (x + 0.044715 * x * x * x)));
    }
    return 0.5 * x * (1.0 + erf(x * M_SQRT1_2));
}

static void ref_bert_forward_f64(
    const SynthBertModel *m,
    const TriPiBertPreparedSeq *seq,
    TriPiBertPooling pooling,
    bool l2_norm,
    double *out_layers,
    double *out_pooled
) {
    const int32_t S = seq->seq_len, H = m->cfg.hidden_dim, NH = m->cfg.n_heads;
    const int32_t HD = H / NH, FF = m->cfg.ffn_dim;
    const double eps = (double)m->cfg.layer_norm_eps;
    const double scale = 1.0 / sqrt((double)HD);

    double *x   = (double *)calloc((size_t)S * (size_t)H, sizeof(double));
    double *Q   = (double *)calloc((size_t)S * (size_t)H, sizeof(double));
    double *K   = (double *)calloc((size_t)S * (size_t)H, sizeof(double));
    double *V   = (double *)calloc((size_t)S * (size_t)H, sizeof(double));
    double *ctx = (double *)calloc((size_t)S * (size_t)H, sizeof(double));
    double *h1  = (double *)calloc((size_t)S * (size_t)H, sizeof(double));
    double *tmp = (double *)calloc((size_t)H, sizeof(double));
    double *mid = (double *)calloc((size_t)FF, sizeof(double));
    double *sc  = (double *)calloc((size_t)S, sizeof(double));

    for (int32_t t = 0; t < S; t++) {
        int32_t tid = seq->token_ids[t];
        int32_t pid = seq->position_ids[t];
        int32_t sid = seq->token_type_ids[t];
        for (int32_t d = 0; d < H; d++) {
            tmp[d] = (double)m->tok_embd[(size_t)tid * (size_t)H + (size_t)d]
                   + (double)m->pos_embd[(size_t)pid * (size_t)H + (size_t)d]
                   + (double)m->typ_embd[(size_t)sid * (size_t)H + (size_t)d];
        }
        ref_ln_f64(tmp, m->embd_nw, m->embd_nb, H, eps, x + (size_t)t * (size_t)H);
    }

    for (int32_t l = 0; l < m->cfg.n_layers; l++) {
        const SynthLayerBuf *b = &m->lbufs[l];
        for (int32_t t = 0; t < S; t++) {
            ref_matvec_f64(b->wq, b->bq, H, H, x + (size_t)t * (size_t)H, Q + (size_t)t * (size_t)H);
            ref_matvec_f64(b->wk, b->bk, H, H, x + (size_t)t * (size_t)H, K + (size_t)t * (size_t)H);
            ref_matvec_f64(b->wv, b->bv, H, H, x + (size_t)t * (size_t)H, V + (size_t)t * (size_t)H);
        }
        memset(ctx, 0, (size_t)S * (size_t)H * sizeof(double));
        for (int32_t h = 0; h < NH; h++) {
            for (int32_t i = 0; i < S; i++) {
                double max_s = -INFINITY;
                for (int32_t j = 0; j < S; j++) {
                    if (seq->attention_mask[j] == 0u) { sc[j] = -INFINITY; continue; }
                    double dot = 0.0;
                    for (int32_t d = 0; d < HD; d++) {
                        dot += Q[(size_t)i * (size_t)H + (size_t)(h * HD + d)]
                             * K[(size_t)j * (size_t)H + (size_t)(h * HD + d)];
                    }
                    sc[j] = dot * scale;
                    if (sc[j] > max_s) max_s = sc[j];
                }
                double sum = 0.0;
                for (int32_t j = 0; j < S; j++) {
                    sc[j] = (seq->attention_mask[j] == 0u) ? 0.0 : exp(sc[j] - max_s);
                    sum += sc[j];
                }
                for (int32_t d = 0; d < HD; d++) {
                    double acc = 0.0;
                    for (int32_t j = 0; j < S; j++) {
                        acc += (sc[j] / sum) * V[(size_t)j * (size_t)H + (size_t)(h * HD + d)];
                    }
                    ctx[(size_t)i * (size_t)H + (size_t)(h * HD + d)] = acc;
                }
            }
        }
        for (int32_t t = 0; t < S; t++) {
            ref_matvec_f64(b->wo, b->bo, H, H, ctx + (size_t)t * (size_t)H, tmp);
            for (int32_t d = 0; d < H; d++) tmp[d] += x[(size_t)t * (size_t)H + (size_t)d];
            ref_ln_f64(tmp, b->attn_nw, b->attn_nb, H, eps, h1 + (size_t)t * (size_t)H);
        }
        for (int32_t t = 0; t < S; t++) {
            ref_matvec_f64(b->w_up, b->b_up, FF, H, h1 + (size_t)t * (size_t)H, mid);
            for (int32_t f = 0; f < FF; f++) mid[f] = ref_gelu_f64(mid[f], m->cfg.gelu_mode);
            ref_matvec_f64(b->w_down, b->b_down, H, FF, mid, tmp);
            for (int32_t d = 0; d < H; d++) tmp[d] += h1[(size_t)t * (size_t)H + (size_t)d];
            ref_ln_f64(tmp, b->ffn_nw, b->ffn_nb, H, eps, x + (size_t)t * (size_t)H);
        }
        if (out_layers) {
            memcpy(out_layers + (size_t)l * (size_t)S * (size_t)H, x, (size_t)S * (size_t)H * sizeof(double));
        }
    }

    if (out_pooled) {
        memset(out_pooled, 0, (size_t)H * sizeof(double));
        if (pooling == TRIPI_BERT_POOL_CLS) {
            for (int32_t d = 0; d < H; d++) out_pooled[d] = x[d];
        } else if (pooling == TRIPI_BERT_POOL_MEAN) {
            int32_t cnt = 0;
            for (int32_t t = 0; t < S; t++) {
                if (seq->attention_mask[t] == 0u) continue;
                for (int32_t d = 0; d < H; d++) out_pooled[d] += x[(size_t)t * (size_t)H + (size_t)d];
                cnt++;
            }
            for (int32_t d = 0; d < H; d++) out_pooled[d] /= (double)cnt;
        } else {
            bool any = false;
            for (int32_t t = 0; t < S; t++) {
                if (seq->attention_mask[t] == 0u) continue;
                for (int32_t d = 0; d < H; d++) {
                    double v = x[(size_t)t * (size_t)H + (size_t)d];
                    if (!any || v > out_pooled[d]) out_pooled[d] = v;
                }
                any = true;
            }
        }
        if (l2_norm) {
            double ss = 0.0;
            for (int32_t d = 0; d < H; d++) ss += out_pooled[d] * out_pooled[d];
            double inv = 1.0 / sqrt(ss);
            for (int32_t d = 0; d < H; d++) out_pooled[d] *= inv;
        }
    }

    free(x); free(Q); free(K); free(V); free(ctx); free(h1); free(tmp); free(mid); free(sc);
}

static double vec_cosine_f32_f64(const float *a, const double *b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; i++) {
        dot += (double)a[i] * b[i];
        na  += (double)a[i] * (double)a[i];
        nb  += b[i] * b[i];
    }
    return dot / (sqrt(na) * sqrt(nb));
}

static double vec_max_err_f32_f64(const float *a, const double *b, size_t n) {
    double mx = 0.0;
    for (size_t i = 0; i < n; i++) {
        double df = fabs((double)a[i] - b[i]);
        if (df > mx) mx = df;
    }
    return mx;
}

/* ============================================================================
 * 1. Multi-Layer BERT & XLM-R Forward Parity, Bidirectionality & Padding Invariance
 * ============================================================================ */
static void run_family_parity_suite(TriPiBertArch arch, TriPiBertGeluMode gelu, uint32_t seed) {
    TriPiBertConfig cfg;
    tripi_bert_config_init(&cfg, arch);
    cfg.n_layers                = 3;
    cfg.hidden_dim              = 32;
    cfg.n_heads                 = 4;
    cfg.ffn_dim                 = 64;
    cfg.vocab_size              = 128;
    cfg.max_position_embeddings = 32;
    cfg.gelu_mode               = gelu;
    if (arch == TRIPI_BERT_ARCH_BERT) {
        cfg.pad_id = 0; cfg.unk_id = 1; cfg.cls_id = 2; cfg.sep_id = 3; cfg.pos_offset = 0;
    } else {
        cfg.cls_id = 0; cfg.pad_id = 1; cfg.sep_id = 2; cfg.unk_id = 3; cfg.pos_offset = 2;
    }

    SynthBertModel sm;
    synth_model_init(&sm, &cfg, seed);

    char err[256] = {0};
    TriPiBertEncoder *enc = tripi_bert_enc_create(&cfg, &sm.w, err, sizeof(err));
    CHECK(enc != NULL, "create %s encoder failed: %s", tripi_bert_arch_name(arch), err);

    /* Prepare pair sequence padded to length 12 */
    const int32_t a_ids[3] = { 10, 21, 33 };
    const int32_t b_ids[2] = { 44, 55 };
    TriPiBertPreparedSeq seq;
    CHECK(tripi_bert_prepare_tokens(&cfg, a_ids, 3, b_ids, 2, 16, 12, &seq, err, sizeof(err)) == TRIPI_BERT_OK,
          "prepare pair tokens failed: %s", err);

    const int32_t S = seq.seq_len, H = cfg.hidden_dim, NL = cfg.n_layers;
    float  *got_layers = (float  *)calloc((size_t)NL * (size_t)S * (size_t)H, sizeof(float));
    float  *got_final  = (float  *)calloc((size_t)S * (size_t)H, sizeof(float));
    float  *got_pooled = (float  *)calloc((size_t)H, sizeof(float));
    double *ref_layers = (double *)calloc((size_t)NL * (size_t)S * (size_t)H, sizeof(double));
    double *ref_pooled = (double *)calloc((size_t)H, sizeof(double));

    /* Check EVERY pooling mode (CLS, MEAN, MAX) AND every layer hidden state against naive float64 */
    const TriPiBertPooling pools[3] = { TRIPI_BERT_POOL_CLS, TRIPI_BERT_POOL_MEAN, TRIPI_BERT_POOL_MAX };
    for (int pi = 0; pi < 3; pi++) {
        CHECK(tripi_bert_enc_forward(enc, &seq, pools[pi], true,
                                     got_layers, got_final, got_pooled, err, sizeof(err)) == TRIPI_BERT_OK,
              "forward %s pool=%s failed: %s", tripi_bert_arch_name(arch), tripi_bert_pooling_name(pools[pi]), err);
        ref_bert_forward_f64(&sm, &seq, pools[pi], true, ref_layers, ref_pooled);

        for (int32_t l = 0; l < NL; l++) {
            const float  *gl = got_layers + (size_t)l * (size_t)S * (size_t)H;
            const double *rl = ref_layers + (size_t)l * (size_t)S * (size_t)H;
            double merr = vec_max_err_f32_f64(gl, rl, (size_t)seq.active_len * (size_t)H);
            double cos  = vec_cosine_f32_f64(gl, rl, (size_t)seq.active_len * (size_t)H);
            CHECK(merr < 1e-5 && cos > 0.999999,
                  "%s layer %d parity failed (max_err=%.3e cos=%.9f)",
                  tripi_bert_arch_name(arch), l, merr, cos);
        }
        double pmerr = vec_max_err_f32_f64(got_pooled, ref_pooled, (size_t)H);
        double pcos  = vec_cosine_f32_f64(got_pooled, ref_pooled, (size_t)H);
        double pnorm = 0.0;
        for (int32_t d = 0; d < H; d++) pnorm += (double)got_pooled[d] * (double)got_pooled[d];
        CHECK(pmerr < 1e-5 && pcos > 0.999999 && fabs(pnorm - 1.0) < 1e-5,
              "%s pool=%s parity failed (max_err=%.3e cos=%.9f norm2=%.6f)",
              tripi_bert_arch_name(arch), tripi_bert_pooling_name(pools[pi]), pmerr, pcos, pnorm);
    }

    /* EXPLICIT BIDIRECTIONALITY PROOF:
     * Mutate ONLY the last content token (right before trailing [SEP]/</s>) and prove
     * token 0 ([CLS]/<s>) AND token 1 hidden states strictly CHANGE! */
    int32_t b_mut[2] = { 44, 99 }; /* 55 -> 99 at the end! */
    TriPiBertPreparedSeq seq_mut;
    CHECK(tripi_bert_prepare_tokens(&cfg, a_ids, 3, b_mut, 2, 16, 12, &seq_mut, err, sizeof(err)) == TRIPI_BERT_OK,
          "prepare mutated sequence");
    float *mut_final = (float *)calloc((size_t)S * (size_t)H, sizeof(float));
    CHECK(tripi_bert_enc_forward(enc, &seq_mut, TRIPI_BERT_POOL_CLS, true,
                                 NULL, mut_final, NULL, err, sizeof(err)) == TRIPI_BERT_OK,
          "forward mutated sequence");
    double diff_tok0 = 0.0, diff_tok1 = 0.0;
    for (int32_t d = 0; d < H; d++) {
        double d0 = (double)got_final[d] - (double)mut_final[d];
        double d1 = (double)got_final[H + d] - (double)mut_final[H + d];
        diff_tok0 += d0 * d0;
        diff_tok1 += d1 * d1;
    }
    diff_tok0 = sqrt(diff_tok0);
    diff_tok1 = sqrt(diff_tok1);
    CHECK(diff_tok0 > 1e-3 && diff_tok1 > 1e-3,
          "%s bidirectionality FAILED: mutating last token did not affect tok0 (%.3e) / tok1 (%.3e)!",
          tripi_bert_arch_name(arch), diff_tok0, diff_tok1);
    free(mut_final);
    tripi_bert_prepared_free(&seq_mut);

    /* PADDING-MASK INVARIANCE PROOF:
     * 1) Mutate ALL padded token IDs (attention_mask[t]==0) to arbitrary valid tokens
     *    -> non-pad hidden states at EVERY layer AND pooled outputs MUST NOT CHANGE!
     * 2) Compare padded (S=12) vs unpadded (S=active_len) -> MUST BE IDENTICAL! */
    TriPiBertPreparedSeq seq_pad_mut;
    CHECK(tripi_bert_prepare_tokens(&cfg, a_ids, 3, b_ids, 2, 16, 12, &seq_pad_mut, err, sizeof(err)) == TRIPI_BERT_OK,
          "prepare pad-mut seq");
    for (int32_t t = seq_pad_mut.active_len; t < seq_pad_mut.seq_len; t++) {
        seq_pad_mut.token_ids[t] = 70 + (t % 30); /* completely different token IDs in pad slots! */
        seq_pad_mut.attention_mask[t] = 0u;       /* still masked as pad! */
    }
    float *pm_layers = (float *)calloc((size_t)NL * (size_t)S * (size_t)H, sizeof(float));
    float *pm_pooled = (float *)calloc((size_t)H, sizeof(float));
    CHECK(tripi_bert_enc_forward(enc, &seq_pad_mut, TRIPI_BERT_POOL_MEAN, true,
                                 pm_layers, NULL, pm_pooled, err, sizeof(err)) == TRIPI_BERT_OK,
          "forward pad-mut seq");
    float *base_mean_pooled = (float *)calloc((size_t)H, sizeof(float));
    CHECK(tripi_bert_enc_forward(enc, &seq, TRIPI_BERT_POOL_MEAN, true,
                                 got_layers, NULL, base_mean_pooled, err, sizeof(err)) == TRIPI_BERT_OK,
          "forward base mean");

    double pad_layer_diff = 0.0;
    for (int32_t l = 0; l < NL; l++) {
        for (int32_t t = 0; t < seq.active_len; t++) {
            for (int32_t d = 0; d < H; d++) {
                size_t idx = ((size_t)l * (size_t)S + (size_t)t) * (size_t)H + (size_t)d;
                double df = fabs((double)got_layers[idx] - (double)pm_layers[idx]);
                if (df > pad_layer_diff) pad_layer_diff = df;
            }
        }
    }
    double pad_pool_diff = 0.0;
    for (int32_t d = 0; d < H; d++) {
        double df = fabs((double)base_mean_pooled[d] - (double)pm_pooled[d]);
        if (df > pad_pool_diff) pad_pool_diff = df;
    }
    CHECK(pad_layer_diff == 0.0 && pad_pool_diff == 0.0,
          "%s padding-mask invariance FAILED (layer_diff=%.3e pool_diff=%.3e)",
          tripi_bert_arch_name(arch), pad_layer_diff, pad_pool_diff);

    /* Compare padded S=12 vs unpadded S=active_len */
    TriPiBertPreparedSeq seq_unpad;
    CHECK(tripi_bert_prepare_tokens(&cfg, a_ids, 3, b_ids, 2, 16, 0, &seq_unpad, err, sizeof(err)) == TRIPI_BERT_OK,
          "prepare unpadded seq");
    float *unpad_pooled = (float *)calloc((size_t)H, sizeof(float));
    CHECK(tripi_bert_enc_forward(enc, &seq_unpad, TRIPI_BERT_POOL_MEAN, true,
                                 NULL, NULL, unpad_pooled, err, sizeof(err)) == TRIPI_BERT_OK,
          "forward unpadded seq");
    double unpad_diff = 0.0;
    for (int32_t d = 0; d < H; d++) {
        double df = fabs((double)base_mean_pooled[d] - (double)unpad_pooled[d]);
        if (df > unpad_diff) unpad_diff = df;
    }
    CHECK(unpad_diff < 1e-6, "%s padded vs unpadded mismatch (diff=%.3e)",
          tripi_bert_arch_name(arch), unpad_diff);

    free(unpad_pooled);
    tripi_bert_prepared_free(&seq_unpad);
    free(base_mean_pooled);
    free(pm_layers);
    free(pm_pooled);
    tripi_bert_prepared_free(&seq_pad_mut);
    free(got_layers); free(got_final); free(got_pooled);
    free(ref_layers); free(ref_pooled);
    tripi_bert_prepared_free(&seq);
    tripi_bert_enc_destroy(enc);
    synth_model_free(&sm);
}

/* ============================================================================
 * 2. WordPiece & Unigram Token Preparation Tests
 * ============================================================================ */
static void test_wordpiece_and_unigram_tokenizers(void) {
    char err[256] = {0};

    /* 2a. BERT WordPiece with ## continuations, lowercase, punctuation, and [UNK] */
    const char *wp_toks[] = {
        "[PAD]", "[UNK]", "[CLS]", "[SEP]",
        "hello", "world", "!", "play", "##ing", "tri", "##pi"
    };
    TriPiBertVocab *wp = tripi_bert_vocab_create(TRIPI_BERT_TOK_WORDPIECE, wp_toks, NULL, 11, 1, true, err, sizeof(err));
    CHECK(wp != NULL, "create WordPiece vocab: %s", err);

    TriPiBertConfig bcfg;
    tripi_bert_config_init(&bcfg, TRIPI_BERT_ARCH_BERT);
    bcfg.n_layers = 1; bcfg.hidden_dim = 16; bcfg.n_heads = 2; bcfg.ffn_dim = 32;
    bcfg.vocab_size = 11; bcfg.max_position_embeddings = 32;
    bcfg.pad_id = 0; bcfg.unk_id = 1; bcfg.cls_id = 2; bcfg.sep_id = 3; bcfg.pos_offset = 0;

    TriPiBertPreparedSeq bseq;
    CHECK(tripi_bert_tokenize_and_prepare(&bcfg, wp, "Hello playing!", 14u, "TriPi xyz", 9u,
                                          16, 12, &bseq, err, sizeof(err)) == TRIPI_BERT_OK,
          "WordPiece tokenize_and_prepare failed: %s", err);
    /* Expected: [CLS](2) hello(4) play(7) ##ing(8) !(6) [SEP](3) tri(9) ##pi(10) [UNK](1) [SEP](3) [PAD](0) [PAD](0) */
    const int32_t exp_wp[12]  = { 2, 4, 7, 8, 6, 3, 9, 10, 1, 3, 0, 0 };
    const int32_t exp_seg[12] = { 0, 0, 0, 0, 0, 0, 1,  1, 1, 1, 0, 0 };
    const uint8_t exp_msk[12] = { 1, 1, 1, 1, 1, 1, 1,  1, 1, 1, 0, 0 };
    CHECK(bseq.seq_len == 12 && bseq.active_len == 10, "WordPiece seq_len=%d active=%d", bseq.seq_len, bseq.active_len);
    for (int i = 0; i < 12; i++) {
        CHECK(bseq.token_ids[i] == exp_wp[i] && bseq.token_type_ids[i] == exp_seg[i] &&
              bseq.attention_mask[i] == exp_msk[i],
              "WordPiece mismatch at %d (got id=%d seg=%d msk=%u)",
              i, bseq.token_ids[i], bseq.token_type_ids[i], bseq.attention_mask[i]);
    }
    tripi_bert_prepared_free(&bseq);
    tripi_bert_vocab_destroy(wp);

    /* 2b. XLM-R Unigram Viterbi with U+2581 space prefix & pos_offset = pad_id + 1 = 2 */
    const char *ug_toks[] = {
        "<s>", "<pad>", "</s>", "<unk>",
        "\xE2\x96\x81hello", "\xE2\x96\x81hel", "lo", "\xE2\x96\x81world"
    };
    const float ug_scores[] = { 0.0f, 0.0f, 0.0f, -10.0f, -1.0f, -2.5f, -2.5f, -1.2f };
    TriPiBertVocab *ug = tripi_bert_vocab_create(TRIPI_BERT_TOK_UNIGRAM, ug_toks, ug_scores, 8, 3, false, err, sizeof(err));
    CHECK(ug != NULL, "create Unigram vocab: %s", err);

    TriPiBertConfig xcfg;
    tripi_bert_config_init(&xcfg, TRIPI_BERT_ARCH_XLM_ROBERTA);
    xcfg.n_layers = 1; xcfg.hidden_dim = 16; xcfg.n_heads = 2; xcfg.ffn_dim = 32;
    xcfg.vocab_size = 8; xcfg.max_position_embeddings = 32;

    TriPiBertPreparedSeq xseq;
    CHECK(tripi_bert_tokenize_and_prepare(&xcfg, ug, "hello", 5u, "world", 5u,
                                          16, 8, &xseq, err, sizeof(err)) == TRIPI_BERT_OK,
          "Unigram tokenize_and_prepare failed: %s", err);
    /* RoBERTa/XLM-R pair: <s>(0) ▁hello(4) </s>(2) </s>(2) ▁world(7) </s>(2) <pad>(1) <pad>(1) */
    const int32_t exp_ug[8]  = { 0, 4, 2, 2, 7, 2, 1, 1 };
    const int32_t exp_pos[8] = { 2, 3, 4, 5, 6, 7, 1, 1 }; /* pad_id+1 = 2..7, pad gets pad_id=1 */
    CHECK(xseq.seq_len == 8 && xseq.active_len == 6, "Unigram seq_len=%d active=%d", xseq.seq_len, xseq.active_len);
    for (int i = 0; i < 8; i++) {
        CHECK(xseq.token_ids[i] == exp_ug[i] && xseq.position_ids[i] == exp_pos[i] &&
              xseq.token_type_ids[i] == 0,
              "Unigram mismatch at %d (got id=%d pos=%d seg=%d)",
              i, xseq.token_ids[i], xseq.position_ids[i], xseq.token_type_ids[i]);
    }
    tripi_bert_prepared_free(&xseq);
    tripi_bert_vocab_destroy(ug);
}

/* ============================================================================
 * 3. F16 & Q8_0 CPU Execution Mode Parity + Capabilities & Config Validator
 * ============================================================================ */
static void test_f16_q8_parity_and_caps(void) {
    char err[256] = {0};

    /* Config validation negative checks */
    TriPiBertConfig bad;
    tripi_bert_config_init(&bad, TRIPI_BERT_ARCH_BERT);
    bad.n_layers = 2; bad.hidden_dim = 32; bad.n_heads = 4; bad.ffn_dim = 64;
    bad.vocab_size = 128; bad.max_position_embeddings = 32;
    bad.is_bidirectional = false; /* Causal MUST be rejected! */
    CHECK(tripi_bert_validate_config(&bad, err, sizeof(err)) == TRIPI_BERT_ERR_INVALID_CONFIG,
          "causal BERT config must be rejected");

    bad.is_bidirectional = true;
    bad.weight_dtype = TRIPI_BERT_DTYPE_Q8_0;
    bad.hidden_dim = 20; bad.n_heads = 4; /* not multiple of 32 */
    CHECK(tripi_bert_validate_config(&bad, err, sizeof(err)) == TRIPI_BERT_ERR_INVALID_CONFIG,
          "unaligned Q8_0 hidden_dim=20 must be rejected");

    /* Capability metadata check (ONLY demonstrated CPU modes; NPU explicitly unverified/off!) */
    TriPiBertConfig base_cfg;
    tripi_bert_config_init(&base_cfg, TRIPI_BERT_ARCH_BERT);
    base_cfg.n_layers = 2; base_cfg.hidden_dim = 32; base_cfg.n_heads = 4; base_cfg.ffn_dim = 64;
    base_cfg.vocab_size = 64; base_cfg.max_position_embeddings = 32;
    base_cfg.pad_id = 0; base_cfg.unk_id = 1; base_cfg.cls_id = 2; base_cfg.sep_id = 3;

    TriPiBertCaps caps;
    tripi_bert_query_caps(&base_cfg, &caps);
    CHECK(caps.cpu_fp32 && caps.cpu_f16 && caps.cpu_q8_0 &&
          !caps.npu_verified && !caps.npu_enabled && !caps.gpu_verified &&
          caps.is_bidirectional && strcmp(caps.active_mode, "cpu_fp32") == 0 &&
          strstr(caps.npu_status_note, "667") != NULL &&
          strstr(caps.npu_status_note, "SKY1_ACPI_TEST_REPORT.md") != NULL,
          "capability metadata mismatch (note=%s)", caps.npu_status_note);

    /* Registry descriptor match check */
    TriPiArchDescriptor desc = tripi_bert_arch_descriptor();
    TriPiArchProbe p_bert = { .arch = "bert" }, p_xlmr = { .arch = "xlm-roberta" }, p_q3 = { .arch = "qwen3" };
    CHECK(desc.match(&p_bert) && desc.match(&p_xlmr) && !desc.match(&p_q3) &&
          desc.supported_kv_mask == TRIPI_KV_FMT_NONE, "bert arch descriptor mismatch");

    /* Compare cpu_fp32 vs cpu_f16 vs cpu_q8_0 on identical 2-layer BERT model */
    SynthBertModel sm;
    synth_model_init(&sm, &base_cfg, 777u);
    TriPiBertEncoder *enc_f32 = tripi_bert_enc_create(&base_cfg, &sm.w, err, sizeof(err));
    CHECK(enc_f32 != NULL, "create F32 encoder");

    const int32_t tids[4] = { 10, 15, 22, 31 };
    TriPiBertPreparedSeq seq;
    CHECK(tripi_bert_prepare_tokens(&base_cfg, tids, 4, NULL, 0, 16, 8, &seq, err, sizeof(err)) == TRIPI_BERT_OK,
          "prepare seq");
    float out_f32[32], out_f16[32], out_q8[32];
    CHECK(tripi_bert_enc_forward(enc_f32, &seq, TRIPI_BERT_POOL_MEAN, true, NULL, NULL, out_f32, err, sizeof(err)) == TRIPI_BERT_OK,
          "forward F32");

    /* Pack F16 weights */
    TriPiBertConfig f16_cfg = base_cfg;
    f16_cfg.weight_dtype = TRIPI_BERT_DTYPE_F16;
    TriPiBertWeights w16 = sm.w;
    TriPiBertLayerWeights l16[2];
    uint16_t *te16 = (uint16_t *)malloc(tripi_bert_matrix_nbytes(64, 32, TRIPI_BERT_DTYPE_F16));
    uint16_t *pe16 = (uint16_t *)malloc(tripi_bert_matrix_nbytes(32, 32, TRIPI_BERT_DTYPE_F16));
    uint16_t *ty16 = (uint16_t *)malloc(tripi_bert_matrix_nbytes(2,  32, TRIPI_BERT_DTYPE_F16));
    tripi_bert_pack_f16_matrix(sm.tok_embd, 64, 32, te16);
    tripi_bert_pack_f16_matrix(sm.pos_embd, 32, 32, pe16);
    tripi_bert_pack_f16_matrix(sm.typ_embd, 2,  32, ty16);
    w16.token_embd = (TriPiBertMatrix){ te16, tripi_bert_matrix_nbytes(64, 32, TRIPI_BERT_DTYPE_F16), 64, 32, TRIPI_BERT_DTYPE_F16 };
    w16.pos_embd   = (TriPiBertMatrix){ pe16, tripi_bert_matrix_nbytes(32, 32, TRIPI_BERT_DTYPE_F16), 32, 32, TRIPI_BERT_DTYPE_F16 };
    w16.type_embd  = (TriPiBertMatrix){ ty16, tripi_bert_matrix_nbytes(2,  32, TRIPI_BERT_DTYPE_F16),  2, 32, TRIPI_BERT_DTYPE_F16 };

    uint16_t *l16_bufs[2][6];
    for (int l = 0; l < 2; l++) {
        l16[l] = sm.layers[l];
        const float *srcs[6] = { sm.lbufs[l].wq, sm.lbufs[l].wk, sm.lbufs[l].wv, sm.lbufs[l].wo, sm.lbufs[l].w_up, sm.lbufs[l].w_down };
        int32_t rs[6] = { 32, 32, 32, 32, 64, 32 }, cs[6] = { 32, 32, 32, 32, 32, 64 };
        TriPiBertMatrix *dsts[6] = { &l16[l].wq, &l16[l].wk, &l16[l].wv, &l16[l].wo, &l16[l].w_up, &l16[l].w_down };
        for (int k = 0; k < 6; k++) {
            size_t nb = tripi_bert_matrix_nbytes(rs[k], cs[k], TRIPI_BERT_DTYPE_F16);
            l16_bufs[l][k] = (uint16_t *)malloc(nb);
            tripi_bert_pack_f16_matrix(srcs[k], rs[k], cs[k], l16_bufs[l][k]);
            *dsts[k] = (TriPiBertMatrix){ l16_bufs[l][k], nb, rs[k], cs[k], TRIPI_BERT_DTYPE_F16 };
        }
    }
    w16.layers = l16;
    TriPiBertEncoder *enc_f16 = tripi_bert_enc_create(&f16_cfg, &w16, err, sizeof(err));
    CHECK(enc_f16 != NULL, "create F16 encoder: %s", err);
    tripi_bert_enc_caps(enc_f16, &caps);
    CHECK(strcmp(caps.active_mode, "cpu_f16") == 0 && !caps.npu_verified, "F16 caps active_mode mismatch");
    CHECK(tripi_bert_enc_forward(enc_f16, &seq, TRIPI_BERT_POOL_MEAN, true, NULL, NULL, out_f16, err, sizeof(err)) == TRIPI_BERT_OK,
          "forward F16");

    /* Pack Q8_0 weights */
    TriPiBertConfig q8_cfg = base_cfg;
    q8_cfg.weight_dtype = TRIPI_BERT_DTYPE_Q8_0;
    TriPiBertWeights wq8 = sm.w;
    TriPiBertLayerWeights lq8[2];
    uint8_t *teq8 = (uint8_t *)malloc(tripi_bert_matrix_nbytes(64, 32, TRIPI_BERT_DTYPE_Q8_0));
    uint8_t *peq8 = (uint8_t *)malloc(tripi_bert_matrix_nbytes(32, 32, TRIPI_BERT_DTYPE_Q8_0));
    uint8_t *tyq8 = (uint8_t *)malloc(tripi_bert_matrix_nbytes(2,  32, TRIPI_BERT_DTYPE_Q8_0));
    tripi_bert_pack_q8_0_matrix(sm.tok_embd, 64, 32, teq8);
    tripi_bert_pack_q8_0_matrix(sm.pos_embd, 32, 32, peq8);
    tripi_bert_pack_q8_0_matrix(sm.typ_embd, 2,  32, tyq8);
    wq8.token_embd = (TriPiBertMatrix){ teq8, tripi_bert_matrix_nbytes(64, 32, TRIPI_BERT_DTYPE_Q8_0), 64, 32, TRIPI_BERT_DTYPE_Q8_0 };
    wq8.pos_embd   = (TriPiBertMatrix){ peq8, tripi_bert_matrix_nbytes(32, 32, TRIPI_BERT_DTYPE_Q8_0), 32, 32, TRIPI_BERT_DTYPE_Q8_0 };
    wq8.type_embd  = (TriPiBertMatrix){ tyq8, tripi_bert_matrix_nbytes(2,  32, TRIPI_BERT_DTYPE_Q8_0),  2, 32, TRIPI_BERT_DTYPE_Q8_0 };

    uint8_t *lq8_bufs[2][6];
    for (int l = 0; l < 2; l++) {
        lq8[l] = sm.layers[l];
        const float *srcs[6] = { sm.lbufs[l].wq, sm.lbufs[l].wk, sm.lbufs[l].wv, sm.lbufs[l].wo, sm.lbufs[l].w_up, sm.lbufs[l].w_down };
        int32_t rs[6] = { 32, 32, 32, 32, 64, 32 }, cs[6] = { 32, 32, 32, 32, 32, 64 };
        TriPiBertMatrix *dsts[6] = { &lq8[l].wq, &lq8[l].wk, &lq8[l].wv, &lq8[l].wo, &lq8[l].w_up, &lq8[l].w_down };
        for (int k = 0; k < 6; k++) {
            size_t nb = tripi_bert_matrix_nbytes(rs[k], cs[k], TRIPI_BERT_DTYPE_Q8_0);
            lq8_bufs[l][k] = (uint8_t *)malloc(nb);
            tripi_bert_pack_q8_0_matrix(srcs[k], rs[k], cs[k], lq8_bufs[l][k]);
            *dsts[k] = (TriPiBertMatrix){ lq8_bufs[l][k], nb, rs[k], cs[k], TRIPI_BERT_DTYPE_Q8_0 };
        }
    }
    wq8.layers = lq8;
    TriPiBertEncoder *enc_q8 = tripi_bert_enc_create(&q8_cfg, &wq8, err, sizeof(err));
    CHECK(enc_q8 != NULL, "create Q8_0 encoder: %s", err);
    tripi_bert_enc_caps(enc_q8, &caps);
    CHECK(strcmp(caps.active_mode, "cpu_q8_0") == 0 && !caps.npu_verified, "Q8_0 caps active_mode mismatch");
    CHECK(tripi_bert_enc_forward(enc_q8, &seq, TRIPI_BERT_POOL_MEAN, true, NULL, NULL, out_q8, err, sizeof(err)) == TRIPI_BERT_OK,
          "forward Q8_0");

    double f32_d[32];
    for (int i = 0; i < 32; i++) f32_d[i] = (double)out_f32[i];
    double cos_f16 = vec_cosine_f32_f64(out_f16, f32_d, 32u);
    double cos_q8  = vec_cosine_f32_f64(out_q8,  f32_d, 32u);
    CHECK(cos_f16 > 0.9999, "F16 vs F32 cosine too low (%.6f)", cos_f16);
    CHECK(cos_q8  > 0.995,  "Q8_0 vs F32 cosine too low (%.6f)", cos_q8);

    /* V2 Sentinel Bridge Test: drive real bidirectional BERT encoder through TriPiEmbedProvider! */
    TriPiEmbedBackendOps v2_ops;
    memset(&v2_ops, 0, sizeof(v2_ops));
    v2_ops.forward_hidden = tripi_bert_enc_forward_hidden_cb;
    TriPiEmbedConfig v2_cfg;
    tripi_embed_config_init(&v2_cfg);
    v2_cfg.meta.arch_kind  = TRIPI_EMBED_ARCH_BERT;
    v2_cfg.meta.pooling    = TRIPI_EMBED_POOL_MEAN;
    v2_cfg.meta.hidden_dim = 32;
    v2_cfg.meta.vocab_size = 64;
    v2_cfg.meta.pad_id     = 0;
    v2_cfg.probe_on_create = true;
    TriPiEmbedProvider *v2_prov = tripi_embed_provider_create("bert-v7-bridge", NULL, &v2_ops, enc_f32, &v2_cfg, err, sizeof(err));
    CHECK(v2_prov != NULL && tripi_embed_provider_hidden_verified(v2_prov),
          "BERT->V2 sentinel bridge failed: %s", err);
    TriPiEmbedInput vin = { .kind = TRIPI_EMBED_INPUT_TOKENS, .token_ids = seq.token_ids, .n_tokens = (size_t)seq.seq_len };
    TriPiEmbedRequest vreq;
    tripi_embed_request_init(&vreq);
    vreq.inputs = &vin; vreq.n_inputs = 1u;
    TriPiEmbedResponse vresp;
    CHECK(tripi_embed_provider_encode(v2_prov, &vreq, NULL, NULL, &vresp, NULL, err, sizeof(err)) == TRIPI_EMBED_OK,
          "BERT->V2 encode failed: %s", err);
    double bridge_err = vec_max_err_f32_f64(vresp.vectors, f32_d, 32u);
    CHECK(bridge_err < 1e-6, "BERT->V2 pooled output mismatch (err=%.3e)", bridge_err);
    tripi_embed_response_free(&vresp);
    tripi_embed_provider_destroy(v2_prov);

    tripi_bert_enc_destroy(enc_q8);
    tripi_bert_enc_destroy(enc_f16);
    tripi_bert_enc_destroy(enc_f32);
    for (int l = 0; l < 2; l++) {
        for (int k = 0; k < 6; k++) { free(l16_bufs[l][k]); free(lq8_bufs[l][k]); }
    }
    free(te16); free(pe16); free(ty16);
    free(teq8); free(peq8); free(tyq8);
    tripi_bert_prepared_free(&seq);
    synth_model_free(&sm);
}

/* ============================================================================
 * 4. Multi-Threaded Read-Only Forward Execution Test (TSan)
 * ============================================================================ */
typedef struct {
    const TriPiBertEncoder *enc;
    const TriPiBertPreparedSeq *seq;
    const float *expected_pooled;
    int32_t H;
} BertThreadArg;

static void *bert_tsan_worker(void *arg) {
    BertThreadArg *a = (BertThreadArg *)arg;
    float pooled[32];
    char err[128] = {0};
    for (int it = 0; it < 8; it++) {
        CHECK(tripi_bert_enc_forward(a->enc, a->seq, TRIPI_BERT_POOL_MEAN, true,
                                     NULL, NULL, pooled, err, sizeof(err)) == TRIPI_BERT_OK,
              "concurrent forward failed: %s", err);
        double max_d = 0.0;
        for (int32_t d = 0; d < a->H; d++) {
            double df = fabs((double)pooled[d] - (double)a->expected_pooled[d]);
            if (df > max_d) max_d = df;
        }
        CHECK(max_d == 0.0, "concurrent BERT forward nondeterministic (diff=%.3e)", max_d);
    }
    return NULL;
}

static void test_concurrent_forward_tsan(void) {
    TriPiBertConfig cfg;
    tripi_bert_config_init(&cfg, TRIPI_BERT_ARCH_BERT);
    cfg.n_layers = 2; cfg.hidden_dim = 32; cfg.n_heads = 4; cfg.ffn_dim = 64;
    cfg.vocab_size = 64; cfg.max_position_embeddings = 32;
    cfg.pad_id = 0; cfg.unk_id = 1; cfg.cls_id = 2; cfg.sep_id = 3;

    SynthBertModel sm;
    synth_model_init(&sm, &cfg, 909u);
    char err[256] = {0};
    TriPiBertEncoder *enc = tripi_bert_enc_create(&cfg, &sm.w, err, sizeof(err));
    CHECK(enc != NULL, "create tsan encoder");

    const int32_t ids[4] = { 8, 12, 19, 25 };
    TriPiBertPreparedSeq seq;
    CHECK(tripi_bert_prepare_tokens(&cfg, ids, 4, NULL, 0, 16, 8, &seq, err, sizeof(err)) == TRIPI_BERT_OK,
          "prepare tsan seq");
    float expected[32];
    CHECK(tripi_bert_enc_forward(enc, &seq, TRIPI_BERT_POOL_MEAN, true, NULL, NULL, expected, err, sizeof(err)) == TRIPI_BERT_OK,
          "baseline forward");

    pthread_t th[6];
    BertThreadArg arg = { enc, &seq, expected, 32 };
    for (int i = 0; i < 6; i++) CHECK(pthread_create(&th[i], NULL, bert_tsan_worker, &arg) == 0, "spawn worker");
    for (int i = 0; i < 6; i++) pthread_join(th[i], NULL);

    tripi_bert_prepared_free(&seq);
    tripi_bert_enc_destroy(enc);
    synth_model_free(&sm);
}

/* ============================================================================
 * 5. Real BERT GGUF v3 Round-Trip Load & Forward Parity Test
 * ============================================================================ */
typedef struct { uint8_t *buf; size_t len, cap; } GgufBuf;
static void gb_add(GgufBuf *b, const void *p, size_t n) {
    if (b->len + n > b->cap) {
        size_t nc = b->cap ? b->cap * 2u : 8192u;
        while (nc < b->len + n) nc *= 2u;
        uint8_t *nb = (uint8_t *)realloc(b->buf, nc);
        if (!nb) return;
        b->buf = nb; b->cap = nc;
    }
    if (n > 0u) memcpy(b->buf + b->len, p, n);
    b->len += n;
}
static void gb_u32(GgufBuf *b, uint32_t v) { gb_add(b, &v, 4u); }
static void gb_u64(GgufBuf *b, uint64_t v) { gb_add(b, &v, 8u); }
static void gb_f32(GgufBuf *b, float v)    { gb_add(b, &v, 4u); }
static void gb_pad32(GgufBuf *b) { uint8_t z = 0; while ((b->len % 32u) != 0u) gb_add(b, &z, 1u); }
static void gb_str(GgufBuf *b, const char *s) { uint64_t l = strlen(s); gb_u64(b, l); gb_add(b, s, (size_t)l); }
static void gb_kv_str(GgufBuf *b, const char *k, const char *v) { gb_str(b, k); gb_u32(b, TRIPI_GGUF_TYPE_STRING); gb_str(b, v); }
static void gb_kv_u32(GgufBuf *b, const char *k, uint32_t v)    { gb_str(b, k); gb_u32(b, TRIPI_GGUF_TYPE_UINT32); gb_u32(b, v); }
static void gb_kv_f32(GgufBuf *b, const char *k, float v)       { gb_str(b, k); gb_u32(b, TRIPI_GGUF_TYPE_FLOAT32); gb_f32(b, v); }
static void gb_kv_bool(GgufBuf *b, const char *k, bool v)       { uint8_t bv = v ? 1u : 0u; gb_str(b, k); gb_u32(b, TRIPI_GGUF_TYPE_BOOL); gb_add(b, &bv, 1u); }

static void gb_ten2d_f32(GgufBuf *ti, GgufBuf *td, uint64_t *nt, const char *nm, int32_t rows, int32_t cols, const float *data) {
    gb_str(ti, nm); gb_u32(ti, 2u); gb_u64(ti, (uint64_t)cols); gb_u64(ti, (uint64_t)rows);
    gb_u32(ti, 0u); gb_u64(ti, (uint64_t)td->len);
    gb_add(td, data, (size_t)rows * (size_t)cols * sizeof(float)); gb_pad32(td); (*nt)++;
}
static void gb_ten1d_f32(GgufBuf *ti, GgufBuf *td, uint64_t *nt, const char *nm, int32_t n, const float *data) {
    gb_str(ti, nm); gb_u32(ti, 1u); gb_u64(ti, (uint64_t)n);
    gb_u32(ti, 0u); gb_u64(ti, (uint64_t)td->len);
    gb_add(td, data, (size_t)n * sizeof(float)); gb_pad32(td); (*nt)++;
}

static void test_bert_open_gguf_roundtrip(void) {
    TriPiBertConfig cfg;
    tripi_bert_config_init(&cfg, TRIPI_BERT_ARCH_BERT);
    cfg.n_layers = 2; cfg.hidden_dim = 16; cfg.n_heads = 2; cfg.ffn_dim = 32;
    cfg.vocab_size = 12; cfg.max_position_embeddings = 16;
    cfg.type_vocab_size = 2;
    cfg.pad_id = 0; cfg.unk_id = 1; cfg.cls_id = 2; cfg.sep_id = 3; cfg.pos_offset = 0;

    SynthBertModel sm;
    synth_model_init(&sm, &cfg, 5150u);

    GgufBuf kv = {0}, ti = {0}, td = {0}, out = {0};
    uint64_t nkv = 0, nt = 0;
    gb_kv_str(&kv, "general.architecture", "bert"); nkv++;
    gb_kv_u32(&kv, "bert.block_count", 2u); nkv++;
    gb_kv_u32(&kv, "bert.embedding_length", 16u); nkv++;
    gb_kv_u32(&kv, "bert.attention.head_count", 2u); nkv++;
    gb_kv_u32(&kv, "bert.feed_forward_length", 32u); nkv++;
    gb_kv_u32(&kv, "bert.context_length", 16u); nkv++;
    gb_kv_f32(&kv, "bert.attention.layer_norm_epsilon", 1e-12f); nkv++;
    gb_kv_u32(&kv, "tokenizer.ggml.padding_token_id", 0u); nkv++;
    gb_kv_u32(&kv, "tokenizer.ggml.unknown_token_id", 1u); nkv++;
    gb_kv_u32(&kv, "tokenizer.ggml.cls_token_id", 2u); nkv++;
    gb_kv_u32(&kv, "tokenizer.ggml.sep_token_id", 3u); nkv++;

    const char *toks[12] = { "[PAD]","[UNK]","[CLS]","[SEP]","hello","world","tri","##pi","bert","xlm","test","!" };
    gb_str(&kv, "tokenizer.ggml.tokens");
    gb_u32(&kv, TRIPI_GGUF_TYPE_ARRAY); gb_u32(&kv, TRIPI_GGUF_TYPE_STRING); gb_u64(&kv, 12u);
    for (int i = 0; i < 12; i++) gb_str(&kv, toks[i]);
    nkv++;

    gb_ten2d_f32(&ti, &td, &nt, "token_embd.weight", 12, 16, sm.tok_embd);
    gb_ten2d_f32(&ti, &td, &nt, "position_embd.weight", 16, 16, sm.pos_embd);
    gb_ten2d_f32(&ti, &td, &nt, "token_types.weight", 2, 16, sm.typ_embd);
    gb_ten1d_f32(&ti, &td, &nt, "token_embd_norm.weight", 16, sm.embd_nw);
    gb_ten1d_f32(&ti, &td, &nt, "token_embd_norm.bias",   16, sm.embd_nb);

    for (int l = 0; l < 2; l++) {
        char nm[96];
        const SynthLayerBuf *b = &sm.lbufs[l];
        snprintf(nm, sizeof(nm), "blk.%d.attn_q.weight", l);             gb_ten2d_f32(&ti, &td, &nt, nm, 16, 16, b->wq);
        snprintf(nm, sizeof(nm), "blk.%d.attn_q.bias", l);               gb_ten1d_f32(&ti, &td, &nt, nm, 16, b->bq);
        snprintf(nm, sizeof(nm), "blk.%d.attn_k.weight", l);             gb_ten2d_f32(&ti, &td, &nt, nm, 16, 16, b->wk);
        snprintf(nm, sizeof(nm), "blk.%d.attn_k.bias", l);               gb_ten1d_f32(&ti, &td, &nt, nm, 16, b->bk);
        snprintf(nm, sizeof(nm), "blk.%d.attn_v.weight", l);             gb_ten2d_f32(&ti, &td, &nt, nm, 16, 16, b->wv);
        snprintf(nm, sizeof(nm), "blk.%d.attn_v.bias", l);               gb_ten1d_f32(&ti, &td, &nt, nm, 16, b->bv);
        snprintf(nm, sizeof(nm), "blk.%d.attn_output.weight", l);        gb_ten2d_f32(&ti, &td, &nt, nm, 16, 16, b->wo);
        snprintf(nm, sizeof(nm), "blk.%d.attn_output.bias", l);          gb_ten1d_f32(&ti, &td, &nt, nm, 16, b->bo);
        snprintf(nm, sizeof(nm), "blk.%d.attn_output_norm.weight", l);   gb_ten1d_f32(&ti, &td, &nt, nm, 16, b->attn_nw);
        snprintf(nm, sizeof(nm), "blk.%d.attn_output_norm.bias", l);     gb_ten1d_f32(&ti, &td, &nt, nm, 16, b->attn_nb);
        snprintf(nm, sizeof(nm), "blk.%d.ffn_up.weight", l);             gb_ten2d_f32(&ti, &td, &nt, nm, 32, 16, b->w_up);
        snprintf(nm, sizeof(nm), "blk.%d.ffn_up.bias", l);               gb_ten1d_f32(&ti, &td, &nt, nm, 32, b->b_up);
        snprintf(nm, sizeof(nm), "blk.%d.ffn_down.weight", l);           gb_ten2d_f32(&ti, &td, &nt, nm, 16, 32, b->w_down);
        snprintf(nm, sizeof(nm), "blk.%d.ffn_down.bias", l);             gb_ten1d_f32(&ti, &td, &nt, nm, 16, b->b_down);
        snprintf(nm, sizeof(nm), "blk.%d.layer_output_norm.weight", l);  gb_ten1d_f32(&ti, &td, &nt, nm, 16, b->ffn_nw);
        snprintf(nm, sizeof(nm), "blk.%d.layer_output_norm.bias", l);    gb_ten1d_f32(&ti, &td, &nt, nm, 16, b->ffn_nb);
    }

    gb_add(&out, "GGUF", 4u); gb_u32(&out, 3u); gb_u64(&out, nt); gb_u64(&out, nkv);
    gb_add(&out, kv.buf, kv.len); gb_add(&out, ti.buf, ti.len); gb_pad32(&out); gb_add(&out, td.buf, td.len);

    char path[128];
    snprintf(path, sizeof(path), "/tmp/tripi_v7_bert_%d.gguf", (int)getpid());
    FILE *fp = fopen(path, "wb");
    CHECK(fp != NULL && fwrite(out.buf, 1u, out.len, fp) == out.len, "write BERT GGUF");
    if (fp) fclose(fp);

    char err[256] = {0};
    TriPiBertEncoder *genc = tripi_bert_enc_open_gguf(path, err, sizeof(err));
    CHECK(genc != NULL && tripi_bert_enc_vocab(genc) != NULL, "tripi_bert_enc_open_gguf failed: %s", err);

    if (genc) {
        TriPiBertPreparedSeq seq;
        CHECK(tripi_bert_tokenize_and_prepare(tripi_bert_enc_config(genc), tripi_bert_enc_vocab(genc),
                                              "Hello TriPi!", 12u, NULL, 0u, 16, 8, &seq, err, sizeof(err)) == TRIPI_BERT_OK,
              "GGUF vocab tokenize_and_prepare failed: %s", err);
        float got_gguf[16];
        double ref_gguf[16];
        CHECK(tripi_bert_enc_forward(genc, &seq, TRIPI_BERT_POOL_MEAN, true, NULL, NULL, got_gguf, err, sizeof(err)) == TRIPI_BERT_OK,
              "GGUF BERT forward failed: %s", err);
        ref_bert_forward_f64(&sm, &seq, TRIPI_BERT_POOL_MEAN, true, NULL, ref_gguf);
        double merr = vec_max_err_f32_f64(got_gguf, ref_gguf, 16u);
        double cos  = vec_cosine_f32_f64(got_gguf, ref_gguf, 16u);
        CHECK(merr < 1e-5 && cos > 0.999999, "GGUF BERT forward parity failed (err=%.3e cos=%.9f)", merr, cos);
        tripi_bert_prepared_free(&seq);
        tripi_bert_enc_destroy(genc);
    }

    unlink(path);

    /* Negative check: GGUF with bert.attention.causal = true MUST be rejected by tripi_bert_enc_open_gguf()! */
    gb_kv_bool(&kv, "bert.attention.causal", true); nkv++;
    GgufBuf out_causal = {0};
    gb_add(&out_causal, "GGUF", 4u); gb_u32(&out_causal, 3u); gb_u64(&out_causal, nt); gb_u64(&out_causal, nkv);
    gb_add(&out_causal, kv.buf, kv.len); gb_add(&out_causal, ti.buf, ti.len); gb_pad32(&out_causal); gb_add(&out_causal, td.buf, td.len);
    char cpath[128];
    snprintf(cpath, sizeof(cpath), "/tmp/tripi_v7_bert_causal_%d.gguf", (int)getpid());
    FILE *cfp = fopen(cpath, "wb");
    CHECK(cfp != NULL && fwrite(out_causal.buf, 1u, out_causal.len, cfp) == out_causal.len, "write causal BERT GGUF");
    if (cfp) fclose(cfp);
    err[0] = '\0';
    TriPiBertEncoder *bad_c = tripi_bert_enc_open_gguf(cpath, err, sizeof(err));
    CHECK(bad_c == NULL && strstr(err, "causal") != NULL,
          "tripi_bert_enc_open_gguf MUST reject bert.attention.causal=true (err=%s)", err);
    if (bad_c) tripi_bert_enc_destroy(bad_c);
    unlink(cpath);
    free(out_causal.buf);

    free(kv.buf); free(ti.buf); free(td.buf); free(out.buf);
    synth_model_free(&sm);
}

static void write_synth_encoder_gguf_file(
    const char *path,
    const char *arch_s,
    const char *tok_model_opt,
    bool add_bpe_merges,
    const TriPiBertConfig *cfg,
    const SynthBertModel *sm
) {
    GgufBuf kv = {0}, ti = {0}, td = {0}, out = {0};
    uint64_t nkv = 0, nt = 0;
    char kbuf[96];

    gb_kv_str(&kv, "general.architecture", arch_s); nkv++;
    snprintf(kbuf, sizeof(kbuf), "%s.block_count", arch_s);
    gb_kv_u32(&kv, kbuf, (uint32_t)cfg->n_layers); nkv++;
    snprintf(kbuf, sizeof(kbuf), "%s.embedding_length", arch_s);
    gb_kv_u32(&kv, kbuf, (uint32_t)cfg->hidden_dim); nkv++;
    snprintf(kbuf, sizeof(kbuf), "%s.attention.head_count", arch_s);
    gb_kv_u32(&kv, kbuf, (uint32_t)cfg->n_heads); nkv++;
    snprintf(kbuf, sizeof(kbuf), "%s.feed_forward_length", arch_s);
    gb_kv_u32(&kv, kbuf, (uint32_t)cfg->ffn_dim); nkv++;
    snprintf(kbuf, sizeof(kbuf), "%s.context_length", arch_s);
    gb_kv_u32(&kv, kbuf, (uint32_t)cfg->max_position_embeddings); nkv++;
    snprintf(kbuf, sizeof(kbuf), "%s.attention.layer_norm_epsilon", arch_s);
    gb_kv_f32(&kv, kbuf, cfg->layer_norm_eps); nkv++;

    if (tok_model_opt) {
        gb_kv_str(&kv, "tokenizer.ggml.model", tok_model_opt); nkv++;
    }
    gb_kv_u32(&kv, "tokenizer.ggml.padding_token_id", (uint32_t)cfg->pad_id); nkv++;
    gb_kv_u32(&kv, "tokenizer.ggml.unknown_token_id", (uint32_t)cfg->unk_id); nkv++;
    gb_kv_u32(&kv, "tokenizer.ggml.cls_token_id", (uint32_t)cfg->cls_id); nkv++;
    gb_kv_u32(&kv, "tokenizer.ggml.sep_token_id", (uint32_t)cfg->sep_id); nkv++;

    const char *toks_unigram[12] = {
        "<s>", "<pad>", "</s>", "<unk>",
        "\xE2\x96\x81hello", "\xE2\x96\x81world", "\xE2\x96\x81tri", "pi",
        "\xE2\x96\x81", "xlm", "test", "!"
    };
    const char *toks_wp[12] = {
        "[PAD]", "[UNK]", "[CLS]", "[SEP]",
        "hello", "world", "tri", "##pi",
        "bert", "xlm", "test", "!"
    };
    const char *const *toks = (strcmp(arch_s, "bert") == 0) ? toks_wp : toks_unigram;
    gb_str(&kv, "tokenizer.ggml.tokens");
    gb_u32(&kv, TRIPI_GGUF_TYPE_ARRAY); gb_u32(&kv, TRIPI_GGUF_TYPE_STRING); gb_u64(&kv, 12u);
    for (int i = 0; i < 12; i++) gb_str(&kv, toks[i]);
    nkv++;

    if (add_bpe_merges) {
        gb_str(&kv, "tokenizer.ggml.merges");
        gb_u32(&kv, TRIPI_GGUF_TYPE_ARRAY); gb_u32(&kv, TRIPI_GGUF_TYPE_STRING); gb_u64(&kv, 1u);
        gb_str(&kv, "h e");
        nkv++;
    }

    const int32_t H = cfg->hidden_dim, FF = cfg->ffn_dim;
    gb_ten2d_f32(&ti, &td, &nt, "token_embd.weight", cfg->vocab_size, H, sm->tok_embd);
    gb_ten2d_f32(&ti, &td, &nt, "position_embd.weight", cfg->max_position_embeddings, H, sm->pos_embd);
    gb_ten2d_f32(&ti, &td, &nt, "token_types.weight", cfg->type_vocab_size, H, sm->typ_embd);
    gb_ten1d_f32(&ti, &td, &nt, "token_embd_norm.weight", H, sm->embd_nw);
    gb_ten1d_f32(&ti, &td, &nt, "token_embd_norm.bias",   H, sm->embd_nb);

    for (int l = 0; l < cfg->n_layers; l++) {
        char nm[96];
        const SynthLayerBuf *b = &sm->lbufs[l];
        snprintf(nm, sizeof(nm), "blk.%d.attn_q.weight", l);             gb_ten2d_f32(&ti, &td, &nt, nm, H, H, b->wq);
        snprintf(nm, sizeof(nm), "blk.%d.attn_q.bias", l);               gb_ten1d_f32(&ti, &td, &nt, nm, H, b->bq);
        snprintf(nm, sizeof(nm), "blk.%d.attn_k.weight", l);             gb_ten2d_f32(&ti, &td, &nt, nm, H, H, b->wk);
        snprintf(nm, sizeof(nm), "blk.%d.attn_k.bias", l);               gb_ten1d_f32(&ti, &td, &nt, nm, H, b->bk);
        snprintf(nm, sizeof(nm), "blk.%d.attn_v.weight", l);             gb_ten2d_f32(&ti, &td, &nt, nm, H, H, b->wv);
        snprintf(nm, sizeof(nm), "blk.%d.attn_v.bias", l);               gb_ten1d_f32(&ti, &td, &nt, nm, H, b->bv);
        snprintf(nm, sizeof(nm), "blk.%d.attn_output.weight", l);        gb_ten2d_f32(&ti, &td, &nt, nm, H, H, b->wo);
        snprintf(nm, sizeof(nm), "blk.%d.attn_output.bias", l);          gb_ten1d_f32(&ti, &td, &nt, nm, H, b->bo);
        snprintf(nm, sizeof(nm), "blk.%d.attn_output_norm.weight", l);   gb_ten1d_f32(&ti, &td, &nt, nm, H, b->attn_nw);
        snprintf(nm, sizeof(nm), "blk.%d.attn_output_norm.bias", l);     gb_ten1d_f32(&ti, &td, &nt, nm, H, b->attn_nb);
        snprintf(nm, sizeof(nm), "blk.%d.ffn_up.weight", l);             gb_ten2d_f32(&ti, &td, &nt, nm, FF, H, b->w_up);
        snprintf(nm, sizeof(nm), "blk.%d.ffn_up.bias", l);               gb_ten1d_f32(&ti, &td, &nt, nm, FF, b->b_up);
        snprintf(nm, sizeof(nm), "blk.%d.ffn_down.weight", l);           gb_ten2d_f32(&ti, &td, &nt, nm, H, FF, b->w_down);
        snprintf(nm, sizeof(nm), "blk.%d.ffn_down.bias", l);             gb_ten1d_f32(&ti, &td, &nt, nm, H, b->b_down);
        snprintf(nm, sizeof(nm), "blk.%d.layer_output_norm.weight", l);  gb_ten1d_f32(&ti, &td, &nt, nm, H, b->ffn_nw);
        snprintf(nm, sizeof(nm), "blk.%d.layer_output_norm.bias", l);    gb_ten1d_f32(&ti, &td, &nt, nm, H, b->ffn_nb);
    }

    gb_add(&out, "GGUF", 4u); gb_u32(&out, 3u); gb_u64(&out, nt); gb_u64(&out, nkv);
    gb_add(&out, kv.buf, kv.len); gb_add(&out, ti.buf, ti.len); gb_pad32(&out); gb_add(&out, td.buf, td.len);

    FILE *fp = fopen(path, "wb");
    CHECK(fp != NULL && fwrite(out.buf, 1u, out.len, fp) == out.len, "write synth GGUF %s", path);
    if (fp) fclose(fp);

    free(kv.buf); free(ti.buf); free(td.buf); free(out.buf);
}

static void test_bert_gguf_tokenizer_model_gate(void) {
    char path[160], err[256];

    TriPiBertConfig rcfg;
    tripi_bert_config_init(&rcfg, TRIPI_BERT_ARCH_XLM_ROBERTA);
    rcfg.n_layers = 1; rcfg.hidden_dim = 16; rcfg.n_heads = 2; rcfg.ffn_dim = 32;
    rcfg.vocab_size = 12; rcfg.max_position_embeddings = 16; rcfg.type_vocab_size = 1;
    rcfg.cls_id = 0; rcfg.pad_id = 1; rcfg.sep_id = 2; rcfg.unk_id = 3; rcfg.pos_offset = 0;
    SynthBertModel sm_r;
    synth_model_init(&sm_r, &rcfg, 7001u);

    /* 1. RoBERTa GGUF with tokenizer.ggml.model="gpt2" MUST be rejected cleanly at open time */
    snprintf(path, sizeof(path), "/tmp/tripi_v7_roberta_gpt2_%d.gguf", (int)getpid());
    write_synth_encoder_gguf_file(path, "roberta", "gpt2", false, &rcfg, &sm_r);
    err[0] = '\0';
    TriPiBertEncoder *enc = tripi_bert_enc_open_gguf(path, err, sizeof(err));
    CHECK(enc == NULL && strstr(err, "gpt2") != NULL && strstr(err, "BPE") != NULL,
          "roberta tokenizer.ggml.model=gpt2 must be rejected (err=%s)", err);
    if (enc) tripi_bert_enc_destroy(enc);

    /* Direct tripi_bert_vocab_from_gguf() must also reject byte-level BPE GGUFs */
    TriPiGguf *g_bpe = tripi_gguf_open(path);
    CHECK(g_bpe != NULL, "open raw gpt2 GGUF for vocab gate check");
    if (g_bpe) {
        err[0] = '\0';
        TriPiBertVocab *bad_v = tripi_bert_vocab_from_gguf(g_bpe, TRIPI_BERT_TOK_UNIGRAM, false, err, sizeof(err));
        CHECK(bad_v == NULL && strstr(err, "gpt2") != NULL,
              "tripi_bert_vocab_from_gguf must reject gpt2 GGUF (err=%s)", err);
        if (bad_v) tripi_bert_vocab_destroy(bad_v);
        tripi_gguf_close(g_bpe);
    }
    unlink(path);

    /* 2. RoBERTa GGUF with tokenizer.ggml.model="bpe" MUST be rejected cleanly */
    snprintf(path, sizeof(path), "/tmp/tripi_v7_roberta_bpe_%d.gguf", (int)getpid());
    write_synth_encoder_gguf_file(path, "roberta", "bpe", false, &rcfg, &sm_r);
    err[0] = '\0';
    enc = tripi_bert_enc_open_gguf(path, err, sizeof(err));
    CHECK(enc == NULL && strstr(err, "bpe") != NULL,
          "roberta tokenizer.ggml.model=bpe must be rejected (err=%s)", err);
    if (enc) tripi_bert_enc_destroy(enc);
    unlink(path);

    /* 3. RoBERTa GGUF with BPE tokenizer.ggml.merges (even without tokenizer.ggml.model) MUST be rejected */
    snprintf(path, sizeof(path), "/tmp/tripi_v7_roberta_merges_%d.gguf", (int)getpid());
    write_synth_encoder_gguf_file(path, "roberta", NULL, true, &rcfg, &sm_r);
    err[0] = '\0';
    enc = tripi_bert_enc_open_gguf(path, err, sizeof(err));
    CHECK(enc == NULL && strstr(err, "merges") != NULL,
          "roberta with tokenizer.ggml.merges must be rejected (err=%s)", err);
    if (enc) tripi_bert_enc_destroy(enc);
    unlink(path);

    /* 4. xlm-roberta GGUF with tokenizer.ggml.model="spm" (Unigram) MUST open & pass forward parity */
    snprintf(path, sizeof(path), "/tmp/tripi_v7_xlmr_spm_%d.gguf", (int)getpid());
    write_synth_encoder_gguf_file(path, "xlm-roberta", "spm", false, &rcfg, &sm_r);
    err[0] = '\0';
    enc = tripi_bert_enc_open_gguf(path, err, sizeof(err));
    CHECK(enc != NULL && tripi_bert_enc_vocab(enc) != NULL,
          "xlm-roberta spm must open cleanly (err=%s)", err);
    if (enc) {
        const TriPiBertConfig *ocfg = tripi_bert_enc_config(enc);
        CHECK(ocfg->arch == TRIPI_BERT_ARCH_XLM_ROBERTA &&
              ocfg->tok_kind == TRIPI_BERT_TOK_UNIGRAM,
              "xlm-roberta spm must preserve UNIGRAM tok_kind");
        TriPiBertPreparedSeq seq;
        CHECK(tripi_bert_tokenize_and_prepare(ocfg, tripi_bert_enc_vocab(enc),
                                              "hello tripi!", 12u, NULL, 0u, 16, 8, &seq,
                                              err, sizeof(err)) == TRIPI_BERT_OK,
              "xlm-roberta spm tokenize_and_prepare failed: %s", err);
        float got[16];
        double ref[16];
        CHECK(tripi_bert_enc_forward(enc, &seq, TRIPI_BERT_POOL_CLS, true, NULL, NULL, got,
                                     err, sizeof(err)) == TRIPI_BERT_OK,
              "xlm-roberta spm forward failed: %s", err);
        ref_bert_forward_f64(&sm_r, &seq, TRIPI_BERT_POOL_CLS, true, NULL, ref);
        CHECK(vec_cosine_f32_f64(got, ref, 16u) > 0.999999,
              "xlm-roberta spm forward parity failed");
        tripi_bert_prepared_free(&seq);
        tripi_bert_enc_destroy(enc);
    }
    unlink(path);

    /* 5. xlm-roberta GGUF with llama.cpp SentencePiece Unigram model="t5" MUST also open cleanly */
    snprintf(path, sizeof(path), "/tmp/tripi_v7_xlmr_t5_%d.gguf", (int)getpid());
    write_synth_encoder_gguf_file(path, "xlm-roberta", "t5", false, &rcfg, &sm_r);
    err[0] = '\0';
    enc = tripi_bert_enc_open_gguf(path, err, sizeof(err));
    CHECK(enc != NULL && tripi_bert_enc_config(enc)->tok_kind == TRIPI_BERT_TOK_UNIGRAM,
          "xlm-roberta t5 unigram must open cleanly (err=%s)", err);
    if (enc) tripi_bert_enc_destroy(enc);
    unlink(path);

    /* 6. BERT GGUF with explicit tokenizer.ggml.model="bert" MUST preserve WordPiece */
    TriPiBertConfig bcfg;
    tripi_bert_config_init(&bcfg, TRIPI_BERT_ARCH_BERT);
    bcfg.n_layers = 1; bcfg.hidden_dim = 16; bcfg.n_heads = 2; bcfg.ffn_dim = 32;
    bcfg.vocab_size = 12; bcfg.max_position_embeddings = 16; bcfg.type_vocab_size = 2;
    bcfg.pad_id = 0; bcfg.unk_id = 1; bcfg.cls_id = 2; bcfg.sep_id = 3; bcfg.pos_offset = 0;
    SynthBertModel sm_b;
    synth_model_init(&sm_b, &bcfg, 7002u);

    snprintf(path, sizeof(path), "/tmp/tripi_v7_bert_wp_%d.gguf", (int)getpid());
    write_synth_encoder_gguf_file(path, "bert", "bert", false, &bcfg, &sm_b);
    err[0] = '\0';
    enc = tripi_bert_enc_open_gguf(path, err, sizeof(err));
    CHECK(enc != NULL && tripi_bert_enc_vocab(enc) != NULL &&
          tripi_bert_enc_config(enc)->tok_kind == TRIPI_BERT_TOK_WORDPIECE,
          "bert tokenizer.ggml.model=bert must open with WordPiece (err=%s)", err);
    if (enc) tripi_bert_enc_destroy(enc);
    unlink(path);

    synth_model_free(&sm_b);
    synth_model_free(&sm_r);
}

/* ============================================================================
 * 6. Parallel Row-Split (n_threads > 1) & Larger-Dim F32/F16/Q8_0 Parity Test
 * ============================================================================ */
static void test_parallel_threads_and_large_dim_parity(void) {
    char err[256] = {0};

    TriPiBertConfig cfg;
    tripi_bert_config_init(&cfg, TRIPI_BERT_ARCH_BERT);
    cfg.n_layers = 2; cfg.hidden_dim = 128; cfg.n_heads = 4; cfg.ffn_dim = 256;
    cfg.vocab_size = 64; cfg.max_position_embeddings = 32;
    cfg.pad_id = 0; cfg.unk_id = 1; cfg.cls_id = 2; cfg.sep_id = 3;

    /* Invalid n_threads rejected */
    cfg.n_threads = -1;
    CHECK(tripi_bert_validate_config(&cfg, err, sizeof(err)) == TRIPI_BERT_ERR_INVALID_CONFIG,
          "negative n_threads must be rejected");
    cfg.n_threads = 65;
    CHECK(tripi_bert_validate_config(&cfg, err, sizeof(err)) == TRIPI_BERT_ERR_INVALID_CONFIG,
          "n_threads > 64 must be rejected");
    cfg.n_threads = 1;
    CHECK(tripi_bert_validate_config(&cfg, err, sizeof(err)) == TRIPI_BERT_OK,
          "valid n_threads=1 accepted");

    SynthBertModel sm;
    synth_model_init(&sm, &cfg, 4242u);

    const int32_t tids[5] = { 7, 14, 23, 35, 48 };
    TriPiBertPreparedSeq seq;
    CHECK(tripi_bert_prepare_tokens(&cfg, tids, 5, NULL, 0, 16, 10, &seq, err, sizeof(err)) == TRIPI_BERT_OK,
          "prepare large-dim seq");

    /* F32: n_threads=1 vs n_threads=4 exact parity (cos >= 0.999999) */
    TriPiBertEncoder *e1 = tripi_bert_enc_create(&cfg, &sm.w, err, sizeof(err));
    CHECK(e1 != NULL, "create large F32 encoder (nt=1): %s", err);
    TriPiBertConfig cfg4 = cfg;
    cfg4.n_threads = 4;
    TriPiBertEncoder *e4 = tripi_bert_enc_create(&cfg4, &sm.w, err, sizeof(err));
    CHECK(e4 != NULL, "create large F32 encoder (nt=4): %s", err);

    float p1[128], p4[128];
    double ref_p[128];
    CHECK(tripi_bert_enc_forward(e1, &seq, TRIPI_BERT_POOL_MEAN, true, NULL, NULL, p1, err, sizeof(err)) == TRIPI_BERT_OK,
          "large F32 forward nt=1");
    CHECK(tripi_bert_enc_forward(e4, &seq, TRIPI_BERT_POOL_MEAN, true, NULL, NULL, p4, err, sizeof(err)) == TRIPI_BERT_OK,
          "large F32 forward nt=4");
    ref_bert_forward_f64(&sm, &seq, TRIPI_BERT_POOL_MEAN, true, NULL, ref_p);
    double cos_f32_1 = vec_cosine_f32_f64(p1, ref_p, 128u);
    double cos_f32_4 = vec_cosine_f32_f64(p4, ref_p, 128u);
    double max_1v4 = 0.0;
    for (int i = 0; i < 128; i++) {
        double df = fabs((double)p1[i] - (double)p4[i]);
        if (df > max_1v4) max_1v4 = df;
    }
    CHECK(cos_f32_1 >= 0.99999 && cos_f32_4 >= 0.99999 && max_1v4 < 1e-6,
          "large F32 nt=1 vs nt=4 parity failed (cos1=%.8f cos4=%.8f diff=%.3e)",
          cos_f32_1, cos_f32_4, max_1v4);

    /* Dynamic thread reconfiguration + caps.neon_simd check */
    CHECK(tripi_bert_enc_set_threads(e1, 4) == 0, "set_threads(4) succeeded");
    CHECK(tripi_bert_enc_set_threads(e1, -1) != 0, "set_threads(-1) rejected");
    CHECK(tripi_bert_enc_effective_threads(e1) >= 1, "effective_threads >= 1");
    TriPiBertCaps caps;
    tripi_bert_enc_caps(e1, &caps);
#if defined(__aarch64__) && defined(__ARM_NEON)
    CHECK(caps.neon_simd == true, "caps.neon_simd must be true on AArch64 NEON");
#else
    CHECK(caps.neon_simd == false, "caps.neon_simd must be false on scalar host");
#endif

    /* F16 & Q8_0 at H=128, FF=256 with n_threads=4 vs n_threads=1 */
    TriPiBertConfig f16_cfg = cfg;
    f16_cfg.weight_dtype = TRIPI_BERT_DTYPE_F16;
    TriPiBertWeights w16 = sm.w;
    TriPiBertLayerWeights l16[2];
    uint16_t *te16 = (uint16_t *)malloc(tripi_bert_matrix_nbytes(64, 128, TRIPI_BERT_DTYPE_F16));
    uint16_t *pe16 = (uint16_t *)malloc(tripi_bert_matrix_nbytes(32, 128, TRIPI_BERT_DTYPE_F16));
    uint16_t *ty16 = (uint16_t *)malloc(tripi_bert_matrix_nbytes(2,  128, TRIPI_BERT_DTYPE_F16));
    tripi_bert_pack_f16_matrix(sm.tok_embd, 64, 128, te16);
    tripi_bert_pack_f16_matrix(sm.pos_embd, 32, 128, pe16);
    tripi_bert_pack_f16_matrix(sm.typ_embd, 2,  128, ty16);
    w16.token_embd = (TriPiBertMatrix){ te16, tripi_bert_matrix_nbytes(64, 128, TRIPI_BERT_DTYPE_F16), 64, 128, TRIPI_BERT_DTYPE_F16 };
    w16.pos_embd   = (TriPiBertMatrix){ pe16, tripi_bert_matrix_nbytes(32, 128, TRIPI_BERT_DTYPE_F16), 32, 128, TRIPI_BERT_DTYPE_F16 };
    w16.type_embd  = (TriPiBertMatrix){ ty16, tripi_bert_matrix_nbytes(2,  128, TRIPI_BERT_DTYPE_F16),  2, 128, TRIPI_BERT_DTYPE_F16 };

    uint16_t *l16_bufs[2][6];
    uint8_t  *lq8_bufs[2][6];
    TriPiBertConfig q8_cfg = cfg;
    q8_cfg.weight_dtype = TRIPI_BERT_DTYPE_Q8_0;
    TriPiBertWeights wq8 = sm.w;
    TriPiBertLayerWeights lq8[2];
    uint8_t *teq8 = (uint8_t *)malloc(tripi_bert_matrix_nbytes(64, 128, TRIPI_BERT_DTYPE_Q8_0));
    uint8_t *peq8 = (uint8_t *)malloc(tripi_bert_matrix_nbytes(32, 128, TRIPI_BERT_DTYPE_Q8_0));
    uint8_t *tyq8 = (uint8_t *)malloc(tripi_bert_matrix_nbytes(2,  128, TRIPI_BERT_DTYPE_Q8_0));
    tripi_bert_pack_q8_0_matrix(sm.tok_embd, 64, 128, teq8);
    tripi_bert_pack_q8_0_matrix(sm.pos_embd, 32, 128, peq8);
    tripi_bert_pack_q8_0_matrix(sm.typ_embd, 2,  128, tyq8);
    wq8.token_embd = (TriPiBertMatrix){ teq8, tripi_bert_matrix_nbytes(64, 128, TRIPI_BERT_DTYPE_Q8_0), 64, 128, TRIPI_BERT_DTYPE_Q8_0 };
    wq8.pos_embd   = (TriPiBertMatrix){ peq8, tripi_bert_matrix_nbytes(32, 128, TRIPI_BERT_DTYPE_Q8_0), 32, 128, TRIPI_BERT_DTYPE_Q8_0 };
    wq8.type_embd  = (TriPiBertMatrix){ tyq8, tripi_bert_matrix_nbytes(2,  128, TRIPI_BERT_DTYPE_Q8_0),  2, 128, TRIPI_BERT_DTYPE_Q8_0 };

    for (int l = 0; l < 2; l++) {
        l16[l] = sm.layers[l];
        lq8[l] = sm.layers[l];
        const float *srcs[6] = { sm.lbufs[l].wq, sm.lbufs[l].wk, sm.lbufs[l].wv, sm.lbufs[l].wo, sm.lbufs[l].w_up, sm.lbufs[l].w_down };
        int32_t rs[6] = { 128, 128, 128, 128, 256, 128 }, cs[6] = { 128, 128, 128, 128, 128, 256 };
        TriPiBertMatrix *d16[6] = { &l16[l].wq, &l16[l].wk, &l16[l].wv, &l16[l].wo, &l16[l].w_up, &l16[l].w_down };
        TriPiBertMatrix *dq8[6] = { &lq8[l].wq, &lq8[l].wk, &lq8[l].wv, &lq8[l].wo, &lq8[l].w_up, &lq8[l].w_down };
        for (int k = 0; k < 6; k++) {
            size_t nb16 = tripi_bert_matrix_nbytes(rs[k], cs[k], TRIPI_BERT_DTYPE_F16);
            l16_bufs[l][k] = (uint16_t *)malloc(nb16);
            tripi_bert_pack_f16_matrix(srcs[k], rs[k], cs[k], l16_bufs[l][k]);
            *d16[k] = (TriPiBertMatrix){ l16_bufs[l][k], nb16, rs[k], cs[k], TRIPI_BERT_DTYPE_F16 };

            size_t nbq8 = tripi_bert_matrix_nbytes(rs[k], cs[k], TRIPI_BERT_DTYPE_Q8_0);
            lq8_bufs[l][k] = (uint8_t *)malloc(nbq8);
            tripi_bert_pack_q8_0_matrix(srcs[k], rs[k], cs[k], lq8_bufs[l][k]);
            *dq8[k] = (TriPiBertMatrix){ lq8_bufs[l][k], nbq8, rs[k], cs[k], TRIPI_BERT_DTYPE_Q8_0 };
        }
    }
    w16.layers = l16;
    wq8.layers = lq8;

    TriPiBertConfig f16_cfg4 = f16_cfg; f16_cfg4.n_threads = 4;
    TriPiBertConfig q8_cfg4  = q8_cfg;  q8_cfg4.n_threads  = 4;
    TriPiBertEncoder *ef16_1 = tripi_bert_enc_create(&f16_cfg,  &w16, err, sizeof(err));
    TriPiBertEncoder *ef16_4 = tripi_bert_enc_create(&f16_cfg4, &w16, err, sizeof(err));
    TriPiBertEncoder *eq8_1  = tripi_bert_enc_create(&q8_cfg,   &wq8, err, sizeof(err));
    TriPiBertEncoder *eq8_4  = tripi_bert_enc_create(&q8_cfg4,  &wq8, err, sizeof(err));
    CHECK(ef16_1 && ef16_4 && eq8_1 && eq8_4, "create large F16/Q8_0 encoders");

    float f16_1[128], f16_4[128], q8_1[128], q8_4[128];
    CHECK(tripi_bert_enc_forward(ef16_1, &seq, TRIPI_BERT_POOL_MEAN, true, NULL, NULL, f16_1, err, sizeof(err)) == TRIPI_BERT_OK, "F16 nt=1");
    CHECK(tripi_bert_enc_forward(ef16_4, &seq, TRIPI_BERT_POOL_MEAN, true, NULL, NULL, f16_4, err, sizeof(err)) == TRIPI_BERT_OK, "F16 nt=4");
    CHECK(tripi_bert_enc_forward(eq8_1,  &seq, TRIPI_BERT_POOL_MEAN, true, NULL, NULL, q8_1,  err, sizeof(err)) == TRIPI_BERT_OK, "Q8_0 nt=1");
    CHECK(tripi_bert_enc_forward(eq8_4,  &seq, TRIPI_BERT_POOL_MEAN, true, NULL, NULL, q8_4,  err, sizeof(err)) == TRIPI_BERT_OK, "Q8_0 nt=4");

    double f16_1d[128], q8_1d[128];
    for (int i = 0; i < 128; i++) { f16_1d[i] = (double)f16_1[i]; q8_1d[i] = (double)q8_1[i]; }
    CHECK(vec_cosine_f32_f64(f16_4, f16_1d, 128u) >= 0.999999, "F16 nt=4 vs nt=1 parity");
    CHECK(vec_cosine_f32_f64(q8_4,  q8_1d,  128u) >= 0.999999, "Q8_0 nt=4 vs nt=1 parity");
    CHECK(vec_cosine_f32_f64(f16_4, ref_p,  128u) >= 0.99999,  "F16 vs F64 ref cos >= 0.99999");
    CHECK(vec_cosine_f32_f64(q8_4,  ref_p,  128u) >= 0.999,    "Q8_0 vs F64 ref cos >= 0.999");

    tripi_bert_enc_destroy(eq8_4);
    tripi_bert_enc_destroy(eq8_1);
    tripi_bert_enc_destroy(ef16_4);
    tripi_bert_enc_destroy(ef16_1);
    tripi_bert_enc_destroy(e4);
    tripi_bert_enc_destroy(e1);
    for (int l = 0; l < 2; l++) {
        for (int k = 0; k < 6; k++) { free(l16_bufs[l][k]); free(lq8_bufs[l][k]); }
    }
    free(te16); free(pe16); free(ty16);
    free(teq8); free(peq8); free(tyq8);
    tripi_bert_prepared_free(&seq);
    synth_model_free(&sm);
}

int main(void) {
    run_family_parity_suite(TRIPI_BERT_ARCH_BERT, TRIPI_BERT_GELU_EXACT, 101u);
    run_family_parity_suite(TRIPI_BERT_ARCH_XLM_ROBERTA, TRIPI_BERT_GELU_TANH, 202u);
    test_wordpiece_and_unigram_tokenizers();
    test_f16_q8_parity_and_caps();
    test_concurrent_forward_tsan();
    test_bert_open_gguf_roundtrip();
    test_bert_gguf_tokenizer_model_gate();
    test_parallel_threads_and_large_dim_parity();

    int p = atomic_load(&g_pass);
    int f = atomic_load(&g_fail);
    printf("test_bert_encoder_unit: %d passed, %d failed\n", p, f);
    return (f == 0) ? 0 : 1;
}
