/*
 * test_glimmer.c - Unit & numerical parity tests for Muse-Glimmer-1.5 architecture
 *                  (unit-weight embd RMSNorm, 3:1 SWA+RoPE / Full+NoPE, gated
 *                   attention, sandwich post-norms with post_norm_eps=1e-8,
 *                   logit_scale + tanh softcap, aux capture, batch verify, and
 *                   NPU dense post-FFN norm merge).
 */
#define _GNU_SOURCE

#include "test_harness.h"
#include "../csrc/tripi_v2.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Deterministic xorshift32 PRNG */
static uint32_t gl_rng_next(uint32_t *st) {
    uint32_t x = *st;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *st = x;
    return x;
}

static float gl_rng_f32(uint32_t *st, float scale) {
    uint32_t u = gl_rng_next(st);
    float v = ((float)(u & 0xFFFFu) / 32768.0f) - 1.0f;
    return v * scale;
}

static uint16_t gl_f32_to_f16(float f) {
    uint32_t x;
    memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t  exp  = (int32_t)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = (x >> 13) & 0x03FFu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | mant);
}

static float gl_f16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) f = sign;
        else {
            float v = ldexpf((float)mant, -24);
            return sign ? -v : v;
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out;
    memcpy(&out, &f, 4);
    return out;
}

/* Pack float [N, K] (K % 32 == 0) to Q8_0 (34 bytes per 32 elements) AND write exact dequantized f32 */
static uint8_t *gl_make_q8_0(uint32_t *st, int N, int K, float scale, float **out_f32) {
    int nb = K / 32;
    size_t nbytes = (size_t)N * (size_t)nb * 34u;
    uint8_t *q = (uint8_t *)calloc(1, nbytes);
    float *f = (float *)calloc((size_t)N * (size_t)K, sizeof(float));
    if (!q || !f) { free(q); free(f); return NULL; }
    for (int r = 0; r < N; r++) {
        for (int b = 0; b < nb; b++) {
            float vals[32];
            float amax = 0.0f;
            for (int j = 0; j < 32; j++) {
                vals[j] = gl_rng_f32(st, scale);
                float a = fabsf(vals[j]);
                if (a > amax) amax = a;
            }
            float d = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
            uint16_t dh = gl_f32_to_f16(d);
            float df = gl_f16_to_f32(dh);
            float inv_d = (df > 0.0f) ? (1.0f / df) : 0.0f;
            uint8_t *blk = q + ((size_t)r * (size_t)nb + (size_t)b) * 34u;
            memcpy(blk, &dh, 2);
            int8_t *qs = (int8_t *)(blk + 2);
            for (int j = 0; j < 32; j++) {
                int v = (int)lrintf(vals[j] * inv_d);
                if (v > 127) v = 127;
                if (v < -127) v = -127;
                qs[j] = (int8_t)v;
                f[(size_t)r * (size_t)K + (size_t)b * 32u + (size_t)j] = (float)v * df;
            }
        }
    }
    *out_f32 = f;
    return q;
}

static float *gl_make_norm(uint32_t *st, int n) {
    float *w = (float *)malloc((size_t)n * sizeof(float));
    if (!w) return NULL;
    for (int i = 0; i < n; i++) w[i] = 1.0f + gl_rng_f32(st, 0.25f);
    return w;
}

static void ref_rmsnorm(const double *x, const float *w, int n, double eps, double *out) {
    double ss = 0.0;
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    double inv = 1.0 / sqrt(ss / (double)n + eps);
    for (int i = 0; i < n; i++) out[i] = x[i] * inv * (w ? (double)w[i] : 1.0);
}

static void ref_matvec(const float *w, int N, int K, const double *x, double *y) {
    for (int r = 0; r < N; r++) {
        double acc = 0.0;
        const float *wr = w + (size_t)r * (size_t)K;
        for (int c = 0; c < K; c++) acc += (double)wr[c] * x[c];
        y[r] = acc;
    }
}

static void ref_rope_norm(double *x, int n_heads, int HD, int pos, double theta) {
    int half = HD / 2;
    for (int h = 0; h < n_heads; h++) {
        double *xh = x + (size_t)h * (size_t)HD;
        for (int i = 0; i < half; i++) {
            double ang = (double)pos / pow(theta, (double)(2 * i) / (double)HD);
            double c = cos(ang), s = sin(ang);
            double x0 = xh[2 * i], x1 = xh[2 * i + 1];
            xh[2 * i]     = x0 * c - x1 * s;
            xh[2 * i + 1] = x0 * s + x1 * c;
        }
    }
}

int test_glimmer_math_parity(void) {
    const int nl = 4, H = 128, FF = 256, NH = 4, NKV = 2, HD = 32, V = 64, tmax = 32;
    const int q_dim = NH * HD, kv_dim = NKV * HD;
    const int swa_win = 4;
    const float eps = 1e-5f;
    const float post_eps = 1e-8f;
    const float theta = 500000.0f;
    const float logit_scale = 0.19611613513818404f;
    const float softcap = 20.0f;

    uint32_t rng = 0x160C0DE1u;
    float *emb_f = NULL, *out_f = NULL;
    uint8_t *emb_q = gl_make_q8_0(&rng, V, H, 0.5f, &emb_f);
    uint8_t *out_q = gl_make_q8_0(&rng, V, H, 0.5f, &out_f);
    float *out_norm = gl_make_norm(&rng, H);
    EXPECT(emb_q && out_q && out_norm, "alloc global weights");

    TriPiMoeLayer layers[4];
    memset(layers, 0, sizeof(layers));
    float *wq_f[4], *wk_f[4], *wv_f[4], *wo_f[4], *wg_f[4], *wfg_f[4], *wfu_f[4], *wfd_f[4];
    uint8_t *wq_q[4], *wk_q[4], *wv_q[4], *wo_q[4], *wg_q[4], *wfg_q[4], *wfu_q[4], *wfd_q[4];
    float *an[4], *fn[4], *pan[4], *pfn[4], *qn[4], *kn[4];

    for (int l = 0; l < nl; l++) {
        an[l]  = gl_make_norm(&rng, H);
        fn[l]  = gl_make_norm(&rng, H);
        pan[l] = gl_make_norm(&rng, H);
        pfn[l] = gl_make_norm(&rng, H);
        qn[l]  = gl_make_norm(&rng, HD);
        kn[l]  = gl_make_norm(&rng, HD);
        wq_q[l]  = gl_make_q8_0(&rng, q_dim,  H,     0.25f, &wq_f[l]);
        wk_q[l]  = gl_make_q8_0(&rng, kv_dim, H,     0.25f, &wk_f[l]);
        wv_q[l]  = gl_make_q8_0(&rng, kv_dim, H,     0.25f, &wv_f[l]);
        wo_q[l]  = gl_make_q8_0(&rng, H,      q_dim, 0.25f, &wo_f[l]);
        wg_q[l]  = gl_make_q8_0(&rng, q_dim,  H,     0.25f, &wg_f[l]);
        wfg_q[l] = gl_make_q8_0(&rng, FF,     H,     0.20f, &wfg_f[l]);
        wfu_q[l] = gl_make_q8_0(&rng, FF,     H,     0.20f, &wfu_f[l]);
        wfd_q[l] = gl_make_q8_0(&rng, H,      FF,    0.20f, &wfd_f[l]);

        layers[l].attn_norm      = an[l];
        layers[l].ffn_norm       = fn[l];
        layers[l].post_attn_norm = pan[l];
        layers[l].post_ffw_norm  = pfn[l];
        layers[l].q_norm         = qn[l];
        layers[l].k_norm         = kn[l];
        layers[l].wq = wq_q[l]; layers[l].tq = 8;
        layers[l].wk = wk_q[l]; layers[l].tk = 8;
        layers[l].wv = wv_q[l]; layers[l].tv = 8;
        layers[l].wo = wo_q[l]; layers[l].to = 8;
        layers[l].wattn_gate = wg_q[l]; layers[l].tattn_gate = 8;
        layers[l].is_dense_ffn = 1;
        layers[l].ff_exp = FF;
        layers[l].wgate_exps = wfg_q[l]; layers[l].tgate = 8;
        layers[l].wup_exps   = wfu_q[l]; layers[l].tup   = 8;
        layers[l].wdown_exps = wfd_q[l]; layers[l].tdown = 8;
        /* 3:1 repeating pattern: layers 0,1,2 SWA+RoPE; layer 3 Full+NoPE */
        layers[l].is_swa   = (l % 4 != 3) ? 1 : 0;
        layers[l].use_rope = layers[l].is_swa;
    }

    TriPiMoeSpec sp;
    memset(&sp, 0, sizeof(sp));
    sp.nl = nl; sp.H = H; sp.NH = NH; sp.NKV = NKV; sp.HD = HD;
    sp.NE = 0; sp.TOPK = 0; sp.FF = FF; sp.vocab = V; sp.tmax = tmax;
    sp.rope_type = 0; /* NORM interleaved */
    sp.attn_q_gated = 2; /* separate [NH*HD, H] attn_gate */
    sp.swa_window = swa_win;
    sp.eps = eps;
    sp.rope_theta = theta;
    sp.rope_theta_swa = theta;
    sp.tok_embd = emb_q; sp.tok_embd_type = 8;
    sp.out_norm = out_norm;
    sp.output_w = out_q; sp.output_type = 8;
    sp.layers = layers;
    sp.embd_rms_norm = 1;
    sp.post_norm_eps = post_eps;
    sp.logit_scale = logit_scale;
    sp.final_logit_softcapping = softcap;

    tripi_v2_init_pool(4, NULL);
    tripi_v2_moe_set_next_kv_config(0 /* F16 */, 0, 0);
    EXPECT(tripi_v2_moe_init(&sp) == 0, "tripi_v2_moe_init failed");

    const int32_t seq[6] = { 3, 17, 5, 42, 11, 29 };
    const int n_seq = 6;

    /* Double-precision reference forward pass */
    double ref_k[4][6][64], ref_v[4][6][64];
    double ref_aux1[6][128], ref_aux3[6][128];
    double ref_logits[6][64];
    int32_t ref_argmax[6];

    for (int t = 0; t < n_seq; t++) {
        double x[128], h[128], q[128], k[64], v[64], gate[128], aout[128], o[128], fg[256], fu[256];
        for (int i = 0; i < H; i++) x[i] = (double)emb_f[(size_t)seq[t] * (size_t)H + (size_t)i];
        ref_rmsnorm(x, NULL, H, eps, x); /* embd_rms_norm */

        for (int l = 0; l < nl; l++) {
            if (l == 1) memcpy(ref_aux1[t], x, sizeof(x));
            if (l == 3) memcpy(ref_aux3[t], x, sizeof(x));
            ref_rmsnorm(x, an[l], H, eps, h);
            ref_matvec(wq_f[l], q_dim, H, h, q);
            ref_matvec(wk_f[l], kv_dim, H, h, k);
            ref_matvec(wv_f[l], kv_dim, H, h, v);
            ref_matvec(wg_f[l], q_dim, H, h, gate);
            for (int hh = 0; hh < NH; hh++)  ref_rmsnorm(q + hh * HD, qn[l], HD, eps, q + hh * HD);
            for (int hh = 0; hh < NKV; hh++) ref_rmsnorm(k + hh * HD, kn[l], HD, eps, k + hh * HD);
            if (layers[l].use_rope) {
                ref_rope_norm(q, NH,  HD, t, theta);
                ref_rope_norm(k, NKV, HD, t, theta);
            }
            memcpy(ref_k[l][t], k, (size_t)kv_dim * sizeof(double));
            memcpy(ref_v[l][t], v, (size_t)kv_dim * sizeof(double));

            int s0 = 0;
            if (layers[l].is_swa && t >= swa_win) s0 = t - swa_win + 1;
            double scale = 1.0 / sqrt((double)HD);
            for (int hh = 0; hh < NH; hh++) {
                int kvh = hh / (NH / NKV);
                double scores[6];
                double smax = -1e30;
                for (int s = s0; s <= t; s++) {
                    double dot = 0.0;
                    for (int d = 0; d < HD; d++) dot += q[hh * HD + d] * ref_k[l][s][kvh * HD + d];
                    scores[s] = dot * scale;
                    if (scores[s] > smax) smax = scores[s];
                }
                double sum = 0.0;
                for (int s = s0; s <= t; s++) { scores[s] = exp(scores[s] - smax); sum += scores[s]; }
                for (int d = 0; d < HD; d++) {
                    double acc = 0.0;
                    for (int s = s0; s <= t; s++) acc += (scores[s] / sum) * ref_v[l][s][kvh * HD + d];
                    double sig = 1.0 / (1.0 + exp(-gate[hh * HD + d]));
                    aout[hh * HD + d] = acc * sig;
                }
            }
            ref_matvec(wo_f[l], H, q_dim, aout, o);
            ref_rmsnorm(o, pan[l], H, post_eps, o);
            for (int i = 0; i < H; i++) x[i] += o[i];

            ref_rmsnorm(x, fn[l], H, eps, h);
            ref_matvec(wfg_f[l], FF, H, h, fg);
            ref_matvec(wfu_f[l], FF, H, h, fu);
            for (int i = 0; i < FF; i++) fg[i] = (fg[i] / (1.0 + exp(-fg[i]))) * fu[i];
            ref_matvec(wfd_f[l], H, FF, fg, o);
            ref_rmsnorm(o, pfn[l], H, post_eps, o);
            for (int i = 0; i < H; i++) x[i] += o[i];
        }

        ref_rmsnorm(x, out_norm, H, eps, h);
        ref_matvec(out_f, V, H, h, ref_logits[t]);
        int best_i = 0;
        double best_v = -1e30;
        for (int i = 0; i < V; i++) {
            double lv = ref_logits[t][i] * (double)logit_scale;
            lv = (double)softcap * tanh(lv / (double)softcap);
            ref_logits[t][i] = lv;
            if (lv > best_v) { best_v = lv; best_i = i; }
        }
        ref_argmax[t] = best_i;
    }

    /* 1. Prefill + aux capture + logits parity */
    const int32_t aux_ids[2] = { 1, 3 };
    tripi_v2_moe_set_aux_layers(aux_ids, 2);
    float h_pf[128], logits_pf[64], aux_out[6 * 2 * 128];
    int32_t pf_tok = tripi_v2_moe_prefill(seq, n_seq, 0, h_pf, 1);
    tripi_v2_moe_logits(h_pf, logits_pf);
    int n_aux_got = tripi_v2_moe_get_aux(aux_out, n_seq);
    EXPECT(n_aux_got == n_seq, "aux capture count mismatch: %d", n_aux_got);

    float max_logit_err = 0.0f;
    for (int i = 0; i < V; i++) {
        float e = fabsf(logits_pf[i] - (float)ref_logits[n_seq - 1][i]);
        if (e > max_logit_err) max_logit_err = e;
    }
    EXPECT(max_logit_err < 0.10f, "prefill logit max_err=%.6f", max_logit_err);
    EXPECT(pf_tok == ref_argmax[n_seq - 1], "prefill argmax %d != ref %d", pf_tok, ref_argmax[n_seq - 1]);

    float max_aux_err = 0.0f;
    for (int t = 0; t < n_seq; t++) {
        for (int i = 0; i < H; i++) {
            float e1 = fabsf(aux_out[((size_t)t * 2u + 0u) * (size_t)H + (size_t)i] - (float)ref_aux1[t][i]);
            float e3 = fabsf(aux_out[((size_t)t * 2u + 1u) * (size_t)H + (size_t)i] - (float)ref_aux3[t][i]);
            if (e1 > max_aux_err) max_aux_err = e1;
            if (e3 > max_aux_err) max_aux_err = e3;
        }
    }
    EXPECT(max_aux_err < 0.25f, "aux hidden max_err=%.6f", max_aux_err);

    /* 2. Step-by-step decode parity */
    tripi_v2_moe_reset_kv();
    float h_step[128], logits_step[64];
    for (int t = 0; t < n_seq; t++) {
        int32_t st_tok = tripi_v2_moe_step(seq[t], t, h_step, 0, 0, NULL);
        EXPECT(st_tok == ref_argmax[t], "step t=%d argmax %d != ref %d", t, st_tok, ref_argmax[t]);
    }
    tripi_v2_moe_logits(h_step, logits_step);
    float max_pf_step_err = 0.0f;
    for (int i = 0; i < V; i++) {
        float e = fabsf(logits_step[i] - logits_pf[i]);
        if (e > max_pf_step_err) max_pf_step_err = e;
    }
    EXPECT(max_pf_step_err < 1.5e-2f, "prefill vs step logit max_err=%.6f", max_pf_step_err);

    /* 3. Speculative batch verify parity */
    tripi_v2_moe_reset_kv();
    (void)tripi_v2_moe_prefill(seq, 2, 0, NULL, 0);
    int32_t ver_ids[4] = { -1, -1, -1, -1 };
    tripi_v2_moe_verify_batch(seq + 2, 4, 2, ver_ids, NULL);
    for (int i = 0; i < 4; i++) {
        EXPECT(ver_ids[i] == ref_argmax[2 + i], "verify_batch[%d]=%d != ref=%d", i, ver_ids[i], ref_argmax[2 + i]);
    }

    tripi_v2_moe_free();
    free(emb_q); free(emb_f); free(out_q); free(out_f); free(out_norm);
    for (int l = 0; l < nl; l++) {
        free(an[l]); free(fn[l]); free(pan[l]); free(pfn[l]); free(qn[l]); free(kn[l]);
        free(wq_q[l]); free(wq_f[l]); free(wk_q[l]); free(wk_f[l]);
        free(wv_q[l]); free(wv_f[l]); free(wo_q[l]); free(wo_f[l]);
        free(wg_q[l]); free(wg_f[l]); free(wfg_q[l]); free(wfg_f[l]);
        free(wfu_q[l]); free(wfu_f[l]); free(wfd_q[l]); free(wfd_f[l]);
    }
    return 0;
}
