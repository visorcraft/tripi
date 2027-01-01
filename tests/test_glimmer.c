/*
 * test_glimmer.c - Unit & numerical parity tests for Muse-Glimmer-1.5 architecture
 *                  (unit-weight embd RMSNorm, 3:1 SWA+RoPE / Full+NoPE, gated
 *                   attention, sandwich post-norms with post_norm_eps=1e-8,
 *                   logit_scale + tanh softcap, aux capture, batch verify, and
 *                   NPU dense post-FFN norm merge).
 */
#define _GNU_SOURCE

#include "test_harness.h"
#include "../csrc/tripi_v4_families.h"
#include "../csrc/tripi_mkkv.h"
#include "../csrc/tripi_vision.h"
#include "../csrc/tripi_mm.h"
#include "../csrc/tripi_paths.h"

#include <dlfcn.h>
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

    TriPiV4MoeLayer layers[4];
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

    TriPiV4MoeSpec sp;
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

    TriPiRuntimeConfig rcfg;
    memset(&rcfg, 0, sizeof(rcfg));
    rcfg.abi_version  = TRIPI_V4_ABI_VERSION;
    rcfg.struct_size  = sizeof(rcfg);
    rcfg.worker_count = 4;
    for (int i = 0; i < TRIPI_V4_MAX_THREADS; i++) rcfg.cpu_ids[i] = -1;
    TriPiRuntime *rt = NULL;
    EXPECT(tripi_runtime_create(&rcfg, &rt) == TRIPI_OK && rt != NULL, "tripi_runtime_create failed");
    TriPiV4Moe *moe = NULL;
    EXPECT(tripi_v4_moe_create_kv(rt, &sp, 0 /* F16 */, 0, 0, &moe) == 0 && moe != NULL,
           "tripi_v4_moe_create_kv failed");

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
    tripi_v4_moe_set_aux_layers(moe, aux_ids, 2);
    float h_pf[128], logits_pf[64], aux_out[6 * 2 * 128];
    int32_t pf_tok = tripi_v4_moe_prefill(moe, seq, n_seq, 0, h_pf, 1);
    tripi_v4_moe_logits(moe, h_pf, logits_pf);
    int n_aux_got = tripi_v4_moe_get_aux(moe, aux_out, n_seq);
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
    tripi_v4_moe_reset_kv(moe);
    float h_step[128], logits_step[64];
    for (int t = 0; t < n_seq; t++) {
        int32_t st_tok = tripi_v4_moe_step(moe, seq[t], t, h_step, 0, 0, NULL);
        EXPECT(st_tok == ref_argmax[t], "step t=%d argmax %d != ref %d", t, st_tok, ref_argmax[t]);
    }
    tripi_v4_moe_logits(moe, h_step, logits_step);
    float max_pf_step_err = 0.0f;
    for (int i = 0; i < V; i++) {
        float e = fabsf(logits_step[i] - logits_pf[i]);
        if (e > max_pf_step_err) max_pf_step_err = e;
    }
    EXPECT(max_pf_step_err < 1.5e-2f, "prefill vs step logit max_err=%.6f", max_pf_step_err);

    /* 3. Speculative batch verify parity */
    tripi_v4_moe_reset_kv(moe);
    (void)tripi_v4_moe_prefill(moe, seq, 2, 0, NULL, 0);
    int32_t ver_ids[4] = { -1, -1, -1, -1 };
    tripi_v4_moe_verify_batch(moe, seq + 2, 4, 2, ver_ids, NULL);
    for (int i = 0; i < 4; i++) {
        EXPECT(ver_ids[i] == ref_argmax[2 + i], "verify_batch[%d]=%d != ref=%d", i, ver_ids[i], ref_argmax[2 + i]);
    }

    tripi_v4_moe_destroy(moe);
    tripi_runtime_destroy(rt);
    free(emb_q); free(emb_f); free(out_q); free(out_f); free(out_norm);
    for (int l = 0; l < nl; l++) {
        free(an[l]); free(fn[l]); free(pan[l]); free(pfn[l]); free(qn[l]); free(kn[l]);
        free(wq_q[l]); free(wq_f[l]); free(wk_q[l]); free(wk_f[l]);
        free(wv_q[l]); free(wv_f[l]); free(wo_q[l]); free(wo_f[l]);
        free(wg_q[l]); free(wg_f[l]); free(wfg_q[l]); free(wfg_f[l]);
        free(wfu_q[l]); free(wfu_f[l]); free(wfd_q[l]); free(wfd_f[l]);
    }
    EXPECT(test_glimmer_mkkv_continue_reset() == 0, "Muse MongrelKV continue/reset");
    return 0;
}

int test_glimmer_mkkv_continue_reset(void) {
    const int nl = 4, H = 64, FF = 64, NH = 4, NKV = 2, HD = 32, V = 32, tmax = 32;
    const int q_dim = NH * HD, kv_dim = NKV * HD;
    uint32_t rng = 0x4D555345u;
    float *emb_f = NULL, *out_f = NULL;
    uint8_t *emb_q = gl_make_q8_0(&rng, V, H, 0.4f, &emb_f);
    uint8_t *out_q = gl_make_q8_0(&rng, V, H, 0.4f, &out_f);
    float *out_norm = gl_make_norm(&rng, H);
    EXPECT(emb_q && out_q && out_norm, "mkkv alloc global weights");

    TriPiV4MoeLayer layers[4];
    memset(layers, 0, sizeof(layers));
    float *keep_f[4][8];
    uint8_t *keep_q[4][8];
    float *norms[4][6];
    memset(keep_f, 0, sizeof(keep_f));
    memset(keep_q, 0, sizeof(keep_q));
    memset(norms, 0, sizeof(norms));
    for (int l = 0; l < nl; l++) {
        norms[l][0] = gl_make_norm(&rng, H);
        norms[l][1] = gl_make_norm(&rng, H);
        norms[l][2] = gl_make_norm(&rng, H);
        norms[l][3] = gl_make_norm(&rng, H);
        norms[l][4] = gl_make_norm(&rng, HD);
        norms[l][5] = gl_make_norm(&rng, HD);
        keep_q[l][0] = gl_make_q8_0(&rng, q_dim, H, 0.2f, &keep_f[l][0]);
        keep_q[l][1] = gl_make_q8_0(&rng, kv_dim, H, 0.2f, &keep_f[l][1]);
        keep_q[l][2] = gl_make_q8_0(&rng, kv_dim, H, 0.2f, &keep_f[l][2]);
        keep_q[l][3] = gl_make_q8_0(&rng, H, q_dim, 0.2f, &keep_f[l][3]);
        keep_q[l][4] = gl_make_q8_0(&rng, q_dim, H, 0.2f, &keep_f[l][4]);
        keep_q[l][5] = gl_make_q8_0(&rng, FF, H, 0.2f, &keep_f[l][5]);
        keep_q[l][6] = gl_make_q8_0(&rng, FF, H, 0.2f, &keep_f[l][6]);
        keep_q[l][7] = gl_make_q8_0(&rng, H, FF, 0.2f, &keep_f[l][7]);
        layers[l].attn_norm = norms[l][0];
        layers[l].ffn_norm = norms[l][1];
        layers[l].post_attn_norm = norms[l][2];
        layers[l].post_ffw_norm = norms[l][3];
        layers[l].q_norm = norms[l][4];
        layers[l].k_norm = norms[l][5];
        layers[l].wq = keep_q[l][0]; layers[l].tq = 8;
        layers[l].wk = keep_q[l][1]; layers[l].tk = 8;
        layers[l].wv = keep_q[l][2]; layers[l].tv = 8;
        layers[l].wo = keep_q[l][3]; layers[l].to = 8;
        layers[l].wattn_gate = keep_q[l][4]; layers[l].tattn_gate = 8;
        layers[l].is_dense_ffn = 1;
        layers[l].ff_exp = FF;
        layers[l].wgate_exps = keep_q[l][5]; layers[l].tgate = 8;
        layers[l].wup_exps = keep_q[l][6]; layers[l].tup = 8;
        layers[l].wdown_exps = keep_q[l][7]; layers[l].tdown = 8;
        layers[l].is_swa = (l % 4 != 3) ? 1 : 0;
        layers[l].use_rope = layers[l].is_swa;
    }

    TriPiV4MoeSpec sp;
    memset(&sp, 0, sizeof(sp));
    sp.nl = nl; sp.H = H; sp.NH = NH; sp.NKV = NKV; sp.HD = HD;
    sp.NE = 0; sp.TOPK = 0; sp.FF = FF; sp.vocab = V; sp.tmax = tmax;
    sp.rope_type = 0;
    sp.attn_q_gated = 2;
    sp.swa_window = 4;
    sp.eps = 1e-5f;
    sp.rope_theta = 500000.0f;
    sp.rope_theta_swa = 500000.0f;
    sp.tok_embd = emb_q; sp.tok_embd_type = 8;
    sp.out_norm = out_norm;
    sp.output_w = out_q; sp.output_type = 8;
    sp.layers = layers;
    sp.embd_rms_norm = 1;
    sp.post_norm_eps = 1e-8f;

    TriPiRuntimeConfig rcfg;
    memset(&rcfg, 0, sizeof(rcfg));
    rcfg.abi_version = TRIPI_V4_ABI_VERSION;
    rcfg.struct_size = sizeof(rcfg);
    rcfg.worker_count = 2;
    for (int i = 0; i < TRIPI_V4_MAX_THREADS; i++) rcfg.cpu_ids[i] = -1;
    TriPiRuntime *rt = NULL;
    EXPECT(tripi_runtime_create(&rcfg, &rt) == TRIPI_OK && rt != NULL, "mkkv runtime");
    TriPiV4Moe *src = NULL, *dst = NULL;
    EXPECT(tripi_v4_moe_create_kv(rt, &sp, 0, 0, 0, &src) == 0 && src != NULL, "mkkv src");
    EXPECT(tripi_v4_moe_create_kv(rt, &sp, 0, 0, 0, &dst) == 0 && dst != NULL, "mkkv dst");
    EXPECT(tripi_v4_moe_set_mkkv_model_fp(src, "muse-glimmer-board-fp") == 0, "bind src fp");
    EXPECT(tripi_v4_moe_set_mkkv_model_fp(dst, "muse-glimmer-board-fp") == 0, "bind dst fp");

    const int32_t prefix[6] = { 1, 3, 5, 7, 9, 11 };
    const int32_t tail[2] = { 13, 15 };
    tripi_v4_moe_reset_kv(src);
    EXPECT(tripi_v4_moe_prefill(src, prefix, 6, 0, NULL, 0) == -1, "mkkv prefix prefill");
    uint8_t qv[1] = { 1 };
    uint8_t *blob = NULL;
    size_t blob_len = 0;
    char err[256] = {0};
    EXPECT(tripi_v4_moe_capture_mkkv_v2(src, 8, qv, 6, &blob, &blob_len, err, sizeof(err)) == 0,
           "mkkv capture: %s", err);
    TriPiMkkvParsed parsed;
    EXPECT(tripi_mkkv_parse(blob, blob_len, &parsed, err, sizeof(err)) == 0 && parsed.scope_id == 8,
           "mkkv parse scope 8");

    TriPiV4MoeMkkvInjectStats st;
    EXPECT(tripi_v4_moe_inject_mkkv_v2(dst, blob, blob_len, 0, "muse-glimmer-board-fp",
                                       &st, err, sizeof(err)) == 0, "mkkv inject: %s", err);
    EXPECT(st.injected_tokens == 6 && tripi_v4_moe_kv_min_pos(dst) == 6, "inject sets kv_min_pos=N");
    EXPECT(tripi_v4_moe_prefill(dst, tail, 2, 6, NULL, 0) == -1, "continue from N");
    EXPECT(tripi_v4_moe_seq_pos(dst) == 8 && tripi_v4_moe_kv_min_pos(dst) == 6,
           "continuation keeps prefix mask");
    tripi_v4_moe_reset_kv(dst);
    EXPECT(tripi_v4_moe_kv_min_pos(dst) == 0 && tripi_v4_moe_seq_pos(dst) == 0,
           "reset clears injected prefix");
    EXPECT(tripi_v4_moe_prefill(dst, prefix, 6, 0, NULL, 0) == -1, "unpaged follow-up");
    EXPECT(tripi_v4_moe_kv_min_pos(dst) == 0 && tripi_v4_moe_seq_pos(dst) == 6,
           "follow-up unpaged request has no stale kv_min_pos");

    free(blob);
    tripi_v4_moe_destroy(dst);
    tripi_v4_moe_destroy(src);
    tripi_runtime_destroy(rt);
    free(emb_q); free(emb_f); free(out_q); free(out_f); free(out_norm);
    for (int l = 0; l < nl; l++) {
        for (int i = 0; i < 6; i++) free(norms[l][i]);
        for (int i = 0; i < 8; i++) { free(keep_q[l][i]); free(keep_f[l][i]); }
    }
    return 0;
}

static uint16_t *gl_make_bf16(uint32_t *st, int N, int K, float scale, float **out_f32) {
    size_t tot = (size_t)N * (size_t)K;
    uint16_t *b = (uint16_t *)malloc(tot * sizeof(uint16_t));
    float    *f = (float    *)malloc(tot * sizeof(float));
    if (!b || !f) { free(b); free(f); return NULL; }
    for (size_t i = 0; i < tot; i++) {
        float v = gl_rng_f32(st, scale);
        uint32_t u;
        memcpy(&u, &v, 4);
        u += 0x7FFFu + ((u >> 16) & 1u);
        uint16_t bf = (uint16_t)(u >> 16);
        b[i] = bf;
        uint32_t uf = (uint32_t)bf << 16;
        memcpy(&f[i], &uf, 4);
    }
    *out_f32 = f;
    return b;
}

static float *gl_make_f32(uint32_t *st, size_t n, float scale) {
    float *p = (float *)malloc(n * sizeof(float));
    if (!p) return NULL;
    for (size_t i = 0; i < n; i++) p[i] = gl_rng_f32(st, scale);
    return p;
}

static void ref_layernorm(const double *x, const float *w, const float *b, int D, double eps, double *out) {
    double mean = 0.0;
    for (int i = 0; i < D; i++) mean += x[i];
    mean /= (double)D;
    double var = 0.0;
    for (int i = 0; i < D; i++) {
        double d = x[i] - mean;
        var += d * d;
    }
    double inv = 1.0 / sqrt(var / (double)D + eps);
    for (int i = 0; i < D; i++) {
        double v = (x[i] - mean) * inv;
        if (w) v *= (double)w[i];
        if (b) v += (double)b[i];
        out[i] = v;
    }
}

static double ref_gelu_erf(double x) {
    return 0.5 * x * (1.0 + erf(x * 0.7071067811865475244));
}

int test_glimmer_vision_parity(void) {
    /* 1. Verify Muse Glimmer special vision token resolution */
    int32_t boi = -1, img_t = -1, eoi = -1;
    tripi_mm_resolve_vision_tokens("muse-glimmer", NULL, &boi, &img_t, &eoi);
    EXPECT(boi == 200080 && img_t == 200090 && eoi == 200081,
           "muse-glimmer vision tokens mismatch: boi=%d img=%d eoi=%d", boi, img_t, eoi);

    /* 2. Load libtripi_vision.so */
    const char *env_lib = getenv("TRIPI_TEST_VISION_LIB");
    void *dl = (env_lib && env_lib[0])
        ? dlopen(env_lib, RTLD_LAZY | RTLD_LOCAL)
        : tripi_dlopen_lib(NULL, "libtripi_vision.so", RTLD_LAZY | RTLD_LOCAL);
    EXPECT(dl != NULL, "dlopen libtripi_vision.so failed (%s)", dlerror());

    typedef int (*fn_vis_encode_t)(const TriPiVisSpec *, const float *, int, int, float *, int);
    fn_vis_encode_t fn_enc = (fn_vis_encode_t)dlsym(dl, "tripi_vision_encode");
    EXPECT(fn_enc != NULL, "dlsym tripi_vision_encode failed");

    /* 3. Synthetic 5-layer non-square Muse-Glimmer ViT (nx=8, ny=6, pos_grid=4 -> 4 sparse windows of 16,16,8,8) */
    const int nl = 5, H = 64, FF = 128, nh = 4, dh = 16;
    const int ps = 4, nm = 2, pos_grid = 4, sf = 4;
    const int img_w = 32, img_h = 24;
    const int nx = img_w / ps, ny = img_h / ps, n_pos = nx * ny;
    const int out_x = nx / nm, out_y = ny / nm, n_out = out_x * out_y;
    const int patch_dim = 3 * ps * ps;
    const int merged_dim = nm * nm * H;
    const int mid0 = 80, mid1 = 80, proj_dim = 96;
    const float eps = 1e-5f, theta = 10000.0f;

    uint32_t rng = 0x172A1B3Cu;
    float *img_chw  = gl_make_f32(&rng, (size_t)3 * img_w * img_h, 1.0f);
    float *patch_w0 = gl_make_f32(&rng, (size_t)H * patch_dim, 0.25f);
    float *patch_w1 = gl_make_f32(&rng, (size_t)H * patch_dim, 0.25f);
    float *pos_embd = gl_make_f32(&rng, (size_t)pos_grid * pos_grid * H, 0.20f);
    float *pre_ln_w = gl_make_norm(&rng, H), *pre_ln_b = gl_make_f32(&rng, (size_t)H, 0.05f);
    float *post_ln_w = gl_make_norm(&rng, H), *post_ln_b = gl_make_f32(&rng, (size_t)H, 0.05f);

    float *mm0_f = NULL, *mm1_f = NULL, *mm2_f = NULL;
    uint16_t *mm0_b = gl_make_bf16(&rng, mid0,     merged_dim, 0.15f, &mm0_f);
    uint16_t *mm1_b = gl_make_bf16(&rng, mid1,     mid0,       0.15f, &mm1_f);
    uint16_t *mm2_b = gl_make_bf16(&rng, proj_dim, mid1,       0.15f, &mm2_f);
    float *mm0_bias = gl_make_f32(&rng, (size_t)mid0,     0.05f);
    float *mm1_bias = gl_make_f32(&rng, (size_t)mid1,     0.05f);
    float *mm2_bias = gl_make_f32(&rng, (size_t)proj_dim, 0.05f);

    TriPiVisLayer layers[5];
    memset(layers, 0, sizeof(layers));
    float    *ln1_w[5], *ln1_b[5], *ln2_w[5], *ln2_b[5];
    float    *qb[5], *kb[5], *vb[5], *ob[5], *fub[5], *fdb[5];
    float    *qf[5], *kf[5], *vf[5], *of[5], *fuf[5], *fdf[5];
    uint16_t *qw[5], *kw[5], *vw[5], *ow[5], *fuw[5], *fdw[5];

    for (int l = 0; l < nl; l++) {
        ln1_w[l] = gl_make_norm(&rng, H); ln1_b[l] = gl_make_f32(&rng, (size_t)H, 0.05f);
        ln2_w[l] = gl_make_norm(&rng, H); ln2_b[l] = gl_make_f32(&rng, (size_t)H, 0.05f);
        qw[l]  = gl_make_bf16(&rng, H,  H,  0.20f, &qf[l]);  qb[l]  = gl_make_f32(&rng, (size_t)H,  0.05f);
        kw[l]  = gl_make_bf16(&rng, H,  H,  0.20f, &kf[l]);  kb[l]  = gl_make_f32(&rng, (size_t)H,  0.05f);
        vw[l]  = gl_make_bf16(&rng, H,  H,  0.20f, &vf[l]);  vb[l]  = gl_make_f32(&rng, (size_t)H,  0.05f);
        ow[l]  = gl_make_bf16(&rng, H,  H,  0.20f, &of[l]);  ob[l]  = gl_make_f32(&rng, (size_t)H,  0.05f);
        fuw[l] = gl_make_bf16(&rng, FF, H,  0.18f, &fuf[l]); fub[l] = gl_make_f32(&rng, (size_t)FF, 0.05f);
        fdw[l] = gl_make_bf16(&rng, H,  FF, 0.18f, &fdf[l]); fdb[l] = gl_make_f32(&rng, (size_t)H,  0.05f);

        layers[l].ln1_w = ln1_w[l]; layers[l].ln1_b = ln1_b[l];
        layers[l].ln2_w = ln2_w[l]; layers[l].ln2_b = ln2_b[l];
        layers[l].q.w = qw[l];   layers[l].q.b = qb[l];   layers[l].q.fmt = 30;
        layers[l].k.w = kw[l];   layers[l].k.b = kb[l];   layers[l].k.fmt = 30;
        layers[l].v.w = vw[l];   layers[l].v.b = vb[l];   layers[l].v.fmt = 30;
        layers[l].o.w = ow[l];   layers[l].o.b = ob[l];   layers[l].o.fmt = 30;
        layers[l].ff_up.w   = fuw[l]; layers[l].ff_up.b   = fub[l]; layers[l].ff_up.fmt   = 30;
        layers[l].ff_down.w = fdw[l]; layers[l].ff_down.b = fdb[l]; layers[l].ff_down.fmt = 30;
    }

    TriPiVisSpec sp;
    memset(&sp, 0, sizeof(sp));
    sp.arch          = TRIPI_VIS_ARCH_MUSE_GLIMMER;
    sp.n_layers      = nl;
    sp.H             = H;
    sp.FF            = FF;
    sp.n_heads       = nh;
    sp.patch_size    = ps;
    sp.n_merge       = nm;
    sp.proj_dim      = proj_dim;
    sp.pos_grid_size = pos_grid;
    sp.ffn_act       = 1;
    sp.norm_type     = 0;
    sp.eps           = eps;
    sp.rope_theta    = theta;
    sp.kq_scale      = 1.0f / sqrtf((float)dh);
    sp.n_threads     = 4;
    sp.patch_w0      = patch_w0; sp.patch_w0_fmt = 0;
    sp.patch_w1      = patch_w1; sp.patch_w1_fmt = 0;
    sp.pos_embd      = pos_embd;
    sp.pre_ln_w      = pre_ln_w;  sp.pre_ln_b  = pre_ln_b;
    sp.post_ln_w     = post_ln_w; sp.post_ln_b = post_ln_b;
    sp.mm0.w         = mm0_b; sp.mm0.b = mm0_bias; sp.mm0.fmt = 30; sp.mm0_out_dim = mid0;
    sp.mm1.w         = mm1_b; sp.mm1.b = mm1_bias; sp.mm1.fmt = 30; sp.mm1_out_dim = mid1;
    sp.mm2.w         = mm2_b; sp.mm2.b = mm2_bias; sp.mm2.fmt = 30;
    sp.sparse_factor = sf;
    sp.layers        = layers;

    float *got = (float *)calloc((size_t)n_out * proj_dim, sizeof(float));
    EXPECT(got != NULL, "alloc got embeds");
    int n_got = fn_enc(&sp, img_chw, img_w, img_h, got, n_out);
    EXPECT(n_got == n_out, "tripi_vision_encode returned %d != %d", n_got, n_out);

    /* 4. Independent FP64 Reference */
    int sp_perm[48], inv_perm[48], win_id[48], px_arr[48], py_arr[48];
    int ptr = 0, wid = 0;
    for (int wy = 0; wy < (ny + pos_grid - 1) / pos_grid; wy++) {
        int y0 = wy * pos_grid, y1 = (y0 + pos_grid < ny) ? (y0 + pos_grid) : ny;
        for (int wx = 0; wx < (nx + pos_grid - 1) / pos_grid; wx++) {
            int x0 = wx * pos_grid, x1 = (x0 + pos_grid < nx) ? (x0 + pos_grid) : nx;
            for (int py = y0; py < y1; py++) {
                for (int px = x0; px < x1; px++) {
                    int orig = py * nx + px;
                    sp_perm[ptr]   = orig;
                    inv_perm[orig] = ptr;
                    win_id[ptr]    = wid;
                    px_arr[ptr]    = px;
                    py_arr[ptr]    = py;
                    ptr++;
                }
            }
            wid++;
        }
    }

    /* Half-pixel bilinear pos_embd [pos_grid, pos_grid, H] -> [ny, nx, H] */
    double pos_res[48][64];
    for (int y = 0; y < ny; y++) {
        double fy = ((double)y + 0.5) * ((double)pos_grid / (double)ny) - 0.5;
        if (fy < 0.0) fy = 0.0;
        if (fy > (double)(pos_grid - 1)) fy = (double)(pos_grid - 1);
        int y0 = (int)floor(fy), y1 = (y0 + 1 < pos_grid) ? (y0 + 1) : y0;
        double wy = fy - (double)y0;
        for (int x = 0; x < nx; x++) {
            double fx = ((double)x + 0.5) * ((double)pos_grid / (double)nx) - 0.5;
            if (fx < 0.0) fx = 0.0;
            if (fx > (double)(pos_grid - 1)) fx = (double)(pos_grid - 1);
            int x0 = (int)floor(fx), x1 = (x0 + 1 < pos_grid) ? (x0 + 1) : x0;
            double wx = fx - (double)x0;
            double w00 = (1.0 - wx) * (1.0 - wy), w01 = wx * (1.0 - wy);
            double w10 = (1.0 - wx) * wy,         w11 = wx * wy;
            const float *p00 = pos_embd + ((size_t)y0 * pos_grid + x0) * H;
            const float *p01 = pos_embd + ((size_t)y0 * pos_grid + x1) * H;
            const float *p10 = pos_embd + ((size_t)y1 * pos_grid + x0) * H;
            const float *p11 = pos_embd + ((size_t)y1 * pos_grid + x1) * H;
            for (int c = 0; c < H; c++) {
                pos_res[y * nx + x][c] = w00 * p00[c] + w01 * p01[c] + w10 * p10[c] + w11 * p11[c];
            }
        }
    }

    double hid[48][64];
    for (int p = 0; p < n_pos; p++) {
        double patch[48];
        int idx = 0;
        for (int c = 0; c < 3; c++) {
            for (int ky = 0; ky < ps; ky++) {
                for (int kx = 0; kx < ps; kx++) {
                    patch[idx++] = (double)img_chw[((size_t)c * img_h + (py_arr[p] * ps + ky)) * img_w + (px_arr[p] * ps + kx)];
                }
            }
        }
        double h0[64], h1[64];
        ref_matvec(patch_w0, H, patch_dim, patch, h0);
        ref_matvec(patch_w1, H, patch_dim, patch, h1);
        for (int c = 0; c < H; c++) hid[p][c] = h0[c] + h1[c] + pos_res[sp_perm[p]][c];
        ref_layernorm(hid[p], pre_ln_w, pre_ln_b, H, eps, hid[p]);
    }

    const int half = dh / 2, qtr = dh / 4;
    double inv_freq[4];
    for (int i = 0; i < qtr; i++) inv_freq[i] = 1.0 / pow((double)theta, (2.0 * (double)i) / (double)half);

    for (int l = 0; l < nl; l++) {
        double nrm[48][64], Q[48][64], K[48][64], V[48][64], O[48][64];
        for (int p = 0; p < n_pos; p++) {
            ref_layernorm(hid[p], ln1_w[l], ln1_b[l], H, eps, nrm[p]);
            ref_matvec(qf[l], H, H, nrm[p], Q[p]);
            ref_matvec(kf[l], H, H, nrm[p], K[p]);
            ref_matvec(vf[l], H, H, nrm[p], V[p]);
            for (int c = 0; c < H; c++) { Q[p][c] += qb[l][c]; K[p][c] += kb[l][c]; V[p][c] += vb[l][c]; }
            /* 1-indexed NORM 2D RoPE */
            double pa = (double)(px_arr[p] + 1), pb = (double)(py_arr[p] + 1);
            for (int h = 0; h < nh; h++) {
                double *qh = Q[p] + h * dh, *kh = K[p] + h * dh;
                for (int i = 0; i < qtr; i++) {
                    double ca = cos(pa * inv_freq[i]), sa = sin(pa * inv_freq[i]);
                    double cb = cos(pb * inv_freq[i]), sb = sin(pb * inv_freq[i]);
                    double qx0 = qh[2 * i], qx1 = qh[2 * i + 1];
                    qh[2 * i] = qx0 * ca - qx1 * sa; qh[2 * i + 1] = qx0 * sa + qx1 * ca;
                    double qy0 = qh[half + 2 * i], qy1 = qh[half + 2 * i + 1];
                    qh[half + 2 * i] = qy0 * cb - qy1 * sb; qh[half + 2 * i + 1] = qy0 * sb + qy1 * cb;
                    double kx0 = kh[2 * i], kx1 = kh[2 * i + 1];
                    kh[2 * i] = kx0 * ca - kx1 * sa; kh[2 * i + 1] = kx0 * sa + kx1 * ca;
                    double ky0 = kh[half + 2 * i], ky1 = kh[half + 2 * i + 1];
                    kh[half + 2 * i] = ky0 * cb - ky1 * sb; kh[half + 2 * i + 1] = ky0 * sb + ky1 * cb;
                }
            }
        }
        int use_sparse = (l != nl - 1) && (((l + 1) % sf) != 0);
        double scale = 1.0 / sqrt((double)dh);
        for (int p = 0; p < n_pos; p++) {
            for (int h = 0; h < nh; h++) {
                double sc[48], mx = -1e30;
                for (int j = 0; j < n_pos; j++) {
                    if (use_sparse && win_id[j] != win_id[p]) { sc[j] = -1e30; continue; }
                    double dot = 0.0;
                    for (int d = 0; d < dh; d++) dot += Q[p][h * dh + d] * K[j][h * dh + d];
                    sc[j] = dot * scale;
                    if (sc[j] > mx) mx = sc[j];
                }
                double sum = 0.0;
                for (int j = 0; j < n_pos; j++) {
                    sc[j] = (use_sparse && win_id[j] != win_id[p]) ? 0.0 : exp(sc[j] - mx);
                    sum += sc[j];
                }
                for (int d = 0; d < dh; d++) {
                    double acc = 0.0;
                    for (int j = 0; j < n_pos; j++) acc += (sc[j] / sum) * V[j][h * dh + d];
                    O[p][h * dh + d] = acc;
                }
            }
            double ao[64], ln2[64], fu[128], fd[64];
            ref_matvec(of[l], H, H, O[p], ao);
            for (int c = 0; c < H; c++) hid[p][c] += ao[c] + ob[l][c];
            ref_layernorm(hid[p], ln2_w[l], ln2_b[l], H, eps, ln2);
            ref_matvec(fuf[l], FF, H, ln2, fu);
            for (int c = 0; c < FF; c++) fu[c] = ref_gelu_erf(fu[c] + fub[l][c]);
            ref_matvec(fdf[l], H, FF, fu, fd);
            for (int c = 0; c < H; c++) hid[p][c] += fd[c] + fdb[l][c];
        }
    }

    for (int p = 0; p < n_pos; p++) ref_layernorm(hid[p], post_ln_w, post_ln_b, H, eps, hid[p]);

    double ref_out[12 * 96];
    for (int oy = 0; oy < out_y; oy++) {
        for (int ox = 0; ox < out_x; ox++) {
            double merged[256], m0[80], m1[80], m2[96];
            for (int c = 0; c < H; c++) {
                for (int dy = 0; dy < nm; dy++) {
                    for (int dx = 0; dx < nm; dx++) {
                        int orig = (oy * nm + dy) * nx + (ox * nm + dx);
                        merged[c * (nm * nm) + dy * nm + dx] = hid[inv_perm[orig]][c];
                    }
                }
            }
            ref_matvec(mm0_f, mid0, merged_dim, merged, m0);
            for (int c = 0; c < mid0; c++) m0[c] = ref_gelu_erf(m0[c] + mm0_bias[c]);
            ref_matvec(mm1_f, mid1, mid0, m0, m1);
            for (int c = 0; c < mid1; c++) m1[c] = ref_gelu_erf(m1[c] + mm1_bias[c]);
            ref_matvec(mm2_f, proj_dim, mid1, m1, m2);
            int o = oy * out_x + ox;
            for (int c = 0; c < proj_dim; c++) ref_out[o * proj_dim + c] = m2[c] + mm2_bias[c];
        }
    }

    double max_err = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
    for (int i = 0; i < n_out * proj_dim; i++) {
        double a = (double)got[i], b = ref_out[i];
        double e = fabs(a - b);
        if (e > max_err) max_err = e;
        dot += a * b; na += a * a; nb += b * b;
    }
    double cos_sim = dot / (sqrt(na) * sqrt(nb) + 1e-18);

    free(got);
    free(img_chw); free(patch_w0); free(patch_w1); free(pos_embd);
    free(pre_ln_w); free(pre_ln_b); free(post_ln_w); free(post_ln_b);
    free(mm0_b); free(mm0_f); free(mm0_bias);
    free(mm1_b); free(mm1_f); free(mm1_bias);
    free(mm2_b); free(mm2_f); free(mm2_bias);
    for (int l = 0; l < nl; l++) {
        free(ln1_w[l]); free(ln1_b[l]); free(ln2_w[l]); free(ln2_b[l]);
        free(qw[l]);  free(qf[l]);  free(qb[l]);
        free(kw[l]);  free(kf[l]);  free(kb[l]);
        free(vw[l]);  free(vf[l]);  free(vb[l]);
        free(ow[l]);  free(of[l]);  free(ob[l]);
        free(fuw[l]); free(fuf[l]); free(fub[l]);
        free(fdw[l]); free(fdf[l]); free(fdb[l]);
    }
    dlclose(dl);

    EXPECT(max_err < 1.5e-2, "glimmer vision max_err=%.6f >= 1.5e-2 (cos=%.6f)", max_err, cos_sim);
    EXPECT(cos_sim > 0.99995, "glimmer vision cos=%.6f <= 0.99995 (max_err=%.6f)", cos_sim, max_err);
    return 0;
}

int test_lfm3vl_vision_parity(void) {
    /* 1. Verify LFM3-VL special vision token resolution */
    int32_t boi = -1, img_t = -1, eoi = -1;
    tripi_mm_resolve_vision_tokens("lfm3", NULL, &boi, &img_t, &eoi);
    EXPECT(boi == 125009 && img_t == 125030 && eoi == 125010,
           "lfm3 vision tokens mismatch: boi=%d img=%d eoi=%d", boi, img_t, eoi);

    /* 2. Load libtripi_vision.so and verify ABI v2 handshake */
    const char *env_lib = getenv("TRIPI_TEST_VISION_LIB");
    void *dl = (env_lib && env_lib[0])
        ? dlopen(env_lib, RTLD_LAZY | RTLD_LOCAL)
        : tripi_dlopen_lib(NULL, "libtripi_vision.so", RTLD_LAZY | RTLD_LOCAL);
    EXPECT(dl != NULL, "dlopen libtripi_vision.so failed (%s)", dlerror());

    typedef uint32_t (*fn_vis_abi_t)(void);
    typedef int (*fn_vis_encode_t)(const TriPiVisSpec *, const float *, int, int, float *, int);
    fn_vis_abi_t fn_abi = (fn_vis_abi_t)dlsym(dl, "tripi_vision_abi_version");
    fn_vis_encode_t fn_enc = (fn_vis_encode_t)dlsym(dl, "tripi_vision_encode");
    EXPECT(fn_abi != NULL, "dlsym tripi_vision_abi_version failed");
    EXPECT(fn_abi() == TRIPI_VISION_ABI_VERSION,
           "tripi_vision_abi_version mismatch: got=0x%08x exp=0x%08x", fn_abi(), TRIPI_VISION_ABI_VERSION);
    EXPECT(fn_enc != NULL, "dlsym tripi_vision_encode failed");

    /* 3. Synthetic 4-layer hybrid LFM3-VL ViT (2 Conv2d + 2 2:1 GQA 2D-RoPE Attn, SwiGLU, pre-merge LN, GELU_ERF MLP) */
    const int nl = 4, H = 64, FF = 128, nh = 4, nkv = 2, dh = 16, kv_dim = nkv * dh;
    const int ps = 4, nm = 2, img_w = 24, img_h = 16; /* nx=6, ny=4, n_pos=24, n_out=6 */
    const int nx = img_w / ps, ny = img_h / ps, n_pos = nx * ny;
    const int out_x = nx / nm, out_y = ny / nm, n_out = out_x * out_y;
    const int patch_dim = 3 * ps * ps;
    const int merged_dim = nm * nm * H;
    const int mid0 = 96, proj_dim = 80;
    const float eps = 1e-6f, theta = 1000000.0f;

    uint32_t rng = 0x3F1A5B7Du;
    float *img_chw  = gl_make_f32(&rng, (size_t)3 * img_w * img_h, 1.0f);
    float *patch_w0 = gl_make_f32(&rng, (size_t)H * patch_dim, 0.25f);
    float *pre_ln_w = gl_make_norm(&rng, H);
    float *post_ln_w = gl_make_norm(&rng, H);
    float *mm_in_w  = gl_make_norm(&rng, H), *mm_in_b = gl_make_f32(&rng, (size_t)H, 0.05f);

    float *mm0_f = NULL, *mm2_f = NULL;
    uint16_t *mm0_b = gl_make_bf16(&rng, mid0, merged_dim, 0.15f, &mm0_f);
    uint16_t *mm2_b = gl_make_bf16(&rng, proj_dim, mid0,   0.15f, &mm2_f);
    float *mm0_bias = gl_make_f32(&rng, (size_t)mid0,     0.05f);
    float *mm2_bias = gl_make_f32(&rng, (size_t)proj_dim, 0.05f);

    TriPiVisLayer layers[4];
    memset(layers, 0, sizeof(layers));
    float    *ln1_w[4] = {0}, *ln2_w[4] = {0}, *qn_w[4] = {0}, *kn_w[4] = {0}, *sp_w[4] = {0};
    float    *c2in_f[4] = {0}, *c2out_f[4] = {0};
    uint16_t *c2in_b[4] = {0}, *c2out_b[4] = {0};
    float    *qf[4] = {0}, *kf[4] = {0}, *vf[4] = {0}, *of[4] = {0};
    uint16_t *qw[4] = {0}, *kw[4] = {0}, *vw[4] = {0}, *ow[4] = {0};
    float    *fgf[4] = {0}, *fuf[4] = {0}, *fdf[4] = {0};
    uint16_t *fgw[4] = {0}, *fuw[4] = {0}, *fdw[4] = {0};

    for (int l = 0; l < nl; l++) {
        ln1_w[l] = gl_make_norm(&rng, H);
        ln2_w[l] = gl_make_norm(&rng, H);
        layers[l].ln1_w = ln1_w[l];
        layers[l].ln2_w = ln2_w[l];
        if (l == 0 || l == 2) {
            c2in_b[l]  = gl_make_bf16(&rng, 3 * H, H, 0.18f, &c2in_f[l]);
            c2out_b[l] = gl_make_bf16(&rng, H,     H, 0.18f, &c2out_f[l]);
            sp_w[l]    = gl_make_f32(&rng, (size_t)H * 9, 0.25f);
            layers[l].conv2d_in_proj.w  = c2in_b[l];  layers[l].conv2d_in_proj.fmt  = 30;
            layers[l].conv2d_out_proj.w = c2out_b[l]; layers[l].conv2d_out_proj.fmt = 30;
            layers[l].conv2d_spatial_w  = sp_w[l];
        } else {
            qn_w[l] = gl_make_norm(&rng, dh);
            kn_w[l] = gl_make_norm(&rng, dh);
            qw[l] = gl_make_bf16(&rng, H,      H, 0.18f, &qf[l]);
            kw[l] = gl_make_bf16(&rng, kv_dim, H, 0.18f, &kf[l]);
            vw[l] = gl_make_bf16(&rng, kv_dim, H, 0.18f, &vf[l]);
            ow[l] = gl_make_bf16(&rng, H,      H, 0.18f, &of[l]);
            layers[l].q_norm_w = qn_w[l];
            layers[l].k_norm_w = kn_w[l];
            layers[l].q.w = qw[l]; layers[l].q.fmt = 30;
            layers[l].k.w = kw[l]; layers[l].k.fmt = 30;
            layers[l].v.w = vw[l]; layers[l].v.fmt = 30;
            layers[l].o.w = ow[l]; layers[l].o.fmt = 30;
        }
        fgw[l] = gl_make_bf16(&rng, FF, H,  0.18f, &fgf[l]);
        fuw[l] = gl_make_bf16(&rng, FF, H,  0.18f, &fuf[l]);
        fdw[l] = gl_make_bf16(&rng, H,  FF, 0.18f, &fdf[l]);
        layers[l].ff_gate.w = fgw[l]; layers[l].ff_gate.fmt = 30;
        layers[l].ff_up.w   = fuw[l]; layers[l].ff_up.fmt   = 30;
        layers[l].ff_down.w = fdw[l]; layers[l].ff_down.fmt = 30;
    }

    TriPiVisSpec sp;
    memset(&sp, 0, sizeof(sp));
    sp.arch        = TRIPI_VIS_ARCH_LFM3VL;
    sp.n_layers    = nl;
    sp.H           = H;
    sp.FF          = FF;
    sp.n_heads     = nh;
    sp.n_kv_heads  = nkv;
    sp.patch_size  = ps;
    sp.n_merge     = nm;
    sp.proj_dim    = proj_dim;
    sp.ffn_act     = 2; /* SiLU */
    sp.norm_type   = 1; /* RMSNorm */
    sp.eps         = eps;
    sp.rope_theta  = theta;
    sp.kq_scale    = 1.0f / sqrtf((float)dh);
    sp.n_threads   = 4;
    sp.patch_w0    = patch_w0; sp.patch_w0_fmt = 0;
    sp.pre_ln_w    = pre_ln_w;
    sp.post_ln_w   = post_ln_w;
    sp.mm_in_norm_w = mm_in_w; sp.mm_in_norm_b = mm_in_b;
    sp.mm0.w       = mm0_b; sp.mm0.b = mm0_bias; sp.mm0.fmt = 30; sp.mm0_out_dim = mid0;
    sp.mm2.w       = mm2_b; sp.mm2.b = mm2_bias; sp.mm2.fmt = 30;
    sp.layers      = layers;

    float *got = (float *)calloc((size_t)n_out * proj_dim, sizeof(float));
    EXPECT(got != NULL, "alloc got embeds");

    /* Verify invalid-spec guards reject bad GQA, bad head_dim, and incomplete Conv2d */
    {
        TriPiVisSpec bad = sp;
        bad.n_kv_heads = 3; /* nh=4 not divisible by 3 */
        EXPECT(fn_enc(&bad, img_chw, img_w, img_h, got, n_out) < 0, "expected bad n_kv_heads rejection");
        bad = sp;
        bad.n_heads = 3; /* H=64 not divisible by 3 */
        EXPECT(fn_enc(&bad, img_chw, img_w, img_h, got, n_out) < 0, "expected bad H%%nh rejection");
        TriPiVisLayer bad_layers[4];
        memcpy(bad_layers, layers, sizeof(bad_layers));
        bad_layers[0].conv2d_spatial_w = NULL;
        bad = sp;
        bad.layers = bad_layers;
        EXPECT(fn_enc(&bad, img_chw, img_w, img_h, got, n_out) < 0, "expected incomplete conv2d rejection");
    }

    int n_got = fn_enc(&sp, img_chw, img_w, img_h, got, n_out);
    EXPECT(n_got == n_out, "tripi_vision_encode LFM3VL returned %d (expected %d)", n_got, n_out);

    /* 4. Independent FP64 scalar reference */
    double hid[24][64];
    for (int py = 0; py < ny; py++) {
        for (int px = 0; px < nx; px++) {
            double patch[48];
            int idx = 0;
            for (int c = 0; c < 3; c++) {
                for (int ky = 0; ky < ps; ky++) {
                    for (int kx = 0; kx < ps; kx++) {
                        patch[idx++] = (double)img_chw[((size_t)c * img_h + (py * ps + ky)) * img_w + (px * ps + kx)];
                    }
                }
            }
            int pos = py * nx + px;
            ref_matvec(patch_w0, H, patch_dim, patch, hid[pos]);
            ref_rmsnorm(hid[pos], pre_ln_w, H, eps, hid[pos]);
        }
    }

    const int qtr = dh / 4, half = dh / 2;
    double inv_f[4];
    for (int i = 0; i < qtr; i++) inv_f[i] = 1.0 / pow((double)theta, (2.0 * i) / (double)half);

    for (int l = 0; l < nl; l++) {
        double n1[24][64];
        for (int p = 0; p < n_pos; p++) ref_rmsnorm(hid[p], ln1_w[l], H, eps, n1[p]);

        if (l == 0 || l == 2) {
            double in_p[24][192], gated[24][64], dw[24][64], out_p[64];
            for (int p = 0; p < n_pos; p++) {
                ref_matvec(c2in_f[l], 3 * H, H, n1[p], in_p[p]);
                for (int c = 0; c < H; c++) gated[p][c] = in_p[p][c] * in_p[p][2 * H + c];
            }
            for (int py = 0; py < ny; py++) {
                for (int px = 0; px < nx; px++) {
                    int pos = py * nx + px;
                    for (int c = 0; c < H; c++) {
                        double acc = 0.0;
                        for (int ky = 0; ky < 3; ky++) {
                            int sy = py + ky - 1;
                            if (sy < 0 || sy >= ny) continue;
                            for (int kx = 0; kx < 3; kx++) {
                                int sx = px + kx - 1;
                                if (sx < 0 || sx >= nx) continue;
                                acc += gated[sy * nx + sx][c] * (double)sp_w[l][c * 9 + ky * 3 + kx];
                            }
                        }
                        dw[pos][c] = acc * in_p[pos][H + c];
                    }
                }
            }
            for (int p = 0; p < n_pos; p++) {
                ref_matvec(c2out_f[l], H, H, dw[p], out_p);
                for (int c = 0; c < H; c++) hid[p][c] += out_p[c];
            }
        } else {
            double Q[24][64], K[24][32], V[24][32];
            for (int p = 0; p < n_pos; p++) {
                int py = p / nx, px = p % nx;
                ref_matvec(qf[l], H, H, n1[p], Q[p]);
                ref_matvec(kf[l], kv_dim, H, n1[p], K[p]);
                ref_matvec(vf[l], kv_dim, H, n1[p], V[p]);
                for (int h = 0; h < nh; h++) {
                    ref_rmsnorm(Q[p] + h * dh, qn_w[l], dh, eps, Q[p] + h * dh);
                    double *q = Q[p] + h * dh;
                    for (int i = 0; i < qtr; i++) {
                        double ca = cos((double)py * inv_f[i]), sa = sin((double)py * inv_f[i]);
                        double cb = cos((double)px * inv_f[i]), sb = sin((double)px * inv_f[i]);
                        double x0 = q[i], x1 = q[i + qtr], x2 = q[i + half], x3 = q[i + half + qtr];
                        q[i]            = x0 * ca - x2 * sa;
                        q[i + half]     = x2 * ca + x0 * sa;
                        q[i + qtr]      = x1 * cb - x3 * sb;
                        q[i + half + qtr] = x3 * cb + x1 * sb;
                    }
                }
                for (int kh = 0; kh < nkv; kh++) {
                    ref_rmsnorm(K[p] + kh * dh, kn_w[l], dh, eps, K[p] + kh * dh);
                    double *k = K[p] + kh * dh;
                    for (int i = 0; i < qtr; i++) {
                        double ca = cos((double)py * inv_f[i]), sa = sin((double)py * inv_f[i]);
                        double cb = cos((double)px * inv_f[i]), sb = sin((double)px * inv_f[i]);
                        double x0 = k[i], x1 = k[i + qtr], x2 = k[i + half], x3 = k[i + half + qtr];
                        k[i]            = x0 * ca - x2 * sa;
                        k[i + half]     = x2 * ca + x0 * sa;
                        k[i + qtr]      = x1 * cb - x3 * sb;
                        k[i + half + qtr] = x3 * cb + x1 * sb;
                    }
                }
            }
            const int n_rep = nh / nkv;
            double sc_scale = 1.0 / sqrt((double)dh);
            for (int p = 0; p < n_pos; p++) {
                double ao[64], oo[64];
                for (int h = 0; h < nh; h++) {
                    int kh = h / n_rep;
                    double scs[24], mx = -1e30;
                    for (int j = 0; j < n_pos; j++) {
                        double d = 0.0;
                        for (int c = 0; c < dh; c++) d += Q[p][h * dh + c] * K[j][kh * dh + c];
                        scs[j] = d * sc_scale;
                        if (scs[j] > mx) mx = scs[j];
                    }
                    double sm = 0.0;
                    for (int j = 0; j < n_pos; j++) { scs[j] = exp(scs[j] - mx); sm += scs[j]; }
                    for (int c = 0; c < dh; c++) {
                        double acc = 0.0;
                        for (int j = 0; j < n_pos; j++) acc += (scs[j] / sm) * V[j][kh * dh + c];
                        ao[h * dh + c] = acc;
                    }
                }
                ref_matvec(of[l], H, H, ao, oo);
                for (int c = 0; c < H; c++) hid[p][c] += oo[c];
            }
        }

        /* SwiGLU FFN */
        for (int p = 0; p < n_pos; p++) {
            double n2[64], g[128], u[128], dn[64];
            ref_rmsnorm(hid[p], ln2_w[l], H, eps, n2);
            ref_matvec(fgf[l], FF, H, n2, g);
            ref_matvec(fuf[l], FF, H, n2, u);
            for (int c = 0; c < FF; c++) g[c] = (g[c] / (1.0 + exp(-g[c]))) * u[c];
            ref_matvec(fdf[l], H, FF, g, dn);
            for (int c = 0; c < H; c++) hid[p][c] += dn[c];
        }
    }

    for (int p = 0; p < n_pos; p++) {
        ref_rmsnorm(hid[p], post_ln_w, H, eps, hid[p]);
        /* Per-patch LayerNorm(1e-6) BEFORE 2x2 merge */
        double mean = 0.0;
        for (int c = 0; c < H; c++) mean += hid[p][c];
        mean /= (double)H;
        double var = 0.0;
        for (int c = 0; c < H; c++) { double d = hid[p][c] - mean; var += d * d; }
        double inv = 1.0 / sqrt(var / (double)H + 1e-6);
        for (int c = 0; c < H; c++) hid[p][c] = (hid[p][c] - mean) * inv * (double)mm_in_w[c] + (double)mm_in_b[c];
    }

    double ref_out[6 * 80];
    for (int oy = 0; oy < out_y; oy++) {
        for (int ox = 0; ox < out_x; ox++) {
            double merged[256], m0[96], m2[80];
            int slot = 0;
            for (int dy = 0; dy < nm; dy++) {
                for (int dx = 0; dx < nm; dx++) {
                    int pos = (oy * nm + dy) * nx + (ox * nm + dx);
                    for (int c = 0; c < H; c++) merged[slot * H + c] = hid[pos][c];
                    slot++;
                }
            }
            ref_matvec(mm0_f, mid0, merged_dim, merged, m0);
            for (int c = 0; c < mid0; c++) m0[c] = ref_gelu_erf(m0[c] + (double)mm0_bias[c]);
            ref_matvec(mm2_f, proj_dim, mid0, m0, m2);
            int o = oy * out_x + ox;
            for (int c = 0; c < proj_dim; c++) ref_out[o * proj_dim + c] = m2[c] + (double)mm2_bias[c];
        }
    }

    double max_err = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
    for (int i = 0; i < n_out * proj_dim; i++) {
        double a = (double)got[i], b = ref_out[i];
        double e = fabs(a - b);
        if (e > max_err) max_err = e;
        dot += a * b; na += a * a; nb += b * b;
    }
    double cos_sim = dot / (sqrt(na) * sqrt(nb) + 1e-18);

    free(got);
    free(img_chw); free(patch_w0); free(pre_ln_w); free(post_ln_w);
    free(mm_in_w); free(mm_in_b);
    free(mm0_b); free(mm0_f); free(mm0_bias);
    free(mm2_b); free(mm2_f); free(mm2_bias);
    for (int l = 0; l < nl; l++) {
        free(ln1_w[l]); free(ln2_w[l]); free(qn_w[l]); free(kn_w[l]); free(sp_w[l]);
        free(c2in_b[l]); free(c2in_f[l]); free(c2out_b[l]); free(c2out_f[l]);
        free(qw[l]); free(qf[l]); free(kw[l]); free(kf[l]);
        free(vw[l]); free(vf[l]); free(ow[l]); free(of[l]);
        free(fgw[l]); free(fgf[l]); free(fuw[l]); free(fuf[l]); free(fdw[l]); free(fdf[l]);
    }
    dlclose(dl);

    EXPECT(max_err < 1.5e-2, "lfm3vl vision max_err=%.6f >= 1.5e-2 (cos=%.6f)", max_err, cos_sim);
    EXPECT(cos_sim > 0.99995, "lfm3vl vision cos=%.6f <= 0.99995 (max_err=%.6f)", cos_sim, max_err);
    return 0;
}

int test_v4_attn_parity(void) {
    /* Verify M=2,3,4,5,8,16 FP16 attention matches M=1 across the 128-token tile boundary and SWA (with & without sinks). */
    const int NH = 8, NKV = 2, HD = 64, TMAX = 192;
    const float scale = 1.0f / sqrtf((float)HD);
    uint32_t rng = 0xA77E1234u;

    float *q_all = gl_make_f32(&rng, (size_t)TMAX * NH * HD, 1.0f);
    float *k_f32 = gl_make_f32(&rng, (size_t)TMAX * NKV * HD, 1.0f);
    float *v_f32 = gl_make_f32(&rng, (size_t)TMAX * NKV * HD, 1.0f);
    uint16_t *k_f16 = (uint16_t *)malloc((size_t)TMAX * NKV * HD * sizeof(uint16_t));
    uint16_t *v_f16 = (uint16_t *)malloc((size_t)TMAX * NKV * HD * sizeof(uint16_t));
    EXPECT(q_all && k_f32 && v_f32 && k_f16 && v_f16, "alloc v4_attn_parity buffers");
    for (size_t i = 0; i < (size_t)TMAX * NKV * HD; i++) {
        __fp16 kh = (__fp16)k_f32[i], vh = (__fp16)v_f32[i];
        memcpy(&k_f16[i], &kh, 2);
        memcpy(&v_f16[i], &vh, 2);
    }

    float *ref = (float *)calloc((size_t)16 * NH * HD, sizeof(float));
    float *got = (float *)calloc((size_t)16 * NH * HD, sizeof(float));
    EXPECT(ref && got, "alloc v4_attn_parity outputs");

    TriPiRuntimeConfig rcfg;
    memset(&rcfg, 0, sizeof(rcfg));
    rcfg.abi_version  = TRIPI_V4_ABI_VERSION;
    rcfg.struct_size  = sizeof(rcfg);
    rcfg.worker_count = 4;
    for (int i = 0; i < TRIPI_V4_MAX_THREADS; i++) rcfg.cpu_ids[i] = -1;
    TriPiRuntime *rt = NULL;
    EXPECT(tripi_runtime_create(&rcfg, &rt) == TRIPI_OK && rt != NULL, "alloc v4_attn_parity runtime");

    const struct { int pos0; int swa; int sinks; const char *name; } cases[] = {
        { 120,  0, 0, "causal_tile128_boundary" },
        { 140,  0, 0, "causal_past_128" },
        {  60, 64, 0, "swa64_straddle_nosink" },
        {  60, 64, 4, "swa64_straddle_sink4" },
    };
    const int ms[] = { 2, 3, 4, 5, 8, 16 };

    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ci++) {
        const int pos0 = cases[ci].pos0;
        const int swa  = cases[ci].swa;
        const int sk   = cases[ci].sinks;
        for (int t = 0; t < 16; t++) {
            int rc = tripi_v4_attn_f16_run_masked(
                rt, q_all + (size_t)(pos0 + t) * NH * HD, k_f16, v_f16,
                ref + (size_t)t * NH * HD, NH, NKV, HD, 1, pos0 + t,
                swa, scale, sk, 0, 0, NULL);
            EXPECT(rc == 0, "M=1 attn failed on %s t=%d", cases[ci].name, t);
        }
        for (size_t mi = 0; mi < sizeof(ms) / sizeof(ms[0]); mi++) {
            const int M = ms[mi];
            int rc = tripi_v4_attn_f16_run_masked(
                rt, q_all + (size_t)pos0 * NH * HD, k_f16, v_f16,
                got, NH, NKV, HD, M, pos0, swa, scale, sk, 0, 0, NULL);
            EXPECT(rc == 0, "M=%d attn failed on %s", M, cases[ci].name);
            float max_err = 0.0f;
            for (int i = 0; i < M * NH * HD; i++) {
                float e = fabsf(got[i] - ref[i]);
                if (e > max_err) max_err = e;
            }
            EXPECT(max_err <= 1e-6f, "v4_attn_parity %s M=%d max_err=%.3e > 1e-6",
                   cases[ci].name, M, max_err);
        }
    }

    tripi_runtime_destroy(rt);

    free(ref); free(got); free(q_all); free(k_f32); free(v_f32); free(k_f16); free(v_f16);
    return 0;
}
