/*
 * tripi_pixel_q8.inc - Q8_0 (group-32 symmetric INT8) weight packing & ARMv9.2
 * SDOT (M=1) + I8MM SMMLA (M>=2) kernels for pixelLM-10M.
 *
 * Included directly by csrc/tripi_pixel.c.
 *
 * Padding invariants:
 *   - K is padded up to a multiple of 32 (e.g., global W3 K=1232 -> K_pad=1248).
 *   - N is padded up to a multiple of 4 (e.g., channel heads N=257 -> N_pad=264).
 *   - Scales are stored in 4-row-interleaved layout: ws[(n/4)*ng*4 + g*4 + (n%4)]
 *     so 4-row SDOT and SMMLA inner loops load all 4 row scales in a single vld1q_f32.
 */

typedef struct {
    int32_t  N;      /* logical output rows */
    int32_t  N_pad;  /* padded output rows (multiple of 4 or 8) */
    int32_t  K;      /* logical input cols */
    int32_t  K_pad;  /* padded input cols (multiple of 32) */
    int32_t  ng;     /* K_pad / 32 */
    int8_t  *wq;     /* [N_pad, K_pad] */
    float   *ws;     /* [(N_pad / 4) * ng * 4] 4-row-interleaved group scales */
} PxQ8Mat;

static int px_q8_pack_bf16(const uint16_t *src_bf16, int N, int K, int n_align, PxQ8Mat *out) {
    memset(out, 0, sizeof(*out));
    int N_pad = (N + n_align - 1) / n_align * n_align;
    int K_pad = (K + 31) & ~31;
    int ng = K_pad / 32;

    out->N = N;
    out->N_pad = N_pad;
    out->K = K;
    out->K_pad = K_pad;
    out->ng = ng;
    out->wq = (int8_t *)px_alloc_aligned((size_t)N_pad * (size_t)K_pad);
    out->ws = (float *)px_alloc_aligned((size_t)(N_pad / 4) * (size_t)ng * 4u * sizeof(float));
    if (!out->wq || !out->ws) {
        free(out->wq);
        free(out->ws);
        memset(out, 0, sizeof(*out));
        return -1;
    }

    for (int n = 0; n < N; n++) {
        const uint16_t *row_bf = src_bf16 + (size_t)n * (size_t)K;
        int8_t *row_q = out->wq + (size_t)n * (size_t)K_pad;
        int n4 = n / 4;
        int nr = n & 3;
        float *ws_base = out->ws + (size_t)n4 * (size_t)ng * 4u;

        for (int g = 0; g < ng; g++) {
            int k0 = g * 32;
            float vals[32];
            float amax = 0.0f;
            for (int j = 0; j < 32; j++) {
                int k = k0 + j;
                float v = (k < K) ? px_bf16_to_f32(row_bf[k]) : 0.0f;
                vals[j] = v;
                float av = fabsf(v);
                if (av > amax) amax = av;
            }
            float scale = amax / 127.0f;
            float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            ws_base[(size_t)g * 4u + (size_t)nr] = scale;
            for (int j = 0; j < 32; j++) {
                int q = (int)lrintf(vals[j] * inv);
                if (q > 127) q = 127;
                if (q < -127) q = -127;
                row_q[k0 + j] = (int8_t)q;
            }
        }
    }
    return 0;
}

static void px_q8_free(PxQ8Mat *m) {
    free(m->wq);
    free(m->ws);
    memset(m, 0, sizeof(*m));
}

/* Dynamically quantize x[0..K-1] into Q8_0 (zero-padding K..K_pad-1). */
static inline void px_quant_x_q8_0(const float * restrict x, int K, int K_pad,
                                   int8_t * restrict xq, float * restrict xs) {
    int ng = K_pad / 32;
#if defined(__aarch64__) && defined(__ARM_NEON)
    int full_g = K / 32;
    for (int g = 0; g < full_g; g++) {
        const float *xg = x + g * 32;
        float32x4_t v0 = vld1q_f32(xg +  0), v1 = vld1q_f32(xg +  4);
        float32x4_t v2 = vld1q_f32(xg +  8), v3 = vld1q_f32(xg + 12);
        float32x4_t v4 = vld1q_f32(xg + 16), v5 = vld1q_f32(xg + 20);
        float32x4_t v6 = vld1q_f32(xg + 24), v7 = vld1q_f32(xg + 28);
        float32x4_t m0 = vmaxq_f32(vmaxq_f32(vabsq_f32(v0), vabsq_f32(v1)),
                                   vmaxq_f32(vabsq_f32(v2), vabsq_f32(v3)));
        float32x4_t m1 = vmaxq_f32(vmaxq_f32(vabsq_f32(v4), vabsq_f32(v5)),
                                   vmaxq_f32(vabsq_f32(v6), vabsq_f32(v7)));
        float amax = vmaxvq_f32(vmaxq_f32(m0, m1));
        float scale = amax / 127.0f;
        float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        xs[g] = scale;
        float32x4_t vi = vdupq_n_f32(inv);
        int16x8_t q01 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(v0, vi))),
                                     vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(v1, vi))));
        int16x8_t q23 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(v2, vi))),
                                     vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(v3, vi))));
        int16x8_t q45 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(v4, vi))),
                                     vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(v5, vi))));
        int16x8_t q67 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(v6, vi))),
                                     vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(v7, vi))));
        vst1q_s8(xq + g * 32,      vcombine_s8(vqmovn_s16(q01), vqmovn_s16(q23)));
        vst1q_s8(xq + g * 32 + 16, vcombine_s8(vqmovn_s16(q45), vqmovn_s16(q67)));
    }
    for (int g = full_g; g < ng; g++) {
        int k0 = g * 32;
        float vals[32];
        float amax = 0.0f;
        for (int j = 0; j < 32; j++) {
            float v = (k0 + j < K) ? x[k0 + j] : 0.0f;
            vals[j] = v;
            float av = fabsf(v);
            if (av > amax) amax = av;
        }
        xs[g] = amax / 127.0f;
        float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        for (int j = 0; j < 32; j++) {
            int q = (int)lrintf(vals[j] * inv);
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            xq[k0 + j] = (int8_t)q;
        }
    }
#else
    for (int g = 0; g < ng; g++) {
        int k0 = g * 32;
        float vals[32];
        float amax = 0.0f;
        for (int j = 0; j < 32; j++) {
            float v = (k0 + j < K) ? x[k0 + j] : 0.0f;
            vals[j] = v;
            float av = fabsf(v);
            if (av > amax) amax = av;
        }
        xs[g] = amax / 127.0f;
        float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        for (int j = 0; j < 32; j++) {
            int q = (int)lrintf(vals[j] * inv);
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            xq[k0 + j] = (int8_t)q;
        }
    }
#endif
}

/* Fused RMSNorm + AdaLN modulation + Q8_0 activation quantization */
static inline void px_rmsnorm_mod_q8_0(const float * restrict x, const float * restrict w,
                                       const float * restrict shift, const float * restrict scale,
                                       int dim, int8_t * restrict xq, float * restrict xs) {
    float tmp[PX_MAX_GD] __attribute__((aligned(64)));
    float ss = 0.0f;
#if defined(__aarch64__) && defined(__ARM_NEON)
    float32x4_t acc = vdupq_n_f32(0.0f);
    for (int i = 0; i < dim; i += 4) {
        float32x4_t v = vld1q_f32(x + i);
        acc = vfmaq_f32(acc, v, v);
    }
    ss = vaddvq_f32(acc);
    float32x4_t vinv = vdupq_n_f32(1.0f / sqrtf(ss / (float)dim + PX_RMS_EPS));
    float32x4_t vone = vdupq_n_f32(1.0f);
    for (int i = 0; i < dim; i += 4) {
        float32x4_t xn = vmulq_f32(vmulq_f32(vld1q_f32(x + i), vinv), vld1q_f32(w + i));
        vst1q_f32(tmp + i, vfmaq_f32(vld1q_f32(shift + i), xn, vaddq_f32(vone, vld1q_f32(scale + i))));
    }
#else
    for (int i = 0; i < dim; i++) ss += x[i] * x[i];
    float inv = 1.0f / sqrtf(ss / (float)dim + PX_RMS_EPS);
    for (int i = 0; i < dim; i++) {
        tmp[i] = ((x[i] * inv) * w[i]) * (1.0f + scale[i]) + shift[i];
    }
#endif
    px_quant_x_q8_0(tmp, dim, (dim + 31) & ~31, xq, xs);
}

/* Row-sliced Q8_0 SDOT matvec (M=1), r0 and r1 are multiples of 4 (up to N_pad). */
static void px_q8_matvec_rows(const PxQ8Mat * restrict wm, const float * restrict bias,
                              const int8_t * restrict xq, const float * restrict xs,
                              float * restrict y, int r0, int r1) {
    int K_pad = wm->K_pad;
    int ng = wm->ng;
    int N_log = wm->N;
#if defined(__ARM_FEATURE_DOTPROD)
    for (int n = r0; n < r1; n += 4) {
        const int8_t *w0 = wm->wq + (size_t)(n + 0) * (size_t)K_pad;
        const int8_t *w1 = wm->wq + (size_t)(n + 1) * (size_t)K_pad;
        const int8_t *w2 = wm->wq + (size_t)(n + 2) * (size_t)K_pad;
        const int8_t *w3 = wm->wq + (size_t)(n + 3) * (size_t)K_pad;
        const float  *ws = wm->ws + (size_t)(n / 4) * (size_t)ng * 4u;
        float32x4_t acc = vdupq_n_f32(0.0f);
        for (int g = 0; g < ng; g++) {
            int k = g * 32;
            int8x16_t x0 = vld1q_s8(xq + k);
            int8x16_t x1 = vld1q_s8(xq + k + 16);
            int32x4_t d0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(w0 + k), x0), vld1q_s8(w0 + k + 16), x1);
            int32x4_t d1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(w1 + k), x0), vld1q_s8(w1 + k + 16), x1);
            int32x4_t d2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(w2 + k), x0), vld1q_s8(w2 + k + 16), x1);
            int32x4_t d3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(w3 + k), x0), vld1q_s8(w3 + k + 16), x1);
            int32x4_t s0123 = vpaddq_s32(vpaddq_s32(d0, d1), vpaddq_s32(d2, d3));
            float32x4_t sc = vmulq_f32(vld1q_f32(ws + (size_t)g * 4u), vdupq_n_f32(xs[g]));
            acc = vfmaq_f32(acc, vcvtq_f32_s32(s0123), sc);
        }
        if (n + 4 <= N_log) {
            if (bias) acc = vaddq_f32(acc, vld1q_f32(bias + n));
            vst1q_f32(y + n, acc);
        } else {
            float tmp[4];
            vst1q_f32(tmp, acc);
            for (int j = 0; j < 4 && n + j < N_log; j++) {
                y[n + j] = tmp[j] + (bias ? bias[n + j] : 0.0f);
            }
        }
    }
#else
    for (int n = r0; n < r1 && n < N_log; n++) {
        const int8_t *wn = wm->wq + (size_t)n * (size_t)K_pad;
        const float *ws_base = wm->ws + (size_t)(n / 4) * (size_t)ng * 4u;
        int nr = n & 3;
        float acc = 0.0f;
        for (int g = 0; g < ng; g++) {
            int k = g * 32;
            int32_t dot = 0;
            for (int j = 0; j < 32; j++) dot += (int32_t)wn[k + j] * (int32_t)xq[k + j];
            acc += (float)dot * ws_base[(size_t)g * 4u + (size_t)nr] * xs[g];
        }
        y[n] = acc + (bias ? bias[n] : 0.0f);
    }
#endif
}

/* Fused Q8_0 SDOT SwiGLU w12 slice: computes swiglu[i] = silu(g[i]) * v[i] for i in [r0, r1) */
static void px_q8_swiglu_w12_rows(const PxQ8Mat * restrict wm,
                                  const int8_t * restrict xq, const float * restrict xs,
                                  float * restrict swiglu, int r0, int r1, int inter) {
    int K_pad = wm->K_pad;
    int ng = wm->ng;
#if defined(__ARM_FEATURE_DOTPROD)
    for (int i = r0; i < r1; i += 4) {
        const int8_t *g0 = wm->wq + (size_t)(i + 0) * (size_t)K_pad;
        const int8_t *g1 = wm->wq + (size_t)(i + 1) * (size_t)K_pad;
        const int8_t *g2 = wm->wq + (size_t)(i + 2) * (size_t)K_pad;
        const int8_t *g3 = wm->wq + (size_t)(i + 3) * (size_t)K_pad;
        const float  *wsg = wm->ws + (size_t)(i / 4) * (size_t)ng * 4u;

        int vi = inter + i;
        const int8_t *v0 = wm->wq + (size_t)(vi + 0) * (size_t)K_pad;
        const int8_t *v1 = wm->wq + (size_t)(vi + 1) * (size_t)K_pad;
        const int8_t *v2 = wm->wq + (size_t)(vi + 2) * (size_t)K_pad;
        const int8_t *v3 = wm->wq + (size_t)(vi + 3) * (size_t)K_pad;
        const float  *wsv = wm->ws + (size_t)(vi / 4) * (size_t)ng * 4u;

        float32x4_t acc_g = vdupq_n_f32(0.0f);
        float32x4_t acc_v = vdupq_n_f32(0.0f);
        for (int g = 0; g < ng; g++) {
            int k = g * 32;
            int8x16_t x0 = vld1q_s8(xq + k);
            int8x16_t x1 = vld1q_s8(xq + k + 16);
            float32x4_t vxs = vdupq_n_f32(xs[g]);

            int32x4_t dg0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(g0 + k), x0), vld1q_s8(g0 + k + 16), x1);
            int32x4_t dg1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(g1 + k), x0), vld1q_s8(g1 + k + 16), x1);
            int32x4_t dg2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(g2 + k), x0), vld1q_s8(g2 + k + 16), x1);
            int32x4_t dg3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(g3 + k), x0), vld1q_s8(g3 + k + 16), x1);
            int32x4_t sg = vpaddq_s32(vpaddq_s32(dg0, dg1), vpaddq_s32(dg2, dg3));
            acc_g = vfmaq_f32(acc_g, vcvtq_f32_s32(sg), vmulq_f32(vld1q_f32(wsg + (size_t)g * 4u), vxs));

            int32x4_t dv0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(v0 + k), x0), vld1q_s8(v0 + k + 16), x1);
            int32x4_t dv1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(v1 + k), x0), vld1q_s8(v1 + k + 16), x1);
            int32x4_t dv2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(v2 + k), x0), vld1q_s8(v2 + k + 16), x1);
            int32x4_t dv3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(v3 + k), x0), vld1q_s8(v3 + k + 16), x1);
            int32x4_t sv = vpaddq_s32(vpaddq_s32(dv0, dv1), vpaddq_s32(dv2, dv3));
            acc_v = vfmaq_f32(acc_v, vcvtq_f32_s32(sv), vmulq_f32(vld1q_f32(wsv + (size_t)g * 4u), vxs));
        }
        float tg[4], tv[4];
        vst1q_f32(tg, acc_g);
        vst1q_f32(tv, acc_v);
        for (int j = 0; j < 4; j++) swiglu[i + j] = px_silu(tg[j]) * tv[j];
    }
#else
    for (int i = r0; i < r1; i++) {
        const int8_t *gn = wm->wq + (size_t)i * (size_t)K_pad;
        const int8_t *vn = wm->wq + (size_t)(inter + i) * (size_t)K_pad;
        const float *wsg = wm->ws + (size_t)(i / 4) * (size_t)ng * 4u;
        const float *wsv = wm->ws + (size_t)((inter + i) / 4) * (size_t)ng * 4u;
        int gr = i & 3, vr = (inter + i) & 3;
        float ag = 0.0f, av = 0.0f;
        for (int g = 0; g < ng; g++) {
            int k = g * 32;
            int32_t dg = 0, dv = 0;
            for (int j = 0; j < 32; j++) {
                int32_t xj = (int32_t)xq[k + j];
                dg += (int32_t)gn[k + j] * xj;
                dv += (int32_t)vn[k + j] * xj;
            }
            ag += (float)dg * wsg[(size_t)g * 4u + (size_t)gr] * xs[g];
            av += (float)dv * wsv[(size_t)g * 4u + (size_t)vr] * xs[g];
        }
        swiglu[i] = px_silu(ag) * av;
    }
#endif
}

/* ---- ARMv9.2 I8MM SMMLA Batched GEMM (M >= 2) ---- */

/* Pack M quantized activation vectors xq[M][K_pad] into SMMLA 2x8 pairs:
 * x_pairs[mp][g][4] of int8x16_t, where mp = 0..(M+1)/2 - 1. */
static inline void px_q8_pack_x_pairs(const int8_t *xq_mat, int M, int K_pad,
                                      int8_t *x_pairs) {
    int ng = K_pad / 32;
    int mpairs = (M + 1) / 2;
    for (int mp = 0; mp < mpairs; mp++) {
        int m0 = 2 * mp;
        int m1 = (m0 + 1 < M) ? (m0 + 1) : m0;
        const int8_t *r0 = xq_mat + (size_t)m0 * (size_t)K_pad;
        const int8_t *r1 = xq_mat + (size_t)m1 * (size_t)K_pad;
        int8_t *dst = x_pairs + (size_t)mp * (size_t)ng * 64u;
        for (int g = 0; g < ng; g++) {
            int k = g * 32;
            for (int c = 0; c < 4; c++) {
                memcpy(dst + (size_t)g * 64u + (size_t)c * 16u,      r0 + k + c * 8, 8);
                memcpy(dst + (size_t)g * 64u + (size_t)c * 16u + 8u, r1 + k + c * 8, 8);
            }
        }
    }
}

/* Row-sliced Q8_0 I8MM SMMLA GEMM: Y[M, N_log] = X[M, K_pad] @ W[N_pad, K_pad]^T + bias[N_log]
 * Computes rows [r0, r1) (multiples of 4) for arbitrary M, keeping each 4-row weight strip
 * in L1 across all M-tiles (no repeated weight streaming!). */
static void px_q8_gemm_smmla_rows(const PxQ8Mat * restrict wm, const float * restrict bias,
                                  const int8_t * restrict x_pairs, const float * restrict xs_mat,
                                  float * restrict y_mat, int M, int r0, int r1) {
    int K_pad = wm->K_pad;
    int ng = wm->ng;
    int N_log = wm->N;
    int mpairs = (M + 1) / 2;

#if defined(__ARM_FEATURE_MATMUL_INT8)
    for (int n = r0; n < r1; n += 4) {
        const int8_t *w0 = wm->wq + (size_t)(n + 0) * (size_t)K_pad;
        const int8_t *w1 = wm->wq + (size_t)(n + 1) * (size_t)K_pad;
        const int8_t *w2 = wm->wq + (size_t)(n + 2) * (size_t)K_pad;
        const int8_t *w3 = wm->wq + (size_t)(n + 3) * (size_t)K_pad;
        const float  *ws = wm->ws + (size_t)(n / 4) * (size_t)ng * 4u;

        float b0 = (bias && n + 0 < N_log) ? bias[n + 0] : 0.0f;
        float b1 = (bias && n + 1 < N_log) ? bias[n + 1] : 0.0f;
        float b2 = (bias && n + 2 < N_log) ? bias[n + 2] : 0.0f;
        float b3 = (bias && n + 3 < N_log) ? bias[n + 3] : 0.0f;

        for (int mp_base = 0; mp_base < mpairs; mp_base += 4) {
            int cur_mp = mpairs - mp_base;
            if (cur_mp > 4) cur_mp = 4;
            int m_base = mp_base * 2;
            int m_end = m_base + cur_mp * 2;
            if (m_end > M) m_end = M;
            int cur_M = m_end - m_base;

            const int8_t *xp0 = x_pairs + (size_t)(mp_base + 0) * (size_t)ng * 64u;
            const int8_t *xp1 = (cur_mp >= 2) ? (xp0 + (size_t)ng * 64u) : xp0;
            const int8_t *xp2 = (cur_mp >= 3) ? (xp1 + (size_t)ng * 64u) : xp0;
            const int8_t *xp3 = (cur_mp >= 4) ? (xp2 + (size_t)ng * 64u) : xp0;

            float32x4_t f0a = vdupq_n_f32(0.0f), f0b = vdupq_n_f32(0.0f);
            float32x4_t f1a = vdupq_n_f32(0.0f), f1b = vdupq_n_f32(0.0f);
            float32x4_t f2a = vdupq_n_f32(0.0f), f2b = vdupq_n_f32(0.0f);
            float32x4_t f3a = vdupq_n_f32(0.0f), f3b = vdupq_n_f32(0.0f);

            const float *xs00 = xs_mat + (size_t)(m_base + 0) * (size_t)ng;
            const float *xs01 = (m_base + 1 < M) ? (xs00 + ng) : xs00;
            const float *xs10 = (cur_mp >= 2) ? (xs_mat + (size_t)(m_base + 2) * (size_t)ng) : xs00;
            const float *xs11 = (m_base + 3 < M) ? (xs10 + ng) : xs10;
            const float *xs20 = (cur_mp >= 3) ? (xs_mat + (size_t)(m_base + 4) * (size_t)ng) : xs00;
            const float *xs21 = (m_base + 5 < M) ? (xs20 + ng) : xs20;
            const float *xs30 = (cur_mp >= 4) ? (xs_mat + (size_t)(m_base + 6) * (size_t)ng) : xs00;
            const float *xs31 = (m_base + 7 < M) ? (xs30 + ng) : xs30;

            for (int g = 0; g < ng; g++) {
                int k = g * 32;
                int32x4_t c0a = vdupq_n_s32(0), c0b = vdupq_n_s32(0);
                int32x4_t c1a = vdupq_n_s32(0), c1b = vdupq_n_s32(0);
                int32x4_t c2a = vdupq_n_s32(0), c2b = vdupq_n_s32(0);
                int32x4_t c3a = vdupq_n_s32(0), c3b = vdupq_n_s32(0);

                /* 2x 16-byte loads per weight row -> 4x 8-byte chunks */
                int8x16_t r0l = vld1q_s8(w0 + k),      r0h = vld1q_s8(w0 + k + 16);
                int8x16_t r1l = vld1q_s8(w1 + k),      r1h = vld1q_s8(w1 + k + 16);
                int8x16_t r2l = vld1q_s8(w2 + k),      r2h = vld1q_s8(w2 + k + 16);
                int8x16_t r3l = vld1q_s8(w3 + k),      r3h = vld1q_s8(w3 + k + 16);

                int8x16_t a01_0 = vcombine_s8(vget_low_s8(r0l),  vget_low_s8(r1l));
                int8x16_t a01_1 = vcombine_s8(vget_high_s8(r0l), vget_high_s8(r1l));
                int8x16_t a01_2 = vcombine_s8(vget_low_s8(r0h),  vget_low_s8(r1h));
                int8x16_t a01_3 = vcombine_s8(vget_high_s8(r0h), vget_high_s8(r1h));

                int8x16_t a23_0 = vcombine_s8(vget_low_s8(r2l),  vget_low_s8(r3l));
                int8x16_t a23_1 = vcombine_s8(vget_high_s8(r2l), vget_high_s8(r3l));
                int8x16_t a23_2 = vcombine_s8(vget_low_s8(r2h),  vget_low_s8(r3h));
                int8x16_t a23_3 = vcombine_s8(vget_high_s8(r2h), vget_high_s8(r3h));

                size_t xoff = (size_t)g * 64u;
                int8x16_t b0_0 = vld1q_s8(xp0 + xoff +  0), b0_1 = vld1q_s8(xp0 + xoff + 16);
                int8x16_t b0_2 = vld1q_s8(xp0 + xoff + 32), b0_3 = vld1q_s8(xp0 + xoff + 48);
                c0a = vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(c0a, a01_0, b0_0), a01_1, b0_1), a01_2, b0_2), a01_3, b0_3);
                c0b = vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(c0b, a23_0, b0_0), a23_1, b0_1), a23_2, b0_2), a23_3, b0_3);

                if (cur_mp >= 2) {
                    int8x16_t b1_0 = vld1q_s8(xp1 + xoff +  0), b1_1 = vld1q_s8(xp1 + xoff + 16);
                    int8x16_t b1_2 = vld1q_s8(xp1 + xoff + 32), b1_3 = vld1q_s8(xp1 + xoff + 48);
                    c1a = vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(c1a, a01_0, b1_0), a01_1, b1_1), a01_2, b1_2), a01_3, b1_3);
                    c1b = vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(c1b, a23_0, b1_0), a23_1, b1_1), a23_2, b1_2), a23_3, b1_3);
                }
                if (cur_mp >= 3) {
                    int8x16_t b2_0 = vld1q_s8(xp2 + xoff +  0), b2_1 = vld1q_s8(xp2 + xoff + 16);
                    int8x16_t b2_2 = vld1q_s8(xp2 + xoff + 32), b2_3 = vld1q_s8(xp2 + xoff + 48);
                    c2a = vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(c2a, a01_0, b2_0), a01_1, b2_1), a01_2, b2_2), a01_3, b2_3);
                    c2b = vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(c2b, a23_0, b2_0), a23_1, b2_1), a23_2, b2_2), a23_3, b2_3);
                }
                if (cur_mp >= 4) {
                    int8x16_t b3_0 = vld1q_s8(xp3 + xoff +  0), b3_1 = vld1q_s8(xp3 + xoff + 16);
                    int8x16_t b3_2 = vld1q_s8(xp3 + xoff + 32), b3_3 = vld1q_s8(xp3 + xoff + 48);
                    c3a = vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(c3a, a01_0, b3_0), a01_1, b3_1), a01_2, b3_2), a01_3, b3_3);
                    c3b = vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(c3b, a23_0, b3_0), a23_1, b3_1), a23_2, b3_2), a23_3, b3_3);
                }

                float32x4_t wv = vld1q_f32(ws + (size_t)g * 4u);
                float32x4_t w01 = vzip1q_f32(wv, wv); /* [ws0, ws0, ws1, ws1] */
                float32x4_t w23 = vzip2q_f32(wv, wv); /* [ws2, ws2, ws3, ws3] */

                float32x2_t p0 = vset_lane_f32(xs01[g], vdup_n_f32(xs00[g]), 1);
                float32x4_t sx0 = vcombine_f32(p0, p0);
                f0a = vfmaq_f32(f0a, vcvtq_f32_s32(c0a), vmulq_f32(w01, sx0));
                f0b = vfmaq_f32(f0b, vcvtq_f32_s32(c0b), vmulq_f32(w23, sx0));

                if (cur_mp >= 2) {
                    float32x2_t p1 = vset_lane_f32(xs11[g], vdup_n_f32(xs10[g]), 1);
                    float32x4_t sx1 = vcombine_f32(p1, p1);
                    f1a = vfmaq_f32(f1a, vcvtq_f32_s32(c1a), vmulq_f32(w01, sx1));
                    f1b = vfmaq_f32(f1b, vcvtq_f32_s32(c1b), vmulq_f32(w23, sx1));
                }
                if (cur_mp >= 3) {
                    float32x2_t p2 = vset_lane_f32(xs21[g], vdup_n_f32(xs20[g]), 1);
                    float32x4_t sx2 = vcombine_f32(p2, p2);
                    f2a = vfmaq_f32(f2a, vcvtq_f32_s32(c2a), vmulq_f32(w01, sx2));
                    f2b = vfmaq_f32(f2b, vcvtq_f32_s32(c2b), vmulq_f32(w23, sx2));
                }
                if (cur_mp >= 4) {
                    float32x2_t p3 = vset_lane_f32(xs31[g], vdup_n_f32(xs30[g]), 1);
                    float32x4_t sx3 = vcombine_f32(p3, p3);
                    f3a = vfmaq_f32(f3a, vcvtq_f32_s32(c3a), vmulq_f32(w01, sx3));
                    f3b = vfmaq_f32(f3b, vcvtq_f32_s32(c3b), vmulq_f32(w23, sx3));
                }
            }

            float ta[4][4], tb[4][4];
            vst1q_f32(ta[0], f0a); vst1q_f32(tb[0], f0b);
            if (cur_mp >= 2) { vst1q_f32(ta[1], f1a); vst1q_f32(tb[1], f1b); }
            if (cur_mp >= 3) { vst1q_f32(ta[2], f2a); vst1q_f32(tb[2], f2b); }
            if (cur_mp >= 4) { vst1q_f32(ta[3], f3a); vst1q_f32(tb[3], f3b); }

            for (int m = 0; m < cur_M; m++) {
                int mp_i = m >> 1;
                int lane = m & 1;
                float *ym = y_mat + (size_t)(m_base + m) * (size_t)N_log;
                if (n + 0 < N_log) ym[n + 0] = ta[mp_i][lane]     + b0;
                if (n + 1 < N_log) ym[n + 1] = ta[mp_i][lane + 2] + b1;
                if (n + 2 < N_log) ym[n + 2] = tb[mp_i][lane]     + b2;
                if (n + 3 < N_log) ym[n + 3] = tb[mp_i][lane + 2] + b3;
            }
        }
    }
#else
    /* Portable fallback unpacking x_pairs */
    (void)mpairs;
    for (int m = 0; m < M; m++) {
        int mp = m >> 1;
        int lane = m & 1;
        int8_t xq_tmp[PX_MAX_GINTER + 32];
        const int8_t *xp = x_pairs + (size_t)mp * (size_t)ng * 64u;
        for (int g = 0; g < ng; g++) {
            for (int c = 0; c < 4; c++) {
                memcpy(xq_tmp + g * 32 + c * 8,
                       xp + (size_t)g * 64u + (size_t)c * 16u + (size_t)lane * 8u, 8);
            }
        }
        px_q8_matvec_rows(wm, bias, xq_tmp, xs_mat + (size_t)m * (size_t)ng,
                          y_mat + (size_t)m * (size_t)N_log, r0, r1);
    }
#endif
}
