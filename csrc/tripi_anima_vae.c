/*
 * tripi_anima_vae.c - Wan 2.1 AutoencoderKLWan T=1 2D-Collapsed VAE Decoder.
 *
 * Exact T=1 mathematical collapse of WanCausalConv3d:
 *   - Causal temporal padding pads 2 zeros on the left for T=1 -> only the k_t=2
 *     temporal slice multiplies the single frame (3x fewer FLOPs, bit-exact).
 *   - WanResample upsample3d skips time_conv on the first (only) frame T=1.
 *   - WanRMS_norm uses channel L2-normalization (eps=1e-12) * sqrt(C) * gamma.
 *   - Uses L2-cache-blocked im2col + 4x4 ARMv9.2 NEON SGEMM across pthreads,
 *     plus optional overlapping spatial tiling matching AutoencoderKLWan.tiled_decode.
 */
#define _GNU_SOURCE

#include "tripi_anima.h"
#include "tripi_safetensors.h"
#include "tripi_cpu_topo.h"

#include <math.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#define VAE_HAS_NEON 1
#else
#define VAE_HAS_NEON 0
#endif

#ifdef __ARM_FEATURE_BF16_VECTOR_ARITHMETIC
#include "tripi_arm_bfmmla.h"
#define VAE_HAS_BFMMLA 1
#else
#define VAE_HAS_BFMMLA 0
#endif

static void vae_set_err(char *buf, size_t cap, const char *fmt, ...) {
    if (!buf || cap == 0) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, cap, fmt, ap);
    va_end(ap);
}

static bool vae_file_exists(const char *path) {
    struct stat st;
    return path && stat(path, &st) == 0 && S_ISREG(st.st_mode);
}

static inline float st_elem_to_f32(const TriPiStTensor *t, size_t idx) {
    if (t->dtype == TRIPI_ST_F32) {
        return ((const float *)t->ptr)[idx];
    } else if (t->dtype == TRIPI_ST_BF16) {
        uint32_t bits = (uint32_t)((const uint16_t *)t->ptr)[idx] << 16;
        float f;
        memcpy(&f, &bits, sizeof(f));
        return f;
    } else if (t->dtype == TRIPI_ST_F16) {
        uint16_t h = ((const uint16_t *)t->ptr)[idx];
        uint32_t s = (uint32_t)(h & 0x8000u) << 16;
        uint32_t e = (h >> 10) & 0x1Fu;
        uint32_t m = h & 0x3FFu;
        uint32_t fbits;
        if (e == 0) {
            if (m == 0) fbits = s;
            else {
                e = 1;
                while ((m & 0x400u) == 0) { m <<= 1; e--; }
                m &= 0x3FFu;
                fbits = s | ((e + 112u) << 23) | (m << 13);
            }
        } else if (e == 31) {
            fbits = s | 0x7F800000u | (m << 13);
        } else {
            fbits = s | ((e + 112u) << 23) | (m << 13);
        }
        float f;
        memcpy(&f, &fbits, sizeof(f));
        return f;
    }
    return 0.0f;
}

static float *alloc_f32_aligned(size_t count) {
    void *p = NULL;
    size_t bytes = count * sizeof(float);
    if (bytes == 0) bytes = 64;
    if (posix_memalign(&p, 64, bytes) != 0) return NULL;
    return (float *)p;
}

/* =========================================================================
 * Wan 2.1 Decoder Weight Structures
 * ========================================================================= */

typedef struct {
    int    cout;
    int    cin;
    int    kh;
    int    kw;
    int    k_pad;
    float *w; /* [cout, cin * kh * kw] */
#if VAE_HAS_BFMMLA
    bfloat16_t *w_bf16; /* [cout, k_pad] pre-packed BF16 for vbfmmlaq_f32 */
#endif
    float *b; /* [cout] */
} Conv2dW;

typedef struct {
    int     in_ch;
    int     out_ch;
    float  *norm1_g;
    Conv2dW conv1;
    float  *norm2_g;
    Conv2dW conv2;
    bool    has_shortcut;
    Conv2dW shortcut;
} ResBlockW;

typedef struct {
    int     dim;
    float  *norm_g;
    Conv2dW to_qkv;
    Conv2dW proj;
} AttnBlockW;

typedef struct {
    ResBlockW resnets[3];
    bool      has_upsampler;
    Conv2dW   upsample_conv;
} UpBlockW;

struct TriPiAnimaVae {
    int        n_threads;
    float      latents_mean[16];
    float      latents_std[16];

    Conv2dW    post_quant_conv;
    Conv2dW    conv_in;

    ResBlockW  mid_res0;
    AttnBlockW mid_attn;
    ResBlockW  mid_res1;

    UpBlockW   up[4];

    float     *norm_out_g;
    Conv2dW    conv_out;
};

static const float WAN_LATENTS_MEAN[16] = {
    -0.7571f, -0.7089f, -0.9113f,  0.1075f,
    -0.1745f,  0.9653f, -0.1517f,  1.5508f,
     0.4134f, -0.0715f,  0.5517f, -0.3632f,
    -0.1922f, -0.9497f,  0.2503f, -0.2921f
};

static const float WAN_LATENTS_STD[16] = {
    2.8184f, 1.4541f, 2.3275f, 2.6558f,
    1.2196f, 1.7708f, 2.6052f, 2.0743f,
    3.2687f, 2.1526f, 2.8652f, 1.5579f,
    1.6382f, 1.1253f, 2.8251f, 1.9160f
};

static void conv2d_free(Conv2dW *c) {
    free(c->w); c->w = NULL;
#if VAE_HAS_BFMMLA
    free(c->w_bf16); c->w_bf16 = NULL;
#endif
    free(c->b); c->b = NULL;
}

static void resblock_free(ResBlockW *r) {
    free(r->norm1_g); r->norm1_g = NULL;
    conv2d_free(&r->conv1);
    free(r->norm2_g); r->norm2_g = NULL;
    conv2d_free(&r->conv2);
    if (r->has_shortcut) conv2d_free(&r->shortcut);
}

/* Load a 1D/ND gamma tensor of length C into FP32 */
static float *load_gamma(const TriPiSafetensors *st, const char *name, int C, char *err, size_t err_cap) {
    const TriPiStTensor *t = tripi_st_find(st, name);
    if (!t || (int)t->n_elems != C) {
        vae_set_err(err, err_cap, "missing or invalid VAE gamma tensor: %s", name);
        return NULL;
    }
    float *out = alloc_f32_aligned((size_t)C);
    if (!out) return NULL;
    for (int i = 0; i < C; i++) out[i] = st_elem_to_f32(t, (size_t)i);
    return out;
}

/* Load a Conv2d ([Cout, Cin, kh, kw]) OR CausalConv3d ([Cout, Cin, kt, kh, kw])
 * taking the exact T=1 temporal slice k_t = kt - 1 (i.e. k_t=2 for kt=3, k_t=0 for kt=1). */
static int load_conv_t1(
    const TriPiSafetensors *st,
    const char *w_name,
    const char *b_name,
    int exp_cout, int exp_cin, int exp_k,
    Conv2dW *out,
    char *err, size_t err_cap
) {
    const TriPiStTensor *tw = tripi_st_find(st, w_name);
    const TriPiStTensor *tb = tripi_st_find(st, b_name);
    if (!tw || !tb) {
        vae_set_err(err, err_cap, "missing VAE conv tensor: %s / %s", w_name, b_name);
        return -1;
    }
    int cout = 0, cin = 0, kt = 1, kh = 0, kw = 0;
    if (tw->ndims == 5) {
        cout = (int)tw->dims[0];
        cin  = (int)tw->dims[1];
        kt   = (int)tw->dims[2];
        kh   = (int)tw->dims[3];
        kw   = (int)tw->dims[4];
    } else if (tw->ndims == 4) {
        cout = (int)tw->dims[0];
        cin  = (int)tw->dims[1];
        kt   = 1;
        kh   = (int)tw->dims[2];
        kw   = (int)tw->dims[3];
    } else {
        vae_set_err(err, err_cap, "unexpected ndims=%d for %s", tw->ndims, w_name);
        return -1;
    }
    if (cout != exp_cout || cin != exp_cin || kh != exp_k || kw != exp_k || (int)tb->n_elems != cout) {
        vae_set_err(err, err_cap, "shape mismatch for %s: got [%d,%d,%d,%d,%d] expected [%d,%d,*,%d,%d]",
                    w_name, cout, cin, kt, kh, kw, exp_cout, exp_cin, exp_k, exp_k);
        return -1;
    }

    size_t k2 = (size_t)kh * (size_t)kw;
    float *w = alloc_f32_aligned((size_t)cout * (size_t)cin * k2);
    float *b = alloc_f32_aligned((size_t)cout);
    if (!w || !b) {
        free(w); free(b);
        return -1;
    }

    int t_slice = kt - 1; /* k_t = 2 for kt=3 (causal left-zero pad), 0 for kt=1 */
    for (int oc = 0; oc < cout; oc++) {
        b[oc] = st_elem_to_f32(tb, (size_t)oc);
        for (int ic = 0; ic < cin; ic++) {
            size_t src_base = (((size_t)oc * (size_t)cin + (size_t)ic) * (size_t)kt + (size_t)t_slice) * k2;
            size_t dst_base = ((size_t)oc * (size_t)cin + (size_t)ic) * k2;
            for (size_t s = 0; s < k2; s++) {
                w[dst_base + s] = st_elem_to_f32(tw, src_base + s);
            }
        }
    }

    int K = cin * (int)k2;
    int k_pad = (K + 3) & ~3;
    out->cout  = cout;
    out->cin   = cin;
    out->kh    = kh;
    out->kw    = kw;
    out->k_pad = k_pad;
    out->w     = w;
    out->b     = b;
#if VAE_HAS_BFMMLA
    {
        void *p = NULL;
        size_t bytes = (size_t)cout * (size_t)k_pad * sizeof(bfloat16_t);
        if (bytes == 0) bytes = 64;
        if (posix_memalign(&p, 64, bytes) != 0) {
            free(w); free(b);
            out->w = NULL; out->b = NULL;
            return -1;
        }
        bfloat16_t *wb = (bfloat16_t *)p;
        memset(wb, 0, bytes);
        for (int oc = 0; oc < cout; oc++) {
            const float *src = w + (size_t)oc * (size_t)K;
            bfloat16_t  *dst = wb + (size_t)oc * (size_t)k_pad;
            int k = 0;
            for (; k + 4 <= K; k += 4) {
                vst1_bf16(dst + k, vcvt_bf16_f32(vld1q_f32(src + k)));
            }
            for (; k < K; k++) {
                float tmp[4] = { src[k], 0.0f, 0.0f, 0.0f };
                bfloat16_t bt[4];
                vst1_bf16(bt, vcvt_bf16_f32(vld1q_f32(tmp)));
                dst[k] = bt[0];
            }
        }
        out->w_bf16 = wb;
        free(w);
        out->w = NULL;
    }
#endif
    return 0;
}

static int load_resblock(
    const TriPiSafetensors *st,
    const char *prefix,
    int in_ch, int out_ch,
    ResBlockW *r,
    char *err, size_t err_cap
) {
    char k1[256], k2[256];
    r->in_ch = in_ch;
    r->out_ch = out_ch;
    r->has_shortcut = (in_ch != out_ch);

    snprintf(k1, sizeof(k1), "%s.norm1.gamma", prefix);
    r->norm1_g = load_gamma(st, k1, in_ch, err, err_cap);
    if (!r->norm1_g) return -1;

    snprintf(k1, sizeof(k1), "%s.conv1.weight", prefix);
    snprintf(k2, sizeof(k2), "%s.conv1.bias", prefix);
    if (load_conv_t1(st, k1, k2, out_ch, in_ch, 3, &r->conv1, err, err_cap) != 0) return -1;

    snprintf(k1, sizeof(k1), "%s.norm2.gamma", prefix);
    r->norm2_g = load_gamma(st, k1, out_ch, err, err_cap);
    if (!r->norm2_g) return -1;

    snprintf(k1, sizeof(k1), "%s.conv2.weight", prefix);
    snprintf(k2, sizeof(k2), "%s.conv2.bias", prefix);
    if (load_conv_t1(st, k1, k2, out_ch, out_ch, 3, &r->conv2, err, err_cap) != 0) return -1;

    if (r->has_shortcut) {
        snprintf(k1, sizeof(k1), "%s.conv_shortcut.weight", prefix);
        snprintf(k2, sizeof(k2), "%s.conv_shortcut.bias", prefix);
        if (load_conv_t1(st, k1, k2, out_ch, in_ch, 1, &r->shortcut, err, err_cap) != 0) return -1;
    }
    return 0;
}

TriPiAnimaVae *tripi_anima_vae_load(
    const char *path,
    int n_threads,
    char *err,
    size_t err_cap
) {
    if (!path || !path[0]) {
        vae_set_err(err, err_cap, "VAE path is empty");
        return NULL;
    }

    char resolved[1024];
    if (vae_file_exists(path)) {
        snprintf(resolved, sizeof(resolved), "%s", path);
    } else {
        snprintf(resolved, sizeof(resolved), "%s/diffusers_merged/vae/diffusion_pytorch_model.safetensors", path);
        if (!vae_file_exists(resolved)) {
            snprintf(resolved, sizeof(resolved), "%s/vae/diffusion_pytorch_model.safetensors", path);
        }
    }

    TriPiSafetensors *st = tripi_st_open(resolved, err, err_cap);
    if (!st) return NULL;

    TriPiAnimaVae *vae = (TriPiAnimaVae *)calloc(1, sizeof(*vae));
    if (!vae) { tripi_st_close(st); return NULL; }

    if (n_threads <= 0) {
        const TriPiCpuTopo *topo = tripi_cpu_topo();
        vae->n_threads = (topo && topo->valid) ? 8 : 4;
    } else {
        vae->n_threads = n_threads;
    }
    memcpy(vae->latents_mean, WAN_LATENTS_MEAN, sizeof(WAN_LATENTS_MEAN));
    memcpy(vae->latents_std,  WAN_LATENTS_STD,  sizeof(WAN_LATENTS_STD));

    if (load_conv_t1(st, "post_quant_conv.weight", "post_quant_conv.bias", 16, 16, 1, &vae->post_quant_conv, err, err_cap) != 0 ||
        load_conv_t1(st, "decoder.conv_in.weight", "decoder.conv_in.bias", 384, 16, 3, &vae->conv_in, err, err_cap) != 0 ||
        load_resblock(st, "decoder.mid_block.resnets.0", 384, 384, &vae->mid_res0, err, err_cap) != 0) {
        tripi_st_close(st);
        tripi_anima_vae_free(vae);
        return NULL;
    }

    vae->mid_attn.dim = 384;
    vae->mid_attn.norm_g = load_gamma(st, "decoder.mid_block.attentions.0.norm.gamma", 384, err, err_cap);
    if (!vae->mid_attn.norm_g ||
        load_conv_t1(st, "decoder.mid_block.attentions.0.to_qkv.weight", "decoder.mid_block.attentions.0.to_qkv.bias",
                     1152, 384, 1, &vae->mid_attn.to_qkv, err, err_cap) != 0 ||
        load_conv_t1(st, "decoder.mid_block.attentions.0.proj.weight", "decoder.mid_block.attentions.0.proj.bias",
                     384, 384, 1, &vae->mid_attn.proj, err, err_cap) != 0 ||
        load_resblock(st, "decoder.mid_block.resnets.1", 384, 384, &vae->mid_res1, err, err_cap) != 0) {
        tripi_st_close(st);
        tripi_anima_vae_free(vae);
        return NULL;
    }

    static const int up_in_ch[4]   = { 384, 192, 192, 96 };
    static const int up_out_ch[4]  = { 384, 384, 192, 96 };
    static const int up_next_ch[4] = { 192, 192,  96,  0 };

    for (int u = 0; u < 4; u++) {
        UpBlockW *ub = &vae->up[u];
        int cur_in = up_in_ch[u];
        int out_c  = up_out_ch[u];
        for (int r = 0; r < 3; r++) {
            char pfx[128];
            snprintf(pfx, sizeof(pfx), "decoder.up_blocks.%d.resnets.%d", u, r);
            if (load_resblock(st, pfx, cur_in, out_c, &ub->resnets[r], err, err_cap) != 0) {
                tripi_st_close(st);
                tripi_anima_vae_free(vae);
                return NULL;
            }
            cur_in = out_c;
        }
        ub->has_upsampler = (u < 3);
        if (ub->has_upsampler) {
            char kw[160], kb[160];
            snprintf(kw, sizeof(kw), "decoder.up_blocks.%d.upsamplers.0.resample.1.weight", u);
            snprintf(kb, sizeof(kb), "decoder.up_blocks.%d.upsamplers.0.resample.1.bias", u);
            if (load_conv_t1(st, kw, kb, up_next_ch[u], out_c, 3, &ub->upsample_conv, err, err_cap) != 0) {
                tripi_st_close(st);
                tripi_anima_vae_free(vae);
                return NULL;
            }
        }
    }

    vae->norm_out_g = load_gamma(st, "decoder.norm_out.gamma", 96, err, err_cap);
    if (!vae->norm_out_g ||
        load_conv_t1(st, "decoder.conv_out.weight", "decoder.conv_out.bias", 3, 96, 3, &vae->conv_out, err, err_cap) != 0) {
        tripi_st_close(st);
        tripi_anima_vae_free(vae);
        return NULL;
    }

    tripi_st_close(st);
    return vae;
}

void tripi_anima_vae_free(TriPiAnimaVae *vae) {
    if (!vae) return;
    conv2d_free(&vae->post_quant_conv);
    conv2d_free(&vae->conv_in);
    resblock_free(&vae->mid_res0);
    free(vae->mid_attn.norm_g);
    conv2d_free(&vae->mid_attn.to_qkv);
    conv2d_free(&vae->mid_attn.proj);
    resblock_free(&vae->mid_res1);
    for (int u = 0; u < 4; u++) {
        for (int r = 0; r < 3; r++) resblock_free(&vae->up[u].resnets[r]);
        if (vae->up[u].has_upsampler) conv2d_free(&vae->up[u].upsample_conv);
    }
    free(vae->norm_out_g);
    conv2d_free(&vae->conv_out);
    free(vae);
}

/* =========================================================================
 * Optimized 2D Kernels (L2-Blocked im2col + 4x4 NEON SGEMM + WanRMS_norm)
 * ========================================================================= */

/* WanRMS_norm (channel_first=True, CHW layout):
 *   norm(x) = F.normalize(x, dim=1, eps=1e-12) * sqrt(C) * gamma[c]
 * Optional fused SiLU activation. */
typedef struct {
    float       *dst;
    const float *src;
    const float *gamma;
    int          C;
    size_t       HW;
    size_t       p_start;
    size_t       p_end;
    bool         apply_silu;
} RmsNormTask;

static void *wan_rms_norm_worker(void *arg) {
    const RmsNormTask *t = (const RmsNormTask *)arg;
    const int C = t->C;
    const size_t HW = t->HW;
    const float scale = sqrtf((float)C);
    const float *src = t->src;
    const float *gamma = t->gamma;
    float *dst = t->dst;
    size_t p = t->p_start;

#if VAE_HAS_NEON
    const float32x4_t v_eps = vdupq_n_f32(1e-12f);
    const float32x4_t v_sc  = vdupq_n_f32(scale);
    for (; p + 4 <= t->p_end; p += 4) {
        float32x4_t ss = vdupq_n_f32(0.0f);
        for (int c = 0; c < C; c++) {
            float32x4_t v = vld1q_f32(src + (size_t)c * HW + p);
            ss = vfmaq_f32(ss, v, v);
        }
        float32x4_t l2 = vmaxq_f32(vsqrtq_f32(ss), v_eps);
        float32x4_t mult = vdivq_f32(v_sc, l2);
        if (t->apply_silu) {
            for (int c = 0; c < C; c++) {
                float32x4_t v = vmulq_f32(vmulq_f32(vld1q_f32(src + (size_t)c * HW + p), mult),
                                          vdupq_n_f32(gamma[c]));
                float tmp[4];
                vst1q_f32(tmp, v);
                tmp[0] = tmp[0] / (1.0f + expf(-tmp[0]));
                tmp[1] = tmp[1] / (1.0f + expf(-tmp[1]));
                tmp[2] = tmp[2] / (1.0f + expf(-tmp[2]));
                tmp[3] = tmp[3] / (1.0f + expf(-tmp[3]));
                vst1q_f32(dst + (size_t)c * HW + p, vld1q_f32(tmp));
            }
        } else {
            for (int c = 0; c < C; c++) {
                float32x4_t v = vmulq_f32(vmulq_f32(vld1q_f32(src + (size_t)c * HW + p), mult),
                                          vdupq_n_f32(gamma[c]));
                vst1q_f32(dst + (size_t)c * HW + p, v);
            }
        }
    }
#endif
    for (; p < t->p_end; p++) {
        float ss = 0.0f;
        for (int c = 0; c < C; c++) {
            float v = src[(size_t)c * HW + p];
            ss += v * v;
        }
        float l2 = sqrtf(ss);
        if (l2 < 1e-12f) l2 = 1e-12f;
        float mult = scale / l2;
        if (t->apply_silu) {
            for (int c = 0; c < C; c++) {
                float v = src[(size_t)c * HW + p] * mult * gamma[c];
                dst[(size_t)c * HW + p] = v / (1.0f + expf(-v));
            }
        } else {
            for (int c = 0; c < C; c++) {
                dst[(size_t)c * HW + p] = src[(size_t)c * HW + p] * mult * gamma[c];
            }
        }
    }
    return NULL;
}

static void wan_rms_norm_chw(
    float *dst,
    const float *src,
    const float *gamma,
    int C, int H, int W,
    bool apply_silu
) {
    const size_t HW = (size_t)H * (size_t)W;
    if (HW < 4096u) {
        RmsNormTask task = { dst, src, gamma, C, HW, 0, HW, apply_silu };
        wan_rms_norm_worker(&task);
        return;
    }
    pthread_t th[8];
    RmsNormTask tasks[8];
    int nt = 8;
    for (int i = 0; i < nt; i++) {
        size_t s = (HW * (size_t)i) / (size_t)nt;
        size_t e = (HW * (size_t)(i + 1)) / (size_t)nt;
        tasks[i] = (RmsNormTask){ dst, src, gamma, C, HW, s, e, apply_silu };
    }
    for (int i = 1; i < nt; i++) pthread_create(&th[i], NULL, wan_rms_norm_worker, &tasks[i]);
    wan_rms_norm_worker(&tasks[0]);
    for (int i = 1; i < nt; i++) pthread_join(th[i], NULL);
}

#if !VAE_HAS_BFMMLA
/* Compute Y[Cout, M] = W[Cout, K] @ Col[K, M] + bias[Cout] for a small tile M <= 64.
 * Col is stored row-major [K, M] with stride M_stride (multiple of 4 when possible). */
static void sgemm_tile_4x4(
    float *Y,           /* [Cout, HW] full output, write at offset p0 */
    size_t HW,
    size_t p0,
    int M,
    const float *W,     /* [Cout, K] */
    const float *bias,  /* [Cout] */
    const float *Col,   /* [K, M_pad] */
    int K,
    int Cout,
    int M_pad
) {
#if VAE_HAS_NEON
    int oc = 0;
    for (; oc + 4 <= Cout; oc += 4) {
        const float *w0 = W + (size_t)(oc + 0) * (size_t)K;
        const float *w1 = W + (size_t)(oc + 1) * (size_t)K;
        const float *w2 = W + (size_t)(oc + 2) * (size_t)K;
        const float *w3 = W + (size_t)(oc + 3) * (size_t)K;
        float32x4_t b0 = vdupq_n_f32(bias[oc + 0]);
        float32x4_t b1 = vdupq_n_f32(bias[oc + 1]);
        float32x4_t b2 = vdupq_n_f32(bias[oc + 2]);
        float32x4_t b3 = vdupq_n_f32(bias[oc + 3]);

        float *y0 = Y + (size_t)(oc + 0) * HW + p0;
        float *y1 = Y + (size_t)(oc + 1) * HW + p0;
        float *y2 = Y + (size_t)(oc + 2) * HW + p0;
        float *y3 = Y + (size_t)(oc + 3) * HW + p0;

        int m = 0;
        for (; m + 4 <= M; m += 4) {
            float32x4_t c0 = b0, c1 = b1, c2 = b2, c3 = b3;
            const float *cp = Col + m;
            for (int k = 0; k < K; k++, cp += M_pad) {
                float32x4_t xv = vld1q_f32(cp);
                c0 = vfmaq_n_f32(c0, xv, w0[k]);
                c1 = vfmaq_n_f32(c1, xv, w1[k]);
                c2 = vfmaq_n_f32(c2, xv, w2[k]);
                c3 = vfmaq_n_f32(c3, xv, w3[k]);
            }
            vst1q_f32(y0 + m, c0);
            vst1q_f32(y1 + m, c1);
            vst1q_f32(y2 + m, c2);
            vst1q_f32(y3 + m, c3);
        }
        for (; m < M; m++) {
            float s0 = bias[oc + 0], s1 = bias[oc + 1], s2 = bias[oc + 2], s3 = bias[oc + 3];
            const float *cp = Col + m;
            for (int k = 0; k < K; k++, cp += M_pad) {
                float xv = *cp;
                s0 += w0[k] * xv;
                s1 += w1[k] * xv;
                s2 += w2[k] * xv;
                s3 += w3[k] * xv;
            }
            y0[m] = s0; y1[m] = s1; y2[m] = s2; y3[m] = s3;
        }
    }
    for (; oc < Cout; oc++) {
        const float *w0 = W + (size_t)oc * (size_t)K;
        float b0 = bias[oc];
        float *y0 = Y + (size_t)oc * HW + p0;
        for (int m = 0; m < M; m++) {
            float s = b0;
            const float *cp = Col + m;
            for (int k = 0; k < K; k++, cp += M_pad) s += w0[k] * (*cp);
            y0[m] = s;
        }
    }
#else
    for (int oc = 0; oc < Cout; oc++) {
        const float *w0 = W + (size_t)oc * (size_t)K;
        float b0 = bias[oc];
        float *y0 = Y + (size_t)oc * HW + p0;
        for (int m = 0; m < M; m++) {
            float s = b0;
            const float *cp = Col + m;
            for (int k = 0; k < K; k++, cp += M_pad) s += w0[k] * (*cp);
            y0[m] = s;
        }
    }
#endif
}
#endif /* !VAE_HAS_BFMMLA */

#define CONV_M_TILE 64

typedef struct {
    float         *Y;
    const float   *X;
    const Conv2dW *conv;
    int            H;
    int            W;
    size_t         p_start;
    size_t         p_end;
} Conv2dTask;

#if VAE_HAS_BFMMLA
/* Pack col_f32[k_pad, 8] -> x_pairs[mpairs, nk4, 8] in bfloat16 for tripi_bfmmla_4rows_m8. */
static inline void pack_col8_to_bf16_pairs(
    const float * restrict col_f32,
    bfloat16_t * restrict x_pairs,
    int nk4,
    int mpairs
) {
    for (int g = 0; g < nk4; g++) {
        const float *r0 = col_f32 + (size_t)(g * 4 + 0) * 8u;
        const float *r1 = col_f32 + (size_t)(g * 4 + 1) * 8u;
        const float *r2 = col_f32 + (size_t)(g * 4 + 2) * 8u;
        const float *r3 = col_f32 + (size_t)(g * 4 + 3) * 8u;

        /* Left 4 pixels (0..3) -> 4x4 transpose -> pairs 0 and 1 */
        float32x4_t a0 = vld1q_f32(r0);
        float32x4_t a1 = vld1q_f32(r1);
        float32x4_t a2 = vld1q_f32(r2);
        float32x4_t a3 = vld1q_f32(r3);
        float32x4_t t0 = vtrn1q_f32(a0, a1);
        float32x4_t t1 = vtrn2q_f32(a0, a1);
        float32x4_t t2 = vtrn1q_f32(a2, a3);
        float32x4_t t3 = vtrn2q_f32(a2, a3);
        float32x4_t c0 = vcombine_f32(vget_low_f32(t0),  vget_low_f32(t2));
        float32x4_t c1 = vcombine_f32(vget_low_f32(t1),  vget_low_f32(t3));
        bfloat16x8_t p0 = vcombine_bf16(vcvt_bf16_f32(c0), vcvt_bf16_f32(c1));
        vst1q_bf16(x_pairs + (size_t)g * 8u, p0);
        if (mpairs >= 2) {
            float32x4_t c2 = vcombine_f32(vget_high_f32(t0), vget_high_f32(t2));
            float32x4_t c3 = vcombine_f32(vget_high_f32(t1), vget_high_f32(t3));
            bfloat16x8_t p1 = vcombine_bf16(vcvt_bf16_f32(c2), vcvt_bf16_f32(c3));
            vst1q_bf16(x_pairs + ((size_t)nk4 + (size_t)g) * 8u, p1);
        }
        if (mpairs >= 3) {
            /* Right 4 pixels (4..7) -> 4x4 transpose -> pairs 2 and 3 */
            float32x4_t b0 = vld1q_f32(r0 + 4);
            float32x4_t b1 = vld1q_f32(r1 + 4);
            float32x4_t b2 = vld1q_f32(r2 + 4);
            float32x4_t b3 = vld1q_f32(r3 + 4);
            float32x4_t u0 = vtrn1q_f32(b0, b1);
            float32x4_t u1 = vtrn2q_f32(b0, b1);
            float32x4_t u2 = vtrn1q_f32(b2, b3);
            float32x4_t u3 = vtrn2q_f32(b2, b3);
            float32x4_t c4 = vcombine_f32(vget_low_f32(u0),  vget_low_f32(u2));
            float32x4_t c5 = vcombine_f32(vget_low_f32(u1),  vget_low_f32(u3));
            bfloat16x8_t p2 = vcombine_bf16(vcvt_bf16_f32(c4), vcvt_bf16_f32(c5));
            vst1q_bf16(x_pairs + ((size_t)2u * (size_t)nk4 + (size_t)g) * 8u, p2);
            if (mpairs >= 4) {
                float32x4_t c6 = vcombine_f32(vget_high_f32(u0), vget_high_f32(u2));
                float32x4_t c7 = vcombine_f32(vget_high_f32(u1), vget_high_f32(u3));
                bfloat16x8_t p3 = vcombine_bf16(vcvt_bf16_f32(c6), vcvt_bf16_f32(c7));
                vst1q_bf16(x_pairs + ((size_t)3u * (size_t)nk4 + (size_t)g) * 8u, p3);
            }
        }
    }
}

static void *conv2d_worker(void *arg) {
    const Conv2dTask *t = (const Conv2dTask *)arg;
    const Conv2dW *c = t->conv;
    const int H = t->H;
    const int W = t->W;
    const size_t HW = (size_t)H * (size_t)W;
    const int K = c->cin * c->kh * c->kw;
    const int k_pad = c->k_pad;
    const int nk4 = k_pad / 4;
    const int Cout = c->cout;
    const size_t blk_stride = (size_t)4u * (size_t)nk4 * 8u; /* bfloat16_t per 8-pixel block */

    float *col_f32 = alloc_f32_aligned((size_t)k_pad * 8u);
    void *xp_raw = NULL;
    if (!col_f32 || posix_memalign(&xp_raw, 64, (size_t)8u * blk_stride * sizeof(bfloat16_t)) != 0) {
        free(col_f32);
        return NULL;
    }
    bfloat16_t *x_pairs_all = (bfloat16_t *)xp_raw;

    /* Zero any padded K tail rows once */
    for (int k = K; k < k_pad; k++) {
        memset(col_f32 + (size_t)k * 8u, 0, 8u * sizeof(float));
    }

    /* Block 64 pixels (8 x 8-pixel blocks) so each 4-row weight slice stays in L1 cache! */
    for (size_t p_tile = t->p_start; p_tile < t->p_end; p_tile += 64u) {
        int tile_m = (int)((t->p_end - p_tile < 64u) ? (t->p_end - p_tile) : 64u);
        int n_blks = (tile_m + 7) / 8;
        int blk_mc[8], blk_mp[8];

        for (int bi = 0; bi < n_blks; bi++) {
            size_t p0 = p_tile + (size_t)bi * 8u;
            int mc = (int)((p_tile + (size_t)tile_m - p0 < 8u) ? (p_tile + (size_t)tile_m - p0) : 8u);
            int mpairs = (mc + 1) / 2;
            blk_mc[bi] = mc;
            blk_mp[bi] = mpairs;

            if (c->kh == 1 && c->kw == 1) {
                for (int ic = 0; ic < c->cin; ic++) {
                    const float *xrow = t->X + (size_t)ic * HW + p0;
                    float *crow = col_f32 + (size_t)ic * 8u;
                    if (mc == 8) {
                        vst1q_f32(crow,     vld1q_f32(xrow));
                        vst1q_f32(crow + 4, vld1q_f32(xrow + 4));
                    } else {
                        for (int m = 0; m < mc; m++) crow[m] = xrow[m];
                        for (int m = mc; m < 8; m++) crow[m] = 0.0f;
                    }
                }
            } else {
                int y0 = (int)(p0 / (size_t)W);
                int x0 = (int)(p0 % (size_t)W);
                bool fast_interior = (mc == 8 && y0 >= 1 && y0 < H - 1 && x0 >= 1 && x0 + 8 <= W - 1);
                if (fast_interior) {
                    size_t base_r0 = (size_t)(y0 - 1) * (size_t)W + (size_t)(x0 - 1);
                    size_t base_r1 = (size_t)(y0    ) * (size_t)W + (size_t)(x0 - 1);
                    size_t base_r2 = (size_t)(y0 + 1) * (size_t)W + (size_t)(x0 - 1);
                    for (int ic = 0; ic < c->cin; ic++) {
                        const float *xp = t->X + (size_t)ic * HW;
                        float *dst = col_f32 + (size_t)(ic * 9) * 8u;
                        const float *p_r0 = xp + base_r0;
                        const float *p_r1 = xp + base_r1;
                        const float *p_r2 = xp + base_r2;
                        vst1q_f32(dst +  0, vld1q_f32(p_r0 + 0)); vst1q_f32(dst +  4, vld1q_f32(p_r0 + 4));
                        vst1q_f32(dst +  8, vld1q_f32(p_r0 + 1)); vst1q_f32(dst + 12, vld1q_f32(p_r0 + 5));
                        vst1q_f32(dst + 16, vld1q_f32(p_r0 + 2)); vst1q_f32(dst + 20, vld1q_f32(p_r0 + 6));
                        vst1q_f32(dst + 24, vld1q_f32(p_r1 + 0)); vst1q_f32(dst + 28, vld1q_f32(p_r1 + 4));
                        vst1q_f32(dst + 32, vld1q_f32(p_r1 + 1)); vst1q_f32(dst + 36, vld1q_f32(p_r1 + 5));
                        vst1q_f32(dst + 40, vld1q_f32(p_r1 + 2)); vst1q_f32(dst + 44, vld1q_f32(p_r1 + 6));
                        vst1q_f32(dst + 48, vld1q_f32(p_r2 + 0)); vst1q_f32(dst + 52, vld1q_f32(p_r2 + 4));
                        vst1q_f32(dst + 56, vld1q_f32(p_r2 + 1)); vst1q_f32(dst + 60, vld1q_f32(p_r2 + 5));
                        vst1q_f32(dst + 64, vld1q_f32(p_r2 + 2)); vst1q_f32(dst + 68, vld1q_f32(p_r2 + 6));
                    }
                } else {
                    int ys[8], xs[8];
                    for (int m = 0; m < mc; m++) {
                        size_t p = p0 + (size_t)m;
                        ys[m] = (int)(p / (size_t)W);
                        xs[m] = (int)(p % (size_t)W);
                    }
                    for (int ic = 0; ic < c->cin; ic++) {
                        const float *xplane = t->X + (size_t)ic * HW;
                        for (int ky = 0; ky < 3; ky++) {
                            int dy = ky - 1;
                            for (int kx = 0; kx < 3; kx++) {
                                int dx = kx - 1;
                                float *crow = col_f32 + (size_t)((ic * 3 + ky) * 3 + kx) * 8u;
                                for (int m = 0; m < mc; m++) {
                                    int y = ys[m] + dy;
                                    int x = xs[m] + dx;
                                    crow[m] = ((unsigned)y < (unsigned)H && (unsigned)x < (unsigned)W)
                                              ? xplane[(size_t)y * (size_t)W + (size_t)x] : 0.0f;
                                }
                                for (int m = mc; m < 8; m++) crow[m] = 0.0f;
                            }
                        }
                    }
                }
            }
            pack_col8_to_bf16_pairs(col_f32, x_pairs_all + (size_t)bi * blk_stride, nk4, mpairs);
        }

        const bfloat16_t *wb = c->w_bf16;
        const float *bias = c->b;
        int oc = 0;
        for (; oc + 4 <= Cout; oc += 4) {
            const bfloat16_t *w0 = wb + (size_t)(oc + 0) * (size_t)k_pad;
            const bfloat16_t *w1 = wb + (size_t)(oc + 1) * (size_t)k_pad;
            const bfloat16_t *w2 = wb + (size_t)(oc + 2) * (size_t)k_pad;
            const bfloat16_t *w3 = wb + (size_t)(oc + 3) * (size_t)k_pad;
            float b0 = bias[oc + 0], b1 = bias[oc + 1], b2 = bias[oc + 2], b3 = bias[oc + 3];
            float32x4_t vb0 = vdupq_n_f32(b0), vb1 = vdupq_n_f32(b1);
            float32x4_t vb2 = vdupq_n_f32(b2), vb3 = vdupq_n_f32(b3);
            for (int bi = 0; bi < n_blks; bi++) {
                size_t p0 = p_tile + (size_t)bi * 8u;
                int mc = blk_mc[bi];
                float o0[8], o1[8], o2[8], o3[8];
                tripi_bfmmla_4rows_m8(w0, w1, w2, w3, x_pairs_all + (size_t)bi * blk_stride,
                                      nk4, blk_mp[bi], o0, o1, o2, o3);
                float *y0 = t->Y + (size_t)(oc + 0) * HW + p0;
                float *y1 = t->Y + (size_t)(oc + 1) * HW + p0;
                float *y2 = t->Y + (size_t)(oc + 2) * HW + p0;
                float *y3 = t->Y + (size_t)(oc + 3) * HW + p0;
                if (mc == 8) {
                    vst1q_f32(y0,     vaddq_f32(vld1q_f32(o0),     vb0));
                    vst1q_f32(y0 + 4, vaddq_f32(vld1q_f32(o0 + 4), vb0));
                    vst1q_f32(y1,     vaddq_f32(vld1q_f32(o1),     vb1));
                    vst1q_f32(y1 + 4, vaddq_f32(vld1q_f32(o1 + 4), vb1));
                    vst1q_f32(y2,     vaddq_f32(vld1q_f32(o2),     vb2));
                    vst1q_f32(y2 + 4, vaddq_f32(vld1q_f32(o2 + 4), vb2));
                    vst1q_f32(y3,     vaddq_f32(vld1q_f32(o3),     vb3));
                    vst1q_f32(y3 + 4, vaddq_f32(vld1q_f32(o3 + 4), vb3));
                } else {
                    for (int m = 0; m < mc; m++) {
                        y0[m] = o0[m] + b0; y1[m] = o1[m] + b1;
                        y2[m] = o2[m] + b2; y3[m] = o3[m] + b3;
                    }
                }
            }
        }
        if (oc < Cout) {
            int rem = Cout - oc;
            const bfloat16_t *w0 = wb + (size_t)(oc + 0) * (size_t)k_pad;
            const bfloat16_t *w1 = (rem > 1) ? wb + (size_t)(oc + 1) * (size_t)k_pad : w0;
            const bfloat16_t *w2 = (rem > 2) ? wb + (size_t)(oc + 2) * (size_t)k_pad : w0;
            for (int bi = 0; bi < n_blks; bi++) {
                size_t p0 = p_tile + (size_t)bi * 8u;
                int mc = blk_mc[bi];
                float o0[8], o1[8], o2[8], o3[8];
                tripi_bfmmla_4rows_m8(w0, w1, w2, w0, x_pairs_all + (size_t)bi * blk_stride,
                                      nk4, blk_mp[bi], o0, o1, o2, o3);
                float *outs[3] = { o0, o1, o2 };
                for (int r = 0; r < rem; r++) {
                    float br = bias[oc + r];
                    float *yr = t->Y + (size_t)(oc + r) * HW + p0;
                    for (int m = 0; m < mc; m++) yr[m] = outs[r][m] + br;
                }
            }
        }
    }

    free(x_pairs_all);
    free(col_f32);
    return NULL;
}
#else
static void *conv2d_worker(void *arg) {
    const Conv2dTask *t = (const Conv2dTask *)arg;
    const Conv2dW *c = t->conv;
    const int H = t->H;
    const int W = t->W;
    const size_t HW = (size_t)H * (size_t)W;
    const int K = c->cin * c->kh * c->kw;

    float *col = alloc_f32_aligned((size_t)K * CONV_M_TILE);
    if (!col) return NULL;

    for (size_t p0 = t->p_start; p0 < t->p_end; p0 += CONV_M_TILE) {
        int M = (int)((t->p_end - p0 < CONV_M_TILE) ? (t->p_end - p0) : CONV_M_TILE);
        int M_pad = (M + 3) & ~3;

        if (c->kh == 1 && c->kw == 1) {
            for (int ic = 0; ic < c->cin; ic++) {
                const float *xrow = t->X + (size_t)ic * HW + p0;
                float *crow = col + (size_t)ic * (size_t)M_pad;
                memcpy(crow, xrow, (size_t)M * sizeof(float));
                for (int m = M; m < M_pad; m++) crow[m] = 0.0f;
            }
        } else {
            /* 3x3 pad=1 im2col for linear pixels p0 .. p0 + M - 1 */
            for (int ic = 0; ic < c->cin; ic++) {
                const float *xplane = t->X + (size_t)ic * HW;
                for (int ky = 0; ky < 3; ky++) {
                    int dy = ky - 1;
                    for (int kx = 0; kx < 3; kx++) {
                        int dx = kx - 1;
                        int kidx = (ic * 3 + ky) * 3 + kx;
                        float *crow = col + (size_t)kidx * (size_t)M_pad;
                        for (int m = 0; m < M; m++) {
                            size_t p = p0 + (size_t)m;
                            int y = (int)(p / (size_t)W) + dy;
                            int x = (int)(p % (size_t)W) + dx;
                            if ((unsigned)y < (unsigned)H && (unsigned)x < (unsigned)W) {
                                crow[m] = xplane[(size_t)y * (size_t)W + (size_t)x];
                            } else {
                                crow[m] = 0.0f;
                            }
                        }
                        for (int m = M; m < M_pad; m++) crow[m] = 0.0f;
                    }
                }
            }
        }

        sgemm_tile_4x4(t->Y, HW, p0, M, c->w, c->b, col, K, c->cout, M_pad);
    }

    free(col);
    return NULL;
}
#endif /* VAE_HAS_BFMMLA */

static void run_conv2d(
    float *Y,
    const float *X,
    const Conv2dW *conv,
    int H, int W,
    int n_threads
) {
    size_t HW = (size_t)H * (size_t)W;
    if (n_threads <= 1 || HW < 256) {
        Conv2dTask task = { Y, X, conv, H, W, 0, HW };
        conv2d_worker(&task);
        return;
    }
    if (n_threads > 8) n_threads = 8;
    pthread_t th[8];
    Conv2dTask tasks[8];
    int active = 0;
    for (int i = 0; i < n_threads; i++) {
        size_t s = (HW * (size_t)i) / (size_t)n_threads;
        size_t e = (HW * (size_t)(i + 1)) / (size_t)n_threads;
        if (s >= e) continue;
        tasks[active] = (Conv2dTask){ Y, X, conv, H, W, s, e };
        active++;
    }
    for (int i = 1; i < active; i++) {
        pthread_create(&th[i], NULL, conv2d_worker, &tasks[i]);
    }
    conv2d_worker(&tasks[0]);
    for (int i = 1; i < active; i++) {
        pthread_join(th[i], NULL);
    }
}

/* Nearest-exact 2x2 spatial upsampling: [C, H, W] -> [C, 2H, 2W] */
static void upsample_nearest_2x(float *dst, const float *src, int C, int H, int W) {
    int H2 = H * 2;
    int W2 = W * 2;
    for (int c = 0; c < C; c++) {
        const float *sp = src + (size_t)c * (size_t)H * (size_t)W;
        float       *dp = dst + (size_t)c * (size_t)H2 * (size_t)W2;
        for (int y = 0; y < H; y++) {
            const float *srow = sp + (size_t)y * (size_t)W;
            float *drow0 = dp + (size_t)(2 * y) * (size_t)W2;
            float *drow1 = dp + (size_t)(2 * y + 1) * (size_t)W2;
            for (int x = 0; x < W; x++) {
                float v = srow[x];
                drow0[2 * x] = v; drow0[2 * x + 1] = v;
                drow1[2 * x] = v; drow1[2 * x + 1] = v;
            }
        }
    }
}

/* WanResidualBlock forward: returns newly allocated [out_ch, H, W] and frees input x */
static float *run_resblock(
    float *x,
    const ResBlockW *r,
    int H, int W,
    int n_threads
) {
    size_t HW = (size_t)H * (size_t)W;
    float *h = NULL;
    if (r->has_shortcut) {
        h = alloc_f32_aligned((size_t)r->out_ch * HW);
        if (!h) { free(x); return NULL; }
        run_conv2d(h, x, &r->shortcut, H, W, n_threads);
    } else {
        h = x;
    }

    float *tmp1 = alloc_f32_aligned((size_t)r->in_ch * HW);
    float *tmp2 = alloc_f32_aligned((size_t)r->out_ch * HW);
    if (!tmp1 || !tmp2) {
        free(tmp1); free(tmp2);
        if (r->has_shortcut) free(h);
        free(x);
        return NULL;
    }

    wan_rms_norm_chw(tmp1, x, r->norm1_g, r->in_ch, H, W, true);
    if (r->has_shortcut) free(x); /* x no longer needed once shortcut & norm1 computed */

    run_conv2d(tmp2, tmp1, &r->conv1, H, W, n_threads);
    free(tmp1);

    float *tmp3 = alloc_f32_aligned((size_t)r->out_ch * HW);
    if (!tmp3) { free(tmp2); free(h); return NULL; }

    wan_rms_norm_chw(tmp3, tmp2, r->norm2_g, r->out_ch, H, W, true);
    run_conv2d(tmp2, tmp3, &r->conv2, H, W, n_threads);
    free(tmp3);

    size_t total = (size_t)r->out_ch * HW;
    for (size_t i = 0; i < total; i++) tmp2[i] += h[i];
    free(h);
    return tmp2;
}

/* WanAttentionBlock forward (single-head SDPA over N = H*W tokens, D = 384) */
static float *run_mid_attn(
    float *x,
    const AttnBlockW *a,
    int H, int W,
    int n_threads
) {
    const int C = a->dim;
    const size_t N = (size_t)H * (size_t)W;

    float *xn  = alloc_f32_aligned((size_t)C * N);
    float *qkv = alloc_f32_aligned((size_t)(3 * C) * N);
    if (!xn || !qkv) { free(xn); free(qkv); free(x); return NULL; }

    wan_rms_norm_chw(xn, x, a->norm_g, C, H, W, false);
    run_conv2d(qkv, xn, &a->to_qkv, H, W, n_threads);

    /* Transpose Q, K, V from [C, N] to [N, C] for contiguous dot products */
    float *Q = alloc_f32_aligned(N * (size_t)C);
    float *K = alloc_f32_aligned(N * (size_t)C);
    float *V = alloc_f32_aligned(N * (size_t)C);
    float *scores = alloc_f32_aligned(N);
    if (!Q || !K || !V || !scores) {
        free(Q); free(K); free(V); free(scores);
        free(xn); free(qkv); free(x);
        return NULL;
    }

    for (int c = 0; c < C; c++) {
        const float *qc = qkv + (size_t)c * N;
        const float *kc = qkv + (size_t)(C + c) * N;
        const float *vc = qkv + (size_t)(2 * C + c) * N;
        for (size_t p = 0; p < N; p++) {
            Q[p * (size_t)C + (size_t)c] = qc[p];
            K[p * (size_t)C + (size_t)c] = kc[p];
            V[p * (size_t)C + (size_t)c] = vc[p];
        }
    }
    free(qkv);

    const float scale = 1.0f / sqrtf((float)C);
    for (size_t i = 0; i < N; i++) {
        const float *qi = Q + i * (size_t)C;
        float max_s = -1e30f;
        for (size_t j = 0; j < N; j++) {
            const float *kj = K + j * (size_t)C;
            float dot = 0.0f;
#if VAE_HAS_NEON
            float32x4_t acc = vdupq_n_f32(0.0f);
            int d = 0;
            for (; d + 4 <= C; d += 4) acc = vfmaq_f32(acc, vld1q_f32(qi + d), vld1q_f32(kj + d));
            dot = vaddvq_f32(acc);
            for (; d < C; d++) dot += qi[d] * kj[d];
#else
            for (int d = 0; d < C; d++) dot += qi[d] * kj[d];
#endif
            float sc = dot * scale;
            scores[j] = sc;
            if (sc > max_s) max_s = sc;
        }
        float sum_e = 0.0f;
        for (size_t j = 0; j < N; j++) {
            scores[j] = expf(scores[j] - max_s);
            sum_e += scores[j];
        }
        float inv_e = 1.0f / sum_e;
        /* Accumulate directly into xn[c, i] */
        float acc_row[384];
        memset(acc_row, 0, sizeof(acc_row));
        for (size_t j = 0; j < N; j++) {
            float w = scores[j] * inv_e;
            const float *vj = V + j * (size_t)C;
#if VAE_HAS_NEON
            float32x4_t wv = vdupq_n_f32(w);
            int d = 0;
            for (; d + 4 <= C; d += 4) {
                float32x4_t a0 = vld1q_f32(acc_row + d);
                a0 = vfmaq_f32(a0, wv, vld1q_f32(vj + d));
                vst1q_f32(acc_row + d, a0);
            }
            for (; d < C; d++) acc_row[d] += w * vj[d];
#else
            for (int d = 0; d < C; d++) acc_row[d] += w * vj[d];
#endif
        }
        for (int c = 0; c < C; c++) xn[(size_t)c * N + i] = acc_row[c];
    }

    free(Q); free(K); free(V); free(scores);

    float *proj_out = alloc_f32_aligned((size_t)C * N);
    if (!proj_out) { free(xn); free(x); return NULL; }
    run_conv2d(proj_out, xn, &a->proj, H, W, n_threads);
    free(xn);

    for (size_t i = 0; i < (size_t)C * N; i++) proj_out[i] += x[i];
    free(x);
    return proj_out;
}

/* Core single-tile decode: [16, lat_h, lat_w] -> [3, 8*lat_h, 8*lat_w] (unclamped) */
static float *decode_core(
    const TriPiAnimaVae *vae,
    const float *z_in,
    int lat_h,
    int lat_w
) {
    int H = lat_h;
    int W = lat_w;
    size_t HW = (size_t)H * (size_t)W;

    float *x0 = alloc_f32_aligned(16u * HW);
    if (!x0) return NULL;
    run_conv2d(x0, z_in, &vae->post_quant_conv, H, W, vae->n_threads);

    float *x = alloc_f32_aligned(384u * HW);
    if (!x) { free(x0); return NULL; }
    run_conv2d(x, x0, &vae->conv_in, H, W, vae->n_threads);
    free(x0);

    /* Mid block */
    x = run_resblock(x, &vae->mid_res0, H, W, vae->n_threads);
    if (!x) return NULL;
    x = run_mid_attn(x, &vae->mid_attn, H, W, vae->n_threads);
    if (!x) return NULL;
    x = run_resblock(x, &vae->mid_res1, H, W, vae->n_threads);
    if (!x) return NULL;

    /* 4 Up blocks */
    for (int u = 0; u < 4; u++) {
        const UpBlockW *ub = &vae->up[u];
        for (int r = 0; r < 3; r++) {
            x = run_resblock(x, &ub->resnets[r], H, W, vae->n_threads);
            if (!x) return NULL;
        }
        if (ub->has_upsampler) {
            int in_c = ub->upsample_conv.cin;
            int out_c = ub->upsample_conv.cout;
            int H2 = H * 2;
            int W2 = W * 2;
            float *up_buf = alloc_f32_aligned((size_t)in_c * (size_t)H2 * (size_t)W2);
            if (!up_buf) { free(x); return NULL; }
            upsample_nearest_2x(up_buf, x, in_c, H, W);
            free(x);

            x = alloc_f32_aligned((size_t)out_c * (size_t)H2 * (size_t)W2);
            if (!x) { free(up_buf); return NULL; }
            run_conv2d(x, up_buf, &ub->upsample_conv, H2, W2, vae->n_threads);
            free(up_buf);
            H = H2;
            W = W2;
        }
    }

    /* Output head: norm_out -> SiLU -> conv_out */
    size_t out_hw = (size_t)H * (size_t)W;
    float *xn = alloc_f32_aligned(96u * out_hw);
    float *rgb = alloc_f32_aligned(3u * out_hw);
    if (!xn || !rgb) { free(xn); free(rgb); free(x); return NULL; }

    wan_rms_norm_chw(xn, x, vae->norm_out_g, 96, H, W, true);
    free(x);
    run_conv2d(rgb, xn, &vae->conv_out, H, W, vae->n_threads);
    free(xn);
    return rgb;
}

/* Overlapping spatial tiling matching AutoencoderKLWan.tiled_decode */
static void blend_v_tile(const float *a, int a_h, int a_w, float *b, int b_h, int b_w, int blend_h) {
    if (blend_h > a_h) blend_h = a_h;
    if (blend_h > b_h) blend_h = b_h;
    int w = a_w < b_w ? a_w : b_w;
    for (int c = 0; c < 3; c++) {
        const float *ap = a + (size_t)c * (size_t)a_h * (size_t)a_w;
        float       *bp = b + (size_t)c * (size_t)b_h * (size_t)b_w;
        for (int y = 0; y < blend_h; y++) {
            float alpha = (float)y / (float)blend_h;
            float beta = 1.0f - alpha;
            const float *ar = ap + (size_t)(a_h - blend_h + y) * (size_t)a_w;
            float       *br = bp + (size_t)y * (size_t)b_w;
            for (int x = 0; x < w; x++) br[x] = ar[x] * beta + br[x] * alpha;
        }
    }
}

static void blend_h_tile(const float *a, int a_h, int a_w, float *b, int b_h, int b_w, int blend_w) {
    if (blend_w > a_w) blend_w = a_w;
    if (blend_w > b_w) blend_w = b_w;
    int h = a_h < b_h ? a_h : b_h;
    for (int c = 0; c < 3; c++) {
        const float *ap = a + (size_t)c * (size_t)a_h * (size_t)a_w;
        float       *bp = b + (size_t)c * (size_t)b_h * (size_t)b_w;
        for (int y = 0; y < h; y++) {
            const float *ar = ap + (size_t)y * (size_t)a_w + (a_w - blend_w);
            float       *br = bp + (size_t)y * (size_t)b_w;
            for (int x = 0; x < blend_w; x++) {
                float alpha = (float)x / (float)blend_w;
                br[x] = ar[x] * (1.0f - alpha) + br[x] * alpha;
            }
        }
    }
}

static float *decode_tiled(
    const TriPiAnimaVae *vae,
    const float *z_in,
    int lat_h,
    int lat_w
) {
    const int tile_lat_min    = 32; /* 256 / 8 */
    const int tile_lat_stride = 24; /* 192 / 8 */
    const int tile_pix_stride = tile_lat_stride * 8;
    const int blend_pix       = (tile_lat_min - tile_lat_stride) * 8;

    const int out_h = lat_h * 8;
    const int out_w = lat_w * 8;
    float *full = alloc_f32_aligned(3u * (size_t)out_h * (size_t)out_w);
    if (!full) return NULL;

    int n_rows = (lat_h + tile_lat_stride - 1) / tile_lat_stride;
    int n_cols = (lat_w + tile_lat_stride - 1) / tile_lat_stride;

    float **prev_row = (float **)calloc((size_t)n_cols, sizeof(float *));
    int    *prev_th  = (int *)calloc((size_t)n_cols, sizeof(int));
    int    *prev_tw  = (int *)calloc((size_t)n_cols, sizeof(int));
    if (!prev_row || !prev_th || !prev_tw) {
        free(prev_row); free(prev_th); free(prev_tw); free(full);
        return NULL;
    }

    for (int r = 0; r < n_rows; r++) {
        int ly0 = r * tile_lat_stride;
        int lh = (ly0 + tile_lat_min <= lat_h) ? tile_lat_min : (lat_h - ly0);
        float *left_tile = NULL;
        int left_th = 0, left_tw = 0;

        for (int col = 0; col < n_cols; col++) {
            int lx0 = col * tile_lat_stride;
            int lw = (lx0 + tile_lat_min <= lat_w) ? tile_lat_min : (lat_w - lx0);

            float *zt = alloc_f32_aligned(16u * (size_t)lh * (size_t)lw);
            if (!zt) {
                free(left_tile);
                for (int k = 0; k < n_cols; k++) free(prev_row[k]);
                free(prev_row); free(prev_th); free(prev_tw); free(full);
                return NULL;
            }
            for (int c = 0; c < 16; c++) {
                const float *sp = z_in + (size_t)c * (size_t)lat_h * (size_t)lat_w;
                float       *dp = zt + (size_t)c * (size_t)lh * (size_t)lw;
                for (int y = 0; y < lh; y++) {
                    memcpy(dp + (size_t)y * (size_t)lw,
                           sp + (size_t)(ly0 + y) * (size_t)lat_w + (size_t)lx0,
                           (size_t)lw * sizeof(float));
                }
            }

            float *dec = decode_core(vae, zt, lh, lw);
            free(zt);
            if (!dec) {
                free(left_tile);
                for (int k = 0; k < n_cols; k++) free(prev_row[k]);
                free(prev_row); free(prev_th); free(prev_tw); free(full);
                return NULL;
            }

            int th = lh * 8, tw = lw * 8;
            if (r > 0 && prev_row[col]) {
                blend_v_tile(prev_row[col], prev_th[col], prev_tw[col], dec, th, tw, blend_pix);
            }
            if (col > 0 && left_tile) {
                blend_h_tile(left_tile, left_th, left_tw, dec, th, tw, blend_pix);
            }

            /* Copy valid non-overlapping region into full output */
            int py0 = r * tile_pix_stride;
            int px0 = col * tile_pix_stride;
            int copy_h = (r + 1 < n_rows) ? tile_pix_stride : (out_h - py0);
            int copy_w = (col + 1 < n_cols) ? tile_pix_stride : (out_w - px0);
            if (copy_h > th) copy_h = th;
            if (copy_w > tw) copy_w = tw;

            for (int c = 0; c < 3; c++) {
                const float *sp = dec + (size_t)c * (size_t)th * (size_t)tw;
                float       *dp = full + (size_t)c * (size_t)out_h * (size_t)out_w;
                for (int y = 0; y < copy_h; y++) {
                    memcpy(dp + (size_t)(py0 + y) * (size_t)out_w + (size_t)px0,
                           sp + (size_t)y * (size_t)tw,
                           (size_t)copy_w * sizeof(float));
                }
            }

            free(left_tile);
            left_tile = alloc_f32_aligned(3u * (size_t)th * (size_t)tw);
            if (left_tile) memcpy(left_tile, dec, 3u * (size_t)th * (size_t)tw * sizeof(float));
            left_th = th;
            left_tw = tw;

            free(prev_row[col]);
            prev_row[col] = dec;
            prev_th[col] = th;
            prev_tw[col] = tw;
        }
        free(left_tile);
    }

    for (int k = 0; k < n_cols; k++) free(prev_row[k]);
    free(prev_row); free(prev_th); free(prev_tw);
    return full;
}

int tripi_anima_vae_decode(
    TriPiAnimaVae *vae,
    const float *latents_16xHxW,
    int lat_h,
    int lat_w,
    bool unscale_latents,
    bool use_tiling,
    float *out_rgb_f32,
    uint8_t *out_rgb_u8,
    char *err,
    size_t err_cap
) {
    if (!vae || !latents_16xHxW || lat_h <= 0 || lat_w <= 0) {
        vae_set_err(err, err_cap, "invalid arguments to tripi_anima_vae_decode");
        return -1;
    }

    size_t lhw = (size_t)lat_h * (size_t)lat_w;
    const float *z_ptr = latents_16xHxW;
    float *z_unscaled = NULL;

    if (unscale_latents) {
        z_unscaled = alloc_f32_aligned(16u * lhw);
        if (!z_unscaled) {
            vae_set_err(err, err_cap, "OOM allocating unscaled latents");
            return -1;
        }
        for (int c = 0; c < 16; c++) {
            float m = vae->latents_mean[c];
            float s = vae->latents_std[c];
            const float *src = latents_16xHxW + (size_t)c * lhw;
            float       *dst = z_unscaled + (size_t)c * lhw;
            for (size_t i = 0; i < lhw; i++) dst[i] = src[i] * s + m;
        }
        z_ptr = z_unscaled;
    }

    float *rgb = NULL;
    if (use_tiling && (lat_h > 32 || lat_w > 32)) {
        rgb = decode_tiled(vae, z_ptr, lat_h, lat_w);
    } else {
        rgb = decode_core(vae, z_ptr, lat_h, lat_w);
    }
    free(z_unscaled);

    if (!rgb) {
        vae_set_err(err, err_cap, "VAE decode failed (OOM)");
        return -1;
    }

    int out_h = lat_h * 8;
    int out_w = lat_w * 8;
    size_t out_hw = (size_t)out_h * (size_t)out_w;

    /* Clamp to [-1.0, 1.0] (autoencoder_kl_wan.py line 1214) */
    for (size_t i = 0; i < 3u * out_hw; i++) {
        float v = rgb[i];
        if (v < -1.0f) v = -1.0f;
        else if (v > 1.0f) v = 1.0f;
        rgb[i] = v;
    }

    if (out_rgb_f32) {
        memcpy(out_rgb_f32, rgb, 3u * out_hw * sizeof(float));
    }
    if (out_rgb_u8) {
        const float *r_ch = rgb;
        const float *g_ch = rgb + out_hw;
        const float *b_ch = rgb + 2u * out_hw;
        for (size_t i = 0; i < out_hw; i++) {
            float rf = (r_ch[i] * 0.5f + 0.5f) * 255.0f;
            float gf = (g_ch[i] * 0.5f + 0.5f) * 255.0f;
            float bf = (b_ch[i] * 0.5f + 0.5f) * 255.0f;
            int ri = (int)(rf + 0.5f); if (ri < 0) ri = 0; if (ri > 255) ri = 255;
            int gi = (int)(gf + 0.5f); if (gi < 0) gi = 0; if (gi > 255) gi = 255;
            int bi = (int)(bf + 0.5f); if (bi < 0) bi = 0; if (bi > 255) bi = 255;
            out_rgb_u8[i * 3u + 0u] = (uint8_t)ri;
            out_rgb_u8[i * 3u + 1u] = (uint8_t)gi;
            out_rgb_u8[i * 3u + 2u] = (uint8_t)bi;
        }
    }

    free(rgb);
    return 0;
}
