/*
 * tripi_anima_vae.c - Wan 2.1 AutoencoderKLWan T=1 2D-Collapsed VAE Encoder & Decoder.
 *
 * Exact T=1 mathematical collapse of AutoencoderKLWan:
 *   - WanCausalConv3d pads 2 zeros on the temporal left for T=1 -> only the k_t = kt - 1
 *     temporal slice (k_t=2 for kt=3, k_t=0 for kt=1) multiplies the single frame
 *     (3x fewer FLOPs, bit-exact).
 *   - WanResample upsample3d and downsample3d skip time_conv on the first (only) frame T=1;
 *     downsample2d/3d apply ZeroPad2d((0, 1, 0, 1)) + Conv2d(k=3, stride=2, pad=0).
 *   - WanRMS_norm uses channel L2-normalization (eps=1e-12) * sqrt(C) * gamma.
 *   - Encoder loads all 84 encoder.* + 2 quant_conv.* keys (BF16/F32/F16), takes posterior
 *     mean mu (first 16 channels of 32), and normalizes via (z - latents_mean) / latents_std.
 *   - Dispatches conv2d, stride-2 downsample conv2d, and WanRMS_norm across an owned
 *     TriPiExecutor using ARMv9.2 BFMMLA / NEON with a portable x86_64 C11 fallback,
 *     plus overlapping spatial tiling matching AutoencoderKLWan.tiled_encode / tiled_decode.
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "tripi_anima_vae.h"
#include "tripi_cpu_topo.h"
#include "tripi_executor.h"
#include "tripi_math_neon.h"
#include "tripi_safetensors.h"

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#define AVAE_HAS_NEON 1
#else
#define AVAE_HAS_NEON 0
#endif

#ifdef __ARM_FEATURE_BF16_VECTOR_ARITHMETIC
#include "tripi_arm_bfmmla.h"
#define AVAE_HAS_BFMMLA 1
#else
#define AVAE_HAS_BFMMLA 0
#endif

static void avae_set_err(char *buf, size_t cap, const char *fmt, ...) {
    if (!buf || cap == 0u) return;
    va_list ap;
    va_start(ap, fmt);
    (void)vsnprintf(buf, cap, fmt, ap);
    va_end(ap);
}

static bool avae_file_exists(const char *path) {
    struct stat st;
    return path && stat(path, &st) == 0 && S_ISREG(st.st_mode);
}

static inline float avae_st_elem_to_f32(const TriPiStTensor *t, size_t idx) {
    if (t->dtype == TRIPI_ST_F32) {
        float f = 0.0f;
        memcpy(&f, t->ptr + idx * sizeof(float), sizeof(float));
        return f;
    } else if (t->dtype == TRIPI_ST_BF16) {
        uint16_t raw = 0u;
        memcpy(&raw, t->ptr + idx * sizeof(uint16_t), sizeof(uint16_t));
        uint32_t bits = (uint32_t)raw << 16;
        float f;
        memcpy(&f, &bits, sizeof(f));
        return f;
    } else if (t->dtype == TRIPI_ST_F16) {
        uint16_t h = 0u;
        memcpy(&h, t->ptr + idx * sizeof(uint16_t), sizeof(uint16_t));
        uint32_t s = (uint32_t)(h & 0x8000u) << 16;
        uint32_t e = (h >> 10) & 0x1Fu;
        uint32_t m = h & 0x3FFu;
        uint32_t fbits;
        if (e == 0u) {
            if (m == 0u) {
                fbits = s;
            } else {
                e = 1u;
                while ((m & 0x400u) == 0u) { m <<= 1; e--; }
                m &= 0x3FFu;
                fbits = s | ((e + 112u) << 23) | (m << 13);
            }
        } else if (e == 31u) {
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

static bool avae_st_is_float_dtype(TriPiStDtype dt) {
    return dt == TRIPI_ST_F32 || dt == TRIPI_ST_BF16 || dt == TRIPI_ST_F16;
}

static float *avae_alloc_f32_aligned(size_t count) {
    void *p = NULL;
    size_t bytes = count * sizeof(float);
    if (bytes == 0u) bytes = 64u;
    if (posix_memalign(&p, 64u, bytes) != 0) return NULL;
    return (float *)p;
}

/* =========================================================================
 * Wan 2.1 Decoder + Encoder Weight Structures
 * ========================================================================= */

typedef struct {
    int    cout;
    int    cin;
    int    kh;
    int    kw;
    int    k_pad;
    float *w; /* [cout, cin * kh * kw] */
#if AVAE_HAS_BFMMLA
    bfloat16_t *w_bf16; /* [cout, k_pad] pre-packed BF16 for vbfmmlaq_f32 */
#endif
    float *b; /* [cout] */
} AnimaConv2dW;

typedef struct {
    int          in_ch;
    int          out_ch;
    float       *norm1_g;
    AnimaConv2dW conv1;
    float       *norm2_g;
    AnimaConv2dW conv2;
    bool         has_shortcut;
    AnimaConv2dW shortcut;
} AnimaResBlockW;

typedef struct {
    int          dim;
    float       *norm_g;
    AnimaConv2dW to_qkv;
    AnimaConv2dW proj;
} AnimaAttnBlockW;

typedef struct {
    AnimaResBlockW resnets[3];
    bool           has_upsampler;
    AnimaConv2dW   upsample_conv;
} AnimaUpBlockW;

struct TriPiAnimaVae {
    int             n_threads;
    int             base_dim; /* 96 for full AutoencoderKLWan; inferred for tiny test checkpoints */
    bool            has_encoder;
    TriPiExecutor  *exec;
    float           latents_mean[16];
    float           latents_std[16];

    /* Decoder weights (106 decoder.* + 2 post_quant_conv.*) */
    AnimaConv2dW    post_quant_conv;
    AnimaConv2dW    conv_in;
    AnimaResBlockW  mid_res0;
    AnimaAttnBlockW mid_attn;
    AnimaResBlockW  mid_res1;
    AnimaUpBlockW   up[4];
    float          *norm_out_g;
    AnimaConv2dW    conv_out;

    /* Encoder weights (84 encoder.* + 2 quant_conv.*) */
    AnimaConv2dW    enc_conv_in;
    AnimaResBlockW  enc_res[8];   /* down_blocks.{0,1, 3,4, 6,7, 9,10} */
    AnimaConv2dW    enc_down[3];  /* down_blocks.{2,5,8}.resample.1 (stride=2, ZeroPad(0,1,0,1)) */
    AnimaResBlockW  enc_mid_res0;
    AnimaAttnBlockW enc_mid_attn;
    AnimaResBlockW  enc_mid_res1;
    float          *enc_norm_out_g;
    AnimaConv2dW    enc_conv_out; /* [32, 4*base_dim, 3, 3] */
    AnimaConv2dW    quant_conv;   /* [32, 32, 1, 1] */
};

static const float AVAE_WAN_LATENTS_MEAN[16] = {
    -0.7571f, -0.7089f, -0.9113f,  0.1075f,
    -0.1745f,  0.9653f, -0.1517f,  1.5508f,
     0.4134f, -0.0715f,  0.5517f, -0.3632f,
    -0.1922f, -0.9497f,  0.2503f, -0.2921f
};

static const float AVAE_WAN_LATENTS_STD[16] = {
    2.8184f, 1.4541f, 2.3275f, 2.6558f,
    1.2196f, 1.7708f, 2.6052f, 2.0743f,
    3.2687f, 2.1526f, 2.8652f, 1.5579f,
    1.6382f, 1.1253f, 2.8251f, 1.9160f
};

static void avae_conv2d_free(AnimaConv2dW *c) {
    free(c->w); c->w = NULL;
#if AVAE_HAS_BFMMLA
    free(c->w_bf16); c->w_bf16 = NULL;
#endif
    free(c->b); c->b = NULL;
}

static void avae_resblock_free(AnimaResBlockW *r) {
    free(r->norm1_g); r->norm1_g = NULL;
    avae_conv2d_free(&r->conv1);
    free(r->norm2_g); r->norm2_g = NULL;
    avae_conv2d_free(&r->conv2);
    if (r->has_shortcut) avae_conv2d_free(&r->shortcut);
    r->has_shortcut = false;
}

static void avae_attnblock_free(AnimaAttnBlockW *a) {
    free(a->norm_g); a->norm_g = NULL;
    avae_conv2d_free(&a->to_qkv);
    avae_conv2d_free(&a->proj);
}

/* Load a 1D/ND gamma tensor of length C into FP32 */
static float *avae_load_gamma(const TriPiSafetensors *st, const char *name, int C,
                              char *err, size_t err_cap) {
    const TriPiStTensor *t = tripi_st_find(st, name);
    if (!t || !avae_st_is_float_dtype(t->dtype) || (int)t->n_elems != C) {
        avae_set_err(err, err_cap, "missing or invalid VAE gamma tensor: %s (expected %d elems)", name, C);
        return NULL;
    }
    float *out = avae_alloc_f32_aligned((size_t)C);
    if (!out) {
        avae_set_err(err, err_cap, "OOM allocating VAE gamma tensor: %s", name);
        return NULL;
    }
    for (int i = 0; i < C; i++) out[i] = avae_st_elem_to_f32(t, (size_t)i);
    return out;
}

/* Load a Conv2d ([Cout, Cin, kh, kw]) OR CausalConv3d ([Cout, Cin, kt, kh, kw])
 * taking the exact T=1 temporal slice k_t = kt - 1 (k_t=2 for kt=3, k_t=0 for kt=1). */
static int avae_load_conv_t1(
    const TriPiSafetensors *st,
    const char *w_name,
    const char *b_name,
    int exp_cout, int exp_cin, int exp_k,
    AnimaConv2dW *out,
    char *err, size_t err_cap
) {
    const TriPiStTensor *tw = tripi_st_find(st, w_name);
    const TriPiStTensor *tb = tripi_st_find(st, b_name);
    if (!tw || !tb) {
        avae_set_err(err, err_cap, "missing VAE conv tensor: %s / %s", w_name, b_name);
        return -1;
    }
    if (!avae_st_is_float_dtype(tw->dtype) || !avae_st_is_float_dtype(tb->dtype)) {
        avae_set_err(err, err_cap, "unsupported dtype for VAE conv tensor: %s / %s", w_name, b_name);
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
        avae_set_err(err, err_cap, "unexpected ndims=%d for %s", tw->ndims, w_name);
        return -1;
    }
    if (kt <= 0 || cout != exp_cout || cin != exp_cin || kh != exp_k || kw != exp_k ||
        (int)tb->n_elems != cout) {
        avae_set_err(err, err_cap, "shape mismatch for %s: got [%d,%d,%d,%d,%d] expected [%d,%d,*,%d,%d]",
                     w_name, cout, cin, kt, kh, kw, exp_cout, exp_cin, exp_k, exp_k);
        return -1;
    }

    size_t k2 = (size_t)kh * (size_t)kw;
    float *w = avae_alloc_f32_aligned((size_t)cout * (size_t)cin * k2);
    float *b = avae_alloc_f32_aligned((size_t)cout);
    if (!w || !b) {
        free(w); free(b);
        avae_set_err(err, err_cap, "OOM allocating VAE conv weights: %s", w_name);
        return -1;
    }

    int t_slice = kt - 1; /* k_t = 2 for kt=3 (causal left-zero pad), 0 for kt=1 */
    for (int oc = 0; oc < cout; oc++) {
        b[oc] = avae_st_elem_to_f32(tb, (size_t)oc);
        for (int ic = 0; ic < cin; ic++) {
            size_t src_base = (((size_t)oc * (size_t)cin + (size_t)ic) * (size_t)kt + (size_t)t_slice) * k2;
            size_t dst_base = ((size_t)oc * (size_t)cin + (size_t)ic) * k2;
            for (size_t s = 0; s < k2; s++) {
                w[dst_base + s] = avae_st_elem_to_f32(tw, src_base + s);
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
#if AVAE_HAS_BFMMLA
    {
        void *p = NULL;
        size_t bytes = (size_t)cout * (size_t)k_pad * sizeof(bfloat16_t);
        if (bytes == 0u) bytes = 64u;
        if (posix_memalign(&p, 64u, bytes) != 0) {
            free(w); free(b);
            out->w = NULL; out->b = NULL;
            avae_set_err(err, err_cap, "OOM packing BF16 weights for %s", w_name);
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

/* Validate downsample3d temporal conv (time_conv) presence & shape; skipped at T=1. */
static int avae_validate_time_conv(
    const TriPiSafetensors *st,
    const char *w_name,
    const char *b_name,
    int exp_ch,
    char *err, size_t err_cap
) {
    const TriPiStTensor *tw = tripi_st_find(st, w_name);
    const TriPiStTensor *tb = tripi_st_find(st, b_name);
    if (!tw || !tb) {
        avae_set_err(err, err_cap, "missing Wan 2.1 encoder time_conv tensor: %s / %s", w_name, b_name);
        return -1;
    }
    if (!avae_st_is_float_dtype(tw->dtype) || !avae_st_is_float_dtype(tb->dtype)) {
        avae_set_err(err, err_cap, "unsupported dtype for %s / %s", w_name, b_name);
        return -1;
    }
    if (tw->ndims != 5 ||
        (int)tw->dims[0] != exp_ch || (int)tw->dims[1] != exp_ch ||
        (int)tw->dims[2] != 3 || (int)tw->dims[3] != 1 || (int)tw->dims[4] != 1 ||
        (int)tb->n_elems != exp_ch) {
        avae_set_err(err, err_cap, "shape mismatch for %s (expected [%d,%d,3,1,1] / [%d])",
                     w_name, exp_ch, exp_ch, exp_ch);
        return -1;
    }
    return 0;
}

static int avae_load_resblock(
    const TriPiSafetensors *st,
    const char *prefix,
    int in_ch, int out_ch,
    AnimaResBlockW *r,
    char *err, size_t err_cap
) {
    char k1[256], k2[256];
    r->in_ch = in_ch;
    r->out_ch = out_ch;
    r->has_shortcut = (in_ch != out_ch);

    snprintf(k1, sizeof(k1), "%s.norm1.gamma", prefix);
    r->norm1_g = avae_load_gamma(st, k1, in_ch, err, err_cap);
    if (!r->norm1_g) return -1;

    snprintf(k1, sizeof(k1), "%s.conv1.weight", prefix);
    snprintf(k2, sizeof(k2), "%s.conv1.bias", prefix);
    if (avae_load_conv_t1(st, k1, k2, out_ch, in_ch, 3, &r->conv1, err, err_cap) != 0) return -1;

    snprintf(k1, sizeof(k1), "%s.norm2.gamma", prefix);
    r->norm2_g = avae_load_gamma(st, k1, out_ch, err, err_cap);
    if (!r->norm2_g) return -1;

    snprintf(k1, sizeof(k1), "%s.conv2.weight", prefix);
    snprintf(k2, sizeof(k2), "%s.conv2.bias", prefix);
    if (avae_load_conv_t1(st, k1, k2, out_ch, out_ch, 3, &r->conv2, err, err_cap) != 0) return -1;

    if (r->has_shortcut) {
        snprintf(k1, sizeof(k1), "%s.conv_shortcut.weight", prefix);
        snprintf(k2, sizeof(k2), "%s.conv_shortcut.bias", prefix);
        if (avae_load_conv_t1(st, k1, k2, out_ch, in_ch, 1, &r->shortcut, err, err_cap) != 0) return -1;
    }
    return 0;
}

static int avae_load_attn(
    const TriPiSafetensors *st,
    const char *prefix,
    int dim,
    AnimaAttnBlockW *a,
    char *err, size_t err_cap
) {
    char k1[256], k2[256];
    a->dim = dim;

    snprintf(k1, sizeof(k1), "%s.norm.gamma", prefix);
    a->norm_g = avae_load_gamma(st, k1, dim, err, err_cap);
    if (!a->norm_g) return -1;

    snprintf(k1, sizeof(k1), "%s.to_qkv.weight", prefix);
    snprintf(k2, sizeof(k2), "%s.to_qkv.bias", prefix);
    if (avae_load_conv_t1(st, k1, k2, 3 * dim, dim, 1, &a->to_qkv, err, err_cap) != 0) return -1;

    snprintf(k1, sizeof(k1), "%s.proj.weight", prefix);
    snprintf(k2, sizeof(k2), "%s.proj.bias", prefix);
    if (avae_load_conv_t1(st, k1, k2, dim, dim, 1, &a->proj, err, err_cap) != 0) return -1;

    return 0;
}

static bool avae_has_any_encoder_prefix(const TriPiSafetensors *st) {
    uint64_t n = tripi_st_num_tensors(st);
    for (uint64_t i = 0; i < n; i++) {
        const TriPiStTensor *t = tripi_st_tensor_at(st, i);
        if (!t || !t->name) continue;
        if (strncmp(t->name, "encoder.", 8u) == 0 ||
            strncmp(t->name, "quant_conv.", 11u) == 0) {
            return true;
        }
    }
    return false;
}

static int avae_load_encoder(
    const TriPiSafetensors *st,
    TriPiAnimaVae *vae,
    char *err, size_t err_cap
) {
    const int d0 = vae->base_dim;
    const int d1 = 2 * d0;
    const int d2 = 4 * d0;

    if (avae_load_conv_t1(st, "encoder.conv_in.weight", "encoder.conv_in.bias",
                          d0, 3, 3, &vae->enc_conv_in, err, err_cap) != 0) {
        return -1;
    }

    /* AutoencoderKLWan encoder.down_blocks.{0..10}:
     *   0, 1: ResBlock(d0->d0)
     *   2   : WanResample(downsample2d, resample.1 d0->d0)
     *   3   : ResBlock(d0->d1, conv_shortcut)
     *   4   : ResBlock(d1->d1)
     *   5   : WanResample(downsample3d, resample.1 d1->d1 + time_conv d1->d1)
     *   6   : ResBlock(d1->d2, conv_shortcut)
     *   7   : ResBlock(d2->d2)
     *   8   : WanResample(downsample3d, resample.1 d2->d2 + time_conv d2->d2)
     *   9,10: ResBlock(d2->d2) */
    static const int res_block_idx[8] = { 0, 1, 3, 4, 6, 7, 9, 10 };
    const int res_in[8]  = { d0, d0, d0, d1, d1, d2, d2, d2 };
    const int res_out[8] = { d0, d0, d1, d1, d2, d2, d2, d2 };

    for (int i = 0; i < 8; i++) {
        char pfx[128];
        snprintf(pfx, sizeof(pfx), "encoder.down_blocks.%d", res_block_idx[i]);
        if (avae_load_resblock(st, pfx, res_in[i], res_out[i], &vae->enc_res[i], err, err_cap) != 0) {
            return -1;
        }
    }

    static const int down_block_idx[3] = { 2, 5, 8 };
    const int down_ch[3] = { d0, d1, d2 };
    const bool has_time_conv[3] = { false, true, true };
    for (int i = 0; i < 3; i++) {
        char kw[160], kb[160];
        snprintf(kw, sizeof(kw), "encoder.down_blocks.%d.resample.1.weight", down_block_idx[i]);
        snprintf(kb, sizeof(kb), "encoder.down_blocks.%d.resample.1.bias", down_block_idx[i]);
        if (avae_load_conv_t1(st, kw, kb, down_ch[i], down_ch[i], 3,
                              &vae->enc_down[i], err, err_cap) != 0) {
            return -1;
        }
        if (has_time_conv[i]) {
            snprintf(kw, sizeof(kw), "encoder.down_blocks.%d.time_conv.weight", down_block_idx[i]);
            snprintf(kb, sizeof(kb), "encoder.down_blocks.%d.time_conv.bias", down_block_idx[i]);
            if (avae_validate_time_conv(st, kw, kb, down_ch[i], err, err_cap) != 0) {
                return -1;
            }
        }
    }

    if (avae_load_resblock(st, "encoder.mid_block.resnets.0", d2, d2,
                           &vae->enc_mid_res0, err, err_cap) != 0 ||
        avae_load_attn(st, "encoder.mid_block.attentions.0", d2,
                       &vae->enc_mid_attn, err, err_cap) != 0 ||
        avae_load_resblock(st, "encoder.mid_block.resnets.1", d2, d2,
                           &vae->enc_mid_res1, err, err_cap) != 0) {
        return -1;
    }

    vae->enc_norm_out_g = avae_load_gamma(st, "encoder.norm_out.gamma", d2, err, err_cap);
    if (!vae->enc_norm_out_g ||
        avae_load_conv_t1(st, "encoder.conv_out.weight", "encoder.conv_out.bias",
                          32, d2, 3, &vae->enc_conv_out, err, err_cap) != 0 ||
        avae_load_conv_t1(st, "quant_conv.weight", "quant_conv.bias",
                          32, 32, 1, &vae->quant_conv, err, err_cap) != 0) {
        return -1;
    }

    vae->has_encoder = true;
    return 0;
}

TriPiAnimaVae *tripi_anima_vae_load_ex(
    const char *path,
    int n_threads,
    bool require_encoder,
    char *err,
    size_t err_cap
) {
    if (!path || !path[0]) {
        avae_set_err(err, err_cap, "VAE path is empty");
        return NULL;
    }

    char resolved[1024];
    if (avae_file_exists(path)) {
        snprintf(resolved, sizeof(resolved), "%s", path);
    } else {
        snprintf(resolved, sizeof(resolved), "%s/diffusers_merged/vae/diffusion_pytorch_model.safetensors", path);
        if (!avae_file_exists(resolved)) {
            snprintf(resolved, sizeof(resolved), "%s/vae/diffusion_pytorch_model.safetensors", path);
        }
    }

    TriPiSafetensors *st = tripi_st_open(resolved, err, err_cap);
    if (!st) return NULL;

    /* Infer base_dim from decoder.conv_out.weight [3, base_dim, kt, 3, 3] (96 for full Wan 2.1). */
    const TriPiStTensor *t_dout = tripi_st_find(st, "decoder.conv_out.weight");
    int base_dim = TRIPI_ANIMA_VAE_DEFAULT_BASE_DIM;
    if (t_dout && (t_dout->ndims == 5 || t_dout->ndims == 4) && t_dout->dims[1] > 0u) {
        if (t_dout->dims[1] > 512u) {
            avae_set_err(err, err_cap, "invalid Wan 2.1 VAE base_dim=%llu",
                         (unsigned long long)t_dout->dims[1]);
            tripi_st_close(st);
            return NULL;
        }
        base_dim = (int)t_dout->dims[1];
    }

    TriPiAnimaVae *vae = (TriPiAnimaVae *)calloc(1u, sizeof(*vae));
    if (!vae) {
        tripi_st_close(st);
        avae_set_err(err, err_cap, "OOM allocating TriPiAnimaVae");
        return NULL;
    }
    vae->base_dim = base_dim;

    if (n_threads <= 0) {
        const TriPiCpuTopo *topo = tripi_cpu_topo();
        vae->n_threads = (topo && topo->valid) ? 8 : 4;
    } else {
        vae->n_threads = n_threads;
    }
    if (vae->n_threads > TRIPI_EXEC_MAX_THREADS) vae->n_threads = TRIPI_EXEC_MAX_THREADS;

    memcpy(vae->latents_mean, AVAE_WAN_LATENTS_MEAN, sizeof(AVAE_WAN_LATENTS_MEAN));
    memcpy(vae->latents_std,  AVAE_WAN_LATENTS_STD,  sizeof(AVAE_WAN_LATENTS_STD));

    const int d0 = base_dim;
    const int d1 = 2 * base_dim;
    const int d2 = 4 * base_dim;

    if (avae_load_conv_t1(st, "post_quant_conv.weight", "post_quant_conv.bias",
                          16, 16, 1, &vae->post_quant_conv, err, err_cap) != 0 ||
        avae_load_conv_t1(st, "decoder.conv_in.weight", "decoder.conv_in.bias",
                          d2, 16, 3, &vae->conv_in, err, err_cap) != 0 ||
        avae_load_resblock(st, "decoder.mid_block.resnets.0", d2, d2,
                           &vae->mid_res0, err, err_cap) != 0 ||
        avae_load_attn(st, "decoder.mid_block.attentions.0", d2,
                       &vae->mid_attn, err, err_cap) != 0 ||
        avae_load_resblock(st, "decoder.mid_block.resnets.1", d2, d2,
                           &vae->mid_res1, err, err_cap) != 0) {
        tripi_st_close(st);
        tripi_anima_vae_free(vae);
        return NULL;
    }

    const int up_in_ch[4]   = { d2, d1, d1, d0 };
    const int up_out_ch[4]  = { d2, d2, d1, d0 };
    const int up_next_ch[4] = { d1, d1, d0,  0 };

    for (int u = 0; u < 4; u++) {
        AnimaUpBlockW *ub = &vae->up[u];
        int cur_in = up_in_ch[u];
        int out_c  = up_out_ch[u];
        for (int r = 0; r < 3; r++) {
            char pfx[128];
            snprintf(pfx, sizeof(pfx), "decoder.up_blocks.%d.resnets.%d", u, r);
            if (avae_load_resblock(st, pfx, cur_in, out_c, &ub->resnets[r], err, err_cap) != 0) {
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
            if (avae_load_conv_t1(st, kw, kb, up_next_ch[u], out_c, 3,
                                  &ub->upsample_conv, err, err_cap) != 0) {
                tripi_st_close(st);
                tripi_anima_vae_free(vae);
                return NULL;
            }
        }
    }

    vae->norm_out_g = avae_load_gamma(st, "decoder.norm_out.gamma", d0, err, err_cap);
    if (!vae->norm_out_g ||
        avae_load_conv_t1(st, "decoder.conv_out.weight", "decoder.conv_out.bias",
                          3, d0, 3, &vae->conv_out, err, err_cap) != 0) {
        tripi_st_close(st);
        tripi_anima_vae_free(vae);
        return NULL;
    }

    bool any_enc = avae_has_any_encoder_prefix(st);
    if (any_enc) {
        if (avae_load_encoder(st, vae, err, err_cap) != 0) {
            tripi_st_close(st);
            tripi_anima_vae_free(vae);
            return NULL;
        }
    } else if (require_encoder) {
        avae_set_err(err, err_cap,
                     "Wan 2.1 VAE checkpoint '%s' omits required encoder.* / quant_conv.* weights",
                     resolved);
        tripi_st_close(st);
        tripi_anima_vae_free(vae);
        return NULL;
    }

    tripi_st_close(st);

    if (vae->n_threads > 1) {
        TriPiExecutorConfig ecfg;
        tripi_executor_config_default(&ecfg);
        ecfg.n_threads  = vae->n_threads;
        ecfg.pin_caller = false;
        vae->exec = tripi_executor_create(&ecfg);
    }
    return vae;
}

TriPiAnimaVae *tripi_anima_vae_load(
    const char *path,
    int n_threads,
    char *err,
    size_t err_cap
) {
    return tripi_anima_vae_load_ex(path, n_threads, false, err, err_cap);
}

bool tripi_anima_vae_has_encoder(const TriPiAnimaVae *vae) {
    return vae != NULL && vae->has_encoder;
}

int tripi_anima_vae_base_dim(const TriPiAnimaVae *vae) {
    return vae ? vae->base_dim : 0;
}

void tripi_anima_vae_latents_norm(
    const TriPiAnimaVae *vae,
    float mean_out[TRIPI_ANIMA_VAE_LATENT_CH],
    float std_out[TRIPI_ANIMA_VAE_LATENT_CH]
) {
    const float *m = vae ? vae->latents_mean : AVAE_WAN_LATENTS_MEAN;
    const float *s = vae ? vae->latents_std  : AVAE_WAN_LATENTS_STD;
    if (mean_out) memcpy(mean_out, m, 16u * sizeof(float));
    if (std_out)  memcpy(std_out,  s, 16u * sizeof(float));
}

void tripi_anima_vae_free(TriPiAnimaVae *vae) {
    if (!vae) return;
    tripi_executor_destroy(vae->exec);
    vae->exec = NULL;

    /* Decoder */
    avae_conv2d_free(&vae->post_quant_conv);
    avae_conv2d_free(&vae->conv_in);
    avae_resblock_free(&vae->mid_res0);
    avae_attnblock_free(&vae->mid_attn);
    avae_resblock_free(&vae->mid_res1);
    for (int u = 0; u < 4; u++) {
        for (int r = 0; r < 3; r++) avae_resblock_free(&vae->up[u].resnets[r]);
        if (vae->up[u].has_upsampler) avae_conv2d_free(&vae->up[u].upsample_conv);
    }
    free(vae->norm_out_g);
    avae_conv2d_free(&vae->conv_out);

    /* Encoder */
    avae_conv2d_free(&vae->enc_conv_in);
    for (int i = 0; i < 8; i++) avae_resblock_free(&vae->enc_res[i]);
    for (int i = 0; i < 3; i++) avae_conv2d_free(&vae->enc_down[i]);
    avae_resblock_free(&vae->enc_mid_res0);
    avae_attnblock_free(&vae->enc_mid_attn);
    avae_resblock_free(&vae->enc_mid_res1);
    free(vae->enc_norm_out_g);
    avae_conv2d_free(&vae->enc_conv_out);
    avae_conv2d_free(&vae->quant_conv);

    free(vae);
}

/* =========================================================================
 * Optimized 2D Kernels on TriPiExecutor (BFMMLA / NEON / Portable C11)
 * ========================================================================= */

typedef struct {
    float       *dst;
    const float *src;
    const float *gamma;
    int          C;
    size_t       HW;
    bool         apply_silu;
} AnimaRmsNormCtx;

static void avae_rms_norm_worker(int tid, int nt, void *arg) {
    const AnimaRmsNormCtx *t = (const AnimaRmsNormCtx *)arg;
    const int C = t->C;
    const size_t HW = t->HW;
    const size_t p_start = (HW * (size_t)tid) / (size_t)nt;
    const size_t p_end   = (HW * (size_t)(tid + 1)) / (size_t)nt;
    if (p_start >= p_end) return;

    const float scale = sqrtf((float)C);
    const float *src = t->src;
    const float *gamma = t->gamma;
    float *dst = t->dst;
    size_t p = p_start;

#if AVAE_HAS_NEON
    const float32x4_t v_eps = vdupq_n_f32(1e-12f);
    const float32x4_t v_sc  = vdupq_n_f32(scale);
    for (; p + 4u <= p_end; p += 4u) {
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
                vst1q_f32(dst + (size_t)c * HW + p, tripi_silu_f32x4(v));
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
    for (; p < p_end; p++) {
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
}

static void avae_rms_norm_chw(
    const TriPiAnimaVae *vae,
    float *dst,
    const float *src,
    const float *gamma,
    int C, int H, int W,
    bool apply_silu
) {
    const size_t HW = (size_t)H * (size_t)W;
    AnimaRmsNormCtx ctx = { dst, src, gamma, C, HW, apply_silu };
    if (!vae || !vae->exec || vae->n_threads <= 1 || HW < 1024u) {
        avae_rms_norm_worker(0, 1, &ctx);
        return;
    }
    tripi_executor_dispatch(vae->exec, avae_rms_norm_worker, &ctx);
}

#if !AVAE_HAS_BFMMLA
static void avae_sgemm_tile_4x4(
    float *Y,
    size_t out_HW,
    size_t p0,
    int M,
    const float *W,
    const float *bias,
    const float *Col,
    int K,
    int Cout,
    int M_pad
) {
#if AVAE_HAS_NEON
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

        float *y0 = Y + (size_t)(oc + 0) * out_HW + p0;
        float *y1 = Y + (size_t)(oc + 1) * out_HW + p0;
        float *y2 = Y + (size_t)(oc + 2) * out_HW + p0;
        float *y3 = Y + (size_t)(oc + 3) * out_HW + p0;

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
        float *y0 = Y + (size_t)oc * out_HW + p0;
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
        float *y0 = Y + (size_t)oc * out_HW + p0;
        for (int m = 0; m < M; m++) {
            float s = b0;
            const float *cp = Col + m;
            for (int k = 0; k < K; k++, cp += M_pad) s += w0[k] * (*cp);
            y0[m] = s;
        }
    }
#endif
}
#endif /* !AVAE_HAS_BFMMLA */

#define AVAE_CONV_M_TILE 64

typedef struct {
    float              *Y;
    const float        *X;
    const AnimaConv2dW *conv;
    int                 in_H;
    int                 in_W;
    int                 out_H;
    int                 out_W;
    int                 stride; /* 1 (symmetric pad=1 for 3x3) or 2 (ZeroPad2d(0,1,0,1) for 3x3) */
} AnimaConv2dCtx;

#if AVAE_HAS_BFMMLA
static inline void avae_pack_col8_to_bf16_pairs(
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

static void avae_conv2d_worker(int tid, int nt, void *arg) {
    const AnimaConv2dCtx *t = (const AnimaConv2dCtx *)arg;
    const AnimaConv2dW *c = t->conv;
    const int H = t->in_H;
    const int W = t->in_W;
    const int out_H = t->out_H;
    const int out_W = t->out_W;
    const size_t in_HW  = (size_t)H * (size_t)W;
    const size_t out_HW = (size_t)out_H * (size_t)out_W;
    const size_t p_start = (out_HW * (size_t)tid) / (size_t)nt;
    const size_t p_end   = (out_HW * (size_t)(tid + 1)) / (size_t)nt;
    if (p_start >= p_end) return;

    const int K = c->cin * c->kh * c->kw;
    const int k_pad = c->k_pad;
    const int nk4 = k_pad / 4;
    const int Cout = c->cout;
    const size_t blk_stride = (size_t)4u * (size_t)nk4 * 8u;

    float *col_f32 = avae_alloc_f32_aligned((size_t)k_pad * 8u);
    void *xp_raw = NULL;
    if (!col_f32 || posix_memalign(&xp_raw, 64u, (size_t)8u * blk_stride * sizeof(bfloat16_t)) != 0) {
        free(col_f32);
        return;
    }
    bfloat16_t *x_pairs_all = (bfloat16_t *)xp_raw;

    for (int k = K; k < k_pad; k++) {
        memset(col_f32 + (size_t)k * 8u, 0, 8u * sizeof(float));
    }

    for (size_t p_tile = p_start; p_tile < p_end; p_tile += 64u) {
        int tile_m = (int)((p_end - p_tile < 64u) ? (p_end - p_tile) : 64u);
        int n_blks = (tile_m + 7) / 8;
        int blk_mc[8], blk_mp[8];

        for (int bi = 0; bi < n_blks; bi++) {
            size_t p0 = p_tile + (size_t)bi * 8u;
            int mc = (int)((p_tile + (size_t)tile_m - p0 < 8u) ? (p_tile + (size_t)tile_m - p0) : 8u);
            int mpairs = (mc + 1) / 2;
            blk_mc[bi] = mc;
            blk_mp[bi] = mpairs;

            if (t->stride == 1 && c->kh == 1 && c->kw == 1) {
                for (int ic = 0; ic < c->cin; ic++) {
                    const float *xrow = t->X + (size_t)ic * in_HW + p0;
                    float *crow = col_f32 + (size_t)ic * 8u;
                    if (mc == 8) {
                        vst1q_f32(crow,     vld1q_f32(xrow));
                        vst1q_f32(crow + 4, vld1q_f32(xrow + 4));
                    } else {
                        for (int m = 0; m < mc; m++) crow[m] = xrow[m];
                        for (int m = mc; m < 8; m++) crow[m] = 0.0f;
                    }
                }
            } else if (t->stride == 2) {
                int oys[8], oxs[8];
                for (int m = 0; m < mc; m++) {
                    size_t p = p0 + (size_t)m;
                    oys[m] = (int)(p / (size_t)out_W);
                    oxs[m] = (int)(p % (size_t)out_W);
                }
                for (int ic = 0; ic < c->cin; ic++) {
                    const float *xplane = t->X + (size_t)ic * in_HW;
                    for (int ky = 0; ky < 3; ky++) {
                        for (int kx = 0; kx < 3; kx++) {
                            float *crow = col_f32 + (size_t)((ic * 3 + ky) * 3 + kx) * 8u;
                            for (int m = 0; m < mc; m++) {
                                int y = oys[m] * 2 + ky;
                                int x = oxs[m] * 2 + kx;
                                crow[m] = ((unsigned)y < (unsigned)H && (unsigned)x < (unsigned)W)
                                          ? xplane[(size_t)y * (size_t)W + (size_t)x] : 0.0f;
                            }
                            for (int m = mc; m < 8; m++) crow[m] = 0.0f;
                        }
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
                        const float *xp = t->X + (size_t)ic * in_HW;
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
                        const float *xplane = t->X + (size_t)ic * in_HW;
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
            avae_pack_col8_to_bf16_pairs(col_f32, x_pairs_all + (size_t)bi * blk_stride, nk4, mpairs);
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
                float *y0 = t->Y + (size_t)(oc + 0) * out_HW + p0;
                float *y1 = t->Y + (size_t)(oc + 1) * out_HW + p0;
                float *y2 = t->Y + (size_t)(oc + 2) * out_HW + p0;
                float *y3 = t->Y + (size_t)(oc + 3) * out_HW + p0;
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
                    float *yr = t->Y + (size_t)(oc + r) * out_HW + p0;
                    for (int m = 0; m < mc; m++) yr[m] = outs[r][m] + br;
                }
            }
        }
    }

    free(x_pairs_all);
    free(col_f32);
}
#else
static void avae_conv2d_worker(int tid, int nt, void *arg) {
    const AnimaConv2dCtx *t = (const AnimaConv2dCtx *)arg;
    const AnimaConv2dW *c = t->conv;
    const int H = t->in_H;
    const int W = t->in_W;
    const int out_H = t->out_H;
    const int out_W = t->out_W;
    const size_t in_HW  = (size_t)H * (size_t)W;
    const size_t out_HW = (size_t)out_H * (size_t)out_W;
    const size_t p_start = (out_HW * (size_t)tid) / (size_t)nt;
    const size_t p_end   = (out_HW * (size_t)(tid + 1)) / (size_t)nt;
    if (p_start >= p_end) return;

    const int K = c->cin * c->kh * c->kw;
    float *col = avae_alloc_f32_aligned((size_t)K * AVAE_CONV_M_TILE);
    if (!col) return;

    for (size_t p0 = p_start; p0 < p_end; p0 += AVAE_CONV_M_TILE) {
        int M = (int)((p_end - p0 < AVAE_CONV_M_TILE) ? (p_end - p0) : AVAE_CONV_M_TILE);
        int M_pad = (M + 3) & ~3;

        if (t->stride == 1 && c->kh == 1 && c->kw == 1) {
            for (int ic = 0; ic < c->cin; ic++) {
                const float *xrow = t->X + (size_t)ic * in_HW + p0;
                float *crow = col + (size_t)ic * (size_t)M_pad;
                memcpy(crow, xrow, (size_t)M * sizeof(float));
                for (int m = M; m < M_pad; m++) crow[m] = 0.0f;
            }
        } else if (t->stride == 2) {
            /* ZeroPad2d((0, 1, 0, 1)) + 3x3 stride-2 conv */
            for (int ic = 0; ic < c->cin; ic++) {
                const float *xplane = t->X + (size_t)ic * in_HW;
                for (int ky = 0; ky < 3; ky++) {
                    for (int kx = 0; kx < 3; kx++) {
                        int kidx = (ic * 3 + ky) * 3 + kx;
                        float *crow = col + (size_t)kidx * (size_t)M_pad;
                        for (int m = 0; m < M; m++) {
                            size_t p = p0 + (size_t)m;
                            int y = (int)(p / (size_t)out_W) * 2 + ky;
                            int x = (int)(p % (size_t)out_W) * 2 + kx;
                            crow[m] = ((unsigned)y < (unsigned)H && (unsigned)x < (unsigned)W)
                                      ? xplane[(size_t)y * (size_t)W + (size_t)x] : 0.0f;
                        }
                        for (int m = M; m < M_pad; m++) crow[m] = 0.0f;
                    }
                }
            }
        } else {
            /* 3x3 pad=1 im2col for linear pixels p0 .. p0 + M - 1 */
            for (int ic = 0; ic < c->cin; ic++) {
                const float *xplane = t->X + (size_t)ic * in_HW;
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
                            crow[m] = ((unsigned)y < (unsigned)H && (unsigned)x < (unsigned)W)
                                      ? xplane[(size_t)y * (size_t)W + (size_t)x] : 0.0f;
                        }
                        for (int m = M; m < M_pad; m++) crow[m] = 0.0f;
                    }
                }
            }
        }

        avae_sgemm_tile_4x4(t->Y, out_HW, p0, M, c->w, c->b, col, K, c->cout, M_pad);
    }

    free(col);
}
#endif /* AVAE_HAS_BFMMLA */

static void avae_run_conv2d(
    const TriPiAnimaVae *vae,
    float *Y,
    const float *X,
    const AnimaConv2dW *conv,
    int H, int W
) {
    size_t HW = (size_t)H * (size_t)W;
    AnimaConv2dCtx ctx = { Y, X, conv, H, W, H, W, 1 };
    if (!vae || !vae->exec || vae->n_threads <= 1 || HW < 256u) {
        avae_conv2d_worker(0, 1, &ctx);
        return;
    }
    tripi_executor_dispatch(vae->exec, avae_conv2d_worker, &ctx);
}

static void avae_run_conv2d_downsample2x(
    const TriPiAnimaVae *vae,
    float *Y,
    const float *X,
    const AnimaConv2dW *conv,
    int H, int W
) {
    int out_H = H / 2;
    int out_W = W / 2;
    size_t out_HW = (size_t)out_H * (size_t)out_W;
    AnimaConv2dCtx ctx = { Y, X, conv, H, W, out_H, out_W, 2 };
    if (!vae || !vae->exec || vae->n_threads <= 1 || out_HW < 256u) {
        avae_conv2d_worker(0, 1, &ctx);
        return;
    }
    tripi_executor_dispatch(vae->exec, avae_conv2d_worker, &ctx);
}

/* Nearest-exact 2x2 spatial upsampling: [C, H, W] -> [C, 2H, 2W] */
static void avae_upsample_nearest_2x(float *dst, const float *src, int C, int H, int W) {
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
static float *avae_run_resblock(
    const TriPiAnimaVae *vae,
    float *x,
    const AnimaResBlockW *r,
    int H, int W
) {
    size_t HW = (size_t)H * (size_t)W;
    float *h = NULL;
    if (r->has_shortcut) {
        h = avae_alloc_f32_aligned((size_t)r->out_ch * HW);
        if (!h) { free(x); return NULL; }
        avae_run_conv2d(vae, h, x, &r->shortcut, H, W);
    } else {
        h = x;
    }

    float *tmp1 = avae_alloc_f32_aligned((size_t)r->in_ch * HW);
    float *tmp2 = avae_alloc_f32_aligned((size_t)r->out_ch * HW);
    if (!tmp1 || !tmp2) {
        free(tmp1); free(tmp2);
        if (r->has_shortcut) free(h);
        free(x);
        return NULL;
    }

    avae_rms_norm_chw(vae, tmp1, x, r->norm1_g, r->in_ch, H, W, true);
    if (r->has_shortcut) free(x);

    avae_run_conv2d(vae, tmp2, tmp1, &r->conv1, H, W);
    free(tmp1);

    float *tmp3 = avae_alloc_f32_aligned((size_t)r->out_ch * HW);
    if (!tmp3) { free(tmp2); free(h); return NULL; }

    avae_rms_norm_chw(vae, tmp3, tmp2, r->norm2_g, r->out_ch, H, W, true);
    avae_run_conv2d(vae, tmp2, tmp3, &r->conv2, H, W);
    free(tmp3);

    size_t total = (size_t)r->out_ch * HW;
    for (size_t i = 0; i < total; i++) tmp2[i] += h[i];
    free(h);
    return tmp2;
}

/* WanAttentionBlock forward (single-head SDPA over N = H*W tokens, D = a->dim) */
static float *avae_run_mid_attn(
    const TriPiAnimaVae *vae,
    float *x,
    const AnimaAttnBlockW *a,
    int H, int W
) {
    const int C = a->dim;
    const size_t N = (size_t)H * (size_t)W;

    float *xn  = avae_alloc_f32_aligned((size_t)C * N);
    float *qkv = avae_alloc_f32_aligned((size_t)(3 * C) * N);
    if (!xn || !qkv) { free(xn); free(qkv); free(x); return NULL; }

    avae_rms_norm_chw(vae, xn, x, a->norm_g, C, H, W, false);
    avae_run_conv2d(vae, qkv, xn, &a->to_qkv, H, W);

    float *Q = avae_alloc_f32_aligned(N * (size_t)C);
    float *K = avae_alloc_f32_aligned(N * (size_t)C);
    float *V = avae_alloc_f32_aligned(N * (size_t)C);
    float *scores = avae_alloc_f32_aligned(N);
    float *acc_row = avae_alloc_f32_aligned((size_t)C);
    if (!Q || !K || !V || !scores || !acc_row) {
        free(Q); free(K); free(V); free(scores); free(acc_row);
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
#if AVAE_HAS_NEON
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
        memset(acc_row, 0, (size_t)C * sizeof(float));
        for (size_t j = 0; j < N; j++) {
            float w = scores[j] * inv_e;
            const float *vj = V + j * (size_t)C;
#if AVAE_HAS_NEON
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

    free(Q); free(K); free(V); free(scores); free(acc_row);

    float *proj_out = avae_alloc_f32_aligned((size_t)C * N);
    if (!proj_out) { free(xn); free(x); return NULL; }
    avae_run_conv2d(vae, proj_out, xn, &a->proj, H, W);
    free(xn);

    for (size_t i = 0; i < (size_t)C * N; i++) proj_out[i] += x[i];
    free(x);
    return proj_out;
}

/* =========================================================================
 * Spatial Tile Blenders (Generic C-channel for both 3-ch decode & 16-ch encode)
 * ========================================================================= */

static void avae_blend_v_tile_ch(int C, const float *a, int a_h, int a_w,
                                 float *b, int b_h, int b_w, int blend_h) {
    if (blend_h <= 0) return;
    if (blend_h > a_h) blend_h = a_h;
    if (blend_h > b_h) blend_h = b_h;
    int w = a_w < b_w ? a_w : b_w;
    for (int c = 0; c < C; c++) {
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

static void avae_blend_h_tile_ch(int C, const float *a, int a_h, int a_w,
                                 float *b, int b_h, int b_w, int blend_w) {
    if (blend_w <= 0) return;
    if (blend_w > a_w) blend_w = a_w;
    if (blend_w > b_w) blend_w = b_w;
    int h = a_h < b_h ? a_h : b_h;
    for (int c = 0; c < C; c++) {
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

/* =========================================================================
 * Decoder Execution (Single-Tile + Overlapping Spatial Tiling)
 * ========================================================================= */

static float *avae_decode_core(
    const TriPiAnimaVae *vae,
    const float *z_in,
    int lat_h,
    int lat_w
) {
    const int d0 = vae->base_dim;
    const int d2 = 4 * d0;
    int H = lat_h;
    int W = lat_w;
    size_t HW = (size_t)H * (size_t)W;

    float *x0 = avae_alloc_f32_aligned(16u * HW);
    if (!x0) return NULL;
    avae_run_conv2d(vae, x0, z_in, &vae->post_quant_conv, H, W);

    float *x = avae_alloc_f32_aligned((size_t)d2 * HW);
    if (!x) { free(x0); return NULL; }
    avae_run_conv2d(vae, x, x0, &vae->conv_in, H, W);
    free(x0);

    x = avae_run_resblock(vae, x, &vae->mid_res0, H, W);
    if (!x) return NULL;
    x = avae_run_mid_attn(vae, x, &vae->mid_attn, H, W);
    if (!x) return NULL;
    x = avae_run_resblock(vae, x, &vae->mid_res1, H, W);
    if (!x) return NULL;

    for (int u = 0; u < 4; u++) {
        const AnimaUpBlockW *ub = &vae->up[u];
        for (int r = 0; r < 3; r++) {
            x = avae_run_resblock(vae, x, &ub->resnets[r], H, W);
            if (!x) return NULL;
        }
        if (ub->has_upsampler) {
            int in_c  = ub->upsample_conv.cin;
            int out_c = ub->upsample_conv.cout;
            int H2 = H * 2;
            int W2 = W * 2;
            float *up_buf = avae_alloc_f32_aligned((size_t)in_c * (size_t)H2 * (size_t)W2);
            if (!up_buf) { free(x); return NULL; }
            avae_upsample_nearest_2x(up_buf, x, in_c, H, W);
            free(x);

            x = avae_alloc_f32_aligned((size_t)out_c * (size_t)H2 * (size_t)W2);
            if (!x) { free(up_buf); return NULL; }
            avae_run_conv2d(vae, x, up_buf, &ub->upsample_conv, H2, W2);
            free(up_buf);
            H = H2;
            W = W2;
        }
    }

    size_t out_hw = (size_t)H * (size_t)W;
    float *xn  = avae_alloc_f32_aligned((size_t)d0 * out_hw);
    float *rgb = avae_alloc_f32_aligned(3u * out_hw);
    if (!xn || !rgb) { free(xn); free(rgb); free(x); return NULL; }

    avae_rms_norm_chw(vae, xn, x, vae->norm_out_g, d0, H, W, true);
    free(x);
    avae_run_conv2d(vae, rgb, xn, &vae->conv_out, H, W);
    free(xn);
    return rgb;
}

static float *avae_decode_tiled(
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
    float *full = avae_alloc_f32_aligned(3u * (size_t)out_h * (size_t)out_w);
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

            float *zt = avae_alloc_f32_aligned(16u * (size_t)lh * (size_t)lw);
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

            float *dec = avae_decode_core(vae, zt, lh, lw);
            free(zt);
            if (!dec) {
                free(left_tile);
                for (int k = 0; k < n_cols; k++) free(prev_row[k]);
                free(prev_row); free(prev_th); free(prev_tw); free(full);
                return NULL;
            }

            int th = lh * 8, tw = lw * 8;
            if (r > 0 && prev_row[col]) {
                avae_blend_v_tile_ch(3, prev_row[col], prev_th[col], prev_tw[col], dec, th, tw, blend_pix);
            }
            if (col > 0 && left_tile) {
                avae_blend_h_tile_ch(3, left_tile, left_th, left_tw, dec, th, tw, blend_pix);
            }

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
            left_tile = avae_alloc_f32_aligned(3u * (size_t)th * (size_t)tw);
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
        avae_set_err(err, err_cap, "invalid arguments to tripi_anima_vae_decode");
        return -1;
    }

    size_t lhw = (size_t)lat_h * (size_t)lat_w;
    const float *z_ptr = latents_16xHxW;
    float *z_unscaled = NULL;

    if (unscale_latents) {
        z_unscaled = avae_alloc_f32_aligned(16u * lhw);
        if (!z_unscaled) {
            avae_set_err(err, err_cap, "OOM allocating unscaled latents");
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
        rgb = avae_decode_tiled(vae, z_ptr, lat_h, lat_w);
    } else {
        rgb = avae_decode_core(vae, z_ptr, lat_h, lat_w);
    }
    free(z_unscaled);

    if (!rgb) {
        avae_set_err(err, err_cap, "VAE decode failed (OOM)");
        return -1;
    }

    int out_h = lat_h * 8;
    int out_w = lat_w * 8;
    size_t out_hw = (size_t)out_h * (size_t)out_w;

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

/* =========================================================================
 * Encoder Execution (Single-Tile + Overlapping Spatial Tiling)
 * ========================================================================= */

/* Core single-tile T=1 encode: [3, H, W] -> [16, H/8, W/8] raw posterior mean mu. */
static float *avae_encode_core(
    const TriPiAnimaVae *vae,
    const float *rgb_in,
    int height,
    int width
) {
    const int d0 = vae->base_dim;
    const int d2 = 4 * d0;
    int H = height;
    int W = width;

    float *x = avae_alloc_f32_aligned((size_t)d0 * (size_t)H * (size_t)W);
    if (!x) return NULL;
    avae_run_conv2d(vae, x, rgb_in, &vae->enc_conv_in, H, W);

    /* 4 down stages: stages 0..2 each run 2 resblocks + stride-2 downsample; stage 3 runs 2 resblocks */
    for (int stage = 0; stage < 4; stage++) {
        x = avae_run_resblock(vae, x, &vae->enc_res[stage * 2 + 0], H, W);
        if (!x) return NULL;
        x = avae_run_resblock(vae, x, &vae->enc_res[stage * 2 + 1], H, W);
        if (!x) return NULL;
        if (stage < 3) {
            int H2 = H / 2;
            int W2 = W / 2;
            int ch = vae->enc_down[stage].cout;
            float *down = avae_alloc_f32_aligned((size_t)ch * (size_t)H2 * (size_t)W2);
            if (!down) { free(x); return NULL; }
            avae_run_conv2d_downsample2x(vae, down, x, &vae->enc_down[stage], H, W);
            free(x);
            x = down;
            H = H2;
            W = W2;
        }
    }

    /* Mid block: res0 -> attn -> res1 */
    x = avae_run_resblock(vae, x, &vae->enc_mid_res0, H, W);
    if (!x) return NULL;
    x = avae_run_mid_attn(vae, x, &vae->enc_mid_attn, H, W);
    if (!x) return NULL;
    x = avae_run_resblock(vae, x, &vae->enc_mid_res1, H, W);
    if (!x) return NULL;

    /* Head: norm_out + SiLU -> conv_out (32 ch) -> quant_conv (32 ch) -> take first 16 ch (mu) */
    size_t lhw = (size_t)H * (size_t)W;
    float *xn      = avae_alloc_f32_aligned((size_t)d2 * lhw);
    float *moments = avae_alloc_f32_aligned(32u * lhw);
    float *qout    = avae_alloc_f32_aligned(32u * lhw);
    if (!xn || !moments || !qout) {
        free(xn); free(moments); free(qout); free(x);
        return NULL;
    }

    avae_rms_norm_chw(vae, xn, x, vae->enc_norm_out_g, d2, H, W, true);
    free(x);
    avae_run_conv2d(vae, moments, xn, &vae->enc_conv_out, H, W);
    free(xn);
    avae_run_conv2d(vae, qout, moments, &vae->quant_conv, H, W);
    free(moments);

    /* Extract posterior mean mu (channels 0..15) into compact [16, H, W] buffer */
    float *mu = avae_alloc_f32_aligned(16u * lhw);
    if (!mu) { free(qout); return NULL; }
    memcpy(mu, qout, 16u * lhw * sizeof(float));
    free(qout);
    return mu;
}

/* Overlapping spatial tiled encode matching AutoencoderKLWan.tiled_encode */
static float *avae_encode_tiled(
    const TriPiAnimaVae *vae,
    const float *rgb_in,
    int height,
    int width
) {
    const int tile_pix_min    = 256;
    const int tile_pix_stride = 192;
    const int tile_lat_stride = tile_pix_stride / 8; /* 24 */
    const int blend_lat       = (tile_pix_min - tile_pix_stride) / 8; /* 8 */

    const int lat_h = height / 8;
    const int lat_w = width  / 8;
    float *full = avae_alloc_f32_aligned(16u * (size_t)lat_h * (size_t)lat_w);
    if (!full) return NULL;

    int n_rows = (height + tile_pix_stride - 1) / tile_pix_stride;
    int n_cols = (width  + tile_pix_stride - 1) / tile_pix_stride;

    float **prev_row = (float **)calloc((size_t)n_cols, sizeof(float *));
    int    *prev_lh  = (int *)calloc((size_t)n_cols, sizeof(int));
    int    *prev_lw  = (int *)calloc((size_t)n_cols, sizeof(int));
    if (!prev_row || !prev_lh || !prev_lw) {
        free(prev_row); free(prev_lh); free(prev_lw); free(full);
        return NULL;
    }

    for (int r = 0; r < n_rows; r++) {
        int py0 = r * tile_pix_stride;
        int th = (py0 + tile_pix_min <= height) ? tile_pix_min : (height - py0);
        float *left_tile = NULL;
        int left_lh = 0, left_lw = 0;

        for (int col = 0; col < n_cols; col++) {
            int px0 = col * tile_pix_stride;
            int tw = (px0 + tile_pix_min <= width) ? tile_pix_min : (width - px0);

            float *xt = avae_alloc_f32_aligned(3u * (size_t)th * (size_t)tw);
            if (!xt) {
                free(left_tile);
                for (int k = 0; k < n_cols; k++) free(prev_row[k]);
                free(prev_row); free(prev_lh); free(prev_lw); free(full);
                return NULL;
            }
            for (int c = 0; c < 3; c++) {
                const float *sp = rgb_in + (size_t)c * (size_t)height * (size_t)width;
                float       *dp = xt + (size_t)c * (size_t)th * (size_t)tw;
                for (int y = 0; y < th; y++) {
                    memcpy(dp + (size_t)y * (size_t)tw,
                           sp + (size_t)(py0 + y) * (size_t)width + (size_t)px0,
                           (size_t)tw * sizeof(float));
                }
            }

            float *enc = avae_encode_core(vae, xt, th, tw);
            free(xt);
            if (!enc) {
                free(left_tile);
                for (int k = 0; k < n_cols; k++) free(prev_row[k]);
                free(prev_row); free(prev_lh); free(prev_lw); free(full);
                return NULL;
            }

            int lh = th / 8, lw = tw / 8;
            if (r > 0 && prev_row[col]) {
                avae_blend_v_tile_ch(16, prev_row[col], prev_lh[col], prev_lw[col], enc, lh, lw, blend_lat);
            }
            if (col > 0 && left_tile) {
                avae_blend_h_tile_ch(16, left_tile, left_lh, left_lw, enc, lh, lw, blend_lat);
            }

            int ly0 = r * tile_lat_stride;
            int lx0 = col * tile_lat_stride;
            int copy_h = (r + 1 < n_rows) ? tile_lat_stride : (lat_h - ly0);
            int copy_w = (col + 1 < n_cols) ? tile_lat_stride : (lat_w - lx0);
            if (copy_h > lh) copy_h = lh;
            if (copy_w > lw) copy_w = lw;

            for (int c = 0; c < 16; c++) {
                const float *sp = enc  + (size_t)c * (size_t)lh * (size_t)lw;
                float       *dp = full + (size_t)c * (size_t)lat_h * (size_t)lat_w;
                for (int y = 0; y < copy_h; y++) {
                    memcpy(dp + (size_t)(ly0 + y) * (size_t)lat_w + (size_t)lx0,
                           sp + (size_t)y * (size_t)lw,
                           (size_t)copy_w * sizeof(float));
                }
            }

            free(left_tile);
            left_tile = avae_alloc_f32_aligned(16u * (size_t)lh * (size_t)lw);
            if (left_tile) memcpy(left_tile, enc, 16u * (size_t)lh * (size_t)lw * sizeof(float));
            left_lh = lh;
            left_lw = lw;

            free(prev_row[col]);
            prev_row[col] = enc;
            prev_lh[col] = lh;
            prev_lw[col] = lw;
        }
        free(left_tile);
    }

    for (int k = 0; k < n_cols; k++) free(prev_row[k]);
    free(prev_row); free(prev_lh); free(prev_lw);
    return full;
}

int tripi_anima_vae_encode(
    TriPiAnimaVae *vae,
    const float *rgb_chw_f32,
    int height,
    int width,
    bool normalize_latents,
    bool use_tiling,
    float *out_latents_16xHxW,
    char *err,
    size_t err_cap
) {
    if (!vae || !rgb_chw_f32 || !out_latents_16xHxW || height <= 0 || width <= 0) {
        avae_set_err(err, err_cap, "invalid arguments to tripi_anima_vae_encode");
        return -1;
    }
    if (!vae->has_encoder) {
        avae_set_err(err, err_cap,
                     "Wan 2.1 VAE encoder weights not loaded (checkpoint is decoder-only)");
        return -1;
    }
    if ((height % 8) != 0 || (width % 8) != 0) {
        avae_set_err(err, err_cap,
                     "Wan 2.1 VAE encode requires height (%d) and width (%d) divisible by 8",
                     height, width);
        return -1;
    }

    float *mu = NULL;
    if (use_tiling && (height > 256 || width > 256)) {
        mu = avae_encode_tiled(vae, rgb_chw_f32, height, width);
    } else {
        mu = avae_encode_core(vae, rgb_chw_f32, height, width);
    }
    if (!mu) {
        avae_set_err(err, err_cap, "Wan 2.1 VAE encode failed (OOM)");
        return -1;
    }

    int lat_h = height / 8;
    int lat_w = width  / 8;
    size_t lhw = (size_t)lat_h * (size_t)lat_w;

    if (normalize_latents) {
        for (int c = 0; c < 16; c++) {
            float m = vae->latents_mean[c];
            float inv_s = 1.0f / vae->latents_std[c];
            const float *src = mu + (size_t)c * lhw;
            float       *dst = out_latents_16xHxW + (size_t)c * lhw;
            for (size_t i = 0; i < lhw; i++) dst[i] = (src[i] - m) * inv_s;
        }
    } else {
        memcpy(out_latents_16xHxW, mu, 16u * lhw * sizeof(float));
    }

    free(mu);
    return 0;
}

int tripi_anima_vae_encode_rgb_u8(
    TriPiAnimaVae *vae,
    const uint8_t *rgb_hwc_u8,
    int height,
    int width,
    bool normalize_latents,
    bool use_tiling,
    float *out_latents_16xHxW,
    char *err,
    size_t err_cap
) {
    if (!vae || !rgb_hwc_u8 || !out_latents_16xHxW || height <= 0 || width <= 0) {
        avae_set_err(err, err_cap, "invalid arguments to tripi_anima_vae_encode_rgb_u8");
        return -1;
    }
    size_t hw = (size_t)height * (size_t)width;
    float *chw = avae_alloc_f32_aligned(3u * hw);
    if (!chw) {
        avae_set_err(err, err_cap, "OOM allocating RGB CHW buffer");
        return -1;
    }
    float *r = chw;
    float *g = chw + hw;
    float *b = chw + 2u * hw;
    const float inv1275 = 1.0f / 127.5f;
    for (size_t i = 0; i < hw; i++) {
        r[i] = (float)rgb_hwc_u8[i * 3u + 0u] * inv1275 - 1.0f;
        g[i] = (float)rgb_hwc_u8[i * 3u + 1u] * inv1275 - 1.0f;
        b[i] = (float)rgb_hwc_u8[i * 3u + 2u] * inv1275 - 1.0f;
    }
    int rc = tripi_anima_vae_encode(vae, chw, height, width, normalize_latents,
                                    use_tiling, out_latents_16xHxW, err, err_cap);
    free(chw);
    return rc;
}
