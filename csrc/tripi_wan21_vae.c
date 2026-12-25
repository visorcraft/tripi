/*
 * tripi_wan21_vae.c - Full Causal 3D AutoencoderKLWan VAE Decoder (Phase 5E-Video).
 *
 * Exact causal 3D implementation matching HuggingFace Diffusers AutoencoderKLWan:
 *   - Internal tensor layout per stage: [T, C, H, W] (contiguous CHW per frame)
 *   - WanCausalConv3d(kt, kh, kw): left temporal pad (kt - 1, 0), spatial pad (kh/2, kw/2)
 *   - WanResample(upsample3d): frame 0 bypasses time_conv (feat_cache = REP);
 *     subsequent frames apply causal time_conv(Cin -> 2*Cin, kt=3,1,1) ->
 *     interleave halves to 2x frames, then nearest-exact 2x spatial upsample + Conv2d(3x3)
 *   - WanRMS_norm: channel L2 normalization (eps=1e-12) * sqrt(C) * gamma (+ optional SiLU)
 *   - Spatial tiling driven by tripi_video_plan_spatial_tiles() with partition-of-unity blend
 *   - Shared TriPiExecutor work-stealing dispatch + ARMv9.2 NEON/BFMMLA + portable scalar
 *
 * Pure C11; zero abort()/exit() calls.
 */
#define _GNU_SOURCE

#include "tripi_wan21_vae.h"

#include "tripi_cpu_topo.h"
#include "tripi_executor.h"
#include "tripi_json.h"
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
#define WAN_VAE_HAS_NEON 1
#else
#define WAN_VAE_HAS_NEON 0
#endif

#ifdef __ARM_FEATURE_BF16_VECTOR_ARITHMETIC
#include "tripi_arm_bfmmla.h"
#define WAN_VAE_HAS_BFMMLA 1
#else
#define WAN_VAE_HAS_BFMMLA 0
#endif

static const float WAN21_DEFAULT_LATENTS_MEAN[16] = {
    -0.7571f, -0.7089f, -0.9113f,  0.1075f,
    -0.1745f,  0.9653f, -0.1517f,  1.5508f,
     0.4134f, -0.0715f,  0.5517f, -0.3632f,
    -0.1922f, -0.9497f,  0.2503f, -0.2921f
};

static const float WAN21_DEFAULT_LATENTS_STD[16] = {
    2.8184f, 1.4541f, 2.3275f, 2.6558f,
    1.2196f, 1.7708f, 2.6052f, 2.0743f,
    3.2687f, 2.1526f, 2.8652f, 1.5579f,
    1.6382f, 1.1253f, 2.8251f, 1.9160f
};

static void wvae_set_err(char *buf, size_t cap, const char *fmt, ...) {
    if (!buf || cap == 0u) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, cap, fmt, ap);
    va_end(ap);
}

static bool wvae_file_exists(const char *path) {
    struct stat st;
    return path && stat(path, &st) == 0 && S_ISREG(st.st_mode);
}

static bool wvae_dir_exists(const char *path) {
    struct stat st;
    return path && stat(path, &st) == 0 && S_ISDIR(st.st_mode);
}

static float *wvae_alloc_f32(size_t count) {
    void *p = NULL;
    size_t bytes = count * sizeof(float);
    if (bytes == 0u) bytes = 64u;
    if (posix_memalign(&p, 64u, bytes) != 0) return NULL;
    return (float *)p;
}

static inline float wvae_st_f32(const TriPiStTensor *t, size_t idx) {
    if (t->dtype == TRIPI_ST_F32) {
        float f = 0.0f;
        memcpy(&f, t->ptr + idx * 4u, 4u);
        return f;
    } else if (t->dtype == TRIPI_ST_BF16) {
        uint16_t b = 0u;
        memcpy(&b, t->ptr + idx * 2u, 2u);
        uint32_t bits = (uint32_t)b << 16;
        float f = 0.0f;
        memcpy(&f, &bits, sizeof(f));
        return f;
    } else if (t->dtype == TRIPI_ST_F16) {
        uint16_t h = 0u;
        memcpy(&h, t->ptr + idx * 2u, 2u);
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
        float f = 0.0f;
        memcpy(&f, &fbits, sizeof(f));
        return f;
    }
    return 0.0f;
}

/* ============================================================================
 * Public Defaults
 * ============================================================================ */

void tripi_wan21_vae_config_default(TriPiWan21VaeConfig *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->z_dim                 = 16;
    cfg->base_dim              = 96;
    cfg->dim_mult[0]           = 1;
    cfg->dim_mult[1]           = 2;
    cfg->dim_mult[2]           = 4;
    cfg->dim_mult[3]           = 4;
    cfg->num_res_blocks        = 2;
    cfg->temperal_downsample[0] = false;
    cfg->temperal_downsample[1] = true;
    cfg->temperal_downsample[2] = true;
    cfg->scale_factor_spatial  = 8;
    cfg->scale_factor_temporal = 4;
    for (int i = 0; i < TRIPI_WAN21_VAE_MAX_Z_DIM; i++) {
        cfg->latents_mean[i] = (i < 16) ? WAN21_DEFAULT_LATENTS_MEAN[i] : 0.0f;
        cfg->latents_std[i]  = (i < 16) ? WAN21_DEFAULT_LATENTS_STD[i]  : 1.0f;
    }
}

void tripi_wan21_vae_decode_opts_default(TriPiWan21VaeDecodeOpts *opts) {
    if (!opts) return;
    memset(opts, 0, sizeof(*opts));
    opts->unscale_latents          = true;
    opts->use_feat_cache           = true;
    opts->temporal_chunk_lat       = 1;
    opts->use_spatial_tiling       = false;
    opts->spatial_tile_lat_w       = 32u;
    opts->spatial_tile_lat_h       = 32u;
    opts->spatial_tile_lat_overlap = 8u;
    opts->cancel                   = NULL;
}

/* ============================================================================
 * 3D Conv & Block Weight Structures
 * ============================================================================ */

typedef struct {
    int    cout;
    int    cin;
    int    kh;
    int    kw;
    int    k_pad;
    float *w;
#if WAN_VAE_HAS_BFMMLA
    bfloat16_t *w_bf16;
#endif
} WanConv2dSlice;

typedef struct {
    int            cout;
    int            cin;
    int            kt; /* 1 or 3 */
    int            kh; /* 1 or 3 */
    int            kw; /* 1 or 3 */
    WanConv2dSlice t_slice[3];
    float         *b;  /* [cout] */
    uint64_t       weight_bytes;
} WanConv3dW;

typedef struct {
    int        in_ch;
    int        out_ch;
    float     *norm1_g;
    WanConv3dW conv1;
    float     *norm2_g;
    WanConv3dW conv2;
    bool       has_shortcut;
    WanConv3dW shortcut;
} WanResBlockW;

typedef struct {
    int        dim;
    float     *norm_g;
    WanConv3dW to_qkv; /* kt=1, kh=1, kw=1 */
    WanConv3dW proj;   /* kt=1, kh=1, kw=1 */
} WanAttnBlockW;

typedef struct {
    WanResBlockW *resnets;
    int           n_resnets;
    bool          has_upsampler;
    bool          has_time_conv;
    WanConv3dW    time_conv;     /* [2*C, C, 3, 1, 1] when has_time_conv */
    WanConv3dW    upsample_conv; /* [C_next, C, 1, 3, 3] */
} WanUpBlockW;

struct TriPiWan21Vae {
    TriPiWan21VaeConfig cfg;
    TriPiExecutor      *exec;
    int                 n_threads;
    uint64_t            total_weight_bytes;
    int                 n_cache_slots;

    WanConv3dW    post_quant_conv;
    WanConv3dW    conv_in;

    WanResBlockW  mid_res0;
    WanAttnBlockW mid_attn;
    WanResBlockW  mid_res1;

    WanUpBlockW   up[4];

    float        *norm_out_g;
    WanConv3dW    conv_out;
};

static void conv2d_slice_free(WanConv2dSlice *s) {
    if (!s) return;
    free(s->w);
    s->w = NULL;
#if WAN_VAE_HAS_BFMMLA
    free(s->w_bf16);
    s->w_bf16 = NULL;
#endif
}

static void conv3d_free(WanConv3dW *c) {
    if (!c) return;
    for (int dt = 0; dt < 3; dt++) conv2d_slice_free(&c->t_slice[dt]);
    free(c->b);
    c->b = NULL;
}

static void resblock_free(WanResBlockW *r) {
    if (!r) return;
    free(r->norm1_g); r->norm1_g = NULL;
    conv3d_free(&r->conv1);
    free(r->norm2_g); r->norm2_g = NULL;
    conv3d_free(&r->conv2);
    if (r->has_shortcut) conv3d_free(&r->shortcut);
}

static float *load_gamma(const TriPiSafetensors *st, const char *name, int C,
                         uint64_t *bytes_acc, char *err, size_t err_cap) {
    const TriPiStTensor *t = tripi_st_find(st, name);
    if (!t || (int)t->n_elems != C) {
        wvae_set_err(err, err_cap, "missing or invalid Wan VAE gamma tensor: %s (expected %d elems)", name, C);
        return NULL;
    }
    float *out = wvae_alloc_f32((size_t)C);
    if (!out) {
        wvae_set_err(err, err_cap, "OOM allocating gamma %s", name);
        return NULL;
    }
    for (int i = 0; i < C; i++) out[i] = wvae_st_f32(t, (size_t)i);
    if (bytes_acc) *bytes_acc += (uint64_t)C * sizeof(float);
    return out;
}

static int load_conv3d(const TriPiSafetensors *st,
                       const char *w_name,
                       const char *b_name,
                       int exp_cout, int exp_cin,
                       int exp_kt, int exp_kh, int exp_kw,
                       WanConv3dW *out,
                       uint64_t *bytes_acc,
                       char *err, size_t err_cap) {
    memset(out, 0, sizeof(*out));
    const TriPiStTensor *tw = tripi_st_find(st, w_name);
    const TriPiStTensor *tb = tripi_st_find(st, b_name);
    if (!tw || !tb) {
        wvae_set_err(err, err_cap, "missing Wan VAE conv tensor: %s / %s", w_name, b_name);
        return -1;
    }

    int cout = 0, cin = 0, kt = 1, kh = 1, kw = 1;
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
        wvae_set_err(err, err_cap, "unexpected ndims=%d for %s", tw->ndims, w_name);
        return -1;
    }

    if (cout != exp_cout || cin != exp_cin || kt != exp_kt ||
        kh != exp_kh || kw != exp_kw || (int)tb->n_elems != cout ||
        (kt != 1 && kt != 3)) {
        wvae_set_err(err, err_cap,
                     "shape mismatch for %s: got [%d,%d,%d,%d,%d] expected [%d,%d,%d,%d,%d]",
                     w_name, cout, cin, kt, kh, kw,
                     exp_cout, exp_cin, exp_kt, exp_kh, exp_kw);
        return -1;
    }

    float *b = wvae_alloc_f32((size_t)cout);
    if (!b) {
        wvae_set_err(err, err_cap, "OOM allocating bias %s", b_name);
        return -1;
    }
    for (int oc = 0; oc < cout; oc++) b[oc] = wvae_st_f32(tb, (size_t)oc);

    out->cout = cout;
    out->cin  = cin;
    out->kt   = kt;
    out->kh   = kh;
    out->kw   = kw;
    out->b    = b;

    uint64_t total_b = (uint64_t)cout * sizeof(float);
    size_t k2 = (size_t)kh * (size_t)kw;
    int K = cin * (int)k2;
    int k_pad = (K + 3) & ~3;

    for (int dt = 0; dt < kt; dt++) {
        float *w = wvae_alloc_f32((size_t)cout * (size_t)K);
        if (!w) {
            conv3d_free(out);
            wvae_set_err(err, err_cap, "OOM allocating conv slice %s", w_name);
            return -1;
        }
        for (int oc = 0; oc < cout; oc++) {
            for (int ic = 0; ic < cin; ic++) {
                size_t src_base = (((size_t)oc * (size_t)cin + (size_t)ic) * (size_t)kt + (size_t)dt) * k2;
                size_t dst_base = ((size_t)oc * (size_t)cin + (size_t)ic) * k2;
                for (size_t s = 0u; s < k2; s++) {
                    w[dst_base + s] = wvae_st_f32(tw, src_base + s);
                }
            }
        }

        WanConv2dSlice *sl = &out->t_slice[dt];
        sl->cout  = cout;
        sl->cin   = cin;
        sl->kh    = kh;
        sl->kw    = kw;
        sl->k_pad = k_pad;
        sl->w     = w;

#if WAN_VAE_HAS_BFMMLA
        {
            void *p = NULL;
            size_t bytes = (size_t)cout * (size_t)k_pad * sizeof(bfloat16_t);
            if (bytes == 0u) bytes = 64u;
            if (posix_memalign(&p, 64u, bytes) != 0) {
                conv3d_free(out);
                wvae_set_err(err, err_cap, "OOM allocating BF16 conv slice %s", w_name);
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
            sl->w_bf16 = wb;
            free(w);
            sl->w = NULL;
            total_b += (uint64_t)bytes;
        }
#else
        total_b += (uint64_t)cout * (uint64_t)K * sizeof(float);
#endif
    }

    out->weight_bytes = total_b;
    if (bytes_acc) *bytes_acc += total_b;
    return 0;
}

static int load_resblock(const TriPiSafetensors *st,
                         const char *prefix,
                         int in_ch, int out_ch,
                         WanResBlockW *r,
                         uint64_t *bytes_acc,
                         char *err, size_t err_cap) {
    char k1[256], k2[256];
    memset(r, 0, sizeof(*r));
    r->in_ch        = in_ch;
    r->out_ch       = out_ch;
    r->has_shortcut = (in_ch != out_ch);

    snprintf(k1, sizeof(k1), "%s.norm1.gamma", prefix);
    r->norm1_g = load_gamma(st, k1, in_ch, bytes_acc, err, err_cap);
    if (!r->norm1_g) return -1;

    snprintf(k1, sizeof(k1), "%s.conv1.weight", prefix);
    snprintf(k2, sizeof(k2), "%s.conv1.bias", prefix);
    if (load_conv3d(st, k1, k2, out_ch, in_ch, 3, 3, 3, &r->conv1, bytes_acc, err, err_cap) != 0) {
        return -1;
    }

    snprintf(k1, sizeof(k1), "%s.norm2.gamma", prefix);
    r->norm2_g = load_gamma(st, k1, out_ch, bytes_acc, err, err_cap);
    if (!r->norm2_g) return -1;

    snprintf(k1, sizeof(k1), "%s.conv2.weight", prefix);
    snprintf(k2, sizeof(k2), "%s.conv2.bias", prefix);
    if (load_conv3d(st, k1, k2, out_ch, out_ch, 3, 3, 3, &r->conv2, bytes_acc, err, err_cap) != 0) {
        return -1;
    }

    if (r->has_shortcut) {
        snprintf(k1, sizeof(k1), "%s.conv_shortcut.weight", prefix);
        snprintf(k2, sizeof(k2), "%s.conv_shortcut.bias", prefix);
        if (load_conv3d(st, k1, k2, out_ch, in_ch, 1, 1, 1, &r->shortcut, bytes_acc, err, err_cap) != 0) {
            return -1;
        }
    }
    return 0;
}

static void parse_vae_config_json(const char *cfg_path, TriPiWan21VaeConfig *cfg) {
    if (!wvae_file_exists(cfg_path)) return;
    TriPiJson *root = tripi_json_parse_file(cfg_path);
    if (!root || root->type != TRIPI_JSON_OBJECT) {
        tripi_json_free(root);
        return;
    }

    int64_t z_dim = tripi_json_get_i64(root, "z_dim", cfg->z_dim);
    if (z_dim > 0 && z_dim <= TRIPI_WAN21_VAE_MAX_Z_DIM) cfg->z_dim = (int)z_dim;

    int64_t base_dim = tripi_json_get_i64(root, "base_dim", cfg->base_dim);
    if (base_dim > 0 && base_dim <= 2048) cfg->base_dim = (int)base_dim;

    int64_t nrb = tripi_json_get_i64(root, "num_res_blocks", cfg->num_res_blocks);
    if (nrb >= 1 && nrb <= 8) cfg->num_res_blocks = (int)nrb;

    const TriPiJson *dm = tripi_json_get(root, "dim_mult");
    if (dm && dm->type == TRIPI_JSON_ARRAY && dm->v.arr.len == 4u) {
        for (size_t i = 0u; i < 4u; i++) {
            const TriPiJson *it = dm->v.arr.items[i];
            if (it && it->type == TRIPI_JSON_NUMBER && it->v.num >= 1.0) {
                cfg->dim_mult[i] = (int)it->v.num;
            }
        }
    }

    const TriPiJson *td = tripi_json_get(root, "temperal_downsample");
    if (!td) td = tripi_json_get(root, "temporal_downsample");
    if (td && td->type == TRIPI_JSON_ARRAY && td->v.arr.len == 3u) {
        int n_temp = 0;
        for (size_t i = 0u; i < 3u; i++) {
            const TriPiJson *it = td->v.arr.items[i];
            if (it && it->type == TRIPI_JSON_BOOL) {
                cfg->temperal_downsample[i] = it->v.b;
                if (it->v.b) n_temp++;
            }
        }
        cfg->scale_factor_temporal = 1 << n_temp;
    }

    const TriPiJson *lm = tripi_json_get(root, "latents_mean");
    if (lm && lm->type == TRIPI_JSON_ARRAY) {
        for (size_t i = 0u; i < lm->v.arr.len && (int)i < TRIPI_WAN21_VAE_MAX_Z_DIM; i++) {
            const TriPiJson *it = lm->v.arr.items[i];
            if (it && it->type == TRIPI_JSON_NUMBER) cfg->latents_mean[i] = (float)it->v.num;
        }
    }
    const TriPiJson *ls = tripi_json_get(root, "latents_std");
    if (ls && ls->type == TRIPI_JSON_ARRAY) {
        for (size_t i = 0u; i < ls->v.arr.len && (int)i < TRIPI_WAN21_VAE_MAX_Z_DIM; i++) {
            const TriPiJson *it = ls->v.arr.items[i];
            if (it && it->type == TRIPI_JSON_NUMBER) cfg->latents_std[i] = (float)it->v.num;
        }
    }
    tripi_json_free(root);
}

TriPiWan21Vae *tripi_wan21_vae_load(const char *path,
                                    int n_threads,
                                    char *err,
                                    size_t err_cap) {
    if (!path || !path[0]) {
        wvae_set_err(err, err_cap, "Wan21 VAE path is empty");
        return NULL;
    }

    char resolved_st[1024]  = {0};
    char resolved_cfg[1024] = {0};

    if (wvae_file_exists(path)) {
        snprintf(resolved_st, sizeof(resolved_st), "%s", path);
        const char *slash = strrchr(path, '/');
        if (slash) {
            size_t dlen = (size_t)(slash - path);
            if (dlen + 13u < sizeof(resolved_cfg)) {
                snprintf(resolved_cfg, sizeof(resolved_cfg), "%.*s/config.json", (int)dlen, path);
            }
        } else {
            snprintf(resolved_cfg, sizeof(resolved_cfg), "%s", "config.json");
        }
    } else if (wvae_dir_exists(path)) {
        snprintf(resolved_st, sizeof(resolved_st), "%s/diffusion_pytorch_model.safetensors", path);
        snprintf(resolved_cfg, sizeof(resolved_cfg), "%s/config.json", path);
        if (!wvae_file_exists(resolved_st)) {
            snprintf(resolved_st, sizeof(resolved_st), "%s/vae/diffusion_pytorch_model.safetensors", path);
            snprintf(resolved_cfg, sizeof(resolved_cfg), "%s/vae/config.json", path);
        }
        if (!wvae_file_exists(resolved_st)) {
            snprintf(resolved_st, sizeof(resolved_st), "%s/diffusers_merged/vae/diffusion_pytorch_model.safetensors", path);
            snprintf(resolved_cfg, sizeof(resolved_cfg), "%s/diffusers_merged/vae/config.json", path);
        }
    } else {
        wvae_set_err(err, err_cap, "Wan21 VAE path does not exist: %s", path);
        return NULL;
    }

    TriPiSafetensors *st = tripi_st_open(resolved_st, err, err_cap);
    if (!st) return NULL;

    TriPiWan21Vae *vae = (TriPiWan21Vae *)calloc(1u, sizeof(*vae));
    if (!vae) {
        tripi_st_close(st);
        wvae_set_err(err, err_cap, "OOM allocating TriPiWan21Vae");
        return NULL;
    }

    tripi_wan21_vae_config_default(&vae->cfg);
    parse_vae_config_json(resolved_cfg, &vae->cfg);

    if (n_threads <= 0) {
        const TriPiCpuTopo *topo = tripi_cpu_topo();
        vae->n_threads = (topo && topo->valid) ? 8 : 4;
    } else {
        vae->n_threads = n_threads;
    }
    if (vae->n_threads > TRIPI_EXEC_MAX_THREADS) vae->n_threads = TRIPI_EXEC_MAX_THREADS;

    if (vae->n_threads > 1) {
        TriPiExecutorConfig ecfg;
        tripi_executor_config_default(&ecfg);
        ecfg.n_threads  = vae->n_threads;
        ecfg.pin_caller = false;
        vae->exec = tripi_executor_create(&ecfg);
    }

    const int z_dim   = vae->cfg.z_dim;
    const int base    = vae->cfg.base_dim;
    const int top_ch  = base * vae->cfg.dim_mult[3];
    const int n_up_res = vae->cfg.num_res_blocks + 1;
    uint64_t bytes_acc = 0u;

    /* Derive exact AutoencoderKLWan decoder channel schedule:
     *   dims = [base*mult[3], base*mult[3], base*mult[2], base*mult[1], base*mult[0]]
     *   For up_block u in 0..3:
     *     in_ch  = (u == 0) ? top_ch : (prev_out_ch / 2)
     *     out_ch = base * dim_mult[3 - u]
     *     upsample_conv (u < 3): out_ch -> out_ch / 2 */
    if (load_conv3d(st, "post_quant_conv.weight", "post_quant_conv.bias",
                    z_dim, z_dim, 1, 1, 1, &vae->post_quant_conv, &bytes_acc, err, err_cap) != 0 ||
        load_conv3d(st, "decoder.conv_in.weight", "decoder.conv_in.bias",
                    top_ch, z_dim, 3, 3, 3, &vae->conv_in, &bytes_acc, err, err_cap) != 0 ||
        load_resblock(st, "decoder.mid_block.resnets.0",
                      top_ch, top_ch, &vae->mid_res0, &bytes_acc, err, err_cap) != 0) {
        tripi_st_close(st);
        tripi_wan21_vae_free(vae);
        return NULL;
    }

    vae->mid_attn.dim    = top_ch;
    vae->mid_attn.norm_g = load_gamma(st, "decoder.mid_block.attentions.0.norm.gamma",
                                      top_ch, &bytes_acc, err, err_cap);
    if (!vae->mid_attn.norm_g ||
        load_conv3d(st, "decoder.mid_block.attentions.0.to_qkv.weight",
                    "decoder.mid_block.attentions.0.to_qkv.bias",
                    top_ch * 3, top_ch, 1, 1, 1, &vae->mid_attn.to_qkv, &bytes_acc, err, err_cap) != 0 ||
        load_conv3d(st, "decoder.mid_block.attentions.0.proj.weight",
                    "decoder.mid_block.attentions.0.proj.bias",
                    top_ch, top_ch, 1, 1, 1, &vae->mid_attn.proj, &bytes_acc, err, err_cap) != 0 ||
        load_resblock(st, "decoder.mid_block.resnets.1",
                      top_ch, top_ch, &vae->mid_res1, &bytes_acc, err, err_cap) != 0) {
        tripi_st_close(st);
        tripi_wan21_vae_free(vae);
        return NULL;
    }

    /* Count causal feat_cache slots: conv_in(1) + mid_res0(2) + mid_res1(2) + up_blocks + conv_out(1) */
    int cache_slots = 1 + 2 + 2 + 1;
    int cur_in = top_ch;
    for (int u = 0; u < 4; u++) {
        WanUpBlockW *ub = &vae->up[u];
        int out_c = base * vae->cfg.dim_mult[3 - u];
        ub->n_resnets = n_up_res;
        ub->resnets   = (WanResBlockW *)calloc((size_t)n_up_res, sizeof(WanResBlockW));
        if (!ub->resnets) {
            tripi_st_close(st);
            tripi_wan21_vae_free(vae);
            wvae_set_err(err, err_cap, "OOM allocating up_block resnets");
            return NULL;
        }
        for (int r = 0; r < n_up_res; r++) {
            char pfx[128];
            snprintf(pfx, sizeof(pfx), "decoder.up_blocks.%d.resnets.%d", u, r);
            if (load_resblock(st, pfx, cur_in, out_c, &ub->resnets[r], &bytes_acc, err, err_cap) != 0) {
                tripi_st_close(st);
                tripi_wan21_vae_free(vae);
                return NULL;
            }
            cur_in = out_c;
            cache_slots += 2;
        }
        ub->has_upsampler = (u < 3);
        if (ub->has_upsampler) {
            /* Decoder temperal_upsample is reversed temperal_downsample: idx = 2 - u */
            ub->has_time_conv = vae->cfg.temperal_downsample[2 - u];
            if (ub->has_time_conv) {
                char kw[160], kb[160];
                snprintf(kw, sizeof(kw), "decoder.up_blocks.%d.upsamplers.0.time_conv.weight", u);
                snprintf(kb, sizeof(kb), "decoder.up_blocks.%d.upsamplers.0.time_conv.bias", u);
                if (load_conv3d(st, kw, kb, out_c * 2, out_c, 3, 1, 1,
                                &ub->time_conv, &bytes_acc, err, err_cap) != 0) {
                    tripi_st_close(st);
                    tripi_wan21_vae_free(vae);
                    return NULL;
                }
                cache_slots += 1;
            }
            int next_c = out_c / 2;
            char kw[160], kb[160];
            snprintf(kw, sizeof(kw), "decoder.up_blocks.%d.upsamplers.0.resample.1.weight", u);
            snprintf(kb, sizeof(kb), "decoder.up_blocks.%d.upsamplers.0.resample.1.bias", u);
            if (load_conv3d(st, kw, kb, next_c, out_c, 1, 3, 3,
                            &ub->upsample_conv, &bytes_acc, err, err_cap) != 0) {
                tripi_st_close(st);
                tripi_wan21_vae_free(vae);
                return NULL;
            }
            cur_in = next_c;
        }
    }

    int final_ch = base * vae->cfg.dim_mult[0];
    vae->norm_out_g = load_gamma(st, "decoder.norm_out.gamma", final_ch, &bytes_acc, err, err_cap);
    if (!vae->norm_out_g ||
        load_conv3d(st, "decoder.conv_out.weight", "decoder.conv_out.bias",
                    3, final_ch, 3, 3, 3, &vae->conv_out, &bytes_acc, err, err_cap) != 0) {
        tripi_st_close(st);
        tripi_wan21_vae_free(vae);
        return NULL;
    }

    vae->n_cache_slots      = cache_slots;
    vae->total_weight_bytes = bytes_acc;
    tripi_st_close(st);
    return vae;
}

void tripi_wan21_vae_free(TriPiWan21Vae *vae) {
    if (!vae) return;
    if (vae->exec) {
        tripi_executor_destroy(vae->exec);
        vae->exec = NULL;
    }
    conv3d_free(&vae->post_quant_conv);
    conv3d_free(&vae->conv_in);
    resblock_free(&vae->mid_res0);
    free(vae->mid_attn.norm_g);
    conv3d_free(&vae->mid_attn.to_qkv);
    conv3d_free(&vae->mid_attn.proj);
    resblock_free(&vae->mid_res1);
    for (int u = 0; u < 4; u++) {
        if (vae->up[u].resnets) {
            for (int r = 0; r < vae->up[u].n_resnets; r++) {
                resblock_free(&vae->up[u].resnets[r]);
            }
            free(vae->up[u].resnets);
        }
        if (vae->up[u].has_time_conv) conv3d_free(&vae->up[u].time_conv);
        if (vae->up[u].has_upsampler) conv3d_free(&vae->up[u].upsample_conv);
    }
    free(vae->norm_out_g);
    conv3d_free(&vae->conv_out);
    free(vae);
}

void tripi_wan21_vae_get_config(const TriPiWan21Vae *vae, TriPiWan21VaeConfig *out) {
    if (!vae || !out) return;
    *out = vae->cfg;
}

uint64_t tripi_wan21_vae_weight_bytes(const TriPiWan21Vae *vae) {
    return vae ? vae->total_weight_bytes : 0u;
}

int tripi_wan21_vae_output_frames(const TriPiWan21Vae *vae, int lat_t) {
    if (lat_t <= 0) return 0;
    if (lat_t == 1) return 1;
    int sf = (vae && vae->cfg.scale_factor_temporal > 0) ? vae->cfg.scale_factor_temporal : 4;
    return 1 + sf * (lat_t - 1);
}

/* ============================================================================
 * Per-Frame Kernels (WanRMS_norm + 2D Conv Slice w/ TriPiExecutor + BFMMLA)
 * ============================================================================ */

typedef struct {
    float       *dst;
    const float *src;
    const float *gamma;
    int          C;
    size_t       HW;
    bool         apply_silu;
} WanRmsCtx;

static void wan_rms_task(int tid, int nt, void *arg) {
    const WanRmsCtx *c = (const WanRmsCtx *)arg;
    size_t p_start = (c->HW * (size_t)tid) / (size_t)nt;
    size_t p_end   = (c->HW * (size_t)(tid + 1)) / (size_t)nt;
    const int C = c->C;
    const size_t HW = c->HW;
    const float scale = sqrtf((float)C);
    size_t p = p_start;

#if WAN_VAE_HAS_NEON
    const float32x4_t v_eps = vdupq_n_f32(1e-12f);
    const float32x4_t v_sc  = vdupq_n_f32(scale);
    for (; p + 4u <= p_end; p += 4u) {
        float32x4_t ss = vdupq_n_f32(0.0f);
        for (int ch = 0; ch < C; ch++) {
            float32x4_t v = vld1q_f32(c->src + (size_t)ch * HW + p);
            ss = vfmaq_f32(ss, v, v);
        }
        float32x4_t l2   = vmaxq_f32(vsqrtq_f32(ss), v_eps);
        float32x4_t mult = vdivq_f32(v_sc, l2);
        if (c->apply_silu) {
            for (int ch = 0; ch < C; ch++) {
                float32x4_t v = vmulq_f32(vmulq_f32(vld1q_f32(c->src + (size_t)ch * HW + p), mult),
                                          vdupq_n_f32(c->gamma[ch]));
                vst1q_f32(c->dst + (size_t)ch * HW + p, tripi_silu_f32x4(v));
            }
        } else {
            for (int ch = 0; ch < C; ch++) {
                float32x4_t v = vmulq_f32(vmulq_f32(vld1q_f32(c->src + (size_t)ch * HW + p), mult),
                                          vdupq_n_f32(c->gamma[ch]));
                vst1q_f32(c->dst + (size_t)ch * HW + p, v);
            }
        }
    }
#endif
    for (; p < p_end; p++) {
        float ss = 0.0f;
        for (int ch = 0; ch < C; ch++) {
            float v = c->src[(size_t)ch * HW + p];
            ss += v * v;
        }
        float l2 = sqrtf(ss);
        if (l2 < 1e-12f) l2 = 1e-12f;
        float mult = scale / l2;
        if (c->apply_silu) {
            for (int ch = 0; ch < C; ch++) {
                float v = c->src[(size_t)ch * HW + p] * mult * c->gamma[ch];
                c->dst[(size_t)ch * HW + p] = tripi_silu_f32(v);
            }
        } else {
            for (int ch = 0; ch < C; ch++) {
                c->dst[(size_t)ch * HW + p] = c->src[(size_t)ch * HW + p] * mult * c->gamma[ch];
            }
        }
    }
}

static void run_wan_rms_tchw(TriPiExecutor *exec,
                             float *dst,
                             const float *src,
                             const float *gamma,
                             int T, int C, int H, int W,
                             bool apply_silu) {
    size_t HW = (size_t)H * (size_t)W;
    size_t frame_elems = (size_t)C * HW;
    for (int t = 0; t < T; t++) {
        WanRmsCtx ctx = {
            dst + (size_t)t * frame_elems,
            src + (size_t)t * frame_elems,
            gamma, C, HW, apply_silu
        };
        if (exec && HW >= 2048u) {
            tripi_executor_dispatch(exec, wan_rms_task, &ctx);
        } else {
            wan_rms_task(0, 1, &ctx);
        }
    }
}

typedef struct {
    float                *Y;          /* [Cout, HW] */
    const float          *X;          /* [Cin, HW] */
    const WanConv2dSlice *sl;
    const float          *bias;       /* Optional [Cout], applied when !accumulate */
    int                   H;
    int                   W;
    bool                  accumulate;
} WanConv2dCtx;

#if WAN_VAE_HAS_BFMMLA
static inline void wvae_pack_col8_bf16(const float * restrict col_f32,
                                       bfloat16_t * restrict x_pairs,
                                       int nk4,
                                       int mpairs) {
    for (int g = 0; g < nk4; g++) {
        const float *r0 = col_f32 + (size_t)(g * 4 + 0) * 8u;
        const float *r1 = col_f32 + (size_t)(g * 4 + 1) * 8u;
        const float *r2 = col_f32 + (size_t)(g * 4 + 2) * 8u;
        const float *r3 = col_f32 + (size_t)(g * 4 + 3) * 8u;
        float32x4_t a0 = vld1q_f32(r0), a1 = vld1q_f32(r1);
        float32x4_t a2 = vld1q_f32(r2), a3 = vld1q_f32(r3);
        float32x4_t t0 = vtrn1q_f32(a0, a1), t1 = vtrn2q_f32(a0, a1);
        float32x4_t t2 = vtrn1q_f32(a2, a3), t3 = vtrn2q_f32(a2, a3);
        float32x4_t c0 = vcombine_f32(vget_low_f32(t0), vget_low_f32(t2));
        float32x4_t c1 = vcombine_f32(vget_low_f32(t1), vget_low_f32(t3));
        vst1q_bf16(x_pairs + (size_t)g * 8u, vcombine_bf16(vcvt_bf16_f32(c0), vcvt_bf16_f32(c1)));
        if (mpairs >= 2) {
            float32x4_t c2 = vcombine_f32(vget_high_f32(t0), vget_high_f32(t2));
            float32x4_t c3 = vcombine_f32(vget_high_f32(t1), vget_high_f32(t3));
            vst1q_bf16(x_pairs + ((size_t)nk4 + (size_t)g) * 8u,
                       vcombine_bf16(vcvt_bf16_f32(c2), vcvt_bf16_f32(c3)));
        }
        if (mpairs >= 3) {
            float32x4_t b0 = vld1q_f32(r0 + 4), b1 = vld1q_f32(r1 + 4);
            float32x4_t b2 = vld1q_f32(r2 + 4), b3 = vld1q_f32(r3 + 4);
            float32x4_t u0 = vtrn1q_f32(b0, b1), u1 = vtrn2q_f32(b0, b1);
            float32x4_t u2 = vtrn1q_f32(b2, b3), u3 = vtrn2q_f32(b2, b3);
            float32x4_t c4 = vcombine_f32(vget_low_f32(u0), vget_low_f32(u2));
            float32x4_t c5 = vcombine_f32(vget_low_f32(u1), vget_low_f32(u3));
            vst1q_bf16(x_pairs + ((size_t)2u * (size_t)nk4 + (size_t)g) * 8u,
                       vcombine_bf16(vcvt_bf16_f32(c4), vcvt_bf16_f32(c5)));
            if (mpairs >= 4) {
                float32x4_t c6 = vcombine_f32(vget_high_f32(u0), vget_high_f32(u2));
                float32x4_t c7 = vcombine_f32(vget_high_f32(u1), vget_high_f32(u3));
                vst1q_bf16(x_pairs + ((size_t)3u * (size_t)nk4 + (size_t)g) * 8u,
                           vcombine_bf16(vcvt_bf16_f32(c6), vcvt_bf16_f32(c7)));
            }
        }
    }
}

static void wan_conv2d_task(int tid, int nt, void *arg) {
    const WanConv2dCtx *ctx = (const WanConv2dCtx *)arg;
    const WanConv2dSlice *sl = ctx->sl;
    const int H = ctx->H, W = ctx->W;
    const size_t HW = (size_t)H * (size_t)W;
    const size_t p_start = (HW * (size_t)tid) / (size_t)nt;
    const size_t p_end   = (HW * (size_t)(tid + 1)) / (size_t)nt;
    if (p_start >= p_end) return;

    const int K = sl->cin * sl->kh * sl->kw;
    const int k_pad = sl->k_pad;
    const int nk4 = k_pad / 4;
    const int Cout = sl->cout;
    const size_t blk_stride = (size_t)4u * (size_t)nk4 * 8u;

    float *col_f32 = wvae_alloc_f32((size_t)k_pad * 8u);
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

            if (sl->kh == 1 && sl->kw == 1) {
                for (int ic = 0; ic < sl->cin; ic++) {
                    const float *xrow = ctx->X + (size_t)ic * HW + p0;
                    float *crow = col_f32 + (size_t)ic * 8u;
                    for (int m = 0; m < mc; m++) crow[m] = xrow[m];
                    for (int m = mc; m < 8; m++) crow[m] = 0.0f;
                }
            } else {
                int ys[8], xs[8];
                for (int m = 0; m < mc; m++) {
                    size_t p = p0 + (size_t)m;
                    ys[m] = (int)(p / (size_t)W);
                    xs[m] = (int)(p % (size_t)W);
                }
                for (int ic = 0; ic < sl->cin; ic++) {
                    const float *xplane = ctx->X + (size_t)ic * HW;
                    for (int ky = 0; ky < 3; ky++) {
                        int dy = ky - 1;
                        for (int kx = 0; kx < 3; kx++) {
                            int dx = kx - 1;
                            float *crow = col_f32 + (size_t)((ic * 3 + ky) * 3 + kx) * 8u;
                            for (int m = 0; m < mc; m++) {
                                int y = ys[m] + dy;
                                int x = xs[m] + dx;
                                crow[m] = ((unsigned)y < (unsigned)H && (unsigned)x < (unsigned)W)
                                              ? xplane[(size_t)y * (size_t)W + (size_t)x]
                                              : 0.0f;
                            }
                            for (int m = mc; m < 8; m++) crow[m] = 0.0f;
                        }
                    }
                }
            }
            wvae_pack_col8_bf16(col_f32, x_pairs_all + (size_t)bi * blk_stride, nk4, mpairs);
        }

        const bfloat16_t *wb = sl->w_bf16;
        int oc = 0;
        for (; oc + 4 <= Cout; oc += 4) {
            const bfloat16_t *w0 = wb + (size_t)(oc + 0) * (size_t)k_pad;
            const bfloat16_t *w1 = wb + (size_t)(oc + 1) * (size_t)k_pad;
            const bfloat16_t *w2 = wb + (size_t)(oc + 2) * (size_t)k_pad;
            const bfloat16_t *w3 = wb + (size_t)(oc + 3) * (size_t)k_pad;
            float b0 = (!ctx->accumulate && ctx->bias) ? ctx->bias[oc + 0] : 0.0f;
            float b1 = (!ctx->accumulate && ctx->bias) ? ctx->bias[oc + 1] : 0.0f;
            float b2 = (!ctx->accumulate && ctx->bias) ? ctx->bias[oc + 2] : 0.0f;
            float b3 = (!ctx->accumulate && ctx->bias) ? ctx->bias[oc + 3] : 0.0f;
            for (int bi = 0; bi < n_blks; bi++) {
                size_t p0 = p_tile + (size_t)bi * 8u;
                int mc = blk_mc[bi];
                float o0[8], o1[8], o2[8], o3[8];
                tripi_bfmmla_4rows_m8(w0, w1, w2, w3, x_pairs_all + (size_t)bi * blk_stride,
                                      nk4, blk_mp[bi], o0, o1, o2, o3);
                float *y0 = ctx->Y + (size_t)(oc + 0) * HW + p0;
                float *y1 = ctx->Y + (size_t)(oc + 1) * HW + p0;
                float *y2 = ctx->Y + (size_t)(oc + 2) * HW + p0;
                float *y3 = ctx->Y + (size_t)(oc + 3) * HW + p0;
                if (ctx->accumulate) {
                    for (int m = 0; m < mc; m++) {
                        y0[m] += o0[m]; y1[m] += o1[m];
                        y2[m] += o2[m]; y3[m] += o3[m];
                    }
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
                    float *yr = ctx->Y + (size_t)(oc + r) * HW + p0;
                    if (ctx->accumulate) {
                        for (int m = 0; m < mc; m++) yr[m] += outs[r][m];
                    } else {
                        float br = ctx->bias ? ctx->bias[oc + r] : 0.0f;
                        for (int m = 0; m < mc; m++) yr[m] = outs[r][m] + br;
                    }
                }
            }
        }
    }

    free(x_pairs_all);
    free(col_f32);
}
#else
#define WAN_CONV_M_TILE 64

static void wan_conv2d_task(int tid, int nt, void *arg) {
    const WanConv2dCtx *ctx = (const WanConv2dCtx *)arg;
    const WanConv2dSlice *sl = ctx->sl;
    const int H = ctx->H, W = ctx->W;
    const size_t HW = (size_t)H * (size_t)W;
    const size_t p_start = (HW * (size_t)tid) / (size_t)nt;
    const size_t p_end   = (HW * (size_t)(tid + 1)) / (size_t)nt;
    if (p_start >= p_end) return;

    const int K = sl->cin * sl->kh * sl->kw;
    const int Cout = sl->cout;

    float *col = wvae_alloc_f32((size_t)K * WAN_CONV_M_TILE);
    if (!col) return;

    for (size_t p0 = p_start; p0 < p_end; p0 += WAN_CONV_M_TILE) {
        int M = (int)((p_end - p0 < WAN_CONV_M_TILE) ? (p_end - p0) : WAN_CONV_M_TILE);
        int M_pad = (M + 3) & ~3;

        if (sl->kh == 1 && sl->kw == 1) {
            for (int ic = 0; ic < sl->cin; ic++) {
                const float *xrow = ctx->X + (size_t)ic * HW + p0;
                float *crow = col + (size_t)ic * (size_t)M_pad;
                memcpy(crow, xrow, (size_t)M * sizeof(float));
                for (int m = M; m < M_pad; m++) crow[m] = 0.0f;
            }
        } else {
            for (int ic = 0; ic < sl->cin; ic++) {
                const float *xplane = ctx->X + (size_t)ic * HW;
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
                                          ? xplane[(size_t)y * (size_t)W + (size_t)x]
                                          : 0.0f;
                        }
                        for (int m = M; m < M_pad; m++) crow[m] = 0.0f;
                    }
                }
            }
        }

        for (int oc = 0; oc < Cout; oc++) {
            const float *wrow = sl->w + (size_t)oc * (size_t)K;
            float *yrow = ctx->Y + (size_t)oc * HW + p0;
            float b0 = (!ctx->accumulate && ctx->bias) ? ctx->bias[oc] : 0.0f;
            for (int m = 0; m < M; m++) {
                float s = ctx->accumulate ? yrow[m] : b0;
                const float *cp = col + m;
                for (int k = 0; k < K; k++, cp += M_pad) s += wrow[k] * (*cp);
                yrow[m] = s;
            }
        }
    }
    free(col);
}
#endif

static void run_conv2d_slice(TriPiExecutor *exec,
                             float *Y,
                             const float *X,
                             const WanConv2dSlice *sl,
                             const float *bias,
                             int H, int W,
                             bool accumulate) {
    WanConv2dCtx ctx = { Y, X, sl, bias, H, W, accumulate };
    size_t HW = (size_t)H * (size_t)W;
    if (exec && HW >= 256u) {
        tripi_executor_dispatch(exec, wan_conv2d_task, &ctx);
    } else {
        wan_conv2d_task(0, 1, &ctx);
    }
}

/* ============================================================================
 * Causal 3D Feature Cache & WanCausalConv3d
 * ============================================================================ */

typedef enum {
    WAN_CACHE_EMPTY  = 0,
    WAN_CACHE_REP    = 1, /* First frame marker for WanResample upsample3d */
    WAN_CACHE_FRAMES = 2, /* Stores 1 or 2 cached [C, H, W] frames */
} WanCacheKind;

typedef struct {
    WanCacheKind kind;
    int          n_frames; /* 0, 1, or 2 */
    int          C;
    int          H;
    int          W;
    float       *data;     /* [n_frames, C, H, W] */
} WanFeatSlot;

typedef struct {
    WanFeatSlot *slots;
    int          n_slots;
    int          cursor;
} WanFeatCache;

static int feat_cache_init(WanFeatCache *fc, int n_slots) {
    memset(fc, 0, sizeof(*fc));
    if (n_slots <= 0) return 0;
    fc->slots = (WanFeatSlot *)calloc((size_t)n_slots, sizeof(WanFeatSlot));
    if (!fc->slots) return -1;
    fc->n_slots = n_slots;
    return 0;
}

static void feat_cache_free(WanFeatCache *fc) {
    if (!fc) return;
    if (fc->slots) {
        for (int i = 0; i < fc->n_slots; i++) free(fc->slots[i].data);
        free(fc->slots);
    }
    memset(fc, 0, sizeof(*fc));
}

/* Update causal conv cache slot with last <= 2 frames of input x[T, C, H, W]. */
static int feat_slot_update(WanFeatSlot *slot, const float *x, int T, int C, int H, int W) {
    if (!slot || T <= 0) return 0;
    size_t frame_elems = (size_t)C * (size_t)H * (size_t)W;
    int new_n = (T >= 2) ? 2 : ((slot->kind == WAN_CACHE_FRAMES && slot->n_frames >= 1) ? 2 : 1);
    float *new_buf = wvae_alloc_f32((size_t)new_n * frame_elems);
    if (!new_buf) return -1;

    if (T >= 2) {
        memcpy(new_buf, x + (size_t)(T - 2) * frame_elems, 2u * frame_elems * sizeof(float));
    } else if (new_n == 2) {
        /* Prepend previous last frame + current single frame */
        const float *prev_last = slot->data + (size_t)(slot->n_frames - 1) * frame_elems;
        memcpy(new_buf, prev_last, frame_elems * sizeof(float));
        memcpy(new_buf + frame_elems, x, frame_elems * sizeof(float));
    } else {
        memcpy(new_buf, x, frame_elems * sizeof(float));
    }

    free(slot->data);
    slot->data     = new_buf;
    slot->kind     = WAN_CACHE_FRAMES;
    slot->n_frames = new_n;
    slot->C        = C;
    slot->H        = H;
    slot->W        = W;
    return 0;
}

/* Execute WanCausalConv3d on x[T, Cin, H, W] -> out[T, Cout, H, W].
 * If fc != NULL and conv->kt == 3, consumes & updates fc->slots[fc->cursor++]. */
static int run_causal_conv3d(TriPiExecutor *exec,
                             float *out,
                             const float *x,
                             const WanConv3dW *conv,
                             int T, int H, int W,
                             WanFeatCache *fc) {
    const size_t HW = (size_t)H * (size_t)W;
    const size_t in_frame  = (size_t)conv->cin * HW;
    const size_t out_frame = (size_t)conv->cout * HW;

    if (conv->kt == 1) {
        for (int t = 0; t < T; t++) {
            run_conv2d_slice(exec,
                             out + (size_t)t * out_frame,
                             x   + (size_t)t * in_frame,
                             &conv->t_slice[0], conv->b, H, W, false);
        }
        return 0;
    }

    /* kt == 3 causal convolution: left temporal pad = 2, right = 0 */
    WanFeatSlot *slot = NULL;
    const float *cache_data = NULL;
    int cache_n = 0;
    if (fc) {
        if (fc->cursor >= fc->n_slots) return -1;
        slot = &fc->slots[fc->cursor++];
        if (slot->kind == WAN_CACHE_FRAMES && slot->n_frames > 0) {
            cache_data = slot->data;
            cache_n    = slot->n_frames; /* 1 or 2 */
        }
    }

    /* Virtual sequence: [zero_pad (2 - cache_n)] ++ [cache_0..cache_{n-1}] ++ [x_0..x_{T-1}] */
    for (int t = 0; t < T; t++) {
        float *yt = out + (size_t)t * out_frame;
        bool wrote = false;
        for (int dt = 0; dt < 3; dt++) {
            int rel = t + dt - 2; /* relative to x[0]: -2, -1, 0, ... */
            const float *src = NULL;
            if (rel >= 0) {
                src = x + (size_t)rel * in_frame;
            } else {
                int cidx = cache_n + rel; /* rel=-1 -> cache_n-1; rel=-2 -> cache_n-2 */
                if (cidx >= 0 && cache_data) {
                    src = cache_data + (size_t)cidx * in_frame;
                }
            }
            if (!src) continue;
            run_conv2d_slice(exec, yt, src, &conv->t_slice[dt],
                             wrote ? NULL : conv->b, H, W, wrote);
            wrote = true;
        }
        if (!wrote) {
            for (int oc = 0; oc < conv->cout; oc++) {
                float bv = conv->b[oc];
                float *yp = yt + (size_t)oc * HW;
                for (size_t p = 0u; p < HW; p++) yp[p] = bv;
            }
        }
    }

    if (slot) {
        if (feat_slot_update(slot, x, T, conv->cin, H, W) != 0) return -1;
    }
    return 0;
}

/* ============================================================================
 * Residual Block, Mid Attention, and 3D/2D Upsampler
 * ============================================================================ */

static float *run_resblock_3d(TriPiExecutor *exec,
                              float *x,
                              const WanResBlockW *r,
                              int T, int H, int W,
                              WanFeatCache *fc) {
    size_t HW = (size_t)H * (size_t)W;
    size_t in_elems  = (size_t)T * (size_t)r->in_ch * HW;
    size_t out_elems = (size_t)T * (size_t)r->out_ch * HW;

    float *h = NULL;
    if (r->has_shortcut) {
        h = wvae_alloc_f32(out_elems);
        if (!h) { free(x); return NULL; }
        if (run_causal_conv3d(exec, h, x, &r->shortcut, T, H, W, NULL) != 0) {
            free(h); free(x); return NULL;
        }
    } else {
        h = x;
    }

    float *tmp1 = wvae_alloc_f32(in_elems);
    float *tmp2 = wvae_alloc_f32(out_elems);
    if (!tmp1 || !tmp2) {
        free(tmp1); free(tmp2);
        if (r->has_shortcut) free(h);
        free(x);
        return NULL;
    }

    run_wan_rms_tchw(exec, tmp1, x, r->norm1_g, T, r->in_ch, H, W, true);
    if (r->has_shortcut) free(x);

    if (run_causal_conv3d(exec, tmp2, tmp1, &r->conv1, T, H, W, fc) != 0) {
        free(tmp1); free(tmp2); free(h);
        return NULL;
    }
    free(tmp1);

    float *tmp3 = wvae_alloc_f32(out_elems);
    if (!tmp3) { free(tmp2); free(h); return NULL; }

    run_wan_rms_tchw(exec, tmp3, tmp2, r->norm2_g, T, r->out_ch, H, W, true);
    if (run_causal_conv3d(exec, tmp2, tmp3, &r->conv2, T, H, W, fc) != 0) {
        free(tmp3); free(tmp2); free(h);
        return NULL;
    }
    free(tmp3);

    for (size_t i = 0u; i < out_elems; i++) tmp2[i] += h[i];
    free(h);
    return tmp2;
}

static float *run_mid_attn_3d(TriPiExecutor *exec,
                              float *x,
                              const WanAttnBlockW *a,
                              int T, int H, int W) {
    const int C = a->dim;
    const size_t N = (size_t)H * (size_t)W;
    const size_t frame_elems = (size_t)C * N;

    float *xn       = wvae_alloc_f32(frame_elems);
    float *qkv      = wvae_alloc_f32(3u * frame_elems);
    float *Q        = wvae_alloc_f32(N * (size_t)C);
    float *K        = wvae_alloc_f32(N * (size_t)C);
    float *V        = wvae_alloc_f32(N * (size_t)C);
    float *scores   = wvae_alloc_f32(N);
    float *acc_row  = wvae_alloc_f32((size_t)C);
    float *proj_out = wvae_alloc_f32(frame_elems);
    if (!xn || !qkv || !Q || !K || !V || !scores || !acc_row || !proj_out) {
        free(xn); free(qkv); free(Q); free(K); free(V);
        free(scores); free(acc_row); free(proj_out); free(x);
        return NULL;
    }

    const float scale = 1.0f / sqrtf((float)C);
    for (int t = 0; t < T; t++) {
        float *xt = x + (size_t)t * frame_elems;
        run_wan_rms_tchw(exec, xn, xt, a->norm_g, 1, C, H, W, false);
        run_conv2d_slice(exec, qkv, xn, &a->to_qkv.t_slice[0], a->to_qkv.b, H, W, false);

        for (int c = 0; c < C; c++) {
            const float *qc = qkv + (size_t)c * N;
            const float *kc = qkv + (size_t)(C + c) * N;
            const float *vc = qkv + (size_t)(2 * C + c) * N;
            for (size_t p = 0u; p < N; p++) {
                Q[p * (size_t)C + (size_t)c] = qc[p];
                K[p * (size_t)C + (size_t)c] = kc[p];
                V[p * (size_t)C + (size_t)c] = vc[p];
            }
        }

        for (size_t i = 0u; i < N; i++) {
            const float *qi = Q + i * (size_t)C;
            float max_s = -1e30f;
            for (size_t j = 0u; j < N; j++) {
                const float *kj = K + j * (size_t)C;
                float dot = 0.0f;
#if WAN_VAE_HAS_NEON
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
            for (size_t j = 0u; j < N; j++) {
                scores[j] = expf(scores[j] - max_s);
                sum_e += scores[j];
            }
            float inv_e = 1.0f / sum_e;
            memset(acc_row, 0, (size_t)C * sizeof(float));
            for (size_t j = 0u; j < N; j++) {
                float w = scores[j] * inv_e;
                const float *vj = V + j * (size_t)C;
#if WAN_VAE_HAS_NEON
                float32x4_t wv = vdupq_n_f32(w);
                int d = 0;
                for (; d + 4 <= C; d += 4) {
                    vst1q_f32(acc_row + d, vfmaq_f32(vld1q_f32(acc_row + d), wv, vld1q_f32(vj + d)));
                }
                for (; d < C; d++) acc_row[d] += w * vj[d];
#else
                for (int d = 0; d < C; d++) acc_row[d] += w * vj[d];
#endif
            }
            for (int c = 0; c < C; c++) xn[(size_t)c * N + i] = acc_row[c];
        }

        run_conv2d_slice(exec, proj_out, xn, &a->proj.t_slice[0], a->proj.b, H, W, false);
        for (size_t i = 0u; i < frame_elems; i++) xt[i] += proj_out[i];
    }

    free(xn); free(qkv); free(Q); free(K); free(V);
    free(scores); free(acc_row); free(proj_out);
    return x;
}

static void upsample_nearest_2x_frame(float *dst, const float *src, int C, int H, int W) {
    int H2 = H * 2, W2 = W * 2;
    for (int c = 0; c < C; c++) {
        const float *sp = src + (size_t)c * (size_t)H * (size_t)W;
        float       *dp = dst + (size_t)c * (size_t)H2 * (size_t)W2;
        for (int y = 0; y < H; y++) {
            const float *srow = sp + (size_t)y * (size_t)W;
            float *drow0 = dp + (size_t)(2 * y) * (size_t)W2;
            float *drow1 = dp + (size_t)(2 * y + 1) * (size_t)W2;
            for (int x = 0; x < W; x++) {
                float v = srow[x];
                drow0[2 * x]     = v;
                drow0[2 * x + 1] = v;
                drow1[2 * x]     = v;
                drow1[2 * x + 1] = v;
            }
        }
    }
}

/* WanResample upsample3d / upsample2d. Consumes x and returns newly allocated [T_out, out_c, 2H, 2W]. */
static float *run_upsampler_3d(TriPiExecutor *exec,
                               float *x,
                               const WanUpBlockW *ub,
                               int *io_T,
                               int *io_H,
                               int *io_W,
                               WanFeatCache *fc) {
    int T = *io_T;
    int H = *io_H;
    int W = *io_W;
    const int in_c  = ub->upsample_conv.cin;
    const int out_c = ub->upsample_conv.cout;
    const size_t HW = (size_t)H * (size_t)W;
    const size_t frame_in = (size_t)in_c * HW;

    /* Step 1: Temporal 2x upsample via causal time_conv when ub->has_time_conv */
    if (ub->has_time_conv) {
        if (fc) {
            if (fc->cursor >= fc->n_slots) { free(x); return NULL; }
            WanFeatSlot *slot = &fc->slots[fc->cursor];
            if (slot->kind == WAN_CACHE_EMPTY) {
                /* First chunk (frame 0): bypass time_conv and mark REP */
                slot->kind = WAN_CACHE_REP;
                fc->cursor++;
            } else {
                /* Subsequent chunk: apply causal time_conv using slot (REP => 2 left zeros) */
                float *tc_out = wvae_alloc_f32((size_t)T * (size_t)(2 * in_c) * HW);
                if (!tc_out) { free(x); return NULL; }
                if (run_causal_conv3d(exec, tc_out, x, &ub->time_conv, T, H, W, fc) != 0) {
                    free(tc_out); free(x); return NULL;
                }
                free(x);
                /* Reshape [T, 2*in_c, H, W] -> [2*T, in_c, H, W] (half 0 -> 2*t, half 1 -> 2*t+1) */
                float *x_up_t = wvae_alloc_f32((size_t)(2 * T) * frame_in);
                if (!x_up_t) { free(tc_out); return NULL; }
                for (int t = 0; t < T; t++) {
                    const float *src = tc_out + (size_t)t * (2u * frame_in);
                    memcpy(x_up_t + (size_t)(2 * t)     * frame_in, src,            frame_in * sizeof(float));
                    memcpy(x_up_t + (size_t)(2 * t + 1) * frame_in, src + frame_in, frame_in * sizeof(float));
                }
                free(tc_out);
                x = x_up_t;
                T = 2 * T;
            }
        } else if (T > 1) {
            /* Full non-cached temporal upsample: frame 0 stays, frames 1..T-1 -> 2*(T-1) */
            int T_rest = T - 1;
            int T_new  = 1 + 2 * T_rest;
            float *tc_out = wvae_alloc_f32((size_t)T_rest * (size_t)(2 * in_c) * HW);
            float *x_up_t = wvae_alloc_f32((size_t)T_new * frame_in);
            if (!tc_out || !x_up_t) { free(tc_out); free(x_up_t); free(x); return NULL; }

            /* Frame 0 unchanged */
            memcpy(x_up_t, x, frame_in * sizeof(float));
            /* Causal time_conv on x[1..T-1] with 2 left zeros (matches chunked REP!) */
            if (run_causal_conv3d(exec, tc_out, x + frame_in, &ub->time_conv,
                                  T_rest, H, W, NULL) != 0) {
                free(tc_out); free(x_up_t); free(x); return NULL;
            }
            for (int t = 0; t < T_rest; t++) {
                const float *src = tc_out + (size_t)t * (2u * frame_in);
                memcpy(x_up_t + (size_t)(1 + 2 * t)     * frame_in, src,            frame_in * sizeof(float));
                memcpy(x_up_t + (size_t)(1 + 2 * t + 1) * frame_in, src + frame_in, frame_in * sizeof(float));
            }
            free(tc_out);
            free(x);
            x = x_up_t;
            T = T_new;
        }
    }

    /* Step 2: Per-frame spatial 2x nearest-exact upsample + Conv2d(3x3) */
    int H2 = H * 2;
    int W2 = W * 2;
    size_t HW2 = (size_t)H2 * (size_t)W2;
    float *up_frame = wvae_alloc_f32((size_t)in_c * HW2);
    float *out      = wvae_alloc_f32((size_t)T * (size_t)out_c * HW2);
    if (!up_frame || !out) { free(up_frame); free(out); free(x); return NULL; }

    for (int t = 0; t < T; t++) {
        upsample_nearest_2x_frame(up_frame, x + (size_t)t * frame_in, in_c, H, W);
        run_conv2d_slice(exec,
                         out + (size_t)t * (size_t)out_c * HW2,
                         up_frame,
                         &ub->upsample_conv.t_slice[0], ub->upsample_conv.b,
                         H2, W2, false);
    }

    free(up_frame);
    free(x);
    *io_T = T;
    *io_H = H2;
    *io_W = W2;
    return out;
}

/* Decode one latent chunk x_pq[T_in, z_dim, lat_h, lat_w] (already past post_quant_conv)
 * into [T_out, 3, 8*lat_h, 8*lat_w]. Updates *out_T. */
static float *decode_decoder_pass(const TriPiWan21Vae *vae,
                                  const float *x_pq,
                                  int T_in,
                                  int lat_h,
                                  int lat_w,
                                  WanFeatCache *fc,
                                  int *out_T) {
    if (fc) fc->cursor = 0;
    int T = T_in;
    int H = lat_h;
    int W = lat_w;
    const int top_ch = vae->cfg.base_dim * vae->cfg.dim_mult[3];

    float *x = wvae_alloc_f32((size_t)T * (size_t)top_ch * (size_t)H * (size_t)W);
    if (!x) return NULL;
    if (run_causal_conv3d(vae->exec, x, x_pq, &vae->conv_in, T, H, W, fc) != 0) {
        free(x);
        return NULL;
    }

    x = run_resblock_3d(vae->exec, x, &vae->mid_res0, T, H, W, fc);
    if (!x) return NULL;
    x = run_mid_attn_3d(vae->exec, x, &vae->mid_attn, T, H, W);
    if (!x) return NULL;
    x = run_resblock_3d(vae->exec, x, &vae->mid_res1, T, H, W, fc);
    if (!x) return NULL;

    for (int u = 0; u < 4; u++) {
        const WanUpBlockW *ub = &vae->up[u];
        for (int r = 0; r < ub->n_resnets; r++) {
            x = run_resblock_3d(vae->exec, x, &ub->resnets[r], T, H, W, fc);
            if (!x) return NULL;
        }
        if (ub->has_upsampler) {
            x = run_upsampler_3d(vae->exec, x, ub, &T, &H, &W, fc);
            if (!x) return NULL;
        }
    }

    int final_ch = vae->cfg.base_dim * vae->cfg.dim_mult[0];
    size_t out_hw = (size_t)H * (size_t)W;
    float *xn  = wvae_alloc_f32((size_t)T * (size_t)final_ch * out_hw);
    float *rgb = wvae_alloc_f32((size_t)T * 3u * out_hw);
    if (!xn || !rgb) { free(xn); free(rgb); free(x); return NULL; }

    run_wan_rms_tchw(vae->exec, xn, x, vae->norm_out_g, T, final_ch, H, W, true);
    free(x);

    if (run_causal_conv3d(vae->exec, rgb, xn, &vae->conv_out, T, H, W, fc) != 0) {
        free(xn); free(rgb);
        return NULL;
    }
    free(xn);
    *out_T = T;
    return rgb;
}

/* Core decode of a single spatial tile [lat_t, z_dim, lat_h, lat_w] -> [out_t, 3, 8*lat_h, 8*lat_w]. */
static TriPiVideoError decode_spatial_block(const TriPiWan21Vae *vae,
                                            const float *z_tchw,
                                            int lat_t,
                                            int lat_h,
                                            int lat_w,
                                            bool use_feat_cache,
                                            int temporal_chunk_lat,
                                            const TriPiVideoCancelToken *cancel,
                                            float **out_rgb_tchw,
                                            int *out_t,
                                            char *err,
                                            size_t err_cap) {
    *out_rgb_tchw = NULL;
    const int z_dim = vae->cfg.z_dim;
    const size_t lhw = (size_t)lat_h * (size_t)lat_w;
    const size_t z_frame = (size_t)z_dim * lhw;

    if (tripi_video_cancel_is_set(cancel)) {
        wvae_set_err(err, err_cap, "Wan21 VAE decode cancelled");
        return TRIPI_VIDEO_ERR_CANCELLED;
    }

    /* post_quant_conv is 1x1x1 (frame-independent) */
    float *x_pq = wvae_alloc_f32((size_t)lat_t * z_frame);
    if (!x_pq) {
        wvae_set_err(err, err_cap, "OOM allocating post_quant_conv buffer");
        return TRIPI_VIDEO_ERR_OOM;
    }
    if (run_causal_conv3d(vae->exec, x_pq, z_tchw, &vae->post_quant_conv,
                          lat_t, lat_h, lat_w, NULL) != 0) {
        free(x_pq);
        wvae_set_err(err, err_cap, "post_quant_conv failed");
        return TRIPI_VIDEO_ERR_BACKEND_FAILED;
    }

    int expect_t = tripi_wan21_vae_output_frames(vae, lat_t);
    int out_h = lat_h * vae->cfg.scale_factor_spatial;
    int out_w = lat_w * vae->cfg.scale_factor_spatial;
    size_t out_frame = 3u * (size_t)out_h * (size_t)out_w;

    if (!use_feat_cache) {
        int got_t = 0;
        float *rgb = decode_decoder_pass(vae, x_pq, lat_t, lat_h, lat_w, NULL, &got_t);
        free(x_pq);
        if (!rgb || got_t != expect_t) {
            free(rgb);
            wvae_set_err(err, err_cap, "full 3D VAE decode failed (got_t=%d expected=%d)", got_t, expect_t);
            return TRIPI_VIDEO_ERR_BACKEND_FAILED;
        }
        *out_rgb_tchw = rgb;
        *out_t        = got_t;
        return TRIPI_VIDEO_OK;
    }

    /* Streaming feat_cache temporal decode:
     *   Chunk 0: latent frame [0] (1 frame -> 1 pixel frame)
     *   Chunk k >= 1: latent frames [pos .. pos + chunk_lat) -> 4*chunk_lat pixel frames */
    if (temporal_chunk_lat <= 0) temporal_chunk_lat = 1;
    float *full_rgb = wvae_alloc_f32((size_t)expect_t * out_frame);
    if (!full_rgb) {
        free(x_pq);
        wvae_set_err(err, err_cap, "OOM allocating output RGB video buffer");
        return TRIPI_VIDEO_ERR_OOM;
    }

    WanFeatCache fc;
    if (feat_cache_init(&fc, vae->n_cache_slots) != 0) {
        free(full_rgb);
        free(x_pq);
        wvae_set_err(err, err_cap, "OOM allocating VAE feat_cache");
        return TRIPI_VIDEO_ERR_OOM;
    }

    int write_t = 0;
    int pos = 0;
    while (pos < lat_t) {
        if (tripi_video_cancel_is_set(cancel)) {
            feat_cache_free(&fc);
            free(full_rgb);
            free(x_pq);
            wvae_set_err(err, err_cap, "Wan21 VAE decode cancelled at latent frame %d/%d", pos, lat_t);
            return TRIPI_VIDEO_ERR_CANCELLED;
        }
        int step_t = (pos == 0) ? 1 : temporal_chunk_lat;
        if (pos + step_t > lat_t) step_t = lat_t - pos;

        int got_t = 0;
        float *chunk_rgb = decode_decoder_pass(vae,
                                               x_pq + (size_t)pos * z_frame,
                                               step_t, lat_h, lat_w,
                                               &fc, &got_t);
        if (!chunk_rgb || write_t + got_t > expect_t) {
            free(chunk_rgb);
            feat_cache_free(&fc);
            free(full_rgb);
            free(x_pq);
            wvae_set_err(err, err_cap, "feat_cache chunk decode failed at latent %d", pos);
            return TRIPI_VIDEO_ERR_BACKEND_FAILED;
        }
        memcpy(full_rgb + (size_t)write_t * out_frame,
               chunk_rgb,
               (size_t)got_t * out_frame * sizeof(float));
        free(chunk_rgb);
        write_t += got_t;
        pos += step_t;
    }

    feat_cache_free(&fc);
    free(x_pq);
    *out_rgb_tchw = full_rgb;
    *out_t        = write_t;
    return TRIPI_VIDEO_OK;
}

/* Smooth 1D ramp weight for spatial tile feathering inside [0, len) */
static float tile_1d_weight(int pos, int len, int ov_lo, int ov_hi) {
    float w = 1.0f;
    if (ov_lo > 0 && pos < ov_lo) {
        float a = (float)(pos + 1) / (float)(ov_lo + 1);
        if (a < w) w = a;
    }
    if (ov_hi > 0 && pos >= len - ov_hi) {
        float a = (float)(len - pos) / (float)(ov_hi + 1);
        if (a < w) w = a;
    }
    return w;
}

TriPiVideoError tripi_wan21_vae_decode(const TriPiWan21Vae *vae,
                                       const float *latents_cthw,
                                       int lat_t,
                                       int lat_h,
                                       int lat_w,
                                       const TriPiWan21VaeDecodeOpts *opts_in,
                                       float *out_rgb_f32_thwc,
                                       uint8_t *out_rgb_u8_thwc,
                                       char *err,
                                       size_t err_cap) {
    if (!vae || !latents_cthw || lat_t <= 0 || lat_h <= 0 || lat_w <= 0) {
        wvae_set_err(err, err_cap, "invalid arguments to tripi_wan21_vae_decode");
        return TRIPI_VIDEO_ERR_INVALID_ARG;
    }

    TriPiWan21VaeDecodeOpts opts;
    if (opts_in) opts = *opts_in;
    else tripi_wan21_vae_decode_opts_default(&opts);

    if (tripi_video_cancel_is_set(opts.cancel)) {
        wvae_set_err(err, err_cap, "Wan21 VAE decode cancelled before start");
        return TRIPI_VIDEO_ERR_CANCELLED;
    }

    const int z_dim = vae->cfg.z_dim;
    const size_t lhw = (size_t)lat_h * (size_t)lat_w;
    const size_t cthw_t_stride = lhw;
    const size_t cthw_c_stride = (size_t)lat_t * lhw;

    /* Transpose input [C, T, H, W] -> internal [T, C, H, W] with optional denormalization */
    float *z_tchw = wvae_alloc_f32((size_t)lat_t * (size_t)z_dim * lhw);
    if (!z_tchw) {
        wvae_set_err(err, err_cap, "OOM allocating internal latent buffer");
        return TRIPI_VIDEO_ERR_OOM;
    }
    for (int c = 0; c < z_dim; c++) {
        float mean = opts.unscale_latents ? vae->cfg.latents_mean[c] : 0.0f;
        float std  = opts.unscale_latents ? vae->cfg.latents_std[c]  : 1.0f;
        for (int t = 0; t < lat_t; t++) {
            const float *src = latents_cthw + (size_t)c * cthw_c_stride + (size_t)t * cthw_t_stride;
            float       *dst = z_tchw + ((size_t)t * (size_t)z_dim + (size_t)c) * lhw;
            if (opts.unscale_latents) {
                for (size_t p = 0u; p < lhw; p++) dst[p] = src[p] * std + mean;
            } else {
                memcpy(dst, src, lhw * sizeof(float));
            }
        }
    }

    const int sf_sp = vae->cfg.scale_factor_spatial;
    const int out_h = lat_h * sf_sp;
    const int out_w = lat_w * sf_sp;
    const int expect_t = tripi_wan21_vae_output_frames(vae, lat_t);
    const size_t out_hw = (size_t)out_h * (size_t)out_w;

    uint32_t tw = opts.spatial_tile_lat_w ? opts.spatial_tile_lat_w : 32u;
    uint32_t th = opts.spatial_tile_lat_h ? opts.spatial_tile_lat_h : 32u;
    uint32_t ov = opts.spatial_tile_lat_overlap ? opts.spatial_tile_lat_overlap : 8u;
    bool do_tiling = opts.use_spatial_tiling && ((uint32_t)lat_w > tw || (uint32_t)lat_h > th);

    float *rgb_tchw = NULL;
    int got_t = 0;

    if (!do_tiling) {
        TriPiVideoError rc = decode_spatial_block(vae, z_tchw, lat_t, lat_h, lat_w,
                                                  opts.use_feat_cache, opts.temporal_chunk_lat,
                                                  opts.cancel, &rgb_tchw, &got_t, err, err_cap);
        free(z_tchw);
        if (rc != TRIPI_VIDEO_OK) return rc;
    } else {
        /* Spatial tiling driven by tripi_video_plan_spatial_tiles() */
        if (ov > tw / 2u) ov = tw / 2u;
        if (ov > th / 2u) ov = th / 2u;
        TriPiVideoSpatialTile tiles[TRIPI_VIDEO_MAX_SPATIAL_TILES];
        size_t n_tiles = 0u;
        TriPiVideoError prc = tripi_video_plan_spatial_tiles(
            (uint32_t)lat_w, (uint32_t)lat_h, tw, th, ov, ov,
            tiles, TRIPI_VIDEO_MAX_SPATIAL_TILES, &n_tiles, err, err_cap);
        if (prc != TRIPI_VIDEO_OK) {
            free(z_tchw);
            return prc;
        }

        rgb_tchw = (float *)calloc((size_t)expect_t * 3u * out_hw, sizeof(float));
        float *wsum = (float *)calloc(out_hw, sizeof(float));
        if (!rgb_tchw || !wsum) {
            free(rgb_tchw);
            free(wsum);
            free(z_tchw);
            wvae_set_err(err, err_cap, "OOM allocating tiled VAE accumulator");
            return TRIPI_VIDEO_ERR_OOM;
        }

        for (size_t ti = 0u; ti < n_tiles; ti++) {
            if (tripi_video_cancel_is_set(opts.cancel)) {
                free(rgb_tchw);
                free(wsum);
                free(z_tchw);
                wvae_set_err(err, err_cap, "Wan21 tiled VAE decode cancelled at tile %zu/%zu", ti, n_tiles);
                return TRIPI_VIDEO_ERR_CANCELLED;
            }
            const TriPiVideoSpatialTile *tl = &tiles[ti];
            int tlw = (int)(tl->x1 - tl->x0);
            int tlh = (int)(tl->y1 - tl->y0);
            size_t tlhw = (size_t)tlh * (size_t)tlw;

            float *zt = wvae_alloc_f32((size_t)lat_t * (size_t)z_dim * tlhw);
            if (!zt) {
                free(rgb_tchw); free(wsum); free(z_tchw);
                wvae_set_err(err, err_cap, "OOM allocating latent spatial tile");
                return TRIPI_VIDEO_ERR_OOM;
            }
            for (int t = 0; t < lat_t; t++) {
                for (int c = 0; c < z_dim; c++) {
                    const float *sp = z_tchw + ((size_t)t * (size_t)z_dim + (size_t)c) * lhw;
                    float       *dp = zt     + ((size_t)t * (size_t)z_dim + (size_t)c) * tlhw;
                    for (int y = 0; y < tlh; y++) {
                        memcpy(dp + (size_t)y * (size_t)tlw,
                               sp + (size_t)(tl->y0 + (uint32_t)y) * (size_t)lat_w + (size_t)tl->x0,
                               (size_t)tlw * sizeof(float));
                    }
                }
            }

            float *dec = NULL;
            int dec_t = 0;
            TriPiVideoError drc = decode_spatial_block(vae, zt, lat_t, tlh, tlw,
                                                       opts.use_feat_cache, opts.temporal_chunk_lat,
                                                       opts.cancel, &dec, &dec_t, err, err_cap);
            free(zt);
            if (drc != TRIPI_VIDEO_OK || dec_t != expect_t) {
                free(dec);
                free(rgb_tchw); free(wsum); free(z_tchw);
                return (drc != TRIPI_VIDEO_OK) ? drc : TRIPI_VIDEO_ERR_BACKEND_FAILED;
            }

            int px0  = (int)tl->x0 * sf_sp;
            int py0  = (int)tl->y0 * sf_sp;
            int tpw  = tlw * sf_sp;
            int tph  = tlh * sf_sp;
            int ov_l = (int)tl->overlap_left   * sf_sp;
            int ov_r = (int)tl->overlap_right  * sf_sp;
            int ov_t = (int)tl->overlap_top    * sf_sp;
            int ov_b = (int)tl->overlap_bottom * sf_sp;
            size_t tphw = (size_t)tph * (size_t)tpw;

            for (int y = 0; y < tph; y++) {
                float wy = tile_1d_weight(y, tph, ov_t, ov_b);
                for (int x = 0; x < tpw; x++) {
                    float wx = tile_1d_weight(x, tpw, ov_l, ov_r);
                    float w2 = wx * wy;
                    size_t dst_p = (size_t)(py0 + y) * (size_t)out_w + (size_t)(px0 + x);
                    size_t src_p = (size_t)y * (size_t)tpw + (size_t)x;
                    wsum[dst_p] += w2;
                    for (int t = 0; t < expect_t; t++) {
                        float       *df = rgb_tchw + (size_t)t * 3u * out_hw;
                        const float *sf = dec      + (size_t)t * 3u * tphw;
                        df[0u * out_hw + dst_p] += sf[0u * tphw + src_p] * w2;
                        df[1u * out_hw + dst_p] += sf[1u * tphw + src_p] * w2;
                        df[2u * out_hw + dst_p] += sf[2u * tphw + src_p] * w2;
                    }
                }
            }
            free(dec);
        }

        for (int t = 0; t < expect_t; t++) {
            float *df = rgb_tchw + (size_t)t * 3u * out_hw;
            for (size_t p = 0u; p < out_hw; p++) {
                float inv = (wsum[p] > 1e-12f) ? (1.0f / wsum[p]) : 1.0f;
                df[0u * out_hw + p] *= inv;
                df[1u * out_hw + p] *= inv;
                df[2u * out_hw + p] *= inv;
            }
        }
        free(wsum);
        free(z_tchw);
        got_t = expect_t;
    }

    /* Convert [T, 3, H, W] -> clamped [-1, 1] THWC f32 and/or RGB24 u8 */
    for (int t = 0; t < got_t; t++) {
        const float *r_ch = rgb_tchw + ((size_t)t * 3u + 0u) * out_hw;
        const float *g_ch = rgb_tchw + ((size_t)t * 3u + 1u) * out_hw;
        const float *b_ch = rgb_tchw + ((size_t)t * 3u + 2u) * out_hw;
        float   *dst_f = out_rgb_f32_thwc ? (out_rgb_f32_thwc + (size_t)t * out_hw * 3u) : NULL;
        uint8_t *dst_u = out_rgb_u8_thwc  ? (out_rgb_u8_thwc  + (size_t)t * out_hw * 3u) : NULL;
        for (size_t p = 0u; p < out_hw; p++) {
            float r = r_ch[p]; if (r < -1.0f) r = -1.0f; else if (r > 1.0f) r = 1.0f;
            float g = g_ch[p]; if (g < -1.0f) g = -1.0f; else if (g > 1.0f) g = 1.0f;
            float b = b_ch[p]; if (b < -1.0f) b = -1.0f; else if (b > 1.0f) b = 1.0f;
            if (dst_f) {
                dst_f[p * 3u + 0u] = r;
                dst_f[p * 3u + 1u] = g;
                dst_f[p * 3u + 2u] = b;
            }
            if (dst_u) {
                int ri = (int)((r * 0.5f + 0.5f) * 255.0f + 0.5f);
                int gi = (int)((g * 0.5f + 0.5f) * 255.0f + 0.5f);
                int bi = (int)((b * 0.5f + 0.5f) * 255.0f + 0.5f);
                if (ri < 0) ri = 0; else if (ri > 255) ri = 255;
                if (gi < 0) gi = 0; else if (gi > 255) gi = 255;
                if (bi < 0) bi = 0; else if (bi > 255) bi = 255;
                dst_u[p * 3u + 0u] = (uint8_t)ri;
                dst_u[p * 3u + 1u] = (uint8_t)gi;
                dst_u[p * 3u + 2u] = (uint8_t)bi;
            }
        }
    }

    free(rgb_tchw);
    return TRIPI_VIDEO_OK;
}
