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
#include <stdatomic.h>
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
    int                 caller_cpu;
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

    const TriPiCpuTopo *topo = tripi_cpu_topo();
    vae->caller_cpu = (topo && topo->valid) ? topo->big[0] : -1;
    if (vae->n_threads > 1) {
        TriPiExecutorConfig ecfg;
        tripi_executor_config_default(&ecfg);
        ecfg.n_threads  = vae->n_threads;
        ecfg.pin_caller = false;
        int big_cpus[8];
        if (topo && topo->valid && vae->n_threads <= 8) {
            for (int i = 0; i < vae->n_threads; i++) big_cpus[i] = topo->big[i];
            ecfg.cpu_ids = big_cpus;
        }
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
    const float          *X[3];       /* Active temporal slice inputs [Cin, HW] */
    const WanConv2dSlice *sl[3];      /* Active temporal slice weights */
    int                   n_slices;   /* 1, 2, or 3 */
    const float          *bias;       /* [Cout] */
    int                   H;
    int                   W;
    _Atomic int          *oom;
    const TriPiExecutor  *exec;
} WanConv3dFusedCtx;

#if WAN_VAE_HAS_BFMMLA
/* Register-clean 8x8 BFMMLA microkernel (0 Q-register spills on GCC 16, 2x fewer X loads) */
static __attribute__((noinline)) void wvae_bfmmla_8rows_m8(
    const bfloat16_t * restrict wb, int k_pad,
    const bfloat16_t * restrict x_pairs, int nk4, int mpairs,
    float out[8][8]
) {
    const bfloat16_t *w0 = wb + (size_t)0 * (size_t)k_pad;
    const bfloat16_t *w1 = wb + (size_t)1 * (size_t)k_pad;
    const bfloat16_t *w2 = wb + (size_t)2 * (size_t)k_pad;
    const bfloat16_t *w3 = wb + (size_t)3 * (size_t)k_pad;
    const bfloat16_t *w4 = wb + (size_t)4 * (size_t)k_pad;
    const bfloat16_t *w5 = wb + (size_t)5 * (size_t)k_pad;
    const bfloat16_t *w6 = wb + (size_t)6 * (size_t)k_pad;
    const bfloat16_t *w7 = wb + (size_t)7 * (size_t)k_pad;

    float32x4_t c00 = vdupq_n_f32(0.0f), c01 = vdupq_n_f32(0.0f), c02 = vdupq_n_f32(0.0f), c03 = vdupq_n_f32(0.0f);
    float32x4_t c10 = vdupq_n_f32(0.0f), c11 = vdupq_n_f32(0.0f), c12 = vdupq_n_f32(0.0f), c13 = vdupq_n_f32(0.0f);
    float32x4_t c20 = vdupq_n_f32(0.0f), c21 = vdupq_n_f32(0.0f), c22 = vdupq_n_f32(0.0f), c23 = vdupq_n_f32(0.0f);
    float32x4_t c30 = vdupq_n_f32(0.0f), c31 = vdupq_n_f32(0.0f), c32 = vdupq_n_f32(0.0f), c33 = vdupq_n_f32(0.0f);

    const bfloat16_t *xp0 = x_pairs;
    const bfloat16_t *xp1 = (mpairs >= 2) ? (x_pairs + (size_t)1 * (size_t)nk4 * 8u) : xp0;
    const bfloat16_t *xp2 = (mpairs >= 3) ? (x_pairs + (size_t)2 * (size_t)nk4 * 8u) : xp0;
    const bfloat16_t *xp3 = (mpairs >= 4) ? (x_pairs + (size_t)3 * (size_t)nk4 * 8u) : xp0;

    int g = 0;
    if (mpairs == 4) {
        for (; g + 2 <= nk4; g += 2) {
            size_t xo = (size_t)g * 8u, wo = (size_t)g * 4u;
            bfloat16x8_t x0l = vld1q_bf16(xp0 + xo), x0h = vld1q_bf16(xp0 + xo + 8u);
            bfloat16x8_t x1l = vld1q_bf16(xp1 + xo), x1h = vld1q_bf16(xp1 + xo + 8u);
            bfloat16x8_t x2l = vld1q_bf16(xp2 + xo), x2h = vld1q_bf16(xp2 + xo + 8u);
            bfloat16x8_t x3l = vld1q_bf16(xp3 + xo), x3h = vld1q_bf16(xp3 + xo + 8u);

            bfloat16x8_t ra = vld1q_bf16(w0 + wo), rb = vld1q_bf16(w1 + wo);
            bfloat16x8_t wl = vcombine_bf16(vget_low_bf16(ra), vget_low_bf16(rb));
            bfloat16x8_t wh = vcombine_bf16(vget_high_bf16(ra), vget_high_bf16(rb));
            c00 = vbfmmlaq_f32(c00, wl, x0l); c00 = vbfmmlaq_f32(c00, wh, x0h);
            c01 = vbfmmlaq_f32(c01, wl, x1l); c01 = vbfmmlaq_f32(c01, wh, x1h);
            c02 = vbfmmlaq_f32(c02, wl, x2l); c02 = vbfmmlaq_f32(c02, wh, x2h);
            c03 = vbfmmlaq_f32(c03, wl, x3l); c03 = vbfmmlaq_f32(c03, wh, x3h);

            ra = vld1q_bf16(w2 + wo); rb = vld1q_bf16(w3 + wo);
            wl = vcombine_bf16(vget_low_bf16(ra), vget_low_bf16(rb));
            wh = vcombine_bf16(vget_high_bf16(ra), vget_high_bf16(rb));
            c10 = vbfmmlaq_f32(c10, wl, x0l); c10 = vbfmmlaq_f32(c10, wh, x0h);
            c11 = vbfmmlaq_f32(c11, wl, x1l); c11 = vbfmmlaq_f32(c11, wh, x1h);
            c12 = vbfmmlaq_f32(c12, wl, x2l); c12 = vbfmmlaq_f32(c12, wh, x2h);
            c13 = vbfmmlaq_f32(c13, wl, x3l); c13 = vbfmmlaq_f32(c13, wh, x3h);

            ra = vld1q_bf16(w4 + wo); rb = vld1q_bf16(w5 + wo);
            wl = vcombine_bf16(vget_low_bf16(ra), vget_low_bf16(rb));
            wh = vcombine_bf16(vget_high_bf16(ra), vget_high_bf16(rb));
            c20 = vbfmmlaq_f32(c20, wl, x0l); c20 = vbfmmlaq_f32(c20, wh, x0h);
            c21 = vbfmmlaq_f32(c21, wl, x1l); c21 = vbfmmlaq_f32(c21, wh, x1h);
            c22 = vbfmmlaq_f32(c22, wl, x2l); c22 = vbfmmlaq_f32(c22, wh, x2h);
            c23 = vbfmmlaq_f32(c23, wl, x3l); c23 = vbfmmlaq_f32(c23, wh, x3h);

            ra = vld1q_bf16(w6 + wo); rb = vld1q_bf16(w7 + wo);
            wl = vcombine_bf16(vget_low_bf16(ra), vget_low_bf16(rb));
            wh = vcombine_bf16(vget_high_bf16(ra), vget_high_bf16(rb));
            c30 = vbfmmlaq_f32(c30, wl, x0l); c30 = vbfmmlaq_f32(c30, wh, x0h);
            c31 = vbfmmlaq_f32(c31, wl, x1l); c31 = vbfmmlaq_f32(c31, wh, x1h);
            c32 = vbfmmlaq_f32(c32, wl, x2l); c32 = vbfmmlaq_f32(c32, wh, x2h);
            c33 = vbfmmlaq_f32(c33, wl, x3l); c33 = vbfmmlaq_f32(c33, wh, x3h);
            __asm__ volatile("" : "+r"(g));
        }
        for (; g < nk4; g++) {
            size_t xo = (size_t)g * 8u, wo = (size_t)g * 4u;
            bfloat16x8_t x0 = vld1q_bf16(xp0 + xo), x1 = vld1q_bf16(xp1 + xo);
            bfloat16x8_t x2 = vld1q_bf16(xp2 + xo), x3 = vld1q_bf16(xp3 + xo);
            bfloat16x8_t wp = vcombine_bf16(vld1_bf16(w0 + wo), vld1_bf16(w1 + wo));
            c00 = vbfmmlaq_f32(c00, wp, x0); c01 = vbfmmlaq_f32(c01, wp, x1);
            c02 = vbfmmlaq_f32(c02, wp, x2); c03 = vbfmmlaq_f32(c03, wp, x3);
            wp = vcombine_bf16(vld1_bf16(w2 + wo), vld1_bf16(w3 + wo));
            c10 = vbfmmlaq_f32(c10, wp, x0); c11 = vbfmmlaq_f32(c11, wp, x1);
            c12 = vbfmmlaq_f32(c12, wp, x2); c13 = vbfmmlaq_f32(c13, wp, x3);
            wp = vcombine_bf16(vld1_bf16(w4 + wo), vld1_bf16(w5 + wo));
            c20 = vbfmmlaq_f32(c20, wp, x0); c21 = vbfmmlaq_f32(c21, wp, x1);
            c22 = vbfmmlaq_f32(c22, wp, x2); c23 = vbfmmlaq_f32(c23, wp, x3);
            wp = vcombine_bf16(vld1_bf16(w6 + wo), vld1_bf16(w7 + wo));
            c30 = vbfmmlaq_f32(c30, wp, x0); c31 = vbfmmlaq_f32(c31, wp, x1);
            c32 = vbfmmlaq_f32(c32, wp, x2); c33 = vbfmmlaq_f32(c33, wp, x3);
        }
    } else {
        for (; g < nk4; g++) {
            size_t xo = (size_t)g * 8u, wo = (size_t)g * 4u;
            bfloat16x8_t x0 = vld1q_bf16(xp0 + xo);
            bfloat16x8_t x1 = (mpairs >= 2) ? vld1q_bf16(xp1 + xo) : x0;
            bfloat16x8_t x2 = (mpairs >= 3) ? vld1q_bf16(xp2 + xo) : x0;
            bfloat16x8_t wp = vcombine_bf16(vld1_bf16(w0 + wo), vld1_bf16(w1 + wo));
            c00 = vbfmmlaq_f32(c00, wp, x0);
            if (mpairs >= 2) c01 = vbfmmlaq_f32(c01, wp, x1);
            if (mpairs >= 3) c02 = vbfmmlaq_f32(c02, wp, x2);
            wp = vcombine_bf16(vld1_bf16(w2 + wo), vld1_bf16(w3 + wo));
            c10 = vbfmmlaq_f32(c10, wp, x0);
            if (mpairs >= 2) c11 = vbfmmlaq_f32(c11, wp, x1);
            if (mpairs >= 3) c12 = vbfmmlaq_f32(c12, wp, x2);
            wp = vcombine_bf16(vld1_bf16(w4 + wo), vld1_bf16(w5 + wo));
            c20 = vbfmmlaq_f32(c20, wp, x0);
            if (mpairs >= 2) c21 = vbfmmlaq_f32(c21, wp, x1);
            if (mpairs >= 3) c22 = vbfmmlaq_f32(c22, wp, x2);
            wp = vcombine_bf16(vld1_bf16(w6 + wo), vld1_bf16(w7 + wo));
            c30 = vbfmmlaq_f32(c30, wp, x0);
            if (mpairs >= 2) c31 = vbfmmlaq_f32(c31, wp, x1);
            if (mpairs >= 3) c32 = vbfmmlaq_f32(c32, wp, x2);
            __asm__ volatile("" : "+r"(g));
        }
    }

    vst1q_f32(out[0],     vcombine_f32(vget_low_f32(c00),  vget_low_f32(c01)));
    vst1q_f32(out[1],     vcombine_f32(vget_high_f32(c00), vget_high_f32(c01)));
    vst1q_f32(out[2],     vcombine_f32(vget_low_f32(c10),  vget_low_f32(c11)));
    vst1q_f32(out[3],     vcombine_f32(vget_high_f32(c10), vget_high_f32(c11)));
    vst1q_f32(out[4],     vcombine_f32(vget_low_f32(c20),  vget_low_f32(c21)));
    vst1q_f32(out[5],     vcombine_f32(vget_high_f32(c20), vget_high_f32(c21)));
    vst1q_f32(out[6],     vcombine_f32(vget_low_f32(c30),  vget_low_f32(c31)));
    vst1q_f32(out[7],     vcombine_f32(vget_high_f32(c30), vget_high_f32(c31)));
    if (mpairs >= 3) {
        vst1q_f32(out[0] + 4, vcombine_f32(vget_low_f32(c02),  vget_low_f32(c03)));
        vst1q_f32(out[1] + 4, vcombine_f32(vget_high_f32(c02), vget_high_f32(c03)));
        vst1q_f32(out[2] + 4, vcombine_f32(vget_low_f32(c12),  vget_low_f32(c13)));
        vst1q_f32(out[3] + 4, vcombine_f32(vget_high_f32(c12), vget_high_f32(c13)));
        vst1q_f32(out[4] + 4, vcombine_f32(vget_low_f32(c22),  vget_low_f32(c23)));
        vst1q_f32(out[5] + 4, vcombine_f32(vget_high_f32(c22), vget_high_f32(c23)));
        vst1q_f32(out[6] + 4, vcombine_f32(vget_low_f32(c32),  vget_low_f32(c33)));
        vst1q_f32(out[7] + 4, vcombine_f32(vget_high_f32(c32), vget_high_f32(c33)));
    }
}

static __attribute__((noinline)) void wvae_bfmmla_4rows_m8(
    const bfloat16_t * restrict w0, const bfloat16_t * restrict w1,
    const bfloat16_t * restrict w2, const bfloat16_t * restrict w3,
    const bfloat16_t * restrict x_pairs, int nk4, int mpairs,
    float o0[8], float o1[8], float o2[8], float o3[8]
) {
    tripi_bfmmla_4rows_m8(w0, w1, w2, w3, x_pairs, nk4, mpairs, o0, o1, o2, o3);
}
static inline void wvae_flush_4x8_bf16(const float blk4[4][8],
                                       bfloat16_t * restrict x_pairs,
                                       int nk4,
                                       int mpairs,
                                       int g) {
    float32x4_t a0 = vld1q_f32(blk4[0]), a1 = vld1q_f32(blk4[1]);
    float32x4_t a2 = vld1q_f32(blk4[2]), a3 = vld1q_f32(blk4[3]);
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
        float32x4_t b0 = vld1q_f32(blk4[0] + 4), b1 = vld1q_f32(blk4[1] + 4);
        float32x4_t b2 = vld1q_f32(blk4[2] + 4), b3 = vld1q_f32(blk4[3] + 4);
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

/* Direct L1-hot im2col -> BF16 pair packer (zero 144 KiB col_f32 buffer!):
 * fast vector path for 1x1 and interior 3x3 blocks, safe bounds-checked path for borders. */
static inline void wvae_pack_slice_blk8(const float * restrict X,
                                        const WanConv2dSlice *sl,
                                        int H, int W, size_t HW,
                                        size_t p0, int mc, int mpairs,
                                        bfloat16_t * restrict x_pairs) {
    const int nk4 = sl->k_pad / 4;
    float blk4[4][8];
    int g = 0;

    if (sl->kh == 1 && sl->kw == 1) {
        int ic = 0;
        if (mc == 8) {
            for (; ic + 4 <= sl->cin; ic += 4) {
                const float *r0 = X + (size_t)(ic + 0) * HW + p0;
                const float *r1 = X + (size_t)(ic + 1) * HW + p0;
                const float *r2 = X + (size_t)(ic + 2) * HW + p0;
                const float *r3 = X + (size_t)(ic + 3) * HW + p0;
                vst1q_f32(blk4[0], vld1q_f32(r0)); vst1q_f32(blk4[0] + 4, vld1q_f32(r0 + 4));
                vst1q_f32(blk4[1], vld1q_f32(r1)); vst1q_f32(blk4[1] + 4, vld1q_f32(r1 + 4));
                vst1q_f32(blk4[2], vld1q_f32(r2)); vst1q_f32(blk4[2] + 4, vld1q_f32(r2 + 4));
                vst1q_f32(blk4[3], vld1q_f32(r3)); vst1q_f32(blk4[3] + 4, vld1q_f32(r3 + 4));
                wvae_flush_4x8_bf16(blk4, x_pairs, nk4, mpairs, g++);
            }
        }
        int fill = 0;
        for (; ic < sl->cin; ic++) {
            const float *xrow = X + (size_t)ic * HW + p0;
            for (int m = 0; m < mc; m++) blk4[fill][m] = xrow[m];
            for (int m = mc; m < 8; m++) blk4[fill][m] = 0.0f;
            if (++fill == 4) {
                wvae_flush_4x8_bf16(blk4, x_pairs, nk4, mpairs, g++);
                fill = 0;
            }
        }
        if (fill > 0) {
            for (int r = fill; r < 4; r++) memset(blk4[r], 0, 8u * sizeof(float));
            wvae_flush_4x8_bf16(blk4, x_pairs, nk4, mpairs, g++);
        }
        return;
    }

    /* 3x3 spatial kernel */
    int y0 = (int)(p0 / (size_t)W);
    int x0 = (int)(p0 % (size_t)W);
    int fast_interior = (mc == 8 && y0 >= 1 && y0 < H - 1 && x0 >= 1 && x0 + 8 <= W - 1);
    int fill = 0;

    if (fast_interior) {
        for (int ic = 0; ic < sl->cin; ic++) {
            const float *xplane = X + (size_t)ic * HW;
            for (int ky = 0; ky < 3; ky++) {
                const float *rbase = xplane + (size_t)(y0 + ky - 1) * (size_t)W + (size_t)x0;
                for (int kx = 0; kx < 3; kx++) {
                    const float *src = rbase + (kx - 1);
                    vst1q_f32(blk4[fill],     vld1q_f32(src));
                    vst1q_f32(blk4[fill] + 4, vld1q_f32(src + 4));
                    if (++fill == 4) {
                        wvae_flush_4x8_bf16(blk4, x_pairs, nk4, mpairs, g++);
                        fill = 0;
                    }
                }
            }
        }
    } else {
        int ys[8], xs[8];
        for (int m = 0; m < mc; m++) {
            size_t p = p0 + (size_t)m;
            ys[m] = (int)(p / (size_t)W);
            xs[m] = (int)(p % (size_t)W);
        }
        for (int ic = 0; ic < sl->cin; ic++) {
            const float *xplane = X + (size_t)ic * HW;
            for (int ky = 0; ky < 3; ky++) {
                int dy = ky - 1;
                for (int kx = 0; kx < 3; kx++) {
                    int dx = kx - 1;
                    for (int m = 0; m < mc; m++) {
                        int y = ys[m] + dy;
                        int x = xs[m] + dx;
                        blk4[fill][m] = ((unsigned)y < (unsigned)H && (unsigned)x < (unsigned)W)
                                            ? xplane[(size_t)y * (size_t)W + (size_t)x]
                                            : 0.0f;
                    }
                    for (int m = mc; m < 8; m++) blk4[fill][m] = 0.0f;
                    if (++fill == 4) {
                        wvae_flush_4x8_bf16(blk4, x_pairs, nk4, mpairs, g++);
                        fill = 0;
                    }
                }
            }
        }
    }
    if (fill > 0) {
        for (int r = fill; r < 4; r++) memset(blk4[r], 0, 8u * sizeof(float));
        wvae_flush_4x8_bf16(blk4, x_pairs, nk4, mpairs, g++);
    }
}

/* Single-dispatch fused Conv3d task: loops active temporal slices (1..3) inside each
 * L2-resident spatial tile, accumulating in a private y_tile buffer and writing ctx->Y ONCE! */
static void wan_conv3d_fused_task(int tid, int nt, void *arg) {
    const WanConv3dFusedCtx *ctx = (const WanConv3dFusedCtx *)arg;
    const WanConv2dSlice *sl0 = ctx->sl[0];
    const int H = ctx->H, W = ctx->W;
    const size_t HW = (size_t)H * (size_t)W;
    size_t p_start, p_end;
    if (ctx->exec && HW <= (size_t)INT32_MAX) {
        int lo = 0, hi = 0;
        tripi_executor_split_range(ctx->exec, tid, nt, (int)HW, 8, &lo, &hi);
        p_start = (size_t)lo;
        p_end   = (size_t)hi;
    } else {
        p_start = (HW * (size_t)tid) / (size_t)nt;
        p_end   = (HW * (size_t)(tid + 1)) / (size_t)nt;
    }
    if (p_start >= p_end || ctx->n_slices <= 0) return;

    const int k_pad = sl0->k_pad;
    const int nk4   = k_pad / 4;
    const int Cout  = sl0->cout;
    const int max_tile_m = (k_pad > 1536) ? 32 : 64;
    const int max_blks   = max_tile_m / 8;
    const size_t blk_stride = (size_t)4u * (size_t)nk4 * 8u;

    void *xp_raw = NULL;
    if (posix_memalign(&xp_raw, 64u, (size_t)max_blks * blk_stride * sizeof(bfloat16_t)) != 0) {
        if (ctx->oom) atomic_store_explicit(ctx->oom, 1, memory_order_relaxed);
        return;
    }
    bfloat16_t *x_pairs_all = (bfloat16_t *)xp_raw;

    float *y_tile = NULL;
    if (ctx->n_slices > 1) {
        y_tile = wvae_alloc_f32((size_t)Cout * (size_t)max_tile_m);
        if (!y_tile) {
            free(x_pairs_all);
            if (ctx->oom) atomic_store_explicit(ctx->oom, 1, memory_order_relaxed);
            return;
        }
    }

    for (size_t p_tile = p_start; p_tile < p_end; p_tile += (size_t)max_tile_m) {
        int tile_m = (int)((p_end - p_tile < (size_t)max_tile_m) ? (p_end - p_tile) : (size_t)max_tile_m);
        int n_blks = (tile_m + 7) / 8;
        int blk_mc[8], blk_mp[8];
        for (int bi = 0; bi < n_blks; bi++) {
            int mc = (tile_m - bi * 8 < 8) ? (tile_m - bi * 8) : 8;
            blk_mc[bi] = mc;
            blk_mp[bi] = (mc + 1) / 2;
        }

        for (int s = 0; s < ctx->n_slices; s++) {
            const WanConv2dSlice *sl = ctx->sl[s];
            const float *Xs = ctx->X[s];
            const bool is_first = (s == 0);
            const bool is_last  = (s == ctx->n_slices - 1);

            for (int bi = 0; bi < n_blks; bi++) {
                wvae_pack_slice_blk8(Xs, sl, H, W, HW,
                                     p_tile + (size_t)bi * 8u,
                                     blk_mc[bi], blk_mp[bi],
                                     x_pairs_all + (size_t)bi * blk_stride);
            }

            const bfloat16_t *wb = sl->w_bf16;
            int oc = 0;
            for (; oc + 8 <= Cout; oc += 8) {
                const bfloat16_t *wbase = wb + (size_t)oc * (size_t)k_pad;
                for (int bi = 0; bi < n_blks; bi++) {
                    int off = bi * 8;
                    int mc = blk_mc[bi];
                    float out8[8][8];
                    wvae_bfmmla_8rows_m8(wbase, k_pad,
                                         x_pairs_all + (size_t)bi * blk_stride,
                                         nk4, blk_mp[bi], out8);
                    for (int r = 0; r < 8; r++) {
                        if (is_first && is_last) {
                            float br = ctx->bias ? ctx->bias[oc + r] : 0.0f;
                            float *yr = ctx->Y + (size_t)(oc + r) * HW + p_tile + (size_t)off;
                            if (mc == 8) {
                                float32x4_t vb = vdupq_n_f32(br);
                                vst1q_f32(yr,     vaddq_f32(vld1q_f32(out8[r]),     vb));
                                vst1q_f32(yr + 4, vaddq_f32(vld1q_f32(out8[r] + 4), vb));
                            } else {
                                for (int m = 0; m < mc; m++) yr[m] = out8[r][m] + br;
                            }
                        } else if (is_first) {
                            float br = ctx->bias ? ctx->bias[oc + r] : 0.0f;
                            float *tr = y_tile + (size_t)(oc + r) * (size_t)max_tile_m + off;
                            if (mc == 8) {
                                float32x4_t vb = vdupq_n_f32(br);
                                vst1q_f32(tr,     vaddq_f32(vld1q_f32(out8[r]),     vb));
                                vst1q_f32(tr + 4, vaddq_f32(vld1q_f32(out8[r] + 4), vb));
                            } else {
                                for (int m = 0; m < mc; m++) tr[m] = out8[r][m] + br;
                            }
                        } else if (!is_last) {
                            float *tr = y_tile + (size_t)(oc + r) * (size_t)max_tile_m + off;
                            if (mc == 8) {
                                vst1q_f32(tr,     vaddq_f32(vld1q_f32(tr),     vld1q_f32(out8[r])));
                                vst1q_f32(tr + 4, vaddq_f32(vld1q_f32(tr + 4), vld1q_f32(out8[r] + 4)));
                            } else {
                                for (int m = 0; m < mc; m++) tr[m] += out8[r][m];
                            }
                        } else {
                            const float *tr = y_tile + (size_t)(oc + r) * (size_t)max_tile_m + off;
                            float *yr = ctx->Y + (size_t)(oc + r) * HW + p_tile + (size_t)off;
                            if (mc == 8) {
                                vst1q_f32(yr,     vaddq_f32(vld1q_f32(tr),     vld1q_f32(out8[r])));
                                vst1q_f32(yr + 4, vaddq_f32(vld1q_f32(tr + 4), vld1q_f32(out8[r] + 4)));
                            } else {
                                for (int m = 0; m < mc; m++) yr[m] = tr[m] + out8[r][m];
                            }
                        }
                    }
                }
            }
            for (; oc + 4 <= Cout; oc += 4) {
                const bfloat16_t *w0 = wb + (size_t)(oc + 0) * (size_t)k_pad;
                const bfloat16_t *w1 = wb + (size_t)(oc + 1) * (size_t)k_pad;
                const bfloat16_t *w2 = wb + (size_t)(oc + 2) * (size_t)k_pad;
                const bfloat16_t *w3 = wb + (size_t)(oc + 3) * (size_t)k_pad;
                float b0 = (is_first && ctx->bias) ? ctx->bias[oc + 0] : 0.0f;
                float b1 = (is_first && ctx->bias) ? ctx->bias[oc + 1] : 0.0f;
                float b2 = (is_first && ctx->bias) ? ctx->bias[oc + 2] : 0.0f;
                float b3 = (is_first && ctx->bias) ? ctx->bias[oc + 3] : 0.0f;

                for (int bi = 0; bi < n_blks; bi++) {
                    int off = bi * 8;
                    int mc = blk_mc[bi];
                    float o0[8], o1[8], o2[8], o3[8];
                    wvae_bfmmla_4rows_m8(w0, w1, w2, w3, x_pairs_all + (size_t)bi * blk_stride,
                                         nk4, blk_mp[bi], o0, o1, o2, o3);
                    if (is_first && is_last) {
                        size_t p0 = p_tile + (size_t)off;
                        float *y0 = ctx->Y + (size_t)(oc + 0) * HW + p0;
                        float *y1 = ctx->Y + (size_t)(oc + 1) * HW + p0;
                        float *y2 = ctx->Y + (size_t)(oc + 2) * HW + p0;
                        float *y3 = ctx->Y + (size_t)(oc + 3) * HW + p0;
                        for (int m = 0; m < mc; m++) {
                            y0[m] = o0[m] + b0; y1[m] = o1[m] + b1;
                            y2[m] = o2[m] + b2; y3[m] = o3[m] + b3;
                        }
                    } else if (is_first) {
                        float *t0 = y_tile + (size_t)(oc + 0) * (size_t)max_tile_m + off;
                        float *t1 = y_tile + (size_t)(oc + 1) * (size_t)max_tile_m + off;
                        float *t2 = y_tile + (size_t)(oc + 2) * (size_t)max_tile_m + off;
                        float *t3 = y_tile + (size_t)(oc + 3) * (size_t)max_tile_m + off;
                        for (int m = 0; m < mc; m++) {
                            t0[m] = o0[m] + b0; t1[m] = o1[m] + b1;
                            t2[m] = o2[m] + b2; t3[m] = o3[m] + b3;
                        }
                    } else if (!is_last) {
                        float *t0 = y_tile + (size_t)(oc + 0) * (size_t)max_tile_m + off;
                        float *t1 = y_tile + (size_t)(oc + 1) * (size_t)max_tile_m + off;
                        float *t2 = y_tile + (size_t)(oc + 2) * (size_t)max_tile_m + off;
                        float *t3 = y_tile + (size_t)(oc + 3) * (size_t)max_tile_m + off;
                        for (int m = 0; m < mc; m++) {
                            t0[m] += o0[m]; t1[m] += o1[m];
                            t2[m] += o2[m]; t3[m] += o3[m];
                        }
                    } else {
                        size_t p0 = p_tile + (size_t)off;
                        const float *t0 = y_tile + (size_t)(oc + 0) * (size_t)max_tile_m + off;
                        const float *t1 = y_tile + (size_t)(oc + 1) * (size_t)max_tile_m + off;
                        const float *t2 = y_tile + (size_t)(oc + 2) * (size_t)max_tile_m + off;
                        const float *t3 = y_tile + (size_t)(oc + 3) * (size_t)max_tile_m + off;
                        float *y0 = ctx->Y + (size_t)(oc + 0) * HW + p0;
                        float *y1 = ctx->Y + (size_t)(oc + 1) * HW + p0;
                        float *y2 = ctx->Y + (size_t)(oc + 2) * HW + p0;
                        float *y3 = ctx->Y + (size_t)(oc + 3) * HW + p0;
                        for (int m = 0; m < mc; m++) {
                            y0[m] = t0[m] + o0[m]; y1[m] = t1[m] + o1[m];
                            y2[m] = t2[m] + o2[m]; y3[m] = t3[m] + o3[m];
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
                    int off = bi * 8;
                    int mc = blk_mc[bi];
                    float o0[8], o1[8], o2[8], o3[8];
                    wvae_bfmmla_4rows_m8(w0, w1, w2, w0, x_pairs_all + (size_t)bi * blk_stride,
                                         nk4, blk_mp[bi], o0, o1, o2, o3);
                    float *outs[3] = { o0, o1, o2 };
                    for (int r = 0; r < rem; r++) {
                        if (is_first && is_last) {
                            float br = ctx->bias ? ctx->bias[oc + r] : 0.0f;
                            float *yr = ctx->Y + (size_t)(oc + r) * HW + p_tile + (size_t)off;
                            for (int m = 0; m < mc; m++) yr[m] = outs[r][m] + br;
                        } else if (is_first) {
                            float br = ctx->bias ? ctx->bias[oc + r] : 0.0f;
                            float *tr = y_tile + (size_t)(oc + r) * (size_t)max_tile_m + off;
                            for (int m = 0; m < mc; m++) tr[m] = outs[r][m] + br;
                        } else if (!is_last) {
                            float *tr = y_tile + (size_t)(oc + r) * (size_t)max_tile_m + off;
                            for (int m = 0; m < mc; m++) tr[m] += outs[r][m];
                        } else {
                            const float *tr = y_tile + (size_t)(oc + r) * (size_t)max_tile_m + off;
                            float *yr = ctx->Y + (size_t)(oc + r) * HW + p_tile + (size_t)off;
                            for (int m = 0; m < mc; m++) yr[m] = tr[m] + outs[r][m];
                        }
                    }
                }
            }
        }
    }

    free(y_tile);
    free(x_pairs_all);
}
#else
#define WAN_CONV_M_TILE 64

static void wan_conv3d_fused_task(int tid, int nt, void *arg) {
    const WanConv3dFusedCtx *ctx = (const WanConv3dFusedCtx *)arg;
    const WanConv2dSlice *sl0 = ctx->sl[0];
    const int H = ctx->H, W = ctx->W;
    const size_t HW = (size_t)H * (size_t)W;
    size_t p_start, p_end;
    if (ctx->exec && HW <= (size_t)INT32_MAX) {
        int lo = 0, hi = 0;
        tripi_executor_split_range(ctx->exec, tid, nt, (int)HW, 8, &lo, &hi);
        p_start = (size_t)lo;
        p_end   = (size_t)hi;
    } else {
        p_start = (HW * (size_t)tid) / (size_t)nt;
        p_end   = (HW * (size_t)(tid + 1)) / (size_t)nt;
    }
    if (p_start >= p_end || ctx->n_slices <= 0) return;

    const int K = sl0->cin * sl0->kh * sl0->kw;
    const int Cout = sl0->cout;

    float *col = wvae_alloc_f32((size_t)K * WAN_CONV_M_TILE);
    float *y_tile = (ctx->n_slices > 1) ? wvae_alloc_f32((size_t)Cout * WAN_CONV_M_TILE) : NULL;
    if (!col || (ctx->n_slices > 1 && !y_tile)) {
        free(col);
        free(y_tile);
        if (ctx->oom) atomic_store_explicit(ctx->oom, 1, memory_order_relaxed);
        return;
    }

    for (size_t p0 = p_start; p0 < p_end; p0 += WAN_CONV_M_TILE) {
        int M = (int)((p_end - p0 < WAN_CONV_M_TILE) ? (p_end - p0) : WAN_CONV_M_TILE);
        int M_pad = (M + 3) & ~3;

        for (int s = 0; s < ctx->n_slices; s++) {
            const WanConv2dSlice *sl = ctx->sl[s];
            const float *Xs = ctx->X[s];
            const bool is_first = (s == 0);
            const bool is_last  = (s == ctx->n_slices - 1);

            if (sl->kh == 1 && sl->kw == 1) {
                for (int ic = 0; ic < sl->cin; ic++) {
                    const float *xrow = Xs + (size_t)ic * HW + p0;
                    float *crow = col + (size_t)ic * (size_t)M_pad;
                    memcpy(crow, xrow, (size_t)M * sizeof(float));
                    for (int m = M; m < M_pad; m++) crow[m] = 0.0f;
                }
            } else {
                for (int ic = 0; ic < sl->cin; ic++) {
                    const float *xplane = Xs + (size_t)ic * HW;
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
                float b0 = (is_first && ctx->bias) ? ctx->bias[oc] : 0.0f;
                if (is_first && is_last) {
                    float *yrow = ctx->Y + (size_t)oc * HW + p0;
                    for (int m = 0; m < M; m++) {
                        float acc = b0;
                        const float *cp = col + m;
                        for (int k = 0; k < K; k++, cp += M_pad) acc += wrow[k] * (*cp);
                        yrow[m] = acc;
                    }
                } else if (is_first) {
                    float *trow = y_tile + (size_t)oc * WAN_CONV_M_TILE;
                    for (int m = 0; m < M; m++) {
                        float acc = b0;
                        const float *cp = col + m;
                        for (int k = 0; k < K; k++, cp += M_pad) acc += wrow[k] * (*cp);
                        trow[m] = acc;
                    }
                } else if (!is_last) {
                    float *trow = y_tile + (size_t)oc * WAN_CONV_M_TILE;
                    for (int m = 0; m < M; m++) {
                        float acc = 0.0f;
                        const float *cp = col + m;
                        for (int k = 0; k < K; k++, cp += M_pad) acc += wrow[k] * (*cp);
                        trow[m] += acc;
                    }
                } else {
                    const float *trow = y_tile + (size_t)oc * WAN_CONV_M_TILE;
                    float *yrow = ctx->Y + (size_t)oc * HW + p0;
                    for (int m = 0; m < M; m++) {
                        float acc = 0.0f;
                        const float *cp = col + m;
                        for (int k = 0; k < K; k++, cp += M_pad) acc += wrow[k] * (*cp);
                        yrow[m] = trow[m] + acc;
                    }
                }
            }
        }
    }
    free(y_tile);
    free(col);
}
#endif

static int run_conv3d_fused_frame(TriPiExecutor *exec,
                                  float *Y,
                                  const float * const *Xs,
                                  const WanConv2dSlice * const *sls,
                                  int n_slices,
                                  const float *bias,
                                  int H, int W) {
    _Atomic int oom = 0;
    WanConv3dFusedCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.Y        = Y;
    ctx.n_slices = n_slices;
    ctx.bias     = bias;
    ctx.H        = H;
    ctx.W        = W;
    ctx.oom      = &oom;
    ctx.exec     = exec;
    for (int s = 0; s < n_slices; s++) {
        ctx.X[s]  = Xs[s];
        ctx.sl[s] = sls[s];
    }
    size_t HW = (size_t)H * (size_t)W;
    if (exec && HW >= 256u) {
        tripi_executor_dispatch(exec, wan_conv3d_fused_task, &ctx);
    } else {
        wan_conv3d_fused_task(0, 1, &ctx);
    }
    return atomic_load_explicit(&oom, memory_order_relaxed) ? -1 : 0;
}

static int run_conv2d_slice(TriPiExecutor *exec,
                            float *Y,
                            const float *X,
                            const WanConv2dSlice *sl,
                            const float *bias,
                            int H, int W) {
    const float *xs[1] = { X };
    const WanConv2dSlice *sls[1] = { sl };
    return run_conv3d_fused_frame(exec, Y, xs, sls, 1, bias, H, W);
}

/* Parallel NEON vector residual add */
typedef struct {
    float       *dst;
    const float *src;
    size_t       n;
} WvaeAddCtx;

static void wvae_add_inplace_task(int tid, int nt, void *arg) {
    const WvaeAddCtx *c = (const WvaeAddCtx *)arg;
    size_t i0 = (c->n * (size_t)tid) / (size_t)nt;
    size_t i1 = (c->n * (size_t)(tid + 1)) / (size_t)nt;
    size_t i = i0;
#if WAN_VAE_HAS_NEON
    for (; i + 8u <= i1; i += 8u) {
        vst1q_f32(c->dst + i,      vaddq_f32(vld1q_f32(c->dst + i),      vld1q_f32(c->src + i)));
        vst1q_f32(c->dst + i + 4u, vaddq_f32(vld1q_f32(c->dst + i + 4u), vld1q_f32(c->src + i + 4u)));
    }
    for (; i + 4u <= i1; i += 4u) {
        vst1q_f32(c->dst + i, vaddq_f32(vld1q_f32(c->dst + i), vld1q_f32(c->src + i)));
    }
#endif
    for (; i < i1; i++) c->dst[i] += c->src[i];
}

static void run_wvae_add_inplace(TriPiExecutor *exec, float *dst, const float *src, size_t n) {
    WvaeAddCtx ctx = { dst, src, n };
    if (exec && n >= 16384u) tripi_executor_dispatch(exec, wvae_add_inplace_task, &ctx);
    else wvae_add_inplace_task(0, 1, &ctx);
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
    size_t       cap_elems;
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

/* Update causal conv cache slot with last <= 2 frames of input x[T, C, H, W].
 * Reuses existing slot->data buffer in place when capacity is sufficient. */
static int feat_slot_update(WanFeatSlot *slot, const float *x, int T, int C, int H, int W) {
    if (!slot || T <= 0) return 0;
    size_t frame_elems = (size_t)C * (size_t)H * (size_t)W;
    bool same_shape = (slot->kind == WAN_CACHE_FRAMES && slot->n_frames >= 1 &&
                       slot->data != NULL && slot->C == C && slot->H == H && slot->W == W);
    int new_n = (T >= 2) ? 2 : (same_shape ? 2 : 1);
    size_t need = (size_t)new_n * frame_elems;

    if (slot->data && slot->cap_elems >= need) {
        if (T >= 2) {
            memcpy(slot->data, x + (size_t)(T - 2) * frame_elems, 2u * frame_elems * sizeof(float));
        } else if (new_n == 2) {
            const float *prev_last = slot->data + (size_t)(slot->n_frames - 1) * frame_elems;
            if (prev_last != slot->data) {
                memmove(slot->data, prev_last, frame_elems * sizeof(float));
            }
            memcpy(slot->data + frame_elems, x, frame_elems * sizeof(float));
        } else {
            memcpy(slot->data, x, frame_elems * sizeof(float));
        }
    } else {
        float *new_buf = wvae_alloc_f32(need);
        if (!new_buf) return -1;
        if (T >= 2) {
            memcpy(new_buf, x + (size_t)(T - 2) * frame_elems, 2u * frame_elems * sizeof(float));
        } else if (new_n == 2) {
            const float *prev_last = slot->data + (size_t)(slot->n_frames - 1) * frame_elems;
            memcpy(new_buf, prev_last, frame_elems * sizeof(float));
            memcpy(new_buf + frame_elems, x, frame_elems * sizeof(float));
        } else {
            memcpy(new_buf, x, frame_elems * sizeof(float));
        }
        free(slot->data);
        slot->data      = new_buf;
        slot->cap_elems = need;
    }

    slot->kind     = WAN_CACHE_FRAMES;
    slot->n_frames = new_n;
    slot->C        = C;
    slot->H        = H;
    slot->W        = W;
    return 0;
}

/* Execute WanCausalConv3d on x[T, Cin, H, W] -> out[T, Cout, H, W].
 * If fc != NULL and conv->kt == 3, consumes & updates fc->slots[fc->cursor++].
 * Fuses active temporal slices into a single executor dispatch per frame. */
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
            if (run_conv2d_slice(exec,
                                 out + (size_t)t * out_frame,
                                 x   + (size_t)t * in_frame,
                                 &conv->t_slice[0], conv->b, H, W) != 0) {
                return -1;
            }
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
        if (slot->kind == WAN_CACHE_FRAMES && slot->n_frames > 0 && slot->data != NULL &&
            slot->C == conv->cin && slot->H == H && slot->W == W) {
            cache_data = slot->data;
            cache_n    = slot->n_frames; /* 1 or 2 */
        }
    }

    /* Virtual sequence: [zero_pad (2 - cache_n)] ++ [cache_0..cache_{n-1}] ++ [x_0..x_{T-1}] */
    for (int t = 0; t < T; t++) {
        float *yt = out + (size_t)t * out_frame;
        const float *srcs[3];
        const WanConv2dSlice *sls[3];
        int n_active = 0;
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
            if (src) {
                srcs[n_active] = src;
                sls[n_active]  = &conv->t_slice[dt];
                n_active++;
            }
        }
        if (n_active > 0) {
            if (run_conv3d_fused_frame(exec, yt, srcs, sls, n_active, conv->b, H, W) != 0) {
                return -1;
            }
        } else {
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

    run_wvae_add_inplace(exec, tmp2, h, out_elems);
    free(h);
    return tmp2;
}

/* Parallel QKV split/transpose: [3*C, N] -> Q, K, V [N, C] */
typedef struct {
    const float *qkv;
    float       *Q;
    float       *K;
    float       *V;
    int          C;
    size_t       N;
} WvaeQkvSplitCtx;

static void wvae_qkv_split_task(int tid, int nt, void *arg) {
    const WvaeQkvSplitCtx *c = (const WvaeQkvSplitCtx *)arg;
    const size_t p0 = (c->N * (size_t)tid) / (size_t)nt;
    const size_t p1 = (c->N * (size_t)(tid + 1)) / (size_t)nt;
    const int C = c->C;
    const size_t N = c->N;
    for (size_t p = p0; p < p1; p++) {
        float *qp = c->Q + p * (size_t)C;
        float *kp = c->K + p * (size_t)C;
        float *vp = c->V + p * (size_t)C;
        for (int ch = 0; ch < C; ch++) {
            qp[ch] = c->qkv[(size_t)ch * N + p];
            kp[ch] = c->qkv[(size_t)(C + ch) * N + p];
            vp[ch] = c->qkv[(size_t)(2 * C + ch) * N + p];
        }
    }
}

typedef struct {
    const float *Q;  /* [N, C] */
    const float *K;  /* [N, C] */
    const float *V;  /* [N, C] */
    float       *O;  /* [C, N] (channel-first output for proj 1x1 conv) */
    int                  C;
    size_t               N;
    float                scale;
    _Atomic int         *oom;
    const TriPiExecutor *exec;
} WvaeMidAttnCtx;

/* Ranged 2D-blocked multi-query (BQ=4, BK=64) FP32 Flash-Attention over [q_start, q_end). */
static void wvae_mid_attn_f32_range(const WvaeMidAttnCtx *c, size_t q_start, size_t q_end) {
    const int C = c->C;
    const size_t N = c->N;
    if (C <= 0 || N == 0u || q_start >= q_end) return;
    if (q_end > N) q_end = N;

    float *acc = wvae_alloc_f32((size_t)4u * (size_t)C);
    if (!acc) {
        if (c->oom) atomic_store_explicit(c->oom, 1, memory_order_relaxed);
        return;
    }
    float scores[4][64];

    for (size_t i0 = q_start; i0 < q_end; i0 += 4u) {
        int qc = (int)((q_end - i0 < 4u) ? (q_end - i0) : 4u);
        const float *q0 = c->Q + (i0 + 0u) * (size_t)C;
        const float *q1 = (qc > 1) ? (q0 + C) : q0;
        const float *q2 = (qc > 2) ? (q0 + 2 * C) : q0;
        const float *q3 = (qc > 3) ? (q0 + 3 * C) : q0;

        float m_cur[4] = { -1e30f, -1e30f, -1e30f, -1e30f };
        float l_cur[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        memset(acc, 0, (size_t)qc * (size_t)C * sizeof(float));

        for (size_t j0 = 0u; j0 < N; j0 += 64u) {
            int jb = (int)((N - j0 < 64u) ? (N - j0) : 64u);
            float tmax[4] = { -1e30f, -1e30f, -1e30f, -1e30f };

            int jj = 0;
#if WAN_VAE_HAS_NEON
            float32x4_t vscale = vdupq_n_f32(c->scale);
            for (; jj + 4 <= jb; jj += 4) {
                const float *k0 = c->K + (j0 + (size_t)jj + 0u) * (size_t)C;
                const float *k1 = c->K + (j0 + (size_t)jj + 1u) * (size_t)C;
                const float *k2 = c->K + (j0 + (size_t)jj + 2u) * (size_t)C;
                const float *k3 = c->K + (j0 + (size_t)jj + 3u) * (size_t)C;
                float32x4_t c00 = vdupq_n_f32(0.0f), c01 = vdupq_n_f32(0.0f), c02 = vdupq_n_f32(0.0f), c03 = vdupq_n_f32(0.0f);
                float32x4_t c10 = vdupq_n_f32(0.0f), c11 = vdupq_n_f32(0.0f), c12 = vdupq_n_f32(0.0f), c13 = vdupq_n_f32(0.0f);
                float32x4_t c20 = vdupq_n_f32(0.0f), c21 = vdupq_n_f32(0.0f), c22 = vdupq_n_f32(0.0f), c23 = vdupq_n_f32(0.0f);
                float32x4_t c30 = vdupq_n_f32(0.0f), c31 = vdupq_n_f32(0.0f), c32 = vdupq_n_f32(0.0f), c33 = vdupq_n_f32(0.0f);
                int d = 0;
                for (; d + 4 <= C; d += 4) {
                    float32x4_t vq0 = vld1q_f32(q0 + d), vq1 = vld1q_f32(q1 + d);
                    float32x4_t vq2 = vld1q_f32(q2 + d), vq3 = vld1q_f32(q3 + d);
                    float32x4_t vk0 = vld1q_f32(k0 + d), vk1 = vld1q_f32(k1 + d);
                    float32x4_t vk2 = vld1q_f32(k2 + d), vk3 = vld1q_f32(k3 + d);
                    c00 = vfmaq_f32(c00, vq0, vk0); c01 = vfmaq_f32(c01, vq0, vk1);
                    c02 = vfmaq_f32(c02, vq0, vk2); c03 = vfmaq_f32(c03, vq0, vk3);
                    c10 = vfmaq_f32(c10, vq1, vk0); c11 = vfmaq_f32(c11, vq1, vk1);
                    c12 = vfmaq_f32(c12, vq1, vk2); c13 = vfmaq_f32(c13, vq1, vk3);
                    c20 = vfmaq_f32(c20, vq2, vk0); c21 = vfmaq_f32(c21, vq2, vk1);
                    c22 = vfmaq_f32(c22, vq2, vk2); c23 = vfmaq_f32(c23, vq2, vk3);
                    c30 = vfmaq_f32(c30, vq3, vk0); c31 = vfmaq_f32(c31, vq3, vk1);
                    c32 = vfmaq_f32(c32, vq3, vk2); c33 = vfmaq_f32(c33, vq3, vk3);
                }
                float32x4_t s0 = vpaddq_f32(vpaddq_f32(c00, c01), vpaddq_f32(c02, c03));
                float32x4_t s1 = vpaddq_f32(vpaddq_f32(c10, c11), vpaddq_f32(c12, c13));
                float32x4_t s2 = vpaddq_f32(vpaddq_f32(c20, c21), vpaddq_f32(c22, c23));
                float32x4_t s3 = vpaddq_f32(vpaddq_f32(c30, c31), vpaddq_f32(c32, c33));
                if (d < C) {
                    float t0[4], t1[4], t2[4], t3[4];
                    vst1q_f32(t0, s0); vst1q_f32(t1, s1); vst1q_f32(t2, s2); vst1q_f32(t3, s3);
                    for (; d < C; d++) {
                        float xk0 = k0[d], xk1 = k1[d], xk2 = k2[d], xk3 = k3[d];
                        t0[0] += q0[d]*xk0; t0[1] += q0[d]*xk1; t0[2] += q0[d]*xk2; t0[3] += q0[d]*xk3;
                        t1[0] += q1[d]*xk0; t1[1] += q1[d]*xk1; t1[2] += q1[d]*xk2; t1[3] += q1[d]*xk3;
                        t2[0] += q2[d]*xk0; t2[1] += q2[d]*xk1; t2[2] += q2[d]*xk2; t2[3] += q2[d]*xk3;
                        t3[0] += q3[d]*xk0; t3[1] += q3[d]*xk1; t3[2] += q3[d]*xk2; t3[3] += q3[d]*xk3;
                    }
                    s0 = vld1q_f32(t0); s1 = vld1q_f32(t1); s2 = vld1q_f32(t2); s3 = vld1q_f32(t3);
                }
                s0 = vmulq_f32(s0, vscale); s1 = vmulq_f32(s1, vscale);
                s2 = vmulq_f32(s2, vscale); s3 = vmulq_f32(s3, vscale);
                vst1q_f32(scores[0] + jj, s0); vst1q_f32(scores[1] + jj, s1);
                vst1q_f32(scores[2] + jj, s2); vst1q_f32(scores[3] + jj, s3);
                float m0 = vmaxvq_f32(s0), m1 = vmaxvq_f32(s1);
                float m2 = vmaxvq_f32(s2), m3 = vmaxvq_f32(s3);
                if (jj == 0 || m0 > tmax[0]) tmax[0] = m0;
                if (jj == 0 || m1 > tmax[1]) tmax[1] = m1;
                if (jj == 0 || m2 > tmax[2]) tmax[2] = m2;
                if (jj == 0 || m3 > tmax[3]) tmax[3] = m3;
            }
#endif
            for (; jj < jb; jj++) {
                const float *kj = c->K + (j0 + (size_t)jj) * (size_t)C;
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                int d = 0;
#if WAN_VAE_HAS_NEON
                float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
                float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
                for (; d + 4 <= C; d += 4) {
                    float32x4_t vk = vld1q_f32(kj + d);
                    a0 = vfmaq_f32(a0, vld1q_f32(q0 + d), vk);
                    a1 = vfmaq_f32(a1, vld1q_f32(q1 + d), vk);
                    a2 = vfmaq_f32(a2, vld1q_f32(q2 + d), vk);
                    a3 = vfmaq_f32(a3, vld1q_f32(q3 + d), vk);
                }
                d0 = vaddvq_f32(a0); d1 = vaddvq_f32(a1); d2 = vaddvq_f32(a2); d3 = vaddvq_f32(a3);
#endif
                for (; d < C; d++) {
                    float xk = kj[d];
                    d0 += q0[d]*xk; d1 += q1[d]*xk; d2 += q2[d]*xk; d3 += q3[d]*xk;
                }
                float v0 = d0 * c->scale, v1 = d1 * c->scale, v2 = d2 * c->scale, v3 = d3 * c->scale;
                scores[0][jj] = v0; scores[1][jj] = v1; scores[2][jj] = v2; scores[3][jj] = v3;
                if (jj == 0 || v0 > tmax[0]) tmax[0] = v0;
                if (jj == 0 || v1 > tmax[1]) tmax[1] = v1;
                if (jj == 0 || v2 > tmax[2]) tmax[2] = v2;
                if (jj == 0 || v3 > tmax[3]) tmax[3] = v3;
            }

            for (int q = 0; q < qc; q++) {
                float m_new = (j0 == 0u) ? tmax[q] : ((tmax[q] > m_cur[q]) ? tmax[q] : m_cur[q]);
                if (j0 > 0u && m_new > m_cur[q]) {
                    float corr = expf(m_cur[q] - m_new);
                    l_cur[q] *= corr;
                    float *aq = acc + (size_t)q * (size_t)C;
                    int d = 0;
#if WAN_VAE_HAS_NEON
                    float32x4_t vc = vdupq_n_f32(corr);
                    for (; d + 4 <= C; d += 4) vst1q_f32(aq + d, vmulq_f32(vld1q_f32(aq + d), vc));
#endif
                    for (; d < C; d++) aq[d] *= corr;
                }
                m_cur[q] = m_new;
                float tsum = 0.0f;
                int k = 0;
#if WAN_VAE_HAS_NEON
                float32x4_t vm = vdupq_n_f32(m_cur[q]);
                float32x4_t vs = vdupq_n_f32(0.0f);
                for (; k + 4 <= jb; k += 4) {
                    float32x4_t ew = tripi_fast_exp_f32x4(vsubq_f32(vld1q_f32(scores[q] + k), vm));
                    vst1q_f32(scores[q] + k, ew);
                    vs = vaddq_f32(vs, ew);
                }
                tsum = vaddvq_f32(vs);
#endif
                for (; k < jb; k++) {
                    float ew = expf(scores[q][k] - m_cur[q]);
                    scores[q][k] = ew;
                    tsum += ew;
                }
                l_cur[q] += tsum;
            }
            for (int q = qc; q < 4; q++) memset(scores[q], 0, (size_t)jb * sizeof(float));

            int d = 0;
#if WAN_VAE_HAS_NEON
            float *a0 = acc;
            float *a1 = (qc > 1) ? (acc + (size_t)1 * (size_t)C) : a0;
            float *a2 = (qc > 2) ? (acc + (size_t)2 * (size_t)C) : a0;
            float *a3 = (qc > 3) ? (acc + (size_t)3 * (size_t)C) : a0;
            for (; d + 8 <= C; d += 8) {
                float32x4_t o0a = vld1q_f32(a0 + d), o0b = vld1q_f32(a0 + d + 4);
                float32x4_t o1a = (qc > 1) ? vld1q_f32(a1 + d) : vdupq_n_f32(0.0f);
                float32x4_t o1b = (qc > 1) ? vld1q_f32(a1 + d + 4) : vdupq_n_f32(0.0f);
                float32x4_t o2a = (qc > 2) ? vld1q_f32(a2 + d) : vdupq_n_f32(0.0f);
                float32x4_t o2b = (qc > 2) ? vld1q_f32(a2 + d + 4) : vdupq_n_f32(0.0f);
                float32x4_t o3a = (qc > 3) ? vld1q_f32(a3 + d) : vdupq_n_f32(0.0f);
                float32x4_t o3b = (qc > 3) ? vld1q_f32(a3 + d + 4) : vdupq_n_f32(0.0f);
                int k = 0;
                for (; k + 4 <= jb; k += 4) {
                    float32x4_t pw0 = vld1q_f32(scores[0] + k);
                    float32x4_t pw1 = vld1q_f32(scores[1] + k);
                    float32x4_t pw2 = vld1q_f32(scores[2] + k);
                    float32x4_t pw3 = vld1q_f32(scores[3] + k);

                    const float *vk0 = c->V + (j0 + (size_t)(k + 0)) * (size_t)C + d;
                    float32x4_t va = vld1q_f32(vk0), vb = vld1q_f32(vk0 + 4);
                    o0a = vfmaq_laneq_f32(o0a, va, pw0, 0); o0b = vfmaq_laneq_f32(o0b, vb, pw0, 0);
                    o1a = vfmaq_laneq_f32(o1a, va, pw1, 0); o1b = vfmaq_laneq_f32(o1b, vb, pw1, 0);
                    o2a = vfmaq_laneq_f32(o2a, va, pw2, 0); o2b = vfmaq_laneq_f32(o2b, vb, pw2, 0);
                    o3a = vfmaq_laneq_f32(o3a, va, pw3, 0); o3b = vfmaq_laneq_f32(o3b, vb, pw3, 0);

                    const float *vk1 = c->V + (j0 + (size_t)(k + 1)) * (size_t)C + d;
                    va = vld1q_f32(vk1); vb = vld1q_f32(vk1 + 4);
                    o0a = vfmaq_laneq_f32(o0a, va, pw0, 1); o0b = vfmaq_laneq_f32(o0b, vb, pw0, 1);
                    o1a = vfmaq_laneq_f32(o1a, va, pw1, 1); o1b = vfmaq_laneq_f32(o1b, vb, pw1, 1);
                    o2a = vfmaq_laneq_f32(o2a, va, pw2, 1); o2b = vfmaq_laneq_f32(o2b, vb, pw2, 1);
                    o3a = vfmaq_laneq_f32(o3a, va, pw3, 1); o3b = vfmaq_laneq_f32(o3b, vb, pw3, 1);

                    const float *vk2 = c->V + (j0 + (size_t)(k + 2)) * (size_t)C + d;
                    va = vld1q_f32(vk2); vb = vld1q_f32(vk2 + 4);
                    o0a = vfmaq_laneq_f32(o0a, va, pw0, 2); o0b = vfmaq_laneq_f32(o0b, vb, pw0, 2);
                    o1a = vfmaq_laneq_f32(o1a, va, pw1, 2); o1b = vfmaq_laneq_f32(o1b, vb, pw1, 2);
                    o2a = vfmaq_laneq_f32(o2a, va, pw2, 2); o2b = vfmaq_laneq_f32(o2b, vb, pw2, 2);
                    o3a = vfmaq_laneq_f32(o3a, va, pw3, 2); o3b = vfmaq_laneq_f32(o3b, vb, pw3, 2);

                    const float *vk3 = c->V + (j0 + (size_t)(k + 3)) * (size_t)C + d;
                    va = vld1q_f32(vk3); vb = vld1q_f32(vk3 + 4);
                    o0a = vfmaq_laneq_f32(o0a, va, pw0, 3); o0b = vfmaq_laneq_f32(o0b, vb, pw0, 3);
                    o1a = vfmaq_laneq_f32(o1a, va, pw1, 3); o1b = vfmaq_laneq_f32(o1b, vb, pw1, 3);
                    o2a = vfmaq_laneq_f32(o2a, va, pw2, 3); o2b = vfmaq_laneq_f32(o2b, vb, pw2, 3);
                    o3a = vfmaq_laneq_f32(o3a, va, pw3, 3); o3b = vfmaq_laneq_f32(o3b, vb, pw3, 3);
                }
                for (; k < jb; k++) {
                    const float *vk = c->V + (j0 + (size_t)k) * (size_t)C + d;
                    float32x4_t va = vld1q_f32(vk), vb = vld1q_f32(vk + 4);
                    o0a = vfmaq_n_f32(o0a, va, scores[0][k]); o0b = vfmaq_n_f32(o0b, vb, scores[0][k]);
                    o1a = vfmaq_n_f32(o1a, va, scores[1][k]); o1b = vfmaq_n_f32(o1b, vb, scores[1][k]);
                    o2a = vfmaq_n_f32(o2a, va, scores[2][k]); o2b = vfmaq_n_f32(o2b, vb, scores[2][k]);
                    o3a = vfmaq_n_f32(o3a, va, scores[3][k]); o3b = vfmaq_n_f32(o3b, vb, scores[3][k]);
                }
                vst1q_f32(a0 + d, o0a); vst1q_f32(a0 + d + 4, o0b);
                if (qc > 1) { vst1q_f32(a1 + d, o1a); vst1q_f32(a1 + d + 4, o1b); }
                if (qc > 2) { vst1q_f32(a2 + d, o2a); vst1q_f32(a2 + d + 4, o2b); }
                if (qc > 3) { vst1q_f32(a3 + d, o3a); vst1q_f32(a3 + d + 4, o3b); }
            }
#endif
            for (; d < C; d++) {
                float s0 = acc[0 * C + d];
                float s1 = (qc > 1) ? acc[1 * C + d] : 0.0f;
                float s2 = (qc > 2) ? acc[2 * C + d] : 0.0f;
                float s3 = (qc > 3) ? acc[3 * C + d] : 0.0f;
                for (int k = 0; k < jb; k++) {
                    float vv = c->V[(j0 + (size_t)k) * (size_t)C + (size_t)d];
                    s0 += scores[0][k] * vv;
                    s1 += scores[1][k] * vv;
                    s2 += scores[2][k] * vv;
                    s3 += scores[3][k] * vv;
                }
                acc[0 * C + d] = s0;
                if (qc > 1) acc[1 * C + d] = s1;
                if (qc > 2) acc[2 * C + d] = s2;
                if (qc > 3) acc[3 * C + d] = s3;
            }
        }

        for (int q = 0; q < qc; q++) {
            float inv_l = (l_cur[q] > 0.0f) ? (1.0f / l_cur[q]) : 0.0f;
            const float *aq = acc + (size_t)q * (size_t)C;
            size_t col = i0 + (size_t)q;
            for (int ch = 0; ch < C; ch++) c->O[(size_t)ch * N + col] = aq[ch] * inv_l;
        }
    }

    free(acc);
}

/* Parallel 2D-blocked multi-query (BQ=4, BK=64) FP32 Flash-Attention for mid_attn_3d */
static void wvae_mid_attn_f32_task(int tid, int nt, void *arg) {
    const WvaeMidAttnCtx *c = (const WvaeMidAttnCtx *)arg;
    const size_t N = c->N;
    if (c->C <= 0 || N == 0u) return;

    const size_t n_qb = (N + 3u) / 4u;
    size_t qb0, qb1;
    if (c->exec && n_qb <= (size_t)INT32_MAX) {
        int lo = 0, hi = 0;
        tripi_executor_split_range(c->exec, tid, nt, (int)n_qb, 1, &lo, &hi);
        qb0 = (size_t)lo; qb1 = (size_t)hi;
    } else {
        qb0 = (n_qb * (size_t)tid) / (size_t)nt;
        qb1 = (n_qb * (size_t)(tid + 1)) / (size_t)nt;
    }
    if (qb0 >= qb1) return;

    size_t q_start = qb0 * 4u;
    size_t q_end   = qb1 * 4u;
    if (q_end > N) q_end = N;
    wvae_mid_attn_f32_range(c, q_start, q_end);
}

#if WAN_VAE_HAS_BFMMLA
/* Parallel BFMMLA 2D-blocked Flash-Attention (BQ=16, BK=64) for mid_attn_3d */
static void wvae_mid_attn_bf16_task(int tid, int nt, void *arg) {
    const WvaeMidAttnCtx *c = (const WvaeMidAttnCtx *)arg;
    const int C = c->C;
    const size_t N = c->N;
    if (C <= 0 || N == 0u) return;

    const int c_pad = (C + 3) & ~3;
    const int nc4 = c_pad / 4;
    const size_t q_blk_stride = (size_t)4u * (size_t)nc4 * 8u;

    const size_t n_qt = (N + 15u) / 16u;
    size_t qt0, qt1;
    if (c->exec && n_qt <= (size_t)INT32_MAX) {
        int lo = 0, hi = 0;
        tripi_executor_split_range(c->exec, tid, nt, (int)n_qt, 1, &lo, &hi);
        qt0 = (size_t)lo; qt1 = (size_t)hi;
    } else {
        qt0 = (n_qt * (size_t)tid) / (size_t)nt;
        qt1 = (n_qt * (size_t)(tid + 1)) / (size_t)nt;
    }
    if (qt0 >= qt1) return;

    void *qp_raw = NULL, *kb_raw = NULL, *vt_raw = NULL;
    float *acc = wvae_alloc_f32((size_t)16u * (size_t)C);
    int r1 = posix_memalign(&qp_raw, 64u, 2u * q_blk_stride * sizeof(bfloat16_t));
    int r2 = posix_memalign(&kb_raw, 64u, (size_t)64u * (size_t)c_pad * sizeof(bfloat16_t));
    int r3 = posix_memalign(&vt_raw, 64u, (size_t)c_pad * 64u * sizeof(bfloat16_t));
    if (!acc || r1 != 0 || r2 != 0 || r3 != 0) {
        free(acc);
        if (r1 == 0) free(qp_raw);
        if (r2 == 0) free(kb_raw);
        if (r3 == 0) free(vt_raw);
        size_t q_start = qt0 * 16u;
        size_t q_end   = qt1 * 16u;
        if (q_end > N) q_end = N;
        wvae_mid_attn_f32_range(c, q_start, q_end);
        return;
    }
    bfloat16_t *q_pairs  = (bfloat16_t *)qp_raw;
    bfloat16_t *k_bf16   = (bfloat16_t *)kb_raw;
    bfloat16_t *v_t_bf16 = (bfloat16_t *)vt_raw;
    bfloat16_t  p_pairs[2][4 * 16 * 8];
    float       scores[16][64];
    const float z4[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    for (size_t qt = qt0; qt < qt1; qt++) {
        size_t i0 = qt * 16u;
        int qb = (int)((N - i0 < 16u) ? (N - i0) : 16u);
        int n_qblks = (qb + 7) / 8;
        int q_mc[2], q_mp[2];

        /* Pack Q[i0..i0+qb-1] into BF16 BFMMLA pair layout */
        for (int bi = 0; bi < n_qblks; bi++) {
            int mc = (qb - bi * 8 < 8) ? (qb - bi * 8) : 8;
            int mp = (mc + 1) / 2;
            q_mc[bi] = mc;
            q_mp[bi] = mp;
            bfloat16_t *dst = q_pairs + (size_t)bi * q_blk_stride;
            int full_g = C / 4;
            for (int p = 0; p < mp; p++) {
                int qa = bi * 8 + 2 * p;
                int qbx = qa + 1;
                const float *xa = c->Q + (i0 + (size_t)qa) * (size_t)C;
                const float *xb = (qbx < qb) ? (c->Q + (i0 + (size_t)qbx) * (size_t)C) : NULL;
                bfloat16_t *pdst = dst + (size_t)p * (size_t)nc4 * 8u;
                for (int g = 0; g < full_g; g++) {
                    float32x4_t va = vld1q_f32(xa + g * 4);
                    float32x4_t vb = xb ? vld1q_f32(xb + g * 4) : vld1q_f32(z4);
                    vst1q_bf16(pdst + (size_t)g * 8u, vcombine_bf16(vcvt_bf16_f32(va), vcvt_bf16_f32(vb)));
                }
                if (full_g < nc4) {
                    float fa[4] = { 0, 0, 0, 0 }, fb[4] = { 0, 0, 0, 0 };
                    for (int r = 0; r < 4 && full_g * 4 + r < C; r++) {
                        fa[r] = xa[full_g * 4 + r];
                        if (xb) fb[r] = xb[full_g * 4 + r];
                    }
                    vst1q_bf16(pdst + (size_t)full_g * 8u,
                               vcombine_bf16(vcvt_bf16_f32(vld1q_f32(fa)), vcvt_bf16_f32(vld1q_f32(fb))));
                }
            }
        }

        float m_cur[16], l_cur[16];
        for (int q = 0; q < qb; q++) { m_cur[q] = -1e30f; l_cur[q] = 0.0f; }
        memset(acc, 0, (size_t)qb * (size_t)C * sizeof(float));

        for (size_t j0 = 0u; j0 < N; j0 += 64u) {
            int jb = (int)((N - j0 < 64u) ? (N - j0) : 64u);
            int jb_pad = (jb + 3) & ~3;
            int nk4_p = jb_pad / 4;

            /* Pack K tile [jb, c_pad] to BF16 */
            for (int jj = 0; jj < jb; jj++) {
                const float *ks = c->K + (j0 + (size_t)jj) * (size_t)C;
                bfloat16_t  *kd = k_bf16 + (size_t)jj * (size_t)c_pad;
                int d = 0;
                for (; d + 8 <= C; d += 8) {
                    vst1q_bf16(kd + d, vcombine_bf16(vcvt_bf16_f32(vld1q_f32(ks + d)),
                                                     vcvt_bf16_f32(vld1q_f32(ks + d + 4))));
                }
                for (; d + 4 <= C; d += 4) vst1_bf16(kd + d, vcvt_bf16_f32(vld1q_f32(ks + d)));
                if (d < c_pad) {
                    float ft[4] = { 0, 0, 0, 0 };
                    for (int r = 0; r < 4 && d + r < C; r++) ft[r] = ks[d + r];
                    vst1_bf16(kd + d, vcvt_bf16_f32(vld1q_f32(ft)));
                }
            }

            /* Step 1: BFMMLA Q @ K^T * scale */
            int jj = 0;
            for (; jj + 4 <= jb; jj += 4) {
                const bfloat16_t *k0 = k_bf16 + (size_t)(jj + 0) * (size_t)c_pad;
                const bfloat16_t *k1 = k_bf16 + (size_t)(jj + 1) * (size_t)c_pad;
                const bfloat16_t *k2 = k_bf16 + (size_t)(jj + 2) * (size_t)c_pad;
                const bfloat16_t *k3 = k_bf16 + (size_t)(jj + 3) * (size_t)c_pad;
                for (int bi = 0; bi < n_qblks; bi++) {
                    float o0[8], o1[8], o2[8], o3[8];
                    tripi_bfmmla_4rows_m8(k0, k1, k2, k3,
                                          q_pairs + (size_t)bi * q_blk_stride,
                                          nc4, q_mp[bi], o0, o1, o2, o3);
                    for (int m = 0; m < q_mc[bi]; m++) {
                        int q = bi * 8 + m;
                        scores[q][jj + 0] = o0[m] * c->scale;
                        scores[q][jj + 1] = o1[m] * c->scale;
                        scores[q][jj + 2] = o2[m] * c->scale;
                        scores[q][jj + 3] = o3[m] * c->scale;
                    }
                }
            }
            if (jj < jb) {
                int rem = jb - jj;
                const bfloat16_t *k0 = k_bf16 + (size_t)(jj + 0) * (size_t)c_pad;
                const bfloat16_t *k1 = (rem > 1) ? k_bf16 + (size_t)(jj + 1) * (size_t)c_pad : k0;
                const bfloat16_t *k2 = (rem > 2) ? k_bf16 + (size_t)(jj + 2) * (size_t)c_pad : k0;
                for (int bi = 0; bi < n_qblks; bi++) {
                    float o0[8], o1[8], o2[8], o3[8];
                    tripi_bfmmla_4rows_m8(k0, k1, k2, k0,
                                          q_pairs + (size_t)bi * q_blk_stride,
                                          nc4, q_mp[bi], o0, o1, o2, o3);
                    float *outs[3] = { o0, o1, o2 };
                    for (int m = 0; m < q_mc[bi]; m++) {
                        int q = bi * 8 + m;
                        for (int r = 0; r < rem; r++) scores[q][jj + r] = outs[r][m] * c->scale;
                    }
                }
            }

            /* Step 2: FP32 online softmax + fast_exp */
            for (int q = 0; q < qb; q++) {
                float tmax = scores[q][0];
                for (int k = 1; k < jb; k++) if (scores[q][k] > tmax) tmax = scores[q][k];
                float m_new = (j0 == 0u) ? tmax : ((tmax > m_cur[q]) ? tmax : m_cur[q]);
                if (j0 > 0u && m_new > m_cur[q]) {
                    float corr = expf(m_cur[q] - m_new);
                    l_cur[q] *= corr;
                    float *aq = acc + (size_t)q * (size_t)C;
                    float32x4_t vc = vdupq_n_f32(corr);
                    int d = 0;
                    for (; d + 4 <= C; d += 4) vst1q_f32(aq + d, vmulq_f32(vld1q_f32(aq + d), vc));
                    for (; d < C; d++) aq[d] *= corr;
                }
                m_cur[q] = m_new;
                float32x4_t vm = vdupq_n_f32(m_cur[q]);
                float32x4_t vs = vdupq_n_f32(0.0f);
                int k = 0;
                for (; k + 4 <= jb; k += 4) {
                    float32x4_t ew = tripi_fast_exp_f32x4(vsubq_f32(vld1q_f32(scores[q] + k), vm));
                    vst1q_f32(scores[q] + k, ew);
                    vs = vaddq_f32(vs, ew);
                }
                float tsum = vaddvq_f32(vs);
                for (; k < jb; k++) {
                    float ew = expf(scores[q][k] - m_cur[q]);
                    scores[q][k] = ew;
                    tsum += ew;
                }
                for (; k < jb_pad; k++) scores[q][k] = 0.0f;
                l_cur[q] += tsum;
            }

            /* Pack P[qb, jb_pad] into BF16 pair layout */
            for (int bi = 0; bi < n_qblks; bi++) {
                for (int p = 0; p < q_mp[bi]; p++) {
                    int qa = bi * 8 + 2 * p;
                    int qbx = qa + 1;
                    bfloat16_t *pdst = p_pairs[bi] + (size_t)p * (size_t)nk4_p * 8u;
                    for (int g = 0; g < nk4_p; g++) {
                        float32x4_t va = vld1q_f32(scores[qa] + g * 4);
                        float32x4_t vb = (qbx < qb) ? vld1q_f32(scores[qbx] + g * 4) : vld1q_f32(z4);
                        vst1q_bf16(pdst + (size_t)g * 8u, vcombine_bf16(vcvt_bf16_f32(va), vcvt_bf16_f32(vb)));
                    }
                }
            }

            /* Transpose V[jb, C] -> v_t_bf16[C, jb_pad] using 4x4 NEON transpose */
            int d = 0;
            for (; d + 4 <= C; d += 4) {
                int k = 0;
                for (; k + 4 <= jb; k += 4) {
                    const float *v0 = c->V + (j0 + (size_t)(k + 0)) * (size_t)C + d;
                    const float *v1 = c->V + (j0 + (size_t)(k + 1)) * (size_t)C + d;
                    const float *v2 = c->V + (j0 + (size_t)(k + 2)) * (size_t)C + d;
                    const float *v3 = c->V + (j0 + (size_t)(k + 3)) * (size_t)C + d;
                    float32x4_t a0 = vld1q_f32(v0), a1 = vld1q_f32(v1);
                    float32x4_t a2 = vld1q_f32(v2), a3 = vld1q_f32(v3);
                    float32x4_t t0 = vtrn1q_f32(a0, a1), t1 = vtrn2q_f32(a0, a1);
                    float32x4_t t2 = vtrn1q_f32(a2, a3), t3 = vtrn2q_f32(a2, a3);
                    float32x4_t r0 = vcombine_f32(vget_low_f32(t0), vget_low_f32(t2));
                    float32x4_t r1 = vcombine_f32(vget_low_f32(t1), vget_low_f32(t3));
                    float32x4_t r2 = vcombine_f32(vget_high_f32(t0), vget_high_f32(t2));
                    float32x4_t r3 = vcombine_f32(vget_high_f32(t1), vget_high_f32(t3));
                    vst1_bf16(v_t_bf16 + (size_t)(d + 0) * (size_t)jb_pad + k, vcvt_bf16_f32(r0));
                    vst1_bf16(v_t_bf16 + (size_t)(d + 1) * (size_t)jb_pad + k, vcvt_bf16_f32(r1));
                    vst1_bf16(v_t_bf16 + (size_t)(d + 2) * (size_t)jb_pad + k, vcvt_bf16_f32(r2));
                    vst1_bf16(v_t_bf16 + (size_t)(d + 3) * (size_t)jb_pad + k, vcvt_bf16_f32(r3));
                }
                if (k < jb_pad) {
                    for (int r = 0; r < 4; r++) {
                        float ft[4] = { 0, 0, 0, 0 };
                        for (int t = 0; t < 4 && k + t < jb; t++) {
                            ft[t] = c->V[(j0 + (size_t)(k + t)) * (size_t)C + (size_t)(d + r)];
                        }
                        vst1_bf16(v_t_bf16 + (size_t)(d + r) * (size_t)jb_pad + k, vcvt_bf16_f32(vld1q_f32(ft)));
                    }
                }
            }
            for (; d < C; d++) {
                for (int k = 0; k < jb_pad; k += 4) {
                    float ft[4] = { 0, 0, 0, 0 };
                    for (int t = 0; t < 4 && k + t < jb; t++) {
                        ft[t] = c->V[(j0 + (size_t)(k + t)) * (size_t)C + (size_t)d];
                    }
                    vst1_bf16(v_t_bf16 + (size_t)d * (size_t)jb_pad + k, vcvt_bf16_f32(vld1q_f32(ft)));
                }
            }

            /* Step 3: BFMMLA P @ V -> accumulate into acc[q][0..C-1] */
            d = 0;
            for (; d + 4 <= C; d += 4) {
                const bfloat16_t *vt0 = v_t_bf16 + (size_t)(d + 0) * (size_t)jb_pad;
                const bfloat16_t *vt1 = v_t_bf16 + (size_t)(d + 1) * (size_t)jb_pad;
                const bfloat16_t *vt2 = v_t_bf16 + (size_t)(d + 2) * (size_t)jb_pad;
                const bfloat16_t *vt3 = v_t_bf16 + (size_t)(d + 3) * (size_t)jb_pad;
                for (int bi = 0; bi < n_qblks; bi++) {
                    float o0[8], o1[8], o2[8], o3[8];
                    tripi_bfmmla_4rows_m8(vt0, vt1, vt2, vt3, p_pairs[bi], nk4_p, q_mp[bi],
                                          o0, o1, o2, o3);
                    for (int m = 0; m < q_mc[bi]; m++) {
                        float *aq = acc + (size_t)(bi * 8 + m) * (size_t)C + d;
                        aq[0] += o0[m]; aq[1] += o1[m]; aq[2] += o2[m]; aq[3] += o3[m];
                    }
                }
            }
            if (d < C) {
                int rem = C - d;
                const bfloat16_t *vt0 = v_t_bf16 + (size_t)(d + 0) * (size_t)jb_pad;
                const bfloat16_t *vt1 = (rem > 1) ? v_t_bf16 + (size_t)(d + 1) * (size_t)jb_pad : vt0;
                const bfloat16_t *vt2 = (rem > 2) ? v_t_bf16 + (size_t)(d + 2) * (size_t)jb_pad : vt0;
                for (int bi = 0; bi < n_qblks; bi++) {
                    float o0[8], o1[8], o2[8], o3[8];
                    tripi_bfmmla_4rows_m8(vt0, vt1, vt2, vt0, p_pairs[bi], nk4_p, q_mp[bi],
                                          o0, o1, o2, o3);
                    float *outs[3] = { o0, o1, o2 };
                    for (int m = 0; m < q_mc[bi]; m++) {
                        float *aq = acc + (size_t)(bi * 8 + m) * (size_t)C + d;
                        for (int r = 0; r < rem; r++) aq[r] += outs[r][m];
                    }
                }
            }
        }

        for (int q = 0; q < qb; q++) {
            float inv_l = (l_cur[q] > 0.0f) ? (1.0f / l_cur[q]) : 0.0f;
            const float *aq = acc + (size_t)q * (size_t)C;
            size_t col = i0 + (size_t)q;
            for (int ch = 0; ch < C; ch++) c->O[(size_t)ch * N + col] = aq[ch] * inv_l;
        }
    }

    free(acc);
    free(q_pairs);
    free(k_bf16);
    free(v_t_bf16);
}
#endif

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
    float *proj_out = wvae_alloc_f32(frame_elems);
    if (!xn || !qkv || !Q || !K || !V || !proj_out) {
        free(xn); free(qkv); free(Q); free(K); free(V);
        free(proj_out); free(x);
        return NULL;
    }

    const float scale = 1.0f / sqrtf((float)C);
#if WAN_VAE_HAS_BFMMLA
    bool use_bf16_attn = (N >= 32u && C >= 32);
    if (use_bf16_attn) {
        const char *env = getenv("TRIPI_WAN_VAE_ATTN_BF16");
        if (env && (strcmp(env, "0") == 0 || strcmp(env, "off") == 0)) use_bf16_attn = false;
    }
#endif

    for (int t = 0; t < T; t++) {
        float *xt = x + (size_t)t * frame_elems;
        run_wan_rms_tchw(exec, xn, xt, a->norm_g, 1, C, H, W, false);
        if (run_conv2d_slice(exec, qkv, xn, &a->to_qkv.t_slice[0], a->to_qkv.b, H, W) != 0) {
            free(xn); free(qkv); free(Q); free(K); free(V);
            free(proj_out); free(x);
            return NULL;
        }

        {
            WvaeQkvSplitCtx sctx = { qkv, Q, K, V, C, N };
            if (exec && N >= 256u) tripi_executor_dispatch(exec, wvae_qkv_split_task, &sctx);
            else wvae_qkv_split_task(0, 1, &sctx);
        }

        {
            _Atomic int attn_oom = 0;
            WvaeMidAttnCtx actx = { Q, K, V, xn, C, N, scale, &attn_oom, exec };
#if WAN_VAE_HAS_BFMMLA
            if (use_bf16_attn) {
                if (exec && N >= 32u) tripi_executor_dispatch(exec, wvae_mid_attn_bf16_task, &actx);
                else wvae_mid_attn_bf16_task(0, 1, &actx);
            } else
#endif
            {
                if (exec && N >= 16u) tripi_executor_dispatch(exec, wvae_mid_attn_f32_task, &actx);
                else wvae_mid_attn_f32_task(0, 1, &actx);
            }
            if (atomic_load_explicit(&attn_oom, memory_order_relaxed) != 0) {
                free(xn); free(qkv); free(Q); free(K); free(V);
                free(proj_out); free(x);
                return NULL;
            }
        }

        if (run_conv2d_slice(exec, proj_out, xn, &a->proj.t_slice[0], a->proj.b, H, W) != 0) {
            free(xn); free(qkv); free(Q); free(K); free(V);
            free(proj_out); free(x);
            return NULL;
        }
        run_wvae_add_inplace(exec, xt, proj_out, frame_elems);
    }

    free(xn); free(qkv); free(Q); free(K); free(V);
    free(proj_out);
    return x;
}

typedef struct {
    float       *dst;
    const float *src;
    int          C;
    int          H;
    int          W;
} WvaeUpsample2xCtx;

static void wvae_upsample_2x_task(int tid, int nt, void *arg) {
    const WvaeUpsample2xCtx *ctx = (const WvaeUpsample2xCtx *)arg;
    const int c0 = (tid * ctx->C) / nt;
    const int c1 = ((tid + 1) * ctx->C) / nt;
    const int H = ctx->H, W = ctx->W;
    const int H2 = H * 2, W2 = W * 2;
    for (int c = c0; c < c1; c++) {
        const float *sp = ctx->src + (size_t)c * (size_t)H * (size_t)W;
        float       *dp = ctx->dst + (size_t)c * (size_t)H2 * (size_t)W2;
        for (int y = 0; y < H; y++) {
            const float *srow = sp + (size_t)y * (size_t)W;
            float *drow0 = dp + (size_t)(2 * y) * (size_t)W2;
            float *drow1 = dp + (size_t)(2 * y + 1) * (size_t)W2;
            int x = 0;
#if WAN_VAE_HAS_NEON
            for (; x + 4 <= W; x += 4) {
                float32x4_t v = vld1q_f32(srow + x);
                float32x4_t lo = vzip1q_f32(v, v);
                float32x4_t hi = vzip2q_f32(v, v);
                vst1q_f32(drow0 + 2 * x,     lo);
                vst1q_f32(drow0 + 2 * x + 4, hi);
                vst1q_f32(drow1 + 2 * x,     lo);
                vst1q_f32(drow1 + 2 * x + 4, hi);
            }
#endif
            for (; x < W; x++) {
                float v = srow[x];
                drow0[2 * x]     = v;
                drow0[2 * x + 1] = v;
                drow1[2 * x]     = v;
                drow1[2 * x + 1] = v;
            }
        }
    }
}

static void upsample_nearest_2x_frame(TriPiExecutor *exec,
                                      float *dst, const float *src,
                                      int C, int H, int W) {
    WvaeUpsample2xCtx ctx = { dst, src, C, H, W };
    if (exec && C >= 8 && (size_t)C * (size_t)H * (size_t)W >= 4096u) {
        tripi_executor_dispatch(exec, wvae_upsample_2x_task, &ctx);
    } else {
        wvae_upsample_2x_task(0, 1, &ctx);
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
        upsample_nearest_2x_frame(exec, up_frame, x + (size_t)t * frame_in, in_c, H, W);
        if (run_conv2d_slice(exec,
                             out + (size_t)t * (size_t)out_c * HW2,
                             up_frame,
                             &ub->upsample_conv.t_slice[0], ub->upsample_conv.b,
                             H2, W2) != 0) {
            free(up_frame);
            free(out);
            free(x);
            return NULL;
        }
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

static TriPiVideoError wan21_vae_decode_impl(const TriPiWan21Vae *vae,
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
    TriPiExecAffGuard aff;
    memset(&aff, 0, sizeof(aff));
    if (vae && vae->caller_cpu >= 0) tripi_executor_aff_guard_enter(vae->caller_cpu, &aff);
    TriPiVideoError rc = wan21_vae_decode_impl(vae, latents_cthw, lat_t, lat_h, lat_w,
                                               opts_in, out_rgb_f32_thwc, out_rgb_u8_thwc, err, err_cap);
    if (aff.active) tripi_executor_aff_guard_leave(&aff);
    return rc;
}
