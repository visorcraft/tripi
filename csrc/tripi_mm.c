/*
 * tripi_mm.c - Pure-C Multimodal Vision Encoder, Scoped Video Demuxers,
 *              Pipelined Linlon VPU -> ViT Runner, and Token/Embedding Splice.
 */
#define _GNU_SOURCE

#include "tripi_backend_bind.h"
#include "tripi_mm.h"
#include "tripi_paths.h"

#include <ctype.h>
#include <dlfcn.h>
#include <errno.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#if defined(__aarch64__) && defined(__linux__)
#include <sys/auxv.h>
#endif

#include "tripi_hash.h"
#include "tripi_v4.h"
#include "tripi_v4_families.h"
#include "tripi_cpu_topo.h"
#include "tripi_vision.h"
#include "tripi_vpu.h"

#define STB_IMAGE_STATIC
#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_STDIO
#define STBI_ONLY_PNG
#define STBI_ONLY_JPEG
#define STBI_ONLY_BMP
#define STBI_ONLY_PNM
#define STBI_ONLY_GIF
#define STBI_ONLY_TGA
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wimplicit-fallthrough"
#pragma GCC diagnostic ignored "-Wunused-but-set-variable"
#include "third_party/stb_image.h"
#pragma GCC diagnostic pop

unsigned char *tripi_stbi_load_from_memory(const unsigned char *buffer, int len,
                                           int *x, int *y, int *channels_in_file,
                                           int desired_channels) {
    return stbi_load_from_memory(buffer, len, x, y, channels_in_file, desired_channels);
}

#define MM_MAX_IMG_DIM 16384

#define MM_GGML_TYPE_BF16 30

bool tripi_mm_cpu_has_bfmmla(void) {
#if defined(__ARM_FEATURE_BF16_VECTOR_ARITHMETIC) && defined(__aarch64__) && defined(__linux__)
#ifndef HWCAP2_BF16
#define HWCAP2_BF16 (1UL << 14)
#endif
    return (getauxval(AT_HWCAP2) & HWCAP2_BF16) != 0UL;
#else
    return false;
#endif
}

int tripi_mm_dominant_ggml_type(const int *types, size_t n) {
    if (!types || n == 0u) return -1;
    int    best   = types[0];
    size_t best_n = 0u;
    for (size_t i = 0; i < n; i++) {
        bool seen = false;
        for (size_t j = 0; j < i; j++) {
            if (types[j] == types[i]) { seen = true; break; }
        }
        if (seen) continue;
        size_t cnt = 0u;
        for (size_t j = i; j < n; j++) cnt += (types[j] == types[i]) ? 1u : 0u;
        if (cnt > best_n) { best = types[i]; best_n = cnt; }
    }
    return best;
}

float tripi_mm_resolve_vis_gpu_frac(float requested, int vit_weight_ggml_type, bool cpu_bfmmla) {
    if (!isfinite(requested)) return 0.0f;
    if (requested >= 0.0f) return (requested == 0.0f) ? 0.0f : requested;
    if (vit_weight_ggml_type == MM_GGML_TYPE_BF16 && cpu_bfmmla) return 0.0f;
    return TRIPI_MM_VIS_GPU_FRAC_DEFAULT;
}

/* Dominant GGML type of the ViT block linears (attention, FFN, and LFM3 Conv2d projections). */
static int mm_vit_weight_type(const TriPiVisLayer *layers, int n_layers) {
    if (!layers || n_layers <= 0) return -1;
    size_t cap = (size_t)n_layers * 12u;
    int *types = (int *)malloc(cap * sizeof(int));
    if (!types) return -1;
    size_t n = 0u;
    for (int l = 0; l < n_layers; l++) {
        const TriPiVisLayer *ly = &layers[l];
        const TriPiVisLinear *lin[] = {
            &ly->qkv, &ly->q, &ly->k, &ly->v, &ly->o, &ly->ff_gate, &ly->ff_up, &ly->ff_down,
            &ly->conv2d_in_proj, &ly->conv2d_out_proj,
        };
        for (size_t i = 0; i < sizeof(lin) / sizeof(lin[0]) && n < cap; i++) {
            if (lin[i]->w) types[n++] = lin[i]->fmt;
        }
    }
    int t = tripi_mm_dominant_ggml_type(types, n);
    free(types);
    return t;
}

unsigned char *tripi_mm_decode_rgb8_memory(const unsigned char *raw, size_t raw_len,
                                           int *out_w, int *out_h,
                                           char *err_buf, size_t err_cap) {
    if (out_w) *out_w = 0;
    if (out_h) *out_h = 0;
    if (!raw || raw_len == 0u || raw_len > (size_t)INT_MAX) {
        if (err_buf && err_cap > 0u) snprintf(err_buf, err_cap, "empty or oversized image payload");
        return NULL;
    }
    int info_w = 0, info_h = 0, info_c = 0;
    int has_info = stbi_info_from_memory(raw, (int)raw_len, &info_w, &info_h, &info_c);
    int want_ch = (!has_info || info_c == 2 || info_c == 4) ? 4 : 3;

    int iw = 0, ih = 0, ic = 0;
    stbi_uc *rgb = tripi_stbi_load_from_memory(raw, (int)raw_len, &iw, &ih, &ic, want_ch);
    if (!rgb || iw <= 0 || ih <= 0 || iw > MM_MAX_IMG_DIM || ih > MM_MAX_IMG_DIM) {
        if (rgb) tripi_stbi_image_free(rgb);
        if (err_buf && err_cap > 0u) {
            snprintf(err_buf, err_cap, "failed to decode image (%s)",
                     tripi_stbi_failure_reason() ? tripi_stbi_failure_reason() : "corrupt");
        }
        return NULL;
    }
    if (want_ch == 4) {
        /* Composite transparent/translucent inputs (RGBA, LA, PNG tRNS, GIF) onto white
         * (255,255,255) so transparent backgrounds never turn solid black on Gemma-4/ViTs.
         * Opaque pixels (a == 255) copy RGB verbatim in-place. */
        tripi_mm_composite_rgba_white_inplace(rgb, (size_t)iw * (size_t)ih);
    }
    if (out_w) *out_w = iw;
    if (out_h) *out_h = ih;
    return rgb;
}

void tripi_stbi_image_free(void *retval_from_stbi_load) {
    stbi_image_free(retval_from_stbi_load);
}

const char *tripi_stbi_failure_reason(void) {
    return stbi_failure_reason();
}

#define MM_CACHE_SLOTS 16
#define MM_PIPE_SLOTS  3

static void set_err(char *buf, size_t cap, const char *fmt, ...) {
    if (!buf || cap == 0) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, cap, fmt, ap);
    va_end(ap);
}

static double mono_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void *aligned64_alloc(size_t nbytes) {
    if (nbytes == 0) nbytes = 64;
    size_t sz = (nbytes + 63u) & ~63u;
    void *p = NULL;
    if (posix_memalign(&p, 64, sz) != 0) return NULL;
    return p;
}

static uint16_t rd_be16(const uint8_t *p) {
    return (uint16_t)(((uint16_t)p[0] << 8) | (uint16_t)p[1]);
}
static uint32_t rd_be32(const uint8_t *p) {
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | (uint32_t)p[3];
}
static uint64_t rd_be64(const uint8_t *p) {
    return ((uint64_t)rd_be32(p) << 32) | (uint64_t)rd_be32(p + 4);
}
static uint16_t rd_le16(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}
static uint32_t rd_le32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
static uint64_t rd_le64(const uint8_t *p) {
    return (uint64_t)rd_le32(p) | ((uint64_t)rd_le32(p + 4) << 32);
}

static void pin_a520_thread(void) {
#ifdef __linux__
    cpu_set_t set;
    CPU_ZERO(&set);
    const TriPiCpuTopo *topo = tripi_cpu_topo();
    if (topo->valid) {
        for (int i = 1; i < 4 && i < topo->n_little; i++) CPU_SET(topo->little[i], &set);
    } else {
        CPU_SET(2, &set);
        CPU_SET(3, &set);
        CPU_SET(4, &set);
    }
    (void)pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
#endif
}

/* ============================================================================
 * Dynamic Library Symbols (libtripi_vision.so + libtripi_vpu.so)
 * ============================================================================ */
typedef int  (*fn_vis_encode_t)(const TriPiVisSpec *, const float *, int, int, float *, int);
typedef int  (*fn_vis_gpu_attach_ex_t)(TriPiVisSpec *, const char *, float, int, int);
typedef void (*fn_vis_gpu_detach_t)(TriPiVisSpec *);

typedef TriPiVpuDecoder *(*fn_vpu_open_t)(const char *, uint32_t, uint32_t, uint32_t, uint32_t);
typedef void (*fn_vpu_close_t)(TriPiVpuDecoder *);
typedef int  (*fn_vpu_decode_ex_t)(TriPiVpuDecoder *, const uint8_t *, size_t, uint64_t, int, TriPiVpuFrame *);
typedef int  (*fn_vpu_acquire_t)(TriPiVpuDecoder *, int, uint32_t);
typedef int  (*fn_vpu_release_gen_t)(TriPiVpuDecoder *, int, uint32_t);
typedef int  (*fn_vpu_frame_to_chw_t)(const TriPiVpuFrame *, float *, int, int, const float[3], const float[3]);
typedef void (*fn_vpu_rgb8_to_chw_t)(const uint8_t *, int, int, int, float *, int, int, const float[3], const float[3]);

typedef struct {
    bool     valid;
    char     key_hex[TRIPI_SHA256_HEX];
    uint64_t lru_tick;
    float   *embeds;
    int      n_tokens;
    int      proj_dim;
    int      img_w;
    int      img_h;
    int      n_frames;
    uint64_t frame_pts_us[TRIPI_MM_MAX_FRAMES];
    int      slice_rows;
    int      slice_cols;
    int      n_tiles;
    int      tile_tok_counts[TRIPI_MM_MAX_TILES];
    int      tile_grid_h[TRIPI_MM_MAX_TILES];
    int      tile_grid_w[TRIPI_MM_MAX_TILES];
    int      decoded_w;
    int      decoded_h;
    uint8_t  decoded_rgb8_sha256[TRIPI_SHA256_BYTES];
} MmCacheSlot;

typedef struct {
    void **ptrs;
    size_t len;
    size_t cap;
} KeepList;

static void keep_push(KeepList *k, void *p) {
    if (!p) return;
    if (k->len == k->cap) {
        size_t nc = k->cap ? k->cap * 2u : 64u;
        void **np = (void **)realloc(k->ptrs, nc * sizeof(void *));
        if (!np) return;
        k->ptrs = np;
        k->cap  = nc;
    }
    k->ptrs[k->len++] = p;
}

static void keep_free(KeepList *k) {
    for (size_t i = 0; i < k->len; i++) free(k->ptrs[i]);
    free(k->ptrs);
    k->ptrs = NULL;
    k->len = k->cap = 0;
}

struct TriPiMmContext {
    TriPiGguf     *gguf;
    TriPiVisSpec   spec;
    TriPiVisLayer *layers;
    KeepList       keep;
    float          mean[3];
    float          std[3];
    int            default_vision_size;
    TriPiMmInfo    info;

    void                  *dl_vis;
    fn_vis_encode_t        fn_vis_encode;
    fn_vis_gpu_attach_ex_t fn_vis_gpu_attach_ex;
    fn_vis_gpu_detach_t    fn_vis_gpu_detach;

    void                  *dl_vpu;
    fn_vpu_open_t          fn_vpu_open;
    fn_vpu_close_t         fn_vpu_close;
    fn_vpu_decode_ex_t     fn_vpu_decode_ex;
    fn_vpu_acquire_t       fn_vpu_acquire;
    fn_vpu_release_gen_t   fn_vpu_release_gen;
    fn_vpu_frame_to_chw_t  fn_vpu_frame_to_chw;
    fn_vpu_rgb8_to_chw_t   fn_vpu_rgb8_to_chw;

    pthread_mutex_t        mu;
    pthread_mutex_t        cache_mu;
    MmCacheSlot            cache[MM_CACHE_SLOTS];
    uint64_t               cache_clock;
    _Atomic bool           vision_cache_enabled;
};

/* ============================================================================
 * 1. Base64 / URL / Media Loader
 * ============================================================================ */
static int b64_val(unsigned char c) {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+' || c == '-') return 62;
    if (c == '/' || c == '_') return 63;
    return -1;
}

static int base64_decode(const char *src, size_t src_len, size_t max_bytes,
                         uint8_t **out_buf, size_t *out_len) {
    size_t est = (src_len * 3u) / 4u + 4u;
    if (est > max_bytes + 4096u) return -EMSGSIZE;
    uint8_t *buf = (uint8_t *)malloc(est);
    if (!buf) return -ENOMEM;

    size_t olen = 0;
    uint32_t acc = 0;
    int bits = 0;
    for (size_t i = 0; i < src_len; i++) {
        unsigned char c = (unsigned char)src[i];
        if (c == '=' || isspace(c)) continue;
        int v = b64_val(c);
        if (v < 0) { free(buf); return -EINVAL; }
        acc = (acc << 6) | (uint32_t)v;
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            if (olen >= max_bytes) { free(buf); return -EMSGSIZE; }
            buf[olen++] = (uint8_t)((acc >> bits) & 0xFFu);
        }
    }
    if (olen == 0) { free(buf); return -EINVAL; }
    *out_buf = buf;
    *out_len = olen;
    return 0;
}

static int hex_nibble(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

static void percent_decode(const char *src, size_t len, char *dst, size_t cap) {
    size_t o = 0;
    for (size_t i = 0; i < len && o + 1u < cap; i++) {
        if (src[i] == '%' && i + 2u < len) {
            int h0 = hex_nibble(src[i + 1]), h1 = hex_nibble(src[i + 2]);
            if (h0 >= 0 && h1 >= 0) {
                dst[o++] = (char)((h0 << 4) | h1);
                i += 2u;
                continue;
            }
        }
        dst[o++] = src[i];
    }
    dst[o] = '\0';
}

static void extract_ext_lower(const char *path, char *out_ext, size_t cap) {
    if (!out_ext || cap == 0) return;
    out_ext[0] = '\0';
    if (!path) return;
    const char *slash = strrchr(path, '/');
    const char *dot   = strrchr(path, '.');
    if (!dot || (slash && dot < slash)) return;
    size_t n = strlen(dot);
    if (n >= cap) n = cap - 1u;
    for (size_t i = 0; i < n; i++) out_ext[i] = (char)tolower((unsigned char)dot[i]);
    out_ext[n] = '\0';
}

int tripi_mm_load_url(const char *url, size_t max_bytes,
                      uint8_t **out_bytes, size_t *out_len,
                      char *out_mime, size_t mime_cap,
                      char *out_ext, size_t ext_cap,
                      char *err_buf, size_t err_cap) {
    if (out_bytes) *out_bytes = NULL;
    if (out_len)   *out_len   = 0;
    if (out_mime && mime_cap > 0) out_mime[0] = '\0';
    if (out_ext && ext_cap > 0)   out_ext[0]  = '\0';
    if (!url || !out_bytes || !out_len) { set_err(err_buf, err_cap, "empty media URL"); return -EINVAL; }
    if (max_bytes == 0) max_bytes = TRIPI_MM_MAX_MEDIA_BYTES;

    while (*url && isspace((unsigned char)*url)) url++;
    size_t ulen = strlen(url);
    while (ulen > 0 && isspace((unsigned char)url[ulen - 1u])) ulen--;
    if (ulen == 0) { set_err(err_buf, err_cap, "empty media URL"); return -EINVAL; }

    /* 1. data:[<mediatype>][;base64],<data> */
    if (ulen >= 5u && strncasecmp(url, "data:", 5u) == 0) {
        const char *comma = memchr(url + 5u, ',', ulen - 5u);
        if (!comma) { set_err(err_buf, err_cap, "malformed data: URI (missing comma)"); return -EINVAL; }
        size_t meta_len = (size_t)(comma - (url + 5u));
        bool is_b64 = false;
        const char *semi = memchr(url + 5u, ';', meta_len);
        size_t mime_len = semi ? (size_t)(semi - (url + 5u)) : meta_len;
        if (out_mime && mime_cap > 0) {
            size_t cl = (mime_len < mime_cap - 1u) ? mime_len : (mime_cap - 1u);
            for (size_t i = 0; i < cl; i++) out_mime[i] = (char)tolower((unsigned char)url[5u + i]);
            out_mime[cl] = '\0';
        }
        if (semi) {
            char params[128];
            size_t pl = meta_len - mime_len;
            if (pl >= sizeof(params)) pl = sizeof(params) - 1u;
            memcpy(params, semi, pl);
            params[pl] = '\0';
            for (size_t i = 0; i < pl; i++) params[i] = (char)tolower((unsigned char)params[i]);
            if (strstr(params, ";base64") != NULL) is_b64 = true;
        }
        const char *payload = comma + 1;
        size_t pay_len = ulen - (size_t)(payload - url);
        if (pay_len == 0) { set_err(err_buf, err_cap, "empty data: URI payload"); return -EINVAL; }
        if (is_b64) {
            int rc = base64_decode(payload, pay_len, max_bytes, out_bytes, out_len);
            if (rc != 0) set_err(err_buf, err_cap, "invalid or oversized base64 data: URI (%d)", rc);
            return rc;
        }
        if (pay_len > max_bytes) { set_err(err_buf, err_cap, "data: URI exceeds size limit"); return -EMSGSIZE; }
        uint8_t *buf = (uint8_t *)malloc(pay_len + 1u);
        if (!buf) return -ENOMEM;
        percent_decode(payload, pay_len, (char *)buf, pay_len + 1u);
        size_t dl = strlen((char *)buf);
        if (dl == 0) { free(buf); set_err(err_buf, err_cap, "decoded data: URI empty"); return -EINVAL; }
        *out_bytes = buf;
        *out_len   = dl;
        return 0;
    }

    /* 2. Reject remote network schemes in offline Pure-C engine (file:// and local paths supported) */
    char path[2048];
    if (ulen >= 7u && strncasecmp(url, "file://", 7u) == 0) {
        const char *p = url + 7u;
        size_t plen = ulen - 7u;
        if (plen >= 9u && strncasecmp(p, "localhost/", 10u) == 0) {
            p += 9u;
            plen -= 9u;
        } else if (plen > 0 && p[0] != '/') {
            set_err(err_buf, err_cap, "remote file:// host not supported");
            return -ENOTSUP;
        }
        percent_decode(p, plen, path, sizeof(path));
    } else if (strstr(url, "://") != NULL) {
        set_err(err_buf, err_cap, "unsupported remote media URL scheme (use data: URI or local/file:// path)");
        return -ENOTSUP;
    } else {
        size_t cl = (ulen < sizeof(path) - 1u) ? ulen : (sizeof(path) - 1u);
        memcpy(path, url, cl);
        path[cl] = '\0';
    }

    struct stat st;
    if (stat(path, &st) != 0 || !S_ISREG(st.st_mode)) {
        set_err(err_buf, err_cap, "media file not found: %s", path);
        return -ENOENT;
    }
    if (st.st_size <= 0) {
        set_err(err_buf, err_cap, "media file is empty: %s", path);
        return -EINVAL;
    }
    if ((uint64_t)st.st_size > (uint64_t)max_bytes) {
        set_err(err_buf, err_cap, "media file exceeds size limit (%llu > %zu)",
                (unsigned long long)st.st_size, max_bytes);
        return -EMSGSIZE;
    }
    FILE *f = fopen(path, "rb");
    if (!f) { set_err(err_buf, err_cap, "cannot open media file: %s", path); return -errno; }
    uint8_t *buf = (uint8_t *)malloc((size_t)st.st_size);
    if (!buf) { fclose(f); return -ENOMEM; }
    size_t got = fread(buf, 1, (size_t)st.st_size, f);
    fclose(f);
    if (got != (size_t)st.st_size) {
        free(buf);
        set_err(err_buf, err_cap, "short read on media file: %s", path);
        return -EIO;
    }
    extract_ext_lower(path, out_ext, ext_cap);
    *out_bytes = buf;
    *out_len   = got;
    return 0;
}

/* ============================================================================
 * 2. Scoped Container Demuxers (Annex-B H.264/HEVC, IVF AV1/VP9/VP8, MP4)
 * ============================================================================ */
void tripi_mm_video_stream_free(TriPiVideoStream *vs) {
    if (!vs) return;
    if (vs->au_data) {
        for (int i = 0; i < vs->n_aus; i++) free(vs->au_data[i]);
        free(vs->au_data);
    }
    free(vs->au_len);
    free(vs->au_pts_us);
    free(vs->au_keyframe);
    memset(vs, 0, sizeof(*vs));
}

static int vs_push_au(TriPiVideoStream *vs, int *cap, const uint8_t *data, size_t len,
                      uint64_t pts_us, uint8_t is_key) {
    if (!data || len == 0) return 0;
    if (vs->n_aus >= *cap) {
        int nc = (*cap > 0) ? (*cap * 2) : 64;
        uint8_t **nd = (uint8_t **)realloc(vs->au_data, (size_t)nc * sizeof(uint8_t *));
        size_t   *nl = (size_t   *)realloc(vs->au_len,  (size_t)nc * sizeof(size_t));
        uint64_t *np = (uint64_t *)realloc(vs->au_pts_us, (size_t)nc * sizeof(uint64_t));
        uint8_t  *nk = (uint8_t  *)realloc(vs->au_keyframe, (size_t)nc * sizeof(uint8_t));
        if (!nd || !nl || !np || !nk) {
            if (nd) vs->au_data = nd;
            if (nl) vs->au_len  = nl;
            if (np) vs->au_pts_us = np;
            if (nk) vs->au_keyframe = nk;
            return -ENOMEM;
        }
        vs->au_data     = nd;
        vs->au_len      = nl;
        vs->au_pts_us   = np;
        vs->au_keyframe = nk;
        *cap            = nc;
    }
    uint8_t *cp = (uint8_t *)malloc(len);
    if (!cp) return -ENOMEM;
    memcpy(cp, data, len);
    int idx = vs->n_aus++;
    vs->au_data[idx]     = cp;
    vs->au_len[idx]      = len;
    vs->au_pts_us[idx]   = pts_us;
    vs->au_keyframe[idx] = is_key;
    return 0;
}

static int find_start_code(const uint8_t *d, size_t len, size_t pos, size_t *out_sc_pos, size_t *out_sc_len) {
    for (size_t i = pos; i + 3u <= len; i++) {
        if (d[i] == 0 && d[i + 1u] == 0) {
            if (d[i + 2u] == 1) { *out_sc_pos = i; *out_sc_len = 3u; return 1; }
            if (i + 4u <= len && d[i + 2u] == 0 && d[i + 3u] == 1) {
                *out_sc_pos = i; *out_sc_len = 4u; return 1;
            }
        }
    }
    return 0;
}

int tripi_mm_demux_annexb(const uint8_t *data, size_t len, uint32_t codec_fourcc,
                          uint32_t hint_w, uint32_t hint_h, TriPiVideoStream *out,
                          char *err_buf, size_t err_cap) {
    if (!out) return -EINVAL;
    memset(out, 0, sizeof(*out));
    if (!data || len < 6u) { set_err(err_buf, err_cap, "Annex-B stream too short"); return -EINVAL; }
    if (codec_fourcc != TRIPI_VPU_CODEC_H264 && codec_fourcc != TRIPI_VPU_CODEC_HEVC) {
        codec_fourcc = TRIPI_VPU_CODEC_H264;
    }
    bool is_hevc = (codec_fourcc == TRIPI_VPU_CODEC_HEVC);

    size_t sc_pos = 0, sc_len = 0;
    if (!find_start_code(data, len, 0, &sc_pos, &sc_len)) {
        set_err(err_buf, err_cap, "no Annex-B start code found");
        return -EINVAL;
    }

    out->codec_fourcc = codec_fourcc;
    out->width        = hint_w ? hint_w : 640u;
    out->height       = hint_h ? hint_h : 480u;

    /* Collect NALUs into access units (flushing when a new AU starts after a VCL slice) */
    uint8_t *ps_buf = NULL; size_t ps_len = 0, ps_cap = 0;
    uint8_t *au_buf = NULL; size_t au_len = 0, au_cap = 0;
    bool au_has_vcl = false, au_is_key = false, au_has_ps = false;
    int cap = 0;
    int rc = 0;

    size_t pos = sc_pos;
    while (pos < len) {
        size_t n_sc = 0, n_scl = 0;
        if (!find_start_code(data, len, pos, &n_sc, &n_scl)) break;
        size_t nalu_start = n_sc;
        size_t body_start = n_sc + n_scl;
        if (body_start >= len) break;
        size_t next_sc = len, next_scl = 0;
        if (find_start_code(data, len, body_start, &next_sc, &next_scl)) {
            pos = next_sc;
        } else {
            next_sc = len;
            pos = len;
        }
        size_t nalu_len = next_sc - nalu_start;
        uint8_t hdr = data[body_start];
        bool is_ps = false, is_aud = false, is_vcl = false, is_idr = false;
        if (is_hevc) {
            int nt = (hdr >> 1) & 0x3F;
            is_ps  = (nt == 32 || nt == 33 || nt == 34);
            is_aud = (nt == 35);
            is_idr = (nt >= 16 && nt <= 21);
            is_vcl = (nt <= 31);
        } else {
            int nt = hdr & 0x1F;
            is_ps  = (nt == 7 || nt == 8);
            is_aud = (nt == 9);
            is_idr = (nt == 5);
            is_vcl = (nt >= 1 && nt <= 5);
        }

        /* Cache parameter sets so keyframes always carry SPS/PPS/VPS */
        if (is_ps) {
            if (ps_len + nalu_len > ps_cap) {
                size_t nc = (ps_len + nalu_len + 256u) * 2u;
                uint8_t *np = (uint8_t *)realloc(ps_buf, nc);
                if (!np) { rc = -ENOMEM; break; }
                ps_buf = np; ps_cap = nc;
            }
            memcpy(ps_buf + ps_len, data + nalu_start, nalu_len);
            ps_len += nalu_len;
        }

        /* Start new AU if previous AU already has VCL and we hit AUD, PS, or new slice */
        bool start_new = au_has_vcl && (is_aud || is_ps || is_vcl);
        if (start_new && au_len > 0) {
            rc = vs_push_au(out, &cap, au_buf, au_len, (uint64_t)out->n_aus * 33333ULL, au_is_key ? 1u : 0u);
            if (rc != 0) break;
            au_len = 0; au_has_vcl = false; au_is_key = false; au_has_ps = false;
        }

        if (is_idr && !au_has_ps && ps_len > 0) {
            if (au_len + ps_len > au_cap) {
                size_t nc = (au_len + ps_len + 4096u) * 2u;
                uint8_t *na = (uint8_t *)realloc(au_buf, nc);
                if (!na) { rc = -ENOMEM; break; }
                au_buf = na; au_cap = nc;
            }
            memcpy(au_buf + au_len, ps_buf, ps_len);
            au_len += ps_len;
            au_has_ps = true;
        }

        if (au_len + nalu_len > au_cap) {
            size_t nc = (au_len + nalu_len + 4096u) * 2u;
            uint8_t *na = (uint8_t *)realloc(au_buf, nc);
            if (!na) { rc = -ENOMEM; break; }
            au_buf = na; au_cap = nc;
        }
        memcpy(au_buf + au_len, data + nalu_start, nalu_len);
        au_len += nalu_len;
        if (is_ps)  au_has_ps  = true;
        if (is_vcl) au_has_vcl = true;
        if (is_idr) au_is_key  = true;
    }

    if (rc == 0 && au_len > 0 && au_has_vcl) {
        rc = vs_push_au(out, &cap, au_buf, au_len, (uint64_t)out->n_aus * 33333ULL, au_is_key ? 1u : 0u);
    }
    free(ps_buf);
    free(au_buf);
    if (rc != 0 || out->n_aus == 0) {
        tripi_mm_video_stream_free(out);
        if (rc == 0) { set_err(err_buf, err_cap, "no video access units found in Annex-B stream"); return -EINVAL; }
        set_err(err_buf, err_cap, "OOM demuxing Annex-B stream");
        return rc;
    }
    return 0;
}

int tripi_mm_demux_ivf(const uint8_t *data, size_t len, TriPiVideoStream *out,
                       char *err_buf, size_t err_cap) {
    if (!out) return -EINVAL;
    memset(out, 0, sizeof(*out));
    if (!data || len < 32u || memcmp(data, "DKIF", 4u) != 0) {
        set_err(err_buf, err_cap, "invalid IVF header (missing DKIF magic)");
        return -EINVAL;
    }
    uint16_t ver = rd_le16(data + 4);
    uint16_t hsz = rd_le16(data + 6);
    if (ver != 0 || hsz < 32u || hsz > len) {
        set_err(err_buf, err_cap, "unsupported IVF version=%u or header size=%u", ver, hsz);
        return -EINVAL;
    }
    uint32_t fcc = rd_le32(data + 8);
    uint32_t codec = 0;
    if (memcmp(data + 8, "AV01", 4) == 0)      codec = TRIPI_VPU_CODEC_AV1;
    else if (memcmp(data + 8, "VP90", 4) == 0) codec = TRIPI_VPU_CODEC_VP9;
    else if (memcmp(data + 8, "VP80", 4) == 0) codec = TRIPI_VPU_CODEC_VP8;
    else {
        set_err(err_buf, err_cap, "unsupported IVF codec FourCC 0x%08x", fcc);
        return -ENOTSUP;
    }

    uint32_t w     = rd_le16(data + 12);
    uint32_t h     = rd_le16(data + 14);
    uint32_t rate  = rd_le32(data + 16);
    uint32_t scale = rd_le32(data + 20);
    if (w == 0 || h == 0 || w > MM_MAX_IMG_DIM || h > MM_MAX_IMG_DIM) {
        set_err(err_buf, err_cap, "invalid IVF dimensions %ux%u", w, h);
        return -EINVAL;
    }
    if (rate == 0) rate = 30;
    if (scale == 0) scale = 1;

    out->codec_fourcc = codec;
    out->width        = w;
    out->height       = h;

    int cap = 0;
    size_t pos = hsz;
    while (pos < len) {
        if (pos + 12u > len) {
            tripi_mm_video_stream_free(out);
            set_err(err_buf, err_cap, "truncated IVF frame header at offset %zu", pos);
            return -EINVAL;
        }
        uint32_t fsz = rd_le32(data + pos);
        uint64_t pts = rd_le64(data + pos + 4);
        pos += 12u;
        if (fsz == 0 || pos + (size_t)fsz > len) {
            tripi_mm_video_stream_free(out);
            set_err(err_buf, err_cap, "truncated IVF frame payload (size=%u at %zu/%zu)", fsz, pos, len);
            return -EINVAL;
        }
        uint64_t pts_us = (uint64_t)(((double)pts * (double)scale * 1e6) / (double)rate);
        int rc = vs_push_au(out, &cap, data + pos, fsz, pts_us, (out->n_aus == 0) ? 1u : 0u);
        if (rc != 0) { tripi_mm_video_stream_free(out); return rc; }
        pos += (size_t)fsz;
    }
    if (out->n_aus == 0) {
        tripi_mm_video_stream_free(out);
        set_err(err_buf, err_cap, "IVF container contains zero frames");
        return -EINVAL;
    }
    return 0;
}

/* Scoped MP4 box walker: strictly nonfragmented, unencrypted, single supported video track */
typedef struct {
    const uint8_t *base;
    size_t         len;
} Mp4Span;

static int mp4_next_box(const uint8_t *buf, size_t len, size_t *pos,
                        uint32_t *out_type, Mp4Span *out_pay) {
    if (*pos >= len) return 0;
    if (*pos + 8u > len) return -EINVAL;
    uint64_t bsz = rd_be32(buf + *pos);
    uint32_t bty = rd_be32(buf + *pos + 4);
    size_t hlen = 8u;
    if (bsz == 1u) {
        if (*pos + 16u > len) return -EINVAL;
        bsz  = rd_be64(buf + *pos + 8);
        hlen = 16u;
    } else if (bsz == 0u) {
        bsz = len - *pos;
    }
    if (bsz < hlen || *pos + bsz > len) return -EINVAL;
    *out_type    = bty;
    out_pay->base = buf + *pos + hlen;
    out_pay->len  = (size_t)(bsz - hlen);
    *pos += (size_t)bsz;
    return 1;
}

#define MP4_FOURCC(a,b,c,d) (((uint32_t)(a)<<24)|((uint32_t)(b)<<16)|((uint32_t)(c)<<8)|(uint32_t)(d))

typedef struct {
    bool     is_video;
    bool     encrypted;
    uint32_t codec_fourcc;
    uint32_t width;
    uint32_t height;
    uint32_t timescale;
    int      nalu_len_bytes;
    uint8_t *extradata;      /* Annex-B converted SPS/PPS/VPS */
    size_t   extradata_len;

    uint32_t *stts_cnt;
    uint32_t *stts_delta;
    uint32_t  n_stts;

    uint32_t *ctts_cnt;
    int32_t  *ctts_off;
    uint32_t  n_ctts;

    uint32_t *stsc_first;
    uint32_t *stsc_spc;
    uint32_t  n_stsc;

    uint32_t  stsz_def;
    uint32_t *stsz_sizes;
    uint32_t  n_samples;

    uint64_t *chunk_offs;
    uint32_t  n_chunks;

    uint32_t *stss_sync;
    uint32_t  n_stss;
} Mp4Track;

static void mp4_track_free(Mp4Track *t) {
    free(t->extradata);
    free(t->stts_cnt); free(t->stts_delta);
    free(t->ctts_cnt); free(t->ctts_off);
    free(t->stsc_first); free(t->stsc_spc);
    free(t->stsz_sizes);
    free(t->chunk_offs);
    free(t->stss_sync);
    memset(t, 0, sizeof(*t));
}

static int mp4_append_annexb_nalu(uint8_t **dst, size_t *len, size_t *cap,
                                  const uint8_t *nalu, size_t nlen) {
    if (*len + 4u + nlen > *cap) {
        size_t nc = (*len + 4u + nlen + 256u) * 2u;
        uint8_t *np = (uint8_t *)realloc(*dst, nc);
        if (!np) return -ENOMEM;
        *dst = np; *cap = nc;
    }
    (*dst)[(*len)++] = 0; (*dst)[(*len)++] = 0; (*dst)[(*len)++] = 0; (*dst)[(*len)++] = 1;
    memcpy(*dst + *len, nalu, nlen);
    *len += nlen;
    return 0;
}

static int parse_avcc(const uint8_t *d, size_t len, Mp4Track *tr) {
    if (len < 7u || d[0] != 1u) return -EINVAL;
    tr->nalu_len_bytes = (int)(d[4] & 0x03u) + 1;
    int n_sps = d[5] & 0x1Fu;
    size_t p = 6u;
    uint8_t *ed = NULL; size_t el = 0, ec = 0;
    for (int i = 0; i < n_sps; i++) {
        if (p + 2u > len) { free(ed); return -EINVAL; }
        uint16_t sl = rd_be16(d + p); p += 2u;
        if (p + sl > len) { free(ed); return -EINVAL; }
        if (mp4_append_annexb_nalu(&ed, &el, &ec, d + p, sl) != 0) { free(ed); return -ENOMEM; }
        p += sl;
    }
    if (p >= len) { free(ed); return -EINVAL; }
    int n_pps = d[p++];
    for (int i = 0; i < n_pps; i++) {
        if (p + 2u > len) { free(ed); return -EINVAL; }
        uint16_t pl = rd_be16(d + p); p += 2u;
        if (p + pl > len) { free(ed); return -EINVAL; }
        if (mp4_append_annexb_nalu(&ed, &el, &ec, d + p, pl) != 0) { free(ed); return -ENOMEM; }
        p += pl;
    }
    free(tr->extradata);
    tr->extradata     = ed;
    tr->extradata_len = el;
    return 0;
}

static int parse_hvcc(const uint8_t *d, size_t len, Mp4Track *tr) {
    if (len < 23u) return -EINVAL;
    tr->nalu_len_bytes = (int)(d[21] & 0x03u) + 1;
    int n_arr = d[22];
    size_t p = 23u;
    uint8_t *ed = NULL; size_t el = 0, ec = 0;
    for (int a = 0; a < n_arr; a++) {
        if (p + 3u > len) { free(ed); return -EINVAL; }
        uint16_t n_nal = rd_be16(d + p + 1);
        p += 3u;
        for (int i = 0; i < n_nal; i++) {
            if (p + 2u > len) { free(ed); return -EINVAL; }
            uint16_t nl = rd_be16(d + p); p += 2u;
            if (p + nl > len) { free(ed); return -EINVAL; }
            if (mp4_append_annexb_nalu(&ed, &el, &ec, d + p, nl) != 0) { free(ed); return -ENOMEM; }
            p += nl;
        }
    }
    free(tr->extradata);
    tr->extradata     = ed;
    tr->extradata_len = el;
    return 0;
}

static int mp4_parse_stbl(Mp4Span stbl, Mp4Track *tr) {
    size_t pos = 0;
    uint32_t ty = 0;
    Mp4Span pay;
    int r;
    while ((r = mp4_next_box(stbl.base, stbl.len, &pos, &ty, &pay)) == 1) {
        if (ty == MP4_FOURCC('s','t','s','d')) {
            if (pay.len < 8u) return -EINVAL;
            uint32_t cnt = rd_be32(pay.base + 4);
            size_t epos = 8u;
            for (uint32_t e = 0; e < cnt; e++) {
                uint32_t ety = 0; Mp4Span ep;
                if (mp4_next_box(pay.base, pay.len, &epos, &ety, &ep) != 1) return -EINVAL;
                if (ety == MP4_FOURCC('e','n','c','v') || ety == MP4_FOURCC('s','i','n','f')) {
                    tr->encrypted = true;
                    return 0;
                }
                if (ep.len < 78u) continue;
                tr->width  = rd_be16(ep.base + 24);
                tr->height = rd_be16(ep.base + 26);
                if (ety == MP4_FOURCC('a','v','c','1') || ety == MP4_FOURCC('a','v','c','3')) {
                    tr->codec_fourcc = TRIPI_VPU_CODEC_H264;
                } else if (ety == MP4_FOURCC('h','v','c','1') || ety == MP4_FOURCC('h','e','v','1')) {
                    tr->codec_fourcc = TRIPI_VPU_CODEC_HEVC;
                } else if (ety == MP4_FOURCC('a','v','0','1')) {
                    tr->codec_fourcc = TRIPI_VPU_CODEC_AV1;
                } else if (ety == MP4_FOURCC('v','p','0','9')) {
                    tr->codec_fourcc = TRIPI_VPU_CODEC_VP9;
                }
                size_t cpos = 78u;
                uint32_t cty = 0; Mp4Span cp;
                while (mp4_next_box(ep.base, ep.len, &cpos, &cty, &cp) == 1) {
                    if (cty == MP4_FOURCC('s','i','n','f') || cty == MP4_FOURCC('s','c','h','m')) {
                        tr->encrypted = true;
                        return 0;
                    }
                    if (cty == MP4_FOURCC('a','v','c','C')) {
                        if (parse_avcc(cp.base, cp.len, tr) != 0) return -EINVAL;
                    } else if (cty == MP4_FOURCC('h','v','c','C')) {
                        if (parse_hvcc(cp.base, cp.len, tr) != 0) return -EINVAL;
                    }
                }
            }
        } else if (ty == MP4_FOURCC('s','t','t','s')) {
            if (pay.len < 8u) return -EINVAL;
            uint32_t cnt = rd_be32(pay.base + 4);
            if (cnt > 1000000u || 8u + (size_t)cnt * 8u > pay.len) return -EINVAL;
            tr->stts_cnt   = (uint32_t *)malloc((size_t)cnt * sizeof(uint32_t));
            tr->stts_delta = (uint32_t *)malloc((size_t)cnt * sizeof(uint32_t));
            if (cnt > 0 && (!tr->stts_cnt || !tr->stts_delta)) return -ENOMEM;
            tr->n_stts = cnt;
            for (uint32_t i = 0; i < cnt; i++) {
                tr->stts_cnt[i]   = rd_be32(pay.base + 8u + (size_t)i * 8u);
                tr->stts_delta[i] = rd_be32(pay.base + 12u + (size_t)i * 8u);
            }
        } else if (ty == MP4_FOURCC('c','t','t','s')) {
            if (pay.len < 8u) return -EINVAL;
            uint32_t cnt = rd_be32(pay.base + 4);
            if (cnt > 1000000u || 8u + (size_t)cnt * 8u > pay.len) return -EINVAL;
            tr->ctts_cnt = (uint32_t *)malloc((size_t)cnt * sizeof(uint32_t));
            tr->ctts_off = (int32_t  *)malloc((size_t)cnt * sizeof(int32_t));
            if (cnt > 0 && (!tr->ctts_cnt || !tr->ctts_off)) return -ENOMEM;
            tr->n_ctts = cnt;
            for (uint32_t i = 0; i < cnt; i++) {
                tr->ctts_cnt[i] = rd_be32(pay.base + 8u + (size_t)i * 8u);
                tr->ctts_off[i] = (int32_t)rd_be32(pay.base + 12u + (size_t)i * 8u);
            }
        } else if (ty == MP4_FOURCC('s','t','s','c')) {
            if (pay.len < 8u) return -EINVAL;
            uint32_t cnt = rd_be32(pay.base + 4);
            if (cnt > 1000000u || 8u + (size_t)cnt * 12u > pay.len) return -EINVAL;
            tr->stsc_first = (uint32_t *)malloc((size_t)cnt * sizeof(uint32_t));
            tr->stsc_spc   = (uint32_t *)malloc((size_t)cnt * sizeof(uint32_t));
            if (cnt > 0 && (!tr->stsc_first || !tr->stsc_spc)) return -ENOMEM;
            tr->n_stsc = cnt;
            for (uint32_t i = 0; i < cnt; i++) {
                tr->stsc_first[i] = rd_be32(pay.base + 8u + (size_t)i * 12u);
                tr->stsc_spc[i]   = rd_be32(pay.base + 12u + (size_t)i * 12u);
            }
        } else if (ty == MP4_FOURCC('s','t','s','z')) {
            if (pay.len < 12u) return -EINVAL;
            tr->stsz_def  = rd_be32(pay.base + 4);
            tr->n_samples = rd_be32(pay.base + 8);
            if (tr->n_samples > 200000u) return -EMSGSIZE;
            if (tr->stsz_def == 0) {
                if (12u + (size_t)tr->n_samples * 4u > pay.len) return -EINVAL;
                tr->stsz_sizes = (uint32_t *)malloc((size_t)tr->n_samples * sizeof(uint32_t));
                if (tr->n_samples > 0 && !tr->stsz_sizes) return -ENOMEM;
                for (uint32_t i = 0; i < tr->n_samples; i++) {
                    tr->stsz_sizes[i] = rd_be32(pay.base + 12u + (size_t)i * 4u);
                }
            }
        } else if (ty == MP4_FOURCC('s','t','c','o')) {
            if (pay.len < 8u) return -EINVAL;
            uint32_t cnt = rd_be32(pay.base + 4);
            if (cnt > 200000u || 8u + (size_t)cnt * 4u > pay.len) return -EINVAL;
            tr->chunk_offs = (uint64_t *)malloc((size_t)cnt * sizeof(uint64_t));
            if (cnt > 0 && !tr->chunk_offs) return -ENOMEM;
            tr->n_chunks = cnt;
            for (uint32_t i = 0; i < cnt; i++) tr->chunk_offs[i] = rd_be32(pay.base + 8u + (size_t)i * 4u);
        } else if (ty == MP4_FOURCC('c','o','6','4')) {
            if (pay.len < 8u) return -EINVAL;
            uint32_t cnt = rd_be32(pay.base + 4);
            if (cnt > 200000u || 8u + (size_t)cnt * 8u > pay.len) return -EINVAL;
            tr->chunk_offs = (uint64_t *)malloc((size_t)cnt * sizeof(uint64_t));
            if (cnt > 0 && !tr->chunk_offs) return -ENOMEM;
            tr->n_chunks = cnt;
            for (uint32_t i = 0; i < cnt; i++) tr->chunk_offs[i] = rd_be64(pay.base + 8u + (size_t)i * 8u);
        } else if (ty == MP4_FOURCC('s','t','s','s')) {
            if (pay.len < 8u) return -EINVAL;
            uint32_t cnt = rd_be32(pay.base + 4);
            if (cnt > 200000u || 8u + (size_t)cnt * 4u > pay.len) return -EINVAL;
            tr->stss_sync = (uint32_t *)malloc((size_t)cnt * sizeof(uint32_t));
            if (cnt > 0 && !tr->stss_sync) return -ENOMEM;
            tr->n_stss = cnt;
            for (uint32_t i = 0; i < cnt; i++) tr->stss_sync[i] = rd_be32(pay.base + 8u + (size_t)i * 4u);
        }
    }
    return (r < 0) ? r : 0;
}

static int mp4_parse_trak(Mp4Span trak, Mp4Track *tr) {
    memset(tr, 0, sizeof(*tr));
    size_t pos = 0; uint32_t ty = 0; Mp4Span pay; int r;
    while ((r = mp4_next_box(trak.base, trak.len, &pos, &ty, &pay)) == 1) {
        if (ty != MP4_FOURCC('m','d','i','a')) continue;
        size_t mpos = 0; uint32_t mty = 0; Mp4Span mpay; int mr;
        while ((mr = mp4_next_box(pay.base, pay.len, &mpos, &mty, &mpay)) == 1) {
            if (mty == MP4_FOURCC('m','d','h','d')) {
                if (mpay.len >= 20u) {
                    uint8_t ver = mpay.base[0];
                    if (ver == 0) tr->timescale = rd_be32(mpay.base + 12);
                    else if (ver == 1 && mpay.len >= 28u) tr->timescale = rd_be32(mpay.base + 20);
                }
            } else if (mty == MP4_FOURCC('h','d','l','r')) {
                if (mpay.len >= 12u && rd_be32(mpay.base + 8) == MP4_FOURCC('v','i','d','e')) {
                    tr->is_video = true;
                }
            } else if (mty == MP4_FOURCC('m','i','n','f')) {
                size_t ipos = 0; uint32_t ity = 0; Mp4Span ipay; int ir;
                while ((ir = mp4_next_box(mpay.base, mpay.len, &ipos, &ity, &ipay)) == 1) {
                    if (ity == MP4_FOURCC('s','t','b','l')) {
                        int src = mp4_parse_stbl(ipay, tr);
                        if (src != 0) return src;
                    }
                }
                if (ir < 0) return ir;
            }
        }
        if (mr < 0) return mr;
    }
    return (r < 0) ? r : 0;
}

static bool mp4_is_sync_sample(const Mp4Track *tr, uint32_t sample_1based) {
    if (tr->n_stss == 0) return (sample_1based == 1u);
    for (uint32_t i = 0; i < tr->n_stss; i++) {
        if (tr->stss_sync[i] == sample_1based) return true;
    }
    return false;
}

int tripi_mm_demux_mp4(const uint8_t *data, size_t len, TriPiVideoStream *out,
                       char *err_buf, size_t err_cap) {
    if (!out) return -EINVAL;
    memset(out, 0, sizeof(*out));
    if (!data || len < 16u) { set_err(err_buf, err_cap, "MP4 payload too short"); return -EINVAL; }

    bool saw_ftyp = false, saw_moov = false;
    Mp4Span moov = { NULL, 0 };
    size_t pos = 0; uint32_t ty = 0; Mp4Span pay; int r;
    while ((r = mp4_next_box(data, len, &pos, &ty, &pay)) == 1) {
        if (ty == MP4_FOURCC('f','t','y','p')) saw_ftyp = true;
        else if (ty == MP4_FOURCC('m','o','o','v')) { saw_moov = true; moov = pay; }
        else if (ty == MP4_FOURCC('m','o','o','f')) {
            set_err(err_buf, err_cap, "fragmented MP4 (moof) is outside scoped MP4 support");
            return -ENOTSUP;
        } else if (ty == MP4_FOURCC('p','s','s','h')) {
            set_err(err_buf, err_cap, "encrypted MP4 (pssh) is outside scoped MP4 support");
            return -ENOTSUP;
        }
    }
    if (r < 0 || !saw_ftyp || !saw_moov) {
        set_err(err_buf, err_cap, "malformed or incomplete MP4 container");
        return -EINVAL;
    }

    Mp4Track vtrack;
    memset(&vtrack, 0, sizeof(vtrack));
    int n_video_tracks = 0;

    size_t mpos = 0;
    while ((r = mp4_next_box(moov.base, moov.len, &mpos, &ty, &pay)) == 1) {
        if (ty == MP4_FOURCC('m','v','e','x')) {
            mp4_track_free(&vtrack);
            set_err(err_buf, err_cap, "fragmented MP4 (mvex) is outside scoped MP4 support");
            return -ENOTSUP;
        }
        if (ty == MP4_FOURCC('p','s','s','h')) {
            mp4_track_free(&vtrack);
            set_err(err_buf, err_cap, "encrypted MP4 (pssh) is outside scoped MP4 support");
            return -ENOTSUP;
        }
        if (ty == MP4_FOURCC('t','r','a','k')) {
            Mp4Track cand;
            int trc = mp4_parse_trak(pay, &cand);
            if (trc != 0) {
                mp4_track_free(&cand);
                mp4_track_free(&vtrack);
                set_err(err_buf, err_cap, "malformed MP4 trak box (%d)", trc);
                return trc;
            }
            if (cand.encrypted) {
                mp4_track_free(&cand);
                mp4_track_free(&vtrack);
                set_err(err_buf, err_cap, "encrypted MP4 video track is outside scoped MP4 support");
                return -ENOTSUP;
            }
            if (cand.is_video) {
                n_video_tracks++;
                if (n_video_tracks > 1) {
                    mp4_track_free(&cand);
                    mp4_track_free(&vtrack);
                    set_err(err_buf, err_cap, "multi-video-track MP4 is outside scoped MP4 support");
                    return -ENOTSUP;
                }
                vtrack = cand;
            } else {
                mp4_track_free(&cand);
            }
        }
    }
    if (r < 0 || n_video_tracks != 1) {
        mp4_track_free(&vtrack);
        set_err(err_buf, err_cap, "MP4 contains no supported video track");
        return -EINVAL;
    }
    if (vtrack.codec_fourcc == 0 || vtrack.n_samples == 0 || vtrack.n_chunks == 0 || vtrack.n_stsc == 0) {
        mp4_track_free(&vtrack);
        set_err(err_buf, err_cap, "MP4 video track codec or sample table unsupported/empty");
        return -ENOTSUP;
    }
    if (vtrack.timescale == 0) vtrack.timescale = 90000u;

    /* Compute per-sample DTS + CTS -> PTS */
    int64_t *pts_ticks = (int64_t *)calloc((size_t)vtrack.n_samples, sizeof(int64_t));
    if (!pts_ticks) { mp4_track_free(&vtrack); return -ENOMEM; }
    {
        uint32_t s = 0;
        int64_t dts = 0;
        for (uint32_t i = 0; i < vtrack.n_stts && s < vtrack.n_samples; i++) {
            for (uint32_t k = 0; k < vtrack.stts_cnt[i] && s < vtrack.n_samples; k++) {
                pts_ticks[s++] = dts;
                dts += (int64_t)vtrack.stts_delta[i];
            }
        }
        s = 0;
        for (uint32_t i = 0; i < vtrack.n_ctts && s < vtrack.n_samples; i++) {
            for (uint32_t k = 0; k < vtrack.ctts_cnt[i] && s < vtrack.n_samples; k++) {
                pts_ticks[s++] += (int64_t)vtrack.ctts_off[i];
            }
        }
        int64_t min_pts = 0;
        for (uint32_t i = 0; i < vtrack.n_samples; i++) if (pts_ticks[i] < min_pts) min_pts = pts_ticks[i];
        if (min_pts < 0) {
            for (uint32_t i = 0; i < vtrack.n_samples; i++) pts_ticks[i] -= min_pts;
        }
    }

    out->codec_fourcc = vtrack.codec_fourcc;
    out->width        = vtrack.width ? vtrack.width : 640u;
    out->height       = vtrack.height ? vtrack.height : 480u;

    bool need_annexb = (vtrack.codec_fourcc == TRIPI_VPU_CODEC_H264 ||
                        vtrack.codec_fourcc == TRIPI_VPU_CODEC_HEVC);
    int nlen_b = (vtrack.nalu_len_bytes >= 1 && vtrack.nalu_len_bytes <= 4) ? vtrack.nalu_len_bytes : 4;
    int cap = 0;
    int rc = 0;

    /* Walk chunks via stsc -> stco -> stsz */
    uint32_t sample_idx = 0;
    for (uint32_t ci = 0; ci < vtrack.n_chunks && sample_idx < vtrack.n_samples; ci++) {
        uint32_t chunk_1b = ci + 1u;
        uint32_t spc = vtrack.stsc_spc[0];
        for (uint32_t j = 0; j < vtrack.n_stsc; j++) {
            if (vtrack.stsc_first[j] <= chunk_1b) spc = vtrack.stsc_spc[j];
            else break;
        }
        uint64_t file_off = vtrack.chunk_offs[ci];
        for (uint32_t k = 0; k < spc && sample_idx < vtrack.n_samples; k++, sample_idx++) {
            uint32_t ssz = vtrack.stsz_def ? vtrack.stsz_def : vtrack.stsz_sizes[sample_idx];
            if (ssz == 0 || file_off + (uint64_t)ssz > (uint64_t)len) {
                rc = -EINVAL;
                set_err(err_buf, err_cap, "MP4 sample %u out of bounds", sample_idx);
                break;
            }
            uint64_t pts_us = (uint64_t)(((double)pts_ticks[sample_idx] * 1e6) / (double)vtrack.timescale);
            bool is_key = mp4_is_sync_sample(&vtrack, sample_idx + 1u);
            const uint8_t *sp = data + file_off;
            file_off += ssz;

            if (!need_annexb) {
                rc = vs_push_au(out, &cap, sp, ssz, pts_us, is_key ? 1u : 0u);
            } else {
                uint8_t *ab = NULL; size_t al = 0, ac = 0;
                if (is_key && vtrack.extradata && vtrack.extradata_len > 0) {
                    ab = (uint8_t *)malloc(vtrack.extradata_len + ssz + 64u);
                    if (!ab) { rc = -ENOMEM; break; }
                    ac = vtrack.extradata_len + ssz + 64u;
                    memcpy(ab, vtrack.extradata, vtrack.extradata_len);
                    al = vtrack.extradata_len;
                }
                size_t p = 0;
                while (p + (size_t)nlen_b <= ssz) {
                    uint32_t nl = 0;
                    for (int b = 0; b < nlen_b; b++) nl = (nl << 8) | sp[p + (size_t)b];
                    p += (size_t)nlen_b;
                    if (nl == 0 || p + nl > ssz) { rc = -EINVAL; break; }
                    rc = mp4_append_annexb_nalu(&ab, &al, &ac, sp + p, nl);
                    if (rc != 0) break;
                    p += nl;
                }
                if (rc == 0 && al > 0) rc = vs_push_au(out, &cap, ab, al, pts_us, is_key ? 1u : 0u);
                free(ab);
            }
            if (rc != 0) break;
        }
        if (rc != 0) break;
    }

    free(pts_ticks);
    mp4_track_free(&vtrack);
    if (rc != 0 || out->n_aus == 0) {
        tripi_mm_video_stream_free(out);
        if (rc == 0) { set_err(err_buf, err_cap, "MP4 yielded zero video samples"); return -EINVAL; }
        return rc;
    }
    return 0;
}

int tripi_mm_demux_auto(const uint8_t *data, size_t len, const char *codec_hint,
                        uint32_t hint_w, uint32_t hint_h, TriPiVideoStream *out,
                        char *err_buf, size_t err_cap) {
    if (!data || len < 8u || !out) { set_err(err_buf, err_cap, "empty video payload"); return -EINVAL; }
    if (len >= 32u && memcmp(data, "DKIF", 4u) == 0) {
        return tripi_mm_demux_ivf(data, len, out, err_buf, err_cap);
    }
    if (len >= 12u && memcmp(data + 4, "ftyp", 4u) == 0) {
        return tripi_mm_demux_mp4(data, len, out, err_buf, err_cap);
    }
    uint32_t cfcc = TRIPI_VPU_CODEC_H264;
    if (codec_hint && (strcasestr(codec_hint, "hevc") || strcasestr(codec_hint, "265"))) {
        cfcc = TRIPI_VPU_CODEC_HEVC;
    }
    return tripi_mm_demux_annexb(data, len, cfcc, hint_w, hint_h, out, err_buf, err_cap);
}

/* ============================================================================
 * 3. LRU Visual Embedding Cache
 * ============================================================================ */
static bool mm_cache_lookup(TriPiMmContext *mm, const char key_hex[TRIPI_SHA256_HEX],
                            TriPiMmEncodeResult *out) {
    pthread_mutex_lock(&mm->cache_mu);
    for (int i = 0; i < MM_CACHE_SLOTS; i++) {
        MmCacheSlot *s = &mm->cache[i];
        if (!s->valid || strcmp(s->key_hex, key_hex) != 0) continue;
        s->lru_tick = ++mm->cache_clock;
        size_t nb = (size_t)s->n_tokens * (size_t)s->proj_dim * sizeof(float);
        float *cp = (float *)aligned64_alloc(nb);
        if (!cp) { pthread_mutex_unlock(&mm->cache_mu); return false; }
        memcpy(cp, s->embeds, nb);
        memset(out, 0, sizeof(*out));
        out->embeds     = cp;
        out->n_tokens   = s->n_tokens;
        out->proj_dim   = s->proj_dim;
        out->img_w      = s->img_w;
        out->img_h      = s->img_h;
        out->n_frames   = s->n_frames;
        out->cache_hit  = true;
        out->slice_rows = s->slice_rows;
        out->slice_cols = s->slice_cols;
        out->n_tiles    = s->n_tiles;
        memcpy(out->frame_pts_us, s->frame_pts_us, sizeof(out->frame_pts_us));
        memcpy(out->tile_tok_counts, s->tile_tok_counts, sizeof(out->tile_tok_counts));
        memcpy(out->tile_grid_h, s->tile_grid_h, sizeof(out->tile_grid_h));
        memcpy(out->tile_grid_w, s->tile_grid_w, sizeof(out->tile_grid_w));
        out->decoded_w = s->decoded_w;
        out->decoded_h = s->decoded_h;
        memcpy(out->decoded_rgb8_sha256, s->decoded_rgb8_sha256, TRIPI_SHA256_BYTES);
        pthread_mutex_unlock(&mm->cache_mu);
        return true;
    }
    pthread_mutex_unlock(&mm->cache_mu);
    return false;
}

static void mm_cache_store(TriPiMmContext *mm, const char key_hex[TRIPI_SHA256_HEX],
                           const TriPiMmEncodeResult *res) {
    if (!res || !res->embeds || res->n_tokens <= 0 || res->proj_dim <= 0) return;
    size_t nb = (size_t)res->n_tokens * (size_t)res->proj_dim * sizeof(float);
    float *cp = (float *)aligned64_alloc(nb);
    if (!cp) return;
    memcpy(cp, res->embeds, nb);

    pthread_mutex_lock(&mm->cache_mu);
    int victim = 0;
    uint64_t best_tick = UINT64_MAX;
    for (int i = 0; i < MM_CACHE_SLOTS; i++) {
        if (!mm->cache[i].valid) { victim = i; break; }
        if (strcmp(mm->cache[i].key_hex, key_hex) == 0) { victim = i; break; }
        if (mm->cache[i].lru_tick < best_tick) { best_tick = mm->cache[i].lru_tick; victim = i; }
    }
    MmCacheSlot *s = &mm->cache[victim];
    free(s->embeds);
    s->valid    = true;
    memcpy(s->key_hex, key_hex, TRIPI_SHA256_HEX);
    s->lru_tick = ++mm->cache_clock;
    s->embeds     = cp;
    s->n_tokens   = res->n_tokens;
    s->proj_dim   = res->proj_dim;
    s->img_w      = res->img_w;
    s->img_h      = res->img_h;
    s->n_frames   = res->n_frames;
    s->slice_rows = res->slice_rows;
    s->slice_cols = res->slice_cols;
    s->n_tiles    = res->n_tiles;
    memcpy(s->frame_pts_us, res->frame_pts_us, sizeof(s->frame_pts_us));
    memcpy(s->tile_tok_counts, res->tile_tok_counts, sizeof(s->tile_tok_counts));
    memcpy(s->tile_grid_h, res->tile_grid_h, sizeof(s->tile_grid_h));
    memcpy(s->tile_grid_w, res->tile_grid_w, sizeof(s->tile_grid_w));
    s->decoded_w = res->decoded_w;
    s->decoded_h = res->decoded_h;
    memcpy(s->decoded_rgb8_sha256, res->decoded_rgb8_sha256, TRIPI_SHA256_BYTES);
    pthread_mutex_unlock(&mm->cache_mu);
}

/* ============================================================================
 * 4. TriPiMmContext Lifecycle & Still Image Encoding
 * ============================================================================ */

static bool mm_check_1d_len(const TriPiGguf *g, const char *name, uint64_t expected_len, bool required) {
    const TriPiGgufTensor *t = tripi_gguf_find_tensor(g, name);
    if (!t) return !required;
    return t->ptr != NULL && tripi_gguf_tensor_eff_ndims(t) == 1u && t->dims[0] == expected_len;
}

static bool mm_check_linear_shape(const TriPiGguf *g, const char *w_name, const char *b_name,
                                  uint64_t exp_in, uint64_t exp_out, bool required) {
    const TriPiGgufTensor *tw = tripi_gguf_find_tensor(g, w_name);
    if (!tw) return !required;
    if (!tw->ptr || tripi_gguf_tensor_eff_ndims(tw) != 2u ||
        tw->dims[0] != exp_in || tw->dims[1] != exp_out) {
        return false;
    }
    if (b_name && b_name[0] && !mm_check_1d_len(g, b_name, exp_out, false)) {
        return false;
    }
    return true;
}

static bool mm_check_patch_embd_shape(const TriPiGgufTensor *t, int ps, int H) {
    if (!t || !t->ptr || ps <= 0 || H <= 0) return false;
    uint64_t patch_dim = (uint64_t)ps * (uint64_t)ps * 3ULL;
    uint32_t eff = tripi_gguf_tensor_eff_ndims(t);
    if (eff == 4u) {
        return t->dims[0] == (uint64_t)ps && t->dims[1] == (uint64_t)ps &&
               t->dims[2] == 3ULL && t->dims[3] == (uint64_t)H;
    }
    if (eff == 2u) {
        return t->dims[0] == patch_dim && t->dims[1] == (uint64_t)H;
    }
    return false;
}

static bool mm_ggml_row_type_supported(int ggml_type, int K) {
    if (K <= 0) return false;
    int be = 0;
    switch (ggml_type) {
        case 0:   /* F32 */
        case 1:   /* F16 */
        case 30:  /* BF16 */    be = 1;   break;
        case 2:   /* Q4_0 */
        case 3:   /* Q4_1 */
        case 6:   /* Q5_0 */
        case 7:   /* Q5_1 */
        case 8:   /* Q8_0 */
        case 20:  /* IQ4_NL */
        case 39:  /* MXFP4 */   be = 32;  break;
        case 42:  /* Q2_0 */    be = 64;  break;
        case 142: /* PQ2_0 */   be = 128; break;
        case 10:  /* Q2_K */
        case 11:  /* Q3_K */
        case 12:  /* Q4_K */
        case 13:  /* Q5_K */
        case 14:  /* Q6_K */
        case 16:  /* IQ2_XXS */
        case 17:  /* IQ2_XS */
        case 18:  /* IQ3_XXS */
        case 21:  /* IQ3_S */
        case 22:  /* IQ2_S */
        case 23:  /* IQ4_XS */
        case 29:  /* IQ1_M */
        case 34:  /* TQ1_0 */   be = 256; break;
        default: return false;
    }
    return (K % be) == 0;
}

static const float *mm_f32_tensor(TriPiMmContext *mm, const char *name) {
    const TriPiGgufTensor *t = tripi_gguf_find_tensor(mm->gguf, name);
    if (!t || !t->ptr) return NULL;
    if (t->ggml_type == 0) return (const float *)t->ptr;
    size_t ne = 0;
    float *f = tripi_gguf_alloc_f32(mm->gguf, name, &ne);
    if (f) keep_push(&mm->keep, f);
    return f;
}

static bool mm_scalar_f32(const TriPiGguf *g, const char *name, float *out) {
    const TriPiGgufTensor *t = tripi_gguf_find_tensor(g, name);
    if (!t || !t->ptr) return false;
    size_t ne = 0;
    float *f = tripi_gguf_alloc_f32(g, name, &ne);
    if (!f || ne == 0) { free(f); return false; }
    *out = f[0];
    free(f);
    return true;
}

static TriPiVisLinear mm_make_linear(TriPiMmContext *mm, const char *w_name, const char *b_name) {
    TriPiVisLinear lin;
    memset(&lin, 0, sizeof(lin));
    const TriPiGgufTensor *tw = tripi_gguf_find_tensor(mm->gguf, w_name);
    if (!tw || !tw->ptr) return lin;
    lin.w   = tw->ptr;
    lin.fmt = tw->ggml_type;
    if (b_name && b_name[0]) lin.b = mm_f32_tensor(mm, b_name);

    char stem[192];
    size_t wl = strlen(w_name);
    if (wl > 7u && strcmp(w_name + wl - 7u, ".weight") == 0) wl -= 7u;
    if (wl >= sizeof(stem)) wl = sizeof(stem) - 1u;
    memcpy(stem, w_name, wl);
    stem[wl] = '\0';

    char k_imin[224], k_imax[224], k_omin[224], k_omax[224];
    snprintf(k_imin, sizeof(k_imin), "%s.input_min",  stem);
    snprintf(k_imax, sizeof(k_imax), "%s.input_max",  stem);
    snprintf(k_omin, sizeof(k_omin), "%s.output_min", stem);
    snprintf(k_omax, sizeof(k_omax), "%s.output_max", stem);
    float v0, v1, v2, v3;
    if (mm_scalar_f32(mm->gguf, k_imin, &v0) && mm_scalar_f32(mm->gguf, k_imax, &v1) &&
        mm_scalar_f32(mm->gguf, k_omin, &v2) && mm_scalar_f32(mm->gguf, k_omax, &v3)) {
        lin.has_clamp = 1;
        lin.in_min  = v0; lin.in_max  = v1;
        lin.out_min = v2; lin.out_max = v3;
    }
    return lin;
}

TriPiMmContext *tripi_mm_open(
    const char *mmproj_path,
    const char *lib_dir,
    const char *spv_dir,
    int use_vpu,
    const char *vpu_device,
    int n_threads,
    float gpu_frac,
    int gpu_mode,
    int default_vision_size,
    char *err_buf,
    size_t err_cap
) {
    if (!mmproj_path || !mmproj_path[0]) {
        set_err(err_buf, err_cap, "missing mmproj path");
        return NULL;
    }
    TriPiGguf *g = tripi_gguf_open(mmproj_path);
    if (!g) {
        set_err(err_buf, err_cap, "failed to open mmproj GGUF: %s", mmproj_path);
        return NULL;
    }

    TriPiMmContext *mm = (TriPiMmContext *)calloc(1, sizeof(TriPiMmContext));
    if (!mm) { tripi_gguf_close(g); return NULL; }
    pthread_mutex_init(&mm->mu, NULL);
    pthread_mutex_init(&mm->cache_mu, NULL);
    mm->gguf = g;

    /* Load libtripi_vision.so + libtripi_vpu.so via centralized typed binding (R4b) */
    TriPiVisionOps vops;
    TriPiVpuOps    puops;
    char berr[256] = {0};
    if (tripi_bind_vision_ops(lib_dir, &vops, berr, sizeof(berr)) != 0 ||
        tripi_bind_vpu_ops(lib_dir, &puops, berr, sizeof(berr)) != 0) {
        set_err(err_buf, err_cap, "%s", berr[0] ? berr : "failed to load libtripi_vision.so / libtripi_vpu.so");
        tripi_mm_close(mm);
        return NULL;
    }
    mm->dl_vis               = vops.dl;
    mm->dl_vpu               = puops.dl;
    mm->fn_vis_encode        = vops.encode;
    mm->fn_vis_gpu_attach_ex = vops.gpu_attach_ex;
    mm->fn_vis_gpu_detach    = vops.gpu_detach;
    mm->fn_vpu_open          = puops.open;
    mm->fn_vpu_close         = puops.close;
    mm->fn_vpu_decode_ex     = puops.decode_ex;
    mm->fn_vpu_acquire       = puops.acquire_frame;
    mm->fn_vpu_release_gen   = puops.release_frame_gen;
    mm->fn_vpu_frame_to_chw  = puops.frame_to_chw_f32;
    mm->fn_vpu_rgb8_to_chw   = puops.rgb8_to_chw_f32;
    if (!mm->fn_vis_encode || !mm->fn_vpu_rgb8_to_chw) {
        set_err(err_buf, err_cap, "missing required symbols in libtripi_vision.so / libtripi_vpu.so");
        tripi_mm_close(mm);
        return NULL;
    }

    const char *proj_s = tripi_gguf_get_str(g, "clip.vision.projector_type",
                         tripi_gguf_get_str(g, "clip.projector_type", "siglip"));
    snprintf(mm->info.proj_type, sizeof(mm->info.proj_type), "%s", proj_s ? proj_s : "siglip");

    int arch = TRIPI_VIS_ARCH_SIGLIP;
    int norm_type = 0, default_merge = 2, ffn_act = 0;
    float default_theta = 10000.0f;
    if (proj_s && strcasestr(proj_s, "gemma4")) {
        arch = TRIPI_VIS_ARCH_GEMMA4V;
        norm_type = 1;
        default_merge = 3;
        default_theta = 100.0f;
    } else if (proj_s && (strcasestr(proj_s, "qwen3vl") || strcasestr(proj_s, "qwen2"))) {
        arch = TRIPI_VIS_ARCH_QWEN3VL;
        norm_type = 0;
        default_merge = 2;
        default_theta = 10000.0f;
        if (tripi_gguf_get_bool(g, "clip.use_silu", false)) {
            ffn_act = 2; /* SiLU */
        } else if (tripi_gguf_get_bool(g, "clip.use_gelu_erf", false)) {
            ffn_act = 1; /* GELU_ERF */
        } else {
            ffn_act = 0; /* GELU_TANH (Bonsai-2 2B/4B/9B & Qwen3.5-VL clip.use_gelu=true) */
        }
    } else if (proj_s && strcasestr(proj_s, "muse-glimmer")) {
        arch = TRIPI_VIS_ARCH_MUSE_GLIMMER;
        norm_type = 0;
        default_merge = 2;
        default_theta = 10000.0f;
        ffn_act = 1; /* GELU_ERF */
    } else if (proj_s && strcasestr(proj_s, "lfm3")) {
        arch = TRIPI_VIS_ARCH_LFM3VL;
        norm_type = 1; /* RMSNorm */
        default_merge = 2;
        default_theta = 1000000.0f;
        ffn_act = 2; /* SiLU (SwiGLU FFN) */
    } else if (proj_s && (strcasestr(proj_s, "minicpmv4_7") || strcasestr(proj_s, "minicpmv4_6"))) {
        arch = TRIPI_VIS_ARCH_MINICPMV47;
        norm_type = 0; /* LayerNorm */
        default_merge = 4; /* 16x mode (2x2 vit_merger + 2x2 DownsampleMLP) */
        default_theta = 10000.0f;
        ffn_act = 0; /* GELU_TANH in SigLIP2 ViT + vit_merger FFN */
    }

    mm->mean[0] = mm->mean[1] = mm->mean[2] = 0.5f;
    mm->std[0]  = mm->std[1]  = mm->std[2]  = 0.5f;
    if (arch != TRIPI_VIS_ARCH_GEMMA4V) {
        const TriPiGgufKv *km = tripi_gguf_find_kv(g, "clip.vision.image_mean");
        const TriPiGgufKv *ks = tripi_gguf_find_kv(g, "clip.vision.image_std");
        if (km && km->vtype == TRIPI_GGUF_TYPE_ARRAY && km->v.arr.count >= 3) {
            for (int c = 0; c < 3; c++) mm->mean[c] = (float)tripi_gguf_arr_f64(&km->v.arr, (uint64_t)c);
        }
        if (ks && ks->vtype == TRIPI_GGUF_TYPE_ARRAY && ks->v.arr.count >= 3) {
            for (int c = 0; c < 3; c++) mm->std[c] = (float)tripi_gguf_arr_f64(&ks->v.arr, (uint64_t)c);
        }
    }

    int nl      = (int)tripi_gguf_get_i64(g, "clip.vision.block_count", 0);
    int H       = (int)tripi_gguf_get_i64(g, "clip.vision.embedding_length", 0);
    int FF      = (int)tripi_gguf_get_i64(g, "clip.vision.feed_forward_length", 0);
    int nh      = (int)tripi_gguf_get_i64(g, "clip.vision.attention.head_count", 0);
    int nkv     = (int)tripi_gguf_get_i64(g, "clip.vision.attention.head_count_kv", nh);
    int ps      = (int)tripi_gguf_get_i64(g, "clip.vision.patch_size",
                  (arch == TRIPI_VIS_ARCH_MINICPMV47) ? 14 : 16);
    int nmerge  = (int)tripi_gguf_get_i64(g, "clip.vision.spatial_merge_size",
                  tripi_gguf_get_i64(g, "clip.vision.projection_scale_factor",
                  tripi_gguf_get_i64(g, "clip.vision.projector.scale_factor", default_merge)));
    int pdim    = (int)tripi_gguf_get_i64(g, "clip.vision.projection_dim", 0);
    int img_sz  = (int)tripi_gguf_get_i64(g, "clip.vision.image_size",
                  (arch == TRIPI_VIS_ARCH_MINICPMV47) ? 448 : 240);
    int max_sl  = (int)tripi_gguf_get_i64(g, "clip.vision.max_slice_nums",
                  (arch == TRIPI_VIS_ARCH_MINICPMV47) ? 9 : 0);
    if (arch == TRIPI_VIS_ARCH_MINICPMV47) {
        if (max_sl < 0) max_sl = 0;
        if (max_sl > TRIPI_MM_MAX_TILES - 1) max_sl = TRIPI_MM_MAX_TILES - 1;
    }
    float eps   = (float)tripi_gguf_get_f64(g, "clip.vision.attention.layer_norm_epsilon", 1e-6);
    float theta = (float)tripi_gguf_get_f64(g, "clip.vision.rope_theta", default_theta);
    if (nl <= 0 || H <= 0 || FF <= 0 || nh <= 0 || ps <= 0 || nmerge <= 0 || pdim <= 0) {
        set_err(err_buf, err_cap, "invalid mmproj dimensions (nl=%d H=%d FF=%d nh=%d ps=%d merge=%d pdim=%d)",
                nl, H, FF, nh, ps, nmerge, pdim);
        tripi_mm_close(mm);
        return NULL;
    }
    if (nkv <= 0 || nkv > nh || (H % nh) != 0 || (nh % nkv) != 0) {
        set_err(err_buf, err_cap, "invalid mmproj head/GQA geometry (H=%d nh=%d nkv=%d)", H, nh, nkv);
        tripi_mm_close(mm);
        return NULL;
    }
    const int dh = H / nh;
    const int kv_dim = nkv * dh;
    if ((arch == TRIPI_VIS_ARCH_GEMMA4V || arch == TRIPI_VIS_ARCH_QWEN3VL ||
         arch == TRIPI_VIS_ARCH_MUSE_GLIMMER || arch == TRIPI_VIS_ARCH_LFM3VL) &&
        ((dh % 4) != 0 || dh > 256)) {
        set_err(err_buf, err_cap, "unsupported mmproj RoPE head_dim=%d (must be multiple of 4 and <=256)", dh);
        tripi_mm_close(mm);
        return NULL;
    }

    mm->layers = (TriPiVisLayer *)calloc((size_t)nl, sizeof(TriPiVisLayer));
    if (!mm->layers) { tripi_mm_close(mm); return NULL; }
    for (int l = 0; l < nl; l++) {
        TriPiVisLayer *L = &mm->layers[l];
        char nm[96], nmb[96];
        snprintf(nm, sizeof(nm), "v.blk.%d.ln1.weight", l);            L->ln1_w = mm_f32_tensor(mm, nm);
        snprintf(nm, sizeof(nm), "v.blk.%d.ln1.bias", l);              L->ln1_b = mm_f32_tensor(mm, nm);
        snprintf(nm, sizeof(nm), "v.blk.%d.ln2.weight", l);            L->ln2_w = mm_f32_tensor(mm, nm);
        snprintf(nm, sizeof(nm), "v.blk.%d.ln2.bias", l);              L->ln2_b = mm_f32_tensor(mm, nm);
        snprintf(nm, sizeof(nm), "v.blk.%d.attn_post_norm.weight", l); L->attn_post_norm_w = mm_f32_tensor(mm, nm);
        snprintf(nm, sizeof(nm), "v.blk.%d.ffn_post_norm.weight", l);  L->ffn_post_norm_w  = mm_f32_tensor(mm, nm);
        snprintf(nm, sizeof(nm), "v.blk.%d.attn_q_norm.weight", l);    L->q_norm_w = mm_f32_tensor(mm, nm);
        snprintf(nm, sizeof(nm), "v.blk.%d.attn_k_norm.weight", l);    L->k_norm_w = mm_f32_tensor(mm, nm);

        snprintf(nm, sizeof(nm), "v.blk.%d.conv2d_in_proj.weight", l);
        const TriPiGgufTensor *t_c2in = tripi_gguf_find_tensor(g, nm);
        if (t_c2in) {
            snprintf(nmb, sizeof(nmb), "v.blk.%d.conv2d_in_proj.bias", l);
            L->conv2d_in_proj = mm_make_linear(mm, nm, nmb);
            snprintf(nm, sizeof(nm), "v.blk.%d.conv2d_out_proj.weight", l);
            const TriPiGgufTensor *t_c2out = tripi_gguf_find_tensor(g, nm);
            snprintf(nmb, sizeof(nmb), "v.blk.%d.conv2d_out_proj.bias", l);
            L->conv2d_out_proj = mm_make_linear(mm, nm, nmb);
            snprintf(nm, sizeof(nm), "v.blk.%d.conv2d_spatial.weight", l);
            const TriPiGgufTensor *t_c2sp = tripi_gguf_find_tensor(g, nm);
            L->conv2d_spatial_w = mm_f32_tensor(mm, nm);
            uint64_t sp_ne = t_c2sp ? 1u : 0u;
            if (t_c2sp) {
                for (uint32_t d = 0; d < t_c2sp->ndims && d < 4u; d++) sp_ne *= t_c2sp->dims[d];
            }
            if (!L->conv2d_in_proj.w || !L->conv2d_out_proj.w || !L->conv2d_spatial_w ||
                t_c2in->dims[0] != (uint64_t)H || t_c2in->dims[1] != (uint64_t)(3 * H) ||
                !t_c2out || t_c2out->dims[0] != (uint64_t)H || t_c2out->dims[1] != (uint64_t)H ||
                sp_ne != (uint64_t)9 * (uint64_t)H) {
                set_err(err_buf, err_cap, "mmproj blk.%d has incomplete or mismatched conv2d tensors", l);
                tripi_mm_close(mm);
                return NULL;
            }
        } else {
            snprintf(nm, sizeof(nm), "v.blk.%d.attn_qkv.weight", l);
            const TriPiGgufTensor *t_qkv = tripi_gguf_find_tensor(g, nm);
            if (t_qkv) {
                if (t_qkv->dims[0] != (uint64_t)H || t_qkv->dims[1] != (uint64_t)(H + 2 * kv_dim)) {
                    set_err(err_buf, err_cap, "mmproj blk.%d attn_qkv shape mismatch (got %llux%llu, expected %dx%d)",
                            l, (unsigned long long)t_qkv->dims[0], (unsigned long long)t_qkv->dims[1],
                            H, H + 2 * kv_dim);
                    tripi_mm_close(mm);
                    return NULL;
                }
                snprintf(nmb, sizeof(nmb), "v.blk.%d.attn_qkv.bias", l);
                L->qkv = mm_make_linear(mm, nm, nmb);
            } else {
                snprintf(nm, sizeof(nm), "v.blk.%d.attn_q.weight", l); snprintf(nmb, sizeof(nmb), "v.blk.%d.attn_q.bias", l);
                L->q = mm_make_linear(mm, nm, nmb);
                snprintf(nm, sizeof(nm), "v.blk.%d.attn_k.weight", l); snprintf(nmb, sizeof(nmb), "v.blk.%d.attn_k.bias", l);
                L->k = mm_make_linear(mm, nm, nmb);
                snprintf(nm, sizeof(nm), "v.blk.%d.attn_v.weight", l); snprintf(nmb, sizeof(nmb), "v.blk.%d.attn_v.bias", l);
                L->v = mm_make_linear(mm, nm, nmb);
            }
            snprintf(nm, sizeof(nm), "v.blk.%d.attn_out.weight", l); snprintf(nmb, sizeof(nmb), "v.blk.%d.attn_out.bias", l);
            L->o = mm_make_linear(mm, nm, nmb);
            if ((!L->qkv.w && (!L->q.w || !L->k.w || !L->v.w)) || !L->o.w) {
                set_err(err_buf, err_cap, "mmproj blk.%d missing required attention tensors", l);
                tripi_mm_close(mm);
                return NULL;
            }
        }
        snprintf(nm, sizeof(nm), "v.blk.%d.ffn_gate.weight", l);
        if (tripi_gguf_find_tensor(g, nm)) {
            snprintf(nmb, sizeof(nmb), "v.blk.%d.ffn_gate.bias", l);
            L->ff_gate = mm_make_linear(mm, nm, nmb);
        }
        snprintf(nm, sizeof(nm), "v.blk.%d.ffn_up.weight", l);   snprintf(nmb, sizeof(nmb), "v.blk.%d.ffn_up.bias", l);
        L->ff_up = mm_make_linear(mm, nm, nmb);
        snprintf(nm, sizeof(nm), "v.blk.%d.ffn_down.weight", l); snprintf(nmb, sizeof(nmb), "v.blk.%d.ffn_down.bias", l);
        L->ff_down = mm_make_linear(mm, nm, nmb);
        if (!L->ff_up.w || !L->ff_down.w) {
            set_err(err_buf, err_cap, "mmproj blk.%d missing required FFN tensors", l);
            tripi_mm_close(mm);
            return NULL;
        }
        if (arch == TRIPI_VIS_ARCH_MINICPMV47) {
            char n_l1w[64], n_l1b[64], n_l2w[64], n_l2b[64];
            char n_qw[64], n_qb[64], n_kw[64], n_kb[64], n_vw[64], n_vb[64], n_ow[64], n_ob[64];
            char n_uw[64], n_ub[64], n_dw[64], n_db[64];
            snprintf(n_l1w, sizeof(n_l1w), "v.blk.%d.ln1.weight", l);
            snprintf(n_l1b, sizeof(n_l1b), "v.blk.%d.ln1.bias", l);
            snprintf(n_l2w, sizeof(n_l2w), "v.blk.%d.ln2.weight", l);
            snprintf(n_l2b, sizeof(n_l2b), "v.blk.%d.ln2.bias", l);
            snprintf(n_qw,  sizeof(n_qw),  "v.blk.%d.attn_q.weight", l);
            snprintf(n_qb,  sizeof(n_qb),  "v.blk.%d.attn_q.bias", l);
            snprintf(n_kw,  sizeof(n_kw),  "v.blk.%d.attn_k.weight", l);
            snprintf(n_kb,  sizeof(n_kb),  "v.blk.%d.attn_k.bias", l);
            snprintf(n_vw,  sizeof(n_vw),  "v.blk.%d.attn_v.weight", l);
            snprintf(n_vb,  sizeof(n_vb),  "v.blk.%d.attn_v.bias", l);
            snprintf(n_ow,  sizeof(n_ow),  "v.blk.%d.attn_out.weight", l);
            snprintf(n_ob,  sizeof(n_ob),  "v.blk.%d.attn_out.bias", l);
            snprintf(n_uw,  sizeof(n_uw),  "v.blk.%d.ffn_up.weight", l);
            snprintf(n_ub,  sizeof(n_ub),  "v.blk.%d.ffn_up.bias", l);
            snprintf(n_dw,  sizeof(n_dw),  "v.blk.%d.ffn_down.weight", l);
            snprintf(n_db,  sizeof(n_db),  "v.blk.%d.ffn_down.bias", l);
            if (!mm_check_1d_len(g, n_l1w, (uint64_t)H, true) ||
                !mm_check_1d_len(g, n_l1b, (uint64_t)H, false) ||
                !mm_check_1d_len(g, n_l2w, (uint64_t)H, true) ||
                !mm_check_1d_len(g, n_l2b, (uint64_t)H, false) ||
                !mm_check_linear_shape(g, n_qw, n_qb, (uint64_t)H, (uint64_t)H, true) ||
                !mm_check_linear_shape(g, n_kw, n_kb, (uint64_t)H, (uint64_t)kv_dim, true) ||
                !mm_check_linear_shape(g, n_vw, n_vb, (uint64_t)H, (uint64_t)kv_dim, true) ||
                !mm_check_linear_shape(g, n_ow, n_ob, (uint64_t)H, (uint64_t)H, true) ||
                !mm_check_linear_shape(g, n_uw, n_ub, (uint64_t)H, (uint64_t)FF, true) ||
                !mm_check_linear_shape(g, n_dw, n_db, (uint64_t)FF, (uint64_t)H, true)) {
                set_err(err_buf, err_cap, "minicpmv4_7 mmproj blk.%d has mismatched weight/bias/norm shape", l);
                tripi_mm_close(mm);
                return NULL;
            }
        }
    }

    TriPiVisSpec *sp = &mm->spec;
    memset(sp, 0, sizeof(*sp));
    sp->arch       = arch;
    sp->n_layers   = nl;
    sp->H          = H;
    sp->FF         = FF;
    sp->n_heads    = nh;
    sp->n_kv_heads = (nkv > 0 && nkv <= nh) ? nkv : nh;
    sp->patch_size = ps;
    sp->n_merge    = nmerge;
    sp->proj_dim      = pdim;
    sp->ffn_act       = ffn_act;
    sp->norm_type     = norm_type;
    sp->eps           = eps;
    sp->rope_theta    = theta;
    sp->kq_scale      = (arch == TRIPI_VIS_ARCH_GEMMA4V) ? 1.0f : (1.0f / sqrtf((float)(H / nh)));
    sp->n_threads     = (n_threads > 0) ? n_threads : 8;
    sp->sparse_factor = (arch == TRIPI_VIS_ARCH_MUSE_GLIMMER)
                      ? (int)tripi_gguf_get_i64(g, "clip.vision.sparse_factor", 4) : 0;

    const TriPiGgufTensor *pw0 = tripi_gguf_find_tensor(g, "v.patch_embd.weight");
    if (!pw0 || !pw0->ptr) {
        set_err(err_buf, err_cap, "mmproj missing v.patch_embd.weight");
        tripi_mm_close(mm);
        return NULL;
    }
    if (!mm_check_patch_embd_shape(pw0, ps, H)) {
        set_err(err_buf, err_cap, "mmproj v.patch_embd.weight shape mismatch (expected [%d,%d,3,%d])", ps, ps, H);
        tripi_mm_close(mm);
        return NULL;
    }
    sp->patch_w0     = pw0->ptr;
    sp->patch_w0_fmt = pw0->ggml_type;
    const TriPiGgufTensor *pw1 = tripi_gguf_find_tensor(g, "v.patch_embd.weight.1");
    if (pw1) {
        if (!mm_check_patch_embd_shape(pw1, ps, H)) {
            set_err(err_buf, err_cap, "mmproj v.patch_embd.weight.1 shape mismatch (expected [%d,%d,3,%d])", ps, ps, H);
            tripi_mm_close(mm);
            return NULL;
        }
        sp->patch_w1 = pw1->ptr;
        sp->patch_w1_fmt = pw1->ggml_type;
    }
    sp->patch_b = mm_f32_tensor(mm, "v.patch_embd.bias");
    if (!mm_check_1d_len(g, "v.patch_embd.bias", (uint64_t)H, false)) {
        set_err(err_buf, err_cap, "mmproj v.patch_embd.bias length mismatch (expected %d)", H);
        tripi_mm_close(mm);
        return NULL;
    }

    const TriPiGgufTensor *pe = tripi_gguf_find_tensor(g, "v.position_embd.weight");
    if (pe) {
        if (!pe->ptr || pe->dims[0] != (uint64_t)H || pe->dims[1] == 0) {
            set_err(err_buf, err_cap, "mmproj v.position_embd.weight shape mismatch");
            tripi_mm_close(mm);
            return NULL;
        }
        if (arch == TRIPI_VIS_ARCH_GEMMA4V) {
            if (pe->dims[1] > (uint64_t)INT32_MAX) {
                set_err(err_buf, err_cap, "mmproj v.position_embd.weight dim overflow");
                tripi_mm_close(mm);
                return NULL;
            }
            sp->pos_grid_size = (int)pe->dims[1];
        } else {
            if (tripi_gguf_tensor_eff_ndims(pe) != 2u) {
                set_err(err_buf, err_cap, "mmproj v.position_embd.weight must be 2D");
                tripi_mm_close(mm);
                return NULL;
            }
            uint64_t np = pe->dims[1];
            double r = sqrt((double)np);
            if (!isfinite(r) || r < 1.0 || r > (double)INT32_MAX) {
                set_err(err_buf, err_cap, "mmproj v.position_embd.weight invalid grid size");
                tripi_mm_close(mm);
                return NULL;
            }
            uint64_t gs = (uint64_t)llround(r);
            if (gs == 0 || gs > (uint64_t)INT32_MAX || gs > UINT64_MAX / gs || gs * gs != np) {
                set_err(err_buf, err_cap, "mmproj v.position_embd.weight dims[1]=%llu is not a perfect square",
                        (unsigned long long)np);
                tripi_mm_close(mm);
                return NULL;
            }
            sp->pos_grid_size = (int)gs;
        }
        sp->pos_embd = mm_f32_tensor(mm, "v.position_embd.weight");
        if (!sp->pos_embd) {
            set_err(err_buf, err_cap, "mmproj failed to decode v.position_embd.weight");
            tripi_mm_close(mm);
            return NULL;
        }
    }

    sp->pre_ln_w     = mm_f32_tensor(mm, "v.pre_ln.weight");
    if (!sp->pre_ln_w) sp->pre_ln_w = mm_f32_tensor(mm, "v.embedding_norm.weight");
    sp->pre_ln_b     = mm_f32_tensor(mm, "v.pre_ln.bias");
    sp->post_ln_w    = mm_f32_tensor(mm, "v.post_ln.weight");
    sp->post_ln_b    = mm_f32_tensor(mm, "v.post_ln.bias");
    sp->std_bias     = mm_f32_tensor(mm, "v.std_bias");
    sp->std_scale    = mm_f32_tensor(mm, "v.std_scale");
    sp->mm_in_norm_w = mm_f32_tensor(mm, "mm.input_norm.weight");
    sp->mm_in_norm_b = mm_f32_tensor(mm, "mm.input_norm.bias");

    sp->vit_merger_insert_layer = -1;
    if (arch == TRIPI_VIS_ARCH_MINICPMV47) {
        if (nmerge != 2 && nmerge != 4) {
            set_err(err_buf, err_cap, "minicpmv4_7 mmproj requires scale_factor 2 or 4 (got %d)", nmerge);
            tripi_mm_close(mm);
            return NULL;
        }
        if (!sp->pos_embd || sp->pos_grid_size <= 0) {
            set_err(err_buf, err_cap, "minicpmv4_7 mmproj missing required v.position_embd.weight");
            tripi_mm_close(mm);
            return NULL;
        }
        if (!mm_check_1d_len(g, "v.post_ln.weight", (uint64_t)H, true) ||
            !mm_check_1d_len(g, "v.post_ln.bias", (uint64_t)H, false) ||
            !mm_check_1d_len(g, "v.pre_ln.weight", (uint64_t)H, false) ||
            !mm_check_1d_len(g, "v.pre_ln.bias", (uint64_t)H, false) ||
            !mm_check_1d_len(g, "mm.input_norm.weight", (uint64_t)(4 * H), true) ||
            !mm_check_1d_len(g, "mm.input_norm.bias", (uint64_t)(4 * H), false) ||
            !sp->post_ln_w || !sp->mm_in_norm_w) {
            set_err(err_buf, err_cap, "minicpmv4_7 mmproj missing or mismatched post_ln/mm.input_norm tensors");
            tripi_mm_close(mm);
            return NULL;
        }
        if (nmerge == 4) {
            int ins = 6;
            const TriPiGgufKv *kwa = tripi_gguf_find_kv(g, "clip.vision.wa_layer_indexes");
            if (kwa && kwa->vtype == TRIPI_GGUF_TYPE_ARRAY && kwa->v.arr.count > 0) {
                ins = (int)tripi_gguf_arr_i64(&kwa->v.arr, 0);
            } else if (tripi_gguf_find_kv(g, "clip.vision.vit_merger_insert_layer")) {
                ins = (int)tripi_gguf_get_i64(g, "clip.vision.vit_merger_insert_layer", 6);
            }
            if (ins < 0 || ins >= nl) {
                set_err(err_buf, err_cap, "minicpmv4_7 invalid vit_merger insert_layer=%d (nl=%d)", ins, nl);
                tripi_mm_close(mm);
                return NULL;
            }
            sp->vit_merger_insert_layer = ins;
            sp->vit_merger_ln1_w = mm_f32_tensor(mm, "v.vit_merger.ln1.weight");
            sp->vit_merger_ln1_b = mm_f32_tensor(mm, "v.vit_merger.ln1.bias");
            sp->vit_merger_q = mm_make_linear(mm, "v.vit_merger.attn_q.weight", "v.vit_merger.attn_q.bias");
            sp->vit_merger_k = mm_make_linear(mm, "v.vit_merger.attn_k.weight", "v.vit_merger.attn_k.bias");
            sp->vit_merger_v = mm_make_linear(mm, "v.vit_merger.attn_v.weight", "v.vit_merger.attn_v.bias");
            sp->vit_merger_o = mm_make_linear(mm, "v.vit_merger.attn_out.weight", "v.vit_merger.attn_out.bias");
            sp->vit_merger_ds_ln_w = mm_f32_tensor(mm, "v.vit_merger.ds_ln.weight");
            sp->vit_merger_ds_ln_b = mm_f32_tensor(mm, "v.vit_merger.ds_ln.bias");
            sp->vit_merger_ds_up   = mm_make_linear(mm, "v.vit_merger.ds_ffn_up.weight", "v.vit_merger.ds_ffn_up.bias");
            sp->vit_merger_ds_down = mm_make_linear(mm, "v.vit_merger.ds_ffn_down.weight", "v.vit_merger.ds_ffn_down.bias");

            const TriPiGgufTensor *tu = tripi_gguf_find_tensor(g, "v.vit_merger.ds_ffn_up.weight");
            uint64_t vff = (tu && tripi_gguf_tensor_eff_ndims(tu) == 2u) ? tu->dims[1] : 0ULL;
            if (!sp->vit_merger_ln1_w || !sp->vit_merger_ds_ln_w || vff == 0ULL || vff > (uint64_t)INT32_MAX ||
                !mm_check_1d_len(g, "v.vit_merger.ln1.weight", (uint64_t)H, true) ||
                !mm_check_1d_len(g, "v.vit_merger.ln1.bias", (uint64_t)H, false) ||
                !mm_check_1d_len(g, "v.vit_merger.ds_ln.weight", (uint64_t)(4 * H), true) ||
                !mm_check_1d_len(g, "v.vit_merger.ds_ln.bias", (uint64_t)(4 * H), false) ||
                !mm_check_linear_shape(g, "v.vit_merger.attn_q.weight", "v.vit_merger.attn_q.bias", (uint64_t)H, (uint64_t)H, true) ||
                !mm_check_linear_shape(g, "v.vit_merger.attn_k.weight", "v.vit_merger.attn_k.bias", (uint64_t)H, (uint64_t)H, true) ||
                !mm_check_linear_shape(g, "v.vit_merger.attn_v.weight", "v.vit_merger.attn_v.bias", (uint64_t)H, (uint64_t)H, true) ||
                !mm_check_linear_shape(g, "v.vit_merger.attn_out.weight", "v.vit_merger.attn_out.bias", (uint64_t)H, (uint64_t)H, true) ||
                !mm_check_linear_shape(g, "v.vit_merger.ds_ffn_up.weight", "v.vit_merger.ds_ffn_up.bias", (uint64_t)(4 * H), vff, true) ||
                !mm_check_linear_shape(g, "v.vit_merger.ds_ffn_down.weight", "v.vit_merger.ds_ffn_down.bias", vff, (uint64_t)H, true)) {
                set_err(err_buf, err_cap, "minicpmv4_7 mmproj missing or mismatched v.vit_merger.* tensors");
                tripi_mm_close(mm);
                return NULL;
            }
            sp->vit_merger_ff = (int)vff;
        }
    }

    if (arch == TRIPI_VIS_ARCH_GEMMA4V) {
        sp->mm0         = mm_make_linear(mm, "mm.input_projection.weight", "");
        sp->mm0_out_dim = pdim;
    } else if (arch == TRIPI_VIS_ARCH_MINICPMV47 && tripi_gguf_find_tensor(g, "mm.up.weight")) {
        const TriPiGgufTensor *mup = tripi_gguf_find_tensor(g, "mm.up.weight");
        uint64_t mid = (mup && tripi_gguf_tensor_eff_ndims(mup) == 2u) ? mup->dims[1] : 0ULL;
        if (mid == 0ULL || mid > (uint64_t)INT32_MAX ||
            !mm_check_linear_shape(g, "mm.up.weight", "mm.up.bias", (uint64_t)(4 * H), mid, true) ||
            !mm_check_linear_shape(g, "mm.down.weight", "mm.down.bias", mid, (uint64_t)pdim, true)) {
            set_err(err_buf, err_cap, "minicpmv4_7 mmproj missing or mismatched mm.up/mm.down projector tensors");
            tripi_mm_close(mm);
            return NULL;
        }
        sp->mm0         = mm_make_linear(mm, "mm.up.weight", "mm.up.bias");
        sp->mm0_out_dim = (int)mid;
        sp->mm2         = mm_make_linear(mm, "mm.down.weight", "mm.down.bias");
    } else if (tripi_gguf_find_tensor(g, "mm.0.weight")) {
        const TriPiGgufTensor *m0 = tripi_gguf_find_tensor(g, "mm.0.weight");
        const TriPiGgufTensor *m2 = tripi_gguf_find_tensor(g, "mm.2.weight");
        if (arch == TRIPI_VIS_ARCH_MINICPMV47) {
            uint64_t mid = (m0 && tripi_gguf_tensor_eff_ndims(m0) == 2u) ? m0->dims[1] : 0ULL;
            if (mid == 0ULL || mid > (uint64_t)INT32_MAX ||
                !mm_check_linear_shape(g, "mm.0.weight", "mm.0.bias", (uint64_t)(4 * H), mid, true) ||
                !mm_check_linear_shape(g, "mm.2.weight", "mm.2.bias", mid, (uint64_t)pdim, true)) {
                set_err(err_buf, err_cap, "minicpmv4_7 mmproj missing or mismatched mm.0/mm.2 projector tensors");
                tripi_mm_close(mm);
                return NULL;
            }
        }
        sp->mm0         = mm_make_linear(mm, "mm.0.weight", "mm.0.bias");
        sp->mm0_out_dim = (int)m0->dims[1];
        const TriPiGgufTensor *m1 = tripi_gguf_find_tensor(g, "mm.1.weight");
        if (m1) {
            sp->mm1         = mm_make_linear(mm, "mm.1.weight", "mm.1.bias");
            sp->mm1_out_dim = (int)m1->dims[1];
        }
        if (m2) sp->mm2 = mm_make_linear(mm, "mm.2.weight", "mm.2.bias");
    } else if (arch != TRIPI_VIS_ARCH_MINICPMV47 && tripi_gguf_find_tensor(g, "mm.1.weight")) {
        const TriPiGgufTensor *m1 = tripi_gguf_find_tensor(g, "mm.1.weight");
        sp->mm0         = mm_make_linear(mm, "mm.1.weight", "mm.1.bias");
        sp->mm0_out_dim = (int)m1->dims[1];
        if (tripi_gguf_find_tensor(g, "mm.2.weight")) sp->mm2 = mm_make_linear(mm, "mm.2.weight", "mm.2.bias");
    }
    sp->layers = mm->layers;

    if (!sp->mm0.w || sp->mm0_out_dim <= 0) {
        set_err(err_buf, err_cap, "mmproj missing required projector weight (mm.0 / mm.input_projection)");
        tripi_mm_close(mm);
        return NULL;
    }
    if (arch == TRIPI_VIS_ARCH_MUSE_GLIMMER && (!sp->mm1.w || sp->mm1_out_dim <= 0 || !sp->mm2.w)) {
        set_err(err_buf, err_cap, "muse-glimmer mmproj missing required mm.1/mm.2 projector weights");
        tripi_mm_close(mm);
        return NULL;
    }
    if ((arch == TRIPI_VIS_ARCH_LFM3VL || arch == TRIPI_VIS_ARCH_QWEN3VL) &&
        !sp->mm2.w && sp->mm0_out_dim != pdim) {
        set_err(err_buf, err_cap, "mmproj missing mm.2 weight and mm.0 out_dim (%d) != proj_dim (%d)",
                sp->mm0_out_dim, pdim);
        tripi_mm_close(mm);
        return NULL;
    }
    if (arch == TRIPI_VIS_ARCH_MINICPMV47 && !sp->mm2.w) {
        set_err(err_buf, err_cap, "minicpmv4_7 mmproj missing required mm.down/mm.2 projector weight");
        tripi_mm_close(mm);
        return NULL;
    }

    /* Optional Mali-G720 GPU vision shader attach (auto fraction resolved from ViT weights) */
    mm->info.vit_weight_type   = mm_vit_weight_type(sp->layers, sp->n_layers);
    mm->info.vis_gpu_frac_auto = isfinite(gpu_frac) && (gpu_frac < 0.0f);
    gpu_frac = tripi_mm_resolve_vis_gpu_frac(gpu_frac, mm->info.vit_weight_type, tripi_mm_cpu_has_bfmmla());
    mm->info.vis_gpu_frac = gpu_frac;
    if (gpu_frac > 0.01f && mm->fn_vis_gpu_attach_ex) {
        int mid = (gpu_mode == 2) ? 2 : 1;
        char sd_buf[1024];
        const char *sd = tripi_resolve_spv_dir(spv_dir, sd_buf, sizeof(sd_buf));
        char spv[1280];
        struct stat st;
        if (sd && tripi_join_path(spv, sizeof(spv), sd, (mid == 2) ? "valhall_vis_i8.spv" : "valhall_vis_bf16.spv") == 0 &&
            stat(spv, &st) == 0 && mm->fn_vis_gpu_attach_ex(sp, spv, gpu_frac, 1024, mid) == 0) {
            mm->info.gpu_active = true;
        }
    }

    const char *vdev = (vpu_device && vpu_device[0]) ? vpu_device : "/dev/video0";
    snprintf(mm->info.vpu_device, sizeof(mm->info.vpu_device), "%s", vdev);
    if (use_vpu > 0)      mm->info.vpu_enabled = (access(vdev, R_OK | W_OK) == 0);
    else if (use_vpu < 0) mm->info.vpu_enabled = (access(vdev, R_OK | W_OK) == 0);
    else                  mm->info.vpu_enabled = false;

    mm->default_vision_size = (default_vision_size > 0) ? default_vision_size : img_sz;
    mm->info.arch       = arch;
    mm->info.n_layers   = nl;
    mm->info.H          = H;
    mm->info.FF         = FF;
    mm->info.n_heads    = nh;
    mm->info.patch_size = ps;
    mm->info.n_merge    = nmerge;
    mm->info.proj_dim       = pdim;
    mm->info.image_size     = img_sz;
    mm->info.max_slice_nums = max_sl;

    char fp_hex[TRIPI_SHA256_HEX];
    if (tripi_sha256_file_full(mmproj_path, fp_hex) != 0) {
        set_err(err_buf, err_cap, "failed to compute full SHA-256 of mmproj file: %s", mmproj_path);
        tripi_mm_close(mm);
        return NULL;
    }
    for (size_t i = 0u; i < TRIPI_SHA256_BYTES; i++) {
        int hi = hex_nibble(fp_hex[i * 2u]);
        int lo = hex_nibble(fp_hex[i * 2u + 1u]);
        if (hi < 0 || lo < 0) {
            set_err(err_buf, err_cap, "failed to parse mmproj SHA-256 hex digest");
            tripi_mm_close(mm);
            return NULL;
        }
        mm->info.mmproj_sha256[i] = (uint8_t)((hi << 4) | lo);
    }
    memcpy(mm->info.mmproj_sha256_hex, fp_hex, TRIPI_SHA256_HEX);
    memcpy(mm->info.mmproj_fp, fp_hex, 24u);
    mm->info.mmproj_fp[24] = '\0';

    bool vc_enabled = true;
    const char *vc_env = getenv("TRIPI_MM_VISION_CACHE");
    if (vc_env && (strcmp(vc_env, "0") == 0 || strcasecmp(vc_env, "false") == 0 ||
                   strcasecmp(vc_env, "off") == 0 || strcasecmp(vc_env, "no") == 0)) {
        vc_enabled = false;
    }
    atomic_store_explicit(&mm->vision_cache_enabled, vc_enabled, memory_order_release);
    mm->info.vision_cache_enabled = vc_enabled;
    return mm;
}

void tripi_mm_close(TriPiMmContext *mm) {
    if (!mm) return;
    if (mm->info.gpu_active && mm->fn_vis_gpu_detach) {
        mm->fn_vis_gpu_detach(&mm->spec);
        mm->info.gpu_active = false;
    }
    for (int i = 0; i < MM_CACHE_SLOTS; i++) free(mm->cache[i].embeds);
    free(mm->layers);
    keep_free(&mm->keep);
    if (mm->gguf) tripi_gguf_close(mm->gguf);
    if (mm->dl_vis) dlclose(mm->dl_vis);
    if (mm->dl_vpu) dlclose(mm->dl_vpu);
    pthread_mutex_destroy(&mm->mu);
    pthread_mutex_destroy(&mm->cache_mu);
    free(mm);
}

void tripi_mm_info(const TriPiMmContext *mm, TriPiMmInfo *out) {
    if (mm && out) {
        *out = mm->info;
        out->vision_cache_enabled = atomic_load_explicit(&mm->vision_cache_enabled, memory_order_acquire);
    }
}

void tripi_mm_set_vision_cache_enabled(TriPiMmContext *mm, bool enabled) {
    if (!mm) return;
    atomic_store_explicit(&mm->vision_cache_enabled, enabled, memory_order_release);
}

bool tripi_mm_vision_cache_enabled(const TriPiMmContext *mm) {
    if (!mm) return false;
    return atomic_load_explicit(&mm->vision_cache_enabled, memory_order_acquire);
}

void tripi_mm_align_resolution(const TriPiMmContext *mm, int req_w, int req_h, int *out_w, int *out_h) {
    int step = (mm && mm->info.patch_size > 0 && mm->info.n_merge > 0)
             ? (mm->info.patch_size * mm->info.n_merge) : 32;
    int def  = (mm && mm->default_vision_size > 0) ? mm->default_vision_size : 240;
    int w = (req_w > 0) ? req_w : def;
    int h = (req_h > 0) ? req_h : def;
    if (w > 1024) w = 1024;
    if (h > 1024) h = 1024;
    w = ((w + step / 2) / step) * step;
    h = ((h + step / 2) / step) * step;
    if (w < step) w = step;
    if (h < step) h = step;
    if (out_w) *out_w = w;
    if (out_h) *out_h = h;
}

static void muse_glimmer_grid_size(int src_w, int src_h, int step, int max_tokens, int *out_w, int *out_h) {
    if (step <= 0) step = 28;
    if (max_tokens < 1) max_tokens = 1024;
    int gx = (src_w + step - 1) / step;
    int gy = (src_h + step - 1) / step;
    if (gx < 1) gx = 1;
    if (gy < 1) gy = 1;
    if (gx * gy > max_tokens) {
        double scale = sqrt((double)max_tokens / (double)(gx * gy));
        gx = (int)floor((double)gx * scale);
        gy = (int)floor((double)gy * scale);
        if (gx < 1) gx = 1;
        if (gy < 1) gy = 1;
        while (gx * gy > max_tokens) {
            if (gx >= gy && gx > 1) gx--;
            else if (gy > 1) gy--;
            else break;
        }
    }
    if (out_w) *out_w = gx * step;
    if (out_h) *out_h = gy * step;
}


void tripi_mm_qwen3vl_grid_size(int src_w, int src_h, int step, int max_tokens, int *out_w, int *out_h) {
    if (step <= 0) step = 32;
    if (max_tokens < 1) max_tokens = 576;
    if (src_w <= 0) src_w = step;
    if (src_h <= 0) src_h = step;
    int gx = (src_w + step / 2) / step;
    int gy = (src_h + step / 2) / step;
    if (gx < 1) gx = 1;
    if (gy < 1) gy = 1;
    if (gx * gy > max_tokens) {
        double scale = sqrt((double)max_tokens / (double)(gx * gy));
        gx = (int)floor((double)gx * scale);
        gy = (int)floor((double)gy * scale);
        if (gx < 1) gx = 1;
        if (gy < 1) gy = 1;
        while (gx * gy > max_tokens) {
            if (gx >= gy && gx > 1) gx--;
            else if (gy > 1) gy--;
            else break;
        }
    }
    if (out_w) *out_w = gx * step;
    if (out_h) *out_h = gy * step;
}


void tripi_mm_lfm3vl_grid_size(int src_w, int src_h, int step, int min_tokens, int max_tokens, int *out_w, int *out_h) {
    if (step <= 0) step = 32;
    if (min_tokens < 1) min_tokens = 64;
    if (max_tokens < min_tokens) max_tokens = min_tokens;
    if (src_w <= 0) src_w = step;
    if (src_h <= 0) src_h = step;
    int gx = (src_w + step / 2) / step;
    int gy = (src_h + step / 2) / step;
    if (gx < 1) gx = 1;
    if (gy < 1) gy = 1;
    if (gx * gy < min_tokens) {
        double scale = sqrt((double)min_tokens / (double)(gx * gy));
        gx = (int)ceil((double)gx * scale);
        gy = (int)ceil((double)gy * scale);
    }
    if (gx * gy > max_tokens) {
        double scale = sqrt((double)max_tokens / (double)(gx * gy));
        gx = (int)floor((double)gx * scale);
        gy = (int)floor((double)gy * scale);
        if (gx < 1) gx = 1;
        if (gy < 1) gy = 1;
        while (gx * gy > max_tokens) {
            if (gx >= gy && gx > 1) gx--;
            else if (gy > 1) gy--;
            else break;
        }
    }
    if (out_w) *out_w = gx * step;
    if (out_h) *out_h = gy * step;
}

/* Round-half-to-even matching Python 3 round() and torch.round() independently of FPU mode */
static int64_t minicpm_round_even_i64(double x) {
    if (!isfinite(x)) return 0;
    if (x >= (double)INT32_MAX) return (int64_t)INT32_MAX;
    if (x <= -(double)INT32_MAX) return -(int64_t)INT32_MAX;
    double fl = floor(x);
    double frac = x - fl;
    int64_t fli = (int64_t)fl;
    if (frac > 0.5) return fli + 1;
    if (frac < 0.5) return fli;
    return (fli & 1LL) ? (fli + 1) : fli;
}

static int minicpm_ensure_divide(double length, int64_t divisor, int64_t max_dim) {
    if (divisor <= 0) divisor = 1;
    if (max_dim < divisor) max_dim = divisor;
    int64_t max_q = max_dim / divisor;
    if (max_q < 1) max_q = 1;
    int64_t q = minicpm_round_even_i64(length / (double)divisor);
    if (q < 1) q = 1;
    if (q > max_q) q = max_q;
    return (int)(q * divisor);
}

static void minicpm_find_best_resize(double h, double w, int scale_res, int ps, int mf,
                                     bool allow_upscale, int *out_h, int *out_w) {
    if ((h * w > (double)scale_res * (double)scale_res) || allow_upscale) {
        double ar = w / h;
        double dh = (double)scale_res / sqrt(ar);
        if (!isfinite(dh) || dh < 1.0) dh = 1.0;
        if (dh > (double)MM_MAX_IMG_DIM) dh = (double)MM_MAX_IMG_DIM;
        int64_t ih = (int64_t)dh;
        double dw = (double)ih * ar;
        if (!isfinite(dw) || dw < 1.0) dw = 1.0;
        if (dw > (double)MM_MAX_IMG_DIM) dw = (double)MM_MAX_IMG_DIM;
        int64_t iw = (int64_t)dw;
        h = (double)ih;
        w = (double)iw;
    }
    int64_t div = (int64_t)ps * (int64_t)mf;
    *out_w = minicpm_ensure_divide(w, div, MM_MAX_IMG_DIM);
    *out_h = minicpm_ensure_divide(h, div, MM_MAX_IMG_DIM);
}

void tripi_mm_minicpmv_slice_plan(
    int src_w, int src_h, int scale_resolution, int patch_size,
    int merge_factor, int max_slice_nums, bool slice_mode,
    TriPiMinicpmSlicePlan *out
) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (src_w <= 0) src_w = 1;
    if (src_h <= 0) src_h = 1;
    if (src_w > MM_MAX_IMG_DIM) src_w = MM_MAX_IMG_DIM;
    if (src_h > MM_MAX_IMG_DIM) src_h = MM_MAX_IMG_DIM;
    if (scale_resolution <= 0) scale_resolution = 448;
    if (scale_resolution > MM_MAX_IMG_DIM) scale_resolution = MM_MAX_IMG_DIM;
    if (patch_size <= 0 || patch_size > 256) patch_size = 14;
    if (merge_factor != 2 && merge_factor != 4) merge_factor = 4;
    if (max_slice_nums < 0) max_slice_nums = 0;
    if (max_slice_nums > TRIPI_MM_MAX_TILES - 1) max_slice_nums = TRIPI_MM_MAX_TILES - 1;

    int best_rows = 0, best_cols = 0;
    if (slice_mode && max_slice_nums >= 2) {
        double log_ratio = log((double)src_w / (double)src_h);
        double ratio = ((double)src_w * (double)src_h) /
                       ((double)scale_resolution * (double)scale_resolution);
        int multiple;
        if (!isfinite(ratio) || ratio >= (double)max_slice_nums) {
            multiple = max_slice_nums;
        } else if (ratio <= 1.0) {
            multiple = 1;
        } else {
            multiple = (int)ceil(ratio);
            if (multiple > max_slice_nums) multiple = max_slice_nums;
        }
        if (multiple > 1) {
            double min_err = 1e300;
            best_rows = 1;
            best_cols = 1;
            int cand[3] = { multiple - 1, multiple, multiple + 1 };
            for (int ci = 0; ci < 3; ci++) {
                int ns = cand[ci];
                if (ns <= 1 || ns > max_slice_nums) continue;
                for (int nr = 1; nr <= ns; nr++) {
                    if ((ns % nr) != 0) continue;
                    int nc = ns / nr;
                    double err = fabs(log_ratio - log((double)nc / (double)nr));
                    if (err < min_err) {
                        min_err = err;
                        best_rows = nr;
                        best_cols = nc;
                    } else if (err == min_err && nr > best_rows) {
                        best_rows = nr;
                        best_cols = nc;
                    }
                }
            }
            if (best_rows * best_cols <= 1) { best_rows = 0; best_cols = 0; }
        }
    }

    int ov_h = 0, ov_w = 0;
    minicpm_find_best_resize((double)src_h, (double)src_w, scale_resolution, patch_size,
                             merge_factor, (best_rows == 0), &ov_h, &ov_w);
    out->overview_w = ov_w;
    out->overview_h = ov_h;

    if (best_rows > 0 && best_cols > 0) {
        int ref_w = minicpm_ensure_divide((double)src_w, (int64_t)best_cols, MM_MAX_IMG_DIM);
        int ref_h = minicpm_ensure_divide((double)src_h, (int64_t)best_rows, MM_MAX_IMG_DIM);
        int sl_h = 0, sl_w = 0;
        minicpm_find_best_resize((double)ref_h / (double)best_rows,
                                 (double)ref_w / (double)best_cols,
                                 scale_resolution, patch_size, merge_factor,
                                 true, &sl_h, &sl_w);
        int64_t rw = (int64_t)sl_w * (int64_t)best_cols;
        int64_t rh = (int64_t)sl_h * (int64_t)best_rows;
        if (rw <= 0 || rh <= 0 || rw > (int64_t)INT32_MAX || rh > (int64_t)INT32_MAX) {
            return;
        }
        out->slice_rows = best_rows;
        out->slice_cols = best_cols;
        out->slice_w    = sl_w;
        out->slice_h    = sl_h;
        out->refine_w   = (int)rw;
        out->refine_h   = (int)rh;
    }
}

/* Pillow-compatible separable Keys bicubic (a = -0.5, antialiased downscale) RGB8 resizer */
static inline double pil_bicubic_weight(double x) {
    if (x < 0.0) x = -x;
    if (x < 1.0) return (1.5 * x - 2.5) * x * x + 1.0;
    if (x < 2.0) return (((x - 5.0) * x + 8.0) * x - 4.0) * (-0.5);
    return 0.0;
}

static inline uint8_t pil_clamp_u8(double v) {
    int iv = (int)floor(v + 0.5);
    if (iv < 0) return 0;
    if (iv > 255) return 255;
    return (uint8_t)iv;
}

typedef struct {
    int     ksize;
    int    *bounds; /* [2 * out_size]: (xmin, count) */
    double *coeffs; /* [out_size * ksize] */
} PilResampleCoeffs;

static int pil_precompute_bicubic(int in_size, int out_size, PilResampleCoeffs *c) {
    memset(c, 0, sizeof(*c));
    double scale = (double)in_size / (double)out_size;
    double filterscale = (scale < 1.0) ? 1.0 : scale;
    double support = 2.0 * filterscale;
    int ksize = (int)ceil(support) * 2 + 1;
    if (ksize < 1) ksize = 1;
    c->ksize  = ksize;
    c->bounds = (int *)calloc((size_t)out_size * 2u, sizeof(int));
    c->coeffs = (double *)calloc((size_t)out_size * (size_t)ksize, sizeof(double));
    if (!c->bounds || !c->coeffs) {
        free(c->bounds); free(c->coeffs);
        memset(c, 0, sizeof(*c));
        return -ENOMEM;
    }
    double ss = 1.0 / filterscale;
    for (int xx = 0; xx < out_size; xx++) {
        double center = ((double)xx + 0.5) * scale;
        int xmin = (int)(center - support + 0.5);
        if (xmin < 0) xmin = 0;
        int xmax = (int)(center + support + 0.5);
        if (xmax > in_size) xmax = in_size;
        int count = xmax - xmin;
        if (count > ksize) count = ksize;
        if (count < 1) { xmin = (xmin >= in_size) ? (in_size - 1) : xmin; count = 1; }
        double *k = c->coeffs + (size_t)xx * (size_t)ksize;
        double sum = 0.0;
        for (int x = 0; x < count; x++) {
            double w = pil_bicubic_weight(((double)(xmin + x) + 0.5 - center) * ss);
            k[x] = w;
            sum += w;
        }
        if (fabs(sum) > 1e-12) {
            double inv = 1.0 / sum;
            for (int x = 0; x < count; x++) k[x] *= inv;
        } else {
            k[0] = 1.0;
            count = 1;
        }
        c->bounds[xx * 2 + 0] = xmin;
        c->bounds[xx * 2 + 1] = count;
    }
    return 0;
}

static void pil_resample_coeffs_free(PilResampleCoeffs *c) {
    free(c->bounds);
    free(c->coeffs);
    memset(c, 0, sizeof(*c));
}

static int pil_bicubic_resize_rgb8(const uint8_t *src, int src_w, int src_h, int src_stride,
                                   uint8_t *dst, int dst_w, int dst_h) {
    if (!src || !dst || src_w <= 0 || src_h <= 0 || dst_w <= 0 || dst_h <= 0 ||
        src_stride < 0 || (uint64_t)src_stride < (uint64_t)src_w * 3ULL) {
        return -EINVAL;
    }
    if (src_w == dst_w && src_h == dst_h) {
        for (int y = 0; y < dst_h; y++) {
            memcpy(dst + (size_t)y * (size_t)dst_w * 3u,
                   src + (size_t)y * (size_t)src_stride,
                   (size_t)dst_w * 3u);
        }
        return 0;
    }
    PilResampleCoeffs ch, cv;
    if (pil_precompute_bicubic(src_w, dst_w, &ch) != 0) return -ENOMEM;
    if (pil_precompute_bicubic(src_h, dst_h, &cv) != 0) {
        pil_resample_coeffs_free(&ch);
        return -ENOMEM;
    }
    uint8_t *tmp = (uint8_t *)malloc((size_t)src_h * (size_t)dst_w * 3u);
    if (!tmp) {
        pil_resample_coeffs_free(&ch);
        pil_resample_coeffs_free(&cv);
        return -ENOMEM;
    }
    /* Horizontal pass: [src_h, src_w, 3] -> [src_h, dst_w, 3] */
    for (int y = 0; y < src_h; y++) {
        const uint8_t *srow = src + (size_t)y * (size_t)src_stride;
        uint8_t       *trow = tmp + (size_t)y * (size_t)dst_w * 3u;
        for (int xx = 0; xx < dst_w; xx++) {
            int xmin  = ch.bounds[xx * 2 + 0];
            int count = ch.bounds[xx * 2 + 1];
            const double *k = ch.coeffs + (size_t)xx * (size_t)ch.ksize;
            double r = 0.0, g = 0.0, b = 0.0;
            for (int i = 0; i < count; i++) {
                const uint8_t *p = srow + (size_t)(xmin + i) * 3u;
                double w = k[i];
                r += (double)p[0] * w;
                g += (double)p[1] * w;
                b += (double)p[2] * w;
            }
            trow[(size_t)xx * 3u + 0u] = pil_clamp_u8(r);
            trow[(size_t)xx * 3u + 1u] = pil_clamp_u8(g);
            trow[(size_t)xx * 3u + 2u] = pil_clamp_u8(b);
        }
    }
    /* Vertical pass: [src_h, dst_w, 3] -> [dst_h, dst_w, 3] */
    const size_t tstride = (size_t)dst_w * 3u;
    for (int yy = 0; yy < dst_h; yy++) {
        int ymin  = cv.bounds[yy * 2 + 0];
        int count = cv.bounds[yy * 2 + 1];
        const double *k = cv.coeffs + (size_t)yy * (size_t)cv.ksize;
        uint8_t *drow = dst + (size_t)yy * tstride;
        for (int xx = 0; xx < dst_w; xx++) {
            double r = 0.0, g = 0.0, b = 0.0;
            size_t xo = (size_t)xx * 3u;
            for (int i = 0; i < count; i++) {
                const uint8_t *p = tmp + (size_t)(ymin + i) * tstride + xo;
                double w = k[i];
                r += (double)p[0] * w;
                g += (double)p[1] * w;
                b += (double)p[2] * w;
            }
            drow[xo + 0u] = pil_clamp_u8(r);
            drow[xo + 1u] = pil_clamp_u8(g);
            drow[xo + 2u] = pil_clamp_u8(b);
        }
    }
    free(tmp);
    pil_resample_coeffs_free(&ch);
    pil_resample_coeffs_free(&cv);
    return 0;
}

static void rgb8_crop_to_chw_f32(const uint8_t *rgb, int stride, int x0, int y0, int w, int h,
                                 const float mean[3], const float std[3], float *chw) {
    const float inv0 = 1.0f / (255.0f * std[0]);
    const float inv1 = 1.0f / (255.0f * std[1]);
    const float inv2 = 1.0f / (255.0f * std[2]);
    const float off0 = -mean[0] / std[0];
    const float off1 = -mean[1] / std[1];
    const float off2 = -mean[2] / std[2];
    const size_t plane = (size_t)w * (size_t)h;
    float *c0 = chw;
    float *c1 = chw + plane;
    float *c2 = chw + 2u * plane;
    for (int y = 0; y < h; y++) {
        const uint8_t *row = rgb + (size_t)(y0 + y) * (size_t)stride + (size_t)x0 * 3u;
        size_t ro = (size_t)y * (size_t)w;
        for (int x = 0; x < w; x++) {
            c0[ro + (size_t)x] = (float)row[(size_t)x * 3u + 0u] * inv0 + off0;
            c1[ro + (size_t)x] = (float)row[(size_t)x * 3u + 1u] * inv1 + off1;
            c2[ro + (size_t)x] = (float)row[(size_t)x * 3u + 2u] * inv2 + off2;
        }
    }
}

static int mm_encode_rgb8_minicpmv47(TriPiMmContext *mm, const uint8_t *rgb, int src_w, int src_h, int src_stride,
                                     int target_w, int target_h, TriPiMmEncodeResult *out,
                                     char *err_buf, size_t err_cap) {
    const int ps     = mm->info.patch_size;
    const int nmerge = mm->info.n_merge;
    const int pdim   = mm->info.proj_dim;
    int64_t step64   = (int64_t)ps * (int64_t)nmerge;
    if (ps <= 0 || ps > 256 || (nmerge != 2 && nmerge != 4) || step64 <= 0 || pdim <= 0) {
        set_err(err_buf, err_cap, "invalid minicpmv4_7 projector geometry");
        return -EINVAL;
    }
    uint64_t min_stride = (uint64_t)src_w * 3ULL;
    if (min_stride > (uint64_t)INT32_MAX ||
        src_stride < 0 || (src_stride > 0 && (uint64_t)src_stride < min_stride)) {
        set_err(err_buf, err_cap, "invalid RGB8 src_stride=%d for width=%d", src_stride, src_w);
        return -EINVAL;
    }
    const int stride = (src_stride > 0) ? src_stride : (int)min_stride;

    TriPiMinicpmSlicePlan plan;
    if (target_w <= 0 && target_h <= 0) {
        int scale_res = (mm->default_vision_size > 0) ? mm->default_vision_size : 448;
        tripi_mm_minicpmv_slice_plan(src_w, src_h, scale_res, ps, nmerge,
                                     mm->info.max_slice_nums, (mm->info.max_slice_nums > 0), &plan);
    } else {
        memset(&plan, 0, sizeof(plan));
        tripi_mm_align_resolution(mm, target_w, target_h, &plan.overview_w, &plan.overview_h);
    }

    const int n_slices = (plan.slice_rows > 0 && plan.slice_cols > 0) ? (plan.slice_rows * plan.slice_cols) : 0;
    const int n_tiles  = 1 + n_slices;
    if (n_tiles > TRIPI_MM_MAX_TILES) {
        set_err(err_buf, err_cap, "minicpmv4_7 tile count %d exceeds limit %d", n_tiles, TRIPI_MM_MAX_TILES);
        return -EINVAL;
    }

    const int64_t ov_gx64 = (int64_t)plan.overview_w / step64;
    const int64_t ov_gy64 = (int64_t)plan.overview_h / step64;
    uint64_t ov_toks64 = 0ULL;
    if (ov_gx64 <= 0 || ov_gy64 <= 0 ||
        __builtin_mul_overflow((uint64_t)ov_gx64, (uint64_t)ov_gy64, &ov_toks64) ||
        ov_toks64 == 0ULL || ov_toks64 > 65536ULL) {
        set_err(err_buf, err_cap, "invalid minicpmv4_7 overview grid (%lldx%lld)",
                (long long)ov_gx64, (long long)ov_gy64);
        return -EINVAL;
    }
    const int ov_gx = (int)ov_gx64;
    const int ov_gy = (int)ov_gy64;
    const int ov_toks = (int)ov_toks64;

    int sl_gx = 0, sl_gy = 0, sl_toks = 0;
    uint64_t sl_all64 = 0ULL;
    if (n_slices > 0) {
        int64_t sl_gx64 = (int64_t)plan.slice_w / step64;
        int64_t sl_gy64 = (int64_t)plan.slice_h / step64;
        uint64_t sl_toks64 = 0ULL;
        if (sl_gx64 <= 0 || sl_gy64 <= 0 ||
            __builtin_mul_overflow((uint64_t)sl_gx64, (uint64_t)sl_gy64, &sl_toks64) ||
            sl_toks64 == 0ULL || sl_toks64 > 65536ULL ||
            __builtin_mul_overflow((uint64_t)n_slices, sl_toks64, &sl_all64) ||
            sl_all64 > 65536ULL * TRIPI_MM_MAX_TILES) {
            set_err(err_buf, err_cap, "invalid minicpmv4_7 slice grid");
            return -EINVAL;
        }
        sl_gx   = (int)sl_gx64;
        sl_gy   = (int)sl_gy64;
        sl_toks = (int)sl_toks64;
    }
    uint64_t total_toks64 = 0ULL;
    if (__builtin_add_overflow(ov_toks64, sl_all64, &total_toks64) ||
        total_toks64 == 0ULL || total_toks64 > (uint64_t)INT32_MAX) {
        set_err(err_buf, err_cap, "invalid minicpmv4_7 total token count");
        return -EINVAL;
    }

    uint64_t emb_elems = 0ULL;
    if (__builtin_mul_overflow(total_toks64, (uint64_t)pdim, &emb_elems) ||
        emb_elems > (uint64_t)(SIZE_MAX / sizeof(float))) {
        set_err(err_buf, err_cap, "minicpmv4_7 embedding buffer size overflow");
        return -EINVAL;
    }
    uint64_t ov_pix = 0ULL, ov_rgb_nb = 0ULL, ov_chw_nb = 0ULL;
    if (__builtin_mul_overflow((uint64_t)plan.overview_w, (uint64_t)plan.overview_h, &ov_pix) ||
        __builtin_mul_overflow(ov_pix, 3ULL, &ov_rgb_nb) ||
        __builtin_mul_overflow(ov_rgb_nb, sizeof(float), &ov_chw_nb) ||
        ov_chw_nb > (uint64_t)SIZE_MAX) {
        set_err(err_buf, err_cap, "minicpmv4_7 overview image buffer size overflow");
        return -EINVAL;
    }
    float *emb = (float *)aligned64_alloc((size_t)emb_elems * sizeof(float));
    if (!emb) return -ENOMEM;

    double prep_ms = 0.0, enc_ms = 0.0;
    int written_toks = 0;

    /* Tile 0: overview image (PIL bicubic resize -> normalize -> ViT encode) */
    {
        double tp0 = mono_sec();
        uint8_t *ov_rgb = (uint8_t *)malloc((size_t)ov_rgb_nb);
        float   *ov_chw = (float *)aligned64_alloc((size_t)ov_chw_nb);
        if (!ov_rgb || !ov_chw) {
            free(ov_rgb); free(ov_chw); free(emb);
            return -ENOMEM;
        }
        int rrc = pil_bicubic_resize_rgb8(rgb, src_w, src_h, stride, ov_rgb, plan.overview_w, plan.overview_h);
        if (rrc == 0) {
            rgb8_crop_to_chw_f32(ov_rgb, plan.overview_w * 3, 0, 0, plan.overview_w, plan.overview_h,
                                 mm->mean, mm->std, ov_chw);
        }
        free(ov_rgb);
        prep_ms += (mono_sec() - tp0) * 1e3;
        if (rrc != 0) { free(ov_chw); free(emb); return rrc; }

        pthread_mutex_lock(&mm->mu);
        double te0 = mono_sec();
        int nt = mm->fn_vis_encode(&mm->spec, ov_chw, plan.overview_w, plan.overview_h, emb, ov_toks);
        enc_ms += (mono_sec() - te0) * 1e3;
        pthread_mutex_unlock(&mm->mu);
        free(ov_chw);
        if (nt != ov_toks) {
            free(emb);
            set_err(err_buf, err_cap, "tripi_vision_encode overview failed (got %d, expected %d)", nt, ov_toks);
            return (nt < 0) ? nt : -EIO;
        }
        out->tile_tok_counts[0] = nt;
        out->tile_grid_h[0]     = ov_gy;
        out->tile_grid_w[0]     = ov_gx;
        written_toks += nt;
    }

    /* Tiles 1..n_slices: single refined PIL bicubic resize + row-major crops */
    if (n_slices > 0) {
        uint64_t ref_pix = 0ULL, ref_rgb_nb = 0ULL, sl_pix = 0ULL, sl_rgb_nb = 0ULL, sl_chw_nb = 0ULL;
        if (plan.refine_w <= 0 || plan.refine_h <= 0 || plan.slice_w <= 0 || plan.slice_h <= 0 ||
            __builtin_mul_overflow((uint64_t)plan.refine_w, (uint64_t)plan.refine_h, &ref_pix) ||
            __builtin_mul_overflow(ref_pix, 3ULL, &ref_rgb_nb) || ref_rgb_nb > (uint64_t)SIZE_MAX ||
            __builtin_mul_overflow((uint64_t)plan.slice_w, (uint64_t)plan.slice_h, &sl_pix) ||
            __builtin_mul_overflow(sl_pix, 3ULL, &sl_rgb_nb) ||
            __builtin_mul_overflow(sl_rgb_nb, sizeof(float), &sl_chw_nb) || sl_chw_nb > (uint64_t)SIZE_MAX) {
            free(emb);
            set_err(err_buf, err_cap, "minicpmv4_7 slice image buffer size overflow");
            return -EINVAL;
        }
        double tp0 = mono_sec();
        uint8_t *ref_rgb = (uint8_t *)malloc((size_t)ref_rgb_nb);
        float   *sl_chw  = (float *)aligned64_alloc((size_t)sl_chw_nb);
        if (!ref_rgb || !sl_chw) {
            free(ref_rgb); free(sl_chw); free(emb);
            return -ENOMEM;
        }
        int rrc = pil_bicubic_resize_rgb8(rgb, src_w, src_h, stride, ref_rgb, plan.refine_w, plan.refine_h);
        prep_ms += (mono_sec() - tp0) * 1e3;
        if (rrc != 0) { free(ref_rgb); free(sl_chw); free(emb); return rrc; }

        int ti = 1;
        for (int r = 0; r < plan.slice_rows; r++) {
            for (int c = 0; c < plan.slice_cols; c++, ti++) {
                double tps = mono_sec();
                rgb8_crop_to_chw_f32(ref_rgb, plan.refine_w * 3,
                                     c * plan.slice_w, r * plan.slice_h,
                                     plan.slice_w, plan.slice_h,
                                     mm->mean, mm->std, sl_chw);
                prep_ms += (mono_sec() - tps) * 1e3;

                pthread_mutex_lock(&mm->mu);
                double te0 = mono_sec();
                int nt = mm->fn_vis_encode(&mm->spec, sl_chw, plan.slice_w, plan.slice_h,
                                           emb + (size_t)written_toks * (size_t)pdim, sl_toks);
                enc_ms += (mono_sec() - te0) * 1e3;
                pthread_mutex_unlock(&mm->mu);
                if (nt != sl_toks) {
                    free(ref_rgb); free(sl_chw); free(emb);
                    set_err(err_buf, err_cap, "tripi_vision_encode slice %d failed (got %d, expected %d)",
                            ti, nt, sl_toks);
                    return (nt < 0) ? nt : -EIO;
                }
                out->tile_tok_counts[ti] = nt;
                out->tile_grid_h[ti]     = sl_gy;
                out->tile_grid_w[ti]     = sl_gx;
                written_toks += nt;
            }
        }
        free(ref_rgb);
        free(sl_chw);
    }

    out->embeds     = emb;
    out->n_tokens   = written_toks;
    out->proj_dim   = pdim;
    out->img_w      = plan.overview_w;
    out->img_h      = plan.overview_h;
    out->n_frames   = 1;
    out->slice_rows = plan.slice_rows;
    out->slice_cols = plan.slice_cols;
    out->n_tiles    = n_tiles;
    out->prep_ms    = prep_ms;
    out->encode_ms  = enc_ms;
    return 0;
}

int tripi_mm_encode_rgb8(TriPiMmContext *mm, const uint8_t *rgb, int src_w, int src_h, int src_stride,
                         int target_w, int target_h, TriPiMmEncodeResult *out,
                         char *err_buf, size_t err_cap) {
    if (!mm || !rgb || !out || src_w <= 0 || src_h <= 0 ||
        src_w > MM_MAX_IMG_DIM || src_h > MM_MAX_IMG_DIM) {
        set_err(err_buf, err_cap, "invalid RGB8 image dimensions (%dx%d)", src_w, src_h);
        return -EINVAL;
    }
    if (src_stride < 0 || (src_stride > 0 && (uint64_t)src_stride < (uint64_t)src_w * 3ULL)) {
        set_err(err_buf, err_cap, "invalid RGB8 src_stride=%d for width=%d", src_stride, src_w);
        return -EINVAL;
    }
    memset(out, 0, sizeof(*out));
    if (mm->info.arch == TRIPI_VIS_ARCH_MINICPMV47) {
        return mm_encode_rgb8_minicpmv47(mm, rgb, src_w, src_h, src_stride,
                                         target_w, target_h, out, err_buf, err_cap);
    }
    int tw = 0, th = 0;
    int step = mm->info.patch_size * mm->info.n_merge;
    if (mm->info.arch == TRIPI_VIS_ARCH_MUSE_GLIMMER && target_w <= 0 && target_h <= 0) {
        int def = (mm->default_vision_size > 0) ? mm->default_vision_size : 896;
        int64_t side = (step > 0) ? (int64_t)(def / step) : 32LL;
        int64_t max_t64 = (side > 0 && side <= 4096LL) ? (side * side) : 1024LL;
        muse_glimmer_grid_size(src_w, src_h, step, (int)max_t64, &tw, &th);
    } else if (mm->info.arch == TRIPI_VIS_ARCH_QWEN3VL && target_w <= 0 && target_h <= 0) {
        int def = (mm->default_vision_size > 0) ? mm->default_vision_size : 768;
        int64_t side = (step > 0) ? (int64_t)(def / step) : 24LL;
        int64_t max_t64 = (side > 0 && side <= 4096LL) ? (side * side) : 576LL;
        tripi_mm_qwen3vl_grid_size(src_w, src_h, step, (int)max_t64, &tw, &th);
    } else if (mm->info.arch == TRIPI_VIS_ARCH_LFM3VL && target_w <= 0 && target_h <= 0) {
        int def = (mm->default_vision_size > 0) ? mm->default_vision_size : 512;
        int64_t side = (step > 0) ? (int64_t)(def / step) : 16LL;
        int64_t max_t64 = (side > 0 && side <= 4096LL) ? (side * side) : 256LL;
        tripi_mm_lfm3vl_grid_size(src_w, src_h, step, 64, (int)max_t64, &tw, &th);
    } else {
        tripi_mm_align_resolution(mm, target_w, target_h, &tw, &th);
    }
    if (step <= 0 || tw <= 0 || th <= 0 || mm->info.proj_dim <= 0) {
        set_err(err_buf, err_cap, "invalid aligned vision grid dimensions");
        return -EINVAL;
    }
    int64_t gx = (int64_t)(tw / step);
    int64_t gy = (int64_t)(th / step);
    int64_t max_tok64 = gx * gy;
    if (gx <= 0 || gy <= 0 || max_tok64 <= 0 || max_tok64 > INT32_MAX) {
        set_err(err_buf, err_cap, "aligned grid token count invalid or overflow");
        return -EINVAL;
    }
    int max_tok = (int)max_tok64;

    uint64_t chw_elems = 0ULL, emb_elems = 0ULL;
    if (__builtin_mul_overflow((uint64_t)tw, (uint64_t)th, &chw_elems) ||
        __builtin_mul_overflow(chw_elems, 3ULL, &chw_elems) ||
        chw_elems > (uint64_t)(SIZE_MAX / sizeof(float)) ||
        __builtin_mul_overflow((uint64_t)max_tok, (uint64_t)mm->info.proj_dim, &emb_elems) ||
        emb_elems > (uint64_t)(SIZE_MAX / sizeof(float))) {
        set_err(err_buf, err_cap, "vision buffer size overflow");
        return -EINVAL;
    }

    float *chw = (float *)aligned64_alloc((size_t)chw_elems * sizeof(float));
    float *emb = (float *)aligned64_alloc((size_t)emb_elems * sizeof(float));
    if (!chw || !emb) { free(chw); free(emb); return -ENOMEM; }

    double tp0 = mono_sec();
    mm->fn_vpu_rgb8_to_chw(rgb, src_w, src_h, (src_stride > 0) ? src_stride : (src_w * 3),
                           chw, tw, th, mm->mean, mm->std);
    double prep_ms = (mono_sec() - tp0) * 1e3;

    pthread_mutex_lock(&mm->mu);
    double te0 = mono_sec();
    int n_out = mm->fn_vis_encode(&mm->spec, chw, tw, th, emb, max_tok);
    double enc_ms = (mono_sec() - te0) * 1e3;
    pthread_mutex_unlock(&mm->mu);
    free(chw);

    if (n_out <= 0) {
        free(emb);
        set_err(err_buf, err_cap, "tripi_vision_encode failed (%d)", n_out);
        return (n_out < 0) ? n_out : -EIO;
    }
    out->embeds    = emb;
    out->n_tokens  = n_out;
    out->proj_dim  = mm->info.proj_dim;
    out->img_w     = tw;
    out->img_h     = th;
    out->n_frames  = 1;
    out->prep_ms   = prep_ms;
    out->encode_ms = enc_ms;
    return 0;
}

static void mm_sha_u8(TriPiSha256 *sh, uint8_t v) {
    tripi_sha256_update(sh, &v, 1u);
}

static void mm_sha_le32(TriPiSha256 *sh, uint32_t v) {
    uint8_t b[4] = {
        (uint8_t)(v & 0xFFu),
        (uint8_t)((v >> 8) & 0xFFu),
        (uint8_t)((v >> 16) & 0xFFu),
        (uint8_t)((v >> 24) & 0xFFu)
    };
    tripi_sha256_update(sh, b, 4u);
}

static void mm_sha_le64(TriPiSha256 *sh, uint64_t v) {
    uint8_t b[8];
    for (int i = 0; i < 8; i++) b[i] = (uint8_t)((v >> (i * 8)) & 0xFFu);
    tripi_sha256_update(sh, b, 8u);
}

static void mm_sha_f32_le(TriPiSha256 *sh, float f) {
    uint32_t u = 0u;
    memcpy(&u, &f, 4u);
    mm_sha_le32(sh, u);
}

static void mm_video_meta_sha256(
    uint32_t vw, uint32_t vh, int tw, int th, int n_want, const uint64_t *want_pts,
    uint8_t out_sha[TRIPI_SHA256_BYTES]
) {
    TriPiSha256 sh;
    tripi_sha256_init(&sh);
    tripi_sha256_update(&sh, "VIDMETA|", 8u);
    mm_sha_le32(&sh, vw);
    mm_sha_le32(&sh, vh);
    mm_sha_le32(&sh, (uint32_t)tw);
    mm_sha_le32(&sh, (uint32_t)th);
    mm_sha_le32(&sh, (uint32_t)n_want);
    for (int i = 0; i < n_want; i++) mm_sha_le64(&sh, want_pts[i]);
    tripi_sha256_final(&sh, out_sha);
}

static int mm_plan_image_tiles_meta(
    const TriPiMmContext *mm, int src_w, int src_h, int target_w, int target_h,
    int *out_slice_rows, int *out_slice_cols, int *out_n_tiles,
    int out_tile_toks[TRIPI_MM_MAX_TILES],
    int out_tile_gh[TRIPI_MM_MAX_TILES],
    int out_tile_gw[TRIPI_MM_MAX_TILES],
    char *err_buf, size_t err_cap
) {
    *out_slice_rows = 0;
    *out_slice_cols = 0;
    *out_n_tiles    = 0;
    memset(out_tile_toks, 0, sizeof(int) * TRIPI_MM_MAX_TILES);
    memset(out_tile_gh,   0, sizeof(int) * TRIPI_MM_MAX_TILES);
    memset(out_tile_gw,   0, sizeof(int) * TRIPI_MM_MAX_TILES);
    if (!mm || mm->info.arch != TRIPI_VIS_ARCH_MINICPMV47) return 0;

    const int ps     = mm->info.patch_size;
    const int nmerge = mm->info.n_merge;
    int64_t step64   = (int64_t)ps * (int64_t)nmerge;
    if (ps <= 0 || ps > 256 || (nmerge != 2 && nmerge != 4) || step64 <= 0) {
        set_err(err_buf, err_cap, "invalid minicpmv4_7 projector geometry");
        return -EINVAL;
    }
    TriPiMinicpmSlicePlan plan;
    if (target_w <= 0 && target_h <= 0) {
        int scale_res = (mm->default_vision_size > 0) ? mm->default_vision_size : 448;
        tripi_mm_minicpmv_slice_plan(src_w, src_h, scale_res, ps, nmerge,
                                     mm->info.max_slice_nums, (mm->info.max_slice_nums > 0), &plan);
    } else {
        memset(&plan, 0, sizeof(plan));
        tripi_mm_align_resolution(mm, target_w, target_h, &plan.overview_w, &plan.overview_h);
    }
    const int n_slices = (plan.slice_rows > 0 && plan.slice_cols > 0) ? (plan.slice_rows * plan.slice_cols) : 0;
    const int n_tiles  = 1 + n_slices;
    if (n_tiles > TRIPI_MM_MAX_TILES) {
        set_err(err_buf, err_cap, "minicpmv4_7 tile count %d exceeds limit %d", n_tiles, TRIPI_MM_MAX_TILES);
        return -EINVAL;
    }
    const int64_t ov_gx64 = (int64_t)plan.overview_w / step64;
    const int64_t ov_gy64 = (int64_t)plan.overview_h / step64;
    uint64_t ov_toks64 = 0ULL;
    if (ov_gx64 <= 0 || ov_gy64 <= 0 ||
        __builtin_mul_overflow((uint64_t)ov_gx64, (uint64_t)ov_gy64, &ov_toks64) ||
        ov_toks64 == 0ULL || ov_toks64 > 65536ULL) {
        set_err(err_buf, err_cap, "invalid minicpmv4_7 overview grid");
        return -EINVAL;
    }
    out_tile_toks[0] = (int)ov_toks64;
    out_tile_gh[0]   = (int)ov_gy64;
    out_tile_gw[0]   = (int)ov_gx64;
    if (n_slices > 0) {
        const int64_t sl_gx64 = (int64_t)plan.slice_w / step64;
        const int64_t sl_gy64 = (int64_t)plan.slice_h / step64;
        uint64_t sl_toks64 = 0ULL;
        if (sl_gx64 <= 0 || sl_gy64 <= 0 ||
            __builtin_mul_overflow((uint64_t)sl_gx64, (uint64_t)sl_gy64, &sl_toks64) ||
            sl_toks64 == 0ULL || sl_toks64 > 65536ULL) {
            set_err(err_buf, err_cap, "invalid minicpmv4_7 slice grid");
            return -EINVAL;
        }
        for (int ti = 1; ti < n_tiles; ti++) {
            out_tile_toks[ti] = (int)sl_toks64;
            out_tile_gh[ti]   = (int)sl_gy64;
            out_tile_gw[ti]   = (int)sl_gx64;
        }
    }
    *out_slice_rows = plan.slice_rows;
    *out_slice_cols = plan.slice_cols;
    *out_n_tiles    = n_tiles;
    return 0;
}

int tripi_mm_compute_canonical_media_digest(
    const uint8_t mmproj_sha256[32],
    int vis_arch, int default_vision_size, int max_slice_nums,
    int patch_size, int n_merge,
    const float mean[3], const float std[3],
    const TriPiMmDigestItem *items, int n_items,
    uint8_t out_digest[32]
) {
    if (!mmproj_sha256 || !mean || !std || !items || !out_digest ||
        n_items <= 0 || n_items > TRIPI_MM_MAX_ITEMS) {
        return -EINVAL;
    }
    uint8_t any = 0u;
    for (size_t i = 0u; i < TRIPI_SHA256_BYTES; i++) any = (uint8_t)(any | mmproj_sha256[i]);
    if (any == 0u) return -EINVAL;

    TriPiSha256 sh;
    tripi_sha256_init(&sh);
    tripi_sha256_update(&sh, "TRIPI-MM-MHSP-V3|", 17u);
    mm_sha_le32(&sh, (uint32_t)TRIPI_SHA256_BYTES);
    tripi_sha256_update(&sh, mmproj_sha256, TRIPI_SHA256_BYTES);
    mm_sha_le32(&sh, (uint32_t)vis_arch);
    mm_sha_le32(&sh, (uint32_t)default_vision_size);
    mm_sha_le32(&sh, (uint32_t)max_slice_nums);
    mm_sha_le32(&sh, (uint32_t)patch_size);
    mm_sha_le32(&sh, (uint32_t)n_merge);
    for (int c = 0; c < 3; c++) mm_sha_f32_le(&sh, mean[c]);
    for (int c = 0; c < 3; c++) mm_sha_f32_le(&sh, std[c]);
    mm_sha_le32(&sh, (uint32_t)n_items);
    for (int i = 0; i < n_items; i++) {
        const TriPiMmDigestItem *it = &items[i];
        mm_sha_le32(&sh, (uint32_t)i);
        mm_sha_u8(&sh, it->is_video ? 1u : 0u);
        mm_sha_le32(&sh, (uint32_t)it->target_w);
        mm_sha_le32(&sh, (uint32_t)it->target_h);
        mm_sha_le64(&sh, it->raw_len);
        tripi_sha256_update(&sh, it->raw_sha256, TRIPI_SHA256_BYTES);
        mm_sha_le32(&sh, (uint32_t)it->decoded_w);
        mm_sha_le32(&sh, (uint32_t)it->decoded_h);
        tripi_sha256_update(&sh, it->decoded_rgb8_sha256, TRIPI_SHA256_BYTES);
        mm_sha_le32(&sh, (uint32_t)it->slice_rows);
        mm_sha_le32(&sh, (uint32_t)it->slice_cols);
        if (it->n_tiles < 0 || it->n_tiles > TRIPI_MM_MAX_TILES) return -EINVAL;
        int nt = it->n_tiles;
        mm_sha_le32(&sh, (uint32_t)nt);
        for (int t = 0; t < nt; t++) {
            mm_sha_le32(&sh, (uint32_t)it->tile_tok_counts[t]);
            mm_sha_le32(&sh, (uint32_t)it->tile_grid_h[t]);
            mm_sha_le32(&sh, (uint32_t)it->tile_grid_w[t]);
        }
    }
    tripi_sha256_final(&sh, out_digest);
    return 0;
}

int tripi_mm_encode_image_bytes_ex(TriPiMmContext *mm, const uint8_t *raw, size_t raw_len,
                                   int target_w, int target_h, bool disable_vision_cache,
                                   TriPiMmEncodeResult *out,
                                   char *err_buf, size_t err_cap) {
    if (!mm || !raw || raw_len == 0 || !out) {
        set_err(err_buf, err_cap, "empty image payload");
        return -EINVAL;
    }
    if (raw_len > TRIPI_MM_MAX_MEDIA_BYTES) {
        set_err(err_buf, err_cap, "image payload exceeds %u byte limit", TRIPI_MM_MAX_MEDIA_BYTES);
        return -EMSGSIZE;
    }

    const bool auto_aspect = ((mm->info.arch == TRIPI_VIS_ARCH_MUSE_GLIMMER ||
                               mm->info.arch == TRIPI_VIS_ARCH_QWEN3VL ||
                               mm->info.arch == TRIPI_VIS_ARCH_LFM3VL ||
                               mm->info.arch == TRIPI_VIS_ARCH_MINICPMV47) &&
                              target_w <= 0 && target_h <= 0);
    int tw = 0, th = 0;
    if (!auto_aspect) {
        tripi_mm_align_resolution(mm, target_w, target_h, &tw, &th);
    }

    const bool use_cache = (!disable_vision_cache &&
                            atomic_load_explicit(&mm->vision_cache_enabled, memory_order_acquire));
    char key_hex[TRIPI_SHA256_HEX];
    if (use_cache) {
        /* Cache key: full 32B mmproj_sha256 + raw bytes + target/aligned dims + mean/std */
        TriPiSha256 sh;
        tripi_sha256_init(&sh);
        tripi_sha256_update(&sh, "IMG|", 4);
        tripi_sha256_update(&sh, mm->info.mmproj_sha256, TRIPI_SHA256_BYTES);
        if (auto_aspect) {
            int def = mm->default_vision_size;
            int msl = mm->info.max_slice_nums;
            tripi_sha256_update(&sh, &target_w, sizeof(target_w));
            tripi_sha256_update(&sh, &target_h, sizeof(target_h));
            tripi_sha256_update(&sh, &def, sizeof(def));
            tripi_sha256_update(&sh, &msl, sizeof(msl));
        } else {
            tripi_sha256_update(&sh, &tw, sizeof(tw));
            tripi_sha256_update(&sh, &th, sizeof(th));
        }
        tripi_sha256_update(&sh, mm->mean, sizeof(mm->mean));
        tripi_sha256_update(&sh, mm->std, sizeof(mm->std));
        tripi_sha256_update(&sh, raw, raw_len);
        uint8_t dig[TRIPI_SHA256_BYTES];
        tripi_sha256_final(&sh, dig);
        tripi_sha256_hex(dig, key_hex);

        if (mm_cache_lookup(mm, key_hex, out)) return 0;
    }

    int iw = 0, ih = 0;
    stbi_uc *rgb = tripi_mm_decode_rgb8_memory(raw, raw_len, &iw, &ih, err_buf, err_cap);
    if (!rgb) return -EINVAL;

    uint8_t rgb_sha[TRIPI_SHA256_BYTES];
    {
        TriPiSha256 rsh;
        tripi_sha256_init(&rsh);
        tripi_sha256_update(&rsh, rgb, (size_t)iw * (size_t)ih * 3u);
        tripi_sha256_final(&rsh, rgb_sha);
    }

    int rc = tripi_mm_encode_rgb8(mm, rgb, iw, ih, iw * 3, auto_aspect ? 0 : tw, auto_aspect ? 0 : th,
                                  out, err_buf, err_cap);
    tripi_stbi_image_free(rgb);
    if (rc == 0) {
        out->decoded_w = iw;
        out->decoded_h = ih;
        memcpy(out->decoded_rgb8_sha256, rgb_sha, TRIPI_SHA256_BYTES);
        if (use_cache) mm_cache_store(mm, key_hex, out);
    }
    return rc;
}

int tripi_mm_encode_image_bytes(TriPiMmContext *mm, const uint8_t *raw, size_t raw_len,
                                int target_w, int target_h, TriPiMmEncodeResult *out,
                                char *err_buf, size_t err_cap) {
    return tripi_mm_encode_image_bytes_ex(mm, raw, raw_len, target_w, target_h, false,
                                          out, err_buf, err_cap);
}

void tripi_mm_encode_result_free(TriPiMmEncodeResult *res) {
    if (!res) return;
    free(res->embeds);
    memset(res, 0, sizeof(*res));
}

/* ============================================================================
 * 5. Bounded 3-Slot Pipelined Linlon VPU -> A520 Prep -> Mali/CPU ViT Encoder
 * ============================================================================ */
typedef struct {
    float   *chw;
    uint64_t pts_us;
    double   prep_ms;
    bool     ready;
} PipeSlot;

typedef struct {
    TriPiMmContext         *mm;
    const TriPiVideoStream *vs;
    int                     target_w;
    int                     target_h;
    int                     n_want;
    uint64_t                want_pts[TRIPI_MM_MAX_FRAMES];

    pthread_mutex_t         qmu;
    pthread_cond_t          q_not_empty;
    pthread_cond_t          q_not_full;
    PipeSlot                slots[MM_PIPE_SLOTS];
    int                     head;
    int                     tail;
    int                     count;
    bool                    producer_done;
    bool                    cancel;
    int                     producer_err;
    char                    err_msg[256];
    double                  vpu_ms;
    uint32_t                vpu_pixfmt;
} VpuPipeCtx;

static int cmp_u64_asc(const void *a, const void *b) {
    uint64_t va = *(const uint64_t *)a, vb = *(const uint64_t *)b;
    return (va > vb) ? 1 : ((va < vb) ? -1 : 0);
}

static void vpu_pipe_push_frame(VpuPipeCtx *ctx, TriPiVpuDecoder *vpu, const TriPiVpuFrame *fr,
                                int *picked, bool *picked_mask) {
    /* Match frame PTS against nearest unpicked target PTS (handles decode-vs-presentation order) */
    int match = -1;
    uint64_t best_diff = UINT64_MAX;
    for (int i = 0; i < ctx->n_want; i++) {
        if (picked_mask[i]) continue;
        uint64_t diff = (fr->timestamp_us >= ctx->want_pts[i])
                      ? (fr->timestamp_us - ctx->want_pts[i])
                      : (ctx->want_pts[i] - fr->timestamp_us);
        if (diff == 0) { match = i; best_diff = 0; break; }
        if (diff < best_diff && diff <= 20000ULL) { best_diff = diff; match = i; }
    }
    if (match < 0) return;

    if (ctx->mm->fn_vpu_acquire(vpu, fr->buf_index, fr->generation) != 0) return;

    size_t chw_bytes = 3u * (size_t)ctx->target_w * (size_t)ctx->target_h * sizeof(float);
    float *chw = (float *)aligned64_alloc(chw_bytes);
    double tp0 = mono_sec();
    int prc = chw ? ctx->mm->fn_vpu_frame_to_chw(fr, chw, ctx->target_w, ctx->target_h,
                                                 ctx->mm->mean, ctx->mm->std) : -ENOMEM;
    double pms = (mono_sec() - tp0) * 1e3;
    /* Release DMA-BUF slot immediately once CPU prep finishes (before ViT runs on main thread!) */
    (void)ctx->mm->fn_vpu_release_gen(vpu, fr->buf_index, fr->generation);

    if (prc != 0) {
        free(chw);
        pthread_mutex_lock(&ctx->qmu);
        if (ctx->producer_err == 0) {
            ctx->producer_err = prc;
            snprintf(ctx->err_msg, sizeof(ctx->err_msg), "tripi_vpu_frame_to_chw_f32 failed (%d)", prc);
        }
        pthread_mutex_unlock(&ctx->qmu);
        return;
    }

    picked_mask[match] = true;
    (*picked)++;

    pthread_mutex_lock(&ctx->qmu);
    while (ctx->count >= MM_PIPE_SLOTS && !ctx->cancel) {
        pthread_cond_wait(&ctx->q_not_full, &ctx->qmu);
    }
    if (ctx->cancel) {
        free(chw);
    } else {
        PipeSlot *sl = &ctx->slots[ctx->tail];
        sl->chw     = chw;
        sl->pts_us  = fr->timestamp_us;
        sl->prep_ms = pms;
        sl->ready   = true;
        ctx->tail   = (ctx->tail + 1) % MM_PIPE_SLOTS;
        ctx->count++;
        pthread_cond_signal(&ctx->q_not_empty);
    }
    pthread_mutex_unlock(&ctx->qmu);
}

static void *vpu_producer_thread(void *arg) {
    VpuPipeCtx *ctx = (VpuPipeCtx *)arg;
    pin_a520_thread();

    double t0 = mono_sec();
    TriPiVpuDecoder *vpu = ctx->mm->fn_vpu_open(ctx->mm->info.vpu_device, ctx->vs->codec_fourcc,
                                                TRIPI_VPU_FMT_RGBM, ctx->vs->width, ctx->vs->height);
    if (!vpu) {
        pthread_mutex_lock(&ctx->qmu);
        ctx->producer_err = -ENODEV;
        snprintf(ctx->err_msg, sizeof(ctx->err_msg), "failed to open Linlon VPU %s", ctx->mm->info.vpu_device);
        ctx->producer_done = true;
        pthread_cond_broadcast(&ctx->q_not_empty);
        pthread_mutex_unlock(&ctx->qmu);
        return NULL;
    }

    bool picked_mask[TRIPI_MM_MAX_FRAMES];
    memset(picked_mask, 0, sizeof(picked_mask));
    int picked = 0;

    for (int i = 0; i < ctx->vs->n_aus && picked < ctx->n_want; i++) {
        pthread_mutex_lock(&ctx->qmu);
        bool stop = ctx->cancel;
        pthread_mutex_unlock(&ctx->qmu);
        if (stop) break;

        TriPiVpuFrame fr;
        int rc = ctx->mm->fn_vpu_decode_ex(vpu, ctx->vs->au_data[i], ctx->vs->au_len[i],
                                           ctx->vs->au_pts_us[i], 200, &fr);
        if (rc < 0) {
            pthread_mutex_lock(&ctx->qmu);
            ctx->producer_err = rc;
            snprintf(ctx->err_msg, sizeof(ctx->err_msg), "VPU decode error (%d) at AU %d", rc, i);
            pthread_mutex_unlock(&ctx->qmu);
            break;
        }
        if (rc == 1) {
            ctx->vpu_pixfmt = fr.pixfmt;
            int prev = picked;
            vpu_pipe_push_frame(ctx, vpu, &fr, &picked, picked_mask);
            if (picked == prev) {
                (void)ctx->mm->fn_vpu_release_gen(vpu, fr.buf_index, fr.generation);
            }
        }
    }

    /* Delayed EOS drain (V4L2_DEC_CMD_STOP) until all remaining frames flush */
    for (int d = 0; d < 32 && picked < ctx->n_want && ctx->producer_err == 0; d++) {
        pthread_mutex_lock(&ctx->qmu);
        bool stop = ctx->cancel;
        pthread_mutex_unlock(&ctx->qmu);
        if (stop) break;

        TriPiVpuFrame fr;
        int rc = ctx->mm->fn_vpu_decode_ex(vpu, NULL, 0, 0, 300, &fr);
        if (rc <= 0) break;
        ctx->vpu_pixfmt = fr.pixfmt;
        int prev = picked;
        vpu_pipe_push_frame(ctx, vpu, &fr, &picked, picked_mask);
        if (picked == prev) {
            (void)ctx->mm->fn_vpu_release_gen(vpu, fr.buf_index, fr.generation);
        }
        if (fr.is_last) break;
    }

    ctx->mm->fn_vpu_close(vpu);
    ctx->vpu_ms = (mono_sec() - t0) * 1e3;

    pthread_mutex_lock(&ctx->qmu);
    ctx->producer_done = true;
    pthread_cond_broadcast(&ctx->q_not_empty);
    pthread_mutex_unlock(&ctx->qmu);
    return NULL;
}

int tripi_mm_encode_video_bytes_ex(TriPiMmContext *mm, const uint8_t *raw, size_t raw_len,
                                   const char *codec_hint, int max_frames,
                                   int target_w, int target_h, bool disable_vision_cache,
                                   TriPiMmEncodeResult *out,
                                   char *err_buf, size_t err_cap) {
    if (!mm || !raw || raw_len == 0 || !out) {
        set_err(err_buf, err_cap, "empty video payload");
        return -EINVAL;
    }
    memset(out, 0, sizeof(*out));
    if (!mm->info.vpu_enabled || !mm->fn_vpu_open || !mm->fn_vpu_decode_ex) {
        set_err(err_buf, err_cap, "Linlon VPU (%s) is disabled or unavailable", mm->info.vpu_device);
        return -ENODEV;
    }
    if (max_frames < 1) max_frames = 1;
    if (max_frames > TRIPI_MM_MAX_FRAMES) max_frames = TRIPI_MM_MAX_FRAMES;

    TriPiVideoStream vs;
    int drc = tripi_mm_demux_auto(raw, raw_len, codec_hint, 0, 0, &vs, err_buf, err_cap);
    if (drc != 0) return drc;

    const uint32_t vid_src_w = vs.width;
    const uint32_t vid_src_h = vs.height;
    int tw = 0, th = 0;
    if (mm->info.arch == TRIPI_VIS_ARCH_MUSE_GLIMMER && target_w <= 0 && target_h <= 0) {
        int step = mm->info.patch_size * mm->info.n_merge;
        int def  = (mm->default_vision_size > 0) ? mm->default_vision_size : 896;
        int side = (step > 0) ? (def / step) : 32;
        int max_t = (side > 0) ? (side * side) : 1024;
        muse_glimmer_grid_size((int)vs.width, (int)vs.height, step, max_t, &tw, &th);
    } else if (mm->info.arch == TRIPI_VIS_ARCH_LFM3VL && target_w <= 0 && target_h <= 0) {
        int step = mm->info.patch_size * mm->info.n_merge;
        int def  = (mm->default_vision_size > 0) ? mm->default_vision_size : 512;
        int side = (step > 0) ? (def / step) : 16;
        int max_t = (side > 0) ? (side * side) : 256;
        tripi_mm_lfm3vl_grid_size((int)vs.width, (int)vs.height, step, 64, max_t, &tw, &th);
    } else {
        tripi_mm_align_resolution(mm, target_w, target_h, &tw, &th);
    }

    /* Select up to max_frames uniformly by sorted presentation timestamp (PTS) */
    uint64_t *sorted_pts = (uint64_t *)malloc((size_t)vs.n_aus * sizeof(uint64_t));
    if (!sorted_pts) { tripi_mm_video_stream_free(&vs); return -ENOMEM; }
    memcpy(sorted_pts, vs.au_pts_us, (size_t)vs.n_aus * sizeof(uint64_t));
    qsort(sorted_pts, (size_t)vs.n_aus, sizeof(uint64_t), cmp_u64_asc);

    int n_want = (max_frames < vs.n_aus) ? max_frames : vs.n_aus;
    uint64_t want_pts[TRIPI_MM_MAX_FRAMES];
    for (int i = 0; i < n_want; i++) {
        int idx = (n_want == 1) ? 0 : (int)(((int64_t)i * (int64_t)(vs.n_aus - 1)) / (int64_t)(n_want - 1));
        want_pts[i] = sorted_pts[idx];
    }
    free(sorted_pts);

    const bool use_cache = (!disable_vision_cache &&
                            atomic_load_explicit(&mm->vision_cache_enabled, memory_order_acquire));
    char key_hex[TRIPI_SHA256_HEX];
    if (use_cache) {
        /* Visual embedding cache key includes full 32B mmproj SHA + video bytes + dims + PTS */
        TriPiSha256 sh;
        tripi_sha256_init(&sh);
        tripi_sha256_update(&sh, "VID|", 4);
        tripi_sha256_update(&sh, mm->info.mmproj_sha256, TRIPI_SHA256_BYTES);
        tripi_sha256_update(&sh, &tw, sizeof(tw));
        tripi_sha256_update(&sh, &th, sizeof(th));
        tripi_sha256_update(&sh, &n_want, sizeof(n_want));
        tripi_sha256_update(&sh, want_pts, (size_t)n_want * sizeof(uint64_t));
        tripi_sha256_update(&sh, raw, raw_len);
        uint8_t dig[TRIPI_SHA256_BYTES];
        tripi_sha256_final(&sh, dig);
        tripi_sha256_hex(dig, key_hex);
        if (mm_cache_lookup(mm, key_hex, out)) {
            tripi_mm_video_stream_free(&vs);
            out->used_vpu = true;
            return 0;
        }
    }

    VpuPipeCtx pctx;
    memset(&pctx, 0, sizeof(pctx));
    pctx.mm       = mm;
    pctx.vs       = &vs;
    pctx.target_w = tw;
    pctx.target_h = th;
    pctx.n_want   = n_want;
    memcpy(pctx.want_pts, want_pts, (size_t)n_want * sizeof(uint64_t));
    pthread_mutex_init(&pctx.qmu, NULL);
    pthread_cond_init(&pctx.q_not_empty, NULL);
    pthread_cond_init(&pctx.q_not_full, NULL);

    int step = mm->info.patch_size * mm->info.n_merge;
    int toks_per_frame = (tw / step) * (th / step);
    float *all_emb = (float *)aligned64_alloc((size_t)n_want * (size_t)toks_per_frame *
                                              (size_t)mm->info.proj_dim * sizeof(float));
    if (!all_emb) {
        tripi_mm_video_stream_free(&vs);
        pthread_mutex_destroy(&pctx.qmu);
        pthread_cond_destroy(&pctx.q_not_empty);
        pthread_cond_destroy(&pctx.q_not_full);
        return -ENOMEM;
    }

    /* Spawn bounded 3-slot producer thread (VPU decode N+1 || A520 prep N || Mali/CPU ViT N-1) */
    pthread_t th_prod;
    int prc = pthread_create(&th_prod, NULL, vpu_producer_thread, &pctx);
    if (prc != 0) {
        free(all_emb);
        tripi_mm_video_stream_free(&vs);
        pthread_mutex_destroy(&pctx.qmu);
        pthread_cond_destroy(&pctx.q_not_empty);
        pthread_cond_destroy(&pctx.q_not_full);
        return -prc;
    }

    int got_frames = 0;
    int tot_toks = 0;
    int enc_err = 0;
    double tot_prep_ms = 0.0, tot_enc_ms = 0.0;

    for (;;) {
        pthread_mutex_lock(&pctx.qmu);
        while (pctx.count == 0 && !pctx.producer_done) {
            pthread_cond_wait(&pctx.q_not_empty, &pctx.qmu);
        }
        if (pctx.count == 0 && pctx.producer_done) {
            pthread_mutex_unlock(&pctx.qmu);
            break;
        }
        PipeSlot item = pctx.slots[pctx.head];
        pctx.slots[pctx.head].chw   = NULL;
        pctx.slots[pctx.head].ready = false;
        pctx.head = (pctx.head + 1) % MM_PIPE_SLOTS;
        pctx.count--;
        pthread_cond_signal(&pctx.q_not_full);
        pthread_mutex_unlock(&pctx.qmu);

        if (enc_err == 0 && got_frames < n_want && item.chw) {
            pthread_mutex_lock(&mm->mu);
            double te0 = mono_sec();
            int nt = mm->fn_vis_encode(&mm->spec, item.chw, tw, th,
                                       all_emb + (size_t)tot_toks * (size_t)mm->info.proj_dim,
                                       toks_per_frame);
            tot_enc_ms += (mono_sec() - te0) * 1e3;
            pthread_mutex_unlock(&mm->mu);
            tot_prep_ms += item.prep_ms;
            if (nt <= 0) {
                enc_err = (nt < 0) ? nt : -EIO;
                set_err(err_buf, err_cap, "ViT encode failed on video frame %d (%d)", got_frames, nt);
                pthread_mutex_lock(&pctx.qmu);
                pctx.cancel = true;
                pthread_cond_broadcast(&pctx.q_not_full);
                pthread_mutex_unlock(&pctx.qmu);
            } else {
                out->frame_pts_us[got_frames] = item.pts_us;
                got_frames++;
                tot_toks += nt;
            }
        }
        free(item.chw);
    }

    pthread_join(th_prod, NULL);
    for (int i = 0; i < MM_PIPE_SLOTS; i++) free(pctx.slots[i].chw);
    pthread_mutex_destroy(&pctx.qmu);
    pthread_cond_destroy(&pctx.q_not_empty);
    pthread_cond_destroy(&pctx.q_not_full);
    tripi_mm_video_stream_free(&vs);

    if (enc_err != 0) { free(all_emb); return enc_err; }
    if (pctx.producer_err != 0 && got_frames == 0) {
        free(all_emb);
        set_err(err_buf, err_cap, "%s", pctx.err_msg[0] ? pctx.err_msg : "VPU decode failed");
        return pctx.producer_err;
    }
    if (got_frames == 0 || tot_toks == 0) {
        free(all_emb);
        set_err(err_buf, err_cap, "Linlon VPU produced 0 frames");
        return -EIO;
    }

    out->embeds     = all_emb;
    out->n_tokens   = tot_toks;
    out->proj_dim   = mm->info.proj_dim;
    out->img_w      = tw;
    out->img_h      = th;
    out->n_frames   = got_frames;
    if (mm->info.arch == TRIPI_VIS_ARCH_MINICPMV47) {
        out->n_tiles = (got_frames <= TRIPI_MM_MAX_TILES) ? got_frames : TRIPI_MM_MAX_TILES;
        for (int fi = 0; fi < out->n_tiles; fi++) {
            out->tile_tok_counts[fi] = toks_per_frame;
            out->tile_grid_h[fi]     = th / step;
            out->tile_grid_w[fi]     = tw / step;
        }
    }
    out->used_vpu   = true;
    out->vpu_ms     = pctx.vpu_ms;
    out->prep_ms    = tot_prep_ms;
    out->encode_ms  = tot_enc_ms;
    out->vpu_pixfmt = pctx.vpu_pixfmt;
    out->decoded_w  = (int)vid_src_w;
    out->decoded_h  = (int)vid_src_h;
    mm_video_meta_sha256(vid_src_w, vid_src_h, tw, th, got_frames, out->frame_pts_us, out->decoded_rgb8_sha256);
    if (use_cache) mm_cache_store(mm, key_hex, out);
    return 0;
}

int tripi_mm_encode_video_bytes(TriPiMmContext *mm, const uint8_t *raw, size_t raw_len,
                                const char *codec_hint, int max_frames,
                                int target_w, int target_h, TriPiMmEncodeResult *out,
                                char *err_buf, size_t err_cap) {
    return tripi_mm_encode_video_bytes_ex(mm, raw, raw_len, codec_hint, max_frames,
                                          target_w, target_h, false, out, err_buf, err_cap);
}

/* ============================================================================
 * 6. OpenAI Multimodal Message Extractor + Model-Specific Token/Embed Splice
 * ============================================================================ */
static bool is_image_item_type(const char *t) {
    return t && (strcmp(t, "image_url") == 0 || strcmp(t, "input_image") == 0);
}
static bool is_video_item_type(const char *t) {
    return t && (strcmp(t, "video_url") == 0 || strcmp(t, "input_video") == 0);
}

bool tripi_mm_messages_have_media(const TriPiJson *jmsgs) {
    if (!jmsgs || jmsgs->type != TRIPI_JSON_ARRAY) return false;
    for (size_t i = 0; i < jmsgs->v.arr.len; i++) {
        const TriPiJson *m = jmsgs->v.arr.items[i];
        if (!m || m->type != TRIPI_JSON_OBJECT) continue;
        const TriPiJson *jc = tripi_json_get(m, "content");
        if (!jc || jc->type != TRIPI_JSON_ARRAY) continue;
        for (size_t k = 0; k < jc->v.arr.len; k++) {
            const TriPiJson *it = jc->v.arr.items[k];
            if (!it || it->type != TRIPI_JSON_OBJECT) continue;
            const char *ty = tripi_json_get_str(it, "type", NULL);
            if (is_image_item_type(ty) || is_video_item_type(ty)) return true;
        }
    }
    return false;
}

static int32_t find_tok_id_exact(const TriPiTokenizer *tok, const char *piece, int32_t hint_id) {
    if (!tok || !piece) return -1;
    int32_t V = tripi_tok_vocab_size(tok);
    size_t plen = strlen(piece);
    if (hint_id >= 0 && hint_id < V) {
        uint32_t l = 0;
        const char *p = tripi_tok_piece(tok, hint_id, &l);
        if (p && l == plen && memcmp(p, piece, plen) == 0) return hint_id;
    }
    for (int32_t id = 0; id < V; id++) {
        uint32_t l = 0;
        const char *p = tripi_tok_piece(tok, id, &l);
        if (p && l == plen && memcmp(p, piece, plen) == 0) return id;
    }
    return -1;
}

static int32_t find_tok_id(const TriPiTokenizer *tok, const char *piece, int32_t hint_id) {
    int32_t id = find_tok_id_exact(tok, piece, hint_id);
    return (id >= 0) ? id : hint_id;
}

void tripi_mm_resolve_vision_tokens(const char *arch, const TriPiTokenizer *tok,
                                    int32_t *out_boi, int32_t *out_img, int32_t *out_eoi) {
    int32_t boi, img, eoi;
    if (arch && strcasestr(arch, "gemma4")) {
        boi = find_tok_id(tok, "<|image>",  255999);
        img = find_tok_id(tok, "<|image|>", 258880);
        eoi = find_tok_id(tok, "<image|>",  258882);
    } else if (arch && strcasestr(arch, "muse-glimmer")) {
        boi = find_tok_id(tok, "<|image_start|>", 200080);
        img = find_tok_id(tok, "<|image|>",       200090);
        eoi = find_tok_id(tok, "<|image_end|>",   200081);
    } else if (arch && strcasestr(arch, "lfm3")) {
        boi = find_tok_id(tok, "<|vision_start|>", 125009);
        img = find_tok_id(tok, "<|image|>",        125030);
        eoi = find_tok_id(tok, "<|vision_end|>",   125010);
    } else {
        boi = find_tok_id(tok, "<|vision_start|>", 248053);
        img = find_tok_id(tok, "<|image_pad|>",    248056);
        eoi = find_tok_id(tok, "<|vision_end|>",   248054);
    }
    if (out_boi) *out_boi = boi;
    if (out_img) *out_img = img;
    if (out_eoi) *out_eoi = eoi;
}

static bool ext_is_video(const char *ext, const char *mime) {
    if (mime && strncasecmp(mime, "video/", 6u) == 0) return true;
    if (!ext || !ext[0]) return false;
    return strcmp(ext, ".mp4") == 0 || strcmp(ext, ".m4v") == 0 || strcmp(ext, ".mov") == 0 ||
           strcmp(ext, ".h264") == 0 || strcmp(ext, ".264") == 0 || strcmp(ext, ".avc") == 0 ||
           strcmp(ext, ".hevc") == 0 || strcmp(ext, ".265") == 0 || strcmp(ext, ".h265") == 0 ||
           strcmp(ext, ".ivf") == 0 || strcmp(ext, ".vp9") == 0 || strcmp(ext, ".av1") == 0;
}

static int detail_target_size(const TriPiMmContext *mm, const char *detail, int req_sz) {
    if (req_sz > 0) return req_sz;
    if (mm->info.arch == TRIPI_VIS_ARCH_MUSE_GLIMMER) {
        if (detail && strcasecmp(detail, "low") == 0)  return 448;
        if (detail && strcasecmp(detail, "high") == 0) return 896;
        return 0; /* Preserve aspect ratio up to default_vision_size via muse_glimmer_grid_size */
    }
    if (mm->info.arch == TRIPI_VIS_ARCH_QWEN3VL) {
        if (detail && strcasecmp(detail, "low") == 0)  return 384;
        if (detail && strcasecmp(detail, "high") == 0) {
            return (mm->default_vision_size >= 768) ? mm->default_vision_size : 768;
        }
        return 0; /* Preserve aspect ratio up to default_vision_size via tripi_mm_qwen3vl_grid_size */
    }
    if (mm->info.arch == TRIPI_VIS_ARCH_LFM3VL) {
        if (detail && strcasecmp(detail, "low") == 0)  return 384;
        if (detail && strcasecmp(detail, "high") == 0) return 768;
        return 0; /* Preserve aspect ratio up to default_vision_size (512) via tripi_mm_lfm3vl_grid_size */
    }
    if (mm->info.arch == TRIPI_VIS_ARCH_MINICPMV47) {
        if (detail && strcasecmp(detail, "low") == 0) return 448; /* Overview-only 8x8=64 tokens */
        return 0; /* Auto LLaVA-UHD slicing + overview via tripi_mm_minicpmv_slice_plan */
    }
    if (detail && strcasecmp(detail, "low") == 0)  return 192;
    if (detail && strcasecmp(detail, "high") == 0) return 384;
    return mm->default_vision_size;
}

void tripi_mm_prepared_free(TriPiMmPrepared *prep) {
    if (!prep) return;
    free(prep->text_msgs);
    if (prep->owned_strings) {
        for (int i = 0; i < prep->n_owned_strings; i++) free(prep->owned_strings[i]);
        free(prep->owned_strings);
    }
    free(prep->vis_embeds);
    memset(prep, 0, sizeof(*prep));
}

static int mm_prepare_messages_impl(
    TriPiMmContext *mm, const TriPiJson *jmsgs, int expected_hidden_dim,
    bool disable_vision_cache, int skip_media_items,
    TriPiMmPrepared *out, char *err_buf, size_t err_cap
) {
    if (!out || skip_media_items < 0) return -EINVAL;
    memset(out, 0, sizeof(*out));
    if (!jmsgs || jmsgs->type != TRIPI_JSON_ARRAY) {
        set_err(err_buf, err_cap, "messages must be a JSON array");
        return -EINVAL;
    }
    bool has_media = tripi_mm_messages_have_media(jmsgs);
    if (has_media && !mm) {
        set_err(err_buf, err_cap, "multimodal input received, but no --mmproj vision projector is loaded");
        return -ENOTSUP;
    }
    if (has_media && expected_hidden_dim > 0 && mm->info.proj_dim != expected_hidden_dim) {
        set_err(err_buf, err_cap, "vision projector output dim (%d) does not match model hidden_size (%d)",
                mm->info.proj_dim, expected_hidden_dim);
        return -EINVAL;
    }

    size_t nm = jmsgs->v.arr.len;
    out->text_msgs     = (TriPiChatMessage *)calloc(nm + 2u, sizeof(TriPiChatMessage));
    out->owned_strings = (char **)calloc(nm + 2u, sizeof(char *));
    if (!out->text_msgs || !out->owned_strings) { tripi_mm_prepared_free(out); return -ENOMEM; }

    float *vis_buf = NULL;
    size_t vis_tok_cap = 0;
    int    vis_tok_len = 0;
    int    pdim = mm ? mm->info.proj_dim : 0;
    const bool join_newline = (mm && mm->info.arch == TRIPI_VIS_ARCH_MINICPMV47);
    out->vis_arch = mm ? mm->info.arch : 0;

    TriPiMmDigestItem dig_items[TRIPI_MM_MAX_ITEMS];
    memset(dig_items, 0, sizeof(dig_items));
    int n_dig_items = 0;
    int media_seen  = 0;

    /* Locate last object message index for strict skip_media_items validation */
    size_t last_msg_idx = nm;
    for (size_t i = nm; i > 0u; i--) {
        if (jmsgs->v.arr.items[i - 1u] && jmsgs->v.arr.items[i - 1u]->type == TRIPI_JSON_OBJECT) {
            last_msg_idx = i - 1u;
            break;
        }
    }

    for (size_t i = 0; i < nm; i++) {
        const TriPiJson *m = jmsgs->v.arr.items[i];
        if (!m || m->type != TRIPI_JSON_OBJECT) continue;
        const char *role = tripi_json_get_str(m, "role", "user");
        const TriPiJson *jc = tripi_json_get(m, "content");
        if (!jc || jc->type == TRIPI_JSON_STRING) {
            out->text_msgs[out->n_messages].role    = role;
            out->text_msgs[out->n_messages].content = (jc && jc->v.str.s) ? jc->v.str.s : "";
            out->n_messages++;
            continue;
        }
        if (jc->type != TRIPI_JSON_ARRAY) {
            out->text_msgs[out->n_messages].role    = role;
            out->text_msgs[out->n_messages].content = "";
            out->n_messages++;
            continue;
        }

        /* Preserve exact interleaved order of text and media content items */
        TriPiJsonBuf sb;
        tripi_jb_init(&sb, 256);
        int part_count = 0;
        for (size_t k = 0; k < jc->v.arr.len; k++) {
            const TriPiJson *it = jc->v.arr.items[k];
            if (!it || it->type != TRIPI_JSON_OBJECT) continue;
            const char *ty = tripi_json_get_str(it, "type", "");
            if (strcmp(ty, "text") == 0 || strcmp(ty, "input_text") == 0) {
                const TriPiJson *jt = tripi_json_get(it, "text");
                if (jt && jt->type == TRIPI_JSON_STRING && jt->v.str.len > 0) {
                    if (skip_media_items > 0 && i == last_msg_idx && media_seen < skip_media_items) {
                        tripi_jb_free(&sb);
                        free(vis_buf);
                        tripi_mm_prepared_free(out);
                        set_err(err_buf, err_cap,
                                "unexpected text before prefix media items in hybrid suffix/extension request");
                        return -EINVAL;
                    }
                    if (join_newline && part_count > 0) tripi_jb_putc(&sb, '\n');
                    tripi_jb_raw(&sb, jt->v.str.s, jt->v.str.len);
                    part_count++;
                }
            } else if (is_image_item_type(ty) || is_video_item_type(ty)) {
                if (skip_media_items > 0 && i != last_msg_idx) {
                    tripi_jb_free(&sb);
                    free(vis_buf);
                    tripi_mm_prepared_free(out);
                    set_err(err_buf, err_cap,
                            "hybrid suffix/extension requires prefix media items in the final user message");
                    return -EINVAL;
                }
                if (media_seen < skip_media_items) {
                    media_seen++;
                    continue;
                }
                media_seen++;
                if (out->n_items >= TRIPI_MM_MAX_ITEMS) {
                    tripi_jb_free(&sb);
                    free(vis_buf);
                    tripi_mm_prepared_free(out);
                    set_err(err_buf, err_cap, "too many media items in request (max %d)", TRIPI_MM_MAX_ITEMS);
                    return -EINVAL;
                }
                bool is_vid = is_video_item_type(ty);
                const TriPiJson *sub = tripi_json_get(it, is_vid ? "video_url" : "image_url");
                const char *url = NULL;
                const char *detail = tripi_json_get_str(it, "detail", "auto");
                const char *codec  = tripi_json_get_str(it, "codec", tripi_json_get_str(it, "format", NULL));
                int max_frames = (int)tripi_json_get_i64(it, "max_frames", 1);
                int req_w = (int)tripi_json_get_i64(it, "width", 0);
                int req_h = (int)tripi_json_get_i64(it, "height", 0);
                if (sub && sub->type == TRIPI_JSON_STRING) {
                    url = sub->v.str.s;
                } else if (sub && sub->type == TRIPI_JSON_OBJECT) {
                    url = tripi_json_get_str(sub, "url", NULL);
                    if (tripi_json_get(sub, "detail")) detail = tripi_json_get_str(sub, "detail", detail);
                    if (tripi_json_get(sub, "codec"))  codec  = tripi_json_get_str(sub, "codec", codec);
                    if (tripi_json_get(sub, "max_frames")) max_frames = (int)tripi_json_get_i64(sub, "max_frames", max_frames);
                    if (tripi_json_get(sub, "width"))  req_w = (int)tripi_json_get_i64(sub, "width", req_w);
                    if (tripi_json_get(sub, "height")) req_h = (int)tripi_json_get_i64(sub, "height", req_h);
                }
                if (!url) url = tripi_json_get_str(it, "url", NULL);
                if (!url || !url[0]) {
                    tripi_jb_free(&sb);
                    free(vis_buf);
                    tripi_mm_prepared_free(out);
                    set_err(err_buf, err_cap, "missing media URL in %s item", ty);
                    return -EINVAL;
                }

                uint8_t *raw = NULL; size_t raw_len = 0;
                char mime[64], ext[32];
                int lrc = tripi_mm_load_url(url, TRIPI_MM_MAX_MEDIA_BYTES, &raw, &raw_len,
                                            mime, sizeof(mime), ext, sizeof(ext), err_buf, err_cap);
                if (lrc != 0) {
                    tripi_jb_free(&sb);
                    free(vis_buf);
                    tripi_mm_prepared_free(out);
                    return lrc;
                }
                if (!is_vid && ext_is_video(ext, mime)) is_vid = true;

                uint8_t raw_sha[TRIPI_SHA256_BYTES];
                {
                    TriPiSha256 rsh;
                    tripi_sha256_init(&rsh);
                    tripi_sha256_update(&rsh, raw, raw_len);
                    tripi_sha256_final(&rsh, raw_sha);
                }

                int tw = detail_target_size(mm, detail, req_w);
                int th = detail_target_size(mm, detail, req_h);
                TriPiMmEncodeResult eres;
                int erc = is_vid
                    ? tripi_mm_encode_video_bytes_ex(mm, raw, raw_len, codec, max_frames, tw, th,
                                                     disable_vision_cache, &eres, err_buf, err_cap)
                    : tripi_mm_encode_image_bytes_ex(mm, raw, raw_len, tw, th,
                                                     disable_vision_cache, &eres, err_buf, err_cap);
                free(raw);
                if (erc != 0) {
                    tripi_jb_free(&sb);
                    free(vis_buf);
                    tripi_mm_prepared_free(out);
                    return erc;
                }

                if ((size_t)(vis_tok_len + eres.n_tokens) > vis_tok_cap) {
                    size_t nc = (size_t)(vis_tok_len + eres.n_tokens + 128);
                    float *nb = (float *)aligned64_alloc(nc * (size_t)pdim * sizeof(float));
                    if (!nb) {
                        tripi_mm_encode_result_free(&eres);
                        tripi_jb_free(&sb);
                        free(vis_buf);
                        tripi_mm_prepared_free(out);
                        return -ENOMEM;
                    }
                    if (vis_buf && vis_tok_len > 0) {
                        memcpy(nb, vis_buf, (size_t)vis_tok_len * (size_t)pdim * sizeof(float));
                    }
                    free(vis_buf);
                    vis_buf     = nb;
                    vis_tok_cap = nc;
                }
                memcpy(vis_buf + (size_t)vis_tok_len * (size_t)pdim, eres.embeds,
                       (size_t)eres.n_tokens * (size_t)pdim * sizeof(float));
                vis_tok_len += eres.n_tokens;

                int item_idx = out->n_items++;
                snprintf(out->markers[item_idx], sizeof(out->markers[item_idx]),
                         "__TRIPI_MM_ITEM_%d__", item_idx);
                int nf = (eres.n_frames > 0 && eres.n_frames <= TRIPI_MM_MAX_FRAMES) ? eres.n_frames : 1;
                out->item_n_frames[item_idx] = nf;
                out->item_is_video[item_idx] = is_vid;
                int per_f = eres.n_tokens / nf;
                for (int fi = 0; fi < nf; fi++) {
                    out->item_tok_counts[item_idx][fi] = (fi == nf - 1) ? (eres.n_tokens - per_f * (nf - 1)) : per_f;
                }
                out->item_slice_rows[item_idx] = eres.slice_rows;
                out->item_slice_cols[item_idx] = eres.slice_cols;
                out->item_n_tiles[item_idx]    = eres.n_tiles;
                if (eres.n_tiles > 0 && eres.n_tiles <= TRIPI_MM_MAX_TILES) {
                    for (int ti = 0; ti < eres.n_tiles; ti++) {
                        out->item_tile_tok_counts[item_idx][ti] = eres.tile_tok_counts[ti];
                        out->item_tile_grid_h[item_idx][ti]     = eres.tile_grid_h[ti];
                        out->item_tile_grid_w[item_idx][ti]     = eres.tile_grid_w[ti];
                    }
                }
                if (n_dig_items < TRIPI_MM_MAX_ITEMS) {
                    TriPiMmDigestItem *di = &dig_items[n_dig_items++];
                    di->is_video   = is_vid;
                    di->target_w   = tw;
                    di->target_h   = th;
                    di->raw_len    = (uint64_t)raw_len;
                    memcpy(di->raw_sha256, raw_sha, TRIPI_SHA256_BYTES);
                    di->decoded_w  = eres.decoded_w;
                    di->decoded_h  = eres.decoded_h;
                    memcpy(di->decoded_rgb8_sha256, eres.decoded_rgb8_sha256, TRIPI_SHA256_BYTES);
                    di->slice_rows = eres.slice_rows;
                    di->slice_cols = eres.slice_cols;
                    di->n_tiles    = eres.n_tiles;
                    if (eres.n_tiles > 0 && eres.n_tiles <= TRIPI_MM_MAX_TILES) {
                        for (int ti = 0; ti < eres.n_tiles; ti++) {
                            di->tile_tok_counts[ti] = eres.tile_tok_counts[ti];
                            di->tile_grid_h[ti]     = eres.tile_grid_h[ti];
                            di->tile_grid_w[ti]     = eres.tile_grid_w[ti];
                        }
                    }
                }
                if (is_vid) out->n_video_frames += nf;
                else        out->n_images++;
                if (eres.used_vpu)  out->used_vpu      = true;
                if (eres.cache_hit) {
                    out->any_cache_hit = true;
                    out->vision_cache_hits++;
                } else {
                    out->vision_cache_misses++;
                }
                out->vpu_ms    += eres.vpu_ms;
                out->prep_ms   += eres.prep_ms;
                out->encode_ms += eres.encode_ms;
                tripi_mm_encode_result_free(&eres);

                if (join_newline && part_count > 0) tripi_jb_putc(&sb, '\n');
                tripi_jb_puts(&sb, out->markers[item_idx]);
                part_count++;
            }
        }
        char *owned = sb.buf;
        out->owned_strings[out->n_owned_strings++] = owned;
        out->text_msgs[out->n_messages].role       = role;
        out->text_msgs[out->n_messages].content    = owned ? owned : "";
        out->n_messages++;
    }

    if (skip_media_items > 0 && media_seen < skip_media_items) {
        free(vis_buf);
        tripi_mm_prepared_free(out);
        set_err(err_buf, err_cap, "request has fewer media items (%d) than prefix page (%d)",
                media_seen, skip_media_items);
        return -EINVAL;
    }

    out->has_media    = (out->n_items > 0);
    out->vis_embeds   = vis_buf;
    out->n_vis_tokens = vis_tok_len;
    out->proj_dim     = pdim;

    if (out->has_media && mm && n_dig_items > 0) {
        if (tripi_mm_compute_canonical_media_digest(
                mm->info.mmproj_sha256,
                mm->info.arch,
                mm->default_vision_size,
                mm->info.max_slice_nums,
                mm->info.patch_size,
                mm->info.n_merge,
                mm->mean,
                mm->std,
                dig_items,
                n_dig_items,
                out->media_digest_v3) != 0) {
            tripi_mm_prepared_free(out);
            set_err(err_buf, err_cap, "failed to compute canonical MHSP v3 media_digest");
            return -EINVAL;
        }
        tripi_sha256_hex(out->media_digest_v3, out->media_digest_v3_hex);
        out->has_media_digest_v3 = true;
        memcpy(out->media_digest, out->media_digest_v3_hex, 24u);
        out->media_digest[24] = '\0';
    }
    return 0;
}

int tripi_mm_prepare_messages_ex(TriPiMmContext *mm, const TriPiJson *jmsgs, int expected_hidden_dim,
                                 bool disable_vision_cache, TriPiMmPrepared *out,
                                 char *err_buf, size_t err_cap) {
    return mm_prepare_messages_impl(mm, jmsgs, expected_hidden_dim, disable_vision_cache, 0,
                                    out, err_buf, err_cap);
}

int tripi_mm_prepare_messages_tail(TriPiMmContext *mm, const TriPiJson *jmsgs, int expected_hidden_dim,
                                   bool disable_vision_cache, int skip_media_items,
                                   TriPiMmPrepared *out, char *err_buf, size_t err_cap) {
    return mm_prepare_messages_impl(mm, jmsgs, expected_hidden_dim, disable_vision_cache,
                                    skip_media_items, out, err_buf, err_cap);
}

int tripi_mm_prepare_messages(TriPiMmContext *mm, const TriPiJson *jmsgs, int expected_hidden_dim,
                              TriPiMmPrepared *out, char *err_buf, size_t err_cap) {
    return mm_prepare_messages_impl(mm, jmsgs, expected_hidden_dim, false, 0,
                                    out, err_buf, err_cap);
}

int tripi_mm_compute_messages_media_digest(
    const TriPiMmContext *mm, const TriPiJson *jmsgs, int max_media_items,
    uint8_t out_digest[32], int *out_n_checked, int *out_total_media,
    char *err_buf, size_t err_cap
) {
    if (out_n_checked)   *out_n_checked   = 0;
    if (out_total_media) *out_total_media = 0;
    if (!mm || !jmsgs || jmsgs->type != TRIPI_JSON_ARRAY || !out_digest || max_media_items < 0) {
        set_err(err_buf, err_cap, "invalid arguments to tripi_mm_compute_messages_media_digest");
        return -EINVAL;
    }

    TriPiMmDigestItem items[TRIPI_MM_MAX_ITEMS];
    memset(items, 0, sizeof(items));
    int n_checked = 0;
    int total_media = 0;
    const int limit = (max_media_items > 0) ? max_media_items : TRIPI_MM_MAX_ITEMS;

    for (size_t i = 0u; i < jmsgs->v.arr.len; i++) {
        const TriPiJson *m = jmsgs->v.arr.items[i];
        if (!m || m->type != TRIPI_JSON_OBJECT) continue;
        const TriPiJson *jc = tripi_json_get(m, "content");
        if (!jc || jc->type != TRIPI_JSON_ARRAY) continue;
        for (size_t k = 0u; k < jc->v.arr.len; k++) {
            const TriPiJson *it = jc->v.arr.items[k];
            if (!it || it->type != TRIPI_JSON_OBJECT) continue;
            const char *ty = tripi_json_get_str(it, "type", "");
            if (!is_image_item_type(ty) && !is_video_item_type(ty)) continue;
            total_media++;
            if (n_checked >= limit) continue;
            if (n_checked >= TRIPI_MM_MAX_ITEMS) {
                set_err(err_buf, err_cap, "too many media items in request (max %d)", TRIPI_MM_MAX_ITEMS);
                return -EINVAL;
            }
            bool is_vid = is_video_item_type(ty);
            const TriPiJson *sub = tripi_json_get(it, is_vid ? "video_url" : "image_url");
            const char *url = NULL;
            const char *detail = tripi_json_get_str(it, "detail", "auto");
            const char *codec  = tripi_json_get_str(it, "codec", tripi_json_get_str(it, "format", NULL));
            int max_frames = (int)tripi_json_get_i64(it, "max_frames", 1);
            int req_w = (int)tripi_json_get_i64(it, "width", 0);
            int req_h = (int)tripi_json_get_i64(it, "height", 0);
            if (sub && sub->type == TRIPI_JSON_STRING) {
                url = sub->v.str.s;
            } else if (sub && sub->type == TRIPI_JSON_OBJECT) {
                url = tripi_json_get_str(sub, "url", NULL);
                if (tripi_json_get(sub, "detail")) detail = tripi_json_get_str(sub, "detail", detail);
                if (tripi_json_get(sub, "codec"))  codec  = tripi_json_get_str(sub, "codec", codec);
                if (tripi_json_get(sub, "max_frames")) max_frames = (int)tripi_json_get_i64(sub, "max_frames", max_frames);
                if (tripi_json_get(sub, "width"))  req_w = (int)tripi_json_get_i64(sub, "width", req_w);
                if (tripi_json_get(sub, "height")) req_h = (int)tripi_json_get_i64(sub, "height", req_h);
            }
            if (!url) url = tripi_json_get_str(it, "url", NULL);
            if (!url || !url[0]) {
                set_err(err_buf, err_cap, "missing media URL in %s item", ty);
                return -EINVAL;
            }
            uint8_t *raw = NULL; size_t raw_len = 0u;
            char mime[64], ext[32];
            int lrc = tripi_mm_load_url(url, TRIPI_MM_MAX_MEDIA_BYTES, &raw, &raw_len,
                                        mime, sizeof(mime), ext, sizeof(ext), err_buf, err_cap);
            if (lrc != 0) return lrc;
            if (!is_vid && ext_is_video(ext, mime)) is_vid = true;

            TriPiMmDigestItem *di = &items[n_checked];
            di->is_video = is_vid;
            di->target_w = detail_target_size(mm, detail, req_w);
            di->target_h = detail_target_size(mm, detail, req_h);
            di->raw_len  = (uint64_t)raw_len;
            {
                TriPiSha256 rsh;
                tripi_sha256_init(&rsh);
                tripi_sha256_update(&rsh, raw, raw_len);
                tripi_sha256_final(&rsh, di->raw_sha256);
            }
            if (is_vid) {
                if (max_frames < 1) max_frames = 1;
                if (max_frames > TRIPI_MM_MAX_FRAMES) max_frames = TRIPI_MM_MAX_FRAMES;
                TriPiVideoStream vs;
                int drc = tripi_mm_demux_auto(raw, raw_len, codec, 0, 0, &vs, err_buf, err_cap);
                free(raw);
                if (drc != 0) return drc;
                int tw = 0, th = 0;
                if (mm->info.arch == TRIPI_VIS_ARCH_MUSE_GLIMMER && di->target_w <= 0 && di->target_h <= 0) {
                    int step = mm->info.patch_size * mm->info.n_merge;
                    int def  = (mm->default_vision_size > 0) ? mm->default_vision_size : 896;
                    int side = (step > 0) ? (def / step) : 32;
                    muse_glimmer_grid_size((int)vs.width, (int)vs.height, step, (side > 0) ? (side * side) : 1024, &tw, &th);
                } else if (mm->info.arch == TRIPI_VIS_ARCH_LFM3VL && di->target_w <= 0 && di->target_h <= 0) {
                    int step = mm->info.patch_size * mm->info.n_merge;
                    int def  = (mm->default_vision_size > 0) ? mm->default_vision_size : 512;
                    int side = (step > 0) ? (def / step) : 16;
                    tripi_mm_lfm3vl_grid_size((int)vs.width, (int)vs.height, step, 64, (side > 0) ? (side * side) : 256, &tw, &th);
                } else {
                    tripi_mm_align_resolution(mm, di->target_w, di->target_h, &tw, &th);
                }
                uint64_t *sorted_pts = (uint64_t *)malloc((size_t)vs.n_aus * sizeof(uint64_t));
                if (!sorted_pts) { tripi_mm_video_stream_free(&vs); return -ENOMEM; }
                memcpy(sorted_pts, vs.au_pts_us, (size_t)vs.n_aus * sizeof(uint64_t));
                qsort(sorted_pts, (size_t)vs.n_aus, sizeof(uint64_t), cmp_u64_asc);
                int n_want = (max_frames < vs.n_aus) ? max_frames : vs.n_aus;
                uint64_t want_pts[TRIPI_MM_MAX_FRAMES];
                for (int fi = 0; fi < n_want; fi++) {
                    int idx = (n_want == 1) ? 0 : (int)(((int64_t)fi * (int64_t)(vs.n_aus - 1)) / (int64_t)(n_want - 1));
                    want_pts[fi] = sorted_pts[idx];
                }
                free(sorted_pts);
                di->decoded_w = (int)vs.width;
                di->decoded_h = (int)vs.height;
                mm_video_meta_sha256(vs.width, vs.height, tw, th, n_want, want_pts, di->decoded_rgb8_sha256);
                if (mm->info.arch == TRIPI_VIS_ARCH_MINICPMV47) {
                    int step = mm->info.patch_size * mm->info.n_merge;
                    int nt = (n_want <= TRIPI_MM_MAX_TILES) ? n_want : TRIPI_MM_MAX_TILES;
                    di->n_tiles = nt;
                    for (int fi = 0; fi < nt; fi++) {
                        di->tile_grid_h[fi]     = (step > 0) ? (th / step) : 0;
                        di->tile_grid_w[fi]     = (step > 0) ? (tw / step) : 0;
                        di->tile_tok_counts[fi] = di->tile_grid_h[fi] * di->tile_grid_w[fi];
                    }
                }
                tripi_mm_video_stream_free(&vs);
            } else {
                int iw = 0, ih = 0;
                stbi_uc *rgb = tripi_mm_decode_rgb8_memory(raw, raw_len, &iw, &ih, err_buf, err_cap);
                free(raw);
                if (!rgb) return -EINVAL;
                di->decoded_w = iw;
                di->decoded_h = ih;
                {
                    TriPiSha256 rsh;
                    tripi_sha256_init(&rsh);
                    tripi_sha256_update(&rsh, rgb, (size_t)iw * (size_t)ih * 3u);
                    tripi_sha256_final(&rsh, di->decoded_rgb8_sha256);
                }
                tripi_stbi_image_free(rgb);
                int prc = mm_plan_image_tiles_meta(mm, iw, ih, di->target_w, di->target_h,
                                                   &di->slice_rows, &di->slice_cols, &di->n_tiles,
                                                   di->tile_tok_counts, di->tile_grid_h, di->tile_grid_w,
                                                   err_buf, err_cap);
                if (prc != 0) return prc;
            }
            n_checked++;
        }
    }

    if (out_n_checked)   *out_n_checked   = n_checked;
    if (out_total_media) *out_total_media = total_media;
    if (n_checked == 0) {
        set_err(err_buf, err_cap, "no media items found in messages");
        return -EINVAL;
    }
    if (tripi_mm_compute_canonical_media_digest(
            mm->info.mmproj_sha256,
            mm->info.arch,
            mm->default_vision_size,
            mm->info.max_slice_nums,
            mm->info.patch_size,
            mm->info.n_merge,
            mm->mean,
            mm->std,
            items,
            n_checked,
            out_digest) != 0) {
        set_err(err_buf, err_cap, "failed to compute canonical MHSP v3 media_digest");
        return -EINVAL;
    }
    return 0;
}

static int ids_append(int32_t **arr, int32_t *len, int32_t *cap, const int32_t *src, int32_t n) {
    if (n <= 0) return 0;
    if (*len + n > *cap) {
        int32_t nc = (*len + n + 256) * 2;
        int32_t *na = (int32_t *)realloc(*arr, (size_t)nc * sizeof(int32_t));
        if (!na) return -ENOMEM;
        *arr = na; *cap = nc;
    }
    memcpy(*arr + *len, src, (size_t)n * sizeof(int32_t));
    *len += n;
    return 0;
}

int tripi_mm_apply_prism_inverse_hadamard(const TriPiGguf *gguf, float *embs, int n_rows, int H) {
    if (!gguf || !embs || n_rows <= 0 || H <= 0) return 0;
    int had_bs = (int)tripi_gguf_get_i64(gguf, "prism.hadamard.block_size", 0);
    if (had_bs <= 1) return 0;
    if ((had_bs & (had_bs - 1)) != 0 || (H % had_bs) != 0) return -EINVAL;

    const TriPiGgufKv *inv_kv = tripi_gguf_find_kv(gguf, "prism.hadamard.inverse_weight_names");
    bool has_emb = false;
    if (inv_kv && inv_kv->vtype == TRIPI_GGUF_TYPE_ARRAY && inv_kv->v.arr.elem_type == TRIPI_GGUF_TYPE_STRING) {
        for (uint64_t j = 0; j < inv_kv->v.arr.count; j++) {
            TriPiGgufStr s = inv_kv->v.arr.data.strs[j];
            if (s.data && s.len == 17u && memcmp(s.data, "token_embd.weight", 17u) == 0) {
                has_emb = true;
                break;
            }
        }
    }
    if (!has_emb) return 0;

    /* Validate & extract explicit sign vector BEFORE mutating embs with FWHT */
    float *signs = NULL;
    const char *sm = tripi_gguf_get_str(gguf, "prism.hadamard.sign_mode", "");
    if (sm && strcmp(sm, "explicit") == 0) {
        const TriPiGgufKv *kw = tripi_gguf_find_kv(gguf, "prism.hadamard.sign_widths");
        const TriPiGgufKv *kv = tripi_gguf_find_kv(gguf, "prism.hadamard.sign_values");
        if (!kw || !kv || kw->vtype != TRIPI_GGUF_TYPE_ARRAY || kv->vtype != TRIPI_GGUF_TYPE_ARRAY) {
            return -EINVAL;
        }
        uint64_t off = 0;
        bool found = false;
        for (uint64_t j = 0; j < kw->v.arr.count; j++) {
            int64_t wi = tripi_gguf_arr_i64(&kw->v.arr, j);
            if (wi <= 0) return -EINVAL;
            uint64_t w = (uint64_t)wi;
            if (off + w > kv->v.arr.count) return -EINVAL;
            if (w == (uint64_t)H) {
                signs = (float *)malloc((size_t)H * sizeof(float));
                if (!signs) return -ENOMEM;
                for (int c = 0; c < H; c++) {
                    signs[c] = (tripi_gguf_arr_f64(&kv->v.arr, off + (uint64_t)c) < 0.0) ? -1.0f : 1.0f;
                }
                found = true;
                break;
            }
            off += w;
        }
        if (!found) return -EINVAL;
    }

    tripi_v4_fwht_rows_f32(NULL, embs, n_rows, H, had_bs, 0);

    if (signs) {
        for (int r = 0; r < n_rows; r++) {
            float *row = embs + (size_t)r * (size_t)H;
            for (int c = 0; c < H; c++) row[c] *= signs[c];
        }
        free(signs);
    }
    return 1;
}

typedef struct {
    int32_t img_start;
    int32_t img_end;
    int32_t slice_start;
    int32_t slice_end;
    int32_t id_start;
    int32_t id_end;
    int32_t img_pad;
    int32_t vid_pad;
    int32_t nl_id;
} MinicpmVisTokens;

static bool resolve_minicpm_tokens(const TriPiTokenizer *tok, MinicpmVisTokens *out) {
    if (!tok || !out) return false;
    int32_t V = tripi_tok_vocab_size(tok);
    out->img_start   = find_tok_id_exact(tok, "<image>",      248078);
    out->img_end     = find_tok_id_exact(tok, "</image>",     248079);
    out->slice_start = find_tok_id_exact(tok, "<slice>",      248088);
    out->slice_end   = find_tok_id_exact(tok, "</slice>",     248089);
    out->id_start    = find_tok_id_exact(tok, "<image_id>",   248090);
    out->id_end      = find_tok_id_exact(tok, "</image_id>",  248091);
    out->img_pad     = find_tok_id_exact(tok, "<|image_pad|>", 248056);
    out->vid_pad     = find_tok_id_exact(tok, "<|video_pad|>", 248057);
    if (out->img_start < 0 || out->img_end < 0 || out->slice_start < 0 || out->slice_end < 0 ||
        out->id_start < 0 || out->id_end < 0 || out->img_pad < 0 || out->vid_pad < 0) {
        return false;
    }
    int32_t *nl_ids = NULL;
    int32_t nl_n = tripi_tok_encode(tok, "\n", 1u, 0, true, &nl_ids);
    if (nl_n <= 0 || !nl_ids || nl_ids[0] < 0 || nl_ids[0] >= V) {
        free(nl_ids);
        return false;
    }
    out->nl_id = nl_ids[0];
    free(nl_ids);
    return true;
}

static int mm_validate_prepared_bounds(const TriPiMmPrepared *prep, bool check_embeds,
                                       char *err_buf, size_t err_cap) {
    if (!prep || prep->n_items < 0 || prep->n_items > TRIPI_MM_MAX_ITEMS || prep->n_vis_tokens < 0) {
        set_err(err_buf, err_cap, "invalid TriPiMmPrepared item or token counts");
        return -EINVAL;
    }
    if (check_embeds && prep->n_vis_tokens > 0 && !prep->vis_embeds) {
        set_err(err_buf, err_cap, "TriPiMmPrepared missing vis_embeds");
        return -EINVAL;
    }
    int64_t total_vis = 0;
    const bool is_minicpm = (prep->vis_arch == TRIPI_VIS_ARCH_MINICPMV47);
    for (int i = 0; i < prep->n_items; i++) {
        int nf = prep->item_n_frames[i];
        int nt = prep->item_n_tiles[i];
        int sr = prep->item_slice_rows[i];
        int sc = prep->item_slice_cols[i];
        if (nf < 0 || nf > TRIPI_MM_MAX_FRAMES || nt < 0 || nt > TRIPI_MM_MAX_TILES ||
            sr < 0 || sc < 0) {
            set_err(err_buf, err_cap, "TriPiMmPrepared item %d metadata out of bounds", i);
            return -EINVAL;
        }
        if ((sr > 0) != (sc > 0)) {
            set_err(err_buf, err_cap, "TriPiMmPrepared item %d asymmetric slice_rows/cols (%dx%d)", i, sr, sc);
            return -EINVAL;
        }
        int64_t n_sl = (int64_t)sr * (int64_t)sc;
        if (n_sl > (int64_t)(TRIPI_MM_MAX_TILES - 1)) {
            set_err(err_buf, err_cap, "TriPiMmPrepared item %d slice grid exceeds TRIPI_MM_MAX_TILES", i);
            return -EINVAL;
        }
        if (n_sl > 0 && nt != 1 + (int)n_sl) {
            set_err(err_buf, err_cap, "TriPiMmPrepared item %d n_tiles=%d != 1 + %dx%d", i, nt, sr, sc);
            return -EINVAL;
        }
        if (is_minicpm && !prep->item_is_video[i]) {
            if (nt > 0) {
                if (n_sl == 0 && nt != 1) {
                    set_err(err_buf, err_cap, "TriPiMmPrepared item %d n_tiles=%d without slice grid", i, nt);
                    return -EINVAL;
                }
                for (int ti = 0; ti < nt; ti++) {
                    int tc = prep->item_tile_tok_counts[i][ti];
                    int gh = prep->item_tile_grid_h[i][ti];
                    int gw = prep->item_tile_grid_w[i][ti];
                    if (tc <= 0 || gh < 0 || gw < 0 ||
                        (gh > 0 && gw > 0 && (int64_t)gh * (int64_t)gw != (int64_t)tc)) {
                        set_err(err_buf, err_cap, "TriPiMmPrepared item %d tile %d invalid count/grid", i, ti);
                        return -EINVAL;
                    }
                    total_vis += tc;
                }
            } else {
                if (nf < 1 || prep->item_tok_counts[i][0] <= 0) {
                    set_err(err_buf, err_cap, "TriPiMmPrepared item %d invalid overview token count", i);
                    return -EINVAL;
                }
                total_vis += prep->item_tok_counts[i][0];
            }
        } else {
            for (int fi = 0; fi < nf; fi++) {
                int fc = prep->item_tok_counts[i][fi];
                if (fc < 0) {
                    set_err(err_buf, err_cap, "TriPiMmPrepared item %d frame %d negative count", i, fi);
                    return -EINVAL;
                }
                total_vis += fc;
            }
        }
        if (total_vis > (int64_t)INT32_MAX) {
            set_err(err_buf, err_cap, "TriPiMmPrepared total visual token overflow");
            return -EINVAL;
        }
    }
    if (check_embeds && total_vis != (int64_t)prep->n_vis_tokens) {
        set_err(err_buf, err_cap, "TriPiMmPrepared item token sum (%lld) != n_vis_tokens (%d)",
                (long long)total_vis, prep->n_vis_tokens);
        return -EINVAL;
    }
    return 0;
}

int32_t tripi_mm_count_item_tokens(
    const TriPiTokenizer *tok,
    const TriPiMmPrepared *prep,
    int item_idx,
    int image_local_idx
) {
    if (!prep || item_idx < 0 || item_idx >= prep->n_items || prep->n_items > TRIPI_MM_MAX_ITEMS) return -1;
    if (mm_validate_prepared_bounds(prep, false, NULL, 0) != 0) return -1;
    if (prep->vis_arch != TRIPI_VIS_ARCH_MINICPMV47) {
        int64_t tot = 0;
        for (int fi = 0; fi < prep->item_n_frames[item_idx]; fi++) {
            tot += 2LL + (int64_t)prep->item_tok_counts[item_idx][fi];
        }
        return (tot > (int64_t)INT32_MAX) ? -1 : (int32_t)tot;
    }
    MinicpmVisTokens mc_chk;
    if (tok && !resolve_minicpm_tokens(tok, &mc_chk)) return -1;
    if (prep->item_is_video[item_idx]) {
        int64_t tot = 0;
        for (int fi = 0; fi < prep->item_n_frames[item_idx]; fi++) {
            tot += 2LL + (int64_t)prep->item_tok_counts[item_idx][fi];
        }
        return (tot > (int64_t)INT32_MAX) ? -1 : (int32_t)tot;
    }
    int64_t tot = 0;
    char idx_s[16];
    int ilen = snprintf(idx_s, sizeof(idx_s), "%d", image_local_idx);
    int32_t *idx_ids = NULL;
    int32_t n_idx = (tok && ilen > 0) ? tripi_tok_encode(tok, idx_s, (size_t)ilen, 0, true, &idx_ids) : 1;
    free(idx_ids);
    if (n_idx < 1) return -1;
    tot += 2LL + (int64_t)n_idx; /* <image_id> + digits + </image_id> */

    int ov_toks = (prep->item_n_tiles[item_idx] > 0)
                ? prep->item_tile_tok_counts[item_idx][0]
                : prep->item_tok_counts[item_idx][0];
    tot += 2LL + (int64_t)ov_toks; /* <image> + ov_toks + </image> */

    int rows = prep->item_slice_rows[item_idx];
    int cols = prep->item_slice_cols[item_idx];
    if (rows > 0 && cols > 0 && prep->item_n_tiles[item_idx] >= 1 + rows * cols) {
        int32_t *nl_ids = NULL;
        int32_t n_nl = tok ? tripi_tok_encode(tok, "\n", 1u, 0, true, &nl_ids) : 1;
        free(nl_ids);
        if (n_nl < 1) n_nl = 1;
        for (int r = 0; r < rows; r++) {
            if (r > 0) tot += (int64_t)n_nl;
            for (int c = 0; c < cols; c++) {
                int ti = 1 + r * cols + c;
                tot += 2LL + (int64_t)prep->item_tile_tok_counts[item_idx][ti];
            }
        }
    }
    return (tot > (int64_t)INT32_MAX) ? -1 : (int32_t)tot;
}

int tripi_mm_splice_prompt_from_idx(
    const char *arch,
    const TriPiGguf *gguf,
    const TriPiTokenizer *tok,
    const char *rendered_prompt,
    size_t rendered_len,
    const TriPiMmPrepared *prep,
    int add_bos,
    int start_image_local_idx,
    int H,
    int tmax,
    int32_t **out_ids,
    float **out_embeds,
    int32_t *out_n_tokens,
    char *err_buf,
    size_t err_cap
) {
    if (!gguf || !tok || !rendered_prompt || !prep || !prep->has_media ||
        !out_ids || !out_embeds || !out_n_tokens || H <= 0 ||
        start_image_local_idx < 0 || start_image_local_idx > TRIPI_MM_MAX_ITEMS) {
        set_err(err_buf, err_cap, "invalid arguments to tripi_mm_splice_prompt");
        return -EINVAL;
    }
    *out_ids = NULL;
    *out_embeds = NULL;
    *out_n_tokens = 0;
    if (prep->proj_dim != H) {
        set_err(err_buf, err_cap, "vision embedding dim %d != model hidden_size %d", prep->proj_dim, H);
        return -EINVAL;
    }
    int vrc = mm_validate_prepared_bounds(prep, true, err_buf, err_cap);
    if (vrc != 0) return vrc;

    const bool is_minicpm = (prep->vis_arch == TRIPI_VIS_ARCH_MINICPMV47);
    int32_t boi_id = 0, img_id = 0, eoi_id = 0;
    MinicpmVisTokens mc_tok;
    memset(&mc_tok, 0, sizeof(mc_tok));
    if (is_minicpm) {
        if (!resolve_minicpm_tokens(tok, &mc_tok)) {
            set_err(err_buf, err_cap, "tokenizer missing required MiniCPM-V-4.7 special vision tokens");
            return -EINVAL;
        }
        img_id = mc_tok.img_pad;
    } else {
        tripi_mm_resolve_vision_tokens(arch, tok, &boi_id, &img_id, &eoi_id);
    }

    int32_t *ids = NULL;
    int32_t n_ids = 0, cap_ids = 0;
    int32_t *vis_slots = (prep->n_vis_tokens > 0)
                       ? (int32_t *)malloc((size_t)prep->n_vis_tokens * sizeof(int32_t))
                       : NULL;
    if (prep->n_vis_tokens > 0 && !vis_slots) return -ENOMEM;
    int n_vis_slots = 0;
    bool first_seg = true;
    int img_local_idx = start_image_local_idx;

    /* Split rendered prompt cleanly around ordered markers, preserving exact text/media interleaving */
    const char *cur = rendered_prompt;
    const char *end = rendered_prompt + rendered_len;
    for (int i = 0; i < prep->n_items; i++) {
        const char *mk = prep->markers[i];
        size_t mkl = strlen(mk);
        const char *hit = strstr(cur, mk);
        if (!hit || hit >= end) {
            free(vis_slots); free(ids);
            set_err(err_buf, err_cap, "rendered chat prompt lost media marker %s", mk);
            return -EINVAL;
        }
        size_t seg_len = (size_t)(hit - cur);
        if (seg_len > 0 || first_seg) {
            int32_t *seg_ids = NULL;
            int32_t sn = tripi_tok_encode(tok, cur, seg_len, first_seg ? add_bos : 0, true, &seg_ids);
            if (sn < 0) { free(seg_ids); free(vis_slots); free(ids); return -EINVAL; }
            for (int32_t j = 0; j < sn; j++) {
                if (seg_ids[j] == img_id || (is_minicpm && seg_ids[j] == mc_tok.vid_pad)) {
                    free(seg_ids); free(vis_slots); free(ids);
                    set_err(err_buf, err_cap, "unexpected literal visual placeholder token in user text");
                    return -EINVAL;
                }
            }
            int rc = ids_append(&ids, &n_ids, &cap_ids, seg_ids, sn);
            free(seg_ids);
            if (rc != 0) { free(vis_slots); free(ids); return rc; }
            first_seg = false;
        }
        if (is_minicpm) {
            if (prep->item_is_video[i]) {
                for (int fi = 0; fi < prep->item_n_frames[i]; fi++) {
                    int nv = prep->item_tok_counts[i][fi];
                    if (ids_append(&ids, &n_ids, &cap_ids, &mc_tok.img_start, 1) != 0) { free(vis_slots); free(ids); return -ENOMEM; }
                    for (int v = 0; v < nv; v++) {
                        if (n_vis_slots >= prep->n_vis_tokens) { free(vis_slots); free(ids); return -EINVAL; }
                        vis_slots[n_vis_slots++] = n_ids;
                        if (ids_append(&ids, &n_ids, &cap_ids, &mc_tok.vid_pad, 1) != 0) { free(vis_slots); free(ids); return -ENOMEM; }
                    }
                    if (ids_append(&ids, &n_ids, &cap_ids, &mc_tok.img_end, 1) != 0) { free(vis_slots); free(ids); return -ENOMEM; }
                }
            } else {
                /* <image_id>{local_idx}</image_id><image><|image_pad|>*N_ov</image>[slices] */
                char idx_s[16];
                int ilen = snprintf(idx_s, sizeof(idx_s), "%d", img_local_idx++);
                int32_t *idx_ids = NULL;
                int32_t n_idx = tripi_tok_encode(tok, idx_s, (size_t)ilen, 0, true, &idx_ids);
                if (n_idx < 0) { free(idx_ids); free(vis_slots); free(ids); return -EINVAL; }
                if (ids_append(&ids, &n_ids, &cap_ids, &mc_tok.id_start, 1) != 0 ||
                    ids_append(&ids, &n_ids, &cap_ids, idx_ids, n_idx) != 0 ||
                    ids_append(&ids, &n_ids, &cap_ids, &mc_tok.id_end, 1) != 0) {
                    free(idx_ids); free(vis_slots); free(ids); return -ENOMEM;
                }
                free(idx_ids);

                int ov_toks = (prep->item_n_tiles[i] > 0)
                            ? prep->item_tile_tok_counts[i][0]
                            : prep->item_tok_counts[i][0];
                if (ids_append(&ids, &n_ids, &cap_ids, &mc_tok.img_start, 1) != 0) { free(vis_slots); free(ids); return -ENOMEM; }
                for (int v = 0; v < ov_toks; v++) {
                    if (n_vis_slots >= prep->n_vis_tokens) { free(vis_slots); free(ids); return -EINVAL; }
                    vis_slots[n_vis_slots++] = n_ids;
                    if (ids_append(&ids, &n_ids, &cap_ids, &mc_tok.img_pad, 1) != 0) { free(vis_slots); free(ids); return -ENOMEM; }
                }
                if (ids_append(&ids, &n_ids, &cap_ids, &mc_tok.img_end, 1) != 0) { free(vis_slots); free(ids); return -ENOMEM; }

                int rows = prep->item_slice_rows[i];
                int cols = prep->item_slice_cols[i];
                if (rows > 0 && cols > 0 && prep->item_n_tiles[i] >= 1 + rows * cols) {
                    int32_t *nl_ids = NULL;
                    int32_t n_nl = tripi_tok_encode(tok, "\n", 1u, 0, true, &nl_ids);
                    if (n_nl <= 0 || !nl_ids) {
                        free(nl_ids);
                        nl_ids = NULL;
                        n_nl = 0;
                    }
                    for (int r = 0; r < rows; r++) {
                        if (r > 0) {
                            int nrc = (n_nl > 0)
                                    ? ids_append(&ids, &n_ids, &cap_ids, nl_ids, n_nl)
                                    : ids_append(&ids, &n_ids, &cap_ids, &mc_tok.nl_id, 1);
                            if (nrc != 0) { free(nl_ids); free(vis_slots); free(ids); return -ENOMEM; }
                        }
                        for (int c = 0; c < cols; c++) {
                            int ti = 1 + r * cols + c;
                            int nv = prep->item_tile_tok_counts[i][ti];
                            if (ids_append(&ids, &n_ids, &cap_ids, &mc_tok.slice_start, 1) != 0) {
                                free(nl_ids); free(vis_slots); free(ids); return -ENOMEM;
                            }
                            for (int v = 0; v < nv; v++) {
                                if (n_vis_slots >= prep->n_vis_tokens) { free(nl_ids); free(vis_slots); free(ids); return -EINVAL; }
                                vis_slots[n_vis_slots++] = n_ids;
                                if (ids_append(&ids, &n_ids, &cap_ids, &mc_tok.img_pad, 1) != 0) {
                                    free(nl_ids); free(vis_slots); free(ids); return -ENOMEM;
                                }
                            }
                            if (ids_append(&ids, &n_ids, &cap_ids, &mc_tok.slice_end, 1) != 0) {
                                free(nl_ids); free(vis_slots); free(ids); return -ENOMEM;
                            }
                        }
                    }
                    free(nl_ids);
                }
            }
        } else {
            for (int fi = 0; fi < prep->item_n_frames[i]; fi++) {
                int nv = prep->item_tok_counts[i][fi];
                if (ids_append(&ids, &n_ids, &cap_ids, &boi_id, 1) != 0) { free(vis_slots); free(ids); return -ENOMEM; }
                for (int v = 0; v < nv; v++) {
                    if (n_vis_slots >= prep->n_vis_tokens) { free(vis_slots); free(ids); return -EINVAL; }
                    vis_slots[n_vis_slots++] = n_ids;
                    if (ids_append(&ids, &n_ids, &cap_ids, &img_id, 1) != 0) { free(vis_slots); free(ids); return -ENOMEM; }
                }
                if (ids_append(&ids, &n_ids, &cap_ids, &eoi_id, 1) != 0) { free(vis_slots); free(ids); return -ENOMEM; }
            }
        }
        cur = hit + mkl;
    }
    if (cur < end) {
        int32_t *tail_ids = NULL;
        int32_t tn = tripi_tok_encode(tok, cur, (size_t)(end - cur), first_seg ? add_bos : 0, true, &tail_ids);
        if (tn < 0) { free(tail_ids); free(vis_slots); free(ids); return -EINVAL; }
        for (int32_t j = 0; j < tn; j++) {
            if (tail_ids[j] == img_id || (is_minicpm && tail_ids[j] == mc_tok.vid_pad)) {
                free(tail_ids); free(vis_slots); free(ids);
                set_err(err_buf, err_cap, "unexpected literal visual placeholder token in user text");
                return -EINVAL;
            }
        }
        int rc = ids_append(&ids, &n_ids, &cap_ids, tail_ids, tn);
        free(tail_ids);
        if (rc != 0) { free(vis_slots); free(ids); return rc; }
    }

    if (n_vis_slots != prep->n_vis_tokens) {
        free(vis_slots); free(ids);
        set_err(err_buf, err_cap, "vision splice count mismatch (%d != %d)", n_vis_slots, prep->n_vis_tokens);
        return -EINVAL;
    }

    /* Enforce combined text + vision context limit BEFORE embedding allocation! */
    if (n_ids <= 0 || (tmax > 0 && n_ids >= tmax)) {
        free(vis_slots); free(ids);
        set_err(err_buf, err_cap, "combined multimodal prompt length (%d tokens) exceeds tmax (%d)", n_ids, tmax);
        return -E2BIG;
    }

    const TriPiGgufTensor *emb_t = tripi_gguf_find_tensor(gguf, "token_embd.weight");
    if (!emb_t || !emb_t->ptr || tripi_gguf_tensor_eff_ndims(emb_t) != 2u ||
        emb_t->dims[0] != (uint64_t)H || emb_t->dims[1] == 0 ||
        !mm_ggml_row_type_supported(emb_t->ggml_type, H)) {
        free(vis_slots); free(ids);
        set_err(err_buf, err_cap, "model GGUF missing compatible token_embd.weight");
        return -EINVAL;
    }
    const uint64_t emb_rows = emb_t->dims[1];
    const int32_t tok_vocab = tripi_tok_vocab_size(tok);
    for (int32_t i = 0; i < n_ids; i++) {
        if (ids[i] < 0 || (uint64_t)ids[i] >= emb_rows || (tok_vocab > 0 && ids[i] >= tok_vocab)) {
            const int32_t bad_id = ids[i];
            free(vis_slots); free(ids);
            set_err(err_buf, err_cap, "spliced token id %d out of embedding/vocab bounds (emb_rows=%llu vocab=%d)",
                    bad_id, (unsigned long long)emb_rows, tok_vocab);
            return -EINVAL;
        }
    }

    float *embs = (float *)aligned64_alloc((size_t)n_ids * (size_t)H * sizeof(float));
    if (!embs) { free(vis_slots); free(ids); return -ENOMEM; }
    tripi_v4_dequant_rows_f32(NULL, emb_t->ptr, emb_t->ggml_type, ids, n_ids, H, embs);

    /* Gemma-4 scales token_embd rows by sqrt(H) before splicing pre-scaled vision embeddings */
    if (arch && strcasestr(arch, "gemma4")) {
        float sc = sqrtf((float)H);
        size_t tot = (size_t)n_ids * (size_t)H;
        for (size_t i = 0; i < tot; i++) embs[i] *= sc;
    }

    /* PrismML inverse Hadamard (Bonsai-2 2B/4B bs=512, 9B bs=4096, 27B bs=1024) before splicing primal vision embeds */
    int hrc = tripi_mm_apply_prism_inverse_hadamard(gguf, embs, n_ids, H);
    if (hrc < 0) {
        free(embs);
        free(vis_slots);
        free(ids);
        set_err(err_buf, err_cap, "PrismML inverse Hadamard failed (%d)", hrc);
        return hrc;
    }

    /* Splice soft visual embeddings strictly at recorded marker-expanded slots! */
    for (int vpos = 0; vpos < n_vis_slots; vpos++) {
        int32_t slot = vis_slots[vpos];
        memcpy(embs + (size_t)slot * (size_t)H,
               prep->vis_embeds + (size_t)vpos * (size_t)H,
               (size_t)H * sizeof(float));
    }
    free(vis_slots);

    *out_ids      = ids;
    *out_embeds   = embs;
    *out_n_tokens = n_ids;
    return 0;
}

int tripi_mm_splice_prompt_ex(
    const char *arch,
    const TriPiGguf *gguf,
    const TriPiTokenizer *tok,
    const char *rendered_prompt,
    size_t rendered_len,
    const TriPiMmPrepared *prep,
    int add_bos,
    int H,
    int tmax,
    int32_t **out_ids,
    float **out_embeds,
    int32_t *out_n_tokens,
    char *err_buf,
    size_t err_cap
) {
    return tripi_mm_splice_prompt_from_idx(arch, gguf, tok, rendered_prompt, rendered_len,
                                           prep, add_bos, 0, H, tmax, out_ids, out_embeds,
                                           out_n_tokens, err_buf, err_cap);
}

int tripi_mm_splice_prompt(
    const char *arch,
    const TriPiGguf *gguf,
    const TriPiTokenizer *tok,
    const char *rendered_prompt,
    size_t rendered_len,
    const TriPiMmPrepared *prep,
    int H,
    int tmax,
    int32_t **out_ids,
    float **out_embeds,
    int32_t *out_n_tokens,
    char *err_buf,
    size_t err_cap
) {
    return tripi_mm_splice_prompt_ex(arch, gguf, tok, rendered_prompt, rendered_len,
                                     prep, -1, H, tmax, out_ids, out_embeds, out_n_tokens,
                                     err_buf, err_cap);
}

/* Exact MiniCPM-V-4.7 Canvas M-RoPE position_ids [3, n_prompt] + rope_delta
 * matching MiniCPMV4_7Model.get_rope_index() in transformers/models/minicpmv4_7. */
static void mrope_fill_vision_grid(
    int32_t *pos_t, int32_t *pos_h, int32_t *pos_w,
    int32_t start_idx, int32_t end_idx, int32_t origin,
    int grid_h, int grid_w, int canvas_h, int canvas_w,
    int h_off, int w_off
) {
    if (grid_h <= 0 || grid_w <= 0) return;
    if (canvas_h <= 0) canvas_h = grid_h;
    if (canvas_w <= 0) canvas_w = grid_w;
    int32_t idx = start_idx;
    for (int r = 0; r < grid_h; r++) {
        int hc = (grid_h == 1)
               ? 0
               : (int)minicpm_round_even_i64((double)r * (double)(canvas_h - 1) / (double)(grid_h - 1));
        hc += h_off;
        for (int c = 0; c < grid_w && idx < end_idx; c++, idx++) {
            int wc = (grid_w == 1)
                   ? 0
                   : (int)minicpm_round_even_i64((double)c * (double)(canvas_w - 1) / (double)(grid_w - 1));
            wc += w_off;
            pos_t[idx] = origin;
            pos_h[idx] = origin + hc;
            pos_w[idx] = origin + wc;
        }
    }
}

typedef struct {
    int     modality; /* 1=image, 2=video */
    int32_t thumb_start;
    int32_t thumb_end;
    int32_t frame_end;
    int     n_slices;
    int32_t sl_start[TRIPI_MM_MAX_TILES];
    int32_t sl_end[TRIPI_MM_MAX_TILES];
} MropeFrame;

typedef struct {
    int32_t    group_start;
    int32_t    group_end;
    int        first_frame;
    int        n_frames;
} MropeGroup;

static bool is_mc_gap_marker(int32_t id, const MinicpmVisTokens *t) {
    return id == t->slice_start || id == t->slice_end ||
           id == t->img_start || id == t->img_end || id == t->nl_id;
}

bool tripi_mm_is_minicpm_gap_marker(const TriPiTokenizer *tok, int32_t tok_id) {
    if (!tok || tok_id < 0) return false;
    MinicpmVisTokens mt;
    if (!resolve_minicpm_tokens(tok, &mt)) return false;
    return is_mc_gap_marker(tok_id, &mt);
}

bool tripi_mm_boundary_bpe_clean(
    const TriPiTokenizer *tok, int32_t last_prefix_tok,
    const char *suffix_text, size_t suffix_len,
    const int32_t *suffix_ids, int32_t n_suffix
) {
    if (!tok || last_prefix_tok < 0 || !suffix_text || suffix_len == 0u || !suffix_ids || n_suffix <= 0) {
        return false;
    }
    size_t last_len = 0u;
    char *last_dec = tripi_tok_decode(tok, &last_prefix_tok, 1, false, &last_len);
    if (!last_dec || last_len == 0u) {
        free(last_dec);
        return false;
    }
    if (last_len > SIZE_MAX - suffix_len - 1u) {
        free(last_dec);
        return false;
    }
    char *comb = (char *)malloc(last_len + suffix_len + 1u);
    if (!comb) {
        free(last_dec);
        return false;
    }
    memcpy(comb, last_dec, last_len);
    memcpy(comb + last_len, suffix_text, suffix_len);
    comb[last_len + suffix_len] = '\0';
    free(last_dec);

    int32_t *comb_ids = NULL;
    int32_t n_comb = tripi_tok_encode(tok, comb, last_len + suffix_len, 0, true, &comb_ids);
    free(comb);
    bool ok = (n_comb == 1 + n_suffix && comb_ids != NULL &&
               comb_ids[0] == last_prefix_tok &&
               memcmp(comb_ids + 1, suffix_ids, (size_t)n_suffix * sizeof(int32_t)) == 0);
    free(comb_ids);
    return ok;
}

int tripi_mm_compute_canvas_mrope_ex(
    const TriPiTokenizer *tok,
    const TriPiMmPrepared *prep,
    const int32_t *prompt_ids,
    int32_t n_prompt,
    int32_t start_logical_pos,
    int32_t prefix_token_offset,
    int32_t **out_pos_3xn,
    int32_t *out_rope_delta,
    int32_t *out_last_frame_end
) {
    if (!tok || !prep || !prompt_ids || n_prompt <= 0 ||
        start_logical_pos < 0 || prefix_token_offset < 0 ||
        (int64_t)start_logical_pos + (int64_t)n_prompt > (int64_t)INT32_MAX ||
        (int64_t)prefix_token_offset + (int64_t)n_prompt > (int64_t)INT32_MAX ||
        !out_pos_3xn || !out_rope_delta) return -EINVAL;
    *out_pos_3xn    = NULL;
    *out_rope_delta = 0;
    if (out_last_frame_end) *out_last_frame_end = 0;
    if (mm_validate_prepared_bounds(prep, false, NULL, 0) != 0) return -EINVAL;

    MinicpmVisTokens mt;
    if (!resolve_minicpm_tokens(tok, &mt)) return -EINVAL;

    /* Collect flattened per-modality LLM token grids (grid_h, grid_w) in exact crop order */
    enum { MAX_CROPS = TRIPI_MM_MAX_ITEMS * TRIPI_MM_MAX_TILES };
    int img_gh[MAX_CROPS], img_gw[MAX_CROPS], n_img_crops = 0;
    int vid_gh[MAX_CROPS], vid_gw[MAX_CROPS], n_vid_crops = 0;
    int64_t exp_vis_toks = 0;
    for (int i = 0; i < prep->n_items; i++) {
        int nt = prep->item_n_tiles[i];
        if (prep->item_is_video[i]) {
            int nf = (nt > 0) ? nt : prep->item_n_frames[i];
            for (int t = 0; t < nf && n_vid_crops < MAX_CROPS; t++) {
                int gh = (t < nt && prep->item_tile_grid_h[i][t] > 0) ? prep->item_tile_grid_h[i][t] : 1;
                int gw = (t < nt && prep->item_tile_grid_w[i][t] > 0)
                       ? prep->item_tile_grid_w[i][t] : prep->item_tok_counts[i][t];
                vid_gh[n_vid_crops] = gh;
                vid_gw[n_vid_crops] = gw;
                exp_vis_toks += (int64_t)gh * (int64_t)gw;
                n_vid_crops++;
            }
        } else {
            int n_use = (nt > 0) ? nt : 1;
            for (int t = 0; t < n_use && n_img_crops < MAX_CROPS; t++) {
                int gh = (t < nt && prep->item_tile_grid_h[i][t] > 0) ? prep->item_tile_grid_h[i][t] : 1;
                int gw = (t < nt && prep->item_tile_grid_w[i][t] > 0)
                       ? prep->item_tile_grid_w[i][t] : prep->item_tok_counts[i][0];
                img_gh[n_img_crops] = gh;
                img_gw[n_img_crops] = gw;
                exp_vis_toks += (int64_t)gh * (int64_t)gw;
                n_img_crops++;
            }
        }
    }

    /* Pass 1: group visual spans exactly like MiniCPMV4_7Model._group_visual_frames() */
    MropeFrame *frames = (MropeFrame *)calloc((size_t)MAX_CROPS, sizeof(MropeFrame));
    MropeGroup *groups = (MropeGroup *)calloc((size_t)MAX_CROPS, sizeof(MropeGroup));
    if (!frames || !groups) { free(frames); free(groups); return -ENOMEM; }
    int n_frames = 0, n_groups = 0;
    int32_t prev_end = 0;
    int cur_frame = -1;
    int64_t found_vis_toks = 0;

    int32_t idx = 0;
    while (idx < n_prompt) {
        int mod = 0;
        if (prompt_ids[idx] == mt.img_pad)      mod = 1;
        else if (prompt_ids[idx] == mt.vid_pad) mod = 2;
        if (mod == 0) { idx++; continue; }
        int32_t c_start = idx;
        while (idx < n_prompt &&
               ((mod == 1 && prompt_ids[idx] == mt.img_pad) ||
                (mod == 2 && prompt_ids[idx] == mt.vid_pad))) {
            idx++;
        }
        int32_t c_end = idx;
        found_vis_toks += (int64_t)(c_end - c_start);
        if (cur_frame >= 0 && c_start > 0 && prompt_ids[c_start - 1] == mt.slice_start) {
            MropeFrame *f = &frames[cur_frame];
            if (f->n_slices >= TRIPI_MM_MAX_TILES) {
                free(frames); free(groups);
                return -EINVAL;
            }
            f->sl_start[f->n_slices] = c_start;
            f->sl_end[f->n_slices]   = c_end;
            f->n_slices++;
        } else {
            if (n_frames >= MAX_CROPS) {
                free(frames); free(groups);
                return -EINVAL;
            }
            cur_frame = n_frames++;
            MropeFrame *f = &frames[cur_frame];
            f->modality    = mod;
            f->thumb_start = c_start;
            f->thumb_end   = c_end;
            f->n_slices    = 0;

            bool adjacent = (n_groups > 0);
            if (adjacent) {
                int32_t g_lim = (c_start > 0) ? (c_start - 1) : 0;
                for (int32_t k = prev_end; k < g_lim; k++) {
                    if (!is_mc_gap_marker(prompt_ids[k], &mt)) { adjacent = false; break; }
                }
            }
            if (adjacent) {
                groups[n_groups - 1].n_frames++;
            } else {
                MropeGroup *g = &groups[n_groups++];
                g->group_start = (c_start > 0) ? (c_start - 1) : 0;
                g->first_frame = cur_frame;
                g->n_frames    = 1;
            }
        }
        prev_end = c_end;
    }

    if (found_vis_toks != exp_vis_toks ||
        (prep->n_vis_tokens > 0 && found_vis_toks != (int64_t)prep->n_vis_tokens)) {
        free(frames); free(groups);
        return -EINVAL;
    }

    for (int gi = 0; gi < n_groups; gi++) {
        MropeGroup *g = &groups[gi];
        for (int fi = 0; fi < g->n_frames; fi++) {
            MropeFrame *f = &frames[g->first_frame + fi];
            int32_t fe = (f->n_slices > 0) ? f->sl_end[f->n_slices - 1] : f->thumb_end;
            while (fe < n_prompt && is_mc_gap_marker(prompt_ids[fe], &mt)) fe++;
            f->frame_end = fe;
        }
        g->group_end = frames[g->first_frame + g->n_frames - 1].frame_end;
    }

    if ((size_t)n_prompt > SIZE_MAX / (3u * sizeof(int32_t))) {
        free(frames); free(groups);
        return -EINVAL;
    }
    int32_t *pos = (int32_t *)malloc(3u * (size_t)n_prompt * sizeof(int32_t));
    if (!pos) { free(frames); free(groups); return -ENOMEM; }
    int32_t *pos_t = pos;
    int32_t *pos_h = pos + (size_t)n_prompt;
    int32_t *pos_w = pos + 2u * (size_t)n_prompt;
    for (int32_t i = 0; i < n_prompt; i++) pos_t[i] = pos_h[i] = pos_w[i] = start_logical_pos + i;

    int img_cur = 0, vid_cur = 0;
    int32_t current_pos = start_logical_pos;
    int32_t current_idx = 0;

    for (int gi = 0; gi < n_groups; gi++) {
        const MropeGroup *g = &groups[gi];
        if (g->group_start > current_idx) {
            int32_t tlen = g->group_start - current_idx;
            for (int32_t j = 0; j < tlen; j++) {
                pos_t[current_idx + j] = pos_h[current_idx + j] = pos_w[current_idx + j] = current_pos + j;
            }
            current_pos += tlen;
        }

        int32_t frame_cursor = g->group_start;
        for (int fi = 0; fi < g->n_frames; fi++) {
            const MropeFrame *f = &frames[g->first_frame + fi];
            int thumb_gh = 0, thumb_gw = 0;
            if (f->modality == 1 && img_cur < n_img_crops) {
                thumb_gh = img_gh[img_cur]; thumb_gw = img_gw[img_cur]; img_cur++;
            } else if (f->modality == 2 && vid_cur < n_vid_crops) {
                thumb_gh = vid_gh[vid_cur]; thumb_gw = vid_gw[vid_cur]; vid_cur++;
            } else {
                free(pos); free(frames); free(groups);
                return -EINVAL;
            }
            if ((int64_t)thumb_gh * (int64_t)thumb_gw != (int64_t)(f->thumb_end - f->thumb_start)) {
                free(pos); free(frames); free(groups);
                return -EINVAL;
            }

            int32_t frame_start = (f->thumb_start > 0) ? (f->thumb_start - 1) : 0;
            if (frame_start > frame_cursor) {
                int32_t gap_len = frame_start - frame_cursor;
                for (int32_t j = 0; j < gap_len; j++) {
                    pos_t[frame_cursor + j] = pos_h[frame_cursor + j] = pos_w[frame_cursor + j] = current_pos + j;
                }
                current_pos += gap_len + 1;
            }

            int32_t frame_end = (f->frame_end < g->group_end) ? f->frame_end : g->group_end;
            int32_t origin = current_pos;
            int32_t halo = (origin > 0) ? (origin - 1) : 0;

            int canvas_h = thumb_gh, canvas_w = thumb_gw;
            int num_rows = 0, num_cols = 0, first_sl_h = 0, first_sl_w = 0;
            if (f->n_slices > 0) {
                num_cols = f->n_slices;
                for (int k = 0; k < f->n_slices - 1; k++) {
                    if (f->sl_start[k + 1] - f->sl_end[k] > 2) { num_cols = k + 1; break; }
                }
                num_rows = (num_cols > 0) ? (f->n_slices / num_cols) : 1;
                if (num_rows * num_cols != f->n_slices) { num_rows = 1; num_cols = f->n_slices; }

                if (f->modality == 1 && img_cur < n_img_crops) {
                    first_sl_h = img_gh[img_cur]; first_sl_w = img_gw[img_cur]; img_cur++;
                } else if (f->modality == 2 && vid_cur < n_vid_crops) {
                    first_sl_h = vid_gh[vid_cur]; first_sl_w = vid_gw[vid_cur]; vid_cur++;
                } else {
                    free(pos); free(frames); free(groups);
                    return -EINVAL;
                }
                if ((int64_t)first_sl_h * (int64_t)first_sl_w != (int64_t)(f->sl_end[0] - f->sl_start[0])) {
                    free(pos); free(frames); free(groups);
                    return -EINVAL;
                }
                canvas_h = num_rows * first_sl_h;
                canvas_w = num_cols * first_sl_w;
            }

            /* Base coat + <image> halo + </image> far corner */
            for (int32_t j = frame_start; j < frame_end; j++) {
                pos_t[j] = pos_h[j] = pos_w[j] = origin;
            }
            pos_h[frame_start] = halo;
            pos_w[frame_start] = halo;
            if (f->thumb_end < frame_end) {
                pos_h[f->thumb_end] = origin + canvas_h;
                pos_w[f->thumb_end] = origin + canvas_w;
            }

            /* Thumbnail tokens stretched across full canvas */
            mrope_fill_vision_grid(pos_t, pos_h, pos_w, f->thumb_start, f->thumb_end,
                                   origin, thumb_gh, thumb_gw, canvas_h, canvas_w, 0, 0);

            /* Slices + <slice> / </slice> corner pins */
            for (int k = 0; k < f->n_slices; k++) {
                int h_off = (k / num_cols) * first_sl_h;
                int w_off = (k % num_cols) * first_sl_w;
                int sl_h = first_sl_h, sl_w = first_sl_w;
                if (k > 0) {
                    if (f->modality == 1 && img_cur < n_img_crops) {
                        sl_h = img_gh[img_cur]; sl_w = img_gw[img_cur]; img_cur++;
                    } else if (f->modality == 2 && vid_cur < n_vid_crops) {
                        sl_h = vid_gh[vid_cur]; sl_w = vid_gw[vid_cur]; vid_cur++;
                    } else {
                        free(pos); free(frames); free(groups);
                        return -EINVAL;
                    }
                    if ((int64_t)sl_h * (int64_t)sl_w != (int64_t)(f->sl_end[k] - f->sl_start[k])) {
                        free(pos); free(frames); free(groups);
                        return -EINVAL;
                    }
                }
                int32_t sl_m_start = f->sl_start[k] - 1;
                if (sl_m_start >= frame_start) {
                    pos_h[sl_m_start] = origin + h_off;
                    pos_w[sl_m_start] = origin + w_off;
                }
                if (f->sl_end[k] < frame_end) {
                    pos_h[f->sl_end[k]] = origin + h_off + sl_h - 1;
                    pos_w[f->sl_end[k]] = origin + w_off + sl_w - 1;
                }
                mrope_fill_vision_grid(pos_t, pos_h, pos_w, f->sl_start[k], f->sl_end[k],
                                       origin, sl_h, sl_w, 0, 0, h_off, w_off);
            }

            /* Newlines between slice rows pinned to right edge of finished row */
            for (int k = 0; k < f->n_slices - 1; k++) {
                int32_t gs = f->sl_end[k], ge = f->sl_start[k + 1];
                if (ge - gs <= 2) continue;
                int boundary_h = (k / num_cols + 1) * first_sl_h - 1;
                int right_w    = num_cols * first_sl_w;
                for (int32_t nl_i = gs + 1; nl_i < ge - 1; nl_i++) {
                    pos_h[nl_i] = origin + boundary_h;
                    pos_w[nl_i] = origin + right_w;
                }
            }

            current_pos  = origin + ((canvas_h > canvas_w) ? canvas_h : canvas_w) + 1;
            frame_cursor = frame_end;
        }

        if (frame_cursor < g->group_end) {
            int32_t trlen = g->group_end - frame_cursor;
            for (int32_t j = 0; j < trlen; j++) {
                pos_t[frame_cursor + j] = pos_h[frame_cursor + j] = pos_w[frame_cursor + j] = current_pos + j;
            }
            current_pos += trlen;
        }
        current_idx = g->group_end;
    }

    if (img_cur != n_img_crops || vid_cur != n_vid_crops) {
        free(pos); free(frames); free(groups);
        return -EINVAL;
    }

    if (current_idx < n_prompt) {
        int32_t rem = n_prompt - current_idx;
        for (int32_t j = 0; j < rem; j++) {
            pos_t[current_idx + j] = pos_h[current_idx + j] = pos_w[current_idx + j] = current_pos + j;
        }
    }

    int32_t max_p = pos[0];
    size_t total_mrope_elems = 3u * (size_t)n_prompt;
    for (size_t i = 0; i < total_mrope_elems; i++) {
        if (pos[i] > max_p) max_p = pos[i];
    }
    int64_t delta64 = (int64_t)max_p + 1LL - ((int64_t)prefix_token_offset + (int64_t)n_prompt);
    if (delta64 < (int64_t)INT32_MIN || delta64 > (int64_t)INT32_MAX) {
        free(pos);
        free(frames);
        free(groups);
        return -EINVAL;
    }
    *out_pos_3xn    = pos;
    *out_rope_delta = (int32_t)delta64;
    if (out_last_frame_end) {
        *out_last_frame_end = (n_groups > 0) ? groups[n_groups - 1].group_end : 0;
    }

    free(frames);
    free(groups);
    return 0;
}

int tripi_mm_compute_canvas_mrope(
    const TriPiTokenizer *tok,
    const TriPiMmPrepared *prep,
    const int32_t *prompt_ids,
    int32_t n_prompt,
    int32_t **out_pos_3xn,
    int32_t *out_rope_delta
) {
    return tripi_mm_compute_canvas_mrope_ex(tok, prep, prompt_ids, n_prompt, 0, 0,
                                            out_pos_3xn, out_rope_delta, NULL);
}
