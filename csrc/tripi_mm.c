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
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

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
        out->embeds    = cp;
        out->n_tokens  = s->n_tokens;
        out->proj_dim  = s->proj_dim;
        out->img_w     = s->img_w;
        out->img_h     = s->img_h;
        out->n_frames  = s->n_frames;
        out->cache_hit = true;
        memcpy(out->frame_pts_us, s->frame_pts_us, sizeof(out->frame_pts_us));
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
    s->embeds   = cp;
    s->n_tokens = res->n_tokens;
    s->proj_dim = res->proj_dim;
    s->img_w    = res->img_w;
    s->img_h    = res->img_h;
    s->n_frames = res->n_frames;
    memcpy(s->frame_pts_us, res->frame_pts_us, sizeof(s->frame_pts_us));
    pthread_mutex_unlock(&mm->cache_mu);
}

/* ============================================================================
 * 4. TriPiMmContext Lifecycle & Still Image Encoding
 * ============================================================================ */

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
    int ps      = (int)tripi_gguf_get_i64(g, "clip.vision.patch_size", 16);
    int nmerge  = (int)tripi_gguf_get_i64(g, "clip.vision.spatial_merge_size",
                  tripi_gguf_get_i64(g, "clip.vision.projection_scale_factor", default_merge));
    int pdim    = (int)tripi_gguf_get_i64(g, "clip.vision.projection_dim", 0);
    int img_sz  = (int)tripi_gguf_get_i64(g, "clip.vision.image_size", 240);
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
    sp->patch_w0     = pw0->ptr;
    sp->patch_w0_fmt = pw0->ggml_type;
    const TriPiGgufTensor *pw1 = tripi_gguf_find_tensor(g, "v.patch_embd.weight.1");
    if (pw1 && pw1->ptr) { sp->patch_w1 = pw1->ptr; sp->patch_w1_fmt = pw1->ggml_type; }
    sp->patch_b = mm_f32_tensor(mm, "v.patch_embd.bias");

    const TriPiGgufTensor *pe = tripi_gguf_find_tensor(g, "v.position_embd.weight");
    if (pe) {
        sp->pos_embd = mm_f32_tensor(mm, "v.position_embd.weight");
        if (arch == TRIPI_VIS_ARCH_GEMMA4V) sp->pos_grid_size = (int)pe->dims[1];
        else sp->pos_grid_size = (int)llround(sqrt((double)pe->dims[1]));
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

    if (arch == TRIPI_VIS_ARCH_GEMMA4V) {
        sp->mm0         = mm_make_linear(mm, "mm.input_projection.weight", "");
        sp->mm0_out_dim = pdim;
    } else if (tripi_gguf_find_tensor(g, "mm.0.weight")) {
        const TriPiGgufTensor *m0 = tripi_gguf_find_tensor(g, "mm.0.weight");
        sp->mm0         = mm_make_linear(mm, "mm.0.weight", "mm.0.bias");
        sp->mm0_out_dim = (int)m0->dims[1];
        const TriPiGgufTensor *m1 = tripi_gguf_find_tensor(g, "mm.1.weight");
        if (m1) {
            sp->mm1         = mm_make_linear(mm, "mm.1.weight", "mm.1.bias");
            sp->mm1_out_dim = (int)m1->dims[1];
        }
        if (tripi_gguf_find_tensor(g, "mm.2.weight")) sp->mm2 = mm_make_linear(mm, "mm.2.weight", "mm.2.bias");
    } else if (tripi_gguf_find_tensor(g, "mm.1.weight")) {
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

    /* Optional Mali-G720 GPU vision shader attach */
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
    mm->info.proj_dim   = pdim;
    mm->info.image_size = img_sz;

    char fp_hex[TRIPI_SHA256_HEX];
    if (tripi_sha256_file_fast(mmproj_path, fp_hex) == 0) {
        memcpy(mm->info.mmproj_fp, fp_hex, 24u);
        mm->info.mmproj_fp[24] = '\0';
    } else {
        snprintf(mm->info.mmproj_fp, sizeof(mm->info.mmproj_fp), "mmproj");
    }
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
    if (mm && out) *out = mm->info;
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

int tripi_mm_encode_rgb8(TriPiMmContext *mm, const uint8_t *rgb, int src_w, int src_h, int src_stride,
                         int target_w, int target_h, TriPiMmEncodeResult *out,
                         char *err_buf, size_t err_cap) {
    if (!mm || !rgb || !out || src_w <= 0 || src_h <= 0 ||
        src_w > MM_MAX_IMG_DIM || src_h > MM_MAX_IMG_DIM) {
        set_err(err_buf, err_cap, "invalid RGB8 image dimensions (%dx%d)", src_w, src_h);
        return -EINVAL;
    }
    memset(out, 0, sizeof(*out));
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

int tripi_mm_encode_image_bytes(TriPiMmContext *mm, const uint8_t *raw, size_t raw_len,
                                int target_w, int target_h, TriPiMmEncodeResult *out,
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
                               mm->info.arch == TRIPI_VIS_ARCH_LFM3VL) &&
                              target_w <= 0 && target_h <= 0);
    int tw = 0, th = 0;
    if (!auto_aspect) {
        tripi_mm_align_resolution(mm, target_w, target_h, &tw, &th);
    }

    /* Cache key: mmproj_fp + raw_sha256 + target/aligned dims + preprocessing mean/std */
    TriPiSha256 sh;
    tripi_sha256_init(&sh);
    tripi_sha256_update(&sh, "IMG|", 4);
    tripi_sha256_update(&sh, mm->info.mmproj_fp, strlen(mm->info.mmproj_fp));
    if (auto_aspect) {
        int def = mm->default_vision_size;
        tripi_sha256_update(&sh, &target_w, sizeof(target_w));
        tripi_sha256_update(&sh, &target_h, sizeof(target_h));
        tripi_sha256_update(&sh, &def, sizeof(def));
    } else {
        tripi_sha256_update(&sh, &tw, sizeof(tw));
        tripi_sha256_update(&sh, &th, sizeof(th));
    }
    tripi_sha256_update(&sh, mm->mean, sizeof(mm->mean));
    tripi_sha256_update(&sh, mm->std, sizeof(mm->std));
    tripi_sha256_update(&sh, raw, raw_len);
    uint8_t dig[TRIPI_SHA256_BYTES];
    char key_hex[TRIPI_SHA256_HEX];
    tripi_sha256_final(&sh, dig);
    tripi_sha256_hex(dig, key_hex);

    if (mm_cache_lookup(mm, key_hex, out)) return 0;

    int iw = 0, ih = 0;
    stbi_uc *rgb = tripi_mm_decode_rgb8_memory(raw, raw_len, &iw, &ih, err_buf, err_cap);
    if (!rgb) return -EINVAL;

    int rc = tripi_mm_encode_rgb8(mm, rgb, iw, ih, iw * 3, auto_aspect ? 0 : tw, auto_aspect ? 0 : th,
                                  out, err_buf, err_cap);
    tripi_stbi_image_free(rgb);
    if (rc == 0) mm_cache_store(mm, key_hex, out);
    return rc;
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

int tripi_mm_encode_video_bytes(TriPiMmContext *mm, const uint8_t *raw, size_t raw_len,
                                const char *codec_hint, int max_frames,
                                int target_w, int target_h, TriPiMmEncodeResult *out,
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

    /* Visual embedding cache key includes model/projector + video SHA + dims + selected PTS timestamps */
    TriPiSha256 sh;
    tripi_sha256_init(&sh);
    tripi_sha256_update(&sh, "VID|", 4);
    tripi_sha256_update(&sh, mm->info.mmproj_fp, strlen(mm->info.mmproj_fp));
    tripi_sha256_update(&sh, &tw, sizeof(tw));
    tripi_sha256_update(&sh, &th, sizeof(th));
    tripi_sha256_update(&sh, &n_want, sizeof(n_want));
    tripi_sha256_update(&sh, want_pts, (size_t)n_want * sizeof(uint64_t));
    tripi_sha256_update(&sh, raw, raw_len);
    uint8_t dig[TRIPI_SHA256_BYTES];
    char key_hex[TRIPI_SHA256_HEX];
    tripi_sha256_final(&sh, dig);
    tripi_sha256_hex(dig, key_hex);
    if (mm_cache_lookup(mm, key_hex, out)) {
        tripi_mm_video_stream_free(&vs);
        out->used_vpu = true;
        return 0;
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
    out->used_vpu   = true;
    out->vpu_ms     = pctx.vpu_ms;
    out->prep_ms    = tot_prep_ms;
    out->encode_ms  = tot_enc_ms;
    out->vpu_pixfmt = pctx.vpu_pixfmt;
    mm_cache_store(mm, key_hex, out);
    return 0;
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

static int32_t find_tok_id(const TriPiTokenizer *tok, const char *piece, int32_t hint_id) {
    if (!tok || !piece) return hint_id;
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
    return hint_id;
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

int tripi_mm_prepare_messages(TriPiMmContext *mm, const TriPiJson *jmsgs, int expected_hidden_dim,
                              TriPiMmPrepared *out, char *err_buf, size_t err_cap) {
    if (!out) return -EINVAL;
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
        for (size_t k = 0; k < jc->v.arr.len; k++) {
            const TriPiJson *it = jc->v.arr.items[k];
            if (!it || it->type != TRIPI_JSON_OBJECT) continue;
            const char *ty = tripi_json_get_str(it, "type", "");
            if (strcmp(ty, "text") == 0 || strcmp(ty, "input_text") == 0) {
                const TriPiJson *jt = tripi_json_get(it, "text");
                if (jt && jt->type == TRIPI_JSON_STRING && jt->v.str.len > 0) {
                    tripi_jb_raw(&sb, jt->v.str.s, jt->v.str.len);
                }
            } else if (is_image_item_type(ty) || is_video_item_type(ty)) {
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

                int tw = detail_target_size(mm, detail, req_w);
                int th = detail_target_size(mm, detail, req_h);
                TriPiMmEncodeResult eres;
                int erc = is_vid
                    ? tripi_mm_encode_video_bytes(mm, raw, raw_len, codec, max_frames, tw, th, &eres, err_buf, err_cap)
                    : tripi_mm_encode_image_bytes(mm, raw, raw_len, tw, th, &eres, err_buf, err_cap);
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
                int per_f = eres.n_tokens / nf;
                for (int fi = 0; fi < nf; fi++) {
                    out->item_tok_counts[item_idx][fi] = (fi == nf - 1) ? (eres.n_tokens - per_f * (nf - 1)) : per_f;
                }
                if (is_vid) out->n_video_frames += nf;
                else        out->n_images++;
                if (eres.used_vpu)  out->used_vpu      = true;
                if (eres.cache_hit) out->any_cache_hit = true;
                out->vpu_ms    += eres.vpu_ms;
                out->prep_ms   += eres.prep_ms;
                out->encode_ms += eres.encode_ms;
                tripi_mm_encode_result_free(&eres);

                tripi_jb_puts(&sb, out->markers[item_idx]);
            }
        }
        char *owned = sb.buf;
        out->owned_strings[out->n_owned_strings++] = owned;
        out->text_msgs[out->n_messages].role       = role;
        out->text_msgs[out->n_messages].content    = owned ? owned : "";
        out->n_messages++;
    }

    out->has_media    = (out->n_items > 0);
    out->vis_embeds   = vis_buf;
    out->n_vis_tokens = vis_tok_len;
    out->proj_dim     = pdim;

    if (out->has_media && vis_buf && vis_tok_len > 0) {
        TriPiSha256 sh;
        tripi_sha256_init(&sh);
        tripi_sha256_update(&sh, mm->info.mmproj_fp, strlen(mm->info.mmproj_fp));
        tripi_sha256_update(&sh, &vis_tok_len, sizeof(vis_tok_len));
        tripi_sha256_update(&sh, &pdim, sizeof(pdim));
        tripi_sha256_update(&sh, vis_buf, (size_t)vis_tok_len * (size_t)pdim * sizeof(float));
        for (int i = 0; i < out->n_items; i++) {
            tripi_sha256_update(&sh, &out->item_n_frames[i], sizeof(int));
            tripi_sha256_update(&sh, out->item_tok_counts[i], (size_t)out->item_n_frames[i] * sizeof(int));
        }
        uint8_t dig[TRIPI_SHA256_BYTES];
        char hex[TRIPI_SHA256_HEX];
        tripi_sha256_final(&sh, dig);
        tripi_sha256_hex(dig, hex);
        memcpy(out->media_digest, hex, 24u);
        out->media_digest[24] = '\0';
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
    if (!gguf || !tok || !rendered_prompt || !prep || !prep->has_media ||
        !out_ids || !out_embeds || !out_n_tokens || H <= 0) {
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

    int32_t boi_id = 0, img_id = 0, eoi_id = 0;
    tripi_mm_resolve_vision_tokens(arch, tok, &boi_id, &img_id, &eoi_id);

    int32_t *ids = NULL;
    int32_t n_ids = 0, cap_ids = 0;
    bool first_seg = true;

    /* Split rendered prompt cleanly around ordered markers, preserving exact text/media interleaving */
    const char *cur = rendered_prompt;
    const char *end = rendered_prompt + rendered_len;
    for (int i = 0; i < prep->n_items; i++) {
        const char *mk = prep->markers[i];
        size_t mkl = strlen(mk);
        const char *hit = strstr(cur, mk);
        if (!hit || hit >= end) {
            free(ids);
            set_err(err_buf, err_cap, "rendered chat prompt lost media marker %s", mk);
            return -EINVAL;
        }
        size_t seg_len = (size_t)(hit - cur);
        if (seg_len > 0 || first_seg) {
            int32_t *seg_ids = NULL;
            int32_t sn = tripi_tok_encode(tok, cur, seg_len, first_seg ? -1 : 0, true, &seg_ids);
            if (sn < 0) { free(seg_ids); free(ids); return -EINVAL; }
            int rc = ids_append(&ids, &n_ids, &cap_ids, seg_ids, sn);
            free(seg_ids);
            if (rc != 0) { free(ids); return rc; }
            first_seg = false;
        }
        for (int fi = 0; fi < prep->item_n_frames[i]; fi++) {
            int nv = prep->item_tok_counts[i][fi];
            if (ids_append(&ids, &n_ids, &cap_ids, &boi_id, 1) != 0) { free(ids); return -ENOMEM; }
            for (int v = 0; v < nv; v++) {
                if (ids_append(&ids, &n_ids, &cap_ids, &img_id, 1) != 0) { free(ids); return -ENOMEM; }
            }
            if (ids_append(&ids, &n_ids, &cap_ids, &eoi_id, 1) != 0) { free(ids); return -ENOMEM; }
        }
        cur = hit + mkl;
    }
    if (cur < end) {
        int32_t *tail_ids = NULL;
        int32_t tn = tripi_tok_encode(tok, cur, (size_t)(end - cur), first_seg ? -1 : 0, true, &tail_ids);
        if (tn < 0) { free(tail_ids); free(ids); return -EINVAL; }
        int rc = ids_append(&ids, &n_ids, &cap_ids, tail_ids, tn);
        free(tail_ids);
        if (rc != 0) { free(ids); return rc; }
    }

    /* Enforce combined text + vision context limit BEFORE embedding allocation! */
    if (n_ids <= 0 || (tmax > 0 && n_ids >= tmax)) {
        free(ids);
        set_err(err_buf, err_cap, "combined multimodal prompt length (%d tokens) exceeds tmax (%d)", n_ids, tmax);
        return -E2BIG;
    }

    const TriPiGgufTensor *emb_t = tripi_gguf_find_tensor(gguf, "token_embd.weight");
    if (!emb_t || !emb_t->ptr) {
        free(ids);
        set_err(err_buf, err_cap, "model GGUF missing token_embd.weight");
        return -EINVAL;
    }

    float *embs = (float *)aligned64_alloc((size_t)n_ids * (size_t)H * sizeof(float));
    if (!embs) { free(ids); return -ENOMEM; }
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
        free(ids);
        set_err(err_buf, err_cap, "PrismML inverse Hadamard failed (%d)", hrc);
        return hrc;
    }

    /* Splice soft visual embeddings at exact img_id slots while keeping ids[i] = img_id intact for PLE! */
    int vpos = 0;
    for (int32_t i = 0; i < n_ids; i++) {
        if (ids[i] == img_id && vpos < prep->n_vis_tokens) {
            memcpy(embs + (size_t)i * (size_t)H,
                   prep->vis_embeds + (size_t)vpos * (size_t)H,
                   (size_t)H * sizeof(float));
            vpos++;
        }
    }
    if (vpos != prep->n_vis_tokens) {
        free(embs);
        free(ids);
        set_err(err_buf, err_cap, "vision splice count mismatch (%d != %d)", vpos, prep->n_vis_tokens);
        return -EINVAL;
    }

    *out_ids      = ids;
    *out_embeds   = embs;
    *out_n_tokens = n_ids;
    return 0;
}
