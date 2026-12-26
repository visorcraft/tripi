/*
 * test_image_edits_unit.c - Standalone ASan+UBSan+LSan & TSan unit suite for
 *                           Phase 10 Task D5 (Image Conditioning, Masked
 *                           Latent Edits, Variations & Streaming Multipart).
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <math.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

#include "tripi_image_edit.h"

#ifdef TRIPI_IMAGE_EDITS_LINKED_MODULES
#include "tripi_anima_vae.h"
#include "tripi_ideogram4.h"
#include "tripi_safetensors.h"
#include "tripi_server_http.h"
#include "tripi_server_routes_imgedit.h"
#else
#include "tripi_safetensors.c"
#include "tripi_executor.c"
#include "tripi_anima_vae.c"
#include "tripi_ideogram4.c"
#include "tripi_tools.c"
#include "tripi_server_http.c"
#include "tripi_server_routes_imgedit.c"
#endif

#define CHECK(cond) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        return 1; \
    } \
} while (0)

/* ============================================================================
 * Helpers: Temp Dir Cleanup, Principals, PNG Builders & Reference Codec
 * ============================================================================ */

static void rm_rf(const char *path) {
    struct stat sb;
    if (lstat(path, &sb) != 0) return;
    if (S_ISDIR(sb.st_mode)) {
        DIR *dp = opendir(path);
        if (dp) {
            struct dirent *de;
            while ((de = readdir(dp)) != NULL) {
                if (strcmp(de->d_name, ".") == 0 || strcmp(de->d_name, "..") == 0) continue;
                char child[1024];
                int n = snprintf(child, sizeof(child), "%s/%s", path, de->d_name);
                if (n > 0 && (size_t)n < sizeof(child)) rm_rf(child);
            }
            closedir(dp);
        }
        (void)rmdir(path);
    } else {
        (void)unlink(path);
    }
}

static TriPiAuthPrincipal make_principal(const char *tenant) {
    TriPiAuthPrincipal p;
    memset(&p, 0, sizeof(p));
    p.mode = TRIPI_AUTH_MODE_SCOPED;
    p.authenticated = true;
    p.scopes = TRIPI_AUTH_SCOPE_INFERENCE;
    (void)snprintf(p.tenant_id, sizeof(p.tenant_id), "%s", tenant);
    return p;
}

static uint32_t test_crc32(const uint8_t *data, size_t len) {
    uint32_t c = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; i++) {
        c ^= (uint32_t)data[i];
        for (int b = 0; b < 8; b++) {
            c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
        }
    }
    return c ^ 0xFFFFFFFFu;
}

static uint32_t test_adler32(const uint8_t *data, size_t len) {
    uint32_t s1 = 1u, s2 = 0u;
    for (size_t i = 0; i < len; i++) {
        s1 = (s1 + data[i]) % 65521u;
        s2 = (s2 + s1) % 65521u;
    }
    return (s2 << 16) | s1;
}

static void put_be32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)((v >> 24) & 0xFFu);
    p[1] = (uint8_t)((v >> 16) & 0xFFu);
    p[2] = (uint8_t)((v >> 8) & 0xFFu);
    p[3] = (uint8_t)(v & 0xFFu);
}

/* Insert an eXIf chunk containing EXIF Orientation (1..8) right after IHDR. */
static uint8_t *png_inject_exif_orientation(const uint8_t *png, size_t png_len,
                                            uint16_t orient, bool big_endian,
                                            size_t *out_len) {
    if (!png || png_len < 33u) return NULL;
    uint8_t exif[26];
    memset(exif, 0, sizeof(exif));
    if (!big_endian) {
        exif[0] = 'I'; exif[1] = 'I';
        exif[2] = 42u; exif[3] = 0u;
        exif[4] = 8u;  exif[5] = 0u; exif[6] = 0u; exif[7] = 0u;
        exif[8] = 1u;  exif[9] = 0u; /* 1 IFD entry */
        exif[10] = 0x12u; exif[11] = 0x01u; /* Tag 0x0112 */
        exif[12] = 3u;    exif[13] = 0u;    /* SHORT */
        exif[14] = 1u;    exif[15] = 0u; exif[16] = 0u; exif[17] = 0u; /* count=1 */
        exif[18] = (uint8_t)(orient & 0xFFu);
        exif[19] = (uint8_t)(orient >> 8);
    } else {
        exif[0] = 'M'; exif[1] = 'M';
        exif[2] = 0u; exif[3] = 42u;
        exif[4] = 0u; exif[5] = 0u; exif[6] = 0u; exif[7] = 8u;
        exif[8] = 0u; exif[9] = 1u;
        exif[10] = 0x01u; exif[11] = 0x12u;
        exif[12] = 0u;    exif[13] = 3u;
        exif[14] = 0u;    exif[15] = 0u; exif[16] = 0u; exif[17] = 1u;
        exif[18] = (uint8_t)(orient >> 8);
        exif[19] = (uint8_t)(orient & 0xFFu);
    }

    size_t chunk_len = 12u + sizeof(exif);
    uint8_t *out = (uint8_t *)malloc(png_len + chunk_len);
    if (!out) return NULL;
    memcpy(out, png, 33u); /* Sig + IHDR */
    uint8_t *p = out + 33u;
    put_be32(p, (uint32_t)sizeof(exif)); p += 4u;
    uint8_t *cstart = p;
    memcpy(p, "eXIf", 4u); p += 4u;
    memcpy(p, exif, sizeof(exif)); p += sizeof(exif);
    put_be32(p, test_crc32(cstart, 4u + sizeof(exif))); p += 4u;
    memcpy(p, png + 33u, png_len - 33u);
    *out_len = png_len + chunk_len;
    return out;
}

/* Build a valid PNG using fixed Huffman (BTYPE=1) DEFLATE and PNG scanline filters 1..4
 * (exercises RFC 1951 Huffman decoding + all PNG adaptive unfilters!). */
typedef struct {
    uint8_t *buf;
    size_t   len;
    size_t   cap;
    uint32_t bitbuf;
    int      bitcnt;
} TestBitWriter;

static void bw_push_bits(TestBitWriter *bw, uint32_t val, int n) {
    bw->bitbuf |= (val << bw->bitcnt);
    bw->bitcnt += n;
    while (bw->bitcnt >= 8) {
        if (bw->len >= bw->cap) {
            bw->cap = bw->cap ? bw->cap * 2u : 256u;
            bw->buf = (uint8_t *)realloc(bw->buf, bw->cap);
        }
        bw->buf[bw->len++] = (uint8_t)(bw->bitbuf & 0xFFu);
        bw->bitbuf >>= 8;
        bw->bitcnt -= 8;
    }
}

static void bw_push_msb(TestBitWriter *bw, uint32_t code, int n) {
    for (int i = n - 1; i >= 0; i--) {
        bw_push_bits(bw, (code >> i) & 1u, 1);
    }
}

static void bw_flush(TestBitWriter *bw) {
    if (bw->bitcnt > 0) bw_push_bits(bw, 0u, 8 - bw->bitcnt);
}

static void bw_emit_fixed_lit(TestBitWriter *bw, int sym) {
    if (sym <= 143) {
        bw_push_msb(bw, (uint32_t)(0x30 + sym), 8);
    } else if (sym <= 255) {
        bw_push_msb(bw, (uint32_t)(0x190 + (sym - 144)), 9);
    } else if (sym <= 279) {
        bw_push_msb(bw, (uint32_t)(sym - 256), 7);
    } else {
        bw_push_msb(bw, (uint32_t)(0xC0 + (sym - 280)), 8);
    }
}

static uint8_t test_paeth(uint8_t a, uint8_t b, uint8_t c) {
    int p = (int)a + (int)b - (int)c;
    int pa = abs(p - (int)a), pb = abs(p - (int)b), pc = abs(p - (int)c);
    if (pa <= pb && pa <= pc) return a;
    if (pb <= pc) return b;
    return c;
}

static uint8_t *build_filtered_fixed_huff_png(const uint8_t *rgb, int w, int h, size_t *out_len) {
    size_t row_b = (size_t)w * 3u;
    size_t raw_len = (size_t)h * (1u + row_b);
    uint8_t *raw = (uint8_t *)malloc(raw_len);
    if (!raw) return NULL;

    /* Cycle through all 5 PNG filter types (0=None, 1=Sub, 2=Up, 3=Avg, 4=Paeth) */
    for (int y = 0; y < h; y++) {
        uint8_t filt = (uint8_t)(y % 5);
        uint8_t *dst = raw + (size_t)y * (1u + row_b);
        const uint8_t *cur = rgb + (size_t)y * row_b;
        const uint8_t *prv = (y > 0) ? (rgb + (size_t)(y - 1) * row_b) : NULL;
        dst[0] = filt;
        for (size_t x = 0; x < row_b; x++) {
            uint8_t a = (x >= 3u) ? cur[x - 3u] : 0u;
            uint8_t b = prv ? prv[x] : 0u;
            uint8_t c = (prv && x >= 3u) ? prv[x - 3u] : 0u;
            uint8_t pred = 0u;
            if (filt == 1u) pred = a;
            else if (filt == 2u) pred = b;
            else if (filt == 3u) pred = (uint8_t)(((unsigned)a + (unsigned)b) >> 1);
            else if (filt == 4u) pred = test_paeth(a, b, c);
            dst[1u + x] = (uint8_t)(cur[x] - pred);
        }
    }

    TestBitWriter bw;
    memset(&bw, 0, sizeof(bw));
    /* Zlib header 0x78 0x9C */
    bw_push_bits(&bw, 0x78u, 8);
    bw_push_bits(&bw, 0x9Cu, 8);
    /* Fixed Huffman block (BFINAL=1, BTYPE=01) */
    bw_push_bits(&bw, 1u, 1);
    bw_push_bits(&bw, 1u, 2);

    /* Emit literals plus a real backreference if raw has repeated bytes */
    for (size_t i = 0; i < raw_len; ) {
        if (i >= 3u && i + 3u <= raw_len &&
            raw[i] == raw[i - 3u] && raw[i + 1u] == raw[i - 2u] && raw[i + 2u] == raw[i - 1u]) {
            /* Match length 3 (sym 257), distance 3 (dist code 2, 0 extra) */
            bw_emit_fixed_lit(&bw, 257);
            bw_push_msb(&bw, 2u, 5);
            i += 3u;
        } else {
            bw_emit_fixed_lit(&bw, raw[i]);
            i++;
        }
    }
    bw_emit_fixed_lit(&bw, 256); /* EOB */
    bw_flush(&bw);

    uint32_t adler = test_adler32(raw, raw_len);
    free(raw);

    size_t zlen = bw.len + 4u;
    uint8_t *zbuf = (uint8_t *)realloc(bw.buf, zlen);
    if (!zbuf) { free(bw.buf); return NULL; }
    put_be32(zbuf + bw.len, adler);

    /* Split IDAT into TWO chunks to exercise multi-IDAT concatenation */
    size_t id1 = zlen / 2u;
    size_t id2 = zlen - id1;
    size_t total = 8u + 25u + (12u + id1) + (12u + id2) + 12u;
    uint8_t *png = (uint8_t *)malloc(total);
    if (!png) { free(zbuf); return NULL; }

    static const uint8_t sig[8] = { 137u, 80u, 78u, 71u, 13u, 10u, 26u, 10u };
    uint8_t *p = png;
    memcpy(p, sig, 8u); p += 8u;

    put_be32(p, 13u); p += 4u;
    uint8_t *cs = p;
    memcpy(p, "IHDR", 4u); p += 4u;
    put_be32(p, (uint32_t)w); p += 4u;
    put_be32(p, (uint32_t)h); p += 4u;
    *p++ = 8u; *p++ = 2u; *p++ = 0u; *p++ = 0u; *p++ = 0u;
    put_be32(p, test_crc32(cs, 17u)); p += 4u;

    put_be32(p, (uint32_t)id1); p += 4u;
    cs = p;
    memcpy(p, "IDAT", 4u); p += 4u;
    memcpy(p, zbuf, id1); p += id1;
    put_be32(p, test_crc32(cs, 4u + id1)); p += 4u;

    put_be32(p, (uint32_t)id2); p += 4u;
    cs = p;
    memcpy(p, "IDAT", 4u); p += 4u;
    memcpy(p, zbuf + id1, id2); p += id2;
    put_be32(p, test_crc32(cs, 4u + id2)); p += 4u;

    put_be32(p, 0u); p += 4u;
    memcpy(p, "IEND", 4u); p += 4u;
    put_be32(p, 0xAE426082u); p += 4u;

    free(zbuf);
    *out_len = (size_t)(p - png);
    return png;
}

/* Reference invertible block-local codec (for Anima 16-ch, scale=8):
 *   For each 8x8 tile (ly, lx), encodes the tile's 3-channel mean into channels
 *   0..2 (and deterministic tile signatures into channels 3..15) so that any
 *   piecewise-constant-per-8x8-block image round-trips with EXACT 0-error pixels
 *   purely through latent space — proving zero-mask and partial-mask latent
 *   blending math without needing pixel-space cheating! */
typedef struct {
    int   encode_calls;
    int   denoise_calls;
    int   decode_calls;
    float target_latent_val; /* Denoiser drives z toward constant target_latent_val */
    bool  use_stochastic_drift; /* Include z_curr dependence so different seeds diverge */
    int   cancel_after_steps;
    TriPiImageEditCancelToken *cancel_tok;
    bool  simulate_encode_fail;
} RefCodecCtx;

static int ref_vae_encode(const float *rgb_chw, int32_t w, int32_t h,
                          float *out_latents, int32_t lat_w, int32_t lat_h,
                          void *vctx, char *err_buf, size_t err_cap) {
    RefCodecCtx *ctx = (RefCodecCtx *)vctx;
    ctx->encode_calls++;
    if (ctx->simulate_encode_fail) {
        (void)snprintf(err_buf, err_cap, "simulated encoder failure");
        return -1;
    }
    const int32_t sc = w / lat_w;
    const size_t hw = (size_t)w * (size_t)h;
    const size_t lhw = (size_t)lat_w * (size_t)lat_h;
    memset(out_latents, 0, 16u * lhw * sizeof(float));

    for (int32_t ly = 0; ly < lat_h; ly++) {
        for (int32_t lx = 0; lx < lat_w; lx++) {
            float sum[3] = { 0.0f, 0.0f, 0.0f };
            for (int32_t dy = 0; dy < sc; dy++) {
                for (int32_t dx = 0; dx < sc; dx++) {
                    size_t pi = (size_t)(ly * sc + dy) * (size_t)w + (size_t)(lx * sc + dx);
                    sum[0] += rgb_chw[0u * hw + pi];
                    sum[1] += rgb_chw[1u * hw + pi];
                    sum[2] += rgb_chw[2u * hw + pi];
                }
            }
            float inv = 1.0f / (float)(sc * sc);
            size_t li = (size_t)ly * (size_t)lat_w + (size_t)lx;
            out_latents[0u * lhw + li] = sum[0] * inv;
            out_latents[1u * lhw + li] = sum[1] * inv;
            out_latents[2u * lhw + li] = sum[2] * inv;
            for (int c = 3; c < 16; c++) {
                out_latents[(size_t)c * lhw + li] = 0.05f * (float)(c - 3) * (sum[c % 3] * inv);
            }
        }
    }
    return 0;
}

static int ref_denoise_step(const float *z_curr, int32_t channels, int32_t lat_h, int32_t lat_w,
                            float sigma, int32_t step_idx, int32_t total_steps,
                            const char *prompt,
                            float *out_pred, void *vctx, char *err_buf, size_t err_cap) {
    (void)step_idx; (void)total_steps; (void)err_buf; (void)err_cap;
    RefCodecCtx *ctx = (RefCodecCtx *)vctx;
    ctx->denoise_calls++;

    size_t n = (size_t)channels * (size_t)lat_h * (size_t)lat_w;
    float p_bias = (prompt && prompt[0]) ? ((float)((unsigned char)prompt[0] % 13) * 0.01f) : 0.0f;
    float tgt = ctx->target_latent_val + p_bias;

    /* For Rectified Flow: z_t = (1-sigma)*x0 + sigma*eps, v = eps - x0 = (z_t - x0)/sigma.
     * Choosing v = (z_curr - tgt) / max(sigma, 0.05) drives masked regions cleanly
     * toward tgt while depending on z_curr (so different seeds produce distinct paths
     * when use_stochastic_drift is enabled). */
    float denom = (sigma > 0.05f) ? sigma : 0.05f;
    for (size_t i = 0; i < n; i++) {
        if (ctx->use_stochastic_drift) {
            /* Moderate velocity pulling partially toward target while retaining seed texture */
            out_pred[i] = 0.65f * (z_curr[i] - tgt);
        } else {
            /* Exact analytical rectified-flow velocity toward tgt */
            out_pred[i] = (z_curr[i] - tgt) / denom;
        }
    }

    if (ctx->cancel_tok && ctx->cancel_after_steps > 0 &&
        ctx->denoise_calls >= ctx->cancel_after_steps) {
        tripi_image_cancel_signal(ctx->cancel_tok);
    }
    return 0;
}

static int ref_vae_decode(const float *latents, int32_t lat_w, int32_t lat_h,
                          float *out_rgb_chw, int32_t w, int32_t h,
                          void *vctx, char *err_buf, size_t err_cap) {
    (void)err_buf; (void)err_cap;
    RefCodecCtx *ctx = (RefCodecCtx *)vctx;
    ctx->decode_calls++;
    const int32_t sc = w / lat_w;
    const size_t hw = (size_t)w * (size_t)h;
    const size_t lhw = (size_t)lat_w * (size_t)lat_h;

    for (int32_t ly = 0; ly < lat_h; ly++) {
        for (int32_t lx = 0; lx < lat_w; lx++) {
            size_t li = (size_t)ly * (size_t)lat_w + (size_t)lx;
            float r = latents[0u * lhw + li];
            float g = latents[1u * lhw + li];
            float b = latents[2u * lhw + li];
            for (int32_t dy = 0; dy < sc; dy++) {
                for (int32_t dx = 0; dx < sc; dx++) {
                    size_t pi = (size_t)(ly * sc + dy) * (size_t)w + (size_t)(lx * sc + dx);
                    out_rgb_chw[0u * hw + pi] = r;
                    out_rgb_chw[1u * hw + pi] = g;
                    out_rgb_chw[2u * hw + pi] = b;
                }
            }
        }
    }
    return 0;
}

static TriPiImageEditBackend make_ref_anima_backend(RefCodecCtx *ctx, bool encoder_ready) {
    TriPiImageEditBackend b;
    memset(&b, 0, sizeof(b));
    b.family            = TRIPI_IMG_FAMILY_ANIMA;
    b.mode              = TRIPI_IMG_EDIT_MODE_MASKED_LATENT_BLEND;
    b.encoder_ready     = encoder_ready;
    b.latent_channels   = 16;
    b.vae_spatial_scale = 8;
    b.use_latent_norm   = true;
    tripi_image_latent_norm_wan21(&b.latent_norm);
    b.vae_encode        = ref_vae_encode;
    b.denoise_step      = ref_denoise_step;
    b.vae_decode        = ref_vae_decode;
    b.ctx               = ctx;
    return b;
}

/* Build a multipart/form-data wire buffer dynamically. */
typedef struct {
    uint8_t *buf;
    size_t   len;
    size_t   cap;
} DynBuf;

static int db_append(DynBuf *db, const void *data, size_t n) {
    if (n == 0u) return 0;
    if (db->len + n + 1u > db->cap) {
        size_t nc = db->cap ? db->cap * 2u : 1024u;
        while (nc < db->len + n + 1u) nc *= 2u;
        uint8_t *nb = (uint8_t *)realloc(db->buf, nc);
        if (!nb) return -1;
        db->buf = nb;
        db->cap = nc;
    }
    memcpy(db->buf + db->len, data, n);
    db->len += n;
    db->buf[db->len] = '\0';
    return 0;
}

static int db_puts(DynBuf *db, const char *s) {
    return db_append(db, s, strlen(s));
}

static int mp_add_field(DynBuf *db, const char *boundary, const char *name, const char *val) {
    if (db_puts(db, "--") != 0 || db_puts(db, boundary) != 0 || db_puts(db, "\r\n") != 0) return -1;
    if (db_puts(db, "Content-Disposition: form-data; name=\"") != 0 ||
        db_puts(db, name) != 0 || db_puts(db, "\"\r\n\r\n") != 0) return -1;
    if (db_puts(db, val) != 0 || db_puts(db, "\r\n") != 0) return -1;
    return 0;
}

static int mp_add_file(DynBuf *db, const char *boundary, const char *name,
                       const char *filename, const char *ct,
                       const uint8_t *bytes, size_t len) {
    if (db_puts(db, "--") != 0 || db_puts(db, boundary) != 0 || db_puts(db, "\r\n") != 0) return -1;
    if (db_puts(db, "Content-Disposition: form-data; name=\"") != 0 || db_puts(db, name) != 0) return -1;
    if (filename) {
        if (db_puts(db, "\"; filename=\"") != 0 || db_puts(db, filename) != 0) return -1;
    }
    if (db_puts(db, "\"\r\n") != 0) return -1;
    if (ct) {
        if (db_puts(db, "Content-Type: ") != 0 || db_puts(db, ct) != 0 || db_puts(db, "\r\n") != 0) return -1;
    }
    if (db_puts(db, "\r\n") != 0) return -1;
    if (db_append(db, bytes, len) != 0 || db_puts(db, "\r\n") != 0) return -1;
    return 0;
}

static int mp_close(DynBuf *db, const char *boundary) {
    return (db_puts(db, "--") == 0 && db_puts(db, boundary) == 0 && db_puts(db, "--\r\n") == 0) ? 0 : -1;
}

/* Build a 32x32 checkerboard-per-8x8-tile RGB PNG (each 8x8 tile has uniform distinct color). */
static int make_tile_rgb_png(int w, int h, uint8_t **out_png, size_t *out_len, uint8_t **out_rgb) {
    uint8_t *rgb = (uint8_t *)malloc((size_t)w * (size_t)h * 3u);
    if (!rgb) return -1;
    for (int y = 0; y < h; y++) {
        for (int x = 0; x < w; x++) {
            int tx = x / 8;
            int ty = y / 8;
            size_t idx = ((size_t)y * (size_t)w + (size_t)x) * 3u;
            rgb[idx + 0u] = (uint8_t)(40 + ((tx * 53 + ty * 29) % 180));
            rgb[idx + 1u] = (uint8_t)(30 + ((tx * 37 + ty * 71) % 190));
            rgb[idx + 2u] = (uint8_t)(50 + ((tx * 83 + ty * 19) % 170));
        }
    }
    int rc = tripi_png_encode_mem(rgb, w, h, 3, out_png, out_len);
    if (rc != 0) { free(rgb); return -1; }
    if (out_rgb) *out_rgb = rgb;
    else free(rgb);
    return 0;
}

/* ============================================================================
 * Test 1: Capability Matrix, Mode Distinction & Wan 2.1 Encoder Tensor Probe
 * ============================================================================ */

static bool mock_has_tensor_decoder_only(const char *name, void *ctx) {
    (void)ctx;
    return (strncmp(name, "decoder.", 8) == 0 || strncmp(name, "post_quant_conv.", 16) == 0);
}

static bool mock_has_tensor_partial_enc(const char *name, void *ctx) {
    (void)ctx;
    if (strcmp(name, "quant_conv.bias") == 0) return false;
    return true;
}

static bool mock_has_tensor_full_enc(const char *name, void *ctx) {
    (void)name; (void)ctx;
    return true;
}

static int test_capability_matrix_and_encoder_probe(void) {
    char err[256] = {0};
    TriPiImageFamilyCaps caps;

    CHECK(tripi_image_edit_family_from_name("anima") == TRIPI_IMG_FAMILY_ANIMA);
    CHECK(tripi_image_edit_family_from_name("Anima-Gem-2.9B") == TRIPI_IMG_FAMILY_ANIMA);
    CHECK(tripi_image_edit_family_from_name("ideogram4") == TRIPI_IMG_FAMILY_IDEOGRAM4);
    CHECK(tripi_image_edit_family_from_name("qwen") == TRIPI_IMG_FAMILY_TEXT_LLM);
    CHECK(tripi_image_edit_family_from_name("does-not-exist") == TRIPI_IMG_FAMILY_UNKNOWN);

    /* Anima explicitly advertises MASKED_LATENT_BLEND, NOT trained inpainting */
    CHECK(tripi_image_edit_family_caps(TRIPI_IMG_FAMILY_ANIMA, &caps) == TRIPI_IMGEDIT_OK);
    CHECK(caps.edit_mode == TRIPI_IMG_EDIT_MODE_MASKED_LATENT_BLEND);
    CHECK(caps.is_trained_inpaint == false);
    CHECK(caps.supports_edits == true);
    CHECK(caps.supports_variations == true);
    CHECK(caps.requires_vae_encoder == true);
    CHECK(caps.latent_channels == 16);
    CHECK(caps.vae_spatial_scale == 8);
    CHECK(caps.pixel_align_stride == 16);

    /* Ideogram 4 advertises MASKED_LATENT_BLEND (32-ch FLUX.2 VAE, NOT trained inpainting) */
    CHECK(tripi_image_edit_family_caps(TRIPI_IMG_FAMILY_IDEOGRAM4, &caps) == TRIPI_IMGEDIT_OK);
    CHECK(caps.edit_mode == TRIPI_IMG_EDIT_MODE_MASKED_LATENT_BLEND);
    CHECK(caps.is_trained_inpaint == false);
    CHECK(caps.supports_edits == true);
    CHECK(caps.supports_variations == true);
    CHECK(caps.requires_vae_encoder == true);
    CHECK(caps.latent_channels == 32);
    CHECK(caps.vae_spatial_scale == 8);
    CHECK(caps.pixel_align_stride == 16);

    /* Non-image families fail closed as UNSUPPORTED */
    TriPiImageFamily unsupported[] = {
        TRIPI_IMG_FAMILY_TEXT_LLM,
        TRIPI_IMG_FAMILY_VISION_VLM,
        TRIPI_IMG_FAMILY_DETECTOR,
        TRIPI_IMG_FAMILY_UNKNOWN
    };
    for (size_t i = 0; i < sizeof(unsupported) / sizeof(unsupported[0]); i++) {
        CHECK(tripi_image_edit_family_caps(unsupported[i], &caps) == TRIPI_IMGEDIT_OK);
        CHECK(caps.edit_mode == TRIPI_IMG_EDIT_MODE_UNSUPPORTED);
        CHECK(caps.supports_edits == false);
        CHECK(caps.supports_variations == false);
        CHECK(tripi_image_edit_check_capability(unsupported[i], TRIPI_IMG_OP_EDIT,
                                                TRIPI_IMG_EDIT_MODE_UNSUPPORTED,
                                                true, 16, 8, err, sizeof(err))
              == TRIPI_IMGEDIT_ERR_UNSUPPORTED_FAMILY);
        CHECK(tripi_image_edit_check_capability(unsupported[i], TRIPI_IMG_OP_VARIATION,
                                                TRIPI_IMG_EDIT_MODE_UNSUPPORTED,
                                                true, 16, 8, err, sizeof(err))
              == TRIPI_IMGEDIT_ERR_UNSUPPORTED_FAMILY);
    }

    /* Requesting TRAINED_INPAINT on Anima or Ideogram 4 must fail closed explicitly */
    CHECK(tripi_image_edit_check_capability(TRIPI_IMG_FAMILY_ANIMA, TRIPI_IMG_OP_EDIT,
                                            TRIPI_IMG_EDIT_MODE_TRAINED_INPAINT,
                                            true, 16, 8, err, sizeof(err))
          == TRIPI_IMGEDIT_ERR_UNSUPPORTED_MODE);
    CHECK(strstr(err, "masked_latent_blend") != NULL);
    CHECK(strstr(err, "trained_inpaint") != NULL);
    CHECK(tripi_image_edit_check_capability(TRIPI_IMG_FAMILY_IDEOGRAM4, TRIPI_IMG_OP_EDIT,
                                            TRIPI_IMG_EDIT_MODE_TRAINED_INPAINT,
                                            true, 32, 8, err, sizeof(err))
          == TRIPI_IMGEDIT_ERR_UNSUPPORTED_MODE);

    /* Missing or mismatched VAE encoder fails closed with HTTP 501 */
    CHECK(tripi_image_edit_check_capability(TRIPI_IMG_FAMILY_ANIMA, TRIPI_IMG_OP_EDIT,
                                            TRIPI_IMG_EDIT_MODE_MASKED_LATENT_BLEND,
                                            false, 16, 8, err, sizeof(err))
          == TRIPI_IMGEDIT_ERR_MISSING_ENCODER);
    CHECK(tripi_image_edit_error_http_status(TRIPI_IMGEDIT_ERR_MISSING_ENCODER) == 501);
    CHECK(tripi_image_edit_check_capability(TRIPI_IMG_FAMILY_ANIMA, TRIPI_IMG_OP_VARIATION,
                                            TRIPI_IMG_EDIT_MODE_UNSUPPORTED,
                                            true, 32, 8, err, sizeof(err))
          == TRIPI_IMGEDIT_ERR_MISSING_ENCODER);
    CHECK(tripi_image_edit_check_capability(TRIPI_IMG_FAMILY_IDEOGRAM4, TRIPI_IMG_OP_EDIT,
                                            TRIPI_IMG_EDIT_MODE_MASKED_LATENT_BLEND,
                                            false, 32, 8, err, sizeof(err))
          == TRIPI_IMGEDIT_ERR_MISSING_ENCODER);
    CHECK(tripi_image_edit_check_capability(TRIPI_IMG_FAMILY_IDEOGRAM4, TRIPI_IMG_OP_VARIATION,
                                            TRIPI_IMG_EDIT_MODE_UNSUPPORTED,
                                            true, 16, 8, err, sizeof(err))
          == TRIPI_IMGEDIT_ERR_MISSING_ENCODER);

    /* Valid Anima (16-ch) and Ideogram 4 (32-ch) ready encoders pass */
    CHECK(tripi_image_edit_check_capability(TRIPI_IMG_FAMILY_ANIMA, TRIPI_IMG_OP_EDIT,
                                            TRIPI_IMG_EDIT_MODE_MASKED_LATENT_BLEND,
                                            true, 16, 8, err, sizeof(err))
          == TRIPI_IMGEDIT_OK);
    CHECK(tripi_image_edit_check_capability(TRIPI_IMG_FAMILY_IDEOGRAM4, TRIPI_IMG_OP_EDIT,
                                            TRIPI_IMG_EDIT_MODE_MASKED_LATENT_BLEND,
                                            true, 32, 8, err, sizeof(err))
          == TRIPI_IMGEDIT_OK);

    /* Wan 2.1 & FLUX.2 encoder tensor verification */
    char missing[128] = {0};
    CHECK(tripi_image_edit_verify_wan_encoder_tensors(mock_has_tensor_decoder_only, NULL,
                                                      missing, sizeof(missing), err, sizeof(err))
          == TRIPI_IMGEDIT_ERR_MISSING_ENCODER);
    CHECK(strcmp(missing, "encoder.conv_in.weight") == 0);

    CHECK(tripi_image_edit_verify_wan_encoder_tensors(mock_has_tensor_partial_enc, NULL,
                                                      missing, sizeof(missing), err, sizeof(err))
          == TRIPI_IMGEDIT_ERR_MISSING_ENCODER);
    CHECK(strcmp(missing, "quant_conv.bias") == 0);

    CHECK(tripi_image_edit_verify_flux2_encoder_tensors(mock_has_tensor_decoder_only, NULL,
                                                        missing, sizeof(missing), err, sizeof(err))
          == TRIPI_IMGEDIT_ERR_MISSING_ENCODER);
    CHECK(strcmp(missing, "encoder.conv_in.weight") == 0);

    CHECK(tripi_image_edit_verify_flux2_encoder_tensors(mock_has_tensor_full_enc, NULL,
                                                        missing, sizeof(missing), err, sizeof(err))
          == TRIPI_IMGEDIT_OK);

    CHECK(tripi_image_edit_verify_wan_encoder_tensors(mock_has_tensor_full_enc, NULL,
                                                      missing, sizeof(missing), err, sizeof(err))
          == TRIPI_IMGEDIT_OK);
    return 0;
}

/* ============================================================================
 * Test 2: PNG Decoder (Stored, Fixed Huffman, Filters 0..4, CRC/Adler, Bombs)
 *         and EXIF Orientation Normalization (1..8)
 * ============================================================================ */

static int test_png_decode_and_orientation(void) {
    char err[256] = {0};
    TriPiImageEditLimits lim;
    tripi_image_edit_limits_default(&lim);

    /* 1. Round-trip stored DEFLATE PNGs (Gray, RGB, RGBA) */
    uint8_t rgba_src[16 * 12 * 4];
    for (int i = 0; i < 16 * 12; i++) {
        rgba_src[i * 4 + 0] = (uint8_t)((i * 7) & 0xFF);
        rgba_src[i * 4 + 1] = (uint8_t)((i * 13 + 5) & 0xFF);
        rgba_src[i * 4 + 2] = (uint8_t)((i * 29 + 11) & 0xFF);
        rgba_src[i * 4 + 3] = (uint8_t)((i * 17) & 0xFF);
    }
    uint8_t *png = NULL;
    size_t png_len = 0;
    CHECK(tripi_png_encode_mem(rgba_src, 16, 12, 4, &png, &png_len) == 0);

    TriPiImageBuf decoded;
    CHECK(tripi_image_decode_png(png, png_len, &lim, &decoded, err, sizeof(err)) == TRIPI_IMGEDIT_OK);
    CHECK(decoded.width == 16 && decoded.height == 12);
    CHECK(decoded.source_channels == 4 && decoded.has_alpha == true);
    CHECK(decoded.orientation == TRIPI_IMG_ORIENT_NORMAL);
    CHECK(memcmp(decoded.rgba, rgba_src, sizeof(rgba_src)) == 0);
    tripi_image_buf_free(&decoded);

    /* 2. Fixed Huffman DEFLATE + multi-IDAT + PNG scanline filters 0..4 */
    uint8_t rgb_grad[20 * 15 * 3];
    for (int y = 0; y < 15; y++) {
        for (int x = 0; x < 20; x++) {
            size_t idx = ((size_t)y * 20u + (size_t)x) * 3u;
            rgb_grad[idx + 0] = (uint8_t)(x * 11 + y * 5);
            rgb_grad[idx + 1] = (uint8_t)(y * 15);
            rgb_grad[idx + 2] = (uint8_t)((x < 10) ? 77 : (x * 9 + y * 7));
        }
    }
    size_t fh_len = 0;
    uint8_t *fh_png = build_filtered_fixed_huff_png(rgb_grad, 20, 15, &fh_len);
    CHECK(fh_png != NULL);
    CHECK(tripi_image_decode_png(fh_png, fh_len, &lim, &decoded, err, sizeof(err)) == TRIPI_IMGEDIT_OK);
    CHECK(decoded.width == 20 && decoded.height == 15 && !decoded.has_alpha);
    for (int i = 0; i < 20 * 15; i++) {
        CHECK(decoded.rgba[i * 4 + 0] == rgb_grad[i * 3 + 0]);
        CHECK(decoded.rgba[i * 4 + 1] == rgb_grad[i * 3 + 1]);
        CHECK(decoded.rgba[i * 4 + 2] == rgb_grad[i * 3 + 2]);
        CHECK(decoded.rgba[i * 4 + 3] == 255u);
    }
    tripi_image_buf_free(&decoded);
    free(fh_png);

    /* 3. Corrupt CRC-32 & decompression-bomb IHDR rejections */
    uint8_t *bad_crc = (uint8_t *)malloc(png_len);
    CHECK(bad_crc != NULL);
    memcpy(bad_crc, png, png_len);
    bad_crc[20] ^= 0x01u; /* Corrupt IHDR payload without updating CRC */
    CHECK(tripi_image_decode_png(bad_crc, png_len, &lim, &decoded, err, sizeof(err))
          == TRIPI_IMGEDIT_ERR_INVALID_IMAGE);
    free(bad_crc);

    /* Decompression bomb: valid IHDR claiming 8192x8192 rejected BEFORE allocation */
    uint8_t bomb[45];
    memset(bomb, 0, sizeof(bomb));
    static const uint8_t sig[8] = { 137u, 80u, 78u, 71u, 13u, 10u, 26u, 10u };
    memcpy(bomb, sig, 8u);
    put_be32(bomb + 8u, 13u);
    memcpy(bomb + 12u, "IHDR", 4u);
    put_be32(bomb + 16u, 8192u);
    put_be32(bomb + 20u, 8192u);
    bomb[24] = 8u; bomb[25] = 6u;
    put_be32(bomb + 29u, test_crc32(bomb + 12u, 17u));
    CHECK(tripi_image_decode_png(bomb, sizeof(bomb), &lim, &decoded, err, sizeof(err))
          == TRIPI_IMGEDIT_ERR_DIM_LIMIT);

    /* 4. EXIF Orientation chunk parsing (LE + BE) & normalization for all 8 orientations */
    /* Create a 4x2 asymmetric image with distinct corners:
     *   TL(0,0)=R=10, TR(3,0)=R=20, BL(0,1)=R=30, BR(3,1)=R=40 */
    uint8_t asym[4 * 2 * 3];
    memset(asym, 0, sizeof(asym));
    asym[(0 * 4 + 0) * 3] = 10u; /* TL */
    asym[(0 * 4 + 3) * 3] = 20u; /* TR */
    asym[(1 * 4 + 0) * 3] = 30u; /* BL */
    asym[(1 * 4 + 3) * 3] = 40u; /* BR */
    uint8_t *apng = NULL;
    size_t apng_len = 0;
    CHECK(tripi_png_encode_mem(asym, 4, 2, 3, &apng, &apng_len) == 0);

    for (uint16_t orient = 1; orient <= 8; orient++) {
        size_t e_len = 0;
        uint8_t *epng = png_inject_exif_orientation(apng, apng_len, orient, (orient % 2) == 0, &e_len);
        CHECK(epng != NULL);

        TriPiImageBuf raw_b, norm_b;
        CHECK(tripi_image_decode_png(epng, e_len, &lim, &raw_b, err, sizeof(err)) == TRIPI_IMGEDIT_OK);
        CHECK((uint16_t)raw_b.orientation == orient);
        CHECK(tripi_image_normalize_orientation(&raw_b, &norm_b, err, sizeof(err)) == TRIPI_IMGEDIT_OK);
        CHECK(norm_b.orientation == TRIPI_IMG_ORIENT_NORMAL);

        if (orient <= 4) {
            CHECK(norm_b.width == 4 && norm_b.height == 2);
        } else {
            CHECK(norm_b.width == 2 && norm_b.height == 4);
        }

        /* Verify exact corner transforms for orientations 6 (90 CW) and 8 (270 CW) */
        if (orient == 6) {
            /* Raw BL(0,1)=30 -> Upright TL(0,0); Raw TL(0,0)=10 -> Upright TR(1,0) */
            CHECK(norm_b.rgba[(0 * 2 + 0) * 4] == 30u);
            CHECK(norm_b.rgba[(0 * 2 + 1) * 4] == 10u);
            CHECK(norm_b.rgba[(3 * 2 + 0) * 4] == 40u);
            CHECK(norm_b.rgba[(3 * 2 + 1) * 4] == 20u);
        } else if (orient == 8) {
            /* Raw TR(3,0)=20 -> Upright TL(0,0); Raw BR(3,1)=40 -> Upright TR(1,0) */
            CHECK(norm_b.rgba[(0 * 2 + 0) * 4] == 20u);
            CHECK(norm_b.rgba[(0 * 2 + 1) * 4] == 40u);
            CHECK(norm_b.rgba[(3 * 2 + 0) * 4] == 10u);
            CHECK(norm_b.rgba[(3 * 2 + 1) * 4] == 30u);
        } else if (orient == 3) {
            CHECK(norm_b.rgba[(0 * 4 + 0) * 4] == 40u);
            CHECK(norm_b.rgba[(1 * 4 + 3) * 4] == 10u);
        }

        tripi_image_buf_free(&raw_b);
        tripi_image_buf_free(&norm_b);
        free(epng);
    }

    free(apng);
    free(png);
    return 0;
}

/* ============================================================================
 * Test 3: Alignment Geometry & Mask Extraction (Alpha/Luminance, Zero/Full/Partial)
 * ============================================================================ */

static int test_alignment_and_mask_extraction(void) {
    char err[256] = {0};
    TriPiImageAlignGeometry g;

    /* 1. Identity when already aligned to stride 16 */
    CHECK(tripi_image_compute_alignment(64, 48, 0, 0, 16, 8, 16, 2048,
                                        2048ULL * 2048ULL, TRIPI_IMG_FIT_CONTAIN_PAD,
                                        &g, err, sizeof(err)) == TRIPI_IMGEDIT_OK);
    CHECK(g.is_identity == true);
    CHECK(g.aligned_w == 64 && g.aligned_h == 48 && g.lat_w == 8 && g.lat_h == 6);

    /* 2. Non-multiple auto-align preserves 1:1 pixels with centered pad */
    CHECK(tripi_image_compute_alignment(50, 30, 0, 0, 16, 8, 16, 2048,
                                        2048ULL * 2048ULL, TRIPI_IMG_FIT_CONTAIN_PAD,
                                        &g, err, sizeof(err)) == TRIPI_IMGEDIT_OK);
    CHECK(!g.is_identity);
    CHECK(g.aligned_w == 64 && g.aligned_h == 32);
    CHECK(g.content_w == 50 && g.content_h == 30 && g.content_x == 7 && g.content_y == 1);

    /* 3. Explicit 64x64 on 2:1 source preserves 2:1 aspect under CONTAIN_PAD */
    CHECK(tripi_image_compute_alignment(100, 50, 64, 64, 16, 8, 16, 2048,
                                        2048ULL * 2048ULL, TRIPI_IMG_FIT_CONTAIN_PAD,
                                        &g, err, sizeof(err)) == TRIPI_IMGEDIT_OK);
    CHECK(g.aligned_w == 64 && g.aligned_h == 64);
    CHECK(g.content_w == 64 && g.content_h == 32 && g.content_x == 0 && g.content_y == 16);

    /* 4. COVER_CROP center-crops 100x50 -> 50x50 for 64x64 */
    CHECK(tripi_image_compute_alignment(100, 50, 64, 64, 16, 8, 16, 2048,
                                        2048ULL * 2048ULL, TRIPI_IMG_FIT_COVER_CROP,
                                        &g, err, sizeof(err)) == TRIPI_IMGEDIT_OK);
    CHECK(g.crop_w == 50 && g.crop_h == 50 && g.crop_x == 25 && g.crop_y == 0);

    /* 5. Mask extraction: RGBA alpha (transparent=replace=1, opaque=preserve=0) */
    TriPiImageEditLimits lim;
    tripi_image_edit_limits_default(&lim);
    CHECK(tripi_image_compute_alignment(32, 32, 32, 32, 16, 8, 16, 2048,
                                        2048ULL * 2048ULL, TRIPI_IMG_FIT_CONTAIN_PAD,
                                        &g, err, sizeof(err)) == TRIPI_IMGEDIT_OK);

    /* Zero mask: all opaque (A=255), even with white RGB=255 -> MUST be ZERO mask! */
    uint8_t rgba_zero[32 * 32 * 4];
    memset(rgba_zero, 255, sizeof(rgba_zero));
    TriPiImageBuf mb;
    TriPiImageMask mask;
    CHECK(tripi_image_buf_from_raw(rgba_zero, 32, 32, 4, TRIPI_IMG_ORIENT_NORMAL, &lim,
                                   &mb, err, sizeof(err)) == TRIPI_IMGEDIT_OK);
    CHECK(tripi_image_prepare_mask(&mb, &g, TRIPI_IMG_MASK_AUTO, 0.0f, &mask, err, sizeof(err))
          == TRIPI_IMGEDIT_OK);
    CHECK(mask.stats.mask_class == TRIPI_IMG_MASK_CLASS_ZERO);
    CHECK(mask.stats.zero_cells == 16u && mask.stats.full_cells == 0u);
    tripi_image_mask_free(&mask);
    tripi_image_buf_free(&mb);

    /* Full mask: all transparent (A=0) -> MUST be FULL mask! */
    uint8_t rgba_full[32 * 32 * 4];
    memset(rgba_full, 0, sizeof(rgba_full));
    CHECK(tripi_image_buf_from_raw(rgba_full, 32, 32, 4, TRIPI_IMG_ORIENT_NORMAL, &lim,
                                   &mb, err, sizeof(err)) == TRIPI_IMGEDIT_OK);
    CHECK(tripi_image_prepare_mask(&mb, &g, TRIPI_IMG_MASK_ALPHA, 0.0f, &mask, err, sizeof(err))
          == TRIPI_IMGEDIT_OK);
    CHECK(mask.stats.mask_class == TRIPI_IMG_MASK_CLASS_FULL);
    CHECK(mask.stats.full_cells == 16u && mask.stats.zero_cells == 0u);
    tripi_image_mask_free(&mask);
    tripi_image_buf_free(&mb);

    /* Luminance partial mask (1-ch gray: left half black=0, right half white=255) */
    uint8_t gray_part[32 * 32];
    for (int y = 0; y < 32; y++) {
        for (int x = 0; x < 32; x++) {
            gray_part[y * 32 + x] = (x >= 16) ? 255u : 0u;
        }
    }
    CHECK(tripi_image_buf_from_raw(gray_part, 32, 32, 1, TRIPI_IMG_ORIENT_NORMAL, &lim,
                                   &mb, err, sizeof(err)) == TRIPI_IMGEDIT_OK);
    /* Strict alpha mode MUST reject 1-ch grayscale mask */
    CHECK(tripi_image_prepare_mask(&mb, &g, TRIPI_IMG_MASK_ALPHA, 0.0f, &mask, err, sizeof(err))
          == TRIPI_IMGEDIT_ERR_MASK_MISMATCH);
    /* Auto/Luminance extracts exact left=0.0, right=1.0 latent cells */
    CHECK(tripi_image_prepare_mask(&mb, &g, TRIPI_IMG_MASK_AUTO, 0.0f, &mask, err, sizeof(err))
          == TRIPI_IMGEDIT_OK);
    CHECK(mask.stats.mask_class == TRIPI_IMG_MASK_CLASS_PARTIAL);
    CHECK(mask.stats.zero_cells == 8u && mask.stats.full_cells == 8u && mask.stats.partial_cells == 0u);
    for (int ly = 0; ly < 4; ly++) {
        for (int lx = 0; lx < 4; lx++) {
            float expected = (lx >= 2) ? 1.0f : 0.0f;
            CHECK(mask.latent_mask[ly * 4 + lx] == expected);
        }
    }
    tripi_image_mask_free(&mask);
    tripi_image_buf_free(&mb);

    /* Dimension mismatch rejected */
    uint8_t small_mask[16 * 32 * 4];
    memset(small_mask, 0, sizeof(small_mask));
    CHECK(tripi_image_buf_from_raw(small_mask, 16, 32, 4, TRIPI_IMG_ORIENT_NORMAL, &lim,
                                   &mb, err, sizeof(err)) == TRIPI_IMGEDIT_OK);
    CHECK(tripi_image_prepare_mask(&mb, &g, TRIPI_IMG_MASK_AUTO, 0.0f, &mask, err, sizeof(err))
          == TRIPI_IMGEDIT_ERR_MASK_MISMATCH);
    tripi_image_buf_free(&mb);
    return 0;
}

/* ============================================================================
 * Test 4: Latent Scaling, Seeded Noise, Schedules (FlowMatch & DDIM) & Blending
 * ============================================================================ */

static int test_latent_math_schedules_and_blending(void) {
    char err[256] = {0};

    /* 1. Wan 2.1 latent normalize <-> denormalize exact round-trip */
    TriPiImageLatentNorm wn;
    tripi_image_latent_norm_wan21(&wn);
    float raw[16 * 4 * 4], norm[16 * 4 * 4], back[16 * 4 * 4];
    for (size_t i = 0; i < 256u; i++) raw[i] = -3.0f + 0.025f * (float)i;
    CHECK(tripi_image_latent_normalize(raw, norm, 16, 4, 4, &wn) == TRIPI_IMGEDIT_OK);
    CHECK(tripi_image_latent_denormalize(norm, back, 16, 4, 4, &wn) == TRIPI_IMGEDIT_OK);
    for (size_t i = 0; i < 256u; i++) {
        CHECK(fabsf(back[i] - raw[i]) < 1e-5f);
    }

    /* 2. Deterministic SplitMix64 + Box-Muller RNG */
    float n1[4096], n2[4096], n3[4096];
    TriPiImageEditSeed s1, s2, s3;
    tripi_image_seed_init(&s1, 987654321ULL);
    tripi_image_seed_init(&s2, 987654321ULL);
    tripi_image_seed_init(&s3, 987654322ULL);
    tripi_image_seed_fill_randn(&s1, n1, 4096u);
    tripi_image_seed_fill_randn(&s2, n2, 4096u);
    tripi_image_seed_fill_randn(&s3, n3, 4096u);
    CHECK(memcmp(n1, n2, sizeof(n1)) == 0);
    CHECK(memcmp(n1, n3, sizeof(n1)) != 0);
    double sum = 0.0, sum2 = 0.0;
    for (size_t i = 0; i < 4096u; i++) {
        CHECK(isfinite(n1[i]));
        sum += (double)n1[i];
        sum2 += (double)n1[i] * (double)n1[i];
    }
    double mean = sum / 4096.0;
    double var  = sum2 / 4096.0 - mean * mean;
    CHECK(fabs(mean) < 0.08 && fabs(var - 1.0) < 0.12);

    /* 3. Rectified Flow & DDIM strength-to-timestep schedules */
    TriPiImageSchedule rf_full, rf_half, ddim;
    CHECK(tripi_image_schedule_build(TRIPI_IMG_SCHEDULE_RECTIFIED_FLOW, 20, 0.0f, 3.0f,
                                     &rf_full, err, sizeof(err)) == TRIPI_IMGEDIT_ERR_INVALID_ARG);
    CHECK(tripi_image_schedule_build(TRIPI_IMG_SCHEDULE_RECTIFIED_FLOW, 20, 1.1f, 3.0f,
                                     &rf_full, err, sizeof(err)) == TRIPI_IMGEDIT_ERR_INVALID_ARG);
    CHECK(tripi_image_schedule_build(TRIPI_IMG_SCHEDULE_RECTIFIED_FLOW, 20, NAN, 3.0f,
                                     &rf_full, err, sizeof(err)) == TRIPI_IMGEDIT_ERR_INVALID_ARG);

    CHECK(tripi_image_schedule_build(TRIPI_IMG_SCHEDULE_RECTIFIED_FLOW, 20, 1.0f, 3.0f,
                                     &rf_full, err, sizeof(err)) == TRIPI_IMGEDIT_OK);
    CHECK(rf_full.start_index == 0 && rf_full.active_steps == 20);
    CHECK(fabsf(rf_full.sigmas[0] - 1.0f) < 1e-6f);
    CHECK(rf_full.sigmas[20] == 0.0f);
    for (int i = 0; i < 20; i++) CHECK(rf_full.sigmas[i] > rf_full.sigmas[i + 1]);

    CHECK(tripi_image_schedule_build(TRIPI_IMG_SCHEDULE_RECTIFIED_FLOW, 20, 0.5f, 3.0f,
                                     &rf_half, err, sizeof(err)) == TRIPI_IMGEDIT_OK);
    CHECK(rf_half.start_index == 10 && rf_half.active_steps == 10);
    CHECK(rf_half.sigmas[rf_half.start_index] < 1.0f && rf_half.sigmas[rf_half.start_index] > 0.0f);

    /* DDIM analytical single-step convergence check */
    CHECK(tripi_image_schedule_build(TRIPI_IMG_SCHEDULE_DDIM, 10, 0.6f, 1.0f,
                                     &ddim, err, sizeof(err)) == TRIPI_IMGEDIT_OK);
    CHECK(ddim.start_index == 4 && ddim.active_steps == 6 && ddim.alpha_bars[10] == 1.0f);
    float z0[16], eps_v[16], zt[16], pred_eps[16], znext[16];
    for (int i = 0; i < 16; i++) { z0[i] = 0.25f * (float)(i - 8); eps_v[i] = n1[i]; }
    CHECK(tripi_image_latent_forward_noise(&ddim, ddim.start_index, z0, eps_v, 16u, zt) == TRIPI_IMGEDIT_OK);
    /* Feed exact noise eps_v across all remaining DDIM steps -> must recover z0 at step 10! */
    for (int s = ddim.start_index; s < ddim.total_steps; s++) {
        memcpy(pred_eps, eps_v, sizeof(pred_eps));
        CHECK(tripi_image_schedule_step(&ddim, s, zt, pred_eps, 16u, znext) == TRIPI_IMGEDIT_OK);
        memcpy(zt, znext, sizeof(zt));
    }
    for (int i = 0; i < 16; i++) CHECK(fabsf(zt[i] - z0[i]) < 1e-4f);

    /* 4. Exact zero/full/partial masked latent blend (including NaN-isolation on m==0) */
    float za[2 * 2 * 2] = { 1, 2, 3, 4, 5, 6, 7, 8 };
    float zb[2 * 2 * 2] = { NAN, 100, 200, NAN, NAN, 300, 400, NAN };
    float lm[2 * 2]     = { 0.0f, 1.0f, 0.5f, 0.0f };
    float zo[2 * 2 * 2];
    CHECK(tripi_image_latent_blend(za, zb, lm, 2, 2, 2, zo) == TRIPI_IMGEDIT_OK);
    /* m==0 cells copy za bit-identically with zero NaN contamination */
    CHECK(zo[0] == 1.0f && zo[3] == 4.0f && zo[4] == 5.0f && zo[7] == 8.0f);
    /* m==1 cells copy zb bit-identically */
    CHECK(zo[1] == 100.0f && zo[5] == 300.0f);
    /* m==0.5 cells blend exactly */
    CHECK(fabsf(zo[2] - 101.5f) < 1e-5f && fabsf(zo[6] - 203.5f) < 1e-5f);

    return 0;
}

/* ============================================================================
 * Test 5: End-to-End Edits (Zero/Full/Partial Masks), Determinism, Refusals,
 *         Memory Budget Ceiling & Mid-Step Cancellation
 * ============================================================================ */

static int test_execute_masks_determinism_refusals_and_cancel(void) {
    char err[256] = {0};
    uint8_t *img_png = NULL, *orig_rgb = NULL;
    size_t img_png_len = 0;
    CHECK(make_tile_rgb_png(32, 32, &img_png, &img_png_len, &orig_rgb) == 0);

    /* Build 3 RGBA PNG masks: zero (all opaque A=255), full (all transparent A=0),
     * partial (left half opaque A=255, right half transparent A=0). */
    uint8_t m_zero_px[32 * 32 * 4], m_full_px[32 * 32 * 4], m_part_px[32 * 32 * 4];
    for (int y = 0; y < 32; y++) {
        for (int x = 0; x < 32; x++) {
            size_t i = ((size_t)y * 32u + (size_t)x) * 4u;
            m_zero_px[i+0]=255; m_zero_px[i+1]=255; m_zero_px[i+2]=255; m_zero_px[i+3]=255;
            m_full_px[i+0]=0;   m_full_px[i+1]=0;   m_full_px[i+2]=0;   m_full_px[i+3]=0;
            m_part_px[i+0]=128; m_part_px[i+1]=128; m_part_px[i+2]=128;
            m_part_px[i+3]=(x >= 16) ? 0u : 255u;
        }
    }
    uint8_t *m_zero_png = NULL, *m_full_png = NULL, *m_part_png = NULL;
    size_t m_zero_len = 0, m_full_len = 0, m_part_len = 0;
    CHECK(tripi_png_encode_mem(m_zero_px, 32, 32, 4, &m_zero_png, &m_zero_len) == 0);
    CHECK(tripi_png_encode_mem(m_full_px, 32, 32, 4, &m_full_png, &m_full_len) == 0);
    CHECK(tripi_png_encode_mem(m_part_px, 32, 32, 4, &m_part_png, &m_part_len) == 0);

    /* Common base request */
    TriPiImageEditRequest req;
    memset(&req, 0, sizeof(req));
    req.op              = TRIPI_IMG_OP_EDIT;
    req.image_bytes     = img_png;
    req.image_len       = img_png_len;
    req.prompt          = "replace masked region with bright gold";
    req.prompt_len      = strlen(req.prompt);
    req.n               = 1;
    req.strength        = 0.8f;
    req.seed            = 20261222ULL;
    req.has_seed        = true;
    req.response_format = TRIPI_IMG_RESP_FMT_B64_JSON;

    TriPiImageEditExecOpts opts;
    tripi_image_edit_exec_opts_default(&opts);
    opts.steps = 10;
    opts.capture_final_latents = true;
    /* Disable pixel-space compositing to PROVE pure latent blending math preserves 100%! */
    opts.limits.preserve_unmasked_pixels = false;

    /* A. Zero mask: MUST preserve 100% original pixels AND latents purely via latent blend */
    RefCodecCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.target_latent_val = 0.85f; /* Aggressive push away from original */
    TriPiImageEditBackend be = make_ref_anima_backend(&ctx, true);

    req.mask_bytes = m_zero_png;
    req.mask_len   = m_zero_len;
    TriPiImageEditResult res_zero;
    CHECK(tripi_image_edit_execute(&req, &be, &opts, &res_zero, err, sizeof(err)) == TRIPI_IMGEDIT_OK);
    CHECK(res_zero.mask_stats.mask_class == TRIPI_IMG_MASK_CLASS_ZERO);
    CHECK(res_zero.variants_completed == 1);
    CHECK(memcmp(res_zero.variants[0].rgb_u8, orig_rgb, 32u * 32u * 3u) == 0);

    /* B. Full mask (strength=1.0): MUST replace 100% of latents/pixels */
    req.mask_bytes = m_full_png;
    req.mask_len   = m_full_len;
    req.strength   = 1.0f;
    TriPiImageEditResult res_full;
    CHECK(tripi_image_edit_execute(&req, &be, &opts, &res_full, err, sizeof(err)) == TRIPI_IMGEDIT_OK);
    CHECK(res_full.mask_stats.mask_class == TRIPI_IMG_MASK_CLASS_FULL);
    CHECK(memcmp(res_full.variants[0].rgb_u8, orig_rgb, 32u * 32u * 3u) != 0);
    /* Every pixel in full mask must differ from original or match target */
    int changed_full = 0;
    for (size_t i = 0; i < 32u * 32u * 3u; i++) {
        if (res_full.variants[0].rgb_u8[i] != orig_rgb[i]) changed_full++;
    }
    CHECK(changed_full > 2500);

    /* C. Partial mask (left half preserved, right half replaced):
     *    Unmasked left half MUST match orig_rgb AND res_zero latents BIT-IDENTICALLY,
     *    while masked right half MUST change! */
    req.mask_bytes = m_part_png;
    req.mask_len   = m_part_len;
    req.strength   = 0.8f;
    TriPiImageEditResult res_part;
    CHECK(tripi_image_edit_execute(&req, &be, &opts, &res_part, err, sizeof(err)) == TRIPI_IMGEDIT_OK);
    CHECK(res_part.mask_stats.mask_class == TRIPI_IMG_MASK_CLASS_PARTIAL);

    /* Check exact bitwise latent preservation on unmasked half (lx < 2) and update on masked half */
    int masked_lat_changed = 0;
    for (int c = 0; c < 16; c++) {
        for (int ly = 0; ly < 4; ly++) {
            for (int lx = 0; lx < 4; lx++) {
                size_t idx = ((size_t)c * 4u + (size_t)ly) * 4u + (size_t)lx;
                if (lx < 2) {
                    CHECK(memcmp(&res_part.variants[0].final_latents[idx],
                                 &res_zero.variants[0].final_latents[idx], sizeof(float)) == 0);
                } else {
                    if (fabsf(res_part.variants[0].final_latents[idx] -
                              res_zero.variants[0].final_latents[idx]) > 0.05f) {
                        masked_lat_changed++;
                    }
                }
            }
        }
    }
    CHECK(masked_lat_changed > 64);

    /* Check pixel-exact preservation on left half (x < 16) and change on right half (x >= 16) */
    int right_px_changed = 0;
    for (int y = 0; y < 32; y++) {
        for (int x = 0; x < 32; x++) {
            size_t pi = ((size_t)y * 32u + (size_t)x) * 3u;
            if (x < 16) {
                CHECK(res_part.variants[0].rgb_u8[pi + 0] == orig_rgb[pi + 0]);
                CHECK(res_part.variants[0].rgb_u8[pi + 1] == orig_rgb[pi + 1]);
                CHECK(res_part.variants[0].rgb_u8[pi + 2] == orig_rgb[pi + 2]);
            } else {
                if (res_part.variants[0].rgb_u8[pi + 0] != orig_rgb[pi + 0] ||
                    res_part.variants[0].rgb_u8[pi + 1] != orig_rgb[pi + 1] ||
                    res_part.variants[0].rgb_u8[pi + 2] != orig_rgb[pi + 2]) {
                    right_px_changed++;
                }
            }
        }
    }
    CHECK(right_px_changed > 400);

    /* D. Repeated-seed bitwise determinism & different-seed divergence */
    ctx.use_stochastic_drift = true;
    TriPiImageEditResult det_a, det_b, det_diff;
    req.seed = 77777ULL;
    CHECK(tripi_image_edit_execute(&req, &be, &opts, &det_a, err, sizeof(err)) == TRIPI_IMGEDIT_OK);
    CHECK(tripi_image_edit_execute(&req, &be, &opts, &det_b, err, sizeof(err)) == TRIPI_IMGEDIT_OK);
    CHECK(det_a.variants[0].png_len == det_b.variants[0].png_len);
    CHECK(memcmp(det_a.variants[0].png_bytes, det_b.variants[0].png_bytes, det_a.variants[0].png_len) == 0);
    CHECK(strcmp(det_a.variants[0].png_sha256, det_b.variants[0].png_sha256) == 0);
    CHECK(memcmp(det_a.variants[0].final_latents, det_b.variants[0].final_latents,
                 det_a.variants[0].final_latent_elems * sizeof(float)) == 0);

    req.seed = 77778ULL;
    CHECK(tripi_image_edit_execute(&req, &be, &opts, &det_diff, err, sizeof(err)) == TRIPI_IMGEDIT_OK);
    CHECK(strcmp(det_a.variants[0].png_sha256, det_diff.variants[0].png_sha256) != 0);

    /* E. Memory ceiling refusal BEFORE calling encoder */
    TriPiImageEditExecOpts tight_opts = opts;
    tight_opts.limits.max_working_mem_bytes = 20000u; /* Too small for 32x32 full workspace */
    ctx.encode_calls = 0;
    TriPiImageEditResult res_mem;
    CHECK(tripi_image_edit_execute(&req, &be, &tight_opts, &res_mem, err, sizeof(err))
          == TRIPI_IMGEDIT_ERR_MEMORY_BUDGET);
    CHECK(ctx.encode_calls == 0);
    tripi_image_edit_result_free(&res_mem);

    /* F. Unsupported family & missing encoder refusals BEFORE calling encoder */
    TriPiImageEditBackend be_llm = be;
    be_llm.family = TRIPI_IMG_FAMILY_TEXT_LLM;
    ctx.encode_calls = 0;
    CHECK(tripi_image_edit_execute(&req, &be_llm, &opts, &res_mem, err, sizeof(err))
          == TRIPI_IMGEDIT_ERR_UNSUPPORTED_FAMILY);
    CHECK(ctx.encode_calls == 0);

    TriPiImageEditBackend be_i4_no_enc = be;
    be_i4_no_enc.family          = TRIPI_IMG_FAMILY_IDEOGRAM4;
    be_i4_no_enc.latent_channels = 32;
    be_i4_no_enc.encoder_ready   = false;
    ctx.encode_calls = 0;
    CHECK(tripi_image_edit_execute(&req, &be_i4_no_enc, &opts, &res_mem, err, sizeof(err))
          == TRIPI_IMGEDIT_ERR_MISSING_ENCODER);
    CHECK(ctx.encode_calls == 0);

    TriPiImageEditBackend be_no_enc = make_ref_anima_backend(&ctx, false);
    ctx.encode_calls = 0;
    CHECK(tripi_image_edit_execute(&req, &be_no_enc, &opts, &res_mem, err, sizeof(err))
          == TRIPI_IMGEDIT_ERR_MISSING_ENCODER);
    CHECK(ctx.encode_calls == 0);

    /* G. Mid-step cooperative cancellation */
    TriPiImageEditCancelToken ctok;
    tripi_image_cancel_init(&ctok);
    ctx.denoise_calls = 0;
    ctx.cancel_after_steps = 3;
    ctx.cancel_tok = &ctok;
    TriPiImageEditExecOpts cancel_opts = opts;
    cancel_opts.cancel_token = &ctok;
    TriPiImageEditResult res_cancel;
    CHECK(tripi_image_edit_execute(&req, &be, &cancel_opts, &res_cancel, err, sizeof(err))
          == TRIPI_IMGEDIT_ERR_CANCELLED);
    CHECK(res_cancel.cancelled == true);
    CHECK(res_cancel.steps_executed == 3);
    CHECK(res_cancel.variants_completed == 0);
    tripi_image_edit_result_free(&res_cancel);

    tripi_image_edit_result_free(&res_zero);
    tripi_image_edit_result_free(&res_full);
    tripi_image_edit_result_free(&res_part);
    tripi_image_edit_result_free(&det_a);
    tripi_image_edit_result_free(&det_b);
    tripi_image_edit_result_free(&det_diff);
    free(m_zero_png); free(m_full_png); free(m_part_png);
    free(img_png); free(orig_rgb);
    return 0;
}

/* ============================================================================
 * Test 6: Bounded Streaming Multipart Parser (1-Byte Chunks, False Boundary
 *         Substrings, Limits, Malformed Inputs) + /v1/images/{edits,variations}
 *         + D4 TriPiArtifactStore Integration (b64_json default vs url)
 * ============================================================================ */

typedef struct {
    int    part_count;
    size_t bin_len;
    uint8_t bin_data[256];
} StreamTestAcc;

static TriPiImageEditError st_on_data(const TriPiMultipartPartMeta *meta,
                                      const uint8_t *data, size_t len,
                                      void *user, char *err_buf, size_t err_cap) {
    (void)err_buf; (void)err_cap;
    StreamTestAcc *acc = (StreamTestAcc *)user;
    if (strcmp(meta->name, "bin") == 0) {
        if (acc->bin_len + len <= sizeof(acc->bin_data)) {
            memcpy(acc->bin_data + acc->bin_len, data, len);
            acc->bin_len += len;
        }
    }
    return TRIPI_IMGEDIT_OK;
}

static TriPiImageEditError st_on_end(const TriPiMultipartPartMeta *meta,
                                     uint64_t part_bytes, void *user,
                                     char *err_buf, size_t err_cap) {
    (void)meta; (void)part_bytes; (void)err_buf; (void)err_cap;
    ((StreamTestAcc *)user)->part_count++;
    return TRIPI_IMGEDIT_OK;
}

static int test_multipart_and_d4_delivery(void) {
    char err[256] = {0};

    /* 1. Streaming 1-byte-at-a-time feed with tricky binary payload containing
     *    partial boundary substrings "\r\n--B1" and "\r\n--B123X" and NUL bytes! */
    const char *b_str = "B123";
    const char *ct_hdr = "multipart/form-data; boundary=\"B123\"";
    const uint8_t tricky_bin[] = {
        0x89, 'P', 'N', 'G', 0x00, '\r', '\n', '-', '-', 'B', '1', '\r', '\n',
        '-', '-', 'B', '1', '2', '3', 'X', 0x00, '\r', '\r', '\n', 'Z'
    };
    DynBuf mp;
    memset(&mp, 0, sizeof(mp));
    CHECK(db_puts(&mp, "optional preamble\r\n") == 0);
    CHECK(mp_add_file(&mp, b_str, "bin", "tricky.png", "image/png",
                      tricky_bin, sizeof(tricky_bin)) == 0);
    CHECK(mp_add_field(&mp, b_str, "k", "v") == 0);
    CHECK(mp_close(&mp, b_str) == 0);

    StreamTestAcc acc;
    memset(&acc, 0, sizeof(acc));
    TriPiMultipartCallbacks cbs = { NULL, st_on_data, st_on_end, &acc };
    TriPiImageEditError ierr = TRIPI_IMGEDIT_OK;
    TriPiMultipartParser *p = tripi_multipart_init(ct_hdr, NULL, &cbs, &ierr, err, sizeof(err));
    CHECK(p != NULL && ierr == TRIPI_IMGEDIT_OK);
    /* Feed ONE BYTE AT A TIME to stress every state transition and tail holdback */
    for (size_t i = 0; i < mp.len; i++) {
        CHECK(tripi_multipart_feed(p, mp.buf + i, 1u, err, sizeof(err)) == TRIPI_IMGEDIT_OK);
    }
    CHECK(tripi_multipart_finish(p, err, sizeof(err)) == TRIPI_IMGEDIT_OK);
    CHECK(tripi_multipart_part_count(p) == 2u);
    CHECK(acc.part_count == 2);
    CHECK(acc.bin_len == sizeof(tricky_bin));
    CHECK(memcmp(acc.bin_data, tricky_bin, sizeof(tricky_bin)) == 0);
    tripi_multipart_destroy(p);

    /* 2. Malformed boundary, truncated stream & limit refusals */
    char out_b[80];
    CHECK(tripi_multipart_extract_boundary("application/json", out_b, sizeof(out_b), err, sizeof(err))
          == TRIPI_IMGEDIT_ERR_UNSUPPORTED_MEDIA);
    CHECK(tripi_multipart_extract_boundary("multipart/form-data", out_b, sizeof(out_b), err, sizeof(err))
          == TRIPI_IMGEDIT_ERR_MULTIPART_SYNTAX);
    CHECK(tripi_multipart_extract_boundary("multipart/form-data; boundary=a; boundary=b",
                                           out_b, sizeof(out_b), err, sizeof(err))
          == TRIPI_IMGEDIT_ERR_MULTIPART_SYNTAX);

    /* Truncated stream without closing --B123-- */
    CHECK(tripi_multipart_parse(ct_hdr, mp.buf, mp.len - 6u, NULL, &cbs, err, sizeof(err))
          == TRIPI_IMGEDIT_ERR_MULTIPART_SYNTAX);

    /* Oversized part / max_parts / max_total_bytes limits */
    TriPiMultipartLimits mlim;
    tripi_multipart_limits_default(&mlim);
    mlim.max_parts = 1u;
    CHECK(tripi_multipart_parse(ct_hdr, mp.buf, mp.len, &mlim, &cbs, err, sizeof(err))
          == TRIPI_IMGEDIT_ERR_MULTIPART_LIMIT);
    tripi_multipart_limits_default(&mlim);
    mlim.max_part_bytes = 10u;
    CHECK(tripi_multipart_parse(ct_hdr, mp.buf, mp.len, &mlim, &cbs, err, sizeof(err))
          == TRIPI_IMGEDIT_ERR_MULTIPART_LIMIT);
    tripi_multipart_limits_default(&mlim);
    mlim.max_total_bytes = 32u;
    CHECK(tripi_multipart_parse(ct_hdr, mp.buf, mp.len, &mlim, &cbs, err, sizeof(err))
          == TRIPI_IMGEDIT_ERR_MULTIPART_LIMIT);
    free(mp.buf);

    /* 3. /v1/images/edits & /v1/images/variations request validation */
    uint8_t *img_png = NULL;
    size_t img_len = 0;
    CHECK(make_tile_rgb_png(32, 32, &img_png, &img_len, NULL) == 0);

    /* Reject path traversal filename & disallowed SVG MIME */
    const char *b2 = "TriPiBoundary99";
    const char *ct2 = "multipart/form-data; boundary=TriPiBoundary99";
    DynBuf bad_fn = {0};
    CHECK(mp_add_file(&bad_fn, b2, "image", "../secret.png", "image/png", img_png, img_len) == 0);
    CHECK(mp_add_field(&bad_fn, b2, "prompt", "edit") == 0);
    CHECK(mp_close(&bad_fn, b2) == 0);
    TriPiImageEditRequest parsed;
    CHECK(tripi_image_edit_parse_multipart_edits(ct2, bad_fn.buf, bad_fn.len, NULL,
                                                 &parsed, err, sizeof(err))
          == TRIPI_IMGEDIT_ERR_UNSUPPORTED_MEDIA);
    free(bad_fn.buf);

    DynBuf bad_mime = {0};
    CHECK(mp_add_file(&bad_mime, b2, "image", "pic.svg", "image/svg+xml", img_png, img_len) == 0);
    CHECK(mp_add_field(&bad_mime, b2, "prompt", "edit") == 0);
    CHECK(mp_close(&bad_mime, b2) == 0);
    CHECK(tripi_image_edit_parse_multipart_edits(ct2, bad_mime.buf, bad_mime.len, NULL,
                                                 &parsed, err, sizeof(err))
          == TRIPI_IMGEDIT_ERR_UNSUPPORTED_MEDIA);
    free(bad_mime.buf);

    /* Variations must reject prompt and mask fields */
    DynBuf bad_var = {0};
    CHECK(mp_add_file(&bad_var, b2, "image", "in.png", "image/png", img_png, img_len) == 0);
    CHECK(mp_add_field(&bad_var, b2, "prompt", "forbidden on variations") == 0);
    CHECK(mp_close(&bad_var, b2) == 0);
    CHECK(tripi_image_edit_parse_multipart_variations(ct2, bad_var.buf, bad_var.len, NULL,
                                                      &parsed, err, sizeof(err))
          == TRIPI_IMGEDIT_ERR_INVALID_ARG);
    free(bad_var.buf);

    /* Valid /v1/images/edits with omitted response_format -> defaults to b64_json! */
    DynBuf ed_b64 = {0};
    CHECK(mp_add_file(&ed_b64, b2, "image", "src.png", "image/png", img_png, img_len) == 0);
    CHECK(mp_add_field(&ed_b64, b2, "prompt", "add sunlight") == 0);
    CHECK(mp_add_field(&ed_b64, b2, "model", "anima-gem-2.9b") == 0);
    CHECK(mp_add_field(&ed_b64, b2, "size", "32x32") == 0);
    CHECK(mp_add_field(&ed_b64, b2, "strength", "0.6") == 0);
    CHECK(mp_add_field(&ed_b64, b2, "seed", "101") == 0);
    CHECK(mp_close(&ed_b64, b2) == 0);
    CHECK(tripi_image_edit_parse_multipart_edits(ct2, ed_b64.buf, ed_b64.len, NULL,
                                                 &parsed, err, sizeof(err)) == TRIPI_IMGEDIT_OK);
    CHECK(parsed.response_format == TRIPI_IMG_RESP_FMT_B64_JSON);
    CHECK(parsed.n == 1 && parsed.width == 32 && parsed.height == 32);
    CHECK(fabsf(parsed.strength - 0.6f) < 1e-6f && parsed.has_seed && parsed.seed == 101ULL);

    RefCodecCtx rctx;
    memset(&rctx, 0, sizeof(rctx));
    rctx.target_latent_val = 0.25f;
    rctx.use_stochastic_drift = true;
    TriPiImageEditBackend be = make_ref_anima_backend(&rctx, true);
    TriPiImageEditExecOpts eopts;
    tripi_image_edit_exec_opts_default(&eopts);
    eopts.steps = 6;

    TriPiImageEditResult eres;
    CHECK(tripi_image_edit_execute(&parsed, &be, &eopts, &eres, err, sizeof(err)) == TRIPI_IMGEDIT_OK);

    /* Deliver b64_json WITHOUT any artifact store */
    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 1024u);
    CHECK(tripi_image_edit_deliver_response(&eres, parsed.response_format,
                                            NULL, NULL, 0.0, 1700000100LL, true,
                                            &jb, NULL, 0u, NULL, err, sizeof(err))
          == TRIPI_IMGEDIT_OK);
    TriPiJson *jdoc = tripi_json_parse(jb.buf, jb.len);
    CHECK(jdoc != NULL);
    const TriPiJson *jdata = tripi_json_get(jdoc, "data");
    CHECK(jdata && tripi_json_len(jdata) == 1u);
    const char *b64_str = tripi_json_get_str(tripi_json_at(jdata, 0), "b64_json", NULL);
    CHECK(b64_str != NULL && b64_str[0] != '\0');
    uint8_t *dec_png = NULL;
    size_t dec_png_len = 0;
    CHECK(tripi_base64_decode(b64_str, strlen(b64_str), &dec_png, &dec_png_len) == 0);
    CHECK(dec_png_len == eres.variants[0].png_len);
    CHECK(memcmp(dec_png, eres.variants[0].png_bytes, dec_png_len) == 0);
    free(dec_png);
    tripi_json_free(jdoc);
    tripi_jb_free(&jb);

    /* Refusal when response_format="url" has NULL artifact store */
    tripi_jb_init(&jb, 256u);
    CHECK(tripi_image_edit_deliver_response(&eres, TRIPI_IMG_RESP_FMT_URL,
                                            NULL, NULL, 0.0, 1700000100LL, false,
                                            &jb, NULL, 0u, NULL, err, sizeof(err))
          == TRIPI_IMGEDIT_ERR_ARTIFACT);
    tripi_jb_free(&jb);
    tripi_image_edit_result_free(&eres);
    tripi_image_edit_request_free(&parsed);
    free(ed_b64.buf);

    /* 4. Valid /v1/images/variations (n=2, response_format="url") -> D4 TriPiArtifactStore */
    DynBuf var_url = {0};
    CHECK(mp_add_file(&var_url, b2, "image", "orig.png", "image/png", img_png, img_len) == 0);
    CHECK(mp_add_field(&var_url, b2, "model", "anima") == 0);
    CHECK(mp_add_field(&var_url, b2, "n", "2") == 0);
    CHECK(mp_add_field(&var_url, b2, "strength", "0.5") == 0);
    CHECK(mp_add_field(&var_url, b2, "seed", "555") == 0);
    CHECK(mp_add_field(&var_url, b2, "response_format", "url") == 0);
    CHECK(mp_close(&var_url, b2) == 0);

    CHECK(tripi_image_edit_parse_multipart_variations(ct2, var_url.buf, var_url.len, NULL,
                                                      &parsed, err, sizeof(err)) == TRIPI_IMGEDIT_OK);
    CHECK(parsed.op == TRIPI_IMG_OP_VARIATION);
    CHECK(parsed.n == 2 && parsed.response_format == TRIPI_IMG_RESP_FMT_URL);
    CHECK(tripi_image_edit_execute(&parsed, &be, &eopts, &eres, err, sizeof(err)) == TRIPI_IMGEDIT_OK);
    CHECK(eres.variants_completed == 2);
    CHECK(strcmp(eres.variants[0].png_sha256, eres.variants[1].png_sha256) != 0);

    char tmpdir[128];
    (void)snprintf(tmpdir, sizeof(tmpdir), "/tmp/tripi_d5_art_%ld", (long)getpid());
    rm_rf(tmpdir);

    TriPiArtifactStoreConfig acfg;
    tripi_artifact_store_config_default(&acfg, tmpdir);
    acfg.sync_on_commit = false; /* Fast host test */
    TriPiArtError aerr = TRIPI_ART_OK;
    TriPiArtifactStore *store = tripi_artifact_store_open(&acfg, &aerr, err, sizeof(err));
    CHECK(store != NULL && aerr == TRIPI_ART_OK);

    TriPiAuthPrincipal alice = make_principal("tenant-alice");
    TriPiAuthPrincipal bob   = make_principal("tenant-bob");
    TriPiArtifactInfo infos[2];
    size_t art_cnt = 0;

    tripi_jb_init(&jb, 1024u);
    CHECK(tripi_image_edit_deliver_response(&eres, parsed.response_format,
                                            store, &alice, 1200.0, 0, true,
                                            &jb, infos, 2u, &art_cnt, err, sizeof(err))
          == TRIPI_IMGEDIT_OK);
    CHECK(art_cnt == 2u);

    jdoc = tripi_json_parse(jb.buf, jb.len);
    CHECK(jdoc != NULL);
    jdata = tripi_json_get(jdoc, "data");
    CHECK(jdata && tripi_json_len(jdata) == 2u);
    for (size_t k = 0; k < 2u; k++) {
        const TriPiJson *item = tripi_json_at(jdata, k);
        const char *url = tripi_json_get_str(item, "url", NULL);
        const char *aid = tripi_json_get_str(item, "artifact_id", NULL);
        const char *sha = tripi_json_get_str(item, "sha256", NULL);
        CHECK(url && strncmp(url, "/v1/files/img-", 14) == 0);
        CHECK(aid && strcmp(aid, infos[k].artifact_id) == 0);
        CHECK(sha && strcmp(sha, eres.variants[k].png_sha256) == 0);

        /* Alice reads exact published PNG bytes back from D4 artifact store */
        uint8_t *dl_buf = NULL;
        size_t dl_len = 0;
        CHECK(tripi_artifact_read_all(store, &alice, aid, 1024u * 1024u,
                                      &dl_buf, &dl_len, NULL, err, sizeof(err)) == TRIPI_ART_OK);
        CHECK(dl_len == eres.variants[k].png_len);
        CHECK(memcmp(dl_buf, eres.variants[k].png_bytes, dl_len) == 0);
        free(dl_buf);

        /* Cross-tenant Bob is strictly forbidden */
        CHECK(tripi_artifact_read_all(store, &bob, aid, 1024u * 1024u,
                                      &dl_buf, &dl_len, NULL, err, sizeof(err))
              == TRIPI_ART_ERR_FORBIDDEN);
    }
    tripi_json_free(jdoc);
    tripi_jb_free(&jb);

    /* Partial multi-variant rollback on quota exhaustion: allow only 1 image in quota */
    char tmpdir2[128];
    (void)snprintf(tmpdir2, sizeof(tmpdir2), "/tmp/tripi_d5_quota_%ld", (long)getpid());
    rm_rf(tmpdir2);
    TriPiArtifactStoreConfig qcfg;
    tripi_artifact_store_config_default(&qcfg, tmpdir2);
    qcfg.sync_on_commit = false;
    qcfg.per_tenant_quota_bytes = eres.variants[0].png_len + 128u; /* Fits 1, fails 2nd! */
    TriPiArtifactStore *qstore = tripi_artifact_store_open(&qcfg, &aerr, err, sizeof(err));
    CHECK(qstore != NULL);

    tripi_jb_init(&jb, 512u);
    CHECK(tripi_image_edit_deliver_response(&eres, TRIPI_IMG_RESP_FMT_URL,
                                            qstore, &alice, 0.0, 0, false,
                                            &jb, NULL, 0u, &art_cnt, err, sizeof(err))
          == TRIPI_IMGEDIT_ERR_ARTIFACT);
    CHECK(art_cnt == 0u);
    uint64_t used = 999u, resv = 999u;
    uint32_t live_cnt = 99u;
    CHECK(tripi_artifact_store_get_tenant_usage(qstore, "tenant-alice", &used, &resv, &live_cnt) == 0);
    CHECK(live_cnt == 0u && used == 0u); /* Rolled back variant 0 cleanly! */
    tripi_jb_free(&jb);

    tripi_artifact_store_close(qstore);
    rm_rf(tmpdir2);
    tripi_artifact_store_close(store);
    rm_rf(tmpdir);
    tripi_image_edit_result_free(&eres);
    tripi_image_edit_request_free(&parsed);
    free(var_url.buf);
    free(img_png);
    return 0;
}

/* ============================================================================
 * Test 7: TSan Multi-Threaded Concurrency & Cross-Thread Atomic Cancellation
 * ============================================================================ */

typedef struct {
    int                 tid;
    const uint8_t      *png_bytes;
    size_t              png_len;
    TriPiArtifactStore *store;
    int                 failed;
} WorkerArgs;

static void *tsan_worker_fn(void *arg) {
    WorkerArgs *wa = (WorkerArgs *)arg;
    char err[256] = {0};
    char tenant[32];
    (void)snprintf(tenant, sizeof(tenant), "tenant-w%d", wa->tid);
    TriPiAuthPrincipal prin = make_principal(tenant);

    const char *b = "TSanBound";
    const char *ct = "multipart/form-data; boundary=TSanBound";

    for (int iter = 0; iter < 4; iter++) {
        DynBuf mp = {0};
        if (mp_add_file(&mp, b, "image", "w.png", "image/png", wa->png_bytes, wa->png_len) != 0 ||
            mp_add_field(&mp, b, "prompt", "tsan concurrent edit") != 0 ||
            mp_add_field(&mp, b, "strength", "0.5") != 0 ||
            mp_add_field(&mp, b, "response_format", "url") != 0 ||
            mp_close(&mp, b) != 0) {
            free(mp.buf);
            wa->failed = 1;
            return NULL;
        }
        TriPiImageEditRequest req;
        if (tripi_image_edit_parse_multipart_edits(ct, mp.buf, mp.len, NULL, &req, err, sizeof(err))
            != TRIPI_IMGEDIT_OK) {
            free(mp.buf);
            wa->failed = 2;
            return NULL;
        }
        free(mp.buf);
        req.seed = (uint64_t)(wa->tid * 100 + iter);
        req.has_seed = true;

        RefCodecCtx rctx;
        memset(&rctx, 0, sizeof(rctx));
        rctx.target_latent_val = 0.1f * (float)wa->tid;
        rctx.use_stochastic_drift = true;
        TriPiImageEditBackend be = make_ref_anima_backend(&rctx, true);
        TriPiImageEditExecOpts eopts;
        tripi_image_edit_exec_opts_default(&eopts);
        eopts.steps = 6;

        TriPiImageEditResult res;
        if (tripi_image_edit_execute(&req, &be, &eopts, &res, err, sizeof(err)) != TRIPI_IMGEDIT_OK) {
            tripi_image_edit_request_free(&req);
            wa->failed = 3;
            return NULL;
        }
        TriPiJsonBuf jb;
        tripi_jb_init(&jb, 512u);
        TriPiArtifactInfo info;
        size_t cnt = 0;
        if (tripi_image_edit_deliver_response(&res, TRIPI_IMG_RESP_FMT_URL,
                                              wa->store, &prin, 600.0, 0, false,
                                              &jb, &info, 1u, &cnt, err, sizeof(err))
            != TRIPI_IMGEDIT_OK || cnt != 1u) {
            tripi_jb_free(&jb);
            tripi_image_edit_result_free(&res);
            tripi_image_edit_request_free(&req);
            wa->failed = 4;
            return NULL;
        }
        tripi_jb_free(&jb);
        tripi_image_edit_result_free(&res);
        tripi_image_edit_request_free(&req);
    }
    return NULL;
}

typedef struct {
    TriPiImageEditCancelToken *tok;
    int                       *started_flag;
} CancelSignalerArgs;

static void *cancel_signaler_fn(void *arg) {
    CancelSignalerArgs *ca = (CancelSignalerArgs *)arg;
    while (__atomic_load_n(ca->started_flag, __ATOMIC_ACQUIRE) == 0) {
        struct timespec ts = { 0, 100000L }; /* 0.1 ms */
        nanosleep(&ts, NULL);
    }
    tripi_image_cancel_signal(ca->tok);
    return NULL;
}

static void progress_mark_started(int32_t variant_idx, int32_t step,
                                  int32_t active_steps, float sigma, void *user) {
    (void)variant_idx; (void)active_steps; (void)sigma;
    int *flag = (int *)user;
    if (step == 1) {
        __atomic_store_n(flag, 1, __ATOMIC_RELEASE);
    }
    struct timespec ts = { 0, 500000L }; /* 0.5 ms so cross-thread cancel reliably lands mid-run */
    nanosleep(&ts, NULL);
}

static int test_tsan_concurrency_and_cross_thread_cancel(void) {
    char err[256] = {0};
    uint8_t *img_png = NULL;
    size_t img_len = 0;
    CHECK(make_tile_rgb_png(32, 32, &img_png, &img_len, NULL) == 0);

    char tmpdir[128];
    (void)snprintf(tmpdir, sizeof(tmpdir), "/tmp/tripi_d5_tsan_%ld", (long)getpid());
    rm_rf(tmpdir);

    TriPiArtifactStoreConfig acfg;
    tripi_artifact_store_config_default(&acfg, tmpdir);
    acfg.sync_on_commit = false;
    TriPiArtError aerr = TRIPI_ART_OK;
    TriPiArtifactStore *store = tripi_artifact_store_open(&acfg, &aerr, err, sizeof(err));
    CHECK(store != NULL);

    /* 1. 4 concurrent worker threads running full pipeline + D4 artifact publishing */
    pthread_t th[4];
    WorkerArgs args[4];
    for (int i = 0; i < 4; i++) {
        args[i].tid       = i;
        args[i].png_bytes = img_png;
        args[i].png_len   = img_len;
        args[i].store     = store;
        args[i].failed    = 0;
        CHECK(pthread_create(&th[i], NULL, tsan_worker_fn, &args[i]) == 0);
    }
    for (int i = 0; i < 4; i++) {
        CHECK(pthread_join(th[i], NULL) == 0);
        CHECK(args[i].failed == 0);
    }

    /* 2. Cross-thread lock-free atomic cancellation during denoising loop */
    TriPiImageEditCancelToken ctok;
    tripi_image_cancel_init(&ctok);
    int started = 0;
    CancelSignalerArgs csa = { &ctok, &started };
    pthread_t cth;
    CHECK(pthread_create(&cth, NULL, cancel_signaler_fn, &csa) == 0);

    TriPiImageEditRequest req;
    memset(&req, 0, sizeof(req));
    req.op          = TRIPI_IMG_OP_VARIATION;
    req.image_bytes = img_png;
    req.image_len   = img_len;
    req.n           = 1;
    req.strength    = 1.0f;
    req.seed        = 42ULL;
    req.has_seed    = true;

    RefCodecCtx rctx;
    memset(&rctx, 0, sizeof(rctx));
    TriPiImageEditBackend be = make_ref_anima_backend(&rctx, true);
    TriPiImageEditExecOpts eopts;
    tripi_image_edit_exec_opts_default(&eopts);
    eopts.steps         = 100;
    eopts.cancel_token  = &ctok;
    eopts.on_progress   = progress_mark_started;
    eopts.progress_user = &started;

    TriPiImageEditResult res;
    TriPiImageEditError rc = tripi_image_edit_execute(&req, &be, &eopts, &res, err, sizeof(err));
    CHECK(pthread_join(cth, NULL) == 0);
    CHECK(rc == TRIPI_IMGEDIT_ERR_CANCELLED);
    CHECK(res.cancelled == true);
    CHECK(res.steps_executed >= 1 && res.steps_executed < 100);
    tripi_image_edit_result_free(&res);

    tripi_artifact_store_close(store);
    rm_rf(tmpdir);
    free(img_png);
    return 0;
}

/* ============================================================================
 * Test 8: Dynamic Huffman (BTYPE=2) + Indexed PLTE/tRNS PNG, Cooperative
 *         Cancel Callback, Rotated/Unaligned Execution & Multipart Edge Cases
 * ============================================================================ */

static uint8_t *build_dynamic_huff_plte_trns_png(size_t *out_len) {
    /* 4x4 indexed PNG (color_type=3) using palette indices 0..3 and filter=0 */
    uint8_t raw[4 * 5];
    for (int y = 0; y < 4; y++) {
        raw[y * 5 + 0] = 0u; /* Filter None */
        for (int x = 0; x < 4; x++) {
            raw[y * 5 + 1 + x] = (uint8_t)((x + y) & 3);
        }
    }

    TestBitWriter bw;
    memset(&bw, 0, sizeof(bw));
    bw_push_bits(&bw, 0x78u, 8);
    bw_push_bits(&bw, 0x9Cu, 8);
    /* BFINAL=1, BTYPE=2 (Dynamic Huffman) */
    bw_push_bits(&bw, 1u, 1);
    bw_push_bits(&bw, 2u, 2);
    /* HLIT=257 (0), HDIST=1 (0), HCLEN=19 (15) */
    bw_push_bits(&bw, 0u, 5);
    bw_push_bits(&bw, 0u, 5);
    bw_push_bits(&bw, 15u, 4);

    /* Code-length alphabet lengths in RFC 1951 order:
     * {16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15}
     * Assign len=2 to symbols {0, 2, 3, 18} -> canonical 0:00, 2:01, 3:10, 18:11. */
    static const uint8_t k_ord[19] = {
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15
    };
    for (int i = 0; i < 19; i++) {
        uint8_t s = k_ord[i];
        uint32_t cl = (s == 0 || s == 2 || s == 3 || s == 18) ? 2u : 0u;
        bw_push_bits(&bw, cl, 3);
    }
    /* Encode HLIT+HDIST = 258 code lengths:
     *   sym 0,1,2 -> len 2 (code 01)
     *   sym 3     -> len 3 (code 10)
     *   sym 4..141 (138 zeros) -> sym 18 (code 11) + 127 (7b)
     *   sym 142..255 (114 zeros) -> sym 18 (code 11) + 103 (7b)
     *   sym 256 (EOB) -> len 3 (code 10)
     *   dist 0 -> len 0 (code 00) */
    bw_push_msb(&bw, 1u, 2);
    bw_push_msb(&bw, 1u, 2);
    bw_push_msb(&bw, 1u, 2);
    bw_push_msb(&bw, 2u, 2);
    bw_push_msb(&bw, 3u, 2); bw_push_bits(&bw, 127u, 7);
    bw_push_msb(&bw, 3u, 2); bw_push_bits(&bw, 103u, 7);
    bw_push_msb(&bw, 2u, 2);
    bw_push_msb(&bw, 0u, 2);

    /* Emit 20 raw bytes: 0->00, 1->01, 2->10, 3->110; EOB 256->111 */
    for (size_t i = 0; i < sizeof(raw); i++) {
        if (raw[i] == 0u) bw_push_msb(&bw, 0u, 2);
        else if (raw[i] == 1u) bw_push_msb(&bw, 1u, 2);
        else if (raw[i] == 2u) bw_push_msb(&bw, 2u, 2);
        else bw_push_msb(&bw, 6u, 3);
    }
    bw_push_msb(&bw, 7u, 3); /* EOB */
    bw_flush(&bw);

    uint32_t adler = test_adler32(raw, sizeof(raw));
    size_t zlen = bw.len + 4u;
    uint8_t *zbuf = (uint8_t *)realloc(bw.buf, zlen);
    if (!zbuf) { free(bw.buf); return NULL; }
    put_be32(zbuf + bw.len, adler);

    static const uint8_t plte[12] = { 10,20,30,  40,50,60,  70,80,90,  200,210,220 };
    static const uint8_t trns[4]  = { 0u, 85u, 170u, 255u };
    size_t total = 8u + 25u + (12u + 12u) + (12u + 4u) + (12u + zlen) + 12u;
    uint8_t *png = (uint8_t *)malloc(total);
    if (!png) { free(zbuf); return NULL; }

    static const uint8_t sig[8] = { 137u, 80u, 78u, 71u, 13u, 10u, 26u, 10u };
    uint8_t *p = png;
    memcpy(p, sig, 8u); p += 8u;

    put_be32(p, 13u); p += 4u;
    uint8_t *cs = p;
    memcpy(p, "IHDR", 4u); p += 4u;
    put_be32(p, 4u); p += 4u;
    put_be32(p, 4u); p += 4u;
    *p++ = 8u; *p++ = 3u; *p++ = 0u; *p++ = 0u; *p++ = 0u;
    put_be32(p, test_crc32(cs, 17u)); p += 4u;

    put_be32(p, 12u); p += 4u;
    cs = p;
    memcpy(p, "PLTE", 4u); p += 4u;
    memcpy(p, plte, 12u); p += 12u;
    put_be32(p, test_crc32(cs, 16u)); p += 4u;

    put_be32(p, 4u); p += 4u;
    cs = p;
    memcpy(p, "tRNS", 4u); p += 4u;
    memcpy(p, trns, 4u); p += 4u;
    put_be32(p, test_crc32(cs, 8u)); p += 4u;

    put_be32(p, (uint32_t)zlen); p += 4u;
    cs = p;
    memcpy(p, "IDAT", 4u); p += 4u;
    memcpy(p, zbuf, zlen); p += zlen;
    put_be32(p, test_crc32(cs, 4u + zlen)); p += 4u;

    put_be32(p, 0u); p += 4u;
    memcpy(p, "IEND", 4u); p += 4u;
    put_be32(p, 0xAE426082u); p += 4u;

    free(zbuf);
    *out_len = (size_t)(p - png);
    return png;
}

static bool coop_cancel_cb(void *user) {
    int *calls = (int *)user;
    (*calls)++;
    return (*calls >= 4);
}

static int test_extended_png_dynamic_huff_plte_and_multipart_edge_cases(void) {
    char err[256] = {0};
    TriPiImageEditLimits lim;
    tripi_image_edit_limits_default(&lim);

    /* 1. Dynamic Huffman (BTYPE=2) + Indexed PLTE + tRNS alpha PNG decode */
    size_t dlen = 0;
    uint8_t *dpng = build_dynamic_huff_plte_trns_png(&dlen);
    CHECK(dpng != NULL);
    TriPiImageBuf img;
    CHECK(tripi_image_decode_png(dpng, dlen, &lim, &img, err, sizeof(err)) == TRIPI_IMGEDIT_OK);
    CHECK(img.width == 4 && img.height == 4 && img.has_alpha == true);
    /* Pixel (0,0) -> index 0 -> RGB(10,20,30), A=0; Pixel (3,0) -> index 3 -> RGB(200,210,220), A=255 */
    CHECK(img.rgba[0] == 10u && img.rgba[1] == 20u && img.rgba[2] == 30u && img.rgba[3] == 0u);
    CHECK(img.rgba[3*4+0] == 200u && img.rgba[3*4+1] == 210u && img.rgba[3*4+2] == 220u && img.rgba[3*4+3] == 255u);
    tripi_image_buf_free(&img);
    free(dpng);

    /* 2. Multipart -> Execute: invalid PNG bytes & mask dimension mismatch & EXIF mismatch */
    const char *b = "EdgeBound42";
    const char *ct = "multipart/form-data; boundary=EdgeBound42";

    /* 2a. Corrupt PNG inside valid multipart */
    const uint8_t junk[16] = "NOT_A_VALID_PNG";
    DynBuf mp_bad_png = {0};
    CHECK(mp_add_file(&mp_bad_png, b, "image", "bad.png", "image/png", junk, sizeof(junk)) == 0);
    CHECK(mp_add_field(&mp_bad_png, b, "prompt", "edit") == 0);
    CHECK(mp_close(&mp_bad_png, b) == 0);
    TriPiImageEditRequest req;
    CHECK(tripi_image_edit_parse_multipart_edits(ct, mp_bad_png.buf, mp_bad_png.len, NULL,
                                                 &req, err, sizeof(err)) == TRIPI_IMGEDIT_OK);
    RefCodecCtx rctx;
    memset(&rctx, 0, sizeof(rctx));
    TriPiImageEditBackend be = make_ref_anima_backend(&rctx, true);
    TriPiImageEditExecOpts eopts;
    tripi_image_edit_exec_opts_default(&eopts);
    eopts.steps = 4;
    TriPiImageEditResult res;
    CHECK(tripi_image_edit_execute(&req, &be, &eopts, &res, err, sizeof(err))
          == TRIPI_IMGEDIT_ERR_INVALID_IMAGE);
    tripi_image_edit_result_free(&res);
    tripi_image_edit_request_free(&req);
    free(mp_bad_png.buf);

    /* 2b. Mask dimension mismatch (including EXIF-rotated 24x32->32x24 vs unrotated 24x32 mask) */
    uint8_t *img_24x32 = NULL, *mask_24x32 = NULL;
    size_t img_24x32_len = 0, mask_24x32_len = 0;
    CHECK(make_tile_rgb_png(24, 32, &img_24x32, &img_24x32_len, NULL) == 0);
    uint8_t mpx[24 * 32 * 4];
    memset(mpx, 0, sizeof(mpx));
    CHECK(tripi_png_encode_mem(mpx, 24, 32, 4, &mask_24x32, &mask_24x32_len) == 0);

    size_t rot_len = 0;
    uint8_t *img_rot6 = png_inject_exif_orientation(img_24x32, img_24x32_len, 6u, false, &rot_len);
    CHECK(img_rot6 != NULL);

    DynBuf mp_mm = {0};
    CHECK(mp_add_file(&mp_mm, b, "image", "rot.png", "image/png", img_rot6, rot_len) == 0);
    CHECK(mp_add_file(&mp_mm, b, "mask", "unrot.png", "image/png", mask_24x32, mask_24x32_len) == 0);
    CHECK(mp_add_field(&mp_mm, b, "prompt", "mismatch check") == 0);
    CHECK(mp_close(&mp_mm, b) == 0);
    CHECK(tripi_image_edit_parse_multipart_edits(ct, mp_mm.buf, mp_mm.len, NULL,
                                                 &req, err, sizeof(err)) == TRIPI_IMGEDIT_OK);
    CHECK(tripi_image_edit_execute(&req, &be, &eopts, &res, err, sizeof(err))
          == TRIPI_IMGEDIT_ERR_MASK_MISMATCH);
    tripi_image_edit_result_free(&res);
    tripi_image_edit_request_free(&req);
    free(mp_mm.buf);

    /* 2c. Matching rotated image + rotated mask (24x32 orient=6 -> upright 32x24 -> aligned 32x32) */
    size_t mrot_len = 0;
    uint8_t *mask_rot6 = png_inject_exif_orientation(mask_24x32, mask_24x32_len, 6u, false, &mrot_len);
    CHECK(mask_rot6 != NULL);

    DynBuf mp_rot_ok = {0};
    CHECK(mp_add_file(&mp_rot_ok, b, "image", "rot.png", "image/png", img_rot6, rot_len) == 0);
    CHECK(mp_add_file(&mp_rot_ok, b, "mask", "mrot.png", "image/png", mask_rot6, mrot_len) == 0);
    CHECK(mp_add_field(&mp_rot_ok, b, "prompt", "rotated edit") == 0);
    CHECK(mp_close(&mp_rot_ok, b) == 0);
    CHECK(tripi_image_edit_parse_multipart_edits(ct, mp_rot_ok.buf, mp_rot_ok.len, NULL,
                                                 &req, err, sizeof(err)) == TRIPI_IMGEDIT_OK);
    CHECK(tripi_image_edit_execute(&req, &be, &eopts, &res, err, sizeof(err)) == TRIPI_IMGEDIT_OK);
    CHECK(res.geometry.src_w == 32 && res.geometry.src_h == 24);
    CHECK(res.geometry.aligned_w == 32 && res.geometry.aligned_h == 32);
    CHECK(res.variants[0].width == 32 && res.variants[0].height == 32);
    tripi_image_edit_result_free(&res);

    /* 3. Cooperative should_cancel callback check */
    int cancel_calls = 0;
    TriPiImageEditExecOpts cb_opts = eopts;
    cb_opts.steps = 12;
    cb_opts.should_cancel = coop_cancel_cb;
    cb_opts.cancel_user = &cancel_calls;
    CHECK(tripi_image_edit_execute(&req, &be, &cb_opts, &res, err, sizeof(err))
          == TRIPI_IMGEDIT_ERR_CANCELLED);
    CHECK(res.cancelled == true && res.steps_executed < 12);
    tripi_image_edit_result_free(&res);
    tripi_image_edit_request_free(&req);
    free(mp_rot_ok.buf);

    /* 4. Malformed multipart headers & bad numeric/enum field rejections */
    const char *no_cd =
        "--EdgeBound42\r\n"
        "Content-Type: text/plain\r\n\r\n"
        "hello\r\n"
        "--EdgeBound42--\r\n";
    CHECK(tripi_multipart_parse(ct, (const uint8_t *)no_cd, strlen(no_cd), NULL, NULL,
                                err, sizeof(err)) == TRIPI_IMGEDIT_ERR_MULTIPART_SYNTAX);

    DynBuf bad_strength = {0};
    CHECK(mp_add_file(&bad_strength, b, "image", "a.png", "image/png", img_24x32, img_24x32_len) == 0);
    CHECK(mp_add_field(&bad_strength, b, "prompt", "ok") == 0);
    CHECK(mp_add_field(&bad_strength, b, "strength", "1.5") == 0);
    CHECK(mp_close(&bad_strength, b) == 0);
    CHECK(tripi_image_edit_parse_multipart_edits(ct, bad_strength.buf, bad_strength.len, NULL,
                                                 &req, err, sizeof(err))
          == TRIPI_IMGEDIT_ERR_INVALID_ARG);
    free(bad_strength.buf);

    DynBuf dup_prompt = {0};
    CHECK(mp_add_file(&dup_prompt, b, "image", "a.png", "image/png", img_24x32, img_24x32_len) == 0);
    CHECK(mp_add_field(&dup_prompt, b, "prompt", "one") == 0);
    CHECK(mp_add_field(&dup_prompt, b, "prompt", "two") == 0);
    CHECK(mp_close(&dup_prompt, b) == 0);
    CHECK(tripi_image_edit_parse_multipart_edits(ct, dup_prompt.buf, dup_prompt.len, NULL,
                                                 &req, err, sizeof(err))
          == TRIPI_IMGEDIT_ERR_MULTIPART_SYNTAX);
    free(dup_prompt.buf);

    DynBuf bad_rf = {0};
    CHECK(mp_add_file(&bad_rf, b, "image", "a.png", "image/png", img_24x32, img_24x32_len) == 0);
    CHECK(mp_add_field(&bad_rf, b, "prompt", "ok") == 0);
    CHECK(mp_add_field(&bad_rf, b, "response_format", "webp") == 0);
    CHECK(mp_close(&bad_rf, b) == 0);
    CHECK(tripi_image_edit_parse_multipart_edits(ct, bad_rf.buf, bad_rf.len, NULL,
                                                 &req, err, sizeof(err))
          == TRIPI_IMGEDIT_ERR_INVALID_ARG);
    free(bad_rf.buf);

    free(mask_rot6);
    free(img_rot6);
    free(mask_24x32);
    free(img_24x32);
    return 0;
}

/* ============================================================================
 * Test 9: Phase 2c Adversarial Hardening (DEFLATE Empty-Block Bomb, IDAT Peak
 *         Memory Budget, Part Content-Type CTL Rejection, RFC 2046 Boundary LWSP)
 * ============================================================================ */

static uint8_t *build_png_with_zlib(int w, int h, const uint8_t *zbuf, size_t zlen,
                                    size_t *out_len) {
    size_t total = 8u + 25u + (12u + zlen) + 12u;
    uint8_t *png = (uint8_t *)malloc(total);
    if (!png) return NULL;
    static const uint8_t sig[8] = { 137u, 80u, 78u, 71u, 13u, 10u, 26u, 10u };
    uint8_t *p = png;
    memcpy(p, sig, 8u); p += 8u;

    put_be32(p, 13u); p += 4u;
    uint8_t *cs = p;
    memcpy(p, "IHDR", 4u); p += 4u;
    put_be32(p, (uint32_t)w); p += 4u;
    put_be32(p, (uint32_t)h); p += 4u;
    *p++ = 8u; *p++ = 2u; *p++ = 0u; *p++ = 0u; *p++ = 0u;
    put_be32(p, test_crc32(cs, 17u)); p += 4u;

    put_be32(p, (uint32_t)zlen); p += 4u;
    cs = p;
    memcpy(p, "IDAT", 4u); p += 4u;
    memcpy(p, zbuf, zlen); p += zlen;
    put_be32(p, test_crc32(cs, 4u + zlen)); p += 4u;

    put_be32(p, 0u); p += 4u;
    memcpy(p, "IEND", 4u); p += 4u;
    put_be32(p, 0xAE426082u); p += 4u;

    *out_len = (size_t)(p - png);
    return png;
}

typedef struct {
    char   part0_body[256];
    size_t part0_len;
    char   part1_body[256];
    size_t part1_len;
    int    parts_ended;
} LwspCapture;

static TriPiImageEditError lwsp_on_data(const TriPiMultipartPartMeta *meta,
                                        const uint8_t *data, size_t len, void *user,
                                        char *err_buf, size_t err_cap) {
    (void)err_buf; (void)err_cap;
    LwspCapture *cap = (LwspCapture *)user;
    if (meta->part_index == 0u && cap->part0_len + len < sizeof(cap->part0_body)) {
        memcpy(cap->part0_body + cap->part0_len, data, len);
        cap->part0_len += len;
        cap->part0_body[cap->part0_len] = '\0';
    } else if (meta->part_index == 1u && cap->part1_len + len < sizeof(cap->part1_body)) {
        memcpy(cap->part1_body + cap->part1_len, data, len);
        cap->part1_len += len;
        cap->part1_body[cap->part1_len] = '\0';
    }
    return TRIPI_IMGEDIT_OK;
}

static TriPiImageEditError lwsp_on_end(const TriPiMultipartPartMeta *meta,
                                       uint64_t part_bytes, void *user,
                                       char *err_buf, size_t err_cap) {
    (void)meta; (void)part_bytes; (void)err_buf; (void)err_cap;
    LwspCapture *cap = (LwspCapture *)user;
    cap->parts_ended++;
    return TRIPI_IMGEDIT_OK;
}

static int test_phase2c_image_edit_hardening(void) {
    char err[256] = {0};
    TriPiImageEditLimits lim;
    tripi_image_edit_limits_default(&lim);

    /* 1. DEFLATE empty-block CPU bomb (fixed Huffman BTYPE=1: 200 empty blocks + 1 final block) */
    {
        uint8_t raw[4] = { 0u, 11u, 22u, 33u }; /* 1x1 RGB scanline */
        TestBitWriter bw;
        memset(&bw, 0, sizeof(bw));
        bw_push_bits(&bw, 0x78u, 8);
        bw_push_bits(&bw, 0x9Cu, 8);
        for (int b = 0; b < 200; b++) {
            bw_push_bits(&bw, 0u, 1); /* BFINAL=0 */
            bw_push_bits(&bw, 1u, 2); /* BTYPE=1 (fixed Huffman) */
            bw_emit_fixed_lit(&bw, 256); /* immediate EOB -> empty block! */
        }
        bw_push_bits(&bw, 1u, 1); /* BFINAL=1 */
        bw_push_bits(&bw, 1u, 2);
        for (size_t i = 0; i < sizeof(raw); i++) bw_emit_fixed_lit(&bw, raw[i]);
        bw_emit_fixed_lit(&bw, 256);
        bw_flush(&bw);
        size_t zlen = bw.len + 4u;
        uint8_t *zbuf = (uint8_t *)realloc(bw.buf, zlen);
        CHECK(zbuf != NULL);
        put_be32(zbuf + bw.len, test_adler32(raw, sizeof(raw)));

        size_t plen = 0u;
        uint8_t *png = build_png_with_zlib(1, 1, zbuf, zlen, &plen);
        CHECK(png != NULL);
        TriPiImageBuf decoded;
        CHECK(tripi_image_decode_png(png, plen, &lim, &decoded, err, sizeof(err))
              == TRIPI_IMGEDIT_ERR_INVALID_IMAGE);
        CHECK(strstr(err, "block") != NULL);
        free(png);
        free(zbuf);
    }

    /* 2. DEFLATE empty stored-block bomb (BTYPE=0: 100 zero-length stored blocks) */
    {
        uint8_t raw[4] = { 0u, 1u, 2u, 3u };
        size_t zlen = 2u + 100u * 5u + (5u + sizeof(raw)) + 4u;
        uint8_t *zbuf = (uint8_t *)malloc(zlen);
        CHECK(zbuf != NULL);
        size_t off = 0u;
        zbuf[off++] = 0x78u; zbuf[off++] = 0x01u;
        for (int b = 0; b < 100; b++) {
            zbuf[off++] = 0x00u; /* BFINAL=0, BTYPE=0 */
            zbuf[off++] = 0x00u; zbuf[off++] = 0x00u;
            zbuf[off++] = 0xFFu; zbuf[off++] = 0xFFu;
        }
        zbuf[off++] = 0x01u; /* BFINAL=1, BTYPE=0 */
        zbuf[off++] = 4u; zbuf[off++] = 0u;
        zbuf[off++] = (uint8_t)~4u; zbuf[off++] = 0xFFu;
        memcpy(zbuf + off, raw, sizeof(raw)); off += sizeof(raw);
        put_be32(zbuf + off, test_adler32(raw, sizeof(raw))); off += 4u;

        size_t plen = 0u;
        uint8_t *png = build_png_with_zlib(1, 1, zbuf, off, &plen);
        CHECK(png != NULL);
        TriPiImageBuf decoded;
        CHECK(tripi_image_decode_png(png, plen, &lim, &decoded, err, sizeof(err))
              == TRIPI_IMGEDIT_ERR_INVALID_IMAGE);
        free(png);
        free(zbuf);
    }

    /* 3. Include idat_total in decode_peak working-memory budget check */
    {
        /* 32x32 RGB PNG:
         *   raw_len  = 32 * (32*3 + 1) = 3104 bytes
         *   rgba     = 32 * 32 * 4     = 4096 bytes
         *   raw+rgba = 7200 bytes
         *   idat_total (stored zlib)   = 3115 bytes -> full peak = 10315 bytes! */
        uint8_t *png = NULL;
        size_t png_len = 0u;
        CHECK(make_tile_rgb_png(32, 32, &png, &png_len, NULL) == 0);

        TriPiImageEditLimits tight = lim;
        tight.max_working_mem_bytes = 8000u; /* > 7200 (raw+rgba), < 10315 (raw+rgba+idat)! */
        TriPiImageBuf decoded;
        CHECK(tripi_image_decode_png(png, png_len, &tight, &decoded, err, sizeof(err))
              == TRIPI_IMGEDIT_ERR_MEMORY_BUDGET);
        CHECK(strstr(err, "IDAT") != NULL);

        /* With enough headroom for raw + rgba + idat_total, decode succeeds */
        tight.max_working_mem_bytes = 12000u;
        CHECK(tripi_image_decode_png(png, png_len, &tight, &decoded, err, sizeof(err))
              == TRIPI_IMGEDIT_OK);
        tripi_image_buf_free(&decoded);
        free(png);
    }

    /* 4. Reject control characters (< 0x20, 0x7F) in part Content-Type */
    {
        const char *ct = "multipart/form-data; boundary=CtlBound";
        const char bad_ct_del[] =
            "--CtlBound\r\n"
            "Content-Disposition: form-data; name=\"prompt\"\r\n"
            "Content-Type: text/plain\x7F\r\n\r\n"
            "hi\r\n"
            "--CtlBound--\r\n";
        CHECK(tripi_multipart_parse(ct, (const uint8_t *)bad_ct_del, sizeof(bad_ct_del) - 1u,
                                    NULL, NULL, err, sizeof(err))
              == TRIPI_IMGEDIT_ERR_MULTIPART_SYNTAX);

        const char bad_ct_ctl[] =
            "--CtlBound\r\n"
            "Content-Disposition: form-data; name=\"prompt\"\r\n"
            "Content-Type: text/\x07plain\r\n\r\n"
            "hi\r\n"
            "--CtlBound--\r\n";
        CHECK(tripi_multipart_parse(ct, (const uint8_t *)bad_ct_ctl, sizeof(bad_ct_ctl) - 1u,
                                    NULL, NULL, err, sizeof(err))
              == TRIPI_IMGEDIT_ERR_MULTIPART_SYNTAX);

        const char bad_ct_tab[] =
            "--CtlBound\r\n"
            "Content-Disposition: form-data; name=\"prompt\"\r\n"
            "Content-Type: text/\tplain\r\n\r\n"
            "hi\r\n"
            "--CtlBound--\r\n";
        CHECK(tripi_multipart_parse(ct, (const uint8_t *)bad_ct_tab, sizeof(bad_ct_tab) - 1u,
                                    NULL, NULL, err, sizeof(err))
              == TRIPI_IMGEDIT_ERR_MULTIPART_SYNTAX);
    }

    /* 5. RFC 2046 trailing linear whitespace (SP/HTAB) after multipart boundary delimiters
     *    + false-match body preservation under both bulk and 1-byte streaming feeds */
    {
        const char *ct = "multipart/form-data; boundary=LwspBound";
        /* Part 0 body deliberately contains false boundary matches with trailing LWSP + non-CRLF
         * and "\r\n--LwspBound  \r" followed immediately by a real boundary with SP/HTAB LWSP! */
        const char wire[] =
            "preamble text\r\n"
            "--LwspBound   \t \r\n"
            "Content-Disposition: form-data; name=\"p0\"\r\n\r\n"
            "head\r\n--LwspBound   XYZ\r\n--LwspBound\t \r"
            "\r\n--LwspBound \t  \r\n"
            "Content-Disposition: form-data; name=\"p1\"\r\n\r\n"
            "second-part-ok"
            "\r\n--LwspBound--\r\n";
        const char *expect_p0 = "head\r\n--LwspBound   XYZ\r\n--LwspBound\t \r";
        const char *expect_p1 = "second-part-ok";

        /* 5a. One-shot parse (4 KiB chunks) */
        LwspCapture cap1;
        memset(&cap1, 0, sizeof(cap1));
        TriPiMultipartCallbacks cbs = { NULL, lwsp_on_data, lwsp_on_end, &cap1 };
        CHECK(tripi_multipart_parse(ct, (const uint8_t *)wire, sizeof(wire) - 1u,
                                    NULL, &cbs, err, sizeof(err)) == TRIPI_IMGEDIT_OK);
        CHECK(cap1.parts_ended == 2);
        CHECK(strcmp(cap1.part0_body, expect_p0) == 0);
        CHECK(strcmp(cap1.part1_body, expect_p1) == 0);

        /* 5b. 1-byte-at-a-time streaming feed + opening boundary without preamble */
        const char wire_nopre[] =
            "--LwspBound \t\r\n"
            "Content-Disposition: form-data; name=\"p0\"\r\n\r\n"
            "head\r\n--LwspBound   XYZ\r\n--LwspBound\t \r"
            "\r\n--LwspBound\t   \r\n"
            "Content-Disposition: form-data; name=\"p1\"\r\n\r\n"
            "second-part-ok"
            "\r\n--LwspBound--\r\n";
        LwspCapture cap2;
        memset(&cap2, 0, sizeof(cap2));
        cbs.user = &cap2;
        TriPiImageEditError ierr = TRIPI_IMGEDIT_OK;
        TriPiMultipartParser *mp = tripi_multipart_init(ct, NULL, &cbs, &ierr, err, sizeof(err));
        CHECK(mp != NULL && ierr == TRIPI_IMGEDIT_OK);
        for (size_t i = 0u; i < sizeof(wire_nopre) - 1u; i++) {
            CHECK(tripi_multipart_feed(mp, (const uint8_t *)&wire_nopre[i], 1u, err, sizeof(err))
                  == TRIPI_IMGEDIT_OK);
        }
        CHECK(tripi_multipart_finish(mp, err, sizeof(err)) == TRIPI_IMGEDIT_OK);
        CHECK(cap2.parts_ended == 2);
        CHECK(strcmp(cap2.part0_body, expect_p0) == 0);
        CHECK(strcmp(cap2.part1_body, expect_p1) == 0);
        tripi_multipart_destroy(mp);
    }

    return 0;
}

/* ============================================================================
 * Phase 5C Helpers: Pure-C SafeTensors Tiny-Checkpoint Builder (BF16/F32/I64)
 * ============================================================================ */

typedef enum {
    STB_F32  = 0,
    STB_BF16 = 1,
    STB_I64  = 2
} StbDtype;

typedef struct {
    char      name[192];
    StbDtype  dtype;
    int       ndims;
    uint64_t  dims[5];
    uint64_t  off0;
    uint64_t  off1;
} StbEntry;

typedef struct {
    StbEntry *entries;
    size_t    n_entries;
    size_t    cap_entries;
    uint8_t  *data;
    size_t    data_len;
    size_t    data_cap;
    uint64_t  rng_state;
} StbBuilder;

static void stb_init(StbBuilder *b, uint64_t seed) {
    memset(b, 0, sizeof(*b));
    b->rng_state = seed ? seed : 0x517CC1B727220A95ULL;
}

static void stb_free(StbBuilder *b) {
    if (!b) return;
    free(b->entries);
    free(b->data);
    memset(b, 0, sizeof(*b));
}

static float stb_rand_small(StbBuilder *b, float scale) {
    uint64_t z = (b->rng_state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31);
    double u = ((double)(z >> 11) / 9007199254740992.0) * 2.0 - 1.0;
    return (float)(u * (double)scale);
}

static uint16_t stb_f32_to_bf16(float f) {
    uint32_t u = 0u;
    memcpy(&u, &f, sizeof(u));
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

static int stb_add_raw(StbBuilder *b, const char *name, StbDtype dt,
                       int ndims, const uint64_t *dims, const void *payload, size_t nbytes) {
    if (b->n_entries == b->cap_entries) {
        size_t nc = b->cap_entries ? b->cap_entries * 2u : 128u;
        StbEntry *ne = (StbEntry *)realloc(b->entries, nc * sizeof(StbEntry));
        if (!ne) return -1;
        b->entries = ne;
        b->cap_entries = nc;
    }
    if (b->data_len + nbytes > b->data_cap) {
        size_t nc = b->data_cap ? b->data_cap * 2u : 65536u;
        while (nc < b->data_len + nbytes) nc *= 2u;
        uint8_t *nd = (uint8_t *)realloc(b->data, nc);
        if (!nd) return -1;
        b->data = nd;
        b->data_cap = nc;
    }
    StbEntry *e = &b->entries[b->n_entries++];
    memset(e, 0, sizeof(*e));
    (void)snprintf(e->name, sizeof(e->name), "%s", name);
    e->dtype = dt;
    e->ndims = ndims;
    for (int i = 0; i < ndims && i < 5; i++) e->dims[i] = dims[i];
    e->off0 = b->data_len;
    e->off1 = b->data_len + nbytes;
    if (nbytes > 0u) memcpy(b->data + b->data_len, payload, nbytes);
    b->data_len += nbytes;
    return 0;
}

static int stb_add_float_tensor(StbBuilder *b, const char *name, StbDtype dt,
                                int ndims, const uint64_t *dims,
                                const float *vals_opt, float fill_const, float rand_scale) {
    size_t n = 1u;
    for (int i = 0; i < ndims; i++) n *= (size_t)dims[i];
    size_t elem_b = (dt == STB_BF16) ? 2u : 4u;
    uint8_t *tmp = (uint8_t *)malloc(n * elem_b);
    if (!tmp) return -1;
    for (size_t i = 0; i < n; i++) {
        float v = vals_opt ? vals_opt[i]
                           : (rand_scale > 0.0f ? (fill_const + stb_rand_small(b, rand_scale)) : fill_const);
        if (dt == STB_BF16) {
            uint16_t bf = stb_f32_to_bf16(v);
            memcpy(tmp + i * 2u, &bf, 2u);
        } else {
            memcpy(tmp + i * 4u, &v, 4u);
        }
    }
    int rc = stb_add_raw(b, name, dt, ndims, dims, tmp, n * elem_b);
    free(tmp);
    return rc;
}

static int stb_write_file(const StbBuilder *b, const char *path) {
    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 8192u);
    tripi_jb_putc(&jb, '{');
    for (size_t i = 0; i < b->n_entries; i++) {
        const StbEntry *e = &b->entries[i];
        if (i > 0u) tripi_jb_putc(&jb, ',');
        tripi_jb_cstr(&jb, e->name);
        const char *dts = (e->dtype == STB_BF16) ? "BF16" : ((e->dtype == STB_I64) ? "I64" : "F32");
        tripi_jb_printf(&jb, ":{\"dtype\":\"%s\",\"shape\":[", dts);
        for (int d = 0; d < e->ndims; d++) {
            if (d > 0) tripi_jb_putc(&jb, ',');
            tripi_jb_printf(&jb, "%" PRIu64, e->dims[d]);
        }
        tripi_jb_printf(&jb, "],\"data_offsets\":[%" PRIu64 ",%" PRIu64 "]}", e->off0, e->off1);
    }
    tripi_jb_putc(&jb, '}');

    FILE *fp = fopen(path, "wb");
    if (!fp) { tripi_jb_free(&jb); return -1; }
    uint64_t hlen = (uint64_t)jb.len;
    bool ok = (fwrite(&hlen, 8u, 1u, fp) == 1u) &&
              (fwrite(jb.buf, 1u, jb.len, fp) == jb.len) &&
              (b->data_len == 0u || fwrite(b->data, 1u, b->data_len, fp) == b->data_len);
    fclose(fp);
    tripi_jb_free(&jb);
    return ok ? 0 : -1;
}

/* ============================================================================
 * Wan 2.1 Tiny-Checkpoint Builder (EXACT 194-key schema: 106 dec + 2 pq + 84 enc + 2 q)
 * ============================================================================ */

static int stb_add_wan_resblock(StbBuilder *b, const char *pfx, int in_ch, int out_ch, StbDtype dt) {
    char k[192];
    uint64_t d_n1[4] = { (uint64_t)in_ch, 1u, 1u, 1u };
    uint64_t d_c1[5] = { (uint64_t)out_ch, (uint64_t)in_ch, 3u, 3u, 3u };
    uint64_t d_b1[1] = { (uint64_t)out_ch };
    uint64_t d_n2[4] = { (uint64_t)out_ch, 1u, 1u, 1u };
    uint64_t d_c2[5] = { (uint64_t)out_ch, (uint64_t)out_ch, 3u, 3u, 3u };

    snprintf(k, sizeof(k), "%s.norm1.gamma", pfx);
    if (stb_add_float_tensor(b, k, dt, 4, d_n1, NULL, 1.0f, 0.05f) != 0) return -1;
    snprintf(k, sizeof(k), "%s.conv1.weight", pfx);
    if (stb_add_float_tensor(b, k, dt, 5, d_c1, NULL, 0.0f, 0.08f) != 0) return -1;
    snprintf(k, sizeof(k), "%s.conv1.bias", pfx);
    if (stb_add_float_tensor(b, k, dt, 1, d_b1, NULL, 0.0f, 0.02f) != 0) return -1;
    snprintf(k, sizeof(k), "%s.norm2.gamma", pfx);
    if (stb_add_float_tensor(b, k, dt, 4, d_n2, NULL, 1.0f, 0.05f) != 0) return -1;
    snprintf(k, sizeof(k), "%s.conv2.weight", pfx);
    if (stb_add_float_tensor(b, k, dt, 5, d_c2, NULL, 0.0f, 0.08f) != 0) return -1;
    snprintf(k, sizeof(k), "%s.conv2.bias", pfx);
    if (stb_add_float_tensor(b, k, dt, 1, d_b1, NULL, 0.0f, 0.02f) != 0) return -1;

    if (in_ch != out_ch) {
        uint64_t d_sc[5] = { (uint64_t)out_ch, (uint64_t)in_ch, 1u, 1u, 1u };
        snprintf(k, sizeof(k), "%s.conv_shortcut.weight", pfx);
        if (stb_add_float_tensor(b, k, dt, 5, d_sc, NULL, 0.0f, 0.10f) != 0) return -1;
        snprintf(k, sizeof(k), "%s.conv_shortcut.bias", pfx);
        if (stb_add_float_tensor(b, k, dt, 1, d_b1, NULL, 0.0f, 0.02f) != 0) return -1;
    }
    return 0;
}

static int stb_add_wan_attn(StbBuilder *b, const char *pfx, int dim, StbDtype dt) {
    char k[192];
    uint64_t d_ng[3]  = { (uint64_t)dim, 1u, 1u };
    uint64_t d_qkv[4] = { (uint64_t)(3 * dim), (uint64_t)dim, 1u, 1u };
    uint64_t d_qb[1]  = { (uint64_t)(3 * dim) };
    uint64_t d_pr[4]  = { (uint64_t)dim, (uint64_t)dim, 1u, 1u };
    uint64_t d_pb[1]  = { (uint64_t)dim };

    snprintf(k, sizeof(k), "%s.norm.gamma", pfx);
    if (stb_add_float_tensor(b, k, dt, 3, d_ng, NULL, 1.0f, 0.02f) != 0) return -1;
    snprintf(k, sizeof(k), "%s.to_qkv.weight", pfx);
    if (stb_add_float_tensor(b, k, dt, 4, d_qkv, NULL, 0.0f, 0.08f) != 0) return -1;
    snprintf(k, sizeof(k), "%s.to_qkv.bias", pfx);
    if (stb_add_float_tensor(b, k, dt, 1, d_qb, NULL, 0.0f, 0.01f) != 0) return -1;
    snprintf(k, sizeof(k), "%s.proj.weight", pfx);
    if (stb_add_float_tensor(b, k, dt, 4, d_pr, NULL, 0.0f, 0.08f) != 0) return -1;
    snprintf(k, sizeof(k), "%s.proj.bias", pfx);
    if (stb_add_float_tensor(b, k, dt, 1, d_pb, NULL, 0.0f, 0.01f) != 0) return -1;
    return 0;
}

static int build_tiny_wan21_vae_safetensors(const char *path, StbDtype dt,
                                            bool include_encoder, bool omit_quant_bias,
                                            size_t *out_n_tensors) {
    const int d0 = 4, d1 = 8, d2 = 16;
    StbBuilder b;
    stb_init(&b, 0xA11A2101ULL);

    /* Decoder (106 keys) + post_quant_conv (2 keys) = 108 keys */
    {
        uint64_t d_pq[5] = { 16u, 16u, 1u, 1u, 1u }, d_pqb[1] = { 16u };
        uint64_t d_ci[5] = { (uint64_t)d2, 16u, 3u, 3u, 3u }, d_cib[1] = { (uint64_t)d2 };
        if (stb_add_float_tensor(&b, "post_quant_conv.weight", dt, 5, d_pq, NULL, 0.0f, 0.15f) != 0 ||
            stb_add_float_tensor(&b, "post_quant_conv.bias", dt, 1, d_pqb, NULL, 0.0f, 0.02f) != 0 ||
            stb_add_float_tensor(&b, "decoder.conv_in.weight", dt, 5, d_ci, NULL, 0.0f, 0.10f) != 0 ||
            stb_add_float_tensor(&b, "decoder.conv_in.bias", dt, 1, d_cib, NULL, 0.0f, 0.02f) != 0 ||
            stb_add_wan_resblock(&b, "decoder.mid_block.resnets.0", d2, d2, dt) != 0 ||
            stb_add_wan_attn(&b, "decoder.mid_block.attentions.0", d2, dt) != 0 ||
            stb_add_wan_resblock(&b, "decoder.mid_block.resnets.1", d2, d2, dt) != 0) {
            stb_free(&b); return -1;
        }
        const int up_in[4]   = { d2, d1, d1, d0 };
        const int up_out[4]  = { d2, d2, d1, d0 };
        const int up_next[4] = { d1, d1, d0,  0 };
        for (int u = 0; u < 4; u++) {
            int cur = up_in[u];
            for (int r = 0; r < 3; r++) {
                char pfx[128];
                snprintf(pfx, sizeof(pfx), "decoder.up_blocks.%d.resnets.%d", u, r);
                if (stb_add_wan_resblock(&b, pfx, cur, up_out[u], dt) != 0) { stb_free(&b); return -1; }
                cur = up_out[u];
            }
            if (u < 3) {
                char kw[160], kb[160];
                uint64_t duw[4] = { (uint64_t)up_next[u], (uint64_t)up_out[u], 3u, 3u };
                uint64_t dub[1] = { (uint64_t)up_next[u] };
                snprintf(kw, sizeof(kw), "decoder.up_blocks.%d.upsamplers.0.resample.1.weight", u);
                snprintf(kb, sizeof(kb), "decoder.up_blocks.%d.upsamplers.0.resample.1.bias", u);
                if (stb_add_float_tensor(&b, kw, dt, 4, duw, NULL, 0.0f, 0.10f) != 0 ||
                    stb_add_float_tensor(&b, kb, dt, 1, dub, NULL, 0.0f, 0.02f) != 0) {
                    stb_free(&b); return -1;
                }
                /* Include decoder upsampler time_conv on u=0,1 (exact 106 decoder keys) */
                if (u < 2) {
                    uint64_t dtw[5] = { (uint64_t)(2 * up_out[u]), (uint64_t)up_out[u], 3u, 1u, 1u };
                    uint64_t dtb[1] = { (uint64_t)(2 * up_out[u]) };
                    snprintf(kw, sizeof(kw), "decoder.up_blocks.%d.upsamplers.0.time_conv.weight", u);
                    snprintf(kb, sizeof(kb), "decoder.up_blocks.%d.upsamplers.0.time_conv.bias", u);
                    if (stb_add_float_tensor(&b, kw, dt, 5, dtw, NULL, 0.0f, 0.05f) != 0 ||
                        stb_add_float_tensor(&b, kb, dt, 1, dtb, NULL, 0.0f, 0.01f) != 0) {
                        stb_free(&b); return -1;
                    }
                }
            }
        }
        uint64_t d_no[4] = { (uint64_t)d0, 1u, 1u, 1u };
        uint64_t d_co[5] = { 3u, (uint64_t)d0, 3u, 3u, 3u }, d_cob[1] = { 3u };
        if (stb_add_float_tensor(&b, "decoder.norm_out.gamma", dt, 4, d_no, NULL, 1.0f, 0.05f) != 0 ||
            stb_add_float_tensor(&b, "decoder.conv_out.weight", dt, 5, d_co, NULL, 0.0f, 0.12f) != 0 ||
            stb_add_float_tensor(&b, "decoder.conv_out.bias", dt, 1, d_cob, NULL, 0.0f, 0.02f) != 0) {
            stb_free(&b); return -1;
        }
    }

    /* Encoder (84 keys) + quant_conv (2 keys) = 86 keys (total = 194 keys) */
    if (include_encoder) {
        uint64_t d_eci[5] = { (uint64_t)d0, 3u, 3u, 3u, 3u }, d_ecib[1] = { (uint64_t)d0 };
        if (stb_add_float_tensor(&b, "encoder.conv_in.weight", dt, 5, d_eci, NULL, 0.0f, 0.15f) != 0 ||
            stb_add_float_tensor(&b, "encoder.conv_in.bias", dt, 1, d_ecib, NULL, 0.0f, 0.02f) != 0) {
            stb_free(&b); return -1;
        }

        const int res_idx[8] = { 0, 1, 3, 4, 6, 7, 9, 10 };
        const int res_in[8]  = { d0, d0, d0, d1, d1, d2, d2, d2 };
        const int res_out[8] = { d0, d0, d1, d1, d2, d2, d2, d2 };
        for (int i = 0; i < 8; i++) {
            char pfx[128];
            snprintf(pfx, sizeof(pfx), "encoder.down_blocks.%d", res_idx[i]);
            if (stb_add_wan_resblock(&b, pfx, res_in[i], res_out[i], dt) != 0) { stb_free(&b); return -1; }
        }

        const int down_idx[3] = { 2, 5, 8 };
        const int down_ch[3]  = { d0, d1, d2 };
        for (int i = 0; i < 3; i++) {
            char kw[160], kb[160];
            uint64_t drw[4] = { (uint64_t)down_ch[i], (uint64_t)down_ch[i], 3u, 3u };
            uint64_t drb[1] = { (uint64_t)down_ch[i] };
            snprintf(kw, sizeof(kw), "encoder.down_blocks.%d.resample.1.weight", down_idx[i]);
            snprintf(kb, sizeof(kb), "encoder.down_blocks.%d.resample.1.bias", down_idx[i]);
            if (stb_add_float_tensor(&b, kw, dt, 4, drw, NULL, 0.0f, 0.12f) != 0 ||
                stb_add_float_tensor(&b, kb, dt, 1, drb, NULL, 0.0f, 0.02f) != 0) {
                stb_free(&b); return -1;
            }
            if (i > 0) {
                uint64_t dtw[5] = { (uint64_t)down_ch[i], (uint64_t)down_ch[i], 3u, 1u, 1u };
                snprintf(kw, sizeof(kw), "encoder.down_blocks.%d.time_conv.weight", down_idx[i]);
                snprintf(kb, sizeof(kb), "encoder.down_blocks.%d.time_conv.bias", down_idx[i]);
                if (stb_add_float_tensor(&b, kw, dt, 5, dtw, NULL, 0.0f, 0.05f) != 0 ||
                    stb_add_float_tensor(&b, kb, dt, 1, drb, NULL, 0.0f, 0.01f) != 0) {
                    stb_free(&b); return -1;
                }
            }
        }

        uint64_t d_eno[4] = { (uint64_t)d2, 1u, 1u, 1u };
        uint64_t d_eco[5] = { 32u, (uint64_t)d2, 3u, 3u, 3u }, d_ecob[1] = { 32u };
        uint64_t d_qc[5]  = { 32u, 32u, 1u, 1u, 1u },          d_qcb[1]  = { 32u };
        if (stb_add_wan_resblock(&b, "encoder.mid_block.resnets.0", d2, d2, dt) != 0 ||
            stb_add_wan_attn(&b, "encoder.mid_block.attentions.0", d2, dt) != 0 ||
            stb_add_wan_resblock(&b, "encoder.mid_block.resnets.1", d2, d2, dt) != 0 ||
            stb_add_float_tensor(&b, "encoder.norm_out.gamma", dt, 4, d_eno, NULL, 1.0f, 0.05f) != 0 ||
            stb_add_float_tensor(&b, "encoder.conv_out.weight", dt, 5, d_eco, NULL, 0.0f, 0.12f) != 0 ||
            stb_add_float_tensor(&b, "encoder.conv_out.bias", dt, 1, d_ecob, NULL, 0.0f, 0.02f) != 0 ||
            stb_add_float_tensor(&b, "quant_conv.weight", dt, 5, d_qc, NULL, 0.0f, 0.15f) != 0) {
            stb_free(&b); return -1;
        }
        if (!omit_quant_bias) {
            if (stb_add_float_tensor(&b, "quant_conv.bias", dt, 1, d_qcb, NULL, 0.0f, 0.02f) != 0) {
                stb_free(&b); return -1;
            }
        }
    }

    if (out_n_tensors) *out_n_tensors = b.n_entries;
    int rc = stb_write_file(&b, path);
    stb_free(&b);
    return rc;
}

/* ============================================================================
 * FLUX.2 Tiny-Checkpoint Builder (EXACT 251-key schema: 138 dec + 2 pq + 106 enc + 2 q + 3 bn)
 * ============================================================================ */

static int stb_add_flux2_gn(StbBuilder *b, const char *pfx, int ch, StbDtype dt) {
    char k[192];
    uint64_t d[1] = { (uint64_t)ch };
    snprintf(k, sizeof(k), "%s.weight", pfx);
    if (stb_add_float_tensor(b, k, dt, 1, d, NULL, 1.0f, 0.05f) != 0) return -1;
    snprintf(k, sizeof(k), "%s.bias", pfx);
    if (stb_add_float_tensor(b, k, dt, 1, d, NULL, 0.0f, 0.02f) != 0) return -1;
    return 0;
}

static int stb_add_flux2_conv(StbBuilder *b, const char *pfx, int out_ch, int in_ch, int ksz,
                              bool linear_2d, StbDtype dt) {
    char k[192];
    uint64_t db[1] = { (uint64_t)out_ch };
    snprintf(k, sizeof(k), "%s.weight", pfx);
    if (linear_2d) {
        uint64_t dw[2] = { (uint64_t)out_ch, (uint64_t)in_ch };
        if (stb_add_float_tensor(b, k, dt, 2, dw, NULL, 0.0f, 0.09f) != 0) return -1;
    } else {
        uint64_t dw[4] = { (uint64_t)out_ch, (uint64_t)in_ch, (uint64_t)ksz, (uint64_t)ksz };
        if (stb_add_float_tensor(b, k, dt, 4, dw, NULL, 0.0f, 0.09f) != 0) return -1;
    }
    snprintf(k, sizeof(k), "%s.bias", pfx);
    if (stb_add_float_tensor(b, k, dt, 1, db, NULL, 0.0f, 0.02f) != 0) return -1;
    return 0;
}

static int stb_add_flux2_resblock(StbBuilder *b, const char *pfx, int in_ch, int out_ch, StbDtype dt) {
    char sub[192];
    snprintf(sub, sizeof(sub), "%s.norm1", pfx);
    if (stb_add_flux2_gn(b, sub, in_ch, dt) != 0) return -1;
    snprintf(sub, sizeof(sub), "%s.conv1", pfx);
    if (stb_add_flux2_conv(b, sub, out_ch, in_ch, 3, false, dt) != 0) return -1;
    snprintf(sub, sizeof(sub), "%s.norm2", pfx);
    if (stb_add_flux2_gn(b, sub, out_ch, dt) != 0) return -1;
    snprintf(sub, sizeof(sub), "%s.conv2", pfx);
    if (stb_add_flux2_conv(b, sub, out_ch, out_ch, 3, false, dt) != 0) return -1;
    if (in_ch != out_ch) {
        snprintf(sub, sizeof(sub), "%s.conv_shortcut", pfx);
        if (stb_add_flux2_conv(b, sub, out_ch, in_ch, 1, false, dt) != 0) return -1;
    }
    return 0;
}

static int stb_add_flux2_attn(StbBuilder *b, const char *pfx, int ch, StbDtype dt) {
    char sub[192];
    snprintf(sub, sizeof(sub), "%s.group_norm", pfx);
    if (stb_add_flux2_gn(b, sub, ch, dt) != 0) return -1;
    snprintf(sub, sizeof(sub), "%s.to_q", pfx);
    if (stb_add_flux2_conv(b, sub, ch, ch, 1, true, dt) != 0) return -1;
    snprintf(sub, sizeof(sub), "%s.to_k", pfx);
    if (stb_add_flux2_conv(b, sub, ch, ch, 1, true, dt) != 0) return -1;
    snprintf(sub, sizeof(sub), "%s.to_v", pfx);
    if (stb_add_flux2_conv(b, sub, ch, ch, 1, true, dt) != 0) return -1;
    snprintf(sub, sizeof(sub), "%s.to_out.0", pfx);
    if (stb_add_flux2_conv(b, sub, ch, ch, 1, true, dt) != 0) return -1;
    return 0;
}

static void make_tiny_flux2_cfg(TriPiIdeogram4Config *cfg) {
    tripi_i4_config_default(cfg);
    cfg->emb_dim               = 64;
    cfg->num_layers            = 1;
    cfg->num_heads             = 2;
    cfg->intermediate_size     = 128;
    cfg->adaln_dim             = 32;
    cfg->ae_channels           = 32;
    cfg->patch_size            = 2;
    cfg->in_channels           = 128;
    cfg->ae_scale_factor       = 8;
    cfg->qwen_hidden_size      = 16;
    cfg->num_activation_layers = 2;
    cfg->llm_features_dim      = 32;
    cfg->mrope_section[0]      = 6;
    cfg->mrope_section[1]      = 5;
    cfg->mrope_section[2]      = 5;
    cfg->vae_ch                = 4;
    cfg->vae_ch_mult[0]        = 1;
    cfg->vae_ch_mult[1]        = 2;
    cfg->vae_ch_mult[2]        = 4;
    cfg->vae_ch_mult[3]        = 4;
    cfg->vae_num_res_blocks    = 2;
    cfg->vae_num_groups        = 4;
}

static int build_tiny_flux2_vae_safetensors(const char *path, StbDtype dt,
                                            bool include_encoder, bool omit_mid_v,
                                            float out_bn_mean[128], float out_bn_var[128],
                                            size_t *out_n_tensors) {
    TriPiIdeogram4Config cfg;
    make_tiny_flux2_cfg(&cfg);
    const int ch = cfg.vae_ch;
    const int zc = cfg.ae_channels;

    StbBuilder b;
    stb_init(&b, 0xF1002202ULL);

    /* Decoder (138 keys) + post_quant_conv (2 keys) */
    int block_in = ch * cfg.vae_ch_mult[3];
    if (stb_add_flux2_conv(&b, "post_quant_conv", zc, zc, 1, false, dt) != 0 ||
        stb_add_flux2_conv(&b, "decoder.conv_in", block_in, zc, 3, false, dt) != 0 ||
        stb_add_flux2_resblock(&b, "decoder.mid_block.resnets.0", block_in, block_in, dt) != 0 ||
        stb_add_flux2_attn(&b, "decoder.mid_block.attentions.0", block_in, dt) != 0 ||
        stb_add_flux2_resblock(&b, "decoder.mid_block.resnets.1", block_in, block_in, dt) != 0) {
        stb_free(&b); return -1;
    }
    for (int lv = 3; lv >= 0; lv--) {
        int diff_idx = 3 - lv;
        int block_out = ch * cfg.vae_ch_mult[lv];
        int nb = cfg.vae_num_res_blocks + 1;
        for (int bi = 0; bi < nb; bi++) {
            char pfx[128];
            snprintf(pfx, sizeof(pfx), "decoder.up_blocks.%d.resnets.%d", diff_idx, bi);
            if (stb_add_flux2_resblock(&b, pfx, block_in, block_out, dt) != 0) { stb_free(&b); return -1; }
            block_in = block_out;
        }
        if (lv != 0) {
            char pfx[128];
            snprintf(pfx, sizeof(pfx), "decoder.up_blocks.%d.upsamplers.0.conv", diff_idx);
            if (stb_add_flux2_conv(&b, pfx, block_in, block_in, 3, false, dt) != 0) { stb_free(&b); return -1; }
        }
    }
    if (stb_add_flux2_gn(&b, "decoder.conv_norm_out", block_in, dt) != 0 ||
        stb_add_flux2_conv(&b, "decoder.conv_out", 3, block_in, 3, false, dt) != 0) {
        stb_free(&b); return -1;
    }

    /* BatchNorm stats (3 keys: running_mean[128], running_var[128], num_batches_tracked I64[]) */
    float bm[128], bv[128];
    for (int i = 0; i < 128; i++) {
        bm[i] = -0.35f + 0.006f * (float)i;
        bv[i] = 0.50f + 0.015f * (float)(i % 19);
    }
    if (out_bn_mean) memcpy(out_bn_mean, bm, sizeof(bm));
    if (out_bn_var)  memcpy(out_bn_var,  bv, sizeof(bv));
    uint64_t dbn[1] = { 128u };
    int64_t nbt = 1024;
    if (stb_add_float_tensor(&b, "bn.running_mean", dt, 1, dbn, bm, 0.0f, 0.0f) != 0 ||
        stb_add_float_tensor(&b, "bn.running_var",  dt, 1, dbn, bv, 0.0f, 0.0f) != 0 ||
        stb_add_raw(&b, "bn.num_batches_tracked", STB_I64, 0, NULL, &nbt, sizeof(nbt)) != 0) {
        stb_free(&b); return -1;
    }

    /* Encoder (106 keys) + quant_conv (2 keys) -> total 251 keys */
    if (include_encoder) {
        int enc_in = ch * cfg.vae_ch_mult[0];
        if (stb_add_flux2_conv(&b, "encoder.conv_in", enc_in, 3, 3, false, dt) != 0) {
            stb_free(&b); return -1;
        }
        for (int lv = 0; lv < 4; lv++) {
            int enc_out = ch * cfg.vae_ch_mult[lv];
            for (int bi = 0; bi < cfg.vae_num_res_blocks; bi++) {
                char pfx[128];
                snprintf(pfx, sizeof(pfx), "encoder.down_blocks.%d.resnets.%d", lv, bi);
                if (stb_add_flux2_resblock(&b, pfx, enc_in, enc_out, dt) != 0) { stb_free(&b); return -1; }
                enc_in = enc_out;
            }
            if (lv < 3) {
                char pfx[128];
                snprintf(pfx, sizeof(pfx), "encoder.down_blocks.%d.downsamplers.0.conv", lv);
                if (stb_add_flux2_conv(&b, pfx, enc_in, enc_in, 3, false, dt) != 0) { stb_free(&b); return -1; }
            }
        }
        if (stb_add_flux2_resblock(&b, "encoder.mid_block.resnets.0", enc_in, enc_in, dt) != 0) {
            stb_free(&b); return -1;
        }
        if (stb_add_flux2_gn(&b, "encoder.mid_block.attentions.0.group_norm", enc_in, dt) != 0 ||
            stb_add_flux2_conv(&b, "encoder.mid_block.attentions.0.to_q", enc_in, enc_in, 1, true, dt) != 0 ||
            stb_add_flux2_conv(&b, "encoder.mid_block.attentions.0.to_k", enc_in, enc_in, 1, true, dt) != 0 ||
            (!omit_mid_v && stb_add_flux2_conv(&b, "encoder.mid_block.attentions.0.to_v", enc_in, enc_in, 1, true, dt) != 0) ||
            stb_add_flux2_conv(&b, "encoder.mid_block.attentions.0.to_out.0", enc_in, enc_in, 1, true, dt) != 0 ||
            stb_add_flux2_resblock(&b, "encoder.mid_block.resnets.1", enc_in, enc_in, dt) != 0 ||
            stb_add_flux2_gn(&b, "encoder.conv_norm_out", enc_in, dt) != 0 ||
            stb_add_flux2_conv(&b, "encoder.conv_out", 2 * zc, enc_in, 3, false, dt) != 0 ||
            stb_add_flux2_conv(&b, "quant_conv", 2 * zc, 2 * zc, 1, false, dt) != 0) {
            stb_free(&b); return -1;
        }
    }

    if (out_n_tensors) *out_n_tensors = b.n_entries;
    int rc = stb_write_file(&b, path);
    stb_free(&b);
    return rc;
}

static bool st_probe_has_tensor(const char *name, void *ctx) {
    return tripi_st_find((const TriPiSafetensors *)ctx, name) != NULL;
}

/* Mock Cosmos DiT forward driving latents toward +1.25f so masked regions visibly move */
static int test_anima_dit_forward_cb(void *dit, const float *latent_in, int batch_size,
                                     int lat_h, int lat_w, float sigma,
                                     const float *ctx_embeds, int ctx_len, float *vel_out) {
    (void)dit; (void)ctx_embeds; (void)ctx_len;
    size_t elems = 16u * (size_t)lat_h * (size_t)lat_w;
    float denom = (sigma > 0.05f) ? sigma : 0.05f;
    for (int b = 0; b < batch_size; b++) {
        const float *in_b  = latent_in + (size_t)b * elems;
        float       *out_b = vel_out   + (size_t)b * elems;
        float target = (b == 0) ? 1.25f : 0.50f;
        for (size_t i = 0; i < elems; i++) {
            out_b[i] = (in_b[i] - target) / denom;
        }
    }
    return 0;
}

static bool test_anima_vae_has_enc_wrap(const void *v) {
    return tripi_anima_vae_has_encoder((const TriPiAnimaVae *)v);
}

static int test_anima_vae_encode_wrap(void *v, const float *rgb, int h, int w,
                                      bool norm, bool tile, float *out, char *err, size_t cap) {
    return tripi_anima_vae_encode((TriPiAnimaVae *)v, rgb, h, w, norm, tile, out, err, cap);
}

static int test_anima_vae_decode_wrap(void *v, const float *lat, int lh, int lw,
                                      bool unscale, bool tile, float *f32, uint8_t *u8,
                                      char *err, size_t cap) {
    return tripi_anima_vae_decode((TriPiAnimaVae *)v, lat, lh, lw, unscale, tile, f32, u8, err, cap);
}

static bool test_i4_vae_has_enc_wrap(const void *v) {
    return tripi_i4_vae_has_encoder((const TriPiIdeogram4Vae *)v);
}

static int test_i4_vae_encode_wrap(const void *v, const float *rgb, int h, int w,
                                   float *out, char *err, size_t cap) {
    return tripi_i4_vae_encode((const TriPiIdeogram4Vae *)v, rgb, h, w, out, err, cap);
}

static int test_i4_vae_decode_wrap(const void *v, const float *lat, int lh, int lw,
                                   float *f32, uint8_t *u8, char *err, size_t cap) {
    return tripi_i4_vae_decode((const TriPiIdeogram4Vae *)v, lat, lh, lw, f32, u8, err, cap);
}

static int test_i4_vae_norm_chw_wrap(const void *v, const float *in, int lh, int lw, float *out) {
    return tripi_i4_vae_norm_latents_chw((const TriPiIdeogram4Vae *)v, in, lh, lw, out);
}

static int test_i4_vae_denorm_chw_wrap(const void *v, const float *in, int lh, int lw, float *out) {
    return tripi_i4_vae_denorm_latents_chw((const TriPiIdeogram4Vae *)v, in, lh, lw, out);
}

static int test_i4_dit_forward_wrap(const void *dit, const float *llm, const float *x,
                                    int seq, float t, const int32_t *pos, const int32_t *seg,
                                    const int32_t *ind, float *out) {
    return tripi_i4_dit_forward((const TriPiIdeogram4Dit *)dit, llm, x, seq, t, pos, seg, ind, out);
}

/* ============================================================================
 * Test 10: Real Wan 2.1 AutoencoderKLWan VAE Encoder (84+2 Key Schema, BF16/F32,
 *          Normalization, Tiling, Missing-Encoder Fail-Closed & Masked Blend)
 * ============================================================================ */

static int test_wan21_real_vae_encoder_safetensors(void) {
    char tmpdir[] = "/tmp/tripi_wan_vae_test.XXXXXX";
    CHECK(mkdtemp(tmpdir) != NULL);

    char p_bf16[256], p_f32[256], p_dec[256], p_part[256], err[256] = {0};
    snprintf(p_bf16, sizeof(p_bf16), "%s/wan_bf16.safetensors", tmpdir);
    snprintf(p_f32,  sizeof(p_f32),  "%s/wan_f32.safetensors",  tmpdir);
    snprintf(p_dec,  sizeof(p_dec),  "%s/wan_dec_only.safetensors", tmpdir);
    snprintf(p_part, sizeof(p_part), "%s/wan_partial.safetensors",  tmpdir);

    size_t n_bf16 = 0, n_f32 = 0, n_dec = 0, n_part = 0;
    CHECK(build_tiny_wan21_vae_safetensors(p_bf16, STB_BF16, true,  false, &n_bf16) == 0);
    CHECK(build_tiny_wan21_vae_safetensors(p_f32,  STB_F32,  true,  false, &n_f32)  == 0);
    CHECK(build_tiny_wan21_vae_safetensors(p_dec,  STB_BF16, false, false, &n_dec)  == 0);
    CHECK(build_tiny_wan21_vae_safetensors(p_part, STB_BF16, true,  true,  &n_part) == 0);
    /* Exact key count check: 106 decoder + 2 post_quant + 84 encoder + 2 quant = 194! */
    CHECK(n_bf16 == 194u && n_f32 == 194u);
    CHECK(n_dec == 108u && n_part == 193u);

    /* Verify SafeTensors schema probe against real written checkpoint */
    TriPiSafetensors *st = tripi_st_open(p_bf16, err, sizeof(err));
    CHECK(st != NULL);
    CHECK(tripi_image_edit_verify_wan_encoder_tensors(st_probe_has_tensor, st, NULL, 0u, err, sizeof(err))
          == TRIPI_IMGEDIT_OK);
    tripi_st_close(st);

    /* Missing-encoder & partial-encoder fail-closed checks */
    CHECK(tripi_anima_vae_load_ex(p_dec, 2, true, err, sizeof(err)) == NULL);
    CHECK(strstr(err, "encoder") != NULL);
    CHECK(tripi_anima_vae_load_ex(p_part, 2, false, err, sizeof(err)) == NULL);

    TriPiAnimaVae *vae_dec_only = tripi_anima_vae_load(p_dec, 2, err, sizeof(err));
    CHECK(vae_dec_only != NULL);
    CHECK(tripi_anima_vae_has_encoder(vae_dec_only) == false);
    float dummy_rgb[3 * 16 * 16];
    float dummy_lat[16 * 2 * 2];
    memset(dummy_rgb, 0, sizeof(dummy_rgb));
    CHECK(tripi_anima_vae_encode(vae_dec_only, dummy_rgb, 16, 16, true, false, dummy_lat, err, sizeof(err)) != 0);
    CHECK(strstr(err, "encoder") != NULL);

    /* Decoder-only Anima adapter sets encoder_ready=false -> execute fails closed HTTP 501 */
    TriPiImageEditAnimaCtx dec_actx;
    tripi_image_edit_anima_ctx_init(&dec_actx);
    dec_actx.vae             = vae_dec_only;
    dec_actx.dit             = (void *)(uintptr_t)1u;
    dec_actx.vae_has_encoder = test_anima_vae_has_enc_wrap;
    dec_actx.vae_encode      = test_anima_vae_encode_wrap;
    dec_actx.vae_decode      = test_anima_vae_decode_wrap;
    dec_actx.dit_forward     = test_anima_dit_forward_cb;
    TriPiImageEditBackend dec_be;
    CHECK(tripi_image_edit_backend_init_anima(&dec_actx, &dec_be, err, sizeof(err)) == TRIPI_IMGEDIT_OK);
    CHECK(dec_be.encoder_ready == false);
    tripi_anima_vae_free(vae_dec_only);

    /* Load both BF16 & F32 real checkpoints with encoder required */
    TriPiAnimaVae *vae_bf16 = tripi_anima_vae_load_ex(p_bf16, 2, true, err, sizeof(err));
    TriPiAnimaVae *vae_f32  = tripi_anima_vae_load_ex(p_f32,  2, true, err, sizeof(err));
    CHECK(vae_bf16 != NULL && vae_f32 != NULL);
    CHECK(tripi_anima_vae_has_encoder(vae_bf16) && tripi_anima_vae_has_encoder(vae_f32));
    CHECK(tripi_anima_vae_base_dim(vae_bf16) == 4);

    /* Encode 32x32 non-uniform RGB image -> verify raw vs normalized & BF16 vs F32 parity */
    const int W = 32, H = 32, lw = 4, lh = 4;
    float rgb_chw[3 * 32 * 32];
    uint8_t rgb_u8[32 * 32 * 3];
    for (int y = 0; y < H; y++) {
        for (int x = 0; x < W; x++) {
            size_t pi = (size_t)y * (size_t)W + (size_t)x;
            uint8_t r = (uint8_t)(20 + x * 6);
            uint8_t g = (uint8_t)(40 + y * 5);
            uint8_t b = (uint8_t)(180 - (x + y) * 2);
            rgb_u8[pi * 3u + 0u] = r;
            rgb_u8[pi * 3u + 1u] = g;
            rgb_u8[pi * 3u + 2u] = b;
            rgb_chw[0u * 1024u + pi] = (float)r / 127.5f - 1.0f;
            rgb_chw[1u * 1024u + pi] = (float)g / 127.5f - 1.0f;
            rgb_chw[2u * 1024u + pi] = (float)b / 127.5f - 1.0f;
        }
    }

    float z_raw_f32[16 * 16], z_norm_f32[16 * 16], z_norm_bf16[16 * 16], z_u8[16 * 16];
    CHECK(tripi_anima_vae_encode(vae_f32,  rgb_chw, H, W, false, false, z_raw_f32,   err, sizeof(err)) == 0);
    CHECK(tripi_anima_vae_encode(vae_f32,  rgb_chw, H, W, true,  false, z_norm_f32,  err, sizeof(err)) == 0);
    CHECK(tripi_anima_vae_encode(vae_bf16, rgb_chw, H, W, true,  false, z_norm_bf16, err, sizeof(err)) == 0);
    CHECK(tripi_anima_vae_encode_rgb_u8(vae_f32, rgb_u8, H, W, true, false, z_u8, err, sizeof(err)) == 0);

    float wmean[16], wstd[16];
    tripi_anima_vae_latents_norm(vae_f32, wmean, wstd);
    double sum_abs = 0.0;
    float max_bf16_diff = 0.0f;
    for (int c = 0; c < 16; c++) {
        for (int p = 0; p < 16; p++) {
            size_t idx = (size_t)c * 16u + (size_t)p;
            CHECK(isfinite(z_raw_f32[idx]) && isfinite(z_norm_f32[idx]) && isfinite(z_norm_bf16[idx]));
            float exp_norm = (z_raw_f32[idx] - wmean[c]) / wstd[c];
            CHECK(fabsf(z_norm_f32[idx] - exp_norm) < 1e-5f);
            CHECK(fabsf(z_norm_f32[idx] - z_u8[idx]) < 1e-5f);
            float d = fabsf(z_norm_f32[idx] - z_norm_bf16[idx]);
            if (d > max_bf16_diff) max_bf16_diff = d;
            sum_abs += fabsf(z_raw_f32[idx]);
        }
    }
    CHECK(sum_abs > 1e-3);
    CHECK(max_bf16_diff < 5e-2f);

    /* Encode -> Decode roundtrip */
    float dec_f32[3 * 32 * 32];
    uint8_t dec_u8[32 * 32 * 3];
    CHECK(tripi_anima_vae_decode(vae_bf16, z_norm_bf16, lh, lw, true, false, dec_f32, dec_u8, err, sizeof(err)) == 0);
    for (size_t i = 0; i < 3u * 1024u; i++) {
        CHECK(isfinite(dec_f32[i]) && dec_f32[i] >= -1.0f && dec_f32[i] <= 1.0f);
    }

    /* Spatial tiled encode on 264x264 (> 256 tile threshold -> 2x2 tile grid) */
    {
        const int TW = 264, TH = 264;
        float *big_rgb = (float *)malloc(3u * (size_t)TW * (size_t)TH * sizeof(float));
        float *big_lat = (float *)malloc(16u * (size_t)(TW / 8) * (size_t)(TH / 8) * sizeof(float));
        CHECK(big_rgb != NULL && big_lat != NULL);
        for (size_t i = 0; i < 3u * (size_t)TW * (size_t)TH; i++) {
            big_rgb[i] = -0.8f + 1.6f * (float)(i % 97u) / 96.0f;
        }
        CHECK(tripi_anima_vae_encode(vae_bf16, big_rgb, TH, TW, true, true, big_lat, err, sizeof(err)) == 0);
        double tiled_energy = 0.0;
        for (size_t i = 0; i < 16u * 33u * 33u; i++) {
            CHECK(isfinite(big_lat[i]));
            tiled_energy += fabsf(big_lat[i]);
        }
        CHECK(tiled_energy > 1.0);
        free(big_rgb);
        free(big_lat);
    }

    /* Real Wan 2.1 VAE encoder + TriPiImageEditAnimaCtx masked edit: verify mask=0 latent bit-identical! */
    {
        uint8_t *img_png = NULL, *mask_png = NULL;
        size_t img_len = 0, mask_len = 0;
        CHECK(tripi_png_encode_mem(rgb_u8, W, H, 3, &img_png, &img_len) == 0);
        uint8_t m_rgba[32 * 32 * 4];
        for (int y = 0; y < H; y++) {
            for (int x = 0; x < W; x++) {
                size_t p = ((size_t)y * (size_t)W + (size_t)x) * 4u;
                m_rgba[p + 0] = 0u; m_rgba[p + 1] = 0u; m_rgba[p + 2] = 0u;
                m_rgba[p + 3] = (x < W / 2) ? 255u : 0u; /* left preserve=0, right replace=1 */
            }
        }
        CHECK(tripi_png_encode_mem(m_rgba, W, H, 4, &mask_png, &mask_len) == 0);

        float anima_cond[4 * 8];
        for (int i = 0; i < 4 * 8; i++) anima_cond[i] = 0.05f * (float)(i + 1);

        TriPiImageEditAnimaCtx actx;
        tripi_image_edit_anima_ctx_init(&actx);
        actx.vae             = vae_f32;
        actx.dit             = (void *)(uintptr_t)1u;
        actx.cond_embeds     = anima_cond;
        actx.ctx_len         = 4;
        actx.ctx_dim         = 8;
        actx.cfg_scale       = 2.0f;
        actx.vae_has_encoder = test_anima_vae_has_enc_wrap;
        actx.vae_encode      = test_anima_vae_encode_wrap;
        actx.vae_decode      = test_anima_vae_decode_wrap;
        actx.dit_forward     = test_anima_dit_forward_cb;

        TriPiImageEditBackend be;
        CHECK(tripi_image_edit_backend_init_anima(&actx, &be, err, sizeof(err)) == TRIPI_IMGEDIT_OK);
        CHECK(be.encoder_ready == true);

        TriPiImageEditRequest req;
        memset(&req, 0, sizeof(req));
        req.op = TRIPI_IMG_OP_EDIT;
        req.image_bytes = img_png; req.image_len = img_len;
        req.mask_bytes = mask_png; req.mask_len = mask_len;
        req.prompt = (char *)"replace right side";
        req.prompt_len = strlen(req.prompt);
        req.n = 1; req.strength = 0.75f; req.seed = 1234ULL; req.has_seed = true;

        TriPiImageEditExecOpts eopts;
        tripi_image_edit_exec_opts_default(&eopts);
        eopts.steps = 4;
        eopts.capture_final_latents = true;

        TriPiImageEditResult res;
        CHECK(tripi_image_edit_execute(&req, &be, &eopts, &res, err, sizeof(err)) == TRIPI_IMGEDIT_OK);
        CHECK(res.variants_completed == 1 && res.variants[0].final_latents != NULL);

        /* Left half (lx < 2) has mask=0 -> MUST match z_norm_f32 bit-identically; right half changed! */
        int right_diff = 0;
        for (int c = 0; c < 16; c++) {
            for (int ly = 0; ly < lh; ly++) {
                for (int lx = 0; lx < lw; lx++) {
                    size_t idx = (size_t)c * 16u + (size_t)ly * 4u + (size_t)lx;
                    float got = res.variants[0].final_latents[idx];
                    if (lx < lw / 2) {
                        CHECK(fabsf(got - z_norm_f32[idx]) < 1e-5f);
                    } else if (fabsf(got - z_norm_f32[idx]) > 0.1f) {
                        right_diff++;
                    }
                }
            }
        }
        CHECK(right_diff > 64);

        tripi_image_edit_result_free(&res);

        /* S4-F9: Without text encoder or precomputed cond_embeds, prompt-dependent EDIT
         * MUST fail closed (HTTP 501 / MISSING_ENCODER), while unprompted VARIATION succeeds! */
        actx.cond_embeds = NULL;
        actx.text_enc    = NULL;
        actx.text_encode = NULL;
        TriPiImageEditResult res_fail;
        CHECK(tripi_image_edit_execute(&req, &be, &eopts, &res_fail, err, sizeof(err)) ==
              TRIPI_IMGEDIT_ERR_MISSING_ENCODER);
        CHECK(tripi_image_edit_error_http_status(TRIPI_IMGEDIT_ERR_MISSING_ENCODER) == 501);
        tripi_image_edit_result_free(&res_fail);

        TriPiImageEditRequest vreq;
        memset(&vreq, 0, sizeof(vreq));
        vreq.op = TRIPI_IMG_OP_VARIATION;
        vreq.image_bytes = img_png; vreq.image_len = img_len;
        vreq.n = 1; vreq.strength = 0.5f; vreq.seed = 1234ULL; vreq.has_seed = true;
        TriPiImageEditResult res_var;
        CHECK(tripi_image_edit_execute(&vreq, &be, &eopts, &res_var, err, sizeof(err)) == TRIPI_IMGEDIT_OK);
        CHECK(res_var.variants_completed == 1);
        tripi_image_edit_result_free(&res_var);

        tripi_image_edit_anima_ctx_free_cache(&actx);
        free(img_png);
        free(mask_png);
    }

    tripi_anima_vae_free(vae_bf16);
    tripi_anima_vae_free(vae_f32);
    rm_rf(tmpdir);
    return 0;
}

/* ============================================================================
 * Test 11: Real FLUX.2 AutoencoderKLFlux2 32-ch VAE Encoder (106+2+3 Key Schema,
 *          BF16/F32 + I64, 2x2-Patched 128-ch BN eps=1e-4, Missing-Encoder
 *          Fail-Closed & Ideogram 4 Masked Img2Img Conditioning)
 * ============================================================================ */

static int test_flux2_real_vae_encoder_safetensors(void) {
    char tmpdir[] = "/tmp/tripi_flux2_vae_test.XXXXXX";
    CHECK(mkdtemp(tmpdir) != NULL);

    char p_bf16[256], p_f32[256], p_dec[256], p_part[256], err[256] = {0};
    snprintf(p_bf16, sizeof(p_bf16), "%s/flux2_bf16.safetensors", tmpdir);
    snprintf(p_f32,  sizeof(p_f32),  "%s/flux2_f32.safetensors",  tmpdir);
    snprintf(p_dec,  sizeof(p_dec),  "%s/flux2_dec_only.safetensors", tmpdir);
    snprintf(p_part, sizeof(p_part), "%s/flux2_partial.safetensors",  tmpdir);

    float bn_mean[128], bn_var[128];
    size_t n_bf16 = 0, n_f32 = 0, n_dec = 0, n_part = 0;
    CHECK(build_tiny_flux2_vae_safetensors(p_bf16, STB_BF16, true,  false, NULL,    NULL,   &n_bf16) == 0);
    CHECK(build_tiny_flux2_vae_safetensors(p_f32,  STB_F32,  true,  false, bn_mean, bn_var, &n_f32)  == 0);
    CHECK(build_tiny_flux2_vae_safetensors(p_dec,  STB_BF16, false, false, NULL,    NULL,   &n_dec)  == 0);
    CHECK(build_tiny_flux2_vae_safetensors(p_part, STB_BF16, true,  true,  NULL,    NULL,   &n_part) == 0);
    /* Exact key count check: 138 dec + 2 post_quant + 3 bn + 106 enc + 2 quant = 251! */
    CHECK(n_bf16 == 251u && n_f32 == 251u);
    CHECK(n_dec == 143u && n_part == 249u);

    /* Verify SafeTensors schema probe against real written FLUX.2 checkpoint */
    TriPiSafetensors *st = tripi_st_open(p_bf16, err, sizeof(err));
    CHECK(st != NULL);
    CHECK(tripi_image_edit_verify_flux2_encoder_tensors(st_probe_has_tensor, st, NULL, 0u, err, sizeof(err))
          == TRIPI_IMGEDIT_OK);
    tripi_st_close(st);

    TriPiIdeogram4Config cfg;
    make_tiny_flux2_cfg(&cfg);

    /* Missing-encoder & partial-encoder fail-closed checks */
    CHECK(tripi_i4_vae_load_ex(p_dec, &cfg, 2, true, err, sizeof(err)) == NULL);
    CHECK(strstr(err, "encoder") != NULL);
    CHECK(tripi_i4_vae_load_ex(p_part, &cfg, 2, false, err, sizeof(err)) == NULL);

    TriPiIdeogram4Vae *vae_dec_only = tripi_i4_vae_load(p_dec, &cfg, 2, err, sizeof(err));
    CHECK(vae_dec_only != NULL);
    CHECK(tripi_i4_vae_has_encoder(vae_dec_only) == false);
    CHECK(tripi_i4_vae_has_bn(vae_dec_only) == true);
    float dummy_rgb[3 * 16 * 16], dummy_lat[32 * 2 * 2];
    memset(dummy_rgb, 0, sizeof(dummy_rgb));
    CHECK(tripi_i4_vae_encode(vae_dec_only, dummy_rgb, 16, 16, dummy_lat, err, sizeof(err)) != 0);
    CHECK(strstr(err, "encoder") != NULL);
    tripi_i4_vae_free(vae_dec_only);

    /* Load both BF16 & F32 real FLUX.2 checkpoints with encoder required */
    TriPiIdeogram4Vae *vae_bf16 = tripi_i4_vae_load_ex(p_bf16, &cfg, 2, true, err, sizeof(err));
    TriPiIdeogram4Vae *vae_f32  = tripi_i4_vae_load_ex(p_f32,  &cfg, 2, true, err, sizeof(err));
    CHECK(vae_bf16 != NULL && vae_f32 != NULL);
    CHECK(tripi_i4_vae_has_encoder(vae_bf16) && tripi_i4_vae_has_encoder(vae_f32));
    CHECK(tripi_i4_vae_has_bn(vae_bf16) && tripi_i4_vae_has_bn(vae_f32));

    /* Encode 32x32 non-uniform RGB image -> [32, 4, 4] */
    const int W = 32, H = 32, lw = 4, lh = 4;
    float rgb_chw[3 * 32 * 32];
    uint8_t rgb_u8[32 * 32 * 3];
    for (int y = 0; y < H; y++) {
        for (int x = 0; x < W; x++) {
            size_t pi = (size_t)y * (size_t)W + (size_t)x;
            uint8_t r = (uint8_t)(30 + y * 6);
            uint8_t g = (uint8_t)(200 - x * 4);
            uint8_t b = (uint8_t)(50 + ((x + y) * 3));
            rgb_u8[pi * 3u + 0u] = r; rgb_u8[pi * 3u + 1u] = g; rgb_u8[pi * 3u + 2u] = b;
            rgb_chw[0u * 1024u + pi] = (float)r / 127.5f - 1.0f;
            rgb_chw[1u * 1024u + pi] = (float)g / 127.5f - 1.0f;
            rgb_chw[2u * 1024u + pi] = (float)b / 127.5f - 1.0f;
        }
    }

    float z_raw_f32[32 * 16], z_raw_bf16[32 * 16];
    CHECK(tripi_i4_vae_encode(vae_f32,  rgb_chw, H, W, z_raw_f32,  err, sizeof(err)) == 0);
    CHECK(tripi_i4_vae_encode(vae_bf16, rgb_chw, H, W, z_raw_bf16, err, sizeof(err)) == 0);
    double energy = 0.0;
    float max_bf_diff = 0.0f;
    for (size_t i = 0; i < 32u * 16u; i++) {
        CHECK(isfinite(z_raw_f32[i]) && isfinite(z_raw_bf16[i]));
        energy += fabsf(z_raw_f32[i]);
        float d = fabsf(z_raw_f32[i] - z_raw_bf16[i]);
        if (d > max_bf_diff) max_bf_diff = d;
    }
    CHECK(energy > 1e-2);
    CHECK(max_bf_diff < 5e-2f);

    /* Exact 2x2-patched 128-ch BN normalization (eps=1e-4) parity & roundtrip */
    float z_tok[4 * 128], z_rt_tok[32 * 16];
    float z_norm_chw[32 * 16], z_rt_chw[32 * 16];
    CHECK(tripi_i4_vae_normalize_latents(vae_f32, z_raw_f32, lh, lw, z_tok) == 0);
    CHECK(tripi_i4_vae_denormalize_latents(vae_f32, z_tok, lh / 2, lw / 2, z_rt_tok) == 0);
    CHECK(tripi_i4_vae_norm_latents_chw(vae_f32, z_raw_f32, lh, lw, z_norm_chw) == 0);
    CHECK(tripi_i4_vae_denorm_latents_chw(vae_f32, z_norm_chw, lh, lw, z_rt_chw) == 0);

    for (int c = 0; c < 32; c++) {
        for (int ly = 0; ly < lh; ly++) {
            for (int lx = 0; lx < lw; lx++) {
                size_t idx = ((size_t)c * (size_t)lh + (size_t)ly) * (size_t)lw + (size_t)lx;
                int ph = ly % 2, pw = lx % 2;
                int bn_idx = c * 4 + ph * 2 + pw;
                float exp_norm = (z_raw_f32[idx] - bn_mean[bn_idx]) / sqrtf(bn_var[bn_idx] + 1e-4f);
                CHECK(fabsf(z_norm_chw[idx] - exp_norm) < 1e-5f);
                CHECK(fabsf(z_rt_tok[idx] - z_raw_f32[idx]) < 1e-5f);
                CHECK(fabsf(z_rt_chw[idx] - z_raw_f32[idx]) < 1e-5f);
            }
        }
    }

    /* Encode -> Decode roundtrip */
    float dec_f32[3 * 32 * 32];
    uint8_t dec_u8[32 * 32 * 3];
    CHECK(tripi_i4_vae_decode(vae_f32, z_raw_f32, lh, lw, dec_f32, dec_u8, err, sizeof(err)) == 0);
    for (size_t i = 0; i < 3u * 1024u; i++) {
        CHECK(isfinite(dec_f32[i]) && dec_f32[i] >= -1.0f && dec_f32[i] <= 1.0f);
    }

    /* Real Ideogram 4 pipeline masked/img2img via tripi_i4_generate_from_features() */
    TriPiIdeogram4Dit *dit = tripi_i4_dit_create_synthetic(&cfg, 999ULL, 2, err, sizeof(err));
    CHECK(dit != NULL);
    TriPiIdeogram4 *pipe = tripi_i4_pipeline_create(&cfg, dit, NULL, vae_f32);
    CHECK(pipe != NULL);

    float lat_mask[4 * 4];
    for (int ly = 0; ly < 4; ly++) {
        for (int lx = 0; lx < 4; lx++) {
            lat_mask[ly * 4 + lx] = (lx < 2) ? 0.0f : 1.0f;
        }
    }
    float text_feat[2 * 32];
    for (int i = 0; i < 64; i++) text_feat[i] = 0.1f * (float)((i % 7) - 3);

    TriPiIdeogram4GenConfig gcfg;
    tripi_i4_gen_config_preset(&gcfg, TRIPI_I4_PRESET_TURBO_12);
    gcfg.width        = W;
    gcfg.height       = H;
    gcfg.num_steps    = 4;
    gcfg.seed         = 4242ULL;
    gcfg.init_rgb_chw = rgb_chw;
    gcfg.latent_mask  = lat_mask;
    gcfg.strength     = 0.5f;

    uint8_t *out_rgb = NULL;
    int ow = 0, oh = 0;
    TriPiIdeogram4Stats i4st;
    CHECK(tripi_i4_generate_from_features(pipe, text_feat, 2, &gcfg, &out_rgb, &ow, &oh, &i4st, err, sizeof(err)) == 0);
    CHECK(out_rgb != NULL && ow == W && oh == H && i4st.steps_executed == 2);
    free(out_rgb);

    /* Real FLUX.2 VAE + Real Ideogram 4 DiT via TriPiImageEditIdeogram4Ctx: mask=0 bit-identical! */
    {
        uint8_t *img_png = NULL, *mask_png = NULL;
        size_t img_len = 0, mask_len = 0;
        CHECK(tripi_png_encode_mem(rgb_u8, W, H, 3, &img_png, &img_len) == 0);
        uint8_t m_rgba[32 * 32 * 4];
        for (int y = 0; y < H; y++) {
            for (int x = 0; x < W; x++) {
                size_t p = ((size_t)y * (size_t)W + (size_t)x) * 4u;
                m_rgba[p + 0] = 0u; m_rgba[p + 1] = 0u; m_rgba[p + 2] = 0u;
                m_rgba[p + 3] = (x < W / 2) ? 255u : 0u;
            }
        }
        CHECK(tripi_png_encode_mem(m_rgba, W, H, 4, &mask_png, &mask_len) == 0);

        TriPiImageEditIdeogram4Ctx ictx;
        tripi_image_edit_ideogram4_ctx_init(&ictx);
        ictx.vae              = vae_f32;
        ictx.cond_dit         = dit;
        ictx.vae_has_encoder  = test_i4_vae_has_enc_wrap;
        ictx.vae_encode       = test_i4_vae_encode_wrap;
        ictx.vae_decode       = test_i4_vae_decode_wrap;
        ictx.vae_norm_chw     = test_i4_vae_norm_chw_wrap;
        ictx.vae_denorm_chw   = test_i4_vae_denorm_chw_wrap;
        ictx.dit_forward      = test_i4_dit_forward_wrap;
        ictx.patchify         = tripi_i4_latent_patchify;
        ictx.unpatchify       = tripi_i4_latent_unpatchify;
        ictx.build_meta       = tripi_i4_build_sequence_meta;
        ictx.text_features    = text_feat;
        ictx.num_text_tokens  = 2;
        ictx.llm_features_dim = cfg.llm_features_dim;
        ictx.guidance_scale   = 2.0f;

        TriPiImageEditBackend be;
        CHECK(tripi_image_edit_backend_init_ideogram4(&ictx, &be, err, sizeof(err)) == TRIPI_IMGEDIT_OK);
        CHECK(be.encoder_ready == true && be.latent_channels == 32);

        TriPiImageEditRequest req;
        memset(&req, 0, sizeof(req));
        req.op = TRIPI_IMG_OP_EDIT;
        req.image_bytes = img_png; req.image_len = img_len;
        req.mask_bytes = mask_png; req.mask_len = mask_len;
        req.prompt = (char *)"flux2 masked edit";
        req.prompt_len = strlen(req.prompt);
        req.n = 1; req.strength = 0.75f; req.seed = 5555ULL; req.has_seed = true;

        TriPiImageEditExecOpts eopts;
        tripi_image_edit_exec_opts_default(&eopts);
        eopts.steps = 3;
        eopts.capture_final_latents = true;

        TriPiImageEditResult res;
        CHECK(tripi_image_edit_execute(&req, &be, &eopts, &res, err, sizeof(err)) == TRIPI_IMGEDIT_OK);
        CHECK(res.variants_completed == 1 && res.variants[0].final_latents != NULL);

        int right_changed = 0;
        for (int c = 0; c < 32; c++) {
            for (int ly = 0; ly < lh; ly++) {
                for (int lx = 0; lx < lw; lx++) {
                    size_t idx = ((size_t)c * (size_t)lh + (size_t)ly) * (size_t)lw + (size_t)lx;
                    float got = res.variants[0].final_latents[idx];
                    if (lx < lw / 2) {
                        CHECK(fabsf(got - z_norm_chw[idx]) < 1e-5f);
                    } else if (fabsf(got - z_norm_chw[idx]) > 1e-3f) {
                        right_changed++;
                    }
                }
            }
        }
        CHECK(right_changed > 64);

        tripi_image_edit_result_free(&res);

        /* S4-F8: Ideogram 4 without text_features MUST fail closed on prompt-dependent EDIT
         * with MISSING_ENCODER (HTTP 501), while unprompted VARIATION still succeeds! */
        ictx.text_features   = NULL;
        ictx.num_text_tokens = 0;
        TriPiImageEditResult res_notxt;
        CHECK(tripi_image_edit_execute(&req, &be, &eopts, &res_notxt, err, sizeof(err)) ==
              TRIPI_IMGEDIT_ERR_MISSING_ENCODER);
        CHECK(strstr(err, "Ideogram 4 prompt-conditioned edits require text encoder features") != NULL);
        tripi_image_edit_result_free(&res_notxt);

        TriPiImageEditRequest vreq;
        memset(&vreq, 0, sizeof(vreq));
        vreq.op = TRIPI_IMG_OP_VARIATION;
        vreq.image_bytes = img_png; vreq.image_len = img_len;
        vreq.n = 1; vreq.strength = 0.5f; vreq.seed = 5555ULL; vreq.has_seed = true;
        TriPiImageEditResult res_var;
        CHECK(tripi_image_edit_execute(&vreq, &be, &eopts, &res_var, err, sizeof(err)) == TRIPI_IMGEDIT_OK);
        CHECK(res_var.variants_completed == 1);
        tripi_image_edit_result_free(&res_var);

        free(img_png);
        free(mask_png);
    }

    tripi_i4_pipeline_free(pipe); /* frees dit & vae_f32 */
    tripi_i4_vae_free(vae_bf16);
    rm_rf(tmpdir);
    return 0;
}

/* ============================================================================
 * Test 12: Server Route Module (csrc/tripi_server_routes_imgedit.{h,c}) E2E
 *          over Real Socketpair HTTP (503/501/400/415/200, Chunked Multipart,
 *          b64_json & D4 Artifact URLs, Lease Hook, and TSan Multi-Thread)
 * ============================================================================ */

typedef struct {
    const TriPiHttpRouter *router;
    int                    server_fd;
} RouteSrvArg;

static void *route_srv_thread(void *arg) {
    RouteSrvArg *a = (RouteSrvArg *)arg;
    TriPiHttpConn conn;
    if (tripi_http_conn_init(&conn, &a->router->tp, &a->router->limits, a->server_fd) == 0) {
        (void)tripi_http_conn_dispatch_one(a->router, &conn);
        tripi_http_conn_destroy(&conn);
    }
    close(a->server_fd);
    return NULL;
}

static int http_roundtrip_raw(const TriPiHttpRouter *router,
                              const uint8_t *wire, size_t wire_len,
                              size_t send_chunk,
                              int *out_status, char **out_resp, size_t *out_resp_len) {
    int sv[2];
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv) != 0) return -1;

    RouteSrvArg sarg = { router, sv[1] };
    pthread_t th;
    if (pthread_create(&th, NULL, route_srv_thread, &sarg) != 0) {
        close(sv[0]); close(sv[1]);
        return -1;
    }

    size_t off = 0u;
    while (off < wire_len) {
        size_t n = wire_len - off;
        if (send_chunk > 0u && n > send_chunk) n = send_chunk;
        ssize_t w = send(sv[0], wire + off, n, MSG_NOSIGNAL);
        if (w <= 0) break;
        off += (size_t)w;
    }
    (void)shutdown(sv[0], SHUT_WR);

    DynBuf resp = {0};
    uint8_t tmp[4096];
    for (;;) {
        ssize_t r = recv(sv[0], tmp, sizeof(tmp), 0);
        if (r > 0) {
            if (db_append(&resp, tmp, (size_t)r) != 0) {
                free(resp.buf); close(sv[0]); pthread_join(th, NULL); return -1;
            }
        } else {
            break;
        }
    }
    close(sv[0]);
    pthread_join(th, NULL);

    int status = 0;
    if (resp.buf && resp.len >= 12u && memcmp(resp.buf, "HTTP/1.", 7u) == 0) {
        status = atoi((const char *)resp.buf + 9u);
    }
    if (out_status) *out_status = status;
    if (out_resp) *out_resp = (char *)resp.buf;
    else free(resp.buf);
    if (out_resp_len) *out_resp_len = resp.len;
    return 0;
}

static int http_post_multipart(const TriPiHttpRouter *router,
                               const char *path,
                               const char *content_type,
                               const uint8_t *body, size_t body_len,
                               bool chunked,
                               int *out_status, char **out_body) {
    DynBuf wire = {0};
    char hdr[512];
    if (chunked) {
        int n = snprintf(hdr, sizeof(hdr),
                         "POST %s HTTP/1.1\r\nHost: localhost\r\n"
                         "Content-Type: %s\r\nTransfer-Encoding: chunked\r\n"
                         "Connection: close\r\n\r\n",
                         path, content_type);
        if (db_append(&wire, hdr, (size_t)n) != 0) { free(wire.buf); return -1; }
        size_t off = 0u;
        while (off < body_len) {
            size_t c = body_len - off;
            if (c > 29u) c = 29u;
            char chdr[32];
            int cn = snprintf(chdr, sizeof(chdr), "%zx\r\n", c);
            if (db_append(&wire, chdr, (size_t)cn) != 0 ||
                db_append(&wire, body + off, c) != 0 ||
                db_puts(&wire, "\r\n") != 0) {
                free(wire.buf); return -1;
            }
            off += c;
        }
        if (db_puts(&wire, "0\r\n\r\n") != 0) { free(wire.buf); return -1; }
    } else {
        int n = snprintf(hdr, sizeof(hdr),
                         "POST %s HTTP/1.1\r\nHost: localhost\r\n"
                         "Content-Type: %s\r\nContent-Length: %zu\r\n"
                         "Connection: close\r\n\r\n",
                         path, content_type, body_len);
        if (db_append(&wire, hdr, (size_t)n) != 0 ||
            db_append(&wire, body, body_len) != 0) {
            free(wire.buf); return -1;
        }
    }

    char *raw = NULL;
    size_t raw_len = 0u;
    int rc = http_roundtrip_raw(router, wire.buf, wire.len, chunked ? 17u : 0u,
                                out_status, &raw, &raw_len);
    free(wire.buf);
    if (rc != 0 || !raw) { free(raw); return -1; }

    const char *sep = strstr(raw, "\r\n\r\n");
    if (out_body) {
        const char *bptr = sep ? (sep + 4u) : "";
        size_t blen = strlen(bptr);
        *out_body = (char *)malloc(blen + 1u);
        if (*out_body) memcpy(*out_body, bptr, blen + 1u);
    }
    free(raw);
    return 0;
}

typedef struct {
    TriPiImageEditBackend backend;
    int                   resolve_calls;
    int                   release_calls;
} TestLeaseResolver;

static int test_lease_resolve(const char *model_id, TriPiImageEditOp op,
                              TriPiImageEditBackend *out_be, void **out_lease,
                              int *out_http, char *err_buf, size_t err_cap, void *user) {
    (void)model_id; (void)op; (void)out_http; (void)err_buf; (void)err_cap;
    TestLeaseResolver *lr = (TestLeaseResolver *)user;
    lr->resolve_calls++;
    *out_be = lr->backend;
    *out_lease = (void *)(uintptr_t)0xBEEFu;
    return 0;
}

static void test_lease_release(void *lease, void *user) {
    TestLeaseResolver *lr = (TestLeaseResolver *)user;
    if (lease == (void *)(uintptr_t)0xBEEFu) lr->release_calls++;
}

static bool test_route_get_principal(const TriPiHttpConn *conn, TriPiAuthPrincipal *out_princ, void *user) {
    (void)conn; (void)user;
    *out_princ = make_principal("tenant-route-e2e");
    return true;
}

typedef struct {
    const TriPiHttpRouter *router;
    const uint8_t         *mp_body;
    size_t                 mp_len;
    const char            *path;
    const char            *ct;
    int                    ok;
} RouteConcArg;

static void *route_conc_worker(void *arg) {
    RouteConcArg *a = (RouteConcArg *)arg;
    int st = 0;
    char *body = NULL;
    if (http_post_multipart(a->router, a->path, a->ct, a->mp_body, a->mp_len, false, &st, &body) == 0 &&
        st == 200 && body != NULL && strstr(body, "\"data\"") != NULL) {
        a->ok = 1;
    }
    free(body);
    return NULL;
}

static int test_server_routes_imgedit_e2e(void) {
    char tmpdir[] = "/tmp/tripi_imgedit_route_e2e.XXXXXX";
    CHECK(mkdtemp(tmpdir) != NULL);

    char p_wan[256], p_flux[256], p_flux_dec[256], art_dir[256], err[256] = {0};
    snprintf(p_wan,      sizeof(p_wan),      "%s/wan.safetensors", tmpdir);
    snprintf(p_flux,     sizeof(p_flux),     "%s/flux2.safetensors", tmpdir);
    snprintf(p_flux_dec, sizeof(p_flux_dec), "%s/flux2_dec.safetensors", tmpdir);
    snprintf(art_dir,    sizeof(art_dir),    "%s/artifacts", tmpdir);

    CHECK(build_tiny_wan21_vae_safetensors(p_wan, STB_BF16, true, false, NULL) == 0);
    CHECK(build_tiny_flux2_vae_safetensors(p_flux, STB_BF16, true, false, NULL, NULL, NULL) == 0);
    CHECK(build_tiny_flux2_vae_safetensors(p_flux_dec, STB_BF16, false, false, NULL, NULL, NULL) == 0);

    /* Build test PNG + partial mask + mismatched mask */
    uint8_t *img_png = NULL, *mask_png = NULL, *bad_mask_png = NULL;
    size_t img_len = 0, mask_len = 0, bad_mask_len = 0;
    CHECK(make_tile_rgb_png(32, 32, &img_png, &img_len, NULL) == 0);
    uint8_t m_rgba[32 * 32 * 4];
    for (int y = 0; y < 32; y++) {
        for (int x = 0; x < 32; x++) {
            size_t p = ((size_t)y * 32u + (size_t)x) * 4u;
            m_rgba[p + 0] = 0u; m_rgba[p + 1] = 0u; m_rgba[p + 2] = 0u;
            m_rgba[p + 3] = (x < 16) ? 255u : 0u;
        }
    }
    CHECK(tripi_png_encode_mem(m_rgba, 32, 32, 4, &mask_png, &mask_len) == 0);
    uint8_t m_bad[16 * 16 * 4];
    memset(m_bad, 0, sizeof(m_bad));
    CHECK(tripi_png_encode_mem(m_bad, 16, 16, 4, &bad_mask_png, &bad_mask_len) == 0);

    const char *bnd = "RouteTestBnd5C";
    const char *ct  = "multipart/form-data; boundary=RouteTestBnd5C";

    /* 1. Unconfigured route state -> returns 503 Service Unavailable for both routes */
    {
        TriPiHttpTransport tp = { NULL, -1, 8u * 1024u * 1024u, NULL };
        TriPiHttpRouter router;
        tripi_http_router_init(&router, &tp);
        TriPiServerImgEditState *st_empty = tripi_server_imgedit_create(NULL, err, sizeof(err));
        CHECK(st_empty != NULL);
        CHECK(tripi_server_imgedit_register_routes(&router, st_empty) == 0);

        DynBuf mp = {0};
        CHECK(mp_add_file(&mp, bnd, "image", "a.png", "image/png", img_png, img_len) == 0);
        CHECK(mp_add_field(&mp, bnd, "prompt", "hello") == 0);
        CHECK(mp_close(&mp, bnd) == 0);

        int st1 = 0, st2 = 0;
        char *b1 = NULL, *b2 = NULL;
        CHECK(http_post_multipart(&router, "/v1/images/edits", ct, mp.buf, mp.len, false, &st1, &b1) == 0);
        CHECK(http_post_multipart(&router, "/v1/images/variations", ct, mp.buf, mp.len, false, &st2, &b2) == 0);
        CHECK(st1 == 503 && b1 != NULL && strstr(b1, "\"error\"") != NULL);
        CHECK(st2 == 503 && b2 != NULL && strstr(b2, "\"error\"") != NULL);
        free(b1); free(b2); free(mp.buf);
        tripi_server_imgedit_destroy(st_empty);
    }

    /* 2. Real Anima (Wan 2.1 VAE) + Real Ideogram 4 (FLUX.2 VAE + DiT) + Decoder-Only 501 */
    TriPiAnimaVae *wan_vae = tripi_anima_vae_load_ex(p_wan, 1, true, err, sizeof(err));
    CHECK(wan_vae != NULL);

    TriPiIdeogram4Config i4cfg;
    make_tiny_flux2_cfg(&i4cfg);
    TriPiIdeogram4Vae *flux_vae = tripi_i4_vae_load_ex(p_flux, &i4cfg, 1, true, err, sizeof(err));
    TriPiIdeogram4Vae *flux_dec = tripi_i4_vae_load(p_flux_dec, &i4cfg, 1, err, sizeof(err));
    TriPiIdeogram4Dit *i4_dit   = tripi_i4_dit_create_synthetic(&i4cfg, 777ULL, 1, err, sizeof(err));
    CHECK(flux_vae != NULL && flux_dec != NULL && i4_dit != NULL);

    float route_anima_cond[4 * 8];
    for (int i = 0; i < 4 * 8; i++) route_anima_cond[i] = 0.05f * (float)(i + 1);
    float route_i4_text[2 * 32];
    for (int i = 0; i < 2 * 32; i++) route_i4_text[i] = 0.1f * (float)((i % 7) - 3);

    TriPiImageEditAnimaCtx actx, actx_notext;
    tripi_image_edit_anima_ctx_init(&actx);
    actx.vae             = wan_vae;
    actx.dit             = (void *)(uintptr_t)1u;
    actx.cond_embeds     = route_anima_cond;
    actx.ctx_len         = 4;
    actx.ctx_dim         = 8;
    actx.cfg_scale       = 1.5f;
    actx.vae_has_encoder = test_anima_vae_has_enc_wrap;
    actx.vae_encode      = test_anima_vae_encode_wrap;
    actx.vae_decode      = test_anima_vae_decode_wrap;
    actx.dit_forward     = test_anima_dit_forward_cb;

    actx_notext = actx;
    actx_notext.cond_embeds = NULL;
    actx_notext.text_enc    = NULL;
    actx_notext.text_encode = NULL;

    TriPiImageEditIdeogram4Ctx ictx, ictx_dec, ictx_notext;
    tripi_image_edit_ideogram4_ctx_init(&ictx);
    ictx.vae              = flux_vae;
    ictx.cond_dit         = i4_dit;
    ictx.vae_has_encoder  = test_i4_vae_has_enc_wrap;
    ictx.vae_encode       = test_i4_vae_encode_wrap;
    ictx.vae_decode       = test_i4_vae_decode_wrap;
    ictx.vae_norm_chw     = test_i4_vae_norm_chw_wrap;
    ictx.vae_denorm_chw   = test_i4_vae_denorm_chw_wrap;
    ictx.dit_forward      = test_i4_dit_forward_wrap;
    ictx.patchify         = tripi_i4_latent_patchify;
    ictx.unpatchify       = tripi_i4_latent_unpatchify;
    ictx.build_meta       = tripi_i4_build_sequence_meta;
    ictx.text_features    = route_i4_text;
    ictx.num_text_tokens  = 2;
    ictx.llm_features_dim = i4cfg.llm_features_dim;
    ictx.guidance_scale   = 1.0f;

    ictx_dec = ictx;
    ictx_dec.vae = flux_dec;

    ictx_notext = ictx;
    ictx_notext.text_features   = NULL;
    ictx_notext.num_text_tokens = 0;

    TriPiImageEditBackend be_anima, be_anima_notext, be_i4, be_i4_dec, be_i4_notext;
    CHECK(tripi_image_edit_backend_init_anima(&actx, &be_anima, err, sizeof(err)) == TRIPI_IMGEDIT_OK);
    CHECK(tripi_image_edit_backend_init_anima(&actx_notext, &be_anima_notext, err, sizeof(err)) == TRIPI_IMGEDIT_OK);
    CHECK(tripi_image_edit_backend_init_ideogram4(&ictx, &be_i4, err, sizeof(err)) == TRIPI_IMGEDIT_OK);
    CHECK(tripi_image_edit_backend_init_ideogram4(&ictx_dec, &be_i4_dec, err, sizeof(err)) == TRIPI_IMGEDIT_OK);
    CHECK(tripi_image_edit_backend_init_ideogram4(&ictx_notext, &be_i4_notext, err, sizeof(err)) == TRIPI_IMGEDIT_OK);

    TriPiImageEditRegistry *reg = tripi_image_edit_registry_create();
    CHECK(reg != NULL);
    CHECK(tripi_image_edit_registry_register(reg, "anima-gem-2.9b", &be_anima, true) == TRIPI_IMGEDIT_OK);
    CHECK(tripi_image_edit_registry_register(reg, "anima-no-text", &be_anima_notext, false) == TRIPI_IMGEDIT_OK);
    CHECK(tripi_image_edit_registry_register(reg, "ideogram-4", &be_i4, false) == TRIPI_IMGEDIT_OK);
    CHECK(tripi_image_edit_registry_register(reg, "ideogram-4-dec-only", &be_i4_dec, false) == TRIPI_IMGEDIT_OK);
    CHECK(tripi_image_edit_registry_register(reg, "ideogram-4-no-text", &be_i4_notext, false) == TRIPI_IMGEDIT_OK);
    CHECK(tripi_image_edit_registry_count(reg) == 5u);

    /* Open D4 artifact store for response_format="url" */
    TriPiArtifactStoreConfig acfg;
    tripi_artifact_store_config_default(&acfg, art_dir);
    acfg.allow_unscoped_local = true;
    TriPiArtError aerr = TRIPI_ART_OK;
    TriPiArtifactStore *store = tripi_artifact_store_open(&acfg, &aerr, err, sizeof(err));
    CHECK(store != NULL);

    TriPiServerImgEditConfig rcfg;
    tripi_server_imgedit_config_default(&rcfg);
    rcfg.registry            = reg;
    rcfg.artifacts           = store;
    rcfg.get_principal       = test_route_get_principal;
    rcfg.exec_opts.steps     = 2;
    rcfg.include_tripi_stats = true;

    TriPiServerImgEditState *rst = tripi_server_imgedit_create(&rcfg, err, sizeof(err));
    CHECK(rst != NULL);

    TriPiHttpTransport tp = { NULL, -1, 8u * 1024u * 1024u, NULL };
    TriPiHttpRouter router;
    tripi_http_router_init(&router, &tp);
    CHECK(tripi_server_imgedit_register_routes(&router, rst) == 0);

    /* 2a. POST /v1/images/edits -> Anima real Wan 2.1 VAE (b64_json default) */
    DynBuf mp_anima = {0};
    CHECK(mp_add_file(&mp_anima, bnd, "image", "src.png", "image/png", img_png, img_len) == 0);
    CHECK(mp_add_file(&mp_anima, bnd, "mask", "mask.png", "image/png", mask_png, mask_len) == 0);
    CHECK(mp_add_field(&mp_anima, bnd, "prompt", "sunny sky") == 0);
    CHECK(mp_add_field(&mp_anima, bnd, "model", "anima-gem-2.9b") == 0);
    CHECK(mp_close(&mp_anima, bnd) == 0);
    {
        int st = 0; char *body = NULL;
        CHECK(http_post_multipart(&router, "/v1/images/edits", ct, mp_anima.buf, mp_anima.len, false, &st, &body) == 0);
        CHECK(st == 200 && body != NULL);
        CHECK(strstr(body, "\"b64_json\":\"") != NULL);
        CHECK(strstr(body, "\"family\":\"anima\"") != NULL);
        TriPiJson *j = tripi_json_parse(body, strlen(body));
        CHECK(j != NULL);
        const TriPiJson *arr = tripi_json_get(j, "data");
        CHECK(arr != NULL && arr->type == TRIPI_JSON_ARRAY && arr->v.arr.len == 1u);
        const char *b64 = tripi_json_get_str(arr->v.arr.items[0], "b64_json", NULL);
        CHECK(b64 != NULL && b64[0] != '\0');
        uint8_t *dec_png = NULL; size_t dec_len = 0;
        CHECK(tripi_base64_decode(b64, strlen(b64), &dec_png, &dec_len) == 0);
        int32_t pw = 0, ph = 0, pch = 0;
        CHECK(tripi_image_inspect_png_header(dec_png, dec_len, &pw, &ph, &pch, NULL, err, sizeof(err)) == TRIPI_IMGEDIT_OK);
        CHECK(pw == 32 && ph == 32);
        free(dec_png);
        tripi_json_free(j);
        free(body);
    }

    /* 2b. POST /v1/images/edits -> Ideogram 4 real FLUX.2 VAE via Transfer-Encoding: chunked! */
    DynBuf mp_i4 = {0};
    CHECK(mp_add_file(&mp_i4, bnd, "image", "src.png", "image/png", img_png, img_len) == 0);
    CHECK(mp_add_file(&mp_i4, bnd, "mask", "mask.png", "image/png", mask_png, mask_len) == 0);
    CHECK(mp_add_field(&mp_i4, bnd, "prompt", "flux2 edit") == 0);
    CHECK(mp_add_field(&mp_i4, bnd, "model", "ideogram-4") == 0);
    CHECK(mp_close(&mp_i4, bnd) == 0);
    {
        int st = 0; char *body = NULL;
        CHECK(http_post_multipart(&router, "/v1/images/edits", ct, mp_i4.buf, mp_i4.len, true, &st, &body) == 0);
        CHECK(st == 200 && body != NULL);
        CHECK(strstr(body, "\"b64_json\":\"") != NULL);
        CHECK(strstr(body, "\"family\":\"ideogram4\"") != NULL);
        free(body);
    }

    /* 2c. POST /v1/images/edits -> Decoder-only FLUX.2 model returns 501 Not Implemented */
    {
        DynBuf mp_dec = {0};
        CHECK(mp_add_file(&mp_dec, bnd, "image", "src.png", "image/png", img_png, img_len) == 0);
        CHECK(mp_add_field(&mp_dec, bnd, "prompt", "fail closed") == 0);
        CHECK(mp_add_field(&mp_dec, bnd, "model", "ideogram-4-dec-only") == 0);
        CHECK(mp_close(&mp_dec, bnd) == 0);
        int st = 0; char *body = NULL;
        CHECK(http_post_multipart(&router, "/v1/images/edits", ct, mp_dec.buf, mp_dec.len, false, &st, &body) == 0);
        CHECK(st == 501 && body != NULL && strstr(body, "\"error\"") != NULL);
        free(body);
        free(mp_dec.buf);
    }

    /* 2c2. S4-F8 & S4-F9: Unconditioned Ideogram 4 & Anima fail closed 501 on /edits,
     *      while unprompted /variations continues returning 200 OK! */
    {
        DynBuf mp_i4_nt = {0};
        CHECK(mp_add_file(&mp_i4_nt, bnd, "image", "src.png", "image/png", img_png, img_len) == 0);
        CHECK(mp_add_field(&mp_i4_nt, bnd, "prompt", "needs text features") == 0);
        CHECK(mp_add_field(&mp_i4_nt, bnd, "model", "ideogram-4-no-text") == 0);
        CHECK(mp_close(&mp_i4_nt, bnd) == 0);
        int st = 0; char *body = NULL;
        CHECK(http_post_multipart(&router, "/v1/images/edits", ct, mp_i4_nt.buf, mp_i4_nt.len, false, &st, &body) == 0);
        CHECK(st == 501 && body != NULL &&
              strstr(body, "Ideogram 4 prompt-conditioned edits require text encoder features") != NULL);
        free(body);
        free(mp_i4_nt.buf);

        DynBuf mp_i4_var = {0};
        CHECK(mp_add_file(&mp_i4_var, bnd, "image", "src.png", "image/png", img_png, img_len) == 0);
        CHECK(mp_add_field(&mp_i4_var, bnd, "model", "ideogram-4-no-text") == 0);
        CHECK(mp_close(&mp_i4_var, bnd) == 0);
        CHECK(http_post_multipart(&router, "/v1/images/variations", ct, mp_i4_var.buf, mp_i4_var.len, false, &st, &body) == 0);
        CHECK(st == 200 && body != NULL && strstr(body, "\"b64_json\"") != NULL);
        free(body);
        free(mp_i4_var.buf);

        DynBuf mp_an_nt = {0};
        CHECK(mp_add_file(&mp_an_nt, bnd, "image", "src.png", "image/png", img_png, img_len) == 0);
        CHECK(mp_add_field(&mp_an_nt, bnd, "prompt", "needs anima text") == 0);
        CHECK(mp_add_field(&mp_an_nt, bnd, "model", "anima-no-text") == 0);
        CHECK(mp_close(&mp_an_nt, bnd) == 0);
        CHECK(http_post_multipart(&router, "/v1/images/edits", ct, mp_an_nt.buf, mp_an_nt.len, false, &st, &body) == 0);
        CHECK(st == 501 && body != NULL && strstr(body, "text encoder") != NULL);
        free(body);
        free(mp_an_nt.buf);

        DynBuf mp_an_var = {0};
        CHECK(mp_add_file(&mp_an_var, bnd, "image", "src.png", "image/png", img_png, img_len) == 0);
        CHECK(mp_add_field(&mp_an_var, bnd, "model", "anima-no-text") == 0);
        CHECK(mp_close(&mp_an_var, bnd) == 0);
        CHECK(http_post_multipart(&router, "/v1/images/variations", ct, mp_an_var.buf, mp_an_var.len, false, &st, &body) == 0);
        CHECK(st == 200 && body != NULL && strstr(body, "\"b64_json\"") != NULL);
        free(body);
        free(mp_an_var.buf);
    }

    /* 2d. POST /v1/images/variations with response_format=url -> D4 artifact stored & readable */
    DynBuf mp_var_url = {0};
    CHECK(mp_add_file(&mp_var_url, bnd, "image", "src.png", "image/png", img_png, img_len) == 0);
    CHECK(mp_add_field(&mp_var_url, bnd, "response_format", "url") == 0);
    CHECK(mp_close(&mp_var_url, bnd) == 0);
    {
        int st = 0; char *body = NULL;
        CHECK(http_post_multipart(&router, "/v1/images/variations", ct, mp_var_url.buf, mp_var_url.len, false, &st, &body) == 0);
        CHECK(st == 200 && body != NULL);
        TriPiJson *j = tripi_json_parse(body, strlen(body));
        CHECK(j != NULL);
        const TriPiJson *arr = tripi_json_get(j, "data");
        CHECK(arr != NULL && arr->type == TRIPI_JSON_ARRAY && arr->v.arr.len == 1u);
        const char *url = tripi_json_get_str(arr->v.arr.items[0], "url", NULL);
        const char *aid = tripi_json_get_str(arr->v.arr.items[0], "artifact_id", NULL);
        CHECK(url != NULL && strncmp(url, "/v1/files/img-", 14u) == 0);
        CHECK(aid != NULL && strncmp(aid, "img-", 4u) == 0);
        /* Verify artifact exists and is readable by owning tenant */
        TriPiAuthPrincipal owner = make_principal("tenant-route-e2e");
        uint8_t *art_bytes = NULL; size_t art_len = 0;
        CHECK(tripi_artifact_read_all(store, &owner, aid, 1024u * 1024u, &art_bytes, &art_len, NULL, err, sizeof(err))
              == TRIPI_ART_OK);
        CHECK(art_bytes != NULL && art_len > 32u);
        free(art_bytes);
        tripi_json_free(j);
        free(body);
    }

    /* 2e. response_format=url when artifacts store detached -> 503 Service Unavailable */
    tripi_server_imgedit_set_artifacts(rst, NULL);
    {
        int st = 0; char *body = NULL;
        CHECK(http_post_multipart(&router, "/v1/images/variations", ct, mp_var_url.buf, mp_var_url.len, false, &st, &body) == 0);
        CHECK(st == 503 && body != NULL && strstr(body, "artifacts") != NULL);
        free(body);
    }
    tripi_server_imgedit_set_artifacts(rst, store);

    /* 2f. Error mapping checks: 415 non-multipart, 400 mask on variations, 400 mask mismatch */
    {
        int st = 0; char *body = NULL;
        const char *jbody = "{\"prompt\":\"nope\"}";
        CHECK(http_post_multipart(&router, "/v1/images/edits", "application/json",
                                  (const uint8_t *)jbody, strlen(jbody), false, &st, &body) == 0);
        CHECK(st == 415);
        free(body);

        DynBuf mp_vm = {0};
        CHECK(mp_add_file(&mp_vm, bnd, "image", "src.png", "image/png", img_png, img_len) == 0);
        CHECK(mp_add_file(&mp_vm, bnd, "mask", "mask.png", "image/png", mask_png, mask_len) == 0);
        CHECK(mp_close(&mp_vm, bnd) == 0);
        CHECK(http_post_multipart(&router, "/v1/images/variations", ct, mp_vm.buf, mp_vm.len, false, &st, &body) == 0);
        CHECK(st == 400);
        free(body);
        free(mp_vm.buf);

        DynBuf mp_mm = {0};
        CHECK(mp_add_file(&mp_mm, bnd, "image", "src.png", "image/png", img_png, img_len) == 0);
        CHECK(mp_add_file(&mp_mm, bnd, "mask", "bad.png", "image/png", bad_mask_png, bad_mask_len) == 0);
        CHECK(mp_add_field(&mp_mm, bnd, "prompt", "bad mask") == 0);
        CHECK(mp_close(&mp_mm, bnd) == 0);
        CHECK(http_post_multipart(&router, "/v1/images/edits", ct, mp_mm.buf, mp_mm.len, false, &st, &body) == 0);
        CHECK(st == 400);
        free(body);
        free(mp_mm.buf);
    }

    /* 2g. Dynamic resolver lease acquisition & guaranteed release check */
    {
        TestLeaseResolver lr;
        memset(&lr, 0, sizeof(lr));
        lr.backend = be_anima;

        TriPiServerImgEditConfig lcfg;
        tripi_server_imgedit_config_default(&lcfg);
        lcfg.resolve_backend = test_lease_resolve;
        lcfg.release_backend = test_lease_release;
        lcfg.backend_user    = &lr;
        lcfg.exec_opts.steps = 2;

        TriPiServerImgEditState *lst = tripi_server_imgedit_create(&lcfg, err, sizeof(err));
        CHECK(lst != NULL);
        TriPiHttpRouter lrouter;
        tripi_http_router_init(&lrouter, &tp);
        CHECK(tripi_server_imgedit_register_routes(&lrouter, lst) == 0);

        int st = 0; char *body = NULL;
        CHECK(http_post_multipart(&lrouter, "/v1/images/edits", ct, mp_anima.buf, mp_anima.len, false, &st, &body) == 0);
        CHECK(st == 200 && lr.resolve_calls == 1 && lr.release_calls == 1);
        free(body);
        tripi_server_imgedit_destroy(lst);
    }

    /* 3. TSan concurrent 4-thread HTTP route dispatch against shared router + state + artifact store */
    {
        pthread_t th[4];
        RouteConcArg args[4];
        for (int i = 0; i < 4; i++) {
            args[i].router  = &router;
            args[i].ct      = ct;
            args[i].ok      = 0;
            if ((i % 2) == 0) {
                args[i].path    = "/v1/images/edits";
                args[i].mp_body = mp_i4.buf;
                args[i].mp_len  = mp_i4.len;
            } else {
                args[i].path    = "/v1/images/variations";
                args[i].mp_body = mp_var_url.buf;
                args[i].mp_len  = mp_var_url.len;
            }
            CHECK(pthread_create(&th[i], NULL, route_conc_worker, &args[i]) == 0);
        }
        for (int i = 0; i < 4; i++) {
            pthread_join(th[i], NULL);
            CHECK(args[i].ok == 1);
        }
    }

    free(mp_anima.buf);
    free(mp_i4.buf);
    free(mp_var_url.buf);
    tripi_server_imgedit_destroy(rst);
    tripi_artifact_store_close(store);
    tripi_image_edit_registry_destroy(reg);
    tripi_image_edit_anima_ctx_free_cache(&actx);
    tripi_i4_dit_free(i4_dit);
    tripi_i4_vae_free(flux_dec);
    tripi_i4_vae_free(flux_vae);
    tripi_anima_vae_free(wan_vae);
    free(img_png); free(mask_png); free(bad_mask_png);
    rm_rf(tmpdir);
    return 0;
}

/* ============================================================================
 * Main
 * ============================================================================ */

int main(void) {
    int rc = 0;
    rc |= test_capability_matrix_and_encoder_probe();
    if (rc) return rc;
    printf("[PASS] test_capability_matrix_and_encoder_probe\n");

    rc |= test_png_decode_and_orientation();
    if (rc) return rc;
    printf("[PASS] test_png_decode_and_orientation\n");

    rc |= test_alignment_and_mask_extraction();
    if (rc) return rc;
    printf("[PASS] test_alignment_and_mask_extraction\n");

    rc |= test_latent_math_schedules_and_blending();
    if (rc) return rc;
    printf("[PASS] test_latent_math_schedules_and_blending\n");

    rc |= test_execute_masks_determinism_refusals_and_cancel();
    if (rc) return rc;
    printf("[PASS] test_execute_masks_determinism_refusals_and_cancel\n");

    rc |= test_multipart_and_d4_delivery();
    if (rc) return rc;
    printf("[PASS] test_multipart_and_d4_delivery\n");

    rc |= test_tsan_concurrency_and_cross_thread_cancel();
    if (rc) return rc;
    printf("[PASS] test_tsan_concurrency_and_cross_thread_cancel\n");

    rc |= test_extended_png_dynamic_huff_plte_and_multipart_edge_cases();
    if (rc) return rc;
    printf("[PASS] test_extended_png_dynamic_huff_plte_and_multipart_edge_cases\n");

    rc |= test_phase2c_image_edit_hardening();
    if (rc) return rc;
    printf("[PASS] test_phase2c_image_edit_hardening\n");

    rc |= test_wan21_real_vae_encoder_safetensors();
    if (rc) return rc;
    printf("[PASS] test_wan21_real_vae_encoder_safetensors\n");

    rc |= test_flux2_real_vae_encoder_safetensors();
    if (rc) return rc;
    printf("[PASS] test_flux2_real_vae_encoder_safetensors\n");

    rc |= test_server_routes_imgedit_e2e();
    if (rc) return rc;
    printf("[PASS] test_server_routes_imgedit_e2e\n");

    printf("ALL D5 IMAGE EDIT & VARIATION TESTS PASSED (12/12)\n");
    return 0;
}
