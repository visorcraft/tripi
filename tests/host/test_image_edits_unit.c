/*
 * test_image_edits_unit.c - Standalone ASan+UBSan+LSan & TSan unit suite for
 *                           Phase 10 Task D5 (Image Conditioning, Masked
 *                           Latent Edits, Variations & Streaming Multipart).
 */
#define _POSIX_C_SOURCE 200809L

#include <dirent.h>
#include <errno.h>
#include <inttypes.h>
#include <math.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "tripi_image_edit.h"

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

    /* Ideogram 4 & non-image families fail closed as UNSUPPORTED */
    TriPiImageFamily unsupported[] = {
        TRIPI_IMG_FAMILY_IDEOGRAM4,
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

    /* Requesting TRAINED_INPAINT on Anima must fail closed explicitly */
    CHECK(tripi_image_edit_check_capability(TRIPI_IMG_FAMILY_ANIMA, TRIPI_IMG_OP_EDIT,
                                            TRIPI_IMG_EDIT_MODE_TRAINED_INPAINT,
                                            true, 16, 8, err, sizeof(err))
          == TRIPI_IMGEDIT_ERR_UNSUPPORTED_MODE);
    CHECK(strstr(err, "masked_latent_blend") != NULL);
    CHECK(strstr(err, "trained_inpaint") != NULL);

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

    /* Valid Anima + ready 16-ch scale-8 encoder passes */
    CHECK(tripi_image_edit_check_capability(TRIPI_IMG_FAMILY_ANIMA, TRIPI_IMG_OP_EDIT,
                                            TRIPI_IMG_EDIT_MODE_MASKED_LATENT_BLEND,
                                            true, 16, 8, err, sizeof(err))
          == TRIPI_IMGEDIT_OK);

    /* Wan 2.1 encoder tensor verification */
    char missing[128] = {0};
    CHECK(tripi_image_edit_verify_wan_encoder_tensors(mock_has_tensor_decoder_only, NULL,
                                                      missing, sizeof(missing), err, sizeof(err))
          == TRIPI_IMGEDIT_ERR_MISSING_ENCODER);
    CHECK(strcmp(missing, "encoder.conv_in.weight") == 0);

    CHECK(tripi_image_edit_verify_wan_encoder_tensors(mock_has_tensor_partial_enc, NULL,
                                                      missing, sizeof(missing), err, sizeof(err))
          == TRIPI_IMGEDIT_ERR_MISSING_ENCODER);
    CHECK(strcmp(missing, "quant_conv.bias") == 0);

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
    TriPiImageEditBackend be_i4 = be;
    be_i4.family = TRIPI_IMG_FAMILY_IDEOGRAM4;
    ctx.encode_calls = 0;
    CHECK(tripi_image_edit_execute(&req, &be_i4, &opts, &res_mem, err, sizeof(err))
          == TRIPI_IMGEDIT_ERR_UNSUPPORTED_FAMILY);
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

    printf("ALL D5 IMAGE EDIT & VARIATION TESTS PASSED (9/9)\n");
    return 0;
}
