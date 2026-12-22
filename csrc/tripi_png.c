/*
 * tripi_png.c - Zero-dependency C11 PNG and Base64 encoder/decoder.
 */
#define _GNU_SOURCE

#include "tripi_png.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---- CRC-32 (IEEE 802.3 / PNG) ---- */

static uint32_t g_crc32_table[256];
static int      g_crc32_ready = 0;

static void crc32_init_table(void) {
    if (__atomic_load_n(&g_crc32_ready, __ATOMIC_ACQUIRE)) return;
    for (uint32_t i = 0; i < 256; i++) {
        uint32_t c = i;
        for (int k = 0; k < 8; k++) {
            c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
        }
        g_crc32_table[i] = c;
    }
    __atomic_store_n(&g_crc32_ready, 1, __ATOMIC_RELEASE);
}

static uint32_t crc32_update(uint32_t crc, const uint8_t *buf, size_t len) {
    crc32_init_table();
    uint32_t c = crc ^ 0xFFFFFFFFu;
    for (size_t i = 0; i < len; i++) {
        c = g_crc32_table[(c ^ buf[i]) & 0xFFu] ^ (c >> 8);
    }
    return c ^ 0xFFFFFFFFu;
}

/* ---- Adler-32 (RFC 1950) ---- */

static uint32_t adler32_update(uint32_t adler, const uint8_t *buf, size_t len) {
    const uint32_t MOD_ADLER = 65521u;
    uint32_t s1 = adler & 0xFFFFu;
    uint32_t s2 = (adler >> 16) & 0xFFFFu;
    size_t i = 0;
    while (i < len) {
        size_t chunk = len - i;
        if (chunk > 5552u) chunk = 5552u;
        for (size_t k = 0; k < chunk; k++) {
            s1 += buf[i + k];
            s2 += s1;
        }
        s1 %= MOD_ADLER;
        s2 %= MOD_ADLER;
        i += chunk;
    }
    return (s2 << 16) | s1;
}

static void put_be32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)((v >> 24) & 0xFFu);
    p[1] = (uint8_t)((v >> 16) & 0xFFu);
    p[2] = (uint8_t)((v >> 8) & 0xFFu);
    p[3] = (uint8_t)(v & 0xFFu);
}

static void put_le16(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
}

int tripi_png_encode_mem(
    const uint8_t *pixels,
    int width,
    int height,
    int channels,
    uint8_t **out_buf,
    size_t *out_len
) {
    if (!pixels || !out_buf || !out_len) return -1;
    if (width <= 0 || height <= 0 || width > 32768 || height > 32768) return -1;

    uint8_t color_type = 0;
    if (channels == 1)      color_type = 0; /* Grayscale */
    else if (channels == 3) color_type = 2; /* Truecolor RGB */
    else if (channels == 4) color_type = 6; /* Truecolor RGBA */
    else return -1;

    size_t row_bytes = (size_t)width * (size_t)channels;
    size_t scanline_bytes = 1u + row_bytes;
    size_t raw_size = scanline_bytes * (size_t)height;

    /* Number of stored DEFLATE blocks (each up to 65535 bytes) */
    const size_t MAX_BLK = 65535u;
    size_t n_blocks = (raw_size + MAX_BLK - 1u) / MAX_BLK;
    if (n_blocks == 0) n_blocks = 1;

    /* Zlib stream: 2B header + n_blocks * 5B block headers + raw_size + 4B Adler32 */
    size_t zlib_size = 2u + n_blocks * 5u + raw_size + 4u;
    if (zlib_size > 0x7FFFFFFFu) return -1;

    /* PNG total:
     *   8B signature
     * + (12 + 13)B IHDR
     * + (12 + zlib_size)B IDAT
     * + 12B IEND
     */
    size_t total_size = 8u + 25u + (12u + zlib_size) + 12u;
    uint8_t *buf = (uint8_t *)malloc(total_size);
    if (!buf) return -1;

    uint8_t *p = buf;

    /* 1. PNG Signature */
    static const uint8_t sig[8] = { 137, 80, 78, 71, 13, 10, 26, 10 };
    memcpy(p, sig, 8);
    p += 8;

    /* 2. IHDR chunk */
    put_be32(p, 13u);
    p += 4;
    uint8_t *ihdr_start = p;
    memcpy(p, "IHDR", 4);
    p += 4;
    put_be32(p, (uint32_t)width);  p += 4;
    put_be32(p, (uint32_t)height); p += 4;
    *p++ = 8;          /* bit depth */
    *p++ = color_type; /* color type */
    *p++ = 0;          /* compression method: deflate */
    *p++ = 0;          /* filter method: adaptive */
    *p++ = 0;          /* interlace method: none */
    put_be32(p, crc32_update(0u, ihdr_start, 17u));
    p += 4;

    /* 3. IDAT chunk */
    put_be32(p, (uint32_t)zlib_size);
    p += 4;
    uint8_t *idat_start = p;
    memcpy(p, "IDAT", 4);
    p += 4;

    /* Zlib header: CMF=0x78 (deflate, 32K), FLG=0x01 (FCHECK valid, no dict) */
    *p++ = 0x78u;
    *p++ = 0x01u;

    /* Stream scanlines into stored DEFLATE blocks while accumulating Adler-32 */
    uint32_t adler = 1u;
    size_t raw_pos = 0;
    int cur_row = 0;
    size_t cur_col = 0; /* 0 = filter byte, 1..row_bytes = pixel byte index + 1 */

    for (size_t b = 0; b < n_blocks; b++) {
        size_t rem = raw_size - raw_pos;
        size_t blk_len = rem > MAX_BLK ? MAX_BLK : rem;
        uint8_t bfinal = (b + 1u == n_blocks) ? 1u : 0u;

        *p++ = bfinal; /* BFINAL | BTYPE=00 (stored) */
        put_le16(p, (uint16_t)blk_len);               p += 2;
        put_le16(p, (uint16_t)(~(uint16_t)blk_len));  p += 2;

        uint8_t *blk_data = p;
        size_t left = blk_len;
        while (left > 0) {
            if (cur_col == 0) {
                *p++ = 0u; /* Filter type 0: None */
                cur_col = 1u;
                left--;
                if (left == 0) break;
            }
            size_t row_rem = row_bytes - (cur_col - 1u);
            size_t take = left < row_rem ? left : row_rem;
            memcpy(p, pixels + (size_t)cur_row * row_bytes + (cur_col - 1u), take);
            p += take;
            cur_col += take;
            left -= take;
            if (cur_col == scanline_bytes) {
                cur_row++;
                cur_col = 0;
            }
        }
        adler = adler32_update(adler, blk_data, blk_len);
        raw_pos += blk_len;
    }

    put_be32(p, adler);
    p += 4;
    put_be32(p, crc32_update(0u, idat_start, 4u + zlib_size));
    p += 4;

    /* 4. IEND chunk */
    put_be32(p, 0u);
    p += 4;
    memcpy(p, "IEND", 4);
    p += 4;
    put_be32(p, 0xAE426082u);
    p += 4;

    *out_buf = buf;
    *out_len = (size_t)(p - buf);
    return 0;
}

int tripi_png_write_file(
    const char *path,
    const uint8_t *pixels,
    int width,
    int height,
    int channels
) {
    if (!path || !path[0]) return -1;
    uint8_t *buf = NULL;
    size_t len = 0;
    if (tripi_png_encode_mem(pixels, width, height, channels, &buf, &len) != 0) {
        return -1;
    }
    FILE *f = fopen(path, "wb");
    if (!f) {
        free(buf);
        return -1;
    }
    size_t wrote = fwrite(buf, 1, len, f);
    int rc = (wrote == len && fclose(f) == 0) ? 0 : -1;
    if (wrote != len) fclose(f);
    free(buf);
    return rc;
}

/* ---- RFC 4648 Base64 ---- */

static const char g_b64_enc[65] =
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

char *tripi_base64_encode(const uint8_t *data, size_t len, size_t *out_len) {
    if (!data && len > 0) return NULL;
    size_t enc_len = ((len + 2u) / 3u) * 4u;
    char *out = (char *)malloc(enc_len + 1u);
    if (!out) return NULL;

    size_t i = 0, o = 0;
    while (i + 3u <= len) {
        uint32_t v = ((uint32_t)data[i] << 16) |
                     ((uint32_t)data[i + 1] << 8) |
                     (uint32_t)data[i + 2];
        out[o++] = g_b64_enc[(v >> 18) & 0x3Fu];
        out[o++] = g_b64_enc[(v >> 12) & 0x3Fu];
        out[o++] = g_b64_enc[(v >> 6) & 0x3Fu];
        out[o++] = g_b64_enc[v & 0x3Fu];
        i += 3u;
    }
    size_t rem = len - i;
    if (rem == 1u) {
        uint32_t v = (uint32_t)data[i] << 16;
        out[o++] = g_b64_enc[(v >> 18) & 0x3Fu];
        out[o++] = g_b64_enc[(v >> 12) & 0x3Fu];
        out[o++] = '=';
        out[o++] = '=';
    } else if (rem == 2u) {
        uint32_t v = ((uint32_t)data[i] << 16) | ((uint32_t)data[i + 1] << 8);
        out[o++] = g_b64_enc[(v >> 18) & 0x3Fu];
        out[o++] = g_b64_enc[(v >> 12) & 0x3Fu];
        out[o++] = g_b64_enc[(v >> 6) & 0x3Fu];
        out[o++] = '=';
    }
    out[o] = '\0';
    if (out_len) *out_len = o;
    return out;
}

static const int8_t k_b64_lut[256] = {
    -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
    -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
    -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
    52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-1,-1,-1,
    -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
    15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
    -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
    41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
    -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
    -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
    -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
    -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
    -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
    -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
    -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
    -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
};

int tripi_base64_decode(
    const char *b64,
    size_t b64_len,
    uint8_t **out_data,
    size_t *out_len
) {
    if (!b64 || !out_data || !out_len) return -1;
    while (b64_len > 0 && (b64[b64_len - 1] == '\n' || b64[b64_len - 1] == '\r' || b64[b64_len - 1] == ' ')) {
        b64_len--;
    }
    if (b64_len == 0) {
        uint8_t *empty = (uint8_t *)malloc(1u);
        if (!empty) return -1;
        *out_data = empty;
        *out_len = 0;
        return 0;
    }
    if ((b64_len & 3u) != 0) return -1;

    size_t max_out = (b64_len / 4u) * 3u;
    uint8_t *out = (uint8_t *)malloc(max_out + 1u);
    if (!out) return -1;

    size_t o = 0;
    size_t body_end = b64_len - 4u;
    for (size_t i = 0; i < body_end; i += 4u) {
        int a = k_b64_lut[(unsigned char)b64[i]];
        int b = k_b64_lut[(unsigned char)b64[i + 1]];
        int c = k_b64_lut[(unsigned char)b64[i + 2]];
        int d = k_b64_lut[(unsigned char)b64[i + 3]];
        if ((a | b | c | d) < 0) { free(out); return -1; }
        uint32_t v = ((uint32_t)a << 18) | ((uint32_t)b << 12) | ((uint32_t)c << 6) | (uint32_t)d;
        out[o++] = (uint8_t)((v >> 16) & 0xFFu);
        out[o++] = (uint8_t)((v >> 8) & 0xFFu);
        out[o++] = (uint8_t)(v & 0xFFu);
    }

    int a = k_b64_lut[(unsigned char)b64[body_end]];
    int b = k_b64_lut[(unsigned char)b64[body_end + 1]];
    int pad_c = (b64[body_end + 2] == '=');
    int pad_d = (b64[body_end + 3] == '=');
    if (a < 0 || b < 0) { free(out); return -1; }
    if (pad_c && !pad_d) { free(out); return -1; }
    int c = pad_c ? 0 : k_b64_lut[(unsigned char)b64[body_end + 2]];
    int d = pad_d ? 0 : k_b64_lut[(unsigned char)b64[body_end + 3]];
    if ((!pad_c && c < 0) || (!pad_d && d < 0)) { free(out); return -1; }
    /* RFC 4648 §3.5: reject nonzero canonical padding bits. */
    if (pad_c && (b & 0x0Fu) != 0) { free(out); return -1; }
    if (!pad_c && pad_d && (c & 0x03u) != 0) { free(out); return -1; }
    uint32_t v = ((uint32_t)a << 18) | ((uint32_t)b << 12) | ((uint32_t)c << 6) | (uint32_t)d;
    out[o++] = (uint8_t)((v >> 16) & 0xFFu);
    if (!pad_c) out[o++] = (uint8_t)((v >> 8) & 0xFFu);
    if (!pad_d) out[o++] = (uint8_t)(v & 0xFFu);

    *out_data = out;
    *out_len = o;
    return 0;
}
