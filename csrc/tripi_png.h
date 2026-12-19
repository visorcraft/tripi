/*
 * tripi_png.h - Zero-dependency C11 PNG and Base64 encoder/decoder.
 *
 * Produces RFC 2083 / RFC 1950 / RFC 1951 compliant PNG images (8-bit
 * Grayscale, RGB, or RGBA) without external libpng or zlib dependencies,
 * plus RFC 4648 Base64 encoding/decoding for HTTP JSON image responses.
 */
#ifndef TRIPI_PNG_H
#define TRIPI_PNG_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Encode raw 8-bit pixels (row-major, channels = 1, 3, or 4) into a valid PNG
 * byte buffer allocated with malloc(). Caller frees *out_buf.
 * Returns 0 on success, -1 on error. */
int tripi_png_encode_mem(
    const uint8_t *pixels,
    int width,
    int height,
    int channels,
    uint8_t **out_buf,
    size_t *out_len
);

/* Encode raw 8-bit pixels (channels = 1, 3, or 4) and write atomically to path.
 * Returns 0 on success, -1 on error. */
int tripi_png_write_file(
    const char *path,
    const uint8_t *pixels,
    int width,
    int height,
    int channels
);

/* RFC 4648 Base64 encode. Returns newly allocated null-terminated string
 * (caller frees), or NULL on allocation failure. out_len (optional) receives
 * string length excluding the trailing NUL. */
char *tripi_base64_encode(const uint8_t *data, size_t len, size_t *out_len);

/* RFC 4648 Base64 decode. Allocates *out_data (caller frees) and sets *out_len.
 * Returns 0 on success, -1 on invalid input or allocation failure. */
int tripi_base64_decode(
    const char *b64,
    size_t b64_len,
    uint8_t **out_data,
    size_t *out_len
);

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_PNG_H */
