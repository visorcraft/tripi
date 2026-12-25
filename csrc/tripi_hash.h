/*
 * tripi_hash.h - Self-contained Pure-C SHA-256, CSPRNG, Keyed SipHash-2-4,
 *                and Multi-Shard GGUF Fingerprinting.
 *
 * Used across TNPU 3-way manifests, persistent CPU/GPU pack caches, drafter
 * manifests, benchmark prompt hashes, visual embedding keys, split-prefix IDs,
 * and DoS-resistant keyed hash tables.
 */
#ifndef TRIPI_HASH_H
#define TRIPI_HASH_H

#include <stddef.h>
#include <stdint.h>

#include "tripi_siphash.h"

#ifdef __cplusplus
extern "C" {
#endif

#define TRIPI_SHA256_BYTES 32
#define TRIPI_SHA256_HEX   65 /* 64 hex chars + NUL */

typedef struct {
    uint32_t state[8];
    uint64_t bitlen;
    uint8_t  buf[64];
    size_t   buflen;
} TriPiSha256;

void tripi_sha256_init(TriPiSha256 *ctx);
void tripi_sha256_update(TriPiSha256 *ctx, const void *data, size_t len);
void tripi_sha256_final(TriPiSha256 *ctx, uint8_t out[TRIPI_SHA256_BYTES]);
void tripi_sha256_hex(const uint8_t digest[TRIPI_SHA256_BYTES], char out_hex[TRIPI_SHA256_HEX]);

/* Convenience one-shot helpers */
void tripi_sha256_bytes_hex(const void *data, size_t len, char out_hex[TRIPI_SHA256_HEX]);
int  tripi_sha256_file_full(const char *path, char out_hex[TRIPI_SHA256_HEX]);
/* Fast deterministic file fingerprint (<1 ms): hashes file size + up to 64 KiB head, mid, and tail. */
int  tripi_sha256_fd_fast(int fd, uint64_t file_size, char out_hex[TRIPI_SHA256_HEX]);
int  tripi_sha256_file_fast(const char *path, char out_hex[TRIPI_SHA256_HEX]);

/* Ordered multi-shard GGUF model fingerprint (hashes EVERY shard's size + head/mid/tail + tensor table).
 * Forward-declared TriPiGguf to keep header lightweight. */
struct TriPiGguf;
int tripi_hash_gguf_model(const struct TriPiGguf *g, int full_sha256, char out_hex[TRIPI_SHA256_HEX]);

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_HASH_H */
