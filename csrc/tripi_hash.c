/*
 * tripi_hash.c - Self-contained Pure-C SHA-256 and Multi-Shard GGUF Fingerprinting.
 */
#define _GNU_SOURCE

#include "tripi_hash.h"

#include <errno.h>
#include <fcntl.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#if defined(__aarch64__) && defined(__linux__) && (defined(__GNUC__) || defined(__clang__))
#include <arm_neon.h>
#include <sys/auxv.h>
#ifndef HWCAP_SHA2
#define HWCAP_SHA2 (1UL << 6)
#endif
#define TRIPI_HAVE_ARM64_SHA2_RUNTIME 1
#endif

static const uint32_t K256[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

static inline uint32_t rotr32(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }

static void sha256_transform_scalar(TriPiSha256 *ctx, const uint8_t *blocks, size_t n_blocks) {
    for (size_t b_idx = 0; b_idx < n_blocks; b_idx++) {
        const uint8_t *block = blocks + b_idx * 64u;
        uint32_t w[64];
        for (int i = 0; i < 16; i++) {
            w[i] = ((uint32_t)block[i * 4 + 0] << 24) |
                   ((uint32_t)block[i * 4 + 1] << 16) |
                   ((uint32_t)block[i * 4 + 2] << 8)  |
                   ((uint32_t)block[i * 4 + 3]);
        }
        for (int i = 16; i < 64; i++) {
            uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
            uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19)  ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }

        uint32_t a = ctx->state[0], b = ctx->state[1], c = ctx->state[2], d = ctx->state[3];
        uint32_t e = ctx->state[4], f = ctx->state[5], g = ctx->state[6], h = ctx->state[7];
        for (int i = 0; i < 64; i++) {
            uint32_t S1   = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
            uint32_t ch   = (e & f) ^ ((~e) & g);
            uint32_t tmp1 = h + S1 + ch + K256[i] + w[i];
            uint32_t S0   = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
            uint32_t maj  = (a & b) ^ (a & c) ^ (b & c);
            uint32_t tmp2 = S0 + maj;

            h = g; g = f; f = e; e = d + tmp1;
            d = c; c = b; b = a; a = tmp1 + tmp2;
        }
        ctx->state[0] += a; ctx->state[1] += b; ctx->state[2] += c; ctx->state[3] += d;
        ctx->state[4] += e; ctx->state[5] += f; ctx->state[6] += g; ctx->state[7] += h;
    }
}

#if defined(TRIPI_HAVE_ARM64_SHA2_RUNTIME)
static _Atomic int g_sha2_hw_cap = -1;

static int sha256_use_arm_hw(void) {
    int v = atomic_load_explicit(&g_sha2_hw_cap, memory_order_relaxed);
    if (v >= 0) return v;
    const char *env = getenv("TRIPI_SHA256_SCALAR");
    if (env && env[0] == '1' && env[1] == '\0') {
        v = 0;
    } else {
        unsigned long hwcap = getauxval(AT_HWCAP);
        v = (hwcap & HWCAP_SHA2) ? 1 : 0;
    }
    atomic_store_explicit(&g_sha2_hw_cap, v, memory_order_relaxed);
    return v;
}

__attribute__((target("+crypto")))
static void sha256_transform_arm_sha2(TriPiSha256 *ctx, const uint8_t *blocks, size_t n_blocks) {
    uint32x4_t st0 = vld1q_u32(&ctx->state[0]);
    uint32x4_t st1 = vld1q_u32(&ctx->state[4]);

    #define SHA256_4R(s0, s1, w, kidx) do { \
        uint32x4_t _wk = vaddq_u32((w), vld1q_u32(&K256[(kidx)])); \
        uint32x4_t _t0 = (s0); \
        (s0) = vsha256hq_u32((s0), (s1), _wk); \
        (s1) = vsha256h2q_u32((s1), _t0, _wk); \
    } while (0)
    #define SHA256_SU(w0, w1, w2, w3) \
        (w0) = vsha256su1q_u32(vsha256su0q_u32((w0), (w1)), (w2), (w3))

    for (size_t b = 0; b < n_blocks; b++) {
        const uint8_t *blk = blocks + b * 64u;
        uint32x4_t m0 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(blk + 0)));
        uint32x4_t m1 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(blk + 16)));
        uint32x4_t m2 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(blk + 32)));
        uint32x4_t m3 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(blk + 48)));

        uint32x4_t s0 = st0;
        uint32x4_t s1 = st1;

        SHA256_4R(s0, s1, m0,  0); SHA256_SU(m0, m1, m2, m3);
        SHA256_4R(s0, s1, m1,  4); SHA256_SU(m1, m2, m3, m0);
        SHA256_4R(s0, s1, m2,  8); SHA256_SU(m2, m3, m0, m1);
        SHA256_4R(s0, s1, m3, 12); SHA256_SU(m3, m0, m1, m2);

        SHA256_4R(s0, s1, m0, 16); SHA256_SU(m0, m1, m2, m3);
        SHA256_4R(s0, s1, m1, 20); SHA256_SU(m1, m2, m3, m0);
        SHA256_4R(s0, s1, m2, 24); SHA256_SU(m2, m3, m0, m1);
        SHA256_4R(s0, s1, m3, 28); SHA256_SU(m3, m0, m1, m2);

        SHA256_4R(s0, s1, m0, 32); SHA256_SU(m0, m1, m2, m3);
        SHA256_4R(s0, s1, m1, 36); SHA256_SU(m1, m2, m3, m0);
        SHA256_4R(s0, s1, m2, 40); SHA256_SU(m2, m3, m0, m1);
        SHA256_4R(s0, s1, m3, 44); SHA256_SU(m3, m0, m1, m2);

        SHA256_4R(s0, s1, m0, 48);
        SHA256_4R(s0, s1, m1, 52);
        SHA256_4R(s0, s1, m2, 56);
        SHA256_4R(s0, s1, m3, 60);

        st0 = vaddq_u32(st0, s0);
        st1 = vaddq_u32(st1, s1);
    }

    #undef SHA256_4R
    #undef SHA256_SU

    vst1q_u32(&ctx->state[0], st0);
    vst1q_u32(&ctx->state[4], st1);
}
#endif

static inline void sha256_transform_blocks(TriPiSha256 *ctx, const uint8_t *blocks, size_t n_blocks) {
    if (n_blocks == 0) return;
#if defined(TRIPI_HAVE_ARM64_SHA2_RUNTIME)
    if (sha256_use_arm_hw()) {
        sha256_transform_arm_sha2(ctx, blocks, n_blocks);
        return;
    }
#endif
    sha256_transform_scalar(ctx, blocks, n_blocks);
}

static inline void sha256_transform(TriPiSha256 *ctx, const uint8_t block[64]) {
    sha256_transform_blocks(ctx, block, 1u);
}

void tripi_sha256_init(TriPiSha256 *ctx) {
    ctx->state[0] = 0x6a09e667u; ctx->state[1] = 0xbb67ae85u;
    ctx->state[2] = 0x3c6ef372u; ctx->state[3] = 0xa54ff53au;
    ctx->state[4] = 0x510e527fu; ctx->state[5] = 0x9b05688cu;
    ctx->state[6] = 0x1f83d9abu; ctx->state[7] = 0x5be0cd19u;
    ctx->bitlen = 0;
    ctx->buflen = 0;
}

void tripi_sha256_update(TriPiSha256 *ctx, const void *data, size_t len) {
    if (len == 0) return;
    const uint8_t *p = (const uint8_t *)data;
    if (ctx->buflen > 0) {
        size_t take = 64u - ctx->buflen;
        if (len < take) take = len;
        memcpy(ctx->buf + ctx->buflen, p, take);
        ctx->buflen += take;
        p   += take;
        len -= take;
        if (ctx->buflen == 64u) {
            sha256_transform(ctx, ctx->buf);
            ctx->bitlen += 512ULL;
            ctx->buflen = 0;
        }
    }
    if (len >= 64u) {
        size_t n_blocks = len >> 6;
        sha256_transform_blocks(ctx, p, n_blocks);
        size_t consumed = n_blocks << 6;
        ctx->bitlen += (uint64_t)consumed * 8ULL;
        p   += consumed;
        len -= consumed;
    }
    if (len > 0) {
        memcpy(ctx->buf, p, len);
        ctx->buflen = len;
    }
}

void tripi_sha256_final(TriPiSha256 *ctx, uint8_t out[TRIPI_SHA256_BYTES]) {
    uint64_t total_bits = ctx->bitlen + (uint64_t)ctx->buflen * 8ULL;
    ctx->buf[ctx->buflen++] = 0x80u;
    if (ctx->buflen > 56u) {
        memset(ctx->buf + ctx->buflen, 0, 64u - ctx->buflen);
        sha256_transform(ctx, ctx->buf);
        ctx->buflen = 0;
    }
    memset(ctx->buf + ctx->buflen, 0, 56u - ctx->buflen);
    for (int i = 0; i < 8; i++) {
        ctx->buf[56 + i] = (uint8_t)(total_bits >> (56 - i * 8));
    }
    sha256_transform(ctx, ctx->buf);
    for (int i = 0; i < 8; i++) {
        out[i * 4 + 0] = (uint8_t)(ctx->state[i] >> 24);
        out[i * 4 + 1] = (uint8_t)(ctx->state[i] >> 16);
        out[i * 4 + 2] = (uint8_t)(ctx->state[i] >> 8);
        out[i * 4 + 3] = (uint8_t)(ctx->state[i]);
    }
}

void tripi_sha256_hex(const uint8_t digest[TRIPI_SHA256_BYTES], char out_hex[TRIPI_SHA256_HEX]) {
    static const char HEX[] = "0123456789abcdef";
    for (int i = 0; i < TRIPI_SHA256_BYTES; i++) {
        out_hex[i * 2 + 0] = HEX[(digest[i] >> 4) & 0xFu];
        out_hex[i * 2 + 1] = HEX[digest[i] & 0xFu];
    }
    out_hex[64] = '\0';
}

void tripi_sha256_bytes_hex(const void *data, size_t len, char out_hex[TRIPI_SHA256_HEX]) {
    TriPiSha256 ctx;
    uint8_t dig[TRIPI_SHA256_BYTES];
    tripi_sha256_init(&ctx);
    tripi_sha256_update(&ctx, data, len);
    tripi_sha256_final(&ctx, dig);
    tripi_sha256_hex(dig, out_hex);
}

static int sha256_fd_full_update(TriPiSha256 *ctx, int fd) {
    uint8_t *buf = (uint8_t *)malloc(1u << 20);
    if (!buf) return -1;
    off_t off = 0;
    for (;;) {
        ssize_t got = pread(fd, buf, 1u << 20, off);
        if (got < 0) {
            if (errno == EINTR) continue;
            free(buf);
            return -1;
        }
        if (got == 0) break;
        tripi_sha256_update(ctx, buf, (size_t)got);
        off += got;
    }
    free(buf);
    return 0;
}

int tripi_sha256_file_full(const char *path, char out_hex[TRIPI_SHA256_HEX]) {
    if (!path || !out_hex) return -1;
    int fd = -1;
    do {
        fd = open(path, O_RDONLY | O_CLOEXEC | O_NONBLOCK);
    } while (fd < 0 && errno == EINTR);
    if (fd < 0) return -1;
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0) {
        close(fd);
        return -1;
    }
    TriPiSha256 ctx;
    tripi_sha256_init(&ctx);
    int rc = sha256_fd_full_update(&ctx, fd);
    close(fd);
    if (rc != 0) return -1;
    uint8_t dig[TRIPI_SHA256_BYTES];
    tripi_sha256_final(&ctx, dig);
    tripi_sha256_hex(dig, out_hex);
    return 0;
}

static int sha256_fd_fast_update(TriPiSha256 *ctx, int fd, uint64_t file_size) {
    tripi_sha256_update(ctx, &file_size, sizeof(file_size));
    const size_t WIN = 65536u;
    uint8_t *buf = (uint8_t *)malloc(WIN);
    if (!buf) return -1;
    if (file_size <= 3ULL * WIN) {
        off_t off = 0;
        while ((uint64_t)off < file_size) {
            size_t want = ((file_size - (uint64_t)off) < WIN) ? (size_t)(file_size - (uint64_t)off) : WIN;
            ssize_t got = pread(fd, buf, want, off);
            if (got < 0) {
                if (errno == EINTR) continue;
                free(buf);
                return -1;
            }
            if (got == 0) { free(buf); return -1; }
            tripi_sha256_update(ctx, buf, (size_t)got);
            off += got;
        }
    } else {
        uint64_t offs[3] = { 0ULL, (file_size / 2ULL) - (WIN / 2ULL), file_size - WIN };
        for (int k = 0; k < 3; k++) {
            size_t done = 0;
            while (done < WIN) {
                ssize_t got = pread(fd, buf + done, WIN - done, (off_t)(offs[k] + done));
                if (got < 0) {
                    if (errno == EINTR) continue;
                    free(buf);
                    return -1;
                }
                if (got == 0) { free(buf); return -1; }
                done += (size_t)got;
            }
            tripi_sha256_update(ctx, buf, WIN);
        }
    }
    free(buf);
    return 0;
}

int tripi_sha256_fd_fast(int fd, uint64_t file_size, char out_hex[TRIPI_SHA256_HEX]) {
    if (fd < 0 || !out_hex) return -1;
    TriPiSha256 ctx;
    tripi_sha256_init(&ctx);
    if (sha256_fd_fast_update(&ctx, fd, file_size) != 0) return -1;
    uint8_t dig[TRIPI_SHA256_BYTES];
    tripi_sha256_final(&ctx, dig);
    tripi_sha256_hex(dig, out_hex);
    return 0;
}

int tripi_sha256_file_fast(const char *path, char out_hex[TRIPI_SHA256_HEX]) {
    if (!path || !out_hex) return -1;
    int fd = -1;
    do {
        fd = open(path, O_RDONLY | O_CLOEXEC | O_NONBLOCK);
    } while (fd < 0 && errno == EINTR);
    if (fd < 0) return -1;
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0) { close(fd); return -1; }
    int rc = tripi_sha256_fd_fast(fd, (uint64_t)st.st_size, out_hex);
    close(fd);
    return rc;
}
