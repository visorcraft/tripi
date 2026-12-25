/*
 * tripi_siphash.h - Self-contained Pure-C11 CSPRNG and Keyed SipHash-2-4 PRF.
 *
 * Header-only with zero extra .c link dependencies so standalone host unit
 * tests and libraries compile without additional objects or -pthread.
 *
 * Security invariants:
 * - Zero abort()/exit() calls.
 * - Uses Linux getrandom(2) with EINTR/short-read handling, falling back to
 *   /dev/urandom (O_CLOEXEC), and finally a mixed monotonic/pid/ASLR/counter
 *   fallback (never leaving output uninitialized).
 * - Implements the exact Aumasson-Bernstein SipHash-2-4 specification.
 * - tripi_siphash24_proc() uses a TSan-safe C11 atomic 3-state release/acquire
 *   spin-init (0=uninit, 1=initing, 2=ready) with zero -pthread dependency.
 *   Note: because this header is header-only, tripi_siphash24_proc()'s lazy
 *   key is scoped to the translation unit; callers sharing hashes across
 *   translation units should pass an explicit per-table key from
 *   tripi_siphash24_random_key().
 */
#ifndef TRIPI_SIPHASH_H
#define TRIPI_SIPHASH_H

#include <errno.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <time.h>

#if defined(__linux__) || defined(__unix__) || defined(__APPLE__)
#include <fcntl.h>
#include <unistd.h>
#if defined(_GNU_SOURCE) || defined(_DEFAULT_SOURCE) || defined(_POSIX_C_SOURCE)
#include <sched.h>
#define TRIPI_SIPHASH_HAVE_SCHED_YIELD 1
#endif
#endif

#if defined(__linux__) && defined(__has_include)
#if __has_include(<sys/random.h>)
#include <sys/random.h>
#define TRIPI_SIPHASH_HAVE_GETRANDOM 1
#endif
#endif

#ifdef __cplusplus
#include <atomic>
#define TRIPI_SIPHASH_ATOMIC(T) std::atomic<T>
#define tripi_siphash_atomic_load_acq(p) ((p)->load(std::memory_order_acquire))
#define tripi_siphash_atomic_store_rel(p, v) ((p)->store((v), std::memory_order_release))
#define tripi_siphash_atomic_cas_acq_rel(p, exp, des) \
    ((p)->compare_exchange_strong(*(exp), (des), std::memory_order_acq_rel, std::memory_order_acquire))
#define tripi_siphash_atomic_fetch_add_rlx(p, v) ((p)->fetch_add((v), std::memory_order_relaxed))
#else
#include <stdatomic.h>
#define TRIPI_SIPHASH_ATOMIC(T) _Atomic T
#define tripi_siphash_atomic_load_acq(p) atomic_load_explicit((p), memory_order_acquire)
#define tripi_siphash_atomic_store_rel(p, v) atomic_store_explicit((p), (v), memory_order_release)
#define tripi_siphash_atomic_cas_acq_rel(p, exp, des) \
    atomic_compare_exchange_strong_explicit((p), (exp), (des), memory_order_acq_rel, memory_order_acquire)
#define tripi_siphash_atomic_fetch_add_rlx(p, v) atomic_fetch_add_explicit((p), (v), memory_order_relaxed)
#endif

#ifdef __cplusplus
extern "C" {
#endif

static inline uint64_t tripi_siphash_load_le64(const uint8_t *p) {
    return ((uint64_t)p[0])       |
           ((uint64_t)p[1] <<  8) |
           ((uint64_t)p[2] << 16) |
           ((uint64_t)p[3] << 24) |
           ((uint64_t)p[4] << 32) |
           ((uint64_t)p[5] << 40) |
           ((uint64_t)p[6] << 48) |
           ((uint64_t)p[7] << 56);
}

static inline uint64_t tripi_siphash_rotl64(uint64_t x, unsigned int b) {
    return (x << b) | (x >> (64u - b));
}

/*
 * Exact Aumasson-Bernstein SipHash-2-4.
 * Official reference vector:
 *   key bytes 00..0f -> k0 = 0x0706050403020100ULL, k1 = 0x0f0e0d0c0b0a0908ULL
 *   in  bytes 00..0e (len = 15) -> 0xa129ca6149be45e5ULL
 */
static inline uint64_t tripi_siphash24(const void *data, size_t len, uint64_t k0, uint64_t k1) {
    uint64_t v0 = 0x736f6d6570736575ULL ^ k0;
    uint64_t v1 = 0x646f72616e646f6dULL ^ k1;
    uint64_t v2 = 0x6c7967656e657261ULL ^ k0;
    uint64_t v3 = 0x7465646279746573ULL ^ k1;

    const uint8_t *in = (const uint8_t *)data;
    if (!in) len = 0u;

    const size_t nblocks = len >> 3;
    const size_t rem     = len & 7u;

#define TRIPI_SIPROUND() do {                                        \
        v0 += v1; v1 = tripi_siphash_rotl64(v1, 13u); v1 ^= v0;      \
        v0 = tripi_siphash_rotl64(v0, 32u);                          \
        v2 += v3; v3 = tripi_siphash_rotl64(v3, 16u); v3 ^= v2;      \
        v0 += v3; v3 = tripi_siphash_rotl64(v3, 21u); v3 ^= v0;      \
        v2 += v1; v1 = tripi_siphash_rotl64(v1, 17u); v1 ^= v2;      \
        v2 = tripi_siphash_rotl64(v2, 32u);                          \
    } while (0)

    for (size_t i = 0; i < nblocks; i++) {
        uint64_t m = tripi_siphash_load_le64(in);
        in += 8;
        v3 ^= m;
        TRIPI_SIPROUND();
        TRIPI_SIPROUND();
        v0 ^= m;
    }

    uint64_t b = ((uint64_t)len & 0xffULL) << 56;
    if (in && rem > 0u) {
        for (size_t i = 0; i < rem; i++) {
            b |= ((uint64_t)in[i]) << (i * 8u);
        }
    }

    v3 ^= b;
    TRIPI_SIPROUND();
    TRIPI_SIPROUND();
    v0 ^= b;

    v2 ^= 0xffULL;
    TRIPI_SIPROUND();
    TRIPI_SIPROUND();
    TRIPI_SIPROUND();
    TRIPI_SIPROUND();

#undef TRIPI_SIPROUND

    return v0 ^ v1 ^ v2 ^ v3;
}

/*
 * Non-cryptographic fallback mixer used only if both getrandom(2) and
 * /dev/urandom fail (e.g., FD exhaustion or restricted sandbox). Guarantees
 * output is never left uninitialized and differs across calls.
 */
static inline void tripi_csprng_fallback_fill(uint8_t *dst, size_t len) {
    static TRIPI_SIPHASH_ATOMIC(uint64_t) s_fallback_ctr = 0;
    uint64_t ctr = tripi_siphash_atomic_fetch_add_rlx(&s_fallback_ctr, 1ULL);
    uint64_t t_mono = 0;
    uint64_t t_real = 0;
#if defined(CLOCK_MONOTONIC)
    {
        struct timespec ts_m;
        if (clock_gettime(CLOCK_MONOTONIC, &ts_m) == 0) {
            t_mono = ((uint64_t)ts_m.tv_sec << 32) ^ (uint64_t)ts_m.tv_nsec;
        }
    }
#endif
#if defined(CLOCK_REALTIME)
    {
        struct timespec ts_r;
        if (clock_gettime(CLOCK_REALTIME, &ts_r) == 0) {
            t_real = ((uint64_t)ts_r.tv_sec << 32) ^ (uint64_t)ts_r.tv_nsec;
        }
    }
#else
    t_real = (uint64_t)time(NULL);
#endif
    uint64_t pid_mix = 0;
#if defined(__linux__) || defined(__unix__) || defined(__APPLE__)
    pid_mix = (uint64_t)getpid();
#endif
    uintptr_t addr_stack = (uintptr_t)&ctr;
    uintptr_t addr_dst   = (uintptr_t)dst;

    uint64_t z0 = t_mono ^ (pid_mix * 0x9e3779b97f4a7c15ULL) ^ (uint64_t)addr_stack ^ ctr;
    z0 = (z0 ^ (z0 >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z0 = (z0 ^ (z0 >> 27)) * 0x94d049bb133111ebULL;
    uint64_t k0 = z0 ^ (z0 >> 31);

    uint64_t z1 = t_real ^ ((uint64_t)addr_dst * 0x9e3779b97f4a7c15ULL) ^
                  (ctr * 0x517cc1b727220a95ULL) ^ 0x6a09e667bb67ae85ULL;
    z1 = (z1 ^ (z1 >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z1 = (z1 ^ (z1 >> 27)) * 0x94d049bb133111ebULL;
    uint64_t k1 = z1 ^ (z1 >> 31);

    uint64_t blk = 0;
    size_t off = 0;
    while (off < len) {
        uint8_t msg[8];
        for (size_t i = 0; i < 8u; i++) {
            msg[i] = (uint8_t)(blk >> (i * 8u));
        }
        uint64_t word = tripi_siphash24(msg, sizeof(msg), k0, k1);
        size_t take = len - off;
        if (take > 8u) take = 8u;
        for (size_t i = 0; i < take; i++) {
            dst[off + i] = (uint8_t)(word >> (i * 8u));
        }
        off += take;
        blk++;
    }
}

/*
 * Fill `len` bytes at `out` with cryptographically strong OS randomness.
 * Handles EINTR and short reads. Returns true if all bytes were obtained
 * from the OS CSPRNG (getrandom(2) or /dev/urandom); returns false if `out`
 * is NULL (for len > 0) or if the OS CSPRNG was unavailable (in which case
 * remaining bytes are still filled with a non-crypto monotonic/pid fallback).
 */
static inline bool tripi_csprng_bytes(void *out, size_t len) {
    if (len == 0u) return true;
    if (!out) return false;

    int saved_errno = errno;
    uint8_t *dst = (uint8_t *)out;
    size_t got = 0;

#if defined(TRIPI_SIPHASH_HAVE_GETRANDOM)
    while (got < len) {
        ssize_t r = getrandom(dst + got, len - got, 0);
        if (r > 0) {
            got += (size_t)r;
            continue;
        }
        if (r < 0 && errno == EINTR) continue;
        break;
    }
    if (got == len) {
        errno = saved_errno;
        return true;
    }
#endif

#if defined(__linux__) || defined(__unix__) || defined(__APPLE__)
    {
        int oflags = O_RDONLY;
#ifdef O_CLOEXEC
        oflags |= O_CLOEXEC;
#endif
        int fd = -1;
        do {
            fd = open("/dev/urandom", oflags);
        } while (fd < 0 && errno == EINTR);
        if (fd >= 0) {
            while (got < len) {
                ssize_t r = read(fd, dst + got, len - got);
                if (r > 0) {
                    got += (size_t)r;
                    continue;
                }
                if (r < 0 && errno == EINTR) continue;
                break;
            }
            close(fd);
        }
    }
    if (got == len) {
        errno = saved_errno;
        return true;
    }
#endif

    tripi_csprng_fallback_fill(dst + got, len - got);
    errno = saved_errno;
    return false;
}

/* Generate a fresh 128-bit random SipHash-2-4 key (for per-table keying). */
static inline void tripi_siphash24_random_key(uint64_t *k0, uint64_t *k1) {
    uint8_t raw[16];
    (void)tripi_csprng_bytes(raw, sizeof(raw));
    if (k0) *k0 = tripi_siphash_load_le64(raw);
    if (k1) *k1 = tripi_siphash_load_le64(raw + 8);
}

/*
 * TSan-safe lazy-initialized random-keyed SipHash-2-4 without -pthread.
 * Uses a 3-state atomic spin-init (0=uninit, 1=initing, 2=ready) with
 * release/acquire ordering so concurrent callers never race on key init.
 */
static inline uint64_t tripi_siphash24_proc(const void *data, size_t len) {
    static TRIPI_SIPHASH_ATOMIC(int) s_state = 0;
    static uint64_t                  s_k0 = 0;
    static uint64_t                  s_k1 = 0;

    if (tripi_siphash_atomic_load_acq(&s_state) != 2) {
        int expected = 0;
        if (tripi_siphash_atomic_cas_acq_rel(&s_state, &expected, 1)) {
            uint64_t k0 = 0;
            uint64_t k1 = 0;
            tripi_siphash24_random_key(&k0, &k1);
            s_k0 = k0;
            s_k1 = k1;
            tripi_siphash_atomic_store_rel(&s_state, 2);
        } else {
            while (tripi_siphash_atomic_load_acq(&s_state) != 2) {
#if defined(TRIPI_SIPHASH_HAVE_SCHED_YIELD)
                sched_yield();
#endif
            }
        }
    }
    return tripi_siphash24(data, len, s_k0, s_k1);
}

#ifdef __cplusplus
}
#endif

#undef TRIPI_SIPHASH_ATOMIC
#undef tripi_siphash_atomic_load_acq
#undef tripi_siphash_atomic_store_rel
#undef tripi_siphash_atomic_cas_acq_rel
#undef tripi_siphash_atomic_fetch_add_rlx
#undef TRIPI_SIPHASH_HAVE_SCHED_YIELD
#undef TRIPI_SIPHASH_HAVE_GETRANDOM

#endif /* TRIPI_SIPHASH_H */
