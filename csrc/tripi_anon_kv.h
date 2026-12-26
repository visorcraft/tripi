/*
 * tripi_anon_kv.h - Write-Return-Reserve Lazy Anonymous KV Backing + MADV_DONTNEED
 *
 * Strictly for CPU and host-mirror KV buffers ONLY.
 * NEVER use on /dev/aipu MAP_SHARED DMA rings or device-mapped memory!
 *
 * Properties:
 *   - Reserves virtual address space with mmap(MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE)
 *     without eager memset(0), so physical RSS stays 0 until pages are written.
 *   - Releases physical RSS back to the OS on slot reset/eviction via madvise(MADV_DONTNEED)
 *     (which also guarantees fresh zero-filled pages on subsequent Linux access).
 *   - Page-aligned base pointer automatically satisfies 64-byte SIMD alignment.
 */
#ifndef TRIPI_ANON_KV_H
#define TRIPI_ANON_KV_H

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__linux__) || defined(__unix__) || defined(__APPLE__)
#include <sys/mman.h>
#include <unistd.h>
#define TRIPI_ANON_KV_HAVE_MMAP 1
#ifndef MAP_ANONYMOUS
#ifdef MAP_ANON
#define MAP_ANONYMOUS MAP_ANON
#endif
#endif
#ifndef MAP_NORESERVE
#define MAP_NORESERVE 0
#endif
#else
#define TRIPI_ANON_KV_HAVE_MMAP 0
#endif

static inline size_t tripi_anon_kv_page_size(void) {
#if TRIPI_ANON_KV_HAVE_MMAP
    long ps = sysconf(_SC_PAGESIZE);
    if (ps > 0 && (((size_t)ps & ((size_t)ps - 1u)) == 0u)) {
        return (size_t)ps;
    }
#endif
    return 4096u;
}

static inline size_t tripi_anon_kv_round_up(size_t nbytes) {
    if (nbytes == 0u) return 0u;
    size_t ps = tripi_anon_kv_page_size();
    if (nbytes > SIZE_MAX - (ps - 1u)) return 0u;
    return (nbytes + ps - 1u) & ~(ps - 1u);
}

/* Allocate lazy zero-on-demand anonymous virtual memory (0 physical RSS until written).
 * Returns NULL on nbytes == 0, overflow, or allocation failure.
 * Sets *out_map_bytes to the actual mapping length passed to tripi_anon_kv_dontneed / free. */
static inline void *tripi_anon_kv_alloc(size_t nbytes, size_t *out_map_bytes) {
    if (out_map_bytes) *out_map_bytes = 0u;
    if (nbytes == 0u) return NULL;
#if TRIPI_ANON_KV_HAVE_MMAP && defined(MAP_ANONYMOUS)
    size_t map_sz = tripi_anon_kv_round_up(nbytes);
    if (map_sz == 0u) return NULL;
    void *p = mmap(NULL, map_sz, PROT_READ | PROT_WRITE,
                   MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (p == MAP_FAILED) return NULL;
#ifdef MADV_NOHUGEPAGE
    /* Preserve 4 KiB demand-paging granularity on THP=always kernels so short prompts
     * and active-prefix copies do not fault in 2 MiB huge pages unnecessarily. */
    (void)madvise(p, map_sz, MADV_NOHUGEPAGE);
#endif
    if (out_map_bytes) *out_map_bytes = map_sz;
    return p;
#else
    size_t sz = (nbytes + 63u) & ~63u;
    if (sz < nbytes) return NULL;
    void *p = NULL;
    if (posix_memalign(&p, 64u, sz) != 0) return NULL;
    memset(p, 0, sz);
    if (out_map_bytes) *out_map_bytes = sz;
    return p;
#endif
}

/* Release physical pages back to the OS and return the range to a zeroed state.
 * Safe no-op on NULL / 0 bytes. */
static inline void tripi_anon_kv_dontneed(void *ptr, size_t map_bytes) {
    if (!ptr || map_bytes == 0u) return;
#if TRIPI_ANON_KV_HAVE_MMAP && defined(MAP_ANONYMOUS) && defined(MADV_DONTNEED)
    int rc = madvise(ptr, map_bytes, MADV_DONTNEED);
#if !defined(__linux__)
    /* Non-Linux POSIX kernels do not guarantee zero-fill after MADV_DONTNEED. */
    (void)rc;
    memset(ptr, 0, map_bytes);
#else
    if (rc != 0) {
        memset(ptr, 0, map_bytes);
    }
#endif
#else
    memset(ptr, 0, map_bytes);
#endif
}

/* Unmap / free a buffer returned by tripi_anon_kv_alloc(). Safe no-op on NULL / 0 bytes. */
static inline void tripi_anon_kv_free(void *ptr, size_t map_bytes) {
    if (!ptr || map_bytes == 0u) return;
#if TRIPI_ANON_KV_HAVE_MMAP && defined(MAP_ANONYMOUS)
    (void)munmap(ptr, map_bytes);
#else
    free(ptr);
#endif
}

#endif /* TRIPI_ANON_KV_H */
