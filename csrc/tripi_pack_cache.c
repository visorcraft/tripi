/*
 * tripi_pack_cache.c - Persistent Fingerprint-Validated CPU & GPU-Head Weight Pack Cache.
 */
#define _GNU_SOURCE

#include "tripi_pack_cache.h"
#include "tripi_io.h"
#include "tripi_paths.h"

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

typedef struct {
    char     magic[8];
    uint32_t version;
    uint32_t header_bytes;
    char     model_fp[65];
    char     pack_kind[31];
    uint32_t n_entries;
    uint32_t reserved;
    uint64_t total_bytes;
} TriPiPackCacheHeader;

typedef struct {
    uint64_t key_hash;
    int32_t  out_fmt;
    int32_t  reserved;
    uint64_t data_off;
    uint64_t data_bytes;
} TriPiPackCacheEntry;

_Static_assert(sizeof(TriPiPackCacheHeader) == 128, "TriPiPackCacheHeader size mismatch");
_Static_assert(sizeof(TriPiPackCacheEntry)  == 32,  "TriPiPackCacheEntry size mismatch");

struct TriPiPackCache {
    uint8_t   *base;
    size_t     size;
    uint32_t   n_entries;
    uint64_t  *offs;
    double     madvise_ms;
};

static uint64_t align64_u64(uint64_t v) {
    return (v + 63ULL) & ~63ULL;
}

uint64_t tripi_pack_item_hash(int idx, int gtype, int N, int K, int ne, int out_fmt) {
    uint64_t h = 14695981039346656037ULL;
    uint64_t vals[6] = {
        (uint64_t)(uint32_t)idx,
        (uint64_t)(uint32_t)gtype,
        (uint64_t)(uint32_t)N,
        (uint64_t)(uint32_t)K,
        (uint64_t)(uint32_t)ne,
        (uint64_t)(uint32_t)out_fmt
    };
    for (int i = 0; i < 6; i++) {
        uint64_t v = vals[i];
        for (int b = 0; b < 8; b++) {
            h ^= (v >> (b * 8)) & 0xFFu;
            h *= 1099511628211ULL;
        }
    }
    return h;
}

static int mkdir_p(const char *path) {
    char tmp[1024];
    size_t len = strlen(path);
    if (len == 0 || len >= sizeof(tmp)) return -1;
    memcpy(tmp, path, len + 1);
    for (char *p = tmp + 1; *p; p++) {
        if (*p == '/') {
            *p = '\0';
            if (mkdir(tmp, 0755) != 0 && errno != EEXIST) return -1;
            *p = '/';
        }
    }
    if (mkdir(tmp, 0755) != 0 && errno != EEXIST) return -1;
    return 0;
}

static int resolve_cache_path(const char *model_fp, const char *pack_kind, char *out, size_t cap, int create_dir) {
    if (!model_fp || strlen(model_fp) < 16 || !pack_kind || !pack_kind[0]) return -1;
    const char *env = getenv("TRIPI_PACK_CACHE_DIR");
    char dir[768];
    if (env && env[0]) {
        if (strcmp(env, "0") == 0 || strcmp(env, "off") == 0 || strcmp(env, "none") == 0) return -1;
        if (tripi_copy_str(dir, sizeof(dir), env) != 0) return -1;
    } else {
        const char *home = getenv("HOME");
        if (home && home[0]) {
            int nd = snprintf(dir, sizeof(dir), "%s/.cache/tripi/packs", home);
            if (nd < 0 || (size_t)nd >= sizeof(dir)) return -1;
        } else {
            if (tripi_copy_str(dir, sizeof(dir), "/tmp/tripi_packs") != 0) return -1;
        }
    }
    if (create_dir && mkdir_p(dir) != 0) return -1;
    int n = snprintf(out, cap, "%s/%.16s_%s.tpack", dir, model_fp, pack_kind);
    return (n > 0 && (size_t)n < cap) ? 0 : -1;
}

TriPiPackCache *tripi_pack_cache_open(
    const char *model_fp,
    const char *pack_kind,
    const TriPiPackItemDesc *expected,
    uint32_t n_items
) {
    if (!expected || n_items == 0) return NULL;
    char path[1024];
    if (resolve_cache_path(model_fp, pack_kind, path, sizeof(path), 0) != 0) return NULL;

    int fd = open(path, O_RDONLY);
    if (fd < 0) return NULL;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < (off_t)sizeof(TriPiPackCacheHeader)) {
        close(fd);
        return NULL;
    }
    size_t fsz = (size_t)st.st_size;
    uint8_t *base = (uint8_t *)mmap(NULL, fsz, PROT_READ, MAP_SHARED, fd, 0);
    close(fd);
    if (base == MAP_FAILED) return NULL;

    const TriPiPackCacheHeader *hdr = (const TriPiPackCacheHeader *)base;
    if (memcmp(hdr->magic, TRIPI_PACK_CACHE_MAGIC, 8) != 0 ||
        hdr->version != TRIPI_PACK_CACHE_VER ||
        hdr->header_bytes != (uint32_t)sizeof(TriPiPackCacheHeader) ||
        hdr->n_entries != n_items ||
        hdr->total_bytes != (uint64_t)fsz ||
        strncmp(hdr->model_fp, model_fp, 64) != 0 ||
        strncmp(hdr->pack_kind, pack_kind, sizeof(hdr->pack_kind) - 1) != 0) {
        munmap(base, fsz);
        return NULL;
    }

    uint64_t dir_end = (uint64_t)sizeof(TriPiPackCacheHeader) + (uint64_t)n_items * sizeof(TriPiPackCacheEntry);
    if (dir_end > (uint64_t)fsz) {
        munmap(base, fsz);
        return NULL;
    }

    const TriPiPackCacheEntry *ents = (const TriPiPackCacheEntry *)(base + sizeof(TriPiPackCacheHeader));
    uint64_t *offs = (uint64_t *)malloc((size_t)n_items * sizeof(uint64_t));
    if (!offs) {
        munmap(base, fsz);
        return NULL;
    }
    for (uint32_t i = 0; i < n_items; i++) {
        if (ents[i].key_hash != expected[i].key_hash ||
            ents[i].out_fmt  != expected[i].out_fmt ||
            ents[i].data_bytes != expected[i].data_bytes ||
            (ents[i].data_off & 63ULL) != 0 ||
            ents[i].data_off < dir_end ||
            ents[i].data_off > (uint64_t)fsz ||
            ents[i].data_bytes > (uint64_t)fsz - ents[i].data_off) {
            free(offs);
            munmap(base, fsz);
            return NULL;
        }
        offs[i] = ents[i].data_off;
    }

    TriPiPackCache *pc = (TriPiPackCache *)calloc(1, sizeof(TriPiPackCache));
    if (!pc) {
        free(offs);
        munmap(base, fsz);
        return NULL;
    }
    pc->base      = base;
    pc->size      = fsz;
    pc->n_entries = n_items;
    pc->offs      = offs;
    {
        struct timespec tm0, tm1;
        clock_gettime(CLOCK_MONOTONIC, &tm0);
        madvise(base, fsz, MADV_WILLNEED);
        clock_gettime(CLOCK_MONOTONIC, &tm1);
        pc->madvise_ms = (double)(tm1.tv_sec - tm0.tv_sec) * 1e3 + (double)(tm1.tv_nsec - tm0.tv_nsec) * 1e-6;
    }
    return pc;
}

const uint8_t *tripi_pack_cache_ptr(const TriPiPackCache *pc, uint32_t idx) {
    if (!pc || idx >= pc->n_entries) return NULL;
    return pc->base + pc->offs[idx];
}

uint64_t tripi_pack_cache_bytes(const TriPiPackCache *pc) {
    return pc ? (uint64_t)pc->size : 0ULL;
}

double tripi_pack_cache_madvise_ms(const TriPiPackCache *pc) {
    return pc ? pc->madvise_ms : 0.0;
}

void tripi_pack_cache_close(TriPiPackCache *pc) {
    if (!pc) return;
    if (pc->base && pc->size > 0) munmap(pc->base, pc->size);
    free(pc->offs);
    free(pc);
}

int tripi_pack_cache_save(
    const char *model_fp,
    const char *pack_kind,
    const TriPiPackItemDesc *items,
    const uint8_t *const *ptrs,
    uint32_t n_items
) {
    if (!items || !ptrs || n_items == 0) return -1;
    char path[1024], tmp_path[1100];
    if (resolve_cache_path(model_fp, pack_kind, path, sizeof(path), 1) != 0) return -1;
    int n_tmp = snprintf(tmp_path, sizeof(tmp_path), "%s.tmp.%ld", path, (long)getpid());
    if (n_tmp < 0 || (size_t)n_tmp >= sizeof(tmp_path)) return -1;

    TriPiPackCacheEntry *ents = (TriPiPackCacheEntry *)calloc((size_t)n_items, sizeof(TriPiPackCacheEntry));
    if (!ents) return -1;

    uint64_t cur_off = align64_u64((uint64_t)sizeof(TriPiPackCacheHeader) +
                                   (uint64_t)n_items * sizeof(TriPiPackCacheEntry));
    for (uint32_t i = 0; i < n_items; i++) {
        if (!ptrs[i]) { free(ents); return -1; }
        ents[i].key_hash   = items[i].key_hash;
        ents[i].out_fmt    = items[i].out_fmt;
        ents[i].data_off   = cur_off;
        ents[i].data_bytes = items[i].data_bytes;
        cur_off = align64_u64(cur_off + items[i].data_bytes);
    }

    TriPiPackCacheHeader hdr;
    memset(&hdr, 0, sizeof(hdr));
    memcpy(hdr.magic, TRIPI_PACK_CACHE_MAGIC, 8);
    hdr.version      = TRIPI_PACK_CACHE_VER;
    hdr.header_bytes = (uint32_t)sizeof(TriPiPackCacheHeader);
    snprintf(hdr.model_fp, sizeof(hdr.model_fp), "%s", model_fp);
    snprintf(hdr.pack_kind, sizeof(hdr.pack_kind), "%s", pack_kind);
    hdr.n_entries    = n_items;
    hdr.total_bytes  = cur_off;

    int fd = open(tmp_path, O_CREAT | O_TRUNC | O_WRONLY, 0644);
    if (fd < 0) { free(ents); return -1; }

    static const uint8_t ZEROS[64] = {0};
    int rc = 0;
    uint64_t written = 0;
    if (tripi_io_write_all_fd(fd, &hdr, sizeof(hdr)) != 0) rc = -1;
    written += sizeof(hdr);
    if (rc == 0 && tripi_io_write_all_fd(fd, ents, (size_t)n_items * sizeof(TriPiPackCacheEntry)) != 0) rc = -1;
    written += (uint64_t)n_items * sizeof(TriPiPackCacheEntry);

    for (uint32_t i = 0; rc == 0 && i < n_items; i++) {
        if (ents[i].data_off > written) {
            size_t pad = (size_t)(ents[i].data_off - written);
            if (tripi_io_write_all_fd(fd, ZEROS, pad) != 0) { rc = -1; break; }
            written += pad;
        }
        if (tripi_io_write_all_fd(fd, ptrs[i], (size_t)ents[i].data_bytes) != 0) { rc = -1; break; }
        written += ents[i].data_bytes;
    }
    if (rc == 0 && cur_off > written) {
        size_t pad = (size_t)(cur_off - written);
        if (tripi_io_write_all_fd(fd, ZEROS, pad) != 0) rc = -1;
    }
    if (close(fd) != 0) rc = -1;
    free(ents);

    if (rc != 0 || rename(tmp_path, path) != 0) {
        unlink(tmp_path);
        return -1;
    }
    return 0;
}
