/*
 * fuzz_replay_main.c - Deterministic standalone sanitizer corpus replay (and optional
 *                      deterministic mutation smoke) driver for TriPi fuzz targets.
 *
 * Links with any target implementing:
 *   int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size);
 *
 * Usage:
 *   ./fuzz_target_replay <file_or_dir> [...]
 *   ./fuzz_target_replay --mutate <iters> <seed> <file_or_dir> [...]
 */
#define _GNU_SOURCE

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

extern int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size);

#define REPLAY_MAX_FILE_BYTES (4u * 1024u * 1024u)

typedef struct {
    char **paths;
    size_t len;
    size_t cap;
} PathList;

static void pl_free(PathList *pl) {
    for (size_t i = 0; i < pl->len; i++) free(pl->paths[i]);
    free(pl->paths);
    memset(pl, 0, sizeof(*pl));
}

static int pl_push(PathList *pl, const char *p) {
    if (pl->len == pl->cap) {
        size_t ncap = pl->cap ? pl->cap * 2u : 32u;
        char **np = (char **)realloc(pl->paths, ncap * sizeof(char *));
        if (!np) return -1;
        pl->paths = np;
        pl->cap = ncap;
    }
    char *dup = strdup(p);
    if (!dup) return -1;
    pl->paths[pl->len++] = dup;
    return 0;
}

static int cmp_str_ptr(const void *a, const void *b) {
    return strcmp(*(const char *const *)a, *(const char *const *)b);
}

static int collect_paths(const char *path, PathList *pl) {
    struct stat sb;
    if (stat(path, &sb) != 0) {
        fprintf(stderr, "fuzz_replay: cannot stat '%s': %s\n", path, strerror(errno));
        return -1;
    }
    if (S_ISREG(sb.st_mode)) {
        return pl_push(pl, path);
    }
    if (!S_ISDIR(sb.st_mode)) return 0;

    DIR *dp = opendir(path);
    if (!dp) {
        fprintf(stderr, "fuzz_replay: cannot opendir '%s': %s\n", path, strerror(errno));
        return -1;
    }
    PathList entries = {0};
    struct dirent *de;
    while ((de = readdir(dp)) != NULL) {
        if (de->d_name[0] == '.') continue;
        char full[PATH_MAX];
        int n = snprintf(full, sizeof(full), "%s/%s", path, de->d_name);
        if (n <= 0 || (size_t)n >= sizeof(full)) continue;
        if (pl_push(&entries, full) != 0) {
            closedir(dp);
            pl_free(&entries);
            return -1;
        }
    }
    closedir(dp);
    qsort(entries.paths, entries.len, sizeof(char *), cmp_str_ptr);
    int rc = 0;
    for (size_t i = 0; i < entries.len; i++) {
        if (collect_paths(entries.paths[i], pl) != 0) { rc = -1; break; }
    }
    pl_free(&entries);
    return rc;
}

static uint8_t *read_bounded_file(const char *path, size_t *out_size) {
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return NULL;
    struct stat sb;
    if (fstat(fd, &sb) != 0 || !S_ISREG(sb.st_mode) ||
        sb.st_size < 0 || (uint64_t)sb.st_size > REPLAY_MAX_FILE_BYTES) {
        close(fd);
        return NULL;
    }
    size_t sz = (size_t)sb.st_size;
    /* Allocate exact size (min 1 so ASan catches 1-byte over-reads past end) */
    uint8_t *buf = (uint8_t *)malloc(sz ? sz : 1u);
    if (!buf) { close(fd); return NULL; }
    size_t off = 0;
    while (off < sz) {
        ssize_t got = read(fd, buf + off, sz - off);
        if (got < 0) {
            if (errno == EINTR) continue;
            free(buf);
            close(fd);
            return NULL;
        }
        if (got == 0) break;
        off += (size_t)got;
    }
    close(fd);
    *out_size = off;
    return buf;
}

static uint64_t xorshift64(uint64_t *st) {
    uint64_t x = *st;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *st = x;
    return x;
}

int main(int argc, char **argv) {
    size_t mutate_iters = 0;
    uint64_t mutate_seed = 0x547269506946757AULL;
    int arg_start = 1;

    if (argc >= 4 && strcmp(argv[1], "--mutate") == 0) {
        mutate_iters = (size_t)strtoull(argv[2], NULL, 10);
        mutate_seed  = strtoull(argv[3], NULL, 10);
        if (mutate_seed == 0) mutate_seed = 1;
        arg_start = 4;
    }

    if (arg_start >= argc) {
        fprintf(stderr, "Usage: %s [--mutate <iters> <seed>] <file_or_dir> [...]\n", argv[0]);
        return 2;
    }

    PathList pl = {0};
    for (int i = arg_start; i < argc; i++) {
        if (collect_paths(argv[i], &pl) != 0) {
            pl_free(&pl);
            return 1;
        }
    }
    if (pl.len == 0) {
        fprintf(stderr, "fuzz_replay: no corpus files found\n");
        pl_free(&pl);
        return 1;
    }

    uint8_t **seeds = NULL;
    size_t   *seed_lens = NULL;
    if (mutate_iters > 0) {
        seeds = (uint8_t **)calloc(pl.len, sizeof(uint8_t *));
        seed_lens = (size_t *)calloc(pl.len, sizeof(size_t));
        if (!seeds || !seed_lens) {
            free(seeds); free(seed_lens); pl_free(&pl);
            return 1;
        }
    }

    /* Always replay empty input once */
    uint8_t empty_byte = 0;
    LLVMFuzzerTestOneInput(&empty_byte, 0);

    for (size_t i = 0; i < pl.len; i++) {
        size_t sz = 0;
        uint8_t *buf = read_bounded_file(pl.paths[i], &sz);
        if (!buf) {
            fprintf(stderr, "fuzz_replay: failed to read '%s'\n", pl.paths[i]);
            if (seeds) {
                for (size_t j = 0; j < i; j++) free(seeds[j]);
                free(seeds); free(seed_lens);
            }
            pl_free(&pl);
            return 1;
        }
        LLVMFuzzerTestOneInput(buf, sz);
        if (seeds) {
            seeds[i] = buf;
            seed_lens[i] = sz;
        } else {
            free(buf);
        }
    }

    if (mutate_iters > 0 && seeds) {
        uint64_t rng = mutate_seed;
        for (size_t it = 0; it < mutate_iters; it++) {
            size_t idx = (size_t)(xorshift64(&rng) % pl.len);
            size_t base_len = seed_lens[idx];
            size_t len = base_len;
            uint64_t op = xorshift64(&rng) % 5u;
            if (op == 0 && len > 0) {
                /* Truncate */
                len = (size_t)(xorshift64(&rng) % len);
            } else if (op == 1 && len < 65536u) {
                /* Extend with random bytes */
                size_t extra = 1u + (size_t)(xorshift64(&rng) % 64u);
                if (len + extra > 65536u) extra = 65536u - len;
                len += extra;
            }
            uint8_t *mut = (uint8_t *)malloc(len ? len : 1u);
            if (!mut) break;
            if (len > 0) {
                size_t copy_n = base_len < len ? base_len : len;
                if (copy_n > 0) memcpy(mut, seeds[idx], copy_n);
                for (size_t k = copy_n; k < len; k++) mut[k] = (uint8_t)xorshift64(&rng);
                /* Apply 1..4 byte/bit mutations */
                size_t n_flips = 1u + (size_t)(xorshift64(&rng) % 4u);
                for (size_t f = 0; f < n_flips; f++) {
                    size_t pos = (size_t)(xorshift64(&rng) % len);
                    uint64_t mode = xorshift64(&rng) % 4u;
                    if (mode == 0) mut[pos] ^= (uint8_t)(1u << (xorshift64(&rng) & 7u));
                    else if (mode == 1) mut[pos] = (uint8_t)xorshift64(&rng);
                    else if (mode == 2) mut[pos] = 0u;
                    else mut[pos] = 0xFFu;
                }
            }
            LLVMFuzzerTestOneInput(mut, len);
            free(mut);
        }
        for (size_t i = 0; i < pl.len; i++) free(seeds[i]);
        free(seeds);
        free(seed_lens);
        printf("[fuzz-smoke] %s: %zu seeds + %zu deterministic mutations OK\n",
               argv[0], pl.len, mutate_iters);
    } else {
        printf("[fuzz-replay] %s: %zu corpus inputs OK\n", argv[0], pl.len);
    }

    pl_free(&pl);
    return 0;
}
