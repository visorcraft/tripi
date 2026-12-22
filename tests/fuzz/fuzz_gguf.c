/*
 * fuzz_gguf.c - Fuzz target for GGUF v2/v3 parser via bounded memfd / temp file.
 *
 * Explicit sources:
 *   tests/fuzz/fuzz_gguf.c csrc/tripi_gguf.c csrc/tripi_hash.c -lm
 */
#define _GNU_SOURCE

#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

#include "tripi_gguf.h"

#define FUZZ_GGUF_MAX_BYTES   (256u * 1024u)
#define FUZZ_GGUF_MAX_KVS     4096ULL
#define FUZZ_GGUF_MAX_TENSORS 4096ULL

static int write_all_fd(int fd, const uint8_t *buf, size_t len) {
    size_t off = 0;
    while (off < len) {
        ssize_t w = write(fd, buf + off, len - off);
        if (w < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        off += (size_t)w;
    }
    return 0;
}

static int create_bounded_backing(const uint8_t *data, size_t size,
                                  int *out_fd, char *out_path, size_t path_cap,
                                  int *out_unlink) {
    *out_fd = -1;
    *out_unlink = 0;

#if defined(__linux__) && defined(SYS_memfd_create)
    int mfd = (int)syscall(SYS_memfd_create, "tripi_fuzz_gguf", 1u /* MFD_CLOEXEC */);
    if (mfd >= 0) {
        if (size > 0 && write_all_fd(mfd, data, size) != 0) {
            close(mfd);
            return -1;
        }
        snprintf(out_path, path_cap, "/proc/self/fd/%d", mfd);
        *out_fd = mfd;
        return 0;
    }
#endif

    snprintf(out_path, path_cap, "/tmp/tripi_fuzz_gguf_XXXXXX");
    int tfd = mkstemp(out_path);
    if (tfd < 0) return -1;
    if (size > 0 && write_all_fd(tfd, data, size) != 0) {
        close(tfd);
        unlink(out_path);
        return -1;
    }
    *out_fd = tfd;
    *out_unlink = 1;
    return 0;
}

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    if (!data || size == 0 || size > FUZZ_GGUF_MAX_BYTES) return 0;

    /* Enforce strict pre-open header count bounds so fuzzed GGUF headers with
     * nonsensical 64-bit counts cannot exhaust allocator memory during fuzzing. */
    if (size >= 24 && memcmp(data, "GGUF", 4) == 0) {
        uint64_t n_tensors = 0, n_kv = 0;
        memcpy(&n_tensors, data + 8, 8);
        memcpy(&n_kv, data + 16, 8);
        if (n_tensors > FUZZ_GGUF_MAX_TENSORS || n_kv > FUZZ_GGUF_MAX_KVS) {
            return 0;
        }
    }

    int fd = -1;
    int do_unlink = 0;
    char path[128] = {0};
    if (create_bounded_backing(data, size, &fd, path, sizeof(path), &do_unlink) != 0) {
        return 0;
    }

    TriPiGguf *g = tripi_gguf_open(path);
    if (g) {
        (void)tripi_gguf_arch(g);
        (void)tripi_gguf_num_shards(g);
        (void)tripi_gguf_get_str(g, "general.name", "");
        (void)tripi_gguf_get_i64(g, "general.alignment", 32);
        (void)tripi_gguf_arch_i64(g, "block_count", 0);
        (void)tripi_gguf_arch_f64(g, "rope.freq_base", 10000.0);
        (void)tripi_gguf_arch_bool(g, "use_parallel_residual", false);
        int n_mtp = 0;
        (void)tripi_gguf_base_block_count(g, &n_mtp);

        uint64_t nt = tripi_gguf_num_tensors(g);
        for (uint64_t i = 0; i < nt && i < 16ULL; i++) {
            const TriPiGgufTensor *t = tripi_gguf_tensor_at(g, i);
            if (!t) continue;
            if (t->name) (void)tripi_gguf_find_tensor(g, t->name);
            uint32_t be = 1, bb = 0;
            if (tripi_ggml_type_info(t->ggml_type, NULL, &be, &bb) == 0 && be > 0 && bb > 0) {
                uint64_t ne = 1;
                int ok = (t->ndims > 0 && t->ndims <= 4);
                for (uint32_t d = 0; d < t->ndims && ok; d++) {
                    if (t->dims[d] == 0 || t->dims[d] > 16384ULL || ne > 16384ULL / t->dims[d]) {
                        ok = 0;
                    } else {
                        ne *= t->dims[d];
                    }
                }
                if (ok && ne > 0 && (ne % be) == 0 && (ne / be) * bb == t->nbytes) {
                    float *tmp = (float *)malloc((size_t)ne * sizeof(float));
                    if (tmp) {
                        (void)tripi_gguf_dequant_f32(t, tmp);
                        free(tmp);
                    }
                }
            }
        }
        tripi_gguf_close(g);
    }

    if (fd >= 0) close(fd);
    if (do_unlink && path[0]) unlink(path);
    return 0;
}
