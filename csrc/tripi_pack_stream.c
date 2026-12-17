/*
 * tripi_pack_stream.c - Pure-C Offline Expert-Major GGUF -> .tstream Repacker (Zero Python!).
 *
 * Converts routed MoE expert tensors (ffn_{gate,up,down}_exps.weight + optional biases)
 * into a single contiguous, 4 KiB or 2 MiB aligned .tstream pack + .tstream.json manifest,
 * with hardware-accelerated CRC32C checksums and <256 MiB peak RAM even on 90 GB models.
 */
#define _GNU_SOURCE

#include <errno.h>
#include <fcntl.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "tripi_gguf.h"
#include "tripi_io.h"
#include "tripi_json.h"
#include "tripi_stream.h"
#include "tripi_v2.h"

static double mono_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static inline uint64_t align_up(uint64_t x, uint64_t a) {
    return (x + a - 1u) & ~(a - 1u);
}

typedef struct {
    uint64_t off;
    uint32_t aligned;
    uint32_t useful;
    uint32_t og, gb;
    uint32_t ou, ub;
    uint32_t od, db;
    uint32_t ogb, gbb;
    uint32_t oub, ubb;
    uint32_t odb, dbb;
    uint32_t crc32c;
} PackEntry;

static void print_usage(const char *prog) {
    fprintf(stderr,
        "Usage: %s <model.gguf> -o <out.tstream> [--align 4096|2097152] [--no-crc]\n",
        prog);
}

int main(int argc, char **argv) {
    {
        uint32_t abi_got = 0, abi_exp = 0;
        if (tripi_v2_check_abi(&abi_got, &abi_exp) != 0) {
            fprintf(stderr, "tripi-pack-stream: libtripi_v2 ABI mismatch: runtime=0x%08x expected=0x%08x\n", abi_got, abi_exp);
            return 1;
        }
    }
    const char *gguf_path = NULL;
    const char *out_path  = NULL;
    uint64_t    alignment = 4096;
    bool        do_crc    = true;

    for (int i = 1; i < argc; i++) {
        if ((strcmp(argv[i], "-o") == 0 || strcmp(argv[i], "--out") == 0) && i + 1 < argc) {
            out_path = argv[++i];
        } else if (strcmp(argv[i], "--align") == 0 && i + 1 < argc) {
            alignment = strtoull(argv[++i], NULL, 0);
        } else if (strcmp(argv[i], "--no-crc") == 0) {
            do_crc = false;
        } else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            print_usage(argv[0]);
            return 0;
        } else if (!gguf_path && argv[i][0] != '-') {
            gguf_path = argv[i];
        } else {
            fprintf(stderr, "error: unknown argument %s\n", argv[i]);
            print_usage(argv[0]);
            return 2;
        }
    }

    if (!gguf_path || !out_path) {
        print_usage(argv[0]);
        return 2;
    }
    if (alignment < 4096 || (alignment & (alignment - 1u)) != 0) {
        fprintf(stderr, "error: alignment must be a power of 2 >= 4096\n");
        return 2;
    }

    double t0 = mono_sec();
    TriPiGguf *g = tripi_gguf_open(gguf_path);
    if (!g) {
        fprintf(stderr, "error: failed to open GGUF %s\n", gguf_path);
        return 1;
    }
    const char *arch = tripi_gguf_arch(g);
    int raw_nl = (int)tripi_gguf_arch_i64(g, "block_count", 0);
    int n_mtp  = (int)tripi_gguf_arch_i64(g, "nextn_predict_layers", 0);
    int nl     = raw_nl - n_mtp;
    int ne     = (int)tripi_gguf_arch_i64(g, "expert_count", 0);
    if (nl <= 0 || ne <= 0) {
        fprintf(stderr, "error: not an MoE GGUF (arch=%s nl=%d ne=%d)\n", arch, nl, ne);
        tripi_gguf_close(g);
        return 1;
    }

    char tmp_path[4096];
    int n_tmp = snprintf(tmp_path, sizeof(tmp_path), "%s.tmp", out_path);
    if (n_tmp < 0 || (size_t)n_tmp >= sizeof(tmp_path)) {
        fprintf(stderr, "error: output path too long: %s\n", out_path);
        tripi_gguf_close(g);
        return 1;
    }
    int out_fd = open(tmp_path, O_CREAT | O_TRUNC | O_WRONLY, 0644);
    if (out_fd < 0) {
        fprintf(stderr, "error: cannot open %s: %s\n", tmp_path, strerror(errno));
        tripi_gguf_close(g);
        return 1;
    }

    /* Write aligned file header page */
    uint8_t *hdr_page = (uint8_t *)calloc(1, (size_t)alignment);
    if (!hdr_page) {
        fprintf(stderr, "error: out of memory allocating header page\n");
        (void)close(out_fd);
        (void)unlink(tmp_path);
        tripi_gguf_close(g);
        return 1;
    }
    memcpy(hdr_page, TRIPI_STREAM_MAGIC, 8);
    uint32_t ver = TRIPI_STREAM_VERSION;
    uint32_t nl_u = (uint32_t)nl, ne_u = (uint32_t)ne;
    memcpy(hdr_page + 8,  &ver,       4);
    memcpy(hdr_page + 12, &nl_u,      4);
    memcpy(hdr_page + 16, &ne_u,      4);
    memcpy(hdr_page + 24, &alignment, 8);
    if (tripi_io_pwrite_all_fd(out_fd, hdr_page, alignment, 0) != 0) {
        int saved = errno;
        fprintf(stderr, "error: header write failed: %s\n", strerror(saved));
        free(hdr_page);
        (void)close(out_fd);
        (void)unlink(tmp_path);
        tripi_gguf_close(g);
        return 1;
    }
    free(hdr_page);

    size_t total_slots = (size_t)nl * (size_t)ne;
    PackEntry *entries = (PackEntry *)calloc(total_slots, sizeof(PackEntry));
    uint64_t cur_off = alignment;
    uint64_t total_useful = 0, total_written = 0;
    uint32_t max_aligned = 0;
    bool has_biases = false;

    uint8_t *bundle = NULL;
    uint32_t bundle_cap = 0;
    if (!entries) {
        fprintf(stderr, "error: out of memory allocating pack entries\n");
        goto fail;
    }

    for (int l = 0; l < nl; l++) {
        const TriPiGgufTensor *tg  = tripi_gguf_find_tensor_fmt(g, "blk.%d.ffn_gate_exps.weight", l);
        const TriPiGgufTensor *tu  = tripi_gguf_find_tensor_fmt(g, "blk.%d.ffn_up_exps.weight", l);
        const TriPiGgufTensor *td  = tripi_gguf_find_tensor_fmt(g, "blk.%d.ffn_down_exps.weight", l);
        const TriPiGgufTensor *tgb = tripi_gguf_find_tensor_fmt(g, "blk.%d.ffn_gate_exps.bias", l);
        const TriPiGgufTensor *tub = tripi_gguf_find_tensor_fmt(g, "blk.%d.ffn_up_exps.bias", l);
        const TriPiGgufTensor *tdb = tripi_gguf_find_tensor_fmt(g, "blk.%d.ffn_down_exps.bias", l);
        if (!tg || !tu || !td) {
            fprintf(stderr, "error: missing expert tensors at layer %d\n", l);
            goto fail;
        }
        if (tgb || tub || tdb) has_biases = true;

        uint8_t *bg  = (uint8_t *)malloc((size_t)tg->nbytes);
        uint8_t *bu  = (uint8_t *)malloc((size_t)tu->nbytes);
        uint8_t *bd  = (uint8_t *)malloc((size_t)td->nbytes);
        uint8_t *bgb = tgb ? (uint8_t *)malloc((size_t)tgb->nbytes) : NULL;
        uint8_t *bub = tub ? (uint8_t *)malloc((size_t)tub->nbytes) : NULL;
        uint8_t *bdb = tdb ? (uint8_t *)malloc((size_t)tdb->nbytes) : NULL;
        if (!bg || !bu || !bd || (tgb && !bgb) || (tub && !bub) || (tdb && !bdb)) {
            free(bg); free(bu); free(bd); free(bgb); free(bub); free(bdb);
            fprintf(stderr, "error: out of memory reading layer %d\n", l);
            goto fail;
        }

        if (tripi_io_pread_all_fd(tg->fd, bg, tg->nbytes, tg->file_off) != 0 ||
            tripi_io_pread_all_fd(tu->fd, bu, tu->nbytes, tu->file_off) != 0 ||
            tripi_io_pread_all_fd(td->fd, bd, td->nbytes, td->file_off) != 0 ||
            (tgb && tripi_io_pread_all_fd(tgb->fd, bgb, tgb->nbytes, tgb->file_off) != 0) ||
            (tub && tripi_io_pread_all_fd(tub->fd, bub, tub->nbytes, tub->file_off) != 0) ||
            (tdb && tripi_io_pread_all_fd(tdb->fd, bdb, tdb->nbytes, tdb->file_off) != 0)) {
            int saved = errno;
            fprintf(stderr, "error: read failed at layer %d: %s\n", l, strerror(saved));
            free(bg); free(bu); free(bd); free(bgb); free(bub); free(bdb);
            goto fail;
        }
        posix_fadvise(tg->fd, (off_t)tg->file_off, (off_t)tg->nbytes, POSIX_FADV_DONTNEED);
        posix_fadvise(tu->fd, (off_t)tu->file_off, (off_t)tu->nbytes, POSIX_FADV_DONTNEED);
        posix_fadvise(td->fd, (off_t)td->file_off, (off_t)td->nbytes, POSIX_FADV_DONTNEED);

        uint32_t gs  = (uint32_t)(tg->nbytes / (uint64_t)ne);
        uint32_t us  = (uint32_t)(tu->nbytes / (uint64_t)ne);
        uint32_t ds  = (uint32_t)(td->nbytes / (uint64_t)ne);
        uint32_t gbs = tgb ? (uint32_t)(tgb->nbytes / (uint64_t)ne) : 0;
        uint32_t ubs = tub ? (uint32_t)(tub->nbytes / (uint64_t)ne) : 0;
        uint32_t dbs = tdb ? (uint32_t)(tdb->nbytes / (uint64_t)ne) : 0;

        uint32_t og  = 0;
        uint32_t ou  = (uint32_t)align_up(og + gs, 64);
        uint32_t od  = (uint32_t)align_up(ou + us, 64);
        uint32_t ogb = (uint32_t)align_up(od + ds, 64);
        uint32_t oub = (uint32_t)align_up(ogb + gbs, 64);
        uint32_t odb = (uint32_t)align_up(oub + ubs, 64);
        uint32_t useful  = odb + dbs;
        uint32_t aligned = (uint32_t)align_up(useful, alignment);
        if (aligned > bundle_cap) {
            free(bundle);
            bundle = (uint8_t *)malloc(aligned);
            if (!bundle) {
                bundle_cap = 0;
                fprintf(stderr, "error: out of memory allocating bundle (%u bytes)\n", aligned);
                free(bg); free(bu); free(bd); free(bgb); free(bub); free(bdb);
                goto fail;
            }
            bundle_cap = aligned;
        }

        for (int e = 0; e < ne; e++) {
            memset(bundle, 0, aligned);
            memcpy(bundle + og, bg + (size_t)e * gs, gs);
            memcpy(bundle + ou, bu + (size_t)e * us, us);
            memcpy(bundle + od, bd + (size_t)e * ds, ds);
            if (gbs) memcpy(bundle + ogb, bgb + (size_t)e * gbs, gbs);
            if (ubs) memcpy(bundle + oub, bub + (size_t)e * ubs, ubs);
            if (dbs) memcpy(bundle + odb, bdb + (size_t)e * dbs, dbs);

            uint32_t crc = do_crc ? tripi_crc32c(0, bundle, useful) : 0;
            if (tripi_io_pwrite_all_fd(out_fd, bundle, aligned, cur_off) != 0) {
                int saved = errno;
                fprintf(stderr, "error: write failed at layer %d expert %d: %s\n", l, e, strerror(saved));
                free(bg); free(bu); free(bd); free(bgb); free(bub); free(bdb);
                goto fail;
            }
            PackEntry *pe = &entries[(size_t)l * (size_t)ne + (size_t)e];
            pe->off = cur_off; pe->aligned = aligned; pe->useful = useful;
            pe->og = og; pe->gb = gs; pe->ou = ou; pe->ub = us; pe->od = od; pe->db = ds;
            pe->ogb = ogb; pe->gbb = gbs; pe->oub = oub; pe->ubb = ubs; pe->odb = odb; pe->dbb = dbs;
            pe->crc32c = crc;

            cur_off += aligned;
            total_useful  += useful;
            total_written += aligned;
            if (aligned > max_aligned) max_aligned = aligned;
        }

        free(bg); free(bu); free(bd); free(bgb); free(bub); free(bdb);
        posix_fadvise(out_fd, 0, (off_t)cur_off, POSIX_FADV_DONTNEED);
        if ((l + 1) % 8 == 0 || l == nl - 1) {
            double dt = mono_sec() - t0;
            fprintf(stderr, "[tripi-pack-stream] layer %d/%d (%.2f GB, %.2f GB/s)\n",
                    l + 1, nl, (double)total_written / 1e9, (double)total_written / 1e9 / (dt > 1e-6 ? dt : 1e-6));
        }
    }

    if (fsync(out_fd) != 0) {
        int saved = errno;
        fprintf(stderr, "error: fsync %s failed: %s\n", tmp_path, strerror(saved));
        goto fail;
    }
    if (close(out_fd) != 0) {
        int saved = errno;
        out_fd = -1;
        fprintf(stderr, "error: close %s failed: %s\n", tmp_path, strerror(saved));
        (void)unlink(tmp_path);
        goto fail_closed;
    }
    out_fd = -1;
    if (rename(tmp_path, out_path) != 0) {
        int saved = errno;
        fprintf(stderr, "error: rename %s -> %s failed: %s\n", tmp_path, out_path, strerror(saved));
        (void)unlink(tmp_path);
        goto fail_closed;
    }

    double elapsed = mono_sec() - t0;
    double pad_pct = total_useful ? (100.0 * (double)(total_written - total_useful) / (double)total_useful) : 0.0;

    /*
     * Write .tstream.json manifest atomically.
     * Note on pair recovery: out_path has already been renamed into place above.
     * If manifest publication fails below, out_path is preserved (never deleted
     * by generic cleanup) and any previous manifest is left untouched; fix the
     * manifest target and re-run tripi-pack-stream to rebuild a consistent pair.
     */
    char idx_path[4096];
    int n_idx = snprintf(idx_path, sizeof(idx_path), "%s.json", out_path);
    if (n_idx < 0 || (size_t)n_idx >= sizeof(idx_path)) {
        fprintf(stderr, "error: manifest path too long for %s\n", out_path);
        goto fail_closed;
    }

    TriPiJsonBuf jb;
    tripi_jb_init(&jb, total_slots * 128u + 1024u);
    tripi_jb_puts(&jb, "{\"magic\":\"TSTRM001\",\"version\":1,\"arch\":");
    tripi_jb_cstr(&jb, arch);
    tripi_jb_printf(&jb,
        ",\"alignment\":%llu,\"n_layers\":%d,\"n_experts\":%d,\"has_biases\":%s"
        ",\"max_aligned_bytes\":%u,\"total_useful_bytes\":%llu,\"total_file_bytes\":%llu"
        ",\"padding_overhead_pct\":%.3f,\"pack_elapsed_s\":%.2f,\"entries\":[",
        (unsigned long long)alignment, nl, ne, has_biases ? "true" : "false",
        max_aligned, (unsigned long long)total_useful, (unsigned long long)(total_written + alignment),
        pad_pct, elapsed);
    for (size_t i = 0; i < total_slots; i++) {
        const PackEntry *pe = &entries[i];
        tripi_jb_printf(&jb,
            "%s{\"off\":%llu,\"aligned\":%u,\"useful\":%u,"
            "\"og\":%u,\"gb\":%u,\"ou\":%u,\"ub\":%u,\"od\":%u,\"db\":%u,"
            "\"ogb\":%u,\"gbb\":%u,\"oub\":%u,\"ubb\":%u,\"odb\":%u,\"dbb\":%u,\"crc32c\":%u}",
            (i > 0) ? "," : "",
            (unsigned long long)pe->off, pe->aligned, pe->useful,
            pe->og, pe->gb, pe->ou, pe->ub, pe->od, pe->db,
            pe->ogb, pe->gbb, pe->oub, pe->ubb, pe->odb, pe->dbb, pe->crc32c);
    }
    tripi_jb_puts(&jb, "]}\n");

    if (!jb.buf) {
        fprintf(stderr, "error: failed to construct manifest JSON for %s\n", idx_path);
        tripi_jb_free(&jb);
        goto fail_closed;
    }
    if (tripi_io_write_file_atomic_ex(idx_path, jb.buf, jb.len, 0666, true) != 0) {
        int saved = errno;
        fprintf(stderr, "error: failed to publish manifest %s: %s (payload %s preserved; re-run to rebuild pair)\n",
                idx_path, strerror(saved), out_path);
        tripi_jb_free(&jb);
        goto fail_closed;
    }
    tripi_jb_free(&jb);

    fprintf(stderr, "[tripi-pack-stream] DONE: %s (%.2f GB, pad=%.2f%%, align=%llu, %.2fs)\n",
            out_path, (double)total_written / 1e9, pad_pct, (unsigned long long)alignment, elapsed);

    free(bundle);
    free(entries);
    tripi_gguf_close(g);
    return 0;

fail:
    if (out_fd >= 0) {
        (void)close(out_fd);
        out_fd = -1;
    }
    (void)unlink(tmp_path);
fail_closed:
    free(bundle);
    free(entries);
    tripi_gguf_close(g);
    return 1;
}
