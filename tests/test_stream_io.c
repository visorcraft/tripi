/*
 * test_stream_io.c - CRC32C, NVMe StreamStore, atomic file I/O, and stream pack publication tests.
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
#include <sys/wait.h>
#include <unistd.h>

#include "tripi_gguf.h"
#include "tripi_io.h"
#include "tripi_json.h"
#include "tripi_stream.h"
#include "test_harness.h"

/* ============================================================================
 * 4. CRC32C & NVMe StreamStore Bounded Lifecycle Tests
 * ============================================================================ */
int test_stream_crc(void) {
    const char *vec = "123456789";
    uint32_t crc = tripi_crc32c(0, vec, 9);
    EXPECT(crc == 0xE3069283u, "CRC32C standard vector mismatch: got 0x%08x", crc);

    TriPiStreamConfig sc;
    memset(&sc, 0, sizeof(sc));
    sc.n_layers           = 2;
    sc.n_experts          = 4;
    sc.max_expert_bytes   = 4096;
    sc.cache_budget_bytes = 4 * 1024 * 1024;
    sc.staging_bytes      = 256 * 1024;
    sc.io_backend         = TRIPI_STREAM_IO_PREAD_BUFFERED;
    sc.io_queue_depth     = 4;
    sc.quarantine_pct     = 25;
    TriPiStreamStore *ss = tripi_stream_create(&sc);
    EXPECT(ss != NULL, "stream store create");
    TriPiStreamStats st;
    tripi_stream_get_stats(ss, &st);
    EXPECT(st.arena_slots >= 4 && st.arena_bytes <= sc.cache_budget_bytes, "bounded arena budget");
    tripi_stream_destroy(ss);
    return 0;
}

int test_stream_f18_priority(void) {
    char tpath[256];
    snprintf(tpath, sizeof(tpath), "/tmp/tripi_f18_test_%d.bin", (int)getpid());

    const int n_layers = 2;
    const int n_experts = 32;
    const uint32_t exp_bytes = 64u * 1024u;
    const int total_exp = n_layers * n_experts;

    uint8_t *wbuf = NULL;
    EXPECT(posix_memalign((void **)&wbuf, 4096, exp_bytes) == 0 && wbuf != NULL, "f18 alloc wbuf");

    int wfd = open(tpath, O_CREAT | O_TRUNC | O_RDWR, 0600);
    EXPECT(wfd >= 0, "f18 create temp stream file");

    TriPiExpertDesc *descs = (TriPiExpertDesc *)calloc((size_t)total_exp, sizeof(TriPiExpertDesc));
    EXPECT(descs != NULL, "f18 alloc descs");

    for (int i = 0; i < total_exp; i++) {
        uint8_t seed = (uint8_t)((i * 37 + 13) & 0xFFu);
        for (uint32_t b = 0; b < exp_bytes; b++) {
            wbuf[b] = (uint8_t)((seed + (b * 11u) + (b >> 8)) & 0xFFu);
        }
        uint64_t off = (uint64_t)i * exp_bytes;
        ssize_t wr = pwrite(wfd, wbuf, exp_bytes, (off_t)off);
        EXPECT(wr == (ssize_t)exp_bytes, "f18 write expert %d", i);

        descs[i].fd_up         = -1;
        descs[i].fd_down       = -1;
        descs[i].off_bundle    = off;
        descs[i].aligned_bytes = exp_bytes;
        descs[i].total_bytes   = exp_bytes;
        descs[i].off_gate      = 0;
        descs[i].gate_bytes    = 16384;
        descs[i].off_up        = 16384;
        descs[i].up_bytes      = 16384;
        descs[i].off_down      = 32768;
        descs[i].down_bytes    = 32768;
        descs[i].crc32c        = tripi_crc32c(0, wbuf, exp_bytes);
        descs[i].flags         = TRIPI_EXP_FLAG_CONTIGUOUS;
    }
    close(wfd);

    int rfd = open(tpath, O_RDONLY | O_DIRECT);
    if (rfd < 0) rfd = open(tpath, O_RDONLY);
    EXPECT(rfd >= 0, "f18 reopen temp stream file");
    for (int i = 0; i < total_exp; i++) descs[i].fd_gate = rfd;

    const char *prev_f18_env = getenv("TRIPI_STREAM_F18");
    char saved_f18[32] = {0};
    int had_f18_env = 0;
    if (prev_f18_env) {
        had_f18_env = 1;
        snprintf(saved_f18, sizeof(saved_f18), "%s", prev_f18_env);
    }

    for (int f18 = 1; f18 >= 0; f18--) {
        setenv("TRIPI_STREAM_F18", f18 ? "1" : "0", 1);

        TriPiStreamConfig sc;
        memset(&sc, 0, sizeof(sc));
        sc.n_layers           = n_layers;
        sc.n_experts          = n_experts;
        sc.max_expert_bytes   = exp_bytes;
        sc.cache_budget_bytes = (uint64_t)total_exp * exp_bytes;
        sc.staging_bytes      = 16u * exp_bytes;
        sc.io_backend         = TRIPI_STREAM_IO_URING_DIRECT;
        sc.io_queue_depth     = 8;
        sc.quarantine_pct     = 25; /* 16 quarantine slots out of 64 */
        sc.verify_crc32c      = 1;

        TriPiStreamStore *ss = tripi_stream_create(&sc);
        EXPECT(ss != NULL, "f18 stream create f18=%d", f18);
        EXPECT(tripi_stream_set_descs(ss, descs, total_exp) == 0, "f18 set descs");

        /* Burst 16 speculative prefetches (exact quarantine capacity), then immediately demand L1 + overlap */
        int32_t pf_l0[16];
        for (int i = 0; i < 16; i++) pf_l0[i] = i;
        int pf_sub = tripi_stream_prefetch(ss, 0, pf_l0, 16, 1);
        EXPECT(pf_sub == 16, "f18 expected 16 admitted prefetches, got %d", pf_sub);

        int32_t dem_l1[6] = { 0, 5, 11, 17, 23, 31 };
        TriPiExpertView views[6];
        EXPECT(tripi_stream_acquire_batch(ss, 1, dem_l1, 6, 0, views) == 0, "f18 acquire l1");
        for (int k = 0; k < 6; k++) {
            int idx = 1 * n_experts + dem_l1[k];
            uint8_t seed = (uint8_t)((idx * 37 + 13) & 0xFFu);
            EXPECT(views[k].status == 0 && views[k].gate != NULL, "f18 view ok l1[%d]", k);
            EXPECT(views[k].gate[0] == seed &&
                   views[k].down[100] == (uint8_t)((seed + ((32768u + 100u) * 11u) + ((32768u + 100u) >> 8)) & 0xFFu),
                   "f18 payload mismatch l1[%d]", k);
        }
        tripi_stream_release_batch(ss, views, 6);

        /* Demand actually-admitted speculative experts (14, 15) alongside fresh misses (25, 30) */
        int32_t dem_l0[4] = { 14, 15, 25, 30 };
        TriPiExpertView views0[4];
        EXPECT(tripi_stream_acquire_batch(ss, 0, dem_l0, 4, 0, views0) == 0, "f18 acquire l0");
        for (int k = 0; k < 4; k++) {
            int idx = dem_l0[k];
            uint8_t seed = (uint8_t)((idx * 37 + 13) & 0xFFu);
            EXPECT(views0[k].status == 0 && views0[k].gate != NULL && views0[k].gate[0] == seed,
                   "f18 payload mismatch l0[%d]", k);
        }
        tripi_stream_release_batch(ss, views0, 4);

        /* Invalid expert ID must fail upfront without pinning earlier slots */
        int32_t bad_ids[2] = { 0, 999 };
        TriPiExpertView bad_views[2];
        EXPECT(tripi_stream_begin_batch(ss, 0, bad_ids, 2, 0, bad_views, NULL) == -EINVAL,
               "f18 expected -EINVAL on out-of-range expert");

        /* Queue tail prefetches right before destroy to verify clean non-hanging teardown */
        int32_t pf_tail[8] = { 20, 21, 22, 23, 24, 26, 27, 28 };
        (void)tripi_stream_prefetch(ss, 0, pf_tail, 8, 1);

        TriPiStreamStats st;
        tripi_stream_get_stats(ss, &st);
        EXPECT(st.checksum_errors == 0 && st.io_errors == 0,
               "f18 crc/io errors f18=%d: crc=%llu io=%llu",
               f18, (unsigned long long)st.checksum_errors, (unsigned long long)st.io_errors);
        EXPECT(st.nvme_read_ops >= 10, "f18 expected nvme_read_ops >= 10, got %llu",
               (unsigned long long)st.nvme_read_ops);
        if (f18 == 0) {
            EXPECT(st.demand_wakeups == 0 && st.prefetch_promoted == 0 && st.demand_prioritized == 0,
                   "f18=0 expected zero wakeups/promotions/prioritizations");
        }
        fprintf(stderr, "    [F18=%d] uring=%d ops=%llu wcqe=%llu avgQD=%.2f wake=%llu prio=%llu prom=%llu\n",
                f18, st.uring_active, (unsigned long long)st.nvme_read_ops,
                (unsigned long long)st.wait_cqe_samples,
                st.wait_cqe_samples ? (double)st.wait_cqe_inflight_sum / (double)st.wait_cqe_samples : 0.0,
                (unsigned long long)st.demand_wakeups,
                (unsigned long long)st.demand_prioritized,
                (unsigned long long)st.prefetch_promoted);
        tripi_stream_destroy(ss);
    }

    /* Fail-closed regression: corrupted speculative prefetch must NEVER be served as a valid cache hit */
    {
        setenv("TRIPI_STREAM_F18", "1", 1);
        TriPiExpertDesc *bad_descs = (TriPiExpertDesc *)malloc((size_t)total_exp * sizeof(TriPiExpertDesc));
        EXPECT(bad_descs != NULL, "f18 alloc bad_descs");
        memcpy(bad_descs, descs, (size_t)total_exp * sizeof(TriPiExpertDesc));
        bad_descs[1].crc32c ^= 0xA5A55A5Au;

        TriPiStreamConfig sc;
        memset(&sc, 0, sizeof(sc));
        sc.n_layers           = n_layers;
        sc.n_experts          = n_experts;
        sc.max_expert_bytes   = exp_bytes;
        sc.cache_budget_bytes = (uint64_t)total_exp * exp_bytes;
        sc.staging_bytes      = 16u * exp_bytes;
        sc.io_backend         = TRIPI_STREAM_IO_URING_DIRECT;
        sc.io_queue_depth     = 8;
        sc.quarantine_pct     = 25;
        sc.verify_crc32c      = 1;

        TriPiStreamStore *ss = tripi_stream_create(&sc);
        EXPECT(ss != NULL, "f18 bad-crc store create");
        EXPECT(tripi_stream_set_descs(ss, bad_descs, total_exp) == 0, "f18 bad-crc set descs");

        int32_t bad_e = 1;
        EXPECT(tripi_stream_prefetch(ss, 0, &bad_e, 1, 1) == 1, "f18 bad-crc prefetch submit");
        for (int spin = 0; spin < 200; spin++) {
            TriPiStreamStats st;
            tripi_stream_get_stats(ss, &st);
            if (st.checksum_errors >= 1) break;
            usleep(1000);
        }
        TriPiExpertView bv;
        int nhits = -1;
        EXPECT(tripi_stream_begin_batch(ss, 0, &bad_e, 1, 0, &bv, &nhits) == 0, "f18 bad-crc begin");
        EXPECT(nhits == 0 && bv.was_hit == 0, "f18 bad-crc must NOT be classified as hit (nhits=%d)", nhits);
        int wrc = tripi_stream_wait_batch(ss, &bv, 1);
        EXPECT(wrc == -EBADMSG && bv.status == -EBADMSG, "f18 bad-crc must fail closed with -EBADMSG (got %d)", wrc);
        tripi_stream_release_batch(ss, &bv, 1);

        TriPiStreamStats st;
        tripi_stream_get_stats(ss, &st);
        EXPECT(st.prefetch_ready_hits == 0 && st.prefetch_useful_bytes == 0 && st.checksum_errors >= 1,
               "f18 bad-crc stats polluted (ready=%llu useful=%llu crc=%llu)",
               (unsigned long long)st.prefetch_ready_hits,
               (unsigned long long)st.prefetch_useful_bytes,
               (unsigned long long)st.checksum_errors);
        tripi_stream_destroy(ss);
        free(bad_descs);
    }

    if (had_f18_env) setenv("TRIPI_STREAM_F18", saved_f18, 1);
    else             unsetenv("TRIPI_STREAM_F18");
    close(rfd);
    free(descs);
    free(wbuf);
    unlink(tpath);
    return 0;
}

/* ============================================================================
 * Phase 1.1: Checked file I/O & stream pack publication failure tests
 * ============================================================================ */
static void gguf_put_u32(FILE *f, uint32_t v) { fwrite(&v, 4, 1, f); }
static void gguf_put_u64(FILE *f, uint64_t v) { fwrite(&v, 8, 1, f); }
static void gguf_put_str(FILE *f, const char *s) {
    uint64_t n = (uint64_t)strlen(s);
    gguf_put_u64(f, n);
    if (n > 0) fwrite(s, 1, (size_t)n, f);
}

static int write_synth_moe_gguf(const char *path, uint8_t seed_byte) {
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    fwrite("GGUF", 1, 4, f);
    gguf_put_u32(f, 3); /* version 3 */
    gguf_put_u64(f, 3); /* n_tensors */
    gguf_put_u64(f, 3); /* n_kv */

    /* KV 0: general.architecture = "qwen3moe" */
    gguf_put_str(f, "general.architecture");
    gguf_put_u32(f, TRIPI_GGUF_TYPE_STRING);
    gguf_put_str(f, "qwen3moe");
    /* KV 1: qwen3moe.block_count = 1 */
    gguf_put_str(f, "qwen3moe.block_count");
    gguf_put_u32(f, TRIPI_GGUF_TYPE_UINT32);
    gguf_put_u32(f, 1);
    /* KV 2: qwen3moe.expert_count = 2 */
    gguf_put_str(f, "qwen3moe.expert_count");
    gguf_put_u32(f, TRIPI_GGUF_TYPE_UINT32);
    gguf_put_u32(f, 2);

    const char *tnames[3] = {
        "blk.0.ffn_gate_exps.weight",
        "blk.0.ffn_up_exps.weight",
        "blk.0.ffn_down_exps.weight"
    };
    const uint64_t dims[3][3] = {
        { 16, 8, 2 },
        { 16, 8, 2 },
        {  8, 16, 2 }
    };
    for (int i = 0; i < 3; i++) {
        gguf_put_str(f, tnames[i]);
        gguf_put_u32(f, 3); /* n_dims */
        gguf_put_u64(f, dims[i][0]);
        gguf_put_u64(f, dims[i][1]);
        gguf_put_u64(f, dims[i][2]);
        gguf_put_u32(f, 0); /* F32 */
        gguf_put_u64(f, (uint64_t)i * 1024u);
    }

    long pos = ftell(f);
    if (pos < 0) { fclose(f); return -1; }
    size_t pad = (32u - ((size_t)pos & 31u)) & 31u;
    uint8_t zeros[32] = {0};
    if (pad > 0) fwrite(zeros, 1, pad, f);

    uint8_t payload[3072];
    for (size_t i = 0; i < sizeof(payload); i++) {
        payload[i] = (uint8_t)((i * 37u + seed_byte) & 0xFFu);
    }
    if (fwrite(payload, 1, sizeof(payload), f) != sizeof(payload)) {
        fclose(f);
        return -1;
    }
    return fclose(f);
}

int test_io_atomic_write(void) {
    char dir[256];
    snprintf(dir, sizeof(dir), "/tmp/tripi_io_test_%d", (int)getpid());
    EXPECT(mkdir(dir, 0755) == 0 || errno == EEXIST, "mkdir io test dir");

    /* 1. Zero-byte write (both NULL and non-NULL buf) */
    char p_zero[320], p_zero_tmp[328];
    snprintf(p_zero, sizeof(p_zero), "%s/zero.bin", dir);
    snprintf(p_zero_tmp, sizeof(p_zero_tmp), "%s.tmp", p_zero);
    EXPECT(tripi_io_write_file_atomic(p_zero, NULL, 0) == 0, "zero-byte atomic write (NULL)");
    struct stat st;
    EXPECT(stat(p_zero, &st) == 0 && st.st_size == 0, "zero-byte file size");
    EXPECT(!path_is_file(p_zero_tmp), "zero-byte tmp cleaned");
    const char dummy = 'x';
    EXPECT(tripi_io_write_file_atomic_ex(p_zero, &dummy, 0, 0644, true) == 0, "zero-byte atomic write (fsync)");
    EXPECT(stat(p_zero, &st) == 0 && st.st_size == 0, "zero-byte fsync file size");

    /* 2. Ordinary write and byte-exact readback */
    char p_ord[320];
    snprintf(p_ord, sizeof(p_ord), "%s/ord.bin", dir);
    const char sample[] = "tripi-atomic-check!";
    const size_t sample_len = sizeof(sample) - 1;
    EXPECT(tripi_io_write_file_atomic_ex(p_ord, sample, sample_len, 0644, true) == 0,
           "ordinary atomic write");
    {
        int fd = open(p_ord, O_RDONLY);
        EXPECT(fd >= 0, "open ord.bin");
        uint8_t got[sizeof(sample) - 1] = {0};
        EXPECT(tripi_io_pread_all_fd(fd, got, sizeof(got), 0) == 0, "pread_all ord.bin");
        close(fd);
        EXPECT(memcmp(got, sample, sample_len) == 0, "ord.bin content exact");
    }

    /* 3. Overlong path rejected with ENAMETOOLONG */
    char huge[4200];
    memset(huge, 'a', sizeof(huge) - 1);
    huge[0] = '/';
    huge[sizeof(huge) - 1] = '\0';
    errno = 0;
    EXPECT(tripi_io_write_file_atomic(huge, sample, sample_len) != 0 && errno == ENAMETOOLONG,
           "overlong path must fail with ENAMETOOLONG");

    /* 4. Injected write failure (bad fd and unwritable directory) */
    errno = 0;
    EXPECT(tripi_io_write_all_fd(-1, sample, sample_len) != 0 && errno == EBADF,
           "write_all_fd(-1) must fail with EBADF");
    errno = 0;
    EXPECT(tripi_io_pwrite_all_fd(-1, sample, sample_len, 0) != 0 && errno == EBADF,
           "pwrite_all_fd(-1) must fail with EBADF");
    {
        char ro_dir[320], ro_file[352], ro_tmp[360];
        snprintf(ro_dir, sizeof(ro_dir), "%s/missing_sub", dir);
        snprintf(ro_file, sizeof(ro_file), "%s/out.bin", ro_dir);
        snprintf(ro_tmp, sizeof(ro_tmp), "%s.tmp", ro_file);
        errno = 0;
        EXPECT(tripi_io_write_file_atomic(ro_file, sample, sample_len) != 0 && errno == ENOENT,
               "write into missing dir must fail with ENOENT");
        EXPECT(!path_is_file(ro_tmp), "missing-dir tmp does not exist");
    }

    /* 5. Failed rename (directory at destination) + cleanup + retry after failure */
    char p_blk[320], p_blk_tmp[328];
    snprintf(p_blk, sizeof(p_blk), "%s/blocked.bin", dir);
    snprintf(p_blk_tmp, sizeof(p_blk_tmp), "%s.tmp", p_blk);
    EXPECT(mkdir(p_blk, 0755) == 0, "mkdir blocking target");
    errno = 0;
    EXPECT(tripi_io_write_file_atomic_ex(p_blk, sample, sample_len, 0644, true) != 0,
           "atomic write over directory must fail");
    EXPECT(errno == EISDIR || errno == ENOTEMPTY || errno == EEXIST,
           "rename over dir errno=%d", errno);
    EXPECT(!path_is_file(p_blk_tmp), "failed rename must clean up .tmp");
    EXPECT(stat(p_blk, &st) == 0 && S_ISDIR(st.st_mode), "blocking directory preserved");

    /* Retry after removing the blocking directory */
    EXPECT(rmdir(p_blk) == 0, "rmdir blocking target");
    EXPECT(tripi_io_write_file_atomic_ex(p_blk, sample, sample_len, 0644, true) == 0,
           "retry after failure must succeed");
    EXPECT(stat(p_blk, &st) == 0 && S_ISREG(st.st_mode) && (size_t)st.st_size == sample_len,
           "retried file exists with exact size");

    /* Cleanup */
    unlink(p_zero);
    unlink(p_ord);
    unlink(p_blk);
    rmdir(dir);
    return 0;
}

int test_stream_pack_publication(void) {
    const char *pack_bin = getenv("TRIPI_TEST_PACK_STREAM_BIN");
    char pack_bin_buf[1280];
    if (!pack_bin || !pack_bin[0]) {
        pack_bin = test_resolve_bin("tripi-pack-stream", pack_bin_buf, sizeof(pack_bin_buf));
    }
    EXPECT(path_is_file(pack_bin), "tripi-pack-stream binary missing: %s", pack_bin);

    char dir[256];
    snprintf(dir, sizeof(dir), "/tmp/tripi_stream_pub_%d", (int)getpid());
    EXPECT(mkdir(dir, 0755) == 0 || errno == EEXIST, "mkdir stream pub dir");

    char gguf[320], out[320], out_tmp[328], idx[328], idx_tmp[336], unrel[320], errlog[320];
    snprintf(gguf,    sizeof(gguf),    "%s/tiny_moe.gguf", dir);
    snprintf(out,     sizeof(out),     "%s/pack.tstream", dir);
    snprintf(out_tmp, sizeof(out_tmp), "%s.tmp", out);
    snprintf(idx,     sizeof(idx),     "%s.json", out);
    snprintf(idx_tmp, sizeof(idx_tmp), "%s.tmp", idx);
    snprintf(unrel,   sizeof(unrel),   "%s/unrelated.txt", dir);
    snprintf(errlog,  sizeof(errlog),  "%s/stderr.txt", dir);

    EXPECT(write_synth_moe_gguf(gguf, 0x11) == 0, "write synthetic MoE GGUF");
    const char *sentinel = "keep-me-intact\n";
    EXPECT(tripi_io_write_file_atomic(unrel, sentinel, strlen(sentinel)) == 0, "write unrelated sentinel");

    /* Case A: Force manifest publication failure by placing a directory at <out>.json */
    EXPECT(mkdir(idx, 0755) == 0, "mkdir blocking manifest path");
    const char *argv_a[] = { pack_bin, gguf, "-o", out, "--align", "4096", NULL };
    int rc = run_argv_wait(argv_a, errlog);
    EXPECT(rc >= 0 && WIFEXITED(rc) && WEXITSTATUS(rc) != 0,
           "tripi-pack-stream must exit nonzero when manifest rename fails");
    EXPECT(!file_contains_str(errlog, "DONE:"),
           "tripi-pack-stream must not print DONE on manifest failure");
    EXPECT(!path_is_file(idx_tmp), "temporary manifest .json.tmp must be cleaned up");
    EXPECT(!path_is_file(out_tmp), "temporary payload .tmp must not remain");
    EXPECT(file_contains_str(unrel, "keep-me-intact"), "unrelated file must be preserved");
    struct stat st;
    EXPECT(stat(idx, &st) == 0 && S_ISDIR(st.st_mode), "blocking manifest dir must be preserved");
    EXPECT(stat(out, &st) == 0 && S_ISREG(st.st_mode), "published payload must not be deleted by generic cleanup");

    /* Case B: Retry after removing the blocking directory -> must succeed cleanly */
    EXPECT(rmdir(idx) == 0, "rmdir blocking manifest path");
    rc = run_argv_wait(argv_a, errlog);
    EXPECT(rc >= 0 && WIFEXITED(rc) && WEXITSTATUS(rc) == 0,
           "tripi-pack-stream retry must exit 0");
    EXPECT(file_contains_str(errlog, "DONE:"), "tripi-pack-stream retry must report DONE");
    EXPECT(path_is_file(out) && path_is_file(idx), "both payload and manifest must exist");
    EXPECT(!path_is_file(idx_tmp) && !path_is_file(out_tmp), "no .tmp leftovers after success");

    /* Verify parsed manifest fields and payload CRC32C */
    TriPiJson *mj = tripi_json_parse_file(idx);
    EXPECT(mj != NULL, "parse published .tstream.json");
    EXPECT(strcmp(tripi_json_get_str(mj, "magic", ""), "TSTRM001") == 0, "manifest magic");
    EXPECT(strcmp(tripi_json_get_str(mj, "arch", ""), "qwen3moe") == 0, "manifest arch");
    EXPECT(tripi_json_get_i64(mj, "n_layers", 0) == 1 && tripi_json_get_i64(mj, "n_experts", 0) == 2,
           "manifest layer/expert counts");
    const TriPiJson *ents = tripi_json_get(mj, "entries");
    EXPECT(ents && tripi_json_len(ents) == 2, "manifest entry count == 2");
    {
        int pfd = open(out, O_RDONLY);
        EXPECT(pfd >= 0, "open published .tstream");
        for (size_t i = 0; i < 2; i++) {
            const TriPiJson *e = tripi_json_at(ents, i);
            uint64_t off = (uint64_t)tripi_json_get_i64(e, "off", 0);
            uint32_t useful = (uint32_t)tripi_json_get_i64(e, "useful", 0);
            uint32_t want_crc = (uint32_t)tripi_json_get_i64(e, "crc32c", 0);
            EXPECT(off >= 4096 && useful > 0, "entry off/useful");
            uint8_t *ebuf = (uint8_t *)malloc(useful);
            EXPECT(ebuf != NULL, "alloc entry check buf");
            EXPECT(tripi_io_pread_all_fd(pfd, ebuf, useful, off) == 0, "read packed expert");
            uint32_t got_crc = tripi_crc32c(0, ebuf, useful);
            free(ebuf);
            EXPECT(got_crc == want_crc, "expert %zu crc32c mismatch", i);
        }
        close(pfd);
    }
    tripi_json_free(mj);

    /* Case C: Payload rename failure with an existing valid manifest present */
    char out2[320], out2_tmp[328], idx2[328];
    snprintf(out2,     sizeof(out2),     "%s/pack2.tstream", dir);
    snprintf(out2_tmp, sizeof(out2_tmp), "%s.tmp", out2);
    snprintf(idx2,     sizeof(idx2),     "%s.json", out2);
    EXPECT(mkdir(out2, 0755) == 0, "mkdir blocking payload path");
    const char *prev_man = "{\"magic\":\"PREVIOUS\"}\n";
    EXPECT(tripi_io_write_file_atomic(idx2, prev_man, strlen(prev_man)) == 0, "write existing manifest");
    const char *argv_c[] = { pack_bin, gguf, "-o", out2, "--align", "4096", NULL };
    rc = run_argv_wait(argv_c, errlog);
    EXPECT(rc >= 0 && WIFEXITED(rc) && WEXITSTATUS(rc) != 0,
           "payload rename failure must exit nonzero");
    EXPECT(!file_contains_str(errlog, "DONE:"), "payload rename failure must not print DONE");
    EXPECT(!path_is_file(out2_tmp), "payload .tmp must be cleaned up on rename failure");
    EXPECT(file_contains_str(idx2, "PREVIOUS"), "existing manifest must be preserved on payload rename failure");

    /* Cleanup */
    unlink(idx2);
    rmdir(out2);
    unlink(out);
    unlink(idx);
    unlink(gguf);
    unlink(unrel);
    unlink(errlog);
    rmdir(dir);
    return 0;
}
