/*
 * test_prefix_index_unit.c - Comprehensive ASan+UBSan+LSan, TSan, and multi-process
 *                            (fork()) unit & concurrency suite for R7
 *                            (csrc/tripi_prefix_index.{h,c}).
 *
 * Covers:
 *   1. Cold start -> publish -> restart (fresh handle) -> longest-prefix discovery
 *      (32, 64, 128 tokens, exact vs min_tail_tokens=1, divergence fallback).
 *   2. Exact token verification rejecting tampered stored tokens & simulated
 *      prefix_key / tokens_sha256 hash collisions.
 *   3. Corrupt/truncated checkpoints, incompatible format version, reserved bits,
 *      1-bit payload corruption, and orphan .tmp.* recovery (protecting live writers).
 *   4. Full v2 context boundary isolation: tenant, adapter digest/scale, KV precision/
 *      window/sinks, tmax, geometry, model/tokenizer fp, template/renderer digest,
 *      model namespace, conversation, thinking, recall digest, state flags, while
 *      downstream-only sampling options still HIT.
 *   5. Cross-process (fork()) LRU ordering, entry & byte quota enforcement, and
 *      active reader lease protection across processes.
 *   6. Real 9-process (fork()) concurrent stress: 4 writers + 4 readers + 1 quota/
 *      recovery process racing simultaneously with zero corrupt/partial reads and
 *      graceful waitpid teardown (zero SIGKILL).
 *   7. Multi-threaded (8 pthreads) shared-handle + multi-handle stress for TSan.
 */
#define _GNU_SOURCE

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include "tripi_hash.h"
#include "tripi_prefix_index.h"
#include "tripi_req_opts.h"

static int g_pass = 0;
static int g_fail = 0;

#define CHK(cond, msg) do { \
    if (cond) { g_pass++; } \
    else { \
        fprintf(stderr, "[FAIL] line %d: %s\n", __LINE__, (msg)); \
        g_fail++; \
    } \
} while (0)

/* ============================================================================
 * Helpers: Temp Directory, Deterministic Data, Binary Patching & Child Reaping
 * ============================================================================ */

static int make_temp_dir(char out_dir[256]) {
    snprintf(out_dir, 256, "/tmp/tripi_pidx_test_XXXXXX");
    if (!mkdtemp(out_dir)) return -1;
    return 0;
}

static void rm_rf_dir(const char *dir) {
    if (!dir || !dir[0]) return;
    DIR *dp = opendir(dir);
    if (dp) {
        struct dirent *de = NULL;
        char path[512];
        while ((de = readdir(dp)) != NULL) {
            if (strcmp(de->d_name, ".") == 0 || strcmp(de->d_name, "..") == 0) continue;
            int n = snprintf(path, sizeof(path), "%s/%s", dir, de->d_name);
            if (n > 0 && (size_t)n < sizeof(path)) {
                struct stat st;
                if (lstat(path, &st) == 0 && S_ISDIR(st.st_mode)) {
                    rm_rf_dir(path);
                } else {
                    (void)unlink(path);
                }
            }
        }
        closedir(dp);
    }
    (void)rmdir(dir);
}

static TriPiEngineInfo make_base_info(void) {
    TriPiEngineInfo info;
    memset(&info, 0, sizeof(info));
    info.family        = TRIPI_FAMILY_QWEN4;
    info.nl            = 32;
    info.H             = 2048;
    info.NH            = 16;
    info.NKV           = 4;
    info.HD            = 128;
    info.vocab         = 151936;
    info.tmax          = 8192;
    info.kv_type       = 1; /* Q8_0 */
    info.kv_window     = 4096;
    info.kv_sinks      = 4;
    info.has_mtp       = true;
    info.has_drafter   = false;
    info.has_solospec  = false;
    info.has_lora      = true;
    info.n_loras       = 1;
    info.has_recurrent = false;
    snprintf(info.model_fp, sizeof(info.model_fp),
             "1111111111111111111111111111111111111111111111111111111111111111");
    snprintf(info.tok_fp, sizeof(info.tok_fp),
             "2222222222222222222222222222222222222222222222222222222222222222");
    return info;
}

static TriPiKeyIdentity make_base_id(void) {
    TriPiKeyIdentity id;
    memset(&id, 0, sizeof(id));
    id.template_id     = "qwen4";
    id.enable_thinking = false;
    id.media_digest    = "";
    id.tenant_id       = "tenant-alpha";
    id.conversation_id = "conv-001";
    id.recall_digest   = "";
    return id;
}

static int make_base_opts(TriPiReqOptions *opts) {
    tripi_req_opts_init_default(opts);
    if (tripi_req_opts_set_model_namespace(opts, "ns-prod-a") != 0) return -1;
    if (tripi_req_opts_set_renderer_digest(opts, "renderer-sha-v1") != 0) return -1;
    if (tripi_req_opts_add_adapter(opts, "lora-digest-aaa", 1.0f) != 0) return -1;
    return 0;
}

static void fill_prompt_tokens(int32_t *dst, int32_t n, int32_t base) {
    for (int32_t i = 0; i < n; i++) {
        dst[i] = base + i * 17 + (i % 7);
    }
}

static void fill_payload_pattern(uint8_t *dst, size_t len, uint32_t ctx_tag, int32_t n_toks) {
    uint64_t s = ((uint64_t)ctx_tag << 32) ^ (uint64_t)(uint32_t)n_toks ^ 0x9E3779B97F4A7C15ULL;
    for (size_t i = 0; i < len; i++) {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        dst[i] = (uint8_t)((s * 0x2545F4914F6CDD1DULL) >> 56);
    }
}

static bool verify_payload_pattern(const uint8_t *buf, size_t len, uint32_t ctx_tag, int32_t n_toks) {
    uint64_t s = ((uint64_t)ctx_tag << 32) ^ (uint64_t)(uint32_t)n_toks ^ 0x9E3779B97F4A7C15ULL;
    for (size_t i = 0; i < len; i++) {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        uint8_t exp = (uint8_t)((s * 0x2545F4914F6CDD1DULL) >> 56);
        if (buf[i] != exp) return false;
    }
    return true;
}

static void put_u32_le_test(uint8_t *dst, uint32_t v) {
    dst[0] = (uint8_t)(v & 0xFFu);
    dst[1] = (uint8_t)((v >> 8) & 0xFFu);
    dst[2] = (uint8_t)((v >> 16) & 0xFFu);
    dst[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static void recompute_header_sha256(uint8_t hdr[TRIPI_PREFIX_INDEX_HEADER_BYTES]) {
    TriPiSha256 h;
    tripi_sha256_init(&h);
    tripi_sha256_update(&h, hdr, 352u);
    tripi_sha256_final(&h, hdr + 352u);
}

static int read_entire_file(const char *path, uint8_t **out_buf, size_t *out_len) {
    *out_buf = NULL;
    *out_len = 0;
    int fd = open(path, O_RDONLY);
    if (fd < 0) return -1;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 0) {
        close(fd);
        return -1;
    }
    size_t sz = (size_t)st.st_size;
    uint8_t *buf = (uint8_t *)malloc(sz ? sz : 1u);
    if (!buf) {
        close(fd);
        return -1;
    }
    size_t got = 0;
    while (got < sz) {
        ssize_t r = read(fd, buf + got, sz - got);
        if (r < 0) {
            if (errno == EINTR) continue;
            free(buf);
            close(fd);
            return -1;
        }
        if (r == 0) break;
        got += (size_t)r;
    }
    close(fd);
    if (got != sz) {
        free(buf);
        return -1;
    }
    *out_buf = buf;
    *out_len = sz;
    return 0;
}

static int write_entire_file(const char *path, const uint8_t *buf, size_t len) {
    int fd = open(path, O_CREAT | O_TRUNC | O_WRONLY, 0600);
    if (fd < 0) return -1;
    size_t done = 0;
    while (done < len) {
        ssize_t w = write(fd, buf + done, len - done);
        if (w < 0) {
            if (errno == EINTR) continue;
            close(fd);
            return -1;
        }
        done += (size_t)w;
    }
    close(fd);
    return 0;
}

static int pipe_write_byte(int fd, uint8_t b) {
    for (;;) {
        ssize_t w = write(fd, &b, 1u);
        if (w == 1) return 0;
        if (w < 0 && errno == EINTR) continue;
        return -1;
    }
}

static int pipe_read_byte(int fd, uint8_t *out_b) {
    for (;;) {
        ssize_t r = read(fd, out_b, 1u);
        if (r == 1) return 0;
        if (r < 0 && errno == EINTR) continue;
        return -1;
    }
}

/* Graceful child reaper: polls waitpid(WNOHANG) up to timeout_ms, sends SIGTERM on hang
 * (NEVER SIGKILL per AGENTS.md safety rules). Returns number of failed/hung children. */
static int wait_children_graceful(const pid_t *pids, int n_pids, int timeout_ms) {
    bool done[32];
    int statuses[32];
    memset(done, 0, sizeof(done));
    memset(statuses, 0, sizeof(statuses));
    int remaining = n_pids;

    struct timespec start;
    clock_gettime(CLOCK_MONOTONIC, &start);

    while (remaining > 0) {
        for (int i = 0; i < n_pids; i++) {
            if (done[i] || pids[i] <= 0) continue;
            int st = 0;
            pid_t r = waitpid(pids[i], &st, WNOHANG);
            if (r == pids[i]) {
                done[i] = true;
                statuses[i] = st;
                remaining--;
            } else if (r < 0 && errno != EINTR) {
                done[i] = true;
                statuses[i] = -1;
                remaining--;
            }
        }
        if (remaining == 0) break;

        struct timespec now;
        clock_gettime(CLOCK_MONOTONIC, &now);
        long elapsed_ms = (long)((now.tv_sec - start.tv_sec) * 1000L +
                                 (now.tv_nsec - start.tv_nsec) / 1000000L);
        if (elapsed_ms >= timeout_ms) {
            /* Graceful SIGTERM only (zero SIGKILL) */
            for (int i = 0; i < n_pids; i++) {
                if (!done[i] && pids[i] > 0) {
                    fprintf(stderr, "[WARN] child pid=%ld timed out after %ld ms; sending SIGTERM\n",
                            (long)pids[i], elapsed_ms);
                    (void)kill(pids[i], SIGTERM);
                }
            }
            /* Bounded grace drain after SIGTERM */
            struct timespec grace_start;
            clock_gettime(CLOCK_MONOTONIC, &grace_start);
            while (remaining > 0) {
                for (int i = 0; i < n_pids; i++) {
                    if (done[i] || pids[i] <= 0) continue;
                    int st = 0;
                    pid_t r = waitpid(pids[i], &st, WNOHANG);
                    if (r == pids[i]) {
                        done[i] = true;
                        statuses[i] = -1; /* mark timed-out child as failure */
                        remaining--;
                    }
                }
                if (remaining == 0) break;
                struct timespec gnow;
                clock_gettime(CLOCK_MONOTONIC, &gnow);
                long gms = (long)((gnow.tv_sec - grace_start.tv_sec) * 1000L +
                                  (gnow.tv_nsec - grace_start.tv_nsec) / 1000000L);
                if (gms >= 2000) break;
                struct timespec nap = { 0, 5000000L };
                nanosleep(&nap, NULL);
            }
            break;
        }
        struct timespec nap = { 0, 2000000L }; /* 2 ms */
        nanosleep(&nap, NULL);
    }

    int failures = remaining;
    for (int i = 0; i < n_pids; i++) {
        if (done[i]) {
            if (!WIFEXITED(statuses[i]) || WEXITSTATUS(statuses[i]) != 0) {
                failures++;
            }
        }
    }
    return failures;
}

/* ============================================================================
 * Test 1: Cold Start -> Publish -> Restart -> Longest-Prefix Discovery
 * ============================================================================ */

static void test_cold_publish_restart_longest_prefix(void) {
    char root[256];
    CHK(make_temp_dir(root) == 0, "T1: mkdtemp");
    char dir[320];
    snprintf(dir, sizeof(dir), "%s/ckpt_store", root);

    TriPiPrefixIndexConfig cfg;
    tripi_prefix_index_config_default(&cfg);
    cfg.dir = dir;

    TriPiPrefixIndex *idx = tripi_prefix_index_open(&cfg);
    CHK(idx != NULL, "T1: cold open creates directory cleanly");

    struct stat dst;
    CHK(stat(dir, &dst) == 0 && S_ISDIR(dst.st_mode), "T1: checkpoint dir exists");

    TriPiEngineInfo info = make_base_info();
    TriPiKeyIdentity id  = make_base_id();
    TriPiReqOptions opts;
    CHK(make_base_opts(&opts) == 0, "T1: make_base_opts");

    int32_t prompt[192];
    fill_prompt_tokens(prompt, 192, 1000);

    TriPiPrefixLease lease;
    CHK(tripi_prefix_index_find_longest(idx, &info, &id, &opts, prompt, 192, &lease) ==
        TRIPI_PREFIX_INDEX_MISS, "T1: cold lookup returns MISS");
    CHK(!lease.valid && lease.fd < 0, "T1: miss leaves lease invalid");

    /* Publish lengths 32, 64, 128 with distinct payloads */
    uint8_t pay32[512], pay64[1024], pay128[2048];
    fill_payload_pattern(pay32, sizeof(pay32), 1u, 32);
    fill_payload_pattern(pay64, sizeof(pay64), 1u, 64);
    fill_payload_pattern(pay128, sizeof(pay128), 1u, 128);

    TriPiPrefixPublishResult r32, r64, r128;
    CHK(tripi_prefix_index_publish(idx, &info, &id, &opts, prompt, 32, pay32, sizeof(pay32), &r32)
        == TRIPI_PREFIX_INDEX_OK, "T1: publish 32 tokens");
    CHK(tripi_prefix_index_publish(idx, &info, &id, &opts, prompt, 64, pay64, sizeof(pay64), &r64)
        == TRIPI_PREFIX_INDEX_OK, "T1: publish 64 tokens");
    CHK(tripi_prefix_index_publish(idx, &info, &id, &opts, prompt, 128, pay128, sizeof(pay128), &r128)
        == TRIPI_PREFIX_INDEX_OK, "T1: publish 128 tokens");

    /* Simulate process restart: close handle and open a brand-new handle on the same directory */
    tripi_prefix_index_close(idx);
    idx = tripi_prefix_index_open(&cfg);
    CHK(idx != NULL, "T1: fresh open after restart succeeds");

    TriPiPrefixIndexStats st;
    CHK(tripi_prefix_index_stats(idx, &st) == TRIPI_PREFIX_INDEX_OK, "T1: stats after restart");
    CHK(st.entries == 3u, "T1: 3 entries reconstructed on restart");
    CHK(st.total_bytes == r32.file_bytes + r64.file_bytes + r128.file_bytes,
        "T1: exact total_bytes reconstructed on restart");

    /* 160-token prompt -> matches longest prefix (128) */
    CHK(tripi_prefix_index_find_longest(idx, &info, &id, &opts, prompt, 160, &lease) ==
        TRIPI_PREFIX_INDEX_HIT, "T1: 160-token prompt hits 128-token prefix");
    CHK(lease.valid && lease.fd >= 0 && lease.n_tokens == 128, "T1: matched length is 128");
    CHK(strcmp(lease.ckpt_path, r128.ckpt_path) == 0, "T1: lease path matches published 128 path");

    size_t got_pay_len = 0;
    CHK(tripi_prefix_index_lease_read_payload(&lease, NULL, 0, &got_pay_len) == TRIPI_PREFIX_INDEX_OK &&
        got_pay_len == sizeof(pay128), "T1: payload size query == 2048");
    uint8_t rd_buf[2048];
    CHK(tripi_prefix_index_lease_read_payload(&lease, rd_buf, sizeof(rd_buf), &got_pay_len) ==
        TRIPI_PREFIX_INDEX_OK && memcmp(rd_buf, pay128, sizeof(pay128)) == 0,
        "T1: read payload matches 128-token blob byte-for-byte");

    int32_t rd_toks[128];
    int32_t got_nt = 0;
    CHK(tripi_prefix_index_lease_read_tokens(&lease, rd_toks, 128, &got_nt) == TRIPI_PREFIX_INDEX_OK &&
        got_nt == 128 && memcmp(rd_toks, prompt, sizeof(rd_toks)) == 0,
        "T1: stored tokens match prompt[0..128) exactly");

    tripi_prefix_index_lease_release(idx, &lease);
    tripi_prefix_index_lease_release(idx, &lease); /* idempotent double release */
    CHK(!lease.valid && lease.fd < 0, "T1: lease cleared after release");

    /* Exact 128-token prompt: default min_tail_tokens=0 -> HIT 128; min_tail_tokens=1 -> HIT 64 */
    CHK(tripi_prefix_index_find_longest(idx, &info, &id, &opts, prompt, 128, &lease) ==
        TRIPI_PREFIX_INDEX_HIT && lease.n_tokens == 128, "T1: exact 128 hits 128 with tail=0");
    tripi_prefix_index_lease_release(idx, &lease);

    CHK(tripi_prefix_index_find_longest_ex(idx, &info, &id, &opts, prompt, 128, -1, 1, &lease) ==
        TRIPI_PREFIX_INDEX_HIT && lease.n_tokens == 64, "T1: 128 with min_tail=1 falls back to 64");
    tripi_prefix_index_lease_release(idx, &lease);

    /* 100-token prompt -> matches 64 */
    CHK(tripi_prefix_index_find_longest(idx, &info, &id, &opts, prompt, 100, &lease) ==
        TRIPI_PREFIX_INDEX_HIT && lease.n_tokens == 64, "T1: 100-token prompt hits 64");
    CHK(tripi_prefix_index_lease_read_payload(&lease, rd_buf, sizeof(rd_buf), &got_pay_len) ==
        TRIPI_PREFIX_INDEX_OK && got_pay_len == sizeof(pay64) &&
        memcmp(rd_buf, pay64, sizeof(pay64)) == 0, "T1: 64-token payload exact");
    tripi_prefix_index_lease_release(idx, &lease);

    /* Diverge at token 70 -> 128 misses, 64 hits */
    int32_t div70[160];
    memcpy(div70, prompt, sizeof(div70));
    div70[70] ^= 0x5555;
    CHK(tripi_prefix_index_find_longest(idx, &info, &id, &opts, div70, 160, &lease) ==
        TRIPI_PREFIX_INDEX_HIT && lease.n_tokens == 64, "T1: divergence at 70 hits 64");
    tripi_prefix_index_lease_release(idx, &lease);

    /* Diverge at token 40 -> 64 misses, 32 hits */
    int32_t div40[160];
    memcpy(div40, prompt, sizeof(div40));
    div40[40] ^= 0x1234;
    CHK(tripi_prefix_index_find_longest(idx, &info, &id, &opts, div40, 160, &lease) ==
        TRIPI_PREFIX_INDEX_HIT && lease.n_tokens == 32, "T1: divergence at 40 hits 32");
    CHK(tripi_prefix_index_lease_read_payload(&lease, rd_buf, sizeof(rd_buf), &got_pay_len) ==
        TRIPI_PREFIX_INDEX_OK && got_pay_len == sizeof(pay32) &&
        memcmp(rd_buf, pay32, sizeof(pay32)) == 0, "T1: 32-token payload exact");
    tripi_prefix_index_lease_release(idx, &lease);

    /* Diverge at token 5 -> all stored prefixes miss */
    int32_t div5[160];
    memcpy(div5, prompt, sizeof(div5));
    div5[5] ^= 0x77;
    CHK(tripi_prefix_index_find_longest(idx, &info, &id, &opts, div5, 160, &lease) ==
        TRIPI_PREFIX_INDEX_MISS, "T1: divergence at token 5 returns MISS");

    /* Prompt shorter than shortest prefix (20 < 32) -> MISS */
    CHK(tripi_prefix_index_find_longest(idx, &info, &id, &opts, prompt, 20, &lease) ==
        TRIPI_PREFIX_INDEX_MISS, "T1: 20-token prompt returns MISS");

    CHK(tripi_prefix_index_stats(idx, &st) == TRIPI_PREFIX_INDEX_OK &&
        st.active_local_leases == 0u, "T1: active_local_leases returns to 0");

    tripi_req_opts_destroy(&opts);
    tripi_prefix_index_close(idx);
    rm_rf_dir(root);
}

/* ============================================================================
 * Test 2: Exact Token Verification & Simulated Hash-Collision Rejection
 * ============================================================================ */

static void test_exact_token_verification_and_hash_collision(void) {
    char root[256];
    CHK(make_temp_dir(root) == 0, "T2: mkdtemp");

    TriPiPrefixIndexConfig cfg;
    tripi_prefix_index_config_default(&cfg);
    cfg.dir = root;

    TriPiPrefixIndex *idx = tripi_prefix_index_open(&cfg);
    CHK(idx != NULL, "T2: open");

    TriPiEngineInfo info = make_base_info();
    TriPiKeyIdentity id  = make_base_id();
    TriPiReqOptions opts;
    CHK(make_base_opts(&opts) == 0, "T2: make_base_opts");

    int32_t prompt[128];
    fill_prompt_tokens(prompt, 128, 2000);

    uint8_t pay32[256], pay64[512];
    fill_payload_pattern(pay32, sizeof(pay32), 2u, 32);
    fill_payload_pattern(pay64, sizeof(pay64), 2u, 64);

    TriPiPrefixPublishResult r32, r64;
    CHK(tripi_prefix_index_publish(idx, &info, &id, &opts, prompt, 32, pay32, sizeof(pay32), &r32)
        == TRIPI_PREFIX_INDEX_OK, "T2: publish 32");
    CHK(tripi_prefix_index_publish(idx, &info, &id, &opts, prompt, 64, pay64, sizeof(pay64), &r64)
        == TRIPI_PREFIX_INDEX_OK, "T2: publish 64");

    /* Case A: Simulated DOUBLE hash collision (header prefix_key, sample_tokens, tokens_sha256,
     * and header_sha256 all match query prompt[0..64), EXCEPT stored token[7] on disk differs!). */
    uint8_t *raw = NULL;
    size_t raw_len = 0;
    CHK(read_entire_file(r64.ckpt_path, &raw, &raw_len) == 0, "T2: read 64-token file");
    size_t tok7_off = TRIPI_PREFIX_INDEX_HEADER_BYTES + 7u * 4u;
    raw[tok7_off] ^= 0x01u; /* flip 1 bit in non-sampled token 7 */
    CHK(write_entire_file(r64.ckpt_path, raw, raw_len) == 0, "T2: write tampered token[7] file");
    free(raw);

    TriPiPrefixLease lease;
    CHK(tripi_prefix_index_find_longest(idx, &info, &id, &opts, prompt, 96, &lease) ==
        TRIPI_PREFIX_INDEX_HIT, "T2: double-collision on 64 falls back cleanly to 32");
    CHK(lease.n_tokens == 32, "T2: fallback matched exact length 32");
    tripi_prefix_index_lease_release(idx, &lease);

    TriPiPrefixIndexStats st;
    CHK(tripi_prefix_index_stats(idx, &st) == TRIPI_PREFIX_INDEX_OK &&
        st.mismatch_rejects >= 1u, "T2: mismatch_rejects incremented on stored token mismatch");

    /* Case B: Simulated prefix_key SHA-256 collision where file at <prefix_key_of_A>.tpx2
     * has a completely self-consistent header + tokens_sha256 + payload over DIFFERENT tokens B. */
    int32_t prompt_b[64];
    memcpy(prompt_b, prompt, sizeof(prompt_b));
    prompt_b[11] ^= 0x7F; /* non-sampled index differs */
    TriPiPrefixPublishResult r64_b;
    CHK(tripi_prefix_index_publish(idx, &info, &id, &opts, prompt_b, 64, pay64, sizeof(pay64), &r64_b)
        == TRIPI_PREFIX_INDEX_OK, "T2: publish alt 64-token B");

    CHK(read_entire_file(r64_b.ckpt_path, &raw, &raw_len) == 0, "T2: read B file");
    /* Forge prefix_key_hex in header to match prompt A's prefix_key and recompute header_sha256 */
    memcpy(raw + 80u, r64.prefix_key_hex, 64u);
    recompute_header_sha256(raw);
    CHK(write_entire_file(r64.ckpt_path, raw, raw_len) == 0, "T2: overwrite A path with forged B");
    free(raw);
    (void)unlink(r64_b.ckpt_path);

    /* Restart handle so fresh scan loads the forged colliding file */
    tripi_prefix_index_close(idx);
    idx = tripi_prefix_index_open(&cfg);
    CHK(idx != NULL, "T2: reopen after forging colliding prefix_key");

    CHK(tripi_prefix_index_find_longest(idx, &info, &id, &opts, prompt, 96, &lease) ==
        TRIPI_PREFIX_INDEX_HIT && lease.n_tokens == 32,
        "T2: simulated prefix_key collision rejected; fell back cleanly to 32");
    tripi_prefix_index_lease_release(idx, &lease);

    /* Remove intact 32-token entry -> lookup MUST return MISS (never restore forged 64!) */
    CHK(unlink(r32.ckpt_path) == 0, "T2: unlink 32-token entry");
    CHK(tripi_prefix_index_refresh(idx) == TRIPI_PREFIX_INDEX_OK, "T2: refresh");
    CHK(tripi_prefix_index_find_longest(idx, &info, &id, &opts, prompt, 96, &lease) ==
        TRIPI_PREFIX_INDEX_MISS, "T2: forged 64 alone returns clean MISS");

    tripi_req_opts_destroy(&opts);
    tripi_prefix_index_close(idx);
    rm_rf_dir(root);
}

/* ============================================================================
 * Test 3: Corrupt/Truncated Checkpoint & Orphan .tmp Recovery
 * ============================================================================ */

static void test_corrupt_truncated_and_orphan_recovery(void) {
    char root[256];
    CHK(make_temp_dir(root) == 0, "T3: mkdtemp");

    TriPiPrefixIndexConfig cfg;
    tripi_prefix_index_config_default(&cfg);
    cfg.dir = root;

    TriPiPrefixIndex *idx = tripi_prefix_index_open(&cfg);
    CHK(idx != NULL, "T3: open");

    TriPiEngineInfo info = make_base_info();
    TriPiKeyIdentity id  = make_base_id();
    TriPiReqOptions opts;
    CHK(make_base_opts(&opts) == 0, "T3: make_base_opts");

    int32_t prompt[128];
    fill_prompt_tokens(prompt, 128, 3000);
    uint8_t pay32[300], pay64[600];
    fill_payload_pattern(pay32, sizeof(pay32), 3u, 32);
    fill_payload_pattern(pay64, sizeof(pay64), 3u, 64);

    TriPiPrefixPublishResult r32, r64;
    CHK(tripi_prefix_index_publish(idx, &info, &id, &opts, prompt, 32, pay32, sizeof(pay32), &r32)
        == TRIPI_PREFIX_INDEX_OK, "T3: publish 32");
    CHK(tripi_prefix_index_publish(idx, &info, &id, &opts, prompt, 64, pay64, sizeof(pay64), &r64)
        == TRIPI_PREFIX_INDEX_OK, "T3: publish 64");

    /* 1. Flip 1 bit in the payload of the 64-token file -> lookup must reject 64 & fall back to 32 */
    uint8_t *raw = NULL;
    size_t raw_len = 0;
    CHK(read_entire_file(r64.ckpt_path, &raw, &raw_len) == 0, "T3: read 64 file");
    raw[raw_len - 1u] ^= 0x80u;
    CHK(write_entire_file(r64.ckpt_path, raw, raw_len) == 0, "T3: corrupt 1 payload bit in 64");

    TriPiPrefixLease lease;
    CHK(tripi_prefix_index_find_longest(idx, &info, &id, &opts, prompt, 96, &lease) ==
        TRIPI_PREFIX_INDEX_HIT && lease.n_tokens == 32,
        "T3: 1-bit payload corruption on 64 falls back cleanly to 32");
    tripi_prefix_index_lease_release(idx, &lease);

    TriPiPrefixIndexStats st;
    CHK(tripi_prefix_index_stats(idx, &st) == TRIPI_PREFIX_INDEX_OK &&
        st.corrupt_rejects >= 1u, "T3: corrupt_rejects recorded");

    /* 2. Inject dead orphan .tmp, live locked .tmp, truncated .tpx2, bad magic, bad version, non-zero reserved */
    char dead_tmp[384], live_tmp[384], trunc_f[384], magic_f[384], ver_f[384], rsv_f[384];
    snprintf(dead_tmp, sizeof(dead_tmp), "%s/.tmp.999999.1.1.tpx2", root);
    snprintf(live_tmp, sizeof(live_tmp), "%s/.tmp.live.1.1.tpx2", root);
    snprintf(trunc_f,  sizeof(trunc_f),  "%s/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa.tpx2", root);
    snprintf(magic_f,  sizeof(magic_f),  "%s/bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb.tpx2", root);
    snprintf(ver_f,    sizeof(ver_f),    "%s/cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc.tpx2", root);
    snprintf(rsv_f,    sizeof(rsv_f),    "%s/dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd.tpx2", root);

    uint8_t junk[120];
    memset(junk, 0xAB, sizeof(junk));
    CHK(write_entire_file(dead_tmp, junk, sizeof(junk)) == 0, "T3: create dead orphan .tmp");
    CHK(write_entire_file(trunc_f, junk, sizeof(junk)) == 0, "T3: create truncated .tpx2");

    /* Live locked temp file simulating an active concurrent writer */
    int live_fd = open(live_tmp, O_CREAT | O_EXCL | O_RDWR | O_CLOEXEC, 0600);
    CHK(live_fd >= 0 && flock(live_fd, LOCK_EX | LOCK_NB) == 0, "T3: create + flock live .tmp");

    /* Bad magic */
    uint8_t *bad = (uint8_t *)malloc(raw_len);
    CHK(bad != NULL, "T3: alloc bad");
    memcpy(bad, raw, raw_len);
    memcpy(bad, "BADMAGIC", 8u);
    CHK(write_entire_file(magic_f, bad, raw_len) == 0, "T3: write bad-magic .tpx2");

    /* Legacy format_version = 1 with recomputed header_sha256 */
    memcpy(bad, raw, raw_len);
    memcpy(bad + 80u, "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc", 64u);
    put_u32_le_test(bad + 8u, 1u);
    recompute_header_sha256(bad);
    CHK(write_entire_file(ver_f, bad, raw_len) == 0, "T3: write incompatible version=1 .tpx2");

    /* Non-zero reserved byte with recomputed header_sha256 */
    memcpy(bad, raw, raw_len);
    memcpy(bad + 80u, "dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd", 64u);
    bad[320] = 0x01u;
    recompute_header_sha256(bad);
    CHK(write_entire_file(rsv_f, bad, raw_len) == 0, "T3: write non-zero reserved .tpx2");
    free(bad);
    free(raw);

    /* Close and reopen to trigger full restart recovery */
    tripi_prefix_index_close(idx);
    idx = tripi_prefix_index_open(&cfg);
    CHK(idx != NULL, "T3: reopen triggers restart recovery cleanly");

    struct stat fst;
    CHK(stat(dead_tmp, &fst) != 0 && errno == ENOENT, "T3: dead orphan .tmp swept");
    CHK(stat(live_tmp, &fst) == 0, "T3: live flock-held .tmp preserved safely");
    CHK(stat(trunc_f, &fst) != 0 && errno == ENOENT, "T3: truncated .tpx2 swept");
    CHK(stat(magic_f, &fst) != 0 && errno == ENOENT, "T3: bad-magic .tpx2 swept");
    CHK(stat(ver_f, &fst) != 0 && errno == ENOENT, "T3: incompatible version=1 .tpx2 swept");
    CHK(stat(rsv_f, &fst) != 0 && errno == ENOENT, "T3: non-zero reserved .tpx2 swept");

    /* Release live temp writer -> explicit recover() now sweeps it */
    close(live_fd);
    uint32_t orphans = 0, corrupts = 0;
    CHK(tripi_prefix_index_recover(idx, &orphans, &corrupts) == TRIPI_PREFIX_INDEX_OK,
        "T3: explicit recover");
    CHK(orphans == 1u, "T3: released .tmp swept by recover");
    CHK(stat(live_tmp, &fst) != 0 && errno == ENOENT, "T3: live_tmp removed after writer exited");

    /* Now truncate the remaining 32-token checkpoint too -> clean MISS (ordinary recompute) */
    CHK(truncate(r32.ckpt_path, 100) == 0, "T3: truncate 32-token file in-place");
    CHK(tripi_prefix_index_find_longest(idx, &info, &id, &opts, prompt, 96, &lease) ==
        TRIPI_PREFIX_INDEX_MISS, "T3: all entries corrupt/truncated -> clean MISS");

    tripi_req_opts_destroy(&opts);
    tripi_prefix_index_close(idx);
    rm_rf_dir(root);
}

/* ============================================================================
 * Test 4: Full v2 Context Boundary Isolation
 * ============================================================================ */

static void test_context_boundary_isolation(void) {
    char root[256];
    CHK(make_temp_dir(root) == 0, "T4: mkdtemp");

    TriPiPrefixIndexConfig cfg;
    tripi_prefix_index_config_default(&cfg);
    cfg.dir = root;

    TriPiPrefixIndex *idx = tripi_prefix_index_open(&cfg);
    CHK(idx != NULL, "T4: open");

    TriPiEngineInfo base_info = make_base_info();
    TriPiKeyIdentity base_id  = make_base_id();
    TriPiReqOptions base_opts;
    CHK(make_base_opts(&base_opts) == 0, "T4: make_base_opts");

    int32_t prompt[96];
    fill_prompt_tokens(prompt, 96, 4000);
    uint8_t pay_alpha[512], pay_beta[512];
    fill_payload_pattern(pay_alpha, sizeof(pay_alpha), 41u, 64);
    fill_payload_pattern(pay_beta,  sizeof(pay_beta),  42u, 64);

    CHK(tripi_prefix_index_publish(idx, &base_info, &base_id, &base_opts, prompt, 64,
                                   pay_alpha, sizeof(pay_alpha), NULL) == TRIPI_PREFIX_INDEX_OK,
        "T4: publish tenant-alpha 64-token prefix");

    /* Baseline hits */
    TriPiPrefixLease lease;
    CHK(tripi_prefix_index_find_longest(idx, &base_info, &base_id, &base_opts, prompt, 96, &lease)
        == TRIPI_PREFIX_INDEX_HIT && lease.n_tokens == 64, "T4: baseline HIT");
    tripi_prefix_index_lease_release(idx, &lease);

    /* Downstream-only sampling/routing options MUST STILL HIT */
    TriPiReqOptions samp_opts;
    CHK(tripi_req_opts_clone(&base_opts, &samp_opts) == 0, "T4: clone base_opts");
    samp_opts.min_p             = 0.05f;
    samp_opts.presence_penalty  = 0.4f;
    samp_opts.frequency_penalty = 0.2f;
    samp_opts.logprobs          = true;
    samp_opts.top_logprobs      = 5;
    samp_opts.priority          = 50;
    samp_opts.spec_prefill_mode = TRIPI_SPEC_PREFILL_OFF;
    CHK(tripi_req_opts_set_request_id(&samp_opts, "req-different-123") == 0, "T4: set request_id");
    CHK(tripi_prefix_index_find_longest(idx, &base_info, &base_id, &samp_opts, prompt, 96, &lease)
        == TRIPI_PREFIX_INDEX_HIT && lease.n_tokens == 64,
        "T4: downstream sampling/routing changes still HIT");
    tripi_prefix_index_lease_release(idx, &lease);
    tripi_req_opts_destroy(&samp_opts);

    /* 1. Cross-tenant isolation */
    {
        TriPiKeyIdentity other_tenant = base_id;
        other_tenant.tenant_id = "tenant-beta";
        CHK(tripi_prefix_index_find_longest(idx, &base_info, &other_tenant, &base_opts,
                                            prompt, 96, &lease) == TRIPI_PREFIX_INDEX_MISS,
            "T4: cross-tenant lookup returns MISS");

        TriPiKeyIdentity empty_tenant = base_id;
        empty_tenant.tenant_id = "";
        CHK(tripi_prefix_index_find_longest(idx, &base_info, &empty_tenant, &base_opts,
                                            prompt, 96, &lease) == TRIPI_PREFIX_INDEX_MISS,
            "T4: empty-tenant lookup returns MISS");

        /* Publish identical tokens under tenant-beta with different payload -> isolated coexistence */
        CHK(tripi_prefix_index_publish(idx, &base_info, &other_tenant, &base_opts, prompt, 64,
                                       pay_beta, sizeof(pay_beta), NULL) == TRIPI_PREFIX_INDEX_OK,
            "T4: publish tenant-beta same tokens");

        uint8_t rd[512];
        size_t rlen = 0;
        CHK(tripi_prefix_index_find_longest(idx, &base_info, &base_id, &base_opts,
                                            prompt, 96, &lease) == TRIPI_PREFIX_INDEX_HIT &&
            tripi_prefix_index_lease_read_payload(&lease, rd, sizeof(rd), &rlen) == 0 &&
            memcmp(rd, pay_alpha, sizeof(pay_alpha)) == 0,
            "T4: tenant-alpha reads only alpha payload");
        tripi_prefix_index_lease_release(idx, &lease);

        CHK(tripi_prefix_index_find_longest(idx, &base_info, &other_tenant, &base_opts,
                                            prompt, 96, &lease) == TRIPI_PREFIX_INDEX_HIT &&
            tripi_prefix_index_lease_read_payload(&lease, rd, sizeof(rd), &rlen) == 0 &&
            memcmp(rd, pay_beta, sizeof(pay_beta)) == 0,
            "T4: tenant-beta reads only beta payload");
        tripi_prefix_index_lease_release(idx, &lease);
    }

    /* 2. Adapter digest, scale & removal isolation */
    {
        TriPiReqOptions ad_diff;
        tripi_req_opts_init_default(&ad_diff);
        CHK(tripi_req_opts_set_model_namespace(&ad_diff, "ns-prod-a") == 0 &&
            tripi_req_opts_set_renderer_digest(&ad_diff, "renderer-sha-v1") == 0 &&
            tripi_req_opts_add_adapter(&ad_diff, "lora-digest-bbb", 1.0f) == 0, "T4: build ad_diff");
        CHK(tripi_prefix_index_find_longest(idx, &base_info, &base_id, &ad_diff, prompt, 96, &lease)
            == TRIPI_PREFIX_INDEX_MISS, "T4: adapter digest change -> MISS");
        tripi_req_opts_destroy(&ad_diff);

        TriPiReqOptions ad_scale;
        tripi_req_opts_init_default(&ad_scale);
        CHK(tripi_req_opts_set_model_namespace(&ad_scale, "ns-prod-a") == 0 &&
            tripi_req_opts_set_renderer_digest(&ad_scale, "renderer-sha-v1") == 0 &&
            tripi_req_opts_add_adapter(&ad_scale, "lora-digest-aaa", 0.5f) == 0, "T4: build ad_scale");
        CHK(tripi_prefix_index_find_longest(idx, &base_info, &base_id, &ad_scale, prompt, 96, &lease)
            == TRIPI_PREFIX_INDEX_MISS, "T4: adapter scale change -> MISS");
        tripi_req_opts_destroy(&ad_scale);

        TriPiReqOptions ad_none;
        tripi_req_opts_init_default(&ad_none);
        CHK(tripi_req_opts_set_model_namespace(&ad_none, "ns-prod-a") == 0 &&
            tripi_req_opts_set_renderer_digest(&ad_none, "renderer-sha-v1") == 0, "T4: build ad_none");
        CHK(tripi_prefix_index_find_longest(idx, &base_info, &base_id, &ad_none, prompt, 96, &lease)
            == TRIPI_PREFIX_INDEX_MISS, "T4: adapter removal -> MISS");
        tripi_req_opts_destroy(&ad_none);
    }

    /* 3. KV layout/precision/window/sinks, tmax & backend geometry isolation */
    {
        TriPiEngineInfo m = base_info;
        m.kv_type = 0; /* F16 vs Q8_0 */
        CHK(tripi_prefix_index_find_longest(idx, &m, &base_id, &base_opts, prompt, 96, &lease)
            == TRIPI_PREFIX_INDEX_MISS, "T4: kv_type change -> MISS");

        m = base_info; m.kv_window = 2048;
        CHK(tripi_prefix_index_find_longest(idx, &m, &base_id, &base_opts, prompt, 96, &lease)
            == TRIPI_PREFIX_INDEX_MISS, "T4: kv_window change -> MISS");

        m = base_info; m.kv_sinks = 8;
        CHK(tripi_prefix_index_find_longest(idx, &m, &base_id, &base_opts, prompt, 96, &lease)
            == TRIPI_PREFIX_INDEX_MISS, "T4: kv_sinks change -> MISS");

        m = base_info; m.tmax = 16384;
        CHK(tripi_prefix_index_find_longest(idx, &m, &base_id, &base_opts, prompt, 96, &lease)
            == TRIPI_PREFIX_INDEX_MISS, "T4: tmax change -> MISS");

        m = base_info; m.nl = 36;
        CHK(tripi_prefix_index_find_longest(idx, &m, &base_id, &base_opts, prompt, 96, &lease)
            == TRIPI_PREFIX_INDEX_MISS, "T4: layer count geometry change -> MISS");

        m = base_info; m.has_recurrent = true;
        CHK(tripi_prefix_index_find_longest(idx, &m, &base_id, &base_opts, prompt, 96, &lease)
            == TRIPI_PREFIX_INDEX_MISS, "T4: recurrent flag change -> MISS");
    }

    /* 4. Model, tokenizer, template, renderer, namespace, conversation, thinking, recall & state flags */
    {
        TriPiEngineInfo m = base_info;
        m.model_fp[0] = '9';
        CHK(tripi_prefix_index_find_longest(idx, &m, &base_id, &base_opts, prompt, 96, &lease)
            == TRIPI_PREFIX_INDEX_MISS, "T4: model_fp change -> MISS");

        m = base_info; m.tok_fp[0] = '8';
        CHK(tripi_prefix_index_find_longest(idx, &m, &base_id, &base_opts, prompt, 96, &lease)
            == TRIPI_PREFIX_INDEX_MISS, "T4: tok_fp change -> MISS");

        TriPiKeyIdentity k = base_id; k.template_id = "chatml";
        CHK(tripi_prefix_index_find_longest(idx, &base_info, &k, &base_opts, prompt, 96, &lease)
            == TRIPI_PREFIX_INDEX_MISS, "T4: template_id change -> MISS");

        k = base_id; k.enable_thinking = true;
        CHK(tripi_prefix_index_find_longest(idx, &base_info, &k, &base_opts, prompt, 96, &lease)
            == TRIPI_PREFIX_INDEX_MISS, "T4: enable_thinking change -> MISS");

        k = base_id; k.conversation_id = "conv-002";
        CHK(tripi_prefix_index_find_longest(idx, &base_info, &k, &base_opts, prompt, 96, &lease)
            == TRIPI_PREFIX_INDEX_MISS, "T4: conversation_id change -> MISS");

        k = base_id; k.recall_digest = "recall-xyz";
        CHK(tripi_prefix_index_find_longest(idx, &base_info, &k, &base_opts, prompt, 96, &lease)
            == TRIPI_PREFIX_INDEX_MISS, "T4: recall_digest change -> MISS");

        TriPiReqOptions o;
        CHK(tripi_req_opts_clone(&base_opts, &o) == 0 &&
            tripi_req_opts_set_renderer_digest(&o, "renderer-sha-v2") == 0, "T4: renderer v2");
        CHK(tripi_prefix_index_find_longest(idx, &base_info, &base_id, &o, prompt, 96, &lease)
            == TRIPI_PREFIX_INDEX_MISS, "T4: renderer_digest change -> MISS");
        tripi_req_opts_destroy(&o);

        CHK(tripi_req_opts_clone(&base_opts, &o) == 0 &&
            tripi_req_opts_set_model_namespace(&o, "ns-prod-b") == 0, "T4: namespace b");
        CHK(tripi_prefix_index_find_longest(idx, &base_info, &base_id, &o, prompt, 96, &lease)
            == TRIPI_PREFIX_INDEX_MISS, "T4: model_namespace change -> MISS");
        tripi_req_opts_destroy(&o);

        CHK(tripi_req_opts_clone(&base_opts, &o) == 0, "T4: state flags");
        o.state_option_flags = TRIPI_STATE_OPT_EXACT_KV;
        CHK(tripi_prefix_index_find_longest(idx, &base_info, &base_id, &o, prompt, 96, &lease)
            == TRIPI_PREFIX_INDEX_MISS, "T4: state_option_flags change -> MISS");
        tripi_req_opts_destroy(&o);
    }

    /* 5. Tenant carried via opts->tenant_id (id == NULL) and stacked adapter order isolation */
    {
        TriPiReqOptions t_a, t_b, stack1, stack2;
        tripi_req_opts_init_default(&t_a);
        tripi_req_opts_init_default(&t_b);
        CHK(tripi_req_opts_set_tenant_id(&t_a, "opts-tenant-1") == 0 &&
            tripi_req_opts_set_tenant_id(&t_b, "opts-tenant-2") == 0, "T4: opts tenant init");
        CHK(tripi_prefix_index_publish(idx, &base_info, NULL, &t_a, prompt, 64,
                                       pay_alpha, sizeof(pay_alpha), NULL) == TRIPI_PREFIX_INDEX_OK,
            "T4: publish opts-tenant-1");
        CHK(tripi_prefix_index_find_longest(idx, &base_info, NULL, &t_b, prompt, 96, &lease)
            == TRIPI_PREFIX_INDEX_MISS, "T4: opts-tenant-2 cross-tenant lookup -> MISS");
        CHK(tripi_prefix_index_find_longest(idx, &base_info, NULL, &t_a, prompt, 96, &lease)
            == TRIPI_PREFIX_INDEX_HIT, "T4: opts-tenant-1 lookup -> HIT");
        tripi_prefix_index_lease_release(idx, &lease);
        tripi_req_opts_destroy(&t_a);
        tripi_req_opts_destroy(&t_b);

        tripi_req_opts_init_default(&stack1);
        tripi_req_opts_init_default(&stack2);
        CHK(tripi_req_opts_add_adapter(&stack1, "lora-1", 0.8f) == 0 &&
            tripi_req_opts_add_adapter(&stack1, "lora-2", 0.5f) == 0 &&
            tripi_req_opts_add_adapter(&stack2, "lora-2", 0.5f) == 0 &&
            tripi_req_opts_add_adapter(&stack2, "lora-1", 0.8f) == 0, "T4: stacked adapters");
        CHK(tripi_prefix_index_publish(idx, &base_info, &base_id, &stack1, prompt, 64,
                                       pay_alpha, sizeof(pay_alpha), NULL) == TRIPI_PREFIX_INDEX_OK,
            "T4: publish stacked adapters [1,2]");
        CHK(tripi_prefix_index_find_longest(idx, &base_info, &base_id, &stack2, prompt, 96, &lease)
            == TRIPI_PREFIX_INDEX_MISS, "T4: reversed adapter stack order [2,1] -> MISS");
        tripi_req_opts_destroy(&stack1);
        tripi_req_opts_destroy(&stack2);
    }

    tripi_req_opts_destroy(&base_opts);
    tripi_prefix_index_close(idx);
    rm_rf_dir(root);
}

/* ============================================================================
 * Test 5: Cross-Process (fork()) Byte & Entry Quota Eviction Respecting Leases
 * ============================================================================ */

static void test_cross_process_quota_lru_and_lease_protection(void) {
    char root[256];
    CHK(make_temp_dir(root) == 0, "T5: mkdtemp");

    const int32_t k_ntoks = 32;
    const size_t k_pay_sz = 1024u;
    const uint64_t k_entry_bytes = TRIPI_PREFIX_INDEX_HEADER_BYTES + (uint64_t)k_ntoks * 4ULL + k_pay_sz;

    TriPiPrefixIndexConfig cfg;
    tripi_prefix_index_config_default(&cfg);
    cfg.dir         = root;
    cfg.max_entries = 3u;
    cfg.max_bytes   = k_entry_bytes * 3ULL;

    TriPiPrefixIndex *idx = tripi_prefix_index_open(&cfg);
    CHK(idx != NULL, "T5: open");

    TriPiEngineInfo info = make_base_info();
    TriPiKeyIdentity id  = make_base_id();
    TriPiReqOptions opts;
    CHK(make_base_opts(&opts) == 0, "T5: make_base_opts");

    /* 6 disjoint prefixes E0..E5 of exact size k_entry_bytes */
    int32_t toks[6][32];
    uint8_t pays[6][1024];
    for (int i = 0; i < 6; i++) {
        fill_prompt_tokens(toks[i], k_ntoks, 50000 + i * 1000);
        fill_payload_pattern(pays[i], k_pay_sz, (uint32_t)(100 + i), k_ntoks);
    }

    /* Entry exceeding max_bytes rejected cleanly with ERR_TOO_LARGE */
    uint8_t huge[8192];
    memset(huge, 0x5A, sizeof(huge));
    CHK(tripi_prefix_index_publish(idx, &info, &id, &opts, toks[0], k_ntoks, huge, sizeof(huge), NULL)
        == TRIPI_PREFIX_INDEX_ERR_TOO_LARGE, "T5: oversized entry returns ERR_TOO_LARGE");

    /* Publish E0, E1, E2 */
    CHK(tripi_prefix_index_publish(idx, &info, &id, &opts, toks[0], k_ntoks, pays[0], k_pay_sz, NULL)
        == TRIPI_PREFIX_INDEX_OK, "T5: publish E0");
    CHK(tripi_prefix_index_publish(idx, &info, &id, &opts, toks[1], k_ntoks, pays[1], k_pay_sz, NULL)
        == TRIPI_PREFIX_INDEX_OK, "T5: publish E1");
    CHK(tripi_prefix_index_publish(idx, &info, &id, &opts, toks[2], k_ntoks, pays[2], k_pay_sz, NULL)
        == TRIPI_PREFIX_INDEX_OK, "T5: publish E2");

    /* Part A: Child process hits E0 (updating cross-process LRU mtime so E1 becomes oldest!) */
    int p_c2p[2], p_p2c[2];
    CHK(pipe(p_c2p) == 0 && pipe(p_p2c) == 0, "T5: create sync pipes");
    fflush(NULL);
    pid_t pid = fork();
    CHK(pid >= 0, "T5: fork child");
    if (pid == 0) {
        close(p_c2p[0]);
        close(p_p2c[1]);
        int cfail = 0;
        TriPiPrefixIndex *cidx = tripi_prefix_index_open(&cfg);
        if (!cidx) cfail = 1;
        TriPiPrefixLease cl;
        uint8_t rd[1024];
        size_t rlen = 0;

        /* Step 1: hit E0 to refresh its LRU across processes, then release */
        if (!cfail) {
            if (tripi_prefix_index_find_longest(cidx, &info, &id, &opts, toks[0], k_ntoks, &cl)
                != TRIPI_PREFIX_INDEX_HIT) {
                cfail = 1;
            } else {
                if (tripi_prefix_index_lease_read_payload(&cl, rd, sizeof(rd), &rlen) != 0 ||
                    memcmp(rd, pays[0], k_pay_sz) != 0) {
                    cfail = 1;
                }
                tripi_prefix_index_lease_release(cidx, &cl);
            }
        }
        if (pipe_write_byte(p_c2p[1], cfail ? 'F' : '1') != 0) cfail = 1;

        /* Step 2: wait for parent to publish E3 (evicting E1), then lease E2 (now oldest!) */
        uint8_t cmd = 0;
        if (!cfail && (pipe_read_byte(p_p2c[0], &cmd) != 0 || cmd != 'L')) cfail = 1;
        if (!cfail) {
            if (tripi_prefix_index_find_longest(cidx, &info, &id, &opts, toks[2], k_ntoks, &cl)
                != TRIPI_PREFIX_INDEX_HIT) {
                cfail = 1;
            }
        }
        if (pipe_write_byte(p_c2p[1], cfail ? 'F' : '2') != 0) cfail = 1;

        /* Step 3: hold E2 lease while parent publishes E4 + runs tight quota + tries E5 */
        if (!cfail && (pipe_read_byte(p_p2c[0], &cmd) != 0 || cmd != 'R')) cfail = 1;
        if (!cfail) {
            /* Verify BOTH lease fd AND path-based open still see intact E2! */
            struct stat est;
            if (stat(cl.ckpt_path, &est) != 0 || (uint64_t)est.st_size != k_entry_bytes) {
                cfail = 1;
            }
            if (tripi_prefix_index_lease_read_payload(&cl, rd, sizeof(rd), &rlen) != 0 ||
                memcmp(rd, pays[2], k_pay_sz) != 0) {
                cfail = 1;
            }
            tripi_prefix_index_lease_release(cidx, &cl);
        }
        tripi_prefix_index_close(cidx);
        tripi_req_opts_destroy(&opts);
        close(p_c2p[1]);
        close(p_p2c[0]);
        _exit(cfail ? 1 : 0);
    }

    close(p_c2p[1]);
    close(p_p2c[0]);

    uint8_t ack = 0;
    CHK(pipe_read_byte(p_c2p[0], &ack) == 0 && ack == '1', "T5: child refreshed E0 LRU");

    /* Parent publishes E3 -> E1 MUST be evicted (E0 was touched more recently by child!) */
    TriPiPrefixPublishResult r3;
    CHK(tripi_prefix_index_publish(idx, &info, &id, &opts, toks[3], k_ntoks, pays[3], k_pay_sz, &r3)
        == TRIPI_PREFIX_INDEX_OK, "T5: publish E3");
    CHK(r3.evicted_entries == 1u && r3.evicted_bytes == k_entry_bytes, "T5: evicted 1 entry");

    TriPiPrefixLease pl;
    CHK(tripi_prefix_index_find_longest(idx, &info, &id, &opts, toks[1], k_ntoks, &pl) ==
        TRIPI_PREFIX_INDEX_MISS, "T5: E1 (oldest) was evicted");
    CHK(tripi_prefix_index_find_longest(idx, &info, &id, &opts, toks[0], k_ntoks, &pl) ==
        TRIPI_PREFIX_INDEX_HIT, "T5: E0 (refreshed by child) survived");
    tripi_prefix_index_lease_release(idx, &pl);

    /* Now order is E2 (oldest), E3, E0 (just hit). Tell child to hold lease on E2! */
    CHK(pipe_write_byte(p_p2c[1], 'L') == 0, "T5: signal child to lease E2");
    CHK(pipe_read_byte(p_c2p[0], &ack) == 0 && ack == '2', "T5: child holds active lease on E2");

    /* Parent publishes E4 while child holds lease on E2 -> E2 MUST NOT be evicted! */
    TriPiPrefixPublishResult r4;
    CHK(tripi_prefix_index_publish(idx, &info, &id, &opts, toks[4], k_ntoks, pays[4], k_pay_sz, &r4)
        == TRIPI_PREFIX_INDEX_OK, "T5: publish E4 while E2 leased");
    CHK(r4.evicted_entries == 1u, "T5: evicted 1 unleased entry instead of leased E2");

    /* Confirm E2 is STILL present and readable */
    CHK(tripi_prefix_index_find_longest(idx, &info, &id, &opts, toks[2], k_ntoks, &pl) ==
        TRIPI_PREFIX_INDEX_HIT, "T5: leased E2 protected from publish eviction");
    tripi_prefix_index_lease_release(idx, &pl);

    /* Open a tight handle (max_entries = 1, max_bytes = k_entry_bytes) and enforce quota */
    TriPiPrefixIndexConfig tight_cfg = cfg;
    tight_cfg.max_entries = 1u;
    tight_cfg.max_bytes   = k_entry_bytes;
    TriPiPrefixIndex *tight = tripi_prefix_index_open(&tight_cfg);
    CHK(tight != NULL, "T5: open tight quota handle");

    uint32_t ev_n = 0;
    uint64_t ev_b = 0;
    CHK(tripi_prefix_index_enforce_quota(tight, &ev_n, &ev_b) == TRIPI_PREFIX_INDEX_OK,
        "T5: enforce_quota under tight cap");
    CHK(ev_n == 2u && ev_b == 2ULL * k_entry_bytes,
        "T5: enforce_quota evicted the 2 unleased entries, sparing leased E2");

    /* Publishing E5 into tight handle (max_entries=1) while child STILL leases E2 -> ERR_QUOTA_FULL! */
    CHK(tripi_prefix_index_publish(tight, &info, &id, &opts, toks[5], k_ntoks, pays[5], k_pay_sz, NULL)
        == TRIPI_PREFIX_INDEX_ERR_QUOTA_FULL,
        "T5: publish into full leased-only quota returns ERR_QUOTA_FULL");

    /* Deduplicated publish of E2 itself while child holds lease -> preserves leased file! */
    TriPiPrefixPublishResult r2_dup;
    CHK(tripi_prefix_index_publish(tight, &info, &id, &opts, toks[2], k_ntoks, pays[2], k_pay_sz, &r2_dup)
        == TRIPI_PREFIX_INDEX_OK && r2_dup.deduplicated,
        "T5: re-publish of actively leased E2 deduplicates cleanly without replacing inode");

    /* Release child lease & reap cleanly */
    CHK(pipe_write_byte(p_p2c[1], 'R') == 0, "T5: signal child to verify & release E2");
    close(p_c2p[0]);
    close(p_p2c[1]);
    CHK(wait_children_graceful(&pid, 1, 10000) == 0, "T5: child exited cleanly with 0");

    /* Now E2 is unleased -> publishing E5 into tight handle evicts E2 and succeeds! */
    TriPiPrefixPublishResult r5;
    CHK(tripi_prefix_index_publish(tight, &info, &id, &opts, toks[5], k_ntoks, pays[5], k_pay_sz, &r5)
        == TRIPI_PREFIX_INDEX_OK && r5.evicted_entries == 1u,
        "T5: after child release, E5 evicts E2 and publishes cleanly");

    TriPiPrefixIndexStats tst;
    CHK(tripi_prefix_index_stats(tight, &tst) == TRIPI_PREFIX_INDEX_OK &&
        tst.entries == 1u && tst.total_bytes == k_entry_bytes &&
        tst.quota_rejects >= 1u && tst.evict_blocked >= 1u && tst.dedup_publishes >= 1u,
        "T5: tight stats record exact quota, evict_blocked, and dedup counters");

    tripi_prefix_index_close(tight);
    tripi_prefix_index_close(idx);
    tripi_req_opts_destroy(&opts);
    rm_rf_dir(root);
}

/* ============================================================================
 * Test 6: Real Multi-Process (9 fork()ed Children) Concurrent Stress Test
 * ============================================================================ */

static void test_multiprocess_concurrent_race_stress(void) {
    char root[256];
    CHK(make_temp_dir(root) == 0, "T6: mkdtemp");

    const int32_t k_lens[4] = { 32, 64, 96, 128 };
    const size_t  k_pay_sz  = 2048u;
    const uint64_t k_max_entry = TRIPI_PREFIX_INDEX_HEADER_BYTES + 128ULL * 4ULL + k_pay_sz;

    TriPiPrefixIndexConfig cfg;
    tripi_prefix_index_config_default(&cfg);
    cfg.dir           = root;
    cfg.max_entries   = 5u; /* forces active eviction across 2 contexts x 4 lengths = 8 prefixes */
    cfg.max_bytes     = k_max_entry * 5ULL;
    cfg.disable_fsync = true; /* high-throughput concurrency stress; fsync path covered in T1-T5 */

    /* Pre-initialize directory before forking */
    TriPiPrefixIndex *init_idx = tripi_prefix_index_open(&cfg);
    CHK(init_idx != NULL, "T6: init open");
    tripi_prefix_index_close(init_idx);

    /* Prepare 2 tenant contexts with disjoint token prompts */
    TriPiEngineInfo info = make_base_info();
    TriPiKeyIdentity ids[2];
    ids[0] = make_base_id(); ids[0].tenant_id = "mp-tenant-0";
    ids[1] = make_base_id(); ids[1].tenant_id = "mp-tenant-1";
    TriPiReqOptions opts;
    CHK(make_base_opts(&opts) == 0, "T6: make_base_opts");

    int32_t prompts[2][160];
    fill_prompt_tokens(prompts[0], 160, 10000);
    fill_prompt_tokens(prompts[1], 160, 20000);

    /* 4 writers + 4 readers + 1 quota/recovery worker = 9 child processes */
    pid_t pids[9];
    memset(pids, 0, sizeof(pids));
    int n_spawned = 0;

    for (int w = 0; w < 4; w++) {
        fflush(NULL);
        pid_t p = fork();
        if (p == 0) {
            int cfail = 0;
            TriPiPrefixIndex *idx = tripi_prefix_index_open(&cfg);
            if (!idx) _exit(2);
            uint8_t pay[2048];
            for (int iter = 0; iter < 40 && !cfail; iter++) {
                int ctx = (w + iter) & 1;
                int32_t len = k_lens[(w + iter) & 3];
                fill_payload_pattern(pay, k_pay_sz, (uint32_t)(700 + ctx), len);
                int rc = tripi_prefix_index_publish(idx, &info, &ids[ctx], &opts,
                                                    prompts[ctx], len, pay, k_pay_sz, NULL);
                if (rc != TRIPI_PREFIX_INDEX_OK && rc != TRIPI_PREFIX_INDEX_ERR_QUOTA_FULL) {
                    fprintf(stderr, "[CHILD W%d] unexpected publish rc=%d\n", w, rc);
                    cfail = 1;
                }
            }
            tripi_prefix_index_close(idx);
            tripi_req_opts_destroy(&opts);
            _exit(cfail ? 1 : 0);
        }
        CHK(p > 0, "T6: fork writer");
        if (p > 0) pids[n_spawned++] = p;
    }

    for (int r = 0; r < 4; r++) {
        fflush(NULL);
        pid_t p = fork();
        if (p == 0) {
            int cfail = 0;
            TriPiPrefixIndex *idx = tripi_prefix_index_open(&cfg);
            if (!idx) _exit(2);
            uint8_t rd[2048];
            int32_t rtoks[128];
            for (int iter = 0; iter < 60 && !cfail; iter++) {
                int ctx = (r + iter) & 1;
                int32_t qlen = (iter % 3 == 0) ? 160 : ((iter % 3 == 1) ? 100 : 70);
                TriPiPrefixLease l;
                int rc = tripi_prefix_index_find_longest(idx, &info, &ids[ctx], &opts,
                                                         prompts[ctx], qlen, &l);
                if (rc < 0) {
                    fprintf(stderr, "[CHILD R%d] lookup error rc=%d\n", r, rc);
                    cfail = 1;
                    break;
                }
                if (rc == TRIPI_PREFIX_INDEX_HIT) {
                    if (l.n_tokens > qlen || l.payload_bytes != k_pay_sz) {
                        cfail = 1;
                    }
                    int32_t got_nt = 0;
                    if (!cfail && (tripi_prefix_index_lease_read_tokens(&l, rtoks, 128, &got_nt) != 0 ||
                                   got_nt != l.n_tokens ||
                                   memcmp(rtoks, prompts[ctx], (size_t)l.n_tokens * sizeof(int32_t)) != 0)) {
                        fprintf(stderr, "[CHILD R%d] token verification failed\n", r);
                        cfail = 1;
                    }
                    size_t got_pl = 0;
                    if (!cfail && (tripi_prefix_index_lease_read_payload(&l, rd, sizeof(rd), &got_pl) != 0 ||
                                   got_pl != k_pay_sz ||
                                   !verify_payload_pattern(rd, k_pay_sz, (uint32_t)(700 + ctx), l.n_tokens))) {
                        fprintf(stderr, "[CHILD R%d] payload verification failed\n", r);
                        cfail = 1;
                    }
                    /* Hold lease briefly while writers/evictor race underneath */
                    struct timespec nap = { 0, 500000L }; /* 0.5 ms */
                    nanosleep(&nap, NULL);

                    /* Verify path-based open STILL works while holding lease */
                    if (!cfail) {
                        struct stat pst;
                        if (stat(l.ckpt_path, &pst) != 0) {
                            fprintf(stderr, "[CHILD R%d] leased path vanished: %s\n", r, l.ckpt_path);
                            cfail = 1;
                        }
                    }
                    tripi_prefix_index_lease_release(idx, &l);
                }
            }
            tripi_prefix_index_close(idx);
            tripi_req_opts_destroy(&opts);
            _exit(cfail ? 1 : 0);
        }
        CHK(p > 0, "T6: fork reader");
        if (p > 0) pids[n_spawned++] = p;
    }

    /* 1 concurrent quota & recovery process */
    {
        fflush(NULL);
        pid_t p = fork();
        if (p == 0) {
            int cfail = 0;
            TriPiPrefixIndex *idx = tripi_prefix_index_open(&cfg);
            if (!idx) _exit(2);
            for (int iter = 0; iter < 50 && !cfail; iter++) {
                if (tripi_prefix_index_enforce_quota(idx, NULL, NULL) != TRIPI_PREFIX_INDEX_OK) {
                    cfail = 1;
                }
                if ((iter & 3) == 0 &&
                    tripi_prefix_index_recover(idx, NULL, NULL) != TRIPI_PREFIX_INDEX_OK) {
                    cfail = 1;
                }
                struct timespec nap = { 0, 500000L };
                nanosleep(&nap, NULL);
            }
            tripi_prefix_index_close(idx);
            tripi_req_opts_destroy(&opts);
            _exit(cfail ? 1 : 0);
        }
        CHK(p > 0, "T6: fork quota/recovery worker");
        if (p > 0) pids[n_spawned++] = p;
    }

    CHK(n_spawned == 9, "T6: spawned all 9 concurrent processes");
    CHK(wait_children_graceful(pids, n_spawned, 20000) == 0,
        "T6: all 9 concurrent processes succeeded with zero corrupt reads");

    /* Post-stress restart verification: zero orphans, zero corrupt files, quota honored */
    TriPiPrefixIndex *verify_idx = tripi_prefix_index_open(&cfg);
    CHK(verify_idx != NULL, "T6: post-stress open succeeds");
    uint32_t orphans = 0, corrupts = 0;
    CHK(tripi_prefix_index_recover(verify_idx, &orphans, &corrupts) == TRIPI_PREFIX_INDEX_OK,
        "T6: post-stress recover");
    CHK(orphans == 0u && corrupts == 0u, "T6: zero orphan or corrupt files left on disk");
    CHK(tripi_prefix_index_enforce_quota(verify_idx, NULL, NULL) == TRIPI_PREFIX_INDEX_OK,
        "T6: post-stress enforce_quota");

    TriPiPrefixIndexStats vst;
    CHK(tripi_prefix_index_stats(verify_idx, &vst) == TRIPI_PREFIX_INDEX_OK, "T6: post-stress stats");
    CHK(vst.entries <= cfg.max_entries && vst.total_bytes <= cfg.max_bytes,
        "T6: final directory strictly within entry & byte caps");
    CHK(vst.entries > 0u, "T6: valid published checkpoints persisted on disk");

    tripi_prefix_index_close(verify_idx);
    tripi_req_opts_destroy(&opts);
    rm_rf_dir(root);
}

/* ============================================================================
 * Test 7: Multi-Threaded (8 Pthreads) Shared & Separate Handle Stress (TSan)
 * ============================================================================ */

typedef struct {
    TriPiPrefixIndex      *shared_idx;
    TriPiPrefixIndexConfig cfg;
    TriPiEngineInfo        info;
    TriPiKeyIdentity       id;
    const TriPiReqOptions *opts;
    const int32_t         *prompt;
    int                    tid;
    bool                   own_handle;
    int                    errors;
    int                    hits;
} ThreadArg;

static void *tsan_worker_fn(void *arg) {
    ThreadArg *ta = (ThreadArg *)arg;
    TriPiPrefixIndex *idx = ta->own_handle ? tripi_prefix_index_open(&ta->cfg) : ta->shared_idx;
    if (!idx) {
        ta->errors++;
        return NULL;
    }

    const int32_t lens[3] = { 32, 64, 96 };
    const size_t pay_sz = 1024u;
    uint8_t wpay[1024], rpay[1024];
    int32_t rtoks[96];

    for (int iter = 0; iter < 35; iter++) {
        int32_t len = lens[(ta->tid + iter) % 3];
        if ((ta->tid + iter) % 3 == 0) {
            fill_payload_pattern(wpay, pay_sz, 900u, len);
            int rc = tripi_prefix_index_publish(idx, &ta->info, &ta->id, ta->opts,
                                                ta->prompt, len, wpay, pay_sz, NULL);
            if (rc != TRIPI_PREFIX_INDEX_OK && rc != TRIPI_PREFIX_INDEX_ERR_QUOTA_FULL) {
                ta->errors++;
            }
        } else if ((ta->tid + iter) % 7 == 0) {
            if (tripi_prefix_index_enforce_quota(idx, NULL, NULL) != TRIPI_PREFIX_INDEX_OK) {
                ta->errors++;
            }
            TriPiPrefixIndexStats st;
            if (tripi_prefix_index_stats(idx, &st) != TRIPI_PREFIX_INDEX_OK) {
                ta->errors++;
            }
        } else {
            TriPiPrefixLease l;
            int rc = tripi_prefix_index_find_longest(idx, &ta->info, &ta->id, ta->opts,
                                                     ta->prompt, 128, &l);
            if (rc < 0) {
                ta->errors++;
            } else if (rc == TRIPI_PREFIX_INDEX_HIT) {
                size_t gl = 0;
                int32_t gnt = 0;
                if (tripi_prefix_index_lease_read_tokens(&l, rtoks, 96, &gnt) != 0 ||
                    gnt != l.n_tokens ||
                    memcmp(rtoks, ta->prompt, (size_t)l.n_tokens * sizeof(int32_t)) != 0 ||
                    tripi_prefix_index_lease_read_payload(&l, rpay, sizeof(rpay), &gl) != 0 ||
                    gl != pay_sz ||
                    !verify_payload_pattern(rpay, pay_sz, 900u, l.n_tokens)) {
                    ta->errors++;
                } else {
                    ta->hits++;
                }
                tripi_prefix_index_lease_release(idx, &l);
            }
        }
    }

    if (ta->own_handle) {
        tripi_prefix_index_close(idx);
    }
    return NULL;
}

static void test_multithreaded_shared_handle_tsan_stress(void) {
    char root[256];
    CHK(make_temp_dir(root) == 0, "T7: mkdtemp");

    const uint64_t k_max_entry = TRIPI_PREFIX_INDEX_HEADER_BYTES + 96ULL * 4ULL + 1024ULL;
    TriPiPrefixIndexConfig cfg;
    tripi_prefix_index_config_default(&cfg);
    cfg.dir           = root;
    cfg.max_entries   = 2u; /* force contention between 3 lengths and active leases */
    cfg.max_bytes     = k_max_entry * 2ULL;
    cfg.disable_fsync = true;

    TriPiPrefixIndex *shared = tripi_prefix_index_open(&cfg);
    CHK(shared != NULL, "T7: open shared handle");

    TriPiEngineInfo info = make_base_info();
    TriPiKeyIdentity id  = make_base_id();
    TriPiReqOptions opts;
    CHK(make_base_opts(&opts) == 0, "T7: make_base_opts");

    int32_t prompt[128];
    fill_prompt_tokens(prompt, 128, 8000);

    pthread_t th[8];
    ThreadArg args[8];
    for (int i = 0; i < 8; i++) {
        memset(&args[i], 0, sizeof(args[i]));
        args[i].shared_idx = shared;
        args[i].cfg        = cfg;
        args[i].info       = info;
        args[i].id         = id;
        args[i].opts       = &opts;
        args[i].prompt     = prompt;
        args[i].tid        = i;
        args[i].own_handle = (i >= 6); /* 6 threads share one handle, 2 use independent handles */
        CHK(pthread_create(&th[i], NULL, tsan_worker_fn, &args[i]) == 0, "T7: pthread_create");
    }

    int total_errors = 0;
    int total_hits = 0;
    for (int i = 0; i < 8; i++) {
        pthread_join(th[i], NULL);
        total_errors += args[i].errors;
        total_hits   += args[i].hits;
    }
    CHK(total_errors == 0, "T7: zero errors across 8 concurrent threads");
    CHK(total_hits > 0, "T7: concurrent threads achieved verified hits");

    TriPiPrefixIndexStats st;
    CHK(tripi_prefix_index_stats(shared, &st) == TRIPI_PREFIX_INDEX_OK &&
        st.active_local_leases == 0u &&
        st.entries <= cfg.max_entries &&
        st.total_bytes <= cfg.max_bytes,
        "T7: zero leaked leases and quota invariants intact");

    tripi_req_opts_destroy(&opts);
    tripi_prefix_index_close(shared);
    rm_rf_dir(root);
}

/* ============================================================================
 * Test 8: Invalid Argument & Edge-Case Hardening
 * ============================================================================ */

static void test_invalid_args_and_edge_cases(void) {
    CHK(tripi_prefix_index_open(NULL) == NULL, "T8: open(NULL) returns NULL");
    TriPiPrefixIndexConfig bad_cfg;
    tripi_prefix_index_config_default(&bad_cfg);
    bad_cfg.dir = "";
    CHK(tripi_prefix_index_open(&bad_cfg) == NULL, "T8: open empty dir returns NULL");

    /* Regular file path cannot be opened as checkpoint directory */
    char root[256];
    CHK(make_temp_dir(root) == 0, "T8: mkdtemp");
    char reg_file[320];
    snprintf(reg_file, sizeof(reg_file), "%s/not_a_dir", root);
    uint8_t b = 1;
    CHK(write_entire_file(reg_file, &b, 1u) == 0, "T8: create regular file");
    bad_cfg.dir = reg_file;
    CHK(tripi_prefix_index_open(&bad_cfg) == NULL, "T8: open regular file as dir returns NULL");

    /* Valid dir for invalid API arg checks */
    char dir[320];
    snprintf(dir, sizeof(dir), "%s/valid_dir", root);
    TriPiPrefixIndexConfig cfg;
    tripi_prefix_index_config_default(&cfg);
    cfg.dir = dir;
    TriPiPrefixIndex *idx = tripi_prefix_index_open(&cfg);
    CHK(idx != NULL, "T8: open valid dir");

    TriPiEngineInfo info = make_base_info();
    int32_t tok[4] = { 1, 2, 3, 4 };
    uint8_t pay[16] = { 0 };
    TriPiPrefixLease lease;

    CHK(tripi_prefix_index_publish(idx, &info, NULL, NULL, tok, 0, pay, sizeof(pay), NULL) ==
        TRIPI_PREFIX_INDEX_ERR_INVALID, "T8: publish n_tokens=0 rejected");
    CHK(tripi_prefix_index_publish(idx, &info, NULL, NULL, tok, 4, pay, 0, NULL) ==
        TRIPI_PREFIX_INDEX_ERR_INVALID, "T8: publish payload_bytes=0 rejected");
    CHK(tripi_prefix_index_publish(NULL, &info, NULL, NULL, tok, 4, pay, sizeof(pay), NULL) ==
        TRIPI_PREFIX_INDEX_ERR_INVALID, "T8: publish NULL idx rejected");
    CHK(tripi_prefix_index_find_longest(NULL, &info, NULL, NULL, tok, 4, &lease) ==
        TRIPI_PREFIX_INDEX_ERR_INVALID, "T8: find NULL idx rejected");
    CHK(tripi_prefix_index_find_longest(idx, &info, NULL, NULL, NULL, 0, &lease) ==
        TRIPI_PREFIX_INDEX_MISS, "T8: find empty tokens returns MISS");
    CHK(tripi_prefix_index_lease_read_payload(&lease, pay, sizeof(pay), NULL) ==
        TRIPI_PREFIX_INDEX_ERR_INVALID, "T8: read_payload on invalid lease rejected");
    CHK(tripi_prefix_index_lease_read_tokens(&lease, tok, 4, NULL) ==
        TRIPI_PREFIX_INDEX_ERR_INVALID, "T8: read_tokens on invalid lease rejected");

    /* NULL id and NULL opts work cleanly (default identity/options) */
    CHK(tripi_prefix_index_publish(idx, &info, NULL, NULL, tok, 4, pay, sizeof(pay), NULL) ==
        TRIPI_PREFIX_INDEX_OK, "T8: publish with NULL id/opts succeeds");
    CHK(tripi_prefix_index_find_longest(idx, &info, NULL, NULL, tok, 4, &lease) ==
        TRIPI_PREFIX_INDEX_HIT && lease.n_tokens == 4, "T8: find with NULL id/opts hits");

    /* Too-small caller buffer returns ERR_TOO_LARGE */
    size_t need_len = 0;
    CHK(tripi_prefix_index_lease_read_payload(&lease, pay, 4u, &need_len) ==
        TRIPI_PREFIX_INDEX_ERR_TOO_LARGE && need_len == 16u,
        "T8: small payload dst buffer returns ERR_TOO_LARGE with needed size");
    int32_t need_toks = 0;
    CHK(tripi_prefix_index_lease_read_tokens(&lease, tok, 2, &need_toks) ==
        TRIPI_PREFIX_INDEX_ERR_TOO_LARGE && need_toks == 4,
        "T8: small tokens dst buffer returns ERR_TOO_LARGE with needed count");

    /* Release safe even after index closed (idx == NULL) */
    tripi_prefix_index_close(idx);
    tripi_prefix_index_lease_release(NULL, &lease);
    CHK(!lease.valid && lease.fd < 0, "T8: lease_release(NULL, &lease) succeeds cleanly");
    tripi_prefix_index_close(NULL);

    rm_rf_dir(root);
}

/* ============================================================================
 * Test 9: Independent Byte-Quota Multi-Eviction & Non-Destructive Feasibility
 * ============================================================================ */

static void test_byte_cap_only_and_feasibility_preservation(void) {
    char root[256];
    CHK(make_temp_dir(root) == 0, "T9: mkdtemp");

    /* Small entry = 384 hdr + 32*4 toks + 988 payload = 1500 bytes exactly;
     * Big = 2388 payload (2900B total); Tight = 3288 payload (3800B total: 1500+3800=5300 > 5000). */
    const int32_t k_nt = 32;

    TriPiPrefixIndexConfig cfg;
    tripi_prefix_index_config_default(&cfg);
    cfg.dir         = root;
    cfg.max_entries = 100u;   /* entry cap never hit */
    cfg.max_bytes   = 5000ULL;/* strict byte cap only */

    TriPiPrefixIndex *idx = tripi_prefix_index_open(&cfg);
    CHK(idx != NULL, "T9: open");

    TriPiEngineInfo info = make_base_info();
    TriPiKeyIdentity id  = make_base_id();
    int32_t toks[5][32];
    for (int i = 0; i < 5; i++) fill_prompt_tokens(toks[i], k_nt, 70000 + i * 500);

    uint8_t small_pay[988], big_pay[2388], tight_pay[3288];
    fill_payload_pattern(small_pay, sizeof(small_pay), 91u, k_nt);
    fill_payload_pattern(big_pay,   sizeof(big_pay),   92u, k_nt);
    fill_payload_pattern(tight_pay, sizeof(tight_pay), 93u, k_nt);

    /* Publish 3 x 1500B = 4500B <= 5000B */
    CHK(tripi_prefix_index_publish(idx, &info, &id, NULL, toks[0], k_nt, small_pay, sizeof(small_pay), NULL)
        == TRIPI_PREFIX_INDEX_OK, "T9: publish S0 (1500B)");
    CHK(tripi_prefix_index_publish(idx, &info, &id, NULL, toks[1], k_nt, small_pay, sizeof(small_pay), NULL)
        == TRIPI_PREFIX_INDEX_OK, "T9: publish S1 (1500B)");
    CHK(tripi_prefix_index_publish(idx, &info, &id, NULL, toks[2], k_nt, small_pay, sizeof(small_pay), NULL)
        == TRIPI_PREFIX_INDEX_OK, "T9: publish S2 (1500B)");

    /* Lease S0 (oldest, 1500B), then publish BIG (2900B):
     * Must skip S0 and evict BOTH S1 + S2 (2 entries = 3000B) so 1500 + 2900 = 4400B <= 5000B! */
    TriPiPrefixLease lease_s0;
    CHK(tripi_prefix_index_find_longest(idx, &info, &id, NULL, toks[0], k_nt, &lease_s0) ==
        TRIPI_PREFIX_INDEX_HIT, "T9: lease S0");

    TriPiPrefixPublishResult rbig;
    CHK(tripi_prefix_index_publish(idx, &info, &id, NULL, toks[3], k_nt, big_pay, sizeof(big_pay), &rbig)
        == TRIPI_PREFIX_INDEX_OK, "T9: publish BIG (2900B) under byte cap");
    CHK(rbig.evicted_entries == 2u && rbig.evicted_bytes == 3000ULL,
        "T9: byte cap evicted both unleased S1 and S2 while sparing leased S0");

    /* Now S0 (1500B, leased) + BIG (2900B, unleased) = 4400B.
     * Try publishing TIGHT (3800B): 1500 + 3800 = 5300 > 5000 -> impossible while S0 leased!
     * Feasibility check MUST reject with ERR_QUOTA_FULL WITHOUT needlessly evicting BIG! */
    CHK(tripi_prefix_index_publish(idx, &info, &id, NULL, toks[4], k_nt, tight_pay, sizeof(tight_pay), NULL)
        == TRIPI_PREFIX_INDEX_ERR_QUOTA_FULL, "T9: infeasible publish rejected with ERR_QUOTA_FULL");

    TriPiPrefixLease lease_big;
    CHK(tripi_prefix_index_find_longest(idx, &info, &id, NULL, toks[3], k_nt, &lease_big) ==
        TRIPI_PREFIX_INDEX_HIT, "T9: unleased BIG was preserved when TIGHT was infeasible");
    tripi_prefix_index_lease_release(idx, &lease_big);
    tripi_prefix_index_lease_release(idx, &lease_s0);

    tripi_prefix_index_close(idx);
    rm_rf_dir(root);
}

/* ============================================================================
 * Test 10: Multi-Chunk Streaming (>4096 Tokens & >64 KiB Payload) Verification
 * ============================================================================ */

static void test_multichunk_large_tokens_and_payload(void) {
    char root[256];
    CHK(make_temp_dir(root) == 0, "T10: mkdtemp");

    const int32_t k_ntoks  = 5000;    /* > PIDX_TOKEN_CHUNK_COUNT (4096) */
    const size_t  k_pay_sz = 150000u; /* > 2 * PIDX_VERIFY_BUF_BYTES (65536) */

    int32_t *prompt = (int32_t *)malloc((size_t)(k_ntoks + 64) * sizeof(int32_t));
    int32_t *rtoks  = (int32_t *)malloc((size_t)k_ntoks * sizeof(int32_t));
    uint8_t *wpay   = (uint8_t *)malloc(k_pay_sz);
    uint8_t *rpay   = (uint8_t *)malloc(k_pay_sz);
    CHK(prompt && rtoks && wpay && rpay, "T10: alloc large buffers");

    fill_prompt_tokens(prompt, k_ntoks + 64, 90000);
    fill_payload_pattern(wpay, k_pay_sz, 1010u, k_ntoks);

    TriPiPrefixIndexConfig cfg;
    tripi_prefix_index_config_default(&cfg);
    cfg.dir = root;
    TriPiPrefixIndex *idx = tripi_prefix_index_open(&cfg);
    CHK(idx != NULL, "T10: open");

    TriPiEngineInfo info = make_base_info();
    TriPiKeyIdentity id  = make_base_id();
    TriPiPrefixPublishResult pres;
    CHK(tripi_prefix_index_publish(idx, &info, &id, NULL, prompt, k_ntoks, wpay, k_pay_sz, &pres)
        == TRIPI_PREFIX_INDEX_OK, "T10: publish 5000 tokens + 150 KiB payload");

    /* Restart handle */
    tripi_prefix_index_close(idx);
    idx = tripi_prefix_index_open(&cfg);
    CHK(idx != NULL, "T10: reopen");

    TriPiPrefixLease lease;
    CHK(tripi_prefix_index_find_longest(idx, &info, &id, NULL, prompt, k_ntoks + 64, &lease)
        == TRIPI_PREFIX_INDEX_HIT && lease.n_tokens == k_ntoks,
        "T10: multi-chunk 5000-token prefix HIT");

    int32_t got_nt = 0;
    size_t got_pl = 0;
    CHK(tripi_prefix_index_lease_read_tokens(&lease, rtoks, k_ntoks, &got_nt) == 0 &&
        got_nt == k_ntoks && memcmp(rtoks, prompt, (size_t)k_ntoks * sizeof(int32_t)) == 0,
        "T10: multi-chunk read_tokens exact");
    CHK(tripi_prefix_index_lease_read_payload(&lease, rpay, k_pay_sz, &got_pl) == 0 &&
        got_pl == k_pay_sz && memcmp(rpay, wpay, k_pay_sz) == 0,
        "T10: multi-chunk read_payload exact");
    tripi_prefix_index_lease_release(idx, &lease);

    /* Corrupt 1 bit in token index 4500 (2nd streaming token chunk!) -> MISS */
    uint8_t *raw = NULL;
    size_t raw_len = 0;
    CHK(read_entire_file(pres.ckpt_path, &raw, &raw_len) == 0, "T10: read file");
    raw[TRIPI_PREFIX_INDEX_HEADER_BYTES + 4500u * 4u] ^= 0x04u;
    CHK(write_entire_file(pres.ckpt_path, raw, raw_len) == 0, "T10: corrupt token[4500]");
    CHK(tripi_prefix_index_find_longest(idx, &info, &id, NULL, prompt, k_ntoks + 64, &lease)
        == TRIPI_PREFIX_INDEX_MISS, "T10: corrupted 2nd-chunk token rejected cleanly as MISS");

    /* Restore token[4500], corrupt 1 bit at payload offset 140000 (3rd streaming payload chunk!) -> MISS */
    raw[TRIPI_PREFIX_INDEX_HEADER_BYTES + 4500u * 4u] ^= 0x04u;
    raw[TRIPI_PREFIX_INDEX_HEADER_BYTES + (size_t)k_ntoks * 4u + 140000u] ^= 0x10u;
    CHK(write_entire_file(pres.ckpt_path, raw, raw_len) == 0, "T10: corrupt payload[140000]");
    CHK(tripi_prefix_index_find_longest(idx, &info, &id, NULL, prompt, k_ntoks + 64, &lease)
        == TRIPI_PREFIX_INDEX_MISS, "T10: corrupted 3rd-chunk payload rejected cleanly as MISS");

    free(raw);
    free(prompt);
    free(rtoks);
    free(wpay);
    free(rpay);
    tripi_prefix_index_close(idx);
    rm_rf_dir(root);
}

int main(void) {
    /* Run all fork() multi-process tests BEFORE spawning any pthreads (TSan + LSan clean) */
    test_cold_publish_restart_longest_prefix();
    test_exact_token_verification_and_hash_collision();
    test_corrupt_truncated_and_orphan_recovery();
    test_context_boundary_isolation();
    test_cross_process_quota_lru_and_lease_protection();
    test_multiprocess_concurrent_race_stress();
    test_invalid_args_and_edge_cases();
    test_byte_cap_only_and_feasibility_preservation();
    test_multichunk_large_tokens_and_payload();
    /* Spawn pthreads last */
    test_multithreaded_shared_handle_tsan_stress();

    printf("test_prefix_index_unit: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
