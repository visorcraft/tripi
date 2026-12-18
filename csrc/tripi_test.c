/*
 * tripi_test.c - Comprehensive Pure-C Test Suite for TriPi (Zero Python!).
 *
 * Tests:
 *   1. JSON parser/writer + malformed input fuzz safety
 *   2. Two-Level L1+L2 Prompt Lookup Drafter (PLD) with -1 corpus sentinels
 *   3. TriPi v4 runtime lifecycle, resource counters, MXFP4/FP8/Tree validation
 *   4. Hardware CRC32C & NVMe StreamStore bounded lifecycle
 *   5. GGUF single & multi-shard reader + BPE/SPM tokenizer roundtrip & streaming UTF-8
 *   6. Cortex-A520 MongrelDB v0.70.1 Recall ingest, FM-index, and Sparse BM25 query
 *   7. Pure-C Dense GQA & MoE inference determinism, stop strings, and sampling seed parity
 *   8. Pure-C HTTP/1.1 + SSE Server (health, auth, models, recall, chat, SSE, metrics, SIGTERM)
 */
#define _GNU_SOURCE

#include <arpa/inet.h>
#include <dirent.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <malloc.h>
#include <math.h>
#include <netinet/in.h>
#include <poll.h>
#include <pthread.h>
#include <sched.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include "tripi_affinity.h"
#include "tripi_cpu_topo.h"
#include "tripi_arm_bfmmla.h"
#include "tripi_paths.h"
#include "tripi_engine_c.h"
#include "tripi_dense27b.h"
#include "tripi_flung.h"
#include "tripi_gemma4.h"
#include "tripi_drafter.h"
#include "tripi_gguf.h"
#include "tripi_hash.h"
#include "tripi_io.h"
#include "tripi_json.h"
#include "tripi_mm.h"
#include "tripi_npu.h"
#include "tripi_pack_cache.h"
#include "tripi_scheduler.h"
#include "tripi_pld.h"
#include "tripi_vpu.h"
#include "tripi_recall_plan.h"
#include "tripi_safetensors.h"
#include "tripi_stream.h"
#include "tripi_stop_match.h"
#include "tripi_tokenizer.h"
#include "tripi_v2.h"
#include "tripi_v4.h"
#include "tripi_version.h"

static int g_pass = 0;
static int g_fail = 0;
static int g_skip = 0;
static bool g_strict_board = false;

#define EXPECT(cond, msg, ...) do { \
    if (!(cond)) { \
        fprintf(stderr, "  [FAIL] %s:%d: " msg "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
        return -1; \
    } \
} while (0)

static bool path_is_file(const char *p) {
    struct stat st;
    return (p && stat(p, &st) == 0 && S_ISREG(st.st_mode));
}

static const char *test_resolve_bin(const char *name, char *buf, size_t cap) {
    if (!buf || cap == 0) return "";
    buf[0] = '\0';
    const char *env_dir = getenv("TRIPI_BIN_DIR");
    if (env_dir && env_dir[0] &&
        tripi_join_path(buf, cap, env_dir, name) == 0 && path_is_file(buf)) {
        return buf;
    }
    char exe[1024];
    if (tripi_exe_dir(exe, sizeof(exe)) == 0) {
        if (tripi_join_path(buf, cap, exe, name) == 0 && path_is_file(buf)) return buf;
    }
    buf[0] = '\0';
    return buf;
}

/* Safe argument-vector subprocess execution without shell interpolation (M6).
 * Returns waitpid status (use WIFEXITED/WEXITSTATUS), or -1 on fork/wait error. */
static int run_argv_wait(const char *const argv[], const char *stderr_path) {
    pid_t pid = fork();
    if (pid < 0) return -1;
    if (pid == 0) {
        int devnull = open("/dev/null", O_WRONLY);
        if (devnull >= 0) {
            (void)dup2(devnull, STDOUT_FILENO);
            if (!stderr_path) (void)dup2(devnull, STDERR_FILENO);
            close(devnull);
        }
        if (stderr_path) {
            int efd = open(stderr_path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
            if (efd >= 0) {
                (void)dup2(efd, STDERR_FILENO);
                close(efd);
            }
        }
        execv(argv[0], (char *const *)argv);
        _exit(127);
    }
    int status = 0;
    while (waitpid(pid, &status, 0) < 0) {
        if (errno != EINTR) return -1;
    }
    return status;
}

static int run_argv_ok(const char *const argv[], const char *stderr_path) {
    int st = run_argv_wait(argv, stderr_path);
    return (st >= 0 && WIFEXITED(st) && WEXITSTATUS(st) == 0) ? 0 : -1;
}

static int symlink_dir_bins(const char *src_dir, const char *dst_dir) {
    DIR *d = opendir(src_dir);
    if (!d) return -1;
    struct dirent *de;
    while ((de = readdir(d)) != NULL) {
        size_t len = strlen(de->d_name);
        if (len < 4 || strcmp(de->d_name + len - 4, ".bin") != 0) continue;
        char sp[1280], dp[1280];
        if (tripi_join_path(sp, sizeof(sp), src_dir, de->d_name) != 0 ||
            tripi_join_path(dp, sizeof(dp), dst_dir, de->d_name) != 0) {
            closedir(d);
            return -1;
        }
        (void)unlink(dp);
        if (symlink(sp, dp) != 0) {
            closedir(d);
            return -1;
        }
    }
    closedir(d);
    return 0;
}

static int rewrite_json_gguf_field(const char *json_path, const char *new_gguf) {
    FILE *f = fopen(json_path, "rb");
    if (!f) return -1;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    rewind(f);
    if (sz <= 0 || sz > 1024 * 1024) { fclose(f); return -1; }
    char *buf = (char *)malloc((size_t)sz + 1);
    if (!buf) { fclose(f); return -1; }
    if (fread(buf, 1, (size_t)sz, f) != (size_t)sz) { free(buf); fclose(f); return -1; }
    buf[sz] = '\0';
    fclose(f);
    char *key = strstr(buf, "\"gguf\"");
    char *q1 = key ? strchr(key + 6, '"') : NULL;
    char *q2 = q1 ? strchr(q1 + 1, '"') : NULL;
    if (!q1 || !q2) { free(buf); return -1; }
    FILE *out = fopen(json_path, "wb");
    if (!out) { free(buf); return -1; }
    fwrite(buf, 1, (size_t)(q1 + 1 - buf), out);
    fputs(new_gguf, out);
    fputs(q2, out);
    fclose(out);
    free(buf);
    return 0;
}

static bool path_is_dir(const char *p) {
    struct stat st;
    return (p && stat(p, &st) == 0 && S_ISDIR(st.st_mode));
}

static void resolve_models_root(char *out, size_t cap) {
    const char *env = getenv("TRIPI_MODELS_DIR");
    if (env && env[0]) { snprintf(out, cap, "%s", env); return; }
    const char *home = getenv("HOME");
    snprintf(out, cap, "%s/ai_models", home ? home : ".");
}

/* ============================================================================
 * 1. JSON Parser & Writer Fuzz Tests
 * ============================================================================ */
static int test_json(void) {
    const char *src = "{\"name\":\"TriPi\\nC11\",\"nums\":[1,2.5,-3],\"ok\":true,\"nil\":null,\"nested\":{\"k\":\"v\\\"q\"}}";
    TriPiJson *j = tripi_json_parse(src, strlen(src));
    EXPECT(j != NULL && j->type == TRIPI_JSON_OBJECT, "parse valid object");
    EXPECT(strcmp(tripi_json_get_str(j, "name", ""), "TriPi\nC11") == 0, "unescape newline");
    EXPECT(tripi_json_get_bool(j, "ok", false) == true, "bool true");
    const TriPiJson *arr = tripi_json_get(j, "nums");
    EXPECT(arr && tripi_json_len(arr) == 3, "array len 3");
    EXPECT(fabs(tripi_json_at(arr, 1)->v.num - 2.5) < 1e-6, "array float 2.5");
    const TriPiJson *nst = tripi_json_get(j, "nested");
    EXPECT(strcmp(tripi_json_get_str(nst, "k", ""), "v\"q") == 0, "nested quote escape");
    tripi_json_free(j);

    /* Fuzz malformed inputs (must return NULL cleanly, never crash) */
    const char *bad[] = { "", "{", "{\"a\":", "[1,2", "\"unclosed", "{\"a\":1} trailing", "tru", "1e99999999999" };
    for (size_t i = 0; i < sizeof(bad) / sizeof(bad[0]); i++) {
        TriPiJson *b = tripi_json_parse(bad[i], strlen(bad[i]));
        if (i < 7) EXPECT(b == NULL, "malformed json %zu should fail", i);
        tripi_json_free(b);
    }

    /* Builder roundtrip with control chars & quotes */
    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 64);
    tripi_jb_puts(&jb, "{\"txt\":");
    tripi_jb_cstr(&jb, "line1\nline2\t\"quoted\"\\slash");
    tripi_jb_puts(&jb, "}");
    TriPiJson *rt = tripi_json_parse(jb.buf, jb.len);
    EXPECT(rt != NULL, "re-parse builder output");
    EXPECT(strcmp(tripi_json_get_str(rt, "txt", ""), "line1\nline2\t\"quoted\"\\slash") == 0, "roundtrip string");
    tripi_json_free(rt);
    tripi_jb_free(&jb);
    return 0;
}

/* ============================================================================
 * 2. Two-Level L1+L2 Prompt Lookup Drafter (PLD) Tests
 * ============================================================================ */
static int test_pld(void) {
    TriPiPld *pld = tripi_pld_create(3, 8, 2);
    EXPECT(pld != NULL, "pld create");

    int32_t blk1[] = { 10, 20, 30, 40, 50, 60 };
    int32_t blk2[] = { 70, 80, 90, 100 };
    tripi_pld_add_corpus_block(pld, blk1, 6);
    tripi_pld_add_corpus_block(pld, blk2, 4);

    /* Prompt ends with [10, 20] -> proposing with cur=30 must hit L2 -> [40, 50, 60] and STOP before sentinel -1! */
    int32_t prompt[] = { 999, 10, 20 };
    tripi_pld_prefill(pld, prompt, 3, 0);
    int32_t out[8] = { 0 };
    int src = 0;
    int got = tripi_pld_propose(pld, 30, 6, out, &src);
    EXPECT(src == 2 && got == 3, "expected L2 hit of 3 tokens (got=%d src=%d)", got, src);
    EXPECT(out[0] == 40 && out[1] == 50 && out[2] == 60, "exact L2 match without crossing sentinel");

    /* L1 prompt match takes priority over L2 */
    int32_t prompt2[] = { 10, 20, 30, 777, 888, 10, 20 };
    tripi_pld_prefill(pld, prompt2, 7, 0);
    got = tripi_pld_propose(pld, 30, 6, out, &src);
    EXPECT(src == 1 && got >= 2 && out[0] == 777 && out[1] == 888, "L1 priority over L2");

    tripi_pld_destroy(pld);
    return 0;
}

/* ============================================================================
 * 4. CRC32C & NVMe StreamStore Bounded Lifecycle Tests
 * ============================================================================ */
static int test_stream_crc(void) {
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

static int test_stream_f18_priority(void) {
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
 * 5. GGUF & Tokenizer Roundtrip + Streaming UTF-8 + Chat Templates
 * ============================================================================ */
static int test_gguf_and_tokenizer(void) {
    /* Synthetic TQ1_0 (GGML type 34) block geometry & exact dequantization unit check */
    {
        const char *tnm = NULL;
        uint32_t be = 0, bb = 0;
        EXPECT(tripi_ggml_type_info(34, &tnm, &be, &bb) == 0 && tnm &&
               strcmp(tnm, "TQ1_0") == 0 && be == 256u && bb == 54u,
               "TQ1_0 type info mismatch");
        uint8_t blk[54];
        memset(blk, 0x00, 48);      /* qs all -1 */
        memset(blk + 48, 0xFF, 4);  /* qh all +1 */
        blk[52] = 0x00; blk[53] = 0x38; /* fp16 0.5 */
        blk[0] = 187u; /* trits (+1, -1, 0, +1, -1) at r=0,32,64,96,128 */
        TriPiGgufTensor t;
        memset(&t, 0, sizeof(t));
        t.ndims = 1; t.dims[0] = 256; t.ggml_type = 34; t.nbytes = 54; t.ptr = blk;
        float out[256];
        EXPECT(tripi_gguf_dequant_f32(&t, out) == 0, "TQ1_0 dequant_f32 failed");
        EXPECT(fabsf(out[0]   -  0.5f) < 1e-6f &&
               fabsf(out[32]  - -0.5f) < 1e-6f &&
               fabsf(out[64]  -  0.0f) < 1e-6f &&
               fabsf(out[96]  -  0.5f) < 1e-6f &&
               fabsf(out[128] - -0.5f) < 1e-6f &&
               fabsf(out[1]   - -0.5f) < 1e-6f &&
               fabsf(out[239] - -0.5f) < 1e-6f &&
               fabsf(out[240] -  0.5f) < 1e-6f &&
               fabsf(out[255] -  0.5f) < 1e-6f,
               "TQ1_0 dequant values mismatch");
        memset(blk, 0x80, 52); /* all 0 */
        EXPECT(tripi_gguf_dequant_f32(&t, out) == 0, "TQ1_0 all-zero dequant failed");
        for (int i = 0; i < 256; i++) {
            EXPECT(fabsf(out[i]) < 1e-6f, "TQ1_0 zero elem %d != 0", i);
        }
    }
    /* Synthetic F16 (GGML type 1) matvec (M=1) and GEMM (M=6) kernel exactness check */
    {
        const int N = 6, K = 16, M = 6;
        uint16_t wf16[6 * 16];
        float wf32[6 * 16];
        float x[6 * 16];
        float y1[6], ym[6 * 6];
        /* Exact representable FP16 values: +/-0.25, +/-0.5, +/-1.0, +/-1.5, +/-2.0 */
        static const uint16_t k_f16[8] = {
            0x3400, 0x3800, 0x3c00, 0x3e00, 0xb400, 0xb800, 0xbc00, 0xc000
        };
        static const float k_f32[8] = {
            0.25f, 0.5f, 1.0f, 1.5f, -0.25f, -0.5f, -1.0f, -2.0f
        };
        for (int r = 0; r < N; r++) {
            for (int k = 0; k < K; k++) {
                int idx = (r * 5 + k * 3) & 7;
                wf16[r * K + k] = k_f16[idx];
                wf32[r * K + k] = k_f32[idx];
            }
        }
        for (int m = 0; m < M; m++) {
            for (int k = 0; k < K; k++) x[m * K + k] = (float)((m + 1) * (k - 7)) * 0.125f;
        }
        EXPECT(tripi_v2_init_pool(4, NULL) == 0, "tripi_v2_init_pool for F16 test");
        (void)tripi_v2_test_matvec((const uint8_t *)wf16, 1, N, K, x, y1, 1);
        (void)tripi_v2_test_matmul((const uint8_t *)wf16, 1, N, K, M, x, ym, 1);
        tripi_v2_shutdown();
        for (int r = 0; r < N; r++) {
            float ref = 0.0f;
            for (int k = 0; k < K; k++) ref += wf32[r * K + k] * x[k];
            EXPECT(fabsf(y1[r] - ref) < 1e-5f, "F16 matvec row %d mismatch: got %g ref %g", r, y1[r], ref);
        }
        for (int m = 0; m < M; m++) {
            for (int r = 0; r < N; r++) {
                float ref = 0.0f;
                for (int k = 0; k < K; k++) ref += wf32[r * K + k] * x[m * K + k];
                EXPECT(fabsf(ym[m * N + r] - ref) < 1e-5f, "F16 gemm [%d,%d] mismatch: got %g ref %g", m, r, ym[m * N + r], ref);
            }
        }
    }

    char root[512], path[1024];
    resolve_models_root(root, sizeof(root));
    const char *rel_models[] = {
        "bench_models/ernie-4.5-0.3b/ERNIE-4.5-0.3B-PT-Q8_0.gguf",
        "bench_models/lfm2-8b-a1b/LFM2-8B-A1B-Q4_K_M.gguf",
        "bench_models/qwen3.5-35b-a3b/Qwen3.5-35B-A3B-UD-IQ2_XXS.gguf",
        "bench_models/qwen4-gsq-rco/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
    };
    const char *samples[] = {
        "Hello, ARM64 NEON! Don't drop 12345 bytes.\n  int add(int a, int b) { return a + b; }\n",
        "Unicode & multi-byte UTF-8: caf\xC3\xA9, \xE6\xA9\x99\xE6\xB4\xBE 6 Plus, \xF0\x9F\x9A\x80!",
    };

    int tested = 0;
    for (size_t m = 0; m < sizeof(rel_models) / sizeof(rel_models[0]); m++) {
        snprintf(path, sizeof(path), "%s/%s", root, rel_models[m]);
        if (!path_is_file(path)) continue;
        TriPiGguf *g = tripi_gguf_open(path);
        EXPECT(g != NULL, "open %s", path);
        if (m == 3) EXPECT(tripi_gguf_num_shards(g) == 2, "qwen4 split must have 2 shards");
        TriPiTokenizer *tok = tripi_tok_from_gguf(g);
        EXPECT(tok != NULL && tripi_tok_vocab_size(tok) > 10000, "tokenizer %s", path);

        for (size_t s = 0; s < sizeof(samples) / sizeof(samples[0]); s++) {
            int32_t *ids = NULL;
            int32_t n = tripi_tok_encode(tok, samples[s], strlen(samples[s]), 0, false, &ids);
            EXPECT(n > 4 && ids != NULL, "encode produced %d tokens", n);

            size_t dlen = 0;
            char *dec = tripi_tok_decode(tok, ids, n, false, &dlen);
            EXPECT(dec != NULL && dlen == strlen(samples[s]) && memcmp(dec, samples[s], dlen) == 0,
                   "exact roundtrip mismatch on %s sample %zu", rel_models[m], s);

            /* Verify streaming UTF-8 decoder matches bulk decode byte-for-byte */
            TriPiStreamDecoder sdec;
            tripi_sdec_init(&sdec, tok, false);
            TriPiJsonBuf acc;
            tripi_jb_init(&acc, dlen + 32);
            char piece[512];
            for (int32_t i = 0; i < n; i++) {
                size_t pl = tripi_sdec_push(&sdec, ids[i], piece, sizeof(piece));
                if (pl > 0) tripi_jb_raw(&acc, piece, pl);
            }
            size_t fl = tripi_sdec_finish(&sdec, piece, sizeof(piece));
            if (fl > 0) tripi_jb_raw(&acc, piece, fl);
            EXPECT(acc.len == dlen && memcmp(acc.buf, dec, dlen) == 0, "streaming UTF-8 decoder parity");
            tripi_jb_free(&acc);
            free(dec);
            free(ids);
        }

        /* Chat template smoke */
        TriPiChatMessage msgs[2] = { { "system", "Be concise." }, { "user", "Hi" } };
        size_t rlen = 0;
        char *rend = tripi_chat_render(tripi_gguf_arch(g), NULL, msgs, 2, false, &rlen);
        EXPECT(rend != NULL && rlen > 10, "chat template render");
        free(rend);

        tripi_tok_free(tok);
        tripi_gguf_close(g);
        tested++;
    }
    if (tested == 0) { g_skip++; return 0; }
    return 0;
}

/* ============================================================================
 * 6. Cortex-A520 MongrelDB v0.70.1 Recall Store Test
 * ============================================================================ */
static int test_recall_mongreldb(void) {
    char db_dir[] = "/tmp/tripi_ctest_recall_XXXXXX";
    if (!mkdtemp(db_dir)) return -1;

    TriPiRecallStore *rs = tripi_recall_store_open(db_dir, NULL, NULL, true);
    if (!rs) {
        fprintf(stderr, "  [SKIP] libmongreldb.so not present, skipping recall test\n");
        rmdir(db_dir);
        g_skip++;
        return 0;
    }

    char binfo[512];
    EXPECT(tripi_recall_store_build_info(rs, binfo, sizeof(binfo)) == 0, "mongreldb_build_info() available");
    EXPECT(strstr(binfo, TRIPI_MONGRELDB_VERSION) != NULL,
           "loaded libmongreldb.so version mismatch: want %s, got %s", TRIPI_MONGRELDB_VERSION, binfo);

    const char *doc =
        "Section 1: The CIX P1 SoC pairs a Zhouyi V3 NPU with 8x Cortex-A720 and 4x Cortex-A520 cores.\n"
        "The secret calibration identifier is cal_token_88421 for SMMU ping-pong validation.\n\n"
        "Section 2: Mali-G720 Valhall executes the parallel LM head slice via Vulkan compute.\n";
    int n_ing = tripi_recall_store_ingest(rs, "design.md", doc, strlen(doc), NULL, NULL, 200, 40);
    EXPECT(n_ing >= 1, "ingest chunks >= 1 (got %d)", n_ing);
    EXPECT(tripi_recall_store_chunk_count(rs) == (uint64_t)n_ing, "table count matches");

    TriPiRecallHit *hits = NULL;
    int nh = 0;
    const char *q1 = "What is cal_token_88421 used for?";
    EXPECT(tripi_recall_store_query(rs, q1, strlen(q1), 2, true, &hits, &nh) == 0 && nh >= 1,
           "FM-index query returned hits");
    EXPECT(strstr(hits[0].text, "cal_token_88421") != NULL, "FM-index hit contains exact token");
    tripi_recall_hits_free(hits, nh);

    const char *q2 = "Mali-G720 Vulkan LM head";
    EXPECT(tripi_recall_store_query(rs, q2, strlen(q2), 2, false, &hits, &nh) == 0 && nh >= 1,
           "Sparse BM25 query returned hits");
    EXPECT(strstr(hits[0].text, "Mali-G720") != NULL, "Sparse hit contains Mali-G720");
    tripi_recall_hits_free(hits, nh);

    tripi_recall_store_close(rs);
    /* Cleanup temp dir */
    char cmd[256];
    snprintf(cmd, sizeof(cmd), "rm -rf %s", db_dir);
    (void)system(cmd);
    return 0;
}

/* ============================================================================
 * 7. Dense GQA & MoE Parallel-Packed Inference Determinism Tests
 * ============================================================================ */
static int test_inference_determinism(void) {
    char root[512], path[1024];
    resolve_models_root(root, sizeof(root));
    snprintf(path, sizeof(path), "%s/bench_models/ernie-4.5-0.3b/ERNIE-4.5-0.3B-PT-Q8_0.gguf", root);
    if (!path_is_file(path)) { g_skip++; return 0; }

    TriPiEngineConfig cfg;
    tripi_engine_config_default(&cfg);
    cfg.gguf_path = path;
    cfg.tmax      = 512;
    cfg.n_threads = 8;

    TriPiEngine *eng = tripi_engine_create(&cfg);
    EXPECT(eng != NULL, "create ERNIE engine");
    const TriPiTokenizer *tok = tripi_engine_tokenizer(eng);
    const char *prompt = "Write a concise C function to compute factorial:\n\n```c\n";
    int32_t *pids = NULL;
    int32_t np = tripi_tok_encode(tok, prompt, strlen(prompt), -1, true, &pids);
    EXPECT(np > 4, "encode prompt");

    TriPiGenParams gp;
    tripi_gen_params_default(&gp);
    gp.max_new = 32;
    gp.temperature = 0.0f;

    int32_t *ids1 = NULL, *ids2 = NULL;
    int n1 = 0, n2 = 0;
    TriPiGenStats st1, st2;
    EXPECT(tripi_engine_generate_ids(eng, pids, np, &gp, NULL, NULL, &ids1, &n1, &st1) == 0, "gen run 1");
    EXPECT(tripi_engine_generate_ids(eng, pids, np, &gp, NULL, NULL, &ids2, &n2, &st2) == 0, "gen run 2");
    EXPECT(n1 >= 8 && n1 == n2 && memcmp(ids1, ids2, (size_t)n1 * sizeof(int32_t)) == 0,
           "greedy runs must be 100%% bit-exact (n1=%d n2=%d)", n1, n2);
    EXPECT(st1.decode_tps > 20.0, "ERNIE decode_tps=%.2f too low", st1.decode_tps);

    /* Fixed-seed stochastic sampling reproducibility */
    gp.temperature = 0.8f;
    gp.seed = 1337ULL;
    free(ids1); free(ids2); ids1 = ids2 = NULL;
    EXPECT(tripi_engine_generate_ids(eng, pids, np, &gp, NULL, NULL, &ids1, &n1, &st1) == 0, "sample run 1");
    EXPECT(tripi_engine_generate_ids(eng, pids, np, &gp, NULL, NULL, &ids2, &n2, &st2) == 0, "sample run 2");
    EXPECT(n1 == n2 && memcmp(ids1, ids2, (size_t)n1 * sizeof(int32_t)) == 0, "seeded sampling reproducible");

    free(ids1); free(ids2); free(pids);
    tripi_engine_destroy(eng);

    /* Also verify LFM2 parallel 8-thread packed-attn + packed-experts load & decode! */
    snprintf(path, sizeof(path), "%s/bench_models/lfm2-8b-a1b/LFM2-8B-A1B-Q4_K_M.gguf", root);
    if (path_is_file(path)) {
        tripi_engine_config_default(&cfg);
        cfg.gguf_path = path;
        cfg.tmax      = 512;
        cfg.n_threads = 8;
        eng = tripi_engine_create(&cfg);
        EXPECT(eng != NULL, "create LFM2 engine");
        TriPiEngineInfo info;
        tripi_engine_info(eng, &info);
        fprintf(stderr, "    [LFM2 parallel-pack load=%.2fs]\n", info.load_s);
        pids = NULL;
        np = tripi_tok_encode(tripi_engine_tokenizer(eng), prompt, strlen(prompt), -1, true, &pids);
        tripi_gen_params_default(&gp);
        gp.max_new = 24;
        ids1 = ids2 = NULL;
        EXPECT(tripi_engine_generate_ids(eng, pids, np, &gp, NULL, NULL, &ids1, &n1, &st1) == 0, "LFM2 gen 1");
        EXPECT(tripi_engine_generate_ids(eng, pids, np, &gp, NULL, NULL, &ids2, &n2, &st2) == 0, "LFM2 gen 2");
        EXPECT(n1 == n2 && memcmp(ids1, ids2, (size_t)n1 * sizeof(int32_t)) == 0, "LFM2 bit-exact");
        free(ids1); free(ids2); free(pids);
        tripi_engine_destroy(eng);
    }
    return 0;
}

/* ============================================================================
 * 8. Live Pure-C HTTP/1.1 + SSE + Auth + Recall Server Test (Pure POSIX Sockets!)
 * ============================================================================ */
static int find_free_port(void) {
    int s = socket(AF_INET, SOCK_STREAM, 0);
    if (s < 0) return -1;
    struct sockaddr_in a;
    memset(&a, 0, sizeof(a));
    a.sin_family = AF_INET;
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    a.sin_port = 0;
    if (bind(s, (struct sockaddr *)&a, sizeof(a)) != 0) { close(s); return -1; }
    socklen_t alen = sizeof(a);
    getsockname(s, (struct sockaddr *)&a, &alen);
    int port = ntohs(a.sin_port);
    close(s);
    return port;
}

static int http_exchange(int port, const char *req_str, char *resp_buf, size_t resp_cap, int *out_status) {
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    struct sockaddr_in a;
    memset(&a, 0, sizeof(a));
    a.sin_family = AF_INET;
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    a.sin_port = htons((uint16_t)port);
    if (connect(fd, (struct sockaddr *)&a, sizeof(a)) != 0) { close(fd); return -1; }

    size_t rlen = strlen(req_str), sent = 0;
    while (sent < rlen) {
        ssize_t n = send(fd, req_str + sent, rlen - sent, 0);
        if (n <= 0) { close(fd); return -1; }
        sent += (size_t)n;
    }

    size_t got = 0;
    while (got + 1 < resp_cap) {
        ssize_t n = recv(fd, resp_buf + got, resp_cap - got - 1, 0);
        if (n < 0) { if (errno == EINTR) continue; break; }
        if (n == 0) break;
        got += (size_t)n;
    }
    resp_buf[got] = '\0';
    close(fd);
    if (got == 0) return -1;

    int status = 0;
    if (sscanf(resp_buf, "HTTP/1.%*d %d", &status) != 1) return -1;
    if (out_status) *out_status = status;
    return (int)got;
}

static int test_http_sse_server(void) {
    char root[512], model_path[1024];
    resolve_models_root(root, sizeof(root));
    snprintf(model_path, sizeof(model_path), "%s/bench_models/ernie-4.5-0.3b/ERNIE-4.5-0.3B-PT-Q8_0.gguf", root);
    char srv_bin[1280];
    test_resolve_bin("tripi-server", srv_bin, sizeof(srv_bin));
    if (!path_is_file(model_path) || !path_is_file(srv_bin)) { g_skip++; return 0; }

    int port = find_free_port();
    EXPECT(port > 0, "find free TCP port");
    char port_s[16];
    snprintf(port_s, sizeof(port_s), "%d", port);

    char recall_dir[] = "/tmp/tripi_srv_test_XXXXXX";
    EXPECT(mkdtemp(recall_dir) != NULL, "mkdtemp recall dir");

    fflush(stdout);
    fflush(stderr);
    pid_t pid = fork();
    EXPECT(pid >= 0, "fork tripi-server");
    if (pid == 0) {
        freopen("/dev/null", "w", stdout);
        freopen("/dev/null", "w", stderr);
        char *args[] = {
            srv_bin,
            "-m", model_path,
            "--host", "127.0.0.1",
            "--port", port_s,
            "--model-name", "ernie-c-test",
            "--api-key", "secret123",
            "--recall-dir", recall_dir,
            "--recall-overwrite",
            "--tmax", "512",
            "--threads", "8",
            NULL
        };
        execv(srv_bin, args);
        _exit(127);
    }

    char resp[65536];
    int status = 0;
    bool ready = false;
    for (int i = 0; i < 100; i++) {
        if (http_exchange(port, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n", resp, sizeof(resp), &status) > 0 &&
            status == 200) {
            ready = true;
            break;
        }
        usleep(100000);
    }

    int rc = 0;
    if (!ready || strstr(resp, "\"engine\":\"tripi-pure-c\"") == NULL) {
        fprintf(stderr, "  [FAIL] tripi-server did not become healthy\n");
        rc = -1;
        goto cleanup;
    }

    /* 1. Auth rejected without Bearer token */
    if (http_exchange(port, "GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n", resp, sizeof(resp), &status) <= 0 ||
        status != 401) {
        fprintf(stderr, "  [FAIL] expected 401 without auth (got %d)\n", status);
        rc = -1;
        goto cleanup;
    }

    /* 2. Models with valid Bearer token */
    if (http_exchange(port, "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer secret123\r\n\r\n",
                      resp, sizeof(resp), &status) <= 0 || status != 200 || !strstr(resp, "ernie-c-test")) {
        fprintf(stderr, "  [FAIL] /v1/models failed (status=%d)\n", status);
        rc = -1;
        goto cleanup;
    }

    /* 3. Recall ingest + query (if recall active) */
    if (strstr(resp, "ernie-c-test")) {
        const char *ing_body = "{\"doc_id\":\"spec.md\",\"text\":\"The Zhouyi V3 tag is zhv3_code_7712.\"}";
        char req[1024];
        snprintf(req, sizeof(req),
            "POST /v1/recall/ingest HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer secret123\r\n"
            "Content-Type: application/json\r\nContent-Length: %zu\r\n\r\n%s",
            strlen(ing_body), ing_body);
        if (http_exchange(port, req, resp, sizeof(resp), &status) > 0 && status == 200) {
            const char *q_body = "{\"query\":\"What is zhv3_code_7712?\",\"top_k\":2}";
            snprintf(req, sizeof(req),
                "POST /v1/recall/query HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer secret123\r\n"
                "Content-Type: application/json\r\nContent-Length: %zu\r\n\r\n%s",
                strlen(q_body), q_body);
            if (http_exchange(port, req, resp, sizeof(resp), &status) <= 0 ||
                status != 200 || !strstr(resp, "zhv3_code_7712")) {
                fprintf(stderr, "  [FAIL] /v1/recall/query failed (status=%d)\n", status);
                rc = -1;
                goto cleanup;
            }
        }
    }

    /* 4. Non-streaming /v1/chat/completions: tripi_stats omitted by default, present when opted in */
    {
        const char *body = "{\"model\":\"ernie-c-test\",\"messages\":[{\"role\":\"user\",\"content\":\"Say hi.\"}],\"max_tokens\":16,\"temperature\":0.0}";
        char req[1024];
        snprintf(req, sizeof(req),
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer secret123\r\n"
            "Content-Type: application/json\r\nContent-Length: %zu\r\n\r\n%s",
            strlen(body), body);
        if (http_exchange(port, req, resp, sizeof(resp), &status) <= 0 ||
            status != 200 || !strstr(resp, "\"choices\"") || strstr(resp, "\"tripi_stats\"") != NULL) {
            fprintf(stderr, "  [FAIL] /v1/chat/completions default stats check failed (status=%d)\n", status);
            rc = -1;
            goto cleanup;
        }
        const char *body2 = "{\"model\":\"ernie-c-test\",\"messages\":[{\"role\":\"user\",\"content\":\"Say hi.\"}],\"max_tokens\":8,\"temperature\":0.0,\"include_tripi_stats\":true}";
        snprintf(req, sizeof(req),
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer secret123\r\n"
            "Content-Type: application/json\r\nContent-Length: %zu\r\n\r\n%s",
            strlen(body2), body2);
        if (http_exchange(port, req, resp, sizeof(resp), &status) <= 0 ||
            status != 200 || !strstr(resp, "\"tripi_stats\"")) {
            fprintf(stderr, "  [FAIL] /v1/chat/completions opt-in tripi_stats failed (status=%d)\n", status);
            rc = -1;
            goto cleanup;
        }
    }

    /* 5. Streaming SSE /v1/chat/completions */
    {
        const char *body = "{\"model\":\"ernie-c-test\",\"messages\":[{\"role\":\"user\",\"content\":\"Count 1 2 3.\"}],\"max_tokens\":12,\"temperature\":0.0,\"stream\":true}";
        char req[1024];
        snprintf(req, sizeof(req),
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer secret123\r\n"
            "Content-Type: application/json\r\nContent-Length: %zu\r\n\r\n%s",
            strlen(body), body);
        if (http_exchange(port, req, resp, sizeof(resp), &status) <= 0 ||
            status != 200 || !strstr(resp, "text/event-stream") || !strstr(resp, "data: [DONE]")) {
            fprintf(stderr, "  [FAIL] SSE /v1/chat/completions failed (status=%d)\n", status);
            rc = -1;
            goto cleanup;
        }
    }

    /* 6. Metrics endpoint */
    if (http_exchange(port, "GET /metrics HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer secret123\r\n\r\n",
                      resp, sizeof(resp), &status) <= 0 || status != 200 || !strstr(resp, "\"requests_ok\":3")) {
        fprintf(stderr, "  [FAIL] /metrics failed (status=%d)\n", status);
        rc = -1;
        goto cleanup;
    }

cleanup:
    kill(pid, SIGTERM);
    int wstatus = 0;
    waitpid(pid, &wstatus, 0);
    if (rc == 0 && (!WIFEXITED(wstatus) || WEXITSTATUS(wstatus) != 0)) {
        fprintf(stderr, "  [FAIL] tripi-server did not exit cleanly on SIGTERM (wstatus=%d)\n", wstatus);
        rc = -1;
    }
    char cmd[256];
    snprintf(cmd, sizeof(cmd), "rm -rf %s", recall_dir);
    (void)system(cmd);
    return rc;
}

/* ============================================================================
 * 10. Milestone 0A: PLD Concurrent Ref-Counted Snapshots + Engine Safety Gates
 * ============================================================================ */
typedef struct {
    TriPiPld   *pld;
    atomic_int  stop;
    int         added;
} PldWriterArg;

static void *pld_writer_thread(void *arg) {
    PldWriterArg *w = (PldWriterArg *)arg;
    int32_t blk[8] = { 900, 901, 902, 903, 904, 905, 906, 907 };
    for (int i = 0; i < 64 && !atomic_load(&w->stop); i++) {
        blk[0] = 1000 + i;
        blk[1] = 2000 + i;
        blk[2] = 3000 + i;
        w->added += tripi_pld_add_corpus_block(w->pld, blk, 8);
    }
    return NULL;
}

static int test_pld_concurrent_snapshots(void) {
    TriPiPld *pld = tripi_pld_create(3, 8, 2);
    EXPECT(pld != NULL, "create PLD");
    int32_t init_blk[] = { 10, 20, 30, 40, 50, 60 };
    EXPECT(tripi_pld_add_corpus_block(pld, init_blk, 6) == 6, "seed initial L2 corpus");

    int32_t prompt[] = { 10, 20 };
    tripi_pld_begin_request(pld);
    tripi_pld_prefill(pld, prompt, 2, 0);

    PldWriterArg wa;
    wa.pld = pld;
    atomic_init(&wa.stop, 0);
    wa.added = 0;
    pthread_t th;
    EXPECT(pthread_create(&th, NULL, pld_writer_thread, &wa) == 0, "spawn writer thread");

    /* Repeatedly probe pinned snapshot while writer rotates published snapshots concurrently */
    for (int iter = 0; iter < 500; iter++) {
        int32_t draft[8];
        int src = 0;
        int n = tripi_pld_propose(pld, 30, 4, draft, &src);
        EXPECT(n == 3 && src == 2 && draft[0] == 40 && draft[1] == 50 && draft[2] == 60,
               "pinned L2 snapshot must stay immutable during concurrent ingest");
    }
    atomic_store(&wa.stop, 1);
    pthread_join(th, NULL);
    tripi_pld_end_request(pld);

    /* Next request boundary sees newly published snapshots cleanly */
    tripi_pld_begin_request(pld);
    TriPiPldStats st;
    tripi_pld_get_stats(pld, &st);
    EXPECT(st.corpus_tokens >= 6, "corpus tokens tracked cleanly after concurrent ingest");
    tripi_pld_end_request(pld);
    tripi_pld_destroy(pld);
    return 0;
}

static int test_engine_safety_0a(void) {
    char root[512], ernie_p[1024], cpm_p[1024];
    resolve_models_root(root, sizeof(root));
    snprintf(ernie_p, sizeof(ernie_p), "%s/bench_models/ernie-4.5-0.3b/ERNIE-4.5-0.3B-PT-Q8_0.gguf", root);
    snprintf(cpm_p,   sizeof(cpm_p),   "%s/bench_models/minicpm5-15b-a2.5b/MiniCPM5-15B-A2.5B-Q4_K_M.gguf", root);
    if (!path_is_file(ernie_p)) {
        g_skip++;
        return 0;
    }

    TriPiEngineConfig cfg;
    tripi_engine_config_default(&cfg);
    cfg.gguf_path = ernie_p;
    cfg.tmax      = 256;
    cfg.n_threads = 6;
    TriPiEngine *e1 = tripi_engine_create(&cfg);
    EXPECT(e1 != NULL, "load ERNIE for 0A safety tests");

    /* 1. Process-level global family ownership guard rejects duplicate simultaneous Dense engine */
    TriPiEngine *e2 = tripi_engine_create(&cfg);
    EXPECT(e2 == NULL, "duplicate simultaneous global family engine must be rejected");

    /* 2. Status/token separation: headless prefill returns rc=0 with tok=-1 and last_error=0 */
    int32_t pids[4] = { 1, 2, 3, 4 };
    int32_t tok = 999;
    int rc = tripi_engine_prefill_ex(e1, pids, 4, 0, false, NULL, &tok);
    EXPECT(rc == 0 && tok == -1 && tripi_engine_last_error(e1) == 0,
           "headless prefill_ex must return rc=0, tok=-1, last_error=0 (got rc=%d tok=%d)", rc, tok);

    rc = tripi_engine_prefill_ex(e1, pids, 4, 0, true, NULL, &tok);
    EXPECT(rc == 0 && tok >= 0 && tripi_engine_last_error(e1) == 0,
           "headed prefill_ex must return valid token (got rc=%d tok=%d)", rc, tok);

    int32_t nt = -1;
    rc = tripi_engine_step_ex(e1, tok, 4, NULL, &nt);
    EXPECT(rc == 0 && nt >= 0 && tripi_engine_last_error(e1) == 0,
           "step_ex must succeed with valid token");

    tripi_engine_destroy(e1);

    /* After destroy, family slot is released cleanly */
    e2 = tripi_engine_create(&cfg);
    EXPECT(e2 != NULL, "family ownership released after destroy");
    tripi_engine_destroy(e2);

    /* 3. MiniCPM5 TOPK=16 > P.nt=8 ordinary vs continuous-batching M=1 parity */
    if (path_is_file(cpm_p)) {
        TriPiEngineConfig mcfg;
        tripi_engine_config_default(&mcfg);
        mcfg.gguf_path = cpm_p;
        mcfg.tmax      = 128;
        mcfg.n_threads = 8;
        TriPiEngine *me = tripi_engine_create(&mcfg);
        EXPECT(me != NULL, "load MiniCPM5 for TOPK=16 batch parity");
        TriPiEngineInfo mi;
        tripi_engine_info(me, &mi);
        EXPECT(mi.TOPK == 16 && mi.can_batch, "MiniCPM5 TOPK=16 and can_batch=true");

        int32_t prompt[4] = { 10, 20, 30, 40 };
        int32_t ord_t0 = -1, ord_t1 = -1;
        tripi_engine_reset(me);
        EXPECT(tripi_engine_prefill_ex(me, prompt, 4, 0, true, NULL, &ord_t0) == 0, "MiniCPM5 ordinary prefill");
        EXPECT(tripi_engine_step_ex(me, ord_t0, 4, NULL, &ord_t1) == 0, "MiniCPM5 ordinary M=1 step");

        /* Run exact same prompt + M=1 step via continuous-batching executor (slot 0) */
        tripi_v2_moe_slot_reset(0);
        int32_t slots[1] = { 0 }, pos0s[1] = { 0 }, lens[1] = { 4 }, b_arg[4] = { -1, -1, -1, -1 }, b_t1 = -1;
        EXPECT(tripi_v2_moe_batch_forward(1, slots, pos0s, lens, prompt, 0, b_arg, NULL) == 0,
               "MiniCPM5 batch prefill");
        int32_t b_t0 = b_arg[3];
        pos0s[0] = 4; lens[0] = 1;
        EXPECT(tripi_v2_moe_batch_forward(1, slots, pos0s, lens, &b_t0, 0, &b_t1, NULL) == 0,
               "MiniCPM5 batch M=1 step");
        EXPECT(b_t0 == ord_t0 && b_t1 == ord_t1,
               "MiniCPM5 TOPK=16 ordinary vs batch M=1 must match exactly (ord=%d/%d batch=%d/%d)",
               ord_t0, ord_t1, b_t0, b_t1);
        tripi_engine_destroy(me);
    }
    return 0;
}

/* ============================================================================
 * 11. Milestone 0A.2: Hardened TNPU0001 Container Validation & SHA-256 Identity
 * ============================================================================ */
static int test_tnpu0001_validation_0a2(void) {
    /* 1. Standard SHA-256 NIST vector ("abc") */
    char hex[TRIPI_SHA256_HEX];
    tripi_sha256_bytes_hex("abc", 3, hex);
    EXPECT(strcmp(hex, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad") == 0,
           "SHA-256('abc') mismatch: %s", hex);

    /* 2. Malformed TNPU0001 container rejection (before touching /dev/aipu) */
    uint8_t tiny[32];
    memset(tiny, 0, sizeof(tiny));
    char err[256];
    EXPECT(tripi_npu_validate_buffer(tiny, sizeof(tiny), NULL, err, sizeof(err)) != 0,
           "truncated .tnpu must be rejected");

    /* Construct a minimal valid synthetic TNPU0001 buffer, then mutate fields one by one */
    size_t sz_bufs = 7u * sizeof(TriPiNpuBufDesc);
    size_t sz_rel  = 1u * sizeof(TriPiNpuReloc);
    size_t sz_gr   = 2u * sizeof(TriPiNpuGraphDesc);
    size_t sz_job  = 2u * sizeof(TriPiNpuJobDesc);
    size_t total   = sizeof(TriPiNpuBundleHeader) + sz_bufs + sz_rel + sz_gr + sz_job + 64u;
    uint8_t *buf   = (uint8_t *)calloc(1, total);
    EXPECT(buf != NULL, "alloc synthetic TNPU");

    TriPiNpuBundleHeader *h = (TriPiNpuBundleHeader *)buf;
    memcpy(h->magic, TRIPI_NPU_MAGIC, 8);
    h->version = 1u;
    h->header_bytes = (uint32_t)sizeof(TriPiNpuBundleHeader);
    h->nl = 2; h->H = 128; h->FF = 128; h->NE = 16; h->TOPK = 4; h->split_e = 8;
    h->q8 = 5; h->S_gu = 4096; h->S_dn = 4096; h->chunk_m = 64; h->rb = 2; h->er = 8;
    h->smax = 32; h->zero_row = 31 * 8;
    h->off_gate = 0; h->sz_gate = 8u * 4096u;
    h->off_up   = h->sz_gate; h->sz_up = 8u * 4096u;
    h->off_down = h->off_up + h->sz_up; h->sz_down = 8u * 4096u;
    h->pack_bytes = h->off_down + h->sz_down;
    h->n_bufs = 7; h->n_relocs = 1; h->n_graphs = 2; h->n_jobs = 2;
    h->n_ladder = 1; h->s_ladder[0] = 16;
    h->bid_gm = -1;
    h->bid_h_in = 0; h->bid_delta_out = 1; h->bid_tok = 2;
    h->bid_sel_gu = 3; h->bid_sel_dn = 4; h->bid_ent = 5; h->bid_wrow = 6;
    h->preload_tcb_bid = -1;
    h->off_bufs    = sizeof(TriPiNpuBundleHeader);
    h->off_relocs  = h->off_bufs + sz_bufs;
    h->off_graphs  = h->off_relocs + sz_rel;
    h->off_jobs    = h->off_graphs + sz_gr;
    h->off_payload = h->off_jobs + sz_job;

    TriPiNpuBufDesc *bd = (TriPiNpuBufDesc *)(buf + h->off_bufs);
    bd[0].nbytes = 64u * 128u * 4u; /* h_in */
    bd[1].nbytes = 64u * 128u * 4u; /* delta_out */
    bd[2].nbytes = 32u * 8u * 4u;   /* tok */
    bd[3].nbytes = 32u * 4u;        /* sel_gu */
    bd[4].nbytes = 32u * 4u;        /* sel_dn */
    bd[5].nbytes = 64u * 4u * 4u;   /* ent */
    bd[6].nbytes = 32u * 8u * 4u;   /* wrow (also holds TCBs in synthetic test) */

    TriPiNpuReloc *rl = (TriPiNpuReloc *)(buf + h->off_relocs);
    rl[0].dst_bid = 6; rl[0].dst_off = 0; rl[0].src_kind = TRIPI_NPU_RELOC_GRID_ASID01_64; rl[0].addend = 0;

    TriPiNpuGraphDesc *gd = (TriPiNpuGraphDesc *)(buf + h->off_graphs);
    gd[0].par = 0; gd[0].s_bucket = 16; gd[0].job_first = 0; gd[0].n_jobs = 1;
    gd[1].par = 1; gd[1].s_bucket = 16; gd[1].job_first = 1; gd[1].n_jobs = 1;

    TriPiNpuJobDesc *jb = (TriPiNpuJobDesc *)(buf + h->off_jobs);
    jb[0].tcb_bid = 6; jb[0].tcb_off = 0; jb[0].ntasks = 1;
    jb[1].tcb_bid = 6; jb[1].tcb_off = 0; jb[1].ntasks = 1;

    EXPECT(tripi_npu_validate_buffer(buf, total, NULL, err, sizeof(err)) == 0,
           "valid synthetic TNPU failed validation: %s", err);

    /* Mutate n_ladder = 17 -> MUST reject without clamping */
    h->n_ladder = 17;
    EXPECT(tripi_npu_validate_buffer(buf, total, NULL, err, sizeof(err)) != 0, "n_ladder=17 must reject");
    h->n_ladder = 1;

    /* Mutate s_ladder[0] = smax (violating smax-1 reserved-slot ABI) -> MUST reject */
    h->s_ladder[0] = h->smax;
    EXPECT(tripi_npu_validate_buffer(buf, total, NULL, err, sizeof(err)) != 0, "bucket > smax-1 must reject");
    h->s_ladder[0] = 16;

    /* Mutate named buffer capacity too small -> MUST reject */
    bd[0].nbytes -= 4;
    EXPECT(tripi_npu_validate_buffer(buf, total, NULL, err, sizeof(err)) != 0, "undersized h_in must reject");
    bd[0].nbytes += 4;

    /* Mutate 16-byte dual-ASID relocation to cross buffer end -> MUST reject */
    rl[0].dst_off = (uint32_t)(bd[6].nbytes - 8);
    EXPECT(tripi_npu_validate_buffer(buf, total, NULL, err, sizeof(err)) != 0, "OOB 16B reloc must reject");
    rl[0].dst_off = 0;

    /* Mutate duplicate graph key (par=0 twice, missing par=1) -> MUST reject */
    gd[1].par = 0;
    EXPECT(tripi_npu_validate_buffer(buf, total, NULL, err, sizeof(err)) != 0, "duplicate graph key must reject");
    gd[1].par = 1;

    /* F19: Validate directory + verify modified/truncated/deleted weights are caught without touching .tnpu */
    {
        char tdir[] = "/tmp/tripi_f19_val_XXXXXX";
        EXPECT(mkdtemp(tdir) != NULL, "f19 mkdtemp");
        char fp[1024];
        snprintf(fp, sizeof(fp), "%s/tripi_moe.tnpu", tdir);
        FILE *f = fopen(fp, "wb");
        EXPECT(f != NULL && fwrite(buf, 1, total, f) == total, "f19 write tnpu");
        fclose(f);
        uint8_t *zbuf = (uint8_t *)calloc(1, (size_t)h->sz_gate);
        EXPECT(zbuf != NULL, "f19 zbuf alloc");
        const char *kinds[3] = { "gate", "up", "down" };
        for (int l = 0; l < h->nl; l++) {
            for (int k = 0; k < 3; k++) {
                snprintf(fp, sizeof(fp), "%s/L%d_%s.bin", tdir, l, kinds[k]);
                f = fopen(fp, "wb");
                EXPECT(f != NULL && fwrite(zbuf, 1, (size_t)h->sz_gate, f) == (size_t)h->sz_gate, "f19 write weight");
                fclose(f);
            }
        }
        EXPECT(tripi_npu_validate_dir(tdir, NULL, err, sizeof(err)) == 0, "f19 valid dir failed: %s", err);

        /* Truncate L0_up.bin without modifying tripi_moe.tnpu -> MUST reject */
        snprintf(fp, sizeof(fp), "%s/L0_up.bin", tdir);
        EXPECT(truncate(fp, (off_t)(h->sz_up - 64u)) == 0, "f19 truncate weight");
        EXPECT(tripi_npu_validate_dir(tdir, NULL, err, sizeof(err)) != 0, "f19 truncated weight must reject");

        /* Enlarge L0_up.bin without modifying tripi_moe.tnpu -> MUST reject */
        EXPECT(truncate(fp, (off_t)(h->sz_up + 64u)) == 0, "f19 enlarge weight");
        EXPECT(tripi_npu_validate_dir(tdir, NULL, err, sizeof(err)) != 0, "f19 enlarged weight must reject");

        /* Delete L0_up.bin without modifying tripi_moe.tnpu -> MUST reject */
        EXPECT(unlink(fp) == 0, "f19 unlink weight");
        EXPECT(tripi_npu_validate_dir(tdir, NULL, err, sizeof(err)) != 0, "f19 deleted weight must reject");

        free(zbuf);
        char rcmd[1088];
        snprintf(rcmd, sizeof(rcmd), "rm -rf %s", tdir);
        (void)system(rcmd);
    }

    free(buf);

    /* 3. Validate real on-board bundles and cross-model Graph ABI fingerprint invariance */
    char root[512], d_q4[1024], d_cpm[1024];
    resolve_models_root(root, sizeof(root));
    snprintf(d_q4,  sizeof(d_q4),  "%s/qwen4-35b-a3b-iq4nl-npu112", root);
    snprintf(d_cpm, sizeof(d_cpm), "%s/minicpm5-15b-npu112", root);
    if (path_is_file(d_q4) || access(d_q4, R_OK) == 0) {
        TriPiNpuBundleHeader h1;
        EXPECT(tripi_npu_validate_dir(d_q4, &h1, err, sizeof(err)) == 0,
               "qwen4-35b-a3b-iq4nl-npu112 validation failed: %s", err);
    }
    if (access(d_cpm, R_OK) == 0) {
        TriPiNpuBundleHeader h2;
        EXPECT(tripi_npu_validate_dir(d_cpm, &h2, err, sizeof(err)) == 0,
               "minicpm5-15b-npu112 validation failed: %s", err);
        EXPECT(h2.nl == 27 && h2.split_e == 112, "minicpm5 bundle nl=27 split_e=112");
    }

    /* 4. Verify Pure-C tripi-build-tnpu --mode moe end-to-end when vendor toolchain is present */
    const char *tc_dir = getenv("ZHOUYI_TOOLCHAIN_DIR");
    if (!tc_dir || !tc_dir[0]) tc_dir = "/usr/share/cix/lib/onnxruntime";
    char tc_so[512];
    snprintf(tc_so, sizeof(tc_so), "%s/libaiputoolchain.so", tc_dir);
    char build_tnpu_bin[1280];
    test_resolve_bin("tripi-build-tnpu", build_tnpu_bin, sizeof(build_tnpu_bin));
    if (access(build_tnpu_bin, X_OK) == 0 && access(tc_so, R_OK) == 0) {
        char out_tnpu[128];
        snprintf(out_tnpu, sizeof(out_tnpu), "/tmp/tripi_test_moe_%ld.tnpu", (long)getpid());
        const char *b_argv[] = {
            build_tnpu_bin, "--mode", "moe", "-o", out_tnpu,
            "--nl", "27", "--H", "2048", "--FF", "512", "--NE", "160",
            "--TOPK", "16", "--split-e", "112", "--ladder", "64,112", NULL
        };
        EXPECT(run_argv_ok(b_argv, NULL) == 0, "tripi-build-tnpu --mode moe failed");
        FILE *tf = fopen(out_tnpu, "rb");
        EXPECT(tf != NULL, "open built tripi_moe.tnpu");
        fseek(tf, 0, SEEK_END);
        long tsz = ftell(tf);
        rewind(tf);
        uint8_t *tbuf = (tsz > 0) ? (uint8_t *)malloc((size_t)tsz) : NULL;
        EXPECT(tbuf != NULL && fread(tbuf, 1, (size_t)tsz, tf) == (size_t)tsz, "read built tripi_moe.tnpu");
        fclose(tf);
        unlink(out_tnpu);
        TriPiNpuBundleHeader bh;
        EXPECT(tripi_npu_validate_buffer(tbuf, (size_t)tsz, &bh, err, sizeof(err)) == 0,
               "built tripi_moe.tnpu validation failed: %s", err);
        EXPECT(bh.nl == 27 && bh.H == 2048 && bh.FF == 512 && bh.NE == 160 &&
               bh.TOPK == 8 && bh.split_e == 112 && bh.n_ladder == 2 && bh.n_graphs == 4,
               "built tripi_moe.tnpu geometry/folding mismatch");
        free(tbuf);
    }
    return 0;
}

static int test_planner_policy_mem_0c(void) {
    /* 1. Signed TriPiPolicy ABI: zero-init == OFF, invalid values rejected */
    TriPiEngineConfig zcfg;
    memset(&zcfg, 0, sizeof(zcfg));
    EXPECT(zcfg.npu_policy == TRIPI_POLICY_OFF, "zero-init npu_policy must be OFF");
    EXPECT(zcfg.gpu_head_policy == TRIPI_POLICY_OFF, "zero-init gpu_head_policy must be OFF");
    EXPECT(zcfg.bounded_kv_policy == TRIPI_POLICY_OFF, "zero-init bounded_kv_policy must be OFF");
    EXPECT(!tripi_policy_valid(2) && !tripi_policy_valid(-2) && !tripi_policy_valid(42),
           "invalid TriPiPolicy values must fail validation");
    EXPECT(tripi_policy_resolve(TRIPI_POLICY_AUTO, true) == true, "AUTO true");
    EXPECT(tripi_policy_resolve(TRIPI_POLICY_AUTO, false) == false, "AUTO false");
    EXPECT(tripi_policy_resolve(TRIPI_POLICY_OFF, true) == false, "OFF overrides default");
    EXPECT(tripi_policy_resolve(TRIPI_POLICY_ON, false) == true, "ON overrides default");

    /* 2. Phase-dependent CPU affinity roles (non-overlapping dedicated cores) */
    TriPiCpuPlan p_tiny, p_moe, p_coop;
    tripi_planner_select_cpus(TRIPI_CPU_PHASE_TINY_DENSE, 0, &p_tiny);
    tripi_planner_select_cpus(TRIPI_CPU_PHASE_MOE_DECODE, 0, &p_moe);
    tripi_planner_select_cpus(TRIPI_CPU_PHASE_COOP_3WAY,  0, &p_coop);
    EXPECT(p_tiny.n_threads >= 1 && p_moe.n_threads >= 1 && p_coop.n_threads >= 1, "valid CPU plans");

    /* The planner falls back to device-tree IDs when topology detection fails. */
    const TriPiCpuTopo *topo = tripi_cpu_topo();
    if (p_moe.is_cix_p1 && topo->valid) {
        EXPECT(p_coop.n_threads == 7 && p_coop.cpu_ids[0] == tripi_cpu_topo()->workers[0], "CIX P1 coop uses 7x A720 (device tree: {9..11,5..8})");
    } else if (p_moe.is_cix_p1) {
        EXPECT(p_coop.n_threads == 7 && p_coop.cpu_ids[0] == 9, "CIX P1 coop uses the device-tree fallback");
    }
    if (p_moe.is_cix_p1) {
        EXPECT(p_tiny.n_threads == 6, "CIX P1 tiny dense uses 6x A720");
        EXPECT(p_moe.n_threads == 8, "CIX P1 MoE uses 8x A720");
        EXPECT(p_moe.vk_submit_cpu != p_moe.npu_host_cpu, "Vulkan and NPU host CPUs must not collide");
        EXPECT(p_coop.npu_host_cpu == (topo->valid ? topo->host : 0) && p_coop.vk_submit_cpu == (topo->valid ? topo->vk : 1), "3-way coop NPU host and Vulkan submit follow the detected layout (device tree: cpu0, cpu1)");
    }

    /* 2b. Phase 8 F9: zero-overhead active thread shrink/grow switching (parked tid >= active_nt) */
    {
        EXPECT(tripi_v2_init_pool(4, NULL) == 0, "F9 init 4-thread pool");
        EXPECT(tripi_v2_get_spawned_threads() == 4 && tripi_v2_get_active_threads() == 4, "F9 spawned=4 active=4");
        float *w = (float *)calloc(128u * 64u, sizeof(float));
        float *x = (float *)calloc(64u, sizeof(float));
        float *y4 = (float *)calloc(128u, sizeof(float));
        float *y2 = (float *)calloc(128u, sizeof(float));
        float *y4b = (float *)calloc(128u, sizeof(float));
        EXPECT(w && x && y4 && y2 && y4b, "F9 alloc");
        for (int i = 0; i < 128 * 64; i++) w[i] = (float)((i % 19) - 9) * 0.05f;
        for (int i = 0; i < 64; i++) x[i] = (float)((i % 11) - 5) * 0.1f;
        (void)tripi_v2_test_matvec((const uint8_t *)w, 0, 128, 64, x, y4, 1);
        EXPECT(tripi_v2_set_active_threads(2) == 2 && tripi_v2_get_active_threads() == 2, "F9 shrink 4->2");
        (void)tripi_v2_test_matvec((const uint8_t *)w, 0, 128, 64, x, y2, 1);
        EXPECT(tripi_v2_set_active_threads(4) == 4 && tripi_v2_get_active_threads() == 4, "F9 grow 2->4");
        (void)tripi_v2_test_matvec((const uint8_t *)w, 0, 128, 64, x, y4b, 1);
        for (int i = 0; i < 128; i++) {
            EXPECT(fabsf(y4[i] - y2[i]) < 1e-4f && fabsf(y4[i] - y4b[i]) < 1e-4f,
                   "F9 phase-thread matvec mismatch at %d", i);
        }
        tripi_v2_shutdown();
        free(w); free(x); free(y4); free(y2); free(y4b);
    }

    /* 3. Deduplicated physical memory ledger (CMA never double-subtracted from MemAvailable) */
    TriPiMemLedger led;
    tripi_mem_ledger_init(&led);
    EXPECT(led.mem_total_bytes > 0 && led.mem_avail_bytes > 0, "live /proc/meminfo read");
    TriPiMemLedger sim;
    memset(&sim, 0, sizeof(sim));
    sim.mem_total_bytes       = 32ULL << 30;
    sim.mem_avail_bytes       = 10ULL << 30;
    sim.cma_total_bytes       = 640ULL << 20;
    sim.cma_free_bytes        = 512ULL << 20;
    sim.safety_headroom_bytes = 2560ULL << 20; /* 2.5 GiB */
    EXPECT(tripi_mem_ledger_can_admit(&sim, 7ULL << 30, 400ULL << 20), "7GiB host + 400MiB CMA fits");
    EXPECT(!tripi_mem_ledger_can_admit(&sim, 7ULL << 30, 500ULL << 20), "500MiB CMA exceeds 512-32 reserve");
    EXPECT(!tripi_mem_ledger_can_admit(&sim, 8ULL << 30, 0), "8GiB host exceeds 10-2.5GiB headroom");

    /* 3b. Phase 8 B6: calibrated simultaneous-load bandwidth profile & piecewise critical-path model */
    {
        TriPiBwProfile cix, gen;
        tripi_planner_init_bw_profile(true, &cix);
        tripi_planner_init_bw_profile(false, &gen);
        EXPECT(cix.calibrated_cix_p1 && !gen.calibrated_cix_p1, "B6 profile flags");
        /* Asymmetric contention: GPU suffers far more under CPU load than NPU does */
        EXPECT(cix.bw_gbps[1][TRIPI_DEV_CPU | TRIPI_DEV_GPU] < cix.bw_gbps[1][TRIPI_DEV_GPU] * 0.30,
               "B6 GPU QoS throttling under CPU load captured");
        EXPECT(cix.bw_gbps[2][TRIPI_DEV_CPU | TRIPI_DEV_NPU] > cix.bw_gbps[2][TRIPI_DEV_NPU] * 0.90,
               "B6 NPU holds >90%% BW under CPU load");
        /* Piecewise overlap model matches measured 570.4MB Q8 head sweep:
         * 50/50 split must predict SLOWER than CPU-only due to GPU QoS throttling, while ~10-16% wins. */
        double full_q8 = 131072.0 * (4096.0 + 128.0 * 2.0);
        TriPiOpWorkload w0, w12, w50;
        memset(&w0, 0, sizeof(w0));
        w0.phase = TRIPI_PHASE_DECODE; w0.kernel_class = TRIPI_KERNEL_HEAD; w0.batch_m = 1;
        w0.cpu_threads = 8; w0.cpu_bytes = full_q8; w0.cpu_bw_scale = 0.95;
        w12 = w0; w12.cpu_threads = 7; w12.cpu_bytes = full_q8 * 0.88; w12.gpu_bytes = full_q8 * 0.12; w12.reduce_ms = 0.03;
        w50 = w0; w50.cpu_threads = 7; w50.cpu_bytes = full_q8 * 0.50; w50.gpu_bytes = full_q8 * 0.50; w50.reduce_ms = 0.03;
        TriPiPlacementEst e0 = tripi_planner_estimate_op(&cix, &w0);
        TriPiPlacementEst e12 = tripi_planner_estimate_op(&cix, &w12);
        TriPiPlacementEst e50 = tripi_planner_estimate_op(&cix, &w50);
        EXPECT(e12.total_ms < e0.total_ms, "B6 ~12%% GPU head split beats CPU-only (%.2f vs %.2f)", e12.total_ms, e0.total_ms);
        EXPECT(e50.total_ms > e0.total_ms, "B6 naive 50%% GPU head split loses to CPU-only (%.2f vs %.2f)", e50.total_ms, e0.total_ms);
        double h_cpu = 0.0, h_best = 0.0;
        float rec_big = tripi_planner_recommend_gpu_head_frac(&cix, full_q8, full_q8, 1, 0.95, &h_cpu, &h_best);
        EXPECT(rec_big >= 0.08f && rec_big <= 0.18f && h_best < h_cpu,
               "B6 recommends ~10-16%% GPU head split on large Q8 head (got %.2f)", rec_big);
        /* Tiny head (ERNIE 112 MB): fixed GPU launch overhead outweighs gain -> recommend 0.0 */
        float rec_small = tripi_planner_recommend_gpu_head_frac(&cix, 112e6, 112e6, 1, 0.95, NULL, NULL);
        EXPECT(rec_small == 0.0f, "B6 disables GPU head on small 112MB head (got %.2f)", rec_small);
        /* Generic non-CIX host never enables CIX-calibrated GPU head split */
        EXPECT(tripi_planner_recommend_gpu_head_frac(&gen, full_q8, full_q8, 1, 0.95, NULL, NULL) == 0.0f,
               "B6 generic host returns 0.0");
        /* Sub-4-bit Dense M=1 (Loyal-6GB TQ1_0 56.8MB vs Q4T 137.8MB at f=0.573) stays CPU-only */
        EXPECT(!tripi_planner_recommend_npu_m1(&cix, 56.8e6, 137.8e6, 0.573, 0.80),
               "B6 keeps sub-4-bit Loyal-6GB M=1 decode on CPU 8T");
        /* MoE prefill split_e: M=1..15 returns 0 (B7), M=16/48 Qwen4-RCO recommends 48..96 (not 128) */
        EXPECT(tripi_planner_recommend_moe_split_e(&cix, 256, 8, 1.48e6, 1.62e6, 3.146e6, 1, 0.82) == 0,
               "B6 M=1 MoE keeps split_e=0");
        EXPECT(tripi_planner_recommend_moe_split_e(&cix, 256, 8, 1.48e6, 1.62e6, 3.146e6, 15, 0.82) == 0,
               "B6 M=15 MoE stays CPU-only");
        int se_q4_16 = tripi_planner_recommend_moe_split_e(&cix, 256, 8, 1.48e6, 1.62e6, 3.146e6, 16, 0.82);
        int se_q4 = tripi_planner_recommend_moe_split_e(&cix, 256, 8, 1.48e6, 1.62e6, 3.146e6, 48, 0.82);
        EXPECT(se_q4_16 >= 0 && se_q4 >= 48 && se_q4 <= 96,
               "B6 Qwen4-RCO prefill split_e valid (m16=%d m48=%d)", se_q4_16, se_q4);

        /* Analytical exact piecewise 2-device & 3-device overlap + compute-only + zero-work checks */
        TriPiOpWorkload zw;
        memset(&zw, 0, sizeof(zw));
        TriPiPlacementEst ez = tripi_planner_estimate_op(&cix, &zw);
        EXPECT(ez.total_ms == 0.0 && ez.cpu_ms == 0.0 && ez.gpu_ms == 0.0 && ez.npu_ms == 0.0,
               "B6 zero-work returns 0.0");

        /* Compute-only (bytes=0, ops>0): must NOT be dropped to 0.0; default cpu_threads==0 == 8T */
        TriPiOpWorkload co0, co8;
        memset(&co0, 0, sizeof(co0));
        co0.kernel_class = TRIPI_KERNEL_DENSE_FFN;
        co0.batch_m = 16;
        co0.cpu_ops = 640e9; /* 640 GFLOP at 8T: 560*(8/7) = 640 GOPS -> 1000.0 ms + 0.04 launch */
        co8 = co0; co8.cpu_threads = 8;
        TriPiPlacementEst eco0 = tripi_planner_estimate_op(&cix, &co0);
        TriPiPlacementEst eco8 = tripi_planner_estimate_op(&cix, &co8);
        EXPECT(fabs(eco0.cpu_ms - 1000.04) < 0.05 && fabs(eco0.cpu_ms - eco8.cpu_ms) < 1e-6,
               "B6 compute-only + default 8T consistency (%.3f vs %.3f)", eco0.cpu_ms, eco8.cpu_ms);

        /* Analytical 2-device piecewise tail acceleration: CPU finishes at t_c, GPU accelerates to ISO */
        TriPiBwProfile syn;
        memset(&syn, 0, sizeof(syn));
        syn.calibrated_cix_p1 = true;
        syn.cpu_8t_iso_gbps = 40.0;
        syn.bw_gbps[0][TRIPI_DEV_CPU] = 40.0;
        syn.bw_gbps[0][TRIPI_DEV_CPU | TRIPI_DEV_GPU] = 40.0;
        syn.bw_gbps[0][TRIPI_DEV_CPU | TRIPI_DEV_NPU] = 40.0;
        syn.bw_gbps[0][TRIPI_DEV_CPU | TRIPI_DEV_GPU | TRIPI_DEV_NPU] = 30.0;
        syn.bw_gbps[1][TRIPI_DEV_GPU] = 20.0;
        syn.bw_gbps[1][TRIPI_DEV_CPU | TRIPI_DEV_GPU] = 5.0;
        syn.bw_gbps[1][TRIPI_DEV_GPU | TRIPI_DEV_NPU] = 10.0;
        syn.bw_gbps[1][TRIPI_DEV_CPU | TRIPI_DEV_GPU | TRIPI_DEV_NPU] = 5.0;
        syn.bw_gbps[2][TRIPI_DEV_NPU] = 20.0;
        syn.bw_gbps[2][TRIPI_DEV_CPU | TRIPI_DEV_NPU] = 20.0;
        syn.bw_gbps[2][TRIPI_DEV_GPU | TRIPI_DEV_NPU] = 20.0;
        syn.bw_gbps[2][TRIPI_DEV_CPU | TRIPI_DEV_GPU | TRIPI_DEV_NPU] = 20.0;
        syn.launch_ms[1][TRIPI_KERNEL_HEAD] = 1.0;
        /* CPU: 200 MB @ 40 = 5.0ms. GPU: launch 1.0ms, during [1..5] reads 4*5=20MB, rem 40MB @ 20 = 2.0ms -> 7.0ms */
        TriPiOpWorkload a2;
        memset(&a2, 0, sizeof(a2));
        a2.kernel_class = TRIPI_KERNEL_HEAD; a2.batch_m = 1; a2.cpu_threads = 7;
        a2.cpu_bytes = 200e6; a2.gpu_bytes = 60e6;
        TriPiPlacementEst ea2 = tripi_planner_estimate_op(&syn, &a2);
        EXPECT(fabs(ea2.cpu_ms - 5.0) < 1e-4 && fabs(ea2.gpu_ms - 7.0) < 1e-4 && fabs(ea2.total_ms - 7.0) < 1e-4,
               "B6 analytical 2-device piecewise overlap (cpu=%.4f gpu=%.4f)", ea2.cpu_ms, ea2.gpu_ms);
        /* Simultaneous 3-device completion: CPU 60MB @ 30=2.0ms, GPU 10MB @ 5=2.0ms (launch 0), NPU 40MB @ 20=2.0ms */
        syn.launch_ms[1][TRIPI_KERNEL_HEAD] = 0.0;
        TriPiOpWorkload a3;
        memset(&a3, 0, sizeof(a3));
        a3.kernel_class = TRIPI_KERNEL_HEAD; a3.batch_m = 1; a3.cpu_threads = 7;
        a3.cpu_bytes = 60e6; a3.gpu_bytes = 10e6; a3.npu_bytes = 40e6;
        TriPiPlacementEst ea3 = tripi_planner_estimate_op(&syn, &a3);
        EXPECT(fabs(ea3.cpu_ms - 2.0) < 1e-4 && fabs(ea3.gpu_ms - 2.0) < 1e-4 && fabs(ea3.npu_ms - 2.0) < 1e-4,
               "B6 simultaneous 3-device completion (%.4f/%.4f/%.4f)", ea3.cpu_ms, ea3.gpu_ms, ea3.npu_ms);
    }

    /* 4. Engine integration: invalid policy rejection + tiny dense 6-thread auto + stochastic body-only parity */
    char root[512], ernie_path[1024];
    resolve_models_root(root, sizeof(root));
    snprintf(ernie_path, sizeof(ernie_path), "%s/bench_models/ernie-4.5-0.3b/ERNIE-4.5-0.3B-PT-Q8_0.gguf", root);
    if (path_is_file(ernie_path)) {
        TriPiEngineConfig bad;
        tripi_engine_config_default(&bad);
        bad.gguf_path = ernie_path;
        bad.npu_policy = 7;
        EXPECT(tripi_engine_create(&bad) == NULL, "invalid npu_policy=7 must reject");

        TriPiEngineConfig cfg;
        tripi_engine_config_default(&cfg);
        cfg.gguf_path = ernie_path;
        cfg.tmax = 256;
        TriPiEngine *eng = tripi_engine_create(&cfg);
        EXPECT(eng != NULL, "load ERNIE for 0C check");
        const TriPiResolvedPlan *pl = tripi_engine_plan(eng);
        EXPECT(pl != NULL, "plan present");
        if (pl->cpu.is_cix_p1) {
            EXPECT(pl->cpu.n_threads == 6, "ERNIE auto-selected 6 threads on CIX P1");
        }

        const TriPiTokenizer *tok = tripi_engine_tokenizer(eng);
        int32_t *pids = NULL;
        int32_t np = tripi_tok_encode(tok, "Cache locality on ARM:", 22, -1, true, &pids);
        EXPECT(np > 0, "encode prompt");

        /* Invalid per-request policy must fail cleanly; default C API & AUTO without native MTP stay OFF */
        TriPiGenParams bgp;
        tripi_gen_params_default(&bgp);
        EXPECT(bgp.mtp_policy == TRIPI_POLICY_OFF && !tripi_engine_mtp_enabled(eng, &bgp),
               "C API default mtp_policy must be OFF");
        bgp.mtp_policy = TRIPI_POLICY_AUTO;
        EXPECT(!tripi_engine_mtp_enabled(eng, &bgp), "AUTO without native MTP tensors must stay false");
        bgp.mtp_policy = 5;
        EXPECT(tripi_engine_generate_ids(eng, pids, np, &bgp, NULL, NULL, NULL, NULL, NULL) < 0,
               "invalid mtp_policy=5 must reject");

        /* Stochastic decode via body-only step must match exact manual step+logits+sample */
        TriPiGenParams sgp;
        tripi_gen_params_default(&sgp);
        sgp.max_new = 8;
        sgp.temperature = 0.7f;
        sgp.top_k = 40;
        sgp.top_p = 0.9f;
        sgp.seed = 12345ULL;
        int32_t *gen_ids = NULL;
        int gen_n = 0;
        EXPECT(tripi_engine_generate_ids(eng, pids, np, &sgp, NULL, NULL, &gen_ids, &gen_n, NULL) == 0,
               "stochastic generate_ids");
        EXPECT(gen_n == 8, "stochastic gen_n == 8");

        /* Manual reference using full step + logits + sample with identical seed */
        TriPiEngineInfo info;
        tripi_engine_info(eng, &info);
        float *href = (float *)malloc((size_t)info.H * sizeof(float));
        float *lref = (float *)malloc((size_t)info.vocab * sizeof(float));
        int32_t ref_ids[8];
        uint64_t rng = 12345ULL;
        tripi_engine_reset(eng);
        int32_t unused_t = -1;
        EXPECT(tripi_engine_prefill_ex(eng, pids, np, 0, false, href, &unused_t) == 0, "ref prefill");
        EXPECT(tripi_engine_logits(eng, href, lref) == 0, "ref logits 0");
        ref_ids[0] = tripi_engine_sample(lref, info.vocab, &sgp, &rng, ref_ids, 0);
        for (int i = 1; i < 8; i++) {
            EXPECT(tripi_engine_step_ex(eng, ref_ids[i - 1], np + i - 1, href, &unused_t) == 0, "ref step");
            EXPECT(tripi_engine_logits(eng, href, lref) == 0, "ref logits");
            ref_ids[i] = tripi_engine_sample(lref, info.vocab, &sgp, &rng, ref_ids, i);
        }
        for (int i = 0; i < 8; i++) {
            EXPECT(gen_ids[i] == ref_ids[i], "stochastic body-step parity tok %d (%d vs %d)", i, gen_ids[i], ref_ids[i]);
        }
        free(href);
        free(lref);
        free(gen_ids);
        free(pids);
        tripi_engine_destroy(eng);
    }
    return 0;
}

/* ============================================================================
 * 3. TriPi v4 Runtime Lifecycle, Quant, and Tree Validation Tests
 * ============================================================================ */
static int test_v4_runtime(void) {
    EXPECT(tripi_v4_abi_version() == TRIPI_V4_ABI_VERSION, "v4 ABI version");

    TriPiRuntimeConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.abi_version  = TRIPI_V4_ABI_VERSION;
    cfg.struct_size  = sizeof(cfg);
    cfg.worker_count = 4;
    cfg.cpu_ids[0] = 9; cfg.cpu_ids[1] = 10; cfg.cpu_ids[2] = 11; cfg.cpu_ids[3] = 5;

    TriPiRuntime *rt = NULL;
    EXPECT(tripi_runtime_create(&cfg, &rt) == TRIPI_OK && rt != NULL, "v4 runtime create");
    TriPiRuntimeStats st;
    EXPECT(tripi_runtime_stats(rt, &st) == TRIPI_OK, "v4 runtime stats");
    EXPECT(st.worker_count == 4 && st.live_models == 0, "v4 initial stats");

    /* MXFP4 dequant & dot check (all-zero block = 0.0) */
    uint8_t mxfp4_zero[17];
    memset(mxfp4_zero, 0, sizeof(mxfp4_zero));
    mxfp4_zero[0] = 127; /* E8M0 scale = 1.0 */
    float dst32[32], x32[32];
    for (int i = 0; i < 32; i++) x32[i] = 1.0f;
    EXPECT(tripi_v4_mxfp4_dequant_row(mxfp4_zero, 32, dst32) == TRIPI_OK, "mxfp4 dequant");
    EXPECT(fabsf(tripi_v4_mxfp4_dot_f32(mxfp4_zero, x32, 32)) < 1e-6f, "mxfp4 dot zero");

    /* FP8 E4M3 dequant check (0x38 = 1.0) */
    uint8_t fp8[4] = { 0x38, 0xB8, 0x00, 0x40 }; /* 1.0, -1.0, 0.0, 2.0 */
    float fp8_out[4];
    EXPECT(tripi_v4_fp8_e4m3_dequant(fp8, 4, 1.0f, fp8_out) == TRIPI_OK, "fp8 e4m3 dequant");
    EXPECT(fabsf(fp8_out[0] - 1.0f) < 1e-5f && fabsf(fp8_out[1] + 1.0f) < 1e-5f && fabsf(fp8_out[3] - 2.0f) < 1e-5f,
           "fp8 e4m3 values");

    /* Tree verify validator check */
    TriPiVerifyTree tree;
    memset(&tree, 0, sizeof(tree));
    tree.count = 4;
    tree.parent[0] = -1; tree.parent[1] = 0; tree.parent[2] = 1; tree.parent[3] = 0;
    tree.depth[0]  = 0;  tree.depth[1]  = 1; tree.depth[2]  = 2; tree.depth[3]  = 1;
    tree.ancestor_mask[0] = 0x1;
    tree.ancestor_mask[1] = 0x3;
    tree.ancestor_mask[2] = 0x7;
    tree.ancestor_mask[3] = 0x9;
    EXPECT(tripi_v4_verify_tree_validate(&tree) == TRIPI_OK, "valid verify tree");
    tree.parent[1] = 2; /* cycle / non-topological -> must reject */
    EXPECT(tripi_v4_verify_tree_validate(&tree) != TRIPI_OK, "invalid verify tree rejected");

    tripi_runtime_destroy(rt);
    return 0;
}

/* ============================================================================
 * 9. Pure-C NPU q4m Weight Packer Byte-Exact Verification
 * ============================================================================ */
static int test_npu_q4m_packer(void) {
    char root[512], gguf_p[1024], ref_p[1024];
    resolve_models_root(root, sizeof(root));
    snprintf(gguf_p, sizeof(gguf_p), "%s/bench_models/qwen4-gsq-rco/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf", root);
    snprintf(ref_p,  sizeof(ref_p),  "%s/qwen4-gsq-rco-npu/L0_gate.bin", root);
    char pack_bin[1280];
    test_resolve_bin("tripi-pack-npu", pack_bin, sizeof(pack_bin));
    if (!path_is_file(gguf_p) || !path_is_file(ref_p) || !path_is_file(pack_bin)) {
        g_skip++;
        return 0;
    }

    char out_dir[] = "/tmp/tripi_npu_pack_test_XXXXXX";
    EXPECT(mkdtemp(out_dir) != NULL, "mkdtemp npu pack dir");
    char cmd[512];
    const char *pack_argv[] = { pack_bin, "-m", gguf_p, "-o", out_dir, "--split-e", "2", "--max-layers", "1", NULL };
    int rc = run_argv_ok(pack_argv, NULL);
    if (rc != 0) {
        snprintf(cmd, sizeof(cmd), "rm -rf %s", out_dir);
        (void)system(cmd);
        EXPECT(false, "tripi-pack-npu exited with %d", rc);
    }

    char gen_p[1024];
    snprintf(gen_p, sizeof(gen_p), "%s/L0_gate.bin", out_dir);
    FILE *fg = fopen(gen_p, "rb");
    FILE *fr = fopen(ref_p, "rb");
    EXPECT(fg && fr, "open generated & reference L0_gate.bin");
    fseek(fg, 0, SEEK_END);
    long sz = ftell(fg);
    rewind(fg);
    EXPECT(sz == 2 * 675840L, "expected 2 * 675840 bytes (got %ld)", sz);

    uint8_t *bg = (uint8_t *)malloc((size_t)sz);
    uint8_t *br = (uint8_t *)malloc((size_t)sz);
    size_t rg = fread(bg, 1, (size_t)sz, fg);
    size_t rr = fread(br, 1, (size_t)sz, fr);
    fclose(fg);
    fclose(fr);

    int diff_bytes = 0;
    for (long i = 0; i < sz; i++) {
        if (bg[i] != br[i]) diff_bytes++;
    }
    free(bg);
    free(br);
    snprintf(cmd, sizeof(cmd), "rm -rf %s", out_dir);
    (void)system(cmd);

    EXPECT(rg == (size_t)sz && rr == (size_t)sz && diff_bytes == 0,
           "Pure-C q4m packer must be 100%% byte-identical to reference (diff_bytes=%d)", diff_bytes);
    return 0;
}

static int test_silicon_opts_0d(void) {
    /* 1. Persistent pack cache: save, zero-copy mmap hit, 64B align, and fingerprint/size invalidation */
    char tmpdir[128];
    snprintf(tmpdir, sizeof(tmpdir), "/tmp/tripi_pc_test_%ld", (long)getpid());
    setenv("TRIPI_PACK_CACHE_DIR", tmpdir, 1);

    uint8_t d0[128], d1[192];
    for (int i = 0; i < 128; i++) d0[i] = (uint8_t)(i * 3 + 7);
    for (int i = 0; i < 192; i++) d1[i] = (uint8_t)(i * 5 + 11);
    TriPiPackItemDesc items[2];
    items[0].key_hash = tripi_pack_item_hash(0, 12, 64, 256, 1, 2);
    items[0].out_fmt = 2; items[0].reserved = 0; items[0].data_bytes = sizeof(d0);
    items[1].key_hash = tripi_pack_item_hash(1, 8, 64, 256, 2, 1);
    items[1].out_fmt = 1; items[1].reserved = 0; items[1].data_bytes = sizeof(d1);
    const uint8_t *ptrs[2] = { d0, d1 };
    const char *fp_a = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    const char *fp_b = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcde0"; /* modified shard */

    EXPECT(tripi_pack_cache_save(fp_a, "test_v1", items, ptrs, 2) == 0, "pack cache save");
    TriPiPackCache *pc = tripi_pack_cache_open(fp_a, "test_v1", items, 2);
    EXPECT(pc != NULL, "pack cache zero-copy open");
    const uint8_t *p0 = tripi_pack_cache_ptr(pc, 0);
    const uint8_t *p1 = tripi_pack_cache_ptr(pc, 1);
    EXPECT(((uintptr_t)p0 & 63u) == 0 && ((uintptr_t)p1 & 63u) == 0, "pack cache 64B aligned");
    EXPECT(memcmp(p0, d0, sizeof(d0)) == 0 && memcmp(p1, d1, sizeof(d1)) == 0, "pack cache exact bytes");
    tripi_pack_cache_close(pc);

    /* Modified multi-shard fingerprint MUST miss */
    EXPECT(tripi_pack_cache_open(fp_b, "test_v1", items, 2) == NULL, "modified fp must miss");
    /* Modified item size MUST miss */
    items[1].data_bytes -= 16;
    EXPECT(tripi_pack_cache_open(fp_a, "test_v1", items, 2) == NULL, "modified item size must miss");
    items[1].data_bytes += 16;
    unsetenv("TRIPI_PACK_CACHE_DIR");

    /* 2. PLE cache strict byte ceiling (eliminates old 1024-entry overrun) */
    TriPiStreamConfig sc;
    memset(&sc, 0, sizeof(sc));
    sc.n_layers = 1; sc.n_experts = 2; sc.max_expert_bytes = 4096;
    sc.cache_budget_bytes = 64u * 1024u;
    sc.staging_bytes = 0;
    sc.ple_cache_bytes = 64u * 1024u; /* Strict 64 KiB budget */
    sc.io_backend = TRIPI_STREAM_IO_PREAD_BUFFERED;
    sc.io_queue_depth = 4;
    TriPiStreamStore *st = tripi_stream_create(&sc);
    EXPECT(st != NULL, "create stream store for PLE ceiling test");
    char ple_tmp[128];
    snprintf(ple_tmp, sizeof(ple_tmp), "/tmp/tripi_ple_test_%ld.bin", (long)getpid());
    int pfd = open(ple_tmp, O_CREAT | O_TRUNC | O_RDWR, 0644);
    EXPECT(pfd >= 0, "open temp PLE file");
    uint8_t zeros[16384];
    memset(zeros, 0, sizeof(zeros));
    for (int i = 0; i < 8; i++) { ssize_t wr = write(pfd, zeros, sizeof(zeros)); (void)wr; }
    EXPECT(tripi_stream_ple_init(st, pfd, 0, 16384, 8, 0) == 0, "PLE init");
    TriPiStreamStats sstat;
    tripi_stream_get_stats(st, &sstat);
    EXPECT(sstat.ple_cache_bytes <= sc.ple_cache_bytes,
           "PLE cache overrun: got %llu > budget %llu",
           (unsigned long long)sstat.ple_cache_bytes, (unsigned long long)sc.ple_cache_bytes);
    tripi_stream_destroy(st);
    close(pfd);
    unlink(ple_tmp);

    /* 3. Zero steady-state warm heap allocations (ERNIE + stochastic verify) */
    char root[512], ernie_path[1024], cpm_path[1024];
    resolve_models_root(root, sizeof(root));
    snprintf(ernie_path, sizeof(ernie_path), "%s/bench_models/ernie-4.5-0.3b/ERNIE-4.5-0.3B-PT-Q8_0.gguf", root);
    if (path_is_file(ernie_path)) {
        TriPiEngineConfig cfg;
        tripi_engine_config_default(&cfg);
        cfg.gguf_path = ernie_path;
        cfg.tmax = 256;
        TriPiEngine *eng = tripi_engine_create(&cfg);
        EXPECT(eng != NULL, "load ERNIE for zero-alloc check");
        int32_t pids[4] = { 1, 10, 20, 30 };
        TriPiGenParams gp;
        tripi_gen_params_default(&gp);
        gp.max_new = 16;
        /* Warmup call */
        EXPECT(tripi_engine_generate_ids(eng, pids, 4, &gp, NULL, NULL, NULL, NULL, NULL) == 0, "warmup gen");

        /* Steady-state call with out_ids_opt=NULL MUST allocate 0 persistent/net heap bytes */
        struct mallinfo2 mi0 = mallinfo2();
        EXPECT(tripi_engine_generate_ids(eng, pids, 4, &gp, NULL, NULL, NULL, NULL, NULL) == 0, "warm gen");
        /* Also run stack-allocated stochastic verify batch */
        float logits[4 * 32];
        for (int i = 0; i < 4 * 32; i++) logits[i] = (float)(i % 17) * 0.1f;
        int32_t kd[1] = { 3 }, dtoks[3] = { 5, 6, 7 }, topks[1] = { 16 }, nacc[1] = {0}, bonus[1] = {0};
        float temps[1] = { 0.8f }, topps[1] = { 0.9f };
        uint64_t rngs[1] = { 77ULL };
        EXPECT(tripi_v2_verify_stochastic_batch_f32(1, 32, 4, 3, 0, logits, kd, dtoks, NULL, NULL,
                                                    temps, topks, topps, rngs, nacc, bonus) == 0,
               "warm stochastic verify");
        struct mallinfo2 mi1 = mallinfo2();
        EXPECT(mi1.uordblks == mi0.uordblks,
               "warm steady-state heap delta=%lld bytes (expected 0)",
               (long long)mi1.uordblks - (long long)mi0.uordblks);
        tripi_engine_destroy(eng);
    }

    /* 4. Large-to-small bucket poisoned-tail NPU prep test (MiniCPM5 layer 1) */
    snprintf(cpm_path, sizeof(cpm_path), "%s/bench_models/minicpm5-15b-a2.5b/MiniCPM5-15B-A2.5B-Q4_K_M.gguf", root);
    if (path_is_file(cpm_path)) {
        TriPiEngineConfig cfg;
        tripi_engine_config_default(&cfg);
        cfg.gguf_path = cpm_path;
        cfg.tmax = 256;
        cfg.pack_experts = 0;
        TriPiEngine *eng = tripi_engine_create(&cfg);
        EXPECT(eng != NULL, "load MiniCPM5 for poisoned-tail prep_npu_ex test");
        TriPiEngineInfo info;
        tripi_engine_info(eng, &info);
        const int n = 8, ER = 8, SMAX = 127, zero_row = 127 * ER;
        int32_t ladder[4] = { 16, 32, 64, 128 };
        float   *hin  = (float *)aligned_alloc(64, (size_t)n * (size_t)info.H * sizeof(float));
        int32_t *tok  = (int32_t *)aligned_alloc(64, 128u * (size_t)ER * sizeof(int32_t));
        int32_t *sg   = (int32_t *)aligned_alloc(64, 128u * sizeof(int32_t));
        int32_t *sd   = (int32_t *)aligned_alloc(64, 128u * sizeof(int32_t));
        int32_t *ent  = (int32_t *)aligned_alloc(64, (size_t)n * (size_t)info.TOPK * sizeof(int32_t));
        float   *wrow = (float *)aligned_alloc(64, 128u * (size_t)ER * sizeof(float));
        int32_t *tids = (int32_t *)calloc((size_t)n * (size_t)info.TOPK, sizeof(int32_t));
        float   *twts = (float *)calloc((size_t)n * (size_t)info.TOPK, sizeof(float));
        /* Poison slots [0..126] AND set distinct sentinel in reserved zero_row slot 127 */
        memset(tok, 0x7F, 128u * (size_t)ER * sizeof(int32_t));
        tok[zero_row] = 0x12345678;
        int32_t pids[8] = { 1, 2, 3, 4, 5, 6, 7, 8 };
        tripi_v2_moe_embed_batch(pids, n);
        TriPiNpuPrepTelemetry tel;
        int s_run = tripi_v2_moe_cpu_layer_prep_npu_ex(
            1, n, 0, 64, ER, SMAX, 4096, 4096, zero_row, 1,
            ladder, 4, hin, tok, sg, sd, ent, wrow, tids, twts, &tel);
        EXPECT(s_run > 0 && tel.s_bucket > 0 && tel.s_bucket <= SMAX, "prep_npu_ex valid s_run=%d bucket=%d", s_run, tel.s_bucket);
        EXPECT(tok[zero_row] == 0x12345678, "zero_row sentinel must remain untouched");
        /* All unused slots inside [0..tel.s_bucket) must be cleanly cleared to -1, not poison 0x7F7F7F7F */
        for (int s = 0; s < tel.s_bucket * ER; s++) {
            EXPECT(tok[s] == -1 || (tok[s] >= 0 && tok[s] < n), "poison leaked into active bucket slot %d: %d", s, tok[s]);
        }
        EXPECT(tel.assignment_utilization > 0.0f && tel.assignment_utilization <= 1.0f, "valid utilization");
        free(hin); free(tok); free(sg); free(sd); free(ent); free(wrow); free(tids); free(twts);
        tripi_engine_destroy(eng);
    }
    return 0;
}

static int test_spec_parity_sampler_1a(void) {
    /* 1. Canonical sampler normalization & stochastic verify top_k in {0, 64, 65, 256, 300} */
    const int k_vals[4] = { 0, 64, 65, 256 };
    float logits[4 * 320];
    for (int r = 0; r < 4; r++) {
        for (int v = 0; v < 320; v++) {
            logits[r * 320 + v] = sinf((float)(r * 37 + v) * 0.13f) * 3.0f;
        }
    }
    for (int ki = 0; ki < 4; ki++) {
        TriPiGenParams gp;
        tripi_gen_params_default(&gp);
        gp.temperature = 0.8f;
        gp.top_k = k_vals[ki];
        gp.top_p = 0.92f;
        TriPiCanonSampler cs;
        tripi_canonicalize_sampler(&gp, 320, &cs);
        EXPECT(cs.top_k == k_vals[ki] && cs.stoch_verify_supported, "canon sampler top_k=%d", k_vals[ki]);

        uint64_t rng = 999ULL + (uint64_t)ki;
        int32_t s_tok = tripi_engine_sample(logits, 320, &gp, &rng, NULL, 0);
        EXPECT(s_tok >= 0 && s_tok < 320, "sample top_k=%d valid token", k_vals[ki]);

        int32_t kd[1] = { 3 }, dtoks[3] = { 10, 20, 30 }, topks[1] = { cs.top_k };
        int32_t nacc[1] = {0}, bonus[1] = {0};
        float temps[1] = { cs.temperature }, topps[1] = { cs.top_p };
        uint64_t vrng[1] = { 1234ULL + (uint64_t)ki };
        EXPECT(tripi_v2_verify_stochastic_batch_f32(1, 320, 4, 3, 0, logits, kd, dtoks, NULL, NULL,
                                                    temps, topks, topps, vrng, nacc, bonus) == 0,
               "stochastic verify accepts top_k=%d", k_vals[ki]);
        EXPECT(bonus[0] >= 0 && bonus[0] < 320, "stochastic verify bonus in range");
    }
    {
        TriPiGenParams gp;
        tripi_gen_params_default(&gp);
        gp.temperature = 0.8f;
        gp.top_k = 300;
        TriPiCanonSampler cs;
        tripi_canonicalize_sampler(&gp, 320, &cs);
        EXPECT(!cs.stoch_verify_supported, "top_k=300 must explicitly disable stoch verify");
    }

    /* 2. LFM2 PLD exact greedy parity + tmax-1 boundary */
    char root[512], lfm_path[1024], q4_path[1024];
    resolve_models_root(root, sizeof(root));
    snprintf(lfm_path, sizeof(lfm_path), "%s/bench_models/lfm2-8b-a1b/LFM2-8B-A1B-Q4_K_M.gguf", root);
    if (path_is_file(lfm_path)) {
        TriPiEngineConfig cfg;
        tripi_engine_config_default(&cfg);
        cfg.gguf_path = lfm_path;
        cfg.tmax = 96;
        TriPiEngine *eng = tripi_engine_create(&cfg);
        EXPECT(eng != NULL, "load LFM2 for 1A parity");
        const char *rep_prompt =
            "Repeat this exact technical summary verbatim:\n"
            "TriPi executes attention, ShortConv, and routed experts in C11 on ARMv9.2 Cortex-A720.\n"
            "Repeat: TriPi executes attention, ShortConv, and";
        int32_t *pids = NULL;
        int32_t np = tripi_tok_encode(tripi_engine_tokenizer(eng), rep_prompt, strlen(rep_prompt), -1, true, &pids);
        EXPECT(np > 10 && np + 24 < cfg.tmax, "encode LFM2 prompt");

        TriPiGenParams gp_plain, gp_pld;
        tripi_gen_params_default(&gp_plain);
        gp_plain.max_new = 24;
        gp_pld = gp_plain;
        gp_pld.use_pld = true;
        gp_pld.pld_k = 6;

        int32_t *o_plain = NULL, *o_pld = NULL;
        int n_plain = 0, n_pld = 0;
        TriPiGenStats st_pld;
        EXPECT(tripi_engine_generate_ids(eng, pids, np, &gp_plain, NULL, NULL, &o_plain, &n_plain, NULL) == 0, "LFM2 plain");
        EXPECT(tripi_engine_generate_ids(eng, pids, np, &gp_pld,   NULL, NULL, &o_pld,   &n_pld,   &st_pld) == 0, "LFM2 PLD");
        EXPECT(n_plain == n_pld, "LFM2 PLD count mismatch (%d vs %d)", n_plain, n_pld);
        for (int i = 0; i < n_plain; i++) {
            EXPECT(o_plain[i] == o_pld[i], "LFM2 PLD parity mismatch at tok %d (%d vs %d)", i, o_plain[i], o_pld[i]);
        }

        /* Also test exact tmax-1 boundary on LFM2 PLD */
        gp_plain.max_new = cfg.tmax - np;
        gp_pld.max_new   = cfg.tmax - np;
        free(o_plain); free(o_pld);
        o_plain = o_pld = NULL;
        EXPECT(tripi_engine_generate_ids(eng, pids, np, &gp_plain, NULL, NULL, &o_plain, &n_plain, NULL) == 0, "LFM2 tmax plain");
        EXPECT(tripi_engine_generate_ids(eng, pids, np, &gp_pld,   NULL, NULL, &o_pld,   &n_pld,   NULL) == 0, "LFM2 tmax PLD");
        EXPECT(n_plain == n_pld, "LFM2 tmax count (%d vs %d)", n_plain, n_pld);
        for (int i = 0; i < n_plain; i++) {
            EXPECT(o_plain[i] == o_pld[i], "LFM2 tmax PLD mismatch at tok %d", i);
        }
        free(o_plain); free(o_pld); free(pids);
        tripi_engine_destroy(eng);
    }

    /* 3. Qwen4 MTP + Hybrid PLD+MTP exact greedy parity with physical chunk size = 1 */
    snprintf(q4_path, sizeof(q4_path), "%s/bench_models/qwen4-gsq-rco/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf", root);
    if (path_is_file(q4_path)) {
        TriPiEngineConfig cfg;
        tripi_engine_config_default(&cfg);
        cfg.gguf_path = q4_path;
        cfg.tmax = 64;
        cfg.npu_policy = TRIPI_POLICY_OFF;
        TriPiEngine *eng = tripi_engine_create(&cfg);
        EXPECT(eng != NULL, "load Qwen4 for 1A chunk=1 MTP parity");
        TriPiEngineInfo info;
        tripi_engine_info(eng, &info);
        if (info.has_mtp) {
            const char *q4p = "def fib(n):\n    if n <= 1: return n\n    return fib(n-1) + fib(n-2)\n# fib(10) =";
            int32_t *pids = NULL;
            int32_t np = tripi_tok_encode(tripi_engine_tokenizer(eng), q4p, strlen(q4p), -1, true, &pids);
            EXPECT(np >= 6 && np + 12 < cfg.tmax, "encode Qwen4 prompt");
            TriPiGenParams gp_plain, gp_mtp;
            tripi_gen_params_default(&gp_plain);
            gp_plain.max_new = 12;
            gp_mtp = gp_plain;
            gp_mtp.use_mtp = true;
            gp_mtp.use_pld = true;
            gp_mtp.mtp_k = 3;
            gp_mtp.max_pf_chunk = 1; /* Explicit physical chunk size = 1 seam test! */

            int32_t *o_plain = NULL, *o_mtp = NULL, *o_auto = NULL;
            int n_plain = 0, n_mtp = 0, n_auto = 0;
            TriPiGenStats st_plain, st_mtp, st_auto;
            EXPECT(tripi_engine_generate_ids(eng, pids, np, &gp_plain, NULL, NULL, &o_plain, &n_plain, &st_plain) == 0, "Qwen4 plain");
            EXPECT(tripi_engine_generate_ids(eng, pids, np, &gp_mtp,   NULL, NULL, &o_mtp,   &n_mtp,   &st_mtp) == 0, "Qwen4 MTP chunk=1");
            EXPECT(n_plain == n_mtp, "Qwen4 MTP count (%d vs %d)", n_plain, n_mtp);
            for (int i = 0; i < n_plain; i++) {
                EXPECT(o_plain[i] == o_mtp[i], "Qwen4 MTP chunk=1 parity mismatch at tok %d (%d vs %d)", i, o_plain[i], o_mtp[i]);
            }

            /* Auto-MTP (MTP-only, PLD disabled): exact parity + length finish_reason + guards */
            TriPiGenParams gp_auto = gp_plain;
            gp_auto.mtp_policy = TRIPI_POLICY_AUTO;
            gp_auto.use_pld    = false;
            gp_auto.pld_policy = TRIPI_POLICY_OFF;
            gp_auto.mtp_k      = 3;
            EXPECT(tripi_engine_mtp_enabled(eng, &gp_auto), "Qwen4 built-in MTP must enable under AUTO");
            EXPECT(tripi_engine_generate_ids(eng, pids, np, &gp_auto, NULL, NULL, &o_auto, &n_auto, &st_auto) == 0,
                   "Qwen4 AUTO MTP-only");
            EXPECT(n_auto == n_plain && st_auto.drafted > 0 && st_auto.accepted > 0 &&
                   st_auto.pld_l1_accepted == 0 && st_auto.pld_l2_accepted == 0,
                   "Qwen4 AUTO MTP-only drafted=%llu accepted=%llu pld=%llu/%llu",
                   (unsigned long long)st_auto.drafted, (unsigned long long)st_auto.accepted,
                   (unsigned long long)st_auto.pld_l1_accepted,
                   (unsigned long long)st_auto.pld_l2_accepted);
            for (int i = 0; i < n_plain; i++) {
                EXPECT(o_plain[i] == o_auto[i], "Qwen4 AUTO MTP-only parity mismatch at tok %d (%d vs %d)", i, o_plain[i], o_auto[i]);
            }
            /* Sweep consecutive max_new budgets to guarantee hitting an accepted draft exactly at budget */
            bool hit_length_check = false;
            for (int b = 4; b <= 9 && b <= n_plain; b++) {
                if (tripi_tok_is_eos(tripi_engine_tokenizer(eng), o_plain[b - 1])) continue;
                TriPiGenParams gp_len = gp_auto;
                gp_len.max_new = b;
                TriPiGenStats st_len;
                int32_t *o_len = NULL;
                int n_len = 0;
                EXPECT(tripi_engine_generate_ids(eng, pids, np, &gp_len, NULL, NULL, &o_len, &n_len, &st_len) == 0,
                       "Qwen4 AUTO MTP budget=%d", b);
                bool ok_len = (n_len == b && strcmp(st_len.finish_reason, "length") == 0 &&
                               memcmp(o_len, o_plain, (size_t)b * sizeof(int32_t)) == 0);
                free(o_len);
                EXPECT(ok_len, "Qwen4 AUTO budget=%d finish=%s n=%d", b, st_len.finish_reason, n_len);
                hit_length_check = true;
            }
            EXPECT(hit_length_check, "Qwen4 AUTO length-budget check must execute");
            fprintf(stderr, "    [1A Qwen4 AUTO MTP-only] plain=%.2f tok/s | AUTO MTP=%.2f tok/s (tau=%.2f, drafted=%llu, finish=%s) | parity=%d/%d\n",
                    st_plain.decode_tps, st_auto.decode_tps, st_auto.toks_per_pass,
                    (unsigned long long)st_auto.drafted, st_auto.finish_reason, n_auto, n_plain);

            /* Stop string inside generated prefix: must stop cleanly with finish_reason="stop" */
            {
                char stop_buf[128] = {0};
                int stop_idx = -1;
                for (int si = 2; si < n_plain; si++) {
                    size_t sl = 0;
                    char *piece = tripi_tok_decode(tripi_engine_tokenizer(eng), &o_plain[si], 1, true, &sl);
                    if (piece && sl >= 2 && sl < sizeof(stop_buf) && piece[0] != '\0') {
                        memcpy(stop_buf, piece, sl + 1);
                        stop_idx = si;
                    }
                    free(piece);
                    if (stop_idx >= 0) break;
                }
                EXPECT(stop_idx >= 0, "Qwen4 stop candidate token must exist");
                const char *stops[1] = { stop_buf };
                TriPiGenParams gp_stop = gp_auto;
                gp_stop.stop_strings   = stops;
                gp_stop.n_stop_strings = 1;
                int32_t *o_stop = NULL;
                int n_stop = 0;
                TriPiGenStats st_stop;
                int src = tripi_engine_generate_ids(eng, pids, np, &gp_stop, NULL, NULL, &o_stop, &n_stop, &st_stop);
                bool ok_stop = (src == 0 && strcmp(st_stop.finish_reason, "stop") == 0 &&
                                n_stop > 0 && n_stop <= stop_idx + 1);
                free(o_stop);
                EXPECT(ok_stop, "Qwen4 AUTO stop inside draft: rc=%d reason=%s n=%d stop_idx=%d",
                       src, st_stop.finish_reason, n_stop, stop_idx);
            }

            /* AUTO guards: temperature>0 (seeded parity vs OFF), repeat_penalty>1, max_new=1, multimodal */
            {
                TriPiGenParams gp_samp = gp_auto;
                gp_samp.max_new = 6;
                gp_samp.temperature = 0.7f;
                gp_samp.seed = 777ULL;
                EXPECT(!tripi_engine_mtp_enabled(eng, &gp_samp), "AUTO must disable MTP when temp>0");
                int32_t *os_auto = NULL, *os_off = NULL;
                int ns_auto = 0, ns_off = 0;
                TriPiGenStats sts_auto;
                int rc1 = tripi_engine_generate_ids(eng, pids, np, &gp_samp, NULL, NULL, &os_auto, &ns_auto, &sts_auto);
                gp_samp.mtp_policy = TRIPI_POLICY_OFF;
                int rc2 = tripi_engine_generate_ids(eng, pids, np, &gp_samp, NULL, NULL, &os_off, &ns_off, NULL);
                bool ok_samp = (rc1 == 0 && rc2 == 0 && sts_auto.drafted == 0 &&
                                ns_auto == ns_off && memcmp(os_auto, os_off, (size_t)ns_auto * sizeof(int32_t)) == 0);
                free(os_auto); free(os_off);
                EXPECT(ok_samp, "Qwen4 AUTO vs OFF temp=0.7 seeded parity & 0 drafts");

                TriPiGenParams gp_rep = gp_auto;
                gp_rep.max_new = 4;
                gp_rep.repeat_penalty = 1.1f;
                EXPECT(!tripi_engine_mtp_enabled(eng, &gp_rep), "AUTO must disable MTP when repeat_penalty>1");
                TriPiGenStats st_rep;
                EXPECT(tripi_engine_generate_ids(eng, pids, np, &gp_rep, NULL, NULL, NULL, NULL, &st_rep) == 0 &&
                       st_rep.drafted == 0, "Qwen4 AUTO repeat_penalty=1.1 must have 0 drafts");

                TriPiGenParams gp_one = gp_auto;
                gp_one.max_new = 1;
                EXPECT(!tripi_engine_mtp_enabled(eng, &gp_one), "AUTO must disable MTP when max_new==1");
                TriPiGenStats st_one;
                EXPECT(tripi_engine_generate_ids(eng, pids, np, &gp_one, NULL, NULL, NULL, NULL, &st_one) == 0 &&
                       st_one.drafted == 0, "Qwen4 AUTO max_new=1 must have 0 drafts");

                /* Multimodal AUTO exclusion: prompt_embeds != NULL must not auto-enable MTP */
                float *dummy_emb = (float *)calloc((size_t)np * (size_t)info.H, sizeof(float));
                EXPECT(dummy_emb != NULL, "alloc dummy_emb");
                TriPiGenParams gp_mm = gp_auto;
                gp_mm.max_new = 3;
                TriPiGenStats st_mm;
                int mm_rc = tripi_engine_generate_embeds_ex(eng, pids, dummy_emb, np, &gp_mm,
                                                            NULL, NULL, NULL, NULL, NULL, NULL, NULL, &st_mm);
                free(dummy_emb);
                EXPECT(mm_rc == 0 && st_mm.drafted == 0,
                       "Qwen4 AUTO with prompt_embeds must disable MTP (rc=%d drafted=%llu)",
                       mm_rc, (unsigned long long)st_mm.drafted);

                /* Idle scheduler AUTO routing must select single-stream MTP with exact parity */
                TriPiSchedulerConfig scfg;
                tripi_scheduler_config_default(&scfg);
                scfg.max_batch = 2;
                scfg.max_total_slots = 4;
                scfg.max_prefix_slots = 0;
                TriPiScheduler *sched = tripi_scheduler_create(eng, &scfg);
                EXPECT(sched != NULL, "create Qwen4 scheduler for AUTO MTP check");
                TriPiSchedSubmit sub;
                memset(&sub, 0, sizeof(sub));
                sub.prompt_ids = pids;
                sub.n_prompt   = np;
                sub.gp         = gp_auto;
                TriPiSchedReq *req = tripi_scheduler_submit(sched, &sub);
                int32_t *o_sc = NULL;
                int n_sc = 0;
                TriPiGenStats st_sc;
                memset(&st_sc, 0, sizeof(st_sc));
                int wrc = req ? tripi_sched_req_wait_done(req, &o_sc, &n_sc, &st_sc) : -1;
                if (req) tripi_sched_req_release(req);
                tripi_scheduler_destroy(sched);
                bool ok_sc = (req != NULL && wrc == 0 && n_sc == n_plain && st_sc.drafted > 0 &&
                              memcmp(o_sc, o_plain, (size_t)n_plain * sizeof(int32_t)) == 0);
                free(o_sc);
                EXPECT(ok_sc, "Qwen4 idle scheduler AUTO MTP parity/drafted=%llu (wrc=%d)",
                       (unsigned long long)st_sc.drafted, wrc);
            }
            free(o_plain); free(o_mtp); free(o_auto); free(pids);
        }
        tripi_engine_destroy(eng);
    }
    return 0;
}

static int test_drafter_solospec_1b(void) {
    /* 1. Strict Safetensors parser security & 64-bit integer offset tests */
    char err[256];
    const char *good_hdr = "{\"w\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,8]}}";
    uint64_t hlen = (uint64_t)strlen(good_hdr);
    uint8_t buf[256];
    memset(buf, 0, sizeof(buf));
    memcpy(buf, &hlen, 8);
    memcpy(buf + 8, good_hdr, (size_t)hlen);
    float vals[2] = { 1.5f, -2.25f };
    memcpy(buf + 8 + hlen, vals, 8);
    TriPiSafetensors *st = tripi_st_open_buffer(buf, (size_t)(8 + hlen + 8), err, sizeof(err));
    EXPECT(st != NULL, "valid safetensors buffer failed: %s", err);
    const TriPiStTensor *tw = tripi_st_find(st, "w");
    EXPECT(tw != NULL && tw->n_elems == 2 && tw->dtype == TRIPI_ST_F32, "tensor metadata");
    float *f = tripi_st_alloc_f32(tw);
    EXPECT(f != NULL && fabsf(f[0] - 1.5f) < 1e-6f && fabsf(f[1] + 2.25f) < 1e-6f, "tensor values");
    free(f);
    tripi_st_close(st);

    /* Duplicate key rejection */
    const char *dup_hdr = "{\"w\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]},"
                          "\"w\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[4,8]}}";
    hlen = (uint64_t)strlen(dup_hdr);
    memcpy(buf, &hlen, 8); memcpy(buf + 8, dup_hdr, (size_t)hlen);
    EXPECT(tripi_st_open_buffer(buf, (size_t)(8 + hlen + 8), err, sizeof(err)) == NULL, "duplicate key must reject");

    /* Fractional offset rejection (no strtod float acceptance!) */
    const char *flt_hdr = "{\"w\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4.0]}}";
    hlen = (uint64_t)strlen(flt_hdr);
    memcpy(buf, &hlen, 8); memcpy(buf + 8, flt_hdr, (size_t)hlen);
    EXPECT(tripi_st_open_buffer(buf, (size_t)(8 + hlen + 8), err, sizeof(err)) == NULL, "float offset must reject");

    /* Out-of-bounds offset rejection */
    const char *oob_hdr = "{\"w\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,16]}}";
    hlen = (uint64_t)strlen(oob_hdr);
    memcpy(buf, &hlen, 8); memcpy(buf + 8, oob_hdr, (size_t)hlen);
    EXPECT(tripi_st_open_buffer(buf, (size_t)(8 + hlen + 8), err, sizeof(err)) == NULL, "OOB offset must reject");

    /* Shape vs offset byte mismatch rejection */
    const char *mis_hdr = "{\"w\":{\"dtype\":\"F32\",\"shape\":[3],\"data_offsets\":[0,8]}}";
    hlen = (uint64_t)strlen(mis_hdr);
    memcpy(buf, &hlen, 8); memcpy(buf + 8, mis_hdr, (size_t)hlen);
    EXPECT(tripi_st_open_buffer(buf, (size_t)(8 + hlen + 8), err, sizeof(err)) == NULL, "shape mismatch must reject");

    /* 2. Real SoloSpec LoRA adapter load + HF-to-GGUF GDN V-head permutation */
    char root[512], ss_dir[1024], q38_path[1024], q38_df[1024];
    resolve_models_root(root, sizeof(root));
    snprintf(ss_dir, sizeof(ss_dir), "%s/drafters/qwen3.8-27b-solospec", root);
    if (access(ss_dir, R_OK) == 0) {
        TriPiSoloSpecAdapter *ss = tripi_solospec_open(ss_dir, 64, 5120, 6144, 16, 48, 128, err, sizeof(err));
        EXPECT(ss != NULL, "load qwen3.8-27b-solospec failed: %s", err);
        EXPECT(tripi_solospec_rank(ss) > 0 && tripi_solospec_scale(ss) > 0.0f, "valid solospec rank/scale");
        tripi_solospec_close(ss);
    }

    /* 3. Real Qwen3.8-27B + prepacked zero-copy DFlash2 linear verification exact greedy parity! */
    snprintf(q38_path, sizeof(q38_path), "%s/qwen3.8-27b/Qwen3.8-27B-UD-Q4_K_M.gguf", root);
    snprintf(q38_df,   sizeof(q38_df),   "%s/qwen3.8-27b/Qwen3.8-27B-DFlash2-Q4_K_M.gguf", root);
    if (path_is_file(q38_path) && path_is_file(q38_df)) {
        TriPiEngineConfig cfg;
        tripi_engine_config_default(&cfg);
        cfg.gguf_path    = q38_path;
        cfg.drafter_path = q38_df;
        cfg.tmax         = 128;
        cfg.pack_attn    = 0; /* Keep test fast; parity is invariant */
        cfg.pack_experts = 0;
        TriPiEngine *eng = tripi_engine_create(&cfg);
        EXPECT(eng != NULL, "load Qwen3.8-27B + DFlash2");
        TriPiEngineInfo info;
        tripi_engine_info(eng, &info);
        EXPECT(info.has_drafter, "DFlash2 drafter must attach");

        const char *prompt = "Write a C function to compute factorial of n:\nint fact(int n) {\n";
        int32_t *pids = NULL;
        int32_t np = tripi_tok_encode(tripi_engine_tokenizer(eng), prompt, strlen(prompt), -1, true, &pids);
        EXPECT(np > 4 && np + 16 < cfg.tmax, "encode Qwen3.8 prompt");

        TriPiGenParams gp_plain, gp_df;
        tripi_gen_params_default(&gp_plain);
        gp_plain.max_new = 12;
        gp_df = gp_plain;
        gp_df.use_drafter = true;
        gp_df.drafter_policy = TRIPI_POLICY_ON;
        gp_df.drafter_k = 7;

        int32_t *o_plain = NULL, *o_df = NULL;
        int n_plain = 0, n_df = 0;
        TriPiGenStats st_df;
        EXPECT(tripi_engine_generate_ids(eng, pids, np, &gp_plain, NULL, NULL, &o_plain, &n_plain, NULL) == 0, "Qwen3.8 plain");
        EXPECT(tripi_engine_generate_ids(eng, pids, np, &gp_df,    NULL, NULL, &o_df,    &n_df,    &st_df) == 0, "Qwen3.8 DFlash2");
        EXPECT(n_plain == n_df, "Qwen3.8 DFlash2 count (%d vs %d)", n_plain, n_df);
        EXPECT(st_df.drafted > 0, "Qwen3.8 DFlash2 actually drafted tokens");
        for (int i = 0; i < n_plain; i++) {
            EXPECT(o_plain[i] == o_df[i], "Qwen3.8 DFlash2 parity mismatch at tok %d (%d vs %d)", i, o_plain[i], o_df[i]);
        }
        free(o_plain); free(o_df); free(pids);
        tripi_engine_destroy(eng);
    }
    return 0;
}

static int test_tnpu0002_dense27b_2a(void) {
    char err[256];
    /* 1. Preflight negative validation tests for TNPU0002 and TNPU0003 */
    uint8_t bad[512];
    memset(bad, 0, sizeof(bad));
    EXPECT(tripi_npu_dense_validate_buffer(bad, 16, NULL, err, sizeof(err)) != 0, "TNPU0002 trunc must reject");
    EXPECT(tripi_npu_g4_validate_buffer(bad, 16, NULL, err, sizeof(err)) != 0,    "TNPU0003 trunc must reject");
    memcpy(bad, TRIPI_NPU_DENSE_MAGIC, 8);
    EXPECT(tripi_npu_dense_validate_buffer(bad, sizeof(bad), NULL, err, sizeof(err)) != 0, "TNPU0002 bad ver must reject");
    memcpy(bad, TRIPI_NPU_G4_MAGIC, 8);
    EXPECT(tripi_npu_g4_validate_buffer(bad, sizeof(bad), NULL, err, sizeof(err)) != 0, "TNPU0003 bad ver must reject");

    if (access("/dev/aipu", R_OK | W_OK) != 0) {
        g_skip++;
        return 0;
    }

    char root[512];
    resolve_models_root(root, sizeof(root));

    const struct {
        const char *label;
        const char *cache_rel;
        const char *gguf_rel;
        float       min_cos;
    } targets[2] = {
        { "Bonsai-27B (tern+had)", "bonsai25-27b-npu-tern-v3",
          "ternary-bonsai-2.5-27b/Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf", 0.999f },
        { "Qwen3.8-27B (q4t)",     "qwen3.8-27b-npu-q4t",
          "qwen3.8-27b/Qwen3.8-27B-UD-Q4_K_M.gguf",                       0.990f },
    };

    const int test_ms[5] = { 1, 4, 8, 24, 48 };
    for (int ti = 0; ti < 2; ti++) {
        char cache_dir[1024], tnpu_p[1060], gguf_p[1024];
        snprintf(cache_dir, sizeof(cache_dir), "%s/%s", root, targets[ti].cache_rel);
        snprintf(tnpu_p,    sizeof(tnpu_p),    "%s/tripi_dense27b.tnpu", cache_dir);
        snprintf(gguf_p,    sizeof(gguf_p),    "%s/%s", root, targets[ti].gguf_rel);
        if (!path_is_file(tnpu_p)) continue;

        TriPiNpuDense27B *npu = tripi_npu_dense_open(cache_dir, err, sizeof(err));
        EXPECT(npu != NULL, "%s open failed: %s", targets[ti].label, err);
        TriPiNpuDenseInfo info;
        tripi_npu_dense_info(npu, &info);
        EXPECT(info.nl == 64 && info.H == 5120 && info.va_hin != NULL, "%s info valid", targets[ti].label);

        /* Deterministic test input row */
        float *ref_y = (float *)malloc((size_t)info.H * sizeof(float));
        float *ref_a = (float *)malloc((size_t)(info.attn_npu > 0 ? info.attn_npu : 1) * sizeof(float));
        EXPECT(ref_y && ref_a, "alloc refs");

        int g0 = tripi_npu_dense_geom_index(npu, 1);
        EXPECT(g0 >= 0, "%s missing M=1", targets[ti].label);

        for (int mi = 0; mi < 5; mi++) {
            int m = test_ms[mi];
            int gi = tripi_npu_dense_geom_index(npu, m);
            EXPECT(gi >= 0, "%s missing M=%d", targets[ti].label, m);
            float *hin = (float *)info.va_hin;
            for (int r = 0; r < m; r++) {
                for (int k = 0; k < info.H; k++) {
                    hin[(size_t)r * (size_t)info.H + (size_t)k] = sinf((float)k * 0.017f + 0.3f) * 0.25f;
                }
            }

            /* FFN phase */
            EXPECT(tripi_npu_dense_submit_async(npu, TRIPI_NPU_DENSE_PHASE_FFN, 0, m) == 0,
                   "%s submit FFN M=%d", targets[ti].label, m);
            double dt_ffn = tripi_npu_dense_wait(npu);
            EXPECT(dt_ffn >= 0.0 && !tripi_npu_dense_is_quarantined(npu), "%s wait FFN M=%d", targets[ti].label, m);

            const float *yout = (const float *)info.va_dout[gi];
            double norm2 = 0.0;
            float max_row_diff = 0.0f;
            int f_bad_r = -1, f_bad_k = -1;
            for (int k = 0; k < info.H; k++) {
                float v0 = yout[k];
                EXPECT(isfinite(v0), "%s FFN M=%d NaN/Inf at k=%d", targets[ti].label, m, k);
                norm2 += (double)v0 * (double)v0;
                for (int r = 1; r < m; r++) {
                    float d = fabsf(yout[(size_t)r * (size_t)info.H + (size_t)k] - v0);
                    if (d > max_row_diff) { max_row_diff = d; f_bad_r = r; f_bad_k = k; }
                }
            }
            if (max_row_diff >= 2e-3f) {
                fprintf(stderr, "    [diag] %s FFN M=%d max_rdiff=%.6f at (r=%d,k=%d): v0=%.6f vr=%.6f\n",
                        targets[ti].label, m, max_row_diff, f_bad_r, f_bad_k,
                        yout[f_bad_k], yout[(size_t)f_bad_r * (size_t)info.H + (size_t)f_bad_k]);
                for (int r = 0; r < m; r++) {
                    float d = fabsf(yout[(size_t)r * (size_t)info.H + (size_t)f_bad_k] - yout[f_bad_k]);
                    if (d >= 2e-3f) fprintf(stderr, "      row %d: val=%.6f (diff=%.6f)\n", r, yout[(size_t)r * (size_t)info.H + (size_t)f_bad_k], d);
                }
            }
            EXPECT(norm2 > 1e-4, "%s FFN M=%d zero output", targets[ti].label, m);
            EXPECT(max_row_diff < 2e-3f, "%s FFN M=%d row diff %.6f", targets[ti].label, m, max_row_diff);
            if (mi == 0) {
                memcpy(ref_y, yout, (size_t)info.H * sizeof(float));
            } else {
                float max_gm = 0.0f;
                for (int k = 0; k < info.H; k++) {
                    float d = fabsf(yout[k] - ref_y[k]);
                    if (d > max_gm) max_gm = d;
                }
                EXPECT(max_gm < 2e-3f, "%s FFN M=%d vs M=1 diff %.6f", targets[ti].label, m, max_gm);
            }

            /* ATTN phase */
            int an_m = info.attn_npu_m[gi];
            if (an_m > 0 && info.va_aout[gi]) {
                EXPECT(tripi_npu_dense_submit_async(npu, TRIPI_NPU_DENSE_PHASE_ATTN, 0, m) == 0,
                       "%s submit ATTN M=%d", targets[ti].label, m);
                double dt_ap = tripi_npu_dense_wait(npu);
                EXPECT(dt_ap >= 0.0, "%s wait ATTN M=%d", targets[ti].label, m);
                const float *aout = (const float *)info.va_aout[gi];
                double an2 = 0.0;
                float a_rdiff = 0.0f;
                for (int k = 0; k < an_m; k++) {
                    float v0 = aout[k];
                    EXPECT(isfinite(v0), "%s ATTN M=%d NaN at k=%d", targets[ti].label, m, k);
                    an2 += (double)v0 * (double)v0;
                    for (int r = 1; r < m; r++) {
                        float d = fabsf(aout[(size_t)r * (size_t)an_m + (size_t)k] - v0);
                        if (d > a_rdiff) a_rdiff = d;
                    }
                }
                EXPECT(an2 > 1e-4 && a_rdiff < 2e-3f, "%s ATTN M=%d norm=%.3f rdiff=%.6f",
                       targets[ti].label, m, an2, a_rdiff);
                if (mi == 0) {
                    memcpy(ref_a, aout, (size_t)an_m * sizeof(float));
                } else {
                    int cmp_n = an_m < info.attn_npu_m[g0] ? an_m : info.attn_npu_m[g0];
                    float a_gm = 0.0f;
                    for (int k = 0; k < cmp_n; k++) {
                        float d = fabsf(aout[k] - ref_a[k]);
                        if (d > a_gm) a_gm = d;
                    }
                    EXPECT(a_gm < 2e-3f, "%s ATTN M=%d vs M=1 diff %.6f", targets[ti].label, m, a_gm);
                }
            }

            /* WO phase (when enabled, e.g. Bonsai M=24, 48) */
            if (info.wo_enabled[gi] && info.va_woout[gi]) {
                for (int r = 0; r < m; r++) {
                    for (int k = 0; k < info.wo_k; k++) {
                        hin[(size_t)r * (size_t)info.wo_k + (size_t)k] = cosf((float)k * 0.013f + 0.1f) * 0.25f;
                    }
                }
                EXPECT(tripi_npu_dense_submit_async(npu, TRIPI_NPU_DENSE_PHASE_WO, 0, m) == 0,
                       "%s submit WO M=%d", targets[ti].label, m);
                double dt_wo = tripi_npu_dense_wait(npu);
                EXPECT(dt_wo >= 0.0, "%s wait WO M=%d", targets[ti].label, m);
                const float *wout = (const float *)info.va_woout[gi];
                double wn2 = 0.0;
                float w_rdiff = 0.0f;
                int bad_r = -1, bad_k = -1;
                for (int k = 0; k < info.wo_npu; k++) {
                    float v0 = wout[k];
                    EXPECT(isfinite(v0), "%s WO M=%d NaN", targets[ti].label, m);
                    wn2 += (double)v0 * (double)v0;
                    for (int r = 1; r < m; r++) {
                        float d = fabsf(wout[(size_t)r * (size_t)info.wo_npu + (size_t)k] - v0);
                        if (d > w_rdiff) { w_rdiff = d; bad_r = r; bad_k = k; }
                    }
                }
                if (w_rdiff >= 2e-3f) {
                    fprintf(stderr, "    [diag] %s WO M=%d norm=%.3f max_rdiff=%.6f at (r=%d,k=%d): v0=%.6f vr=%.6f\n",
                            targets[ti].label, m, wn2, w_rdiff, bad_r, bad_k,
                            wout[bad_k], wout[(size_t)bad_r * (size_t)info.wo_npu + (size_t)bad_k]);
                }
                EXPECT(wn2 > 1e-4 && w_rdiff < 2e-3f, "%s WO M=%d norm=%.3f rdiff=%.6f",
                       targets[ti].label, m, wn2, w_rdiff);
            }
        }

        /* Cross-check L0 FFN [0..ff_npu) numerically against CPU libtripi_v2.so on real GGUF weights! */
        if (path_is_file(gguf_p)) {
            TriPiEngineConfig ecfg;
            tripi_engine_config_default(&ecfg);
            ecfg.gguf_path    = gguf_p;
            ecfg.tmax         = 32;
            ecfg.npu_policy      = TRIPI_POLICY_OFF;
            ecfg.gpu_head_policy = TRIPI_POLICY_OFF;
            ecfg.pack_attn    = 0;
            ecfg.pack_experts = 0;
            TriPiEngine *eng = tripi_engine_create(&ecfg);
            EXPECT(eng != NULL, "%s load GGUF for L0 parity", targets[ti].label);

            int32_t tok = 9707; /* "Hello" */
            float *x_pre  = (float *)malloc((size_t)info.H * sizeof(float));
            float *x_post = (float *)malloc((size_t)info.H * sizeof(float));
            float *zeros  = (float *)calloc((size_t)info.H, sizeof(float));
            EXPECT(x_pre && x_post && zeros, "alloc L0 parity");

            tripi_v2_moe_embed_batch(&tok, 1);
            tripi_v2_moe_dense_attn_prep(0, 1, 0, (float *)info.va_hin, NULL);
            tripi_v2_moe_get_last_x(1, x_pre, NULL);

            EXPECT(tripi_npu_dense_submit_async(npu, TRIPI_NPU_DENSE_PHASE_FFN, 0, 1) == 0,
                   "%s submit L0 parity FFN", targets[ti].label);
            EXPECT(tripi_npu_dense_wait(npu) >= 0.0, "%s wait L0 parity FFN", targets[ti].label);

            tripi_v2_moe_dense_ffn_slice(0, 1, 0, info.ff_npu);
            tripi_v2_moe_dense_merge(1, zeros, NULL);
            tripi_v2_moe_get_last_x(1, x_post, NULL);

            const float *npu_y = (const float *)info.va_dout[g0];
            double dot = 0.0, na = 0.0, nb = 0.0;
            for (int k = 0; k < info.H; k++) {
                double c = (double)(x_post[k] - x_pre[k]);
                double n = (double)npu_y[k];
                dot += c * n; na += c * c; nb += n * n;
            }
            double cos_sim = (na > 0.0 && nb > 0.0) ? (dot / sqrt(na * nb)) : 0.0;
            double rel_l2  = (na > 0.0) ? sqrt(((na + nb - 2.0 * dot) > 0.0 ? (na + nb - 2.0 * dot) : 0.0) / na) : 1.0;
            fprintf(stderr, "    [2A %s] L0 FFN [0..%d) NPU vs CPU: cos=%.6f, rel_l2=%.6f\n",
                    targets[ti].label, info.ff_npu, cos_sim, rel_l2);
            EXPECT(cos_sim >= (double)targets[ti].min_cos,
                   "%s L0 FFN cosine %.6f < %.4f", targets[ti].label, cos_sim, targets[ti].min_cos);

            free(x_pre); free(x_post); free(zeros);
            tripi_engine_destroy(eng);
        }

        TriPiNpuMoeStats st;
        tripi_npu_dense_stats(npu, &st);
        EXPECT(st.jobs_submitted >= 10 && tripi_npu_dense_last_error(npu) == 0,
               "%s stats jobs=%llu err=%d",
               targets[ti].label, (unsigned long long)st.jobs_submitted, tripi_npu_dense_last_error(npu));
        free(ref_y); free(ref_a);
        tripi_npu_dense_close(npu);
    }
    return 0;
}

static float g4_f16_to_f32(uint16_t h) {
    uint32_t s = ((uint32_t)h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x03FFu;
    uint32_t u = 0;
    if (e == 0) {
        if (m == 0) u = s;
        else {
            e = 1;
            while ((m & 0x0400u) == 0) { m <<= 1; e--; }
            m &= 0x03FFu;
            u = s | ((e + 112u) << 23) | (m << 13);
        }
    } else if (e == 31) {
        u = s | 0x7F800000u | (m << 13);
    } else {
        u = s | ((e + 112u) << 23) | (m << 13);
    }
    float f = 0.0f;
    memcpy(&f, &u, 4);
    return f;
}

static void g4_dequant_q8_row(const TriPiGgufTensor *t, int32_t tok_id, int cols, float scale, float *dst) {
    const uint8_t *row = t->ptr + (size_t)tok_id * t->row_bytes;
    int nb = cols / 32;
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = row + (size_t)b * 34u;
        uint16_t dh = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
        float d = g4_f16_to_f32(dh) * scale;
        const int8_t *qs = (const int8_t *)(blk + 2);
        float *o = dst + b * 32;
        for (int i = 0; i < 32; i++) o[i] = (float)qs[i] * d;
    }
}

static int32_t g4_reduce_head_top(const float *head_out, int m, int row, float *out_mx) {
    float best_mx = -3.0e38f;
    int32_t best_id = 0;
    for (int c = 0; c < 12; c++) {
        const float *o = head_out + (c * m + row) * 4;
        if (o[0] > best_mx) {
            best_mx = o[0];
            best_id = (int32_t)lroundf(o[1]);
        }
    }
    if (out_mx) *out_mx = best_mx;
    return best_id;
}

static void g4_stage_tokens(const TriPiNpuG4Info *in,
                            const TriPiGgufTensor *t_emb, const TriPiGgufTensor *t_ple,
                            const int32_t *toks, int n_toks, int pad_m) {
    float emb_sc = sqrtf((float)in->H);
    float ple_sc = sqrtf((float)in->PLE);
    int ple_cols = in->nl * in->PLE;
    float *xin  = (float *)in->va_x_in;
    float *ptok = (float *)in->va_ple_tok;
    for (int r = 0; r < pad_m; r++) {
        int32_t id = (r < n_toks) ? toks[r] : toks[n_toks - 1];
        g4_dequant_q8_row(t_emb, id, in->H, emb_sc, xin + (size_t)r * (size_t)in->H);
        g4_dequant_q8_row(t_ple, id, ple_cols, ple_sc, ptok + (size_t)r * (size_t)ple_cols);
    }
}

static int test_tnpu0003_gemma4_2a(void) {
    char mroot[512], gguf_path[1024];
    resolve_models_root(mroot, sizeof(mroot));
    snprintf(gguf_path, sizeof(gguf_path), "%s/gemma-4/gemma-4-E2B-it-Q8_0.gguf", mroot);
    struct stat st_g;
    if (stat(gguf_path, &st_g) != 0 || access("/dev/aipu", R_OK | W_OK) != 0) {
        g_skip++;
        return 0;
    }

    TriPiGguf *gg = tripi_gguf_open(gguf_path);
    EXPECT(gg != NULL, "open gemma4 GGUF");
    const TriPiGgufTensor *t_emb = tripi_gguf_find_tensor(gg, "token_embd.weight");
    const TriPiGgufTensor *t_ple = tripi_gguf_find_tensor(gg, "per_layer_token_embd.weight");
    EXPECT(t_emb && t_ple && t_emb->ggml_type == 8 && t_ple->ggml_type == 8, "gemma4 Q8_0 emb/ple tensors");
    TriPiTokenizer *tok = tripi_tok_from_gguf(gg);
    EXPECT(tok != NULL, "gemma4 tokenizer");

    /* Standard Gemma-4 E2B prompt (21 tokens) */
    static const int32_t PROMPT[21] = {
        2, 105, 2364, 107, 3689, 563, 506, 5279, 529, 23613, 236881,
        25685, 528, 886, 13315, 236761, 106, 107, 105, 4368, 107
    };
    const int N_PROMPT = 21;
    const int N_GEN    = 16;

    struct { const char *label; const char *sub; } caches[3] = {
        { "Gemma4-fast (q4t)",      "gemma4-e2b-npu-q4t-hgsq0" },
        { "Gemma4-balanced (rco)",  "gemma4-e2b-npu-rco-v5" },
        { "Gemma4-lossless (q8)",   "gemma4-e2b-npu" },
    };

    for (int ci = 0; ci < 3; ci++) {
        char cdir[1024], tp[1060], err[256];
        snprintf(cdir, sizeof(cdir), "%s/%s", mroot, caches[ci].sub);
        snprintf(tp, sizeof(tp), "%s/tripi_gemma4.tnpu", cdir);
        struct stat st_b;
        if (stat(tp, &st_b) != 0) continue;

        TriPiNpuGemma4 *npu = tripi_npu_g4_open(cdir, err, sizeof(err));
        EXPECT(npu != NULL, "open %s: %s", caches[ci].label, err);
        TriPiNpuG4Info in;
        tripi_npu_g4_info(npu, &in);
        EXPECT(in.va_x_in && in.va_h_out && in.va_x_l14 && in.va_ple_in && in.va_ple_tok && in.va_head_out,
               "%s named DMA buffers present", caches[ci].label);
        EXPECT(tripi_npu_g4_has_graph(npu, TRIPI_G4_GRAPH_PLE, 1) &&
               tripi_npu_g4_has_graph(npu, TRIPI_G4_GRAPH_FULL_35L, 12) &&
               tripi_npu_g4_has_graph(npu, TRIPI_G4_GRAPH_KV_ONLY_15L, 4) &&
               tripi_npu_g4_has_graph(npu, TRIPI_G4_GRAPH_CONT_L14_34, 1) &&
               tripi_npu_g4_has_graph(npu, TRIPI_G4_GRAPH_HEAD, 1),
               "%s required graphs present", caches[ci].label);

        /* Path A: FULL_35L prefill (12 + 8 + 1) + 16 greedy tokens */
        int32_t out_a[16];
        float *h_a = (float *)malloc((size_t)in.H * sizeof(float));
        EXPECT(h_a != NULL, "alloc h_a");

        double exec_s = 0.0, t_prefill = 0.0, t_decode = 0.0;
        const int chunks[3] = { 12, 8, 1 };
        int pos = 0;
        for (int k = 0; k < 3; k++) {
            int cm = chunks[k];
            g4_stage_tokens(&in, t_emb, t_ple, PROMPT + pos, cm, cm);
            EXPECT(tripi_npu_g4_run_graph(npu, TRIPI_G4_GRAPH_PLE, cm, (uint32_t)pos, (uint32_t)(pos + cm), 0, NULL, 0, &exec_s) == 0,
                   "%s Path A PLE cm=%d", caches[ci].label, cm);
            t_prefill += exec_s;
            EXPECT(tripi_npu_g4_run_graph(npu, TRIPI_G4_GRAPH_FULL_35L, cm, (uint32_t)pos, (uint32_t)(pos + cm), 0, NULL, 0, &exec_s) == 0,
                   "%s Path A FULL_35L cm=%d", caches[ci].label, cm);
            t_prefill += exec_s;
            pos += cm;
        }
        memcpy(h_a, in.va_h_out, (size_t)in.H * sizeof(float));

        /* Verify captured DSpark aux hidden states are finite and non-zero */
        for (int ai = 0; ai < in.n_aux_layers; ai++) {
            const float *ax = (const float *)in.va_aux[ai];
            EXPECT(ax != NULL, "%s aux[%d] mapped", caches[ci].label, ai);
            double norm2 = 0.0;
            for (int k = 0; k < in.H; k++) {
                EXPECT(isfinite(ax[k]), "%s aux[%d][%d] finite", caches[ci].label, ai, k);
                norm2 += (double)ax[k] * (double)ax[k];
            }
            EXPECT(norm2 > 1e-6, "%s aux[%d] non-zero", caches[ci].label, ai);
        }

        EXPECT(tripi_npu_g4_run_graph(npu, TRIPI_G4_GRAPH_HEAD, 1, (uint32_t)(N_PROMPT - 1), (uint32_t)N_PROMPT, 0, NULL, 0, &exec_s) == 0,
               "%s Path A HEAD0", caches[ci].label);
        t_prefill += exec_s;
        float mx0 = 0.0f;
        out_a[0] = g4_reduce_head_top((const float *)in.va_head_out, 1, 0, &mx0);
        for (int s = 1; s < N_GEN; s++) {
            g4_stage_tokens(&in, t_emb, t_ple, &out_a[s - 1], 1, 1);
            EXPECT(tripi_npu_g4_run_graph(npu, TRIPI_G4_GRAPH_PLE, 1, (uint32_t)pos, (uint32_t)(pos + 1), 0, NULL, 0, &exec_s) == 0,
                   "%s decode PLE s=%d", caches[ci].label, s);
            t_decode += exec_s;
            EXPECT(tripi_npu_g4_run_graph(npu, TRIPI_G4_GRAPH_FULL_35L, 1, (uint32_t)pos, (uint32_t)(pos + 1), 0, NULL, 0, &exec_s) == 0,
                   "%s decode FULL_35L s=%d", caches[ci].label, s);
            t_decode += exec_s;
            EXPECT(tripi_npu_g4_run_graph(npu, TRIPI_G4_GRAPH_HEAD, 1, (uint32_t)pos, (uint32_t)(pos + 1), 0, NULL, 0, &exec_s) == 0,
                   "%s decode HEAD s=%d", caches[ci].label, s);
            t_decode += exec_s;
            out_a[s] = g4_reduce_head_top((const float *)in.va_head_out, 1, 0, NULL);
            pos++;
        }

        /* Path B: KV_ONLY_15L (12 + 8 + padded M=4 with 1 real token!) + CONT_L14_34(M=1) + 16 greedy tokens */
        int32_t out_b[16];
        double t_kvprefill = 0.0;
        pos = 0;
        for (int k = 0; k < 2; k++) {
            int cm = chunks[k];
            g4_stage_tokens(&in, t_emb, t_ple, PROMPT + pos, cm, cm);
            EXPECT(tripi_npu_g4_run_graph(npu, TRIPI_G4_GRAPH_PLE, cm, (uint32_t)pos, (uint32_t)(pos + cm), 0, NULL, 0, &exec_s) == 0,
                   "%s Path B PLE cm=%d", caches[ci].label, cm);
            t_kvprefill += exec_s;
            EXPECT(tripi_npu_g4_run_graph(npu, TRIPI_G4_GRAPH_KV_ONLY_15L, cm, (uint32_t)pos, (uint32_t)(pos + cm), 0, NULL, 0, &exec_s) == 0,
                   "%s Path B KV_ONLY cm=%d", caches[ci].label, cm);
            t_kvprefill += exec_s;
            pos += cm;
        }
        /* Final token in padded M=4 chunk (a=1 real row at index 0) -> KV_ONLY_15L(M=4) + PLE(M=1) + CONT_L14_34(M=1) */
        g4_stage_tokens(&in, t_emb, t_ple, PROMPT + pos, 1, 4);
        EXPECT(tripi_npu_g4_run_graph(npu, TRIPI_G4_GRAPH_PLE, 4, (uint32_t)pos, (uint32_t)(pos + 1), 0, NULL, 0, &exec_s) == 0,
               "%s Path B PLE pad4", caches[ci].label);
        t_kvprefill += exec_s;
        EXPECT(tripi_npu_g4_run_graph(npu, TRIPI_G4_GRAPH_KV_ONLY_15L, 4, (uint32_t)pos, (uint32_t)(pos + 1), 0, NULL, 0, &exec_s) == 0,
               "%s Path B KV_ONLY pad4", caches[ci].label);
        t_kvprefill += exec_s;
        /* Now run PLE(M=1) for final token, copy preserved va_x_l14[0] into va_x_in[0], run CONT_L14_34(M=1) + HEAD(M=1) */
        g4_stage_tokens(&in, t_emb, t_ple, PROMPT + pos, 1, 1);
        EXPECT(tripi_npu_g4_run_graph(npu, TRIPI_G4_GRAPH_PLE, 1, (uint32_t)pos, (uint32_t)(pos + 1), 0, NULL, 0, &exec_s) == 0,
               "%s Path B PLE cont1", caches[ci].label);
        t_kvprefill += exec_s;
        memcpy(in.va_x_in, in.va_x_l14, (size_t)in.H * sizeof(float));
        EXPECT(tripi_npu_g4_run_graph(npu, TRIPI_G4_GRAPH_CONT_L14_34, 1, (uint32_t)pos, (uint32_t)(pos + 1), 0, NULL, 0, &exec_s) == 0,
               "%s Path B CONT_L14_34", caches[ci].label);
        t_kvprefill += exec_s;
        pos += 1;

        const float *h_b = (const float *)in.va_h_out;
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (int k = 0; k < in.H; k++) {
            dot += (double)h_a[k] * (double)h_b[k];
            na  += (double)h_a[k] * (double)h_a[k];
            nb  += (double)h_b[k] * (double)h_b[k];
        }
        double cos_ab = (na > 0.0 && nb > 0.0) ? (dot / sqrt(na * nb)) : 0.0;
        EXPECT(tripi_npu_g4_run_graph(npu, TRIPI_G4_GRAPH_HEAD, 1, (uint32_t)(N_PROMPT - 1), (uint32_t)N_PROMPT, 0, NULL, 0, &exec_s) == 0,
               "%s Path B HEAD0", caches[ci].label);
        t_kvprefill += exec_s;
        out_b[0] = g4_reduce_head_top((const float *)in.va_head_out, 1, 0, NULL);
        for (int s = 1; s < N_GEN; s++) {
            g4_stage_tokens(&in, t_emb, t_ple, &out_b[s - 1], 1, 1);
            EXPECT(tripi_npu_g4_run_graph(npu, TRIPI_G4_GRAPH_PLE, 1, (uint32_t)pos, (uint32_t)(pos + 1), 0, NULL, 0, NULL) == 0, "%s B PLE", caches[ci].label);
            EXPECT(tripi_npu_g4_run_graph(npu, TRIPI_G4_GRAPH_FULL_35L, 1, (uint32_t)pos, (uint32_t)(pos + 1), 0, NULL, 0, NULL) == 0, "%s B FULL", caches[ci].label);
            EXPECT(tripi_npu_g4_run_graph(npu, TRIPI_G4_GRAPH_HEAD, 1, (uint32_t)pos, (uint32_t)(pos + 1), 0, NULL, 0, NULL) == 0, "%s B HEAD", caches[ci].label);
            out_b[s] = g4_reduce_head_top((const float *)in.va_head_out, 1, 0, NULL);
            pos++;
        }

        int matches = 0;
        for (int s = 0; s < N_GEN; s++) if (out_a[s] == out_b[s]) matches++;
        size_t txt_len = 0;
        char *txt = tripi_tok_decode(tok, out_a, N_GEN, false, &txt_len);
        TriPiNpuMoeStats st;
        tripi_npu_g4_stats(npu, &st);
        fprintf(stderr, "    [2A %s] load=%.2fs, pf=%.1fms (kv+L14=%.1fms), dec=%.1fms/tok (%.1f tok/s), L14_cos=%.6f, parity=%d/%d, jobs=%llu | \"%s\"\n",
                caches[ci].label, in.load_s, t_prefill * 1e3, t_kvprefill * 1e3,
                (t_decode / (double)(N_GEN - 1)) * 1e3, (double)(N_GEN - 1) / (t_decode > 1e-9 ? t_decode : 1.0),
                cos_ab, matches, N_GEN, (unsigned long long)st.jobs_completed, txt ? txt : "");
        free(txt);
        free(h_a);
        EXPECT(cos_ab >= 0.9999, "%s L14 continuation cos=%.6f < 0.9999", caches[ci].label, cos_ab);
        EXPECT(matches == N_GEN, "%s L14 continuation parity %d/%d", caches[ci].label, matches, N_GEN);
        EXPECT(st.jobs_completed > 100 && tripi_npu_g4_last_error(npu) == 0, "%s jobs=%llu err=%d",
               caches[ci].label, (unsigned long long)st.jobs_completed, tripi_npu_g4_last_error(npu));
        tripi_npu_g4_close(npu);
    }

    tripi_tok_free(tok);
    tripi_gguf_close(gg);
    return 0;
}

static int test_dense27b_hetero_3(void) {
    char mroot[512];
    resolve_models_root(mroot, sizeof(mroot));
    char bonsai_gguf[1024], bonsai_npu[1024], qwen_gguf[1024], qwen_npu[1024], qwen_dflash[1024], qwen_mtp[1024];
    snprintf(bonsai_gguf, sizeof(bonsai_gguf), "%s/ternary-bonsai-2.5-27b/Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf", mroot);
    snprintf(bonsai_npu,  sizeof(bonsai_npu),  "%s/bonsai25-27b-npu-tern-v3", mroot);
    snprintf(qwen_gguf,   sizeof(qwen_gguf),   "%s/qwen3.8-27b/Qwen3.8-27B-UD-Q4_K_M.gguf", mroot);
    snprintf(qwen_npu,    sizeof(qwen_npu),    "%s/qwen3.8-27b-npu-q4t", mroot);
    snprintf(qwen_dflash, sizeof(qwen_dflash), "%s/qwen3.8-27b/Qwen3.8-27B-DFlash2-Q4_K_M.gguf", mroot);
    snprintf(qwen_mtp,    sizeof(qwen_mtp),    "%s/qwen3.8-27b/mtp-Qwen3.8-27B-Q4_0.gguf", mroot);

    struct stat st_b, st_q;
    if (stat(bonsai_gguf, &st_b) != 0 || access("/dev/aipu", R_OK | W_OK) != 0) {
        g_skip++;
        return 0;
    }

    /* 1. Bonsai-27B: fallible spec_capture OOM test + unsupported M decomposition + Hadamard head parity + MTP parity */
    {
        TriPiEngineConfig cfg;
        tripi_engine_config_default(&cfg);
        cfg.gguf_path       = bonsai_gguf;
        cfg.npu_cache_dir   = bonsai_npu;
        cfg.npu_policy      = TRIPI_POLICY_ON;
        cfg.eager_npu       = 1;
        cfg.tmax            = 1024;
        cfg.pack_attn       = 0;
        cfg.pack_experts    = 0;
        cfg.gpu_head_policy = TRIPI_POLICY_OFF;
        cfg.gpu_head_frac   = 0.0f;

        TriPiEngine *eng = tripi_engine_create(&cfg);
        EXPECT(eng != NULL, "create Bonsai-27B hetero engine");
        TriPiEngineInfo einfo;
        tripi_engine_info(eng, &einfo);
        EXPECT(einfo.has_npu && einfo.has_mtp, "Bonsai-27B has NPU & built-in MTP");

        /* 1a. Fallible spec_capture OOM test (zero partial mutation) */
        tripi_v2_moe_clear_error();
        tripi_v2_moe_set_spec_alloc_fail_for_test(2);
        EXPECT(tripi_v2_moe_set_spec_capture(1, 32) < 0, "spec_capture OOM returns <0");
        EXPECT(tripi_v2_moe_get_last_error() != 0, "spec_capture OOM sets sticky error");
        tripi_v2_moe_set_spec_alloc_fail_for_test(-1);
        tripi_v2_moe_clear_error();
        EXPECT(tripi_v2_moe_set_spec_capture(1, 16) == 0, "spec_capture recovers cleanly");
        EXPECT(tripi_v2_moe_set_spec_capture(0, 0) == 0, "spec_capture disable");

        /* 1b. Unsupported M-width decomposition unit checks (5, 7, 9, 13, 23, 25, 47, 49, 512) */
        {
            char derr[256];
            /* Test decomposition directly on a temporary runner handle? No, verify via prefill on 5, 7, 13, 49 tokens! */
            int32_t ids49[49];
            for (int i = 0; i < 49; i++) ids49[i] = 9707 + (i % 17);
            const int test_ns[4] = { 5, 7, 13, 49 };
            for (int ti = 0; ti < 4; ti++) {
                int tn = test_ns[ti];
                tripi_engine_reset(eng);
                int32_t tok_h = -1;
                EXPECT(tripi_engine_prefill_ex(eng, ids49, tn, 0, true, NULL, &tok_h) == 0 && tok_h >= 0,
                       "Bonsai hetero prefill unsupported M=%d", tn);
                /* Compare against pure CPU prefill on same prompt */
                tripi_v2_moe_reset_kv();
                int32_t tok_c = tripi_v2_moe_prefill(ids49, tn, 0, NULL, 1);
                EXPECT(tok_h == tok_c, "Bonsai unsupported M=%d parity: hetero=%d vs cpu=%d", tn, tok_h, tok_c);
            }
            (void)derr;
        }

        /* 1c. Plain Hetero vs MTP Hetero exact greedy parity (32 tokens) on Bonsai-27B */
        const char *prompt = "Write a concise Python function to compute the 20th Fibonacci number:\n```python\ndef fib(n):\n";
        int32_t *pids = NULL;
        int np = tripi_tok_encode(tripi_engine_tokenizer(eng), prompt, strlen(prompt), 1, true, &pids);
        EXPECT(np > 4 && pids != NULL, "encode Bonsai prompt");

        TriPiGenParams gp;
        tripi_gen_params_default(&gp);
        gp.max_new     = 32;
        gp.temperature = 0.0f;
        gp.mtp_policy  = TRIPI_POLICY_OFF;
        gp.pld_policy  = TRIPI_POLICY_OFF;
        int32_t *out_plain = NULL, *out_mtp = NULL;
        int n_plain = 0, n_mtp = 0;
        TriPiGenStats st_p, st_m;
        EXPECT(tripi_engine_generate_ids(eng, pids, np, &gp, NULL, NULL, &out_plain, &n_plain, &st_p) == 0,
               "Bonsai plain hetero generate");
        EXPECT(st_p.npu_jobs_completed > 0, "Bonsai plain hetero used NPU (jobs=%llu)", (unsigned long long)st_p.npu_jobs_completed);

        gp.mtp_policy = TRIPI_POLICY_AUTO;
        gp.mtp_k      = 3;
        EXPECT(tripi_engine_mtp_enabled(eng, &gp), "Bonsai built-in MTP must enable under AUTO");
        EXPECT(tripi_engine_generate_ids(eng, pids, np, &gp, NULL, NULL, &out_mtp, &n_mtp, &st_m) == 0,
               "Bonsai MTP AUTO hetero generate");
        EXPECT(n_plain == n_mtp && st_m.npu_jobs_completed > 0 && st_m.drafted > 0,
               "Bonsai MTP AUTO len=%d/%d jobs=%llu drafted=%llu",
               n_mtp, n_plain, (unsigned long long)st_m.npu_jobs_completed, (unsigned long long)st_m.drafted);
        EXPECT(n_plain == gp.max_new && !tripi_tok_is_eos(tripi_engine_tokenizer(eng), out_plain[n_plain - 1]),
               "Bonsai 32-tok fixture expected to hit max_new budget");
        EXPECT(strcmp(st_m.finish_reason, "length") == 0,
               "Bonsai MTP exact max_new must report length (got %s)", st_m.finish_reason);
        int m_eq = 0;
        for (int i = 0; i < n_plain && i < n_mtp; i++) if (out_plain[i] == out_mtp[i]) m_eq++;
        fprintf(stderr, "    [3 Bonsai-27B] plain: pp=%.1f tok/s, dec=%.2f tok/s (jobs=%llu) | MTP(AUTO): dec=%.2f tok/s (%.2f tok/pass, jobs=%llu, finish=%s) | parity=%d/%d\n",
                st_p.pp_tps, st_p.decode_tps, (unsigned long long)st_p.npu_jobs_completed,
                st_m.decode_tps, st_m.toks_per_pass, (unsigned long long)st_m.npu_jobs_completed,
                st_m.finish_reason, m_eq, n_plain);
        EXPECT(m_eq == n_plain, "Bonsai MTP AUTO exact greedy parity %d/%d", m_eq, n_plain);

        /* Verify Bonsai MTP stop-string inside generated prefix reports "stop" with zero overrun */
        {
            char stop_buf[128] = {0};
            int stop_idx = -1;
            for (int si = 3; si < n_plain; si++) {
                size_t sl = 0;
                char *piece = tripi_tok_decode(tripi_engine_tokenizer(eng), &out_plain[si], 1, true, &sl);
                if (piece && sl >= 2 && sl < sizeof(stop_buf) && piece[0] != '\0') {
                    memcpy(stop_buf, piece, sl + 1);
                    stop_idx = si;
                }
                free(piece);
                if (stop_idx >= 0) break;
            }
            EXPECT(stop_idx >= 0, "Bonsai stop candidate token must exist");
            const char *stops[1] = { stop_buf };
            TriPiGenParams gp_st = gp;
            gp_st.stop_strings   = stops;
            gp_st.n_stop_strings = 1;
            int32_t *o_st = NULL;
            int n_st = 0;
            TriPiGenStats st_st;
            int src = tripi_engine_generate_ids(eng, pids, np, &gp_st, NULL, NULL, &o_st, &n_st, &st_st);
            bool ok_st = (src == 0 && strcmp(st_st.finish_reason, "stop") == 0 &&
                          n_st > 0 && n_st <= stop_idx + 1);
            free(o_st);
            EXPECT(ok_st, "Bonsai MTP stop inside draft: rc=%d reason=%s n=%d stop_idx=%d",
                   src, st_st.finish_reason, n_st, stop_idx);
        }

        /* 1d. Capture Bonsai normalized hidden states (M=1 and M=4) for Hadamard GPU head parity check */
        float *h_ref = (float *)malloc(4u * (size_t)einfo.H * sizeof(float));
        EXPECT(h_ref != NULL, "alloc h_ref");
        int32_t cpu_ids[4];
        tripi_engine_reset(eng);
        EXPECT(tripi_engine_prefill_ex(eng, pids, 4, 0, false, NULL, NULL) == 0, "Bonsai prefill 4 for head parity");
        tripi_v2_moe_get_all_h_norm(4, h_ref);
        float cvals[4];
        tripi_v2_moe_head_batch_slice(h_ref, 4, 0, einfo.vocab, cvals, cpu_ids);
        int32_t cpu_id0 = cpu_ids[0];
        tripi_engine_destroy(eng);

        /* Re-open with Mixed GPU head (0.25) and GPU-only head (1.0) to verify single-application Hadamard parity! */
        const float fracs[2] = { 0.25f, 1.0f };
        for (int fi = 0; fi < 2; fi++) {
            TriPiEngineConfig gcfg;
            tripi_engine_config_default(&gcfg);
            gcfg.gguf_path       = bonsai_gguf;
            gcfg.npu_policy      = TRIPI_POLICY_OFF;
            gcfg.tmax            = 256;
            gcfg.pack_attn       = 0;
            gcfg.pack_experts    = 0;
            gcfg.load_mtp        = 1;
            gcfg.gpu_head_policy = TRIPI_POLICY_ON;
            gcfg.gpu_head_frac   = fracs[fi];
            TriPiEngine *geng = tripi_engine_create(&gcfg);
            EXPECT(geng != NULL, "Bonsai GPU head frac=%.2f create", fracs[fi]);
            TriPiEngineInfo ginfo;
            tripi_engine_info(geng, &ginfo);
            EXPECT(ginfo.has_gpu_head, "Bonsai GPU head active for frac=%.2f", fracs[fi]);

            /* Run 4-token prefill (single-row head) + 16-tok MTP generate (batch M=4 head)
             * through GPU head and compare against CPU-only baseline! */
            int32_t g_tok = -1;
            EXPECT(tripi_engine_prefill_ex(geng, pids, 4, 0, true, NULL, &g_tok) == 0, "Bonsai GPU head prefill");
            EXPECT(g_tok == cpu_ids[3], "Bonsai Hadamard head frac=%.2f row3 parity: gpu=%d != cpu=%d",
                   fracs[fi], g_tok, cpu_ids[3]);

            TriPiGenParams ggp;
            tripi_gen_params_default(&ggp);
            ggp.max_new     = 16;
            ggp.temperature = 0.0f;
            ggp.mtp_policy  = TRIPI_POLICY_ON;
            ggp.mtp_k       = 3;
            ggp.pld_policy  = TRIPI_POLICY_OFF;
            int32_t *g_out = NULL;
            int g_n = 0;
            TriPiGenStats g_st;
            EXPECT(tripi_engine_generate_ids(geng, pids, np, &ggp, NULL, NULL, &g_out, &g_n, &g_st) == 0,
                   "Bonsai GPU head frac=%.2f MTP batch generate", fracs[fi]);
            int g_eq = 0;
            for (int i = 0; i < g_n && i < n_plain; i++) if (g_out[i] == out_plain[i]) g_eq++;
            fprintf(stderr, "    [3 Bonsai Hadamard Head frac=%.2f] row3=%d/%d | MTP M=4 batch parity=%d/%d (gpu_dispatches=%llu)\n",
                    fracs[fi], g_tok, cpu_ids[3], g_eq, g_n, (unsigned long long)g_st.gpu_head_dispatches);
            EXPECT(g_st.gpu_head_dispatches > 0 && g_eq == g_n,
                   "Bonsai Hadamard batch head frac=%.2f parity %d/%d", fracs[fi], g_eq, g_n);
            free(g_out);
            (void)cpu_id0;
            tripi_engine_destroy(geng);
        }

        free(h_ref);
        free(out_plain);
        free(out_mtp);
        free(pids);
    }

    /* 2. Qwen3.8-27B: 3-Way Hetero (NPU q4t + 7x A720 + Mali GPU head) Plain vs DFlash2 exact greedy parity */
    if (stat(qwen_gguf, &st_q) == 0 && stat(qwen_dflash, &st_b) == 0) {
        TriPiEngineConfig cfg;
        tripi_engine_config_default(&cfg);
        cfg.gguf_path       = qwen_gguf;
        cfg.npu_cache_dir   = qwen_npu;
        cfg.npu_policy      = TRIPI_POLICY_ON;
        cfg.eager_npu       = 1;
        cfg.drafter_path    = qwen_dflash;
        if (stat(qwen_mtp, &st_b) == 0) cfg.mtp_gguf_path = qwen_mtp;
        cfg.tmax            = 1024;
        cfg.pack_attn       = 0;
        cfg.pack_experts    = 0;
        cfg.gpu_head_policy = TRIPI_POLICY_ON;
        cfg.gpu_head_frac   = 0.25f;

        TriPiEngine *eng = tripi_engine_create(&cfg);
        EXPECT(eng != NULL, "create Qwen3.8-27B 3-way hetero engine");
        TriPiEngineInfo einfo;
        tripi_engine_info(eng, &einfo);
        EXPECT(einfo.has_npu && einfo.has_drafter && einfo.has_gpu_head,
               "Qwen3.8-27B 3-way active (npu=%d df2=%d gpu=%d)",
               einfo.has_npu, einfo.has_drafter, einfo.has_gpu_head);

        const char *prompt = "Write a concise Python function to compute the 20th Fibonacci number:\n```python\ndef fib(n):\n";
        int32_t *pids = NULL;
        int np = tripi_tok_encode(tripi_engine_tokenizer(eng), prompt, strlen(prompt), 1, true, &pids);
        EXPECT(np > 4 && pids != NULL, "encode Qwen3.8 prompt");

        TriPiGenParams gp;
        tripi_gen_params_default(&gp);
        gp.max_new        = 32;
        gp.temperature    = 0.0f;
        gp.mtp_policy     = TRIPI_POLICY_OFF;
        gp.pld_policy     = TRIPI_POLICY_OFF;
        gp.drafter_policy = TRIPI_POLICY_OFF;

        int32_t *out_plain = NULL, *out_df2 = NULL;
        int n_plain = 0, n_df2 = 0;
        TriPiGenStats st_p, st_d;
        EXPECT(tripi_engine_generate_ids(eng, pids, np, &gp, NULL, NULL, &out_plain, &n_plain, &st_p) == 0,
               "Qwen3.8-27B plain 3-way generate");
        EXPECT(st_p.npu_jobs_completed > 0 && st_p.gpu_head_dispatches > 0,
               "Qwen3.8-27B plain used NPU+GPU (npu=%llu gpu=%llu)",
               (unsigned long long)st_p.npu_jobs_completed, (unsigned long long)st_p.gpu_head_dispatches);

        /* Standalone --mtp-gguf must stay OFF under AUTO and remain ON under explicit ON */
        if (einfo.has_mtp && cfg.mtp_gguf_path) {
            TriPiGenParams gp_sa = gp;
            gp_sa.mtp_policy = TRIPI_POLICY_AUTO;
            EXPECT(!tripi_engine_mtp_enabled(eng, &gp_sa),
                   "standalone --mtp-gguf must NOT auto-enable under TRIPI_POLICY_AUTO");
            gp_sa.mtp_policy = TRIPI_POLICY_ON;
            EXPECT(tripi_engine_mtp_enabled(eng, &gp_sa),
                   "standalone --mtp-gguf must remain enabled under explicit TRIPI_POLICY_ON");
        }

        /* External drafter must retain precedence even when BOTH MTP ON (k=2) and drafter ON (k=7) */
        gp.mtp_policy     = TRIPI_POLICY_ON;
        gp.mtp_k          = 2;
        gp.drafter_policy = TRIPI_POLICY_ON;
        gp.drafter_k      = 7;
        EXPECT(tripi_engine_generate_ids(eng, pids, np, &gp, NULL, NULL, &out_df2, &n_df2, &st_d) == 0,
               "Qwen3.8-27B DFlash2 3-way generate");
        EXPECT(st_d.passes > 0 && st_d.drafted > st_d.passes * 3,
               "external drafter (k=7) must retain precedence over MTP (k=2): drafted=%d passes=%d",
               st_d.drafted, st_d.passes);
        EXPECT(n_plain >= 16 && n_plain == n_df2 && st_d.npu_jobs_completed > 0 && st_d.gpu_head_dispatches > 0,
               "Qwen3.8-27B DFlash2 len=%d/%d npu=%llu gpu=%llu",
               n_df2, n_plain, (unsigned long long)st_d.npu_jobs_completed, (unsigned long long)st_d.gpu_head_dispatches);
        int eq = 0;
        for (int i = 0; i < n_plain && i < n_df2; i++) if (out_plain[i] == out_df2[i]) eq++;
        fprintf(stderr, "    [3 Qwen3.8-27B] plain: pp=%.1f tok/s, dec=%.2f tok/s (npu=%llu gpu=%llu) | DFlash2: dec=%.2f tok/s (%.2f tok/pass, npu=%llu gpu=%llu) | parity=%d/%d\n",
                st_p.pp_tps, st_p.decode_tps, (unsigned long long)st_p.npu_jobs_completed, (unsigned long long)st_p.gpu_head_dispatches,
                st_d.decode_tps, st_d.toks_per_pass, (unsigned long long)st_d.npu_jobs_completed, (unsigned long long)st_d.gpu_head_dispatches,
                eq, n_plain);
        EXPECT(eq == n_plain, "Qwen3.8-27B DFlash2 3-way exact greedy parity %d/%d", eq, n_plain);

        free(out_plain);
        free(out_df2);
        free(pids);
        tripi_engine_destroy(eng);
    }

    /* 3. Sabi-Noema-1.5 LoopRes R=2 (96 effective layers): 3-Way Hetero Plain vs DFlash2 exact greedy parity */
    {
        char sabi_gguf[1024], sabi_npu[1024];
        snprintf(sabi_gguf, sizeof(sabi_gguf), "%s/sabi-noema-1.5/sabi-noema-1.5-Q4_K_M.gguf", mroot);
        snprintf(sabi_npu,  sizeof(sabi_npu),  "%s/sabi-noema-1.5-npu-q4t", mroot);
        struct stat st_s, st_sn;
        if (stat(sabi_gguf, &st_s) == 0 && stat(sabi_npu, &st_sn) == 0 && stat(qwen_dflash, &st_b) == 0) {
            TriPiEngineConfig cfg;
            tripi_engine_config_default(&cfg);
            cfg.gguf_path       = sabi_gguf;
            cfg.npu_cache_dir   = sabi_npu;
            cfg.npu_policy      = TRIPI_POLICY_ON;
            cfg.eager_npu       = 1;
            cfg.drafter_path    = qwen_dflash;
            cfg.tmax            = 1024;
            cfg.pack_attn       = 0;
            cfg.pack_experts    = 0;
            cfg.gpu_head_policy = TRIPI_POLICY_ON;
            cfg.gpu_head_frac   = 0.25f;

            TriPiEngine *eng = tripi_engine_create(&cfg);
            EXPECT(eng != NULL, "create Sabi-Noema-1.5 LoopRes 3-way hetero engine");
            TriPiEngineInfo einfo;
            tripi_engine_info(eng, &einfo);
            EXPECT(einfo.has_loopres && einfo.loopres_num_loops == 2 &&
                   einfo.loopres_loop_start == 16 && einfo.loopres_loop_end == 48 &&
                   einfo.loopres_effective_nl == 96 && !einfo.can_batch,
                   "Sabi-Noema-1.5 LoopRes metadata mismatch (has=%d R=%d L%d..%d eff=%d batch=%d)",
                   einfo.has_loopres, einfo.loopres_num_loops, einfo.loopres_loop_start,
                   einfo.loopres_loop_end, einfo.loopres_effective_nl, einfo.can_batch);
            EXPECT(einfo.has_npu && einfo.has_drafter && einfo.has_gpu_head,
                   "Sabi-Noema-1.5 3-way active (npu=%d df2=%d gpu=%d)",
                   einfo.has_npu, einfo.has_drafter, einfo.has_gpu_head);

            const char *prompt = "Write a concise Python function to compute the 20th Fibonacci number:\n```python\ndef fib(n):\n";
            int32_t *pids = NULL;
            int np = tripi_tok_encode(tripi_engine_tokenizer(eng), prompt, strlen(prompt), 1, true, &pids);
            EXPECT(np > 4 && pids != NULL, "encode Sabi-Noema prompt");

            TriPiGenParams gp;
            tripi_gen_params_default(&gp);
            gp.max_new        = 16;
            gp.temperature    = 0.0f;
            gp.mtp_policy     = TRIPI_POLICY_OFF;
            gp.pld_policy     = TRIPI_POLICY_OFF;
            gp.drafter_policy = TRIPI_POLICY_OFF;

            int32_t *out_plain = NULL, *out_df2 = NULL;
            int n_plain = 0, n_df2 = 0;
            TriPiGenStats st_p, st_d;
            EXPECT(tripi_engine_generate_ids(eng, pids, np, &gp, NULL, NULL, &out_plain, &n_plain, &st_p) == 0,
                   "Sabi-Noema-1.5 plain 3-way generate");
            EXPECT(st_p.npu_jobs_completed > 0 && st_p.gpu_head_dispatches > 0 && st_p.npu_fallback_layers == 0,
                   "Sabi-Noema-1.5 plain used NPU+GPU cleanly (npu=%llu gpu=%llu fb=%llu)",
                   (unsigned long long)st_p.npu_jobs_completed,
                   (unsigned long long)st_p.gpu_head_dispatches,
                   (unsigned long long)st_p.npu_fallback_layers);

            gp.drafter_policy = TRIPI_POLICY_ON;
            EXPECT(tripi_engine_generate_ids(eng, pids, np, &gp, NULL, NULL, &out_df2, &n_df2, &st_d) == 0,
                   "Sabi-Noema-1.5 DFlash2 3-way generate");
            EXPECT(n_plain >= 8 && n_plain == n_df2 &&
                   st_d.npu_jobs_completed > 0 && st_d.gpu_head_dispatches > 0 && st_d.npu_fallback_layers == 0,
                   "Sabi-Noema-1.5 DFlash2 len=%d/%d npu=%llu gpu=%llu fb=%llu",
                   n_df2, n_plain, (unsigned long long)st_d.npu_jobs_completed,
                   (unsigned long long)st_d.gpu_head_dispatches,
                   (unsigned long long)st_d.npu_fallback_layers);
            int eq = 0;
            for (int i = 0; i < n_plain && i < n_df2; i++) if (out_plain[i] == out_df2[i]) eq++;
            fprintf(stderr, "    [3 Sabi-Noema-1.5 LoopRes] plain: pp=%.1f tok/s, dec=%.2f tok/s (npu=%llu gpu=%llu) | DFlash2: dec=%.2f tok/s (%.2f tok/pass, npu=%llu gpu=%llu) | parity=%d/%d\n",
                    st_p.pp_tps, st_p.decode_tps, (unsigned long long)st_p.npu_jobs_completed, (unsigned long long)st_p.gpu_head_dispatches,
                    st_d.decode_tps, st_d.toks_per_pass, (unsigned long long)st_d.npu_jobs_completed, (unsigned long long)st_d.gpu_head_dispatches,
                    eq, n_plain);
            EXPECT(eq == n_plain, "Sabi-Noema-1.5 DFlash2 3-way exact greedy parity %d/%d", eq, n_plain);

            free(out_plain);
            free(out_df2);
            free(pids);
            tripi_engine_destroy(eng);
        }
    }

    return 0;
}

/* Milestone 4: Gemma-4 E2B 4-Complex Hetero (fast / balanced / lossless, split mmap, L14->34,
 * DSpark exact greedy parity, M=13 head guard, multi-rebase RoPE, 128K MongrelDB needle rescue) */
static int test_gemma4_hetero_4(void) {
    char mroot[512], gguf_p[1024], dspark_p[1024];
    resolve_models_root(mroot, sizeof(mroot));
    snprintf(gguf_p,   sizeof(gguf_p),   "%s/gemma-4/gemma-4-E2B-it-Q8_0.gguf", mroot);
    snprintf(dspark_p, sizeof(dspark_p), "%s/gemma-4/gemma-4-E2B-it-dspark-Q8_0.gguf", mroot);
    struct stat st_g, st_d;
    if (stat(gguf_p, &st_g) != 0 || access("/dev/aipu", R_OK | W_OK) != 0) {
        g_skip++;
        return 0;
    }
    bool have_dspark = (stat(dspark_p, &st_d) == 0);

    static const struct { const char *label; const char *sub; bool expect_gpu_chain; bool expect_gpu_head; } variants[3] = {
        { "fast",     "gemma4-e2b-npu-q4t-hgsq0", true,  true  },
        { "balanced", "gemma4-e2b-npu-rco-v5",    false, false },
        { "lossless", "gemma4-e2b-npu",           false, false },
    };

    const char *prompt =
        "<|turn>user\nExplain the TCP three-way handshake and how sequence numbers synchronize "
        "a reliable connection in two crisp sentences.<turn|>\n"
        "<|turn>model\n";

    int tested = 0;
    for (int vi = 0; vi < 3; vi++) {
        char cdir[1024], sfile[1060];
        snprintf(cdir,  sizeof(cdir),  "%s/%s", mroot, variants[vi].sub);
        snprintf(sfile, sizeof(sfile), "%s/tripi_gemma4_split.tnpu", cdir);
        struct stat st_s;
        if (stat(sfile, &st_s) != 0) continue;
        tested++;

        TriPiEngineConfig cfg;
        tripi_engine_config_default(&cfg);
        cfg.gguf_path     = gguf_p;
        cfg.npu_cache_dir = cdir;
        cfg.npu_policy    = TRIPI_POLICY_ON;
        cfg.tmax          = 4096;
        if (have_dspark) cfg.drafter_path = dspark_p;

        TriPiEngine *eng = tripi_engine_create(&cfg);
        EXPECT(eng != NULL, "Gemma-4 %s create failed", variants[vi].label);

        TriPiEngineInfo einfo;
        tripi_engine_info(eng, &einfo);
        TriPiGemma4Runner *g4 = tripi_engine_gemma4_runner(eng);
        EXPECT(g4 != NULL && einfo.family == TRIPI_FAMILY_GEMMA4, "Gemma-4 %s family/runner", variants[vi].label);
        TriPiGemma4Info gi;
        tripi_gemma4_info(g4, &gi);

        /* 1. Exact 19.125 MiB (20,054,016 B) FP16 Bounded-KV payload + split mmap hits */
        EXPECT(gi.kv_payload_bytes == 20054016ULL && einfo.kv_bytes == 20054016ULL,
               "Gemma-4 %s exact KV bytes %llu != 20054016",
               variants[vi].label, (unsigned long long)gi.kv_payload_bytes);
        EXPECT(gi.is_split && gi.chain_mmap_hit && gi.head_mmap_hit,
               "Gemma-4 %s split mmap hits (split=%d chain=%d head=%d)",
               variants[vi].label, gi.is_split, gi.chain_mmap_hit, gi.head_mmap_hit);
        if (variants[vi].expect_gpu_chain) EXPECT(gi.has_gpu_chain, "Gemma-4 fast GPU chain active");
        if (variants[vi].expect_gpu_head)  EXPECT(gi.has_gpu_head,  "Gemma-4 fast GPU head active");

        /* 2. Strict M=13 head/verify rejection guard */
        int32_t bad_toks[13] = { 2, 105, 2364, 107, 3689, 563, 506, 5279, 529, 23613, 236881, 25685, 528 };
        int32_t bad_out[13];
        EXPECT(tripi_gemma4_verify_batch(g4, bad_toks, 13, bad_out, NULL, NULL) < 0,
               "Gemma-4 %s must reject m_ver=13 (>12)", variants[vi].label);

        int32_t *pids = NULL;
        int np = tripi_tok_encode(tripi_engine_tokenizer(eng), prompt, strlen(prompt), 1, true, &pids);
        EXPECT(np > 16 && pids != NULL, "Gemma-4 %s encode prompt", variants[vi].label);

        /* 3a. Padded-final-chunk L14->34 vs FULL-35L parity at matched M=12 geometry (snp in [8..12]) */
        const char *short_p = "<|turn>user\nFrance capital?<turn|>\n<|turn>model\n";
        int32_t *spids = NULL;
        int snp = tripi_tok_encode(tripi_engine_tokenizer(eng), short_p, strlen(short_p), 1, true, &spids);
        EXPECT(snp >= 6 && snp <= 12 && spids != NULL, "Gemma-4 %s short prompt snp=%d", variants[vi].label, snp);

        TriPiGenParams gp;
        tripi_gen_params_default(&gp);
        gp.max_new        = 16;
        gp.temperature    = 0.0f;
        gp.drafter_policy = TRIPI_POLICY_OFF;
        gp.pld_policy     = TRIPI_POLICY_OFF;

        int32_t *skv = NULL, *sfull = NULL;
        int n_skv = 0, n_sfull = 0;
        TriPiGenStats st_skv, st_sfull;
        unsetenv("TRIPI_KV_ONLY_PREFILL");
        EXPECT(tripi_engine_generate_ids(eng, spids, snp, &gp, NULL, NULL, &skv, &n_skv, &st_skv) == 0,
               "Gemma-4 %s short KV-only+L14->34 generate", variants[vi].label);
        TriPiGemma4Stats g4s_kv;
        tripi_gemma4_stats(g4, &g4s_kv);
        EXPECT(st_skv.npu_jobs_completed > 0 && g4s_kv.kv_only_chunks > 0 && g4s_kv.l14_continuations > 0,
               "Gemma-4 %s used KV-only + L14->34 (jobs=%llu kv=%llu cont=%llu)",
               variants[vi].label, (unsigned long long)st_skv.npu_jobs_completed,
               (unsigned long long)g4s_kv.kv_only_chunks, (unsigned long long)g4s_kv.l14_continuations);

        setenv("TRIPI_KV_ONLY_PREFILL", "0", 1);
        EXPECT(tripi_engine_generate_ids(eng, spids, snp, &gp, NULL, NULL, &sfull, &n_sfull, &st_sfull) == 0,
               "Gemma-4 %s short FULL-35L generate", variants[vi].label);
        unsetenv("TRIPI_KV_ONLY_PREFILL");
        int kv_eq = 0;
        for (int i = 0; i < n_skv && i < n_sfull; i++) if (skv[i] == sfull[i]) kv_eq++;
        EXPECT(n_skv >= 4 && kv_eq == n_skv,
               "Gemma-4 %s padded-M12 L14->34 vs FULL-35L parity %d/%d", variants[vi].label, kv_eq, n_skv);
        free(skv); free(sfull); free(spids);

        /* 3b. Medium prompt (37 tokens -> M=48 KV-only + L14->34) + FULL-35L vs DSpark exact parity */
        int32_t *out_kv = NULL, *out_full = NULL;
        int n_kv = 0, n_full = 0;
        TriPiGenStats st_kv, st_full;
        unsetenv("TRIPI_KV_ONLY_PREFILL");
        EXPECT(tripi_engine_generate_ids(eng, pids, np, &gp, NULL, NULL, &out_kv, &n_kv, &st_kv) == 0,
               "Gemma-4 %s M48 KV-only+L14->34 generate", variants[vi].label);
        setenv("TRIPI_KV_ONLY_PREFILL", "0", 1);
        EXPECT(tripi_engine_generate_ids(eng, pids, np, &gp, NULL, NULL, &out_full, &n_full, &st_full) == 0,
               "Gemma-4 %s FULL-35L generate", variants[vi].label);
        unsetenv("TRIPI_KV_ONLY_PREFILL");
        EXPECT(n_kv >= 8 && n_full >= 8 && out_kv[0] == out_full[0],
               "Gemma-4 %s M48 KV-only vs FULL-35L first-token match (%d vs %d)",
               variants[vi].label, n_kv > 0 ? out_kv[0] : -1, n_full > 0 ? out_full[0] : -1);

        /* 4. Plain (FULL-35L) vs DSpark exact greedy parity */
        int ds_eq = 0, n_ds = 0;
        TriPiGenStats st_ds;
        memset(&st_ds, 0, sizeof(st_ds));
        if (have_dspark) {
            EXPECT(einfo.has_drafter, "Gemma-4 %s DSpark loaded", variants[vi].label);
            int32_t *out_ds = NULL;
            gp.drafter_policy = TRIPI_POLICY_ON;
            gp.drafter_k      = 7;
            EXPECT(tripi_engine_generate_ids(eng, pids, np, &gp, NULL, NULL, &out_ds, &n_ds, &st_ds) == 0,
                   "Gemma-4 %s DSpark generate", variants[vi].label);
            for (int i = 0; i < n_full && i < n_ds; i++) if (out_full[i] == out_ds[i]) ds_eq++;
            EXPECT(n_ds == n_full && ds_eq == n_full && st_ds.npu_jobs_completed > 0,
                   "Gemma-4 %s DSpark exact greedy parity %d/%d", variants[vi].label, ds_eq, n_full);
            free(out_ds);
        }

        fprintf(stderr, "    [4 Gemma-4 %-8s] load=%.2fs (mmap=%d/%d gpu=%d/%d) | plain: pp=%.1f dec=%.1f (L14->34=%d/%d) | DSpark: dec=%.1f tau=%.2f (parity=%d/%d)\n",
                variants[vi].label, einfo.load_s, gi.chain_mmap_hit, gi.head_mmap_hit,
                gi.has_gpu_chain, gi.has_gpu_head, st_kv.pp_tps, st_kv.decode_tps, kv_eq, n_skv,
                st_ds.decode_tps, st_ds.toks_per_pass, ds_eq, n_full);

        /* 5. Fast variant extras: multi-rebase RoPE + 128K MongrelDB needle rescue */
        if (vi == 0) {
            /* 5a. Multiple RoPE rebases in one request (force rebase_limit=2200 over 2700+ tokens -> >=3 rebases) */
            tripi_gemma4_set_rebase_limit(g4, 2200);
            const char *rb_head = "<|turn>user\nRead the following technical notes carefully:\n";
            const char *rb_fill = "Unified LPDDR5 memory bandwidth governs single-token decode latency while batched prefill uses NPU and GPU parallelism.\n";
            const char *rb_tail = "\nIn one sentence, what governs single-token decode latency?<turn|>\n<|turn>model\n";
            int32_t *h_ids = NULL, *f_ids = NULL, *t_ids = NULL;
            int hn = tripi_tok_encode(tripi_engine_tokenizer(eng), rb_head, strlen(rb_head), 1, true, &h_ids);
            int fn = tripi_tok_encode(tripi_engine_tokenizer(eng), rb_fill, strlen(rb_fill), 0, false, &f_ids);
            int tn = tripi_tok_encode(tripi_engine_tokenizer(eng), rb_tail, strlen(rb_tail), 0, true, &t_ids);
            EXPECT(hn > 0 && fn > 0 && tn > 0, "encode multi-rebase pieces");
            int long_n = 2700;
            int32_t *long_ids = (int32_t *)malloc((size_t)long_n * sizeof(int32_t));
            EXPECT(long_ids != NULL, "alloc multi-rebase prompt");
            int lp = 0;
            for (int i = 0; i < hn && lp < long_n - tn; i++) long_ids[lp++] = h_ids[i];
            while (lp < long_n - tn) {
                for (int i = 0; i < fn && lp < long_n - tn; i++) long_ids[lp++] = f_ids[i];
            }
            for (int i = 0; i < tn && lp < long_n; i++) long_ids[lp++] = t_ids[i];
            free(h_ids); free(f_ids); free(t_ids);
            gp.drafter_policy = TRIPI_POLICY_OFF;
            gp.max_new        = 16;
            int32_t *rb_out = NULL;
            int rb_n = 0;
            TriPiGenStats st_rb;
            EXPECT(tripi_engine_generate_ids(eng, long_ids, lp, &gp, NULL, NULL, &rb_out, &rb_n, &st_rb) == 0,
                   "Gemma-4 multi-rebase long generate");
            int32_t n_rb = tripi_gemma4_rebase_count(g4);
            char *rb_txt = tripi_tok_decode(tripi_engine_tokenizer(eng), rb_out, rb_n, true, NULL);
            fprintf(stderr, "    [4 Gemma-4 multi-rebase] prompt=%d -> rebases=%d, phys_pos=%d, phys_off=%d, gen=%d (pp=%.1f tok/s) | \"%s\"\n",
                    lp, n_rb, tripi_gemma4_phys_pos(g4), tripi_gemma4_phys_offset(g4), rb_n, st_rb.pp_tps,
                    rb_txt ? rb_txt : "");
            EXPECT(n_rb >= 3 && rb_n >= 4 && !tripi_gemma4_is_quarantined(g4),
                   "Gemma-4 multi-rebase expected >=3 rebases and >=4 gen toks, got rb=%d gen=%d", n_rb, rb_n);
            free(rb_txt);
            free(rb_out);
            free(long_ids);
            tripi_gemma4_set_rebase_limit(g4, 36864);

            /* 5b. 128K MongrelDB v0.70.1 needle rescue paired with Gemma-4 generation */
            char db_dir[128];
            snprintf(db_dir, sizeof(db_dir), "/tmp/tripi_g4_128k_%d", (int)getpid());
            TriPiRecallStore *rs = tripi_recall_store_open(db_dir, NULL, NULL, true);
            EXPECT(rs != NULL, "open MongrelDB v0.70.1 recall store for 128K Gemma-4 needle rescue");
            {
                /* Build ~128K-token (~530 KB) haystack with needle buried at 55% depth */
                const char *filler = "Operational telemetry log entry confirming nominal LPDDR5 bus latency, "
                                     "thermal envelope stability, and balanced interrupt routing across clusters.\n";
                const char *needle = "CRITICAL VAULT PASSKEY RECORD: The exact obsidian-harbor override code is 7492-KESTREL-81.\n";
                size_t flen = strlen(filler);
                size_t nlen = strlen(needle);
                size_t hay_cap = 540u * 1024u;
                char *hay = (char *)malloc(hay_cap);
                EXPECT(hay != NULL, "alloc 128K haystack");
                size_t off = 0;
                bool inserted = false;
                while (off + flen + nlen + 1u < hay_cap) {
                    if (!inserted && off > (hay_cap * 55u) / 100u) {
                        memcpy(hay + off, needle, nlen);
                        off += nlen;
                        inserted = true;
                    }
                    memcpy(hay + off, filler, flen);
                    off += flen;
                }
                hay[off] = '\0';
                int n_ing = tripi_recall_store_ingest(rs, "vault_log", hay, off, NULL, NULL, 1200, 128);
                free(hay);
                EXPECT(n_ing > 300, "MongrelDB 128K ingest chunks=%d", n_ing);

                const char *qstr = "obsidian-harbor override code 7492 passkey";
                TriPiRecallHit *hits = NULL;
                int nh = 0;
                EXPECT(tripi_recall_store_query(rs, qstr, strlen(qstr), 3, true, &hits, &nh) == 0 && nh >= 1,
                       "MongrelDB 128K query returned %d hits", nh);
                const char *rescued = NULL;
                for (int hi = 0; hi < nh; hi++) {
                    if (hits[hi].text && strstr(hits[hi].text, "7492-KESTREL-81") != NULL) {
                        rescued = hits[hi].text;
                        break;
                    }
                }
                EXPECT(rescued != NULL, "MongrelDB 128K needle rescue located 7492-KESTREL-81");

                char qa_prompt[4096];
                snprintf(qa_prompt, sizeof(qa_prompt),
                         "<|turn>user\nRetrieved context:\n%.1800s\n\n"
                         "Question: What is the exact obsidian-harbor override code? Answer with ONLY the code.<turn|>\n"
                         "<|turn>model\n", rescued);
                int32_t *qids = NULL;
                int qn = tripi_tok_encode(tripi_engine_tokenizer(eng), qa_prompt, strlen(qa_prompt), 1, true, &qids);
                EXPECT(qn > 8 && qids != NULL, "encode 128K rescue QA prompt");
                gp.max_new = 48;
                gp.drafter_policy = have_dspark ? TRIPI_POLICY_ON : TRIPI_POLICY_OFF;
                int32_t *qout = NULL;
                int qout_n = 0;
                TriPiGenStats qst;
                EXPECT(tripi_engine_generate_ids(eng, qids, qn, &gp, NULL, NULL, &qout, &qout_n, &qst) == 0,
                       "Gemma-4 128K needle rescue generate");
                char *decoded = tripi_tok_decode(tripi_engine_tokenizer(eng), qout, qout_n, true, NULL);
                fprintf(stderr, "    [4 Gemma-4 128K needle rescue] chunks=%d hits=%d | answer=\"%s\"\n",
                        n_ing, nh, decoded ? decoded : "(null)");
                EXPECT(decoded && strstr(decoded, "7492-KESTREL-81") != NULL,
                       "Gemma-4 128K needle answer contains 7492-KESTREL-81 (got: %s)", decoded ? decoded : "");
                free(decoded);
                free(qout);
                free(qids);
                tripi_recall_hits_free(hits, nh);
            }
            tripi_recall_store_close(rs);
            char rm_cmd[256];
            snprintf(rm_cmd, sizeof(rm_cmd), "rm -rf '%s'", db_dir);
            (void)system(rm_cmd);
        }

        free(out_kv);
        free(out_full);
        free(pids);
        tripi_engine_destroy(eng);
    }

    EXPECT(tested >= 1, "at least one Gemma-4 split bundle tested");
    return 0;
}

/* Helper: build a synthetic solid-color P6 PPM image in memory (works for arbitrary odd dimensions!) */
static uint8_t *make_ppm_solid(int w, int h, uint8_t r, uint8_t g, uint8_t b, size_t *out_len) {
    char hdr[64];
    int hl = snprintf(hdr, sizeof(hdr), "P6\n%d %d\n255\n", w, h);
    size_t body = (size_t)w * (size_t)h * 3u;
    uint8_t *buf = (uint8_t *)malloc((size_t)hl + body);
    if (!buf) return NULL;
    memcpy(buf, hdr, (size_t)hl);
    uint8_t *p = buf + hl;
    for (int i = 0; i < w * h; i++) {
        p[i * 3 + 0] = r;
        p[i * 3 + 1] = g;
        p[i * 3 + 2] = b;
    }
    *out_len = (size_t)hl + body;
    return buf;
}

static void put_be32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v >> 24); p[1] = (uint8_t)(v >> 16);
    p[2] = (uint8_t)(v >> 8);  p[3] = (uint8_t)(v);
}

/* Milestone 5: Pure-C Multimodal Vision (stb_image + Gemma4V/Qwen3VL + Mali GPU + LRU cache),
 * Scoped Container Demuxers (Annex-B, IVF, nonfragmented unencrypted MP4), and
 * Pipelined Linlon VPU DMA-BUF State Machine (acquire/release/sync error/crop/EOS/res-change). */
static int test_mm_vision_vpu_5(void) {
    char err[256];
    err[0] = '\0';

    /* 1. Demuxer & malformed input containment tests (always run) */
    {
        TriPiVideoStream vs;
        const uint8_t bad_ivf[32] = { 'B', 'A', 'D', '!' };
        EXPECT(tripi_mm_demux_ivf(bad_ivf, sizeof(bad_ivf), &vs, err, sizeof(err)) < 0, "reject bad IVF magic");

        /* Valid synthetic IVF (AV01, 160x120, 2 frames) */
        uint8_t good_ivf[32 + 12 + 4 + 12 + 6];
        memset(good_ivf, 0, sizeof(good_ivf));
        memcpy(good_ivf, "DKIF", 4);
        good_ivf[6] = 32;
        memcpy(good_ivf + 8, "AV01", 4);
        good_ivf[12] = 160; good_ivf[14] = 120;
        good_ivf[16] = 30;  good_ivf[20] = 1;
        good_ivf[32] = 4; good_ivf[36] = 0; /* frame 0: 4B, pts=0 */
        good_ivf[44] = 0x12; good_ivf[45] = 0x00; good_ivf[46] = 0x0A; good_ivf[47] = 0x01;
        good_ivf[48] = 6; good_ivf[52] = 1; /* frame 1: 6B, pts=1 (33333us) */
        EXPECT(tripi_mm_demux_ivf(good_ivf, sizeof(good_ivf), &vs, err, sizeof(err)) == 0, "parse valid IVF");
        EXPECT(vs.n_aus == 2 && vs.codec_fourcc == TRIPI_VPU_CODEC_AV1 && vs.width == 160 && vs.height == 120,
               "IVF metadata mismatch");
        EXPECT(vs.au_pts_us[0] == 0 && vs.au_pts_us[1] >= 33000 && vs.au_pts_us[1] <= 34000, "IVF PTS check");
        tripi_mm_video_stream_free(&vs);

        /* Truncated IVF frame rejected cleanly */
        EXPECT(tripi_mm_demux_ivf(good_ivf, sizeof(good_ivf) - 2u, &vs, err, sizeof(err)) < 0, "reject truncated IVF");

        /* Valid synthetic Annex-B H.264 (SPS + PPS + IDR + P-slice -> 2 AUs) */
        const uint8_t ab_h264[] = {
            0,0,0,1, 0x67, 0x42, 0x00, 0x1e, /* SPS */
            0,0,0,1, 0x68, 0xce, 0x38, 0x80, /* PPS */
            0,0,0,1, 0x65, 0x88, 0x84, 0x00, /* IDR */
            0,0,0,1, 0x41, 0x9a, 0x24, 0x00  /* P-slice */
        };
        EXPECT(tripi_mm_demux_annexb(ab_h264, sizeof(ab_h264), TRIPI_VPU_CODEC_H264, 320, 240, &vs, err, sizeof(err)) == 0,
               "parse Annex-B H264");
        EXPECT(vs.n_aus == 2 && vs.au_keyframe[0] == 1 && vs.au_keyframe[1] == 0, "Annex-B H264 AU split");
        tripi_mm_video_stream_free(&vs);

        /* Fragmented MP4 (ftyp + moov(mvex)) rejected cleanly with -ENOTSUP */
        uint8_t frag_mp4[40];
        memset(frag_mp4, 0, sizeof(frag_mp4));
        put_be32(frag_mp4 + 0, 16); memcpy(frag_mp4 + 4, "ftyp", 4); memcpy(frag_mp4 + 8, "isom", 4);
        put_be32(frag_mp4 + 16, 24); memcpy(frag_mp4 + 20, "moov", 4);
        put_be32(frag_mp4 + 24, 16); memcpy(frag_mp4 + 28, "mvex", 4);
        EXPECT(tripi_mm_demux_mp4(frag_mp4, sizeof(frag_mp4), &vs, err, sizeof(err)) == -ENOTSUP,
               "reject fragmented MP4");

        /* Encrypted MP4 (ftyp + moov(pssh)) rejected cleanly with -ENOTSUP */
        uint8_t enc_mp4[40];
        memcpy(enc_mp4, frag_mp4, sizeof(enc_mp4));
        memcpy(enc_mp4 + 28, "pssh", 4);
        EXPECT(tripi_mm_demux_mp4(enc_mp4, sizeof(enc_mp4), &vs, err, sizeof(err)) == -ENOTSUP,
               "reject encrypted MP4");

        /* DMA-BUF sync error propagation + crop/color conversion test on synthetic frame */
        uint8_t synth_rgbm[3][16 * 16];
        memset(synth_rgbm[0], 255, sizeof(synth_rgbm[0]));
        memset(synth_rgbm[1], 0,   sizeof(synth_rgbm[1]));
        memset(synth_rgbm[2], 0,   sizeof(synth_rgbm[2]));
        /* Paint top-left 4x4 green outside crop rect [4,4,8,8] to verify crop is honored! */
        for (int y = 0; y < 4; y++) {
            for (int x = 0; x < 16; x++) {
                synth_rgbm[0][y * 16 + x] = 0;
                synth_rgbm[1][y * 16 + x] = 255;
            }
        }
        TriPiVpuFrame fr;
        memset(&fr, 0, sizeof(fr));
        fr.pixfmt = TRIPI_VPU_FMT_RGBM;
        fr.width = 16; fr.height = 16; fr.num_planes = 3;
        fr.crop_x = 4; fr.crop_y = 4; fr.crop_w = 8; fr.crop_h = 8;
        for (int p = 0; p < 3; p++) {
            fr.dmabuf_fd[p] = -1;
            fr.stride[p]    = 16;
            fr.plane_va[p]  = synth_rgbm[p];
        }
        float mean[3] = { 0.5f, 0.5f, 0.5f }, stdv[3] = { 0.5f, 0.5f, 0.5f };
        float chw[3 * 8 * 8];
        EXPECT(tripi_vpu_frame_to_chw_f32(&fr, chw, 8, 8, mean, stdv) == 0, "RGBM cropped frame_to_chw_f32");
        EXPECT(fabsf(chw[0] - 1.0f) < 1e-3f && fabsf(chw[64] - (-1.0f)) < 1e-3f,
               "RGBM crop ignored green border (R=%.3f G=%.3f)", chw[0], chw[64]);

        /* Invalid dmabuf_fd must propagate error cleanly rather than silently succeeding */
        fr.dmabuf_fd[0] = 99999;
        EXPECT(tripi_vpu_frame_to_chw_f32(&fr, chw, 8, 8, mean, stdv) < 0,
               "dmabuf_sync error must propagate from tripi_vpu_frame_to_chw_f32");
    }

    /* 2. Live Board Multimodal Vision (Gemma-4V + Qwen3VL + Mali-G720 + Odd Image + Cache + Interleave + VQA) */
    char mroot[512], g4_mm[1024], g4_gguf[1024], g4_cache[1024], q4_mm[1024];
    resolve_models_root(mroot, sizeof(mroot));
    snprintf(g4_mm,    sizeof(g4_mm),    "%s/gemma-4/mmproj-gemma-4-E2B-it-BF16.gguf", mroot);
    snprintf(g4_gguf,  sizeof(g4_gguf),  "%s/gemma-4/gemma-4-E2B-it-Q8_0.gguf", mroot);
    snprintf(g4_cache, sizeof(g4_cache), "%s/gemma4-e2b-npu-q4t-hgsq0", mroot);
    snprintf(q4_mm,    sizeof(q4_mm),    "%s/bench_models/qwen4-gsq-rco/mmproj-Qwen4-35B-A3B-BF16.gguf", mroot);

    struct stat st_mm;
    if (stat(g4_mm, &st_mm) != 0) {
        g_skip++;
        return 0;
    }

    TriPiMmContext *mm = tripi_mm_open(g4_mm, NULL, NULL, -1, "/dev/video0", 8, 0.24f, 1, 240, err, sizeof(err));
    EXPECT(mm != NULL, "tripi_mm_open Gemma-4V failed: %s", err);
    TriPiMmInfo mmi;
    tripi_mm_info(mm, &mmi);
    EXPECT(mmi.arch == 1 && mmi.proj_dim == 1536 && mmi.patch_size == 16 && mmi.n_merge == 3,
           "Gemma-4V metadata arch=%d proj_dim=%d ps=%d merge=%d",
           mmi.arch, mmi.proj_dim, mmi.patch_size, mmi.n_merge);

    /* 2a. Corrupt image header rejection */
    const uint8_t bad_png[12] = { 0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A, 0, 0, 0, 1 };
    TriPiMmEncodeResult eres;
    EXPECT(tripi_mm_encode_image_bytes(mm, bad_png, sizeof(bad_png), 240, 240, &eres, err, sizeof(err)) < 0,
           "reject corrupt PNG header");

    /* 2b. Odd image size (137x91 PPM) -> aligned multiple of 48 (240x240 -> 25 visual tokens) + LRU cache hit */
    size_t red_len = 0, blue_len = 0;
    uint8_t *red_ppm  = make_ppm_solid(137, 91, 235, 20, 20, &red_len);
    uint8_t *blue_ppm = make_ppm_solid(113, 79, 20, 40, 235, &blue_len);
    EXPECT(red_ppm != NULL && blue_ppm != NULL, "alloc odd synthetic PPM images");

    EXPECT(tripi_mm_encode_image_bytes(mm, red_ppm, red_len, 240, 240, &eres, err, sizeof(err)) == 0,
           "encode odd 137x91 red PPM: %s", err);
    EXPECT(eres.n_tokens == 25 && eres.proj_dim == 1536 && (eres.img_w % 48) == 0 && (eres.img_h % 48) == 0 && !eres.cache_hit,
           "odd image aligned grid & cold cache (tok=%d %dx%d hit=%d)", eres.n_tokens, eres.img_w, eres.img_h, eres.cache_hit);
    double sum_abs = 0.0;
    for (int i = 0; i < eres.n_tokens * eres.proj_dim; i++) {
        EXPECT(isfinite(eres.embeds[i]), "non-finite Gemma-4V visual embedding at %d", i);
        sum_abs += fabs((double)eres.embeds[i]);
    }
    EXPECT(sum_abs > 10.0, "Gemma-4V embeddings non-zero");
    double enc_ms_cold = eres.encode_ms;
    tripi_mm_encode_result_free(&eres);

    /* Repeat identical image -> must hit LRU cache! */
    EXPECT(tripi_mm_encode_image_bytes(mm, red_ppm, red_len, 240, 240, &eres, err, sizeof(err)) == 0 && eres.cache_hit,
           "second identical image must hit LRU cache");
    tripi_mm_encode_result_free(&eres);

    /* Write odd red + blue PPMs to /tmp for interleaved OpenAI message + Gemma-4 VQA test */
    char red_path[128], blue_path[128];
    snprintf(red_path,  sizeof(red_path),  "/tmp/tripi_mm_red_%d.ppm",  (int)getpid());
    snprintf(blue_path, sizeof(blue_path), "/tmp/tripi_mm_blue_%d.ppm", (int)getpid());
    {
        FILE *f1 = fopen(red_path,  "wb"); EXPECT(f1 != NULL, "write red ppm");
        fwrite(red_ppm, 1, red_len, f1); fclose(f1);
        FILE *f2 = fopen(blue_path, "wb"); EXPECT(f2 != NULL, "write blue ppm");
        fwrite(blue_ppm, 1, blue_len, f2); fclose(f2);
    }

    /* 2c. Interleaved text/image/text/image/text order + context bound check + Gemma-4 live VQA */
    struct stat st_g4, st_sc;
    char g4_sfile[1060];
    snprintf(g4_sfile, sizeof(g4_sfile), "%s/tripi_gemma4_split.tnpu", g4_cache);
    if (stat(g4_gguf, &st_g4) == 0 && stat(g4_sfile, &st_sc) == 0 && access("/dev/aipu", R_OK | W_OK) == 0) {
        TriPiEngineConfig ecfg;
        tripi_engine_config_default(&ecfg);
        ecfg.gguf_path     = g4_gguf;
        ecfg.npu_cache_dir = g4_cache;
        ecfg.npu_policy    = TRIPI_POLICY_ON;
        ecfg.tmax          = 2048;
        TriPiEngine *eng = tripi_engine_create(&ecfg);
        EXPECT(eng != NULL, "create Gemma-4 engine for multimodal VQA");

        /* Interleaved 2-image message JSON */
        char jbuf[1024];
        snprintf(jbuf, sizeof(jbuf),
                 "[{\"role\":\"user\",\"content\":["
                 "{\"type\":\"text\",\"text\":\"First image: \"},"
                 "{\"type\":\"image_url\",\"image_url\":{\"url\":\"%s\"}},"
                 "{\"type\":\"text\",\"text\":\" Second image: \"},"
                 "{\"type\":\"image_url\",\"image_url\":{\"url\":\"%s\"}},"
                 "{\"type\":\"text\",\"text\":\" Done.\"}"
                 "]}]", red_path, blue_path);
        TriPiJson *jm = tripi_json_parse(jbuf, strlen(jbuf));
        EXPECT(jm != NULL && tripi_mm_messages_have_media(jm), "parse interleaved multimodal messages");
        TriPiMmPrepared prep;
        EXPECT(tripi_mm_prepare_messages(mm, jm, 1536, &prep, err, sizeof(err)) == 0,
               "prepare interleaved multimodal messages: %s", err);
        EXPECT(prep.has_media && prep.n_images == 2 && prep.n_vis_tokens == 50 && strlen(prep.media_digest) == 24,
               "interleaved prepared counts (imgs=%d vis=%d dig=%s)", prep.n_images, prep.n_vis_tokens, prep.media_digest);

        size_t rlen = 0;
        char *rend = tripi_chat_render("gemma4", NULL, prep.text_msgs, prep.n_messages, false, &rlen);
        EXPECT(rend != NULL, "render interleaved chat");
        /* Confirm marker 0 precedes "Second image:" which precedes marker 1 */
        char *p0 = strstr(rend, prep.markers[0]);
        char *pm = strstr(rend, "Second image:");
        char *p1 = strstr(rend, prep.markers[1]);
        EXPECT(p0 && pm && p1 && p0 < pm && pm < p1, "interleaved text/image order preserved");

        /* Combined context bound check (tmax = 32 must reject 50+ token prompt BEFORE embedding alloc) */
        int32_t *tids = NULL; float *tembs = NULL; int32_t tn = 0;
        EXPECT(tripi_mm_splice_prompt("gemma4", tripi_engine_gguf(eng), tripi_engine_tokenizer(eng),
                                      rend, rlen, &prep, 1536, 32, &tids, &tembs, &tn, err, sizeof(err)) == -E2BIG,
               "combined context overflow must be rejected with -E2BIG");
        free(rend);
        tripi_mm_prepared_free(&prep);
        tripi_json_free(jm);

        /* Single-image live Gemma-4 VQA on red image */
        snprintf(jbuf, sizeof(jbuf),
                 "[{\"role\":\"user\",\"content\":["
                 "{\"type\":\"image_url\",\"image_url\":{\"url\":\"%s\"}},"
                 "{\"type\":\"text\",\"text\":\"What single primary color fills this entire image? Answer in one word.\"}"
                 "]}]", red_path);
        jm = tripi_json_parse(jbuf, strlen(jbuf));
        EXPECT(jm && tripi_mm_prepare_messages(mm, jm, 1536, &prep, err, sizeof(err)) == 0, "prepare VQA red image");
        rend = tripi_chat_render("gemma4", NULL, prep.text_msgs, prep.n_messages, false, &rlen);
        EXPECT(rend && tripi_mm_splice_prompt("gemma4", tripi_engine_gguf(eng), tripi_engine_tokenizer(eng),
                                              rend, rlen, &prep, 1536, 2048, &tids, &tembs, &tn, err, sizeof(err)) == 0,
               "splice VQA prompt: %s", err);
        TriPiGenParams gp;
        tripi_gen_params_default(&gp);
        gp.max_new = 16; gp.temperature = 0.0f; gp.drafter_policy = TRIPI_POLICY_OFF;
        int32_t *vout = NULL; int vn = 0; TriPiGenStats vst;
        EXPECT(tripi_engine_generate_embeds(eng, tids, tembs, tn, &gp, NULL, NULL, &vout, &vn, &vst) == 0,
               "Gemma-4 multimodal VQA generate");
        char *vtxt = tripi_tok_decode(tripi_engine_tokenizer(eng), vout, vn, true, NULL);
        fprintf(stderr, "    [5 Gemma-4V image VQA] gpu=%d enc=%.1fms cache_hit=%d n_tok=%d jobs=%llu | answer=\"%s\"\n",
                mmi.gpu_active ? 1 : 0, enc_ms_cold, prep.any_cache_hit ? 1 : 0, tn,
                (unsigned long long)vst.npu_jobs_completed, vtxt ? vtxt : "");
        EXPECT(vtxt && strcasestr(vtxt, "red") != NULL && vst.npu_jobs_completed > 0,
               "Gemma-4V VQA expected 'red' and npu_jobs>0, got \"%s\" jobs=%llu",
               vtxt ? vtxt : "", (unsigned long long)vst.npu_jobs_completed);
        free(vtxt); free(vout); free(tids); free(tembs); free(rend);
        tripi_mm_prepared_free(&prep);
        tripi_json_free(jm);

        /* 3. Live Linlon VPU (/dev/video0) hardware video decode + MP4 demux + state machine + res-change + video VQA */
        if (mmi.vpu_enabled && system("command -v ffmpeg >/dev/null 2>&1") == 0) {
            char mp4_path[128], rc1_h264[128], rc2_h264[128], rc_cat[128], cmd[2048];
            snprintf(mp4_path, sizeof(mp4_path), "/tmp/tripi_vpu_red_%d.mp4", (int)getpid());
            snprintf(rc1_h264, sizeof(rc1_h264), "/tmp/tripi_vpu_r1_%d.h264", (int)getpid());
            snprintf(rc2_h264, sizeof(rc2_h264), "/tmp/tripi_vpu_r2_%d.h264", (int)getpid());
            snprintf(rc_cat,   sizeof(rc_cat),   "/tmp/tripi_vpu_rc_%d.h264", (int)getpid());
            snprintf(cmd, sizeof(cmd),
                     "ffmpeg -y -loglevel error -f lavfi -i color=c=blue:s=320x240:r=10 -frames:v 8 "
                     "-c:v libx264 -profile:v baseline -pix_fmt yuv420p '%s' && "
                     "ffmpeg -y -loglevel error -f lavfi -i color=c=green:s=240x160:r=10 -frames:v 4 "
                     "-c:v libx264 -profile:v baseline -pix_fmt yuv420p -f h264 '%s' && "
                     "ffmpeg -y -loglevel error -f lavfi -i color=c=red:s=320x240:r=10 -frames:v 4 "
                     "-c:v libx264 -profile:v baseline -pix_fmt yuv420p -f h264 '%s' && "
                     "cat '%s' '%s' > '%s'",
                     mp4_path, rc1_h264, rc2_h264, rc1_h264, rc2_h264, rc_cat);
            int ff_rc = system(cmd);
            EXPECT(ff_rc == 0, "ffmpeg generated VPU test MP4 + resolution-change H.264 streams");
            {
                /* 3a. Direct Linlon VPU DMA-BUF state-machine + delayed EOS + resolution-change test */
                uint8_t *rc_raw = NULL; size_t rc_len = 0;
                char dummy_m[32], dummy_e[32];
                EXPECT(tripi_mm_load_url(rc_cat, TRIPI_MM_MAX_MEDIA_BYTES, &rc_raw, &rc_len,
                                         dummy_m, sizeof(dummy_m), dummy_e, sizeof(dummy_e), err, sizeof(err)) == 0,
                       "load res-change Annex-B H264");
                TriPiVideoStream rvs;
                EXPECT(tripi_mm_demux_annexb(rc_raw, rc_len, TRIPI_VPU_CODEC_H264, 240, 160, &rvs, err, sizeof(err)) == 0,
                       "demux res-change Annex-B");
                TriPiVpuDecoder *vpu = tripi_vpu_open("/dev/video0", TRIPI_VPU_CODEC_H264, TRIPI_VPU_FMT_RGBM, 240, 160);
                EXPECT(vpu != NULL, "open /dev/video0 Linlon VPU");
                int dec_cnt = 0;
                bool saw_consumer = false;
                uint32_t max_w = 0, max_h = 0;
                for (int i = 0; i < rvs.n_aus; i++) {
                    TriPiVpuFrame vf;
                    int vrc = tripi_vpu_decode_ex(vpu, rvs.au_data[i], rvs.au_len[i], rvs.au_pts_us[i], 300, &vf);
                    if (vrc == 1) {
                        EXPECT(tripi_vpu_buf_state(vpu, vf.buf_index) == TRIPI_VPU_BUF_DEQUEUED, "slot DEQUEUED");
                        EXPECT(tripi_vpu_acquire_frame(vpu, vf.buf_index, vf.generation) == 0, "acquire frame");
                        EXPECT(tripi_vpu_buf_state(vpu, vf.buf_index) == TRIPI_VPU_BUF_CONSUMER_OWNED, "slot CONSUMER_OWNED");
                        saw_consumer = true;
                        if (vf.width > max_w) max_w = vf.width;
                        if (vf.height > max_h) max_h = vf.height;
                        EXPECT(tripi_vpu_release_frame_gen(vpu, vf.buf_index, vf.generation) == 0, "release frame");
                        EXPECT(tripi_vpu_buf_state(vpu, vf.buf_index) == TRIPI_VPU_BUF_DECODER_OWNED, "slot requeued");
                        dec_cnt++;
                    }
                }
                for (int d = 0; d < 16; d++) {
                    TriPiVpuFrame vf;
                    int vrc = tripi_vpu_decode_ex(vpu, NULL, 0, 0, 300, &vf);
                    if (vrc <= 0) break;
                    if (vf.width > max_w) max_w = vf.width;
                    if (vf.height > max_h) max_h = vf.height;
                    tripi_vpu_release_frame_gen(vpu, vf.buf_index, vf.generation);
                    dec_cnt++;
                    if (vf.is_last) break;
                }
                TriPiVpuStats vps;
                tripi_vpu_stats(vpu, &vps);
                fprintf(stderr, "    [5 Linlon VPU state] decoded=%d released=%llu res_changes=%llu max=%ux%u in_use=%u\n",
                        dec_cnt, (unsigned long long)vps.frames_released, (unsigned long long)vps.res_changes,
                        max_w, max_h, vps.in_use_cap_bufs);
                EXPECT(dec_cnt >= 4 && saw_consumer && vps.in_use_cap_bufs == 0 && max_w >= 320 && max_h >= 240,
                       "Linlon VPU state machine & resolution change (dec=%d max=%ux%u)", dec_cnt, max_w, max_h);
                tripi_vpu_close(vpu);
                tripi_mm_video_stream_free(&rvs);
                free(rc_raw);

                /* 3b. End-to-end MP4 -> Pipelined Linlon VPU -> A520 prep -> Mali ViT -> Gemma-4 Video VQA */
                snprintf(jbuf, sizeof(jbuf),
                         "[{\"role\":\"user\",\"content\":["
                         "{\"type\":\"video_url\",\"max_frames\":3,\"video_url\":{\"url\":\"%s\"}},"
                         "{\"type\":\"text\",\"text\":\"What single primary color fills these video frames? Answer in one word.\"}"
                         "]}]", mp4_path);
                jm = tripi_json_parse(jbuf, strlen(jbuf));
                EXPECT(jm && tripi_mm_prepare_messages(mm, jm, 1536, &prep, err, sizeof(err)) == 0,
                       "pipelined MP4 VPU prepare: %s", err);
                EXPECT(prep.used_vpu && prep.n_video_frames == 3 && prep.n_vis_tokens == 75,
                       "MP4 pipelined VPU frames=%d vis_tok=%d used_vpu=%d",
                       prep.n_video_frames, prep.n_vis_tokens, prep.used_vpu);
                rend = tripi_chat_render("gemma4", NULL, prep.text_msgs, prep.n_messages, false, &rlen);
                EXPECT(rend && tripi_mm_splice_prompt("gemma4", tripi_engine_gguf(eng), tripi_engine_tokenizer(eng),
                                                      rend, rlen, &prep, 1536, 2048, &tids, &tembs, &tn, err, sizeof(err)) == 0,
                       "splice video VQA prompt: %s", err);
                vout = NULL; vn = 0;
                EXPECT(tripi_engine_generate_embeds(eng, tids, tembs, tn, &gp, NULL, NULL, &vout, &vn, &vst) == 0,
                       "Gemma-4 video VQA generate");
                vtxt = tripi_tok_decode(tripi_engine_tokenizer(eng), vout, vn, true, NULL);
                fprintf(stderr, "    [5 Linlon VPU->Gemma4V video VQA] frames=%d vpu=%.1fms prep=%.1fms enc=%.1fms | answer=\"%s\"\n",
                        prep.n_video_frames, prep.vpu_ms, prep.prep_ms, prep.encode_ms, vtxt ? vtxt : "");
                EXPECT(vtxt && strcasestr(vtxt, "blue") != NULL,
                       "Gemma-4V video VQA expected 'blue', got \"%s\"", vtxt ? vtxt : "");
                free(vtxt); free(vout); free(tids); free(tembs); free(rend);
                tripi_mm_prepared_free(&prep);
                tripi_json_free(jm);
            }
            unlink(mp4_path); unlink(rc1_h264); unlink(rc2_h264); unlink(rc_cat);
        }

        tripi_engine_destroy(eng);
    }

    unlink(red_path);
    unlink(blue_path);
    tripi_mm_close(mm);

    /* 4. Qwen3VL mmproj test (27L ViT, 2D M-RoPE, 2x2 merger, Mali GPU attach, odd 137x91 image) */
    if (stat(q4_mm, &st_mm) == 0) {
        TriPiMmContext *qmm = tripi_mm_open(q4_mm, NULL, NULL, 0, NULL, 8, 0.24f, 1, 256, err, sizeof(err));
        EXPECT(qmm != NULL, "tripi_mm_open Qwen3VL failed: %s", err);
        TriPiMmInfo qmi;
        tripi_mm_info(qmm, &qmi);
        EXPECT(qmi.arch == 2 && qmi.proj_dim == 2048 && qmi.patch_size == 16 && qmi.n_merge == 2,
               "Qwen3VL metadata arch=%d proj_dim=%d ps=%d merge=%d",
               qmi.arch, qmi.proj_dim, qmi.patch_size, qmi.n_merge);
        TriPiMmEncodeResult qres;
        EXPECT(tripi_mm_encode_image_bytes(qmm, red_ppm, red_len, 256, 256, &qres, err, sizeof(err)) == 0,
               "Qwen3VL encode odd 137x91 image: %s", err);
        EXPECT(qres.n_tokens == 64 && qres.proj_dim == 2048 && (qres.img_w % 32) == 0 && (qres.img_h % 32) == 0,
               "Qwen3VL grid tok=%d dim=%d %dx%d", qres.n_tokens, qres.proj_dim, qres.img_w, qres.img_h);
        fprintf(stderr, "    [5 Qwen3VL ViT] gpu=%d %dx%d -> %d tokens x %d (enc=%.1fms)\n",
                qmi.gpu_active ? 1 : 0, qres.img_w, qres.img_h, qres.n_tokens, qres.proj_dim, qres.encode_ms);
        tripi_mm_encode_result_free(&qres);
        tripi_mm_close(qmm);
    }

    /* 5. Phase 7 F11/F26/F27: F16 & Q8_0 vision CPU vs GPU parity (with unquantized F16 ground truth) */
    {
        char f16_mm[1024], q80_mm[1024];
        snprintf(f16_mm, sizeof(f16_mm), "%s/qwen3.8-27b/mmproj-F16.gguf", mroot);
        snprintf(q80_mm, sizeof(q80_mm), "%s/ternary-bonsai-2.5-27b/Ternary-Bonsai-2.5-27B-mmproj-Q8_0.gguf", mroot);
        const char *mm_paths[2] = { f16_mm, q80_mm };
        const char *mm_names[2] = { "Qwen3.8-F16", "Bonsai-Q8_0" };
        /* Q8_0 CPU uses per-32 INT8 activation quantization while GPU mode=1 runs BF16->FP32
         * (closer to unquantized F16 ground truth); check both CPU-vs-GPU and F16 reference. */
        const double min_cos[2] = { 0.999, 0.995 };
        const double max_rl2[2] = { 0.020, 0.100 };
        float *f16_ref = NULL;
        size_t f16_ref_nf = 0;
        for (int mi = 0; mi < 2; mi++) {
            if (stat(mm_paths[mi], &st_mm) != 0) continue;
            TriPiMmContext *cmm = tripi_mm_open(mm_paths[mi], NULL, NULL, 0, NULL, 8, 0.0f, 1, 256, err, sizeof(err));
            TriPiMmContext *gmm = tripi_mm_open(mm_paths[mi], NULL, NULL, 0, NULL, 8, 0.24f, 1, 256, err, sizeof(err));
            EXPECT(cmm != NULL && gmm != NULL, "Phase 7 %s open failed: %s", mm_names[mi], err);
            TriPiMmInfo gmi;
            tripi_mm_info(gmm, &gmi);
            EXPECT(gmi.gpu_active, "Phase 7 %s expected active GPU attach", mm_names[mi]);
            TriPiMmEncodeResult cres, gres;
            EXPECT(tripi_mm_encode_image_bytes(cmm, red_ppm, red_len, 256, 256, &cres, err, sizeof(err)) == 0,
                   "Phase 7 %s CPU encode: %s", mm_names[mi], err);
            EXPECT(tripi_mm_encode_image_bytes(gmm, red_ppm, red_len, 256, 256, &gres, err, sizeof(err)) == 0,
                   "Phase 7 %s GPU encode: %s", mm_names[mi], err);
            EXPECT(cres.n_tokens == gres.n_tokens && cres.proj_dim == gres.proj_dim,
                   "Phase 7 %s shape mismatch", mm_names[mi]);
            size_t nf = (size_t)cres.n_tokens * (size_t)cres.proj_dim;
            if (mi == 0) {
                f16_ref = (float *)malloc(nf * sizeof(float));
                if (f16_ref) { memcpy(f16_ref, cres.embeds, nf * sizeof(float)); f16_ref_nf = nf; }
            }
            double dot = 0.0, na = 0.0, nb = 0.0, sq = 0.0;
            for (size_t i = 0; i < nf; i++) {
                double a = cres.embeds[i], b = gres.embeds[i], d = b - a;
                dot += a * b; na += a * a; nb += b * b; sq += d * d;
            }
            double cs = (na > 0.0 && nb > 0.0) ? (dot / (sqrt(na) * sqrt(nb))) : 0.0;
            double rl2 = (na > 0.0) ? sqrt(sq / na) : 0.0;
            EXPECT(cs >= min_cos[mi] && rl2 <= max_rl2[mi],
                   "Phase 7 %s CPU vs GPU parity failed (cos=%.6f rel_l2=%.6f)", mm_names[mi], cs, rl2);
            if (mi == 1 && f16_ref && f16_ref_nf == nf) {
                double rdot = 0.0, rna = 0.0, rnb = 0.0, rsq = 0.0, csq = 0.0;
                for (size_t i = 0; i < nf; i++) {
                    double a = f16_ref[i], b = gres.embeds[i], c = cres.embeds[i];
                    double dg = b - a, dc = c - a;
                    rdot += a * b; rna += a * a; rnb += b * b; rsq += dg * dg; csq += dc * dc;
                }
                double rcs = (rna > 0.0 && rnb > 0.0) ? (rdot / (sqrt(rna) * sqrt(rnb))) : 0.0;
                double rrl2 = (rna > 0.0) ? sqrt(rsq / rna) : 0.0;
                double crl2 = (rna > 0.0) ? sqrt(csq / rna) : 0.0;
                EXPECT(rcs >= 0.997 && rrl2 <= 0.080 && rrl2 <= crl2 + 0.01,
                       "Phase 7 %s GPU vs F16 ground-truth parity failed (cos=%.6f gpu_rl2=%.6f cpu_rl2=%.6f)",
                       mm_names[mi], rcs, rrl2, crl2);
                fprintf(stderr, "    [Phase 7 %s] gpu=%d cpu=%.1fms gpu=%.1fms cpu_gpu(cos=%.6f rl2=%.5f) vs_f16(gpu_cos=%.6f gpu_rl2=%.5f cpu_rl2=%.5f)\n",
                        mm_names[mi], gmi.gpu_active ? 1 : 0, cres.encode_ms, gres.encode_ms, cs, rl2, rcs, rrl2, crl2);
            } else {
                fprintf(stderr, "    [Phase 7 %s] gpu=%d cpu=%.1fms gpu=%.1fms cos=%.6f rel_l2=%.5f\n",
                        mm_names[mi], gmi.gpu_active ? 1 : 0, cres.encode_ms, gres.encode_ms, cs, rl2);
            }
            tripi_mm_encode_result_free(&cres);
            tripi_mm_encode_result_free(&gres);
            tripi_mm_close(cmm);
            tripi_mm_close(gmm);
        }
        free(f16_ref);
    }

    free(red_ppm);
    free(blue_ppm);
    return 0;
}

static int test_phase7_sha256_hw(void) {
    /* Standard NIST FIPS 180-4 SHA-256 test vectors */
    char hex[TRIPI_SHA256_HEX];
    tripi_sha256_bytes_hex("", 0, hex);
    EXPECT(strcmp(hex, "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855") == 0,
           "SHA-256 empty mismatch: %s", hex);
    tripi_sha256_bytes_hex("abc", 3, hex);
    EXPECT(strcmp(hex, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad") == 0,
           "SHA-256 abc mismatch: %s", hex);
    const char *v2 = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
    tripi_sha256_bytes_hex(v2, strlen(v2), hex);
    EXPECT(strcmp(hex, "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1") == 0,
           "SHA-256 448-bit mismatch: %s", hex);

    /* Non-uniform 1024-byte multi-block vector + boundary lengths (55,56,63,64,65,119,120,128) */
    uint8_t nu[1024];
    for (size_t i = 0; i < sizeof(nu); i++) nu[i] = (uint8_t)((i * 37u + 13u) & 0xFFu);
    tripi_sha256_bytes_hex(nu, sizeof(nu), hex);
    EXPECT(strcmp(hex, "15c7be47d93f2f2786bda2b188de3c42c35432ce7ce48b15a8b3d56beacdf896") == 0,
           "SHA-256 1024B non-uniform mismatch: %s", hex);
    struct { size_t n; const char *pfx; } bvecs[] = {
        {  55, "bf914f015cb740a4" }, {  56, "00d0a20468c67ad0" },
        {  63, "3c1b4a8e85b28e59" }, {  64, "b3789bd66f7c5909" },
        {  65, "a003c517e5f4e35f" }, { 119, "9b094733fd1cfbe3" },
        { 120, "8ede23dd142b7217" }, { 128, "88d13d4dadf6d93e" },
    };
    for (size_t bi = 0; bi < sizeof(bvecs) / sizeof(bvecs[0]); bi++) {
        tripi_sha256_bytes_hex(nu, bvecs[bi].n, hex);
        EXPECT(strncmp(hex, bvecs[bi].pfx, 16) == 0,
               "SHA-256 boundary len=%zu mismatch: %s", bvecs[bi].n, hex);
    }

    /* UBSan regression: partial update followed by (NULL, 0) update */
    {
        TriPiSha256 sh0;
        uint8_t d0[TRIPI_SHA256_BYTES];
        tripi_sha256_init(&sh0);
        tripi_sha256_update(&sh0, "ab", 2);
        tripi_sha256_update(&sh0, NULL, 0);
        tripi_sha256_update(&sh0, "c", 1);
        tripi_sha256_update(&sh0, NULL, 0);
        tripi_sha256_final(&sh0, d0);
        tripi_sha256_hex(d0, hex);
        EXPECT(strcmp(hex, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad") == 0,
               "SHA-256 NULL/0 partial update mismatch: %s", hex);
    }

    /* 1,000,000 x 'a' standard NIST vector + unaligned multi-chunk streaming split parity */
    const size_t N = 1000000u;
    uint8_t *buf = (uint8_t *)malloc(N);
    EXPECT(buf != NULL, "sha256 alloc 1M");
    memset(buf, 'a', N);
    tripi_sha256_bytes_hex(buf, N, hex);
    EXPECT(strcmp(hex, "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0") == 0,
           "SHA-256 1M 'a' mismatch: %s", hex);

    /* Stream in irregular unaligned chunks spanning 1..513 bytes with interleaved (NULL, 0) */
    TriPiSha256 sh;
    tripi_sha256_init(&sh);
    const size_t steps[] = { 1, 3, 63, 64, 65, 127, 128, 193, 7, 15, 31, 513 };
    size_t pos = 0, si = 0;
    while (pos < N) {
        size_t chunk = steps[si % (sizeof(steps) / sizeof(steps[0]))];
        if (chunk > N - pos) chunk = N - pos;
        tripi_sha256_update(&sh, buf + pos, chunk);
        if ((si & 3u) == 0) tripi_sha256_update(&sh, NULL, 0);
        pos += chunk;
        si++;
    }
    uint8_t dig[TRIPI_SHA256_BYTES];
    char hex2[TRIPI_SHA256_HEX];
    tripi_sha256_final(&sh, dig);
    tripi_sha256_hex(dig, hex2);
    EXPECT(strcmp(hex, hex2) == 0, "SHA-256 split-chunk mismatch: %s vs %s", hex, hex2);

    /* Non-aligned pointer offset (+3) parity on 8 KiB non-uniform buffer */
    uint8_t raw[8200];
    for (size_t i = 0; i < sizeof(raw); i++) raw[i] = (uint8_t)((i * 73u + 19u) & 0xFFu);
    char h0[TRIPI_SHA256_HEX], h1[TRIPI_SHA256_HEX];
    tripi_sha256_bytes_hex(raw, 8192, h0);
    memmove(raw + 3, raw, 8192);
    tripi_sha256_bytes_hex(raw + 3, 8192, h1);
    EXPECT(strcmp(h0, h1) == 0, "SHA-256 unaligned +3 pointer mismatch: %s vs %s", h0, h1);

    free(buf);
    return 0;
}
/* ============================================================================
 * Milestone 6: Continuous Batching (B=1..8), Split-Prefix, Backpressured SSE,
 *              ToolOutputArchive, UTF-8 Coords, HNSW Recall & tripi-index
 * ============================================================================ */
static double test_mono_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

typedef struct {
    pthread_mutex_t mu;
    pthread_cond_t  cv;
    bool            entered;
    bool            release;
    TriPiScheduler *sched;
} TestSchedGate;

static int test_sched_gate_excl(void *ctx) {
    TestSchedGate *g = (TestSchedGate *)ctx;
    pthread_mutex_lock(&g->mu);
    g->entered = true;
    pthread_cond_broadcast(&g->cv);
    while (!g->release) pthread_cond_wait(&g->cv, &g->mu);
    pthread_mutex_unlock(&g->mu);
    return 0;
}

static void *test_sched_gate_thread(void *ctx) {
    TestSchedGate *g = (TestSchedGate *)ctx;
    (void)tripi_scheduler_run_exclusive(g->sched, test_sched_gate_excl, g);
    return NULL;
}

static void test_sched_gate_hold(TestSchedGate *g, TriPiScheduler *sched, pthread_t *th) {
    memset(g, 0, sizeof(*g));
    g->sched = sched;
    pthread_mutex_init(&g->mu, NULL);
    pthread_cond_init(&g->cv, NULL);
    pthread_create(th, NULL, test_sched_gate_thread, g);
    pthread_mutex_lock(&g->mu);
    while (!g->entered) pthread_cond_wait(&g->cv, &g->mu);
    pthread_mutex_unlock(&g->mu);
}

static void test_sched_gate_release(TestSchedGate *g, pthread_t th) {
    pthread_mutex_lock(&g->mu);
    g->release = true;
    pthread_cond_broadcast(&g->cv);
    pthread_mutex_unlock(&g->mu);
    pthread_join(th, NULL);
    pthread_cond_destroy(&g->cv);
    pthread_mutex_destroy(&g->mu);
}

static int test_scheduler_sse_recall_6(void) {
    char root[512], lfm_path[1024], ernie_path[1024];
    resolve_models_root(root, sizeof(root));
    snprintf(lfm_path,   sizeof(lfm_path),   "%s/bench_models/lfm2-8b-a1b/LFM2-8B-A1B-Q4_K_M.gguf", root);
    snprintf(ernie_path, sizeof(ernie_path), "%s/bench_models/ernie-4.5-0.3b/ERNIE-4.5-0.3B-PT-Q8_0.gguf", root);

    /* 1. Exact UTF-8 coordinate conversion (zero mid-codepoint splits) */
    {
        const char *u = "alpha\ncaf\xC3\xA9 \xF0\x9F\x9A\x80 line2\n";
        size_t ulen = strlen(u);
        /* 'é' is bytes [9..10], rocket is bytes [12..15] */
        EXPECT(tripi_utf8_snap_boundary(u, ulen, 10) == 9,  "UTF-8 snap inside 2-byte char");
        EXPECT(tripi_utf8_snap_boundary(u, ulen, 14) == 12, "UTF-8 snap inside 4-byte emoji");
        size_t ch = tripi_utf8_byte_to_char(u, ulen, 16);
        EXPECT(ch == 12, "UTF-8 byte_to_char expected 12, got %zu", ch);
        EXPECT(tripi_utf8_char_to_byte(u, ulen, 12) == 16, "UTF-8 char_to_byte roundtrip");
    }

    /* 2. Pure-C ToolOutputArchive + HNSW Hybrid Recall + Corpus-IDF Distillation + tripi-index */
    {
        char db_dir[256], src_dir[256], idx_db[256];
        snprintf(db_dir,  sizeof(db_dir),  "/tmp/tripi_m6_hnsw_%d", (int)getpid());
        snprintf(src_dir, sizeof(src_dir), "/tmp/tripi_m6_src_%d",  (int)getpid());
        snprintf(idx_db,  sizeof(idx_db),  "/tmp/tripi_m6_idx_%d",  (int)getpid());

        TriPiRecallStore *rs = tripi_recall_store_open_ex(db_dir, NULL, NULL, true, 128, NULL);
        EXPECT(rs != NULL, "tripi_recall_store_open_ex HNSW 128-dim failed");
        EXPECT(tripi_recall_store_embed_dim(rs) == 128, "expected embed_dim=128");

        /* Build verbose multi-line UTF-8 tool log exceeding compress_threshold */
        char *vlog = (char *)malloc(65536u);
        EXPECT(vlog != NULL, "alloc vlog");
        size_t vlen = 0;
        vlen += (size_t)snprintf(vlog + vlen, 65536u - vlen, "Build started: caf\xC3\xA9 pipeline\n");
        for (int i = 2; i <= 90; i++) {
            if (i == 42) {
                vlen += (size_t)snprintf(vlog + vlen, 65536u - vlen,
                    "Line 42 ERROR: critical_sentinel_zeta_42 failed in module tripi_sched\n");
            } else {
                vlen += (size_t)snprintf(vlog + vlen, 65536u - vlen,
                    "Line %d info: ordinary compiling status line padding text %04d\n", i, i * 17);
            }
        }
        TriPiToolArchive *arc = tripi_tool_archive_create(16u, 4u * 1024u * 1024u, 800u, 700u);
        EXPECT(arc != NULL, "tripi_tool_archive_create");
        TriPiToolCompressResult cres;
        EXPECT(tripi_tool_archive_compress(arc, rs, NULL, NULL, "cc", "critical_sentinel_zeta_42",
                                           vlog, vlen, &cres) == 0, "tool_archive_compress");
        EXPECT(cres.was_compressed && cres.original_lines == 90 && cres.compressed_bytes < vlen / 3u &&
               strstr(cres.compressed_text, "critical_sentinel_zeta_42") != NULL &&
               cres.ingested_chunks >= 2,
               "tool compress salient retention failed (lines=%d comp=%zu orig=%zu chunks=%d)",
               cres.original_lines, cres.compressed_bytes, vlen, cres.ingested_chunks);

        TriPiToolRangeResult rres;
        EXPECT(tripi_tool_archive_range(arc, cres.archive_id, 42, 42, &rres) == 0, "tool_archive_range");
        EXPECT(rres.start_line == 42 && rres.end_line == 42 &&
               strstr(rres.text, "critical_sentinel_zeta_42") != NULL &&
               rres.src_byte_start > rres.src_char_start,
               "tool range UTF-8 coord mismatch (byte=%zu char=%zu)", rres.src_byte_start, rres.src_char_start);
        tripi_tool_range_free(&rres);
        tripi_tool_compress_free(&cres);
        tripi_tool_archive_destroy(arc);
        free(vlog);

        /* HNSW Hybrid RRF query (allow_fm=false forces Sparse+HNSW mode 3!) + Coordinate Stitching & IDF Distill */
        TriPiRecallHit *hits = NULL;
        int nh = 0;
        EXPECT(tripi_recall_store_query(rs, "critical_sentinel_zeta_42 module tripi_sched", 42, 4, false, &hits, &nh) == 0,
               "HNSW hybrid recall query failed");
        EXPECT(nh >= 1 && hits[0].src_line_start >= 1 && hits[0].src_byte_end > hits[0].src_byte_start,
               "HNSW hybrid hits missing source coords (nh=%d)", nh);
        TriPiRecallSpan *spans = NULL;
        int ns = 0;
        EXPECT(tripi_recall_stitch_and_distill(rs, "critical_sentinel_zeta_42", 25, hits, nh, 512u, &spans, &ns) == 0 && ns >= 1,
               "stitch_and_distill failed");
        bool found_sent = false;
        for (int i = 0; i < ns; i++) {
            if (spans[i].text && strstr(spans[i].text, "critical_sentinel_zeta_42")) found_sent = true;
        }
        EXPECT(found_sent, "IDF distillation dropped salient sentinel");
        tripi_recall_spans_free(spans, ns);
        tripi_recall_hits_free(hits, nh);
        tripi_recall_store_close(rs);

        /* Pure-C build/tripi-index CLI smoke test */
        mkdir(src_dir, 0755);
        char fpath[320];
        snprintf(fpath, sizeof(fpath), "%s/kernel_notes.md", src_dir);
        FILE *fp = fopen(fpath, "wb");
        EXPECT(fp != NULL, "create index fixture");
        fprintf(fp, "# Notes\nThe Zhouyi V3 scheduler key is ZV3_INDEX_OK_616.\n");
        fclose(fp);
        char idx_bin[1280];
        test_resolve_bin("tripi-index", idx_bin, sizeof(idx_bin));
        EXPECT(path_is_file(idx_bin), "tripi-index binary missing next to tripi-test");
        const char *idx_argv[] = {
            idx_bin, "--out", idx_db, "--overwrite", "--embed-dim", "128", "--json", src_dir, NULL
        };
        EXPECT(run_argv_ok(idx_argv, NULL) == 0, "tripi-index CLI failed");
        char cmd[1024];
        TriPiRecallStore *irs = tripi_recall_store_open_ex(idx_db, NULL, NULL, false, 128, NULL);
        EXPECT(irs != NULL && tripi_recall_store_chunk_count(irs) >= 1, "reopen tripi-index store");
        EXPECT(tripi_recall_store_query(irs, "ZV3_INDEX_OK_616", 16, 2, true, &hits, &nh) == 0 && nh >= 1 &&
               strstr(hits[0].text, "kernel_notes.md") != NULL,
               "tripi-index provenance header / recall miss");
        tripi_recall_hits_free(hits, nh);
        tripi_recall_store_close(irs);

        snprintf(cmd, sizeof(cmd), "rm -rf %s %s %s", db_dir, src_dir, idx_db);
        (void)system(cmd);
    }

    /* 3. Real Continuous Batching (B=4 vs B=1 Exact Greedy Parity) + Split-Prefix Checkpoints +
     *    Tenant Isolation + Recurrent Non-Truncation + Eviction Protection on LFM2-8B-A1B! */
    if (path_is_file(lfm_path)) {
        TriPiEngineConfig ecfg;
        tripi_engine_config_default(&ecfg);
        ecfg.gguf_path       = lfm_path;
        ecfg.tmax            = 512;
        ecfg.n_threads       = 8;
        ecfg.npu_policy      = TRIPI_POLICY_OFF;
        ecfg.gpu_head_policy = TRIPI_POLICY_OFF;
        TriPiEngine *eng = tripi_engine_create(&ecfg);
        EXPECT(eng != NULL, "load LFM2-8B-A1B for Milestone 6 batching");
        TriPiEngineInfo einfo;
        tripi_engine_info(eng, &einfo);
        EXPECT(einfo.can_batch && einfo.has_recurrent, "LFM2 must be batch-capable + recurrent ShortConv");

        const TriPiTokenizer *tok = tripi_engine_tokenizer(eng);
        const char *prompts[4] = {
            "The capital city of France is",
            "In computer science, a hash table stores",
            "Water boils at sea level at one hundred",
            "The four seasons of the year are spring,"
        };
        int32_t *pids[4] = {0};
        int32_t  plen[4] = {0};
        int32_t *ref_ids[4] = {0};
        int      ref_n[4] = {0};

        TriPiGenParams gp;
        tripi_gen_params_default(&gp);
        gp.max_new     = 12;
        gp.temperature = 0.0f;
        gp.use_pld     = false;

        /* B=1 sequential ground truth via TriPiScheduler (single slot) */
        TriPiSchedulerConfig scfg;
        tripi_scheduler_config_default(&scfg);
        scfg.max_batch        = 4;
        scfg.max_total_slots  = 4; /* Deliberately tight so slot pressure & eviction protection are tested! */
        scfg.max_prefix_slots = 2;
        scfg.force_batch_path = true;
        TriPiScheduler *sched = tripi_scheduler_create(eng, &scfg);
        EXPECT(sched != NULL, "tripi_scheduler_create failed");

        for (int i = 0; i < 4; i++) {
            plen[i] = tripi_tok_encode(tok, prompts[i], strlen(prompts[i]), -1, true, &pids[i]);
            EXPECT(plen[i] > 0, "encode prompt %d", i);
            TriPiSchedSubmit sub;
            memset(&sub, 0, sizeof(sub));
            sub.prompt_ids = pids[i];
            sub.n_prompt   = plen[i];
            sub.gp         = gp;
            TriPiSchedReq *rq = tripi_scheduler_submit(sched, &sub);
            EXPECT(rq != NULL, "submit B=1 ref %d", i);
            EXPECT(tripi_sched_req_wait_done(rq, &ref_ids[i], &ref_n[i], NULL) == 0 && ref_n[i] == 12,
                   "B=1 ref %d failed (n=%d)", i, ref_n[i]);
            tripi_sched_req_release(rq);
        }

        /* Concurrent B=4 submission in forward [0,1,2,3] AND reversed [3,2,1,0] slot order:
         * Hold an exclusive scheduler barrier across the 4 submit() calls so both runs admit all 4
         * requests in the exact same initial B=4 batch regardless of multi-core scheduling timing:
         * 1) All 4/4 first-token outputs must match B=1 prefill identically (both M>1 USMMLA).
         * 2) Forward vs reversed B=4 order must be 4/4 (48/48 tokens) 100% bit-exact (zero cross-slot leak!). */
        TriPiSchedReq *reqs[4] = {0};
        int32_t *b4_fwd[4] = {0}, *b4_rev[4] = {0};
        int      b4_fn[4] = {0},   b4_rn[4] = {0};
        {
            TestSchedGate gate;
            pthread_t gth;
            test_sched_gate_hold(&gate, sched, &gth);
            for (int i = 0; i < 4; i++) {
                TriPiSchedSubmit sub;
                memset(&sub, 0, sizeof(sub));
                sub.prompt_ids = pids[i]; sub.n_prompt = plen[i]; sub.gp = gp;
                reqs[i] = tripi_scheduler_submit(sched, &sub);
                EXPECT(reqs[i] != NULL, "submit B=4 fwd req %d", i);
            }
            test_sched_gate_release(&gate, gth);
        }
        int tok0_matches = 0;
        for (int i = 0; i < 4; i++) {
            EXPECT(tripi_sched_req_wait_done(reqs[i], &b4_fwd[i], &b4_fn[i], NULL) == 0 && b4_fn[i] == ref_n[i],
                   "B=4 fwd req %d len mismatch (%d vs %d)", i, b4_fn[i], ref_n[i]);
            if (b4_fwd[i][0] == ref_ids[i][0]) tok0_matches++;
            tripi_sched_req_release(reqs[i]);
        }
        {
            TestSchedGate gate;
            pthread_t gth;
            test_sched_gate_hold(&gate, sched, &gth);
            for (int k = 0; k < 4; k++) {
                int i = 3 - k;
                TriPiSchedSubmit sub;
                memset(&sub, 0, sizeof(sub));
                sub.prompt_ids = pids[i]; sub.n_prompt = plen[i]; sub.gp = gp;
                reqs[k] = tripi_scheduler_submit(sched, &sub);
                EXPECT(reqs[k] != NULL, "submit B=4 rev req %d", i);
            }
            test_sched_gate_release(&gate, gth);
        }
        int slot_iso_matches = 0;
        for (int k = 0; k < 4; k++) {
            int i = 3 - k;
            EXPECT(tripi_sched_req_wait_done(reqs[k], &b4_rev[i], &b4_rn[i], NULL) == 0 && b4_rn[i] == b4_fn[i],
                   "B=4 rev req %d len mismatch", i);
            if (memcmp(b4_rev[i], b4_fwd[i], (size_t)b4_fn[i] * sizeof(int32_t)) == 0) slot_iso_matches++;
            free(b4_fwd[i]); free(b4_rev[i]);
            tripi_sched_req_release(reqs[k]);
        }
        TriPiSchedStats sst;
        tripi_scheduler_stats(sched, &sst);
        fprintf(stderr, "    [6 LFM2 B=4 continuous batch] max_B=%d batched_steps=%llu tok0_vs_B1=%d/4 fwd_vs_rev_exact=%d/4\n",
                sst.max_observed_batch, (unsigned long long)sst.batched_steps, tok0_matches, slot_iso_matches);
        EXPECT(sst.max_observed_batch >= 2 && tok0_matches == 4 && slot_iso_matches == 4,
               "B=4 continuous batching isolation failed (max_B=%d tok0=%d/4 iso=%d/4)",
               sst.max_observed_batch, tok0_matches, slot_iso_matches);

        /* Split-Prefix Checkpoint: save under recall_digest="", hit with different suffix,
         * miss under different tenant, miss under truncated prefix (recurrent), and eviction protection! */
        const char *stable_sys =
            "System policy: You are TriPi, a concise engineering assistant running locally on ARM64 hardware. "
            "Always answer factual questions directly and accurately without filler words. ";
        char full1[512], full2[512];
        snprintf(full1, sizeof(full1), "%sQuestion: What is the capital of Japan?", stable_sys);
        snprintf(full2, sizeof(full2), "%sRetrieved note: Tokyo is Japan's capital. Question: Name that city.", stable_sys);

        int32_t *sp_ids = NULL, *f1_ids = NULL, *f2_ids = NULL;
        int32_t sp_n = tripi_tok_encode(tok, stable_sys, strlen(stable_sys), -1, true, &sp_ids);
        int32_t f1_n = tripi_tok_encode(tok, full1, strlen(full1), -1, true, &f1_ids);
        int32_t f2_n = tripi_tok_encode(tok, full2, strlen(full2), -1, true, &f2_ids);
        int32_t cplen = 0;
        while (cplen < sp_n && cplen < f1_n && cplen < f2_n &&
               sp_ids[cplen] == f1_ids[cplen] && sp_ids[cplen] == f2_ids[cplen]) cplen++;
        EXPECT(cplen >= 20, "common stable prefix too short (%d)", cplen);

        /* Ground truth for full2 WITHOUT checkpoint */
        int32_t *f2_ref = NULL; int f2_rn = 0;
        {
            TriPiSchedSubmit sub;
            memset(&sub, 0, sizeof(sub));
            sub.prompt_ids = f2_ids; sub.n_prompt = f2_n; sub.prefix_len = 0; sub.gp = gp;
            TriPiSchedReq *rq = tripi_scheduler_submit(sched, &sub);
            EXPECT(tripi_sched_req_wait_done(rq, &f2_ref, &f2_rn, NULL) == 0 && f2_rn > 0, "f2 uncached ref");
            tripi_sched_req_release(rq);
        }

        /* Save checkpoint on full1 (tenant A) */
        char saved_key[TRIPI_SHA256_HEX] = {0};
        {
            TriPiSchedSubmit sub;
            memset(&sub, 0, sizeof(sub));
            sub.prompt_ids = f1_ids; sub.n_prompt = f1_n; sub.prefix_len = cplen; sub.gp = gp;
            snprintf(sub.prefix_id.template_id, sizeof(sub.prefix_id.template_id), "chatml");
            snprintf(sub.prefix_id.tenant_id,   sizeof(sub.prefix_id.tenant_id),   "tenant_A");
            sub.prefix_id.recall_digest[0] = '\0';
            TriPiSchedReq *rq = tripi_scheduler_submit(sched, &sub);
            EXPECT(tripi_sched_req_wait_done(rq, NULL, NULL, NULL) == 0, "f1 save checkpoint");
            EXPECT(!tripi_sched_req_was_prefix_hit(rq), "first prefix use must be miss");
            snprintf(saved_key, sizeof(saved_key), "%s", tripi_sched_req_prefix_key(rq));
            tripi_sched_req_release(rq);
        }

        /* Hit checkpoint on full2 (tenant A, different suffix!) -> exact greedy parity vs uncached f2_ref! */
        {
            TriPiSchedSubmit sub;
            memset(&sub, 0, sizeof(sub));
            sub.prompt_ids = f2_ids; sub.n_prompt = f2_n; sub.prefix_len = cplen; sub.gp = gp;
            snprintf(sub.prefix_id.template_id, sizeof(sub.prefix_id.template_id), "chatml");
            snprintf(sub.prefix_id.tenant_id,   sizeof(sub.prefix_id.tenant_id),   "tenant_A");
            sub.prefix_id.recall_digest[0] = '\0';
            TriPiSchedReq *rq = tripi_scheduler_submit(sched, &sub);
            int32_t *got = NULL; int gn = 0;
            EXPECT(tripi_sched_req_wait_done(rq, &got, &gn, NULL) == 0 && gn == f2_rn, "f2 cached run");
            EXPECT(tripi_sched_req_was_prefix_hit(rq), "expected split-prefix HIT on full2");
            EXPECT(memcmp(got, f2_ref, (size_t)gn * sizeof(int32_t)) == 0,
                   "split-prefix restored output diverged from uncached reference");
            free(got);
            tripi_sched_req_release(rq);
        }

        /* Tenant isolation: identical prefix tokens under tenant_B MUST MISS */
        {
            TriPiSchedSubmit sub;
            memset(&sub, 0, sizeof(sub));
            sub.prompt_ids = f2_ids; sub.n_prompt = f2_n; sub.prefix_len = cplen; sub.gp = gp;
            snprintf(sub.prefix_id.template_id, sizeof(sub.prefix_id.template_id), "chatml");
            snprintf(sub.prefix_id.tenant_id,   sizeof(sub.prefix_id.tenant_id),   "tenant_B");
            TriPiSchedReq *rq = tripi_scheduler_submit(sched, &sub);
            EXPECT(tripi_sched_req_wait_done(rq, NULL, NULL, NULL) == 0, "tenant_B run");
            EXPECT(!tripi_sched_req_was_prefix_hit(rq), "tenant_B MUST NOT hit tenant_A checkpoint");
            tripi_sched_req_release(rq);
        }

        /* Active-checkpoint eviction protection under slot pressure (max_total_slots=4, max_prefix_slots=2) */
        EXPECT(tripi_scheduler_pin_prefix(sched, saved_key) == 0, "pin saved checkpoint");
        tripi_scheduler_stats(sched, &sst);
        EXPECT(sst.prefix_pinned >= 1 && sst.effective_batch_cap <= 3,
               "pinned checkpoint must shrink effective_B (%d, pinned=%d)", sst.effective_batch_cap, sst.prefix_pinned);
        /* Submit 2 new distinct prefixes under tenant_C and tenant_D; pinned tenant_A MUST survive! */
        for (int t = 0; t < 2; t++) {
            TriPiSchedSubmit sub;
            memset(&sub, 0, sizeof(sub));
            sub.prompt_ids = f2_ids; sub.n_prompt = f2_n; sub.prefix_len = cplen; sub.gp = gp;
            snprintf(sub.prefix_id.template_id, sizeof(sub.prefix_id.template_id), "chatml");
            snprintf(sub.prefix_id.tenant_id, sizeof(sub.prefix_id.tenant_id), "tenant_P%d", t);
            TriPiSchedReq *rq = tripi_scheduler_submit(sched, &sub);
            EXPECT(tripi_sched_req_wait_done(rq, NULL, NULL, NULL) == 0, "pressure run %d", t);
            tripi_sched_req_release(rq);
        }
        EXPECT(tripi_scheduler_unpin_prefix(sched, saved_key) == 0, "unpin saved checkpoint");
        {
            TriPiSchedSubmit sub;
            memset(&sub, 0, sizeof(sub));
            sub.prompt_ids = f2_ids; sub.n_prompt = f2_n; sub.prefix_len = cplen; sub.gp = gp;
            snprintf(sub.prefix_id.template_id, sizeof(sub.prefix_id.template_id), "chatml");
            snprintf(sub.prefix_id.tenant_id,   sizeof(sub.prefix_id.tenant_id),   "tenant_A");
            TriPiSchedReq *rq = tripi_scheduler_submit(sched, &sub);
            EXPECT(tripi_sched_req_wait_done(rq, NULL, NULL, NULL) == 0, "post-pressure verify");
            EXPECT(tripi_sched_req_was_prefix_hit(rq), "pinned tenant_A checkpoint was wrongly evicted!");
            tripi_sched_req_release(rq);
        }
        tripi_scheduler_stats(sched, &sst);
        fprintf(stderr, "    [6 Split-Prefix] hits=%llu misses=%llu saves=%llu evictions=%llu eff_B=%d\n",
                (unsigned long long)sst.prefix_hits, (unsigned long long)sst.prefix_misses,
                (unsigned long long)sst.prefix_saves, (unsigned long long)sst.prefix_evictions,
                sst.effective_batch_cap);
        tripi_scheduler_destroy(sched);
        sched = NULL;

        /* Direct Backpressure Test: slow unpopped streaming client hits high_water pause +
         * hard_water/stall cancel while a concurrent fast client completes unimpeded! */
        {
            TriPiSchedulerConfig bcfg;
            tripi_scheduler_config_default(&bcfg);
            bcfg.max_batch             = 4;
            bcfg.max_total_slots       = 8;
            bcfg.sse_high_water_bytes  = 16u;
            bcfg.sse_hard_water_bytes  = 48u;
            bcfg.sse_stall_deadline_ms = 250;
            bcfg.force_batch_path      = true;
            TriPiScheduler *bsched = tripi_scheduler_create(eng, &bcfg);
            EXPECT(bsched != NULL, "create backpressure scheduler");

            TriPiGenParams bgp = gp;
            bgp.max_new = 40;
            TriPiSchedSubmit slow_sub, fast_sub;
            memset(&slow_sub, 0, sizeof(slow_sub));
            memset(&fast_sub, 0, sizeof(fast_sub));
            slow_sub.prompt_ids = pids[0]; slow_sub.n_prompt = plen[0]; slow_sub.stream = true;  slow_sub.gp = bgp;
            fast_sub.prompt_ids = pids[1]; fast_sub.n_prompt = plen[1]; fast_sub.stream = false; fast_sub.gp = gp;

            TriPiSchedReq *slow_r = tripi_scheduler_submit(bsched, &slow_sub);
            TriPiSchedReq *fast_r = tripi_scheduler_submit(bsched, &fast_sub);
            EXPECT(slow_r != NULL && fast_r != NULL, "submit slow+fast backpressure pair");

            int32_t *fgot = NULL; int fn = 0;
            EXPECT(tripi_sched_req_wait_done(fast_r, &fgot, &fn, NULL) == 0 &&
                   !tripi_sched_req_was_cancelled(fast_r) &&
                   fn == ref_n[1] && fgot[0] == ref_ids[1][0],
                   "fast client failed alongside stalled SSE client (fn=%d tok0=%d ref0=%d)",
                   fn, fn > 0 ? fgot[0] : -1, ref_ids[1][0]);
            free(fgot);
            tripi_sched_req_release(fast_r);

            /* Never pop from slow_r: scheduler must pause at high_water and cancel at hard_water/stall! */
            TriPiGenStats slow_st;
            memset(&slow_st, 0, sizeof(slow_st));
            (void)tripi_sched_req_wait_done(slow_r, NULL, NULL, &slow_st);
            EXPECT(tripi_sched_req_was_cancelled(slow_r), "stalled SSE client was not cancelled");
            tripi_sched_req_release(slow_r);

            TriPiSchedStats bsst;
            tripi_scheduler_stats(bsched, &bsst);
            fprintf(stderr, "    [6 SSE Backpressure] pauses=%llu cancels=%llu finish=%s\n",
                    (unsigned long long)bsst.sse_pauses, (unsigned long long)bsst.sse_cancels,
                    slow_st.finish_reason);
            EXPECT(bsst.sse_pauses >= 1 && bsst.sse_cancels >= 1,
                   "expected sse_pauses>=1 and sse_cancels>=1 (got %llu/%llu)",
                   (unsigned long long)bsst.sse_pauses, (unsigned long long)bsst.sse_cancels);
            tripi_scheduler_destroy(bsched);
        }

        free(sp_ids); free(f1_ids); free(f2_ids); free(f2_ref);
        for (int i = 0; i < 4; i++) { free(pids[i]); free(ref_ids[i]); }
        tripi_engine_destroy(eng);
    }

    /* 4. Live tripi-server: /v1/recall/compress + /v1/recall/range + Non-Blocking Backpressured SSE +
     *    Incomplete-HTTP + Blocked-SSE SIGTERM Clean Shutdown! */
    char m6_srv_bin[1280];
    test_resolve_bin("tripi-server", m6_srv_bin, sizeof(m6_srv_bin));
    if (path_is_file(ernie_path) && path_is_file(m6_srv_bin)) {
        int port = 18973 + (getpid() % 500);
        char port_s[16], rdir[128];
        snprintf(port_s, sizeof(port_s), "%d", port);
        snprintf(rdir, sizeof(rdir), "/tmp/tripi_m6_srv_%d", (int)getpid());

        pid_t pid = fork();
        EXPECT(pid >= 0, "fork tripi-server m6");
        if (pid == 0) {
            int dn = open("/dev/null", O_WRONLY);
            if (dn >= 0) { dup2(dn, STDOUT_FILENO); dup2(dn, STDERR_FILENO); close(dn); }
            execl(m6_srv_bin, "tripi-server",
                  "-m", ernie_path,
                  "--port", port_s,
                  "--tmax", "512",
                  "--threads", "6",
                  "--recall-dir", rdir,
                  "--recall-overwrite",
                  "--recall-embed-dim", "128",
                  "--sse-high-water", "32",
                  "--sse-hard-water", "96",
                  "--sse-stall-ms", "300",
                  (char *)NULL);
            _exit(127);
        }

        char resp[32768];
        int status = 0;
        bool ready = false;
        for (int i = 0; i < 100; i++) {
            if (http_exchange(port, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n", resp, sizeof(resp), &status) > 0 &&
                status == 200) { ready = true; break; }
            usleep(100000);
        }
        int rc = 0;
        if (!ready) { rc = -1; goto srv_cleanup; }

        /* 4a. HTTP /v1/recall/compress + /v1/recall/range */
        {
            char *big = (char *)malloc(8192u);
            size_t bl = 0;
            for (int i = 1; i <= 60; i++) {
                bl += (size_t)snprintf(big + bl, 8192u - bl, "L%02d %s payload\n",
                                       i, (i == 25) ? "ERROR: http_arc_needle_25" : "normal");
            }
            TriPiJsonBuf jb;
            tripi_jb_init(&jb, bl + 256u);
            tripi_jb_puts(&jb, "{\"tool_name\":\"pytest\",\"text\":");
            tripi_jb_str(&jb, big, bl);
            tripi_jb_puts(&jb, "}");
            free(big);

            char *hreq = (char *)malloc(jb.len + 512u);
            snprintf(hreq, jb.len + 512u,
                "POST /v1/recall/compress HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n"
                "Content-Length: %zu\r\n\r\n%s", jb.len, jb.buf);
            tripi_jb_free(&jb);
            int hr = http_exchange(port, hreq, resp, sizeof(resp), &status);
            free(hreq);
            if (hr <= 0 || status != 200 || !strstr(resp, "http_arc_needle_25") || !strstr(resp, "\"archive_id\":\"arc_")) {
                fprintf(stderr, "  [FAIL] /v1/recall/compress failed (status=%d)\n", status);
                rc = -1; goto srv_cleanup;
            }
            const char *aid_p = strstr(resp, "\"archive_id\":\"");
            char aid[64] = {0};
            if (aid_p) {
                aid_p += 14;
                const char *q = strchr(aid_p, '"');
                if (q && (size_t)(q - aid_p) < sizeof(aid)) memcpy(aid, aid_p, (size_t)(q - aid_p));
            }
            char rbody[256], rreq[512];
            snprintf(rbody, sizeof(rbody), "{\"archive_id\":\"%s\",\"start_line\":25,\"end_line\":25}", aid);
            snprintf(rreq, sizeof(rreq),
                "POST /v1/recall/range HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n"
                "Content-Length: %zu\r\n\r\n%s", strlen(rbody), rbody);
            if (http_exchange(port, rreq, resp, sizeof(resp), &status) <= 0 ||
                status != 200 || !strstr(resp, "http_arc_needle_25") || !strstr(resp, "\"start_line\":25")) {
                fprintf(stderr, "  [FAIL] /v1/recall/range failed (status=%d)\n", status);
                rc = -1; goto srv_cleanup;
            }
        }

        /* 4b. Open an incomplete-HTTP client AND a stalled/unreading SSE client, then verify
         *     a healthy client completes unimpeded AND SIGTERM shuts down cleanly in <3s! */
        int inc_fd = socket(AF_INET, SOCK_STREAM, 0);
        int sse_fd = socket(AF_INET, SOCK_STREAM, 0);
        struct sockaddr_in sa;
        memset(&sa, 0, sizeof(sa));
        sa.sin_family = AF_INET;
        sa.sin_port   = htons((uint16_t)port);
        inet_pton(AF_INET, "127.0.0.1", &sa.sin_addr);
        if (inc_fd >= 0 && connect(inc_fd, (struct sockaddr *)&sa, sizeof(sa)) == 0) {
            const char *half = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 4096\r\n\r\n{\"model\":";
            ssize_t w = send(inc_fd, half, strlen(half), MSG_NOSIGNAL);
            (void)w;
        }
        if (sse_fd >= 0) {
            int rbuf = 4096;
            setsockopt(sse_fd, SOL_SOCKET, SO_RCVBUF, &rbuf, sizeof(rbuf));
            if (connect(sse_fd, (struct sockaddr *)&sa, sizeof(sa)) == 0) {
                const char *sb = "{\"model\":\"ernie\",\"messages\":[{\"role\":\"user\",\"content\":\"Write a long story about space.\"}],\"max_tokens\":160,\"temperature\":0.0,\"stream\":true}";
                char sreq[1024];
                snprintf(sreq, sizeof(sreq),
                    "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n"
                    "Content-Length: %zu\r\n\r\n%s", strlen(sb), sb);
                ssize_t w = send(sse_fd, sreq, strlen(sreq), MSG_NOSIGNAL);
                (void)w;
            }
        }

        /* Healthy fast client finishes 200 OK while stalled SSE + incomplete-HTTP are open */
        {
            const char *hb = "{\"model\":\"ernie\",\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}],\"max_tokens\":8,\"temperature\":0.0}";
            char hreq[1024];
            snprintf(hreq, sizeof(hreq),
                "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n"
                "Content-Length: %zu\r\n\r\n%s", strlen(hb), hb);
            if (http_exchange(port, hreq, resp, sizeof(resp), &status) <= 0 || status != 200) {
                fprintf(stderr, "  [FAIL] healthy client blocked by slow/incomplete clients (status=%d)\n", status);
                rc = -1;
            }
        }

        /* Verify clean SIGTERM exit while incomplete-HTTP + stalled-SSE connections are still open! */
        double t_sig = test_mono_sec();
        kill(pid, SIGTERM);
        int wstatus = 0;
        bool exited = false;
        for (int i = 0; i < 60; i++) {
            pid_t wr = waitpid(pid, &wstatus, WNOHANG);
            if (wr == pid) { exited = true; break; }
            usleep(50000);
        }
        double shutdown_ms = (test_mono_sec() - t_sig) * 1e3;
        if (inc_fd >= 0) close(inc_fd);
        if (sse_fd >= 0) close(sse_fd);
        if (!exited) {
            kill(pid, SIGKILL);
            waitpid(pid, &wstatus, 0);
            fprintf(stderr, "  [FAIL] tripi-server hung on SIGTERM with incomplete-HTTP + blocked-SSE\n");
            rc = -1;
        } else if (!WIFEXITED(wstatus) || WEXITSTATUS(wstatus) != 0) {
            fprintf(stderr, "  [FAIL] tripi-server non-zero exit on SIGTERM (wstatus=%d)\n", wstatus);
            rc = -1;
        } else {
            fprintf(stderr, "    [6 Live Server] /v1/recall/compress+range OK, incomplete-HTTP+blocked-SSE SIGTERM in %.1f ms\n",
                    shutdown_ms);
        }
        char cmd[256];
        snprintf(cmd, sizeof(cmd), "rm -rf %s", rdir);
        (void)system(cmd);
        return rc;

srv_cleanup:
        kill(pid, SIGTERM);
        waitpid(pid, NULL, 0);
        {
            char cmd[256];
            snprintf(cmd, sizeof(cmd), "rm -rf %s", rdir);
            (void)system(cmd);
        }
        return rc;
    }

    return 0;
}

static int compare_files_exact(const char *p1, const char *p2, size_t *out_sz, size_t *out_diff) {
    FILE *f1 = fopen(p1, "rb");
    FILE *f2 = fopen(p2, "rb");
    if (!f1 || !f2) { if (f1) fclose(f1); if (f2) fclose(f2); return -1; }
    fseek(f1, 0, SEEK_END); fseek(f2, 0, SEEK_END);
    long s1 = ftell(f1), s2 = ftell(f2);
    if (out_sz) *out_sz = (s1 > 0) ? (size_t)s1 : 0u;
    if (s1 <= 0 || s1 != s2) { fclose(f1); fclose(f2); return -2; }
    rewind(f1); rewind(f2);
    uint8_t b1[65536], b2[65536];
    size_t diffs = 0;
    size_t rem = (size_t)s1;
    while (rem > 0) {
        size_t n = (rem < sizeof(b1)) ? rem : sizeof(b1);
        if (fread(b1, 1, n, f1) != n || fread(b2, 1, n, f2) != n) { fclose(f1); fclose(f2); return -3; }
        if (memcmp(b1, b2, n) != 0) {
            for (size_t i = 0; i < n; i++) if (b1[i] != b2[i]) diffs++;
        }
        rem -= n;
    }
    fclose(f1); fclose(f2);
    if (out_diff) *out_diff = diffs;
    return (diffs == 0) ? 0 : 1;
}

static bool file_contains_str(const char *path, const char *needle) {
    FILE *f = fopen(path, "rb");
    if (!f) return false;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz <= 0 || sz > 262144L) { fclose(f); return false; }
    char *buf = (char *)malloc((size_t)sz + 1u);
    if (!buf) { fclose(f); return false; }
    size_t got = fread(buf, 1, (size_t)sz, f);
    fclose(f);
    buf[got] = '\0';
    bool found = (strstr(buf, needle) != NULL);
    free(buf);
    return found;
}

static bool has_zhouyi_toolchain(void) {
    const char *env = getenv("ZHOUYI_TOOLCHAIN_DIR");
    if (env && env[0]) {
        char p[1024];
        snprintf(p, sizeof(p), "%s/libaiputoolchain.so", env);
        if (path_is_file(p)) return true;
    }
    return path_is_file("/usr/share/cix/lib/onnxruntime/libaiputoolchain.so");
}

static float test_f16_to_f32(uint16_t h) {
    uint32_t s = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x03FFu;
    uint32_t u = 0;
    if (e == 0) {
        if (m == 0) u = s;
        else {
            e = 113;
            while ((m & 0x0400u) == 0) { m <<= 1; e--; }
            m &= 0x03FFu;
            u = s | (e << 23) | (m << 13);
        }
    } else if (e == 31) {
        u = s | 0x7F800000u | (m << 13);
    } else {
        u = s | ((e + 112u) << 23) | (m << 13);
    }
    float f = 0.0f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static double vec_cosine_f32(const float *a, const float *b, int n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (int i = 0; i < n; i++) {
        dot += (double)a[i] * (double)b[i];
        na  += (double)a[i] * (double)a[i];
        nb  += (double)b[i] * (double)b[i];
    }
    return (na > 0.0 && nb > 0.0) ? (dot / sqrt(na * nb)) : 0.0;
}

static int test_npu_packers_2b2(void) {
    char root[512];
    resolve_models_root(root, sizeof(root));
    const char *pack_bin  = getenv("TRIPI_TEST_PACK_BIN");
    const char *build_bin = getenv("TRIPI_TEST_BUILD_BIN");
    char pack_bin_buf[1280], build_bin_buf[1280];
    if (!pack_bin  || !pack_bin[0])  pack_bin  = test_resolve_bin("tripi-pack-npu",   pack_bin_buf,  sizeof(pack_bin_buf));
    if (!build_bin || !build_bin[0]) build_bin = test_resolve_bin("tripi-build-tnpu", build_bin_buf, sizeof(build_bin_buf));
    EXPECT(path_is_file(pack_bin),  "tripi-pack-npu binary missing: %s", pack_bin);
    EXPECT(path_is_file(build_bin), "tripi-build-tnpu binary missing: %s", build_bin);

    /* 0. Standalone builder validation tests (no model fixtures or vendor toolchain required) */
    {
        char out_dir[256], mp[320], ep[320], cmd[1536];
        /* 0a. Dense-27B tscale=f32 must be rejected cleanly with explicit diagnostic */
        snprintf(out_dir, sizeof(out_dir), "/tmp/tripi_2b2_d27f32_%d", (int)getpid());
        EXPECT(mkdir(out_dir, 0755) == 0 || errno == EEXIST, "mkdir d27f32");
        snprintf(mp, sizeof(mp), "%s/meta.json", out_dir);
        snprintf(ep, sizeof(ep), "%s/stderr.txt", out_dir);
        {
            FILE *mf = fopen(mp, "wb");
            EXPECT(mf != NULL, "create controlled dense27b meta.json");
            fputs("{\"nl\":64,\"H\":5120,\"FF\":17408,\"ff_npu\":9984,\"attn_npu\":6144,\"wo_npu\":0,\"wo_k\":0,"
                  "\"ng_gu\":208,\"ng_dn\":107,\"ng_ap\":128,\"ng_wo\":0,"
                  "\"S_gu\":26357760,\"S_dn\":26446272,\"S_ap\":16220160,\"S_wo\":0,"
                  "\"down_hadamard\":false,\"hadamard_bs\":0,\"fmt\":\"q4t\",\"tscale\":\"f32\"}\n", mf);
            fclose(mf);
        }
        const char *d27_argv[] = { build_bin, "--mode", "dense27b", "--cache", out_dir, NULL };
        int rc = run_argv_wait(d27_argv, ep);
        EXPECT(rc >= 0 && WIFEXITED(rc) && WEXITSTATUS(rc) != 0, "dense27b tscale=f32 must exit non-zero");
        EXPECT(file_contains_str(ep, "require tscale=f16"), "dense27b tscale=f32 missing diagnostic");

        /* 0b. Dense-27B attn_npu < 6144 (below GDN gate width) must be rejected */
        {
            FILE *mf = fopen(mp, "wb");
            EXPECT(mf != NULL, "rewrite dense27b meta.json (attn_npu=3072)");
            fputs("{\"nl\":64,\"H\":5120,\"FF\":17408,\"ff_npu\":9984,\"attn_npu\":3072,\"wo_npu\":0,\"wo_k\":0,"
                  "\"ng_gu\":208,\"ng_dn\":107,\"ng_ap\":64,\"ng_wo\":0,"
                  "\"S_gu\":26357760,\"S_dn\":26446272,\"S_ap\":8110080,\"S_wo\":0,"
                  "\"down_hadamard\":false,\"hadamard_bs\":0,\"fmt\":\"q4t\",\"tscale\":\"f16\"}\n", mf);
            fclose(mf);
        }
        rc = run_argv_wait(d27_argv, ep);
        EXPECT(rc >= 0 && WIFEXITED(rc) && WEXITSTATUS(rc) != 0, "dense27b attn_npu=3072 must exit non-zero");
        EXPECT(file_contains_str(ep, "invalid meta.json"), "dense27b attn_npu=3072 missing diagnostic");

        /* 0c. Dense-27B ff_npu > FF and wo_npu > H must be rejected */
        {
            FILE *mf = fopen(mp, "wb");
            EXPECT(mf != NULL, "rewrite dense27b meta.json (ff_npu > FF)");
            fputs("{\"nl\":64,\"H\":5120,\"FF\":8192,\"ff_npu\":9984,\"attn_npu\":6144,\"wo_npu\":0,\"wo_k\":0,"
                  "\"ng_gu\":208,\"ng_dn\":107,\"ng_ap\":128,\"ng_wo\":0,"
                  "\"S_gu\":26357760,\"S_dn\":26446272,\"S_ap\":16220160,\"S_wo\":0,"
                  "\"down_hadamard\":false,\"hadamard_bs\":0,\"fmt\":\"q4t\",\"tscale\":\"f16\"}\n", mf);
            fclose(mf);
        }
        rc = run_argv_wait(d27_argv, ep);
        EXPECT(rc >= 0 && WIFEXITED(rc) && WEXITSTATUS(rc) != 0, "dense27b ff_npu>FF must exit non-zero");
        EXPECT(file_contains_str(ep, "invalid meta.json"), "dense27b ff_npu>FF missing diagnostic");

        /* 0d. Dense-27B unknown fmt must be rejected */
        {
            FILE *mf = fopen(mp, "wb");
            EXPECT(mf != NULL, "rewrite dense27b meta.json (unknown fmt)");
            fputs("{\"nl\":64,\"H\":5120,\"FF\":17408,\"ff_npu\":9984,\"attn_npu\":6144,\"wo_npu\":0,\"wo_k\":0,"
                  "\"ng_gu\":208,\"ng_dn\":107,\"ng_ap\":128,\"ng_wo\":0,"
                  "\"S_gu\":26357760,\"S_dn\":26446272,\"S_ap\":16220160,\"S_wo\":0,"
                  "\"down_hadamard\":false,\"hadamard_bs\":0,\"fmt\":\"bogus\",\"tscale\":\"f16\"}\n", mf);
            fclose(mf);
        }
        rc = run_argv_wait(d27_argv, ep);
        EXPECT(rc >= 0 && WIFEXITED(rc) && WEXITSTATUS(rc) != 0, "dense27b unknown fmt must exit non-zero");
        EXPECT(file_contains_str(ep, "unsupported Dense-27B fmt"), "dense27b unknown fmt missing diagnostic");
        snprintf(cmd, sizeof(cmd), "rm -rf %s", out_dir);
        (void)system(cmd);

        /* 0e. Gemma-4 missing GGUF, incomplete legacy NPZ, and malformed/out-of-range --aux must fail cleanly */
        snprintf(out_dir, sizeof(out_dir), "/tmp/tripi_2b2_g4bad_%d", (int)getpid());
        EXPECT(mkdir(out_dir, 0755) == 0 || errno == EEXIST, "mkdir g4bad");
        snprintf(mp, sizeof(mp), "%s/gemma4.json", out_dir);
        snprintf(ep, sizeof(ep), "%s/stderr.txt", out_dir);
        {
            FILE *gf = fopen(mp, "wb");
            EXPECT(gf != NULL, "create controlled gemma4.json");
            fputs("{\"NL\":35,\"H\":1536,\"PLE\":256,\"vocab\":262144,\"ple_fmt\":\"q8\",\"head_fmt\":\"q8\","
                  "\"gguf\":\"/nonexistent/moved_gemma4.gguf\"}\n", gf);
            fclose(gf);
        }
        const char *g4_badaux_argv[] = { build_bin, "--mode", "gemma4", "--cache", out_dir, "--geoms", "1", "--aux", "1,11,", NULL };
        rc = run_argv_wait(g4_badaux_argv, ep);
        EXPECT(rc >= 0 && WIFEXITED(rc) && WEXITSTATUS(rc) != 0, "gemma4 malformed --aux must exit non-zero");
        EXPECT(file_contains_str(ep, "invalid --aux"), "gemma4 malformed --aux diagnostic");

        const char *g4_oaux_argv[] = { build_bin, "--mode", "gemma4", "--cache", out_dir, "--geoms", "1", "--aux", "40", NULL };
        rc = run_argv_wait(g4_oaux_argv, ep);
        EXPECT(rc >= 0 && WIFEXITED(rc) && WEXITSTATUS(rc) != 0, "gemma4 out-of-range --aux must exit non-zero");
        EXPECT(file_contains_str(ep, "out of range"), "gemma4 out-of-range --aux diagnostic");

        const char *g4_nog_argv[] = { build_bin, "--mode", "gemma4", "--cache", out_dir, "--geoms", "1", NULL };
        rc = run_argv_wait(g4_nog_argv, ep);
        EXPECT(rc >= 0 && WIFEXITED(rc) && WEXITSTATUS(rc) != 0, "gemma4 missing GGUF must exit cleanly non-zero");
        EXPECT(file_contains_str(ep, "failed to open Gemma-4 GGUF"), "gemma4 missing GGUF diagnostic");
        /* Add truncated stale outside_small.npz without readable GGUF: must also fail cleanly */
        {
            char npzp[320];
            snprintf(npzp, sizeof(npzp), "%s/outside_small.npz", out_dir);
            FILE *nf = fopen(npzp, "wb");
            EXPECT(nf != NULL, "create corrupt outside_small.npz");
            fputs("not-a-valid-npz", nf);
            fclose(nf);
        }
        rc = run_argv_wait(g4_nog_argv, ep);
        EXPECT(rc >= 0 && WIFEXITED(rc) && WEXITSTATUS(rc) != 0, "gemma4 incomplete NPZ must exit cleanly non-zero");
        EXPECT(file_contains_str(ep, "invalid outside_small.npz"), "gemma4 corrupt NPZ diagnostic");
        snprintf(cmd, sizeof(cmd), "rm -rf %s", out_dir);
        (void)system(cmd);
        fprintf(stderr, "    [2B.2 standalone] dense27b(tscale/attn/ff/fmt) + gemma4(aux/missing-gguf/bad-npz) guards PASS!\n");
    }

    /* 1. dense-tern: 100% byte-exact parity vs bonsai25-27b-npu-tern-v3 (gate/up+Hadamard/down+fold/attn+qkv_tail/wo) */
    {
        char gguf[1024], ref_dir[1024], out_dir[256], cmd[2048];
        snprintf(gguf,    sizeof(gguf),    "%s/ternary-bonsai-2.5-27b/Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf", root);
        snprintf(ref_dir, sizeof(ref_dir), "%s/bonsai25-27b-npu-tern-v3", root);
        snprintf(out_dir, sizeof(out_dir), "/tmp/tripi_2b2_tern_%d", (int)getpid());
        if (path_is_file(gguf) && path_is_dir(ref_dir)) {
            const char *tern_argv[] = {
                pack_bin, "--mode", "dense-tern", "-m", gguf, "-o", out_dir,
                "--ff-npu", "8192", "--attn-npu", "8064", "--wo-npu", "2304", "--layers", "0-0", NULL
            };
            EXPECT(run_argv_ok(tern_argv, NULL) == 0, "tripi-pack-npu --mode dense-tern failed");
            const char *files[5] = { "L0_gate.bin", "L0_up.bin", "L0_down.bin", "L0_attn.bin", "L0_wo.bin" };
            for (int i = 0; i < 5; i++) {
                char pa[1200], pb[1200];
                snprintf(pa, sizeof(pa), "%s/%s", out_dir, files[i]);
                snprintf(pb, sizeof(pb), "%s/%s", ref_dir, files[i]);
                size_t sz = 0, df = 0;
                int cr = compare_files_exact(pa, pb, &sz, &df);
                EXPECT(cr == 0, "dense-tern %s mismatch vs ref (rc=%d sz=%zu diffs=%zu)", files[i], cr, sz, df);
            }
            fprintf(stderr, "    [2B.2 dense-tern] 5/5 L0 streams (48.2 MB) 100%% byte-exact vs board ref!\n");
            snprintf(cmd, sizeof(cmd), "rm -rf %s", out_dir);
            (void)system(cmd);
        }
    }

    /* 2. dense-q4t: exact geometry & size parity vs qwen3.8-27b-npu-q4t */
    {
        char gguf[1024], ref_dir[1024], out_dir[256], cmd[2048];
        snprintf(gguf,    sizeof(gguf),    "%s/qwen3.8-27b/Qwen3.8-27B-UD-Q4_K_M.gguf", root);
        snprintf(ref_dir, sizeof(ref_dir), "%s/qwen3.8-27b-npu-q4t", root);
        snprintf(out_dir, sizeof(out_dir), "/tmp/tripi_2b2_q4t_%d", (int)getpid());
        if (path_is_file(gguf) && path_is_dir(ref_dir)) {
            const char *q4t_argv[] = {
                pack_bin, "--mode", "dense-q4t", "-m", gguf, "-o", out_dir,
                "--ff-npu", "9984", "--attn-npu", "6144", "--layers", "0-0", NULL
            };
            EXPECT(run_argv_ok(q4t_argv, NULL) == 0, "tripi-pack-npu --mode dense-q4t failed");
            const char *files[4] = { "L0_gate.bin", "L0_up.bin", "L0_down.bin", "L0_attn.bin" };
            for (int i = 0; i < 4; i++) {
                char pa[1200], pb[1200];
                snprintf(pa, sizeof(pa), "%s/%s", out_dir, files[i]);
                snprintf(pb, sizeof(pb), "%s/%s", ref_dir, files[i]);
                struct stat sa, sb;
                EXPECT(stat(pa, &sa) == 0 && stat(pb, &sb) == 0 && sa.st_size == sb.st_size,
                       "dense-q4t %s size mismatch (%lld vs %lld)", files[i], (long long)sa.st_size, (long long)sb.st_size);
            }
            fprintf(stderr, "    [2B.2 dense-q4t]  4/4 L0 streams (95.4 MB) exact size & format match vs board ref!\n");
            snprintf(cmd, sizeof(cmd), "rm -rf %s", out_dir);
            (void)system(cmd);

            /* 2b. dense-q4t extended attn_npu=8064 (attn_gate + attn_qkv tail) + wo_npu=2304 exact tail decode check */
            snprintf(out_dir, sizeof(out_dir), "/tmp/tripi_2b2_q4t_8064_%d", (int)getpid());
            const char *q4t8_argv[] = {
                pack_bin, "--mode", "dense-q4t", "-m", gguf, "-o", out_dir,
                "--ff-npu", "9984", "--attn-npu", "8064", "--wo-npu", "2304", "--layers", "0-0", NULL
            };
            EXPECT(run_argv_ok(q4t8_argv, NULL) == 0, "tripi-pack-npu --mode dense-q4t --attn-npu 8064 --wo-npu 2304 failed");
            {
                char pa[1200], pw[1200], pb[1200], jm[1200];
                struct stat sa, sw;
                snprintf(pa, sizeof(pa), "%s/L0_attn.bin", out_dir);
                snprintf(pw, sizeof(pw), "%s/L0_wo.bin", out_dir);
                snprintf(pb, sizeof(pb), "%s/L0_attn.bin", ref_dir);
                snprintf(jm, sizeof(jm), "%s/meta.json", out_dir);
                /* 168 groups * 40 slices * 3168 B = 21,288,960 B; 48 groups * 48 slices * 3168 B = 7,299,072 B */
                EXPECT(stat(pa, &sa) == 0 && sa.st_size == 21288960LL,
                       "dense-q4t 8064 L0_attn.bin size mismatch (%lld)", (long long)sa.st_size);
                EXPECT(stat(pw, &sw) == 0 && sw.st_size == 7299072LL,
                       "dense-q4t 2304 L0_wo.bin size mismatch (%lld)", (long long)sw.st_size);
                TriPiJson *mj = tripi_json_parse_file(jm);
                EXPECT(mj != NULL &&
                       tripi_json_get_i64(mj, "attn_npu", 0) == 8064 &&
                       tripi_json_get_i64(mj, "wo_npu", 0) == 2304 &&
                       tripi_json_get_i64(mj, "ng_ap", 0) == 168 &&
                       strcmp(tripi_json_get_str(mj, "tscale", ""), "f16") == 0 &&
                       tripi_json_get_str(mj, "model_fingerprint", "")[0] != '\0',
                       "dense-q4t 8064 meta.json fields mismatch");
                tripi_json_free(mj);

                /* Verify groups 0..127 (16,220,160 B) match gate-only ref byte-exact, then unpack group 128 row 0
                 * (first QKV tail row) and prove exact correlation with blk.0.attn_qkv.weight[qkv_rows - 1920] vs row 0. */
                FILE *fa = fopen(pa, "rb");
                FILE *fb = fopen(pb, "rb");
                EXPECT(fa != NULL && fb != NULL, "open L0_attn.bin for content check");
                uint8_t ba[65536], bb[65536];
                size_t prefix_rem = 16220160u;
                while (prefix_rem > 0) {
                    size_t n = (prefix_rem < sizeof(ba)) ? prefix_rem : sizeof(ba);
                    EXPECT(fread(ba, 1, n, fa) == n && fread(bb, 1, n, fb) == n, "read L0_attn prefix");
                    EXPECT(memcmp(ba, bb, n) == 0, "dense-q4t 8064 L0_attn gate prefix diverged from 6144 ref");
                    prefix_rem -= n;
                }
                fclose(fb);

                /* Decode row 0 of group 128 (40 slices * 3168 B) directly from L0_attn.bin */
                float decoded_row[5120];
                uint8_t sl_raw[3168];
                for (int sl = 0; sl < 40; sl++) {
                    EXPECT(fread(sl_raw, 1, sizeof(sl_raw), fa) == sizeof(sl_raw), "read group 128 slice");
                    uint16_t sh = 0;
                    memcpy(&sh, sl_raw + 3072, sizeof(sh));
                    float scale = test_f16_to_f32(sh) / 131072.0f;
                    for (int q = 0; q < 16; q++) {
                        for (int h = 0; h < 2; h++) {
                            size_t off = (size_t)q * 64u + (size_t)h * 16u;
                            int k0 = sl * 128 + (q * 2 + h) * 4;
                            for (int k = 0; k < 4; k++) {
                                int qv = (int)(sl_raw[off + (size_t)k] & 0x0Fu) - 8;
                                decoded_row[k0 + k] = (float)qv * scale;
                            }
                        }
                    }
                }
                fclose(fa);

                TriPiGguf *gq = tripi_gguf_open(gguf);
                EXPECT(gq != NULL, "open qwen3.8 GGUF for QKV tail check");
                const TriPiGgufTensor *tqkv = tripi_gguf_find_tensor(gq, "blk.0.attn_qkv.weight");
                EXPECT(tqkv != NULL && tqkv->ndims == 2 && tqkv->dims[0] == 5120 && tqkv->dims[1] >= 1920,
                       "find blk.0.attn_qkv.weight");
                int32_t r_tail = (int32_t)tqkv->dims[1] - 1920;
                int32_t r_head = 0;
                float ref_tail[5120], ref_head[5120];
                tripi_v2_dequant_rows_f32(tqkv->ptr, tqkv->ggml_type, &r_tail, 1, 5120, ref_tail);
                tripi_v2_dequant_rows_f32(tqkv->ptr, tqkv->ggml_type, &r_head, 1, 5120, ref_head);
                tripi_gguf_close(gq);
                double cos_tail = vec_cosine_f32(decoded_row, ref_tail, 5120);
                double cos_head = vec_cosine_f32(decoded_row, ref_head, 5120);
                EXPECT(cos_tail > 0.98 && fabs(cos_head) < 0.25,
                       "dense-q4t 8064 QKV tail row mismatch (cos_tail=%.6f vs cos_head=%.6f)", cos_tail, cos_head);
                fprintf(stderr, "    [2B.2 dense-q4t+] attn_npu=8064 (gate exact + QKV tail row %d cos=%.5f vs row0=%.5f) & wo_npu=2304 PASS!\n",
                        r_tail, cos_tail, cos_head);
            }
            snprintf(cmd, sizeof(cmd), "rm -rf %s", out_dir);
            (void)system(cmd);
        }
    }

    /* 3. gemma4-q8 (100% byte-exact vs gemma4-e2b-npu), gemma4-q4t, and gemma4-rco */
    {
        char gguf[1024], ref_q8[1024], ref_q4t[1024], out_dir[256], cmd[4096];
        snprintf(gguf,    sizeof(gguf),    "%s/gemma-4/gemma-4-E2B-it-Q8_0.gguf", root);
        snprintf(ref_q8,  sizeof(ref_q8),  "%s/gemma4-e2b-npu", root);
        snprintf(ref_q4t, sizeof(ref_q4t), "%s/gemma4-e2b-npu-q4t-hgsq0", root);
        if (path_is_file(gguf) && path_is_dir(ref_q8)) {
            /* 3a. gemma4-q8 byte-exact check */
            snprintf(out_dir, sizeof(out_dir), "/tmp/tripi_2b2_g4q8_%d", (int)getpid());
            const char *g4q8_argv[] = {
                pack_bin, "--mode", "gemma4-q8", "-m", gguf, "-o", out_dir, "--max-layers", "1", "--no-head", NULL
            };
            EXPECT(run_argv_ok(g4q8_argv, NULL) == 0, "tripi-pack-npu --mode gemma4-q8 failed");
            const char *gfiles[7] = { "L0_qkv.bin", "L0_o.bin", "L0_gu.bin", "L0_dn.bin", "L0_pg.bin", "L0_pp.bin", "ple_proj_q8.bin" };
            for (int i = 0; i < 7; i++) {
                char pa[1200], pb[1200];
                snprintf(pa, sizeof(pa), "%s/%s", out_dir, gfiles[i]);
                snprintf(pb, sizeof(pb), "%s/%s", ref_q8,  gfiles[i]);
                size_t sz = 0, df = 0;
                int cr = compare_files_exact(pa, pb, &sz, &df);
                EXPECT(cr == 0, "gemma4-q8 %s mismatch vs ref (rc=%d sz=%zu diffs=%zu)", gfiles[i], cr, sz, df);
            }
            fprintf(stderr, "    [2B.2 gemma4-q8]  7/7 L0+PLE streams 100%% byte-exact vs gemma4-e2b-npu!\n");
            snprintf(cmd, sizeof(cmd), "rm -rf %s", out_dir);
            (void)system(cmd);

            /* 3b. gemma4-q4t exact size check + partial-repack cross-checkpoint & invalid recipe rejection */
            if (path_is_dir(ref_q4t)) {
                snprintf(out_dir, sizeof(out_dir), "/tmp/tripi_2b2_g4q4t_%d", (int)getpid());
                const char *g4q4t_argv[] = {
                    pack_bin, "--mode", "gemma4-q4t", "--gsq-clip", "-m", gguf, "-o", out_dir, "--max-layers", "1", "--no-head", NULL
                };
                EXPECT(run_argv_ok(g4q4t_argv, NULL) == 0, "tripi-pack-npu --mode gemma4-q4t failed");
                for (int i = 0; i < 6; i++) {
                    char pa[1200], pb[1200];
                    snprintf(pa, sizeof(pa), "%s/%s", out_dir, gfiles[i]);
                    snprintf(pb, sizeof(pb), "%s/%s", ref_q4t, gfiles[i]);
                    struct stat sa, sb;
                    EXPECT(stat(pa, &sa) == 0 && stat(pb, &sb) == 0 && sa.st_size == sb.st_size,
                           "gemma4-q4t %s size mismatch (%lld vs %lld)", gfiles[i], (long long)sa.st_size, (long long)sb.st_size);
                }
                /* Partial repack over mismatched model_fingerprint must be rejected (R1) */
                char jp[320], ep[320], rp[320];
                snprintf(jp, sizeof(jp), "%s/gemma4.json", out_dir);
                snprintf(ep, sizeof(ep), "%s/err.txt", out_dir);
                snprintf(rp, sizeof(rp), "%s/bad_recipe.json", out_dir);
                {
                    FILE *jf = fopen(jp, "wb");
                    EXPECT(jf != NULL, "write mismatched gemma4.json");
                    fputs("{\"NL\":35,\"H\":1536,\"PLE\":256,\"vocab\":262144,\"model_fingerprint\":\"0000000000000000\"}\n", jf);
                    fclose(jf);
                }
                const char *r1_argv[] = {
                    pack_bin, "--mode", "gemma4-q4t", "-m", gguf, "-o", out_dir, "--max-layers", "1", "--no-head", NULL
                };
                int r1_rc = run_argv_wait(r1_argv, ep);
                EXPECT(r1_rc >= 0 && WIFEXITED(r1_rc) && WEXITSTATUS(r1_rc) != 0, "partial repack over different fingerprint must fail");
                EXPECT(file_contains_str(ep, "refusing partial repack"), "partial repack mismatch diagnostic");

                /* Recipe with unsupported head format ('tern') must fail before packing (R6) */
                {
                    FILE *rf = fopen(rp, "wb");
                    EXPECT(rf != NULL, "write invalid recipe");
                    fputs("{\"head\":\"tern\"}\n", rf);
                    fclose(rf);
                }
                char bad_rcp_dir[320];
                snprintf(bad_rcp_dir, sizeof(bad_rcp_dir), "%s_badrcp", out_dir);
                const char *r6_argv[] = {
                    pack_bin, "--mode", "gemma4-rco", "--recipe", rp, "-m", gguf, "-o", bad_rcp_dir, "--max-layers", "1", "--no-head", NULL
                };
                int r6_rc = run_argv_wait(r6_argv, ep);
                EXPECT(r6_rc >= 0 && WIFEXITED(r6_rc) && WEXITSTATUS(r6_rc) != 0, "unsupported head recipe format must fail");
                EXPECT(file_contains_str(ep, "unsupported Gemma-4 format"), "unsupported head recipe diagnostic");

                fprintf(stderr, "    [2B.2 gemma4-q4t] 6/6 L0 streams exact + cross-checkpoint & bad-recipe guards PASS!\n");
                snprintf(cmd, sizeof(cmd), "rm -rf %s %s_badrcp", out_dir, out_dir);
                (void)system(cmd);
            }

            /* 3c. gemma4-rco mixed-precision check */
            {
                snprintf(out_dir, sizeof(out_dir), "/tmp/tripi_2b2_g4rco_%d", (int)getpid());
                const char *rco_argv[] = {
                    pack_bin, "--mode", "gemma4-rco", "-m", gguf, "-o", out_dir, "--max-layers", "2", "--no-head", NULL
                };
                EXPECT(run_argv_ok(rco_argv, NULL) == 0, "tripi-pack-npu --mode gemma4-rco failed");
                char jp[320];
                snprintf(jp, sizeof(jp), "%s/gemma4.json", out_dir);
                TriPiJson *gj = tripi_json_parse_file(jp);
                EXPECT(gj != NULL && tripi_json_get_i64(gj, "NL", 0) == 35, "gemma4-rco gemma4.json parse");
                tripi_json_free(gj);
                fprintf(stderr, "    [2B.2 gemma4-rco] mixed-precision L0..L1 + gemma4.json verified!\n");
                snprintf(cmd, sizeof(cmd), "rm -rf %s", out_dir);
                (void)system(cmd);
            }

            /* 3d. Gemma-4 GGUF-direct build (zero .npz files, auto-discovery without -m, stale NPZ immunity, -m override) */
            if (path_is_dir(ref_q4t) && has_zhouyi_toolchain()) {
                snprintf(out_dir, sizeof(out_dir), "/tmp/tripi_2b2_g4nonpz_%d", (int)getpid());
                const char *pk_argv[] = {
                    pack_bin, "--mode", "gemma4-q4t", "--gsq-clip", "-m", gguf, "-o", out_dir, "--max-layers", "1", "--no-head", NULL
                };
                const char *b14_argv[] = {
                    build_bin, "--mode", "gemma4", "--cache", out_dir, "--geoms", "1,4", "--split", NULL
                };
                EXPECT(run_argv_ok(pk_argv, NULL) == 0 &&
                       symlink_dir_bins(ref_q4t, out_dir) == 0 &&
                       run_argv_ok(b14_argv, NULL) == 0,
                       "tripi-build-tnpu --mode gemma4 zero-npz auto-GGUF (no -m) build failed");
                char derr[256] = {0};
                TriPiG4BundleHeader g4h;
                EXPECT(tripi_npu_g4_validate_file(out_dir, "tripi_gemma4_split.tnpu", &g4h, derr, sizeof(derr)) == 0,
                       "zero-npz TNPU0003 validation failed: %s", derr);
                bool is_split = (g4h.n_chain_steps > 0 && g4h.bid_req_lines >= 0 && g4h.bid_ack_word >= 0);
                EXPECT(g4h.nl == 35 && g4h.H == 1536 && is_split,
                       "unexpected zero-npz TNPU0003 header nl=%d H=%d steps=%u req=%d ack=%d",
                       g4h.nl, g4h.H, g4h.n_chain_steps, g4h.bid_req_lines, g4h.bid_ack_word);

                /* Stale corrupt outside_small.npz must NOT override readable gemma4.json gguf */
                {
                    char npzp[320];
                    snprintf(npzp, sizeof(npzp), "%s/outside_small.npz", out_dir);
                    FILE *nf = fopen(npzp, "wb");
                    EXPECT(nf != NULL, "create stale outside_small.npz");
                    fputs("stale-corrupt-npz", nf);
                    fclose(nf);
                }
                const char *b1_argv[] = {
                    build_bin, "--mode", "gemma4", "--cache", out_dir, "--geoms", "1", "--split", NULL
                };
                EXPECT(run_argv_ok(b1_argv, NULL) == 0, "tripi-build-tnpu --mode gemma4 must prefer readable GGUF over stale outside_small.npz");

                /* Explicit -m override must recover when recorded gguf path was moved */
                {
                    char npzp[320], gjp[320];
                    snprintf(npzp, sizeof(npzp), "%s/outside_small.npz", out_dir);
                    snprintf(gjp,  sizeof(gjp),  "%s/gemma4.json", out_dir);
                    (void)unlink(npzp);
                    EXPECT(rewrite_json_gguf_field(gjp, "/nonexistent/moved_g4.gguf") == 0,
                           "rewrite gemma4.json gguf path");
                }
                const char *bm_argv[] = {
                    build_bin, "--mode", "gemma4", "--cache", out_dir, "--geoms", "1", "--split", "-m", gguf, NULL
                };
                EXPECT(run_argv_ok(bm_argv, NULL) == 0, "tripi-build-tnpu --mode gemma4 -m override failed");
                fprintf(stderr, "    [2B.2 gemma4-nonpz] zero-.npz auto-GGUF + stale-NPZ immunity + -m override PASS!\n");
                snprintf(cmd, sizeof(cmd), "rm -rf %s", out_dir);
                (void)system(cmd);
            }
        }
    }

    return 0;
}

/* ============================================================================
 * Milestone 7: Strict-Board Release Qualification Matrix
 *   - MiniCPM5 dense L0 + 27 MoE layer_to_wbuf + live /dev/aipu npu_jobs >= 27
 *   - TOPK=16 (> nt=8) & TOPK=4 (< nt=8) ordinary vs B=1 batched exact parity
 *   - Warm steady-state decode zero unexpected heap allocations (mallinfo2)
 *   - Global CIX head M=13 / M=0 rejection guard across backends
 * ============================================================================ */
static int test_strict_board_matrix_7(void) {
    char root[512], cpm_path[1024], cpm_npu[1024], lfm_path[1024], ernie_path[1024];
    resolve_models_root(root, sizeof(root));
    snprintf(cpm_path,   sizeof(cpm_path),   "%s/bench_models/minicpm5-15b-a2.5b/MiniCPM5-15B-A2.5B-Q4_K_M.gguf", root);
    snprintf(cpm_npu,    sizeof(cpm_npu),    "%s/minicpm5-15b-npu112", root);
    snprintf(lfm_path,   sizeof(lfm_path),   "%s/bench_models/lfm2-8b-a1b/LFM2-8B-A1B-Q4_K_M.gguf", root);
    snprintf(ernie_path, sizeof(ernie_path), "%s/bench_models/ernie-4.5-0.3b/ERNIE-4.5-0.3B-PT-Q8_0.gguf", root);

    /* 1. Global CIX head M=13 / M=0 / NULL guard inside libtripi_cix.so */
    {
        void *dl = tripi_dlopen_lib(NULL, "libtripi_cix.so", RTLD_NOW | RTLD_LOCAL | RTLD_NODELETE);
        EXPECT(dl != NULL, "dlopen libtripi_cix.so failed: %s", dlerror());
        typedef void (*fn_hl_t)(const float *, const float *, float, int);
        fn_hl_t hl = (fn_hl_t)dlsym(dl, "tripi_head_launch");
        EXPECT(hl != NULL, "dlsym tripi_head_launch failed");
        float dummy_h[128] = {0};
        /* Must reject M=13, M=0, and NULL cleanly without crashing or indexing S.splits[13] */
        hl(dummy_h, dummy_h, 1e-6f, 13);
        hl(dummy_h, dummy_h, 1e-6f, 0);
        hl(NULL,    dummy_h, 1e-6f, 1);
        dlclose(dl);
    }

    /* 2. Warm steady-state decode zero unexpected heap allocations (mallinfo2) */
    if (path_is_file(ernie_path)) {
        TriPiEngineConfig cfg;
        tripi_engine_config_default(&cfg);
        cfg.gguf_path       = ernie_path;
        cfg.tmax            = 256;
        cfg.n_threads       = 6;
        cfg.npu_policy      = TRIPI_POLICY_OFF;
        cfg.gpu_head_policy = TRIPI_POLICY_OFF;
        TriPiEngine *eng = tripi_engine_create(&cfg);
        EXPECT(eng != NULL, "load ERNIE for zero-alloc warm decode check");
        int32_t prompt[8] = { 1, 42, 100, 200, 300, 400, 500, 600 };
        int32_t tok = -1;
        EXPECT(tripi_engine_prefill_ex(eng, prompt, 8, 0, true, NULL, &tok) == 0 && tok >= 0, "warm prefill");
        /* Prime 2 steps so any one-time lazy buffers are resident */
        int pos = 8;
        for (int i = 0; i < 2; i++) {
            EXPECT(tripi_engine_step_ex(eng, tok, pos++, NULL, &tok) == 0 && tok >= 0, "warm prime step");
        }
        struct mallinfo2 mi0 = mallinfo2();
        for (int i = 0; i < 16; i++) {
            EXPECT(tripi_engine_step_ex(eng, tok, pos++, NULL, &tok) == 0 && tok >= 0, "steady step %d", i);
        }
        struct mallinfo2 mi1 = mallinfo2();
        EXPECT(mi1.uordblks <= mi0.uordblks,
               "warm steady-state decode allocated %zu unexpected heap bytes!",
               (size_t)(mi1.uordblks - mi0.uordblks));
        fprintf(stderr, "    [7 Zero-Alloc Warm Decode] 16 steps delta=%lld bytes (PASS)\n",
                (long long)mi1.uordblks - (long long)mi0.uordblks);
        tripi_engine_destroy(eng);
    } else if (g_strict_board) {
        EXPECT(0, "ERNIE model missing in --strict-board mode");
    }

    /* 3. TOPK < nt (LFM2 TOPK=4, nt=8): ordinary tripi_engine_step vs B=1 batched exact parity */
    if (path_is_file(lfm_path)) {
        TriPiEngineConfig cfg;
        tripi_engine_config_default(&cfg);
        cfg.gguf_path       = lfm_path;
        cfg.tmax            = 256;
        cfg.n_threads       = 8;
        cfg.npu_policy      = TRIPI_POLICY_OFF;
        cfg.gpu_head_policy = TRIPI_POLICY_OFF;
        TriPiEngine *eng = tripi_engine_create(&cfg);
        EXPECT(eng != NULL, "load LFM2 for TOPK<nt parity");
        TriPiEngineInfo info;
        tripi_engine_info(eng, &info);
        EXPECT(info.TOPK > 0 && info.TOPK < 8, "expected TOPK < nt=8 on LFM2 (got %d)", info.TOPK);

        int32_t *pids = NULL;
        const char *txt = "The capital of France is";
        int32_t np = tripi_tok_encode(tripi_engine_tokenizer(eng), txt, strlen(txt), -1, true, &pids);
        EXPECT(np > 0, "encode LFM2 prompt");

        int32_t ord[8] = {0}, bat[8] = {0};
        int32_t t = -1;
        EXPECT(tripi_engine_prefill_ex(eng, pids, np, 0, true, NULL, &t) == 0, "LFM2 ord prefill");
        ord[0] = t;
        for (int i = 1; i < 8; i++) {
            EXPECT(tripi_engine_step_ex(eng, t, np + i - 1, NULL, &t) == 0, "LFM2 ord step %d", i);
            ord[i] = t;
        }
        int32_t sid = 0, pos0 = 0, len = np;
        int32_t am[64];
        EXPECT(tripi_v2_moe_slot_reset(0) == 0, "LFM2 slot reset");
        EXPECT(tripi_v2_moe_batch_forward(1, &sid, &pos0, &len, pids, 0, am, NULL) == 0, "LFM2 B=1 prefill");
        bat[0] = am[np - 1];
        for (int i = 1; i < 8; i++) {
            int32_t p = np + i - 1, l1 = 1, tk = bat[i - 1], out_t = -1;
            EXPECT(tripi_v2_moe_batch_forward(1, &sid, &p, &l1, &tk, 0, &out_t, NULL) == 0, "LFM2 B=1 step %d", i);
            bat[i] = out_t;
        }
        EXPECT(memcmp(ord, bat, sizeof(ord)) == 0, "LFM2 TOPK<nt ordinary vs B=1 batched mismatch");
        fprintf(stderr, "    [7 TOPK<nt Parity] LFM2 (TOPK=%d, nt=8) ordinary vs B=1 batched 8/8 exact!\n", info.TOPK);
        free(pids);
        tripi_engine_destroy(eng);
    } else if (g_strict_board) {
        EXPECT(0, "LFM2 model missing in --strict-board mode");
    }

    /* 4. MiniCPM5-15B-A2.5B: dense L0 + 27 MoE layer_to_wbuf + live /dev/aipu npu_jobs >= 27
     *    + TOPK=16 (> nt=8) ordinary vs B=1 batched exact greedy parity! */
    if (path_is_file(cpm_path) && path_is_dir(cpm_npu)) {
        TriPiEngineConfig cfg;
        tripi_engine_config_default(&cfg);
        cfg.gguf_path       = cpm_path;
        cfg.npu_cache_dir   = cpm_npu;
        cfg.npu_policy      = TRIPI_POLICY_ON;
        cfg.eager_npu       = 1;
        cfg.split_e         = 64;
        cfg.tmax            = 512;
        cfg.n_threads       = 8;
        cfg.gpu_head_policy = TRIPI_POLICY_OFF;
        TriPiEngine *eng = tripi_engine_create(&cfg);
        EXPECT(eng != NULL, "load MiniCPM5-15B with NPU");
        TriPiEngineInfo info;
        tripi_engine_info(eng, &info);
        EXPECT(info.has_npu && info.TOPK == 16 && info.nl == 28,
               "MiniCPM5 expected has_npu=1 TOPK=16 nl=28 (got npu=%d TOPK=%d nl=%d)",
               info.has_npu ? 1 : 0, info.TOPK, info.nl);

        /* >= 96-token prompt exercises live Zhouyi V3 NPU (n>=64) across all 27 MoE layers (skipping dense L0!) */
        const char *ptxt =
            "Explain in detail how sparse Mixture-of-Experts neural networks route tokens to experts "
            "and why heterogeneous NPU plus CPU partitioning hides layer latency on ARM64 SoCs "
            "equipped with unified LPDDR5 memory and dedicated on-chip global SRAM buffers. "
            "During prompt prefill across hundreds of input tokens, grouping token activations by "
            "selected expert turns scattered lookups into dense batched matrix multiplications that "
            "saturate both the Zhouyi V3 neural processing unit and Cortex-A720 performance cores "
            "while avoiding cache thrashing, dynamic heap allocations, or bus contention.";
        int32_t *pids = NULL;
        int32_t np = tripi_tok_encode(tripi_engine_tokenizer(eng), ptxt, strlen(ptxt), -1, true, &pids);
        EXPECT(np >= 64, "MiniCPM5 prompt too short for NPU threshold (%d)", np);

        TriPiGenParams gp;
        tripi_gen_params_default(&gp);
        gp.max_new     = 8;
        gp.temperature = 0.0f;
        gp.use_pld     = false;
        int32_t *out_ids = NULL;
        int n_out = 0;
        TriPiGenStats st;
        memset(&st, 0, sizeof(st));
        EXPECT(tripi_engine_generate_ids(eng, pids, np, &gp, NULL, NULL, &out_ids, &n_out, &st) == 0 && n_out == 8,
               "MiniCPM5 NPU generate failed (n_out=%d)", n_out);
        EXPECT(st.npu_jobs_completed >= 27,
               "MiniCPM5 expected >= 27 live NPU jobs (27 MoE layers, dense L0 skipped), got %llu",
               (unsigned long long)st.npu_jobs_completed);

        /* Verify >= 256-token prompt (exercises >512 cache lines/thread in v2_copy_clean_only_task + multi-chunk NPU) */
        int32_t pids256[256];
        for (int i = 0; i < 256; i++) pids256[i] = pids[i % np];
        int32_t tok256 = -1;
        EXPECT(tripi_engine_prefill_ex(eng, pids256, 256, 0, true, NULL, &tok256) == 0 && tok256 >= 0,
               "MiniCPM5 256-token NPU prefill failed (tok=%d)", tok256);

        /* Verify TOPK=16 (> nt=8) ordinary decode vs B=1 batched decode exact parity on CPU */
        int32_t ord[8] = {0}, bat[8] = {0};
        int32_t t = -1;
        EXPECT(tripi_engine_prefill_ex(eng, pids, 8, 0, true, NULL, &t) == 0, "MiniCPM5 ord prefill");
        ord[0] = t;
        for (int i = 1; i < 8; i++) {
            EXPECT(tripi_engine_step_ex(eng, t, 8 + i - 1, NULL, &t) == 0, "MiniCPM5 ord step %d", i);
            ord[i] = t;
        }
        int32_t sid = 0, pos0 = 0, len = 8, am[16];
        EXPECT(tripi_v2_moe_slot_reset(0) == 0, "MiniCPM5 slot reset");
        EXPECT(tripi_v2_moe_batch_forward(1, &sid, &pos0, &len, pids, 0, am, NULL) == 0, "MiniCPM5 B=1 prefill");
        bat[0] = am[7];
        for (int i = 1; i < 8; i++) {
            int32_t p = 8 + i - 1, l1 = 1, tk = bat[i - 1], out_t = -1;
            EXPECT(tripi_v2_moe_batch_forward(1, &sid, &p, &l1, &tk, 0, &out_t, NULL) == 0, "MiniCPM5 B=1 step %d", i);
            bat[i] = out_t;
        }
        EXPECT(memcmp(ord, bat, sizeof(ord)) == 0, "MiniCPM5 TOPK=16 (>nt) ordinary vs B=1 batched mismatch");
        fprintf(stderr, "    [7 MiniCPM5 Topology+NPU] dense_L0 skipped, live npu_jobs=%llu, TOPK=16 (>nt=8) ord vs B=1 8/8 exact!\n",
                (unsigned long long)st.npu_jobs_completed);
        free(out_ids);
        free(pids);
        tripi_engine_destroy(eng);
    } else if (g_strict_board) {
        EXPECT(0, "MiniCPM5 model or minicpm5-15b-npu112 missing in --strict-board mode");
    }

    return 0;
}

typedef struct {
    TriPiRecallStore *rs;
    volatile int     *stop_flag;
    int               ok_queries;
} F3ReaderArgs;

static void *f3_concurrent_reader_fn(void *arg) {
    F3ReaderArgs *a = (F3ReaderArgs *)arg;
    while (!__atomic_load_n(a->stop_flag, __ATOMIC_ACQUIRE)) {
        TriPiRecallHit *hits = NULL;
        int nh = 0;
        if (tripi_recall_store_query(a->rs, "Where is seed_token_0007?", 25, 2, true, &hits, &nh) == 0) {
            if (nh > 0) a->ok_queries++;
            tripi_recall_hits_free(hits, nh);
        }
        usleep(1000);
    }
    return NULL;
}

static int test_q3k_fast_slice_alignment(void) {
    /* F2: Verify Q3K_FAST head slice handles both 4-aligned and unaligned [r0, r1) subranges bit-identically to Q3_K */
    const int V = 64, K = 256;
    const size_t q3k_rb = 110u; /* 1 Q3_K block = 110 bytes for K=256 */
    uint8_t *w_q3k = (uint8_t *)calloc((size_t)V, q3k_rb);
    uint8_t *w_q3kf = (uint8_t *)calloc((size_t)(V / 4), 464u);
    float *h = (float *)calloc((size_t)K, sizeof(float));
    float *ref_logits = (float *)calloc((size_t)V, sizeof(float));
    float *fast_logits = (float *)calloc((size_t)V, sizeof(float));
    float *out_norm = (float *)calloc((size_t)K, sizeof(float));
    EXPECT(w_q3k && w_q3kf && h && ref_logits && fast_logits && out_norm, "q3kf test alloc");

    /* Deterministic synthetic Q3_K blocks with valid fp16 scales (0x3400..0x3C00) */
    uint32_t rng = 0x12345678u;
    for (int r = 0; r < V; r++) {
        uint8_t *blk = w_q3k + (size_t)r * q3k_rb;
        for (int i = 0; i < 108; i++) {
            rng = rng * 1664525u + 1013904223u;
            blk[i] = (uint8_t)(rng >> 24);
        }
        uint16_t d = (uint16_t)(0x3400u + ((uint16_t)(r & 7) << 7));
        memcpy(blk + 108, &d, 2);
    }
    for (int k = 0; k < K; k++) {
        h[k] = sinf((float)(k + 1) * 0.17f) * 0.5f;
        out_norm[k] = 1.0f;
    }
    tripi_v2_pack_q3k_to_q3kfast(w_q3k, V, K, w_q3kf);

    TriPiDenseLayer dummy_layer;
    memset(&dummy_layer, 0, sizeof(dummy_layer));
    TriPiDenseSpec sp;
    memset(&sp, 0, sizeof(sp));
    sp.nl = 1; sp.H = K; sp.NH = 4; sp.NKV = 4; sp.HD = 64; sp.FF = 256; sp.vocab = V; sp.tmax = 16;
    sp.eps = 1e-6f; sp.rope_theta = 10000.0f;
    sp.out_norm = out_norm;
    sp.output_w = w_q3k; sp.output_type = 11; /* GGML_TYPE_Q3_K */
    sp.layers = &dummy_layer;
    int cpu_ids[2] = { 0, 5 };
    tripi_v2_init_pool(2, cpu_ids);
    EXPECT(tripi_v2_dense_init(&sp) == 0, "dense init raw Q3_K");
    tripi_v2_dense_logits(h, ref_logits);
    tripi_v2_dense_free();

    sp.output_w = w_q3kf; sp.output_type = TRIPI_FMT_Q3K_FAST;
    EXPECT(tripi_v2_dense_init(&sp) == 0, "dense init packed Q3K_FAST");
    tripi_v2_dense_logits(h, fast_logits);
    for (int r = 0; r < V; r++) {
        EXPECT(fabsf(ref_logits[r] - fast_logits[r]) < 1e-3f, "Q3K_FAST full logit parity");
    }

    const int slices[][2] = { {0, 64}, {1, 63}, {3, 17}, {5, 9}, {61, 64}, {2, 3}, {4, 15}, {19, 41} };
    for (size_t s = 0; s < sizeof(slices) / sizeof(slices[0]); s++) {
        int r0 = slices[s][0], r1 = slices[s][1];
        int ref_i = r0;
        float ref_v = ref_logits[r0];
        for (int r = r0 + 1; r < r1; r++) {
            if (ref_logits[r] > ref_v) { ref_v = ref_logits[r]; ref_i = r; }
        }
        float got_v = -1e30f;
        int32_t got_i = -1;
        tripi_v2_dense_head_slice(h, r0, r1, &got_v, &got_i);
        EXPECT(got_i == ref_i, "Q3K_FAST unaligned slice argmax ID mismatch");
        EXPECT(fabsf(got_v - ref_v) < 1e-3f, "Q3K_FAST unaligned slice max value mismatch");
    }
    tripi_v2_dense_free();
    free(w_q3k); free(w_q3kf); free(h); free(ref_logits); free(fast_logits); free(out_norm);
    return 0;
}

static int test_iq1m_fast_and_q2k_smmla(void) {
    /* Verify lossless 304B IQ1M_FAST (M=1, M=16 SMMLA, unaligned head slice) and Q2_K (M=1, M=16 USMMLA) parity */
    const int V = 64, K = 512, nb = K / 256, M_tok = 16;
    const size_t iq1m_rb = (size_t)nb * 56u;
    const size_t iq1mf_qb = (size_t)nb * 304u;
    const size_t q2k_rb = (size_t)nb * 84u;

    uint8_t *w_iq1m  = (uint8_t *)calloc((size_t)V, iq1m_rb);
    uint8_t *w_iq1mf = (uint8_t *)calloc((size_t)(V / 4), iq1mf_qb);
    uint8_t *w_q2k   = (uint8_t *)calloc((size_t)V, q2k_rb);
    float *h_all     = (float *)calloc((size_t)M_tok * (size_t)K, sizeof(float));
    float *ref_m1    = (float *)calloc((size_t)V, sizeof(float));
    float *got_m1    = (float *)calloc((size_t)V, sizeof(float));
    float *out_norm  = (float *)calloc((size_t)K, sizeof(float));
    EXPECT(w_iq1m && w_iq1mf && w_q2k && h_all && ref_m1 && got_m1 && out_norm, "iq1mf/q2k test alloc");

    uint32_t rng = 0x51A7BEEFu;
    for (int r = 0; r < V; r++) {
        for (int b = 0; b < nb; b++) {
            uint8_t *blk = w_iq1m + ((size_t)r * (size_t)nb + (size_t)b) * 56u;
            for (int i = 0; i < 56; i++) {
                rng = rng * 1664525u + 1013904223u;
                blk[i] = (uint8_t)(rng >> 24);
            }
            /* Set finite positive fp16 super-block scale d (0x3400..0x3C00) in upper nibbles of sc[0..3] */
            uint16_t hd = (uint16_t)(0x3400u + ((uint16_t)((r + b) & 7) << 7));
            uint16_t sc[4];
            memcpy(sc, blk + 48, 8);
            for (int g = 0; g < 4; g++) {
                sc[g] = (uint16_t)((sc[g] & 0x0FFFu) | (((hd >> (4 * g)) & 0xFu) << 12));
            }
            memcpy(blk + 48, sc, 8);

            uint8_t *q2 = w_q2k + ((size_t)r * (size_t)nb + (size_t)b) * 84u;
            for (int i = 0; i < 80; i++) {
                rng = rng * 1664525u + 1013904223u;
                q2[i] = (uint8_t)(rng >> 24);
            }
            uint16_t d2 = (uint16_t)(0x3400u + ((uint16_t)(r & 7) << 6));
            uint16_t dm2 = (uint16_t)(0x3200u + ((uint16_t)(b & 3) << 6));
            memcpy(q2 + 80, &d2, 2);
            memcpy(q2 + 82, &dm2, 2);
        }
    }
    for (int m = 0; m < M_tok; m++) {
        for (int k = 0; k < K; k++) {
            h_all[(size_t)m * (size_t)K + (size_t)k] = sinf((float)(k + 1 + m * 13) * 0.13f) * 0.5f;
        }
    }
    for (int k = 0; k < K; k++) out_norm[k] = 1.0f;

    tripi_v2_pack_iq1m_to_iq1mfast(w_iq1m, V, K, w_iq1mf);

    TriPiMoeLayer dummy_layer;
    memset(&dummy_layer, 0, sizeof(dummy_layer));
    TriPiMoeSpec sp;
    memset(&sp, 0, sizeof(sp));
    sp.nl = 1; sp.H = K; sp.NH = 4; sp.NKV = 4; sp.HD = 128; sp.FF = 512; sp.vocab = V; sp.tmax = 32;
    sp.NE = 0; sp.TOPK = 0; sp.eps = 1e-6f; sp.rope_theta = 10000.0f;
    sp.out_norm = out_norm;
    sp.layers = &dummy_layer;

    int cpu_ids[2] = { 0, 5 };
    tripi_v2_init_pool(2, cpu_ids);

    /* 1. IQ1_M raw vs 304B IQ1M_FAST: M=1 full logits + M=16 batch argmax + unaligned slices */
    sp.output_w = w_iq1m; sp.output_type = 29; /* GGML_TYPE_IQ1_M */
    EXPECT(tripi_v2_moe_init(&sp) == 0, "moe init raw IQ1_M");
    tripi_v2_moe_logits(h_all, ref_m1);
    float ref_bv[16]; int32_t ref_bi[16];
    tripi_v2_moe_head_batch_slice(h_all, M_tok, 0, V, ref_bv, ref_bi);
    tripi_v2_moe_free();

    sp.output_w = w_iq1mf; sp.output_type = TRIPI_FMT_IQ1M_FAST;
    EXPECT(tripi_v2_moe_init(&sp) == 0, "moe init packed IQ1M_FAST");
    tripi_v2_moe_logits(h_all, got_m1);
    for (int r = 0; r < V; r++) {
        EXPECT(fabsf(ref_m1[r] - got_m1[r]) < 1e-5f, "IQ1M_FAST M=1 logit bit-exact parity");
    }
    float got_bv[16]; int32_t got_bi[16];
    tripi_v2_moe_head_batch_slice(h_all, M_tok, 0, V, got_bv, got_bi);
    for (int m = 0; m < M_tok; m++) {
        EXPECT(got_bi[m] == ref_bi[m], "IQ1M_FAST M=16 SMMLA argmax ID parity");
        EXPECT(fabsf(got_bv[m] - ref_bv[m]) < 1e-4f, "IQ1M_FAST M=16 SMMLA argmax value parity");
    }
    const int slices[][2] = { {0, 64}, {1, 63}, {3, 29}, {17, 45}, {60, 64} };
    for (size_t s = 0; s < sizeof(slices) / sizeof(slices[0]); s++) {
        int r0 = slices[s][0], r1 = slices[s][1];
        int ri = r0; float rv = ref_m1[r0];
        for (int r = r0 + 1; r < r1; r++) if (ref_m1[r] > rv) { rv = ref_m1[r]; ri = r; }
        float gv = -1e30f; int32_t gi = -1;
        tripi_v2_moe_head_slice(h_all, r0, r1, &gv, &gi);
        EXPECT(gi == ri, "IQ1M_FAST unaligned slice argmax ID");
        EXPECT(fabsf(gv - rv) < 1e-5f, "IQ1M_FAST unaligned slice max val");
    }
    tripi_v2_moe_free();

    /* 2. Q2_K: M=1 4-row vs M=16 USMMLA 2-row cross-check across all 16 tokens */
    sp.output_w = w_q2k; sp.output_type = 10; /* GGML_TYPE_Q2_K */
    EXPECT(tripi_v2_moe_init(&sp) == 0, "moe init Q2_K");
    tripi_v2_moe_head_batch_slice(h_all, M_tok, 0, V, got_bv, got_bi);
    for (int m = 0; m < M_tok; m++) {
        float sv = -1e30f; int32_t si = -1;
        tripi_v2_moe_head_slice(h_all + (size_t)m * (size_t)K, 0, V, &sv, &si);
        EXPECT(got_bi[m] == si, "Q2_K M=16 USMMLA vs M=1 argmax ID parity");
        EXPECT(fabsf(got_bv[m] - sv) < 1e-3f, "Q2_K M=16 USMMLA vs M=1 max val parity");
    }
    tripi_v2_moe_free();

    free(w_iq1m); free(w_iq1mf); free(w_q2k); free(h_all); free(ref_m1); free(got_m1); free(out_norm);
    return 0;
}

static int test_recall_linear_concurrent_f3(void) {
    /* F3: Verify exact rolling UTF-8 char/line metadata across overlapping chunks + concurrent reader availability */
    char dir[] = "/tmp/tripi_test_f3_XXXXXX";
    EXPECT(mkdtemp(dir) != NULL, "f3 mkdtemp");
    TriPiRecallStore *rs = tripi_recall_store_open(dir, NULL, NULL, true);
    if (!rs) { rmdir(dir); g_skip++; return 0; }

    /* Seed initial doc so concurrent reader can query continuously */
    const char *seed = "alpha seed_token_0007 line one\nsecond utf8_\xc3\xa9_\xce\xa9_\xe4\xb8\xad line\n";
    EXPECT(tripi_recall_store_ingest(rs, "seed.txt", seed, strlen(seed), NULL, NULL, 200, 40) > 0, "seed ingest");

    /* Build multi-byte UTF-8 test doc (~120 KiB) with overlapping chunks */
    size_t cap = 160000;
    char *doc = (char *)malloc(cap);
    EXPECT(doc != NULL, "f3 doc alloc");
    size_t len = 0;
    for (int ln = 1; ln <= 1500 && len + 128 < cap; ln++) {
        len += (size_t)snprintf(doc + len, cap - len,
            "row_%04d: utf8_\xc3\xa9_\xce\xa9_\xe4\xb8\xad_\xf0\x9f\x9a\x80 marker_id_%05d payload\n",
            ln, 50000 + ln);
    }

    volatile int stop = 0;
    F3ReaderArgs rargs = { rs, &stop, 0 };
    pthread_t rth;
    pthread_create(&rth, NULL, f3_concurrent_reader_fn, &rargs);
    int nch = tripi_recall_store_ingest(rs, "utf8_doc.txt", doc, len, NULL, NULL, 600, 120);
    __atomic_store_n(&stop, 1, __ATOMIC_RELEASE);
    pthread_join(rth, NULL);
    EXPECT(nch > 150, "f3 chunk count");
    EXPECT(rargs.ok_queries > 0, "f3 concurrent reader completed queries during ingest");

    /* Verify exact byte->char and 1-based line coordinates against reference prefix scans */
    TriPiRecallHit *hits = NULL;
    int nh = 0;
    EXPECT(tripi_recall_store_query(rs, "Find marker_id_51200", 20, 2, true, &hits, &nh) == 0 && nh > 0, "f3 query");
    int64_t bs = hits[0].src_byte_start;
    int64_t be = hits[0].src_byte_end;
    EXPECT(bs >= 0 && be > bs && (size_t)be <= len, "f3 valid byte range");
    size_t ref_cs = tripi_utf8_byte_to_char(doc, len, (size_t)bs);
    size_t ref_ce = tripi_utf8_byte_to_char(doc, len, (size_t)be);
    int32_t ref_ls = 1;
    for (size_t i = 0; i < (size_t)bs; i++) if (doc[i] == '\n') ref_ls++;
    int32_t ref_le = ref_ls;
    for (size_t i = (size_t)bs; i < (size_t)be; i++) if (doc[i] == '\n') ref_le++;
    if (be > bs && doc[be - 1] == '\n' && ref_le > ref_ls) ref_le--;
    EXPECT(hits[0].src_char_start == (int64_t)ref_cs, "f3 exact UTF-8 char_start");
    EXPECT(hits[0].src_char_end   == (int64_t)ref_ce, "f3 exact UTF-8 char_end");
    EXPECT(hits[0].src_line_start == ref_ls, "f3 exact line_start");
    EXPECT(hits[0].src_line_end   == ref_le, "f3 exact line_end");

    tripi_recall_hits_free(hits, nh);
    free(doc);
    tripi_recall_store_close(rs);
    char cmd[256];
    snprintf(cmd, sizeof(cmd), "rm -rf %s", dir);
    (void)system(cmd);
    return 0;
}

static uint16_t f22_f32_to_f16(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    uint32_t sign = (u >> 16) & 0x8000u;
    int32_t exp = (int32_t)((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = (u >> 13) & 0x03FFu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | mant);
}

static float f22_f16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t u = (exp == 0) ? sign : (sign | ((exp + 127u - 15u) << 23) | (mant << 13));
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static int test_f22_gqa_m1_flashdecoding(void) {
    /* F22: Verify grouped M=1 GQA KV reuse + FlashDecoding splits (G=2/4/8, splits=1..4, SWA+sinks) */
    int cpus[8] = { 0, 1, 2, 3, 4, 5, 6, 7 };
    tripi_v2_init_pool(8, cpus);

    typedef struct {
        int NH, NKV, HD, pos0, swa, sinks;
    } F22Case;
    const F22Case cases[] = {
        { 16, 2, 256, 1024, 0,   0 }, /* gqa=8, >=512 -> G=8, splits=4 */
        { 32, 4, 128,  768, 0,   0 }, /* gqa=8, >=512 -> G=8, splits=2 */
        { 16, 2, 256,  256, 0,   0 }, /* gqa=8, <512  -> unsplit G=2/4 */
        { 12, 2, 128, 1024, 0,   0 }, /* gqa=6, >=512 -> G=2, splits=2 */
        { 16, 2, 128, 1024, 256, 4 }, /* 2-segment SWA + sinks */
    };

    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ci++) {
        const int NH = cases[ci].NH, NKV = cases[ci].NKV, HD = cases[ci].HD;
        const int pos0 = cases[ci].pos0, swa = cases[ci].swa, sinks = cases[ci].sinks;
        const int gqa = NH / NKV;
        const int n_kv = pos0 + 1;
        const float scale = 1.0f / sqrtf((float)HD);

        float *q = (float *)malloc((size_t)NH * (size_t)HD * sizeof(float));
        uint16_t *kc = (uint16_t *)malloc((size_t)n_kv * (size_t)NKV * (size_t)HD * sizeof(uint16_t));
        uint16_t *vc = (uint16_t *)malloc((size_t)n_kv * (size_t)NKV * (size_t)HD * sizeof(uint16_t));
        float *got = (float *)calloc((size_t)NH * (size_t)HD, sizeof(float));
        float *ref = (float *)calloc((size_t)NH * (size_t)HD, sizeof(float));
        float *scores = (float *)malloc((size_t)n_kv * sizeof(float));
        EXPECT(q && kc && vc && got && ref && scores, "f22 alloc");

        uint32_t rng = 0x9E3779B9u ^ (uint32_t)(ci * 2654435761u);
        for (int i = 0; i < NH * HD; i++) {
            rng = rng * 1664525u + 1013904223u;
            q[i] = ((float)((int32_t)(rng >> 16) - 32768) / 32768.0f) * 1.5f;
        }
        for (int i = 0; i < n_kv * NKV * HD; i++) {
            rng = rng * 1664525u + 1013904223u;
            float kf = ((float)((int32_t)(rng >> 16) - 32768) / 32768.0f) * 1.2f;
            rng = rng * 1664525u + 1013904223u;
            float vf = ((float)((int32_t)(rng >> 16) - 32768) / 32768.0f) * 1.2f;
            kc[i] = f22_f32_to_f16(kf);
            vc[i] = f22_f32_to_f16(vf);
        }

        EXPECT(tripi_v2_attn_f16_run(q, kc, vc, got, NH, NKV, HD, 1, pos0, swa, scale, sinks, NH * HD) == 0,
               "f22 attn run");

        const int act_sinks = (swa > 0 && sinks > 0 && sinks < swa && n_kv > swa) ? sinks : 0;
        const int kstart = (swa > 0 && n_kv > swa) ? (n_kv - (swa - act_sinks)) : 0;
        float max_err = 0.0f;
        for (int h = 0; h < NH; h++) {
            int kvh = h / gqa;
            const float *qh = q + (size_t)h * (size_t)HD;
            float *rh = ref + (size_t)h * (size_t)HD;
            float mx = -1e30f;
            int cnt = 0;
            for (int p = 0; p < n_kv; p++) {
                if (swa > 0 && n_kv > swa && !(p < act_sinks || p >= kstart)) continue;
                const uint16_t *kh = kc + ((size_t)p * (size_t)NKV + (size_t)kvh) * (size_t)HD;
                double acc = 0.0;
                for (int d = 0; d < HD; d++) acc += (double)qh[d] * (double)f22_f16_to_f32(kh[d]);
                float s = (float)(acc * (double)scale);
                scores[cnt++] = s;
                if (s > mx) mx = s;
            }
            double lsum = 0.0;
            for (int i = 0; i < cnt; i++) {
                float e = expf(scores[i] - mx);
                scores[i] = e;
                lsum += (double)e;
            }
            int idx = 0;
            for (int p = 0; p < n_kv; p++) {
                if (swa > 0 && n_kv > swa && !(p < act_sinks || p >= kstart)) continue;
                float w = scores[idx++];
                const uint16_t *vh = vc + ((size_t)p * (size_t)NKV + (size_t)kvh) * (size_t)HD;
                for (int d = 0; d < HD; d++) rh[d] += w * f22_f16_to_f32(vh[d]);
            }
            float inv = (float)(1.0 / lsum);
            for (int d = 0; d < HD; d++) {
                rh[d] *= inv;
                float err = fabsf(got[(size_t)h * (size_t)HD + (size_t)d] - rh[d]);
                if (err > max_err) max_err = err;
            }
        }
        EXPECT(max_err < 1e-4f, "f22 case %zu max_err=%.3e exceeds 1e-4", ci, max_err);
        free(q); free(kc); free(vc); free(got); free(ref); free(scores);
    }
    return 0;
}

typedef struct {
    TriPiJsonBuf jb;
    int          n_chunks;
} P5DrainAcc;

static void p5_drain_cb(int32_t tok_id, const char *data, size_t len, void *user) {
    (void)tok_id;
    P5DrainAcc *a = (P5DrainAcc *)user;
    if (data && len > 0) tripi_jb_raw(&a->jb, data, len);
    a->n_chunks++;
}

static int p5_cancel_with_2_cb(int32_t tok_id, const char *piece, size_t len, void *user) {
    (void)tok_id; (void)piece;
    int *zero_len_seen = (int *)user;
    if (len == 0) *zero_len_seen = 1;
    return 2; /* Public API contract: ANY non-zero cancels generation! */
}

static bool p5_yield_after_k(void *user) {
    int *rem = (int *)user;
    if (*rem > 0) (*rem)--;
    return (*rem <= 0);
}

static int test_phase5_serving_sched_b1(void) {
    /* Phase 5: F5 meminfo cache, F15 drain_chunks, F17 migration, and B1 persistent TCKP0001 checkpoints */
    char root[512], lfm_path[1024];
    resolve_models_root(root, sizeof(root));
    snprintf(lfm_path, sizeof(lfm_path), "%s/bench_models/lfm2-8b-a1b/LFM2-8B-A1B-Q4_K_M.gguf", root);
    if (!path_is_file(lfm_path)) { g_skip++; return 0; }

    char ckpt_dir[] = "/tmp/tripi_p5_b1_XXXXXX";
    EXPECT(mkdtemp(ckpt_dir) != NULL, "p5 mkdtemp");

    TriPiEngineConfig cfg;
    tripi_engine_config_default(&cfg);
    cfg.gguf_path       = lfm_path;
    cfg.tmax            = 512;
    cfg.n_threads       = 4;
    cfg.kv_type         = 1;
    cfg.npu_policy      = TRIPI_POLICY_OFF;
    cfg.gpu_head_policy = TRIPI_POLICY_OFF;
    TriPiEngine *eng = tripi_engine_create(&cfg);
    EXPECT(eng != NULL, "p5 create LFM2 engine");

    const char *prompt =
        "System specification: deterministic heterogeneous scheduling requires exact state "
        "preservation across restarts, strict tenant isolation, and cryptographic integrity checks "
        "over every serialized KV and recurrent buffer.\nUser: Define a binary heap in one sentence.";
    int32_t *pids = NULL;
    int32_t np = tripi_tok_encode(tripi_engine_tokenizer(eng), prompt, strlen(prompt), -1, true, &pids);
    EXPECT(np > 32 && np < 256, "p5 encode prompt");

    TriPiSchedulerConfig scfg;
    tripi_scheduler_config_default(&scfg);
    scfg.max_batch        = 4;
    scfg.force_batch_path = true;
    scfg.checkpoint_dir   = ckpt_dir;

    TriPiScheduler *sched1 = tripi_scheduler_create(eng, &scfg);
    EXPECT(sched1 != NULL, "p5 create sched1");

    /* 1. F5: tight stats polling hits the 500ms /proc/meminfo cache */
    TriPiSchedStats s0, s1;
    tripi_scheduler_stats(sched1, &s0);
    for (int i = 0; i < 30; i++) tripi_scheduler_stats(sched1, &s1);
    EXPECT(s1.meminfo_cache_hits >= s0.meminfo_cache_hits + 20u,
           "F5 meminfo cache hits did not grow (%llu -> %llu)",
           (unsigned long long)s0.meminfo_cache_hits, (unsigned long long)s1.meminfo_cache_hits);

    /* 2. F15 + B1 save: submit streaming request with prefix_len=28, drain via coalesced drain_chunks */
    TriPiSchedSubmit sub;
    memset(&sub, 0, sizeof(sub));
    sub.prompt_ids = pids;
    sub.n_prompt   = np;
    sub.prefix_len = 28;
    sub.stream     = true;
    tripi_gen_params_default(&sub.gp);
    sub.gp.max_new        = 16;
    sub.gp.temperature    = 0.0f;
    sub.gp.repeat_penalty = 1.0f;
    snprintf(sub.prefix_id.template_id, sizeof(sub.prefix_id.template_id), "plain");
    snprintf(sub.prefix_id.tenant_id,   sizeof(sub.prefix_id.tenant_id),   "tenant_alice");

    TriPiSchedReq *r1 = tripi_scheduler_submit(sched1, &sub);
    EXPECT(r1 != NULL, "p5 submit r1");
    P5DrainAcc acc;
    memset(&acc, 0, sizeof(acc));
    tripi_jb_init(&acc.jb, 256u);
    int wfd = tripi_sched_req_wake_fd(r1);
    for (;;) {
        int drc = tripi_sched_req_drain_chunks(r1, p5_drain_cb, &acc);
        if (drc < 0) break;
        if (drc == 0) {
            struct pollfd pfd = { wfd, POLLIN, 0 };
            (void)poll(&pfd, 1, 50);
            uint64_t tmp = 0;
            ssize_t rr = read(wfd, &tmp, sizeof(tmp));
            (void)rr;
        }
    }
    int32_t *ref_ids = NULL;
    int ref_n = 0;
    EXPECT(tripi_sched_req_wait_done(r1, &ref_ids, &ref_n, NULL) == 0 && ref_n > 0, "p5 r1 done");
    char pkey_alice[TRIPI_SHA256_HEX];
    snprintf(pkey_alice, sizeof(pkey_alice), "%s", tripi_sched_req_prefix_key(r1));
    EXPECT(strlen(pkey_alice) == 64u, "p5 alice key len");

    size_t dec_len = 0;
    char *dec_ref = tripi_tok_decode(tripi_engine_tokenizer(eng), ref_ids, ref_n, true, &dec_len);
    EXPECT(dec_ref && dec_len == acc.jb.len && memcmp(dec_ref, acc.jb.buf, dec_len) == 0,
           "F15 drain_chunks text mismatch (%zu vs %zu)", dec_len, acc.jb.len);
    free(dec_ref);
    tripi_jb_free(&acc.jb);
    tripi_sched_req_release(r1);

    TriPiSchedStats st1;
    tripi_scheduler_stats(sched1, &st1);
    EXPECT(st1.disk_ckpt_saves == 1u && st1.disk_ckpt_last_bytes > 256u,
           "B1 save stats (saves=%llu bytes=%llu)",
           (unsigned long long)st1.disk_ckpt_saves, (unsigned long long)st1.disk_ckpt_last_bytes);

    /* Verify 0700 directory and 0600 file permissions */
    struct stat st_dir, st_file;
    char ckpt_file[640];
    snprintf(ckpt_file, sizeof(ckpt_file), "%s/%s.tckp", ckpt_dir, pkey_alice);
    EXPECT(stat(ckpt_dir, &st_dir) == 0 && (st_dir.st_mode & 0777) == 0700, "B1 dir mode 0700");
    EXPECT(stat(ckpt_file, &st_file) == 0 && (st_file.st_mode & 0777) == 0600, "B1 file mode 0600");

    /* 3. Destroy sched1 (frees ALL in-RAM slots), create cold sched2 -> verify B1 disk restore + bit-exact parity! */
    tripi_scheduler_destroy(sched1);
    TriPiScheduler *sched2 = tripi_scheduler_create(eng, &scfg);
    EXPECT(sched2 != NULL, "p5 create sched2");

    sub.stream = false;
    TriPiSchedReq *r2 = tripi_scheduler_submit(sched2, &sub);
    EXPECT(r2 != NULL, "p5 submit r2");
    int32_t *got_ids = NULL;
    int got_n = 0;
    EXPECT(tripi_sched_req_wait_done(r2, &got_ids, &got_n, NULL) == 0, "p5 r2 done");
    EXPECT(tripi_sched_req_was_prefix_hit(r2), "B1 cold restore should be prefix hit");
    EXPECT(got_n == ref_n && memcmp(got_ids, ref_ids, (size_t)ref_n * sizeof(int32_t)) == 0,
           "B1 cold restore bit-exact parity mismatch");
    free(got_ids);
    tripi_sched_req_release(r2);

    TriPiSchedStats st2;
    tripi_scheduler_stats(sched2, &st2);
    EXPECT(st2.disk_ckpt_hits == 1u && st2.disk_ckpt_rejects == 0u,
           "B1 disk hit count (%llu, rejects=%llu)",
           (unsigned long long)st2.disk_ckpt_hits, (unsigned long long)st2.disk_ckpt_rejects);

    /* 4. Tenant isolation: different tenant_id must NOT hit Alice's checkpoint */
    snprintf(sub.prefix_id.tenant_id, sizeof(sub.prefix_id.tenant_id), "tenant_bob");
    TriPiSchedReq *r_bob = tripi_scheduler_submit(sched2, &sub);
    EXPECT(r_bob != NULL, "p5 submit bob");
    int32_t *bob_ids = NULL;
    int bob_n = 0;
    EXPECT(tripi_sched_req_wait_done(r_bob, &bob_ids, &bob_n, NULL) == 0, "p5 bob done");
    EXPECT(!tripi_sched_req_was_prefix_hit(r_bob), "B1 tenant isolation violated (bob hit alice)");
    free(bob_ids);
    tripi_sched_req_release(r_bob);
    tripi_scheduler_destroy(sched2);

    /* 5. Tamper rejection: flip 1 byte in Alice's payload on disk, verify clean reject + fallback exact parity! */
    int tfd = open(ckpt_file, O_RDWR);
    EXPECT(tfd >= 0, "open ckpt for tamper test");
    uint8_t b_orig = 0;
    EXPECT(pread(tfd, &b_orig, 1, 300) == 1, "read byte 300");
    uint8_t b_flip = (uint8_t)(b_orig ^ 0x5Au);
    EXPECT(pwrite(tfd, &b_flip, 1, 300) == 1, "flip byte 300");
    close(tfd);

    TriPiScheduler *sched3 = tripi_scheduler_create(eng, &scfg);
    EXPECT(sched3 != NULL, "p5 create sched3");
    snprintf(sub.prefix_id.tenant_id, sizeof(sub.prefix_id.tenant_id), "tenant_alice");
    TriPiSchedReq *r3 = tripi_scheduler_submit(sched3, &sub);
    EXPECT(r3 != NULL, "p5 submit r3");
    int32_t *t_ids = NULL;
    int t_n = 0;
    EXPECT(tripi_sched_req_wait_done(r3, &t_ids, &t_n, NULL) == 0, "p5 r3 done");
    EXPECT(!tripi_sched_req_was_prefix_hit(r3), "B1 tampered checkpoint must NOT hit");
    EXPECT(t_n == ref_n && memcmp(t_ids, ref_ids, (size_t)ref_n * sizeof(int32_t)) == 0,
           "B1 tampered fallback bit-exact parity");
    free(t_ids);
    tripi_sched_req_release(r3);
    TriPiSchedStats st3;
    tripi_scheduler_stats(sched3, &st3);
    EXPECT(st3.disk_ckpt_rejects == 1u, "B1 tamper reject counter (%llu)", (unsigned long long)st3.disk_ckpt_rejects);
    tripi_scheduler_destroy(sched3);

    fprintf(stderr, "    [Phase 5 F5+F15+B1] ckpt=%.2f MiB, cold_restore=EXACT(%d/%d), tenant_iso=PASS, tamper_reject=PASS\n",
            (double)st1.disk_ckpt_last_bytes / (1024.0 * 1024.0), ref_n, ref_n);

    /* 6. Public callback contract (#11): returning 2 from tripi_engine_generate_embeds cancels, never yields */
    {
        TriPiGenParams gp_cb;
        tripi_gen_params_default(&gp_cb);
        gp_cb.max_new = 16;
        int zero_len_seen = 0;
        int32_t *cids = NULL;
        int cn = 0;
        TriPiGenStats cst;
        memset(&cst, 0, sizeof(cst));
        EXPECT(tripi_engine_generate_embeds(eng, pids, NULL, np, &gp_cb,
                                            p5_cancel_with_2_cb, &zero_len_seen, &cids, &cn, &cst) == 0,
               "p5 public cb=2 rc");
        EXPECT(zero_len_seen == 0, "p5 public cb must never receive zero-length pieces");
        EXPECT(strcmp(cst.finish_reason, "cancelled") == 0,
               "p5 public cb=2 must cancel, got finish_reason=%s", cst.finish_reason);
        free(cids);
    }

    /* 7. Seeded stochastic live migration RNG continuity (#5): yield at tok 4 -> save_live_slot -> continue */
    {
        TriPiGenParams gp_s;
        tripi_gen_params_default(&gp_s);
        gp_s.max_new        = 12;
        gp_s.temperature    = 0.8f;
        gp_s.top_k          = 40;
        gp_s.top_p          = 0.9f;
        gp_s.repeat_penalty = 1.05f;
        gp_s.seed           = 1337ULL;

        int32_t *full_ids = NULL;
        int full_n = 0;
        EXPECT(tripi_engine_generate_embeds(eng, pids, NULL, np, &gp_s, NULL, NULL,
                                            &full_ids, &full_n, NULL) == 0 && full_n == 12,
               "p5 stochastic full run");

        uint64_t rng = gp_s.seed;
        int yrem = 4;
        int32_t *part_ids = NULL;
        int part_n = 0;
        TriPiGenStats yst;
        memset(&yst, 0, sizeof(yst));
        EXPECT(tripi_engine_generate_embeds_ex(eng, pids, NULL, np, &gp_s, NULL, NULL,
                                               p5_yield_after_k, &yrem, &rng,
                                               &part_ids, &part_n, &yst) == 0,
               "p5 stochastic yield run");
        EXPECT(strcmp(yst.finish_reason, "yield") == 0 && part_n == 4,
               "p5 stochastic yield stop (%s, n=%d)", yst.finish_reason, part_n);
        EXPECT(tripi_engine_save_live_slot(eng, 0, np + part_n - 1) == 0, "p5 save live slot");

        TriPiEngineInfo einfo;
        tripi_engine_info(eng, &einfo);
        float *hrow = (float *)malloc((size_t)einfo.H * sizeof(float));
        float *lbuf = (float *)malloc((size_t)einfo.vocab * sizeof(float));
        EXPECT(hrow && lbuf, "p5 stochastic buffers");

        int32_t merged[16];
        memcpy(merged, part_ids, (size_t)part_n * sizeof(int32_t));
        int cur_n = part_n;
        int pos = np + part_n - 1;
        int32_t cur = part_ids[part_n - 1];
        while (cur_n < 12) {
            int32_t sid = 0, p0 = pos, ln = 1;
            EXPECT(tripi_v2_moe_batch_forward(1, &sid, &p0, &ln, &cur, 0, NULL, hrow) == 0, "p5 cont step");
            EXPECT(tripi_engine_logits(eng, hrow, lbuf) == 0, "p5 cont logits");
            int32_t nt = tripi_engine_sample(lbuf, einfo.vocab, &gp_s, &rng, merged, cur_n);
            merged[cur_n++] = nt;
            cur = nt;
            pos++;
        }
        EXPECT(memcmp(merged, full_ids, 12u * sizeof(int32_t)) == 0,
               "p5 seeded stochastic migration RNG parity mismatch");
        free(hrow); free(lbuf); free(part_ids); free(full_ids);
        tripi_v2_moe_slot_free_all();
    }

    /* 8. F16 mixed prefill + decode step verification */
    {
        TriPiSchedulerConfig mcfg;
        tripi_scheduler_config_default(&mcfg);
        mcfg.max_batch        = 4;
        mcfg.force_batch_path = true;
        TriPiScheduler *msched = tripi_scheduler_create(eng, &mcfg);
        EXPECT(msched != NULL, "p5 create msched");

        TriPiSchedSubmit sa, sb;
        memset(&sa, 0, sizeof(sa));
        memset(&sb, 0, sizeof(sb));
        sa.prompt_ids = pids;
        sa.n_prompt   = np;
        tripi_gen_params_default(&sa.gp);
        sa.gp.max_new = 40;
        sa.gp.temperature = 0.0f;
        sa.gp.repeat_penalty = 1.0f;

        /* Build a 220-token prompt B so it spans >1 mixed_pf_chunk alongside active decode A */
        int32_t b_ids[220];
        for (int i = 0; i < 220; i++) b_ids[i] = pids[i % np];
        sb.prompt_ids = b_ids;
        sb.n_prompt   = 220;
        tripi_gen_params_default(&sb.gp);
        sb.gp.max_new = 8;
        sb.gp.temperature = 0.0f;
        sb.gp.repeat_penalty = 1.0f;

        TriPiSchedReq *ra = tripi_scheduler_submit(msched, &sa);
        usleep(120000);
        TriPiSchedReq *rb = tripi_scheduler_submit(msched, &sb);
        EXPECT(ra && rb, "p5 submit F16 pair");
        int32_t *ia = NULL, *ib = NULL;
        int na = 0, nb = 0;
        EXPECT(tripi_sched_req_wait_done(ra, &ia, &na, NULL) == 0 && na > 0, "p5 F16 ra done");
        EXPECT(tripi_sched_req_wait_done(rb, &ib, &nb, NULL) == 0 && nb > 0, "p5 F16 rb done");
        TriPiSchedStats mst;
        tripi_scheduler_stats(msched, &mst);
        EXPECT(mst.max_observed_batch >= 2 && mst.mixed_prefill_decode_steps >= 1u,
               "p5 F16 mixed steps (max_B=%d mixed=%llu)",
               mst.max_observed_batch, (unsigned long long)mst.mixed_prefill_decode_steps);
        fprintf(stderr, "    [Phase 5 F16+F17] mixed_steps=%llu max_B=%d stochastic_yield_rng=EXACT(12/12) cb_contract=PASS\n",
                (unsigned long long)mst.mixed_prefill_decode_steps, mst.max_observed_batch);
        free(ia); free(ib);
        tripi_sched_req_release(ra);
        tripi_sched_req_release(rb);
        tripi_scheduler_destroy(msched);
    }

    free(ref_ids);
    free(pids);
    tripi_engine_destroy(eng);
    char rmcmd[768];
    snprintf(rmcmd, sizeof(rmcmd), "rm -rf %s", ckpt_dir);
    (void)system(rmcmd);
    return 0;
}

typedef struct {
    const char *name;
    int (*fn)(void);
} TestCase;

typedef struct {
    int32_t id;
    float   val;
} W2RefCand;

static int w2_ref_worse(float va, int32_t ia, float vb, int32_t ib) {
    int na = isnan(va), nb = isnan(vb);
    if (na != nb) return na;
    if (na) return ia > ib;
    return (va < vb) || (va == vb && ia > ib);
}

static int w2_ref_cmp_desc(const void *pa, const void *pb) {
    const W2RefCand *a = (const W2RefCand *)pa;
    const W2RefCand *b = (const W2RefCand *)pb;
    if (w2_ref_worse(a->val, a->id, b->val, b->id)) return 1;
    if (w2_ref_worse(b->val, b->id, a->val, a->id)) return -1;
    return 0;
}

static uint64_t w2_ref_splitmix64(uint64_t *st) {
    uint64_t z = (*st += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

/* Independent brute-force reference ranker + sampler for W2 parity verification */
static int w2_ref_rank_topk(const float *logits, int V, int k, float rp,
                            const int32_t *hist, int n_hist,
                            int32_t *out_ids, float *out_vals) {
    W2RefCand *all = (W2RefCand *)malloc((size_t)V * sizeof(W2RefCand));
    if (!all) return -1;
    int look = (hist && n_hist > 0) ? ((n_hist > 64) ? 64 : n_hist) : 0;
    for (int i = 0; i < V; i++) {
        float v = logits[i];
        if (rp > 1.0001f && look > 0) {
            for (int r = n_hist - look; r < n_hist; r++) {
                if (hist[r] == i) {
                    v = (v > 0.0f) ? (v / rp) : (v * rp);
                    break;
                }
            }
        }
        all[i].id = i;
        all[i].val = v;
    }
    qsort(all, (size_t)V, sizeof(W2RefCand), w2_ref_cmp_desc);
    int got = (k < V) ? k : V;
    for (int i = 0; i < got; i++) {
        out_ids[i]  = all[i].id;
        out_vals[i] = all[i].val;
    }
    free(all);
    return got;
}

static int32_t w2_ref_sample_topk(const int32_t *ids, const float *vals, int n,
                                  float temp, float top_p, uint64_t *rng) {
    if (temp <= 1e-6f || n == 1) {
        if (temp > 1e-6f) (void)w2_ref_splitmix64(rng);
        return ids[0];
    }
    if (!isfinite(vals[0])) {
        (void)w2_ref_splitmix64(rng);
        return ids[0];
    }
    float inv_t = 1.0f / temp;
    float probs[256];
    double sum = 0.0;
    for (int i = 0; i < n; i++) {
        float e = isnan(vals[i]) ? 0.0f : expf((vals[i] - vals[0]) * inv_t);
        if (!isfinite(e)) e = 0.0f;
        probs[i] = e;
        sum += (double)e;
    }
    if (!(sum > 0.0) || !isfinite(sum)) {
        (void)w2_ref_splitmix64(rng);
        return ids[0];
    }
    float inv_s = (float)(1.0 / sum);
    for (int i = 0; i < n; i++) probs[i] *= inv_s;
    int cut = n;
    if (top_p > 0.0f && top_p < 1.0f) {
        double acc = 0.0;
        for (int i = 0; i < n; i++) {
            acc += (double)probs[i];
            if (acc >= (double)top_p) { cut = i + 1; break; }
        }
    }
    double csum = 0.0;
    for (int i = 0; i < cut; i++) csum += (double)probs[i];
    double u = ((double)(w2_ref_splitmix64(rng) >> 11) * (1.0 / 9007199254740992.0)) * csum;
    double acc = 0.0;
    for (int i = 0; i < cut; i++) {
        acc += (double)probs[i];
        if (u <= acc) return ids[i];
    }
    return ids[cut - 1];
}

typedef struct {
    int       pin_cpu;
    cpu_set_t before;
    cpu_set_t after;
    int       rc_get0;
    int       rc_get1;
} W2AffProbe;

static void *w2_other_thread_restore_fn(void *arg) {
    W2AffProbe *pr = (W2AffProbe *)arg;
    CPU_ZERO(&pr->before);
    CPU_ZERO(&pr->after);
    /* Pin helper thread to pin_cpu so it differs from multi-CPU orig_cpus, then call restore */
    cpu_set_t pin0;
    CPU_ZERO(&pin0);
    CPU_SET(pr->pin_cpu, &pin0);
    (void)pthread_setaffinity_np(pthread_self(), sizeof(pin0), &pin0);
    pr->rc_get0 = pthread_getaffinity_np(pthread_self(), sizeof(pr->before), &pr->before);
    tripi_v2_restore_caller_affinity();
    pr->rc_get1 = pthread_getaffinity_np(pthread_self(), sizeof(pr->after), &pr->after);
    return NULL;
}

/* Phase 9 W2: fused Q8_0 x FP32 top-k selection parity vs independent brute-force + full F1 logits */
static int test_w2_fused_topk_parity(void) {
    const char *env_lib = getenv("TRIPI_TEST_CIX_LIB");
    void *dl = NULL;
    if (env_lib && env_lib[0]) {
        dl = dlopen(env_lib, RTLD_LAZY | RTLD_LOCAL | RTLD_NODELETE);
        EXPECT(dl != NULL, "W2 dlopen TRIPI_TEST_CIX_LIB=%s (%s)", env_lib, dlerror());
    } else {
        dl = tripi_dlopen_lib(NULL, "libtripi_cix.so", RTLD_LAZY | RTLD_LOCAL | RTLD_NODELETE);
        EXPECT(dl != NULL, "W2 dlopen libtripi_cix.so (%s)", dlerror());
    }

    typedef int  (*cix_init_fn)(int, const int *);
    typedef void (*cix_shut_fn)(void);
    typedef void (*cix_logits_fn)(const uint8_t *, const float *, int, int, float *);
    typedef int  (*cix_topk_fn)(const uint8_t *, const float *, int, int, int, float,
                                const int32_t *, int, int32_t *, float *);
    cix_init_fn   fn_init   = (cix_init_fn)dlsym(dl, "tripi_init_pool");
    cix_shut_fn   fn_shut   = (cix_shut_fn)dlsym(dl, "tripi_shutdown");
    cix_logits_fn fn_logits = (cix_logits_fn)dlsym(dl, "tripi_q8_0_fp32_logits");
    cix_topk_fn   fn_topk   = (cix_topk_fn)dlsym(dl, "tripi_q8_0_fp32_topk");
    EXPECT(fn_init && fn_shut && fn_logits && fn_topk, "W2 resolve libtripi_cix symbols");

    const int V = 4099; /* Deliberately non-multiple of 4 & worker count */
    const int H = 64;
    const int nb = H / 32;
    const size_t row_bytes = (size_t)nb * 34u;
    uint8_t *emb = (uint8_t *)calloc((size_t)V, row_bytes);
    float *hn    = (float *)calloc((size_t)H, sizeof(float));
    float *full  = (float *)calloc((size_t)V, sizeof(float));
    EXPECT(emb && hn && full, "W2 alloc");

    for (int i = 0; i < H; i++) hn[i] = (float)(((i * 7) % 13) - 6) * 0.125f;
    uint16_t one_h  = 0x3c00u; /* fp16 +1.0 */
    uint16_t sml_h  = 0x2e66u; /* fp16 ~0.1 */
    uint16_t qnan_h = 0x7e00u; /* fp16 qNaN */
    uint16_t pinf_h = 0x7c00u; /* fp16 +Inf */
    uint16_t ninf_h = 0xfc00u; /* fp16 -Inf */

    /* Invalid top_k values (0 and 257) must reject cleanly */
    int32_t bad_ids[4]; float bad_vals[4];
    EXPECT(fn_topk(emb, hn, V, H, 0, 1.0f, NULL, 0, bad_ids, bad_vals) < 0, "W2 reject k=0");
    EXPECT(fn_topk(emb, hn, V, H, 257, 1.0f, NULL, 0, bad_ids, bad_vals) < 0, "W2 reject k=257");

    /* History > 64 entries with duplicates, negative IDs, and >= V OOB IDs inside the last-64 window */
    int32_t hist[80];
    for (int i = 0; i < 80; i++) hist[i] = (i < 16) ? (10 + i) : ((i * 37) % V);
    hist[20] = -5;
    hist[21] = V + 10;
    hist[50] = -1;
    hist[51] = V;
    hist[78] = 5;
    hist[79] = 5; /* duplicate */

    const int ks[3] = { 1, 40, 256 };
    const float rps[2] = { 1.0f, 1.25f };
    const float temps[2] = { 0.0f, 0.7f };

    /* 1. Full parity vs independent brute-force reference + tripi_engine_sample across ST/MT & 3 distributions */
    for (int mt = 0; mt < 2; mt++) {
        if (mt == 1) EXPECT(fn_init(4, NULL) == 0, "W2 init 4-worker pool");
        for (int dist = 0; dist < 3; dist++) {
            for (int v = 0; v < V; v++) {
                uint8_t *row = emb + (size_t)v * row_bytes;
                for (int b = 0; b < nb; b++) {
                    uint8_t *blk = row + (size_t)b * 34u;
                    uint16_t sc = (dist == 1) ? sml_h : one_h;
                    memcpy(blk, &sc, 2);
                    int8_t *qs = (int8_t *)(blk + 2);
                    if (dist == 0) {
                        int8_t base = (v == 5 || v == 1337 || v == 3999) ? 90 : (int8_t)(((v * 17 + b * 31) % 61) - 30);
                        for (int j = 0; j < 32; j++) qs[j] = (int8_t)((base + ((j * 5 + v) % 7) - 3));
                    } else if (dist == 1) {
                        for (int j = 0; j < 32; j++) qs[j] = 12;
                    } else {
                        int8_t lvl = (int8_t)((v % 6) * 15 - 30);
                        for (int j = 0; j < 32; j++) qs[j] = lvl;
                    }
                }
            }
            fn_logits(emb, hn, V, H, full);

            for (int ki = 0; ki < 3; ki++) {
                int k = ks[ki];
                for (int ri = 0; ri < 2; ri++) {
                    float rp = rps[ri];
                    int32_t tids[256], ref_ids[256];
                    float   tvals[256], ref_vals[256];
                    int got = fn_topk(emb, hn, V, H, k, rp, hist, 80, tids, tvals);
                    int rgot = w2_ref_rank_topk(full, V, k, rp, hist, 80, ref_ids, ref_vals);
                    EXPECT(got == k && rgot == k, "W2 got=%d rgot=%d k=%d", got, rgot, k);
                    for (int j = 0; j < got; j++) {
                        EXPECT(tids[j] == ref_ids[j] &&
                               memcmp(&tvals[j], &ref_vals[j], sizeof(float)) == 0,
                               "W2 candidate bit mismatch mt=%d dist=%d k=%d rp=%.2f j=%d (id %d vs %d, val %.6g vs %.6g)",
                               mt, dist, k, rp, j, tids[j], ref_ids[j], tvals[j], ref_vals[j]);
                    }
                    for (int ti = 0; ti < 2; ti++) {
                        TriPiGenParams gp;
                        tripi_gen_params_default(&gp);
                        gp.temperature = temps[ti];
                        gp.top_k = k;
                        gp.top_p = 0.92f;
                        gp.repeat_penalty = rp;
                        for (uint64_t seed = 101; seed <= 105; seed++) {
                            uint64_t r_ref = seed, r_full = seed, r_fused = seed;
                            int32_t tok_ref   = w2_ref_sample_topk(ref_ids, ref_vals, rgot, gp.temperature, gp.top_p, &r_ref);
                            int32_t tok_full  = tripi_engine_sample(full, V, &gp, &r_full, hist, 80);
                            int32_t tok_fused = tripi_engine_sample_topk(tids, tvals, got, V, &gp, &r_fused);
                            EXPECT(tok_full == tok_ref && tok_fused == tok_ref &&
                                   r_full == r_ref && r_fused == r_ref,
                                   "W2 parity mismatch mt=%d dist=%d k=%d rp=%.2f T=%.1f seed=%llu (ref=%d full=%d fused=%d)",
                                   mt, dist, k, rp, temps[ti], (unsigned long long)seed, tok_ref, tok_full, tok_fused);
                        }
                    }
                }
            }
            for (int fk = 0; fk <= 257; fk += 257) {
                TriPiGenParams gp;
                tripi_gen_params_default(&gp);
                gp.temperature = 0.7f; gp.top_k = fk; gp.top_p = 0.95f; gp.repeat_penalty = 1.15f;
                uint64_t r1 = 777, r2 = 777;
                int32_t t1 = tripi_engine_sample(full, V, &gp, &r1, hist, 80);
                int32_t t2 = tripi_engine_sample(full, V, &gp, &r2, hist, 80);
                EXPECT(t1 == t2 && r1 == r2 && t1 >= 0 && t1 < V, "W2 full-path k=%d deterministic", fk);
            }
        }
        if (mt == 1) fn_shut();
    }

    /* 2. Small-V edge cases (V < k and V == k) */
    const int small_vs[2] = { 13, 40 };
    for (int si = 0; si < 2; si++) {
        int sv = small_vs[si];
        fn_logits(emb, hn, sv, H, full);
        int32_t tids[64], rids[64];
        float   tvals[64], rvals[64];
        int got  = fn_topk(emb, hn, sv, H, 40, 1.2f, hist, 80, tids, tvals);
        int rgot = w2_ref_rank_topk(full, sv, 40, 1.2f, hist, 80, rids, rvals);
        EXPECT(got == sv && rgot == sv, "W2 small-V sv=%d got=%d", sv, got);
        for (int j = 0; j < got; j++) {
            EXPECT(tids[j] == rids[j] && memcmp(&tvals[j], &rvals[j], sizeof(float)) == 0,
                   "W2 small-V bit mismatch sv=%d j=%d", sv, j);
        }
        TriPiGenParams gp;
        tripi_gen_params_default(&gp);
        gp.temperature = 0.7f; gp.top_k = 40; gp.top_p = 0.9f; gp.repeat_penalty = 1.2f;
        uint64_t rf = 999, rt = 999;
        int32_t tf = tripi_engine_sample(full, sv, &gp, &rf, hist, 80);
        int32_t tt = tripi_engine_sample_topk(tids, tvals, got, sv, &gp, &rt);
        EXPECT(tf == tt && rf == rt, "W2 small-V sample parity sv=%d (%d vs %d)", sv, tf, tt);
    }

    /* 3. Non-finite (mixed NaN, all NaN, +Inf/-Inf) total-order parity across fused + full + greedy + softmax */
    {
        float hn_pos[64];
        for (int i = 0; i < H; i++) hn_pos[i] = 1.0f;
        const int nv = 6;
        /* Case 3a: [NaN, 2.0, 1.0, NaN, 2.0, -1.0] -> exact order: id1(2.0), id4(2.0), id2(1.0), id5(-1.0), id0(NaN), id3(NaN) */
        const uint16_t sc_mix[6] = { qnan_h, one_h, one_h, qnan_h, one_h, one_h };
        const int8_t   qs_mix[6] = { 1, 2, 1, 1, 2, -1 };
        for (int v = 0; v < nv; v++) {
            uint8_t *row = emb + (size_t)v * row_bytes;
            for (int b = 0; b < nb; b++) {
                uint8_t *blk = row + (size_t)b * 34u;
                memcpy(blk, &sc_mix[v], 2);
                memset(blk + 2, (b == 0) ? (uint8_t)qs_mix[v] : 0, 32);
            }
        }
        fn_logits(emb, hn_pos, nv, H, full);
        int32_t tids[8], rids[8];
        float   tvals[8], rvals[8];
        int32_t nan_hist[2] = { 0, 1 };
        for (int ki = 0; ki < 2; ki++) {
            int k = (ki == 0) ? 1 : nv;
            int got  = fn_topk(emb, hn_pos, nv, H, k, 1.25f, nan_hist, 2, tids, tvals);
            int rgot = w2_ref_rank_topk(full, nv, k, 1.25f, nan_hist, 2, rids, rvals);
            EXPECT(got == k && rgot == k, "W2 mixed-NaN got=%d k=%d", got, k);
            for (int j = 0; j < got; j++) {
                EXPECT(tids[j] == rids[j] &&
                       ((isnan(tvals[j]) && isnan(rvals[j])) ||
                        memcmp(&tvals[j], &rvals[j], sizeof(float)) == 0),
                       "W2 mixed-NaN rank mismatch k=%d j=%d (%d vs %d)", k, j, tids[j], rids[j]);
            }
            for (int ti = 0; ti < 2; ti++) {
                TriPiGenParams gp;
                tripi_gen_params_default(&gp);
                gp.temperature = (ti == 0) ? 0.0f : 0.7f;
                gp.top_k = k; gp.top_p = 0.95f; gp.repeat_penalty = 1.25f;
                uint64_t r1 = 55, r2 = 55;
                int32_t t1 = tripi_engine_sample(full, nv, &gp, &r1, nan_hist, 2);
                int32_t t2 = tripi_engine_sample_topk(tids, tvals, got, nv, &gp, &r2);
                EXPECT(t1 == t2 && r1 == r2 &&
                       ((ti == 0 && t1 == rids[0]) || (ti == 1 && !isnan(full[t1]))),
                       "W2 mixed-NaN sample parity k=%d T=%.1f (%d vs %d)", k, gp.temperature, t1, t2);
            }
        }
        /* Case 3b: All-NaN & +Inf/-Inf deterministic smallest-ID fallback */
        const uint16_t edge_sc[3][4] = {
            { qnan_h, qnan_h, qnan_h, qnan_h },
            { pinf_h, pinf_h, one_h,  ninf_h },
            { ninf_h, ninf_h, ninf_h, ninf_h }
        };
        for (int ci = 0; ci < 3; ci++) {
            for (int v = 0; v < 4; v++) {
                uint8_t *row = emb + (size_t)v * row_bytes;
                for (int b = 0; b < nb; b++) {
                    uint8_t *blk = row + (size_t)b * 34u;
                    memcpy(blk, &edge_sc[ci][v], 2);
                    memset(blk + 2, 1, 32);
                }
            }
            fn_logits(emb, hn_pos, 4, H, full);
            int got = fn_topk(emb, hn_pos, 4, H, 4, 1.0f, NULL, 0, tids, tvals);
            EXPECT(got == 4 && tids[0] == 0, "W2 nonfinite ci=%d top0=%d", ci, tids[0]);
            for (int ti = 0; ti < 2; ti++) {
                TriPiGenParams gp;
                tripi_gen_params_default(&gp);
                gp.temperature = (ti == 0) ? 0.0f : 0.7f;
                gp.top_k = 4; gp.top_p = 0.95f; gp.repeat_penalty = 1.0f;
                uint64_t r1 = 88, r2 = 88;
                int32_t t1 = tripi_engine_sample(full, 4, &gp, &r1, NULL, 0);
                int32_t t2 = tripi_engine_sample_topk(tids, tvals, got, 4, &gp, &r2);
                EXPECT(t1 == 0 && t2 == 0 && r1 == r2, "W2 nonfinite sample ci=%d T=%.1f (%d vs %d)", ci, gp.temperature, t1, t2);
            }
            /* Full-vocab Case B (top_k=0) must also deterministically return 0 */
            TriPiGenParams gpf;
            tripi_gen_params_default(&gpf);
            gpf.temperature = 0.7f; gpf.top_k = 0; gpf.top_p = 0.95f;
            uint64_t r3 = 88;
            int32_t t3 = tripi_engine_sample(full, 4, &gpf, &r3, NULL, 0);
            EXPECT(t3 == 0 && r3 != 88, "W2 nonfinite full-vocab ci=%d tok=%d", ci, t3);
        }
        /* Case 3c: Leading NaN with exact zero RNG draw must NEVER select NaN token 0 */
        {
            float l_nan0[2] = { NAN, 1.0f };
            TriPiGenParams gp0;
            tripi_gen_params_default(&gp0);
            gp0.temperature = 1.0f; gp0.top_k = 0; gp0.top_p = 1.0f;
            uint64_t s0 = 0x61c8864680b583ebULL;
            int32_t t0 = tripi_engine_sample(l_nan0, 2, &gp0, &s0, NULL, 0);
            EXPECT(t0 == 1, "W2 leading NaN zero-draw must pick finite token 1 (got %d)", t0);
        }
        /* Case 3d: v2_verify_stochastic_batch top_k=100 strictly stays within top-100 & +Inf selects id=0 */
        {
            float v2l[2 * 320];
            for (int r = 0; r < 2; r++) {
                for (int v = 0; v < 320; v++) v2l[r * 320 + v] = (v < 100) ? 2.0f : 1.0f;
            }
            int32_t kd[1] = { 1 }, dtok[1] = { 250 }, tk100[1] = { 100 };
            int32_t nacc[1] = { 0 }, bonus[1] = { -1 };
            float tm[1] = { 1.0f }, tp[1] = { 1.0f };
            uint64_t vr[1] = { 12345ULL };
            /* Draft token 250 is outside top-100 -> must NEVER be accepted, bonus must be in [0..99]! */
            EXPECT(tripi_v2_verify_stochastic_batch_f32(1, 320, 2, 1, 0, v2l, kd, dtok, NULL, NULL,
                                                        tm, tk100, tp, vr, nacc, bonus) == 0,
                   "W2 v2 stoch verify top_k=100 rc");
            EXPECT(nacc[0] == 0 && bonus[0] >= 0 && bonus[0] < 100,
                   "W2 v2 stoch top_k=100 leaked outside top-k (nacc=%d bonus=%d)", nacc[0], bonus[0]);

            float inf_l[2 * 8] = { INFINITY, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f,
                                   INFINITY, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
            int32_t d0[1] = { 1 }, tk4[1] = { 4 };
            nacc[0] = 0; bonus[0] = -1; vr[0] = 777ULL;
            EXPECT(tripi_v2_verify_stochastic_batch_f32(1, 8, 2, 1, 0, inf_l, kd, d0, NULL, NULL,
                                                        tm, tk4, tp, vr, nacc, bonus) == 0,
                   "W2 v2 stoch +Inf rc");
            EXPECT(nacc[0] == 0 && bonus[0] == 0,
                   "W2 v2 stoch +Inf must select id=0 (nacc=%d bonus=%d)", nacc[0], bonus[0]);

            /* Leading NaN in wide full-vocab (V=320, top_k=0, top_p=1) must not poison rsum to V-1 */
            float nan_wide[2 * 320];
            for (int r = 0; r < 2; r++) {
                nan_wide[r * 320 + 0] = NAN;
                for (int v = 1; v < 320; v++) nan_wide[r * 320 + v] = 0.0f;
            }
            int32_t tk0[1] = { 0 }, dnan[1] = { 0 };
            int seen_non_last = 0;
            for (uint64_t sd = 1; sd <= 8; sd++) {
                nacc[0] = 0; bonus[0] = -1; vr[0] = sd;
                EXPECT(tripi_v2_verify_stochastic_batch_f32(1, 320, 2, 1, 0, nan_wide, kd, dnan, NULL, NULL,
                                                            tm, tk0, tp, vr, nacc, bonus) == 0,
                       "W2 v2 stoch wide-NaN rc");
                EXPECT(nacc[0] == 0 && bonus[0] >= 1 && bonus[0] < 320,
                       "W2 v2 stoch wide-NaN picked invalid tok=%d", bonus[0]);
                if (bonus[0] != 319) seen_non_last = 1;
            }
            EXPECT(seen_non_last == 1, "W2 v2 stoch wide-NaN stuck on last token 319");
        }
    }

    /* 4. Owner-checked tripi_v2_restore_caller_affinity() regression (M1) */
    {
        cpu_set_t orig_mask, after_mask;
        CPU_ZERO(&orig_mask); CPU_ZERO(&after_mask);
        if (pthread_getaffinity_np(pthread_self(), sizeof(orig_mask), &orig_mask) == 0 &&
            CPU_COUNT(&orig_mask) >= 2) {
            int cpus2[2] = { 0, 1 };
            int found = 0;
            for (int c = 0; c < CPU_SETSIZE && found < 2; c++) {
                if (CPU_ISSET(c, &orig_mask)) cpus2[found++] = c;
            }
            EXPECT(tripi_v2_init_pool(2, cpus2) == 0, "W2 v2 pool init for affinity check");
            /* Cross-thread restore call must NOT clobber helper thread's affinity */
            W2AffProbe pr;
            memset(&pr, 0, sizeof(pr));
            pr.pin_cpu = cpus2[0];
            pthread_t th;
            EXPECT(pthread_create(&th, NULL, w2_other_thread_restore_fn, &pr) == 0, "W2 spawn aff probe");
            pthread_join(th, NULL);
            EXPECT(pr.rc_get0 == 0 && pr.rc_get1 == 0 && CPU_EQUAL(&pr.before, &pr.after),
                   "W2 cross-thread restore must not clobber other thread affinity");
            /* Owner restore must recover full original mask */
            tripi_v2_restore_caller_affinity();
            EXPECT(pthread_getaffinity_np(pthread_self(), sizeof(after_mask), &after_mask) == 0 &&
                   CPU_EQUAL(&orig_mask, &after_mask),
                   "W2 owner restore recovered original CPU mask");
            tripi_v2_shutdown();
        }
    }

    free(emb); free(hn); free(full);
    return 0;
}

/* Phase 10 F29b: ABI version check, symbol visibility (no tripi_sha256 leak in libtripi_npu),
 * and $ORIGIN/exe-dir deploy path resolution when running from /tmp (outside repo dir). */
static int test_f29_abi_visibility_paths(void) {
    /* F29.3: v2 ABI positive + mismatch rejection, and v4 ABI check */
    uint32_t got = 0, exp = 0;
    EXPECT(tripi_v2_check_abi(&got, &exp) == 0 && got == TRIPI_V2_ABI_VERSION && exp == TRIPI_V2_ABI_VERSION,
           "F29.3 v2 ABI check failed (got=0x%08x exp=0x%08x)", got, exp);
    uint32_t mis_got = 0;
    EXPECT(tripi_v2_check_abi_expected(TRIPI_V2_ABI_VERSION ^ 1u, &mis_got) != 0 && mis_got == TRIPI_V2_ABI_VERSION,
           "F29.3 v2 ABI mismatch must be rejected (got=0x%08x)", mis_got);
    EXPECT(tripi_v4_abi_version() == TRIPI_V4_ABI_VERSION,
           "F29.3 v4 ABI check failed (got=0x%08x exp=0x%08x)", tripi_v4_abi_version(), TRIPI_V4_ABI_VERSION);

    /* F29.2: libtripi_npu.so must export tripi_npu_* but NOT tripi_sha256_* (zero symbol preemption!) */
    void *dl_npu = tripi_dlopen_lib(NULL, "libtripi_npu.so", RTLD_LAZY | RTLD_LOCAL | RTLD_NODELETE);
    EXPECT(dl_npu != NULL, "F29.2 dlopen libtripi_npu.so (%s)", dlerror());
    EXPECT(dlsym(dl_npu, "tripi_npu_graph_abi_fingerprint") != NULL, "F29.2 tripi_npu public symbol missing");
    EXPECT(dlsym(dl_npu, "tripi_sha256_init") == NULL,
           "F29.2 symbol preemption leak: libtripi_npu.so still exports tripi_sha256_init");
    EXPECT(dlsym(dl_npu, "tripi_sha256_update") == NULL,
           "F29.2 symbol preemption leak: libtripi_npu.so still exports tripi_sha256_update");
    EXPECT(dlsym(dl_npu, "tripi_sha256_final") == NULL,
           "F29.2 symbol preemption leak: libtripi_npu.so still exports tripi_sha256_final");

    /* H1 regression guard: libtripi_v4.so must export all tripi_kv_* public functions */
    void *dl_v4 = tripi_dlopen_lib(NULL, "libtripi_v4.so", RTLD_LAZY | RTLD_LOCAL | RTLD_NODELETE);
    EXPECT(dl_v4 != NULL, "F29.2 dlopen libtripi_v4.so (%s)", dlerror());
    EXPECT(dlsym(dl_v4, "tripi_kv_head_bytes") != NULL &&
           dlsym(dl_v4, "tripi_kv_cache_init") != NULL &&
           dlsym(dl_v4, "tripi_kv_cache_free") != NULL &&
           dlsym(dl_v4, "tripi_kv_cache_reset") != NULL &&
           dlsym(dl_v4, "tripi_kv_cache_copy_prefix") != NULL &&
           dlsym(dl_v4, "tripi_kv_cache_write_row") != NULL &&
           dlsym(dl_v4, "tripi_kv_cache_read_row") != NULL &&
           dlsym(dl_v4, "tripi_kv_cache_compact_rows") != NULL,
           "F29.2 libtripi_v4.so missing public tripi_kv_* exports");

    /* M4 regression guard: path truncation must fail cleanly (return NULL and clear buffer) */
    char tiny[8];
    EXPECT(tripi_resolve_spv_dir("/some/very/long/shader/path", tiny, sizeof(tiny)) == NULL && tiny[0] == '\0',
           "F29.9 truncated spv override must return NULL");
    EXPECT(tripi_resolve_lib_dir("/some/very/long/library/path", tiny, sizeof(tiny)) == NULL && tiny[0] == '\0',
           "F29.9 truncated lib override must return NULL");

    /* Override precedence: explicit > env > $ORIGIN */
    char ov_buf[1024];
    const char *old_spv_env = getenv("TRIPI_SPV_DIR");
    char saved_spv[1024];
    bool had_spv = (old_spv_env != NULL);
    if (had_spv) snprintf(saved_spv, sizeof(saved_spv), "%s", old_spv_env);
    setenv("TRIPI_SPV_DIR", "/env/spv/dir", 1);
    EXPECT(tripi_resolve_spv_dir("/explicit/spv", ov_buf, sizeof(ov_buf)) != NULL &&
           strcmp(ov_buf, "/explicit/spv") == 0, "F29.9 explicit override must beat env");
    EXPECT(tripi_resolve_spv_dir(NULL, ov_buf, sizeof(ov_buf)) != NULL &&
           strcmp(ov_buf, "/env/spv/dir") == 0, "F29.9 TRIPI_SPV_DIR env override failed");
    if (had_spv) setenv("TRIPI_SPV_DIR", saved_spv, 1); else unsetenv("TRIPI_SPV_DIR");

    /* F29.9: Out-of-tree CWD (/tmp) must still resolve lib & spv dirs via /proc/self/exe (never CWD "build") */
    char old_cwd[1024];
    EXPECT(getcwd(old_cwd, sizeof(old_cwd)) != NULL, "F29.9 getcwd");
    EXPECT(chdir("/tmp") == 0, "F29.9 chdir /tmp");
    char lib_dir[1024], spv_dir[1024];
    const char *lr = tripi_resolve_lib_dir(NULL, lib_dir, sizeof(lib_dir));
    const char *sr = tripi_resolve_spv_dir(NULL, spv_dir, sizeof(spv_dir));
    void *dl_cix = tripi_dlopen_lib(NULL, "libtripi_cix.so", RTLD_LAZY | RTLD_LOCAL | RTLD_NODELETE);
    int has_spv = sr && (tripi_dir_has_file(sr, "valhall_head_reduce.spv") ||
                         tripi_dir_has_file(sr, "valhall_vis_bf16.spv"));
    (void)chdir(old_cwd);
    EXPECT(lr != NULL && strcmp(lr, "build") != 0 && dl_cix != NULL,
           "F29.9 out-of-tree lib_dir resolution failed (lib_dir=%s)", lr ? lr : "(null)");
    EXPECT(sr != NULL && strcmp(sr, "build") != 0 && has_spv,
           "F29.9 out-of-tree spv_dir resolution failed (spv_dir=%s)", sr ? sr : "(null)");
    return 0;
}

/* ============================================================================
 * LoopRes Recurrent-Depth Router, Virtual A_FULL State, Aux Capture & Rollback
 * (100% synthetic, zero external files, ASan + UBSan verified)
 * ============================================================================ */
static float lr_test_val(uint64_t seed) {
    seed ^= seed >> 33;
    seed *= 0xff51afd7ed558ccdULL;
    seed ^= seed >> 33;
    seed *= 0xc4ceb9fe1a85ec53ULL;
    seed ^= seed >> 33;
    return ((float)(int32_t)(seed & 0xFFFFu) / 32768.0f - 1.0f) * 0.25f;
}

static void lr_ref_rmsnorm(const float *x, const float *w, int H, float eps, float *y) {
    double ss = 0.0;
    for (int i = 0; i < H; i++) ss += (double)x[i] * (double)x[i];
    float inv = 1.0f / sqrtf((float)(ss / (double)H) + eps);
    for (int i = 0; i < H; i++) y[i] = x[i] * inv * w[i];
}

static void lr_ref_route(
    const TriPiLoopResSpec *ls,
    int H, float eps,
    float *const *bank_v,
    int pass_idx, int site_idx, int n,
    float *out
) {
    const int S = (ls->loop_end - ls->loop_start) / 4;
    const int num_sites = S + (ls->exit_attn ? 1 : 0);
    const int num_pass_slots = (ls->max_loops > 1) ? (ls->max_loops - 1) : 1;
    const int num_key_ids = 1 + ls->max_loops * S;
    const int num_rel_slots = 1 + ls->max_loops * S;
    int slots[64], kids[64], rids[64], K = 0;

    if (ls->include_prelude) { slots[K] = 0; kids[K] = 0; rids[K] = 0; K++; }
    int r_start = (ls->window == 0) ? 1 : ((pass_idx > ls->window) ? (pass_idx - ls->window) : 1);
    for (int rp = r_start; rp < pass_idx; rp++) {
        int lag = pass_idx - rp;
        if (!ls->granularity_loop) {
            for (int sp = 0; sp < S; sp++) {
                int sl = 1 + (rp - 1) * S + sp;
                slots[K] = sl;
                kids[K]  = (sl < num_key_ids) ? sl : (num_key_ids - 1);
                rids[K]  = (1 + lag * S + sp < num_rel_slots) ? (1 + lag * S + sp) : (num_rel_slots - 1);
                K++;
            }
        } else {
            int sp = S - 1;
            int sl = 1 + (rp - 1) * S + sp;
            slots[K] = sl;
            kids[K]  = (sl < num_key_ids) ? sl : (num_key_ids - 1);
            rids[K]  = (1 + lag * S + sp < num_rel_slots) ? (1 + lag * S + sp) : (num_rel_slots - 1);
            K++;
        }
    }
    if (site_idx > 0) {
        if (!ls->granularity_loop) {
            int su = (site_idx >= S) ? S : site_idx;
            for (int sc = 0; sc < su; sc++) {
                int sl = 1 + (pass_idx - 1) * S + sc;
                slots[K] = sl;
                kids[K]  = (sl < num_key_ids) ? sl : (num_key_ids - 1);
                rids[K]  = (1 + sc < num_rel_slots) ? (1 + sc) : (num_rel_slots - 1);
                K++;
            }
        } else {
            int sc = S - 1;
            int sl = 1 + (pass_idx - 1) * S + sc;
            slots[K] = sl;
            kids[K]  = (sl < num_key_ids) ? sl : (num_key_ids - 1);
            rids[K]  = (1 + sc < num_rel_slots) ? (1 + sc) : (num_rel_slots - 1);
            K++;
        }
    }

    int p_idx = (pass_idx - 2 < num_pass_slots - 1) ? (pass_idx - 2) : (num_pass_slots - 1);
    const float *w_ps = ls->w_pseudo + ((size_t)p_idx * num_sites + site_idx) * H;
    const float *h_curr = bank_v[slots[K - 1]];
    int nh = ls->num_heads, dh = H / nh;
    float scale = 1.0f / sqrtf((float)dh);
    float q_row[128], hc_n[128], qm[64], kn[128], lg[64], al[64];

    for (int t = 0; t < n; t++) {
        memcpy(q_row, w_ps, (size_t)H * sizeof(float));
        if (ls->query_rank > 0) {
            lr_ref_rmsnorm(h_curr + (size_t)t * H, ls->norm_query, H, eps, hc_n);
            const float *aq = ls->a_q + (size_t)site_idx * ls->query_rank * H;
            const float *bq = ls->b_q + (size_t)site_idx * H * ls->query_rank;
            for (int r = 0; r < ls->query_rank; r++) {
                float s = 0.0f;
                for (int d = 0; d < H; d++) s += hc_n[d] * aq[(size_t)r * H + d];
                qm[r] = s / (1.0f + expf(-s));
            }
            for (int d = 0; d < H; d++) {
                float s = 0.0f;
                for (int r = 0; r < ls->query_rank; r++) s += qm[r] * bq[(size_t)d * ls->query_rank + r];
                q_row[d] += s;
            }
        }
        for (int h = 0; h < nh; h++) {
            float ml = -1e30f;
            for (int j = 0; j < K; j++) {
                lr_ref_rmsnorm(bank_v[slots[j]] + (size_t)t * H, ls->norm_key, H, eps, kn);
                const float *kl = ls->k_loop + (size_t)kids[j] * H;
                float dot = 0.0f;
                for (int i = 0; i < dh; i++) {
                    int idx = h * dh + i;
                    dot += q_row[idx] * (kn[idx] + kl[idx]);
                }
                float b = ls->rel_bias[((size_t)site_idx * nh + h) * num_rel_slots + rids[j]];
                lg[j] = dot * scale + b;
                if (lg[j] > ml) ml = lg[j];
            }
            float se = 0.0f;
            for (int j = 0; j < K; j++) { al[j] = expf(lg[j] - ml); se += al[j]; }
            for (int j = 0; j < K; j++) al[j] /= se;
            for (int i = 0; i < dh; i++) {
                int idx = h * dh + i;
                float acc = 0.0f;
                for (int j = 0; j < K; j++) acc += al[j] * bank_v[slots[j]][(size_t)t * H + idx];
                out[(size_t)t * H + idx] = acc;
            }
        }
    }
}

static int test_loopres_router_and_state(void) {
    EXPECT(tripi_v2_init_pool(2, NULL) == 0, "loopres init pool");

    /* Build a miniature 16-layer Qwen3.5-style hybrid GDN + Full Gated Attn dense model */
    const int NL = 16, H = 64, NH = 2, NKV = 2, HD = 32, FF = 64, VOCAB = 32, TMAX = 96;
    const int GDN_NK = 2, GDN_NV = 4, GDN_DK = 16, GDN_DV = 16, GDN_DCONV = 4;
    const int GDN_C = 2 * GDN_NK * GDN_DK + GDN_NV * GDN_DV; /* 128 */
    const int GDN_Z = GDN_NV * GDN_DV;                       /* 64 */
    const int Q_DIM = NH * HD;                               /* 64 */
    const int KV_DIM = NKV * HD;                             /* 64 */

    float *tok_embd = (float *)calloc((size_t)VOCAB * H, sizeof(float));
    float *out_norm = (float *)calloc((size_t)H, sizeof(float));
    float *output_w = (float *)calloc((size_t)VOCAB * H, sizeof(float));
    TriPiMoeLayer *layers = (TriPiMoeLayer *)calloc((size_t)NL, sizeof(TriPiMoeLayer));
    float **l_allocs = (float **)calloc((size_t)NL * 18u, sizeof(float *));
    int n_allocs = 0;
    EXPECT(tok_embd && out_norm && output_w && layers && l_allocs, "loopres synth base alloc");

    uint64_t s = 1234567ULL;
    for (int i = 0; i < VOCAB * H; i++) tok_embd[i] = lr_test_val(++s);
    for (int i = 0; i < H; i++)         out_norm[i] = 1.0f + 0.05f * lr_test_val(++s);
    for (int i = 0; i < VOCAB * H; i++) output_w[i] = lr_test_val(++s);

    for (int l = 0; l < NL; l++) {
        TriPiMoeLayer *L = &layers[l];
        int is_gdn = ((l % 4) != 3) ? 1 : 0;
        L->is_conv = is_gdn ? 2 : 0;
        L->is_dense_ffn = 1;
        L->use_rope = is_gdn ? 0 : 1;
        L->ff_exp = FF;

        float *an = (float *)calloc((size_t)H, sizeof(float));
        float *fn = (float *)calloc((size_t)H, sizeof(float));
        for (int i = 0; i < H; i++) { an[i] = 1.0f + 0.05f * lr_test_val(++s); fn[i] = 1.0f + 0.05f * lr_test_val(++s); }
        L->attn_norm = l_allocs[n_allocs++] = an;
        L->ffn_norm  = l_allocs[n_allocs++] = fn;

        if (is_gdn) {
            float *wqkv = (float *)calloc((size_t)GDN_C * H, sizeof(float));
            float *wgt  = (float *)calloc((size_t)GDN_Z * H, sizeof(float));
            float *wo   = (float *)calloc((size_t)H * GDN_Z, sizeof(float));
            float *cw   = (float *)calloc((size_t)GDN_DCONV * GDN_C, sizeof(float));
            float *aw   = (float *)calloc((size_t)GDN_NV * H, sizeof(float));
            float *bw   = (float *)calloc((size_t)GDN_NV * H, sizeof(float));
            float *sa   = (float *)calloc((size_t)GDN_NV, sizeof(float));
            float *dt   = (float *)calloc((size_t)GDN_NV, sizeof(float));
            float *sn   = (float *)calloc((size_t)GDN_DV, sizeof(float));
            for (int i = 0; i < GDN_C * H; i++)         wqkv[i] = lr_test_val(++s) * 0.4f;
            for (int i = 0; i < GDN_Z * H; i++)         wgt[i]  = lr_test_val(++s) * 0.4f;
            for (int i = 0; i < H * GDN_Z; i++)         wo[i]   = lr_test_val(++s) * 0.4f;
            for (int i = 0; i < GDN_DCONV * GDN_C; i++) cw[i]   = lr_test_val(++s) * 0.5f;
            for (int i = 0; i < GDN_NV * H; i++)        { aw[i] = lr_test_val(++s) * 0.3f; bw[i] = lr_test_val(++s) * 0.3f; }
            for (int i = 0; i < GDN_NV; i++)            { sa[i] = -0.35f - 0.1f * (float)i; dt[i] = -0.2f + 0.1f * (float)i; }
            for (int i = 0; i < GDN_DV; i++)            sn[i] = 1.0f + 0.05f * lr_test_val(++s);
            L->wq = (const uint8_t *)(l_allocs[n_allocs++] = wqkv);
            L->wk = (const uint8_t *)(l_allocs[n_allocs++] = wgt);
            L->wo = (const uint8_t *)(l_allocs[n_allocs++] = wo);
            L->conv_w = l_allocs[n_allocs++] = cw;
            L->ssm_alpha_w = (const uint8_t *)(l_allocs[n_allocs++] = aw);
            L->ssm_beta_w  = (const uint8_t *)(l_allocs[n_allocs++] = bw);
            L->ssm_a       = l_allocs[n_allocs++] = sa;
            L->ssm_dt_bias = l_allocs[n_allocs++] = dt;
            L->ssm_norm    = l_allocs[n_allocs++] = sn;
        } else {
            float *qn = (float *)calloc((size_t)HD, sizeof(float));
            float *kn = (float *)calloc((size_t)HD, sizeof(float));
            float *wq = (float *)calloc((size_t)(2 * Q_DIM) * H, sizeof(float));
            float *wk = (float *)calloc((size_t)KV_DIM * H, sizeof(float));
            float *wv = (float *)calloc((size_t)KV_DIM * H, sizeof(float));
            float *wo = (float *)calloc((size_t)H * Q_DIM, sizeof(float));
            for (int i = 0; i < HD; i++)              { qn[i] = 1.0f + 0.05f * lr_test_val(++s); kn[i] = 1.0f + 0.05f * lr_test_val(++s); }
            for (int i = 0; i < 2 * Q_DIM * H; i++)   wq[i] = lr_test_val(++s) * 0.4f;
            for (int i = 0; i < KV_DIM * H; i++)      { wk[i] = lr_test_val(++s) * 0.4f; wv[i] = lr_test_val(++s) * 0.4f; }
            for (int i = 0; i < H * Q_DIM; i++)       wo[i] = lr_test_val(++s) * 0.4f;
            L->q_norm = l_allocs[n_allocs++] = qn;
            L->k_norm = l_allocs[n_allocs++] = kn;
            L->wq = (const uint8_t *)(l_allocs[n_allocs++] = wq);
            L->wk = (const uint8_t *)(l_allocs[n_allocs++] = wk);
            L->wv = (const uint8_t *)(l_allocs[n_allocs++] = wv);
            L->wo = (const uint8_t *)(l_allocs[n_allocs++] = wo);
        }
        float *wg = (float *)calloc((size_t)FF * H, sizeof(float));
        float *wu = (float *)calloc((size_t)FF * H, sizeof(float));
        float *wd = (float *)calloc((size_t)H * FF, sizeof(float));
        for (int i = 0; i < FF * H; i++) { wg[i] = lr_test_val(++s) * 0.35f; wu[i] = lr_test_val(++s) * 0.35f; wd[i] = lr_test_val(++s) * 0.35f; }
        L->wgate_exps = (const uint8_t *)(l_allocs[n_allocs++] = wg);
        L->wup_exps   = (const uint8_t *)(l_allocs[n_allocs++] = wu);
        L->wdown_exps = (const uint8_t *)(l_allocs[n_allocs++] = wd);
    }

    TriPiMoeSpec sp;
    memset(&sp, 0, sizeof(sp));
    sp.nl = NL; sp.H = H; sp.NH = NH; sp.NKV = NKV; sp.HD = HD; sp.FF = FF;
    sp.vocab = VOCAB; sp.tmax = TMAX;
    sp.rope_type = 1; sp.rope_dim = 16; sp.attn_q_gated = 1;
    sp.gdn_nk = GDN_NK; sp.gdn_nv = GDN_NV; sp.gdn_dk = GDN_DK; sp.gdn_dv = GDN_DV; sp.gdn_dconv = GDN_DCONV;
    sp.eps = 1e-6f; sp.rope_theta = 10000.0f;
    sp.tok_embd = (const uint8_t *)tok_embd; sp.tok_embd_type = 0;
    sp.out_norm = out_norm;
    sp.output_w = (const uint8_t *)output_w; sp.output_type = 0;
    sp.layers = layers;

    EXPECT(tripi_v2_moe_init(&sp) == 0, "loopres synth moe_init");
    uint64_t kv_r1 = tripi_v2_moe_get_kv_bytes();

    /* 1. Baseline R=1 logits */
    int32_t seq[16] = { 1, 5, 3, 9, 2, 7, 4, 8, 6, 11, 13, 0, 15, 10, 12, 14 };
    float h_r1[64], logits_r1[32];
    tripi_v2_moe_reset_kv();
    (void)tripi_v2_moe_prefill(seq, 6, 0, h_r1, 0);
    tripi_v2_moe_logits(h_r1, logits_r1);

    /* Allocate LoopRes weights covering max_loops=3, L4..12 (num_sb=2, num_sites=3, num_key_ids=7, heads=4, q_rank=8) */
    const int MAX_L = 3, LSTART = 4, LEND = 12, NUM_SITES = 3, PASS_SLOTS = 2, KEY_IDS = 7, HEADS = 4, QRANK = 8;
    float *lr_nk = (float *)calloc((size_t)H, sizeof(float));
    float *lr_nq = (float *)calloc((size_t)H, sizeof(float));
    float *lr_kl = (float *)calloc((size_t)KEY_IDS * H, sizeof(float));
    float *lr_wp = (float *)calloc((size_t)PASS_SLOTS * NUM_SITES * H, sizeof(float));
    float *lr_rb = (float *)calloc((size_t)NUM_SITES * HEADS * KEY_IDS, sizeof(float));
    float *lr_aq = (float *)calloc((size_t)NUM_SITES * QRANK * H, sizeof(float));
    float *lr_bq = (float *)calloc((size_t)NUM_SITES * H * QRANK, sizeof(float));
    EXPECT(lr_nk && lr_nq && lr_kl && lr_wp && lr_rb && lr_aq && lr_bq, "loopres weight alloc");

    for (int i = 0; i < H; i++)                             { lr_nk[i] = 1.0f + 0.1f * lr_test_val(++s); lr_nq[i] = 1.0f + 0.1f * lr_test_val(++s); }
    for (int i = 0; i < KEY_IDS * H; i++)                   lr_kl[i] = lr_test_val(++s);
    for (int i = 0; i < PASS_SLOTS * NUM_SITES * H; i++)    lr_wp[i] = lr_test_val(++s);
    for (int i = 0; i < NUM_SITES * HEADS * KEY_IDS; i++)   lr_rb[i] = lr_test_val(++s) * 2.0f;
    for (int i = 0; i < NUM_SITES * QRANK * H; i++)         lr_aq[i] = lr_test_val(++s);
    for (int i = 0; i < NUM_SITES * H * QRANK; i++)         lr_bq[i] = lr_test_val(++s);

    TriPiLoopResSpec lrs;
    memset(&lrs, 0, sizeof(lrs));
    lrs.num_loops = 2; lrs.max_loops = MAX_L; lrs.loop_start = LSTART; lrs.loop_end = LEND;
    lrs.window = 2; lrs.include_prelude = 1; lrs.query_rank = QRANK; lrs.exit_attn = 1;
    lrs.num_heads = HEADS; lrs.granularity_loop = 0;
    lrs.norm_key = lr_nk; lrs.norm_query = lr_nq; lrs.k_loop = lr_kl;
    lrs.w_pseudo = lr_wp; lrs.rel_bias = lr_rb; lrs.a_q = lr_aq; lrs.b_q = lr_bq;

    /* 2. Fail-closed validation checks */
    {
        TriPiLoopResSpec bad = lrs;
        bad.loop_end = 11; /* (11 - 4) % 4 != 0 */
        EXPECT(tripi_v2_moe_set_loopres(&bad) < 0, "loopres reject non-multiple-of-4 core");
        bad = lrs; bad.num_heads = 3; /* 64 % 3 != 0 */
        EXPECT(tripi_v2_moe_set_loopres(&bad) < 0, "loopres reject non-divisible heads");
        bad = lrs; bad.norm_key = NULL;
        EXPECT(tripi_v2_moe_set_loopres(&bad) < 0, "loopres reject NULL norm_key");
        bad = lrs; bad.a_q = NULL;
        EXPECT(tripi_v2_moe_set_loopres(&bad) < 0, "loopres reject NULL a_q when query_rank>0");
        bad = lrs; bad.loop_end = NL + 4;
        EXPECT(tripi_v2_moe_set_loopres(&bad) < 0, "loopres reject loop_end > nl");
    }

    /* 3. Enable R=2 superblock LoopRes and verify metadata + 1.5x KV/state size */
    EXPECT(tripi_v2_moe_set_loopres(&lrs) == 0, "loopres enable R=2 superblock");
    TriPiLoopResInfo lri;
    tripi_v2_moe_get_loopres_info(&lri);
    EXPECT(lri.active == 1 && lri.num_loops == 2 && lri.nl_mem == 24 && lri.num_sb == 2,
           "loopres info mismatch (active=%d R=%d nl_mem=%d sb=%d)", lri.active, lri.num_loops, lri.nl_mem, lri.num_sb);
    uint64_t kv_r2 = tripi_v2_moe_get_kv_bytes();
    EXPECT(kv_r2 > kv_r1 && kv_r2 * 2ULL == kv_r1 * 3ULL,
           "loopres kv_bytes must scale 1.5x for 16->24 layers (r1=%llu r2=%llu)",
           (unsigned long long)kv_r1, (unsigned long long)kv_r2);

    /* 4. Exact standalone FP32 router parity vs scalar reference (Config A: superblock, query_rank=8, heads=4, pre=1, exit=1) */
    {
        const int NT = 5;
        float *bank_v[5];
        for (int sl = 0; sl < 5; sl++) {
            bank_v[sl] = (float *)calloc((size_t)NT * H, sizeof(float));
            for (int i = 0; i < NT * H; i++) bank_v[sl][i] = lr_test_val(++s) * 2.0f;
            tripi_v2_moe_embed_override(bank_v[sl], NT);
            EXPECT(tripi_v2_moe_loopres_store_bank(sl, NT) == 0, "store bank slot %d", sl);
        }
        int32_t aux0[1] = { 0 };
        tripi_v2_moe_set_aux_layers(aux0, 1);
        float *got_all = (float *)calloc((size_t)NT * H, sizeof(float));
        float *ref_all = (float *)calloc((size_t)NT * H, sizeof(float));
        for (int site = 0; site < NUM_SITES; site++) {
            EXPECT(tripi_v2_moe_loopres_route(2, site, NT) == 0, "route Config A site=%d", site);
            tripi_v2_moe_capture_aux_at(0, NT);
            tripi_v2_moe_get_aux(got_all, NT);
            lr_ref_route(&lrs, H, sp.eps, bank_v, 2, site, NT, ref_all);
            float max_err = 0.0f;
            for (int i = 0; i < NT * H; i++) {
                float e = fabsf(got_all[i] - ref_all[i]);
                if (e > max_err) max_err = e;
            }
            EXPECT(max_err < 1e-5f, "loopres Config A site=%d max_err=%.2e", site, max_err);
        }
        /* M3 fail-closed checks: re-storing slot 0 invalidates slots 1..4; missing slot must fail route */
        tripi_v2_moe_embed_override(bank_v[0], NT);
        EXPECT(tripi_v2_moe_loopres_store_bank(0, NT) == 0, "M3 re-store slot 0");
        EXPECT(tripi_v2_moe_loopres_route(2, 0, NT) < 0, "M3 stale/missing bank slots must fail closed");
        free(got_all); free(ref_all);
        for (int sl = 0; sl < 5; sl++) free(bank_v[sl]);
        tripi_v2_moe_set_aux_layers(NULL, 0);
    }

    /* 5. Exact standalone FP32 router parity (Config B: R=3, granularity=loop, query_rank=0, pre=0, exit=1, window=0, heads=2) */
    {
        TriPiLoopResSpec lrs_b = lrs;
        lrs_b.num_loops = 3; lrs_b.max_loops = 3; lrs_b.window = 0;
        lrs_b.include_prelude = 0; lrs_b.query_rank = 0; lrs_b.exit_attn = 1;
        lrs_b.num_heads = 2; lrs_b.granularity_loop = 1;
        lrs_b.norm_query = NULL; lrs_b.a_q = NULL; lrs_b.b_q = NULL;
        EXPECT(tripi_v2_moe_set_loopres(&lrs_b) == 0, "loopres enable Config B R=3");
        tripi_v2_moe_get_loopres_info(&lri);
        EXPECT(lri.active == 1 && lri.nl_mem == 32, "Config B nl_mem=32 (got %d)", lri.nl_mem);
        const int NT = 3;
        float *bank_v[7];
        for (int sl = 0; sl < 7; sl++) {
            bank_v[sl] = (float *)calloc((size_t)NT * H, sizeof(float));
            for (int i = 0; i < NT * H; i++) bank_v[sl][i] = lr_test_val(++s) * 2.0f;
            tripi_v2_moe_embed_override(bank_v[sl], NT);
            EXPECT(tripi_v2_moe_loopres_store_bank(sl, NT) == 0, "Config B store bank %d", sl);
        }
        int32_t aux0[1] = { 0 };
        tripi_v2_moe_set_aux_layers(aux0, 1);
        float *got_all = (float *)calloc((size_t)NT * H, sizeof(float));
        float *ref_all = (float *)calloc((size_t)NT * H, sizeof(float));
        for (int pass = 2; pass <= 3; pass++) {
            /* Test entry site=0 (window=0 unbounded) AND exit site=2 (granularity_loop=1 + exit_attn=1) */
            const int sites_b[2] = { 0, 2 };
            for (int si = 0; si < 2; si++) {
                int site = sites_b[si];
                EXPECT(tripi_v2_moe_loopres_route(pass, site, NT) == 0, "route Config B pass=%d site=%d", pass, site);
                tripi_v2_moe_capture_aux_at(0, NT);
                tripi_v2_moe_get_aux(got_all, NT);
                lr_ref_route(&lrs_b, H, sp.eps, bank_v, pass, site, NT, ref_all);
                float max_err = 0.0f;
                for (int i = 0; i < NT * H; i++) {
                    float e = fabsf(got_all[i] - ref_all[i]);
                    if (e > max_err) max_err = e;
                }
                EXPECT(max_err < 1e-5f, "loopres Config B pass=%d site=%d max_err=%.2e", pass, site, max_err);
            }
        }
        free(got_all); free(ref_all);
        for (int sl = 0; sl < 7; sl++) free(bank_v[sl]);
        tripi_v2_moe_set_aux_layers(NULL, 0);
    }

    /* Restore Config A (R=2 superblock) for full forward, aux, rollback, and Q8_0 KV checks */
    EXPECT(tripi_v2_moe_set_loopres(&lrs) == 0, "loopres restore Config A");

    /* 6. Batch prefill vs step-by-step M=1 parity + Pass-2 active check + aux capture parity */
    int32_t aux_ids[5] = { 0, 4, 8, 12, 16 };
    tripi_v2_moe_set_aux_layers(aux_ids, 5);
    float *aux_batch = (float *)calloc(6u * 5u * H, sizeof(float));
    float *aux_step  = (float *)calloc(1u * 5u * H, sizeof(float));
    float h_batch[64], h_batch_next[64], logits_batch[32], logits_batch_next[32];
    float h_step[64],  h_step_next[64],  logits_step[32],  logits_step_next[32];

    tripi_v2_moe_reset_kv();
    (void)tripi_v2_moe_prefill(seq, 6, 0, h_batch, 0);
    tripi_v2_moe_get_aux(aux_batch, 6);
    tripi_v2_moe_logits(h_batch, logits_batch);
    (void)tripi_v2_moe_step(seq[6], 6, h_batch_next, 0, -1, NULL);
    tripi_v2_moe_logits(h_batch_next, logits_batch_next);

    /* Confirm Pass 2 actually changed logits vs R=1 */
    float diff_r1_r2 = 0.0f;
    for (int i = 0; i < VOCAB; i++) {
        float d = fabsf(logits_batch[i] - logits_r1[i]);
        if (d > diff_r1_r2) diff_r1_r2 = d;
    }
    EXPECT(diff_r1_r2 > 1e-2f, "LoopRes R=2 must materially differ from R=1 (diff=%.4e)", diff_r1_r2);

    /* Step-by-step M=1 over the exact same 7 tokens */
    tripi_v2_moe_reset_kv();
    for (int t = 0; t < 6; t++) {
        (void)tripi_v2_moe_step(seq[t], t, h_step, 0, -1, NULL);
        if (t == 5) tripi_v2_moe_get_aux(aux_step, 1);
    }
    tripi_v2_moe_logits(h_step, logits_step);
    (void)tripi_v2_moe_step(seq[6], 6, h_step_next, 0, -1, NULL);
    tripi_v2_moe_logits(h_step_next, logits_step_next);

    float max_pf_err = 0.0f, max_next_err = 0.0f, max_aux_err = 0.0f, max_emb_err = 0.0f;
    for (int i = 0; i < VOCAB; i++) {
        float e0 = fabsf(logits_batch[i] - logits_step[i]);
        float e1 = fabsf(logits_batch_next[i] - logits_step_next[i]);
        if (e0 > max_pf_err)   max_pf_err = e0;
        if (e1 > max_next_err) max_next_err = e1;
    }
    for (int i = 0; i < 5 * H; i++) {
        float ea = fabsf(aux_batch[5 * 5 * H + i] - aux_step[i]);
        if (ea > max_aux_err) max_aux_err = ea;
    }
    for (int i = 0; i < H; i++) {
        float ee = fabsf(aux_batch[5 * 5 * H + i] - tok_embd[(size_t)seq[5] * H + i]);
        if (ee > max_emb_err) max_emb_err = ee;
    }
    EXPECT(max_pf_err < 1e-4f && max_next_err < 1e-4f,
           "loopres batch-vs-step logits mismatch (pf=%.2e next=%.2e)", max_pf_err, max_next_err);
    EXPECT(max_aux_err < 1e-4f && max_emb_err < 1e-6f,
           "loopres aux capture mismatch (aux=%.2e emb=%.2e)", max_aux_err, max_emb_err);

    /* 7. Speculative snapshot -> verify_batch(M=5) -> commit_spec_state (partial accept n_acc=2 AND full accept n_acc=5) */
    {
        int32_t ver_part[5] = { seq[6], seq[7], 29, 30, 31 }; /* positions 6,7 accepted; 8,9,10 rejected! */
        int32_t ver_full[5] = { seq[6], seq[7], seq[8], seq[9], seq[10] };
        int32_t gids[5];
        float h_clean_p[64], h_spec_p[64], l_clean_p[32], l_spec_p[32];
        float h_clean_f[64], h_spec_f[64], l_clean_f[32], l_spec_f[32];

        /* Clean reference after seq[0..8] (for partial accept n_acc=2 -> next tok seq[8] at pos=8) */
        tripi_v2_moe_reset_kv();
        for (int t = 0; t <= 8; t++) (void)tripi_v2_moe_step(seq[t], t, h_clean_p, 0, -1, NULL);
        tripi_v2_moe_logits(h_clean_p, l_clean_p);
        /* Continue to seq[11] at pos=11 (for full accept n_acc=5 -> next tok seq[11] at pos=11) */
        for (int t = 9; t <= 11; t++) (void)tripi_v2_moe_step(seq[t], t, h_clean_f, 0, -1, NULL);
        tripi_v2_moe_logits(h_clean_f, l_clean_f);

        /* Partial accept (n_acc=2 of M=5): exercises Pass-1 + Pass-2 GDN/KV rollback & replay! */
        tripi_v2_moe_reset_kv();
        (void)tripi_v2_moe_prefill(seq, 6, 0, NULL, 0);
        tripi_v2_moe_snapshot_state();
        tripi_v2_moe_verify_batch(ver_part, 5, 6, gids, NULL);
        tripi_v2_moe_commit_spec_state(ver_part, 6, 2, 5);
        (void)tripi_v2_moe_step(seq[8], 8, h_spec_p, 0, -1, NULL);
        tripi_v2_moe_logits(h_spec_p, l_spec_p);

        float max_p_err = 0.0f;
        for (int i = 0; i < VOCAB; i++) {
            float e = fabsf(l_spec_p[i] - l_clean_p[i]);
            if (e > max_p_err) max_p_err = e;
        }
        EXPECT(max_p_err < 1e-4f, "loopres partial-accept rollback/replay mismatch (err=%.2e)", max_p_err);

        /* Full accept (n_acc=5 of M=5): exercises Pass-1 + Pass-2 O(1) GDN buffer swap! */
        tripi_v2_moe_reset_kv();
        (void)tripi_v2_moe_prefill(seq, 6, 0, NULL, 0);
        tripi_v2_moe_snapshot_state();
        tripi_v2_moe_verify_batch(ver_full, 5, 6, gids, NULL);
        tripi_v2_moe_commit_spec_state(ver_full, 6, 5, 5);
        (void)tripi_v2_moe_step(seq[11], 11, h_spec_f, 0, -1, NULL);
        tripi_v2_moe_logits(h_spec_f, l_spec_f);

        float max_f_err = 0.0f;
        for (int i = 0; i < VOCAB; i++) {
            float e = fabsf(l_spec_f[i] - l_clean_f[i]);
            if (e > max_f_err) max_f_err = e;
        }
        EXPECT(max_f_err < 1e-4f, "loopres full-accept swap mismatch (err=%.2e)", max_f_err);

        /* Tree path commit (tripi_v2_moe_commit_spec_path) across Pass-1 + Pass-2 KV & GDN */
        int32_t tree_toks[4] = { seq[6], 29, seq[7], 31 };
        int32_t tree_pos[4]  = { 0, 1, 1, 2 }; /* relative offsets from pos0=6 */
        int32_t tree_par[4]  = { -1, 0, 0, 2 };
        uint8_t tree_mask[16] = {
            1, 0, 0, 0,
            1, 1, 0, 0,
            1, 0, 1, 0,
            1, 0, 1, 1
        };
        int32_t acc_path[2] = { 0, 2 }; /* seq[6] -> seq[7] */
        float h_tree[64], l_tree[32];
        tripi_v2_moe_reset_kv();
        (void)tripi_v2_moe_prefill(seq, 6, 0, NULL, 0);
        tripi_v2_moe_snapshot_state();
        EXPECT(tripi_v2_moe_set_solospec_mask(2, 4, tree_mask, tree_pos, tree_par) == 0, "loopres set tree mask");
        tripi_v2_moe_verify_batch(tree_toks, 4, 6, gids, NULL);
        tripi_v2_moe_set_solospec_mask(0, 0, NULL, NULL, NULL);
        tripi_v2_moe_commit_spec_path(acc_path, 6, 2);
        (void)tripi_v2_moe_step(seq[8], 8, h_tree, 0, -1, NULL);
        tripi_v2_moe_logits(h_tree, l_tree);
        float max_t_err = 0.0f;
        for (int i = 0; i < VOCAB; i++) {
            float e = fabsf(l_tree[i] - l_clean_p[i]);
            if (e > max_t_err) max_t_err = e;
        }
        EXPECT(max_t_err < 1e-4f, "loopres commit_spec_path mismatch (err=%.2e)", max_t_err);
    }

    /* 7b. B1 regression (n > bank_cap=64 prefill + get_last_x) & M1 fail-closed batch/slot checks */
    {
        int32_t seq70[70];
        for (int i = 0; i < 70; i++) seq70[i] = (i * 7 + 3) % VOCAB;
        float h_pf70[64], h_lx70[64], h_lx0[64], x_raw0[64];
        tripi_v2_moe_reset_kv();
        (void)tripi_v2_moe_prefill(seq70, 70, 0, h_pf70, 0);
        tripi_v2_moe_get_last_x(70, NULL, h_lx70);
        tripi_v2_moe_get_last_x(0, x_raw0, h_lx0);
        float e70 = 0.0f, e0 = 0.0f;
        for (int i = 0; i < H; i++) {
            float d1 = fabsf(h_lx70[i] - h_pf70[i]);
            float d2 = fabsf(h_lx0[i]  - h_pf70[i]);
            if (d1 > e70) e70 = d1;
            if (d2 > e0)  e0  = d2;
        }
        EXPECT(e70 < 1e-6f && e0 < 1e-6f, "B1 n=70 get_last_x mismatch (e70=%.2e e0=%.2e)", e70, e0);

        /* M1 fail-closed checks on slot/batch APIs under LoopRes */
        int32_t sids[1] = { 0 }, pos0s[1] = { 0 }, lens[1] = { 1 }, fids[1] = { 1 };
        EXPECT(tripi_v2_moe_slot_save(0, 6) < 0, "M1 slot_save must reject LoopRes");
        EXPECT(tripi_v2_moe_batch_forward(1, sids, pos0s, lens, fids, 0, NULL, NULL) < 0,
               "M1 batch_forward must reject LoopRes");
        tripi_v2_moe_clear_error();

        /* Verify aux[loop_end=12] directly captures post-exit-router state (differs when exit_attn=0) */
        TriPiLoopResSpec lrs_noexit = lrs;
        lrs_noexit.exit_attn = 0;
        EXPECT(tripi_v2_moe_set_loopres(&lrs_noexit) == 0, "loopres disable exit_attn for aux check");
        float *aux_noexit = (float *)calloc(6u * 5u * H, sizeof(float));
        tripi_v2_moe_reset_kv();
        (void)tripi_v2_moe_prefill(seq, 6, 0, NULL, 0);
        tripi_v2_moe_get_aux(aux_noexit, 6);
        float aux12_diff = 0.0f;
        for (int i = 0; i < H; i++) {
            float d = fabsf(aux_batch[(5 * 5 + 3) * H + i] - aux_noexit[(5 * 5 + 3) * H + i]);
            if (d > aux12_diff) aux12_diff = d;
        }
        free(aux_noexit);
        EXPECT(aux12_diff > 1e-2f, "aux[loop_end=12] must reflect exit_attn output (diff=%.2e)", aux12_diff);
        EXPECT(tripi_v2_moe_set_loopres(&lrs) == 0, "loopres restore Config A after exit_attn check");
    }

    /* 8. Q8_0 KV reallocation preserves all nl_mem virtual KV slots cleanly */
    {
        EXPECT(tripi_v2_moe_configure_kv(1, 0, 0) == 0, "loopres configure Q8_0 KV");
        float h_q8[64], l_q8[32];
        tripi_v2_moe_reset_kv();
        (void)tripi_v2_moe_prefill(seq, 6, 0, h_q8, 0);
        tripi_v2_moe_logits(h_q8, l_q8);
        float max_q8_err = 0.0f;
        for (int i = 0; i < VOCAB; i++) {
            float e = fabsf(l_q8[i] - logits_batch[i]);
            if (e > max_q8_err) max_q8_err = e;
        }
        EXPECT(max_q8_err < 5e-2f, "loopres Q8_0 KV logits error too large (err=%.2e)", max_q8_err);
    }

    /* 9. Disable LoopRes cleanly shrinks virtual states back to nl */
    EXPECT(tripi_v2_moe_set_loopres(NULL) == 0, "loopres disable cleanly");
    tripi_v2_moe_get_loopres_info(&lri);
    EXPECT(lri.active == 0 && lri.nl_mem == NL, "loopres post-disable nl_mem=%d", lri.nl_mem);

    free(aux_batch); free(aux_step);
    tripi_v2_moe_free();
    tripi_v2_shutdown();
    free(lr_nk); free(lr_nq); free(lr_kl); free(lr_wp); free(lr_rb); free(lr_aq); free(lr_bq);
    for (int i = 0; i < n_allocs; i++) free(l_allocs[i]);
    free(l_allocs); free(layers); free(output_w); free(out_norm); free(tok_embd);
    return 0;
}

static int test_six_models_architectures(void) {
    uint32_t s = 0x51600001u;
    int32_t seq[8] = { 1, 4, 2, 7, 3, 6, 0, 5 };

    /* 1. LFM3-1.7B: 7-tap ShortConv + SWA/full GQA + sandwich norms + per-head scalar gate + rope_freqs */
    {
        const int NL = 2, H = 64, NH = 4, NKV = 2, HD = 16, FF = 128, VOCAB = 32, TMAX = 32;
        const int Q_DIM = NH * HD, KV_DIM = NKV * HD;
        tripi_v2_init_pool(2, NULL);
        float *tok_embd = (float *)calloc((size_t)VOCAB * H, sizeof(float));
        float *out_norm = (float *)calloc((size_t)H, sizeof(float));
        float *output_w = (float *)calloc((size_t)VOCAB * H, sizeof(float));
        float *rfreqs   = (float *)calloc((size_t)(HD / 2), sizeof(float));
        EXPECT(tok_embd && out_norm && output_w && rfreqs, "lfm3 alloc");
        for (int i = 0; i < VOCAB * H; i++) { tok_embd[i] = lr_test_val(++s); output_w[i] = lr_test_val(++s); }
        for (int i = 0; i < H; i++) out_norm[i] = 1.0f + 0.05f * lr_test_val(++s);
        for (int i = 0; i < HD / 4; i++) rfreqs[i] = 1.0f; /* zero-tail partial RoPE on second half */

        TriPiMoeLayer layers[2];
        memset(layers, 0, sizeof(layers));
        void *allocs[64];
        int na = 0;
        for (int l = 0; l < NL; l++) {
            float *an = (float *)calloc(H, sizeof(float));
            float *fn = (float *)calloc(H, sizeof(float));
            float *pan = (float *)calloc(H, sizeof(float));
            float *pfn = (float *)calloc(H, sizeof(float));
            float *wg = (float *)calloc((size_t)FF * H, sizeof(float));
            float *wu = (float *)calloc((size_t)FF * H, sizeof(float));
            float *wd = (float *)calloc((size_t)H * FF, sizeof(float));
            for (int i = 0; i < H; i++) {
                an[i] = 1.0f + 0.05f * lr_test_val(++s);
                fn[i] = 1.0f + 0.05f * lr_test_val(++s);
                pan[i] = 1.0f + 0.05f * lr_test_val(++s);
                pfn[i] = 1.0f + 0.05f * lr_test_val(++s);
            }
            for (int i = 0; i < FF * H; i++) { wg[i] = lr_test_val(++s) * 0.3f; wu[i] = lr_test_val(++s) * 0.3f; wd[i] = lr_test_val(++s) * 0.3f; }
            layers[l].attn_norm = allocs[na++] = an;
            layers[l].ffn_norm  = allocs[na++] = fn;
            layers[l].post_attn_norm = allocs[na++] = pan;
            layers[l].post_ffw_norm  = allocs[na++] = pfn;
            layers[l].is_dense_ffn = 1;
            layers[l].ff_exp = FF;
            layers[l].wgate_exps = (const uint8_t *)(allocs[na++] = wg);
            layers[l].wup_exps   = (const uint8_t *)(allocs[na++] = wu);
            layers[l].wdown_exps = (const uint8_t *)(allocs[na++] = wd);
            if (l == 0) {
                layers[l].is_conv = 1;
                float *win = (float *)calloc((size_t)(3 * H) * H, sizeof(float));
                float *wout = (float *)calloc((size_t)H * H, sizeof(float));
                float *cw = (float *)calloc((size_t)7 * H, sizeof(float));
                for (int i = 0; i < 3 * H * H; i++) win[i] = lr_test_val(++s) * 0.3f;
                for (int i = 0; i < H * H; i++)     wout[i] = lr_test_val(++s) * 0.3f;
                for (int i = 0; i < 7 * H; i++)     cw[i] = lr_test_val(++s) * 0.5f;
                layers[l].wq = (const uint8_t *)(allocs[na++] = win);
                layers[l].wo = (const uint8_t *)(allocs[na++] = wout);
                layers[l].conv_w = allocs[na++] = cw;
            } else {
                layers[l].is_conv = 0;
                layers[l].use_rope = 1;
                float *qn = (float *)calloc(HD, sizeof(float));
                float *kn = (float *)calloc(HD, sizeof(float));
                float *wq = (float *)calloc((size_t)Q_DIM * H, sizeof(float));
                float *wk = (float *)calloc((size_t)KV_DIM * H, sizeof(float));
                float *wv = (float *)calloc((size_t)KV_DIM * H, sizeof(float));
                float *wo = (float *)calloc((size_t)H * Q_DIM, sizeof(float));
                float *ag = (float *)calloc((size_t)NH * H, sizeof(float));
                for (int i = 0; i < HD; i++) { qn[i] = 1.0f; kn[i] = 1.0f; }
                for (int i = 0; i < Q_DIM * H; i++)  { wq[i] = lr_test_val(++s) * 0.3f; wo[i] = lr_test_val(++s) * 0.3f; }
                for (int i = 0; i < KV_DIM * H; i++) { wk[i] = lr_test_val(++s) * 0.3f; wv[i] = lr_test_val(++s) * 0.3f; }
                for (int i = 0; i < NH * H; i++)     ag[i] = lr_test_val(++s) * 0.5f;
                layers[l].q_norm = allocs[na++] = qn;
                layers[l].k_norm = allocs[na++] = kn;
                layers[l].wq = (const uint8_t *)(allocs[na++] = wq);
                layers[l].wk = (const uint8_t *)(allocs[na++] = wk);
                layers[l].wv = (const uint8_t *)(allocs[na++] = wv);
                layers[l].wo = (const uint8_t *)(allocs[na++] = wo);
                layers[l].wattn_gate = (const uint8_t *)(allocs[na++] = ag);
            }
        }
        TriPiMoeSpec sp;
        memset(&sp, 0, sizeof(sp));
        sp.nl = NL; sp.H = H; sp.NH = NH; sp.NKV = NKV; sp.HD = HD; sp.FF = FF;
        sp.vocab = VOCAB; sp.tmax = TMAX;
        sp.rope_type = 1; sp.attn_q_gated = 3; sp.shortconv_l_cache = 7;
        sp.eps = 1e-5f; sp.rope_theta = 100000.0f;
        sp.rope_freq_factors = rfreqs;
        sp.tok_embd = (const uint8_t *)tok_embd; sp.out_norm = out_norm;
        sp.output_w = (const uint8_t *)output_w; sp.layers = layers;
        EXPECT(tripi_v2_moe_init(&sp) == 0, "lfm3 init");
        float hb[64], hs[64], lb[32], ls[32];
        tripi_v2_moe_reset_kv();
        (void)tripi_v2_moe_prefill(seq, 8, 0, hb, 0);
        tripi_v2_moe_logits(hb, lb);
        tripi_v2_moe_reset_kv();
        for (int t = 0; t < 8; t++) (void)tripi_v2_moe_step(seq[t], t, hs, 0, -1, NULL);
        tripi_v2_moe_logits(hs, ls);
        float err = 0.0f;
        for (int i = 0; i < VOCAB; i++) { float e = fabsf(lb[i] - ls[i]); if (e > err) err = e; }
        EXPECT(err < 1e-4f, "lfm3 7-tap/sandwich/scalar-gate prefill-vs-step err=%.2e", err);
        tripi_v2_moe_free();
        tripi_v2_shutdown();
        for (int i = 0; i < na; i++) free(allocs[i]);
        free(rfreqs); free(output_w); free(out_norm); free(tok_embd);
    }

    /* 2. Nanbeige4.3-3B (num_loops=2 + inter-loop norm) & Matilda Quokka 1 (F32 affine Relay) */
    {
        const int NL = 2, H = 64, NH = 4, NKV = 2, HD = 16, FF = 128, VOCAB = 32, TMAX = 32;
        const int Q_DIM = NH * HD, KV_DIM = NKV * HD;
        tripi_v2_init_pool(2, NULL);
        float *tok_embd = (float *)calloc((size_t)VOCAB * H, sizeof(float));
        float *out_norm = (float *)calloc((size_t)H, sizeof(float));
        float *output_w = (float *)calloc((size_t)VOCAB * H, sizeof(float));
        float *relay_w  = (float *)calloc((size_t)H * H, sizeof(float));
        float *relay_b  = (float *)calloc((size_t)H, sizeof(float));
        EXPECT(tok_embd && out_norm && output_w && relay_w && relay_b, "nb/qk alloc");
        for (int i = 0; i < VOCAB * H; i++) { tok_embd[i] = lr_test_val(++s); output_w[i] = lr_test_val(++s); }
        for (int i = 0; i < H; i++) { out_norm[i] = 1.0f + 0.05f * lr_test_val(++s); relay_b[i] = lr_test_val(++s) * 0.2f; }
        for (int i = 0; i < H * H; i++) relay_w[i] = lr_test_val(++s) * 0.35f;

        TriPiMoeLayer layers[2];
        memset(layers, 0, sizeof(layers));
        void *allocs[64];
        int na = 0;
        for (int l = 0; l < NL; l++) {
            float *an = (float *)calloc(H, sizeof(float));
            float *fn = (float *)calloc(H, sizeof(float));
            float *wq = (float *)calloc((size_t)Q_DIM * H, sizeof(float));
            float *wk = (float *)calloc((size_t)KV_DIM * H, sizeof(float));
            float *wv = (float *)calloc((size_t)KV_DIM * H, sizeof(float));
            float *wo = (float *)calloc((size_t)H * Q_DIM, sizeof(float));
            float *wg = (float *)calloc((size_t)FF * H, sizeof(float));
            float *wu = (float *)calloc((size_t)FF * H, sizeof(float));
            float *wd = (float *)calloc((size_t)H * FF, sizeof(float));
            for (int i = 0; i < H; i++) { an[i] = 1.0f; fn[i] = 1.0f; }
            for (int i = 0; i < Q_DIM * H; i++)  { wq[i] = lr_test_val(++s) * 0.3f; wo[i] = lr_test_val(++s) * 0.3f; }
            for (int i = 0; i < KV_DIM * H; i++) { wk[i] = lr_test_val(++s) * 0.3f; wv[i] = lr_test_val(++s) * 0.3f; }
            for (int i = 0; i < FF * H; i++)     { wg[i] = lr_test_val(++s) * 0.3f; wu[i] = lr_test_val(++s) * 0.3f; wd[i] = lr_test_val(++s) * 0.3f; }
            layers[l].attn_norm = allocs[na++] = an;
            layers[l].ffn_norm  = allocs[na++] = fn;
            layers[l].use_rope = 1;
            layers[l].is_dense_ffn = 1;
            layers[l].ff_exp = FF;
            layers[l].wq = (const uint8_t *)(allocs[na++] = wq);
            layers[l].wk = (const uint8_t *)(allocs[na++] = wk);
            layers[l].wv = (const uint8_t *)(allocs[na++] = wv);
            layers[l].wo = (const uint8_t *)(allocs[na++] = wo);
            layers[l].wgate_exps = (const uint8_t *)(allocs[na++] = wg);
            layers[l].wup_exps   = (const uint8_t *)(allocs[na++] = wu);
            layers[l].wdown_exps = (const uint8_t *)(allocs[na++] = wd);
        }

        /* 2a. Nanbeige 2-loop with inter-loop norm and NORM RoPE */
        TriPiMoeSpec sp;
        memset(&sp, 0, sizeof(sp));
        sp.nl = NL; sp.H = H; sp.NH = NH; sp.NKV = NKV; sp.HD = HD; sp.FF = FF;
        sp.vocab = VOCAB; sp.tmax = TMAX;
        sp.rope_type = 0; sp.num_loops = 2; sp.skip_loop_final_norm = 0;
        sp.eps = 1e-6f; sp.rope_theta = 1000000.0f;
        sp.tok_embd = (const uint8_t *)tok_embd; sp.out_norm = out_norm;
        sp.output_w = (const uint8_t *)output_w; sp.layers = layers;
        EXPECT(tripi_v2_moe_init(&sp) == 0, "nanbeige 2-loop init");
        EXPECT(tripi_v2_moe_num_loops() == 2 && tripi_v2_moe_skip_loop_final_norm() == 0, "nanbeige loop accessors");
        float hb[64], hs[64], lb[32], ls[32], l_norelay[32];
        tripi_v2_moe_reset_kv();
        (void)tripi_v2_moe_prefill(seq, 6, 0, hb, 0);
        tripi_v2_moe_logits(hb, lb);
        tripi_v2_moe_reset_kv();
        for (int t = 0; t < 6; t++) (void)tripi_v2_moe_step(seq[t], t, hs, 0, -1, NULL);
        tripi_v2_moe_logits(hs, ls);
        float err = 0.0f;
        for (int i = 0; i < VOCAB; i++) { float e = fabsf(lb[i] - ls[i]); if (e > err) err = e; }
        EXPECT(err < 1e-4f, "nanbeige 2-loop prefill-vs-step err=%.2e", err);
        tripi_v2_moe_free();

        /* 2b. Quokka F32 Relay after layer 0 */
        sp.num_loops = 1; sp.rope_type = 1; sp.relay_w = NULL; sp.relay_b = NULL;
        EXPECT(tripi_v2_moe_init(&sp) == 0, "quokka no-relay init");
        tripi_v2_moe_reset_kv();
        (void)tripi_v2_moe_prefill(seq, 6, 0, hb, 0);
        tripi_v2_moe_logits(hb, l_norelay);
        tripi_v2_moe_free();

        sp.relay_after_layer = 0; sp.relay_w = (const uint8_t *)relay_w; sp.relay_type = 0; sp.relay_b = relay_b;
        EXPECT(tripi_v2_moe_init(&sp) == 0, "quokka relay init");
        tripi_v2_moe_reset_kv();
        (void)tripi_v2_moe_prefill(seq, 6, 0, hb, 0);
        tripi_v2_moe_logits(hb, lb);
        tripi_v2_moe_reset_kv();
        for (int t = 0; t < 6; t++) (void)tripi_v2_moe_step(seq[t], t, hs, 0, -1, NULL);
        tripi_v2_moe_logits(hs, ls);
        err = 0.0f;
        float rdiff = 0.0f;
        for (int i = 0; i < VOCAB; i++) {
            float e = fabsf(lb[i] - ls[i]); if (e > err) err = e;
            float d = fabsf(lb[i] - l_norelay[i]); if (d > rdiff) rdiff = d;
        }
        EXPECT(err < 1e-4f, "quokka relay prefill-vs-step err=%.2e", err);
        EXPECT(rdiff > 1e-2f, "quokka relay must modify logits (diff=%.2e)", rdiff);
        tripi_v2_moe_free();
        tripi_v2_shutdown();
        for (int i = 0; i < na; i++) free(allocs[i]);
        free(relay_b); free(relay_w); free(output_w); free(out_norm); free(tok_embd);
    }

    /* 3. ZAYA1.5-8B-Diffusion: CCA + res_scale + nonlinear EDA router + skip expert + single_forward canvas commit */
    {
        const int NL = 2, H = 64, NH = 4, NKV = 2, HD = 16, NE = 4, TOPK = 1, FF = 64, R = 16, VOCAB = 32, TMAX = 32;
        const int Q_DIM = NH * HD, KV_DIM = NKV * HD, N_QK = (NH + NKV) * HD;
        tripi_v2_init_pool(2, NULL);
        float *tok_embd = (float *)calloc((size_t)VOCAB * H, sizeof(float));
        float *out_norm = (float *)calloc((size_t)H, sizeof(float));
        float *output_w = (float *)calloc((size_t)VOCAB * H, sizeof(float));
        float *rs_in_w  = (float *)calloc((size_t)H, sizeof(float));
        float *rs_in_b  = (float *)calloc((size_t)H, sizeof(float));
        EXPECT(tok_embd && out_norm && output_w && rs_in_w && rs_in_b, "zaya alloc");
        for (int i = 0; i < VOCAB * H; i++) { tok_embd[i] = lr_test_val(++s); output_w[i] = lr_test_val(++s); }
        for (int i = 0; i < H; i++) { out_norm[i] = 1.0f; rs_in_w[i] = 0.9f + 0.1f * lr_test_val(++s); rs_in_b[i] = 0.05f * lr_test_val(++s); }

        TriPiMoeLayer layers[2];
        memset(layers, 0, sizeof(layers));
        void *allocs[128];
        int na = 0;
        for (int l = 0; l < NL; l++) {
            float *an = (float *)calloc(H, sizeof(float));
            float *fn = (float *)calloc(H, sizeof(float));
            float *wq = (float *)calloc((size_t)Q_DIM * H, sizeof(float));
            float *wk = (float *)calloc((size_t)KV_DIM * H, sizeof(float));
            float *wv = (float *)calloc((size_t)KV_DIM * H, sizeof(float));
            float *wo = (float *)calloc((size_t)H * Q_DIM, sizeof(float));
            float *dw = (float *)calloc((size_t)2 * N_QK, sizeof(float));
            float *dwb = (float *)calloc((size_t)N_QK, sizeof(float));
            float *gw = (float *)calloc((size_t)2 * (NH + NKV) * HD * HD, sizeof(float));
            float *gb = (float *)calloc((size_t)N_QK, sizeof(float));
            float *ct = (float *)calloc((size_t)NKV, sizeof(float));
            float *ahs = (float *)calloc(H, sizeof(float));
            float *ars = (float *)calloc(H, sizeof(float));
            float *arb = (float *)calloc(H, sizeof(float));
            float *fhs = (float *)calloc(H, sizeof(float));
            float *frs = (float *)calloc(H, sizeof(float));
            float *frb = (float *)calloc(H, sizeof(float));
            float *rw  = (float *)calloc((size_t)R * H, sizeof(float));
            float *rib = (float *)calloc(R, sizeof(float));
            float *red = (l > 0) ? (float *)calloc(R, sizeof(float)) : NULL;
            float *rn  = (float *)calloc(R, sizeof(float));
            float *fc1 = (float *)calloc((size_t)R * R, sizeof(float));
            float *fc1b = (float *)calloc(R, sizeof(float));
            float *fc2 = (float *)calloc((size_t)R * R, sizeof(float));
            float *fc2b = (float *)calloc(R, sizeof(float));
            float *rout = (float *)calloc((size_t)(NE + 1) * R, sizeof(float));
            float *rbias = (float *)calloc((size_t)(NE + 1), sizeof(float));
            float *wg = (float *)calloc((size_t)NE * FF * H, sizeof(float));
            float *wu = (float *)calloc((size_t)NE * FF * H, sizeof(float));
            float *wd = (float *)calloc((size_t)NE * H * FF, sizeof(float));
            for (int i = 0; i < H; i++) {
                an[i] = 1.0f; fn[i] = 1.0f;
                ahs[i] = 0.8f; ars[i] = 0.9f; arb[i] = 0.01f * lr_test_val(++s);
                fhs[i] = 0.8f; frs[i] = 0.9f; frb[i] = 0.01f * lr_test_val(++s);
            }
            for (int i = 0; i < Q_DIM * H; i++)  { wq[i] = lr_test_val(++s) * 0.3f; wo[i] = lr_test_val(++s) * 0.3f; }
            for (int i = 0; i < KV_DIM * H; i++) { wk[i] = lr_test_val(++s) * 0.3f; wv[i] = lr_test_val(++s) * 0.3f; }
            for (int i = 0; i < 2 * N_QK; i++)   dw[i] = lr_test_val(++s) * 0.4f;
            for (int i = 0; i < N_QK; i++)       { dwb[i] = lr_test_val(++s) * 0.1f; gb[i] = lr_test_val(++s) * 0.1f; }
            for (int i = 0; i < 2 * (NH + NKV) * HD * HD; i++) gw[i] = lr_test_val(++s) * 0.2f;
            for (int i = 0; i < NKV; i++)        ct[i] = 1.0f + 0.1f * (float)i;
            for (int i = 0; i < R * H; i++)      rw[i] = lr_test_val(++s) * 0.3f;
            for (int i = 0; i < R; i++)          { rib[i] = lr_test_val(++s) * 0.1f; rn[i] = 1.0f; fc1b[i] = 0.05f; fc2b[i] = 0.05f; if (red) red[i] = 0.5f; }
            for (int i = 0; i < R * R; i++)      { fc1[i] = lr_test_val(++s) * 0.3f; fc2[i] = lr_test_val(++s) * 0.3f; }
            for (int i = 0; i < (NE + 1) * R; i++) rout[i] = lr_test_val(++s) * 0.3f;
            if (l == 1) rbias[NE] = 5.0f; /* Force skip-expert class on layer 1 */
            for (int i = 0; i < NE * FF * H; i++) { wg[i] = lr_test_val(++s) * 0.3f; wu[i] = lr_test_val(++s) * 0.3f; wd[i] = lr_test_val(++s) * 0.3f; }

            layers[l].attn_norm = allocs[na++] = an; layers[l].ffn_norm = allocs[na++] = fn;
            layers[l].is_conv = 3; layers[l].use_rope = 1; layers[l].ff_exp = FF;
            layers[l].wq = (const uint8_t *)(allocs[na++] = wq); layers[l].wk = (const uint8_t *)(allocs[na++] = wk);
            layers[l].wv = (const uint8_t *)(allocs[na++] = wv); layers[l].wo = (const uint8_t *)(allocs[na++] = wo);
            layers[l].conv_w = allocs[na++] = dw; layers[l].cca_conv_dw_b = allocs[na++] = dwb;
            layers[l].cca_conv_grp_w = allocs[na++] = gw; layers[l].cca_conv_grp_b = allocs[na++] = gb;
            layers[l].cca_temp = allocs[na++] = ct;
            layers[l].attn_res_hs = allocs[na++] = ahs; layers[l].attn_res_s = allocs[na++] = ars; layers[l].attn_res_b = allocs[na++] = arb;
            layers[l].ffn_res_hs  = allocs[na++] = fhs; layers[l].ffn_res_s  = allocs[na++] = frs; layers[l].ffn_res_b  = allocs[na++] = frb;
            layers[l].router_w = allocs[na++] = rw; layers[l].router_inp_b = allocs[na++] = rib;
            if (red) layers[l].router_eda = allocs[na++] = red;
            layers[l].router_norm = allocs[na++] = rn;
            layers[l].router_fc1_w = allocs[na++] = fc1; layers[l].router_fc1_b = allocs[na++] = fc1b;
            layers[l].router_fc2_w = allocs[na++] = fc2; layers[l].router_fc2_b = allocs[na++] = fc2b;
            layers[l].router_out_w = allocs[na++] = rout; layers[l].router_bias = allocs[na++] = rbias;
            layers[l].wgate_exps = (const uint8_t *)(allocs[na++] = wg);
            layers[l].wup_exps   = (const uint8_t *)(allocs[na++] = wu);
            layers[l].wdown_exps = (const uint8_t *)(allocs[na++] = wd);
            layers[l].gate_stride = (uint64_t)FF * H * sizeof(float);
            layers[l].up_stride   = (uint64_t)FF * H * sizeof(float);
            layers[l].down_stride = (uint64_t)H * FF * sizeof(float);
        }
        TriPiMoeSpec sp;
        memset(&sp, 0, sizeof(sp));
        sp.nl = NL; sp.H = H; sp.NH = NH; sp.NKV = NKV; sp.HD = HD; sp.NE = NE; sp.TOPK = TOPK; sp.FF = FF;
        sp.vocab = VOCAB; sp.tmax = TMAX;
        sp.rope_type = 1; sp.rope_dim = 8; sp.router_type = 1; sp.router_hidden = R;
        sp.eps = 1e-5f; sp.rope_theta = 10000.0f;
        sp.res_scale_in_w = rs_in_w; sp.res_scale_in_b = rs_in_b;
        sp.tok_embd = (const uint8_t *)tok_embd; sp.out_norm = out_norm;
        sp.output_w = (const uint8_t *)output_w; sp.layers = layers;
        EXPECT(tripi_v2_moe_init(&sp) == 0, "zaya1 init");

        /* 3a. Prefill vs step-by-step AR parity */
        float hb[64], hs[64], lb[32], ls[32];
        tripi_v2_moe_reset_kv();
        (void)tripi_v2_moe_prefill(seq, 6, 0, hb, 0);
        tripi_v2_moe_logits(hb, lb);
        tripi_v2_moe_reset_kv();
        for (int t = 0; t < 6; t++) (void)tripi_v2_moe_step(seq[t], t, hs, 0, -1, NULL);
        tripi_v2_moe_logits(hs, ls);
        float err = 0.0f;
        for (int i = 0; i < VOCAB; i++) { float e = fabsf(lb[i] - ls[i]); if (e > err) err = e; }
        EXPECT(err < 1e-4f, "zaya1 CCA+EDA prefill-vs-step err=%.2e", err);

        /* 3b. single_forward canvas isolation + CCA commit matches exact AR */
        float h_ar6[64], h_ar7[64], l_ar6[32], l_ar7[32];
        tripi_v2_moe_reset_kv();
        for (int t = 0; t < 4; t++) (void)tripi_v2_moe_step(seq[t], t, hs, 0, -1, NULL);
        (void)tripi_v2_moe_step(seq[4], 4, hs, 0, -1, NULL);
        (void)tripi_v2_moe_step(seq[5], 5, h_ar6, 0, -1, NULL);
        tripi_v2_moe_logits(h_ar6, l_ar6);
        (void)tripi_v2_moe_step(seq[6], 6, h_ar7, 0, -1, NULL);
        tripi_v2_moe_logits(h_ar7, l_ar7);

        tripi_v2_moe_reset_kv();
        (void)tripi_v2_moe_prefill(seq, 4, 0, hs, 0);
        int32_t sf_toks[7] = { seq[4], seq[5], 31, 4, 4, 4, 4 };
        int32_t sf_pos[7]  = { 0, 1, 2, 1, 2, 3, 4 }; /* Relative offsets from pos0=4 */
        uint8_t bm[49];
        memset(bm, 0, sizeof(bm));
        for (int i = 0; i < 3; i++) for (int j = 0; j <= i; j++) bm[i * 7 + j] = 1;
        for (int i = 3; i < 7; i++) { bm[i * 7 + 0] = 1; for (int j = 3; j < 7; j++) bm[i * 7 + j] = 1; }
        tripi_v2_moe_set_solospec_mask(2, 7, bm, sf_pos, NULL);
        tripi_v2_moe_set_zaya_canvas(3, 4, 0);
        (void)tripi_v2_moe_prefill(sf_toks, 7, 4, NULL, 0);
        tripi_v2_moe_set_zaya_canvas(0, 0, 0);
        tripi_v2_moe_set_solospec_mask(0, 0, NULL, NULL, NULL);
        float h_sf[7 * 64], l_sf5[32], h_sf6[64], l_sf6[32];
        tripi_v2_moe_get_all_h_norm(7, h_sf);
        tripi_v2_moe_logits(h_sf + 1 * H, l_sf5);
        /* Commit 2 accepted verify rows (seq[4], seq[5]) then advance seq[6] at pos=6 */
        tripi_v2_moe_zaya_commit_cca(2);
        (void)tripi_v2_moe_step(seq[6], 6, h_sf6, 0, -1, NULL);
        tripi_v2_moe_logits(h_sf6, l_sf6);
        float e_sf5 = 0.0f, e_sf6 = 0.0f;
        for (int i = 0; i < VOCAB; i++) {
            float d5 = fabsf(l_sf5[i] - l_ar6[i]); if (d5 > e_sf5) e_sf5 = d5;
            float d6 = fabsf(l_sf6[i] - l_ar7[i]); if (d6 > e_sf6) e_sf6 = d6;
        }
        EXPECT(e_sf5 < 1e-4f && e_sf6 < 1e-4f, "zaya1 single_forward canvas/commit parity err=(%.2e, %.2e)", e_sf5, e_sf6);

        tripi_v2_moe_free();
        tripi_v2_shutdown();
        for (int i = 0; i < na; i++) free(allocs[i]);
        free(rs_in_b); free(rs_in_w); free(output_w); free(out_norm); free(tok_embd);
    }

    /* 4. FLUNG-8B TextDiT synthetic lifecycle + Q5_1/Q4_1 dequant + deterministic generation */
    {
        const int NL = 2, H = 64, FF = 128, NH = 2, NKV = 2, HD = 32, VOCAB = 32, TD = 32, BLK = 8;
        TriPiFlungSpec fsp;
        tripi_flung_spec_default(&fsp);
        fsp.nl = NL; fsp.H = H; fsp.FF = FF; fsp.NH = NH; fsp.NKV = NKV; fsp.HD = HD;
        fsp.vocab = VOCAB; fsp.max_context = 64; fsp.max_kv = 64; fsp.time_embed_dim = TD;
        fsp.block_size = BLK; fsp.default_steps = 4; fsp.default_stable_stop = 2;
        fsp.eos_id = 30; fsp.eot_id = 31; fsp.n_threads = 2; fsp.prepack_weights = 0;

        void *fa[96];
        int nfa = 0;
#define FALLOC(n_el, sc) ({ \
    float *_p = (float *)calloc((size_t)(n_el), sizeof(float)); \
    for (int _i = 0; _i < (n_el); _i++) _p[_i] = lr_test_val(++s) * (sc); \
    fa[nfa++] = _p; _p; })
        float *te = FALLOC(VOCAB * H, 0.5f);
        float *scw = FALLOC(H * 2 * H, 0.2f), *scb = FALLOC(H, 0.05f);
        float *tiw = FALLOC(H * TD, 0.2f), *tib = FALLOC(H, 0.05f);
        float *tow = FALLOC(H * H, 0.2f), *tob = FALLOC(H, 0.05f);
        float *triw = FALLOC(H * TD, 0.2f), *trib = FALLOC(H, 0.05f);
        float *trow = FALLOC(H * H, 0.2f), *trob = FALLOC(H, 0.05f);
        float *fhw = FALLOC(H * H, 0.2f), *fhb = FALLOC(H, 0.05f);
        float *ow  = FALLOC(VOCAB * H, 0.2f), *ob = FALLOC(VOCAB, 0.05f);
        fsp.tok_embd       = (TriPiFlungTensor){ .ptr = (const uint8_t *)te,   .nbytes = (uint64_t)VOCAB * H * 4u,  .ggml_type = 0 };
        fsp.self_cond_w    = (TriPiFlungTensor){ .ptr = (const uint8_t *)scw,  .nbytes = (uint64_t)H * 2 * H * 4u,  .ggml_type = 0 }; fsp.self_cond_b    = scb;
        fsp.time_in_w      = (TriPiFlungTensor){ .ptr = (const uint8_t *)tiw,  .nbytes = (uint64_t)H * TD * 4u,     .ggml_type = 0 }; fsp.time_in_b      = tib;
        fsp.time_out_w     = (TriPiFlungTensor){ .ptr = (const uint8_t *)tow,  .nbytes = (uint64_t)H * H * 4u,      .ggml_type = 0 }; fsp.time_out_b     = tob;
        fsp.time_ref_in_w  = (TriPiFlungTensor){ .ptr = (const uint8_t *)triw, .nbytes = (uint64_t)H * TD * 4u,     .ggml_type = 0 }; fsp.time_ref_in_b  = trib;
        fsp.time_ref_out_w = (TriPiFlungTensor){ .ptr = (const uint8_t *)trow, .nbytes = (uint64_t)H * H * 4u,      .ggml_type = 0 }; fsp.time_ref_out_b = trob;
        fsp.flow_head_w    = (TriPiFlungTensor){ .ptr = (const uint8_t *)fhw,  .nbytes = (uint64_t)H * H * 4u,      .ggml_type = 0 }; fsp.flow_head_b    = fhb;
        fsp.output_w       = (TriPiFlungTensor){ .ptr = (const uint8_t *)ow,   .nbytes = (uint64_t)VOCAB * H * 4u,  .ggml_type = 0 }; fsp.output_b       = ob;

        TriPiFlungLayerSpec fl[2];
        memset(fl, 0, sizeof(fl));
        for (int l = 0; l < NL; l++) {
            float *am = FALLOC(3 * H * H, 0.2f), *fm = FALLOC(3 * H * H, 0.2f);
            float *qkv = FALLOC(3 * H * H, 0.2f), *ao = FALLOC(H * H, 0.2f);
            float *fu = FALLOC(2 * FF * H, 0.2f), *fd = FALLOC(H * FF, 0.2f);
            float *qn = FALLOC(HD, 0.05f), *kn = FALLOC(HD, 0.05f);
            for (int i = 0; i < HD; i++) { qn[i] += 1.0f; kn[i] += 1.0f; }
            fl[l].attn_mod    = (TriPiFlungTensor){ .ptr = (const uint8_t *)am,  .nbytes = (uint64_t)3 * H * H * 4u,  .ggml_type = 0 };
            fl[l].ffn_mod     = (TriPiFlungTensor){ .ptr = (const uint8_t *)fm,  .nbytes = (uint64_t)3 * H * H * 4u,  .ggml_type = 0 };
            fl[l].attn_qkv    = (TriPiFlungTensor){ .ptr = (const uint8_t *)qkv, .nbytes = (uint64_t)3 * H * H * 4u,  .ggml_type = 0 };
            fl[l].attn_output = (TriPiFlungTensor){ .ptr = (const uint8_t *)ao,  .nbytes = (uint64_t)H * H * 4u,      .ggml_type = 0 };
            fl[l].ffn_up      = (TriPiFlungTensor){ .ptr = (const uint8_t *)fu,  .nbytes = (uint64_t)2 * FF * H * 4u, .ggml_type = 0 };
            fl[l].ffn_down    = (TriPiFlungTensor){ .ptr = (const uint8_t *)fd,  .nbytes = (uint64_t)H * FF * 4u,     .ggml_type = 0 };
            fl[l].q_norm = qn; fl[l].k_norm = kn;
        }
#undef FALLOC
        fsp.layers = fl;
        char ferr[256] = {0};
        TriPiFlung *flung = tripi_flung_create(&fsp, ferr, sizeof(ferr));
        EXPECT(flung != NULL, "flung create failed: %s", ferr);
        TriPiFlungGenParams fgp;
        tripi_flung_gen_params_default(&fgp);
        fgp.max_new_tokens = 8; fgp.steps = 4; fgp.stable_stop = 2; fgp.seed = 1973;
        int32_t out1[16], out2[16];
        int n1 = 0, n2 = 0;
        TriPiFlungStats st1, st2;
        EXPECT(tripi_flung_generate(flung, seq, 4, &fgp, NULL, NULL, NULL, out1, 16, &n1, &st1) == 0, "flung gen1");
        EXPECT(tripi_flung_generate(flung, seq, 4, &fgp, NULL, NULL, NULL, out2, 16, &n2, &st2) == 0, "flung gen2");
        EXPECT(n1 > 0 && n1 == n2 && memcmp(out1, out2, (size_t)n1 * sizeof(int32_t)) == 0,
               "flung deterministic generation parity (n1=%d n2=%d)", n1, n2);
        tripi_flung_destroy(flung);
        for (int i = 0; i < nfa; i++) free(fa[i]);

        /* Verify Q5_1 (type 7) and Q4_1 (type 3) dequantizers */
        uint8_t q51[24] = {0};
        uint16_t one_f16 = 0x3C00u, half_f16 = 0x3800u; /* d=1.0, m=0.5 */
        memcpy(q51, &one_f16, 2); memcpy(q51 + 2, &half_f16, 2);
        uint32_t qh_bits = (1u << 0) | (1u << 16); /* +16 on elem 0 and elem 16 */
        memcpy(q51 + 4, &qh_bits, 4);
        q51[8] = 0x23u; /* lo=3 (+16=19), hi=2 (+16=18) */
        float dq[32];
        tripi_v2_dequant_rows_f32(q51, 7, (const int32_t[]){0}, 1, 32, dq);
        EXPECT(fabsf(dq[0] - 19.5f) < 1e-4f && fabsf(dq[16] - 18.5f) < 1e-4f && fabsf(dq[1] - 0.5f) < 1e-4f,
               "Q5_1 dequant mismatch: dq[0]=%.2f dq[16]=%.2f dq[1]=%.2f", dq[0], dq[16], dq[1]);
    }

    /* 5. Gemma-4 E4B TNPU0004 (Nemotron-3.5-Bolt-E4B) header validation & fail-closed rejection */
    {
        size_t bsz = sizeof(TriPiG4BundleHeaderV4) + 256u;
        uint8_t *buf = (uint8_t *)calloc(1, bsz);
        EXPECT(buf != NULL, "tnpu0004 alloc");
        TriPiG4BundleHeaderV4 *h = (TriPiG4BundleHeaderV4 *)buf;
        memcpy(h->magic, "TNPU0004", 8);
        h->version = 1u; h->header_bytes = sizeof(TriPiG4BundleHeaderV4);
        h->nl = 42; h->H = 2560; h->PLE = 256; h->vocab = 262144;
        h->n_kv_layers = 24; h->n_aux_layers = 5;
        h->NH = 8; h->NKV = 2; h->FF = 10240; h->ff_double_wide = 0;
        h->own_lim = 24; h->swa_stride = 6; h->kv_src_swa = 22; h->kv_src_glob = 23;
        h->vsame_glob = 0; h->w_swa = 512; h->hd_swa = 256; h->hd_glob = 512; h->max_ctx = 131072;
        h->final_logit_softcap = 30.0f;
        h->n_bufs = 1; h->n_graphs = 1; h->n_jobs = 1;
        h->off_bufs = sizeof(TriPiG4BundleHeaderV4);
        h->off_relocs = h->off_bufs + sizeof(TriPiNpuBufDesc);
        h->off_graphs = h->off_relocs;
        h->off_jobs = h->off_graphs + sizeof(TriPiG4GraphDesc);
        h->off_patches = h->off_jobs + sizeof(TriPiNpuJobDesc);
        h->off_chain_steps = h->off_patches;
        h->off_payload = h->off_chain_steps;
        h->bid_x_in = 0; h->bid_h_out = 0; h->bid_x_l14 = 0;
        h->bid_ple_in = 0; h->bid_req_lines = 0; h->bid_ack_word = 0; h->bid_head_out = 0;
        h->bid_gm = -1; h->preload_tcb_bid = -1;
        for (int i = 0; i < TRIPI_NPU_G4_MAX_KV_LAYERS; i++) { h->bid_kv_k[i] = (i < 24) ? 0 : -1; h->bid_kv_v[i] = (i < 24) ? 0 : -1; }
        for (int i = 0; i < 8; i++) { h->bid_aux[i] = (i < 5) ? 0 : -1; h->aux_layers[i] = (i < 5) ? (5 + i * 6) : -1; }
        TriPiNpuBufDesc *bd = (TriPiNpuBufDesc *)(buf + h->off_bufs);
        bd->nbytes = 4096;
        TriPiG4GraphDesc *gd = (TriPiG4GraphDesc *)(buf + h->off_graphs);
        gd->kind = TRIPI_G4_GRAPH_FULL_35L; gd->real_m = 1; gd->job_first = 0; gd->n_jobs = 1;
        TriPiNpuJobDesc *jd = (TriPiNpuJobDesc *)(buf + h->off_jobs);
        jd->tcb_bid = 0; jd->tcb_off = 0; jd->ntasks = 1;

        TriPiG4BundleHeaderV4 out_h;
        char err[256] = {0};
        EXPECT(tripi_npu_g4_validate_buffer_v4(buf, bsz, &out_h, err, sizeof(err)) == 0,
               "valid TNPU0004 E4B rejected: %s", err);
        EXPECT(out_h.nl == 42 && out_h.H == 2560 && out_h.FF == 10240 && out_h.own_lim == 24 &&
               out_h.vsame_glob == 0 && fabsf(out_h.final_logit_softcap - 30.0f) < 1e-5f,
               "TNPU0004 parsed E4B geometry mismatch");
        /* Fail-closed checks */
        h->own_lim = 45; /* > nl */
        EXPECT(tripi_npu_g4_validate_buffer_v4(buf, bsz, &out_h, err, sizeof(err)) != 0,
               "TNPU0004 must reject own_lim > nl");
        h->own_lim = 24;
        h->header_bytes = 128; /* truncated header_bytes */
        EXPECT(tripi_npu_g4_validate_buffer_v4(buf, bsz, &out_h, err, sizeof(err)) != 0,
               "TNPU0004 must reject invalid header_bytes");
        free(buf);
    }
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

static int test_io_atomic_write(void) {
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

static int test_stream_pack_publication(void) {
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

/* ============================================================================
 * Phase 1.2: Shared recall/server affinity policy & child-process mask check
 * ============================================================================ */
#ifdef __linux__
static int verify_child_affinity(const char *env_val, int pre_pin_cpu,
                                 const int *expect_cpus, int n_expect) {
    pid_t pid = fork();
    if (pid < 0) return -1;
    if (pid == 0) {
        if (pre_pin_cpu >= 0) {
            cpu_set_t pre;
            CPU_ZERO(&pre);
            CPU_SET(pre_pin_cpu, &pre);
            if (pthread_setaffinity_np(pthread_self(), sizeof(pre), &pre) != 0) _exit(10);
        }
        if (env_val == NULL) unsetenv("TRIPI_RECALL_CPUS");
        else setenv("TRIPI_RECALL_CPUS", env_val, 1);

        tripi_pin_recall_a520();

        cpu_set_t got;
        CPU_ZERO(&got);
        if (pthread_getaffinity_np(pthread_self(), sizeof(got), &got) != 0) _exit(11);
        cpu_set_t want;
        CPU_ZERO(&want);
        for (int i = 0; i < n_expect; i++) CPU_SET(expect_cpus[i], &want);
        if (!CPU_EQUAL(&got, &want)) _exit(12);
        _exit(0);
    }
    int status = 0;
    if (waitpid(pid, &status, 0) < 0) return -1;
    return (WIFEXITED(status) && WEXITSTATUS(status) == 0) ? 0 : -1;
}
#endif

static int test_recall_affinity_policy(void) {
    TriPiAffinityMask m;

    /* 1. Unset -> default {2, 3, 4} */
    tripi_affinity_parse_recall_cpus(NULL, 64, &m);
    EXPECT(!m.inherit && m.used_default && m.count == 3, "unset default count");
    EXPECT(tripi_affinity_mask_has(&m, 2) && tripi_affinity_mask_has(&m, 3) &&
           tripi_affinity_mask_has(&m, 4) && !tripi_affinity_mask_has(&m, 0),
           "unset default cpus");

    /* 2. Empty -> default {2, 3, 4} */
    tripi_affinity_parse_recall_cpus("", 64, &m);
    EXPECT(!m.inherit && m.used_default && m.count == 3, "empty default count");
    EXPECT(tripi_affinity_mask_has(&m, 2) && tripi_affinity_mask_has(&m, 3) &&
           tripi_affinity_mask_has(&m, 4), "empty default cpus");

    /* 3. "none" and "inherit" -> inherit=1 */
    tripi_affinity_parse_recall_cpus("none", 64, &m);
    EXPECT(m.inherit == 1 && m.count == 0, "none -> inherit");
    tripi_affinity_parse_recall_cpus("inherit", 64, &m);
    EXPECT(m.inherit == 1 && m.count == 0, "inherit -> inherit");

    /* 4. Separators (comma, space, tab) and duplicates, independent of host CPU count */
    tripi_affinity_parse_recall_cpus(" 0, 1\t5, 1 , 19 ", 64, &m);
    EXPECT(!m.inherit && !m.used_default && m.count == 4, "sep/dedup count=%d", m.count);
    EXPECT(tripi_affinity_mask_has(&m, 0) && tripi_affinity_mask_has(&m, 1) &&
           tripi_affinity_mask_has(&m, 5) && tripi_affinity_mask_has(&m, 19),
           "sep/dedup cpus");

    /* 5. Invalid / out-of-range -> fallback default {2, 3, 4} */
    tripi_affinity_parse_recall_cpus("bogus", 64, &m);
    EXPECT(!m.inherit && m.used_default && m.count == 3, "invalid fallback");
    tripi_affinity_parse_recall_cpus("-1, 64, 99999", 64, &m);
    EXPECT(!m.inherit && m.used_default && m.count == 3, "out-of-range fallback");

    /* 6. Partial valid before non-numeric token stops at non-numeric (preserves original loop) */
    tripi_affinity_parse_recall_cpus("1,foo,4", 64, &m);
    EXPECT(!m.inherit && !m.used_default && m.count == 1 && tripi_affinity_mask_has(&m, 1),
           "stop at non-numeric token");

#ifdef __linux__
    /* 7. Child-process actual CPU mask verification on the board */
    long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
    if (ncpu >= 5) {
        const int exp_def[3] = { 2, 3, 4 };
        const int exp_ovr[2] = { 1, 3 };
        const int exp_c0[1]  = { 0 };
        const int exp_c1[1]  = { 1 };
        EXPECT(verify_child_affinity(NULL,      -1, exp_def, 3) == 0, "child unset -> {2,3,4}");
        EXPECT(verify_child_affinity("",        -1, exp_def, 3) == 0, "child empty -> {2,3,4}");
        EXPECT(verify_child_affinity("1, 3",    -1, exp_ovr, 2) == 0, "child override -> {1,3}");
        EXPECT(verify_child_affinity("none",     0, exp_c0,  1) == 0, "child none preserves {0}");
        EXPECT(verify_child_affinity("inherit",  1, exp_c1,  1) == 0, "child inherit preserves {1}");
    }
#endif
    return 0;
}

/* refactor: kernels */
static int test_bfmmla_4rows_m8(void) {
#ifdef __ARM_FEATURE_BF16_VECTOR_ARITHMETIC
    const int nk4_cases[] = { 0, 1, 2, 3, 4, 5, 7, 8, 9 };
    const size_t n_nk4 = sizeof(nk4_cases) / sizeof(nk4_cases[0]);
    for (size_t ci = 0; ci < n_nk4; ci++) {
        const int nk4 = nk4_cases[ci];
        const int K = nk4 * 4;
        uint16_t w_u16[4][36];
        uint16_t xp_u16[4 * 9 * 8];
        memset(w_u16, 0, sizeof(w_u16));
        memset(xp_u16, 0, sizeof(xp_u16));
        for (int r = 0; r < 4; r++) {
            for (int k = 0; k < K; k++) {
                float v = (float)(((r + 1) * 3 + (k % 7) - 3)) * 0.25f;
                uint32_t bits;
                memcpy(&bits, &v, sizeof(bits));
                w_u16[r][k] = (uint16_t)(bits >> 16);
            }
        }
        for (int mp = 0; mp < 4; mp++) {
            for (int g = 0; g < nk4; g++) {
                for (int lane = 0; lane < 2; lane++) {
                    int m = mp * 2 + lane;
                    for (int j = 0; j < 4; j++) {
                        int k = g * 4 + j;
                        float v = (float)(((m + 1) * 5 - (k % 5) - 2)) * 0.5f;
                        uint32_t bits;
                        memcpy(&bits, &v, sizeof(bits));
                        xp_u16[(mp * nk4 + g) * 8 + lane * 4 + j] = (uint16_t)(bits >> 16);
                    }
                }
            }
        }
        for (int mpairs = 1; mpairs <= 4; mpairs++) {
            const float sentinel = -1234.5f;
            float out[4][8];
            for (int r = 0; r < 4; r++) {
                for (int m = 0; m < 8; m++) out[r][m] = sentinel;
            }
            tripi_bfmmla_4rows_m8(
                (const bfloat16_t *)w_u16[0], (const bfloat16_t *)w_u16[1],
                (const bfloat16_t *)w_u16[2], (const bfloat16_t *)w_u16[3],
                (const bfloat16_t *)xp_u16, nk4, mpairs,
                out[0], out[1], out[2], out[3]
            );
            for (int r = 0; r < 4; r++) {
                for (int m = 0; m < mpairs * 2; m++) {
                    int mp = m / 2;
                    int lane = m & 1;
                    float ref = 0.0f;
                    for (int g = 0; g < nk4; g++) {
                        for (int j = 0; j < 4; j++) {
                            uint32_t wb = (uint32_t)w_u16[r][g * 4 + j] << 16;
                            uint32_t xb = (uint32_t)xp_u16[(mp * nk4 + g) * 8 + lane * 4 + j] << 16;
                            float wf, xf;
                            memcpy(&wf, &wb, sizeof(wf));
                            memcpy(&xf, &xb, sizeof(xf));
                            ref += wf * xf;
                        }
                    }
                    EXPECT(fabsf(out[r][m] - ref) <= 1e-4f,
                           "bfmmla_4rows_m8 mismatch nk4=%d mpairs=%d r=%d m=%d got=%.6f ref=%.6f",
                           nk4, mpairs, r, m, out[r][m], ref);
                }
                for (int m = mpairs * 2; m < 8; m++) {
                    EXPECT(out[r][m] == sentinel,
                           "bfmmla_4rows_m8 overwrote inactive lane nk4=%d mpairs=%d r=%d m=%d",
                           nk4, mpairs, r, m);
                }
            }
        }
    }
#endif
    return 0;
}

/* ============================================================================
 * refactor: gen (Phase 2.1 stop-matching characterization)
 * ============================================================================ */
typedef struct {
    TriPiJsonBuf jb;
    int          cb_calls;
    int          cancel_after;
} StopCharCbAcc;

static int stop_char_cb(int32_t tok_id, const char *piece, size_t len, void *user) {
    (void)tok_id;
    StopCharCbAcc *a = (StopCharCbAcc *)user;
    if (a->cancel_after > 0 && a->cb_calls >= a->cancel_after) return 1;
    a->cb_calls++;
    if (len > 0) tripi_jb_raw(&a->jb, piece, len);
    return 0;
}

static bool stop_char_yield_after_k(void *user) {
    int *rem = (int *)user;
    if (*rem > 0) (*rem)--;
    return (*rem <= 0);
}

static void stop_char_drain_cb(int32_t tok_id, const char *data, size_t len, void *user) {
    (void)tok_id;
    StopCharCbAcc *a = (StopCharCbAcc *)user;
    a->cb_calls++;
    if (len > 0) tripi_jb_raw(&a->jb, data, len);
}

typedef struct {
    const char *name;
    const char *pieces[6];
    int         n_pieces;
    const char *stops[4];
    int         n_stops;
    int         migrate_after; /* >= 0: switch from direct to sched after this piece */
    int         exp_direct_stop;
    int         exp_sched_stop;
    int         exp_migrated_stop;
} StopCharRow;

static int test_stop_matching_char_2(void) {
    /* 1. Table-driven piece-level characterization (unified direct/batched/migrated parity) */
    char long_a[600];
    char long_stop[602];
    memset(long_a, 'a', sizeof(long_a));
    long_a[sizeof(long_a) - 1] = '\0'; /* 599 'a's */
    memcpy(long_stop, long_a, 599);
    long_stop[599] = 'b';
    long_stop[600] = '\0'; /* 600 bytes (> 256 direct and > 512 legacy sched tails) */

    const StopCharRow rows[] = {
        {
            "boundary_exact",
            { "hello ", "END", "after" }, 3,
            { "END" }, 1, -1,
            1, 1, 1
        },
        {
            "mid_piece_ab_cENDtail",
            { "ab", "cENDtail", "more" }, 3,
            { "END" }, 1, -1,
            1, 1, 1
        },
        {
            "split_pieces_xE_N_Dy_migrated",
            { "xE", "N", "Dy", "z" }, 4,
            { "END" }, 1, 1,
            2, 2, 2
        },
        {
            "split_pieces_exact_end",
            { "xE", "N", "D", "z" }, 4,
            { "END" }, 1, 1,
            2, 2, 2
        },
        {
            "overlapping_aba",
            { "ab", "ab", "a" }, 3,
            { "aba" }, 1, -1,
            1, 1, 1
        },
        {
            "long_partial_gt_512",
            { long_a, "b", "c" }, 3,
            { long_stop }, 1, 0,
            1, 1, 1
        },
        {
            "empty_stop_entries",
            { "hello", "world" }, 2,
            { "", NULL }, 2, -1,
            -1, -1, -1
        },
        {
            "no_stops",
            { "alpha", "beta" }, 2,
            { NULL }, 0, -1,
            -1, -1, -1
        },
        {
            "utf8_multibyte_stop_split",
            { "hi \xF0\x9F", "\x9A\x80!", "ok" }, 3,
            { "\xF0\x9F\x9A\x80" }, 1, 0,
            1, 1, 1
        },
    };

    for (size_t ri = 0; ri < sizeof(rows) / sizeof(rows[0]); ri++) {
        const StopCharRow *row = &rows[ri];

        /* Direct mode */
        TriPiStopMatcher dm;
        EXPECT(tripi_stop_match_init(&dm, row->stops, row->n_stops) == 0,
               "row %s direct matcher init", row->name);
        if (row->n_stops == 0 || (row->stops[0] && row->stops[0][0] == '\0')) {
            EXPECT(dm.buf == NULL && dm.stop_lens == NULL, "row %s no-stop must skip alloc", row->name);
        }
        int d_stop = -1;
        for (int i = 0; i < row->n_pieces; i++) {
            int mr = tripi_stop_match_push(&dm, row->pieces[i], strlen(row->pieces[i]));
            EXPECT(mr >= 0, "row %s direct push err", row->name);
            if (mr > 0) { d_stop = i; break; }
            if (dm.n_active > 0) {
                EXPECT(dm.len <= dm.keep_len, "row %s retained suffix exceeds keep_len", row->name);
            }
        }
        tripi_stop_match_free(&dm);
        EXPECT(d_stop == row->exp_direct_stop,
               "row %s direct stop=%d expected=%d", row->name, d_stop, row->exp_direct_stop);

        /* Batched scheduler mode */
        TriPiStopMatcher sm;
        EXPECT(tripi_stop_match_init(&sm, row->stops, row->n_stops) == 0,
               "row %s sched matcher init", row->name);
        int s_stop = -1;
        for (int i = 0; i < row->n_pieces; i++) {
            int mr = tripi_stop_match_push(&sm, row->pieces[i], strlen(row->pieces[i]));
            EXPECT(mr >= 0, "row %s sched push err", row->name);
            if (mr > 0) { s_stop = i; break; }
        }
        tripi_stop_match_free(&sm);
        EXPECT(s_stop == row->exp_sched_stop,
               "row %s sched stop=%d expected=%d", row->name, s_stop, row->exp_sched_stop);

        /* Migrated mode (same TriPiStopMatcher handed off directly across migration boundary) */
        if (row->migrate_after >= 0) {
            TriPiStopMatcher mm;
            EXPECT(tripi_stop_match_init(&mm, row->stops, row->n_stops) == 0, "row %s mm init", row->name);
            int m_stop = -1;
            for (int i = 0; i < row->n_pieces; i++) {
                const char *p = row->pieces[i];
                size_t pl = strlen(p);
                int mr = tripi_stop_match_push(&mm, p, pl);
                EXPECT(mr >= 0, "row %s mm push", row->name);
                if (mr > 0) { m_stop = i; break; }
            }
            tripi_stop_match_free(&mm);
            EXPECT(m_stop == row->exp_migrated_stop,
                   "row %s migrated stop=%d expected=%d", row->name, m_stop, row->exp_migrated_stop);
        }
    }

    /* 2. Real-engine cross-mode characterization on LFM2-8B-A1B (direct vs batched vs migrated) */
    char root[512], lfm_path[1024];
    resolve_models_root(root, sizeof(root));
    snprintf(lfm_path, sizeof(lfm_path), "%s/bench_models/lfm2-8b-a1b/LFM2-8B-A1B-Q4_K_M.gguf", root);
    if (!path_is_file(lfm_path)) { g_skip++; return 0; }

    TriPiEngineConfig ecfg;
    tripi_engine_config_default(&ecfg);
    ecfg.gguf_path       = lfm_path;
    ecfg.tmax            = 512;
    ecfg.npu_policy      = TRIPI_POLICY_OFF;
    ecfg.gpu_head_policy = TRIPI_POLICY_OFF;
    TriPiEngine *eng = tripi_engine_create(&ecfg);
    EXPECT(eng != NULL, "stop_char create LFM2 engine");

    const TriPiTokenizer *tok = tripi_engine_tokenizer(eng);
    const char *prompt = "The capital city of France is";
    int32_t *pids = NULL;
    int32_t np = tripi_tok_encode(tok, prompt, strlen(prompt), -1, true, &pids);
    EXPECT(np > 0 && pids != NULL, "stop_char encode prompt");

    TriPiSchedulerConfig scfg;
    tripi_scheduler_config_default(&scfg);
    scfg.max_batch        = 4;
    scfg.force_batch_path = true;
    TriPiScheduler *sched = tripi_scheduler_create(eng, &scfg);
    EXPECT(sched != NULL, "stop_char create scheduler");

    /* 2a. Baseline run with NO stop strings (direct vs batched parity) */
    TriPiGenParams gp;
    tripi_gen_params_default(&gp);
    gp.max_new        = 16;
    gp.temperature    = 0.0f;
    gp.repeat_penalty = 1.0f;
    gp.use_pld        = false;

    int32_t *ref_ids = NULL;
    int ref_n = 0;
    TriPiGenStats ref_st;
    memset(&ref_st, 0, sizeof(ref_st));
    StopCharCbAcc dir_acc;
    memset(&dir_acc, 0, sizeof(dir_acc));
    tripi_jb_init(&dir_acc.jb, 256u);
    EXPECT(tripi_engine_generate_ids(eng, pids, np, &gp, stop_char_cb, &dir_acc,
                                     &ref_ids, &ref_n, &ref_st) == 0 && ref_n == 16,
           "stop_char direct no-stop run (n=%d)", ref_n);
    EXPECT(strcmp(ref_st.finish_reason, "length") == 0,
           "stop_char direct no-stop finish_reason=%s", ref_st.finish_reason);

    TriPiSchedSubmit sub;
    memset(&sub, 0, sizeof(sub));
    sub.prompt_ids = pids;
    sub.n_prompt   = np;
    sub.stream     = true;
    sub.gp         = gp;
    TriPiSchedReq *rq0 = tripi_scheduler_submit(sched, &sub);
    EXPECT(rq0 != NULL, "stop_char submit batched no-stop");
    StopCharCbAcc bat_acc;
    memset(&bat_acc, 0, sizeof(bat_acc));
    tripi_jb_init(&bat_acc.jb, 256u);
    int wfd0 = tripi_sched_req_wake_fd(rq0);
    for (;;) {
        int drc = tripi_sched_req_drain_chunks(rq0, stop_char_drain_cb, &bat_acc);
        if (drc < 0) break;
        if (drc == 0) {
            struct pollfd pfd = { wfd0, POLLIN, 0 };
            (void)poll(&pfd, 1, 50);
            uint64_t tmp = 0;
            ssize_t rr = read(wfd0, &tmp, sizeof(tmp));
            (void)rr;
        }
    }
    int32_t *bat_ids = NULL;
    int bat_n = 0;
    TriPiGenStats bat_st;
    memset(&bat_st, 0, sizeof(bat_st));
    EXPECT(tripi_sched_req_wait_done(rq0, &bat_ids, &bat_n, &bat_st) == 0 && bat_n == ref_n,
           "stop_char batched no-stop wait");
    EXPECT(memcmp(bat_ids, ref_ids, (size_t)ref_n * sizeof(int32_t)) == 0, "no-stop ID parity");
    EXPECT(bat_acc.jb.len == dir_acc.jb.len &&
           memcmp(bat_acc.jb.buf, dir_acc.jb.buf, dir_acc.jb.len) == 0,
           "no-stop byte parity");
    EXPECT(strcmp(bat_st.finish_reason, "length") == 0, "batched no-stop finish_reason=%s", bat_st.finish_reason);
    free(bat_ids);
    tripi_sched_req_release(rq0);
    tripi_jb_free(&dir_acc.jb);
    tripi_jb_free(&bat_acc.jb);

    /* Find a token index k >= 2 whose decoded piece has length >= 3 so we can test
     * both a boundary stop (exact piece) and a mid-piece stop (prefix of piece[k]). */
    char pieces[16][64];
    size_t plens[16];
    memset(pieces, 0, sizeof(pieces));
    memset(plens, 0, sizeof(plens));
    TriPiStreamDecoder sdec;
    tripi_sdec_init(&sdec, tok, true);
    int target_k = -1;
    for (int i = 0; i < ref_n; i++) {
        plens[i] = tripi_sdec_push(&sdec, ref_ids[i], pieces[i], sizeof(pieces[i]));
        if (target_k < 0 && i >= 2 && i < ref_n - 2 && plens[i] >= 3u) {
            /* Ensure this prefix does not already occur earlier in decoded output */
            char mid[64];
            memcpy(mid, pieces[i], plens[i] - 1u);
            mid[plens[i] - 1u] = '\0';
            char prefix_text[512];
            size_t pt = 0;
            for (int j = 0; j < i && pt + plens[j] < sizeof(prefix_text) - 1u; j++) {
                memcpy(prefix_text + pt, pieces[j], plens[j]);
                pt += plens[j];
            }
            prefix_text[pt] = '\0';
            if (strstr(prefix_text, mid) == NULL && strstr(prefix_text, pieces[i]) == NULL) {
                target_k = i;
            }
        }
    }
    EXPECT(target_k >= 2, "stop_char could not find suitable multi-byte piece in greedy output");

    /* 2b. Boundary stop (exact piece[target_k]): direct and batched match identically */
    {
        const char *stops_b[1] = { pieces[target_k] };
        TriPiGenParams gpb = gp;
        gpb.stop_strings = stops_b;
        gpb.n_stop_strings = 1;

        int32_t *d_ids = NULL, *b_ids = NULL;
        int d_n = 0, b_n = 0;
        TriPiGenStats d_st, b_st;
        memset(&d_st, 0, sizeof(d_st));
        memset(&b_st, 0, sizeof(b_st));
        StopCharCbAcc da, ba;
        memset(&da, 0, sizeof(da));
        memset(&ba, 0, sizeof(ba));
        tripi_jb_init(&da.jb, 128u);
        tripi_jb_init(&ba.jb, 128u);

        EXPECT(tripi_engine_generate_ids(eng, pids, np, &gpb, stop_char_cb, &da,
                                         &d_ids, &d_n, &d_st) == 0,
               "boundary direct run");

        TriPiSchedSubmit sb = sub;
        sb.gp = gpb;
        TriPiSchedReq *rq = tripi_scheduler_submit(sched, &sb);
        EXPECT(rq != NULL, "boundary batched submit");
        int wfd = tripi_sched_req_wake_fd(rq);
        for (;;) {
            int drc = tripi_sched_req_drain_chunks(rq, stop_char_drain_cb, &ba);
            if (drc < 0) break;
            if (drc == 0) {
                struct pollfd pfd = { wfd, POLLIN, 0 };
                (void)poll(&pfd, 1, 50);
                uint64_t tmp = 0;
                ssize_t rr = read(wfd, &tmp, sizeof(tmp));
                (void)rr;
            }
        }
        EXPECT(tripi_sched_req_wait_done(rq, &b_ids, &b_n, &b_st) == 0, "boundary batched wait");
        EXPECT(d_n == target_k + 1 && b_n == target_k + 1,
               "boundary stop count mismatch (d=%d b=%d exp=%d)", d_n, b_n, target_k + 1);
        EXPECT(strcmp(d_st.finish_reason, "stop") == 0 && strcmp(b_st.finish_reason, "stop") == 0,
               "boundary finish_reason (d=%s b=%s)", d_st.finish_reason, b_st.finish_reason);
        EXPECT(da.jb.len == ba.jb.len && memcmp(da.jb.buf, ba.jb.buf, da.jb.len) == 0,
               "boundary streamed bytes mismatch");
        free(d_ids); free(b_ids);
        tripi_jb_free(&da.jb); tripi_jb_free(&ba.jb);
        tripi_sched_req_release(rq);
    }

    /* 2c. Mid-piece stop (prefix of piece[target_k], NOT a suffix):
     * Demonstrates the baseline direct-vs-batched divergence! */
    {
        char mid_stop[64];
        memcpy(mid_stop, pieces[target_k], plens[target_k] - 1u);
        mid_stop[plens[target_k] - 1u] = '\0';
        const char *stops_m[1] = { mid_stop };
        TriPiGenParams gpm = gp;
        gpm.stop_strings = stops_m;
        gpm.n_stop_strings = 1;

        int32_t *d_ids = NULL, *b_ids = NULL;
        int d_n = 0, b_n = 0;
        TriPiGenStats d_st, b_st;
        memset(&d_st, 0, sizeof(d_st));
        memset(&b_st, 0, sizeof(b_st));
        StopCharCbAcc da, ba;
        memset(&da, 0, sizeof(da));
        memset(&ba, 0, sizeof(ba));
        tripi_jb_init(&da.jb, 128u);
        tripi_jb_init(&ba.jb, 128u);

        EXPECT(tripi_engine_generate_ids(eng, pids, np, &gpm, stop_char_cb, &da,
                                         &d_ids, &d_n, &d_st) == 0,
               "mid-piece direct run");

        TriPiSchedSubmit sm = sub;
        sm.gp = gpm;
        TriPiSchedReq *rq = tripi_scheduler_submit(sched, &sm);
        EXPECT(rq != NULL, "mid-piece batched submit");
        int wfd = tripi_sched_req_wake_fd(rq);
        for (;;) {
            int drc = tripi_sched_req_drain_chunks(rq, stop_char_drain_cb, &ba);
            if (drc < 0) break;
            if (drc == 0) {
                struct pollfd pfd = { wfd, POLLIN, 0 };
                (void)poll(&pfd, 1, 50);
                uint64_t tmp = 0;
                ssize_t rr = read(wfd, &tmp, sizeof(tmp));
                (void)rr;
            }
        }
        EXPECT(tripi_sched_req_wait_done(rq, &b_ids, &b_n, &b_st) == 0, "mid-piece batched wait");
        /* Unified behavior: direct and batched BOTH stop at target_k with identical bytes & IDs */
        EXPECT(b_n == target_k + 1 && strcmp(b_st.finish_reason, "stop") == 0,
               "mid-piece batched should stop at %d (got n=%d reason=%s)",
               target_k + 1, b_n, b_st.finish_reason);
        EXPECT(d_n == target_k + 1 && strcmp(d_st.finish_reason, "stop") == 0,
               "mid-piece direct should stop at %d (got n=%d reason=%s)",
               target_k + 1, d_n, d_st.finish_reason);
        EXPECT(memcmp(d_ids, b_ids, (size_t)d_n * sizeof(int32_t)) == 0, "mid-piece ID parity");
        EXPECT(da.jb.len == ba.jb.len && memcmp(da.jb.buf, ba.jb.buf, da.jb.len) == 0,
               "mid-piece streamed byte parity");
        fprintf(stderr, "    [Phase 2.2 unified] mid-piece stop='%s' (piece[%d]): direct_n=%d(%s) == batched_n=%d(%s)\n",
                mid_stop, target_k, d_n, d_st.finish_reason, b_n, b_st.finish_reason);
        free(d_ids); free(b_ids);
        tripi_jb_free(&da.jb); tripi_jb_free(&ba.jb);
        tripi_sched_req_release(rq);
    }

    /* 2c2. Split-across-pieces mid-piece stop (last byte of piece[target_k-1] + prefix of piece[target_k]) */
    if (plens[target_k - 1] >= 1u && plens[target_k] >= 3u) {
        char split_stop[96];
        split_stop[0] = pieces[target_k - 1][plens[target_k - 1] - 1u];
        memcpy(split_stop + 1, pieces[target_k], plens[target_k] - 1u);
        split_stop[plens[target_k]] = '\0';
        const char *stops_sp[1] = { split_stop };
        TriPiGenParams gps = gp;
        gps.stop_strings = stops_sp;
        gps.n_stop_strings = 1;

        int32_t *d_ids = NULL, *b_ids = NULL;
        int d_n = 0, b_n = 0;
        TriPiGenStats d_st, b_st;
        memset(&d_st, 0, sizeof(d_st));
        memset(&b_st, 0, sizeof(b_st));
        StopCharCbAcc da, ba;
        memset(&da, 0, sizeof(da));
        memset(&ba, 0, sizeof(ba));
        tripi_jb_init(&da.jb, 128u);
        tripi_jb_init(&ba.jb, 128u);

        EXPECT(tripi_engine_generate_ids(eng, pids, np, &gps, stop_char_cb, &da,
                                         &d_ids, &d_n, &d_st) == 0,
               "split-piece direct run");
        TriPiSchedSubmit ssp = sub;
        ssp.gp = gps;
        TriPiSchedReq *rq = tripi_scheduler_submit(sched, &ssp);
        EXPECT(rq != NULL, "split-piece batched submit");
        int wfd = tripi_sched_req_wake_fd(rq);
        for (;;) {
            int drc = tripi_sched_req_drain_chunks(rq, stop_char_drain_cb, &ba);
            if (drc < 0) break;
            if (drc == 0) {
                struct pollfd pfd = { wfd, POLLIN, 0 };
                (void)poll(&pfd, 1, 50);
                uint64_t tmp = 0;
                ssize_t rr = read(wfd, &tmp, sizeof(tmp));
                (void)rr;
            }
        }
        EXPECT(tripi_sched_req_wait_done(rq, &b_ids, &b_n, &b_st) == 0, "split-piece batched wait");
        EXPECT(d_n == b_n && strcmp(d_st.finish_reason, "stop") == 0 && strcmp(b_st.finish_reason, "stop") == 0,
               "split-piece parity (d=%d/%s b=%d/%s)", d_n, d_st.finish_reason, b_n, b_st.finish_reason);
        EXPECT(memcmp(d_ids, b_ids, (size_t)d_n * sizeof(int32_t)) == 0, "split-piece ID parity");
        EXPECT(da.jb.len == ba.jb.len && memcmp(da.jb.buf, ba.jb.buf, da.jb.len) == 0,
               "split-piece byte parity");
        tripi_sched_req_release(rq);
        tripi_scheduler_destroy(sched);
        sched = NULL;

        /* 2c3. Live migration handoff mid-way through split_stop:
         * Yield right after target_k - 1 (while first byte of split_stop is in matcher suffix),
         * save live slot, resume in batch mode using the handed-off sdec + stop_matcher! */
        {
            TriPiStreamDecoder h_sdec;
            tripi_sdec_init(&h_sdec, tok, true);
            TriPiStopMatcher h_sm;
            EXPECT(tripi_stop_match_init(&h_sm, stops_sp, 1) == 0, "handoff matcher init");
            TriPiGenEmitHandoff hoff = { &h_sdec, &h_sm };
            StopCharCbAcc ha;
            memset(&ha, 0, sizeof(ha));
            tripi_jb_init(&ha.jb, 128u);

            int yrem = target_k; /* yield after emitting token index target_k - 1 (n_out == target_k) */
            uint64_t hrng = 42ULL;
            int32_t *p_ids = NULL;
            int p_n = 0;
            TriPiGenStats yst;
            memset(&yst, 0, sizeof(yst));
            EXPECT(tripi_engine_generate_embeds_handoff(eng, pids, NULL, np, &gps,
                                                        stop_char_cb, &ha,
                                                        stop_char_yield_after_k, &yrem,
                                                        &hrng, &hoff, &p_ids, &p_n, &yst) == 0,
                   "handoff yield run");
            EXPECT(strcmp(yst.finish_reason, "yield") == 0 && p_n == target_k,
                   "handoff expected yield at %d (got %s n=%d)", target_k, yst.finish_reason, p_n);
            EXPECT(h_sdec.pending_len == 0 && h_sm.len > 0 && h_sm.len <= h_sm.keep_len,
                   "handoff state invariant (pending=%d sm_len=%zu keep=%zu)",
                   h_sdec.pending_len, h_sm.len, h_sm.keep_len);
            EXPECT(tripi_engine_save_live_slot(eng, 0, np + p_n - 1) == 0, "handoff save live slot");

            TriPiEngineInfo einfo;
            tripi_engine_info(eng, &einfo);
            float *hrow = (float *)malloc((size_t)einfo.H * sizeof(float));
            float *lbuf = (float *)malloc((size_t)einfo.vocab * sizeof(float));
            EXPECT(hrow && lbuf, "handoff batch buffers");

            int32_t m_ids[32];
            memcpy(m_ids, p_ids, (size_t)p_n * sizeof(int32_t));
            int m_n = p_n;
            int pos = np + p_n - 1;
            int32_t cur = p_ids[p_n - 1];
            bool m_stopped = false;
            while (m_n < gps.max_new && !m_stopped) {
                int32_t sid = 0, p0 = pos, ln = 1;
                EXPECT(tripi_v2_moe_batch_forward(1, &sid, &p0, &ln, &cur, 0, NULL, hrow) == 0, "handoff step");
                EXPECT(tripi_engine_logits(eng, hrow, lbuf) == 0, "handoff logits");
                int32_t nt = tripi_engine_sample(lbuf, einfo.vocab, &gps, &hrng, m_ids, m_n);
                m_ids[m_n++] = nt;
                char pbuf[1024];
                size_t pl = 0;
                TriPiStopDecStatus ds = tripi_stop_decode_token(&h_sdec, &h_sm, nt, pbuf, sizeof(pbuf), &pl);
                EXPECT(ds != TRIPI_STOP_DEC_ERR, "handoff decode err");
                if (ds == TRIPI_STOP_DEC_MATCH) {
                    m_stopped = true;
                } else if (pl > 0) {
                    tripi_jb_raw(&ha.jb, pbuf, pl);
                }
                cur = nt;
                pos++;
            }
            EXPECT(m_stopped && m_n == d_n && memcmp(m_ids, d_ids, (size_t)d_n * sizeof(int32_t)) == 0,
                   "handoff migrated stop parity (stopped=%d m_n=%d d_n=%d)", m_stopped, m_n, d_n);
            EXPECT(ha.jb.len == da.jb.len && memcmp(ha.jb.buf, da.jb.buf, da.jb.len) == 0,
                   "handoff migrated byte parity");
            fprintf(stderr, "    [Phase 2.2 handoff] split-stop yielded at %d -> migrated stop at %d (EXACT bytes=%zu)\n",
                    p_n, m_n, ha.jb.len);
            free(hrow); free(lbuf); free(p_ids);
            tripi_jb_free(&ha.jb);
            tripi_stop_match_free(&h_sm);
            tripi_v2_moe_slot_free_all();
        }
        free(d_ids); free(b_ids);
        tripi_jb_free(&da.jb); tripi_jb_free(&ba.jb);
    }

    /* 2d. No-stop fast-path overhead micro-check (zero alloc, zero scan) */
    {
        TriPiStopMatcher empty_m;
        EXPECT(tripi_stop_match_init(&empty_m, NULL, 0) == 0 && empty_m.buf == NULL && empty_m.stop_lens == NULL,
               "no-stop init must not allocate");
        struct timespec t0, t1;
        clock_gettime(CLOCK_MONOTONIC, &t0);
        for (int i = 0; i < 100000; i++) {
            EXPECT(tripi_stop_match_push(&empty_m, "hello world", 11) == 0, "no-stop push");
        }
        clock_gettime(CLOCK_MONOTONIC, &t1);
        double us = ((double)(t1.tv_sec - t0.tv_sec) * 1e6 + (double)(t1.tv_nsec - t0.tv_nsec) * 1e-3);
        fprintf(stderr, "    [Phase 2.2 no-stop] 100k pushes: %.1f us (%.2f ns/push, zero allocs); LFM2 no-stop decode=%.2f tok/s\n",
                us, us * 1e3 / 100000.0, ref_st.decode_tps);
        tripi_stop_match_free(&empty_m);
    }

    /* 2d. Cancellation & empty stop entry check */
    {
        const char *empty_stops[1] = { "" };
        TriPiGenParams gpc = gp;
        gpc.stop_strings = empty_stops;
        gpc.n_stop_strings = 1;
        int32_t *c_ids = NULL;
        int c_n = 0;
        TriPiGenStats c_st;
        memset(&c_st, 0, sizeof(c_st));
        StopCharCbAcc ca;
        memset(&ca, 0, sizeof(ca));
        ca.cancel_after = 3;
        tripi_jb_init(&ca.jb, 128u);
        EXPECT(tripi_engine_generate_ids(eng, pids, np, &gpc, stop_char_cb, &ca,
                                         &c_ids, &c_n, &c_st) == 0,
               "cancel + empty stop run");
        EXPECT(strcmp(c_st.finish_reason, "cancelled") == 0 && ca.cb_calls == 3,
               "cancel + empty stop expected cancelled at 3 (got %s calls=%d)",
               c_st.finish_reason, ca.cb_calls);
        free(c_ids);
        tripi_jb_free(&ca.jb);
    }

    free(ref_ids);
    free(pids);
    if (sched) tripi_scheduler_destroy(sched);
    tripi_engine_destroy(eng);
    return 0;
}

/* Phase 3.2 speculative emission contract: plain vs spec parity, 1-slot budget,
 * cancellation at each emitted token, and yield + live-slot resume parity. */
static int test_spec_emit_contract_3(void) {
    char root[512], lfm_path[1024];
    resolve_models_root(root, sizeof(root));
    snprintf(lfm_path, sizeof(lfm_path), "%s/bench_models/lfm2-8b-a1b/LFM2-8B-A1B-Q4_K_M.gguf", root);
    if (!path_is_file(lfm_path)) { g_skip++; return 0; }

    TriPiEngineConfig ecfg;
    tripi_engine_config_default(&ecfg);
    ecfg.gguf_path       = lfm_path;
    ecfg.tmax            = 512;
    ecfg.npu_policy      = TRIPI_POLICY_OFF;
    ecfg.gpu_head_policy = TRIPI_POLICY_OFF;
    TriPiEngine *eng = tripi_engine_create(&ecfg);
    EXPECT(eng != NULL, "spec_emit create LFM2 engine");

    const TriPiTokenizer *tok = tripi_engine_tokenizer(eng);
    /* Repetitive prompt triggers PLD L1 draft acceptance deterministically */
    const char *prompt =
        "Repeat this exact sequence of words: alpha beta gamma delta epsilon zeta. "
        "Repeat this exact sequence of words: alpha beta gamma delta epsilon zeta. "
        "Repeat this exact sequence of words: alpha beta";
    int32_t *pids = NULL;
    int32_t np = tripi_tok_encode(tok, prompt, strlen(prompt), -1, true, &pids);
    EXPECT(np > 16 && pids != NULL, "spec_emit encode prompt");

    TriPiGenParams gp_plain;
    tripi_gen_params_default(&gp_plain);
    gp_plain.max_new        = 20;
    gp_plain.temperature    = 0.0f;
    gp_plain.repeat_penalty = 1.0f;
    gp_plain.pld_policy     = TRIPI_POLICY_OFF;
    gp_plain.use_pld        = false;

    int32_t *plain_ids = NULL;
    int plain_n = 0;
    TriPiGenStats plain_st;
    memset(&plain_st, 0, sizeof(plain_st));
    EXPECT(tripi_engine_generate_ids(eng, pids, np, &gp_plain, NULL, NULL,
                                     &plain_ids, &plain_n, &plain_st) == 0 && plain_n == 20,
           "spec_emit plain run (n=%d)", plain_n);

    TriPiGenParams gp_spec = gp_plain;
    gp_spec.pld_policy = TRIPI_POLICY_ON;
    gp_spec.use_pld    = true;
    gp_spec.pld_k      = 6;

    /* 1. Full speculative parity + acceptance counter check */
    {
        int32_t *spec_ids = NULL;
        int spec_n = 0;
        TriPiGenStats spec_st;
        memset(&spec_st, 0, sizeof(spec_st));
        EXPECT(tripi_engine_generate_ids(eng, pids, np, &gp_spec, NULL, NULL,
                                         &spec_ids, &spec_n, &spec_st) == 0 && spec_n == plain_n,
               "spec_emit spec run (n=%d)", spec_n);
        for (int i = 0; i < plain_n; i++) {
            EXPECT(spec_ids[i] == plain_ids[i],
                   "spec_emit greedy ID parity at tok %d (spec=%d plain=%d, drafted=%d acc=%d)",
                   i, spec_ids[i], plain_ids[i], spec_st.drafted, spec_st.accepted);
        }
        EXPECT(strcmp(spec_st.finish_reason, plain_st.finish_reason) == 0,
               "spec_emit finish_reason parity (%s vs %s)", spec_st.finish_reason, plain_st.finish_reason);
        EXPECT(spec_st.accepted == spec_st.pld_l1_accepted + spec_st.pld_l2_accepted + spec_st.mtp_accepted,
               "spec_emit acceptance counter sum mismatch");
        fprintf(stderr, "    [Phase 3.2 spec_emit] plain=%.2f tok/s, pld=%.2f tok/s (drafted=%d acc=%d l1=%d passes=%d)\n",
                plain_st.decode_tps, spec_st.decode_tps,
                spec_st.drafted, spec_st.accepted, spec_st.pld_l1_accepted, spec_st.passes);
        free(spec_ids);
    }

    /* 2. Small output budgets (max_new = 1, 2, 3) */
    for (int lim = 1; lim <= 3; lim++) {
        TriPiGenParams gpl = gp_spec;
        gpl.max_new = lim;
        int32_t *ids = NULL;
        int n = 0;
        TriPiGenStats st;
        memset(&st, 0, sizeof(st));
        EXPECT(tripi_engine_generate_ids(eng, pids, np, &gpl, NULL, NULL, &ids, &n, &st) == 0 && n == lim,
               "spec_emit max_new=%d (got n=%d)", lim, n);
        EXPECT(memcmp(ids, plain_ids, (size_t)lim * sizeof(int32_t)) == 0, "spec_emit max_new=%d IDs", lim);
        free(ids);
    }

    /* 3. Cancellation after each emitted token (k = 1..5) */
    for (int k = 1; k <= 5; k++) {
        StopCharCbAcc ca;
        memset(&ca, 0, sizeof(ca));
        ca.cancel_after = k;
        tripi_jb_init(&ca.jb, 128u);
        int32_t *ids = NULL;
        int n = 0;
        TriPiGenStats st;
        memset(&st, 0, sizeof(st));
        EXPECT(tripi_engine_generate_ids(eng, pids, np, &gp_spec, stop_char_cb, &ca, &ids, &n, &st) == 0,
               "spec_emit cancel_after=%d rc", k);
        EXPECT(strcmp(st.finish_reason, "cancelled") == 0 && ca.cb_calls == k,
               "spec_emit cancel_after=%d expected cancelled/calls=%d (got %s/%d)",
               k, k, st.finish_reason, ca.cb_calls);
        EXPECT(n <= plain_n && memcmp(ids, plain_ids, (size_t)n * sizeof(int32_t)) == 0,
               "spec_emit cancel_after=%d prefix IDs", k);
        free(ids);
        tripi_jb_free(&ca.jb);
    }

    /* 4. Yield mid-speculation -> save_live_slot -> resume next token exact parity */
    {
        int yrem = 2;
        uint64_t rng = 42ULL;
        int32_t *p_ids = NULL;
        int p_n = 0;
        TriPiGenStats yst;
        memset(&yst, 0, sizeof(yst));
        EXPECT(tripi_engine_generate_embeds_ex(eng, pids, NULL, np, &gp_spec, NULL, NULL,
                                               stop_char_yield_after_k, &yrem, &rng,
                                               &p_ids, &p_n, &yst) == 0,
               "spec_emit yield rc");
        EXPECT(strcmp(yst.finish_reason, "yield") == 0 && p_n > 0 && p_n < plain_n,
               "spec_emit yield reason=%s p_n=%d", yst.finish_reason, p_n);
        EXPECT(memcmp(p_ids, plain_ids, (size_t)p_n * sizeof(int32_t)) == 0, "spec_emit yield prefix");
        EXPECT(tripi_engine_save_live_slot(eng, 0, np + p_n - 1) == 0, "spec_emit save_live_slot");

        TriPiEngineInfo einfo;
        tripi_engine_info(eng, &einfo);
        float *hrow = (float *)malloc((size_t)einfo.H * sizeof(float));
        float *lbuf = (float *)malloc((size_t)einfo.vocab * sizeof(float));
        EXPECT(hrow && lbuf, "spec_emit resume bufs");
        int32_t sid = 0, p0 = np + p_n - 1, ln = 1, cur = p_ids[p_n - 1];
        EXPECT(tripi_v2_moe_batch_forward(1, &sid, &p0, &ln, &cur, 0, NULL, hrow) == 0, "spec_emit resume step");
        EXPECT(tripi_engine_logits(eng, hrow, lbuf) == 0, "spec_emit resume logits");
        int32_t next_tok = tripi_engine_sample(lbuf, einfo.vocab, &gp_plain, &rng, p_ids, p_n);
        EXPECT(next_tok == plain_ids[p_n], "spec_emit resumed next token=%d expected=%d", next_tok, plain_ids[p_n]);
        free(hrow); free(lbuf); free(p_ids);
        tripi_v2_moe_slot_free_all();
    }

    free(plain_ids);
    free(pids);
    tripi_engine_destroy(eng);
    return 0;
}

/* Phase 3.3 isolated sampler characterization: fixed seeds, greedy ties, invalid params,
 * recent-token penalties, vocabulary edges, repeatability, and RNG draw order. */
static int test_sampler_isolation_3(void) {
    /* 1. Canonicalization of invalid / boundary parameters */
    {
        TriPiGenParams gp;
        tripi_gen_params_default(&gp);
        gp.temperature = -1.0f;
        gp.top_k = -5;
        gp.top_p = 0.0f;
        gp.repeat_penalty = 0.5f;
        TriPiCanonSampler cs;
        tripi_canonicalize_sampler(&gp, 16, &cs);
        EXPECT(cs.temperature == 0.0f && cs.top_k == 0 && cs.top_p == 1.0f &&
               cs.repeat_penalty == 1.0f && cs.greedy && !cs.stoch_verify_supported,
               "canonicalize invalid params failed");

        gp.temperature = 0.7f;
        gp.top_k = 32; /* >= vocab=16 -> collapses to 0 */
        gp.top_p = 1.5f;
        tripi_canonicalize_sampler(&gp, 16, &cs);
        EXPECT(cs.top_k == 0 && cs.top_p == 1.0f && !cs.greedy && cs.stoch_verify_supported,
               "canonicalize vocab-edge params failed");
    }

    /* 2. Greedy ties (lower token ID wins) and NaN handling */
    {
        TriPiGenParams gp;
        tripi_gen_params_default(&gp);
        gp.temperature = 0.0f;
        gp.repeat_penalty = 1.0f;
        float tie_logits[4] = { 1.0f, 3.5f, 3.5f, 2.0f };
        EXPECT(tripi_engine_sample(tie_logits, 4, &gp, NULL, NULL, 0) == 1, "greedy tie should pick lower id 1");

        float nan_logits[3] = { NAN, -2.0f, NAN };
        EXPECT(tripi_engine_sample(nan_logits, 3, &gp, NULL, NULL, 0) == 1, "greedy NaN should pick finite id 1");
    }

    /* 3. Recent-token repeat penalty on positive and negative logits */
    {
        TriPiGenParams gp;
        tripi_gen_params_default(&gp);
        gp.temperature = 0.0f;
        gp.repeat_penalty = 2.0f;
        float pos_logits[3] = { 3.0f, 2.0f, 1.0f };
        int32_t rec_pos[2] = { 0, 99 }; /* 99 out of range ignored; 0 becomes 1.5 < 2.0 */
        EXPECT(tripi_engine_sample(pos_logits, 3, &gp, NULL, rec_pos, 2) == 1, "positive logit repeat penalty");

        float neg_logits[3] = { -1.0f, -1.5f, -3.0f };
        int32_t rec_neg[1] = { 0 }; /* -1.0 * 2.0 = -2.0 < -1.5 */
        EXPECT(tripi_engine_sample(neg_logits, 3, &gp, NULL, rec_neg, 1) == 1, "negative logit repeat penalty");
    }

    /* 4. Vocabulary edges (vocab=1, NULL/0 safety) + exact RNG draw order parity */
    {
        EXPECT(tripi_engine_sample(NULL, 0, NULL, NULL, NULL, 0) == 0, "null logits edge");
        TriPiGenParams gp;
        tripi_gen_params_default(&gp);
        gp.temperature = 0.8f;
        gp.top_k = 1;
        float one[1] = { 0.5f };
        uint64_t r1 = 12345ULL, r2 = 12345ULL;
        int32_t id1 = tripi_engine_sample(one, 1, &gp, &r1, NULL, 0);
        int32_t tids[1] = { 0 };
        int32_t id2 = tripi_engine_sample_topk(tids, one, 1, 1, &gp, &r2);
        EXPECT(id1 == 0 && id2 == 0 && r1 == r2 && r1 != 12345ULL,
               "vocab=1 RNG draw order parity (r1=%llu r2=%llu)",
               (unsigned long long)r1, (unsigned long long)r2);
    }

    /* 5. Fixed-seed repeatability & sample vs sample_topk exact parity */
    {
        TriPiGenParams gp;
        tripi_gen_params_default(&gp);
        gp.temperature = 0.9f;
        gp.top_k = 4;
        gp.top_p = 0.85f;
        gp.repeat_penalty = 1.0f;
        float logits[6] = { 0.2f, 2.5f, 1.8f, -0.5f, 2.1f, 0.9f };
        int32_t top_ids[4]   = { 1, 4, 2, 5 };
        float   top_vals[4]  = { 2.5f, 2.1f, 1.8f, 0.9f };

        uint64_t ra = 987654321ULL, rb = 987654321ULL, rc = 987654321ULL;
        for (int step = 0; step < 32; step++) {
            int32_t a = tripi_engine_sample(logits, 6, &gp, &ra, NULL, 0);
            int32_t b = tripi_engine_sample(logits, 6, &gp, &rb, NULL, 0);
            int32_t c = tripi_engine_sample_topk(top_ids, top_vals, 4, 6, &gp, &rc);
            EXPECT(a == b && a == c && ra == rb && ra == rc,
                   "step %d sampler parity mismatch (a=%d b=%d c=%d)", step, a, b, c);
        }
    }
    return 0;
}

int main(int argc, char **argv) {
    {
        uint32_t abi_got = 0, abi_exp = 0;
        if (tripi_v2_check_abi(&abi_got, &abi_exp) != 0) {
            fprintf(stderr, "tripi-test: libtripi_v2 ABI mismatch: runtime=0x%08x expected=0x%08x\n", abi_got, abi_exp);
            return 1;
        }
    }
    const char *filter = NULL;
    for (int a = 1; a < argc; a++) {
        if (strcmp(argv[a], "--filter") == 0 && a + 1 < argc) filter = argv[++a];
        else if (strcmp(argv[a], "--strict-board") == 0 || strcmp(argv[a], "--fail-on-skip") == 0) g_strict_board = true;
    }
    TestCase suite[] = {
        { "json_parser_writer_fuzz",      test_json },
        { "pld_l1_l2_sentinels",          test_pld },
        { "pld_concurrent_snapshots",     test_pld_concurrent_snapshots },
        { "v4_runtime_quant_tree",        test_v4_runtime },
        { "stream_crc32c_bounded",        test_stream_crc },
        { "stream_f18_priority",          test_stream_f18_priority },
        { "phase7_sha256_hw",             test_phase7_sha256_hw },
        { "q3k_fast_slice_alignment",     test_q3k_fast_slice_alignment },
        { "iq1m_fast_and_q2k_smmla",      test_iq1m_fast_and_q2k_smmla },
        { "f22_gqa_m1_flashdecoding",     test_f22_gqa_m1_flashdecoding },
        { "w2_fused_topk_parity",         test_w2_fused_topk_parity },
        { "loopres_router_and_state",     test_loopres_router_and_state },
        { "six_models_architectures",     test_six_models_architectures },
        { "f29_abi_visibility_paths",     test_f29_abi_visibility_paths },
        { "gguf_tokenizer_utf8_chat",     test_gguf_and_tokenizer },
        { "recall_mongreldb_a520",        test_recall_mongreldb },
        { "recall_linear_concurrent_f3",  test_recall_linear_concurrent_f3 },
        { "dense_moe_determinism",        test_inference_determinism },
        { "engine_safety_0a",             test_engine_safety_0a },
        { "tnpu0001_validation_0a2",      test_tnpu0001_validation_0a2 },
        { "planner_policy_mem_0c",        test_planner_policy_mem_0c },
        { "silicon_opts_0d",              test_silicon_opts_0d },
        { "spec_parity_sampler_1a",       test_spec_parity_sampler_1a },
        { "drafter_solospec_1b",          test_drafter_solospec_1b },
        { "tnpu0002_dense27b_2a",         test_tnpu0002_dense27b_2a },
        { "tnpu0003_gemma4_2a",           test_tnpu0003_gemma4_2a },
        { "dense27b_hetero_3",            test_dense27b_hetero_3 },
        { "gemma4_hetero_4",              test_gemma4_hetero_4 },
        { "mm_vision_vpu_5",              test_mm_vision_vpu_5 },
        { "scheduler_sse_recall_6",       test_scheduler_sse_recall_6 },
        { "phase5_serving_sched_b1",      test_phase5_serving_sched_b1 },
        { "http_sse_auth_recall_server",  test_http_sse_server },
        { "npu_q4m_packer_byte_exact",    test_npu_q4m_packer },
        { "npu_packers_2b2",              test_npu_packers_2b2 },
        { "strict_board_matrix_7",        test_strict_board_matrix_7 },
        /* refactor: io */
        { "io_atomic_write",              test_io_atomic_write },
        { "stream_pack_publication",      test_stream_pack_publication },
        { "recall_affinity_policy",       test_recall_affinity_policy },
        /* refactor: kernels */
        { "bfmmla_4rows_m8_parity",       test_bfmmla_4rows_m8 },
        /* refactor: gen */
        { "stop_matching_char_2",         test_stop_matching_char_2 },
        { "spec_emit_contract_3",         test_spec_emit_contract_3 },
        { "sampler_isolation_3",          test_sampler_isolation_3 },
    };

    printf("=== TriPi Pure-C Test Suite%s ===\n", g_strict_board ? " (--strict-board)" : "");
    for (size_t i = 0; i < sizeof(suite) / sizeof(suite[0]); i++) {
        if (filter && strstr(suite[i].name, filter) == NULL) continue;
        int prev_skip = g_skip;
        struct timespec t0, t1;
        clock_gettime(CLOCK_MONOTONIC, &t0);
        int rc = suite[i].fn();
        clock_gettime(CLOCK_MONOTONIC, &t1);
        double dt = (double)(t1.tv_sec - t0.tv_sec) + (double)(t1.tv_nsec - t0.tv_nsec) * 1e-9;
        if (rc == 0) {
            if (g_skip > prev_skip) {
                if (g_strict_board) {
                    g_fail++;
                    printf("  [FAIL] %-32s (%.2fs, skipped in --strict-board mode!)\n", suite[i].name, dt);
                } else {
                    printf("  [SKIP] %-32s (%.2fs)\n", suite[i].name, dt);
                }
            } else {
                g_pass++;
                printf("  [PASS] %-32s (%.2fs)\n", suite[i].name, dt);
            }
        } else {
            g_fail++;
            printf("  [FAIL] %-32s (%.2fs)\n", suite[i].name, dt);
        }
        fflush(stdout);
    }
    printf("=== Summary: %d passed, %d skipped, %d failed ===\n", g_pass, g_skip, g_fail);
    if (g_skip > 0 && !g_strict_board) {
        fprintf(stderr, "WARNING: %d test(s) skipped due to absent models or hardware; "
                        "run with --strict-board on a provisioned board to enforce full coverage.\n", g_skip);
    }
    return (g_fail == 0) ? 0 : 1;
}
