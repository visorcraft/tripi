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
#include "../tests/test_harness.h"

static int g_pass = 0;
static int g_fail = 0;
int        g_skip = 0;
bool       g_strict_board = false;

bool path_is_file(const char *p) {
    struct stat st;
    return (p && stat(p, &st) == 0 && S_ISREG(st.st_mode));
}

const char *test_resolve_bin(const char *name, char *buf, size_t cap) {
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
int run_argv_wait(const char *const argv[], const char *stderr_path) {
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

int run_argv_ok(const char *const argv[], const char *stderr_path) {
    int st = run_argv_wait(argv, stderr_path);
    return (st >= 0 && WIFEXITED(st) && WEXITSTATUS(st) == 0) ? 0 : -1;
}

bool path_is_dir(const char *p) {
    struct stat st;
    return (p && stat(p, &st) == 0 && S_ISDIR(st.st_mode));
}

void resolve_models_root(char *out, size_t cap) {
    const char *env = getenv("TRIPI_MODELS_DIR");
    if (env && env[0]) { snprintf(out, cap, "%s", env); return; }
    const char *home = getenv("HOME");
    snprintf(out, cap, "%s/ai_models", home ? home : ".");
}

bool file_contains_str(const char *path, const char *needle) {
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
