/*
 * test_serving.c - Continuous-batching scheduler, SSE streaming, and HTTP server subprocess tests.
 */
#define _GNU_SOURCE

#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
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

#include "tripi_engine_c.h"
#include "tripi_json.h"
#include "tripi_pld.h"
#include "tripi_recall_plan.h"
#include "tripi_scheduler.h"
#include "tripi_tokenizer.h"
#include "tripi_v4_families.h"
#include "test_harness.h"

struct TriPiV4Moe *tripi_engine_v4_moe(TriPiEngine *eng);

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

int test_http_sse_server(void) {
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
            "--shutdown-grace-ms", "2000",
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
    if (!ready || strstr(resp, "\"status\":\"ok\"") == NULL || strstr(resp, "\"engine\"") != NULL) {
        fprintf(stderr, "  [FAIL] unauthenticated /health did not return minimal liveness (ready=%d)\n", ready ? 1 : 0);
        rc = -1;
        goto cleanup;
    }

    /* 0b. Authenticated /health exposes full engine metadata */
    if (http_exchange(port, "GET /health HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer secret123\r\n\r\n",
                      resp, sizeof(resp), &status) <= 0 ||
        status != 200 || strstr(resp, "\"engine\":\"tripi-pure-c\"") == NULL) {
        fprintf(stderr, "  [FAIL] authenticated /health did not return engine metadata (status=%d)\n", status);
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
    {
        int wstatus = 0;
        int stop_rc = test_stop_server_safe(pid, "tripi-server(http_sse)", 5000, 3000, &wstatus, NULL);
        if (stop_rc < 0) {
            rc = -1;
        } else if (rc == 0 && stop_rc != 0) {
            fprintf(stderr, "  [FAIL] tripi-server did not exit cleanly on SIGTERM/SIGINT (wstatus=%d)\n", wstatus);
            rc = -1;
        }
    }
    char cmd[256];
    snprintf(cmd, sizeof(cmd), "rm -rf %s", recall_dir);
    (void)system(cmd);
    return rc;
}
/* ============================================================================
 * Milestone 6: Continuous Batching (B=1..8), Split-Prefix, Backpressured SSE,
 *              ToolOutputArchive, UTF-8 Coords, HNSW Recall & tripi-index
 * ============================================================================ */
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

int test_scheduler_sse_recall_6(void) {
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

        /* Pure-C build/tripi-index CLI smoke test + sidecar reopen, auto-embed_dim, rerank & corruption fallback */
        mkdir(src_dir, 0755);
        char fpath[320];
        snprintf(fpath, sizeof(fpath), "%s/kernel_notes.md", src_dir);
        FILE *fp = fopen(fpath, "wb");
        EXPECT(fp != NULL, "create index fixture");
        fprintf(fp, "# Notes\nThe Zhouyi V3 scheduler key is ZV3_INDEX_OK_616.\n");
        fclose(fp);

        snprintf(fpath, sizeof(fpath), "%s/aaa_caller.c", src_dir);
        fp = fopen(fpath, "wb");
        EXPECT(fp != NULL, "create distractor caller fixture");
        fprintf(fp, "/* Caller file */\nvoid call_snap(const char *p, size_t n) { tripi_utf8_snap_boundary(p, n, 4); }\n");
        fclose(fp);

        snprintf(fpath, sizeof(fpath), "%s/csrc_utf8_helper.c", src_dir);
        fp = fopen(fpath, "wb");
        EXPECT(fp != NULL, "create utf8 helper fixture");
        fprintf(fp,
            "/* Helper that snaps a byte offset to a valid UTF-8 codepoint boundary */\n"
            "size_t tripi_utf8_snap_boundary(const char *s, size_t byte_len, size_t byte_off) {\n"
            "    while (byte_off > 0 && ((unsigned char)s[byte_off] & 0xC0u) == 0x80u) byte_off--;\n"
            "    return byte_off;\n"
            "}\n");
        fclose(fp);

        char idx_bin[1280];
        test_resolve_bin("tripi-index", idx_bin, sizeof(idx_bin));
        EXPECT(path_is_file(idx_bin), "tripi-index binary missing next to tripi-test");
        const char *idx_argv[] = {
            idx_bin, "--out", idx_db, "--overwrite", "--embed-dim", "128", "--json", src_dir, NULL
        };
        EXPECT(run_argv_ok(idx_argv, NULL) == 0, "tripi-index CLI failed");
        char cmd[1024];
        /* Reopen with embed_dim=0 to verify sidecar auto-adopts persisted embed_dim=128 & ChunkMeta! */
        TriPiRecallStore *irs = tripi_recall_store_open_ex(idx_db, NULL, NULL, false, 0, NULL);
        EXPECT(irs != NULL && tripi_recall_store_chunk_count(irs) >= 3, "reopen tripi-index store");
        EXPECT(tripi_recall_store_embed_dim(irs) == 128,
               "expected sidecar auto-adopted embed_dim=128, got %d", tripi_recall_store_embed_dim(irs));
        EXPECT(tripi_recall_store_query(irs, "ZV3_INDEX_OK_616", 16, 2, true, &hits, &nh) == 0 && nh >= 1 &&
               strstr(hits[0].doc_id, "kernel_notes.md") != NULL &&
               hits[0].src_line_start >= 1 && hits[0].src_byte_end > hits[0].src_byte_start &&
               strstr(hits[0].text, "kernel_notes.md") != NULL,
               "tripi-index reopened metadata / recall miss (doc=%s ls=%d b0=%lld b1=%lld)",
               nh >= 1 ? hits[0].doc_id : "", nh >= 1 ? hits[0].src_line_start : 0,
               nh >= 1 ? (long long)hits[0].src_byte_start : 0LL,
               nh >= 1 ? (long long)hits[0].src_byte_end : 0LL);
        tripi_recall_hits_free(hits, nh);

        /* Multi-term symbol query must rank definition chunk (csrc_utf8_helper.c) above earlier caller */
        const char *mq = "tripi_utf8_snap_boundary byte_off";
        EXPECT(tripi_recall_store_query(irs, mq, strlen(mq), 4, true, &hits, &nh) == 0 && nh >= 1 &&
               strstr(hits[0].doc_id, "csrc_utf8_helper.c") != NULL,
               "multi-term symbol rerank miss (top0=%s)", nh >= 1 ? hits[0].doc_id : "");
        tripi_recall_hits_free(hits, nh);

        /* Natural-language query (allow_fm=false) must match snake_case/UTF-8 via sub-token sparse+HNSW */
        const char *nlq = "snaps a byte offset to a valid UTF-8 boundary";
        EXPECT(tripi_recall_store_query(irs, nlq, strlen(nlq), 2, false, &hits, &nh) == 0 && nh >= 1 &&
               ((strstr(hits[0].doc_id, "csrc_utf8_helper.c") != NULL) ||
                (nh >= 2 && strstr(hits[1].doc_id, "csrc_utf8_helper.c") != NULL)),
               "NL sub-token sparse+HNSW recall miss (nh=%d top0=%s)", nh, nh >= 1 ? hits[0].doc_id : "");
        tripi_recall_hits_free(hits, nh);
        /* Incremental indexing & tombstone verification (TRM1 v2 sidecar) */
        TriPiRecallIndexStats ist;
        memset(&ist, 0, sizeof(ist));
        EXPECT(tripi_recall_store_index_path(irs, src_dir, NULL, NULL, 1200, 200, 1024u * 1024u,
                                             true, true, false, &ist) == 0 &&
               ist.files_unchanged == 3 && ist.files_indexed == 0 && ist.files_deleted == 0,
               "unchanged incremental index expected 3 unchanged / 0 indexed (got unch=%llu idx=%llu del=%llu)",
               (unsigned long long)ist.files_unchanged, (unsigned long long)ist.files_indexed,
               (unsigned long long)ist.files_deleted);

        /* Modify kernel_notes.md -> must tombstone old key & index new key */
        snprintf(fpath, sizeof(fpath), "%s/kernel_notes.md", src_dir);
        fp = fopen(fpath, "wb");
        EXPECT(fp != NULL, "rewrite kernel_notes.md");
        fprintf(fp, "# Notes v2\nThe updated Zhouyi V3 scheduler key is ZV3_UPDATED_999.\n");
        fclose(fp);
        EXPECT(tripi_recall_store_index_path(irs, src_dir, NULL, NULL, 1200, 200, 1024u * 1024u,
                                             true, true, false, &ist) == 0 &&
               ist.files_indexed == 1 && ist.files_unchanged == 2,
               "modified incremental index expected 1 indexed / 2 unchanged (got idx=%llu unch=%llu)",
               (unsigned long long)ist.files_indexed, (unsigned long long)ist.files_unchanged);
        /* Old tombstoned key must NOT be returned; new key must be returned */
        EXPECT(tripi_recall_store_query(irs, "ZV3_INDEX_OK_616", 16, 2, true, &hits, &nh) == 0 && nh == 0,
               "tombstoned key ZV3_INDEX_OK_616 should not appear (nh=%d)", nh);
        tripi_recall_hits_free(hits, nh);
        EXPECT(tripi_recall_store_query(irs, "ZV3_UPDATED_999", 15, 2, true, &hits, &nh) == 0 && nh >= 1 &&
               strstr(hits[0].doc_id, "kernel_notes.md") != NULL &&
               hits[0].relevance_score >= TRIPI_RECALL_DEFAULT_MIN_SCORE,
               "updated key ZV3_UPDATED_999 miss (nh=%d score=%.2f)", nh, nh >= 1 ? hits[0].relevance_score : 0.0);
        tripi_recall_hits_free(hits, nh);

        /* Delete aaa_caller.c -> prune_missing must tombstone it & persist across reopen */
        snprintf(fpath, sizeof(fpath), "%s/aaa_caller.c", src_dir);
        unlink(fpath);
        EXPECT(tripi_recall_store_index_path(irs, src_dir, NULL, NULL, 1200, 200, 1024u * 1024u,
                                             true, true, false, &ist) == 0 &&
               ist.files_deleted == 1,
               "expected 1 deleted file on prune (got %llu)", (unsigned long long)ist.files_deleted);
        tripi_recall_store_close(irs);

        /* Reopen v2 sidecar and confirm tombstones persisted */
        irs = tripi_recall_store_open_ex(idx_db, NULL, NULL, false, 0, NULL);
        EXPECT(irs != NULL && tripi_recall_store_embed_dim(irs) == 128, "reopen v2 sidecar after tombstone");
        EXPECT(tripi_recall_store_query(irs, "ZV3_INDEX_OK_616", 16, 2, true, &hits, &nh) == 0 && nh == 0,
               "tombstone did not persist across reopen (nh=%d)", nh);
        tripi_recall_hits_free(hits, nh);
        EXPECT(tripi_recall_store_query(irs, "ZV3_UPDATED_999", 15, 2, true, &hits, &nh) == 0 && nh >= 1 &&
               strstr(hits[0].doc_id, "kernel_notes.md") != NULL,
               "updated doc lost across v2 reopen");
        tripi_recall_hits_free(hits, nh);
        tripi_recall_store_close(irs);

        /* Corrupt sidecar checksum -> must reject cleanly without crash and still recover doc_id via header fallback */
        char meta_path[320];
        snprintf(meta_path, sizeof(meta_path), "%s/tripi_recall_meta.bin", idx_db);
        FILE *mfp = fopen(meta_path, "r+b");
        EXPECT(mfp != NULL, "sidecar tripi_recall_meta.bin missing");
        if (mfp) {
            fseek(mfp, 72, SEEK_SET);
            int b = fgetc(mfp);
            fseek(mfp, 72, SEEK_SET);
            fputc(b ^ 0xFF, mfp);
            fclose(mfp);
        }
        irs = tripi_recall_store_open_ex(idx_db, NULL, NULL, false, 128, NULL);
        EXPECT(irs != NULL, "reopen after corrupt sidecar should not fail");
        EXPECT(tripi_recall_store_query(irs, "ZV3_UPDATED_999", 15, 2, true, &hits, &nh) == 0 && nh >= 1 &&
               strstr(hits[0].doc_id, "kernel_notes.md") != NULL && hits[0].src_line_start >= 1,
               "header fallback failed after corrupt sidecar (doc=%s ls=%d)",
               nh >= 1 ? hits[0].doc_id : "", nh >= 1 ? hits[0].src_line_start : 0);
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
                  "--model-name", "ernie",
                  "--port", port_s,
                  "--tmax", "512",
                  "--threads", "6",
                  "--recall-dir", rdir,
                  "--recall-overwrite",
                  "--recall-embed-dim", "128",
                  "--sse-high-water", "32",
                  "--sse-hard-water", "96",
                  "--sse-stall-ms", "300",
                  "--shutdown-grace-ms", "2000",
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

        /* Verify clean SIGTERM exit while incomplete-HTTP + stalled-SSE connections are still open!
         * Safe teardown: TERM -> bounded grace (5s) -> INT -> bounded second wait (3s).
         * NEVER escalate to SIGKILL against a potentially GPU-active server process. */
        int wstatus = 0;
        double shutdown_ms = 0.0;
        int stop_rc = test_stop_server_safe(pid, "tripi-server(m6)", 5000, 3000, &wstatus, &shutdown_ms);
        if (inc_fd >= 0) close(inc_fd);
        if (sse_fd >= 0) close(sse_fd);
        if (stop_rc < 0) {
            fprintf(stderr, "  [FAIL] tripi-server (pid=%ld) hung with incomplete-HTTP + blocked-SSE; left running (board-unsafe)\n",
                    (long)pid);
            rc = -1;
        } else if (stop_rc != 0) {
            fprintf(stderr, "  [FAIL] tripi-server non-zero exit on SIGTERM/SIGINT (wstatus=%d)\n", wstatus);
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
        if (test_stop_server_safe(pid, "tripi-server(m6_cleanup)", 5000, 3000, NULL, NULL) < 0) {
            rc = -1;
        }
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

int test_phase5_serving_sched_b1(void) {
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
        EXPECT(tripi_engine_bind_context(eng) == 0, "p5 bind context");
        TriPiV4Moe *m = tripi_engine_v4_moe(eng);
        EXPECT(m != NULL, "p5 v4_moe handle");
        while (cur_n < 12) {
            int32_t sid = 0, p0 = pos, ln = 1;
            EXPECT(tripi_v4_moe_batch_forward(m, 1, &sid, &p0, &ln, &cur, 0, NULL, hrow) == 0, "p5 cont step");
            EXPECT(tripi_engine_logits(eng, hrow, lbuf) == 0, "p5 cont logits");
            int32_t nt = tripi_engine_sample(lbuf, einfo.vocab, &gp_s, &rng, merged, cur_n);
            merged[cur_n++] = nt;
            cur = nt;
            pos++;
        }
        EXPECT(memcmp(merged, full_ids, 12u * sizeof(int32_t)) == 0,
               "p5 seeded stochastic migration RNG parity mismatch");
        free(hrow); free(lbuf); free(part_ids); free(full_ids);
        tripi_v4_moe_slot_free_all(m);
        tripi_engine_unbind_context(eng);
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
