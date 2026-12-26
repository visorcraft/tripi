/*
 * test_ollama_hub_unit.c - Host ASan+UBSan+LSan AND TSan verification suite for S8:
 *   Admin-only content-addressed Ollama blob store (backed by H7), atomic manifest
 *   store & crash-safe restart recovery, local /api/create /api/copy /api/delete
 *   (shared-blob refcounts, live TriPiModelManager lease 409 protection, atomic
 *   catalog rollback, S7 LoRA adapter gating), optional authenticated remote hub
 *   (/api/pull, /api/push via injectable TriPiHubTransportOps), HTTP socketpair
 *   integration with H2 TriPiAuth, and concurrent multi-threaded TSan stress.
 */
#define _GNU_SOURCE

#include <arpa/inet.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <netinet/in.h>
#include <poll.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "tripi_auth.h"
#include "tripi_hash.h"
#include "tripi_json.h"
#include "tripi_lora_registry.h"
#include "tripi_model_manager.h"
#include "tripi_ollama_hub.h"
#include "tripi_server_http.h"

#define CHECK(cond) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        return 1; \
    } \
} while (0)

#define CHECK_MSG(cond, fmt, ...) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL %s:%d: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
        return 1; \
    } \
} while (0)

/* ============================================================================
 * Utilities: Temp Dirs, RSS Probe, SHA-256 Digest Helpers, Principals
 * ============================================================================ */

static void rm_rf(const char *path) {
    struct stat sb;
    if (lstat(path, &sb) != 0) return;
    if (S_ISDIR(sb.st_mode)) {
        DIR *dp = opendir(path);
        if (dp) {
            struct dirent *de;
            while ((de = readdir(dp)) != NULL) {
                if (strcmp(de->d_name, ".") == 0 || strcmp(de->d_name, "..") == 0) continue;
                char child[1024];
                int n = snprintf(child, sizeof(child), "%s/%s", path, de->d_name);
                if (n > 0 && (size_t)n < sizeof(child)) rm_rf(child);
            }
            closedir(dp);
        }
        (void)rmdir(path);
    } else {
        (void)unlink(path);
    }
}

static bool file_exists(const char *path) {
    struct stat sb;
    return lstat(path, &sb) == 0 && S_ISREG(sb.st_mode);
}

static size_t count_dir_entries(const char *dir) {
    DIR *dp = opendir(dir);
    if (!dp) return 0u;
    size_t cnt = 0u;
    struct dirent *de;
    while ((de = readdir(dp)) != NULL) {
        if (strcmp(de->d_name, ".") == 0 || strcmp(de->d_name, "..") == 0) continue;
        cnt++;
    }
    closedir(dp);
    return cnt;
}

static uint64_t read_self_rss_bytes(void) {
    int fd = open("/proc/self/statm", O_RDONLY | O_CLOEXEC);
    if (fd < 0) return 0u;
    char buf[128];
    ssize_t n = read(fd, buf, sizeof(buf) - 1u);
    close(fd);
    if (n <= 0) return 0u;
    buf[n] = '\0';
    char *p = buf;
    (void)strtoull(p, &p, 10);
    unsigned long long resident = strtoull(p, NULL, 10);
    long ps = sysconf(_SC_PAGESIZE);
    return (uint64_t)resident * (uint64_t)(ps > 0 ? ps : 4096L);
}

static void compute_digest_str(const void *data, size_t len, char out[TRIPI_HUB_DIGEST_BUF]) {
    char hex[TRIPI_SHA256_HEX];
    tripi_sha256_bytes_hex(data, len, hex);
    snprintf(out, TRIPI_HUB_DIGEST_BUF, "sha256:%s", hex);
}

static TriPiAuthPrincipal make_principal(TriPiAuthMode mode, bool auth,
                                         TriPiAuthScopes scopes, const char *tenant) {
    TriPiAuthPrincipal p;
    memset(&p, 0, sizeof(p));
    p.mode = mode;
    p.authenticated = auth;
    p.scopes = scopes;
    if (tenant) snprintf(p.tenant_id, sizeof(p.tenant_id), "%s", tenant);
    return p;
}

static int upload_bytes_helper(TriPiOllamaHub *hub, const TriPiAuthPrincipal *admin,
                               const void *data, size_t len,
                               char out_digest[TRIPI_HUB_DIGEST_BUF],
                               TriPiHubBlobInfo *out_info) {
    compute_digest_str(data, len, out_digest);
    TriPiOllamaBlobSession *sess = NULL;
    char err[256] = {0};
    TriPiHubError rc = tripi_ollama_hub_blob_begin(
        hub, admin, out_digest, TRIPI_UPLOAD_FRAMING_FIXED,
        (uint64_t)len, true, 0u, &sess, err, sizeof(err));
    if (rc != TRIPI_HUB_OK || !sess) {
        fprintf(stderr, "upload_bytes_helper begin failed: %d (%s)\n", (int)rc, err);
        return -1;
    }
    if (len > 0u) {
        rc = tripi_ollama_hub_blob_write(sess, data, len, err, sizeof(err));
        if (rc != TRIPI_HUB_OK) {
            tripi_ollama_hub_blob_abort(sess);
            tripi_ollama_hub_blob_session_destroy(sess);
            fprintf(stderr, "upload_bytes_helper write failed: %d (%s)\n", (int)rc, err);
            return -1;
        }
    }
    rc = tripi_ollama_hub_blob_commit(sess, out_info, err, sizeof(err));
    tripi_ollama_hub_blob_session_destroy(sess);
    if (rc != TRIPI_HUB_OK) {
        fprintf(stderr, "upload_bytes_helper commit failed: %d (%s)\n", (int)rc, err);
        return -1;
    }
    return 0;
}

/* ============================================================================
 * Test 1: Auth Matrix (401/403/503) & Strict Digest/Path/Name Validation
 * ============================================================================ */

static int test_auth_and_validators(void) {
    char tmp_dir[] = "/tmp/tripi_s8_t1.XXXXXX";
    CHECK(mkdtemp(tmp_dir) != NULL);

    /* Strict lowercase digest validation */
    const char *good_dig = "sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    const char *upper_dig = "sha256:0123456789ABCDEF0123456789abcdef0123456789abcdef0123456789abcdef";
    const char *no_pfx = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    const char *trav_dig = "../sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    uint8_t raw[32];
    char hex[65];

    CHECK(tripi_ollama_hub_validate_digest(good_dig, strlen(good_dig), raw, hex) == TRIPI_HUB_OK);
    CHECK(strcmp(hex, good_dig + 7) == 0);
    CHECK(tripi_ollama_hub_validate_digest(upper_dig, strlen(upper_dig), NULL, NULL) == TRIPI_HUB_ERR_INVALID_ARG);
    CHECK(tripi_ollama_hub_validate_digest(no_pfx, strlen(no_pfx), NULL, NULL) == TRIPI_HUB_ERR_INVALID_ARG);
    CHECK(tripi_ollama_hub_validate_digest(trav_dig, strlen(trav_dig), NULL, NULL) == TRIPI_HUB_ERR_INVALID_ARG);
    CHECK(tripi_ollama_hub_validate_digest("sha256:short", 12u, NULL, NULL) == TRIPI_HUB_ERR_INVALID_ARG);

    /* Blob HTTP path validation */
    char p_dig[TRIPI_HUB_DIGEST_BUF], p_hex[65], err[256] = {0};
    char ok_path[128];
    snprintf(ok_path, sizeof(ok_path), "/api/blobs/%s", good_dig);
    CHECK(tripi_ollama_hub_validate_blob_path(ok_path, p_dig, p_hex, err, sizeof(err)) == TRIPI_HUB_OK);
    CHECK(strcmp(p_dig, good_dig) == 0);
    CHECK(tripi_ollama_hub_validate_blob_path("/api/blobs/../etc/passwd", p_dig, p_hex, err, sizeof(err)) == TRIPI_HUB_ERR_INVALID_ARG);
    CHECK(tripi_ollama_hub_validate_blob_path("/api/blobs/sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef/extra", p_dig, p_hex, err, sizeof(err)) == TRIPI_HUB_ERR_INVALID_ARG);
    CHECK(tripi_ollama_hub_validate_blob_path("/api/blobs/sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef?x=1", p_dig, p_hex, err, sizeof(err)) == TRIPI_HUB_ERR_INVALID_ARG);

    /* Model name validation */
    char canon[TRIPI_HUB_MAX_MODEL_NAME_LEN + 1u];
    CHECK(tripi_ollama_hub_validate_model_name("qwen3", 5u, canon, sizeof(canon), err, sizeof(err)) == TRIPI_HUB_OK);
    CHECK(strcmp(canon, "qwen3:latest") == 0);
    CHECK(tripi_ollama_hub_validate_model_name("org/qwen3:q4", 12u, canon, sizeof(canon), err, sizeof(err)) == TRIPI_HUB_OK);
    CHECK(strcmp(canon, "org/qwen3:q4") == 0);
    CHECK(tripi_ollama_hub_validate_model_name("../evil", 7u, canon, sizeof(canon), err, sizeof(err)) == TRIPI_HUB_ERR_INVALID_ARG);
    CHECK(tripi_ollama_hub_validate_model_name("/etc/passwd", 11u, canon, sizeof(canon), err, sizeof(err)) == TRIPI_HUB_ERR_INVALID_ARG);
    CHECK(tripi_ollama_hub_validate_model_name("base+adapter", 12u, canon, sizeof(canon), err, sizeof(err)) == TRIPI_HUB_ERR_INVALID_ARG);
    CHECK(tripi_ollama_hub_validate_model_name("foo:", 4u, canon, sizeof(canon), err, sizeof(err)) == TRIPI_HUB_ERR_INVALID_ARG);

    /* Admin-disabled hub -> 503 even for scoped admin */
    TriPiOllamaHubConfig cfg;
    tripi_ollama_hub_config_default(&cfg, tmp_dir);
    cfg.sync_on_commit = false;
    cfg.admin_enabled = false;
    TriPiOllamaHub *hub_off = tripi_ollama_hub_create(&cfg, NULL, NULL, err, sizeof(err));
    CHECK(hub_off != NULL);

    TriPiAuthPrincipal admin = make_principal(TRIPI_AUTH_MODE_SCOPED, true, TRIPI_AUTH_SCOPE_ADMIN, "ops");
    TriPiAuthPrincipal user  = make_principal(TRIPI_AUTH_MODE_SCOPED, true, TRIPI_AUTH_SCOPE_INFERENCE, "u1");
    TriPiAuthPrincipal unauth = make_principal(TRIPI_AUTH_MODE_SCOPED, false, TRIPI_AUTH_SCOPE_NONE, "");
    TriPiAuthPrincipal legacy = make_principal(TRIPI_AUTH_MODE_LEGACY_KEY, true, TRIPI_AUTH_SCOPE_INFERENCE, "legacy");
    TriPiAuthPrincipal none_m = make_principal(TRIPI_AUTH_MODE_NONE, false, TRIPI_AUTH_SCOPE_NONE, "");

    TriPiHubError rc = tripi_ollama_hub_blob_head(hub_off, &admin, good_dig, NULL, err, sizeof(err));
    CHECK(rc == TRIPI_HUB_ERR_DISABLED && tripi_ollama_hub_error_http_status(rc) == 503);
    tripi_ollama_hub_destroy(hub_off);

    /* Admin-enabled hub -> enforce full 401/403/503 matrix */
    cfg.admin_enabled = true;
    TriPiOllamaHub *hub = tripi_ollama_hub_create(&cfg, NULL, NULL, err, sizeof(err));
    CHECK(hub != NULL);

    TriPiOllamaBlobSession *sess = NULL;
    rc = tripi_ollama_hub_blob_begin(hub, NULL, good_dig, TRIPI_UPLOAD_FRAMING_FIXED, 4u, true, 0u, &sess, err, sizeof(err));
    CHECK(rc == TRIPI_HUB_ERR_UNAUTHENTICATED && tripi_ollama_hub_error_http_status(rc) == 401);
    rc = tripi_ollama_hub_blob_begin(hub, &unauth, good_dig, TRIPI_UPLOAD_FRAMING_FIXED, 4u, true, 0u, &sess, err, sizeof(err));
    CHECK(rc == TRIPI_HUB_ERR_UNAUTHENTICATED && tripi_ollama_hub_error_http_status(rc) == 401);
    rc = tripi_ollama_hub_blob_begin(hub, &user, good_dig, TRIPI_UPLOAD_FRAMING_FIXED, 4u, true, 0u, &sess, err, sizeof(err));
    CHECK(rc == TRIPI_HUB_ERR_FORBIDDEN && tripi_ollama_hub_error_http_status(rc) == 403);
    rc = tripi_ollama_hub_blob_begin(hub, &legacy, good_dig, TRIPI_UPLOAD_FRAMING_FIXED, 4u, true, 0u, &sess, err, sizeof(err));
    CHECK(rc == TRIPI_HUB_ERR_FORBIDDEN && tripi_ollama_hub_error_http_status(rc) == 403);
    rc = tripi_ollama_hub_blob_begin(hub, &none_m, good_dig, TRIPI_UPLOAD_FRAMING_FIXED, 4u, true, 0u, &sess, err, sizeof(err));
    CHECK(rc == TRIPI_HUB_ERR_DISABLED && tripi_ollama_hub_error_http_status(rc) == 503);
    CHECK(sess == NULL);

    /* Also verify non-admin rejected on create/copy/delete */
    rc = tripi_ollama_hub_create_model_json(hub, &user, "{}", 2u, NULL, err, sizeof(err));
    CHECK(rc == TRIPI_HUB_ERR_FORBIDDEN);
    rc = tripi_ollama_hub_copy_model(hub, &legacy, "a", "b", NULL, err, sizeof(err));
    CHECK(rc == TRIPI_HUB_ERR_FORBIDDEN);
    rc = tripi_ollama_hub_delete_model(hub, &unauth, "a", NULL, err, sizeof(err));
    CHECK(rc == TRIPI_HUB_ERR_UNAUTHENTICATED);

    tripi_ollama_hub_destroy(hub);
    rm_rf(tmp_dir);
    printf("[PASS] test_auth_and_validators\n");
    return 0;
}

/* ============================================================================
 * Test 2: Multi-GB Streaming via H7 (O(1) RSS), Chunked, Mismatch & Abort
 * ============================================================================ */

typedef struct {
    bool     logical_sink;
    uint64_t flushed_bytes;
} LogicalSinkCtx;

static int logical_sink_flush(uint64_t offset, size_t len, void *ctx) {
    (void)offset;
    LogicalSinkCtx *lc = (LogicalSinkCtx *)ctx;
    if (lc && lc->logical_sink) {
        lc->flushed_bytes += (uint64_t)len;
        return -1; /* logical sink mode: skip physical disk write, run full H7 SHA-256 & 64 KiB buffer */
    }
    return 0;
}

static int test_multigb_streaming_and_failures(void) {
    char tmp_dir[] = "/tmp/tripi_s8_t2.XXXXXX";
    CHECK(mkdtemp(tmp_dir) != NULL);

    /* Part A: Multi-GB (5 GiB > UINT32_MAX) 64-bit reservation + O(1) streaming via H7 */
    LogicalSinkCtx lctx = { .logical_sink = true, .flushed_bytes = 0u };
    TriPiOllamaHubConfig cfg;
    tripi_ollama_hub_config_default(&cfg, tmp_dir);
    cfg.admin_enabled = true;
    cfg.sync_on_commit = false;
    cfg.blob_max_bytes = 6ULL << 30;
    cfg.blob_quota_bytes = 8ULL << 30;
    cfg.upload_hooks.on_flush_fn = logical_sink_flush;
    cfg.upload_hooks.ctx = &lctx;

    char err[256] = {0};
    TriPiOllamaHub *hub = tripi_ollama_hub_create(&cfg, NULL, NULL, err, sizeof(err));
    CHECK(hub != NULL);

    TriPiAuthPrincipal admin = make_principal(TRIPI_AUTH_MODE_SCOPED, true, TRIPI_AUTH_SCOPE_ADMIN, "ops");

    const size_t kBlkSize = 1024u * 1024u;
    uint8_t *blk = (uint8_t *)malloc(kBlkSize);
    CHECK(blk != NULL);
    for (size_t i = 0u; i < kBlkSize; i++) blk[i] = (uint8_t)((i * 31u + 7u) & 0xFFu);

    /* A1: 5 GiB declared upload -> atomic 5 GiB quota reservation, 7 GiB rejected 413,
     * second concurrent 5 GiB rejected 507, streaming 64 MiB with O(1) RSS, then clean abort. */
    const uint64_t five_gib = 5ULL << 30;
    const uint64_t seven_gib = 7ULL << 30;
    const char *dummy_dig = "sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    TriPiOllamaBlobSession *sess = NULL;
    CHECK(tripi_ollama_hub_blob_begin(hub, &admin, dummy_dig, TRIPI_UPLOAD_FRAMING_FIXED,
                                      seven_gib, true, 0u, &sess, err, sizeof(err)) == TRIPI_HUB_ERR_TOO_LARGE);
    CHECK(tripi_ollama_hub_blob_begin(hub, &admin, dummy_dig, TRIPI_UPLOAD_FRAMING_FIXED,
                                      five_gib, true, 0u, &sess, err, sizeof(err)) == TRIPI_HUB_OK);
    TriPiOllamaHubStats hst;
    tripi_ollama_hub_get_stats(hub, &hst);
    CHECK(hst.upload_stats.global_reserved_bytes == five_gib);

    TriPiOllamaBlobSession *sess2 = NULL;
    CHECK(tripi_ollama_hub_blob_begin(hub, &admin, dummy_dig, TRIPI_UPLOAD_FRAMING_FIXED,
                                      five_gib, true, 0u, &sess2, err, sizeof(err)) == TRIPI_HUB_ERR_QUOTA_EXCEEDED);
    CHECK(sess2 == NULL);

    uint64_t rss_before = read_self_rss_bytes();
    for (int i = 0; i < 64; i++) {
        CHECK(tripi_ollama_hub_blob_write(sess, blk, kBlkSize, err, sizeof(err)) == TRIPI_HUB_OK);
    }
    CHECK(tripi_ollama_hub_blob_session_received(sess) == 64ULL * kBlkSize);
    CHECK(lctx.flushed_bytes == 64ULL * kBlkSize);
    uint64_t rss_after = read_self_rss_bytes();
    if (rss_before > 0u && rss_after > rss_before) {
        CHECK_MSG((rss_after - rss_before) < (8ULL << 20),
                  "RSS delta %" PRIu64 " exceeded O(1) bound", rss_after - rss_before);
    }
    tripi_ollama_hub_blob_abort(sess);
    tripi_ollama_hub_blob_session_destroy(sess);
    tripi_ollama_hub_get_stats(hub, &hst);
    CHECK(hst.upload_stats.global_reserved_bytes == 0u && hst.upload_stats.active_uploads == 0u);
    CHECK(tripi_ollama_hub_blob_head(hub, &admin, dummy_dig, NULL, err, sizeof(err)) == TRIPI_HUB_ERR_BLOB_NOT_FOUND);

    /* A2: Full end-to-end 128 MiB streaming commit verifying SHA-256 + canonical sha256-<hex> publish */
#if defined(__SANITIZE_THREAD__)
    const uint64_t kCommitBytes = 32ULL * 1024ULL * 1024ULL;
#else
    const uint64_t kCommitBytes = 128ULL * 1024ULL * 1024ULL;
#endif
    lctx.flushed_bytes = 0u;
    TriPiSha256 ref_sha;
    tripi_sha256_init(&ref_sha);
    for (uint64_t off = 0u; off < kCommitBytes; off += kBlkSize) {
        tripi_sha256_update(&ref_sha, blk, kBlkSize);
    }
    uint8_t ref_dig[32];
    char ref_hex[65], exp_digest[TRIPI_HUB_DIGEST_BUF];
    tripi_sha256_final(&ref_sha, ref_dig);
    tripi_sha256_hex(ref_dig, ref_hex);
    snprintf(exp_digest, sizeof(exp_digest), "sha256:%s", ref_hex);

    rss_before = read_self_rss_bytes();
    CHECK(tripi_ollama_hub_blob_begin(hub, &admin, exp_digest, TRIPI_UPLOAD_FRAMING_FIXED,
                                      kCommitBytes, true, 0u, &sess, err, sizeof(err)) == TRIPI_HUB_OK);
    for (uint64_t off = 0u; off < kCommitBytes; off += kBlkSize) {
        CHECK(tripi_ollama_hub_blob_write(sess, blk, kBlkSize, err, sizeof(err)) == TRIPI_HUB_OK);
    }
    TriPiHubBlobInfo binfo;
    CHECK(tripi_ollama_hub_blob_commit(sess, &binfo, err, sizeof(err)) == TRIPI_HUB_OK);
    tripi_ollama_hub_blob_session_destroy(sess);
    rss_after = read_self_rss_bytes();

    CHECK(binfo.size_bytes == kCommitBytes);
    CHECK(strcmp(binfo.digest, exp_digest) == 0);
    CHECK(lctx.flushed_bytes == kCommitBytes);
    CHECK(file_exists(binfo.path));
    CHECK(strstr(binfo.path, "/blobs/sha256-") != NULL);
    if (rss_before > 0u && rss_after > rss_before) {
        CHECK_MSG((rss_after - rss_before) < (8ULL << 20),
                  "RSS delta %" PRIu64 " exceeded O(1) bound", rss_after - rss_before);
    }

    TriPiHubBlobInfo hinfo;
    CHECK(tripi_ollama_hub_blob_head(hub, &admin, exp_digest, &hinfo, err, sizeof(err)) == TRIPI_HUB_OK);
    CHECK(hinfo.size_bytes == kCommitBytes);

    /* A3: Chunked 64-bit hex size (7 GiB > 6 GiB limit) rejected 413 BEFORE data */
    CHECK(tripi_ollama_hub_blob_begin(hub, &admin, dummy_dig, TRIPI_UPLOAD_FRAMING_CHUNKED,
                                      0u, false, 0u, &sess, err, sizeof(err)) == TRIPI_HUB_OK);
    const char *huge_chunk = "1c0000000\r\n";
    size_t hcons = 0u;
    TriPiHubError hcerr = TRIPI_HUB_OK;
    CHECK(tripi_ollama_hub_blob_feed_chunked(sess, (const uint8_t *)huge_chunk, strlen(huge_chunk),
                                             &hcons, &hcerr, err, sizeof(err)) == TRIPI_UPLOAD_CHUNK_ERROR);
    CHECK(hcerr == TRIPI_HUB_ERR_TOO_LARGE);
    tripi_ollama_hub_blob_session_destroy(sess);

    free(blk);
    tripi_ollama_hub_destroy(hub);
    rm_rf(tmp_dir);

    /* Part B: Real disk streaming, chunked feed, digest mismatch, partial abort, quota exceeded */
    char tmp_dir2[] = "/tmp/tripi_s8_t2b.XXXXXX";
    CHECK(mkdtemp(tmp_dir2) != NULL);
    tripi_ollama_hub_config_default(&cfg, tmp_dir2);
    cfg.admin_enabled = true;
    cfg.sync_on_commit = true;
    cfg.blob_max_bytes = 256u * 1024u;
    cfg.blob_quota_bytes = 300u * 1024u;
    hub = tripi_ollama_hub_create(&cfg, NULL, NULL, err, sizeof(err));
    CHECK(hub != NULL);

    /* Digest mismatch -> 400 & no blob visible */
    const char *payload = "real model weights payload bytes";
    const char *wrong_dig = "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    CHECK(tripi_ollama_hub_blob_begin(hub, &admin, wrong_dig, TRIPI_UPLOAD_FRAMING_FIXED,
                                      strlen(payload), true, 0u, &sess, err, sizeof(err)) == TRIPI_HUB_OK);
    CHECK(tripi_ollama_hub_blob_write(sess, payload, strlen(payload), err, sizeof(err)) == TRIPI_HUB_OK);
    CHECK(tripi_ollama_hub_blob_commit(sess, NULL, err, sizeof(err)) == TRIPI_HUB_ERR_DIGEST_MISMATCH);
    tripi_ollama_hub_blob_session_destroy(sess);
    CHECK(tripi_ollama_hub_blob_head(hub, &admin, wrong_dig, NULL, err, sizeof(err)) == TRIPI_HUB_ERR_BLOB_NOT_FOUND);

    /* Partial / cancelled upload -> no incomplete blob visible & quota released */
    char good_dig[TRIPI_HUB_DIGEST_BUF];
    compute_digest_str(payload, strlen(payload), good_dig);
    CHECK(tripi_ollama_hub_blob_begin(hub, &admin, good_dig, TRIPI_UPLOAD_FRAMING_FIXED,
                                      strlen(payload), true, 0u, &sess, err, sizeof(err)) == TRIPI_HUB_OK);
    CHECK(tripi_ollama_hub_blob_write(sess, payload, 10u, err, sizeof(err)) == TRIPI_HUB_OK);
    /* Attempting commit on truncated stream -> SIZE_MISMATCH & cleanup */
    CHECK(tripi_ollama_hub_blob_commit(sess, NULL, err, sizeof(err)) == TRIPI_HUB_ERR_SIZE_MISMATCH);
    tripi_ollama_hub_blob_session_destroy(sess);
    CHECK(tripi_ollama_hub_blob_head(hub, &admin, good_dig, NULL, err, sizeof(err)) == TRIPI_HUB_ERR_BLOB_NOT_FOUND);

    /* Explicit abort mid-stream */
    CHECK(tripi_ollama_hub_blob_begin(hub, &admin, good_dig, TRIPI_UPLOAD_FRAMING_FIXED,
                                      strlen(payload), true, 0u, &sess, err, sizeof(err)) == TRIPI_HUB_OK);
    CHECK(tripi_ollama_hub_blob_write(sess, payload, 5u, err, sizeof(err)) == TRIPI_HUB_OK);
    tripi_ollama_hub_blob_abort(sess);
    tripi_ollama_hub_blob_session_destroy(sess);
    CHECK(tripi_ollama_hub_blob_head(hub, &admin, good_dig, NULL, err, sizeof(err)) == TRIPI_HUB_ERR_BLOB_NOT_FOUND);

    /* RFC 9112 chunked upload fed 1 byte at a time */
    const char *chunk_wire = "5\r\nhello\r\n6\r\n world\r\n0\r\n\r\n";
    const char *chunk_data = "hello world";
    char chunk_dig[TRIPI_HUB_DIGEST_BUF];
    compute_digest_str(chunk_data, strlen(chunk_data), chunk_dig);
    CHECK(tripi_ollama_hub_blob_begin(hub, &admin, chunk_dig, TRIPI_UPLOAD_FRAMING_CHUNKED,
                                      0u, false, 0u, &sess, err, sizeof(err)) == TRIPI_HUB_OK);
    TriPiUploadChunkResult cr = TRIPI_UPLOAD_CHUNK_NEED_DATA;
    TriPiHubError cerr = TRIPI_HUB_OK;
    for (size_t i = 0u; i < strlen(chunk_wire); i++) {
        size_t cons = 0u;
        cr = tripi_ollama_hub_blob_feed_chunked(sess, (const uint8_t *)(chunk_wire + i), 1u,
                                                &cons, &cerr, err, sizeof(err));
        CHECK(cons == 1u && cerr == TRIPI_HUB_OK);
    }
    CHECK(cr == TRIPI_UPLOAD_CHUNK_COMPLETE);
    CHECK(tripi_ollama_hub_blob_commit(sess, &binfo, err, sizeof(err)) == TRIPI_HUB_OK);
    tripi_ollama_hub_blob_session_destroy(sess);
    CHECK(binfo.size_bytes == strlen(chunk_data));
    CHECK(!binfo.deduplicated);

    /* Re-uploading identical digest deduplicates cleanly */
    TriPiHubBlobInfo dedup_info;
    CHECK(upload_bytes_helper(hub, &admin, chunk_data, strlen(chunk_data), chunk_dig, &dedup_info) == 0);
    CHECK(dedup_info.deduplicated);

    /* Oversized upload rejected pre-flight with TOO_LARGE (413) */
    TriPiHubError oerr = tripi_ollama_hub_blob_begin(
        hub, &admin, good_dig, TRIPI_UPLOAD_FRAMING_FIXED,
        512u * 1024u, true, 0u, &sess, err, sizeof(err));
    CHECK(oerr == TRIPI_HUB_ERR_TOO_LARGE && tripi_ollama_hub_error_http_status(oerr) == 413);

    /* Verify zero orphan .part files left in blobs/.tmp */
    char tmp_sub[TRIPI_HUB_MAX_PATH_LEN];
    snprintf(tmp_sub, sizeof(tmp_sub), "%s/blobs/.tmp", tmp_dir2);
    CHECK(count_dir_entries(tmp_sub) == 0u);

    TriPiOllamaHubStats stats;
    tripi_ollama_hub_get_stats(hub, &stats);
    CHECK(stats.upload_stats.global_reserved_bytes == 0u);
    CHECK(stats.upload_stats.active_uploads == 0u);

    tripi_ollama_hub_destroy(hub);
    rm_rf(tmp_dir2);
    printf("[PASS] test_multigb_streaming_and_failures\n");
    return 0;
}

/* ============================================================================
 * Test 3: /api/create, /api/copy, /api/delete, Refcounts, Live Leases & Rollback
 * ============================================================================ */

typedef struct {
    bool     fail_next_apply;
    uint64_t apply_calls;
    uint64_t last_version;
    size_t   last_n_models;
} MockCatalogCtx;

static int mock_apply_catalog(uint64_t ver, const TriPiModelCatalog *cat,
                              char *err_buf, size_t err_cap, void *user) {
    MockCatalogCtx *mc = (MockCatalogCtx *)user;
    mc->apply_calls++;
    if (mc->fail_next_apply) {
        mc->fail_next_apply = false;
        snprintf(err_buf, err_cap, "injected catalog apply failure at v%" PRIu64, ver);
        return -1;
    }
    mc->last_version = ver;
    mc->last_n_models = cat ? cat->n_models : 0u;
    return 0;
}

static void *mock_mm_load(const TriPiCatalogModelSpec *spec, void *user,
                          uint64_t *out_bytes, char *err_buf, size_t err_cap) {
    (void)user; (void)err_buf; (void)err_cap;
    int *rt = (int *)malloc(sizeof(int));
    if (rt) *rt = 42;
    if (out_bytes) *out_bytes = spec->resident_bytes;
    return rt;
}

static void mock_mm_destroy(const TriPiCatalogModelSpec *spec, void *runtime, void *user) {
    (void)spec; (void)user;
    free(runtime);
}

static int test_create_copy_delete_leases_and_rollback(void) {
    char tmp_dir[] = "/tmp/tripi_s8_t3.XXXXXX";
    CHECK(mkdtemp(tmp_dir) != NULL);

    MockCatalogCtx mc;
    memset(&mc, 0, sizeof(mc));

    TriPiOllamaHubConfig cfg;
    tripi_ollama_hub_config_default(&cfg, tmp_dir);
    cfg.admin_enabled = true;
    cfg.sync_on_commit = true;
    cfg.catalog_ops.apply_catalog = mock_apply_catalog;
    cfg.catalog_ops.user = &mc;

    char err[256] = {0};
    TriPiOllamaHub *hub = tripi_ollama_hub_create(&cfg, NULL, NULL, err, sizeof(err));
    CHECK(hub != NULL);

    TriPiAuthPrincipal admin = make_principal(TRIPI_AUTH_MODE_SCOPED, true, TRIPI_AUTH_SCOPE_ADMIN, "ops");

    const char *weights1 = "GGUF_WEIGHT_DATA_MODEL_ALPHA_0001";
    const char *weights2 = "GGUF_WEIGHT_DATA_MODEL_BETA_0002_LONGER";
    char dig1[TRIPI_HUB_DIGEST_BUF], dig2[TRIPI_HUB_DIGEST_BUF];
    TriPiHubBlobInfo bi1, bi2;
    CHECK(upload_bytes_helper(hub, &admin, weights1, strlen(weights1), dig1, &bi1) == 0);
    CHECK(upload_bytes_helper(hub, &admin, weights2, strlen(weights2), dig2, &bi2) == 0);
    CHECK(bi1.refcount == 0u && bi2.refcount == 0u);

    /* Reject /api/create referencing arbitrary host path in Modelfile or JSON `from` */
    const char *bad_host_path = "{\"model\":\"evil\",\"modelfile\":\"FROM /etc/passwd\\n\"}";
    CHECK(tripi_ollama_hub_create_model_json(hub, &admin, bad_host_path, strlen(bad_host_path),
                                             NULL, err, sizeof(err)) == TRIPI_HUB_ERR_INVALID_ARG);
    const char *bad_missing_blob =
        "{\"model\":\"missing\",\"from\":\"sha256:bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb\"}";
    CHECK(tripi_ollama_hub_create_model_json(hub, &admin, bad_missing_blob, strlen(bad_missing_blob),
                                             NULL, err, sizeof(err)) == TRIPI_HUB_ERR_BLOB_NOT_FOUND);

    /* Rollback test 1: /api/create fails during catalog apply -> manifest removed, refcount stays 0, blob intact! */
    char create_req[1024];
    snprintf(create_req, sizeof(create_req),
             "{\"model\":\"alpha\","
             "\"modelfile\":\"FROM %s\\nSYSTEM \\\"\\\"\\\"You are helpful.\\\"\\\"\\\"\\n"
             "PARAMETER temperature 0.3\\nPARAMETER top_k 32\\nPARAMETER repeat_penalty 1.15\\n"
             "PARAMETER stop <|eot|>\\n\"}",
             dig1);
    mc.fail_next_apply = true;
    CHECK(tripi_ollama_hub_create_model_json(hub, &admin, create_req, strlen(create_req),
                                             NULL, err, sizeof(err)) == TRIPI_HUB_ERR_CATALOG_UPDATE);
    CHECK(tripi_ollama_hub_catalog_version(hub) == 0u);
    CHECK(tripi_ollama_hub_blob_head(hub, &admin, dig1, &bi1, err, sizeof(err)) == TRIPI_HUB_OK);
    CHECK(bi1.refcount == 0u);
    CHECK(file_exists(bi1.path)); /* pre-existing blob MUST NOT be unlinked on create rollback */
    char mdir[TRIPI_HUB_MAX_PATH_LEN];
    snprintf(mdir, sizeof(mdir), "%s/manifests", tmp_dir);
    CHECK(count_dir_entries(mdir) == 0u);

    /* Successful /api/create */
    TriPiHubCreateResult cres;
    CHECK(tripi_ollama_hub_create_model_json(hub, &admin, create_req, strlen(create_req),
                                             &cres, err, sizeof(err)) == TRIPI_HUB_OK);
    CHECK(strcmp(cres.model, "alpha:latest") == 0);
    CHECK(cres.catalog_version == 1u && mc.last_version == 1u && mc.last_n_models == 1u);
    CHECK(tripi_ollama_hub_blob_head(hub, &admin, dig1, &bi1, err, sizeof(err)) == TRIPI_HUB_OK);
    CHECK(bi1.refcount == 1u);

    /* Verify parsed manifest fields preserved */
    TriPiHubManifest mf;
    CHECK(tripi_ollama_hub_get_manifest(hub, "alpha", &mf) == TRIPI_HUB_OK);
    CHECK(mf.system_prompt && strcmp(mf.system_prompt, "You are helpful.") == 0);
    CHECK(mf.params.has_temperature && mf.params.top_k == 32 && mf.params.n_stops == 1u);
    tripi_ollama_hub_manifest_free(&mf);

    /* Rollback test 2: /api/copy fails during catalog apply -> refcount stays 1, alias not created */
    mc.fail_next_apply = true;
    CHECK(tripi_ollama_hub_copy_model(hub, &admin, "alpha", "alpha-alias", NULL, err, sizeof(err)) ==
          TRIPI_HUB_ERR_CATALOG_UPDATE);
    CHECK(tripi_ollama_hub_catalog_version(hub) == 1u);
    CHECK(tripi_ollama_hub_blob_head(hub, &admin, dig1, &bi1, err, sizeof(err)) == TRIPI_HUB_OK);
    CHECK(bi1.refcount == 1u);
    CHECK(count_dir_entries(mdir) == 1u);

    /* Successful /api/copy -> increments shared blob refcount without duplicating blob file! */
    TriPiHubCopyResult cpres;
    CHECK(tripi_ollama_hub_copy_model(hub, &admin, "alpha", "alpha-alias", &cpres, err, sizeof(err)) == TRIPI_HUB_OK);
    CHECK(strcmp(cpres.source, "alpha:latest") == 0);
    CHECK(strcmp(cpres.destination, "alpha-alias:latest") == 0);
    CHECK(cpres.catalog_version == 2u && mc.last_n_models == 2u);
    CHECK(cpres.shared_blobs_incremented == 1u);
    CHECK(tripi_ollama_hub_blob_head(hub, &admin, dig1, &bi1, err, sizeof(err)) == TRIPI_HUB_OK);
    CHECK(bi1.refcount == 2u);

    /* Rollback test 3: /api/delete fails during catalog apply -> manifest & blob stay intact! */
    mc.fail_next_apply = true;
    CHECK(tripi_ollama_hub_delete_model(hub, &admin, "alpha", NULL, err, sizeof(err)) ==
          TRIPI_HUB_ERR_CATALOG_UPDATE);
    CHECK(tripi_ollama_hub_catalog_version(hub) == 2u);
    CHECK(tripi_ollama_hub_blob_head(hub, &admin, dig1, &bi1, err, sizeof(err)) == TRIPI_HUB_OK);
    CHECK(bi1.refcount == 2u);
    CHECK(count_dir_entries(mdir) == 2u);

    /* Rollback test 4: Overwriting "alpha" with dig2 fails catalog apply -> restores dig1! */
    char overwrite_req[512];
    snprintf(overwrite_req, sizeof(overwrite_req), "{\"model\":\"alpha\",\"from\":\"%s\"}", dig2);
    mc.fail_next_apply = true;
    CHECK(tripi_ollama_hub_create_model_json(hub, &admin, overwrite_req, strlen(overwrite_req),
                                             NULL, err, sizeof(err)) == TRIPI_HUB_ERR_CATALOG_UPDATE);
    CHECK(tripi_ollama_hub_get_manifest(hub, "alpha", &mf) == TRIPI_HUB_OK);
    CHECK(strcmp(mf.model_digest, dig1) == 0);
    tripi_ollama_hub_manifest_free(&mf);
    CHECK(tripi_ollama_hub_blob_head(hub, &admin, dig1, &bi1, err, sizeof(err)) == TRIPI_HUB_OK);
    CHECK(bi1.refcount == 2u);
    CHECK(tripi_ollama_hub_blob_head(hub, &admin, dig2, &bi2, err, sizeof(err)) == TRIPI_HUB_OK);
    CHECK(bi2.refcount == 0u && file_exists(bi2.path));

    /* Live TriPiModelManager lease protection:
     * Build real TriPiModelCatalog from hub -> create real TriPiModelManager -> acquire lease! */
    TriPiModelCatalog live_cat;
    CHECK(tripi_ollama_hub_build_catalog(hub, &live_cat, err, sizeof(err)) == TRIPI_HUB_OK);
    CHECK(live_cat.n_models == 2u);

    TriPiModelRuntimeOps mops;
    memset(&mops, 0, sizeof(mops));
    mops.load = mock_mm_load;
    mops.destroy = mock_mm_destroy;
    TriPiModelManagerConfig mcfg;
    tripi_model_manager_config_default(&mcfg);
    mcfg.disable_reaper_thread = true;
    TriPiModelManager *mgr = tripi_model_manager_create(&live_cat, &mops, &mcfg, err, sizeof(err));
    tripi_model_catalog_free(&live_cat);
    CHECK(mgr != NULL);

    /* Reopen hub bound to live TriPiModelManager (also validates seamless persistence!) */
    tripi_ollama_hub_destroy(hub);
    cfg.model_mgr = mgr;
    hub = tripi_ollama_hub_create(&cfg, NULL, NULL, err, sizeof(err));
    CHECK(hub != NULL);

    TriPiModelLease lease;
    memset(&lease, 0, sizeof(lease));
    CHECK(tripi_model_manager_acquire(mgr, "alpha", &lease, err, sizeof(err)) == TRIPI_MM_OK);

    /* Deleting leased model MUST be refused with TRIPI_HUB_ERR_LEASED (HTTP 409)! */
    TriPiHubError derr = tripi_ollama_hub_delete_model(hub, &admin, "alpha", NULL, err, sizeof(err));
    CHECK(derr == TRIPI_HUB_ERR_LEASED && tripi_ollama_hub_error_http_status(derr) == 409);
    /* Overwriting leased model MUST ALSO be refused with 409! */
    derr = tripi_ollama_hub_create_model_json(hub, &admin, overwrite_req, strlen(overwrite_req),
                                              NULL, err, sizeof(err));
    CHECK(derr == TRIPI_HUB_ERR_LEASED && tripi_ollama_hub_error_http_status(derr) == 409);

    /* Release lease -> now deleting "alpha" unloads idle READY model & succeeds, PRESERVING shared dig1! */
    CHECK(tripi_model_lease_release(&lease) == TRIPI_MM_OK);
    TriPiHubDeleteResult dres;
    CHECK(tripi_ollama_hub_delete_model(hub, &admin, "alpha", &dres, err, sizeof(err)) == TRIPI_HUB_OK);
    CHECK(dres.blobs_reclaimed == 0u && dres.blobs_preserved == 1u && dres.bytes_reclaimed == 0u);
    CHECK(tripi_ollama_hub_blob_head(hub, &admin, dig1, &bi1, err, sizeof(err)) == TRIPI_HUB_OK);
    CHECK(bi1.refcount == 1u && file_exists(bi1.path)); /* shared blob PRESERVED! */

    /* Delete final alias "alpha-alias" -> refcount drops 1 -> 0 -> blob UNLINKED & reclaimed! */
    CHECK(tripi_ollama_hub_delete_model(hub, &admin, "alpha-alias", &dres, err, sizeof(err)) == TRIPI_HUB_OK);
    CHECK(dres.blobs_reclaimed == 1u && dres.blobs_preserved == 0u && dres.bytes_reclaimed == strlen(weights1));
    CHECK(!file_exists(bi1.path));
    CHECK(tripi_ollama_hub_blob_head(hub, &admin, dig1, NULL, err, sizeof(err)) == TRIPI_HUB_ERR_BLOB_NOT_FOUND);

    tripi_ollama_hub_destroy(hub);
    tripi_model_manager_shutdown(mgr, 1000);
    tripi_model_manager_destroy(mgr);
    rm_rf(tmp_dir);
    printf("[PASS] test_create_copy_delete_leases_and_rollback\n");
    return 0;
}

/* ============================================================================
 * Test 4: S7 Adapter Manifest Gating (Rejected When S7 Off, Validated When On)
 * ============================================================================ */

static int test_s7_adapter_gating(void) {
    char tmp_dir[] = "/tmp/tripi_s8_t4.XXXXXX";
    CHECK(mkdtemp(tmp_dir) != NULL);

    TriPiAuthPrincipal admin = make_principal(TRIPI_AUTH_MODE_SCOPED, true, TRIPI_AUTH_SCOPE_ADMIN, "ops");
    char err[256] = {0};

    /* 1. S7 disabled (default): adapter manifest MUST be rejected! */
    TriPiOllamaHubConfig cfg;
    tripi_ollama_hub_config_default(&cfg, tmp_dir);
    cfg.admin_enabled = true;
    cfg.sync_on_commit = false;
    cfg.enable_adapter_manifests = false;

    TriPiOllamaHub *hub = tripi_ollama_hub_create(&cfg, NULL, NULL, err, sizeof(err));
    CHECK(hub != NULL);

    const char *base_w = "BASE_MODEL_WEIGHTS_V1";
    const char *lora_w = "SAFETENSORS_LORA_ADAPTER_WEIGHTS_V1";
    char base_dig[TRIPI_HUB_DIGEST_BUF], lora_dig[TRIPI_HUB_DIGEST_BUF], empty_dig[TRIPI_HUB_DIGEST_BUF];
    CHECK(upload_bytes_helper(hub, &admin, base_w, strlen(base_w), base_dig, NULL) == 0);
    CHECK(upload_bytes_helper(hub, &admin, lora_w, strlen(lora_w), lora_dig, NULL) == 0);
    CHECK(upload_bytes_helper(hub, &admin, "", 0u, empty_dig, NULL) == 0);

    char req_json[1024];
    snprintf(req_json, sizeof(req_json),
             "{\"model\":\"tuned-sql\",\"from\":\"%s\",\"adapters\":{\"sql-v1\":\"%s\"}}",
             base_dig, lora_dig);
    CHECK(tripi_ollama_hub_create_model_json(hub, &admin, req_json, strlen(req_json),
                                             NULL, err, sizeof(err)) == TRIPI_HUB_ERR_ADAPTER_DISABLED);

    char req_mf[1024];
    snprintf(req_mf, sizeof(req_mf),
             "{\"model\":\"tuned-mf\",\"modelfile\":\"FROM %s\\nADAPTER sql-v1 %s 0.75\\n\"}",
             base_dig, lora_dig);
    CHECK(tripi_ollama_hub_create_model_json(hub, &admin, req_mf, strlen(req_mf),
                                             NULL, err, sizeof(err)) == TRIPI_HUB_ERR_ADAPTER_DISABLED);
    tripi_ollama_hub_destroy(hub);

    /* 2. S7 enabled on EXCLUDED family (Gemma-4): MUST reject before commit! */
    TriPiLoraRegistryConfig lcfg;
    tripi_lora_registry_config_default(&lcfg);
    TriPiLoraRegistry *lreg = tripi_lora_registry_create(&lcfg);
    CHECK(lreg != NULL);

    cfg.enable_adapter_manifests = true;
    cfg.lora_registry = lreg;
    cfg.has_adapter_target = true;
    memset(&cfg.adapter_target, 0, sizeof(cfg.adapter_target));
    cfg.adapter_target.family = TRIPI_FAMILY_GEMMA4;
    snprintf(cfg.adapter_target.arch, sizeof(cfg.adapter_target.arch), "gemma4");

    hub = tripi_ollama_hub_create(&cfg, NULL, NULL, err, sizeof(err));
    CHECK(hub != NULL);
    CHECK(tripi_ollama_hub_create_model_json(hub, &admin, req_json, strlen(req_json),
                                             NULL, err, sizeof(err)) == TRIPI_HUB_ERR_ADAPTER_INVALID);
    tripi_ollama_hub_destroy(hub);

    /* 3. S7 enabled on SUPPORTED family (Dense CPU): empty adapter rejected; valid adapter accepted! */
    MockCatalogCtx mc;
    memset(&mc, 0, sizeof(mc));
    cfg.adapter_target.family = TRIPI_FAMILY_DENSE;
    snprintf(cfg.adapter_target.arch, sizeof(cfg.adapter_target.arch), "qwen3");
    cfg.catalog_ops.apply_catalog = mock_apply_catalog;
    cfg.catalog_ops.user = &mc;

    hub = tripi_ollama_hub_create(&cfg, NULL, NULL, err, sizeof(err));
    CHECK(hub != NULL);

    /* Empty 0-byte adapter blob rejected */
    char empty_req[1024];
    snprintf(empty_req, sizeof(empty_req),
             "{\"model\":\"bad-ad\",\"from\":\"%s\",\"adapters\":{\"empty-ad\":\"%s\"}}",
             base_dig, empty_dig);
    CHECK(tripi_ollama_hub_create_model_json(hub, &admin, empty_req, strlen(empty_req),
                                             NULL, err, sizeof(err)) == TRIPI_HUB_ERR_ADAPTER_INVALID);

    /* Catalog failure rolls back S7 registration too! */
    mc.fail_next_apply = true;
    CHECK(tripi_ollama_hub_create_model_json(hub, &admin, req_mf, strlen(req_mf),
                                             NULL, err, sizeof(err)) == TRIPI_HUB_ERR_CATALOG_UPDATE);
    TriPiLoraEntrySnapshot lsnap;
    CHECK(tripi_lora_registry_get_snapshot(lreg, "sql-v1", &lsnap) == TRIPI_LORA_REG_ERR_NOT_FOUND);

    /* Valid adapter manifest succeeds & registers in S7 TriPiLoraRegistry! */
    TriPiHubCreateResult cres;
    CHECK(tripi_ollama_hub_create_model_json(hub, &admin, req_mf, strlen(req_mf),
                                             &cres, err, sizeof(err)) == TRIPI_HUB_OK);
    CHECK(cres.adapters_registered == 1u && cres.blobs_referenced == 2u);
    CHECK(tripi_lora_registry_get_snapshot(lreg, "sql-v1", &lsnap) == TRIPI_LORA_REG_OK);
    CHECK(strcmp(lsnap.spec.sha256_hex, lora_dig + 7) == 0);
    CHECK(lsnap.spec.default_scale > 0.74f && lsnap.spec.default_scale < 0.76f);

    /* Deleting model unregisters S7 adapter & reclaims both base and adapter blobs! */
    TriPiHubDeleteResult dres;
    CHECK(tripi_ollama_hub_delete_model(hub, &admin, "tuned-mf", &dres, err, sizeof(err)) == TRIPI_HUB_OK);
    CHECK(dres.blobs_reclaimed == 2u);
    CHECK(tripi_lora_registry_get_snapshot(lreg, "sql-v1", &lsnap) == TRIPI_LORA_REG_ERR_NOT_FOUND);

    tripi_ollama_hub_destroy(hub);
    tripi_lora_registry_destroy(lreg);
    rm_rf(tmp_dir);
    printf("[PASS] test_s7_adapter_gating\n");
    return 0;
}

/* ============================================================================
 * Test 5: Crash-Safe Restart Manifest Recovery & Orphan Staging Cleanup
 * ============================================================================ */

static int write_raw_file(const char *path, const char *content) {
    int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
    if (fd < 0) return -1;
    ssize_t w = write(fd, content, strlen(content));
    close(fd);
    return (w == (ssize_t)strlen(content)) ? 0 : -1;
}

static int test_restart_recovery_and_orphan_sweep(void) {
    char tmp_dir[] = "/tmp/tripi_s8_t5.XXXXXX";
    CHECK(mkdtemp(tmp_dir) != NULL);

    TriPiAuthPrincipal admin = make_principal(TRIPI_AUTH_MODE_SCOPED, true, TRIPI_AUTH_SCOPE_ADMIN, "ops");
    TriPiOllamaHubConfig cfg;
    tripi_ollama_hub_config_default(&cfg, tmp_dir);
    cfg.admin_enabled = true;
    cfg.sync_on_commit = true;

    char err[256] = {0};
    TriPiOllamaHub *hub = tripi_ollama_hub_create(&cfg, NULL, NULL, err, sizeof(err));
    CHECK(hub != NULL);

    char d1[TRIPI_HUB_DIGEST_BUF], d2[TRIPI_HUB_DIGEST_BUF], d3[TRIPI_HUB_DIGEST_BUF];
    CHECK(upload_bytes_helper(hub, &admin, "BLOB_ONE_SHARED", 15u, d1, NULL) == 0);
    CHECK(upload_bytes_helper(hub, &admin, "BLOB_TWO_SINGLE", 15u, d2, NULL) == 0);
    CHECK(upload_bytes_helper(hub, &admin, "BLOB_THREE_UNREF", 16u, d3, NULL) == 0);

    char j1[256], j2[256];
    snprintf(j1, sizeof(j1), "{\"model\":\"m1\",\"from\":\"%s\"}", d1);
    snprintf(j2, sizeof(j2), "{\"model\":\"m3\",\"from\":\"%s\"}", d2);
    CHECK(tripi_ollama_hub_create_model_json(hub, &admin, j1, strlen(j1), NULL, err, sizeof(err)) == TRIPI_HUB_OK);
    CHECK(tripi_ollama_hub_copy_model(hub, &admin, "m1", "m2", NULL, err, sizeof(err)) == TRIPI_HUB_OK);
    CHECK(tripi_ollama_hub_create_model_json(hub, &admin, j2, strlen(j2), NULL, err, sizeof(err)) == TRIPI_HUB_OK);
    tripi_ollama_hub_destroy(hub);

    /* Simulate crash artifacts: orphan temp files + corrupted blob_index.json + corrupt manifest */
    char p[TRIPI_HUB_MAX_PATH_LEN];
    snprintf(p, sizeof(p), "%s/blobs/.tmp/up-crash-orphan.part", tmp_dir);
    CHECK(write_raw_file(p, "half-uploaded garbage") == 0);
    snprintf(p, sizeof(p), "%s/blobs/sha256/deadbeef", tmp_dir);
    CHECK(write_raw_file(p, "interrupted rename stage") == 0);
    snprintf(p, sizeof(p), "%s/blobs/.tmp-9999-1.part", tmp_dir);
    CHECK(write_raw_file(p, "interrupted index write") == 0);
    snprintf(p, sizeof(p), "%s/manifests/.tmp-9999-2.part", tmp_dir);
    CHECK(write_raw_file(p, "interrupted manifest write") == 0);
    snprintf(p, sizeof(p), "%s/hub_resume/pull-orphan.part", tmp_dir);
    CHECK(write_raw_file(p, "orphan resume part without meta") == 0);
    snprintf(p, sizeof(p), "%s/blobs/blob_index.json", tmp_dir);
    CHECK(write_raw_file(p, "{\"corrupt\": [truncated") == 0);
    snprintf(p, sizeof(p), "%s/manifests/m-corrupt00.json", tmp_dir);
    CHECK(write_raw_file(p, "{not valid json") == 0);

    /* Reopen hub: crash recovery MUST sweep orphans & rebuild refcounts strictly from manifests! */
    TriPiHubRecoveryStats rstat;
    hub = tripi_ollama_hub_create(&cfg, &rstat, NULL, err, sizeof(err));
    CHECK(hub != NULL);
    CHECK(rstat.orphan_upload_parts_swept == 1u);
    CHECK(rstat.orphan_stage_files_swept == 3u);
    CHECK(rstat.orphan_resume_files_swept == 1u);
    CHECK(rstat.blobs_recovered == 3u);
    CHECK(rstat.manifests_recovered == 3u);
    CHECK(rstat.manifests_invalid_skipped == 1u);
    CHECK(rstat.refcounts_rebuilt == 3u); /* m1->d1, m2->d1, m3->d2 */

    TriPiHubBlobInfo bi1, bi2, bi3;
    CHECK(tripi_ollama_hub_blob_head(hub, &admin, d1, &bi1, err, sizeof(err)) == TRIPI_HUB_OK);
    CHECK(tripi_ollama_hub_blob_head(hub, &admin, d2, &bi2, err, sizeof(err)) == TRIPI_HUB_OK);
    CHECK(tripi_ollama_hub_blob_head(hub, &admin, d3, &bi3, err, sizeof(err)) == TRIPI_HUB_OK);
    CHECK(bi1.refcount == 2u && bi2.refcount == 1u && bi3.refcount == 0u);

    /* Post-recovery delete preserves shared d1 on first delete, reclaims on second */
    TriPiHubDeleteResult dres;
    CHECK(tripi_ollama_hub_delete_model(hub, &admin, "m1", &dres, err, sizeof(err)) == TRIPI_HUB_OK);
    CHECK(dres.blobs_reclaimed == 0u && dres.blobs_preserved == 1u);
    CHECK(tripi_ollama_hub_delete_model(hub, &admin, "m2", &dres, err, sizeof(err)) == TRIPI_HUB_OK);
    CHECK(dres.blobs_reclaimed == 1u && dres.blobs_preserved == 0u);
    CHECK(tripi_ollama_hub_blob_head(hub, &admin, d1, NULL, err, sizeof(err)) == TRIPI_HUB_ERR_BLOB_NOT_FOUND);

    tripi_ollama_hub_destroy(hub);
    rm_rf(tmp_dir);
    printf("[PASS] test_restart_recovery_and_orphan_sweep\n");
    return 0;
}

/* ============================================================================
 * Test 6: Optional Remote Hub /api/pull & /api/push (Mock TriPiHubTransportOps)
 * ============================================================================ */

typedef enum {
    MOCK_MODE_NORMAL = 0,
    MOCK_MODE_TOO_MANY_REDIRECTS,
    MOCK_MODE_REDIRECT_UNTRUSTED,
    MOCK_MODE_REDIRECT_HTTP_DOWNGRADE,
    MOCK_MODE_REDIRECT_CROSS_ORIGIN_OK,
    MOCK_MODE_RESOLVED_SSRF_IP,
    MOCK_MODE_CORRUPT_MANIFEST,
    MOCK_MODE_CORRUPT_BLOB,
    MOCK_MODE_INTERRUPT_THEN_RESUME,
    MOCK_MODE_PUSH_REDIRECT_307_308,
} MockRemoteMode;

typedef struct {
    MockRemoteMode mode;
    const char    *manifest_json;
    size_t         manifest_len;
    const uint8_t *blob_data;
    size_t         blob_len;
    bool           interrupt_once_done;
    bool           saw_cross_origin_auth_stripped;
    bool           saw_origin_auth_present;
    bool           saw_verify_tls_false;
    bool           saw_untrusted_host;
    int            remote_blob_present; /* for /api/push HEAD check */
    int            put_blob_calls;
    int            put_manifest_calls;
    uint64_t       put_bytes_total;
    uint64_t       put_blob_final_bytes;
    uint64_t       put_manifest_final_bytes;
    char           put_blob_final_sha256[TRIPI_SHA256_HEX];
    char           put_manifest_final_sha256[TRIPI_SHA256_HEX];
    bool           saw_push_cross_origin_auth_stripped;
    int            redirect_counter;
} MockHubRemote;

static int mock_remote_execute(const TriPiHubTransportReq *req,
                               TriPiHubTransportResp *resp,
                               void *user) {
    MockHubRemote *mr = (MockHubRemote *)user;
    if (!req->verify_tls) mr->saw_verify_tls_false = true;
    if (strcmp(req->host, "evil.untrusted.example") == 0) {
        mr->saw_untrusted_host = true;
    }

    if (mr->mode == MOCK_MODE_RESOLVED_SSRF_IP) {
        snprintf(resp->resolved_ip, sizeof(resp->resolved_ip), "10.0.0.42");
        resp->http_status = 200;
        return 0;
    }

    /* Handle /api/push HEAD & PUT */
    if (req->method == TRIPI_HUB_HTTP_HEAD) {
        resp->http_status = mr->remote_blob_present ? 200 : 404;
        return 0;
    }
    if (req->method == TRIPI_HUB_HTTP_PUT) {
        TriPiSha256 sha;
        tripi_sha256_init(&sha);
        uint8_t buf[8192];
        size_t got = 0u;
        uint64_t this_hop_bytes = 0u;
        while (req->on_upload_chunk && req->on_upload_chunk(buf, sizeof(buf), &got, req->on_upload_ctx) == 0) {
            if (got == 0u) break;
            tripi_sha256_update(&sha, buf, got);
            this_hop_bytes += (uint64_t)got;
            mr->put_bytes_total += (uint64_t)got;
        }
        if (req->content_length > 0u && this_hop_bytes != req->content_length) {
            snprintf(resp->error_msg, sizeof(resp->error_msg),
                     "upload stream byte count mismatch (sent %" PRIu64 ", expected %" PRIu64 ")",
                     this_hop_bytes, req->content_length);
            return -1;
        }
        if (mr->mode == MOCK_MODE_PUSH_REDIRECT_307_308 &&
            strcmp(req->host, "registry.trusted.example") == 0) {
            if (strstr(req->url, "/blobs/") != NULL) {
                resp->http_status = 307;
                snprintf(resp->location, sizeof(resp->location),
                         "https://cdn.trusted.example/upload/blobs/target");
            } else {
                resp->http_status = 308;
                snprintf(resp->location, sizeof(resp->location),
                         "https://cdn.trusted.example/upload/manifests/target");
            }
            return 0;
        }
        if (strcmp(req->host, "cdn.trusted.example") == 0 && req->auth_bearer_opt == NULL) {
            mr->saw_push_cross_origin_auth_stripped = true;
        }
        uint8_t dig[32];
        char hex[TRIPI_SHA256_HEX];
        tripi_sha256_final(&sha, dig);
        tripi_sha256_hex(dig, hex);
        if (strstr(req->url, "/blobs/") != NULL) {
            mr->put_blob_calls++;
            mr->put_blob_final_bytes = this_hop_bytes;
            snprintf(mr->put_blob_final_sha256, sizeof(mr->put_blob_final_sha256), "%s", hex);
        } else if (strstr(req->url, "/manifests/") != NULL) {
            mr->put_manifest_calls++;
            mr->put_manifest_final_bytes = this_hop_bytes;
            snprintf(mr->put_manifest_final_sha256, sizeof(mr->put_manifest_final_sha256), "%s", hex);
        }
        resp->http_status = 201;
        return 0;
    }

    /* Handle redirects */
    if (mr->mode == MOCK_MODE_TOO_MANY_REDIRECTS) {
        mr->redirect_counter++;
        resp->http_status = 302;
        snprintf(resp->location, sizeof(resp->location),
                 "https://registry.trusted.example/v2/loop/%d", mr->redirect_counter);
        return 0;
    }
    if (mr->mode == MOCK_MODE_REDIRECT_UNTRUSTED) {
        resp->http_status = 302;
        snprintf(resp->location, sizeof(resp->location), "https://evil.untrusted.example/steal");
        return 0;
    }
    if (mr->mode == MOCK_MODE_REDIRECT_HTTP_DOWNGRADE) {
        resp->http_status = 302;
        snprintf(resp->location, sizeof(resp->location), "http://cdn.trusted.example/blob");
        return 0;
    }

    /* Manifest GET */
    if (strstr(req->url, "/manifests/") != NULL) {
        if (strcmp(req->host, "registry.trusted.example") == 0 && req->auth_bearer_opt != NULL) {
            mr->saw_origin_auth_present = true;
        }
        resp->http_status = 200;
        if (mr->mode == MOCK_MODE_CORRUPT_MANIFEST) {
            const char *bad = "{\"tampered\":true}";
            if (req->on_body_chunk) req->on_body_chunk((const uint8_t *)bad, strlen(bad), req->on_body_ctx);
            return 0;
        }
        if (req->on_body_chunk && mr->manifest_len > 0u) {
            req->on_body_chunk((const uint8_t *)mr->manifest_json, mr->manifest_len, req->on_body_ctx);
        }
        return 0;
    }

    /* Blob GET (with optional cross-origin redirect or interrupted resume) */
    if (mr->mode == MOCK_MODE_REDIRECT_CROSS_ORIGIN_OK &&
        strcmp(req->host, "registry.trusted.example") == 0) {
        if (req->auth_bearer_opt != NULL) mr->saw_origin_auth_present = true;
        /* Emit dummy redirect body bytes to verify hub resets sink on redirect! */
        const char *redir_body = "302 Moved Permanently";
        if (req->on_body_chunk) {
            req->on_body_chunk((const uint8_t *)redir_body, strlen(redir_body), req->on_body_ctx);
        }
        resp->http_status = 302;
        snprintf(resp->location, sizeof(resp->location), "https://cdn.trusted.example/blobs/data");
        return 0;
    }
    if (strcmp(req->host, "cdn.trusted.example") == 0) {
        if (req->auth_bearer_opt == NULL) mr->saw_cross_origin_auth_stripped = true;
    }

    if (mr->mode == MOCK_MODE_CORRUPT_BLOB) {
        resp->http_status = 200;
        resp->has_content_length = true;
        resp->content_length = mr->blob_len;
        uint8_t *bad = (uint8_t *)malloc(mr->blob_len);
        if (bad) {
            memcpy(bad, mr->blob_data, mr->blob_len);
            bad[0] ^= 0xFFu;
            if (req->on_body_chunk) req->on_body_chunk(bad, mr->blob_len, req->on_body_ctx);
            free(bad);
        }
        return 0;
    }

    if (mr->mode == MOCK_MODE_INTERRUPT_THEN_RESUME && !mr->interrupt_once_done) {
        mr->interrupt_once_done = true;
        size_t first_part = mr->blob_len / 2u;
        resp->http_status = 200;
        resp->has_content_length = true;
        resp->content_length = mr->blob_len;
        resp->interrupted = true;
        if (req->on_body_chunk) {
            req->on_body_chunk(mr->blob_data, first_part, req->on_body_ctx);
        }
        return 0;
    }

    /* Full or 206 Partial Content resume */
    size_t start = req->has_range ? (size_t)req->range_start : 0u;
    if (start > mr->blob_len) start = mr->blob_len;
    size_t rem = mr->blob_len - start;
    resp->http_status = req->has_range ? 206 : 200;
    resp->has_content_length = true;
    resp->content_length = rem;
    if (req->has_range) {
        resp->has_content_range = true;
        resp->range_start = start;
        resp->total_size = mr->blob_len;
    }
    /* Stream in 17 KiB chunks to exercise incremental streaming */
    size_t off = start;
    while (off < mr->blob_len) {
        size_t take = (mr->blob_len - off < 17408u) ? (mr->blob_len - off) : 17408u;
        if (req->on_body_chunk &&
            req->on_body_chunk(mr->blob_data + off, take, req->on_body_ctx) != 0) {
            return -1;
        }
        off += take;
    }
    return 0;
}

static int mock_publish_auth(const TriPiAuthPrincipal *principal, const char *model_name,
                             const char *target_host, char *err_buf, size_t err_cap, void *user) {
    (void)model_name; (void)target_host;
    bool *allow = (bool *)user;
    if (!*allow || strcmp(principal->tenant_id, "publisher") != 0) {
        snprintf(err_buf, err_cap, "explicit publish policy rejected caller");
        return -1;
    }
    return 0;
}

static int test_remote_hub_pull_and_push(void) {
    char tmp_dir[] = "/tmp/tripi_s8_t6.XXXXXX";
    CHECK(mkdtemp(tmp_dir) != NULL);

    TriPiAuthPrincipal admin = make_principal(TRIPI_AUTH_MODE_SCOPED, true, TRIPI_AUTH_SCOPE_ADMIN, "publisher");
    TriPiAuthPrincipal other_admin = make_principal(TRIPI_AUTH_MODE_SCOPED, true, TRIPI_AUTH_SCOPE_ADMIN, "other-org");
    char err[256] = {0};

    /* 1. Default config: remote hub STRICTLY OFF -> 503 on both /api/pull and /api/push! */
    TriPiOllamaHubConfig cfg;
    tripi_ollama_hub_config_default(&cfg, tmp_dir);
    cfg.admin_enabled = true;
    cfg.sync_on_commit = false;
    TriPiOllamaHub *hub = tripi_ollama_hub_create(&cfg, NULL, NULL, err, sizeof(err));
    CHECK(hub != NULL);

    TriPiHubPullRequest preq = { .model = "llama3:latest", .registry_host = "registry.trusted.example" };
    TriPiHubPushRequest push_req = { .model = "llama3:latest", .registry_host = "registry.trusted.example" };
    CHECK(tripi_ollama_hub_pull(hub, &admin, &preq, NULL, err, sizeof(err)) == TRIPI_HUB_ERR_REMOTE_DISABLED);
    CHECK(tripi_ollama_hub_error_http_status(TRIPI_HUB_ERR_REMOTE_DISABLED) == 503);
    CHECK(tripi_ollama_hub_push(hub, &admin, &push_req, NULL, err, sizeof(err)) == TRIPI_HUB_ERR_REMOTE_DISABLED);
    tripi_ollama_hub_destroy(hub);

    /* 2. Build mock 200 KiB remote blob + pinned manifest */
    const size_t blob_sz = 200u * 1024u;
    uint8_t *blob_buf = (uint8_t *)malloc(blob_sz);
    CHECK(blob_buf != NULL);
    for (size_t i = 0u; i < blob_sz; i++) blob_buf[i] = (uint8_t)((i * 131u + 19u) & 0xFFu);

    char blob_dig[TRIPI_HUB_DIGEST_BUF];
    compute_digest_str(blob_buf, blob_sz, blob_dig);

    char remote_mf[512];
    snprintf(remote_mf, sizeof(remote_mf),
             "{\"schema_version\":1,\"model\":\"org/model:v1\",\"model_digest\":\"%s\","
             "\"resident_bytes\":%zu,\"ttl_seconds\":300}",
             blob_dig, blob_sz);
    char mf_dig[TRIPI_HUB_DIGEST_BUF];
    compute_digest_str(remote_mf, strlen(remote_mf), mf_dig);

    MockHubRemote mr;
    memset(&mr, 0, sizeof(mr));
    mr.manifest_json = remote_mf;
    mr.manifest_len = strlen(remote_mf);
    mr.blob_data = blob_buf;
    mr.blob_len = blob_sz;

    /* 3. Enable remote hub with strict allowlist, verified TLS, pinned digest, max 5 redirects */
    bool allow_pub = false;
    tripi_ollama_hub_config_default(&cfg, tmp_dir);
    cfg.admin_enabled = true;
    cfg.sync_on_commit = false;
    cfg.remote.enabled = true;
    cfg.remote.allow_push = false; /* initially off to test push permission check */
    cfg.remote.require_https = true;
    cfg.remote.require_tls_verify = true;
    cfg.remote.require_pinned_digest = true;
    cfg.remote.enable_resume = true;
    cfg.remote.max_redirects = 5u;
    snprintf(cfg.remote.default_registry, sizeof(cfg.remote.default_registry), "registry.trusted.example");
    snprintf(cfg.remote.allowed_hosts[0], sizeof(cfg.remote.allowed_hosts[0]), "registry.trusted.example");
    snprintf(cfg.remote.allowed_hosts[1], sizeof(cfg.remote.allowed_hosts[1]), "cdn.trusted.example");
    cfg.remote.n_allowed_hosts = 2u;
    snprintf(cfg.remote.push_allowed_tenants[0], sizeof(cfg.remote.push_allowed_tenants[0]), "publisher");
    cfg.remote.n_push_allowed_tenants = 1u;
    snprintf(cfg.remote.auth_bearer, sizeof(cfg.remote.auth_bearer), "hub-secret-token-never-leak");
    cfg.remote.publish_authorize_fn = mock_publish_auth;
    cfg.remote.publish_authorize_user = &allow_pub;
    cfg.remote.transport.execute = mock_remote_execute;
    cfg.remote.transport.user = &mr;

    /* Pure URL/SSRF validator checks */
    CHECK(tripi_ollama_hub_validate_remote_url(&cfg.remote, "https://registry.trusted.example/v2/a", NULL, 0u, NULL, err, sizeof(err)) == TRIPI_HUB_OK);
    CHECK(tripi_ollama_hub_validate_remote_url(&cfg.remote, "http://registry.trusted.example/v2/a", NULL, 0u, NULL, err, sizeof(err)) == TRIPI_HUB_ERR_UNSAFE_URL);
    CHECK(tripi_ollama_hub_validate_remote_url(&cfg.remote, "file:///etc/passwd", NULL, 0u, NULL, err, sizeof(err)) == TRIPI_HUB_ERR_UNSAFE_URL);
    CHECK(tripi_ollama_hub_validate_remote_url(&cfg.remote, "https://registry.trusted.example@127.0.0.1/", NULL, 0u, NULL, err, sizeof(err)) == TRIPI_HUB_ERR_UNSAFE_URL);
    CHECK(tripi_ollama_hub_validate_remote_url(&cfg.remote, "https://127.0.0.1/v2", NULL, 0u, NULL, err, sizeof(err)) == TRIPI_HUB_ERR_UNSAFE_URL);
    CHECK(tripi_ollama_hub_validate_remote_url(&cfg.remote, "https://169.254.169.254/latest/meta-data", NULL, 0u, NULL, err, sizeof(err)) == TRIPI_HUB_ERR_UNSAFE_URL);
    CHECK(tripi_ollama_hub_validate_remote_url(&cfg.remote, "https://[::1]/v2", NULL, 0u, NULL, err, sizeof(err)) == TRIPI_HUB_ERR_UNSAFE_URL);
    CHECK(tripi_ollama_hub_validate_remote_url(&cfg.remote, "https://[::ffff:127.0.0.1]/v2", NULL, 0u, NULL, err, sizeof(err)) == TRIPI_HUB_ERR_UNSAFE_URL);
    CHECK(tripi_ollama_hub_validate_remote_url(&cfg.remote, "https://localhost/v2", NULL, 0u, NULL, err, sizeof(err)) == TRIPI_HUB_ERR_UNSAFE_URL);
    CHECK(tripi_ollama_hub_validate_remote_url(&cfg.remote, "https://0x7f000001/v2", NULL, 0u, NULL, err, sizeof(err)) == TRIPI_HUB_ERR_UNSAFE_URL);
    CHECK(tripi_ollama_hub_validate_remote_url(&cfg.remote, "https://evil.untrusted.example/v2", NULL, 0u, NULL, err, sizeof(err)) == TRIPI_HUB_ERR_HOST_NOT_ALLOWED);

    hub = tripi_ollama_hub_create(&cfg, NULL, NULL, err, sizeof(err));
    CHECK(hub != NULL);

    /* Reject floating unpinned tag */
    TriPiHubPullRequest unpinned = { .model = "org/model:latest", .registry_host = "registry.trusted.example" };
    CHECK(tripi_ollama_hub_pull(hub, &admin, &unpinned, NULL, err, sizeof(err)) == TRIPI_HUB_ERR_UNPINNED_REF);

    /* Reject non-allowlisted registry host */
    TriPiHubPullRequest bad_host = {
        .model = "org/model:v1", .registry_host = "evil.untrusted.example", .pinned_digest = mf_dig
    };
    CHECK(tripi_ollama_hub_pull(hub, &admin, &bad_host, NULL, err, sizeof(err)) == TRIPI_HUB_ERR_HOST_NOT_ALLOWED);

    /* Reject redirect loop exceeding max_redirects (5) */
    TriPiHubPullRequest pinned_req = {
        .model = "org/model:v1", .registry_host = "registry.trusted.example", .pinned_digest = mf_dig
    };
    mr.mode = MOCK_MODE_TOO_MANY_REDIRECTS;
    CHECK(tripi_ollama_hub_pull(hub, &admin, &pinned_req, NULL, err, sizeof(err)) == TRIPI_HUB_ERR_TOO_MANY_REDIRECTS);

    /* Reject redirect to untrusted host WITHOUT ever contacting it */
    mr.mode = MOCK_MODE_REDIRECT_UNTRUSTED;
    CHECK(tripi_ollama_hub_pull(hub, &admin, &pinned_req, NULL, err, sizeof(err)) == TRIPI_HUB_ERR_HOST_NOT_ALLOWED);
    CHECK(!mr.saw_untrusted_host);

    /* Reject redirect downgrading HTTPS -> HTTP */
    mr.mode = MOCK_MODE_REDIRECT_HTTP_DOWNGRADE;
    CHECK(tripi_ollama_hub_pull(hub, &admin, &pinned_req, NULL, err, sizeof(err)) == TRIPI_HUB_ERR_UNSAFE_URL);

    /* Reject post-DNS SSRF resolved private IP */
    mr.mode = MOCK_MODE_RESOLVED_SSRF_IP;
    CHECK(tripi_ollama_hub_pull(hub, &admin, &pinned_req, NULL, err, sizeof(err)) == TRIPI_HUB_ERR_UNSAFE_URL);

    /* Reject tampered manifest digest mismatch */
    mr.mode = MOCK_MODE_CORRUPT_MANIFEST;
    CHECK(tripi_ollama_hub_pull(hub, &admin, &pinned_req, NULL, err, sizeof(err)) == TRIPI_HUB_ERR_DIGEST_MISMATCH);

    /* Reject tampered blob digest mismatch (and no partial blob visible) */
    mr.mode = MOCK_MODE_CORRUPT_BLOB;
    CHECK(tripi_ollama_hub_pull(hub, &admin, &pinned_req, NULL, err, sizeof(err)) == TRIPI_HUB_ERR_DIGEST_MISMATCH);
    CHECK(tripi_ollama_hub_blob_head(hub, &admin, blob_dig, NULL, err, sizeof(err)) == TRIPI_HUB_ERR_BLOB_NOT_FOUND);

    /* Resumable partial transfer: interrupt mid-blob -> resume with 206 -> verified SHA-256 commit! */
    mr.mode = MOCK_MODE_INTERRUPT_THEN_RESUME;
    mr.interrupt_once_done = false;
    CHECK(tripi_ollama_hub_pull(hub, &admin, &pinned_req, NULL, err, sizeof(err)) == TRIPI_HUB_ERR_TRANSFER_INTERRUPTED);
    /* Incomplete blob MUST NOT be visible in blob store! */
    CHECK(tripi_ollama_hub_blob_head(hub, &admin, blob_dig, NULL, err, sizeof(err)) == TRIPI_HUB_ERR_BLOB_NOT_FOUND);

    /* Second attempt resumes via Range: bytes=<half>- and completes cleanly! */
    TriPiHubPullResult pres;
    CHECK(tripi_ollama_hub_pull(hub, &admin, &pinned_req, &pres, err, sizeof(err)) == TRIPI_HUB_OK);
    CHECK(pres.blobs_downloaded == 1u && pres.blobs_resumed == 1u && pres.blobs_reused == 0u);
    CHECK(tripi_ollama_hub_blob_head(hub, &admin, blob_dig, NULL, err, sizeof(err)) == TRIPI_HUB_OK);
    CHECK(!mr.saw_verify_tls_false);

    /* Verify cross-origin redirect strips bearer credentials AND discards 302 body bytes! */
    CHECK(tripi_ollama_hub_delete_model(hub, &admin, "org/model:v1", NULL, err, sizeof(err)) == TRIPI_HUB_OK);
    mr.mode = MOCK_MODE_REDIRECT_CROSS_ORIGIN_OK;
    CHECK(tripi_ollama_hub_pull(hub, &admin, &pinned_req, &pres, err, sizeof(err)) == TRIPI_HUB_OK);
    CHECK(pres.redirects_followed == 1u && pres.blobs_downloaded == 1u);
    CHECK(mr.saw_origin_auth_present && mr.saw_cross_origin_auth_stripped);

    /* 4. Push permission enforcement */
    mr.mode = MOCK_MODE_NORMAL;
    TriPiHubPushRequest preq_push = {
        .model = "org/model:v1", .registry_host = "registry.trusted.example"
    };
    /* allow_push == false -> 403 */
    CHECK(tripi_ollama_hub_push(hub, &admin, &preq_push, NULL, err, sizeof(err)) == TRIPI_HUB_ERR_PUSH_FORBIDDEN);
    tripi_ollama_hub_destroy(hub);

    /* Enable allow_push, test unauthorized tenant (403) & callback denial (403) & authorized push (200) */
    cfg.remote.allow_push = true;
    hub = tripi_ollama_hub_create(&cfg, NULL, NULL, err, sizeof(err));
    CHECK(hub != NULL);

    CHECK(tripi_ollama_hub_push(hub, &other_admin, &preq_push, NULL, err, sizeof(err)) == TRIPI_HUB_ERR_PUSH_FORBIDDEN);
    allow_pub = false;
    CHECK(tripi_ollama_hub_push(hub, &admin, &preq_push, NULL, err, sizeof(err)) == TRIPI_HUB_ERR_PUSH_FORBIDDEN);

    allow_pub = true;
    mr.remote_blob_present = 0;
    TriPiHubPushResult push_res;
    CHECK(tripi_ollama_hub_push(hub, &admin, &preq_push, &push_res, err, sizeof(err)) == TRIPI_HUB_OK);
    CHECK(push_res.blobs_pushed == 1u && push_res.blobs_skipped == 0u);
    CHECK(mr.put_blob_calls == 1 && mr.put_manifest_calls == 1 && mr.put_bytes_total > blob_sz);

    /* Second push with blob already on remote -> skips blob upload! */
    mr.remote_blob_present = 1;
    CHECK(tripi_ollama_hub_push(hub, &admin, &preq_push, &push_res, err, sizeof(err)) == TRIPI_HUB_OK);
    CHECK(push_res.blobs_pushed == 0u && push_res.blobs_skipped == 1u);

    /* Redirected push (307 on blob PUT + 308 on manifest PUT): readers MUST rewind cleanly! */
    mr.mode = MOCK_MODE_PUSH_REDIRECT_307_308;
    mr.remote_blob_present = 0;
    mr.put_blob_calls = 0;
    mr.put_manifest_calls = 0;
    mr.put_blob_final_bytes = 0u;
    mr.put_manifest_final_bytes = 0u;
    mr.put_blob_final_sha256[0] = '\0';
    mr.put_manifest_final_sha256[0] = '\0';
    mr.saw_push_cross_origin_auth_stripped = false;
    CHECK_MSG(tripi_ollama_hub_push(hub, &admin, &preq_push, &push_res, err, sizeof(err)) == TRIPI_HUB_OK,
              "redirected 307/308 push failed: %s", err);
    CHECK(push_res.blobs_pushed == 1u && push_res.blobs_skipped == 0u);
    CHECK(push_res.redirects_followed == 2u);
    CHECK(mr.put_blob_calls == 1 && mr.put_manifest_calls == 1);
    CHECK(mr.put_blob_final_bytes == blob_sz);
    CHECK(strcmp(mr.put_blob_final_sha256, blob_dig + 7) == 0);
    CHECK(mr.put_manifest_final_bytes > 0u);
    CHECK(strcmp(mr.put_manifest_final_sha256, push_res.manifest_digest + 7) == 0);
    CHECK(push_res.bytes_pushed == blob_sz + mr.put_manifest_final_bytes);
    CHECK(mr.saw_push_cross_origin_auth_stripped);

    free(blob_buf);
    tripi_ollama_hub_destroy(hub);
    rm_rf(tmp_dir);
    printf("[PASS] test_remote_hub_pull_and_push\n");
    return 0;
}

/* ============================================================================
 * Test 7: End-to-End HTTP Router Integration over socketpair() with H2 Auth
 * ============================================================================ */

typedef struct {
    const TriPiHttpRouter *router;
    int                    server_fd;
} DispatchArg;

static void *dispatch_thread_fn(void *arg) {
    DispatchArg *da = (DispatchArg *)arg;
    (void)tripi_http_dispatch_fd(da->router, da->server_fd);
    close(da->server_fd);
    return NULL;
}

static int http_roundtrip(const TriPiHttpRouter *router,
                          const char *raw_req, size_t req_len,
                          char *resp_buf, size_t resp_cap,
                          int *out_status) {
    int fds[2];
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, fds) != 0) return -1;

    DispatchArg da = { .router = router, .server_fd = fds[1] };
    pthread_t th;
    if (pthread_create(&th, NULL, dispatch_thread_fn, &da) != 0) {
        close(fds[0]);
        close(fds[1]);
        return -1;
    }

    size_t sent = 0u;
    while (sent < req_len) {
        ssize_t w = send(fds[0], raw_req + sent, req_len - sent, MSG_NOSIGNAL);
        if (w <= 0) break;
        sent += (size_t)w;
    }
    shutdown(fds[0], SHUT_WR);

    size_t got = 0u;
    while (got + 1u < resp_cap) {
        ssize_t r = recv(fds[0], resp_buf + got, resp_cap - 1u - got, 0);
        if (r <= 0) break;
        got += (size_t)r;
    }
    resp_buf[got] = '\0';
    close(fds[0]);
    pthread_join(th, NULL);

    if (out_status) {
        *out_status = 0;
        (void)sscanf(resp_buf, "HTTP/1.%*d %d", out_status);
    }
    return 0;
}

static int test_http_router_integration(void) {
    char tmp_dir[] = "/tmp/tripi_s8_t7.XXXXXX";
    CHECK(mkdtemp(tmp_dir) != NULL);

    /* Create real H2 scoped TriPiAuth with admin key + inference-only key */
    const char *admin_secret = "tripi-admin-super-secret-key-0001";
    const char *infer_secret = "tripi-infer-only-secret-key-0002";
    char admin_sha[TRIPI_SHA256_HEX], infer_sha[TRIPI_SHA256_HEX];
    tripi_sha256_bytes_hex(admin_secret, strlen(admin_secret), admin_sha);
    tripi_sha256_bytes_hex(infer_secret, strlen(infer_secret), infer_sha);

    char auth_json[1024];
    snprintf(auth_json, sizeof(auth_json),
             "{\"admin_enabled\":true,\"keys\":["
             "{\"key_id\":\"k-admin\",\"tenant_id\":\"ops\",\"key_sha256\":\"%s\","
             "\"scopes\":[\"inference\",\"metrics\",\"admin\"],"
             "\"rpm\":1000,\"max_concurrent\":16,\"tpm\":1000000},"
             "{\"key_id\":\"k-user\",\"tenant_id\":\"u1\",\"key_sha256\":\"%s\","
             "\"scopes\":[\"inference\"],"
             "\"rpm\":1000,\"max_concurrent\":16,\"tpm\":1000000}"
             "]}",
             admin_sha, infer_sha);

    TriPiAuth auth;
    memset(&auth, 0, sizeof(auth));
    char err[256] = {0};
    CHECK(tripi_auth_init_from_json(&auth, auth_json, strlen(auth_json), err, sizeof(err)) == 0);
    CHECK(tripi_auth_set_admin_enabled(&auth, true) == 0);

    TriPiOllamaHubConfig cfg;
    tripi_ollama_hub_config_default(&cfg, tmp_dir);
    cfg.auth = &auth;
    cfg.admin_enabled = true;
    cfg.sync_on_commit = false;
    TriPiOllamaHub *hub = tripi_ollama_hub_create(&cfg, NULL, NULL, err, sizeof(err));
    CHECK(hub != NULL);

    TriPiHttpTransport tp = { NULL, -1, 1024u * 1024u, NULL };
    TriPiHttpRouter router;
    tripi_http_router_init(&router, &tp);
    tripi_http_router_set_authz(&router, tripi_auth_http_authz_cb, &auth);
    CHECK(tripi_ollama_hub_register_routes(&router, hub) == 0);

    const char *blob = "HTTP_BLOB_PAYLOAD_123456";
    char dig[TRIPI_HUB_DIGEST_BUF];
    compute_digest_str(blob, strlen(blob), dig);

    char req[2048], resp[4096];
    int status = 0;

    /* 1. Unauthenticated POST /api/blobs -> 401 */
    int n = snprintf(req, sizeof(req),
                     "POST /api/blobs/%s HTTP/1.1\r\nHost: localhost\r\nContent-Length: %zu\r\n\r\n%s",
                     dig, strlen(blob), blob);
    CHECK(http_roundtrip(&router, req, (size_t)n, resp, sizeof(resp), &status) == 0);
    CHECK(status == 401);

    /* 2. Non-admin POST /api/blobs -> 403 */
    n = snprintf(req, sizeof(req),
                 "POST /api/blobs/%s HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer %s\r\n"
                 "Content-Length: %zu\r\n\r\n%s",
                 dig, infer_secret, strlen(blob), blob);
    CHECK(http_roundtrip(&router, req, (size_t)n, resp, sizeof(resp), &status) == 0);
    CHECK(status == 403);

    /* 3. Admin HEAD missing blob -> 404 */
    n = snprintf(req, sizeof(req),
                 "HEAD /api/blobs/%s HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer %s\r\n\r\n",
                 dig, admin_secret);
    CHECK(http_roundtrip(&router, req, (size_t)n, resp, sizeof(resp), &status) == 0);
    CHECK(status == 404);

    /* 4. Admin POST blob -> 201 Created */
    n = snprintf(req, sizeof(req),
                 "POST /api/blobs/%s HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer %s\r\n"
                 "Content-Length: %zu\r\n\r\n%s",
                 dig, admin_secret, strlen(blob), blob);
    CHECK(http_roundtrip(&router, req, (size_t)n, resp, sizeof(resp), &status) == 0);
    CHECK(status == 201 && strstr(resp, "Docker-Content-Digest:") != NULL);

    /* 5. Admin HEAD existing blob -> 200 OK */
    n = snprintf(req, sizeof(req),
                 "HEAD /api/blobs/%s HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer %s\r\n\r\n",
                 dig, admin_secret);
    CHECK(http_roundtrip(&router, req, (size_t)n, resp, sizeof(resp), &status) == 0);
    CHECK(status == 200 && strstr(resp, "X-TriPi-Blob-Size: 24") != NULL);

    /* 6. Admin POST /api/create -> 200 OK */
    char cbody[256];
    snprintf(cbody, sizeof(cbody), "{\"model\":\"http-m1\",\"from\":\"%s\"}", dig);
    n = snprintf(req, sizeof(req),
                 "POST /api/create HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer %s\r\n"
                 "Content-Length: %zu\r\n\r\n%s",
                 admin_secret, strlen(cbody), cbody);
    CHECK(http_roundtrip(&router, req, (size_t)n, resp, sizeof(resp), &status) == 0);
    CHECK(status == 200 && strstr(resp, "\"http-m1:latest\"") != NULL);

    /* 7. Admin POST /api/copy -> 200 OK */
    const char *cpbody = "{\"source\":\"http-m1\",\"destination\":\"http-m2\"}";
    n = snprintf(req, sizeof(req),
                 "POST /api/copy HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer %s\r\n"
                 "Content-Length: %zu\r\n\r\n%s",
                 admin_secret, strlen(cpbody), cpbody);
    CHECK(http_roundtrip(&router, req, (size_t)n, resp, sizeof(resp), &status) == 0);
    CHECK(status == 200);

    /* 8. Admin DELETE /api/delete -> 200 OK (shared blob preserved) */
    const char *dbody = "{\"model\":\"http-m1\"}";
    n = snprintf(req, sizeof(req),
                 "DELETE /api/delete HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer %s\r\n"
                 "Content-Length: %zu\r\n\r\n%s",
                 admin_secret, strlen(dbody), dbody);
    CHECK(http_roundtrip(&router, req, (size_t)n, resp, sizeof(resp), &status) == 0);
    CHECK(status == 200 && strstr(resp, "\"blobs_preserved\":1") != NULL);

    /* 9. Admin POST /api/pull when remote hub disabled -> 503 */
    const char *pbody = "{\"model\":\"foo:latest\"}";
    n = snprintf(req, sizeof(req),
                 "POST /api/pull HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer %s\r\n"
                 "Content-Length: %zu\r\n\r\n%s",
                 admin_secret, strlen(pbody), pbody);
    CHECK(http_roundtrip(&router, req, (size_t)n, resp, sizeof(resp), &status) == 0);
    CHECK(status == 503);

    tripi_ollama_hub_destroy(hub);
    tripi_auth_destroy(&auth);
    rm_rf(tmp_dir);
    printf("[PASS] test_http_router_integration\n");
    return 0;
}

/* ============================================================================
 * Test 8: Concurrent Multi-Threaded TSan Stress Test
 * ============================================================================ */

typedef struct {
    TriPiOllamaHub    *hub;
    TriPiAuthPrincipal admin;
    int                tid;
    int                errors;
} StressWorkerArg;

static void *stress_worker_fn(void *arg) {
    StressWorkerArg *wa = (StressWorkerArg *)arg;
    char err[256] = {0};

    for (int it = 0; it < 12; it++) {
        char payload[128];
        int plen = snprintf(payload, sizeof(payload), "worker-%d-iter-%d-model-weights", wa->tid, it);
        char dig[TRIPI_HUB_DIGEST_BUF];
        if (upload_bytes_helper(wa->hub, &wa->admin, payload, (size_t)plen, dig, NULL) != 0) {
            wa->errors++;
            break;
        }
        TriPiHubBlobInfo bi;
        if (tripi_ollama_hub_blob_head(wa->hub, &wa->admin, dig, &bi, err, sizeof(err)) != TRIPI_HUB_OK) {
            wa->errors++;
            break;
        }
        char m1[64], m2[64], cjson[256];
        snprintf(m1, sizeof(m1), "w%d-m%d", wa->tid, it);
        snprintf(m2, sizeof(m2), "w%d-c%d", wa->tid, it);
        snprintf(cjson, sizeof(cjson), "{\"model\":\"%s\",\"from\":\"%s\"}", m1, dig);

        if (tripi_ollama_hub_create_model_json(wa->hub, &wa->admin, cjson, strlen(cjson),
                                               NULL, err, sizeof(err)) != TRIPI_HUB_OK) {
            wa->errors++;
            break;
        }
        if (tripi_ollama_hub_copy_model(wa->hub, &wa->admin, m1, m2, NULL, err, sizeof(err)) != TRIPI_HUB_OK) {
            wa->errors++;
            break;
        }

        TriPiModelCatalog cat;
        if (tripi_ollama_hub_build_catalog(wa->hub, &cat, err, sizeof(err)) == TRIPI_HUB_OK) {
            tripi_model_catalog_free(&cat);
        }
        TriPiOllamaHubStats st;
        tripi_ollama_hub_get_stats(wa->hub, &st);

        TriPiHubDeleteResult d1, d2;
        if (tripi_ollama_hub_delete_model(wa->hub, &wa->admin, m1, &d1, err, sizeof(err)) != TRIPI_HUB_OK ||
            d1.blobs_preserved != 1u || d1.blobs_reclaimed != 0u) {
            wa->errors++;
            break;
        }
        if (tripi_ollama_hub_delete_model(wa->hub, &wa->admin, m2, &d2, err, sizeof(err)) != TRIPI_HUB_OK ||
            d2.blobs_reclaimed != 1u || d2.blobs_preserved != 0u) {
            wa->errors++;
            break;
        }
    }
    return NULL;
}

static int test_concurrent_tsan_stress(void) {
    char tmp_dir[] = "/tmp/tripi_s8_t8.XXXXXX";
    CHECK(mkdtemp(tmp_dir) != NULL);

    TriPiOllamaHubConfig cfg;
    tripi_ollama_hub_config_default(&cfg, tmp_dir);
    cfg.admin_enabled = true;
    cfg.sync_on_commit = false;
    cfg.max_manifests = 32u;

    char err[256] = {0};
    TriPiOllamaHub *hub = tripi_ollama_hub_create(&cfg, NULL, NULL, err, sizeof(err));
    CHECK(hub != NULL);

    enum { N_THREADS = 6 };
    pthread_t th[N_THREADS];
    StressWorkerArg args[N_THREADS];
    for (int i = 0; i < N_THREADS; i++) {
        args[i].hub = hub;
        args[i].admin = make_principal(TRIPI_AUTH_MODE_SCOPED, true, TRIPI_AUTH_SCOPE_ADMIN, "ops");
        args[i].tid = i;
        args[i].errors = 0;
        CHECK(pthread_create(&th[i], NULL, stress_worker_fn, &args[i]) == 0);
    }
    for (int i = 0; i < N_THREADS; i++) {
        pthread_join(th[i], NULL);
        CHECK_MSG(args[i].errors == 0, "stress worker %d had %d errors", i, args[i].errors);
    }

    TriPiOllamaHubStats st;
    tripi_ollama_hub_get_stats(hub, &st);
    CHECK(st.committed_blobs == 0u);
    CHECK(st.committed_manifests == 0u);
    CHECK(st.committed_blob_bytes == 0u);
    CHECK(st.total_blobs_reclaimed == (uint64_t)(N_THREADS * 12));
    CHECK(st.upload_stats.global_reserved_bytes == 0u);
    CHECK(st.upload_stats.active_uploads == 0u);

    tripi_ollama_hub_destroy(hub);
    rm_rf(tmp_dir);
    printf("[PASS] test_concurrent_tsan_stress\n");
    return 0;
}

/* ============================================================================
 * Test 9: Pre-Connect SSRF IPv4/IPv6 Pinning & HTTPS->HTTP / Bearer Downgrade
 * ============================================================================ */

typedef struct {
    const char *ips[4];
    int         fams[4];
    size_t      n_ips;
    int         resolve_calls;
    int         connect_calls;
} SsrResolveHookCtx;

static int ssrf_mock_resolve(const char *host, uint16_t port,
                             char out_ips[][64], int out_families[],
                             size_t max_ips, size_t *out_count, void *ctx) {
    (void)host; (void)port;
    SsrResolveHookCtx *sc = (SsrResolveHookCtx *)ctx;
    sc->resolve_calls++;
    size_t n = sc->n_ips < max_ips ? sc->n_ips : max_ips;
    for (size_t i = 0u; i < n; i++) {
        snprintf(out_ips[i], 64u, "%s", sc->ips[i]);
        out_families[i] = sc->fams[i];
    }
    *out_count = n;
    return 0;
}

static int ssrf_mock_connect_should_never_run(int family, const char *pinned_ip,
                                              uint16_t port, uint32_t timeout_ms,
                                              char *err_buf, size_t err_cap, void *ctx) {
    (void)family; (void)pinned_ip; (void)port; (void)timeout_ms;
    SsrResolveHookCtx *sc = (SsrResolveHookCtx *)ctx;
    sc->connect_calls++;
    snprintf(err_buf, err_cap, "unexpected connect_pinned call");
    return -1;
}

static int dummy_tls_connect(int fd, const char *sni_host, const char *ca_path,
                             bool verify_peer, uint32_t timeout_ms,
                             void **out_tls_conn, char *err_buf, size_t err_cap, void *ctx) {
    (void)fd; (void)sni_host; (void)ca_path; (void)verify_peer; (void)timeout_ms;
    (void)out_tls_conn; (void)ctx;
    snprintf(err_buf, err_cap, "dummy tls connect");
    return -1;
}
static ssize_t dummy_tls_read(void *c, void *b, size_t l, uint32_t t) { (void)c; (void)b; (void)l; (void)t; return -1; }
static int dummy_tls_write(void *c, const void *b, size_t l, uint32_t t) { (void)c; (void)b; (void)l; (void)t; return -1; }
static void dummy_tls_close(void *c) { (void)c; }

typedef struct {
    bool saw_bearer_on_http;
    int  calls;
} HttpBearerCheckCtx;

static int http_bearer_check_transport(const TriPiHubTransportReq *req,
                                       TriPiHubTransportResp *resp, void *user) {
    HttpBearerCheckCtx *hc = (HttpBearerCheckCtx *)user;
    hc->calls++;
    if (strncasecmp(req->url, "http://", 7u) == 0 && req->auth_bearer_opt != NULL) {
        hc->saw_bearer_on_http = true;
    }
    resp->http_status = 404;
    return 0;
}

static int test_ssrf_ipv4_ipv6_and_downgrade_rejection(void) {
    /* 1. Strict global-unicast IPv4/IPv6 allowlist (fail-closed on IPv6 & non-canonical) */
    const char *blocked_ips[] = {
        /* IPv4 non-global-unicast */
        "0.0.0.0", "0.1.2.3",
        "127.0.0.1", "127.255.255.254",
        "10.0.0.1", "10.255.255.255",
        "172.16.0.1", "172.31.255.255",
        "192.168.0.1", "192.168.255.255",
        "100.64.0.1", "100.127.255.254",
        "169.254.169.254", "169.254.0.1",
        "192.0.0.1", "192.0.2.1", "192.88.99.1",
        "198.18.0.1", "198.19.255.255", "198.51.100.1", "203.0.113.1",
        "224.0.0.1", "239.255.255.255", "240.0.0.1", "255.255.255.255",
        /* Obfuscated / unparseable (fail-closed) */
        "", "not-an-ip", "0177.0.0.1", "0x7f000001", "2130706433", "127.1",
        /* IPv6 non-global-unicast & fail-closed ranges */
        "::", "::1",
        "::ffff:127.0.0.1", "::ffff:169.254.169.254", "::ffff:93.184.216.34",
        "::ffff:0:93.184.216.34",
        "64:ff9b::93.184.216.34", "64:ff9b:1::1",
        "100::1",
        "fc00::1", "fd12:3456:789a::1",
        "fe80::1", "fe80::1%eth0", "fec0::1",
        "ff02::1", "ff00::1",
        "2001:db8::1", "2001::1", "2001:2::1", "2001:10::1", "2001:20::1",
        "2002:5db8:d822::1",
        "4000::1", "8000::1", "e000::1",
        "[::1]", "[fe80::1]", "[::ffff:127.0.0.1]",
    };
    for (size_t i = 0u; i < sizeof(blocked_ips) / sizeof(blocked_ips[0]); i++) {
        CHECK_MSG(tripi_ollama_hub_is_ssrf_ip(blocked_ips[i]),
                  "expected SSRF block for '%s'", blocked_ips[i]);
    }

    const char *allowed_ips[] = {
        "93.184.216.34", "1.1.1.1", "8.8.8.8", "172.32.0.1", "100.128.0.1",
        "2606:2800:220:1:248:1893:25c8:1946",
        "[2606:2800:220:1:248:1893:25c8:1946]",
        "2001:4860:4860::8888",
    };
    for (size_t i = 0u; i < sizeof(allowed_ips) / sizeof(allowed_ips[0]); i++) {
        CHECK_MSG(!tripi_ollama_hub_is_ssrf_ip(allowed_ips[i]),
                  "expected public global-unicast allow for '%s'", allowed_ips[i]);
    }

    /* 2. Pre-connect DNS dual-A / dual-AAAA SSRF rejection (connect_pinned NEVER called!) */
    char tmp_dir[] = "/tmp/tripi_s8_t9.XXXXXX";
    CHECK(mkdtemp(tmp_dir) != NULL);

    TriPiAuthPrincipal admin = make_principal(TRIPI_AUTH_MODE_SCOPED, true, TRIPI_AUTH_SCOPE_ADMIN, "ops");
    char err[256] = {0};

    SsrResolveHookCtx sc;
    memset(&sc, 0, sizeof(sc));
    TriPiOllamaHubConfig cfg;
    tripi_ollama_hub_config_default(&cfg, tmp_dir);
    cfg.admin_enabled = true;
    cfg.sync_on_commit = false;
    cfg.remote.enabled = true;
    cfg.remote.require_https = true;
    cfg.remote.require_tls_verify = true;
    cfg.remote.require_pinned_digest = true;
    snprintf(cfg.remote.default_registry, sizeof(cfg.remote.default_registry), "registry.trusted.example");
    snprintf(cfg.remote.allowed_hosts[0], sizeof(cfg.remote.allowed_hosts[0]), "registry.trusted.example");
    snprintf(cfg.remote.allowed_hosts[1], sizeof(cfg.remote.allowed_hosts[1]), "cdn.trusted.example");
    cfg.remote.n_allowed_hosts = 2u;
    cfg.remote.net_hooks.resolve_fn = ssrf_mock_resolve;
    cfg.remote.net_hooks.connect_pinned_fn = ssrf_mock_connect_should_never_run;
    cfg.remote.net_hooks.ctx = &sc;
    cfg.remote.net_hooks.tls_ops.connect_verified = dummy_tls_connect;
    cfg.remote.net_hooks.tls_ops.read = dummy_tls_read;
    cfg.remote.net_hooks.tls_ops.write_all = dummy_tls_write;
    cfg.remote.net_hooks.tls_ops.close = dummy_tls_close;

    TriPiOllamaHub *hub = tripi_ollama_hub_create(&cfg, NULL, NULL, err, sizeof(err));
    CHECK(hub != NULL);

    const char *pin = "sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    TriPiHubPullRequest preq = {
        .model = "org/model:v1",
        .registry_host = "registry.trusted.example",
        .pinned_digest = pin,
    };

    /* Dual-A with public IP first + metadata IP second -> blocked BEFORE connect! */
    sc.ips[0] = "93.184.216.34";    sc.fams[0] = AF_INET;
    sc.ips[1] = "169.254.169.254";  sc.fams[1] = AF_INET;
    sc.n_ips = 2u; sc.connect_calls = 0; sc.resolve_calls = 0;
    CHECK(tripi_ollama_hub_pull(hub, &admin, &preq, NULL, err, sizeof(err)) == TRIPI_HUB_ERR_UNSAFE_URL);
    CHECK(sc.resolve_calls == 1 && sc.connect_calls == 0);

    /* Dual-AAAA with public IPv6 first + ULA fd00::1 second -> blocked BEFORE connect! */
    sc.ips[0] = "2606:2800:220:1:248:1893:25c8:1946"; sc.fams[0] = AF_INET6;
    sc.ips[1] = "fd00::1";                            sc.fams[1] = AF_INET6;
    sc.n_ips = 2u; sc.connect_calls = 0; sc.resolve_calls = 0;
    CHECK(tripi_ollama_hub_pull(hub, &admin, &preq, NULL, err, sizeof(err)) == TRIPI_HUB_ERR_UNSAFE_URL);
    CHECK(sc.resolve_calls == 1 && sc.connect_calls == 0);

    /* IPv4-mapped IPv6 -> blocked BEFORE connect! */
    sc.ips[0] = "::ffff:93.184.216.34"; sc.fams[0] = AF_INET6;
    sc.n_ips = 1u; sc.connect_calls = 0; sc.resolve_calls = 0;
    CHECK(tripi_ollama_hub_pull(hub, &admin, &preq, NULL, err, sizeof(err)) == TRIPI_HUB_ERR_UNSAFE_URL);
    CHECK(sc.resolve_calls == 1 && sc.connect_calls == 0);

    /* Non-2000::/3 IPv6 (fail-closed) -> blocked BEFORE connect! */
    sc.ips[0] = "4000::1"; sc.fams[0] = AF_INET6;
    sc.n_ips = 1u; sc.connect_calls = 0; sc.resolve_calls = 0;
    CHECK(tripi_ollama_hub_pull(hub, &admin, &preq, NULL, err, sizeof(err)) == TRIPI_HUB_ERR_UNSAFE_URL);
    CHECK(sc.resolve_calls == 1 && sc.connect_calls == 0);
    tripi_ollama_hub_destroy(hub);

    /* 3. Unconditional https -> http redirect downgrade rejection EVEN when require_https = false! */
    MockHubRemote mr;
    memset(&mr, 0, sizeof(mr));
    mr.mode = MOCK_MODE_REDIRECT_HTTP_DOWNGRADE;
    cfg.remote.require_https = false;
    snprintf(cfg.remote.auth_bearer, sizeof(cfg.remote.auth_bearer), "secret-never-over-http");
    cfg.remote.transport.execute = mock_remote_execute;
    cfg.remote.transport.user = &mr;
    hub = tripi_ollama_hub_create(&cfg, NULL, NULL, err, sizeof(err));
    CHECK(hub != NULL);
    CHECK(tripi_ollama_hub_pull(hub, &admin, &preq, NULL, err, sizeof(err)) == TRIPI_HUB_ERR_UNSAFE_URL);
    tripi_ollama_hub_destroy(hub);

    /* 4. Bearer token NEVER transmitted over plaintext http:// even when require_https = false! */
    HttpBearerCheckCtx hbc = { .saw_bearer_on_http = false, .calls = 0 };
    snprintf(cfg.remote.allowed_hosts[2], sizeof(cfg.remote.allowed_hosts[2]), "registry.trusted.example:80");
    cfg.remote.n_allowed_hosts = 3u;
    cfg.remote.transport.execute = http_bearer_check_transport;
    cfg.remote.transport.user = &hbc;
    hub = tripi_ollama_hub_create(&cfg, NULL, NULL, err, sizeof(err));
    CHECK(hub != NULL);
    TriPiHubPullRequest http_req = {
        .model = "org/model:v1",
        .registry_host = "registry.trusted.example",
        .manifest_url_opt = "http://registry.trusted.example/v2/org/model/manifests/latest",
        .pinned_digest = pin,
    };
    (void)tripi_ollama_hub_pull(hub, &admin, &http_req, NULL, err, sizeof(err));
    CHECK(hbc.calls == 1 && !hbc.saw_bearer_on_http);

    tripi_ollama_hub_destroy(hub);
    rm_rf(tmp_dir);
    printf("[PASS] test_ssrf_ipv4_ipv6_and_downgrade_rejection\n");
    return 0;
}

/* ============================================================================
 * Test 10: Built-In Real HTTP/1.1 + TLS SNI Preservation, Streaming O(1) RSS,
 *          206 Resume & Quota-Counted Atomic Staging
 * ============================================================================ */

typedef enum {
    SRV_BLOB_CHUNKED = 0,
    SRV_BLOB_FIXED,
    SRV_BLOB_INTERRUPT_ONCE,
} LoopSrvBlobMode;

typedef struct {
    int              listen_fd;
    uint16_t         port;
    _Atomic int      stop_flag;
    pthread_mutex_t  mu;
    LoopSrvBlobMode  blob_mode;
    bool             interrupted_once;
    const char      *manifest_json;
    size_t           manifest_len;
    const uint8_t   *blob_data;
    size_t           blob_len;
    /* Observed wire invariants */
    bool             saw_origin_host;
    bool             saw_origin_bearer;
    bool             saw_cdn_host;
    bool             saw_cdn_bearer_leaked;
    bool             saw_range_header;
    uint64_t         put_blob_bytes;
    char             put_blob_sha256[TRIPI_SHA256_HEX];
    uint64_t         put_manifest_bytes;
    char             put_manifest_sha256[TRIPI_SHA256_HEX];
    int              put_blob_calls;
    int              put_manifest_calls;
    bool             redirect_puts;
    int              put_blob_redirects;
    int              put_manifest_redirects;
} HubLoopbackServer;

static int send_all_blocking(int fd, const void *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t off = 0u;
    while (off < len) {
        ssize_t w = send(fd, p + off, len - off, MSG_NOSIGNAL);
        if (w < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (w == 0) return -1;
        off += (size_t)w;
    }
    return 0;
}

static void handle_loopback_client(HubLoopbackServer *srv, int cfd) {
    char req_hdr[8192];
    size_t hlen = 0u, hdr_end = 0u;
    while (hdr_end == 0u && hlen + 1u < sizeof(req_hdr)) {
        ssize_t r = recv(cfd, req_hdr + hlen, sizeof(req_hdr) - 1u - hlen, 0);
        if (r <= 0) return;
        hlen += (size_t)r;
        req_hdr[hlen] = '\0';
        char *eoh = strstr(req_hdr, "\r\n\r\n");
        if (eoh) hdr_end = (size_t)(eoh - req_hdr) + 4u;
    }
    if (hdr_end == 0u) return;

    char method[16] = {0}, target[512] = {0};
    if (sscanf(req_hdr, "%15s %511s HTTP/1.", method, target) != 2) return;

    char host_val[256] = {0};
    bool has_auth = false;
    uint64_t range_start = 0u;
    bool has_range = false;
    uint64_t req_cl = 0u;
    bool has_cl = false;

    const char *p = strstr(req_hdr, "\r\n");
    if (p) p += 2;
    const char *end = req_hdr + hdr_end - 2u;
    while (p && p < end) {
        const char *eol = strstr(p, "\r\n");
        if (!eol || eol == p) break;
        if (strncasecmp(p, "Host:", 5u) == 0) {
            const char *v = p + 5u;
            while (v < eol && (*v == ' ' || *v == '\t')) v++;
            size_t vl = (size_t)(eol - v);
            if (vl >= sizeof(host_val)) vl = sizeof(host_val) - 1u;
            memcpy(host_val, v, vl);
            host_val[vl] = '\0';
        } else if (strncasecmp(p, "Authorization:", 14u) == 0) {
            has_auth = true;
        } else if (strncasecmp(p, "Range: bytes=", 13u) == 0) {
            range_start = strtoull(p + 13u, NULL, 10);
            has_range = true;
        } else if (strncasecmp(p, "Content-Length:", 15u) == 0) {
            req_cl = strtoull(p + 15u, NULL, 10);
            has_cl = true;
        }
        p = eol + 2;
    }

    bool is_origin = (strncmp(host_val, "registry.trusted.example", 24u) == 0);
    bool is_cdn    = (strncmp(host_val, "cdn.trusted.example", 19u) == 0);

    pthread_mutex_lock(&srv->mu);
    if (is_origin) {
        srv->saw_origin_host = true;
        if (has_auth) srv->saw_origin_bearer = true;
    }
    if (is_cdn) {
        srv->saw_cdn_host = true;
        if (has_auth) srv->saw_cdn_bearer_leaked = true;
    }
    if (has_range) srv->saw_range_header = true;
    LoopSrvBlobMode bmode = srv->blob_mode;
    bool already_interrupted = srv->interrupted_once;
    const char *mf_json = srv->manifest_json;
    size_t mf_len = srv->manifest_len;
    const uint8_t *bdata = srv->blob_data;
    size_t blen = srv->blob_len;
    pthread_mutex_unlock(&srv->mu);

    char resp_hdr[1024];
    if (strcmp(method, "HEAD") == 0) {
        int n = snprintf(resp_hdr, sizeof(resp_hdr),
                         "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
        (void)send_all_blocking(cfd, resp_hdr, (size_t)n);
        return;
    }

    if (strcmp(method, "PUT") == 0) {
        TriPiSha256 sha;
        tripi_sha256_init(&sha);
        uint64_t got = 0u;
        size_t extra = hlen - hdr_end;
        if (extra > 0u) {
            if (has_cl && (uint64_t)extra > req_cl) extra = (size_t)req_cl;
            tripi_sha256_update(&sha, (const uint8_t *)(req_hdr + hdr_end), extra);
            got += (uint64_t)extra;
        }
        uint8_t *buf = (uint8_t *)malloc(65536u);
        if (buf) {
            while (!has_cl || got < req_cl) {
                size_t want = 65536u;
                if (has_cl && (req_cl - got) < (uint64_t)want) want = (size_t)(req_cl - got);
                ssize_t r = recv(cfd, buf, want, 0);
                if (r <= 0) break;
                tripi_sha256_update(&sha, buf, (size_t)r);
                got += (uint64_t)r;
            }
            free(buf);
        }
        uint8_t dig[32];
        char hex[TRIPI_SHA256_HEX];
        tripi_sha256_final(&sha, dig);
        tripi_sha256_hex(dig, hex);

        bool do_redir_put = false;
        pthread_mutex_lock(&srv->mu);
        do_redir_put = srv->redirect_puts && is_origin;
        if (do_redir_put) {
            if (strstr(target, "/blobs/") != NULL) srv->put_blob_redirects++;
            else if (strstr(target, "/manifests/") != NULL) srv->put_manifest_redirects++;
        } else if (strstr(target, "/blobs/") != NULL) {
            srv->put_blob_calls++;
            srv->put_blob_bytes = got;
            snprintf(srv->put_blob_sha256, sizeof(srv->put_blob_sha256), "%s", hex);
        } else if (strstr(target, "/manifests/") != NULL) {
            srv->put_manifest_calls++;
            srv->put_manifest_bytes = got;
            snprintf(srv->put_manifest_sha256, sizeof(srv->put_manifest_sha256), "%s", hex);
        }
        pthread_mutex_unlock(&srv->mu);

        if (do_redir_put) {
            if (strstr(target, "/blobs/") != NULL) {
                int n = snprintf(resp_hdr, sizeof(resp_hdr),
                                 "HTTP/1.1 307 Temporary Redirect\r\n"
                                 "Location: https://cdn.trusted.example/cdn-put/blobs/data\r\n"
                                 "Content-Length: 0\r\nConnection: close\r\n\r\n");
                (void)send_all_blocking(cfd, resp_hdr, (size_t)n);
            } else {
                int n = snprintf(resp_hdr, sizeof(resp_hdr),
                                 "HTTP/1.1 308 Permanent Redirect\r\n"
                                 "Location: https://cdn.trusted.example/cdn-put/manifests/data\r\n"
                                 "Content-Length: 0\r\nConnection: close\r\n\r\n");
                (void)send_all_blocking(cfd, resp_hdr, (size_t)n);
            }
            return;
        }
        int n = snprintf(resp_hdr, sizeof(resp_hdr),
                         "HTTP/1.1 201 Created\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
        (void)send_all_blocking(cfd, resp_hdr, (size_t)n);
        return;
    }

    if (strstr(target, "/manifests/") != NULL) {
        int n = snprintf(resp_hdr, sizeof(resp_hdr),
                         "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                         "Content-Length: %zu\r\nConnection: close\r\n\r\n", mf_len);
        (void)send_all_blocking(cfd, resp_hdr, (size_t)n);
        (void)send_all_blocking(cfd, mf_json, mf_len);
        return;
    }

    /* Blob GET: origin redirects 302 -> https://cdn.trusted.example/cdn-blobs/data */
    if (is_origin && strstr(target, "/blobs/") != NULL) {
        int n = snprintf(resp_hdr, sizeof(resp_hdr),
                         "HTTP/1.1 302 Found\r\n"
                         "Location: https://cdn.trusted.example/cdn-blobs/data\r\n"
                         "Content-Length: 14\r\nConnection: close\r\n\r\nredirect body!");
        (void)send_all_blocking(cfd, resp_hdr, (size_t)n);
        return;
    }

    /* CDN blob delivery */
    if (bmode == SRV_BLOB_INTERRUPT_ONCE && !already_interrupted) {
        pthread_mutex_lock(&srv->mu);
        srv->interrupted_once = true;
        pthread_mutex_unlock(&srv->mu);
        size_t half = blen / 2u;
        int n = snprintf(resp_hdr, sizeof(resp_hdr),
                         "HTTP/1.1 200 OK\r\nContent-Length: %zu\r\nConnection: close\r\n\r\n", blen);
        (void)send_all_blocking(cfd, resp_hdr, (size_t)n);
        (void)send_all_blocking(cfd, bdata, half);
        return; /* abrupt close after half -> triggers interrupted resume staging! */
    }

    if (has_range) {
        size_t start = (range_start < (uint64_t)blen) ? (size_t)range_start : blen;
        size_t rem = blen - start;
        int n = snprintf(resp_hdr, sizeof(resp_hdr),
                         "HTTP/1.1 206 Partial Content\r\n"
                         "Content-Range: bytes %zu-%zu/%zu\r\n"
                         "Content-Length: %zu\r\nConnection: close\r\n\r\n",
                         start, blen > 0u ? (blen - 1u) : 0u, blen, rem);
        (void)send_all_blocking(cfd, resp_hdr, (size_t)n);
        if (rem > 0u) (void)send_all_blocking(cfd, bdata + start, rem);
        return;
    }

    if (bmode == SRV_BLOB_CHUNKED) {
        int n = snprintf(resp_hdr, sizeof(resp_hdr),
                         "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n");
        if (send_all_blocking(cfd, resp_hdr, (size_t)n) != 0) return;
        size_t off = 0u;
        while (off < blen) {
            size_t take = (blen - off < 65536u) ? (blen - off) : 65536u;
            char csz[32];
            int cn = snprintf(csz, sizeof(csz), "%zx\r\n", take);
            if (send_all_blocking(cfd, csz, (size_t)cn) != 0 ||
                send_all_blocking(cfd, bdata + off, take) != 0 ||
                send_all_blocking(cfd, "\r\n", 2u) != 0) {
                return;
            }
            off += take;
        }
        (void)send_all_blocking(cfd, "0\r\n\r\n", 5u);
        return;
    }

    int n = snprintf(resp_hdr, sizeof(resp_hdr),
                     "HTTP/1.1 200 OK\r\nContent-Length: %zu\r\nConnection: close\r\n\r\n", blen);
    if (send_all_blocking(cfd, resp_hdr, (size_t)n) == 0) {
        (void)send_all_blocking(cfd, bdata, blen);
    }
}

static void *hub_loopback_server_thread(void *arg) {
    HubLoopbackServer *srv = (HubLoopbackServer *)arg;
    while (!atomic_load(&srv->stop_flag)) {
        struct pollfd pfd = { .fd = srv->listen_fd, .events = POLLIN, .revents = 0 };
        int pr = poll(&pfd, 1, 50);
        if (pr <= 0) continue;
        int cfd = accept(srv->listen_fd, NULL, NULL);
        if (cfd < 0) continue;
        handle_loopback_client(srv, cfd);
        close(cfd);
    }
    return NULL;
}

typedef struct {
    uint16_t server_port;
    int      connect_count;
    char     pinned_ips[16][64];
    int      pinned_fams[16];
    int      tls_count;
    char     sni_hosts[16][128];
    char     ca_paths[16][128];
    bool     all_verify_peer;
    bool     saw_ip_as_sni;
} BuiltinNetProbe;

static int probe_resolve_fn(const char *host, uint16_t port,
                            char out_ips[][64], int out_families[],
                            size_t max_ips, size_t *out_count, void *ctx) {
    (void)port; (void)ctx;
    if (max_ips < 1u) return -1;
    if (strcmp(host, "registry.trusted.example") == 0) {
        snprintf(out_ips[0], 64u, "93.184.216.34");
        out_families[0] = AF_INET;
        *out_count = 1u;
        return 0;
    }
    if (strcmp(host, "cdn.trusted.example") == 0) {
        snprintf(out_ips[0], 64u, "2606:2800:220:1:248:1893:25c8:1946");
        out_families[0] = AF_INET6;
        *out_count = 1u;
        return 0;
    }
    return -1;
}

static int probe_connect_pinned_fn(int family, const char *pinned_ip,
                                   uint16_t port, uint32_t timeout_ms,
                                   char *err_buf, size_t err_cap, void *ctx) {
    (void)port; (void)timeout_ms;
    BuiltinNetProbe *pr = (BuiltinNetProbe *)ctx;
    if (pr->connect_count < 16) {
        snprintf(pr->pinned_ips[pr->connect_count], 64u, "%s", pinned_ip);
        pr->pinned_fams[pr->connect_count] = family;
    }
    pr->connect_count++;

    int fd = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (fd < 0) {
        snprintf(err_buf, err_cap, "socket failed");
        return -1;
    }
    struct sockaddr_in sa;
    memset(&sa, 0, sizeof(sa));
    sa.sin_family = AF_INET;
    sa.sin_port   = htons(pr->server_port);
    sa.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (connect(fd, (const struct sockaddr *)&sa, sizeof(sa)) != 0) {
        snprintf(err_buf, err_cap, "loopback connect failed: %s", strerror(errno));
        close(fd);
        return -1;
    }
    return fd;
}

typedef struct {
    int fd;
} PassthroughTlsConn;

static int probe_tls_connect_verified(int fd, const char *sni_host, const char *ca_path,
                                      bool verify_peer, uint32_t timeout_ms,
                                      void **out_tls_conn,
                                      char *err_buf, size_t err_cap, void *ctx) {
    (void)timeout_ms;
    BuiltinNetProbe *pr = (BuiltinNetProbe *)ctx;
    if (!verify_peer) pr->all_verify_peer = false;
    struct in_addr a4;
    struct in6_addr a6;
    if (inet_pton(AF_INET, sni_host, &a4) == 1 || inet_pton(AF_INET6, sni_host, &a6) == 1) {
        pr->saw_ip_as_sni = true;
    }
    if (pr->tls_count < 16) {
        snprintf(pr->sni_hosts[pr->tls_count], 128u, "%s", sni_host ? sni_host : "");
        snprintf(pr->ca_paths[pr->tls_count], 128u, "%s", ca_path ? ca_path : "");
    }
    pr->tls_count++;

    PassthroughTlsConn *c = (PassthroughTlsConn *)malloc(sizeof(*c));
    if (!c) {
        snprintf(err_buf, err_cap, "OOM");
        return -1;
    }
    c->fd = fd;
    *out_tls_conn = c;
    return 0;
}

static ssize_t probe_tls_read(void *tls_conn, void *buf, size_t len, uint32_t timeout_ms) {
    PassthroughTlsConn *c = (PassthroughTlsConn *)tls_conn;
    struct pollfd pfd = { .fd = c->fd, .events = POLLIN, .revents = 0 };
    int pr = poll(&pfd, 1, (int)timeout_ms);
    if (pr == 0) { errno = EAGAIN; return -1; }
    if (pr < 0) return -1;
    return recv(c->fd, buf, len, 0);
}

static int probe_tls_write_all(void *tls_conn, const void *buf, size_t len, uint32_t timeout_ms) {
    (void)timeout_ms;
    PassthroughTlsConn *c = (PassthroughTlsConn *)tls_conn;
    return send_all_blocking(c->fd, buf, len);
}

static void probe_tls_close(void *tls_conn) {
    free(tls_conn);
}

static int test_builtin_http_tls_sni_streaming_and_quota(void) {
    char tmp_dir[] = "/tmp/tripi_s8_t10.XXXXXX";
    CHECK(mkdtemp(tmp_dir) != NULL);

    /* Multi-MB payload to verify streaming O(1)-RSS upload + download */
#if defined(__SANITIZE_THREAD__)
    const size_t blob_sz = 4u * 1024u * 1024u;
#else
    const size_t blob_sz = 8u * 1024u * 1024u;
#endif
    uint8_t *blob_buf = (uint8_t *)malloc(blob_sz);
    CHECK(blob_buf != NULL);
    for (size_t i = 0u; i < blob_sz; i++) blob_buf[i] = (uint8_t)((i * 73u + 11u) & 0xFFu);

    char blob_dig[TRIPI_HUB_DIGEST_BUF];
    compute_digest_str(blob_buf, blob_sz, blob_dig);

    char remote_mf[512];
    snprintf(remote_mf, sizeof(remote_mf),
             "{\"schema_version\":1,\"model\":\"org/stream:v1\",\"model_digest\":\"%s\","
             "\"resident_bytes\":%zu,\"ttl_seconds\":300}",
             blob_dig, blob_sz);
    char mf_dig[TRIPI_HUB_DIGEST_BUF];
    compute_digest_str(remote_mf, strlen(remote_mf), mf_dig);

    /* Start local loopback HTTP/1.1 test server */
    int lfd = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
    CHECK(lfd >= 0);
    int opt = 1;
    (void)setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
    struct sockaddr_in bind_sa;
    memset(&bind_sa, 0, sizeof(bind_sa));
    bind_sa.sin_family = AF_INET;
    bind_sa.sin_port   = 0;
    bind_sa.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    CHECK(bind(lfd, (const struct sockaddr *)&bind_sa, sizeof(bind_sa)) == 0);
    socklen_t slen = (socklen_t)sizeof(bind_sa);
    CHECK(getsockname(lfd, (struct sockaddr *)&bind_sa, &slen) == 0);
    CHECK(listen(lfd, 16) == 0);

    HubLoopbackServer srv;
    memset(&srv, 0, sizeof(srv));
    srv.listen_fd     = lfd;
    srv.port          = ntohs(bind_sa.sin_port);
    srv.blob_mode     = SRV_BLOB_CHUNKED;
    srv.manifest_json = remote_mf;
    srv.manifest_len  = strlen(remote_mf);
    srv.blob_data     = blob_buf;
    srv.blob_len      = blob_sz;
    atomic_init(&srv.stop_flag, 0);
    CHECK(pthread_mutex_init(&srv.mu, NULL) == 0);

    pthread_t srv_th;
    CHECK(pthread_create(&srv_th, NULL, hub_loopback_server_thread, &srv) == 0);

    TriPiAuthPrincipal admin = make_principal(TRIPI_AUTH_MODE_SCOPED, true, TRIPI_AUTH_SCOPE_ADMIN, "ops");
    char err[256] = {0};

    /* 1. Fail-closed when built-in transport used for https:// without TLS runtime */
    TriPiOllamaHubConfig cfg;
    tripi_ollama_hub_config_default(&cfg, tmp_dir);
    cfg.admin_enabled = true;
    cfg.sync_on_commit = false;
    cfg.remote.enabled = true;
    cfg.remote.require_https = true;
    cfg.remote.require_tls_verify = true;
    cfg.remote.require_pinned_digest = true;
    snprintf(cfg.remote.default_registry, sizeof(cfg.remote.default_registry), "registry.trusted.example");
    snprintf(cfg.remote.allowed_hosts[0], sizeof(cfg.remote.allowed_hosts[0]), "registry.trusted.example");
    snprintf(cfg.remote.allowed_hosts[1], sizeof(cfg.remote.allowed_hosts[1]), "cdn.trusted.example");
    cfg.remote.n_allowed_hosts = 2u;

    TriPiOllamaHub *hub_notls = tripi_ollama_hub_create(&cfg, NULL, NULL, err, sizeof(err));
    CHECK(hub_notls != NULL);
    TriPiHubPullRequest preq = {
        .model = "org/stream:v1",
        .registry_host = "registry.trusted.example",
        .pinned_digest = mf_dig,
    };
    /* Note: test-ollama-hub-unit does not link tripi_tls.c, so default_tls_ops fails closed! */
    TriPiHubTlsOps check_ops;
    if (tripi_ollama_hub_default_tls_ops(&check_ops) != 0) {
        CHECK(tripi_ollama_hub_pull(hub_notls, &admin, &preq, NULL, err, sizeof(err)) ==
              TRIPI_HUB_ERR_REMOTE_ERROR);
    }
    tripi_ollama_hub_destroy(hub_notls);

    /* 2. Built-in real HTTP/1.1 + pinned IPv4/IPv6 + SNI host preservation + chunked streaming pull */
    BuiltinNetProbe probe;
    memset(&probe, 0, sizeof(probe));
    probe.server_port = srv.port;
    probe.all_verify_peer = true;

    cfg.remote.allow_push = true;
    cfg.remote.enable_resume = true;
    snprintf(cfg.remote.auth_bearer, sizeof(cfg.remote.auth_bearer), "built-in-secret-token");
    snprintf(cfg.remote.ca_bundle_path, sizeof(cfg.remote.ca_bundle_path), "/etc/ssl/custom-ca.pem");
    cfg.remote.net_hooks.resolve_fn = probe_resolve_fn;
    cfg.remote.net_hooks.connect_pinned_fn = probe_connect_pinned_fn;
    cfg.remote.net_hooks.ctx = &probe;
    cfg.remote.net_hooks.tls_ops.connect_verified = probe_tls_connect_verified;
    cfg.remote.net_hooks.tls_ops.read = probe_tls_read;
    cfg.remote.net_hooks.tls_ops.write_all = probe_tls_write_all;
    cfg.remote.net_hooks.tls_ops.close = probe_tls_close;
    cfg.remote.net_hooks.tls_ops.ctx = &probe;
    /* Explicitly NULL transport.execute -> runs hub_builtin_transport_execute()! */
    cfg.remote.transport.execute = NULL;

    TriPiOllamaHub *hub = tripi_ollama_hub_create(&cfg, NULL, NULL, err, sizeof(err));
    CHECK(hub != NULL);

    uint64_t rss_before = read_self_rss_bytes();
    TriPiHubPullResult pres;
    CHECK_MSG(tripi_ollama_hub_pull(hub, &admin, &preq, &pres, err, sizeof(err)) == TRIPI_HUB_OK,
              "builtin pull failed: %s", err);
    uint64_t rss_after = read_self_rss_bytes();
    if (rss_before > 0u && rss_after > rss_before) {
        CHECK_MSG((rss_after - rss_before) < (8ULL << 20),
                  "streaming pull RSS delta %" PRIu64 " exceeded O(1) bound", rss_after - rss_before);
    }

    CHECK(pres.blobs_downloaded == 1u && pres.redirects_followed == 1u);
    CHECK(probe.all_verify_peer && !probe.saw_ip_as_sni);
    CHECK(probe.connect_count == 3 && probe.tls_count == 3);
    /* Hop 0: manifest on origin IPv4 93.184.216.34, SNI registry.trusted.example */
    CHECK(strcmp(probe.pinned_ips[0], "93.184.216.34") == 0 && probe.pinned_fams[0] == AF_INET);
    CHECK(strcmp(probe.sni_hosts[0], "registry.trusted.example") == 0);
    CHECK(strcmp(probe.ca_paths[0], "/etc/ssl/custom-ca.pem") == 0);
    /* Hop 1: blob on origin -> 302 redirect */
    CHECK(strcmp(probe.pinned_ips[1], "93.184.216.34") == 0);
    CHECK(strcmp(probe.sni_hosts[1], "registry.trusted.example") == 0);
    /* Hop 2: blob on CDN IPv6 2606:... -> SNI MUST be original hostname "cdn.trusted.example"! */
    CHECK(strcmp(probe.pinned_ips[2], "2606:2800:220:1:248:1893:25c8:1946") == 0 &&
          probe.pinned_fams[2] == AF_INET6);
    CHECK(strcmp(probe.sni_hosts[2], "cdn.trusted.example") == 0);
    CHECK(strcmp(probe.ca_paths[2], "/etc/ssl/custom-ca.pem") == 0);

    pthread_mutex_lock(&srv.mu);
    CHECK(srv.saw_origin_host && srv.saw_origin_bearer);
    CHECK(srv.saw_cdn_host && !srv.saw_cdn_bearer_leaked);
    pthread_mutex_unlock(&srv.mu);

    TriPiHubBlobInfo binfo;
    CHECK(tripi_ollama_hub_blob_head(hub, &admin, blob_dig, &binfo, err, sizeof(err)) == TRIPI_HUB_OK);
    CHECK(binfo.size_bytes == blob_sz);

    /* 3. Built-in streaming O(1)-RSS push of multi-MB blob + manifest */
    TriPiHubPushRequest push_req = {
        .model = "org/stream:v1",
        .registry_host = "registry.trusted.example",
    };
    rss_before = read_self_rss_bytes();
    TriPiHubPushResult push_res;
    CHECK_MSG(tripi_ollama_hub_push(hub, &admin, &push_req, &push_res, err, sizeof(err)) == TRIPI_HUB_OK,
              "builtin push failed: %s", err);
    rss_after = read_self_rss_bytes();
    if (rss_before > 0u && rss_after > rss_before) {
        CHECK_MSG((rss_after - rss_before) < (8ULL << 20),
                  "streaming push RSS delta %" PRIu64 " exceeded O(1) bound", rss_after - rss_before);
    }
    CHECK(push_res.blobs_pushed == 1u && push_res.blobs_skipped == 0u);
    pthread_mutex_lock(&srv.mu);
    CHECK(srv.put_blob_calls == 1 && srv.put_manifest_calls == 1);
    CHECK(srv.put_blob_bytes == blob_sz);
    CHECK(strcmp(srv.put_blob_sha256, blob_dig + 7) == 0);
    /* 3b. Built-in HTTP/1.1 streaming push with 307 (blob) + 308 (manifest) redirects:
     *     readers MUST rewind cleanly and deliver full Content-Length + exact SHA-256! */
    srv.redirect_puts = true;
    srv.put_blob_calls = 0;
    srv.put_manifest_calls = 0;
    srv.put_blob_bytes = 0u;
    srv.put_manifest_bytes = 0u;
    srv.put_blob_sha256[0] = '\0';
    srv.put_manifest_sha256[0] = '\0';
    srv.put_blob_redirects = 0;
    srv.put_manifest_redirects = 0;
    srv.saw_cdn_bearer_leaked = false;
    pthread_mutex_unlock(&srv.mu);

    TriPiHubPushResult redir_push_res;
    CHECK_MSG(tripi_ollama_hub_push(hub, &admin, &push_req, &redir_push_res, err, sizeof(err)) == TRIPI_HUB_OK,
              "builtin 307/308 redirected push failed: %s", err);
    CHECK(redir_push_res.blobs_pushed == 1u && redir_push_res.blobs_skipped == 0u);
    CHECK(redir_push_res.redirects_followed == 2u);
    pthread_mutex_lock(&srv.mu);
    CHECK(srv.put_blob_redirects == 1 && srv.put_manifest_redirects == 1);
    CHECK(srv.put_blob_calls == 1 && srv.put_manifest_calls == 1);
    CHECK(srv.put_blob_bytes == blob_sz);
    CHECK(strcmp(srv.put_blob_sha256, blob_dig + 7) == 0);
    CHECK(srv.put_manifest_bytes > 0u);
    CHECK(strcmp(srv.put_manifest_sha256, redir_push_res.manifest_digest + 7) == 0);
    CHECK(redir_push_res.bytes_pushed == blob_sz + srv.put_manifest_bytes);
    CHECK(!srv.saw_cdn_bearer_leaked);
    srv.redirect_puts = false;
    pthread_mutex_unlock(&srv.mu);

    /* 4. Built-in HTTP/1.1 interrupted transfer -> atomic rename to resume part -> 206 Range resume! */
    CHECK(tripi_ollama_hub_delete_model(hub, &admin, "org/stream:v1", NULL, err, sizeof(err)) == TRIPI_HUB_OK);
    pthread_mutex_lock(&srv.mu);
    srv.blob_mode = SRV_BLOB_INTERRUPT_ONCE;
    srv.interrupted_once = false;
    srv.saw_range_header = false;
    pthread_mutex_unlock(&srv.mu);

    CHECK(tripi_ollama_hub_pull(hub, &admin, &preq, NULL, err, sizeof(err)) ==
          TRIPI_HUB_ERR_TRANSFER_INTERRUPTED);
    CHECK(tripi_ollama_hub_blob_head(hub, &admin, blob_dig, NULL, err, sizeof(err)) ==
          TRIPI_HUB_ERR_BLOB_NOT_FOUND);

    CHECK_MSG(tripi_ollama_hub_pull(hub, &admin, &preq, &pres, err, sizeof(err)) == TRIPI_HUB_OK,
              "builtin resumed pull failed: %s", err);
    CHECK(pres.blobs_downloaded == 1u && pres.blobs_resumed == 1u);
    pthread_mutex_lock(&srv.mu);
    CHECK(srv.saw_range_header);
    pthread_mutex_unlock(&srv.mu);

    char rdir[TRIPI_HUB_MAX_PATH_LEN], tdir[TRIPI_HUB_MAX_PATH_LEN];
    snprintf(rdir, sizeof(rdir), "%s/hub_resume", tmp_dir);
    snprintf(tdir, sizeof(tdir), "%s/blobs/.tmp", tmp_dir);
    CHECK(count_dir_entries(rdir) == 0u);
    CHECK(count_dir_entries(tdir) == 0u);
    tripi_ollama_hub_destroy(hub);

    /* 5. Quota-counted atomic staging: blob exceeds blob_quota_bytes -> 507 + zero leaked files/quota! */
    char tmp_q[] = "/tmp/tripi_s8_t10q.XXXXXX";
    CHECK(mkdtemp(tmp_q) != NULL);
    TriPiOllamaHubConfig qcfg = cfg;
    qcfg.store_dir = tmp_q;
    qcfg.blob_quota_bytes = 256u * 1024u;
    qcfg.blob_max_bytes = 16u * 1024u * 1024u;

    pthread_mutex_lock(&srv.mu);
    srv.blob_mode = SRV_BLOB_FIXED;
    pthread_mutex_unlock(&srv.mu);

    TriPiOllamaHub *qhub = tripi_ollama_hub_create(&qcfg, NULL, NULL, err, sizeof(err));
    CHECK(qhub != NULL);
    TriPiHubError qrc = tripi_ollama_hub_pull(qhub, &admin, &preq, NULL, err, sizeof(err));
    CHECK_MSG(qrc == TRIPI_HUB_ERR_QUOTA_EXCEEDED && tripi_ollama_hub_error_http_status(qrc) == 507,
              "expected QUOTA_EXCEEDED (507), got %d (%s)", (int)qrc, err);

    snprintf(rdir, sizeof(rdir), "%s/hub_resume", tmp_q);
    snprintf(tdir, sizeof(tdir), "%s/blobs/.tmp", tmp_q);
    CHECK(count_dir_entries(rdir) == 0u);
    CHECK(count_dir_entries(tdir) == 0u);

    /* Verify released pull staging quota allows a subsequent 64 KiB local upload! */
    uint8_t small_blob[65536];
    memset(small_blob, 0x5A, sizeof(small_blob));
    char small_dig[TRIPI_HUB_DIGEST_BUF];
    CHECK(upload_bytes_helper(qhub, &admin, small_blob, sizeof(small_blob), small_dig, NULL) == 0);

    tripi_ollama_hub_destroy(qhub);
    atomic_store(&srv.stop_flag, 1);
    pthread_join(srv_th, NULL);
    pthread_mutex_destroy(&srv.mu);
    close(lfd);
    free(blob_buf);
    rm_rf(tmp_q);
    rm_rf(tmp_dir);
    printf("[PASS] test_builtin_http_tls_sni_streaming_and_quota\n");
    return 0;
}

/* ============================================================================
 * Test 11: Concurrent Same-Digest Pull Locking (ASan+UBSan+LSan & TSan)
 * ============================================================================ */

typedef struct {
    const char    *manifest_json;
    size_t         manifest_len;
    const uint8_t *blob_data;
    size_t         blob_len;
    _Atomic int    blob_get_calls;
    _Atomic int    in_flight_blobs;
    _Atomic int    max_in_flight_blobs;
    _Atomic int    fail_first_blob_once;
} ConcPullMock;

static int conc_pull_transport(const TriPiHubTransportReq *req,
                               TriPiHubTransportResp *resp, void *user) {
    ConcPullMock *cm = (ConcPullMock *)user;
    if (strstr(req->url, "/manifests/") != NULL) {
        resp->http_status = 200;
        if (req->on_body_chunk) {
            req->on_body_chunk((const uint8_t *)cm->manifest_json, cm->manifest_len, req->on_body_ctx);
        }
        return 0;
    }

    int cur = atomic_fetch_add(&cm->in_flight_blobs, 1) + 1;
    int prev_max = atomic_load(&cm->max_in_flight_blobs);
    while (cur > prev_max &&
           !atomic_compare_exchange_weak(&cm->max_in_flight_blobs, &prev_max, cur)) {}
    atomic_fetch_add(&cm->blob_get_calls, 1);

    /* Hold lock across a real ~15 ms download window so peer threads genuinely queue */
    struct timespec ts = { .tv_sec = 0, .tv_nsec = 15000000L };
    (void)nanosleep(&ts, NULL);

    int should_fail = atomic_exchange(&cm->fail_first_blob_once, 0);
    if (should_fail) {
        atomic_fetch_sub(&cm->in_flight_blobs, 1);
        snprintf(resp->error_msg, sizeof(resp->error_msg), "injected transient network failure");
        return -1;
    }

    resp->http_status = 200;
    resp->has_content_length = true;
    resp->content_length = cm->blob_len;
    size_t off = 0u;
    while (off < cm->blob_len) {
        size_t take = (cm->blob_len - off < 16384u) ? (cm->blob_len - off) : 16384u;
        if (req->on_body_chunk(cm->blob_data + off, take, req->on_body_ctx) != 0) {
            atomic_fetch_sub(&cm->in_flight_blobs, 1);
            return -1;
        }
        off += take;
    }
    atomic_fetch_sub(&cm->in_flight_blobs, 1);
    return 0;
}

typedef struct {
    TriPiOllamaHub    *hub;
    TriPiAuthPrincipal admin;
    char               model_name[64];
    const char        *pinned_digest;
    TriPiHubError      rc;
    TriPiHubPullResult res;
    char               err[256];
} ConcPullWorker;

static void *conc_pull_worker_fn(void *arg) {
    ConcPullWorker *w = (ConcPullWorker *)arg;
    TriPiHubPullRequest preq = {
        .model = w->model_name,
        .registry_host = "registry.trusted.example",
        .pinned_digest = w->pinned_digest,
    };
    w->rc = tripi_ollama_hub_pull(w->hub, &w->admin, &preq, &w->res, w->err, sizeof(w->err));
    return NULL;
}

static int test_concurrent_same_digest_pull_locking(void) {
    char tmp_dir[] = "/tmp/tripi_s8_t11.XXXXXX";
    CHECK(mkdtemp(tmp_dir) != NULL);

    const size_t blob_sz = 128u * 1024u;
    uint8_t *blob_buf = (uint8_t *)malloc(blob_sz);
    CHECK(blob_buf != NULL);
    for (size_t i = 0u; i < blob_sz; i++) blob_buf[i] = (uint8_t)((i * 29u + 3u) & 0xFFu);

    char blob_dig[TRIPI_HUB_DIGEST_BUF];
    compute_digest_str(blob_buf, blob_sz, blob_dig);

    char mf_json[512];
    snprintf(mf_json, sizeof(mf_json),
             "{\"schema_version\":1,\"model\":\"shared/base:v1\",\"model_digest\":\"%s\","
             "\"resident_bytes\":%zu,\"ttl_seconds\":300}",
             blob_dig, blob_sz);
    char mf_dig[TRIPI_HUB_DIGEST_BUF];
    compute_digest_str(mf_json, strlen(mf_json), mf_dig);

    ConcPullMock cm;
    memset(&cm, 0, sizeof(cm));
    cm.manifest_json = mf_json;
    cm.manifest_len  = strlen(mf_json);
    cm.blob_data     = blob_buf;
    cm.blob_len      = blob_sz;
    atomic_init(&cm.blob_get_calls, 0);
    atomic_init(&cm.in_flight_blobs, 0);
    atomic_init(&cm.max_in_flight_blobs, 0);
    atomic_init(&cm.fail_first_blob_once, 0);

    TriPiOllamaHubConfig cfg;
    tripi_ollama_hub_config_default(&cfg, tmp_dir);
    cfg.admin_enabled = true;
    cfg.sync_on_commit = false;
    cfg.remote.enabled = true;
    cfg.remote.require_https = true;
    cfg.remote.require_tls_verify = true;
    cfg.remote.require_pinned_digest = true;
    snprintf(cfg.remote.default_registry, sizeof(cfg.remote.default_registry), "registry.trusted.example");
    snprintf(cfg.remote.allowed_hosts[0], sizeof(cfg.remote.allowed_hosts[0]), "registry.trusted.example");
    cfg.remote.n_allowed_hosts = 1u;
    cfg.remote.transport.execute = conc_pull_transport;
    cfg.remote.transport.user = &cm;

    char err[256] = {0};
    TriPiOllamaHub *hub = tripi_ollama_hub_create(&cfg, NULL, NULL, err, sizeof(err));
    CHECK(hub != NULL);

    /* Part A: 6 concurrent pulls of distinct models sharing ONE identical blob digest! */
    enum { N_CONC = 6 };
    pthread_t th[N_CONC];
    ConcPullWorker workers[N_CONC];
    for (int i = 0; i < N_CONC; i++) {
        memset(&workers[i], 0, sizeof(workers[i]));
        workers[i].hub = hub;
        workers[i].admin = make_principal(TRIPI_AUTH_MODE_SCOPED, true, TRIPI_AUTH_SCOPE_ADMIN, "ops");
        snprintf(workers[i].model_name, sizeof(workers[i].model_name), "conc-m%d:v1", i);
        workers[i].pinned_digest = mf_dig;
        CHECK(pthread_create(&th[i], NULL, conc_pull_worker_fn, &workers[i]) == 0);
    }

    uint32_t total_dl = 0u, total_reused = 0u;
    for (int i = 0; i < N_CONC; i++) {
        pthread_join(th[i], NULL);
        CHECK_MSG(workers[i].rc == TRIPI_HUB_OK, "worker %d pull failed: %d (%s)",
                  i, (int)workers[i].rc, workers[i].err);
        total_dl += workers[i].res.blobs_downloaded;
        total_reused += workers[i].res.blobs_reused;
    }

    /* Strictly ONE download, max concurrency == 1, 5 waiters cleanly reused committed blob! */
    CHECK(atomic_load(&cm.blob_get_calls) == 1);
    CHECK(atomic_load(&cm.max_in_flight_blobs) == 1);
    CHECK(total_dl == 1u && total_reused == (uint32_t)(N_CONC - 1));

    TriPiAuthPrincipal admin = make_principal(TRIPI_AUTH_MODE_SCOPED, true, TRIPI_AUTH_SCOPE_ADMIN, "ops");
    TriPiHubBlobInfo bi;
    CHECK(tripi_ollama_hub_blob_head(hub, &admin, blob_dig, &bi, err, sizeof(err)) == TRIPI_HUB_OK);
    CHECK(bi.refcount == (uint32_t)N_CONC && bi.size_bytes == blob_sz);

    /* Verify on-disk committed blob matches exact SHA-256 (zero storage corruption) */
    int bfd = open(bi.path, O_RDONLY | O_CLOEXEC);
    CHECK(bfd >= 0);
    uint8_t *verify_buf = (uint8_t *)malloc(blob_sz);
    CHECK(verify_buf != NULL);
    size_t vgot = 0u;
    while (vgot < blob_sz) {
        ssize_t r = read(bfd, verify_buf + vgot, blob_sz - vgot);
        CHECK(r > 0);
        vgot += (size_t)r;
    }
    close(bfd);
    char verify_dig[TRIPI_HUB_DIGEST_BUF];
    compute_digest_str(verify_buf, vgot, verify_dig);
    free(verify_buf);
    CHECK(strcmp(verify_dig, blob_dig) == 0);

    /* Part B: First holder fails -> waiting peer wakes cleanly, acquires lock, downloads & succeeds! */
    for (int i = 0; i < N_CONC; i++) {
        CHECK(tripi_ollama_hub_delete_model(hub, &admin, workers[i].model_name, NULL, err, sizeof(err)) == TRIPI_HUB_OK);
    }
    CHECK(tripi_ollama_hub_blob_head(hub, &admin, blob_dig, NULL, err, sizeof(err)) == TRIPI_HUB_ERR_BLOB_NOT_FOUND);

    atomic_store(&cm.blob_get_calls, 0);
    atomic_store(&cm.max_in_flight_blobs, 0);
    atomic_store(&cm.fail_first_blob_once, 1);

    pthread_t th2[2];
    ConcPullWorker w2[2];
    for (int i = 0; i < 2; i++) {
        memset(&w2[i], 0, sizeof(w2[i]));
        w2[i].hub = hub;
        w2[i].admin = admin;
        snprintf(w2[i].model_name, sizeof(w2[i].model_name), "retry-m%d:v1", i);
        w2[i].pinned_digest = mf_dig;
        CHECK(pthread_create(&th2[i], NULL, conc_pull_worker_fn, &w2[i]) == 0);
    }
    int ok_cnt = 0, err_cnt = 0;
    for (int i = 0; i < 2; i++) {
        pthread_join(th2[i], NULL);
        if (w2[i].rc == TRIPI_HUB_OK) ok_cnt++;
        else err_cnt++;
    }
    CHECK(ok_cnt == 1 && err_cnt == 1);
    CHECK(atomic_load(&cm.blob_get_calls) == 2 && atomic_load(&cm.max_in_flight_blobs) == 1);
    CHECK(tripi_ollama_hub_blob_head(hub, &admin, blob_dig, &bi, err, sizeof(err)) == TRIPI_HUB_OK);
    CHECK(bi.refcount == 1u);

    char rdir[TRIPI_HUB_MAX_PATH_LEN], tdir[TRIPI_HUB_MAX_PATH_LEN];
    snprintf(rdir, sizeof(rdir), "%s/hub_resume", tmp_dir);
    snprintf(tdir, sizeof(tdir), "%s/blobs/.tmp", tmp_dir);
    CHECK(count_dir_entries(rdir) == 0u);
    CHECK(count_dir_entries(tdir) == 0u);

    free(blob_buf);
    tripi_ollama_hub_destroy(hub);
    rm_rf(tmp_dir);
    printf("[PASS] test_concurrent_same_digest_pull_locking\n");
    return 0;
}

typedef struct {
    pthread_mutex_t mu;
    pthread_cond_t  cv;
    int             entered;
    int             exited;
    bool            release;
    _Atomic int     connect_calls;
} HubDnsGate;

static int hub_dns_gate_resolve(const char *host, uint16_t port,
                                char out_ips[][64], int out_families[],
                                size_t max_ips, size_t *out_count, void *ctx) {
    (void)host; (void)port;
    HubDnsGate *g = (HubDnsGate *)ctx;
    pthread_mutex_lock(&g->mu);
    g->entered++;
    pthread_cond_broadcast(&g->cv);
    while (!g->release) {
        pthread_cond_wait(&g->cv, &g->mu);
    }
    if (max_ips > 0u) {
        snprintf(out_ips[0], 64u, "93.184.216.34");
        out_families[0] = AF_INET;
        *out_count = 1u;
    } else {
        *out_count = 0u;
    }
    g->exited++;
    pthread_cond_broadcast(&g->cv);
    pthread_mutex_unlock(&g->mu);
    return 0;
}

static int hub_dns_gate_connect_stop(int family, const char *pinned_ip,
                                     uint16_t port, uint32_t timeout_ms,
                                     char *err_buf, size_t err_cap, void *ctx) {
    (void)family; (void)pinned_ip; (void)port; (void)timeout_ms;
    HubDnsGate *g = (HubDnsGate *)ctx;
    atomic_fetch_add(&g->connect_calls, 1);
    snprintf(err_buf, err_cap, "simulated connect stop after DNS");
    return -1;
}

typedef struct {
    TriPiOllamaHub    *hub;
    TriPiAuthPrincipal admin;
    char               model_name[64];
    const char        *pin;
    TriPiHubError      rc;
    char               err[256];
} HubDnsCapWorker;

static void *hub_dns_cap_worker_fn(void *arg) {
    HubDnsCapWorker *w = (HubDnsCapWorker *)arg;
    TriPiHubPullRequest preq = {
        .model = w->model_name,
        .registry_host = "registry.trusted.example",
        .pinned_digest = w->pin,
    };
    w->rc = tripi_ollama_hub_pull(w->hub, &w->admin, &preq, NULL, w->err, sizeof(w->err));
    return NULL;
}

static int test_bounded_dns_timeout_and_thread_cap(void) {
    char tmp_dir[] = "/tmp/tripi_s8_t12.XXXXXX";
    CHECK(mkdtemp(tmp_dir) != NULL);

    TriPiAuthPrincipal admin = make_principal(TRIPI_AUTH_MODE_SCOPED, true, TRIPI_AUTH_SCOPE_ADMIN, "ops");
    const char *pin = "sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    char err[256] = {0};

    /* Part A: Tarpitted DNS must time out cleanly within configured timeout_ms */
    {
        HubDnsGate gate;
        memset(&gate, 0, sizeof(gate));
        CHECK(pthread_mutex_init(&gate.mu, NULL) == 0);
        CHECK(pthread_cond_init(&gate.cv, NULL) == 0);
        atomic_init(&gate.connect_calls, 0);

        TriPiOllamaHubConfig cfg;
        tripi_ollama_hub_config_default(&cfg, tmp_dir);
        cfg.admin_enabled = true;
        cfg.sync_on_commit = false;
        cfg.remote.enabled = true;
        cfg.remote.require_https = true;
        cfg.remote.require_tls_verify = true;
        cfg.remote.require_pinned_digest = true;
        cfg.remote.timeout_ms = 60u;
        snprintf(cfg.remote.default_registry, sizeof(cfg.remote.default_registry), "registry.trusted.example");
        snprintf(cfg.remote.allowed_hosts[0], sizeof(cfg.remote.allowed_hosts[0]), "registry.trusted.example");
        cfg.remote.n_allowed_hosts = 1u;
        cfg.remote.net_hooks.resolve_fn        = hub_dns_gate_resolve;
        cfg.remote.net_hooks.connect_pinned_fn = hub_dns_gate_connect_stop;
        cfg.remote.net_hooks.ctx               = &gate;
        cfg.remote.net_hooks.tls_ops.connect_verified = dummy_tls_connect;
        cfg.remote.net_hooks.tls_ops.read             = dummy_tls_read;
        cfg.remote.net_hooks.tls_ops.write_all        = dummy_tls_write;
        cfg.remote.net_hooks.tls_ops.close            = dummy_tls_close;

        TriPiOllamaHub *hub = tripi_ollama_hub_create(&cfg, NULL, NULL, err, sizeof(err));
        CHECK(hub != NULL);

        struct timespec t0, t1;
        CHECK(clock_gettime(CLOCK_MONOTONIC, &t0) == 0);
        TriPiHubPullRequest preq = {
            .model = "dns-timeout/m:v1",
            .registry_host = "registry.trusted.example",
            .pinned_digest = pin,
        };
        TriPiHubError rc = tripi_ollama_hub_pull(hub, &admin, &preq, NULL, err, sizeof(err));
        CHECK(clock_gettime(CLOCK_MONOTONIC, &t1) == 0);
        double elapsed_ms = ((double)(t1.tv_sec - t0.tv_sec) * 1000.0) +
                            ((double)(t1.tv_nsec - t0.tv_nsec) * 1e-6);

        CHECK_MSG(rc == TRIPI_HUB_ERR_REMOTE_ERROR, "expected REMOTE_ERROR on DNS timeout, got %d", (int)rc);
        CHECK_MSG(elapsed_ms < 1500.0, "bounded DNS took too long: %.1f ms", elapsed_ms);
        CHECK_MSG(strstr(err, "DNS resolution timed out") != NULL, "unexpected timeout err: %s", err);
        CHECK(atomic_load(&gate.connect_calls) == 0);

        /* Release detached worker cleanly before destroying gate */
        pthread_mutex_lock(&gate.mu);
        gate.release = true;
        pthread_cond_broadcast(&gate.cv);
        while (gate.exited < 1) {
            pthread_cond_wait(&gate.cv, &gate.mu);
        }
        pthread_mutex_unlock(&gate.mu);

        tripi_ollama_hub_destroy(hub);
        pthread_cond_destroy(&gate.cv);
        pthread_mutex_destroy(&gate.mu);
        /* Brief settle so Part A's detached worker releases its inflight slot before Part B */
        usleep(20000);
    }

    /* Part B: 16-thread concurrent DNS cap rejects 17th fast & recovers once unblocked */
    {
        enum { CAP = 16 };
        HubDnsGate gate;
        memset(&gate, 0, sizeof(gate));
        CHECK(pthread_mutex_init(&gate.mu, NULL) == 0);
        CHECK(pthread_cond_init(&gate.cv, NULL) == 0);
        atomic_init(&gate.connect_calls, 0);

        TriPiOllamaHubConfig cfg;
        tripi_ollama_hub_config_default(&cfg, tmp_dir);
        cfg.admin_enabled = true;
        cfg.sync_on_commit = false;
        cfg.remote.enabled = true;
        cfg.remote.require_https = true;
        cfg.remote.require_tls_verify = true;
        cfg.remote.require_pinned_digest = true;
        cfg.remote.timeout_ms = 5000u;
        snprintf(cfg.remote.default_registry, sizeof(cfg.remote.default_registry), "registry.trusted.example");
        snprintf(cfg.remote.allowed_hosts[0], sizeof(cfg.remote.allowed_hosts[0]), "registry.trusted.example");
        cfg.remote.n_allowed_hosts = 1u;
        cfg.remote.net_hooks.resolve_fn        = hub_dns_gate_resolve;
        cfg.remote.net_hooks.connect_pinned_fn = hub_dns_gate_connect_stop;
        cfg.remote.net_hooks.ctx               = &gate;
        cfg.remote.net_hooks.tls_ops.connect_verified = dummy_tls_connect;
        cfg.remote.net_hooks.tls_ops.read             = dummy_tls_read;
        cfg.remote.net_hooks.tls_ops.write_all        = dummy_tls_write;
        cfg.remote.net_hooks.tls_ops.close            = dummy_tls_close;

        TriPiOllamaHub *hub = tripi_ollama_hub_create(&cfg, NULL, NULL, err, sizeof(err));
        CHECK(hub != NULL);

        pthread_t th[CAP];
        HubDnsCapWorker workers[CAP];
        for (int i = 0; i < CAP; i++) {
            memset(&workers[i], 0, sizeof(workers[i]));
            workers[i].hub   = hub;
            workers[i].admin = admin;
            workers[i].pin   = pin;
            snprintf(workers[i].model_name, sizeof(workers[i].model_name), "dns-cap-%d:v1", i);
            CHECK(pthread_create(&th[i], NULL, hub_dns_cap_worker_fn, &workers[i]) == 0);
        }

        pthread_mutex_lock(&gate.mu);
        while (gate.entered < CAP) {
            pthread_cond_wait(&gate.cv, &gate.mu);
        }
        pthread_mutex_unlock(&gate.mu);

        /* 17th concurrent pull MUST fail fast without invoking resolver a 17th time! */
        struct timespec t0, t1;
        CHECK(clock_gettime(CLOCK_MONOTONIC, &t0) == 0);
        TriPiHubPullRequest cap_req = {
            .model = "dns-cap-overflow:v1",
            .registry_host = "registry.trusted.example",
            .pinned_digest = pin,
        };
        err[0] = '\0';
        TriPiHubError cap_rc = tripi_ollama_hub_pull(hub, &admin, &cap_req, NULL, err, sizeof(err));
        CHECK(clock_gettime(CLOCK_MONOTONIC, &t1) == 0);
        double elapsed_ms = ((double)(t1.tv_sec - t0.tv_sec) * 1000.0) +
                            ((double)(t1.tv_nsec - t0.tv_nsec) * 1e-6);

        CHECK(cap_rc == TRIPI_HUB_ERR_REMOTE_ERROR);
        CHECK_MSG(elapsed_ms < 1000.0, "saturated DNS cap took too long: %.1f ms", elapsed_ms);
        CHECK_MSG(strstr(err, "concurrency limit") != NULL, "expected concurrency limit err, got: %s", err);

        pthread_mutex_lock(&gate.mu);
        CHECK(gate.entered == CAP);
        gate.release = true;
        pthread_cond_broadcast(&gate.cv);
        pthread_mutex_unlock(&gate.mu);

        for (int i = 0; i < CAP; i++) {
            CHECK(pthread_join(th[i], NULL) == 0);
            CHECK(strstr(workers[i].err, "simulated connect stop") != NULL);
        }

        pthread_mutex_lock(&gate.mu);
        while (gate.exited < CAP) {
            pthread_cond_wait(&gate.cv, &gate.mu);
        }
        pthread_mutex_unlock(&gate.mu);

        /* Recovery: fresh pull resolves cleanly and reaches connect_pinned_fn */
        atomic_store(&gate.connect_calls, 0);
        bool recovered = false;
        for (int tries = 0; tries < 250; tries++) {
            err[0] = '\0';
            (void)tripi_ollama_hub_pull(hub, &admin, &cap_req, NULL, err, sizeof(err));
            if (strstr(err, "simulated connect stop") != NULL &&
                atomic_load(&gate.connect_calls) >= 1) {
                recovered = true;
                break;
            }
            usleep(2000);
        }
        CHECK_MSG(recovered, "hub DNS pool did not recover after unblock (last err: %s)", err);

        tripi_ollama_hub_destroy(hub);
        pthread_cond_destroy(&gate.cv);
        pthread_mutex_destroy(&gate.mu);
    }

    rm_rf(tmp_dir);
    printf("[PASS] test_bounded_dns_timeout_and_thread_cap\n");
    return 0;
}

int main(void) {
    if (test_auth_and_validators() != 0) return 1;
    if (test_multigb_streaming_and_failures() != 0) return 1;
    if (test_create_copy_delete_leases_and_rollback() != 0) return 1;
    if (test_s7_adapter_gating() != 0) return 1;
    if (test_restart_recovery_and_orphan_sweep() != 0) return 1;
    if (test_remote_hub_pull_and_push() != 0) return 1;
    if (test_http_router_integration() != 0) return 1;
    if (test_concurrent_tsan_stress() != 0) return 1;
    if (test_ssrf_ipv4_ipv6_and_downgrade_rejection() != 0) return 1;
    if (test_builtin_http_tls_sni_streaming_and_quota() != 0) return 1;
    if (test_concurrent_same_digest_pull_locking() != 0) return 1;
    if (test_bounded_dns_timeout_and_thread_cap() != 0) return 1;
    printf("ALL 12 S8 OLLAMA HUB TESTS PASSED\n");
    return 0;
}
