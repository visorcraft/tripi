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

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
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
        uint8_t buf[8192];
        size_t got = 0u;
        while (req->on_upload_chunk && req->on_upload_chunk(buf, sizeof(buf), &got, req->on_upload_ctx) == 0) {
            if (got == 0u) break;
            mr->put_bytes_total += (uint64_t)got;
        }
        if (strstr(req->url, "/blobs/") != NULL) mr->put_blob_calls++;
        else if (strstr(req->url, "/manifests/") != NULL) mr->put_manifest_calls++;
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

int main(void) {
    if (test_auth_and_validators() != 0) return 1;
    if (test_multigb_streaming_and_failures() != 0) return 1;
    if (test_create_copy_delete_leases_and_rollback() != 0) return 1;
    if (test_s7_adapter_gating() != 0) return 1;
    if (test_restart_recovery_and_orphan_sweep() != 0) return 1;
    if (test_remote_hub_pull_and_push() != 0) return 1;
    if (test_http_router_integration() != 0) return 1;
    if (test_concurrent_tsan_stress() != 0) return 1;
    printf("ALL 8 S8 OLLAMA HUB TESTS PASSED\n");
    return 0;
}
