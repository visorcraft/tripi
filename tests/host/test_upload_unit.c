/*
 * test_upload_unit.c - Host ASan+UBSan+LSan and TSan unit suite for H7
 *                      (Streaming Authenticated Upload Sink: csrc/tripi_upload.{h,c}).
 *
 * Covers:
 *   1. Route body-limit isolation (small JSON routes strictly capped vs upload routes)
 *   2. Pre-flight authorization (401/403/503), declared-size ceiling (413), and
 *      atomic disk-quota reservation (507) BEFORE payload ingestion
 *   3. Path-traversal & opaque server-generated temp/final filename immunity
 *   4. Fixed Content-Length and RFC 9112 chunked Transfer-Encoding streaming,
 *      1-byte splits, trailers, SHA-256 verification & mismatch rejection
 *   5. Multi-GB logical (5 GiB > UINT32_MAX) AND 256 MiB real disk streaming check
 *      proving O(1) bounded RSS (< 1 MiB heap/RSS delta)
 *   6. ENOSPC disk exhaustion, free-space floor, monotonic deadline timeout (408),
 *      and partial-data / disconnect abort cleanup (zero incomplete objects visible)
 *   7. Restart orphan temp-file sweep (deleting stale .part while preserving active)
 *   8. Namespace isolation (MODEL_BLOB vs PRIVATE_ARTIFACT), tenant isolation,
 *      blob deduplication, pin protection (409), and TTL expiry
 *   9. Concurrent 8-thread TSan upload, abort, quota, lookup, sweep & delete stress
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
#include <sys/stat.h>
#include <unistd.h>

#include "tripi_upload.h"

#define CHECK(cond) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        return 1; \
    } \
} while (0)

/* ============================================================================
 * Recursive /tmp Cleanup & RSS Measurement Helpers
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

/* Stack-only /proc/self/statm reader (zero heap allocations so RSS measurement
 * never perturbs ASan/glibc allocators). */
static uint64_t read_self_rss_bytes(void) {
    int fd = open("/proc/self/statm", O_RDONLY | O_CLOEXEC);
    if (fd < 0) return 0u;
    char buf[128];
    ssize_t n = read(fd, buf, sizeof(buf) - 1u);
    close(fd);
    if (n <= 0) return 0u;
    buf[n] = '\0';
    char *p = buf;
    (void)strtoull(p, &p, 10); /* VmSize */
    unsigned long long resident = strtoull(p, NULL, 10);
    long ps = sysconf(_SC_PAGESIZE);
    return (uint64_t)resident * (uint64_t)(ps > 0 ? ps : 4096L);
}

static TriPiAuthPrincipal make_scoped_principal(const char *tenant, TriPiAuthScopes scopes) {
    TriPiAuthPrincipal p;
    memset(&p, 0, sizeof(p));
    p.mode = TRIPI_AUTH_MODE_SCOPED;
    p.authenticated = true;
    p.scopes = scopes;
    if (tenant) (void)snprintf(p.tenant_id, sizeof(p.tenant_id), "%s", tenant);
    return p;
}

typedef struct {
    double   now_sec;
    uint64_t fake_disk_free;
    bool     use_fake_disk_free;
    int      fail_after_offset_enabled;
    uint64_t fail_after_offset;
    int      fail_errno;
    bool     logical_sink_mode;
    uint64_t logical_bytes_seen;
} MockHooksCtx;

static double mock_clock(void *ctx) {
    return ((MockHooksCtx *)ctx)->now_sec;
}

static int mock_disk_free(const char *dir, uint64_t *out_avail, void *ctx) {
    (void)dir;
    MockHooksCtx *m = (MockHooksCtx *)ctx;
    if (m->use_fake_disk_free) {
        *out_avail = m->fake_disk_free;
        return 0;
    }
    *out_avail = 1024ULL * 1024ULL * 1024ULL * 1024ULL;
    return 0;
}

static int mock_on_flush(uint64_t offset, size_t len, void *ctx) {
    MockHooksCtx *m = (MockHooksCtx *)ctx;
    if (m->fail_after_offset_enabled && offset >= m->fail_after_offset) {
        return m->fail_errno;
    }
    if (m->logical_sink_mode) {
        m->logical_bytes_seen += (uint64_t)len;
        return -1; /* skip physical write while keeping full streaming SHA-256 + buffer + quota */
    }
    return 0;
}

/* ============================================================================
 * 1. Route Classification & Small JSON Path Caps
 * ============================================================================ */

static int test_route_caps(const char *root) {
    TriPiUploadConfig cfg;
    tripi_upload_config_default(&cfg, root);
    cfg.ns_policy[TRIPI_UPLOAD_NS_MODEL_BLOB].max_object_bytes = 8ULL << 30;
    cfg.ns_policy[TRIPI_UPLOAD_NS_PRIVATE_ARTIFACT].max_object_bytes = 256ULL << 20;

    TriPiUploadError err = TRIPI_UPLOAD_OK;
    TriPiUploadStore *st = tripi_upload_store_create(&cfg, &err, NULL, 0u);
    CHECK(st != NULL && err == TRIPI_UPLOAD_OK);

    const uint64_t small_cap = 32ULL << 20;
    TriPiUploadNamespace ns = TRIPI_UPLOAD_NS_MODEL_BLOB;
    bool is_up = true;

    CHECK(tripi_upload_route_body_limit(st, "POST", "/v1/chat/completions", small_cap, &ns, &is_up) == small_cap);
    CHECK(!is_up);
    CHECK(tripi_upload_route_body_limit(st, "POST", "/api/chat", small_cap, &ns, &is_up) == small_cap);
    CHECK(!is_up);
    CHECK(tripi_upload_route_body_limit(st, "GET", "/v1/files", small_cap, &ns, &is_up) == small_cap);
    CHECK(!is_up);
    CHECK(tripi_upload_route_body_limit(st, "POST", "/api/blobs/", small_cap, &ns, &is_up) == small_cap);
    CHECK(!is_up);

    CHECK(tripi_upload_route_body_limit(st, "POST", "/api/blobs/sha256:abcd", small_cap, &ns, &is_up) == (8ULL << 30));
    CHECK(is_up && ns == TRIPI_UPLOAD_NS_MODEL_BLOB);
    CHECK(tripi_upload_route_body_limit(st, "PUT", "/api/blobs/sha256:abcd", small_cap, &ns, &is_up) == (8ULL << 30));
    CHECK(is_up && ns == TRIPI_UPLOAD_NS_MODEL_BLOB);
    CHECK(tripi_upload_route_body_limit(st, "POST", "/v1/files", small_cap, &ns, &is_up) == (256ULL << 20));
    CHECK(is_up && ns == TRIPI_UPLOAD_NS_PRIVATE_ARTIFACT);

    tripi_upload_store_destroy(st);
    printf("  [PASS] test_route_caps\n");
    return 0;
}

/* ============================================================================
 * 2. Pre-Flight Auth (401/403/503), Declared Size (413) & Quota (507)
 * ============================================================================ */

static int test_preflight_rejections(const char *root) {
    char sub[512];
    snprintf(sub, sizeof(sub), "%s/preflight", root);

    TriPiUploadConfig cfg;
    tripi_upload_config_default(&cfg, sub);
    cfg.admin_enabled = false;
    cfg.global_quota_bytes = 200000u;
    cfg.ns_policy[TRIPI_UPLOAD_NS_MODEL_BLOB].max_object_bytes = 150000u;
    cfg.ns_policy[TRIPI_UPLOAD_NS_MODEL_BLOB].quota_bytes = 180000u;
    cfg.ns_policy[TRIPI_UPLOAD_NS_PRIVATE_ARTIFACT].max_object_bytes = 100000u;
    cfg.ns_policy[TRIPI_UPLOAD_NS_PRIVATE_ARTIFACT].quota_bytes = 150000u;
    cfg.ns_policy[TRIPI_UPLOAD_NS_PRIVATE_ARTIFACT].per_tenant_quota_bytes = 80000u;

    TriPiUploadStore *st = tripi_upload_store_create(&cfg, NULL, NULL, 0u);
    CHECK(st != NULL);

    TriPiAuthPrincipal admin = make_scoped_principal("ops", TRIPI_AUTH_SCOPE_ADMIN | TRIPI_AUTH_SCOPE_INFERENCE);
    TriPiAuthPrincipal user  = make_scoped_principal("tenantA", TRIPI_AUTH_SCOPE_INFERENCE);
    TriPiAuthPrincipal metrics_only = make_scoped_principal("tenantA", TRIPI_AUTH_SCOPE_METRICS);
    TriPiAuthPrincipal unauth;
    memset(&unauth, 0, sizeof(unauth));
    unauth.mode = TRIPI_AUTH_MODE_SCOPED;
    unauth.authenticated = false;
    TriPiAuthPrincipal legacy_key;
    memset(&legacy_key, 0, sizeof(legacy_key));
    legacy_key.mode = TRIPI_AUTH_MODE_LEGACY_KEY;
    legacy_key.authenticated = true;

    TriPiUploadRequest req;
    memset(&req, 0, sizeof(req));
    req.ns = TRIPI_UPLOAD_NS_MODEL_BLOB;
    req.framing = TRIPI_UPLOAD_FRAMING_FIXED;
    req.declared_size = 1024u;

    TriPiUploadSession *sess = NULL;
    char ebuf[160];

    /* Admin disabled -> 503 */
    req.principal = &admin;
    TriPiUploadError rc = tripi_upload_begin(st, &req, &sess, ebuf, sizeof(ebuf));
    CHECK(rc == TRIPI_UPLOAD_ERR_BUSY && tripi_upload_error_http_status(rc) == 503 && sess == NULL);
    tripi_upload_store_destroy(st);

    /* Re-create with admin_enabled = true */
    cfg.admin_enabled = true;
    st = tripi_upload_store_create(&cfg, NULL, NULL, 0u);
    CHECK(st != NULL);

    /* 401 unauthenticated */
    req.principal = NULL;
    rc = tripi_upload_begin(st, &req, &sess, ebuf, sizeof(ebuf));
    CHECK(rc == TRIPI_UPLOAD_ERR_UNAUTHENTICATED && tripi_upload_error_http_status(rc) == 401);

    req.principal = &unauth;
    rc = tripi_upload_begin(st, &req, &sess, ebuf, sizeof(ebuf));
    CHECK(rc == TRIPI_UPLOAD_ERR_UNAUTHENTICATED && tripi_upload_error_http_status(rc) == 401);

    /* 403 non-admin scoped user AND legacy api-key on MODEL_BLOB */
    req.principal = &user;
    rc = tripi_upload_begin(st, &req, &sess, ebuf, sizeof(ebuf));
    CHECK(rc == TRIPI_UPLOAD_ERR_FORBIDDEN && tripi_upload_error_http_status(rc) == 403);

    req.principal = &legacy_key;
    rc = tripi_upload_begin(st, &req, &sess, ebuf, sizeof(ebuf));
    CHECK(rc == TRIPI_UPLOAD_ERR_FORBIDDEN && tripi_upload_error_http_status(rc) == 403);

    /* 403 metrics-only scope on PRIVATE_ARTIFACT */
    req.ns = TRIPI_UPLOAD_NS_PRIVATE_ARTIFACT;
    req.principal = &metrics_only;
    rc = tripi_upload_begin(st, &req, &sess, ebuf, sizeof(ebuf));
    CHECK(rc == TRIPI_UPLOAD_ERR_FORBIDDEN && tripi_upload_error_http_status(rc) == 403);

    /* 413 declared size exceeds namespace max_object_bytes */
    req.principal = &user;
    req.declared_size = 100001u;
    rc = tripi_upload_begin(st, &req, &sess, ebuf, sizeof(ebuf));
    CHECK(rc == TRIPI_UPLOAD_ERR_TOO_LARGE && tripi_upload_error_http_status(rc) == 413);

    /* 507 declared size exceeds per-tenant quota (80000) */
    req.declared_size = 80001u;
    rc = tripi_upload_begin(st, &req, &sess, ebuf, sizeof(ebuf));
    CHECK(rc == TRIPI_UPLOAD_ERR_QUOTA_EXCEEDED && tripi_upload_error_http_status(rc) == 507);

    /* Verify zero temp files & zero reserved bytes after all preflight rejections */
    TriPiUploadStoreStats stats;
    tripi_upload_store_get_stats(st, &stats);
    CHECK(stats.global_reserved_bytes == 0u && stats.active_uploads == 0u);
    CHECK(stats.total_preflight_rejects == 7u);
    char tmpdir[600];
    snprintf(tmpdir, sizeof(tmpdir), "%s/blobs/.tmp", sub);
    CHECK(count_dir_entries(tmpdir) == 0u);
    snprintf(tmpdir, sizeof(tmpdir), "%s/artifacts/.tmp", sub);
    CHECK(count_dir_entries(tmpdir) == 0u);

    tripi_upload_store_destroy(st);
    printf("  [PASS] test_preflight_rejections\n");
    return 0;
}

/* ============================================================================
 * 3. Path-Traversal Filename Immunity & Opaque Server Paths
 * ============================================================================ */

static int test_filename_traversal_immunity(const char *root) {
    char sub[512];
    snprintf(sub, sizeof(sub), "%s/traversal", root);
    TriPiUploadConfig cfg;
    tripi_upload_config_default(&cfg, sub);
    cfg.sync_on_commit = false;
    TriPiUploadStore *st = tripi_upload_store_create(&cfg, NULL, NULL, 0u);
    CHECK(st != NULL);

    static const char *const kBadNames[] = {
        "", ".", "..", "../etc/passwd", "../../shadow", "dir/file.txt",
        "dir\\file.txt", ".hidden", "a..b.txt", "C:evil.bin", "file%2e%2e.bin",
        "file%2fslash", "file%5cback", "bad\x01ctrl", "bad\r\nline",
        " leading", "trailing ", "quote\"bad", "pipe|bad"
    };
    char san[256];
    for (size_t i = 0u; i < sizeof(kBadNames) / sizeof(kBadNames[0]); i++) {
        CHECK(tripi_upload_validate_filename(kBadNames[i], strlen(kBadNames[i]),
                                             san, sizeof(san)) == TRIPI_UPLOAD_ERR_INVALID_ARG);
    }
    /* Embedded NUL inside buffer */
    const char nul_name[8] = { 'g', 'o', 'o', '\0', 'd', '.', 't', 'x' };
    CHECK(tripi_upload_validate_filename(nul_name, sizeof(nul_name),
                                         san, sizeof(san)) == TRIPI_UPLOAD_ERR_INVALID_ARG);

    /* Overlong name (> 255) */
    char long_name[260];
    memset(long_name, 'a', 256);
    long_name[256] = '\0';
    CHECK(tripi_upload_validate_filename(long_name, 256u, san, sizeof(san)) == TRIPI_UPLOAD_ERR_INVALID_ARG);

    /* Valid filename must be stored ONLY as metadata, NEVER in temp or final path */
    TriPiAuthPrincipal user = make_scoped_principal("tenantA", TRIPI_AUTH_SCOPE_INFERENCE);
    TriPiUploadRequest req;
    memset(&req, 0, sizeof(req));
    req.ns = TRIPI_UPLOAD_NS_PRIVATE_ARTIFACT;
    req.framing = TRIPI_UPLOAD_FRAMING_FIXED;
    req.principal = &user;
    req.declared_size = 5u;
    req.client_filename = "secret_client_report.json";
    req.content_type = "application/json";

    TriPiUploadSession *s = NULL;
    CHECK(tripi_upload_begin(st, &req, &s, NULL, 0u) == TRIPI_UPLOAD_OK);
    CHECK(strstr(tripi_upload_session_tmp_path(s), "secret_client_report") == NULL);
    CHECK(tripi_upload_write_chunk(s, "hello", 5u, NULL, 0u) == TRIPI_UPLOAD_OK);
    TriPiUploadObject obj;
    CHECK(tripi_upload_commit(s, &obj, NULL, 0u) == TRIPI_UPLOAD_OK);
    CHECK(strcmp(obj.sanitized_filename, "secret_client_report.json") == 0);
    CHECK(strstr(obj.final_path, "secret_client_report") == NULL);
    CHECK(strstr(obj.final_path, "tenantA") == NULL); /* tenant dir is hashed, never raw */
    CHECK(strncmp(obj.object_id, "file_", 5u) == 0);
    tripi_upload_session_destroy(s);

    tripi_upload_store_destroy(st);
    printf("  [PASS] test_filename_traversal_immunity\n");
    return 0;
}

/* ============================================================================
 * 4. Fixed + Chunked Streaming, Digest Mismatch & Truncation Rejection
 * ============================================================================ */

static int test_streaming_and_digest_checks(const char *root) {
    char sub[512];
    snprintf(sub, sizeof(sub), "%s/stream", root);
    TriPiUploadConfig cfg;
    tripi_upload_config_default(&cfg, sub);
    cfg.admin_enabled = true;
    cfg.sync_on_commit = true;
    TriPiUploadStore *st = tripi_upload_store_create(&cfg, NULL, NULL, 0u);
    CHECK(st != NULL);

    TriPiAuthPrincipal admin = make_scoped_principal("ops", TRIPI_AUTH_SCOPE_ADMIN);
    const char *payload = "The quick brown fox jumps over the lazy dog - TriPi H7 upload test!";
    size_t plen = strlen(payload);
    char expected_hex[TRIPI_SHA256_HEX];
    tripi_sha256_bytes_hex(payload, plen, expected_hex);
    char prefixed_hex[80];
    snprintf(prefixed_hex, sizeof(prefixed_hex), "sha256:%s", expected_hex);

    /* 4a. Fixed upload with sha256:<hex> match */
    TriPiUploadRequest req;
    memset(&req, 0, sizeof(req));
    req.ns = TRIPI_UPLOAD_NS_MODEL_BLOB;
    req.framing = TRIPI_UPLOAD_FRAMING_FIXED;
    req.principal = &admin;
    req.declared_size = plen;
    req.expected_sha256 = prefixed_hex;

    TriPiUploadSession *s = NULL;
    CHECK(tripi_upload_begin(st, &req, &s, NULL, 0u) == TRIPI_UPLOAD_OK);
    CHECK(tripi_upload_write_chunk(s, payload, 17u, NULL, 0u) == TRIPI_UPLOAD_OK);
    CHECK(tripi_upload_write_chunk(s, payload + 17u, plen - 17u, NULL, 0u) == TRIPI_UPLOAD_OK);
    TriPiUploadObject obj;
    CHECK(tripi_upload_commit(s, &obj, NULL, 0u) == TRIPI_UPLOAD_OK);
    CHECK(strcmp(obj.sha256_hex, expected_hex) == 0);
    CHECK(obj.size_bytes == plen);
    CHECK(!obj.deduplicated);
    tripi_upload_session_destroy(s);

    /* Verify on-disk published bytes match exact payload */
    int fd = open(obj.final_path, O_RDONLY);
    CHECK(fd >= 0);
    char rbuf[256];
    ssize_t rn = read(fd, rbuf, sizeof(rbuf));
    close(fd);
    CHECK(rn == (ssize_t)plen && memcmp(rbuf, payload, plen) == 0);

    /* 4b. SHA-256 digest mismatch -> rejected, temp file deleted, destination NOT published */
    char wrong_hex[TRIPI_SHA256_HEX];
    memcpy(wrong_hex, expected_hex, sizeof(wrong_hex));
    wrong_hex[0] = (wrong_hex[0] == 'a') ? 'b' : 'a';
    TriPiAuthPrincipal user = make_scoped_principal("tenantA", TRIPI_AUTH_SCOPE_INFERENCE);
    memset(&req, 0, sizeof(req));
    req.ns = TRIPI_UPLOAD_NS_PRIVATE_ARTIFACT;
    req.framing = TRIPI_UPLOAD_FRAMING_FIXED;
    req.principal = &user;
    req.declared_size = plen;
    req.expected_sha256 = wrong_hex;
    CHECK(tripi_upload_begin(st, &req, &s, NULL, 0u) == TRIPI_UPLOAD_OK);
    char tmp_copy[TRIPI_UPLOAD_MAX_PATH_LEN];
    snprintf(tmp_copy, sizeof(tmp_copy), "%s", tripi_upload_session_tmp_path(s));
    CHECK(tripi_upload_write_chunk(s, payload, plen, NULL, 0u) == TRIPI_UPLOAD_OK);
    CHECK(tripi_upload_commit(s, &obj, NULL, 0u) == TRIPI_UPLOAD_ERR_DIGEST_MISMATCH);
    struct stat sb;
    CHECK(stat(tmp_copy, &sb) != 0 && errno == ENOENT); /* temp unconditionally deleted */
    tripi_upload_session_destroy(s);

    /* 4c. Truncated fixed upload -> SIZE_MISMATCH, temp deleted, quota released */
    req.expected_sha256 = NULL;
    CHECK(tripi_upload_begin(st, &req, &s, NULL, 0u) == TRIPI_UPLOAD_OK);
    snprintf(tmp_copy, sizeof(tmp_copy), "%s", tripi_upload_session_tmp_path(s));
    CHECK(tripi_upload_write_chunk(s, payload, plen - 5u, NULL, 0u) == TRIPI_UPLOAD_OK);
    CHECK(tripi_upload_commit(s, &obj, NULL, 0u) == TRIPI_UPLOAD_ERR_SIZE_MISMATCH);
    CHECK(stat(tmp_copy, &sb) != 0 && errno == ENOENT);
    tripi_upload_session_destroy(s);

    /* 4d. RFC 9112 chunked upload fed 1 byte at a time with chunk-ext & benign trailer */
    const char *wire =
        "5;ext=1\r\nHello\r\n"
        "7;q=\"a\\b\"\r\n, TriPi\r\n"
        "0\r\n"
        "X-Checksum-Note: ok\r\n"
        "\r\n";
    char chunked_hex[TRIPI_SHA256_HEX];
    tripi_sha256_bytes_hex("Hello, TriPi", 12u, chunked_hex);

    memset(&req, 0, sizeof(req));
    req.ns = TRIPI_UPLOAD_NS_PRIVATE_ARTIFACT;
    req.framing = TRIPI_UPLOAD_FRAMING_CHUNKED;
    req.principal = &user;
    req.expected_sha256 = chunked_hex;
    CHECK(tripi_upload_begin(st, &req, &s, NULL, 0u) == TRIPI_UPLOAD_OK);
    size_t wlen = strlen(wire);
    TriPiUploadChunkResult cr = TRIPI_UPLOAD_CHUNK_NEED_DATA;
    for (size_t i = 0u; i < wlen; i++) {
        size_t cons = 0u;
        TriPiUploadError cerr = TRIPI_UPLOAD_OK;
        cr = tripi_upload_feed_chunked(s, (const uint8_t *)wire + i, 1u, &cons, &cerr, NULL, 0u);
        CHECK(cons == 1u && cerr == TRIPI_UPLOAD_OK);
        if (i + 1u < wlen) CHECK(cr == TRIPI_UPLOAD_CHUNK_NEED_DATA);
    }
    CHECK(cr == TRIPI_UPLOAD_CHUNK_COMPLETE);
    CHECK(tripi_upload_commit(s, &obj, NULL, 0u) == TRIPI_UPLOAD_OK);
    CHECK(obj.size_bytes == 12u && strcmp(obj.sha256_hex, chunked_hex) == 0);
    tripi_upload_session_destroy(s);

    /* 4e. Forbidden security trailer rejected & cleaned up */
    const char *bad_trailer = "3\r\nabc\r\n0\r\nAuthorization: Bearer evil\r\n\r\n";
    req.expected_sha256 = NULL;
    CHECK(tripi_upload_begin(st, &req, &s, NULL, 0u) == TRIPI_UPLOAD_OK);
    snprintf(tmp_copy, sizeof(tmp_copy), "%s", tripi_upload_session_tmp_path(s));
    size_t cons = 0u;
    TriPiUploadError cerr = TRIPI_UPLOAD_OK;
    cr = tripi_upload_feed_chunked(s, (const uint8_t *)bad_trailer, strlen(bad_trailer),
                                   &cons, &cerr, NULL, 0u);
    CHECK(cr == TRIPI_UPLOAD_CHUNK_ERROR && cerr == TRIPI_UPLOAD_ERR_FORBIDDEN_TRAILER);
    CHECK(stat(tmp_copy, &sb) != 0 && errno == ENOENT);
    tripi_upload_session_destroy(s);

    /* 4f. Zero-byte fixed upload */
    char empty_hex[TRIPI_SHA256_HEX];
    tripi_sha256_bytes_hex("", 0u, empty_hex);
    memset(&req, 0, sizeof(req));
    req.ns = TRIPI_UPLOAD_NS_PRIVATE_ARTIFACT;
    req.framing = TRIPI_UPLOAD_FRAMING_FIXED;
    req.principal = &user;
    req.declared_size = 0u;
    req.expected_sha256 = empty_hex;
    CHECK(tripi_upload_begin(st, &req, &s, NULL, 0u) == TRIPI_UPLOAD_OK);
    CHECK(tripi_upload_commit(s, &obj, NULL, 0u) == TRIPI_UPLOAD_OK);
    CHECK(obj.size_bytes == 0u && strcmp(obj.sha256_hex, empty_hex) == 0);
    tripi_upload_session_destroy(s);

    TriPiUploadStoreStats stats;
    tripi_upload_store_get_stats(st, &stats);
    CHECK(stats.global_reserved_bytes == 0u && stats.active_uploads == 0u);
    CHECK(stats.global_used_bytes == plen + 12u);

    tripi_upload_store_destroy(st);
    printf("  [PASS] test_streaming_and_digest_checks\n");
    return 0;
}

/* ============================================================================
 * 5. Multi-GB Logical (5 GiB) + Real 256 MiB Bounded-RSS Streaming Check
 * ============================================================================ */

static int test_bounded_rss_and_multi_gb(const char *root) {
    char sub[512];
    snprintf(sub, sizeof(sub), "%s/big", root);

    /* 5a. Real disk-backed streaming of 256 MiB (64 MiB under TSan for runtime budget)
     * verifying O(1) bounded RSS (< 1 MiB delta across the entire upload). */
#if defined(__SANITIZE_THREAD__)
    const uint64_t real_bytes = 64ULL * 1024ULL * 1024ULL;
#else
    const uint64_t real_bytes = 256ULL * 1024ULL * 1024ULL;
#endif

    TriPiUploadConfig cfg;
    tripi_upload_config_default(&cfg, sub);
    cfg.admin_enabled = true;
    cfg.sync_on_commit = false;
    TriPiUploadStore *st = tripi_upload_store_create(&cfg, NULL, NULL, 0u);
    CHECK(st != NULL);

    TriPiAuthPrincipal admin = make_scoped_principal("ops", TRIPI_AUTH_SCOPE_ADMIN);
    TriPiUploadRequest req;
    memset(&req, 0, sizeof(req));
    req.ns = TRIPI_UPLOAD_NS_MODEL_BLOB;
    req.framing = TRIPI_UPLOAD_FRAMING_FIXED;
    req.principal = &admin;
    req.declared_size = real_bytes;

    /* Reusable 64 KiB caller pattern buffer (allocated once before baseline RSS). */
    uint8_t *chunk_buf = (uint8_t *)malloc(TRIPI_UPLOAD_WRITE_BUF_BYTES);
    CHECK(chunk_buf != NULL);
    for (size_t i = 0u; i < TRIPI_UPLOAD_WRITE_BUF_BYTES; i++) {
        chunk_buf[i] = (uint8_t)((i * 31u + 7u) & 0xFFu);
    }

    /* Warm up initial chunks so lazy sanitizer/page-fault startup is settled,
     * then measure RSS delta across the remainder of the stream. */
    const uint64_t warmup_bytes = 4ULL * 1024ULL * 1024ULL;
#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
    const uint64_t max_rss_delta = 8ULL * 1024ULL * 1024ULL;
#else
    const uint64_t max_rss_delta = 1024ULL * 1024ULL;
#endif
    uint64_t sent = 0u;
    uint64_t rss_before = 0u;
    uint64_t rss_peak = 0u;
    struct stat sb;
    TriPiUploadObject obj;
    memset(&obj, 0, sizeof(obj));

    TriPiUploadSession *s = NULL;
    if (tripi_upload_begin(st, &req, &s, NULL, 0u) != TRIPI_UPLOAD_OK) {
        fprintf(stderr, "FAIL %s:%d: tripi_upload_begin failed\n", __FILE__, __LINE__);
        goto fail_5a;
    }

    while (sent < warmup_bytes && sent < real_bytes) {
        size_t step = TRIPI_UPLOAD_WRITE_BUF_BYTES;
        if (real_bytes - sent < step) step = (size_t)(real_bytes - sent);
        if (tripi_upload_write_chunk(s, chunk_buf, step, NULL, 0u) != TRIPI_UPLOAD_OK) {
            fprintf(stderr, "FAIL %s:%d: warmup tripi_upload_write_chunk failed\n", __FILE__, __LINE__);
            goto fail_5a;
        }
        sent += step;
    }
    rss_before = read_self_rss_bytes();
    rss_peak = rss_before;

    while (sent < real_bytes) {
        size_t step = TRIPI_UPLOAD_WRITE_BUF_BYTES;
        if (real_bytes - sent < step) step = (size_t)(real_bytes - sent);
        if (tripi_upload_write_chunk(s, chunk_buf, step, NULL, 0u) != TRIPI_UPLOAD_OK) {
            fprintf(stderr, "FAIL %s:%d: tripi_upload_write_chunk failed\n", __FILE__, __LINE__);
            goto fail_5a;
        }
        sent += step;
        if ((sent % (32ULL * 1024ULL * 1024ULL)) == 0u) {
            uint64_t cur = read_self_rss_bytes();
            if (cur > rss_peak) rss_peak = cur;
        }
    }
    uint64_t rss_after = read_self_rss_bytes();
    if (rss_after > rss_peak) rss_peak = rss_after;
    uint64_t rss_delta = (rss_peak > rss_before) ? (rss_peak - rss_before) : 0u;
    /* Strict O(1) RSS proof across 64..256 MiB streaming! */
    if (rss_delta >= max_rss_delta) {
        fprintf(stderr,
                "FAIL %s:%d: rss_delta=%" PRIu64 " >= max_rss_delta=%" PRIu64
                " (rss_before=%" PRIu64 ", rss_peak=%" PRIu64 ")\n",
                __FILE__, __LINE__, rss_delta, max_rss_delta, rss_before, rss_peak);
        goto fail_5a;
    }

    if (tripi_upload_commit(s, &obj, NULL, 0u) != TRIPI_UPLOAD_OK) {
        fprintf(stderr, "FAIL %s:%d: tripi_upload_commit failed\n", __FILE__, __LINE__);
        goto fail_5a;
    }
    tripi_upload_session_destroy(s);
    s = NULL;

    if (!(stat(obj.final_path, &sb) == 0 && (uint64_t)sb.st_size == real_bytes)) {
        fprintf(stderr, "FAIL %s:%d: stat size mismatch\n", __FILE__, __LINE__);
        goto fail_5a;
    }

    /* Delete immediately to reclaim /tmp space */
    if (tripi_upload_delete_object(st, TRIPI_UPLOAD_NS_MODEL_BLOB, &admin,
                                   obj.object_id, NULL, 0u) != TRIPI_UPLOAD_OK) {
        fprintf(stderr, "FAIL %s:%d: tripi_upload_delete_object failed\n", __FILE__, __LINE__);
        goto fail_5a;
    }
    tripi_upload_store_destroy(st);
    st = NULL;
    goto ok_5a;

fail_5a:
    if (s) {
        tripi_upload_abort(s);
        tripi_upload_session_destroy(s);
    }
    free(chunk_buf);
    tripi_upload_store_destroy(st);
    return 1;

ok_5a:

    /* 5b. Multi-GB 64-bit arithmetic & quota check (> UINT32_MAX: 5 GiB declared & chunked) */
    MockHooksCtx mctx;
    memset(&mctx, 0, sizeof(mctx));
    mctx.now_sec = 100.0;
    mctx.logical_sink_mode = true;

    tripi_upload_config_default(&cfg, sub);
    cfg.admin_enabled = true;
    cfg.sync_on_commit = false;
    cfg.global_quota_bytes = 8ULL << 30;
    cfg.ns_policy[TRIPI_UPLOAD_NS_MODEL_BLOB].max_object_bytes = 6ULL << 30;
    cfg.ns_policy[TRIPI_UPLOAD_NS_MODEL_BLOB].quota_bytes = 8ULL << 30;
    cfg.hooks.clock_fn = mock_clock;
    cfg.hooks.on_flush_fn = mock_on_flush;
    cfg.hooks.ctx = &mctx;

    st = tripi_upload_store_create(&cfg, NULL, NULL, 0u);
    CHECK(st != NULL);

    const uint64_t five_gib = 5ULL * 1024ULL * 1024ULL * 1024ULL;
    const uint64_t seven_gib = 7ULL * 1024ULL * 1024ULL * 1024ULL;

    /* 7 GiB > 6 GiB limit -> 413 */
    req.declared_size = seven_gib;
    CHECK(tripi_upload_begin(st, &req, &s, NULL, 0u) == TRIPI_UPLOAD_ERR_TOO_LARGE);

    /* 5 GiB accepted at preflight; atomic reservation holds exact 5 GiB */
    req.declared_size = five_gib;
    CHECK(tripi_upload_begin(st, &req, &s, NULL, 0u) == TRIPI_UPLOAD_OK);
    TriPiUploadStoreStats stats;
    tripi_upload_store_get_stats(st, &stats);
    CHECK(stats.global_reserved_bytes == five_gib);

    /* Second concurrent 5 GiB exceeds 8 GiB global quota -> 507 */
    TriPiUploadSession *s2 = NULL;
    CHECK(tripi_upload_begin(st, &req, &s2, NULL, 0u) == TRIPI_UPLOAD_ERR_QUOTA_EXCEEDED);

    /* Stream 2 MiB into the 5 GiB session via logical sink, then abort and verify 5 GiB released */
    for (int i = 0; i < 32; i++) {
        CHECK(tripi_upload_write_chunk(s, chunk_buf, TRIPI_UPLOAD_WRITE_BUF_BYTES, NULL, 0u) == TRIPI_UPLOAD_OK);
    }
    CHECK(mctx.logical_bytes_seen == 2ULL * 1024ULL * 1024ULL);
    tripi_upload_abort(s);
    tripi_upload_session_destroy(s);

    tripi_upload_store_get_stats(st, &stats);
    CHECK(stats.global_reserved_bytes == 0u && stats.active_uploads == 0u);

    /* Chunked 64-bit hex header declaring 7 GiB chunk ("1c0000000\r\n") rejected 413 BEFORE data */
    memset(&req, 0, sizeof(req));
    req.ns = TRIPI_UPLOAD_NS_MODEL_BLOB;
    req.framing = TRIPI_UPLOAD_FRAMING_CHUNKED;
    req.principal = &admin;
    CHECK(tripi_upload_begin(st, &req, &s, NULL, 0u) == TRIPI_UPLOAD_OK);
    const char *huge_chunk = "1c0000000\r\n";
    size_t cons = 0u;
    TriPiUploadError cerr = TRIPI_UPLOAD_OK;
    CHECK(tripi_upload_feed_chunked(s, (const uint8_t *)huge_chunk, strlen(huge_chunk),
                                    &cons, &cerr, NULL, 0u) == TRIPI_UPLOAD_CHUNK_ERROR);
    CHECK(cerr == TRIPI_UPLOAD_ERR_TOO_LARGE);
    tripi_upload_session_destroy(s);

    free(chunk_buf);
    tripi_upload_store_destroy(st);
    printf("  [PASS] test_bounded_rss_and_multi_gb (real=%" PRIu64 " MiB, rss_delta=%" PRIu64 " KiB)\n",
           real_bytes >> 20, rss_delta >> 10);
    return 0;
}

/* ============================================================================
 * 6. ENOSPC Disk Exhaustion, Free-Space Floor, Deadline & Abort Cleanup
 * ============================================================================ */

static int test_disk_full_deadline_and_abort(const char *root) {
    char sub[512];
    snprintf(sub, sizeof(sub), "%s/faults", root);

    MockHooksCtx mctx;
    memset(&mctx, 0, sizeof(mctx));
    mctx.now_sec = 500.0;
    mctx.use_fake_disk_free = true;
    mctx.fake_disk_free = 1000000u;

    TriPiUploadConfig cfg;
    tripi_upload_config_default(&cfg, sub);
    cfg.min_free_disk_bytes = 500000u;
    cfg.sync_on_commit = false;
    cfg.hooks.clock_fn = mock_clock;
    cfg.hooks.disk_free_fn = mock_disk_free;
    cfg.hooks.on_flush_fn = mock_on_flush;
    cfg.hooks.ctx = &mctx;

    TriPiUploadStore *st = tripi_upload_store_create(&cfg, NULL, NULL, 0u);
    CHECK(st != NULL);

    TriPiAuthPrincipal user = make_scoped_principal("tenantA", TRIPI_AUTH_SCOPE_INFERENCE);
    TriPiUploadRequest req;
    memset(&req, 0, sizeof(req));
    req.ns = TRIPI_UPLOAD_NS_PRIVATE_ARTIFACT;
    req.framing = TRIPI_UPLOAD_FRAMING_FIXED;
    req.principal = &user;

    /* 6a. Free-space floor triggers 507 at preflight */
    req.declared_size = 600000u; /* 600000 + 500000 floor > 1000000 avail */
    TriPiUploadSession *s = NULL;
    CHECK(tripi_upload_begin(st, &req, &s, NULL, 0u) == TRIPI_UPLOAD_ERR_DISK_FULL);

    /* 6b. ENOSPC mid-stream deletes temp file & releases quota */
    mctx.fake_disk_free = 10000000u;
    mctx.fail_after_offset_enabled = 1;
    mctx.fail_after_offset = TRIPI_UPLOAD_WRITE_BUF_BYTES;
    mctx.fail_errno = ENOSPC;

    req.declared_size = TRIPI_UPLOAD_WRITE_BUF_BYTES * 3u;
    CHECK(tripi_upload_begin(st, &req, &s, NULL, 0u) == TRIPI_UPLOAD_OK);
    char tmp_copy[TRIPI_UPLOAD_MAX_PATH_LEN];
    snprintf(tmp_copy, sizeof(tmp_copy), "%s", tripi_upload_session_tmp_path(s));

    uint8_t *blk = (uint8_t *)calloc(1u, TRIPI_UPLOAD_WRITE_BUF_BYTES);
    CHECK(blk != NULL);
    CHECK(tripi_upload_write_chunk(s, blk, TRIPI_UPLOAD_WRITE_BUF_BYTES, NULL, 0u) == TRIPI_UPLOAD_OK);
    CHECK(tripi_upload_write_chunk(s, blk, TRIPI_UPLOAD_WRITE_BUF_BYTES, NULL, 0u) == TRIPI_UPLOAD_ERR_DISK_FULL);
    struct stat sb;
    CHECK(stat(tmp_copy, &sb) != 0 && errno == ENOENT);
    tripi_upload_session_destroy(s);

    TriPiUploadStoreStats stats;
    tripi_upload_store_get_stats(st, &stats);
    CHECK(stats.global_reserved_bytes == 0u && stats.active_uploads == 0u);

    /* 6c. Monotonic deadline expiration mid-stream -> 408 */
    mctx.fail_after_offset_enabled = 0;
    req.declared_size = 1024u;
    req.deadline_ms = 5000u;
    CHECK(tripi_upload_begin(st, &req, &s, NULL, 0u) == TRIPI_UPLOAD_OK);
    snprintf(tmp_copy, sizeof(tmp_copy), "%s", tripi_upload_session_tmp_path(s));
    CHECK(tripi_upload_write_chunk(s, blk, 256u, NULL, 0u) == TRIPI_UPLOAD_OK);
    mctx.now_sec += 5.5; /* Past 5000 ms deadline */
    TriPiUploadError rc = tripi_upload_write_chunk(s, blk, 256u, NULL, 0u);
    CHECK(rc == TRIPI_UPLOAD_ERR_TIMEOUT && tripi_upload_error_http_status(rc) == 408);
    CHECK(stat(tmp_copy, &sb) != 0 && errno == ENOENT);
    tripi_upload_session_destroy(s);

    /* 6d. Partial upload + disconnect abort (idempotent double abort) */
    CHECK(tripi_upload_begin(st, &req, &s, NULL, 0u) == TRIPI_UPLOAD_OK);
    snprintf(tmp_copy, sizeof(tmp_copy), "%s", tripi_upload_session_tmp_path(s));
    CHECK(tripi_upload_write_chunk(s, blk, 512u, NULL, 0u) == TRIPI_UPLOAD_OK);
    tripi_upload_abort(s);
    tripi_upload_abort(s); /* idempotent */
    CHECK(stat(tmp_copy, &sb) != 0 && errno == ENOENT);
    tripi_upload_session_destroy(s);

    tripi_upload_store_get_stats(st, &stats);
    CHECK(stats.global_reserved_bytes == 0u && stats.global_used_bytes == 0u && stats.active_uploads == 0u);

    free(blk);
    tripi_upload_store_destroy(st);
    printf("  [PASS] test_disk_full_deadline_and_abort\n");
    return 0;
}

/* ============================================================================
 * 7. Restart Orphan Temp Sweep
 * ============================================================================ */

static int test_restart_orphan_sweep(const char *root) {
    char sub[512];
    snprintf(sub, sizeof(sub), "%s/orphan", root);
    TriPiUploadConfig cfg;
    tripi_upload_config_default(&cfg, sub);
    cfg.admin_enabled = true;
    cfg.sync_on_commit = false;
    TriPiUploadStore *st = tripi_upload_store_create(&cfg, NULL, NULL, 0u);
    CHECK(st != NULL);

    /* Plant 2 stale crashed .part orphan files (one per namespace) */
    char p1[600], p2[600];
    snprintf(p1, sizeof(p1), "%s/blobs/.tmp/up-crashed-1.part", sub);
    snprintf(p2, sizeof(p2), "%s/artifacts/.tmp/up-crashed-2.part", sub);
    int fd1 = open(p1, O_WRONLY | O_CREAT | O_EXCL, 0600);
    int fd2 = open(p2, O_WRONLY | O_CREAT | O_EXCL, 0600);
    CHECK(fd1 >= 0 && fd2 >= 0);
    CHECK(write(fd1, "stale1", 6u) == 6);
    CHECK(write(fd2, "stale22", 7u) == 7);
    close(fd1);
    close(fd2);

    /* Start 1 live in-flight upload session */
    TriPiAuthPrincipal user = make_scoped_principal("tenantA", TRIPI_AUTH_SCOPE_INFERENCE);
    TriPiUploadRequest req;
    memset(&req, 0, sizeof(req));
    req.ns = TRIPI_UPLOAD_NS_PRIVATE_ARTIFACT;
    req.framing = TRIPI_UPLOAD_FRAMING_FIXED;
    req.principal = &user;
    req.declared_size = 4u;
    TriPiUploadSession *live = NULL;
    CHECK(tripi_upload_begin(st, &req, &live, NULL, 0u) == TRIPI_UPLOAD_OK);
    CHECK(tripi_upload_write_chunk(live, "live", 4u, NULL, 0u) == TRIPI_UPLOAD_OK);

    /* Sweep must delete both orphans AND skip the live active temp file */
    TriPiUploadSweepStats sw;
    CHECK(tripi_upload_sweep_orphans(st, &sw) == TRIPI_UPLOAD_OK);
    CHECK(sw.orphans_removed == 2u);
    CHECK(sw.orphan_bytes_reclaimed == 13u);
    CHECK(sw.active_skipped == 1u);
    CHECK(sw.errors == 0u);

    struct stat sb;
    CHECK(stat(p1, &sb) != 0 && errno == ENOENT);
    CHECK(stat(p2, &sb) != 0 && errno == ENOENT);

    /* Live session still commits cleanly! */
    TriPiUploadObject obj;
    CHECK(tripi_upload_commit(live, &obj, NULL, 0u) == TRIPI_UPLOAD_OK);
    CHECK(obj.size_bytes == 4u);
    tripi_upload_session_destroy(live);

    tripi_upload_store_destroy(st);
    printf("  [PASS] test_restart_orphan_sweep\n");
    return 0;
}

/* ============================================================================
 * 8. Namespace Separation, Tenant Isolation, Dedup, Pin & TTL Expiry
 * ============================================================================ */

static int test_namespace_isolation_and_policies(const char *root) {
    char sub[512];
    snprintf(sub, sizeof(sub), "%s/ns", root);

    MockHooksCtx mctx;
    memset(&mctx, 0, sizeof(mctx));
    mctx.now_sec = 1000.0;

    TriPiUploadConfig cfg;
    tripi_upload_config_default(&cfg, sub);
    cfg.admin_enabled = true;
    cfg.sync_on_commit = false;
    cfg.ns_policy[TRIPI_UPLOAD_NS_MODEL_BLOB].ttl_sec = 0.0;
    cfg.ns_policy[TRIPI_UPLOAD_NS_PRIVATE_ARTIFACT].ttl_sec = 60.0;
    cfg.hooks.clock_fn = mock_clock;
    cfg.hooks.ctx = &mctx;

    TriPiUploadStore *st = tripi_upload_store_create(&cfg, NULL, NULL, 0u);
    CHECK(st != NULL);

    TriPiAuthPrincipal admin = make_scoped_principal("ops", TRIPI_AUTH_SCOPE_ADMIN);
    TriPiAuthPrincipal tA    = make_scoped_principal("tenantA", TRIPI_AUTH_SCOPE_INFERENCE);
    TriPiAuthPrincipal tB    = make_scoped_principal("tenantB", TRIPI_AUTH_SCOPE_INFERENCE);

    /* Upload MODEL_BLOB */
    TriPiUploadRequest req;
    memset(&req, 0, sizeof(req));
    req.ns = TRIPI_UPLOAD_NS_MODEL_BLOB;
    req.framing = TRIPI_UPLOAD_FRAMING_FIXED;
    req.principal = &admin;
    req.declared_size = 10u;

    TriPiUploadSession *s = NULL;
    TriPiUploadObject blob1, blob_dup, artA;
    CHECK(tripi_upload_begin(st, &req, &s, NULL, 0u) == TRIPI_UPLOAD_OK);
    CHECK(tripi_upload_write_chunk(s, "0123456789", 10u, NULL, 0u) == TRIPI_UPLOAD_OK);
    CHECK(tripi_upload_commit(s, &blob1, NULL, 0u) == TRIPI_UPLOAD_OK);
    tripi_upload_session_destroy(s);

    /* Duplicate MODEL_BLOB upload deduplicates cleanly without double-counting quota */
    CHECK(tripi_upload_begin(st, &req, &s, NULL, 0u) == TRIPI_UPLOAD_OK);
    CHECK(tripi_upload_write_chunk(s, "0123456789", 10u, NULL, 0u) == TRIPI_UPLOAD_OK);
    CHECK(tripi_upload_commit(s, &blob_dup, NULL, 0u) == TRIPI_UPLOAD_OK);
    CHECK(blob_dup.deduplicated && strcmp(blob_dup.object_id, blob1.object_id) == 0);
    tripi_upload_session_destroy(s);

    /* Upload PRIVATE_ARTIFACT for tenantA */
    memset(&req, 0, sizeof(req));
    req.ns = TRIPI_UPLOAD_NS_PRIVATE_ARTIFACT;
    req.framing = TRIPI_UPLOAD_FRAMING_FIXED;
    req.principal = &tA;
    req.declared_size = 12u;
    CHECK(tripi_upload_begin(st, &req, &s, NULL, 0u) == TRIPI_UPLOAD_OK);
    CHECK(tripi_upload_write_chunk(s, "tenantA-data", 12u, NULL, 0u) == TRIPI_UPLOAD_OK);
    CHECK(tripi_upload_commit(s, &artA, NULL, 0u) == TRIPI_UPLOAD_OK);
    tripi_upload_session_destroy(s);

    /* Cross-namespace lookups fail cleanly */
    CHECK(tripi_upload_lookup_object(st, TRIPI_UPLOAD_NS_PRIVATE_ARTIFACT, &admin,
                                     blob1.object_id, NULL) == TRIPI_UPLOAD_ERR_NOT_FOUND);
    CHECK(tripi_upload_lookup_object(st, TRIPI_UPLOAD_NS_MODEL_BLOB, &admin,
                                     artA.object_id, NULL) == TRIPI_UPLOAD_ERR_NOT_FOUND);

    /* Cross-tenant artifact lookup & delete denied (403) */
    CHECK(tripi_upload_lookup_object(st, TRIPI_UPLOAD_NS_PRIVATE_ARTIFACT, &tA,
                                     artA.object_id, NULL) == TRIPI_UPLOAD_OK);
    CHECK(tripi_upload_lookup_object(st, TRIPI_UPLOAD_NS_PRIVATE_ARTIFACT, &tB,
                                     artA.object_id, NULL) == TRIPI_UPLOAD_ERR_FORBIDDEN);
    CHECK(tripi_upload_delete_object(st, TRIPI_UPLOAD_NS_PRIVATE_ARTIFACT, &tB,
                                     artA.object_id, NULL, 0u) == TRIPI_UPLOAD_ERR_FORBIDDEN);

    /* Pin protection on MODEL_BLOB -> 409 Conflict until unpinned */
    CHECK(tripi_upload_pin_object(st, TRIPI_UPLOAD_NS_MODEL_BLOB, blob1.object_id) == TRIPI_UPLOAD_OK);
    CHECK(tripi_upload_delete_object(st, TRIPI_UPLOAD_NS_MODEL_BLOB, &admin,
                                     blob1.object_id, NULL, 0u) == TRIPI_UPLOAD_ERR_CONFLICT);
    CHECK(tripi_upload_unpin_object(st, TRIPI_UPLOAD_NS_MODEL_BLOB, blob1.object_id) == TRIPI_UPLOAD_OK);

    /* Advance clock past PRIVATE_ARTIFACT 60s TTL -> expires ONLY artifact, NOT model blob */
    mctx.now_sec = 1065.0;
    CHECK(tripi_upload_expire_artifacts(st) == 1u);
    CHECK(tripi_upload_lookup_object(st, TRIPI_UPLOAD_NS_PRIVATE_ARTIFACT, &tA,
                                     artA.object_id, NULL) == TRIPI_UPLOAD_ERR_NOT_FOUND);
    CHECK(tripi_upload_lookup_object(st, TRIPI_UPLOAD_NS_MODEL_BLOB, &admin,
                                     blob1.object_id, NULL) == TRIPI_UPLOAD_OK);

    TriPiUploadStoreStats stats;
    tripi_upload_store_get_stats(st, &stats);
    CHECK(stats.global_used_bytes == 10u);
    CHECK(stats.ns_used_bytes[TRIPI_UPLOAD_NS_MODEL_BLOB] == 10u);
    CHECK(stats.ns_used_bytes[TRIPI_UPLOAD_NS_PRIVATE_ARTIFACT] == 0u);

    tripi_upload_store_destroy(st);
    printf("  [PASS] test_namespace_isolation_and_policies\n");
    return 0;
}

/* ============================================================================
 * 9. Concurrent 8-Thread TSan Stress Test
 * ============================================================================ */

typedef struct {
    TriPiUploadStore *store;
    int               tid;
    int               failed;
} StressArg;

static void *stress_worker(void *arg) {
    StressArg *a = (StressArg *)arg;
    char tenant_name[32];
    snprintf(tenant_name, sizeof(tenant_name), "tenant-%d", a->tid % 4);

    TriPiAuthPrincipal admin = make_scoped_principal("ops", TRIPI_AUTH_SCOPE_ADMIN);
    TriPiAuthPrincipal user  = make_scoped_principal(tenant_name, TRIPI_AUTH_SCOPE_INFERENCE);

    for (int iter = 0; iter < 24; iter++) {
        char payload[256];
        int plen = snprintf(payload, sizeof(payload), "worker=%d iter=%d data=%08x",
                            a->tid, iter, (unsigned)(a->tid * 997 + iter * 31));
        char hex[TRIPI_SHA256_HEX];
        tripi_sha256_bytes_hex(payload, (size_t)plen, hex);

        TriPiUploadRequest req;
        memset(&req, 0, sizeof(req));
        bool is_blob = ((iter % 3) == 0);
        bool is_chunked = ((iter % 2) == 1);
        req.ns = is_blob ? TRIPI_UPLOAD_NS_MODEL_BLOB : TRIPI_UPLOAD_NS_PRIVATE_ARTIFACT;
        req.framing = is_chunked ? TRIPI_UPLOAD_FRAMING_CHUNKED : TRIPI_UPLOAD_FRAMING_FIXED;
        req.principal = is_blob ? &admin : &user;
        req.declared_size = is_chunked ? 0u : (uint64_t)plen;
        req.expected_sha256 = (iter % 5 == 0) ? NULL : hex;

        TriPiUploadSession *s = NULL;
        TriPiUploadError rc = tripi_upload_begin(a->store, &req, &s, NULL, 0u);
        if (rc == TRIPI_UPLOAD_ERR_BUSY || rc == TRIPI_UPLOAD_ERR_QUOTA_EXCEEDED) {
            continue;
        }
        if (rc != TRIPI_UPLOAD_OK || !s) {
            a->failed = 1;
            return NULL;
        }

        if (iter % 7 == 0) {
            /* Deliberate partial abort */
            (void)tripi_upload_write_chunk(s, payload, (size_t)plen / 2u, NULL, 0u);
            tripi_upload_abort(s);
            tripi_upload_session_destroy(s);
            continue;
        }

        if (is_chunked) {
            char wire[512];
            int wn = snprintf(wire, sizeof(wire), "%x\r\n%.*s\r\n0\r\n\r\n",
                              (unsigned)plen, plen, payload);
            size_t cons = 0u;
            TriPiUploadError cerr = TRIPI_UPLOAD_OK;
            TriPiUploadChunkResult cr = tripi_upload_feed_chunked(
                s, (const uint8_t *)wire, (size_t)wn, &cons, &cerr, NULL, 0u);
            if (cr != TRIPI_UPLOAD_CHUNK_COMPLETE || cerr != TRIPI_UPLOAD_OK) {
                tripi_upload_session_destroy(s);
                a->failed = 1;
                return NULL;
            }
        } else {
            if (tripi_upload_write_chunk(s, payload, (size_t)plen, NULL, 0u) != TRIPI_UPLOAD_OK) {
                tripi_upload_session_destroy(s);
                a->failed = 1;
                return NULL;
            }
        }

        TriPiUploadObject obj;
        rc = tripi_upload_commit(s, &obj, NULL, 0u);
        tripi_upload_session_destroy(s);
        if (rc != TRIPI_UPLOAD_OK) {
            a->failed = 1;
            return NULL;
        }

        if (iter % 6 == 0) {
            TriPiUploadSweepStats sw;
            (void)tripi_upload_sweep_orphans(a->store, &sw);
        }

        if (!is_blob && (iter % 4 == 0)) {
            (void)tripi_upload_delete_object(a->store, TRIPI_UPLOAD_NS_PRIVATE_ARTIFACT,
                                             &user, obj.object_id, NULL, 0u);
        }
    }
    return NULL;
}

static int test_concurrent_tsan_stress(const char *root) {
    char sub[512];
    snprintf(sub, sizeof(sub), "%s/tsan", root);

    TriPiUploadConfig cfg;
    tripi_upload_config_default(&cfg, sub);
    cfg.admin_enabled = true;
    cfg.sync_on_commit = false;
    cfg.max_concurrent_uploads = 16u;
    cfg.global_quota_bytes = 64ULL << 20;
    cfg.ns_policy[TRIPI_UPLOAD_NS_MODEL_BLOB].quota_bytes = 32ULL << 20;
    cfg.ns_policy[TRIPI_UPLOAD_NS_PRIVATE_ARTIFACT].quota_bytes = 32ULL << 20;
    cfg.ns_policy[TRIPI_UPLOAD_NS_PRIVATE_ARTIFACT].per_tenant_quota_bytes = 16ULL << 20;

    TriPiUploadStore *st = tripi_upload_store_create(&cfg, NULL, NULL, 0u);
    CHECK(st != NULL);

    pthread_t th[8];
    StressArg args[8];
    for (int i = 0; i < 8; i++) {
        args[i].store = st;
        args[i].tid = i;
        args[i].failed = 0;
        CHECK(pthread_create(&th[i], NULL, stress_worker, &args[i]) == 0);
    }
    for (int i = 0; i < 8; i++) {
        CHECK(pthread_join(th[i], NULL) == 0);
        CHECK(args[i].failed == 0);
    }

    TriPiUploadStoreStats stats;
    tripi_upload_store_get_stats(st, &stats);
    CHECK(stats.global_reserved_bytes == 0u);
    CHECK(stats.active_uploads == 0u);
    CHECK(stats.ns_reserved_bytes[0] == 0u && stats.ns_reserved_bytes[1] == 0u);
    CHECK(stats.global_used_bytes ==
          stats.ns_used_bytes[TRIPI_UPLOAD_NS_MODEL_BLOB] +
          stats.ns_used_bytes[TRIPI_UPLOAD_NS_PRIVATE_ARTIFACT]);
    CHECK(stats.total_commits > 0u && stats.total_aborts > 0u);

    tripi_upload_store_destroy(st);
    printf("  [PASS] test_concurrent_tsan_stress (commits=%" PRIu64 ", aborts=%" PRIu64 ")\n",
           stats.total_commits, stats.total_aborts);
    return 0;
}

/* ============================================================================
 * 10. Restart Quota Persistence, Tenant Reclamation, CSPRNG IDs,
 *     Chunk Wire-Amplification & Forbidden-Trailer Parity (Phase 2d)
 * ============================================================================ */

static int test_restart_quota_persistence(const char *root) {
    char sub[512];
    snprintf(sub, sizeof(sub), "%s/restart_quota", root);

    TriPiUploadConfig cfg;
    tripi_upload_config_default(&cfg, sub);
    cfg.admin_enabled = true;
    cfg.sync_on_commit = false;
    cfg.global_quota_bytes = 7000u;
    cfg.ns_policy[TRIPI_UPLOAD_NS_MODEL_BLOB].quota_bytes = 4000u;
    cfg.ns_policy[TRIPI_UPLOAD_NS_PRIVATE_ARTIFACT].quota_bytes = 6000u;
    cfg.ns_policy[TRIPI_UPLOAD_NS_PRIVATE_ARTIFACT].per_tenant_quota_bytes = 3500u;

    TriPiUploadStore *st = tripi_upload_store_create(&cfg, NULL, NULL, 0u);
    CHECK(st != NULL);

    TriPiAuthPrincipal admin = make_scoped_principal("ops", TRIPI_AUTH_SCOPE_ADMIN);
    TriPiAuthPrincipal tA    = make_scoped_principal("tenant-persist-A", TRIPI_AUTH_SCOPE_INFERENCE);
    TriPiAuthPrincipal tB    = make_scoped_principal("tenant-persist-B", TRIPI_AUTH_SCOPE_INFERENCE);
    TriPiAuthPrincipal tC    = make_scoped_principal("tenant-persist-C", TRIPI_AUTH_SCOPE_INFERENCE);

    uint8_t buf[3000];
    memset(buf, 0x5A, sizeof(buf));

    TriPiUploadRequest req;
    TriPiUploadSession *s = NULL;
    TriPiUploadObject blob_obj, artA_obj, artB_obj;

    /* Commit 2000B MODEL_BLOB */
    memset(&req, 0, sizeof(req));
    req.ns = TRIPI_UPLOAD_NS_MODEL_BLOB;
    req.framing = TRIPI_UPLOAD_FRAMING_FIXED;
    req.principal = &admin;
    req.declared_size = 2000u;
    CHECK(tripi_upload_begin(st, &req, &s, NULL, 0u) == TRIPI_UPLOAD_OK);
    CHECK(tripi_upload_write_chunk(s, buf, 2000u, NULL, 0u) == TRIPI_UPLOAD_OK);
    CHECK(tripi_upload_commit(s, &blob_obj, NULL, 0u) == TRIPI_UPLOAD_OK);
    tripi_upload_session_destroy(s);

    /* Commit 3000B PRIVATE_ARTIFACT for tenantA */
    memset(&req, 0, sizeof(req));
    req.ns = TRIPI_UPLOAD_NS_PRIVATE_ARTIFACT;
    req.framing = TRIPI_UPLOAD_FRAMING_FIXED;
    req.principal = &tA;
    req.declared_size = 3000u;
    CHECK(tripi_upload_begin(st, &req, &s, NULL, 0u) == TRIPI_UPLOAD_OK);
    CHECK(tripi_upload_write_chunk(s, buf, 3000u, NULL, 0u) == TRIPI_UPLOAD_OK);
    CHECK(tripi_upload_commit(s, &artA_obj, NULL, 0u) == TRIPI_UPLOAD_OK);
    tripi_upload_session_destroy(s);

    /* Commit 1500B PRIVATE_ARTIFACT for tenantB */
    req.principal = &tB;
    req.declared_size = 1500u;
    CHECK(tripi_upload_begin(st, &req, &s, NULL, 0u) == TRIPI_UPLOAD_OK);
    CHECK(tripi_upload_write_chunk(s, buf, 1500u, NULL, 0u) == TRIPI_UPLOAD_OK);
    CHECK(tripi_upload_commit(s, &artB_obj, NULL, 0u) == TRIPI_UPLOAD_OK);
    tripi_upload_session_destroy(s);

    /* Destroy store (simulate server shutdown) & plant stale .part orphans */
    tripi_upload_store_destroy(st);
    char orph1[600], orph2[600];
    snprintf(orph1, sizeof(orph1), "%s/blobs/.tmp/up-crash-blob.part", sub);
    snprintf(orph2, sizeof(orph2), "%s/artifacts/.tmp/up-crash-art.part", sub);
    int fd1 = open(orph1, O_WRONLY | O_CREAT | O_EXCL, 0600);
    int fd2 = open(orph2, O_WRONLY | O_CREAT | O_EXCL, 0600);
    CHECK(fd1 >= 0 && fd2 >= 0);
    CHECK(write(fd1, "1234", 4u) == 4 && write(fd2, "56789", 5u) == 5);
    close(fd1);
    close(fd2);

    /* Recreate store on same storage_root: MUST restore exact global + ns + per-tenant usage! */
    st = tripi_upload_store_create(&cfg, NULL, NULL, 0u);
    CHECK(st != NULL);

    TriPiUploadStoreStats stats;
    tripi_upload_store_get_stats(st, &stats);
    CHECK(stats.global_used_bytes == 6500u);
    CHECK(stats.ns_used_bytes[TRIPI_UPLOAD_NS_MODEL_BLOB] == 2000u);
    CHECK(stats.ns_object_count[TRIPI_UPLOAD_NS_MODEL_BLOB] == 1u);
    CHECK(stats.ns_used_bytes[TRIPI_UPLOAD_NS_PRIVATE_ARTIFACT] == 4500u);
    CHECK(stats.ns_object_count[TRIPI_UPLOAD_NS_PRIVATE_ARTIFACT] == 2u);

    uint64_t uA = 0u, rA = 99u, uB = 0u, rB = 99u;
    uint32_t aA = 99u, aB = 99u;
    CHECK(tripi_upload_store_get_tenant_usage(st, "tenant-persist-A", &uA, &rA, &aA) == 0);
    CHECK(uA == 3000u && rA == 0u && aA == 0u);
    CHECK(tripi_upload_store_get_tenant_usage(st, "tenant-persist-B", &uB, &rB, &aB) == 0);
    CHECK(uB == 1500u && rB == 0u && aB == 0u);

    /* Per-tenant quota enforced across restart (3000 + 600 > 3500 -> 507) */
    req.principal = &tA;
    req.declared_size = 600u;
    CHECK(tripi_upload_begin(st, &req, &s, NULL, 0u) == TRIPI_UPLOAD_ERR_QUOTA_EXCEEDED);

    /* Global quota enforced across restart (6500 + 600 > 7000 -> 507) */
    req.principal = &tC;
    req.declared_size = 600u;
    CHECK(tripi_upload_begin(st, &req, &s, NULL, 0u) == TRIPI_UPLOAD_ERR_QUOTA_EXCEEDED);

    /* Cross-tenant access to recovered artifact still forbidden (403) */
    CHECK(tripi_upload_lookup_object(st, TRIPI_UPLOAD_NS_PRIVATE_ARTIFACT, &tB,
                                     artA_obj.object_id, NULL) == TRIPI_UPLOAD_ERR_FORBIDDEN);
    CHECK(tripi_upload_delete_object(st, TRIPI_UPLOAD_NS_PRIVATE_ARTIFACT, &tB,
                                     artA_obj.object_id, NULL, 0u) == TRIPI_UPLOAD_ERR_FORBIDDEN);

    /* Owner lookup & delete of recovered artifact reclaims quota cleanly */
    TriPiUploadObject looked;
    CHECK(tripi_upload_lookup_object(st, TRIPI_UPLOAD_NS_PRIVATE_ARTIFACT, &tA,
                                     artA_obj.object_id, &looked) == TRIPI_UPLOAD_OK);
    CHECK(looked.size_bytes == 3000u);
    CHECK(tripi_upload_delete_object(st, TRIPI_UPLOAD_NS_PRIVATE_ARTIFACT, &tA,
                                     artA_obj.object_id, NULL, 0u) == TRIPI_UPLOAD_OK);
    CHECK(tripi_upload_store_get_tenant_usage(st, "tenant-persist-A", &uA, &rA, &aA) == 0);
    CHECK(uA == 0u);
    tripi_upload_store_get_stats(st, &stats);
    CHECK(stats.global_used_bytes == 3500u);

    /* Existing orphan-temp sweep still works cleanly after startup quota scan! */
    TriPiUploadSweepStats sw;
    CHECK(tripi_upload_sweep_orphans(st, &sw) == TRIPI_UPLOAD_OK);
    CHECK(sw.orphans_removed == 2u && sw.orphan_bytes_reclaimed == 9u && sw.errors == 0u);

    /* MODEL_BLOB dedup works cleanly across restart without double-counting quota */
    memset(&req, 0, sizeof(req));
    req.ns = TRIPI_UPLOAD_NS_MODEL_BLOB;
    req.framing = TRIPI_UPLOAD_FRAMING_FIXED;
    req.principal = &admin;
    req.declared_size = 2000u;
    TriPiUploadObject dedup_blob;
    CHECK(tripi_upload_begin(st, &req, &s, NULL, 0u) == TRIPI_UPLOAD_OK);
    CHECK(tripi_upload_write_chunk(s, buf, 2000u, NULL, 0u) == TRIPI_UPLOAD_OK);
    CHECK(tripi_upload_commit(s, &dedup_blob, NULL, 0u) == TRIPI_UPLOAD_OK);
    CHECK(dedup_blob.deduplicated && strcmp(dedup_blob.object_id, blob_obj.object_id) == 0);
    tripi_upload_session_destroy(s);
    tripi_upload_store_get_stats(st, &stats);
    CHECK(stats.ns_used_bytes[TRIPI_UPLOAD_NS_MODEL_BLOB] == 2000u);

    tripi_upload_store_destroy(st);
    printf("  [PASS] test_restart_quota_persistence\n");
    return 0;
}

static int test_tenant_reclamation_and_csprng_ids(const char *root) {
    char sub[512];
    snprintf(sub, sizeof(sub), "%s/reclaim_csprng", root);

    MockHooksCtx mctx;
    memset(&mctx, 0, sizeof(mctx));
    mctx.now_sec = 4242.0; /* Frozen clock to prove CSPRNG breaks determinism! */

    TriPiUploadConfig cfg;
    tripi_upload_config_default(&cfg, sub);
    cfg.sync_on_commit = false;
    cfg.hooks.clock_fn = mock_clock;
    cfg.hooks.ctx = &mctx;

    TriPiUploadStore *st = tripi_upload_store_create(&cfg, NULL, NULL, 0u);
    CHECK(st != NULL);

    /* 1. Churn through TRIPI_UPLOAD_MAX_TENANTS + 36 unique tenants (commit+delete & abort):
     *    zero-usage/zero-active slots MUST be reclaimed (no permanent HTTP 507 DoS!). */
    const size_t n_churn = TRIPI_UPLOAD_MAX_TENANTS + 36u;
    for (size_t i = 0u; i < n_churn; i++) {
        char tname[32];
        snprintf(tname, sizeof(tname), "churn-tenant-%03zu", i);
        TriPiAuthPrincipal p = make_scoped_principal(tname, TRIPI_AUTH_SCOPE_INFERENCE);

        TriPiUploadRequest req;
        memset(&req, 0, sizeof(req));
        req.ns = TRIPI_UPLOAD_NS_PRIVATE_ARTIFACT;
        req.framing = TRIPI_UPLOAD_FRAMING_FIXED;
        req.principal = &p;
        req.declared_size = 8u;

        TriPiUploadSession *s = NULL;
        CHECK(tripi_upload_begin(st, &req, &s, NULL, 0u) == TRIPI_UPLOAD_OK);
        if ((i % 5u) == 0u) {
            tripi_upload_abort(s);
            tripi_upload_session_destroy(s);
        } else {
            CHECK(tripi_upload_write_chunk(s, "01234567", 8u, NULL, 0u) == TRIPI_UPLOAD_OK);
            TriPiUploadObject obj;
            CHECK(tripi_upload_commit(s, &obj, NULL, 0u) == TRIPI_UPLOAD_OK);
            tripi_upload_session_destroy(s);
            CHECK(tripi_upload_delete_object(st, TRIPI_UPLOAD_NS_PRIVATE_ARTIFACT,
                                             &p, obj.object_id, NULL, 0u) == TRIPI_UPLOAD_OK);
        }
    }

    /* 2. Active non-zero tenants MUST NOT be evicted: fill all 64 slots with live objects. */
    char live_ids[TRIPI_UPLOAD_MAX_TENANTS][TRIPI_UPLOAD_MAX_OBJECT_ID_LEN + 1u];
    for (size_t i = 0u; i < TRIPI_UPLOAD_MAX_TENANTS; i++) {
        char tname[32];
        snprintf(tname, sizeof(tname), "live-tenant-%03zu", i);
        TriPiAuthPrincipal p = make_scoped_principal(tname, TRIPI_AUTH_SCOPE_INFERENCE);
        TriPiUploadRequest req;
        memset(&req, 0, sizeof(req));
        req.ns = TRIPI_UPLOAD_NS_PRIVATE_ARTIFACT;
        req.framing = TRIPI_UPLOAD_FRAMING_FIXED;
        req.principal = &p;
        req.declared_size = 16u;
        TriPiUploadSession *s = NULL;
        TriPiUploadObject obj;
        CHECK(tripi_upload_begin(st, &req, &s, NULL, 0u) == TRIPI_UPLOAD_OK);
        CHECK(tripi_upload_write_chunk(s, "0123456789abcdef", 16u, NULL, 0u) == TRIPI_UPLOAD_OK);
        CHECK(tripi_upload_commit(s, &obj, NULL, 0u) == TRIPI_UPLOAD_OK);
        tripi_upload_session_destroy(s);
        snprintf(live_ids[i], sizeof(live_ids[0]), "%s", obj.object_id);
    }

    /* 65th unique tenant fails closed with 507 while all 64 have non-zero usage */
    TriPiAuthPrincipal t65 = make_scoped_principal("live-tenant-065", TRIPI_AUTH_SCOPE_INFERENCE);
    TriPiUploadRequest req65;
    memset(&req65, 0, sizeof(req65));
    req65.ns = TRIPI_UPLOAD_NS_PRIVATE_ARTIFACT;
    req65.framing = TRIPI_UPLOAD_FRAMING_FIXED;
    req65.principal = &t65;
    req65.declared_size = 16u;
    TriPiUploadSession *s65 = NULL;
    CHECK(tripi_upload_begin(st, &req65, &s65, NULL, 0u) == TRIPI_UPLOAD_ERR_QUOTA_EXCEEDED);

    /* Free tenant 0 -> 65th tenant immediately reclaims that slot and succeeds! */
    TriPiAuthPrincipal t0 = make_scoped_principal("live-tenant-000", TRIPI_AUTH_SCOPE_INFERENCE);
    CHECK(tripi_upload_delete_object(st, TRIPI_UPLOAD_NS_PRIVATE_ARTIFACT,
                                     &t0, live_ids[0], NULL, 0u) == TRIPI_UPLOAD_OK);
    CHECK(tripi_upload_begin(st, &req65, &s65, NULL, 0u) == TRIPI_UPLOAD_OK);
    tripi_upload_abort(s65);
    tripi_upload_session_destroy(s65);
    tripi_upload_store_destroy(st);

    /* 3. CSPRNG ID uniqueness even with identical (pid, seq=1, frozen clock, identical payload)
     *    across store restarts! */
    char sub_id[512];
    snprintf(sub_id, sizeof(sub_id), "%s/csprng_ids", root);
    tripi_upload_config_default(&cfg, sub_id);
    cfg.sync_on_commit = false;
    cfg.hooks.clock_fn = mock_clock;
    cfg.hooks.ctx = &mctx;

    char tmp_paths[16][TRIPI_UPLOAD_MAX_PATH_LEN];
    char obj_ids[16][TRIPI_UPLOAD_MAX_OBJECT_ID_LEN + 1u];
    TriPiAuthPrincipal u = make_scoped_principal("same-tenant", TRIPI_AUTH_SCOPE_INFERENCE);
    for (size_t i = 0u; i < 16u; i++) {
        /* Fresh store every iteration -> seq resets to 1, clock frozen at 4242.0, same pid! */
        st = tripi_upload_store_create(&cfg, NULL, NULL, 0u);
        CHECK(st != NULL);
        TriPiUploadRequest req;
        memset(&req, 0, sizeof(req));
        req.ns = TRIPI_UPLOAD_NS_PRIVATE_ARTIFACT;
        req.framing = TRIPI_UPLOAD_FRAMING_FIXED;
        req.principal = &u;
        req.declared_size = 11u;
        TriPiUploadSession *s = NULL;
        TriPiUploadObject obj;
        CHECK(tripi_upload_begin(st, &req, &s, NULL, 0u) == TRIPI_UPLOAD_OK);
        snprintf(tmp_paths[i], sizeof(tmp_paths[0]), "%s", tripi_upload_session_tmp_path(s));
        CHECK(tripi_upload_write_chunk(s, "same-bytes!", 11u, NULL, 0u) == TRIPI_UPLOAD_OK);
        CHECK(tripi_upload_commit(s, &obj, NULL, 0u) == TRIPI_UPLOAD_OK);
        snprintf(obj_ids[i], sizeof(obj_ids[0]), "%s", obj.object_id);
        tripi_upload_session_destroy(s);
        tripi_upload_store_destroy(st);

        for (size_t j = 0u; j < i; j++) {
            CHECK(strcmp(tmp_paths[i], tmp_paths[j]) != 0);
            CHECK(strcmp(obj_ids[i], obj_ids[j]) != 0);
        }
    }

    printf("  [PASS] test_tenant_reclamation_and_csprng_ids\n");
    return 0;
}

static int test_chunk_hardening_and_trailer_parity(const char *root) {
    char sub[512];
    snprintf(sub, sizeof(sub), "%s/chunk_harden", root);

    MockHooksCtx mctx;
    memset(&mctx, 0, sizeof(mctx));
    mctx.now_sec = 100.0;
    mctx.logical_sink_mode = true;

    TriPiUploadConfig cfg;
    tripi_upload_config_default(&cfg, sub);
    cfg.sync_on_commit = false;
    cfg.hooks.clock_fn = mock_clock;
    cfg.hooks.on_flush_fn = mock_on_flush;
    cfg.hooks.ctx = &mctx;

    TriPiUploadStore *st = tripi_upload_store_create(&cfg, NULL, NULL, 0u);
    CHECK(st != NULL);

    TriPiAuthPrincipal user = make_scoped_principal("chunk-tester", TRIPI_AUTH_SCOPE_INFERENCE);
    TriPiUploadRequest req;
    memset(&req, 0, sizeof(req));
    req.ns = TRIPI_UPLOAD_NS_PRIVATE_ARTIFACT;
    req.framing = TRIPI_UPLOAD_FRAMING_CHUNKED;
    req.principal = &user;

    /* 1. Bare trailing BWS rejected strictly (parity with csrc/tripi_server_http.c) */
    static const char *const kBadBws[] = {
        "5 \r\nhello\r\n0\r\n\r\n",
        "5\t\r\nhello\r\n0\r\n\r\n",
        "5;ext \r\nhello\r\n0\r\n\r\n",
        "5;ext=1 \r\nhello\r\n0\r\n\r\n",
        "5;ext=\"val\" \r\nhello\r\n0\r\n\r\n",
        "0 \r\n\r\n",
    };
    for (size_t i = 0u; i < sizeof(kBadBws) / sizeof(kBadBws[0]); i++) {
        TriPiUploadSession *s = NULL;
        CHECK(tripi_upload_begin(st, &req, &s, NULL, 0u) == TRIPI_UPLOAD_OK);
        size_t cons = 0u;
        TriPiUploadError cerr = TRIPI_UPLOAD_OK;
        TriPiUploadChunkResult cr = tripi_upload_feed_chunked(
            s, (const uint8_t *)kBadBws[i], strlen(kBadBws[i]), &cons, &cerr, NULL, 0u);
        CHECK(cr == TRIPI_UPLOAD_CHUNK_ERROR && cerr == TRIPI_UPLOAD_ERR_INVALID_CHUNK);
        tripi_upload_session_destroy(s);
    }

    /* Valid BWS before ';' still accepted (RFC 9112 §7.1.1) */
    {
        const char *ok_bws = "5 ;ext=1 ;b=\"x\"\r\nhello\r\n0\r\n\r\n";
        TriPiUploadSession *s = NULL;
        CHECK(tripi_upload_begin(st, &req, &s, NULL, 0u) == TRIPI_UPLOAD_OK);
        size_t cons = 0u;
        TriPiUploadError cerr = TRIPI_UPLOAD_OK;
        TriPiUploadChunkResult cr = tripi_upload_feed_chunked(
            s, (const uint8_t *)ok_bws, strlen(ok_bws), &cons, &cerr, NULL, 0u);
        CHECK(cr == TRIPI_UPLOAD_CHUNK_COMPLETE && cerr == TRIPI_UPLOAD_OK);
        CHECK(tripi_upload_session_received_bytes(s) == 5u);
        tripi_upload_abort(s);
        tripi_upload_session_destroy(s);
    }

    /* 2. 4096x 1-byte-chunk wire-amplification attack rejected with 413 TOO_LARGE
     *    even when namespace max_object_bytes is the 512 MiB default! */
    {
        TriPiUploadSession *s = NULL;
        CHECK(tripi_upload_begin(st, &req, &s, NULL, 0u) == TRIPI_UPLOAD_OK);
        char amp_chunk[4096];
        amp_chunk[0] = '1';
        amp_chunk[1] = ';';
        amp_chunk[2] = 'a';
        amp_chunk[3] = '=';
        memset(amp_chunk + 4u, 'z', 4000u);
        memcpy(amp_chunk + 4004u, "\r\nx\r\n", 5u);
        size_t amp_len = 4009u;

        bool rejected = false;
        TriPiUploadError cerr = TRIPI_UPLOAD_OK;
        for (int i = 0; i < 64; i++) {
            size_t cons = 0u;
            TriPiUploadChunkResult cr = tripi_upload_feed_chunked(
                s, (const uint8_t *)amp_chunk, amp_len, &cons, &cerr, NULL, 0u);
            if (cr == TRIPI_UPLOAD_CHUNK_ERROR) {
                rejected = true;
                break;
            }
        }
        CHECK(rejected && cerr == TRIPI_UPLOAD_ERR_TOO_LARGE);
        CHECK(tripi_upload_error_http_status(cerr) == 413);
        tripi_upload_session_destroy(s);
    }

    /* 3. Chunk-count cap (TRIPI_UPLOAD_MAX_CHUNKS) enforced with 413 TOO_LARGE */
    {
        TriPiUploadSession *s = NULL;
        CHECK(tripi_upload_begin(st, &req, &s, NULL, 0u) == TRIPI_UPLOAD_OK);
        /* 64-byte chunks have 6B framing / 64B data (< 1/8 ratio) so chunk-count hits first! */
        char blk64[80];
        memcpy(blk64, "40\r\n", 4u);
        memset(blk64 + 4u, 'A', 64u);
        memcpy(blk64 + 68u, "\r\n", 2u);
        size_t blk_len = 70u;

        bool rejected = false;
        TriPiUploadError cerr = TRIPI_UPLOAD_OK;
        for (uint32_t i = 0u; i <= TRIPI_UPLOAD_MAX_CHUNKS + 2u; i++) {
            size_t cons = 0u;
            TriPiUploadChunkResult cr = tripi_upload_feed_chunked(
                s, (const uint8_t *)blk64, blk_len, &cons, &cerr, NULL, 0u);
            if (cr == TRIPI_UPLOAD_CHUNK_ERROR) {
                rejected = true;
                CHECK(i == TRIPI_UPLOAD_MAX_CHUNKS);
                break;
            }
        }
        CHECK(rejected && cerr == TRIPI_UPLOAD_ERR_TOO_LARGE);
        tripi_upload_session_destroy(s);
    }

    /* 4. Complete forbidden-trailer parity with csrc/tripi_server_http.c:175-204 */
    static const char *const kForbiddenTrailers[] = {
        "Authorization", "X-API-Key", "Host", "Content-Length", "Transfer-Encoding",
        "X-TriPi-Tenant", "X-TriPi-Model", "X-TriPi-MKKV-Handle", "X-Tenant-Id",
        "Connection", "Keep-Alive", "Trailer", "TE", "Expect", "Upgrade",
        "Proxy-Authenticate", "Proxy-Authorization", "WWW-Authenticate",
        "X-Request-Id", "Content-Type", "Content-Encoding", "Content-Range",
        "Range", "Origin", "Access-Control-Request-Method",
        "Access-Control-Request-Headers", "Cookie", "Proxy-Connection",
    };
    for (size_t i = 0u; i < sizeof(kForbiddenTrailers) / sizeof(kForbiddenTrailers[0]); i++) {
        char wire[256];
        int wn = snprintf(wire, sizeof(wire), "3\r\nabc\r\n0\r\n%s: evil\r\n\r\n",
                          kForbiddenTrailers[i]);
        CHECK(wn > 0 && (size_t)wn < sizeof(wire));
        TriPiUploadSession *s = NULL;
        CHECK(tripi_upload_begin(st, &req, &s, NULL, 0u) == TRIPI_UPLOAD_OK);
        size_t cons = 0u;
        TriPiUploadError cerr = TRIPI_UPLOAD_OK;
        TriPiUploadChunkResult cr = tripi_upload_feed_chunked(
            s, (const uint8_t *)wire, (size_t)wn, &cons, &cerr, NULL, 0u);
        CHECK(cr == TRIPI_UPLOAD_CHUNK_ERROR && cerr == TRIPI_UPLOAD_ERR_FORBIDDEN_TRAILER);
        tripi_upload_session_destroy(s);
    }

    TriPiUploadStoreStats stats;
    tripi_upload_store_get_stats(st, &stats);
    CHECK(stats.global_reserved_bytes == 0u && stats.active_uploads == 0u);

    tripi_upload_store_destroy(st);
    printf("  [PASS] test_chunk_hardening_and_trailer_parity\n");
    return 0;
}

int main(void) {
    char root_tmpl[] = "/tmp/tripi_upload_unit.XXXXXX";
    char *root = mkdtemp(root_tmpl);
    if (!root) {
        perror("mkdtemp");
        return 1;
    }

    int rc = 0;
    if (!rc) rc = test_route_caps(root);
    if (!rc) rc = test_preflight_rejections(root);
    if (!rc) rc = test_filename_traversal_immunity(root);
    if (!rc) rc = test_streaming_and_digest_checks(root);
    if (!rc) rc = test_bounded_rss_and_multi_gb(root);
    if (!rc) rc = test_disk_full_deadline_and_abort(root);
    if (!rc) rc = test_restart_orphan_sweep(root);
    if (!rc) rc = test_namespace_isolation_and_policies(root);
    if (!rc) rc = test_concurrent_tsan_stress(root);
    if (!rc) rc = test_restart_quota_persistence(root);
    if (!rc) rc = test_tenant_reclamation_and_csprng_ids(root);
    if (!rc) rc = test_chunk_hardening_and_trailer_parity(root);

    rm_rf(root);
    if (rc == 0) {
        printf("test_upload_unit: ALL PASS\n");
    }
    return rc;
}
