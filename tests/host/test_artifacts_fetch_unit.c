/*
 * test_artifacts_fetch_unit.c - Standalone ASan+UBSan+LSan & TSan unit suite
 *                               for Phase 10 Tasks D4 (Authenticated Artifacts,
 *                               /v1/files, Image URL/Preview, /v1/batches) &
 *                               D6 (Guarded Remote Media Fetch Service).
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
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "tripi_artifacts.h"
#include "tripi_media_fetch.h"

#define CHECK(cond) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        return 1; \
    } \
} while (0)

/* ============================================================================
 * Test Helpers: Temp Dir Cleanup, Principals, Clocks & Minimal Media Fixtures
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

static TriPiAuthPrincipal make_tenant_principal(const char *tenant, TriPiAuthScopes scopes) {
    TriPiAuthPrincipal p;
    memset(&p, 0, sizeof(p));
    p.mode = TRIPI_AUTH_MODE_SCOPED;
    p.authenticated = true;
    p.scopes = scopes;
    if (tenant) (void)snprintf(p.tenant_id, sizeof(p.tenant_id), "%s", tenant);
    return p;
}

typedef struct {
    pthread_mutex_t mu;
    double          mono_sec;
    int64_t         wall_sec;
    bool            use_fake_disk;
    uint64_t        fake_disk_avail;
    bool            fail_flush;
    uint64_t        fail_flush_offset;
    int             fail_flush_errno;
} MockArtHooks;

static void mock_art_init(MockArtHooks *m) {
    memset(m, 0, sizeof(*m));
    pthread_mutex_init(&m->mu, NULL);
    m->mono_sec = 1000.0;
    m->wall_sec = 1700000000LL;
}

static void mock_art_destroy(MockArtHooks *m) {
    pthread_mutex_destroy(&m->mu);
}

static double mock_art_mono(void *ctx) {
    MockArtHooks *m = (MockArtHooks *)ctx;
    pthread_mutex_lock(&m->mu);
    double v = m->mono_sec;
    pthread_mutex_unlock(&m->mu);
    return v;
}

static int64_t mock_art_wall(void *ctx) {
    MockArtHooks *m = (MockArtHooks *)ctx;
    pthread_mutex_lock(&m->mu);
    int64_t v = m->wall_sec;
    pthread_mutex_unlock(&m->mu);
    return v;
}

static void mock_art_advance(MockArtHooks *m, double delta_sec) {
    pthread_mutex_lock(&m->mu);
    m->mono_sec += delta_sec;
    m->wall_sec += (int64_t)delta_sec;
    pthread_mutex_unlock(&m->mu);
}

static int mock_art_disk_free(const char *dir, uint64_t *out_avail, void *ctx) {
    (void)dir;
    MockArtHooks *m = (MockArtHooks *)ctx;
    pthread_mutex_lock(&m->mu);
    bool use = m->use_fake_disk;
    uint64_t avail = m->fake_disk_avail;
    pthread_mutex_unlock(&m->mu);
    *out_avail = use ? avail : (1024ULL * 1024ULL * 1024ULL * 1024ULL);
    return 0;
}

static int mock_art_on_flush(uint64_t offset, size_t len, void *ctx) {
    (void)len;
    MockArtHooks *m = (MockArtHooks *)ctx;
    pthread_mutex_lock(&m->mu);
    bool fail = m->fail_flush && offset >= m->fail_flush_offset;
    int errn = m->fail_flush_errno;
    pthread_mutex_unlock(&m->mu);
    return fail ? errn : 0;
}

/* Build a minimal syntactically valid PNG header + IHDR + IEND for testing */
static size_t build_test_png(uint8_t out[64], uint32_t w, uint32_t h) {
    memset(out, 0, 64u);
    static const uint8_t kSig[8] = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};
    memcpy(out, kSig, 8u);
    /* IHDR length = 13 */
    out[8] = 0; out[9] = 0; out[10] = 0; out[11] = 13;
    memcpy(out + 12u, "IHDR", 4u);
    out[16] = (uint8_t)(w >> 24); out[17] = (uint8_t)(w >> 16);
    out[18] = (uint8_t)(w >> 8);  out[19] = (uint8_t)(w & 0xFFu);
    out[20] = (uint8_t)(h >> 24); out[21] = (uint8_t)(h >> 16);
    out[22] = (uint8_t)(h >> 8);  out[23] = (uint8_t)(h & 0xFFu);
    out[24] = 8u; /* bit_depth */
    out[25] = 2u; /* RGB */
    out[26] = 0u; /* compression */
    out[27] = 0u; /* filter */
    out[28] = 0u; /* interlace */
    /* CRC placeholder (4 bytes at 29..32) + IEND chunk */
    out[33] = 0; out[34] = 0; out[35] = 0; out[36] = 0;
    memcpy(out + 37u, "IEND", 4u);
    return 45u;
}

/* Build a minimal valid JPEG with APP0 + SOF0 + EOI */
static size_t build_test_jpeg(uint8_t out[64], uint16_t w, uint16_t h) {
    size_t p = 0u;
    out[p++] = 0xFFu; out[p++] = 0xD8u; /* SOI */
    /* APP0 segment (length 6) */
    out[p++] = 0xFFu; out[p++] = 0xE0u;
    out[p++] = 0x00u; out[p++] = 0x06u;
    out[p++] = 'J'; out[p++] = 'F'; out[p++] = 'I'; out[p++] = 'F';
    /* SOF0 segment (length 11: 2 len + 1 prec + 2 h + 2 w + 1 comp + 3 comp desc) */
    out[p++] = 0xFFu; out[p++] = 0xC0u;
    out[p++] = 0x00u; out[p++] = 0x0Bu;
    out[p++] = 8u; /* precision */
    out[p++] = (uint8_t)(h >> 8); out[p++] = (uint8_t)(h & 0xFFu);
    out[p++] = (uint8_t)(w >> 8); out[p++] = (uint8_t)(w & 0xFFu);
    out[p++] = 3u; /* components */
    out[p++] = 1u; out[p++] = 0x11u; out[p++] = 0u;
    out[p++] = 0xFFu; out[p++] = 0xD9u; /* EOI */
    return p;
}

/* Build a minimal WebP VP8X header */
static size_t build_test_webp_vp8x(uint8_t out[64], uint32_t w, uint32_t h) {
    memset(out, 0, 64u);
    memcpy(out + 0u, "RIFF", 4u);
    out[4] = 22u; /* file size - 8 */
    memcpy(out + 8u, "WEBP", 4u);
    memcpy(out + 12u, "VP8X", 4u);
    out[16] = 10u; /* chunk size */
    uint32_t wm1 = w - 1u;
    uint32_t hm1 = h - 1u;
    out[24] = (uint8_t)(wm1 & 0xFFu);
    out[25] = (uint8_t)((wm1 >> 8) & 0xFFu);
    out[26] = (uint8_t)((wm1 >> 16) & 0xFFu);
    out[27] = (uint8_t)(hm1 & 0xFFu);
    out[28] = (uint8_t)((hm1 >> 8) & 0xFFu);
    out[29] = (uint8_t)((hm1 >> 16) & 0xFFu);
    return 30u;
}

/* Build a minimal WebP VP8L header */
static size_t build_test_webp_vp8l(uint8_t out[64], uint32_t w, uint32_t h) {
    memset(out, 0, 64u);
    memcpy(out + 0u, "RIFF", 4u);
    out[4] = 20u;
    memcpy(out + 8u, "WEBP", 4u);
    memcpy(out + 12u, "VP8L", 4u);
    out[16] = 8u;
    out[20] = 0x2Fu; /* VP8L signature */
    uint32_t bits = ((w - 1u) & 0x3FFFu) | (((h - 1u) & 0x3FFFu) << 14);
    out[21] = (uint8_t)(bits & 0xFFu);
    out[22] = (uint8_t)((bits >> 8) & 0xFFu);
    out[23] = (uint8_t)((bits >> 16) & 0xFFu);
    out[24] = (uint8_t)((bits >> 24) & 0xFFu);
    return 28u;
}

/* Build a minimal WebP VP8 (lossy) header */
static size_t build_test_webp_vp8(uint8_t out[64], uint16_t w, uint16_t h) {
    memset(out, 0, 64u);
    memcpy(out + 0u, "RIFF", 4u);
    out[4] = 22u;
    memcpy(out + 8u, "WEBP", 4u);
    memcpy(out + 12u, "VP8 ", 4u);
    out[16] = 10u;
    /* VP8 payload at offset 20: frame tag (bit 0 == 0 for keyframe), 0x9d 0x01 0x2a, LE16 w, LE16 h */
    out[20] = 0x10u; out[21] = 0x00u; out[22] = 0x00u;
    out[23] = 0x9Du; out[24] = 0x01u; out[25] = 0x2Au;
    out[26] = (uint8_t)(w & 0xFFu); out[27] = (uint8_t)((w >> 8) & 0x3Fu);
    out[28] = (uint8_t)(h & 0xFFu); out[29] = (uint8_t)((h >> 8) & 0x3Fu);
    return 30u;
}

/* ============================================================================
 * D4 Tests: 1. Directory Separation, Opaque IDs & MIME Allowlist
 * ============================================================================ */

static int test_d4_dir_separation_and_opaque_ids(const char *root) {
    char blobs_dir[512], art_dir[512], nested_dir[512], ebuf[256];
    snprintf(blobs_dir, sizeof(blobs_dir), "%s/model_blobs", root);
    snprintf(art_dir, sizeof(art_dir), "%s/artifacts_d4_1", root);
    snprintf(nested_dir, sizeof(nested_dir), "%s/model_blobs/sub", root);

    /* Reject identical or overlapping model_blobs_dir */
    TriPiArtifactStoreConfig cfg;
    tripi_artifact_store_config_default(&cfg, blobs_dir);
    cfg.model_blobs_dir = blobs_dir;
    TriPiArtError err = TRIPI_ART_OK;
    CHECK(tripi_artifact_store_open(&cfg, &err, ebuf, sizeof(ebuf)) == NULL);
    CHECK(err == TRIPI_ART_ERR_INVALID_ARG);

    cfg.artifact_dir = nested_dir;
    CHECK(tripi_artifact_store_open(&cfg, &err, ebuf, sizeof(ebuf)) == NULL);
    CHECK(err == TRIPI_ART_ERR_INVALID_ARG);

    /* Open with strictly distinct directory */
    tripi_artifact_store_config_default(&cfg, art_dir);
    cfg.model_blobs_dir = blobs_dir;
    TriPiArtifactStore *st = tripi_artifact_store_open(&cfg, &err, ebuf, sizeof(ebuf));
    CHECK(st != NULL && err == TRIPI_ART_OK);

    TriPiAuthPrincipal alice = make_tenant_principal("alice", TRIPI_AUTH_SCOPE_INFERENCE);
    const char *payload = "{\"hello\":\"world\"}\n";
    TriPiArtifactUploadReq req;
    memset(&req, 0, sizeof(req));
    req.principal = &alice;
    req.purpose = TRIPI_ARTIFACT_PURPOSE_USER_DATA;
    req.filename = "notes.jsonl";
    req.content_type = "application/jsonl";

    /* Disallowed MIME types (XSS / active content) rejected */
    req.content_type = "text/html";
    CHECK(tripi_artifact_put_bytes(st, &req, payload, strlen(payload), NULL, ebuf, sizeof(ebuf))
          == TRIPI_ART_ERR_UNSUPPORTED_MEDIA);
    req.content_type = "image/svg+xml";
    CHECK(tripi_artifact_put_bytes(st, &req, payload, strlen(payload), NULL, ebuf, sizeof(ebuf))
          == TRIPI_ART_ERR_UNSUPPORTED_MEDIA);
    req.content_type = "application/javascript";
    CHECK(tripi_artifact_put_bytes(st, &req, payload, strlen(payload), NULL, ebuf, sizeof(ebuf))
          == TRIPI_ART_ERR_UNSUPPORTED_MEDIA);

    /* Purpose / MIME mismatch rejected */
    req.purpose = TRIPI_ARTIFACT_PURPOSE_BATCH;
    req.content_type = "image/png";
    CHECK(tripi_artifact_put_bytes(st, &req, payload, strlen(payload), NULL, ebuf, sizeof(ebuf))
          == TRIPI_ART_ERR_UNSUPPORTED_MEDIA);

    /* Path traversal filename rejected */
    req.purpose = TRIPI_ARTIFACT_PURPOSE_USER_DATA;
    req.content_type = "application/jsonl; charset=utf-8";
    req.filename = "../../etc/passwd";
    CHECK(tripi_artifact_put_bytes(st, &req, payload, strlen(payload), NULL, ebuf, sizeof(ebuf))
          == TRIPI_ART_ERR_INVALID_ARG);
    req.filename = "dir/file.jsonl";
    CHECK(tripi_artifact_put_bytes(st, &req, payload, strlen(payload), NULL, ebuf, sizeof(ebuf))
          == TRIPI_ART_ERR_INVALID_ARG);

    /* Valid upload produces cryptographically random opaque file-<32hex> IDs */
    req.filename = "valid_input.jsonl";
    TriPiArtifactInfo i1, i2;
    CHECK(tripi_artifact_put_bytes(st, &req, payload, strlen(payload), &i1, ebuf, sizeof(ebuf))
          == TRIPI_ART_OK);
    CHECK(tripi_artifact_put_bytes(st, &req, payload, strlen(payload), &i2, ebuf, sizeof(ebuf))
          == TRIPI_ART_OK);
    CHECK(strncmp(i1.artifact_id, "file-", 5u) == 0);
    CHECK(strlen(i1.artifact_id) == 37u);
    CHECK(strcmp(i1.artifact_id, i2.artifact_id) != 0); /* cryptographically random */
    CHECK(strcmp(i1.sha256_hex, i2.sha256_hex) == 0);   /* identical content hash */
    CHECK(strcmp(i1.content_type, "application/jsonl") == 0);

    /* Verify JSON formatters emit valid parseable JSON */
    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 256u);
    CHECK(tripi_artifact_format_file_json(&i1, &jb) == 0);
    TriPiJson *parsed = tripi_json_parse(jb.buf, jb.len);
    CHECK(parsed != NULL && parsed->type == TRIPI_JSON_OBJECT);
    CHECK(strcmp(tripi_json_get_str(parsed, "id", ""), i1.artifact_id) == 0);
    CHECK(strcmp(tripi_json_get_str(parsed, "object", ""), "file") == 0);
    tripi_json_free(parsed);
    tripi_jb_free(&jb);

    tripi_artifact_store_close(st);
    printf("  [PASS] test_d4_dir_separation_and_opaque_ids\n");
    return 0;
}

/* ============================================================================
 * D4 Tests: 2. Strict Tenant Isolation (403 & 404 Modes)
 * ============================================================================ */

static int test_d4_tenant_isolation(const char *root) {
    char dir[512], ebuf[256];
    snprintf(dir, sizeof(dir), "%s/artifacts_d4_iso", root);

    for (int mode = 0; mode < 2; mode++) {
        char sub[560];
        snprintf(sub, sizeof(sub), "%s_%d", dir, mode);

        TriPiArtifactStoreConfig cfg;
        tripi_artifact_store_config_default(&cfg, sub);
        cfg.cross_tenant_returns_404 = (mode == 1);
        TriPiArtifactStore *st = tripi_artifact_store_open(&cfg, NULL, ebuf, sizeof(ebuf));
        CHECK(st != NULL);

        TriPiAuthPrincipal alice = make_tenant_principal("tenant-a", TRIPI_AUTH_SCOPE_INFERENCE);
        TriPiAuthPrincipal bob   = make_tenant_principal("tenant-b", TRIPI_AUTH_SCOPE_INFERENCE);
        TriPiAuthPrincipal metrics_only = make_tenant_principal("tenant-a", TRIPI_AUTH_SCOPE_METRICS);
        TriPiAuthPrincipal unauth;
        memset(&unauth, 0, sizeof(unauth));
        unauth.mode = TRIPI_AUTH_MODE_SCOPED;
        unauth.authenticated = false;

        const char *data = "secret tenant-a payload";
        TriPiArtifactUploadReq ureq;
        memset(&ureq, 0, sizeof(ureq));
        ureq.principal = &alice;
        ureq.purpose = TRIPI_ARTIFACT_PURPOSE_USER_DATA;
        ureq.filename = "secret.txt";
        ureq.content_type = "text/plain";

        TriPiArtifactInfo info;
        CHECK(tripi_artifact_put_bytes(st, &ureq, data, strlen(data), &info, ebuf, sizeof(ebuf))
              == TRIPI_ART_OK);

        TriPiArtError expect_cross = (mode == 1) ? TRIPI_ART_ERR_NOT_FOUND : TRIPI_ART_ERR_FORBIDDEN;
        int expect_http = (mode == 1) ? 404 : 403;
        CHECK(tripi_artifact_error_http_status(expect_cross) == expect_http);

        /* Cross-tenant get, download, read_all, delete ALL blocked */
        CHECK(tripi_artifact_get(st, &bob, info.artifact_id, NULL, ebuf, sizeof(ebuf)) == expect_cross);
        TriPiArtifactReader *rdr = NULL;
        CHECK(tripi_artifact_open_download(st, &bob, info.artifact_id, &rdr, ebuf, sizeof(ebuf)) == expect_cross);
        CHECK(rdr == NULL);
        uint8_t *rbuf = NULL;
        size_t rlen = 0u;
        CHECK(tripi_artifact_read_all(st, &bob, info.artifact_id, 0u, &rbuf, &rlen, NULL, ebuf, sizeof(ebuf))
              == expect_cross);
        CHECK(rbuf == NULL);
        CHECK(tripi_artifact_delete(st, &bob, info.artifact_id, ebuf, sizeof(ebuf)) == expect_cross);

        /* Cross-tenant listing returns zero entries */
        TriPiArtifactInfo list_bob[8];
        size_t n_bob = 99u;
        bool more_bob = true;
        CHECK(tripi_artifact_list(st, &bob, TRIPI_ARTIFACT_PURPOSE_NONE, NULL, 8u,
                                  list_bob, 8u, &n_bob, &more_bob, ebuf, sizeof(ebuf)) == TRIPI_ART_OK);
        CHECK(n_bob == 0u && !more_bob);

        /* Unauthenticated & wrong-scope rejected */
        CHECK(tripi_artifact_get(st, &unauth, info.artifact_id, NULL, ebuf, sizeof(ebuf))
              == TRIPI_ART_ERR_UNAUTHENTICATED);
        CHECK(tripi_artifact_get(st, &metrics_only, info.artifact_id, NULL, ebuf, sizeof(ebuf))
              == TRIPI_ART_ERR_FORBIDDEN);

        /* Owner succeeds cleanly */
        CHECK(tripi_artifact_read_all(st, &alice, info.artifact_id, 0u, &rbuf, &rlen, NULL, ebuf, sizeof(ebuf))
              == TRIPI_ART_OK);
        CHECK(rlen == strlen(data) && memcmp(rbuf, data, rlen) == 0);
        free(rbuf);

        TriPiArtifactStoreStats stats;
        tripi_artifact_store_get_stats(st, &stats);
        CHECK(stats.total_cross_tenant_denied == 4u);

        tripi_artifact_store_close(st);
    }
    printf("  [PASS] test_d4_tenant_isolation\n");
    return 0;
}

/* ============================================================================
 * D4 Tests: 3. Active-Download Pinning During Expiry & Deletion
 * ============================================================================ */

static int test_d4_active_download_expiry_pinning(const char *root) {
    char dir[512], ebuf[256];
    snprintf(dir, sizeof(dir), "%s/artifacts_d4_pin", root);

    MockArtHooks mh;
    mock_art_init(&mh);

    TriPiArtifactStoreConfig cfg;
    tripi_artifact_store_config_default(&cfg, dir);
    cfg.default_file_ttl_sec = 60.0;
    cfg.hooks.mono_clock_fn = mock_art_mono;
    cfg.hooks.wall_clock_fn = mock_art_wall;
    cfg.hooks.ctx = &mh;

    TriPiArtifactStore *st = tripi_artifact_store_open(&cfg, NULL, ebuf, sizeof(ebuf));
    CHECK(st != NULL);

    TriPiAuthPrincipal alice = make_tenant_principal("alice", TRIPI_AUTH_SCOPE_INFERENCE);
    uint8_t payload[8192];
    for (size_t i = 0u; i < sizeof(payload); i++) payload[i] = (uint8_t)((i * 37u + 13u) & 0xFFu);

    TriPiArtifactUploadReq ureq;
    memset(&ureq, 0, sizeof(ureq));
    ureq.principal = &alice;
    ureq.purpose = TRIPI_ARTIFACT_PURPOSE_USER_DATA;
    ureq.filename = "stream.bin.txt";
    ureq.content_type = "text/plain";
    ureq.ttl_sec_override = 60.0;

    TriPiArtifactInfo info;
    CHECK(tripi_artifact_put_bytes(st, &ureq, payload, sizeof(payload), &info, ebuf, sizeof(ebuf))
          == TRIPI_ART_OK);

    /* Open two concurrent active download readers BEFORE expiry */
    TriPiArtifactReader *r1 = NULL, *r2 = NULL;
    CHECK(tripi_artifact_open_download(st, &alice, info.artifact_id, &r1, ebuf, sizeof(ebuf)) == TRIPI_ART_OK);
    CHECK(tripi_artifact_open_download(st, &alice, info.artifact_id, &r2, ebuf, sizeof(ebuf)) == TRIPI_ART_OK);

    /* Read first 2048 bytes on r1 */
    uint8_t got1[8192];
    TriPiArtError rerr = TRIPI_ART_OK;
    ssize_t n = tripi_artifact_reader_read(r1, got1, 2048u, &rerr, ebuf, sizeof(ebuf));
    CHECK(n == 2048 && rerr == TRIPI_ART_OK);

    /* Advance monotonic clock PAST TTL (60s -> +120s) while downloads are active! */
    mock_art_advance(&mh, 120.0);

    TriPiArtifactSweepStats sw;
    CHECK(tripi_artifact_sweep_expired(st, &sw) == TRIPI_ART_OK);
    CHECK(sw.expired_deferred == 1u && sw.expired_reclaimed == 0u);

    /* New reads/lookups/lists MUST be rejected immediately as expired */
    CHECK(tripi_artifact_get(st, &alice, info.artifact_id, NULL, ebuf, sizeof(ebuf)) == TRIPI_ART_ERR_EXPIRED);
    TriPiArtifactReader *r3 = NULL;
    CHECK(tripi_artifact_open_download(st, &alice, info.artifact_id, &r3, ebuf, sizeof(ebuf))
          == TRIPI_ART_ERR_EXPIRED);
    CHECK(r3 == NULL);

    /* Verify metadata file STILL exists on disk while readers remain active */
    char mpath[700];
    snprintf(mpath, sizeof(mpath), "%s/meta/%s.json", dir, info.artifact_id);
    struct stat sb;
    CHECK(stat(mpath, &sb) == 0);

    /* Finish reading r1 to EOF -> exact bytes & SHA-256 verified! */
    size_t off1 = 2048u;
    while (off1 < sizeof(payload)) {
        ssize_t rd = tripi_artifact_reader_read(r1, got1 + off1, sizeof(payload) - off1, &rerr, ebuf, sizeof(ebuf));
        CHECK(rd > 0 && rerr == TRIPI_ART_OK);
        off1 += (size_t)rd;
    }
    CHECK(tripi_artifact_reader_read(r1, got1, 16u, &rerr, ebuf, sizeof(ebuf)) == 0 && rerr == TRIPI_ART_OK);
    CHECK(memcmp(got1, payload, sizeof(payload)) == 0);

    /* Close r1: r2 still pins artifact -> MUST NOT be reclaimed yet! */
    tripi_artifact_reader_close(r1);
    CHECK(stat(mpath, &sb) == 0);

    /* Read all of r2 to EOF cleanly */
    uint8_t got2[8192];
    size_t off2 = 0u;
    while (off2 < sizeof(payload)) {
        ssize_t rd = tripi_artifact_reader_read(r2, got2 + off2, 1024u, &rerr, ebuf, sizeof(ebuf));
        CHECK(rd > 0 && rerr == TRIPI_ART_OK);
        off2 += (size_t)rd;
    }
    CHECK(tripi_artifact_reader_read(r2, got2, 16u, &rerr, ebuf, sizeof(ebuf)) == 0 && rerr == TRIPI_ART_OK);
    CHECK(memcmp(got2, payload, sizeof(payload)) == 0);

    /* Final release (close r2) MUST immediately reclaim files & quota! */
    tripi_artifact_reader_close(r2);
    CHECK(stat(mpath, &sb) != 0 && errno == ENOENT);

    uint64_t used = 999u, resv = 999u;
    uint32_t cnt = 99u;
    CHECK(tripi_artifact_store_get_tenant_usage(st, "alice", &used, &resv, &cnt) == 0);
    CHECK(used == 0u && resv == 0u && cnt == 0u);

    /* Also verify delete during active download defers unlink until reader closes */
    CHECK(tripi_artifact_put_bytes(st, &ureq, payload, 1024u, &info, ebuf, sizeof(ebuf)) == TRIPI_ART_OK);
    CHECK(tripi_artifact_open_download(st, &alice, info.artifact_id, &r1, ebuf, sizeof(ebuf)) == TRIPI_ART_OK);
    CHECK(tripi_artifact_delete(st, &alice, info.artifact_id, ebuf, sizeof(ebuf)) == TRIPI_ART_OK);
    CHECK(tripi_artifact_get(st, &alice, info.artifact_id, NULL, ebuf, sizeof(ebuf)) == TRIPI_ART_ERR_NOT_FOUND);
    snprintf(mpath, sizeof(mpath), "%s/meta/%s.json", dir, info.artifact_id);
    CHECK(stat(mpath, &sb) == 0); /* still pinned */
    off1 = 0u;
    while (off1 < 1024u) {
        ssize_t rd = tripi_artifact_reader_read(r1, got1 + off1, 256u, &rerr, ebuf, sizeof(ebuf));
        CHECK(rd > 0 && rerr == TRIPI_ART_OK);
        off1 += (size_t)rd;
    }
    CHECK(tripi_artifact_reader_read(r1, got1, 16u, &rerr, ebuf, sizeof(ebuf)) == 0 && rerr == TRIPI_ART_OK);
    tripi_artifact_reader_close(r1);
    CHECK(stat(mpath, &sb) != 0 && errno == ENOENT); /* reclaimed on final close */

    tripi_artifact_store_close(st);
    mock_art_destroy(&mh);
    printf("  [PASS] test_d4_active_download_expiry_pinning\n");
    return 0;
}

/* ============================================================================
 * D4 Tests: 4. Partial/Aborted Uploads, Chunked Streaming, Quota & Disk-Full
 * ============================================================================ */

static int test_d4_partial_quota_and_disk_full(const char *root) {
    char dir[512], ebuf[256];
    snprintf(dir, sizeof(dir), "%s/artifacts_d4_quota", root);

    MockArtHooks mh;
    mock_art_init(&mh);

    TriPiArtifactStoreConfig cfg;
    tripi_artifact_store_config_default(&cfg, dir);
    cfg.max_file_bytes = 4096u;
    cfg.per_tenant_quota_bytes = 6000u;
    cfg.global_quota_bytes = 8000u;
    cfg.min_free_disk_bytes = 1024u;
    cfg.hooks.mono_clock_fn = mock_art_mono;
    cfg.hooks.wall_clock_fn = mock_art_wall;
    cfg.hooks.disk_free_fn = mock_art_disk_free;
    cfg.hooks.on_flush_fn = mock_art_on_flush;
    cfg.hooks.ctx = &mh;

    TriPiArtifactStore *st = tripi_artifact_store_open(&cfg, NULL, ebuf, sizeof(ebuf));
    CHECK(st != NULL);

    TriPiAuthPrincipal alice = make_tenant_principal("alice", TRIPI_AUTH_SCOPE_INFERENCE);
    TriPiAuthPrincipal bob   = make_tenant_principal("bob", TRIPI_AUTH_SCOPE_INFERENCE);

    /* 1. Partial/aborted upload releases quota and leaves zero artifacts */
    TriPiArtifactUploadReq ureq;
    memset(&ureq, 0, sizeof(ureq));
    ureq.principal = &alice;
    ureq.purpose = TRIPI_ARTIFACT_PURPOSE_USER_DATA;
    ureq.framing = TRIPI_UPLOAD_FRAMING_FIXED;
    ureq.declared_size = 2000u;
    ureq.filename = "partial.txt";
    ureq.content_type = "text/plain";

    TriPiArtifactUpload *up = NULL;
    CHECK(tripi_artifact_upload_begin(st, &ureq, &up, ebuf, sizeof(ebuf)) == TRIPI_ART_OK);
    char chunk[1000];
    memset(chunk, 'A', sizeof(chunk));
    CHECK(tripi_artifact_upload_write(up, chunk, 500u, ebuf, sizeof(ebuf)) == TRIPI_ART_OK);
    /* Commit truncated upload -> size mismatch & cleanup */
    CHECK(tripi_artifact_upload_commit(up, NULL, ebuf, sizeof(ebuf)) == TRIPI_ART_ERR_INVALID_ARG);
    tripi_artifact_upload_destroy(up);

    uint64_t used = 99u, resv = 99u;
    uint32_t cnt = 99u;
    CHECK(tripi_artifact_store_get_tenant_usage(st, "alice", &used, &resv, &cnt) == 0);
    CHECK(used == 0u && resv == 0u && cnt == 0u);

    /* 2. Chunked RFC 9112 streaming with 1-byte splits & SHA-256 verification */
    const char *msg = "hello-chunked-d4!";
    char msg_sha[TRIPI_SHA256_HEX];
    tripi_sha256_bytes_hex(msg, strlen(msg), msg_sha);

    memset(&ureq, 0, sizeof(ureq));
    ureq.principal = &alice;
    ureq.purpose = TRIPI_ARTIFACT_PURPOSE_USER_DATA;
    ureq.framing = TRIPI_UPLOAD_FRAMING_CHUNKED;
    ureq.expected_sha256 = msg_sha;
    ureq.filename = "chunked.txt";
    ureq.content_type = "text/plain";

    CHECK(tripi_artifact_upload_begin(st, &ureq, &up, ebuf, sizeof(ebuf)) == TRIPI_ART_OK);
    const char *wire = "5\r\nhello\r\nc\r\n-chunked-d4!\r\n0\r\nX-Note: ok\r\n\r\n";
    size_t wlen = strlen(wire);
    TriPiUploadChunkResult cres = TRIPI_UPLOAD_CHUNK_NEED_DATA;
    TriPiArtError cerr = TRIPI_ART_OK;
    for (size_t i = 0u; i < wlen; i++) {
        size_t consumed = 0u;
        cres = tripi_artifact_upload_feed_chunked(up, (const uint8_t *)&wire[i], 1u,
                                                  &consumed, &cerr, ebuf, sizeof(ebuf));
        CHECK(consumed == 1u && cerr == TRIPI_ART_OK);
    }
    CHECK(cres == TRIPI_UPLOAD_CHUNK_COMPLETE);
    TriPiArtifactInfo cinfo;
    CHECK(tripi_artifact_upload_commit(up, &cinfo, ebuf, sizeof(ebuf)) == TRIPI_ART_OK);
    tripi_artifact_upload_destroy(up);
    CHECK(cinfo.size_bytes == strlen(msg) && strcmp(cinfo.sha256_hex, msg_sha) == 0);

    /* 3. Per-file ceiling (413) & per-tenant quota (507) */
    uint8_t big[5000];
    memset(big, 'B', sizeof(big));
    ureq.framing = TRIPI_UPLOAD_FRAMING_FIXED;
    ureq.expected_sha256 = NULL;
    ureq.filename = "big.txt";
    CHECK(tripi_artifact_put_bytes(st, &ureq, big, 4500u, NULL, ebuf, sizeof(ebuf))
          == TRIPI_ART_ERR_TOO_LARGE);

    CHECK(tripi_artifact_put_bytes(st, &ureq, big, 3500u, NULL, ebuf, sizeof(ebuf))
          == TRIPI_ART_OK);
    /* 17 + 3500 + 3000 = 6517 > per_tenant_quota 6000 -> QUOTA_EXCEEDED */
    CHECK(tripi_artifact_put_bytes(st, &ureq, big, 3000u, NULL, ebuf, sizeof(ebuf))
          == TRIPI_ART_ERR_QUOTA_EXCEEDED);

    /* Global quota: bob uploads 4000 (total 7517 <= 8000 OK), then 1000 -> QUOTA_EXCEEDED */
    ureq.principal = &bob;
    CHECK(tripi_artifact_put_bytes(st, &ureq, big, 4000u, NULL, ebuf, sizeof(ebuf))
          == TRIPI_ART_OK);
    CHECK(tripi_artifact_put_bytes(st, &ureq, big, 1000u, NULL, ebuf, sizeof(ebuf))
          == TRIPI_ART_ERR_QUOTA_EXCEEDED);

    /* 4. Disk-free floor (507) & mid-write ENOSPC (507) with clean rollback */
    mh.use_fake_disk = true;
    mh.fake_disk_avail = 512u; /* < min_free_disk_bytes (1024) */
    ureq.principal = &alice;
    CHECK(tripi_artifact_put_bytes(st, &ureq, big, 200u, NULL, ebuf, sizeof(ebuf))
          == TRIPI_ART_ERR_DISK_FULL);
    mh.use_fake_disk = false;

    mh.fail_flush = true;
    mh.fail_flush_offset = 0u;
    mh.fail_flush_errno = ENOSPC;
    CHECK(tripi_artifact_put_bytes(st, &ureq, big, 200u, NULL, ebuf, sizeof(ebuf))
          == TRIPI_ART_ERR_DISK_FULL);
    mh.fail_flush = false;

    /* Reserved bytes MUST be zero after every failure */
    CHECK(tripi_artifact_store_get_tenant_usage(st, "alice", &used, &resv, &cnt) == 0);
    CHECK(resv == 0u && used == 3500u + strlen(msg));

    tripi_artifact_store_close(st);
    mock_art_destroy(&mh);
    printf("  [PASS] test_d4_partial_quota_and_disk_full\n");
    return 0;
}

/* ============================================================================
 * D4 Tests: 5. Restart Crash Recovery (Orphans, Corrupt Meta, Expiry, Quota)
 * ============================================================================ */

static int test_d4_restart_crash_recovery(const char *root) {
    char dir[512], ebuf[256];
    snprintf(dir, sizeof(dir), "%s/artifacts_d4_recov", root);

    MockArtHooks mh;
    mock_art_init(&mh);

    TriPiArtifactStoreConfig cfg;
    tripi_artifact_store_config_default(&cfg, dir);
    cfg.per_tenant_quota_bytes = 5000u;
    cfg.global_quota_bytes = 10000u;
    cfg.hooks.mono_clock_fn = mock_art_mono;
    cfg.hooks.wall_clock_fn = mock_art_wall;
    cfg.hooks.ctx = &mh;

    TriPiArtifactStore *st = tripi_artifact_store_open(&cfg, NULL, ebuf, sizeof(ebuf));
    CHECK(st != NULL);

    TriPiAuthPrincipal alice = make_tenant_principal("alice", TRIPI_AUTH_SCOPE_INFERENCE);
    char live_payload[3000];
    memset(live_payload, 'L', sizeof(live_payload));

    TriPiArtifactUploadReq ureq;
    memset(&ureq, 0, sizeof(ureq));
    ureq.principal = &alice;
    ureq.purpose = TRIPI_ARTIFACT_PURPOSE_USER_DATA;
    ureq.filename = "durable.txt";
    ureq.content_type = "text/plain";
    ureq.ttl_sec_override = 3600.0;

    TriPiArtifactInfo live_info, exp_info;
    CHECK(tripi_artifact_put_bytes(st, &ureq, live_payload, sizeof(live_payload), &live_info, ebuf, sizeof(ebuf))
          == TRIPI_ART_OK);

    ureq.filename = "short_lived.txt";
    ureq.ttl_sec_override = 30.0;
    CHECK(tripi_artifact_put_bytes(st, &ureq, "soon-gone", 9u, &exp_info, ebuf, sizeof(ebuf))
          == TRIPI_ART_OK);

    tripi_artifact_store_close(st);

    /* Simulate crash debris on disk: stale .part, stale .tmp-meta, corrupt .json, orphan .bin */
    char p1[640], p2[640], p3[640];
    snprintf(p1, sizeof(p1), "%s/uploads/artifacts/.tmp/stale-crash.part", dir);
    snprintf(p2, sizeof(p2), "%s/meta/.tmp-meta-crash.tmp", dir);
    snprintf(p3, sizeof(p3), "%s/meta/file-deadbeefdeadbeefdeadbeefdeadbeef.json", dir);
    int fd = open(p1, O_WRONLY | O_CREAT | O_TRUNC, 0600); CHECK(fd >= 0); CHECK(write(fd, "x", 1u) == 1); close(fd);
    fd = open(p2, O_WRONLY | O_CREAT | O_TRUNC, 0600); CHECK(fd >= 0); CHECK(write(fd, "{", 1u) == 1); close(fd);
    fd = open(p3, O_WRONLY | O_CREAT | O_TRUNC, 0600); CHECK(fd >= 0); CHECK(write(fd, "{corrupt", 8u) == 8); close(fd);

    /* Advance wall clock 120s so short_lived expired across restart while durable survives */
    mock_art_advance(&mh, 120.0);

    st = tripi_artifact_store_open(&cfg, NULL, ebuf, sizeof(ebuf));
    CHECK(st != NULL);

    TriPiArtifactStoreStats stats;
    tripi_artifact_store_get_stats(st, &stats);
    CHECK(stats.recovery.artifacts_recovered == 1u);
    CHECK(stats.recovery.expired_on_open == 1u);
    CHECK(stats.recovery.corrupt_skipped == 1u);
    CHECK(stats.recovery.orphans_swept >= 2u);
    CHECK(stats.global_used_bytes == sizeof(live_payload));

    /* Live artifact survived restart intact */
    uint8_t *got = NULL;
    size_t got_len = 0u;
    CHECK(tripi_artifact_read_all(st, &alice, live_info.artifact_id, 0u, &got, &got_len, NULL, ebuf, sizeof(ebuf))
          == TRIPI_ART_OK);
    CHECK(got_len == sizeof(live_payload) && memcmp(got, live_payload, got_len) == 0);
    free(got);

    /* Expired artifact is gone */
    CHECK(tripi_artifact_get(st, &alice, exp_info.artifact_id, NULL, ebuf, sizeof(ebuf))
          == TRIPI_ART_ERR_NOT_FOUND);

    /* Persisted quota is enforced after restart (3000 + 2500 > 5000 -> QUOTA_EXCEEDED!) */
    CHECK(tripi_artifact_put_bytes(st, &ureq, live_payload, 2500u, NULL, ebuf, sizeof(ebuf))
          == TRIPI_ART_ERR_QUOTA_EXCEEDED);

    /* Bit-flip on backing file detected at download EOF via running SHA-256! */
    uint8_t tam_payload[64];
    memset(tam_payload, 'Z', sizeof(tam_payload));
    TriPiArtifactInfo tam_info;
    ureq.filename = "tamper.txt";
    ureq.ttl_sec_override = 3600.0;
    CHECK(tripi_artifact_put_bytes(st, &ureq, tam_payload, sizeof(tam_payload), &tam_info, ebuf, sizeof(ebuf))
          == TRIPI_ART_OK);
    /* Locate backing .bin file under dir/data and flip 1 byte */
    char data_root[600];
    snprintf(data_root, sizeof(data_root), "%s/data", dir);
    DIR *dp = opendir(data_root);
    CHECK(dp != NULL);
    struct dirent *de;
    bool flipped = false;
    while ((de = readdir(dp)) != NULL) {
        if (de->d_name[0] == '.') continue;
        char binp[1024];
        snprintf(binp, sizeof(binp), "%s/%s/%s.bin", data_root, de->d_name, tam_info.artifact_id);
        int tfd = open(binp, O_RDWR);
        if (tfd >= 0) {
            uint8_t b = 0;
            if (pread(tfd, &b, 1u, 0) == 1) {
                b ^= 0xFFu;
                if (pwrite(tfd, &b, 1u, 0) == 1) flipped = true;
            }
            close(tfd);
            break;
        }
    }
    closedir(dp);
    CHECK(flipped);
    CHECK(tripi_artifact_read_all(st, &alice, tam_info.artifact_id, 0u, &got, &got_len, NULL, ebuf, sizeof(ebuf))
          == TRIPI_ART_ERR_CORRUPT);
    CHECK(got == NULL);

    tripi_artifact_store_close(st);
    /* Reopening with verify_sha256_on_open=true quarantines the tampered file! */
    st = tripi_artifact_store_open(&cfg, NULL, ebuf, sizeof(ebuf));
    CHECK(st != NULL);
    tripi_artifact_store_get_stats(st, &stats);
    CHECK(stats.recovery.corrupt_skipped == 1u);
    CHECK(tripi_artifact_get(st, &alice, tam_info.artifact_id, NULL, ebuf, sizeof(ebuf))
          == TRIPI_ART_ERR_NOT_FOUND);

    tripi_artifact_store_close(st);
    mock_art_destroy(&mh);
    printf("  [PASS] test_d4_restart_crash_recovery\n");
    return 0;
}

/* ============================================================================
 * D4 Tests: 6. Image URL Delivery & Opt-In Progressive Preview Hook
 * ============================================================================ */

typedef struct {
    int  count;
    int  steps[8];
    char ids[8][TRIPI_ART_ID_MAX_LEN + 1u];
} PreviewCapture;

static void on_preview_capture(const TriPiImagePreviewEvent *ev, void *user) {
    PreviewCapture *pc = (PreviewCapture *)user;
    if (pc->count < 8) {
        pc->steps[pc->count] = ev->step;
        (void)snprintf(pc->ids[pc->count], sizeof(pc->ids[0]), "%s", ev->artifact_id);
    }
    pc->count++;
}

static int test_d4_image_url_and_previews(const char *root) {
    char dir[512], ebuf[256];
    snprintf(dir, sizeof(dir), "%s/artifacts_d4_img", root);

    /* Verify b64_json default preserved */
    TriPiImageResponseFormat fmt = TRIPI_IMG_RESP_FMT_URL;
    CHECK(tripi_artifact_parse_image_response_format(NULL, &fmt) == TRIPI_ART_OK && fmt == TRIPI_IMG_RESP_FMT_B64_JSON);
    CHECK(tripi_artifact_parse_image_response_format("", &fmt) == TRIPI_ART_OK && fmt == TRIPI_IMG_RESP_FMT_B64_JSON);
    CHECK(tripi_artifact_parse_image_response_format("b64_json", &fmt) == TRIPI_ART_OK && fmt == TRIPI_IMG_RESP_FMT_B64_JSON);
    CHECK(tripi_artifact_parse_image_response_format("url", &fmt) == TRIPI_ART_OK && fmt == TRIPI_IMG_RESP_FMT_URL);
    CHECK(tripi_artifact_parse_image_response_format("raw_file", &fmt) == TRIPI_ART_ERR_INVALID_ARG);

    TriPiArtifactStoreConfig cfg;
    tripi_artifact_store_config_default(&cfg, dir);
    TriPiArtifactStore *st = tripi_artifact_store_open(&cfg, NULL, ebuf, sizeof(ebuf));
    CHECK(st != NULL);

    TriPiAuthPrincipal alice = make_tenant_principal("alice", TRIPI_AUTH_SCOPE_INFERENCE);
    TriPiAuthPrincipal bob   = make_tenant_principal("bob", TRIPI_AUTH_SCOPE_INFERENCE);

    uint8_t png[64];
    size_t png_len = build_test_png(png, 512u, 512u);

    /* Publish final generated image for response_format="url" */
    TriPiArtifactInfo img_info;
    CHECK(tripi_artifact_publish_image(st, &alice, png, png_len, "image/png", 512, 512, 0.0,
                                       &img_info, ebuf, sizeof(ebuf)) == TRIPI_ART_OK);
    CHECK(strncmp(img_info.artifact_id, "img-", 4u) == 0);
    CHECK(strstr(img_info.download_url, img_info.artifact_id) != NULL);
    CHECK(img_info.image_width == 512 && img_info.image_height == 512);
    CHECK(img_info.expires_at > img_info.created_at);

    /* Cross-tenant image URL access denied */
    CHECK(tripi_artifact_get(st, &bob, img_info.artifact_id, NULL, ebuf, sizeof(ebuf))
          == TRIPI_ART_ERR_FORBIDDEN);

    /* Format OpenAI response_format="url" JSON */
    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 256u);
    CHECK(tripi_artifact_format_image_url_response(&img_info, &jb) == 0);
    TriPiJson *j = tripi_json_parse(jb.buf, jb.len);
    CHECK(j != NULL && j->type == TRIPI_JSON_OBJECT);
    const TriPiJson *data_arr = tripi_json_get(j, "data");
    CHECK(data_arr != NULL && tripi_json_len(data_arr) == 1u);
    const TriPiJson *item0 = tripi_json_at(data_arr, 0u);
    CHECK(strcmp(tripi_json_get_str(item0, "url", ""), img_info.download_url) == 0);
    CHECK(strcmp(tripi_json_get_str(item0, "artifact_id", ""), img_info.artifact_id) == 0);
    tripi_json_free(j);
    tripi_jb_free(&jb);

    /* Opt-in progressive preview hook: OFF by default is a no-op */
    TriPiImagePreviewHook hook;
    memset(&hook, 0, sizeof(hook));
    bool emitted = true;
    CHECK(tripi_artifact_publish_image_preview(st, &alice, &hook, 4, 12, png, png_len,
                                               "image/png", 512, 512, &emitted, NULL, ebuf, sizeof(ebuf))
          == TRIPI_ART_OK && !emitted);

    /* Opt-in enabled: emit every 4 steps with replace_previous=true */
    PreviewCapture pc;
    memset(&pc, 0, sizeof(pc));
    hook.enabled = true;
    hook.preview_interval_steps = 4;
    hook.max_previews = 4;
    hook.replace_previous = true;
    hook.on_preview = on_preview_capture;
    hook.user = &pc;

    for (int step = 1; step <= 12; step++) {
        TriPiImagePreviewEvent ev;
        CHECK(tripi_artifact_publish_image_preview(st, &alice, &hook, step, 12, png, png_len,
                                                   "image/png", 512, 512, &emitted, &ev, ebuf, sizeof(ebuf))
              == TRIPI_ART_OK);
        if (step % 4 == 0) {
            CHECK(emitted && ev.step == step && ev.total_steps == 12);
        } else {
            CHECK(!emitted);
        }
    }
    CHECK(pc.count == 3);
    CHECK(pc.steps[0] == 4 && pc.steps[1] == 8 && pc.steps[2] == 12);
    /* Earlier superseded previews were cleaned up, latest preview still readable */
    CHECK(tripi_artifact_get(st, &alice, pc.ids[0], NULL, ebuf, sizeof(ebuf)) == TRIPI_ART_ERR_NOT_FOUND);
    CHECK(tripi_artifact_get(st, &alice, pc.ids[2], NULL, ebuf, sizeof(ebuf)) == TRIPI_ART_OK);

    tripi_artifact_store_close(st);
    printf("  [PASS] test_d4_image_url_and_previews\n");
    return 0;
}

/* ============================================================================
 * D4 Tests: 7. Durable /v1/batches (JSONL, Idempotency, Model-Gen Binding,
 *              Retries, Crash Journal, Deterministic Order, S1 Prio, Cancel)
 * ============================================================================ */

typedef struct {
    int calls_per_line[4];
    int prio_seen[4];
} BatchMockExec;

static TriPiBatchExecOutcome mock_batch_exec(const TriPiBatchExecTicket *t,
                                             TriPiBatchItemExecResult *out_res,
                                             void *ctx) {
    BatchMockExec *bm = (BatchMockExec *)ctx;
    if (t->line_index < 4u) {
        bm->calls_per_line[t->line_index]++;
        bm->prio_seen[t->line_index] = t->sched_priority;
    }
    /* Verify low-priority S1 admission ticket carries owned value buffers & TRIPI_SCHED_PRIO_BATCH */
    if (t->sched_priority != TRIPI_SCHED_PRIO_BATCH || !t->body_json || t->body_json_len == 0u) {
        return TRIPI_BATCH_EXEC_FATAL_ERR;
    }

    if (t->line_index == 0u) {
        /* Retryable failure on attempt 1, succeeds on attempt 2 */
        if (t->attempt == 1u) {
            out_res->http_status = 503;
            snprintf(out_res->error_code, sizeof(out_res->error_code), "overloaded");
            snprintf(out_res->error_message, sizeof(out_res->error_message), "try again");
            return TRIPI_BATCH_EXEC_RETRYABLE_ERR;
        }
        out_res->http_status = 200;
        snprintf(out_res->request_id, sizeof(out_res->request_id), "req_line_0");
        const char *r = "{\"choices\":[{\"text\":\"ans0\"}]}";
        out_res->response_json = strdup(r);
        out_res->response_json_len = strlen(r);
        return TRIPI_BATCH_EXEC_OK;
    }
    if (t->line_index == 1u) {
        out_res->http_status = 200;
        snprintf(out_res->request_id, sizeof(out_res->request_id), "req_line_1");
        const char *r = "{\"choices\":[{\"text\":\"ans1\"}]}";
        out_res->response_json = strdup(r);
        out_res->response_json_len = strlen(r);
        return TRIPI_BATCH_EXEC_OK;
    }
    if (t->line_index == 2u) {
        out_res->http_status = 400;
        snprintf(out_res->error_code, sizeof(out_res->error_code), "invalid_prompt");
        snprintf(out_res->error_message, sizeof(out_res->error_message), "fatal client error");
        return TRIPI_BATCH_EXEC_FATAL_ERR;
    }
    /* line 3: always retryable -> exhausts max_retries=2 after 3 total attempts */
    out_res->http_status = 429;
    snprintf(out_res->error_code, sizeof(out_res->error_code), "rate_limited");
    snprintf(out_res->error_message, sizeof(out_res->error_message), "still busy");
    return TRIPI_BATCH_EXEC_RETRYABLE_ERR;
}

static TriPiBatchExecOutcome fail_if_called_exec(const TriPiBatchExecTicket *t,
                                                 TriPiBatchItemExecResult *out_res,
                                                 void *ctx) {
    (void)t; (void)out_res;
    int *called = (int *)ctx;
    (*called)++;
    return TRIPI_BATCH_EXEC_OK;
}

static int test_d4_batches_full_lifecycle(const char *root) {
    char dir[512], ebuf[256];
    snprintf(dir, sizeof(dir), "%s/artifacts_d4_batches", root);

    TriPiArtifactStoreConfig cfg;
    tripi_artifact_store_config_default(&cfg, dir);
    TriPiArtifactStore *st = tripi_artifact_store_open(&cfg, NULL, ebuf, sizeof(ebuf));
    CHECK(st != NULL);

    TriPiAuthPrincipal alice = make_tenant_principal("alice", TRIPI_AUTH_SCOPE_INFERENCE);
    TriPiAuthPrincipal bob   = make_tenant_principal("bob", TRIPI_AUTH_SCOPE_INFERENCE);

    TriPiBatchModelBinding mb1;
    memset(&mb1, 0, sizeof(mb1));
    snprintf(mb1.model_id, sizeof(mb1.model_id), "qwen4-35b-a3b");
    mb1.model_generation = 1u;
    memset(mb1.weights_digest, 'a', 64u);
    mb1.weights_digest[64] = '\0';

    /* 1. Strict JSONL validation negatives */
    TriPiArtifactUploadReq ureq;
    memset(&ureq, 0, sizeof(ureq));
    ureq.principal = &alice;
    ureq.purpose = TRIPI_ARTIFACT_PURPOSE_BATCH;
    ureq.content_type = "application/jsonl";
    ureq.filename = "bad_dup.jsonl";

    const char *dup_jsonl =
        "{\"custom_id\":\"c1\",\"method\":\"POST\",\"url\":\"/v1/chat/completions\",\"body\":{\"model\":\"qwen4-35b-a3b\",\"messages\":[]}}\n"
        "{\"custom_id\":\"c1\",\"method\":\"POST\",\"url\":\"/v1/chat/completions\",\"body\":{\"model\":\"qwen4-35b-a3b\",\"messages\":[]}}\n";
    TriPiArtifactInfo dup_f;
    CHECK(tripi_artifact_put_bytes(st, &ureq, dup_jsonl, strlen(dup_jsonl), &dup_f, ebuf, sizeof(ebuf)) == TRIPI_ART_OK);

    TriPiBatchCreateReq breq;
    memset(&breq, 0, sizeof(breq));
    breq.principal = &alice;
    breq.input_file_id = dup_f.artifact_id;
    breq.endpoint = "/v1/chat/completions";
    breq.completion_window = "24h";
    breq.model_binding = mb1;
    CHECK(tripi_batch_create(st, &breq, NULL, NULL, ebuf, sizeof(ebuf)) == TRIPI_ART_ERR_INVALID_JSONL);

    /* Disallowed endpoint */
    breq.endpoint = "/v1/admin/reload";
    CHECK(tripi_batch_create(st, &breq, NULL, NULL, ebuf, sizeof(ebuf)) == TRIPI_ART_ERR_INVALID_ARG);

    /* Mismatched body.model, non-POST method, mismatched line url, unknown top-level key */
    const char *bad_cases[] = {
        "{\"custom_id\":\"c1\",\"method\":\"POST\",\"url\":\"/v1/chat/completions\",\"body\":{\"model\":\"other-model\"}}\n",
        "{\"custom_id\":\"c1\",\"method\":\"GET\",\"url\":\"/v1/chat/completions\",\"body\":{}}\n",
        "{\"custom_id\":\"c1\",\"method\":\"POST\",\"url\":\"/v1/embeddings\",\"body\":{}}\n",
        "{\"custom_id\":\"c1\",\"method\":\"POST\",\"url\":\"/v1/chat/completions\",\"body\":{},\"extra\":1}\n",
    };
    breq.endpoint = "/v1/chat/completions";
    for (size_t bi = 0u; bi < sizeof(bad_cases) / sizeof(bad_cases[0]); bi++) {
        TriPiArtifactInfo bf;
        ureq.filename = "bad_case.jsonl";
        CHECK(tripi_artifact_put_bytes(st, &ureq, bad_cases[bi], strlen(bad_cases[bi]),
                                       &bf, ebuf, sizeof(ebuf)) == TRIPI_ART_OK);
        breq.input_file_id = bf.artifact_id;
        CHECK(tripi_batch_create(st, &breq, NULL, NULL, ebuf, sizeof(ebuf)) == TRIPI_ART_ERR_INVALID_JSONL);
    }

    /* Wrong artifact purpose rejected for batch input */
    ureq.purpose = TRIPI_ARTIFACT_PURPOSE_USER_DATA;
    ureq.filename = "wrong_purpose.jsonl";
    TriPiArtifactInfo wp_f;
    const char *one_line = "{\"custom_id\":\"c1\",\"method\":\"POST\",\"url\":\"/v1/chat/completions\",\"body\":{}}\n";
    CHECK(tripi_artifact_put_bytes(st, &ureq, one_line, strlen(one_line), &wp_f, ebuf, sizeof(ebuf)) == TRIPI_ART_OK);
    breq.input_file_id = wp_f.artifact_id;
    CHECK(tripi_batch_create(st, &breq, NULL, NULL, ebuf, sizeof(ebuf)) == TRIPI_ART_ERR_INVALID_ARG);
    ureq.purpose = TRIPI_ARTIFACT_PURPOSE_BATCH;

    /* Upload valid 4-line JSONL */
    const char *good_jsonl =
        "{\"custom_id\":\"req-0\",\"method\":\"POST\",\"url\":\"/v1/chat/completions\",\"body\":{\"model\":\"qwen4-35b-a3b\",\"n\":0}}\n"
        "{\"custom_id\":\"req-1\",\"method\":\"POST\",\"url\":\"/v1/chat/completions\",\"body\":{\"model\":\"qwen4-35b-a3b\",\"n\":1}}\n"
        "{\"custom_id\":\"req-2\",\"method\":\"POST\",\"url\":\"/v1/chat/completions\",\"body\":{\"model\":\"qwen4-35b-a3b\",\"n\":2}}\n"
        "{\"custom_id\":\"req-3\",\"method\":\"POST\",\"url\":\"/v1/chat/completions\",\"body\":{\"model\":\"qwen4-35b-a3b\",\"n\":3}}\n";
    ureq.filename = "good_4.jsonl";
    TriPiArtifactInfo in_f;
    CHECK(tripi_artifact_put_bytes(st, &ureq, good_jsonl, strlen(good_jsonl), &in_f, ebuf, sizeof(ebuf)) == TRIPI_ART_OK);

    /* 2. Idempotent creation + conflict check + cross-tenant isolation */
    breq.input_file_id = in_f.artifact_id;
    breq.endpoint = "/v1/chat/completions";
    breq.idempotency_key = "idem-key-001";
    breq.max_retries = 2u;

    TriPiBatchInfo b1, b1_replay;
    bool replayed = true;
    CHECK(tripi_batch_create(st, &breq, &b1, &replayed, ebuf, sizeof(ebuf)) == TRIPI_ART_OK);
    CHECK(!replayed && strncmp(b1.batch_id, "batch-", 6u) == 0);
    CHECK(b1.sched_priority == TRIPI_SCHED_PRIO_BATCH);
    CHECK(b1.counts.total == 4u && b1.counts.pending == 4u);

    /* Input file pinned by active batch -> cannot be deleted (409 Conflict) */
    CHECK(tripi_artifact_delete(st, &alice, in_f.artifact_id, ebuf, sizeof(ebuf)) == TRIPI_ART_ERR_CONFLICT);

    /* Duplicate submit with same idempotency_key -> idempotent replay */
    CHECK(tripi_batch_create(st, &breq, &b1_replay, &replayed, ebuf, sizeof(ebuf)) == TRIPI_ART_OK);
    CHECK(replayed && strcmp(b1.batch_id, b1_replay.batch_id) == 0);

    /* Same idempotency_key with different model_generation -> 409 Conflict */
    TriPiBatchCreateReq breq_conf = breq;
    breq_conf.model_binding.model_generation = 2u;
    CHECK(tripi_batch_create(st, &breq_conf, NULL, NULL, ebuf, sizeof(ebuf)) == TRIPI_ART_ERR_CONFLICT);

    /* Cross-tenant batch_get / batch_cancel denied */
    CHECK(tripi_batch_get(st, &bob, b1.batch_id, NULL, ebuf, sizeof(ebuf)) == TRIPI_ART_ERR_FORBIDDEN);
    CHECK(tripi_batch_cancel(st, &bob, b1.batch_id, NULL, ebuf, sizeof(ebuf)) == TRIPI_ART_ERR_FORBIDDEN);

    /* 3. Out-of-order completion + crash recovery with torn journal line!
     * Claim ticket 0 (req-0) AND ticket 1 (req-1) concurrently; complete req-1 FIRST,
     * fail req-0 with retryable error (attempt 1 -> re-queued), then crash! */
    TriPiBatchExecTicket t0, t1;
    bool has0 = false, has1 = false;
    CHECK(tripi_batch_claim_next_ticket(st, b1.batch_id, &mb1, &t0, &has0, ebuf, sizeof(ebuf)) == TRIPI_ART_OK && has0);
    CHECK(tripi_batch_claim_next_ticket(st, b1.batch_id, &mb1, &t1, &has1, ebuf, sizeof(ebuf)) == TRIPI_ART_OK && has1);
    CHECK(t0.line_index == 0u && t1.line_index == 1u);
    CHECK(t0.sched_priority == TRIPI_SCHED_PRIO_BATCH && t1.sched_priority == TRIPI_SCHED_PRIO_BATCH);

    BatchMockExec bm;
    memset(&bm, 0, sizeof(bm));
    TriPiBatchItemExecResult res1, res0;
    memset(&res1, 0, sizeof(res1));
    memset(&res0, 0, sizeof(res0));
    /* Complete line 1 BEFORE line 0 (out-of-order!) */
    res1.outcome = mock_batch_exec(&t1, &res1, &bm);
    CHECK(tripi_batch_complete_ticket(st, &t1, &res1, NULL, ebuf, sizeof(ebuf)) == TRIPI_ART_OK);
    res0.outcome = mock_batch_exec(&t0, &res0, &bm); /* retryable err attempt 1 */
    CHECK(tripi_batch_complete_ticket(st, &t0, &res0, NULL, ebuf, sizeof(ebuf)) == TRIPI_ART_OK);
    tripi_batch_ticket_free(&t0);
    tripi_batch_ticket_free(&t1);
    tripi_batch_item_result_free(&res0);
    tripi_batch_item_result_free(&res1);

    /* Simulate power-loss crash: close store and append a truncated torn line to .journal */
    tripi_artifact_store_close(st);
    char jpath[700];
    snprintf(jpath, sizeof(jpath), "%s/batches/%s.journal", dir, b1.batch_id);
    int jfd = open(jpath, O_WRONLY | O_APPEND);
    CHECK(jfd >= 0);
    const char *torn = "{\"line_index\":2,\"custom_id\":\"req-2\",\"truncated";
    CHECK(write(jfd, torn, strlen(torn)) == (ssize_t)strlen(torn));
    close(jfd);

    /* Reopen store after crash -> verify journal replay trimmed torn line & restored progress! */
    st = tripi_artifact_store_open(&cfg, NULL, ebuf, sizeof(ebuf));
    CHECK(st != NULL);
    TriPiArtifactStoreStats stats;
    tripi_artifact_store_get_stats(st, &stats);
    CHECK(stats.recovery.batches_recovered == 1u);
    CHECK(stats.recovery.journal_torn_lines_trimmed == 1u);

    /* Idempotency STILL holds after restart! */
    CHECK(tripi_batch_create(st, &breq, &b1_replay, &replayed, ebuf, sizeof(ebuf)) == TRIPI_ART_OK);
    CHECK(replayed && strcmp(b1.batch_id, b1_replay.batch_id) == 0);

    /* Run remaining batch items to completion */
    TriPiBatchInfo bfin;
    CHECK(tripi_batch_step(st, b1.batch_id, &mb1, 0u, mock_batch_exec, &bm, &bfin, ebuf, sizeof(ebuf))
          == TRIPI_ART_OK);
    CHECK(bfin.status == TRIPI_BATCH_STATUS_COMPLETED);
    CHECK(bfin.counts.total == 4u && bfin.counts.completed == 2u && bfin.counts.failed == 2u);
    /* Verify req-1 was NOT re-executed after restart (calls_per_line[1] == 1)! */
    CHECK(bm.calls_per_line[0] == 2); /* attempt 1 retryable + attempt 2 OK */
    CHECK(bm.calls_per_line[1] == 1); /* completed before crash, NEVER re-run */
    CHECK(bm.calls_per_line[2] == 1); /* fatal error, NOT retried */
    CHECK(bm.calls_per_line[3] == 3); /* 1 initial + 2 retries = 3 */
    CHECK(bfin.output_file_id[0] != '\0' && bfin.error_file_id[0] != '\0');

    /* Verify deterministic input ordering in output JSONL: req-0 BEFORE req-1! */
    uint8_t *out_bytes = NULL, *err_bytes = NULL;
    size_t out_len = 0u, err_len = 0u;
    CHECK(tripi_artifact_read_all(st, &alice, bfin.output_file_id, 0u, &out_bytes, &out_len, NULL, ebuf, sizeof(ebuf))
          == TRIPI_ART_OK);
    const char *p_r0 = strstr((const char *)out_bytes, "\"custom_id\":\"req-0\"");
    const char *p_r1 = strstr((const char *)out_bytes, "\"custom_id\":\"req-1\"");
    CHECK(p_r0 != NULL && p_r1 != NULL && p_r0 < p_r1);
    free(out_bytes);

    /* Verify deterministic input ordering in error JSONL: req-2 BEFORE req-3! */
    CHECK(tripi_artifact_read_all(st, &alice, bfin.error_file_id, 0u, &err_bytes, &err_len, NULL, ebuf, sizeof(ebuf))
          == TRIPI_ART_OK);
    const char *p_r2 = strstr((const char *)err_bytes, "\"custom_id\":\"req-2\"");
    const char *p_r3 = strstr((const char *)err_bytes, "\"custom_id\":\"req-3\"");
    CHECK(p_r2 != NULL && p_r3 != NULL && p_r2 < p_r3);
    free(err_bytes);

    /* 4. Model-Generation AND Weights-Digest Mismatch Refusal */
    breq.idempotency_key = "idem-mismatch-gen";
    TriPiBatchInfo bm_gen;
    CHECK(tripi_batch_create(st, &breq, &bm_gen, NULL, ebuf, sizeof(ebuf)) == TRIPI_ART_OK);

    TriPiBatchModelBinding mb_gen2 = mb1;
    mb_gen2.model_generation = 2u;
    int called_mismatch = 0;
    TriPiBatchInfo bm_after;
    CHECK(tripi_batch_step(st, bm_gen.batch_id, &mb_gen2, 0u, fail_if_called_exec,
                           &called_mismatch, &bm_after, ebuf, sizeof(ebuf))
          == TRIPI_ART_ERR_MODEL_MISMATCH);
    CHECK(called_mismatch == 0); /* NEVER executed against replacement generation! */
    CHECK(bm_after.status == TRIPI_BATCH_STATUS_FAILED);
    CHECK(strcmp(bm_after.failure_code, "model_binding_mismatch") == 0);

    breq.idempotency_key = "idem-mismatch-weights";
    TriPiBatchInfo bm_wt;
    CHECK(tripi_batch_create(st, &breq, &bm_wt, NULL, ebuf, sizeof(ebuf)) == TRIPI_ART_OK);
    TriPiBatchModelBinding mb_wt2 = mb1;
    memset(mb_wt2.weights_digest, 'b', 64u);
    CHECK(tripi_batch_step(st, bm_wt.batch_id, &mb_wt2, 0u, fail_if_called_exec,
                           &called_mismatch, &bm_after, ebuf, sizeof(ebuf))
          == TRIPI_ART_ERR_MODEL_MISMATCH);
    CHECK(called_mismatch == 0); /* NEVER executed against replacement weights! */
    CHECK(bm_after.status == TRIPI_BATCH_STATUS_FAILED);

    /* 5. Cancellation: run 1 item (line 0 succeeds on 2nd step or line 1), then cancel */
    breq.idempotency_key = "idem-cancel-test";
    TriPiBatchInfo bc;
    CHECK(tripi_batch_create(st, &breq, &bc, NULL, ebuf, sizeof(ebuf)) == TRIPI_ART_OK);
    /* Complete line 0 (takes 2 steps because attempt 1 retries) */
    CHECK(tripi_batch_step(st, bc.batch_id, &mb1, 2u, mock_batch_exec, &bm, &bc, ebuf, sizeof(ebuf))
          == TRIPI_ART_OK);
    CHECK(bc.counts.completed == 1u && bc.counts.pending == 3u);
    CHECK(tripi_batch_cancel(st, &alice, bc.batch_id, &bc, ebuf, sizeof(ebuf)) == TRIPI_ART_OK);
    CHECK(bc.status == TRIPI_BATCH_STATUS_CANCELLED);
    CHECK(bc.counts.completed == 1u && bc.counts.cancelled == 3u);
    CHECK(bc.output_file_id[0] != '\0');
    /* Cancelling terminal batch -> 409 Conflict */
    CHECK(tripi_batch_cancel(st, &alice, bc.batch_id, NULL, ebuf, sizeof(ebuf)) == TRIPI_ART_ERR_CONFLICT);

    /* Crash while CANCELLING (ticket in-flight) -> restart finalizes cleanly to CANCELLED */
    breq.idempotency_key = "idem-cancel-crash";
    TriPiBatchInfo bcc;
    CHECK(tripi_batch_create(st, &breq, &bcc, NULL, ebuf, sizeof(ebuf)) == TRIPI_ART_OK);
    TriPiBatchExecTicket inflight;
    bool has_inf = false;
    CHECK(tripi_batch_claim_next_ticket(st, bcc.batch_id, &mb1, &inflight, &has_inf, ebuf, sizeof(ebuf))
          == TRIPI_ART_OK && has_inf);
    CHECK(tripi_batch_cancel(st, &alice, bcc.batch_id, &bcc, ebuf, sizeof(ebuf)) == TRIPI_ART_OK);
    CHECK(bcc.status == TRIPI_BATCH_STATUS_CANCELLING);
    tripi_batch_ticket_free(&inflight);
    tripi_artifact_store_close(st);
    st = tripi_artifact_store_open(&cfg, NULL, ebuf, sizeof(ebuf));
    CHECK(st != NULL);
    CHECK(tripi_batch_get(st, &alice, bcc.batch_id, &bcc, ebuf, sizeof(ebuf)) == TRIPI_ART_OK);
    CHECK(bcc.status == TRIPI_BATCH_STATUS_CANCELLED);
    /* All non-terminal batches settled -> input file can now be deleted cleanly! */
    CHECK(tripi_artifact_delete(st, &alice, in_f.artifact_id, ebuf, sizeof(ebuf)) == TRIPI_ART_OK);

    /* Batch JSON formatter check */
    TriPiJsonBuf bjb;
    tripi_jb_init(&bjb, 512u);
    CHECK(tripi_batch_format_json(&bfin, &bjb) == 0);
    TriPiJson *bj = tripi_json_parse(bjb.buf, bjb.len);
    CHECK(bj != NULL && strcmp(tripi_json_get_str(bj, "object", ""), "batch") == 0);
    CHECK(tripi_json_get_i64(bj, "sched_priority", 0) == TRIPI_SCHED_PRIO_BATCH);
    tripi_json_free(bj);
    tripi_jb_free(&bjb);

    tripi_artifact_store_close(st);
    printf("  [PASS] test_d4_batches_full_lifecycle\n");
    return 0;
}

/* ============================================================================
 * D4 Tests: 8. Concurrent Multi-Thread TSan Stress
 * ============================================================================ */

typedef struct {
    TriPiArtifactStore *st;
    MockArtHooks       *mh;
    int                 tid;
    int                 errors;
} D4StressArg;

static void *d4_stress_worker(void *arg) {
    D4StressArg *a = (D4StressArg *)arg;
    char tname[32];
    snprintf(tname, sizeof(tname), "tenant-%d", a->tid % 2);
    TriPiAuthPrincipal p = make_tenant_principal(tname, TRIPI_AUTH_SCOPE_INFERENCE);
    char ebuf[128];

    for (int i = 0; i < 12; i++) {
        char payload[256];
        int plen = snprintf(payload, sizeof(payload), "worker-%d-iter-%d-data", a->tid, i);
        TriPiArtifactUploadReq ureq;
        memset(&ureq, 0, sizeof(ureq));
        ureq.principal = &p;
        ureq.purpose = TRIPI_ARTIFACT_PURPOSE_USER_DATA;
        ureq.filename = "stress.txt";
        ureq.content_type = "text/plain";
        ureq.ttl_sec_override = 10.0;

        TriPiArtifactInfo info;
        if (tripi_artifact_put_bytes(a->st, &ureq, payload, (size_t)plen, &info, ebuf, sizeof(ebuf)) != TRIPI_ART_OK) {
            a->errors++;
            continue;
        }
        TriPiArtifactReader *rdr = NULL;
        if (tripi_artifact_open_download(a->st, &p, info.artifact_id, &rdr, ebuf, sizeof(ebuf)) == TRIPI_ART_OK) {
            if (i % 3 == 0) {
                mock_art_advance(a->mh, 15.0);
                (void)tripi_artifact_sweep_expired(a->st, NULL);
            }
            char buf[256];
            size_t got = 0u;
            TriPiArtError rerr = TRIPI_ART_OK;
            for (;;) {
                ssize_t r = tripi_artifact_reader_read(rdr, buf + got, sizeof(buf) - got, &rerr, ebuf, sizeof(ebuf));
                if (r < 0) { a->errors++; break; }
                if (r == 0) break;
                got += (size_t)r;
            }
            if (got != (size_t)plen || memcmp(buf, payload, got) != 0) a->errors++;
            tripi_artifact_reader_close(rdr);
        }
        TriPiArtifactInfo lst[8];
        size_t lcnt = 0u;
        (void)tripi_artifact_list(a->st, &p, TRIPI_ARTIFACT_PURPOSE_NONE, NULL, 8u,
                                  lst, 8u, &lcnt, NULL, ebuf, sizeof(ebuf));
        (void)tripi_artifact_delete(a->st, &p, info.artifact_id, ebuf, sizeof(ebuf));
    }
    return NULL;
}

typedef struct {
    TriPiArtifactStore    *st;
    const char            *batch_id;
    TriPiBatchModelBinding mb;
    int                    errors;
} BatchWorkerArg;

static void *d4_batch_worker(void *arg) {
    BatchWorkerArg *a = (BatchWorkerArg *)arg;
    char ebuf[128];
    for (;;) {
        TriPiBatchExecTicket t;
        bool has = false;
        if (tripi_batch_claim_next_ticket(a->st, a->batch_id, &a->mb, &t, &has, ebuf, sizeof(ebuf)) != TRIPI_ART_OK) {
            a->errors++;
            break;
        }
        if (!has) break;
        TriPiBatchItemExecResult res;
        memset(&res, 0, sizeof(res));
        res.outcome = TRIPI_BATCH_EXEC_OK;
        res.http_status = 200;
        char rjson[64];
        int rn = snprintf(rjson, sizeof(rjson), "{\"idx\":%u}", t.line_index);
        res.response_json = (char *)malloc((size_t)rn + 1u);
        memcpy(res.response_json, rjson, (size_t)rn + 1u);
        res.response_json_len = (size_t)rn;
        if (tripi_batch_complete_ticket(a->st, &t, &res, NULL, ebuf, sizeof(ebuf)) != TRIPI_ART_OK) {
            a->errors++;
        }
        tripi_batch_ticket_free(&t);
        tripi_batch_item_result_free(&res);
    }
    return NULL;
}

static int test_d4_concurrent_tsan(const char *root) {
    char dir[512], ebuf[256];
    snprintf(dir, sizeof(dir), "%s/artifacts_d4_tsan", root);

    MockArtHooks mh;
    mock_art_init(&mh);

    TriPiArtifactStoreConfig cfg;
    tripi_artifact_store_config_default(&cfg, dir);
    cfg.sync_on_commit = false; /* faster under TSan while exercising full locking & I/O */
    cfg.hooks.mono_clock_fn = mock_art_mono;
    cfg.hooks.wall_clock_fn = mock_art_wall;
    cfg.hooks.ctx = &mh;

    TriPiArtifactStore *st = tripi_artifact_store_open(&cfg, NULL, ebuf, sizeof(ebuf));
    CHECK(st != NULL);

    pthread_t th[6];
    D4StressArg args[6];
    for (int i = 0; i < 6; i++) {
        args[i].st = st;
        args[i].mh = &mh;
        args[i].tid = i;
        args[i].errors = 0;
        CHECK(pthread_create(&th[i], NULL, d4_stress_worker, &args[i]) == 0);
    }
    for (int i = 0; i < 6; i++) {
        pthread_join(th[i], NULL);
        CHECK(args[i].errors == 0);
    }

    /* Concurrent 4-thread batch claim/complete stress verifying deterministic order under TSan */
    TriPiAuthPrincipal alice = make_tenant_principal("batch-tsan", TRIPI_AUTH_SCOPE_INFERENCE);
    TriPiJsonBuf in_jb;
    tripi_jb_init(&in_jb, 2048u);
    for (int i = 0; i < 20; i++) {
        tripi_jb_printf(&in_jb,
                        "{\"custom_id\":\"item-%02d\",\"method\":\"POST\",\"url\":\"/v1/chat/completions\",\"body\":{\"i\":%d}}\n",
                        i, i);
    }
    TriPiArtifactUploadReq ureq;
    memset(&ureq, 0, sizeof(ureq));
    ureq.principal = &alice;
    ureq.purpose = TRIPI_ARTIFACT_PURPOSE_BATCH;
    ureq.filename = "tsan_20.jsonl";
    ureq.content_type = "application/jsonl";
    TriPiArtifactInfo in_f;
    CHECK(tripi_artifact_put_bytes(st, &ureq, in_jb.buf, in_jb.len, &in_f, ebuf, sizeof(ebuf)) == TRIPI_ART_OK);
    tripi_jb_free(&in_jb);

    TriPiBatchModelBinding mb;
    memset(&mb, 0, sizeof(mb));
    snprintf(mb.model_id, sizeof(mb.model_id), "gemma4-e2b");
    mb.model_generation = 7u;
    memset(mb.weights_digest, 'c', 64u);

    TriPiBatchCreateReq breq;
    memset(&breq, 0, sizeof(breq));
    breq.principal = &alice;
    breq.input_file_id = in_f.artifact_id;
    breq.endpoint = "/v1/chat/completions";
    breq.completion_window = "24h";
    breq.model_binding = mb;

    TriPiBatchInfo bi;
    CHECK(tripi_batch_create(st, &breq, &bi, NULL, ebuf, sizeof(ebuf)) == TRIPI_ART_OK);

    pthread_t bth[4];
    BatchWorkerArg bargs[4];
    for (int i = 0; i < 4; i++) {
        bargs[i].st = st;
        bargs[i].batch_id = bi.batch_id;
        bargs[i].mb = mb;
        bargs[i].errors = 0;
        CHECK(pthread_create(&bth[i], NULL, d4_batch_worker, &bargs[i]) == 0);
    }
    for (int i = 0; i < 4; i++) {
        pthread_join(bth[i], NULL);
        CHECK(bargs[i].errors == 0);
    }

    CHECK(tripi_batch_get(st, &alice, bi.batch_id, &bi, ebuf, sizeof(ebuf)) == TRIPI_ART_OK);
    CHECK(bi.status == TRIPI_BATCH_STATUS_COMPLETED && bi.counts.completed == 20u);
    uint8_t *ob = NULL;
    size_t olen = 0u;
    CHECK(tripi_artifact_read_all(st, &alice, bi.output_file_id, 0u, &ob, &olen, NULL, ebuf, sizeof(ebuf))
          == TRIPI_ART_OK);
    const char *prev_pos = (const char *)ob;
    for (int i = 0; i < 20; i++) {
        char needle[32];
        snprintf(needle, sizeof(needle), "\"custom_id\":\"item-%02d\"", i);
        const char *found = strstr(prev_pos, needle);
        CHECK(found != NULL);
        prev_pos = found + strlen(needle);
    }
    free(ob);

    tripi_artifact_store_close(st);
    mock_art_destroy(&mh);
    printf("  [PASS] test_d4_concurrent_tsan\n");
    return 0;
}

/* ============================================================================
 * D6 Tests: Mock Resolver & Transport Harness (100% Offline, Deterministic)
 * ============================================================================ */

typedef struct {
    const char *host;
    int         family;
    const char *ip1;
    const char *ip2; /* optional second DNS record */
    int         family2;
} MockDnsEntry;

typedef struct {
    const char    *url_match;
    int            http_status;
    const char    *location;
    const char    *content_type;
    bool           has_content_length;
    uint64_t       content_length;
    const uint8_t *body;
    size_t         body_len;
    size_t         chunk_step;          /* if >0, feed body in slices */
    double         advance_clock_per_chunk;
    bool           wait_for_cancel_in_stream;
} MockHttpRoute;

typedef struct {
    pthread_mutex_t     mu;
    double              now_mono;
    const MockDnsEntry *dns;
    size_t              n_dns;
    const MockHttpRoute *routes;
    size_t              n_routes;
    int                 hops_observed;
    bool                saw_forbidden_header;
    bool                saw_accept_lang;
    TriPiMediaCancelToken *auto_cancel_tok;
    int                 cancel_on_chunk_idx;
} MockNetCtx;

static void mock_net_init(MockNetCtx *m) {
    memset(m, 0, sizeof(*m));
    pthread_mutex_init(&m->mu, NULL);
    m->now_mono = 5000.0;
    m->cancel_on_chunk_idx = -1;
}

static void mock_net_destroy(MockNetCtx *m) {
    pthread_mutex_destroy(&m->mu);
}

static double mock_net_clock(void *ctx) {
    MockNetCtx *m = (MockNetCtx *)ctx;
    pthread_mutex_lock(&m->mu);
    double v = m->now_mono;
    pthread_mutex_unlock(&m->mu);
    return v;
}

static int mock_net_resolve(const char *host, uint16_t port,
                            TriPiMediaResolvedAddr *out_addrs,
                            size_t max_addrs, size_t *out_count, void *ctx) {
    (void)port;
    MockNetCtx *m = (MockNetCtx *)ctx;
    *out_count = 0u;
    for (size_t i = 0u; i < m->n_dns; i++) {
        if (strcmp(m->dns[i].host, host) == 0) {
            if (max_addrs >= 1u) {
                out_addrs[0].family = m->dns[i].family;
                snprintf(out_addrs[0].ip_str, sizeof(out_addrs[0].ip_str), "%s", m->dns[i].ip1);
                *out_count = 1u;
            }
            if (m->dns[i].ip2 && max_addrs >= 2u) {
                out_addrs[1].family = m->dns[i].family2;
                snprintf(out_addrs[1].ip_str, sizeof(out_addrs[1].ip_str), "%s", m->dns[i].ip2);
                *out_count = 2u;
            }
            return 0;
        }
    }
    return -1;
}

static TriPiMediaFetchError mock_net_transport(const TriPiMediaHopRequest *hop_req,
                                               TriPiMediaHopResponse *out_resp,
                                               TriPiMediaBodySinkFn sink_fn,
                                               void *sink_ctx,
                                               char *err_buf, size_t err_cap,
                                               void *ctx) {
    (void)err_buf; (void)err_cap;
    MockNetCtx *m = (MockNetCtx *)ctx;

    /* Audit outbound headers on EVERY hop for ZERO leaked credentials! */
    pthread_mutex_lock(&m->mu);
    m->hops_observed++;
    for (size_t i = 0u; i < hop_req->n_headers; i++) {
        const char *hn = hop_req->headers[i].name;
        if (strcasecmp(hn, "Authorization") == 0 ||
            strcasecmp(hn, "X-API-Key") == 0 ||
            strcasecmp(hn, "Cookie") == 0 ||
            strcasecmp(hn, "Proxy-Authorization") == 0 ||
            strcasecmp(hn, "X-Tenant-Id") == 0 ||
            strcasecmp(hn, "X-TriPi-Tenant") == 0) {
            m->saw_forbidden_header = true;
        }
        if (strcasecmp(hn, "Accept-Language") == 0) {
            m->saw_accept_lang = true;
        }
    }
    pthread_mutex_unlock(&m->mu);

    for (size_t i = 0u; i < m->n_routes; i++) {
        const MockHttpRoute *rt = &m->routes[i];
        if (strcmp(rt->url_match, hop_req->url) == 0) {
            out_resp->http_status = rt->http_status;
            if (rt->location) {
                snprintf(out_resp->location, sizeof(out_resp->location), "%s", rt->location);
            }
            if (rt->content_type) {
                snprintf(out_resp->content_type, sizeof(out_resp->content_type), "%s", rt->content_type);
            }
            out_resp->has_content_length = rt->has_content_length;
            out_resp->content_length = rt->content_length;

            if (rt->http_status == 200 && rt->body && rt->body_len > 0u) {
                size_t step = rt->chunk_step ? rt->chunk_step : rt->body_len;
                size_t off = 0u;
                int cidx = 0;
                while (off < rt->body_len) {
                    if (rt->advance_clock_per_chunk > 0.0) {
                        pthread_mutex_lock(&m->mu);
                        m->now_mono += rt->advance_clock_per_chunk;
                        pthread_mutex_unlock(&m->mu);
                    }
                    if (m->auto_cancel_tok && m->cancel_on_chunk_idx == cidx) {
                        tripi_media_cancel_signal(m->auto_cancel_tok);
                    }
                    if (rt->wait_for_cancel_in_stream) {
                        while (!tripi_media_cancel_is_set(hop_req->cancel_token)) {
                            usleep(500);
                        }
                    }
                    size_t n = (rt->body_len - off < step) ? (rt->body_len - off) : step;
                    TriPiMediaFetchError serr = sink_fn(rt->body + off, n, sink_ctx);
                    if (serr != TRIPI_MFETCH_OK) return serr;
                    off += n;
                    cidx++;
                }
            }
            return TRIPI_MFETCH_OK;
        }
    }
    out_resp->http_status = 404;
    return TRIPI_MFETCH_OK;
}

/* ============================================================================
 * D6 Tests: 9. Default-OFF, Config Validation & Exhaustive SSRF IP Ranges
 * ============================================================================ */

static int test_d6_default_off_and_ssrf_ips(void) {
    char ebuf[256];

    /* 1. Default config is strictly OFF */
    TriPiMediaFetchConfig def_cfg;
    tripi_media_fetch_config_default(&def_cfg);
    CHECK(!def_cfg.enabled);
    CHECK(!def_cfg.allow_insecure_http_for_test);
    CHECK(!def_cfg.allow_network_local_paths);

    TriPiMediaFetcher *f_off = tripi_media_fetcher_create(&def_cfg, NULL, ebuf, sizeof(ebuf));
    CHECK(f_off != NULL && !tripi_media_fetcher_is_enabled(f_off));

    TriPiMediaFetchRequest req;
    memset(&req, 0, sizeof(req));
    req.url = "https://cdn.example.com/a.png";
    req.client_source = TRIPI_MEDIA_CLIENT_NETWORK_HTTP;
    TriPiMediaFetchResult res;
    CHECK(tripi_media_fetch(f_off, &req, &res, ebuf, sizeof(ebuf)) == TRIPI_MFETCH_ERR_DISABLED);
    tripi_media_fetcher_destroy(f_off);

    /* 2. Config validation rejects wildcard-all & insecure origin without test flag */
    TriPiMediaFetchConfig bad_cfg;
    tripi_media_fetch_config_default(&bad_cfg);
    bad_cfg.enabled = true;
    bad_cfg.allowed_origins[0] = "*";
    bad_cfg.n_allowed_origins = 1u;
    CHECK(tripi_media_fetch_config_validate(&bad_cfg, ebuf, sizeof(ebuf)) == TRIPI_MFETCH_ERR_INVALID_CONFIG);

    bad_cfg.allowed_origins[0] = "*.com";
    CHECK(tripi_media_fetch_config_validate(&bad_cfg, ebuf, sizeof(ebuf)) == TRIPI_MFETCH_ERR_INVALID_CONFIG);

    bad_cfg.allowed_origins[0] = "http://cdn.example.com";
    CHECK(tripi_media_fetch_config_validate(&bad_cfg, ebuf, sizeof(ebuf)) == TRIPI_MFETCH_ERR_INVALID_CONFIG);

    /* 3. Exhaustive IPv4 & IPv6 & IPv4-mapped SSRF IP range check */
    static const char *const kBlockedIps[] = {
        /* IPv4 loopback, RFC1918, metadata, CGNAT, unspecified, multicast, reserved, test-net */
        "127.0.0.1", "127.255.255.254",
        "10.0.0.1", "10.255.255.254",
        "172.16.0.1", "172.31.255.254",
        "192.168.0.1", "192.168.255.254",
        "169.254.169.254", "169.254.0.1",
        "100.64.0.1", "100.127.255.254",
        "0.0.0.0", "0.1.2.3",
        "192.0.0.1", "192.0.2.1", "192.88.99.1",
        "198.18.0.1", "198.51.100.1", "203.0.113.1",
        "224.0.0.1", "239.255.255.255", "240.0.0.1", "255.255.255.255",
        /* IPv6 loopback, unspecified, link-local, ULA, multicast, site-local, doc, tunnels, zone */
        "::", "::1",
        "fe80::1", "febf::ffff",
        "fc00::1", "fd12:3456:789a::1",
        "fec0::1",
        "ff02::1", "ff0e::1",
        "100::1",
        "2001:db8::1",
        "2001::1",
        "2002:7f00:1::1",
        "64:ff9b::127.0.0.1",
        "fe80::1%eth0",
        "::127.0.0.1",
        /* IPv4-mapped IPv6 (dotted & hex forms!) */
        "::ffff:127.0.0.1", "::ffff:7f00:1",
        "::ffff:169.254.169.254", "::ffff:a9fe:a9fe",
        "::ffff:10.0.0.1", "::ffff:172.16.0.1",
        "::ffff:192.168.1.1", "::ffff:100.64.0.1",
        "::ffff:0.0.0.0", "0:0:0:0:0:ffff:127.0.0.1",
        "::ffff:0:127.0.0.1",
    };
    for (size_t i = 0u; i < sizeof(kBlockedIps) / sizeof(kBlockedIps[0]); i++) {
        char reason[128] = {0};
        if (tripi_media_fetch_ip_is_public(kBlockedIps[i], reason, sizeof(reason))) {
            fprintf(stderr, "FAIL: non-public IP was NOT blocked: %s\n", kBlockedIps[i]);
            return 1;
        }
    }

    /* Valid public IPv4 & Global Unicast IPv6 MUST be accepted */
    static const char *const kPublicIps[] = {
        "93.184.216.34", "1.1.1.1", "8.8.8.8", "172.15.255.254", "172.32.0.1",
        "100.63.255.254", "100.128.0.1",
        "2606:2800:220:1:248:1893:25c8:1946", "2001:4860:4860::8888",
    };
    for (size_t i = 0u; i < sizeof(kPublicIps) / sizeof(kPublicIps[0]); i++) {
        char reason[128] = {0};
        CHECK(tripi_media_fetch_ip_is_public(kPublicIps[i], reason, sizeof(reason)));
    }

    printf("  [PASS] test_d6_default_off_and_ssrf_ips\n");
    return 0;
}

/* ============================================================================
 * D6 Tests: 10. Redirect SSRF, Origin/Scheme/Port, Credentials & Hop Cap
 * ============================================================================ */

static int test_d6_redirects_ssrf_and_credentials(void) {
    char ebuf[256];
    uint8_t png[64];
    size_t png_len = build_test_png(png, 64u, 32u);

    const MockDnsEntry dns[] = {
        { "cdn.example.com",          AF_INET,  "93.184.216.34", NULL, 0 },
        { "img.cdn.example.com",      AF_INET6, "2606:2800:220:1:248:1893:25c8:1946", NULL, 0 },
        { "rebind.cdn.example.com",   AF_INET,  "93.184.216.34", "10.0.0.5", AF_INET }, /* dual-A SSRF! */
        { "meta.cdn.example.com",     AF_INET,  "169.254.169.254", NULL, 0 },
        { "mapped.cdn.example.com",   AF_INET6, "::ffff:169.254.169.254", NULL, 0 },
        { "evil.example.com",         AF_INET,  "93.184.216.34", NULL, 0 },
    };

    const MockHttpRoute routes[] = {
        /* 2-hop valid redirect chain to IPv6 public host */
        { "https://cdn.example.com/start.png", 302, "/mid.png", NULL, false, 0, NULL, 0, 0, 0.0, false },
        { "https://cdn.example.com/mid.png",   307, "https://img.cdn.example.com/final.png", NULL, false, 0, NULL, 0, 0, 0.0, false },
        { "https://img.cdn.example.com/final.png", 200, NULL, "image/png", true, png_len, png, png_len, 0, 0.0, false },

        /* Query-only relative redirects (RFC 3986 §5.2.2) preserve full path_only (S3-F7) */
        { "https://cdn.example.com/assets/img/photo.png", 302, "?v=2&sig=abc", NULL, false, 0, NULL, 0, 0, 0.0, false },
        { "https://cdn.example.com/assets/img/photo.png?v=2&sig=abc", 307, "?v=3&ref=https://other.example/cb", NULL, false, 0, NULL, 0, 0, 0.0, false },
        { "https://cdn.example.com/assets/img/photo.png?v=3&ref=https://other.example/cb", 200, NULL, "image/png", true, png_len, png, png_len, 0, 0.0, false },

        /* Sibling relative-path redirect still resolves against parent directory */
        { "https://cdn.example.com/assets/img/from.png?old=1", 302, "thumb.png", NULL, false, 0, NULL, 0, 0, 0.0, false },
        { "https://cdn.example.com/assets/img/thumb.png", 200, NULL, "image/png", true, png_len, png, png_len, 0, 0.0, false },

        /* Redirect to private/metadata/IPv4-mapped IP */
        { "https://cdn.example.com/redir-meta",   302, "https://meta.cdn.example.com/latest", NULL, false, 0, NULL, 0, 0, 0.0, false },
        { "https://cdn.example.com/redir-lit",    301, "https://127.0.0.1/secret.png", NULL, false, 0, NULL, 0, 0, 0.0, false },
        { "https://cdn.example.com/redir-mapped", 302, "https://mapped.cdn.example.com/x", NULL, false, 0, NULL, 0, 0, 0.0, false },

        /* Redirect to disallowed origin & HTTP downgrade */
        { "https://cdn.example.com/redir-evil",   302, "https://evil.example.com/x.png", NULL, false, 0, NULL, 0, 0, 0.0, false },
        { "https://cdn.example.com/redir-http",   302, "http://cdn.example.com/x.png", NULL, false, 0, NULL, 0, 0, 0.0, false },

        /* Redirect loop exceeding max_redirects=3 */
        { "https://cdn.example.com/loop0", 302, "/loop1", NULL, false, 0, NULL, 0, 0, 0.0, false },
        { "https://cdn.example.com/loop1", 302, "/loop2", NULL, false, 0, NULL, 0, 0, 0.0, false },
        { "https://cdn.example.com/loop2", 302, "/loop3", NULL, false, 0, NULL, 0, 0, 0.0, false },
        { "https://cdn.example.com/loop3", 302, "/loop4", NULL, false, 0, NULL, 0, 0, 0.0, false },
        { "https://cdn.example.com/loop4", 200, NULL, "image/png", true, png_len, png, png_len, 0, 0.0, false },
    };

    MockNetCtx net;
    mock_net_init(&net);
    net.dns = dns;
    net.n_dns = sizeof(dns) / sizeof(dns[0]);
    net.routes = routes;
    net.n_routes = sizeof(routes) / sizeof(routes[0]);

    TriPiMediaFetchConfig cfg;
    tripi_media_fetch_config_default(&cfg);
    cfg.enabled = true;
    cfg.allowed_origins[0] = "https://cdn.example.com";
    cfg.allowed_origins[1] = "https://*.cdn.example.com";
    cfg.n_allowed_origins = 2u;
    cfg.max_redirects = 3u;
    cfg.hooks.mono_clock_fn = mock_net_clock;
    cfg.hooks.resolve_fn = mock_net_resolve;
    cfg.hooks.transport_fn = mock_net_transport;
    cfg.hooks.ctx = &net;

    TriPiMediaFetcher *f = tripi_media_fetcher_create(&cfg, NULL, ebuf, sizeof(ebuf));
    CHECK(f != NULL);

    /* Attach sensitive client headers to prove ZERO credential leakage across hops! */
    const TriPiMediaHeader caller_hdrs[] = {
        { "Authorization",       "Bearer super-secret-client-token" },
        { "X-API-Key",           "sk-client-api-key" },
        { "Cookie",              "session=sensitive" },
        { "Proxy-Authorization", "Basic dXNlcjpwYXNz" },
        { "X-Tenant-Id",         "tenant-alpha" },
        { "Accept-Language",     "en-US" },
    };

    TriPiMediaFetchRequest req;
    memset(&req, 0, sizeof(req));
    req.client_source = TRIPI_MEDIA_CLIENT_NETWORK_HTTP;
    req.caller_headers = caller_hdrs;
    req.n_caller_headers = sizeof(caller_hdrs) / sizeof(caller_hdrs[0]);

    /* 1. Valid 2-hop redirect chain -> PNG passes with ZERO leaked creds */
    req.url = "https://cdn.example.com/start.png";
    TriPiMediaFetchResult res;
    CHECK(tripi_media_fetch(f, &req, &res, ebuf, sizeof(ebuf)) == TRIPI_MFETCH_OK);
    CHECK(res.hops_followed == 2u);
    CHECK(res.len == png_len && memcmp(res.bytes, png, png_len) == 0);
    CHECK(res.meta.width == 64u && res.meta.height == 32u);
    CHECK(strcmp(res.meta.mime, "image/png") == 0);
    CHECK(strcmp(res.final_ip, "2606:2800:220:1:248:1893:25c8:1946") == 0);
    CHECK(!net.saw_forbidden_header && net.saw_accept_lang && net.hops_observed == 3);
    tripi_media_fetch_result_free(&res);

    /* 1b. Query-only relative redirects preserve full path_only (never stripped to parent dir) */
    req.url = "https://cdn.example.com/assets/img/photo.png";
    CHECK(tripi_media_fetch(f, &req, &res, ebuf, sizeof(ebuf)) == TRIPI_MFETCH_OK);
    CHECK(res.hops_followed == 2u);
    CHECK(strcmp(res.final_url, "https://cdn.example.com/assets/img/photo.png?v=3&ref=https://other.example/cb") == 0);
    CHECK(res.len == png_len && memcmp(res.bytes, png, png_len) == 0);
    tripi_media_fetch_result_free(&res);

    /* 1c. Normal relative-path redirect still resolves against parent directory */
    req.url = "https://cdn.example.com/assets/img/from.png?old=1";
    CHECK(tripi_media_fetch(f, &req, &res, ebuf, sizeof(ebuf)) == TRIPI_MFETCH_OK);
    CHECK(res.hops_followed == 1u);
    CHECK(strcmp(res.final_url, "https://cdn.example.com/assets/img/thumb.png") == 0);
    CHECK(res.len == png_len && memcmp(res.bytes, png, png_len) == 0);
    tripi_media_fetch_result_free(&res);

    /* 2. Blocked schemes, ports, userinfo, origins, obfuscated IPv4, dual-A DNS */
    req.url = "http://cdn.example.com/start.png";
    CHECK(tripi_media_fetch(f, &req, &res, ebuf, sizeof(ebuf)) == TRIPI_MFETCH_ERR_SCHEME_DENIED);
    req.url = "ftp://cdn.example.com/start.png";
    CHECK(tripi_media_fetch(f, &req, &res, ebuf, sizeof(ebuf)) == TRIPI_MFETCH_ERR_SCHEME_DENIED);
    req.url = "https://cdn.example.com:8443/start.png";
    CHECK(tripi_media_fetch(f, &req, &res, ebuf, sizeof(ebuf)) == TRIPI_MFETCH_ERR_PORT_DENIED);
    req.url = "https://user:pass@cdn.example.com/start.png";
    CHECK(tripi_media_fetch(f, &req, &res, ebuf, sizeof(ebuf)) == TRIPI_MFETCH_ERR_INVALID_URL);
    req.url = "https://evil.example.com/x.png";
    CHECK(tripi_media_fetch(f, &req, &res, ebuf, sizeof(ebuf)) == TRIPI_MFETCH_ERR_ORIGIN_DENIED);
    req.url = "https://evilcdn.example.com/x.png";
    CHECK(tripi_media_fetch(f, &req, &res, ebuf, sizeof(ebuf)) == TRIPI_MFETCH_ERR_ORIGIN_DENIED);
    req.url = "https://2130706433/x.png";
    CHECK(tripi_media_fetch(f, &req, &res, ebuf, sizeof(ebuf)) == TRIPI_MFETCH_ERR_SSRF_BLOCKED);
    req.url = "https://0177.0.0.1/x.png";
    CHECK(tripi_media_fetch(f, &req, &res, ebuf, sizeof(ebuf)) == TRIPI_MFETCH_ERR_SSRF_BLOCKED);
    req.url = "https://localhost/x.png";
    CHECK(tripi_media_fetch(f, &req, &res, ebuf, sizeof(ebuf)) == TRIPI_MFETCH_ERR_SSRF_BLOCKED);
    req.url = "https://[::1]/x.png";
    CHECK(tripi_media_fetch(f, &req, &res, ebuf, sizeof(ebuf)) == TRIPI_MFETCH_ERR_SSRF_BLOCKED);
    req.url = "https://[::ffff:169.254.169.254]/latest";
    CHECK(tripi_media_fetch(f, &req, &res, ebuf, sizeof(ebuf)) == TRIPI_MFETCH_ERR_SSRF_BLOCKED);
    req.url = "https://rebind.cdn.example.com/x.png"; /* dual-A: public + 10.0.0.5 -> blocked! */
    CHECK(tripi_media_fetch(f, &req, &res, ebuf, sizeof(ebuf)) == TRIPI_MFETCH_ERR_SSRF_BLOCKED);

    /* 3. Redirect-to-private-IP, redirect-to-metadata, redirect-to-IPv4-mapped,
     *    redirect-to-disallowed-origin, redirect-to-http, redirect-cap */
    req.url = "https://cdn.example.com/redir-meta";
    CHECK(tripi_media_fetch(f, &req, &res, ebuf, sizeof(ebuf)) == TRIPI_MFETCH_ERR_SSRF_BLOCKED);
    req.url = "https://cdn.example.com/redir-lit";
    CHECK(tripi_media_fetch(f, &req, &res, ebuf, sizeof(ebuf)) == TRIPI_MFETCH_ERR_SSRF_BLOCKED);
    req.url = "https://cdn.example.com/redir-mapped";
    CHECK(tripi_media_fetch(f, &req, &res, ebuf, sizeof(ebuf)) == TRIPI_MFETCH_ERR_SSRF_BLOCKED);
    req.url = "https://cdn.example.com/redir-evil";
    CHECK(tripi_media_fetch(f, &req, &res, ebuf, sizeof(ebuf)) == TRIPI_MFETCH_ERR_ORIGIN_DENIED);
    req.url = "https://cdn.example.com/redir-http";
    CHECK(tripi_media_fetch(f, &req, &res, ebuf, sizeof(ebuf)) == TRIPI_MFETCH_ERR_SCHEME_DENIED);
    req.url = "https://cdn.example.com/loop0";
    CHECK(tripi_media_fetch(f, &req, &res, ebuf, sizeof(ebuf)) == TRIPI_MFETCH_ERR_TOO_MANY_REDIRECTS);
    CHECK(!net.saw_forbidden_header);

    /* 4. Built-in transport without TLS ops fails closed on https:// (no plaintext downgrade) */
    TriPiMediaFetchConfig tls_cfg = cfg;
    tls_cfg.hooks.transport_fn = NULL; /* use built-in pinned-IP transport */
    TriPiMediaFetcher *f_notls = tripi_media_fetcher_create(&tls_cfg, NULL, ebuf, sizeof(ebuf));
    CHECK(f_notls != NULL);
    req.url = "https://cdn.example.com/start.png";
    CHECK(tripi_media_fetch(f_notls, &req, &res, ebuf, sizeof(ebuf)) == TRIPI_MFETCH_ERR_TLS_REQUIRED);
    tripi_media_fetcher_destroy(f_notls);

    tripi_media_fetcher_destroy(f);
    mock_net_destroy(&net);
    printf("  [PASS] test_d6_redirects_ssrf_and_credentials\n");
    return 0;
}

/* ============================================================================
 * D6 Tests: 11. Local-Path Guard for Network HTTP Clients vs Local CLI
 * ============================================================================ */

static int test_d6_local_path_guard(const char *root) {
    char allowed_dir[512], sibling_dir[512], ok_file[640], evil_file[640], ebuf[256];
    snprintf(allowed_dir, sizeof(allowed_dir), "%s/local_ok", root);
    snprintf(sibling_dir, sizeof(sibling_dir), "%s/local_ok_evil", root);
    mkdir(allowed_dir, 0700);
    mkdir(sibling_dir, 0700);
    snprintf(ok_file, sizeof(ok_file), "%s/pic.png", allowed_dir);
    snprintf(evil_file, sizeof(evil_file), "%s/pic.png", sibling_dir);
    int fd = open(ok_file, O_WRONLY | O_CREAT | O_TRUNC, 0600); CHECK(fd >= 0); close(fd);
    fd = open(evil_file, O_WRONLY | O_CREAT | O_TRUNC, 0600); CHECK(fd >= 0); close(fd);

    /* Default fetcher: blocks ALL local paths & file:// for network HTTP clients */
    TriPiMediaFetchConfig cfg;
    tripi_media_fetch_config_default(&cfg);
    TriPiMediaFetcher *f_def = tripi_media_fetcher_create(&cfg, NULL, ebuf, sizeof(ebuf));
    CHECK(f_def != NULL);

    char canon[PATH_MAX];
    CHECK(tripi_media_fetch_guard_local_path(f_def, "/etc/passwd", TRIPI_MEDIA_CLIENT_NETWORK_HTTP,
                                             canon, sizeof(canon), ebuf, sizeof(ebuf))
          == TRIPI_MFETCH_ERR_LOCAL_PATH_DENIED);
    CHECK(tripi_media_fetch_guard_local_path(f_def, "file:///etc/passwd", TRIPI_MEDIA_CLIENT_NETWORK_HTTP,
                                             canon, sizeof(canon), ebuf, sizeof(ebuf))
          == TRIPI_MFETCH_ERR_LOCAL_PATH_DENIED);
    CHECK(tripi_media_fetch_guard_local_path(f_def, "./relative.png", TRIPI_MEDIA_CLIENT_NETWORK_HTTP,
                                             canon, sizeof(canon), ebuf, sizeof(ebuf))
          == TRIPI_MFETCH_ERR_LOCAL_PATH_DENIED);

    /* Remote fetcher also directly rejects file:// and local paths */
    TriPiMediaFetchRequest req;
    memset(&req, 0, sizeof(req));
    req.url = "file:///etc/passwd";
    req.client_source = TRIPI_MEDIA_CLIENT_NETWORK_HTTP;
    TriPiMediaFetchResult res;
    CHECK(tripi_media_fetch(f_def, &req, &res, ebuf, sizeof(ebuf)) == TRIPI_MFETCH_ERR_LOCAL_PATH_DENIED);
    req.url = ok_file;
    CHECK(tripi_media_fetch(f_def, &req, &res, ebuf, sizeof(ebuf)) == TRIPI_MFETCH_ERR_LOCAL_PATH_DENIED);

    /* Local CLI client is allowed */
    CHECK(tripi_media_fetch_guard_local_path(f_def, ok_file, TRIPI_MEDIA_CLIENT_LOCAL_CLI,
                                             canon, sizeof(canon), ebuf, sizeof(ebuf))
          == TRIPI_MFETCH_OK);
    tripi_media_fetcher_destroy(f_def);

    /* Separately authorized local root: enforces exact canonical containment */
    cfg.allow_network_local_paths = true;
    cfg.allowed_local_roots[0] = allowed_dir;
    cfg.n_allowed_local_roots = 1u;
    TriPiMediaFetcher *f_loc = tripi_media_fetcher_create(&cfg, NULL, ebuf, sizeof(ebuf));
    CHECK(f_loc != NULL);

    char file_uri[700], trav_uri[700];
    snprintf(file_uri, sizeof(file_uri), "file://%s", ok_file);
    snprintf(trav_uri, sizeof(trav_uri), "%s/../local_ok_evil/pic.png", allowed_dir);

    CHECK(tripi_media_fetch_guard_local_path(f_loc, file_uri, TRIPI_MEDIA_CLIENT_NETWORK_HTTP,
                                             canon, sizeof(canon), ebuf, sizeof(ebuf)) == TRIPI_MFETCH_OK);
    CHECK(tripi_media_fetch_guard_local_path(f_loc, evil_file, TRIPI_MEDIA_CLIENT_NETWORK_HTTP,
                                             canon, sizeof(canon), ebuf, sizeof(ebuf))
          == TRIPI_MFETCH_ERR_LOCAL_PATH_DENIED);
    CHECK(tripi_media_fetch_guard_local_path(f_loc, trav_uri, TRIPI_MEDIA_CLIENT_NETWORK_HTTP,
                                             canon, sizeof(canon), ebuf, sizeof(ebuf))
          == TRIPI_MFETCH_ERR_LOCAL_PATH_DENIED);

    tripi_media_fetcher_destroy(f_loc);
    printf("  [PASS] test_d6_local_path_guard\n");
    return 0;
}

/* ============================================================================
 * D6 Tests: 12. Byte Limit, Time Limit, Pixel Bombs, Invalid MIME,
 *               Cross-Thread TSan Cancellation & Valid PNG/JPEG/WebP Pass-Through
 * ============================================================================ */

static void *cancel_thread_fn(void *arg) {
    TriPiMediaCancelToken *tok = (TriPiMediaCancelToken *)arg;
    usleep(5000);
    tripi_media_cancel_signal(tok);
    return NULL;
}

static int test_d6_limits_bombs_mime_cancel_and_valid(void) {
    char ebuf[256];
    uint8_t png_ok[64], jpg_ok[64], webp_vp8x_ok[64], webp_vp8l_ok[64], webp_vp8_ok[64];
    uint8_t png_bomb[64], jpg_bomb[64], webp_bomb[64];
    size_t png_ok_len  = build_test_png(png_ok, 320u, 240u);
    size_t jpg_ok_len  = build_test_jpeg(jpg_ok, 640u, 480u);
    size_t wp_x_len    = build_test_webp_vp8x(webp_vp8x_ok, 128u, 128u);
    size_t wp_l_len    = build_test_webp_vp8l(webp_vp8l_ok, 96u, 64u);
    size_t wp_8_len    = build_test_webp_vp8(webp_vp8_ok, 160u, 120u);

    /* Decompression bombs: tiny headers claiming huge decoded pixel counts! */
    size_t png_bomb_len  = build_test_png(png_bomb, 65535u, 65535u); /* 4.29B pixels in 45 bytes! */
    size_t jpg_bomb_len  = build_test_jpeg(jpg_bomb, 8000u, 8000u);  /* 64M pixels > 4M cap! */
    size_t webp_bomb_len = build_test_webp_vp8x(webp_bomb, 5000u, 5000u); /* 25M pixels > 4M cap! */

    uint8_t oversized[2048];
    memcpy(oversized, png_ok, png_ok_len);
    memset(oversized + png_ok_len, 0x55, sizeof(oversized) - png_ok_len);

    const char *html_payload = "<!doctype html><html><body>not an image</body></html>";
    const char *svg_payload  = "<svg xmlns=\"http://www.w3.org/2000/svg\"></svg>";

    const MockDnsEntry dns[] = {
        { "cdn.example.com", AF_INET, "93.184.216.34", NULL, 0 },
    };

    const MockHttpRoute routes[] = {
        { "https://cdn.example.com/ok.png",       200, NULL, "image/png",  true,  png_ok_len,   png_ok,       png_ok_len,   0, 0.0, false },
        { "https://cdn.example.com/ok.jpg",       200, NULL, "image/jpeg", true,  jpg_ok_len,   jpg_ok,       jpg_ok_len,   0, 0.0, false },
        { "https://cdn.example.com/ok_vp8x.webp", 200, NULL, "image/webp", true,  wp_x_len,     webp_vp8x_ok, wp_x_len,     0, 0.0, false },
        { "https://cdn.example.com/ok_vp8l.webp", 200, NULL, "image/webp", true,  wp_l_len,     webp_vp8l_ok, wp_l_len,     0, 0.0, false },
        { "https://cdn.example.com/ok_vp8.webp",  200, NULL, "image/webp", true,  wp_8_len,     webp_vp8_ok,  wp_8_len,     0, 0.0, false },
        { "https://cdn.example.com/bomb.png",     200, NULL, "image/png",  true,  png_bomb_len, png_bomb,     png_bomb_len, 0, 0.0, false },
        { "https://cdn.example.com/bomb.jpg",     200, NULL, "image/jpeg", true,  jpg_bomb_len, jpg_bomb,     jpg_bomb_len, 0, 0.0, false },
        { "https://cdn.example.com/bomb.webp",    200, NULL, "image/webp", true,  webp_bomb_len,webp_bomb,    webp_bomb_len,0, 0.0, false },
        { "https://cdn.example.com/html.png",     200, NULL, "image/png",  true,  strlen(html_payload), (const uint8_t *)html_payload, strlen(html_payload), 0, 0.0, false },
        { "https://cdn.example.com/svg.svg",      200, NULL, "image/svg+xml", true, strlen(svg_payload), (const uint8_t *)svg_payload, strlen(svg_payload), 0, 0.0, false },
        { "https://cdn.example.com/mismatch.png", 200, NULL, "image/jpeg", true,  png_ok_len,   png_ok,       png_ok_len,   0, 0.0, false },
        { "https://cdn.example.com/big_cl.png",   200, NULL, "image/png",  true,  10000u,       png_ok,       png_ok_len,   0, 0.0, false },
        { "https://cdn.example.com/big_str.png",  200, NULL, "image/png",  false, 0u,           oversized,    sizeof(oversized), 256u, 0.0, false },
        { "https://cdn.example.com/slow.png",     200, NULL, "image/png",  false, 0u,           png_ok,       png_ok_len,   10u, 1.5, false },
        { "https://cdn.example.com/cancel.png",   200, NULL, "image/png",  false, 0u,           png_ok,       png_ok_len,   16u, 0.0, true },
    };

    MockNetCtx net;
    mock_net_init(&net);
    net.dns = dns;
    net.n_dns = 1u;
    net.routes = routes;
    net.n_routes = sizeof(routes) / sizeof(routes[0]);

    TriPiMediaFetchConfig cfg;
    tripi_media_fetch_config_default(&cfg);
    cfg.enabled = true;
    cfg.allowed_origins[0] = "https://cdn.example.com";
    cfg.n_allowed_origins = 1u;
    cfg.max_bytes = 1024u;
    cfg.timeout_ms = 2000u;
    cfg.max_pixels = 4000000ULL; /* 4 MP cap */
    cfg.max_dimension = 4096u;
    cfg.hooks.mono_clock_fn = mock_net_clock;
    cfg.hooks.resolve_fn = mock_net_resolve;
    cfg.hooks.transport_fn = mock_net_transport;
    cfg.hooks.ctx = &net;

    TriPiMediaFetcher *f = tripi_media_fetcher_create(&cfg, NULL, ebuf, sizeof(ebuf));
    CHECK(f != NULL);

    TriPiMediaFetchRequest req;
    memset(&req, 0, sizeof(req));
    req.client_source = TRIPI_MEDIA_CLIENT_NETWORK_HTTP;
    TriPiMediaFetchResult res;

    /* Valid PNG, JPEG, WebP VP8X, WebP VP8L pass through cleanly */
    req.url = "https://cdn.example.com/ok.png";
    CHECK(tripi_media_fetch(f, &req, &res, ebuf, sizeof(ebuf)) == TRIPI_MFETCH_OK);
    CHECK(res.meta.width == 320u && res.meta.height == 240u && strcmp(res.meta.mime, "image/png") == 0);
    tripi_media_fetch_result_free(&res);

    req.url = "https://cdn.example.com/ok.jpg";
    CHECK(tripi_media_fetch(f, &req, &res, ebuf, sizeof(ebuf)) == TRIPI_MFETCH_OK);
    CHECK(res.meta.width == 640u && res.meta.height == 480u && strcmp(res.meta.mime, "image/jpeg") == 0);
    tripi_media_fetch_result_free(&res);

    req.url = "https://cdn.example.com/ok_vp8x.webp";
    CHECK(tripi_media_fetch(f, &req, &res, ebuf, sizeof(ebuf)) == TRIPI_MFETCH_OK);
    CHECK(res.meta.width == 128u && res.meta.height == 128u && strcmp(res.meta.mime, "image/webp") == 0);
    tripi_media_fetch_result_free(&res);

    req.url = "https://cdn.example.com/ok_vp8l.webp";
    CHECK(tripi_media_fetch(f, &req, &res, ebuf, sizeof(ebuf)) == TRIPI_MFETCH_OK);
    CHECK(res.meta.width == 96u && res.meta.height == 64u && strcmp(res.meta.mime, "image/webp") == 0);
    tripi_media_fetch_result_free(&res);

    req.url = "https://cdn.example.com/ok_vp8.webp";
    CHECK(tripi_media_fetch(f, &req, &res, ebuf, sizeof(ebuf)) == TRIPI_MFETCH_OK);
    CHECK(res.meta.width == 160u && res.meta.height == 120u && strcmp(res.meta.mime, "image/webp") == 0);
    tripi_media_fetch_result_free(&res);

    /* Decompression bombs stopped BEFORE decode! */
    req.url = "https://cdn.example.com/bomb.png";
    CHECK(tripi_media_fetch(f, &req, &res, ebuf, sizeof(ebuf)) == TRIPI_MFETCH_ERR_PIXEL_LIMIT);
    req.url = "https://cdn.example.com/bomb.jpg";
    CHECK(tripi_media_fetch(f, &req, &res, ebuf, sizeof(ebuf)) == TRIPI_MFETCH_ERR_PIXEL_LIMIT);
    req.url = "https://cdn.example.com/bomb.webp";
    CHECK(tripi_media_fetch(f, &req, &res, ebuf, sizeof(ebuf)) == TRIPI_MFETCH_ERR_PIXEL_LIMIT);

    /* Invalid MIME / spoofing / Content-Type mismatch rejected */
    req.url = "https://cdn.example.com/html.png";
    CHECK(tripi_media_fetch(f, &req, &res, ebuf, sizeof(ebuf)) == TRIPI_MFETCH_ERR_MIME_DENIED);
    req.url = "https://cdn.example.com/svg.svg";
    CHECK(tripi_media_fetch(f, &req, &res, ebuf, sizeof(ebuf)) == TRIPI_MFETCH_ERR_MIME_DENIED);
    req.url = "https://cdn.example.com/mismatch.png";
    CHECK(tripi_media_fetch(f, &req, &res, ebuf, sizeof(ebuf)) == TRIPI_MFETCH_ERR_MIME_DENIED);

    /* Declared & streaming max_bytes limits */
    req.url = "https://cdn.example.com/big_cl.png";
    CHECK(tripi_media_fetch(f, &req, &res, ebuf, sizeof(ebuf)) == TRIPI_MFETCH_ERR_TOO_LARGE);
    req.url = "https://cdn.example.com/big_str.png";
    CHECK(tripi_media_fetch(f, &req, &res, ebuf, sizeof(ebuf)) == TRIPI_MFETCH_ERR_TOO_LARGE);

    /* Cumulative wall-clock timeout */
    req.url = "https://cdn.example.com/slow.png";
    CHECK(tripi_media_fetch(f, &req, &res, ebuf, sizeof(ebuf)) == TRIPI_MFETCH_ERR_TIMEOUT);

    /* Cross-thread atomic cancellation (TSan verified!) */
    TriPiMediaCancelToken ctok;
    tripi_media_cancel_init(&ctok);
    req.url = "https://cdn.example.com/cancel.png";
    req.cancel_token = &ctok;
    pthread_t cth;
    CHECK(pthread_create(&cth, NULL, cancel_thread_fn, &ctok) == 0);
    CHECK(tripi_media_fetch(f, &req, &res, ebuf, sizeof(ebuf)) == TRIPI_MFETCH_ERR_CANCELLED);
    pthread_join(cth, NULL);

    tripi_media_fetcher_destroy(f);
    mock_net_destroy(&net);
    printf("  [PASS] test_d6_limits_bombs_mime_cancel_and_valid\n");
    return 0;
}

/* ============================================================================
 * D4+D6 Regression Suite: 13. Crash After Final Journaled Item, Quota-Failed
 *                              Finalization Retry, Concurrent In-Flight Model
 *                              Mismatch, and D6 Resolver IP-Cap Guard
 * ============================================================================ */

static int mock_resolve_overflow_count(const char *host, uint16_t port,
                                       TriPiMediaResolvedAddr *out_addrs,
                                       size_t max_addrs, size_t *out_count, void *ctx) {
    (void)host; (void)port; (void)ctx;
    if (max_addrs > 0u) {
        out_addrs[0].family = AF_INET;
        snprintf(out_addrs[0].ip_str, sizeof(out_addrs[0].ip_str), "93.184.216.34");
    }
    /* Deliberately return a count larger than TRIPI_MFETCH_MAX_RESOLVED_IPS */
    *out_count = TRIPI_MFETCH_MAX_RESOLVED_IPS + 5u;
    return 0;
}

static int test_d4_d6_regression_gates(const char *root) {
    char dir[512], ebuf[256];
    snprintf(dir, sizeof(dir), "%s/artifacts_d4_regress", root);

    TriPiAuthPrincipal alice = make_tenant_principal("alice", TRIPI_AUTH_SCOPE_INFERENCE);
    TriPiBatchModelBinding mb1;
    memset(&mb1, 0, sizeof(mb1));
    snprintf(mb1.model_id, sizeof(mb1.model_id), "qwen4-35b-a3b");
    mb1.model_generation = 1u;
    memset(mb1.weights_digest, 'd', 64u);

    const char *two_jsonl =
        "{\"custom_id\":\"r0\",\"method\":\"POST\",\"url\":\"/v1/chat/completions\",\"body\":{\"model\":\"qwen4-35b-a3b\",\"i\":0}}\n"
        "{\"custom_id\":\"r1\",\"method\":\"POST\",\"url\":\"/v1/chat/completions\",\"body\":{\"model\":\"qwen4-35b-a3b\",\"i\":1}}\n";

    /* --- A. Quota-failed finalization rolls back cleanly & retries via tripi_batch_step --- */
    TriPiArtifactStoreConfig cfg;
    tripi_artifact_store_config_default(&cfg, dir);
    /* Tight tenant quota: fits input (~240B) + filler (600B) = 840B, leaves < 260B so
     * publishing BOTH output + error JSONL (~300B+) hits QUOTA_EXCEEDED! */
    cfg.per_tenant_quota_bytes = 950u;
    cfg.global_quota_bytes = 2000u;

    TriPiArtifactStore *st = tripi_artifact_store_open(&cfg, NULL, ebuf, sizeof(ebuf));
    CHECK(st != NULL);

    TriPiArtifactUploadReq ureq;
    memset(&ureq, 0, sizeof(ureq));
    ureq.principal = &alice;
    ureq.purpose = TRIPI_ARTIFACT_PURPOSE_BATCH;
    ureq.filename = "two.jsonl";
    ureq.content_type = "application/jsonl";
    TriPiArtifactInfo in_f;
    CHECK(tripi_artifact_put_bytes(st, &ureq, two_jsonl, strlen(two_jsonl), &in_f, ebuf, sizeof(ebuf)) == TRIPI_ART_OK);

    /* Upload filler to leave only ~110B headroom (< output JSONL size) */
    char filler[600];
    memset(filler, 'F', sizeof(filler));
    TriPiArtifactUploadReq freq = ureq;
    freq.purpose = TRIPI_ARTIFACT_PURPOSE_USER_DATA;
    freq.filename = "filler.txt";
    freq.content_type = "text/plain";
    TriPiArtifactInfo fill_f;
    CHECK(tripi_artifact_put_bytes(st, &freq, filler, sizeof(filler), &fill_f, ebuf, sizeof(ebuf)) == TRIPI_ART_OK);

    TriPiBatchCreateReq breq;
    memset(&breq, 0, sizeof(breq));
    breq.principal = &alice;
    breq.input_file_id = in_f.artifact_id;
    breq.endpoint = "/v1/chat/completions";
    breq.completion_window = "24h";
    breq.model_binding = mb1;

    TriPiBatchInfo bq;
    CHECK(tripi_batch_create(st, &breq, &bq, NULL, ebuf, sizeof(ebuf)) == TRIPI_ART_OK);

    /* Claim & complete item 0 (OK) and item 1 (FATAL_ERR) -> finalization hits QUOTA_EXCEEDED! */
    TriPiBatchExecTicket t0, t1;
    bool has = false;
    CHECK(tripi_batch_claim_next_ticket(st, bq.batch_id, &mb1, &t0, &has, ebuf, sizeof(ebuf)) == TRIPI_ART_OK && has);
    TriPiBatchItemExecResult r0;
    memset(&r0, 0, sizeof(r0));
    r0.outcome = TRIPI_BATCH_EXEC_OK;
    r0.http_status = 200;
    r0.response_json = strdup("{\"ok\":true,\"payload\":\"0123456789abcdefghijklmnopqrstuvwxyz\"}");
    r0.response_json_len = strlen(r0.response_json);
    CHECK(tripi_batch_complete_ticket(st, &t0, &r0, NULL, ebuf, sizeof(ebuf)) == TRIPI_ART_OK);
    tripi_batch_ticket_free(&t0);
    tripi_batch_item_result_free(&r0);

    CHECK(tripi_batch_claim_next_ticket(st, bq.batch_id, &mb1, &t1, &has, ebuf, sizeof(ebuf)) == TRIPI_ART_OK && has);
    TriPiBatchItemExecResult r1;
    memset(&r1, 0, sizeof(r1));
    r1.outcome = TRIPI_BATCH_EXEC_FATAL_ERR;
    r1.http_status = 400;
    snprintf(r1.error_code, sizeof(r1.error_code), "bad_req");
    snprintf(r1.error_message, sizeof(r1.error_message), "fatal error message for quota test");
    TriPiBatchInfo bq_fail;
    CHECK(tripi_batch_complete_ticket(st, &t1, &r1, &bq_fail, ebuf, sizeof(ebuf)) == TRIPI_ART_ERR_QUOTA_EXCEEDED);
    tripi_batch_ticket_free(&t1);
    tripi_batch_item_result_free(&r1);

    /* MUST stay FINALIZING (not COMPLETED!), zero output/error IDs, input STILL pinned, no leaked artifacts! */
    CHECK(bq_fail.status == TRIPI_BATCH_STATUS_FINALIZING);
    CHECK(bq_fail.output_file_id[0] == '\0' && bq_fail.error_file_id[0] == '\0');
    CHECK(tripi_artifact_delete(st, &alice, in_f.artifact_id, ebuf, sizeof(ebuf)) == TRIPI_ART_ERR_CONFLICT);
    uint64_t used_q = 0u, resv_q = 0u;
    uint32_t cnt_q = 0u;
    CHECK(tripi_artifact_store_get_tenant_usage(st, "alice", &used_q, &resv_q, &cnt_q) == 0);
    CHECK(cnt_q == 2u && resv_q == 0u); /* only in_f + fill_f; no half-published output artifact! */

    /* Free space by deleting filler -> retry finalization via tripi_batch_step() -> succeeds! */
    CHECK(tripi_artifact_delete(st, &alice, fill_f.artifact_id, ebuf, sizeof(ebuf)) == TRIPI_ART_OK);
    int exec_calls = 0;
    CHECK(tripi_batch_step(st, bq.batch_id, &mb1, 0u, fail_if_called_exec, &exec_calls,
                           &bq_fail, ebuf, sizeof(ebuf)) == TRIPI_ART_OK);
    CHECK(exec_calls == 0); /* items already settled; ZERO re-execution! */
    CHECK(bq_fail.status == TRIPI_BATCH_STATUS_COMPLETED);
    CHECK(bq_fail.output_file_id[0] != '\0' && bq_fail.error_file_id[0] != '\0');

    /* --- B. Crash after journaling final item (FINALIZING / IN_PROGRESS manifest on restart) --- */
    /* Delete batch 1's output & error files, re-upload filler to leave tight quota so batch 2
     * hits QUOTA_EXCEEDED after journaling its final item, close store, then reopen with higher
     * quota -> open() MUST auto-finalize the settled batch to COMPLETED! */
    CHECK(tripi_artifact_delete(st, &alice, bq_fail.output_file_id, ebuf, sizeof(ebuf)) == TRIPI_ART_OK);
    CHECK(tripi_artifact_delete(st, &alice, bq_fail.error_file_id, ebuf, sizeof(ebuf)) == TRIPI_ART_OK);
    CHECK(tripi_artifact_put_bytes(st, &freq, filler, sizeof(filler), &fill_f, ebuf, sizeof(ebuf)) == TRIPI_ART_OK);
    TriPiBatchInfo bcrash;
    CHECK(tripi_batch_create(st, &breq, &bcrash, NULL, ebuf, sizeof(ebuf)) == TRIPI_ART_OK);
    for (int k = 0; k < 2; k++) {
        TriPiBatchExecTicket tk;
        CHECK(tripi_batch_claim_next_ticket(st, bcrash.batch_id, &mb1, &tk, &has, ebuf, sizeof(ebuf)) == TRIPI_ART_OK && has);
        TriPiBatchItemExecResult rk;
        memset(&rk, 0, sizeof(rk));
        rk.outcome = TRIPI_BATCH_EXEC_OK;
        rk.http_status = 200;
        rk.response_json = strdup("{\"ok\":true,\"pad\":\"0123456789012345678901234567890123456789\"}");
        rk.response_json_len = strlen(rk.response_json);
        TriPiArtError crc = tripi_batch_complete_ticket(st, &tk, &rk, NULL, ebuf, sizeof(ebuf));
        tripi_batch_ticket_free(&tk);
        tripi_batch_item_result_free(&rk);
        if (k == 0) CHECK(crc == TRIPI_ART_OK);
        else CHECK(crc == TRIPI_ART_ERR_QUOTA_EXCEEDED);
    }
    /* Both items are now journaled SUCCEEDED, manifest is non-terminal FINALIZING -> simulate restart! */
    tripi_artifact_store_close(st);

    cfg.per_tenant_quota_bytes = 65536u;
    cfg.global_quota_bytes = 131072u;
    st = tripi_artifact_store_open(&cfg, NULL, ebuf, sizeof(ebuf));
    CHECK(st != NULL);
    TriPiBatchInfo brecov;
    CHECK(tripi_batch_get(st, &alice, bcrash.batch_id, &brecov, ebuf, sizeof(ebuf)) == TRIPI_ART_OK);
    CHECK(brecov.status == TRIPI_BATCH_STATUS_COMPLETED);
    CHECK(brecov.counts.completed == 2u && brecov.output_file_id[0] != '\0');

    /* --- C. Concurrent in-flight model-mismatch race: MUST wait for in-flight ticket --- */
    TriPiBatchInfo bm_race;
    CHECK(tripi_batch_create(st, &breq, &bm_race, NULL, ebuf, sizeof(ebuf)) == TRIPI_ART_OK);

    /* Worker 1 claims item 0 under valid mb1 */
    CHECK(tripi_batch_claim_next_ticket(st, bm_race.batch_id, &mb1, &t0, &has, ebuf, sizeof(ebuf)) == TRIPI_ART_OK && has);

    /* While item 0 is IN_PROGRESS, Worker 2 attempts to claim item 1 under replacement generation mb2 */
    TriPiBatchModelBinding mb2 = mb1;
    mb2.model_generation = 2u;
    TriPiBatchExecTicket t_bad;
    bool has_bad = true;
    CHECK(tripi_batch_claim_next_ticket(st, bm_race.batch_id, &mb2, &t_bad, &has_bad, ebuf, sizeof(ebuf))
          == TRIPI_ART_ERR_MODEL_MISMATCH);
    CHECK(!has_bad);

    /* Batch MUST NOT finalize early while item 0 is still in-flight, and input_file_id MUST remain pinned! */
    TriPiBatchInfo br_mid;
    CHECK(tripi_batch_get(st, &alice, bm_race.batch_id, &br_mid, ebuf, sizeof(ebuf)) == TRIPI_ART_OK);
    CHECK(br_mid.status == TRIPI_BATCH_STATUS_IN_PROGRESS);
    CHECK(br_mid.counts.in_progress == 1u && br_mid.counts.failed == 1u);
    CHECK(strcmp(br_mid.failure_code, "model_binding_mismatch") == 0);
    CHECK(tripi_artifact_delete(st, &alice, in_f.artifact_id, ebuf, sizeof(ebuf)) == TRIPI_ART_ERR_CONFLICT);

    /* Worker 1 completes in-flight item 0 -> batch NOW finalizes to FAILED with both output & error files! */
    memset(&r0, 0, sizeof(r0));
    r0.outcome = TRIPI_BATCH_EXEC_OK;
    r0.http_status = 200;
    r0.response_json = strdup("{\"done\":0}");
    r0.response_json_len = strlen(r0.response_json);
    TriPiBatchInfo br_end;
    CHECK(tripi_batch_complete_ticket(st, &t0, &r0, &br_end, ebuf, sizeof(ebuf)) == TRIPI_ART_OK);
    tripi_batch_ticket_free(&t0);
    tripi_batch_item_result_free(&r0);

    CHECK(br_end.status == TRIPI_BATCH_STATUS_FAILED);
    CHECK(br_end.counts.completed == 1u && br_end.counts.failed == 1u && br_end.counts.in_progress == 0u);
    CHECK(br_end.output_file_id[0] != '\0' && br_end.error_file_id[0] != '\0');
    /* Pin is now cleanly released -> input_file_id can be deleted! */
    CHECK(tripi_artifact_delete(st, &alice, in_f.artifact_id, ebuf, sizeof(ebuf)) == TRIPI_ART_OK);

    tripi_artifact_store_close(st);

    /* --- D. D6 injectable resolve_fn returning n_addrs > TRIPI_MFETCH_MAX_RESOLVED_IPS --- */
    TriPiMediaFetchConfig mcfg;
    tripi_media_fetch_config_default(&mcfg);
    mcfg.enabled = true;
    mcfg.allowed_origins[0] = "https://cdn.example.com";
    mcfg.n_allowed_origins = 1u;
    mcfg.hooks.resolve_fn = mock_resolve_overflow_count;

    TriPiMediaFetcher *mf = tripi_media_fetcher_create(&mcfg, NULL, ebuf, sizeof(ebuf));
    CHECK(mf != NULL);
    TriPiMediaFetchRequest mreq;
    memset(&mreq, 0, sizeof(mreq));
    mreq.url = "https://cdn.example.com/a.png";
    mreq.client_source = TRIPI_MEDIA_CLIENT_NETWORK_HTTP;
    TriPiMediaFetchResult mres;
    CHECK(tripi_media_fetch(mf, &mreq, &mres, ebuf, sizeof(ebuf)) == TRIPI_MFETCH_ERR_DNS_FAILED);
    tripi_media_fetcher_destroy(mf);

    printf("  [PASS] test_d4_d6_regression_gates\n");
    return 0;
}

/* ============================================================================
 * D4 Phase 2d Hardening Suite: 14. Tenant Reclamation, CSPRNG IDs, ID-Collision
 *                                  Fail-Hard, Quota-Fail Temp Cleanup, SipHash
 *                                  custom_id Dedup, Off-Mutex Batch Assembly
 *                                  Under TSan, and Canonical art_paths_overlap
 * ============================================================================ */

static size_t count_dir_non_dot(const char *dir) {
    DIR *dp = opendir(dir);
    if (!dp) return 0u;
    size_t n = 0u;
    struct dirent *de;
    while ((de = readdir(dp)) != NULL) {
        if (strcmp(de->d_name, ".") == 0 || strcmp(de->d_name, "..") == 0) continue;
        n++;
    }
    closedir(dp);
    return n;
}

static void constant_id_gen(const char *prefix, uint64_t seq,
                            char *out, size_t out_cap, void *ctx) {
    (void)seq;
    (void)ctx;
    (void)snprintf(out, out_cap, "%s0123456789abcdef0123456789abcdef", prefix);
}

typedef struct {
    TriPiArtifactStore    *st;
    const char            *batch_id;
    TriPiBatchModelBinding mb;
    size_t                 resp_pad_len;
    int                    errors;
} HeavyBatchWorkerArg;

static void *d4_heavy_batch_worker(void *arg) {
    HeavyBatchWorkerArg *a = (HeavyBatchWorkerArg *)arg;
    char ebuf[128];
    char *pad = (char *)malloc(a->resp_pad_len + 1u);
    if (!pad) { a->errors++; return NULL; }
    memset(pad, 'x', a->resp_pad_len);
    pad[a->resp_pad_len] = '\0';

    for (;;) {
        TriPiBatchExecTicket t;
        bool has = false;
        if (tripi_batch_claim_next_ticket(a->st, a->batch_id, &a->mb, &t, &has, ebuf, sizeof(ebuf)) != TRIPI_ART_OK) {
            a->errors++;
            break;
        }
        if (!has) break;

        TriPiBatchItemExecResult res;
        memset(&res, 0, sizeof(res));
        res.outcome = TRIPI_BATCH_EXEC_OK;
        res.http_status = 200;
        size_t cap = a->resp_pad_len + 128u;
        res.response_json = (char *)malloc(cap);
        if (!res.response_json) {
            tripi_batch_ticket_free(&t);
            a->errors++;
            break;
        }
        int rn = snprintf(res.response_json, cap,
                          "{\"idx\":%u,\"nested\":{\"k\":\"%s\",\"ok\":true}}",
                          t.line_index, pad);
        res.response_json_len = (size_t)rn;
        if (tripi_batch_complete_ticket(a->st, &t, &res, NULL, ebuf, sizeof(ebuf)) != TRIPI_ART_OK) {
            a->errors++;
        }
        tripi_batch_ticket_free(&t);
        tripi_batch_item_result_free(&res);
    }
    free(pad);
    return NULL;
}

typedef struct {
    TriPiArtifactStore *st;
    const char         *batch_id;
    TriPiAuthPrincipal  batch_owner;
    int                 tid;
    int                 errors;
} ConcurrentTenantArg;

static void *d4_concurrent_other_tenant(void *arg) {
    ConcurrentTenantArg *a = (ConcurrentTenantArg *)arg;
    char tname[32], ebuf[128];
    snprintf(tname, sizeof(tname), "other-tenant-%d", a->tid);
    TriPiAuthPrincipal p = make_tenant_principal(tname, TRIPI_AUTH_SCOPE_INFERENCE);

    for (int i = 0; i < 32; i++) {
        TriPiArtifactUploadReq ureq;
        memset(&ureq, 0, sizeof(ureq));
        ureq.principal = &p;
        ureq.purpose = TRIPI_ARTIFACT_PURPOSE_USER_DATA;
        ureq.filename = "concurrent.txt";
        ureq.content_type = "text/plain";

        char body[64];
        int bl = snprintf(body, sizeof(body), "other-%d-%d", a->tid, i);
        TriPiArtifactInfo info;
        if (tripi_artifact_put_bytes(a->st, &ureq, body, (size_t)bl, &info, ebuf, sizeof(ebuf)) != TRIPI_ART_OK) {
            a->errors++;
            continue;
        }
        TriPiArtifactInfo got;
        if (tripi_artifact_get(a->st, &p, info.artifact_id, &got, ebuf, sizeof(ebuf)) != TRIPI_ART_OK) {
            a->errors++;
        }
        /* Poll batch status concurrently while off-mutex assembly may be running */
        TriPiBatchInfo bi;
        if (tripi_batch_get(a->st, &a->batch_owner, a->batch_id, &bi, ebuf, sizeof(ebuf)) != TRIPI_ART_OK) {
            a->errors++;
        }
        if (tripi_artifact_delete(a->st, &p, info.artifact_id, ebuf, sizeof(ebuf)) != TRIPI_ART_OK) {
            a->errors++;
        }
    }
    return NULL;
}

static int test_d4_phase2d_hardening(const char *root) {
    char ebuf[256];

    /* --- 1. Canonical art_paths_overlap: dir/../other and symlink bypass rejection --- */
    {
        char real_blobs[512], link_blobs[512], cand[640];
        snprintf(real_blobs, sizeof(real_blobs), "%s/p2d_real_blobs", root);
        snprintf(link_blobs, sizeof(link_blobs), "%s/p2d_link_blobs", root);
        CHECK(mkdir(real_blobs, 0700) == 0);
        CHECK(symlink(real_blobs, link_blobs) == 0);

        TriPiArtifactStoreConfig cfg;
        TriPiArtError err = TRIPI_ART_OK;

        /* 1a. Non-existent dir/../other resolving to model_blobs_dir */
        snprintf(cand, sizeof(cand), "%s/nonexistent/../p2d_real_blobs", root);
        tripi_artifact_store_config_default(&cfg, cand);
        cfg.model_blobs_dir = real_blobs;
        CHECK(tripi_artifact_store_open(&cfg, &err, ebuf, sizeof(ebuf)) == NULL);
        CHECK(err == TRIPI_ART_ERR_INVALID_ARG);

        /* 1b. Non-existent multi-level traversal into subdir of model_blobs_dir */
        snprintf(cand, sizeof(cand), "%s/a/b/../../p2d_real_blobs/nested_art", root);
        cfg.artifact_dir = cand;
        CHECK(tripi_artifact_store_open(&cfg, &err, ebuf, sizeof(ebuf)) == NULL);
        CHECK(err == TRIPI_ART_ERR_INVALID_ARG);

        /* 1c. Redundant slashes & dot segments */
        snprintf(cand, sizeof(cand), "%s/./p2d_real_blobs//sub", root);
        cfg.artifact_dir = cand;
        CHECK(tripi_artifact_store_open(&cfg, &err, ebuf, sizeof(ebuf)) == NULL);
        CHECK(err == TRIPI_ART_ERR_INVALID_ARG);

        /* 1d. Symlink ancestor with non-existent trailing child */
        snprintf(cand, sizeof(cand), "%s/future_child", link_blobs);
        cfg.artifact_dir = cand;
        CHECK(tripi_artifact_store_open(&cfg, &err, ebuf, sizeof(ebuf)) == NULL);
        CHECK(err == TRIPI_ART_ERR_INVALID_ARG);

        /* 1e. Non-existent dir/../symlink/child (requires 2-pass canonicalization!) */
        snprintf(cand, sizeof(cand), "%s/missing_dir/../p2d_link_blobs/future_child", root);
        cfg.artifact_dir = cand;
        CHECK(tripi_artifact_store_open(&cfg, &err, ebuf, sizeof(ebuf)) == NULL);
        CHECK(err == TRIPI_ART_ERR_INVALID_ARG);

        /* 1f. Distinct sibling prefix MUST still succeed (no false positive!) */
        snprintf(cand, sizeof(cand), "%s/p2d_real_blobs_distinct", root);
        cfg.artifact_dir = cand;
        TriPiArtifactStore *ok_st = tripi_artifact_store_open(&cfg, &err, ebuf, sizeof(ebuf));
        CHECK(ok_st != NULL && err == TRIPI_ART_OK);
        tripi_artifact_store_close(ok_st);
    }

    /* --- 2. Tenant-slot reclamation past TRIPI_ART_MAX_TENANTS (64) --- */
    {
        char dir[512];
        snprintf(dir, sizeof(dir), "%s/p2d_reclaim", root);
        TriPiArtifactStoreConfig cfg;
        tripi_artifact_store_config_default(&cfg, dir);
        cfg.sync_on_commit = false;
        TriPiArtifactStore *st = tripi_artifact_store_open(&cfg, NULL, ebuf, sizeof(ebuf));
        CHECK(st != NULL);

        const size_t n_churn = TRIPI_ART_MAX_TENANTS + 36u;
        for (size_t i = 0u; i < n_churn; i++) {
            char tname[32];
            snprintf(tname, sizeof(tname), "art-churn-%03zu", i);
            TriPiAuthPrincipal p = make_tenant_principal(tname, TRIPI_AUTH_SCOPE_INFERENCE);
            TriPiArtifactUploadReq ureq;
            memset(&ureq, 0, sizeof(ureq));
            ureq.principal = &p;
            ureq.purpose = TRIPI_ARTIFACT_PURPOSE_USER_DATA;
            ureq.filename = "c.txt";
            ureq.content_type = "text/plain";
            TriPiArtifactInfo info;
            CHECK(tripi_artifact_put_bytes(st, &ureq, "hello", 5u, &info, ebuf, sizeof(ebuf)) == TRIPI_ART_OK);
            CHECK(tripi_artifact_delete(st, &p, info.artifact_id, ebuf, sizeof(ebuf)) == TRIPI_ART_OK);
        }

        /* Active tenants with live artifacts MUST NOT be evicted */
        char ids[TRIPI_ART_MAX_TENANTS][TRIPI_ART_ID_MAX_LEN + 1u];
        for (size_t i = 0u; i < TRIPI_ART_MAX_TENANTS; i++) {
            char tname[32];
            snprintf(tname, sizeof(tname), "art-live-%03zu", i);
            TriPiAuthPrincipal p = make_tenant_principal(tname, TRIPI_AUTH_SCOPE_INFERENCE);
            TriPiArtifactUploadReq ureq;
            memset(&ureq, 0, sizeof(ureq));
            ureq.principal = &p;
            ureq.purpose = TRIPI_ARTIFACT_PURPOSE_USER_DATA;
            ureq.filename = "l.txt";
            ureq.content_type = "text/plain";
            TriPiArtifactInfo info;
            CHECK(tripi_artifact_put_bytes(st, &ureq, "live!", 5u, &info, ebuf, sizeof(ebuf)) == TRIPI_ART_OK);
            snprintf(ids[i], sizeof(ids[0]), "%s", info.artifact_id);
        }
        TriPiAuthPrincipal t65 = make_tenant_principal("art-live-065", TRIPI_AUTH_SCOPE_INFERENCE);
        TriPiArtifactUploadReq req65;
        memset(&req65, 0, sizeof(req65));
        req65.principal = &t65;
        req65.purpose = TRIPI_ARTIFACT_PURPOSE_USER_DATA;
        req65.filename = "l.txt";
        req65.content_type = "text/plain";
        CHECK(tripi_artifact_put_bytes(st, &req65, "live!", 5u, NULL, ebuf, sizeof(ebuf))
              == TRIPI_ART_ERR_QUOTA_EXCEEDED);

        /* Delete tenant 0 -> tenant 65 immediately succeeds */
        TriPiAuthPrincipal t0 = make_tenant_principal("art-live-000", TRIPI_AUTH_SCOPE_INFERENCE);
        CHECK(tripi_artifact_delete(st, &t0, ids[0], ebuf, sizeof(ebuf)) == TRIPI_ART_OK);
        TriPiArtifactInfo i65;
        CHECK(tripi_artifact_put_bytes(st, &req65, "live!", 5u, &i65, ebuf, sizeof(ebuf)) == TRIPI_ART_OK);
        tripi_artifact_store_close(st);
    }

    /* --- 3. ID-collision retry exhaustion fails hard (NEVER overwrites existing file/batch) --- */
    {
        char dir[512];
        snprintf(dir, sizeof(dir), "%s/p2d_collision", root);
        TriPiArtifactStoreConfig cfg;
        tripi_artifact_store_config_default(&cfg, dir);
        cfg.sync_on_commit = false;
        cfg.hooks.id_gen_fn = constant_id_gen;

        TriPiArtifactStore *st = tripi_artifact_store_open(&cfg, NULL, ebuf, sizeof(ebuf));
        CHECK(st != NULL);

        TriPiAuthPrincipal alice = make_tenant_principal("alice", TRIPI_AUTH_SCOPE_INFERENCE);
        const char *orig = "{\"custom_id\":\"k1\",\"method\":\"POST\",\"url\":\"/v1/chat/completions\",\"body\":{}}\n";
        const char *evil = "ATTACKER_OVERWRITE_CONTENT_SHOULD_NEVER_LAND";

        TriPiArtifactUploadReq ureq;
        memset(&ureq, 0, sizeof(ureq));
        ureq.principal = &alice;
        ureq.purpose = TRIPI_ARTIFACT_PURPOSE_BATCH;
        ureq.filename = "orig.jsonl";
        ureq.content_type = "application/jsonl";

        TriPiArtifactInfo f1;
        CHECK(tripi_artifact_put_bytes(st, &ureq, orig, strlen(orig), &f1, ebuf, sizeof(ebuf)) == TRIPI_ART_OK);

        /* Second upload forces 8/8 ID collisions -> MUST fail with CONFLICT and NEVER overwrite! */
        CHECK(tripi_artifact_put_bytes(st, &ureq, evil, strlen(evil), NULL, ebuf, sizeof(ebuf))
              == TRIPI_ART_ERR_CONFLICT);

        /* Verify original content & quota completely intact, zero temp/reserved leaks */
        uint8_t *got = NULL;
        size_t got_len = 0u;
        CHECK(tripi_artifact_read_all(st, &alice, f1.artifact_id, 0u, &got, &got_len, NULL, ebuf, sizeof(ebuf))
              == TRIPI_ART_OK);
        CHECK(got_len == strlen(orig) && memcmp(got, orig, got_len) == 0);
        free(got);

        uint64_t used = 0u, resv = 99u;
        uint32_t live_cnt = 0u;
        CHECK(tripi_artifact_store_get_tenant_usage(st, "alice", &used, &resv, &live_cnt) == 0);
        CHECK(used == strlen(orig) && resv == 0u && live_cnt == 1u);

        char tmpdir[640];
        snprintf(tmpdir, sizeof(tmpdir), "%s/uploads/artifacts/.tmp", dir);
        CHECK(count_dir_non_dot(tmpdir) == 0u);

        /* Batch ID collision exhaustion also fails hard without overwriting existing batch */
        TriPiBatchModelBinding mb;
        memset(&mb, 0, sizeof(mb));
        snprintf(mb.model_id, sizeof(mb.model_id), "test-model");
        mb.model_generation = 1u;
        memset(mb.weights_digest, 'e', 64u);
        TriPiBatchCreateReq breq;
        memset(&breq, 0, sizeof(breq));
        breq.principal = &alice;
        breq.input_file_id = f1.artifact_id;
        breq.endpoint = "/v1/chat/completions";
        breq.completion_window = "24h";
        breq.model_binding = mb;

        TriPiBatchInfo b1;
        CHECK(tripi_batch_create(st, &breq, &b1, NULL, ebuf, sizeof(ebuf)) == TRIPI_ART_OK);
        CHECK(tripi_batch_create(st, &breq, NULL, NULL, ebuf, sizeof(ebuf)) == TRIPI_ART_ERR_CONFLICT);

        tripi_artifact_store_close(st);
    }

    /* --- 4. Quota-failure temp-file & slot cleanup on chunked upload / commit --- */
    {
        char dir[512];
        snprintf(dir, sizeof(dir), "%s/p2d_qfail", root);
        TriPiArtifactStoreConfig cfg;
        tripi_artifact_store_config_default(&cfg, dir);
        cfg.sync_on_commit = false;
        cfg.per_tenant_quota_bytes = 256u;
        cfg.global_quota_bytes = 512u;

        TriPiArtifactStore *st = tripi_artifact_store_open(&cfg, NULL, ebuf, sizeof(ebuf));
        CHECK(st != NULL);

        TriPiAuthPrincipal alice = make_tenant_principal("alice-qf", TRIPI_AUTH_SCOPE_INFERENCE);
        char fill[180];
        memset(fill, 'Q', sizeof(fill));
        TriPiArtifactUploadReq ureq;
        memset(&ureq, 0, sizeof(ureq));
        ureq.principal = &alice;
        ureq.purpose = TRIPI_ARTIFACT_PURPOSE_USER_DATA;
        ureq.filename = "fill.txt";
        ureq.content_type = "text/plain";
        TriPiArtifactInfo fi;
        CHECK(tripi_artifact_put_bytes(st, &ureq, fill, sizeof(fill), &fi, ebuf, sizeof(ebuf)) == TRIPI_ART_OK);

        /* Start unknown-length chunked upload (76B left), feed 100B -> QUOTA_EXCEEDED + clean temp */
        ureq.framing = TRIPI_UPLOAD_FRAMING_CHUNKED;
        ureq.filename = "over.txt";
        TriPiArtifactUpload *up = NULL;
        CHECK(tripi_artifact_upload_begin(st, &ureq, &up, ebuf, sizeof(ebuf)) == TRIPI_ART_OK);
        char wire[200];
        char body100[101];
        memset(body100, 'X', 100u);
        body100[100] = '\0';
        int wn = snprintf(wire, sizeof(wire), "64\r\n%s\r\n0\r\n\r\n", body100);
        size_t cons = 0u;
        TriPiArtError cerr = TRIPI_ART_OK;
        CHECK(tripi_artifact_upload_feed_chunked(up, (const uint8_t *)wire, (size_t)wn,
                                                 &cons, &cerr, ebuf, sizeof(ebuf))
              == TRIPI_UPLOAD_CHUNK_ERROR);
        CHECK(cerr == TRIPI_ART_ERR_QUOTA_EXCEEDED);
        tripi_artifact_upload_destroy(up);

        char tmpdir[640];
        snprintf(tmpdir, sizeof(tmpdir), "%s/uploads/artifacts/.tmp", dir);
        CHECK(count_dir_non_dot(tmpdir) == 0u);
        uint64_t used = 0u, resv = 99u;
        uint32_t live_cnt = 0u;
        CHECK(tripi_artifact_store_get_tenant_usage(st, "alice-qf", &used, &resv, &live_cnt) == 0);
        CHECK(used == sizeof(fill) && resv == 0u && live_cnt == 1u);

        /* Verify quota-failure right inside tripi_artifact_upload_commit() (catalog slot cap race)
         * cleans up data_path, meta_path, H7 object, reserved bytes, and active_uploads! */
        {
            char dir_cap[512];
            snprintf(dir_cap, sizeof(dir_cap), "%s/p2d_commit_qfail", root);
            TriPiArtifactStoreConfig ccfg;
            tripi_artifact_store_config_default(&ccfg, dir_cap);
            ccfg.sync_on_commit = false;
            ccfg.max_artifacts = 1u;
            TriPiArtifactStore *cst = tripi_artifact_store_open(&ccfg, NULL, ebuf, sizeof(ebuf));
            CHECK(cst != NULL);

            TriPiAuthPrincipal u1 = make_tenant_principal("alice-cap", TRIPI_AUTH_SCOPE_INFERENCE);
            TriPiArtifactUploadReq rcap;
            memset(&rcap, 0, sizeof(rcap));
            rcap.principal = &u1;
            rcap.purpose = TRIPI_ARTIFACT_PURPOSE_USER_DATA;
            rcap.framing = TRIPI_UPLOAD_FRAMING_FIXED;
            rcap.declared_size = 5u;
            rcap.filename = "a.txt";
            rcap.content_type = "text/plain";

            TriPiArtifactUpload *ua = NULL, *ub = NULL;
            CHECK(tripi_artifact_upload_begin(cst, &rcap, &ua, ebuf, sizeof(ebuf)) == TRIPI_ART_OK);
            CHECK(tripi_artifact_upload_begin(cst, &rcap, &ub, ebuf, sizeof(ebuf)) == TRIPI_ART_OK);
            CHECK(tripi_artifact_upload_write(ua, "hello", 5u, ebuf, sizeof(ebuf)) == TRIPI_ART_OK);
            CHECK(tripi_artifact_upload_write(ub, "world", 5u, ebuf, sizeof(ebuf)) == TRIPI_ART_OK);

            TriPiArtifactInfo ia;
            CHECK(tripi_artifact_upload_commit(ua, &ia, ebuf, sizeof(ebuf)) == TRIPI_ART_OK);
            CHECK(tripi_artifact_upload_commit(ub, NULL, ebuf, sizeof(ebuf)) == TRIPI_ART_ERR_QUOTA_EXCEEDED);
            tripi_artifact_upload_destroy(ua);
            tripi_artifact_upload_destroy(ub);

            uint64_t cu = 0u, cr = 99u;
            uint32_t cl = 0u;
            CHECK(tripi_artifact_store_get_tenant_usage(cst, "alice-cap", &cu, &cr, &cl) == 0);
            CHECK(cu == 5u && cr == 0u && cl == 1u);
            char ctmp[640], cmeta[640];
            snprintf(ctmp, sizeof(ctmp), "%s/uploads/artifacts/.tmp", dir_cap);
            snprintf(cmeta, sizeof(cmeta), "%s/meta", dir_cap);
            CHECK(count_dir_non_dot(ctmp) == 0u);
            CHECK(count_dir_non_dot(cmeta) == 1u);
            tripi_artifact_store_close(cst);
        }

        /* CSPRNG ID uniqueness for files, images, and batches under frozen clocks across restarts */
        {
            char dir_rng[512];
            snprintf(dir_rng, sizeof(dir_rng), "%s/p2d_csprng", root);
            MockArtHooks mh;
            mock_art_init(&mh);
            TriPiArtifactStoreConfig rcfg;
            tripi_artifact_store_config_default(&rcfg, dir_rng);
            rcfg.sync_on_commit = false;
            rcfg.hooks.mono_clock_fn = mock_art_mono;
            rcfg.hooks.wall_clock_fn = mock_art_wall;
            rcfg.hooks.ctx = &mh;

            char fids[8][TRIPI_ART_ID_MAX_LEN + 1u];
            char iids[8][TRIPI_ART_ID_MAX_LEN + 1u];
            char bids[8][TRIPI_ART_ID_MAX_LEN + 1u];
            uint8_t png[64];
            size_t png_len = build_test_png(png, 32u, 32u);
            const char *line = "{\"custom_id\":\"c1\",\"method\":\"POST\",\"url\":\"/v1/chat/completions\",\"body\":{}}\n";
            TriPiAuthPrincipal u = make_tenant_principal("alice-rng", TRIPI_AUTH_SCOPE_INFERENCE);
            TriPiBatchModelBinding mb;
            memset(&mb, 0, sizeof(mb));
            snprintf(mb.model_id, sizeof(mb.model_id), "rng-model");
            mb.model_generation = 1u;
            memset(mb.weights_digest, '7', 64u);

            for (size_t i = 0u; i < 8u; i++) {
                TriPiArtifactStore *rst = tripi_artifact_store_open(&rcfg, NULL, ebuf, sizeof(ebuf));
                CHECK(rst != NULL);
                TriPiArtifactUploadReq fr;
                memset(&fr, 0, sizeof(fr));
                fr.principal = &u;
                fr.purpose = TRIPI_ARTIFACT_PURPOSE_BATCH;
                fr.filename = "in.jsonl";
                fr.content_type = "application/jsonl";
                TriPiArtifactInfo f_rng, i_rng;
                CHECK(tripi_artifact_put_bytes(rst, &fr, line, strlen(line), &f_rng, ebuf, sizeof(ebuf)) == TRIPI_ART_OK);
                CHECK(tripi_artifact_publish_image(rst, &u, png, png_len, "image/png", 32, 32, 0.0,
                                                   &i_rng, ebuf, sizeof(ebuf)) == TRIPI_ART_OK);
                TriPiBatchCreateReq br;
                memset(&br, 0, sizeof(br));
                br.principal = &u;
                br.input_file_id = f_rng.artifact_id;
                br.endpoint = "/v1/chat/completions";
                br.completion_window = "24h";
                br.model_binding = mb;
                TriPiBatchInfo b_rng;
                CHECK(tripi_batch_create(rst, &br, &b_rng, NULL, ebuf, sizeof(ebuf)) == TRIPI_ART_OK);

                snprintf(fids[i], sizeof(fids[0]), "%s", f_rng.artifact_id);
                snprintf(iids[i], sizeof(iids[0]), "%s", i_rng.artifact_id);
                snprintf(bids[i], sizeof(bids[0]), "%s", b_rng.batch_id);
                tripi_artifact_store_close(rst);

                for (size_t j = 0u; j < i; j++) {
                    CHECK(strcmp(fids[i], fids[j]) != 0);
                    CHECK(strcmp(iids[i], iids[j]) != 0);
                    CHECK(strcmp(bids[i], bids[j]) != 0);
                }
            }
            mock_art_destroy(&mh);
        }

        tripi_artifact_store_close(st);
    }

    /* --- 5. Keyed SipHash custom_id dedup (1024 items incl. FNV-1a collision pairs) --- */
    {
        char dir[512];
        snprintf(dir, sizeof(dir), "%s/p2d_siphash", root);
        TriPiArtifactStoreConfig cfg;
        tripi_artifact_store_config_default(&cfg, dir);
        cfg.sync_on_commit = false;
        TriPiArtifactStore *st = tripi_artifact_store_open(&cfg, NULL, ebuf, sizeof(ebuf));
        CHECK(st != NULL);

        TriPiAuthPrincipal alice = make_tenant_principal("alice-sh", TRIPI_AUTH_SCOPE_INFERENCE);
        TriPiJsonBuf jb;
        tripi_jb_init(&jb, 65536u);
        /* Classic FNV-1a colliding pairs + 1020 unique keys */
        static const char *const kFnvPairs[] = {
            "costarring", "liquid", "declinate", "macallums",
            "altarage", "zinke", "altarages", "zinkes",
        };
        for (size_t i = 0u; i < sizeof(kFnvPairs) / sizeof(kFnvPairs[0]); i++) {
            tripi_jb_printf(&jb,
                "{\"custom_id\":\"%s\",\"method\":\"POST\",\"url\":\"/v1/chat/completions\",\"body\":{\"i\":%zu}}\n",
                kFnvPairs[i], i);
        }
        for (int i = 0; i < 1020; i++) {
            tripi_jb_printf(&jb,
                "{\"custom_id\":\"sip-key-%04d\",\"method\":\"POST\",\"url\":\"/v1/chat/completions\",\"body\":{\"i\":%d}}\n",
                i, i);
        }

        TriPiArtifactUploadReq ureq;
        memset(&ureq, 0, sizeof(ureq));
        ureq.principal = &alice;
        ureq.purpose = TRIPI_ARTIFACT_PURPOSE_BATCH;
        ureq.filename = "sip1028.jsonl";
        ureq.content_type = "application/jsonl";
        TriPiArtifactInfo f_ok;
        CHECK(tripi_artifact_put_bytes(st, &ureq, jb.buf, jb.len, &f_ok, ebuf, sizeof(ebuf)) == TRIPI_ART_OK);

        TriPiBatchModelBinding mb;
        memset(&mb, 0, sizeof(mb));
        snprintf(mb.model_id, sizeof(mb.model_id), "sip-model");
        mb.model_generation = 1u;
        memset(mb.weights_digest, 'f', 64u);
        TriPiBatchCreateReq breq;
        memset(&breq, 0, sizeof(breq));
        breq.principal = &alice;
        breq.input_file_id = f_ok.artifact_id;
        breq.endpoint = "/v1/chat/completions";
        breq.completion_window = "24h";
        breq.model_binding = mb;

        TriPiBatchInfo bi;
        CHECK(tripi_batch_create(st, &breq, &bi, NULL, ebuf, sizeof(ebuf)) == TRIPI_ART_OK);
        CHECK(bi.counts.total == 1028u);

        /* Append duplicate of an earlier key -> MUST reject with INVALID_JSONL */
        tripi_jb_puts(&jb,
            "{\"custom_id\":\"costarring\",\"method\":\"POST\",\"url\":\"/v1/chat/completions\",\"body\":{\"i\":9999}}\n");
        TriPiArtifactInfo f_dup;
        ureq.filename = "sip_dup.jsonl";
        CHECK(tripi_artifact_put_bytes(st, &ureq, jb.buf, jb.len, &f_dup, ebuf, sizeof(ebuf)) == TRIPI_ART_OK);
        tripi_jb_free(&jb);

        breq.input_file_id = f_dup.artifact_id;
        CHECK(tripi_batch_create(st, &breq, NULL, NULL, ebuf, sizeof(ebuf)) == TRIPI_ART_ERR_INVALID_JSONL);

        tripi_artifact_store_close(st);
    }

    /* --- 6. Concurrent off-mutex batch output assembly under TSan --- */
    {
        char dir[512];
        snprintf(dir, sizeof(dir), "%s/p2d_offmutex", root);
        TriPiArtifactStoreConfig cfg;
        tripi_artifact_store_config_default(&cfg, dir);
        cfg.sync_on_commit = false;
        TriPiArtifactStore *st = tripi_artifact_store_open(&cfg, NULL, ebuf, sizeof(ebuf));
        CHECK(st != NULL);

        TriPiAuthPrincipal alice = make_tenant_principal("batch-offmu-a", TRIPI_AUTH_SCOPE_INFERENCE);
        TriPiAuthPrincipal bob   = make_tenant_principal("batch-offmu-b", TRIPI_AUTH_SCOPE_INFERENCE);

        TriPiJsonBuf in_jb;
        tripi_jb_init(&in_jb, 8192u);
        for (int i = 0; i < 48; i++) {
            tripi_jb_printf(&in_jb,
                "{\"custom_id\":\"om-%03d\",\"method\":\"POST\",\"url\":\"/v1/chat/completions\",\"body\":{\"n\":%d}}\n",
                i, i);
        }
        TriPiArtifactUploadReq ureq;
        memset(&ureq, 0, sizeof(ureq));
        ureq.purpose = TRIPI_ARTIFACT_PURPOSE_BATCH;
        ureq.filename = "om48.jsonl";
        ureq.content_type = "application/jsonl";

        ureq.principal = &alice;
        TriPiArtifactInfo in_a;
        CHECK(tripi_artifact_put_bytes(st, &ureq, in_jb.buf, in_jb.len, &in_a, ebuf, sizeof(ebuf)) == TRIPI_ART_OK);
        ureq.principal = &bob;
        TriPiArtifactInfo in_b;
        CHECK(tripi_artifact_put_bytes(st, &ureq, in_jb.buf, in_jb.len, &in_b, ebuf, sizeof(ebuf)) == TRIPI_ART_OK);
        tripi_jb_free(&in_jb);

        TriPiBatchModelBinding mb;
        memset(&mb, 0, sizeof(mb));
        snprintf(mb.model_id, sizeof(mb.model_id), "offmutex-model");
        mb.model_generation = 3u;
        memset(mb.weights_digest, '9', 64u);

        TriPiBatchCreateReq breq;
        memset(&breq, 0, sizeof(breq));
        breq.endpoint = "/v1/chat/completions";
        breq.completion_window = "24h";
        breq.model_binding = mb;

        breq.principal = &alice;
        breq.input_file_id = in_a.artifact_id;
        TriPiBatchInfo ba;
        CHECK(tripi_batch_create(st, &breq, &ba, NULL, ebuf, sizeof(ebuf)) == TRIPI_ART_OK);

        breq.principal = &bob;
        breq.input_file_id = in_b.artifact_id;
        TriPiBatchInfo bb;
        CHECK(tripi_batch_create(st, &breq, &bb, NULL, ebuf, sizeof(ebuf)) == TRIPI_ART_OK);

        /* 4 batch workers (2 per batch, 4 KiB JSON responses -> ~200 KiB JSONL assembled off-mutex)
         * + 2 concurrent unrelated tenants doing upload/get/batch_get/delete simultaneously! */
        pthread_t bth[4], oth[2];
        HeavyBatchWorkerArg bargs[4];
        for (int i = 0; i < 4; i++) {
            bargs[i].st = st;
            bargs[i].batch_id = (i < 2) ? ba.batch_id : bb.batch_id;
            bargs[i].mb = mb;
            bargs[i].resp_pad_len = 4096u;
            bargs[i].errors = 0;
            CHECK(pthread_create(&bth[i], NULL, d4_heavy_batch_worker, &bargs[i]) == 0);
        }
        ConcurrentTenantArg oargs[2];
        for (int i = 0; i < 2; i++) {
            oargs[i].st = st;
            oargs[i].batch_id = (i == 0) ? ba.batch_id : bb.batch_id;
            oargs[i].batch_owner = (i == 0) ? alice : bob;
            oargs[i].tid = i;
            oargs[i].errors = 0;
            CHECK(pthread_create(&oth[i], NULL, d4_concurrent_other_tenant, &oargs[i]) == 0);
        }
        for (int i = 0; i < 4; i++) {
            pthread_join(bth[i], NULL);
            CHECK(bargs[i].errors == 0);
        }
        for (int i = 0; i < 2; i++) {
            pthread_join(oth[i], NULL);
            CHECK(oargs[i].errors == 0);
        }

        /* Verify both batches completed with exact ascending custom_id order */
        for (int bidx = 0; bidx < 2; bidx++) {
            const TriPiAuthPrincipal *own = (bidx == 0) ? &alice : &bob;
            const char *bid = (bidx == 0) ? ba.batch_id : bb.batch_id;
            TriPiBatchInfo fin;
            CHECK(tripi_batch_get(st, own, bid, &fin, ebuf, sizeof(ebuf)) == TRIPI_ART_OK);
            CHECK(fin.status == TRIPI_BATCH_STATUS_COMPLETED && fin.counts.completed == 48u);
            uint8_t *ob = NULL;
            size_t olen = 0u;
            CHECK(tripi_artifact_read_all(st, own, fin.output_file_id, 0u, &ob, &olen,
                                          NULL, ebuf, sizeof(ebuf)) == TRIPI_ART_OK);
            const char *cur_pos = (const char *)ob;
            for (int i = 0; i < 48; i++) {
                char needle[32];
                snprintf(needle, sizeof(needle), "\"custom_id\":\"om-%03d\"", i);
                const char *fnd = strstr(cur_pos, needle);
                CHECK(fnd != NULL);
                cur_pos = fnd + strlen(needle);
            }
            free(ob);
        }

        tripi_artifact_store_close(st);
    }

    printf("  [PASS] test_d4_phase2d_hardening\n");
    return 0;
}

#ifdef TRIPI_MFETCH_MAX_ANIM_FRAMES
/* ============================================================================
 * D6 Phase 2c Hardening Suite: 15. User-Agent CTL Check, Length-Bounded
 *                                  Response Header Parser, Bounded/Cancellable
 *                                  DNS Resolver, TOCTOU-Free Local FD Guard,
 *                                  and GIF/WebP/PNG Metadata Bomb Caps
 * ============================================================================ */

static int slow_resolve_mock(const char *host, uint16_t port,
                             TriPiMediaResolvedAddr *out_addrs,
                             size_t max_addrs, size_t *out_count, void *ctx) {
    (void)host; (void)port;
    int sleep_ms = ctx ? *(const int *)ctx : 200;
    usleep((useconds_t)sleep_ms * 1000u);
    if (max_addrs > 0u) {
        out_addrs[0].family = AF_INET;
        snprintf(out_addrs[0].ip_str, sizeof(out_addrs[0].ip_str), "93.184.216.34");
        *out_count = 1u;
    } else {
        *out_count = 0u;
    }
    return 0;
}

static int fast_resolve_mock(const char *host, uint16_t port,
                             TriPiMediaResolvedAddr *out_addrs,
                             size_t max_addrs, size_t *out_count, void *ctx) {
    (void)host; (void)port; (void)ctx;
    if (max_addrs > 0u) {
        out_addrs[0].family = AF_INET;
        snprintf(out_addrs[0].ip_str, sizeof(out_addrs[0].ip_str), "93.184.216.34");
        *out_count = 1u;
        return 0;
    }
    return -1;
}

static int test_d6_phase2c_hardening(const char *root) {
    char ebuf[256];

    /* 1. User-Agent CR/LF/CTL/length validation */
    {
        TriPiMediaFetchConfig cfg;
        tripi_media_fetch_config_default(&cfg);
        cfg.enabled = true;
        cfg.allowed_origins[0] = "https://cdn.example.com";
        cfg.n_allowed_origins = 1u;

        cfg.user_agent = "TriPi/1.0\r\nX-Injected: evil";
        CHECK(tripi_media_fetch_config_validate(&cfg, ebuf, sizeof(ebuf)) == TRIPI_MFETCH_ERR_INVALID_CONFIG);
        cfg.user_agent = "TriPi/1.0\nEvil";
        CHECK(tripi_media_fetch_config_validate(&cfg, ebuf, sizeof(ebuf)) == TRIPI_MFETCH_ERR_INVALID_CONFIG);
        cfg.user_agent = "TriPi/\x07""1.0";
        CHECK(tripi_media_fetch_config_validate(&cfg, ebuf, sizeof(ebuf)) == TRIPI_MFETCH_ERR_INVALID_CONFIG);
        char long_ua[140];
        memset(long_ua, 'A', 130u);
        long_ua[130] = '\0';
        cfg.user_agent = long_ua;
        CHECK(tripi_media_fetch_config_validate(&cfg, ebuf, sizeof(ebuf)) == TRIPI_MFETCH_ERR_INVALID_CONFIG);

        cfg.user_agent = "TriPi-MediaFetch/1.20";
        CHECK(tripi_media_fetch_config_validate(&cfg, ebuf, sizeof(ebuf)) == TRIPI_MFETCH_OK);
    }

    /* 2. Strict length-bounded HTTP/1.x response header parser */
    {
        TriPiMediaHopResponse resp;
        bool is_chunked = false;

        const char *ok_cl =
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: image/png\r\n"
            "Content-Length: 42\r\n"
            "\r\n";
        CHECK(tripi_media_fetch_parse_response_headers(
                  (const uint8_t *)ok_cl, strlen(ok_cl), &resp, &is_chunked, ebuf, sizeof(ebuf))
              == TRIPI_MFETCH_OK);
        CHECK(resp.http_status == 200 && resp.has_content_length && resp.content_length == 42u && !is_chunked);

        const char *ok_te =
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: image/png\r\n"
            "Transfer-Encoding: chunked\r\n"
            "\r\n";
        CHECK(tripi_media_fetch_parse_response_headers(
                  (const uint8_t *)ok_te, strlen(ok_te), &resp, &is_chunked, ebuf, sizeof(ebuf))
              == TRIPI_MFETCH_OK);
        CHECK(resp.http_status == 200 && !resp.has_content_length && is_chunked);

        /* Embedded NUL */
        const uint8_t nul_hdr[] = "HTTP/1.1 200 OK\r\nContent-Type: image/png\0evil\r\n\r\n";
        CHECK(tripi_media_fetch_parse_response_headers(
                  nul_hdr, sizeof(nul_hdr) - 1u, &resp, &is_chunked, ebuf, sizeof(ebuf))
              != TRIPI_MFETCH_OK);

        /* Duplicate Content-Length, non-standard TE, CL+TE ambiguity, obs-fold, bare LF */
        static const char *const kBadHdrs[] = {
            "HTTP/1.1 200 OK\r\nContent-Length: 10\r\nContent-Length: 10\r\n\r\n",
            "HTTP/1.1 200 OK\r\nTransfer-Encoding: gzip, chunked\r\n\r\n",
            "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nTransfer-Encoding: chunked\r\n\r\n",
            "HTTP/1.1 200 OK\r\nContent-Length: 10\r\nTransfer-Encoding: chunked\r\n\r\n",
            "HTTP/1.1 200 OK\r\nContent-Type : image/png\r\n\r\n",
            "HTTP/1.1 200 OK\r\nContent-Type: image/png\r\n folded\r\n\r\n",
            "HTTP/1.1 200 OK\nContent-Length: 10\n\n",
            "HTTP/1.1 302 Found\r\nLocation: /a\r\nLocation: /b\r\n\r\n",
        };
        for (size_t i = 0u; i < sizeof(kBadHdrs) / sizeof(kBadHdrs[0]); i++) {
            CHECK(tripi_media_fetch_parse_response_headers(
                      (const uint8_t *)kBadHdrs[i], strlen(kBadHdrs[i]),
                      &resp, &is_chunked, ebuf, sizeof(ebuf)) != TRIPI_MFETCH_OK);
        }
    }

    /* 3. Timeout-bounded and cancellable DNS resolution (TSan & LSan clean!) */
    {
        TriPiMediaResolvedAddr addrs[4];
        size_t n_addrs = 0u;
        CHECK(tripi_media_fetch_resolve_bounded("cdn.example.com", 443u, 1000u, NULL,
                                                fast_resolve_mock, NULL, addrs, 4u, &n_addrs,
                                                ebuf, sizeof(ebuf)) == TRIPI_MFETCH_OK);
        CHECK(n_addrs == 1u && strcmp(addrs[0].ip_str, "93.184.216.34") == 0);

        int slow_ms = 250;
        CHECK(tripi_media_fetch_resolve_bounded("slow.example.com", 443u, 25u, NULL,
                                                slow_resolve_mock, &slow_ms, addrs, 4u, &n_addrs,
                                                ebuf, sizeof(ebuf)) == TRIPI_MFETCH_ERR_TIMEOUT);

        TriPiMediaCancelToken ctok;
        tripi_media_cancel_init(&ctok);
        pthread_t cth;
        CHECK(pthread_create(&cth, NULL, cancel_thread_fn, &ctok) == 0);
        CHECK(tripi_media_fetch_resolve_bounded("cancel.example.com", 443u, 2000u, &ctok,
                                                slow_resolve_mock, &slow_ms, addrs, 4u, &n_addrs,
                                                ebuf, sizeof(ebuf)) == TRIPI_MFETCH_ERR_CANCELLED);
        pthread_join(cth, NULL);
        /* Give detached helper thread time to finish cleanly before LSan exit check */
        usleep(300000);
    }

    /* 4. TOCTOU-free tripi_media_fetch_open_local_guarded() */
    {
        char lroot[512], out_dir[512], sub_dir[580];
        char ok_file[640], outside_file[640], sym_file[640], sym_dir[640], fifo_file[640];
        snprintf(lroot, sizeof(lroot), "%s/p2c_local_root", root);
        snprintf(out_dir, sizeof(out_dir), "%s/p2c_outside", root);
        snprintf(sub_dir, sizeof(sub_dir), "%s/sub", lroot);
        CHECK(mkdir(lroot, 0700) == 0);
        CHECK(mkdir(out_dir, 0700) == 0);
        CHECK(mkdir(sub_dir, 0700) == 0);

        snprintf(ok_file, sizeof(ok_file), "%s/good.png", sub_dir);
        snprintf(outside_file, sizeof(outside_file), "%s/secret.png", out_dir);
        snprintf(sym_file, sizeof(sym_file), "%s/sym.png", lroot);
        snprintf(sym_dir, sizeof(sym_dir), "%s/symdir", lroot);
        snprintf(fifo_file, sizeof(fifo_file), "%s/pipe.png", lroot);

        int fd = open(ok_file, O_WRONLY | O_CREAT | O_TRUNC, 0600);
        CHECK(fd >= 0); CHECK(write(fd, "PNGDATA", 7u) == 7); close(fd);
        fd = open(outside_file, O_WRONLY | O_CREAT | O_TRUNC, 0600);
        CHECK(fd >= 0); CHECK(write(fd, "SECRET!", 7u) == 7); close(fd);
        CHECK(symlink(outside_file, sym_file) == 0);
        CHECK(symlink(out_dir, sym_dir) == 0);
        CHECK(mkfifo(fifo_file, 0600) == 0);

        TriPiMediaFetchConfig cfg;
        tripi_media_fetch_config_default(&cfg);
        cfg.allow_network_local_paths = true;
        cfg.allowed_local_roots[0] = lroot;
        cfg.n_allowed_local_roots = 1u;
        TriPiMediaFetcher *f = tripi_media_fetcher_create(&cfg, NULL, ebuf, sizeof(ebuf));
        CHECK(f != NULL);

        int gfd = -1;
        char canon[PATH_MAX];
        CHECK(tripi_media_fetch_open_local_guarded(f, ok_file, TRIPI_MEDIA_CLIENT_NETWORK_HTTP,
                                                   &gfd, canon, sizeof(canon), ebuf, sizeof(ebuf))
              == TRIPI_MFETCH_OK);
        CHECK(gfd >= 0);
        char rbuf[16];
        ssize_t rn = read(gfd, rbuf, sizeof(rbuf));
        close(gfd);
        CHECK(rn == 7 && memcmp(rbuf, "PNGDATA", 7u) == 0);

        /* Leaf symlink, intermediate symlink dir, FIFO, directory, and .. escape ALL denied */
        char sym_target[700], trav_target[700];
        snprintf(sym_target, sizeof(sym_target), "%s/secret.png", sym_dir);
        snprintf(trav_target, sizeof(trav_target), "%s/../p2c_outside/secret.png", lroot);
        const char *denied[] = { sym_file, sym_target, fifo_file, sub_dir, trav_target };
        for (size_t i = 0u; i < sizeof(denied) / sizeof(denied[0]); i++) {
            gfd = 123;
            CHECK(tripi_media_fetch_open_local_guarded(f, denied[i], TRIPI_MEDIA_CLIENT_NETWORK_HTTP,
                                                       &gfd, canon, sizeof(canon), ebuf, sizeof(ebuf))
                  == TRIPI_MFETCH_ERR_LOCAL_PATH_DENIED);
            CHECK(gfd == -1);
        }
        tripi_media_fetcher_destroy(f);
    }

    /* 5. Pixel-bomb & metadata-bomb checks (animated GIF, WebP VP8X mismatch, PNG zTXt) */
    {
        TriPiMediaImageMeta meta;

        /* 5a. Animated GIF with 257 image descriptors (> TRIPI_MFETCH_MAX_ANIM_FRAMES = 256) */
        size_t n_frames = TRIPI_MFETCH_MAX_ANIM_FRAMES + 1u;
        size_t gif_cap = 13u + n_frames * 12u + 1u;
        uint8_t *gif = (uint8_t *)calloc(1u, gif_cap);
        CHECK(gif != NULL);
        size_t gp = 0u;
        memcpy(gif, "GIF89a", 6u); gp = 6u;
        gif[gp++] = 16u; gif[gp++] = 0u; /* w = 16 */
        gif[gp++] = 16u; gif[gp++] = 0u; /* h = 16 */
        gif[gp++] = 0u; gif[gp++] = 0u; gif[gp++] = 0u; /* no GCT */
        for (size_t fi = 0u; fi < n_frames; fi++) {
            gif[gp++] = 0x2Cu; /* Image Descriptor */
            gif[gp++] = 0u; gif[gp++] = 0u; /* left */
            gif[gp++] = 0u; gif[gp++] = 0u; /* top */
            gif[gp++] = 16u; gif[gp++] = 0u; /* w */
            gif[gp++] = 16u; gif[gp++] = 0u; /* h */
            gif[gp++] = 0u; /* flags */
            gif[gp++] = 2u; /* LZW min code size */
            gif[gp++] = 0u; /* empty block terminator */
        }
        gif[gp++] = 0x3Bu; /* trailer */
        CHECK(tripi_media_fetch_inspect_image(gif, gp, "image/gif", TRIPI_MEDIA_FMT_GIF,
                                              4096u, 16777216ULL, &meta, ebuf, sizeof(ebuf))
              == TRIPI_MFETCH_ERR_PIXEL_LIMIT);
        free(gif);

        /* 5b. WebP VP8X small canvas (16x16) with oversized VP8L sub-chunk (5000x5000) */
        uint8_t wp_mis[64];
        memset(wp_mis, 0, sizeof(wp_mis));
        memcpy(wp_mis + 0u, "RIFF", 4u);
        wp_mis[4] = 38u; /* file_size - 8 */
        memcpy(wp_mis + 8u, "WEBP", 4u);
        memcpy(wp_mis + 12u, "VP8X", 4u);
        wp_mis[16] = 10u;
        wp_mis[24] = 15u; wp_mis[27] = 15u; /* 16x16 canvas */
        memcpy(wp_mis + 30u, "VP8L", 4u);
        wp_mis[34] = 8u;
        wp_mis[38] = 0x2Fu;
        uint32_t big_bits = ((5000u - 1u) & 0x3FFFu) | (((5000u - 1u) & 0x3FFFu) << 14);
        wp_mis[39] = (uint8_t)(big_bits & 0xFFu);
        wp_mis[40] = (uint8_t)((big_bits >> 8) & 0xFFu);
        wp_mis[41] = (uint8_t)((big_bits >> 16) & 0xFFu);
        wp_mis[42] = (uint8_t)((big_bits >> 24) & 0xFFu);
        TriPiMediaFetchError werr = tripi_media_fetch_inspect_image(
            wp_mis, 46u, "image/webp", TRIPI_MEDIA_FMT_WEBP,
            4096u, 4000000ULL, &meta, ebuf, sizeof(ebuf));
        CHECK(werr == TRIPI_MFETCH_ERR_PIXEL_LIMIT || werr == TRIPI_MFETCH_ERR_INVALID_MEDIA);

        /* 5c. PNG with oversized zTXt chunk (> TRIPI_MFETCH_MAX_PNG_COMP_META_CHUNK_LEN) */
        uint32_t zlen = TRIPI_MFETCH_MAX_PNG_COMP_META_CHUNK_LEN + 16u;
        size_t p_cap = 33u + 12u + zlen + 12u;
        uint8_t *png_z = (uint8_t *)calloc(1u, p_cap);
        CHECK(png_z != NULL);
        uint8_t hdr64[64];
        (void)build_test_png(hdr64, 32u, 32u);
        memcpy(png_z, hdr64, 33u); /* sig + IHDR(13) + CRC */
        size_t pp = 33u;
        png_z[pp++] = (uint8_t)(zlen >> 24);
        png_z[pp++] = (uint8_t)(zlen >> 16);
        png_z[pp++] = (uint8_t)(zlen >> 8);
        png_z[pp++] = (uint8_t)(zlen & 0xFFu);
        memcpy(png_z + pp, "zTXt", 4u); pp += 4u;
        pp += zlen + 4u; /* zTXt data + CRC */
        pp += 4u; /* IEND len 0 */
        memcpy(png_z + pp, "IEND", 4u); pp += 4u;
        pp += 4u; /* IEND CRC */
        CHECK(tripi_media_fetch_inspect_image(png_z, pp, "image/png", TRIPI_MEDIA_FMT_PNG,
                                              4096u, 4000000ULL, &meta, ebuf, sizeof(ebuf))
              == TRIPI_MFETCH_ERR_TOO_LARGE);
        free(png_z);
    }

    printf("  [PASS] test_d6_phase2c_hardening\n");
    return 0;
}
#endif

/* ============================================================================
 * D6 Phase 4.3 Hardening Suite: 16. Pre-Resolved Pinned-IP Connect Preserves
 *                                   Original URL Hostname for TLS SNI +
 *                                   SSL_set1_host() & HTTP Host Header
 * ============================================================================ */

typedef struct {
    int            listen_fd;
    uint16_t       port;
    const uint8_t *png_bytes;
    size_t         png_len;
    int            expected_conns;
    int            handled_conns;
    char           seen_hosts[4][128];
    bool           saw_auth_header;
} PinnedSniServer;

static void *pinned_sni_server_fn(void *arg) {
    PinnedSniServer *srv = (PinnedSniServer *)arg;
    for (int i = 0; i < srv->expected_conns; i++) {
        int cfd = accept(srv->listen_fd, NULL, NULL);
        if (cfd < 0) break;
        char rbuf[4096];
        size_t rlen = 0u;
        while (rlen + 1u < sizeof(rbuf)) {
            ssize_t r = recv(cfd, rbuf + rlen, sizeof(rbuf) - 1u - rlen, 0);
            if (r <= 0) break;
            rlen += (size_t)r;
            rbuf[rlen] = '\0';
            if (strstr(rbuf, "\r\n\r\n") != NULL) break;
        }
        if (strcasestr(rbuf, "\r\nAuthorization:") != NULL ||
            strcasestr(rbuf, "\r\nX-API-Key:") != NULL ||
            strcasestr(rbuf, "\r\nCookie:") != NULL ||
            strcasestr(rbuf, "\r\nX-Tenant-Id:") != NULL) {
            srv->saw_auth_header = true;
        }
        const char *h = strcasestr(rbuf, "\r\nHost:");
        if (h && i < 4) {
            h += 7;
            while (*h == ' ' || *h == '\t') h++;
            const char *eol = strstr(h, "\r\n");
            size_t hl = eol ? (size_t)(eol - h) : 0u;
            if (hl >= sizeof(srv->seen_hosts[0])) hl = sizeof(srv->seen_hosts[0]) - 1u;
            memcpy(srv->seen_hosts[i], h, hl);
            srv->seen_hosts[i][hl] = '\0';
        }
        srv->handled_conns++;

        if (strstr(rbuf, "GET /start.png ") != NULL) {
            const char *resp =
                "HTTP/1.1 302 Found\r\n"
                "Location: https://img.cdn.example.com/final.png\r\n"
                "Content-Length: 0\r\n"
                "Connection: close\r\n\r\n";
            (void)send(cfd, resp, strlen(resp), MSG_NOSIGNAL);
        } else {
            char hdr[256];
            int hn = snprintf(hdr, sizeof(hdr),
                              "HTTP/1.1 200 OK\r\n"
                              "Content-Type: image/png\r\n"
                              "Transfer-Encoding: chunked\r\n"
                              "Connection: close\r\n\r\n%zx\r\n",
                              srv->png_len);
            (void)send(cfd, hdr, (size_t)hn, MSG_NOSIGNAL);
            (void)send(cfd, srv->png_bytes, srv->png_len, MSG_NOSIGNAL);
            const char *tail = "\r\n0\r\n\r\n";
            (void)send(cfd, tail, strlen(tail), MSG_NOSIGNAL);
        }
        close(cfd);
    }
    return NULL;
}

typedef struct {
    uint16_t server_port;
    int      connect_calls;
    char     pinned_ips[4][64];
    int      pinned_families[4];
    int      tls_calls;
    char     sni_hosts[4][256];
    char     ca_paths[4][256];
    bool     fail_next_tls;
} PinnedSniHookCtx;

static int pinned_sni_resolve(const char *host, uint16_t port,
                              TriPiMediaResolvedAddr *out_addrs,
                              size_t max_addrs, size_t *out_count, void *ctx) {
    (void)port; (void)ctx;
    if (max_addrs == 0u) return -1;
    if (strcmp(host, "cdn.example.com") == 0) {
        out_addrs[0].family = AF_INET;
        snprintf(out_addrs[0].ip_str, sizeof(out_addrs[0].ip_str), "93.184.216.34");
        *out_count = 1u;
        return 0;
    }
    if (strcmp(host, "img.cdn.example.com") == 0) {
        out_addrs[0].family = AF_INET6;
        snprintf(out_addrs[0].ip_str, sizeof(out_addrs[0].ip_str),
                 "2606:2800:220:1:248:1893:25c8:1946");
        *out_count = 1u;
        return 0;
    }
    return -1;
}

static int pinned_sni_connect(const TriPiMediaResolvedAddr *pinned_addr,
                              uint16_t port, uint32_t timeout_ms,
                              const TriPiMediaCancelToken *cancel_token,
                              char *err_buf, size_t err_cap, void *ctx) {
    (void)port; (void)timeout_ms; (void)cancel_token; (void)err_buf; (void)err_cap;
    PinnedSniHookCtx *h = (PinnedSniHookCtx *)ctx;
    if (h->connect_calls < 4) {
        h->pinned_families[h->connect_calls] = pinned_addr->family;
        snprintf(h->pinned_ips[h->connect_calls], sizeof(h->pinned_ips[0]), "%s", pinned_addr->ip_str);
    }
    h->connect_calls++;

    int fd = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (fd < 0) return -1;
    struct sockaddr_in sa;
    memset(&sa, 0, sizeof(sa));
    sa.sin_family = AF_INET;
    sa.sin_port = htons(h->server_port);
    sa.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (connect(fd, (const struct sockaddr *)&sa, sizeof(sa)) != 0) {
        close(fd);
        return -1;
    }
    return fd;
}

typedef struct {
    int fd;
} MockPassthroughTlsConn;

static int pinned_sni_tls_connect(int fd, const char *sni_host, const char *ca_path,
                                  uint32_t timeout_ms, void **out_tls_conn,
                                  char *err_buf, size_t err_cap, void *ctx) {
    (void)timeout_ms;
    PinnedSniHookCtx *h = (PinnedSniHookCtx *)ctx;
    if (h->tls_calls < 4) {
        snprintf(h->sni_hosts[h->tls_calls], sizeof(h->sni_hosts[0]), "%s", sni_host ? sni_host : "");
        snprintf(h->ca_paths[h->tls_calls], sizeof(h->ca_paths[0]), "%s", ca_path ? ca_path : "");
    }
    h->tls_calls++;
    if (h->fail_next_tls) {
        h->fail_next_tls = false;
        snprintf(err_buf, err_cap, "simulated SSL_set1_host mismatch for %s", sni_host ? sni_host : "");
        return -1;
    }
    MockPassthroughTlsConn *c = (MockPassthroughTlsConn *)calloc(1u, sizeof(*c));
    if (!c) return -1;
    c->fd = fd;
    *out_tls_conn = c;
    return 0;
}

static ssize_t pinned_sni_tls_read(void *tls_conn, void *buf, size_t len, uint32_t timeout_ms) {
    MockPassthroughTlsConn *c = (MockPassthroughTlsConn *)tls_conn;
    struct pollfd pfd = { .fd = c->fd, .events = POLLIN, .revents = 0 };
    int pr = poll(&pfd, 1, (int)timeout_ms);
    if (pr == 0) { errno = EAGAIN; return -1; }
    if (pr < 0) return -1;
    return recv(c->fd, buf, len, 0);
}

static ssize_t pinned_sni_tls_write(void *tls_conn, const void *buf, size_t len, uint32_t timeout_ms) {
    MockPassthroughTlsConn *c = (MockPassthroughTlsConn *)tls_conn;
    struct pollfd pfd = { .fd = c->fd, .events = POLLOUT, .revents = 0 };
    int pr = poll(&pfd, 1, (int)timeout_ms);
    if (pr == 0) { errno = EAGAIN; return -1; }
    if (pr < 0) return -1;
    return send(c->fd, buf, len, MSG_NOSIGNAL);
}

static void pinned_sni_tls_close(void *tls_conn) {
    free(tls_conn);
}

static int test_d6_pinned_ip_sni_host_preservation(void) {
    char ebuf[256] = {0};
    uint8_t png[64];
    size_t png_len = build_test_png(png, 80u, 60u);

    int lfd = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
    CHECK(lfd >= 0);
    int opt = 1;
    (void)setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
    struct sockaddr_in sa;
    memset(&sa, 0, sizeof(sa));
    sa.sin_family = AF_INET;
    sa.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    sa.sin_port = 0;
    CHECK(bind(lfd, (const struct sockaddr *)&sa, sizeof(sa)) == 0);
    socklen_t slen = (socklen_t)sizeof(sa);
    CHECK(getsockname(lfd, (struct sockaddr *)&sa, &slen) == 0);
    CHECK(listen(lfd, 8) == 0);

    PinnedSniServer srv;
    memset(&srv, 0, sizeof(srv));
    srv.listen_fd = lfd;
    srv.port = ntohs(sa.sin_port);
    srv.png_bytes = png;
    srv.png_len = png_len;
    srv.expected_conns = 3; /* 2 hops for success + 1 TLS-fail connect */

    pthread_t sth;
    CHECK(pthread_create(&sth, NULL, pinned_sni_server_fn, &srv) == 0);

    PinnedSniHookCtx hctx;
    memset(&hctx, 0, sizeof(hctx));
    hctx.server_port = srv.port;

    TriPiMediaFetchConfig cfg;
    tripi_media_fetch_config_default(&cfg);
    cfg.enabled = true;
    cfg.allowed_origins[0] = "https://cdn.example.com";
    cfg.allowed_origins[1] = "https://*.cdn.example.com";
    cfg.n_allowed_origins = 2u;
    cfg.ca_bundle_path = "/etc/ssl/test-ca.pem";
    cfg.hooks.resolve_fn        = pinned_sni_resolve;
    cfg.hooks.transport_fn      = NULL; /* Exercise REAL built-in pinned-IP HTTP/1.1 transport! */
    cfg.hooks.connect_pinned_fn = pinned_sni_connect;
    cfg.hooks.tls_ops.connect_verified = pinned_sni_tls_connect;
    cfg.hooks.tls_ops.read             = pinned_sni_tls_read;
    cfg.hooks.tls_ops.write            = pinned_sni_tls_write;
    cfg.hooks.tls_ops.close            = pinned_sni_tls_close;
    cfg.hooks.tls_ops.ctx              = &hctx;
    cfg.hooks.ctx                      = &hctx;

    TriPiMediaFetcher *f = tripi_media_fetcher_create(&cfg, NULL, ebuf, sizeof(ebuf));
    CHECK(f != NULL);

    const TriPiMediaHeader sensitive[] = {
        { "Authorization", "Bearer never-forward" },
        { "X-API-Key",     "secret-key" },
        { "Cookie",        "sid=secret" },
        { "X-Tenant-Id",   "tenant-1" },
    };
    TriPiMediaFetchRequest req;
    memset(&req, 0, sizeof(req));
    req.url = "https://cdn.example.com/start.png";
    req.client_source = TRIPI_MEDIA_CLIENT_NETWORK_HTTP;
    req.caller_headers = sensitive;
    req.n_caller_headers = sizeof(sensitive) / sizeof(sensitive[0]);

    TriPiMediaFetchResult res;
    CHECK(tripi_media_fetch(f, &req, &res, ebuf, sizeof(ebuf)) == TRIPI_MFETCH_OK);
    CHECK(res.hops_followed == 1u);
    CHECK(res.len == png_len && memcmp(res.bytes, png, png_len) == 0);
    CHECK(res.meta.width == 80u && res.meta.height == 60u);
    tripi_media_fetch_result_free(&res);

    /* Verify BOTH hops pinned the resolved IP at TCP connect AND preserved the ORIGINAL
     * URL hostname for TLS SNI + SSL_set1_host() AND HTTP Host header! */
    CHECK(hctx.connect_calls == 2 && hctx.tls_calls == 2);
    CHECK(strcmp(hctx.pinned_ips[0], "93.184.216.34") == 0);
    CHECK(strcmp(hctx.sni_hosts[0],  "cdn.example.com") == 0);
    CHECK(strcmp(hctx.ca_paths[0],   "/etc/ssl/test-ca.pem") == 0);
    CHECK(strcmp(hctx.pinned_ips[1], "2606:2800:220:1:248:1893:25c8:1946") == 0);
    CHECK(strcmp(hctx.sni_hosts[1],  "img.cdn.example.com") == 0);
    CHECK(strcmp(srv.seen_hosts[0],  "cdn.example.com") == 0);
    CHECK(strcmp(srv.seen_hosts[1],  "img.cdn.example.com") == 0);
    CHECK(!srv.saw_auth_header);

    /* Verify TLS cert/hostname mismatch fails closed cleanly with TRIPI_MFETCH_ERR_TRANSPORT */
    hctx.fail_next_tls = true;
    CHECK(tripi_media_fetch(f, &req, &res, ebuf, sizeof(ebuf)) == TRIPI_MFETCH_ERR_TRANSPORT);
    CHECK(strstr(ebuf, "cdn.example.com") != NULL);

    tripi_media_fetcher_destroy(f);
    pthread_join(sth, NULL);
    close(lfd);
    printf("  [PASS] test_d6_pinned_ip_sni_host_preservation\n");
    return 0;
}

typedef struct {
    pthread_mutex_t mu;
    pthread_cond_t  cv;
    int             entered;
    int             exited;
    bool            release;
} DnsCapGate;

static int dns_cap_blocking_resolve(const char *host, uint16_t port,
                                    TriPiMediaResolvedAddr *out_addrs,
                                    size_t max_addrs, size_t *out_count, void *ctx) {
    (void)host; (void)port;
    DnsCapGate *g = (DnsCapGate *)ctx;
    pthread_mutex_lock(&g->mu);
    g->entered++;
    pthread_cond_broadcast(&g->cv);
    while (!g->release) {
        pthread_cond_wait(&g->cv, &g->mu);
    }
    if (max_addrs > 0u) {
        out_addrs[0].family = AF_INET;
        snprintf(out_addrs[0].ip_str, sizeof(out_addrs[0].ip_str), "93.184.216.34");
        *out_count = 1u;
    } else {
        *out_count = 0u;
    }
    g->exited++;
    pthread_cond_broadcast(&g->cv);
    pthread_mutex_unlock(&g->mu);
    return 0;
}

static int dns_cap_fast_resolve(const char *host, uint16_t port,
                                TriPiMediaResolvedAddr *out_addrs,
                                size_t max_addrs, size_t *out_count, void *ctx) {
    (void)host; (void)port; (void)ctx;
    if (max_addrs == 0u) return -1;
    out_addrs[0].family = AF_INET;
    snprintf(out_addrs[0].ip_str, sizeof(out_addrs[0].ip_str), "93.184.216.34");
    *out_count = 1u;
    return 0;
}

typedef struct {
    DnsCapGate           *gate;
    TriPiMediaFetchError  rc;
    size_t                n_addrs;
    char                  ip[64];
    char                  err[256];
} DnsCapCallerArg;

static void *dns_cap_caller_fn(void *arg) {
    DnsCapCallerArg *ca = (DnsCapCallerArg *)arg;
    TriPiMediaResolvedAddr addrs[4];
    memset(addrs, 0, sizeof(addrs));
    ca->rc = tripi_media_fetch_resolve_bounded("blocked.example.com", 443u, 5000u, NULL,
                                               dns_cap_blocking_resolve, ca->gate,
                                               addrs, 4u, &ca->n_addrs,
                                               ca->err, sizeof(ca->err));
    if (ca->rc == TRIPI_MFETCH_OK && ca->n_addrs > 0u) {
        snprintf(ca->ip, sizeof(ca->ip), "%s", addrs[0].ip_str);
    }
    return NULL;
}

static int test_d6_dns_inflight_thread_cap(void) {
    enum { CAP = 16 };
    DnsCapGate gate;
    memset(&gate, 0, sizeof(gate));
    CHECK(pthread_mutex_init(&gate.mu, NULL) == 0);
    CHECK(pthread_cond_init(&gate.cv, NULL) == 0);

    pthread_t callers[CAP];
    DnsCapCallerArg args[CAP];
    for (int i = 0; i < CAP; i++) {
        memset(&args[i], 0, sizeof(args[i]));
        args[i].gate = &gate;
        CHECK(pthread_create(&callers[i], NULL, dns_cap_caller_fn, &args[i]) == 0);
    }

    /* Wait deterministically until all 16 DNS worker threads are blocked inside callback */
    pthread_mutex_lock(&gate.mu);
    while (gate.entered < CAP) {
        pthread_cond_wait(&gate.cv, &gate.mu);
    }
    pthread_mutex_unlock(&gate.mu);

    /* 17th concurrent resolve MUST fail fast without spawning a 17th thread! */
    struct timespec t0, t1;
    CHECK(clock_gettime(CLOCK_MONOTONIC, &t0) == 0);
    TriPiMediaResolvedAddr addrs[4];
    size_t n_addrs = 0u;
    char ebuf[256] = {0};
    TriPiMediaFetchError cap_rc = tripi_media_fetch_resolve_bounded(
        "overflow.example.com", 443u, 5000u, NULL,
        dns_cap_blocking_resolve, &gate, addrs, 4u, &n_addrs, ebuf, sizeof(ebuf));
    CHECK(clock_gettime(CLOCK_MONOTONIC, &t1) == 0);
    double elapsed_ms = ((double)(t1.tv_sec - t0.tv_sec) * 1000.0) +
                        ((double)(t1.tv_nsec - t0.tv_nsec) * 1e-6);

    CHECK(cap_rc == TRIPI_MFETCH_ERR_TIMEOUT);
    CHECK(elapsed_ms < 1000.0);
    CHECK(strstr(ebuf, "concurrency limit") != NULL);

    pthread_mutex_lock(&gate.mu);
    CHECK(gate.entered == CAP);
    gate.release = true;
    pthread_cond_broadcast(&gate.cv);
    pthread_mutex_unlock(&gate.mu);

    for (int i = 0; i < CAP; i++) {
        CHECK(pthread_join(callers[i], NULL) == 0);
        CHECK(args[i].rc == TRIPI_MFETCH_OK);
        CHECK(args[i].n_addrs == 1u && strcmp(args[i].ip, "93.184.216.34") == 0);
    }

    pthread_mutex_lock(&gate.mu);
    while (gate.exited < CAP) {
        pthread_cond_wait(&gate.cv, &gate.mu);
    }
    pthread_mutex_unlock(&gate.mu);

    /* Pool recovers cleanly once blocked resolvers unblock and exit */
    TriPiMediaFetchError rec_rc = TRIPI_MFETCH_ERR_TIMEOUT;
    for (int tries = 0; tries < 250; tries++) {
        n_addrs = 0u;
        ebuf[0] = '\0';
        rec_rc = tripi_media_fetch_resolve_bounded("recover.example.com", 443u, 1000u, NULL,
                                                   dns_cap_fast_resolve, NULL,
                                                   addrs, 4u, &n_addrs, ebuf, sizeof(ebuf));
        if (rec_rc == TRIPI_MFETCH_OK) break;
        usleep(2000);
    }
    CHECK(rec_rc == TRIPI_MFETCH_OK);
    CHECK(n_addrs == 1u && strcmp(addrs[0].ip_str, "93.184.216.34") == 0);

    pthread_cond_destroy(&gate.cv);
    pthread_mutex_destroy(&gate.mu);
    printf("  [PASS] test_d6_dns_inflight_thread_cap\n");
    return 0;
}

/* ============================================================================
 * Main Test Runner
 * ============================================================================ */

int main(void) {
    char root[256];
    snprintf(root, sizeof(root), "/tmp/tripi_d4_d6_test_%d", (int)getpid());
    rm_rf(root);
    if (mkdir(root, 0700) != 0) {
        fprintf(stderr, "failed creating temp root %s: %s\n", root, strerror(errno));
        return 1;
    }

    printf("Running D4 + D6 unit suite (root=%s)...\n", root);
    int rc = 0;
    if (rc == 0) rc = test_d4_dir_separation_and_opaque_ids(root);
    if (rc == 0) rc = test_d4_tenant_isolation(root);
    if (rc == 0) rc = test_d4_active_download_expiry_pinning(root);
    if (rc == 0) rc = test_d4_partial_quota_and_disk_full(root);
    if (rc == 0) rc = test_d4_restart_crash_recovery(root);
    if (rc == 0) rc = test_d4_image_url_and_previews(root);
    if (rc == 0) rc = test_d4_batches_full_lifecycle(root);
    if (rc == 0) rc = test_d4_concurrent_tsan(root);
    if (rc == 0) rc = test_d6_default_off_and_ssrf_ips();
    if (rc == 0) rc = test_d6_redirects_ssrf_and_credentials();
    if (rc == 0) rc = test_d6_local_path_guard(root);
    if (rc == 0) rc = test_d6_limits_bombs_mime_cancel_and_valid();
    if (rc == 0) rc = test_d4_d6_regression_gates(root);
    if (rc == 0) rc = test_d4_phase2d_hardening(root);
#ifdef TRIPI_MFETCH_MAX_ANIM_FRAMES
    if (rc == 0) rc = test_d6_phase2c_hardening(root);
#endif
    if (rc == 0) rc = test_d6_pinned_ip_sni_host_preservation();
    if (rc == 0) rc = test_d6_dns_inflight_thread_cap();

    rm_rf(root);
    if (rc == 0) {
#ifdef TRIPI_MFETCH_MAX_ANIM_FRAMES
        printf("ALL 17 D4+D6 TEST SUITES PASSED!\n");
#else
        printf("ALL 16 D4+D6 TEST SUITES PASSED!\n");
#endif
    }
    return rc;
}
