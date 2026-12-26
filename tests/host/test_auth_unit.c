/*
 * test_auth_unit.c - Comprehensive Host ASan+UBSan+LSan + TSan Unit & Integration
 *                    Suite for H2 (tripi_auth.{h,c} + H1 pre-body hook).
 *
 * Covers:
 *   1. Strict JSON config validation (plaintext rejection, duplicate/malformed/low-entropy
 *      digests, inconsistent limits per tenant, >64 and 0 keys, unknown/duplicate/NUL/trailing
 *      fields, file loading, mutually exclusive --auth-config vs --api-key & env precedence).
 *   2. Constant-time 64-slot digest matching & credential redaction (no raw secret leakage).
 *   3. Canonical Authorization: Bearer and x-api-key header parsing, normalization, and
 *      rejection of empty/malformed/conflicting/oversized/duplicated credentials.
 *   4. Configurable CORS preflight allow/deny (origins, methods, headers, credentials, max-age).
 *   5. Complete 401/403/503 access policy matrix (including legacy key denied admin!).
 *   6. Live H1 TriPiHttpRouter + TriPiHttpConn socketpair pre-body authz integration.
 *   7. Tenant spoof rejection (X-Tenant-Id, X-TriPi-Tenant, JSON body) & legacy parity.
 *   8. Scoped-mode recall/tool-archive/MCP denial (403) & startup --recall-auto check.
 *   9. Shared per-tenant quotas across multiple keys, monotonic 60s window reset,
 *      partial generation reconciliation, window-rollover safety, control-op usability
 *      during saturation, zero-release-before-acquire, exact-once release, and
 *      multi-threaded TSan race stress tests.
 */
#define _GNU_SOURCE

#include <assert.h>
#include <errno.h>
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
#include "tripi_server_http.h"

static int g_tests_run = 0;

#define CHECK(cond) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        exit(1); \
    } \
} while (0)

#define CHECK_EQ_INT(a, b) do { \
    int _a = (int)(a), _b = (int)(b); \
    if (_a != _b) { \
        fprintf(stderr, "FAIL %s:%d: %s == %d, expected %d\n", __FILE__, __LINE__, #a, _a, _b); \
        exit(1); \
    } \
} while (0)

#define CHECK_EQ_U64(a, b) do { \
    uint64_t _a = (uint64_t)(a), _b = (uint64_t)(b); \
    if (_a != _b) { \
        fprintf(stderr, "FAIL %s:%d: %s == %" PRIu64 ", expected %" PRIu64 "\n", \
                __FILE__, __LINE__, #a, _a, _b); \
        exit(1); \
    } \
} while (0)

#define CHECK_STREQ(a, b) do { \
    const char *_a = (a), *_b = (b); \
    if (!_a || !_b || strcmp(_a, _b) != 0) { \
        fprintf(stderr, "FAIL %s:%d: '%s' != '%s'\n", __FILE__, __LINE__, \
                _a ? _a : "(null)", _b ? _b : "(null)"); \
        exit(1); \
    } \
} while (0)

static void sha256_str_hex(const char *s, char out[TRIPI_SHA256_HEX]) {
    tripi_sha256_bytes_hex(s, strlen(s), out);
}

/* Thread-safe deterministic fake monotonic clock for window-reset & Retry-After tests */
typedef struct {
    pthread_mutex_t mu;
    double          now_sec;
} FakeClock;

static double fake_clock_fn(void *ctx) {
    FakeClock *fc = (FakeClock *)ctx;
    pthread_mutex_lock(&fc->mu);
    double v = fc->now_sec;
    pthread_mutex_unlock(&fc->mu);
    return v;
}

static void fake_clock_set(FakeClock *fc, double v) {
    pthread_mutex_lock(&fc->mu);
    fc->now_sec = v;
    pthread_mutex_unlock(&fc->mu);
}

static void fake_clock_advance(FakeClock *fc, double delta) {
    pthread_mutex_lock(&fc->mu);
    fc->now_sec += delta;
    pthread_mutex_unlock(&fc->mu);
}

static TriPiHttpReq make_req(const char *method, const char *path,
                             const char *bearer_tok, const char *api_key_tok,
                             const char *tenant_hdr) {
    TriPiHttpReq req;
    memset(&req, 0, sizeof(req));
    snprintf(req.method, sizeof(req.method), "%s", method ? method : "GET");
    snprintf(req.path, sizeof(req.path), "%s", path ? path : "/");
    req.http_major = 1;
    req.http_minor = 1;
    if (bearer_tok) {
        req.has_auth_hdr = true;
        snprintf(req.auth, sizeof(req.auth), "Bearer %s", bearer_tok);
    }
    if (api_key_tok) {
        req.has_api_key_hdr = true;
        snprintf(req.api_key_hdr, sizeof(req.api_key_hdr), "%s", api_key_tok);
    }
    if (tenant_hdr) {
        req.has_tenant_hdr = true;
        snprintf(req.tenant_hdr, sizeof(req.tenant_hdr), "%s", tenant_hdr);
    }
    return req;
}

/* ============================================================================
 * 1. Strict Configuration Validation
 * ============================================================================ */
static void test_strict_config_validation(void) {
    char h1[TRIPI_SHA256_HEX], h2[TRIPI_SHA256_HEX], h3[TRIPI_SHA256_HEX];
    sha256_str_hex("tok-acme-primary-high-entropy-9f8e7d", h1);
    sha256_str_hex("tok-acme-secondary-high-entropy-1a2b3c", h2);
    sha256_str_hex("tok-beta-admin-high-entropy-55aa99", h3);

    char cfg[4096];
    char err[256];
    TriPiAuth auth = {0};

    /* Valid 2-key shared-tenant + 1 admin-tenant config */
    snprintf(cfg, sizeof(cfg),
        "{"
        "  \"version\": 1,"
        "  \"admin_enabled\": true,"
        "  \"cors\": {"
        "    \"allowed_origins\": [\"https://app.example.com\", \"http://127.0.0.1:3000\"],"
        "    \"allowed_methods\": [\"GET\", \"POST\", \"OPTIONS\"],"
        "    \"allowed_headers\": [\"Authorization\", \"Content-Type\", \"X-TriPi-Tenant\"],"
        "    \"allow_credentials\": true,"
        "    \"max_age_seconds\": 300"
        "  },"
        "  \"keys\": ["
        "    {\"key_id\":\"acme-1\",\"key_sha256\":\"%s\",\"tenant_id\":\"acme\","
        "     \"scopes\":[\"inference\"],\"rpm\":60,\"max_concurrent\":2,\"tpm\":10000},"
        "    {\"key_id\":\"acme-2\",\"key_sha256\":\"%s\",\"tenant_id\":\"acme\","
        "     \"scopes\":[\"inference\",\"metrics\"],\"rpm\":60,\"max_concurrent\":2,\"tpm\":10000},"
        "    {\"key_sha256\":\"%s\",\"tenant_id\":\"ops.admin-1\","
        "     \"scopes\":[\"admin\",\"metrics\"],\"rpm\":30,\"max_concurrent\":4,\"tpm\":5000}"
        "  ]"
        "}", h1, h2, h3);

    CHECK_EQ_INT(tripi_auth_init_from_json(&auth, cfg, strlen(cfg), err, sizeof(err)), 0);
    CHECK_EQ_INT(tripi_auth_mode(&auth), TRIPI_AUTH_MODE_SCOPED);
    CHECK(tripi_auth_admin_enabled(&auth));
    CHECK_EQ_U64(tripi_auth_key_count(&auth), 3);
    CHECK_EQ_U64(tripi_auth_tenant_count(&auth), 2);
    tripi_auth_destroy(&auth);
    /* Repeated destroy is safe */
    tripi_auth_destroy(&auth);

    /* Reject plaintext credential fields at key level and root level */
    const char *plaintext_fields[] = { "key", "api_key", "secret", "token", "password", "bearer" };
    for (size_t i = 0; i < sizeof(plaintext_fields) / sizeof(plaintext_fields[0]); i++) {
        snprintf(cfg, sizeof(cfg),
            "{\"keys\":[{\"%s\":\"raw-secret\",\"key_sha256\":\"%s\",\"tenant_id\":\"acme\","
            "\"scopes\":[\"inference\"],\"rpm\":10,\"max_concurrent\":1,\"tpm\":1000}]}",
            plaintext_fields[i], h1);
        CHECK(tripi_auth_init_from_json(&auth, cfg, strlen(cfg), err, sizeof(err)) != 0);
        CHECK(strstr(err, "plaintext") != NULL);

        snprintf(cfg, sizeof(cfg),
            "{\"%s\":\"raw-secret\",\"keys\":[{\"key_sha256\":\"%s\",\"tenant_id\":\"acme\","
            "\"scopes\":[\"inference\"],\"rpm\":10,\"max_concurrent\":1,\"tpm\":1000}]}",
            plaintext_fields[i], h1);
        CHECK(tripi_auth_init_from_json(&auth, cfg, strlen(cfg), err, sizeof(err)) != 0);
        CHECK(strstr(err, "plaintext") != NULL);
    }

    /* Reject malformed, short, long, non-hex, all-zero, low-entropy, and SHA256("") digests */
    const char *bad_digests[] = {
        "",
        "abcd",
        "0000000000000000000000000000000000000000000000000000000000000000", /* all zero */
        "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef", /* repeating 8-byte pattern */
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855", /* SHA-256("") */
        "zzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzz", /* non-hex */
        "0x0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcd", /* 0x prefix */
    };
    for (size_t i = 0; i < sizeof(bad_digests) / sizeof(bad_digests[0]); i++) {
        snprintf(cfg, sizeof(cfg),
            "{\"keys\":[{\"key_sha256\":\"%s\",\"tenant_id\":\"acme\","
            "\"scopes\":[\"inference\"],\"rpm\":10,\"max_concurrent\":1,\"tpm\":1000}]}",
            bad_digests[i]);
        CHECK(tripi_auth_init_from_json(&auth, cfg, strlen(cfg), err, sizeof(err)) != 0);
    }

    /* Reject duplicate key_sha256 (including case variant) */
    char h1_upper[TRIPI_SHA256_HEX];
    for (size_t i = 0; i < 64; i++) {
        h1_upper[i] = (h1[i] >= 'a' && h1[i] <= 'f') ? (char)(h1[i] - 'a' + 'A') : h1[i];
    }
    h1_upper[64] = '\0';
    snprintf(cfg, sizeof(cfg),
        "{\"keys\":["
        "  {\"key_sha256\":\"%s\",\"tenant_id\":\"acme\",\"scopes\":[\"inference\"],\"rpm\":10,\"max_concurrent\":1,\"tpm\":1000},"
        "  {\"key_sha256\":\"%s\",\"tenant_id\":\"beta\",\"scopes\":[\"inference\"],\"rpm\":10,\"max_concurrent\":1,\"tpm\":1000}"
        "]}", h1, h1_upper);
    CHECK(tripi_auth_init_from_json(&auth, cfg, strlen(cfg), err, sizeof(err)) != 0);
    CHECK(strstr(err, "duplicate") != NULL);

    /* Reject duplicate key_id */
    snprintf(cfg, sizeof(cfg),
        "{\"keys\":["
        "  {\"key_id\":\"same-id\",\"key_sha256\":\"%s\",\"tenant_id\":\"acme\",\"scopes\":[\"inference\"],\"rpm\":10,\"max_concurrent\":1,\"tpm\":1000},"
        "  {\"key_id\":\"same-id\",\"key_sha256\":\"%s\",\"tenant_id\":\"acme\",\"scopes\":[\"inference\"],\"rpm\":10,\"max_concurrent\":1,\"tpm\":1000}"
        "]}", h1, h2);
    CHECK(tripi_auth_init_from_json(&auth, cfg, strlen(cfg), err, sizeof(err)) != 0);

    /* Reject inconsistent limits for two keys belonging to the same tenant (rpm, max_concurrent, tpm) */
    snprintf(cfg, sizeof(cfg),
        "{\"keys\":["
        "  {\"key_sha256\":\"%s\",\"tenant_id\":\"acme\",\"scopes\":[\"inference\"],\"rpm\":10,\"max_concurrent\":2,\"tpm\":1000},"
        "  {\"key_sha256\":\"%s\",\"tenant_id\":\"acme\",\"scopes\":[\"inference\"],\"rpm\":20,\"max_concurrent\":2,\"tpm\":1000}"
        "]}", h1, h2);
    CHECK(tripi_auth_init_from_json(&auth, cfg, strlen(cfg), err, sizeof(err)) != 0);
    CHECK(strstr(err, "inconsistent") != NULL);

    snprintf(cfg, sizeof(cfg),
        "{\"keys\":["
        "  {\"key_sha256\":\"%s\",\"tenant_id\":\"acme\",\"scopes\":[\"inference\"],\"rpm\":10,\"max_concurrent\":2,\"tpm\":1000},"
        "  {\"key_sha256\":\"%s\",\"tenant_id\":\"acme\",\"scopes\":[\"inference\"],\"rpm\":10,\"max_concurrent\":3,\"tpm\":1000}"
        "]}", h1, h2);
    CHECK(tripi_auth_init_from_json(&auth, cfg, strlen(cfg), err, sizeof(err)) != 0);

    snprintf(cfg, sizeof(cfg),
        "{\"keys\":["
        "  {\"key_sha256\":\"%s\",\"tenant_id\":\"acme\",\"scopes\":[\"inference\"],\"rpm\":10,\"max_concurrent\":2,\"tpm\":1000},"
        "  {\"key_sha256\":\"%s\",\"tenant_id\":\"acme\",\"scopes\":[\"inference\"],\"rpm\":10,\"max_concurrent\":2,\"tpm\":2000}"
        "]}", h1, h2);
    CHECK(tripi_auth_init_from_json(&auth, cfg, strlen(cfg), err, sizeof(err)) != 0);

    /* Reject unknown fields, duplicate JSON keys, embedded NUL, trailing data, bad version, bad limits */
    snprintf(cfg, sizeof(cfg),
        "{\"extra_unknown\":true,\"keys\":[{\"key_sha256\":\"%s\",\"tenant_id\":\"acme\","
        "\"scopes\":[\"inference\"],\"rpm\":10,\"max_concurrent\":1,\"tpm\":1000}]}", h1);
    CHECK(tripi_auth_init_from_json(&auth, cfg, strlen(cfg), err, sizeof(err)) != 0);

    snprintf(cfg, sizeof(cfg),
        "{\"keys\":[{\"key_sha256\":\"%s\",\"tenant_id\":\"acme\",\"tenant_id\":\"acme\","
        "\"scopes\":[\"inference\"],\"rpm\":10,\"max_concurrent\":1,\"tpm\":1000}]}", h1);
    CHECK(tripi_auth_init_from_json(&auth, cfg, strlen(cfg), err, sizeof(err)) != 0);

    snprintf(cfg, sizeof(cfg),
        "{\"keys\":[{\"key_sha256\":\"%s\",\"tenant_id\":\"acme\","
        "\"scopes\":[\"inference\"],\"rpm\":10,\"max_concurrent\":1,\"tpm\":1000}]} trailing", h1);
    CHECK(tripi_auth_init_from_json(&auth, cfg, strlen(cfg), err, sizeof(err)) != 0);

    /* Embedded NUL in raw buffer and \u0000 escape in string */
    snprintf(cfg, sizeof(cfg),
        "{\"keys\":[{\"key_sha256\":\"%s\",\"tenant_id\":\"ac\\u0000me\","
        "\"scopes\":[\"inference\"],\"rpm\":10,\"max_concurrent\":1,\"tpm\":1000}]}", h1);
    CHECK(tripi_auth_init_from_json(&auth, cfg, strlen(cfg), err, sizeof(err)) != 0);

    size_t clen = (size_t)snprintf(cfg, sizeof(cfg),
        "{\"keys\":[{\"key_sha256\":\"%s\",\"tenant_id\":\"acme\","
        "\"scopes\":[\"inference\"],\"rpm\":10,\"max_concurrent\":1,\"tpm\":1000}]} ", h1);
    cfg[clen - 1] = '\0';
    CHECK(tripi_auth_init_from_json(&auth, cfg, clen, err, sizeof(err)) != 0);

    /* Invalid version, zero/negative/float/leading-zero/overflowing limits, empty keys, bad scopes, bad tenant */
    const char *bad_snippets[] = {
        "{\"keys\":[]}",
        "{\"version\":2,\"keys\":[{\"key_sha256\":\"%s\",\"tenant_id\":\"acme\",\"scopes\":[\"inference\"],\"rpm\":10,\"max_concurrent\":1,\"tpm\":1000}]}",
        "{\"keys\":[{\"key_sha256\":\"%s\",\"tenant_id\":\"acme\",\"scopes\":[\"inference\"],\"rpm\":0,\"max_concurrent\":1,\"tpm\":1000}]}",
        "{\"keys\":[{\"key_sha256\":\"%s\",\"tenant_id\":\"acme\",\"scopes\":[\"inference\"],\"rpm\":10.0,\"max_concurrent\":1,\"tpm\":1000}]}",
        "{\"keys\":[{\"key_sha256\":\"%s\",\"tenant_id\":\"acme\",\"scopes\":[\"inference\"],\"rpm\":010,\"max_concurrent\":1,\"tpm\":1000}]}",
        "{\"keys\":[{\"key_sha256\":\"%s\",\"tenant_id\":\"acme\",\"scopes\":[\"inference\"],\"rpm\":1000001,\"max_concurrent\":1,\"tpm\":1000}]}",
        "{\"keys\":[{\"key_sha256\":\"%s\",\"tenant_id\":\"acme\",\"scopes\":[\"inference\"],\"rpm\":10,\"max_concurrent\":0,\"tpm\":1000}]}",
        "{\"keys\":[{\"key_sha256\":\"%s\",\"tenant_id\":\"acme\",\"scopes\":[\"inference\"],\"rpm\":10,\"max_concurrent\":4097,\"tpm\":1000}]}",
        "{\"keys\":[{\"key_sha256\":\"%s\",\"tenant_id\":\"acme\",\"scopes\":[\"inference\"],\"rpm\":10,\"max_concurrent\":1,\"tpm\":0}]}",
        "{\"keys\":[{\"key_sha256\":\"%s\",\"tenant_id\":\"acme\",\"scopes\":[\"inference\"],\"rpm\":10,\"max_concurrent\":1,\"tpm\":1000000001}]}",
        "{\"keys\":[{\"key_sha256\":\"%s\",\"tenant_id\":\"acme\",\"scopes\":[],\"rpm\":10,\"max_concurrent\":1,\"tpm\":1000}]}",
        "{\"keys\":[{\"key_sha256\":\"%s\",\"tenant_id\":\"acme\",\"scopes\":[\"root\"],\"rpm\":10,\"max_concurrent\":1,\"tpm\":1000}]}",
        "{\"keys\":[{\"key_sha256\":\"%s\",\"tenant_id\":\"acme\",\"scopes\":[\"inference\",\"inference\"],\"rpm\":10,\"max_concurrent\":1,\"tpm\":1000}]}",
        "{\"keys\":[{\"key_sha256\":\"%s\",\"tenant_id\":\"../etc\",\"scopes\":[\"inference\"],\"rpm\":10,\"max_concurrent\":1,\"tpm\":1000}]}",
        "{\"keys\":[{\"key_sha256\":\"%s\",\"tenant_id\":\"a..b\",\"scopes\":[\"inference\"],\"rpm\":10,\"max_concurrent\":1,\"tpm\":1000}]}",
        "{\"keys\":[{\"key_sha256\":\"%s\",\"tenant_id\":\"-bad\",\"scopes\":[\"inference\"],\"rpm\":10,\"max_concurrent\":1,\"tpm\":1000}]}",
        "{\"keys\":[{\"key_sha256\":\"%s\",\"tenant_id\":\"ep::forged\",\"scopes\":[\"inference\"],\"rpm\":10,\"max_concurrent\":1,\"tpm\":1000}]}",
        "{\"cors\":{\"allowed_origins\":[\"*\"],\"allow_credentials\":true},\"keys\":[{\"key_sha256\":\"%s\",\"tenant_id\":\"acme\",\"scopes\":[\"inference\"],\"rpm\":10,\"max_concurrent\":1,\"tpm\":1000}]}",
        "{\"cors\":{\"allowed_origins\":[\"*\",\"https://a.com\"]},\"keys\":[{\"key_sha256\":\"%s\",\"tenant_id\":\"acme\",\"scopes\":[\"inference\"],\"rpm\":10,\"max_concurrent\":1,\"tpm\":1000}]}",
        "{\"cors\":{\"allowed_origins\":[\"https://a.com/path\"]},\"keys\":[{\"key_sha256\":\"%s\",\"tenant_id\":\"acme\",\"scopes\":[\"inference\"],\"rpm\":10,\"max_concurrent\":1,\"tpm\":1000}]}",
        "{\"cors\":{\"allowed_methods\":[\"TRACE\"]},\"keys\":[{\"key_sha256\":\"%s\",\"tenant_id\":\"acme\",\"scopes\":[\"inference\"],\"rpm\":10,\"max_concurrent\":1,\"tpm\":1000}]}",
    };
    for (size_t i = 0; i < sizeof(bad_snippets) / sizeof(bad_snippets[0]); i++) {
        if (strstr(bad_snippets[i], "%s")) {
            snprintf(cfg, sizeof(cfg), bad_snippets[i], h1);
        } else {
            snprintf(cfg, sizeof(cfg), "%s", bad_snippets[i]);
        }
        CHECK(tripi_auth_init_from_json(&auth, cfg, strlen(cfg), err, sizeof(err)) != 0);
    }

    /* Boundary: exact 64 keys succeeds; 65 keys fails */
    for (int n = 64; n <= 65; n++) {
        size_t cap = 32768u;
        char *big = (char *)malloc(cap);
        CHECK(big != NULL);
        size_t w = (size_t)snprintf(big, cap, "{\"keys\":[");
        for (int i = 0; i < n; i++) {
            char tok[64], hex[TRIPI_SHA256_HEX];
            snprintf(tok, sizeof(tok), "secret-token-for-slot-%d-unique-entropy", i);
            sha256_str_hex(tok, hex);
            w += (size_t)snprintf(big + w, cap - w,
                "%s{\"key_id\":\"k%d\",\"key_sha256\":\"%s\",\"tenant_id\":\"t%d\","
                "\"scopes\":[\"inference\"],\"rpm\":10,\"max_concurrent\":1,\"tpm\":1000}",
                i > 0 ? "," : "", i, hex, i);
        }
        w += (size_t)snprintf(big + w, cap - w, "]}");
        int rc = tripi_auth_init_from_json(&auth, big, w, err, sizeof(err));
        if (n == 64) {
            CHECK_EQ_INT(rc, 0);
            CHECK_EQ_U64(tripi_auth_key_count(&auth), 64);
            CHECK_EQ_U64(tripi_auth_tenant_count(&auth), 64);

            /* Verify constant-time matching at slot 0, 31, and 63 */
            int slots[3] = { 0, 31, 63 };
            for (int s = 0; s < 3; s++) {
                char tok[64], exp_ten[16];
                snprintf(tok, sizeof(tok), "secret-token-for-slot-%d-unique-entropy", slots[s]);
                snprintf(exp_ten, sizeof(exp_ten), "t%d", slots[s]);
                TriPiHttpReq req = make_req("POST", "/v1/chat/completions", tok, NULL, NULL);
                TriPiAuthPrincipal p;
                TriPiHttpAuthzDecision dec;
                CHECK_EQ_INT(tripi_auth_authorize_http(&auth, &req, NULL, &p, &dec), 0);
                CHECK_EQ_INT(dec.action, TRIPI_HTTP_AUTHZ_ALLOW);
                CHECK(p.authenticated);
                CHECK_EQ_U64(p.key_index, (uint64_t)slots[s]);
                CHECK_STREQ(p.tenant_id, exp_ten);

                /* Ensure raw secret is NEVER in principal log ID or redacted output */
                char log_id[256], red[64];
                CHECK(tripi_auth_principal_log_id(&p, log_id, sizeof(log_id)) > 0);
                CHECK(strstr(log_id, tok) == NULL);
                tripi_auth_redact_credential(tok, red, sizeof(red));
                CHECK_STREQ(red, "[REDACTED]");
                CHECK(strstr(red, tok) == NULL);
            }
            tripi_auth_destroy(&auth);
        } else {
            CHECK(rc != 0);
        }
        free(big);
    }

    /* File loading & mutually exclusive CLI/env flags */
    char tmpl[] = "/tmp/tripi_auth_test_XXXXXX";
    int fd = mkstemp(tmpl);
    CHECK(fd >= 0);
    snprintf(cfg, sizeof(cfg),
        "{\"keys\":[{\"key_sha256\":\"%s\",\"tenant_id\":\"file-ten\","
        "\"scopes\":[\"inference\"],\"rpm\":10,\"max_concurrent\":1,\"tpm\":1000}]}", h1);
    ssize_t wr = write(fd, cfg, strlen(cfg));
    CHECK(wr == (ssize_t)strlen(cfg));
    close(fd);

    /* Mutually exclusive --auth-config and --api-key rejected */
    CHECK(tripi_auth_init_from_cli(&auth, tmpl, "legacy-secret", err, sizeof(err)) != 0);
    CHECK(strstr(err, "mutually exclusive") != NULL);

    /* Valid --auth-config file */
    CHECK_EQ_INT(tripi_auth_init_from_cli(&auth, tmpl, NULL, err, sizeof(err)), 0);
    CHECK_EQ_INT(tripi_auth_mode(&auth), TRIPI_AUTH_MODE_SCOPED);
    tripi_auth_destroy(&auth);

    /* Valid --api-key legacy */
    CHECK_EQ_INT(tripi_auth_init_from_cli(&auth, NULL, "legacy-secret-123", err, sizeof(err)), 0);
    CHECK_EQ_INT(tripi_auth_mode(&auth), TRIPI_AUTH_MODE_LEGACY_KEY);
    tripi_auth_destroy(&auth);

    /* Reject empty/whitespace legacy --api-key */
    CHECK(tripi_auth_init_legacy_key(&auth, "", err, sizeof(err)) != 0);
    CHECK(tripi_auth_init_legacy_key(&auth, "bad key with space", err, sizeof(err)) != 0);

    /* Valid no-auth legacy */
    CHECK_EQ_INT(tripi_auth_init_from_cli(&auth, NULL, NULL, err, sizeof(err)), 0);
    CHECK_EQ_INT(tripi_auth_mode(&auth), TRIPI_AUTH_MODE_NONE);
    tripi_auth_destroy(&auth);

    /* Env precedence & mutual exclusion */
    setenv("TRIPI_AUTH_CONFIG", tmpl, 1);
    setenv("TRIPI_AUTH_API_KEY", "env-key", 1);
    CHECK(tripi_auth_init_from_cli_or_env(&auth, NULL, NULL, err, sizeof(err)) != 0);
    /* Explicit CLI overrides conflicting env vars */
    CHECK_EQ_INT(tripi_auth_init_from_cli_or_env(&auth, NULL, "cli-key", err, sizeof(err)), 0);
    CHECK_EQ_INT(tripi_auth_mode(&auth), TRIPI_AUTH_MODE_LEGACY_KEY);
    tripi_auth_destroy(&auth);
    unsetenv("TRIPI_AUTH_API_KEY");
    CHECK_EQ_INT(tripi_auth_init_from_cli_or_env(&auth, NULL, NULL, err, sizeof(err)), 0);
    CHECK_EQ_INT(tripi_auth_mode(&auth), TRIPI_AUTH_MODE_SCOPED);
    tripi_auth_destroy(&auth);
    unsetenv("TRIPI_AUTH_CONFIG");

    /* Reject non-regular path (directory) and nonexistent file */
    CHECK(tripi_auth_init_from_file(&auth, "/tmp", err, sizeof(err)) != 0);
    CHECK(tripi_auth_init_from_file(&auth, "/tmp/tripi_does_not_exist_99999.json", err, sizeof(err)) != 0);
    unlink(tmpl);

    g_tests_run++;
}

/* ============================================================================
 * 2. Constant-Time Digest Comparison & Credential Header Parsing
 * ============================================================================ */
static void test_constant_time_and_header_parsing(void) {
    /* Single-bit flips at first and last byte */
    uint8_t d1[TRIPI_SHA256_BYTES], d2[TRIPI_SHA256_BYTES];
    TriPiSha256 s;
    tripi_sha256_init(&s);
    tripi_sha256_update(&s, "constant-time-secret", 20);
    tripi_sha256_final(&s, d1);
    memcpy(d2, d1, sizeof(d1));
    CHECK(tripi_auth_ct_digest_eq(d1, d2));
    d2[0] ^= 0x01u;
    CHECK(!tripi_auth_ct_digest_eq(d1, d2));
    d2[0] ^= 0x01u;
    d2[31] ^= 0x80u;
    CHECK(!tripi_auth_ct_digest_eq(d1, d2));

    /* Bearer vs x-api-key normalization produces identical digests */
    TriPiAuthExtractedHeaders e1, e2, e3;
    char err[128];
    const char *b1 = "Authorization: Bearer my-canonical-token-42\r\nHost: localhost\r\n\r\n";
    const char *b2 = "x-api-key: my-canonical-token-42\r\nHost: localhost\r\n\r\n";
    const char *b3 = "Authorization: Bearer my-canonical-token-42\r\nX-API-Key: my-canonical-token-42\r\n\r\n";

    CHECK_EQ_INT(tripi_auth_parse_header_block(b1, strlen(b1), &e1, err, sizeof(err)), 0);
    CHECK_EQ_INT(tripi_auth_parse_header_block(b2, strlen(b2), &e2, err, sizeof(err)), 0);
    CHECK_EQ_INT(tripi_auth_parse_header_block(b3, strlen(b3), &e3, err, sizeof(err)), 0);
    CHECK_EQ_INT(e1.cred_status, TRIPI_AUTH_CRED_OK);
    CHECK_EQ_INT(e2.cred_status, TRIPI_AUTH_CRED_OK);
    CHECK_EQ_INT(e3.cred_status, TRIPI_AUTH_CRED_OK);
    CHECK(tripi_auth_ct_digest_eq(e1.token_digest, e2.token_digest));
    CHECK(tripi_auth_ct_digest_eq(e1.token_digest, e3.token_digest));
    CHECK_STREQ(e1.bearer_sha256_hex, e2.bearer_sha256_hex);

    /* Conflicting Authorization + x-api-key rejected */
    const char *conflict = "Authorization: Bearer token-A\r\nx-api-key: token-B\r\n\r\n";
    CHECK(tripi_auth_parse_header_block(conflict, strlen(conflict), &e1, err, sizeof(err)) != 0);
    CHECK_EQ_INT(e1.cred_status, TRIPI_AUTH_CRED_ERR_CONFLICTING);

    /* Duplicate Authorization (even with identical token!) rejected */
    const char *dup_auth = "Authorization: Bearer same-tok\r\nAuthorization: Bearer same-tok\r\n\r\n";
    CHECK(tripi_auth_parse_header_block(dup_auth, strlen(dup_auth), &e1, err, sizeof(err)) != 0);
    CHECK_EQ_INT(e1.cred_status, TRIPI_AUTH_CRED_ERR_DUPLICATE);

    /* Duplicate X-API-Key rejected */
    const char *dup_key = "X-API-Key: same-tok\r\nx-api-key: same-tok\r\n\r\n";
    CHECK(tripi_auth_parse_header_block(dup_key, strlen(dup_key), &e1, err, sizeof(err)) != 0);
    CHECK_EQ_INT(e1.cred_status, TRIPI_AUTH_CRED_ERR_DUPLICATE);

    /* Empty, malformed, non-canonical scheme, internal whitespace */
    const char *bad_hdrs[] = {
        "Authorization: \r\n\r\n",
        "Authorization: Bearer\r\n\r\n",
        "Authorization: Bearer \r\n\r\n",
        "Authorization: bearer lowercase-scheme\r\n\r\n",
        "Authorization: Basic dXNlcjpwYXNz\r\n\r\n",
        "Authorization: Bearer two words\r\n\r\n",
        "Authorization: Bearer  extra-space\r\n\r\n",
        "X-API-Key: \r\n\r\n",
        "X-API-Key: Bearer spaces-not-allowed\r\n\r\n",
        "Authorization: Bearer bare-lf\n",
    };
    for (size_t i = 0; i < sizeof(bad_hdrs) / sizeof(bad_hdrs[0]); i++) {
        CHECK(tripi_auth_parse_header_block(bad_hdrs[i], strlen(bad_hdrs[i]), &e1, err, sizeof(err)) != 0);
    }

    /* Oversized token (256 chars) rejected */
    char over_tok[300];
    memset(over_tok, 'a', 256);
    over_tok[256] = '\0';
    TriPiAuthRawHeader rh = { "X-API-Key", 9, over_tok, 256 };
    CHECK(tripi_auth_parse_raw_headers(&rh, 1, &e1, err, sizeof(err)) != 0);
    CHECK_EQ_INT(e1.cred_status, TRIPI_AUTH_CRED_ERR_OVERSIZED);

    /* Tenant header parsing: X-TriPi-Tenant & X-Tenant-Id matching vs conflicting */
    const char *th_ok = "X-Tenant-Id: acme\r\nX-TriPi-Tenant: acme\r\n\r\n";
    CHECK_EQ_INT(tripi_auth_parse_header_block(th_ok, strlen(th_ok), &e1, err, sizeof(err)), 0);
    CHECK(e1.has_tenant_hdr && !e1.tenant_hdr_invalid && !e1.tenant_hdr_conflicting);
    CHECK_STREQ(e1.tenant_hdr, "acme");

    const char *th_bad = "X-Tenant-Id: acme\r\nX-TriPi-Tenant: other\r\n\r\n";
    CHECK_EQ_INT(tripi_auth_parse_header_block(th_bad, strlen(th_bad), &e1, err, sizeof(err)), 0);
    CHECK(e1.has_tenant_hdr && e1.tenant_hdr_invalid && e1.tenant_hdr_conflicting);

    g_tests_run++;
}

/* ============================================================================
 * 3. CORS Preflight Allow/Deny Matrix
 * ============================================================================ */
static void test_cors_preflight(void) {
    char h1[TRIPI_SHA256_HEX];
    sha256_str_hex("cors-test-key-01", h1);
    char cfg[1024], err[256];
    TriPiAuth auth = {0};

    /* Scoped mode without cors config: cross-origin preflight denied (403) */
    snprintf(cfg, sizeof(cfg),
        "{\"keys\":[{\"key_sha256\":\"%s\",\"tenant_id\":\"acme\","
        "\"scopes\":[\"inference\"],\"rpm\":10,\"max_concurrent\":1,\"tpm\":1000}]}", h1);
    CHECK_EQ_INT(tripi_auth_init_from_json(&auth, cfg, strlen(cfg), err, sizeof(err)), 0);

    TriPiAuthCorsDecision cd;
    CHECK(tripi_auth_eval_cors_preflight_parts(&auth, "https://evil.example", "POST", "Authorization", 0, &cd) != 0);
    CHECK(!cd.allowed);
    CHECK_EQ_INT(cd.http_status, 403);
    tripi_auth_destroy(&auth);

    /* Scoped mode with explicit narrow CORS allowlist */
    snprintf(cfg, sizeof(cfg),
        "{"
        "  \"cors\": {"
        "    \"allowed_origins\": [\"https://ui.example.com\"],"
        "    \"allowed_methods\": [\"GET\", \"POST\", \"OPTIONS\"],"
        "    \"allowed_headers\": [\"Authorization\", \"Content-Type\", \"X-TriPi-Tenant\"],"
        "    \"allow_credentials\": true,"
        "    \"max_age_seconds\": 120"
        "  },"
        "  \"keys\":[{\"key_sha256\":\"%s\",\"tenant_id\":\"acme\","
        "  \"scopes\":[\"inference\"],\"rpm\":10,\"max_concurrent\":1,\"tpm\":1000}]"
        "}", h1);
    CHECK_EQ_INT(tripi_auth_init_from_json(&auth, cfg, strlen(cfg), err, sizeof(err)), 0);

    /* Allowed origin + method + headers (case-insensitive header matching) */
    CHECK_EQ_INT(tripi_auth_eval_cors_preflight_parts(
        &auth, "https://ui.example.com", "POST", "authorization, content-type, x-tripi-tenant", 0, &cd), 0);
    CHECK(cd.allowed);
    CHECK_EQ_INT(cd.http_status, 204);
    CHECK(cd.vary_origin);
    CHECK(cd.allow_credentials);
    CHECK_STREQ(cd.allow_origin, "https://ui.example.com");

    char hdr_buf[512];
    CHECK(tripi_auth_format_cors_headers(&cd, hdr_buf, sizeof(hdr_buf)) > 0);
    CHECK(strstr(hdr_buf, "Access-Control-Allow-Origin: https://ui.example.com\r\n") != NULL);
    CHECK(strstr(hdr_buf, "Vary: Origin\r\n") != NULL);
    CHECK(strstr(hdr_buf, "Access-Control-Allow-Credentials: true\r\n") != NULL);
    CHECK(strstr(hdr_buf, "Access-Control-Max-Age: 120\r\n") != NULL);

    /* Non-OPTIONS origin helper */
    char allow_orig[256];
    bool vary = false, creds = false;
    CHECK(tripi_auth_eval_cors_origin(&auth, "https://ui.example.com", allow_orig, sizeof(allow_orig), &vary, &creds));
    CHECK_STREQ(allow_orig, "https://ui.example.com");
    CHECK(vary && creds);
    CHECK(!tripi_auth_eval_cors_origin(&auth, "https://other.example.com", allow_orig, sizeof(allow_orig), &vary, &creds));

    /* Denied origin -> 403 */
    CHECK(tripi_auth_eval_cors_preflight_parts(&auth, "https://other.example.com", "POST", "Authorization", 0, &cd) != 0);
    CHECK_EQ_INT(cd.http_status, 403);

    /* Disallowed method -> 405 */
    CHECK(tripi_auth_eval_cors_preflight_parts(&auth, "https://ui.example.com", "DELETE", "Authorization", 0, &cd) != 0);
    CHECK_EQ_INT(cd.http_status, 405);

    /* Disallowed requested header -> 403 */
    CHECK(tripi_auth_eval_cors_preflight_parts(&auth, "https://ui.example.com", "POST", "Authorization, X-Forbidden", 0, &cd) != 0);
    CHECK_EQ_INT(cd.http_status, 403);

    /* Malformed header list / trailing comma / body on OPTIONS / missing method -> 400 */
    CHECK(tripi_auth_eval_cors_preflight_parts(&auth, "https://ui.example.com", "POST", "Authorization,,Content-Type", 0, &cd) != 0);
    CHECK_EQ_INT(cd.http_status, 400);
    CHECK(tripi_auth_eval_cors_preflight_parts(&auth, "https://ui.example.com", "POST", "Authorization,", 0, &cd) != 0);
    CHECK_EQ_INT(cd.http_status, 400);
    CHECK(tripi_auth_eval_cors_preflight_parts(&auth, "https://ui.example.com", "POST", "Authorization", 12, &cd) != 0);
    CHECK_EQ_INT(cd.http_status, 400);
    CHECK(tripi_auth_eval_cors_preflight_parts(&auth, "https://ui.example.com", NULL, NULL, 0, &cd) != 0);
    CHECK_EQ_INT(cd.http_status, 400);
    tripi_auth_destroy(&auth);

    /* Phase 1 fail-closed defaults:
     * - NONE mode defaults to localhost-only (non-wildcard, exact echo + Vary: Origin)
     * - LEGACY_KEY mode defaults to CORS disabled (all origins rejected unless configured) */
    CHECK_EQ_INT(tripi_auth_init_none(&auth, err, sizeof(err)), 0);
    CHECK(tripi_auth_eval_cors_preflight_parts(&auth, "https://any.example", "POST", "Authorization", 0, &cd) != 0);
    CHECK_EQ_INT(cd.http_status, 403);
    CHECK_EQ_INT(tripi_auth_eval_cors_preflight_parts(&auth, "http://localhost:3000", "POST", "Authorization", 0, &cd), 0);
    CHECK(cd.allowed && cd.vary_origin && !cd.allow_credentials);
    CHECK_STREQ(cd.allow_origin, "http://localhost:3000");
    CHECK_EQ_INT(tripi_auth_eval_cors_preflight_parts(&auth, "http://127.0.0.1:8080", "POST", "Content-Type", 0, &cd), 0);
    CHECK(cd.allowed && cd.vary_origin && strcmp(cd.allow_origin, "http://127.0.0.1:8080") == 0);
    CHECK_EQ_INT(tripi_auth_eval_cors_preflight_parts(&auth, "http://[::1]:5173", "GET", NULL, 0, &cd), 0);
    CHECK(cd.allowed && cd.vary_origin && strcmp(cd.allow_origin, "http://[::1]:5173") == 0);

    /* Regression #1: OPTIONS with invalid Authorization header must NEVER skip CORS checks */
    TriPiAuthPrincipal p;
    TriPiHttpAuthzDecision dec;
    TriPiHttpReq opt_bad_meth = make_req("OPTIONS", "/v1/chat/completions", NULL, NULL, NULL);
    opt_bad_meth.has_auth_hdr = true;
    snprintf(opt_bad_meth.auth, sizeof(opt_bad_meth.auth), "invalid");
    snprintf(opt_bad_meth.origin, sizeof(opt_bad_meth.origin), "http://localhost:3000");
    snprintf(opt_bad_meth.cors_req_method, sizeof(opt_bad_meth.cors_req_method), "TRACE");
    CHECK(tripi_auth_authorize_http(&auth, &opt_bad_meth, NULL, &p, &dec) != 0);
    CHECK_EQ_INT(dec.status, 405);

    TriPiHttpReq opt_bad_hdr = make_req("OPTIONS", "/v1/chat/completions", NULL, NULL, NULL);
    opt_bad_hdr.has_auth_hdr = true;
    snprintf(opt_bad_hdr.auth, sizeof(opt_bad_hdr.auth), "invalid");
    snprintf(opt_bad_hdr.origin, sizeof(opt_bad_hdr.origin), "http://localhost:3000");
    snprintf(opt_bad_hdr.cors_req_method, sizeof(opt_bad_hdr.cors_req_method), "POST");
    snprintf(opt_bad_hdr.cors_req_headers, sizeof(opt_bad_hdr.cors_req_headers), "X-Evil-Header");
    CHECK(tripi_auth_authorize_http(&auth, &opt_bad_hdr, NULL, &p, &dec) != 0);
    CHECK_EQ_INT(dec.status, 403);

    /* Structural header framing error (bare LF / bad header) on OPTIONS must reject 400 */
    TriPiAuthExtractedHeaders bad_ext;
    const char *bad_lf_blk = "Authorization: bad\nOrigin: http://localhost:3000\r\n\r\n";
    CHECK(tripi_auth_parse_header_block(bad_lf_blk, strlen(bad_lf_blk), &bad_ext, err, sizeof(err)) != 0);
    CHECK(bad_ext.header_syntax_error);
    CHECK(tripi_auth_authorize_extracted(&auth, "OPTIONS", "/v1/chat/completions", 0, &bad_ext, NULL, &p, &dec) != 0);
    CHECK_EQ_INT(dec.status, 400);
    tripi_auth_destroy(&auth);

    /* Authenticated LEGACY_KEY mode defaults to CORS disabled (rejects even localhost unless configured) */
    CHECK_EQ_INT(tripi_auth_init_legacy_key(&auth, "legacy-cors-key", err, sizeof(err)), 0);
    CHECK(tripi_auth_eval_cors_preflight_parts(&auth, "https://any.example", "POST", "Authorization", 0, &cd) != 0);
    CHECK_EQ_INT(cd.http_status, 403);
    CHECK(tripi_auth_eval_cors_preflight_parts(&auth, "http://localhost:3000", "POST", "Authorization", 0, &cd) != 0);
    CHECK_EQ_INT(cd.http_status, 403);
    CHECK(!tripi_auth_eval_cors_origin(&auth, "http://localhost:3000", allow_orig, sizeof(allow_orig), &vary, &creds));
    tripi_auth_destroy(&auth);

    /* Wildcard-origin scoped mode with narrow methods/headers + invalid Authorization on OPTIONS */
    snprintf(cfg, sizeof(cfg),
        "{"
        "  \"cors\": {"
        "    \"allowed_origins\": [\"*\"],"
        "    \"allowed_methods\": [\"GET\"],"
        "    \"allowed_headers\": [\"Content-Type\"]"
        "  },"
        "  \"keys\":[{\"key_sha256\":\"%s\",\"tenant_id\":\"acme\","
        "  \"scopes\":[\"inference\"],\"rpm\":10,\"max_concurrent\":1,\"tpm\":1000}]"
        "}", h1);
    CHECK_EQ_INT(tripi_auth_init_from_json(&auth, cfg, strlen(cfg), err, sizeof(err)), 0);

    TriPiHttpReq sc_opt_del = make_req("OPTIONS", "/v1/chat/completions", NULL, NULL, NULL);
    sc_opt_del.has_auth_hdr = true;
    snprintf(sc_opt_del.auth, sizeof(sc_opt_del.auth), "invalid");
    snprintf(sc_opt_del.origin, sizeof(sc_opt_del.origin), "https://app.example");
    snprintf(sc_opt_del.cors_req_method, sizeof(sc_opt_del.cors_req_method), "DELETE");
    CHECK(tripi_auth_authorize_http(&auth, &sc_opt_del, NULL, &p, &dec) != 0);
    CHECK_EQ_INT(dec.status, 405);

    TriPiHttpReq sc_opt_hdr = make_req("OPTIONS", "/v1/chat/completions", NULL, NULL, NULL);
    sc_opt_hdr.has_auth_hdr = true;
    snprintf(sc_opt_hdr.auth, sizeof(sc_opt_hdr.auth), "invalid");
    snprintf(sc_opt_hdr.origin, sizeof(sc_opt_hdr.origin), "https://app.example");
    snprintf(sc_opt_hdr.cors_req_method, sizeof(sc_opt_hdr.cors_req_method), "GET");
    snprintf(sc_opt_hdr.cors_req_headers, sizeof(sc_opt_hdr.cors_req_headers), "X-Forbidden");
    CHECK(tripi_auth_authorize_http(&auth, &sc_opt_hdr, NULL, &p, &dec) != 0);
    CHECK_EQ_INT(dec.status, 403);

    TriPiHttpReq sc_opt_orig = make_req("OPTIONS", "/v1/chat/completions", NULL, NULL, NULL);
    sc_opt_orig.has_auth_hdr = true;
    snprintf(sc_opt_orig.auth, sizeof(sc_opt_orig.auth), "invalid");
    snprintf(sc_opt_orig.origin, sizeof(sc_opt_orig.origin), "not-a-valid-origin");
    snprintf(sc_opt_orig.cors_req_method, sizeof(sc_opt_orig.cors_req_method), "GET");
    CHECK(tripi_auth_authorize_http(&auth, &sc_opt_orig, NULL, &p, &dec) != 0);
    CHECK_EQ_INT(dec.status, 400);

    /* Malformed Authorization + valid X-API-Key must still fail (never silently accept X-API-Key) */
    TriPiHttpReq mixed_bad = make_req("POST", "/v1/chat/completions", NULL, "cors-test-key-01", NULL);
    mixed_bad.has_auth_hdr = true;
    snprintf(mixed_bad.auth, sizeof(mixed_bad.auth), "Basic dXNlcjpwYXNz");
    CHECK(tripi_auth_authorize_http(&auth, &mixed_bad, NULL, &p, &dec) != 0);
    CHECK_EQ_INT(dec.status, 401);
    tripi_auth_destroy(&auth);

    g_tests_run++;
}

/* ============================================================================
 * 4. Complete 401/403/503 Access Policy Matrix (Scoped, Legacy Key, No-Auth)
 * ============================================================================ */
static void test_access_policy_matrix(void) {
    char hi[TRIPI_SHA256_HEX], hm[TRIPI_SHA256_HEX], ha[TRIPI_SHA256_HEX];
    sha256_str_hex("tok-infer-only", hi);
    sha256_str_hex("tok-metrics-only", hm);
    sha256_str_hex("tok-admin-only", ha);

    char cfg[2048], err[256];
    TriPiAuth auth = {0};
    TriPiAuthPrincipal p;
    TriPiHttpAuthzDecision dec;

    /* ---- A. Scoped mode with admin_enabled=false (default) ---- */
    snprintf(cfg, sizeof(cfg),
        "{\"keys\":["
        "  {\"key_id\":\"inf\",\"key_sha256\":\"%s\",\"tenant_id\":\"t-inf\",\"scopes\":[\"inference\"],\"rpm\":10,\"max_concurrent\":2,\"tpm\":1000},"
        "  {\"key_id\":\"met\",\"key_sha256\":\"%s\",\"tenant_id\":\"t-met\",\"scopes\":[\"metrics\"],\"rpm\":10,\"max_concurrent\":2,\"tpm\":1000},"
        "  {\"key_id\":\"adm\",\"key_sha256\":\"%s\",\"tenant_id\":\"t-adm\",\"scopes\":[\"admin\"],\"rpm\":10,\"max_concurrent\":2,\"tpm\":1000}"
        "]}", hi, hm, ha);
    CHECK_EQ_INT(tripi_auth_init_from_json(&auth, cfg, strlen(cfg), err, sizeof(err)), 0);
    CHECK(!tripi_auth_admin_enabled(&auth));

    /* Public /health and /ready require NO credentials */
    TriPiHttpReq r_health = make_req("GET", "/health", NULL, NULL, NULL);
    TriPiHttpReq r_ready  = make_req("GET", "/ready", NULL, NULL, NULL);
    TriPiHttpReq r_post_h = make_req("POST", "/health", NULL, NULL, NULL);
    TriPiHttpReq r_trav   = make_req("GET", "/v1/admin/../health", "tok-infer-only", NULL, NULL);
    CHECK_EQ_INT(tripi_auth_authorize_http(&auth, &r_health, NULL, &p, &dec), 0);
    CHECK_EQ_INT(tripi_auth_authorize_http(&auth, &r_ready, NULL, &p, &dec), 0);
    /* POST /health and traversal /v1/admin/../health MUST NOT bypass auth */
    CHECK(tripi_auth_authorize_http(&auth, &r_post_h, NULL, &p, &dec) != 0);
    CHECK_EQ_INT(dec.status, 401);
    CHECK(tripi_auth_authorize_http(&auth, &r_trav, NULL, &p, &dec) != 0);
    CHECK_EQ_INT(dec.status, 403);

    /* Missing/wrong credentials -> 401 across inference, metrics, admin, recall, unknown */
    const char *protected_paths[] = {
        "/v1/chat/completions", "/api/chat", "/metrics", "/metrics/prometheus",
        "/v1/admin/drain", "/api/delete", "/v1/recall/query", "/v1/nonexistent"
    };
    for (size_t i = 0; i < sizeof(protected_paths) / sizeof(protected_paths[0]); i++) {
        TriPiHttpReq r0 = make_req("POST", protected_paths[i], NULL, NULL, NULL);
        CHECK(tripi_auth_authorize_http(&auth, &r0, NULL, &p, &dec) != 0);
        CHECK_EQ_INT(dec.status, 401);

        TriPiHttpReq rbad = make_req("POST", protected_paths[i], "wrong-token", NULL, NULL);
        CHECK(tripi_auth_authorize_http(&auth, &rbad, NULL, &p, &dec) != 0);
        CHECK_EQ_INT(dec.status, 401);
    }

    /* Inference-only key (via Bearer AND x-api-key): inference/MKKV OK; metrics/admin/recall 403 */
    TriPiHttpReq r_chat = make_req("POST", "/v1/chat/completions", "tok-infer-only", NULL, NULL);
    CHECK_EQ_INT(tripi_auth_authorize_http(&auth, &r_chat, NULL, &p, &dec), 0);
    CHECK_STREQ(p.tenant_id, "t-inf");

    TriPiHttpReq r_mkkv = make_req("POST", "/v1/mongrelkv/pages", NULL, "tok-infer-only", NULL);
    CHECK_EQ_INT(tripi_auth_authorize_http(&auth, &r_mkkv, NULL, &p, &dec), 0);
    CHECK_STREQ(p.tenant_id, "t-inf");

    TriPiHttpReq r_met = make_req("GET", "/metrics", "tok-infer-only", NULL, NULL);
    CHECK(tripi_auth_authorize_http(&auth, &r_met, NULL, &p, &dec) != 0);
    CHECK_EQ_INT(dec.status, 403);

    TriPiHttpReq r_prom = make_req("GET", "/metrics/prometheus", "tok-infer-only", NULL, NULL);
    CHECK(tripi_auth_authorize_http(&auth, &r_prom, NULL, &p, &dec) != 0);
    CHECK_EQ_INT(dec.status, 403);

    TriPiHttpReq r_adm = make_req("POST", "/v1/admin/drain", "tok-infer-only", NULL, NULL);
    CHECK(tripi_auth_authorize_http(&auth, &r_adm, NULL, &p, &dec) != 0);
    CHECK_EQ_INT(dec.status, 403);
    CHECK(!tripi_auth_can_mutate_model(&auth, &p));

    TriPiHttpReq r_del = make_req("DELETE", "/api/delete", "tok-infer-only", NULL, NULL);
    CHECK(tripi_auth_authorize_http(&auth, &r_del, NULL, &p, &dec) != 0);
    CHECK_EQ_INT(dec.status, 403);

    /* Regression #2: Query strings must NOT misclassify admin/recall/metrics/public routes */
    CHECK_EQ_INT(tripi_auth_classify_route("DELETE", "/api/delete?force=1", NULL), TRIPI_AUTH_ROUTE_ADMIN);
    CHECK_EQ_INT(tripi_auth_classify_route("POST",   "/v1/admin?op=drain", NULL),  TRIPI_AUTH_ROUTE_ADMIN);
    CHECK_EQ_INT(tripi_auth_classify_route("POST",   "/v1/recall?q=x", NULL),      TRIPI_AUTH_ROUTE_RECALL);
    CHECK_EQ_INT(tripi_auth_classify_route("GET",    "/metrics?format=prom", NULL), TRIPI_AUTH_ROUTE_METRICS);
    CHECK_EQ_INT(tripi_auth_classify_route("GET",    "/health?probe=1", NULL),     TRIPI_AUTH_ROUTE_PUBLIC);
    CHECK_EQ_INT(tripi_auth_classify_route("GET",    "/ready?probe=1", NULL),      TRIPI_AUTH_ROUTE_PUBLIC);
    CHECK_EQ_INT(tripi_auth_classify_route("GET",    "/health/../v1/admin?x=1", NULL), TRIPI_AUTH_ROUTE_ADMIN);
    /* Phase 1.1: percent-encoded traversal (%2e%2e / %2E%2E) & double-slash (//) normalization */
    CHECK_EQ_INT(tripi_auth_classify_route("GET",    "/health/%2e%2e/v1/admin", NULL), TRIPI_AUTH_ROUTE_ADMIN);
    CHECK_EQ_INT(tripi_auth_classify_route("GET",    "/health/%2E%2E/v1/admin/drain", NULL), TRIPI_AUTH_ROUTE_ADMIN);
    CHECK_EQ_INT(tripi_auth_classify_route("POST",   "//v1/admin/drain", NULL), TRIPI_AUTH_ROUTE_ADMIN);
    CHECK_EQ_INT(tripi_auth_classify_route("GET",    "//metrics", NULL), TRIPI_AUTH_ROUTE_METRICS);
    CHECK_EQ_INT(tripi_auth_classify_route("GET",    "/health/%2e%2e/metrics", NULL), TRIPI_AUTH_ROUTE_METRICS);
    CHECK_EQ_INT(tripi_auth_classify_route("POST",   "//v1/recall/query", NULL), TRIPI_AUTH_ROUTE_RECALL);
    CHECK(tripi_auth_classify_route("GET", "//health", NULL) != TRIPI_AUTH_ROUTE_PUBLIC);
    CHECK(tripi_auth_classify_route("GET", "/v1/admin/%2e%2e/health", NULL) != TRIPI_AUTH_ROUTE_PUBLIC);

    /* Authenticated /health sets p.authenticated=true while unauthenticated /health stays false */
    TriPiHttpReq r_health_auth = make_req("GET", "/health", "tok-infer-only", NULL, NULL);
    CHECK_EQ_INT(tripi_auth_authorize_http(&auth, &r_health, NULL, &p, &dec), 0);
    CHECK(!p.authenticated);
    CHECK_EQ_INT(tripi_auth_authorize_http(&auth, &r_health_auth, NULL, &p, &dec), 0);
    CHECK(p.authenticated);

    TriPiHttpReq r_del_q = make_req("DELETE", "/api/delete?force=1", "tok-infer-only", NULL, NULL);
    CHECK(tripi_auth_authorize_http(&auth, &r_del_q, NULL, &p, &dec) != 0);
    CHECK_EQ_INT(dec.status, 403);

    TriPiHttpReq r_adm_q = make_req("POST", "/v1/admin?op=drain", "tok-infer-only", NULL, NULL);
    CHECK(tripi_auth_authorize_http(&auth, &r_adm_q, NULL, &p, &dec) != 0);
    CHECK_EQ_INT(dec.status, 403);

    TriPiHttpReq r_rec_q = make_req("POST", "/v1/recall?q=x", "tok-infer-only", NULL, NULL);
    CHECK_EQ_INT(tripi_auth_authorize_http(&auth, &r_rec_q, NULL, &p, &dec), 0);
    CHECK_STREQ(p.tenant_id, "t-inf");

    /* /v1/recall/reindex requires ADMIN scope in scoped mode (403 for inference-only) */
    TriPiHttpReq r_rec_reidx = make_req("POST", "/v1/recall/reindex", "tok-infer-only", NULL, NULL);
    CHECK(tripi_auth_authorize_http(&auth, &r_rec_reidx, NULL, &p, &dec) != 0);
    CHECK_EQ_INT(dec.status, 403);

    /* Phase 4.1/4.2/4.4 route classifications: /v1/files, /v1/batches, /v1/rerank, /rerank -> INFERENCE;
     * /v1/admin/recall/migrate, /api/blobs/..., /api/{create,copy,delete,pull,push} -> ADMIN. */
    const char *p4_inf_paths[] = {
        "/v1/files", "/v1/files/file_abc123", "/v1/files/file_abc123/content",
        "/v1/batches", "/v1/batches/batch_01", "/v1/batches/batch_01/cancel",
        "/v1/rerank", "/v1/rerank?top_n=5", "/rerank", "/rerank?top_n=3"
    };
    for (size_t i = 0; i < sizeof(p4_inf_paths) / sizeof(p4_inf_paths[0]); i++) {
        CHECK_EQ_INT(tripi_auth_classify_route("POST", p4_inf_paths[i], NULL), TRIPI_AUTH_ROUTE_INFERENCE);
        TriPiHttpReq ri = make_req("POST", p4_inf_paths[i], "tok-infer-only", NULL, NULL);
        CHECK_EQ_INT(tripi_auth_authorize_http(&auth, &ri, NULL, &p, &dec), 0);
        TriPiHttpReq rm = make_req("POST", p4_inf_paths[i], "tok-metrics-only", NULL, NULL);
        CHECK(tripi_auth_authorize_http(&auth, &rm, NULL, &p, &dec) != 0);
        CHECK_EQ_INT(dec.status, 403);
    }
    const char *p4_adm_paths[] = {
        "/v1/admin/recall/migrate", "/v1/admin/recall/migrate?dry=1",
        "/health/%2e%2e/v1/admin/recall/migrate",
        "/api/blobs/sha256:0123456789abcdef", "/api/create", "/api/copy",
        "/api/delete", "/api/pull", "/api/push",
        "//api/blobs/sha256:deadbeef", "/v1/files/%2e%2e/admin/recall/migrate"
    };
    for (size_t i = 0; i < sizeof(p4_adm_paths) / sizeof(p4_adm_paths[0]); i++) {
        CHECK_EQ_INT(tripi_auth_classify_route("POST", p4_adm_paths[i], NULL), TRIPI_AUTH_ROUTE_ADMIN);
        TriPiHttpReq ri = make_req("POST", p4_adm_paths[i], "tok-infer-only", NULL, NULL);
        CHECK(tripi_auth_authorize_http(&auth, &ri, NULL, &p, &dec) != 0);
        CHECK_EQ_INT(dec.status, 403);
    }

    TriPiHttpReq r_met_q = make_req("GET", "/metrics?format=prom", "tok-infer-only", NULL, NULL);
    CHECK(tripi_auth_authorize_http(&auth, &r_met_q, NULL, &p, &dec) != 0);
    CHECK_EQ_INT(dec.status, 403);

    /* Metrics-only key: metrics/prometheus OK; inference & admin 403 */
    r_met = make_req("GET", "/metrics", "tok-metrics-only", NULL, NULL);
    CHECK_EQ_INT(tripi_auth_authorize_http(&auth, &r_met, NULL, &p, &dec), 0);
    r_prom = make_req("GET", "/metrics/prometheus", NULL, "tok-metrics-only", NULL);
    CHECK_EQ_INT(tripi_auth_authorize_http(&auth, &r_prom, NULL, &p, &dec), 0);
    r_chat = make_req("POST", "/v1/chat/completions", "tok-metrics-only", NULL, NULL);
    CHECK(tripi_auth_authorize_http(&auth, &r_chat, NULL, &p, &dec) != 0);
    CHECK_EQ_INT(dec.status, 403);

    /* Admin-only key with admin_enabled=false -> 503 Service Unavailable! */
    r_adm = make_req("POST", "/v1/admin/drain", "tok-admin-only", NULL, NULL);
    CHECK(tripi_auth_authorize_http(&auth, &r_adm, NULL, &p, &dec) != 0);
    CHECK_EQ_INT(dec.status, 503);
    CHECK(!tripi_auth_can_mutate_model(&auth, &p));

    /* Enable admin -> admin-only key now ALLOWED on /v1/admin/... and model mutation! */
    CHECK_EQ_INT(tripi_auth_set_admin_enabled(&auth, true), 0);
    CHECK_EQ_INT(tripi_auth_authorize_http(&auth, &r_adm, NULL, &p, &dec), 0);
    CHECK(tripi_auth_can_mutate_model(&auth, &p));

    TriPiHttpReq r_blob = make_req("POST", "/api/blobs/sha256:abcd", "tok-admin-only", NULL, NULL);
    CHECK_EQ_INT(tripi_auth_authorize_http(&auth, &r_blob, NULL, &p, &dec), 0);
    const char *p4_adm_allow[] = {
        "/v1/admin/recall/migrate", "/api/create", "/api/copy", "/api/delete",
        "/api/pull", "/api/push", "/api/blobs/sha256:abcd", "/v1/recall/reindex"
    };
    for (size_t i = 0; i < sizeof(p4_adm_allow) / sizeof(p4_adm_allow[0]); i++) {
        TriPiHttpReq ra = make_req("POST", p4_adm_allow[i], "tok-admin-only", NULL, NULL);
        CHECK_EQ_INT(tripi_auth_authorize_http(&auth, &ra, NULL, &p, &dec), 0);
    }
    /* Admin-only key (without inference) is denied on partitioned /v1/recall/query and /v1/files */
    TriPiHttpReq r_adm_rec = make_req("POST", "/v1/recall/query", "tok-admin-only", NULL, NULL);
    CHECK(tripi_auth_authorize_http(&auth, &r_adm_rec, NULL, &p, &dec) != 0);
    CHECK_EQ_INT(dec.status, 403);
    /* Still denied on inference and metrics */
    r_chat = make_req("POST", "/v1/chat/completions", "tok-admin-only", NULL, NULL);
    CHECK(tripi_auth_authorize_http(&auth, &r_chat, NULL, &p, &dec) != 0);
    CHECK_EQ_INT(dec.status, 403);
    tripi_auth_destroy(&auth);

    /* ---- B. Legacy --api-key mode: NO implicit elevation to admin! ---- */
    CHECK_EQ_INT(tripi_auth_init_legacy_key(&auth, "legacy-master-key", err, sizeof(err)), 0);
    /* Cannot enable admin in legacy mode */
    CHECK(tripi_auth_set_admin_enabled(&auth, true) != 0);

    CHECK_EQ_INT(tripi_auth_authorize_http(&auth, &r_health, NULL, &p, &dec), 0);
    CHECK_EQ_INT(tripi_auth_authorize_http(&auth, &r_ready, NULL, &p, &dec), 0);

    /* Missing/wrong key -> 401 */
    TriPiHttpReq r_leg_miss = make_req("POST", "/v1/chat/completions", NULL, NULL, NULL);
    CHECK(tripi_auth_authorize_http(&auth, &r_leg_miss, NULL, &p, &dec) != 0);
    CHECK_EQ_INT(dec.status, 401);

    TriPiHttpReq r_leg_bad = make_req("POST", "/v1/chat/completions", "wrong-key", NULL, NULL);
    CHECK(tripi_auth_authorize_http(&auth, &r_leg_bad, NULL, &p, &dec) != 0);
    CHECK_EQ_INT(dec.status, 401);

    /* Valid legacy key: inference & metrics & recall allowed */
    TriPiHttpReq r_leg_inf = make_req("POST", "/v1/chat/completions", "legacy-master-key", NULL, NULL);
    CHECK_EQ_INT(tripi_auth_authorize_http(&auth, &r_leg_inf, NULL, &p, &dec), 0);
    CHECK(p.authenticated);

    TriPiHttpReq r_leg_met = make_req("GET", "/metrics/prometheus", NULL, "legacy-master-key", NULL);
    CHECK_EQ_INT(tripi_auth_authorize_http(&auth, &r_leg_met, NULL, &p, &dec), 0);

    TriPiHttpReq r_leg_rec = make_req("POST", "/v1/recall/query", "legacy-master-key", NULL, NULL);
    CHECK_EQ_INT(tripi_auth_authorize_http(&auth, &r_leg_rec, NULL, &p, &dec), 0);

    /* Valid legacy key DENIED (403) on /v1/admin/... and model mutation — even with X-Tenant-Id: admin! */
    const char *admin_paths[] = {
        "/v1/admin/drain", "/v1/admin/models/m1/unload", "/v1/admin/recall/migrate",
        "/api/create", "/api/copy", "/api/delete", "/api/pull", "/api/push", "/api/blobs/x"
    };
    for (size_t i = 0; i < sizeof(admin_paths) / sizeof(admin_paths[0]); i++) {
        TriPiHttpReq r_leg_adm = make_req("POST", admin_paths[i], "legacy-master-key", NULL, "admin");
        CHECK(tripi_auth_authorize_http(&auth, &r_leg_adm, NULL, &p, &dec) != 0);
        CHECK_EQ_INT(dec.status, 403);
        CHECK(!tripi_auth_can_mutate_model(&auth, &p));
    }
    tripi_auth_destroy(&auth);

    /* ---- C. Legacy no-auth mode: inference & metrics allowed; admin disabled (503) ---- */
    CHECK_EQ_INT(tripi_auth_init_none(&auth, err, sizeof(err)), 0);
    TriPiHttpReq r_noauth_inf = make_req("POST", "/v1/chat/completions", NULL, NULL, "admin");
    CHECK_EQ_INT(tripi_auth_authorize_http(&auth, &r_noauth_inf, NULL, &p, &dec), 0);
    CHECK(!tripi_auth_can_mutate_model(&auth, &p));

    TriPiHttpReq r_noauth_met = make_req("GET", "/metrics", NULL, NULL, NULL);
    CHECK_EQ_INT(tripi_auth_authorize_http(&auth, &r_noauth_met, NULL, &p, &dec), 0);

    TriPiHttpReq r_noauth_adm = make_req("POST", "/v1/admin/drain", NULL, NULL, "admin");
    CHECK(tripi_auth_authorize_http(&auth, &r_noauth_adm, NULL, &p, &dec) != 0);
    CHECK_EQ_INT(dec.status, 503);
    tripi_auth_destroy(&auth);

    g_tests_run++;
}

/* ============================================================================
 * 5. Tenant Spoof Rejection & Legacy Tenant Namespace Parity
 * ============================================================================ */
static void test_tenant_spoof_and_legacy_parity(void) {
    char h1[TRIPI_SHA256_HEX];
    sha256_str_hex("scoped-acme-tok", h1);
    char cfg[512], err[256], eff[64];
    int st = 0;
    TriPiAuth auth = {0};
    TriPiAuthPrincipal p;
    TriPiHttpAuthzDecision dec;

    /* Scoped mode */
    snprintf(cfg, sizeof(cfg),
        "{\"keys\":[{\"key_sha256\":\"%s\",\"tenant_id\":\"acme\","
        "\"scopes\":[\"inference\"],\"rpm\":10,\"max_concurrent\":1,\"tpm\":1000}]}", h1);
    CHECK_EQ_INT(tripi_auth_init_from_json(&auth, cfg, strlen(cfg), err, sizeof(err)), 0);

    /* Matching header & body -> OK */
    TriPiHttpReq r_ok = make_req("POST", "/v1/chat/completions", "scoped-acme-tok", NULL, "acme");
    CHECK_EQ_INT(tripi_auth_authorize_http(&auth, &r_ok, NULL, &p, &dec), 0);
    CHECK_EQ_INT(tripi_auth_resolve_tenant(&auth, &p, &r_ok, "acme", 4, eff, sizeof(eff), &st, err, sizeof(err)), 0);
    CHECK_STREQ(eff, "acme");

    /* Omitted header & body -> resolves to authenticated principal's tenant */
    TriPiHttpReq r_omit = make_req("POST", "/v1/chat/completions", "scoped-acme-tok", NULL, NULL);
    CHECK_EQ_INT(tripi_auth_authorize_http(&auth, &r_omit, NULL, &p, &dec), 0);
    CHECK_EQ_INT(tripi_auth_resolve_tenant(&auth, &p, &r_omit, NULL, 0, eff, sizeof(eff), &st, err, sizeof(err)), 0);
    CHECK_STREQ(eff, "acme");

    /* Header spoof via X-Tenant-Id -> rejected at pre-body authz with 403! */
    TriPiHttpReq r_spoof_hdr = make_req("POST", "/v1/chat/completions", "scoped-acme-tok", NULL, "victim");
    CHECK(tripi_auth_authorize_http(&auth, &r_spoof_hdr, NULL, &p, &dec) != 0);
    CHECK_EQ_INT(dec.status, 403);

    /* Header spoof via X-TriPi-Tenant -> rejected at pre-body authz with 403! */
    const char *raw_tripi_spoof =
        "Authorization: Bearer scoped-acme-tok\r\n"
        "X-TriPi-Tenant: victim\r\n\r\n";
    TriPiAuthExtractedHeaders ext;
    CHECK_EQ_INT(tripi_auth_parse_header_block(raw_tripi_spoof, strlen(raw_tripi_spoof), &ext, err, sizeof(err)), 0);
    CHECK(tripi_auth_authorize_extracted(&auth, "POST", "/v1/chat/completions", 0, &ext, NULL, &p, &dec) != 0);
    CHECK_EQ_INT(dec.status, 403);

    /* JSON body tenant spoof -> rejected with 403! */
    CHECK(tripi_auth_resolve_tenant(&auth, &p, &r_omit, "victim", 6, eff, sizeof(eff), &st, err, sizeof(err)) != 0);
    CHECK_EQ_INT(st, 403);

    /* Invalid/NUL/truncated tenant -> rejected with 400! */
    const char nul_ten[5] = { 'a', 'c', '\0', 'm', 'e' };
    CHECK(tripi_auth_resolve_tenant(&auth, &p, &r_omit, nul_ten, sizeof(nul_ten), eff, sizeof(eff), &st, err, sizeof(err)) != 0);
    CHECK_EQ_INT(st, 400);

    CHECK(tripi_auth_resolve_tenant(&auth, &p, &r_omit, "../etc", 6, eff, sizeof(eff), &st, err, sizeof(err)) != 0);
    CHECK_EQ_INT(st, 400);

    TriPiHttpReq r_trunc = r_omit;
    r_trunc.tenant_hdr_truncated = true;
    CHECK(tripi_auth_resolve_tenant(&auth, &p, &r_trunc, NULL, 0, eff, sizeof(eff), &st, err, sizeof(err)) != 0);
    CHECK_EQ_INT(st, 400);
    tripi_auth_destroy(&auth);

    /* Legacy --api-key tenant parity with resolve_http_tenant_id_parts() */
    CHECK_EQ_INT(tripi_auth_init_legacy_key(&auth, "secret-xyz", err, sizeof(err)), 0);
    TriPiHttpReq r_leg = make_req("POST", "/v1/chat/completions", "secret-xyz", NULL, NULL);
    CHECK_EQ_INT(tripi_auth_authorize_http(&auth, &r_leg, NULL, &p, &dec), 0);

    char exp_ahash[TRIPI_SHA256_HEX], exp_thash[TRIPI_SHA256_HEX], exp_out[64];
    sha256_str_hex("Bearer secret-xyz", exp_ahash);
    snprintf(exp_out, sizeof(exp_out), "auth_%.16s", exp_ahash);
    CHECK_EQ_INT(tripi_auth_resolve_tenant(&auth, &p, &r_leg, NULL, 0, eff, sizeof(eff), &st, err, sizeof(err)), 0);
    CHECK_STREQ(eff, exp_out);

    sha256_str_hex("sub-tenant", exp_thash);
    snprintf(exp_out, sizeof(exp_out), "auth_%.16s_%.16s", exp_ahash, exp_thash);
    CHECK_EQ_INT(tripi_auth_resolve_tenant(&auth, &p, &r_leg, "sub-tenant", 10, eff, sizeof(eff), &st, err, sizeof(err)), 0);
    CHECK_STREQ(eff, exp_out);

    /* Legacy oversized (>63) or invalid tenant ID rejected with 400 across ALL modes */
    char long64[65];
    memset(long64, 'x', 64);
    long64[64] = '\0';
    CHECK(tripi_auth_resolve_tenant(&auth, &p, &r_leg, long64, 64, eff, sizeof(eff), &st, err, sizeof(err)) != 0);
    CHECK_EQ_INT(st, 400);
    CHECK(tripi_auth_resolve_tenant(&auth, &p, &r_leg, "../escape", 9, eff, sizeof(eff), &st, err, sizeof(err)) != 0);
    CHECK_EQ_INT(st, 400);
    CHECK(tripi_auth_resolve_tenant(&auth, &p, &r_leg, "bad tenant", 10, eff, sizeof(eff), &st, err, sizeof(err)) != 0);
    CHECK_EQ_INT(st, 400);
    tripi_auth_destroy(&auth);

    /* Legacy no-auth tenant parity + strict tenant_id_valid enforcement */
    CHECK_EQ_INT(tripi_auth_init_none(&auth, err, sizeof(err)), 0);
    TriPiHttpReq r_anon = make_req("POST", "/v1/chat/completions", NULL, NULL, NULL);
    CHECK_EQ_INT(tripi_auth_authorize_http(&auth, &r_anon, NULL, &p, &dec), 0);
    CHECK_EQ_INT(tripi_auth_resolve_tenant(&auth, &p, &r_anon, NULL, 0, eff, sizeof(eff), &st, err, sizeof(err)), 0);
    CHECK_STREQ(eff, "default");
    CHECK_EQ_INT(tripi_auth_resolve_tenant(&auth, &p, &r_anon, "team-a", 6, eff, sizeof(eff), &st, err, sizeof(err)), 0);
    CHECK_STREQ(eff, "team-a");
    CHECK(tripi_auth_resolve_tenant(&auth, &p, &r_anon, "../escape", 9, eff, sizeof(eff), &st, err, sizeof(err)) != 0);
    CHECK_EQ_INT(st, 400);
    TriPiHttpReq r_bad_hdr = make_req("POST", "/v1/chat/completions", NULL, NULL, "../bad");
    CHECK(tripi_auth_authorize_http(&auth, &r_bad_hdr, NULL, &p, &dec) != 0);
    CHECK_EQ_INT(dec.status, 400);
    tripi_auth_destroy(&auth);

    g_tests_run++;
}

/* ============================================================================
 * 6. R2 Partitioned Recall / Tool-Archive / Scope-Isolation Policy
 * ============================================================================ */
static void test_recall_isolation_guard(void) {
    char h1[TRIPI_SHA256_HEX], h_met[TRIPI_SHA256_HEX], h_inf[TRIPI_SHA256_HEX];
    sha256_str_hex("recall-full-key", h1);
    sha256_str_hex("recall-metrics-key", h_met);
    sha256_str_hex("recall-infer-key", h_inf);
    char cfg[1536], err[256], diag[256];
    int st = 0;
    bool inject = true, eff_auto = true;
    TriPiAuth auth = {0};

    snprintf(cfg, sizeof(cfg),
        "{\"keys\":["
        "{\"key_sha256\":\"%s\",\"tenant_id\":\"acme\","
        " \"scopes\":[\"inference\",\"metrics\",\"admin\"],\"rpm\":10,\"max_concurrent\":2,\"tpm\":1000},"
        "{\"key_sha256\":\"%s\",\"tenant_id\":\"obs\","
        " \"scopes\":[\"metrics\"],\"rpm\":10,\"max_concurrent\":2,\"tpm\":1000},"
        "{\"key_sha256\":\"%s\",\"tenant_id\":\"beta\","
        " \"scopes\":[\"inference\"],\"rpm\":10,\"max_concurrent\":2,\"tpm\":1000}"
        "]}", h1, h_met, h_inf);
    CHECK_EQ_INT(tripi_auth_init_from_json(&auth, cfg, strlen(cfg), err, sizeof(err)), 0);

    /* Unscoped shared recall guard still fails closed (403) in scoped mode */
    CHECK(!tripi_auth_recall_allowed(&auth, &st, err, sizeof(err)));
    CHECK_EQ_INT(st, 403);
    CHECK(tripi_auth_route_requires_quota(TRIPI_AUTH_ROUTE_RECALL));

    /* Partitioned tenant/conversation recall endpoints PERMITTED with inference scope + valid tenant_id */
    const char *part_eps[] = {
        "/v1/recall/query", "/v1/recall/ingest", "/v1/recall/compress", "/v1/recall/range"
    };
    for (size_t i = 0; i < sizeof(part_eps) / sizeof(part_eps[0]); i++) {
        TriPiHttpReq r = make_req("POST", part_eps[i], "recall-infer-key", NULL, "beta");
        TriPiAuthPrincipal p;
        TriPiHttpAuthzDecision dec;
        CHECK_EQ_INT(tripi_auth_authorize_http(&auth, &r, NULL, &p, &dec), 0);
        CHECK_STREQ(p.tenant_id, "beta");

        /* Cross-tenant header spoof rejected 403 */
        TriPiHttpReq r_spoof = make_req("POST", part_eps[i], "recall-infer-key", NULL, "acme");
        CHECK(tripi_auth_authorize_http(&auth, &r_spoof, NULL, &p, &dec) != 0);
        CHECK_EQ_INT(dec.status, 403);

        /* Metrics-only key (no inference scope) rejected 403 */
        TriPiHttpReq r_met = make_req("POST", part_eps[i], "recall-metrics-key", NULL, NULL);
        CHECK(tripi_auth_authorize_http(&auth, &r_met, NULL, &p, &dec) != 0);
        CHECK_EQ_INT(dec.status, 403);
    }

    /* /v1/recall/reindex requires admin scope + admin_enabled in scoped mode */
    {
        TriPiAuthPrincipal p;
        TriPiHttpAuthzDecision dec;
        TriPiHttpReq r_inf_re = make_req("POST", "/v1/recall/reindex", "recall-infer-key", NULL, NULL);
        CHECK(tripi_auth_authorize_http(&auth, &r_inf_re, NULL, &p, &dec) != 0);
        CHECK_EQ_INT(dec.status, 403);

        TriPiHttpReq r_adm_re = make_req("POST", "/v1/recall/reindex", "recall-full-key", NULL, NULL);
        CHECK(tripi_auth_authorize_http(&auth, &r_adm_re, NULL, &p, &dec) != 0);
        CHECK_EQ_INT(dec.status, 503);

        CHECK_EQ_INT(tripi_auth_set_admin_enabled(&auth, true), 0);
        CHECK_EQ_INT(tripi_auth_authorize_http(&auth, &r_adm_re, NULL, &p, &dec), 0);
        CHECK_EQ_INT(tripi_auth_set_admin_enabled(&auth, false), 0);
    }

    /* Per-request check: NULL principal still fails closed; valid scoped principal PERMITTED */
    CHECK_EQ_INT(tripi_auth_check_recall_request(&auth, NULL, false, true, &inject, &st, err, sizeof(err)), 0);
    CHECK(!inject);
    CHECK(tripi_auth_check_recall_request(&auth, NULL, true, false, &inject, &st, err, sizeof(err)) != 0);
    CHECK_EQ_INT(st, 403);
    CHECK(!inject);

    {
        TriPiHttpReq r_ok = make_req("POST", "/v1/chat/completions", "recall-infer-key", NULL, NULL);
        TriPiAuthPrincipal p_ok;
        TriPiHttpAuthzDecision dec;
        CHECK_EQ_INT(tripi_auth_authorize_http(&auth, &r_ok, NULL, &p_ok, &dec), 0);
        CHECK_EQ_INT(tripi_auth_check_recall_request(&auth, &p_ok, false, true, &inject, &st, err, sizeof(err)), 0);
        CHECK(inject);
        CHECK_EQ_INT(tripi_auth_check_recall_request(&auth, &p_ok, true, false, &inject, &st, err, sizeof(err)), 0);
        CHECK(inject);

        /* Resolve scoped recall partitions cleanly in SCOPED mode */
        TriPiAuthRecallScopePolicy pol;
        CHECK_EQ_INT(tripi_auth_resolve_recall_scope(
            &auth, &p_ok, &r_ok, TRIPI_AUTH_RECALL_OP_INGEST,
            NULL, 0, "conv-42", 7, NULL, true, &pol, &st, err, sizeof(err)), 0);
        CHECK_EQ_INT(pol.partition, TRIPI_AUTH_RECALL_PART_CONVERSATION);
        CHECK_STREQ(pol.tenant_id, "beta");
        CHECK_STREQ(pol.conv_id, "conv-42");
        CHECK(pol.is_private);
        CHECK(!pol.allow_repo_read);

        /* Scoped principal CANNOT write into global repo */
        CHECK(tripi_auth_resolve_recall_scope(
            &auth, &p_ok, &r_ok, TRIPI_AUTH_RECALL_OP_INGEST,
            NULL, 0, NULL, 0, "repo", false, &pol, &st, err, sizeof(err)) != 0);
        CHECK_EQ_INT(st, 403);

        /* Scoped principal CANNOT spoof body tenant_id */
        CHECK(tripi_auth_resolve_recall_scope(
            &auth, &p_ok, &r_ok, TRIPI_AUTH_RECALL_OP_INGEST,
            "acme", 4, "conv-1", 6, NULL, false, &pol, &st, err, sizeof(err)) != 0);
        CHECK_EQ_INT(st, 403);

        /* Scoped query allows allow_repo_read when requested */
        CHECK_EQ_INT(tripi_auth_resolve_recall_scope(
            &auth, &p_ok, &r_ok, TRIPI_AUTH_RECALL_OP_QUERY,
            NULL, 0, NULL, 0, NULL, true, &pol, &st, err, sizeof(err)), 0);
        CHECK_EQ_INT(pol.partition, TRIPI_AUTH_RECALL_PART_TENANT);
        CHECK_STREQ(pol.tenant_id, "beta");
        CHECK(pol.is_private && pol.allow_repo_read);
    }

    /* Startup config check: strict_reject=true rejects global --recall-auto; strict_reject=false disables it */
    CHECK_EQ_INT(tripi_auth_validate_startup_recall_config(
        &auth, true, false, true, true, &eff_auto, diag, sizeof(diag)), -1);
    CHECK(!eff_auto);
    CHECK(strstr(diag, "--recall-auto") != NULL);

    CHECK_EQ_INT(tripi_auth_validate_startup_recall_config(
        &auth, true, false, true, false, &eff_auto, diag, sizeof(diag)), 1);
    CHECK(!eff_auto);
    CHECK(strstr(diag, "disabling") != NULL);

    CHECK_EQ_INT(tripi_auth_validate_startup_recall_config(
        &auth, true, false, false, true, &eff_auto, diag, sizeof(diag)), 1);
    CHECK(!eff_auto);
    tripi_auth_destroy(&auth);

    /* LEGACY_KEY mode: scoped ingests NEVER leak or fall back into global repo */
    CHECK_EQ_INT(tripi_auth_init_legacy_key(&auth, "leg-key", err, sizeof(err)), 0);
    CHECK(tripi_auth_recall_allowed(&auth, &st, err, sizeof(err)));
    CHECK_EQ_INT(st, 200);
    CHECK_EQ_INT(tripi_auth_check_recall_request(&auth, NULL, false, true, &inject, &st, err, sizeof(err)), 0);
    CHECK(inject);
    CHECK_EQ_INT(tripi_auth_validate_startup_recall_config(
        &auth, true, false, true, true, &eff_auto, diag, sizeof(diag)), 0);
    CHECK(eff_auto);
    {
        TriPiHttpReq r_leg = make_req("POST", "/v1/recall/ingest", "leg-key", NULL, NULL);
        TriPiAuthPrincipal p_leg;
        TriPiHttpAuthzDecision dec;
        CHECK_EQ_INT(tripi_auth_authorize_http(&auth, &r_leg, NULL, &p_leg, &dec), 0);

        TriPiAuthRecallScopePolicy pol;
        /* Unspecified scope ingest under LEGACY_KEY stays inside private derived tenant partition */
        CHECK_EQ_INT(tripi_auth_resolve_recall_scope(
            &auth, &p_leg, &r_leg, TRIPI_AUTH_RECALL_OP_INGEST,
            NULL, 0, NULL, 0, NULL, true, &pol, &st, err, sizeof(err)), 0);
        CHECK_EQ_INT(pol.partition, TRIPI_AUTH_RECALL_PART_TENANT);
        CHECK(pol.is_private && !pol.allow_repo_read);
        CHECK(strncmp(pol.tenant_id, "auth_", 5u) == 0);

        /* Conversation-scoped ingest under LEGACY_KEY stays strictly partitioned */
        CHECK_EQ_INT(tripi_auth_resolve_recall_scope(
            &auth, &p_leg, &r_leg, TRIPI_AUTH_RECALL_OP_INGEST,
            "team-x", 6, "conv-9", 6, "conversation", false, &pol, &st, err, sizeof(err)), 0);
        CHECK_EQ_INT(pol.partition, TRIPI_AUTH_RECALL_PART_CONVERSATION);
        CHECK(pol.is_private && !pol.allow_repo_read);
        CHECK_STREQ(pol.conv_id, "conv-9");

        /* Explicit scope='repo' on ingest in LEGACY_KEY mode REJECTED (never writes global repo) */
        CHECK(tripi_auth_resolve_recall_scope(
            &auth, &p_leg, &r_leg, TRIPI_AUTH_RECALL_OP_INGEST,
            NULL, 0, NULL, 0, "repo", false, &pol, &st, err, sizeof(err)) != 0);
        CHECK_EQ_INT(st, 403);

        /* Malformed tenant/conv in LEGACY_KEY mode fails closed 400 (NEVER falls back to repo) */
        CHECK(tripi_auth_resolve_recall_scope(
            &auth, &p_leg, &r_leg, TRIPI_AUTH_RECALL_OP_INGEST,
            "../evil", 7, NULL, 0, NULL, false, &pol, &st, err, sizeof(err)) != 0);
        CHECK_EQ_INT(st, 400);
        CHECK(tripi_auth_resolve_recall_scope(
            &auth, &p_leg, &r_leg, TRIPI_AUTH_RECALL_OP_INGEST,
            NULL, 0, "../badconv", 10, NULL, false, &pol, &st, err, sizeof(err)) != 0);
        CHECK_EQ_INT(st, 400);
    }
    tripi_auth_destroy(&auth);

    /* NONE mode: scoped ingests NEVER leak or fall back into global repo! */
    CHECK_EQ_INT(tripi_auth_init_none(&auth, err, sizeof(err)), 0);
    {
        TriPiHttpReq r_none = make_req("POST", "/v1/recall/ingest", NULL, NULL, NULL);
        TriPiAuthPrincipal p_none;
        TriPiHttpAuthzDecision dec;
        CHECK_EQ_INT(tripi_auth_authorize_http(&auth, &r_none, NULL, &p_none, &dec), 0);

        TriPiAuthRecallScopePolicy pol;
        /* Tenant-scoped ingest in NONE mode -> private TENANT partition (NOT global repo!) */
        CHECK_EQ_INT(tripi_auth_resolve_recall_scope(
            &auth, &p_none, &r_none, TRIPI_AUTH_RECALL_OP_INGEST,
            "team-local", 10, NULL, 0, NULL, false, &pol, &st, err, sizeof(err)), 0);
        CHECK_EQ_INT(pol.partition, TRIPI_AUTH_RECALL_PART_TENANT);
        CHECK(pol.is_private && !pol.allow_repo_read);
        CHECK_STREQ(pol.tenant_id, "team-local");

        /* Conversation-scoped ingest in NONE mode (even without explicit tenant) -> private CONV */
        CHECK_EQ_INT(tripi_auth_resolve_recall_scope(
            &auth, &p_none, &r_none, TRIPI_AUTH_RECALL_OP_INGEST,
            NULL, 0, "sess-1", 6, NULL, false, &pol, &st, err, sizeof(err)), 0);
        CHECK_EQ_INT(pol.partition, TRIPI_AUTH_RECALL_PART_CONVERSATION);
        CHECK(pol.is_private && !pol.allow_repo_read);
        CHECK_STREQ(pol.tenant_id, "default");
        CHECK_STREQ(pol.conv_id, "sess-1");

        /* Invalid tenant or conflicting scope='repo' with tenant/conv fails closed 400 (NEVER falls back!) */
        CHECK(tripi_auth_resolve_recall_scope(
            &auth, &p_none, &r_none, TRIPI_AUTH_RECALL_OP_INGEST,
            "../bad", 6, NULL, 0, NULL, false, &pol, &st, err, sizeof(err)) != 0);
        CHECK_EQ_INT(st, 400);
        CHECK(tripi_auth_resolve_recall_scope(
            &auth, &p_none, &r_none, TRIPI_AUTH_RECALL_OP_INGEST,
            "team-local", 10, NULL, 0, "repo", false, &pol, &st, err, sizeof(err)) != 0);
        CHECK_EQ_INT(st, 400);
        CHECK(tripi_auth_resolve_recall_scope(
            &auth, &p_none, &r_none, TRIPI_AUTH_RECALL_OP_INGEST,
            NULL, 0, NULL, 0, "tenant", false, &pol, &st, err, sizeof(err)) != 0);
        CHECK_EQ_INT(st, 400);
        CHECK(tripi_auth_resolve_recall_scope(
            &auth, &p_none, &r_none, TRIPI_AUTH_RECALL_OP_INGEST,
            NULL, 0, NULL, 0, "conversation", false, &pol, &st, err, sizeof(err)) != 0);
        CHECK_EQ_INT(st, 400);

        /* Truly unscoped local NONE-mode ingest still targets REPO */
        CHECK_EQ_INT(tripi_auth_resolve_recall_scope(
            &auth, &p_none, &r_none, TRIPI_AUTH_RECALL_OP_INGEST,
            NULL, 0, NULL, 0, NULL, false, &pol, &st, err, sizeof(err)), 0);
        CHECK_EQ_INT(pol.partition, TRIPI_AUTH_RECALL_PART_REPO);
        CHECK(!pol.is_private);
    }
    tripi_auth_destroy(&auth);

    g_tests_run++;
}

/* ============================================================================
 * 7. Shared Per-Tenant Quotas, Window Reset, Partial Reconcile & Lease Safety
 * ============================================================================ */
static void test_shared_quotas_and_lease_invariants(void) {
    char ha1[TRIPI_SHA256_HEX], ha2[TRIPI_SHA256_HEX], hb1[TRIPI_SHA256_HEX];
    sha256_str_hex("acme-key-1", ha1);
    sha256_str_hex("acme-key-2", ha2);
    sha256_str_hex("beta-key-1", hb1);

    char cfg[2048], err[256];
    snprintf(cfg, sizeof(cfg),
        "{\"admin_enabled\":true,\"keys\":["
        "  {\"key_id\":\"a1\",\"key_sha256\":\"%s\",\"tenant_id\":\"acme\","
        "   \"scopes\":[\"inference\",\"admin\"],\"rpm\":3,\"max_concurrent\":2,\"tpm\":1000},"
        "  {\"key_id\":\"a2\",\"key_sha256\":\"%s\",\"tenant_id\":\"acme\","
        "   \"scopes\":[\"inference\",\"metrics\"],\"rpm\":3,\"max_concurrent\":2,\"tpm\":1000},"
        "  {\"key_id\":\"b1\",\"key_sha256\":\"%s\",\"tenant_id\":\"beta\","
        "   \"scopes\":[\"inference\"],\"rpm\":10,\"max_concurrent\":2,\"tpm\":5000}"
        "]}", ha1, ha2, hb1);

    TriPiAuth auth = {0};
    CHECK_EQ_INT(tripi_auth_init_from_json(&auth, cfg, strlen(cfg), err, sizeof(err)), 0);

    FakeClock fc = { PTHREAD_MUTEX_INITIALIZER, 100.0 };
    tripi_auth_set_clock(&auth, fake_clock_fn, &fc);

    TriPiHttpReq r_a1 = make_req("POST", "/v1/chat/completions", "acme-key-1", NULL, NULL);
    TriPiHttpReq r_a2 = make_req("POST", "/v1/chat/completions", NULL, "acme-key-2", NULL);
    TriPiHttpReq r_b1 = make_req("POST", "/v1/chat/completions", "beta-key-1", NULL, NULL);
    TriPiAuthPrincipal pa1, pa2, pb1;
    TriPiHttpAuthzDecision dec;
    CHECK_EQ_INT(tripi_auth_authorize_http(&auth, &r_a1, NULL, &pa1, &dec), 0);
    CHECK_EQ_INT(tripi_auth_authorize_http(&auth, &r_a2, NULL, &pa2, &dec), 0);
    CHECK_EQ_INT(tripi_auth_authorize_http(&auth, &r_b1, NULL, &pb1, &dec), 0);
    CHECK_EQ_U64(pa1.tenant_index, pa2.tenant_index); /* both keys share tenant bucket */

    /* Zero-release-before-acquire & reconcile-before-acquire assertions */
    TriPiAuthQuotaLease unacq;
    tripi_auth_quota_lease_init(&unacq);
    CHECK(!tripi_auth_quota_lease_is_active(&unacq));
    CHECK_EQ_INT(tripi_auth_quota_release(&unacq), TRIPI_AUTH_LEASE_ERR_NOT_ACQUIRED);
    CHECK_EQ_INT(tripi_auth_quota_reconcile(&unacq, 10, 10), TRIPI_AUTH_LEASE_ERR_NOT_ACQUIRED);

    TriPiAuthQuotaSnapshot snap;
    CHECK_EQ_INT(tripi_auth_tenant_quota_snapshot(&auth, "acme", &snap), 0);
    CHECK_EQ_U64(snap.in_flight, 0);
    CHECK_EQ_U64(snap.total_releases, 0);

    /* Acquire 1 via key a1 (600 tokens) + Acquire 2 via key a2 (300 tokens) */
    TriPiAuthQuotaLease l1, l2, l3, lctrl, lb;
    tripi_auth_quota_lease_init(&l1);
    tripi_auth_quota_lease_init(&l2);
    tripi_auth_quota_lease_init(&l3);
    tripi_auth_quota_lease_init(&lctrl);
    tripi_auth_quota_lease_init(&lb);
    TriPiAuthQuotaResult qr;

    CHECK_EQ_INT(tripi_auth_quota_acquire(&auth, &pa1, 600, &l1, &qr), TRIPI_AUTH_QUOTA_OK);
    CHECK(qr.allowed && tripi_auth_quota_lease_is_active(&l1));

    /* Re-acquiring on an already-active lease handle is rejected cleanly */
    CHECK_EQ_INT(tripi_auth_quota_acquire(&auth, &pa1, 10, &l1, &qr), TRIPI_AUTH_QUOTA_ERR_INVALID);

    CHECK_EQ_INT(tripi_auth_quota_acquire(&auth, &pa2, 300, &l2, &qr), TRIPI_AUTH_QUOTA_OK);
    CHECK(qr.allowed && tripi_auth_quota_lease_is_active(&l2));

    /* 3rd concurrent acquire on acme (via either key) -> 429 concurrency + Retry-After: 1 */
    CHECK_EQ_INT(tripi_auth_quota_acquire(&auth, &pa1, 50, &l3, &qr), TRIPI_AUTH_QUOTA_DENY_CONCURRENT);
    CHECK(!qr.allowed);
    CHECK_EQ_INT(qr.http_status, 429);
    CHECK_EQ_INT(qr.retry_after_s, 1);
    CHECK(!tripi_auth_quota_lease_is_active(&l3));
    /* Failed acquire MUST NOT permit release! */
    CHECK_EQ_INT(tripi_auth_quota_release(&l3), TRIPI_AUTH_LEASE_ERR_NOT_ACQUIRED);

    /* Control / health / metrics / admin ops stay usable during inference saturation! */
    CHECK_EQ_INT(tripi_auth_quota_acquire_for_route(&auth, TRIPI_AUTH_ROUTE_ADMIN, &pa1, 0, &lctrl, &qr),
                 TRIPI_AUTH_QUOTA_OK);
    CHECK_EQ_INT(tripi_auth_quota_release(&lctrl), TRIPI_AUTH_LEASE_OK);
    CHECK_EQ_INT(tripi_auth_quota_release(&lctrl), TRIPI_AUTH_LEASE_ERR_ALREADY_RELEASED);

    /* Independent tenant beta is unaffected by acme's saturation */
    CHECK_EQ_INT(tripi_auth_quota_acquire(&auth, &pb1, 500, &lb, &qr), TRIPI_AUTH_QUOTA_OK);
    CHECK_EQ_INT(tripi_auth_quota_release(&lb), TRIPI_AUTH_LEASE_OK);

    /* Partial generation reconcile on l1: reserved 600, actual 100 prompt + 50 gen = 150 (refunds 450) */
    CHECK_EQ_INT(tripi_auth_quota_reconcile(&l1, 100, 50), TRIPI_AUTH_LEASE_OK);
    /* Second reconcile on l1 is rejected cleanly (once-only!) */
    CHECK_EQ_INT(tripi_auth_quota_reconcile(&l1, 0, 0), TRIPI_AUTH_LEASE_ERR_ALREADY_RECONCILED);

    CHECK_EQ_INT(tripi_auth_tenant_quota_snapshot(&auth, "acme", &snap), 0);
    CHECK_EQ_U64(snap.in_flight, 2);
    CHECK_EQ_U64(snap.requests_in_window, 2);
    CHECK_EQ_U64(snap.tokens_in_window, 450); /* 150 + 300 */

    /* Release l1 EXACTLY ONCE (second release rejected without decrementing in_flight) */
    CHECK_EQ_INT(tripi_auth_quota_release(&l1), TRIPI_AUTH_LEASE_OK);
    CHECK(!tripi_auth_quota_lease_is_active(&l1));
    CHECK_EQ_INT(tripi_auth_quota_release(&l1), TRIPI_AUTH_LEASE_ERR_ALREADY_RELEASED);
    CHECK_EQ_INT(tripi_auth_quota_reconcile(&l1, 1, 1), TRIPI_AUTH_LEASE_ERR_ALREADY_RELEASED);

    /* TPM saturation check: 450 used out of 1000 -> requesting 600 denied (429 + Retry-After) */
    fake_clock_set(&fc, 145.2); /* 14.8s left -> Retry-After = 15 */
    CHECK_EQ_INT(tripi_auth_quota_acquire(&auth, &pa2, 600, &l3, &qr), TRIPI_AUTH_QUOTA_DENY_TPM);
    CHECK_EQ_INT(qr.http_status, 429);
    CHECK_EQ_INT(qr.retry_after_s, 15);

    /* Requesting 550 succeeds (450 + 550 == 1000, RPM now 3/3) */
    CHECK_EQ_INT(tripi_auth_quota_acquire(&auth, &pa2, 550, &l3, &qr), TRIPI_AUTH_QUOTA_OK);
    /* Release l2 so concurrency is 1/2, leaving RPM 3/3 saturated */
    CHECK_EQ_INT(tripi_auth_quota_reconcile(&l2, 200, 150), TRIPI_AUTH_LEASE_OK); /* overrun +50 -> 1050 */
    CHECK_EQ_INT(tripi_auth_quota_release(&l2), TRIPI_AUTH_LEASE_OK);

    fake_clock_set(&fc, 159.9); /* 0.1s left -> Retry-After = 1 */
    TriPiAuthQuotaLease l4;
    tripi_auth_quota_lease_init(&l4);
    CHECK_EQ_INT(tripi_auth_quota_acquire(&auth, &pa1, 1, &l4, &qr), TRIPI_AUTH_QUOTA_DENY_RPM);
    CHECK_EQ_INT(qr.http_status, 429);
    CHECK_EQ_INT(qr.retry_after_s, 1);

    /* Sliding window at t=160.1s: l1 & l2 (at t=100.0s) have expired, while l3 (at t=145.2s)
     * REMAINS inside the 60s sliding window [100.1, 160.1] — preventing 2x boundary bursts! */
    fake_clock_advance(&fc, 0.2); /* t = 160.1s */
    /* Reconcile l3 (reserved 550 at t=145.2s, actual 60+40=100): updates l3's live sliding bucket */
    CHECK_EQ_INT(tripi_auth_quota_reconcile(&l3, 60, 40), TRIPI_AUTH_LEASE_OK);
    CHECK_EQ_INT(tripi_auth_tenant_quota_snapshot(&auth, "acme", &snap), 0);
    CHECK_EQ_U64(snap.tokens_in_window, 100);
    CHECK_EQ_U64(snap.requests_in_window, 1);
    CHECK_EQ_U64(snap.in_flight, 1); /* l3 still active */

    /* Two more requests fit (total 3/3 RPM with l3), while a 4th in [145.2, 160.2] is DENIED */
    CHECK_EQ_INT(tripi_auth_quota_acquire(&auth, &pa1, 400, &l4, &qr), TRIPI_AUTH_QUOTA_OK);
    CHECK_EQ_INT(tripi_auth_quota_release(&l3), TRIPI_AUTH_LEASE_OK);
    CHECK_EQ_INT(tripi_auth_quota_reconcile(&l4, 100, 100), TRIPI_AUTH_LEASE_OK);
    CHECK_EQ_INT(tripi_auth_quota_release(&l4), TRIPI_AUTH_LEASE_OK);

    TriPiAuthQuotaLease l5, l6;
    tripi_auth_quota_lease_init(&l5);
    tripi_auth_quota_lease_init(&l6);
    CHECK_EQ_INT(tripi_auth_quota_acquire(&auth, &pa1, 50, &l5, &qr), TRIPI_AUTH_QUOTA_OK);
    CHECK_EQ_INT(tripi_auth_quota_reconcile(&l5, 25, 25), TRIPI_AUTH_LEASE_OK);
    CHECK_EQ_INT(tripi_auth_quota_release(&l5), TRIPI_AUTH_LEASE_OK);
    /* Sliding-window boundary-burst check: l3(145.2) + l4(160.1) + l5(160.1) = 3/3 RPM -> DENY! */
    CHECK_EQ_INT(tripi_auth_quota_acquire(&auth, &pa1, 10, &l6, &qr), TRIPI_AUTH_QUOTA_DENY_RPM);
    CHECK_EQ_INT(qr.http_status, 429);
    CHECK(qr.retry_after_s >= 44 && qr.retry_after_s <= 46);

    CHECK_EQ_INT(tripi_auth_tenant_quota_snapshot(&auth, "acme", &snap), 0);
    CHECK_EQ_U64(snap.in_flight, 0);
    CHECK_EQ_U64(snap.total_acquires, 5);
    CHECK_EQ_U64(snap.total_releases, 5);
    CHECK_EQ_U64(snap.total_reconciles, 5);
    CHECK_EQ_U64(snap.tokens_in_window, 350); /* l3(100) + l4(200) + l5(50) */

    /* Advancing past t=205.3s expires l3 (at 145.2s), freeing 1 RPM slot */
    fake_clock_set(&fc, 205.4);
    CHECK_EQ_INT(tripi_auth_quota_acquire(&auth, &pa1, 10, &l6, &qr), TRIPI_AUTH_QUOTA_OK);
    CHECK_EQ_INT(tripi_auth_quota_release(&l6), TRIPI_AUTH_LEASE_OK);

    tripi_auth_destroy(&auth);
    pthread_mutex_destroy(&fc.mu);
    g_tests_run++;
}

/* ============================================================================
 * 8. Multi-Threaded TSan Stress: Shared Tenant Quotas & Concurrent Lease Races
 * ============================================================================ */
typedef struct {
    TriPiAuth          *auth;
    TriPiAuthPrincipal  principal;
    int                 iters;
    uint64_t            acquired_ok;
    uint64_t            tokens_expected;
} QuotaStressWorker;

static void *quota_stress_thread(void *arg) {
    QuotaStressWorker *w = (QuotaStressWorker *)arg;
    for (int i = 0; i < w->iters; i++) {
        TriPiAuthQuotaLease lease;
        tripi_auth_quota_lease_init(&lease);
        TriPiAuthQuotaResult qr;
        uint64_t reserve = 20u + (uint64_t)(i % 15);
        TriPiAuthQuotaStatus st = tripi_auth_quota_acquire(w->auth, &w->principal, reserve, &lease, &qr);
        if (st == TRIPI_AUTH_QUOTA_OK) {
            w->acquired_ok++;
            TriPiAuthQuotaSnapshot snap;
            CHECK_EQ_INT(tripi_auth_tenant_quota_snapshot(w->auth, "shared-ten", &snap), 0);
            CHECK(snap.in_flight <= 4u); /* max_concurrent == 4 strictly enforced */

            uint64_t pt = 5u + (uint64_t)(i % 7);
            uint64_t gt = 3u + (uint64_t)(i % 9);
            CHECK_EQ_INT(tripi_auth_quota_reconcile(&lease, pt, gt), TRIPI_AUTH_LEASE_OK);
            CHECK_EQ_INT(tripi_auth_quota_reconcile(&lease, 999, 999), TRIPI_AUTH_LEASE_ERR_ALREADY_RECONCILED);
            w->tokens_expected += (pt + gt);

            CHECK_EQ_INT(tripi_auth_quota_release(&lease), TRIPI_AUTH_LEASE_OK);
            CHECK_EQ_INT(tripi_auth_quota_release(&lease), TRIPI_AUTH_LEASE_ERR_ALREADY_RELEASED);
        } else {
            CHECK_EQ_INT(qr.http_status, 429);
            CHECK(qr.retry_after_s >= 1);
            CHECK_EQ_INT(tripi_auth_quota_release(&lease), TRIPI_AUTH_LEASE_ERR_NOT_ACQUIRED);
            sched_yield();
        }
    }
    return NULL;
}

typedef struct {
    TriPiAuthQuotaLease *shared_lease;
    pthread_barrier_t   *barrier;
    bool                 also_reconcile;
    int                  release_ok;
    int                  reconcile_ok;
} RaceLeaseWorker;

static void *race_lease_thread(void *arg) {
    RaceLeaseWorker *w = (RaceLeaseWorker *)arg;
    pthread_barrier_wait(w->barrier);
    if (w->also_reconcile) {
        if (tripi_auth_quota_reconcile(w->shared_lease, 12, 34) == TRIPI_AUTH_LEASE_OK) {
            w->reconcile_ok = 1;
        }
    }
    if (tripi_auth_quota_release(w->shared_lease) == TRIPI_AUTH_LEASE_OK) {
        w->release_ok = 1;
    }
    return NULL;
}

static void test_multithreaded_quota_and_lease_races(void) {
    char h1[TRIPI_SHA256_HEX], h2[TRIPI_SHA256_HEX];
    sha256_str_hex("stress-key-1", h1);
    sha256_str_hex("stress-key-2", h2);

    char cfg[1024], err[256];
    snprintf(cfg, sizeof(cfg),
        "{\"keys\":["
        "  {\"key_sha256\":\"%s\",\"tenant_id\":\"shared-ten\",\"scopes\":[\"inference\"],\"rpm\":100000,\"max_concurrent\":4,\"tpm\":10000000},"
        "  {\"key_sha256\":\"%s\",\"tenant_id\":\"shared-ten\",\"scopes\":[\"inference\"],\"rpm\":100000,\"max_concurrent\":4,\"tpm\":10000000}"
        "]}", h1, h2);

    TriPiAuth auth = {0};
    CHECK_EQ_INT(tripi_auth_init_from_json(&auth, cfg, strlen(cfg), err, sizeof(err)), 0);

    FakeClock fc = { PTHREAD_MUTEX_INITIALIZER, 1000.0 };
    tripi_auth_set_clock(&auth, fake_clock_fn, &fc);

    TriPiHttpReq r1 = make_req("POST", "/v1/chat/completions", "stress-key-1", NULL, NULL);
    TriPiHttpReq r2 = make_req("POST", "/v1/chat/completions", NULL, "stress-key-2", NULL);
    TriPiAuthPrincipal p1, p2;
    TriPiHttpAuthzDecision dec;
    CHECK_EQ_INT(tripi_auth_authorize_http(&auth, &r1, NULL, &p1, &dec), 0);
    CHECK_EQ_INT(tripi_auth_authorize_http(&auth, &r2, NULL, &p2, &dec), 0);

    /* Part 1: 8 threads x 300 iterations across 2 keys of 1 tenant */
    enum { N_THREADS = 8 };
    pthread_t tids[N_THREADS];
    QuotaStressWorker workers[N_THREADS];
    for (int i = 0; i < N_THREADS; i++) {
        memset(&workers[i], 0, sizeof(workers[i]));
        workers[i].auth      = &auth;
        workers[i].principal = (i % 2 == 0) ? p1 : p2;
        workers[i].iters     = 300;
        CHECK_EQ_INT(pthread_create(&tids[i], NULL, quota_stress_thread, &workers[i]), 0);
    }
    uint64_t sum_acq = 0, sum_tok = 0;
    for (int i = 0; i < N_THREADS; i++) {
        CHECK_EQ_INT(pthread_join(tids[i], NULL), 0);
        sum_acq += workers[i].acquired_ok;
        sum_tok += workers[i].tokens_expected;
    }

    TriPiAuthQuotaSnapshot snap;
    CHECK_EQ_INT(tripi_auth_tenant_quota_snapshot(&auth, "shared-ten", &snap), 0);
    CHECK(sum_acq > 0u);
    CHECK_EQ_U64(snap.in_flight, 0u);
    CHECK_EQ_U64(snap.total_acquires, sum_acq);
    CHECK_EQ_U64(snap.total_releases, sum_acq);
    CHECK_EQ_U64(snap.total_reconciles, sum_acq);
    CHECK_EQ_U64(snap.tokens_in_window, sum_tok);

    /* Part 2 & 3: 8 threads racing simultaneous release (+ concurrent reconcile) on ONE lease */
    for (int mode = 0; mode < 2; mode++) {
        TriPiAuthQuotaLease shared_lease;
        tripi_auth_quota_lease_init(&shared_lease);
        TriPiAuthQuotaResult qr;
        CHECK_EQ_INT(tripi_auth_quota_acquire(&auth, &p1, 100, &shared_lease, &qr), TRIPI_AUTH_QUOTA_OK);

        pthread_barrier_t bar;
        CHECK_EQ_INT(pthread_barrier_init(&bar, NULL, N_THREADS), 0);
        RaceLeaseWorker rw[N_THREADS];
        for (int i = 0; i < N_THREADS; i++) {
            memset(&rw[i], 0, sizeof(rw[i]));
            rw[i].shared_lease   = &shared_lease;
            rw[i].barrier        = &bar;
            rw[i].also_reconcile = (mode == 1);
            CHECK_EQ_INT(pthread_create(&tids[i], NULL, race_lease_thread, &rw[i]), 0);
        }
        int total_rel_ok = 0, total_rec_ok = 0;
        for (int i = 0; i < N_THREADS; i++) {
            CHECK_EQ_INT(pthread_join(tids[i], NULL), 0);
            total_rel_ok += rw[i].release_ok;
            total_rec_ok += rw[i].reconcile_ok;
        }
        pthread_barrier_destroy(&bar);

        CHECK_EQ_INT(total_rel_ok, 1); /* EXACTLY ONE thread won release! */
        CHECK(total_rec_ok <= 1);      /* AT MOST ONE thread won reconcile! */
        CHECK_EQ_INT(tripi_auth_tenant_quota_snapshot(&auth, "shared-ten", &snap), 0);
        CHECK_EQ_U64(snap.in_flight, 0u);
    }

    tripi_auth_destroy(&auth);
    pthread_mutex_destroy(&fc.mu);
    g_tests_run++;
}

/* ============================================================================
 * 9. Live H1 TriPiHttpRouter + TriPiHttpConn Pre-Body Authz Integration
 * ============================================================================ */
typedef struct {
    TriPiAuth *auth;
    int        handler_hits;
} HttpTestCtx;

static void route_chat_ok(TriPiHttpConn *conn, const TriPiHttpReq *req, void *vctx) {
    HttpTestCtx *ctx = (HttpTestCtx *)vctx;
    ctx->handler_hits++;

    TriPiAuthPrincipal p;
    TriPiHttpAuthzDecision dec;
    if (tripi_auth_authorize_http(ctx->auth, req, conn->matched_route, &p, &dec) != 0) {
        (void)tripi_http_conn_send_openai_error(conn, dec.status, dec.status_text, dec.message);
        return;
    }

    TriPiAuthQuotaLease *lease = (TriPiAuthQuotaLease *)calloc(1u, sizeof(*lease));
    CHECK(lease != NULL);
    tripi_auth_quota_lease_init(lease);
    TriPiAuthQuotaResult qr;
    if (tripi_auth_quota_acquire(ctx->auth, &p, 100, lease, &qr) != TRIPI_AUTH_QUOTA_OK) {
        free(lease);
        char extra[64];
        snprintf(extra, sizeof(extra), "Retry-After: %d\r\n", qr.retry_after_s);
        (void)tripi_http_conn_send_json_ex(conn, 429, "Too Many Requests", extra,
                                           "{\"error\":\"quota\"}", 17);
        return;
    }
    /* Register H1 exact-once cleanup hook for heap lease (outlives route_chat_ok)! */
    CHECK_EQ_INT(tripi_http_conn_add_cleanup(conn, tripi_auth_quota_lease_cleanup_free_cb, lease), 0);
    CHECK_EQ_INT(tripi_auth_quota_reconcile(lease, 20, 10), TRIPI_AUTH_LEASE_OK);

    (void)tripi_http_conn_send_json(conn, 200, "OK", "{\"ok\":true}", 11);
    /* Explicitly release once on odd hits; let H1 cleanup hook release on even hits! */
    if (ctx->handler_hits % 2 == 1) {
        CHECK_EQ_INT(tripi_auth_quota_release(lease), TRIPI_AUTH_LEASE_OK);
    }
}

static void route_health_ok(TriPiHttpConn *conn, const TriPiHttpReq *req, void *vctx) {
    (void)req;
    (void)vctx;
    (void)tripi_http_conn_send_json(conn, 200, "OK", "{\"status\":\"ok\"}", 15);
}

static void route_admin_ok(TriPiHttpConn *conn, const TriPiHttpReq *req, void *vctx) {
    (void)req;
    HttpTestCtx *ctx = (HttpTestCtx *)vctx;
    ctx->handler_hits++;
    (void)tripi_http_conn_send_json(conn, 200, "OK", "{\"admin\":true}", 14);
}

static void send_and_dispatch(const TriPiHttpRouter *router, const char *raw_req,
                              char *resp_buf, size_t resp_cap) {
    int sv[2];
    CHECK_EQ_INT(socketpair(AF_UNIX, SOCK_STREAM, 0, sv), 0);

    size_t len = strlen(raw_req);
    size_t off = 0;
    while (off < len) {
        ssize_t n = send(sv[0], raw_req + off, len - off, 0);
        CHECK(n > 0);
        off += (size_t)n;
    }
    shutdown(sv[0], SHUT_WR);

    (void)tripi_http_dispatch_fd(router, sv[1]);
    close(sv[1]);

    size_t got = 0;
    while (got + 1u < resp_cap) {
        ssize_t n = recv(sv[0], resp_buf + got, resp_cap - 1u - got, 0);
        if (n <= 0) break;
        got += (size_t)n;
    }
    resp_buf[got] = '\0';
    close(sv[0]);
}

static void test_h1_prebody_socketpair_integration(void) {
    char h1[TRIPI_SHA256_HEX], ha[TRIPI_SHA256_HEX];
    sha256_str_hex("h1-infer-tok", h1);
    sha256_str_hex("h1-admin-tok", ha);

    char cfg[1024], err[256];
    snprintf(cfg, sizeof(cfg),
        "{\"admin_enabled\":false,\"keys\":["
        "  {\"key_sha256\":\"%s\",\"tenant_id\":\"acme\",\"scopes\":[\"inference\"],\"rpm\":10,\"max_concurrent\":2,\"tpm\":1000},"
        "  {\"key_sha256\":\"%s\",\"tenant_id\":\"ops\",\"scopes\":[\"admin\"],\"rpm\":10,\"max_concurrent\":2,\"tpm\":1000}"
        "]}", h1, ha);

    TriPiAuth auth = {0};
    CHECK_EQ_INT(tripi_auth_init_from_json(&auth, cfg, strlen(cfg), err, sizeof(err)), 0);

    TriPiHttpTransport tp = { NULL, -1, 1024u * 1024u, NULL };
    TriPiHttpRouter router;
    tripi_http_router_init(&router, &tp);
    tripi_http_router_set_authz(&router, tripi_auth_http_authz_cb, &auth);

    HttpTestCtx hctx = { &auth, 0 };
    CHECK_EQ_INT(tripi_http_router_add_conn(&router, "GET",  "/health", false, TRIPI_HTTP_ROUTE_PUBLIC, route_health_ok, &hctx), 0);
    CHECK_EQ_INT(tripi_http_router_add_conn(&router, "POST", "/v1/chat/completions", false, TRIPI_HTTP_ROUTE_NONE, route_chat_ok, &hctx), 0);
    CHECK_EQ_INT(tripi_http_router_add_conn(&router, "POST", "/v1/admin/drain", false, TRIPI_HTTP_ROUTE_ADMIN, route_admin_ok, &hctx), 0);
    CHECK_EQ_INT(tripi_http_router_add_conn(&router, "POST", "/v1/recall/query", false, TRIPI_HTTP_ROUTE_NONE, route_chat_ok, &hctx), 0);
    CHECK_EQ_INT(tripi_http_router_add_conn(&router, "POST", "/v1/recall/reindex", false, TRIPI_HTTP_ROUTE_NONE, route_chat_ok, &hctx), 0);
    CHECK_EQ_INT(tripi_http_router_add_conn(&router, "POST", "/v1/admin/recall/migrate", false, TRIPI_HTTP_ROUTE_ADMIN, route_admin_ok, &hctx), 0);

    char resp[4096];

    /* 1. Public /health without auth -> 200 */
    send_and_dispatch(&router, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n", resp, sizeof(resp));
    CHECK(strstr(resp, "HTTP/1.1 200 OK") != NULL);

    /* 2. Unauthorized POST claiming 10 MiB body (with 0 body bytes sent!):
     *    Rejected BEFORE body read with 401; handler never called! */
    send_and_dispatch(&router,
        "POST /v1/chat/completions HTTP/1.1\r\n"
        "Host: localhost\r\n"
        "Content-Length: 10485760\r\n\r\n", resp, sizeof(resp));
    CHECK(strstr(resp, "HTTP/1.1 401 Unauthorized") != NULL);
    CHECK_EQ_INT(hctx.handler_hits, 0);

    /* 3. Tenant header spoof rejected BEFORE body read with 403! */
    send_and_dispatch(&router,
        "POST /v1/chat/completions HTTP/1.1\r\n"
        "Host: localhost\r\n"
        "Authorization: Bearer h1-infer-tok\r\n"
        "X-Tenant-Id: victim\r\n"
        "Content-Length: 10485760\r\n\r\n", resp, sizeof(resp));
    CHECK(strstr(resp, "HTTP/1.1 403 Forbidden") != NULL);
    CHECK_EQ_INT(hctx.handler_hits, 0);

    /* 4. Scoped /v1/recall/reindex and /v1/admin/recall/migrate denied BEFORE body read with 403! */
    send_and_dispatch(&router,
        "POST /v1/recall/reindex HTTP/1.1\r\n"
        "Host: localhost\r\n"
        "X-API-Key: h1-infer-tok\r\n"
        "Content-Length: 10485760\r\n\r\n", resp, sizeof(resp));
    CHECK(strstr(resp, "HTTP/1.1 403 Forbidden") != NULL);
    CHECK_EQ_INT(hctx.handler_hits, 0);

    send_and_dispatch(&router,
        "POST /v1/admin/recall/migrate HTTP/1.1\r\n"
        "Host: localhost\r\n"
        "X-API-Key: h1-infer-tok\r\n"
        "Content-Length: 10485760\r\n\r\n", resp, sizeof(resp));
    CHECK(strstr(resp, "HTTP/1.1 403 Forbidden") != NULL);
    CHECK_EQ_INT(hctx.handler_hits, 0);

    /* Scoped /v1/recall/query with spoofed tenant denied BEFORE body read with 403! */
    send_and_dispatch(&router,
        "POST /v1/recall/query HTTP/1.1\r\n"
        "Host: localhost\r\n"
        "X-API-Key: h1-infer-tok\r\n"
        "X-Tenant-Id: victim\r\n"
        "Content-Length: 10485760\r\n\r\n", resp, sizeof(resp));
    CHECK(strstr(resp, "HTTP/1.1 403 Forbidden") != NULL);
    CHECK_EQ_INT(hctx.handler_hits, 0);

    /* 5. Disabled admin route with admin key -> 503 BEFORE body read! */
    send_and_dispatch(&router,
        "POST /v1/admin/drain HTTP/1.1\r\n"
        "Host: localhost\r\n"
        "Authorization: Bearer h1-admin-tok\r\n"
        "Content-Length: 100\r\n\r\n", resp, sizeof(resp));
    CHECK(strstr(resp, "HTTP/1.1 503 Service Unavailable") != NULL);
    CHECK_EQ_INT(hctx.handler_hits, 0);

    /* 6. Authorized chat request (explicit release + idempotent H1 cleanup) -> 200 */
    send_and_dispatch(&router,
        "POST /v1/chat/completions HTTP/1.1\r\n"
        "Host: localhost\r\n"
        "X-API-Key: h1-infer-tok\r\n"
        "X-Tenant-Id: acme\r\n"
        "Content-Length: 2\r\n\r\n{}", resp, sizeof(resp));
    CHECK(strstr(resp, "HTTP/1.1 200 OK") != NULL);
    CHECK_EQ_INT(hctx.handler_hits, 1);

    /* 7. Second authorized chat request (cleanup-only release via H1 hook) -> 200 */
    send_and_dispatch(&router,
        "POST /v1/chat/completions HTTP/1.1\r\n"
        "Host: localhost\r\n"
        "Authorization: Bearer h1-infer-tok\r\n"
        "X-Tenant-Id: acme\r\n"
        "Content-Length: 2\r\n\r\n{}", resp, sizeof(resp));
    CHECK(strstr(resp, "HTTP/1.1 200 OK") != NULL);
    CHECK_EQ_INT(hctx.handler_hits, 2);

    /* 8. Authorized partitioned /v1/recall/query over H1 socket -> 200 OK */
    send_and_dispatch(&router,
        "POST /v1/recall/query HTTP/1.1\r\n"
        "Host: localhost\r\n"
        "Authorization: Bearer h1-infer-tok\r\n"
        "X-Tenant-Id: acme\r\n"
        "Content-Length: 2\r\n\r\n{}", resp, sizeof(resp));
    CHECK(strstr(resp, "HTTP/1.1 200 OK") != NULL);
    CHECK_EQ_INT(hctx.handler_hits, 3);

    TriPiAuthQuotaSnapshot snap;
    CHECK_EQ_INT(tripi_auth_tenant_quota_snapshot(&auth, "acme", &snap), 0);
    CHECK_EQ_U64(snap.in_flight, 0);
    CHECK_EQ_U64(snap.total_acquires, 3);
    CHECK_EQ_U64(snap.total_releases, 3);
    CHECK_EQ_U64(snap.tokens_in_window, 90);

    tripi_auth_destroy(&auth);
    g_tests_run++;
}

static void test_s1_s2_s3_s4_security_remediation(void) {
    char err[256] = {0};

    /* 1. S1 & S4 route classification: /v1/recall/reindex and /v1/internal/checkpoints/... are ADMIN */
    CHECK_EQ_INT(tripi_auth_classify_route("POST", "/v1/recall/reindex", NULL), TRIPI_AUTH_ROUTE_ADMIN);
    CHECK_EQ_INT(tripi_auth_classify_route("POST", "/v1/internal/checkpoints/export", NULL), TRIPI_AUTH_ROUTE_ADMIN);
    CHECK_EQ_INT(tripi_auth_classify_route("POST", "/v1/internal/checkpoints/import", NULL), TRIPI_AUTH_ROUTE_ADMIN);
    CHECK_EQ_INT(tripi_auth_classify_route("POST", "/v1/recall/../recall/reindex", NULL), TRIPI_AUTH_ROUTE_ADMIN);
    CHECK_EQ_INT(tripi_auth_classify_route("POST", "/v1/internal//checkpoints/import", NULL), TRIPI_AUTH_ROUTE_ADMIN);

    /* MODE_NONE blocks /v1/recall/reindex and /v1/internal/checkpoints/... with 503 */
    {
        TriPiAuth auth;
        CHECK_EQ_INT(tripi_auth_init_none(&auth, err, sizeof(err)), 0);
        TriPiAuthPrincipal p;
        TriPiHttpAuthzDecision dec;
        const char *admin_new[] = {
            "/v1/recall/reindex",
            "/v1/internal/checkpoints/export",
            "/v1/internal/checkpoints/import"
        };
        for (size_t i = 0; i < 3u; i++) {
            TriPiHttpReq r = make_req("POST", admin_new[i], NULL, NULL, NULL);
            CHECK(tripi_auth_authorize_http(&auth, &r, NULL, &p, &dec) != 0);
            CHECK_EQ_INT(dec.status, 503);
        }
        int rst = 200;
        CHECK(!tripi_auth_recall_allowed_for_principal(&auth, &p, TRIPI_AUTH_RECALL_OP_REINDEX,
                                                       &rst, err, sizeof(err)));
        CHECK_EQ_INT(rst, 503);
        tripi_auth_destroy(&auth);
    }

    /* MODE_LEGACY_KEY blocks /v1/recall/reindex and /v1/internal/checkpoints/... with 403 */
    {
        TriPiAuth auth;
        CHECK_EQ_INT(tripi_auth_init_legacy_key(&auth, "legacy-sec-key", err, sizeof(err)), 0);
        TriPiAuthPrincipal p;
        TriPiHttpAuthzDecision dec;
        const char *admin_new[] = {
            "/v1/recall/reindex",
            "/v1/internal/checkpoints/export",
            "/v1/internal/checkpoints/import"
        };
        for (size_t i = 0; i < 3u; i++) {
            TriPiHttpReq r = make_req("POST", admin_new[i], "legacy-sec-key", NULL, NULL);
            CHECK(tripi_auth_authorize_http(&auth, &r, NULL, &p, &dec) != 0);
            CHECK_EQ_INT(dec.status, 403);
        }
        int rst = 200;
        CHECK(!tripi_auth_recall_allowed_for_principal(&auth, &p, TRIPI_AUTH_RECALL_OP_REINDEX,
                                                       &rst, err, sizeof(err)));
        CHECK_EQ_INT(rst, 403);

        /* S2: x-goog-api-key accepted on /v1beta/models/... in LEGACY_KEY mode, rejected on /v1/chat/completions */
        TriPiHttpReq rg = make_req("POST", "/v1beta/models/g4:generateContent", NULL, NULL, NULL);
        rg.has_goog_api_key_hdr = true;
        snprintf(rg.goog_api_key_hdr, sizeof(rg.goog_api_key_hdr), "%s", "legacy-sec-key");
        CHECK_EQ_INT(tripi_auth_authorize_http(&auth, &rg, NULL, &p, &dec), 0);
        CHECK(p.authenticated);

        TriPiHttpReq ro = make_req("POST", "/v1/chat/completions", NULL, NULL, NULL);
        ro.has_goog_api_key_hdr = true;
        snprintf(ro.goog_api_key_hdr, sizeof(ro.goog_api_key_hdr), "%s", "legacy-sec-key");
        CHECK(tripi_auth_authorize_http(&auth, &ro, NULL, &p, &dec) != 0);
        CHECK_EQ_INT(dec.status, 401);

        /* S2: Conflicting Authorization + x-goog-api-key rejected with 400 */
        TriPiHttpReq rc = make_req("POST", "/v1beta/models/g4:generateContent", "legacy-sec-key", NULL, NULL);
        rc.has_goog_api_key_hdr = true;
        snprintf(rc.goog_api_key_hdr, sizeof(rc.goog_api_key_hdr), "%s", "other-wrong-key");
        CHECK(tripi_auth_authorize_http(&auth, &rc, NULL, &p, &dec) != 0);
        CHECK_EQ_INT(dec.status, 400);

        /* S2: Duplicate x-goog-api-key rejected with 400 */
        TriPiHttpReq rd = make_req("POST", "/v1beta/models/g4:generateContent", NULL, NULL, NULL);
        rd.has_goog_api_key_hdr = true;
        rd.goog_api_key_hdr_dup = true;
        snprintf(rd.goog_api_key_hdr, sizeof(rd.goog_api_key_hdr), "%s", "legacy-sec-key");
        CHECK(tripi_auth_authorize_http(&auth, &rd, NULL, &p, &dec) != 0);
        CHECK_EQ_INT(dec.status, 400);

        tripi_auth_destroy(&auth);
    }

    /* S2 + S3 + S4 in SCOPED mode */
    {
        char h_inf[65], h_adm[65], cfg[2048];
        sha256_str_hex("s-inf-tok-0001", h_inf);
        sha256_str_hex("s-adm-tok-0002", h_adm);
        snprintf(cfg, sizeof(cfg),
                 "{\"version\":1,\"keys\":["
                 "{\"key_sha256\":\"%s\",\"tenant_id\":\"t-one\",\"key_id\":\"k-inf\","
                 "\"scopes\":[\"inference\"],\"rpm\":2,\"max_concurrent\":1,\"tpm\":100},"
                 "{\"key_sha256\":\"%s\",\"tenant_id\":\"ops\",\"key_id\":\"k-adm\","
                 "\"scopes\":[\"admin\"],\"rpm\":10,\"max_concurrent\":2,\"tpm\":1000}"
                 "]}", h_inf, h_adm);
        TriPiAuth auth;
        CHECK_EQ_INT(tripi_auth_init_from_json(&auth, cfg, strlen(cfg), err, sizeof(err)), 0);

        TriPiAuthPrincipal p;
        TriPiHttpAuthzDecision dec;

        /* S2: x-goog-api-key authenticates in SCOPED mode on /v1beta/models/... */
        TriPiHttpReq rg = make_req("POST", "/v1beta/models/g4:generateContent", NULL, NULL, NULL);
        rg.has_goog_api_key_hdr = true;
        snprintf(rg.goog_api_key_hdr, sizeof(rg.goog_api_key_hdr), "%s", "s-inf-tok-0001");
        CHECK_EQ_INT(tripi_auth_authorize_http(&auth, &rg, NULL, &p, &dec), 0);
        CHECK(p.authenticated);
        CHECK_STREQ(p.tenant_id, "t-one");

        /* S4: /v1/internal/checkpoints/import requires ADMIN + admin_enabled */
        TriPiHttpReq r_ci = make_req("POST", "/v1/internal/checkpoints/import", "s-inf-tok-0001", NULL, NULL);
        CHECK(tripi_auth_authorize_http(&auth, &r_ci, NULL, &p, &dec) != 0);
        CHECK_EQ_INT(dec.status, 403);

        TriPiHttpReq r_ca = make_req("POST", "/v1/internal/checkpoints/import", "s-adm-tok-0002", NULL, NULL);
        CHECK(tripi_auth_authorize_http(&auth, &r_ca, NULL, &p, &dec) != 0);
        CHECK_EQ_INT(dec.status, 503);
        CHECK_EQ_INT(tripi_auth_set_admin_enabled(&auth, true), 0);
        CHECK_EQ_INT(tripi_auth_authorize_http(&auth, &r_ca, NULL, &p, &dec), 0);

        /* S3: tripi_auth_quota_acquire_for_tenant enforces concurrency & RPM by tenant_id */
        TriPiAuthQuotaLease l1, l2;
        TriPiAuthQuotaResult qr;
        tripi_auth_quota_lease_init(&l1);
        tripi_auth_quota_lease_init(&l2);
        CHECK_EQ_INT(tripi_auth_quota_acquire_for_tenant(&auth, "t-one", 20ULL, &l1, &qr),
                     TRIPI_AUTH_QUOTA_OK);
        CHECK_EQ_INT(tripi_auth_quota_acquire_for_tenant(&auth, "t-one", 20ULL, &l2, &qr),
                     TRIPI_AUTH_QUOTA_DENY_CONCURRENT);
        CHECK_EQ_INT(qr.http_status, 429);
        CHECK_EQ_INT(tripi_auth_quota_reconcile(&l1, 10ULL, 5ULL), TRIPI_AUTH_LEASE_OK);
        CHECK_EQ_INT(tripi_auth_quota_release(&l1), TRIPI_AUTH_LEASE_OK);

        CHECK_EQ_INT(tripi_auth_quota_acquire_for_tenant(&auth, "t-one", 10ULL, &l2, &qr),
                     TRIPI_AUTH_QUOTA_OK);
        CHECK_EQ_INT(tripi_auth_quota_release(&l2), TRIPI_AUTH_LEASE_OK);

        /* 3rd request hits rpm=2 */
        tripi_auth_quota_lease_init(&l1);
        CHECK_EQ_INT(tripi_auth_quota_acquire_for_tenant(&auth, "t-one", 1ULL, &l1, &qr),
                     TRIPI_AUTH_QUOTA_DENY_RPM);
        CHECK_EQ_INT(qr.http_status, 429);

        tripi_auth_destroy(&auth);
    }

    g_tests_run++;
}

int main(void) {
    test_strict_config_validation();
    test_constant_time_and_header_parsing();
    test_cors_preflight();
    test_access_policy_matrix();
    test_tenant_spoof_and_legacy_parity();
    test_recall_isolation_guard();
    test_shared_quotas_and_lease_invariants();
    test_multithreaded_quota_and_lease_races();
    test_h1_prebody_socketpair_integration();
    test_s1_s2_s3_s4_security_remediation();

    printf("test_auth_unit: ALL %d TEST GROUPS PASSED\n", g_tests_run);
    return 0;
}
