/*
 * test_hybridstate_route_unit.c - Host unit test for the shared hybrid-state control plane.
 *
 * Covers: common-envelope validation (CHSP/MHSP), handle alphabet, tenant isolation,
 * idempotent re-put, handle conflict, cache-full, cross-family rejection, fingerprint
 * fail-closed behavior, DELETE clear, and B=1 hybrid-state batch eligibility.
 */
#ifndef _DEFAULT_SOURCE
#define _DEFAULT_SOURCE
#endif
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "tripi_batch_backends.h"
#include "tripi_hybrid_cache.h"
#include "tripi_server_http.h"

static int g_checks = 0;
static int g_fail   = 0;

#define CHECK(cond) do {                                                     \
    g_checks++;                                                              \
    if (!(cond)) {                                                           \
        g_fail++;                                                            \
        fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);      \
    }                                                                        \
} while (0)

static void wr_u16(uint8_t *p, uint16_t v) { p[0] = (uint8_t)v; p[1] = (uint8_t)(v >> 8); }
static void wr_u32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)v; p[1] = (uint8_t)(v >> 8); p[2] = (uint8_t)(v >> 16); p[3] = (uint8_t)(v >> 24);
}

static void fill_fp(uint8_t out[32], uint8_t seed) {
    for (int i = 0; i < 32; i++) out[i] = (uint8_t)(seed + i);
}

static size_t make_page(uint8_t *out, const char *magic, size_t payload_len,
                        uint32_t n_pos, uint32_t tmax,
                        const uint8_t mfp[32], const uint8_t tfp[32]) {
    size_t total = (size_t)TRIPI_HYBRID_ENVELOPE_BYTES + payload_len;
    memset(out, 0, total);
    memcpy(out, magic, 4u);
    wr_u16(out + 4, (uint16_t)TRIPI_HYBRID_VERSION_V1);
    wr_u16(out + 6, 0u);
    wr_u32(out + 8, (uint32_t)TRIPI_HYBRID_ENVELOPE_BYTES);
    wr_u32(out + 12, (uint32_t)payload_len);
    wr_u32(out + 16, n_pos);
    wr_u32(out + 20, tmax);
    memcpy(out + 24, mfp, 32u);
    memcpy(out + 56, tfp, 32u);
    /* adapter fingerprint stays all-zero (unadapted base model) */
    for (int i = 0; i < 32; i++) out[120 + i] = (uint8_t)(0xA0 + i);
    for (size_t i = 0; i < payload_len; i++) out[TRIPI_HYBRID_ENVELOPE_BYTES + i] = (uint8_t)(i & 0xFFu);
    return total;
}

static void test_envelope(void) {
    uint8_t mfp[32], tfp[32];
    fill_fp(mfp, 0x10);
    fill_fp(tfp, 0x40);
    char mhex[TRIPI_SHA256_HEX], thex[TRIPI_SHA256_HEX];
    tripi_sha256_hex(mfp, mhex);
    tripi_sha256_hex(tfp, thex);

    uint8_t page[512];
    char err[256];
    TriPiHybridEnvelope env;

    size_t len = make_page(page, "CHSP", 64u, 128u, 8192u, mfp, tfp);
    CHECK(tripi_hybrid_envelope_parse(page, len, &env, err, sizeof(err)) == TRIPI_HYBRID_OK);
    CHECK(env.family == TRIPI_HYBRID_FAMILY_CASCADE);
    CHECK(env.version == 1u && env.flags == 0u);
    CHECK(env.header_bytes == TRIPI_HYBRID_ENVELOPE_BYTES && env.payload_bytes == 64u);
    CHECK(env.n_pos == 128u && env.tmax == 8192u);
    CHECK(memcmp(env.model_fingerprint, mfp, 32u) == 0);
    CHECK(memcmp(env.tokenizer_fingerprint, tfp, 32u) == 0);

    /* Short body */
    CHECK(tripi_hybrid_envelope_parse(page, 151u, &env, err, sizeof(err)) == TRIPI_HYBRID_ERR_INVALID);

    /* Unknown magic */
    uint8_t bad[512];
    size_t blen = make_page(bad, "MKKV", 64u, 128u, 8192u, mfp, tfp);
    CHECK(tripi_hybrid_envelope_parse(bad, blen, &env, err, sizeof(err)) == TRIPI_HYBRID_ERR_INVALID);

    /* v2 requires a valid recurrent quant flag (0x0002 or 0x0004); flags == 0 is rejected */
    blen = make_page(bad, "MHSP", 64u, 128u, 8192u, mfp, tfp);
    wr_u16(bad + 4, 2u);
    CHECK(tripi_hybrid_envelope_parse(bad, blen, &env, err, sizeof(err)) == TRIPI_HYBRID_ERR_INVALID);

    /* Valid v2 flags (Int8Group32 = 0x0002, Bf16 = 0x0004) parse cleanly; unsupported version 3 fails */
    wr_u16(bad + 6, (uint16_t)TRIPI_HYBRID_FLAG_RECURRENT_INT8_G32);
    CHECK(tripi_hybrid_envelope_parse(bad, blen, &env, err, sizeof(err)) == TRIPI_HYBRID_OK);
    CHECK(env.version == 2u && env.flags == (uint16_t)TRIPI_HYBRID_FLAG_RECURRENT_INT8_G32);
    wr_u16(bad + 6, (uint16_t)TRIPI_HYBRID_FLAG_RECURRENT_BF16);
    CHECK(tripi_hybrid_envelope_parse(bad, blen, &env, err, sizeof(err)) == TRIPI_HYBRID_OK);
    CHECK(env.version == 2u && env.flags == (uint16_t)TRIPI_HYBRID_FLAG_RECURRENT_BF16);
    wr_u16(bad + 4, 3u);
    CHECK(tripi_hybrid_envelope_parse(bad, blen, &env, err, sizeof(err)) == TRIPI_HYBRID_ERR_INVALID);

    /* enable_thinking bit must be 0 */
    blen = make_page(bad, "MHSP", 64u, 128u, 8192u, mfp, tfp);
    wr_u16(bad + 6, 0x0001u);
    CHECK(tripi_hybrid_envelope_parse(bad, blen, &env, err, sizeof(err)) == TRIPI_HYBRID_ERR_INVALID);

    /* Other reserved flag bits must be 0 */
    blen = make_page(bad, "MHSP", 64u, 128u, 8192u, mfp, tfp);
    wr_u16(bad + 6, 0x0002u);
    CHECK(tripi_hybrid_envelope_parse(bad, blen, &env, err, sizeof(err)) == TRIPI_HYBRID_ERR_INVALID);

    /* Declared length must equal the body length */
    blen = make_page(bad, "MHSP", 64u, 128u, 8192u, mfp, tfp);
    wr_u32(bad + 12, 65u);
    CHECK(tripi_hybrid_envelope_parse(bad, blen, &env, err, sizeof(err)) == TRIPI_HYBRID_ERR_INVALID);

    /* Overflow-safe length check */
    blen = make_page(bad, "MHSP", 64u, 128u, 8192u, mfp, tfp);
    wr_u32(bad + 8, 0xFFFFFFFFu);
    wr_u32(bad + 12, 0xFFFFFFFFu);
    CHECK(tripi_hybrid_envelope_parse(bad, blen, &env, err, sizeof(err)) == TRIPI_HYBRID_ERR_INVALID);

    /* n_pos > tmax */
    blen = make_page(bad, "MHSP", 64u, 9000u, 8192u, mfp, tfp);
    CHECK(tripi_hybrid_envelope_parse(bad, blen, &env, err, sizeof(err)) == TRIPI_HYBRID_ERR_INVALID);

    /* header_bytes below the envelope size */
    blen = make_page(bad, "MHSP", 64u, 128u, 8192u, mfp, tfp);
    wr_u32(bad + 8, 100u);
    wr_u32(bad + 12, (uint32_t)(blen - 100u));
    CHECK(tripi_hybrid_envelope_parse(bad, blen, &env, err, sizeof(err)) == TRIPI_HYBRID_ERR_INVALID);

    /* Cross-family magic vs route */
    TriPiHybridFingerprintPolicy pol = { mhex, thex, NULL };
    blen = make_page(bad, "MHSP", 64u, 128u, 8192u, mfp, tfp);
    CHECK(tripi_hybrid_envelope_validate(bad, blen, TRIPI_HYBRID_FAMILY_CASCADE, &pol,
                                         &env, err, sizeof(err)) == TRIPI_HYBRID_ERR_CROSS_FAMILY);
    CHECK(tripi_hybrid_status_http(TRIPI_HYBRID_ERR_CROSS_FAMILY) == 400);
    CHECK(tripi_hybrid_envelope_validate(bad, blen, TRIPI_HYBRID_FAMILY_QWEN4, &pol,
                                         &env, err, sizeof(err)) == TRIPI_HYBRID_OK);

    /* Fingerprint mismatch */
    uint8_t other[32];
    fill_fp(other, 0x77);
    blen = make_page(bad, "CHSP", 64u, 128u, 8192u, other, tfp);
    CHECK(tripi_hybrid_envelope_validate(bad, blen, TRIPI_HYBRID_FAMILY_CASCADE, &pol,
                                         &env, err, sizeof(err)) == TRIPI_HYBRID_ERR_FINGERPRINT);

    /* Fail closed when fingerprints are not configured */
    TriPiHybridFingerprintPolicy empty = { NULL, NULL, NULL };
    blen = make_page(bad, "CHSP", 64u, 128u, 8192u, mfp, tfp);
    CHECK(tripi_hybrid_envelope_validate(bad, blen, TRIPI_HYBRID_FAMILY_CASCADE, &empty,
                                         &env, err, sizeof(err)) == TRIPI_HYBRID_ERR_NOT_CONFIGURED);
    CHECK(tripi_hybrid_status_http(TRIPI_HYBRID_ERR_NOT_CONFIGURED) == 400);
}

static void test_handle_alphabet(void) {
    CHECK(tripi_hybrid_handle_valid("hs_0123456789abcdef"));
    CHECK(tripi_hybrid_handle_valid("A.b_c:d-e"));
    CHECK(tripi_hybrid_handle_valid("x"));
    CHECK(!tripi_hybrid_handle_valid(""));
    CHECK(!tripi_hybrid_handle_valid(NULL));
    CHECK(!tripi_hybrid_handle_valid("has space"));
    CHECK(!tripi_hybrid_handle_valid("bad/slash"));
    CHECK(!tripi_hybrid_handle_valid("bad+plus"));

    char max_len[TRIPI_HYBRID_HANDLE_MAX_LEN + 1u];
    memset(max_len, 'a', TRIPI_HYBRID_HANDLE_MAX_LEN);
    max_len[TRIPI_HYBRID_HANDLE_MAX_LEN] = '\0';
    CHECK(tripi_hybrid_handle_valid(max_len));

    char too_long[TRIPI_HYBRID_HANDLE_MAX_LEN + 2u];
    memset(too_long, 'a', TRIPI_HYBRID_HANDLE_MAX_LEN + 1u);
    too_long[TRIPI_HYBRID_HANDLE_MAX_LEN + 1u] = '\0';
    CHECK(!tripi_hybrid_handle_valid(too_long));

    CHECK(tripi_hybrid_tenant_valid("mf_t42"));
    CHECK(!tripi_hybrid_tenant_valid(""));
    CHECK(!tripi_hybrid_tenant_valid(NULL));
    CHECK(!tripi_hybrid_tenant_valid("bad tenant"));

    CHECK(tripi_hybrid_sha256_hex_valid("0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"));
    CHECK(!tripi_hybrid_sha256_hex_valid("0123"));
    CHECK(!tripi_hybrid_sha256_hex_valid("zzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzz"));
}

static void test_cache(void) {
    uint8_t mfp[32], tfp[32];
    fill_fp(mfp, 0x10);
    fill_fp(tfp, 0x40);
    char mhex[TRIPI_SHA256_HEX], thex[TRIPI_SHA256_HEX];
    tripi_sha256_hex(mfp, mhex);
    tripi_sha256_hex(tfp, thex);
    TriPiHybridFingerprintPolicy pol = { mhex, thex, NULL };

    uint8_t page[512];
    size_t len = make_page(page, "CHSP", 64u, 128u, 8192u, mfp, tfp);

    TriPiHybridCache *c = tripi_hybrid_cache_create(0u, 0u);
    CHECK(c != NULL);

    char err[256];
    TriPiHybridPageInfo info;

    /* Missing tenant / invalid handle fail closed with HTTP 400. */
    CHECK(tripi_hybrid_cache_put(c, NULL, "h1", page, len, TRIPI_HYBRID_FAMILY_CASCADE,
                                 &pol, &info, err, sizeof(err)) == TRIPI_HYBRID_ERR_TENANT);
    CHECK(tripi_hybrid_status_http(TRIPI_HYBRID_ERR_TENANT) == 400);
    CHECK(tripi_hybrid_cache_put(c, "mf_t1", "bad handle", page, len, TRIPI_HYBRID_FAMILY_CASCADE,
                                 &pol, &info, err, sizeof(err)) == TRIPI_HYBRID_ERR_HANDLE);

    /* Store + read back. */
    CHECK(tripi_hybrid_cache_put(c, "mf_t1", "h1", page, len, TRIPI_HYBRID_FAMILY_CASCADE,
                                 &pol, &info, err, sizeof(err)) == TRIPI_HYBRID_OK);
    CHECK(info.n_pos == 128u && info.len == len);
    CHECK(tripi_hybrid_cache_entries(c) == 1u);
    CHECK(tripi_hybrid_cache_bytes(c) == len);

    TriPiHybridPageInfo got;
    memset(&got, 0, sizeof(got));
    CHECK(tripi_hybrid_cache_get(c, "mf_t1", "h1", &got));
    CHECK(strcmp(got.sha256_hex, info.sha256_hex) == 0);

    /* Tenant isolation: another tenant can neither read nor delete. */
    CHECK(!tripi_hybrid_cache_get(c, "mf_t2", "h1", &got));
    CHECK(!tripi_hybrid_cache_delete(c, "mf_t2", "h1"));
    CHECK(tripi_hybrid_cache_entries(c) == 1u);

    /* Identical re-put is idempotent. */
    CHECK(tripi_hybrid_cache_put(c, "mf_t1", "h1", page, len, TRIPI_HYBRID_FAMILY_CASCADE,
                                 &pol, &info, err, sizeof(err)) == TRIPI_HYBRID_OK);
    CHECK(tripi_hybrid_cache_entries(c) == 1u);

    /* Same key with different bytes is a conflict (HTTP 409). */
    uint8_t other[512];
    size_t olen = make_page(other, "CHSP", 64u, 256u, 8192u, mfp, tfp);
    CHECK(tripi_hybrid_cache_put(c, "mf_t1", "h1", other, olen, TRIPI_HYBRID_FAMILY_CASCADE,
                                 &pol, &info, err, sizeof(err)) == TRIPI_HYBRID_ERR_CONFLICT);
    CHECK(tripi_hybrid_status_http(TRIPI_HYBRID_ERR_CONFLICT) == 409);

    /* Cross-family page on the Cascade route is rejected. */
    uint8_t qpage[512];
    size_t qlen = make_page(qpage, "MHSP", 64u, 128u, 8192u, mfp, tfp);
    CHECK(tripi_hybrid_cache_put(c, "mf_t1", "h2", qpage, qlen, TRIPI_HYBRID_FAMILY_CASCADE,
                                 &pol, &info, err, sizeof(err)) == TRIPI_HYBRID_ERR_CROSS_FAMILY);
    CHECK(tripi_hybrid_cache_put(c, "mf_t1", "h2", qpage, qlen, TRIPI_HYBRID_FAMILY_QWEN4,
                                 &pol, &info, err, sizeof(err)) == TRIPI_HYBRID_OK);

    /* DELETE clears only the owning tenant's entry. */
    CHECK(tripi_hybrid_cache_delete(c, "mf_t1", "h1"));
    CHECK(!tripi_hybrid_cache_get(c, "mf_t1", "h1", &got));
    CHECK(tripi_hybrid_cache_entries(c) == 1u);
    CHECK(!tripi_hybrid_cache_delete(c, "mf_t1", "h1"));

    tripi_hybrid_cache_destroy(c);

    /* Entry cap -> HTTP 507. */
    TriPiHybridCache *small = tripi_hybrid_cache_create(0u, 1u);
    CHECK(small != NULL);
    CHECK(tripi_hybrid_cache_put(small, "mf_t1", "h1", page, len, TRIPI_HYBRID_FAMILY_CASCADE,
                                 &pol, &info, err, sizeof(err)) == TRIPI_HYBRID_OK);
    CHECK(tripi_hybrid_cache_put(small, "mf_t1", "h2", page, len, TRIPI_HYBRID_FAMILY_CASCADE,
                                 &pol, &info, err, sizeof(err)) == TRIPI_HYBRID_ERR_FULL);
    CHECK(tripi_hybrid_status_http(TRIPI_HYBRID_ERR_FULL) == 507);
    tripi_hybrid_cache_destroy(small);

    /* Byte cap -> HTTP 507. */
    TriPiHybridCache *tight = tripi_hybrid_cache_create(len, 8u);
    CHECK(tight != NULL);
    CHECK(tripi_hybrid_cache_put(tight, "mf_t1", "h1", page, len, TRIPI_HYBRID_FAMILY_CASCADE,
                                 &pol, &info, err, sizeof(err)) == TRIPI_HYBRID_OK);
    CHECK(tripi_hybrid_cache_put(tight, "mf_t1", "h2", page, len, TRIPI_HYBRID_FAMILY_CASCADE,
                                 &pol, &info, err, sizeof(err)) == TRIPI_HYBRID_ERR_FULL);
    tripi_hybrid_cache_destroy(tight);
}

static void test_batch_b1(void) {
    TriPiBatchEligibilityQuery q;
    memset(&q, 0, sizeof(q));
    q.backend            = TRIPI_BATCH_BACKEND_NVME_MOE;
    q.requested_batch    = 2;
    q.backend_max_batch  = 8;
    q.max_slots          = 8;
    q.hidden_dim         = 64;
    q.n_layers           = 4;
    q.n_experts          = 8;
    q.top_k              = 2;
    q.has_hybrid_state   = true;

    TriPiBatchRejectReason reason = TRIPI_BATCH_ELIGIBLE;
    char err[256] = {0};
    CHECK(!tripi_batch_backend_eligible(&q, &reason, err, sizeof(err)));
    CHECK(reason == TRIPI_BATCH_REJECT_HYBRID_STATE_ACTIVE);
    CHECK(strcmp(tripi_batch_reject_reason_str(reason), "hybrid_state_single_stream_only") == 0);

    q.requested_batch = 1;
    CHECK(tripi_batch_backend_eligible(&q, &reason, err, sizeof(err)));
    CHECK(reason == TRIPI_BATCH_ELIGIBLE);

    /* MKKV rejection stays unchanged. */
    q.requested_batch = 2;
    q.has_hybrid_state = false;
    q.has_mkkv = true;
    CHECK(!tripi_batch_backend_eligible(&q, &reason, err, sizeof(err)));
    CHECK(reason == TRIPI_BATCH_REJECT_MKKV_ACTIVE);
}

/* ---- adapter-fingerprint policy ---- */

static size_t make_page_ad(uint8_t *out, const char *magic, size_t payload_len,
                           uint32_t n_pos, uint32_t tmax,
                           const uint8_t mfp[32], const uint8_t tfp[32],
                           const uint8_t afp[32]) {
    size_t total = make_page(out, magic, payload_len, n_pos, tmax, mfp, tfp);
    if (afp) memcpy(out + 88, afp, 32u);
    return total;
}

static void test_adapter_policy(void) {
    uint8_t mfp[32], tfp[32], afp[32];
    fill_fp(mfp, 0x10);
    fill_fp(tfp, 0x40);
    fill_fp(afp, 0x70);
    char mhex[TRIPI_SHA256_HEX], thex[TRIPI_SHA256_HEX], ahex[TRIPI_SHA256_HEX];
    tripi_sha256_hex(mfp, mhex);
    tripi_sha256_hex(tfp, thex);
    tripi_sha256_hex(afp, ahex);

    uint8_t page[512];
    char err[256];
    TriPiHybridEnvelope env;

    /* No adapter loaded: the page must carry an all-zero adapter fingerprint. */
    TriPiHybridFingerprintPolicy no_adapter = { mhex, thex, NULL };
    size_t len = make_page_ad(page, "CHSP", 64u, 128u, 8192u, mfp, tfp, NULL);
    CHECK(tripi_hybrid_envelope_validate(page, len, TRIPI_HYBRID_FAMILY_CASCADE, &no_adapter,
                                         &env, err, sizeof(err)) == TRIPI_HYBRID_OK);

    /* A page carrying an adapter fingerprint is rejected when no adapter is loaded. */
    len = make_page_ad(page, "CHSP", 64u, 128u, 8192u, mfp, tfp, afp);
    CHECK(tripi_hybrid_envelope_validate(page, len, TRIPI_HYBRID_FAMILY_CASCADE, &no_adapter,
                                         &env, err, sizeof(err)) == TRIPI_HYBRID_ERR_FINGERPRINT);

    /* The loaded adapter fingerprint must match exactly. */
    TriPiHybridFingerprintPolicy with_adapter = { mhex, thex, ahex };
    CHECK(tripi_hybrid_envelope_validate(page, len, TRIPI_HYBRID_FAMILY_CASCADE, &with_adapter,
                                         &env, err, sizeof(err)) == TRIPI_HYBRID_OK);

    uint8_t other[32];
    fill_fp(other, 0x77);
    char ohex[TRIPI_SHA256_HEX];
    tripi_sha256_hex(other, ohex);
    TriPiHybridFingerprintPolicy wrong_adapter = { mhex, thex, ohex };
    CHECK(tripi_hybrid_envelope_validate(page, len, TRIPI_HYBRID_FAMILY_CASCADE, &wrong_adapter,
                                         &env, err, sizeof(err)) == TRIPI_HYBRID_ERR_FINGERPRINT);

    /* An adapter fingerprint that is not a 64-hex SHA-256 fails closed. */
    TriPiHybridFingerprintPolicy bad_adapter = { mhex, thex, "not-a-sha256" };
    CHECK(tripi_hybrid_envelope_validate(page, len, TRIPI_HYBRID_FAMILY_CASCADE, &bad_adapter,
                                         &env, err, sizeof(err)) == TRIPI_HYBRID_ERR_NOT_CONFIGURED);
}

/* ---- admission: a rejected page never enters the cache ---- */

static int reject_all_validator(void *user, const uint8_t *page, size_t len,
                                char *err, size_t err_cap) {
    (void)user; (void)page; (void)len;
    snprintf(err, err_cap, "family codec rejected the page");
    return -1;
}

static int accept_all_validator(void *user, const uint8_t *page, size_t len,
                                char *err, size_t err_cap) {
    (void)user; (void)page; (void)len; (void)err; (void)err_cap;
    return 0;
}

static void test_admit_never_caches(void) {
    uint8_t mfp[32], tfp[32];
    fill_fp(mfp, 0x10);
    fill_fp(tfp, 0x40);
    char mhex[TRIPI_SHA256_HEX], thex[TRIPI_SHA256_HEX];
    tripi_sha256_hex(mfp, mhex);
    tripi_sha256_hex(tfp, thex);
    TriPiHybridFingerprintPolicy pol = { mhex, thex, NULL };

    uint8_t page[512];
    size_t len = make_page(page, "CHSP", 64u, 128u, 8192u, mfp, tfp);

    TriPiHybridCache *c = tripi_hybrid_cache_create(0u, 0u);
    CHECK(c != NULL);
    if (!c) return;

    char err[256];
    TriPiHybridEnvelope env;
    TriPiHybridPageValidator reject = { reject_all_validator, NULL };
    TriPiHybridPageValidator accept = { accept_all_validator, NULL };

    /* Family-codec rejection -> HTTP 400 and nothing cached. */
    CHECK(tripi_hybrid_admit_page(page, len, TRIPI_HYBRID_FAMILY_CASCADE, &pol, &reject,
                                  &env, err, sizeof(err)) == TRIPI_HYBRID_ERR_INVALID);
    CHECK(tripi_hybrid_status_http(TRIPI_HYBRID_ERR_INVALID) == 400);
    CHECK(tripi_hybrid_cache_entries(c) == 0u);

    /* Envelope-level rejection (cross family) also never caches. */
    CHECK(tripi_hybrid_admit_page(page, len, TRIPI_HYBRID_FAMILY_QWEN4, &pol, &accept,
                                  &env, err, sizeof(err)) == TRIPI_HYBRID_ERR_CROSS_FAMILY);
    CHECK(tripi_hybrid_cache_entries(c) == 0u);

    /* Admission without a validator still enforces the envelope contract. */
    CHECK(tripi_hybrid_admit_page(page, len, TRIPI_HYBRID_FAMILY_CASCADE, &pol, NULL,
                                  &env, err, sizeof(err)) == TRIPI_HYBRID_OK);
    CHECK(env.n_pos == 128u && env.tmax == 8192u);

    TriPiHybridPageInfo info;
    memset(&info, 0, sizeof(info));
    CHECK(tripi_hybrid_cache_put(c, "mf_t1", "h1", page, len, TRIPI_HYBRID_FAMILY_CASCADE,
                                 &pol, &info, err, sizeof(err)) == TRIPI_HYBRID_OK);
    CHECK(tripi_hybrid_cache_entries(c) == 1u);

    tripi_hybrid_cache_destroy(c);
}

/* ---- per-route request-body cap ---- */

static void dummy_conn_route(TriPiHttpConn *conn, const TriPiHttpReq *req, void *ctx) {
    (void)conn; (void)req; (void)ctx;
}

/* Feed headers only, then resolve the body phase against cap. Returns the parser error
 * status (e.g. 413) or 0 when the body phase was admitted. */
static int parser_body_status(size_t content_length, size_t cap) {
    char req[512];
    int n = snprintf(req, sizeof(req),
                     "POST /v1/hybridstate/cascade/load HTTP/1.1\r\n"
                     "Host: localhost\r\n"
                     "Content-Length: %zu\r\n"
                     "\r\n", content_length);
    if (n <= 0 || (size_t)n >= sizeof(req)) return -1;

    TriPiHttpParser p;
    tripi_http_parser_init(&p, 65536u);
    size_t consumed = 0u;
    TriPiHttpParseResult pr = tripi_http_parser_feed(&p, (const uint8_t *)req, (size_t)n, &consumed);
    int status = -1;
    if (pr == TRIPI_HTTP_PARSE_HEADERS_OK) {
        TriPiHttpParseResult br = tripi_http_parser_begin_body(&p, cap);
        status = (br == TRIPI_HTTP_PARSE_ERROR) ? p.err_status : 0;
    }
    tripi_http_parser_free(&p);
    return status;
}

static void test_route_body_cap(void) {
    TriPiHybridCache *c = tripi_hybrid_cache_create(0u, 0u);
    CHECK(c != NULL);
    if (!c) return;

    const size_t cache_cap = tripi_hybrid_cache_max_bytes(c);
    CHECK(cache_cap == (size_t)TRIPI_HYBRID_CACHE_DEFAULT_MAX_BYTES);

    const size_t hs_cap = tripi_hybrid_route_max_body(cache_cap);
    CHECK(hs_cap > (size_t)TRIPI_HTTP_DEFAULT_MAX_BODY_BYTES);
    CHECK(hs_cap <= (size_t)TRIPI_HYBRID_MAX_PAGE_BYTES);
    CHECK(hs_cap == cache_cap);

    /* Bounded by the 256 MiB transport ceiling even for a huge cache. */
    CHECK(tripi_hybrid_route_max_body((size_t)TRIPI_HYBRID_MAX_PAGE_BYTES * 2u)
          == (size_t)TRIPI_HYBRID_MAX_PAGE_BYTES);
    CHECK(tripi_hybrid_route_max_body(0u) == (size_t)TRIPI_HYBRID_CACHE_DEFAULT_MAX_BYTES);

    /* Server creates the hybrid cache at TRIPI_HYBRID_MAX_PAGE_BYTES so 256 MiB routes fit. */
    TriPiHybridCache *c_full = tripi_hybrid_cache_create((size_t)TRIPI_HYBRID_MAX_PAGE_BYTES, 0u);
    CHECK(c_full != NULL);
    if (c_full) {
        CHECK(tripi_hybrid_cache_max_bytes(c_full) == (size_t)TRIPI_HYBRID_MAX_PAGE_BYTES);
        CHECK(tripi_hybrid_route_max_body(tripi_hybrid_cache_max_bytes(c_full))
              == (size_t)TRIPI_HYBRID_MAX_PAGE_BYTES);
        tripi_hybrid_cache_destroy(c_full);
    }

    TriPiHttpTransport tp;
    memset(&tp, 0, sizeof(tp));
    tp.max_body_bytes = TRIPI_HTTP_DEFAULT_MAX_BODY_BYTES;

    TriPiHttpRouter router;
    memset(&router, 0, sizeof(router));
    tripi_http_router_init(&router, &tp);

    CHECK(tripi_http_router_add_conn_body(&router, "POST", "/v1/hybridstate/cascade/load",
                                          false, TRIPI_HTTP_ROUTE_INFERENCE, hs_cap,
                                          dummy_conn_route, NULL) == 0);
    CHECK(tripi_http_router_add_conn(&router, "POST", "/v1/chat/completions",
                                     false, TRIPI_HTTP_ROUTE_INFERENCE, dummy_conn_route, NULL) == 0);

    /* Hybrid load route uses its own cap; ordinary JSON routes keep the 32 MiB default. */
    CHECK(tripi_http_router_body_limit(&router, "POST", "/v1/hybridstate/cascade/load",
                                       TRIPI_HTTP_DEFAULT_MAX_BODY_BYTES) == hs_cap);
    CHECK(tripi_http_router_body_limit(&router, "POST", "/v1/chat/completions",
                                       TRIPI_HTTP_DEFAULT_MAX_BODY_BYTES)
          == (size_t)TRIPI_HTTP_DEFAULT_MAX_BODY_BYTES);
    CHECK(tripi_http_router_body_limit(&router, "POST", "/v1/unknown",
                                       TRIPI_HTTP_DEFAULT_MAX_BODY_BYTES)
          == (size_t)TRIPI_HTTP_DEFAULT_MAX_BODY_BYTES);

    /* A real Cascade page (48-60 MiB) is accepted on the hybrid route and rejected (413)
     * on an ordinary route. */
    const size_t page_bytes = 48u * 1024u * 1024u;
    CHECK(parser_body_status(page_bytes, hs_cap) == 0);
    CHECK(parser_body_status(page_bytes, TRIPI_HTTP_DEFAULT_MAX_BODY_BYTES) == 413);

    /* A page larger than the transport ceiling is still rejected. */
    CHECK(parser_body_status((size_t)TRIPI_HYBRID_MAX_PAGE_BYTES + 1u, hs_cap) == 413);

    tripi_hybrid_cache_destroy(c);
}

/* ---- capture-side guards ---- */

static int byte_decode_one(void *user, int32_t tok_id, const char **out_ptr, size_t *out_len) {
    char *buf = (char *)user;
    buf[0] = (char)tok_id;
    *out_ptr = buf;
    *out_len = 1u;
    return 0;
}

static void test_capture_guards(void) {
    /* Separator must occur exactly once and end at the split boundary. */
    const char *hay = "SYS\nEVIDENCE<SEP>QUESTION";
    size_t end = 0u;
    CHECK(tripi_hybrid_locate_unique(hay, strlen(hay), "<SEP>", 5u, &end) == 0);
    CHECK(tripi_hybrid_separator_unique(hay, strlen(hay), "<SEP>", 5u, end) == 0);
    CHECK(tripi_hybrid_separator_unique(hay, strlen(hay), "<SEP>", 5u, end + 1u) != 0);
    CHECK(tripi_hybrid_separator_unique("A<SEP>B<SEP>C", 13u, "<SEP>", 5u, 13u) != 0);
    CHECK(tripi_hybrid_separator_unique(hay, strlen(hay), "<NOPE>", 6u, end) != 0);

    /* Rendered prefix bytes must equal the decoded prefix bytes. */
    const int32_t ids[5] = { 'A', 'B', 'C', 'D', 'E' };
    char decode_buf[8];
    TriPiHybridTokenDecoder dec;
    dec.decode_one = byte_decode_one;
    dec.user       = decode_buf;

    uint32_t n_pos = 0u;
    uint8_t sha[TRIPI_SHA256_BYTES];
    CHECK(tripi_hybrid_split_prefix_rendered(ids, 5, &dec, "BC", 2u, "ABCDE", 5u, 3u,
                                            &n_pos, sha) == 0);
    CHECK(n_pos == 3u);

    /* A renderer/decoder disagreement fails closed. */
    n_pos = 0u;
    CHECK(tripi_hybrid_split_prefix_rendered(ids, 5, &dec, "BC", 2u, "ABXDE", 5u, 3u,
                                            &n_pos, sha) != 0);
    /* A rendered prompt shorter than the boundary fails closed. */
    CHECK(tripi_hybrid_split_prefix_rendered(ids, 5, &dec, "BC", 2u, "AB", 2u, 3u,
                                            &n_pos, sha) != 0);
    /* A NULL rendered prompt fails closed on the rendered variant. */
    CHECK(tripi_hybrid_split_prefix_rendered(ids, 5, &dec, "BC", 2u, NULL, 0u, 3u,
                                            &n_pos, sha) != 0);
    /* The legacy helper keeps its original contract. */
    CHECK(tripi_hybrid_split_prefix(ids, 5, &dec, "BC", 2u, 3u, &n_pos, sha) == 0);

    /* Context-budget gate: overflow and over-tmax budgets fail closed. */
    CHECK(tripi_hybrid_budget_fits(100, 50, 200) == 0);
    CHECK(tripi_hybrid_budget_fits(100, 100, 200) == 0);
    CHECK(tripi_hybrid_budget_fits(100, 101, 200) != 0);
    CHECK(tripi_hybrid_budget_fits(100, INT64_MAX, 200) != 0);
    CHECK(tripi_hybrid_budget_fits(-1, 0, 200) != 0);
    CHECK(tripi_hybrid_budget_fits(100, -1, 200) != 0);
    CHECK(tripi_hybrid_budget_fits(100, 0, 0) != 0);
}

typedef struct {
    TriPiHybridCache           *cache;
    TriPiHybridFingerprintPolicy pol;
    uint8_t                     page[512];
    size_t                      page_len;
    int                         tid;
    atomic_int                  acquires;
    atomic_int                  revokes;
} HybridStressCtx;

static void *hybrid_stress_worker(void *arg) {
    HybridStressCtx *s = (HybridStressCtx *)arg;
    char err[128];
    TriPiHybridPageInfo info;
    TriPiHybridEnvelope env;
    TriPiHybridDeleteResult dres;
    for (int iter = 0; iter < 120; iter++) {
        bool reused = false;
        if ((s->tid & 3) == 0 && (iter % 10) == 0) {
            (void)tripi_hybrid_cache_revoke(s->cache, "mf_t1", "shared_h", &dres);
            atomic_fetch_add(&s->revokes, 1);
            (void)tripi_hybrid_cache_put_ex(s->cache, "mf_t1", "shared_h",
                                            s->page, s->page_len, TRIPI_HYBRID_FAMILY_QWEN4,
                                            &s->pol, true, true, &info, &reused, err, sizeof(err));
        } else if ((iter % 3) == 0) {
            if (tripi_hybrid_cache_lease_acquire(s->cache, "mf_t1", "shared_h",
                                                 TRIPI_HYBRID_FAMILY_QWEN4, &s->pol,
                                                 &info, err, sizeof(err)) == TRIPI_HYBRID_OK) {
                (void)tripi_hybrid_cache_release_or_delete(s->cache, "mf_t1", "shared_h", false, &dres);
            }
        }
        TriPiHybridPageRef *ref = tripi_hybrid_cache_acquire(s->cache, "mf_t1", "shared_h", &info, &env);
        if (ref) {
            const uint8_t *b = tripi_hybrid_ref_blob(ref);
            size_t bl = tripi_hybrid_ref_len(ref);
            if (b && bl == s->page_len && memcmp(b, "MHSP", 4u) == 0 && env.n_pos == 128u) {
                atomic_fetch_add(&s->acquires, 1);
            }
            (void)tripi_hybrid_ref_is_revoked(s->cache, ref);
            tripi_hybrid_cache_release(s->cache, ref);
        }
        if ((iter % 20) == 0) {
            TriPiHybridCacheStats st;
            TriPiHybridTenantStats tst;
            tripi_hybrid_cache_stats(s->cache, &st);
            (void)tripi_hybrid_cache_tenant_stats(s->cache, "mf_t1", &tst);
        }
    }
    return NULL;
}

static void test_leased_handles_revocation_and_tsan(void) {
    uint8_t mfp[32], tfp[32], afp[32];
    fill_fp(mfp, 0x21);
    fill_fp(tfp, 0x51);
    fill_fp(afp, 0x81);
    char mhex[TRIPI_SHA256_HEX], thex[TRIPI_SHA256_HEX], ahex[TRIPI_SHA256_HEX];
    tripi_sha256_hex(mfp, mhex);
    tripi_sha256_hex(tfp, thex);
    tripi_sha256_hex(afp, ahex);
    TriPiHybridFingerprintPolicy pol = { mhex, thex, NULL };
    TriPiHybridFingerprintPolicy pol_ad = { mhex, thex, ahex };

    uint8_t page1[512], page2[512], page3[512];
    size_t len1 = make_page(page1, "MHSP", 64u, 128u, 8192u, mfp, tfp);
    size_t len2 = make_page(page2, "MHSP", 80u, 192u, 8192u, mfp, tfp);
    size_t len3 = make_page(page3, "MHSP", 96u, 256u, 8192u, mfp, tfp);

    TriPiHybridCache *c = tripi_hybrid_cache_create(len1 + len2, 4u);
    CHECK(c != NULL);
    if (!c) return;

    char err[256];
    TriPiHybridPageInfo info;
    TriPiHybridEnvelope env;
    TriPiHybridDeleteResult dres;
    bool reused = false;

    /* 1. Leased put + idempotent shared-handle lease attach + zero-body lease_acquire */
    CHECK(tripi_hybrid_cache_put_ex(c, "mf_t1", "shared_h", page1, len1,
                                    TRIPI_HYBRID_FAMILY_QWEN4, &pol, true, true,
                                    &info, &reused, err, sizeof(err)) == TRIPI_HYBRID_OK);
    CHECK(!reused && info.generation == 1u && info.lease_count == 1u);
    uint64_t gen1 = info.generation;

    CHECK(tripi_hybrid_cache_put_ex(c, "mf_t1", "shared_h", page1, len1,
                                    TRIPI_HYBRID_FAMILY_QWEN4, &pol, true, true,
                                    &info, &reused, err, sizeof(err)) == TRIPI_HYBRID_OK);
    CHECK(reused && info.generation == gen1 && info.lease_count == 2u);

    CHECK(tripi_hybrid_cache_lease_acquire(c, "mf_t1", "shared_h",
                                           TRIPI_HYBRID_FAMILY_QWEN4, &pol,
                                           &info, err, sizeof(err)) == TRIPI_HYBRID_OK);
    CHECK(info.generation == gen1 && info.lease_count == 3u);

    /* Fail-closed checks on zero-body lease_acquire (tenant, family, adapter fp) */
    CHECK(tripi_hybrid_cache_lease_acquire(c, "mf_t2", "shared_h",
                                           TRIPI_HYBRID_FAMILY_QWEN4, &pol,
                                           &info, err, sizeof(err)) == TRIPI_HYBRID_ERR_NOT_FOUND);
    CHECK(tripi_hybrid_cache_lease_acquire(c, "mf_t1", "shared_h",
                                           TRIPI_HYBRID_FAMILY_CASCADE, &pol,
                                           &info, err, sizeof(err)) == TRIPI_HYBRID_ERR_CROSS_FAMILY);
    CHECK(tripi_hybrid_cache_lease_acquire(c, "mf_t1", "shared_h",
                                           TRIPI_HYBRID_FAMILY_QWEN4, &pol_ad,
                                           &info, err, sizeof(err)) == TRIPI_HYBRID_ERR_FINGERPRINT);

    /* 2. Lease-aware DELETE prevents races on shared content-addressed handles */
    CHECK(!tripi_hybrid_cache_release_or_delete(c, "mf_t1", "shared_h", false, &dres));
    CHECK(dres.found && !dres.deleted && dres.remaining_leases == 2u && dres.generation == gen1);
    CHECK(tripi_hybrid_cache_get_envelope(c, "mf_t1", "shared_h", &info, &env));
    CHECK(info.lease_count == 2u && env.n_pos == 128u);

    /* 3. Zero-copy execution ref stays alive across forced revocation (deferred_free, zero UAF) */
    TriPiHybridPageRef *ref = tripi_hybrid_cache_acquire(c, "mf_t1", "shared_h", &info, &env);
    CHECK(ref != NULL && tripi_hybrid_ref_len(ref) == len1 && tripi_hybrid_ref_generation(ref) == gen1);
    CHECK(!tripi_hybrid_ref_is_revoked(c, ref));
    CHECK(tripi_hybrid_cache_active_refs(c) == 1u);

    uint64_t rev_before = tripi_hybrid_cache_revocation_gen(c);
    CHECK(tripi_hybrid_cache_revoke(c, "mf_t1", "shared_h", &dres));
    CHECK(dres.found && dres.deleted && dres.deferred_free && dres.remaining_leases == 0u);
    CHECK(dres.revocation_gen == rev_before + 1u);
    CHECK(tripi_hybrid_ref_is_revoked(c, ref));
    CHECK(!tripi_hybrid_cache_get(c, "mf_t1", "shared_h", &info)); /* vanished for future lookups */
    /* In-flight blob remains valid & byte-identical under ASan until release! */
    CHECK(memcmp(tripi_hybrid_ref_blob(ref), page1, len1) == 0);

    TriPiHybridTenantStats tst;
    CHECK(tripi_hybrid_cache_tenant_stats(c, "mf_t1", &tst));
    CHECK(tst.entries == 0u && tst.bytes == 0u && tst.active_leases == 0u &&
          tst.active_refs == 1u && tst.revocation_gen == dres.revocation_gen);

    tripi_hybrid_cache_release(c, ref);
    CHECK(tripi_hybrid_cache_active_refs(c) == 0u);
    TriPiHybridCacheStats st;
    tripi_hybrid_cache_stats(c, &st);
    CHECK(st.retired_entries == 0u && st.retired_bytes == 0u);

    /* 4. Safe atomic LRU eviction: evicts unleased LRU entry, NEVER evicts leased or active-ref entry */
    CHECK(tripi_hybrid_cache_put_ex(c, "mf_t1", "unleased_old", page1, len1,
                                    TRIPI_HYBRID_FAMILY_QWEN4, &pol, false, true,
                                    &info, &reused, err, sizeof(err)) == TRIPI_HYBRID_OK);
    CHECK(tripi_hybrid_cache_put_ex(c, "mf_t1", "leased_keep", page2, len2,
                                    TRIPI_HYBRID_FAMILY_QWEN4, &pol, true, true,
                                    &info, &reused, err, sizeof(err)) == TRIPI_HYBRID_OK);
    /* Inserting page3 (len3 > len1 so even evicting unleased_old can't fit with leased_keep)
     * MUST fail closed (507) WITHOUT evicting unleased_old (atomic all-or-nothing)! */
    CHECK(tripi_hybrid_cache_put_ex(c, "mf_t1", "too_big_for_remaining", page3, len3,
                                    TRIPI_HYBRID_FAMILY_QWEN4, &pol, true, true,
                                    &info, &reused, err, sizeof(err)) == TRIPI_HYBRID_ERR_FULL);
    CHECK(tripi_hybrid_cache_get(c, "mf_t1", "unleased_old", &info));
    CHECK(tripi_hybrid_cache_get(c, "mf_t1", "leased_keep", &info));

    /* Inserting another page of size len1 DOES fit by evicting unleased_old while keeping leased_keep! */
    CHECK(tripi_hybrid_cache_put_ex(c, "mf_t1", "new_fits", page1, len1,
                                    TRIPI_HYBRID_FAMILY_QWEN4, &pol, true, true,
                                    &info, &reused, err, sizeof(err)) == TRIPI_HYBRID_OK);
    CHECK(!tripi_hybrid_cache_get(c, "mf_t1", "unleased_old", &info));
    CHECK(tripi_hybrid_cache_get(c, "mf_t1", "leased_keep", &info));
    CHECK(tripi_hybrid_cache_get(c, "mf_t1", "new_fits", &info));

    /* 5. Per-tenant limits, lowered-cap underflow guard & tenant revocation */
    /* Lower per-tenant byte cap BELOW mf_t1's already-stored leased bytes (len1+len2 -> len1):
     * putting a smaller/equal page (len1) MUST NOT underflow (cap - tb) or bypass the cap! */
    tripi_hybrid_cache_set_tenant_limits(c, len1, 0u);
    CHECK(tripi_hybrid_cache_put_ex(c, "mf_t1", "underflow_probe_evict", page1, len1,
                                    TRIPI_HYBRID_FAMILY_QWEN4, &pol, false, true,
                                    &info, &reused, err, sizeof(err)) == TRIPI_HYBRID_ERR_FULL);
    CHECK(tripi_hybrid_cache_put_ex(c, "mf_t1", "underflow_probe_noevict", page1, len1,
                                    TRIPI_HYBRID_FAMILY_QWEN4, &pol, false, false,
                                    &info, &reused, err, sizeof(err)) == TRIPI_HYBRID_ERR_FULL);
    CHECK(!tripi_hybrid_cache_get(c, "mf_t1", "underflow_probe_evict", &info));
    CHECK(tripi_hybrid_cache_get(c, "mf_t1", "leased_keep", &info));
    CHECK(tripi_hybrid_cache_get(c, "mf_t1", "new_fits", &info));

    tripi_hybrid_cache_set_tenant_limits(c, len1, 1u);
    CHECK(tripi_hybrid_cache_put_ex(c, "mf_t2", "t2_big", page2, len2,
                                    TRIPI_HYBRID_FAMILY_QWEN4, &pol, false, true,
                                    &info, &reused, err, sizeof(err)) == TRIPI_HYBRID_ERR_FULL);
    uint64_t rev_t1 = 0u;
    CHECK(tripi_hybrid_cache_revoke_tenant(c, "mf_t1", &rev_t1) == 2u);
    CHECK(rev_t1 > 0u && tripi_hybrid_cache_entries(c) == 0u);
    tripi_hybrid_cache_set_tenant_limits(c, 0u, 0u);

    /* 6. Deferred destroy while an external zero-copy ref is still held (zero UAF/leak) */
    TriPiHybridCache *cd = tripi_hybrid_cache_create(0u, 0u);
    CHECK(cd != NULL);
    CHECK(tripi_hybrid_cache_put_ex(cd, "mf_t1", "def_h", page1, len1,
                                    TRIPI_HYBRID_FAMILY_QWEN4, &pol, true, true,
                                    &info, &reused, err, sizeof(err)) == TRIPI_HYBRID_OK);
    TriPiHybridPageRef *dref = tripi_hybrid_cache_acquire(cd, "mf_t1", "def_h", &info, &env);
    CHECK(dref != NULL);
    tripi_hybrid_cache_destroy(cd); /* defers free until final release */
    CHECK(memcmp(tripi_hybrid_ref_blob(dref), page1, len1) == 0);
    tripi_hybrid_cache_release(cd, dref); /* frees entry + cache cleanly */

    /* 7. 8-thread TSan concurrent lease/acquire/revoke/stats stress */
    CHECK(tripi_hybrid_cache_put_ex(c, "mf_t1", "shared_h", page1, len1,
                                    TRIPI_HYBRID_FAMILY_QWEN4, &pol, true, true,
                                    &info, &reused, err, sizeof(err)) == TRIPI_HYBRID_OK);
    enum { N_TH = 8 };
    pthread_t th[N_TH];
    HybridStressCtx sctx[N_TH];
    for (int i = 0; i < N_TH; i++) {
        memset(&sctx[i], 0, sizeof(sctx[i]));
        sctx[i].cache = c;
        sctx[i].pol = pol;
        memcpy(sctx[i].page, page1, len1);
        sctx[i].page_len = len1;
        sctx[i].tid = i;
        CHECK(pthread_create(&th[i], NULL, hybrid_stress_worker, &sctx[i]) == 0);
    }
    int tot_acq = 0;
    for (int i = 0; i < N_TH; i++) {
        CHECK(pthread_join(th[i], NULL) == 0);
        tot_acq += atomic_load(&sctx[i].acquires);
    }
    CHECK(tot_acq > 0);
    CHECK(tripi_hybrid_cache_active_refs(c) == 0u);

    tripi_hybrid_cache_destroy(c);
}

typedef struct {
    TriPiHybridCache            *cache;
    TriPiHybridFingerprintPolicy pol;
    uint8_t                      page_c[512];
    size_t                       len_c;
    uint8_t                      page_q[512];
    size_t                       len_q;
    int                          tid;
    atomic_int                   ok_ops;
} TtlFamilyStressCtx;

static void *ttl_family_stress_worker(void *arg) {
    TtlFamilyStressCtx *s = (TtlFamilyStressCtx *)arg;
    char err[128];
    TriPiHybridPageInfo info;
    TriPiHybridDeleteResult dres;
    bool reused = false;
    char tenant[32], handle[32];
    snprintf(tenant, sizeof(tenant), "ts_t%d", s->tid % 3);
    for (int iter = 0; iter < 80; iter++) {
        snprintf(handle, sizeof(handle), "h_%d_%d", s->tid % 2, iter % 4);
        bool is_q = ((iter & 1) == 0);
        (void)tripi_hybrid_cache_put_ex(
            s->cache, tenant, handle,
            is_q ? s->page_q : s->page_c,
            is_q ? s->len_q  : s->len_c,
            is_q ? TRIPI_HYBRID_FAMILY_QWEN4 : TRIPI_HYBRID_FAMILY_CASCADE,
            &s->pol, true, true, &info, &reused, err, sizeof(err));
        /* Cross-family release_or_delete_family must fail safely under concurrency */
        (void)tripi_hybrid_cache_release_or_delete_family(
            s->cache, tenant, handle,
            is_q ? TRIPI_HYBRID_FAMILY_CASCADE : TRIPI_HYBRID_FAMILY_QWEN4,
            true, &dres);
        TriPiHybridPageRef *ref = tripi_hybrid_cache_acquire(s->cache, tenant, handle, &info, NULL);
        if (ref) {
            if ((iter % 5) == 0) {
                (void)tripi_hybrid_cache_release_or_delete_family(
                    s->cache, tenant, handle,
                    is_q ? TRIPI_HYBRID_FAMILY_QWEN4 : TRIPI_HYBRID_FAMILY_CASCADE,
                    true, &dres);
            }
            tripi_hybrid_cache_release(s->cache, ref);
            atomic_fetch_add(&s->ok_ops, 1);
        }
        if ((iter % 15) == 0) usleep(1000);
    }
    return NULL;
}

static void test_remediation_caps_ttl_family_and_tenant_gens(void) {
    uint8_t mfp[32], tfp[32];
    fill_fp(mfp, 0x33);
    fill_fp(tfp, 0x66);
    char mhex[TRIPI_SHA256_HEX], thex[TRIPI_SHA256_HEX];
    tripi_sha256_hex(mfp, mhex);
    tripi_sha256_hex(tfp, thex);
    TriPiHybridFingerprintPolicy pol = { mhex, thex, NULL };

    uint8_t page_c[512], page_q[512], page_q2[512];
    size_t len_c  = make_page(page_c,  "CHSP", 64u, 128u, 8192u, mfp, tfp);
    size_t len_q  = make_page(page_q,  "MHSP", 64u, 128u, 8192u, mfp, tfp);
    size_t len_q2 = make_page(page_q2, "MHSP", 64u, 160u, 8192u, mfp, tfp);
    CHECK(len_c == len_q && len_q == len_q2);

    char err[256];
    TriPiHybridPageInfo info;
    TriPiHybridDeleteResult dres;
    bool reused = false;

    /* 1. R3(a): retired_bytes MUST count against global and per-tenant byte caps */
    {
        TriPiHybridCache *c = tripi_hybrid_cache_create(len_q, 4u);
        CHECK(c != NULL);
        CHECK(tripi_hybrid_cache_put_ex(c, "t1", "h1", page_q, len_q,
                                        TRIPI_HYBRID_FAMILY_QWEN4, &pol, false, true,
                                        &info, &reused, err, sizeof(err)) == TRIPI_HYBRID_OK);
        TriPiHybridPageRef *ref = tripi_hybrid_cache_acquire(c, "t1", "h1", &info, NULL);
        CHECK(ref != NULL);
        CHECK(tripi_hybrid_cache_revoke(c, "t1", "h1", &dres) && dres.deferred_free);
        TriPiHybridCacheStats st;
        tripi_hybrid_cache_stats(c, &st);
        CHECK(st.bytes == 0u && st.retired_bytes == len_q);

        /* Inserting another page while retired_bytes == max_bytes MUST fail closed (507)! */
        CHECK(tripi_hybrid_cache_put_ex(c, "t1", "h2", page_q2, len_q2,
                                        TRIPI_HYBRID_FAMILY_QWEN4, &pol, false, true,
                                        &info, &reused, err, sizeof(err)) == TRIPI_HYBRID_ERR_FULL);
        CHECK(tripi_hybrid_cache_put_ex(c, "t2", "h2", page_q2, len_q2,
                                        TRIPI_HYBRID_FAMILY_QWEN4, &pol, false, false,
                                        &info, &reused, err, sizeof(err)) == TRIPI_HYBRID_ERR_FULL);
        tripi_hybrid_cache_release(c, ref);
        /* Once in-flight ref drains, retired_bytes == 0 and put succeeds! */
        CHECK(tripi_hybrid_cache_put_ex(c, "t1", "h2", page_q2, len_q2,
                                        TRIPI_HYBRID_FAMILY_QWEN4, &pol, false, true,
                                        &info, &reused, err, sizeof(err)) == TRIPI_HYBRID_OK);
        tripi_hybrid_cache_destroy(c);

        /* Per-tenant retired_bytes enforcement */
        TriPiHybridCache *ct = tripi_hybrid_cache_create(len_q * 4u, 8u);
        CHECK(ct != NULL);
        tripi_hybrid_cache_set_tenant_limits(ct, len_q, 4u);
        CHECK(tripi_hybrid_cache_put_ex(ct, "t1", "h1", page_q, len_q,
                                        TRIPI_HYBRID_FAMILY_QWEN4, &pol, false, true,
                                        &info, &reused, err, sizeof(err)) == TRIPI_HYBRID_OK);
        TriPiHybridPageRef *tref = tripi_hybrid_cache_acquire(ct, "t1", "h1", &info, NULL);
        CHECK(tref != NULL);
        CHECK(tripi_hybrid_cache_revoke(ct, "t1", "h1", &dres) && dres.deferred_free);
        /* t1 cannot bypass its per-tenant byte cap while its retired page is still in-flight! */
        CHECK(tripi_hybrid_cache_put_ex(ct, "t1", "h2", page_q2, len_q2,
                                        TRIPI_HYBRID_FAMILY_QWEN4, &pol, false, true,
                                        &info, &reused, err, sizeof(err)) == TRIPI_HYBRID_ERR_FULL);
        /* Meanwhile t2 is unaffected and fits cleanly */
        CHECK(tripi_hybrid_cache_put_ex(ct, "t2", "h2", page_q2, len_q2,
                                        TRIPI_HYBRID_FAMILY_QWEN4, &pol, false, true,
                                        &info, &reused, err, sizeof(err)) == TRIPI_HYBRID_OK);
        tripi_hybrid_cache_release(ct, tref);
        tripi_hybrid_cache_destroy(ct);
    }

    /* 2. R3(b): Tenant-own-first eviction when acquire_lease=true && allow_lru_evict=true */
    {
        TriPiHybridCache *c = tripi_hybrid_cache_create(len_q * 2u, 4u);
        CHECK(c != NULL);
        /* Tenant B inserts older unleased entry; Tenant A inserts newer unleased entry */
        CHECK(tripi_hybrid_cache_put_ex(c, "tb", "b_old", page_q, len_q,
                                        TRIPI_HYBRID_FAMILY_QWEN4, &pol, false, true,
                                        &info, &reused, err, sizeof(err)) == TRIPI_HYBRID_OK);
        CHECK(tripi_hybrid_cache_put_ex(c, "ta", "a_new", page_q2, len_q2,
                                        TRIPI_HYBRID_FAMILY_QWEN4, &pol, false, true,
                                        &info, &reused, err, sizeof(err)) == TRIPI_HYBRID_OK);
        /* Tenant A requests a leased insert -> MUST evict ta's OWN a_new first, keeping tb's b_old! */
        CHECK(tripi_hybrid_cache_put_ex(c, "ta", "a_leased", page_q, len_q,
                                        TRIPI_HYBRID_FAMILY_QWEN4, &pol, true, true,
                                        &info, &reused, err, sizeof(err)) == TRIPI_HYBRID_OK);
        CHECK(tripi_hybrid_cache_get(c, "tb", "b_old", &info));
        CHECK(!tripi_hybrid_cache_get(c, "ta", "a_new", &info));
        CHECK(tripi_hybrid_cache_get(c, "ta", "a_leased", &info));

        /* Per-tenant cap failure must NEVER evict another tenant's entry */
        tripi_hybrid_cache_set_tenant_limits(c, len_q, 1u);
        CHECK(tripi_hybrid_cache_put_ex(c, "ta", "a_over_cap", page_q2, len_q2,
                                        TRIPI_HYBRID_FAMILY_QWEN4, &pol, true, true,
                                        &info, &reused, err, sizeof(err)) == TRIPI_HYBRID_ERR_FULL);
        CHECK(tripi_hybrid_cache_get(c, "tb", "b_old", &info));
        CHECK(tripi_hybrid_cache_get(c, "ta", "a_leased", &info));
        tripi_hybrid_cache_destroy(c);
    }

    /* 3. R3(b): Optional lease_ttl_ms expiry sweep prevents permanent starvation */
    {
        TriPiHybridCache *c = tripi_hybrid_cache_create(len_q, 4u);
        CHECK(c != NULL);
        tripi_hybrid_cache_set_lease_ttl_ms(c, 35u);
        CHECK(tripi_hybrid_cache_put_ex(c, "t1", "ttl_h", page_q, len_q,
                                        TRIPI_HYBRID_FAMILY_QWEN4, &pol, true, true,
                                        &info, &reused, err, sizeof(err)) == TRIPI_HYBRID_OK);
        CHECK(info.lease_count == 1u);
        /* Before expiry, cache is pinned and refuses eviction */
        CHECK(tripi_hybrid_cache_put_ex(c, "t2", "evictor", page_q2, len_q2,
                                        TRIPI_HYBRID_FAMILY_QWEN4, &pol, false, true,
                                        &info, &reused, err, sizeof(err)) == TRIPI_HYBRID_ERR_FULL);
        usleep(55000); /* > 35 ms TTL */
        /* Lookup sweeps expired lease -> lease_count == 0, still readable until evicted */
        CHECK(tripi_hybrid_cache_get(c, "t1", "ttl_h", &info));
        CHECK(info.lease_count == 0u);
        TriPiHybridCacheStats st;
        tripi_hybrid_cache_stats(c, &st);
        CHECK(st.total_leases == 0u);
        /* Now t2 can cleanly evict the abandoned expired-lease entry! */
        CHECK(tripi_hybrid_cache_put_ex(c, "t2", "evictor", page_q2, len_q2,
                                        TRIPI_HYBRID_FAMILY_QWEN4, &pol, true, true,
                                        &info, &reused, err, sizeof(err)) == TRIPI_HYBRID_OK);
        CHECK(!tripi_hybrid_cache_get(c, "t1", "ttl_h", &info));
        CHECK(tripi_hybrid_cache_get(c, "t2", "evictor", &info) && info.lease_count == 1u);
        tripi_hybrid_cache_destroy(c);
    }

    /* 4. R8.3: tripi_hybrid_cache_release_or_delete_family enforces expected family under lock */
    {
        TriPiHybridCache *c = tripi_hybrid_cache_create(len_c * 4u, 8u);
        CHECK(c != NULL);
        CHECK(tripi_hybrid_cache_put_ex(c, "t1", "h_cas", page_c, len_c,
                                        TRIPI_HYBRID_FAMILY_CASCADE, &pol, true, true,
                                        &info, &reused, err, sizeof(err)) == TRIPI_HYBRID_OK);
        CHECK(tripi_hybrid_cache_lease_acquire(c, "t1", "h_cas", TRIPI_HYBRID_FAMILY_CASCADE,
                                               &pol, &info, err, sizeof(err)) == TRIPI_HYBRID_OK);
        CHECK(info.lease_count == 2u);

        /* Wrong family -> TRIPI_HYBRID_ERR_CROSS_FAMILY, handle and lease_count untouched! */
        CHECK(tripi_hybrid_cache_release_or_delete_family(
                  c, "t1", "h_cas", TRIPI_HYBRID_FAMILY_QWEN4, true, &dres) == TRIPI_HYBRID_ERR_CROSS_FAMILY);
        CHECK(dres.found && !dres.deleted && dres.remaining_leases == 2u);
        CHECK(tripi_hybrid_cache_get(c, "t1", "h_cas", &info) && info.lease_count == 2u);

        /* Matching family (non-forced) decrements lease_count 2 -> 1 */
        CHECK(tripi_hybrid_cache_release_or_delete_family(
                  c, "t1", "h_cas", TRIPI_HYBRID_FAMILY_CASCADE, false, &dres) == TRIPI_HYBRID_OK);
        CHECK(dres.found && !dres.deleted && dres.remaining_leases == 1u);

        /* Matching family (second release) deletes handle */
        CHECK(tripi_hybrid_cache_release_or_delete_family(
                  c, "t1", "h_cas", TRIPI_HYBRID_FAMILY_CASCADE, false, &dres) == TRIPI_HYBRID_OK);
        CHECK(dres.found && dres.deleted && dres.remaining_leases == 0u);
        CHECK(!tripi_hybrid_cache_get(c, "t1", "h_cas", &info));

        /* Missing handle -> TRIPI_HYBRID_ERR_NOT_FOUND */
        CHECK(tripi_hybrid_cache_release_or_delete_family(
                  c, "t1", "h_cas", TRIPI_HYBRID_FAMILY_CASCADE, false, &dres) == TRIPI_HYBRID_ERR_NOT_FOUND);
        CHECK(!dres.found && !dres.deleted);
        tripi_hybrid_cache_destroy(c);
    }

    /* 5. R8.4: Bounded tenant_gens (<= 1024 entries) + monotonic global_evicted_gen floor */
    {
        TriPiHybridCache *c = tripi_hybrid_cache_create(len_q * 4u, 8u);
        CHECK(c != NULL);
        uint64_t gen_t0 = 0u, gen_last = 0u;
        for (int i = 0; i < 1500; i++) {
            char tid[32];
            snprintf(tid, sizeof(tid), "uniq_t_%d", i);
            CHECK(tripi_hybrid_cache_put_ex(c, tid, "h", page_q, len_q,
                                            TRIPI_HYBRID_FAMILY_QWEN4, &pol, false, true,
                                            &info, &reused, err, sizeof(err)) == TRIPI_HYBRID_OK);
            CHECK(tripi_hybrid_cache_revoke(c, tid, "h", &dres) && dres.deleted);
            if (i == 0)    gen_t0   = dres.revocation_gen;
            if (i == 1499) gen_last = dres.revocation_gen;
        }
        TriPiHybridTenantStats tst0, tst_last;
        CHECK(tripi_hybrid_cache_tenant_stats(c, "uniq_t_0", &tst0));
        CHECK(tripi_hybrid_cache_tenant_stats(c, "uniq_t_1499", &tst_last));
        /* Evicted uniq_t_0 falls back to monotonic global_evicted_gen >= gen_t0 */
        CHECK(tst0.revocation_gen >= gen_t0 && tst0.revocation_gen > 0u);
        /* Most recent tenant retains exact revocation_gen */
        CHECK(tst_last.revocation_gen == gen_last);
        tripi_hybrid_cache_destroy(c);
    }

    /* 6. TSan stress: concurrent lease_ttl_ms + release_or_delete_family + retired_bytes */
    {
        TriPiHybridCache *c = tripi_hybrid_cache_create(len_q * 3u, 8u);
        CHECK(c != NULL);
        tripi_hybrid_cache_set_lease_ttl_ms(c, 5u);
        enum { N_TH = 6 };
        pthread_t th[N_TH];
        TtlFamilyStressCtx sctx[N_TH];
        for (int i = 0; i < N_TH; i++) {
            memset(&sctx[i], 0, sizeof(sctx[i]));
            sctx[i].cache = c;
            sctx[i].pol   = pol;
            memcpy(sctx[i].page_c, page_c, len_c);
            sctx[i].len_c = len_c;
            memcpy(sctx[i].page_q, page_q, len_q);
            sctx[i].len_q = len_q;
            sctx[i].tid   = i;
            CHECK(pthread_create(&th[i], NULL, ttl_family_stress_worker, &sctx[i]) == 0);
        }
        int tot = 0;
        for (int i = 0; i < N_TH; i++) {
            CHECK(pthread_join(th[i], NULL) == 0);
            tot += atomic_load(&sctx[i].ok_ops);
        }
        CHECK(tot > 0);
        CHECK(tripi_hybrid_cache_active_refs(c) == 0u);
        tripi_hybrid_cache_destroy(c);
    }
}

static void test_v2_envelope_and_recurrent_codecs(void) {
    uint8_t mfp[32], tfp[32], page[512];
    fill_fp(mfp, 0x21);
    fill_fp(tfp, 0x42);
    char err[256];
    TriPiHybridEnvelope env;
    TriPiHybridRecurrentQuant rq = TRIPI_HYBRID_RECURRENT_FP32;

    /* Valid v2 Int8Group32 (0x0002) and Bf16 (0x0004) envelopes */
    size_t len = make_page(page, "MHSP", 64u, 128u, 8192u, mfp, tfp);
    wr_u16(page + 4, TRIPI_HYBRID_VERSION_V2);
    wr_u16(page + 6, TRIPI_HYBRID_FLAG_RECURRENT_INT8_G32);
    CHECK(tripi_hybrid_envelope_parse(page, len, &env, err, sizeof(err)) == TRIPI_HYBRID_OK);
    CHECK(tripi_hybrid_envelope_recurrent_quant(env.version, env.flags, &rq, err, sizeof(err)) == 0 &&
          rq == TRIPI_HYBRID_RECURRENT_INT8_G32);

    wr_u16(page + 6, TRIPI_HYBRID_FLAG_RECURRENT_BF16);
    CHECK(tripi_hybrid_envelope_parse(page, len, &env, err, sizeof(err)) == TRIPI_HYBRID_OK);
    CHECK(tripi_hybrid_envelope_recurrent_quant(env.version, env.flags, &rq, err, sizeof(err)) == 0 &&
          rq == TRIPI_HYBRID_RECURRENT_BF16);

    /* Invalid v2 flag combinations fail closed */
    wr_u16(page + 6, 0x0000u);
    CHECK(tripi_hybrid_envelope_parse(page, len, &env, err, sizeof(err)) == TRIPI_HYBRID_ERR_INVALID);
    wr_u16(page + 6, 0x0006u);
    CHECK(tripi_hybrid_envelope_parse(page, len, &env, err, sizeof(err)) == TRIPI_HYBRID_ERR_INVALID);
    wr_u16(page + 6, 0x0003u); /* enable_thinking set */
    CHECK(tripi_hybrid_envelope_parse(page, len, &env, err, sizeof(err)) == TRIPI_HYBRID_ERR_INVALID);
    wr_u16(page + 6, 0x0012u); /* unknown reserved bit */
    CHECK(tripi_hybrid_envelope_parse(page, len, &env, err, sizeof(err)) == TRIPI_HYBRID_ERR_INVALID);
    wr_u16(page + 4, 3u);
    wr_u16(page + 6, TRIPI_HYBRID_FLAG_RECURRENT_INT8_G32);
    CHECK(tripi_hybrid_envelope_parse(page, len, &env, err, sizeof(err)) == TRIPI_HYBRID_ERR_INVALID);

    /* n_pos == 0 and tmax == 0 fail closed in envelope parse */
    len = make_page(page, "CHSP", 64u, 0u, 8192u, mfp, tfp);
    CHECK(tripi_hybrid_envelope_parse(page, len, &env, err, sizeof(err)) == TRIPI_HYBRID_ERR_INVALID);
    len = make_page(page, "CHSP", 64u, 0u, 0u, mfp, tfp);
    CHECK(tripi_hybrid_envelope_parse(page, len, &env, err, sizeof(err)) == TRIPI_HYBRID_ERR_INVALID);

    /* Partial-tail (37 elems) + subnormal clamp (0x0001 = 2^-24) + canonical zero block */
    float vals[37], out[37];
    memset(vals, 0, sizeof(vals));
    vals[0]  = 1.0e-6f; /* tiny -> amax/127 underflows FP16 -> subnormal clamp 0x0001! */
    vals[32] = 0.0f;    /* tail group all zero -> canonical zero block 0x0000 */
    uint8_t enc[64];
    size_t elen = 0u;
    uint64_t want_len = 0u;
    CHECK(tripi_hybrid_recurrent_wire_bytes(37u, TRIPI_HYBRID_RECURRENT_INT8_G32, &want_len) == 0 &&
          want_len == 41u); /* 2 groups * 2B + 37B */
    CHECK(tripi_hybrid_recurrent_encode_f32(vals, 37u, TRIPI_HYBRID_RECURRENT_INT8_G32,
                                            enc, sizeof(enc), &elen, err, sizeof(err)) == 0 &&
          elen == 41u);
    CHECK(enc[0] == 0x01u && enc[1] == 0x00u); /* subnormal clamp 0x0001 */
    CHECK(enc[34] == 0x00u && enc[35] == 0x00u); /* canonical zero block on tail */
    CHECK(tripi_hybrid_recurrent_decode_f32(enc, 37u, TRIPI_HYBRID_RECURRENT_INT8_G32,
                                            out, err, sizeof(err)) == 0);
    CHECK(out[0] > 0.0f && out[32] == 0.0f);

    /* Constant-time 32-byte compare */
    CHECK(tripi_hybrid_ct_eq32(mfp, mfp));
    CHECK(!tripi_hybrid_ct_eq32(mfp, tfp));

    /* MHSP v3 envelope (272 B) + X-TriPi-Hybrid-Renew idempotent lease & working-set eviction */
    {
        uint8_t v3[512];
        memset(v3, 0, sizeof(v3));
        memcpy(v3, "MHSP", 4u);
        wr_u16(v3 + 4u, TRIPI_HYBRID_VERSION_V3);
        wr_u16(v3 + 6u, TRIPI_HYBRID_FLAG_RECURRENT_INT8_G32);
        wr_u32(v3 + 8u, TRIPI_HYBRID_MHSP_V3_HEADER_BYTES);
        wr_u32(v3 + 12u, (uint32_t)(sizeof(v3) - TRIPI_HYBRID_MHSP_V3_HEADER_BYTES));
        wr_u32(v3 + 16u, 73u);
        wr_u32(v3 + 20u, 4096u);
        memcpy(v3 + 24u, mfp, 32u);
        memcpy(v3 + 56u, tfp, 32u);
        TriPiHybridMmMeta mm;
        memset(&mm, 0, sizeof(mm));
        mm.present = true; mm.mrope_delta = -58;
        mm.mrope_sec[0] = 11u; mm.mrope_sec[1] = 11u; mm.mrope_sec[2] = 10u;
        mm.mm_flags = (uint8_t)(TRIPI_HYBRID_MM_FLAG_HAS_MEDIA | TRIPI_HYBRID_MM_FLAG_HAS_CANVAS_MROPE);
        mm.next_image_idx = 1u;
        memset(mm.media_digest, 0x5Au, 32u);
        tripi_hybrid_mhsp_v3_write_mm_ext(&mm, v3 + 228u);

        CHECK(tripi_hybrid_envelope_parse(v3, sizeof(v3), &env, err, sizeof(err)) == TRIPI_HYBRID_OK);
        CHECK(env.version == 3u && env.header_bytes == 272u && env.mm_meta.present &&
              env.mm_meta.mrope_delta == -58 && env.mm_meta.next_image_idx == 1u);

        char mhex[65], thex[65];
        tripi_sha256_hex(mfp, mhex);
        tripi_sha256_hex(tfp, thex);
        TriPiHybridFingerprintPolicy pol = { mhex, thex, NULL };
        TriPiHybridCache *c = tripi_hybrid_cache_create(sizeof(v3) * 2u, 4u);
        CHECK(c != NULL);
        if (c) {
            TriPiHybridPageInfo info;
            memset(&info, 0, sizeof(info));
            bool reused = false;
            CHECK(tripi_hybrid_cache_put_renew(c, "t1", "v3_h1", v3, sizeof(v3),
                                               TRIPI_HYBRID_FAMILY_QWEN4, &pol, true, true,
                                               &info, &reused, err, sizeof(err)) == TRIPI_HYBRID_OK);
            CHECK(!reused && info.lease_count == 1u && info.version == 3u && info.mm_meta.present);
            for (int k = 0; k < 10; k++) {
                CHECK(tripi_hybrid_cache_lease_renew(c, "t1", "v3_h1", TRIPI_HYBRID_FAMILY_QWEN4,
                                                     &pol, &info, err, sizeof(err)) == TRIPI_HYBRID_OK);
                CHECK(info.lease_count == 1u);
            }
            CHECK(tripi_hybrid_cache_put_renew(c, "t1", "v3_h1", v3, sizeof(v3),
                                               TRIPI_HYBRID_FAMILY_QWEN4, &pol, true, true,
                                               &info, &reused, err, sizeof(err)) == TRIPI_HYBRID_OK);
            CHECK(reused && info.lease_count == 1u);
            tripi_hybrid_cache_destroy(c);
        }
    }
}

int main(void) {
    test_envelope();
    test_v2_envelope_and_recurrent_codecs();
    test_handle_alphabet();
    test_cache();
    test_batch_b1();
    test_adapter_policy();
    test_admit_never_caches();
    test_route_body_cap();
    test_capture_guards();
    test_leased_handles_revocation_and_tsan();
    test_remediation_caps_ttl_family_and_tenant_gens();
    printf("hybridstate_route_unit: %d checks, %d failures\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
