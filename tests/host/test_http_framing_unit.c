/*
 * test_http_framing_unit.c - Host-native ASan+UBSan+LSan unit & socketpair test suite
 *                            for Wave 2 Task H1 (strict HTTP/1.0 & HTTP/1.1 framing,
 *                            incremental parsing, explicit TriPiHttpConn lifetime,
 *                            pre-body auth/authz, bounded deadlines, headers_sent guard,
 *                            partial-write/error propagation, exactly-once cleanup hooks,
 *                            checked route registration, X-Request-ID, sanitized logs).
 */
#define _GNU_SOURCE

#include <errno.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/eventfd.h>
#include <sys/socket.h>
#include <unistd.h>

#include "tripi_json.h"
#include "tripi_server_http.h"
#include "tripi_time.h"

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); \
        exit(1); \
    } \
} while (0)

/* ============================================================================
 * Helpers
 * ============================================================================ */

static TriPiHttpParseResult parse_with_chunk_size(const uint8_t *raw, size_t raw_len,
                                                  size_t chunk_sz, size_t max_hdr,
                                                  size_t max_body, TriPiHttpParser *out_p,
                                                  size_t *out_total_consumed) {
    tripi_http_parser_init(out_p, max_hdr);
    size_t pos = 0u;
    TriPiHttpParseResult r = TRIPI_HTTP_PARSE_NEED_DATA;
    while (pos < raw_len && r == TRIPI_HTTP_PARSE_NEED_DATA) {
        size_t take = raw_len - pos;
        if (take > chunk_sz) take = chunk_sz;
        size_t cons = 0u;
        r = tripi_http_parser_feed(out_p, raw + pos, take, &cons);
        CHECK(cons <= take, "consumed must never exceed fed length");
        pos += cons;
        if (r == TRIPI_HTTP_PARSE_HEADERS_OK) {
            r = tripi_http_parser_begin_body(out_p, max_body);
            if (r == TRIPI_HTTP_PARSE_COMPLETE || r == TRIPI_HTTP_PARSE_ERROR) break;
        } else if (cons == 0u && r == TRIPI_HTTP_PARSE_NEED_DATA) {
            break;
        }
    }
    if (out_total_consumed) *out_total_consumed = pos;
    return r;
}

typedef struct {
    int   status;
    char *headers;
    char *body;
    size_t body_len;
    char *raw;
    size_t raw_len;
} RawHttpResp;

static void raw_resp_free(RawHttpResp *r) {
    free(r->headers);
    free(r->body);
    free(r->raw);
    memset(r, 0, sizeof(*r));
}

static void read_all_resp(int fd, RawHttpResp *out) {
    memset(out, 0, sizeof(*out));
    size_t cap = 4096u, len = 0u;
    char *buf = (char *)malloc(cap);
    CHECK(buf != NULL, "oom resp");
    for (;;) {
        if (len + 1024u >= cap) {
            cap *= 2u;
            buf = (char *)realloc(buf, cap);
            CHECK(buf != NULL, "oom realloc");
        }
        ssize_t n = recv(fd, buf + len, cap - len - 1u, 0);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) break;
        len += (size_t)n;
    }
    buf[len] = '\0';
    out->raw     = buf;
    out->raw_len = len;

    char *sep = strstr(buf, "\r\n\r\n");
    if (sep) {
        size_t hlen = (size_t)(sep - buf);
        out->headers = (char *)malloc(hlen + 1u);
        CHECK(out->headers != NULL, "oom headers");
        memcpy(out->headers, buf, hlen);
        out->headers[hlen] = '\0';
        (void)sscanf(out->headers, "HTTP/1.1 %d", &out->status);
        out->body_len = len - (hlen + 4u);
        out->body = (char *)malloc(out->body_len + 1u);
        CHECK(out->body != NULL, "oom body");
        if (out->body_len > 0u) memcpy(out->body, sep + 4, out->body_len);
        out->body[out->body_len] = '\0';
    }
}

static bool extract_header_value(const char *headers, const char *name, char *out, size_t cap) {
    if (!headers || !name || !out || cap == 0u) return false;
    size_t nlen = strlen(name);
    const char *p = headers;
    while (*p) {
        const char *eol = strstr(p, "\r\n");
        size_t llen = eol ? (size_t)(eol - p) : strlen(p);
        if (llen > nlen + 1u && strncasecmp(p, name, nlen) == 0 && p[nlen] == ':') {
            const char *v = p + nlen + 1u;
            const char *end = p + llen;
            while (v < end && (*v == ' ' || *v == '\t')) v++;
            while (end > v && (end[-1] == ' ' || end[-1] == '\t')) end--;
            size_t vl = (size_t)(end - v);
            if (vl >= cap) vl = cap - 1u;
            memcpy(out, v, vl);
            out[vl] = '\0';
            return true;
        }
        if (!eol) break;
        p = eol + 2;
    }
    return false;
}

typedef struct {
    const TriPiHttpRouter *router;
    int                    fd;
    TriPiHttpCloseReason   close_reason;
    int                    final_status;
    int                    interim_status;
    bool                   write_error;
    uint64_t               requests_handled;
    int                    dispatch_rc;
} SingleDispatchCtx;

static void *single_dispatch_thread(void *arg) {
    SingleDispatchCtx *c = (SingleDispatchCtx *)arg;
    TriPiHttpConn conn;
    CHECK(tripi_http_conn_init(&conn, &c->router->tp, &c->router->limits, c->fd) == 0, "conn_init");
    c->dispatch_rc      = tripi_http_conn_dispatch_one(c->router, &conn);
    c->close_reason     = conn.close_reason;
    c->final_status     = conn.final_status;
    c->interim_status   = conn.last_interim_status;
    c->write_error      = conn.write_error;
    c->requests_handled = conn.requests_handled;
    tripi_http_conn_destroy(&conn);
    close(c->fd);
    return NULL;
}

static void exchange_raw(const TriPiHttpRouter *router, const void *req_bytes, size_t req_len,
                         size_t send_chunk, RawHttpResp *resp, SingleDispatchCtx *out_ctx) {
    int sv[2];
    CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0, "socketpair");
    SingleDispatchCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.router = router;
    ctx.fd     = sv[1];

    pthread_t th;
    CHECK(pthread_create(&th, NULL, single_dispatch_thread, &ctx) == 0, "pthread_create");

    const uint8_t *p = (const uint8_t *)req_bytes;
    size_t sent = 0u;
    while (sent < req_len) {
        size_t step = req_len - sent;
        if (send_chunk > 0u && step > send_chunk) step = send_chunk;
        ssize_t n = send(sv[0], p + sent, step, MSG_NOSIGNAL);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) break;
        sent += (size_t)n;
    }

    read_all_resp(sv[0], resp);
    close(sv[0]);
    pthread_join(th, NULL);
    if (out_ctx) *out_ctx = ctx;
}

/* ============================================================================
 * Group 1: Pure Validators, Request-ID, Sanitization & Structured Log Formatting
 * ============================================================================ */

static void test_pure_validators_and_logs(void) {
    size_t bytes = 0u;
    CHECK(tripi_http_parse_max_body_mb("1", &bytes) == 0 && bytes == 1024u * 1024u, "max-body-mb 1");
    CHECK(tripi_http_parse_max_body_mb("32", &bytes) == 0 && bytes == 32u * 1024u * 1024u, "max-body-mb 32");
    CHECK(tripi_http_parse_max_body_mb("4096", &bytes) == 0 && bytes == 4096ULL * 1024ULL * 1024ULL, "max-body-mb 4096");

    CHECK(tripi_http_parse_max_body_mb(NULL, &bytes) != 0, "NULL rejected");
    CHECK(tripi_http_parse_max_body_mb("", &bytes) != 0, "empty rejected");
    CHECK(tripi_http_parse_max_body_mb("0", &bytes) != 0, "0 rejected");
    CHECK(tripi_http_parse_max_body_mb("-1", &bytes) != 0, "-1 rejected");
    CHECK(tripi_http_parse_max_body_mb("+16", &bytes) != 0, "+16 rejected");
    CHECK(tripi_http_parse_max_body_mb(" 16", &bytes) != 0, "leading space rejected");
    CHECK(tripi_http_parse_max_body_mb("16 ", &bytes) != 0, "trailing space rejected");
    CHECK(tripi_http_parse_max_body_mb("16mb", &bytes) != 0, "trailing junk rejected");
    CHECK(tripi_http_parse_max_body_mb("abc", &bytes) != 0, "alpha rejected");
    CHECK(tripi_http_parse_max_body_mb("1.5", &bytes) != 0, "float rejected");
    CHECK(tripi_http_parse_max_body_mb("4097", &bytes) != 0, "above upper bound rejected");
    CHECK(tripi_http_parse_max_body_mb("9999999999999999999999999", &bytes) != 0, "overflow rejected");

    /* X-Request-ID validation & uniqueness */
    CHECK(tripi_http_request_id_valid("a", 1), "1-char id valid");
    CHECK(tripi_http_request_id_valid("Trace_01.req-XYZ", 16), "mixed safe chars valid");
    char max64[65];
    memset(max64, 'A', 64);
    max64[64] = '\0';
    CHECK(tripi_http_request_id_valid(max64, 64), "64-char id valid");
    CHECK(!tripi_http_request_id_valid(max64, 65), "65-char id rejected");
    CHECK(!tripi_http_request_id_valid("", 0), "empty id rejected");
    CHECK(!tripi_http_request_id_valid("bad id", 6), "space in id rejected");
    CHECK(!tripi_http_request_id_valid("bad\rid", 6), "CR in id rejected");
    CHECK(!tripi_http_request_id_valid("bad\nid", 6), "LF in id rejected");
    CHECK(!tripi_http_request_id_valid("bad/id", 6), "slash in id rejected");
    CHECK(!tripi_http_request_id_valid("bad\"id", 6), "quote in id rejected");
    CHECK(!tripi_http_request_id_valid("bad\x00id", 6), "NUL in id rejected");

    char id1[65], id2[65];
    tripi_http_generate_request_id(id1);
    tripi_http_generate_request_id(id2);
    CHECK(tripi_http_request_id_valid(id1, strlen(id1)), "gen id1 valid");
    CHECK(tripi_http_request_id_valid(id2, strlen(id2)), "gen id2 valid");
    CHECK(strcmp(id1, id2) != 0, "generated ids unique");

    /* Error shape selection */
    CHECK(tripi_http_error_shape_for_path("/api/chat") == TRIPI_HTTP_ERR_SHAPE_OLLAMA, "/api/ -> ollama");
    CHECK(tripi_http_error_shape_for_path("/v1/chat/completions") == TRIPI_HTTP_ERR_SHAPE_OPENAI, "/v1/ -> openai");
    CHECK(tripi_http_error_shape_for_path("/unknown") == TRIPI_HTTP_ERR_SHAPE_OPENAI, "other -> openai");
    CHECK(tripi_http_error_shape_for_path(NULL) == TRIPI_HTTP_ERR_SHAPE_OPENAI, "NULL -> openai");

    /* Route sanitization & JSON log line */
    char sroute[96];
    tripi_http_sanitize_route("/v1/foo/bar?api_key=SECRET123&prompt=private", sroute, sizeof(sroute));
    CHECK(strcmp(sroute, "/v1/foo/bar") == 0, "query stripped from sanitized route");
    CHECK(strstr(sroute, "SECRET123") == NULL, "secret stripped");

    TriPiHttpLogEntry le;
    memset(&le, 0, sizeof(le));
    le.request_id     = id1;
    le.method         = "POST";
    le.route          = "/v1/chat/completions";
    le.status         = 200;
    le.interim_status = 100;
    le.duration_ms    = 4.25;
    le.bytes_written  = 512u;
    le.write_error    = false;
    le.close_reason   = TRIPI_HTTP_CLOSE_COMPLETE;
    char line[512];
    int n = tripi_http_format_log_line(&le, line, sizeof(line));
    CHECK(n > 0, "format_log_line ok");
    char jerr[128] = {0};
    TriPiJson *lj = tripi_json_parse_ex(line, (size_t)n, TRIPI_JSON_PARSE_STRICT, jerr, sizeof(jerr));
    CHECK(lj != NULL && lj->type == TRIPI_JSON_OBJECT, "structured log is strict JSON");
    CHECK(strcmp(tripi_json_get_str(lj, "request_id", ""), id1) == 0, "log request_id");
    CHECK(strcmp(tripi_json_get_str(lj, "route", ""), "/v1/chat/completions") == 0, "log route");
    CHECK(tripi_json_get_i64(lj, "status", 0) == 200, "log status");
    CHECK(tripi_json_get_i64(lj, "interim_status", 0) == 100, "log interim_status");
    tripi_json_free(lj);

    printf("ok (1) pure validators (--max-body-mb, X-Request-ID, error shape, sanitized log)\n");
}

/* ============================================================================
 * Group 2: Incremental Parser — Byte-by-Byte Splits, Pipelining & Every Malformed Case
 * ============================================================================ */

static void test_incremental_parser_and_malformed(void) {
    /* 1. Valid POST with body across chunk sizes 1, 2, 3, 7, full */
    const char *good_post =
        "POST /v1/chat/completions?debug=1 HTTP/1.1\r\n"
        "Host: [::1]:8000\r\n"
        "X-API-Key: key-abc-123\r\n"
        "X-Tenant-Id: tenant_42\r\n"
        "X-Request-ID: req.client_001-ok\r\n"
        "Content-Type: application/json\r\n"
        "Content-Length: 17\r\n"
        "\r\n"
        "{\"hello\":\"world\"}";
    const size_t splits[] = { 1, 2, 3, 7, 19, 1024 };
    for (size_t s = 0; s < sizeof(splits) / sizeof(splits[0]); s++) {
        TriPiHttpParser p;
        size_t consumed = 0u;
        TriPiHttpParseResult r = parse_with_chunk_size(
            (const uint8_t *)good_post, strlen(good_post), splits[s], 65536u, 4096u, &p, &consumed);
        CHECK(r == TRIPI_HTTP_PARSE_COMPLETE, "valid POST parsed cleanly");
        CHECK(consumed == strlen(good_post), "exact consumed length");
        CHECK(strcmp(p.req.method, "POST") == 0, "method POST");
        CHECK(strcmp(p.req.path, "/v1/chat/completions") == 0, "query stripped from path");
        CHECK(p.req.http_major == 1 && p.req.http_minor == 1, "HTTP/1.1");
        CHECK(strcmp(p.req.host, "[::1]:8000") == 0, "IPv6 Host preserved");
        CHECK(p.req.has_api_key_hdr && strcmp(p.req.api_key_hdr, "key-abc-123") == 0, "X-API-Key parsed");
        CHECK(strcmp(p.req.tenant_hdr, "tenant_42") == 0, "X-Tenant-Id parsed");
        CHECK(p.req.request_id_from_client && strcmp(p.req.request_id, "req.client_001-ok") == 0, "X-Request-ID parsed");
        CHECK(p.req.body_len == 17u && strcmp(p.req.body, "{\"hello\":\"world\"}") == 0, "body exact");
        tripi_http_parser_free(&p);
    }

    /* 2. Valid HTTP/1.0 without Host */
    {
        const char *h10 = "GET /health HTTP/1.0\r\n\r\n";
        TriPiHttpParser p;
        size_t cons = 0u;
        TriPiHttpParseResult r = parse_with_chunk_size(
            (const uint8_t *)h10, strlen(h10), 1u, 65536u, 4096u, &p, &cons);
        CHECK(r == TRIPI_HTTP_PARSE_COMPLETE && p.req.http_major == 1 && p.req.http_minor == 0,
              "HTTP/1.0 without Host accepted");
        tripi_http_parser_free(&p);
    }

    /* 3. Pipelined two requests in single buffer (1-byte & full feeds) */
    {
        const char *pipe_req =
            "POST /a HTTP/1.1\r\nHost: localhost\r\nContent-Length: 5\r\n\r\nHELLO"
            "GET /b HTTP/1.1\r\nHost: localhost\r\n\r\n";
        size_t tot = strlen(pipe_req);
        for (int pass = 0; pass < 2; pass++) {
            size_t step = (pass == 0) ? 1u : tot;
            TriPiHttpParser p;
            size_t cons1 = 0u;
            TriPiHttpParseResult r1 = parse_with_chunk_size(
                (const uint8_t *)pipe_req, tot, step, 65536u, 4096u, &p, &cons1);
            CHECK(r1 == TRIPI_HTTP_PARSE_COMPLETE, "pipelined req1 complete");
            CHECK(strcmp(p.req.path, "/a") == 0 && p.req.body_len == 5 && strcmp(p.req.body, "HELLO") == 0,
                  "pipelined req1 exact");
            CHECK(cons1 < tot, "pipelined req2 bytes preserved");

            tripi_http_parser_reset(&p);
            size_t rem = tot - cons1;
            size_t cons2 = 0u;
            TriPiHttpParseResult r2 = TRIPI_HTTP_PARSE_NEED_DATA;
            size_t off = cons1;
            while (off < tot && r2 == TRIPI_HTTP_PARSE_NEED_DATA) {
                size_t tk = (tot - off > step) ? step : (tot - off);
                size_t c = 0u;
                r2 = tripi_http_parser_feed(&p, (const uint8_t *)pipe_req + off, tk, &c);
                off += c;
                cons2 += c;
                if (r2 == TRIPI_HTTP_PARSE_HEADERS_OK) {
                    r2 = tripi_http_parser_begin_body(&p, 4096u);
                }
            }
            CHECK(r2 == TRIPI_HTTP_PARSE_COMPLETE && cons2 == rem && strcmp(p.req.path, "/b") == 0,
                  "pipelined req2 parsed cleanly from remaining bytes");
            tripi_http_parser_free(&p);
        }
    }

    /* 4. Exhaustive malformed / framing-attack rejection matrix */
    struct {
        const char         *label;
        const char         *data;
        size_t              len;
        TriPiHttpParseError expect_err;
        int                 expect_status;
    } bad_cases[] = {
        { "leading_empty_line",    "\r\nGET /health HTTP/1.1\r\nHost: a\r\n\r\n", 0, TRIPI_HTTP_ERR_BAD_REQUEST, 400 },
        { "leading_space",         " GET /health HTTP/1.1\r\nHost: a\r\n\r\n", 0, TRIPI_HTTP_ERR_BAD_REQUEST, 400 },
        { "double_space",          "GET  /health HTTP/1.1\r\nHost: a\r\n\r\n", 0, TRIPI_HTTP_ERR_BAD_REQUEST, 400 },
        { "trailing_space_ver",    "GET /health HTTP/1.1 \r\nHost: a\r\n\r\n", 0, TRIPI_HTTP_ERR_BAD_REQUEST, 400 },
        { "bare_lf_reqline",       "GET /health HTTP/1.1\nHost: a\r\n\r\n", 0, TRIPI_HTTP_ERR_BAD_REQUEST, 400 },
        { "bare_lf_header",        "GET /health HTTP/1.1\r\nHost: a\n\r\n", 0, TRIPI_HTTP_ERR_BAD_REQUEST, 400 },
        { "bare_cr_reqline",       "GET /health HTTP/1.1\rHost: a\r\n\r\n", 0, TRIPI_HTTP_ERR_BAD_REQUEST, 400 },
        { "bare_cr_header",        "GET /health HTTP/1.1\r\nHost: a\rX\r\n\r\n", 0, TRIPI_HTTP_ERR_BAD_REQUEST, 400 },
        { "embedded_nul_target",   "GET /he\0alth HTTP/1.1\r\nHost: a\r\n\r\n", 34, TRIPI_HTTP_ERR_EMBEDDED_NUL, 400 },
        { "embedded_nul_header",   "GET /health HTTP/1.1\r\nHost: a\r\nX-Foo: b\0c\r\n\r\n", 45, TRIPI_HTTP_ERR_EMBEDDED_NUL, 400 },
        { "ctl_in_target",         "GET /a\x01""b HTTP/1.1\r\nHost: a\r\n\r\n", 0, TRIPI_HTTP_ERR_BAD_REQUEST, 400 },
        { "del_in_header",         "GET /health HTTP/1.1\r\nHost: a\r\nX-A: b\x7f""c\r\n\r\n", 0, TRIPI_HTTP_ERR_BAD_REQUEST, 400 },
        { "non_origin_target",     "GET http://evil/x HTTP/1.1\r\nHost: a\r\n\r\n", 0, TRIPI_HTTP_ERR_BAD_REQUEST, 400 },
        { "asterisk_on_get",       "GET * HTTP/1.1\r\nHost: a\r\n\r\n", 0, TRIPI_HTTP_ERR_BAD_REQUEST, 400 },
        { "fragment_in_target",    "GET /health#sec HTTP/1.1\r\nHost: a\r\n\r\n", 0, TRIPI_HTTP_ERR_BAD_REQUEST, 400 },
        { "bad_version_syntax",    "GET /health HTTP/1\r\nHost: a\r\n\r\n", 0, TRIPI_HTTP_ERR_BAD_REQUEST, 400 },
        { "http_2_0_unsupported",  "GET /health HTTP/2.0\r\nHost: a\r\n\r\n", 0, TRIPI_HTTP_ERR_BAD_VERSION, 505 },
        { "http_0_9_unsupported",  "GET /health HTTP/0.9\r\nHost: a\r\n\r\n", 0, TRIPI_HTTP_ERR_BAD_VERSION, 505 },
        { "method_too_long",       "VERYVERYLONGMETHODNAME /health HTTP/1.1\r\nHost: a\r\n\r\n", 0, TRIPI_HTTP_ERR_METHOD_TOO_LONG, 501 },
        { "missing_host_h11",      "GET /health HTTP/1.1\r\nUser-Agent: x\r\n\r\n", 0, TRIPI_HTTP_ERR_MISSING_HOST, 400 },
        { "duplicate_host",        "GET /health HTTP/1.1\r\nHost: a\r\nHost: b\r\n\r\n", 0, TRIPI_HTTP_ERR_MISSING_HOST, 400 },
        { "empty_host_h11",        "GET /health HTTP/1.1\r\nHost: \r\n\r\n", 0, TRIPI_HTTP_ERR_MISSING_HOST, 400 },
        { "bad_host_port",         "GET /health HTTP/1.1\r\nHost: localhost:99999\r\n\r\n", 0, TRIPI_HTTP_ERR_MISSING_HOST, 400 },
        { "bad_host_slash",        "GET /health HTTP/1.1\r\nHost: a/b\r\n\r\n", 0, TRIPI_HTTP_ERR_MISSING_HOST, 400 },
        { "obs_fold",              "GET /health HTTP/1.1\r\nHost: a\r\n folded: 1\r\n\r\n", 0, TRIPI_HTTP_ERR_BAD_REQUEST, 400 },
        { "space_before_colon",    "GET /health HTTP/1.1\r\nHost : a\r\n\r\n", 0, TRIPI_HTTP_ERR_BAD_REQUEST, 400 },
        { "invalid_hdr_name",      "GET /health HTTP/1.1\r\nHost: a\r\nBad@Name: 1\r\n\r\n", 0, TRIPI_HTTP_ERR_BAD_REQUEST, 400 },
        { "dup_auth",              "GET /v1/models HTTP/1.1\r\nHost: a\r\nAuthorization: Bearer a\r\nAuthorization: Bearer b\r\n\r\n", 0, TRIPI_HTTP_ERR_DUP_CREDENTIALS, 400 },
        { "dup_apikey",            "GET /v1/models HTTP/1.1\r\nHost: a\r\nX-API-Key: a\r\nX-API-Key: b\r\n\r\n", 0, TRIPI_HTTP_ERR_DUP_CREDENTIALS, 400 },
        { "auth_plus_apikey",      "GET /v1/models HTTP/1.1\r\nHost: a\r\nAuthorization: Bearer a\r\nX-API-Key: a\r\n\r\n", 0, TRIPI_HTTP_ERR_DUP_CREDENTIALS, 400 },
        { "empty_auth",            "GET /v1/models HTTP/1.1\r\nHost: a\r\nAuthorization:   \r\n\r\n", 0, TRIPI_HTTP_ERR_DUP_CREDENTIALS, 400 },
        { "dup_tenant",            "GET /v1/models HTTP/1.1\r\nHost: a\r\nX-Tenant-Id: t1\r\nX-Tenant-Id: t2\r\n\r\n", 0, TRIPI_HTTP_ERR_DUP_TENANT, 400 },
        { "dup_cl_same",           "POST /x HTTP/1.1\r\nHost: a\r\nContent-Length: 5\r\nContent-Length: 5\r\n\r\n12345", 0, TRIPI_HTTP_ERR_AMBIGUOUS_FRAMING, 400 },
        { "dup_cl_diff",           "POST /x HTTP/1.1\r\nHost: a\r\nContent-Length: 5\r\nContent-Length: 9\r\n\r\n12345", 0, TRIPI_HTTP_ERR_AMBIGUOUS_FRAMING, 400 },
        { "cl_comma",              "POST /x HTTP/1.1\r\nHost: a\r\nContent-Length: 5, 5\r\n\r\n12345", 0, TRIPI_HTTP_ERR_AMBIGUOUS_FRAMING, 400 },
        { "cl_negative",           "POST /x HTTP/1.1\r\nHost: a\r\nContent-Length: -5\r\n\r\n", 0, TRIPI_HTTP_ERR_AMBIGUOUS_FRAMING, 400 },
        { "cl_plus",               "POST /x HTTP/1.1\r\nHost: a\r\nContent-Length: +5\r\n\r\n12345", 0, TRIPI_HTTP_ERR_AMBIGUOUS_FRAMING, 400 },
        { "cl_alpha",              "POST /x HTTP/1.1\r\nHost: a\r\nContent-Length: 5x\r\n\r\n12345", 0, TRIPI_HTTP_ERR_AMBIGUOUS_FRAMING, 400 },
        { "cl_overflow_u64",       "POST /x HTTP/1.1\r\nHost: a\r\nContent-Length: 999999999999999999999999999\r\n\r\n", 0, TRIPI_HTTP_ERR_AMBIGUOUS_FRAMING, 400 },
        { "cl_overflow_i64max",    "POST /x HTTP/1.1\r\nHost: a\r\nContent-Length: 18446744073709551615\r\n\r\n", 0, TRIPI_HTTP_ERR_AMBIGUOUS_FRAMING, 400 },
        { "te_plus_cl",            "POST /x HTTP/1.1\r\nHost: a\r\nTransfer-Encoding: chunked\r\nContent-Length: 5\r\n\r\n", 0, TRIPI_HTTP_ERR_AMBIGUOUS_FRAMING, 400 },
        { "cl_plus_te",            "POST /x HTTP/1.1\r\nHost: a\r\nContent-Length: 5\r\nTransfer-Encoding: chunked\r\n\r\n", 0, TRIPI_HTTP_ERR_AMBIGUOUS_FRAMING, 400 },
        { "te_on_http_1_0",        "POST /x HTTP/1.0\r\nHost: a\r\nTransfer-Encoding: chunked\r\n\r\n", 0, TRIPI_HTTP_ERR_AMBIGUOUS_FRAMING, 400 },
        { "te_unsupported_501",    "POST /x HTTP/1.1\r\nHost: a\r\nTransfer-Encoding: chunked\r\n\r\n", 0, TRIPI_HTTP_ERR_UNSUPPORTED_TE, 501 },
        { "te_empty_400",          "POST /x HTTP/1.1\r\nHost: a\r\nTransfer-Encoding:   \r\n\r\n", 0, TRIPI_HTTP_ERR_AMBIGUOUS_FRAMING, 400 },
        { "cl_exceeds_max_body",   "POST /x HTTP/1.1\r\nHost: a\r\nContent-Length: 99999\r\n\r\n", 0, TRIPI_HTTP_ERR_PAYLOAD_TOO_LARGE, 413 },
    };

    for (size_t i = 0; i < sizeof(bad_cases) / sizeof(bad_cases[0]); i++) {
        size_t dlen = bad_cases[i].len ? bad_cases[i].len : strlen(bad_cases[i].data);
        /* Test both 1-byte incremental split and full-buffer feed */
        for (int m = 0; m < 2; m++) {
            TriPiHttpParser p;
            TriPiHttpParseResult r = parse_with_chunk_size(
                (const uint8_t *)bad_cases[i].data, dlen, (m == 0) ? 1u : dlen, 65536u, 1024u, &p, NULL);
            if (r != TRIPI_HTTP_PARSE_ERROR ||
                p.err_code != bad_cases[i].expect_err ||
                p.err_status != bad_cases[i].expect_status) {
                fprintf(stderr, "FAIL case=%s mode=%d got r=%d err=%d(%s) st=%d expected err=%d st=%d\n",
                        bad_cases[i].label, m, (int)r, (int)p.err_code,
                        tripi_http_parse_error_str(p.err_code), p.err_status,
                        (int)bad_cases[i].expect_err, bad_cases[i].expect_status);
                exit(1);
            }
            CHECK(p.req.body == NULL, "failed parse must never leak/retain body");
            tripi_http_parser_free(&p);
        }
    }

    /* 5. Oversized URI (>511 path) -> 414; Oversized headers (>64 KiB) -> 431; Incomplete EOF -> 400 */
    {
        char big_uri[700];
        memset(big_uri, 'a', 600);
        big_uri[0] = '/';
        big_uri[600] = '\0';
        char req[800];
        snprintf(req, sizeof(req), "GET %s HTTP/1.1\r\nHost: a\r\n\r\n", big_uri);
        TriPiHttpParser p;
        TriPiHttpParseResult r = parse_with_chunk_size((const uint8_t *)req, strlen(req), 1u, 65536u, 1024u, &p, NULL);
        CHECK(r == TRIPI_HTTP_PARSE_ERROR && p.err_code == TRIPI_HTTP_ERR_URI_TOO_LONG && p.err_status == 414,
              "path > 511 rejected with 414");
        tripi_http_parser_free(&p);
    }
    {
        /* 65 KiB header block -> 431 */
        size_t hcap = 70000u;
        char *big_hdr = (char *)malloc(hcap);
        CHECK(big_hdr != NULL, "oom big_hdr");
        size_t pos = (size_t)snprintf(big_hdr, hcap, "GET /health HTTP/1.1\r\nHost: a\r\n");
        for (int k = 0; k < 100 && pos + 800u < hcap; k++) {
            pos += (size_t)snprintf(big_hdr + pos, hcap - pos, "X-Pad-%03d: ", k);
            memset(big_hdr + pos, 'z', 700u);
            pos += 700u;
            big_hdr[pos++] = '\r';
            big_hdr[pos++] = '\n';
        }
        big_hdr[pos++] = '\r';
        big_hdr[pos++] = '\n';
        TriPiHttpParser p;
        TriPiHttpParseResult r = parse_with_chunk_size((const uint8_t *)big_hdr, pos, 13u, 65536u, 1024u, &p, NULL);
        CHECK(r == TRIPI_HTTP_PARSE_ERROR && p.err_code == TRIPI_HTTP_ERR_HEADERS_TOO_LARGE && p.err_status == 431,
              ">64 KiB headers rejected with 431");
        tripi_http_parser_free(&p);
        free(big_hdr);
    }
    {
        /* Incomplete body EOF -> 400 */
        const char *trunc = "POST /v1/x HTTP/1.1\r\nHost: a\r\nContent-Length: 20\r\n\r\nshort";
        TriPiHttpParser p;
        TriPiHttpParseResult r = parse_with_chunk_size((const uint8_t *)trunc, strlen(trunc), 3u, 65536u, 1024u, &p, NULL);
        CHECK(r == TRIPI_HTTP_PARSE_NEED_DATA, "truncated body needs more data");
        r = tripi_http_parser_eof(&p);
        CHECK(r == TRIPI_HTTP_PARSE_ERROR && p.err_code == TRIPI_HTTP_ERR_INCOMPLETE && p.err_status == 400,
              "EOF mid-body returns INCOMPLETE 400");
        tripi_http_parser_free(&p);
    }
    {
        /* Duplicate or unsafe X-Request-ID is NOT adopted by parser */
        const char *dup_rid =
            "GET /health HTTP/1.1\r\nHost: a\r\nX-Request-ID: ok-1\r\nX-Request-ID: ok-2\r\n\r\n";
        TriPiHttpParser p;
        TriPiHttpParseResult r = parse_with_chunk_size((const uint8_t *)dup_rid, strlen(dup_rid), 1u, 65536u, 1024u, &p, NULL);
        CHECK(r == TRIPI_HTTP_PARSE_COMPLETE && p.req.request_id[0] == '\0' && !p.req.request_id_from_client,
              "duplicate X-Request-ID cleared for server regeneration");
        tripi_http_parser_free(&p);
    }

    printf("ok (2) incremental parser (1..N splits, pipelining, HTTP/1.0+1.1, 46+ malformed/framing rejections)\n");
}

/* ============================================================================
 * Group 3: Checked Route Registration (Duplicates, Shadowing, Overflow)
 * ============================================================================ */

static void dummy_conn_handler(TriPiHttpConn *conn, const TriPiHttpReq *req, void *ctx) {
    (void)req; (void)ctx;
    (void)tripi_http_conn_send_json(conn, 200, "OK", "{\"ok\":true}", 11);
}

static void test_route_registration_checks(void) {
    TriPiHttpTransport tp = { NULL, -1, 1024u, NULL };
    TriPiHttpRouter r;
    tripi_http_router_init(&r, &tp);

    /* Exact + disjoint prefix on same method allowed */
    CHECK(tripi_http_router_add_conn(&r, "GET", "/v1/models", false, 0, dummy_conn_handler, NULL) == 0, "add exact");
    CHECK(tripi_http_router_add_conn(&r, "GET", "/v1/models/", true, 0, dummy_conn_handler, NULL) == 0, "add disjoint prefix");
    CHECK(tripi_http_router_add_conn(&r, "POST", "/v1/models", false, 0, dummy_conn_handler, NULL) == 0, "different method allowed");

    /* Duplicate exact & duplicate prefix rejected */
    CHECK(tripi_http_router_add_conn(&r, "GET", "/v1/models", false, 0, dummy_conn_handler, NULL) != 0, "dup exact rejected");
    CHECK(tripi_http_router_add_conn(&r, "GET", "/v1/models/", true, 0, dummy_conn_handler, NULL) != 0, "dup prefix rejected");

    /* Exact shadowed by existing prefix rejected */
    CHECK(tripi_http_router_add_conn(&r, "GET", "/v1/models/qwen", false, 0, dummy_conn_handler, NULL) != 0,
          "exact shadowed by prefix rejected");

    /* Existing exact shadowed by new broader prefix rejected */
    CHECK(tripi_http_router_add_conn(&r, "GET", "/v1/", true, 0, dummy_conn_handler, NULL) != 0,
          "broad prefix shadowing existing routes rejected");

    /* Narrower prefix shadowed by existing prefix rejected */
    CHECK(tripi_http_router_add_conn(&r, "GET", "/v1/models/sub/", true, 0, dummy_conn_handler, NULL) != 0,
          "overlapping narrower prefix rejected");

    /* Invalid method/path/handler rejected */
    CHECK(tripi_http_router_add_conn(&r, "", "/x", false, 0, dummy_conn_handler, NULL) != 0, "empty method rejected");
    CHECK(tripi_http_router_add_conn(&r, "GET", "no-slash", false, 0, dummy_conn_handler, NULL) != 0, "no leading slash rejected");
    CHECK(tripi_http_router_add_conn(&r, "GET", "/with?q=1", false, 0, dummy_conn_handler, NULL) != 0, "query in route rejected");
    CHECK(tripi_http_router_add_conn(&r, "GET", "/null", false, 0, NULL, NULL) != 0, "NULL handler rejected");

    /* Table overflow check: fill to exact TRIPI_HTTP_MAX_ROUTES (128), then 129th fails */
    tripi_http_router_init(&r, &tp);
    static char paths[TRIPI_HTTP_MAX_ROUTES + 2][32];
    for (int i = 0; i < TRIPI_HTTP_MAX_ROUTES; i++) {
        snprintf(paths[i], sizeof(paths[i]), "/r/%d", i);
        CHECK(tripi_http_router_add_conn(&r, "GET", paths[i], false, 0, dummy_conn_handler, NULL) == 0,
              "register up to TRIPI_HTTP_MAX_ROUTES");
    }
    snprintf(paths[TRIPI_HTTP_MAX_ROUTES], sizeof(paths[0]), "/r/overflow");
    CHECK(tripi_http_router_add_conn(&r, "GET", paths[TRIPI_HTTP_MAX_ROUTES], false, 0, dummy_conn_handler, NULL) != 0,
          "route table overflow rejected");

    printf("ok (3) route table validation (duplicate, exact/prefix shadowing, invalid args, 128-slot overflow)\n");
}

/* ============================================================================
 * Group 4 & 5: Pre-Body Auth/Authz, Zero Body Read, X-Request-ID & Sanitized Logs
 * ============================================================================ */

typedef struct {
    int  handler_hits;
    char last_log[512];
    int  log_count;
    bool deny_403;
    bool deny_429;
} AuthTestCtx;

static void auth_echo_handler(TriPiHttpConn *conn, const TriPiHttpReq *req, void *ctx) {
    AuthTestCtx *ac = (AuthTestCtx *)ctx;
    ac->handler_hits++;
    (void)tripi_http_conn_send_json(conn, 200, "OK",
                                    req->body ? req->body : "{}",
                                    req->body ? req->body_len : 2u);
}

static void capture_log_fn(const TriPiHttpLogEntry *entry, void *ctx) {
    AuthTestCtx *ac = (AuthTestCtx *)ctx;
    ac->log_count++;
    (void)tripi_http_format_log_line(entry, ac->last_log, sizeof(ac->last_log));
}

static void custom_authz_fn(TriPiHttpConn *conn, const TriPiHttpReq *req,
                            const TriPiHttpRoute *matched_route,
                            TriPiHttpAuthzDecision *dec, void *ctx) {
    (void)conn; (void)req; (void)matched_route;
    AuthTestCtx *ac = (AuthTestCtx *)ctx;
    if (ac->deny_403) {
        dec->action  = TRIPI_HTTP_AUTHZ_DENY;
        dec->status  = 403;
        dec->message = "scope denied";
    } else if (ac->deny_429) {
        dec->action        = TRIPI_HTTP_AUTHZ_DENY;
        dec->status        = 429;
        dec->retry_after_s = 7;
        dec->message       = "tenant rate limit exceeded";
    } else {
        dec->action        = TRIPI_HTTP_AUTHZ_ALLOW;
        dec->authenticated = true;
    }
}

static void test_prebody_auth_request_id_and_logs(void) {
    AuthTestCtx ac;
    memset(&ac, 0, sizeof(ac));

    TriPiHttpTransport tp = { NULL, -1, 1024u, "top-secret-key-999" };
    TriPiHttpRouter r;
    tripi_http_router_init(&r, &tp);
    tripi_http_router_set_logger(&r, capture_log_fn, &ac, false);
    CHECK(tripi_http_router_add_conn(&r, "GET",  "/health",              false, TRIPI_HTTP_ROUTE_PUBLIC, dummy_conn_handler, NULL) == 0, "reg /health");
    CHECK(tripi_http_router_add_conn(&r, "GET",  "/v1/models/",          true,  TRIPI_HTTP_ROUTE_NONE,   auth_echo_handler, &ac) == 0, "reg /v1/models/");
    CHECK(tripi_http_router_add_conn(&r, "POST", "/v1/chat/completions", false, TRIPI_HTTP_ROUTE_NONE,   auth_echo_handler, &ac) == 0, "reg /v1/chat");
    CHECK(tripi_http_router_add_conn(&r, "POST", "/api/chat",            false, TRIPI_HTTP_ROUTE_NONE,   auth_echo_handler, &ac) == 0, "reg /api/chat");

    /* 1. Unauthenticated 100 MiB Content-Length with ZERO body bytes sent & client write end kept open!
     *    Server MUST immediately return 401 WITHOUT blocking for body or allocating 100 MiB! */
    {
        const char *hdr_only =
            "POST /v1/chat/completions HTTP/1.1\r\n"
            "Host: localhost\r\n"
            "X-Request-ID: early-401-openai\r\n"
            "Content-Length: 104857600\r\n\r\n";
        RawHttpResp resp;
        SingleDispatchCtx dctx;
        double t0 = tripi_mono_sec();
        exchange_raw(&r, hdr_only, strlen(hdr_only), 0u, &resp, &dctx);
        double dt = tripi_mono_sec() - t0;
        CHECK(dt < 1.0, "early 401 must not wait for 100 MiB body");
        CHECK(resp.status == 401 && dctx.final_status == 401, "401 Unauthorized");
        CHECK(strstr(resp.body, "\"invalid_api_key\"") != NULL, "OpenAI 401 JSON shape");
        char rid[65] = {0};
        CHECK(extract_header_value(resp.headers, "X-Request-ID", rid, sizeof(rid)) &&
              strcmp(rid, "early-401-openai") == 0, "X-Request-ID echoed on early 401");
        CHECK(ac.handler_hits == 0, "handler not invoked");
        raw_resp_free(&resp);
    }

    /* 2. Same on Ollama path /api/chat -> Ollama JSON error shape + X-Request-ID */
    {
        const char *hdr_only =
            "POST /api/chat HTTP/1.1\r\n"
            "Host: localhost\r\n"
            "X-Request-ID: early-401-ollama\r\n"
            "Content-Length: 104857600\r\n\r\n";
        RawHttpResp resp;
        exchange_raw(&r, hdr_only, strlen(hdr_only), 0u, &resp, NULL);
        CHECK(resp.status == 401, "401 on /api/chat");
        TriPiJson *ej = tripi_json_parse(resp.body, resp.body_len);
        CHECK(ej && tripi_json_get(ej, "error") && tripi_json_get(ej, "error")->type == TRIPI_JSON_STRING,
              "Ollama 401 JSON shape");
        tripi_json_free(ej);
        char rid[65] = {0};
        CHECK(extract_header_value(resp.headers, "X-Request-ID", rid, sizeof(rid)) &&
              strcmp(rid, "early-401-ollama") == 0, "X-Request-ID echoed on Ollama 401");
        raw_resp_free(&resp);
    }

    /* 3. Deterministic precedence: unknown route without auth -> 401 (NOT 404); with auth -> 404 */
    {
        const char *u1 = "POST /v1/unknown HTTP/1.1\r\nHost: localhost\r\nContent-Length: 5000000\r\n\r\n";
        RawHttpResp resp;
        exchange_raw(&r, u1, strlen(u1), 0u, &resp, NULL);
        CHECK(resp.status == 401, "unknown route requires auth first (401 before 404 & before body)");
        char rid[65] = {0};
        CHECK(extract_header_value(resp.headers, "X-Request-ID", rid, sizeof(rid)) &&
              tripi_http_request_id_valid(rid, strlen(rid)), "generated X-Request-ID echoed on 401");
        raw_resp_free(&resp);

        const char *u2 =
            "POST /v1/unknown HTTP/1.1\r\nHost: localhost\r\n"
            "X-API-Key: top-secret-key-999\r\n"
            "X-Request-ID: req-404-test\r\n"
            "Content-Length: 5000000\r\n\r\n";
        exchange_raw(&r, u2, strlen(u2), 0u, &resp, NULL);
        CHECK(resp.status == 404 && strstr(resp.body, "\"not_found\"") != NULL,
              "authenticated unknown route returns 404 before body read");
        CHECK(extract_header_value(resp.headers, "X-Request-ID", rid, sizeof(rid)) &&
              strcmp(rid, "req-404-test") == 0, "X-Request-ID echoed on 404");
        raw_resp_free(&resp);
    }

    /* 4. Authenticated wrong method -> 405 Method Not Allowed with Allow header before body */
    {
        const char *wm =
            "GET /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
            "Authorization: Bearer top-secret-key-999\r\n\r\n";
        RawHttpResp resp;
        exchange_raw(&r, wm, strlen(wm), 0u, &resp, NULL);
        CHECK(resp.status == 405 && strstr(resp.headers, "Allow: POST") != NULL, "405 with Allow: POST");
        raw_resp_free(&resp);
    }

    /* 5. Authenticated oversized Content-Length (>1024) -> 413 BEFORE allocating/reading body (OpenAI & Ollama) */
    {
        const char *big_oai =
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
            "Authorization: Bearer top-secret-key-999\r\n"
            "X-Request-ID: big-413-oai\r\n"
            "Content-Length: 104857600\r\n\r\n";
        RawHttpResp resp;
        exchange_raw(&r, big_oai, strlen(big_oai), 0u, &resp, NULL);
        CHECK(resp.status == 413 && strstr(resp.body, "\"request_too_large\"") != NULL, "413 OpenAI shape before body");
        char rid[65] = {0};
        CHECK(extract_header_value(resp.headers, "X-Request-ID", rid, sizeof(rid)) &&
              strcmp(rid, "big-413-oai") == 0, "X-Request-ID echoed on 413");
        raw_resp_free(&resp);

        const char *big_ol =
            "POST /api/chat HTTP/1.1\r\nHost: localhost\r\n"
            "X-API-Key: top-secret-key-999\r\n"
            "X-Request-ID: big-413-ol\r\n"
            "Content-Length: 104857600\r\n\r\n";
        exchange_raw(&r, big_ol, strlen(big_ol), 0u, &resp, NULL);
        CHECK(resp.status == 413, "413 Ollama before body");
        TriPiJson *ej = tripi_json_parse(resp.body, resp.body_len);
        CHECK(ej && tripi_json_get(ej, "error") && tripi_json_get(ej, "error")->type == TRIPI_JSON_STRING,
              "413 Ollama JSON error shape");
        tripi_json_free(ej);
        raw_resp_free(&resp);
    }

    /* 6. Valid authenticated request + sanitized log verification (NO secrets or prompts in logs!) */
    {
        const char *body = "{\"prompt\":\"PRIVATE_PROMPT_BODY_SECRET\"}";
        char req[512];
        snprintf(req, sizeof(req),
            "POST /v1/chat/completions?token=QUERY_LEAK_SECRET HTTP/1.1\r\n"
            "Host: localhost\r\n"
            "Authorization: Bearer top-secret-key-999\r\n"
            "X-Request-ID: trace-ok-1\r\n"
            "Content-Length: %zu\r\n\r\n%s", strlen(body), body);
        RawHttpResp resp;
        exchange_raw(&r, req, strlen(req), 1u, &resp, NULL); /* 1-byte split over socketpair! */
        CHECK(resp.status == 200 && strcmp(resp.body, body) == 0, "byte-by-byte POST 200");
        CHECK(ac.handler_hits == 1, "handler hit once");
        CHECK(strstr(ac.last_log, "\"request_id\":\"trace-ok-1\"") != NULL, "log has request_id");
        CHECK(strstr(ac.last_log, "\"route\":\"/v1/chat/completions\"") != NULL, "log has sanitized route");
        CHECK(strstr(ac.last_log, "top-secret-key-999") == NULL, "log excludes auth secret");
        CHECK(strstr(ac.last_log, "Bearer") == NULL, "log excludes Authorization header");
        CHECK(strstr(ac.last_log, "QUERY_LEAK_SECRET") == NULL, "log excludes query string");
        CHECK(strstr(ac.last_log, "PRIVATE_PROMPT_BODY_SECRET") == NULL, "log excludes prompt content");
        raw_resp_free(&resp);
    }

    /* 7. Prefix route logs wildcard template instead of raw dynamic segment */
    {
        const char *req =
            "GET /v1/models/private-tenant-model-id HTTP/1.1\r\n"
            "Host: localhost\r\n"
            "X-API-Key: top-secret-key-999\r\n\r\n";
        RawHttpResp resp;
        exchange_raw(&r, req, strlen(req), 0u, &resp, NULL);
        CHECK(resp.status == 200, "prefix route 200");
        CHECK(strstr(ac.last_log, "\"route\":\"/v1/models/*\"") != NULL, "prefix route logged as template");
        CHECK(strstr(ac.last_log, "private-tenant-model-id") == NULL, "dynamic segment omitted from log");
        raw_resp_free(&resp);
    }

    /* 8. OPTIONS preflight (valid 204 with X-Request-ID, invalid method 405, body 400) */
    {
        const char *opt_ok =
            "OPTIONS /v1/chat/completions HTTP/1.1\r\n"
            "Host: localhost\r\n"
            "Origin: https://example.com\r\n"
            "Access-Control-Request-Method: POST\r\n"
            "Access-Control-Request-Headers: Authorization, Content-Type\r\n"
            "X-Request-ID: opt-204-id\r\n\r\n";
        RawHttpResp resp;
        exchange_raw(&r, opt_ok, strlen(opt_ok), 0u, &resp, NULL);
        CHECK(resp.status == 204 && resp.body_len == 0, "OPTIONS 204 no body");
        CHECK(strstr(resp.headers, "Content-Length:") == NULL, "204 omits Content-Length");
        char rid[65] = {0};
        CHECK(extract_header_value(resp.headers, "X-Request-ID", rid, sizeof(rid)) &&
              strcmp(rid, "opt-204-id") == 0, "X-Request-ID echoed on OPTIONS 204");
        raw_resp_free(&resp);

        const char *opt_bad_m =
            "OPTIONS /v1/chat/completions HTTP/1.1\r\n"
            "Host: localhost\r\n"
            "Access-Control-Request-Method: TRACE\r\n"
            "X-Request-ID: opt-405-id\r\n\r\n";
        exchange_raw(&r, opt_bad_m, strlen(opt_bad_m), 0u, &resp, NULL);
        CHECK(resp.status == 405, "OPTIONS disallowed method -> 405");
        CHECK(extract_header_value(resp.headers, "X-Request-ID", rid, sizeof(rid)) &&
              strcmp(rid, "opt-405-id") == 0, "X-Request-ID echoed on OPTIONS 405");
        raw_resp_free(&resp);
    }

    /* 9. Custom pre-body Authz hook returning 403 & 429 BEFORE body read */
    {
        tripi_http_router_set_authz(&r, custom_authz_fn, &ac);
        ac.deny_403 = true;
        ac.deny_429 = false;
        const char *req =
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
            "X-Request-ID: authz-403\r\nContent-Length: 50000000\r\n\r\n";
        RawHttpResp resp;
        exchange_raw(&r, req, strlen(req), 0u, &resp, NULL);
        CHECK(resp.status == 403 && strstr(resp.body, "\"forbidden\"") != NULL, "403 pre-body authz");
        char rid[65] = {0};
        CHECK(extract_header_value(resp.headers, "X-Request-ID", rid, sizeof(rid)) &&
              strcmp(rid, "authz-403") == 0, "X-Request-ID echoed on 403");
        raw_resp_free(&resp);

        ac.deny_403 = false;
        ac.deny_429 = true;
        exchange_raw(&r, req, strlen(req), 0u, &resp, NULL);
        CHECK(resp.status == 429 && strstr(resp.headers, "Retry-After: 7") != NULL, "429 with Retry-After");
        raw_resp_free(&resp);
        tripi_http_router_set_authz(&r, NULL, NULL);
    }

    /* 10. Early framing errors (400, 414, 501) echo valid X-Request-ID or generate safe one */
    {
        const char *te_req =
            "POST /api/chat HTTP/1.1\r\nHost: localhost\r\n"
            "X-Request-ID: te-501-id\r\nTransfer-Encoding: chunked\r\n\r\n";
        RawHttpResp resp;
        exchange_raw(&r, te_req, strlen(te_req), 0u, &resp, NULL);
        CHECK(resp.status == 501, "unsupported TE -> 501");
        char rid[65] = {0};
        CHECK(extract_header_value(resp.headers, "X-Request-ID", rid, sizeof(rid)) &&
              strcmp(rid, "te-501-id") == 0, "X-Request-ID echoed on 501");
        raw_resp_free(&resp);

        const char *bad_rid_req =
            "GET /health HTTP/1.1\r\nHost: localhost\r\n"
            "X-Request-ID: unsafe value; DROP TABLE\r\n\r\n";
        exchange_raw(&r, bad_rid_req, strlen(bad_rid_req), 0u, &resp, NULL);
        CHECK(resp.status == 200, "public /health 200 despite unsafe X-Request-ID");
        CHECK(extract_header_value(resp.headers, "X-Request-ID", rid, sizeof(rid)) &&
              tripi_http_request_id_valid(rid, strlen(rid)) &&
              strstr(rid, "DROP") == NULL, "unsafe X-Request-ID replaced with generated safe ID");
        raw_resp_free(&resp);

        /* 400 duplicate Authorization on /api/chat -> Ollama JSON shape + echoed X-Request-ID */
        const char *dup_auth_req =
            "POST /api/chat HTTP/1.1\r\nHost: localhost\r\n"
            "X-Request-ID: dup-auth-400\r\n"
            "Authorization: Bearer a\r\nAuthorization: Bearer b\r\n\r\n";
        exchange_raw(&r, dup_auth_req, strlen(dup_auth_req), 0u, &resp, NULL);
        CHECK(resp.status == 400, "dup auth -> 400");
        TriPiJson *ej = tripi_json_parse(resp.body, resp.body_len);
        CHECK(ej && tripi_json_get(ej, "error") && tripi_json_get(ej, "error")->type == TRIPI_JSON_STRING,
              "400 on /api/chat uses Ollama error shape");
        tripi_json_free(ej);
        CHECK(extract_header_value(resp.headers, "X-Request-ID", rid, sizeof(rid)) &&
              strcmp(rid, "dup-auth-400") == 0, "X-Request-ID echoed on early 400");
        raw_resp_free(&resp);

        /* 414 URI Too Long -> OpenAI error shape + generated safe X-Request-ID */
        char big_uri[700];
        memset(big_uri, 'a', 600);
        big_uri[0] = '/';
        big_uri[600] = '\0';
        char req414[800];
        snprintf(req414, sizeof(req414), "GET %s HTTP/1.1\r\nHost: localhost\r\n\r\n", big_uri);
        exchange_raw(&r, req414, strlen(req414), 0u, &resp, NULL);
        CHECK(resp.status == 414 && strstr(resp.body, "\"uri_too_long\"") != NULL, "414 OpenAI shape");
        CHECK(extract_header_value(resp.headers, "X-Request-ID", rid, sizeof(rid)) &&
              tripi_http_request_id_valid(rid, strlen(rid)), "generated X-Request-ID echoed on early 414");
        raw_resp_free(&resp);
    }

    printf("ok (4) pre-body auth/authz, deterministic precedence, zero body read on early reject, X-Request-ID, sanitized logs\n");
}

/* ============================================================================
 * Group 5: Explicit TriPiHttpConn — Pipelining, Interim 100, headers_sent Guard,
 *          Raw Stream Writers, Partial Writes, Send Failure & Bounded Deadlines
 * ============================================================================ */

typedef struct {
    int  second_resp_rc;
    int  second_json_rc;
    int  second_stream_rc;
    int  second_interim_rc;
    int  trunc_rc;
    int  final_status_seen;
} StreamGuardCtx;

static void stream_guard_handler(TriPiHttpConn *conn, const TriPiHttpReq *req, void *ctx) {
    (void)req;
    StreamGuardCtx *sc = (StreamGuardCtx *)ctx;
    int rc = tripi_http_conn_begin_stream(conn, 200, "OK", "text/event-stream", NULL, NULL, 0u, NULL);
    CHECK(rc == TRIPI_HTTP_SEND_OK, "begin_stream ok");
    CHECK(tripi_http_conn_write_all(conn, "data: chunk1\n\n", 14u) == TRIPI_HTTP_SEND_OK, "raw stream write ok");

    /* Attempt to send second HTTP responses after stream headers committed -> MUST ALL FAIL! */
    sc->second_resp_rc    = tripi_http_conn_send_openai_error(conn, 500, "Internal Server Error", "must not send");
    sc->second_json_rc    = tripi_http_conn_send_json(conn, 503, "Service Unavailable", "{}", 2u);
    sc->second_stream_rc  = tripi_http_conn_begin_stream(conn, 200, "OK", "text/event-stream", NULL, NULL, 0u, NULL);
    sc->second_interim_rc = tripi_http_conn_send_interim(conn, 100, "Continue");
    sc->final_status_seen = conn->final_status;
}

static void ndjson_stream_handler(TriPiHttpConn *conn, const TriPiHttpReq *req, void *ctx) {
    (void)req; (void)ctx;
    char hbuf[2048];
    size_t hlen = 0u;
    CHECK(tripi_http_conn_begin_stream(conn, 200, "OK", "application/x-ndjson", NULL,
                                       hbuf, sizeof(hbuf), &hlen) == TRIPI_HTTP_SEND_OK,
          "begin_stream ndjson buffered");
    CHECK(tripi_http_conn_write_all(conn, hbuf, hlen) == TRIPI_HTTP_SEND_OK, "write ndjson hdr");
    CHECK(tripi_http_conn_write_all(conn, "{\"done\":true}\n", 14u) == TRIPI_HTTP_SEND_OK, "write ndjson line");
    /* Double-response guard must also hold on buffered begin_stream! */
    CHECK(tripi_http_conn_send_ollama_error(conn, 500, "Internal Server Error", "no") == TRIPI_HTTP_SEND_ERR_ALREADY_SENT,
          "ndjson second response blocked");
}

static void trunc_handler(TriPiHttpConn *conn, const TriPiHttpReq *req, void *ctx) {
    (void)req;
    StreamGuardCtx *sc = (StreamGuardCtx *)ctx;
    char huge_hdr[2500];
    memcpy(huge_hdr, "X-Huge: ", 8u);
    memset(huge_hdr + 8u, 'A', 2400u);
    memcpy(huge_hdr + 2408u, "\r\n", 3u);
    sc->trunc_rc = tripi_http_conn_send_json_ex(conn, 200, "OK", huge_hdr, "{}", 2u);
}

static void large_body_handler(TriPiHttpConn *conn, const TriPiHttpReq *req, void *ctx) {
    (void)req; (void)ctx;
    size_t sz = 256u * 1024u;
    char *big = (char *)malloc(sz);
    CHECK(big != NULL, "oom big");
    memset(big, 'X', sz);
    (void)tripi_http_conn_send_text(conn, 200, "OK", "text/plain", big, sz);
    free(big);
}

typedef struct {
    const TriPiHttpRouter *router;
    int                    fd;
    size_t                 unread_after_first;
    uint64_t               handled_after_second;
    int                    rc1;
    int                    rc2;
} PipelineArg;

static void *pipeline_server_fn(void *arg) {
    PipelineArg *pa = (PipelineArg *)arg;
    TriPiHttpConn conn;
    CHECK(tripi_http_conn_init(&conn, &pa->router->tp, &pa->router->limits, pa->fd) == 0, "conn_init");
    pa->rc1 = tripi_http_conn_dispatch_one(pa->router, &conn);
    pa->unread_after_first = tripi_http_conn_unread_bytes(&conn);
    pa->rc2 = tripi_http_conn_dispatch_one(pa->router, &conn);
    pa->handled_after_second = conn.requests_handled;
    tripi_http_conn_destroy(&conn);
    close(pa->fd);
    return NULL;
}

static void test_conn_streams_guard_writes_and_deadlines(void) {
    StreamGuardCtx sc;
    memset(&sc, 0, sizeof(sc));
    AuthTestCtx ac;
    memset(&ac, 0, sizeof(ac));

    TriPiHttpTransport tp = { NULL, -1, 65536u, NULL };
    TriPiHttpRouter r;
    tripi_http_router_init(&r, &tp);
    CHECK(tripi_http_router_add_conn(&r, "GET",  "/stream", false, 0, stream_guard_handler, &sc) == 0, "reg /stream");
    CHECK(tripi_http_router_add_conn(&r, "GET",  "/ndjson", false, 0, ndjson_stream_handler, NULL) == 0, "reg /ndjson");
    CHECK(tripi_http_router_add_conn(&r, "GET",  "/trunc",  false, 0, trunc_handler, &sc) == 0, "reg /trunc");
    CHECK(tripi_http_router_add_conn(&r, "GET",  "/large",  false, 0, large_body_handler, NULL) == 0, "reg /large");
    CHECK(tripi_http_router_add_conn(&r, "POST", "/echo",   false, 0, auth_echo_handler, &ac) == 0, "reg /echo");
    CHECK(tripi_http_router_add_conn(&r, "GET",  "/health", false, TRIPI_HTTP_ROUTE_PUBLIC, dummy_conn_handler, NULL) == 0, "reg /health");

    /* 1. headers_sent guard + raw stream writer + X-Request-ID on SSE */
    {
        const char *req = "GET /stream HTTP/1.1\r\nHost: localhost\r\nX-Request-ID: sse-req-77\r\n\r\n";
        RawHttpResp resp;
        SingleDispatchCtx dctx;
        exchange_raw(&r, req, strlen(req), 0u, &resp, &dctx);
        CHECK(resp.status == 200 && dctx.final_status == 200 && !dctx.write_error, "stream 200 ok");
        CHECK(sc.second_resp_rc == TRIPI_HTTP_SEND_ERR_ALREADY_SENT, "second openai_error blocked");
        CHECK(sc.second_json_rc == TRIPI_HTTP_SEND_ERR_ALREADY_SENT, "second json blocked");
        CHECK(sc.second_stream_rc == TRIPI_HTTP_SEND_ERR_ALREADY_SENT, "second begin_stream blocked");
        CHECK(sc.second_interim_rc == TRIPI_HTTP_SEND_ERR_ALREADY_SENT, "interim after headers_sent blocked");
        CHECK(sc.final_status_seen == 200, "final_status not overwritten");
        CHECK(strcmp(resp.body, "data: chunk1\n\n") == 0, "wire has ONLY stream payload, no second HTTP response");
        CHECK(strstr(resp.raw + 10, "HTTP/1.1 ") == NULL, "no second HTTP status line on wire");
        char rid[65] = {0};
        CHECK(extract_header_value(resp.headers, "X-Request-ID", rid, sizeof(rid)) &&
              strcmp(rid, "sse-req-77") == 0, "X-Request-ID echoed on SSE stream");
        raw_resp_free(&resp);
    }

    /* 1b. Buffered NDJSON stream header commit + X-Request-ID + headers_sent guard */
    {
        const char *req = "GET /ndjson HTTP/1.1\r\nHost: localhost\r\nX-Request-ID: ndjson-req-88\r\n\r\n";
        RawHttpResp resp;
        SingleDispatchCtx dctx;
        exchange_raw(&r, req, strlen(req), 0u, &resp, &dctx);
        CHECK(resp.status == 200 && dctx.final_status == 200 && !dctx.write_error, "ndjson 200 ok");
        CHECK(strstr(resp.headers, "Content-Type: application/x-ndjson") != NULL, "ndjson content-type");
        CHECK(strcmp(resp.body, "{\"done\":true}\n") == 0, "ndjson body exact");
        char rid[65] = {0};
        CHECK(extract_header_value(resp.headers, "X-Request-ID", rid, sizeof(rid)) &&
              strcmp(rid, "ndjson-req-88") == 0, "X-Request-ID echoed on NDJSON stream");
        raw_resp_free(&resp);
    }

    /* 2. Header truncation error propagation (zero broken bytes on wire!) */
    {
        const char *req = "GET /trunc HTTP/1.1\r\nHost: localhost\r\n\r\n";
        RawHttpResp resp;
        SingleDispatchCtx dctx;
        exchange_raw(&r, req, strlen(req), 0u, &resp, &dctx);
        CHECK(sc.trunc_rc == TRIPI_HTTP_SEND_ERR_TRUNCATED, "truncation returns SEND_ERR_TRUNCATED");
        CHECK(dctx.write_error && dctx.dispatch_rc == -1, "write_error propagated");
        CHECK(resp.raw_len == 0u, "no truncated header emitted on wire");
        raw_resp_free(&resp);
    }

    /* 3. Partial write completion across small socket buffers */
    {
        int sv[2];
        CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0, "socketpair");
        int small_buf = 4096;
        (void)setsockopt(sv[0], SOL_SOCKET, SO_RCVBUF, &small_buf, sizeof(small_buf));
        (void)setsockopt(sv[1], SOL_SOCKET, SO_SNDBUF, &small_buf, sizeof(small_buf));
        SingleDispatchCtx dctx;
        memset(&dctx, 0, sizeof(dctx));
        dctx.router = &r;
        dctx.fd     = sv[1];
        pthread_t th;
        CHECK(pthread_create(&th, NULL, single_dispatch_thread, &dctx) == 0, "pthread");
        const char *req = "GET /large HTTP/1.1\r\nHost: localhost\r\n\r\n";
        CHECK(send(sv[0], req, strlen(req), MSG_NOSIGNAL) == (ssize_t)strlen(req), "send /large");
        RawHttpResp resp;
        read_all_resp(sv[0], &resp);
        close(sv[0]);
        pthread_join(th, NULL);
        CHECK(resp.status == 200 && resp.body_len == 256u * 1024u && !dctx.write_error && dctx.dispatch_rc == 0,
              "256 KiB partial writes delivered cleanly");
        raw_resp_free(&resp);
    }

    /* 4. Transport write failure on peer close mid-send: final_status tracked separately from write_error */
    {
        int sv[2];
        CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0, "socketpair");
        int small_buf = 4096;
        (void)setsockopt(sv[0], SOL_SOCKET, SO_RCVBUF, &small_buf, sizeof(small_buf));
        (void)setsockopt(sv[1], SOL_SOCKET, SO_SNDBUF, &small_buf, sizeof(small_buf));
        SingleDispatchCtx dctx;
        memset(&dctx, 0, sizeof(dctx));
        dctx.router = &r;
        dctx.fd     = sv[1];
        pthread_t th;
        CHECK(pthread_create(&th, NULL, single_dispatch_thread, &dctx) == 0, "pthread");
        const char *req = "GET /large HTTP/1.1\r\nHost: localhost\r\n\r\n";
        CHECK(send(sv[0], req, strlen(req), MSG_NOSIGNAL) == (ssize_t)strlen(req), "send /large");
        /* Read just 64 bytes and abruptly close so server's remaining write fails with EPIPE/ECONNRESET */
        char peek[64];
        ssize_t got = recv(sv[0], peek, sizeof(peek), 0);
        (void)got;
        close(sv[0]);
        pthread_join(th, NULL);
        CHECK(dctx.final_status == 200 && dctx.write_error && dctx.dispatch_rc == -1 &&
              dctx.close_reason == TRIPI_HTTP_CLOSE_WRITE_ERROR,
              "write failure tracked separately from final_status=200");
    }

    /* 5. Pipelined unread bytes preserved on explicit TriPiHttpConn across two dispatches */
    {
        int sv[2];
        CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0, "socketpair");
        PipelineArg pa;
        memset(&pa, 0, sizeof(pa));
        pa.router = &r;
        pa.fd     = sv[1];
        pthread_t th;
        CHECK(pthread_create(&th, NULL, pipeline_server_fn, &pa) == 0, "pthread");
        const char *two =
            "POST /echo HTTP/1.1\r\nHost: localhost\r\nContent-Length: 5\r\n\r\nFIRST"
            "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n";
        CHECK(send(sv[0], two, strlen(two), MSG_NOSIGNAL) == (ssize_t)strlen(two), "send pipelined");
        RawHttpResp resp;
        read_all_resp(sv[0], &resp);
        close(sv[0]);
        pthread_join(th, NULL);
        CHECK(pa.rc1 == 0 && pa.rc2 == 0, "both pipelined dispatches succeeded");
        CHECK(pa.unread_after_first > 0u, "unread pipelined bytes preserved after req1");
        CHECK(pa.handled_after_second == 2u, "requests_handled == 2");
        CHECK(strstr(resp.raw, "FIRST") != NULL && strstr(resp.raw, "{\"ok\":true}") != NULL,
              "both pipelined responses written");
        raw_resp_free(&resp);
    }

    /* 6. Interim 100 Continue tracked separately from final 200 status */
    {
        int sv[2];
        CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0, "socketpair");
        SingleDispatchCtx dctx;
        memset(&dctx, 0, sizeof(dctx));
        dctx.router = &r;
        dctx.fd     = sv[1];
        pthread_t th;
        CHECK(pthread_create(&th, NULL, single_dispatch_thread, &dctx) == 0, "pthread");
        const char *hdr =
            "POST /echo HTTP/1.1\r\nHost: localhost\r\n"
            "Expect: 100-continue\r\nContent-Length: 5\r\n\r\n";
        CHECK(send(sv[0], hdr, strlen(hdr), MSG_NOSIGNAL) == (ssize_t)strlen(hdr), "send expect hdr");
        char interim_buf[64] = {0};
        ssize_t n = recv(sv[0], interim_buf, sizeof(interim_buf) - 1u, 0);
        CHECK(n > 0 && strstr(interim_buf, "HTTP/1.1 100 Continue\r\n\r\n") != NULL, "received 100 Continue");
        CHECK(send(sv[0], "WORLD", 5, MSG_NOSIGNAL) == 5, "send body after 100");
        RawHttpResp resp;
        read_all_resp(sv[0], &resp);
        close(sv[0]);
        pthread_join(th, NULL);
        CHECK(resp.status == 200 && strcmp(resp.body, "WORLD") == 0, "final 200 body exact");
        CHECK(dctx.interim_status == 100 && dctx.final_status == 200 && !dctx.write_error,
              "interim_status=100 tracked separately from final_status=200");
        raw_resp_free(&resp);
    }

    /* 7. Bounded deadlines: idle, header, body, and stop_efd wakeup */
    {
        TriPiHttpLimits tight;
        tripi_http_limits_default(&tight);
        tight.idle_timeout_ms   = 80;
        tight.header_timeout_ms = 80;
        tight.body_timeout_ms   = 80;
        tight.write_timeout_ms  = 200;
        tripi_http_router_set_limits(&r, &tight);

        /* 7a. Idle timeout */
        {
            int sv[2];
            CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0, "socketpair");
            SingleDispatchCtx dctx;
            memset(&dctx, 0, sizeof(dctx));
            dctx.router = &r;
            dctx.fd     = sv[1];
            pthread_t th;
            CHECK(pthread_create(&th, NULL, single_dispatch_thread, &dctx) == 0, "pthread");
            pthread_join(th, NULL);
            close(sv[0]);
            CHECK(dctx.dispatch_rc == -1 && dctx.close_reason == TRIPI_HTTP_CLOSE_IDLE_TIMEOUT,
                  "idle timeout enforced");
        }
        /* 7b. Header timeout -> 408 */
        {
            const char *partial_hdr = "GET /health HTTP/1.1\r\nHost: loc";
            RawHttpResp resp;
            SingleDispatchCtx dctx;
            exchange_raw(&r, partial_hdr, strlen(partial_hdr), 0u, &resp, &dctx);
            CHECK(resp.status == 408 && dctx.close_reason == TRIPI_HTTP_CLOSE_HEADER_TIMEOUT,
                  "header timeout returns 408");
            char rid[65] = {0};
            CHECK(extract_header_value(resp.headers, "X-Request-ID", rid, sizeof(rid)) &&
                  tripi_http_request_id_valid(rid, strlen(rid)), "408 includes X-Request-ID");
            raw_resp_free(&resp);
        }
        /* 7c. Body timeout -> 408 */
        {
            const char *partial_body = "POST /echo HTTP/1.1\r\nHost: localhost\r\nContent-Length: 50\r\n\r\nabc";
            RawHttpResp resp;
            SingleDispatchCtx dctx;
            exchange_raw(&r, partial_body, strlen(partial_body), 0u, &resp, &dctx);
            CHECK(resp.status == 408 && dctx.close_reason == TRIPI_HTTP_CLOSE_BODY_TIMEOUT,
                  "body timeout returns 408");
            raw_resp_free(&resp);
        }
        /* 7d. Shutdown eventfd immediate wake */
        {
            int efd = eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
            CHECK(efd >= 0, "eventfd");
            TriPiHttpTransport stp = { NULL, efd, 4096u, NULL };
            TriPiHttpRouter sr;
            tripi_http_router_init(&sr, &stp);
            TriPiHttpLimits long_lim;
            tripi_http_limits_default(&long_lim);
            long_lim.idle_timeout_ms = 5000;
            tripi_http_router_set_limits(&sr, &long_lim);

            int sv[2];
            CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0, "socketpair");
            SingleDispatchCtx dctx;
            memset(&dctx, 0, sizeof(dctx));
            dctx.router = &sr;
            dctx.fd     = sv[1];
            pthread_t th;
            double t0 = tripi_mono_sec();
            CHECK(pthread_create(&th, NULL, single_dispatch_thread, &dctx) == 0, "pthread");
            uint64_t one = 1;
            CHECK(write(efd, &one, sizeof(one)) == sizeof(one), "signal stop_efd");
            pthread_join(th, NULL);
            double dt = tripi_mono_sec() - t0;
            close(sv[0]);
            close(efd);
            CHECK(dt < 1.0 && dctx.close_reason == TRIPI_HTTP_CLOSE_SHUTDOWN, "stop_efd wakes immediately");
        }
    }

    printf("ok (5) TriPiHttpConn (headers_sent guard, raw stream, truncation, partial/failed writes, pipelining, 100 Continue, deadlines)\n");
}

/* ============================================================================
 * Group 6: Exactly-Once Per-Request Cleanup Hooks Across ALL Failure Paths
 * ============================================================================ */

typedef struct {
    int calls[4];
    int order[8];
    int n_order;
    bool authz_deny;
} CleanupTracker;

typedef struct {
    CleanupTracker *tr;
    int             id;
} HookArg;

static void record_cleanup(void *ctx) {
    HookArg *ha = (HookArg *)ctx;
    ha->tr->calls[ha->id]++;
    if (ha->tr->n_order < 8) ha->tr->order[ha->tr->n_order++] = ha->id;
}

static HookArg g_hook_args[4];

static void cleanup_authz_fn(TriPiHttpConn *conn, const TriPiHttpReq *req,
                             const TriPiHttpRoute *rt, TriPiHttpAuthzDecision *dec, void *ctx) {
    (void)req; (void)rt;
    CleanupTracker *tr = (CleanupTracker *)ctx;
    g_hook_args[0] = (HookArg){ tr, 0 };
    g_hook_args[1] = (HookArg){ tr, 1 };
    CHECK(tripi_http_conn_add_cleanup(conn, record_cleanup, &g_hook_args[0]) == 0, "add hook 0");
    CHECK(tripi_http_conn_add_cleanup(conn, record_cleanup, &g_hook_args[1]) == 0, "add hook 1");
    if (tr->authz_deny) {
        dec->action  = TRIPI_HTTP_AUTHZ_DENY;
        dec->status  = 403;
        dec->message = "denied with cleanup";
    } else {
        dec->action = TRIPI_HTTP_AUTHZ_ALLOW;
    }
}

static void cleanup_route_handler(TriPiHttpConn *conn, const TriPiHttpReq *req, void *ctx) {
    (void)req;
    CleanupTracker *tr = (CleanupTracker *)ctx;
    g_hook_args[2] = (HookArg){ tr, 2 };
    CHECK(tripi_http_conn_add_cleanup(conn, record_cleanup, &g_hook_args[2]) == 0, "add hook 2");
    (void)tripi_http_conn_send_json(conn, 200, "OK", "{\"ok\":true}", 11u);
}

static void test_cleanup_hooks_exactly_once(void) {
    CleanupTracker tr;
    TriPiHttpTransport tp = { NULL, -1, 4096u, NULL };
    TriPiHttpRouter r;
    tripi_http_router_init(&r, &tp);
    tripi_http_router_set_authz(&r, cleanup_authz_fn, &tr);
    CHECK(tripi_http_router_add_conn(&r, "POST", "/work", false, 0, cleanup_route_handler, &tr) == 0, "reg /work");

    /* 1. Normal 200 success -> hooks 2, 1, 0 run in LIFO order, each EXACTLY ONCE */
    memset(&tr, 0, sizeof(tr));
    {
        const char *req = "POST /work HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\n\r\n{}";
        RawHttpResp resp;
        exchange_raw(&r, req, strlen(req), 0u, &resp, NULL);
        CHECK(resp.status == 200, "200 ok");
        CHECK(tr.calls[0] == 1 && tr.calls[1] == 1 && tr.calls[2] == 1, "all 3 hooks ran exactly once");
        CHECK(tr.n_order == 3 && tr.order[0] == 2 && tr.order[1] == 1 && tr.order[2] == 0, "strict LIFO order");
        raw_resp_free(&resp);
    }

    /* 2. Early auth rejection -> authz hooks 1, 0 run exactly once */
    memset(&tr, 0, sizeof(tr));
    tr.authz_deny = true;
    {
        const char *req = "POST /work HTTP/1.1\r\nHost: localhost\r\nContent-Length: 99999\r\n\r\n";
        RawHttpResp resp;
        exchange_raw(&r, req, strlen(req), 0u, &resp, NULL);
        CHECK(resp.status == 403, "403 deny");
        CHECK(tr.calls[0] == 1 && tr.calls[1] == 1 && tr.calls[2] == 0, "authz hooks ran once on 403");
        CHECK(tr.n_order == 2 && tr.order[0] == 1 && tr.order[1] == 0, "LIFO on 403");
        raw_resp_free(&resp);
    }

    /* 3. Truncated body EOF after authz -> authz hooks run exactly once */
    memset(&tr, 0, sizeof(tr));
    {
        int sv[2];
        CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0, "socketpair");
        SingleDispatchCtx dctx;
        memset(&dctx, 0, sizeof(dctx));
        dctx.router = &r;
        dctx.fd     = sv[1];
        pthread_t th;
        CHECK(pthread_create(&th, NULL, single_dispatch_thread, &dctx) == 0, "pthread");
        const char *trunc = "POST /work HTTP/1.1\r\nHost: localhost\r\nContent-Length: 100\r\n\r\npart";
        CHECK(send(sv[0], trunc, strlen(trunc), MSG_NOSIGNAL) == (ssize_t)strlen(trunc), "send trunc");
        shutdown(sv[0], SHUT_WR);
        RawHttpResp resp;
        read_all_resp(sv[0], &resp);
        close(sv[0]);
        pthread_join(th, NULL);
        CHECK(dctx.close_reason == TRIPI_HTTP_CLOSE_EOF_INCOMPLETE, "incomplete body close reason");
        CHECK(tr.calls[0] == 1 && tr.calls[1] == 1 && tr.calls[2] == 0, "hooks ran exactly once on EOF");
        raw_resp_free(&resp);
    }

    /* 4. Explicit repeated run_cleanups + destroy + hook table overflow */
    memset(&tr, 0, sizeof(tr));
    {
        int sv[2];
        CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0, "socketpair");
        TriPiHttpConn conn;
        CHECK(tripi_http_conn_init(&conn, &tp, NULL, sv[1]) == 0, "conn_init");
        g_hook_args[0] = (HookArg){ &tr, 0 };
        for (int i = 0; i < TRIPI_HTTP_MAX_CLEANUP_HOOKS; i++) {
            CHECK(tripi_http_conn_add_cleanup(&conn, record_cleanup, &g_hook_args[0]) == 0, "fill hooks");
        }
        CHECK(tripi_http_conn_add_cleanup(&conn, record_cleanup, &g_hook_args[0]) != 0, "hook overflow rejected");
        tripi_http_conn_run_cleanups(&conn);
        tripi_http_conn_run_cleanups(&conn);
        tripi_http_conn_destroy(&conn);
        CHECK(tr.calls[0] == TRIPI_HTTP_MAX_CLEANUP_HOOKS, "each registered hook ran exactly once across repeated cleanups+destroy");
        close(sv[0]);
        close(sv[1]);
    }

    printf("ok (6) exactly-once LIFO cleanup hooks (success, 403 deny, EOF disconnect, repeated cleanup, overflow)\n");
}

int main(void) {
    signal(SIGPIPE, SIG_IGN);
    test_pure_validators_and_logs();
    test_incremental_parser_and_malformed();
    test_route_registration_checks();
    test_prebody_auth_request_id_and_logs();
    test_conn_streams_guard_writes_and_deadlines();
    test_cleanup_hooks_exactly_once();
    printf("ALL PASS (test_http_framing_unit: 6 groups)\n");
    return 0;
}
