/*
 * test_http_framing_unit.c - Host-native ASan+UBSan+LSan & TSan unit & socketpair test suite
 *                            for Wave 2 Task H1 + Wave 5 Task H5 (strict HTTP/1.0 & HTTP/1.1
 *                            framing, incremental chunked bodies & trailers, 100-Continue
 *                            gating, opt-in persistent keep-alive connections, per-request
 *                            state/credential isolation, buffered pipelining, thread-safe
 *                            capacity-pressure idle eviction, bounded deadlines, headers_sent
 *                            guard, exactly-once cleanup hooks, and sanitized logs).
 */
#define _GNU_SOURCE

#include <dirent.h>
#include <errno.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <stdatomic.h>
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

    /* Strict H5 --http-keep-alive-ms and --http-max-requests validators & defaults */
    {
        uint32_t ka_ms = 999u, max_req = 0u;
        CHECK(tripi_http_parse_keep_alive_ms("0", &ka_ms) == 0 && ka_ms == 0u, "keep-alive-ms 0");
        CHECK(tripi_http_parse_keep_alive_ms("15000", &ka_ms) == 0 && ka_ms == 15000u, "keep-alive-ms 15000");
        CHECK(tripi_http_parse_keep_alive_ms("300000", &ka_ms) == 0 && ka_ms == 300000u, "keep-alive-ms max");
        CHECK(tripi_http_parse_keep_alive_ms(NULL, &ka_ms) != 0, "keep-alive-ms NULL");
        CHECK(tripi_http_parse_keep_alive_ms("", &ka_ms) != 0, "keep-alive-ms empty");
        CHECK(tripi_http_parse_keep_alive_ms("-1", &ka_ms) != 0, "keep-alive-ms neg");
        CHECK(tripi_http_parse_keep_alive_ms("300001", &ka_ms) != 0, "keep-alive-ms over max");
        CHECK(tripi_http_parse_keep_alive_ms("100ms", &ka_ms) != 0, "keep-alive-ms junk");
        CHECK(tripi_http_parse_keep_alive_ms(" 100", &ka_ms) != 0, "keep-alive-ms space");

        CHECK(tripi_http_parse_max_requests("1", &max_req) == 0 && max_req == 1u, "max-requests 1");
        CHECK(tripi_http_parse_max_requests("1000", &max_req) == 0 && max_req == 1000u, "max-requests 1000");
        CHECK(tripi_http_parse_max_requests("100000", &max_req) == 0 && max_req == 100000u, "max-requests max");
        CHECK(tripi_http_parse_max_requests(NULL, &max_req) != 0, "max-requests NULL");
        CHECK(tripi_http_parse_max_requests("0", &max_req) != 0, "max-requests 0 rejected");
        CHECK(tripi_http_parse_max_requests("-5", &max_req) != 0, "max-requests neg rejected");
        CHECK(tripi_http_parse_max_requests("100001", &max_req) != 0, "max-requests over max");

        TriPiHttpServerConfig scfg;
        tripi_http_server_config_default(&scfg);
        CHECK(scfg.keep_alive_ms == 0u, "keep-alive OFF by default");
        CHECK(scfg.max_requests_per_conn == 1000u, "default max_requests_per_conn == 1000");
        CHECK(scfg.keep_alive_high_water < scfg.max_conns, "high-water strictly below max_conns");
        scfg.max_conns = 10u;
        scfg.keep_alive_high_water = 99u;
        tripi_http_server_config_sanitize(&scfg);
        CHECK(scfg.keep_alive_high_water == 9u, "sanitize clamps high-water strictly below max_conns");
    }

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
        { "te_unknown_gzip_501",   "POST /x HTTP/1.1\r\nHost: a\r\nTransfer-Encoding: gzip\r\n\r\n", 0, TRIPI_HTTP_ERR_UNSUPPORTED_TE, 501 },
        { "te_unknown_gzip_ch_501","POST /x HTTP/1.1\r\nHost: a\r\nTransfer-Encoding: gzip, chunked\r\n\r\n", 0, TRIPI_HTTP_ERR_UNSUPPORTED_TE, 501 },
        { "te_chunked_not_final",  "POST /x HTTP/1.1\r\nHost: a\r\nTransfer-Encoding: chunked, gzip\r\n\r\n", 0, TRIPI_HTTP_ERR_AMBIGUOUS_FRAMING, 400 },
        { "te_chunked_dup_same",   "POST /x HTTP/1.1\r\nHost: a\r\nTransfer-Encoding: chunked, chunked\r\n\r\n", 0, TRIPI_HTTP_ERR_AMBIGUOUS_FRAMING, 400 },
        { "te_chunked_dup_two",    "POST /x HTTP/1.1\r\nHost: a\r\nTransfer-Encoding: chunked\r\nTransfer-Encoding: chunked\r\n\r\n", 0, TRIPI_HTTP_ERR_AMBIGUOUS_FRAMING, 400 },
        { "te_chunked_then_def",   "POST /x HTTP/1.1\r\nHost: a\r\nTransfer-Encoding: chunked\r\nTransfer-Encoding: deflate\r\n\r\n", 0, TRIPI_HTTP_ERR_AMBIGUOUS_FRAMING, 400 },
        { "te_chunked_with_param", "POST /x HTTP/1.1\r\nHost: a\r\nTransfer-Encoding: chunked;q=1\r\n\r\n", 0, TRIPI_HTTP_ERR_AMBIGUOUS_FRAMING, 400 },
        { "te_trailing_comma",     "POST /x HTTP/1.1\r\nHost: a\r\nTransfer-Encoding: chunked,\r\n\r\n", 0, TRIPI_HTTP_ERR_AMBIGUOUS_FRAMING, 400 },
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

    /* 8. OPTIONS preflight (fail-closed cross-origin 403, same-origin 204 no '*', invalid method 405) */
    {
        const char *opt_cross =
            "OPTIONS /v1/chat/completions HTTP/1.1\r\n"
            "Host: localhost\r\n"
            "Origin: https://example.com\r\n"
            "Access-Control-Request-Method: POST\r\n"
            "Access-Control-Request-Headers: Authorization, Content-Type\r\n"
            "X-Request-ID: opt-403-id\r\n\r\n";
        RawHttpResp resp;
        exchange_raw(&r, opt_cross, strlen(opt_cross), 0u, &resp, NULL);
        CHECK(resp.status == 403, "unconfigured cross-origin OPTIONS with api_key -> 403");
        CHECK(strstr(resp.headers, "Access-Control-Allow-Origin:") == NULL,
              "OPTIONS 403 never emits Access-Control-Allow-Origin");
        char rid[65] = {0};
        CHECK(extract_header_value(resp.headers, "X-Request-ID", rid, sizeof(rid)) &&
              strcmp(rid, "opt-403-id") == 0, "X-Request-ID echoed on OPTIONS 403");
        raw_resp_free(&resp);

        const char *opt_ok =
            "OPTIONS /v1/chat/completions HTTP/1.1\r\n"
            "Host: localhost\r\n"
            "Access-Control-Request-Method: POST\r\n"
            "Access-Control-Request-Headers: Authorization, Content-Type\r\n"
            "X-Request-ID: opt-204-id\r\n\r\n";
        exchange_raw(&r, opt_ok, strlen(opt_ok), 0u, &resp, NULL);
        CHECK(resp.status == 204 && resp.body_len == 0, "OPTIONS 204 no body");
        CHECK(strstr(resp.headers, "Content-Length:") == NULL, "204 omits Content-Length");
        CHECK(strstr(resp.headers, "Access-Control-Allow-Origin:") == NULL,
              "standalone OPTIONS 204 never emits wildcard ACAO");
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
            "X-Request-ID: te-501-id\r\nTransfer-Encoding: gzip\r\n\r\n";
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

/* ============================================================================
 * Helpers for Persistent-Socket Framed Response Reading & Open-FD Counting (H5)
 * ============================================================================ */

static int count_open_fds(void) {
    DIR *d = opendir("/proc/self/fd");
    if (!d) return -1;
    int count = 0;
    struct dirent *de;
    while ((de = readdir(d)) != NULL) {
        if (de->d_name[0] == '.') continue;
        count++;
    }
    closedir(d);
    return count;
}

static bool send_exact(int fd, const void *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t sent = 0u;
    while (sent < len) {
        ssize_t n = send(fd, p + sent, len - sent, MSG_NOSIGNAL);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        sent += (size_t)n;
    }
    return true;
}

/* Read exactly one HTTP/1.1 Content-Length (or 204) response from a persistent socket
 * without over-reading into the next pipelined response. */
static bool read_one_framed_resp(int fd, int timeout_ms, RawHttpResp *out) {
    memset(out, 0, sizeof(*out));
    char hdr[8192];
    size_t hlen = 0u;
    double dl = tripi_mono_sec() + (double)timeout_ms * 1e-3;

    while (hlen + 1u < sizeof(hdr)) {
        double rem = dl - tripi_mono_sec();
        if (rem <= 0.0) return false;
        struct pollfd pfd = { .fd = fd, .events = POLLIN, .revents = 0 };
        int pr = poll(&pfd, 1u, (int)(rem * 1000.0) + 1);
        if (pr < 0 && errno == EINTR) continue;
        if (pr <= 0) return false;
        ssize_t n = recv(fd, hdr + hlen, 1u, 0);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        hlen += (size_t)n;
        hdr[hlen] = '\0';
        if (hlen >= 4u && memcmp(hdr + hlen - 4u, "\r\n\r\n", 4u) == 0) break;
    }
    if (hlen < 4u || memcmp(hdr + hlen - 4u, "\r\n\r\n", 4u) != 0) return false;

    out->headers = (char *)malloc(hlen - 3u);
    CHECK(out->headers != NULL, "oom framed headers");
    memcpy(out->headers, hdr, hlen - 4u);
    out->headers[hlen - 4u] = '\0';
    if (sscanf(out->headers, "HTTP/1.%*d %d", &out->status) != 1) {
        raw_resp_free(out);
        return false;
    }

    size_t cl = 0u;
    char cl_str[32] = {0};
    if (extract_header_value(out->headers, "Content-Length", cl_str, sizeof(cl_str))) {
        cl = (size_t)strtoull(cl_str, NULL, 10);
    }

    out->body = (char *)malloc(cl + 1u);
    CHECK(out->body != NULL, "oom framed body");
    size_t got = 0u;
    while (got < cl) {
        double rem = dl - tripi_mono_sec();
        if (rem <= 0.0) { raw_resp_free(out); return false; }
        struct pollfd pfd = { .fd = fd, .events = POLLIN, .revents = 0 };
        int pr = poll(&pfd, 1u, (int)(rem * 1000.0) + 1);
        if (pr < 0 && errno == EINTR) continue;
        if (pr <= 0) { raw_resp_free(out); return false; }
        ssize_t n = recv(fd, out->body + got, cl - got, 0);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) { raw_resp_free(out); return false; }
        got += (size_t)n;
    }
    out->body[cl] = '\0';
    out->body_len = cl;
    return true;
}

/* ============================================================================
 * Group 7: Incremental Chunked Request Bodies, Trailers & 100-Continue Gating
 * ============================================================================ */

static void test_chunked_bodies_and_100_continue(void) {
    /* 1. Pure parser: fragmented multi-chunk with extensions, mixed hex case, leading zeros & benign trailers */
    {
        const char *chunked_req =
            "POST /v1/chat/completions HTTP/1.1\r\n"
            "Host: localhost:8080\r\n"
            "Authorization: Bearer orig-secret\r\n"
            "X-Tenant-Id: tenant-orig\r\n"
            "X-Request-ID: rid-chunk-01\r\n"
            "Transfer-Encoding: CHUNKED\r\n"
            "\r\n"
            "005;ext1=abc;flag\r\n"
            "Hello\r\n"
            "a ; q=\"quoted \\\"val\\\" \\\\\" ; k=v\r\n"
            ", Chunked!\r\n"
            "0000;last=yes\r\n"
            "X-Checksum: sha256=deadbeef\r\n"
            "Server-Timing: prep;dur=1.2\r\n"
            "\r\n";
        const size_t splits[] = { 1u, 2u, 3u, 5u, 11u, strlen(chunked_req) };
        for (size_t s = 0; s < sizeof(splits) / sizeof(splits[0]); s++) {
            TriPiHttpParser p;
            size_t cons = 0u;
            TriPiHttpParseResult r = parse_with_chunk_size(
                (const uint8_t *)chunked_req, strlen(chunked_req), splits[s], 65536u, 4096u, &p, &cons);
            CHECK(r == TRIPI_HTTP_PARSE_COMPLETE, "valid chunked body parsed");
            CHECK(cons == strlen(chunked_req), "chunked exact consumed");
            CHECK(p.req.transfer_encoding_chunked, "transfer_encoding_chunked set");
            CHECK(p.req.trailer_count == 2u, "2 benign trailers counted");
            CHECK(p.req.body_len == 15u && memcmp(p.req.body, "Hello, Chunked!", 15u) == 0,
                  "decoded chunked body exact");
            CHECK(strcmp(p.req.auth, "Bearer orig-secret") == 0, "trailers did not alter auth");
            CHECK(strcmp(p.req.tenant_hdr, "tenant-orig") == 0, "trailers did not alter tenant");
            CHECK(strcmp(p.req.request_id, "rid-chunk-01") == 0, "trailers did not alter request_id");
            tripi_http_parser_free(&p);
        }
    }

    /* 2. Empty chunked body (0\r\n\r\n) and binary chunk data with NUL/CRLF bytes */
    {
        const char *empty_ch =
            "POST /echo HTTP/1.1\r\nHost: a\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n";
        TriPiHttpParser p;
        size_t cons = 0u;
        TriPiHttpParseResult r = parse_with_chunk_size(
            (const uint8_t *)empty_ch, strlen(empty_ch), 1u, 65536u, 1024u, &p, &cons);
        CHECK(r == TRIPI_HTTP_PARSE_COMPLETE && cons == strlen(empty_ch), "empty chunked complete");
        CHECK(p.req.body_len == 0u && p.req.body == NULL, "empty chunked body is NULL/0");
        tripi_http_parser_free(&p);

        const uint8_t bin_ch[] =
            "POST /bin HTTP/1.1\r\nHost: a\r\nTransfer-Encoding: chunked\r\n\r\n"
            "6\r\nA\x00\r\n\nB\r\n0\r\n\r\n";
        size_t blen = sizeof(bin_ch) - 1u;
        r = parse_with_chunk_size(bin_ch, blen, 1u, 65536u, 1024u, &p, &cons);
        CHECK(r == TRIPI_HTTP_PARSE_COMPLETE && cons == blen, "binary chunked complete");
        CHECK(p.req.body_len == 6u && memcmp(p.req.body, "A\x00\r\n\nB", 6u) == 0,
              "binary NUL/CRLF preserved inside chunk-data");
        tripi_http_parser_free(&p);
    }

    /* 3. Forbidden security/framing trailers MUST ALL be rejected with 400 (never mutate req!) */
    {
        const char *forbidden_trailers[] = {
            "Authorization: Bearer forged",
            "x-api-key: forged-key",
            "Host: evil.example",
            "Content-Length: 999",
            "Transfer-Encoding: chunked",
            "X-TriPi-Tenant: admin-tenant",
            "X-Tenant-Id: admin-tenant",
            "Connection: keep-alive",
            "X-Request-ID: forged-rid",
            "Trailer: X-Foo",
        };
        for (size_t i = 0; i < sizeof(forbidden_trailers) / sizeof(forbidden_trailers[0]); i++) {
            char raw[512];
            snprintf(raw, sizeof(raw),
                "POST /echo HTTP/1.1\r\nHost: a\r\nTransfer-Encoding: chunked\r\n\r\n"
                "3\r\nabc\r\n0\r\n%s\r\n\r\n", forbidden_trailers[i]);
            for (int m = 0; m < 2; m++) {
                TriPiHttpParser p;
                TriPiHttpParseResult r = parse_with_chunk_size(
                    (const uint8_t *)raw, strlen(raw), m == 0 ? 1u : strlen(raw), 65536u, 1024u, &p, NULL);
                CHECK(r == TRIPI_HTTP_PARSE_ERROR &&
                      p.err_code == TRIPI_HTTP_ERR_FORBIDDEN_TRAILER &&
                      p.err_status == 400, "forbidden trailer rejected with 400");
                CHECK(p.req.body == NULL, "forbidden trailer frees partial body (no leak)");
                tripi_http_parser_free(&p);
            }
        }
    }

    /* 4. Exhaustive malformed chunk syntax, hex overflow, delimiters & oversized 413 */
    {
        struct {
            const char         *label;
            const char         *raw;
            size_t              len;
            size_t              max_body;
            TriPiHttpParseError err;
            int                 st;
        } bad_chunks[] = {
            { "empty_chunk_line",   "POST /x HTTP/1.1\r\nHost: a\r\nTransfer-Encoding: chunked\r\n\r\n\r\n", 0, 1024u, TRIPI_HTTP_ERR_INVALID_CHUNK, 400 },
            { "lead_space_size",    "POST /x HTTP/1.1\r\nHost: a\r\nTransfer-Encoding: chunked\r\n\r\n 5\r\nhello\r\n0\r\n\r\n", 0, 1024u, TRIPI_HTTP_ERR_INVALID_CHUNK, 400 },
            { "trail_space_size",   "POST /x HTTP/1.1\r\nHost: a\r\nTransfer-Encoding: chunked\r\n\r\n5  \r\nhello\r\n0\r\n\r\n", 0, 1024u, TRIPI_HTTP_ERR_INVALID_CHUNK, 400 },
            { "0x_prefix",          "POST /x HTTP/1.1\r\nHost: a\r\nTransfer-Encoding: chunked\r\n\r\n0x5\r\nhello\r\n0\r\n\r\n", 0, 1024u, TRIPI_HTTP_ERR_INVALID_CHUNK, 400 },
            { "neg_chunk_size",     "POST /x HTTP/1.1\r\nHost: a\r\nTransfer-Encoding: chunked\r\n\r\n-5\r\nhello\r\n0\r\n\r\n", 0, 1024u, TRIPI_HTTP_ERR_INVALID_CHUNK, 400 },
            { "hex_17_digits",      "POST /x HTTP/1.1\r\nHost: a\r\nTransfer-Encoding: chunked\r\n\r\n10000000000000000\r\n0\r\n\r\n", 0, 1024u, TRIPI_HTTP_ERR_INVALID_CHUNK, 400 },
            { "hex_u64_max",        "POST /x HTTP/1.1\r\nHost: a\r\nTransfer-Encoding: chunked\r\n\r\nffffffffffffffff\r\n0\r\n\r\n", 0, 1024u, TRIPI_HTTP_ERR_INVALID_CHUNK, 400 },
            { "bad_ext_empty",      "POST /x HTTP/1.1\r\nHost: a\r\nTransfer-Encoding: chunked\r\n\r\n0;\r\n\r\n", 0, 1024u, TRIPI_HTTP_ERR_INVALID_CHUNK, 400 },
            { "bad_ext_no_val",     "POST /x HTTP/1.1\r\nHost: a\r\nTransfer-Encoding: chunked\r\n\r\n0;a=\r\n\r\n", 0, 1024u, TRIPI_HTTP_ERR_INVALID_CHUNK, 400 },
            { "bad_ext_unterm_q",   "POST /x HTTP/1.1\r\nHost: a\r\nTransfer-Encoding: chunked\r\n\r\n0;a=\"abc\r\n\r\n", 0, 1024u, TRIPI_HTTP_ERR_INVALID_CHUNK, 400 },
            { "bad_ext_trail_ws",   "POST /x HTTP/1.1\r\nHost: a\r\nTransfer-Encoding: chunked\r\n\r\n0;a=1  \r\n\r\n", 0, 1024u, TRIPI_HTTP_ERR_INVALID_CHUNK, 400 },
            { "bare_lf_size",       "POST /x HTTP/1.1\r\nHost: a\r\nTransfer-Encoding: chunked\r\n\r\n5\nhello\r\n0\r\n\r\n", 0, 1024u, TRIPI_HTTP_ERR_INVALID_CHUNK, 400 },
            { "bare_lf_data_end",   "POST /x HTTP/1.1\r\nHost: a\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nhello\n0\r\n\r\n", 0, 1024u, TRIPI_HTTP_ERR_INVALID_CHUNK, 400 },
            { "extra_byte_data",    "POST /x HTTP/1.1\r\nHost: a\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nhelloX\r\n0\r\n\r\n", 0, 1024u, TRIPI_HTTP_ERR_INVALID_CHUNK, 400 },
            { "bare_lf_trailer",    "POST /x HTTP/1.1\r\nHost: a\r\nTransfer-Encoding: chunked\r\n\r\n0\r\nX-A: 1\n\r\n", 0, 1024u, TRIPI_HTTP_ERR_INVALID_CHUNK, 400 },
            { "obs_fold_trailer",   "POST /x HTTP/1.1\r\nHost: a\r\nTransfer-Encoding: chunked\r\n\r\n0\r\nX-A: 1\r\n fold\r\n\r\n", 0, 1024u, TRIPI_HTTP_ERR_BAD_REQUEST, 400 },
            { "nul_in_size",        "POST /x HTTP/1.1\r\nHost: a\r\nTransfer-Encoding: chunked\r\n\r\n5\0\r\nhello\r\n0\r\n\r\n", 75u, 1024u, TRIPI_HTTP_ERR_EMBEDDED_NUL, 400 },
            { "single_chunk_413",   "POST /x HTTP/1.1\r\nHost: a\r\nTransfer-Encoding: chunked\r\n\r\n11\r\n0123456789abcdefg\r\n0\r\n\r\n", 0, 16u, TRIPI_HTTP_ERR_PAYLOAD_TOO_LARGE, 413 },
            { "cumul_chunks_413",   "POST /x HTTP/1.1\r\nHost: a\r\nTransfer-Encoding: chunked\r\n\r\na\r\n0123456789\r\n7\r\n1234567\r\n0\r\n\r\n", 0, 16u, TRIPI_HTTP_ERR_PAYLOAD_TOO_LARGE, 413 },
        };
        for (size_t i = 0; i < sizeof(bad_chunks) / sizeof(bad_chunks[0]); i++) {
            size_t rlen = bad_chunks[i].len ? bad_chunks[i].len : strlen(bad_chunks[i].raw);
            for (int m = 0; m < 2; m++) {
                TriPiHttpParser p;
                TriPiHttpParseResult r = parse_with_chunk_size(
                    (const uint8_t *)bad_chunks[i].raw, rlen, m == 0 ? 1u : rlen,
                    65536u, bad_chunks[i].max_body, &p, NULL);
                if (r != TRIPI_HTTP_PARSE_ERROR ||
                    p.err_code != bad_chunks[i].err ||
                    p.err_status != bad_chunks[i].st) {
                    fprintf(stderr, "FAIL chunk case=%s mode=%d got r=%d err=%d(%s) st=%d expected err=%d st=%d\n",
                            bad_chunks[i].label, m, (int)r, (int)p.err_code,
                            tripi_http_parse_error_str(p.err_code), p.err_status,
                            (int)bad_chunks[i].err, bad_chunks[i].st);
                    exit(1);
                }
                CHECK(p.req.body == NULL, "failed chunked parse must free body");
                tripi_http_parser_free(&p);
            }
        }
    }

    /* 5. Socketpair tests: fragmented chunked POST, oversized 413, unread body close,
     *    and strict Expect: 100-continue gating (auth/quota/route/size/HTTP1.0/bodyless). */
    AuthTestCtx ac;
    memset(&ac, 0, sizeof(ac));
    TriPiHttpTransport tp = { NULL, -1, 64u, "chunk-secret" };
    TriPiHttpRouter r;
    tripi_http_router_init(&r, &tp);
    TriPiHttpServerConfig scfg;
    tripi_http_server_config_default(&scfg);
    scfg.keep_alive_ms = 5000u; /* enable keep-alive to prove unread/error paths still force close! */
    tripi_http_router_set_server_config(&r, &scfg);
    CHECK(tripi_http_router_add_conn(&r, "GET",  "/health", false, TRIPI_HTTP_ROUTE_PUBLIC, dummy_conn_handler, NULL) == 0, "reg /health");
    CHECK(tripi_http_router_add_conn(&r, "POST", "/echo",   false, TRIPI_HTTP_ROUTE_NONE,   auth_echo_handler, &ac) == 0, "reg /echo");

    /* 5a. 1-byte fragmented chunked POST -> 200 OK + Connection: keep-alive */
    {
        const char *req =
            "POST /echo HTTP/1.1\r\nHost: localhost\r\n"
            "Authorization: Bearer chunk-secret\r\n"
            "Transfer-Encoding: chunked\r\n\r\n"
            "6;p=1\r\n{\"a\":1\r\n"
            "7\r\n,\"b\":2}\r\n"
            "0\r\nX-Digest: ok\r\n\r\n";
        RawHttpResp resp;
        SingleDispatchCtx dctx;
        exchange_raw(&r, req, strlen(req), 1u, &resp, &dctx);
        CHECK(resp.status == 200 && strcmp(resp.body, "{\"a\":1,\"b\":2}") == 0, "1-byte chunked POST 200");
        CHECK(strstr(resp.headers, "Connection: keep-alive") != NULL, "completed chunked POST allows keep-alive");
        raw_resp_free(&resp);
    }

    /* 5b. Oversized chunked POST (>64B) -> 413 + Connection: close */
    {
        const char *req =
            "POST /echo HTTP/1.1\r\nHost: localhost\r\n"
            "Authorization: Bearer chunk-secret\r\n"
            "Transfer-Encoding: chunked\r\n\r\n"
            "41\r\n01234567890123456789012345678901234567890123456789012345678901234\r\n0\r\n\r\n";
        RawHttpResp resp;
        exchange_raw(&r, req, strlen(req), 1u, &resp, NULL);
        CHECK(resp.status == 413, "oversized chunked -> 413");
        CHECK(strstr(resp.headers, "Connection: close") != NULL, "413 forces Connection: close");
        raw_resp_free(&resp);
    }

    /* 5c. Unread chunked body on early 401 rejection -> 401 + Connection: close (NO 100 Continue!) */
    {
        const char *req =
            "POST /echo HTTP/1.1\r\nHost: localhost\r\n"
            "Authorization: Bearer WRONG\r\n"
            "Expect: 100-continue\r\n"
            "Transfer-Encoding: chunked\r\n\r\n";
        RawHttpResp resp;
        SingleDispatchCtx dctx;
        exchange_raw(&r, req, strlen(req), 0u, &resp, &dctx);
        CHECK(resp.status == 401 && dctx.interim_status == 0, "401 MUST NOT send 100 Continue");
        CHECK(strstr(resp.raw, "100 Continue") == NULL, "wire has zero 100 Continue on 401");
        CHECK(strstr(resp.headers, "Connection: close") != NULL, "unread chunked body forces close");
        raw_resp_free(&resp);
    }

    /* 5d. Expect: 100-continue on oversized Content-Length (413) -> NO 100 Continue! */
    {
        const char *req =
            "POST /echo HTTP/1.1\r\nHost: localhost\r\n"
            "Authorization: Bearer chunk-secret\r\n"
            "Expect: 100-continue\r\n"
            "Content-Length: 9999\r\n\r\n";
        RawHttpResp resp;
        SingleDispatchCtx dctx;
        exchange_raw(&r, req, strlen(req), 0u, &resp, &dctx);
        CHECK(resp.status == 413 && dctx.interim_status == 0, "413 MUST NOT send 100 Continue");
        CHECK(strstr(resp.raw, "100 Continue") == NULL, "wire has zero 100 Continue on 413");
        CHECK(strstr(resp.headers, "Connection: close") != NULL, "413 forces close");
        raw_resp_free(&resp);
    }

    /* 5e. Expect: 100-continue on quota preflight 429 -> NO 100 Continue! */
    {
        ac.deny_403 = false;
        ac.deny_429 = true;
        tripi_http_router_set_authz(&r, custom_authz_fn, &ac);
        const char *req =
            "POST /echo HTTP/1.1\r\nHost: localhost\r\n"
            "Expect: 100-continue\r\n"
            "Transfer-Encoding: chunked\r\n\r\n";
        RawHttpResp resp;
        SingleDispatchCtx dctx;
        exchange_raw(&r, req, strlen(req), 0u, &resp, &dctx);
        CHECK(resp.status == 429 && dctx.interim_status == 0, "429 quota fail MUST NOT send 100 Continue");
        CHECK(strstr(resp.raw, "100 Continue") == NULL, "wire has zero 100 Continue on 429");
        CHECK(strstr(resp.headers, "Connection: close") != NULL, "429 forces close");
        raw_resp_free(&resp);
        tripi_http_router_set_authz(&r, NULL, NULL);
    }

    /* 5f. Expect: 100-continue on HTTP/1.0 AND bodyless HTTP/1.1 -> NO 100 Continue! */
    {
        const char *h10 =
            "POST /echo HTTP/1.0\r\n"
            "Authorization: Bearer chunk-secret\r\n"
            "Expect: 100-continue\r\n"
            "Content-Length: 4\r\n\r\nTEST";
        RawHttpResp resp;
        SingleDispatchCtx dctx;
        exchange_raw(&r, h10, strlen(h10), 0u, &resp, &dctx);
        CHECK(resp.status == 200 && strcmp(resp.body, "TEST") == 0 && dctx.interim_status == 0,
              "HTTP/1.0 MUST NOT send 100 Continue");
        CHECK(strstr(resp.raw, "100 Continue") == NULL, "no 100 Continue on HTTP/1.0");
        raw_resp_free(&resp);

        const char *bodyless =
            "GET /health HTTP/1.1\r\nHost: localhost\r\nExpect: 100-continue\r\n\r\n";
        exchange_raw(&r, bodyless, strlen(bodyless), 0u, &resp, &dctx);
        CHECK(resp.status == 200 && dctx.interim_status == 0, "bodyless GET MUST NOT send 100 Continue");
        CHECK(strstr(resp.raw, "100 Continue") == NULL, "no 100 Continue on bodyless GET");
        raw_resp_free(&resp);
    }

    /* 5g. Eligible HTTP/1.1 chunked POST with Expect: 100-continue -> receives 100 Continue, then 200! */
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
            "Authorization: Bearer chunk-secret\r\n"
            "Expect: 100-continue\r\n"
            "Transfer-Encoding: chunked\r\n\r\n";
        CHECK(send_exact(sv[0], hdr, strlen(hdr)), "send chunked expect hdr");
        char interim[64] = {0};
        ssize_t n = recv(sv[0], interim, sizeof(interim) - 1u, 0);
        CHECK(n > 0 && strstr(interim, "HTTP/1.1 100 Continue\r\n\r\n") != NULL,
              "eligible chunked POST received 100 Continue");
        const char *chunks = "4\r\nGOOD\r\n3\r\n_OK\r\n0\r\n\r\n";
        CHECK(send_exact(sv[0], chunks, strlen(chunks)), "send chunks after 100");
        RawHttpResp resp;
        read_all_resp(sv[0], &resp);
        close(sv[0]);
        pthread_join(th, NULL);
        CHECK(resp.status == 200 && strcmp(resp.body, "GOOD_OK") == 0, "chunked 200 after 100 Continue");
        CHECK(dctx.interim_status == 100 && dctx.final_status == 200 && !dctx.write_error,
              "interim 100 + final 200 cleanly tracked");
        raw_resp_free(&resp);
    }

    printf("ok (7) incremental chunked decoding (1-byte splits, ext, trailers, forbidden-400, order/HTTP1.0, 413, 100-Continue gating)\n");
}

/* ============================================================================
 * Group 8: 1,000 Sequential Requests on ONE Persistent Socket, Zero FD Growth,
 *          Zero Credential/Principal/Header/Request-ID Carry-Over & Pipelining
 * ============================================================================ */

typedef struct {
    char user[32];
    char tenant[64];
    int  req_num;
} MockPrincipal;

typedef struct {
    _Atomic int principal_allocs;
    _Atomic int principal_frees;
    _Atomic int req_counter;
} IsolationCtx;

static void free_mock_principal(void *ctx) {
    MockPrincipal *mp = (MockPrincipal *)ctx;
    free(mp);
}

typedef struct {
    IsolationCtx  *iso;
    MockPrincipal *mp;
} IsoCleanupArg;

static void iso_cleanup_cb(void *ctx) {
    IsoCleanupArg *a = (IsoCleanupArg *)ctx;
    atomic_fetch_add(&a->iso->principal_frees, 1);
    free_mock_principal(a->mp);
    free(a);
}

static void iso_authz_cb(TriPiHttpConn *conn, const TriPiHttpReq *req,
                         const TriPiHttpRoute *rt, TriPiHttpAuthzDecision *dec, void *ctx) {
    (void)rt;
    IsolationCtx *iso = (IsolationCtx *)ctx;
    /* Verify zero principal carry-over from any previous request on this socket! */
    CHECK(tripi_http_conn_get_principal(conn) == NULL, "principal MUST be NULL at start of each request");

    const char *user = NULL;
    if (req->has_auth_hdr && strcmp(req->auth, "Bearer tok-alice") == 0) user = "alice";
    else if (req->has_auth_hdr && strcmp(req->auth, "Bearer tok-bob") == 0) user = "bob";
    else if (req->has_api_key_hdr && strcmp(req->api_key_hdr, "key-carol") == 0) user = "carol";

    if (!user) {
        dec->action  = TRIPI_HTTP_AUTHZ_DENY;
        dec->status  = 401;
        dec->message = "invalid token";
        return;
    }

    MockPrincipal *mp = (MockPrincipal *)calloc(1u, sizeof(MockPrincipal));
    IsoCleanupArg *ca = (IsoCleanupArg *)calloc(1u, sizeof(IsoCleanupArg));
    CHECK(mp != NULL && ca != NULL, "oom mock principal");
    snprintf(mp->user, sizeof(mp->user), "%s", user);
    snprintf(mp->tenant, sizeof(mp->tenant), "%s", req->has_tenant_hdr ? req->tenant_hdr : "none");
    mp->req_num = atomic_fetch_add(&iso->req_counter, 1) + 1;
    atomic_fetch_add(&iso->principal_allocs, 1);
    ca->iso = iso;
    ca->mp  = mp;

    tripi_http_conn_set_principal(conn, mp);
    CHECK(tripi_http_conn_add_cleanup(conn, iso_cleanup_cb, ca) == 0, "register principal cleanup");

    dec->action        = TRIPI_HTTP_AUTHZ_ALLOW;
    dec->authenticated = true;
}

static void iso_echo_handler(TriPiHttpConn *conn, const TriPiHttpReq *req, void *ctx) {
    (void)ctx;
    const MockPrincipal *mp = (const MockPrincipal *)tripi_http_conn_get_principal(conn);
    CHECK(mp != NULL, "principal attached during handler");
    char out[512];
    int n = snprintf(out, sizeof(out),
        "{\"user\":\"%s\",\"tenant\":\"%s\",\"rid\":\"%s\",\"has_tenant\":%s,\"body\":\"%.*s\"}",
        mp->user,
        req->has_tenant_hdr ? req->tenant_hdr : "none",
        req->request_id,
        req->has_tenant_hdr ? "true" : "false",
        (int)(req->body_len < 128u ? req->body_len : 128u),
        req->body ? req->body : "");
    CHECK(n > 0 && (size_t)n < sizeof(out), "format iso resp");
    (void)tripi_http_conn_send_json(conn, 200, "OK", out, (size_t)n);
}

typedef struct {
    const TriPiHttpRouter       *router;
    int                          fd;
    TriPiHttpServerConfig        cfg;
    bool                         use_cfg;
    int                          idle_stop_efd;
    TriPiHttpDrainingFn          drain_fn;
    void                        *drain_ctx;
    TriPiHttpConnPool           *pool;
    TriPiHttpPoolHandle          pool_handle;
    bool                         close_via_pool;
    int                          serve_rc;
    uint64_t                     requests_handled;
    TriPiHttpCloseReason         close_reason;
    bool                         stream_mode;
} ServeThreadCtx;

static void *serve_conn_thread(void *arg) {
    ServeThreadCtx *sc = (ServeThreadCtx *)arg;
    TriPiHttpConn conn;
    CHECK(tripi_http_conn_init(&conn, &sc->router->tp, &sc->router->limits, sc->fd) == 0, "conn_init");
    if (sc->use_cfg) {
        tripi_http_conn_set_server_config(&conn, &sc->cfg);
    }
    if (sc->idle_stop_efd >= 0) {
        tripi_http_conn_set_idle_stop_fd(&conn, sc->idle_stop_efd);
    }
    if (sc->drain_fn) {
        tripi_http_conn_set_draining_check(&conn, sc->drain_fn, sc->drain_ctx);
    }
    if (sc->pool && sc->pool_handle.slot >= 0) {
        tripi_http_conn_attach_pool(&conn, sc->pool, sc->pool_handle);
    }
    sc->serve_rc         = tripi_http_conn_serve(sc->router, &conn);
    sc->requests_handled = conn.requests_handled;
    sc->close_reason     = conn.close_reason;
    sc->stream_mode      = conn.stream_mode;
    tripi_http_conn_destroy(&conn);
    if (sc->close_via_pool && sc->pool && sc->pool_handle.slot >= 0) {
        tripi_http_conn_pool_close_and_unregister(sc->pool, sc->pool_handle);
    } else {
        close(sc->fd);
    }
    return NULL;
}

static void test_persistent_1000_isolation_and_pipelining(void) {
    IsolationCtx iso;
    memset(&iso, 0, sizeof(iso));

    TriPiHttpTransport tp = { NULL, -1, 65536u, NULL };
    TriPiHttpRouter r;
    tripi_http_router_init(&r, &tp);
    tripi_http_router_set_authz(&r, iso_authz_cb, &iso);
    CHECK(tripi_http_router_add_conn(&r, "GET",  "/whoami", false, 0, iso_echo_handler, NULL) == 0, "reg GET /whoami");
    CHECK(tripi_http_router_add_conn(&r, "POST", "/whoami", false, 0, iso_echo_handler, NULL) == 0, "reg POST /whoami");

    /* 1. 1,000 sequential requests on ONE persistent socket with zero FD growth & full isolation */
    {
        int fds_before = count_open_fds();
        int sv[2];
        CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0, "socketpair 1000");

        ServeThreadCtx sc;
        memset(&sc, 0, sizeof(sc));
        sc.router        = &r;
        sc.fd            = sv[1];
        sc.idle_stop_efd = -1;
        sc.pool_handle.slot = -1;
        sc.use_cfg       = true;
        tripi_http_server_config_default(&sc.cfg);
        sc.cfg.keep_alive_ms         = 5000u;
        sc.cfg.max_requests_per_conn = 1000u;

        pthread_t th;
        CHECK(pthread_create(&th, NULL, serve_conn_thread, &sc) == 0, "pthread 1000");

        char prev_rid[TRIPI_HTTP_MAX_REQ_ID_LEN + 1u] = {0};
        for (int i = 0; i < 1000; i++) {
            const char *auth_line = NULL;
            const char *expect_user = NULL;
            if (i % 3 == 0) { auth_line = "Authorization: Bearer tok-alice\r\n"; expect_user = "alice"; }
            else if (i % 3 == 1) { auth_line = "Authorization: Bearer tok-bob\r\n"; expect_user = "bob"; }
            else { auth_line = "X-API-Key: key-carol\r\n"; expect_user = "carol"; }

            char tenant_line[64] = {0};
            const char *expect_tenant = "none";
            if (i % 2 == 0) {
                snprintf(tenant_line, sizeof(tenant_line), "X-Tenant-Id: t-%d\r\n", i % 5);
                static char tb[16];
                snprintf(tb, sizeof(tb), "t-%d", i % 5);
                expect_tenant = tb;
            }

            char rid_line[96] = {0};
            char expect_rid[64] = {0};
            if (i % 2 == 0) {
                snprintf(expect_rid, sizeof(expect_rid), "seq-rid-%04d", i);
                snprintf(rid_line, sizeof(rid_line), "X-Request-ID: %s\r\n", expect_rid);
            }

            char payload[32];
            snprintf(payload, sizeof(payload), "p%04d", i);
            char req[512];
            int rlen = 0;
            if (i % 3 == 0) {
                /* GET bodyless */
                rlen = snprintf(req, sizeof(req),
                    "GET /whoami HTTP/1.1\r\nHost: localhost\r\n%s%s%s\r\n",
                    auth_line, tenant_line, rid_line);
                payload[0] = '\0';
            } else if (i % 3 == 1) {
                /* POST Content-Length */
                rlen = snprintf(req, sizeof(req),
                    "POST /whoami HTTP/1.1\r\nHost: localhost\r\n%s%s%sContent-Length: %zu\r\n\r\n%s",
                    auth_line, tenant_line, rid_line, strlen(payload), payload);
            } else {
                /* POST Transfer-Encoding: chunked */
                rlen = snprintf(req, sizeof(req),
                    "POST /whoami HTTP/1.1\r\nHost: localhost\r\n%s%s%sTransfer-Encoding: chunked\r\n\r\n"
                    "%zx\r\n%s\r\n0\r\n\r\n",
                    auth_line, tenant_line, rid_line, strlen(payload), payload);
            }
            CHECK(send_exact(sv[0], req, (size_t)rlen), "send req i");

            RawHttpResp resp;
            CHECK(read_one_framed_resp(sv[0], 5000, &resp), "read framed resp i");
            CHECK(resp.status == 200, "200 on sequential req");

            /* Verify Connection header: keep-alive for 1..999, close on 1000! */
            if (i < 999) {
                CHECK(strstr(resp.headers, "Connection: keep-alive") != NULL, "keep-alive on req < 1000");
                CHECK(strstr(resp.headers, "Keep-Alive: timeout=5, max=") != NULL, "Keep-Alive header present");
            } else {
                CHECK(strstr(resp.headers, "Connection: close") != NULL, "Connection: close on 1000th req");
            }

            /* Verify zero credential/tenant/body/request-ID carry-over! */
            char rid[65] = {0};
            CHECK(extract_header_value(resp.headers, "X-Request-ID", rid, sizeof(rid)), "resp has X-Request-ID");
            if (expect_rid[0]) {
                CHECK(strcmp(rid, expect_rid) == 0, "client X-Request-ID echoed");
            } else {
                CHECK(tripi_http_request_id_valid(rid, strlen(rid)) && strcmp(rid, prev_rid) != 0,
                      "server generated fresh unique X-Request-ID (zero carry-over)");
            }
            snprintf(prev_rid, sizeof(prev_rid), "%s", rid);

            TriPiJson *j = tripi_json_parse(resp.body, resp.body_len);
            CHECK(j != NULL, "valid JSON body");
            CHECK(strcmp(tripi_json_get_str(j, "user", ""), expect_user) == 0, "user matches current req");
            CHECK(strcmp(tripi_json_get_str(j, "tenant", ""), expect_tenant) == 0, "tenant matches current req");
            CHECK(strcmp(tripi_json_get_str(j, "rid", ""), rid) == 0, "body rid matches header rid");
            CHECK(strcmp(tripi_json_get_str(j, "body", ""), payload) == 0, "body matches current req");
            tripi_json_free(j);
            raw_resp_free(&resp);
        }

        /* Server must close socket right after 1,000th response */
        char eof_b = 0;
        CHECK(recv(sv[0], &eof_b, 1u, 0) == 0, "server closed cleanly after 1000th request");
        close(sv[0]);
        pthread_join(th, NULL);

        int fds_after = count_open_fds();
        CHECK(sc.serve_rc == 0 && sc.requests_handled == 1000u &&
              sc.close_reason == TRIPI_HTTP_CLOSE_MAX_REQUESTS,
              "served exact 1000 requests and closed with MAX_REQUESTS");
        CHECK(atomic_load(&iso.principal_allocs) == 1000 &&
              atomic_load(&iso.principal_frees) == 1000,
              "all 1000 principals allocated & cleaned up exactly once");
        if (fds_before >= 0 && fds_after >= 0) {
            CHECK(fds_after == fds_before, "ZERO FD growth across 1000 sequential requests");
        }
    }

    /* 2. Buffered HTTP pipelining: 12 mixed requests (GET, fixed POST, chunked POST) in ONE send! */
    {
        int sv[2];
        CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0, "socketpair pipeline");
        ServeThreadCtx sc;
        memset(&sc, 0, sizeof(sc));
        sc.router = &r;
        sc.fd     = sv[1];
        sc.idle_stop_efd = -1;
        sc.pool_handle.slot = -1;
        sc.use_cfg = true;
        tripi_http_server_config_default(&sc.cfg);
        sc.cfg.keep_alive_ms = 5000u;

        TriPiJsonBuf batch;
        tripi_jb_init(&batch, 4096u);
        for (int i = 0; i < 12; i++) {
            const char *conn_hdr = (i == 11) ? "Connection: close\r\n" : "";
            const char *auth_hdr = (i % 2 == 0)
                                 ? "Authorization: Bearer tok-alice\r\n"
                                 : "X-API-Key: key-carol\r\n";
            if (i % 3 == 0) {
                tripi_jb_printf(&batch,
                    "GET /whoami HTTP/1.1\r\nHost: localhost\r\n%sX-Request-ID: pipe-%d\r\n%s\r\n",
                    auth_hdr, i, conn_hdr);
            } else if (i % 3 == 1) {
                char p[16];
                snprintf(p, sizeof(p), "FIX-%02d", i);
                tripi_jb_printf(&batch,
                    "POST /whoami HTTP/1.1\r\nHost: localhost\r\n%sX-Request-ID: pipe-%d\r\n"
                    "%sContent-Length: %zu\r\n\r\n%s",
                    auth_hdr, i, conn_hdr, strlen(p), p);
            } else {
                char p[16];
                snprintf(p, sizeof(p), "CHK-%02d", i);
                tripi_jb_printf(&batch,
                    "POST /whoami HTTP/1.1\r\nHost: localhost\r\n%sX-Request-ID: pipe-%d\r\n"
                    "%sTransfer-Encoding: chunked\r\n\r\n"
                    "3;e=1\r\n%.3s\r\n3\r\n%s\r\n0\r\nX-Check: %d\r\n\r\n",
                    auth_hdr, i, conn_hdr, p, p + 3, i);
            }
        }
        /* Send ALL 12 pipelined requests BEFORE starting server thread so everything is buffered! */
        CHECK(send_exact(sv[0], batch.buf, batch.len), "send 12 pipelined requests");
        tripi_jb_free(&batch);

        pthread_t th;
        CHECK(pthread_create(&th, NULL, serve_conn_thread, &sc) == 0, "pthread pipeline");

        for (int i = 0; i < 12; i++) {
            RawHttpResp resp;
            CHECK(read_one_framed_resp(sv[0], 5000, &resp), "read pipelined resp");
            CHECK(resp.status == 200, "pipelined 200");
            char rid[65] = {0}, erid[32];
            snprintf(erid, sizeof(erid), "pipe-%d", i);
            CHECK(extract_header_value(resp.headers, "X-Request-ID", rid, sizeof(rid)) &&
                  strcmp(rid, erid) == 0, "pipelined order & rid exact");
            TriPiJson *j = tripi_json_parse(resp.body, resp.body_len);
            CHECK(j != NULL, "pipelined json");
            const char *eu = (i % 2 == 0) ? "alice" : "carol";
            CHECK(strcmp(tripi_json_get_str(j, "user", ""), eu) == 0, "pipelined user isolation");
            if (i % 3 == 1) {
                char p[16]; snprintf(p, sizeof(p), "FIX-%02d", i);
                CHECK(strcmp(tripi_json_get_str(j, "body", ""), p) == 0, "pipelined fixed body exact");
            } else if (i % 3 == 2) {
                char p[16]; snprintf(p, sizeof(p), "CHK-%02d", i);
                CHECK(strcmp(tripi_json_get_str(j, "body", ""), p) == 0, "pipelined chunked body exact");
            }
            if (i == 11) {
                CHECK(strstr(resp.headers, "Connection: close") != NULL, "final pipelined req honored Connection: close");
            } else {
                CHECK(strstr(resp.headers, "Connection: keep-alive") != NULL, "intermediate pipelined keep-alive");
            }
            tripi_json_free(j);
            raw_resp_free(&resp);
        }

        char eof_b = 0;
        CHECK(recv(sv[0], &eof_b, 1u, 0) == 0, "socket closed after Connection: close");
        close(sv[0]);
        pthread_join(th, NULL);
        CHECK(sc.serve_rc == 0 && sc.requests_handled == 12u, "all 12 pipelined requests served");
    }

    /* 3. HTTP/1.0 vs HTTP/1.1 Connection token matrix + auth failure immediate close */
    {
        /* 3a. HTTP/1.0 without Connection: keep-alive -> closes after 1 */
        int sv[2];
        CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0, "sp h10 close");
        ServeThreadCtx sc;
        memset(&sc, 0, sizeof(sc));
        sc.router = &r; sc.fd = sv[1]; sc.idle_stop_efd = -1; sc.pool_handle.slot = -1;
        sc.use_cfg = true; tripi_http_server_config_default(&sc.cfg); sc.cfg.keep_alive_ms = 5000u;
        pthread_t th;
        CHECK(pthread_create(&th, NULL, serve_conn_thread, &sc) == 0, "th h10 close");
        const char *q10 = "GET /whoami HTTP/1.0\r\nAuthorization: Bearer tok-alice\r\n\r\n";
        CHECK(send_exact(sv[0], q10, strlen(q10)), "send h10");
        RawHttpResp resp;
        CHECK(read_one_framed_resp(sv[0], 2000, &resp) && resp.status == 200 &&
              strstr(resp.headers, "Connection: close") != NULL, "HTTP/1.0 defaults to close");
        raw_resp_free(&resp);
        char b;
        CHECK(recv(sv[0], &b, 1u, 0) == 0, "HTTP/1.0 closed after 1");
        close(sv[0]); pthread_join(th, NULL);

        /* 3b. HTTP/1.0 WITH Connection: keep-alive -> reuses cleanly! */
        CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0, "sp h10 ka");
        memset(&sc, 0, sizeof(sc));
        sc.router = &r; sc.fd = sv[1]; sc.idle_stop_efd = -1; sc.pool_handle.slot = -1;
        sc.use_cfg = true; tripi_http_server_config_default(&sc.cfg); sc.cfg.keep_alive_ms = 5000u;
        CHECK(pthread_create(&th, NULL, serve_conn_thread, &sc) == 0, "th h10 ka");
        const char *q10_ka = "GET /whoami HTTP/1.0\r\nAuthorization: Bearer tok-alice\r\nConnection: keep-alive\r\n\r\n";
        const char *q10_cl = "GET /whoami HTTP/1.0\r\nAuthorization: Bearer tok-bob\r\nConnection: keep-alive, close\r\n\r\n";
        CHECK(send_exact(sv[0], q10_ka, strlen(q10_ka)), "send h10 ka");
        CHECK(read_one_framed_resp(sv[0], 2000, &resp) && resp.status == 200 &&
              strstr(resp.headers, "Connection: keep-alive") != NULL, "HTTP/1.0 + keep-alive stays open");
        raw_resp_free(&resp);
        CHECK(send_exact(sv[0], q10_cl, strlen(q10_cl)), "send h10 close-wins");
        CHECK(read_one_framed_resp(sv[0], 2000, &resp) && resp.status == 200 &&
              strstr(resp.headers, "Connection: close") != NULL, "Connection: close overrides keep-alive");
        raw_resp_free(&resp);
        CHECK(recv(sv[0], &b, 1u, 0) == 0, "closed when close token present");
        close(sv[0]); pthread_join(th, NULL);
        CHECK(sc.requests_handled == 2u, "HTTP/1.0 reused twice");

        /* 3c. Auth failure on request #2 of persistent socket -> immediate close */
        CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0, "sp auth close");
        memset(&sc, 0, sizeof(sc));
        sc.router = &r; sc.fd = sv[1]; sc.idle_stop_efd = -1; sc.pool_handle.slot = -1;
        sc.use_cfg = true; tripi_http_server_config_default(&sc.cfg); sc.cfg.keep_alive_ms = 5000u;
        CHECK(pthread_create(&th, NULL, serve_conn_thread, &sc) == 0, "th auth close");
        const char *ok1 = "GET /whoami HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer tok-alice\r\n\r\n";
        const char *bad2 = "GET /whoami HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer WRONG\r\n\r\n";
        CHECK(send_exact(sv[0], ok1, strlen(ok1)), "send ok1");
        CHECK(read_one_framed_resp(sv[0], 2000, &resp) && resp.status == 200 &&
              strstr(resp.headers, "Connection: keep-alive") != NULL, "req1 keep-alive");
        raw_resp_free(&resp);
        CHECK(send_exact(sv[0], bad2, strlen(bad2)), "send bad2");
        CHECK(read_one_framed_resp(sv[0], 2000, &resp) && resp.status == 401 &&
              strstr(resp.headers, "Connection: close") != NULL, "auth failure forces Connection: close");
        raw_resp_free(&resp);
        CHECK(recv(sv[0], &b, 1u, 0) == 0, "closed immediately on auth failure");
        close(sv[0]); pthread_join(th, NULL);
        CHECK(sc.requests_handled == 2u, "closed after 2nd req auth failure");
    }

    printf("ok (8) 1000 sequential requests on 1 socket (0 FD growth, 0 cred/header/rid carry-over), 12-req mixed pipelining, HTTP/1.0+1.1 tokens\n");
}

/* ============================================================================
 * Group 9: Keep-Alive OFF vs ON, Idle Timeout, Prompt Shutdown/Drain Close,
 *          and Streamed SSE/NDJSON Immediate Closure
 * ============================================================================ */

static bool atomic_draining_cb(void *ctx) {
    return atomic_load((_Atomic bool *)ctx);
}

static void test_keepalive_off_vs_on_drain_and_streams(void) {
    StreamGuardCtx sc_guard;
    memset(&sc_guard, 0, sizeof(sc_guard));

    TriPiHttpTransport tp = { NULL, -1, 65536u, NULL };
    TriPiHttpRouter r;
    tripi_http_router_init(&r, &tp);
    CHECK(tripi_http_router_add_conn(&r, "GET", "/health", false, TRIPI_HTTP_ROUTE_PUBLIC, dummy_conn_handler, NULL) == 0, "reg /health");
    CHECK(tripi_http_router_add_conn(&r, "GET", "/stream", false, 0, stream_guard_handler, &sc_guard) == 0, "reg /stream");
    CHECK(tripi_http_router_add_conn(&r, "GET", "/ndjson", false, 0, ndjson_stream_handler, NULL) == 0, "reg /ndjson");

    const char *req_h = "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n";

    /* 1. Keep-alive OFF (0, default) vs ON (>0) */
    {
        /* OFF (default keep_alive_ms = 0) */
        int sv[2];
        CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0, "sp ka off");
        ServeThreadCtx st;
        memset(&st, 0, sizeof(st));
        st.router = &r; st.fd = sv[1]; st.idle_stop_efd = -1; st.pool_handle.slot = -1;
        st.use_cfg = true; tripi_http_server_config_default(&st.cfg); /* keep_alive_ms == 0 */
        pthread_t th;
        CHECK(pthread_create(&th, NULL, serve_conn_thread, &st) == 0, "th ka off");
        CHECK(send_exact(sv[0], req_h, strlen(req_h)), "send off");
        RawHttpResp resp;
        CHECK(read_one_framed_resp(sv[0], 2000, &resp) && resp.status == 200 &&
              strstr(resp.headers, "Connection: close") != NULL, "keep_alive_ms=0 emits Connection: close");
        raw_resp_free(&resp);
        char b;
        CHECK(recv(sv[0], &b, 1u, 0) == 0, "keep_alive_ms=0 closes after 1 request");
        close(sv[0]); pthread_join(th, NULL);
        CHECK(st.requests_handled == 1u, "off handled 1");

        /* ON (keep_alive_ms = 5000) */
        CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0, "sp ka on");
        memset(&st, 0, sizeof(st));
        st.router = &r; st.fd = sv[1]; st.idle_stop_efd = -1; st.pool_handle.slot = -1;
        st.use_cfg = true; tripi_http_server_config_default(&st.cfg); st.cfg.keep_alive_ms = 5000u;
        CHECK(pthread_create(&th, NULL, serve_conn_thread, &st) == 0, "th ka on");
        CHECK(send_exact(sv[0], req_h, strlen(req_h)), "send on1");
        CHECK(read_one_framed_resp(sv[0], 2000, &resp) && resp.status == 200 &&
              strstr(resp.headers, "Connection: keep-alive") != NULL, "keep_alive_ms>0 emits keep-alive");
        raw_resp_free(&resp);
        const char *req_cl = "GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n";
        CHECK(send_exact(sv[0], req_cl, strlen(req_cl)), "send on2");
        CHECK(read_one_framed_resp(sv[0], 2000, &resp) && resp.status == 200 &&
              strstr(resp.headers, "Connection: close") != NULL, "req2 honors close");
        raw_resp_free(&resp);
        CHECK(recv(sv[0], &b, 1u, 0) == 0, "closed cleanly after req2");
        close(sv[0]); pthread_join(th, NULL);
        CHECK(st.requests_handled == 2u, "on handled 2 on one socket");
    }

    /* 2. Keep-alive inter-request idle timeout (80ms) */
    {
        int sv[2];
        CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0, "sp ka idle");
        ServeThreadCtx st;
        memset(&st, 0, sizeof(st));
        st.router = &r; st.fd = sv[1]; st.idle_stop_efd = -1; st.pool_handle.slot = -1;
        st.use_cfg = true; tripi_http_server_config_default(&st.cfg); st.cfg.keep_alive_ms = 80u;
        pthread_t th;
        CHECK(pthread_create(&th, NULL, serve_conn_thread, &st) == 0, "th ka idle");
        CHECK(send_exact(sv[0], req_h, strlen(req_h)), "send ka idle req1");
        RawHttpResp resp;
        CHECK(read_one_framed_resp(sv[0], 2000, &resp) && resp.status == 200 &&
              strstr(resp.headers, "Connection: keep-alive") != NULL, "req1 keep-alive");
        raw_resp_free(&resp);
        double t0 = tripi_mono_sec();
        char b;
        CHECK(recv(sv[0], &b, 1u, 0) == 0, "idle keep-alive timed out and closed");
        double dt = tripi_mono_sec() - t0;
        close(sv[0]); pthread_join(th, NULL);
        CHECK(dt >= 0.04 && dt < 2.0, "keep-alive idle timeout fired promptly (~80ms)");
        CHECK(st.requests_handled == 1u && st.close_reason == TRIPI_HTTP_CLOSE_IDLE_TIMEOUT,
              "close_reason == IDLE_TIMEOUT");
    }

    /* 3. Shutdown/drain closes idle keep-alive socket promptly (NOT waiting 10s!) + draining_cb closes active */
    {
        int idle_efd = eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
        CHECK(idle_efd >= 0, "eventfd");
        int sv[2];
        CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0, "sp drain idle");
        ServeThreadCtx st;
        memset(&st, 0, sizeof(st));
        st.router = &r; st.fd = sv[1]; st.idle_stop_efd = idle_efd; st.pool_handle.slot = -1;
        st.use_cfg = true; tripi_http_server_config_default(&st.cfg); st.cfg.keep_alive_ms = 10000u;
        pthread_t th;
        CHECK(pthread_create(&th, NULL, serve_conn_thread, &st) == 0, "th drain idle");
        CHECK(send_exact(sv[0], req_h, strlen(req_h)), "send req1 before drain");
        RawHttpResp resp;
        CHECK(read_one_framed_resp(sv[0], 2000, &resp) && resp.status == 200, "req1 ok");
        raw_resp_free(&resp);
        /* Give worker a moment to park in idle poll, then trigger drain wake! */
        usleep(15000);
        double t0 = tripi_mono_sec();
        uint64_t one = 1u;
        CHECK(write(idle_efd, &one, sizeof(one)) == (ssize_t)sizeof(one), "signal idle_stop_efd");
        char b;
        CHECK(recv(sv[0], &b, 1u, 0) == 0, "idle keep-alive closed on drain");
        double dt = tripi_mono_sec() - t0;
        close(sv[0]); pthread_join(th, NULL);
        close(idle_efd);
        CHECK(dt < 1.0 && st.close_reason == TRIPI_HTTP_CLOSE_SHUTDOWN,
              "drain closed idle keep-alive socket promptly with SHUTDOWN");

        /* Draining predicate set during request -> emits Connection: close and stops reuse */
        _Atomic bool draining = true;
        CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0, "sp drain cb");
        memset(&st, 0, sizeof(st));
        st.router = &r; st.fd = sv[1]; st.idle_stop_efd = -1; st.pool_handle.slot = -1;
        st.use_cfg = true; tripi_http_server_config_default(&st.cfg); st.cfg.keep_alive_ms = 10000u;
        st.drain_fn = atomic_draining_cb; st.drain_ctx = &draining;
        CHECK(pthread_create(&th, NULL, serve_conn_thread, &st) == 0, "th drain cb");
        CHECK(send_exact(sv[0], req_h, strlen(req_h)), "send while draining");
        CHECK(read_one_framed_resp(sv[0], 2000, &resp) && resp.status == 200 &&
              strstr(resp.headers, "Connection: close") != NULL, "draining disables keep-alive");
        raw_resp_free(&resp);
        CHECK(recv(sv[0], &b, 1u, 0) == 0, "closed after response when draining");
        close(sv[0]); pthread_join(th, NULL);
    }

    /* 4. Streamed SSE and NDJSON on persistent socket ALWAYS emit Connection: close & close cleanly */
    {
        const char *stream_paths[2] = { "/stream", "/ndjson" };
        const char *expect_ct[2]    = { "text/event-stream", "application/x-ndjson" };
        for (int s = 0; s < 2; s++) {
            int sv[2];
            CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0, "sp stream ka");
            ServeThreadCtx st;
            memset(&st, 0, sizeof(st));
            st.router = &r; st.fd = sv[1]; st.idle_stop_efd = -1; st.pool_handle.slot = -1;
            st.use_cfg = true; tripi_http_server_config_default(&st.cfg); st.cfg.keep_alive_ms = 5000u;
            pthread_t th;
            CHECK(pthread_create(&th, NULL, serve_conn_thread, &st) == 0, "th stream ka");

            /* Req 1: non-streaming /health -> Connection: keep-alive */
            CHECK(send_exact(sv[0], req_h, strlen(req_h)), "send req1 health");
            RawHttpResp resp;
            CHECK(read_one_framed_resp(sv[0], 2000, &resp) && resp.status == 200 &&
                  strstr(resp.headers, "Connection: keep-alive") != NULL, "req1 keep-alive");
            raw_resp_free(&resp);

            /* Req 2 on SAME socket: SSE or NDJSON stream -> MUST emit Connection: close & close EOF! */
            char sreq[128];
            snprintf(sreq, sizeof(sreq), "GET %s HTTP/1.1\r\nHost: localhost\r\n\r\n", stream_paths[s]);
            CHECK(send_exact(sv[0], sreq, strlen(sreq)), "send req2 stream");
            read_all_resp(sv[0], &resp);
            close(sv[0]); pthread_join(th, NULL);
            CHECK(resp.status == 200 && strstr(resp.headers, expect_ct[s]) != NULL &&
                  strstr(resp.headers, "Connection: close") != NULL,
                  "stream response emits Connection: close and terminates cleanly with EOF");
            CHECK(st.requests_handled == 2u && st.stream_mode, "served health + stream then closed");
            raw_resp_free(&resp);
        }
    }

    printf("ok (9) keep-alive OFF vs ON, idle timeout, prompt shutdown/drain closure, SSE+NDJSON immediate closure\n");
}

/* ============================================================================
 * Group 10: Thread-Safe Capacity-Pressure Idle Eviction & FD-Ownership Races (TSan)
 * ============================================================================ */

typedef struct {
    pthread_mutex_t mu;
    pthread_cond_t  cv;
    bool            entered;
    bool            release;
} HoldGate;

static void hold_handler(TriPiHttpConn *conn, const TriPiHttpReq *req, void *ctx) {
    (void)req;
    HoldGate *g = (HoldGate *)ctx;
    pthread_mutex_lock(&g->mu);
    g->entered = true;
    pthread_cond_broadcast(&g->cv);
    while (!g->release) {
        pthread_cond_wait(&g->cv, &g->mu);
    }
    pthread_mutex_unlock(&g->mu);
    (void)tripi_http_conn_send_json(conn, 200, "OK", "{\"held\":true}", 13u);
}

typedef struct {
    TriPiHttpConnPool     *pool;
    const TriPiHttpRouter *router;
    _Atomic bool          *stop;
    int                    iters;
} RaceWorkerArg;

static void *evict_race_worker(void *arg) {
    RaceWorkerArg *wa = (RaceWorkerArg *)arg;
    const char *req = "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n";
    for (int i = 0; i < wa->iters; i++) {
        int sv[2];
        if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv) != 0) continue;
        TriPiHttpPoolHandle h;
        if (tripi_http_conn_pool_register(wa->pool, sv[1], &h) != 0) {
            close(sv[0]); close(sv[1]);
            continue;
        }
        TriPiHttpConn conn;
        CHECK(tripi_http_conn_init(&conn, &wa->router->tp, &wa->router->limits, sv[1]) == 0, "race conn_init");
        TriPiHttpServerConfig cfg;
        tripi_http_server_config_default(&cfg);
        cfg.keep_alive_ms = 200u;
        tripi_http_conn_set_server_config(&conn, &cfg);
        tripi_http_conn_attach_pool(&conn, wa->pool, h);

        /* Pre-buffer 1 request on client side so worker completes 1 req then may be evicted while idle */
        (void)send(sv[0], req, strlen(req), MSG_NOSIGNAL | MSG_DONTWAIT);
        (void)tripi_http_conn_dispatch_one(wa->router, &conn);
        tripi_http_conn_destroy(&conn);
        /* Atomically closes sv[1] and unregisters under pool->mu */
        tripi_http_conn_pool_close_and_unregister(wa->pool, h);
        close(sv[0]);
    }
    return NULL;
}

static void *evict_race_spammer(void *arg) {
    RaceWorkerArg *wa = (RaceWorkerArg *)arg;
    while (!atomic_load(wa->stop)) {
        (void)tripi_http_conn_evict_idle(wa->pool, 2u);
        usleep(200);
    }
    return NULL;
}

static void test_idle_eviction_and_fd_ownership_races(void) {
    HoldGate gate;
    memset(&gate, 0, sizeof(gate));
    pthread_mutex_init(&gate.mu, NULL);
    pthread_cond_init(&gate.cv, NULL);

    TriPiHttpTransport tp = { NULL, -1, 65536u, NULL };
    TriPiHttpRouter r;
    tripi_http_router_init(&r, &tp);
    CHECK(tripi_http_router_add_conn(&r, "GET", "/health", false, TRIPI_HTTP_ROUTE_PUBLIC, dummy_conn_handler, NULL) == 0, "reg /health");
    CHECK(tripi_http_router_add_conn(&r, "GET", "/hold",   false, TRIPI_HTTP_ROUTE_PUBLIC, hold_handler, &gate) == 0, "reg /hold");

    /* 1. High-water capacity pressure + LRU idle eviction (oldest idle keep-alive evicted first; active spared) */
    {
        TriPiHttpServerConfig pcfg;
        tripi_http_server_config_default(&pcfg);
        pcfg.keep_alive_ms         = 10000u;
        pcfg.max_conns             = 6u;
        pcfg.keep_alive_high_water = 4u;

        TriPiHttpConnPool *pool = tripi_http_conn_pool_create(&pcfg);
        CHECK(pool != NULL, "pool_create");

        int cli_fds[4] = { -1, -1, -1, -1 };
        ServeThreadCtx st[4];
        pthread_t th[4];
        const char *req_h = "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n";

        /* Start 3 persistent idle keep-alive connections (staggered slightly so C0 is oldest idle) */
        for (int i = 0; i < 3; i++) {
            int sv[2];
            CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0, "sp idle");
            cli_fds[i] = sv[0];
            memset(&st[i], 0, sizeof(st[i]));
            st[i].router = &r; st[i].fd = sv[1]; st[i].idle_stop_efd = -1;
            st[i].use_cfg = true; st[i].cfg = pcfg;
            st[i].pool = pool; st[i].close_via_pool = true;
            CHECK(tripi_http_conn_pool_register(pool, sv[1], &st[i].pool_handle) == 0, "reg pool idle");
            CHECK(pthread_create(&th[i], NULL, serve_conn_thread, &st[i]) == 0, "th pool idle");

            CHECK(send_exact(cli_fds[i], req_h, strlen(req_h)), "send idle req1");
            RawHttpResp resp;
            CHECK(read_one_framed_resp(cli_fds[i], 2000, &resp) && resp.status == 200 &&
                  strstr(resp.headers, "Connection: keep-alive") != NULL, "idle conn req1 keep-alive");
            raw_resp_free(&resp);
            usleep(10000); /* establish deterministic idle ordering: C0 < C1 < C2 */
        }

        /* Start 4th connection executing /hold -> active_conns == 4 >= high_water (4)! */
        {
            int sv[2];
            CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0, "sp active");
            cli_fds[3] = sv[0];
            memset(&st[3], 0, sizeof(st[3]));
            st[3].router = &r; st[3].fd = sv[1]; st[3].idle_stop_efd = -1;
            st[3].use_cfg = true; st[3].cfg = pcfg;
            st[3].pool = pool; st[3].close_via_pool = true;
            CHECK(tripi_http_conn_pool_register(pool, sv[1], &st[3].pool_handle) == 0, "reg pool active");
            CHECK(pthread_create(&th[3], NULL, serve_conn_thread, &st[3]) == 0, "th pool active");
            const char *req_hold = "GET /hold HTTP/1.1\r\nHost: localhost\r\n\r\n";
            CHECK(send_exact(cli_fds[3], req_hold, strlen(req_hold)), "send hold");
            pthread_mutex_lock(&gate.mu);
            while (!gate.entered) pthread_cond_wait(&gate.cv, &gate.mu);
            pthread_mutex_unlock(&gate.mu);
        }

        CHECK(tripi_http_conn_pool_at_high_water(pool), "pool at high_water (4 >= 4)");

        /* Targeted FD-ownership checks: wrong FD skipped, active conn skipped! */
        CHECK(!tripi_http_conn_evict_one(pool, st[0].pool_handle, st[0].fd + 999),
              "evict_one rejects mismatched expected_fd");
        CHECK(!tripi_http_conn_evict_one(pool, st[3].pool_handle, st[3].fd),
              "evict_one refuses to evict active connection");

        /* While at high-water (4 >= 4), a 5th connection MUST receive Connection: close (no reuse) */
        {
            int sv5[2];
            CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv5) == 0, "sp highwater 5th");
            ServeThreadCtx st5;
            memset(&st5, 0, sizeof(st5));
            st5.router = &r; st5.fd = sv5[1]; st5.idle_stop_efd = -1;
            st5.use_cfg = true; st5.cfg = pcfg;
            st5.pool = pool; st5.close_via_pool = true;
            CHECK(tripi_http_conn_pool_register(pool, sv5[1], &st5.pool_handle) == 0, "reg pool 5th");
            pthread_t th5;
            CHECK(pthread_create(&th5, NULL, serve_conn_thread, &st5) == 0, "th pool 5th");
            CHECK(send_exact(sv5[0], req_h, strlen(req_h)), "send 5th at high-water");
            RawHttpResp resp5;
            CHECK(read_one_framed_resp(sv5[0], 2000, &resp5) && resp5.status == 200 &&
                  strstr(resp5.headers, "Connection: close") != NULL,
                  "high-water pressure forces Connection: close");
            raw_resp_free(&resp5);
            char b5;
            CHECK(recv(sv5[0], &b5, 1u, 0) == 0, "5th closed immediately under capacity pressure");
            close(sv5[0]);
            pthread_join(th5, NULL);
            CHECK(st5.requests_handled == 1u &&
                  st5.close_reason == TRIPI_HTTP_CLOSE_CAPACITY_PRESSURE,
                  "5th closed with CAPACITY_PRESSURE");
        }

        /* Auto capacity-pressure eviction (max_evict=0): evicts oldest idle C0 to drop below 4 */
        double t0 = tripi_mono_sec();
        int nev = tripi_http_conn_evict_idle(pool, 0u);
        CHECK(nev == 1, "auto evict_idle evicted exact 1 oldest idle connection");

        /* C0 must close immediately with EVICTED */
        char b;
        CHECK(recv(cli_fds[0], &b, 1u, 0) == 0, "evicted C0 closed immediately");
        double ev_dt = tripi_mono_sec() - t0;
        close(cli_fds[0]);
        pthread_join(th[0], NULL);
        CHECK(ev_dt < 1.0 && st[0].close_reason == TRIPI_HTTP_CLOSE_EVICTED,
              "C0 evicted promptly with TRIPI_HTTP_CLOSE_EVICTED");

        /* Verify stale handle on evicted slot is safely skipped */
        CHECK(!tripi_http_conn_evict_one(pool, st[0].pool_handle, st[0].fd),
              "stale handle after close safely skipped");

        /* C1 and C2 MUST still be alive and serve another request! */
        for (int i = 1; i <= 2; i++) {
            const char *req_cl = "GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n";
            CHECK(send_exact(cli_fds[i], req_cl, strlen(req_cl)), "send survivor req2");
            RawHttpResp resp;
            CHECK(read_one_framed_resp(cli_fds[i], 2000, &resp) && resp.status == 200, "survivor served req2");
            raw_resp_free(&resp);
            close(cli_fds[i]);
            pthread_join(th[i], NULL);
            CHECK(st[i].requests_handled == 2u, "survivor handled 2 requests");
        }

        /* Release active C3 and verify it completes cleanly */
        pthread_mutex_lock(&gate.mu);
        gate.release = true;
        pthread_cond_broadcast(&gate.cv);
        pthread_mutex_unlock(&gate.mu);
        {
            RawHttpResp resp;
            CHECK(read_one_framed_resp(cli_fds[3], 2000, &resp) && resp.status == 200 &&
                  strstr(resp.body, "\"held\":true") != NULL, "active C3 completed unharmed");
            raw_resp_free(&resp);
            close(cli_fds[3]);
            pthread_join(th[3], NULL);
        }

        TriPiHttpConnPoolStats pstats;
        tripi_http_conn_pool_get_stats(pool, &pstats);
        CHECK(pstats.active_conns == 0u && pstats.total_evictions == 1u &&
              pstats.total_evict_skips_active >= 1u && pstats.total_evict_skips_stale >= 2u,
              "pool stats exact after clean drain");
        tripi_http_conn_pool_destroy(pool);
    }

    /* 2. Concurrent FD-reuse race stress test under TSan (4 workers + 2 evictors + live canaries) */
    {
        TriPiHttpServerConfig rcfg;
        tripi_http_server_config_default(&rcfg);
        rcfg.keep_alive_ms         = 500u;
        rcfg.max_conns             = 32u;
        rcfg.keep_alive_high_water = 16u;
        TriPiHttpConnPool *pool = tripi_http_conn_pool_create(&rcfg);
        CHECK(pool != NULL, "race pool_create");

        _Atomic bool stop = false;
        RaceWorkerArg wa = { .pool = pool, .router = &r, .stop = &stop, .iters = 60 };
        pthread_t workers[4], evictors[2];
        for (int i = 0; i < 4; i++) CHECK(pthread_create(&workers[i], NULL, evict_race_worker, &wa) == 0, "create race worker");
        for (int i = 0; i < 2; i++) CHECK(pthread_create(&evictors[i], NULL, evict_race_spammer, &wa) == 0, "create race evictor");

        /* Canary socketpairs created/used concurrently MUST NEVER be shutdown by evictors! */
        for (int c = 0; c < 40; c++) {
            int sp[2];
            CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sp) == 0, "canary sp");
            const char *msg = "CANARY_OK";
            CHECK(send_exact(sp[0], msg, 9u), "canary send");
            usleep(500);
            char buf[16] = {0};
            ssize_t got = recv(sp[1], buf, 9u, 0);
            CHECK(got == 9 && memcmp(buf, "CANARY_OK", 9u) == 0, "canary untouched by concurrent eviction");
            close(sp[0]); close(sp[1]);
        }

        for (int i = 0; i < 4; i++) pthread_join(workers[i], NULL);
        atomic_store(&stop, true);
        for (int i = 0; i < 2; i++) pthread_join(evictors[i], NULL);

        TriPiHttpConnPoolStats ps;
        tripi_http_conn_pool_get_stats(pool, &ps);
        CHECK(ps.active_conns == 0u, "all race connections unregistered");
        tripi_http_conn_pool_destroy(pool);
    }

    pthread_cond_destroy(&gate.cv);
    pthread_mutex_destroy(&gate.mu);
    printf("ok (10) capacity-pressure idle eviction, FD-ownership verification & TSan FD-reuse race stress\n");
}

static void test_binary_mkkv_headers_and_body(void) {
    /* (a) Valid binary octet-stream POST with embedded NUL bytes + X-TriPi-Mkkv-Handle */
    {
        const uint8_t bin[] = { 'M', 'K', 'K', 'V', 0x02, 0x00, 0x00, 0xFF, 0x42, 0x00 };
        char hdr[256];
        int hl = snprintf(
            hdr, sizeof(hdr),
            "POST /v1/mongrelkv/pages HTTP/1.1\r\n"
            "Host: 127.0.0.1:8080\r\n"
            "Content-Type: application/octet-stream\r\n"
            "X-TriPi-Mkkv-Handle: mkkv_0123456789abcdef0123456789abcdef\r\n"
            "Content-Length: %zu\r\n\r\n",
            sizeof(bin));
        CHECK(hl > 0, "hdr snprintf");
        uint8_t raw[512];
        memcpy(raw, hdr, (size_t)hl);
        memcpy(raw + hl, bin, sizeof(bin));
        TriPiHttpParser p;
        size_t cons = 0;
        TriPiHttpParseResult pr = parse_with_chunk_size(raw, (size_t)hl + sizeof(bin), 7u, 8192u, 1024u, &p, &cons);
        CHECK(pr == TRIPI_HTTP_PARSE_COMPLETE, "binary mkkv parse complete");
        CHECK(p.req.has_content_type && !p.req.content_type_dup && !p.req.content_type_truncated, "ct valid");
        CHECK(strcmp(p.req.content_type, "application/octet-stream") == 0, "ct exact");
        CHECK(p.req.has_mkkv_handle_hdr && !p.req.mkkv_handle_hdr_dup && !p.req.mkkv_handle_hdr_truncated, "handle valid");
        CHECK(strcmp(p.req.mkkv_handle_hdr, "mkkv_0123456789abcdef0123456789abcdef") == 0, "handle exact");
        CHECK(p.req.body_len == sizeof(bin) && memcmp(p.req.body, bin, sizeof(bin)) == 0, "binary body exact with NULs");
        tripi_http_req_free(&p.req);
        CHECK(!p.req.has_content_type && p.req.content_type[0] == '\0', "ct cleared on free");
        CHECK(!p.req.has_mkkv_handle_hdr && p.req.mkkv_handle_hdr[0] == '\0', "handle cleared on free");
        tripi_http_parser_free(&p);
    }

    /* (b) Duplicate Content-Type / X-TriPi-Mkkv-Handle flagged */
    {
        const char *dup_req =
            "POST /v1/mongrelkv/pages HTTP/1.1\r\n"
            "Host: 127.0.0.1\r\n"
            "Content-Type: application/octet-stream\r\n"
            "Content-Type: application/json\r\n"
            "X-TriPi-Mkkv-Handle: h1\r\n"
            "X-TriPi-Mkkv-Handle: h2\r\n"
            "Content-Length: 1\r\n\r\nX";
        TriPiHttpParser p;
        size_t cons = 0;
        CHECK(parse_with_chunk_size((const uint8_t *)dup_req, strlen(dup_req), 64u, 8192u, 1024u, &p, &cons) == TRIPI_HTTP_PARSE_COMPLETE, "dup req parsed");
        CHECK(p.req.content_type_dup && p.req.mkkv_handle_hdr_dup, "dup flags set");
        tripi_http_parser_free(&p);
    }

    /* (c) Oversized handle header flagged truncated */
    {
        char big_h[96];
        memset(big_h, 'a', 80);
        big_h[80] = '\0';
        char req_buf[256];
        snprintf(req_buf, sizeof(req_buf),
                 "POST /v1/mongrelkv/pages HTTP/1.1\r\nHost: 127.0.0.1\r\nX-TriPi-Mkkv-Handle: %s\r\nContent-Length: 1\r\n\r\nX",
                 big_h);
        TriPiHttpParser p;
        size_t cons = 0;
        CHECK(parse_with_chunk_size((const uint8_t *)req_buf, strlen(req_buf), 64u, 8192u, 1024u, &p, &cons) == TRIPI_HTTP_PARSE_COMPLETE, "trunc req parsed");
        CHECK(p.req.mkkv_handle_hdr_truncated, "handle truncated flag set");
        tripi_http_parser_free(&p);
    }

    /* (d) Forbidden trailer X-TriPi-Mkkv-Handle rejected */
    {
        const char *bad_tr =
            "POST /v1/mongrelkv/pages HTTP/1.1\r\n"
            "Host: 127.0.0.1\r\n"
            "Transfer-Encoding: chunked\r\n\r\n"
            "1\r\nX\r\n0\r\n"
            "X-TriPi-Mkkv-Handle: smuggle\r\n\r\n";
        TriPiHttpParser p;
        size_t cons = 0;
        CHECK(parse_with_chunk_size((const uint8_t *)bad_tr, strlen(bad_tr), 64u, 8192u, 1024u, &p, &cons) == TRIPI_HTTP_PARSE_ERROR, "trailer handle rejected");
        tripi_http_parser_free(&p);
    }

    printf("ok (11) binary MKKV Content-Type, X-TriPi-Mkkv-Handle, dup/trunc & forbidden trailer\n");
}

/* ============================================================================
 * Group 12: Phase 1.1 HTTP Hardening (Dynamic CORS via authz, X-TriPi-Tenant,
 *           Origin dup/trunc, 414 query_truncated, header injection, chunk caps,
 *           and total response write deadline)
 * ============================================================================ */

static void phase1_cors_authz_cb(TriPiHttpConn *conn, const TriPiHttpReq *req,
                                 const TriPiHttpRoute *matched_route,
                                 TriPiHttpAuthzDecision *decision, void *ctx) {
    (void)conn; (void)matched_route;
    const char *allowed_origin = (const char *)ctx;
    memset(decision, 0, sizeof(*decision));
    if (req->origin_dup || req->origin_truncated) {
        decision->action      = TRIPI_HTTP_AUTHZ_DENY;
        decision->status      = 400;
        decision->status_text = "Bad Request";
        decision->message     = "invalid Origin header";
        return;
    }
    if (strcmp(req->method, "OPTIONS") == 0) {
        if (req->origin[0] && allowed_origin && strcmp(req->origin, allowed_origin) == 0) {
            decision->action                 = TRIPI_HTTP_AUTHZ_ALLOW;
            decision->status                 = 204;
            decision->status_text            = "No Content";
            decision->cors_vary_origin       = true;
            decision->cors_allow_credentials = true;
            snprintf(decision->cors_allow_origin, sizeof(decision->cors_allow_origin), "%s", allowed_origin);
            snprintf(decision->cors_preflight_headers, sizeof(decision->cors_preflight_headers),
                     "Access-Control-Allow-Origin: %s\r\n"
                     "Vary: Origin\r\n"
                     "Access-Control-Allow-Credentials: true\r\n"
                     "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                     "Access-Control-Allow-Headers: Authorization, Content-Type\r\n",
                     allowed_origin);
            return;
        }
        decision->action      = TRIPI_HTTP_AUTHZ_DENY;
        decision->status      = 403;
        decision->status_text = "Forbidden";
        decision->message     = "CORS origin not allowed";
        return;
    }
    if (req->origin[0]) {
        if (allowed_origin && strcmp(req->origin, allowed_origin) == 0) {
            decision->action                 = TRIPI_HTTP_AUTHZ_ALLOW;
            decision->cors_vary_origin       = true;
            decision->cors_allow_credentials = true;
            snprintf(decision->cors_allow_origin, sizeof(decision->cors_allow_origin), "%s", allowed_origin);
            return;
        }
        decision->action      = TRIPI_HTTP_AUTHZ_DENY;
        decision->status      = 403;
        decision->status_text = "Forbidden";
        decision->message     = "CORS origin not allowed";
        return;
    }
    decision->action = TRIPI_HTTP_AUTHZ_ALLOW;
}

static void phase1_echo_tenant_handler(TriPiHttpConn *conn, const TriPiHttpReq *req, void *ctx) {
    (void)ctx;
    char body[256];
    int n = snprintf(body, sizeof(body), "{\"tenant\":\"%s\"}", req->tenant_hdr);
    (void)tripi_http_conn_send_json(conn, 200, "OK", body, (size_t)n);
}

static void test_phase1_http_hardening(void) {
    TriPiHttpTransport tp = { .shutdown_flag = NULL, .stop_efd = -1, .max_body_bytes = 4096u, .api_key = NULL };
    TriPiHttpRouter r;
    tripi_http_router_init(&r, &tp);
    tripi_http_router_set_authz(&r, phase1_cors_authz_cb, (void *)"https://app.tripi.test");
    CHECK(tripi_http_router_add_conn(&r, "GET", "/v1/echo", false, TRIPI_HTTP_ROUTE_NONE,
                                     phase1_echo_tenant_handler, NULL) == 0, "register /v1/echo");
    CHECK(tripi_http_router_add_conn(&r, "GET", "/health", false, TRIPI_HTTP_ROUTE_PUBLIC,
                                     phase1_echo_tenant_handler, NULL) == 0, "register /health");

    /* 1. X-TriPi-Tenant parsing, identical pair allowed, conflicting pair rejected 400 */
    {
        const char *req_ok =
            "GET /v1/echo HTTP/1.1\r\nHost: localhost\r\nX-TriPi-Tenant: team-alpha\r\n\r\n";
        RawHttpResp resp;
        exchange_raw(&r, req_ok, strlen(req_ok), 0u, &resp, NULL);
        CHECK(resp.status == 200 && strstr(resp.body, "\"team-alpha\"") != NULL,
              "X-TriPi-Tenant parsed into req.tenant_hdr");
        raw_resp_free(&resp);

        const char *req_same =
            "GET /v1/echo HTTP/1.1\r\nHost: localhost\r\n"
            "X-Tenant-Id: team-alpha\r\nX-TriPi-Tenant: team-alpha\r\n\r\n";
        exchange_raw(&r, req_same, strlen(req_same), 0u, &resp, NULL);
        CHECK(resp.status == 200 && strstr(resp.body, "\"team-alpha\"") != NULL,
              "identical X-Tenant-Id + X-TriPi-Tenant accepted");
        raw_resp_free(&resp);

        const char *req_conflict =
            "GET /v1/echo HTTP/1.1\r\nHost: localhost\r\n"
            "X-Tenant-Id: team-alpha\r\nX-TriPi-Tenant: team-beta\r\n\r\n";
        exchange_raw(&r, req_conflict, strlen(req_conflict), 0u, &resp, NULL);
        CHECK(resp.status == 400, "conflicting X-Tenant-Id + X-TriPi-Tenant rejected 400");
        raw_resp_free(&resp);
    }

    /* 2. Dynamic CORS via r->authz (OPTIONS 204 & 403, GET 200 & 403, dup/trunc Origin 400) */
    {
        const char *opt_allow =
            "OPTIONS /v1/echo HTTP/1.1\r\nHost: localhost\r\n"
            "Origin: https://app.tripi.test\r\n"
            "Access-Control-Request-Method: GET\r\n\r\n";
        RawHttpResp resp;
        exchange_raw(&r, opt_allow, strlen(opt_allow), 0u, &resp, NULL);
        CHECK(resp.status == 204, "allowed OPTIONS -> 204");
        CHECK(strstr(resp.headers, "Access-Control-Allow-Origin: https://app.tripi.test\r\n") != NULL,
              "allowed OPTIONS echoes dynamic ACAO");
        CHECK(strstr(resp.headers, "Vary: Origin\r\n") != NULL, "allowed OPTIONS emits Vary: Origin");
        CHECK(strstr(resp.headers, "Access-Control-Allow-Credentials: true\r\n") != NULL,
              "allowed OPTIONS emits Allow-Credentials");
        CHECK(strstr(resp.headers, "Access-Control-Allow-Origin: *") == NULL, "no wildcard ACAO");
        raw_resp_free(&resp);

        const char *opt_deny =
            "OPTIONS /v1/echo HTTP/1.1\r\nHost: localhost\r\n"
            "Origin: https://evil.example\r\n"
            "Access-Control-Request-Method: GET\r\n\r\n";
        exchange_raw(&r, opt_deny, strlen(opt_deny), 0u, &resp, NULL);
        CHECK(resp.status == 403, "disallowed OPTIONS -> 403");
        CHECK(strstr(resp.headers, "Access-Control-Allow-Origin:") == NULL,
              "denied OPTIONS emits zero ACAO");
        raw_resp_free(&resp);

        const char *get_allow =
            "GET /v1/echo HTTP/1.1\r\nHost: localhost\r\n"
            "Origin: https://app.tripi.test\r\n\r\n";
        exchange_raw(&r, get_allow, strlen(get_allow), 0u, &resp, NULL);
        CHECK(resp.status == 200, "allowed GET with Origin -> 200");
        CHECK(strstr(resp.headers, "Access-Control-Allow-Origin: https://app.tripi.test\r\n") != NULL &&
              strstr(resp.headers, "Vary: Origin\r\n") != NULL &&
              strstr(resp.headers, "Access-Control-Allow-Credentials: true\r\n") != NULL,
              "allowed GET emits dynamic CORS headers");
        raw_resp_free(&resp);

        const char *get_deny =
            "GET /v1/echo HTTP/1.1\r\nHost: localhost\r\n"
            "Origin: https://evil.example\r\n\r\n";
        exchange_raw(&r, get_deny, strlen(get_deny), 0u, &resp, NULL);
        CHECK(resp.status == 403 && strstr(resp.headers, "Access-Control-Allow-Origin:") == NULL,
              "disallowed GET -> 403 with zero ACAO");
        raw_resp_free(&resp);

        const char *dup_origin =
            "GET /v1/echo HTTP/1.1\r\nHost: localhost\r\n"
            "Origin: https://app.tripi.test\r\nOrigin: https://evil.example\r\n\r\n";
        exchange_raw(&r, dup_origin, strlen(dup_origin), 0u, &resp, NULL);
        CHECK(resp.status == 400, "duplicate Origin rejected 400");
        raw_resp_free(&resp);

        char long_orig[320];
        memset(long_orig, 'a', sizeof(long_orig) - 1u);
        memcpy(long_orig, "https://", 8u);
        long_orig[sizeof(long_orig) - 1u] = '\0';
        char trunc_req[512];
        snprintf(trunc_req, sizeof(trunc_req),
                 "GET /v1/echo HTTP/1.1\r\nHost: localhost\r\nOrigin: %s\r\n\r\n", long_orig);
        exchange_raw(&r, trunc_req, strlen(trunc_req), 0u, &resp, NULL);
        CHECK(resp.status == 400, "oversized Origin rejected 400");
        raw_resp_free(&resp);
    }

    /* 3. query_truncated -> 414 URI Too Long */
    {
        char big_q[700];
        memset(big_q, 'q', 600u);
        big_q[600] = '\0';
        char req_q[800];
        snprintf(req_q, sizeof(req_q), "GET /health?x=%s HTTP/1.1\r\nHost: localhost\r\n\r\n", big_q);
        RawHttpResp resp;
        exchange_raw(&r, req_q, strlen(req_q), 0u, &resp, NULL);
        CHECK(resp.status == 414, "truncated query string -> 414 URI Too Long");
        raw_resp_free(&resp);
    }

    /* 4. Header injection hardening in send_json_ex / send_text_ex */
    {
        int sv[2];
        CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0, "socketpair for header injection");
        TriPiHttpConn c;
        CHECK(tripi_http_conn_init(&c, &tp, NULL, sv[0]) == 0, "conn_init");
        CHECK(tripi_http_conn_send_json_ex(&c, 200, "OK", "\r\nX-Inject: 1\r\n", "{}", 2u) == TRIPI_HTTP_SEND_ERR_INVALID,
              "leading CRLF in extra_headers rejected");
        CHECK(tripi_http_conn_send_json_ex(&c, 200, "OK", "X-A: 1\r\n\r\nX-B: 2\r\n", "{}", 2u) == TRIPI_HTTP_SEND_ERR_INVALID,
              "embedded CRLFCRLF in extra_headers rejected");
        CHECK(tripi_http_conn_send_json_ex(&c, 200, "OK", "NotAHeader\r\n", "{}", 2u) == TRIPI_HTTP_SEND_ERR_INVALID,
              "header line missing colon rejected");
        CHECK(tripi_http_conn_send_json_ex(&c, 200, "OK", "X-Bad: a\x07" "b\r\n", "{}", 2u) == TRIPI_HTTP_SEND_ERR_INVALID,
              "CTL in header value rejected");
        CHECK(tripi_http_conn_send_text_ex(&c, 200, "OK\r\nX-Bad: 1", "text/plain", NULL, "hi", 2u) == TRIPI_HTTP_SEND_ERR_INVALID,
              "CRLF in status_text rejected");
        CHECK(tripi_http_conn_send_text_ex(&c, 200, "OK", "text/plain\r\nX-Bad: 1", NULL, "hi", 2u) == TRIPI_HTTP_SEND_ERR_INVALID,
              "CRLF in content_type rejected");
        tripi_http_conn_destroy(&c);
        close(sv[0]);
        close(sv[1]);
    }

    /* 5. Chunked wire-byte & chunk-count caps */
    {
        TriPiHttpParser p;
        tripi_http_parser_init(&p, 8192u);
        const char *hdr = "POST /v1/echo HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r\n";
        size_t cons = 0u;
        CHECK(tripi_http_parser_feed(&p, (const uint8_t *)hdr, strlen(hdr), &cons) == TRIPI_HTTP_PARSE_HEADERS_OK,
              "chunked headers parsed");
        CHECK(tripi_http_parser_begin_body(&p, 1024u) == TRIPI_HTTP_PARSE_NEED_DATA, "begin chunked body");
        /* Flood chunk extensions to exceed cumulative wire-byte cap while keeping decoded body small */
        char small_ext[512];
        small_ext[0] = '1';
        small_ext[1] = ';';
        memset(small_ext + 2, 'z', 480u);
        memcpy(small_ext + 482, "\r\nA\r\n", 5u);
        TriPiHttpParseResult pr = TRIPI_HTTP_PARSE_NEED_DATA;
        for (int i = 0; i < 200; i++) {
            pr = tripi_http_parser_feed(&p, (const uint8_t *)small_ext, 487u, &cons);
            if (pr != TRIPI_HTTP_PARSE_NEED_DATA) break;
        }
        CHECK(pr == TRIPI_HTTP_PARSE_ERROR && p.err_code == TRIPI_HTTP_ERR_PAYLOAD_TOO_LARGE,
              "chunked wire-byte cap rejects bloated chunk extensions with 413");
        tripi_http_parser_free(&p);

        /* Chunk-count cap (> 65536 chunks) rejected even with huge max_body */
        TriPiHttpParser p2;
        tripi_http_parser_init(&p2, 8192u);
        CHECK(tripi_http_parser_feed(&p2, (const uint8_t *)hdr, strlen(hdr), &cons) == TRIPI_HTTP_PARSE_HEADERS_OK,
              "chunk count headers parsed");
        CHECK(tripi_http_parser_begin_body(&p2, 2u * 1024u * 1024u) == TRIPI_HTTP_PARSE_NEED_DATA, "begin p2 body");
        const char *one_c = "1\r\nx\r\n";
        char batch_c[6 * 256];
        for (int i = 0; i < 256; i++) memcpy(batch_c + i * 6, one_c, 6u);
        pr = TRIPI_HTTP_PARSE_NEED_DATA;
        for (int b = 0; b < 300; b++) {
            pr = tripi_http_parser_feed(&p2, (const uint8_t *)batch_c, sizeof(batch_c), &cons);
            if (pr != TRIPI_HTTP_PARSE_NEED_DATA) break;
        }
        CHECK(pr == TRIPI_HTTP_PARSE_ERROR && p2.err_code == TRIPI_HTTP_ERR_PAYLOAD_TOO_LARGE,
              "chunk-count cap (>65536 chunks) rejected with 413");
        tripi_http_parser_free(&p2);
    }

    /* 6. Total response write deadline in tripi_http_conn_write_all() */
    {
        int sv[2];
        CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0, "socketpair for write deadline");
        int small_buf = 4096;
        (void)setsockopt(sv[0], SOL_SOCKET, SO_SNDBUF, &small_buf, sizeof(small_buf));
        (void)setsockopt(sv[1], SOL_SOCKET, SO_RCVBUF, &small_buf, sizeof(small_buf));

        TriPiHttpLimits lim;
        tripi_http_limits_default(&lim);
        lim.write_timeout_ms = 120;
        TriPiHttpConn c;
        CHECK(tripi_http_conn_init(&c, &tp, &lim, sv[0]) == 0, "conn_init for write deadline");
        char *big = (char *)malloc(2u * 1024u * 1024u);
        CHECK(big != NULL, "alloc 2 MiB write buffer");
        memset(big, 'W', 2u * 1024u * 1024u);
        double t0 = tripi_mono_sec();
        int wrc = tripi_http_conn_write_all(&c, big, 2u * 1024u * 1024u);
        double dt_ms = (tripi_mono_sec() - t0) * 1000.0;
        CHECK(wrc == TRIPI_HTTP_SEND_ERR_IO && c.close_reason == TRIPI_HTTP_CLOSE_WRITE_TIMEOUT,
              "stalled write_all fails with WRITE_TIMEOUT");
        CHECK(dt_ms >= 90.0 && dt_ms < 1500.0, "total write deadline bounded");
        free(big);
        tripi_http_conn_destroy(&c);
        close(sv[0]);
        close(sv[1]);
    }

    printf("ok (12) Phase 1.1 hardening (X-TriPi-Tenant, dynamic CORS authz, 414 query, header injection, chunk caps, write deadline)\n");
}

/* ============================================================================
 * Group 13: Phase 4.1 H7 Incremental O(1)-Memory Streaming Body-Sink Routing
 * ============================================================================ */

static uint64_t h7_fnv1a_update(uint64_t h, const uint8_t *p, size_t n) {
    for (size_t i = 0; i < n; i++) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

typedef struct {
    _Atomic int      begin_calls;
    _Atomic int      chunk_calls;
    _Atomic int      finish_calls;
    _Atomic int      abort_calls;
    _Atomic int      last_abort_reason;
    _Atomic int      body_ptr_was_null;
    _Atomic uint64_t last_total_bytes;
    _Atomic uint64_t last_hash;
    bool             reject_on_begin;
    size_t           abort_after_bytes; /* >0: on_chunk sends 507 and returns -1 once reached */
} H7RouteState;

typedef struct {
    uint64_t hash;
    size_t   total;
    int      chunks;
} H7PerReqState;

static int h7_on_begin(TriPiHttpConn *conn, const TriPiHttpReq *req,
                       void *route_ctx, void **out_stream_ctx) {
    H7RouteState *rs = (H7RouteState *)route_ctx;
    atomic_fetch_add(&rs->begin_calls, 1);
    if (req->body != NULL) atomic_store(&rs->body_ptr_was_null, 0);
    if (rs->reject_on_begin) {
        (void)tripi_http_conn_send_json(conn, 507, "Insufficient Storage",
                                        "{\"error\":\"quota_exceeded\"}", 26u);
        return -1;
    }
    H7PerReqState *ps = (H7PerReqState *)calloc(1u, sizeof(H7PerReqState));
    if (!ps) return -1;
    ps->hash = 14695981039346656037ULL;
    *out_stream_ctx = ps;
    return 0;
}

static int h7_on_chunk(TriPiHttpConn *conn, const TriPiHttpReq *req,
                       const uint8_t *data, size_t len,
                       void *route_ctx, void *stream_ctx) {
    H7RouteState  *rs = (H7RouteState *)route_ctx;
    H7PerReqState *ps = (H7PerReqState *)stream_ctx;
    atomic_fetch_add(&rs->chunk_calls, 1);
    if (req->body != NULL) atomic_store(&rs->body_ptr_was_null, 0);
    ps->hash = h7_fnv1a_update(ps->hash, data, len);
    ps->total += len;
    ps->chunks++;
    if (rs->abort_after_bytes > 0u && ps->total >= rs->abort_after_bytes) {
        (void)tripi_http_conn_send_json(conn, 507, "Insufficient Storage",
                                        "{\"error\":\"disk_full\"}", 21u);
        return -1;
    }
    return 0;
}

static void h7_on_finish(TriPiHttpConn *conn, const TriPiHttpReq *req,
                         size_t total_body_bytes,
                         void *route_ctx, void *stream_ctx) {
    H7RouteState  *rs = (H7RouteState *)route_ctx;
    H7PerReqState *ps = (H7PerReqState *)stream_ctx;
    atomic_fetch_add(&rs->finish_calls, 1);
    if (req->body != NULL) atomic_store(&rs->body_ptr_was_null, 0);
    CHECK(ps->total == total_body_bytes, "H7 finish total_body_bytes matches summed chunks");
    atomic_store(&rs->last_total_bytes, (uint64_t)total_body_bytes);
    atomic_store(&rs->last_hash, ps->hash);
    char body[128];
    int bl = snprintf(body, sizeof(body), "{\"bytes\":%zu,\"hash\":\"%016llx\"}",
                      total_body_bytes, (unsigned long long)ps->hash);
    (void)tripi_http_conn_send_json(conn, 200, "OK", body, (size_t)bl);
    free(ps);
}

static void h7_on_abort(TriPiHttpConn *conn, const TriPiHttpReq *req,
                        TriPiHttpStreamAbortReason reason,
                        void *route_ctx, void *stream_ctx) {
    (void)conn;
    (void)req;
    H7RouteState  *rs = (H7RouteState *)route_ctx;
    H7PerReqState *ps = (H7PerReqState *)stream_ctx;
    atomic_fetch_add(&rs->abort_calls, 1);
    atomic_store(&rs->last_abort_reason, (int)reason);
    free(ps);
}

static void h7_reset_state(H7RouteState *rs) {
    atomic_store(&rs->begin_calls, 0);
    atomic_store(&rs->chunk_calls, 0);
    atomic_store(&rs->finish_calls, 0);
    atomic_store(&rs->abort_calls, 0);
    atomic_store(&rs->last_abort_reason, (int)TRIPI_HTTP_STREAM_ABORT_NONE);
    atomic_store(&rs->body_ptr_was_null, 1);
    atomic_store(&rs->last_total_bytes, 0u);
    atomic_store(&rs->last_hash, 0u);
    rs->reject_on_begin   = false;
    rs->abort_after_bytes = 0u;
}

typedef struct {
    const TriPiHttpRouter *router;
    int                    tid;
} H7TsanArg;

static void *h7_tsan_worker(void *arg) {
    H7TsanArg *wa = (H7TsanArg *)arg;
    for (int iter = 0; iter < 16; iter++) {
        int sv[2];
        CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0, "h7 tsan sp");
        ServeThreadCtx st;
        memset(&st, 0, sizeof(st));
        st.router = wa->router; st.fd = sv[1]; st.idle_stop_efd = -1; st.pool_handle.slot = -1;
        pthread_t th;
        CHECK(pthread_create(&th, NULL, serve_conn_thread, &st) == 0, "h7 tsan th");

        if ((iter + wa->tid) % 3 == 0) {
            /* Fixed Content-Length upload */
            uint8_t payload[8192];
            for (size_t i = 0; i < sizeof(payload); i++) {
                payload[i] = (uint8_t)((i * 31u + (size_t)wa->tid * 7u + (size_t)iter) & 0xFFu);
            }
            uint64_t want = h7_fnv1a_update(14695981039346656037ULL, payload, sizeof(payload));
            char hdr[256];
            int hl = snprintf(hdr, sizeof(hdr),
                "POST /v1/files HTTP/1.1\r\nHost: localhost\r\nContent-Length: %zu\r\n\r\n",
                sizeof(payload));
            CHECK(send_exact(sv[0], hdr, (size_t)hl), "tsan send hdr");
            CHECK(send_exact(sv[0], payload, sizeof(payload)), "tsan send fixed");
            RawHttpResp resp;
            read_all_resp(sv[0], &resp);
            char exp[64];
            snprintf(exp, sizeof(exp), "\"hash\":\"%016llx\"", (unsigned long long)want);
            CHECK(resp.status == 200 && strstr(resp.body, exp) != NULL, "tsan fixed hash match");
            raw_resp_free(&resp);
        } else if ((iter + wa->tid) % 3 == 1) {
            /* Chunked upload */
            const char *req =
                "POST /v1/files HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r\n"
                "5\r\nhello\r\n"
                "6\r\n world\r\n"
                "0\r\n\r\n";
            uint64_t want = h7_fnv1a_update(14695981039346656037ULL, (const uint8_t *)"hello world", 11u);
            CHECK(send_exact(sv[0], req, strlen(req)), "tsan send chunked");
            RawHttpResp resp;
            read_all_resp(sv[0], &resp);
            char exp[64];
            snprintf(exp, sizeof(exp), "\"hash\":\"%016llx\"", (unsigned long long)want);
            CHECK(resp.status == 200 && strstr(resp.body, exp) != NULL, "tsan chunked hash match");
            raw_resp_free(&resp);
        } else {
            /* Aborted mid-body disconnect */
            const char *partial =
                "POST /v1/files HTTP/1.1\r\nHost: localhost\r\nContent-Length: 4096\r\n\r\npartial";
            CHECK(send_exact(sv[0], partial, strlen(partial)), "tsan send partial");
            shutdown(sv[0], SHUT_WR);
            RawHttpResp resp;
            read_all_resp(sv[0], &resp);
            CHECK(resp.status == 400, "tsan partial disconnect -> 400");
            raw_resp_free(&resp);
        }
        close(sv[0]);
        pthread_join(th, NULL);
    }
    return NULL;
}

static void test_h7_streaming_body_sink_routing(void) {
    TriPiHttpTransport tp = { NULL, -1, 4096u, NULL }; /* small default JSON cap = 4 KiB */
    TriPiHttpRouter r;
    tripi_http_router_init(&r, &tp);

    H7RouteState rs_files;
    h7_reset_state(&rs_files);
    TriPiHttpStreamSink sink_files;
    memset(&sink_files, 0, sizeof(sink_files));
    sink_files.on_begin  = h7_on_begin;
    sink_files.on_chunk  = h7_on_chunk;
    sink_files.on_finish = h7_on_finish;
    sink_files.on_abort  = h7_on_abort;

    /* 1. Validation & duplicate/shadow rejection */
    CHECK(tripi_http_router_add_stream(&r, "POST", "/v1/bad", false, 0u, 1024u, NULL, NULL) != 0,
          "NULL sink rejected");
    TriPiHttpStreamSink bad_sink = sink_files;
    bad_sink.on_chunk = NULL;
    CHECK(tripi_http_router_add_stream(&r, "POST", "/v1/bad", false, 0u, 1024u, &bad_sink, NULL) != 0,
          "NULL on_chunk rejected");
    bad_sink = sink_files;
    bad_sink.on_finish = NULL;
    CHECK(tripi_http_router_add_stream(&r, "POST", "/v1/bad", false, 0u, 1024u, &bad_sink, NULL) != 0,
          "NULL on_finish rejected");

    CHECK(tripi_http_router_add_stream(&r, "POST", "/v1/files", false,
                                       TRIPI_HTTP_ROUTE_INFERENCE, 1024u * 1024u,
                                       &sink_files, &rs_files) == 0,
          "register streaming /v1/files (1 MiB cap)");
    CHECK(tripi_http_router_add_stream(&r, "POST", "/v1/files", false,
                                       TRIPI_HTTP_ROUTE_INFERENCE, 1024u * 1024u,
                                       &sink_files, &rs_files) != 0,
          "duplicate streaming route rejected");
    CHECK(tripi_http_router_body_limit(&r, "POST", "/v1/files", 4096u) == 1024u * 1024u,
          "stream route body limit returns per-route cap");
    CHECK(tripi_http_router_add_conn(&r, "GET", "/health", false,
                                     TRIPI_HTTP_ROUTE_PUBLIC, dummy_conn_handler, NULL) == 0,
          "register /health");

    /* Route with tight chunk/wire/timeout caps for deterministic cap & timeout tests */
    H7RouteState rs_tight;
    h7_reset_state(&rs_tight);
    TriPiHttpStreamSink sink_tight = sink_files;
    sink_tight.max_chunks      = 4u;    /* at most 3 data chunks + 1 zero-chunk */
    sink_tight.max_wire_bytes  = 256u;  /* strict wire cap */
    sink_tight.body_timeout_ms = 120;   /* fast body timeout */
    CHECK(tripi_http_router_add_stream(&r, "POST", "/api/blobs/", true,
                                       TRIPI_HTTP_ROUTE_ADMIN, 128u,
                                       &sink_tight, &rs_tight) == 0,
          "register tight streaming /api/blobs/* (128 B cap)");

    /* 2. Large Content-Length (512 KiB > default 4 KiB JSON cap) with Expect: 100-continue in O(1) RAM */
    {
        h7_reset_state(&rs_files);
        size_t total_sz = 512u * 1024u;
        uint8_t *payload = (uint8_t *)malloc(total_sz);
        CHECK(payload != NULL, "alloc 512 KiB test payload");
        for (size_t i = 0; i < total_sz; i++) payload[i] = (uint8_t)((i * 131u + 17u) & 0xFFu);
        uint64_t expect_hash = h7_fnv1a_update(14695981039346656037ULL, payload, total_sz);

        int sv[2];
        CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0, "sp h7 fixed");
        ServeThreadCtx st;
        memset(&st, 0, sizeof(st));
        st.router = &r; st.fd = sv[1]; st.idle_stop_efd = -1; st.pool_handle.slot = -1;
        pthread_t th;
        CHECK(pthread_create(&th, NULL, serve_conn_thread, &st) == 0, "th h7 fixed");

        char hdr[256];
        int hl = snprintf(hdr, sizeof(hdr),
            "POST /v1/files HTTP/1.1\r\n"
            "Host: localhost\r\n"
            "Expect: 100-continue\r\n"
            "Content-Type: application/octet-stream\r\n"
            "Content-Length: %zu\r\n\r\n", total_sz);
        CHECK(send_exact(sv[0], hdr, (size_t)hl), "send headers + 100-continue");

        /* Wait for interim 100 Continue BEFORE sending body */
        char cont[64] = {0};
        size_t cg = 0u;
        while (cg < sizeof(cont) - 1u && strstr(cont, "\r\n\r\n") == NULL) {
            ssize_t n = recv(sv[0], cont + cg, sizeof(cont) - 1u - cg, 0);
            CHECK(n > 0, "recv 100 Continue");
            cg += (size_t)n;
        }
        CHECK(strstr(cont, "HTTP/1.1 100 Continue\r\n\r\n") != NULL, "received 100 Continue after on_begin");

        /* Stream body in 13 KiB chunks (forces multiple rx_buf refills) */
        size_t off = 0u;
        while (off < total_sz) {
            size_t step = (total_sz - off < 13333u) ? (total_sz - off) : 13333u;
            CHECK(send_exact(sv[0], payload + off, step), "send 13 KiB slice");
            off += step;
        }

        RawHttpResp resp;
        read_all_resp(sv[0], &resp);
        close(sv[0]); pthread_join(th, NULL);
        CHECK(resp.status == 200, "512 KiB fixed stream -> 200");
        CHECK(atomic_load(&rs_files.begin_calls) == 1 &&
              atomic_load(&rs_files.chunk_calls) >= 8 &&
              atomic_load(&rs_files.finish_calls) == 1 &&
              atomic_load(&rs_files.abort_calls) == 0,
              "fixed stream callback counts exact");
        CHECK(atomic_load(&rs_files.body_ptr_was_null) == 1, "req->body stayed NULL (O(1) memory)");
        CHECK(atomic_load(&rs_files.last_total_bytes) == total_sz &&
              atomic_load(&rs_files.last_hash) == expect_hash,
              "512 KiB streamed payload hash exact");
        raw_resp_free(&resp);
        free(payload);
    }

    /* 3. Chunked Transfer-Encoding with binary NULs, chunk-ext, and valid trailer (byte-by-byte trickle!) */
    {
        h7_reset_state(&rs_files);
        uint8_t expect_raw[11] = { 'A', 0x00, 'B', '\r', '\n', 'C', 0xFF, 0x00, 'D', 'E', 'F' };
        uint64_t expect_hash = h7_fnv1a_update(14695981039346656037ULL, expect_raw, sizeof(expect_raw));
        uint8_t wire[512];
        size_t wl = 0u;
        const char *h =
            "POST /v1/files HTTP/1.1\r\n"
            "Host: localhost\r\n"
            "Transfer-Encoding: chunked\r\n\r\n"
            "6;ext=val\r\n";
        memcpy(wire + wl, h, strlen(h)); wl += strlen(h);
        memcpy(wire + wl, expect_raw, 6u); wl += 6u;
        const char *m = "\r\n5\r\n";
        memcpy(wire + wl, m, strlen(m)); wl += strlen(m);
        memcpy(wire + wl, expect_raw + 6u, 5u); wl += 5u;
        const char *t = "\r\n0\r\nX-Checksum: ok\r\n\r\n";
        memcpy(wire + wl, t, strlen(t)); wl += strlen(t);

        int sv[2];
        CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0, "sp h7 chunked");
        ServeThreadCtx st;
        memset(&st, 0, sizeof(st));
        st.router = &r; st.fd = sv[1]; st.idle_stop_efd = -1; st.pool_handle.slot = -1;
        pthread_t th;
        CHECK(pthread_create(&th, NULL, serve_conn_thread, &st) == 0, "th h7 chunked");

        for (size_t i = 0; i < wl; i += 3u) {
            size_t step = (wl - i < 3u) ? (wl - i) : 3u;
            CHECK(send_exact(sv[0], wire + i, step), "trickle chunked bytes");
        }
        RawHttpResp resp;
        read_all_resp(sv[0], &resp);
        close(sv[0]); pthread_join(th, NULL);
        CHECK(resp.status == 200, "chunked binary stream -> 200");
        CHECK(atomic_load(&rs_files.begin_calls) == 1 &&
              atomic_load(&rs_files.finish_calls) == 1 &&
              atomic_load(&rs_files.abort_calls) == 0 &&
              atomic_load(&rs_files.body_ptr_was_null) == 1 &&
              atomic_load(&rs_files.last_total_bytes) == sizeof(expect_raw) &&
              atomic_load(&rs_files.last_hash) == expect_hash,
              "chunked binary payload with NULs & trailer streamed bit-exact in O(1) RAM");
        raw_resp_free(&resp);
    }

    /* 4. Pre-flight rejection in on_begin: NO 100 Continue, NO on_chunk, NO on_finish, NO on_abort */
    {
        h7_reset_state(&rs_files);
        rs_files.reject_on_begin = true;
        int sv[2];
        CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0, "sp h7 reject begin");
        ServeThreadCtx st;
        memset(&st, 0, sizeof(st));
        st.router = &r; st.fd = sv[1]; st.idle_stop_efd = -1; st.pool_handle.slot = -1;
        pthread_t th;
        CHECK(pthread_create(&th, NULL, serve_conn_thread, &st) == 0, "th h7 reject begin");
        const char *req =
            "POST /v1/files HTTP/1.1\r\n"
            "Host: localhost\r\n"
            "Expect: 100-continue\r\n"
            "Content-Length: 50000\r\n\r\n";
        CHECK(send_exact(sv[0], req, strlen(req)), "send reject-begin req");
        RawHttpResp resp;
        read_all_resp(sv[0], &resp);
        close(sv[0]); pthread_join(th, NULL);
        CHECK(resp.status == 507 && strstr(resp.headers, "100 Continue") == NULL,
              "on_begin rejection returns 507 without sending 100 Continue");
        CHECK(atomic_load(&rs_files.begin_calls) == 1 &&
              atomic_load(&rs_files.chunk_calls) == 0 &&
              atomic_load(&rs_files.finish_calls) == 0 &&
              atomic_load(&rs_files.abort_calls) == 0,
              "on_begin rejection skips chunk/finish/abort");
        raw_resp_free(&resp);
    }

    /* 5. Per-route max_body_bytes cap: Fixed CL > cap rejected 413 BEFORE on_begin; chunked > cap aborts 413 */
    {
        /* 5a. Fixed CL = 200 > 128 on /api/blobs/sha256:aaa */
        h7_reset_state(&rs_tight);
        int sv[2];
        CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0, "sp h7 cl cap");
        ServeThreadCtx st;
        memset(&st, 0, sizeof(st));
        st.router = &r; st.fd = sv[1]; st.idle_stop_efd = -1; st.pool_handle.slot = -1;
        pthread_t th;
        CHECK(pthread_create(&th, NULL, serve_conn_thread, &st) == 0, "th h7 cl cap");
        const char *req =
            "POST /api/blobs/sha256:aaa HTTP/1.1\r\n"
            "Host: localhost\r\n"
            "Expect: 100-continue\r\n"
            "Content-Length: 200\r\n\r\n";
        CHECK(send_exact(sv[0], req, strlen(req)), "send oversize CL");
        RawHttpResp resp;
        read_all_resp(sv[0], &resp);
        close(sv[0]); pthread_join(th, NULL);
        CHECK(resp.status == 413 && atomic_load(&rs_tight.begin_calls) == 0,
              "oversize Content-Length rejected 413 before on_begin");
        raw_resp_free(&resp);

        /* 5b. Chunked decoded body > 128 B aborts cleanly with PAYLOAD_TOO_LARGE */
        h7_reset_state(&rs_tight);
        CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0, "sp h7 chunked cap");
        memset(&st, 0, sizeof(st));
        st.router = &r; st.fd = sv[1]; st.idle_stop_efd = -1; st.pool_handle.slot = -1;
        CHECK(pthread_create(&th, NULL, serve_conn_thread, &st) == 0, "th h7 chunked cap");
        char req_c[512];
        char block80[81];
        memset(block80, 'Q', 80u); block80[80] = '\0';
        snprintf(req_c, sizeof(req_c),
            "POST /api/blobs/sha256:bbb HTTP/1.1\r\n"
            "Host: localhost\r\n"
            "Transfer-Encoding: chunked\r\n\r\n"
            "50\r\n%s\r\n50\r\n%s\r\n0\r\n\r\n", block80, block80);
        CHECK(send_exact(sv[0], req_c, strlen(req_c)), "send oversize chunked");
        read_all_resp(sv[0], &resp);
        close(sv[0]); pthread_join(th, NULL);
        CHECK(resp.status == 413 &&
              atomic_load(&rs_tight.begin_calls) == 1 &&
              atomic_load(&rs_tight.finish_calls) == 0 &&
              atomic_load(&rs_tight.abort_calls) == 1 &&
              atomic_load(&rs_tight.last_abort_reason) == (int)TRIPI_HTTP_STREAM_ABORT_PAYLOAD_TOO_LARGE,
              "oversize chunked body triggers 413 + on_abort(PAYLOAD_TOO_LARGE)");
        raw_resp_free(&resp);
    }

    /* 6. Chunk-count cap, wire-byte cap, and forbidden trailer on streaming route */
    {
        /* 6a. Exceed max_chunks (4): 4 data chunks + 0-chunk = 5 chunk lines -> 413 */
        h7_reset_state(&rs_tight);
        int sv[2];
        CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0, "sp h7 chunk cnt");
        ServeThreadCtx st;
        memset(&st, 0, sizeof(st));
        st.router = &r; st.fd = sv[1]; st.idle_stop_efd = -1; st.pool_handle.slot = -1;
        pthread_t th;
        CHECK(pthread_create(&th, NULL, serve_conn_thread, &st) == 0, "th h7 chunk cnt");
        const char *req_cnt =
            "POST /api/blobs/sha256:cnt HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r\n"
            "1\r\na\r\n1\r\nb\r\n1\r\nc\r\n1\r\nd\r\n0\r\n\r\n";
        CHECK(send_exact(sv[0], req_cnt, strlen(req_cnt)), "send too many chunks");
        RawHttpResp resp;
        read_all_resp(sv[0], &resp);
        close(sv[0]); pthread_join(th, NULL);
        CHECK(resp.status == 413 &&
              atomic_load(&rs_tight.abort_calls) == 1 &&
              atomic_load(&rs_tight.last_abort_reason) == (int)TRIPI_HTTP_STREAM_ABORT_PAYLOAD_TOO_LARGE,
              "max_chunks cap triggers 413 + on_abort(PAYLOAD_TOO_LARGE)");
        raw_resp_free(&resp);

        /* 6b. Exceed max_wire_bytes (256) with tiny decoded payload (1 byte) via long chunk-ext */
        h7_reset_state(&rs_tight);
        CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0, "sp h7 wire cap");
        memset(&st, 0, sizeof(st));
        st.router = &r; st.fd = sv[1]; st.idle_stop_efd = -1; st.pool_handle.slot = -1;
        CHECK(pthread_create(&th, NULL, serve_conn_thread, &st) == 0, "th h7 wire cap");
        char ext[300];
        memset(ext, 'x', 260u); ext[260] = '\0';
        char req_w[512];
        snprintf(req_w, sizeof(req_w),
            "POST /api/blobs/sha256:wire HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r\n"
            "1;e=%s\r\na\r\n0\r\n\r\n", ext);
        CHECK(send_exact(sv[0], req_w, strlen(req_w)), "send wire bloat");
        read_all_resp(sv[0], &resp);
        close(sv[0]); pthread_join(th, NULL);
        CHECK(resp.status == 413 &&
              atomic_load(&rs_tight.abort_calls) == 1 &&
              atomic_load(&rs_tight.last_abort_reason) == (int)TRIPI_HTTP_STREAM_ABORT_PAYLOAD_TOO_LARGE,
              "max_wire_bytes cap triggers 413 + on_abort(PAYLOAD_TOO_LARGE)");
        raw_resp_free(&resp);

        /* 6c. Forbidden security trailer -> 400 + on_abort(PROTOCOL_ERROR) */
        h7_reset_state(&rs_tight);
        CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0, "sp h7 bad trailer");
        memset(&st, 0, sizeof(st));
        st.router = &r; st.fd = sv[1]; st.idle_stop_efd = -1; st.pool_handle.slot = -1;
        CHECK(pthread_create(&th, NULL, serve_conn_thread, &st) == 0, "th h7 bad trailer");
        const char *req_tr =
            "POST /api/blobs/sha256:tr HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r\n"
            "2\r\nhi\r\n0\r\nAuthorization: Bearer evil\r\n\r\n";
        CHECK(send_exact(sv[0], req_tr, strlen(req_tr)), "send forbidden trailer");
        read_all_resp(sv[0], &resp);
        close(sv[0]); pthread_join(th, NULL);
        CHECK(resp.status == 400 &&
              atomic_load(&rs_tight.finish_calls) == 0 &&
              atomic_load(&rs_tight.abort_calls) == 1 &&
              atomic_load(&rs_tight.last_abort_reason) == (int)TRIPI_HTTP_STREAM_ABORT_PROTOCOL_ERROR,
              "forbidden trailer triggers 400 + on_abort(PROTOCOL_ERROR)");
        raw_resp_free(&resp);
    }

    /* 7. Client disconnect mid-body (chunked EOF) AND body timeout (408) */
    {
        /* 7a. Disconnect mid-chunk */
        h7_reset_state(&rs_tight);
        int sv[2];
        CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0, "sp h7 eof");
        ServeThreadCtx st;
        memset(&st, 0, sizeof(st));
        st.router = &r; st.fd = sv[1]; st.idle_stop_efd = -1; st.pool_handle.slot = -1;
        pthread_t th;
        CHECK(pthread_create(&th, NULL, serve_conn_thread, &st) == 0, "th h7 eof");
        const char *half =
            "POST /api/blobs/sha256:eof HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r\n"
            "a\r\n1234";
        CHECK(send_exact(sv[0], half, strlen(half)), "send half chunk");
        shutdown(sv[0], SHUT_WR);
        RawHttpResp resp;
        read_all_resp(sv[0], &resp);
        close(sv[0]); pthread_join(th, NULL);
        CHECK(resp.status == 400 &&
              atomic_load(&rs_tight.finish_calls) == 0 &&
              atomic_load(&rs_tight.abort_calls) == 1 &&
              atomic_load(&rs_tight.last_abort_reason) == (int)TRIPI_HTTP_STREAM_ABORT_DISCONNECT,
              "mid-chunk disconnect triggers on_abort(DISCONNECT) exactly once");
        raw_resp_free(&resp);

        /* 7b. Body timeout (120 ms per-route deadline) */
        h7_reset_state(&rs_tight);
        CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0, "sp h7 timeout");
        memset(&st, 0, sizeof(st));
        st.router = &r; st.fd = sv[1]; st.idle_stop_efd = -1; st.pool_handle.slot = -1;
        CHECK(pthread_create(&th, NULL, serve_conn_thread, &st) == 0, "th h7 timeout");
        const char *stalled =
            "POST /api/blobs/sha256:to HTTP/1.1\r\nHost: localhost\r\nContent-Length: 64\r\n\r\nabcd";
        CHECK(send_exact(sv[0], stalled, strlen(stalled)), "send stalled stream");
        read_all_resp(sv[0], &resp);
        close(sv[0]); pthread_join(th, NULL);
        CHECK(resp.status == 408 &&
              atomic_load(&rs_tight.finish_calls) == 0 &&
              atomic_load(&rs_tight.abort_calls) == 1 &&
              atomic_load(&rs_tight.last_abort_reason) == (int)TRIPI_HTTP_STREAM_ABORT_TIMEOUT,
              "stalled stream body triggers 408 + on_abort(TIMEOUT)");
        raw_resp_free(&resp);
    }

    /* 8. Sink error mid-body (on_chunk sends 507 and returns -1) -> on_abort(SINK_ERROR), preserves 507 */
    {
        h7_reset_state(&rs_files);
        rs_files.abort_after_bytes = 64u;
        int sv[2];
        CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0, "sp h7 sink err");
        ServeThreadCtx st;
        memset(&st, 0, sizeof(st));
        st.router = &r; st.fd = sv[1]; st.idle_stop_efd = -1; st.pool_handle.slot = -1;
        pthread_t th;
        CHECK(pthread_create(&th, NULL, serve_conn_thread, &st) == 0, "th h7 sink err");
        char req_s[512];
        char body128[129];
        memset(body128, 'M', 128u); body128[128] = '\0';
        snprintf(req_s, sizeof(req_s),
            "POST /v1/files HTTP/1.1\r\nHost: localhost\r\nContent-Length: 128\r\n\r\n%s", body128);
        CHECK(send_exact(sv[0], req_s, strlen(req_s)), "send sink-err body");
        RawHttpResp resp;
        read_all_resp(sv[0], &resp);
        close(sv[0]); pthread_join(th, NULL);
        CHECK(resp.status == 507 && strstr(resp.body, "disk_full") != NULL &&
              atomic_load(&rs_files.finish_calls) == 0 &&
              atomic_load(&rs_files.abort_calls) == 1 &&
              atomic_load(&rs_files.last_abort_reason) == (int)TRIPI_HTTP_STREAM_ABORT_SINK_ERROR,
              "on_chunk failure calls on_abort(SINK_ERROR) and preserves 507 response");
        raw_resp_free(&resp);
    }

    /* 9. Zero-byte streaming request (CL: 0 + empty chunked) & pipelined keep-alive after stream */
    {
        h7_reset_state(&rs_files);
        int sv[2];
        CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0, "sp h7 ka pipe");
        ServeThreadCtx st;
        memset(&st, 0, sizeof(st));
        st.router = &r; st.fd = sv[1]; st.idle_stop_efd = -1; st.pool_handle.slot = -1;
        st.use_cfg = true; tripi_http_server_config_default(&st.cfg); st.cfg.keep_alive_ms = 5000u;
        pthread_t th;
        CHECK(pthread_create(&th, NULL, serve_conn_thread, &st) == 0, "th h7 ka pipe");

        const char *piped =
            "POST /v1/files HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\n\r\n"
            "POST /v1/files HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n"
            "GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n";
        CHECK(send_exact(sv[0], piped, strlen(piped)), "send 3 pipelined reqs incl 0-byte streams");

        RawHttpResp r1, r2, r3;
        CHECK(read_one_framed_resp(sv[0], 2000, &r1) && r1.status == 200 &&
              strstr(r1.body, "\"bytes\":0") != NULL, "pipelined CL:0 stream -> 200 bytes=0");
        CHECK(read_one_framed_resp(sv[0], 2000, &r2) && r2.status == 200 &&
              strstr(r2.body, "\"bytes\":0") != NULL, "pipelined empty chunked stream -> 200 bytes=0");
        CHECK(read_one_framed_resp(sv[0], 2000, &r3) && r3.status == 200,
              "pipelined /health after streams -> 200");
        raw_resp_free(&r1); raw_resp_free(&r2); raw_resp_free(&r3);
        close(sv[0]); pthread_join(th, NULL);
        CHECK(atomic_load(&rs_files.begin_calls) == 2 &&
              atomic_load(&rs_files.chunk_calls) == 0 &&
              atomic_load(&rs_files.finish_calls) == 2 &&
              atomic_load(&rs_files.abort_calls) == 0 &&
              st.requests_handled == 3u,
              "zero-byte + pipelined keep-alive streaming exact");
    }

    /* 10. Multi-threaded TSan stress across shared streaming router */
    {
        h7_reset_state(&rs_files);
        pthread_t threads[4];
        H7TsanArg args[4];
        for (int t = 0; t < 4; t++) {
            args[t].router = &r;
            args[t].tid    = t;
            CHECK(pthread_create(&threads[t], NULL, h7_tsan_worker, &args[t]) == 0, "spawn h7 tsan");
        }
        for (int t = 0; t < 4; t++) pthread_join(threads[t], NULL);
        CHECK(atomic_load(&rs_files.begin_calls) == 64 &&
              atomic_load(&rs_files.finish_calls) + atomic_load(&rs_files.abort_calls) == 64 &&
              atomic_load(&rs_files.body_ptr_was_null) == 1,
              "TSan stress: every begun stream reached exactly one of finish or abort in O(1) RAM");
    }

    CHECK(strcmp(tripi_http_stream_abort_reason_str(TRIPI_HTTP_STREAM_ABORT_TIMEOUT), "timeout") == 0,
          "abort reason string helper");

    printf("ok (13) Phase 4.1 H7 streaming body-sink routing (Content-Length, chunked, O(1) RAM, caps, timeouts, aborts, pipelining, TSan)\n");
}

static void test_s2_protocol_headers_and_error_shapes(void) {
    /* 1. Error shape classification for OpenAI / Ollama / Anthropic / Gemini */
    CHECK(tripi_http_error_shape_for_path("/v1/chat/completions") == TRIPI_HTTP_ERR_SHAPE_OPENAI,
          "openai shape");
    CHECK(tripi_http_error_shape_for_path("/api/chat") == TRIPI_HTTP_ERR_SHAPE_OLLAMA,
          "ollama shape");
    CHECK(tripi_http_error_shape_for_path("/v1/messages") == TRIPI_HTTP_ERR_SHAPE_ANTHROPIC,
          "anthropic messages shape");
    CHECK(tripi_http_error_shape_for_path("/v1/messages/count_tokens") == TRIPI_HTTP_ERR_SHAPE_ANTHROPIC,
          "anthropic count_tokens shape");
    CHECK(tripi_http_error_shape_for_path("/v1beta/models/gemma-4:generateContent") == TRIPI_HTTP_ERR_SHAPE_GEMINI,
          "gemini generateContent shape");

    /* 2. Parser captures x-goog-api-key, anthropic-version, anthropic-beta + dup/trunc + trailer ban */
    {
        TriPiHttpParser p;
        tripi_http_parser_init(&p, 0u);
        const char *raw =
            "POST /v1/messages HTTP/1.1\r\n"
            "Host: localhost\r\n"
            "anthropic-version: 2023-06-01\r\n"
            "anthropic-beta: prompt-caching-2024-07-31\r\n"
            "x-goog-api-key: gk-test-secret-123\r\n"
            "Content-Length: 0\r\n\r\n";
        size_t cons = 0u;
        TriPiHttpParseResult pr = tripi_http_parser_feed(&p, (const uint8_t *)raw, strlen(raw), &cons);
        CHECK(pr == TRIPI_HTTP_PARSE_HEADERS_OK, "S2 parse protocol headers");
        CHECK(p.req.has_anthropic_version_hdr && !p.req.anthropic_version_hdr_dup &&
              strcmp(p.req.anthropic_version_hdr, "2023-06-01") == 0, "S2 anthropic-version captured");
        CHECK(p.req.has_anthropic_beta_hdr && !p.req.anthropic_beta_hdr_dup &&
              strcmp(p.req.anthropic_beta_hdr, "prompt-caching-2024-07-31") == 0, "S2 anthropic-beta captured");
        CHECK(p.req.has_goog_api_key_hdr && !p.req.goog_api_key_hdr_dup &&
              strcmp(p.req.goog_api_key_hdr, "gk-test-secret-123") == 0, "S2 x-goog-api-key captured");
        tripi_http_req_free(&p.req);
        CHECK(p.req.goog_api_key_hdr[0] == '\0' && !p.req.has_goog_api_key_hdr &&
              !p.req.has_anthropic_version_hdr && !p.req.has_anthropic_beta_hdr,
              "S2 req_free clears & zeroes protocol headers");
        tripi_http_parser_free(&p);
    }

    /* Duplicate x-goog-api-key and forbidden trailer checks */
    {
        TriPiHttpParser p;
        tripi_http_parser_init(&p, 0u);
        const char *raw =
            "POST /v1beta/models/m:generateContent HTTP/1.1\r\n"
            "Host: localhost\r\n"
            "x-goog-api-key: k1\r\n"
            "x-goog-api-key: k2\r\n"
            "Content-Length: 0\r\n\r\n";
        size_t cons = 0u;
        CHECK(tripi_http_parser_feed(&p, (const uint8_t *)raw, strlen(raw), &cons) == TRIPI_HTTP_PARSE_HEADERS_OK &&
              p.req.has_goog_api_key_hdr && p.req.goog_api_key_hdr_dup,
              "S2 duplicate x-goog-api-key flagged");
        tripi_http_parser_free(&p);

        TriPiHttpParser pt;
        tripi_http_parser_init(&pt, 0u);
        const char *tr =
            "POST /v1beta/models/m:generateContent HTTP/1.1\r\n"
            "Host: localhost\r\n"
            "Transfer-Encoding: chunked\r\n\r\n"
            "0\r\nx-goog-api-key: evil\r\n\r\n";
        size_t c1 = 0u;
        CHECK(tripi_http_parser_feed(&pt, (const uint8_t *)tr, strlen(tr), &c1) == TRIPI_HTTP_PARSE_HEADERS_OK,
              "S2 trailer headers ok");
        CHECK(tripi_http_parser_begin_body(&pt, 1024u) == TRIPI_HTTP_PARSE_NEED_DATA, "S2 begin chunked");
        size_t c2 = 0u;
        CHECK(tripi_http_parser_feed(&pt, (const uint8_t *)tr + c1, strlen(tr) - c1, &c2) == TRIPI_HTTP_PARSE_ERROR &&
              pt.err_code == TRIPI_HTTP_ERR_FORBIDDEN_TRAILER,
              "S2 x-goog-api-key forbidden in chunked trailer");
        tripi_http_parser_free(&pt);
    }

    /* 3. Pre-body 401 & 413 errors emit Anthropic & Gemini JSON envelopes */
    {
        AuthTestCtx ac;
        memset(&ac, 0, sizeof(ac));
        TriPiHttpTransport tp = { NULL, -1, 64u, "secret-key" };
        TriPiHttpRouter r;
        tripi_http_router_init(&r, &tp);
        CHECK(tripi_http_router_add_conn(&r, "POST", "/v1/messages", false,
                                         TRIPI_HTTP_ROUTE_INFERENCE, auth_echo_handler, &ac) == 0, "add /v1/messages");
        CHECK(tripi_http_router_add_conn(&r, "POST", "/v1beta/models/", true,
                                         TRIPI_HTTP_ROUTE_INFERENCE, auth_echo_handler, &ac) == 0, "add /v1beta/models/");

        RawHttpResp resp;
        const char *q1 = "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\n\r\n{}";
        exchange_raw(&r, q1, strlen(q1), 0u, &resp, NULL);
        CHECK(resp.status == 401 &&
              strstr(resp.body, "\"type\":\"error\"") != NULL &&
              strstr(resp.body, "\"authentication_error\"") != NULL,
              "S2 pre-body 401 on /v1/messages emits Anthropic envelope");
        raw_resp_free(&resp);

        const char *q2 = "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nX-API-Key: secret-key\r\n"
                         "Content-Length: 1024\r\n\r\n";
        exchange_raw(&r, q2, strlen(q2), 0u, &resp, NULL);
        CHECK(resp.status == 413 &&
              strstr(resp.body, "\"type\":\"error\"") != NULL &&
              strstr(resp.body, "\"request_too_large\"") != NULL,
              "S2 pre-body 413 on /v1/messages emits Anthropic envelope");
        raw_resp_free(&resp);

        const char *q3 = "POST /v1beta/models/g4:generateContent HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\n\r\n{}";
        exchange_raw(&r, q3, strlen(q3), 0u, &resp, NULL);
        CHECK(resp.status == 401 &&
              strstr(resp.body, "\"code\":401") != NULL &&
              strstr(resp.body, "\"status\":\"UNAUTHENTICATED\"") != NULL,
              "S2 pre-body 401 on /v1beta/models/* emits Gemini envelope");
        raw_resp_free(&resp);

        const char *q4 = "POST /v1beta/models/g4:generateContent HTTP/1.1\r\nHost: localhost\r\n"
                         "x-goog-api-key: secret-key\r\nContent-Length: 2\r\n\r\n{}";
        exchange_raw(&r, q4, strlen(q4), 0u, &resp, NULL);
        CHECK(resp.status == 200 && ac.handler_hits == 1,
              "S2 legacy_authz_check accepts x-goog-api-key on /v1beta/models/*");
        raw_resp_free(&resp);
    }

    printf("ok (14) S2 protocol headers (x-goog-api-key, anthropic-version/beta) & Anthropic/Gemini pre-body error envelopes\n");
}

int main(void) {
    signal(SIGPIPE, SIG_IGN);
    test_pure_validators_and_logs();
    test_incremental_parser_and_malformed();
    test_route_registration_checks();
    test_prebody_auth_request_id_and_logs();
    test_conn_streams_guard_writes_and_deadlines();
    test_cleanup_hooks_exactly_once();
    test_chunked_bodies_and_100_continue();
    test_persistent_1000_isolation_and_pipelining();
    test_keepalive_off_vs_on_drain_and_streams();
    test_idle_eviction_and_fd_ownership_races();
    test_binary_mkkv_headers_and_body();
    test_phase1_http_hardening();
    test_h7_streaming_body_sink_routing();
    test_s2_protocol_headers_and_error_shapes();
    printf("ALL PASS (test_http_framing_unit: 14 groups)\n");
    return 0;
}
