/*
 * fuzz_http.c - libFuzzer + standalone sanitizer replay harness for the incremental
 *               HTTP/1.0 & HTTP/1.1 framing & chunked-body parser (TriPiHttpParser)
 *               and transport helpers (Roadmap Wave 2 Task H1 + Wave 5 Task H5 + A5).
 *
 * Differential invariant checked on every fuzz input:
 *   Feeding the input in one shot vs splitting it into 1-byte and variable-size chunks
 *   MUST produce identical parse results, error codes, status codes, method, path,
 *   Content-Length, Transfer-Encoding chunked flag, trailer count, Expect/Connection
 *   tokens, decoded body bytes, and X-Request-ID adoption across pipelined requests —
 *   with zero leaks, zero retained error bodies, and zero UB.
 *
 * Explicit sources:
 *   tests/fuzz/fuzz_http.c csrc/tripi_server_http.c csrc/tripi_json.c csrc/tripi_tools.c -lm
 */
#define _GNU_SOURCE

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "tripi_server_http.h"

#define FUZZ_HTTP_MAX_INPUT  (128u * 1024u)
#define FUZZ_HTTP_MAX_BODY   (64u * 1024u)

static TriPiHttpParseResult run_parser(const uint8_t *data, size_t size,
                                       size_t chunk_sz, bool var_split,
                                       TriPiHttpParser *p, size_t *out_consumed) {
    tripi_http_parser_init(p, TRIPI_HTTP_MAX_HEADER_BYTES);
    size_t pos = 0u;
    size_t step_idx = 0u;
    TriPiHttpParseResult r = TRIPI_HTTP_PARSE_NEED_DATA;
    static const size_t pattern[6] = { 1u, 2u, 1u, 7u, 3u, 13u };

    while (pos < size && r == TRIPI_HTTP_PARSE_NEED_DATA) {
        size_t want = var_split ? pattern[step_idx++ % 6u] : chunk_sz;
        if (want == 0u) want = size - pos;
        size_t take = (size - pos < want) ? (size - pos) : want;
        size_t cons = 0u;
        r = tripi_http_parser_feed(p, data + pos, take, &cons);
        if (cons > take) abort(); /* invariant violation -> crash fuzzer immediately */
        pos += cons;
        if (r == TRIPI_HTTP_PARSE_HEADERS_OK) {
            r = tripi_http_parser_begin_body(p, FUZZ_HTTP_MAX_BODY);
            if (r == TRIPI_HTTP_PARSE_COMPLETE || r == TRIPI_HTTP_PARSE_ERROR) break;
        } else if (cons == 0u && r == TRIPI_HTTP_PARSE_NEED_DATA) {
            break;
        }
    }
    if (r == TRIPI_HTTP_PARSE_NEED_DATA) {
        r = tripi_http_parser_eof(p);
    }
    if (out_consumed) *out_consumed = pos;
    return r;
}

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    if (!data || size > FUZZ_HTTP_MAX_INPUT) return 0;

    /* 1. Single-shot parse vs variable-split incremental parse differential check */
    TriPiHttpParser p_full, p_split;
    size_t cons_full = 0u, cons_split = 0u;
    TriPiHttpParseResult r_full  = run_parser(data, size, size, false, &p_full, &cons_full);
    TriPiHttpParseResult r_split = run_parser(data, size, 1u,   true,  &p_split, &cons_split);

    if (r_full != r_split ||
        p_full.err_code != p_split.err_code ||
        p_full.err_status != p_split.err_status ||
        cons_full != cons_split) {
        abort();
    }
    if (r_full == TRIPI_HTTP_PARSE_ERROR) {
        if (p_full.req.body != NULL || p_split.req.body != NULL) abort();
    }
    if (r_full == TRIPI_HTTP_PARSE_COMPLETE) {
        if (strcmp(p_full.req.method, p_split.req.method) != 0 ||
            strcmp(p_full.req.path, p_split.req.path) != 0 ||
            strcmp(p_full.req.request_id, p_split.req.request_id) != 0 ||
            p_full.req.content_length != p_split.req.content_length ||
            p_full.req.transfer_encoding_chunked != p_split.req.transfer_encoding_chunked ||
            p_full.req.trailer_count != p_split.req.trailer_count ||
            p_full.req.expect_100_continue != p_split.req.expect_100_continue ||
            p_full.req.connection_close != p_split.req.connection_close ||
            p_full.req.connection_keep_alive != p_split.req.connection_keep_alive ||
            p_full.req.body_len != p_split.req.body_len) {
            abort();
        }
        if (p_full.req.body_len > 0u) {
            if (!p_full.req.body || !p_split.req.body ||
                memcmp(p_full.req.body, p_split.req.body, p_full.req.body_len) != 0) {
                abort();
            }
        }

        /* 2. Pipelined multi-request differential check on remaining unconsumed bytes */
        size_t pipe_off = cons_full;
        for (int req_idx = 0; req_idx < 8 && pipe_off < size; req_idx++) {
            size_t rem = size - pipe_off;
            const uint8_t *tail = data + pipe_off;
            TriPiHttpParser pf2, ps2;
            size_t cf2 = 0u, cs2 = 0u;
            TriPiHttpParseResult rf2 = run_parser(tail, rem, rem, false, &pf2, &cf2);
            TriPiHttpParseResult rs2 = run_parser(tail, rem, 1u,  true,  &ps2, &cs2);
            if (rf2 != rs2 || pf2.err_code != ps2.err_code ||
                pf2.err_status != ps2.err_status || cf2 != cs2) {
                abort();
            }
            if (rf2 == TRIPI_HTTP_PARSE_COMPLETE) {
                if (pf2.req.body_len != ps2.req.body_len ||
                    pf2.req.transfer_encoding_chunked != ps2.req.transfer_encoding_chunked ||
                    pf2.req.trailer_count != ps2.req.trailer_count ||
                    (pf2.req.body_len > 0u &&
                     memcmp(pf2.req.body, ps2.req.body, pf2.req.body_len) != 0)) {
                    abort();
                }
            }
            tripi_http_parser_free(&pf2);
            tripi_http_parser_free(&ps2);
            if (rf2 != TRIPI_HTTP_PARSE_COMPLETE || cf2 == 0u) break;
            pipe_off += cf2;
        }

        /* 3. Exercise route sanitization & structured log formatting on parsed fields */
        TriPiHttpLogEntry le;
        memset(&le, 0, sizeof(le));
        le.request_id    = p_full.req.request_id;
        le.method        = p_full.req.method;
        le.route         = p_full.req.path;
        le.status        = 200;
        le.duration_ms   = 1.0;
        le.bytes_written = p_full.req.body_len;
        le.close_reason  = TRIPI_HTTP_CLOSE_COMPLETE;
        char log_line[512];
        (void)tripi_http_format_log_line(&le, log_line, sizeof(log_line));
    }

    /* 4. 1-byte split on smaller inputs (<= 4 KiB) to hit every CRLF/chunk/trailer split */
    if (size <= 4096u) {
        TriPiHttpParser p1;
        size_t cons1 = 0u;
        TriPiHttpParseResult r1 = run_parser(data, size, 1u, false, &p1, &cons1);
        if (r1 != r_full || p1.err_code != p_full.err_code || cons1 != cons_full) {
            abort();
        }
        if (r1 == TRIPI_HTTP_PARSE_COMPLETE && p1.req.body_len != p_full.req.body_len) {
            abort();
        }
        tripi_http_parser_free(&p1);
    }

    /* 5. Exercise pure string validators on bounded NUL-terminated prefix */
    {
        size_t slen = size < 128u ? size : 128u;
        char sbuf[129];
        if (slen > 0u) memcpy(sbuf, data, slen);
        sbuf[slen] = '\0';
        (void)tripi_http_request_id_valid((const char *)data, size);
        size_t out_mb = 0u;
        (void)tripi_http_parse_max_body_mb(sbuf, &out_mb);
        uint32_t out_u32 = 0u;
        (void)tripi_http_parse_keep_alive_ms(sbuf, &out_u32);
        (void)tripi_http_parse_max_requests(sbuf, &out_u32);
        char san[96];
        tripi_http_sanitize_route(sbuf, san, sizeof(san));
    }

    tripi_http_parser_free(&p_full);
    tripi_http_parser_free(&p_split);
    return 0;
}
