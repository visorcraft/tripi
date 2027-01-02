/*
 * tripi_server_http.c - Pure-C HTTP/1.0 & HTTP/1.1 Transport, Strict Incremental
 *                       Framing & Chunked Body Parser, Persistent Connections,
 *                       Idle Eviction Pool, Pre-Body Auth/Authz, and Checked Dispatch.
 */
#define _GNU_SOURCE

#include "tripi_server_http.h"

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <poll.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include "tripi_json.h"
#include "tripi_time.h"
#include "tripi_tools.h"

/* Internal parser states */
enum {
    PSTATE_REQ_LINE       = 0,
    PSTATE_HEADERS        = 1,
    PSTATE_HEADERS_DONE   = 2,
    PSTATE_BODY           = 3,
    PSTATE_CHUNK_SIZE     = 4,
    PSTATE_CHUNK_DATA     = 5,
    PSTATE_CHUNK_DATA_CR  = 6,
    PSTATE_CHUNK_DATA_LF  = 7,
    PSTATE_CHUNK_TRAILERS = 8,
    PSTATE_DONE           = 9,
    PSTATE_ERROR          = 10,
};

static _Atomic uint64_t        g_req_id_seq      = 0;
static _Thread_local TriPiHttpConn *g_tls_active_conn = NULL;

/* ============================================================================
 * Pure Character / Grammar / Security Helpers
 * ============================================================================ */

static void http_secure_zero(void *p, size_t n) {
    if (!p || n == 0u) return;
    volatile unsigned char *vp = (volatile unsigned char *)p;
    for (size_t i = 0; i < n; i++) vp[i] = 0u;
}

static bool strncaseeq(const char *a, const char *b, size_t n) {
    for (size_t i = 0; i < n; i++) {
        if (tolower((unsigned char)a[i]) != tolower((unsigned char)b[i])) return false;
    }
    return true;
}

static bool ct_streq(const char *a, const char *b) {
    if (!a || !b) return false;
    const volatile unsigned char *va = (const volatile unsigned char *)a;
    const volatile unsigned char *vb = (const volatile unsigned char *)b;
    size_t la = strlen(a);
    size_t lb = strlen(b);
    size_t diff = la ^ lb;
    size_t n = (la > lb) ? la : lb;
    if (n < 320u) n = 320u;
    for (size_t i = 0u; i < n; i++) {
        unsigned char ca = (i < la) ? va[i] : 0u;
        unsigned char cb = (i < lb) ? vb[i] : 0u;
        diff |= (size_t)(ca ^ cb);
    }
    return diff == 0u;
}

/* RFC 9110 §5.6.2 tchar: "!" / "#" / "$" / "%" / "&" / "'" / "*" / "+" / "-" / "." /
 * "^" / "_" / "`" / "|" / "~" / DIGIT / ALPHA */
static bool is_tchar(unsigned char c) {
    if ((c >= '0' && c <= '9') || (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z')) {
        return true;
    }
    switch (c) {
        case '!': case '#': case '$': case '%': case '&': case '\'':
        case '*': case '+': case '-': case '.': case '^': case '_':
        case '`': case '|': case '~':
            return true;
        default:
            return false;
    }
}

/* RFC 9110 §5.5 field-content byte: VCHAR (0x21..0x7E) / obs-text (0x80..0xFF) / SP / HTAB.
 * Explicitly rejects NUL (0x00), all other CTLs (0x01..0x08, 0x0A..0x1F), and DEL (0x7F). */
static bool is_field_value_byte(unsigned char c) {
    if (c == ' ' || c == '\t') return true;
    if (c >= 0x21u && c <= 0x7Eu) return true;
    if (c >= 0x80u) return true;
    return false;
}

/* Validate RFC 9110 Host header value: host[:port] or [ipv6][:port]. */
static bool is_valid_host_value(const char *s, size_t len, bool allow_empty) {
    if (len == 0u) return allow_empty;
    if (len >= 256u) return false;

    size_t pos = 0u;
    if (s[0] == '[') {
        /* IPv6 literal */
        size_t close = 1u;
        while (close < len && s[close] != ']') {
            unsigned char c = (unsigned char)s[close];
            bool ok = ((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') ||
                       (c >= 'A' && c <= 'F') || c == ':' || c == '.');
            if (!ok) return false;
            close++;
        }
        if (close <= 1u || close >= len || s[close] != ']') return false;
        pos = close + 1u;
    } else {
        /* reg-name / IPv4: no whitespace, '/', '?', '#', '@', '\\', CTLs */
        while (pos < len && s[pos] != ':') {
            unsigned char c = (unsigned char)s[pos];
            if (c <= 0x20u || c >= 0x7Fu) return false;
            if (c == '/' || c == '?' || c == '#' || c == '@' || c == '\\' ||
                c == '[' || c == ']') {
                return false;
            }
            pos++;
        }
        if (pos == 0u) return false;
    }

    if (pos == len) return true;
    if (s[pos] != ':') return false;
    pos++;
    if (pos == len) return false; /* trailing ':' with empty port */
    if (len - pos > 5u) return false;
    uint32_t port = 0u;
    for (size_t i = pos; i < len; i++) {
        if (s[i] < '0' || s[i] > '9') return false;
        port = port * 10u + (uint32_t)(s[i] - '0');
    }
    return port <= 65535u;
}

/* RFC 9110 §5.6.4 qdtext: HTAB / SP / 0x21 / 0x23-0x5B / 0x5D-0x7E / obs-text (0x80-0xFF) */
static bool is_qdtext(unsigned char c) {
    if (c == '\t' || c == ' ' || c == 0x21u) return true;
    if (c >= 0x23u && c <= 0x5Bu) return true;
    if (c >= 0x5Du && c <= 0x7Eu) return true;
    if (c >= 0x80u) return true;
    return false;
}

/* RFC 9110 §5.6.4 quoted-pair char after '\': HTAB / SP / VCHAR / obs-text */
static bool is_quoted_pair_char(unsigned char c) {
    return (c == '\t' || c == ' ' || (c >= 0x21u && c <= 0x7Eu) || c >= 0x80u);
}

/* Parse RFC 9110 quoted-string starting at s[*io_pos] == '"'. Advances *io_pos past closing '"'. */
static bool parse_quoted_string(const char *s, size_t len, size_t *io_pos) {
    size_t pos = *io_pos;
    if (pos >= len || s[pos] != '"') return false;
    pos++;
    while (pos < len) {
        unsigned char c = (unsigned char)s[pos];
        if (c == '"') {
            *io_pos = pos + 1u;
            return true;
        }
        if (c == '\\') {
            pos++;
            if (pos >= len || !is_quoted_pair_char((unsigned char)s[pos])) return false;
            pos++;
            continue;
        }
        if (!is_qdtext(c)) return false;
        pos++;
    }
    return false; /* unterminated quoted-string */
}

/* RFC 9110 §6.5.1 + TriPi security/framing trailer denylist.
 * Trailers MUST NEVER alter credentials, tenant identity, host, request ID, or framing. */
static bool is_forbidden_trailer_name(const char *name, size_t len) {
    static const struct {
        const char *hdr;
        size_t      len;
    } k_forbidden[] = {
        { "authorization",                 13u },
        { "x-api-key",                      9u },
        { "x-goog-api-key",                14u },
        { "anthropic-version",             17u },
        { "anthropic-beta",                14u },
        { "host",                           4u },
        { "content-length",                14u },
        { "transfer-encoding",             17u },
        { "x-tripi-tenant",                14u },
        { "x-tripi-model",                 13u },
        { "x-tripi-mkkv-handle",           19u },
        { "x-tenant-id",                   11u },
        { "connection",                    10u },
        { "keep-alive",                    10u },
        { "trailer",                        7u },
        { "te",                             2u },
        { "expect",                         6u },
        { "upgrade",                        7u },
        { "proxy-authenticate",            18u },
        { "proxy-authorization",           19u },
        { "www-authenticate",              16u },
        { "x-request-id",                  12u },
        { "content-type",                  12u },
        { "content-encoding",              16u },
        { "content-range",                 13u },
        { "range",                          5u },
        { "origin",                         6u },
        { "access-control-request-method", 29u },
        { "access-control-request-headers",30u },
    };
    for (size_t i = 0; i < sizeof(k_forbidden) / sizeof(k_forbidden[0]); i++) {
        if (len == k_forbidden[i].len && strncaseeq(name, k_forbidden[i].hdr, len)) {
            return true;
        }
    }
    return false;
}

static int hex_digit_val(unsigned char c) {
    if (c >= '0' && c <= '9') return (int)(c - '0');
    if (c >= 'a' && c <= 'f') return (int)(c - 'a' + 10);
    if (c >= 'A' && c <= 'F') return (int)(c - 'A' + 10);
    return -1;
}

static void parse_connection_tokens(const char *s, size_t len, bool *out_close, bool *out_ka) {
    size_t i = 0u;
    while (i < len) {
        while (i < len && (s[i] == ' ' || s[i] == '\t' || s[i] == ',')) i++;
        size_t start = i;
        while (i < len && s[i] != ',') i++;
        size_t end = i;
        while (end > start && (s[end - 1u] == ' ' || s[end - 1u] == '\t')) end--;
        size_t tlen = end - start;
        if (tlen == 5u && strncaseeq(s + start, "close", 5u)) {
            *out_close = true;
        } else if (tlen == 10u && strncaseeq(s + start, "keep-alive", 10u)) {
            *out_ka = true;
        }
    }
}

static bool is_valid_header_value_line(const char *s) {
    if (!s) return true;
    for (size_t i = 0u; s[i] != '\0'; i++) {
        unsigned char c = (unsigned char)s[i];
        if (!is_field_value_byte(c)) return false;
    }
    return true;
}

/* Validate an extra_headers block strictly as 1+ CRLF-separated "Field-Name: field-value"
 * lines. Rejects leading CRLF, empty lines (\r\n\r\n response splitting), bare CR/LF,
 * bare CTLs, invalid field names, and lines missing ':'. */
static bool is_valid_header_block(const char *s) {
    if (!s || !s[0]) return true;
    size_t pos = 0u;
    while (s[pos] != '\0') {
        size_t line_start = pos;
        /* Field-Name: 1+ RFC 9110 tchar followed immediately by ':' */
        while (s[pos] != '\0' && s[pos] != ':' && s[pos] != '\r' && s[pos] != '\n') {
            if (!is_tchar((unsigned char)s[pos])) return false;
            pos++;
        }
        if (pos == line_start || s[pos] != ':') return false;
        pos++; /* skip ':' */

        /* Field-Value: only RFC 9110 field-value bytes until CRLF or NUL */
        while (s[pos] != '\0' && s[pos] != '\r' && s[pos] != '\n') {
            if (!is_field_value_byte((unsigned char)s[pos])) return false;
            pos++;
        }

        if (s[pos] == '\r') {
            if (s[pos + 1u] != '\n') return false;
            pos += 2u;
        } else if (s[pos] == '\n') {
            return false;
        }
    }
    return true;
}

static bool is_localhost_origin_str(const char *s) {
    if (!s || !s[0]) return false;
    size_t len = strlen(s);
    if (len >= 256u) return false;
    size_t pos = 0u;
    if (len > 7u && memcmp(s, "http://", 7u) == 0) {
        pos = 7u;
    } else if (len > 8u && memcmp(s, "https://", 8u) == 0) {
        pos = 8u;
    } else {
        return false;
    }
    const char *rest = s + pos;
    size_t rlen = len - pos;
    size_t host_len = 0u;
    if (rlen >= 9u && memcmp(rest, "localhost", 9u) == 0 &&
        (rlen == 9u || rest[9] == ':')) {
        host_len = 9u;
    } else if (rlen >= 9u && memcmp(rest, "127.0.0.1", 9u) == 0 &&
               (rlen == 9u || rest[9] == ':')) {
        host_len = 9u;
    } else if (rlen >= 5u && memcmp(rest, "[::1]", 5u) == 0 &&
               (rlen == 5u || rest[5] == ':')) {
        host_len = 5u;
    } else {
        return false;
    }
    if (host_len == rlen) return true;
    size_t pstart = host_len + 1u;
    if (pstart >= rlen || rlen - pstart > 5u) return false;
    uint32_t port = 0u;
    for (size_t i = pstart; i < rlen; i++) {
        if (rest[i] < '0' || rest[i] > '9') return false;
        port = port * 10u + (uint32_t)(rest[i] - '0');
    }
    return (port >= 1u && port <= 65535u);
}

static const char *default_status_text(int status) {
    switch (status) {
        case 100: return "Continue";
        case 200: return "OK";
        case 204: return "No Content";
        case 400: return "Bad Request";
        case 401: return "Unauthorized";
        case 403: return "Forbidden";
        case 404: return "Not Found";
        case 405: return "Method Not Allowed";
        case 408: return "Request Timeout";
        case 409: return "Conflict";
        case 413: return "Payload Too Large";
        case 414: return "URI Too Long";
        case 417: return "Expectation Failed";
        case 429: return "Too Many Requests";
        case 431: return "Request Header Fields Too Large";
        case 500: return "Internal Server Error";
        case 501: return "Not Implemented";
        case 503: return "Service Unavailable";
        case 505: return "HTTP Version Not Supported";
        case 507: return "Insufficient Storage";
        default:  return "Error";
    }
}

/* ============================================================================
 * Public Utilities, Request-ID & Sanitized Logging
 * ============================================================================ */

void tripi_http_req_free(TriPiHttpReq *req) {
    if (!req) return;
    free(req->body);
    req->body     = NULL;
    req->body_len = 0u;
    http_secure_zero(req->auth, sizeof(req->auth));
    http_secure_zero(req->api_key_hdr, sizeof(req->api_key_hdr));
    http_secure_zero(req->goog_api_key_hdr, sizeof(req->goog_api_key_hdr));
    req->has_goog_api_key_hdr         = false;
    req->goog_api_key_hdr_dup         = false;
    req->goog_api_key_hdr_truncated   = false;
    req->anthropic_version_hdr[0]     = '\0';
    req->has_anthropic_version_hdr    = false;
    req->anthropic_version_hdr_dup    = false;
    req->anthropic_version_hdr_truncated = false;
    req->anthropic_beta_hdr[0]        = '\0';
    req->has_anthropic_beta_hdr       = false;
    req->anthropic_beta_hdr_dup       = false;
    req->anthropic_beta_hdr_truncated = false;
    req->query[0]            = '\0';
    req->query_truncated     = false;
    req->model_hdr[0]        = '\0';
    req->has_model_hdr       = false;
    req->model_hdr_dup       = false;
    req->model_hdr_truncated = false;
    req->content_type[0]          = '\0';
    req->has_content_type         = false;
    req->content_type_dup         = false;
    req->content_type_truncated   = false;
    req->mkkv_handle_hdr[0]       = '\0';
    req->has_mkkv_handle_hdr      = false;
    req->mkkv_handle_hdr_dup      = false;
    req->mkkv_handle_hdr_truncated = false;
    req->hybrid_handle_hdr[0]         = '\0';
    req->has_hybrid_handle_hdr        = false;
    req->hybrid_handle_hdr_dup        = false;
    req->hybrid_handle_hdr_truncated  = false;
    req->hybrid_lease_hdr[0]          = '\0';
    req->has_hybrid_lease_hdr         = false;
    req->hybrid_lease_hdr_dup         = false;
    req->hybrid_lease_hdr_truncated   = false;
    req->hybrid_revoke_hdr[0]         = '\0';
    req->has_hybrid_revoke_hdr        = false;
    req->hybrid_revoke_hdr_dup        = false;
    req->hybrid_revoke_hdr_truncated  = false;
    req->hybrid_renew_hdr[0]          = '\0';
    req->has_hybrid_renew_hdr         = false;
    req->hybrid_renew_hdr_dup         = false;
    req->hybrid_renew_hdr_truncated   = false;
    req->origin[0]                    = '\0';
    req->has_origin                   = false;
    req->origin_dup                   = false;
    req->origin_truncated             = false;
    req->cors_req_method[0]           = '\0';
    req->has_cors_req_method          = false;
    req->cors_req_method_dup          = false;
    req->cors_req_headers[0]          = '\0';
    req->has_cors_req_headers         = false;
    req->cors_req_headers_dup         = false;
    req->cors_req_headers_truncated   = false;
}

void tripi_http_limits_default(TriPiHttpLimits *lim) {
    if (!lim) return;
    lim->idle_timeout_ms       = 15000;
    lim->header_timeout_ms     = 15000;
    lim->body_timeout_ms       = 30000;
    lim->write_timeout_ms      = 15000;
    lim->max_header_bytes      = TRIPI_HTTP_MAX_HEADER_BYTES;
    lim->max_conn_buffer_bytes = TRIPI_HTTP_MAX_HEADER_BYTES;
    lim->max_body_bytes        = 0u; /* inherit tp.max_body_bytes or default 32 MiB */
}

void tripi_http_server_config_default(TriPiHttpServerConfig *cfg) {
    if (!cfg) return;
    cfg->keep_alive_ms         = TRIPI_HTTP_DEFAULT_KEEP_ALIVE_MS; /* 0 = OFF by default */
    cfg->max_requests_per_conn = TRIPI_HTTP_DEFAULT_MAX_REQUESTS_PER_CONN;
    cfg->max_conns             = TRIPI_HTTP_DEFAULT_MAX_CONNS;
    cfg->keep_alive_high_water = TRIPI_HTTP_DEFAULT_KEEP_ALIVE_HIGH_WATER;
}

void tripi_http_server_config_sanitize(TriPiHttpServerConfig *cfg) {
    if (!cfg) return;
    if (cfg->keep_alive_ms > TRIPI_HTTP_MAX_KEEP_ALIVE_MS) {
        cfg->keep_alive_ms = TRIPI_HTTP_MAX_KEEP_ALIVE_MS;
    }
    if (cfg->max_requests_per_conn == 0u) {
        cfg->max_requests_per_conn = TRIPI_HTTP_DEFAULT_MAX_REQUESTS_PER_CONN;
    }
    if (cfg->max_requests_per_conn > TRIPI_HTTP_MAX_REQUESTS_PER_CONN) {
        cfg->max_requests_per_conn = TRIPI_HTTP_MAX_REQUESTS_PER_CONN;
    }
    if (cfg->max_conns == 0u) {
        cfg->max_conns = TRIPI_HTTP_DEFAULT_MAX_CONNS;
    }
    if (cfg->max_conns > TRIPI_HTTP_MAX_POOL_CONNS) {
        cfg->max_conns = TRIPI_HTTP_MAX_POOL_CONNS;
    }
    if (cfg->keep_alive_high_water == 0u) {
        uint32_t hw = (cfg->max_conns * 3u) / 4u;
        if (hw == 0u && cfg->max_conns > 1u) hw = 1u;
        cfg->keep_alive_high_water = hw;
    }
    /* High-water mark MUST stay strictly below the connection cap */
    if (cfg->keep_alive_high_water >= cfg->max_conns) {
        cfg->keep_alive_high_water = (cfg->max_conns > 0u) ? (cfg->max_conns - 1u) : 0u;
    }
}

static int parse_strict_u32_range(const char *s, uint32_t min_v, uint32_t max_v, uint32_t *out) {
    if (!s || !s[0] || !out) return -1;
    uint64_t val = 0u;
    for (size_t i = 0; s[i] != '\0'; i++) {
        unsigned char c = (unsigned char)s[i];
        if (c < '0' || c > '9') return -1;
        uint64_t d = (uint64_t)(c - '0');
        if (val > (UINT64_MAX - d) / 10u) return -1;
        val = val * 10u + d;
    }
    if (val < (uint64_t)min_v || val > (uint64_t)max_v) return -1;
    *out = (uint32_t)val;
    return 0;
}

int tripi_http_parse_keep_alive_ms(const char *s, uint32_t *out_ms) {
    return parse_strict_u32_range(s, 0u, TRIPI_HTTP_MAX_KEEP_ALIVE_MS, out_ms);
}

int tripi_http_parse_max_requests(const char *s, uint32_t *out_max) {
    return parse_strict_u32_range(s, TRIPI_HTTP_MIN_MAX_REQUESTS_PER_CONN,
                                  TRIPI_HTTP_MAX_REQUESTS_PER_CONN, out_max);
}

static TriPiHttpLimits sanitize_limits(const TriPiHttpLimits *in, const TriPiHttpTransport *tp) {
    TriPiHttpLimits lim;
    tripi_http_limits_default(&lim);
    if (in) {
        if (in->idle_timeout_ms > 0)       lim.idle_timeout_ms       = in->idle_timeout_ms;
        if (in->header_timeout_ms > 0)     lim.header_timeout_ms     = in->header_timeout_ms;
        if (in->body_timeout_ms > 0)       lim.body_timeout_ms       = in->body_timeout_ms;
        if (in->write_timeout_ms > 0)      lim.write_timeout_ms      = in->write_timeout_ms;
        if (in->max_header_bytes > 0u)     lim.max_header_bytes      = in->max_header_bytes;
        if (in->max_conn_buffer_bytes > 0u) lim.max_conn_buffer_bytes = in->max_conn_buffer_bytes;
        if (in->max_body_bytes > 0u)       lim.max_body_bytes        = in->max_body_bytes;
    }
    /* Strict 64 KiB header ceiling */
    if (lim.max_header_bytes > TRIPI_HTTP_MAX_HEADER_BYTES) {
        lim.max_header_bytes = TRIPI_HTTP_MAX_HEADER_BYTES;
    }
    if (lim.max_conn_buffer_bytes < 4096u) {
        lim.max_conn_buffer_bytes = 4096u;
    }
    if (lim.max_conn_buffer_bytes > 256u * 1024u) {
        lim.max_conn_buffer_bytes = 256u * 1024u;
    }
    if (lim.max_body_bytes == 0u) {
        lim.max_body_bytes = (tp && tp->max_body_bytes > 0u)
                           ? tp->max_body_bytes
                           : TRIPI_HTTP_DEFAULT_MAX_BODY_BYTES;
    }
    return lim;
}

int tripi_http_parse_max_body_mb(const char *s, size_t *out_bytes) {
    if (!s || !s[0] || !out_bytes) return -1;
    uint64_t val = 0u;
    for (size_t i = 0; s[i] != '\0'; i++) {
        unsigned char c = (unsigned char)s[i];
        if (c < '0' || c > '9') return -1;
        uint64_t d = (uint64_t)(c - '0');
        if (val > (UINT64_MAX - d) / 10u) return -1;
        val = val * 10u + d;
    }
    if (val < (uint64_t)TRIPI_HTTP_MAX_BODY_MB_MIN ||
        val > (uint64_t)TRIPI_HTTP_MAX_BODY_MB_MAX) {
        return -1;
    }
    const uint64_t mib = 1024ULL * 1024ULL;
    if (val > (uint64_t)SIZE_MAX / mib) return -1;
    *out_bytes = (size_t)(val * mib);
    return 0;
}

bool tripi_http_request_id_valid(const char *s, size_t len) {
    if (!s || len == 0u || len > TRIPI_HTTP_MAX_REQ_ID_LEN) return false;
    for (size_t i = 0; i < len; i++) {
        unsigned char c = (unsigned char)s[i];
        bool ok = ((c >= 'A' && c <= 'Z') ||
                   (c >= 'a' && c <= 'z') ||
                   (c >= '0' && c <= '9') ||
                   c == '.' || c == '_' || c == '-');
        if (!ok) return false;
    }
    return true;
}

void tripi_http_generate_request_id(char out[TRIPI_HTTP_MAX_REQ_ID_LEN + 1u]) {
    if (!out) return;
    uint64_t seq = atomic_fetch_add_explicit(&g_req_id_seq, 1u, memory_order_relaxed) + 1u;
    unsigned pid = (unsigned)getpid();
    snprintf(out, TRIPI_HTTP_MAX_REQ_ID_LEN + 1u, "req-%08x-%016llx",
             pid, (unsigned long long)seq);
}

TriPiHttpErrorShape tripi_http_error_shape_for_path(const char *path) {
    if (!path) return TRIPI_HTTP_ERR_SHAPE_OPENAI;
    if (strncmp(path, "/api/", 5u) == 0) {
        return TRIPI_HTTP_ERR_SHAPE_OLLAMA;
    }
    if (strcmp(path, "/v1/messages") == 0 ||
        strncmp(path, "/v1/messages/", 13u) == 0) {
        return TRIPI_HTTP_ERR_SHAPE_ANTHROPIC;
    }
    if (strncmp(path, "/v1beta/models/", 15u) == 0) {
        return TRIPI_HTTP_ERR_SHAPE_GEMINI;
    }
    return TRIPI_HTTP_ERR_SHAPE_OPENAI;
}

const char *tripi_http_close_reason_str(TriPiHttpCloseReason reason) {
    switch (reason) {
        case TRIPI_HTTP_CLOSE_NONE:           return "none";
        case TRIPI_HTTP_CLOSE_COMPLETE:       return "complete";
        case TRIPI_HTTP_CLOSE_EOF_IDLE:       return "eof_idle";
        case TRIPI_HTTP_CLOSE_EOF_INCOMPLETE: return "eof_incomplete";
        case TRIPI_HTTP_CLOSE_IDLE_TIMEOUT:   return "idle_timeout";
        case TRIPI_HTTP_CLOSE_HEADER_TIMEOUT: return "header_timeout";
        case TRIPI_HTTP_CLOSE_BODY_TIMEOUT:   return "body_timeout";
        case TRIPI_HTTP_CLOSE_WRITE_TIMEOUT:  return "write_timeout";
        case TRIPI_HTTP_CLOSE_WRITE_ERROR:    return "write_error";
        case TRIPI_HTTP_CLOSE_PROTOCOL_ERROR: return "protocol_error";
        case TRIPI_HTTP_CLOSE_SHUTDOWN:          return "shutdown";
        case TRIPI_HTTP_CLOSE_CANCELLED:         return "cancelled";
        case TRIPI_HTTP_CLOSE_EVICTED:           return "evicted";
        case TRIPI_HTTP_CLOSE_CAPACITY_PRESSURE: return "capacity_pressure";
        case TRIPI_HTTP_CLOSE_MAX_REQUESTS:      return "max_requests";
        default:                                 return "unknown";
    }
}

const char *tripi_http_parse_error_str(TriPiHttpParseError err) {
    switch (err) {
        case TRIPI_HTTP_ERR_NONE:              return "none";
        case TRIPI_HTTP_ERR_BAD_REQUEST:       return "bad_request";
        case TRIPI_HTTP_ERR_BAD_VERSION:       return "bad_version";
        case TRIPI_HTTP_ERR_METHOD_TOO_LONG:   return "method_too_long";
        case TRIPI_HTTP_ERR_URI_TOO_LONG:      return "uri_too_long";
        case TRIPI_HTTP_ERR_HEADERS_TOO_LARGE: return "headers_too_large";
        case TRIPI_HTTP_ERR_PAYLOAD_TOO_LARGE: return "payload_too_large";
        case TRIPI_HTTP_ERR_UNSUPPORTED_TE:    return "unsupported_transfer_encoding";
        case TRIPI_HTTP_ERR_AMBIGUOUS_FRAMING: return "ambiguous_framing";
        case TRIPI_HTTP_ERR_MISSING_HOST:      return "missing_or_invalid_host";
        case TRIPI_HTTP_ERR_DUP_CREDENTIALS:   return "duplicate_or_invalid_credentials";
        case TRIPI_HTTP_ERR_DUP_TENANT:        return "duplicate_or_invalid_tenant";
        case TRIPI_HTTP_ERR_EMBEDDED_NUL:      return "embedded_nul";
        case TRIPI_HTTP_ERR_INCOMPLETE:        return "incomplete_frame";
        case TRIPI_HTTP_ERR_OOM:               return "oom";
        case TRIPI_HTTP_ERR_INVALID_CHUNK:     return "invalid_chunk";
        case TRIPI_HTTP_ERR_FORBIDDEN_TRAILER: return "forbidden_trailer";
        case TRIPI_HTTP_ERR_SINK_ABORT:        return "sink_abort";
        default:                               return "unknown";
    }
}

const char *tripi_http_stream_abort_reason_str(TriPiHttpStreamAbortReason reason) {
    switch (reason) {
        case TRIPI_HTTP_STREAM_ABORT_NONE:              return "none";
        case TRIPI_HTTP_STREAM_ABORT_DISCONNECT:        return "disconnect";
        case TRIPI_HTTP_STREAM_ABORT_TIMEOUT:           return "timeout";
        case TRIPI_HTTP_STREAM_ABORT_SHUTDOWN:          return "shutdown";
        case TRIPI_HTTP_STREAM_ABORT_PAYLOAD_TOO_LARGE: return "payload_too_large";
        case TRIPI_HTTP_STREAM_ABORT_PROTOCOL_ERROR:    return "protocol_error";
        case TRIPI_HTTP_STREAM_ABORT_SINK_ERROR:        return "sink_error";
        case TRIPI_HTTP_STREAM_ABORT_WRITE_ERROR:       return "write_error";
        default:                                        return "unknown";
    }
}

void tripi_http_sanitize_route(const char *path, char *out, size_t out_cap) {
    if (!out || out_cap == 0u) return;
    if (!path || !path[0]) {
        snprintf(out, out_cap, "<invalid>");
        return;
    }
    size_t max_copy = (out_cap > 4u) ? (out_cap - 4u) : (out_cap - 1u);
    if (max_copy > 64u) max_copy = 64u;
    size_t w = 0u;
    bool truncated = false;
    for (size_t i = 0; path[i] != '\0'; i++) {
        if (path[i] == '?') break; /* never log query strings */
        if (w >= max_copy) {
            truncated = true;
            break;
        }
        unsigned char c = (unsigned char)path[i];
        bool safe = ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
                     (c >= '0' && c <= '9') || c == '/' || c == '.' ||
                     c == '_' || c == '-' || c == '*');
        out[w++] = safe ? (char)c : '_';
    }
    if (truncated && w + 3u < out_cap) {
        out[w++] = '.';
        out[w++] = '.';
        out[w++] = '.';
    }
    out[w] = '\0';
}

int tripi_http_format_log_line(const TriPiHttpLogEntry *entry, char *out, size_t out_cap) {
    if (!entry || !out || out_cap < 2u) return -1;
    char safe_method[20];
    size_t mw = 0u;
    if (entry->method && entry->method[0]) {
        for (size_t i = 0; entry->method[i] && mw + 1u < sizeof(safe_method); i++) {
            unsigned char c = (unsigned char)entry->method[i];
            safe_method[mw++] = is_tchar(c) ? (char)c : '_';
        }
    }
    safe_method[mw] = '\0';
    if (mw == 0u) snprintf(safe_method, sizeof(safe_method), "INVALID");

    char safe_route[96];
    tripi_http_sanitize_route(entry->route, safe_route, sizeof(safe_route));

    const char *rid = (entry->request_id &&
                       tripi_http_request_id_valid(entry->request_id, strlen(entry->request_id)))
                    ? entry->request_id : "none";

    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 256u);
    if (!jb.buf) return -1;
    tripi_jb_puts(&jb, "{\"event\":\"http_request\",\"request_id\":");
    tripi_jb_cstr(&jb, rid);
    tripi_jb_puts(&jb, ",\"method\":");
    tripi_jb_cstr(&jb, safe_method);
    tripi_jb_puts(&jb, ",\"route\":");
    tripi_jb_cstr(&jb, safe_route);
    tripi_jb_printf(&jb, ",\"status\":%d", entry->status);
    if (entry->interim_status > 0) {
        tripi_jb_printf(&jb, ",\"interim_status\":%d", entry->interim_status);
    }
    tripi_jb_printf(&jb,
        ",\"duration_ms\":%.3f,\"bytes_written\":%zu,\"write_error\":%s,\"close_reason\":",
        entry->duration_ms >= 0.0 ? entry->duration_ms : 0.0,
        entry->bytes_written,
        entry->write_error ? "true" : "false");
    tripi_jb_cstr(&jb, tripi_http_close_reason_str(entry->close_reason));
    tripi_jb_putc(&jb, '}');

    if (jb.len >= out_cap) {
        tripi_jb_free(&jb);
        return -1;
    }
    memcpy(out, jb.buf, jb.len + 1u);
    int n = (int)jb.len;
    tripi_jb_free(&jb);
    return n;
}

bool tripi_http_is_shutting_down(const TriPiHttpTransport *tp) {
    if (!tp || !tp->shutdown_flag) return false;
    return __atomic_load_n(tp->shutdown_flag, __ATOMIC_ACQUIRE) != 0;
}

/* ============================================================================
 * Pure Incremental HTTP/1.0 & HTTP/1.1 Parser (Zero Socket I/O)
 * ============================================================================ */

static TriPiHttpParseResult parser_fail(TriPiHttpParser *p, TriPiHttpParseError code,
                                        int status, const char *msg) {
    /* Ensure failed parses never retain or leak partial decoded body buffers. */
    if (p->req.body) {
        free(p->req.body);
        p->req.body     = NULL;
        p->req.body_len = 0u;
    }
    p->body_cap   = 0u;
    p->state      = PSTATE_ERROR;
    p->err_code   = code;
    p->err_status = status;
    snprintf(p->err_msg, sizeof(p->err_msg), "%s", msg ? msg : "malformed HTTP request");
    return TRIPI_HTTP_PARSE_ERROR;
}

void tripi_http_parser_init(TriPiHttpParser *p, size_t max_header_bytes) {
    if (!p) return;
    memset(p, 0, sizeof(*p));
    if (max_header_bytes == 0u || max_header_bytes > TRIPI_HTTP_MAX_HEADER_BYTES) {
        max_header_bytes = TRIPI_HTTP_MAX_HEADER_BYTES;
    }
    p->max_header_bytes = max_header_bytes;
    p->state            = PSTATE_REQ_LINE;
}

void tripi_http_parser_reset(TriPiHttpParser *p) {
    if (!p) return;
    size_t max_hdr = p->max_header_bytes;
    char  *lbuf    = p->line_buf;
    size_t lcap    = p->line_cap;
    tripi_http_req_free(&p->req);
    memset(p, 0, sizeof(*p));
    p->max_header_bytes = (max_hdr > 0u && max_hdr <= TRIPI_HTTP_MAX_HEADER_BYTES)
                        ? max_hdr : TRIPI_HTTP_MAX_HEADER_BYTES;
    p->line_buf = lbuf;
    p->line_cap = lcap;
    p->state    = PSTATE_REQ_LINE;
}

void tripi_http_parser_free(TriPiHttpParser *p) {
    if (!p) return;
    free(p->line_buf);
    p->line_buf = NULL;
    p->line_cap = 0u;
    p->line_len = 0u;
    tripi_http_req_free(&p->req);
}

static bool parser_line_push_max(TriPiHttpParser *p, uint8_t ch, size_t max_line) {
    if (p->line_len + 1u >= p->line_cap) {
        if (p->line_len >= max_line) return false;
        size_t ncap = p->line_cap ? (p->line_cap * 2u) : 512u;
        if (ncap > max_line + 1u) ncap = max_line + 1u;
        if (ncap <= p->line_len + 1u) return false;
        char *nb = (char *)realloc(p->line_buf, ncap);
        if (!nb) return false;
        p->line_buf = nb;
        p->line_cap = ncap;
    }
    p->line_buf[p->line_len++] = (char)ch;
    return true;
}

static bool parser_line_push(TriPiHttpParser *p, uint8_t ch) {
    size_t max_line = TRIPI_HTTP_MAX_LINE_BYTES;
    if (p->max_header_bytes < max_line) max_line = p->max_header_bytes;
    return parser_line_push_max(p, ch, max_line);
}

/* Strictly parse Transfer-Encoding header field value per RFC 9112 §6.1 & §7.
 * Rejects empty list elements, malformed parameters, parameters on 'chunked',
 * duplicate 'chunked', and non-final 'chunked' with 400 (AMBIGUOUS_FRAMING).
 * Marks unknown valid transfer-codings for 501 (UNSUPPORTED_TE) at end-of-headers. */
static TriPiHttpParseResult parse_transfer_encoding_header(TriPiHttpParser *p,
                                                           const char *val, size_t vlen) {
    if (p->req.has_content_length) {
        return parser_fail(p, TRIPI_HTTP_ERR_AMBIGUOUS_FRAMING, 400,
                           "Transfer-Encoding cannot be combined with Content-Length");
    }
    if (p->req.http_major == 1u && p->req.http_minor == 0u) {
        return parser_fail(p, TRIPI_HTTP_ERR_AMBIGUOUS_FRAMING, 400,
                           "Transfer-Encoding is not permitted in HTTP/1.0");
    }
    if (vlen == 0u) {
        return parser_fail(p, TRIPI_HTTP_ERR_AMBIGUOUS_FRAMING, 400,
                           "empty Transfer-Encoding header");
    }

    size_t pos = 0u;
    int count = 0;
    for (;;) {
        while (pos < vlen && (val[pos] == ' ' || val[pos] == '\t')) pos++;
        if (pos >= vlen) {
            return parser_fail(p, TRIPI_HTTP_ERR_AMBIGUOUS_FRAMING, 400,
                               "malformed Transfer-Encoding header");
        }

        size_t tstart = pos;
        while (pos < vlen && is_tchar((unsigned char)val[pos])) pos++;
        size_t tlen = pos - tstart;
        if (tlen == 0u) {
            return parser_fail(p, TRIPI_HTTP_ERR_AMBIGUOUS_FRAMING, 400,
                               "invalid coding token in Transfer-Encoding header");
        }
        const char *tok = val + tstart;

        bool has_params = false;
        while (pos < vlen) {
            while (pos < vlen && (val[pos] == ' ' || val[pos] == '\t')) pos++;
            if (pos >= vlen || val[pos] == ',') break;
            if (val[pos] != ';') {
                return parser_fail(p, TRIPI_HTTP_ERR_AMBIGUOUS_FRAMING, 400,
                                   "malformed Transfer-Encoding parameter");
            }
            has_params = true;
            pos++; /* consume ';' */
            while (pos < vlen && (val[pos] == ' ' || val[pos] == '\t')) pos++;
            size_t pstart = pos;
            while (pos < vlen && is_tchar((unsigned char)val[pos])) pos++;
            if (pos == pstart) {
                return parser_fail(p, TRIPI_HTTP_ERR_AMBIGUOUS_FRAMING, 400,
                                   "empty parameter name in Transfer-Encoding header");
            }
            while (pos < vlen && (val[pos] == ' ' || val[pos] == '\t')) pos++;
            if (pos >= vlen || val[pos] != '=') {
                return parser_fail(p, TRIPI_HTTP_ERR_AMBIGUOUS_FRAMING, 400,
                                   "missing '=' in Transfer-Encoding parameter");
            }
            pos++; /* consume '=' */
            while (pos < vlen && (val[pos] == ' ' || val[pos] == '\t')) pos++;
            if (pos >= vlen) {
                return parser_fail(p, TRIPI_HTTP_ERR_AMBIGUOUS_FRAMING, 400,
                                   "missing parameter value in Transfer-Encoding header");
            }
            if (val[pos] == '"') {
                if (!parse_quoted_string(val, vlen, &pos)) {
                    return parser_fail(p, TRIPI_HTTP_ERR_AMBIGUOUS_FRAMING, 400,
                                       "malformed quoted parameter in Transfer-Encoding header");
                }
            } else {
                size_t pvstart = pos;
                while (pos < vlen && is_tchar((unsigned char)val[pos])) pos++;
                if (pos == pvstart) {
                    return parser_fail(p, TRIPI_HTTP_ERR_AMBIGUOUS_FRAMING, 400,
                                       "invalid parameter value in Transfer-Encoding header");
                }
            }
        }

        if (tlen == 7u && strncaseeq(tok, "chunked", 7u)) {
            if (has_params) {
                return parser_fail(p, TRIPI_HTTP_ERR_AMBIGUOUS_FRAMING, 400,
                                   "chunked transfer-coding does not accept parameters");
            }
            if (p->te_saw_chunked) {
                return parser_fail(p, TRIPI_HTTP_ERR_AMBIGUOUS_FRAMING, 400,
                                   "duplicate chunked transfer-coding");
            }
            p->te_saw_chunked = true;
        } else {
            if (p->te_saw_chunked) {
                return parser_fail(p, TRIPI_HTTP_ERR_AMBIGUOUS_FRAMING, 400,
                                   "invalid Transfer-Encoding order: chunked must be final");
            }
            p->te_saw_unknown = true;
        }
        count++;

        while (pos < vlen && (val[pos] == ' ' || val[pos] == '\t')) pos++;
        if (pos == vlen) break;
        if (val[pos] != ',') {
            return parser_fail(p, TRIPI_HTTP_ERR_AMBIGUOUS_FRAMING, 400,
                               "malformed Transfer-Encoding separator");
        }
        pos++; /* consume ',' and require another coding */
    }

    if (count == 0) {
        return parser_fail(p, TRIPI_HTTP_ERR_AMBIGUOUS_FRAMING, 400,
                           "empty Transfer-Encoding header");
    }
    p->req.has_transfer_encoding = true;
    return TRIPI_HTTP_PARSE_NEED_DATA;
}

static TriPiHttpParseResult parse_request_line(TriPiHttpParser *p) {
    const char *s   = p->line_buf;
    size_t      len = p->line_len;
    if (!s || len == 0u) {
        return parser_fail(p, TRIPI_HTTP_ERR_BAD_REQUEST, 400, "empty request line");
    }
    if (s[0] == ' ' || s[0] == '\t') {
        return parser_fail(p, TRIPI_HTTP_ERR_BAD_REQUEST, 400, "leading whitespace in request line");
    }

    /* 1. Method token */
    size_t sp1 = 0u;
    while (sp1 < len && s[sp1] != ' ') {
        if (!is_tchar((unsigned char)s[sp1])) {
            return parser_fail(p, TRIPI_HTTP_ERR_BAD_REQUEST, 400, "invalid character in HTTP method");
        }
        sp1++;
    }
    if (sp1 == 0u || sp1 >= len) {
        return parser_fail(p, TRIPI_HTTP_ERR_BAD_REQUEST, 400, "malformed HTTP request line");
    }
    if (sp1 >= sizeof(p->req.method)) {
        return parser_fail(p, TRIPI_HTTP_ERR_METHOD_TOO_LONG, 501, "HTTP method not implemented");
    }
    memcpy(p->req.method, s, sp1);
    p->req.method[sp1] = '\0';

    /* 2. Request target (single SP separator) */
    size_t tstart = sp1 + 1u;
    if (tstart >= len || s[tstart] == ' ') {
        return parser_fail(p, TRIPI_HTTP_ERR_BAD_REQUEST, 400, "empty or extra space before request target");
    }
    size_t sp2 = tstart;
    while (sp2 < len && s[sp2] != ' ') {
        unsigned char c = (unsigned char)s[sp2];
        if (c < 0x21u || c >= 0x7Fu) {
            return parser_fail(p, TRIPI_HTTP_ERR_BAD_REQUEST, 400, "invalid character in request target");
        }
        sp2++;
    }
    if (sp2 >= len) {
        return parser_fail(p, TRIPI_HTTP_ERR_BAD_REQUEST, 400, "missing HTTP version in request line");
    }
    size_t tlen = sp2 - tstart;
    if (tlen > TRIPI_HTTP_MAX_TARGET_BYTES) {
        return parser_fail(p, TRIPI_HTTP_ERR_URI_TOO_LONG, 414, "request URI too long");
    }

    /* Validate target form: origin-form starting with '/' or asterisk-form '*' for OPTIONS */
    const char *tgt = s + tstart;
    bool is_asterisk = (tlen == 1u && tgt[0] == '*');
    if (!is_asterisk && tgt[0] != '/') {
        return parser_fail(p, TRIPI_HTTP_ERR_BAD_REQUEST, 400, "request target must be origin-form starting with '/'");
    }
    if (is_asterisk && strcmp(p->req.method, "OPTIONS") != 0) {
        return parser_fail(p, TRIPI_HTTP_ERR_BAD_REQUEST, 400, "asterisk request target only valid for OPTIONS");
    }

    /* Split path before optional '?' query string (reject '#' fragment in origin-form) */
    size_t path_len = tlen;
    for (size_t i = 0; i < tlen; i++) {
        if (tgt[i] == '#') {
            return parser_fail(p, TRIPI_HTTP_ERR_BAD_REQUEST, 400, "fragment '#' forbidden in request target");
        }
        if (tgt[i] == '?' && path_len == tlen) {
            path_len = i;
        }
    }
    if (path_len == 0u || path_len >= sizeof(p->req.path)) {
        return parser_fail(p, TRIPI_HTTP_ERR_URI_TOO_LONG, 414, "request path too long");
    }
    memcpy(p->req.path, tgt, path_len);
    p->req.path[path_len] = '\0';
    if (path_len < tlen) {
        size_t qlen = tlen - path_len - 1u;
        if (qlen >= sizeof(p->req.query)) {
            p->req.query_truncated = true;
        } else if (qlen > 0u) {
            memcpy(p->req.query, tgt + path_len + 1u, qlen);
            p->req.query[qlen] = '\0';
        }
    }

    /* 3. HTTP-version: exact "HTTP/<DIGIT>.<DIGIT>" with no trailing bytes */
    size_t vstart = sp2 + 1u;
    size_t vlen   = len - vstart;
    const char *vs = s + vstart;
    if (vlen != 8u ||
        memcmp(vs, "HTTP/", 5u) != 0 ||
        vs[5] < '0' || vs[5] > '9' ||
        vs[6] != '.' ||
        vs[7] < '0' || vs[7] > '9') {
        return parser_fail(p, TRIPI_HTTP_ERR_BAD_REQUEST, 400, "malformed HTTP version");
    }
    p->req.http_major = (uint8_t)(vs[5] - '0');
    p->req.http_minor = (uint8_t)(vs[7] - '0');
    if (p->req.http_major != 1u || (p->req.http_minor != 0u && p->req.http_minor != 1u)) {
        return parser_fail(p, TRIPI_HTTP_ERR_BAD_VERSION, 505, "HTTP version not supported");
    }

    p->state = PSTATE_HEADERS;
    return TRIPI_HTTP_PARSE_NEED_DATA;
}

static TriPiHttpParseResult parse_header_line(TriPiHttpParser *p) {
    const char *s   = p->line_buf;
    size_t      len = p->line_len;

    /* Empty line terminates header block */
    if (len == 0u) {
        p->req.header_bytes = p->total_hdr_bytes;
        if (p->dup_req_id) {
            p->req.request_id[0]          = '\0';
            p->req.request_id_from_client = false;
        }
        /* RFC 9112 §3.2: HTTP/1.1 MUST include Host */
        if (p->req.http_major == 1u && p->req.http_minor == 1u && !p->req.has_host) {
            return parser_fail(p, TRIPI_HTTP_ERR_MISSING_HOST, 400,
                               "missing required Host header on HTTP/1.1 request");
        }
        /* RFC 9112 §6.3: Transfer-Encoding + Content-Length is always rejected with 400 */
        if (p->req.has_transfer_encoding && p->req.has_content_length) {
            return parser_fail(p, TRIPI_HTTP_ERR_AMBIGUOUS_FRAMING, 400,
                               "ambiguous request framing: both Transfer-Encoding and Content-Length present");
        }
        /* RFC 9112 §6.1: Transfer-Encoding forbidden in HTTP/1.0 */
        if (p->req.has_transfer_encoding && p->req.http_major == 1u && p->req.http_minor == 0u) {
            return parser_fail(p, TRIPI_HTTP_ERR_AMBIGUOUS_FRAMING, 400,
                               "Transfer-Encoding is not permitted in HTTP/1.0");
        }
        /* Reject unsupported transfer-codings (e.g., gzip, deflate, br) with 501 */
        if (p->req.has_transfer_encoding && p->te_saw_unknown) {
            return parser_fail(p, TRIPI_HTTP_ERR_UNSUPPORTED_TE, 501,
                               "unsupported Transfer-Encoding coding");
        }
        if (p->req.has_transfer_encoding) {
            if (!p->te_saw_chunked) {
                return parser_fail(p, TRIPI_HTTP_ERR_AMBIGUOUS_FRAMING, 400,
                                   "Transfer-Encoding missing final chunked coding");
            }
            p->req.transfer_encoding_chunked = true;
        }
        p->state = PSTATE_HEADERS_DONE;
        return TRIPI_HTTP_PARSE_HEADERS_OK;
    }

    /* Reject obs-fold (RFC 9112 §5.2) */
    if (s[0] == ' ' || s[0] == '\t') {
        return parser_fail(p, TRIPI_HTTP_ERR_BAD_REQUEST, 400, "obsolete header line folding not allowed");
    }

    /* Count header fields */
    if (p->req.header_count >= TRIPI_HTTP_MAX_HEADERS) {
        return parser_fail(p, TRIPI_HTTP_ERR_HEADERS_TOO_LARGE, 431, "too many HTTP header fields");
    }
    p->req.header_count++;

    /* Find ':' and strictly validate field-name (RFC 9110 tchar, no whitespace before ':') */
    size_t colon = 0u;
    while (colon < len && s[colon] != ':') {
        if (!is_tchar((unsigned char)s[colon])) {
            return parser_fail(p, TRIPI_HTTP_ERR_BAD_REQUEST, 400, "invalid HTTP header field name");
        }
        colon++;
    }
    if (colon == 0u || colon >= len) {
        return parser_fail(p, TRIPI_HTTP_ERR_BAD_REQUEST, 400, "malformed HTTP header line");
    }

    /* Trim OWS around field-value and strictly validate field-value bytes */
    size_t vstart = colon + 1u;
    while (vstart < len && (s[vstart] == ' ' || s[vstart] == '\t')) vstart++;
    size_t vend = len;
    while (vend > vstart && (s[vend - 1u] == ' ' || s[vend - 1u] == '\t')) vend--;
    size_t vlen = vend - vstart;
    const char *val = s + vstart;

    for (size_t i = 0; i < vlen; i++) {
        if (!is_field_value_byte((unsigned char)val[i])) {
            return parser_fail(p, TRIPI_HTTP_ERR_BAD_REQUEST, 400, "invalid control character in header value");
        }
    }

    /* Interpret security-sensitive and framing headers */
    if (colon == 4u && strncaseeq(s, "Host", 4u)) {
        bool allow_empty = (p->req.http_major == 1u && p->req.http_minor == 0u);
        if (p->req.has_host || !is_valid_host_value(val, vlen, allow_empty)) {
            return parser_fail(p, TRIPI_HTTP_ERR_MISSING_HOST, 400, "duplicate or invalid Host header");
        }
        p->req.has_host = true;
        if (vlen > 0u) memcpy(p->req.host, val, vlen);
        p->req.host[vlen] = '\0';
    } else if (colon == 14u && strncaseeq(s, "Content-Length", 14u)) {
        if (p->req.has_content_length || p->req.has_transfer_encoding) {
            return parser_fail(p, TRIPI_HTTP_ERR_AMBIGUOUS_FRAMING, 400,
                               "duplicate Content-Length or combined with Transfer-Encoding");
        }
        if (vlen == 0u) {
            return parser_fail(p, TRIPI_HTTP_ERR_AMBIGUOUS_FRAMING, 400, "empty Content-Length header");
        }
        uint64_t cl = 0u;
        for (size_t i = 0; i < vlen; i++) {
            if (val[i] < '0' || val[i] > '9') {
                return parser_fail(p, TRIPI_HTTP_ERR_AMBIGUOUS_FRAMING, 400,
                                   "invalid non-digit Content-Length header");
            }
            uint64_t d = (uint64_t)(val[i] - '0');
            if (cl > (UINT64_MAX - d) / 10u) {
                return parser_fail(p, TRIPI_HTTP_ERR_AMBIGUOUS_FRAMING, 400,
                                   "Content-Length integer overflow");
            }
            cl = cl * 10u + d;
        }
        /* Reject values that cannot safely represent a positive allocation + NUL byte */
        uint64_t max_safe = ((uint64_t)SIZE_MAX - 1u < (uint64_t)INT64_MAX)
                          ? ((uint64_t)SIZE_MAX - 1u) : (uint64_t)INT64_MAX;
        if (cl > max_safe) {
            return parser_fail(p, TRIPI_HTTP_ERR_AMBIGUOUS_FRAMING, 400,
                               "Content-Length integer overflow");
        }
        p->req.has_content_length = true;
        p->req.content_length     = (size_t)cl;
    } else if (colon == 17u && strncaseeq(s, "Transfer-Encoding", 17u)) {
        TriPiHttpParseResult ter = parse_transfer_encoding_header(p, val, vlen);
        if (ter == TRIPI_HTTP_PARSE_ERROR) return ter;
    } else if (colon == 13u && strncaseeq(s, "Authorization", 13u)) {
        if (p->req.has_auth_hdr || p->req.has_api_key_hdr || vlen == 0u || vlen >= sizeof(p->req.auth)) {
            return parser_fail(p, TRIPI_HTTP_ERR_DUP_CREDENTIALS, 400,
                               "invalid, oversized, duplicate, or conflicting Authorization / X-API-Key header");
        }
        p->req.has_auth_hdr = true;
        memcpy(p->req.auth, val, vlen);
        p->req.auth[vlen] = '\0';
    } else if (colon == 9u && strncaseeq(s, "X-API-Key", 9u)) {
        if (p->req.has_api_key_hdr || p->req.has_auth_hdr || vlen == 0u || vlen >= sizeof(p->req.api_key_hdr)) {
            return parser_fail(p, TRIPI_HTTP_ERR_DUP_CREDENTIALS, 400,
                               "invalid, oversized, duplicate, or conflicting Authorization / X-API-Key header");
        }
        p->req.has_api_key_hdr = true;
        memcpy(p->req.api_key_hdr, val, vlen);
        p->req.api_key_hdr[vlen] = '\0';
    } else if (colon == 14u && strncaseeq(s, "x-goog-api-key", 14u)) {
        if (p->req.has_goog_api_key_hdr) {
            p->req.goog_api_key_hdr_dup = true;
        } else {
            p->req.has_goog_api_key_hdr = true;
            if (vlen >= sizeof(p->req.goog_api_key_hdr)) {
                p->req.goog_api_key_hdr_truncated = true;
            } else {
                if (vlen > 0u) memcpy(p->req.goog_api_key_hdr, val, vlen);
                p->req.goog_api_key_hdr[vlen] = '\0';
            }
        }
    } else if (colon == 17u && strncaseeq(s, "anthropic-version", 17u)) {
        if (p->req.has_anthropic_version_hdr) {
            p->req.anthropic_version_hdr_dup = true;
        } else {
            p->req.has_anthropic_version_hdr = true;
            if (vlen >= sizeof(p->req.anthropic_version_hdr)) {
                p->req.anthropic_version_hdr_truncated = true;
            } else {
                if (vlen > 0u) memcpy(p->req.anthropic_version_hdr, val, vlen);
                p->req.anthropic_version_hdr[vlen] = '\0';
            }
        }
    } else if (colon == 14u && strncaseeq(s, "anthropic-beta", 14u)) {
        if (p->req.has_anthropic_beta_hdr) {
            p->req.anthropic_beta_hdr_dup = true;
        } else {
            p->req.has_anthropic_beta_hdr = true;
            if (vlen >= sizeof(p->req.anthropic_beta_hdr)) {
                p->req.anthropic_beta_hdr_truncated = true;
            } else {
                if (vlen > 0u) memcpy(p->req.anthropic_beta_hdr, val, vlen);
                p->req.anthropic_beta_hdr[vlen] = '\0';
            }
        }
    } else if ((colon == 11u && strncaseeq(s, "X-Tenant-Id", 11u)) ||
               (colon == 14u && strncaseeq(s, "X-TriPi-Tenant", 14u))) {
        bool is_tripi_hdr = (colon == 14u);
        if ((is_tripi_hdr && p->seen_x_tripi_tenant) ||
            (!is_tripi_hdr && p->seen_x_tenant_id) ||
            vlen >= sizeof(p->req.tenant_hdr)) {
            return parser_fail(p, TRIPI_HTTP_ERR_DUP_TENANT, 400,
                               "invalid, oversized, or duplicate tenant header");
        }
        if (is_tripi_hdr) p->seen_x_tripi_tenant = true;
        else              p->seen_x_tenant_id    = true;

        if (p->req.has_tenant_hdr) {
            /* Both X-Tenant-Id and X-TriPi-Tenant present: require exact match. */
            if (strlen(p->req.tenant_hdr) != vlen ||
                (vlen > 0u && memcmp(p->req.tenant_hdr, val, vlen) != 0)) {
                return parser_fail(p, TRIPI_HTTP_ERR_DUP_TENANT, 400,
                                   "conflicting X-Tenant-Id and X-TriPi-Tenant headers");
            }
        } else {
            p->req.has_tenant_hdr       = true;
            p->req.tenant_hdr_truncated = false;
            if (vlen > 0u) memcpy(p->req.tenant_hdr, val, vlen);
            p->req.tenant_hdr[vlen] = '\0';
        }
    } else if (colon == 13u && strncaseeq(s, "X-TriPi-Model", 13u)) {
        if (p->req.has_model_hdr) {
            p->req.model_hdr_dup = true;
        } else {
            p->req.has_model_hdr = true;
            if (vlen == 0u || vlen >= sizeof(p->req.model_hdr)) {
                p->req.model_hdr_truncated = true;
            } else {
                memcpy(p->req.model_hdr, val, vlen);
                p->req.model_hdr[vlen] = '\0';
            }
        }
    } else if (colon == 12u && strncaseeq(s, "Content-Type", 12u)) {
        if (p->req.has_content_type) {
            p->req.content_type_dup = true;
        } else {
            p->req.has_content_type = true;
            if (vlen == 0u || vlen >= sizeof(p->req.content_type)) {
                p->req.content_type_truncated = true;
            } else {
                memcpy(p->req.content_type, val, vlen);
                p->req.content_type[vlen] = '\0';
            }
        }
    } else if (colon == 19u && strncaseeq(s, "X-TriPi-Mkkv-Handle", 19u)) {
        if (p->req.has_mkkv_handle_hdr) {
            p->req.mkkv_handle_hdr_dup = true;
        } else {
            p->req.has_mkkv_handle_hdr = true;
            if (vlen == 0u || vlen >= sizeof(p->req.mkkv_handle_hdr)) {
                p->req.mkkv_handle_hdr_truncated = true;
            } else {
                memcpy(p->req.mkkv_handle_hdr, val, vlen);
                p->req.mkkv_handle_hdr[vlen] = '\0';
            }
        }
    } else if (colon == 21u && strncaseeq(s, "X-TriPi-Hybrid-Handle", 21u)) {
        if (p->req.has_hybrid_handle_hdr) {
            p->req.hybrid_handle_hdr_dup = true;
        } else {
            p->req.has_hybrid_handle_hdr = true;
            if (vlen == 0u || vlen >= sizeof(p->req.hybrid_handle_hdr)) {
                p->req.hybrid_handle_hdr_truncated = true;
            } else {
                memcpy(p->req.hybrid_handle_hdr, val, vlen);
                p->req.hybrid_handle_hdr[vlen] = '\0';
            }
        }
    } else if (colon == 20u && strncaseeq(s, "X-TriPi-Hybrid-Lease", 20u)) {
        if (p->req.has_hybrid_lease_hdr) {
            p->req.hybrid_lease_hdr_dup = true;
        } else {
            p->req.has_hybrid_lease_hdr = true;
            if (vlen == 0u || vlen >= sizeof(p->req.hybrid_lease_hdr)) {
                p->req.hybrid_lease_hdr_truncated = true;
            } else {
                memcpy(p->req.hybrid_lease_hdr, val, vlen);
                p->req.hybrid_lease_hdr[vlen] = '\0';
            }
        }
    } else if (colon == 21u && strncaseeq(s, "X-TriPi-Hybrid-Revoke", 21u)) {
        if (p->req.has_hybrid_revoke_hdr) {
            p->req.hybrid_revoke_hdr_dup = true;
        } else {
            p->req.has_hybrid_revoke_hdr = true;
            if (vlen == 0u || vlen >= sizeof(p->req.hybrid_revoke_hdr)) {
                p->req.hybrid_revoke_hdr_truncated = true;
            } else {
                memcpy(p->req.hybrid_revoke_hdr, val, vlen);
                p->req.hybrid_revoke_hdr[vlen] = '\0';
            }
        }
    } else if (colon == 20u && strncaseeq(s, "X-TriPi-Hybrid-Renew", 20u)) {
        if (p->req.has_hybrid_renew_hdr) {
            p->req.hybrid_renew_hdr_dup = true;
        } else {
            p->req.has_hybrid_renew_hdr = true;
            if (vlen == 0u || vlen >= sizeof(p->req.hybrid_renew_hdr)) {
                p->req.hybrid_renew_hdr_truncated = true;
            } else {
                memcpy(p->req.hybrid_renew_hdr, val, vlen);
                p->req.hybrid_renew_hdr[vlen] = '\0';
            }
        }
    } else if (colon == 12u && strncaseeq(s, "X-Request-ID", 12u)) {
        if (p->seen_req_id) {
            p->dup_req_id                 = true;
            p->req.request_id[0]          = '\0';
            p->req.request_id_from_client = false;
        } else {
            p->seen_req_id = true;
            if (tripi_http_request_id_valid(val, vlen)) {
                memcpy(p->req.request_id, val, vlen);
                p->req.request_id[vlen]       = '\0';
                p->req.request_id_from_client = true;
            }
        }
    } else if (colon == 10u && strncaseeq(s, "Connection", 10u)) {
        parse_connection_tokens(val, vlen, &p->req.connection_close, &p->req.connection_keep_alive);
    } else if (colon == 6u && strncaseeq(s, "Expect", 6u)) {
        bool is_100 = (vlen == 12u && strncaseeq(val, "100-continue", 12u));
        if (!p->req.has_expect) {
            p->req.has_expect          = true;
            p->req.expect_100_continue = is_100;
        } else if (!is_100) {
            p->req.expect_100_continue = false;
        }
    } else if (colon == 6u && strncaseeq(s, "Origin", 6u)) {
        if (p->req.has_origin) {
            p->req.origin_dup = true;
        } else {
            p->req.has_origin = true;
            if (vlen == 0u || vlen >= sizeof(p->req.origin)) {
                p->req.origin_truncated = true;
            } else {
                memcpy(p->req.origin, val, vlen);
                p->req.origin[vlen] = '\0';
            }
        }
    } else if (colon == 29u && strncaseeq(s, "Access-Control-Request-Method", 29u)) {
        if (p->req.has_cors_req_method) {
            p->req.cors_req_method_dup = true;
        } else if (vlen < sizeof(p->req.cors_req_method)) {
            p->req.has_cors_req_method = true;
            memcpy(p->req.cors_req_method, val, vlen);
            p->req.cors_req_method[vlen] = '\0';
        } else {
            return parser_fail(p, TRIPI_HTTP_ERR_BAD_REQUEST, 400, "oversized Access-Control-Request-Method");
        }
    } else if (colon == 30u && strncaseeq(s, "Access-Control-Request-Headers", 30u)) {
        if (p->req.has_cors_req_headers) {
            p->req.cors_req_headers_dup = true;
        } else {
            p->req.has_cors_req_headers = true;
            if (vlen >= sizeof(p->req.cors_req_headers)) {
                p->req.cors_req_headers_truncated = true;
            } else {
                memcpy(p->req.cors_req_headers, val, vlen);
                p->req.cors_req_headers[vlen] = '\0';
            }
        }
    }

    return TRIPI_HTTP_PARSE_NEED_DATA;
}

static size_t parser_chunk_wire_cap(const TriPiHttpParser *p) {
    if (p->max_wire_bytes_override > 0u) {
        return p->max_wire_bytes_override;
    }
    size_t overhead = TRIPI_HTTP_MAX_CHUNK_OVERHEAD + (p->max_body_bytes / 8u);
    if (p->max_body_bytes > SIZE_MAX - overhead) return SIZE_MAX;
    return p->max_body_bytes + overhead;
}

/* Strictly parse RFC 9112 §7.1 chunk-size [ chunk-ext ] line.
 * Rejects leading/trailing bare whitespace, non-hex digits, >16 hex digits or integer
 * overflow with 400 (INVALID_CHUNK), malformed chunk-ext syntax with 400 (INVALID_CHUNK),
 * excessive chunk counts / cumulative wire bytes with 413 (PAYLOAD_TOO_LARGE), and
 * cumulative decoded body > max_body_bytes with 413 (PAYLOAD_TOO_LARGE) BEFORE alloc. */
static TriPiHttpParseResult parse_chunk_size_line(TriPiHttpParser *p) {
    const char *s   = p->line_buf;
    size_t      len = p->line_len;
    if (!s || len == 0u) {
        return parser_fail(p, TRIPI_HTTP_ERR_INVALID_CHUNK, 400, "empty chunk size line");
    }
    if (p->chunk_wire_bytes > parser_chunk_wire_cap(p)) {
        return parser_fail(p, TRIPI_HTTP_ERR_PAYLOAD_TOO_LARGE, 413,
                           "chunked request wire size exceeds server limit");
    }
    uint32_t max_chunks = (p->max_chunks_override > 0u)
                        ? p->max_chunks_override
                        : TRIPI_HTTP_MAX_CHUNKS;
    if (p->chunk_count >= max_chunks) {
        return parser_fail(p, TRIPI_HTTP_ERR_PAYLOAD_TOO_LARGE, 413,
                           "chunked request exceeds maximum chunk count");
    }
    p->chunk_count++;

    size_t pos = 0u;
    size_t digits = 0u;
    uint64_t csz = 0u;
    while (pos < len) {
        int hv = hex_digit_val((unsigned char)s[pos]);
        if (hv < 0) break;
        digits++;
        if (digits > TRIPI_HTTP_MAX_CHUNK_HEX_DIGITS) {
            return parser_fail(p, TRIPI_HTTP_ERR_INVALID_CHUNK, 400,
                               "chunk size hex length exceeds bound");
        }
        if (csz > (UINT64_MAX - (uint64_t)hv) / 16u) {
            return parser_fail(p, TRIPI_HTTP_ERR_INVALID_CHUNK, 400,
                               "chunk size integer overflow");
        }
        csz = (csz << 4u) | (uint64_t)hv;
        pos++;
    }
    if (digits == 0u) {
        return parser_fail(p, TRIPI_HTTP_ERR_INVALID_CHUNK, 400,
                           "invalid hex digit in chunk size");
    }

    /* Optional chunk-ext = *( BWS ";" BWS chunk-ext-name [ BWS "=" BWS chunk-ext-val ] ) */
    while (pos < len) {
        size_t ws_start = pos;
        while (pos < len && (s[pos] == ' ' || s[pos] == '\t')) pos++;
        if (pos == len) {
            /* Bare trailing whitespace after chunk-size or chunk-ext with no ';' is invalid */
            if (pos > ws_start) {
                return parser_fail(p, TRIPI_HTTP_ERR_INVALID_CHUNK, 400,
                                   "trailing whitespace in chunk size line");
            }
            break;
        }
        if (s[pos] != ';') {
            return parser_fail(p, TRIPI_HTTP_ERR_INVALID_CHUNK, 400,
                               "unexpected character in chunk size line");
        }
        pos++; /* consume ';' */
        while (pos < len && (s[pos] == ' ' || s[pos] == '\t')) pos++;
        size_t nstart = pos;
        while (pos < len && is_tchar((unsigned char)s[pos])) pos++;
        if (pos == nstart) {
            return parser_fail(p, TRIPI_HTTP_ERR_INVALID_CHUNK, 400,
                               "empty or invalid chunk extension name");
        }
        size_t after_name = pos;
        while (pos < len && (s[pos] == ' ' || s[pos] == '\t')) pos++;
        if (pos < len && s[pos] == '=') {
            pos++; /* consume '=' */
            while (pos < len && (s[pos] == ' ' || s[pos] == '\t')) pos++;
            if (pos >= len) {
                return parser_fail(p, TRIPI_HTTP_ERR_INVALID_CHUNK, 400,
                                   "missing chunk extension value");
            }
            if (s[pos] == '"') {
                if (!parse_quoted_string(s, len, &pos)) {
                    return parser_fail(p, TRIPI_HTTP_ERR_INVALID_CHUNK, 400,
                                       "malformed quoted string in chunk extension");
                }
            } else {
                size_t vstart = pos;
                while (pos < len && is_tchar((unsigned char)s[pos])) pos++;
                if (pos == vstart) {
                    return parser_fail(p, TRIPI_HTTP_ERR_INVALID_CHUNK, 400,
                                       "invalid token value in chunk extension");
                }
            }
        } else if (pos == len && pos > after_name) {
            return parser_fail(p, TRIPI_HTTP_ERR_INVALID_CHUNK, 400,
                               "trailing whitespace in chunk extension");
        } else {
            /* No '='; next non-BWS char must be ';' or end of line (handled on next iteration) */
            if (pos < len && s[pos] != ';') {
                return parser_fail(p, TRIPI_HTTP_ERR_INVALID_CHUNK, 400,
                                   "unexpected character in chunk extension");
            }
        }
    }

    uint64_t max_safe = ((uint64_t)SIZE_MAX - 1u < (uint64_t)INT64_MAX)
                      ? ((uint64_t)SIZE_MAX - 1u) : (uint64_t)INT64_MAX;
    if (csz > max_safe) {
        return parser_fail(p, TRIPI_HTTP_ERR_INVALID_CHUNK, 400,
                           "chunk size integer overflow");
    }

    if (csz == 0u) {
        p->chunk_rem = 0u;
        p->state     = PSTATE_CHUNK_TRAILERS;
        return TRIPI_HTTP_PARSE_NEED_DATA;
    }

    size_t chunk_sz = (size_t)csz;
    if (chunk_sz > p->max_body_bytes ||
        chunk_sz > p->max_body_bytes - p->body_received) {
        return parser_fail(p, TRIPI_HTTP_ERR_PAYLOAD_TOO_LARGE, 413,
                           "chunked request body exceeds server limit");
    }
    size_t new_total = p->body_received + chunk_sz;
    if (p->req.header_bytes > SIZE_MAX - new_total || new_total >= SIZE_MAX - 1u) {
        return parser_fail(p, TRIPI_HTTP_ERR_PAYLOAD_TOO_LARGE, 413,
                           "chunked request size overflows aggregate limit");
    }

    /* Grow decoded body buffer geometrically, strictly capped at max_body_bytes + 1.
     * In H7 streaming mode (p->stream_body == true), skip body allocation completely (O(1) memory). */
    if (!p->stream_body && new_total + 1u > p->body_cap) {
        size_t cap_ceiling = p->max_body_bytes + 1u;
        size_t ncap = p->body_cap ? p->body_cap : 256u;
        while (ncap < new_total + 1u) {
            if (ncap > cap_ceiling / 2u) {
                ncap = cap_ceiling;
                break;
            }
            ncap *= 2u;
        }
        if (ncap < new_total + 1u) ncap = new_total + 1u;
        if (ncap > cap_ceiling)    ncap = cap_ceiling;
        char *nb = (char *)realloc(p->req.body, ncap);
        if (!nb) {
            return parser_fail(p, TRIPI_HTTP_ERR_OOM, 500,
                               "out of memory decoding chunked request body");
        }
        p->req.body = nb;
        p->body_cap = ncap;
    }

    p->chunk_rem = chunk_sz;
    p->state     = PSTATE_CHUNK_DATA;
    return TRIPI_HTTP_PARSE_NEED_DATA;
}

/* Strictly validate a trailer-section line after the terminating 0-size chunk.
 * Enforces bounded trailer count/bytes, RFC 9110 field syntax, and rejects all
 * forbidden security/framing trailers with 400 (never mutating req credentials/framing). */
static TriPiHttpParseResult parse_trailer_line(TriPiHttpParser *p) {
    const char *s   = p->line_buf;
    size_t      len = p->line_len;

    /* Empty CRLF terminates trailer section and completes the chunked body */
    if (len == 0u) {
        if (p->req.body) {
            p->req.body[p->body_received] = '\0';
        }
        p->req.body_len = p->body_received;
        p->state        = PSTATE_DONE;
        return TRIPI_HTTP_PARSE_COMPLETE;
    }

    if (s[0] == ' ' || s[0] == '\t') {
        return parser_fail(p, TRIPI_HTTP_ERR_BAD_REQUEST, 400,
                           "obsolete line folding not allowed in chunked trailer");
    }
    if (p->trailer_count >= TRIPI_HTTP_MAX_TRAILERS) {
        return parser_fail(p, TRIPI_HTTP_ERR_HEADERS_TOO_LARGE, 431,
                           "too many chunked trailer fields");
    }

    size_t colon = 0u;
    while (colon < len && s[colon] != ':') {
        if (!is_tchar((unsigned char)s[colon])) {
            return parser_fail(p, TRIPI_HTTP_ERR_BAD_REQUEST, 400,
                               "invalid chunked trailer field name");
        }
        colon++;
    }
    if (colon == 0u || colon >= len) {
        return parser_fail(p, TRIPI_HTTP_ERR_BAD_REQUEST, 400,
                           "malformed chunked trailer line");
    }

    size_t vstart = colon + 1u;
    while (vstart < len && (s[vstart] == ' ' || s[vstart] == '\t')) vstart++;
    size_t vend = len;
    while (vend > vstart && (s[vend - 1u] == ' ' || s[vend - 1u] == '\t')) vend--;
    for (size_t i = vstart; i < vend; i++) {
        if (!is_field_value_byte((unsigned char)s[i])) {
            return parser_fail(p, TRIPI_HTTP_ERR_BAD_REQUEST, 400,
                               "invalid control character in chunked trailer value");
        }
    }

    if (is_forbidden_trailer_name(s, colon)) {
        return parser_fail(p, TRIPI_HTTP_ERR_FORBIDDEN_TRAILER, 400,
                           "forbidden security or framing header in chunked trailer");
    }

    p->trailer_count++;
    p->req.trailer_count++;
    return TRIPI_HTTP_PARSE_NEED_DATA;
}

TriPiHttpParseResult tripi_http_parser_feed(TriPiHttpParser *p,
                                            const uint8_t *data, size_t len,
                                            size_t *consumed) {
    if (consumed) *consumed = 0u;
    if (!p) return TRIPI_HTTP_PARSE_ERROR;
    if (p->state == PSTATE_ERROR)        return TRIPI_HTTP_PARSE_ERROR;
    if (p->state == PSTATE_DONE)         return TRIPI_HTTP_PARSE_COMPLETE;
    if (p->state == PSTATE_HEADERS_DONE) return TRIPI_HTTP_PARSE_HEADERS_OK;
    if (!data || len == 0u)              return TRIPI_HTTP_PARSE_NEED_DATA;

    /* Fixed-length body phase: copy or stream exact Content-Length bytes, never consuming pipelined bytes */
    if (p->state == PSTATE_BODY) {
        size_t need = p->req.content_length - p->body_received;
        size_t take = (len < need) ? len : need;
        if (take > 0u) {
            if (p->stream_body) {
                if (p->stream_cb && p->stream_cb(data, take, p->stream_ctx) != 0) {
                    p->stream_sink_err = true;
                    if (consumed) *consumed = take;
                    return parser_fail(p, TRIPI_HTTP_ERR_SINK_ABORT, 500,
                                       "streaming request body sink aborted");
                }
            } else if (p->req.body) {
                memcpy(p->req.body + p->body_received, data, take);
            }
            p->body_received += take;
        }
        if (consumed) *consumed = take;
        if (p->body_received == p->req.content_length) {
            if (!p->stream_body && p->req.body) p->req.body[p->req.content_length] = '\0';
            p->req.body_len = p->req.content_length;
            p->state        = PSTATE_DONE;
            return TRIPI_HTTP_PARSE_COMPLETE;
        }
        return TRIPI_HTTP_PARSE_NEED_DATA;
    }

    /* Incremental chunked body phase: handles arbitrary 1..N byte splits across chunk lines,
     * binary chunk-data octets, strict CRLFs, and bounded trailers without over-consuming. */
    if (p->state == PSTATE_CHUNK_SIZE ||
        p->state == PSTATE_CHUNK_DATA ||
        p->state == PSTATE_CHUNK_DATA_CR ||
        p->state == PSTATE_CHUNK_DATA_LF ||
        p->state == PSTATE_CHUNK_TRAILERS) {
        size_t i = 0u;
        size_t max_trailer_bytes = TRIPI_HTTP_MAX_TRAILER_BYTES;
        if (p->max_header_bytes < max_trailer_bytes) max_trailer_bytes = p->max_header_bytes;
        size_t max_wire_bytes = parser_chunk_wire_cap(p);

        while (i < len) {
            if (p->state == PSTATE_CHUNK_DATA) {
                size_t avail = len - i;
                size_t take  = (avail < p->chunk_rem) ? avail : p->chunk_rem;
                if (take > 0u) {
                    if (take > max_wire_bytes || p->chunk_wire_bytes > max_wire_bytes - take) {
                        if (consumed) *consumed = i;
                        return parser_fail(p, TRIPI_HTTP_ERR_PAYLOAD_TOO_LARGE, 413,
                                           "chunked request wire size exceeds server limit");
                    }
                    p->chunk_wire_bytes += take;
                    if (p->stream_body) {
                        if (p->stream_cb && p->stream_cb(data + i, take, p->stream_ctx) != 0) {
                            p->stream_sink_err = true;
                            if (consumed) *consumed = i + take;
                            return parser_fail(p, TRIPI_HTTP_ERR_SINK_ABORT, 500,
                                               "streaming request body sink aborted");
                        }
                    } else if (p->req.body) {
                        memcpy(p->req.body + p->body_received, data + i, take);
                    }
                    p->body_received += take;
                    p->chunk_rem     -= take;
                    i                += take;
                }
                if (p->chunk_rem == 0u) {
                    p->state = PSTATE_CHUNK_DATA_CR;
                }
                continue;
            }

            uint8_t ch = data[i];
            i++;
            if (p->chunk_wire_bytes >= max_wire_bytes) {
                if (consumed) *consumed = i;
                return parser_fail(p, TRIPI_HTTP_ERR_PAYLOAD_TOO_LARGE, 413,
                                   "chunked request wire size exceeds server limit");
            }
            p->chunk_wire_bytes++;

            if (p->state == PSTATE_CHUNK_DATA_CR) {
                if (ch != '\r') {
                    if (consumed) *consumed = i;
                    return parser_fail(p, TRIPI_HTTP_ERR_INVALID_CHUNK, 400,
                                       "missing CR delimiter after chunk data");
                }
                p->state = PSTATE_CHUNK_DATA_LF;
                continue;
            }

            if (p->state == PSTATE_CHUNK_DATA_LF) {
                if (ch != '\n') {
                    if (consumed) *consumed = i;
                    return parser_fail(p, TRIPI_HTTP_ERR_INVALID_CHUNK, 400,
                                       "missing LF delimiter after chunk data");
                }
                p->line_len = 0u;
                p->saw_cr   = false;
                p->state    = PSTATE_CHUNK_SIZE;
                continue;
            }

            /* Line-oriented chunked states: PSTATE_CHUNK_SIZE or PSTATE_CHUNK_TRAILERS */
            if (p->state == PSTATE_CHUNK_TRAILERS) {
                p->trailer_bytes++;
                if (p->trailer_bytes > max_trailer_bytes) {
                    if (consumed) *consumed = i;
                    return parser_fail(p, TRIPI_HTTP_ERR_HEADERS_TOO_LARGE, 431,
                                       "chunked trailer section exceeds server limit");
                }
            }

            if (ch == 0u) {
                if (consumed) *consumed = i;
                return parser_fail(p, TRIPI_HTTP_ERR_EMBEDDED_NUL, 400,
                                   "embedded NUL byte forbidden in chunked framing");
            }

            if (p->saw_cr) {
                p->saw_cr = false;
                if (ch != '\n') {
                    if (consumed) *consumed = i;
                    return parser_fail(p, TRIPI_HTTP_ERR_INVALID_CHUNK, 400,
                                       "bare CR without LF in chunked framing");
                }
                TriPiHttpParseResult r = (p->state == PSTATE_CHUNK_SIZE)
                                       ? parse_chunk_size_line(p)
                                       : parse_trailer_line(p);
                p->line_len = 0u;
                if (r == TRIPI_HTTP_PARSE_ERROR || r == TRIPI_HTTP_PARSE_COMPLETE) {
                    if (consumed) *consumed = i;
                    return r;
                }
                continue;
            }

            if (ch == '\r') {
                p->saw_cr = true;
                continue;
            }
            if (ch == '\n') {
                if (consumed) *consumed = i;
                return parser_fail(p, TRIPI_HTTP_ERR_INVALID_CHUNK, 400,
                                   "bare LF without CR in chunked framing");
            }

            size_t line_lim = (p->state == PSTATE_CHUNK_SIZE)
                            ? TRIPI_HTTP_MAX_CHUNK_LINE_BYTES
                            : max_trailer_bytes;
            if (!parser_line_push_max(p, ch, line_lim)) {
                if (consumed) *consumed = i;
                if (p->state == PSTATE_CHUNK_SIZE) {
                    return parser_fail(p, TRIPI_HTTP_ERR_INVALID_CHUNK, 400,
                                       "chunk size line exceeds server limit");
                }
                return parser_fail(p, TRIPI_HTTP_ERR_HEADERS_TOO_LARGE, 431,
                                   "chunked trailer line exceeds server limit");
            }
        }

        if (consumed) *consumed = i;
        return TRIPI_HTTP_PARSE_NEED_DATA;
    }

    /* Request line & header block phase: strict byte-by-byte CRLF framing */
    size_t i = 0u;
    while (i < len) {
        uint8_t ch = data[i];
        i++;
        p->total_hdr_bytes++;
        if (p->total_hdr_bytes > p->max_header_bytes) {
            if (consumed) *consumed = i;
            if (p->state == PSTATE_REQ_LINE) {
                return parser_fail(p, TRIPI_HTTP_ERR_URI_TOO_LONG, 414, "request line exceeds header ceiling");
            }
            return parser_fail(p, TRIPI_HTTP_ERR_HEADERS_TOO_LARGE, 431,
                               "HTTP headers exceed 64 KiB server limit");
        }

        if (ch == 0u) {
            if (consumed) *consumed = i;
            return parser_fail(p, TRIPI_HTTP_ERR_EMBEDDED_NUL, 400,
                               "embedded NUL byte forbidden in HTTP framing");
        }

        if (p->saw_cr) {
            p->saw_cr = false;
            if (ch != '\n') {
                if (consumed) *consumed = i;
                return parser_fail(p, TRIPI_HTTP_ERR_BAD_REQUEST, 400,
                                   "bare CR without LF in HTTP framing");
            }
            /* Complete CRLF-terminated line */
            TriPiHttpParseResult r = (p->state == PSTATE_REQ_LINE)
                                   ? parse_request_line(p)
                                   : parse_header_line(p);
            p->line_len = 0u;
            if (r == TRIPI_HTTP_PARSE_ERROR || r == TRIPI_HTTP_PARSE_HEADERS_OK) {
                if (consumed) *consumed = i;
                return r;
            }
            continue;
        }

        if (ch == '\r') {
            p->saw_cr = true;
            continue;
        }
        if (ch == '\n') {
            if (consumed) *consumed = i;
            return parser_fail(p, TRIPI_HTTP_ERR_BAD_REQUEST, 400,
                               "bare LF without CR in HTTP framing");
        }

        if (!parser_line_push(p, ch)) {
            if (consumed) *consumed = i;
            if (p->state == PSTATE_REQ_LINE) {
                /* Classify whether method or request target overflowed line ceiling */
                bool saw_sp = (p->line_buf && memchr(p->line_buf, ' ', p->line_len) != NULL);
                if (saw_sp) {
                    return parser_fail(p, TRIPI_HTTP_ERR_URI_TOO_LONG, 414, "request URI too long");
                }
                return parser_fail(p, TRIPI_HTTP_ERR_METHOD_TOO_LONG, 501, "HTTP method too long");
            }
            return parser_fail(p, TRIPI_HTTP_ERR_HEADERS_TOO_LARGE, 431,
                               "HTTP header line exceeds server limit");
        }
    }

    if (consumed) *consumed = i;
    return TRIPI_HTTP_PARSE_NEED_DATA;
}

static TriPiHttpParseResult parser_begin_body_impl(TriPiHttpParser *p,
                                                   size_t max_body_bytes,
                                                   bool stream_body,
                                                   uint32_t max_chunks,
                                                   size_t max_wire_bytes,
                                                   TriPiHttpParserBodyChunkFn on_chunk,
                                                   void *chunk_ctx) {
    if (!p) return TRIPI_HTTP_PARSE_ERROR;
    if (p->state == PSTATE_DONE)  return TRIPI_HTTP_PARSE_COMPLETE;
    if (p->state == PSTATE_ERROR) return TRIPI_HTTP_PARSE_ERROR;
    if (p->state != PSTATE_HEADERS_DONE) {
        return parser_fail(p, TRIPI_HTTP_ERR_BAD_REQUEST, 400, "cannot begin body before headers complete");
    }

    p->max_body_bytes          = max_body_bytes;
    p->stream_body             = stream_body;
    p->stream_sink_err         = false;
    p->max_chunks_override     = max_chunks;
    p->max_wire_bytes_override = max_wire_bytes;
    p->stream_cb               = on_chunk;
    p->stream_ctx              = chunk_ctx;

    if (p->req.transfer_encoding_chunked) {
        p->req.body         = NULL;
        p->req.body_len     = 0u;
        p->body_received    = 0u;
        p->body_cap         = 0u;
        p->chunk_rem        = 0u;
        p->chunk_wire_bytes = 0u;
        p->chunk_count      = 0u;
        p->trailer_bytes    = 0u;
        p->trailer_count    = 0u;
        p->line_len         = 0u;
        p->saw_cr           = false;
        p->state            = PSTATE_CHUNK_SIZE;
        return TRIPI_HTTP_PARSE_NEED_DATA;
    }

    if (p->req.content_length == 0u) {
        p->state = PSTATE_DONE;
        return TRIPI_HTTP_PARSE_COMPLETE;
    }
    if (p->req.content_length > max_body_bytes ||
        p->req.content_length >= SIZE_MAX - 1u) {
        return parser_fail(p, TRIPI_HTTP_ERR_PAYLOAD_TOO_LARGE, 413,
                           "request body exceeds server limit");
    }

    /* Check aggregate header + body overflow */
    if (p->req.header_bytes > SIZE_MAX - p->req.content_length) {
        return parser_fail(p, TRIPI_HTTP_ERR_PAYLOAD_TOO_LARGE, 413,
                           "request size overflows aggregate limit");
    }

    if (stream_body) {
        p->req.body      = NULL;
        p->req.body_len  = 0u;
        p->body_received = 0u;
        p->body_cap      = 0u;
        p->state         = PSTATE_BODY;
        return TRIPI_HTTP_PARSE_NEED_DATA;
    }

    p->req.body = (char *)malloc(p->req.content_length + 1u);
    if (!p->req.body) {
        return parser_fail(p, TRIPI_HTTP_ERR_OOM, 500, "out of memory allocating request body");
    }
    p->req.body[p->req.content_length] = '\0';
    p->req.body_len  = 0u;
    p->body_received = 0u;
    p->body_cap      = p->req.content_length + 1u;
    p->state         = PSTATE_BODY;
    return TRIPI_HTTP_PARSE_NEED_DATA;
}

TriPiHttpParseResult tripi_http_parser_begin_body(TriPiHttpParser *p, size_t max_body_bytes) {
    return parser_begin_body_impl(p, max_body_bytes, false, 0u, 0u, NULL, NULL);
}

TriPiHttpParseResult tripi_http_parser_begin_body_stream(TriPiHttpParser *p,
                                                         size_t max_body_bytes,
                                                         uint32_t max_chunks,
                                                         size_t max_wire_bytes,
                                                         TriPiHttpParserBodyChunkFn on_chunk,
                                                         void *chunk_ctx) {
    return parser_begin_body_impl(p, max_body_bytes, true, max_chunks, max_wire_bytes,
                                  on_chunk, chunk_ctx);
}

TriPiHttpParseResult tripi_http_parser_eof(TriPiHttpParser *p) {
    if (!p) return TRIPI_HTTP_PARSE_ERROR;
    if (p->state == PSTATE_DONE)  return TRIPI_HTTP_PARSE_COMPLETE;
    if (p->state == PSTATE_ERROR) return TRIPI_HTTP_PARSE_ERROR;
    return parser_fail(p, TRIPI_HTTP_ERR_INCOMPLETE, 400, "incomplete HTTP frame before EOF");
}

void tripi_http_parser_take_req(TriPiHttpParser *p, TriPiHttpReq *dst) {
    if (!p || !dst) return;
    tripi_http_req_free(dst);
    *dst = p->req;
    /* Detach owned body pointer and wipe credential copies on parser */
    p->req.body     = NULL;
    p->req.body_len = 0u;
    p->body_cap     = 0u;
    http_secure_zero(p->req.auth, sizeof(p->req.auth));
    http_secure_zero(p->req.api_key_hdr, sizeof(p->req.api_key_hdr));
}

/* ============================================================================
 * Socket Deadline / Poll Helpers
 * ============================================================================ */

static void apply_socket_timeouts(int fd, const TriPiHttpLimits *lim) {
    if (fd < 0 || !lim) return;
    int rcv_ms = lim->idle_timeout_ms;
    if (lim->header_timeout_ms > rcv_ms) rcv_ms = lim->header_timeout_ms;
    if (lim->body_timeout_ms > rcv_ms)   rcv_ms = lim->body_timeout_ms;
    struct timeval rtv;
    rtv.tv_sec  = rcv_ms / 1000;
    rtv.tv_usec = (rcv_ms % 1000) * 1000;
    (void)setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &rtv, sizeof(rtv));

    struct timeval stv;
    stv.tv_sec  = lim->write_timeout_ms / 1000;
    stv.tv_usec = (lim->write_timeout_ms % 1000) * 1000;
    (void)setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &stv, sizeof(stv));
}

/* Returns: 1 = ready, 0 = timed out, -1 = shutdown/stop_efd/extra_stop_fd, -2 = socket err/nval */
static int poll_fd_until_ex(const TriPiHttpTransport *tp, int fd, short events,
                            double deadline_mono, int extra_stop_fd) {
    for (;;) {
        if (tripi_http_is_shutting_down(tp)) return -1;
        double rem_s = deadline_mono - tripi_mono_sec();
        if (rem_s <= 0.0) return 0;
        int timeout_ms = (int)(rem_s * 1000.0);
        if (timeout_ms <= 0) timeout_ms = 1;
        if (timeout_ms > 5000) timeout_ms = 5000; /* re-check shutdown_flag periodically */

        int stop_efd = tp ? tp->stop_efd : -1;
        struct pollfd pfds[3];
        int nfds = 0;
        pfds[nfds].fd      = fd;
        pfds[nfds].events  = events;
        pfds[nfds].revents = 0;
        nfds++;

        int stop_i = -1;
        if (stop_efd >= 0) {
            stop_i = nfds;
            pfds[nfds].fd      = stop_efd;
            pfds[nfds].events  = POLLIN;
            pfds[nfds].revents = 0;
            nfds++;
        }
        int extra_i = -1;
        if (extra_stop_fd >= 0 && extra_stop_fd != stop_efd) {
            extra_i = nfds;
            pfds[nfds].fd      = extra_stop_fd;
            pfds[nfds].events  = POLLIN;
            pfds[nfds].revents = 0;
            nfds++;
        }

        int pr = poll(pfds, (nfds_t)nfds, timeout_ms);
        if (pr < 0) {
            if (errno == EINTR) continue;
            return -2;
        }
        if (tripi_http_is_shutting_down(tp)) return -1;
        if (pr == 0) {
            if (tripi_mono_sec() >= deadline_mono) return 0;
            continue;
        }
        if (stop_i >= 0 && (pfds[stop_i].revents & POLLIN)) return -1;
        if (extra_i >= 0 && (pfds[extra_i].revents & POLLIN)) return -1;
        if (pfds[0].revents & POLLNVAL) return -2;
        if (events == POLLIN) {
            /* Return 1 on POLLIN or POLLHUP so caller's recv() distinguishes buffered data vs EOF */
            if (pfds[0].revents & (POLLIN | POLLHUP)) return 1;
            if (pfds[0].revents & POLLERR) return -2;
        } else {
            if (pfds[0].revents & (POLLERR | POLLHUP)) return -2;
            if (pfds[0].revents & POLLOUT) return 1;
        }
    }
}

static int poll_fd_until(const TriPiHttpTransport *tp, int fd, short events, double deadline_mono) {
    return poll_fd_until_ex(tp, fd, events, deadline_mono, -1);
}

/* ============================================================================
 * Thread-Safe Connection Pool & Capacity-Pressure Idle Eviction (H5)
 * ============================================================================ */

typedef struct {
    bool     occupied;
    int      fd;
    uint64_t conn_id;
    bool     active_req;
    bool     is_keep_alive;
    bool     evicted;
    double   idle_since_mono;
} HttpPoolSlot;

struct TriPiHttpConnPool {
    pthread_mutex_t mu;
    uint32_t        max_conns;
    uint32_t        keep_alive_high_water;
    uint32_t        active_conns;
    uint64_t        next_conn_id;
    uint64_t        total_evictions;
    uint64_t        total_evict_skips_active;
    uint64_t        total_evict_skips_stale;
    HttpPoolSlot    slots[TRIPI_HTTP_MAX_POOL_CONNS];
};

TriPiHttpConnPool *tripi_http_conn_pool_create(const TriPiHttpServerConfig *cfg_in) {
    TriPiHttpServerConfig cfg;
    if (cfg_in) {
        cfg = *cfg_in;
    } else {
        tripi_http_server_config_default(&cfg);
    }
    tripi_http_server_config_sanitize(&cfg);

    TriPiHttpConnPool *pool = (TriPiHttpConnPool *)calloc(1u, sizeof(TriPiHttpConnPool));
    if (!pool) return NULL;
    if (pthread_mutex_init(&pool->mu, NULL) != 0) {
        free(pool);
        return NULL;
    }
    pool->max_conns             = cfg.max_conns;
    pool->keep_alive_high_water = cfg.keep_alive_high_water;
    for (uint32_t i = 0u; i < TRIPI_HTTP_MAX_POOL_CONNS; i++) {
        pool->slots[i].fd = -1;
    }
    return pool;
}

void tripi_http_conn_pool_destroy(TriPiHttpConnPool *pool) {
    if (!pool) return;
    pthread_mutex_destroy(&pool->mu);
    free(pool);
}

int tripi_http_conn_pool_register(TriPiHttpConnPool *pool, int fd,
                                  TriPiHttpPoolHandle *out_handle) {
    if (!pool || fd < 0 || !out_handle) return -1;
    out_handle->slot    = -1;
    out_handle->conn_id = 0u;

    pthread_mutex_lock(&pool->mu);
    int slot = -1;
    for (uint32_t i = 0u; i < pool->max_conns; i++) {
        if (!pool->slots[i].occupied) {
            slot = (int)i;
            break;
        }
    }
    if (slot < 0) {
        pthread_mutex_unlock(&pool->mu);
        return -1;
    }

    HttpPoolSlot *s = &pool->slots[slot];
    memset(s, 0, sizeof(*s));
    s->occupied        = true;
    s->fd              = fd;
    s->conn_id         = ++pool->next_conn_id;
    s->active_req      = false;
    s->is_keep_alive   = false;
    s->evicted         = false;
    s->idle_since_mono = tripi_mono_sec();
    pool->active_conns++;

    out_handle->slot    = slot;
    out_handle->conn_id = s->conn_id;
    pthread_mutex_unlock(&pool->mu);
    return 0;
}

bool tripi_http_conn_pool_set_active(TriPiHttpConnPool *pool, TriPiHttpPoolHandle handle,
                                     bool active, bool is_keep_alive) {
    if (!pool || handle.slot < 0 || (uint32_t)handle.slot >= pool->max_conns) return false;
    bool ok = false;
    pthread_mutex_lock(&pool->mu);
    HttpPoolSlot *s = &pool->slots[handle.slot];
    if (s->occupied && s->conn_id == handle.conn_id && s->fd >= 0) {
        if (active && s->evicted) {
            ok = false;
        } else {
            s->active_req    = active;
            s->is_keep_alive = is_keep_alive;
            if (!active) {
                s->idle_since_mono = tripi_mono_sec();
            }
            ok = true;
        }
    }
    pthread_mutex_unlock(&pool->mu);
    return ok;
}

bool tripi_http_conn_pool_was_evicted(TriPiHttpConnPool *pool, TriPiHttpPoolHandle handle) {
    if (!pool || handle.slot < 0 || (uint32_t)handle.slot >= pool->max_conns) return false;
    bool ev = false;
    pthread_mutex_lock(&pool->mu);
    HttpPoolSlot *s = &pool->slots[handle.slot];
    if (s->occupied && s->conn_id == handle.conn_id) {
        ev = s->evicted;
    }
    pthread_mutex_unlock(&pool->mu);
    return ev;
}

bool tripi_http_conn_pool_at_high_water(TriPiHttpConnPool *pool) {
    if (!pool) return false;
    pthread_mutex_lock(&pool->mu);
    bool high = (pool->active_conns >= pool->keep_alive_high_water);
    pthread_mutex_unlock(&pool->mu);
    return high;
}

void tripi_http_conn_pool_close_and_unregister(TriPiHttpConnPool *pool,
                                               TriPiHttpPoolHandle handle) {
    if (!pool || handle.slot < 0 || (uint32_t)handle.slot >= pool->max_conns) return;
    pthread_mutex_lock(&pool->mu);
    HttpPoolSlot *s = &pool->slots[handle.slot];
    if (s->occupied && s->conn_id == handle.conn_id) {
        int fd = s->fd;
        /* Clear slot ownership BEFORE closing fd while holding pool->mu so evict_idle
         * can NEVER race shutdown(fd) against close(fd) + OS FD number reuse. */
        memset(s, 0, sizeof(*s));
        s->fd = -1;
        if (pool->active_conns > 0u) pool->active_conns--;
        if (fd >= 0) {
            close(fd);
        }
    }
    pthread_mutex_unlock(&pool->mu);
}

void tripi_http_conn_pool_unregister(TriPiHttpConnPool *pool, TriPiHttpPoolHandle handle) {
    if (!pool || handle.slot < 0 || (uint32_t)handle.slot >= pool->max_conns) return;
    pthread_mutex_lock(&pool->mu);
    HttpPoolSlot *s = &pool->slots[handle.slot];
    if (s->occupied && s->conn_id == handle.conn_id) {
        memset(s, 0, sizeof(*s));
        s->fd = -1;
        if (pool->active_conns > 0u) pool->active_conns--;
    }
    pthread_mutex_unlock(&pool->mu);
}

void tripi_http_conn_pool_get_stats(TriPiHttpConnPool *pool, TriPiHttpConnPoolStats *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!pool) return;
    pthread_mutex_lock(&pool->mu);
    out->max_conns                = pool->max_conns;
    out->keep_alive_high_water    = pool->keep_alive_high_water;
    out->active_conns             = pool->active_conns;
    out->total_evictions          = pool->total_evictions;
    out->total_evict_skips_active = pool->total_evict_skips_active;
    out->total_evict_skips_stale  = pool->total_evict_skips_stale;
    for (uint32_t i = 0u; i < pool->max_conns; i++) {
        const HttpPoolSlot *s = &pool->slots[i];
        if (s->occupied && s->fd >= 0 && !s->active_req && !s->evicted) {
            out->idle_conns++;
            if (s->is_keep_alive) out->keep_alive_idle_conns++;
        }
    }
    pthread_mutex_unlock(&pool->mu);
}

int tripi_http_conn_evict_idle(TriPiHttpConnPool *pool, uint32_t max_evict) {
    if (!pool) return 0;
    int evicted = 0;

    pthread_mutex_lock(&pool->mu);
    uint32_t target = max_evict;
    if (target == 0u) {
        /* Auto mode: evict just enough idle connections to drop strictly below high-water mark */
        uint32_t non_evicted = 0u;
        for (uint32_t i = 0u; i < pool->max_conns; i++) {
            if (pool->slots[i].occupied && pool->slots[i].fd >= 0 && !pool->slots[i].evicted) {
                non_evicted++;
            }
        }
        if (non_evicted < pool->keep_alive_high_water) {
            pthread_mutex_unlock(&pool->mu);
            return 0;
        }
        target = (non_evicted - pool->keep_alive_high_water) + 1u;
    }

    while ((uint32_t)evicted < target) {
        int    best_idx = -1;
        bool   best_ka  = false;
        double best_ts  = 0.0;

        for (uint32_t i = 0u; i < pool->max_conns; i++) {
            const HttpPoolSlot *s = &pool->slots[i];
            if (!s->occupied || s->fd < 0 || s->active_req || s->evicted) continue;
            if (best_idx < 0 ||
                (s->is_keep_alive && !best_ka) ||
                (s->is_keep_alive == best_ka && s->idle_since_mono < best_ts)) {
                best_idx = (int)i;
                best_ka  = s->is_keep_alive;
                best_ts  = s->idle_since_mono;
            }
        }
        if (best_idx < 0) break;

        HttpPoolSlot *victim = &pool->slots[best_idx];
        victim->evicted = true;
        /* Safe under pool->mu: owner cannot close(fd) until acquiring pool->mu */
        (void)shutdown(victim->fd, SHUT_RDWR);
        pool->total_evictions++;
        evicted++;
    }
    pthread_mutex_unlock(&pool->mu);
    return evicted;
}

bool tripi_http_conn_evict_one(TriPiHttpConnPool *pool, TriPiHttpPoolHandle handle,
                               int expected_fd) {
    if (!pool || handle.slot < 0 || (uint32_t)handle.slot >= pool->max_conns || expected_fd < 0) {
        return false;
    }
    bool ok = false;
    pthread_mutex_lock(&pool->mu);
    HttpPoolSlot *s = &pool->slots[handle.slot];
    if (!s->occupied || s->conn_id != handle.conn_id || s->fd != expected_fd || s->evicted) {
        pool->total_evict_skips_stale++;
    } else if (s->active_req) {
        pool->total_evict_skips_active++;
    } else {
        s->evicted = true;
        (void)shutdown(s->fd, SHUT_RDWR);
        pool->total_evictions++;
        ok = true;
    }
    pthread_mutex_unlock(&pool->mu);
    return ok;
}

/* ============================================================================
 * Connection Lifecycle & Cleanup Hooks
 * ============================================================================ */

int tripi_http_conn_init(TriPiHttpConn *conn, const TriPiHttpTransport *tp,
                         const TriPiHttpLimits *limits, int fd) {
    if (!conn || fd < 0) return -1;
    memset(conn, 0, sizeof(*conn));
    conn->fd                    = fd;
    conn->idle_stop_efd         = -1;
    conn->max_requests_per_conn = TRIPI_HTTP_DEFAULT_MAX_REQUESTS_PER_CONN;
    conn->keep_alive_high_water = TRIPI_HTTP_DEFAULT_KEEP_ALIVE_HIGH_WATER;
    conn->pool_handle.slot      = -1;
    conn->pool_handle.conn_id   = 0u;
    if (tp) {
        conn->tp = *tp;
    } else {
        conn->tp.stop_efd       = -1;
        conn->tp.max_body_bytes = TRIPI_HTTP_DEFAULT_MAX_BODY_BYTES;
    }
    conn->limits = sanitize_limits(limits, &conn->tp);
    apply_socket_timeouts(fd, &conn->limits);
    return 0;
}

void tripi_http_conn_set_idle_stop_fd(TriPiHttpConn *conn, int idle_stop_efd) {
    if (!conn) return;
    conn->idle_stop_efd = idle_stop_efd;
}

void tripi_http_conn_set_activity_hook(TriPiHttpConn *conn, TriPiHttpConnActivityFn fn, void *ctx) {
    if (!conn) return;
    conn->on_activity     = fn;
    conn->on_activity_ctx = ctx;
}

void tripi_http_conn_set_allow_keep_alive(TriPiHttpConn *conn, bool allow) {
    if (!conn) return;
    conn->allow_keep_alive = allow;
}

void tripi_http_conn_set_server_config(TriPiHttpConn *conn, const TriPiHttpServerConfig *cfg_in) {
    if (!conn || !cfg_in) return;
    TriPiHttpServerConfig cfg = *cfg_in;
    tripi_http_server_config_sanitize(&cfg);
    conn->keep_alive_ms         = cfg.keep_alive_ms;
    conn->allow_keep_alive      = (cfg.keep_alive_ms > 0u);
    conn->max_requests_per_conn = cfg.max_requests_per_conn;
    conn->keep_alive_high_water = cfg.keep_alive_high_water;
    conn->server_cfg_set        = true;
}

void tripi_http_conn_set_draining_check(TriPiHttpConn *conn, TriPiHttpDrainingFn fn, void *ctx) {
    if (!conn) return;
    conn->is_draining_cb  = fn;
    conn->is_draining_ctx = ctx;
}

void tripi_http_conn_set_principal(TriPiHttpConn *conn, void *principal) {
    if (!conn) return;
    conn->principal_ctx = principal;
}

void *tripi_http_conn_get_principal(const TriPiHttpConn *conn) {
    return conn ? conn->principal_ctx : NULL;
}

void tripi_http_conn_attach_pool(TriPiHttpConn *conn, TriPiHttpConnPool *pool,
                                 TriPiHttpPoolHandle handle) {
    if (!conn) return;
    conn->pool        = pool;
    conn->pool_handle = handle;
}

int tripi_http_conn_set_transport(TriPiHttpConn *conn, const TriPiTransport *io_tp,
                                  bool owns_tp) {
    if (!conn || !io_tp || !io_tp->ops || !io_tp->ops->read || !io_tp->ops->write) {
        return -1;
    }
    if (conn->owns_io_tp && conn->io_tp.ops && conn->io_tp.impl) {
        if (conn->io_tp.ops->shutdown) (void)conn->io_tp.ops->shutdown(conn->io_tp.impl, 200);
        if (conn->io_tp.ops->destroy)  conn->io_tp.ops->destroy(conn->io_tp.impl);
    }
    conn->io_tp      = *io_tp;
    conn->owns_io_tp = owns_tp;
    if (io_tp->ops->fd) {
        int tfd = io_tp->ops->fd(io_tp->impl);
        if (tfd >= 0) conn->fd = tfd;
    }
    return 0;
}

bool tripi_http_conn_is_tls(const TriPiHttpConn *conn) {
    if (!conn || !conn->io_tp.ops || !conn->io_tp.ops->is_tls) return false;
    return conn->io_tp.ops->is_tls(conn->io_tp.impl);
}

void tripi_http_conn_run_cleanups(TriPiHttpConn *conn) {
    if (!conn) return;
    /* Pop hooks in LIFO order before invoking each so nested/repeated calls are strictly idempotent */
    while (conn->n_cleanup_hooks > 0) {
        int idx = --conn->n_cleanup_hooks;
        TriPiHttpCleanupFn fn = conn->cleanup_hooks[idx].fn;
        void *ctx             = conn->cleanup_hooks[idx].ctx;
        conn->cleanup_hooks[idx].fn  = NULL;
        conn->cleanup_hooks[idx].ctx = NULL;
        if (fn) fn(ctx);
    }
}

int tripi_http_conn_add_cleanup(TriPiHttpConn *conn, TriPiHttpCleanupFn fn, void *ctx) {
    if (!conn || !fn) return -1;
    if (conn->n_cleanup_hooks >= TRIPI_HTTP_MAX_CLEANUP_HOOKS) return -1;
    conn->cleanup_hooks[conn->n_cleanup_hooks].fn  = fn;
    conn->cleanup_hooks[conn->n_cleanup_hooks].ctx = ctx;
    conn->n_cleanup_hooks++;
    return 0;
}

void tripi_http_conn_destroy(TriPiHttpConn *conn) {
    if (!conn) return;
    tripi_http_conn_run_cleanups(conn);
    conn->principal_ctx = NULL;
    if (conn->owns_io_tp && conn->io_tp.ops && conn->io_tp.impl) {
        if (conn->io_tp.ops->shutdown) (void)conn->io_tp.ops->shutdown(conn->io_tp.impl, 500);
        if (conn->io_tp.ops->destroy)  conn->io_tp.ops->destroy(conn->io_tp.impl);
    }
    conn->io_tp.ops  = NULL;
    conn->io_tp.impl = NULL;
    conn->owns_io_tp = false;
    tripi_http_req_free(&conn->req);
    if (conn->rx_buf) {
        http_secure_zero(conn->rx_buf, conn->rx_cap);
        free(conn->rx_buf);
        conn->rx_buf = NULL;
    }
    conn->rx_cap = 0u;
    conn->rx_pos = 0u;
    conn->rx_len = 0u;
    conn->fd     = -1;
}

size_t tripi_http_conn_unread_bytes(const TriPiHttpConn *conn) {
    if (!conn || conn->rx_len <= conn->rx_pos) return 0u;
    return conn->rx_len - conn->rx_pos;
}

int tripi_http_conn_set_nonblock(TriPiHttpConn *conn, bool nonblock) {
    if (!conn || conn->fd < 0) return -1;
    int fl = fcntl(conn->fd, F_GETFL, 0);
    if (fl < 0) return -1;
    int nfl = nonblock ? (fl | O_NONBLOCK) : (fl & ~O_NONBLOCK);
    return (fcntl(conn->fd, F_SETFL, nfl) == 0) ? 0 : -1;
}

/* ============================================================================
 * Write Progress, Interim/Final Status Tracking & headers_sent Guard
 * ============================================================================ */

static void conn_ensure_request_id(TriPiHttpConn *conn) {
    if (!conn) return;
    if (!tripi_http_request_id_valid(conn->req.request_id, strlen(conn->req.request_id))) {
        tripi_http_generate_request_id(conn->req.request_id);
        conn->req.request_id_from_client = false;
    }
}

int tripi_http_conn_write_all(TriPiHttpConn *conn, const void *buf, size_t len) {
    if (!conn || conn->fd < 0) return TRIPI_HTTP_SEND_ERR_INVALID;
    if (len == 0u) return TRIPI_HTTP_SEND_OK;
    if (!buf) return TRIPI_HTTP_SEND_ERR_INVALID;

    const uint8_t *p = (const uint8_t *)buf;
    size_t sent = 0u;
    double now = tripi_mono_sec();
    double deadline = 0.0;
    if (!conn->stream_mode) {
        /* Share one total response write deadline across all writes (headers + body). */
        if (conn->write_deadline_mono <= 0.0) {
            conn->write_deadline_mono = now + (double)conn->limits.write_timeout_ms * 1e-3;
        }
        deadline = conn->write_deadline_mono;
    } else {
        deadline = now + (double)conn->limits.write_timeout_ms * 1e-3;
    }

    if (conn->io_tp.ops && conn->io_tp.ops->write) {
        while (sent < len) {
            if (tripi_http_is_shutting_down(&conn->tp)) {
                conn->write_error = true;
                if (conn->close_reason == TRIPI_HTTP_CLOSE_NONE) {
                    conn->close_reason = TRIPI_HTTP_CLOSE_SHUTDOWN;
                }
                return TRIPI_HTTP_SEND_ERR_IO;
            }
            double rem_ms = (deadline - tripi_mono_sec()) * 1000.0;
            if (rem_ms <= 0.0) {
                conn->write_error = true;
                if (conn->close_reason == TRIPI_HTTP_CLOSE_NONE) {
                    conn->close_reason = TRIPI_HTTP_CLOSE_WRITE_TIMEOUT;
                }
                return TRIPI_HTTP_SEND_ERR_IO;
            }
            int wait_ms = (rem_ms > (double)INT_MAX) ? INT_MAX : (int)(rem_ms + 0.999);
            if (wait_ms <= 0) wait_ms = 1;
            TriPiTransportIoStatus st = TRIPI_TP_IO_OK;
            ssize_t n = conn->io_tp.ops->write(conn->io_tp.impl, p + sent, len - sent, wait_ms, &st);
            if (n > 0) {
                sent                      += (size_t)n;
                conn->bytes_written       += (size_t)n;
                conn->total_bytes_written += (size_t)n;
                continue;
            }
            conn->write_error = true;
            if (conn->close_reason == TRIPI_HTTP_CLOSE_NONE) {
                if (st == TRIPI_TP_IO_TIMEOUT)       conn->close_reason = TRIPI_HTTP_CLOSE_WRITE_TIMEOUT;
                else if (st == TRIPI_TP_IO_SHUTDOWN) conn->close_reason = TRIPI_HTTP_CLOSE_SHUTDOWN;
                else                                 conn->close_reason = TRIPI_HTTP_CLOSE_WRITE_ERROR;
            }
            return TRIPI_HTTP_SEND_ERR_IO;
        }
        return TRIPI_HTTP_SEND_OK;
    }

    while (sent < len) {
        if (tripi_http_is_shutting_down(&conn->tp)) {
            conn->write_error = true;
            if (conn->close_reason == TRIPI_HTTP_CLOSE_NONE) {
                conn->close_reason = TRIPI_HTTP_CLOSE_SHUTDOWN;
            }
            return TRIPI_HTTP_SEND_ERR_IO;
        }
        if (tripi_mono_sec() >= deadline) {
            conn->write_error = true;
            if (conn->close_reason == TRIPI_HTTP_CLOSE_NONE) {
                conn->close_reason = TRIPI_HTTP_CLOSE_WRITE_TIMEOUT;
            }
            return TRIPI_HTTP_SEND_ERR_IO;
        }
        ssize_t n = send(conn->fd, p + sent, len - sent, MSG_NOSIGNAL | MSG_DONTWAIT);
        if (n < 0) {
            if (errno == EINTR) continue;
            if (errno == EAGAIN || errno == EWOULDBLOCK) {
                int pr = poll_fd_until(&conn->tp, conn->fd, POLLOUT, deadline);
                if (pr == 1) continue;
                conn->write_error = true;
                if (conn->close_reason == TRIPI_HTTP_CLOSE_NONE) {
                    if (pr == 0)       conn->close_reason = TRIPI_HTTP_CLOSE_WRITE_TIMEOUT;
                    else if (pr == -1) conn->close_reason = TRIPI_HTTP_CLOSE_SHUTDOWN;
                    else               conn->close_reason = TRIPI_HTTP_CLOSE_WRITE_ERROR;
                }
                return TRIPI_HTTP_SEND_ERR_IO;
            }
            conn->write_error = true;
            if (conn->close_reason == TRIPI_HTTP_CLOSE_NONE) {
                conn->close_reason = TRIPI_HTTP_CLOSE_WRITE_ERROR;
            }
            return TRIPI_HTTP_SEND_ERR_IO;
        }
        if (n == 0) {
            conn->write_error = true;
            if (conn->close_reason == TRIPI_HTTP_CLOSE_NONE) {
                conn->close_reason = TRIPI_HTTP_CLOSE_WRITE_ERROR;
            }
            return TRIPI_HTTP_SEND_ERR_IO;
        }
        sent                      += (size_t)n;
        conn->bytes_written       += (size_t)n;
        conn->total_bytes_written += (size_t)n;
    }
    return TRIPI_HTTP_SEND_OK;
}

int tripi_http_conn_write_nonblock(TriPiHttpConn *conn, const void *buf, size_t len,
                                   size_t *out_written) {
    if (out_written) *out_written = 0u;
    if (!conn || conn->fd < 0) return -1;
    if (len == 0u) return 0;
    if (!buf) return -1;
    if (tripi_http_is_shutting_down(&conn->tp)) {
        conn->write_error = true;
        if (conn->close_reason == TRIPI_HTTP_CLOSE_NONE) {
            conn->close_reason = TRIPI_HTTP_CLOSE_SHUTDOWN;
        }
        return -1;
    }
    if (conn->io_tp.ops && conn->io_tp.ops->write) {
        TriPiTransportIoStatus st = TRIPI_TP_IO_OK;
        ssize_t n = conn->io_tp.ops->write(conn->io_tp.impl, buf, len, 0, &st);
        if (n > 0) {
            conn->bytes_written       += (size_t)n;
            conn->total_bytes_written += (size_t)n;
            if (out_written) *out_written = (size_t)n;
            return 1;
        }
        if (st == TRIPI_TP_IO_WOULD_BLOCK || st == TRIPI_TP_IO_WANT_WRITE) {
            return 0;
        }
        conn->write_error = true;
        if (conn->close_reason == TRIPI_HTTP_CLOSE_NONE) {
            conn->close_reason = (st == TRIPI_TP_IO_SHUTDOWN)
                               ? TRIPI_HTTP_CLOSE_SHUTDOWN
                               : TRIPI_HTTP_CLOSE_WRITE_ERROR;
        }
        return -1;
    }
    for (;;) {
        ssize_t n = send(conn->fd, buf, len, MSG_NOSIGNAL | MSG_DONTWAIT);
        if (n > 0) {
            conn->bytes_written       += (size_t)n;
            conn->total_bytes_written += (size_t)n;
            if (out_written) *out_written = (size_t)n;
            return 1;
        }
        if (n < 0 && errno == EINTR) continue;
        if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            return 0;
        }
        conn->write_error = true;
        if (conn->close_reason == TRIPI_HTTP_CLOSE_NONE) {
            conn->close_reason = TRIPI_HTTP_CLOSE_WRITE_ERROR;
        }
        return -1;
    }
}

static void conn_format_dynamic_cors_hdrs(const TriPiHttpConn *conn, const char *extra_headers,
                                          char *out, size_t out_cap) {
    if (!out || out_cap == 0u) return;
    out[0] = '\0';
    if (!conn || conn->cors_allow_origin[0] == '\0') return;
    if (!is_valid_header_value_line(conn->cors_allow_origin)) return;
    /* Do not duplicate Access-Control-Allow-Origin if extra_headers already emits it (e.g. OPTIONS 204). */
    if (extra_headers && strstr(extra_headers, "Access-Control-Allow-Origin:") != NULL) {
        return;
    }
    int n = snprintf(out, out_cap,
                     "Access-Control-Allow-Origin: %s\r\n"
                     "%s%s",
                     conn->cors_allow_origin,
                     conn->cors_vary_origin ? "Vary: Origin\r\n" : "",
                     conn->cors_allow_credentials ? "Access-Control-Allow-Credentials: true\r\n" : "");
    if (n < 0 || (size_t)n >= out_cap) {
        out[0] = '\0';
    }
}

int tripi_http_conn_send_interim(TriPiHttpConn *conn, int status, const char *status_text) {
    if (!conn || conn->fd < 0 || status < 100 || status > 199) {
        return TRIPI_HTTP_SEND_ERR_INVALID;
    }
    if (conn->headers_sent) {
        return TRIPI_HTTP_SEND_ERR_ALREADY_SENT;
    }
    if (status_text && !is_valid_header_value_line(status_text)) {
        conn->write_error = true;
        return TRIPI_HTTP_SEND_ERR_INVALID;
    }
    const char *st = (status_text && status_text[0]) ? status_text : default_status_text(status);
    char hdr[128];
    int hl = snprintf(hdr, sizeof(hdr), "HTTP/1.1 %d %s\r\n\r\n", status, st);
    if (hl <= 0 || (size_t)hl >= sizeof(hdr)) {
        conn->write_error = true;
        return TRIPI_HTTP_SEND_ERR_TRUNCATED;
    }
    int rc = tripi_http_conn_write_all(conn, hdr, (size_t)hl);
    if (rc == TRIPI_HTTP_SEND_OK) {
        conn->last_interim_status = status;
    }
    return rc;
}

int tripi_http_conn_begin_stream(TriPiHttpConn *conn, int status, const char *status_text,
                                 const char *content_type, const char *extra_headers,
                                 char *out_hdr, size_t out_hdr_cap, size_t *out_hdr_len) {
    if (out_hdr_len) *out_hdr_len = 0u;
    if (!conn || conn->fd < 0 || status < 200 || status > 599 || !content_type || !content_type[0]) {
        return TRIPI_HTTP_SEND_ERR_INVALID;
    }
    if (conn->headers_sent) {
        return TRIPI_HTTP_SEND_ERR_ALREADY_SENT;
    }
    if (!is_valid_header_block(extra_headers) ||
        !is_valid_header_value_line(content_type) ||
        (status_text && !is_valid_header_value_line(status_text))) {
        conn->write_error = true;
        return TRIPI_HTTP_SEND_ERR_INVALID;
    }
    conn_ensure_request_id(conn);

    const char *st = (status_text && status_text[0]) ? status_text : default_status_text(status);
    const char *eh = (extra_headers && extra_headers[0]) ? extra_headers : "";
    bool need_eh_crlf = false;
    if (eh[0]) {
        size_t elen = strlen(eh);
        if (elen < 2u || eh[elen - 2u] != '\r' || eh[elen - 1u] != '\n') {
            need_eh_crlf = true;
        }
    }
    const char *expose = (eh[0] && strstr(eh, "X-TriPi-Recall-Sources:") != NULL)
                       ? "Access-Control-Expose-Headers: X-TriPi-Recall-Sources, X-Request-ID\r\n"
                       : "Access-Control-Expose-Headers: X-Request-ID\r\n";
    char cors_hdrs[384];
    conn_format_dynamic_cors_hdrs(conn, eh, cors_hdrs, sizeof(cors_hdrs));

    char local_hdr[2048];
    char  *dst     = out_hdr ? out_hdr : local_hdr;
    size_t dst_cap = out_hdr ? out_hdr_cap : sizeof(local_hdr);
    if (dst_cap == 0u) {
        conn->write_error = true;
        return TRIPI_HTTP_SEND_ERR_TRUNCATED;
    }

    int hl = snprintf(dst, dst_cap,
        "HTTP/1.1 %d %s\r\n"
        "Content-Type: %s\r\n"
        "Cache-Control: no-cache\r\n"
        "X-Request-ID: %s\r\n"
        "%s%s%s%s"
        "Connection: close\r\n\r\n",
        status, st, content_type, conn->req.request_id,
        cors_hdrs, expose, eh, need_eh_crlf ? "\r\n" : "");
    if (hl <= 0 || (size_t)hl >= dst_cap) {
        conn->write_error = true;
        if (conn->close_reason == TRIPI_HTTP_CLOSE_NONE) {
            conn->close_reason = TRIPI_HTTP_CLOSE_WRITE_ERROR;
        }
        return TRIPI_HTTP_SEND_ERR_TRUNCATED;
    }

    conn->headers_sent            = true;
    conn->stream_mode             = true;
    conn->response_self_delimited = false;
    conn->keep_alive_next         = false;
    conn->final_status            = status;

    if (out_hdr) {
        if (out_hdr_len) *out_hdr_len = (size_t)hl;
        return TRIPI_HTTP_SEND_OK;
    }
    return tripi_http_conn_write_all(conn, local_hdr, (size_t)hl);
}

static bool fd_is_readable_now(int fd) {
    if (fd < 0) return false;
    struct pollfd pfd;
    pfd.fd      = fd;
    pfd.events  = POLLIN;
    pfd.revents = 0;
    return (poll(&pfd, 1u, 0) > 0 && (pfd.revents & POLLIN) != 0);
}

/* Strict H5 connection-reuse eligibility check.
 * Allows keep-alive ONLY when ALL 5 invariants hold:
 *   1. Opt-in enabled & protocol/Connection tokens allow persistence (HTTP/1.1 default unless
 *      Connection: close; HTTP/1.0 only with explicit Connection: keep-alive).
 *   2. Request body was completely consumed (zero unread body bytes left on wire).
 *   3. Non-streaming response (Content-Length or 204 No Content).
 *   4. Request count strictly below max_requests_per_conn, server not draining/stopping,
 *      not evicted, and connection pool below keep_alive_high_water.
 *   5. Zero send, framing, or auth failures. */
static bool conn_can_keep_alive(const TriPiHttpConn *conn, int status, uint32_t *out_remaining) {
    if (out_remaining) *out_remaining = 0u;
    if (!conn || !conn->allow_keep_alive) return false;
    if (conn->stream_mode || conn->write_error || conn->auth_failed) return false;
    if (conn->req.connection_close) return false;

    bool proto_ok = false;
    if (conn->req.http_major == 1u && conn->req.http_minor >= 1u) {
        proto_ok = true;
    } else if (conn->req.http_major == 1u && conn->req.http_minor == 0u) {
        proto_ok = conn->req.connection_keep_alive;
    }
    if (!proto_ok) return false;

    /* Complete request body consumption check (covers both Content-Length and chunked) */
    bool body_ok = conn->body_complete ||
                   (!conn->pre_body_phase) ||
                   (conn->req.content_length == 0u && !conn->req.transfer_encoding_chunked);
    if (!body_ok) return false;

    /* Never reuse after framing, protocol, timeout, or auth error statuses */
    if (status == 400 || status == 401 || status == 403 || status == 408 ||
        status == 413 || status == 414 || status == 417 || status == 431 ||
        status == 501 || status == 505) {
        return false;
    }

    /* Request count cap: current request is (requests_handled + 1) */
    uint32_t max_reqs = (conn->max_requests_per_conn > 0u)
                      ? conn->max_requests_per_conn
                      : TRIPI_HTTP_DEFAULT_MAX_REQUESTS_PER_CONN;
    if (conn->requests_handled + 1u >= (uint64_t)max_reqs) return false;

    /* Shutdown / drain / eviction / capacity pressure checks */
    if (tripi_http_is_shutting_down(&conn->tp)) return false;
    if (fd_is_readable_now(conn->idle_stop_efd)) return false;
    if (conn->is_draining_cb && conn->is_draining_cb(conn->is_draining_ctx)) return false;
    if (conn->pool) {
        if (tripi_http_conn_pool_was_evicted(conn->pool, conn->pool_handle)) return false;
        if (tripi_http_conn_pool_at_high_water(conn->pool)) return false;
    }

    if (out_remaining) {
        *out_remaining = (uint32_t)((uint64_t)max_reqs - (conn->requests_handled + 1u));
    }
    return true;
}

int tripi_http_conn_send_text_ex(TriPiHttpConn *conn, int status, const char *status_text,
                                 const char *content_type, const char *extra_headers,
                                 const char *body, size_t body_len) {
    if (!conn || conn->fd < 0 || status < 200 || status > 599) {
        return TRIPI_HTTP_SEND_ERR_INVALID;
    }
    /* Strict headers_sent guard: NEVER send a second HTTP response after headers committed */
    if (conn->headers_sent) {
        return TRIPI_HTTP_SEND_ERR_ALREADY_SENT;
    }
    if (!is_valid_header_block(extra_headers) ||
        (content_type && !is_valid_header_value_line(content_type)) ||
        (status_text && !is_valid_header_value_line(status_text))) {
        conn->write_error = true;
        return TRIPI_HTTP_SEND_ERR_INVALID;
    }
    conn_ensure_request_id(conn);

    const char *st = (status_text && status_text[0]) ? status_text : default_status_text(status);
    const char *eh = (extra_headers && extra_headers[0]) ? extra_headers : "";
    bool need_eh_crlf = false;
    if (eh[0]) {
        size_t elen = strlen(eh);
        if (elen < 2u || eh[elen - 2u] != '\r' || eh[elen - 1u] != '\n') {
            need_eh_crlf = true;
        }
    }
    const char *expose = (eh[0] && strstr(eh, "X-TriPi-Recall-Sources:") != NULL)
        ? "Access-Control-Expose-Headers: X-TriPi-Recall-Sources, X-Request-ID\r\n"
        : "Access-Control-Expose-Headers: X-Request-ID\r\n";
    char cors_hdrs[384];
    conn_format_dynamic_cors_hdrs(conn, eh, cors_hdrs, sizeof(cors_hdrs));

    uint32_t ka_rem = 0u;
    bool want_ka = conn_can_keep_alive(conn, status, &ka_rem);
    const char *conn_hdr = want_ka ? "keep-alive" : "close";
    char ka_hdr[64];
    ka_hdr[0] = '\0';
    if (want_ka && conn->keep_alive_ms > 0u) {
        uint32_t timeout_s = (conn->keep_alive_ms + 999u) / 1000u;
        if (timeout_s == 0u) timeout_s = 1u;
        snprintf(ka_hdr, sizeof(ka_hdr), "Keep-Alive: timeout=%u, max=%u\r\n",
                 (unsigned)timeout_s, (unsigned)ka_rem);
    }

    char hdr[2048];
    int hl = 0;
    if (status == 204) {
        /* RFC 9110 §8.6: 204 No Content must not include Content-Length or message body */
        hl = snprintf(hdr, sizeof(hdr),
            "HTTP/1.1 %d %s\r\n"
            "X-Request-ID: %s\r\n"
            "%s%s%s%s%s"
            "Connection: %s\r\n\r\n",
            status, st, conn->req.request_id, cors_hdrs, expose, eh, need_eh_crlf ? "\r\n" : "", ka_hdr, conn_hdr);
        body     = NULL;
        body_len = 0u;
    } else {
        const char *ct = (content_type && content_type[0]) ? content_type : "text/plain; charset=utf-8";
        hl = snprintf(hdr, sizeof(hdr),
            "HTTP/1.1 %d %s\r\n"
            "Content-Type: %s\r\n"
            "Content-Length: %zu\r\n"
            "X-Request-ID: %s\r\n"
            "%s%s%s%s%s"
            "Connection: %s\r\n\r\n",
            status, st, ct, body_len, conn->req.request_id,
            cors_hdrs, expose, eh, need_eh_crlf ? "\r\n" : "", ka_hdr, conn_hdr);
    }
    /* Propagate header formatting truncation cleanly — never emit truncated HTTP headers */
    if (hl <= 0 || (size_t)hl >= sizeof(hdr)) {
        conn->write_error = true;
        if (conn->close_reason == TRIPI_HTTP_CLOSE_NONE) {
            conn->close_reason = TRIPI_HTTP_CLOSE_WRITE_ERROR;
        }
        return TRIPI_HTTP_SEND_ERR_TRUNCATED;
    }

    conn->headers_sent = true;
    conn->final_status = status;

    int rc = tripi_http_conn_write_all(conn, hdr, (size_t)hl);
    if (rc != TRIPI_HTTP_SEND_OK) return rc;
    if (body && body_len > 0u) {
        rc = tripi_http_conn_write_all(conn, body, body_len);
        if (rc != TRIPI_HTTP_SEND_OK) return rc;
    }
    conn->response_self_delimited = true;
    if (want_ka) conn->keep_alive_next = true;
    return TRIPI_HTTP_SEND_OK;
}

int tripi_http_conn_send_text(TriPiHttpConn *conn, int status, const char *status_text,
                              const char *content_type, const char *body, size_t body_len) {
    return tripi_http_conn_send_text_ex(conn, status, status_text, content_type, NULL, body, body_len);
}

int tripi_http_conn_send_json_ex(TriPiHttpConn *conn, int status, const char *status_text,
                                 const char *extra_headers, const char *body, size_t body_len) {
    return tripi_http_conn_send_text_ex(conn, status, status_text,
                                        "application/json; charset=utf-8",
                                        extra_headers, body, body_len);
}

int tripi_http_conn_send_json(TriPiHttpConn *conn, int status, const char *status_text,
                              const char *body, size_t body_len) {
    return tripi_http_conn_send_json_ex(conn, status, status_text, NULL, body, body_len);
}

static int conn_send_openai_error_ex(TriPiHttpConn *conn, int status, const char *status_text,
                                     const char *extra_headers, const char *msg) {
    const char *type = "invalid_request_error";
    const char *code = NULL;
    if (status == 401) {
        code = "invalid_api_key";
    } else if (status == 403) {
        code = "forbidden";
    } else if (status == 404) {
        code = "not_found";
    } else if (status == 405) {
        code = "method_not_allowed";
    } else if (status == 408) {
        code = "request_timeout";
    } else if (status == 413) {
        code = "request_too_large";
    } else if (status == 414) {
        code = "uri_too_long";
    } else if (status == 417) {
        code = "expectation_failed";
    } else if (status == 429) {
        type = "rate_limit_error";
        code = "rate_limit_exceeded";
    } else if (status == 431) {
        code = "request_header_fields_too_large";
    } else if (status == 501) {
        type = "server_error";
        code = "not_implemented";
    } else if (status == 503) {
        type = "server_error";
        code = "service_unavailable";
    } else if (status == 505) {
        code = "http_version_not_supported";
    } else if (status >= 500 && status < 600) {
        type = "server_error";
        code = "internal_error";
    }
    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 256u);
    tripi_format_error(&jb, type, code, NULL, msg);
    int rc = tripi_http_conn_send_json_ex(conn, status, status_text, extra_headers, jb.buf, jb.len);
    tripi_jb_free(&jb);
    return rc;
}

int tripi_http_conn_send_openai_error(TriPiHttpConn *conn, int status,
                                      const char *status_text, const char *msg) {
    return conn_send_openai_error_ex(conn, status, status_text, NULL, msg);
}

int tripi_http_conn_send_openai_error_param(TriPiHttpConn *conn, int status,
                                            const char *status_text, const char *param,
                                            const char *msg) {
    const char *code = (param && strcmp(param, "model") == 0)
                     ? "model_not_found" : "unsupported_parameter";
    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 256u);
    tripi_format_error(&jb, "invalid_request_error", code, param, msg);
    int rc = tripi_http_conn_send_json(conn, status, status_text, jb.buf, jb.len);
    tripi_jb_free(&jb);
    return rc;
}

static int conn_send_ollama_error_ex(TriPiHttpConn *conn, int status, const char *status_text,
                                     const char *extra_headers, const char *msg) {
    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 256u);
    tripi_jb_puts(&jb, "{\"error\":");
    tripi_jb_cstr(&jb, msg ? msg : "unknown error");
    tripi_jb_putc(&jb, '}');
    int rc = tripi_http_conn_send_json_ex(conn, status, status_text, extra_headers, jb.buf, jb.len);
    tripi_jb_free(&jb);
    return rc;
}

int tripi_http_conn_send_ollama_error(TriPiHttpConn *conn, int status,
                                      const char *status_text, const char *msg) {
    return conn_send_ollama_error_ex(conn, status, status_text, NULL, msg);
}

static int conn_send_anthropic_error_ex(TriPiHttpConn *conn, int status, const char *status_text,
                                        const char *extra_headers, const char *msg) {
    const char *type = "invalid_request_error";
    if (status == 401) {
        type = "authentication_error";
    } else if (status == 403) {
        type = "permission_error";
    } else if (status == 404) {
        type = "not_found_error";
    } else if (status == 413) {
        type = "request_too_large";
    } else if (status == 429) {
        type = "rate_limit_error";
    } else if (status == 503 || status == 529) {
        type = "overloaded_error";
    } else if (status >= 500 && status < 600) {
        type = "api_error";
    }
    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 256u);
    tripi_jb_puts(&jb, "{\"type\":\"error\",\"error\":{\"type\":");
    tripi_jb_cstr(&jb, type);
    tripi_jb_puts(&jb, ",\"message\":");
    tripi_jb_cstr(&jb, msg ? msg : "unknown error");
    tripi_jb_puts(&jb, "}}");
    int rc = tripi_http_conn_send_json_ex(conn, status, status_text, extra_headers, jb.buf, jb.len);
    tripi_jb_free(&jb);
    return rc;
}

static int conn_send_gemini_error_ex(TriPiHttpConn *conn, int status, const char *status_text,
                                     const char *extra_headers, const char *msg) {
    const char *gst = "INVALID_ARGUMENT";
    if (status == 401) {
        gst = "UNAUTHENTICATED";
    } else if (status == 403) {
        gst = "PERMISSION_DENIED";
    } else if (status == 404) {
        gst = "NOT_FOUND";
    } else if (status == 408) {
        gst = "DEADLINE_EXCEEDED";
    } else if (status == 429) {
        gst = "RESOURCE_EXHAUSTED";
    } else if (status == 503) {
        gst = "UNAVAILABLE";
    } else if (status >= 500 && status < 600) {
        gst = "INTERNAL";
    }
    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 256u);
    tripi_jb_printf(&jb, "{\"error\":{\"code\":%d,\"message\":", status);
    tripi_jb_cstr(&jb, msg ? msg : "unknown error");
    tripi_jb_puts(&jb, ",\"status\":");
    tripi_jb_cstr(&jb, gst);
    tripi_jb_puts(&jb, "}}");
    int rc = tripi_http_conn_send_json_ex(conn, status, status_text, extra_headers, jb.buf, jb.len);
    tripi_jb_free(&jb);
    return rc;
}

static int conn_send_error_for_path_ex(TriPiHttpConn *conn, const char *path,
                                       int status, const char *status_text,
                                       const char *extra_headers, const char *msg) {
    switch (tripi_http_error_shape_for_path(path)) {
        case TRIPI_HTTP_ERR_SHAPE_OLLAMA:
            return conn_send_ollama_error_ex(conn, status, status_text, extra_headers, msg);
        case TRIPI_HTTP_ERR_SHAPE_ANTHROPIC:
            return conn_send_anthropic_error_ex(conn, status, status_text, extra_headers, msg);
        case TRIPI_HTTP_ERR_SHAPE_GEMINI:
            return conn_send_gemini_error_ex(conn, status, status_text, extra_headers, msg);
        case TRIPI_HTTP_ERR_SHAPE_OPENAI:
        default:
            return conn_send_openai_error_ex(conn, status, status_text, extra_headers, msg);
    }
}

int tripi_http_conn_send_error_for_path(TriPiHttpConn *conn, const char *path,
                                        int status, const char *status_text, const char *msg) {
    return conn_send_error_for_path_ex(conn, path, status, status_text, NULL, msg);
}

/* ============================================================================
 * Router Registration (Duplicate, Shadow & Overflow Validation)
 * ============================================================================ */

void tripi_http_router_init(TriPiHttpRouter *r, const TriPiHttpTransport *tp) {
    if (!r) return;
    memset(r, 0, sizeof(*r));
    if (tp) {
        r->tp = *tp;
    } else {
        r->tp.stop_efd       = -1;
        r->tp.max_body_bytes = TRIPI_HTTP_DEFAULT_MAX_BODY_BYTES;
    }
    r->limits = sanitize_limits(NULL, &r->tp);
    tripi_http_server_config_default(&r->server_cfg);
    r->server_cfg_set = false;
}

void tripi_http_router_set_limits(TriPiHttpRouter *r, const TriPiHttpLimits *limits) {
    if (!r) return;
    r->limits = sanitize_limits(limits, &r->tp);
}

void tripi_http_router_set_server_config(TriPiHttpRouter *r, const TriPiHttpServerConfig *cfg) {
    if (!r || !cfg) return;
    r->server_cfg = *cfg;
    tripi_http_server_config_sanitize(&r->server_cfg);
    r->server_cfg_set = true;
}

void tripi_http_router_set_authz(TriPiHttpRouter *r, TriPiHttpAuthzFn authz, void *ctx) {
    if (!r) return;
    r->authz     = authz;
    r->authz_ctx = ctx;
}

void tripi_http_router_set_admit(TriPiHttpRouter *r, TriPiHttpAdmitFn admit, void *ctx) {
    if (!r) return;
    r->admit     = admit;
    r->admit_ctx = ctx;
}

void tripi_http_router_set_logger(TriPiHttpRouter *r, TriPiHttpLogFn log_fn, void *ctx,
                                  bool stderr_fallback) {
    if (!r) return;
    r->log_fn            = log_fn;
    r->log_ctx           = ctx;
    r->enable_stderr_log = stderr_fallback;
}

static bool routes_conflict(const TriPiHttpRoute *a, const char *method,
                            const char *path, bool prefix) {
    if (strcmp(a->method, method) != 0) return false;
    /* Exact duplicate path */
    if (strcmp(a->path, path) == 0) return true;
    size_t la = strlen(a->path);
    size_t lb = strlen(path);
    /* Existing prefix shadows new exact or narrower prefix */
    if (a->prefix && lb >= la && memcmp(path, a->path, la) == 0) return true;
    /* New prefix shadows existing exact or narrower prefix */
    if (prefix && la >= lb && memcmp(a->path, path, lb) == 0) return true;
    return false;
}

static int router_add_internal(TriPiHttpRouter *r, const char *method, const char *path,
                               bool prefix, uint32_t flags, size_t max_body_bytes,
                               TriPiHttpRouteFn handler, TriPiHttpConnRouteFn conn_handler,
                               const TriPiHttpStreamSink *stream_sink, void *ctx) {
    if (!r || !method || !method[0] || !path || path[0] != '/') return -1;
    int kind_count = (handler ? 1 : 0) + (conn_handler ? 1 : 0) + (stream_sink ? 1 : 0);
    if (kind_count != 1) return -1;
    if (stream_sink && (!stream_sink->on_chunk || !stream_sink->on_finish)) return -1;
    if (r->n_routes < 0 || r->n_routes >= TRIPI_HTTP_MAX_ROUTES) return -1;

    /* Validate method token & path characters */
    size_t mlen = strlen(method);
    if (mlen >= sizeof(((TriPiHttpReq *)0)->method)) return -1;
    for (size_t i = 0; i < mlen; i++) {
        if (!is_tchar((unsigned char)method[i])) return -1;
    }
    size_t plen = strlen(path);
    if (plen >= sizeof(((TriPiHttpReq *)0)->path)) return -1;
    for (size_t i = 0; i < plen; i++) {
        unsigned char c = (unsigned char)path[i];
        if (c < 0x21u || c >= 0x7Fu || c == '?' || c == '#') return -1;
    }

    /* Reject duplicate or shadowed routes */
    for (int i = 0; i < r->n_routes; i++) {
        if (routes_conflict(&r->routes[i], method, path, prefix)) {
            return -1;
        }
    }

    /* Legacy compatibility: GET /health and GET /ready registered without explicit flags default to PUBLIC|CONTROL */
    if (flags == TRIPI_HTTP_ROUTE_NONE && !prefix && strcmp(method, "GET") == 0 &&
        (strcmp(path, "/health") == 0 || strcmp(path, "/ready") == 0)) {
        flags = TRIPI_HTTP_ROUTE_PUBLIC | TRIPI_HTTP_ROUTE_CONTROL;
    }

    TriPiHttpRoute *rt = &r->routes[r->n_routes++];
    memset(rt, 0, sizeof(*rt));
    rt->method         = method;
    rt->path           = path;
    rt->prefix         = prefix;
    rt->flags          = flags;
    rt->max_body_bytes = max_body_bytes;
    rt->handler        = handler;
    rt->conn_handler   = conn_handler;
    if (stream_sink) {
        rt->is_stream   = true;
        rt->stream_sink = *stream_sink;
    }
    rt->ctx            = ctx;
    return 0;
}

int tripi_http_router_add(TriPiHttpRouter *r, const char *method, const char *path,
                          bool prefix, TriPiHttpRouteFn handler, void *ctx) {
    return router_add_internal(r, method, path, prefix, TRIPI_HTTP_ROUTE_NONE, 0u,
                               handler, NULL, NULL, ctx);
}

int tripi_http_router_add_conn(TriPiHttpRouter *r, const char *method, const char *path,
                               bool prefix, uint32_t flags,
                               TriPiHttpConnRouteFn handler, void *ctx) {
    return router_add_internal(r, method, path, prefix, flags, 0u,
                               NULL, handler, NULL, ctx);
}

int tripi_http_router_add_conn_body(TriPiHttpRouter *r, const char *method, const char *path,
                                    bool prefix, uint32_t flags, size_t max_body_bytes,
                                    TriPiHttpConnRouteFn handler, void *ctx) {
    return router_add_internal(r, method, path, prefix, flags, max_body_bytes,
                               NULL, handler, NULL, ctx);
}

int tripi_http_router_add_stream(TriPiHttpRouter *r, const char *method, const char *path,
                                 bool prefix, uint32_t flags, size_t max_body_bytes,
                                 const TriPiHttpStreamSink *sink, void *ctx) {
    if (!sink || !sink->on_chunk || !sink->on_finish) return -1;
    return router_add_internal(r, method, path, prefix, flags, max_body_bytes,
                               NULL, NULL, sink, ctx);
}

/* Pure read-only route lookup; also collects Allow header if path exists for other methods. */
static const TriPiHttpRoute *router_match(const TriPiHttpRouter *r,
                                          const char *method, const char *path,
                                          bool *out_path_other_method,
                                          char *out_allow, size_t allow_cap) {
    if (out_path_other_method) *out_path_other_method = false;
    if (out_allow && allow_cap > 0u) out_allow[0] = '\0';
    if (!r || !method || !path) return NULL;

    const TriPiHttpRoute *best = NULL;
    size_t best_len = 0u;
    size_t allow_w  = 0u;

    for (int i = 0; i < r->n_routes; i++) {
        const TriPiHttpRoute *rt = &r->routes[i];
        size_t rlen = strlen(rt->path);
        bool path_match = rt->prefix
            ? (strncmp(path, rt->path, rlen) == 0)
            : (strcmp(path, rt->path) == 0);
        if (!path_match) continue;

        if (strcmp(method, rt->method) == 0) {
            if (!rt->prefix) {
                return rt; /* Exact match wins immediately */
            }
            if (!best || rlen > best_len) {
                best     = rt;
                best_len = rlen;
            }
        } else {
            if (out_path_other_method) *out_path_other_method = true;
            if (out_allow && allow_cap > 1u) {
                if (strstr(out_allow, rt->method) == NULL) {
                    int n = snprintf(out_allow + allow_w, allow_cap - allow_w, "%s%s",
                                     allow_w > 0u ? ", " : "", rt->method);
                    if (n > 0 && allow_w + (size_t)n < allow_cap) allow_w += (size_t)n;
                }
            }
        }
    }
    return best;
}

size_t tripi_http_router_body_limit(const TriPiHttpRouter *r, const char *method,
                                    const char *path, size_t default_bytes) {
    if (!r || !method || !path) return default_bytes;
    const TriPiHttpRoute *rt = router_match(r, method, path, NULL, NULL, 0u);
    if (!rt || rt->max_body_bytes == 0u) return default_bytes;
    return rt->max_body_bytes;
}

/* ============================================================================
 * Two-Phase Connection Dispatch (Headers + Auth/Route BEFORE Body Allocation)
 * ============================================================================ */

static void conn_emit_log(const TriPiHttpRouter *r, const TriPiHttpConn *conn) {
    if (!r || !conn) return;
    if (!r->log_fn && !r->enable_stderr_log) return;

    TriPiHttpLogEntry le;
    memset(&le, 0, sizeof(le));
    le.request_id     = conn->req.request_id;
    le.method         = conn->req.method;
    le.route          = conn->sanitized_route[0] ? conn->sanitized_route : conn->req.path;
    le.status         = conn->final_status;
    le.interim_status = conn->last_interim_status;
    le.duration_ms    = (tripi_mono_sec() - conn->req_start_mono) * 1e3;
    if (le.duration_ms < 0.0) le.duration_ms = 0.0;
    le.bytes_written  = conn->bytes_written;
    le.write_error    = conn->write_error;
    le.authenticated  = conn->authenticated;
    le.close_reason   = conn->close_reason;

    if (r->log_fn) {
        r->log_fn(&le, r->log_ctx);
    } else if (r->enable_stderr_log) {
        char line[512];
        if (tripi_http_format_log_line(&le, line, sizeof(line)) > 0) {
            fprintf(stderr, "%s\n", line);
        }
    }
}

static bool cors_method_allowed(const char *m) {
    if (!m || !m[0]) return true;
    return (strcmp(m, "GET") == 0 || strcmp(m, "POST") == 0 ||
            strcmp(m, "DELETE") == 0 || strcmp(m, "HEAD") == 0 ||
            strcmp(m, "OPTIONS") == 0);
}

static bool cors_headers_list_valid(const char *s) {
    if (!s || !s[0]) return true;
    size_t len = strlen(s);
    size_t i = 0u;
    while (i < len) {
        while (i < len && (s[i] == ' ' || s[i] == '\t')) i++;
        size_t start = i;
        while (i < len && s[i] != ',') i++;
        size_t end = i;
        while (end > start && (s[end - 1u] == ' ' || s[end - 1u] == '\t')) end--;
        if (end == start) return false; /* empty header item in comma list */
        for (size_t k = start; k < end; k++) {
            if (!is_tchar((unsigned char)s[k])) return false;
        }
        if (i < len && s[i] == ',') i++;
    }
    return true;
}

static void legacy_authz_check(const TriPiHttpRouter *r, const TriPiHttpReq *req,
                               const TriPiHttpRoute *matched_route,
                               TriPiHttpAuthzDecision *dec) {
    memset(dec, 0, sizeof(*dec));
    dec->action = TRIPI_HTTP_AUTHZ_ALLOW;

    if (!r->tp.api_key || !r->tp.api_key[0]) {
        return; /* auth disabled */
    }
    /* Public routes (e.g. GET /health) bypass auth; unknown routes MUST still authenticate */
    if (matched_route && (matched_route->flags & TRIPI_HTTP_ROUTE_PUBLIC)) {
        return;
    }

    char expect[320];
    int el = snprintf(expect, sizeof(expect), "Bearer %s", r->tp.api_key);
    bool ok = false;
    bool is_gemini = (strncmp(req->path, "/v1beta/models/", 15u) == 0);
    if (el > 0 && (size_t)el < sizeof(expect)) {
        if (is_gemini && req->has_goog_api_key_hdr) {
            if (!req->goog_api_key_hdr_dup && !req->goog_api_key_hdr_truncated &&
                req->goog_api_key_hdr[0] != '\0') {
                bool g_ok = ct_streq(req->goog_api_key_hdr, r->tp.api_key);
                if (req->has_auth_hdr) {
                    ok = g_ok && ct_streq(req->auth, expect);
                } else if (req->has_api_key_hdr) {
                    ok = g_ok && ct_streq(req->api_key_hdr, r->tp.api_key);
                } else {
                    ok = g_ok;
                }
            }
        } else if (req->has_auth_hdr && ct_streq(req->auth, expect)) {
            ok = true;
        } else if (req->has_api_key_hdr && ct_streq(req->api_key_hdr, r->tp.api_key)) {
            ok = true;
        }
    }
    http_secure_zero(expect, sizeof(expect));

    if (ok) {
        dec->authenticated = true;
        dec->action        = TRIPI_HTTP_AUTHZ_ALLOW;
    } else {
        dec->action      = TRIPI_HTTP_AUTHZ_DENY;
        dec->status      = 401;
        dec->status_text = "Unauthorized";
        dec->message     = "missing or invalid Bearer token";
    }
}

static int conn_ensure_rx_buf(TriPiHttpConn *conn) {
    if (conn->rx_buf) return 0;
    size_t cap = 4096u;
    if (cap > conn->limits.max_conn_buffer_bytes) cap = conn->limits.max_conn_buffer_bytes;
    conn->rx_buf = (uint8_t *)malloc(cap);
    if (!conn->rx_buf) return -1;
    conn->rx_cap = cap;
    conn->rx_pos = 0u;
    conn->rx_len = 0u;
    return 0;
}

static void conn_compact_rx(TriPiHttpConn *conn) {
    if (conn->rx_pos == 0u) return;
    size_t rem = (conn->rx_len > conn->rx_pos) ? (conn->rx_len - conn->rx_pos) : 0u;
    if (rem > 0u) memmove(conn->rx_buf, conn->rx_buf + conn->rx_pos, rem);
    conn->rx_pos = 0u;
    conn->rx_len = rem;
}

static int conn_read_more(TriPiHttpConn *conn, double deadline_mono, size_t max_read,
                          int extra_stop_fd, int *out_poll_rc) {
    if (out_poll_rc) *out_poll_rc = 1;
    if (conn_ensure_rx_buf(conn) != 0) return -3; /* OOM */
    conn_compact_rx(conn);

    if (conn->rx_len == conn->rx_cap ||
        (max_read > (conn->rx_cap - conn->rx_len) && conn->rx_cap < conn->limits.max_conn_buffer_bytes)) {
        if (conn->rx_len == conn->rx_cap && conn->rx_cap >= conn->limits.max_conn_buffer_bytes) {
            return -4; /* connection buffer full */
        }
        size_t want = (max_read > 0u) ? (conn->rx_len + max_read) : (conn->rx_cap * 2u);
        size_t ncap = conn->rx_cap;
        while (ncap < want && ncap < conn->limits.max_conn_buffer_bytes) {
            ncap *= 2u;
        }
        if (ncap > conn->limits.max_conn_buffer_bytes) ncap = conn->limits.max_conn_buffer_bytes;
        if (ncap > conn->rx_cap) {
            uint8_t *nb = (uint8_t *)realloc(conn->rx_buf, ncap);
            if (!nb) return -3;
            conn->rx_buf = nb;
            conn->rx_cap = ncap;
        }
    }

    size_t avail = conn->rx_cap - conn->rx_len;
    if (max_read > 0u && avail > max_read) avail = max_read;

    if (conn->io_tp.ops && conn->io_tp.ops->read) {
        short want_ev = POLLIN;
        for (;;) {
            bool has_pending = (conn->io_tp.ops->pending &&
                                conn->io_tp.ops->pending(conn->io_tp.impl) > 0u);
            if (!has_pending) {
                int pr = poll_fd_until_ex(&conn->tp, conn->fd, want_ev, deadline_mono, extra_stop_fd);
                if (out_poll_rc) *out_poll_rc = pr;
                if (pr <= 0) return -2;
            }
            TriPiTransportIoStatus st = TRIPI_TP_IO_OK;
            ssize_t n = conn->io_tp.ops->read(conn->io_tp.impl, conn->rx_buf + conn->rx_len, avail, 0, &st);
            if (n > 0) {
                conn->rx_len += (size_t)n;
                return 1;
            }
            if (n == 0 || st == TRIPI_TP_IO_EOF) return 0;
            if (st == TRIPI_TP_IO_SHUTDOWN) {
                if (out_poll_rc) *out_poll_rc = -1;
                return -2;
            }
            if (st == TRIPI_TP_IO_WOULD_BLOCK || st == TRIPI_TP_IO_WANT_WRITE) {
                if (tripi_mono_sec() >= deadline_mono) {
                    if (out_poll_rc) *out_poll_rc = 0;
                    return -2;
                }
                want_ev = (st == TRIPI_TP_IO_WANT_WRITE) ? POLLOUT : POLLIN;
                continue;
            }
            if (out_poll_rc) *out_poll_rc = -2;
            return -2;
        }
    }

    int pr = poll_fd_until_ex(&conn->tp, conn->fd, POLLIN, deadline_mono, extra_stop_fd);
    if (out_poll_rc) *out_poll_rc = pr;
    if (pr <= 0) return -2; /* timeout / shutdown / err */

    for (;;) {
        ssize_t n = recv(conn->fd, conn->rx_buf + conn->rx_len, avail, 0);
        if (n > 0) {
            conn->rx_len += (size_t)n;
            return 1;
        }
        if (n == 0) return 0; /* EOF */
        if (errno == EINTR) continue;
        if (errno == EAGAIN || errno == EWOULDBLOCK) {
            pr = poll_fd_until_ex(&conn->tp, conn->fd, POLLIN, deadline_mono, extra_stop_fd);
            if (out_poll_rc) *out_poll_rc = pr;
            if (pr == 1) continue;
            return -2;
        }
        return -2;
    }
}

typedef struct {
    TriPiHttpConn        *conn;
    const TriPiHttpRoute *rt;
    void                 *stream_ctx;
} HttpStreamBridgeCtx;

static int http_stream_route_chunk_bridge(const uint8_t *data, size_t len, void *ctx) {
    HttpStreamBridgeCtx *sb = (HttpStreamBridgeCtx *)ctx;
    if (!sb || !sb->rt || !sb->rt->stream_sink.on_chunk) return -1;
    return sb->rt->stream_sink.on_chunk(sb->conn, &sb->conn->req, data, len,
                                        sb->rt->ctx, sb->stream_ctx);
}

int tripi_http_conn_dispatch_one(const TriPiHttpRouter *r, TriPiHttpConn *conn) {
    if (!r || !conn || conn->fd < 0) return -1;

    /* Inherit router-level keep-alive config if not explicitly overridden on conn */
    if (r->server_cfg_set && !conn->server_cfg_set) {
        conn->keep_alive_ms         = r->server_cfg.keep_alive_ms;
        if (r->server_cfg.keep_alive_ms > 0u) conn->allow_keep_alive = true;
        conn->max_requests_per_conn = r->server_cfg.max_requests_per_conn;
        conn->keep_alive_high_water = r->server_cfg.keep_alive_high_water;
        conn->server_cfg_set        = true;
    }

    /* Reset ALL per-request state cleanly while preserving unread pipelined rx_buf bytes
     * and cumulative connection counters. Zero credential/principal/header carry-over. */
    tripi_http_conn_run_cleanups(conn);
    conn->principal_ctx           = NULL;
    tripi_http_req_free(&conn->req);
    memset(&conn->req, 0, sizeof(conn->req));
    conn->matched_route           = NULL;
    conn->sanitized_route[0]      = '\0';
    conn->headers_sent            = false;
    conn->stream_mode             = false;
    conn->write_error             = false;
    conn->authenticated           = false;
    conn->auth_failed             = false;
    conn->keep_alive_next         = false;
    conn->pre_body_phase          = true;
    conn->body_complete           = false;
    conn->response_self_delimited = false;
    conn->final_status            = 0;
    conn->last_interim_status     = 0;
    conn->bytes_written           = 0u;
    conn->close_reason            = TRIPI_HTTP_CLOSE_NONE;
    conn->req_start_mono          = tripi_mono_sec();
    conn->cors_allow_origin[0]    = '\0';
    conn->cors_vary_origin        = false;
    conn->cors_allow_credentials  = false;
    conn->write_deadline_mono     = 0.0;

    TriPiHttpParser parser;
    tripi_http_parser_init(&parser, conn->limits.max_header_bytes);

    int ret = -1;
    bool got_any_byte = false;
    bool emit_log     = false;

    /* ---- PHASE 1: Incremental Header Read & Strict Framing Validation ----
     * Processes already-buffered pipelined bytes BEFORE blocking on poll(). */
    int idle_ms = (conn->requests_handled > 0u && conn->keep_alive_ms > 0u)
                ? (int)conn->keep_alive_ms
                : conn->limits.idle_timeout_ms;
    double idle_deadline = conn->req_start_mono + (double)idle_ms * 1e-3;
    double hdr_deadline  = 0.0;
    TriPiHttpParseResult pr = TRIPI_HTTP_PARSE_NEED_DATA;

    while (pr == TRIPI_HTTP_PARSE_NEED_DATA) {
        if (conn->rx_pos < conn->rx_len) {
            if (!got_any_byte) {
                if (conn->pool && conn->pool_handle.slot >= 0 &&
                    !tripi_http_conn_pool_set_active(conn->pool, conn->pool_handle, true,
                                                     conn->requests_handled > 0u)) {
                    conn->close_reason = TRIPI_HTTP_CLOSE_EVICTED;
                    goto done;
                }
                got_any_byte = true;
                hdr_deadline = tripi_mono_sec() + (double)conn->limits.header_timeout_ms * 1e-3;
                if (conn->on_activity) {
                    conn->on_activity(conn, true, conn->on_activity_ctx);
                }
            }
            size_t cons = 0u;
            pr = tripi_http_parser_feed(&parser,
                                        conn->rx_buf + conn->rx_pos,
                                        conn->rx_len - conn->rx_pos,
                                        &cons);
            conn->rx_pos += cons;
            if (conn->rx_pos == conn->rx_len) {
                conn->rx_pos = 0u;
                conn->rx_len = 0u;
            }
            if (pr != TRIPI_HTTP_PARSE_NEED_DATA) break;
        }

        double dl = got_any_byte ? hdr_deadline : idle_deadline;
        int extra_stop = got_any_byte ? -1 : conn->idle_stop_efd;
        int poll_rc = 1;
        int rr = conn_read_more(conn, dl, 0u, extra_stop, &poll_rc);
        if (rr == 1) continue;
        if (rr == 0) {
            if (!got_any_byte) {
                if (conn->pool && conn->pool_handle.slot >= 0 &&
                    tripi_http_conn_pool_was_evicted(conn->pool, conn->pool_handle)) {
                    conn->close_reason = TRIPI_HTTP_CLOSE_EVICTED;
                } else {
                    conn->close_reason = TRIPI_HTTP_CLOSE_EOF_IDLE;
                }
                goto done;
            }
            (void)tripi_http_parser_eof(&parser);
            tripi_http_parser_take_req(&parser, &conn->req);
            conn_ensure_request_id(conn);
            tripi_http_sanitize_route(conn->req.path, conn->sanitized_route, sizeof(conn->sanitized_route));
            conn->close_reason = TRIPI_HTTP_CLOSE_EOF_INCOMPLETE;
            (void)tripi_http_conn_send_error_for_path(conn, conn->req.path, 400, "Bad Request",
                                                      "incomplete HTTP request headers");
            emit_log = true;
            ret = -1;
            goto done;
        }
        if (rr == -3) {
            conn_ensure_request_id(conn);
            conn->close_reason = TRIPI_HTTP_CLOSE_PROTOCOL_ERROR;
            (void)tripi_http_conn_send_error_for_path(conn, parser.req.path, 500,
                                                      "Internal Server Error", "out of memory");
            emit_log = true;
            ret = -1;
            goto done;
        }
        if (rr == -4) {
            conn_ensure_request_id(conn);
            conn->close_reason = TRIPI_HTTP_CLOSE_PROTOCOL_ERROR;
            (void)tripi_http_conn_send_error_for_path(conn, parser.req.path, 431,
                                                      "Request Header Fields Too Large",
                                                      "connection receive buffer limit exceeded");
            emit_log = true;
            ret = -1;
            goto done;
        }
        /* poll_rc: 0 = timeout, -1 = shutdown, -2 = io err */
        if (poll_rc == -1) {
            conn->close_reason = TRIPI_HTTP_CLOSE_SHUTDOWN;
            goto done;
        }
        if (poll_rc == 0) {
            if (!got_any_byte) {
                conn->close_reason = TRIPI_HTTP_CLOSE_IDLE_TIMEOUT;
                goto done;
            }
            tripi_http_parser_take_req(&parser, &conn->req);
            conn_ensure_request_id(conn);
            tripi_http_sanitize_route(conn->req.path, conn->sanitized_route, sizeof(conn->sanitized_route));
            conn->close_reason = TRIPI_HTTP_CLOSE_HEADER_TIMEOUT;
            (void)tripi_http_conn_send_error_for_path(conn, conn->req.path, 408, "Request Timeout",
                                                      "header read deadline exceeded");
            emit_log = true;
            ret = -1;
            goto done;
        }
        if (!got_any_byte && conn->pool && conn->pool_handle.slot >= 0 &&
            tripi_http_conn_pool_was_evicted(conn->pool, conn->pool_handle)) {
            conn->close_reason = TRIPI_HTTP_CLOSE_EVICTED;
            goto done;
        }
        conn->close_reason = TRIPI_HTTP_CLOSE_EOF_INCOMPLETE;
        goto done;
    }

    emit_log = true;

    if (pr == TRIPI_HTTP_PARSE_ERROR) {
        tripi_http_parser_take_req(&parser, &conn->req);
        conn_ensure_request_id(conn);
        tripi_http_sanitize_route(conn->req.path, conn->sanitized_route, sizeof(conn->sanitized_route));
        conn->close_reason = TRIPI_HTTP_CLOSE_PROTOCOL_ERROR;
        int st = parser.err_status > 0 ? parser.err_status : 400;
        int s_rc = tripi_http_conn_send_error_for_path(conn, conn->req.path, st,
                                                       default_status_text(st), parser.err_msg);
        ret = (s_rc == TRIPI_HTTP_SEND_OK) ? 0 : -1;
        goto done;
    }

    /* ---- PHASE 2: Pre-Body Processing (Request-ID, CORS, Route Match, Auth/Authz, Size) ---- */
    /* Snapshot parsed headers into conn->req (body is still NULL, ZERO bytes allocated/read!) */
    conn->req = parser.req;
    conn->req.body     = NULL;
    conn->req.body_len = 0u;
    conn_ensure_request_id(conn);
    /* Mirror assigned request_id back onto parser.req so take_req preserves it */
    memcpy(parser.req.request_id, conn->req.request_id, sizeof(parser.req.request_id));
    parser.req.request_id_from_client = conn->req.request_id_from_client;

    bool has_req_body = (conn->req.content_length > 0u || conn->req.transfer_encoding_chunked);
    if (!has_req_body) {
        conn->body_complete = true;
    }

    /* 2.0 Reject truncated query string (414 URI Too Long) and duplicate/truncated Origin (400) */
    if (conn->req.query_truncated) {
        tripi_http_sanitize_route(conn->req.path, conn->sanitized_route, sizeof(conn->sanitized_route));
        conn->close_reason = TRIPI_HTTP_CLOSE_PROTOCOL_ERROR;
        int s_rc = tripi_http_conn_send_error_for_path(conn, conn->req.path, 414,
                                                       "URI Too Long",
                                                       "request query string exceeds server limit");
        conn->requests_handled++;
        ret = (s_rc == TRIPI_HTTP_SEND_OK) ? 0 : -1;
        goto done;
    }
    if (conn->req.origin_dup || conn->req.origin_truncated) {
        tripi_http_sanitize_route(conn->req.path, conn->sanitized_route, sizeof(conn->sanitized_route));
        conn->close_reason = TRIPI_HTTP_CLOSE_PROTOCOL_ERROR;
        int s_rc = tripi_http_conn_send_error_for_path(conn, conn->req.path, 400,
                                                       "Bad Request",
                                                       "malformed, oversized, or duplicate Origin header");
        conn->requests_handled++;
        ret = (s_rc == TRIPI_HTTP_SEND_OK) ? 0 : -1;
        goto done;
    }

    /* 2.1 CORS preflight validation & response (before body read; routed through r->authz!) */
    if (strcmp(conn->req.method, "OPTIONS") == 0) {
        tripi_http_sanitize_route(conn->req.path, conn->sanitized_route, sizeof(conn->sanitized_route));
        if (has_req_body) {
            conn->close_reason = TRIPI_HTTP_CLOSE_PROTOCOL_ERROR;
            int s_rc = tripi_http_conn_send_error_for_path(conn, conn->req.path, 400, "Bad Request",
                                                           "OPTIONS preflight must not carry a request body");
            ret = (s_rc == TRIPI_HTTP_SEND_OK) ? 0 : -1;
            goto done;
        }
        if (conn->req.cors_req_method_dup || conn->req.cors_req_headers_dup ||
            conn->req.cors_req_headers_truncated) {
            conn->close_reason = TRIPI_HTTP_CLOSE_PROTOCOL_ERROR;
            int s_rc = tripi_http_conn_send_error_for_path(conn, conn->req.path, 400, "Bad Request",
                                                           "malformed, oversized, or duplicate CORS preflight header");
            ret = (s_rc == TRIPI_HTTP_SEND_OK) ? 0 : -1;
            goto done;
        }
        if (r->authz) {
            TriPiHttpAuthzDecision opt_dec;
            memset(&opt_dec, 0, sizeof(opt_dec));
            r->authz(conn, &conn->req, NULL, &opt_dec, r->authz_ctx);
            if (opt_dec.action != TRIPI_HTTP_AUTHZ_ALLOW) {
                int st = (opt_dec.status >= 400 && opt_dec.status <= 599) ? opt_dec.status : 403;
                conn->auth_failed = true;
                const char *st_text = (opt_dec.status_text && opt_dec.status_text[0])
                                    ? opt_dec.status_text : default_status_text(st);
                const char *emsg = (opt_dec.message && opt_dec.message[0])
                                 ? opt_dec.message : "CORS preflight rejected";
                const char *extra = (st == 405) ? "Allow: GET, POST, DELETE, HEAD, OPTIONS\r\n" : NULL;
                int s_rc = conn_send_error_for_path_ex(conn, conn->req.path, st, st_text, extra, emsg);
                conn->requests_handled++;
                conn->close_reason = (s_rc == TRIPI_HTTP_SEND_OK)
                                   ? TRIPI_HTTP_CLOSE_COMPLETE : TRIPI_HTTP_CLOSE_WRITE_ERROR;
                ret = (s_rc == TRIPI_HTTP_SEND_OK) ? 0 : -1;
                goto done;
            }
            const char *preflight_hdrs = opt_dec.cors_preflight_headers[0]
                                       ? opt_dec.cors_preflight_headers : NULL;
            if (!preflight_hdrs && opt_dec.cors_allow_origin[0]) {
                snprintf(conn->cors_allow_origin, sizeof(conn->cors_allow_origin), "%s",
                         opt_dec.cors_allow_origin);
                conn->cors_vary_origin       = opt_dec.cors_vary_origin;
                conn->cors_allow_credentials = opt_dec.cors_allow_credentials;
            }
            int s_rc = tripi_http_conn_send_text_ex(conn, 204, "No Content", NULL,
                                                    preflight_hdrs, NULL, 0u);
            conn->requests_handled++;
            conn->close_reason = (s_rc == TRIPI_HTTP_SEND_OK)
                               ? TRIPI_HTTP_CLOSE_COMPLETE : TRIPI_HTTP_CLOSE_WRITE_ERROR;
            ret = (s_rc == TRIPI_HTTP_SEND_OK) ? 0 : -1;
            goto done;
        }
        /* Standalone router without r->authz: strict fail-closed (never emit wildcard '*') */
        if (!cors_headers_list_valid(conn->req.cors_req_headers)) {
            conn->close_reason = TRIPI_HTTP_CLOSE_PROTOCOL_ERROR;
            int s_rc = tripi_http_conn_send_error_for_path(conn, conn->req.path, 400, "Bad Request",
                                                           "invalid Access-Control-Request-Headers");
            ret = (s_rc == TRIPI_HTTP_SEND_OK) ? 0 : -1;
            goto done;
        }
        if (!cors_method_allowed(conn->req.cors_req_method)) {
            conn->close_reason = TRIPI_HTTP_CLOSE_COMPLETE;
            int s_rc = conn_send_error_for_path_ex(conn, conn->req.path, 405, "Method Not Allowed",
                                                   "Allow: GET, POST, DELETE, HEAD, OPTIONS\r\n",
                                                   "CORS preflight method not allowed");
            ret = (s_rc == TRIPI_HTTP_SEND_OK) ? 0 : -1;
            goto done;
        }
        char standalone_cors[512];
        standalone_cors[0] = '\0';
        if (conn->req.has_origin) {
            bool has_key = (r->tp.api_key && r->tp.api_key[0] != '\0');
            if (has_key || !is_localhost_origin_str(conn->req.origin)) {
                conn->auth_failed = true;
                int s_rc = tripi_http_conn_send_error_for_path(conn, conn->req.path, 403, "Forbidden",
                                                               "CORS origin not allowed");
                conn->requests_handled++;
                conn->close_reason = (s_rc == TRIPI_HTTP_SEND_OK)
                                   ? TRIPI_HTTP_CLOSE_COMPLETE : TRIPI_HTTP_CLOSE_WRITE_ERROR;
                ret = (s_rc == TRIPI_HTTP_SEND_OK) ? 0 : -1;
                goto done;
            }
            snprintf(standalone_cors, sizeof(standalone_cors),
                     "Access-Control-Allow-Origin: %s\r\n"
                     "Vary: Origin\r\n"
                     "Access-Control-Allow-Methods: GET, POST, DELETE, HEAD, OPTIONS\r\n"
                     "Access-Control-Allow-Headers: Authorization, Content-Type, X-Tenant-Id, X-TriPi-Tenant, X-API-Key, X-Request-ID\r\n",
                     conn->req.origin);
        }
        int s_rc = tripi_http_conn_send_text_ex(conn, 204, "No Content", NULL,
                                                standalone_cors[0] ? standalone_cors : NULL, NULL, 0u);
        conn->requests_handled++;
        conn->close_reason = (s_rc == TRIPI_HTTP_SEND_OK)
                           ? TRIPI_HTTP_CLOSE_COMPLETE : TRIPI_HTTP_CLOSE_WRITE_ERROR;
        ret = (s_rc == TRIPI_HTTP_SEND_OK) ? 0 : -1;
        goto done;
    }

    /* 2.2 Pure read-only route match (sets route template for authz + sanitized logging) */
    bool path_other_method = false;
    char allow_hdr[128];
    const TriPiHttpRoute *rt = router_match(r, conn->req.method, conn->req.path,
                                            &path_other_method, allow_hdr, sizeof(allow_hdr));
    conn->matched_route = rt;
    if (rt) {
        if (rt->prefix) {
            snprintf(conn->sanitized_route, sizeof(conn->sanitized_route), "%s*", rt->path);
        } else {
            snprintf(conn->sanitized_route, sizeof(conn->sanitized_route), "%s", rt->path);
        }
    } else {
        tripi_http_sanitize_route(conn->req.path, conn->sanitized_route, sizeof(conn->sanitized_route));
    }

    /* 2.3 Pre-body Auth/Authz hook (deterministic precedence: auth runs BEFORE 404/405/body!) */
    TriPiHttpAuthzDecision auth_dec;
    memset(&auth_dec, 0, sizeof(auth_dec));
    if (r->authz) {
        r->authz(conn, &conn->req, rt, &auth_dec, r->authz_ctx);
    } else {
        legacy_authz_check(r, &conn->req, rt, &auth_dec);
    }
    conn->authenticated = auth_dec.authenticated;

    if (auth_dec.action != TRIPI_HTTP_AUTHZ_ALLOW) {
        int st = (auth_dec.status >= 400 && auth_dec.status <= 599) ? auth_dec.status : 403;
        conn->auth_failed = true; /* ALWAYS close on auth/authz/quota denial */
        const char *st_text = (auth_dec.status_text && auth_dec.status_text[0])
                            ? auth_dec.status_text : default_status_text(st);
        const char *emsg = (auth_dec.message && auth_dec.message[0])
                         ? auth_dec.message
                         : ((st == 401) ? "missing or invalid credentials" : "access denied");
        char extra[64];
        extra[0] = '\0';
        if (auth_dec.retry_after_s > 0) {
            snprintf(extra, sizeof(extra), "Retry-After: %d\r\n", auth_dec.retry_after_s);
        }
        int s_rc = conn_send_error_for_path_ex(conn, conn->req.path, st, st_text,
                                               extra[0] ? extra : NULL, emsg);
        conn->requests_handled++;
        conn->close_reason = (s_rc == TRIPI_HTTP_SEND_OK)
                           ? TRIPI_HTTP_CLOSE_COMPLETE : TRIPI_HTTP_CLOSE_WRITE_ERROR;
        ret = (s_rc == TRIPI_HTTP_SEND_OK) ? 0 : -1;
        goto done;
    }

    /* Apply dynamic CORS headers ONLY after authz allowed the request (never on 401/403). */
    if (auth_dec.cors_allow_origin[0] != '\0') {
        snprintf(conn->cors_allow_origin, sizeof(conn->cors_allow_origin), "%s",
                 auth_dec.cors_allow_origin);
        conn->cors_vary_origin       = auth_dec.cors_vary_origin;
        conn->cors_allow_credentials = auth_dec.cors_allow_credentials;
    } else if (!r->authz && conn->req.has_origin &&
               (!r->tp.api_key || !r->tp.api_key[0]) &&
               is_localhost_origin_str(conn->req.origin)) {
        snprintf(conn->cors_allow_origin, sizeof(conn->cors_allow_origin), "%s",
                 conn->req.origin);
        conn->cors_vary_origin       = true;
        conn->cors_allow_credentials = false;
    }

    /* 2.4 Route existence check (BEFORE body allocation/read!) */
    if (!rt) {
        int s_rc = TRIPI_HTTP_SEND_ERR_IO;
        if (path_other_method && allow_hdr[0]) {
            char extra[160];
            snprintf(extra, sizeof(extra), "Allow: %s\r\n", allow_hdr);
            s_rc = conn_send_error_for_path_ex(conn, conn->req.path, 405, "Method Not Allowed",
                                               extra, "method not allowed");
        } else {
            s_rc = tripi_http_conn_send_error_for_path(conn, conn->req.path, 404, "Not Found",
                                                       "endpoint not found");
        }
        conn->requests_handled++;
        conn->close_reason = (s_rc == TRIPI_HTTP_SEND_OK)
                           ? TRIPI_HTTP_CLOSE_COMPLETE : TRIPI_HTTP_CLOSE_WRITE_ERROR;
        ret = (s_rc == TRIPI_HTTP_SEND_OK) ? 0 : -1;
        goto done;
    }

    /* 2.45 Pre-body admission gating (rechecked on EVERY request, incl. keep-alive) */
    if (r->admit) {
        TriPiHttpAuthzDecision admit_dec;
        memset(&admit_dec, 0, sizeof(admit_dec));
        admit_dec.action = TRIPI_HTTP_AUTHZ_ALLOW;
        r->admit(conn, &conn->req, rt, &admit_dec, r->admit_ctx);
        if (admit_dec.action != TRIPI_HTTP_AUTHZ_ALLOW) {
            int st = (admit_dec.status >= 400 && admit_dec.status <= 599) ? admit_dec.status : 503;
            const char *st_text = (admit_dec.status_text && admit_dec.status_text[0])
                                ? admit_dec.status_text : default_status_text(st);
            const char *emsg = (admit_dec.message && admit_dec.message[0])
                             ? admit_dec.message : "service unavailable";
            char extra[64];
            extra[0] = '\0';
            if (admit_dec.retry_after_s > 0) {
                snprintf(extra, sizeof(extra), "Retry-After: %d\r\n", admit_dec.retry_after_s);
            }
            int s_rc = conn_send_error_for_path_ex(conn, conn->req.path, st, st_text,
                                                   extra[0] ? extra : NULL, emsg);
            conn->requests_handled++;
            conn->close_reason = (s_rc == TRIPI_HTTP_SEND_OK)
                               ? TRIPI_HTTP_CLOSE_COMPLETE : TRIPI_HTTP_CLOSE_WRITE_ERROR;
            ret = (s_rc == TRIPI_HTTP_SEND_OK) ? 0 : -1;
            goto done;
        }
    }

    /* 2.5 Expect header validation */
    if (conn->req.has_expect && !conn->req.expect_100_continue) {
        int s_rc = tripi_http_conn_send_error_for_path(conn, conn->req.path, 417,
                                                       "Expectation Failed",
                                                       "unsupported Expect header");
        conn->requests_handled++;
        conn->close_reason = (s_rc == TRIPI_HTTP_SEND_OK)
                           ? TRIPI_HTTP_CLOSE_COMPLETE : TRIPI_HTTP_CLOSE_WRITE_ERROR;
        ret = (s_rc == TRIPI_HTTP_SEND_OK) ? 0 : -1;
        goto done;
    }

    /* 2.6 Pre-body size limit check & allocation/streaming setup via parser_begin_body[_stream] */
    size_t max_body = tripi_http_router_body_limit(r, conn->req.method, conn->req.path,
                                                   conn->limits.max_body_bytes);

    if (rt->is_stream) {
        /* H7 Incremental O(1)-Memory Streaming Body-Sink Route Dispatch */
        HttpStreamBridgeCtx sbridge;
        sbridge.conn       = conn;
        sbridge.rt         = rt;
        sbridge.stream_ctx = NULL;

        /* Validate declared Content-Length <= max_body_bytes BEFORE invoking on_begin()! */
        pr = tripi_http_parser_begin_body_stream(
            &parser,
            max_body,
            rt->stream_sink.max_chunks,
            rt->stream_sink.max_wire_bytes,
            NULL,
            NULL);
        if (pr == TRIPI_HTTP_PARSE_ERROR) {
            int st = parser.err_status > 0 ? parser.err_status : 413;
            int s_rc = tripi_http_conn_send_error_for_path(conn, conn->req.path, st,
                                                           default_status_text(st), parser.err_msg);
            conn->requests_handled++;
            conn->close_reason = (s_rc == TRIPI_HTTP_SEND_OK)
                               ? TRIPI_HTTP_CLOSE_PROTOCOL_ERROR : TRIPI_HTTP_CLOSE_WRITE_ERROR;
            ret = (s_rc == TRIPI_HTTP_SEND_OK) ? 0 : -1;
            goto done;
        }

        if (r->on_request) {
            r->on_request(&conn->req, r->on_request_ctx);
        }

        TriPiHttpConn *prev_tls = g_tls_active_conn;
        g_tls_active_conn = conn;

        if (rt->stream_sink.on_begin) {
            int brc = rt->stream_sink.on_begin(conn, &conn->req, rt->ctx, &sbridge.stream_ctx);
            if (brc != 0) {
                if (!conn->headers_sent) {
                    (void)tripi_http_conn_send_error_for_path(
                        conn, conn->req.path, 500, "Internal Server Error",
                        "streaming upload rejected at pre-flight");
                }
                g_tls_active_conn = prev_tls;
                conn->requests_handled++;
                conn->keep_alive_next = false;
                conn->close_reason = conn->write_error
                                   ? TRIPI_HTTP_CLOSE_WRITE_ERROR
                                   : TRIPI_HTTP_CLOSE_COMPLETE;
                ret = conn->write_error ? -1 : 0;
                goto done;
            }
        }

        /* Attach live on_chunk bridge now that on_begin succeeded. */
        parser.stream_cb  = http_stream_route_chunk_bridge;
        parser.stream_ctx = &sbridge;

        /* Send 100 Continue ONLY AFTER route match, authz, admission, size check, AND on_begin! */
        if (conn->req.expect_100_continue &&
            conn->req.http_major == 1u && conn->req.http_minor == 1u &&
            has_req_body) {
            bool need_continue = conn->req.transfer_encoding_chunked
                               ? (tripi_http_conn_unread_bytes(conn) == 0u)
                               : (tripi_http_conn_unread_bytes(conn) < conn->req.content_length);
            if (need_continue) {
                if (tripi_http_conn_send_interim(conn, 100, "Continue") != TRIPI_HTTP_SEND_OK) {
                    conn->req.body_len = parser.body_received;
                    if (rt->stream_sink.on_abort) {
                        rt->stream_sink.on_abort(conn, &conn->req,
                                                 TRIPI_HTTP_STREAM_ABORT_WRITE_ERROR,
                                                 rt->ctx, sbridge.stream_ctx);
                    }
                    g_tls_active_conn = prev_tls;
                    ret = -1;
                    goto done;
                }
            }
        }

        if (pr == TRIPI_HTTP_PARSE_NEED_DATA) {
            int bto_ms = (rt->stream_sink.body_timeout_ms > 0)
                       ? rt->stream_sink.body_timeout_ms
                       : conn->limits.body_timeout_ms;
            double body_deadline = tripi_mono_sec() + (double)bto_ms * 1e-3;
            while (pr == TRIPI_HTTP_PARSE_NEED_DATA) {
                if (conn->rx_pos < conn->rx_len) {
                    size_t cons = 0u;
                    pr = tripi_http_parser_feed(&parser,
                                                conn->rx_buf + conn->rx_pos,
                                                conn->rx_len - conn->rx_pos,
                                                &cons);
                    conn->rx_pos += cons;
                    if (conn->rx_pos == conn->rx_len) {
                        conn->rx_pos = 0u;
                        conn->rx_len = 0u;
                    }
                    if (pr != TRIPI_HTTP_PARSE_NEED_DATA) break;
                }
                size_t need = parser.req.transfer_encoding_chunked
                            ? 0u
                            : (parser.req.content_length - parser.body_received);
                int poll_rc = 1;
                int rr = conn_read_more(conn, body_deadline, need, -1, &poll_rc);
                if (rr == 1) continue;

                TriPiHttpStreamAbortReason abort_reason = TRIPI_HTTP_STREAM_ABORT_DISCONNECT;
                int err_st = 400;
                const char *err_st_txt = "Bad Request";
                const char *err_msg    = "incomplete HTTP request body";
                bool send_err          = true;

                if (rr == 0) {
                    (void)tripi_http_parser_eof(&parser);
                    conn->close_reason = TRIPI_HTTP_CLOSE_EOF_INCOMPLETE;
                    abort_reason       = TRIPI_HTTP_STREAM_ABORT_DISCONNECT;
                } else if (rr == -3) {
                    conn->close_reason = TRIPI_HTTP_CLOSE_PROTOCOL_ERROR;
                    abort_reason       = TRIPI_HTTP_STREAM_ABORT_PROTOCOL_ERROR;
                    err_st = 500; err_st_txt = "Internal Server Error"; err_msg = "out of memory";
                } else if (rr == -4) {
                    conn->close_reason = TRIPI_HTTP_CLOSE_PROTOCOL_ERROR;
                    abort_reason       = TRIPI_HTTP_STREAM_ABORT_PROTOCOL_ERROR;
                    err_st = 431; err_st_txt = "Request Header Fields Too Large";
                    err_msg = "connection receive buffer limit exceeded";
                } else if (poll_rc == -1) {
                    conn->close_reason = TRIPI_HTTP_CLOSE_SHUTDOWN;
                    abort_reason       = TRIPI_HTTP_STREAM_ABORT_SHUTDOWN;
                    send_err           = false;
                } else if (poll_rc == 0) {
                    conn->close_reason = TRIPI_HTTP_CLOSE_BODY_TIMEOUT;
                    abort_reason       = TRIPI_HTTP_STREAM_ABORT_TIMEOUT;
                    err_st = 408; err_st_txt = "Request Timeout";
                    err_msg = "request body read deadline exceeded";
                } else {
                    conn->close_reason = TRIPI_HTTP_CLOSE_EOF_INCOMPLETE;
                    abort_reason       = TRIPI_HTTP_STREAM_ABORT_DISCONNECT;
                    send_err           = false;
                }

                conn->req.body_len  = parser.body_received;
                conn->body_complete = false;
                if (rt->stream_sink.on_abort) {
                    rt->stream_sink.on_abort(conn, &conn->req, abort_reason,
                                             rt->ctx, sbridge.stream_ctx);
                }
                if (send_err && !conn->headers_sent) {
                    (void)tripi_http_conn_send_error_for_path(conn, conn->req.path,
                                                              err_st, err_st_txt, err_msg);
                }
                g_tls_active_conn = prev_tls;
                conn->keep_alive_next = false;
                ret = -1;
                goto done;
            }
        }

        if (pr == TRIPI_HTTP_PARSE_ERROR) {
            TriPiHttpStreamAbortReason abort_reason = TRIPI_HTTP_STREAM_ABORT_PROTOCOL_ERROR;
            if (parser.err_code == TRIPI_HTTP_ERR_SINK_ABORT) {
                abort_reason       = TRIPI_HTTP_STREAM_ABORT_SINK_ERROR;
                conn->close_reason = TRIPI_HTTP_CLOSE_CANCELLED;
            } else if (parser.err_code == TRIPI_HTTP_ERR_PAYLOAD_TOO_LARGE) {
                abort_reason       = TRIPI_HTTP_STREAM_ABORT_PAYLOAD_TOO_LARGE;
                conn->close_reason = TRIPI_HTTP_CLOSE_PROTOCOL_ERROR;
            } else {
                abort_reason       = TRIPI_HTTP_STREAM_ABORT_PROTOCOL_ERROR;
                conn->close_reason = TRIPI_HTTP_CLOSE_PROTOCOL_ERROR;
            }
            conn->req.body_len  = parser.body_received;
            conn->body_complete = false;
            if (rt->stream_sink.on_abort) {
                rt->stream_sink.on_abort(conn, &conn->req, abort_reason,
                                         rt->ctx, sbridge.stream_ctx);
            }
            int s_rc = TRIPI_HTTP_SEND_OK;
            if (!conn->headers_sent) {
                int st = parser.err_status > 0 ? parser.err_status : 400;
                s_rc = tripi_http_conn_send_error_for_path(conn, conn->req.path, st,
                                                           default_status_text(st), parser.err_msg);
            } else if (conn->write_error) {
                s_rc = TRIPI_HTTP_SEND_ERR_IO;
            }
            g_tls_active_conn = prev_tls;
            conn->requests_handled++;
            conn->keep_alive_next = false;
            ret = (s_rc == TRIPI_HTTP_SEND_OK && !conn->write_error) ? 0 : -1;
            goto done;
        }

        /* Complete request body received cleanly in O(1) memory; invoke on_finish once. */
        tripi_http_parser_take_req(&parser, &conn->req);
        conn->req.body       = NULL;
        conn->pre_body_phase = false;
        conn->body_complete  = true;

        rt->stream_sink.on_finish(conn, &conn->req, conn->req.body_len,
                                  rt->ctx, sbridge.stream_ctx);
        g_tls_active_conn = prev_tls;
        conn->requests_handled++;
        goto post_dispatch;
    }

    pr = tripi_http_parser_begin_body(&parser, max_body);
    if (pr == TRIPI_HTTP_PARSE_ERROR) {
        int st = parser.err_status > 0 ? parser.err_status : 413;
        int s_rc = tripi_http_conn_send_error_for_path(conn, conn->req.path, st,
                                                       default_status_text(st), parser.err_msg);
        conn->requests_handled++;
        conn->close_reason = (s_rc == TRIPI_HTTP_SEND_OK)
                           ? TRIPI_HTTP_CLOSE_PROTOCOL_ERROR : TRIPI_HTTP_CLOSE_WRITE_ERROR;
        ret = (s_rc == TRIPI_HTTP_SEND_OK) ? 0 : -1;
        goto done;
    }

    /* Send interim 100 Continue ONLY for eligible HTTP/1.1 requests with a body
     * AFTER route matching, pre-body auth, quota/admission preflight, and header/size
     * checks have all succeeded (NEVER for rejected, HTTP/1.0, or bodyless requests). */
    if (conn->req.expect_100_continue &&
        conn->req.http_major == 1u && conn->req.http_minor == 1u &&
        has_req_body) {
        bool need_continue = conn->req.transfer_encoding_chunked
                           ? (tripi_http_conn_unread_bytes(conn) == 0u)
                           : (tripi_http_conn_unread_bytes(conn) < conn->req.content_length);
        if (need_continue) {
            if (tripi_http_conn_send_interim(conn, 100, "Continue") != TRIPI_HTTP_SEND_OK) {
                ret = -1;
                goto done;
            }
        }
    }

    /* ---- PHASE 3: Bounded Body Read (Fixed Content-Length OR Incremental Chunked) ---- */
    if (pr == TRIPI_HTTP_PARSE_NEED_DATA) {
        double body_deadline = tripi_mono_sec() + (double)conn->limits.body_timeout_ms * 1e-3;
        while (pr == TRIPI_HTTP_PARSE_NEED_DATA) {
            if (conn->rx_pos < conn->rx_len) {
                size_t cons = 0u;
                pr = tripi_http_parser_feed(&parser,
                                            conn->rx_buf + conn->rx_pos,
                                            conn->rx_len - conn->rx_pos,
                                            &cons);
                conn->rx_pos += cons;
                if (conn->rx_pos == conn->rx_len) {
                    conn->rx_pos = 0u;
                    conn->rx_len = 0u;
                }
                if (pr != TRIPI_HTTP_PARSE_NEED_DATA) break;
            }
            size_t need = parser.req.transfer_encoding_chunked
                        ? 0u
                        : (parser.req.content_length - parser.body_received);
            int poll_rc = 1;
            int rr = conn_read_more(conn, body_deadline, need, -1, &poll_rc);
            if (rr == 1) continue;
            if (rr == 0) {
                (void)tripi_http_parser_eof(&parser);
                conn->close_reason = TRIPI_HTTP_CLOSE_EOF_INCOMPLETE;
                (void)tripi_http_conn_send_error_for_path(conn, conn->req.path, 400, "Bad Request",
                                                          "incomplete HTTP request body");
                ret = -1;
                goto done;
            }
            if (rr == -3) {
                conn->close_reason = TRIPI_HTTP_CLOSE_PROTOCOL_ERROR;
                (void)tripi_http_conn_send_error_for_path(conn, conn->req.path, 500,
                                                          "Internal Server Error", "out of memory");
                ret = -1;
                goto done;
            }
            if (poll_rc == -1) {
                conn->close_reason = TRIPI_HTTP_CLOSE_SHUTDOWN;
                ret = -1;
                goto done;
            }
            if (poll_rc == 0) {
                conn->close_reason = TRIPI_HTTP_CLOSE_BODY_TIMEOUT;
                (void)tripi_http_conn_send_error_for_path(conn, conn->req.path, 408, "Request Timeout",
                                                          "request body read deadline exceeded");
                ret = -1;
                goto done;
            }
            conn->close_reason = TRIPI_HTTP_CLOSE_EOF_INCOMPLETE;
            ret = -1;
            goto done;
        }
    }

    if (pr == TRIPI_HTTP_PARSE_ERROR) {
        /* Chunked body/trailer framing or 413 size error: ALWAYS close (body_complete == false) */
        conn->close_reason = TRIPI_HTTP_CLOSE_PROTOCOL_ERROR;
        int st = parser.err_status > 0 ? parser.err_status : 400;
        int s_rc = tripi_http_conn_send_error_for_path(conn, conn->req.path, st,
                                                       default_status_text(st), parser.err_msg);
        conn->requests_handled++;
        ret = (s_rc == TRIPI_HTTP_SEND_OK) ? 0 : -1;
        goto done;
    }

    /* Transfer complete request (including decoded body buffer) from parser to conn */
    tripi_http_parser_take_req(&parser, &conn->req);
    conn->pre_body_phase = false;
    conn->body_complete  = true;

    /* ---- PHASE 4: Dispatch Route Handler ---- */
    if (r->on_request) {
        r->on_request(&conn->req, r->on_request_ctx);
    }

    TriPiHttpConn *prev_tls = g_tls_active_conn;
    g_tls_active_conn = conn;
    if (rt->conn_handler) {
        rt->conn_handler(conn, &conn->req, rt->ctx);
    } else if (rt->handler) {
        rt->handler(conn->fd, &conn->req, rt->ctx);
    }
    g_tls_active_conn = prev_tls;

    conn->requests_handled++;

post_dispatch:
    /* Post-dispatch re-verification of all keep-alive safety invariants */
    {
        uint32_t max_reqs = (conn->max_requests_per_conn > 0u)
                          ? conn->max_requests_per_conn
                          : TRIPI_HTTP_DEFAULT_MAX_REQUESTS_PER_CONN;
        if (conn->write_error || conn->stream_mode || !conn->body_complete ||
            !conn->response_self_delimited || conn->auth_failed ||
            conn->requests_handled >= (uint64_t)max_reqs ||
            tripi_http_is_shutting_down(&conn->tp) ||
            (conn->is_draining_cb && conn->is_draining_cb(conn->is_draining_ctx)) ||
            (conn->pool && (tripi_http_conn_pool_was_evicted(conn->pool, conn->pool_handle) ||
                            tripi_http_conn_pool_at_high_water(conn->pool)))) {
            conn->keep_alive_next = false;
        }
        if (conn->close_reason == TRIPI_HTTP_CLOSE_NONE) {
            if (conn->write_error) {
                conn->close_reason = TRIPI_HTTP_CLOSE_WRITE_ERROR;
            } else if (conn->allow_keep_alive && conn->requests_handled >= (uint64_t)max_reqs) {
                conn->close_reason = TRIPI_HTTP_CLOSE_MAX_REQUESTS;
            } else if (conn->allow_keep_alive && conn->pool &&
                       tripi_http_conn_pool_at_high_water(conn->pool) && !conn->keep_alive_next) {
                conn->close_reason = TRIPI_HTTP_CLOSE_CAPACITY_PRESSURE;
            } else {
                conn->close_reason = TRIPI_HTTP_CLOSE_COMPLETE;
            }
        }
    }
    ret = conn->write_error ? -1 : 0;

done:
    /* Single cleanup path: run all per-request cleanup hooks in LIFO order, EXACTLY ONCE */
    tripi_http_conn_run_cleanups(conn);
    conn->principal_ctx = NULL;
    if (got_any_byte && conn->on_activity) {
        conn->on_activity(conn, false, conn->on_activity_ctx);
    }
    if (conn->pool && conn->pool_handle.slot >= 0) {
        (void)tripi_http_conn_pool_set_active(conn->pool, conn->pool_handle, false,
                                              conn->keep_alive_next);
    }
    if (emit_log) {
        conn_emit_log(r, conn);
    }
    tripi_http_parser_free(&parser);
    tripi_http_req_free(&conn->req);
    memset(&conn->req, 0, sizeof(conn->req));
    return ret;
}

int tripi_http_conn_serve(const TriPiHttpRouter *r, TriPiHttpConn *conn) {
    if (!r || !conn || conn->fd < 0) return -1;

    if (r->server_cfg_set && !conn->server_cfg_set) {
        conn->keep_alive_ms         = r->server_cfg.keep_alive_ms;
        if (r->server_cfg.keep_alive_ms > 0u) conn->allow_keep_alive = true;
        conn->max_requests_per_conn = r->server_cfg.max_requests_per_conn;
        conn->keep_alive_high_water = r->server_cfg.keep_alive_high_water;
        conn->server_cfg_set        = true;
    }

    uint32_t max_reqs = conn->allow_keep_alive
                      ? (conn->max_requests_per_conn > 0u
                         ? conn->max_requests_per_conn
                         : TRIPI_HTTP_DEFAULT_MAX_REQUESTS_PER_CONN)
                      : 1u;
    int last_rc = 0;
    for (uint32_t i = 0u; i < max_reqs; i++) {
        if (i > 0u) {
            if (tripi_http_is_shutting_down(&conn->tp) ||
                fd_is_readable_now(conn->idle_stop_efd) ||
                (conn->is_draining_cb && conn->is_draining_cb(conn->is_draining_ctx))) {
                conn->close_reason = TRIPI_HTTP_CLOSE_SHUTDOWN;
                break;
            }
            if (conn->pool && conn->pool_handle.slot >= 0) {
                if (tripi_http_conn_pool_was_evicted(conn->pool, conn->pool_handle)) {
                    conn->close_reason = TRIPI_HTTP_CLOSE_EVICTED;
                    break;
                }
                if (tripi_http_conn_pool_at_high_water(conn->pool)) {
                    conn->close_reason = TRIPI_HTTP_CLOSE_CAPACITY_PRESSURE;
                    break;
                }
            }
        }
        last_rc = tripi_http_conn_dispatch_one(r, conn);
        if (last_rc != 0 || !conn->keep_alive_next) break;
        if (conn->stream_mode || conn->write_error || !conn->body_complete ||
            !conn->response_self_delimited || conn->auth_failed) {
            break;
        }
    }
    return last_rc;
}

/* ============================================================================
 * Preserved Legacy One-Dispatch Wrapper & fd-Based Send/Read Wrappers
 * ============================================================================ */

int tripi_http_dispatch_fd(const TriPiHttpRouter *r, int fd) {
    if (!r || fd < 0) return -1;
    TriPiHttpConn conn;
    if (tripi_http_conn_init(&conn, &r->tp, &r->limits, fd) != 0) return -1;
    int rc = tripi_http_conn_dispatch_one(r, &conn);
    tripi_http_conn_destroy(&conn);
    return rc;
}

int tripi_http_send_all(const TriPiHttpTransport *tp, int fd, const void *buf, size_t len) {
    if (g_tls_active_conn && g_tls_active_conn->fd == fd) {
        return tripi_http_conn_write_all(g_tls_active_conn, buf, len);
    }
    TriPiHttpConn tmp;
    if (tripi_http_conn_init(&tmp, tp, NULL, fd) != 0) return TRIPI_HTTP_SEND_ERR_INVALID;
    int rc = tripi_http_conn_write_all(&tmp, buf, len);
    tripi_http_conn_destroy(&tmp);
    return rc;
}

int tripi_http_send_text_ex(const TriPiHttpTransport *tp, int fd, int status,
                            const char *status_text, const char *content_type,
                            const char *extra_headers,
                            const char *body, size_t body_len) {
    if (g_tls_active_conn && g_tls_active_conn->fd == fd) {
        return tripi_http_conn_send_text_ex(g_tls_active_conn, status, status_text,
                                            content_type, extra_headers, body, body_len);
    }
    TriPiHttpConn tmp;
    if (tripi_http_conn_init(&tmp, tp, NULL, fd) != 0) return TRIPI_HTTP_SEND_ERR_INVALID;
    int rc = tripi_http_conn_send_text_ex(&tmp, status, status_text,
                                          content_type, extra_headers, body, body_len);
    tripi_http_conn_destroy(&tmp);
    return rc;
}

int tripi_http_send_text(const TriPiHttpTransport *tp, int fd, int status,
                         const char *status_text, const char *content_type,
                         const char *body, size_t body_len) {
    return tripi_http_send_text_ex(tp, fd, status, status_text, content_type, NULL, body, body_len);
}

int tripi_http_send_json_ex(const TriPiHttpTransport *tp, int fd, int status,
                            const char *status_text, const char *extra_headers,
                            const char *body, size_t body_len) {
    return tripi_http_send_text_ex(tp, fd, status, status_text,
                                   "application/json; charset=utf-8",
                                   extra_headers, body, body_len);
}

int tripi_http_send_json(const TriPiHttpTransport *tp, int fd, int status,
                         const char *status_text, const char *body, size_t body_len) {
    return tripi_http_send_json_ex(tp, fd, status, status_text, NULL, body, body_len);
}

int tripi_http_send_openai_error(const TriPiHttpTransport *tp, int fd, int status,
                                 const char *status_text, const char *msg) {
    if (g_tls_active_conn && g_tls_active_conn->fd == fd) {
        return tripi_http_conn_send_openai_error(g_tls_active_conn, status, status_text, msg);
    }
    TriPiHttpConn tmp;
    if (tripi_http_conn_init(&tmp, tp, NULL, fd) != 0) return TRIPI_HTTP_SEND_ERR_INVALID;
    int rc = tripi_http_conn_send_openai_error(&tmp, status, status_text, msg);
    tripi_http_conn_destroy(&tmp);
    return rc;
}

int tripi_http_send_openai_error_param(const TriPiHttpTransport *tp, int fd, int status,
                                       const char *status_text, const char *param,
                                       const char *msg) {
    if (g_tls_active_conn && g_tls_active_conn->fd == fd) {
        return tripi_http_conn_send_openai_error_param(g_tls_active_conn, status, status_text, param, msg);
    }
    TriPiHttpConn tmp;
    if (tripi_http_conn_init(&tmp, tp, NULL, fd) != 0) return TRIPI_HTTP_SEND_ERR_INVALID;
    int rc = tripi_http_conn_send_openai_error_param(&tmp, status, status_text, param, msg);
    tripi_http_conn_destroy(&tmp);
    return rc;
}

int tripi_http_send_ollama_error(const TriPiHttpTransport *tp, int fd, int status,
                                 const char *status_text, const char *msg) {
    if (g_tls_active_conn && g_tls_active_conn->fd == fd) {
        return tripi_http_conn_send_ollama_error(g_tls_active_conn, status, status_text, msg);
    }
    TriPiHttpConn tmp;
    if (tripi_http_conn_init(&tmp, tp, NULL, fd) != 0) return TRIPI_HTTP_SEND_ERR_INVALID;
    int rc = tripi_http_conn_send_ollama_error(&tmp, status, status_text, msg);
    tripi_http_conn_destroy(&tmp);
    return rc;
}

int tripi_http_read_request(const TriPiHttpTransport *tp, int fd, TriPiHttpReq *out) {
    if (!out || fd < 0) return -1;
    memset(out, 0, sizeof(*out));

    TriPiHttpConn conn;
    if (tripi_http_conn_init(&conn, tp, NULL, fd) != 0) return -1;

    TriPiHttpParser parser;
    tripi_http_parser_init(&parser, conn.limits.max_header_bytes);

    double deadline = tripi_mono_sec() + (double)conn.limits.header_timeout_ms * 1e-3;
    TriPiHttpParseResult pr = TRIPI_HTTP_PARSE_NEED_DATA;
    while (pr == TRIPI_HTTP_PARSE_NEED_DATA) {
        if (conn.rx_pos < conn.rx_len) {
            size_t cons = 0u;
            pr = tripi_http_parser_feed(&parser, conn.rx_buf + conn.rx_pos,
                                        conn.rx_len - conn.rx_pos, &cons);
            conn.rx_pos += cons;
            if (pr != TRIPI_HTTP_PARSE_NEED_DATA) break;
        }
        int poll_rc = 1;
        int rr = conn_read_more(&conn, deadline, 0u, -1, &poll_rc);
        if (rr != 1) {
            tripi_http_parser_free(&parser);
            tripi_http_conn_destroy(&conn);
            return -1;
        }
    }

    if (pr == TRIPI_HTTP_PARSE_ERROR) {
        int rc = -1;
        if (parser.err_code == TRIPI_HTTP_ERR_HEADERS_TOO_LARGE) rc = -2;
        else if (parser.err_code == TRIPI_HTTP_ERR_PAYLOAD_TOO_LARGE) rc = -3;
        else if (parser.err_code == TRIPI_HTTP_ERR_DUP_CREDENTIALS ||
                 parser.err_code == TRIPI_HTTP_ERR_DUP_TENANT) rc = -4;
        tripi_http_parser_free(&parser);
        tripi_http_conn_destroy(&conn);
        return rc;
    }

    pr = tripi_http_parser_begin_body(&parser, conn.limits.max_body_bytes);
    if (pr == TRIPI_HTTP_PARSE_ERROR) {
        int rc = (parser.err_code == TRIPI_HTTP_ERR_PAYLOAD_TOO_LARGE) ? -3 : -1;
        tripi_http_parser_free(&parser);
        tripi_http_conn_destroy(&conn);
        return rc;
    }

    double body_dl = tripi_mono_sec() + (double)conn.limits.body_timeout_ms * 1e-3;
    while (pr == TRIPI_HTTP_PARSE_NEED_DATA) {
        if (conn.rx_pos < conn.rx_len) {
            size_t cons = 0u;
            pr = tripi_http_parser_feed(&parser, conn.rx_buf + conn.rx_pos,
                                        conn.rx_len - conn.rx_pos, &cons);
            conn.rx_pos += cons;
            if (conn.rx_pos == conn.rx_len) {
                conn.rx_pos = 0u;
                conn.rx_len = 0u;
            }
            if (pr != TRIPI_HTTP_PARSE_NEED_DATA) break;
        }
        size_t need = parser.req.transfer_encoding_chunked
                    ? 0u
                    : (parser.req.content_length - parser.body_received);
        int poll_rc = 1;
        int rr = conn_read_more(&conn, body_dl, need, -1, &poll_rc);
        if (rr != 1) {
            tripi_http_parser_free(&parser);
            tripi_http_conn_destroy(&conn);
            return -1;
        }
    }

    if (pr != TRIPI_HTTP_PARSE_COMPLETE) {
        int rc = (parser.err_code == TRIPI_HTTP_ERR_PAYLOAD_TOO_LARGE) ? -3 : -1;
        tripi_http_parser_free(&parser);
        tripi_http_conn_destroy(&conn);
        return rc;
    }

    tripi_http_parser_take_req(&parser, out);
    tripi_http_parser_free(&parser);
    tripi_http_conn_destroy(&conn);
    return 0;
}
