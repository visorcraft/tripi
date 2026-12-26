/*
 * tripi_anthropic.c - Pure-C Anthropic Messages API (2023-06-01) Adapter &
 *                     Token Counter over P1 Shared Prompt Preparation (P7).
 *
 * Server-only module: zero libtripi_engine.map additions, zero abort()/exit().
 */
#define _GNU_SOURCE

#include "tripi_anthropic.h"

#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <poll.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

#include "tripi_mm.h"
#include "tripi_time.h"

/* ============================================================================
 * Internal Utilities
 * ============================================================================ */

static void anth_secure_zero(void *p, size_t n) {
    if (!p || n == 0u) return;
    volatile unsigned char *vp = (volatile unsigned char *)p;
    for (size_t i = 0; i < n; i++) vp[i] = 0u;
}

static bool anth_strncaseeq(const char *a, const char *b, size_t n) {
    for (size_t i = 0; i < n; i++) {
        if (tolower((unsigned char)a[i]) != tolower((unsigned char)b[i])) return false;
    }
    return true;
}

static void anth_trim_ows(const char *s, size_t len, const char **out_s, size_t *out_len) {
    size_t a = 0u;
    while (a < len && (s[a] == ' ' || s[a] == '\t')) a++;
    size_t b = len;
    while (b > a && (s[b - 1u] == ' ' || s[b - 1u] == '\t')) b--;
    *out_s   = s + a;
    *out_len = b - a;
}

static char *anth_dup_n(const char *s, size_t n) {
    char *out = (char *)malloc(n + 1u);
    if (!out) return NULL;
    if (n > 0u && s) memcpy(out, s, n);
    out[n] = '\0';
    return out;
}

static const char *anth_status_text(int status) {
    switch (status) {
        case 200: return "OK";
        case 400: return "Bad Request";
        case 401: return "Unauthorized";
        case 403: return "Forbidden";
        case 404: return "Not Found";
        case 405: return "Method Not Allowed";
        case 408: return "Request Timeout";
        case 413: return "Payload Too Large";
        case 429: return "Too Many Requests";
        case 431: return "Request Header Fields Too Large";
        case 500: return "Internal Server Error";
        case 503: return "Service Unavailable";
        case 529: return "Overloaded";
        default:  return "Error";
    }
}

static bool anth_json_clean_str(const TriPiJson *j, const char **out_s, size_t *out_len) {
    if (!j || j->type != TRIPI_JSON_STRING || !j->v.str.s) return false;
    if (tripi_json_str_has_nul(j)) return false;
    if (out_s) *out_s = j->v.str.s;
    if (out_len) *out_len = j->v.str.len;
    return true;
}

static bool anth_is_supported_image_mime(const char *mime) {
    if (!mime) return false;
    return (strcmp(mime, "image/png") == 0 ||
            strcmp(mime, "image/jpeg") == 0 ||
            strcmp(mime, "image/gif") == 0 ||
            strcmp(mime, "image/bmp") == 0);
}

static bool anth_validate_base64(const char *s, size_t len, size_t max_decoded_bytes) {
    if (!s || len == 0u) return false;
    size_t data_chars = 0u;
    size_t pad_chars  = 0u;
    for (size_t i = 0; i < len; i++) {
        unsigned char c = (unsigned char)s[i];
        if (c == '\0') return false;
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') continue;
        if (c == '=') {
            pad_chars++;
            if (pad_chars > 2u) return false;
            continue;
        }
        if (pad_chars > 0u) return false; /* non-padding after '=' */
        bool ok = ((c >= 'A' && c <= 'Z') ||
                   (c >= 'a' && c <= 'z') ||
                   (c >= '0' && c <= '9') ||
                   c == '+' || c == '/' || c == '-' || c == '_');
        if (!ok) return false;
        data_chars++;
    }
    if (data_chars == 0u) return false;
    size_t total_b64 = data_chars + pad_chars;
    if ((total_b64 % 4u) == 1u) return false;
    size_t decoded_est = (data_chars * 3u) / 4u;
    if (decoded_est == 0u || decoded_est > max_decoded_bytes) return false;
    return true;
}

static int anth_validate_cache_control(const TriPiJson *cc, TriPiAnthropicError *out_err) {
    if (!cc || cc->type == TRIPI_JSON_NULL) return 0;
    if (cc->type != TRIPI_JSON_OBJECT) {
        tripi_anthropic_set_error(out_err, 400, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                  "cache_control must be a JSON object");
        return -1;
    }
    const TriPiJson *jtype = tripi_json_get(cc, "type");
    const char *t = NULL;
    size_t tlen = 0u;
    if (!anth_json_clean_str(jtype, &t, &tlen) || strcmp(t, "ephemeral") != 0) {
        tripi_anthropic_set_error(out_err, 400, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                  "unsupported cache_control.type (only 'ephemeral' is recognized)");
        return -1;
    }
    /* Reject beta-dependent TTL extensions explicitly */
    if (tripi_json_get(cc, "ttl") != NULL) {
        tripi_anthropic_set_error(out_err, 400, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                  "cache_control.ttl beta extension is not supported");
        return -1;
    }
    return 0;
}

static bool anth_has_duplicate_keys_in_object(const TriPiJson *obj) {
    if (!obj || obj->type != TRIPI_JSON_OBJECT) return false;
    for (size_t i = 0; i < obj->v.obj.len; i++) {
        for (size_t j = i + 1u; j < obj->v.obj.len; j++) {
            if (obj->v.obj.keys[i] && obj->v.obj.keys[j] &&
                strcmp(obj->v.obj.keys[i], obj->v.obj.keys[j]) == 0) {
                return true;
            }
        }
    }
    return false;
}

/* ============================================================================
 * Error Helpers, Stable IDs & Non-Double-Counted Usage Accounting
 * ============================================================================ */

const char *tripi_anthropic_error_type_str(TriPiAnthropicErrorType t) {
    switch (t) {
        case TRIPI_ANTHROPIC_ERR_INVALID_REQUEST:   return "invalid_request_error";
        case TRIPI_ANTHROPIC_ERR_AUTHENTICATION:    return "authentication_error";
        case TRIPI_ANTHROPIC_ERR_PERMISSION:        return "permission_error";
        case TRIPI_ANTHROPIC_ERR_NOT_FOUND:         return "not_found_error";
        case TRIPI_ANTHROPIC_ERR_REQUEST_TOO_LARGE: return "request_too_large";
        case TRIPI_ANTHROPIC_ERR_RATE_LIMIT:        return "rate_limit_error";
        case TRIPI_ANTHROPIC_ERR_OVERLOADED:        return "overloaded_error";
        case TRIPI_ANTHROPIC_ERR_API:
        default:                                    return "api_error";
    }
}

TriPiAnthropicErrorType tripi_anthropic_error_type_for_status(int http_status) {
    switch (http_status) {
        case 400: return TRIPI_ANTHROPIC_ERR_INVALID_REQUEST;
        case 401: return TRIPI_ANTHROPIC_ERR_AUTHENTICATION;
        case 403: return TRIPI_ANTHROPIC_ERR_PERMISSION;
        case 404: return TRIPI_ANTHROPIC_ERR_NOT_FOUND;
        case 413: return TRIPI_ANTHROPIC_ERR_REQUEST_TOO_LARGE;
        case 429: return TRIPI_ANTHROPIC_ERR_RATE_LIMIT;
        case 503:
        case 529: return TRIPI_ANTHROPIC_ERR_OVERLOADED;
        default:  return (http_status >= 400 && http_status < 500)
                       ? TRIPI_ANTHROPIC_ERR_INVALID_REQUEST
                       : TRIPI_ANTHROPIC_ERR_API;
    }
}

void tripi_anthropic_set_error(TriPiAnthropicError *err,
                               int http_status,
                               TriPiAnthropicErrorType type,
                               const char *fmt, ...) {
    if (!err) return;
    err->http_status = http_status;
    err->type        = type;
    if (!fmt) {
        err->message[0] = '\0';
        return;
    }
    va_list ap;
    va_start(ap, fmt);
    (void)vsnprintf(err->message, sizeof(err->message), fmt, ap);
    va_end(ap);
}

void tripi_anthropic_format_msg_id(uint64_t req_seq, char out[TRIPI_ANTHROPIC_MAX_ID_LEN]) {
    if (!out) return;
    snprintf(out, TRIPI_ANTHROPIC_MAX_ID_LEN, "msg_%016llx",
             (unsigned long long)req_seq);
}

void tripi_anthropic_format_tool_id(uint64_t req_seq, int tool_index,
                                    char out[TRIPI_ANTHROPIC_MAX_ID_LEN]) {
    if (!out) return;
    uint32_t idx = (tool_index >= 0) ? (uint32_t)tool_index : 0u;
    snprintf(out, TRIPI_ANTHROPIC_MAX_ID_LEN, "toolu_%012llx%04x",
             (unsigned long long)(req_seq & 0xFFFFFFFFFFFFULL),
             (unsigned)(idx & 0xFFFFu));
}

void tripi_anthropic_compute_usage(int32_t prompt_tokens,
                                   int32_t cached_tokens,
                                   int32_t output_tokens,
                                   int32_t *out_uncached_input,
                                   int32_t *out_cache_read,
                                   int32_t *out_output) {
    int32_t pt = (prompt_tokens > 0) ? prompt_tokens : 0;
    int32_t ct = (cached_tokens > 0) ? cached_tokens : 0;
    if (ct > pt) ct = pt;
    int32_t uncached = pt - ct;
    int32_t ot = (output_tokens > 0) ? output_tokens : 0;
    if (out_uncached_input) *out_uncached_input = uncached;
    if (out_cache_read)     *out_cache_read     = ct;
    if (out_output)         *out_output         = ot;
}

void tripi_anthropic_format_error(TriPiJsonBuf *jb,
                                  TriPiAnthropicErrorType type,
                                  const char *message) {
    if (!jb) return;
    tripi_jb_puts(jb, "{\"type\":\"error\",\"error\":{\"type\":");
    tripi_jb_cstr(jb, tripi_anthropic_error_type_str(type));
    tripi_jb_puts(jb, ",\"message\":");
    tripi_jb_cstr(jb, (message && message[0]) ? message : "request failed");
    tripi_jb_puts(jb, "}}");
}

int tripi_anthropic_send_error(TriPiHttpConn *conn,
                               int http_status,
                               TriPiAnthropicErrorType type,
                               const char *message,
                               int retry_after_s) {
    if (!conn) return TRIPI_HTTP_SEND_ERR_INVALID;
    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 256u);
    if (!jb.buf) return TRIPI_HTTP_SEND_ERR_INVALID;
    tripi_anthropic_format_error(&jb, type, message);
    char extra[64];
    extra[0] = '\0';
    if (retry_after_s > 0) {
        snprintf(extra, sizeof(extra), "Retry-After: %d\r\n", retry_after_s);
    }
    int rc = tripi_http_conn_send_json_ex(conn, http_status, anth_status_text(http_status),
                                          extra[0] ? extra : NULL, jb.buf, jb.len);
    tripi_jb_free(&jb);
    return rc;
}

/* ============================================================================
 * Header Parsing & Pre-Dispatch Validation
 * ============================================================================ */

int tripi_anthropic_parse_raw_headers(const TriPiAnthropicRawHeader *hdrs,
                                      size_t n_hdrs,
                                      TriPiAnthropicHeaders *out_hdrs,
                                      TriPiAnthropicError *out_err) {
    if (out_err) memset(out_err, 0, sizeof(*out_err));
    if (!out_hdrs) {
        tripi_anthropic_set_error(out_err, 400, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                  "null headers output struct");
        return -1;
    }
    memset(out_hdrs, 0, sizeof(*out_hdrs));
    if (n_hdrs > 0u && !hdrs) {
        tripi_anthropic_set_error(out_err, 400, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                  "null header array");
        return -1;
    }

    TriPiAuthRawHeader *auth_hdrs = NULL;
    if (n_hdrs > 0u) {
        auth_hdrs = (TriPiAuthRawHeader *)calloc(n_hdrs, sizeof(TriPiAuthRawHeader));
        if (!auth_hdrs) {
            tripi_anthropic_set_error(out_err, 500, TRIPI_ANTHROPIC_ERR_API,
                                      "out of memory parsing headers");
            return -1;
        }
    }

    for (size_t i = 0; i < n_hdrs; i++) {
        const char *name = hdrs[i].name;
        size_t      nlen = hdrs[i].name_len;
        const char *val  = hdrs[i].value;
        size_t      vlen = hdrs[i].value_len;

        auth_hdrs[i].name      = name;
        auth_hdrs[i].name_len  = nlen;
        auth_hdrs[i].value     = val;
        auth_hdrs[i].value_len = vlen;

        if (!name || nlen == 0u || memchr(name, '\0', nlen) != NULL) {
            free(auth_hdrs);
            tripi_anthropic_set_error(out_err, 400, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                      "invalid or NUL-containing HTTP header name");
            return -1;
        }
        if (vlen > 0u && (!val || memchr(val, '\0', vlen) != NULL)) {
            free(auth_hdrs);
            tripi_anthropic_set_error(out_err, 400, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                      "embedded NUL byte in HTTP header value");
            return -1;
        }

        const char *tv = "";
        size_t tlen = 0u;
        if (val && vlen > 0u) anth_trim_ows(val, vlen, &tv, &tlen);

        if (nlen == 17u && anth_strncaseeq(name, "anthropic-version", 17u)) {
            if (out_hdrs->has_version) {
                out_hdrs->dup_version = true;
            } else {
                out_hdrs->has_version = true;
                if (tlen >= sizeof(out_hdrs->version)) {
                    out_hdrs->version_oversized = true;
                } else if (tlen > 0u) {
                    memcpy(out_hdrs->version, tv, tlen);
                    out_hdrs->version[tlen] = '\0';
                }
            }
        } else if (nlen == 14u && anth_strncaseeq(name, "anthropic-beta", 14u)) {
            if (!out_hdrs->has_beta) {
                out_hdrs->has_beta = true;
                if (tlen == 0u) {
                    out_hdrs->beta_empty = true;
                } else if (tlen >= sizeof(out_hdrs->beta)) {
                    out_hdrs->beta_oversized = true;
                } else {
                    memcpy(out_hdrs->beta, tv, tlen);
                    out_hdrs->beta[tlen] = '\0';
                }
            } else if (tlen > 0u) {
                size_t cur = strlen(out_hdrs->beta);
                if (cur + 1u + tlen >= sizeof(out_hdrs->beta)) {
                    out_hdrs->beta_oversized = true;
                } else {
                    if (cur > 0u) out_hdrs->beta[cur++] = ',';
                    memcpy(out_hdrs->beta + cur, tv, tlen);
                    out_hdrs->beta[cur + tlen] = '\0';
                    out_hdrs->beta_empty = false;
                }
            }
        } else if (nlen == 12u && anth_strncaseeq(name, "x-request-id", 12u)) {
            if (!out_hdrs->has_request_id && tripi_http_request_id_valid(tv, tlen)) {
                out_hdrs->has_request_id = true;
                memcpy(out_hdrs->request_id, tv, tlen);
                out_hdrs->request_id[tlen] = '\0';
            }
        }
    }

    char aerr[192] = {0};
    int arc = tripi_auth_parse_raw_headers(auth_hdrs, n_hdrs, &out_hdrs->auth_ext,
                                           aerr, sizeof(aerr));
    free(auth_hdrs);
    if (arc != 0) {
        tripi_anthropic_set_error(out_err, 400, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                  "%s", aerr[0] ? aerr : "invalid or conflicting authentication headers");
        return -1;
    }
    return 0;
}

int tripi_anthropic_parse_header_block(const char *block,
                                       size_t len,
                                       TriPiAnthropicHeaders *out_hdrs,
                                       TriPiAnthropicError *out_err) {
    if (out_err) memset(out_err, 0, sizeof(*out_err));
    if (!block || !out_hdrs) {
        tripi_anthropic_set_error(out_err, 400, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                  "null header block");
        return -1;
    }
    if (memchr(block, '\0', len) != NULL) {
        tripi_anthropic_set_error(out_err, 400, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                  "embedded NUL byte in HTTP header block");
        return -1;
    }

    TriPiAnthropicRawHeader list[TRIPI_HTTP_MAX_HEADERS];
    size_t n = 0u;
    size_t pos = 0u;
    while (pos < len) {
        size_t line_start = pos;
        while (pos < len && block[pos] != '\r' && block[pos] != '\n') pos++;
        size_t line_len = pos - line_start;
        if (pos < len && block[pos] == '\r') pos++;
        if (pos < len && block[pos] == '\n') pos++;
        if (line_len == 0u) break;

        const char *line = block + line_start;
        const char *colon = (const char *)memchr(line, ':', line_len);
        if (!colon) {
            /* Skip HTTP request line if caller passed full header block starting with METHOD */
            if (line_start == 0u && memchr(line, ' ', line_len) != NULL) continue;
            tripi_anthropic_set_error(out_err, 400, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                      "malformed HTTP header line");
            return -1;
        }
        if (n >= TRIPI_HTTP_MAX_HEADERS) {
            tripi_anthropic_set_error(out_err, 431, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                      "too many HTTP headers");
            return -1;
        }
        size_t nlen = (size_t)(colon - line);
        list[n].name      = line;
        list[n].name_len  = nlen;
        list[n].value     = colon + 1u;
        list[n].value_len = line_len - nlen - 1u;
        n++;
    }

    return tripi_anthropic_parse_raw_headers(list, n, out_hdrs, out_err);
}

int tripi_anthropic_validate_headers(const TriPiAnthropicHeaders *hdrs,
                                     TriPiAnthropicError *out_err) {
    if (out_err) memset(out_err, 0, sizeof(*out_err));
    if (!hdrs) {
        tripi_anthropic_set_error(out_err, 400, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                  "missing request headers");
        return -1;
    }

    /* 1. Credential framing & conflict checks */
    if (hdrs->auth_ext.header_syntax_error) {
        tripi_anthropic_set_error(out_err, 400, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                  "malformed HTTP header syntax");
        return -1;
    }
    if (hdrs->auth_ext.cred_status != TRIPI_AUTH_CRED_NONE &&
        hdrs->auth_ext.cred_status != TRIPI_AUTH_CRED_OK) {
        const char *msg = "invalid authentication header";
        if (hdrs->auth_ext.cred_status == TRIPI_AUTH_CRED_ERR_CONFLICTING) {
            msg = "conflicting x-api-key and Authorization credentials";
        } else if (hdrs->auth_ext.cred_status == TRIPI_AUTH_CRED_ERR_DUPLICATE) {
            msg = "duplicate authentication header";
        } else if (hdrs->auth_ext.cred_status == TRIPI_AUTH_CRED_ERR_EMPTY) {
            msg = "empty authentication credential";
        } else if (hdrs->auth_ext.cred_status == TRIPI_AUTH_CRED_ERR_OVERSIZED) {
            msg = "oversized authentication credential";
        }
        tripi_anthropic_set_error(out_err, 400, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST, "%s", msg);
        return -1;
    }

    /* 2. Required pinned anthropic-version: 2023-06-01 */
    if (!hdrs->has_version || hdrs->version[0] == '\0') {
        tripi_anthropic_set_error(out_err, 400, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                  "missing required 'anthropic-version' header (supported: %s)",
                                  TRIPI_ANTHROPIC_VERSION_PINNED);
        return -1;
    }
    if (hdrs->dup_version) {
        tripi_anthropic_set_error(out_err, 400, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                  "duplicate 'anthropic-version' header");
        return -1;
    }
    if (hdrs->version_oversized || strcmp(hdrs->version, TRIPI_ANTHROPIC_VERSION_PINNED) != 0) {
        tripi_anthropic_set_error(out_err, 400, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                  "unsupported 'anthropic-version' '%s' (supported: %s)",
                                  hdrs->version_oversized ? "<oversized>" : hdrs->version,
                                  TRIPI_ANTHROPIC_VERSION_PINNED);
        return -1;
    }

    /* 3. Explicit rejection of unsupported anthropic-beta flags */
    if (hdrs->has_beta) {
        if (hdrs->beta_oversized) {
            tripi_anthropic_set_error(out_err, 400, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                      "oversized 'anthropic-beta' header");
            return -1;
        }
        if (hdrs->beta_empty || hdrs->beta[0] == '\0') {
            tripi_anthropic_set_error(out_err, 400, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                      "empty 'anthropic-beta' header value");
            return -1;
        }
        /* Parse first beta token for clear actionable error message */
        const char *p = hdrs->beta;
        size_t blen = strlen(p);
        const char *comma = (const char *)memchr(p, ',', blen);
        size_t tok_raw_len = comma ? (size_t)(comma - p) : blen;
        const char *tok = NULL;
        size_t tok_len = 0u;
        anth_trim_ows(p, tok_raw_len, &tok, &tok_len);
        tripi_anthropic_set_error(out_err, 400, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                  "unsupported 'anthropic-beta' feature: '%.*s'",
                                  (int)(tok_len < 64u ? tok_len : 64u),
                                  tok_len > 0u ? tok : "");
        return -1;
    }

    return 0;
}

int tripi_anthropic_headers_from_http_req(const TriPiHttpReq *req,
                                          const char *anthropic_version_opt,
                                          const char *anthropic_beta_opt,
                                          TriPiAnthropicHeaders *out_hdrs,
                                          TriPiAnthropicError *out_err) {
    if (out_err) memset(out_err, 0, sizeof(*out_err));
    if (!req || !out_hdrs) {
        tripi_anthropic_set_error(out_err, 400, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                  "null HTTP request");
        return -1;
    }
    memset(out_hdrs, 0, sizeof(*out_hdrs));

    char aerr[192] = {0};
    if (tripi_auth_extract_http_req(req, &out_hdrs->auth_ext, aerr, sizeof(aerr)) != 0) {
        tripi_anthropic_set_error(out_err, 400, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                  "%s", aerr[0] ? aerr : "invalid authentication headers");
        return -1;
    }
    if (req->request_id[0]) {
        out_hdrs->has_request_id = true;
        snprintf(out_hdrs->request_id, sizeof(out_hdrs->request_id), "%s", req->request_id);
    }
    if (anthropic_version_opt) {
        out_hdrs->has_version = true;
        size_t vl = strlen(anthropic_version_opt);
        if (vl >= sizeof(out_hdrs->version)) {
            out_hdrs->version_oversized = true;
        } else {
            memcpy(out_hdrs->version, anthropic_version_opt, vl + 1u);
        }
    } else if (req->has_anthropic_version_hdr) {
        out_hdrs->has_version       = true;
        out_hdrs->dup_version       = req->anthropic_version_hdr_dup;
        out_hdrs->version_oversized = req->anthropic_version_hdr_truncated;
        if (!req->anthropic_version_hdr_truncated) {
            snprintf(out_hdrs->version, sizeof(out_hdrs->version), "%s", req->anthropic_version_hdr);
        }
    }
    if (anthropic_beta_opt) {
        out_hdrs->has_beta = true;
        size_t bl = strlen(anthropic_beta_opt);
        if (bl == 0u) {
            out_hdrs->beta_empty = true;
        } else if (bl >= sizeof(out_hdrs->beta)) {
            out_hdrs->beta_oversized = true;
        } else {
            memcpy(out_hdrs->beta, anthropic_beta_opt, bl + 1u);
        }
    } else if (req->has_anthropic_beta_hdr) {
        out_hdrs->has_beta       = true;
        out_hdrs->beta_oversized = req->anthropic_beta_hdr_truncated;
        if (!req->anthropic_beta_hdr_truncated) {
            size_t bl = strnlen(req->anthropic_beta_hdr, sizeof(req->anthropic_beta_hdr));
            if (bl == 0u) {
                out_hdrs->beta_empty = true;
            } else {
                memcpy(out_hdrs->beta, req->anthropic_beta_hdr, bl);
                out_hdrs->beta[bl] = '\0';
            }
        }
    }
    return 0;
}

/* ============================================================================
 * Request Validation & Translation into P1 TriPiPromptRequest
 * ============================================================================ */

typedef struct {
    char id[128];
    char name[128];
} AnthToolUseRef;

static const char *anth_find_tool_name(const AnthToolUseRef *refs, size_t n_refs, const char *id) {
    if (!id || !id[0]) return NULL;
    for (size_t i = n_refs; i > 0u; i--) {
        if (strcmp(refs[i - 1u].id, id) == 0) return refs[i - 1u].name;
    }
    return NULL;
}

static int anth_append_data_uri_image(TriPiJsonBuf *jb, const TriPiJson *blk,
                                      TriPiAnthropicError *out_err) {
    const TriPiJson *src = tripi_json_get(blk, "source");
    if (!src || src->type != TRIPI_JSON_OBJECT) {
        tripi_anthropic_set_error(out_err, 400, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                  "image content block requires a 'source' object");
        return -1;
    }
    const char *stype = NULL;
    size_t stlen = 0u;
    if (!anth_json_clean_str(tripi_json_get(src, "type"), &stype, &stlen) || stlen == 0u) {
        tripi_anthropic_set_error(out_err, 400, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                  "image source requires a non-empty 'type'");
        return -1;
    }
    if (strcmp(stype, "url") == 0 || strcmp(stype, "file") == 0) {
        tripi_anthropic_set_error(out_err, 400, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                  "remote URL/file image sources (source.type='%s') are not supported until D6",
                                  stype);
        return -1;
    }
    if (strcmp(stype, "base64") != 0) {
        tripi_anthropic_set_error(out_err, 400, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                  "unsupported image source.type '%s' (supported: 'base64')", stype);
        return -1;
    }
    const char *mtype = NULL;
    size_t mlen = 0u;
    if (!anth_json_clean_str(tripi_json_get(src, "media_type"), &mtype, &mlen) ||
        !anth_is_supported_image_mime(mtype)) {
        tripi_anthropic_set_error(out_err, 400, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                  "unsupported or missing image media_type (supported: image/png, image/jpeg, image/gif, image/bmp)");
        return -1;
    }
    const char *data = NULL;
    size_t dlen = 0u;
    if (!anth_json_clean_str(tripi_json_get(src, "data"), &data, &dlen) ||
        !anth_validate_base64(data, dlen, TRIPI_MM_MAX_MEDIA_BYTES)) {
        tripi_anthropic_set_error(out_err, 400, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                  "image source.data must be valid non-empty base64 within size limits");
        return -1;
    }
    if (anth_validate_cache_control(tripi_json_get(blk, "cache_control"), out_err) != 0) {
        return -1;
    }

    TriPiJsonBuf uri;
    tripi_jb_init(&uri, mlen + dlen + 24u);
    if (!uri.buf) {
        tripi_anthropic_set_error(out_err, 500, TRIPI_ANTHROPIC_ERR_API, "out of memory");
        return -1;
    }
    tripi_jb_puts(&uri, "data:");
    tripi_jb_raw(&uri, mtype, mlen);
    tripi_jb_puts(&uri, ";base64,");
    tripi_jb_raw(&uri, data, dlen);

    tripi_jb_puts(jb, "{\"type\":\"image_url\",\"image_url\":{\"url\":");
    tripi_jb_str(jb, uri.buf, uri.len);
    tripi_jb_puts(jb, "}}");
    tripi_jb_free(&uri);
    return 0;
}

static int anth_parse_system(const TriPiJson *jsys, char **out_sys, TriPiAnthropicError *out_err) {
    *out_sys = NULL;
    if (!jsys || jsys->type == TRIPI_JSON_NULL) return 0;

    if (jsys->type == TRIPI_JSON_STRING) {
        const char *s = NULL;
        size_t slen = 0u;
        if (!anth_json_clean_str(jsys, &s, &slen)) {
            tripi_anthropic_set_error(out_err, 400, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                      "system string contains embedded NUL");
            return -1;
        }
        *out_sys = anth_dup_n(s, slen);
        if (!*out_sys) {
            tripi_anthropic_set_error(out_err, 500, TRIPI_ANTHROPIC_ERR_API, "out of memory");
            return -1;
        }
        return 0;
    }

    if (jsys->type != TRIPI_JSON_ARRAY) {
        tripi_anthropic_set_error(out_err, 400, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                  "system must be a string or an array of text blocks");
        return -1;
    }

    TriPiJsonBuf sb;
    tripi_jb_init(&sb, 256u);
    if (!sb.buf) {
        tripi_anthropic_set_error(out_err, 500, TRIPI_ANTHROPIC_ERR_API, "out of memory");
        return -1;
    }
    for (size_t i = 0; i < jsys->v.arr.len; i++) {
        const TriPiJson *blk = jsys->v.arr.items[i];
        if (!blk || blk->type != TRIPI_JSON_OBJECT) {
            tripi_jb_free(&sb);
            tripi_anthropic_set_error(out_err, 400, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                      "each system block must be a JSON object");
            return -1;
        }
        const char *btype = NULL;
        size_t btlen = 0u;
        if (!anth_json_clean_str(tripi_json_get(blk, "type"), &btype, &btlen)) {
            tripi_jb_free(&sb);
            tripi_anthropic_set_error(out_err, 400, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                      "system block missing 'type'");
            return -1;
        }
        if (strcmp(btype, "document") == 0) {
            tripi_jb_free(&sb);
            tripi_anthropic_set_error(out_err, 400, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                      "document blocks are not supported until D7");
            return -1;
        }
        if (strcmp(btype, "text") != 0) {
            tripi_jb_free(&sb);
            tripi_anthropic_set_error(out_err, 400, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                      "unsupported system block type '%s' (only 'text' is supported)",
                                      btype);
            return -1;
        }
        if (anth_validate_cache_control(tripi_json_get(blk, "cache_control"), out_err) != 0) {
            tripi_jb_free(&sb);
            return -1;
        }
        const char *txt = NULL;
        size_t tlen = 0u;
        if (!anth_json_clean_str(tripi_json_get(blk, "text"), &txt, &tlen)) {
            tripi_jb_free(&sb);
            tripi_anthropic_set_error(out_err, 400, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                      "system text block requires a valid 'text' string");
            return -1;
        }
        if (i > 0u && sb.len > 0u && tlen > 0u) tripi_jb_puts(&sb, "\n\n");
        tripi_jb_raw(&sb, txt, tlen);
    }

    *out_sys = sb.buf;
    return 0;
}

static int anth_translate_tools(const TriPiJson *jtools,
                                TriPiJson **out_openai_tools,
                                TriPiAnthropicError *out_err) {
    *out_openai_tools = NULL;
    if (!jtools || jtools->type == TRIPI_JSON_NULL) return 0;
    if (jtools->type != TRIPI_JSON_ARRAY) {
        tripi_anthropic_set_error(out_err, 400, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                  "tools must be a JSON array");
        return -1;
    }
    if (jtools->v.arr.len == 0u) return 0;
    if (jtools->v.arr.len > TRIPI_ANTHROPIC_MAX_TOOLS) {
        tripi_anthropic_set_error(out_err, 400, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                  "too many tools (max %u)", TRIPI_ANTHROPIC_MAX_TOOLS);
        return -1;
    }

    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 512u);
    if (!jb.buf) {
        tripi_anthropic_set_error(out_err, 500, TRIPI_ANTHROPIC_ERR_API, "out of memory");
        return -1;
    }
    tripi_jb_putc(&jb, '[');
    for (size_t i = 0; i < jtools->v.arr.len; i++) {
        const TriPiJson *t = jtools->v.arr.items[i];
        if (!t || t->type != TRIPI_JSON_OBJECT) {
            tripi_jb_free(&jb);
            tripi_anthropic_set_error(out_err, 400, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                      "tools[%zu] must be a JSON object", i);
            return -1;
        }
        const TriPiJson *jtype = tripi_json_get(t, "type");
        if (jtype && jtype->type != TRIPI_JSON_NULL) {
            const char *ts = NULL;
            size_t tslen = 0u;
            if (!anth_json_clean_str(jtype, &ts, &tslen) || strcmp(ts, "custom") != 0) {
                tripi_jb_free(&jb);
                tripi_anthropic_set_error(out_err, 400, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                          "hosted/beta tool type '%s' is not supported (only custom function tools supported)",
                                          ts ? ts : "<invalid>");
                return -1;
            }
        }
        if (anth_validate_cache_control(tripi_json_get(t, "cache_control"), out_err) != 0) {
            tripi_jb_free(&jb);
            return -1;
        }
        const char *name = NULL;
        size_t nlen = 0u;
        if (!anth_json_clean_str(tripi_json_get(t, "name"), &name, &nlen) || nlen == 0u || nlen > 128u) {
            tripi_jb_free(&jb);
            tripi_anthropic_set_error(out_err, 400, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                      "tools[%zu] requires a non-empty 'name' string", i);
            return -1;
        }
        const TriPiJson *jschema = tripi_json_get(t, "input_schema");
        if (!jschema || jschema->type != TRIPI_JSON_OBJECT) {
            tripi_jb_free(&jb);
            tripi_anthropic_set_error(out_err, 400, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                      "tools[%zu] requires an 'input_schema' JSON object", i);
            return -1;
        }
        const TriPiJson *jdesc = tripi_json_get(t, "description");
        const char *desc = "";
        size_t dlen = 0u;
        if (jdesc && jdesc->type != TRIPI_JSON_NULL) {
            if (!anth_json_clean_str(jdesc, &desc, &dlen)) {
                tripi_jb_free(&jb);
                tripi_anthropic_set_error(out_err, 400, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                          "tools[%zu].description must be a clean string", i);
                return -1;
            }
        }

        if (i > 0u) tripi_jb_putc(&jb, ',');
        tripi_jb_puts(&jb, "{\"type\":\"function\",\"function\":{\"name\":");
        tripi_jb_str(&jb, name, nlen);
        tripi_jb_puts(&jb, ",\"description\":");
        tripi_jb_str(&jb, desc, dlen);
        tripi_jb_puts(&jb, ",\"parameters\":");
        tripi_jb_json(&jb, jschema);
        tripi_jb_puts(&jb, "}}");
    }
    tripi_jb_putc(&jb, ']');

    TriPiJson *parsed = tripi_json_parse(jb.buf, jb.len);
    tripi_jb_free(&jb);
    if (!parsed) {
        tripi_anthropic_set_error(out_err, 500, TRIPI_ANTHROPIC_ERR_API,
                                  "failed to materialize translated tools");
        return -1;
    }
    *out_openai_tools = parsed;
    return 0;
}

static bool anth_tools_contain(const TriPiJson *openai_tools, const char *name) {
    if (!openai_tools || openai_tools->type != TRIPI_JSON_ARRAY || !name || !name[0]) return false;
    for (size_t i = 0; i < openai_tools->v.arr.len; i++) {
        const TriPiJson *t = openai_tools->v.arr.items[i];
        const TriPiJson *fn = (t && t->type == TRIPI_JSON_OBJECT) ? tripi_json_get(t, "function") : NULL;
        const char *n = (fn && fn->type == TRIPI_JSON_OBJECT) ? tripi_json_get_str(fn, "name", NULL) : NULL;
        if (n && strcmp(n, name) == 0) return true;
    }
    return false;
}

static int anth_translate_tool_choice(const TriPiJson *jtc,
                                      const TriPiJson *openai_tools,
                                      TriPiAnthropicRequest *out_req,
                                      TriPiAnthropicError *out_err) {
    if (!jtc || jtc->type == TRIPI_JSON_NULL) return 0;
    if (jtc->type != TRIPI_JSON_OBJECT) {
        tripi_anthropic_set_error(out_err, 400, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                  "tool_choice must be a JSON object");
        return -1;
    }
    const char *tc_type = NULL;
    size_t tlen = 0u;
    if (!anth_json_clean_str(tripi_json_get(jtc, "type"), &tc_type, &tlen) || tlen == 0u) {
        tripi_anthropic_set_error(out_err, 400, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                  "tool_choice requires a 'type' string ('auto', 'any', 'none', or 'tool')");
        return -1;
    }

    const TriPiJson *jdp = tripi_json_get(jtc, "disable_parallel_tool_use");
    if (jdp && jdp->type != TRIPI_JSON_NULL) {
        if (jdp->type != TRIPI_JSON_BOOL) {
            tripi_anthropic_set_error(out_err, 400, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                      "tool_choice.disable_parallel_tool_use must be a boolean");
            return -1;
        }
        if (jdp->v.b) {
            out_req->prompt_req.parallel_tool_calls = false;
            out_req->prompt_req.max_tool_calls      = 1;
        }
    }

    bool has_tools = (openai_tools && openai_tools->type == TRIPI_JSON_ARRAY &&
                      openai_tools->v.arr.len > 0u);

    if (strcmp(tc_type, "auto") == 0) {
        out_req->prompt_req.tool_choice_kind = TRIPI_TOOL_CHOICE_AUTO;
        out_req->_owned_jtool_choice = tripi_json_parse("\"auto\"", 6u);
    } else if (strcmp(tc_type, "none") == 0) {
        out_req->prompt_req.tool_choice_kind = TRIPI_TOOL_CHOICE_NONE;
        out_req->_owned_jtool_choice = tripi_json_parse("\"none\"", 6u);
    } else if (strcmp(tc_type, "any") == 0) {
        if (!has_tools) {
            tripi_anthropic_set_error(out_err, 400, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                      "tool_choice.type='any' requires at least one declared tool");
            return -1;
        }
        out_req->prompt_req.tool_choice_kind = TRIPI_TOOL_CHOICE_REQUIRED;
        out_req->_owned_jtool_choice = tripi_json_parse("\"required\"", 10u);
    } else if (strcmp(tc_type, "tool") == 0) {
        const char *fname = NULL;
        size_t flen = 0u;
        if (!anth_json_clean_str(tripi_json_get(jtc, "name"), &fname, &flen) || flen == 0u || flen > 128u) {
            tripi_anthropic_set_error(out_err, 400, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                      "tool_choice.type='tool' requires a non-empty 'name' string");
            return -1;
        }
        if (!has_tools || !anth_tools_contain(openai_tools, fname)) {
            tripi_anthropic_set_error(out_err, 400, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                      "tool_choice references undeclared tool '%s'", fname);
            return -1;
        }
        out_req->prompt_req.tool_choice_kind = TRIPI_TOOL_CHOICE_FUNCTION;
        out_req->_owned_forced_tool = anth_dup_n(fname, flen);
        if (!out_req->_owned_forced_tool) {
            tripi_anthropic_set_error(out_err, 500, TRIPI_ANTHROPIC_ERR_API, "out of memory");
            return -1;
        }
        out_req->prompt_req.forced_tool_name = out_req->_owned_forced_tool;

        TriPiJsonBuf tcb;
        tripi_jb_init(&tcb, flen + 64u);
        if (!tcb.buf) {
            tripi_anthropic_set_error(out_err, 500, TRIPI_ANTHROPIC_ERR_API, "out of memory");
            return -1;
        }
        tripi_jb_puts(&tcb, "{\"type\":\"function\",\"function\":{\"name\":");
        tripi_jb_str(&tcb, fname, flen);
        tripi_jb_puts(&tcb, "}}");
        out_req->_owned_jtool_choice = tripi_json_parse(tcb.buf, tcb.len);
        tripi_jb_free(&tcb);
    } else {
        tripi_anthropic_set_error(out_err, 400, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                  "unsupported tool_choice.type '%s'", tc_type);
        return -1;
    }

    if (!out_req->_owned_jtool_choice) {
        tripi_anthropic_set_error(out_err, 500, TRIPI_ANTHROPIC_ERR_API, "out of memory");
        return -1;
    }
    out_req->prompt_req.jtool_choice = out_req->_owned_jtool_choice;
    return 0;
}

static int anth_format_tool_result_content(const TriPiJson *jcontent,
                                           bool is_error,
                                           TriPiJsonBuf *out_text,
                                           TriPiJsonBuf *out_parts_json,
                                           bool *out_has_images,
                                           TriPiAnthropicError *out_err) {
    if (out_has_images) *out_has_images = false;
    if (is_error) tripi_jb_puts(out_text, "[Error] ");

    if (!jcontent || jcontent->type == TRIPI_JSON_NULL) {
        if (is_error && out_text->len >= 8u) out_text->len = 7u; /* "[Error]" */
        return 0;
    }
    if (jcontent->type == TRIPI_JSON_STRING) {
        const char *s = NULL;
        size_t slen = 0u;
        if (!anth_json_clean_str(jcontent, &s, &slen)) {
            tripi_anthropic_set_error(out_err, 400, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                      "tool_result content contains embedded NUL");
            return -1;
        }
        tripi_jb_raw(out_text, s, slen);
        return 0;
    }
    if (jcontent->type != TRIPI_JSON_ARRAY) {
        tripi_anthropic_set_error(out_err, 400, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                  "tool_result.content must be a string or array of content blocks");
        return -1;
    }

    tripi_jb_putc(out_parts_json, '[');
    int n_parts = 0;
    bool first_txt = true;
    bool err_prefix_pending = is_error;

    for (size_t i = 0; i < jcontent->v.arr.len; i++) {
        const TriPiJson *blk = jcontent->v.arr.items[i];
        if (!blk || blk->type != TRIPI_JSON_OBJECT) {
            tripi_anthropic_set_error(out_err, 400, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                      "tool_result content block must be an object");
            return -1;
        }
        const char *btype = NULL;
        size_t btlen = 0u;
        if (!anth_json_clean_str(tripi_json_get(blk, "type"), &btype, &btlen)) {
            tripi_anthropic_set_error(out_err, 400, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                      "tool_result content block missing 'type'");
            return -1;
        }
        if (strcmp(btype, "document") == 0) {
            tripi_anthropic_set_error(out_err, 400, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                      "document blocks in tool_result are not supported until D7");
            return -1;
        }
        if (strcmp(btype, "text") == 0) {
            if (anth_validate_cache_control(tripi_json_get(blk, "cache_control"), out_err) != 0) {
                return -1;
            }
            const char *txt = NULL;
            size_t tlen = 0u;
            if (!anth_json_clean_str(tripi_json_get(blk, "text"), &txt, &tlen)) {
                tripi_anthropic_set_error(out_err, 400, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                          "tool_result text block requires a clean 'text' string");
                return -1;
            }
            if (!first_txt && tlen > 0u) tripi_jb_putc(out_text, '\n');
            tripi_jb_raw(out_text, txt, tlen);
            first_txt = false;

            if (n_parts > 0) tripi_jb_putc(out_parts_json, ',');
            tripi_jb_puts(out_parts_json, "{\"type\":\"text\",\"text\":");
            if (err_prefix_pending) {
                TriPiJsonBuf prefixed;
                tripi_jb_init(&prefixed, tlen + 16u);
                if (!prefixed.buf) {
                    tripi_anthropic_set_error(out_err, 500, TRIPI_ANTHROPIC_ERR_API, "out of memory");
                    return -1;
                }
                tripi_jb_puts(&prefixed, "[Error] ");
                tripi_jb_raw(&prefixed, txt, tlen);
                tripi_jb_str(out_parts_json, prefixed.buf, prefixed.len);
                tripi_jb_free(&prefixed);
                err_prefix_pending = false;
            } else {
                tripi_jb_str(out_parts_json, txt, tlen);
            }
            tripi_jb_putc(out_parts_json, '}');
            n_parts++;
        } else if (strcmp(btype, "image") == 0) {
            if (err_prefix_pending) {
                if (n_parts > 0) tripi_jb_putc(out_parts_json, ',');
                tripi_jb_puts(out_parts_json, "{\"type\":\"text\",\"text\":\"[Error] \"}");
                n_parts++;
                err_prefix_pending = false;
            }
            if (n_parts > 0) tripi_jb_putc(out_parts_json, ',');
            if (anth_append_data_uri_image(out_parts_json, blk, out_err) != 0) {
                return -1;
            }
            n_parts++;
            if (out_has_images) *out_has_images = true;
        } else {
            tripi_anthropic_set_error(out_err, 400, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                      "unsupported block type '%s' inside tool_result", btype);
            return -1;
        }
    }
    tripi_jb_putc(out_parts_json, ']');
    return 0;
}

static int anth_translate_messages(const TriPiJson *jmsgs,
                                   TriPiAnthropicRequest *out_req,
                                   TriPiAnthropicError *out_err) {
    if (!jmsgs || jmsgs->type != TRIPI_JSON_ARRAY || jmsgs->v.arr.len == 0u) {
        tripi_anthropic_set_error(out_err, 400, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                  "messages must be a non-empty JSON array");
        return -1;
    }

    AnthToolUseRef *refs = (AnthToolUseRef *)calloc(TRIPI_ANTHROPIC_MAX_TOOL_REFS,
                                                    sizeof(AnthToolUseRef));
    if (!refs) {
        tripi_anthropic_set_error(out_err, 500, TRIPI_ANTHROPIC_ERR_API, "out of memory");
        return -1;
    }
    size_t n_refs = 0u;

    TriPiJsonBuf out_arr;
    tripi_jb_init(&out_arr, 1024u);
    if (!out_arr.buf) {
        free(refs);
        tripi_anthropic_set_error(out_err, 500, TRIPI_ANTHROPIC_ERR_API, "out of memory");
        return -1;
    }
    tripi_jb_putc(&out_arr, '[');
    bool first_out_msg = true;

    size_t n_msgs = jmsgs->v.arr.len;
    for (size_t i = 0; i < n_msgs; i++) {
        const TriPiJson *m = jmsgs->v.arr.items[i];
        if (!m || m->type != TRIPI_JSON_OBJECT) {
            tripi_anthropic_set_error(out_err, 400, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                      "messages[%zu] must be a JSON object", i);
            goto fail;
        }
        const char *role = NULL;
        size_t rlen = 0u;
        if (!anth_json_clean_str(tripi_json_get(m, "role"), &role, &rlen) ||
            (strcmp(role, "user") != 0 && strcmp(role, "assistant") != 0)) {
            tripi_anthropic_set_error(out_err, 400, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                      "messages[%zu].role must be 'user' or 'assistant'", i);
            goto fail;
        }
        if (i == 0u && strcmp(role, "user") != 0) {
            tripi_anthropic_set_error(out_err, 400, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                      "first message must have role 'user'");
            goto fail;
        }
        const TriPiJson *jc = tripi_json_get(m, "content");
        if (!jc || (jc->type != TRIPI_JSON_STRING && jc->type != TRIPI_JSON_ARRAY)) {
            tripi_anthropic_set_error(out_err, 400, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                      "messages[%zu].content must be a string or content block array", i);
            goto fail;
        }

        bool is_last = (i + 1u == n_msgs);
        bool is_asst = (strcmp(role, "assistant") == 0);

        if (jc->type == TRIPI_JSON_STRING) {
            const char *txt = NULL;
            size_t tlen = 0u;
            if (!anth_json_clean_str(jc, &txt, &tlen)) {
                tripi_anthropic_set_error(out_err, 400, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                          "messages[%zu].content contains embedded NUL", i);
                goto fail;
            }
            /* Trailing plain-text assistant message -> P1 assistant_prefill! */
            if (is_asst && is_last && i > 0u) {
                out_req->_owned_prefill = anth_dup_n(txt, tlen);
                if (!out_req->_owned_prefill) {
                    tripi_anthropic_set_error(out_err, 500, TRIPI_ANTHROPIC_ERR_API, "out of memory");
                    goto fail;
                }
                out_req->prompt_req.assistant_prefill     = out_req->_owned_prefill;
                out_req->prompt_req.assistant_prefill_len = tlen;
                continue;
            }
            if (!first_out_msg) tripi_jb_putc(&out_arr, ',');
            tripi_jb_puts(&out_arr, "{\"role\":");
            tripi_jb_cstr(&out_arr, role);
            tripi_jb_puts(&out_arr, ",\"content\":");
            tripi_jb_str(&out_arr, txt, tlen);
            tripi_jb_putc(&out_arr, '}');
            first_out_msg = false;
            continue;
        }

        /* Array of content blocks */
        if (jc->v.arr.len == 0u) {
            tripi_anthropic_set_error(out_err, 400, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                      "messages[%zu].content array must not be empty", i);
            goto fail;
        }

        TriPiJsonBuf parts_json;
        TriPiJsonBuf plain_text;
        TriPiJsonBuf tool_calls_json;
        tripi_jb_init(&parts_json, 256u);
        tripi_jb_init(&plain_text, 256u);
        tripi_jb_init(&tool_calls_json, 256u);
        if (!parts_json.buf || !plain_text.buf || !tool_calls_json.buf) {
            tripi_jb_free(&parts_json);
            tripi_jb_free(&plain_text);
            tripi_jb_free(&tool_calls_json);
            tripi_anthropic_set_error(out_err, 500, TRIPI_ANTHROPIC_ERR_API, "out of memory");
            goto fail;
        }

        bool msg_has_img = false;
        bool msg_has_text = false;
        int  n_parts = 0;
        int  n_tcalls = 0;
        int  n_tresults = 0;
        bool block_ok = true;

        tripi_jb_putc(&parts_json, '[');
        tripi_jb_putc(&tool_calls_json, '[');

        for (size_t k = 0; k < jc->v.arr.len; k++) {
            const TriPiJson *blk = jc->v.arr.items[k];
            if (!blk || blk->type != TRIPI_JSON_OBJECT) {
                tripi_anthropic_set_error(out_err, 400, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                          "messages[%zu].content[%zu] must be a JSON object", i, k);
                block_ok = false;
                break;
            }
            const char *btype = NULL;
            size_t btlen = 0u;
            if (!anth_json_clean_str(tripi_json_get(blk, "type"), &btype, &btlen) || btlen == 0u) {
                tripi_anthropic_set_error(out_err, 400, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                          "messages[%zu].content[%zu] missing 'type'", i, k);
                block_ok = false;
                break;
            }

            if (strcmp(btype, "document") == 0) {
                tripi_anthropic_set_error(out_err, 400, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                          "document content blocks are not supported until D7");
                block_ok = false;
                break;
            }
            if (strcmp(btype, "redacted_thinking") == 0) {
                tripi_anthropic_set_error(out_err, 400, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                          "redacted_thinking signed blocks are not supported");
                block_ok = false;
                break;
            }
            if (strcmp(btype, "thinking") == 0) {
                if (tripi_json_get(blk, "signature") != NULL) {
                    tripi_anthropic_set_error(out_err, 400, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                              "signed thinking blocks (signature) are not supported");
                } else {
                    tripi_anthropic_set_error(out_err, 400, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                              "thinking content blocks are not supported");
                }
                block_ok = false;
                break;
            }

            if (strcmp(btype, "text") == 0) {
                if (anth_validate_cache_control(tripi_json_get(blk, "cache_control"), out_err) != 0) {
                    block_ok = false;
                    break;
                }
                const char *txt = NULL;
                size_t tlen = 0u;
                if (!anth_json_clean_str(tripi_json_get(blk, "text"), &txt, &tlen)) {
                    tripi_anthropic_set_error(out_err, 400, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                              "text content block requires a clean 'text' string");
                    block_ok = false;
                    break;
                }
                if (n_parts > 0) tripi_jb_putc(&parts_json, ',');
                tripi_jb_puts(&parts_json, "{\"type\":\"text\",\"text\":");
                tripi_jb_str(&parts_json, txt, tlen);
                tripi_jb_putc(&parts_json, '}');
                n_parts++;

                if (msg_has_text && plain_text.len > 0u && tlen > 0u) tripi_jb_putc(&plain_text, '\n');
                tripi_jb_raw(&plain_text, txt, tlen);
                msg_has_text = true;
            } else if (strcmp(btype, "image") == 0) {
                if (is_asst) {
                    tripi_anthropic_set_error(out_err, 400, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                              "image blocks are only valid in user messages");
                    block_ok = false;
                    break;
                }
                if (n_parts > 0) tripi_jb_putc(&parts_json, ',');
                if (anth_append_data_uri_image(&parts_json, blk, out_err) != 0) {
                    block_ok = false;
                    break;
                }
                n_parts++;
                msg_has_img = true;
                out_req->has_images = true;
            } else if (strcmp(btype, "tool_use") == 0) {
                if (!is_asst) {
                    tripi_anthropic_set_error(out_err, 400, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                              "tool_use blocks are only valid in assistant messages");
                    block_ok = false;
                    break;
                }
                if (anth_validate_cache_control(tripi_json_get(blk, "cache_control"), out_err) != 0) {
                    block_ok = false;
                    break;
                }
                const char *tid = NULL, *tname = NULL;
                size_t tid_len = 0u, tname_len = 0u;
                if (!anth_json_clean_str(tripi_json_get(blk, "id"), &tid, &tid_len) || tid_len == 0u || tid_len >= 128u) {
                    tripi_anthropic_set_error(out_err, 400, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                              "tool_use block requires a non-empty 'id' string");
                    block_ok = false;
                    break;
                }
                if (!anth_json_clean_str(tripi_json_get(blk, "name"), &tname, &tname_len) || tname_len == 0u || tname_len >= 128u) {
                    tripi_anthropic_set_error(out_err, 400, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                              "tool_use block requires a non-empty 'name' string");
                    block_ok = false;
                    break;
                }
                const TriPiJson *jinput = tripi_json_get(blk, "input");
                if (!jinput || jinput->type != TRIPI_JSON_OBJECT) {
                    tripi_anthropic_set_error(out_err, 400, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                              "tool_use block requires an 'input' JSON object");
                    block_ok = false;
                    break;
                }
                if (n_refs < TRIPI_ANTHROPIC_MAX_TOOL_REFS) {
                    memcpy(refs[n_refs].id, tid, tid_len + 1u);
                    memcpy(refs[n_refs].name, tname, tname_len + 1u);
                    n_refs++;
                }
                TriPiJsonBuf arg_str;
                tripi_jb_init(&arg_str, 128u);
                if (!arg_str.buf) {
                    tripi_anthropic_set_error(out_err, 500, TRIPI_ANTHROPIC_ERR_API, "out of memory");
                    block_ok = false;
                    break;
                }
                tripi_jb_json(&arg_str, jinput);

                if (n_tcalls > 0) tripi_jb_putc(&tool_calls_json, ',');
                tripi_jb_puts(&tool_calls_json, "{\"id\":");
                tripi_jb_str(&tool_calls_json, tid, tid_len);
                tripi_jb_puts(&tool_calls_json, ",\"type\":\"function\",\"function\":{\"name\":");
                tripi_jb_str(&tool_calls_json, tname, tname_len);
                tripi_jb_puts(&tool_calls_json, ",\"arguments\":");
                tripi_jb_str(&tool_calls_json, arg_str.buf, arg_str.len);
                tripi_jb_puts(&tool_calls_json, "}}");
                tripi_jb_free(&arg_str);
                n_tcalls++;
            } else if (strcmp(btype, "tool_result") == 0) {
                if (is_asst) {
                    tripi_anthropic_set_error(out_err, 400, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                              "tool_result blocks are only valid in user messages");
                    block_ok = false;
                    break;
                }
                if (anth_validate_cache_control(tripi_json_get(blk, "cache_control"), out_err) != 0) {
                    block_ok = false;
                    break;
                }
                const char *tuid = NULL;
                size_t tuid_len = 0u;
                if (!anth_json_clean_str(tripi_json_get(blk, "tool_use_id"), &tuid, &tuid_len) || tuid_len == 0u) {
                    tripi_anthropic_set_error(out_err, 400, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                              "tool_result block requires a non-empty 'tool_use_id'");
                    block_ok = false;
                    break;
                }
                const TriPiJson *jerr = tripi_json_get(blk, "is_error");
                if (jerr && jerr->type != TRIPI_JSON_NULL && jerr->type != TRIPI_JSON_BOOL) {
                    tripi_anthropic_set_error(out_err, 400, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                              "tool_result.is_error must be a boolean");
                    block_ok = false;
                    break;
                }
                bool is_err_flag = (jerr && jerr->type == TRIPI_JSON_BOOL && jerr->v.b);

                TriPiJsonBuf tr_text;
                TriPiJsonBuf tr_parts_json;
                tripi_jb_init(&tr_text, 128u);
                tripi_jb_init(&tr_parts_json, 128u);
                if (!tr_text.buf || !tr_parts_json.buf) {
                    tripi_jb_free(&tr_text);
                    tripi_jb_free(&tr_parts_json);
                    tripi_anthropic_set_error(out_err, 500, TRIPI_ANTHROPIC_ERR_API, "out of memory");
                    block_ok = false;
                    break;
                }
                bool tr_has_img = false;
                if (anth_format_tool_result_content(tripi_json_get(blk, "content"),
                                                    is_err_flag, &tr_text, &tr_parts_json,
                                                    &tr_has_img, out_err) != 0) {
                    tripi_jb_free(&tr_text);
                    tripi_jb_free(&tr_parts_json);
                    block_ok = false;
                    break;
                }
                if (tr_has_img) out_req->has_images = true;
                const char *resolved_name = anth_find_tool_name(refs, n_refs, tuid);
                if (!first_out_msg) tripi_jb_putc(&out_arr, ',');
                tripi_jb_puts(&out_arr, "{\"role\":\"tool\",\"tool_call_id\":");
                tripi_jb_str(&out_arr, tuid, tuid_len);
                if (resolved_name) {
                    tripi_jb_puts(&out_arr, ",\"name\":");
                    tripi_jb_cstr(&out_arr, resolved_name);
                }
                tripi_jb_puts(&out_arr, ",\"content\":");
                if (tr_has_img) {
                    tripi_jb_raw(&out_arr, tr_parts_json.buf, tr_parts_json.len);
                } else {
                    tripi_jb_str(&out_arr, tr_text.buf, tr_text.len);
                }
                tripi_jb_putc(&out_arr, '}');
                first_out_msg = false;
                tripi_jb_free(&tr_text);
                tripi_jb_free(&tr_parts_json);
                n_tresults++;
            } else {
                tripi_anthropic_set_error(out_err, 400, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                          "unsupported content block type '%s'", btype);
                block_ok = false;
                break;
            }
        }

        tripi_jb_putc(&parts_json, ']');
        tripi_jb_putc(&tool_calls_json, ']');

        if (!block_ok) {
            tripi_jb_free(&parts_json);
            tripi_jb_free(&plain_text);
            tripi_jb_free(&tool_calls_json);
            goto fail;
        }

        /* Emit trailing assistant text-only array as assistant_prefill */
        if (is_asst && is_last && i > 0u && n_tcalls == 0 && !msg_has_img) {
            out_req->_owned_prefill = anth_dup_n(plain_text.buf, plain_text.len);
            if (!out_req->_owned_prefill) {
                tripi_jb_free(&parts_json);
                tripi_jb_free(&plain_text);
                tripi_jb_free(&tool_calls_json);
                tripi_anthropic_set_error(out_err, 500, TRIPI_ANTHROPIC_ERR_API, "out of memory");
                goto fail;
            }
            out_req->prompt_req.assistant_prefill     = out_req->_owned_prefill;
            out_req->prompt_req.assistant_prefill_len = plain_text.len;
        } else if (n_parts > 0 || n_tcalls > 0 || n_tresults == 0) {
            if (!first_out_msg) tripi_jb_putc(&out_arr, ',');
            tripi_jb_puts(&out_arr, "{\"role\":");
            tripi_jb_cstr(&out_arr, role);
            tripi_jb_puts(&out_arr, ",\"content\":");
            if (msg_has_img) {
                tripi_jb_raw(&out_arr, parts_json.buf, parts_json.len);
            } else {
                tripi_jb_str(&out_arr, plain_text.buf, plain_text.len);
            }
            if (n_tcalls > 0) {
                tripi_jb_puts(&out_arr, ",\"tool_calls\":");
                tripi_jb_raw(&out_arr, tool_calls_json.buf, tool_calls_json.len);
            }
            tripi_jb_putc(&out_arr, '}');
            first_out_msg = false;
        }

        tripi_jb_free(&parts_json);
        tripi_jb_free(&plain_text);
        tripi_jb_free(&tool_calls_json);
    }

    tripi_jb_putc(&out_arr, ']');
    out_req->_owned_jmsgs = tripi_json_parse(out_arr.buf, out_arr.len);
    tripi_jb_free(&out_arr);
    free(refs);
    if (!out_req->_owned_jmsgs || out_req->_owned_jmsgs->type != TRIPI_JSON_ARRAY ||
        out_req->_owned_jmsgs->v.arr.len == 0u) {
        tripi_anthropic_set_error(out_err, 400, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                  "translated message sequence is empty");
        return -1;
    }
    out_req->prompt_req.jmsgs = out_req->_owned_jmsgs;
    return 0;

fail:
    tripi_jb_free(&out_arr);
    free(refs);
    return -1;
}

void tripi_anthropic_request_free(TriPiAnthropicRequest *req) {
    if (!req) return;
    if (req->user_stops) {
        for (int i = 0; i < req->n_user_stops; i++) free(req->user_stops[i]);
        free(req->user_stops);
    }
    tripi_json_free(req->_owned_jmsgs);
    tripi_json_free(req->_owned_jtools);
    tripi_json_free(req->_owned_jtool_choice);
    tripi_json_free(req->_owned_jstop);
    free(req->_owned_system);
    free(req->_owned_prefill);
    free(req->_owned_forced_tool);
    tripi_prompt_req_free_owned(&req->prompt_req);
    tripi_req_opts_destroy(&req->req_opts);
    memset(req, 0, sizeof(*req));
}

int tripi_anthropic_translate_request(const char *json_body,
                                      size_t json_len,
                                      bool is_count_tokens,
                                      const TriPiGenParams *default_gp_opt,
                                      TriPiAnthropicRequest *out_req,
                                      TriPiAnthropicError *out_err) {
    if (out_err) memset(out_err, 0, sizeof(*out_err));
    if (!out_req) {
        tripi_anthropic_set_error(out_err, 400, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                  "null output request");
        return -1;
    }
    memset(out_req, 0, sizeof(*out_req));
    out_req->is_count_tokens = is_count_tokens;
    tripi_req_opts_init_default(&out_req->req_opts);
    tripi_prompt_req_init_default(&out_req->prompt_req, TRIPI_PROMPT_CLIENT_OPENAI);
    out_req->prompt_req.is_chat = true;
    out_req->prompt_req.raw     = false;

    if (default_gp_opt) {
        out_req->gp = *default_gp_opt;
    } else {
        out_req->gp.max_new        = 1024;
        out_req->gp.temperature    = 1.0f;
        out_req->gp.top_k          = 0;
        out_req->gp.top_p          = 1.0f;
        out_req->gp.repeat_penalty = 1.0f;
    }

    if (!json_body || json_len == 0u) {
        tripi_anthropic_set_error(out_err, 400, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                  "empty JSON request body");
        return -1;
    }

    TriPiJson *root = tripi_json_parse(json_body, json_len);
    if (!root || root->type != TRIPI_JSON_OBJECT) {
        tripi_json_free(root);
        tripi_anthropic_set_error(out_err, 400, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                  "request body must be a valid JSON object");
        return -1;
    }
    if (anth_has_duplicate_keys_in_object(root)) {
        tripi_json_free(root);
        tripi_anthropic_set_error(out_err, 400, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                  "duplicate keys in request JSON object");
        return -1;
    }

    /* Reject beta-dependent top-level fields explicitly */
    static const char *const k_unsupported_top[] = {
        "mcp_servers", "container", "context_management"
    };
    for (size_t i = 0; i < sizeof(k_unsupported_top) / sizeof(k_unsupported_top[0]); i++) {
        const TriPiJson *uf = tripi_json_get(root, k_unsupported_top[i]);
        if (uf && uf->type != TRIPI_JSON_NULL) {
            tripi_anthropic_set_error(out_err, 400, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                      "unsupported beta-dependent parameter '%s'",
                                      k_unsupported_top[i]);
            goto fail;
        }
    }

    const TriPiJson *jstier = tripi_json_get(root, "service_tier");
    if (jstier && jstier->type != TRIPI_JSON_NULL) {
        const char *st = NULL;
        size_t stlen = 0u;
        if (!anth_json_clean_str(jstier, &st, &stlen) ||
            (strcmp(st, "auto") != 0 && strcmp(st, "standard_only") != 0)) {
            tripi_anthropic_set_error(out_err, 400, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                      "unsupported service_tier value");
            goto fail;
        }
    }

    /* 1. model (required) */
    const char *model_s = NULL;
    size_t model_len = 0u;
    if (!anth_json_clean_str(tripi_json_get(root, "model"), &model_s, &model_len) ||
        model_len == 0u || model_len >= sizeof(out_req->model)) {
        tripi_anthropic_set_error(out_err, 400, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                  "missing or invalid required 'model' string");
        goto fail;
    }
    memcpy(out_req->model, model_s, model_len + 1u);

    /* 2. max_tokens (REQUIRED positive integer on /v1/messages; optional on /v1/messages/count_tokens) */
    const TriPiJson *jmt = tripi_json_get(root, "max_tokens");
    if (!jmt || jmt->type == TRIPI_JSON_NULL) {
        if (!is_count_tokens) {
            tripi_anthropic_set_error(out_err, 400, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                      "missing required positive integer field 'max_tokens'");
            goto fail;
        }
    } else {
        int64_t mt = 0;
        if (!tripi_json_as_i64_exact(jmt, &mt) || mt < 1 || mt > TRIPI_ANTHROPIC_MAX_TOKENS_CAP) {
            tripi_anthropic_set_error(out_err, 400, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                      "max_tokens must be a positive integer in [1, %d]",
                                      TRIPI_ANTHROPIC_MAX_TOKENS_CAP);
            goto fail;
        }
        out_req->max_tokens     = (int32_t)mt;
        out_req->has_max_tokens = true;
        out_req->gp.max_new     = (int32_t)mt;
        out_req->prompt_req.max_new = (int32_t)mt;
    }

    /* 3. stream */
    const TriPiJson *jstream = tripi_json_get(root, "stream");
    if (jstream && jstream->type != TRIPI_JSON_NULL) {
        if (jstream->type != TRIPI_JSON_BOOL) {
            tripi_anthropic_set_error(out_err, 400, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                      "stream must be a boolean");
            goto fail;
        }
        if (is_count_tokens && jstream->v.b) {
            tripi_anthropic_set_error(out_err, 400, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                      "stream=true is not supported on /v1/messages/count_tokens");
            goto fail;
        }
        out_req->stream = jstream->v.b;
    }

    /* 4. Sampling controls: temperature, top_p, top_k */
    const TriPiJson *jtemp = tripi_json_get(root, "temperature");
    if (jtemp && jtemp->type != TRIPI_JSON_NULL) {
        double tv = 0.0;
        if (!tripi_json_as_f64_finite(jtemp, &tv) || tv < 0.0 || tv > 1.0) {
            tripi_anthropic_set_error(out_err, 400, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                      "temperature must be a finite number in [0.0, 1.0]");
            goto fail;
        }
        out_req->gp.temperature = (float)tv;
        out_req->has_temperature = true;
    }
    const TriPiJson *jtopp = tripi_json_get(root, "top_p");
    if (jtopp && jtopp->type != TRIPI_JSON_NULL) {
        double pv = 0.0;
        if (!tripi_json_as_f64_finite(jtopp, &pv) || pv < 0.0 || pv > 1.0) {
            tripi_anthropic_set_error(out_err, 400, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                      "top_p must be a finite number in [0.0, 1.0]");
            goto fail;
        }
        out_req->gp.top_p = (float)pv;
        out_req->has_top_p = true;
    }
    const TriPiJson *jtopk = tripi_json_get(root, "top_k");
    if (jtopk && jtopk->type != TRIPI_JSON_NULL) {
        int64_t kv = 0;
        if (!tripi_json_as_i64_exact(jtopk, &kv) || kv < 0 || kv > 1000000) {
            tripi_anthropic_set_error(out_err, 400, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                      "top_k must be a non-negative integer");
            goto fail;
        }
        out_req->gp.top_k = (int32_t)kv;
        out_req->has_top_k = true;
    }

    /* 5. stop_sequences */
    const TriPiJson *jstops = tripi_json_get(root, "stop_sequences");
    if (jstops && jstops->type != TRIPI_JSON_NULL) {
        if (jstops->type != TRIPI_JSON_ARRAY) {
            tripi_anthropic_set_error(out_err, 400, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                      "stop_sequences must be an array of strings");
            goto fail;
        }
        if (jstops->v.arr.len > (size_t)TRIPI_ANTHROPIC_MAX_STOPS) {
            tripi_anthropic_set_error(out_err, 400, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                      "stop_sequences exceeds maximum of %d entries",
                                      TRIPI_ANTHROPIC_MAX_STOPS);
            goto fail;
        }
        if (jstops->v.arr.len > 0u) {
            out_req->user_stops = (char **)calloc(jstops->v.arr.len, sizeof(char *));
            if (!out_req->user_stops) {
                tripi_anthropic_set_error(out_err, 500, TRIPI_ANTHROPIC_ERR_API, "out of memory");
                goto fail;
            }
            TriPiJsonBuf sjb;
            tripi_jb_init(&sjb, 128u);
            if (!sjb.buf) {
                tripi_anthropic_set_error(out_err, 500, TRIPI_ANTHROPIC_ERR_API, "out of memory");
                goto fail;
            }
            tripi_jb_putc(&sjb, '[');
            for (size_t i = 0; i < jstops->v.arr.len; i++) {
                const char *ss = NULL;
                size_t slen = 0u;
                if (!anth_json_clean_str(jstops->v.arr.items[i], &ss, &slen) ||
                    slen == 0u || slen > TRIPI_REQ_OPTS_MAX_STOP_LEN) {
                    tripi_jb_free(&sjb);
                    tripi_anthropic_set_error(out_err, 400, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                              "stop_sequences[%zu] must be a non-empty valid string", i);
                    goto fail;
                }
                out_req->user_stops[out_req->n_user_stops] = anth_dup_n(ss, slen);
                if (!out_req->user_stops[out_req->n_user_stops]) {
                    tripi_jb_free(&sjb);
                    tripi_anthropic_set_error(out_err, 500, TRIPI_ANTHROPIC_ERR_API, "out of memory");
                    goto fail;
                }
                out_req->n_user_stops++;
                if (i > 0u) tripi_jb_putc(&sjb, ',');
                tripi_jb_str(&sjb, ss, slen);
            }
            tripi_jb_putc(&sjb, ']');
            out_req->_owned_jstop = tripi_json_parse(sjb.buf, sjb.len);
            tripi_jb_free(&sjb);
            if (!out_req->_owned_jstop) {
                tripi_anthropic_set_error(out_err, 500, TRIPI_ANTHROPIC_ERR_API, "out of memory");
                goto fail;
            }
            out_req->prompt_req.jstop = out_req->_owned_jstop;
        }
    }

    /* 6. thinking configuration (explicitly reject signed/extended thinking mode) */
    const TriPiJson *jthink = tripi_json_get(root, "thinking");
    if (jthink && jthink->type != TRIPI_JSON_NULL) {
        if (jthink->type != TRIPI_JSON_OBJECT) {
            tripi_anthropic_set_error(out_err, 400, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                      "thinking must be a JSON object");
            goto fail;
        }
        const char *ttype = NULL;
        size_t ttlen = 0u;
        if (!anth_json_clean_str(tripi_json_get(jthink, "type"), &ttype, &ttlen)) {
            tripi_anthropic_set_error(out_err, 400, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                      "thinking.type must be a string");
            goto fail;
        }
        if (strcmp(ttype, "disabled") == 0) {
            out_req->prompt_req.enable_thinking          = false;
            out_req->prompt_req.enable_thinking_explicit = true;
        } else {
            tripi_anthropic_set_error(out_err, 400, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                      "signed/extended thinking mode ('%s') is not supported",
                                      ttype);
            goto fail;
        }
    } else {
        out_req->prompt_req.enable_thinking          = false;
        out_req->prompt_req.enable_thinking_explicit = true;
    }

    /* 7. metadata (optional) */
    const TriPiJson *jmeta = tripi_json_get(root, "metadata");
    if (jmeta && jmeta->type != TRIPI_JSON_NULL) {
        if (jmeta->type != TRIPI_JSON_OBJECT) {
            tripi_anthropic_set_error(out_err, 400, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                      "metadata must be a JSON object");
            goto fail;
        }
        const TriPiJson *juid = tripi_json_get(jmeta, "user_id");
        if (juid && juid->type != TRIPI_JSON_NULL) {
            const char *uid = NULL;
            size_t ulen = 0u;
            if (!anth_json_clean_str(juid, &uid, &ulen) || ulen >= sizeof(out_req->user_id)) {
                tripi_anthropic_set_error(out_err, 400, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                          "metadata.user_id must be a valid string (< 128 bytes)");
                goto fail;
            }
            memcpy(out_req->user_id, uid, ulen + 1u);
        }
    }

    /* 8. system */
    if (anth_parse_system(tripi_json_get(root, "system"), &out_req->_owned_system, out_err) != 0) {
        goto fail;
    }
    if (out_req->_owned_system && out_req->_owned_system[0]) {
        out_req->prompt_req.system_prompt     = out_req->_owned_system;
        out_req->prompt_req.system_prompt_len = strlen(out_req->_owned_system);
    }

    /* 9. tools & tool_choice */
    if (anth_translate_tools(tripi_json_get(root, "tools"), &out_req->_owned_jtools, out_err) != 0) {
        goto fail;
    }
    out_req->prompt_req.jtools = out_req->_owned_jtools;

    if (anth_translate_tool_choice(tripi_json_get(root, "tool_choice"),
                                   out_req->_owned_jtools, out_req, out_err) != 0) {
        goto fail;
    }

    /* 10. messages */
    if (anth_translate_messages(tripi_json_get(root, "messages"), out_req, out_err) != 0) {
        goto fail;
    }

    tripi_json_free(root);
    return 0;

fail:
    tripi_json_free(root);
    tripi_anthropic_request_free(out_req);
    return -1;
}

/* ============================================================================
 * Stop Reason Resolution & Non-Streaming / Count Response Formatting
 * ============================================================================ */

static bool anth_is_user_stop(const TriPiAnthropicRequest *req, const char *stop_s) {
    if (!req || !stop_s || !stop_s[0]) return false;
    for (int i = 0; i < req->n_user_stops; i++) {
        if (req->user_stops[i] && strcmp(req->user_stops[i], stop_s) == 0) return true;
    }
    return false;
}

void tripi_anthropic_resolve_stop_reason(const TriPiAnthropicRequest *req,
                                         const TriPiPromptCompletionResult *comp,
                                         const char **out_stop_reason,
                                         const char **out_stop_sequence) {
    const char *sr = "end_turn";
    const char *sq = NULL;

    if (comp) {
        if (strcmp(comp->finish_reason, "length") == 0 ||
            strcmp(comp->finish_reason, "max_tokens") == 0) {
            sr = "max_tokens";
        } else if (comp->parsed.n_tool_calls > 0 ||
                   strcmp(comp->finish_reason, "tool_calls") == 0 ||
                   strcmp(comp->finish_reason, "tool_use") == 0) {
            sr = "tool_use";
        } else if (comp->has_matched_stop && anth_is_user_stop(req, comp->matched_stop)) {
            sr = "stop_sequence";
            sq = comp->matched_stop;
        } else {
            sr = "end_turn";
        }
    }

    if (out_stop_reason)   *out_stop_reason   = sr;
    if (out_stop_sequence) *out_stop_sequence = sq;
}

static void anth_append_parsed_input_obj(TriPiJsonBuf *jb, const char *args_json) {
    if (args_json && args_json[0]) {
        TriPiJson *parsed = tripi_json_parse(args_json, strlen(args_json));
        if (parsed && parsed->type == TRIPI_JSON_OBJECT) {
            tripi_jb_json(jb, parsed);
            tripi_json_free(parsed);
            return;
        }
        tripi_json_free(parsed);
    }
    tripi_jb_puts(jb, "{}");
}

int tripi_anthropic_format_message_response(TriPiJsonBuf *jb,
                                            const char *msg_id,
                                            const char *model_id,
                                            uint64_t req_seq,
                                            const TriPiAnthropicRequest *req,
                                            const TriPiPromptCompletionResult *comp) {
    if (!jb || !comp) return -1;

    char fallback_id[TRIPI_ANTHROPIC_MAX_ID_LEN];
    const char *mid = (msg_id && msg_id[0]) ? msg_id : NULL;
    if (!mid) {
        tripi_anthropic_format_msg_id(req_seq, fallback_id);
        mid = fallback_id;
    }

    const char *eff_model = (model_id && model_id[0]) ? model_id
                          : (comp->model_id[0] ? comp->model_id : (req ? req->model : ""));

    const char *stop_reason = NULL;
    const char *stop_seq    = NULL;
    tripi_anthropic_resolve_stop_reason(req, comp, &stop_reason, &stop_seq);

    int32_t uncached_in = 0, cache_read = 0, out_toks = 0;
    tripi_anthropic_compute_usage(comp->prompt_tokens, comp->cached_tokens, comp->completion_tokens,
                                  &uncached_in, &cache_read, &out_toks);

    tripi_jb_puts(jb, "{\"id\":");
    tripi_jb_cstr(jb, mid);
    tripi_jb_puts(jb, ",\"type\":\"message\",\"role\":\"assistant\",\"content\":[");

    bool first_blk = true;
    if (comp->parsed.text && comp->parsed.text_len > 0u) {
        tripi_jb_puts(jb, "{\"type\":\"text\",\"text\":");
        tripi_jb_str(jb, comp->parsed.text, comp->parsed.text_len);
        tripi_jb_putc(jb, '}');
        first_blk = false;
    }
    for (int i = 0; i < comp->parsed.n_tool_calls; i++) {
        char tid[TRIPI_ANTHROPIC_MAX_ID_LEN];
        tripi_anthropic_format_tool_id(req_seq, i, tid);
        if (!first_blk) tripi_jb_putc(jb, ',');
        tripi_jb_puts(jb, "{\"type\":\"tool_use\",\"id\":");
        tripi_jb_cstr(jb, tid);
        tripi_jb_puts(jb, ",\"name\":");
        tripi_jb_cstr(jb, comp->parsed.tool_calls[i].name ? comp->parsed.tool_calls[i].name : "");
        tripi_jb_puts(jb, ",\"input\":");
        anth_append_parsed_input_obj(jb, comp->parsed.tool_calls[i].arguments);
        tripi_jb_putc(jb, '}');
        first_blk = false;
    }

    tripi_jb_puts(jb, "],\"model\":");
    tripi_jb_cstr(jb, eff_model);
    tripi_jb_puts(jb, ",\"stop_reason\":");
    tripi_jb_cstr(jb, stop_reason);
    tripi_jb_puts(jb, ",\"stop_sequence\":");
    if (stop_seq) tripi_jb_cstr(jb, stop_seq);
    else          tripi_jb_puts(jb, "null");
    tripi_jb_printf(jb,
                    ",\"usage\":{\"input_tokens\":%d,\"cache_read_input_tokens\":%d,\"output_tokens\":%d}}",
                    (int)uncached_in, (int)cache_read, (int)out_toks);
    return 0;
}

int tripi_anthropic_format_count_tokens_response(TriPiJsonBuf *jb, int32_t input_tokens) {
    if (!jb) return -1;
    int32_t nt = (input_tokens > 0) ? input_tokens : 0;
    tripi_jb_printf(jb, "{\"input_tokens\":%d}", (int)nt);
    return 0;
}

/* ============================================================================
 * Ordered Streaming SSE Emitter (TriPiAnthropicStream)
 * ============================================================================ */

static void anth_close_active_block(TriPiAnthropicStream *st, TriPiJsonBuf *out) {
    if (!st || !out || st->active_kind == TRIPI_ANTHROPIC_BLK_NONE) return;
    tripi_jb_printf(out,
                    "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":%d}\n\n",
                    st->active_index);
    st->active_kind        = TRIPI_ANTHROPIC_BLK_NONE;
    st->active_index       = -1;
    st->active_tool_id[0]  = '\0';
    st->active_tool_name[0] = '\0';
}

void tripi_anthropic_stream_init(TriPiAnthropicStream *st,
                                 const char *msg_id,
                                 const char *model_id,
                                 uint64_t req_seq,
                                 int32_t prompt_tokens,
                                 int32_t cached_tokens) {
    if (!st) return;
    memset(st, 0, sizeof(*st));
    st->req_seq      = req_seq;
    st->active_kind  = TRIPI_ANTHROPIC_BLK_NONE;
    st->active_index = -1;
    st->next_index   = 0;

    if (msg_id && msg_id[0]) {
        snprintf(st->msg_id, sizeof(st->msg_id), "%s", msg_id);
    } else {
        tripi_anthropic_format_msg_id(req_seq, st->msg_id);
    }
    if (model_id && model_id[0]) {
        snprintf(st->model_id, sizeof(st->model_id), "%s", model_id);
    }
    tripi_anthropic_compute_usage(prompt_tokens, cached_tokens, 0,
                                  &st->uncached_input_tokens,
                                  &st->cache_read_input_tokens,
                                  &st->output_tokens);
}

int tripi_anthropic_stream_start(TriPiAnthropicStream *st, TriPiJsonBuf *out) {
    if (!st || !out) return -1;
    if (st->started || st->finished || st->errored) return -1;
    st->started = true;

    tripi_jb_puts(out, "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":");
    tripi_jb_cstr(out, st->msg_id);
    tripi_jb_puts(out, ",\"type\":\"message\",\"role\":\"assistant\",\"content\":[],\"model\":");
    tripi_jb_cstr(out, st->model_id);
    tripi_jb_printf(out,
                    ",\"stop_reason\":null,\"stop_sequence\":null,"
                    "\"usage\":{\"input_tokens\":%d,\"cache_read_input_tokens\":%d,\"output_tokens\":0}}}\n\n",
                    (int)st->uncached_input_tokens,
                    (int)st->cache_read_input_tokens);
    return 0;
}

int tripi_anthropic_stream_text_delta(TriPiAnthropicStream *st,
                                      const char *text,
                                      size_t len,
                                      TriPiJsonBuf *out) {
    if (!st || !out || st->finished || st->errored) return -1;
    if (!text || len == 0u) return 0;
    if (!st->started) {
        if (tripi_anthropic_stream_start(st, out) != 0) return -1;
    }

    if (st->active_kind != TRIPI_ANTHROPIC_BLK_TEXT) {
        anth_close_active_block(st, out);
        st->active_kind  = TRIPI_ANTHROPIC_BLK_TEXT;
        st->active_index = st->next_index++;
        tripi_jb_printf(out,
                        "event: content_block_start\ndata: {\"type\":\"content_block_start\","
                        "\"index\":%d,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n",
                        st->active_index);
    }

    tripi_jb_printf(out,
                    "event: content_block_delta\ndata: {\"type\":\"content_block_delta\","
                    "\"index\":%d,\"delta\":{\"type\":\"text_delta\",\"text\":",
                    st->active_index);
    tripi_jb_str(out, text, len);
    tripi_jb_puts(out, "}}\n\n");
    return 0;
}

int tripi_anthropic_stream_tool_start(TriPiAnthropicStream *st,
                                      const char *tool_id_opt,
                                      const char *name,
                                      TriPiJsonBuf *out) {
    if (!st || !out || st->finished || st->errored) return -1;
    if (!st->started) {
        if (tripi_anthropic_stream_start(st, out) != 0) return -1;
    }

    anth_close_active_block(st, out);

    int t_idx = st->n_tool_calls++;
    if (tool_id_opt && tool_id_opt[0] && strncmp(tool_id_opt, "toolu_", 6u) == 0) {
        snprintf(st->active_tool_id, sizeof(st->active_tool_id), "%s", tool_id_opt);
    } else {
        tripi_anthropic_format_tool_id(st->req_seq, t_idx, st->active_tool_id);
    }
    snprintf(st->active_tool_name, sizeof(st->active_tool_name), "%s", name ? name : "");
    st->active_kind  = TRIPI_ANTHROPIC_BLK_TOOL_USE;
    st->active_index = st->next_index++;

    tripi_jb_printf(out,
                    "event: content_block_start\ndata: {\"type\":\"content_block_start\","
                    "\"index\":%d,\"content_block\":{\"type\":\"tool_use\",\"id\":",
                    st->active_index);
    tripi_jb_cstr(out, st->active_tool_id);
    tripi_jb_puts(out, ",\"name\":");
    tripi_jb_cstr(out, st->active_tool_name);
    tripi_jb_puts(out, ",\"input\":{}}}\n\n");
    return 0;
}

int tripi_anthropic_stream_tool_json_delta(TriPiAnthropicStream *st,
                                           const char *partial_json,
                                           size_t len,
                                           TriPiJsonBuf *out) {
    if (!st || !out || st->finished || st->errored) return -1;
    if (st->active_kind != TRIPI_ANTHROPIC_BLK_TOOL_USE) return -1;
    if (!partial_json || len == 0u) return 0;

    size_t chunk = st->tool_delta_chunk_bytes;
    if (chunk == 0u || len <= chunk) {
        tripi_jb_printf(out,
                        "event: content_block_delta\ndata: {\"type\":\"content_block_delta\","
                        "\"index\":%d,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":",
                        st->active_index);
        tripi_jb_str(out, partial_json, len);
        tripi_jb_puts(out, "}}\n\n");
        return 0;
    }

    size_t off = 0u;
    while (off < len) {
        size_t take = (len - off > chunk) ? chunk : (len - off);
        /* Avoid splitting multi-byte UTF-8 continuation bytes */
        while (off + take < len && ((unsigned char)partial_json[off + take] & 0xC0u) == 0x80u) {
            take++;
        }
        tripi_jb_printf(out,
                        "event: content_block_delta\ndata: {\"type\":\"content_block_delta\","
                        "\"index\":%d,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":",
                        st->active_index);
        tripi_jb_str(out, partial_json + off, take);
        tripi_jb_puts(out, "}}\n\n");
        off += take;
    }
    return 0;
}

int tripi_anthropic_stream_feed_delta(TriPiAnthropicStream *st,
                                      const TriPiPromptDelta *delta,
                                      TriPiJsonBuf *out) {
    if (!st || !delta || !out || st->finished || st->errored) return -1;

    switch (delta->kind) {
        case TRIPI_PROMPT_DELTA_TEXT:
            return tripi_anthropic_stream_text_delta(st, delta->data, delta->len, out);
        case TRIPI_PROMPT_DELTA_THINKING:
            /* Signed thinking blocks are not emitted in P7 pinned 2023-06-01 contract. */
            return 0;
        case TRIPI_PROMPT_DELTA_TOOL_HEAD:
            return tripi_anthropic_stream_tool_start(st, NULL, delta->name, out);
        case TRIPI_PROMPT_DELTA_TOOL_ARGS:
            return tripi_anthropic_stream_tool_json_delta(st, delta->data, delta->len, out);
        default:
            return 0;
    }
}

int tripi_anthropic_stream_finish(TriPiAnthropicStream *st,
                                  const char *stop_reason,
                                  const char *stop_sequence_opt,
                                  int32_t output_tokens,
                                  TriPiJsonBuf *out) {
    if (!st || !out || st->finished || st->errored) return -1;
    if (!st->started) {
        if (tripi_anthropic_stream_start(st, out) != 0) return -1;
    }

    anth_close_active_block(st, out);

    int32_t ot = (output_tokens > 0) ? output_tokens : 0;
    st->output_tokens = ot;
    const char *sr = (stop_reason && stop_reason[0]) ? stop_reason
                   : (st->n_tool_calls > 0 ? "tool_use" : "end_turn");

    tripi_jb_puts(out, "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":");
    tripi_jb_cstr(out, sr);
    tripi_jb_puts(out, ",\"stop_sequence\":");
    if (stop_sequence_opt && stop_sequence_opt[0]) tripi_jb_cstr(out, stop_sequence_opt);
    else                                           tripi_jb_puts(out, "null");
    tripi_jb_printf(out,
                    "},\"usage\":{\"input_tokens\":%d,\"cache_read_input_tokens\":%d,\"output_tokens\":%d}}\n\n",
                    (int)st->uncached_input_tokens,
                    (int)st->cache_read_input_tokens,
                    (int)ot);
    tripi_jb_puts(out, "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n");

    st->finished = true;
    return 0;
}

int tripi_anthropic_stream_error(TriPiAnthropicStream *st,
                                 TriPiAnthropicErrorType type,
                                 const char *message,
                                 TriPiJsonBuf *out) {
    if (!st || !out || st->finished || st->errored) return -1;
    tripi_jb_puts(out, "event: error\ndata: ");
    tripi_anthropic_format_error(out, type, message);
    tripi_jb_puts(out, "\n\n");
    st->errored  = true;
    st->finished = true;
    return 0;
}

/* ============================================================================
 * Streaming Non-Blocking SSE Pump over TriPiHttpConn
 * ============================================================================ */

typedef struct {
    TriPiAnthropicStream *st;
    TriPiJsonBuf         *tx;
} AnthPumpDeltaCtx;

static void anth_pump_delta_cb(const TriPiPromptDelta *delta, void *user) {
    AnthPumpDeltaCtx *dc = (AnthPumpDeltaCtx *)user;
    if (!dc || !dc->st || !dc->tx) return;
    (void)tripi_anthropic_stream_feed_delta(dc->st, delta, dc->tx);
}

static int anth_pump_sse(TriPiAnthropicContext *ctx,
                         TriPiHttpConn *conn,
                         TriPiPromptExecHandle *eh,
                         const TriPiAnthropicRequest *req,
                         const char *msg_id,
                         const char *model_id,
                         uint64_t req_seq,
                         int32_t prompt_tokens,
                         TriPiPromptCompletionResult *out_comp) {
    (void)tripi_http_conn_set_nonblock(conn, true);

    char hdr_buf[2048];
    size_t hdr_len = 0u;
    if (tripi_http_conn_begin_stream(conn, 200, "OK", "text/event-stream; charset=utf-8",
                                     NULL, hdr_buf, sizeof(hdr_buf), &hdr_len) != TRIPI_HTTP_SEND_OK) {
        tripi_prompt_exec_cancel(eh, "stream_header_error");
        (void)tripi_prompt_exec_wait_completion(eh, out_comp, NULL, 0u);
        return -1;
    }

    TriPiJsonBuf tx;
    tripi_jb_init(&tx, 4096u);
    if (!tx.buf) {
        tripi_prompt_exec_cancel(eh, "oom");
        (void)tripi_prompt_exec_wait_completion(eh, out_comp, NULL, 0u);
        return -1;
    }
    size_t tx_sent = 0u;
    tripi_jb_raw(&tx, hdr_buf, hdr_len);

    TriPiAnthropicStream st;
    tripi_anthropic_stream_init(&st, msg_id, model_id, req_seq, prompt_tokens, 0);
    st.tool_delta_chunk_bytes = ctx->backend.stream_tool_json_chunk_bytes;
    (void)tripi_anthropic_stream_start(&st, &tx);

    AnthPumpDeltaCtx dctx = { .st = &st, .tx = &tx };
    int wake_fd  = tripi_prompt_exec_wake_fd(eh);
    int stop_efd = conn->tp.stop_efd;

    bool stream_done = false;
    bool stream_err  = false;
    bool sent_final  = false;
    bool sock_err    = false;
    double write_stall_since = 0.0;
    double write_timeout_s = (conn->limits.write_timeout_ms > 0)
                           ? ((double)conn->limits.write_timeout_ms * 1e-3) : 15.0;

    while (!sock_err && !tripi_http_is_shutting_down(&conn->tp)) {
        while (tx.buf && tx_sent < tx.len) {
            size_t wrote = 0u;
            int wrc = tripi_http_conn_write_nonblock(conn, tx.buf + tx_sent, tx.len - tx_sent, &wrote);
            if (wrc > 0) {
                tx_sent += wrote;
                write_stall_since = 0.0;
            } else if (wrc == 0) {
                if (write_stall_since == 0.0) write_stall_since = tripi_mono_sec();
                else if (tripi_mono_sec() - write_stall_since >= write_timeout_s) {
                    conn->write_error  = true;
                    conn->close_reason = TRIPI_HTTP_CLOSE_WRITE_TIMEOUT;
                    sock_err = true;
                }
                break;
            } else {
                sock_err = true;
                break;
            }
        }
        if (sock_err) break;
        if (tx_sent >= tx.len) {
            tx.len  = 0u;
            tx_sent = 0u;
            write_stall_since = 0.0;
            if (sent_final) break;
        }

        if (tx.len == 0u && !stream_done) {
            int n_drained = tripi_prompt_exec_drain(eh, anth_pump_delta_cb, &dctx);
            if (n_drained > 0) {
                continue;
            } else if (n_drained < 0) {
                stream_done = true;
                char werr[256] = {0};
                int wrc = tripi_prompt_exec_wait_completion(eh, out_comp, werr, sizeof(werr));
                if (wrc != 0) {
                    (void)tripi_anthropic_stream_error(
                        &st, TRIPI_ANTHROPIC_ERR_API,
                        werr[0] ? werr : "inference generation failed", &tx);
                    stream_err = true;
                    sent_final = true;
                    continue;
                }
                if (out_comp->cancelled || tripi_prompt_exec_was_cancelled(eh)) {
                    conn->close_reason = TRIPI_HTTP_CLOSE_CANCELLED;
                    sock_err = true;
                    break;
                }
                /* Reconcile cached/uncached usage without double counting */
                tripi_anthropic_compute_usage(out_comp->prompt_tokens, out_comp->cached_tokens,
                                              out_comp->completion_tokens,
                                              &st.uncached_input_tokens,
                                              &st.cache_read_input_tokens,
                                              &st.output_tokens);
                const char *stop_reason = NULL;
                const char *stop_seq    = NULL;
                tripi_anthropic_resolve_stop_reason(req, out_comp, &stop_reason, &stop_seq);
                (void)tripi_anthropic_stream_finish(&st, stop_reason, stop_seq,
                                                    out_comp->completion_tokens, &tx);
                sent_final = true;
                continue;
            }
        }

        struct pollfd pfds[3];
        int nfds = 0;
        int sock_i = nfds;
        bool has_pending = (tx_sent < tx.len);
        pfds[nfds].fd      = conn->fd;
        pfds[nfds].events  = (has_pending ? POLLOUT : 0) | POLLRDHUP | POLLERR | POLLHUP;
        pfds[nfds].revents = 0;
        nfds++;

        int wake_i = -1;
        if (!has_pending && wake_fd >= 0) {
            wake_i = nfds;
            pfds[nfds].fd = wake_fd; pfds[nfds].events = POLLIN; pfds[nfds].revents = 0;
            nfds++;
        }
        int stop_i = -1;
        if (stop_efd >= 0) {
            stop_i = nfds;
            pfds[nfds].fd = stop_efd; pfds[nfds].events = POLLIN; pfds[nfds].revents = 0;
            nfds++;
        }

        int pr = poll(pfds, (nfds_t)nfds, (wake_fd >= 0) ? 100 : 5);
        if (pr < 0) {
            if (errno == EINTR) continue;
            conn->write_error  = true;
            conn->close_reason = TRIPI_HTTP_CLOSE_WRITE_ERROR;
            sock_err = true;
            break;
        }
        if (stop_i >= 0 && (pfds[stop_i].revents & POLLIN)) {
            conn->close_reason = TRIPI_HTTP_CLOSE_SHUTDOWN;
            break;
        }
        if (pfds[sock_i].revents & (POLLERR | POLLHUP | POLLRDHUP | POLLNVAL)) {
            conn->write_error = true;
            if (conn->close_reason == TRIPI_HTTP_CLOSE_NONE) {
                conn->close_reason = TRIPI_HTTP_CLOSE_CANCELLED;
            }
            sock_err = true;
            break;
        }
        if (wake_i >= 0 && (pfds[wake_i].revents & POLLIN)) {
            uint64_t tmp = 0;
            ssize_t rr = read(wake_fd, &tmp, sizeof(tmp));
            (void)rr;
        }
        if (tripi_prompt_exec_was_cancelled(eh) && tripi_prompt_exec_is_done(eh)) {
            conn->close_reason = TRIPI_HTTP_CLOSE_CANCELLED;
            sock_err = true;
            break;
        }
    }

    tripi_jb_free(&tx);

    if (sock_err || tripi_http_is_shutting_down(&conn->tp)) {
        if (tripi_http_is_shutting_down(&conn->tp) && conn->close_reason == TRIPI_HTTP_CLOSE_NONE) {
            conn->close_reason = TRIPI_HTTP_CLOSE_SHUTDOWN;
        }
        tripi_prompt_exec_cancel(eh, tripi_http_is_shutting_down(&conn->tp)
                                     ? "shutdown" : "client_disconnect");
        if (!stream_done) {
            (void)tripi_prompt_exec_wait_completion(eh, out_comp, NULL, 0u);
        }
        return -1;
    }
    return stream_err ? -1 : 0;
}

/* ============================================================================
 * Context Lifecycle, Unified Handler, Router Registration & Socket Dispatch
 * ============================================================================ */

void tripi_anthropic_ctx_init(TriPiAnthropicContext *ctx,
                              const TriPiHttpTransport *tp,
                              const TriPiHttpLimits *limits_opt,
                              const TriPiAnthropicBackend *backend,
                              void *backend_user) {
    if (!ctx) return;
    memset(ctx, 0, sizeof(*ctx));
    ctx->tp = tp;
    if (limits_opt) {
        ctx->limits = *limits_opt;
    } else {
        tripi_http_limits_default(&ctx->limits);
        if (tp && tp->max_body_bytes > 0u) ctx->limits.max_body_bytes = tp->max_body_bytes;
    }
    if (backend) ctx->backend = *backend;
    ctx->backend_user = backend_user;
}

void tripi_anthropic_ctx_destroy(TriPiAnthropicContext *ctx) {
    if (!ctx) return;
    memset(ctx, 0, sizeof(*ctx));
}

static uint64_t anth_next_seq(TriPiAnthropicContext *ctx) {
    if (ctx && ctx->backend.next_req_seq) {
        return ctx->backend.next_req_seq(ctx->backend_user);
    }
    return __atomic_add_fetch(&ctx->seq_counter, 1ULL, __ATOMIC_RELAXED);
}

int tripi_anthropic_handle_request(TriPiAnthropicContext *ctx,
                                   TriPiHttpConn *conn,
                                   const TriPiAnthropicHeaders *hdrs,
                                   const char *path,
                                   const char *body,
                                   size_t body_len) {
    if (!ctx || !conn || !path) return -1;

    bool is_count = (strcmp(path, "/v1/messages/count_tokens") == 0);
    bool is_msgs  = (strcmp(path, "/v1/messages") == 0);
    if (!is_count && !is_msgs) {
        (void)tripi_anthropic_send_error(conn, 404, TRIPI_ANTHROPIC_ERR_NOT_FOUND,
                                         "unknown Anthropic endpoint", 0);
        return 0;
    }

    /* 1. Pre-dispatch protocol header validation (anthropic-version, anthropic-beta, cred conflicts) */
    TriPiAnthropicError aerr;
    memset(&aerr, 0, sizeof(aerr));
    if (tripi_anthropic_validate_headers(hdrs, &aerr) != 0) {
        (void)tripi_anthropic_send_error(conn, aerr.http_status, aerr.type, aerr.message, 0);
        return 0;
    }

    /* 2. Pre-dispatch H2 Auth/Authz when configured */
    TriPiAuthPrincipal principal;
    memset(&principal, 0, sizeof(principal));
    if (ctx->backend.auth) {
        TriPiHttpAuthzDecision dec;
        memset(&dec, 0, sizeof(dec));
        if (tripi_auth_authorize_extracted(ctx->backend.auth, "POST", path, body_len,
                                           &hdrs->auth_ext, NULL, &principal, &dec) != 0) {
            int st = dec.status > 0 ? dec.status : 401;
            (void)tripi_anthropic_send_error(conn, st,
                                             tripi_anthropic_error_type_for_status(st),
                                             dec.message ? dec.message : "unauthorized",
                                             dec.retry_after_s);
            return 0;
        }
    }

    /* 3. Parse & validate JSON body (pre-dispatch before touching model/engine) */
    TriPiAnthropicRequest areq;
    memset(&areq, 0, sizeof(areq));
    if (tripi_anthropic_translate_request(body, body_len, is_count, NULL, &areq, &aerr) != 0) {
        (void)tripi_anthropic_send_error(conn, aerr.http_status, aerr.type, aerr.message, 0);
        return 0;
    }

    /* 4. Resolve model context & apply model defaults */
    if (!ctx->backend.resolve_model) {
        tripi_anthropic_request_free(&areq);
        (void)tripi_anthropic_send_error(conn, 500, TRIPI_ANTHROPIC_ERR_API,
                                         "Anthropic backend missing resolve_model", 0);
        return -1;
    }
    TriPiPromptModelCtx model_ctx;
    tripi_prompt_model_ctx_init(&model_ctx);
    TriPiGenParams default_gp;
    memset(&default_gp, 0, sizeof(default_gp));
    default_gp.max_new        = 1024;
    default_gp.temperature    = 1.0f;
    default_gp.top_k          = 0;
    default_gp.top_p          = 1.0f;
    default_gp.repeat_penalty = 1.0f;

    if (ctx->backend.resolve_model(ctx->backend_user, areq.model, &model_ctx, &default_gp, &aerr) != 0) {
        int st = aerr.http_status > 0 ? aerr.http_status : 404;
        TriPiAnthropicErrorType et = (aerr.type != TRIPI_ANTHROPIC_ERR_NONE)
                                   ? aerr.type : tripi_anthropic_error_type_for_status(st);
        tripi_anthropic_request_free(&areq);
        (void)tripi_anthropic_send_error(conn, st, et,
                                         aerr.message[0] ? aerr.message : "model not found", 0);
        return 0;
    }

    /* Merge resolved model defaults for any sampling fields omitted by the caller */
    TriPiGenParams eff_gp = default_gp;
    if (areq.has_max_tokens)  eff_gp.max_new     = areq.gp.max_new;
    if (areq.has_temperature) eff_gp.temperature = areq.gp.temperature;
    if (areq.has_top_p)       eff_gp.top_p       = areq.gp.top_p;
    if (areq.has_top_k)       eff_gp.top_k       = areq.gp.top_k;
    areq.gp                 = eff_gp;
    areq.prompt_req.max_new = eff_gp.max_new;

    /* Bind unified effective tenant & prefix cache onto P1 request (parity across OpenAI/Responses/Anthropic/Gemini/Hybrid) */
    char eff_tenant[TRIPI_AUTH_TENANT_MAX_LEN + 1u];
    eff_tenant[0] = '\0';
    if (ctx->backend.auth) {
        int thttp = 400;
        char terr[192] = {0};
        const char *ht = hdrs->auth_ext.has_tenant_hdr ? hdrs->auth_ext.tenant_hdr : NULL;
        size_t ht_len  = ht ? strlen(ht) : 0u;
        bool ht_trunc  = hdrs->auth_ext.tenant_hdr_invalid;
        const char *lb = hdrs->auth_ext.bearer_sha256_hex[0] ? hdrs->auth_ext.bearer_sha256_hex : NULL;
        if (tripi_auth_resolve_tenant_parts(ctx->backend.auth, &principal,
                                            ht, ht_len, ht_trunc,
                                            NULL, 0u, lb,
                                            eff_tenant, sizeof(eff_tenant),
                                            &thttp, terr, sizeof(terr)) != 0) {
            if (ctx->backend.release_model) ctx->backend.release_model(ctx->backend_user, &model_ctx);
            tripi_anthropic_request_free(&areq);
            int st = (thttp >= 400 && thttp <= 599) ? thttp : 400;
            (void)tripi_anthropic_send_error(conn, st, tripi_anthropic_error_type_for_status(st),
                                             terr[0] ? terr : "invalid tenant identity", 0);
            return 0;
        }
    } else if (hdrs->auth_ext.has_tenant_hdr && !hdrs->auth_ext.tenant_hdr_invalid &&
               hdrs->auth_ext.tenant_hdr[0]) {
        snprintf(eff_tenant, sizeof(eff_tenant), "%s", hdrs->auth_ext.tenant_hdr);
    } else if (principal.tenant_id[0]) {
        snprintf(eff_tenant, sizeof(eff_tenant), "%s", principal.tenant_id);
    }
    if (eff_tenant[0]) {
        areq.prompt_req.tenant_id = eff_tenant;
        (void)tripi_req_opts_set_tenant_id(&areq.req_opts, eff_tenant);
    }
    if (hdrs->has_request_id) {
        (void)tripi_req_opts_set_request_id(&areq.req_opts, hdrs->request_id);
    }
    if (ctx->backend.prefix_cache) {
        areq.prompt_req.prefix_cache = ctx->backend.prefix_cache;
    }

    /* 5A. POST /v1/messages/count_tokens -> P1 tripi_prompt_count_only (enforces RPM/concurrency quota, 0 TPM) */
    if (is_count) {
        TriPiAuthQuotaLease count_lease;
        tripi_auth_quota_lease_init(&count_lease);
        bool count_quota_acquired = false;
        if (ctx->backend.auth) {
            TriPiAuthQuotaResult qres;
            memset(&qres, 0, sizeof(qres));
            if (tripi_auth_quota_acquire_for_route(ctx->backend.auth,
                                                   TRIPI_AUTH_ROUTE_INFERENCE,
                                                   &principal,
                                                   0ULL,
                                                   &count_lease,
                                                   &qres) != TRIPI_AUTH_QUOTA_OK) {
                int qst = (qres.http_status > 0) ? qres.http_status : 429;
                TriPiAnthropicErrorType qet = (qst == 429)
                                            ? TRIPI_ANTHROPIC_ERR_RATE_LIMIT
                                            : tripi_anthropic_error_type_for_status(qst);
                if (ctx->backend.release_model) ctx->backend.release_model(ctx->backend_user, &model_ctx);
                tripi_anthropic_request_free(&areq);
                (void)tripi_anthropic_send_error(conn, qst, qet,
                                                 qres.message[0] ? qres.message : "rate limit exceeded",
                                                 qres.retry_after_s);
                return 0;
            }
            count_quota_acquired = true;
        }
        TriPiPromptCountResult cres;
        char perr[256] = {0};
        int crc = tripi_prompt_count_only(&model_ctx, &areq.prompt_req,
                                          TRIPI_COUNT_DYNAMIC_STATIC_ONLY,
                                          &cres, perr, sizeof(perr));
        if (count_quota_acquired) (void)tripi_auth_quota_release(&count_lease);
        if (ctx->backend.release_model) ctx->backend.release_model(ctx->backend_user, &model_ctx);
        tripi_anthropic_request_free(&areq);

        if (crc != 0) {
            (void)tripi_anthropic_send_error(conn, 400, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                             perr[0] ? perr : "failed to count tokens", 0);
            return 0;
        }
        if (ctx->backend.on_count_only) {
            ctx->backend.on_count_only(ctx->backend_user, &cres);
        }
        TriPiJsonBuf jb;
        tripi_jb_init(&jb, 64u);
        if (!jb.buf) {
            (void)tripi_anthropic_send_error(conn, 500, TRIPI_ANTHROPIC_ERR_API, "out of memory", 0);
            return -1;
        }
        (void)tripi_anthropic_format_count_tokens_response(&jb, cres.prompt_tokens);
        int s_rc = tripi_http_conn_send_json(conn, 200, "OK", jb.buf, jb.len);
        tripi_jb_free(&jb);
        return (s_rc == TRIPI_HTTP_SEND_OK) ? 0 : -1;
    }

    /* 5B. POST /v1/messages -> P1 tripi_prompt_prepare + H2 quota lease + protocol-neutral execution */
    if (!ctx->backend.exec_ops) {
        if (ctx->backend.release_model) ctx->backend.release_model(ctx->backend_user, &model_ctx);
        tripi_anthropic_request_free(&areq);
        (void)tripi_anthropic_send_error(conn, 500, TRIPI_ANTHROPIC_ERR_API,
                                         "Anthropic backend missing exec_ops", 0);
        return -1;
    }

    TriPiPromptPrepared prep;
    char perr[256] = {0};
    if (tripi_prompt_prepare(&model_ctx, &areq.prompt_req, &prep, perr, sizeof(perr)) != 0) {
        if (ctx->backend.release_model) ctx->backend.release_model(ctx->backend_user, &model_ctx);
        tripi_anthropic_request_free(&areq);
        (void)tripi_anthropic_send_error(conn, 400, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                         perr[0] ? perr : "prompt preparation failed", 0);
        return 0;
    }

    /* Acquire shared H2 per-tenant quota lease before execution (generation paths only) */
    TriPiAuthQuotaLease quota_lease;
    tripi_auth_quota_lease_init(&quota_lease);
    bool quota_acquired = false;
    if (ctx->backend.auth) {
        int32_t res_max = eff_gp.max_new;
        if (prep.clamped_max_new > 0 && (res_max <= 0 || prep.clamped_max_new < res_max)) {
            res_max = prep.clamped_max_new;
        }
        uint64_t pt_u  = (prep.n_prompt > 0) ? (uint64_t)prep.n_prompt : 0ULL;
        uint64_t max_u = (res_max > 0) ? (uint64_t)res_max : 0ULL;
        uint64_t reserve_toks = (pt_u <= UINT64_MAX - max_u) ? (pt_u + max_u) : UINT64_MAX;
        TriPiAuthQuotaResult qres;
        memset(&qres, 0, sizeof(qres));
        if (tripi_auth_quota_acquire_for_route(ctx->backend.auth,
                                               TRIPI_AUTH_ROUTE_INFERENCE,
                                               &principal,
                                               reserve_toks,
                                               &quota_lease,
                                               &qres) != TRIPI_AUTH_QUOTA_OK) {
            int qst = (qres.http_status > 0) ? qres.http_status : 429;
            TriPiAnthropicErrorType qet = (qst == 429)
                                        ? TRIPI_ANTHROPIC_ERR_RATE_LIMIT
                                        : tripi_anthropic_error_type_for_status(qst);
            tripi_prompt_prepared_free(&prep);
            if (ctx->backend.release_model) ctx->backend.release_model(ctx->backend_user, &model_ctx);
            tripi_anthropic_request_free(&areq);
            (void)tripi_anthropic_send_error(conn, qst, qet,
                                             qres.message[0] ? qres.message : "rate limit exceeded",
                                             qres.retry_after_s);
            return 0;
        }
        quota_acquired = true;
    }

    (void)tripi_prompt_apply_to_req_opts(&prep, &areq.req_opts);

    uint64_t req_seq = anth_next_seq(ctx);
    char msg_id[TRIPI_ANTHROPIC_MAX_ID_LEN];
    tripi_anthropic_format_msg_id(req_seq, msg_id);

    TriPiPromptExecHandle *eh = NULL;
    char serr[256] = {0};
    if (tripi_prompt_exec_submit(ctx->backend.exec_ops, ctx->backend.exec_ops_user,
                                 &model_ctx, &prep, &areq.gp, &areq.req_opts,
                                 areq.stream, req_seq, &eh, serr, sizeof(serr)) != 0) {
        if (quota_acquired) {
            (void)tripi_auth_quota_reconcile(&quota_lease, 0ULL, 0ULL);
            (void)tripi_auth_quota_release(&quota_lease);
        }
        tripi_prompt_prepared_free(&prep);
        if (ctx->backend.release_model) ctx->backend.release_model(ctx->backend_user, &model_ctx);
        tripi_anthropic_request_free(&areq);
        (void)tripi_anthropic_send_error(conn, 503, TRIPI_ANTHROPIC_ERR_OVERLOADED,
                                         serr[0] ? serr : "execution submission failed", 1);
        return 0;
    }

    int32_t prompt_toks = prep.n_prompt;
    const char *eff_model = model_ctx.model_id[0] ? model_ctx.model_id : areq.model;
    tripi_prompt_prepared_free(&prep);

    TriPiPromptCompletionResult comp;
    memset(&comp, 0, sizeof(comp));
    int rc = 0;

    if (areq.stream) {
        rc = anth_pump_sse(ctx, conn, eh, &areq, msg_id, eff_model, req_seq, prompt_toks, &comp);
        if (ctx->backend.on_complete) {
            ctx->backend.on_complete(ctx->backend_user, rc == 0, comp.cancelled, &comp);
        }
    } else {
        char werr[256] = {0};
        int wrc = tripi_prompt_exec_wait_completion(eh, &comp, werr, sizeof(werr));
        if (wrc != 0) {
            if (ctx->backend.on_complete) {
                ctx->backend.on_complete(ctx->backend_user, false, comp.cancelled, &comp);
            }
            (void)tripi_anthropic_send_error(conn, 500, TRIPI_ANTHROPIC_ERR_API,
                                             werr[0] ? werr : "inference generation failed", 0);
            rc = -1;
        } else {
            TriPiJsonBuf jb;
            tripi_jb_init(&jb, 512u);
            if (!jb.buf) {
                (void)tripi_anthropic_send_error(conn, 500, TRIPI_ANTHROPIC_ERR_API, "out of memory", 0);
                rc = -1;
            } else {
                (void)tripi_anthropic_format_message_response(&jb, msg_id, eff_model, req_seq,
                                                              &areq, &comp);
                int s_rc = tripi_http_conn_send_json(conn, 200, "OK", jb.buf, jb.len);
                tripi_jb_free(&jb);
                rc = (s_rc == TRIPI_HTTP_SEND_OK) ? 0 : -1;
                if (ctx->backend.on_complete) {
                    ctx->backend.on_complete(ctx->backend_user, rc == 0, comp.cancelled, &comp);
                }
            }
        }
    }

    if (quota_acquired) {
        uint64_t act_in  = (comp.prompt_tokens > 0) ? (uint64_t)comp.prompt_tokens : 0ULL;
        uint64_t act_out = (comp.completion_tokens > 0) ? (uint64_t)comp.completion_tokens : 0ULL;
        (void)tripi_auth_quota_reconcile(&quota_lease, act_in, act_out);
        (void)tripi_auth_quota_release(&quota_lease);
    }

    tripi_prompt_completion_free(&comp);
    tripi_prompt_exec_release(eh);
    if (ctx->backend.release_model) ctx->backend.release_model(ctx->backend_user, &model_ctx);
    tripi_anthropic_request_free(&areq);
    return rc;
}

static void route_anthropic_common(TriPiHttpConn *conn, const TriPiHttpReq *req, void *user) {
    TriPiAnthropicContext *ctx = (TriPiAnthropicContext *)user;
    if (!ctx || !conn || !req) return;

    TriPiAnthropicHeaders hdrs;
    memset(&hdrs, 0, sizeof(hdrs));
    TriPiAnthropicError herr;
    memset(&herr, 0, sizeof(herr));

    int hrc = 0;
    if (ctx->backend.header_hook) {
        hrc = ctx->backend.header_hook(req, &hdrs, ctx->backend.header_hook_user);
        if (hrc != 0) {
            (void)tripi_anthropic_send_error(conn, 400, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                             "invalid Anthropic request headers", 0);
            return;
        }
    } else {
        hrc = tripi_anthropic_headers_from_http_req(req, NULL, NULL, &hdrs, &herr);
        if (hrc != 0) {
            (void)tripi_anthropic_send_error(conn, herr.http_status, herr.type, herr.message, 0);
            return;
        }
    }

    (void)tripi_anthropic_handle_request(ctx, conn, &hdrs, req->path, req->body, req->body_len);
}

int tripi_anthropic_register_routes(TriPiHttpRouter *router, TriPiAnthropicContext *ctx) {
    if (!router || !ctx) return -1;
    if (tripi_http_router_add_conn(router, "POST", "/v1/messages", false,
                                   TRIPI_HTTP_ROUTE_INFERENCE,
                                   route_anthropic_common, ctx) != 0) {
        return -1;
    }
    if (tripi_http_router_add_conn(router, "POST", "/v1/messages/count_tokens", false,
                                   TRIPI_HTTP_ROUTE_INFERENCE,
                                   route_anthropic_common, ctx) != 0) {
        return -1;
    }
    return 0;
}

/* ============================================================================
 * Full-Wire HTTP/1.1 Socket Dispatcher (Preserves All Protocol Headers)
 * ============================================================================ */

static int anth_read_exact_socket(int fd, uint8_t *buf, size_t need, int timeout_ms) {
    size_t got = 0u;
    double deadline = tripi_mono_sec() + (double)(timeout_ms > 0 ? timeout_ms : 15000) * 1e-3;
    while (got < need) {
        double rem = deadline - tripi_mono_sec();
        if (rem <= 0.0) return -2;
        struct pollfd pfd = { .fd = fd, .events = POLLIN, .revents = 0 };
        int ms = (int)(rem * 1000.0);
        if (ms < 1) ms = 1;
        int pr = poll(&pfd, 1u, ms);
        if (pr < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (pr == 0) return -2;
        ssize_t n = recv(fd, buf + got, need - got, 0);
        if (n > 0) {
            got += (size_t)n;
        } else if (n == 0) {
            return -1;
        } else if (errno != EINTR && errno != EAGAIN && errno != EWOULDBLOCK) {
            return -1;
        }
    }
    return 0;
}

int tripi_anthropic_dispatch_fd(TriPiAnthropicContext *ctx, int fd) {
    if (!ctx || fd < 0) return -1;

    TriPiHttpTransport tp;
    if (ctx->tp) {
        tp = *ctx->tp;
    } else {
        memset(&tp, 0, sizeof(tp));
        tp.stop_efd       = -1;
        tp.max_body_bytes = TRIPI_HTTP_DEFAULT_MAX_BODY_BYTES;
    }

    TriPiHttpConn conn;
    if (tripi_http_conn_init(&conn, &tp, &ctx->limits, fd) != 0) return -1;

    size_t max_hdr  = conn.limits.max_header_bytes;
    size_t max_body = conn.limits.max_body_bytes;
    uint8_t *raw = (uint8_t *)malloc(max_hdr + 1u);
    if (!raw) {
        tripi_http_conn_destroy(&conn);
        return -1;
    }

    size_t raw_len = 0u;
    ssize_t hdr_end = -1;
    double deadline = tripi_mono_sec() + (double)conn.limits.header_timeout_ms * 1e-3;
    int rc = -1;

    while (hdr_end < 0) {
        if (raw_len >= max_hdr) {
            (void)tripi_anthropic_send_error(&conn, 431, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                             "HTTP headers exceed limit", 0);
            goto cleanup;
        }
        double rem = deadline - tripi_mono_sec();
        if (rem <= 0.0) {
            (void)tripi_anthropic_send_error(&conn, 408, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                             "header read timeout", 0);
            goto cleanup;
        }
        struct pollfd pfd = { .fd = fd, .events = POLLIN, .revents = 0 };
        int ms = (int)(rem * 1000.0);
        if (ms < 1) ms = 1;
        int pr = poll(&pfd, 1u, ms);
        if (pr < 0) {
            if (errno == EINTR) continue;
            goto cleanup;
        }
        if (pr == 0) continue;
        ssize_t n = recv(fd, raw + raw_len, max_hdr - raw_len, 0);
        if (n <= 0) {
            if (n < 0 && (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)) continue;
            goto cleanup;
        }
        raw_len += (size_t)n;
        for (size_t i = 0; i + 3u < raw_len; i++) {
            if (raw[i] == '\r' && raw[i + 1u] == '\n' &&
                raw[i + 2u] == '\r' && raw[i + 3u] == '\n') {
                hdr_end = (ssize_t)(i + 4u);
                break;
            }
        }
    }

    /* Validate framing via H1 TriPiHttpParser so HTTP/1.1 rules stay identical */
    TriPiHttpParser parser;
    tripi_http_parser_init(&parser, max_hdr);
    size_t consumed = 0u;
    TriPiHttpParseResult pres = tripi_http_parser_feed(&parser, raw, (size_t)hdr_end, &consumed);
    if (pres != TRIPI_HTTP_PARSE_HEADERS_OK) {
        int st = parser.err_status > 0 ? parser.err_status : 400;
        (void)tripi_anthropic_send_error(&conn, st,
                                         tripi_anthropic_error_type_for_status(st),
                                         parser.err_msg[0] ? parser.err_msg : "malformed HTTP request", 0);
        tripi_http_parser_free(&parser);
        rc = 0;
        goto cleanup;
    }

    char method[16];
    char path[512];
    snprintf(method, sizeof(method), "%s", parser.req.method);
    snprintf(path, sizeof(path), "%s", parser.req.path);
    size_t content_length = parser.req.content_length;
    bool chunked          = parser.req.transfer_encoding_chunked;
    if (parser.req.request_id[0]) {
        snprintf(conn.req.request_id, sizeof(conn.req.request_id), "%s", parser.req.request_id);
        conn.req.request_id_from_client = parser.req.request_id_from_client;
    }
    tripi_http_parser_free(&parser);

    if (strcmp(method, "POST") != 0) {
        (void)tripi_anthropic_send_error(&conn, 405, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                         "only POST is allowed on Anthropic endpoints", 0);
        rc = 0;
        goto cleanup;
    }
    if (chunked) {
        (void)tripi_anthropic_send_error(&conn, 400, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                         "chunked transfer encoding requires Content-Length on direct dispatch", 0);
        rc = 0;
        goto cleanup;
    }

    /* Parse raw protocol headers (including anthropic-version, anthropic-beta, x-api-key, Authorization) */
    TriPiAnthropicHeaders hdrs;
    TriPiAnthropicError herr;
    memset(&hdrs, 0, sizeof(hdrs));
    memset(&herr, 0, sizeof(herr));
    if (tripi_anthropic_parse_header_block((const char *)raw, (size_t)hdr_end, &hdrs, &herr) != 0) {
        (void)tripi_anthropic_send_error(&conn, herr.http_status, herr.type, herr.message, 0);
        rc = 0;
        goto cleanup;
    }

    /* Pre-body header & auth checks BEFORE allocating/reading request body */
    if (tripi_anthropic_validate_headers(&hdrs, &herr) != 0) {
        (void)tripi_anthropic_send_error(&conn, herr.http_status, herr.type, herr.message, 0);
        rc = 0;
        goto cleanup;
    }
    if (ctx->backend.auth) {
        TriPiAuthPrincipal p;
        TriPiHttpAuthzDecision dec;
        memset(&p, 0, sizeof(p));
        memset(&dec, 0, sizeof(dec));
        if (tripi_auth_authorize_extracted(ctx->backend.auth, "POST", path, content_length,
                                           &hdrs.auth_ext, NULL, &p, &dec) != 0) {
            int st = dec.status > 0 ? dec.status : 401;
            (void)tripi_anthropic_send_error(&conn, st,
                                             tripi_anthropic_error_type_for_status(st),
                                             dec.message ? dec.message : "unauthorized",
                                             dec.retry_after_s);
            rc = 0;
            goto cleanup;
        }
    }

    if (content_length > max_body) {
        (void)tripi_anthropic_send_error(&conn, 413, TRIPI_ANTHROPIC_ERR_REQUEST_TOO_LARGE,
                                         "request body exceeds server limit", 0);
        rc = 0;
        goto cleanup;
    }

    char *body = (char *)malloc(content_length + 1u);
    if (!body) {
        (void)tripi_anthropic_send_error(&conn, 500, TRIPI_ANTHROPIC_ERR_API, "out of memory", 0);
        goto cleanup;
    }
    size_t already = raw_len - (size_t)hdr_end;
    if (already > content_length) already = content_length;
    if (already > 0u) memcpy(body, raw + hdr_end, already);
    if (already < content_length) {
        int br = anth_read_exact_socket(fd, (uint8_t *)(body + already),
                                        content_length - already,
                                        conn.limits.body_timeout_ms);
        if (br != 0) {
            free(body);
            (void)tripi_anthropic_send_error(&conn, br == -2 ? 408 : 400,
                                             TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                             br == -2 ? "body read timeout" : "incomplete request body", 0);
            goto cleanup;
        }
    }
    body[content_length] = '\0';

    /* Wipe raw header bytes containing any plaintext API key before handling */
    anth_secure_zero(raw, raw_len);

    rc = tripi_anthropic_handle_request(ctx, &conn, &hdrs, path, body, content_length);
    free(body);

cleanup:
    anth_secure_zero(raw, raw_len);
    free(raw);
    tripi_http_conn_destroy(&conn);
    return rc;
}
