/*
 * tripi_gemini.c - Pure-C Pinned Gemini v1beta REST Adapter over P1 Shared
 *                  Prompt Preparation (P8).
 *
 * Server-only module: zero libtripi_engine.map additions, zero abort()/exit().
 */
#define _GNU_SOURCE

#include "tripi_gemini.h"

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

static void gem_secure_zero(void *p, size_t n) {
    if (!p || n == 0u) return;
    volatile unsigned char *vp = (volatile unsigned char *)p;
    for (size_t i = 0; i < n; i++) vp[i] = 0u;
}

static bool gem_strncaseeq(const char *a, const char *b, size_t n) {
    for (size_t i = 0; i < n; i++) {
        if (tolower((unsigned char)a[i]) != tolower((unsigned char)b[i])) return false;
    }
    return true;
}

static bool gem_strcaseeq_len(const char *a, size_t alen, const char *lit) {
    size_t llen = strlen(lit);
    return (alen == llen) && gem_strncaseeq(a, lit, llen);
}

static void gem_trim_ows(const char *s, size_t len, const char **out_s, size_t *out_len) {
    size_t a = 0u;
    while (a < len && (s[a] == ' ' || s[a] == '\t')) a++;
    size_t b = len;
    while (b > a && (s[b - 1u] == ' ' || s[b - 1u] == '\t')) b--;
    *out_s   = s + a;
    *out_len = b - a;
}

static char *gem_dup_n(const char *s, size_t n) {
    char *out = (char *)malloc(n + 1u);
    if (!out) return NULL;
    if (n > 0u && s) memcpy(out, s, n);
    out[n] = '\0';
    return out;
}

static const char *gem_http_status_text(int status) {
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
        default:  return "Error";
    }
}

static bool gem_json_clean_str(const TriPiJson *j, const char **out_s, size_t *out_len) {
    if (!j || j->type != TRIPI_JSON_STRING || !j->v.str.s) return false;
    if (tripi_json_str_has_nul(j)) return false;
    if (out_s) *out_s = j->v.str.s;
    if (out_len) *out_len = j->v.str.len;
    return true;
}

static bool gem_has_duplicate_keys(const TriPiJson *obj) {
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

static bool gem_is_secret_query_key(const char *k, size_t klen) {
    return gem_strcaseeq_len(k, klen, "key") ||
           gem_strcaseeq_len(k, klen, "api_key") ||
           gem_strcaseeq_len(k, klen, "apikey") ||
           gem_strcaseeq_len(k, klen, "access_token") ||
           gem_strcaseeq_len(k, klen, "token") ||
           gem_strcaseeq_len(k, klen, "x-goog-api-key") ||
           gem_strcaseeq_len(k, klen, "x_goog_api_key") ||
           gem_strcaseeq_len(k, klen, "auth") ||
           gem_strcaseeq_len(k, klen, "authorization");
}

static bool gem_is_supported_image_mime(const char *mime) {
    if (!mime) return false;
    return (strcmp(mime, "image/png") == 0 ||
            strcmp(mime, "image/jpeg") == 0 ||
            strcmp(mime, "image/gif") == 0 ||
            strcmp(mime, "image/bmp") == 0);
}

static bool gem_validate_base64(const char *s, size_t len, size_t max_decoded_bytes) {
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
        if (pad_chars > 0u) return false;
        bool ok = ((c >= 'A' && c <= 'Z') ||
                   (c >= 'a' && c <= 'z') ||
                   (c >= '0' && c <= '9') ||
                   c == '+' || c == '/' || c == '-' || c == '_');
        if (!ok) return false;
        data_chars++;
    }
    if (data_chars == 0u) return false;
    if (((data_chars + pad_chars) % 4u) == 1u) return false;
    size_t est = (data_chars * 3u) / 4u;
    return (est > 0u && est <= max_decoded_bytes);
}

/* Recursively serialize a Gemini Schema object into JSON Schema, normalizing
 * Gemini OpenAPI uppercase type names (OBJECT/STRING/INTEGER/NUMBER/BOOLEAN/ARRAY/NULL)
 * into lowercase JSON Schema types. Depth-bounded to prevent stack overflow. */
static void gem_emit_normalized_schema(TriPiJsonBuf *jb, const TriPiJson *node, int depth) {
    if (!node || depth > 32) {
        tripi_jb_puts(jb, "null");
        return;
    }
    if (node->type == TRIPI_JSON_OBJECT) {
        tripi_jb_putc(jb, '{');
        for (size_t i = 0; i < node->v.obj.len; i++) {
            if (i > 0u) tripi_jb_putc(jb, ',');
            const char *k = node->v.obj.keys[i] ? node->v.obj.keys[i] : "";
            const TriPiJson *v = node->v.obj.vals[i];
            tripi_jb_cstr(jb, k);
            tripi_jb_putc(jb, ':');
            if (strcmp(k, "type") == 0 && v && v->type == TRIPI_JSON_STRING && v->v.str.s) {
                const char *ts = v->v.str.s;
                if (strcmp(ts, "OBJECT") == 0)       tripi_jb_puts(jb, "\"object\"");
                else if (strcmp(ts, "STRING") == 0)  tripi_jb_puts(jb, "\"string\"");
                else if (strcmp(ts, "INTEGER") == 0) tripi_jb_puts(jb, "\"integer\"");
                else if (strcmp(ts, "NUMBER") == 0)  tripi_jb_puts(jb, "\"number\"");
                else if (strcmp(ts, "BOOLEAN") == 0) tripi_jb_puts(jb, "\"boolean\"");
                else if (strcmp(ts, "ARRAY") == 0)   tripi_jb_puts(jb, "\"array\"");
                else if (strcmp(ts, "NULL") == 0)    tripi_jb_puts(jb, "\"null\"");
                else                                 tripi_jb_json(jb, v);
            } else {
                gem_emit_normalized_schema(jb, v, depth + 1);
            }
        }
        tripi_jb_putc(jb, '}');
    } else if (node->type == TRIPI_JSON_ARRAY) {
        tripi_jb_putc(jb, '[');
        for (size_t i = 0; i < node->v.arr.len; i++) {
            if (i > 0u) tripi_jb_putc(jb, ',');
            gem_emit_normalized_schema(jb, node->v.arr.items[i], depth + 1);
        }
        tripi_jb_putc(jb, ']');
    } else {
        tripi_jb_json(jb, node);
    }
}

/* ============================================================================
 * Error Helpers, Path/Query Security, Redaction & Usage Accounting
 * ============================================================================ */

const char *tripi_gemini_status_str(TriPiGeminiStatus st) {
    switch (st) {
        case TRIPI_GEMINI_STATUS_INVALID_ARGUMENT:   return "INVALID_ARGUMENT";
        case TRIPI_GEMINI_STATUS_UNAUTHENTICATED:    return "UNAUTHENTICATED";
        case TRIPI_GEMINI_STATUS_PERMISSION_DENIED:  return "PERMISSION_DENIED";
        case TRIPI_GEMINI_STATUS_NOT_FOUND:          return "NOT_FOUND";
        case TRIPI_GEMINI_STATUS_RESOURCE_EXHAUSTED: return "RESOURCE_EXHAUSTED";
        case TRIPI_GEMINI_STATUS_DEADLINE_EXCEEDED:  return "DEADLINE_EXCEEDED";
        case TRIPI_GEMINI_STATUS_UNAVAILABLE:        return "UNAVAILABLE";
        case TRIPI_GEMINI_STATUS_INTERNAL:
        default:                                     return "INTERNAL";
    }
}

TriPiGeminiStatus tripi_gemini_status_for_http(int http_status) {
    switch (http_status) {
        case 400:
        case 413:
        case 431: return TRIPI_GEMINI_STATUS_INVALID_ARGUMENT;
        case 401: return TRIPI_GEMINI_STATUS_UNAUTHENTICATED;
        case 403: return TRIPI_GEMINI_STATUS_PERMISSION_DENIED;
        case 404: return TRIPI_GEMINI_STATUS_NOT_FOUND;
        case 408: return TRIPI_GEMINI_STATUS_DEADLINE_EXCEEDED;
        case 429: return TRIPI_GEMINI_STATUS_RESOURCE_EXHAUSTED;
        case 503: return TRIPI_GEMINI_STATUS_UNAVAILABLE;
        default:  return (http_status >= 400 && http_status < 500)
                       ? TRIPI_GEMINI_STATUS_INVALID_ARGUMENT
                       : TRIPI_GEMINI_STATUS_INTERNAL;
    }
}

void tripi_gemini_set_error(TriPiGeminiError *err,
                            int http_status,
                            TriPiGeminiStatus st,
                            const char *fmt, ...) {
    if (!err) return;
    err->http_status = http_status;
    err->status      = st;
    if (!fmt) {
        err->message[0] = '\0';
        return;
    }
    va_list ap;
    va_start(ap, fmt);
    (void)vsnprintf(err->message, sizeof(err->message), fmt, ap);
    va_end(ap);
}

void tripi_gemini_format_error(TriPiJsonBuf *jb,
                               int code,
                               TriPiGeminiStatus status,
                               const char *message) {
    if (!jb) return;
    tripi_jb_printf(jb, "{\"error\":{\"code\":%d,\"message\":", code);
    tripi_jb_cstr(jb, (message && message[0]) ? message : "request failed");
    tripi_jb_puts(jb, ",\"status\":");
    tripi_jb_cstr(jb, tripi_gemini_status_str(status));
    tripi_jb_puts(jb, "}}");
}

int tripi_gemini_send_error(TriPiHttpConn *conn,
                            int http_status,
                            TriPiGeminiStatus status,
                            const char *message,
                            int retry_after_s) {
    if (!conn) return TRIPI_HTTP_SEND_ERR_INVALID;
    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 256u);
    if (!jb.buf) return TRIPI_HTTP_SEND_ERR_INVALID;
    tripi_gemini_format_error(&jb, http_status, status, message);
    char extra[64];
    extra[0] = '\0';
    if (retry_after_s > 0) {
        snprintf(extra, sizeof(extra), "Retry-After: %d\r\n", retry_after_s);
    }
    int rc = tripi_http_conn_send_json_ex(conn, http_status, gem_http_status_text(http_status),
                                          extra[0] ? extra : NULL, jb.buf, jb.len);
    tripi_jb_free(&jb);
    return rc;
}

int tripi_gemini_parse_path(const char *path,
                            TriPiGeminiRoute *out_route,
                            TriPiGeminiError *out_err) {
    if (out_err) memset(out_err, 0, sizeof(*out_err));
    if (out_route) memset(out_route, 0, sizeof(*out_route));
    if (!path || !out_route) {
        tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                               "missing request path");
        return -1;
    }

    static const char PREFIX[] = "/v1beta/models/";
    const size_t pfx_len = sizeof(PREFIX) - 1u;
    if (strncmp(path, PREFIX, pfx_len) != 0) {
        tripi_gemini_set_error(out_err, 404, TRIPI_GEMINI_STATUS_NOT_FOUND,
                               "unknown Gemini v1beta endpoint");
        return -1;
    }

    const char *rest = path + pfx_len;
    const char *q = strchr(rest, '?');
    size_t rlen = q ? (size_t)(q - rest) : strlen(rest);
    if (rlen == 0u) {
        tripi_gemini_set_error(out_err, 404, TRIPI_GEMINI_STATUS_NOT_FOUND,
                               "missing model and action in Gemini path");
        return -1;
    }

    /* Split on the LAST ':' to separate {model} from :{action} */
    const char *colon = NULL;
    for (size_t i = rlen; i > 0u; i--) {
        if (rest[i - 1u] == ':') {
            colon = rest + (i - 1u);
            break;
        }
    }
    if (!colon || colon == rest) {
        tripi_gemini_set_error(out_err, 404, TRIPI_GEMINI_STATUS_NOT_FOUND,
                               "Gemini path must match /v1beta/models/{model}:{action}");
        return -1;
    }

    size_t mlen = (size_t)(colon - rest);
    const char *act = colon + 1u;
    size_t alen = rlen - mlen - 1u;

    if (mlen == 0u || mlen >= sizeof(out_route->model)) {
        tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                               "invalid or oversized Gemini model identifier");
        return -1;
    }
    for (size_t i = 0; i < mlen; i++) {
        unsigned char c = (unsigned char)rest[i];
        if (c <= 0x20u || c >= 0x7Fu || c == '/' || c == '\\' || c == '?' || c == '#') {
            tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                                   "invalid character in Gemini model identifier");
            return -1;
        }
        if (i + 1u < mlen && rest[i] == '.' && rest[i + 1u] == '.') {
            tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                                   "path traversal forbidden in Gemini model identifier");
            return -1;
        }
    }

    if (alen == 15u && memcmp(act, "generateContent", 15u) == 0) {
        out_route->action = TRIPI_GEMINI_ACTION_GENERATE;
    } else if (alen == 21u && memcmp(act, "streamGenerateContent", 21u) == 0) {
        out_route->action = TRIPI_GEMINI_ACTION_STREAM_GENERATE;
    } else if (alen == 11u && memcmp(act, "countTokens", 11u) == 0) {
        out_route->action = TRIPI_GEMINI_ACTION_COUNT_TOKENS;
    } else {
        tripi_gemini_set_error(out_err, 404, TRIPI_GEMINI_STATUS_NOT_FOUND,
                               "unsupported Gemini v1beta action (supported: generateContent, streamGenerateContent, countTokens)");
        return -1;
    }

    memcpy(out_route->model, rest, mlen);
    out_route->model[mlen] = '\0';
    return 0;
}

int tripi_gemini_validate_query(const char *query,
                                bool query_truncated,
                                TriPiGeminiAction action,
                                bool *out_alt_sse,
                                TriPiGeminiError *out_err) {
    if (out_err) memset(out_err, 0, sizeof(*out_err));
    if (out_alt_sse) *out_alt_sse = false;

    if (query_truncated) {
        tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                               "oversized URL query string rejected; pass credentials via x-goog-api-key or Authorization: Bearer header");
        return -1;
    }
    if (!query || !query[0]) return 0;

    size_t qlen = strlen(query);
    size_t pos = 0u;
    while (pos < qlen) {
        size_t amp = pos;
        while (amp < qlen && query[amp] != '&') amp++;
        size_t plen = amp - pos;
        const char *seg = query + pos;
        if (plen > 0u) {
            const char *eq = (const char *)memchr(seg, '=', plen);
            size_t klen = eq ? (size_t)(eq - seg) : plen;
            const char *val = eq ? (eq + 1u) : "";
            size_t vlen = eq ? (plen - klen - 1u) : 0u;

            if (gem_is_secret_query_key(seg, klen)) {
                /* NEVER echo the secret key value in any error message! */
                tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                                       "API keys in URL query strings are forbidden; pass credentials via x-goog-api-key or Authorization: Bearer header");
                return -1;
            }
            if (klen == 3u && gem_strncaseeq(seg, "alt", 3u)) {
                if (action != TRIPI_GEMINI_ACTION_STREAM_GENERATE) {
                    tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                                           "'alt' query parameter is only supported on :streamGenerateContent");
                    return -1;
                }
                if (vlen != 3u || memcmp(val, "sse", 3u) != 0) {
                    tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                                           "unsupported 'alt' parameter value (pinned contract supports 'alt=sse')");
                    return -1;
                }
                if (out_alt_sse) *out_alt_sse = true;
            } else {
                tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                                       "unsupported URL query parameter on Gemini v1beta endpoint");
                return -1;
            }
        }
        pos = (amp < qlen) ? (amp + 1u) : qlen;
    }
    return 0;
}

void tripi_gemini_redact_url(const char *raw_url, char *out, size_t out_cap) {
    if (!out || out_cap == 0u) return;
    out[0] = '\0';
    if (!raw_url || !raw_url[0]) return;

    const char *q = strchr(raw_url, '?');
    const char *frag = strchr(raw_url, '#');
    size_t total = frag ? (size_t)(frag - raw_url) : strlen(raw_url);
    if (!q || (size_t)(q - raw_url) >= total) {
        size_t cl = (total < out_cap - 1u) ? total : (out_cap - 1u);
        memcpy(out, raw_url, cl);
        out[cl] = '\0';
        return;
    }

    size_t base_len = (size_t)(q - raw_url);
    size_t w = 0u;
    size_t bc = (base_len < out_cap - 1u) ? base_len : (out_cap - 1u);
    memcpy(out, raw_url, bc);
    w += bc;
    if (w + 1u < out_cap) out[w++] = '?';

    const char *qs = q + 1u;
    size_t qlen = total - base_len - 1u;
    size_t pos = 0u;
    bool first = true;
    while (pos < qlen && w + 1u < out_cap) {
        size_t amp = pos;
        while (amp < qlen && qs[amp] != '&') amp++;
        size_t plen = amp - pos;
        const char *seg = qs + pos;
        if (!first && w + 1u < out_cap) out[w++] = '&';
        first = false;

        const char *eq = (const char *)memchr(seg, '=', plen);
        size_t klen = eq ? (size_t)(eq - seg) : plen;
        if (gem_is_secret_query_key(seg, klen)) {
            int n = snprintf(out + w, out_cap - w, "%.*s=[REDACTED]", (int)klen, seg);
            if (n > 0) w += ((size_t)n < out_cap - w) ? (size_t)n : (out_cap - w - 1u);
        } else {
            size_t rem = out_cap - 1u - w;
            size_t cl = (plen < rem) ? plen : rem;
            memcpy(out + w, seg, cl);
            w += cl;
        }
        pos = (amp < qlen) ? (amp + 1u) : qlen;
    }
    out[w] = '\0';
}

void tripi_gemini_sanitize_log_route(const char *raw_target, char *out, size_t out_cap) {
    tripi_http_sanitize_route(raw_target, out, out_cap);
}

void tripi_gemini_compute_usage(int32_t prompt_tokens,
                                int32_t cached_tokens,
                                int32_t candidates_tokens,
                                int32_t *out_prompt,
                                int32_t *out_cached,
                                int32_t *out_candidates,
                                int32_t *out_total) {
    int32_t pt = (prompt_tokens > 0) ? prompt_tokens : 0;
    int32_t ct = (cached_tokens > 0) ? cached_tokens : 0;
    if (ct > pt) ct = pt;
    int32_t ot = (candidates_tokens > 0) ? candidates_tokens : 0;
    int32_t tt = (pt <= INT32_MAX - ot) ? (pt + ot) : INT32_MAX;
    if (out_prompt)     *out_prompt     = pt;
    if (out_cached)     *out_cached     = ct;
    if (out_candidates) *out_candidates = ot;
    if (out_total)      *out_total      = tt;
}

const char *tripi_gemini_finish_reason(const TriPiPromptCompletionResult *comp) {
    if (!comp) return "STOP";
    if (strcmp(comp->finish_reason, "length") == 0 ||
        strcmp(comp->finish_reason, "max_tokens") == 0) {
        return "MAX_TOKENS";
    }
    if (strcmp(comp->finish_reason, "content_filter") == 0 ||
        strcmp(comp->finish_reason, "safety") == 0) {
        return "SAFETY";
    }
    return "STOP";
}

/* ============================================================================
 * Header Normalization (x-goog-api-key / Authorization: Bearer)
 * ============================================================================ */

int tripi_gemini_parse_raw_headers(const TriPiGeminiRawHeader *hdrs,
                                   size_t n_hdrs,
                                   TriPiGeminiHeaders *out_hdrs,
                                   TriPiGeminiError *out_err) {
    if (out_err) memset(out_err, 0, sizeof(*out_err));
    if (!out_hdrs) {
        tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                               "null headers output struct");
        return -1;
    }
    memset(out_hdrs, 0, sizeof(*out_hdrs));
    if (n_hdrs > 0u && !hdrs) {
        tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                               "null header array");
        return -1;
    }

    TriPiAuthRawHeader *auth_hdrs = NULL;
    if (n_hdrs > 0u) {
        auth_hdrs = (TriPiAuthRawHeader *)calloc(n_hdrs, sizeof(TriPiAuthRawHeader));
        if (!auth_hdrs) {
            tripi_gemini_set_error(out_err, 500, TRIPI_GEMINI_STATUS_INTERNAL,
                                   "out of memory parsing headers");
            return -1;
        }
    }

    for (size_t i = 0; i < n_hdrs; i++) {
        const char *name = hdrs[i].name;
        size_t      nlen = hdrs[i].name_len;
        const char *val  = hdrs[i].value;
        size_t      vlen = hdrs[i].value_len;

        if (!name || nlen == 0u || memchr(name, '\0', nlen) != NULL) {
            free(auth_hdrs);
            tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                                   "invalid or NUL-containing HTTP header name");
            return -1;
        }
        if (vlen > 0u && (!val || memchr(val, '\0', vlen) != NULL)) {
            free(auth_hdrs);
            tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                                   "embedded NUL byte in HTTP header value");
            return -1;
        }

        const char *tv = "";
        size_t tlen = 0u;
        if (val && vlen > 0u) gem_trim_ows(val, vlen, &tv, &tlen);

        /* Normalize x-goog-api-key identically to X-API-Key for constant-time H2 auth */
        if (nlen == 14u && gem_strncaseeq(name, "x-goog-api-key", 14u)) {
            if (out_hdrs->has_goog_api_key) {
                out_hdrs->dup_goog_api_key = true;
            }
            out_hdrs->has_goog_api_key = true;
            auth_hdrs[i].name      = "X-API-Key";
            auth_hdrs[i].name_len  = 9u;
            auth_hdrs[i].value     = val;
            auth_hdrs[i].value_len = vlen;
        } else {
            auth_hdrs[i].name      = name;
            auth_hdrs[i].name_len  = nlen;
            auth_hdrs[i].value     = val;
            auth_hdrs[i].value_len = vlen;
        }

        if (nlen == 12u && gem_strncaseeq(name, "x-request-id", 12u)) {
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
        tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                               "%s", aerr[0] ? aerr : "invalid or conflicting authentication headers");
        return -1;
    }
    return 0;
}

int tripi_gemini_parse_header_block(const char *block,
                                    size_t len,
                                    TriPiGeminiHeaders *out_hdrs,
                                    TriPiGeminiError *out_err) {
    if (out_err) memset(out_err, 0, sizeof(*out_err));
    if (!block || !out_hdrs) {
        tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                               "null header block");
        return -1;
    }
    if (memchr(block, '\0', len) != NULL) {
        tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                               "embedded NUL byte in HTTP header block");
        return -1;
    }

    TriPiGeminiRawHeader list[TRIPI_HTTP_MAX_HEADERS];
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
            if (line_start == 0u && memchr(line, ' ', line_len) != NULL) continue;
            tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                                   "malformed HTTP header line");
            return -1;
        }
        if (n >= TRIPI_HTTP_MAX_HEADERS) {
            tripi_gemini_set_error(out_err, 431, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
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

    return tripi_gemini_parse_raw_headers(list, n, out_hdrs, out_err);
}

int tripi_gemini_validate_headers(const TriPiGeminiHeaders *hdrs,
                                  TriPiGeminiError *out_err) {
    if (out_err) memset(out_err, 0, sizeof(*out_err));
    if (!hdrs) {
        tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                               "missing headers");
        return -1;
    }
    if (hdrs->dup_goog_api_key) {
        tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                               "duplicate x-goog-api-key header");
        return -1;
    }
    if (hdrs->auth_ext.header_syntax_error) {
        tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                               "malformed HTTP header syntax");
        return -1;
    }
    if (hdrs->auth_ext.cred_status != TRIPI_AUTH_CRED_NONE &&
        hdrs->auth_ext.cred_status != TRIPI_AUTH_CRED_OK) {
        const char *msg = "invalid authentication header";
        if (hdrs->auth_ext.cred_status == TRIPI_AUTH_CRED_ERR_CONFLICTING) {
            msg = "conflicting x-goog-api-key and Authorization credentials";
        } else if (hdrs->auth_ext.cred_status == TRIPI_AUTH_CRED_ERR_DUPLICATE) {
            msg = "duplicate authentication header";
        } else if (hdrs->auth_ext.cred_status == TRIPI_AUTH_CRED_ERR_EMPTY) {
            msg = "empty authentication credential";
        } else if (hdrs->auth_ext.cred_status == TRIPI_AUTH_CRED_ERR_OVERSIZED) {
            msg = "oversized authentication credential";
        }
        tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT, "%s", msg);
        return -1;
    }
    return 0;
}

int tripi_gemini_headers_from_http_req(const TriPiHttpReq *req,
                                       const char *goog_api_key_opt,
                                       TriPiGeminiHeaders *out_hdrs,
                                       TriPiGeminiError *out_err) {
    if (out_err) memset(out_err, 0, sizeof(*out_err));
    if (!req || !out_hdrs) {
        tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                               "null HTTP request");
        return -1;
    }
    TriPiGeminiRawHeader hdrs[5];
    size_t n = 0u;
    if (req->has_auth_hdr) {
        hdrs[n].name      = "Authorization";
        hdrs[n].name_len  = 13u;
        hdrs[n].value     = req->auth;
        hdrs[n].value_len = strlen(req->auth);
        n++;
    }
    if (req->has_api_key_hdr) {
        hdrs[n].name      = "X-API-Key";
        hdrs[n].name_len  = 9u;
        hdrs[n].value     = req->api_key_hdr;
        hdrs[n].value_len = strlen(req->api_key_hdr);
        n++;
    }
    if (goog_api_key_opt) {
        hdrs[n].name      = "x-goog-api-key";
        hdrs[n].name_len  = 14u;
        hdrs[n].value     = goog_api_key_opt;
        hdrs[n].value_len = strlen(goog_api_key_opt);
        n++;
    } else if (req->has_goog_api_key_hdr) {
        if (req->goog_api_key_hdr_dup) {
            memset(out_hdrs, 0, sizeof(*out_hdrs));
            out_hdrs->has_goog_api_key = true;
            out_hdrs->dup_goog_api_key = true;
            tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                                   "duplicate x-goog-api-key header");
            return -1;
        }
        if (req->goog_api_key_hdr_truncated) {
            memset(out_hdrs, 0, sizeof(*out_hdrs));
            out_hdrs->has_goog_api_key     = true;
            out_hdrs->auth_ext.cred_status = TRIPI_AUTH_CRED_ERR_OVERSIZED;
            tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                                   "oversized x-goog-api-key header");
            return -1;
        }
        hdrs[n].name      = "x-goog-api-key";
        hdrs[n].name_len  = 14u;
        hdrs[n].value     = req->goog_api_key_hdr;
        hdrs[n].value_len = strnlen(req->goog_api_key_hdr, sizeof(req->goog_api_key_hdr));
        n++;
    }
    if (req->has_tenant_hdr) {
        hdrs[n].name      = "X-Tenant-Id";
        hdrs[n].name_len  = 11u;
        hdrs[n].value     = req->tenant_hdr;
        hdrs[n].value_len = strlen(req->tenant_hdr);
        n++;
    }
    if (req->request_id[0]) {
        hdrs[n].name      = "X-Request-ID";
        hdrs[n].name_len  = 12u;
        hdrs[n].value     = req->request_id;
        hdrs[n].value_len = strlen(req->request_id);
        n++;
    }
    return tripi_gemini_parse_raw_headers(hdrs, n, out_hdrs, out_err);
}

/* ============================================================================
 * Request Validation & Translation into P1 TriPiPromptRequest
 * ============================================================================ */

static const TriPiJson *gem_get_camel_or_snake(const TriPiJson *obj,
                                               const char *camel,
                                               const char *snake,
                                               bool *out_conflict) {
    if (out_conflict) *out_conflict = false;
    const TriPiJson *a = tripi_json_get(obj, camel);
    const TriPiJson *b = snake ? tripi_json_get(obj, snake) : NULL;
    if (a && b) {
        if (out_conflict) *out_conflict = true;
        return NULL;
    }
    return a ? a : b;
}

static int gem_validate_safety_settings(const TriPiJson *jsafety, TriPiGeminiError *out_err) {
    if (!jsafety || jsafety->type == TRIPI_JSON_NULL) return 0;
    if (jsafety->type != TRIPI_JSON_ARRAY) {
        tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                               "safetySettings must be an array");
        return -1;
    }
    for (size_t i = 0; i < jsafety->v.arr.len; i++) {
        const TriPiJson *item = jsafety->v.arr.items[i];
        if (!item || item->type != TRIPI_JSON_OBJECT) {
            tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                                   "safetySettings[%zu] must be a JSON object", i);
            return -1;
        }
        const char *cat = NULL, *thr = NULL;
        size_t clen = 0u, tlen = 0u;
        if (!gem_json_clean_str(tripi_json_get(item, "category"), &cat, &clen) || clen == 0u) {
            tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                                   "safetySettings[%zu] requires a valid 'category' string", i);
            return -1;
        }
        if (!gem_json_clean_str(tripi_json_get(item, "threshold"), &thr, &tlen) || tlen == 0u) {
            tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                                   "safetySettings[%zu] requires a valid 'threshold' string", i);
            return -1;
        }
        bool is_noop = (strcmp(thr, "BLOCK_NONE") == 0 ||
                        strcmp(thr, "OFF") == 0 ||
                        strcmp(thr, "HARM_BLOCK_THRESHOLD_UNSPECIFIED") == 0);
        if (!is_noop) {
            tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                                   "unsupported non-default safetySettings rule (%s=%s): local inference does not enforce cloud safety classifiers",
                                   cat, thr);
            return -1;
        }
    }
    return 0;
}

static int gem_parse_system_instruction(const TriPiJson *jsys,
                                        char **out_sys,
                                        TriPiGeminiError *out_err) {
    *out_sys = NULL;
    if (!jsys || jsys->type == TRIPI_JSON_NULL) return 0;
    if (jsys->type != TRIPI_JSON_OBJECT) {
        tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                               "systemInstruction must be a Content JSON object");
        return -1;
    }
    const TriPiJson *jparts = tripi_json_get(jsys, "parts");
    if (!jparts || jparts->type != TRIPI_JSON_ARRAY) {
        tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                               "systemInstruction requires a 'parts' array");
        return -1;
    }
    TriPiJsonBuf sb;
    tripi_jb_init(&sb, 256u);
    if (!sb.buf) {
        tripi_gemini_set_error(out_err, 500, TRIPI_GEMINI_STATUS_INTERNAL, "out of memory");
        return -1;
    }
    for (size_t i = 0; i < jparts->v.arr.len; i++) {
        const TriPiJson *p = jparts->v.arr.items[i];
        if (!p || p->type != TRIPI_JSON_OBJECT) {
            tripi_jb_free(&sb);
            tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                                   "systemInstruction.parts[%zu] must be an object", i);
            return -1;
        }
        if (tripi_json_get(p, "inlineData") || tripi_json_get(p, "inline_data") ||
            tripi_json_get(p, "fileData") || tripi_json_get(p, "file_data") ||
            tripi_json_get(p, "functionCall") || tripi_json_get(p, "functionResponse")) {
            tripi_jb_free(&sb);
            tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                                   "systemInstruction only supports text parts");
            return -1;
        }
        const char *txt = NULL;
        size_t tlen = 0u;
        if (!gem_json_clean_str(tripi_json_get(p, "text"), &txt, &tlen)) {
            tripi_jb_free(&sb);
            tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                                   "systemInstruction.parts[%zu] requires a clean 'text' string", i);
            return -1;
        }
        if (i > 0u && sb.len > 0u && tlen > 0u) tripi_jb_puts(&sb, "\n\n");
        tripi_jb_raw(&sb, txt, tlen);
    }
    *out_sys = sb.buf;
    return 0;
}

static int gem_translate_tools(const TriPiJson *jtools,
                               TriPiJson **out_openai_tools,
                               TriPiGeminiError *out_err) {
    *out_openai_tools = NULL;
    if (!jtools || jtools->type == TRIPI_JSON_NULL) return 0;
    if (jtools->type != TRIPI_JSON_ARRAY) {
        tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                               "tools must be a JSON array");
        return -1;
    }
    if (jtools->v.arr.len == 0u) return 0;

    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 512u);
    if (!jb.buf) {
        tripi_gemini_set_error(out_err, 500, TRIPI_GEMINI_STATUS_INTERNAL, "out of memory");
        return -1;
    }
    tripi_jb_putc(&jb, '[');
    size_t total_decls = 0u;

    for (size_t i = 0; i < jtools->v.arr.len; i++) {
        const TriPiJson *t = jtools->v.arr.items[i];
        if (!t || t->type != TRIPI_JSON_OBJECT) {
            tripi_jb_free(&jb);
            tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                                   "tools[%zu] must be a JSON object", i);
            return -1;
        }
        static const char *const k_hosted[] = {
            "googleSearch", "google_search",
            "googleSearchRetrieval", "google_search_retrieval",
            "codeExecution", "code_execution",
            "urlContext", "url_context",
            "fileSearch", "file_search"
        };
        for (size_t h = 0; h < sizeof(k_hosted) / sizeof(k_hosted[0]); h++) {
            const TriPiJson *uh = tripi_json_get(t, k_hosted[h]);
            if (uh && uh->type != TRIPI_JSON_NULL) {
                tripi_jb_free(&jb);
                tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                                       "hosted Gemini tool '%s' is not supported", k_hosted[h]);
                return -1;
            }
        }

        bool conflict = false;
        const TriPiJson *fdecls = gem_get_camel_or_snake(t, "functionDeclarations",
                                                         "function_declarations", &conflict);
        if (conflict) {
            tripi_jb_free(&jb);
            tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                                   "conflicting functionDeclarations / function_declarations keys");
            return -1;
        }
        if (!fdecls || fdecls->type != TRIPI_JSON_ARRAY) {
            tripi_jb_free(&jb);
            tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                                   "tools[%zu] must contain a 'functionDeclarations' array", i);
            return -1;
        }

        for (size_t k = 0; k < fdecls->v.arr.len; k++) {
            if (total_decls >= TRIPI_GEMINI_MAX_TOOLS) {
                tripi_jb_free(&jb);
                tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                                       "too many functionDeclarations (max %u)", TRIPI_GEMINI_MAX_TOOLS);
                return -1;
            }
            const TriPiJson *fd = fdecls->v.arr.items[k];
            if (!fd || fd->type != TRIPI_JSON_OBJECT) {
                tripi_jb_free(&jb);
                tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                                       "functionDeclarations[%zu] must be a JSON object", k);
                return -1;
            }
            const char *name = NULL;
            size_t nlen = 0u;
            if (!gem_json_clean_str(tripi_json_get(fd, "name"), &name, &nlen) ||
                nlen == 0u || nlen > 128u) {
                tripi_jb_free(&jb);
                tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                                       "functionDeclarations[%zu] requires a non-empty 'name'", k);
                return -1;
            }
            const char *desc = "";
            size_t dlen = 0u;
            const TriPiJson *jdesc = tripi_json_get(fd, "description");
            if (jdesc && jdesc->type != TRIPI_JSON_NULL) {
                if (!gem_json_clean_str(jdesc, &desc, &dlen)) {
                    tripi_jb_free(&jb);
                    tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                                           "functionDeclarations[%zu].description must be a clean string", k);
                    return -1;
                }
            }
            const TriPiJson *jparams = tripi_json_get(fd, "parameters");
            if (jparams && jparams->type != TRIPI_JSON_NULL && jparams->type != TRIPI_JSON_OBJECT) {
                tripi_jb_free(&jb);
                tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                                       "functionDeclarations[%zu].parameters must be a JSON object", k);
                return -1;
            }

            if (total_decls > 0u) tripi_jb_putc(&jb, ',');
            tripi_jb_puts(&jb, "{\"type\":\"function\",\"function\":{\"name\":");
            tripi_jb_str(&jb, name, nlen);
            tripi_jb_puts(&jb, ",\"description\":");
            tripi_jb_str(&jb, desc, dlen);
            tripi_jb_puts(&jb, ",\"parameters\":");
            if (jparams && jparams->type == TRIPI_JSON_OBJECT) {
                gem_emit_normalized_schema(&jb, jparams, 0);
            } else {
                tripi_jb_puts(&jb, "{\"type\":\"object\",\"properties\":{}}");
            }
            tripi_jb_puts(&jb, "}}");
            total_decls++;
        }
    }
    tripi_jb_putc(&jb, ']');

    if (total_decls == 0u) {
        tripi_jb_free(&jb);
        return 0;
    }
    TriPiJson *parsed = tripi_json_parse(jb.buf, jb.len);
    tripi_jb_free(&jb);
    if (!parsed) {
        tripi_gemini_set_error(out_err, 500, TRIPI_GEMINI_STATUS_INTERNAL,
                               "failed to build translated Gemini tools");
        return -1;
    }
    *out_openai_tools = parsed;
    return 0;
}

static bool gem_tools_contain(const TriPiJson *openai_tools, const char *name) {
    if (!openai_tools || openai_tools->type != TRIPI_JSON_ARRAY || !name || !name[0]) return false;
    for (size_t i = 0; i < openai_tools->v.arr.len; i++) {
        const TriPiJson *t = openai_tools->v.arr.items[i];
        const TriPiJson *fn = (t && t->type == TRIPI_JSON_OBJECT) ? tripi_json_get(t, "function") : NULL;
        const char *n = (fn && fn->type == TRIPI_JSON_OBJECT) ? tripi_json_get_str(fn, "name", NULL) : NULL;
        if (n && strcmp(n, name) == 0) return true;
    }
    return false;
}

static TriPiJson *gem_filter_tools_by_allowed(const TriPiJson *openai_tools,
                                              const TriPiJson *allowed_arr) {
    if (!openai_tools || !allowed_arr) return NULL;
    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 512u);
    if (!jb.buf) return NULL;
    tripi_jb_putc(&jb, '[');
    bool first = true;
    for (size_t i = 0; i < openai_tools->v.arr.len; i++) {
        const TriPiJson *t = openai_tools->v.arr.items[i];
        const TriPiJson *fn = (t && t->type == TRIPI_JSON_OBJECT) ? tripi_json_get(t, "function") : NULL;
        const char *n = (fn && fn->type == TRIPI_JSON_OBJECT) ? tripi_json_get_str(fn, "name", NULL) : NULL;
        if (!n) continue;
        bool keep = false;
        for (size_t a = 0; a < allowed_arr->v.arr.len; a++) {
            const TriPiJson *an = allowed_arr->v.arr.items[a];
            if (an && an->type == TRIPI_JSON_STRING && an->v.str.s && strcmp(an->v.str.s, n) == 0) {
                keep = true;
                break;
            }
        }
        if (keep) {
            if (!first) tripi_jb_putc(&jb, ',');
            tripi_jb_json(&jb, t);
            first = false;
        }
    }
    tripi_jb_putc(&jb, ']');
    TriPiJson *filtered = tripi_json_parse(jb.buf, jb.len);
    tripi_jb_free(&jb);
    return filtered;
}

static int gem_translate_tool_config(const TriPiJson *jtc,
                                     TriPiGeminiRequest *out_req,
                                     TriPiGeminiError *out_err) {
    if (!jtc || jtc->type == TRIPI_JSON_NULL) return 0;
    if (jtc->type != TRIPI_JSON_OBJECT) {
        tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                               "toolConfig must be a JSON object");
        return -1;
    }
    bool conflict = false;
    const TriPiJson *jfcc = gem_get_camel_or_snake(jtc, "functionCallingConfig",
                                                   "function_calling_config", &conflict);
    if (conflict) {
        tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                               "conflicting functionCallingConfig keys");
        return -1;
    }
    if (!jfcc || jfcc->type == TRIPI_JSON_NULL) return 0;
    if (jfcc->type != TRIPI_JSON_OBJECT) {
        tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                               "toolConfig.functionCallingConfig must be a JSON object");
        return -1;
    }

    const char *mode = "AUTO";
    size_t mlen = 4u;
    const TriPiJson *jmode = tripi_json_get(jfcc, "mode");
    if (jmode && jmode->type != TRIPI_JSON_NULL) {
        if (!gem_json_clean_str(jmode, &mode, &mlen)) {
            tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                                   "functionCallingConfig.mode must be a string");
            return -1;
        }
    }

    const TriPiJson *jallowed = gem_get_camel_or_snake(jfcc, "allowedFunctionNames",
                                                       "allowed_function_names", &conflict);
    if (conflict) {
        tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                               "conflicting allowedFunctionNames keys");
        return -1;
    }
    if (jallowed && jallowed->type != TRIPI_JSON_NULL) {
        if (jallowed->type != TRIPI_JSON_ARRAY || jallowed->v.arr.len == 0u) {
            tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                                   "allowedFunctionNames must be a non-empty array of strings");
            return -1;
        }
        if (strcmp(mode, "ANY") != 0 && strcmp(mode, "AUTO") != 0) {
            tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                                   "allowedFunctionNames is only valid with mode ANY or AUTO");
            return -1;
        }
        for (size_t i = 0; i < jallowed->v.arr.len; i++) {
            const char *an = NULL;
            size_t alen = 0u;
            if (!gem_json_clean_str(jallowed->v.arr.items[i], &an, &alen) || alen == 0u) {
                tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                                       "allowedFunctionNames[%zu] must be a non-empty string", i);
                return -1;
            }
            if (!gem_tools_contain(out_req->_owned_jtools, an)) {
                tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                                       "allowedFunctionNames references undeclared function '%s'", an);
                return -1;
            }
        }
    }

    bool has_tools = (out_req->_owned_jtools && out_req->_owned_jtools->type == TRIPI_JSON_ARRAY &&
                      out_req->_owned_jtools->v.arr.len > 0u);

    if (strcmp(mode, "AUTO") == 0 || strcmp(mode, "MODE_UNSPECIFIED") == 0) {
        out_req->prompt_req.tool_choice_kind = TRIPI_TOOL_CHOICE_AUTO;
        out_req->_owned_jtool_choice = tripi_json_parse("\"auto\"", 6u);
    } else if (strcmp(mode, "NONE") == 0) {
        out_req->prompt_req.tool_choice_kind = TRIPI_TOOL_CHOICE_NONE;
        out_req->_owned_jtool_choice = tripi_json_parse("\"none\"", 6u);
    } else if (strcmp(mode, "ANY") == 0) {
        if (!has_tools) {
            tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                                   "functionCallingConfig.mode='ANY' requires at least one declared tool");
            return -1;
        }
        if (jallowed && jallowed->type == TRIPI_JSON_ARRAY && jallowed->v.arr.len == 1u) {
            const char *fn = jallowed->v.arr.items[0]->v.str.s;
            size_t fnlen   = jallowed->v.arr.items[0]->v.str.len;
            out_req->prompt_req.tool_choice_kind = TRIPI_TOOL_CHOICE_FUNCTION;
            out_req->_owned_forced_tool = gem_dup_n(fn, fnlen);
            if (!out_req->_owned_forced_tool) {
                tripi_gemini_set_error(out_err, 500, TRIPI_GEMINI_STATUS_INTERNAL, "out of memory");
                return -1;
            }
            out_req->prompt_req.forced_tool_name = out_req->_owned_forced_tool;

            TriPiJsonBuf tcb;
            tripi_jb_init(&tcb, fnlen + 64u);
            if (!tcb.buf) {
                tripi_gemini_set_error(out_err, 500, TRIPI_GEMINI_STATUS_INTERNAL, "out of memory");
                return -1;
            }
            tripi_jb_puts(&tcb, "{\"type\":\"function\",\"function\":{\"name\":");
            tripi_jb_str(&tcb, fn, fnlen);
            tripi_jb_puts(&tcb, "}}");
            out_req->_owned_jtool_choice = tripi_json_parse(tcb.buf, tcb.len);
            tripi_jb_free(&tcb);
        } else {
            out_req->prompt_req.tool_choice_kind = TRIPI_TOOL_CHOICE_REQUIRED;
            out_req->_owned_jtool_choice = tripi_json_parse("\"required\"", 10u);
        }
    } else {
        tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                               "unsupported functionCallingConfig.mode '%s' (supported: AUTO, ANY, NONE)",
                               mode);
        return -1;
    }

    if (!out_req->_owned_jtool_choice) {
        tripi_gemini_set_error(out_err, 500, TRIPI_GEMINI_STATUS_INTERNAL, "out of memory");
        return -1;
    }
    out_req->prompt_req.jtool_choice = out_req->_owned_jtool_choice;

    if (jallowed && jallowed->type == TRIPI_JSON_ARRAY && jallowed->v.arr.len > 1u &&
        out_req->_owned_jtools) {
        TriPiJson *filtered = gem_filter_tools_by_allowed(out_req->_owned_jtools, jallowed);
        if (!filtered) {
            tripi_gemini_set_error(out_err, 500, TRIPI_GEMINI_STATUS_INTERNAL, "out of memory");
            return -1;
        }
        tripi_json_free(out_req->_owned_jtools);
        out_req->_owned_jtools     = filtered;
        out_req->prompt_req.jtools = filtered;
    }
    return 0;
}

static int gem_translate_generation_config(const TriPiJson *jgc,
                                           TriPiGeminiRequest *out_req,
                                           TriPiGeminiError *out_err) {
    if (!jgc || jgc->type == TRIPI_JSON_NULL) return 0;
    if (jgc->type != TRIPI_JSON_OBJECT) {
        tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                               "generationConfig must be a JSON object");
        return -1;
    }

    /* Explicitly reject unsupported multimodal/speech/thinking generationConfig options */
    static const char *const k_unsupported_gc[] = {
        "speechConfig", "speech_config",
        "thinkingConfig", "thinking_config",
        "mediaResolution", "media_resolution"
    };
    for (size_t i = 0; i < sizeof(k_unsupported_gc) / sizeof(k_unsupported_gc[0]); i++) {
        const TriPiJson *u = tripi_json_get(jgc, k_unsupported_gc[i]);
        if (u && u->type != TRIPI_JSON_NULL) {
            tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                                   "unsupported generationConfig option '%s'", k_unsupported_gc[i]);
            return -1;
        }
    }

    bool conflict = false;
    const TriPiJson *jmods = gem_get_camel_or_snake(jgc, "responseModalities",
                                                    "response_modalities", &conflict);
    if (conflict) {
        tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                               "conflicting responseModalities keys");
        return -1;
    }
    if (jmods && jmods->type != TRIPI_JSON_NULL) {
        if (jmods->type != TRIPI_JSON_ARRAY || jmods->v.arr.len == 0u) {
            tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                                   "responseModalities must be a non-empty array");
            return -1;
        }
        for (size_t i = 0; i < jmods->v.arr.len; i++) {
            const char *ms = NULL;
            size_t mlen = 0u;
            if (!gem_json_clean_str(jmods->v.arr.items[i], &ms, &mlen) ||
                (strcmp(ms, "TEXT") != 0 && strcmp(ms, "text") != 0)) {
                tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                                       "unsupported responseModality '%s' (only TEXT is supported)",
                                       ms ? ms : "<invalid>");
                return -1;
            }
        }
    }

    const TriPiJson *jcc = gem_get_camel_or_snake(jgc, "candidateCount", "candidate_count", &conflict);
    if (conflict) {
        tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                               "conflicting candidateCount keys");
        return -1;
    }
    if (jcc && jcc->type != TRIPI_JSON_NULL) {
        int64_t cc = 0;
        if (!tripi_json_as_i64_exact(jcc, &cc) || cc != 1) {
            tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                                   "candidateCount must be 1");
            return -1;
        }
    }

    const TriPiJson *jmax = gem_get_camel_or_snake(jgc, "maxOutputTokens", "max_output_tokens", &conflict);
    if (conflict) {
        tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                               "conflicting maxOutputTokens keys");
        return -1;
    }
    if (jmax && jmax->type != TRIPI_JSON_NULL) {
        int64_t mv = 0;
        if (!tripi_json_as_i64_exact(jmax, &mv) || mv < 1 || mv > TRIPI_GEMINI_MAX_OUTPUT_TOKENS_CAP) {
            tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                                   "maxOutputTokens must be an integer in [1, %d]",
                                   TRIPI_GEMINI_MAX_OUTPUT_TOKENS_CAP);
            return -1;
        }
        out_req->gp.max_new         = (int32_t)mv;
        out_req->prompt_req.max_new = (int32_t)mv;
        out_req->has_max_output_tokens = true;
    }

    const TriPiJson *jtemp = tripi_json_get(jgc, "temperature");
    if (jtemp && jtemp->type != TRIPI_JSON_NULL) {
        double tv = 0.0;
        if (!tripi_json_as_f64_finite(jtemp, &tv) || tv < 0.0 || tv > 2.0) {
            tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                                   "temperature must be a finite number in [0.0, 2.0]");
            return -1;
        }
        out_req->gp.temperature = (float)tv;
        out_req->has_temperature = true;
    }

    const TriPiJson *jtopp = gem_get_camel_or_snake(jgc, "topP", "top_p", &conflict);
    if (conflict) {
        tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                               "conflicting topP keys");
        return -1;
    }
    if (jtopp && jtopp->type != TRIPI_JSON_NULL) {
        double pv = 0.0;
        if (!tripi_json_as_f64_finite(jtopp, &pv) || pv < 0.0 || pv > 1.0) {
            tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                                   "topP must be a finite number in [0.0, 1.0]");
            return -1;
        }
        out_req->gp.top_p = (float)pv;
        out_req->has_top_p = true;
    }

    const TriPiJson *jtopk = gem_get_camel_or_snake(jgc, "topK", "top_k", &conflict);
    if (conflict) {
        tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                               "conflicting topK keys");
        return -1;
    }
    if (jtopk && jtopk->type != TRIPI_JSON_NULL) {
        int64_t kv = 0;
        if (!tripi_json_as_i64_exact(jtopk, &kv) || kv < 0 || kv > 1000000) {
            tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                                   "topK must be a non-negative integer");
            return -1;
        }
        out_req->gp.top_k = (int32_t)kv;
        out_req->has_top_k = true;
    }

    const TriPiJson *jseed = tripi_json_get(jgc, "seed");
    if (jseed && jseed->type != TRIPI_JSON_NULL) {
        int64_t sv = 0;
        uint64_t uv = 0u;
        if (tripi_json_as_i64_exact(jseed, &sv)) {
            out_req->gp.seed = (uint64_t)sv;
            out_req->has_seed = true;
        } else if (tripi_json_as_u64_exact(jseed, &uv)) {
            out_req->gp.seed = uv;
            out_req->has_seed = true;
        } else {
            tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                                   "seed must be an exact integer");
            return -1;
        }
    }

    const TriPiJson *jstops = gem_get_camel_or_snake(jgc, "stopSequences", "stop_sequences", &conflict);
    if (conflict) {
        tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                               "conflicting stopSequences keys");
        return -1;
    }
    if (jstops && jstops->type != TRIPI_JSON_NULL) {
        if (jstops->type != TRIPI_JSON_ARRAY) {
            tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                                   "stopSequences must be an array of strings");
            return -1;
        }
        if (jstops->v.arr.len > (size_t)TRIPI_GEMINI_MAX_STOPS) {
            tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                                   "stopSequences exceeds maximum of %d entries",
                                   TRIPI_GEMINI_MAX_STOPS);
            return -1;
        }
        if (jstops->v.arr.len > 0u) {
            TriPiJsonBuf sjb;
            tripi_jb_init(&sjb, 128u);
            if (!sjb.buf) {
                tripi_gemini_set_error(out_err, 500, TRIPI_GEMINI_STATUS_INTERNAL, "out of memory");
                return -1;
            }
            tripi_jb_putc(&sjb, '[');
            for (size_t i = 0; i < jstops->v.arr.len; i++) {
                const char *ss = NULL;
                size_t slen = 0u;
                if (!gem_json_clean_str(jstops->v.arr.items[i], &ss, &slen) ||
                    slen == 0u || slen > TRIPI_REQ_OPTS_MAX_STOP_LEN) {
                    tripi_jb_free(&sjb);
                    tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                                           "stopSequences[%zu] must be a non-empty valid string", i);
                    return -1;
                }
                if (i > 0u) tripi_jb_putc(&sjb, ',');
                tripi_jb_str(&sjb, ss, slen);
            }
            tripi_jb_putc(&sjb, ']');
            out_req->_owned_jstop = tripi_json_parse(sjb.buf, sjb.len);
            tripi_jb_free(&sjb);
            if (!out_req->_owned_jstop) {
                tripi_gemini_set_error(out_err, 500, TRIPI_GEMINI_STATUS_INTERNAL, "out of memory");
                return -1;
            }
            out_req->prompt_req.jstop = out_req->_owned_jstop;
        }
    }

    const TriPiJson *jmime = gem_get_camel_or_snake(jgc, "responseMimeType",
                                                    "response_mime_type", &conflict);
    if (conflict) {
        tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                               "conflicting responseMimeType keys");
        return -1;
    }
    const TriPiJson *jschema = gem_get_camel_or_snake(jgc, "responseSchema",
                                                      "response_schema", &conflict);
    if (conflict) {
        tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                               "conflicting responseSchema keys");
        return -1;
    }

    bool want_json = false;
    if (jmime && jmime->type != TRIPI_JSON_NULL) {
        const char *ms = NULL;
        size_t mlen = 0u;
        if (!gem_json_clean_str(jmime, &ms, &mlen)) {
            tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                                   "responseMimeType must be a string");
            return -1;
        }
        if (strcmp(ms, "application/json") == 0) {
            want_json = true;
        } else if (strcmp(ms, "text/plain") != 0) {
            tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                                   "unsupported responseMimeType '%s' (supported: text/plain, application/json)",
                                   ms);
            return -1;
        }
    }

    if (jschema && jschema->type != TRIPI_JSON_NULL) {
        if (!want_json) {
            tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                                   "responseSchema requires responseMimeType='application/json'");
            return -1;
        }
        if (jschema->type != TRIPI_JSON_OBJECT) {
            tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                                   "responseSchema must be a JSON object");
            return -1;
        }
        TriPiJsonBuf rfb;
        tripi_jb_init(&rfb, 256u);
        if (!rfb.buf) {
            tripi_gemini_set_error(out_err, 500, TRIPI_GEMINI_STATUS_INTERNAL, "out of memory");
            return -1;
        }
        tripi_jb_puts(&rfb, "{\"type\":\"json_schema\",\"json_schema\":{\"name\":\"response\",\"schema\":");
        gem_emit_normalized_schema(&rfb, jschema, 0);
        tripi_jb_puts(&rfb, "}}");
        out_req->_owned_jresponse_format = tripi_json_parse(rfb.buf, rfb.len);
        tripi_jb_free(&rfb);
        if (!out_req->_owned_jresponse_format) {
            tripi_gemini_set_error(out_err, 500, TRIPI_GEMINI_STATUS_INTERNAL, "out of memory");
            return -1;
        }
        out_req->prompt_req.jresponse_format = out_req->_owned_jresponse_format;
        out_req->has_response_schema         = true;
    } else if (want_json) {
        static const char JSON_OBJ_RF[] = "{\"type\":\"json_object\"}";
        out_req->_owned_jresponse_format = tripi_json_parse(JSON_OBJ_RF, sizeof(JSON_OBJ_RF) - 1u);
        if (!out_req->_owned_jresponse_format) {
            tripi_gemini_set_error(out_err, 500, TRIPI_GEMINI_STATUS_INTERNAL, "out of memory");
            return -1;
        }
        out_req->prompt_req.jresponse_format = out_req->_owned_jresponse_format;
    }

    return 0;
}

typedef struct {
    char id[64];
    char name[128];
    bool matched;
} GemFuncCallRef;

static const char *gem_match_fc_id(GemFuncCallRef *refs, size_t n_refs, const char *name) {
    if (!name || !name[0]) return NULL;
    for (size_t i = 0; i < n_refs; i++) {
        if (!refs[i].matched && strcmp(refs[i].name, name) == 0) {
            refs[i].matched = true;
            return refs[i].id;
        }
    }
    return NULL;
}

static int gem_translate_contents(const TriPiJson *jcontents,
                                  TriPiGeminiRequest *out_req,
                                  TriPiGeminiError *out_err) {
    if (!jcontents || jcontents->type != TRIPI_JSON_ARRAY || jcontents->v.arr.len == 0u) {
        tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                               "contents must be a non-empty JSON array");
        return -1;
    }

    GemFuncCallRef *refs = (GemFuncCallRef *)calloc(TRIPI_GEMINI_MAX_TOOL_REFS,
                                                    sizeof(GemFuncCallRef));
    if (!refs) {
        tripi_gemini_set_error(out_err, 500, TRIPI_GEMINI_STATUS_INTERNAL, "out of memory");
        return -1;
    }
    size_t n_refs = 0u;
    int synth_call_seq = 0;

    TriPiJsonBuf out_arr;
    tripi_jb_init(&out_arr, 1024u);
    if (!out_arr.buf) {
        free(refs);
        tripi_gemini_set_error(out_err, 500, TRIPI_GEMINI_STATUS_INTERNAL, "out of memory");
        return -1;
    }
    tripi_jb_putc(&out_arr, '[');
    bool first_out_msg = true;

    for (size_t i = 0; i < jcontents->v.arr.len; i++) {
        const TriPiJson *c = jcontents->v.arr.items[i];
        if (!c || c->type != TRIPI_JSON_OBJECT) {
            tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                                   "contents[%zu] must be a JSON object", i);
            goto fail;
        }
        const char *role = "user";
        const TriPiJson *jrole = tripi_json_get(c, "role");
        if (jrole && jrole->type != TRIPI_JSON_NULL) {
            size_t rlen = 0u;
            if (!gem_json_clean_str(jrole, &role, &rlen) ||
                (strcmp(role, "user") != 0 && strcmp(role, "model") != 0)) {
                tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                                       "contents[%zu].role must be 'user' or 'model'", i);
                goto fail;
            }
        }
        bool is_model = (strcmp(role, "model") == 0);
        const char *openai_role = is_model ? "assistant" : "user";

        const TriPiJson *jparts = tripi_json_get(c, "parts");
        if (!jparts || jparts->type != TRIPI_JSON_ARRAY || jparts->v.arr.len == 0u) {
            tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                                   "contents[%zu].parts must be a non-empty array", i);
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
            tripi_gemini_set_error(out_err, 500, TRIPI_GEMINI_STATUS_INTERNAL, "out of memory");
            goto fail;
        }

        bool msg_has_img = false;
        bool msg_has_txt = false;
        int  n_parts = 0;
        int  n_fcalls = 0;
        int  n_fresps = 0;
        bool ok = true;

        tripi_jb_putc(&parts_json, '[');
        tripi_jb_putc(&tool_calls_json, '[');

        for (size_t k = 0; k < jparts->v.arr.len; k++) {
            const TriPiJson *p = jparts->v.arr.items[k];
            if (!p || p->type != TRIPI_JSON_OBJECT || p->v.obj.len == 0u) {
                tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                                       "contents[%zu].parts[%zu] must be a non-empty JSON object", i, k);
                ok = false;
                break;
            }

            /* Explicitly reject remote URI / fileData / videoMetadata / executableCode parts */
            if (tripi_json_get(p, "fileData") || tripi_json_get(p, "file_data")) {
                tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                                       "fileData / remote URI media parts are not supported");
                ok = false;
                break;
            }
            if (tripi_json_get(p, "videoMetadata") || tripi_json_get(p, "video_metadata")) {
                tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                                       "videoMetadata / video parts are not supported");
                ok = false;
                break;
            }
            if (tripi_json_get(p, "executableCode") || tripi_json_get(p, "executable_code") ||
                tripi_json_get(p, "codeExecutionResult") || tripi_json_get(p, "code_execution_result")) {
                tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                                       "code execution parts are not supported");
                ok = false;
                break;
            }

            bool conflict = false;
            const TriPiJson *jtxt = tripi_json_get(p, "text");
            const TriPiJson *jind = gem_get_camel_or_snake(p, "inlineData", "inline_data", &conflict);
            if (conflict) {
                tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                                       "conflicting inlineData keys");
                ok = false;
                break;
            }
            const TriPiJson *jfc = gem_get_camel_or_snake(p, "functionCall", "function_call", &conflict);
            if (conflict) {
                tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                                       "conflicting functionCall keys");
                ok = false;
                break;
            }
            const TriPiJson *jfr = gem_get_camel_or_snake(p, "functionResponse", "function_response", &conflict);
            if (conflict) {
                tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                                       "conflicting functionResponse keys");
                ok = false;
                break;
            }

            int kind_count = (jtxt ? 1 : 0) + (jind ? 1 : 0) + (jfc ? 1 : 0) + (jfr ? 1 : 0);
            if (kind_count != 1) {
                tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                                       "contents[%zu].parts[%zu] must specify exactly one of text, inlineData, functionCall, or functionResponse",
                                       i, k);
                ok = false;
                break;
            }

            if (jtxt) {
                const char *txt = NULL;
                size_t tlen = 0u;
                if (!gem_json_clean_str(jtxt, &txt, &tlen)) {
                    tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                                           "part text must be a clean string");
                    ok = false;
                    break;
                }
                if (n_parts > 0) tripi_jb_putc(&parts_json, ',');
                tripi_jb_puts(&parts_json, "{\"type\":\"text\",\"text\":");
                tripi_jb_str(&parts_json, txt, tlen);
                tripi_jb_putc(&parts_json, '}');
                n_parts++;

                if (msg_has_txt && plain_text.len > 0u && tlen > 0u) tripi_jb_putc(&plain_text, '\n');
                tripi_jb_raw(&plain_text, txt, tlen);
                msg_has_txt = true;
            } else if (jind) {
                if (is_model) {
                    tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                                           "inlineData media is only valid in user contents");
                    ok = false;
                    break;
                }
                if (jind->type != TRIPI_JSON_OBJECT) {
                    tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                                           "inlineData must be a JSON object");
                    ok = false;
                    break;
                }
                const TriPiJson *jmt = gem_get_camel_or_snake(jind, "mimeType", "mime_type", &conflict);
                if (conflict) {
                    tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                                           "conflicting inlineData mimeType keys");
                    ok = false;
                    break;
                }
                const char *mime = NULL, *b64 = NULL;
                size_t mlen = 0u, blen = 0u;
                if (!gem_json_clean_str(jmt, &mime, &mlen) || mlen == 0u) {
                    tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                                           "inlineData requires a non-empty 'mimeType'");
                    ok = false;
                    break;
                }
                if (strncmp(mime, "audio/", 6u) == 0 || strncmp(mime, "video/", 6u) == 0) {
                    tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                                           "audio/video inlineData ('%s') is not supported", mime);
                    ok = false;
                    break;
                }
                if (!gem_is_supported_image_mime(mime)) {
                    tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                                           "unsupported inlineData mimeType '%s' (supported: image/png, image/jpeg, image/gif, image/bmp)",
                                           mime);
                    ok = false;
                    break;
                }
                if (!gem_json_clean_str(tripi_json_get(jind, "data"), &b64, &blen) ||
                    !gem_validate_base64(b64, blen, TRIPI_MM_MAX_MEDIA_BYTES)) {
                    tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                                           "inlineData.data must be valid non-empty base64 within size limits");
                    ok = false;
                    break;
                }

                TriPiJsonBuf uri;
                tripi_jb_init(&uri, mlen + blen + 24u);
                if (!uri.buf) {
                    tripi_gemini_set_error(out_err, 500, TRIPI_GEMINI_STATUS_INTERNAL, "out of memory");
                    ok = false;
                    break;
                }
                tripi_jb_puts(&uri, "data:");
                tripi_jb_raw(&uri, mime, mlen);
                tripi_jb_puts(&uri, ";base64,");
                tripi_jb_raw(&uri, b64, blen);

                if (n_parts > 0) tripi_jb_putc(&parts_json, ',');
                tripi_jb_puts(&parts_json, "{\"type\":\"image_url\",\"image_url\":{\"url\":");
                tripi_jb_str(&parts_json, uri.buf, uri.len);
                tripi_jb_puts(&parts_json, "}}");
                tripi_jb_free(&uri);

                n_parts++;
                msg_has_img         = true;
                out_req->has_images = true;
            } else if (jfc) {
                if (!is_model) {
                    tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                                           "functionCall parts are only valid in model contents");
                    ok = false;
                    break;
                }
                if (jfc->type != TRIPI_JSON_OBJECT) {
                    tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                                           "functionCall must be a JSON object");
                    ok = false;
                    break;
                }
                const char *fname = NULL;
                size_t flen = 0u;
                if (!gem_json_clean_str(tripi_json_get(jfc, "name"), &fname, &flen) ||
                    flen == 0u || flen >= 128u) {
                    tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                                           "functionCall requires a non-empty 'name' string");
                    ok = false;
                    break;
                }
                const TriPiJson *jargs = tripi_json_get(jfc, "args");
                if (jargs && jargs->type != TRIPI_JSON_NULL && jargs->type != TRIPI_JSON_OBJECT) {
                    tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                                           "functionCall.args must be a JSON object");
                    ok = false;
                    break;
                }

                char call_id[64];
                const char *cid_s = NULL;
                size_t cid_len = 0u;
                const TriPiJson *jid = tripi_json_get(jfc, "id");
                if (jid && jid->type != TRIPI_JSON_NULL &&
                    gem_json_clean_str(jid, &cid_s, &cid_len) && cid_len > 0u && cid_len < sizeof(call_id)) {
                    memcpy(call_id, cid_s, cid_len + 1u);
                } else {
                    snprintf(call_id, sizeof(call_id), "call_gem_%d", synth_call_seq++);
                }
                if (n_refs < TRIPI_GEMINI_MAX_TOOL_REFS) {
                    snprintf(refs[n_refs].id, sizeof(refs[n_refs].id), "%s", call_id);
                    memcpy(refs[n_refs].name, fname, flen + 1u);
                    refs[n_refs].matched = false;
                    n_refs++;
                }

                TriPiJsonBuf arg_str;
                tripi_jb_init(&arg_str, 128u);
                if (!arg_str.buf) {
                    tripi_gemini_set_error(out_err, 500, TRIPI_GEMINI_STATUS_INTERNAL, "out of memory");
                    ok = false;
                    break;
                }
                if (jargs && jargs->type == TRIPI_JSON_OBJECT) tripi_jb_json(&arg_str, jargs);
                else                                           tripi_jb_puts(&arg_str, "{}");

                if (n_fcalls > 0) tripi_jb_putc(&tool_calls_json, ',');
                tripi_jb_puts(&tool_calls_json, "{\"id\":");
                tripi_jb_cstr(&tool_calls_json, call_id);
                tripi_jb_puts(&tool_calls_json, ",\"type\":\"function\",\"function\":{\"name\":");
                tripi_jb_str(&tool_calls_json, fname, flen);
                tripi_jb_puts(&tool_calls_json, ",\"arguments\":");
                tripi_jb_str(&tool_calls_json, arg_str.buf, arg_str.len);
                tripi_jb_puts(&tool_calls_json, "}}");
                tripi_jb_free(&arg_str);
                n_fcalls++;
            } else if (jfr) {
                if (is_model) {
                    tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                                           "functionResponse parts are only valid in user contents");
                    ok = false;
                    break;
                }
                if (jfr->type != TRIPI_JSON_OBJECT) {
                    tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                                           "functionResponse must be a JSON object");
                    ok = false;
                    break;
                }
                const char *fname = NULL;
                size_t flen = 0u;
                if (!gem_json_clean_str(tripi_json_get(jfr, "name"), &fname, &flen) ||
                    flen == 0u || flen >= 128u) {
                    tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                                           "functionResponse requires a non-empty 'name' string");
                    ok = false;
                    break;
                }
                const TriPiJson *jresp = tripi_json_get(jfr, "response");
                if (!jresp || jresp->type != TRIPI_JSON_OBJECT) {
                    tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                                           "functionResponse requires a 'response' JSON object");
                    ok = false;
                    break;
                }

                char call_id[64];
                const char *cid_s = NULL;
                size_t cid_len = 0u;
                const TriPiJson *jid = tripi_json_get(jfr, "id");
                if (jid && jid->type != TRIPI_JSON_NULL &&
                    gem_json_clean_str(jid, &cid_s, &cid_len) && cid_len > 0u && cid_len < sizeof(call_id)) {
                    memcpy(call_id, cid_s, cid_len + 1u);
                } else {
                    const char *matched = gem_match_fc_id(refs, n_refs, fname);
                    if (matched) snprintf(call_id, sizeof(call_id), "%s", matched);
                    else         snprintf(call_id, sizeof(call_id), "call_gem_resp_%d", synth_call_seq++);
                }

                TriPiJsonBuf rstr;
                tripi_jb_init(&rstr, 128u);
                if (!rstr.buf) {
                    tripi_gemini_set_error(out_err, 500, TRIPI_GEMINI_STATUS_INTERNAL, "out of memory");
                    ok = false;
                    break;
                }
                tripi_jb_json(&rstr, jresp);

                if (!first_out_msg) tripi_jb_putc(&out_arr, ',');
                tripi_jb_puts(&out_arr, "{\"role\":\"tool\",\"tool_call_id\":");
                tripi_jb_cstr(&out_arr, call_id);
                tripi_jb_puts(&out_arr, ",\"name\":");
                tripi_jb_str(&out_arr, fname, flen);
                tripi_jb_puts(&out_arr, ",\"content\":");
                tripi_jb_str(&out_arr, rstr.buf, rstr.len);
                tripi_jb_putc(&out_arr, '}');
                first_out_msg = false;
                tripi_jb_free(&rstr);
                n_fresps++;
            }
        }

        tripi_jb_putc(&parts_json, ']');
        tripi_jb_putc(&tool_calls_json, ']');

        if (!ok) {
            tripi_jb_free(&parts_json);
            tripi_jb_free(&plain_text);
            tripi_jb_free(&tool_calls_json);
            goto fail;
        }

        if (n_parts > 0 || n_fcalls > 0 || n_fresps == 0) {
            if (!first_out_msg) tripi_jb_putc(&out_arr, ',');
            tripi_jb_puts(&out_arr, "{\"role\":");
            tripi_jb_cstr(&out_arr, openai_role);
            tripi_jb_puts(&out_arr, ",\"content\":");
            if (msg_has_img) {
                tripi_jb_raw(&out_arr, parts_json.buf, parts_json.len);
            } else {
                tripi_jb_str(&out_arr, plain_text.buf, plain_text.len);
            }
            if (n_fcalls > 0) {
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
        tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                               "translated contents array is empty");
        return -1;
    }
    out_req->prompt_req.jmsgs = out_req->_owned_jmsgs;
    return 0;

fail:
    tripi_jb_free(&out_arr);
    free(refs);
    return -1;
}

void tripi_gemini_request_free(TriPiGeminiRequest *req) {
    if (!req) return;
    tripi_json_free(req->_owned_jmsgs);
    tripi_json_free(req->_owned_jtools);
    tripi_json_free(req->_owned_jtool_choice);
    tripi_json_free(req->_owned_jstop);
    tripi_json_free(req->_owned_jresponse_format);
    free(req->_owned_system);
    free(req->_owned_forced_tool);
    tripi_prompt_req_free_owned(&req->prompt_req);
    tripi_req_opts_destroy(&req->req_opts);
    memset(req, 0, sizeof(*req));
}

int tripi_gemini_translate_request(const char *model_from_path,
                                   TriPiGeminiAction action,
                                   const char *json_body,
                                   size_t json_len,
                                   const TriPiGenParams *default_gp_opt,
                                   TriPiGeminiRequest *out_req,
                                   TriPiGeminiError *out_err) {
    if (out_err) memset(out_err, 0, sizeof(*out_err));
    if (!out_req || !model_from_path || !model_from_path[0]) {
        tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                               "invalid model or output request");
        return -1;
    }
    memset(out_req, 0, sizeof(*out_req));
    out_req->action = action;
    snprintf(out_req->model, sizeof(out_req->model), "%s", model_from_path);
    tripi_req_opts_init_default(&out_req->req_opts);
    tripi_prompt_req_init_default(&out_req->prompt_req, TRIPI_PROMPT_CLIENT_OPENAI);
    out_req->prompt_req.is_chat = true;
    out_req->prompt_req.raw     = false;
    out_req->prompt_req.enable_thinking          = false;
    out_req->prompt_req.enable_thinking_explicit = true;

    if (default_gp_opt) {
        out_req->gp = *default_gp_opt;
    } else {
        out_req->gp.max_new        = 1024;
        out_req->gp.temperature    = 1.0f;
        out_req->gp.top_k          = 40;
        out_req->gp.top_p          = 0.95f;
        out_req->gp.repeat_penalty = 1.0f;
    }

    if (!json_body || json_len == 0u) {
        tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                               "empty JSON request body");
        return -1;
    }

    TriPiJson *root = tripi_json_parse(json_body, json_len);
    if (!root || root->type != TRIPI_JSON_OBJECT) {
        tripi_json_free(root);
        tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                               "request body must be a valid JSON object");
        return -1;
    }
    if (gem_has_duplicate_keys(root)) {
        tripi_json_free(root);
        tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                               "duplicate keys in request JSON object");
        return -1;
    }

    /* For :countTokens, support either top-level fields OR generateContentRequest wrapper */
    const TriPiJson *src = root;
    if (action == TRIPI_GEMINI_ACTION_COUNT_TOKENS) {
        bool conflict = false;
        const TriPiJson *gcr = gem_get_camel_or_snake(root, "generateContentRequest",
                                                      "generate_content_request", &conflict);
        if (conflict) {
            tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                                   "conflicting generateContentRequest keys");
            goto fail;
        }
        if (gcr && gcr->type != TRIPI_JSON_NULL) {
            if (gcr->type != TRIPI_JSON_OBJECT) {
                tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                                       "generateContentRequest must be a JSON object");
                goto fail;
            }
            if (tripi_json_get(root, "contents") != NULL) {
                tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                                       "cannot specify both top-level contents and generateContentRequest");
                goto fail;
            }
            const TriPiJson *jm = tripi_json_get(gcr, "model");
            if (jm && jm->type != TRIPI_JSON_NULL) {
                const char *ms = NULL;
                size_t mlen = 0u;
                if (!gem_json_clean_str(jm, &ms, &mlen)) {
                    tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                                           "generateContentRequest.model must be a string");
                    goto fail;
                }
                const char *cmp = (strncmp(ms, "models/", 7u) == 0) ? (ms + 7u) : ms;
                if (strcmp(cmp, model_from_path) != 0) {
                    tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                                           "generateContentRequest.model does not match path model");
                    goto fail;
                }
            }
            src = gcr;
        }
    }

    /* 1. Reject unsupported cachedContent explicitly */
    bool conflict = false;
    const TriPiJson *jcc = gem_get_camel_or_snake(src, "cachedContent", "cached_content", &conflict);
    if (conflict || (jcc && jcc->type != TRIPI_JSON_NULL)) {
        tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                               "cachedContent resource handles are not supported");
        goto fail;
    }

    /* 2. Validate safetySettings (reject non-default blocking rules) */
    const TriPiJson *jsafety = gem_get_camel_or_snake(src, "safetySettings", "safety_settings", &conflict);
    if (conflict) {
        tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                               "conflicting safetySettings keys");
        goto fail;
    }
    if (gem_validate_safety_settings(jsafety, out_err) != 0) goto fail;

    /* 3. systemInstruction */
    const TriPiJson *jsys = gem_get_camel_or_snake(src, "systemInstruction", "system_instruction", &conflict);
    if (conflict) {
        tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                               "conflicting systemInstruction keys");
        goto fail;
    }
    if (gem_parse_system_instruction(jsys, &out_req->_owned_system, out_err) != 0) goto fail;
    if (out_req->_owned_system && out_req->_owned_system[0]) {
        out_req->prompt_req.system_prompt     = out_req->_owned_system;
        out_req->prompt_req.system_prompt_len = strlen(out_req->_owned_system);
    }

    /* 4. tools & toolConfig */
    if (gem_translate_tools(tripi_json_get(src, "tools"), &out_req->_owned_jtools, out_err) != 0) {
        goto fail;
    }
    out_req->prompt_req.jtools = out_req->_owned_jtools;

    const TriPiJson *jtc = gem_get_camel_or_snake(src, "toolConfig", "tool_config", &conflict);
    if (conflict) {
        tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                               "conflicting toolConfig keys");
        goto fail;
    }
    if (gem_translate_tool_config(jtc, out_req, out_err) != 0) goto fail;

    /* 5. generationConfig */
    const TriPiJson *jgc = gem_get_camel_or_snake(src, "generationConfig", "generation_config", &conflict);
    if (conflict) {
        tripi_gemini_set_error(out_err, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                               "conflicting generationConfig keys");
        goto fail;
    }
    if (gem_translate_generation_config(jgc, out_req, out_err) != 0) goto fail;

    /* 6. contents */
    if (gem_translate_contents(tripi_json_get(src, "contents"), out_req, out_err) != 0) goto fail;

    tripi_json_free(root);
    return 0;

fail:
    tripi_json_free(root);
    tripi_gemini_request_free(out_req);
    return -1;
}

/* ============================================================================
 * Non-Streaming & CountTokens Response Formatting
 * ============================================================================ */

static void gem_append_args_object(TriPiJsonBuf *jb, const char *args_json, size_t args_len) {
    if (args_json && args_len > 0u) {
        TriPiJson *parsed = tripi_json_parse(args_json, args_len);
        if (parsed && parsed->type == TRIPI_JSON_OBJECT) {
            tripi_jb_json(jb, parsed);
            tripi_json_free(parsed);
            return;
        }
        tripi_json_free(parsed);
    }
    tripi_jb_puts(jb, "{}");
}

int tripi_gemini_format_generate_response(TriPiJsonBuf *jb,
                                          const char *model_version,
                                          const TriPiPromptCompletionResult *comp) {
    if (!jb || !comp) return -1;

    const char *mv = (model_version && model_version[0]) ? model_version : comp->model_id;
    const char *fr = tripi_gemini_finish_reason(comp);

    int32_t pt = 0, ct = 0, ot = 0, tt = 0;
    tripi_gemini_compute_usage(comp->prompt_tokens, comp->cached_tokens, comp->completion_tokens,
                               &pt, &ct, &ot, &tt);

    tripi_jb_puts(jb, "{\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[");
    bool first_part = true;
    if (comp->parsed.text && comp->parsed.text_len > 0u) {
        tripi_jb_puts(jb, "{\"text\":");
        tripi_jb_str(jb, comp->parsed.text, comp->parsed.text_len);
        tripi_jb_putc(jb, '}');
        first_part = false;
    }
    for (int i = 0; i < comp->parsed.n_tool_calls; i++) {
        if (!first_part) tripi_jb_putc(jb, ',');
        tripi_jb_puts(jb, "{\"functionCall\":{\"name\":");
        tripi_jb_cstr(jb, comp->parsed.tool_calls[i].name ? comp->parsed.tool_calls[i].name : "");
        tripi_jb_puts(jb, ",\"args\":");
        const char *args = comp->parsed.tool_calls[i].arguments ? comp->parsed.tool_calls[i].arguments : "";
        gem_append_args_object(jb, args, strlen(args));
        tripi_jb_puts(jb, "}}");
        first_part = false;
    }
    if (first_part) {
        /* Gemini candidates always carry at least an empty text part when no tool call occurred */
        tripi_jb_puts(jb, "{\"text\":\"\"}");
    }

    tripi_jb_puts(jb, "]},\"finishReason\":");
    tripi_jb_cstr(jb, fr);
    tripi_jb_printf(jb,
                    ",\"index\":0}],\"usageMetadata\":{\"promptTokenCount\":%d,"
                    "\"cachedContentTokenCount\":%d,\"candidatesTokenCount\":%d,"
                    "\"totalTokenCount\":%d},\"modelVersion\":",
                    (int)pt, (int)ct, (int)ot, (int)tt);
    tripi_jb_cstr(jb, mv ? mv : "");
    tripi_jb_putc(jb, '}');
    return 0;
}

int tripi_gemini_format_count_tokens_response(TriPiJsonBuf *jb, int32_t total_tokens) {
    if (!jb) return -1;
    int32_t tt = (total_tokens > 0) ? total_tokens : 0;
    tripi_jb_printf(jb, "{\"totalTokens\":%d}", (int)tt);
    return 0;
}

/* ============================================================================
 * Ordered SSE Stream Emitter (TriPiGeminiStream)
 * ============================================================================ */

void tripi_gemini_stream_init(TriPiGeminiStream *st, const char *model_version) {
    if (!st) return;
    memset(st, 0, sizeof(*st));
    if (model_version && model_version[0]) {
        snprintf(st->model_version, sizeof(st->model_version), "%s", model_version);
    }
    tripi_jb_init(&st->pending_fc_args, 256u);
}

void tripi_gemini_stream_free(TriPiGeminiStream *st) {
    if (!st) return;
    tripi_jb_free(&st->pending_fc_args);
    memset(st, 0, sizeof(*st));
}

int tripi_gemini_stream_fc_flush(TriPiGeminiStream *st, TriPiJsonBuf *out) {
    if (!st || !out) return -1;
    if (!st->has_pending_fc) return 0;
    if (st->finished || st->errored) return -1;

    tripi_jb_puts(out, "data: {\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"functionCall\":{\"name\":");
    tripi_jb_cstr(out, st->pending_fc_name);
    tripi_jb_puts(out, ",\"args\":");
    gem_append_args_object(out, st->pending_fc_args.buf, st->pending_fc_args.len);
    tripi_jb_puts(out, "}}]},\"index\":0}],\"modelVersion\":");
    tripi_jb_cstr(out, st->model_version);
    tripi_jb_puts(out, "}\n\n");

    st->has_pending_fc      = false;
    st->pending_fc_name[0]  = '\0';
    st->pending_fc_args.len = 0u;
    st->emitted_any         = true;
    st->n_function_calls++;
    return 0;
}

int tripi_gemini_stream_text_delta(TriPiGeminiStream *st,
                                   const char *text,
                                   size_t len,
                                   TriPiJsonBuf *out) {
    if (!st || !out || st->finished || st->errored) return -1;
    if (!text || len == 0u) return 0;
    if (st->has_pending_fc) {
        if (tripi_gemini_stream_fc_flush(st, out) != 0) return -1;
    }

    tripi_jb_puts(out, "data: {\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":");
    tripi_jb_str(out, text, len);
    tripi_jb_puts(out, "}]},\"index\":0}],\"modelVersion\":");
    tripi_jb_cstr(out, st->model_version);
    tripi_jb_puts(out, "}\n\n");
    st->emitted_any = true;
    return 0;
}

int tripi_gemini_stream_fc_start(TriPiGeminiStream *st,
                                 const char *name,
                                 TriPiJsonBuf *out) {
    if (!st || !out || st->finished || st->errored) return -1;
    if (st->has_pending_fc) {
        if (tripi_gemini_stream_fc_flush(st, out) != 0) return -1;
    }
    st->has_pending_fc      = true;
    st->pending_fc_args.len = 0u;
    snprintf(st->pending_fc_name, sizeof(st->pending_fc_name), "%s", name ? name : "");
    return 0;
}

int tripi_gemini_stream_fc_args_delta(TriPiGeminiStream *st,
                                      const char *partial_json,
                                      size_t len) {
    if (!st || st->finished || st->errored || !st->has_pending_fc) return -1;
    if (!partial_json || len == 0u) return 0;
    tripi_jb_raw(&st->pending_fc_args, partial_json, len);
    return 0;
}

int tripi_gemini_stream_feed_delta(TriPiGeminiStream *st,
                                   const TriPiPromptDelta *delta,
                                   TriPiJsonBuf *out) {
    if (!st || !delta || !out || st->finished || st->errored) return -1;
    switch (delta->kind) {
        case TRIPI_PROMPT_DELTA_TEXT:
            return tripi_gemini_stream_text_delta(st, delta->data, delta->len, out);
        case TRIPI_PROMPT_DELTA_THINKING:
            return 0;
        case TRIPI_PROMPT_DELTA_TOOL_HEAD:
            return tripi_gemini_stream_fc_start(st, delta->name, out);
        case TRIPI_PROMPT_DELTA_TOOL_ARGS:
            return tripi_gemini_stream_fc_args_delta(st, delta->data, delta->len);
        default:
            return 0;
    }
}

int tripi_gemini_stream_finish(TriPiGeminiStream *st,
                               const char *finish_reason,
                               int32_t prompt_tokens,
                               int32_t cached_tokens,
                               int32_t candidates_tokens,
                               TriPiJsonBuf *out) {
    if (!st || !out || st->finished || st->errored) return -1;
    if (st->has_pending_fc) {
        if (tripi_gemini_stream_fc_flush(st, out) != 0) return -1;
    }

    int32_t pt = 0, ct = 0, ot = 0, tt = 0;
    tripi_gemini_compute_usage(prompt_tokens, cached_tokens, candidates_tokens,
                               &pt, &ct, &ot, &tt);

    const char *fr = (finish_reason && finish_reason[0]) ? finish_reason : "STOP";
    tripi_jb_puts(out, "data: {\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[");
    if (!st->emitted_any) tripi_jb_puts(out, "{\"text\":\"\"}");
    tripi_jb_puts(out, "]},\"finishReason\":");
    tripi_jb_cstr(out, fr);
    tripi_jb_printf(out,
                    ",\"index\":0}],\"usageMetadata\":{\"promptTokenCount\":%d,"
                    "\"cachedContentTokenCount\":%d,\"candidatesTokenCount\":%d,"
                    "\"totalTokenCount\":%d},\"modelVersion\":",
                    (int)pt, (int)ct, (int)ot, (int)tt);
    tripi_jb_cstr(out, st->model_version);
    tripi_jb_puts(out, "}\n\n");

    st->finished = true;
    return 0;
}

int tripi_gemini_stream_error(TriPiGeminiStream *st,
                              int http_status,
                              TriPiGeminiStatus status,
                              const char *message,
                              TriPiJsonBuf *out) {
    if (!st || !out || st->finished || st->errored) return -1;
    tripi_jb_puts(out, "data: ");
    tripi_gemini_format_error(out, http_status, status, message);
    tripi_jb_puts(out, "\n\n");
    st->errored  = true;
    st->finished = true;
    return 0;
}

/* ============================================================================
 * Non-Blocking SSE Pump over TriPiHttpConn
 * ============================================================================ */

typedef struct {
    TriPiGeminiStream *st;
    TriPiJsonBuf      *tx;
} GemPumpDeltaCtx;

static void gem_pump_delta_cb(const TriPiPromptDelta *delta, void *user) {
    GemPumpDeltaCtx *dc = (GemPumpDeltaCtx *)user;
    if (!dc || !dc->st || !dc->tx) return;
    (void)tripi_gemini_stream_feed_delta(dc->st, delta, dc->tx);
}

static int gem_pump_sse(TriPiHttpConn *conn,
                        TriPiPromptExecHandle *eh,
                        const char *model_version,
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

    TriPiGeminiStream st;
    tripi_gemini_stream_init(&st, model_version);
    GemPumpDeltaCtx dctx = { .st = &st, .tx = &tx };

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
            int n_drained = tripi_prompt_exec_drain(eh, gem_pump_delta_cb, &dctx);
            if (n_drained > 0) {
                continue;
            } else if (n_drained < 0) {
                stream_done = true;
                char werr[256] = {0};
                int wrc = tripi_prompt_exec_wait_completion(eh, out_comp, werr, sizeof(werr));
                if (wrc != 0) {
                    (void)tripi_gemini_stream_error(
                        &st, 500, TRIPI_GEMINI_STATUS_INTERNAL,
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
                (void)tripi_gemini_stream_finish(&st,
                                                 tripi_gemini_finish_reason(out_comp),
                                                 out_comp->prompt_tokens,
                                                 out_comp->cached_tokens,
                                                 out_comp->completion_tokens,
                                                 &tx);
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

    tripi_gemini_stream_free(&st);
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

void tripi_gemini_ctx_init(TriPiGeminiContext *ctx,
                           const TriPiHttpTransport *tp,
                           const TriPiHttpLimits *limits_opt,
                           const TriPiGeminiBackend *backend,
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

void tripi_gemini_ctx_destroy(TriPiGeminiContext *ctx) {
    if (!ctx) return;
    memset(ctx, 0, sizeof(*ctx));
}

static uint64_t gem_next_seq(TriPiGeminiContext *ctx) {
    if (ctx && ctx->backend.next_req_seq) {
        return ctx->backend.next_req_seq(ctx->backend_user);
    }
    return __atomic_add_fetch(&ctx->seq_counter, 1ULL, __ATOMIC_RELAXED);
}

int tripi_gemini_handle_request(TriPiGeminiContext *ctx,
                                TriPiHttpConn *conn,
                                const TriPiGeminiHeaders *hdrs,
                                const char *path,
                                const char *query,
                                bool query_truncated,
                                const char *body,
                                size_t body_len) {
    if (!ctx || !conn || !path) return -1;

    /* 1. Parse /v1beta/models/{model}:{action} */
    TriPiGeminiRoute route;
    TriPiGeminiError gerr;
    memset(&route, 0, sizeof(route));
    memset(&gerr, 0, sizeof(gerr));
    if (tripi_gemini_parse_path(path, &route, &gerr) != 0) {
        (void)tripi_gemini_send_error(conn, gerr.http_status, gerr.status, gerr.message, 0);
        return 0;
    }

    /* 2. STRICTLY reject API keys in URL query strings pre-dispatch! */
    bool alt_sse = false;
    if (tripi_gemini_validate_query(query, query_truncated, route.action, &alt_sse, &gerr) != 0) {
        (void)tripi_gemini_send_error(conn, gerr.http_status, gerr.status, gerr.message, 0);
        return 0;
    }
    (void)alt_sse;

    /* 3. Validate normalized credential headers (x-goog-api-key / Authorization: Bearer) */
    if (tripi_gemini_validate_headers(hdrs, &gerr) != 0) {
        (void)tripi_gemini_send_error(conn, gerr.http_status, gerr.status, gerr.message, 0);
        return 0;
    }

    /* 4. Pre-dispatch H2 Auth/Authz when configured */
    TriPiAuthPrincipal principal;
    memset(&principal, 0, sizeof(principal));
    if (ctx->backend.auth) {
        TriPiHttpAuthzDecision dec;
        memset(&dec, 0, sizeof(dec));
        if (tripi_auth_authorize_extracted(ctx->backend.auth, "POST", path, body_len,
                                           &hdrs->auth_ext, NULL, &principal, &dec) != 0) {
            int st = dec.status > 0 ? dec.status : 401;
            (void)tripi_gemini_send_error(conn, st, tripi_gemini_status_for_http(st),
                                          dec.message ? dec.message : "unauthenticated",
                                          dec.retry_after_s);
            return 0;
        }
    }

    /* 5. Validate & translate Gemini JSON request body */
    TriPiGeminiRequest greq;
    memset(&greq, 0, sizeof(greq));
    if (tripi_gemini_translate_request(route.model, route.action, body, body_len,
                                       NULL, &greq, &gerr) != 0) {
        (void)tripi_gemini_send_error(conn, gerr.http_status, gerr.status, gerr.message, 0);
        return 0;
    }

    /* 6. Resolve model context */
    if (!ctx->backend.resolve_model) {
        tripi_gemini_request_free(&greq);
        (void)tripi_gemini_send_error(conn, 500, TRIPI_GEMINI_STATUS_INTERNAL,
                                      "Gemini backend missing resolve_model", 0);
        return -1;
    }
    TriPiPromptModelCtx model_ctx;
    tripi_prompt_model_ctx_init(&model_ctx);
    TriPiGenParams default_gp;
    memset(&default_gp, 0, sizeof(default_gp));
    default_gp.max_new        = 1024;
    default_gp.temperature    = 1.0f;
    default_gp.top_k          = 40;
    default_gp.top_p          = 0.95f;
    default_gp.repeat_penalty = 1.0f;

    if (ctx->backend.resolve_model(ctx->backend_user, route.model, &model_ctx, &default_gp, &gerr) != 0) {
        int st = gerr.http_status > 0 ? gerr.http_status : 404;
        TriPiGeminiStatus gs = (gerr.status != TRIPI_GEMINI_STATUS_OK)
                             ? gerr.status : tripi_gemini_status_for_http(st);
        tripi_gemini_request_free(&greq);
        (void)tripi_gemini_send_error(conn, st, gs,
                                      gerr.message[0] ? gerr.message : "model not found", 0);
        return 0;
    }

    /* Merge resolved model defaults for any generationConfig fields omitted by caller */
    TriPiGenParams eff_gp = default_gp;
    if (greq.has_max_output_tokens) eff_gp.max_new     = greq.gp.max_new;
    if (greq.has_temperature)       eff_gp.temperature = greq.gp.temperature;
    if (greq.has_top_p)             eff_gp.top_p       = greq.gp.top_p;
    if (greq.has_top_k)             eff_gp.top_k       = greq.gp.top_k;
    if (greq.has_seed)              eff_gp.seed        = greq.gp.seed;
    greq.gp                 = eff_gp;
    greq.prompt_req.max_new = eff_gp.max_new;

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
            tripi_gemini_request_free(&greq);
            int st = (thttp >= 400 && thttp <= 599) ? thttp : 400;
            (void)tripi_gemini_send_error(conn, st, tripi_gemini_status_for_http(st),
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
        greq.prompt_req.tenant_id = eff_tenant;
        (void)tripi_req_opts_set_tenant_id(&greq.req_opts, eff_tenant);
    }
    if (hdrs->has_request_id) {
        (void)tripi_req_opts_set_request_id(&greq.req_opts, hdrs->request_id);
    }
    if (ctx->backend.prefix_cache) {
        greq.prompt_req.prefix_cache = ctx->backend.prefix_cache;
    }

    /* 7A. :countTokens -> P1 tripi_prompt_count_only (enforces RPM/concurrency quota, 0 TPM) */
    if (route.action == TRIPI_GEMINI_ACTION_COUNT_TOKENS) {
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
                TriPiGeminiStatus qgs = (qst == 429)
                                      ? TRIPI_GEMINI_STATUS_RESOURCE_EXHAUSTED
                                      : tripi_gemini_status_for_http(qst);
                if (ctx->backend.release_model) ctx->backend.release_model(ctx->backend_user, &model_ctx);
                tripi_gemini_request_free(&greq);
                (void)tripi_gemini_send_error(conn, qst, qgs,
                                              qres.message[0] ? qres.message : "rate limit exceeded",
                                              qres.retry_after_s);
                return 0;
            }
            count_quota_acquired = true;
        }
        TriPiPromptCountResult cres;
        char perr[256] = {0};
        int crc = tripi_prompt_count_only(&model_ctx, &greq.prompt_req,
                                          TRIPI_COUNT_DYNAMIC_STATIC_ONLY,
                                          &cres, perr, sizeof(perr));
        if (count_quota_acquired) (void)tripi_auth_quota_release(&count_lease);
        if (ctx->backend.release_model) ctx->backend.release_model(ctx->backend_user, &model_ctx);
        tripi_gemini_request_free(&greq);

        if (crc != 0) {
            (void)tripi_gemini_send_error(conn, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                                          perr[0] ? perr : "failed to count tokens", 0);
            return 0;
        }
        if (ctx->backend.on_count_only) {
            ctx->backend.on_count_only(ctx->backend_user, &cres);
        }
        TriPiJsonBuf jb;
        tripi_jb_init(&jb, 64u);
        if (!jb.buf) {
            (void)tripi_gemini_send_error(conn, 500, TRIPI_GEMINI_STATUS_INTERNAL, "out of memory", 0);
            return -1;
        }
        (void)tripi_gemini_format_count_tokens_response(&jb, cres.prompt_tokens);
        int s_rc = tripi_http_conn_send_json(conn, 200, "OK", jb.buf, jb.len);
        tripi_jb_free(&jb);
        return (s_rc == TRIPI_HTTP_SEND_OK) ? 0 : -1;
    }

    /* 7B. :generateContent or :streamGenerateContent -> P1 prepare + H2 quota lease + execute */
    if (!ctx->backend.exec_ops) {
        if (ctx->backend.release_model) ctx->backend.release_model(ctx->backend_user, &model_ctx);
        tripi_gemini_request_free(&greq);
        (void)tripi_gemini_send_error(conn, 500, TRIPI_GEMINI_STATUS_INTERNAL,
                                      "Gemini backend missing exec_ops", 0);
        return -1;
    }

    TriPiPromptPrepared prep;
    char perr[256] = {0};
    if (tripi_prompt_prepare(&model_ctx, &greq.prompt_req, &prep, perr, sizeof(perr)) != 0) {
        if (ctx->backend.release_model) ctx->backend.release_model(ctx->backend_user, &model_ctx);
        tripi_gemini_request_free(&greq);
        (void)tripi_gemini_send_error(conn, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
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
            TriPiGeminiStatus qgs = (qst == 429)
                                  ? TRIPI_GEMINI_STATUS_RESOURCE_EXHAUSTED
                                  : tripi_gemini_status_for_http(qst);
            tripi_prompt_prepared_free(&prep);
            if (ctx->backend.release_model) ctx->backend.release_model(ctx->backend_user, &model_ctx);
            tripi_gemini_request_free(&greq);
            (void)tripi_gemini_send_error(conn, qst, qgs,
                                          qres.message[0] ? qres.message : "rate limit exceeded",
                                          qres.retry_after_s);
            return 0;
        }
        quota_acquired = true;
    }

    (void)tripi_prompt_apply_to_req_opts(&prep, &greq.req_opts);

    bool is_stream = (route.action == TRIPI_GEMINI_ACTION_STREAM_GENERATE);
    uint64_t req_seq = gem_next_seq(ctx);

    TriPiPromptExecHandle *eh = NULL;
    char serr[256] = {0};
    if (tripi_prompt_exec_submit(ctx->backend.exec_ops, ctx->backend.exec_ops_user,
                                 &model_ctx, &prep, &greq.gp, &greq.req_opts,
                                 is_stream, req_seq, &eh, serr, sizeof(serr)) != 0) {
        if (quota_acquired) {
            (void)tripi_auth_quota_reconcile(&quota_lease, 0ULL, 0ULL);
            (void)tripi_auth_quota_release(&quota_lease);
        }
        tripi_prompt_prepared_free(&prep);
        if (ctx->backend.release_model) ctx->backend.release_model(ctx->backend_user, &model_ctx);
        tripi_gemini_request_free(&greq);
        (void)tripi_gemini_send_error(conn, 503, TRIPI_GEMINI_STATUS_UNAVAILABLE,
                                      serr[0] ? serr : "execution submission failed", 1);
        return 0;
    }

    const char *eff_model = model_ctx.model_id[0] ? model_ctx.model_id : route.model;
    tripi_prompt_prepared_free(&prep);

    TriPiPromptCompletionResult comp;
    memset(&comp, 0, sizeof(comp));
    int rc = 0;

    if (is_stream) {
        rc = gem_pump_sse(conn, eh, eff_model, &comp);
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
            (void)tripi_gemini_send_error(conn, 500, TRIPI_GEMINI_STATUS_INTERNAL,
                                          werr[0] ? werr : "inference generation failed", 0);
            rc = -1;
        } else {
            TriPiJsonBuf jb;
            tripi_jb_init(&jb, 512u);
            if (!jb.buf) {
                (void)tripi_gemini_send_error(conn, 500, TRIPI_GEMINI_STATUS_INTERNAL, "out of memory", 0);
                rc = -1;
            } else {
                (void)tripi_gemini_format_generate_response(&jb, eff_model, &comp);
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
    tripi_gemini_request_free(&greq);
    return rc;
}

static void route_gemini_models(TriPiHttpConn *conn, const TriPiHttpReq *req, void *user) {
    TriPiGeminiContext *ctx = (TriPiGeminiContext *)user;
    if (!ctx || !conn || !req) return;

    TriPiGeminiHeaders hdrs;
    memset(&hdrs, 0, sizeof(hdrs));
    TriPiGeminiError gerr;
    memset(&gerr, 0, sizeof(gerr));

    int hrc = 0;
    if (ctx->backend.header_hook) {
        hrc = ctx->backend.header_hook(req, &hdrs, ctx->backend.header_hook_user);
        if (hrc != 0) {
            (void)tripi_gemini_send_error(conn, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                                          "invalid Gemini request headers", 0);
            return;
        }
    } else {
        hrc = tripi_gemini_headers_from_http_req(req, NULL, &hdrs, &gerr);
        if (hrc != 0) {
            (void)tripi_gemini_send_error(conn, gerr.http_status, gerr.status, gerr.message, 0);
            return;
        }
    }

    (void)tripi_gemini_handle_request(ctx, conn, &hdrs, req->path, req->query,
                                      req->query_truncated, req->body, req->body_len);
}

int tripi_gemini_register_routes(TriPiHttpRouter *router, TriPiGeminiContext *ctx) {
    if (!router || !ctx) return -1;
    return tripi_http_router_add_conn(router, "POST", "/v1beta/models/", true,
                                      TRIPI_HTTP_ROUTE_INFERENCE,
                                      route_gemini_models, ctx);
}

/* ============================================================================
 * Full-Wire HTTP/1.1 Socket Dispatcher (Preserves x-goog-api-key + URL Safety)
 * ============================================================================ */

static int gem_read_exact_socket(int fd, uint8_t *buf, size_t need, int timeout_ms) {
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

int tripi_gemini_dispatch_fd(TriPiGeminiContext *ctx, int fd) {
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
    char query[512];
    query[0] = '\0';
    double deadline = tripi_mono_sec() + (double)conn.limits.header_timeout_ms * 1e-3;
    int rc = -1;

    while (hdr_end < 0) {
        if (raw_len >= max_hdr) {
            (void)tripi_gemini_send_error(&conn, 431, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                                          "HTTP headers exceed limit", 0);
            goto cleanup;
        }
        double rem = deadline - tripi_mono_sec();
        if (rem <= 0.0) {
            (void)tripi_gemini_send_error(&conn, 408, TRIPI_GEMINI_STATUS_DEADLINE_EXCEEDED,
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

    TriPiHttpParser parser;
    tripi_http_parser_init(&parser, max_hdr);
    size_t consumed = 0u;
    TriPiHttpParseResult pres = tripi_http_parser_feed(&parser, raw, (size_t)hdr_end, &consumed);
    if (pres != TRIPI_HTTP_PARSE_HEADERS_OK) {
        int st = parser.err_status > 0 ? parser.err_status : 400;
        (void)tripi_gemini_send_error(&conn, st, tripi_gemini_status_for_http(st),
                                      parser.err_msg[0] ? parser.err_msg : "malformed HTTP request", 0);
        tripi_http_parser_free(&parser);
        rc = 0;
        goto cleanup;
    }

    char method[16];
    char path[512];
    snprintf(method, sizeof(method), "%s", parser.req.method);
    snprintf(path, sizeof(path), "%s", parser.req.path);
    snprintf(query, sizeof(query), "%s", parser.req.query);
    bool query_truncated  = parser.req.query_truncated;
    size_t content_length = parser.req.content_length;
    bool chunked          = parser.req.transfer_encoding_chunked;
    if (parser.req.request_id[0]) {
        snprintf(conn.req.request_id, sizeof(conn.req.request_id), "%s", parser.req.request_id);
        conn.req.request_id_from_client = parser.req.request_id_from_client;
    }
    tripi_http_parser_free(&parser);

    if (strcmp(method, "POST") != 0) {
        (void)tripi_gemini_send_error(&conn, 405, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                                      "only POST is allowed on Gemini v1beta endpoints", 0);
        rc = 0;
        goto cleanup;
    }
    if (chunked) {
        (void)tripi_gemini_send_error(&conn, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                                      "chunked transfer encoding requires Content-Length on direct dispatch", 0);
        rc = 0;
        goto cleanup;
    }

    /* Pre-body route + query-key leak check + header/auth validation */
    TriPiGeminiRoute route;
    TriPiGeminiError gerr;
    memset(&route, 0, sizeof(route));
    memset(&gerr, 0, sizeof(gerr));
    if (tripi_gemini_parse_path(path, &route, &gerr) != 0) {
        (void)tripi_gemini_send_error(&conn, gerr.http_status, gerr.status, gerr.message, 0);
        rc = 0;
        goto cleanup;
    }
    bool alt_sse = false;
    if (tripi_gemini_validate_query(query, query_truncated, route.action, &alt_sse, &gerr) != 0) {
        (void)tripi_gemini_send_error(&conn, gerr.http_status, gerr.status, gerr.message, 0);
        gem_secure_zero(query, sizeof(query));
        rc = 0;
        goto cleanup;
    }

    TriPiGeminiHeaders hdrs;
    memset(&hdrs, 0, sizeof(hdrs));
    if (tripi_gemini_parse_header_block((const char *)raw, (size_t)hdr_end, &hdrs, &gerr) != 0 ||
        tripi_gemini_validate_headers(&hdrs, &gerr) != 0) {
        (void)tripi_gemini_send_error(&conn, gerr.http_status, gerr.status, gerr.message, 0);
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
            (void)tripi_gemini_send_error(&conn, st, tripi_gemini_status_for_http(st),
                                          dec.message ? dec.message : "unauthenticated",
                                          dec.retry_after_s);
            rc = 0;
            goto cleanup;
        }
    }

    if (content_length > max_body) {
        (void)tripi_gemini_send_error(&conn, 413, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                                      "request body exceeds server limit", 0);
        rc = 0;
        goto cleanup;
    }

    char *body = (char *)malloc(content_length + 1u);
    if (!body) {
        (void)tripi_gemini_send_error(&conn, 500, TRIPI_GEMINI_STATUS_INTERNAL, "out of memory", 0);
        goto cleanup;
    }
    size_t already = raw_len - (size_t)hdr_end;
    if (already > content_length) already = content_length;
    if (already > 0u) memcpy(body, raw + hdr_end, already);
    if (already < content_length) {
        int br = gem_read_exact_socket(fd, (uint8_t *)(body + already),
                                       content_length - already,
                                       conn.limits.body_timeout_ms);
        if (br != 0) {
            free(body);
            (void)tripi_gemini_send_error(&conn, br == -2 ? 408 : 400,
                                          br == -2 ? TRIPI_GEMINI_STATUS_DEADLINE_EXCEEDED
                                                   : TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                                          br == -2 ? "body read timeout" : "incomplete request body", 0);
            goto cleanup;
        }
    }
    body[content_length] = '\0';

    /* Wipe raw header bytes containing any plaintext x-goog-api-key / Bearer secret */
    gem_secure_zero(raw, raw_len);

    rc = tripi_gemini_handle_request(ctx, &conn, &hdrs, path, query, query_truncated,
                                     body, content_length);
    gem_secure_zero(query, sizeof(query));
    free(body);

cleanup:
    gem_secure_zero(query, sizeof(query));
    gem_secure_zero(raw, raw_len);
    free(raw);
    tripi_http_conn_destroy(&conn);
    return rc;
}
