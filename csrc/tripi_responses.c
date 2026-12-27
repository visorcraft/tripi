/*
 * tripi_responses.c - OpenAI Responses API (/v1/responses) Handler, Translator,
 *                     Non-Streaming Formatter, Ordered SSE Emitter, and P6
 *                     Tenant-Owned Continuation Store Integration (P5 + P6).
 *
 * Pure C11, server-only, zero abort()/exit().
 */
#define _GNU_SOURCE

#include "tripi_responses.h"

#include <ctype.h>
#include <errno.h>
#include <math.h>
#include <poll.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <time.h>
#include <unistd.h>

#include "tripi_time.h"
#include "tripi_tools.h"

/* ============================================================================
 * Internal Utilities & OpenAI Error Builders
 * ============================================================================ */

static void resp_set_err(TriPiResponsesError *err,
                         int http_status,
                         const char *type,
                         const char *code,
                         const char *param,
                         const char *fmt, ...) {
    if (!err) return;
    memset(err, 0, sizeof(*err));
    err->http_status = http_status;
    snprintf(err->type, sizeof(err->type), "%s", type ? type : "invalid_request_error");
    if (code && code[0]) snprintf(err->code, sizeof(err->code), "%s", code);
    if (param && param[0]) snprintf(err->param, sizeof(err->param), "%s", param);
    if (fmt) {
        va_list ap;
        va_start(ap, fmt);
        (void)vsnprintf(err->message, sizeof(err->message), fmt, ap);
        va_end(ap);
    }
}

const char *tripi_responses_status_str(TriPiRespStatus status) {
    switch (status) {
        case TRIPI_RESP_STATUS_IN_PROGRESS: return "in_progress";
        case TRIPI_RESP_STATUS_COMPLETED:   return "completed";
        case TRIPI_RESP_STATUS_INCOMPLETE:  return "incomplete";
        case TRIPI_RESP_STATUS_FAILED:      return "failed";
        case TRIPI_RESP_STATUS_CANCELLED:   return "cancelled";
        default:                            return "failed";
    }
}

void tripi_responses_format_error(TriPiJsonBuf *jb, const TriPiResponsesError *err) {
    if (!jb) return;
    const char *type = (err && err->type[0]) ? err->type : "invalid_request_error";
    const char *code = (err && err->code[0]) ? err->code : NULL;
    const char *param = (err && err->param[0]) ? err->param : NULL;
    const char *msg = (err && err->message[0]) ? err->message : "invalid request";
    tripi_format_error(jb, type, code, param, msg);
}

static const char *http_status_text(int status) {
    switch (status) {
        case 200: return "OK";
        case 400: return "Bad Request";
        case 401: return "Unauthorized";
        case 403: return "Forbidden";
        case 404: return "Not Found";
        case 408: return "Request Timeout";
        case 409: return "Conflict";
        case 413: return "Payload Too Large";
        case 429: return "Too Many Requests";
        case 500: return "Internal Server Error";
        case 503: return "Service Unavailable";
        default:  return "Error";
    }
}

static void resp_send_err_ex(TriPiHttpConn *conn, const TriPiResponsesError *err, int retry_after_s) {
    if (!conn || conn->headers_sent) return;
    int st = (err && err->http_status >= 400 && err->http_status <= 599) ? err->http_status : 400;
    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 256u);
    if (!jb.buf) {
        (void)tripi_http_conn_send_openai_error(conn, 500, "Internal Server Error", "out of memory");
        return;
    }
    tripi_responses_format_error(&jb, err);
    char extra[64];
    extra[0] = '\0';
    if (retry_after_s > 0) {
        snprintf(extra, sizeof(extra), "Retry-After: %d\r\n", retry_after_s);
    }
    if (jb.buf) {
        (void)tripi_http_conn_send_json_ex(conn, st, http_status_text(st),
                                           extra[0] ? extra : NULL, jb.buf, jb.len);
    }
    tripi_jb_free(&jb);
}

static void resp_send_err(TriPiHttpConn *conn, const TriPiResponsesError *err) {
    resp_send_err_ex(conn, err, 0);
}

static char *resp_dup_n(const char *s, size_t len) {
    char *out = (char *)malloc(len + 1u);
    if (!out) return NULL;
    if (len > 0u && s) memcpy(out, s, len);
    out[len] = '\0';
    return out;
}

static TriPiJson *resp_json_clone(const TriPiJson *node) {
    if (!node) return NULL;
    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 256u);
    if (!jb.buf) return NULL;
    tripi_jb_json(&jb, node);
    TriPiJson *copy = jb.buf ? tripi_json_parse(jb.buf, jb.len) : NULL;
    tripi_jb_free(&jb);
    return copy;
}

static bool json_str_valid_clean(const TriPiJson *j, const char **out_s, size_t *out_len) {
    if (!j || j->type != TRIPI_JSON_STRING || !j->v.str.s) return false;
    if (tripi_json_str_has_nul(j)) return false;
    if (out_s) *out_s = j->v.str.s;
    if (out_len) *out_len = j->v.str.len;
    return true;
}

/* Recursively reject duplicate object keys and embedded NULs in strings. */
static bool json_tree_strict_check(const TriPiJson *j, int depth,
                                   char *bad_key, size_t bad_cap,
                                   bool *out_dup_key, bool *out_nul_str) {
    if (!j || depth > 64) return true;
    if (j->type == TRIPI_JSON_STRING) {
        if (tripi_json_str_has_nul(j)) {
            if (out_nul_str) *out_nul_str = true;
            return false;
        }
        return true;
    }
    if (j->type == TRIPI_JSON_ARRAY) {
        for (size_t i = 0; i < j->v.arr.len; i++) {
            if (!json_tree_strict_check(j->v.arr.items[i], depth + 1,
                                        bad_key, bad_cap, out_dup_key, out_nul_str)) {
                return false;
            }
        }
        return true;
    }
    if (j->type == TRIPI_JSON_OBJECT) {
        for (size_t i = 0; i < j->v.obj.len; i++) {
            const char *ki = j->v.obj.keys[i];
            for (size_t k = i + 1u; k < j->v.obj.len; k++) {
                if (ki && j->v.obj.keys[k] && strcmp(ki, j->v.obj.keys[k]) == 0) {
                    if (out_dup_key) *out_dup_key = true;
                    if (bad_key && bad_cap > 0u) snprintf(bad_key, bad_cap, "%s", ki);
                    return false;
                }
            }
            if (!json_tree_strict_check(j->v.obj.vals[i], depth + 1,
                                        bad_key, bad_cap, out_dup_key, out_nul_str)) {
                return false;
            }
        }
    }
    return true;
}

static bool is_hosted_builtin_tool(const char *t) {
    if (!t) return false;
    return strcmp(t, "file_search") == 0 ||
           strcmp(t, "web_search") == 0 ||
           strcmp(t, "web_search_preview") == 0 ||
           strcmp(t, "web_search_preview_2025_03_11") == 0 ||
           strcmp(t, "code_interpreter") == 0 ||
           strcmp(t, "computer_use_preview") == 0 ||
           strcmp(t, "image_generation") == 0 ||
           strcmp(t, "mcp") == 0 ||
           strcmp(t, "local_shell") == 0;
}

static bool is_valid_reasoning_effort(const char *s) {
    if (!s) return false;
    return strcmp(s, "none") == 0 ||
           strcmp(s, "minimal") == 0 ||
           strcmp(s, "low") == 0 ||
           strcmp(s, "medium") == 0 ||
           strcmp(s, "high") == 0 ||
           strcmp(s, "xhigh") == 0;
}

static bool is_valid_reasoning_summary(const char *s) {
    if (!s) return false;
    return strcmp(s, "auto") == 0 ||
           strcmp(s, "concise") == 0 ||
           strcmp(s, "detailed") == 0;
}

/* ============================================================================
 * Config Digest Computation (P6 Model/Config Binding)
 * ============================================================================ */

static void sha_len_str(TriPiSha256 *sha, const char *s) {
    size_t n = s ? strlen(s) : 0u;
    uint64_t ln = (uint64_t)n;
    tripi_sha256_update(sha, &ln, sizeof(ln));
    if (n > 0u) tripi_sha256_update(sha, s, n);
}

int tripi_responses_compute_config_digest(const TriPiPromptModelCtx *model,
                                          const char *extra_digest_opt,
                                          char out_hex[TRIPI_SHA256_HEX]) {
    if (!model || !out_hex) return -1;
    TriPiSha256 sha;
    tripi_sha256_init(&sha);
    static const char tag[] = "tripi_responses_cfg_v1";
    tripi_sha256_update(&sha, tag, sizeof(tag) - 1u);
    sha_len_str(&sha, model->model_id);
    sha_len_str(&sha, model->model_namespace);
    sha_len_str(&sha, model->model_fp);
    sha_len_str(&sha, model->tok_fp);
    sha_len_str(&sha, model->arch);
    sha_len_str(&sha, model->template_override[0] ? model->template_override : model->default_template);
    uint32_t params[4] = {
        (uint32_t)model->family,
        (uint32_t)model->vocab,
        (uint32_t)model->tmax,
        (uint32_t)model->default_tool_parser
    };
    tripi_sha256_update(&sha, params, sizeof(params));
    sha_len_str(&sha, extra_digest_opt ? extra_digest_opt : "");
    uint8_t dig[TRIPI_SHA256_BYTES];
    tripi_sha256_final(&sha, dig);
    tripi_sha256_hex(dig, out_hex);
    return 0;
}

/* ============================================================================
 * Request Parsing, Translation & Explicit Unsupported Rejection (POST /v1/responses)
 * ============================================================================ */

typedef struct {
    char *id;
    char *name;
    char *arguments;
} PendingToolCall;

typedef struct {
    char            *role;
    char            *content_json; /* serialized JSON value (string or parts array) */
    char            *tool_call_id;
    char            *tool_name;
    PendingToolCall *tool_calls;
    size_t           n_tool_calls;
} BuiltMsg;

static void built_msg_free(BuiltMsg *m) {
    if (!m) return;
    free(m->role);
    free(m->content_json);
    free(m->tool_call_id);
    free(m->tool_name);
    for (size_t i = 0; i < m->n_tool_calls; i++) {
        free(m->tool_calls[i].id);
        free(m->tool_calls[i].name);
        free(m->tool_calls[i].arguments);
    }
    free(m->tool_calls);
    memset(m, 0, sizeof(*m));
}

static void built_msgs_free(BuiltMsg *arr, size_t n) {
    if (!arr) return;
    for (size_t i = 0; i < n; i++) built_msg_free(&arr[i]);
    free(arr);
}

static int built_msgs_push(BuiltMsg **arr, size_t *n, size_t *cap, const BuiltMsg *src) {
    if (*n == *cap) {
        size_t ncap = *cap ? *cap * 2u : 8u;
        BuiltMsg *na = (BuiltMsg *)realloc(*arr, ncap * sizeof(BuiltMsg));
        if (!na) return -1;
        *arr = na;
        *cap = ncap;
    }
    (*arr)[(*n)++] = *src;
    return 0;
}

static const char *lookup_tool_name_in_built(const BuiltMsg *msgs, size_t n, const char *call_id) {
    if (!call_id || !call_id[0]) return NULL;
    for (size_t i = n; i > 0u; i--) {
        const BuiltMsg *m = &msgs[i - 1u];
        for (size_t k = 0; k < m->n_tool_calls; k++) {
            if (m->tool_calls[k].id && strcmp(m->tool_calls[k].id, call_id) == 0) {
                return m->tool_calls[k].name;
            }
        }
    }
    return NULL;
}

static int parse_message_content(const TriPiJson *jc,
                                 const char *role,
                                 bool *io_has_inline_media,
                                 char **out_content_json,
                                 TriPiResponsesError *err) {
    *out_content_json = NULL;
    if (!jc || jc->type == TRIPI_JSON_NULL) {
        *out_content_json = resp_dup_n("\"\"", 2u);
        return *out_content_json ? 0 : -1;
    }
    if (jc->type == TRIPI_JSON_STRING) {
        const char *s = NULL;
        size_t slen = 0u;
        if (!json_str_valid_clean(jc, &s, &slen)) {
            resp_set_err(err, 400, "invalid_request_error", "invalid_value", "input",
                         "message content contains embedded NUL byte");
            return -1;
        }
        TriPiJsonBuf jb;
        tripi_jb_init(&jb, slen + 16u);
        if (!jb.buf) return -1;
        tripi_jb_str(&jb, s, slen);
        *out_content_json = jb.buf;
        return jb.buf ? 0 : -1;
    }
    if (jc->type != TRIPI_JSON_ARRAY) {
        resp_set_err(err, 400, "invalid_request_error", "invalid_type", "input",
                     "message 'content' must be a string or array of content parts");
        return -1;
    }

    /* Check if parts are purely text/refusal or include inline images */
    bool has_media = false;
    for (size_t i = 0; i < jc->v.arr.len; i++) {
        const TriPiJson *p = jc->v.arr.items[i];
        if (!p || p->type != TRIPI_JSON_OBJECT) {
            resp_set_err(err, 400, "invalid_request_error", "invalid_type", "input",
                         "each message content part must be a JSON object");
            return -1;
        }
        const char *ptype = tripi_json_get_str(p, "type", NULL);
        if (!ptype || !ptype[0]) {
            resp_set_err(err, 400, "invalid_request_error", "missing_required_parameter", "input",
                         "content part missing 'type'");
            return -1;
        }
        if (strcmp(ptype, "input_image") == 0 || strcmp(ptype, "image_url") == 0) {
            if (strcmp(role, "user") != 0) {
                resp_set_err(err, 400, "invalid_request_error", "invalid_value", "input",
                             "input_image parts are only allowed on user messages");
                return -1;
            }
            const TriPiJson *jfid = tripi_json_get(p, "file_id");
            if (jfid && jfid->type != TRIPI_JSON_NULL) {
                resp_set_err(err, 400, "invalid_request_error", "unsupported_media_source", "input",
                             "input_image with file_id is not supported; pass an inline data: base64 image_url");
                return -1;
            }
            const TriPiJson *jurl = tripi_json_get(p, "image_url");
            const char *url_s = NULL;
            size_t url_len = 0u;
            if (jurl && jurl->type == TRIPI_JSON_OBJECT) {
                jurl = tripi_json_get(jurl, "url");
            }
            if (!json_str_valid_clean(jurl, &url_s, &url_len) || url_len == 0u) {
                resp_set_err(err, 400, "invalid_request_error", "invalid_value", "input",
                             "input_image requires a non-empty data: image_url string");
                return -1;
            }
            /* Strictly reject remote http(s) URLs (requires D6 guarded remote media) */
            if (url_len < 5u || strncasecmp(url_s, "data:", 5u) != 0) {
                resp_set_err(err, 400, "invalid_request_error", "unsupported_media_source", "input",
                             "remote image URLs are not supported without guarded remote media fetch (D6); use a data: base64 URI");
                return -1;
            }
            has_media = true;
        } else if (strcmp(ptype, "input_file") == 0 || strcmp(ptype, "input_audio") == 0 ||
                   strcmp(ptype, "file") == 0 || strcmp(ptype, "audio") == 0) {
            resp_set_err(err, 400, "invalid_request_error", "unsupported_content_type", "input",
                         "content part type '%s' is not supported", ptype);
            return -1;
        } else if (strcmp(ptype, "input_text") == 0 || strcmp(ptype, "output_text") == 0 ||
                   strcmp(ptype, "text") == 0) {
            const TriPiJson *jt = tripi_json_get(p, "text");
            if (!json_str_valid_clean(jt, NULL, NULL)) {
                resp_set_err(err, 400, "invalid_request_error", "invalid_value", "input",
                             "content part '%s' requires a valid 'text' string", ptype);
                return -1;
            }
        } else if (strcmp(ptype, "refusal") == 0) {
            const TriPiJson *jr = tripi_json_get(p, "refusal");
            if (!json_str_valid_clean(jr, NULL, NULL)) {
                resp_set_err(err, 400, "invalid_request_error", "invalid_value", "input",
                             "content part 'refusal' requires a valid 'refusal' string");
                return -1;
            }
        } else {
            resp_set_err(err, 400, "invalid_request_error", "unsupported_content_type", "input",
                         "unsupported content part type '%s'", ptype);
            return -1;
        }
    }

    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 256u);
    if (!jb.buf) return -1;

    if (!has_media) {
        /* Flatten pure text parts into a single clean JSON string for exact P1 parity */
        TriPiJsonBuf txt;
        tripi_jb_init(&txt, 256u);
        if (!txt.buf) {
            tripi_jb_free(&jb);
            return -1;
        }
        for (size_t i = 0; i < jc->v.arr.len; i++) {
            const TriPiJson *p = jc->v.arr.items[i];
            const char *ptype = tripi_json_get_str(p, "type", "");
            const TriPiJson *jv = (strcmp(ptype, "refusal") == 0)
                                ? tripi_json_get(p, "refusal")
                                : tripi_json_get(p, "text");
            if (jv && jv->type == TRIPI_JSON_STRING && jv->v.str.len > 0u) {
                tripi_jb_raw(&txt, jv->v.str.s, jv->v.str.len);
            }
        }
        tripi_jb_str(&jb, txt.buf ? txt.buf : "", txt.buf ? txt.len : 0u);
        tripi_jb_free(&txt);
    } else {
        if (io_has_inline_media) *io_has_inline_media = true;
        tripi_jb_putc(&jb, '[');
        for (size_t i = 0; i < jc->v.arr.len; i++) {
            const TriPiJson *p = jc->v.arr.items[i];
            const char *ptype = tripi_json_get_str(p, "type", "");
            if (i > 0u) tripi_jb_putc(&jb, ',');
            if (strcmp(ptype, "input_image") == 0 || strcmp(ptype, "image_url") == 0) {
                const TriPiJson *jurl = tripi_json_get(p, "image_url");
                if (jurl && jurl->type == TRIPI_JSON_OBJECT) jurl = tripi_json_get(jurl, "url");
                tripi_jb_puts(&jb, "{\"type\":\"image_url\",\"image_url\":{\"url\":");
                tripi_jb_str(&jb, jurl->v.str.s, jurl->v.str.len);
                tripi_jb_puts(&jb, "}}");
            } else {
                const TriPiJson *jv = (strcmp(ptype, "refusal") == 0)
                                    ? tripi_json_get(p, "refusal")
                                    : tripi_json_get(p, "text");
                tripi_jb_puts(&jb, "{\"type\":\"text\",\"text\":");
                tripi_jb_str(&jb,
                             (jv && jv->type == TRIPI_JSON_STRING && jv->v.str.s) ? jv->v.str.s : "",
                             (jv && jv->type == TRIPI_JSON_STRING) ? jv->v.str.len : 0u);
                tripi_jb_putc(&jb, '}');
            }
        }
        tripi_jb_putc(&jb, ']');
    }

    if (!jb.buf) return -1;
    *out_content_json = jb.buf;
    return 0;
}

static int serialize_built_msgs(const BuiltMsg *msgs, size_t n_msgs, TriPiJson **out_j) {
    *out_j = NULL;
    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 512u);
    if (!jb.buf) return -1;
    tripi_jb_putc(&jb, '[');
    for (size_t i = 0; i < n_msgs; i++) {
        const BuiltMsg *m = &msgs[i];
        if (i > 0u) tripi_jb_putc(&jb, ',');
        tripi_jb_puts(&jb, "{\"role\":");
        tripi_jb_cstr(&jb, m->role ? m->role : "user");
        tripi_jb_puts(&jb, ",\"content\":");
        tripi_jb_puts(&jb, m->content_json ? m->content_json : "\"\"");
        if (m->tool_call_id && m->tool_call_id[0]) {
            tripi_jb_puts(&jb, ",\"tool_call_id\":");
            tripi_jb_cstr(&jb, m->tool_call_id);
        }
        if (m->tool_name && m->tool_name[0]) {
            tripi_jb_puts(&jb, ",\"name\":");
            tripi_jb_cstr(&jb, m->tool_name);
        }
        if (m->n_tool_calls > 0u) {
            tripi_jb_puts(&jb, ",\"tool_calls\":[");
            for (size_t k = 0; k < m->n_tool_calls; k++) {
                if (k > 0u) tripi_jb_putc(&jb, ',');
                tripi_jb_puts(&jb, "{\"id\":");
                tripi_jb_cstr(&jb, m->tool_calls[k].id);
                tripi_jb_puts(&jb, ",\"type\":\"function\",\"function\":{\"name\":");
                tripi_jb_cstr(&jb, m->tool_calls[k].name);
                tripi_jb_puts(&jb, ",\"arguments\":");
                tripi_jb_cstr(&jb, m->tool_calls[k].arguments);
                tripi_jb_puts(&jb, "}}");
            }
            tripi_jb_putc(&jb, ']');
        }
        tripi_jb_putc(&jb, '}');
    }
    tripi_jb_putc(&jb, ']');
    *out_j = jb.buf ? tripi_json_parse(jb.buf, jb.len) : NULL;
    tripi_jb_free(&jb);
    return *out_j ? 0 : -1;
}

static int parse_input_field(const TriPiJson *jinput,
                             bool *io_has_inline_media,
                             TriPiJson **out_delta_msgs,
                             TriPiResponsesError *err) {
    *out_delta_msgs = NULL;
    if (!jinput || jinput->type == TRIPI_JSON_NULL) {
        resp_set_err(err, 400, "invalid_request_error", "missing_required_parameter", "input",
                     "missing required parameter 'input'");
        return -1;
    }

    BuiltMsg *msgs = NULL;
    size_t n_msgs = 0u, cap_msgs = 0u;

    if (jinput->type == TRIPI_JSON_STRING) {
        const char *s = NULL;
        size_t slen = 0u;
        if (!json_str_valid_clean(jinput, &s, &slen)) {
            resp_set_err(err, 400, "invalid_request_error", "invalid_value", "input",
                         "'input' string contains embedded NUL byte");
            return -1;
        }
        TriPiJsonBuf cb;
        tripi_jb_init(&cb, slen + 16u);
        if (!cb.buf) return -1;
        tripi_jb_str(&cb, s, slen);
        BuiltMsg bm;
        memset(&bm, 0, sizeof(bm));
        bm.role         = strdup("user");
        bm.content_json = cb.buf;
        if (!bm.role || !bm.content_json || built_msgs_push(&msgs, &n_msgs, &cap_msgs, &bm) != 0) {
            built_msg_free(&bm);
            built_msgs_free(msgs, n_msgs);
            resp_set_err(err, 500, "server_error", "out_of_memory", NULL, "out of memory");
            return -1;
        }
    } else if (jinput->type == TRIPI_JSON_ARRAY) {
        if (jinput->v.arr.len == 0u) {
            resp_set_err(err, 400, "invalid_request_error", "invalid_value", "input",
                         "'input' array must not be empty");
            return -1;
        }
        if (jinput->v.arr.len > TRIPI_RESP_MAX_INPUT_ITEMS) {
            resp_set_err(err, 400, "invalid_request_error", "invalid_value", "input",
                         "'input' array exceeds maximum %u items", TRIPI_RESP_MAX_INPUT_ITEMS);
            return -1;
        }

        for (size_t i = 0; i < jinput->v.arr.len; i++) {
            const TriPiJson *it = jinput->v.arr.items[i];
            if (!it || it->type != TRIPI_JSON_OBJECT) {
                built_msgs_free(msgs, n_msgs);
                resp_set_err(err, 400, "invalid_request_error", "invalid_type", "input",
                             "each item in 'input' must be a JSON object");
                return -1;
            }
            const char *itype = tripi_json_get_str(it, "type", NULL);
            const char *role  = tripi_json_get_str(it, "role", NULL);

            if (!itype || strcmp(itype, "message") == 0) {
                if (!role || !role[0]) {
                    built_msgs_free(msgs, n_msgs);
                    resp_set_err(err, 400, "invalid_request_error", "missing_required_parameter", "input",
                                 "message input item requires 'role'");
                    return -1;
                }
                if (strcmp(role, "user") != 0 && strcmp(role, "assistant") != 0 &&
                    strcmp(role, "system") != 0 && strcmp(role, "developer") != 0) {
                    built_msgs_free(msgs, n_msgs);
                    resp_set_err(err, 400, "invalid_request_error", "invalid_value", "input",
                                 "unsupported message role '%s'", role);
                    return -1;
                }
                char *cjson = NULL;
                if (parse_message_content(tripi_json_get(it, "content"), role,
                                          io_has_inline_media, &cjson, err) != 0) {
                    built_msgs_free(msgs, n_msgs);
                    return -1;
                }
                BuiltMsg bm;
                memset(&bm, 0, sizeof(bm));
                bm.role         = strdup(role);
                bm.content_json = cjson;
                if (!bm.role || built_msgs_push(&msgs, &n_msgs, &cap_msgs, &bm) != 0) {
                    built_msg_free(&bm);
                    built_msgs_free(msgs, n_msgs);
                    resp_set_err(err, 500, "server_error", "out_of_memory", NULL, "out of memory");
                    return -1;
                }
            } else if (strcmp(itype, "function_call") == 0) {
                const char *call_id = NULL, *fn_name = NULL, *fn_args = NULL;
                size_t cid_len = 0u, fn_len = 0u, arg_len = 0u;
                if (!json_str_valid_clean(tripi_json_get(it, "call_id"), &call_id, &cid_len) || cid_len == 0u) {
                    built_msgs_free(msgs, n_msgs);
                    resp_set_err(err, 400, "invalid_request_error", "missing_required_parameter", "input",
                                 "function_call item requires non-empty string 'call_id'");
                    return -1;
                }
                if (!json_str_valid_clean(tripi_json_get(it, "name"), &fn_name, &fn_len) || fn_len == 0u) {
                    built_msgs_free(msgs, n_msgs);
                    resp_set_err(err, 400, "invalid_request_error", "missing_required_parameter", "input",
                                 "function_call item requires non-empty string 'name'");
                    return -1;
                }
                const TriPiJson *jargs = tripi_json_get(it, "arguments");
                if (!json_str_valid_clean(jargs, &fn_args, &arg_len)) {
                    built_msgs_free(msgs, n_msgs);
                    resp_set_err(err, 400, "invalid_request_error", "invalid_type", "input",
                                 "function_call item requires string 'arguments'");
                    return -1;
                }

                /* Coalesce onto immediately preceding assistant message (for parallel calls & P6 parity) */
                BuiltMsg *target = NULL;
                if (n_msgs > 0u && msgs[n_msgs - 1u].role &&
                    strcmp(msgs[n_msgs - 1u].role, "assistant") == 0) {
                    target = &msgs[n_msgs - 1u];
                } else {
                    BuiltMsg bm;
                    memset(&bm, 0, sizeof(bm));
                    bm.role         = strdup("assistant");
                    bm.content_json = resp_dup_n("\"\"", 2u);
                    if (!bm.role || !bm.content_json ||
                        built_msgs_push(&msgs, &n_msgs, &cap_msgs, &bm) != 0) {
                        built_msg_free(&bm);
                        built_msgs_free(msgs, n_msgs);
                        resp_set_err(err, 500, "server_error", "out_of_memory", NULL, "out of memory");
                        return -1;
                    }
                    target = &msgs[n_msgs - 1u];
                }

                PendingToolCall *ntc = (PendingToolCall *)realloc(
                    target->tool_calls, (target->n_tool_calls + 1u) * sizeof(PendingToolCall));
                if (!ntc) {
                    built_msgs_free(msgs, n_msgs);
                    resp_set_err(err, 500, "server_error", "out_of_memory", NULL, "out of memory");
                    return -1;
                }
                target->tool_calls = ntc;
                PendingToolCall *pc = &target->tool_calls[target->n_tool_calls];
                pc->id        = resp_dup_n(call_id, cid_len);
                pc->name      = resp_dup_n(fn_name, fn_len);
                pc->arguments = resp_dup_n(fn_args, arg_len);
                if (!pc->id || !pc->name || !pc->arguments) {
                    free(pc->id);
                    free(pc->name);
                    free(pc->arguments);
                    built_msgs_free(msgs, n_msgs);
                    resp_set_err(err, 500, "server_error", "out_of_memory", NULL, "out of memory");
                    return -1;
                }
                target->n_tool_calls++;
            } else if (strcmp(itype, "function_call_output") == 0) {
                const char *call_id = NULL;
                size_t cid_len = 0u;
                if (!json_str_valid_clean(tripi_json_get(it, "call_id"), &call_id, &cid_len) || cid_len == 0u) {
                    built_msgs_free(msgs, n_msgs);
                    resp_set_err(err, 400, "invalid_request_error", "missing_required_parameter", "input",
                                 "function_call_output item requires non-empty string 'call_id'");
                    return -1;
                }
                const TriPiJson *jout = tripi_json_get(it, "output");
                char *out_json_str = NULL;
                if (jout && jout->type == TRIPI_JSON_STRING) {
                    const char *os = NULL;
                    size_t olen = 0u;
                    if (!json_str_valid_clean(jout, &os, &olen)) {
                        built_msgs_free(msgs, n_msgs);
                        resp_set_err(err, 400, "invalid_request_error", "invalid_value", "input",
                                     "function_call_output 'output' contains embedded NUL byte");
                        return -1;
                    }
                    TriPiJsonBuf ob;
                    tripi_jb_init(&ob, olen + 16u);
                    if (!ob.buf) {
                        built_msgs_free(msgs, n_msgs);
                        resp_set_err(err, 500, "server_error", "out_of_memory", NULL, "out of memory");
                        return -1;
                    }
                    tripi_jb_str(&ob, os, olen);
                    out_json_str = ob.buf;
                } else if (jout && jout->type == TRIPI_JSON_ARRAY) {
                    /* Text-only parts array inside function_call_output */
                    TriPiJsonBuf txt;
                    tripi_jb_init(&txt, 128u);
                    if (!txt.buf) {
                        built_msgs_free(msgs, n_msgs);
                        resp_set_err(err, 500, "server_error", "out_of_memory", NULL, "out of memory");
                        return -1;
                    }
                    for (size_t k = 0; k < jout->v.arr.len; k++) {
                        const TriPiJson *p = jout->v.arr.items[k];
                        const char *pt = (p && p->type == TRIPI_JSON_OBJECT)
                                       ? tripi_json_get_str(p, "type", NULL) : NULL;
                        if (!pt || (strcmp(pt, "input_text") != 0 && strcmp(pt, "text") != 0)) {
                            tripi_jb_free(&txt);
                            built_msgs_free(msgs, n_msgs);
                            resp_set_err(err, 400, "invalid_request_error", "unsupported_content_type",
                                         "input", "function_call_output only supports string or input_text parts");
                            return -1;
                        }
                        const char *ts = NULL;
                        size_t tl = 0u;
                        if (!json_str_valid_clean(tripi_json_get(p, "text"), &ts, &tl)) {
                            tripi_jb_free(&txt);
                            built_msgs_free(msgs, n_msgs);
                            resp_set_err(err, 400, "invalid_request_error", "invalid_value", "input",
                                         "function_call_output text part invalid");
                            return -1;
                        }
                        tripi_jb_raw(&txt, ts, tl);
                    }
                    TriPiJsonBuf ob;
                    tripi_jb_init(&ob, txt.len + 16u);
                    if (ob.buf) tripi_jb_str(&ob, txt.buf, txt.len);
                    tripi_jb_free(&txt);
                    out_json_str = ob.buf;
                } else {
                    built_msgs_free(msgs, n_msgs);
                    resp_set_err(err, 400, "invalid_request_error", "missing_required_parameter", "input",
                                 "function_call_output requires string 'output'");
                    return -1;
                }
                if (!out_json_str) {
                    built_msgs_free(msgs, n_msgs);
                    resp_set_err(err, 500, "server_error", "out_of_memory", NULL, "out of memory");
                    return -1;
                }

                const char *matched_name = lookup_tool_name_in_built(msgs, n_msgs, call_id);
                BuiltMsg bm;
                memset(&bm, 0, sizeof(bm));
                bm.role         = strdup("tool");
                bm.content_json = out_json_str;
                bm.tool_call_id = resp_dup_n(call_id, cid_len);
                if (matched_name && matched_name[0]) bm.tool_name = strdup(matched_name);
                if (!bm.role || !bm.tool_call_id ||
                    (matched_name && matched_name[0] && !bm.tool_name) ||
                    built_msgs_push(&msgs, &n_msgs, &cap_msgs, &bm) != 0) {
                    built_msg_free(&bm);
                    built_msgs_free(msgs, n_msgs);
                    resp_set_err(err, 500, "server_error", "out_of_memory", NULL, "out of memory");
                    return -1;
                }
            } else if (strcmp(itype, "reasoning") == 0) {
                /* Reject encrypted_content explicitly; never inject reasoning items as user text! */
                const TriPiJson *jenc = tripi_json_get(it, "encrypted_content");
                if (jenc && jenc->type != TRIPI_JSON_NULL) {
                    built_msgs_free(msgs, n_msgs);
                    resp_set_err(err, 400, "invalid_request_error", "unsupported_parameter", "input",
                                 "encrypted_content in reasoning items is not supported");
                    return -1;
                }
                /* Valid stateless reasoning echo item: intentionally NOT turned into user text */
                continue;
            } else {
                built_msgs_free(msgs, n_msgs);
                resp_set_err(err, 400, "invalid_request_error", "unsupported_item_type", "input",
                             "unsupported input item type '%s'", itype);
                return -1;
            }
        }
    } else {
        resp_set_err(err, 400, "invalid_request_error", "invalid_type", "input",
                     "'input' must be a string or an array of input items");
        return -1;
    }

    if (n_msgs == 0u) {
        built_msgs_free(msgs, n_msgs);
        resp_set_err(err, 400, "invalid_request_error", "invalid_value", "input",
                     "'input' must contain at least one message or tool item");
        return -1;
    }

    int rc = serialize_built_msgs(msgs, n_msgs, out_delta_msgs);
    built_msgs_free(msgs, n_msgs);
    if (rc != 0) {
        resp_set_err(err, 500, "server_error", "out_of_memory", NULL, "out of memory");
        return -1;
    }
    return 0;
}

static int parse_tools_field(const TriPiJson *jtools,
                             TriPiJson **out_norm,
                             TriPiJson **out_raw,
                             TriPiResponsesError *err) {
    *out_norm = NULL;
    *out_raw  = NULL;
    if (!jtools || jtools->type == TRIPI_JSON_NULL) return 0;
    if (jtools->type != TRIPI_JSON_ARRAY) {
        resp_set_err(err, 400, "invalid_request_error", "invalid_type", "tools",
                     "'tools' must be an array");
        return -1;
    }
    if (jtools->v.arr.len == 0u) {
        *out_raw = tripi_json_parse("[]", 2u);
        return 0;
    }

    TriPiJsonBuf norm, raw;
    tripi_jb_init(&norm, 512u);
    tripi_jb_init(&raw, 512u);
    if (!norm.buf || !raw.buf) {
        tripi_jb_free(&norm);
        tripi_jb_free(&raw);
        resp_set_err(err, 500, "server_error", "out_of_memory", NULL, "out of memory");
        return -1;
    }
    tripi_jb_putc(&norm, '[');
    tripi_jb_putc(&raw, '[');

    for (size_t i = 0; i < jtools->v.arr.len; i++) {
        const TriPiJson *t = jtools->v.arr.items[i];
        if (!t || t->type != TRIPI_JSON_OBJECT) {
            tripi_jb_free(&norm);
            tripi_jb_free(&raw);
            resp_set_err(err, 400, "invalid_request_error", "invalid_type", "tools",
                         "each tool entry must be an object");
            return -1;
        }
        const char *ttype = tripi_json_get_str(t, "type", NULL);
        if (!ttype || !ttype[0]) {
            tripi_jb_free(&norm);
            tripi_jb_free(&raw);
            resp_set_err(err, 400, "invalid_request_error", "missing_required_parameter", "tools",
                         "tool entry missing 'type'");
            return -1;
        }
        if (is_hosted_builtin_tool(ttype) || strcmp(ttype, "function") != 0) {
            tripi_jb_free(&norm);
            tripi_jb_free(&raw);
            resp_set_err(err, 400, "invalid_request_error", "unsupported_tool_type", "tools",
                         "tool type '%s' is not supported; only 'function' tools are supported",
                         ttype);
            return -1;
        }

        /* Support both Responses flat function tool and Chat Completions nested function tool */
        const TriPiJson *fn_src = tripi_json_get(t, "function");
        if (!fn_src || fn_src->type != TRIPI_JSON_OBJECT) fn_src = t;

        const char *fname = NULL;
        size_t flen = 0u;
        if (!json_str_valid_clean(tripi_json_get(fn_src, "name"), &fname, &flen) || flen == 0u) {
            tripi_jb_free(&norm);
            tripi_jb_free(&raw);
            resp_set_err(err, 400, "invalid_request_error", "missing_required_parameter", "tools",
                         "function tool requires non-empty 'name'");
            return -1;
        }
        const TriPiJson *jdesc   = tripi_json_get(fn_src, "description");
        const TriPiJson *jparams = tripi_json_get(fn_src, "parameters");
        const TriPiJson *jstrict = tripi_json_get(fn_src, "strict");

        if (jdesc && jdesc->type != TRIPI_JSON_NULL && !json_str_valid_clean(jdesc, NULL, NULL)) {
            tripi_jb_free(&norm);
            tripi_jb_free(&raw);
            resp_set_err(err, 400, "invalid_request_error", "invalid_type", "tools",
                         "function tool 'description' must be a string");
            return -1;
        }
        if (jparams && jparams->type != TRIPI_JSON_NULL && jparams->type != TRIPI_JSON_OBJECT) {
            tripi_jb_free(&norm);
            tripi_jb_free(&raw);
            resp_set_err(err, 400, "invalid_request_error", "invalid_type", "tools",
                         "function tool 'parameters' must be a JSON Schema object");
            return -1;
        }
        if (jstrict && jstrict->type != TRIPI_JSON_NULL && jstrict->type != TRIPI_JSON_BOOL) {
            tripi_jb_free(&norm);
            tripi_jb_free(&raw);
            resp_set_err(err, 400, "invalid_request_error", "invalid_type", "tools",
                         "function tool 'strict' must be a boolean");
            return -1;
        }

        if (i > 0u) {
            tripi_jb_putc(&norm, ',');
            tripi_jb_putc(&raw, ',');
        }

        /* Normalized Chat Completions tool object for P1 */
        tripi_jb_puts(&norm, "{\"type\":\"function\",\"function\":{\"name\":");
        tripi_jb_str(&norm, fname, flen);
        if (jdesc && jdesc->type == TRIPI_JSON_STRING) {
            tripi_jb_puts(&norm, ",\"description\":");
            tripi_jb_str(&norm, jdesc->v.str.s, jdesc->v.str.len);
        }
        if (jparams && jparams->type == TRIPI_JSON_OBJECT) {
            tripi_jb_puts(&norm, ",\"parameters\":");
            tripi_jb_json(&norm, jparams);
        }
        if (jstrict && jstrict->type == TRIPI_JSON_BOOL) {
            tripi_jb_printf(&norm, ",\"strict\":%s", jstrict->v.b ? "true" : "false");
        }
        tripi_jb_puts(&norm, "}}");

        /* Canonical Responses flat tool object echoed in response JSON */
        tripi_jb_puts(&raw, "{\"type\":\"function\",\"name\":");
        tripi_jb_str(&raw, fname, flen);
        if (jdesc && jdesc->type == TRIPI_JSON_STRING) {
            tripi_jb_puts(&raw, ",\"description\":");
            tripi_jb_str(&raw, jdesc->v.str.s, jdesc->v.str.len);
        }
        if (jparams && jparams->type == TRIPI_JSON_OBJECT) {
            tripi_jb_puts(&raw, ",\"parameters\":");
            tripi_jb_json(&raw, jparams);
        }
        if (jstrict && jstrict->type == TRIPI_JSON_BOOL) {
            tripi_jb_printf(&raw, ",\"strict\":%s", jstrict->v.b ? "true" : "false");
        }
        tripi_jb_putc(&raw, '}');
    }
    tripi_jb_putc(&norm, ']');
    tripi_jb_putc(&raw, ']');

    *out_norm = norm.buf ? tripi_json_parse(norm.buf, norm.len) : NULL;
    *out_raw  = raw.buf ? tripi_json_parse(raw.buf, raw.len) : NULL;
    tripi_jb_free(&norm);
    tripi_jb_free(&raw);
    if (!*out_norm || !*out_raw) {
        tripi_json_free(*out_norm);
        tripi_json_free(*out_raw);
        *out_norm = *out_raw = NULL;
        resp_set_err(err, 500, "server_error", "out_of_memory", NULL, "out of memory");
        return -1;
    }
    return 0;
}

static int parse_tool_choice_field(const TriPiJson *jtc,
                                   TriPiJson **out_norm,
                                   TriPiJson **out_raw,
                                   TriPiResponsesError *err) {
    *out_norm = NULL;
    *out_raw  = NULL;
    if (!jtc || jtc->type == TRIPI_JSON_NULL) return 0;

    if (jtc->type == TRIPI_JSON_STRING) {
        const char *s = NULL;
        size_t slen = 0u;
        if (!json_str_valid_clean(jtc, &s, &slen) ||
            (strcmp(s, "auto") != 0 && strcmp(s, "none") != 0 && strcmp(s, "required") != 0)) {
            resp_set_err(err, 400, "invalid_request_error", "invalid_value", "tool_choice",
                         "tool_choice must be 'auto', 'none', 'required', or a function selector object");
            return -1;
        }
        *out_norm = resp_json_clone(jtc);
        *out_raw  = resp_json_clone(jtc);
        return (*out_norm && *out_raw) ? 0 : -1;
    }

    if (jtc->type == TRIPI_JSON_OBJECT) {
        const char *t = tripi_json_get_str(jtc, "type", NULL);
        if (!t || strcmp(t, "function") != 0) {
            resp_set_err(err, 400, "invalid_request_error", "unsupported_tool_type", "tool_choice",
                         "unsupported tool_choice type '%s'; only 'function' is supported",
                         t ? t : "");
            return -1;
        }
        const TriPiJson *jfn = tripi_json_get(jtc, "function");
        const TriPiJson *jname = (jfn && jfn->type == TRIPI_JSON_OBJECT)
                               ? tripi_json_get(jfn, "name")
                               : tripi_json_get(jtc, "name");
        const char *fname = NULL;
        size_t flen = 0u;
        if (!json_str_valid_clean(jname, &fname, &flen) || flen == 0u) {
            resp_set_err(err, 400, "invalid_request_error", "missing_required_parameter", "tool_choice",
                         "function tool_choice requires non-empty 'name'");
            return -1;
        }
        TriPiJsonBuf nb, rb;
        tripi_jb_init(&nb, flen + 64u);
        tripi_jb_init(&rb, flen + 48u);
        if (nb.buf) {
            tripi_jb_puts(&nb, "{\"type\":\"function\",\"function\":{\"name\":");
            tripi_jb_str(&nb, fname, flen);
            tripi_jb_puts(&nb, "}}");
            *out_norm = tripi_json_parse(nb.buf, nb.len);
            tripi_jb_free(&nb);
        }
        if (rb.buf) {
            tripi_jb_puts(&rb, "{\"type\":\"function\",\"name\":");
            tripi_jb_str(&rb, fname, flen);
            tripi_jb_putc(&rb, '}');
            *out_raw = tripi_json_parse(rb.buf, rb.len);
            tripi_jb_free(&rb);
        }
        if (!*out_norm || !*out_raw) {
            tripi_json_free(*out_norm);
            tripi_json_free(*out_raw);
            *out_norm = *out_raw = NULL;
            return -1;
        }
        return 0;
    }

    resp_set_err(err, 400, "invalid_request_error", "invalid_type", "tool_choice",
                 "tool_choice must be a string or object");
    return -1;
}

static int parse_text_field(const TriPiJson *jtext,
                            TriPiResponsesParsedReq *out,
                            TriPiResponsesError *err) {
    out->text_format_kind = TRIPI_RESP_TEXT_FMT_TEXT;
    if (!jtext || jtext->type == TRIPI_JSON_NULL) return 0;
    if (jtext->type != TRIPI_JSON_OBJECT) {
        resp_set_err(err, 400, "invalid_request_error", "invalid_type", "text",
                     "'text' must be an object");
        return -1;
    }

    const TriPiJson *jverb = tripi_json_get(jtext, "verbosity");
    if (jverb && jverb->type != TRIPI_JSON_NULL) {
        const char *vs = NULL;
        if (!json_str_valid_clean(jverb, &vs, NULL) ||
            (strcmp(vs, "low") != 0 && strcmp(vs, "medium") != 0 && strcmp(vs, "high") != 0)) {
            resp_set_err(err, 400, "invalid_request_error", "invalid_value", "text.verbosity",
                         "text.verbosity must be 'low', 'medium', or 'high'");
            return -1;
        }
    }

    const TriPiJson *jfmt = tripi_json_get(jtext, "format");
    if (!jfmt || jfmt->type == TRIPI_JSON_NULL) return 0;
    if (jfmt->type != TRIPI_JSON_OBJECT) {
        resp_set_err(err, 400, "invalid_request_error", "invalid_type", "text.format",
                     "'text.format' must be an object");
        return -1;
    }

    const char *ftype = tripi_json_get_str(jfmt, "type", NULL);
    if (!ftype || !ftype[0]) {
        resp_set_err(err, 400, "invalid_request_error", "missing_required_parameter", "text.format",
                     "text.format missing 'type'");
        return -1;
    }
    if (strcmp(ftype, "text") == 0) {
        out->text_format_kind = TRIPI_RESP_TEXT_FMT_TEXT;
        out->jtext_format_raw = resp_json_clone(jfmt);
        return out->jtext_format_raw ? 0 : -1;
    }
    if (strcmp(ftype, "json_object") == 0) {
        out->text_format_kind = TRIPI_RESP_TEXT_FMT_JSON_OBJECT;
        out->jtext_format_raw = resp_json_clone(jfmt);
        out->jresponse_format = tripi_json_parse("{\"type\":\"json_object\"}", 22u);
        return (out->jtext_format_raw && out->jresponse_format) ? 0 : -1;
    }
    if (strcmp(ftype, "json_schema") == 0) {
        const char *sname = NULL;
        size_t slen = 0u;
        if (!json_str_valid_clean(tripi_json_get(jfmt, "name"), &sname, &slen) ||
            slen == 0u || slen >= sizeof(out->text_format_name)) {
            resp_set_err(err, 400, "invalid_request_error", "missing_required_parameter",
                         "text.format.name",
                         "text.format json_schema requires non-empty string 'name'");
            return -1;
        }
        const TriPiJson *jschema = tripi_json_get(jfmt, "schema");
        if (!jschema || jschema->type != TRIPI_JSON_OBJECT) {
            resp_set_err(err, 400, "invalid_request_error", "missing_required_parameter",
                         "text.format.schema",
                         "text.format json_schema requires object 'schema'");
            return -1;
        }
        const TriPiJson *jstrict = tripi_json_get(jfmt, "strict");
        bool strict = false;
        if (jstrict && jstrict->type != TRIPI_JSON_NULL) {
            if (jstrict->type != TRIPI_JSON_BOOL) {
                resp_set_err(err, 400, "invalid_request_error", "invalid_type",
                             "text.format.strict", "text.format.strict must be a boolean");
                return -1;
            }
            strict = jstrict->v.b;
        }

        out->text_format_kind   = TRIPI_RESP_TEXT_FMT_JSON_SCHEMA;
        out->text_format_strict = strict;
        snprintf(out->text_format_name, sizeof(out->text_format_name), "%s", sname);
        out->jtext_format_raw   = resp_json_clone(jfmt);

        /* Serialize canonical schema JSON for P2 TriPiReqOptions constraint hook */
        TriPiJsonBuf sb;
        tripi_jb_init(&sb, 256u);
        if (!sb.buf) return -1;
        tripi_jb_json(&sb, jschema);
        out->text_format_schema_json = sb.buf;
        out->text_format_schema_len  = sb.len;

        /* Build OpenAI response_format for P1 prompt preparation & validation */
        TriPiJsonBuf rfb;
        tripi_jb_init(&rfb, sb.len + slen + 96u);
        if (!rfb.buf) return -1;
        tripi_jb_puts(&rfb, "{\"type\":\"json_schema\",\"json_schema\":{\"name\":");
        tripi_jb_str(&rfb, sname, slen);
        tripi_jb_printf(&rfb, ",\"strict\":%s,\"schema\":", strict ? "true" : "false");
        tripi_jb_raw(&rfb, sb.buf, sb.len);
        tripi_jb_puts(&rfb, "}}");
        out->jresponse_format = tripi_json_parse(rfb.buf, rfb.len);
        tripi_jb_free(&rfb);

        return (out->jtext_format_raw && out->jresponse_format && out->text_format_schema_json)
               ? 0 : -1;
    }

    resp_set_err(err, 400, "invalid_request_error", "unsupported_value", "text.format.type",
                 "unsupported text.format type '%s' (expected text, json_object, or json_schema)",
                 ftype);
    return -1;
}

int tripi_responses_parse_request(const char *body,
                                  size_t body_len,
                                  bool store_enabled,
                                  TriPiResponsesParsedReq *out,
                                  TriPiResponsesError *err) {
    if (err) memset(err, 0, sizeof(*err));
    if (!out) {
        resp_set_err(err, 400, "invalid_request_error", "invalid_request", NULL,
                     "null output parameter");
        return -1;
    }
    memset(out, 0, sizeof(*out));
    out->parallel_tool_calls = true;
    snprintf(out->truncation, sizeof(out->truncation), "disabled");

    if (!body || body_len == 0u) {
        resp_set_err(err, 400, "invalid_request_error", "invalid_json", NULL,
                     "empty JSON request body");
        return -1;
    }

    TriPiJson *root = tripi_json_parse(body, body_len);
    if (!root || root->type != TRIPI_JSON_OBJECT) {
        tripi_json_free(root);
        resp_set_err(err, 400, "invalid_request_error", "invalid_json", NULL,
                     "malformed JSON request body (expected JSON object)");
        return -1;
    }

    char bad_key[64] = {0};
    bool dup_key = false, nul_str = false;
    if (!json_tree_strict_check(root, 0, bad_key, sizeof(bad_key), &dup_key, &nul_str)) {
        tripi_json_free(root);
        if (dup_key) {
            resp_set_err(err, 400, "invalid_request_error", "invalid_json", bad_key,
                         "duplicate JSON key '%s'", bad_key);
        } else {
            resp_set_err(err, 400, "invalid_request_error", "invalid_json", NULL,
                         "embedded NUL byte not allowed in JSON strings");
        }
        return -1;
    }

    /* ---- Explicitly rejected unsupported features ---- */
    const TriPiJson *jbg = tripi_json_get(root, "background");
    if (jbg && jbg->type != TRIPI_JSON_NULL) {
        if (jbg->type != TRIPI_JSON_BOOL || jbg->v.b) {
            tripi_json_free(root);
            resp_set_err(err, 400, "invalid_request_error", "unsupported_parameter", "background",
                         "background execution mode is not supported");
            return -1;
        }
    }

    const TriPiJson *jtrunc = tripi_json_get(root, "truncation");
    if (jtrunc && jtrunc->type != TRIPI_JSON_NULL) {
        const char *ts = NULL;
        if (!json_str_valid_clean(jtrunc, &ts, NULL) || strcmp(ts, "disabled") != 0) {
            resp_set_err(err, 400, "invalid_request_error", "unsupported_value", "truncation",
                         "unsupported truncation mode '%s' (only 'disabled' is supported)",
                         ts ? ts : "<non-string>");
            tripi_json_free(root);
            return -1;
        }
    }

    if (tripi_json_get(root, "conversation") &&
        tripi_json_get(root, "conversation")->type != TRIPI_JSON_NULL) {
        tripi_json_free(root);
        resp_set_err(err, 400, "invalid_request_error", "unsupported_parameter", "conversation",
                     "the 'conversation' parameter is not supported; use 'previous_response_id' when storage is enabled");
        return -1;
    }
    if (tripi_json_get(root, "prompt") &&
        tripi_json_get(root, "prompt")->type != TRIPI_JSON_NULL) {
        tripi_json_free(root);
        resp_set_err(err, 400, "invalid_request_error", "unsupported_parameter", "prompt",
                     "stored prompt template references ('prompt') are not supported");
        return -1;
    }
    if (tripi_json_get(root, "audio") &&
        tripi_json_get(root, "audio")->type != TRIPI_JSON_NULL) {
        tripi_json_free(root);
        resp_set_err(err, 400, "invalid_request_error", "unsupported_parameter", "audio",
                     "audio output is not supported on /v1/responses");
        return -1;
    }

    const TriPiJson *jinc = tripi_json_get(root, "include");
    if (jinc && jinc->type != TRIPI_JSON_NULL) {
        if (jinc->type != TRIPI_JSON_ARRAY) {
            tripi_json_free(root);
            resp_set_err(err, 400, "invalid_request_error", "invalid_type", "include",
                         "'include' must be an array of strings");
            return -1;
        }
        for (size_t i = 0; i < jinc->v.arr.len; i++) {
            const char *iv = NULL;
            if (!json_str_valid_clean(jinc->v.arr.items[i], &iv, NULL)) {
                tripi_json_free(root);
                resp_set_err(err, 400, "invalid_request_error", "invalid_type", "include",
                             "'include' entries must be strings");
                return -1;
            }
            if (strcmp(iv, "message.output_text.logprobs") != 0) {
                resp_set_err(err, 400, "invalid_request_error", "unsupported_value", "include",
                             "include option '%s' is not supported", iv);
                tripi_json_free(root);
                return -1;
            }
        }
    }

    const TriPiJson *jstier = tripi_json_get(root, "service_tier");
    if (jstier && jstier->type != TRIPI_JSON_NULL) {
        const char *sv = NULL;
        if (!json_str_valid_clean(jstier, &sv, NULL) ||
            (strcmp(sv, "auto") != 0 && strcmp(sv, "default") != 0)) {
            resp_set_err(err, 400, "invalid_request_error", "unsupported_value", "service_tier",
                         "unsupported service_tier '%s'", sv ? sv : "");
            tripi_json_free(root);
            return -1;
        }
    }

    const TriPiJson *jsopt = tripi_json_get(root, "stream_options");
    if (jsopt && jsopt->type != TRIPI_JSON_NULL) {
        if (jsopt->type != TRIPI_JSON_OBJECT) {
            tripi_json_free(root);
            resp_set_err(err, 400, "invalid_request_error", "invalid_type", "stream_options",
                         "'stream_options' must be an object");
            return -1;
        }
        const TriPiJson *jobf = tripi_json_get(jsopt, "include_obfuscation");
        if (jobf && jobf->type == TRIPI_JSON_BOOL && jobf->v.b) {
            tripi_json_free(root);
            resp_set_err(err, 400, "invalid_request_error", "unsupported_parameter",
                         "stream_options.include_obfuscation",
                         "stream obfuscation is not supported");
            return -1;
        }
    }

    /* ---- Required model ---- */
    const TriPiJson *jmodel = tripi_json_get(root, "model");
    if (jmodel && jmodel->type != TRIPI_JSON_NULL) {
        const char *ms = NULL;
        size_t mlen = 0u;
        if (!json_str_valid_clean(jmodel, &ms, &mlen) || mlen == 0u || mlen >= sizeof(out->model)) {
            tripi_json_free(root);
            resp_set_err(err, 400, "invalid_request_error", "invalid_value", "model",
                         "'model' must be a non-empty string (< 128 bytes)");
            return -1;
        }
        snprintf(out->model, sizeof(out->model), "%s", ms);
    } else {
        tripi_json_free(root);
        resp_set_err(err, 400, "invalid_request_error", "missing_required_parameter", "model",
                     "missing required parameter 'model'");
        return -1;
    }

    /* ---- Optional store & previous_response_id ---- */
    const TriPiJson *jstore = tripi_json_get(root, "store");
    if (jstore && jstore->type != TRIPI_JSON_NULL) {
        if (jstore->type != TRIPI_JSON_BOOL) {
            tripi_json_free(root);
            resp_set_err(err, 400, "invalid_request_error", "invalid_type", "store",
                         "'store' must be a boolean");
            return -1;
        }
        out->store_explicit  = true;
        out->store_requested = jstore->v.b;
    }
    if (!store_enabled) {
        if (out->store_explicit && out->store_requested) {
            tripi_json_free(root);
            resp_set_err(err, 400, "invalid_request_error", "unsupported_parameter", "store",
                         "response storage is disabled; configure --responses-store-dir or pass store=false");
            return -1;
        }
        out->effective_store = false;
    } else {
        /* When store is enabled, honor store:false opt-out strictly; default is true */
        out->effective_store = (!out->store_explicit) ? true : out->store_requested;
    }

    const TriPiJson *jprev = tripi_json_get(root, "previous_response_id");
    if (jprev && jprev->type != TRIPI_JSON_NULL) {
        const char *ps = NULL;
        size_t plen = 0u;
        if (!json_str_valid_clean(jprev, &ps, &plen) || plen == 0u ||
            plen >= sizeof(out->previous_response_id)) {
            tripi_json_free(root);
            resp_set_err(err, 400, "invalid_request_error", "invalid_value", "previous_response_id",
                         "'previous_response_id' must be a non-empty string");
            return -1;
        }
        if (!store_enabled) {
            tripi_json_free(root);
            resp_set_err(err, 400, "invalid_request_error", "unsupported_parameter",
                         "previous_response_id",
                         "previous_response_id requires the opt-in continuation store (--responses-store-dir)");
            return -1;
        }
        snprintf(out->previous_response_id, sizeof(out->previous_response_id), "%s", ps);
        out->has_previous_response_id = true;
    }

    /* ---- Optional instructions ---- */
    const TriPiJson *jinst = tripi_json_get(root, "instructions");
    if (jinst && jinst->type != TRIPI_JSON_NULL) {
        const char *is = NULL;
        size_t ilen = 0u;
        if (!json_str_valid_clean(jinst, &is, &ilen)) {
            tripi_json_free(root);
            resp_set_err(err, 400, "invalid_request_error", "invalid_type", "instructions",
                         "'instructions' must be a string");
            return -1;
        }
        if (ilen > 0u) {
            out->instructions = resp_dup_n(is, ilen);
            if (!out->instructions) {
                tripi_json_free(root);
                resp_set_err(err, 500, "server_error", "out_of_memory", NULL, "out of memory");
                return -1;
            }
            out->instructions_len = ilen;
        }
    }

    /* ---- Optional stream / parallel_tool_calls / generation params ---- */
    const TriPiJson *jstream = tripi_json_get(root, "stream");
    if (jstream && jstream->type != TRIPI_JSON_NULL) {
        if (jstream->type != TRIPI_JSON_BOOL) {
            tripi_json_free(root);
            tripi_responses_parsed_req_free(out);
            resp_set_err(err, 400, "invalid_request_error", "invalid_type", "stream",
                         "'stream' must be a boolean");
            return -1;
        }
        out->stream = jstream->v.b;
    }

    const TriPiJson *jptc = tripi_json_get(root, "parallel_tool_calls");
    if (jptc && jptc->type != TRIPI_JSON_NULL) {
        if (jptc->type != TRIPI_JSON_BOOL) {
            tripi_json_free(root);
            tripi_responses_parsed_req_free(out);
            resp_set_err(err, 400, "invalid_request_error", "invalid_type", "parallel_tool_calls",
                         "'parallel_tool_calls' must be a boolean");
            return -1;
        }
        out->parallel_tool_calls = jptc->v.b;
    }

    const TriPiJson *jmot = tripi_json_get(root, "max_output_tokens");
    if (jmot && jmot->type != TRIPI_JSON_NULL) {
        int64_t v = 0;
        if (!tripi_json_as_i64_exact(jmot, &v) || v < 1 || v > INT32_MAX) {
            tripi_json_free(root);
            tripi_responses_parsed_req_free(out);
            resp_set_err(err, 400, "invalid_request_error", "invalid_value", "max_output_tokens",
                         "'max_output_tokens' must be a positive integer");
            return -1;
        }
        out->max_output_tokens     = (int32_t)v;
        out->has_max_output_tokens = true;
    }

    const TriPiJson *jmtc = tripi_json_get(root, "max_tool_calls");
    if (jmtc && jmtc->type != TRIPI_JSON_NULL) {
        int64_t v = 0;
        if (!tripi_json_as_i64_exact(jmtc, &v) || v < 1 || v > 128) {
            tripi_json_free(root);
            tripi_responses_parsed_req_free(out);
            resp_set_err(err, 400, "invalid_request_error", "invalid_value", "max_tool_calls",
                         "'max_tool_calls' must be an integer in [1, 128]");
            return -1;
        }
        out->max_tool_calls = (int32_t)v;
    }

    const TriPiJson *jtemp = tripi_json_get(root, "temperature");
    if (jtemp && jtemp->type != TRIPI_JSON_NULL) {
        double v = 0.0;
        if (!tripi_json_as_f64_finite(jtemp, &v) || v < 0.0 || v > 2.0) {
            tripi_json_free(root);
            tripi_responses_parsed_req_free(out);
            resp_set_err(err, 400, "invalid_request_error", "invalid_value", "temperature",
                         "'temperature' must be a finite number in [0.0, 2.0]");
            return -1;
        }
        out->temperature     = (float)v;
        out->has_temperature = true;
    }

    const TriPiJson *jtopp = tripi_json_get(root, "top_p");
    if (jtopp && jtopp->type != TRIPI_JSON_NULL) {
        double v = 0.0;
        if (!tripi_json_as_f64_finite(jtopp, &v) || v <= 0.0 || v > 1.0) {
            tripi_json_free(root);
            tripi_responses_parsed_req_free(out);
            resp_set_err(err, 400, "invalid_request_error", "invalid_value", "top_p",
                         "'top_p' must be a finite number in (0.0, 1.0]");
            return -1;
        }
        out->top_p     = (float)v;
        out->has_top_p = true;
    }

    const TriPiJson *jtlp = tripi_json_get(root, "top_logprobs");
    if (jtlp && jtlp->type != TRIPI_JSON_NULL) {
        int64_t v = 0;
        if (!tripi_json_as_i64_exact(jtlp, &v) || v < 0 || v > TRIPI_REQ_OPTS_MAX_TOP_LOGPROBS) {
            tripi_json_free(root);
            tripi_responses_parsed_req_free(out);
            resp_set_err(err, 400, "invalid_request_error", "invalid_value", "top_logprobs",
                         "'top_logprobs' must be an integer in [0, %d]",
                         TRIPI_REQ_OPTS_MAX_TOP_LOGPROBS);
            return -1;
        }
        out->top_logprobs     = (int32_t)v;
        out->has_top_logprobs = true;
    }

    const TriPiJson *jseed = tripi_json_get(root, "seed");
    if (jseed && jseed->type != TRIPI_JSON_NULL) {
        uint64_t v = 0u;
        if (!tripi_json_as_u64_exact(jseed, &v)) {
            tripi_json_free(root);
            tripi_responses_parsed_req_free(out);
            resp_set_err(err, 400, "invalid_request_error", "invalid_value", "seed",
                         "'seed' must be a non-negative integer");
            return -1;
        }
        out->seed     = v;
        out->has_seed = true;
    }

    const TriPiJson *juser = tripi_json_get(root, "user");
    if (juser && juser->type != TRIPI_JSON_NULL) {
        const char *us = NULL;
        size_t ulen = 0u;
        if (!json_str_valid_clean(juser, &us, &ulen) || ulen >= sizeof(out->user)) {
            tripi_json_free(root);
            tripi_responses_parsed_req_free(out);
            resp_set_err(err, 400, "invalid_request_error", "invalid_value", "user",
                         "'user' must be a valid string (< 128 bytes)");
            return -1;
        }
        snprintf(out->user, sizeof(out->user), "%s", us);
    }

    /* ---- Optional reasoning object ---- */
    const TriPiJson *jreas = tripi_json_get(root, "reasoning");
    if (jreas && jreas->type != TRIPI_JSON_NULL) {
        if (jreas->type != TRIPI_JSON_OBJECT) {
            tripi_json_free(root);
            tripi_responses_parsed_req_free(out);
            resp_set_err(err, 400, "invalid_request_error", "invalid_type", "reasoning",
                         "'reasoning' must be an object");
            return -1;
        }
        const TriPiJson *jeff = tripi_json_get(jreas, "effort");
        if (jeff && jeff->type != TRIPI_JSON_NULL) {
            const char *es = NULL;
            if (!json_str_valid_clean(jeff, &es, NULL) || !is_valid_reasoning_effort(es)) {
                tripi_json_free(root);
                tripi_responses_parsed_req_free(out);
                resp_set_err(err, 400, "invalid_request_error", "invalid_value", "reasoning.effort",
                             "invalid reasoning.effort (expected none, minimal, low, medium, high, or xhigh)");
                return -1;
            }
            snprintf(out->reasoning_effort, sizeof(out->reasoning_effort), "%s", es);
            out->has_reasoning_effort = true;
        }
        const TriPiJson *jsum = tripi_json_get(jreas, "summary");
        if (jsum && jsum->type != TRIPI_JSON_NULL) {
            const char *ss = NULL;
            if (!json_str_valid_clean(jsum, &ss, NULL) || !is_valid_reasoning_summary(ss)) {
                tripi_json_free(root);
                tripi_responses_parsed_req_free(out);
                resp_set_err(err, 400, "invalid_request_error", "invalid_value", "reasoning.summary",
                             "invalid reasoning.summary (expected auto, concise, or detailed)");
                return -1;
            }
            snprintf(out->reasoning_summary, sizeof(out->reasoning_summary), "%s", ss);
            out->has_reasoning_summary = true;
        }
    }

    /* ---- Optional metadata object (<= 16 string pairs) ---- */
    const TriPiJson *jmeta = tripi_json_get(root, "metadata");
    if (jmeta && jmeta->type != TRIPI_JSON_NULL) {
        if (jmeta->type != TRIPI_JSON_OBJECT) {
            tripi_json_free(root);
            tripi_responses_parsed_req_free(out);
            resp_set_err(err, 400, "invalid_request_error", "invalid_type", "metadata",
                         "'metadata' must be a JSON object of string key-value pairs");
            return -1;
        }
        if (jmeta->v.obj.len > TRIPI_RESP_MAX_METADATA_KEYS) {
            tripi_json_free(root);
            tripi_responses_parsed_req_free(out);
            resp_set_err(err, 400, "invalid_request_error", "invalid_value", "metadata",
                         "'metadata' exceeds maximum %u keys", TRIPI_RESP_MAX_METADATA_KEYS);
            return -1;
        }
        for (size_t i = 0; i < jmeta->v.obj.len; i++) {
            const char *k = jmeta->v.obj.keys[i];
            const TriPiJson *v = jmeta->v.obj.vals[i];
            if (!k || strlen(k) > TRIPI_RESP_MAX_METADATA_KEY_LEN ||
                !json_str_valid_clean(v, NULL, NULL) ||
                v->v.str.len > TRIPI_RESP_MAX_METADATA_VAL_LEN) {
                tripi_json_free(root);
                tripi_responses_parsed_req_free(out);
                resp_set_err(err, 400, "invalid_request_error", "invalid_value", "metadata",
                             "metadata keys (<=64) and values (<=512) must be strings");
                return -1;
            }
        }
        out->jmetadata = resp_json_clone(jmeta);
        if (!out->jmetadata) {
            tripi_json_free(root);
            tripi_responses_parsed_req_free(out);
            resp_set_err(err, 500, "server_error", "out_of_memory", NULL, "out of memory");
            return -1;
        }
    }

    /* ---- Optional stop ---- */
    const TriPiJson *jstop = tripi_json_get(root, "stop");
    if (jstop && jstop->type != TRIPI_JSON_NULL) {
        if (jstop->type != TRIPI_JSON_STRING && jstop->type != TRIPI_JSON_ARRAY) {
            tripi_json_free(root);
            tripi_responses_parsed_req_free(out);
            resp_set_err(err, 400, "invalid_request_error", "invalid_type", "stop",
                         "'stop' must be a string or array of strings");
            return -1;
        }
        out->jstop = resp_json_clone(jstop);
    }

    /* ---- text.format (P2 schema hook), tools, tool_choice, input ---- */
    if (parse_text_field(tripi_json_get(root, "text"), out, err) != 0 ||
        parse_tools_field(tripi_json_get(root, "tools"), &out->jtools_norm, &out->jtools_raw, err) != 0 ||
        parse_tool_choice_field(tripi_json_get(root, "tool_choice"),
                                &out->jtool_choice_norm, &out->jtool_choice_raw, err) != 0 ||
        parse_input_field(tripi_json_get(root, "input"), &out->has_inline_media,
                          &out->jdelta_input_msgs, err) != 0) {
        tripi_json_free(root);
        tripi_responses_parsed_req_free(out);
        return -1;
    }

    tripi_json_free(root);
    return 0;
}

void tripi_responses_parsed_req_free(TriPiResponsesParsedReq *req) {
    if (!req) return;
    free(req->instructions);
    free(req->text_format_schema_json);
    tripi_json_free(req->jdelta_input_msgs);
    tripi_json_free(req->jtools_norm);
    tripi_json_free(req->jtools_raw);
    tripi_json_free(req->jtool_choice_norm);
    tripi_json_free(req->jtool_choice_raw);
    tripi_json_free(req->jresponse_format);
    tripi_json_free(req->jtext_format_raw);
    tripi_json_free(req->jmetadata);
    tripi_json_free(req->jstop);
    memset(req, 0, sizeof(*req));
}

/* ============================================================================
 * Lowering to P1 TriPiPromptRequest + P2 TriPiReqOptions (with Tool Dedup)
 * ============================================================================ */

static const char *lookup_tool_name_in_jmsgs(const TriPiJson *jmsgs, const char *call_id) {
    if (!jmsgs || jmsgs->type != TRIPI_JSON_ARRAY || !call_id || !call_id[0]) return NULL;
    for (size_t i = jmsgs->v.arr.len; i > 0u; i--) {
        const TriPiJson *m = jmsgs->v.arr.items[i - 1u];
        if (!m || m->type != TRIPI_JSON_OBJECT) continue;
        const TriPiJson *jtcs = tripi_json_get(m, "tool_calls");
        if (!jtcs || jtcs->type != TRIPI_JSON_ARRAY) continue;
        for (size_t k = 0; k < jtcs->v.arr.len; k++) {
            const TriPiJson *tc = jtcs->v.arr.items[k];
            const char *id = tripi_json_get_str(tc, "id", NULL);
            if (id && strcmp(id, call_id) == 0) {
                const TriPiJson *fn = tripi_json_get(tc, "function");
                return fn ? tripi_json_get_str(fn, "name", NULL) : NULL;
            }
        }
    }
    return NULL;
}

typedef struct {
    const char *call_id;
    const char *output;
    size_t      output_len;
} SeenToolOut;

static int find_seen_tool_out(const SeenToolOut *arr, size_t n, const char *call_id) {
    for (size_t i = 0; i < n; i++) {
        if (arr[i].call_id && strcmp(arr[i].call_id, call_id) == 0) return (int)i;
    }
    return -1;
}

int tripi_responses_build_prompt_req(const TriPiResponsesParsedReq *parsed,
                                     const TriPiResponseChain *chain_opt,
                                     const char *tenant_id,
                                     const TriPiGenParams *default_gp_opt,
                                     TriPiPromptRequest *out_preq,
                                     TriPiGenParams *out_gp,
                                     TriPiReqOptions *out_opts,
                                     TriPiJson **out_owned_jmsgs,
                                     TriPiJson **out_persist_delta_opt,
                                     TriPiResponsesError *err) {
    if (err) memset(err, 0, sizeof(*err));
    if (out_persist_delta_opt) *out_persist_delta_opt = NULL;
    if (!parsed || !out_preq || !out_gp || !out_opts || !out_owned_jmsgs) {
        resp_set_err(err, 400, "invalid_request_error", "invalid_request", NULL,
                     "invalid arguments to build_prompt_req");
        return -1;
    }
    *out_owned_jmsgs = NULL;
    tripi_prompt_req_init_default(out_preq, TRIPI_PROMPT_CLIENT_OPENAI);
    tripi_req_opts_init_default(out_opts);

    if (default_gp_opt) {
        *out_gp = *default_gp_opt;
    } else {
        memset(out_gp, 0, sizeof(*out_gp));
        out_gp->max_new        = 256;
        out_gp->temperature    = 0.7f;
        out_gp->top_k          = 40;
        out_gp->top_p          = 0.95f;
        out_gp->repeat_penalty = 1.0f;
    }

    if (parsed->has_max_output_tokens) out_gp->max_new = parsed->max_output_tokens;
    if (parsed->has_temperature)       out_gp->temperature = parsed->temperature;
    if (parsed->has_top_p)             out_gp->top_p = parsed->top_p;
    if (parsed->has_seed)              out_gp->seed = parsed->seed;

    /* Assemble canonical OpenAI messages array:
     *   [effective_instructions?, chain_opt->messages..., deduplicated parsed->jdelta_input_msgs...]
     * Guarantees exact byte/token parity between explicit full history and P6 continuation! */
    const char *eff_inst = (parsed->instructions && parsed->instructions_len > 0u)
                         ? parsed->instructions
                         : ((chain_opt && chain_opt->instructions && chain_opt->instructions_len > 0u)
                            ? chain_opt->instructions : NULL);
    size_t eff_inst_len = (parsed->instructions && parsed->instructions_len > 0u)
                        ? parsed->instructions_len
                        : ((chain_opt && chain_opt->instructions) ? chain_opt->instructions_len : 0u);

    size_t seen_cap = (chain_opt ? chain_opt->n_answered_tools : 0u) +
                      (parsed->jdelta_input_msgs ? parsed->jdelta_input_msgs->v.arr.len : 0u) + 4u;
    SeenToolOut *seen = (SeenToolOut *)calloc(seen_cap, sizeof(SeenToolOut));
    if (!seen) {
        resp_set_err(err, 500, "server_error", "out_of_memory", NULL, "out of memory");
        return -1;
    }
    size_t n_seen = 0u;
    if (chain_opt) {
        for (size_t i = 0; i < chain_opt->n_answered_tools; i++) {
            seen[n_seen].call_id    = chain_opt->answered_tools[i].call_id;
            seen[n_seen].output     = chain_opt->answered_tools[i].output;
            seen[n_seen].output_len = chain_opt->answered_tools[i].output_len;
            n_seen++;
        }
    }

    TriPiJsonBuf jb, djb;
    tripi_jb_init(&jb, 1024u);
    tripi_jb_init(&djb, 512u);
    if (!jb.buf || !djb.buf) {
        tripi_jb_free(&jb);
        tripi_jb_free(&djb);
        free(seen);
        resp_set_err(err, 500, "server_error", "out_of_memory", NULL, "out of memory");
        return -1;
    }
    tripi_jb_putc(&jb, '[');
    tripi_jb_putc(&djb, '[');
    size_t emitted = 0u;
    size_t delta_emitted = 0u;

    if (eff_inst && eff_inst_len > 0u) {
        tripi_jb_puts(&jb, "{\"role\":\"system\",\"content\":");
        tripi_jb_str(&jb, eff_inst, eff_inst_len);
        tripi_jb_putc(&jb, '}');
        emitted++;
    }

    if (chain_opt && chain_opt->messages && chain_opt->messages->type == TRIPI_JSON_ARRAY) {
        for (size_t i = 0; i < chain_opt->messages->v.arr.len; i++) {
            if (emitted++ > 0u) tripi_jb_putc(&jb, ',');
            tripi_jb_json(&jb, chain_opt->messages->v.arr.items[i]);
        }
    }

    if (parsed->jdelta_input_msgs && parsed->jdelta_input_msgs->type == TRIPI_JSON_ARRAY) {
        for (size_t i = 0; i < parsed->jdelta_input_msgs->v.arr.len; i++) {
            const TriPiJson *m = parsed->jdelta_input_msgs->v.arr.items[i];
            if (!m || m->type != TRIPI_JSON_OBJECT) continue;
            const char *role = tripi_json_get_str(m, "role", "");
            if (strcmp(role, "tool") == 0) {
                const char *cid = tripi_json_get_str(m, "tool_call_id", NULL);
                const TriPiJson *jc = tripi_json_get(m, "content");
                const char *cs = (jc && jc->type == TRIPI_JSON_STRING && jc->v.str.s)
                               ? jc->v.str.s : "";
                size_t clen = (jc && jc->type == TRIPI_JSON_STRING) ? jc->v.str.len : 0u;
                if (cid && cid[0]) {
                    int prev = find_seen_tool_out(seen, n_seen, cid);
                    if (prev >= 0) {
                        if (seen[prev].output_len == clen &&
                            (clen == 0u || memcmp(seen[prev].output, cs, clen) == 0)) {
                            /* Idempotent resent identical tool output -> do NOT duplicate! */
                            continue;
                        }
                        /* Conflicting duplicate output for already-answered call_id -> reject 400 */
                        tripi_jb_free(&jb);
                        tripi_jb_free(&djb);
                        free(seen);
                        resp_set_err(err, 400, "invalid_request_error", "duplicate_tool_output",
                                     "input",
                                     "conflicting duplicate function_call_output for call_id '%s'",
                                     cid);
                        return -1;
                    }
                    seen[n_seen].call_id    = cid;
                    seen[n_seen].output     = cs;
                    seen[n_seen].output_len = clen;
                    n_seen++;
                }

                /* Enrich tool message with function name from ancestor chain if not already set */
                const char *tname = tripi_json_get_str(m, "name", NULL);
                if ((!tname || !tname[0]) && cid && chain_opt && chain_opt->messages) {
                    tname = lookup_tool_name_in_jmsgs(chain_opt->messages, cid);
                }
                if (emitted++ > 0u) tripi_jb_putc(&jb, ',');
                if (delta_emitted++ > 0u) tripi_jb_putc(&djb, ',');
                if (tname && tname[0] && !tripi_json_get(m, "name")) {
                    TriPiJsonBuf one;
                    tripi_jb_init(&one, clen + 128u);
                    if (one.buf) {
                        tripi_jb_puts(&one, "{\"role\":\"tool\",\"content\":");
                        tripi_jb_str(&one, cs, clen);
                        tripi_jb_puts(&one, ",\"tool_call_id\":");
                        tripi_jb_cstr(&one, cid ? cid : "");
                        tripi_jb_puts(&one, ",\"name\":");
                        tripi_jb_cstr(&one, tname);
                        tripi_jb_putc(&one, '}');
                        tripi_jb_raw(&jb, one.buf, one.len);
                        tripi_jb_raw(&djb, one.buf, one.len);
                        tripi_jb_free(&one);
                    }
                } else {
                    tripi_jb_json(&jb, m);
                    tripi_jb_json(&djb, m);
                }
            } else {
                if (emitted++ > 0u) tripi_jb_putc(&jb, ',');
                if (delta_emitted++ > 0u) tripi_jb_putc(&djb, ',');
                tripi_jb_json(&jb, m);
                tripi_jb_json(&djb, m);
            }
        }
    }
    tripi_jb_putc(&jb, ']');
    tripi_jb_putc(&djb, ']');
    free(seen);

    TriPiJson *jmsgs = jb.buf ? tripi_json_parse(jb.buf, jb.len) : NULL;
    tripi_jb_free(&jb);
    TriPiJson *jdelta = (out_persist_delta_opt && djb.buf)
                      ? tripi_json_parse(djb.buf, djb.len) : NULL;
    tripi_jb_free(&djb);
    if (!jmsgs || jmsgs->type != TRIPI_JSON_ARRAY || jmsgs->v.arr.len == 0u ||
        (out_persist_delta_opt && (!jdelta || jdelta->type != TRIPI_JSON_ARRAY))) {
        tripi_json_free(jmsgs);
        tripi_json_free(jdelta);
        resp_set_err(err, 400, "invalid_request_error", "invalid_value", "input",
                     "no messages remain after canonicalization");
        return -1;
    }

    *out_owned_jmsgs = jmsgs;
    if (out_persist_delta_opt) *out_persist_delta_opt = jdelta;

    /* Populate P1 TriPiPromptRequest */
    out_preq->is_chat             = true;
    out_preq->raw                 = false;
    out_preq->jmsgs               = jmsgs;
    out_preq->jtools              = parsed->jtools_norm;
    out_preq->jtool_choice        = parsed->jtool_choice_norm;
    out_preq->parallel_tool_calls = parsed->parallel_tool_calls;
    out_preq->max_tool_calls      = parsed->max_tool_calls;
    out_preq->jresponse_format    = parsed->jresponse_format;
    out_preq->jstop               = parsed->jstop;
    out_preq->max_new             = out_gp->max_new;
    out_preq->tenant_id           = tenant_id;
    out_preq->media_placeholder_only = parsed->has_inline_media;

    if (parsed->has_reasoning_effort) {
        if (strcmp(parsed->reasoning_effort, "none") == 0) {
            out_preq->enable_thinking          = false;
            out_preq->enable_thinking_explicit = true;
        } else {
            out_preq->enable_thinking          = true;
            out_preq->enable_thinking_explicit = true;
            out_preq->reasoning_obj_effort     = parsed->reasoning_effort;
        }
    }

    /* Populate P2 TriPiReqOptions hooks (text.format schema constraint, top_logprobs, tenant) */
    if (tenant_id && tenant_id[0]) {
        if (tripi_req_opts_set_tenant_id(out_opts, tenant_id) != 0) {
            tripi_json_free(jmsgs);
            *out_owned_jmsgs = NULL;
            if (out_persist_delta_opt) {
                tripi_json_free(*out_persist_delta_opt);
                *out_persist_delta_opt = NULL;
            }
            tripi_req_opts_destroy(out_opts);
            resp_set_err(err, 500, "server_error", "out_of_memory", NULL, "out of memory");
            return -1;
        }
    }
    if (parsed->text_format_kind == TRIPI_RESP_TEXT_FMT_JSON_SCHEMA &&
        parsed->text_format_schema_json && parsed->text_format_schema_len > 0u) {
        if (tripi_req_opts_set_constraint(out_opts, TRIPI_CONSTRAINT_JSON_SCHEMA,
                                          parsed->text_format_schema_json,
                                          parsed->text_format_schema_len,
                                          parsed->text_format_strict) != 0) {
            tripi_json_free(jmsgs);
            *out_owned_jmsgs = NULL;
            if (out_persist_delta_opt) {
                tripi_json_free(*out_persist_delta_opt);
                *out_persist_delta_opt = NULL;
            }
            tripi_req_opts_destroy(out_opts);
            resp_set_err(err, 500, "server_error", "out_of_memory", NULL, "out of memory");
            return -1;
        }
    } else if (parsed->text_format_kind == TRIPI_RESP_TEXT_FMT_JSON_OBJECT) {
        static const char k_obj_schema[] = "{\"type\":\"object\"}";
        if (tripi_req_opts_set_constraint(out_opts, TRIPI_CONSTRAINT_JSON_SCHEMA,
                                          k_obj_schema, sizeof(k_obj_schema) - 1u, false) != 0) {
            tripi_json_free(jmsgs);
            *out_owned_jmsgs = NULL;
            if (out_persist_delta_opt) {
                tripi_json_free(*out_persist_delta_opt);
                *out_persist_delta_opt = NULL;
            }
            tripi_req_opts_destroy(out_opts);
            resp_set_err(err, 500, "server_error", "out_of_memory", NULL, "out of memory");
            return -1;
        }
    }
    if (parsed->has_top_logprobs && parsed->top_logprobs > 0) {
        out_opts->logprobs     = true;
        out_opts->top_logprobs = parsed->top_logprobs;
    }

    return 0;
}

/* ============================================================================
 * Output Formatting (Non-Streaming & Canonical Assistant Export)
 * ============================================================================ */

static int32_t count_reasoning_tokens(const TriPiTokenizer *tok,
                                      const char *reasoning,
                                      size_t len,
                                      int32_t output_tokens) {
    if (!reasoning || len == 0u || output_tokens <= 0) return 0;
    if (!tok) return 0;
    int32_t *ids = NULL;
    int32_t n = tripi_tok_encode(tok, reasoning, len, 0, false, &ids);
    free(ids);
    if (n <= 0) return 0;
    if (n > output_tokens) n = output_tokens;
    return n;
}

static void format_output_item_json(const TriPiRespOutputItem *it, TriPiJsonBuf *jb) {
    if (it->kind == TRIPI_RESP_ITEM_REASONING) {
        tripi_jb_puts(jb, "{\"id\":");
        tripi_jb_cstr(jb, it->id);
        tripi_jb_puts(jb, ",\"type\":\"reasoning\",\"status\":");
        tripi_jb_cstr(jb, it->status[0] ? it->status : "completed");
        tripi_jb_puts(jb, ",\"summary\":[{\"type\":\"summary_text\",\"text\":");
        tripi_jb_str(jb, it->text ? it->text : "", it->text_len);
        tripi_jb_puts(jb, "}]}");
    } else if (it->kind == TRIPI_RESP_ITEM_MESSAGE) {
        tripi_jb_puts(jb, "{\"id\":");
        tripi_jb_cstr(jb, it->id);
        tripi_jb_puts(jb, ",\"type\":\"message\",\"status\":");
        tripi_jb_cstr(jb, it->status[0] ? it->status : "completed");
        tripi_jb_puts(jb, ",\"role\":\"assistant\",\"content\":[{\"type\":\"output_text\",\"text\":");
        tripi_jb_str(jb, it->text ? it->text : "", it->text_len);
        tripi_jb_puts(jb, ",\"annotations\":[]}]}");
    } else if (it->kind == TRIPI_RESP_ITEM_FUNCTION_CALL) {
        tripi_jb_puts(jb, "{\"id\":");
        tripi_jb_cstr(jb, it->id);
        tripi_jb_puts(jb, ",\"type\":\"function_call\",\"status\":");
        tripi_jb_cstr(jb, it->status[0] ? it->status : "completed");
        tripi_jb_puts(jb, ",\"call_id\":");
        tripi_jb_cstr(jb, it->call_id);
        tripi_jb_puts(jb, ",\"name\":");
        tripi_jb_cstr(jb, it->name ? it->name : "");
        tripi_jb_puts(jb, ",\"arguments\":");
        tripi_jb_str(jb, it->arguments ? it->arguments : "{}", it->arguments ? it->arguments_len : 2u);
        tripi_jb_putc(jb, '}');
    }
}

int tripi_responses_format_json(const TriPiResponsesResult *res, TriPiJsonBuf *jb) {
    if (!res || !jb) return -1;
    tripi_jb_puts(jb, "{\"id\":");
    tripi_jb_cstr(jb, res->id);
    tripi_jb_printf(jb, ",\"object\":\"response\",\"created_at\":%lld,\"status\":",
                    (long long)res->created_at);
    tripi_jb_cstr(jb, tripi_responses_status_str(res->status));

    /* error */
    tripi_jb_puts(jb, ",\"error\":");
    if (res->status == TRIPI_RESP_STATUS_FAILED) {
        tripi_jb_puts(jb, "{\"code\":");
        tripi_jb_cstr(jb, res->error_code[0] ? res->error_code : "server_error");
        tripi_jb_puts(jb, ",\"message\":");
        tripi_jb_cstr(jb, res->error_message[0] ? res->error_message : "response failed");
        tripi_jb_putc(jb, '}');
    } else {
        tripi_jb_puts(jb, "null");
    }

    /* incomplete_details */
    tripi_jb_puts(jb, ",\"incomplete_details\":");
    if (res->status == TRIPI_RESP_STATUS_INCOMPLETE) {
        tripi_jb_puts(jb, "{\"reason\":");
        tripi_jb_cstr(jb, res->incomplete_reason[0] ? res->incomplete_reason : "max_output_tokens");
        tripi_jb_putc(jb, '}');
    } else {
        tripi_jb_puts(jb, "null");
    }

    /* instructions */
    tripi_jb_puts(jb, ",\"instructions\":");
    if (res->instructions && res->instructions_len > 0u) {
        tripi_jb_str(jb, res->instructions, res->instructions_len);
    } else {
        tripi_jb_puts(jb, "null");
    }

    /* max_output_tokens */
    tripi_jb_puts(jb, ",\"max_output_tokens\":");
    if (res->has_max_output_tokens) tripi_jb_printf(jb, "%d", (int)res->max_output_tokens);
    else tripi_jb_puts(jb, "null");

    /* model */
    tripi_jb_puts(jb, ",\"model\":");
    tripi_jb_cstr(jb, res->model);

    /* output[] */
    tripi_jb_puts(jb, ",\"output\":[");
    for (size_t i = 0; i < res->n_items; i++) {
        if (i > 0u) tripi_jb_putc(jb, ',');
        format_output_item_json(&res->items[i], jb);
    }
    tripi_jb_putc(jb, ']');

    /* parallel_tool_calls & previous_response_id */
    tripi_jb_printf(jb, ",\"parallel_tool_calls\":%s,\"previous_response_id\":",
                    res->parallel_tool_calls ? "true" : "false");
    if (res->previous_response_id[0]) tripi_jb_cstr(jb, res->previous_response_id);
    else tripi_jb_puts(jb, "null");

    /* reasoning */
    tripi_jb_puts(jb, ",\"reasoning\":{\"effort\":");
    if (res->reasoning_effort[0]) tripi_jb_cstr(jb, res->reasoning_effort);
    else tripi_jb_puts(jb, "null");
    tripi_jb_puts(jb, ",\"summary\":");
    if (res->reasoning_summary[0]) tripi_jb_cstr(jb, res->reasoning_summary);
    else tripi_jb_puts(jb, "null");
    tripi_jb_putc(jb, '}');

    /* store & temperature */
    tripi_jb_printf(jb, ",\"store\":%s,\"temperature\":", res->store ? "true" : "false");
    if (res->has_temperature) tripi_jb_printf(jb, "%.6g", (double)res->temperature);
    else tripi_jb_puts(jb, "null");

    /* text.format */
    tripi_jb_puts(jb, ",\"text\":{\"format\":");
    if (res->jtext_format_raw) tripi_jb_json(jb, res->jtext_format_raw);
    else tripi_jb_puts(jb, "{\"type\":\"text\"}");
    tripi_jb_putc(jb, '}');

    /* tool_choice & tools */
    tripi_jb_puts(jb, ",\"tool_choice\":");
    if (res->jtool_choice_raw) tripi_jb_json(jb, res->jtool_choice_raw);
    else tripi_jb_puts(jb, "\"auto\"");
    tripi_jb_puts(jb, ",\"tools\":");
    if (res->jtools_raw) tripi_jb_json(jb, res->jtools_raw);
    else tripi_jb_puts(jb, "[]");

    /* top_p & truncation */
    tripi_jb_puts(jb, ",\"top_p\":");
    if (res->has_top_p) tripi_jb_printf(jb, "%.6g", (double)res->top_p);
    else tripi_jb_puts(jb, "null");
    tripi_jb_puts(jb, ",\"truncation\":");
    tripi_jb_cstr(jb, res->truncation[0] ? res->truncation : "disabled");

    /* usage */
    tripi_jb_puts(jb, ",\"usage\":");
    if (res->has_usage) {
        int32_t in_tok  = res->input_tokens > 0 ? res->input_tokens : 0;
        int32_t c_tok   = res->cached_tokens > 0 ? res->cached_tokens : 0;
        int32_t out_tok = res->output_tokens > 0 ? res->output_tokens : 0;
        int32_t r_tok   = res->reasoning_tokens > 0 ? res->reasoning_tokens : 0;
        if (c_tok > in_tok) c_tok = in_tok;
        if (r_tok > out_tok) r_tok = out_tok;
        int32_t tot_tok = (res->total_tokens > 0) ? res->total_tokens : (in_tok + out_tok);
        tripi_jb_printf(jb,
            "{\"input_tokens\":%d,\"input_tokens_details\":{\"cached_tokens\":%d},"
            "\"output_tokens\":%d,\"output_tokens_details\":{\"reasoning_tokens\":%d},"
            "\"total_tokens\":%d}",
            (int)in_tok, (int)c_tok, (int)out_tok, (int)r_tok, (int)tot_tok);
    } else {
        tripi_jb_puts(jb, "null");
    }

    /* metadata */
    tripi_jb_puts(jb, ",\"metadata\":");
    if (res->jmetadata) tripi_jb_json(jb, res->jmetadata);
    else tripi_jb_puts(jb, "{}");

    tripi_jb_putc(jb, '}');
    return jb->buf ? 0 : -1;
}

static int result_copy_req_meta(const TriPiResponsesParsedReq *parsed,
                                const char *response_id,
                                const char *model_id,
                                int64_t created_at,
                                TriPiResponsesResult *out) {
    memset(out, 0, sizeof(*out));
    snprintf(out->id, sizeof(out->id), "%s", response_id ? response_id : "");
    snprintf(out->model, sizeof(out->model), "%s",
             (model_id && model_id[0]) ? model_id : (parsed ? parsed->model : ""));
    out->created_at = created_at;
    snprintf(out->truncation, sizeof(out->truncation), "disabled");
    out->parallel_tool_calls = parsed ? parsed->parallel_tool_calls : true;

    if (!parsed) return 0;
    if (parsed->instructions && parsed->instructions_len > 0u) {
        out->instructions = resp_dup_n(parsed->instructions, parsed->instructions_len);
        if (!out->instructions) return -1;
        out->instructions_len = parsed->instructions_len;
    }
    if (parsed->has_previous_response_id) {
        snprintf(out->previous_response_id, sizeof(out->previous_response_id), "%s",
                 parsed->previous_response_id);
    }
    out->store                 = parsed->effective_store;
    out->max_output_tokens     = parsed->max_output_tokens;
    out->has_max_output_tokens = parsed->has_max_output_tokens;
    out->temperature           = parsed->temperature;
    out->has_temperature       = parsed->has_temperature;
    out->top_p                 = parsed->top_p;
    out->has_top_p             = parsed->has_top_p;
    snprintf(out->reasoning_effort, sizeof(out->reasoning_effort), "%s", parsed->reasoning_effort);
    snprintf(out->reasoning_summary, sizeof(out->reasoning_summary), "%s", parsed->reasoning_summary);
    if (parsed->jtools_raw)       out->jtools_raw       = resp_json_clone(parsed->jtools_raw);
    if (parsed->jtool_choice_raw) out->jtool_choice_raw = resp_json_clone(parsed->jtool_choice_raw);
    if (parsed->jtext_format_raw) out->jtext_format_raw = resp_json_clone(parsed->jtext_format_raw);
    if (parsed->jmetadata)        out->jmetadata        = resp_json_clone(parsed->jmetadata);
    return 0;
}

int tripi_responses_build_result(const TriPiResponsesParsedReq *parsed,
                                 const TriPiPromptCompletionResult *comp,
                                 const TriPiTokenizer *tok_opt,
                                 const char *response_id,
                                 const char *model_id,
                                 int64_t created_at,
                                 TriPiResponsesResult *out) {
    if (!parsed || !comp || !response_id || !out) return -1;
    if (result_copy_req_meta(parsed, response_id, model_id, created_at, out) != 0) {
        tripi_responses_result_free(out);
        return -1;
    }

    /* Map P1 finish_reason to Responses status & incomplete_details */
    if (comp->cancelled || strcmp(comp->finish_reason, "cancelled") == 0) {
        out->status = TRIPI_RESP_STATUS_CANCELLED;
    } else if (strcmp(comp->finish_reason, "length") == 0) {
        out->status = TRIPI_RESP_STATUS_INCOMPLETE;
        snprintf(out->incomplete_reason, sizeof(out->incomplete_reason), "max_output_tokens");
    } else if (strcmp(comp->finish_reason, "content_filter") == 0) {
        out->status = TRIPI_RESP_STATUS_INCOMPLETE;
        snprintf(out->incomplete_reason, sizeof(out->incomplete_reason), "content_filter");
    } else {
        out->status = TRIPI_RESP_STATUS_COMPLETED;
    }

    const char *item_status = (out->status == TRIPI_RESP_STATUS_COMPLETED)
                            ? "completed" : "incomplete";

    bool has_reasoning = (comp->parsed.thinking && comp->parsed.thinking_len > 0u);
    bool has_text      = (comp->parsed.text && comp->parsed.text_len > 0u);
    size_t n_calls     = (comp->parsed.n_tool_calls > 0) ? (size_t)comp->parsed.n_tool_calls : 0u;
    size_t n_items     = (has_reasoning ? 1u : 0u) + (has_text ? 1u : 0u) + n_calls;

    if (n_items > 0u) {
        out->items = (TriPiRespOutputItem *)calloc(n_items, sizeof(TriPiRespOutputItem));
        if (!out->items) {
            tripi_responses_result_free(out);
            return -1;
        }
        size_t idx = 0u;
        if (has_reasoning) {
            TriPiRespOutputItem *it = &out->items[idx++];
            it->kind = TRIPI_RESP_ITEM_REASONING;
            (void)tripi_response_store_generate_id("rs_", it->id, sizeof(it->id));
            snprintf(it->status, sizeof(it->status), "%s", item_status);
            it->text     = resp_dup_n(comp->parsed.thinking, comp->parsed.thinking_len);
            it->text_len = comp->parsed.thinking_len;
            if (!it->text) {
                out->n_items = idx;
                tripi_responses_result_free(out);
                return -1;
            }
        }
        if (has_text) {
            TriPiRespOutputItem *it = &out->items[idx++];
            it->kind = TRIPI_RESP_ITEM_MESSAGE;
            (void)tripi_response_store_generate_id("msg_", it->id, sizeof(it->id));
            snprintf(it->status, sizeof(it->status), "%s", item_status);
            it->text     = resp_dup_n(comp->parsed.text, comp->parsed.text_len);
            it->text_len = comp->parsed.text_len;
            if (!it->text) {
                out->n_items = idx;
                tripi_responses_result_free(out);
                return -1;
            }
        }
        for (size_t k = 0; k < n_calls; k++) {
            const TriPiParsedToolCall *tc = &comp->parsed.tool_calls[k];
            TriPiRespOutputItem *it = &out->items[idx++];
            it->kind = TRIPI_RESP_ITEM_FUNCTION_CALL;
            (void)tripi_response_store_generate_id("fc_", it->id, sizeof(it->id));
            (void)tripi_response_store_generate_id("call_", it->call_id, sizeof(it->call_id));
            snprintf(it->status, sizeof(it->status), "%s", item_status);
            it->name          = strdup(tc->name ? tc->name : "");
            const char *args  = tc->arguments ? tc->arguments : "{}";
            it->arguments_len = strlen(args);
            it->arguments     = resp_dup_n(args, it->arguments_len);
            if (!it->name || !it->arguments) {
                out->n_items = idx;
                tripi_responses_result_free(out);
                return -1;
            }
        }
        out->n_items = idx;
    }

    out->has_usage        = true;
    out->input_tokens     = comp->prompt_tokens;
    out->cached_tokens    = comp->cached_tokens;
    out->output_tokens    = comp->completion_tokens;
    out->reasoning_tokens = has_reasoning
                          ? count_reasoning_tokens(tok_opt, comp->parsed.thinking,
                                                   comp->parsed.thinking_len,
                                                   comp->completion_tokens)
                          : 0;
    out->total_tokens     = comp->prompt_tokens + comp->completion_tokens;
    return 0;
}

void tripi_responses_result_free(TriPiResponsesResult *res) {
    if (!res) return;
    free(res->instructions);
    tripi_json_free(res->jtools_raw);
    tripi_json_free(res->jtool_choice_raw);
    tripi_json_free(res->jtext_format_raw);
    tripi_json_free(res->jmetadata);
    for (size_t i = 0; i < res->n_items; i++) {
        free(res->items[i].text);
        free(res->items[i].name);
        free(res->items[i].arguments);
    }
    free(res->items);
    memset(res, 0, sizeof(*res));
}

int tripi_responses_build_canonical_output_msgs(const TriPiResponsesResult *res,
                                                TriPiJson **out_msgs) {
    if (!out_msgs) return -1;
    *out_msgs = NULL;
    if (!res) return -1;

    /* Collect ONLY visible assistant message text and function_calls (NEVER hidden reasoning!) */
    TriPiJsonBuf text_accum;
    tripi_jb_init(&text_accum, 128u);
    if (!text_accum.buf) return -1;

    size_t n_fcs = 0u;
    for (size_t i = 0; i < res->n_items; i++) {
        if (res->items[i].kind == TRIPI_RESP_ITEM_MESSAGE && res->items[i].text_len > 0u) {
            tripi_jb_raw(&text_accum, res->items[i].text, res->items[i].text_len);
        } else if (res->items[i].kind == TRIPI_RESP_ITEM_FUNCTION_CALL) {
            n_fcs++;
        }
    }

    if (text_accum.len == 0u && n_fcs == 0u) {
        tripi_jb_free(&text_accum);
        *out_msgs = tripi_json_parse("[]", 2u);
        return *out_msgs ? 0 : -1;
    }

    TriPiJsonBuf jb;
    tripi_jb_init(&jb, text_accum.len + 256u);
    if (!jb.buf) {
        tripi_jb_free(&text_accum);
        return -1;
    }
    tripi_jb_puts(&jb, "[{\"role\":\"assistant\",\"content\":");
    tripi_jb_str(&jb, text_accum.buf, text_accum.len);
    tripi_jb_free(&text_accum);

    if (n_fcs > 0u) {
        tripi_jb_puts(&jb, ",\"tool_calls\":[");
        size_t emitted = 0u;
        for (size_t i = 0; i < res->n_items; i++) {
            if (res->items[i].kind != TRIPI_RESP_ITEM_FUNCTION_CALL) continue;
            if (emitted++ > 0u) tripi_jb_putc(&jb, ',');
            tripi_jb_puts(&jb, "{\"id\":");
            tripi_jb_cstr(&jb, res->items[i].call_id);
            tripi_jb_puts(&jb, ",\"type\":\"function\",\"function\":{\"name\":");
            tripi_jb_cstr(&jb, res->items[i].name ? res->items[i].name : "");
            tripi_jb_puts(&jb, ",\"arguments\":");
            tripi_jb_str(&jb, res->items[i].arguments ? res->items[i].arguments : "{}",
                         res->items[i].arguments ? res->items[i].arguments_len : 2u);
            tripi_jb_puts(&jb, "}}");
        }
        tripi_jb_putc(&jb, ']');
    }
    tripi_jb_puts(&jb, "}]");

    *out_msgs = jb.buf ? tripi_json_parse(jb.buf, jb.len) : NULL;
    tripi_jb_free(&jb);
    return *out_msgs ? 0 : -1;
}

/* ============================================================================
 * Strictly Ordered OpenAI Responses SSE Emitter (TriPiResponsesStream)
 * ============================================================================ */

typedef enum {
    STREAM_ACTIVE_NONE = 0,
    STREAM_ACTIVE_REASONING,
    STREAM_ACTIVE_MESSAGE,
    STREAM_ACTIVE_FUNCTION_CALL,
} StreamActiveKind;

struct TriPiResponsesStream {
    TriPiResponsesResult    res;
    size_t                  items_cap;
    TriPiResponsesSseSinkFn sink;
    void                   *sink_user;
    uint64_t                seq;
    bool                    begun;
    bool                    terminal;

    StreamActiveKind        active_kind;
    size_t                  active_output_index;
    int                     active_tool_index;
    TriPiJsonBuf            active_accum;

    TriPiJsonBuf            all_reasoning;
    TriPiJsonBuf            all_message;
};

static void stream_emit_event(TriPiResponsesStream *st,
                              const char *event_name,
                              const char *payload_fields_json,
                              size_t payload_fields_len) {
    TriPiJsonBuf ev;
    tripi_jb_init(&ev, payload_fields_len + 128u);
    if (!ev.buf) return;
    tripi_jb_puts(&ev, "event: ");
    tripi_jb_puts(&ev, event_name);
    tripi_jb_puts(&ev, "\ndata: {\"type\":");
    tripi_jb_cstr(&ev, event_name);
    tripi_jb_printf(&ev, ",\"sequence_number\":%llu", (unsigned long long)st->seq++);
    if (payload_fields_json && payload_fields_len > 0u) {
        tripi_jb_putc(&ev, ',');
        tripi_jb_raw(&ev, payload_fields_json, payload_fields_len);
    }
    tripi_jb_puts(&ev, "}\n\n");
    if (ev.buf && st->sink) {
        st->sink(ev.buf, ev.len, st->sink_user);
    }
    tripi_jb_free(&ev);
}

static int stream_push_item(TriPiResponsesStream *st, const TriPiRespOutputItem *item) {
    if (st->res.n_items == st->items_cap) {
        size_t ncap = st->items_cap ? st->items_cap * 2u : 4u;
        TriPiRespOutputItem *na = (TriPiRespOutputItem *)realloc(
            st->res.items, ncap * sizeof(TriPiRespOutputItem));
        if (!na) return -1;
        st->res.items = na;
        st->items_cap = ncap;
    }
    st->res.items[st->res.n_items++] = *item;
    return 0;
}

static int stream_close_active_item(TriPiResponsesStream *st, const char *final_item_status) {
    if (st->active_kind == STREAM_ACTIVE_NONE) return 0;

    size_t oidx = st->active_output_index;
    TriPiRespOutputItem *it = &st->res.items[oidx];
    const char *st_str = (final_item_status && final_item_status[0])
                       ? final_item_status : "completed";
    snprintf(it->status, sizeof(it->status), "%s", st_str);

    TriPiJsonBuf fb;
    tripi_jb_init(&fb, st->active_accum.len + 256u);
    if (!fb.buf) return -1;

    if (st->active_kind == STREAM_ACTIVE_REASONING) {
        free(it->text);
        it->text     = resp_dup_n(st->active_accum.buf ? st->active_accum.buf : "",
                                  st->active_accum.len);
        it->text_len = st->active_accum.len;
        if (!it->text) { tripi_jb_free(&fb); return -1; }

        /* 1. response.reasoning_summary_text.done */
        tripi_jb_puts(&fb, "\"item_id\":");
        tripi_jb_cstr(&fb, it->id);
        tripi_jb_printf(&fb, ",\"output_index\":%zu,\"summary_index\":0,\"text\":", oidx);
        tripi_jb_str(&fb, it->text, it->text_len);
        stream_emit_event(st, "response.reasoning_summary_text.done", fb.buf, fb.len);

        /* 2. response.reasoning_summary_part.done */
        fb.len = 0u;
        tripi_jb_puts(&fb, "\"item_id\":");
        tripi_jb_cstr(&fb, it->id);
        tripi_jb_printf(&fb, ",\"output_index\":%zu,\"summary_index\":0,"
                        "\"part\":{\"type\":\"summary_text\",\"text\":", oidx);
        tripi_jb_str(&fb, it->text, it->text_len);
        tripi_jb_puts(&fb, "}");
        stream_emit_event(st, "response.reasoning_summary_part.done", fb.buf, fb.len);
    } else if (st->active_kind == STREAM_ACTIVE_MESSAGE) {
        free(it->text);
        it->text     = resp_dup_n(st->active_accum.buf ? st->active_accum.buf : "",
                                  st->active_accum.len);
        it->text_len = st->active_accum.len;
        if (!it->text) { tripi_jb_free(&fb); return -1; }

        /* 1. response.output_text.done */
        tripi_jb_puts(&fb, "\"item_id\":");
        tripi_jb_cstr(&fb, it->id);
        tripi_jb_printf(&fb, ",\"output_index\":%zu,\"content_index\":0,\"text\":", oidx);
        tripi_jb_str(&fb, it->text, it->text_len);
        stream_emit_event(st, "response.output_text.done", fb.buf, fb.len);

        /* 2. response.content_part.done */
        fb.len = 0u;
        tripi_jb_puts(&fb, "\"item_id\":");
        tripi_jb_cstr(&fb, it->id);
        tripi_jb_printf(&fb, ",\"output_index\":%zu,\"content_index\":0,"
                        "\"part\":{\"type\":\"output_text\",\"text\":", oidx);
        tripi_jb_str(&fb, it->text, it->text_len);
        tripi_jb_puts(&fb, ",\"annotations\":[]}");
        stream_emit_event(st, "response.content_part.done", fb.buf, fb.len);
    } else if (st->active_kind == STREAM_ACTIVE_FUNCTION_CALL) {
        free(it->arguments);
        bool is_comp = (strcmp(st_str, "completed") == 0);
        const char *abuf = (st->active_accum.buf && st->active_accum.len > 0u)
                         ? st->active_accum.buf : (is_comp ? "{}" : "");
        size_t alen = (st->active_accum.buf && st->active_accum.len > 0u)
                    ? st->active_accum.len : (is_comp ? 2u : 0u);
        it->arguments     = resp_dup_n(abuf, alen);
        it->arguments_len = alen;
        if (!it->arguments) { tripi_jb_free(&fb); return -1; }

        /* 1. response.function_call_arguments.done */
        tripi_jb_puts(&fb, "\"item_id\":");
        tripi_jb_cstr(&fb, it->id);
        tripi_jb_printf(&fb, ",\"output_index\":%zu,\"name\":", oidx);
        tripi_jb_cstr(&fb, it->name ? it->name : "");
        tripi_jb_puts(&fb, ",\"arguments\":");
        tripi_jb_str(&fb, it->arguments, it->arguments_len);
        stream_emit_event(st, "response.function_call_arguments.done", fb.buf, fb.len);
    }

    /* Final response.output_item.done for the active item */
    fb.len = 0u;
    tripi_jb_printf(&fb, "\"output_index\":%zu,\"item\":", oidx);
    format_output_item_json(it, &fb);
    stream_emit_event(st, "response.output_item.done", fb.buf, fb.len);

    tripi_jb_free(&fb);
    st->active_accum.len  = 0u;
    st->active_kind       = STREAM_ACTIVE_NONE;
    st->active_tool_index = -1;
    return 0;
}

TriPiResponsesStream *tripi_responses_stream_create(const TriPiResponsesParsedReq *req,
                                                    const char *response_id,
                                                    const char *model_id,
                                                    int64_t created_at,
                                                    TriPiResponsesSseSinkFn sink,
                                                    void *sink_user) {
    if (!response_id || !sink) return NULL;
    TriPiResponsesStream *st = (TriPiResponsesStream *)calloc(1u, sizeof(TriPiResponsesStream));
    if (!st) return NULL;
    if (result_copy_req_meta(req, response_id, model_id, created_at, &st->res) != 0) {
        tripi_responses_stream_destroy(st);
        return NULL;
    }
    st->res.status        = TRIPI_RESP_STATUS_IN_PROGRESS;
    st->res.has_usage     = false;
    st->sink              = sink;
    st->sink_user         = sink_user;
    st->active_kind       = STREAM_ACTIVE_NONE;
    st->active_tool_index = -1;
    tripi_jb_init(&st->active_accum, 256u);
    tripi_jb_init(&st->all_reasoning, 128u);
    tripi_jb_init(&st->all_message, 256u);
    if (!st->active_accum.buf || !st->all_reasoning.buf || !st->all_message.buf) {
        tripi_responses_stream_destroy(st);
        return NULL;
    }
    return st;
}

int tripi_responses_stream_begin(TriPiResponsesStream *st) {
    if (!st) return -1;
    if (st->begun) return 0;
    st->begun = true;

    TriPiJsonBuf rb;
    tripi_jb_init(&rb, 512u);
    if (!rb.buf) return -1;
    tripi_jb_puts(&rb, "\"response\":");
    if (tripi_responses_format_json(&st->res, &rb) != 0) {
        tripi_jb_free(&rb);
        return -1;
    }
    stream_emit_event(st, "response.created", rb.buf, rb.len);
    stream_emit_event(st, "response.in_progress", rb.buf, rb.len);
    tripi_jb_free(&rb);
    return 0;
}

int tripi_responses_stream_on_delta(TriPiResponsesStream *st, const TriPiPromptDelta *delta) {
    if (!st || !delta || st->terminal) return -1;
    if (!st->begun && tripi_responses_stream_begin(st) != 0) return -1;

    if (delta->kind == TRIPI_PROMPT_DELTA_THINKING) {
        if (!delta->data || delta->len == 0u) return 0;
        if (st->active_kind != STREAM_ACTIVE_REASONING) {
            if (stream_close_active_item(st, "completed") != 0) return -1;

            TriPiRespOutputItem it;
            memset(&it, 0, sizeof(it));
            it.kind = TRIPI_RESP_ITEM_REASONING;
            (void)tripi_response_store_generate_id("rs_", it.id, sizeof(it.id));
            snprintf(it.status, sizeof(it.status), "in_progress");
            if (stream_push_item(st, &it) != 0) return -1;
            size_t oidx = st->res.n_items - 1u;

            TriPiJsonBuf fb;
            tripi_jb_init(&fb, 256u);
            if (!fb.buf) return -1;
            tripi_jb_printf(&fb, "\"output_index\":%zu,\"item\":{\"id\":", oidx);
            tripi_jb_cstr(&fb, st->res.items[oidx].id);
            tripi_jb_puts(&fb, ",\"type\":\"reasoning\",\"status\":\"in_progress\",\"summary\":[]}");
            stream_emit_event(st, "response.output_item.added", fb.buf, fb.len);

            fb.len = 0u;
            tripi_jb_puts(&fb, "\"item_id\":");
            tripi_jb_cstr(&fb, st->res.items[oidx].id);
            tripi_jb_printf(&fb, ",\"output_index\":%zu,\"summary_index\":0,"
                            "\"part\":{\"type\":\"summary_text\",\"text\":\"\"}", oidx);
            stream_emit_event(st, "response.reasoning_summary_part.added", fb.buf, fb.len);
            tripi_jb_free(&fb);

            st->active_kind         = STREAM_ACTIVE_REASONING;
            st->active_output_index = oidx;
            st->active_accum.len    = 0u;
        }

        tripi_jb_raw(&st->active_accum, delta->data, delta->len);
        tripi_jb_raw(&st->all_reasoning, delta->data, delta->len);

        TriPiJsonBuf fb;
        tripi_jb_init(&fb, delta->len + 128u);
        if (!fb.buf) return -1;
        tripi_jb_puts(&fb, "\"item_id\":");
        tripi_jb_cstr(&fb, st->res.items[st->active_output_index].id);
        tripi_jb_printf(&fb, ",\"output_index\":%zu,\"summary_index\":0,\"delta\":",
                        st->active_output_index);
        tripi_jb_str(&fb, delta->data, delta->len);
        stream_emit_event(st, "response.reasoning_summary_text.delta", fb.buf, fb.len);
        tripi_jb_free(&fb);
        return 0;
    }

    if (delta->kind == TRIPI_PROMPT_DELTA_TEXT) {
        if (!delta->data || delta->len == 0u) return 0;
        if (st->active_kind != STREAM_ACTIVE_MESSAGE) {
            if (stream_close_active_item(st, "completed") != 0) return -1;

            TriPiRespOutputItem it;
            memset(&it, 0, sizeof(it));
            it.kind = TRIPI_RESP_ITEM_MESSAGE;
            (void)tripi_response_store_generate_id("msg_", it.id, sizeof(it.id));
            snprintf(it.status, sizeof(it.status), "in_progress");
            if (stream_push_item(st, &it) != 0) return -1;
            size_t oidx = st->res.n_items - 1u;

            TriPiJsonBuf fb;
            tripi_jb_init(&fb, 256u);
            if (!fb.buf) return -1;
            tripi_jb_printf(&fb, "\"output_index\":%zu,\"item\":{\"id\":", oidx);
            tripi_jb_cstr(&fb, st->res.items[oidx].id);
            tripi_jb_puts(&fb, ",\"type\":\"message\",\"status\":\"in_progress\","
                               "\"role\":\"assistant\",\"content\":[]}");
            stream_emit_event(st, "response.output_item.added", fb.buf, fb.len);

            fb.len = 0u;
            tripi_jb_puts(&fb, "\"item_id\":");
            tripi_jb_cstr(&fb, st->res.items[oidx].id);
            tripi_jb_printf(&fb, ",\"output_index\":%zu,\"content_index\":0,"
                            "\"part\":{\"type\":\"output_text\",\"text\":\"\",\"annotations\":[]}",
                            oidx);
            stream_emit_event(st, "response.content_part.added", fb.buf, fb.len);
            tripi_jb_free(&fb);

            st->active_kind         = STREAM_ACTIVE_MESSAGE;
            st->active_output_index = oidx;
            st->active_accum.len    = 0u;
        }

        tripi_jb_raw(&st->active_accum, delta->data, delta->len);
        tripi_jb_raw(&st->all_message, delta->data, delta->len);

        TriPiJsonBuf fb;
        tripi_jb_init(&fb, delta->len + 128u);
        if (!fb.buf) return -1;
        tripi_jb_puts(&fb, "\"item_id\":");
        tripi_jb_cstr(&fb, st->res.items[st->active_output_index].id);
        tripi_jb_printf(&fb, ",\"output_index\":%zu,\"content_index\":0,\"delta\":",
                        st->active_output_index);
        tripi_jb_str(&fb, delta->data, delta->len);
        stream_emit_event(st, "response.output_text.delta", fb.buf, fb.len);
        tripi_jb_free(&fb);
        return 0;
    }

    if (delta->kind == TRIPI_PROMPT_DELTA_TOOL_HEAD) {
        if (stream_close_active_item(st, "completed") != 0) return -1;

        TriPiRespOutputItem it;
        memset(&it, 0, sizeof(it));
        it.kind = TRIPI_RESP_ITEM_FUNCTION_CALL;
        (void)tripi_response_store_generate_id("fc_", it.id, sizeof(it.id));
        (void)tripi_response_store_generate_id("call_", it.call_id, sizeof(it.call_id));
        snprintf(it.status, sizeof(it.status), "in_progress");
        it.name = strdup(delta->name ? delta->name : "");
        if (!it.name) return -1;
        if (stream_push_item(st, &it) != 0) {
            free(it.name);
            return -1;
        }
        size_t oidx = st->res.n_items - 1u;

        TriPiJsonBuf fb;
        tripi_jb_init(&fb, 256u);
        if (!fb.buf) return -1;
        tripi_jb_printf(&fb, "\"output_index\":%zu,\"item\":{\"id\":", oidx);
        tripi_jb_cstr(&fb, st->res.items[oidx].id);
        tripi_jb_puts(&fb, ",\"type\":\"function_call\",\"status\":\"in_progress\",\"call_id\":");
        tripi_jb_cstr(&fb, st->res.items[oidx].call_id);
        tripi_jb_puts(&fb, ",\"name\":");
        tripi_jb_cstr(&fb, st->res.items[oidx].name);
        tripi_jb_puts(&fb, ",\"arguments\":\"\"}");
        stream_emit_event(st, "response.output_item.added", fb.buf, fb.len);
        tripi_jb_free(&fb);

        st->active_kind         = STREAM_ACTIVE_FUNCTION_CALL;
        st->active_output_index = oidx;
        st->active_tool_index   = delta->tool_index;
        st->active_accum.len    = 0u;
        return 0;
    }

    if (delta->kind == TRIPI_PROMPT_DELTA_TOOL_ARGS) {
        if (st->active_kind != STREAM_ACTIVE_FUNCTION_CALL ||
            (st->active_tool_index >= 0 && delta->tool_index != st->active_tool_index)) {
            /* Defensive fallback if TOOL_ARGS arrives without prior TOOL_HEAD */
            TriPiPromptDelta synthetic_head = *delta;
            synthetic_head.kind = TRIPI_PROMPT_DELTA_TOOL_HEAD;
            if (tripi_responses_stream_on_delta(st, &synthetic_head) != 0) return -1;
        }
        if (delta->data && delta->len > 0u) {
            tripi_jb_raw(&st->active_accum, delta->data, delta->len);

            TriPiJsonBuf fb;
            tripi_jb_init(&fb, delta->len + 128u);
            if (!fb.buf) return -1;
            tripi_jb_puts(&fb, "\"item_id\":");
            tripi_jb_cstr(&fb, st->res.items[st->active_output_index].id);
            tripi_jb_printf(&fb, ",\"output_index\":%zu,\"delta\":", st->active_output_index);
            tripi_jb_str(&fb, delta->data, delta->len);
            stream_emit_event(st, "response.function_call_arguments.delta", fb.buf, fb.len);
            tripi_jb_free(&fb);
        }
        return 0;
    }

    return 0;
}

int tripi_responses_stream_complete(TriPiResponsesStream *st,
                                    TriPiRespStatus terminal_status,
                                    const char *incomplete_reason,
                                    const char *err_code,
                                    const char *err_msg,
                                    int32_t input_tokens,
                                    int32_t cached_tokens,
                                    int32_t output_tokens,
                                    int32_t reasoning_tokens) {
    if (!st) return -1;
    if (st->terminal) return 0;
    if (!st->begun && tripi_responses_stream_begin(st) != 0) return -1;

    if (terminal_status == TRIPI_RESP_STATUS_IN_PROGRESS) {
        terminal_status = TRIPI_RESP_STATUS_COMPLETED;
    }
    const char *item_st = (terminal_status == TRIPI_RESP_STATUS_COMPLETED)
                        ? "completed" : "incomplete";
    if (stream_close_active_item(st, item_st) != 0) return -1;

    st->res.status = terminal_status;
    if (terminal_status == TRIPI_RESP_STATUS_INCOMPLETE) {
        snprintf(st->res.incomplete_reason, sizeof(st->res.incomplete_reason), "%s",
                 (incomplete_reason && incomplete_reason[0])
                 ? incomplete_reason : "max_output_tokens");
    } else if (terminal_status == TRIPI_RESP_STATUS_FAILED) {
        snprintf(st->res.error_code, sizeof(st->res.error_code), "%s",
                 (err_code && err_code[0]) ? err_code : "server_error");
        snprintf(st->res.error_message, sizeof(st->res.error_message), "%s",
                 (err_msg && err_msg[0]) ? err_msg : "generation failed");
    }

    st->res.has_usage        = true;
    st->res.input_tokens     = input_tokens;
    st->res.cached_tokens    = cached_tokens;
    st->res.output_tokens    = output_tokens;
    st->res.reasoning_tokens = reasoning_tokens;
    st->res.total_tokens     = input_tokens + output_tokens;

    const char *ev_name = "response.completed";
    if (terminal_status == TRIPI_RESP_STATUS_INCOMPLETE)     ev_name = "response.incomplete";
    else if (terminal_status == TRIPI_RESP_STATUS_FAILED)    ev_name = "response.failed";
    else if (terminal_status == TRIPI_RESP_STATUS_CANCELLED) ev_name = "response.cancelled";

    TriPiJsonBuf rb;
    tripi_jb_init(&rb, 512u);
    if (!rb.buf) return -1;
    tripi_jb_puts(&rb, "\"response\":");
    if (tripi_responses_format_json(&st->res, &rb) != 0) {
        tripi_jb_free(&rb);
        return -1;
    }
    stream_emit_event(st, ev_name, rb.buf, rb.len);
    tripi_jb_free(&rb);
    st->terminal = true;
    return 0;
}

uint64_t tripi_responses_stream_seq(const TriPiResponsesStream *st) {
    return st ? st->seq : 0u;
}

bool tripi_responses_stream_is_terminal(const TriPiResponsesStream *st) {
    return st ? st->terminal : true;
}

const char *tripi_responses_stream_reasoning_text(const TriPiResponsesStream *st, size_t *out_len) {
    if (out_len) *out_len = st ? st->all_reasoning.len : 0u;
    return (st && st->all_reasoning.buf) ? st->all_reasoning.buf : "";
}

const char *tripi_responses_stream_message_text(const TriPiResponsesStream *st, size_t *out_len) {
    if (out_len) *out_len = st ? st->all_message.len : 0u;
    return (st && st->all_message.buf) ? st->all_message.buf : "";
}

int tripi_responses_stream_export_canonical(const TriPiResponsesStream *st,
                                            TriPiJson **out_output_msgs,
                                            char **out_response_json,
                                            size_t *out_response_len) {
    if (out_output_msgs)   *out_output_msgs   = NULL;
    if (out_response_json) *out_response_json = NULL;
    if (out_response_len)  *out_response_len  = 0u;
    if (!st || !st->terminal) return -1;

    if (out_output_msgs) {
        if (tripi_responses_build_canonical_output_msgs(&st->res, out_output_msgs) != 0) {
            return -1;
        }
    }
    if (out_response_json) {
        TriPiJsonBuf jb;
        tripi_jb_init(&jb, 512u);
        if (!jb.buf || tripi_responses_format_json(&st->res, &jb) != 0) {
            tripi_jb_free(&jb);
            if (out_output_msgs) {
                tripi_json_free(*out_output_msgs);
                *out_output_msgs = NULL;
            }
            return -1;
        }
        *out_response_json = jb.buf;
        if (out_response_len) *out_response_len = jb.len;
    }
    return 0;
}

void tripi_responses_stream_destroy(TriPiResponsesStream *st) {
    if (!st) return;
    tripi_responses_result_free(&st->res);
    tripi_jb_free(&st->active_accum);
    tripi_jb_free(&st->all_reasoning);
    tripi_jb_free(&st->all_message);
    free(st);
}

/* ============================================================================
 * HTTP Context, Route Registration & Handlers (POST / GET / DELETE /v1/responses)
 * ============================================================================ */

void tripi_responses_ctx_init(TriPiResponsesContext *ctx,
                              const TriPiHttpTransport *tp,
                              const TriPiResponsesBackend *backend,
                              void *backend_user,
                              TriPiResponseStore *store_opt) {
    if (!ctx) return;
    memset(ctx, 0, sizeof(*ctx));
    ctx->tp              = tp;
    if (backend) ctx->backend = *backend;
    ctx->backend_user    = backend_user;
    ctx->store           = store_opt;
    ctx->max_chain_depth = 0u; /* 0 = inherit store->cfg.max_depth */
    ctx->req_seq         = 1u;
}

void tripi_responses_ctx_destroy(TriPiResponsesContext *ctx) {
    if (!ctx) return;
    memset(ctx, 0, sizeof(*ctx));
}

int tripi_responses_register_routes(TriPiHttpRouter *router, TriPiResponsesContext *ctx) {
    if (!router || !ctx) return -1;
    if (tripi_http_router_add_conn(router, "POST", "/v1/responses", false,
                                   TRIPI_HTTP_ROUTE_INFERENCE,
                                   tripi_responses_handle_post, ctx) != 0) {
        return -1;
    }
    if (tripi_http_router_add_conn(router, "GET", "/v1/responses/", true,
                                   TRIPI_HTTP_ROUTE_INFERENCE,
                                   tripi_responses_handle_get, ctx) != 0) {
        return -1;
    }
    if (tripi_http_router_add_conn(router, "DELETE", "/v1/responses/", true,
                                   TRIPI_HTTP_ROUTE_INFERENCE,
                                   tripi_responses_handle_delete, ctx) != 0) {
        return -1;
    }
    return 0;
}

static int resolve_effective_tenant(const TriPiResponsesContext *ctx,
                                    TriPiHttpConn *conn,
                                    const TriPiHttpReq *req,
                                    char out_tenant[TRIPI_RESP_STORE_TENANT_MAX_LEN + 1u],
                                    TriPiResponsesError *err) {
    out_tenant[0] = '\0';
    if (ctx->backend.resolve_tenant) {
        int st = 403;
        char emsg[256] = {0};
        if (ctx->backend.resolve_tenant(ctx->backend_user, conn, req, out_tenant,
                                        &st, emsg, sizeof(emsg)) != 0) {
            resp_set_err(err, st, st == 401 ? "authentication_error" : "permission_error",
                         "tenant_resolution_failed", NULL,
                         "%s", emsg[0] ? emsg : "failed to resolve authenticated tenant");
            return -1;
        }
    } else if (req->tenant_hdr[0] != '\0') {
        if (req->tenant_hdr_truncated) {
            resp_set_err(err, 400, "invalid_request_error", "invalid_tenant", "X-Tenant-Id",
                         "tenant header exceeds 63-byte limit");
            return -1;
        }
        snprintf(out_tenant, TRIPI_RESP_STORE_TENANT_MAX_LEN + 1u, "%s", req->tenant_hdr);
    } else {
        snprintf(out_tenant, TRIPI_RESP_STORE_TENANT_MAX_LEN + 1u, "default");
    }
    if (!out_tenant[0]) snprintf(out_tenant, TRIPI_RESP_STORE_TENANT_MAX_LEN + 1u, "default");
    return 0;
}

static int extract_path_response_id(const char *path,
                                    char out_id[TRIPI_RESP_STORE_ID_MAX_LEN],
                                    TriPiResponsesError *err) {
    out_id[0] = '\0';
    static const char pfx[] = "/v1/responses/";
    size_t plen = sizeof(pfx) - 1u;
    if (!path || strncmp(path, pfx, plen) != 0) {
        resp_set_err(err, 404, "not_found_error", "response_not_found", NULL, "Response not found");
        return -1;
    }
    const char *sub = path + plen;
    size_t slen = strlen(sub);
    if (slen == 0u || slen >= TRIPI_RESP_STORE_ID_MAX_LEN || strchr(sub, '/') != NULL) {
        resp_set_err(err, 404, "not_found_error", "response_not_found", NULL, "Response not found");
        return -1;
    }
    memcpy(out_id, sub, slen + 1u);
    return 0;
}

static void map_store_status_to_error(TriPiRespStoreStatus st,
                                      const char *detail,
                                      const char *param_opt,
                                      TriPiResponsesError *err) {
    switch (st) {
        case TRIPI_RESP_STORE_ERR_DISABLED:
            resp_set_err(err, 400, "invalid_request_error", "response_store_disabled", param_opt,
                         "response continuation store is disabled (configure --responses-store-dir)");
            break;
        case TRIPI_RESP_STORE_ERR_NOT_FOUND:
            resp_set_err(err, 404, "not_found_error", "response_not_found", param_opt,
                         "Response not found");
            break;
        case TRIPI_RESP_STORE_ERR_EXPIRED:
            resp_set_err(err, 404, "not_found_error", "response_expired", param_opt,
                         "%s", (detail && detail[0]) ? detail : "Response has expired");
            break;
        case TRIPI_RESP_STORE_ERR_MODEL_MISMATCH:
            resp_set_err(err, 400, "invalid_request_error", "model_mismatch", "model",
                         "%s", (detail && detail[0]) ? detail : "model does not match previous response");
            break;
        case TRIPI_RESP_STORE_ERR_CONFIG_MISMATCH:
            resp_set_err(err, 400, "invalid_request_error", "config_mismatch", param_opt,
                         "%s", (detail && detail[0]) ? detail : "configuration does not match previous response");
            break;
        case TRIPI_RESP_STORE_ERR_BROKEN_CHAIN:
            resp_set_err(err, 400, "invalid_request_error", "broken_continuation_chain", param_opt,
                         "%s", (detail && detail[0]) ? detail : "continuation ancestor was deleted or evicted");
            break;
        case TRIPI_RESP_STORE_ERR_CYCLE:
            resp_set_err(err, 400, "invalid_request_error", "continuation_cycle", param_opt,
                         "%s", (detail && detail[0]) ? detail : "cycle detected in continuation chain");
            break;
        case TRIPI_RESP_STORE_ERR_DEPTH_EXCEEDED:
            resp_set_err(err, 400, "invalid_request_error", "continuation_depth_exceeded", param_opt,
                         "%s", (detail && detail[0]) ? detail : "continuation depth limit exceeded");
            break;
        case TRIPI_RESP_STORE_ERR_TOKEN_BUDGET:
            resp_set_err(err, 400, "invalid_request_error", "context_length_exceeded", param_opt,
                         "%s", (detail && detail[0]) ? detail : "continuation history exceeds token budget");
            break;
        case TRIPI_RESP_STORE_ERR_CORRUPT:
            resp_set_err(err, 500, "server_error", "corrupt_response_record", param_opt,
                         "%s", (detail && detail[0]) ? detail : "stored response failed integrity verification");
            break;
        default:
            resp_set_err(err, 500, "server_error", "store_error", param_opt,
                         "%s", (detail && detail[0]) ? detail : "response store operation failed");
            break;
    }
}

void tripi_responses_handle_get(TriPiHttpConn *conn, const TriPiHttpReq *req, void *vctx) {
    TriPiResponsesContext *ctx = (TriPiResponsesContext *)vctx;
    TriPiResponsesError err;
    memset(&err, 0, sizeof(err));

    if (!ctx || !conn || !req) return;
    if (!ctx->store) {
        map_store_status_to_error(TRIPI_RESP_STORE_ERR_DISABLED, NULL, NULL, &err);
        resp_send_err(conn, &err);
        return;
    }

    char tenant[TRIPI_RESP_STORE_TENANT_MAX_LEN + 1u];
    if (resolve_effective_tenant(ctx, conn, req, tenant, &err) != 0) {
        resp_send_err(conn, &err);
        return;
    }

    char rid[TRIPI_RESP_STORE_ID_MAX_LEN];
    if (extract_path_response_id(req->path, rid, &err) != 0) {
        resp_send_err(conn, &err);
        return;
    }

    TriPiResponseStoreRecord rec;
    char detail[256] = {0};
    TriPiRespStoreStatus st = tripi_response_store_get(ctx->store, tenant, rid, &rec,
                                                       detail, sizeof(detail));
    if (st != TRIPI_RESP_STORE_OK) {
        map_store_status_to_error(st, detail, NULL, &err);
        resp_send_err(conn, &err);
        return;
    }

    (void)tripi_http_conn_send_json(conn, 200, "OK", rec.response_json, rec.response_json_len);
    tripi_response_store_record_free(&rec);
}

void tripi_responses_handle_delete(TriPiHttpConn *conn, const TriPiHttpReq *req, void *vctx) {
    TriPiResponsesContext *ctx = (TriPiResponsesContext *)vctx;
    TriPiResponsesError err;
    memset(&err, 0, sizeof(err));

    if (!ctx || !conn || !req) return;
    if (!ctx->store) {
        map_store_status_to_error(TRIPI_RESP_STORE_ERR_DISABLED, NULL, NULL, &err);
        resp_send_err(conn, &err);
        return;
    }

    char tenant[TRIPI_RESP_STORE_TENANT_MAX_LEN + 1u];
    if (resolve_effective_tenant(ctx, conn, req, tenant, &err) != 0) {
        resp_send_err(conn, &err);
        return;
    }

    char rid[TRIPI_RESP_STORE_ID_MAX_LEN];
    if (extract_path_response_id(req->path, rid, &err) != 0) {
        resp_send_err(conn, &err);
        return;
    }

    char detail[256] = {0};
    TriPiRespStoreStatus st = tripi_response_store_delete(ctx->store, tenant, rid,
                                                          detail, sizeof(detail));
    if (st != TRIPI_RESP_STORE_OK) {
        map_store_status_to_error(st, detail, NULL, &err);
        resp_send_err(conn, &err);
        return;
    }

    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 128u);
    if (!jb.buf) {
        (void)tripi_http_conn_send_openai_error(conn, 500, "Internal Server Error", "out of memory");
        return;
    }
    tripi_jb_puts(&jb, "{\"id\":");
    tripi_jb_cstr(&jb, rid);
    tripi_jb_puts(&jb, ",\"object\":\"response.deleted\",\"deleted\":true}");
    (void)tripi_http_conn_send_json(conn, 200, "OK", jb.buf, jb.len);
    tripi_jb_free(&jb);
}

/* ---- Streaming Socket Pump Helper ---- */

typedef struct {
    TriPiJsonBuf *tx;
} SseBufSinkCtx;

static void sse_buf_sink_cb(const char *data, size_t len, void *user) {
    SseBufSinkCtx *sc = (SseBufSinkCtx *)user;
    if (sc && sc->tx && data && len > 0u) {
        tripi_jb_raw(sc->tx, data, len);
    }
}

typedef struct {
    TriPiResponsesStream *stream;
    bool                  had_err;
} StreamDeltaBridge;

static void stream_delta_bridge_cb(const TriPiPromptDelta *delta, void *user) {
    StreamDeltaBridge *br = (StreamDeltaBridge *)user;
    if (!br || br->had_err) return;
    if (tripi_responses_stream_on_delta(br->stream, delta) != 0) {
        br->had_err = true;
    }
}

typedef struct {
    TriPiResponseStore *store;
    const char         *tenant_id;
    const char         *config_digest;
    int32_t             base_delta_input_tokens;
    const TriPiJson    *persist_delta_jmsgs;
} StreamPersistSpec;

static bool conn_peer_already_closed(const TriPiHttpConn *conn) {
    if (!conn || conn->fd < 0) return true;
    struct pollfd pfd;
    pfd.fd      = conn->fd;
    pfd.events  = POLLRDHUP | POLLERR | POLLHUP;
    pfd.revents = 0;
    int pr = poll(&pfd, 1u, 0);
    if (pr < 0) return false;
    return (pfd.revents & (POLLERR | POLLHUP | POLLRDHUP | POLLNVAL)) != 0;
}

static int pump_responses_stream(TriPiHttpConn *conn,
                                 TriPiPromptExecHandle *exec_h,
                                 const TriPiResponsesParsedReq *parsed,
                                 const TriPiPromptPrepared *prep,
                                 const TriPiPromptModelCtx *model,
                                 const char *response_id,
                                 int64_t created_at,
                                 const StreamPersistSpec *pspec) {
    (void)tripi_http_conn_set_nonblock(conn, true);

    char hdr_buf[2048];
    size_t hdr_len = 0u;
    if (tripi_http_conn_begin_stream(conn, 200, "OK", "text/event-stream", NULL,
                                     hdr_buf, sizeof(hdr_buf), &hdr_len) != TRIPI_HTTP_SEND_OK) {
        tripi_prompt_exec_cancel(exec_h, "stream_header_error");
        TriPiPromptCompletionResult dummy;
        (void)tripi_prompt_exec_wait_completion(exec_h, &dummy, NULL, 0u);
        tripi_prompt_completion_free(&dummy);
        return -1;
    }

    TriPiJsonBuf tx;
    tripi_jb_init(&tx, 4096u);
    if (!tx.buf) {
        tripi_prompt_exec_cancel(exec_h, "oom");
        TriPiPromptCompletionResult dummy;
        (void)tripi_prompt_exec_wait_completion(exec_h, &dummy, NULL, 0u);
        tripi_prompt_completion_free(&dummy);
        return -1;
    }
    tripi_jb_raw(&tx, hdr_buf, hdr_len);
    size_t tx_sent = 0u;

    SseBufSinkCtx sctx = { &tx };
    TriPiResponsesStream *rstream = tripi_responses_stream_create(
        parsed, response_id, model->model_id, created_at, sse_buf_sink_cb, &sctx);
    if (!rstream || tripi_responses_stream_begin(rstream) != 0) {
        tripi_responses_stream_destroy(rstream);
        tripi_jb_free(&tx);
        tripi_prompt_exec_cancel(exec_h, "oom");
        TriPiPromptCompletionResult dummy;
        (void)tripi_prompt_exec_wait_completion(exec_h, &dummy, NULL, 0u);
        tripi_prompt_completion_free(&dummy);
        return -1;
    }

    StreamDeltaBridge bridge = { rstream, false };
    int wake_fd = tripi_prompt_exec_wake_fd(exec_h);
    bool stream_done = false;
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
            int n_drained = tripi_prompt_exec_drain(exec_h, stream_delta_bridge_cb, &bridge);
            if (bridge.had_err) {
                stream_done = true;
                tripi_prompt_exec_cancel(exec_h, "stream_emitter_error");
                TriPiPromptCompletionResult comp;
                (void)tripi_prompt_exec_wait_completion(exec_h, &comp, NULL, 0u);
                int crc = tripi_responses_stream_complete(
                    rstream, TRIPI_RESP_STATUS_FAILED, NULL,
                    "stream_error", "internal streaming error",
                    prep->n_prompt, comp.cached_tokens, comp.completion_tokens, 0);
                tripi_prompt_completion_free(&comp);
                if (crc != 0) {
                    sock_err = true;
                    break;
                }
                sent_final = true;
                continue;
            }
            if (n_drained > 0) {
                continue;
            } else if (n_drained < 0) {
                stream_done = true;
                TriPiPromptCompletionResult comp;
                char werr[256] = {0};
                int wrc = tripi_prompt_exec_wait_completion(exec_h, &comp, werr, sizeof(werr));
                if (wrc != 0) {
                    /* Error AFTER headers committed: emit response.failed (NEVER a 2nd HTTP response!) */
                    int crc = tripi_responses_stream_complete(
                        rstream, TRIPI_RESP_STATUS_FAILED, NULL,
                        "generation_failed", werr[0] ? werr : "backend generation failed",
                        prep->n_prompt, 0, 0, 0);
                    tripi_prompt_completion_free(&comp);
                    if (crc != 0) {
                        sock_err = true;
                        break;
                    }
                    sent_final = true;
                    continue;
                }

                size_t rlen = 0u;
                const char *rtxt = tripi_responses_stream_reasoning_text(rstream, &rlen);
                int32_t rtok = count_reasoning_tokens(model->tok, rtxt, rlen,
                                                      comp.completion_tokens);

                TriPiRespStatus term = TRIPI_RESP_STATUS_COMPLETED;
                const char *inc_reason = NULL;
                if (comp.cancelled || strcmp(comp.finish_reason, "cancelled") == 0) {
                    term = TRIPI_RESP_STATUS_CANCELLED;
                } else if (strcmp(comp.finish_reason, "length") == 0) {
                    term = TRIPI_RESP_STATUS_INCOMPLETE;
                    inc_reason = "max_output_tokens";
                } else if (strcmp(comp.finish_reason, "content_filter") == 0) {
                    term = TRIPI_RESP_STATUS_INCOMPLETE;
                    inc_reason = "content_filter";
                }

                int crc = tripi_responses_stream_complete(
                    rstream, term, inc_reason, NULL, NULL,
                    comp.prompt_tokens > 0 ? comp.prompt_tokens : prep->n_prompt,
                    comp.cached_tokens, comp.completion_tokens, rtok);
                if (crc != 0) {
                    tripi_prompt_completion_free(&comp);
                    sock_err = true;
                    break;
                }

                /* Linearizable persistence: persist strictly BEFORE flushing event: response.completed
                 * onto conn->fd so any client issuing Turn 2 / GET upon parsing response.completed
                 * ALWAYS observes the durable response immediately (matching non-streaming). */
                if (term == TRIPI_RESP_STATUS_COMPLETED && !comp.cancelled &&
                    parsed->effective_store && pspec && pspec->store &&
                    !tripi_http_is_shutting_down(&conn->tp)) {
                    if (conn_peer_already_closed(conn)) {
                        conn->write_error = true;
                        if (conn->close_reason == TRIPI_HTTP_CLOSE_NONE) {
                            conn->close_reason = TRIPI_HTTP_CLOSE_WRITE_ERROR;
                        }
                        tripi_prompt_completion_free(&comp);
                        sock_err = true;
                        break;
                    }
                    TriPiJson *out_msgs = NULL;
                    char *resp_json = NULL;
                    size_t resp_json_len = 0u;
                    if (tripi_responses_stream_export_canonical(rstream, &out_msgs,
                                                                &resp_json, &resp_json_len) == 0 &&
                        out_msgs && resp_json && resp_json_len > 0u) {
                        TriPiResponseStorePut put;
                        memset(&put, 0, sizeof(put));
                        put.response_id        = response_id;
                        put.tenant_id          = pspec->tenant_id;
                        put.model_id           = model->model_id;
                        put.config_digest      = pspec->config_digest;
                        put.parent_response_id = parsed->has_previous_response_id
                                               ? parsed->previous_response_id : NULL;
                        put.created_at         = created_at;
                        put.turn_tokens        = pspec->base_delta_input_tokens +
                                                 comp.completion_tokens;
                        put.instructions       = parsed->instructions;
                        put.instructions_len   = parsed->instructions_len;
                        put.input_msgs         = pspec->persist_delta_jmsgs
                                               ? pspec->persist_delta_jmsgs
                                               : parsed->jdelta_input_msgs;
                        put.output_msgs        = out_msgs;
                        put.response_json      = resp_json;
                        put.response_json_len  = resp_json_len;
                        (void)tripi_response_store_put(pspec->store, &put, NULL, 0u);
                    }
                    tripi_json_free(out_msgs);
                    free(resp_json);
                }

                tripi_prompt_completion_free(&comp);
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
            pfds[nfds].fd      = wake_fd;
            pfds[nfds].events  = POLLIN;
            pfds[nfds].revents = 0;
            nfds++;
        }
        int stop_i = -1;
        if (conn->tp.stop_efd >= 0) {
            stop_i = nfds;
            pfds[nfds].fd      = conn->tp.stop_efd;
            pfds[nfds].events  = POLLIN;
            pfds[nfds].revents = 0;
            nfds++;
        }

        int pr = poll(pfds, (nfds_t)nfds, 100);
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
                conn->close_reason = TRIPI_HTTP_CLOSE_WRITE_ERROR;
            }
            sock_err = true;
            break;
        }
        if (wake_i >= 0 && (pfds[wake_i].revents & POLLIN)) {
            uint64_t tmp = 0u;
            ssize_t rr = read(wake_fd, &tmp, sizeof(tmp));
            (void)rr;
        }
        if (tripi_prompt_exec_was_cancelled(exec_h) && tripi_prompt_exec_is_done(exec_h) &&
            !stream_done) {
            /* Backend cancelled: let next drain observe -1 and emit response.cancelled cleanly */
            continue;
        }
    }

    if (sock_err || tripi_http_is_shutting_down(&conn->tp) || !sent_final) {
        if (tripi_http_is_shutting_down(&conn->tp) && conn->close_reason == TRIPI_HTTP_CLOSE_NONE) {
            conn->close_reason = TRIPI_HTTP_CLOSE_SHUTDOWN;
        }
        tripi_prompt_exec_cancel(exec_h, tripi_http_is_shutting_down(&conn->tp)
                                 ? "shutdown" : "client_disconnect");
        if (!stream_done) {
            TriPiPromptCompletionResult dummy;
            (void)tripi_prompt_exec_wait_completion(exec_h, &dummy, NULL, 0u);
            tripi_prompt_completion_free(&dummy);
        }
        tripi_responses_stream_destroy(rstream);
        tripi_jb_free(&tx);
        return -1;
    }

    tripi_responses_stream_destroy(rstream);
    tripi_jb_free(&tx);
    return 0;
}

/* ---- Main POST /v1/responses Handler ---- */

void tripi_responses_handle_post(TriPiHttpConn *conn, const TriPiHttpReq *req, void *vctx) {
    TriPiResponsesContext *ctx = (TriPiResponsesContext *)vctx;
    TriPiResponsesError err;
    memset(&err, 0, sizeof(err));

    if (!ctx || !conn || !req) return;
    if (!ctx->backend.resolve_model || !ctx->backend.exec_ops.submit) {
        resp_set_err(&err, 500, "server_error", "backend_unconfigured", NULL,
                     "responses backend is not configured");
        resp_send_err(conn, &err);
        return;
    }

    bool store_enabled = (ctx->store != NULL);

    /* 1. Strictly parse & validate request JSON */
    TriPiResponsesParsedReq parsed;
    if (tripi_responses_parse_request(req->body, req->body_len, store_enabled,
                                      &parsed, &err) != 0) {
        resp_send_err(conn, &err);
        return;
    }

    /* 2. Resolve authenticated tenant */
    char tenant[TRIPI_RESP_STORE_TENANT_MAX_LEN + 1u];
    if (resolve_effective_tenant(ctx, conn, req, tenant, &err) != 0) {
        tripi_responses_parsed_req_free(&parsed);
        resp_send_err(conn, &err);
        return;
    }

    /* 3. Resolve target model & config digest (acquiring optional S5 lease) */
    TriPiPromptModelCtx model_ctx;
    tripi_prompt_model_ctx_init(&model_ctx);
    char cfg_digest[TRIPI_SHA256_HEX];
    memset(cfg_digest, 0, sizeof(cfg_digest));
    TriPiGenParams default_gp;
    memset(&default_gp, 0, sizeof(default_gp));
    default_gp.max_new        = 256;
    default_gp.temperature    = 0.7f;
    default_gp.top_k          = 40;
    default_gp.top_p          = 0.95f;
    default_gp.repeat_penalty = 1.0f;
    TriPiPromptPrefixCache *prefix_cache = NULL;
    void *model_lease = NULL;
    int m_status = 404;
    char m_err[256] = {0};

    if (ctx->backend.resolve_model(ctx->backend_user, parsed.model, tenant,
                                   &model_ctx, cfg_digest, &default_gp,
                                   &prefix_cache, &model_lease,
                                   &m_status, m_err, sizeof(m_err)) != 0) {
        tripi_responses_parsed_req_free(&parsed);
        resp_set_err(&err, m_status >= 400 ? m_status : 404,
                     m_status == 404 ? "not_found_error" : "invalid_request_error",
                     m_status == 404 ? "model_not_found" : "model_error",
                     "model", "%s", m_err[0] ? m_err : "model not found");
        resp_send_err(conn, &err);
        return;
    }
    if (!cfg_digest[0]) {
        (void)tripi_responses_compute_config_digest(&model_ctx, NULL, cfg_digest);
    }

    /* 4. If previous_response_id set, reconstruct & verify tenant-owned continuation chain */
    TriPiResponseChain chain;
    memset(&chain, 0, sizeof(chain));
    bool has_chain = false;
    if (parsed.has_previous_response_id) {
        int64_t max_hist_toks = (model_ctx.effective_context_window > 0)
                              ? (int64_t)model_ctx.effective_context_window
                              : (int64_t)model_ctx.tmax;
        char c_err[256] = {0};
        TriPiRespStoreStatus cst = tripi_response_store_reconstruct_chain(
            ctx->store, tenant, model_ctx.model_id, cfg_digest,
            parsed.previous_response_id,
            ctx->max_chain_depth, max_hist_toks,
            &chain, c_err, sizeof(c_err));
        if (cst != TRIPI_RESP_STORE_OK) {
            if (ctx->backend.release_model && model_lease) {
                ctx->backend.release_model(ctx->backend_user, model_lease);
            }
            tripi_responses_parsed_req_free(&parsed);
            map_store_status_to_error(cst, c_err, "previous_response_id", &err);
            resp_send_err(conn, &err);
            return;
        }
        has_chain = true;
    }

    /* 5. Build P1 TriPiPromptRequest, TriPiGenParams, and P2 TriPiReqOptions */
    TriPiPromptRequest preq;
    TriPiGenParams gp;
    TriPiReqOptions opts;
    TriPiJson *owned_jmsgs = NULL;
    TriPiJson *persist_delta_jmsgs = NULL;
    if (tripi_responses_build_prompt_req(&parsed, has_chain ? &chain : NULL,
                                         tenant, &default_gp,
                                         &preq, &gp, &opts,
                                         &owned_jmsgs, &persist_delta_jmsgs, &err) != 0) {
        tripi_response_chain_free(&chain);
        if (ctx->backend.release_model && model_lease) {
            ctx->backend.release_model(ctx->backend_user, model_lease);
        }
        tripi_responses_parsed_req_free(&parsed);
        resp_send_err(conn, &err);
        return;
    }
    preq.prefix_cache = prefix_cache;
    if (ctx->backend.attach_recall) {
        ctx->backend.attach_recall(ctx->backend_user, tenant, &preq);
    }

    /* 6. Shared P1 prompt preparation (exact tokenization & split-prefix checkpoint selection) */
    TriPiPromptPrepared prep;
    char perr[256] = {0};
    if (tripi_prompt_prepare(&model_ctx, &preq, &prep, perr, sizeof(perr)) != 0) {
        tripi_prompt_req_free_owned(&preq);
        tripi_req_opts_destroy(&opts);
        tripi_json_free(owned_jmsgs);
        tripi_json_free(persist_delta_jmsgs);
        tripi_response_chain_free(&chain);
        if (ctx->backend.release_model && model_lease) {
            ctx->backend.release_model(ctx->backend_user, model_lease);
        }
        tripi_responses_parsed_req_free(&parsed);
        resp_set_err(&err, 400, "invalid_request_error", "prompt_prepare_failed", "input",
                     "%s", perr[0] ? perr : "prompt preparation failed");
        resp_send_err(conn, &err);
        return;
    }
    (void)tripi_prompt_apply_to_req_opts(&prep, &opts);

    /* 7. Generate opaque response ID & submit to protocol-neutral P1 execution backend */
    char response_id[TRIPI_RESP_STORE_ID_MAX_LEN];
    if (tripi_response_store_generate_id("resp_", response_id, sizeof(response_id)) != 0) {
        tripi_prompt_prepared_free(&prep);
        tripi_prompt_req_free_owned(&preq);
        tripi_req_opts_destroy(&opts);
        tripi_json_free(owned_jmsgs);
        tripi_json_free(persist_delta_jmsgs);
        tripi_response_chain_free(&chain);
        if (ctx->backend.release_model && model_lease) {
            ctx->backend.release_model(ctx->backend_user, model_lease);
        }
        tripi_responses_parsed_req_free(&parsed);
        resp_set_err(&err, 500, "server_error", "id_generation_failed", NULL,
                     "failed to generate response ID");
        resp_send_err(conn, &err);
        return;
    }

    int64_t created_at = ctx->backend.now_sec ? ctx->backend.now_sec(ctx->backend_user)
                                              : (int64_t)time(NULL);
    uint64_t req_seq = __atomic_fetch_add(&ctx->req_seq, 1u, __ATOMIC_RELAXED);

    TriPiPromptExecHandle *exec_h = NULL;
    TriPiPromptExecSubmitError serr_detail;
    memset(&serr_detail, 0, sizeof(serr_detail));
    char serr[256] = {0};
    if (tripi_prompt_exec_submit_ex(&ctx->backend.exec_ops, ctx->backend.exec_ops_user,
                                    &model_ctx, &prep, &gp, &opts,
                                    parsed.stream, req_seq, &exec_h,
                                    &serr_detail, serr, sizeof(serr)) != 0) {
        tripi_prompt_prepared_free(&prep);
        tripi_prompt_req_free_owned(&preq);
        tripi_req_opts_destroy(&opts);
        tripi_json_free(owned_jmsgs);
        tripi_json_free(persist_delta_jmsgs);
        tripi_response_chain_free(&chain);
        if (ctx->backend.release_model && model_lease) {
            ctx->backend.release_model(ctx->backend_user, model_lease);
        }
        tripi_responses_parsed_req_free(&parsed);
        int eff_st = (serr_detail.http_status >= 400 && serr_detail.http_status <= 599)
                   ? serr_detail.http_status : 503;
        const char *eff_type = serr_detail.type[0]
                             ? serr_detail.type
                             : ((eff_st == 429) ? "rate_limit_error" : "server_error");
        const char *eff_code = serr_detail.code[0]
                             ? serr_detail.code
                             : ((eff_st == 429) ? "rate_limit_exceeded" : "execution_submit_failed");
        resp_set_err(&err, eff_st, eff_type, eff_code, NULL,
                     "%s", serr[0] ? serr : "failed to submit execution");
        resp_send_err_ex(conn, &err, serr_detail.retry_after_s);
        return;
    }

    /* Compute delta tokens for P6 turn persistence (excludes ancestor history tokens) */
    int32_t base_delta_input_tokens = prep.base_prompt_tokens > 0
                                    ? prep.base_prompt_tokens : prep.n_prompt;
    if (has_chain && (int64_t)base_delta_input_tokens > chain.history_tokens) {
        base_delta_input_tokens -= (int32_t)chain.history_tokens;
    } else if (has_chain) {
        base_delta_input_tokens = 1;
    }

    /* 8. Execute streaming or non-streaming, persisting ONCE strictly before terminal send */
    if (parsed.stream) {
        StreamPersistSpec pspec;
        memset(&pspec, 0, sizeof(pspec));
        pspec.store                   = ctx->store;
        pspec.tenant_id               = tenant;
        pspec.config_digest           = cfg_digest;
        pspec.base_delta_input_tokens = base_delta_input_tokens;
        pspec.persist_delta_jmsgs     = persist_delta_jmsgs;
        (void)pump_responses_stream(conn, exec_h, &parsed, &prep, &model_ctx,
                                    response_id, created_at, &pspec);
    } else {
        TriPiPromptCompletionResult comp;
        char werr[256] = {0};
        if (tripi_prompt_exec_wait_completion(exec_h, &comp, werr, sizeof(werr)) != 0) {
            resp_set_err(&err, 500, "server_error", "generation_failed", NULL,
                         "%s", werr[0] ? werr : "generation failed");
            resp_send_err(conn, &err);
        } else {
            TriPiResponsesResult res;
            if (tripi_responses_build_result(&parsed, &comp, model_ctx.tok,
                                             response_id, model_ctx.model_id,
                                             created_at, &res) != 0) {
                resp_set_err(&err, 500, "server_error", "out_of_memory", NULL,
                             "failed to build response object");
                resp_send_err(conn, &err);
            } else {
                TriPiJsonBuf jb;
                tripi_jb_init(&jb, 1024u);
                if (!jb.buf || tripi_responses_format_json(&res, &jb) != 0) {
                    tripi_jb_free(&jb);
                    resp_set_err(&err, 500, "server_error", "out_of_memory", NULL,
                                 "failed to serialize response JSON");
                    resp_send_err(conn, &err);
                } else {
                    /* Persist ONLY completed, non-cancelled turns when store enabled & opted in */
                    if (ctx->store && parsed.effective_store &&
                        res.status == TRIPI_RESP_STATUS_COMPLETED && !comp.cancelled) {
                        TriPiJson *out_msgs = NULL;
                        if (tripi_responses_build_canonical_output_msgs(&res, &out_msgs) == 0 &&
                            out_msgs) {
                            TriPiResponseStorePut put;
                            memset(&put, 0, sizeof(put));
                            put.response_id        = response_id;
                            put.tenant_id          = tenant;
                            put.model_id           = model_ctx.model_id;
                            put.config_digest      = cfg_digest;
                            put.parent_response_id = parsed.has_previous_response_id
                                                   ? parsed.previous_response_id : NULL;
                            put.created_at         = created_at;
                            put.turn_tokens        = base_delta_input_tokens +
                                                     comp.completion_tokens;
                            put.instructions       = parsed.instructions;
                            put.instructions_len   = parsed.instructions_len;
                            put.input_msgs         = persist_delta_jmsgs ? persist_delta_jmsgs
                                                                         : parsed.jdelta_input_msgs;
                            put.output_msgs        = out_msgs;
                            put.response_json      = jb.buf;
                            put.response_json_len  = jb.len;
                            (void)tripi_response_store_put(ctx->store, &put, NULL, 0u);
                            tripi_json_free(out_msgs);
                        }
                    }
                    (void)tripi_http_conn_send_json(conn, 200, "OK", jb.buf, jb.len);
                    tripi_jb_free(&jb);
                }
                tripi_responses_result_free(&res);
            }
            tripi_prompt_completion_free(&comp);
        }
    }

    /* 9. Release all resources in reverse acquisition order */
    tripi_prompt_exec_release(exec_h);
    tripi_prompt_prepared_free(&prep);
    tripi_prompt_req_free_owned(&preq);
    tripi_req_opts_destroy(&opts);
    tripi_json_free(owned_jmsgs);
    tripi_json_free(persist_delta_jmsgs);
    tripi_response_chain_free(&chain);
    if (ctx->backend.release_model && model_lease) {
        ctx->backend.release_model(ctx->backend_user, model_lease);
    }
    tripi_responses_parsed_req_free(&parsed);
}
