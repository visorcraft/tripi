/*
 * tripi_ollama.c - Pure-C Ollama-Compatible HTTP API (/api/...) for tripi-server.
 */
#define _GNU_SOURCE

#include "tripi_ollama.h"

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <poll.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

#include "tripi_gen_compat.h"
#include "tripi_time.h"
#include "tripi_version.h"

/* Weak linkage for P2 unified generation compat so standalone Ollama unit harnesses
 * (test-ollama-unit, test-api-transcript-goldens) link cleanly without tripi_gen_compat.c. */
#if defined(__GNUC__)
extern __typeof__(tripi_gen_compat_parse_ollama)      tripi_gen_compat_parse_ollama      __attribute__((weak));
extern __typeof__(tripi_gen_compat_result_free)       tripi_gen_compat_result_free       __attribute__((weak));
extern __typeof__(tripi_gen_compat_finish_reason_str) tripi_gen_compat_finish_reason_str __attribute__((weak));
#endif

static _Thread_local const TriPiJson *g_ollama_tls_req_json = NULL;

const TriPiJson *tripi_ollama_current_request_json(void) {
    return g_ollama_tls_req_json;
}

/* ============================================================================
 * Pure Helpers
 * ============================================================================ */

static void set_err(char *err, size_t err_cap, const char *msg) {
    if (err && err_cap > 0) {
        snprintf(err, err_cap, "%s", msg ? msg : "error");
    }
}

static size_t strip_latest_len(const char *s) {
    size_t n = strlen(s);
    if (n > 7u && strcmp(s + n - 7u, ":latest") == 0) {
        return n - 7u;
    }
    return n;
}

bool tripi_ollama_model_matches(const char *requested, const char *served) {
    if (!served || !served[0]) return false;
    if (!requested || !requested[0]) return true;
    if (strcmp(requested, served) == 0) return true;
    size_t rl = strip_latest_len(requested);
    size_t sl = strip_latest_len(served);
    return (rl == sl && memcmp(requested, served, rl) == 0);
}

#define OLLAMA_MAX_KEEP_ALIVE_S 315360000LL /* 10 years, aligned with TRIPI_CATALOG_MAX_TTL_S */

int tripi_ollama_parse_keep_alive_ms(const TriPiJson *jval, int64_t *out_ms) {
    if (!jval || !out_ms) return -1;
    if (jval->type == TRIPI_JSON_NULL) {
        *out_ms = 300000LL;
        return 0;
    }
    if (jval->type == TRIPI_JSON_NUMBER) {
        double d = jval->v.num;
        if (!isfinite(d)) return -1;
        if (d < 0.0) {
            *out_ms = -1LL;
            return 0;
        }
        if (d == 0.0) {
            *out_ms = 0LL;
            return 0;
        }
        if (d > (double)OLLAMA_MAX_KEEP_ALIVE_S) return -1;
        int64_t ms = (int64_t)llround(d * 1000.0);
        if (ms < 1LL) ms = 1LL;
        if (ms > OLLAMA_MAX_KEEP_ALIVE_S * 1000LL) return -1;
        *out_ms = ms;
        return 0;
    }
    if (jval->type == TRIPI_JSON_STRING) {
        const char *s = jval->v.str.s;
        if (!s || jval->v.str.len == 0u || memchr(s, '\0', jval->v.str.len) != NULL) return -1;
        while (*s && isspace((unsigned char)*s)) s++;
        bool neg = false;
        if (*s == '-') { neg = true; s++; }
        else if (*s == '+') { s++; }
        if (!*s) return -1;

        /* Parse Go-style duration like "5m", "1h30m", "30s", "500ms", or bare integer "300" */
        double total_sec = 0.0;
        bool parsed_any = false;
        while (*s && !isspace((unsigned char)*s)) {
            char *endp = NULL;
            double v = strtod(s, &endp);
            if (endp == s || !isfinite(v) || v < 0.0) return -1;
            s = endp;
            parsed_any = true;
            double scale = 1.0;
            if (*s == '\0' || isspace((unsigned char)*s)) {
                scale = 1.0;
            } else if (s[0] == 'm' && s[1] == 's') {
                scale = 1e-3;
                s += 2;
            } else if (s[0] == 'u' && s[1] == 's') {
                scale = 1e-6;
                s += 2;
            } else if (s[0] == 'n' && s[1] == 's') {
                scale = 1e-9;
                s += 2;
            } else if (s[0] == 's') {
                scale = 1.0;
                s += 1;
            } else if (s[0] == 'm') {
                scale = 60.0;
                s += 1;
            } else if (s[0] == 'h') {
                scale = 3600.0;
                s += 1;
            } else {
                return -1;
            }
            double part = v * scale;
            if (!isfinite(part) || part > (double)OLLAMA_MAX_KEEP_ALIVE_S) return -1;
            total_sec += part;
            if (!isfinite(total_sec) || (!neg && total_sec > (double)OLLAMA_MAX_KEEP_ALIVE_S)) {
                return -1;
            }
            if (*s == '\0' || isspace((unsigned char)*s)) break;
        }
        while (*s && isspace((unsigned char)*s)) s++;
        if (!parsed_any || *s != '\0') return -1;
        if (neg) {
            *out_ms = -1LL;
        } else if (total_sec == 0.0) {
            *out_ms = 0LL;
        } else {
            int64_t ms = (int64_t)llround(total_sec * 1000.0);
            if (ms < 1LL) ms = 1LL;
            if (ms > OLLAMA_MAX_KEEP_ALIVE_S * 1000LL) return -1;
            *out_ms = ms;
        }
        return 0;
    }
    return -1;
}

int tripi_ollama_parse_keep_alive(const TriPiJson *jval, int64_t *out_seconds) {
    if (!jval || !out_seconds) return -1;
    int64_t ms = 0;
    if (tripi_ollama_parse_keep_alive_ms(jval, &ms) != 0) return -1;
    if (ms < 0LL) {
        *out_seconds = -1LL;
    } else if (ms == 0LL) {
        *out_seconds = 0LL;
    } else {
        int64_t sec = ms / 1000LL;
        if (sec < 1LL) sec = 1LL; /* positive sub-second duration must never truncate to unload (0) */
        *out_seconds = sec;
    }
    return 0;
}

void tripi_ollama_format_timestamp(time_t sec, long nsec, char out[36]) {
    struct tm tm_utc;
    memset(&tm_utc, 0, sizeof(tm_utc));
    gmtime_r(&sec, &tm_utc);
    unsigned yr  = (unsigned)((tm_utc.tm_year + 1900) % 10000);
    unsigned mon = (unsigned)((tm_utc.tm_mon + 1) % 100);
    unsigned day = (unsigned)(tm_utc.tm_mday % 100);
    unsigned hr  = (unsigned)(tm_utc.tm_hour % 100);
    unsigned mn  = (unsigned)(tm_utc.tm_min % 100);
    unsigned sc  = (unsigned)(tm_utc.tm_sec % 100);
    long usec = nsec / 1000L;
    if (usec < 0) usec = 0;
    if (usec > 999999L) usec = 999999L;
    snprintf(out, 36, "%04u-%02u-%02uT%02u:%02u:%02u.%06ldZ",
             yr, mon, day, hr, mn, sc, usec);
}

void tripi_ollama_now_timestamp(char out[36]) {
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    tripi_ollama_format_timestamp(ts.tv_sec, ts.tv_nsec, out);
}

int tripi_ollama_apply_options(const TriPiJson *jopts, int model_tmax,
                               TriPiGenParams *gp,
                               const char *custom_stops[16], int *io_n_stops,
                               char *err, size_t err_cap) {
    if (!gp) return -1;
    if (!jopts || jopts->type == TRIPI_JSON_NULL) return 0;
    if (jopts->type != TRIPI_JSON_OBJECT) {
        set_err(err, err_cap, "'options' must be a JSON object");
        return -1;
    }

    if (tripi_json_get(jopts, "temperature")) {
        gp->temperature = (float)tripi_json_get_num(jopts, "temperature", gp->temperature);
    }
    if (tripi_json_get(jopts, "top_k")) {
        gp->top_k = (int)tripi_json_get_i64(jopts, "top_k", gp->top_k);
    }
    if (tripi_json_get(jopts, "top_p")) {
        gp->top_p = (float)tripi_json_get_num(jopts, "top_p", gp->top_p);
    }
    if (tripi_json_get(jopts, "repeat_penalty")) {
        gp->repeat_penalty = (float)tripi_json_get_num(jopts, "repeat_penalty", gp->repeat_penalty);
    }
    if (tripi_json_get(jopts, "seed")) {
        int64_t sd = tripi_json_get_i64(jopts, "seed", (int64_t)gp->seed);
        if (sd >= 0) gp->seed = (uint64_t)sd;
    }
    if (tripi_json_get(jopts, "num_predict")) {
        int64_t np = tripi_json_get_i64(jopts, "num_predict", gp->max_new);
        if (np == -1 || np == -2) {
            gp->max_new = (model_tmax > 0) ? model_tmax : gp->max_new;
        } else if (np > 0) {
            gp->max_new = (int)np;
        } else if (np == 0) {
            gp->max_new = 0;
        }
    }
    if (tripi_json_get(jopts, "num_ctx")) {
        int64_t nc = tripi_json_get_i64(jopts, "num_ctx", model_tmax);
        if (nc > 0 && model_tmax > 0 && nc < gp->max_new) {
            gp->max_new = (int)nc;
        }
    }

    if (custom_stops && io_n_stops) {
        const TriPiJson *jstop = tripi_json_get(jopts, "stop");
        if (jstop && jstop->type == TRIPI_JSON_STRING && jstop->v.str.len > 0 && *io_n_stops < 12) {
            custom_stops[(*io_n_stops)++] = jstop->v.str.s;
        } else if (jstop && jstop->type == TRIPI_JSON_ARRAY) {
            for (size_t i = 0; i < jstop->v.arr.len && *io_n_stops < 12; i++) {
                const TriPiJson *it = jstop->v.arr.items[i];
                if (it && it->type == TRIPI_JSON_STRING && it->v.str.len > 0) {
                    custom_stops[(*io_n_stops)++] = it->v.str.s;
                }
            }
        }
    }
    return 0;
}

TriPiJson *tripi_ollama_translate_format(const TriPiJson *jfmt, char *err, size_t err_cap) {
    if (err && err_cap > 0) err[0] = '\0';
    if (!jfmt || jfmt->type == TRIPI_JSON_NULL) return NULL;

    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 256);
    if (jfmt->type == TRIPI_JSON_STRING) {
        if (jfmt->v.str.len == 0) {
            tripi_jb_free(&jb);
            return NULL;
        }
        if (strcmp(jfmt->v.str.s, "json") == 0) {
            tripi_jb_puts(&jb, "{\"type\":\"json_object\"}");
        } else {
            tripi_jb_free(&jb);
            set_err(err, err_cap, "format must be \"json\" or a JSON Schema object");
            return NULL;
        }
    } else if (jfmt->type == TRIPI_JSON_OBJECT) {
        tripi_jb_puts(&jb, "{\"type\":\"json_schema\",\"json_schema\":{\"name\":\"ollama_format\",\"schema\":");
        tripi_jb_json(&jb, jfmt);
        tripi_jb_puts(&jb, "}}");
    } else {
        tripi_jb_free(&jb);
        set_err(err, err_cap, "format must be \"json\" or a JSON Schema object");
        return NULL;
    }

    TriPiJson *out = tripi_json_parse(jb.buf, jb.len);
    tripi_jb_free(&jb);
    if (!out) {
        set_err(err, err_cap, "failed to translate format schema");
    }
    return out;
}

static void append_ollama_image_part(TriPiJsonBuf *jb, const char *img_s, size_t img_len) {
    tripi_jb_puts(jb, "{\"type\":\"image_url\",\"image_url\":{\"url\":");
    if (img_len >= 5u && strncasecmp(img_s, "data:", 5u) == 0) {
        tripi_jb_str(jb, img_s, img_len);
    } else {
        TriPiJsonBuf uri;
        tripi_jb_init(&uri, img_len + 40u);
        tripi_jb_puts(&uri, "data:image/octet-stream;base64,");
        tripi_jb_raw(&uri, img_s, img_len);
        tripi_jb_str(jb, uri.buf, uri.len);
        tripi_jb_free(&uri);
    }
    tripi_jb_puts(jb, "}}");
}

TriPiJson *tripi_ollama_normalize_messages(const TriPiJson *ollama_msgs,
                                           bool *out_has_images,
                                           char *err, size_t err_cap) {
    if (out_has_images) *out_has_images = false;
    if (err && err_cap > 0) err[0] = '\0';
    if (!ollama_msgs || ollama_msgs->type != TRIPI_JSON_ARRAY || ollama_msgs->v.arr.len == 0) {
        set_err(err, err_cap, "missing non-empty 'messages' array");
        return NULL;
    }

    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 1024);
    tripi_jb_putc(&jb, '[');
    int call_counter = 0;

    for (size_t i = 0; i < ollama_msgs->v.arr.len; i++) {
        const TriPiJson *m = ollama_msgs->v.arr.items[i];
        if (!m || m->type != TRIPI_JSON_OBJECT) {
            tripi_jb_free(&jb);
            set_err(err, err_cap, "each item in 'messages' must be a JSON object");
            return NULL;
        }
        if (i > 0) tripi_jb_putc(&jb, ',');

        const char *role = tripi_json_get_str(m, "role", "user");
        const TriPiJson *jcontent = tripi_json_get(m, "content");
        const TriPiJson *jimages  = tripi_json_get(m, "images");
        const TriPiJson *jtcalls  = tripi_json_get(m, "tool_calls");
        const char *tool_name     = tripi_json_get_str(m, "tool_name", NULL);
        if (!tool_name) tool_name = tripi_json_get_str(m, "name", NULL);
        const char *tool_call_id  = tripi_json_get_str(m, "tool_call_id", NULL);

        bool msg_has_images = (jimages && jimages->type == TRIPI_JSON_ARRAY && jimages->v.arr.len > 0);
        if (jimages && jimages->type != TRIPI_JSON_NULL && jimages->type != TRIPI_JSON_ARRAY) {
            tripi_jb_free(&jb);
            set_err(err, err_cap, "message 'images' must be an array of base64 strings");
            return NULL;
        }
        if (msg_has_images && out_has_images) *out_has_images = true;

        tripi_jb_puts(&jb, "{\"role\":");
        tripi_jb_cstr(&jb, role);

        tripi_jb_puts(&jb, ",\"content\":");
        if (msg_has_images) {
            tripi_jb_putc(&jb, '[');
            bool first_part = true;
            for (size_t k = 0; k < jimages->v.arr.len; k++) {
                const TriPiJson *im = jimages->v.arr.items[k];
                if (!im || im->type != TRIPI_JSON_STRING || im->v.str.len == 0) {
                    tripi_jb_free(&jb);
                    set_err(err, err_cap, "each entry in 'images' must be a non-empty base64 string");
                    return NULL;
                }
                if (!first_part) tripi_jb_putc(&jb, ',');
                append_ollama_image_part(&jb, im->v.str.s, im->v.str.len);
                first_part = false;
            }
            if (jcontent && jcontent->type == TRIPI_JSON_STRING && jcontent->v.str.len > 0) {
                if (!first_part) tripi_jb_putc(&jb, ',');
                tripi_jb_puts(&jb, "{\"type\":\"text\",\"text\":");
                tripi_jb_str(&jb, jcontent->v.str.s, jcontent->v.str.len);
                tripi_jb_putc(&jb, '}');
            }
            tripi_jb_putc(&jb, ']');
        } else if (jcontent && jcontent->type == TRIPI_JSON_STRING) {
            tripi_jb_str(&jb, jcontent->v.str.s, jcontent->v.str.len);
        } else if (jcontent && jcontent->type == TRIPI_JSON_ARRAY) {
            tripi_jb_json(&jb, jcontent);
        } else {
            tripi_jb_puts(&jb, "\"\"");
        }

        if (tool_name && tool_name[0]) {
            tripi_jb_puts(&jb, ",\"name\":");
            tripi_jb_cstr(&jb, tool_name);
        }
        if (tool_call_id && tool_call_id[0]) {
            tripi_jb_puts(&jb, ",\"tool_call_id\":");
            tripi_jb_cstr(&jb, tool_call_id);
        }

        if (jtcalls && jtcalls->type == TRIPI_JSON_ARRAY && jtcalls->v.arr.len > 0) {
            tripi_jb_puts(&jb, ",\"tool_calls\":[");
            for (size_t t = 0; t < jtcalls->v.arr.len; t++) {
                const TriPiJson *tc = jtcalls->v.arr.items[t];
                if (!tc || tc->type != TRIPI_JSON_OBJECT) continue;
                if (t > 0) tripi_jb_putc(&jb, ',');
                const TriPiJson *fn = tripi_json_get(tc, "function");
                if (!fn || fn->type != TRIPI_JSON_OBJECT) fn = tc;
                const char *tc_id = tripi_json_get_str(tc, "id", NULL);
                const char *fn_name = tripi_json_get_str(fn, "name", "");
                const TriPiJson *fn_args = tripi_json_get(fn, "arguments");

                char gen_id[32];
                if (!tc_id || !tc_id[0]) {
                    snprintf(gen_id, sizeof(gen_id), "call_hist_%d", call_counter++);
                    tc_id = gen_id;
                }
                tripi_jb_puts(&jb, "{\"id\":");
                tripi_jb_cstr(&jb, tc_id);
                tripi_jb_puts(&jb, ",\"type\":\"function\",\"function\":{\"name\":");
                tripi_jb_cstr(&jb, fn_name);
                tripi_jb_puts(&jb, ",\"arguments\":");
                if (fn_args && fn_args->type == TRIPI_JSON_STRING) {
                    tripi_jb_str(&jb, fn_args->v.str.s, fn_args->v.str.len);
                } else if (fn_args && fn_args->type != TRIPI_JSON_NULL) {
                    /* Ollama sends arguments as a JSON object; stringify for OpenAI/tripi_tools */
                    TriPiJsonBuf ab;
                    tripi_jb_init(&ab, 128);
                    tripi_jb_json(&ab, fn_args);
                    tripi_jb_str(&jb, ab.buf, ab.len);
                    tripi_jb_free(&ab);
                } else {
                    tripi_jb_puts(&jb, "\"{}\"");
                }
                tripi_jb_puts(&jb, "}}");
            }
            tripi_jb_putc(&jb, ']');
        }
        tripi_jb_putc(&jb, '}');
    }

    tripi_jb_putc(&jb, ']');
    TriPiJson *out = tripi_json_parse(jb.buf, jb.len);
    tripi_jb_free(&jb);
    if (!out) {
        set_err(err, err_cap, "failed to normalize Ollama messages");
    }
    return out;
}

TriPiJson *tripi_ollama_build_generate_messages(const char *system, const char *prompt,
                                                const TriPiJson *jimages,
                                                bool *out_has_images,
                                                char *err, size_t err_cap) {
    if (out_has_images) *out_has_images = false;
    if (err && err_cap > 0) err[0] = '\0';

    bool has_images = (jimages && jimages->type == TRIPI_JSON_ARRAY && jimages->v.arr.len > 0);
    if (jimages && jimages->type != TRIPI_JSON_NULL && jimages->type != TRIPI_JSON_ARRAY) {
        set_err(err, err_cap, "'images' must be an array of base64 strings");
        return NULL;
    }
    if (has_images && out_has_images) *out_has_images = true;

    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 512);
    tripi_jb_putc(&jb, '[');
    bool need_comma = false;

    if (system && system[0]) {
        tripi_jb_puts(&jb, "{\"role\":\"system\",\"content\":");
        tripi_jb_cstr(&jb, system);
        tripi_jb_putc(&jb, '}');
        need_comma = true;
    }

    if (need_comma) tripi_jb_putc(&jb, ',');
    tripi_jb_puts(&jb, "{\"role\":\"user\",\"content\":");
    if (has_images) {
        tripi_jb_putc(&jb, '[');
        bool first_part = true;
        for (size_t k = 0; k < jimages->v.arr.len; k++) {
            const TriPiJson *im = jimages->v.arr.items[k];
            if (!im || im->type != TRIPI_JSON_STRING || im->v.str.len == 0) {
                tripi_jb_free(&jb);
                set_err(err, err_cap, "each entry in 'images' must be a non-empty base64 string");
                return NULL;
            }
            if (!first_part) tripi_jb_putc(&jb, ',');
            append_ollama_image_part(&jb, im->v.str.s, im->v.str.len);
            first_part = false;
        }
        if (prompt && prompt[0]) {
            if (!first_part) tripi_jb_putc(&jb, ',');
            tripi_jb_puts(&jb, "{\"type\":\"text\",\"text\":");
            tripi_jb_cstr(&jb, prompt);
            tripi_jb_putc(&jb, '}');
        }
        tripi_jb_putc(&jb, ']');
    } else {
        tripi_jb_cstr(&jb, prompt ? prompt : "");
    }
    tripi_jb_puts(&jb, "}]");

    TriPiJson *out = tripi_json_parse(jb.buf, jb.len);
    tripi_jb_free(&jb);
    if (!out) {
        set_err(err, err_cap, "failed to construct generate messages");
    }
    return out;
}

static void jb_append_args_object(TriPiJsonBuf *jb, const char *args_json, size_t args_len) {
    if (args_json && args_len > 0) {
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

void tripi_ollama_format_tool_calls(TriPiJsonBuf *jb,
                                    const TriPiParsedToolCall *calls, int n_calls) {
    tripi_jb_putc(jb, '[');
    for (int i = 0; i < n_calls; i++) {
        if (i > 0) tripi_jb_putc(jb, ',');
        tripi_jb_printf(jb, "{\"function\":{\"index\":%d,\"name\":", i);
        tripi_jb_cstr(jb, calls[i].name ? calls[i].name : "");
        tripi_jb_puts(jb, ",\"arguments\":");
        const char *args = calls[i].arguments ? calls[i].arguments : "";
        jb_append_args_object(jb, args, strlen(args));
        tripi_jb_puts(jb, "}}");
    }
    tripi_jb_putc(jb, ']');
}

void tripi_ollama_format_stream_chunk(TriPiJsonBuf *jb, bool is_chat,
                                      const char *model, const char *created_at,
                                      const char *content, size_t content_len,
                                      const char *thinking, size_t thinking_len) {
    tripi_jb_puts(jb, "{\"model\":");
    tripi_jb_cstr(jb, model ? model : "");
    tripi_jb_puts(jb, ",\"created_at\":");
    tripi_jb_cstr(jb, created_at ? created_at : "");
    if (is_chat) {
        tripi_jb_puts(jb, ",\"message\":{\"role\":\"assistant\",\"content\":");
        tripi_jb_str(jb, content ? content : "", content ? content_len : 0u);
        if (thinking && thinking_len > 0) {
            tripi_jb_puts(jb, ",\"thinking\":");
            tripi_jb_str(jb, thinking, thinking_len);
        }
        tripi_jb_puts(jb, "},\"done\":false}\n");
    } else {
        tripi_jb_puts(jb, ",\"response\":");
        tripi_jb_str(jb, content ? content : "", content ? content_len : 0u);
        if (thinking && thinking_len > 0) {
            tripi_jb_puts(jb, ",\"thinking\":");
            tripi_jb_str(jb, thinking, thinking_len);
        }
        tripi_jb_puts(jb, ",\"done\":false}\n");
    }
}

void tripi_ollama_format_stream_tool_chunk(TriPiJsonBuf *jb,
                                           const char *model, const char *created_at,
                                           int tool_index, const char *name,
                                           const char *args_json, size_t args_len) {
    tripi_jb_puts(jb, "{\"model\":");
    tripi_jb_cstr(jb, model ? model : "");
    tripi_jb_puts(jb, ",\"created_at\":");
    tripi_jb_cstr(jb, created_at ? created_at : "");
    tripi_jb_printf(jb, ",\"message\":{\"role\":\"assistant\",\"content\":\"\",\"tool_calls\":[{\"function\":{\"index\":%d,\"name\":",
                    tool_index);
    tripi_jb_cstr(jb, name ? name : "");
    tripi_jb_puts(jb, ",\"arguments\":");
    jb_append_args_object(jb, args_json, args_len);
    tripi_jb_puts(jb, "}}]},\"done\":false}\n");
}

void tripi_ollama_format_done_object(TriPiJsonBuf *jb, bool is_chat, bool trailing_nl,
                                     const char *model, const char *created_at,
                                     const char *content, size_t content_len,
                                     const char *thinking, size_t thinking_len,
                                     const TriPiParsedToolCall *calls, int n_calls,
                                     const char *done_reason,
                                     int64_t total_ns, int64_t load_ns,
                                     int32_t prompt_eval_count, int64_t prompt_eval_ns,
                                     int32_t eval_count, int64_t eval_ns) {
    tripi_jb_puts(jb, "{\"model\":");
    tripi_jb_cstr(jb, model ? model : "");
    tripi_jb_puts(jb, ",\"created_at\":");
    tripi_jb_cstr(jb, created_at ? created_at : "");
    if (is_chat) {
        tripi_jb_puts(jb, ",\"message\":{\"role\":\"assistant\",\"content\":");
        tripi_jb_str(jb, content ? content : "", content ? content_len : 0u);
        if (thinking && thinking_len > 0) {
            tripi_jb_puts(jb, ",\"thinking\":");
            tripi_jb_str(jb, thinking, thinking_len);
        }
        if (calls && n_calls > 0) {
            tripi_jb_puts(jb, ",\"tool_calls\":");
            tripi_ollama_format_tool_calls(jb, calls, n_calls);
        }
        tripi_jb_putc(jb, '}');
    } else {
        tripi_jb_puts(jb, ",\"response\":");
        tripi_jb_str(jb, content ? content : "", content ? content_len : 0u);
        if (thinking && thinking_len > 0) {
            tripi_jb_puts(jb, ",\"thinking\":");
            tripi_jb_str(jb, thinking, thinking_len);
        }
    }
    tripi_jb_puts(jb, ",\"done\":true,\"done_reason\":");
    tripi_jb_cstr(jb, (done_reason && done_reason[0]) ? done_reason : "stop");
    tripi_jb_printf(jb,
        ",\"total_duration\":%lld,\"load_duration\":%lld"
        ",\"prompt_eval_count\":%d,\"prompt_eval_duration\":%lld"
        ",\"eval_count\":%d,\"eval_duration\":%lld}",
        (long long)total_ns, (long long)load_ns,
        (int)prompt_eval_count, (long long)prompt_eval_ns,
        (int)eval_count, (long long)eval_ns);
    if (trailing_nl) tripi_jb_putc(jb, '\n');
}

/* ============================================================================
 * Context & Keep-Alive Management
 * ============================================================================ */

void tripi_ollama_ctx_init(TriPiOllamaContext *ctx, const TriPiHttpTransport *tp,
                           const TriPiOllamaBackend *backend, void *backend_user) {
    memset(ctx, 0, sizeof(*ctx));
    ctx->tp = tp;
    if (backend) ctx->backend = *backend;
    ctx->backend_user = backend_user;
    pthread_mutex_init(&ctx->mu, NULL);
    ctx->keep_alive_s = 300; /* Ollama default: 5 minutes */
    ctx->last_used_epoch = time(NULL);
}

void tripi_ollama_ctx_destroy(TriPiOllamaContext *ctx) {
    if (!ctx) return;
    pthread_mutex_destroy(&ctx->mu);
}

static void ollama_touch_keep_alive(TriPiOllamaContext *ctx, bool has_ka, int64_t ka_s) {
    pthread_mutex_lock(&ctx->mu);
    ctx->last_used_epoch = time(NULL);
    if (has_ka) ctx->keep_alive_s = ka_s;
    pthread_mutex_unlock(&ctx->mu);
}

/* ============================================================================
 * Metadata Endpoints: /api/version, /api/tags, /api/ps, /api/show
 * ============================================================================ */

static void jb_ollama_details(TriPiJsonBuf *jb, const TriPiOllamaModelInfo *mi) {
    tripi_jb_puts(jb, "{\"parent_model\":\"\",\"format\":\"gguf\",\"family\":");
    tripi_jb_cstr(jb, mi->arch[0] ? mi->arch : "unknown");
    tripi_jb_puts(jb, ",\"families\":[");
    tripi_jb_cstr(jb, mi->arch[0] ? mi->arch : "unknown");
    if (mi->has_vision) {
        tripi_jb_puts(jb, ",\"clip\"");
    }
    tripi_jb_puts(jb, "],\"parameter_size\":\"\",\"quantization_level\":\"\"}");
}

static void handle_ollama_version(TriPiHttpConn *conn, const TriPiHttpReq *req, void *user) {
    (void)req;
    (void)user;
    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 64);
    tripi_jb_puts(&jb, "{\"version\":\"" TRIPI_VERSION "\"}");
    (void)tripi_http_conn_send_json(conn, 200, "OK", jb.buf, jb.len);
    tripi_jb_free(&jb);
}

static const char *ollama_status_text(int st) {
    switch (st) {
        case 200: return "OK";
        case 400: return "Bad Request";
        case 401: return "Unauthorized";
        case 403: return "Forbidden";
        case 404: return "Not Found";
        case 408: return "Request Timeout";
        case 409: return "Conflict";
        case 413: return "Payload Too Large";
        case 422: return "Unprocessable Entity";
        case 429: return "Too Many Requests";
        case 503: return "Service Unavailable";
        default:  return "Internal Server Error";
    }
}

static int ollama_parse_sched_controls(const TriPiJson *j,
                                       TriPiSchedPriority *out_prio,
                                       uint32_t *out_timeout_ms,
                                       char *err, size_t err_cap) {
    if (out_prio)       *out_prio       = TRIPI_PRIO_NORMAL;
    if (out_timeout_ms) *out_timeout_ms = 0u;
    if (!j || j->type != TRIPI_JSON_OBJECT) return 0;

    const TriPiJson *jp = tripi_json_get(j, "tripi_priority");
    if (jp && jp->type != TRIPI_JSON_NULL) {
        TriPiSchedPriority pr = TRIPI_PRIO_NORMAL;
        if (jp->type == TRIPI_JSON_STRING && jp->v.str.s) {
            if (memchr(jp->v.str.s, '\0', jp->v.str.len) != NULL) {
                set_err(err, err_cap, "tripi_priority contains embedded NUL");
                return -1;
            }
            if (strcmp(jp->v.str.s, "batch") == 0)            pr = TRIPI_PRIO_BATCH;
            else if (strcmp(jp->v.str.s, "normal") == 0)      pr = TRIPI_PRIO_NORMAL;
            else if (strcmp(jp->v.str.s, "interactive") == 0) pr = TRIPI_PRIO_INTERACTIVE;
            else {
                set_err(err, err_cap, "tripi_priority must be batch, normal, interactive, or -1/0/1");
                return -1;
            }
        } else if (jp->type == TRIPI_JSON_NUMBER && isfinite(jp->v.num) &&
                   floor(jp->v.num) == jp->v.num &&
                   (jp->v.num == -1.0 || jp->v.num == 0.0 || jp->v.num == 1.0)) {
            pr = (TriPiSchedPriority)(int)jp->v.num;
        } else {
            set_err(err, err_cap, "tripi_priority must be batch, normal, interactive, or -1/0/1");
            return -1;
        }
        if (out_prio) *out_prio = pr;
    }

    const TriPiJson *jt = tripi_json_get(j, "tripi_queue_timeout_ms");
    if (jt && jt->type != TRIPI_JSON_NULL) {
        if (jt->type != TRIPI_JSON_NUMBER || !isfinite(jt->v.num) ||
            floor(jt->v.num) != jt->v.num ||
            jt->v.num < 0.0 || jt->v.num > (double)TRIPI_SCHED_MAX_QUEUE_TIMEOUT_MS) {
            set_err(err, err_cap, "tripi_queue_timeout_ms must be an integer in [0, 300000]");
            return -1;
        }
        if (out_timeout_ms) *out_timeout_ms = (uint32_t)(uint64_t)jt->v.num;
    }
    return 0;
}

static void handle_ollama_tags(TriPiHttpConn *conn, const TriPiHttpReq *req, void *user) {
    (void)req;
    TriPiOllamaContext *ctx = (TriPiOllamaContext *)user;
    if (ctx->backend.format_tags) {
        TriPiJsonBuf jb;
        tripi_jb_init(&jb, 512);
        if (ctx->backend.format_tags(ctx->backend_user, &jb) == 0) {
            (void)tripi_http_conn_send_json(conn, 200, "OK", jb.buf, jb.len);
        } else {
            (void)tripi_http_conn_send_ollama_error(conn, 500, "Internal Server Error",
                                                    "failed to snapshot configured models");
        }
        tripi_jb_free(&jb);
        return;
    }

    TriPiOllamaModelInfo mi;
    memset(&mi, 0, sizeof(mi));
    if (ctx->backend.get_model_info) ctx->backend.get_model_info(ctx->backend_user, &mi);

    char ts[36];
    tripi_ollama_now_timestamp(ts);

    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 512);
    tripi_jb_puts(&jb, "{\"models\":[{\"name\":");
    tripi_jb_cstr(&jb, mi.model_name);
    tripi_jb_puts(&jb, ",\"model\":");
    tripi_jb_cstr(&jb, mi.model_name);
    tripi_jb_puts(&jb, ",\"modified_at\":");
    tripi_jb_cstr(&jb, ts);
    tripi_jb_printf(&jb, ",\"size\":%llu,\"digest\":", (unsigned long long)mi.size_bytes);
    tripi_jb_cstr(&jb, mi.digest[0] ? mi.digest : "000000000000");
    tripi_jb_puts(&jb, ",\"details\":");
    jb_ollama_details(&jb, &mi);
    tripi_jb_puts(&jb, "}]}");
    (void)tripi_http_conn_send_json(conn, 200, "OK", jb.buf, jb.len);
    tripi_jb_free(&jb);
}

static void handle_ollama_ps(TriPiHttpConn *conn, const TriPiHttpReq *req, void *user) {
    (void)req;
    TriPiOllamaContext *ctx = (TriPiOllamaContext *)user;
    if (ctx->backend.format_ps) {
        TriPiJsonBuf jb;
        tripi_jb_init(&jb, 512);
        if (ctx->backend.format_ps(ctx->backend_user, &jb) == 0) {
            (void)tripi_http_conn_send_json(conn, 200, "OK", jb.buf, jb.len);
        } else {
            (void)tripi_http_conn_send_ollama_error(conn, 500, "Internal Server Error",
                                                    "failed to snapshot loaded models");
        }
        tripi_jb_free(&jb);
        return;
    }

    TriPiOllamaModelInfo mi;
    memset(&mi, 0, sizeof(mi));
    if (ctx->backend.get_model_info) ctx->backend.get_model_info(ctx->backend_user, &mi);

    pthread_mutex_lock(&ctx->mu);
    int64_t ka = ctx->keep_alive_s;
    time_t last_used = ctx->last_used_epoch;
    pthread_mutex_unlock(&ctx->mu);

    char exp_ts[36];
    if (ka < 0) {
        snprintf(exp_ts, sizeof(exp_ts), "2999-12-31T23:59:59.000000Z");
    } else {
        tripi_ollama_format_timestamp(last_used + (time_t)ka, 0, exp_ts);
    }

    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 512);
    tripi_jb_puts(&jb, "{\"models\":[{\"name\":");
    tripi_jb_cstr(&jb, mi.model_name);
    tripi_jb_puts(&jb, ",\"model\":");
    tripi_jb_cstr(&jb, mi.model_name);
    tripi_jb_printf(&jb, ",\"size\":%llu,\"digest\":", (unsigned long long)mi.size_bytes);
    tripi_jb_cstr(&jb, mi.digest[0] ? mi.digest : "000000000000");
    tripi_jb_puts(&jb, ",\"details\":");
    jb_ollama_details(&jb, &mi);
    tripi_jb_puts(&jb, ",\"expires_at\":");
    tripi_jb_cstr(&jb, exp_ts);
    tripi_jb_printf(&jb, ",\"size_vram\":%llu}]}", (unsigned long long)mi.size_vram);
    (void)tripi_http_conn_send_json(conn, 200, "OK", jb.buf, jb.len);
    tripi_jb_free(&jb);
}

static void handle_ollama_show(TriPiHttpConn *conn, const TriPiHttpReq *req, void *user) {
    TriPiOllamaContext *ctx = (TriPiOllamaContext *)user;
    if (ctx->backend.format_show) {
        TriPiJson *j = NULL;
        const char *mname = NULL;
        if (req->body && req->body_len > 0u) {
            j = tripi_json_parse(req->body, req->body_len);
            if (!j || j->type != TRIPI_JSON_OBJECT) {
                tripi_json_free(j);
                (void)tripi_http_conn_send_ollama_error(conn, 400, "Bad Request",
                                                        "invalid JSON request body");
                return;
            }
            mname = tripi_json_get_str(j, "model", NULL);
            if (!mname) mname = tripi_json_get_str(j, "name", NULL);
        }
        TriPiJsonBuf jb;
        tripi_jb_init(&jb, 1024);
        int err_status = 500;
        char emsg[256] = {0};
        int rc = ctx->backend.format_show(ctx->backend_user, mname, &jb,
                                          &err_status, emsg, sizeof(emsg));
        tripi_json_free(j);
        if (rc == 0) {
            (void)tripi_http_conn_send_json(conn, 200, "OK", jb.buf, jb.len);
        } else {
            (void)tripi_http_conn_send_ollama_error(conn, err_status,
                                                    ollama_status_text(err_status),
                                                    emsg[0] ? emsg : "model lookup failed");
        }
        tripi_jb_free(&jb);
        return;
    }

    TriPiOllamaModelInfo mi;
    memset(&mi, 0, sizeof(mi));
    if (ctx->backend.get_model_info) ctx->backend.get_model_info(ctx->backend_user, &mi);

    TriPiJson *j = NULL;
    if (req->body && req->body_len > 0) {
        j = tripi_json_parse(req->body, req->body_len);
        if (!j || j->type != TRIPI_JSON_OBJECT) {
            tripi_json_free(j);
            (void)tripi_http_conn_send_ollama_error(conn, 400, "Bad Request", "invalid JSON request body");
            return;
        }
        const char *mname = tripi_json_get_str(j, "model", NULL);
        if (!mname) mname = tripi_json_get_str(j, "name", NULL);
        if (mname && mname[0] && !tripi_ollama_model_matches(mname, mi.model_name)) {
            char emsg[256];
            snprintf(emsg, sizeof(emsg), "model \"%s\" not found", mname);
            tripi_json_free(j);
            (void)tripi_http_conn_send_ollama_error(conn, 404, "Not Found", emsg);
            return;
        }
    }
    tripi_json_free(j);

    const char *arch = mi.arch[0] ? mi.arch : "unknown";
    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 1024);
    tripi_jb_puts(&jb, "{\"modelfile\":\"FROM ");
    tripi_jb_puts(&jb, mi.model_name);
    tripi_jb_printf(&jb, "\",\"parameters\":\"num_ctx %d\",\"template\":", mi.tmax);
    tripi_jb_cstr(&jb, mi.active_template[0] ? mi.active_template : arch);
    tripi_jb_puts(&jb, ",\"details\":");
    jb_ollama_details(&jb, &mi);
    tripi_jb_puts(&jb, ",\"model_info\":{\"general.architecture\":");
    tripi_jb_cstr(&jb, arch);
    tripi_jb_printf(&jb, ",\"%s.context_length\":%d", arch, mi.tmax);
    if (mi.H > 0)     tripi_jb_printf(&jb, ",\"%s.embedding_length\":%d", arch, mi.H);
    if (mi.nl > 0)    tripi_jb_printf(&jb, ",\"%s.block_count\":%d", arch, mi.nl);
    if (mi.NH > 0)    tripi_jb_printf(&jb, ",\"%s.attention.head_count\":%d", arch, mi.NH);
    if (mi.NKV > 0)   tripi_jb_printf(&jb, ",\"%s.attention.head_count_kv\":%d", arch, mi.NKV);
    if (mi.vocab > 0) tripi_jb_printf(&jb, ",\"%s.vocab_size\":%d", arch, mi.vocab);
    tripi_jb_puts(&jb, "},\"capabilities\":[\"completion\"");
    if (mi.has_vision) tripi_jb_puts(&jb, ",\"vision\"");
    if (mi.has_tools)  tripi_jb_puts(&jb, ",\"tools\"");
    tripi_jb_puts(&jb, "]}");

    (void)tripi_http_conn_send_json(conn, 200, "OK", jb.buf, jb.len);
    tripi_jb_free(&jb);
}

/* ============================================================================
 * Streaming NDJSON Pump (Non-Blocking, Backpressured, Tool-Call Aware)
 * ============================================================================ */

typedef struct {
    TriPiJsonBuf          *tx;
    const char            *model;
    bool                   is_chat;
    TriPiToolStreamParser *tsparser;
    const char            *forced_tool_name;
    int                    max_tool_calls;
    int                    emitted_tool_calls;
    bool                   suppress_cur_tool;
    bool                   has_pending_tool;
    int                    pending_tool_idx;
    char                   pending_tool_name[256];
    TriPiJsonBuf           pending_tool_args;
} NdjsonAppendCtx;

static void ndjson_flush_pending_tool(NdjsonAppendCtx *c) {
    if (!c->has_pending_tool) return;
    char ts[36];
    tripi_ollama_now_timestamp(ts);
    tripi_ollama_format_stream_tool_chunk(c->tx, c->model, ts,
                                          c->pending_tool_idx,
                                          c->pending_tool_name,
                                          c->pending_tool_args.buf,
                                          c->pending_tool_args.len);
    c->has_pending_tool = false;
    c->pending_tool_args.len = 0;
}

static void ndjson_emit_delta_cb(const TriPiSseDelta *d, void *user) {
    NdjsonAppendCtx *c = (NdjsonAppendCtx *)user;
    char ts[36];
    if (d->kind == TRIPI_SSE_DELTA_CONTENT) {
        ndjson_flush_pending_tool(c);
        c->suppress_cur_tool = false;
        tripi_ollama_now_timestamp(ts);
        tripi_ollama_format_stream_chunk(c->tx, c->is_chat, c->model, ts,
                                         d->data, d->len, NULL, 0);
    } else if (d->kind == TRIPI_SSE_DELTA_REASONING) {
        ndjson_flush_pending_tool(c);
        c->suppress_cur_tool = false;
        tripi_ollama_now_timestamp(ts);
        tripi_ollama_format_stream_chunk(c->tx, c->is_chat, c->model, ts,
                                         "", 0, d->data, d->len);
    } else if (d->kind == TRIPI_SSE_DELTA_TOOL_HEAD) {
        ndjson_flush_pending_tool(c);
        c->suppress_cur_tool = false;
        const char *tname = d->name ? d->name : "";
        if ((c->forced_tool_name && c->forced_tool_name[0] && strcmp(tname, c->forced_tool_name) != 0) ||
            (c->max_tool_calls > 0 && c->emitted_tool_calls >= c->max_tool_calls)) {
            c->suppress_cur_tool = true;
            return;
        }
        c->has_pending_tool = true;
        c->pending_tool_idx = c->emitted_tool_calls++;
        snprintf(c->pending_tool_name, sizeof(c->pending_tool_name), "%s", tname);
        c->pending_tool_args.len = 0;
    } else if (d->kind == TRIPI_SSE_DELTA_TOOL_ARGS) {
        if (!c->suppress_cur_tool && c->has_pending_tool && d->data && d->len > 0) {
            tripi_jb_raw(&c->pending_tool_args, d->data, d->len);
        }
    }
}

static void ndjson_append_chunk_cb(int32_t tok_id, const char *piece, size_t plen, void *user) {
    (void)tok_id;
    NdjsonAppendCtx *c = (NdjsonAppendCtx *)user;
    if (c->tsparser) {
        tripi_tool_stream_feed(c->tsparser, piece, plen);
        return;
    }
    char ts[36];
    tripi_ollama_now_timestamp(ts);
    tripi_ollama_format_stream_chunk(c->tx, c->is_chat, c->model, ts,
                                     piece, plen, NULL, 0);
}

static bool ollama_arch_is_nemotron_h(const char *arch) {
    return arch && (strcmp(arch, "nemotron_h_moe") == 0 || strcmp(arch, "nemotron_h") == 0);
}

static int pump_ndjson_nonblocking(TriPiOllamaContext *ctx, TriPiHttpConn *conn, void *handle,
                                   const char *model_name, bool is_chat,
                                   const TriPiJson *jtools, uint64_t req_seq,
                                   bool parse_tools, bool starts_in_think, bool glimmer_mode,
                                   bool force_xml_parse,
                                   TriPiToolParserMode tool_parser_mode,
                                   const char *forced_tool_name,
                                   int max_tool_calls,
                                   const char *recall_sources,
                                   double t0_sec, int64_t load_ns,
                                   TriPiGenStats *out_stats) {
    (void)tripi_http_conn_set_nonblock(conn, true);

    char extra_hdr[600];
    extra_hdr[0] = '\0';
    if (recall_sources && recall_sources[0]) {
        snprintf(extra_hdr, sizeof(extra_hdr), "X-TriPi-Recall-Sources: %s\r\n", recall_sources);
    }
    char hdr_buf[2048];
    size_t hdr_len = 0u;
    if (tripi_http_conn_begin_stream(conn, 200, "OK", "application/x-ndjson",
                                     extra_hdr[0] ? extra_hdr : NULL,
                                     hdr_buf, sizeof(hdr_buf), &hdr_len) != TRIPI_HTTP_SEND_OK) {
        if (ctx->backend.cancel) {
            ctx->backend.cancel(ctx->backend_user, handle, "stream_header_error");
        }
        if (ctx->backend.wait_done) {
            (void)ctx->backend.wait_done(ctx->backend_user, handle, NULL, NULL, out_stats);
        }
        return -1;
    }

    TriPiJsonBuf tx;
    tripi_jb_init(&tx, 4096u);
    size_t tx_sent = 0u;
    tripi_jb_raw(&tx, hdr_buf, hdr_len);

    TriPiToolStreamParser tsparser;
    bool parser_disabled = (tool_parser_mode == TRIPI_TOOL_PARSER_NONE);
    bool eff_parse_tools = is_chat && !parser_disabled && (parse_tools || force_xml_parse);
    bool use_tsparser = (is_chat && (eff_parse_tools || starts_in_think || glimmer_mode)) ||
                        (!is_chat && (starts_in_think || (!parser_disabled && force_xml_parse)));
    NdjsonAppendCtx nctx;
    memset(&nctx, 0, sizeof(nctx));
    nctx.tx               = &tx;
    nctx.model            = model_name;
    nctx.is_chat          = is_chat;
    nctx.forced_tool_name = forced_tool_name;
    nctx.max_tool_calls   = max_tool_calls;
    tripi_jb_init(&nctx.pending_tool_args, 256u);

    if (use_tsparser) {
        tripi_tool_stream_init(&tsparser, jtools, req_seq, max_tool_calls,
                               eff_parse_tools, starts_in_think, ndjson_emit_delta_cb, &nctx);
        if (glimmer_mode) tripi_tool_stream_set_glimmer(&tsparser, true);
        tripi_tool_stream_set_mode(&tsparser, tool_parser_mode);
        nctx.tsparser = &tsparser;
    }

    int wake_fd = ctx->backend.wake_fd ? ctx->backend.wake_fd(ctx->backend_user, handle) : -1;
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
                if (ctx->backend.on_wire_chunk) {
                    ctx->backend.on_wire_chunk(ctx->backend_user, handle, wrote);
                }
            } else if (wrc == 0) {
                if (write_stall_since == 0.0) write_stall_since = tripi_mono_sec();
                else if (tripi_mono_sec() - write_stall_since >= write_timeout_s) {
                    conn->write_error = true;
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
            int n_drained = ctx->backend.drain_chunks
                ? ctx->backend.drain_chunks(ctx->backend_user, handle, ndjson_append_chunk_cb, &nctx)
                : -1;
            if (n_drained > 0) {
                continue;
            } else if (n_drained < 0) {
                stream_done = true;
                int wrc = 0;
                if (ctx->backend.wait_done) {
                    wrc = ctx->backend.wait_done(ctx->backend_user, handle, NULL, NULL, out_stats);
                }
                if (ctx->backend.was_timed_out && ctx->backend.was_timed_out(ctx->backend_user, handle)) {
                    tripi_jb_puts(&tx, "{\"error\":\"request timed out in queue\",\"done\":true,\"done_reason\":\"timeout\"}\n");
                    stream_err = true;
                    sent_final = true;
                    continue;
                }
                if (ctx->backend.was_cancelled && ctx->backend.was_cancelled(ctx->backend_user, handle)) {
                    conn->close_reason = TRIPI_HTTP_CLOSE_CANCELLED;
                    sock_err = true;
                    break;
                }
                if (wrc != 0) {
                    tripi_jb_puts(&tx, "{\"error\":\"inference generation failed\"}\n");
                    stream_err = true;
                    sent_final = true;
                    continue;
                }
                if (use_tsparser) {
                    tripi_tool_stream_finish(&tsparser);
                }
                ndjson_flush_pending_tool(&nctx);

                char ts[36];
                tripi_ollama_now_timestamp(ts);
                int64_t total_ns = (int64_t)((tripi_mono_sec() - t0_sec) * 1e9);
                if (total_ns < 0) total_ns = 0;
                int64_t pf_ns  = (int64_t)(out_stats->prefill_s * 1e9);
                int64_t dec_ns = (int64_t)(out_stats->decode_s * 1e9);
                const char *done_reason = out_stats->finish_reason[0] ? out_stats->finish_reason : "stop";

                tripi_ollama_format_done_object(&tx, is_chat, true, model_name, ts,
                                                "", 0, NULL, 0, NULL, 0,
                                                done_reason, total_ns, load_ns,
                                                out_stats->prompt_tokens, pf_ns,
                                                out_stats->generated_tokens, dec_ns);
                sent_final = true;
                continue;
            }
        }

        struct pollfd pfds[3];
        int nfds = 0;
        int sock_i = nfds;
        bool has_pending = (tx_sent < tx.len);
        pfds[nfds].fd     = conn->fd;
        pfds[nfds].events = (has_pending ? POLLOUT : 0) | POLLRDHUP | POLLERR | POLLHUP;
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

        int pr = poll(pfds, (nfds_t)nfds, 100);
        if (pr < 0) {
            if (errno == EINTR) continue;
            conn->write_error = true;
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
            uint64_t tmp = 0;
            ssize_t rr = read(wake_fd, &tmp, sizeof(tmp));
            (void)rr;
        }
        if (ctx->backend.was_cancelled && ctx->backend.is_done &&
            ctx->backend.was_cancelled(ctx->backend_user, handle) &&
            !(ctx->backend.was_timed_out && ctx->backend.was_timed_out(ctx->backend_user, handle)) &&
            ctx->backend.is_done(ctx->backend_user, handle)) {
            conn->close_reason = TRIPI_HTTP_CLOSE_CANCELLED;
            sock_err = true;
            break;
        }
    }

    if (use_tsparser) tripi_tool_stream_free(&tsparser);
    tripi_jb_free(&nctx.pending_tool_args);
    tripi_jb_free(&tx);

    if (sock_err || tripi_http_is_shutting_down(&conn->tp)) {
        if (tripi_http_is_shutting_down(&conn->tp) && conn->close_reason == TRIPI_HTTP_CLOSE_NONE) {
            conn->close_reason = TRIPI_HTTP_CLOSE_SHUTDOWN;
        }
        if (ctx->backend.cancel) {
            ctx->backend.cancel(ctx->backend_user, handle,
                                tripi_http_is_shutting_down(&conn->tp) ? "shutdown" : "client_disconnect");
        }
        if (ctx->backend.wait_done) {
            (void)ctx->backend.wait_done(ctx->backend_user, handle, NULL, NULL, out_stats);
        }
        return -1;
    }
    return stream_err ? -1 : 0;
}

/* Split optional <think>...</think> block for non-streaming Ollama responses */
static void ollama_split_thinking(const char *text, size_t len, bool starts_in_think,
                                  const char **out_think, size_t *out_tlen,
                                  const char **out_ans, size_t *out_alen) {
    *out_think = NULL; *out_tlen = 0;
    *out_ans = text; *out_alen = len;
    if (!text || len < 8u) return;
    const char *t0 = strstr(text, "<think>");
    const char *rs = NULL;
    const char *t1 = NULL;
    if (t0) {
        rs = t0 + 7;
        t1 = strstr(rs, "</think>");
    } else if (starts_in_think) {
        rs = text;
        t1 = strstr(text, "</think>");
    }
    if (!t1) return;
    while (rs < t1 && (*rs == '\n' || *rs == '\r')) rs++;
    const char *re = t1;
    while (re > rs && (re[-1] == '\n' || re[-1] == '\r')) re--;
    *out_think = rs;
    *out_tlen  = (size_t)(re - rs);

    const char *as = t1 + 8;
    const char *ae = text + len;
    while (as < ae && (*as == '\n' || *as == '\r')) as++;
    *out_ans  = as;
    *out_alen = (size_t)(ae - as);
}

/* ============================================================================
 * /api/generate & /api/chat Handler
 * ============================================================================ */

static void handle_ollama_infer(TriPiHttpConn *conn, const TriPiHttpReq *req, TriPiOllamaContext *ctx, bool is_chat) {
    double t0 = tripi_mono_sec();
    bool multi_mode = ctx->backend.multi_model_mode;
    TriPiOllamaModelInfo mi;
    memset(&mi, 0, sizeof(mi));
    if (!multi_mode) {
        if (ctx->backend.get_model_info) ctx->backend.get_model_info(ctx->backend_user, &mi);
        if (mi.is_image_gen) {
            (void)tripi_http_conn_send_ollama_error(conn, 400, "Bad Request",
                                                    "loaded model is text-to-image and does not support text generation");
            return;
        }
    }

    TriPiJson *j = tripi_json_parse(req->body, req->body_len);
    if (!j || j->type != TRIPI_JSON_OBJECT) {
        tripi_json_free(j);
        (void)tripi_http_conn_send_ollama_error(conn, 400, "Bad Request", "invalid JSON request body");
        return;
    }

    const TriPiJson *jm = tripi_json_get(j, "model");
    if (jm && jm->type != TRIPI_JSON_NULL && jm->type != TRIPI_JSON_STRING) {
        tripi_json_free(j);
        (void)tripi_http_conn_send_ollama_error(conn, 400, "Bad Request", "'model' must be a string");
        return;
    }
    const char *req_model = (jm && jm->type == TRIPI_JSON_STRING) ? jm->v.str.s : NULL;
    if (!multi_mode && req_model && req_model[0] && !tripi_ollama_model_matches(req_model, mi.model_name)) {
        char emsg[256];
        snprintf(emsg, sizeof(emsg), "model \"%s\" not found", req_model);
        tripi_json_free(j);
        (void)tripi_http_conn_send_ollama_error(conn, 404, "Not Found", emsg);
        return;
    }

    const char *resp_model = (req_model && req_model[0]) ? req_model : mi.model_name;

    TriPiOllamaGenReq oreq;
    memset(&oreq, 0, sizeof(oreq));
    oreq.is_chat         = is_chat;
    oreq.stream          = tripi_json_get_bool(j, "stream", true); /* Ollama defaults stream=true */
    oreq.raw             = tripi_json_get_bool(j, "raw", false);
    oreq.requested_model = req_model;
    oreq.joptions        = tripi_json_get(j, "options");
    if (!multi_mode) {
        oreq.gp = mi.default_gp;
    }
    snprintf(oreq.tenant_hdr, sizeof(oreq.tenant_hdr), "%s", req->tenant_hdr);
    oreq.tenant_hdr_truncated = req->tenant_hdr_truncated;
    snprintf(oreq.auth, sizeof(oreq.auth), "%s", req->auth);
    snprintf(oreq.api_key_hdr, sizeof(oreq.api_key_hdr), "%s", req->api_key_hdr);
    snprintf(oreq.request_id, sizeof(oreq.request_id), "%s", req->request_id);

    {
        char sc_err[192] = {0};
        if (ollama_parse_sched_controls(j, &oreq.priority, &oreq.queue_timeout_ms,
                                        sc_err, sizeof(sc_err)) != 0) {
            tripi_json_free(j);
            (void)tripi_http_conn_send_ollama_error(conn, 400, "Bad Request",
                                                    sc_err[0] ? sc_err : "invalid queue controls");
            return;
        }
    }

    const TriPiJson *jthink = tripi_json_get(j, "think");
    if (jthink && jthink->type == TRIPI_JSON_BOOL) {
        oreq.enable_thinking = jthink->v.b;
        oreq.enable_thinking_explicit = true;
    }
    const TriPiJson *jrec = tripi_json_get(j, "use_recall");
    if (jrec && jrec->type == TRIPI_JSON_BOOL) {
        oreq.use_recall_explicit = true;
        oreq.use_recall = jrec->v.b;
    }
    const TriPiJson *jrbm = tripi_json_get(j, "recall_budget_mode");
    if (jrbm && jrbm->type != TRIPI_JSON_NULL) {
        if (jrbm->type != TRIPI_JSON_STRING || !jrbm->v.str.s || jrbm->v.str.len == 0u ||
            memchr(jrbm->v.str.s, '\0', jrbm->v.str.len) != NULL ||
            jrbm->v.str.len >= sizeof(oreq.recall_budget_mode)) {
            tripi_json_free(j);
            (void)tripi_http_conn_send_ollama_error(
                conn, 400, "Bad Request",
                "recall_budget_mode must be auto, skip, compact, medium, or full");
            return;
        }
        oreq.recall_budget_mode_explicit = true;
        memcpy(oreq.recall_budget_mode, jrbm->v.str.s, jrbm->v.str.len);
        oreq.recall_budget_mode[jrbm->v.str.len] = '\0';
    }
    const TriPiJson *jten = tripi_json_get(j, "tenant_id");
    if (jten && jten->type != TRIPI_JSON_NULL) {
        if (jten->type != TRIPI_JSON_STRING || !jten->v.str.s ||
            (jten->v.str.len > 0u && memchr(jten->v.str.s, '\0', jten->v.str.len) != NULL)) {
            tripi_json_free(j);
            (void)tripi_http_conn_send_ollama_error(conn, 400, "Bad Request",
                                                    "tenant_id must be a string without embedded NUL bytes");
            return;
        }
        oreq.body_tenant     = jten->v.str.s;
        oreq.body_tenant_len = jten->v.str.len;
    }
    oreq.parallel_tool_calls = true;
    const TriPiJson *jptc = tripi_json_get(j, "parallel_tool_calls");
    if (jptc && jptc->type == TRIPI_JSON_BOOL) {
        oreq.parallel_tool_calls_present = true;
        oreq.parallel_tool_calls = jptc->v.b;
    }

    const TriPiJson *jconv = tripi_json_get(j, "conversation_id");
    if (jconv && jconv->type != TRIPI_JSON_NULL) {
        if (jconv->type != TRIPI_JSON_STRING || !jconv->v.str.s ||
            (jconv->v.str.len > 0u && memchr(jconv->v.str.s, '\0', jconv->v.str.len) != NULL)) {
            tripi_json_free(j);
            (void)tripi_http_conn_send_ollama_error(conn, 400, "Bad Request",
                                                    "conversation_id must be a string without embedded NUL bytes");
            return;
        }
        oreq.conversation_id     = jconv->v.str.s;
        oreq.conversation_id_len = jconv->v.str.len;
    }
    const TriPiJson *jaoo = tripi_json_get(j, "archive_opt_out");
    if (jaoo && jaoo->type != TRIPI_JSON_NULL) {
        if (jaoo->type != TRIPI_JSON_BOOL) {
            tripi_json_free(j);
            (void)tripi_http_conn_send_ollama_error(conn, 400, "Bad Request",
                                                    "archive_opt_out must be a boolean");
            return;
        }
        oreq.archive_opt_out_explicit = true;
        oreq.archive_opt_out          = jaoo->v.b;
    }

    const TriPiJson *jka = tripi_json_get(j, "keep_alive");
    if (jka && jka->type != TRIPI_JSON_NULL) {
        if (tripi_ollama_parse_keep_alive_ms(jka, &oreq.keep_alive_ms) != 0) {
            tripi_json_free(j);
            (void)tripi_http_conn_send_ollama_error(conn, 400, "Bad Request", "invalid keep_alive duration");
            return;
        }
        if (oreq.keep_alive_ms < 0LL)      oreq.keep_alive_s = -1LL;
        else if (oreq.keep_alive_ms == 0LL) oreq.keep_alive_s = 0LL;
        else {
            int64_t sec = oreq.keep_alive_ms / 1000LL;
            oreq.keep_alive_s = (sec < 1LL) ? 1LL : sec;
        }
        oreq.keep_alive_present = true;
    }

    /* Handle Ollama load/unload ping: empty prompt (/api/generate) or empty messages (/api/chat) */
    if (!is_chat) {
        const TriPiJson *jp = tripi_json_get(j, "prompt");
        if (jp && jp->type != TRIPI_JSON_NULL && jp->type != TRIPI_JSON_STRING) {
            tripi_json_free(j);
            (void)tripi_http_conn_send_ollama_error(conn, 400, "Bad Request", "'prompt' must be a string");
            return;
        }
        const TriPiJson *ji = tripi_json_get(j, "images");
        bool has_prompt = (jp && jp->type == TRIPI_JSON_STRING && jp->v.str.len > 0);
        bool has_imgs   = (ji && ji->type == TRIPI_JSON_ARRAY && ji->v.arr.len > 0);
        if (!has_prompt && !has_imgs) {
            char ping_model[128];
            snprintf(ping_model, sizeof(ping_model), "%s", resp_model ? resp_model : "");
            int64_t ping_load_ns = mi.load_duration_ns;
            if (ctx->backend.handle_keep_alive_ping_ex) {
                int perr_st = 500;
                char perr_msg[256] = {0};
                if (ctx->backend.handle_keep_alive_ping_ex(ctx->backend_user, conn, req, &oreq,
                                                           ping_model, sizeof(ping_model), &ping_load_ns,
                                                           &perr_st, perr_msg, sizeof(perr_msg)) != 0) {
                    tripi_json_free(j);
                    (void)tripi_http_conn_send_ollama_error(conn, perr_st, ollama_status_text(perr_st),
                                                            perr_msg[0] ? perr_msg : "model load/unload ping failed");
                    return;
                }
            } else if (ctx->backend.handle_keep_alive_ping) {
                int perr_st = 500;
                char perr_msg[256] = {0};
                if (ctx->backend.handle_keep_alive_ping(ctx->backend_user, req_model, false,
                                                        oreq.keep_alive_present, oreq.keep_alive_s,
                                                        ping_model, sizeof(ping_model), &ping_load_ns,
                                                        &perr_st, perr_msg, sizeof(perr_msg)) != 0) {
                    tripi_json_free(j);
                    (void)tripi_http_conn_send_ollama_error(conn, perr_st, ollama_status_text(perr_st),
                                                            perr_msg[0] ? perr_msg : "model load/unload ping failed");
                    return;
                }
            }
            if (!multi_mode) {
                ollama_touch_keep_alive(ctx, oreq.keep_alive_present, oreq.keep_alive_s);
            }
            char ts[36];
            tripi_ollama_now_timestamp(ts);
            const char *reason = (oreq.keep_alive_present && oreq.keep_alive_ms == 0LL) ? "unload" : "load";
            TriPiJsonBuf jb;
            tripi_jb_init(&jb, 256);
            tripi_ollama_format_done_object(&jb, false, false, ping_model, ts,
                                            "", 0, NULL, 0, NULL, 0, reason,
                                            0, ping_load_ns, 0, 0, 0, 0);
            (void)tripi_http_conn_send_json(conn, 200, "OK", jb.buf, jb.len);
            tripi_jb_free(&jb);
            tripi_json_free(j);
            return;
        }
        const TriPiJson *jsfx = tripi_json_get(j, "suffix");
        if (jsfx && jsfx->type == TRIPI_JSON_STRING && jsfx->v.str.len > 0) {
            tripi_json_free(j);
            (void)tripi_http_conn_send_ollama_error(conn, 400, "Bad Request", "suffix is not supported");
            return;
        }
        oreq.prompt     = (jp && jp->type == TRIPI_JSON_STRING) ? jp->v.str.s : "";
        oreq.prompt_len = (jp && jp->type == TRIPI_JSON_STRING) ? jp->v.str.len : 0u;
        oreq.system     = tripi_json_get_str(j, "system", NULL);
        if (!oreq.raw || has_imgs) {
            char merr[256] = {0};
            oreq.jmsgs = tripi_ollama_build_generate_messages(oreq.system, oreq.prompt, ji,
                                                              &oreq.has_images, merr, sizeof(merr));
            if (!oreq.jmsgs) {
                tripi_json_free(j);
                (void)tripi_http_conn_send_ollama_error(conn, 400, "Bad Request", merr);
                return;
            }
            if (oreq.has_images) oreq.raw = false;
        }
    } else {
        const TriPiJson *jmsgs = tripi_json_get(j, "messages");
        bool empty_msgs_arr = (jmsgs && jmsgs->type == TRIPI_JSON_ARRAY && jmsgs->v.arr.len == 0u);
        bool missing_msgs   = (!jmsgs || jmsgs->type == TRIPI_JSON_NULL);
        if (empty_msgs_arr || (missing_msgs && oreq.keep_alive_present)) {
            char ping_model[128];
            snprintf(ping_model, sizeof(ping_model), "%s", resp_model ? resp_model : "");
            int64_t ping_load_ns = mi.load_duration_ns;
            if (ctx->backend.handle_keep_alive_ping_ex) {
                int perr_st = 500;
                char perr_msg[256] = {0};
                if (ctx->backend.handle_keep_alive_ping_ex(ctx->backend_user, conn, req, &oreq,
                                                           ping_model, sizeof(ping_model), &ping_load_ns,
                                                           &perr_st, perr_msg, sizeof(perr_msg)) != 0) {
                    tripi_json_free(j);
                    (void)tripi_http_conn_send_ollama_error(conn, perr_st, ollama_status_text(perr_st),
                                                            perr_msg[0] ? perr_msg : "model load/unload ping failed");
                    return;
                }
            } else if (ctx->backend.handle_keep_alive_ping) {
                int perr_st = 500;
                char perr_msg[256] = {0};
                if (ctx->backend.handle_keep_alive_ping(ctx->backend_user, req_model, true,
                                                        oreq.keep_alive_present, oreq.keep_alive_s,
                                                        ping_model, sizeof(ping_model), &ping_load_ns,
                                                        &perr_st, perr_msg, sizeof(perr_msg)) != 0) {
                    tripi_json_free(j);
                    (void)tripi_http_conn_send_ollama_error(conn, perr_st, ollama_status_text(perr_st),
                                                            perr_msg[0] ? perr_msg : "model load/unload ping failed");
                    return;
                }
            }
            if (!multi_mode) {
                ollama_touch_keep_alive(ctx, oreq.keep_alive_present, oreq.keep_alive_s);
            }
            char ts[36];
            tripi_ollama_now_timestamp(ts);
            const char *reason = (oreq.keep_alive_present && oreq.keep_alive_ms == 0LL) ? "unload" : "load";
            TriPiJsonBuf jb;
            tripi_jb_init(&jb, 256);
            tripi_ollama_format_done_object(&jb, true, false, ping_model, ts,
                                            "", 0, NULL, 0, NULL, 0, reason,
                                            0, ping_load_ns, 0, 0, 0, 0);
            (void)tripi_http_conn_send_json(conn, 200, "OK", jb.buf, jb.len);
            tripi_jb_free(&jb);
            tripi_json_free(j);
            return;
        }
        if (missing_msgs) {
            tripi_json_free(j);
            (void)tripi_http_conn_send_ollama_error(conn, 400, "Bad Request", "missing non-empty 'messages' array");
            return;
        }
        char merr[256] = {0};
        oreq.jmsgs = tripi_ollama_normalize_messages(jmsgs, &oreq.has_images, merr, sizeof(merr));
        if (!oreq.jmsgs) {
            tripi_json_free(j);
            (void)tripi_http_conn_send_ollama_error(conn, 400, "Bad Request", merr);
            return;
        }
        oreq.jtools       = tripi_json_get(j, "tools");
        oreq.jtool_choice = tripi_json_get(j, "tool_choice");
    }

    char ferr[256] = {0};
    const TriPiJson *jopts = tripi_json_get(j, "options");
    if (!multi_mode) {
        if (tripi_ollama_apply_options(jopts, mi.tmax, &oreq.gp,
                                       oreq.custom_stops, &oreq.n_custom_stops,
                                       ferr, sizeof(ferr)) != 0) {
            tripi_json_free(oreq.jmsgs);
            tripi_json_free(j);
            (void)tripi_http_conn_send_ollama_error(conn, 400, "Bad Request", ferr);
            return;
        }
        if (tripi_gen_compat_parse_ollama && tripi_gen_compat_result_free) {
            TriPiGenCompatResult cres;
            TriPiGenCompatError  cerr;
            memset(&cerr, 0, sizeof(cerr));
            if (tripi_gen_compat_parse_ollama(j, is_chat, NULL, &oreq.gp,
                                              oreq.custom_stops, oreq.n_custom_stops,
                                              &cres, &cerr) != 0) {
                tripi_json_free(oreq.jmsgs);
                tripi_json_free(j);
                int cst = (cerr.http_status >= 400 && cerr.http_status <= 599) ? cerr.http_status : 400;
                (void)tripi_http_conn_send_ollama_error(conn, cst, ollama_status_text(cst),
                                                        cerr.message[0] ? cerr.message : "invalid generation parameters");
                return;
            }
            oreq.gp = cres.gp;
            tripi_gen_compat_result_free(&cres);
        }
    } else if (jopts && jopts->type != TRIPI_JSON_NULL && jopts->type != TRIPI_JSON_OBJECT) {
        tripi_json_free(oreq.jmsgs);
        tripi_json_free(j);
        (void)tripi_http_conn_send_ollama_error(conn, 400, "Bad Request", "'options' must be a JSON object");
        return;
    }

    const TriPiJson *jfmt = tripi_json_get(j, "format");
    if (jfmt && jfmt->type != TRIPI_JSON_NULL) {
        oreq.jresponse_format = tripi_ollama_translate_format(jfmt, ferr, sizeof(ferr));
        if (!oreq.jresponse_format && ferr[0]) {
            tripi_json_free(oreq.jmsgs);
            tripi_json_free(j);
            (void)tripi_http_conn_send_ollama_error(conn, 400, "Bad Request", ferr);
            return;
        }
    }

    if (!ctx->backend.submit) {
        tripi_json_free(oreq.jresponse_format);
        tripi_json_free(oreq.jmsgs);
        tripi_json_free(j);
        (void)tripi_http_conn_send_ollama_error(conn, 503, "Service Unavailable", "inference backend unavailable");
        return;
    }

    TriPiOllamaSubmitOut sout;
    memset(&sout, 0, sizeof(sout));
    int err_status = 500;
    char err_msg[256] = {0};
    const TriPiJson *prev_tls_j = g_ollama_tls_req_json;
    g_ollama_tls_req_json = j;
    int sub_rc = ctx->backend.submit(ctx->backend_user, &oreq, &sout, &err_status, err_msg, sizeof(err_msg));
    g_ollama_tls_req_json = prev_tls_j;
    if (sub_rc != 0) {
        tripi_json_free(oreq.jresponse_format);
        tripi_json_free(oreq.jmsgs);
        tripi_json_free(j);
        const char *st_text = ollama_status_text(err_status);
        const char *emsg = err_msg[0] ? err_msg : "inference submission failed";
        if (sout.retry_after_s > 0) {
            char extra_err_hdr[64];
            snprintf(extra_err_hdr, sizeof(extra_err_hdr), "Retry-After: %d\r\n", sout.retry_after_s);
            TriPiJsonBuf ejb;
            tripi_jb_init(&ejb, strlen(emsg) + 32u);
            tripi_jb_puts(&ejb, "{\"error\":");
            tripi_jb_cstr(&ejb, emsg);
            tripi_jb_putc(&ejb, '}');
            (void)tripi_http_conn_send_json_ex(conn, err_status, st_text, extra_err_hdr, ejb.buf, ejb.len);
            tripi_jb_free(&ejb);
        } else {
            (void)tripi_http_conn_send_ollama_error(conn, err_status, st_text, emsg);
        }
        return;
    }
    if (!multi_mode) {
        ollama_touch_keep_alive(ctx, oreq.keep_alive_present, oreq.keep_alive_s);
    }

    TriPiGenStats st;
    memset(&st, 0, sizeof(st));
    const char *eff_resp_model = sout.resolved_model[0] ? sout.resolved_model
                               : ((resp_model && resp_model[0]) ? resp_model : "");
    const char *eff_arch       = sout.resolved_arch[0] ? sout.resolved_arch : mi.arch;
    int64_t     eff_load_ns    = multi_mode ? sout.load_duration_ns : mi.load_duration_ns;
    bool is_nh = ollama_arch_is_nemotron_h(eff_arch);
    const char *eff_forced_tool = sout.forced_tool_name[0]
                                ? sout.forced_tool_name
                                : tripi_tool_choice_forced_name(oreq.jtool_choice);

    if (oreq.stream) {
        int prc = pump_ndjson_nonblocking(ctx, conn, sout.handle, eff_resp_model, is_chat,
                                          oreq.jtools, sout.req_seq,
                                          sout.parse_tools, sout.starts_in_think, sout.glimmer_mode,
                                          is_nh, sout.tool_parser_mode,
                                          eff_forced_tool, sout.max_tool_calls,
                                          sout.recall_sources,
                                          t0, eff_load_ns, &st);
        bool was_canc = ctx->backend.was_cancelled
                      ? ctx->backend.was_cancelled(ctx->backend_user, sout.handle) : false;
        if (ctx->backend.on_infer_done) {
            ctx->backend.on_infer_done(ctx->backend_user, sout.handle, prc == 0, was_canc, &st);
        }
        if (ctx->backend.release) ctx->backend.release(ctx->backend_user, sout.handle);
        if (ctx->backend.record_result) ctx->backend.record_result(ctx->backend_user, prc == 0, &st);
        tripi_json_free(oreq.jresponse_format);
        tripi_json_free(oreq.jmsgs);
        tripi_json_free(j);
        return;
    }

    /* Non-streaming path */
    char *text = NULL;
    size_t text_len = 0;
    int wrc = ctx->backend.wait_done
        ? ctx->backend.wait_done(ctx->backend_user, sout.handle, &text, &text_len, &st)
        : -1;
    bool was_to   = ctx->backend.was_timed_out
                  ? ctx->backend.was_timed_out(ctx->backend_user, sout.handle) : false;
    bool was_canc = ctx->backend.was_cancelled
                  ? ctx->backend.was_cancelled(ctx->backend_user, sout.handle) : false;
    if (ctx->backend.on_infer_done) {
        ctx->backend.on_infer_done(ctx->backend_user, sout.handle, wrc == 0, was_canc, &st);
    }
    if (ctx->backend.release) ctx->backend.release(ctx->backend_user, sout.handle);

    if (wrc != 0) {
        free(text);
        if (ctx->backend.record_result) ctx->backend.record_result(ctx->backend_user, false, &st);
        tripi_json_free(oreq.jresponse_format);
        tripi_json_free(oreq.jmsgs);
        tripi_json_free(j);
        if (was_to) {
            (void)tripi_http_conn_send_ollama_error(conn, 408, "Request Timeout",
                                                    "request timed out in queue");
        } else if (was_canc) {
            (void)tripi_http_conn_send_ollama_error(conn, 503, "Service Unavailable",
                                                    "inference request cancelled");
        } else {
            (void)tripi_http_conn_send_ollama_error(conn, 500, "Internal Server Error",
                                                    "inference generation failed");
        }
        return;
    }
    if (!text) { text = strdup(""); text_len = 0; }
    if (ctx->backend.record_result) ctx->backend.record_result(ctx->backend_user, true, &st);

    char ts[36];
    tripi_ollama_now_timestamp(ts);
    int64_t total_ns = (int64_t)((tripi_mono_sec() - t0) * 1e9);
    if (total_ns < 0) total_ns = 0;
    int64_t pf_ns  = (int64_t)(st.prefill_s * 1e9);
    int64_t dec_ns = (int64_t)(st.decode_s * 1e9);
    const char *raw_done_reason = st.finish_reason[0] ? st.finish_reason : "stop";
    const char *done_reason = tripi_gen_compat_finish_reason_str
                            ? tripi_gen_compat_finish_reason_str(raw_done_reason, false)
                            : raw_done_reason;

    TriPiJsonBuf jb;
    tripi_jb_init(&jb, text_len + 512u);

    bool do_parse_tools = is_chat && (sout.tool_parser_mode != TRIPI_TOOL_PARSER_NONE) &&
                          (sout.parse_tools || sout.glimmer_mode || is_nh);
    if (do_parse_tools) {
        TriPiToolParseResult tpres;
        memset(&tpres, 0, sizeof(tpres));
        (void)tripi_tools_parse_output_mode(text, text_len, oreq.jtools, sout.req_seq,
                                            sout.max_tool_calls, sout.tool_parser_mode, &tpres);
        if (eff_forced_tool && eff_forced_tool[0]) {
            tripi_tools_keep_named_calls(&tpres, eff_forced_tool);
        }
        const char *content_s = tpres.content ? tpres.content : "";
        const char *think_s   = tpres.reasoning_content;
        tripi_ollama_format_done_object(&jb, true, false, eff_resp_model, ts,
                                        content_s, strlen(content_s),
                                        think_s, think_s ? strlen(think_s) : 0u,
                                        tpres.calls, tpres.n_calls,
                                        done_reason, total_ns, eff_load_ns,
                                        st.prompt_tokens, pf_ns,
                                        st.generated_tokens, dec_ns);
        tripi_tool_parse_result_free(&tpres);
    } else {
        const char *think_s = NULL, *ans_s = NULL;
        size_t think_len = 0, ans_len = 0;
        ollama_split_thinking(text, text_len, sout.starts_in_think, &think_s, &think_len, &ans_s, &ans_len);
        tripi_ollama_format_done_object(&jb, is_chat, false, eff_resp_model, ts,
                                        ans_s ? ans_s : "", ans_len,
                                        think_s, think_len,
                                        NULL, 0,
                                        done_reason, total_ns, eff_load_ns,
                                        st.prompt_tokens, pf_ns,
                                        st.generated_tokens, dec_ns);
    }

    char extra_hdr[600];
    extra_hdr[0] = '\0';
    if (sout.recall_sources[0]) {
        snprintf(extra_hdr, sizeof(extra_hdr), "X-TriPi-Recall-Sources: %s\r\n", sout.recall_sources);
    }
    (void)tripi_http_conn_send_json_ex(conn, 200, "OK", extra_hdr[0] ? extra_hdr : NULL, jb.buf, jb.len);
    tripi_jb_free(&jb);
    free(text);
    tripi_json_free(oreq.jresponse_format);
    tripi_json_free(oreq.jmsgs);
    tripi_json_free(j);
}

static void handle_ollama_generate(TriPiHttpConn *conn, const TriPiHttpReq *req, void *user) {
    handle_ollama_infer(conn, req, (TriPiOllamaContext *)user, false);
}

static void handle_ollama_chat(TriPiHttpConn *conn, const TriPiHttpReq *req, void *user) {
    handle_ollama_infer(conn, req, (TriPiOllamaContext *)user, true);
}

/* ============================================================================
 * /api/embed & /api/embeddings
 * ============================================================================ */

static void handle_ollama_embed_common(TriPiHttpConn *conn, const TriPiHttpReq *req,
                                       TriPiOllamaContext *ctx, bool legacy_single) {
    if (ctx->backend.handle_embed) {
        TriPiJsonBuf jb;
        tripi_jb_init(&jb, 512);
        int http_st = 500;
        (void)ctx->backend.handle_embed(ctx->backend_user, legacy_single,
                                        req->body, req->body_len, &http_st, &jb);
        if (jb.len > 0u) {
            (void)tripi_http_conn_send_json(conn, http_st, ollama_status_text(http_st), jb.buf, jb.len);
        } else {
            (void)tripi_http_conn_send_ollama_error(conn, http_st, ollama_status_text(http_st),
                                                    "embedding request failed");
        }
        tripi_jb_free(&jb);
        return;
    }

    double t0 = tripi_mono_sec();
    TriPiOllamaModelInfo mi;
    memset(&mi, 0, sizeof(mi));
    if (ctx->backend.get_model_info) ctx->backend.get_model_info(ctx->backend_user, &mi);

    TriPiJson *j = tripi_json_parse(req->body, req->body_len);
    if (!j || j->type != TRIPI_JSON_OBJECT) {
        tripi_json_free(j);
        (void)tripi_http_conn_send_ollama_error(conn, 400, "Bad Request", "invalid JSON request body");
        return;
    }

    const char *req_model = tripi_json_get_str(j, "model", NULL);
    if (req_model && req_model[0] && !tripi_ollama_model_matches(req_model, mi.model_name)) {
        char emsg[256];
        snprintf(emsg, sizeof(emsg), "model \"%s\" not found", req_model);
        tripi_json_free(j);
        (void)tripi_http_conn_send_ollama_error(conn, 404, "Not Found", emsg);
        return;
    }

    if (!mi.supports_embeddings || !ctx->backend.embed) {
        tripi_json_free(j);
        (void)tripi_http_conn_send_ollama_error(conn, 400, "Bad Request",
                                                "this model does not support embeddings");
        return;
    }

    const char **inputs = NULL;
    size_t n_inputs = 0;
    if (legacy_single) {
        const TriPiJson *jp = tripi_json_get(j, "prompt");
        if (!jp || jp->type != TRIPI_JSON_STRING) {
            tripi_json_free(j);
            (void)tripi_http_conn_send_ollama_error(conn, 400, "Bad Request", "missing 'prompt' string");
            return;
        }
        inputs = (const char **)malloc(sizeof(char *));
        if (!inputs) {
            tripi_json_free(j);
            (void)tripi_http_conn_send_ollama_error(conn, 500, "Internal Server Error", "out of memory");
            return;
        }
        inputs[0] = jp->v.str.s;
        n_inputs = 1;
    } else {
        const TriPiJson *jin = tripi_json_get(j, "input");
        if (jin && jin->type == TRIPI_JSON_STRING) {
            inputs = (const char **)malloc(sizeof(char *));
            if (!inputs) {
                tripi_json_free(j);
                (void)tripi_http_conn_send_ollama_error(conn, 500, "Internal Server Error", "out of memory");
                return;
            }
            inputs[0] = jin->v.str.s;
            n_inputs = 1;
        } else if (jin && jin->type == TRIPI_JSON_ARRAY && jin->v.arr.len > 0) {
            n_inputs = jin->v.arr.len;
            inputs = (const char **)malloc(n_inputs * sizeof(char *));
            if (!inputs) {
                tripi_json_free(j);
                (void)tripi_http_conn_send_ollama_error(conn, 500, "Internal Server Error", "out of memory");
                return;
            }
            for (size_t i = 0; i < n_inputs; i++) {
                const TriPiJson *it = jin->v.arr.items[i];
                if (!it || it->type != TRIPI_JSON_STRING) {
                    free(inputs);
                    tripi_json_free(j);
                    (void)tripi_http_conn_send_ollama_error(conn, 400, "Bad Request",
                                                            "'input' array elements must be strings");
                    return;
                }
                inputs[i] = it->v.str.s;
            }
        } else {
            tripi_json_free(j);
            (void)tripi_http_conn_send_ollama_error(conn, 400, "Bad Request",
                                                    "missing 'input' string or array of strings");
            return;
        }
    }

    float *vecs = NULL;
    int dim = 0;
    int prompt_toks = 0;
    char emsg[256] = {0};
    int rc = ctx->backend.embed(ctx->backend_user, inputs, n_inputs,
                                &vecs, &dim, &prompt_toks, emsg, sizeof(emsg));
    free(inputs);

    if (rc != 0 || !vecs || dim <= 0) {
        free(vecs);
        tripi_json_free(j);
        (void)tripi_http_conn_send_ollama_error(conn, 500, "Internal Server Error",
                                                emsg[0] ? emsg : "embedding generation failed");
        return;
    }

    int64_t total_ns = (int64_t)((tripi_mono_sec() - t0) * 1e9);
    if (total_ns < 0) total_ns = 0;
    const char *resp_model = (req_model && req_model[0]) ? req_model : mi.model_name;

    TriPiJsonBuf jb;
    tripi_jb_init(&jb, n_inputs * (size_t)dim * 12u + 256u);
    if (legacy_single) {
        tripi_jb_puts(&jb, "{\"embedding\":[");
        for (int d = 0; d < dim; d++) {
            if (d > 0) tripi_jb_putc(&jb, ',');
            tripi_jb_printf(&jb, "%.6g", (double)vecs[d]);
        }
        tripi_jb_puts(&jb, "]}");
    } else {
        tripi_jb_puts(&jb, "{\"model\":");
        tripi_jb_cstr(&jb, resp_model);
        tripi_jb_puts(&jb, ",\"embeddings\":[");
        for (size_t i = 0; i < n_inputs; i++) {
            if (i > 0) tripi_jb_putc(&jb, ',');
            tripi_jb_putc(&jb, '[');
            for (int d = 0; d < dim; d++) {
                if (d > 0) tripi_jb_putc(&jb, ',');
                tripi_jb_printf(&jb, "%.6g", (double)vecs[i * (size_t)dim + (size_t)d]);
            }
            tripi_jb_putc(&jb, ']');
        }
        tripi_jb_printf(&jb, "],\"total_duration\":%lld,\"load_duration\":%lld,\"prompt_eval_count\":%d}",
                        (long long)total_ns, (long long)mi.load_duration_ns, prompt_toks);
    }

    (void)tripi_http_conn_send_json(conn, 200, "OK", jb.buf, jb.len);
    tripi_jb_free(&jb);
    free(vecs);
    tripi_json_free(j);
}

static void handle_ollama_embed(TriPiHttpConn *conn, const TriPiHttpReq *req, void *user) {
    handle_ollama_embed_common(conn, req, (TriPiOllamaContext *)user, false);
}

static void handle_ollama_embeddings(TriPiHttpConn *conn, const TriPiHttpReq *req, void *user) {
    handle_ollama_embed_common(conn, req, (TriPiOllamaContext *)user, true);
}

int tripi_ollama_register_routes(TriPiHttpRouter *router, TriPiOllamaContext *ctx) {
    if (!router || !ctx) return -1;
    if (tripi_http_router_add_conn(router, "GET",  "/api/version",    false, TRIPI_HTTP_ROUTE_NONE, handle_ollama_version,    ctx) != 0) return -1;
    if (tripi_http_router_add_conn(router, "GET",  "/api/tags",       false, TRIPI_HTTP_ROUTE_NONE, handle_ollama_tags,       ctx) != 0) return -1;
    if (tripi_http_router_add_conn(router, "GET",  "/api/ps",         false, TRIPI_HTTP_ROUTE_NONE, handle_ollama_ps,         ctx) != 0) return -1;
    if (tripi_http_router_add_conn(router, "POST", "/api/show",       false, TRIPI_HTTP_ROUTE_NONE, handle_ollama_show,       ctx) != 0) return -1;
    if (tripi_http_router_add_conn(router, "POST", "/api/generate",   false, TRIPI_HTTP_ROUTE_NONE, handle_ollama_generate,   ctx) != 0) return -1;
    if (tripi_http_router_add_conn(router, "POST", "/api/chat",       false, TRIPI_HTTP_ROUTE_NONE, handle_ollama_chat,       ctx) != 0) return -1;
    if (tripi_http_router_add_conn(router, "POST", "/api/embed",      false, TRIPI_HTTP_ROUTE_NONE, handle_ollama_embed,      ctx) != 0) return -1;
    if (tripi_http_router_add_conn(router, "POST", "/api/embeddings", false, TRIPI_HTTP_ROUTE_NONE, handle_ollama_embeddings, ctx) != 0) return -1;
    return 0;
}
