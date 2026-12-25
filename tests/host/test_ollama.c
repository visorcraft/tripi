/*
 * test_ollama.c - Host-native unit & socketpair integration tests for
 *                 csrc/tripi_server_http.c (R6 transport) and csrc/tripi_ollama.c
 *                 (Ollama-compatible HTTP API + OpenAI coexistence).
 *
 * Runs under ASan + UBSan + LSan via `make test-ollama-unit`.
 */
#define _GNU_SOURCE

#include <assert.h>
#include <errno.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

#include "tripi_json.h"
#include "tripi_ollama.h"
#include "tripi_server_http.h"
#include "tripi_tools.h"
#include "tripi_version.h"

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); \
        exit(1); \
    } \
} while (0)

/* ============================================================================
 * Synthetic In-Memory Ollama Backend for End-to-End Socketpair Tests
 * ============================================================================ */

typedef struct {
    const char *pieces[32];
    int         n_pieces;
    int         cursor;
    bool        done;
    bool        cancelled;
    bool        fail_wait;
    char       *full_text;
    TriPiGenStats stats;
} MockStream;

typedef struct {
    TriPiOllamaModelInfo info;
    const char          *next_pieces[32];
    int                  n_next_pieces;
    const char          *next_full_text;
    bool                 next_parse_tools;
    bool                 next_starts_in_think;
    bool                 next_fail_wait;
    const char          *next_recall_sources;
    /* Captured from last submit for assertions */
    bool                 last_is_chat;
    bool                 last_raw;
    bool                 last_has_images;
    bool                 last_has_response_format;
    bool                 last_use_recall_explicit;
    bool                 last_use_recall;
    TriPiGenParams       last_gp;
    int                  last_n_stops;
    int                  submit_count;
    int                  openai_models_hits;
    int                  openai_chat_hits;
} MockBackend;

static void mock_get_info(void *user, TriPiOllamaModelInfo *out) {
    MockBackend *mb = (MockBackend *)user;
    *out = mb->info;
}

static int mock_submit(void *user, const TriPiOllamaGenReq *req, TriPiOllamaSubmitOut *out,
                       int *err_status, char *err_msg, size_t err_cap) {
    (void)err_status; (void)err_msg; (void)err_cap;
    MockBackend *mb = (MockBackend *)user;
    mb->submit_count++;
    mb->last_is_chat             = req->is_chat;
    mb->last_raw                 = req->raw;
    mb->last_has_images          = req->has_images;
    mb->last_has_response_format = (req->jresponse_format != NULL);
    mb->last_use_recall_explicit = req->use_recall_explicit;
    mb->last_use_recall          = req->use_recall;
    mb->last_gp                  = req->gp;
    mb->last_n_stops             = req->n_custom_stops;

    MockStream *ms = (MockStream *)calloc(1, sizeof(MockStream));
    CHECK(ms != NULL, "oom MockStream");
    ms->n_pieces = mb->n_next_pieces;
    for (int i = 0; i < ms->n_pieces; i++) ms->pieces[i] = mb->next_pieces[i];
    ms->full_text = strdup(mb->next_full_text ? mb->next_full_text : "");
    ms->fail_wait = mb->next_fail_wait;
    ms->stats.prompt_tokens    = 17;
    ms->stats.generated_tokens = 9;
    ms->stats.prefill_s        = 0.012;
    ms->stats.decode_s         = 0.045;
    snprintf(ms->stats.finish_reason, sizeof(ms->stats.finish_reason), "stop");

    out->handle          = ms;
    out->parse_tools     = mb->next_parse_tools;
    out->glimmer_mode    = false;
    out->starts_in_think = mb->next_starts_in_think;
    out->req_seq         = (uint64_t)mb->submit_count;
    if (mb->next_recall_sources && mb->next_recall_sources[0]) {
        snprintf(out->recall_sources, sizeof(out->recall_sources), "%s", mb->next_recall_sources);
    }
    return 0;
}

static int mock_wake_fd(void *user, void *handle) {
    (void)user; (void)handle;
    return -1;
}

static int mock_drain_chunks(void *user, void *handle, TriPiSseChunkCb cb, void *cb_user) {
    (void)user;
    MockStream *ms = (MockStream *)handle;
    if (ms->cursor < ms->n_pieces) {
        const char *p = ms->pieces[ms->cursor++];
        cb(ms->cursor, p, strlen(p), cb_user);
        return 1;
    }
    ms->done = true;
    return -1;
}

static bool mock_is_done(void *user, void *handle) {
    (void)user;
    MockStream *ms = (MockStream *)handle;
    return ms->done;
}

static bool mock_was_cancelled(void *user, void *handle) {
    (void)user;
    MockStream *ms = (MockStream *)handle;
    return ms->cancelled;
}

static void mock_cancel(void *user, void *handle, const char *reason) {
    (void)user; (void)reason;
    MockStream *ms = (MockStream *)handle;
    ms->cancelled = true;
    ms->done = true;
}

static int mock_wait_done(void *user, void *handle, char **out_text, size_t *out_text_len,
                          TriPiGenStats *out_stats) {
    (void)user;
    MockStream *ms = (MockStream *)handle;
    if (out_stats) *out_stats = ms->stats;
    if (ms->fail_wait) return -1;
    if (out_text) {
        *out_text = strdup(ms->full_text ? ms->full_text : "");
        if (out_text_len) *out_text_len = strlen(*out_text);
    }
    return 0;
}

static void mock_release(void *user, void *handle) {
    (void)user;
    MockStream *ms = (MockStream *)handle;
    if (!ms) return;
    free(ms->full_text);
    free(ms);
}

static int mock_embed(void *user, const char *const *inputs, size_t n_inputs,
                      float **out_vecs, int *out_dim, int *out_prompt_tokens,
                      char *err_msg, size_t err_cap) {
    (void)user; (void)err_msg; (void)err_cap;
    int dim = 4;
    float *v = (float *)calloc(n_inputs * (size_t)dim, sizeof(float));
    CHECK(v != NULL, "oom embed");
    for (size_t i = 0; i < n_inputs; i++) {
        float base = (float)(strlen(inputs[i]) % 10 + 1) * 0.1f;
        v[i * 4 + 0] = base;
        v[i * 4 + 1] = base * 2.0f;
        v[i * 4 + 2] = 0.5f;
        v[i * 4 + 3] = 1.0f;
    }
    *out_vecs = v;
    *out_dim = dim;
    *out_prompt_tokens = (int)(n_inputs * 3);
    return 0;
}

/* Mock OpenAI handlers on the same router to test coexistence */
static void mock_openai_health(int fd, const TriPiHttpReq *req, void *ctx) {
    (void)req;
    TriPiHttpRouter *r = (TriPiHttpRouter *)ctx;
    const char *body = "{\"status\":\"ok\"}";
    tripi_http_send_json(&r->tp, fd, 200, "OK", body, strlen(body));
}

static void mock_openai_models(int fd, const TriPiHttpReq *req, void *ctx) {
    (void)req;
    MockBackend *mb = (MockBackend *)ctx;
    mb->openai_models_hits++;
    TriPiHttpTransport tp = { NULL, -1, 0, NULL };
    const char *body = "{\"object\":\"list\",\"data\":[{\"id\":\"qwen3.5-35b\"}]}";
    tripi_http_send_json(&tp, fd, 200, "OK", body, strlen(body));
}

static void mock_openai_chat(int fd, const TriPiHttpReq *req, void *ctx) {
    (void)req;
    MockBackend *mb = (MockBackend *)ctx;
    mb->openai_chat_hits++;
    TriPiHttpTransport tp = { NULL, -1, 0, NULL };
    const char *body = "{\"id\":\"chatcmpl-1\",\"object\":\"chat.completion\",\"choices\":[{\"message\":{\"role\":\"assistant\",\"content\":\"hello from openai\"}}]}";
    tripi_http_send_json(&tp, fd, 200, "OK", body, strlen(body));
}

/* ============================================================================
 * Socketpair HTTP Exchange Helper
 * ============================================================================ */

typedef struct {
    const TriPiHttpRouter *router;
    int                    server_fd;
} DispatchArg;

static void *dispatch_thread_fn(void *arg) {
    DispatchArg *da = (DispatchArg *)arg;
    (void)tripi_http_dispatch_fd(da->router, da->server_fd);
    close(da->server_fd);
    return NULL;
}

typedef struct {
    int   status;
    char *headers;
    char *body;
    size_t body_len;
} HttpResp;

static void http_resp_free(HttpResp *r) {
    free(r->headers);
    free(r->body);
    memset(r, 0, sizeof(*r));
}

static void do_http(const TriPiHttpRouter *router, const char *method, const char *path,
                    const char *auth_hdr, const char *body, HttpResp *out) {
    memset(out, 0, sizeof(*out));
    int fds[2];
    CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, fds) == 0, "socketpair failed");

    DispatchArg da = { router, fds[1] };
    pthread_t th;
    CHECK(pthread_create(&th, NULL, dispatch_thread_fn, &da) == 0, "pthread_create failed");

    size_t blen = body ? strlen(body) : 0;
    TriPiJsonBuf req;
    tripi_jb_init(&req, blen + 256);
    tripi_jb_printf(&req, "%s %s HTTP/1.1\r\nHost: localhost\r\n", method, path);
    if (auth_hdr && auth_hdr[0]) {
        tripi_jb_printf(&req, "Authorization: %s\r\n", auth_hdr);
    }
    if (body) {
        tripi_jb_printf(&req, "Content-Type: application/json\r\nContent-Length: %zu\r\n", blen);
    }
    tripi_jb_puts(&req, "\r\n");
    if (body && blen > 0) tripi_jb_raw(&req, body, blen);

    size_t sent = 0;
    while (sent < req.len) {
        ssize_t n = send(fds[0], req.buf + sent, req.len - sent, MSG_NOSIGNAL);
        CHECK(n > 0, "send request failed");
        sent += (size_t)n;
    }
    tripi_jb_free(&req);

    /* Read full response until server closes */
    size_t cap = 4096, len = 0;
    char *buf = (char *)malloc(cap);
    CHECK(buf != NULL, "oom resp buf");
    for (;;) {
        if (len + 1024 >= cap) {
            cap *= 2;
            buf = (char *)realloc(buf, cap);
            CHECK(buf != NULL, "oom realloc resp");
        }
        ssize_t n = recv(fds[0], buf + len, cap - len - 1, 0);
        if (n <= 0) break;
        len += (size_t)n;
    }
    buf[len] = '\0';
    close(fds[0]);
    pthread_join(th, NULL);

    char *sep = strstr(buf, "\r\n\r\n");
    CHECK(sep != NULL, "HTTP response missing header separator");
    size_t hlen = (size_t)(sep - buf);
    out->headers = (char *)malloc(hlen + 1);
    memcpy(out->headers, buf, hlen);
    out->headers[hlen] = '\0';

    sscanf(out->headers, "HTTP/1.1 %d", &out->status);

    const char *bstart = sep + 4;
    out->body_len = len - (hlen + 4);
    out->body = (char *)malloc(out->body_len + 1);
    memcpy(out->body, bstart, out->body_len);
    out->body[out->body_len] = '\0';
    free(buf);
}

/* ============================================================================
 * Test Groups
 * ============================================================================ */

static void test_pure_helpers(void) {
    /* 1. Model name matching */
    CHECK(tripi_ollama_model_matches("qwen3.5-35b", "qwen3.5-35b"), "exact match");
    CHECK(tripi_ollama_model_matches("qwen3.5-35b:latest", "qwen3.5-35b"), "req :latest match");
    CHECK(tripi_ollama_model_matches("qwen3.5-35b", "qwen3.5-35b:latest"), "served :latest match");
    CHECK(tripi_ollama_model_matches("", "qwen3.5-35b"), "empty req defaults to served");
    CHECK(!tripi_ollama_model_matches("other-model", "qwen3.5-35b"), "mismatch rejected");
    CHECK(!tripi_ollama_model_matches("qwen3.5-35b:q4", "qwen3.5-35b"), "different tag rejected");

    /* 2. keep_alive parsing */
    int64_t ka = 0;
    TriPiJson *j;
    j = tripi_json_parse("300", 3);
    CHECK(tripi_ollama_parse_keep_alive(j, &ka) == 0 && ka == 300, "keep_alive 300");
    tripi_json_free(j);

    j = tripi_json_parse("-1", 2);
    CHECK(tripi_ollama_parse_keep_alive(j, &ka) == 0 && ka == -1, "keep_alive -1");
    tripi_json_free(j);

    j = tripi_json_parse("\"5m\"", 4);
    CHECK(tripi_ollama_parse_keep_alive(j, &ka) == 0 && ka == 300, "keep_alive 5m");
    tripi_json_free(j);

    j = tripi_json_parse("\"1h30m15s\"", 10);
    CHECK(tripi_ollama_parse_keep_alive(j, &ka) == 0 && ka == 5415, "keep_alive 1h30m15s");
    tripi_json_free(j);

    j = tripi_json_parse("\"0s\"", 4);
    CHECK(tripi_ollama_parse_keep_alive(j, &ka) == 0 && ka == 0, "keep_alive 0s");
    tripi_json_free(j);

    j = tripi_json_parse("\"-1m\"", 5);
    CHECK(tripi_ollama_parse_keep_alive(j, &ka) == 0 && ka == -1, "keep_alive -1m");
    tripi_json_free(j);

    j = tripi_json_parse("\"bad\"", 5);
    CHECK(tripi_ollama_parse_keep_alive(j, &ka) != 0, "invalid keep_alive rejected");
    tripi_json_free(j);

    /* 3. Timestamp formatting */
    char ts[36];
    tripi_ollama_format_timestamp(0, 123456789L, ts);
    CHECK(strcmp(ts, "1970-01-01T00:00:00.123456Z") == 0, "epoch timestamp format");

    /* 4. Options mapping */
    TriPiGenParams gp;
    memset(&gp, 0, sizeof(gp));
    gp.max_new = 512;
    gp.temperature = 0.7f;
    gp.top_k = 40;
    gp.top_p = 0.95f;
    gp.repeat_penalty = 1.0f;
    const char *stops[16];
    int n_stops = 0;
    char err[128] = {0};
    const char *opts_s = "{\"temperature\":0.2,\"top_k\":20,\"top_p\":0.8,\"repeat_penalty\":1.15,\"seed\":42,\"num_predict\":128,\"stop\":[\"END\",\"STOP\"]}";
    j = tripi_json_parse(opts_s, strlen(opts_s));
    CHECK(tripi_ollama_apply_options(j, 4096, &gp, stops, &n_stops, err, sizeof(err)) == 0, "apply_options ok");
    CHECK(gp.max_new == 128 && gp.top_k == 20 && gp.seed == 42, "options fields applied");
    CHECK(gp.temperature > 0.19f && gp.temperature < 0.21f, "temperature applied");
    CHECK(n_stops == 2 && strcmp(stops[0], "END") == 0 && strcmp(stops[1], "STOP") == 0, "stops applied");
    tripi_json_free(j);

    /* num_predict = -1 -> model_tmax */
    j = tripi_json_parse("{\"num_predict\":-1}", 18);
    CHECK(tripi_ollama_apply_options(j, 8192, &gp, stops, &n_stops, err, sizeof(err)) == 0 && gp.max_new == 8192,
          "num_predict -1 maps to tmax");
    tripi_json_free(j);

    /* 5. format translation */
    j = tripi_json_parse("\"json\"", 6);
    TriPiJson *rf = tripi_ollama_translate_format(j, err, sizeof(err));
    CHECK(rf != NULL && strcmp(tripi_json_get_str(rf, "type", ""), "json_object") == 0, "format json -> json_object");
    tripi_json_free(rf);
    tripi_json_free(j);

    const char *schema_s = "{\"type\":\"object\",\"properties\":{\"name\":{\"type\":\"string\"}}}";
    j = tripi_json_parse(schema_s, strlen(schema_s));
    rf = tripi_ollama_translate_format(j, err, sizeof(err));
    CHECK(rf != NULL && strcmp(tripi_json_get_str(rf, "type", ""), "json_schema") == 0, "format object -> json_schema");
    const TriPiJson *js = tripi_json_get(rf, "json_schema");
    CHECK(js != NULL && tripi_json_get(js, "schema") != NULL, "json_schema.schema present");
    tripi_json_free(rf);
    tripi_json_free(j);

    j = tripi_json_parse("\"xml\"", 5);
    rf = tripi_ollama_translate_format(j, err, sizeof(err));
    CHECK(rf == NULL && err[0] != '\0', "invalid format string rejected");
    tripi_json_free(j);

    printf("ok (1) pure helpers: model match, keep_alive, timestamp, options, format\n");
}

static void test_vision_and_tool_translation(void) {
    char err[256] = {0};
    bool has_imgs = false;

    /* 1. Chat message with vision images + assistant tool_calls (object args) + tool response */
    const char *msgs_s =
        "["
        "  {\"role\":\"user\",\"content\":\"What is in this image?\",\"images\":[\"iVBORw0KGgo=\",\"data:image/jpeg;base64,/9j/4AAQ\"]},"
        "  {\"role\":\"assistant\",\"content\":\"\",\"tool_calls\":[{\"function\":{\"name\":\"lookup\",\"arguments\":{\"id\":7,\"q\":\"cat\"}}}]},"
        "  {\"role\":\"tool\",\"tool_name\":\"lookup\",\"content\":\"{\\\"ok\\\":true}\"}"
        "]";
    TriPiJson *jmsgs = tripi_json_parse(msgs_s, strlen(msgs_s));
    CHECK(jmsgs != NULL, "parse test msgs");
    TriPiJson *norm = tripi_ollama_normalize_messages(jmsgs, &has_imgs, err, sizeof(err));
    CHECK(norm != NULL && has_imgs, "normalize_messages ok with images");
    CHECK(tripi_json_len(norm) == 3, "3 normalized messages");

    /* Check message 0: content array [image_url(data:image/octet-stream...), image_url(data:image/jpeg...), text] */
    const TriPiJson *m0 = tripi_json_at(norm, 0);
    const TriPiJson *c0 = tripi_json_get(m0, "content");
    CHECK(c0 && c0->type == TRIPI_JSON_ARRAY && c0->v.arr.len == 3, "3 content parts for 2 images + text");
    const TriPiJson *p0 = tripi_json_at(c0, 0);
    const char *u0 = tripi_json_get_str(tripi_json_get(p0, "image_url"), "url", "");
    CHECK(strncmp(u0, "data:image/octet-stream;base64,iVBORw0KGgo=", 43) == 0, "raw b64 wrapped as data URI");
    const TriPiJson *p1 = tripi_json_at(c0, 1);
    const char *u1 = tripi_json_get_str(tripi_json_get(p1, "image_url"), "url", "");
    CHECK(strcmp(u1, "data:image/jpeg;base64,/9j/4AAQ") == 0, "existing data URI preserved");

    /* Check message 1: assistant tool_calls arguments stringified */
    const TriPiJson *m1 = tripi_json_at(norm, 1);
    const TriPiJson *tcs = tripi_json_get(m1, "tool_calls");
    CHECK(tcs && tcs->type == TRIPI_JSON_ARRAY && tcs->v.arr.len == 1, "1 tool call");
    const TriPiJson *tc0 = tripi_json_at(tcs, 0);
    const TriPiJson *fn0 = tripi_json_get(tc0, "function");
    const TriPiJson *args0 = tripi_json_get(fn0, "arguments");
    CHECK(args0 && args0->type == TRIPI_JSON_STRING, "tool_call arguments stringified for OpenAI/tripi_tools");
    CHECK(strstr(args0->v.str.s, "\"q\":\"cat\"") != NULL, "stringified args contain q:cat");

    /* Check message 2: tool_name -> name */
    const TriPiJson *m2 = tripi_json_at(norm, 2);
    CHECK(strcmp(tripi_json_get_str(m2, "name", ""), "lookup") == 0, "tool_name mapped to name");
    tripi_json_free(norm);
    tripi_json_free(jmsgs);

    /* 2. Generate messages with system + prompt + images */
    TriPiJson *jimgs = tripi_json_parse("[\"AAAA\"]", 8);
    TriPiJson *gmsgs = tripi_ollama_build_generate_messages("Be concise.", "Describe", jimgs, &has_imgs, err, sizeof(err));
    CHECK(gmsgs != NULL && has_imgs && tripi_json_len(gmsgs) == 2, "generate system+user+images");
    CHECK(strcmp(tripi_json_get_str(tripi_json_at(gmsgs, 0), "role", ""), "system") == 0, "system role first");
    tripi_json_free(gmsgs);
    tripi_json_free(jimgs);

    /* 3. Outgoing Ollama tool_calls formatting (stringified JSON -> real JSON object) */
    TriPiParsedToolCall calls[2];
    calls[0].id = "call_1_0"; calls[0].name = "get_weather"; calls[0].arguments = "{\"city\":\"Tokyo\",\"unit\":\"c\"}";
    calls[1].id = "call_1_1"; calls[1].name = "broken";      calls[1].arguments = "not-json";
    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 256);
    tripi_ollama_format_tool_calls(&jb, calls, 2);
    TriPiJson *parsed_tcs = tripi_json_parse(jb.buf, jb.len);
    CHECK(parsed_tcs && parsed_tcs->type == TRIPI_JSON_ARRAY && parsed_tcs->v.arr.len == 2, "formatted 2 tool calls");
    const TriPiJson *ofn0 = tripi_json_get(tripi_json_at(parsed_tcs, 0), "function");
    const TriPiJson *oargs0 = tripi_json_get(ofn0, "arguments");
    CHECK(oargs0 && oargs0->type == TRIPI_JSON_OBJECT, "outgoing Ollama arguments is JSON object");
    CHECK(strcmp(tripi_json_get_str(oargs0, "city", ""), "Tokyo") == 0, "city=Tokyo");
    const TriPiJson *ofn1 = tripi_json_get(tripi_json_at(parsed_tcs, 1), "function");
    const TriPiJson *oargs1 = tripi_json_get(ofn1, "arguments");
    CHECK(oargs1 && oargs1->type == TRIPI_JSON_OBJECT, "fallback {} for invalid args");
    tripi_json_free(parsed_tcs);
    tripi_jb_free(&jb);

    printf("ok (2) vision payload and bidirectional tool_calls translation\n");
}

static void setup_router(MockBackend *mb, TriPiHttpRouter *router, TriPiOllamaContext *octx,
                         const char *api_key, bool supports_embed) {
    memset(mb, 0, sizeof(*mb));
    snprintf(mb->info.model_name, sizeof(mb->info.model_name), "qwen3.5-35b");
    snprintf(mb->info.arch, sizeof(mb->info.arch), "qwen35moe");
    snprintf(mb->info.active_template, sizeof(mb->info.active_template), "qwen35");
    snprintf(mb->info.digest, sizeof(mb->info.digest), "deadbeef12345678");
    mb->info.size_bytes          = 18000000000ULL;
    mb->info.size_vram           = 512000000ULL;
    mb->info.tmax                = 8192;
    mb->info.H                   = 2048;
    mb->info.nl                  = 40;
    mb->info.NH                  = 16;
    mb->info.NKV                 = 4;
    mb->info.vocab               = 151936;
    mb->info.load_duration_ns    = 123456789LL;
    mb->info.has_vision          = true;
    mb->info.has_tools           = true;
    mb->info.supports_embeddings = supports_embed;
    mb->info.default_gp.max_new  = 256;

    TriPiHttpTransport tp = { NULL, -1, 1024u * 1024u, api_key };
    tripi_http_router_init(router, &tp);
    tripi_http_router_add(router, "GET",  "/health",              false, mock_openai_health, router);
    tripi_http_router_add(router, "GET",  "/v1/models",           false, mock_openai_models, mb);
    tripi_http_router_add(router, "POST", "/v1/chat/completions", false, mock_openai_chat,   mb);

    TriPiOllamaBackend obe;
    memset(&obe, 0, sizeof(obe));
    obe.get_model_info = mock_get_info;
    obe.submit         = mock_submit;
    obe.wake_fd        = mock_wake_fd;
    obe.drain_chunks   = mock_drain_chunks;
    obe.is_done        = mock_is_done;
    obe.was_cancelled  = mock_was_cancelled;
    obe.cancel         = mock_cancel;
    obe.wait_done      = mock_wait_done;
    obe.release        = mock_release;
    obe.embed          = supports_embed ? mock_embed : NULL;

    tripi_ollama_ctx_init(octx, &router->tp, &obe, mb);
    CHECK(tripi_ollama_register_routes(router, octx) == 0, "register Ollama routes");
}

static void test_metadata_and_coexistence(void) {
    MockBackend mb;
    TriPiHttpRouter router;
    TriPiOllamaContext octx;
    setup_router(&mb, &router, &octx, "secret-key", false);

    HttpResp resp;

    /* 1. /health bypasses Bearer auth */
    do_http(&router, "GET", "/health", NULL, NULL, &resp);
    CHECK(resp.status == 200 && strstr(resp.body, "\"ok\"") != NULL, "/health 200 without auth");
    http_resp_free(&resp);

    /* 2. Unauthorized on /v1/models -> OpenAI error format; on /api/tags -> Ollama error format */
    do_http(&router, "GET", "/v1/models", NULL, NULL, &resp);
    CHECK(resp.status == 401 && strstr(resp.body, "\"invalid_api_key\"") != NULL, "401 OpenAI format");
    http_resp_free(&resp);

    do_http(&router, "GET", "/api/tags", NULL, NULL, &resp);
    CHECK(resp.status == 401, "401 on /api/tags");
    TriPiJson *jerr = tripi_json_parse(resp.body, resp.body_len);
    CHECK(jerr && tripi_json_get(jerr, "error") && tripi_json_get(jerr, "error")->type == TRIPI_JSON_STRING,
          "401 Ollama error is string");
    tripi_json_free(jerr);
    http_resp_free(&resp);

    /* 3. CORS OPTIONS (Phase 1 fail-closed: no wildcard ACAO, cross-origin denied when unconfigured) */
    do_http(&router, "OPTIONS", "/api/chat", NULL, NULL, &resp);
    CHECK(resp.status == 204 && strstr(resp.headers, "Access-Control-Allow-Origin:") == NULL,
          "CORS 204 without wildcard ACAO");
    http_resp_free(&resp);

    {
        int sv[2];
        CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0, "socketpair for CORS deny");
        DispatchArg da = { &router, sv[1] };
        pthread_t th;
        CHECK(pthread_create(&th, NULL, dispatch_thread_fn, &da) == 0, "spawn CORS deny thread");
        const char *opt_cross =
            "OPTIONS /api/chat HTTP/1.1\r\n"
            "Host: localhost\r\n"
            "Origin: https://untrusted.example\r\n"
            "Access-Control-Request-Method: POST\r\n\r\n";
        ssize_t nw = write(sv[0], opt_cross, strlen(opt_cross));
        CHECK(nw == (ssize_t)strlen(opt_cross), "write OPTIONS cross-origin");
        shutdown(sv[0], SHUT_WR);
        char raw[2048];
        size_t got = 0u;
        for (;;) {
            ssize_t nr = read(sv[0], raw + got, sizeof(raw) - 1u - got);
            if (nr <= 0) break;
            got += (size_t)nr;
        }
        raw[got] = '\0';
        close(sv[0]);
        pthread_join(th, NULL);
        CHECK(strstr(raw, "HTTP/1.1 403 Forbidden") != NULL, "unconfigured cross-origin OPTIONS -> 403");
        CHECK(strstr(raw, "Access-Control-Allow-Origin:") == NULL, "403 OPTIONS emits zero ACAO");
    }

    const char *auth = "Bearer secret-key";

    /* 4. OpenAI /v1/models + /v1/chat/completions coexist with Ollama /api/... */
    do_http(&router, "GET", "/v1/models", auth, NULL, &resp);
    CHECK(resp.status == 200 && mb.openai_models_hits == 1, "/v1/models routed");
    http_resp_free(&resp);

    do_http(&router, "POST", "/v1/chat/completions", auth, "{}", &resp);
    CHECK(resp.status == 200 && mb.openai_chat_hits == 1, "/v1/chat/completions routed");
    http_resp_free(&resp);

    /* 5. GET /api/version */
    do_http(&router, "GET", "/api/version", auth, NULL, &resp);
    CHECK(resp.status == 200, "/api/version 200");
    TriPiJson *j = tripi_json_parse(resp.body, resp.body_len);
    CHECK(j && strcmp(tripi_json_get_str(j, "version", ""), TRIPI_VERSION) == 0, "/api/version matches TRIPI_VERSION");
    tripi_json_free(j);
    http_resp_free(&resp);

    /* 6. GET /api/tags */
    do_http(&router, "GET", "/api/tags", auth, NULL, &resp);
    CHECK(resp.status == 200, "/api/tags 200");
    j = tripi_json_parse(resp.body, resp.body_len);
    const TriPiJson *models = tripi_json_get(j, "models");
    CHECK(models && tripi_json_len(models) == 1, "/api/tags has 1 model");
    CHECK(strcmp(tripi_json_get_str(tripi_json_at(models, 0), "name", ""), "qwen3.5-35b") == 0, "tag name");
    tripi_json_free(j);
    http_resp_free(&resp);

    /* 7. GET /api/ps */
    do_http(&router, "GET", "/api/ps", auth, NULL, &resp);
    CHECK(resp.status == 200, "/api/ps 200");
    j = tripi_json_parse(resp.body, resp.body_len);
    models = tripi_json_get(j, "models");
    CHECK(models && tripi_json_len(models) == 1, "/api/ps has 1 model");
    CHECK(tripi_json_get_str(tripi_json_at(models, 0), "expires_at", NULL) != NULL, "expires_at present");
    CHECK(tripi_json_get_i64(tripi_json_at(models, 0), "size_vram", 0) == 512000000LL, "size_vram matches");
    tripi_json_free(j);
    http_resp_free(&resp);

    /* 8. POST /api/show (matching model + :latest + unknown model 404) */
    do_http(&router, "POST", "/api/show", auth, "{\"model\":\"qwen3.5-35b:latest\"}", &resp);
    CHECK(resp.status == 200, "/api/show 200");
    j = tripi_json_parse(resp.body, resp.body_len);
    CHECK(j && tripi_json_get(j, "model_info") != NULL && tripi_json_get(j, "capabilities") != NULL,
          "/api/show has model_info & capabilities");
    CHECK(strstr(resp.body, "\"vision\"") != NULL && strstr(resp.body, "\"tools\"") != NULL,
          "/api/show capabilities include vision & tools");
    tripi_json_free(j);
    http_resp_free(&resp);

    do_http(&router, "POST", "/api/show", auth, "{\"model\":\"nonexistent\"}", &resp);
    CHECK(resp.status == 404 && strstr(resp.body, "not found") != NULL, "/api/show 404 on unknown model");
    http_resp_free(&resp);

    /* 9. 404 formatting: /v1/unknown -> OpenAI error, /api/unknown -> Ollama error */
    do_http(&router, "GET", "/v1/unknown", auth, NULL, &resp);
    CHECK(resp.status == 404 && strstr(resp.body, "\"not_found\"") != NULL, "404 OpenAI format");
    http_resp_free(&resp);

    do_http(&router, "GET", "/api/unknown", auth, NULL, &resp);
    CHECK(resp.status == 404 && strstr(resp.body, "{\"error\":\"endpoint not found\"}") != NULL, "404 Ollama format");
    http_resp_free(&resp);

    tripi_ollama_ctx_destroy(&octx);
    printf("ok (3) metadata (/api/version, /tags, /ps, /show), auth, CORS, OpenAI+Ollama coexistence\n");
}

static void test_generate_and_chat_endpoints(void) {
    MockBackend mb;
    TriPiHttpRouter router;
    TriPiOllamaContext octx;
    setup_router(&mb, &router, &octx, NULL, false);

    HttpResp resp;

    /* 1. /api/generate streaming NDJSON (default stream=true) */
    mb.next_pieces[0] = "Hello";
    mb.next_pieces[1] = " world";
    mb.next_pieces[2] = "!";
    mb.n_next_pieces  = 3;
    do_http(&router, "POST", "/api/generate", NULL,
            "{\"model\":\"qwen3.5-35b\",\"prompt\":\"Hi\",\"options\":{\"temperature\":0.3,\"num_predict\":32},\"format\":\"json\"}",
            &resp);
    CHECK(resp.status == 200, "/api/generate stream 200");
    CHECK(strstr(resp.headers, "application/x-ndjson") != NULL, "NDJSON content-type");
    CHECK(!mb.last_is_chat && !mb.last_raw && mb.last_has_response_format && mb.last_gp.max_new == 32,
          "generate options + format forwarded");

    /* Parse each NDJSON line */
    int lines = 0;
    char combined[128] = {0};
    bool saw_done = false;
    char *saveptr = NULL;
    for (char *ln = strtok_r(resp.body, "\n", &saveptr); ln; ln = strtok_r(NULL, "\n", &saveptr)) {
        TriPiJson *cj = tripi_json_parse(ln, strlen(ln));
        CHECK(cj != NULL && cj->type == TRIPI_JSON_OBJECT, "valid NDJSON line");
        const char *r = tripi_json_get_str(cj, "response", "");
        strncat(combined, r, sizeof(combined) - strlen(combined) - 1);
        if (tripi_json_get_bool(cj, "done", false)) {
            saw_done = true;
            CHECK(tripi_json_get_i64(cj, "prompt_eval_count", 0) == 17, "prompt_eval_count=17");
            CHECK(tripi_json_get_i64(cj, "eval_count", 0) == 9, "eval_count=9");
            CHECK(strcmp(tripi_json_get_str(cj, "done_reason", ""), "stop") == 0, "done_reason=stop");
        }
        tripi_json_free(cj);
        lines++;
    }
    CHECK(lines == 4 && saw_done && strcmp(combined, "Hello world!") == 0, "3 token chunks + 1 done chunk");
    http_resp_free(&resp);

    /* 2. /api/generate non-streaming with <think>...</think> + vision image */
    mb.next_full_text = "<think>reasoning step</think>\nA red apple.";
    do_http(&router, "POST", "/api/generate", NULL,
            "{\"model\":\"qwen3.5-35b\",\"prompt\":\"Describe\",\"images\":[\"iVBORw0KGgo=\"],\"stream\":false}",
            &resp);
    CHECK(resp.status == 200 && mb.last_has_images, "/api/generate non-stream vision 200");
    TriPiJson *j = tripi_json_parse(resp.body, resp.body_len);
    CHECK(j && strcmp(tripi_json_get_str(j, "response", ""), "A red apple.") == 0, "response extracted");
    CHECK(strcmp(tripi_json_get_str(j, "thinking", ""), "reasoning step") == 0, "thinking extracted");
    CHECK(tripi_json_get_bool(j, "done", false), "done=true");
    tripi_json_free(j);
    http_resp_free(&resp);

    /* 3. /api/generate keep_alive load/unload ping (no inference submitted) */
    int prev_submits = mb.submit_count;
    do_http(&router, "POST", "/api/generate", NULL,
            "{\"model\":\"qwen3.5-35b\",\"prompt\":\"\",\"keep_alive\":-1}",
            &resp);
    CHECK(resp.status == 200 && mb.submit_count == prev_submits, "keep_alive ping skips inference");
    j = tripi_json_parse(resp.body, resp.body_len);
    CHECK(j && strcmp(tripi_json_get_str(j, "done_reason", ""), "load") == 0, "done_reason=load");
    tripi_json_free(j);
    http_resp_free(&resp);

    /* Verify /api/ps reflects keep_alive=-1 */
    do_http(&router, "GET", "/api/ps", NULL, NULL, &resp);
    CHECK(resp.status == 200 && strstr(resp.body, "2999-12-31") != NULL, "/api/ps reflects keep_alive=-1");
    http_resp_free(&resp);

    /* 4. /api/chat streaming NDJSON with thinking + Qwen3.5 XML tool call */
    mb.next_parse_tools     = true;
    mb.next_starts_in_think = true;
    mb.next_pieces[0] = "Let me check.</think>\n";
    mb.next_pieces[1] = "<tool_call>\n<function=get_weather>\n";
    mb.next_pieces[2] = "<parameter=city>Tokyo</parameter>\n";
    mb.next_pieces[3] = "</function>\n</tool_call>";
    mb.n_next_pieces  = 4;
    const char *chat_req =
        "{\"model\":\"qwen3.5-35b\","
        "\"messages\":[{\"role\":\"user\",\"content\":\"Weather in Tokyo?\"}],"
        "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"parameters\":{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"}}}}}],"
        "\"think\":true}";
    do_http(&router, "POST", "/api/chat", NULL, chat_req, &resp);
    CHECK(resp.status == 200 && strstr(resp.headers, "application/x-ndjson") != NULL, "/api/chat stream 200 NDJSON");

    bool saw_thinking = false, saw_tool = false, saw_chat_done = false;
    saveptr = NULL;
    for (char *ln = strtok_r(resp.body, "\n", &saveptr); ln; ln = strtok_r(NULL, "\n", &saveptr)) {
        TriPiJson *cj = tripi_json_parse(ln, strlen(ln));
        CHECK(cj != NULL, "valid chat NDJSON line");
        const TriPiJson *msg = tripi_json_get(cj, "message");
        CHECK(msg != NULL && strcmp(tripi_json_get_str(msg, "role", ""), "assistant") == 0, "role=assistant");
        if (tripi_json_get_str(msg, "thinking", NULL)) saw_thinking = true;
        const TriPiJson *tcs = tripi_json_get(msg, "tool_calls");
        if (tcs && tcs->type == TRIPI_JSON_ARRAY && tcs->v.arr.len == 1) {
            const TriPiJson *fn = tripi_json_get(tripi_json_at(tcs, 0), "function");
            const TriPiJson *args = tripi_json_get(fn, "arguments");
            CHECK(strcmp(tripi_json_get_str(fn, "name", ""), "get_weather") == 0, "streamed tool name");
            CHECK(args && args->type == TRIPI_JSON_OBJECT &&
                  strcmp(tripi_json_get_str(args, "city", ""), "Tokyo") == 0,
                  "streamed tool arguments is JSON object {city:Tokyo}");
            saw_tool = true;
        }
        if (tripi_json_get_bool(cj, "done", false)) saw_chat_done = true;
        tripi_json_free(cj);
    }
    CHECK(saw_thinking && saw_tool && saw_chat_done, "chat NDJSON emitted thinking + tool_calls + done");
    http_resp_free(&resp);

    /* 5. /api/chat non-streaming with tool call */
    mb.next_full_text = "<think>need weather</think><tool_call><function=get_weather><parameter=city>Paris</parameter></function></tool_call>";
    const char *chat_ns_req =
        "{\"model\":\"qwen3.5-35b\",\"stream\":false,"
        "\"messages\":[{\"role\":\"user\",\"content\":\"Weather in Paris?\"}],"
        "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"parameters\":{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"}}}}}]}";
    do_http(&router, "POST", "/api/chat", NULL, chat_ns_req, &resp);
    CHECK(resp.status == 200, "/api/chat non-stream 200");
    j = tripi_json_parse(resp.body, resp.body_len);
    const TriPiJson *msg = tripi_json_get(j, "message");
    CHECK(msg && strcmp(tripi_json_get_str(msg, "thinking", ""), "need weather") == 0, "non-stream thinking");
    const TriPiJson *tcs = tripi_json_get(msg, "tool_calls");
    CHECK(tcs && tripi_json_len(tcs) == 1, "non-stream 1 tool call");
    const TriPiJson *fn = tripi_json_get(tripi_json_at(tcs, 0), "function");
    CHECK(strcmp(tripi_json_get_str(fn, "name", ""), "get_weather") == 0, "non-stream tool name");
    CHECK(strcmp(tripi_json_get_str(tripi_json_get(fn, "arguments"), "city", ""), "Paris") == 0, "non-stream city=Paris");
    tripi_json_free(j);
    http_resp_free(&resp);

    /* 6. /api/generate streaming NDJSON scheduler failure -> emits {"error":"..."} instead of done:true */
    mb.next_parse_tools     = false;
    mb.next_starts_in_think = false;
    mb.next_pieces[0]       = "partial";
    mb.n_next_pieces        = 1;
    mb.next_fail_wait       = true;
    do_http(&router, "POST", "/api/generate", NULL,
            "{\"model\":\"qwen3.5-35b\",\"prompt\":\"trigger error\"}", &resp);
    CHECK(resp.status == 200 && strstr(resp.headers, "application/x-ndjson") != NULL, "NDJSON headers sent");
    bool saw_err_frame = false, saw_bad_done = false;
    saveptr = NULL;
    for (char *ln = strtok_r(resp.body, "\n", &saveptr); ln; ln = strtok_r(NULL, "\n", &saveptr)) {
        TriPiJson *cj = tripi_json_parse(ln, strlen(ln));
        CHECK(cj != NULL, "valid NDJSON line on error");
        if (tripi_json_get_str(cj, "error", NULL)) saw_err_frame = true;
        if (tripi_json_get_bool(cj, "done", false)) saw_bad_done = true;
        tripi_json_free(cj);
    }
    CHECK(saw_err_frame && !saw_bad_done, "scheduler error emits Ollama error NDJSON frame, not done:true");
    mb.next_fail_wait = false;
    http_resp_free(&resp);

    /* 7. /api/chat use_recall parsing & X-TriPi-Recall-Sources header (non-streaming + streaming) */
    mb.next_recall_sources = "csrc/tripi_recall_plan.c:L170-L205";
    mb.next_full_text = "tripi_utf8_snap_boundary";
    mb.next_pieces[0] = "tripi_utf8_snap_boundary";
    mb.n_next_pieces  = 1;
    do_http(&router, "POST", "/api/chat", NULL,
            "{\"model\":\"qwen3.5-35b\",\"stream\":false,\"use_recall\":true,\"messages\":[{\"role\":\"user\",\"content\":\"utf8\"}]}",
            &resp);
    CHECK(resp.status == 200 && mb.last_use_recall_explicit && mb.last_use_recall,
          "/api/chat non-stream use_recall=true parsed");
    CHECK(strstr(resp.headers, "X-TriPi-Recall-Sources: csrc/tripi_recall_plan.c:L170-L205") != NULL &&
          strstr(resp.headers, "Access-Control-Expose-Headers: X-TriPi-Recall-Sources") != NULL,
          "/api/chat non-stream X-TriPi-Recall-Sources header");
    http_resp_free(&resp);

    do_http(&router, "POST", "/api/chat", NULL,
            "{\"model\":\"qwen3.5-35b\",\"stream\":true,\"use_recall\":false,\"messages\":[{\"role\":\"user\",\"content\":\"utf8\"}]}",
            &resp);
    CHECK(resp.status == 200 && mb.last_use_recall_explicit && !mb.last_use_recall,
          "/api/chat stream use_recall=false parsed");
    CHECK(strstr(resp.headers, "X-TriPi-Recall-Sources: csrc/tripi_recall_plan.c:L170-L205") != NULL,
          "/api/chat stream X-TriPi-Recall-Sources header");
    http_resp_free(&resp);
    mb.next_recall_sources = NULL;

    tripi_ollama_ctx_destroy(&octx);
    printf("ok (4) /api/generate & /api/chat (NDJSON streaming, non-streaming, tools, vision, keep_alive, error frame)\n");
}

static void test_embed_endpoints(void) {
    /* 1. Unsupported embeddings -> clean Ollama error */
    {
        MockBackend mb;
        TriPiHttpRouter router;
        TriPiOllamaContext octx;
        setup_router(&mb, &router, &octx, NULL, false);

        HttpResp resp;
        do_http(&router, "POST", "/api/embed", NULL, "{\"model\":\"qwen3.5-35b\",\"input\":\"hello\"}", &resp);
        CHECK(resp.status == 400 && strstr(resp.body, "does not support embeddings") != NULL,
              "/api/embed clean Ollama error when unsupported");
        http_resp_free(&resp);

        do_http(&router, "POST", "/api/embeddings", NULL, "{\"model\":\"qwen3.5-35b\",\"prompt\":\"hello\"}", &resp);
        CHECK(resp.status == 400 && strstr(resp.body, "does not support embeddings") != NULL,
              "/api/embeddings clean Ollama error when unsupported");
        http_resp_free(&resp);
        tripi_ollama_ctx_destroy(&octx);
    }

    /* 2. Supported embeddings -> /api/embed (batch) & /api/embeddings (single) */
    {
        MockBackend mb;
        TriPiHttpRouter router;
        TriPiOllamaContext octx;
        setup_router(&mb, &router, &octx, NULL, true);

        HttpResp resp;
        do_http(&router, "POST", "/api/embed", NULL,
                "{\"model\":\"qwen3.5-35b\",\"input\":[\"hello\",\"world!\"]}", &resp);
        CHECK(resp.status == 200, "/api/embed 200");
        TriPiJson *j = tripi_json_parse(resp.body, resp.body_len);
        const TriPiJson *embs = tripi_json_get(j, "embeddings");
        CHECK(embs && tripi_json_len(embs) == 2 && tripi_json_len(tripi_json_at(embs, 0)) == 4,
              "/api/embed returns 2x4 embeddings");
        tripi_json_free(j);
        http_resp_free(&resp);

        do_http(&router, "POST", "/api/embeddings", NULL,
                "{\"model\":\"qwen3.5-35b\",\"prompt\":\"hello\"}", &resp);
        CHECK(resp.status == 200, "/api/embeddings 200");
        j = tripi_json_parse(resp.body, resp.body_len);
        const TriPiJson *emb = tripi_json_get(j, "embedding");
        CHECK(emb && tripi_json_len(emb) == 4, "/api/embeddings returns 4-dim embedding");
        tripi_json_free(j);
        http_resp_free(&resp);
        tripi_ollama_ctx_destroy(&octx);
    }

    printf("ok (5) /api/embed and /api/embeddings (unsupported error + wired embedding response)\n");
}

int main(void) {
    test_pure_helpers();
    test_vision_and_tool_translation();
    test_metadata_and_coexistence();
    test_generate_and_chat_endpoints();
    test_embed_endpoints();
    printf("ALL PASS (5 groups)\n");
    return 0;
}
