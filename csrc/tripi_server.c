/*
 * tripi_server.c - Pure-C OpenAI + Ollama-Compatible HTTP/1.1 + SSE/NDJSON Server.
 *
 * OpenAI / TriPi Endpoints:
 *   GET  /health               - Liveness & hardware/engine/scheduler status JSON
 *   GET  /v1/models            - OpenAI model listing
 *   GET  /metrics              - Runtime latency, throughput, scheduler, prefix cache & recall metrics
 *   POST /v1/chat/completions  - OpenAI chat completions (SSE streaming + non-streaming, split-prefix)
 *   POST /v1/completions       - OpenAI text completions (SSE streaming + non-streaming)
 *   POST /v1/images/generations - OpenAI text-to-image generation (Anima-Gem-2.9B, b64_json PNG)
 *   POST /v1/detect            - EcoSlop-9B AI-text classification
 *   POST /v1/recall/ingest     - Ingest document into Cortex-A520 MongrelDB v0.70.4 + L2 Repo-PLD
 *   POST /v1/recall/query      - Query Cortex-A520 MongrelDB recall store (coords + optional IDF distill)
 *   POST /v1/recall/compress   - Compress verbose tool output into Pure-C ToolOutputArchive + recall
 *   POST /v1/recall/range      - Recover exact 1-based line range & UTF-8 coordinates from archive_id
 *   POST /v1/recall/reindex    - Incrementally re-index configured (or specified) directory into recall store
 *
 * Ollama Endpoints (csrc/tripi_ollama.c):
 *   GET  /api/version          - Server version
 *   GET  /api/tags             - Local model inventory
 *   GET  /api/ps               - Loaded model & keep-alive status
 *   POST /api/show             - Model metadata, template & capabilities
 *   POST /api/generate         - Text/vision generation (NDJSON streaming + non-streaming)
 *   POST /api/chat             - Chat completions with tools & vision (NDJSON streaming + non-streaming)
 *   POST /api/embed            - Embeddings (Ollama-formatted error if unsupported)
 *   POST /api/embeddings       - Legacy embeddings (Ollama-formatted error if unsupported)
 */
#define _GNU_SOURCE

#include <arpa/inet.h>
#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <pthread.h>
#include <sched.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/eventfd.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>

#include "tripi_affinity.h"
#include "tripi_anima.h"
#include "tripi_ideogram4.h"
#include "tripi_detect.h"
#include "tripi_engine_c.h"
#include "tripi_gemma4.h"
#include "tripi_lora.h"
#include "tripi_v2.h"
#include "tripi_hash.h"
#include "tripi_json.h"
#include "tripi_mkkv.h"
#include "tripi_gemma4.h"
#include "tripi_mkkv_cache.h"
#include "tripi_mm.h"
#include "tripi_ollama.h"
#include "tripi_pld.h"
#include "tripi_png.h"
#include "tripi_recall_plan.h"
#include "tripi_scheduler.h"
#include "tripi_server_http.h"
#include "tripi_time.h"
#include "tripi_tokenizer.h"
#include "tripi_tools.h"
#include "tripi_version.h"

#include <limits.h>
#include <math.h>

static volatile sig_atomic_t g_shutdown = 0;
static volatile int          g_stop_efd = -1;

static void on_signal(int sig) {
    (void)sig;
    g_shutdown = 1;
    int efd = g_stop_efd;
    if (efd >= 0) {
        uint64_t one = 1;
        ssize_t r = write(efd, &one, sizeof(one));
        (void)r;
    }
}

static TriPiHttpTransport server_http_tp(size_t max_body_bytes, const char *api_key) {
    TriPiHttpTransport tp;
    tp.shutdown_flag  = &g_shutdown;
    tp.stop_efd       = g_stop_efd;
    tp.max_body_bytes = max_body_bytes;
    tp.api_key        = api_key;
    return tp;
}

static int send_http_json(TriPiHttpConn *conn, int status, const char *status_text,
                          const char *body, size_t body_len) {
    return tripi_http_conn_send_json(conn, status, status_text, body, body_len);
}

static int send_http_json_ex(TriPiHttpConn *conn, int status, const char *status_text,
                             const char *extra_headers, const char *body, size_t body_len) {
    return tripi_http_conn_send_json_ex(conn, status, status_text, extra_headers, body, body_len);
}

static int send_http_error(TriPiHttpConn *conn, int status, const char *status_text, const char *msg) {
    return tripi_http_conn_send_openai_error(conn, status, status_text, msg);
}

static int send_http_error_param(TriPiHttpConn *conn, int status, const char *status_text,
                                 const char *param, const char *msg) {
    return tripi_http_conn_send_openai_error_param(conn, status, status_text, param, msg);
}

/* ============================================================================
 * Server Shared State
 * ============================================================================ */
#define TRIPI_PTOK_CACHE_SLOTS 16

typedef struct {
    bool      valid;
    char      sha_hex[TRIPI_SHA256_HEX];
    size_t    text_len;
    int32_t  *ids;
    int32_t   n_ids;
    uint64_t  lru_tick;
} PrefixTokEntry;

typedef struct {
    TriPiEngine       *eng;
    TriPiScheduler    *sched;
    TriPiEngineInfo    info;
    TriPiGenParams     default_gp;
    TriPiRecallStore  *recall;
    TriPiToolArchive  *archive;
    TriPiMmContext    *mm;
    TriPiMmInfo        mm_info;
    TriPiDetector     *det;
    bool                    is_anima;
    bool                    is_ideogram4;
    char                    anima_dir[1024];
    TriPiAnimaGenConfig     anima_default_cfg;
    TriPiIdeogram4GenConfig i4_default_cfg;
    pthread_mutex_t         anima_mu;
    char               model_name[128];
    uint64_t           model_file_bytes;
    char               tmpl_override[64];
    char               api_key[256];
    int                recall_top_k;
    bool               recall_auto;
    double             recall_min_score;
    bool               recall_min_score_explicit;
    char               recall_index_dir[1024];
    bool               default_include_stats;
    size_t             max_body_bytes;
    double             start_time;

    TriPiHttpRouter    router;
    TriPiOllamaContext ollama_ctx;
    TriPiMkkvCache    *mkkv_cache;

    pthread_mutex_t    stat_mu;
    pthread_mutex_t    mm_mu;
    uint64_t           req_total;
    uint64_t           req_ok;
    uint64_t           req_err;
    uint64_t           prompt_toks_total;
    uint64_t           gen_toks_total;
    uint64_t           recall_ingests;
    uint64_t           recall_auto_injects;
    uint64_t           recall_auto_skips;
    uint64_t           recall_queries;
    uint64_t           recall_compresses;
    double             sum_pp_tps;
    double             sum_dec_tps;
    uint64_t           infer_runs;
    uint64_t           req_seq;

    pthread_mutex_t    ptok_mu;
    PrefixTokEntry     ptok_cache[TRIPI_PTOK_CACHE_SLOTS];
    uint64_t           ptok_lru_clock;
    uint64_t           ptok_hits;
    uint64_t           ptok_misses;

    pthread_mutex_t    conn_mu;
    pthread_cond_t     conn_cv;
    bool               accepting;
    int                active_conns;
    int                conn_fds[256];
} ServerState;

static int server_conn_register(ServerState *srv, int fd) {
    pthread_mutex_lock(&srv->conn_mu);
    int slot = -1;
    if (srv->accepting && srv->active_conns < 256) {
        for (int i = 0; i < 256; i++) {
            if (srv->conn_fds[i] < 0) {
                srv->conn_fds[i] = fd;
                srv->active_conns++;
                slot = i;
                break;
            }
        }
    }
    pthread_mutex_unlock(&srv->conn_mu);
    return slot;
}

static void server_conn_unregister(ServerState *srv, int slot) {
    pthread_mutex_lock(&srv->conn_mu);
    if (slot >= 0 && slot < 256 && srv->conn_fds[slot] >= 0) {
        srv->conn_fds[slot] = -1;
        srv->active_conns--;
        if (srv->active_conns == 0) pthread_cond_broadcast(&srv->conn_cv);
    }
    pthread_mutex_unlock(&srv->conn_mu);
}

/* HTTP request type now lives in csrc/tripi_server_http.h (TriPiHttpReq) */
typedef TriPiHttpReq HttpReq;

/* ============================================================================
 * Non-Blocking Backpressured SSE Stream Pump (Prebuilt Envelope + Coalesced Sends)
 * ============================================================================ */
typedef struct {
    TriPiJsonBuf          *tx;
    const char            *hdr;
    size_t                 hdr_len;
    const char            *pfx;
    size_t                 pfx_len;
    const char            *sfx;
    size_t                 sfx_len;
    bool                   is_chat;
    TriPiToolStreamParser *tsparser;
    TriPiJsonBuf          *rf_content;
} SseAppendCtx;

static void sse_emit_delta_cb(const TriPiSseDelta *d, void *user) {
    SseAppendCtx *c = (SseAppendCtx *)user;
    if (d->kind == TRIPI_SSE_DELTA_CONTENT) {
        if (c->rf_content && d->data && d->len > 0) {
            tripi_jb_raw(c->rf_content, d->data, d->len);
        }
        tripi_jb_raw(c->tx, c->pfx, c->pfx_len);
        tripi_jb_str(c->tx, d->data, d->len);
        tripi_jb_raw(c->tx, c->sfx, c->sfx_len);
    } else if (d->kind == TRIPI_SSE_DELTA_REASONING) {
        tripi_jb_raw(c->tx, c->hdr, c->hdr_len);
        tripi_jb_puts(c->tx, ",\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":");
        tripi_jb_str(c->tx, d->data, d->len);
        tripi_jb_puts(c->tx, "},\"finish_reason\":null}]}\n\n");
    } else if (d->kind == TRIPI_SSE_DELTA_TOOL_HEAD) {
        tripi_jb_raw(c->tx, c->hdr, c->hdr_len);
        tripi_jb_printf(c->tx, ",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":%d,\"id\":",
                        d->tool_index);
        tripi_jb_cstr(c->tx, d->id ? d->id : "");
        tripi_jb_puts(c->tx, ",\"type\":\"function\",\"function\":{\"name\":");
        tripi_jb_cstr(c->tx, d->name ? d->name : "");
        tripi_jb_puts(c->tx, ",\"arguments\":\"\"}}]},\"finish_reason\":null}]}\n\n");
    } else if (d->kind == TRIPI_SSE_DELTA_TOOL_ARGS) {
        tripi_jb_raw(c->tx, c->hdr, c->hdr_len);
        tripi_jb_printf(c->tx, ",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":%d,\"function\":{\"arguments\":",
                        d->tool_index);
        tripi_jb_str(c->tx, d->data ? d->data : "", d->len);
        tripi_jb_puts(c->tx, "}}]},\"finish_reason\":null}]}\n\n");
    }
}

static void sse_append_chunk_cb(int32_t tok_id, const char *piece, size_t plen, void *user) {
    (void)tok_id;
    SseAppendCtx *c = (SseAppendCtx *)user;
    if (c->is_chat && c->tsparser) {
        tripi_tool_stream_feed(c->tsparser, piece, plen);
        return;
    }
    tripi_jb_raw(c->tx, c->pfx, c->pfx_len);
    tripi_jb_str(c->tx, piece, plen);
    tripi_jb_raw(c->tx, c->sfx, c->sfx_len);
}

static const TriPiJson *rf_extract_schema(const TriPiJson *jrf, int *out_mode) {
    if (out_mode) *out_mode = 0;
    if (!jrf || jrf->type != TRIPI_JSON_OBJECT) return NULL;
    const char *rft = tripi_json_get_str(jrf, "type", NULL);
    if (!rft) return NULL;
    if (strcmp(rft, "json_object") == 0) {
        if (out_mode) *out_mode = 1;
        return NULL;
    }
    if (strcmp(rft, "json_schema") == 0) {
        if (out_mode) *out_mode = 2;
        const TriPiJson *js = tripi_json_get(jrf, "json_schema");
        if (js && js->type == TRIPI_JSON_OBJECT) {
            const TriPiJson *inner = tripi_json_get(js, "schema");
            if (inner && inner->type == TRIPI_JSON_OBJECT) return inner;
            if (tripi_json_get(js, "type") || tripi_json_get(js, "properties")) return js;
        }
    }
    return NULL;
}

static bool rf_validate_content(const char *content, size_t len, int rf_mode, const TriPiJson *rf_schema) {
    if (rf_mode == 0 || !content || len == 0) return true;
    TriPiJson *parsed = tripi_json_parse(content, len);
    if (!parsed) return false;
    bool ok = true;
    if (rf_mode == 2 && rf_schema) {
        ok = (tripi_schema_validate(parsed, rf_schema, NULL, 0) == 0);
    }
    tripi_json_free(parsed);
    return ok;
}

static void server_validate_strict_tools(TriPiToolParseResult *tpres, const TriPiJson *jtools) {
    if (!tpres || tpres->n_calls <= 0 || !jtools || jtools->type != TRIPI_JSON_ARRAY) return;
    int w = 0;
    for (int i = 0; i < tpres->n_calls; i++) {
        const char *cname = tpres->calls[i].name ? tpres->calls[i].name : "";
        const char *cargs = tpres->calls[i].arguments ? tpres->calls[i].arguments : "";
        const TriPiJson *strict_params = NULL;
        bool is_strict = false;
        for (size_t t = 0; t < jtools->v.arr.len; t++) {
            const TriPiJson *tool = jtools->v.arr.items[t];
            if (!tool || tool->type != TRIPI_JSON_OBJECT) continue;
            const TriPiJson *fn = tripi_json_get(tool, "function");
            if (!fn || fn->type != TRIPI_JSON_OBJECT) fn = tool;
            const char *tname = tripi_json_get_str(fn, "name", NULL);
            if (tname && strcmp(tname, cname) == 0) {
                is_strict = tripi_json_get_bool(fn, "strict", false);
                if (is_strict) strict_params = tripi_json_get(fn, "parameters");
                break;
            }
        }
        bool keep = true;
        if (is_strict) {
            TriPiJson *parsed = tripi_json_parse(cargs, strlen(cargs));
            if (!parsed) {
                keep = false;
            } else if (strict_params && strict_params->type == TRIPI_JSON_OBJECT) {
                if (tripi_schema_validate(parsed, strict_params, NULL, 0) != 0) keep = false;
            }
            tripi_json_free(parsed);
        }
        if (keep) {
            if (w != i) tpres->calls[w] = tpres->calls[i];
            w++;
        } else {
            TriPiJsonBuf eb;
            tripi_jb_init(&eb, (tpres->content ? strlen(tpres->content) : 0u) + strlen(cargs) + 64u);
            if (eb.buf) {
                if (tpres->content && tpres->content[0]) {
                    tripi_jb_puts(&eb, tpres->content);
                    tripi_jb_putc(&eb, '\n');
                }
                tripi_jb_puts(&eb, "<schema_error name=\"");
                tripi_jb_puts(&eb, cname);
                tripi_jb_puts(&eb, "\">");
                tripi_jb_puts(&eb, cargs);
                tripi_jb_puts(&eb, "</schema_error>");
                free(tpres->content);
                tpres->content = eb.buf;
            }
            free(tpres->calls[i].id);
            free(tpres->calls[i].name);
            free(tpres->calls[i].arguments);
        }
    }
    tpres->n_calls = w;
}

typedef struct {
    bool   attempted;
    bool   injected;
    double top_score;
    double query_ms;
    char   sources_csv[512];
    char  *merged_user;
    size_t merged_len;
} ServerRecallInjectResult;

static void jb_append_recall_stats(TriPiJsonBuf *jb, const ServerRecallInjectResult *rres) {
    if (!jb || !rres || !rres->attempted) return;
    tripi_jb_printf(jb, ",\"recall\":{\"injected\":%s,\"top_score\":%.3f,\"query_ms\":%.3f,\"sources\":[",
                    rres->injected ? "true" : "false", rres->top_score, rres->query_ms);
    if (rres->sources_csv[0]) {
        const char *p = rres->sources_csv;
        int idx = 0;
        while (*p) {
            const char *c = strchr(p, ',');
            size_t len = c ? (size_t)(c - p) : strlen(p);
            if (len > 0u) {
                if (idx++ > 0) tripi_jb_putc(jb, ',');
                tripi_jb_str(jb, p, len);
            }
            if (!c) break;
            p = c + 1;
        }
    }
    tripi_jb_puts(jb, "]}");
}

static int pump_sse_nonblocking(TriPiHttpConn *conn, TriPiSchedReq *sreq, const char *req_id,
                                const char *model_name, long created, bool is_chat,
                                bool include_stats, bool include_usage,
                                const TriPiJson *jtools, const TriPiJson *jresponse_format,
                                uint64_t req_seq,
                                int max_tool_calls, bool parse_tools, bool starts_in_think,
                                bool glimmer_mode,
                                const TriPiMmPrepared *mprep,
                                const ServerRecallInjectResult *rres,
                                TriPiGenStats *out_stats) {
    /* Put client socket in O_NONBLOCK so slow readers never stall shutdown or drop fragments */
    (void)tripi_http_conn_set_nonblock(conn, true);

    char extra_hdr[600];
    extra_hdr[0] = '\0';
    if (rres && rres->injected && rres->sources_csv[0]) {
        snprintf(extra_hdr, sizeof(extra_hdr), "X-TriPi-Recall-Sources: %s\r\n", rres->sources_csv);
    }
    char hdr_buf[2048];
    size_t hdr_len = 0u;
    if (tripi_http_conn_begin_stream(conn, 200, "OK", "text/event-stream",
                                     extra_hdr[0] ? extra_hdr : NULL,
                                     hdr_buf, sizeof(hdr_buf), &hdr_len) != TRIPI_HTTP_SEND_OK) {
        tripi_sched_req_cancel(sreq, "stream_header_error");
        (void)tripi_sched_req_wait_done(sreq, NULL, NULL, out_stats);
        return -1;
    }

    /* Prebuild constant JSON envelope prefix & suffix ONCE per SSE stream */
    TriPiJsonBuf env_hdr;
    tripi_jb_init(&env_hdr, 256u);
    tripi_jb_puts(&env_hdr, "data: {\"id\":");
    tripi_jb_cstr(&env_hdr, req_id);
    tripi_jb_printf(&env_hdr, ",\"object\":\"%s\",\"created\":%ld,\"model\":",
                    is_chat ? "chat.completion.chunk" : "text_completion", created);
    tripi_jb_cstr(&env_hdr, model_name);

    TriPiJsonBuf env_pfx;
    tripi_jb_init(&env_pfx, env_hdr.len + 64u);
    tripi_jb_raw(&env_pfx, env_hdr.buf, env_hdr.len);
    tripi_jb_puts(&env_pfx, is_chat
                  ? ",\"choices\":[{\"index\":0,\"delta\":{\"content\":"
                  : ",\"choices\":[{\"index\":0,\"text\":");
    const char *env_sfx = is_chat ? "},\"finish_reason\":null}]}\n\n"
                                  : ",\"finish_reason\":null}]}\n\n";
    const size_t env_sfx_len = strlen(env_sfx);

    /* Single reusable send buffer across the entire SSE stream (zero per-token heap alloc) */
    TriPiJsonBuf tx;
    tripi_jb_init(&tx, 4096u);
    size_t tx_sent = 0u;

    /* Queue initial SSE HTTP headers (with X-Request-ID) + optional chat role chunk */
    tripi_jb_raw(&tx, hdr_buf, hdr_len);
    if (is_chat) {
        tripi_jb_raw(&tx, env_hdr.buf, env_hdr.len);
        tripi_jb_puts(&tx, ",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n");
    }

    TriPiToolStreamParser tsparser;
    int rf_mode = 0;
    const TriPiJson *rf_schema = is_chat ? rf_extract_schema(jresponse_format, &rf_mode) : NULL;
    TriPiJsonBuf rf_content;
    memset(&rf_content, 0, sizeof(rf_content));
    if (is_chat && rf_mode != 0) tripi_jb_init(&rf_content, 256u);
    SseAppendCtx sctx = {
        .tx         = &tx,
        .hdr        = env_hdr.buf,
        .hdr_len    = env_hdr.len,
        .pfx        = env_pfx.buf,
        .pfx_len    = env_pfx.len,
        .sfx        = env_sfx,
        .sfx_len    = env_sfx_len,
        .is_chat    = is_chat,
        .tsparser   = NULL,
        .rf_content = (is_chat && rf_mode != 0) ? &rf_content : NULL,
    };
    if (is_chat) {
        tripi_tool_stream_init(&tsparser, jtools, req_seq, max_tool_calls,
                               parse_tools, starts_in_think, sse_emit_delta_cb, &sctx);
        if (glimmer_mode) tripi_tool_stream_set_glimmer(&tsparser, true);
        sctx.tsparser = &tsparser;
    }
    int wake_fd = tripi_sched_req_wake_fd(sreq);
    bool stream_done = false;
    bool sent_final  = false;
    bool sock_err    = false;
    double write_stall_since = 0.0;
    double write_timeout_s = (conn->limits.write_timeout_ms > 0)
                           ? ((double)conn->limits.write_timeout_ms * 1e-3) : 15.0;

    while (!sock_err && !tripi_http_is_shutting_down(&conn->tp)) {
        /* 1. Flush any unsent bytes in tx without dropping a single byte */
        while (tx.buf && tx_sent < tx.len) {
            size_t wrote = 0u;
            int wrc = tripi_http_conn_write_nonblock(conn, tx.buf + tx_sent, tx.len - tx_sent, &wrote);
            if (wrc > 0) {
                tx_sent += wrote;
                write_stall_since = 0.0;
            } else if (wrc == 0) {
                if (write_stall_since == 0.0) write_stall_since = tripi_mono_sec();
                else if (tripi_mono_sec() - write_stall_since >= write_timeout_s) {
                    conn->write_error = true;
                    conn->close_reason = TRIPI_HTTP_CLOSE_WRITE_TIMEOUT;
                    sock_err = true;
                }
                break; /* Socket send buffer full: wait for POLLOUT while scheduler backpressure governs queue */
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

        /* 2. If socket has room (tx empty), coalesce ALL currently queued fragments into one buffer/send */
        if (tx.len == 0u && !stream_done) {
            int n_drained = tripi_sched_req_drain_chunks(sreq, sse_append_chunk_cb, &sctx);
            if (n_drained > 0) {
                continue;
            } else if (n_drained < 0) {
                stream_done = true;
                (void)tripi_sched_req_wait_done(sreq, NULL, NULL, out_stats);
                if (tripi_sched_req_was_cancelled(sreq)) {
                    conn->close_reason = TRIPI_HTTP_CLOSE_CANCELLED;
                    sock_err = true;
                    break;
                }
                if (is_chat) {
                    tripi_tool_stream_finish(&tsparser);
                    const char *raw_reason = out_stats->finish_reason[0] ? out_stats->finish_reason : "stop";
                    const char *fin_reason = (tsparser.n_tool_calls > 0 && strcmp(raw_reason, "length") != 0)
                                           ? "tool_calls" : raw_reason;
                    if (rf_mode != 0 && strcmp(raw_reason, "length") != 0 &&
                        rf_content.buf && rf_content.len > 0 &&
                        !rf_validate_content(rf_content.buf, rf_content.len, rf_mode, rf_schema)) {
                        fin_reason = "content_filter";
                    }
                    tripi_jb_raw(&tx, env_hdr.buf, env_hdr.len);
                    tripi_jb_puts(&tx, ",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":");
                    tripi_jb_cstr(&tx, fin_reason);
                    tripi_jb_puts(&tx, "}]");
                    if (include_usage) {
                        tripi_jb_puts(&tx, ",\"usage\":null");
                    }
                    if (include_stats) {
                        tripi_jb_printf(&tx,
                            ",\"tripi_stats\":{\"pp_tps\":%.2f,\"decode_tps\":%.2f,\"ttft_ms\":%.2f"
                            ",\"toks_per_pass\":%.3f,\"prefix_hit\":%s",
                            out_stats->pp_tps, out_stats->decode_tps, out_stats->ttft_ms,
                            out_stats->toks_per_pass, tripi_sched_req_was_prefix_hit(sreq) ? "true" : "false");
                        if (mprep && mprep->has_media) {
                            tripi_jb_printf(&tx, ",\"media_digest\":\"%s\",\"n_vis_tokens\":%d",
                                            mprep->media_digest, mprep->n_vis_tokens);
                        }
                        if (tripi_sched_req_was_mkkv_injected(sreq)) {
                            tripi_jb_printf(&tx,
                                ",\"mongrel_kv_injected\":true,\"mkkv_tokens\":%d"
                                ",\"mkkv_dequant_ms\":%.2f,\"mkkv_inject_ms\":%.2f",
                                tripi_sched_req_mkkv_tokens(sreq),
                                tripi_sched_req_mkkv_dequant_ms(sreq),
                                tripi_sched_req_mkkv_inject_ms(sreq));
                        }
                        if (out_stats->pld_l2_accepted > 0) {
                            tripi_jb_printf(&tx, ",\"pld_l2_accepted\":%d", out_stats->pld_l2_accepted);
                        }
                        jb_append_recall_stats(&tx, rres);
                        tripi_jb_putc(&tx, '}');
                    }
                    if (tripi_sched_req_was_mkkv_injected(sreq)) {
                        tripi_jb_puts(&tx, ",\"mongrel_kv_injected\":true");
                    }
                    if (include_usage) {
                        tripi_jb_puts(&tx, "}\n\ndata: {\"id\":");
                        tripi_jb_cstr(&tx, req_id);
                        tripi_jb_printf(&tx, ",\"object\":\"chat.completion.chunk\",\"created\":%ld,\"model\":", created);
                        tripi_jb_cstr(&tx, model_name);
                        tripi_jb_puts(&tx, ",\"choices\":[],");
                        tripi_format_usage(&tx, out_stats->prompt_tokens, out_stats->generated_tokens,
                                           tripi_sched_req_cached_tokens(sreq));
                        tripi_jb_puts(&tx, "}\n\ndata: [DONE]\n\n");
                    } else {
                        tripi_jb_puts(&tx, "}\n\ndata: [DONE]\n\n");
                    }
                } else {
                    tripi_jb_raw(&tx, env_hdr.buf, env_hdr.len);
                    tripi_jb_puts(&tx, ",\"choices\":[{\"index\":0,\"text\":\"\",\"finish_reason\":");
                    tripi_jb_cstr(&tx, out_stats->finish_reason[0] ? out_stats->finish_reason : "stop");
                    tripi_jb_puts(&tx, "}]}\n\ndata: [DONE]\n\n");
                }
                sent_final = true;
                continue;
            }
        }

        /* 3. Event-driven poll on client socket, scheduler wakeup eventfd, and server stop_efd */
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
        if (conn->tp.stop_efd >= 0) {
            stop_i = nfds;
            pfds[nfds].fd = conn->tp.stop_efd; pfds[nfds].events = POLLIN; pfds[nfds].revents = 0;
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
        /* Check if scheduler cancelled this client for backpressure while socket was blocked */
        if (tripi_sched_req_was_cancelled(sreq) && tripi_sched_req_is_done(sreq)) {
            conn->close_reason = TRIPI_HTTP_CLOSE_CANCELLED;
            sock_err = true;
            break;
        }
    }

    if (is_chat) tripi_tool_stream_free(&tsparser);
    tripi_jb_free(&rf_content);
    tripi_jb_free(&tx);
    tripi_jb_free(&env_pfx);
    tripi_jb_free(&env_hdr);
    if (sock_err || tripi_http_is_shutting_down(&conn->tp)) {
        if (tripi_http_is_shutting_down(&conn->tp) && conn->close_reason == TRIPI_HTTP_CLOSE_NONE) {
            conn->close_reason = TRIPI_HTTP_CLOSE_SHUTDOWN;
        }
        tripi_sched_req_cancel(sreq, tripi_http_is_shutting_down(&conn->tp) ? "shutdown" : "client_disconnect");
        (void)tripi_sched_req_wait_done(sreq, NULL, NULL, out_stats);
        return -1;
    }
    return 0;
}

/* Split optional <think>...</think> block into reasoning_content and final content */
static void split_thinking(const char *text, size_t len,
                           const char **out_reason, size_t *out_rlen,
                           const char **out_ans, size_t *out_alen) {
    *out_reason = NULL; *out_rlen = 0;
    *out_ans = text; *out_alen = len;
    if (!text || len < 15) return;
    const char *t0 = strstr(text, "<think>");
    if (!t0) return;
    const char *t1 = strstr(t0 + 7, "</think>");
    if (!t1) return;
    const char *rs = t0 + 7;
    while (rs < t1 && (*rs == '\n' || *rs == '\r')) rs++;
    const char *re = t1;
    while (re > rs && (re[-1] == '\n' || re[-1] == '\r')) re--;
    *out_reason = rs;
    *out_rlen   = (size_t)(re - rs);

    const char *as = t1 + 8;
    const char *ae = text + len;
    while (as < ae && (*as == '\n' || *as == '\r')) as++;
    *out_ans  = as;
    *out_alen = (size_t)(ae - as);
}

/* ============================================================================
 * Endpoint Handlers
 * ============================================================================ */
static bool json_str_clean(const TriPiJson *node, const char **out_s, size_t *out_len) {
    if (!node) {
        if (out_s) *out_s = "";
        if (out_len) *out_len = 0;
        return true;
    }
    if (node->type != TRIPI_JSON_STRING || !node->v.str.s) return false;
    if (node->v.str.len > 0 && memchr(node->v.str.s, '\0', node->v.str.len) != NULL) {
        return false;
    }
    if (out_s) *out_s = node->v.str.s;
    if (out_len) *out_len = node->v.str.len;
    return true;
}

static int resolve_http_tenant_id_parts(const char *auth,
                                        const char *api_key_hdr,
                                        const char *tenant_hdr,
                                        bool tenant_hdr_truncated,
                                        const char *tenant_js,
                                        size_t tenant_js_len,
                                        char *out,
                                        size_t out_cap) {
    if (!out || out_cap < 40u) return -1;
    if (tenant_hdr_truncated) return -1;
    if (tenant_js_len > 0 && (!tenant_js || memchr(tenant_js, '\0', tenant_js_len) != NULL)) {
        return -1;
    }
    const char *raw_tenant = (tenant_js && tenant_js_len > 0) ? tenant_js
                           : ((tenant_hdr && tenant_hdr[0]) ? tenant_hdr : "");
    size_t raw_len = (tenant_js && tenant_js_len > 0) ? tenant_js_len : strlen(raw_tenant);
    if (raw_len >= out_cap) return -1;
    char canon_auth[320];
    const char *eff_auth = (auth && auth[0]) ? auth : NULL;
    if (!eff_auth && api_key_hdr && api_key_hdr[0]) {
        int al = snprintf(canon_auth, sizeof(canon_auth), "Bearer %s", api_key_hdr);
        if (al > 0 && (size_t)al < sizeof(canon_auth)) eff_auth = canon_auth;
    }
    if (eff_auth && eff_auth[0]) {
        char ahash[TRIPI_SHA256_HEX];
        tripi_sha256_bytes_hex(eff_auth, strlen(eff_auth), ahash);
        if (raw_len > 0) {
            char thash[TRIPI_SHA256_HEX];
            tripi_sha256_bytes_hex(raw_tenant, raw_len, thash);
            snprintf(out, out_cap, "auth_%.16s_%.16s", ahash, thash);
        } else {
            snprintf(out, out_cap, "auth_%.16s", ahash);
        }
    } else if (raw_len > 0) {
        memcpy(out, raw_tenant, raw_len);
        out[raw_len] = '\0';
    } else {
        snprintf(out, out_cap, "default");
    }
    return 0;
}

static int resolve_http_tenant_id(const TriPiHttpReq *req, const char *tenant_js,
                                  size_t tenant_js_len, char *out, size_t out_cap) {
    return resolve_http_tenant_id_parts(
        req ? req->auth : NULL,
        req ? req->api_key_hdr : NULL,
        req ? req->tenant_hdr : NULL,
        req ? req->tenant_hdr_truncated : false,
        tenant_js, tenant_js_len, out, out_cap);
}

static void mkkv_cache_release_cb(void *ctx, void *ref) {
    tripi_mkkv_cache_release((TriPiMkkvCache *)ctx, (TriPiMkkvCacheEntry *)ref);
}

static void handle_health(ServerState *srv, TriPiHttpConn *conn) {
    double rss = 0, hwm = 0;
    tripi_proc_mem_mib(&rss, &hwm);
    TriPiSchedStats sst;
    memset(&sst, 0, sizeof(sst));
    if (srv->sched) tripi_scheduler_stats(srv->sched, &sst);

    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 768);
    tripi_jb_puts(&jb, "{\"status\":\"ok\",\"engine\":\"tripi-pure-c\",\"version\":\"" TRIPI_VERSION "\",\"model\":");
    tripi_jb_cstr(&jb, srv->model_name);
    tripi_jb_puts(&jb, ",\"arch\":");
    tripi_jb_cstr(&jb, srv->info.arch);
    char cfg_json[1024];
    tripi_config_format_json(srv->eng ? tripi_engine_resolved_config(srv->eng) : NULL,
                             cfg_json, sizeof(cfg_json));
    tripi_jb_printf(&jb,
        ",\"tmax\":%d,\"global_kv_window\":%d,\"global_kv_sinks\":%d,\"global_kv_ring\":%d"
        ",\"effective_context_window\":%d,\"has_fused_topk\":%s,\"supports_assistant_prefill\":true"
        ",\"supports_mongrel_kv_v2\":%s"
        ",\"supports_mongrel_kv_page_cache\":%s"
        ",\"supports_literal_hints\":%s"
        ",\"vocab\":%d,\"has_npu\":%s,\"has_gpu_head\":%s"
        ",\"has_mtp\":%s,\"has_loopres\":%s,\"effective_nl\":%d,\"has_recall\":%s,\"recall_auto\":%s,\"recall_min_score\":%.2f,\"multimodal_ready\":%s,\"vision_gpu_active\":%s"
        ",\"vpu_enabled\":%s,\"image_gen_ready\":%s,\"can_batch\":%s,\"effective_batch_cap\":%d"
        ",\"kv_mib\":%.2f,\"rss_mib\":%.2f,\"uptime_s\":%.1f,\"resolved_config\":%s}",
        srv->info.tmax,
        srv->info.global_kv_window,
        srv->info.global_kv_sinks,
        srv->info.global_kv_ring,
        srv->info.effective_context_window > 0 ? srv->info.effective_context_window : srv->info.tmax,
        srv->info.has_fused_topk ? "true" : "false",
        (srv->info.family == TRIPI_FAMILY_GEMMA4 && srv->info.global_kv_ring > 0) ? "true" : "false",
        (srv->info.family == TRIPI_FAMILY_GEMMA4 && srv->info.global_kv_ring > 0 && srv->mkkv_cache != NULL) ? "true" : "false",
        (srv->info.family == TRIPI_FAMILY_GEMMA4 && srv->info.has_drafter) ? "true" : "false",
        srv->info.vocab,
        srv->info.has_npu ? "true" : "false",
        srv->info.has_gpu_head ? "true" : "false",
        srv->info.has_mtp ? "true" : "false",
        srv->info.has_loopres ? "true" : "false",
        srv->info.has_loopres ? srv->info.loopres_effective_nl : srv->info.nl,
        srv->recall ? "true" : "false",
        (srv->recall && srv->recall_auto) ? "true" : "false",
        srv->recall_min_score_explicit ? srv->recall_min_score : (srv->recall_auto ? TRIPI_RECALL_DEFAULT_MIN_SCORE : 0.0),
        srv->mm ? "true" : "false",
        (srv->mm && srv->mm_info.gpu_active) ? "true" : "false",
        (srv->mm && srv->mm_info.vpu_enabled) ? "true" : "false",
        (srv->is_anima || srv->is_ideogram4) ? "true" : "false",
        srv->info.can_batch ? "true" : "false",
        sst.effective_batch_cap,
        (double)srv->info.kv_bytes / (1024.0 * 1024.0),
        rss, tripi_mono_sec() - srv->start_time, cfg_json);
    (void)send_http_json(conn, 200, "OK", jb.buf, jb.len);
    tripi_jb_free(&jb);
}

static void jb_model_object(TriPiJsonBuf *jb, ServerState *srv) {
    tripi_jb_puts(jb, "{\"id\":");
    tripi_jb_cstr(jb, srv->model_name);
    tripi_jb_printf(jb, ",\"object\":\"model\",\"created\":%ld,\"owned_by\":\"tripi\",\"max_model_len\":%d}",
                    (long)time(NULL), srv->info.tmax);
}

static void handle_models(ServerState *srv, TriPiHttpConn *conn) {
    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 512);
    tripi_jb_puts(&jb, "{\"object\":\"list\",\"data\":[");
    jb_model_object(&jb, srv);
    tripi_jb_puts(&jb, "]}");
    (void)send_http_json(conn, 200, "OK", jb.buf, jb.len);
    tripi_jb_free(&jb);
}

static void handle_metrics(ServerState *srv, TriPiHttpConn *conn) {
    double rss = 0, hwm = 0;
    tripi_proc_mem_mib(&rss, &hwm);
    pthread_mutex_lock(&srv->stat_mu);
    uint64_t rtot = srv->req_total, rok = srv->req_ok, rerr = srv->req_err;
    uint64_t ptot = srv->prompt_toks_total, gtot = srv->gen_toks_total;
    uint64_t ring = srv->recall_ingests, rqry = srv->recall_queries, rcmp = srv->recall_compresses;
    uint64_t rainj = srv->recall_auto_injects, raskip = srv->recall_auto_skips;
    uint64_t irun = srv->infer_runs;
    double avg_pp  = irun ? (srv->sum_pp_tps  / (double)irun) : 0.0;
    double avg_dec = irun ? (srv->sum_dec_tps / (double)irun) : 0.0;
    pthread_mutex_unlock(&srv->stat_mu);

    TriPiSchedStats sst;
    memset(&sst, 0, sizeof(sst));
    if (srv->sched) tripi_scheduler_stats(srv->sched, &sst);
    pthread_mutex_lock(&srv->ptok_mu);
    uint64_t ptok_hits = srv->ptok_hits, ptok_misses = srv->ptok_misses;
    pthread_mutex_unlock(&srv->ptok_mu);
    uint64_t rchunks = srv->recall ? tripi_recall_store_chunk_count(srv->recall) : 0;
    int      edim    = srv->recall ? tripi_recall_store_embed_dim(srv->recall) : 0;
    TriPiSpecGateStats sg;
    tripi_engine_spec_gate_stats(srv->eng, &sg);
    double spec_tau = sg.passes ? (double)sg.committed / (double)sg.passes : 0.0;

    char cfg_json[1024];
    tripi_config_format_json(srv->eng ? tripi_engine_resolved_config(srv->eng) : NULL,
                             cfg_json, sizeof(cfg_json));
    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 2304);
    tripi_jb_printf(&jb,
        "{\"engine\":\"tripi-pure-c\",\"uptime_s\":%.2f,\"load_ms\":%.2f"
        ",\"requests_total\":%llu,\"requests_ok\":%llu,\"requests_err\":%llu"
        ",\"prompt_tokens_total\":%llu,\"generated_tokens_total\":%llu"
        ",\"avg_pp_tps\":%.2f,\"avg_decode_tps\":%.2f"
        ",\"effective_batch_cap\":%d,\"compat_batch_cap\":%d,\"active_requests\":%d,\"queued_requests\":%d"
        ",\"batched_steps\":%llu,\"batched_tokens\":%llu,\"max_observed_batch\":%d,\"spec_k_current\":%d"
        ",\"single_to_batch_migrations\":%llu,\"mixed_prefill_decode_steps\":%llu"
        ",\"meminfo_reads\":%llu,\"meminfo_cache_hits\":%llu"
        ",\"prefix_hits\":%llu,\"prefix_misses\":%llu,\"prefix_saves\":%llu"
        ",\"prefix_tok_hits\":%llu,\"prefix_tok_misses\":%llu"
        ",\"disk_ckpt_hits\":%llu,\"disk_ckpt_saves\":%llu,\"disk_ckpt_rejects\":%llu,\"disk_ckpt_last_bytes\":%llu"
        ",\"prefix_entries\":%d,\"prefix_pinned\":%d,\"prefix_evictions\":%llu,\"prefix_evict_blocked\":%llu"
        ",\"sse_pauses\":%llu,\"sse_cancels\":%llu"
        ",\"recall_chunks\":%llu,\"recall_embed_dim\":%d,\"recall_auto\":%s,\"recall_ingests\":%llu,\"recall_queries\":%llu,\"recall_compresses\":%llu,\"recall_auto_injects\":%llu,\"recall_auto_skips\":%llu"
        ",\"kv_mib\":%.2f,\"rss_mib\":%.2f,\"hwm_mib\":%.2f"
        ",\"adaptive_b_enabled\":%d,\"adaptive_b_class\":%d,\"adaptive_b_switches\":%llu"
        ",\"adaptive_b_mean_b\":[%.2f,%.2f,%.2f,%.2f],\"adaptive_b_samples\":[%u,%u,%u,%u]"
        ",\"spec_passes\":%llu,\"spec_committed\":%llu,\"spec_tau\":%.3f"
        ",\"spec_skipped_steps\":%llu,\"spec_reprobes\":%llu,\"spec_off_events\":%llu,\"spec_gate_ratio_x1000\":%.1f"
        ",\"resolved_config\":%s}",
        tripi_mono_sec() - srv->start_time, srv->info.load_s * 1e3,
        (unsigned long long)rtot, (unsigned long long)rok, (unsigned long long)rerr,
        (unsigned long long)ptot, (unsigned long long)gtot,
        avg_pp, avg_dec,
        sst.effective_batch_cap, sst.compat_batch_cap, sst.active_requests, sst.queued_requests,
        (unsigned long long)sst.batched_steps, (unsigned long long)sst.batched_tokens,
        sst.max_observed_batch, sst.spec_k_current,
        (unsigned long long)sst.single_to_batch_migrations, (unsigned long long)sst.mixed_prefill_decode_steps,
        (unsigned long long)sst.meminfo_reads, (unsigned long long)sst.meminfo_cache_hits,
        (unsigned long long)sst.prefix_hits, (unsigned long long)sst.prefix_misses,
        (unsigned long long)sst.prefix_saves,
        (unsigned long long)ptok_hits, (unsigned long long)ptok_misses,
        (unsigned long long)sst.disk_ckpt_hits, (unsigned long long)sst.disk_ckpt_saves,
        (unsigned long long)sst.disk_ckpt_rejects, (unsigned long long)sst.disk_ckpt_last_bytes,
        sst.prefix_entries, sst.prefix_pinned,
        (unsigned long long)sst.prefix_evictions, (unsigned long long)sst.prefix_evict_blocked,
        (unsigned long long)sst.sse_pauses, (unsigned long long)sst.sse_cancels,
        (unsigned long long)rchunks, edim,
        (srv->recall && srv->recall_auto) ? "true" : "false",
        (unsigned long long)ring, (unsigned long long)rqry, (unsigned long long)rcmp,
        (unsigned long long)rainj, (unsigned long long)raskip,
        (double)srv->info.kv_bytes / (1024.0 * 1024.0), rss, hwm,
        sst.adaptive_b_enabled, sst.adaptive_b_class, (unsigned long long)sst.adaptive_b_switches,
        sst.mean_b_class[0], sst.mean_b_class[1], sst.mean_b_class[2], sst.mean_b_class[3],
        (unsigned)sst.samples_class[0], (unsigned)sst.samples_class[1],
        (unsigned)sst.samples_class[2], (unsigned)sst.samples_class[3],
        (unsigned long long)sg.passes, (unsigned long long)sg.committed, spec_tau,
        (unsigned long long)sg.skipped_steps, (unsigned long long)sg.reprobes,
        (unsigned long long)sg.off_events, sg.last_ratio_x1000, cfg_json);
    (void)send_http_json(conn, 200, "OK", jb.buf, jb.len);
    tripi_jb_free(&jb);
}

static void handle_recall_ingest(ServerState *srv, TriPiHttpConn *conn, const HttpReq *req) {
    if (!srv->recall) {
        (void)send_http_error(conn, 503, "Service Unavailable", "recall store not enabled (pass --recall-dir)");
        return;
    }
    TriPiJson *j = tripi_json_parse(req->body, req->body_len);
    if (!j || j->type != TRIPI_JSON_OBJECT) {
        tripi_json_free(j);
        (void)send_http_error(conn, 400, "Bad Request", "invalid JSON body");
        return;
    }
    const TriPiJson *jt = tripi_json_get(j, "text");
    if (!jt || jt->type != TRIPI_JSON_STRING || jt->v.str.len == 0) {
        tripi_json_free(j);
        (void)send_http_error(conn, 400, "Bad Request", "missing non-empty 'text' field");
        return;
    }
    const char *doc_id = tripi_json_get_str(j, "doc_id", "doc");
    int chunk_chars    = (int)tripi_json_get_i64(j, "chunk_chars", 1200);
    int overlap_chars  = (int)tripi_json_get_i64(j, "overlap_chars", 200);

    double t0 = tripi_mono_sec();
    int n_chunks = tripi_recall_store_ingest(
        srv->recall, doc_id, jt->v.str.s, jt->v.str.len,
        tripi_engine_tokenizer(srv->eng),
        tripi_engine_pld(srv->eng),
        chunk_chars, overlap_chars);
    double dt_ms = (tripi_mono_sec() - t0) * 1e3;
    tripi_json_free(j);

    if (n_chunks < 0) {
        (void)send_http_error(conn, 500, "Internal Server Error", "recall ingest failed");
        return;
    }
    (void)tripi_recall_store_sync(srv->recall);
    pthread_mutex_lock(&srv->stat_mu);
    srv->recall_ingests++;
    pthread_mutex_unlock(&srv->stat_mu);

    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 256);
    tripi_jb_printf(&jb, "{\"status\":\"ok\",\"chunks_ingested\":%d,\"total_chunks\":%llu,\"ingest_ms\":%.2f}",
                    n_chunks, (unsigned long long)tripi_recall_store_chunk_count(srv->recall), dt_ms);
    (void)send_http_json(conn, 200, "OK", jb.buf, jb.len);
    tripi_jb_free(&jb);
}

static void handle_recall_query(ServerState *srv, TriPiHttpConn *conn, const HttpReq *req) {
    if (!srv->recall) {
        (void)send_http_error(conn, 503, "Service Unavailable", "recall store not enabled (pass --recall-dir)");
        return;
    }
    TriPiJson *j = tripi_json_parse(req->body, req->body_len);
    if (!j || j->type != TRIPI_JSON_OBJECT) {
        tripi_json_free(j);
        (void)send_http_error(conn, 400, "Bad Request", "invalid JSON body");
        return;
    }
    const TriPiJson *jq = tripi_json_get(j, "query");
    if (!jq || jq->type != TRIPI_JSON_STRING || jq->v.str.len == 0) {
        tripi_json_free(j);
        (void)send_http_error(conn, 400, "Bad Request", "missing non-empty 'query' field");
        return;
    }
    int top_k       = (int)tripi_json_get_i64(j, "top_k", srv->recall_top_k);
    bool allow_fm   = tripi_json_get_bool(j, "allow_fm", true);
    bool distill    = tripi_json_get_bool(j, "distill", false);
    size_t max_ch   = (size_t)tripi_json_get_i64(j, "max_chars", 6000);

    TriPiRecallHit *hits = NULL;
    int n_hits = 0;
    double t0 = tripi_mono_sec();
    int rc = tripi_recall_store_query(srv->recall, jq->v.str.s, jq->v.str.len, top_k, allow_fm, &hits, &n_hits);
    double dt_ms = (tripi_mono_sec() - t0) * 1e3;

    if (rc != 0) {
        tripi_json_free(j);
        (void)send_http_error(conn, 500, "Internal Server Error", "recall query failed");
        return;
    }
    pthread_mutex_lock(&srv->stat_mu);
    srv->recall_queries++;
    pthread_mutex_unlock(&srv->stat_mu);

    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 1536);
    tripi_jb_printf(&jb, "{\"query_ms\":%.3f,\"count\":%d,\"hits\":[", dt_ms, n_hits);
    for (int i = 0; i < n_hits; i++) {
        if (i > 0) tripi_jb_putc(&jb, ',');
        tripi_jb_printf(&jb, "{\"chunk_id\":%lld,\"pos_start\":%lld,\"pos_end\":%lld,\"doc_id\":",
                        (long long)hits[i].chunk_id,
                        (long long)hits[i].pos_start,
                        (long long)hits[i].pos_end);
        tripi_jb_cstr(&jb, hits[i].doc_id);
        tripi_jb_printf(&jb,
            ",\"src_byte_start\":%lld,\"src_byte_end\":%lld"
            ",\"src_char_start\":%lld,\"src_char_end\":%lld"
            ",\"src_line_start\":%d,\"src_line_end\":%d,\"text\":",
            (long long)hits[i].src_byte_start, (long long)hits[i].src_byte_end,
            (long long)hits[i].src_char_start, (long long)hits[i].src_char_end,
            hits[i].src_line_start, hits[i].src_line_end);
        tripi_jb_str(&jb, hits[i].text ? hits[i].text : "", hits[i].text_len);
        tripi_jb_putc(&jb, '}');
    }
    tripi_jb_putc(&jb, ']');

    if (distill && n_hits > 0) {
        TriPiRecallSpan *spans = NULL;
        int n_spans = 0;
        if (tripi_recall_stitch_and_distill(srv->recall, jq->v.str.s, jq->v.str.len,
                                            hits, n_hits, max_ch, &spans, &n_spans) == 0) {
            tripi_jb_puts(&jb, ",\"spans\":[");
            for (int i = 0; i < n_spans; i++) {
                if (i > 0) tripi_jb_putc(&jb, ',');
                tripi_jb_puts(&jb, "{\"doc_id\":");
                tripi_jb_cstr(&jb, spans[i].doc_id);
                tripi_jb_printf(&jb,
                    ",\"src_byte_start\":%lld,\"src_byte_end\":%lld"
                    ",\"src_char_start\":%lld,\"src_char_end\":%lld"
                    ",\"src_line_start\":%d,\"src_line_end\":%d,\"idf_score\":%.3f"
                    ",\"best_rank\":%d,\"hit_count\":%d,\"text\":",
                    (long long)spans[i].src_byte_start, (long long)spans[i].src_byte_end,
                    (long long)spans[i].src_char_start, (long long)spans[i].src_char_end,
                    spans[i].src_line_start, spans[i].src_line_end, spans[i].idf_score,
                    spans[i].best_rank, spans[i].hit_count);
                tripi_jb_str(&jb, spans[i].text ? spans[i].text : "", spans[i].text_len);
                tripi_jb_putc(&jb, '}');
            }
            tripi_jb_putc(&jb, ']');
            tripi_recall_spans_free(spans, n_spans);
        }
    }

    tripi_jb_putc(&jb, '}');
    (void)send_http_json(conn, 200, "OK", jb.buf, jb.len);
    tripi_jb_free(&jb);
    tripi_recall_hits_free(hits, n_hits);
    tripi_json_free(j);
}

static void handle_recall_compress(ServerState *srv, TriPiHttpConn *conn, const HttpReq *req) {
    if (!srv->archive) {
        (void)send_http_error(conn, 503, "Service Unavailable", "tool output archive not initialized");
        return;
    }
    TriPiJson *j = tripi_json_parse(req->body, req->body_len);
    if (!j || j->type != TRIPI_JSON_OBJECT) {
        tripi_json_free(j);
        (void)send_http_error(conn, 400, "Bad Request", "invalid JSON body");
        return;
    }
    const TriPiJson *jt = tripi_json_get(j, "text");
    if (!jt || jt->type != TRIPI_JSON_STRING) {
        tripi_json_free(j);
        (void)send_http_error(conn, 400, "Bad Request", "missing 'text' string field");
        return;
    }
    const char *tool_name = tripi_json_get_str(j, "tool_name", "tool");
    const char *query     = tripi_json_get_str(j, "query", NULL);
    bool ingest_recall    = tripi_json_get_bool(j, "ingest", true);

    TriPiToolCompressResult res;
    int rc = tripi_tool_archive_compress(
        srv->archive,
        ingest_recall ? srv->recall : NULL,
        tripi_engine_tokenizer(srv->eng),
        tripi_engine_pld(srv->eng),
        tool_name, query, jt->v.str.s, jt->v.str.len, &res);
    tripi_json_free(j);

    if (rc != 0) {
        (void)send_http_error(conn, 500, "Internal Server Error", "tool output compression failed");
        return;
    }
    if (ingest_recall && srv->recall && res.ingested_chunks > 0) {
        (void)tripi_recall_store_sync(srv->recall);
    }
    pthread_mutex_lock(&srv->stat_mu);
    srv->recall_compresses++;
    pthread_mutex_unlock(&srv->stat_mu);

    TriPiJsonBuf jb;
    tripi_jb_init(&jb, res.compressed_bytes + 512u);
    tripi_jb_puts(&jb, "{\"archive_id\":");
    tripi_jb_cstr(&jb, res.archive_id);
    tripi_jb_puts(&jb, ",\"tool_name\":");
    tripi_jb_cstr(&jb, res.tool_name);
    tripi_jb_printf(&jb,
        ",\"original_lines\":%d,\"original_bytes\":%zu,\"original_chars\":%zu"
        ",\"compressed_bytes\":%zu,\"was_compressed\":%s,\"ingested_chunks\":%d,\"compressed_text\":",
        res.original_lines, res.original_bytes, res.original_chars,
        res.compressed_bytes, res.was_compressed ? "true" : "false", res.ingested_chunks);
    tripi_jb_str(&jb, res.compressed_text ? res.compressed_text : "", res.compressed_bytes);
    tripi_jb_putc(&jb, '}');
    (void)send_http_json(conn, 200, "OK", jb.buf, jb.len);
    tripi_jb_free(&jb);
    tripi_tool_compress_free(&res);
}

static void handle_recall_range(ServerState *srv, TriPiHttpConn *conn, const HttpReq *req) {
    if (!srv->archive) {
        (void)send_http_error(conn, 503, "Service Unavailable", "tool output archive not initialized");
        return;
    }
    TriPiJson *j = tripi_json_parse(req->body, req->body_len);
    if (!j || j->type != TRIPI_JSON_OBJECT) {
        tripi_json_free(j);
        (void)send_http_error(conn, 400, "Bad Request", "invalid JSON body");
        return;
    }
    const char *archive_id = tripi_json_get_str(j, "archive_id", NULL);
    int32_t start_line     = (int32_t)tripi_json_get_i64(j, "start_line", 1);
    int32_t end_line       = (int32_t)tripi_json_get_i64(j, "end_line", 0);
    if (!archive_id || !archive_id[0]) {
        tripi_json_free(j);
        (void)send_http_error(conn, 400, "Bad Request", "missing 'archive_id' string field");
        return;
    }

    TriPiToolRangeResult res;
    int rc = tripi_tool_archive_range(srv->archive, archive_id, start_line, end_line, &res);
    tripi_json_free(j);

    if (rc == -ENOENT) {
        (void)send_http_error(conn, 404, "Not Found", "archive_id not found or evicted");
        return;
    }
    if (rc != 0) {
        (void)send_http_error(conn, 500, "Internal Server Error", "archive range lookup failed");
        return;
    }

    TriPiJsonBuf jb;
    tripi_jb_init(&jb, res.text_len + 512u);
    tripi_jb_puts(&jb, "{\"archive_id\":");
    tripi_jb_cstr(&jb, res.archive_id);
    tripi_jb_printf(&jb,
        ",\"start_line\":%d,\"end_line\":%d,\"total_lines\":%d"
        ",\"src_byte_start\":%zu,\"src_byte_end\":%zu"
        ",\"src_char_start\":%zu,\"src_char_end\":%zu,\"text\":",
        res.start_line, res.end_line, res.total_lines,
        res.src_byte_start, res.src_byte_end,
        res.src_char_start, res.src_char_end);
    tripi_jb_str(&jb, res.text ? res.text : "", res.text_len);
    tripi_jb_putc(&jb, '}');
    (void)send_http_json(conn, 200, "OK", jb.buf, jb.len);
    tripi_jb_free(&jb);
    tripi_tool_range_free(&res);
}

static void handle_recall_reindex(ServerState *srv, TriPiHttpConn *conn, const HttpReq *req) {
    if (!srv->recall) {
        (void)send_http_error(conn, 503, "Service Unavailable", "recall store not enabled (pass --recall-dir or --index-dir)");
        return;
    }
    TriPiJson *j = NULL;
    if (req->body && req->body_len > 0u) {
        j = tripi_json_parse(req->body, req->body_len);
        if (!j || j->type != TRIPI_JSON_OBJECT) {
            tripi_json_free(j);
            (void)send_http_error(conn, 400, "Bad Request", "invalid JSON body");
            return;
        }
    }
    const char *req_path = j ? tripi_json_get_str(j, "path", NULL) : NULL;
    const char *path = (req_path && req_path[0]) ? req_path : srv->recall_index_dir;
    bool prune     = j ? tripi_json_get_bool(j, "prune", true) : true;
    bool overwrite = j ? tripi_json_get_bool(j, "overwrite", false) : false;
    if (!path || !path[0]) {
        tripi_json_free(j);
        (void)send_http_error(conn, 400, "Bad Request", "missing 'path' field and no --index-dir configured");
        return;
    }

    char path_copy[1024];
    snprintf(path_copy, sizeof(path_copy), "%s", path);
    tripi_json_free(j);

    TriPiRecallIndexStats ist;
    memset(&ist, 0, sizeof(ist));
    int rc = tripi_recall_store_index_path(
        srv->recall, path_copy,
        srv->eng ? tripi_engine_tokenizer(srv->eng) : NULL,
        srv->eng ? tripi_engine_pld(srv->eng) : NULL,
        1200, 200, 1024u * 1024u,
        !overwrite, prune, false, &ist);
    if (rc != 0) {
        (void)send_http_error(conn, 400, "Bad Request", "failed to index path (check path exists)");
        return;
    }

    pthread_mutex_lock(&srv->stat_mu);
    srv->recall_ingests += ist.files_indexed;
    pthread_mutex_unlock(&srv->stat_mu);

    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 512);
    tripi_jb_puts(&jb, "{\"status\":\"ok\",\"path\":");
    tripi_jb_cstr(&jb, path_copy);
    tripi_jb_printf(&jb,
        ",\"files_scanned\":%llu,\"files_indexed\":%llu,\"files_unchanged\":%llu"
        ",\"files_deleted\":%llu,\"files_skipped\":%llu"
        ",\"chunks_indexed\":%llu,\"bytes_indexed\":%llu"
        ",\"total_chunks\":%llu,\"elapsed_ms\":%.2f}",
        (unsigned long long)ist.files_scanned,
        (unsigned long long)ist.files_indexed,
        (unsigned long long)ist.files_unchanged,
        (unsigned long long)ist.files_deleted,
        (unsigned long long)ist.files_skipped,
        (unsigned long long)ist.chunks_indexed,
        (unsigned long long)ist.bytes_indexed,
        (unsigned long long)tripi_recall_store_chunk_count(srv->recall),
        ist.elapsed_ms);
    (void)send_http_json(conn, 200, "OK", jb.buf, jb.len);
    tripi_jb_free(&jb);
}

typedef struct {
    TriPiMmContext   *mm;
    const TriPiJson  *jmsgs;
    int               H;
    TriPiMmPrepared  *mprep;
    char             *err;
    size_t            err_cap;
} MmPrepExclCtx;

static int mm_prepare_excl_fn(void *p) {
    MmPrepExclCtx *c = (MmPrepExclCtx *)p;
    return tripi_mm_prepare_messages(c->mm, c->jmsgs, c->H, c->mprep, c->err, c->err_cap);
}

static int32_t common_token_prefix(const int32_t *a, int32_t na, const int32_t *b, int32_t nb) {
    int32_t n = (na < nb) ? na : nb;
    int32_t i = 0;
    while (i < n && a[i] == b[i]) i++;
    return i;
}

typedef struct {
    const char *model_id;
    const char *model_fp;
    const char *template_id;
    const char *tenant_id;
    const char *conversation_id;
    bool        enable_thinking;
} PrefixTokNamespace;

static void ptok_sha_field(TriPiSha256 *sha, const char *s, size_t len) {
    uint64_t l64 = (uint64_t)len;
    tripi_sha256_update(sha, &l64, sizeof(l64));
    if (s && len > 0u) tripi_sha256_update(sha, s, len);
}

static void ptok_compute_partitioned_sha(const PrefixTokNamespace *ns,
                                         const char *prefix_buf, size_t prefix_str_len,
                                         char out_hex[TRIPI_SHA256_HEX]) {
    TriPiSha256 sha;
    tripi_sha256_init(&sha);
    static const char tag[] = "tripi_ptok_v1";
    tripi_sha256_update(&sha, tag, sizeof(tag) - 1u);
    const char *mid  = (ns && ns->model_id)        ? ns->model_id        : "";
    const char *mfp  = (ns && ns->model_fp)        ? ns->model_fp        : "";
    const char *tid  = (ns && ns->template_id)     ? ns->template_id     : "";
    const char *ten  = (ns && ns->tenant_id)       ? ns->tenant_id       : "";
    const char *cid  = (ns && ns->conversation_id) ? ns->conversation_id : "";
    uint8_t think_b  = (ns && ns->enable_thinking) ? 1u : 0u;
    ptok_sha_field(&sha, mid, strlen(mid));
    ptok_sha_field(&sha, mfp, strlen(mfp));
    ptok_sha_field(&sha, tid, strlen(tid));
    ptok_sha_field(&sha, ten, strlen(ten));
    ptok_sha_field(&sha, cid, strlen(cid));
    tripi_sha256_update(&sha, &think_b, 1u);
    ptok_sha_field(&sha, prefix_buf, prefix_str_len);
    uint8_t digest[TRIPI_SHA256_BYTES];
    tripi_sha256_final(&sha, digest);
    tripi_sha256_hex(digest, out_hex);
}

static int32_t server_prefix_common_len_cached(
    ServerState *srv, const TriPiTokenizer *tok,
    const PrefixTokNamespace *ns,
    const char *prefix_buf, size_t prefix_str_len,
    const int32_t *prompt_ids, int32_t n_prompt
) {
    if (!srv || !tok || !prefix_buf || prefix_str_len == 0 || !prompt_ids || n_prompt <= 0) return 0;
    char sha_hex[TRIPI_SHA256_HEX];
    ptok_compute_partitioned_sha(ns, prefix_buf, prefix_str_len, sha_hex);

    pthread_mutex_lock(&srv->ptok_mu);
    for (int i = 0; i < TRIPI_PTOK_CACHE_SLOTS; i++) {
        PrefixTokEntry *e = &srv->ptok_cache[i];
        if (e->valid && e->text_len == prefix_str_len && strcmp(e->sha_hex, sha_hex) == 0) {
            e->lru_tick = ++srv->ptok_lru_clock;
            srv->ptok_hits++;
            int32_t match = common_token_prefix(e->ids, e->n_ids, prompt_ids, n_prompt);
            pthread_mutex_unlock(&srv->ptok_mu);
            return match;
        }
    }
    srv->ptok_misses++;
    pthread_mutex_unlock(&srv->ptok_mu);

    int32_t *p_ids = NULL;
    int32_t np = tripi_tok_encode(tok, prefix_buf, prefix_str_len, -1, true, &p_ids);
    if (np <= 0 || !p_ids) {
        free(p_ids);
        return 0;
    }
    /* Exact token-ID common prefix guards against BPE merges crossing the boundary! */
    int32_t match = common_token_prefix(p_ids, np, prompt_ids, n_prompt);

    pthread_mutex_lock(&srv->ptok_mu);
    int dup = -1, slot = -1;
    uint64_t oldest = UINT64_MAX;
    for (int i = 0; i < TRIPI_PTOK_CACHE_SLOTS; i++) {
        PrefixTokEntry *e = &srv->ptok_cache[i];
        if (e->valid && e->text_len == prefix_str_len && strcmp(e->sha_hex, sha_hex) == 0) {
            dup = i;
            break;
        }
        if (!e->valid) {
            slot = i;
            oldest = 0;
        } else if (slot < 0 || e->lru_tick < oldest) {
            if (oldest != 0) {
                oldest = e->lru_tick;
                slot = i;
            }
        }
    }
    if (dup >= 0) {
        srv->ptok_cache[dup].lru_tick = ++srv->ptok_lru_clock;
        free(p_ids);
    } else if (slot >= 0) {
        PrefixTokEntry *e = &srv->ptok_cache[slot];
        free(e->ids);
        e->valid    = true;
        e->text_len = prefix_str_len;
        e->ids      = p_ids;
        e->n_ids    = np;
        e->lru_tick = ++srv->ptok_lru_clock;
        memcpy(e->sha_hex, sha_hex, sizeof(e->sha_hex));
    } else {
        free(p_ids);
    }
    pthread_mutex_unlock(&srv->ptok_mu);
    return match;
}

static void handle_images_generations(ServerState *srv, TriPiHttpConn *conn, const HttpReq *req) {
    if (!srv->is_anima && !srv->is_ideogram4) {
        (void)send_http_error(conn, 400, "Bad Request", "loaded model does not support /v1/images/generations");
        return;
    }
    TriPiJson *body = tripi_json_parse(req->body, req->body_len);
    if (!body || body->type != TRIPI_JSON_OBJECT) {
        tripi_json_free(body);
        (void)send_http_error(conn, 400, "Bad Request", "invalid JSON request body");
        return;
    }

    const char *prompt = tripi_json_get_str(body, "prompt", NULL);
    if (!prompt || !prompt[0]) {
        tripi_json_free(body);
        (void)send_http_error_param(conn, 400, "Bad Request", "prompt", "missing or empty 'prompt' string");
        return;
    }

    const char *resp_fmt = tripi_json_get_str(body, "response_format", "b64_json");
    if (resp_fmt && strcmp(resp_fmt, "b64_json") != 0) {
        tripi_json_free(body);
        (void)send_http_error_param(conn, 400, "Bad Request", "response_format", "only response_format='b64_json' is supported");
        return;
    }

    TriPiAnimaGenConfig gcfg = srv->anima_default_cfg;
    gcfg.prompt = prompt;
    const char *neg = tripi_json_get_str(body, "negative_prompt", NULL);
    if (neg) gcfg.negative_prompt = neg;

    const char *size_s = tripi_json_get_str(body, "size", NULL);
    if (size_s && size_s[0]) {
        int sw = 0, sh = 0;
        if (sscanf(size_s, "%dx%d", &sw, &sh) == 2) {
            gcfg.width = sw;
            gcfg.height = sh;
        } else {
            tripi_json_free(body);
            (void)send_http_error_param(conn, 400, "Bad Request", "size", "invalid 'size' format (expected WxH)");
            return;
        }
    }
    int64_t jw = tripi_json_get_i64(body, "width", 0);
    int64_t jh = tripi_json_get_i64(body, "height", 0);
    if (jw > 0) gcfg.width = (int)jw;
    if (jh > 0) gcfg.height = (int)jh;

    if (gcfg.width < 16 || gcfg.height < 16 || gcfg.width > 2048 || gcfg.height > 2048 ||
        (gcfg.width % 16) != 0 || (gcfg.height % 16) != 0) {
        tripi_json_free(body);
        (void)send_http_error_param(conn, 400, "Bad Request", "size", "width and height must be in [16, 2048] and divisible by 16");
        return;
    }

    int64_t jsteps = tripi_json_get_i64(body, "steps", 0);
    if (jsteps <= 0) jsteps = tripi_json_get_i64(body, "num_inference_steps", 0);
    if (jsteps > 0) gcfg.steps = (int)jsteps;
    if (gcfg.steps < 1 || gcfg.steps > 100) {
        tripi_json_free(body);
        (void)send_http_error_param(conn, 400, "Bad Request", "steps", "steps must be in [1, 100]");
        return;
    }

    if (tripi_json_get(body, "cfg_scale")) gcfg.cfg_scale = (float)tripi_json_get_num(body, "cfg_scale", gcfg.cfg_scale);
    else if (tripi_json_get(body, "cfg")) gcfg.cfg_scale = (float)tripi_json_get_num(body, "cfg", gcfg.cfg_scale);
    else if (tripi_json_get(body, "guidance_scale")) gcfg.cfg_scale = (float)tripi_json_get_num(body, "guidance_scale", gcfg.cfg_scale);

    if (tripi_json_get(body, "shift")) gcfg.shift = (float)tripi_json_get_num(body, "shift", gcfg.shift);
    if (tripi_json_get(body, "seed")) gcfg.seed = (uint64_t)tripi_json_get_i64(body, "seed", (int64_t)gcfg.seed);
    if (tripi_json_get(body, "teacache")) gcfg.teacache_thresh = (float)tripi_json_get_num(body, "teacache", gcfg.teacache_thresh);
    if (tripi_json_get(body, "vae_tiling")) gcfg.vae_tiling = tripi_json_get_bool(body, "vae_tiling", gcfg.vae_tiling);

    const char *sm = tripi_json_get_str(body, "sampler", NULL);
    if (sm) {
        if (strcmp(sm, "dpmpp2m") == 0 || strcmp(sm, "dpmpp_2m") == 0) gcfg.sampler = TRIPI_ANIMA_SAMPLER_DPMPP2M;
        else if (strcmp(sm, "euler") == 0) gcfg.sampler = TRIPI_ANIMA_SAMPLER_EULER;
    }
    bool inc_stats = tripi_json_get_bool(body, "include_tripi_stats", srv->default_include_stats);

    uint8_t *png_buf = NULL;
    size_t png_len = 0;
    TriPiAnimaStats ast;
    TriPiIdeogram4Stats i4st;
    memset(&ast, 0, sizeof(ast));
    memset(&i4st, 0, sizeof(i4st));
    char err[256] = {0};
    int rc = -1;

    if (srv->is_ideogram4) {
        TriPiIdeogram4GenConfig i4g = srv->i4_default_cfg;
        i4g.width  = gcfg.width;
        i4g.height = gcfg.height;
        if (jsteps > 0) i4g.num_steps = (int)jsteps;
        if (tripi_json_get(body, "cfg_scale") || tripi_json_get(body, "cfg") ||
            tripi_json_get(body, "guidance_scale")) {
            i4g.guidance_scale = gcfg.cfg_scale;
        }
        if (tripi_json_get(body, "seed")) i4g.seed = gcfg.seed;
        if (tripi_json_get(body, "teacache")) i4g.teacache_thresh = gcfg.teacache_thresh;

        pthread_mutex_lock(&srv->anima_mu);
        rc = tripi_i4_generate_png(srv->anima_dir, prompt, &i4g, &png_buf, &png_len, &i4st, err, sizeof(err));
        pthread_mutex_unlock(&srv->anima_mu);
    } else {
        pthread_mutex_lock(&srv->anima_mu);
        rc = tripi_anima_generate_png(srv->anima_dir, &gcfg, &png_buf, &png_len, &ast, err, sizeof(err));
        pthread_mutex_unlock(&srv->anima_mu);
    }

    tripi_json_free(body);

    if (rc != 0 || !png_buf || png_len == 0) {
        free(png_buf);
        pthread_mutex_lock(&srv->stat_mu);
        srv->req_err++;
        pthread_mutex_unlock(&srv->stat_mu);
        if (rc == TRIPI_I4_ERR_UNSUPPORTED) {
            (void)send_http_error(conn, 501, "Not Implemented", err[0] ? err : "required image conditioning assets unavailable");
        } else {
            (void)send_http_error(conn, 500, "Internal Server Error", err[0] ? err : "image generation failed");
        }
        return;
    }

    size_t b64_len = 0;
    char *b64 = tripi_base64_encode(png_buf, png_len, &b64_len);
    free(png_buf);
    if (!b64) {
        (void)send_http_error(conn, 500, "Internal Server Error", "OOM encoding base64 PNG");
        return;
    }

    TriPiJsonBuf jb;
    tripi_jb_init(&jb, b64_len + 512u);
    tripi_jb_printf(&jb, "{\"created\":%ld,\"data\":[{\"b64_json\":\"", (long)time(NULL));
    tripi_jb_raw(&jb, b64, b64_len);
    tripi_jb_puts(&jb, "\"}]");
    if (inc_stats) {
        if (srv->is_ideogram4) {
            tripi_jb_printf(&jb,
                ",\"tripi_stats\":{\"backend\":\"ideogram4\",\"width\":%d,\"height\":%d,\"steps_executed\":%d"
                ",\"teacache_skipped\":%d,\"dit_total_ms\":%.2f,\"dit_step_avg_ms\":%.2f"
                ",\"vae_decode_ms\":%.2f,\"png_encode_ms\":%.2f,\"total_ms\":%.2f}",
                gcfg.width, gcfg.height, i4st.steps_executed, i4st.teacache_skipped_steps,
                i4st.dit_total_ms, i4st.dit_step_avg_ms, i4st.vae_decode_ms,
                i4st.png_encode_ms, i4st.total_ms);
        } else {
            tripi_jb_printf(&jb,
                ",\"tripi_stats\":{\"backend\":\"anima\",\"width\":%d,\"height\":%d,\"steps_executed\":%d"
                ",\"teacache_skipped\":%d,\"text_encode_ms\":%.2f,\"dit_total_ms\":%.2f"
                ",\"dit_step_avg_ms\":%.2f,\"vae_decode_ms\":%.2f,\"total_ms\":%.2f"
                ",\"npu_jobs\":%llu,\"npu_fallbacks\":%llu,\"gpu_dispatches\":%llu}",
                gcfg.width, gcfg.height, ast.steps_executed, ast.teacache_skipped_steps,
                ast.text_encode_ms, ast.dit_total_ms, ast.dit_step_avg_ms,
                ast.vae_decode_ms, ast.total_ms,
                (unsigned long long)ast.npu_jobs, (unsigned long long)ast.npu_fallbacks,
                (unsigned long long)ast.gpu_dispatches);
        }
    }
    tripi_jb_puts(&jb, "}");
    free(b64);

    pthread_mutex_lock(&srv->stat_mu);
    srv->req_ok++;
    pthread_mutex_unlock(&srv->stat_mu);

    (void)send_http_json(conn, 200, "OK", jb.buf, jb.len);
    tripi_jb_free(&jb);
}

typedef struct {
    ServerState          *srv;
    const TriPiJson      *jmsgs;
    TriPiJson            *last_user_jc;
    const TriPiJson      *jtools;
    const TriPiJson      *jtool_choice;
    const TriPiJson      *jresponse_format;
    bool                  use_tool_prompt;
    TriPiToolRoute        route;
    const char           *tmpl;
    bool                  enable_think;
    const TriPiTokenizer *tok;
    int32_t               asst_prefill_toks;
} UnifiedRecallCountCtx;

static char *server_render_jmsgs_once(const UnifiedRecallCountCtx *c, size_t *out_len) {
    char *pbuf = NULL;
    size_t plen = 0;
    if (c->use_tool_prompt) {
        if (c->route.shell == TRIPI_TOOL_SHELL_GLIMMER) {
            pbuf = tripi_tools_render_glimmer(c->jmsgs, c->jtools, c->jtool_choice, c->jresponse_format,
                                              c->route.effort, NULL, true, 0, &plen);
        } else if (c->route.shell == TRIPI_TOOL_SHELL_QWEN4) {
            pbuf = tripi_tools_render_qwen4(c->jmsgs, c->jtools, c->jtool_choice, c->route.format,
                                            c->route.effort, true, 0, &plen);
        } else if (c->route.shell == TRIPI_TOOL_SHELL_CHATML) {
            pbuf = tripi_tools_render_json_chatml(c->jmsgs, c->jtools, c->jtool_choice, c->enable_think,
                                                  true, 0, &plen);
        } else {
            pbuf = tripi_tools_render_qwen35(c->jmsgs, c->jtools, c->jtool_choice,
                                             c->enable_think, true, 0, &plen);
        }
        if (c->jresponse_format && c->route.shell != TRIPI_TOOL_SHELL_GLIMMER && pbuf) {
            pbuf = tripi_tools_apply_response_format(pbuf, &plen, c->jresponse_format);
        }
    } else {
        size_t nm = c->jmsgs->v.arr.len;
        TriPiChatMessage *msgs = (TriPiChatMessage *)calloc(nm + 2u, sizeof(TriPiChatMessage));
        if (!msgs) return NULL;
        int out_nm = 0;
        for (size_t i = 0; i < nm; i++) {
            const TriPiJson *m = c->jmsgs->v.arr.items[i];
            if (!m || m->type != TRIPI_JSON_OBJECT) continue;
            const char *role = tripi_json_get_str(m, "role", "user");
            const TriPiJson *jc = tripi_json_get(m, "content");
            const char *content = (jc && jc->type == TRIPI_JSON_STRING) ? jc->v.str.s : "";
            msgs[out_nm].role    = role;
            msgs[out_nm].content = content;
            out_nm++;
        }
        pbuf = tripi_chat_render(c->srv->info.arch, c->tmpl, msgs, out_nm, c->enable_think, &plen);
        free(msgs);
        if (c->jresponse_format && pbuf) {
            pbuf = tripi_tools_apply_response_format(pbuf, &plen, c->jresponse_format);
        }
    }
    if (out_len) *out_len = plen;
    return pbuf;
}

static int32_t unified_recall_count_toks(const char *merged_user, size_t merged_len, void *vctx) {
    UnifiedRecallCountCtx *c = (UnifiedRecallCountCtx *)vctx;
    char  *saved_s   = c->last_user_jc->v.str.s;
    size_t saved_len = c->last_user_jc->v.str.len;
    c->last_user_jc->v.str.s   = (char *)merged_user;
    c->last_user_jc->v.str.len = merged_len;
    size_t plen = 0;
    char *pbuf = server_render_jmsgs_once(c, &plen);
    c->last_user_jc->v.str.s   = saved_s;
    c->last_user_jc->v.str.len = saved_len;
    if (!pbuf) return -1;
    int32_t *ids = NULL;
    int32_t nt = tripi_tok_encode(c->tok, pbuf, plen, -1, true, &ids);
    free(ids);
    free(pbuf);
    if (nt <= 0) return -1;
    return nt + c->asst_prefill_toks;
}

static TriPiJson *find_last_user_string_content(const TriPiJson *jmsgs) {
    if (!jmsgs || jmsgs->type != TRIPI_JSON_ARRAY) return NULL;
    TriPiJson *found = NULL;
    for (size_t i = 0; i < jmsgs->v.arr.len; i++) {
        const TriPiJson *m = jmsgs->v.arr.items[i];
        if (!m || m->type != TRIPI_JSON_OBJECT) continue;
        const char *role = tripi_json_get_str(m, "role", "");
        if (strcmp(role, "user") != 0) continue;
        const TriPiJson *jc = tripi_json_get(m, "content");
        if (jc && jc->type == TRIPI_JSON_STRING && jc->v.str.len > 0u) {
            found = (TriPiJson *)jc;
        }
    }
    return found;
}

static void server_prepare_recall_for_json_msgs(
    ServerState *srv,
    const TriPiJson *jmsgs,
    const TriPiJson *jtools,
    const TriPiJson *jtool_choice,
    const TriPiJson *jresponse_format,
    bool use_tool_prompt,
    const TriPiToolRoute *route,
    const char *tmpl,
    bool enable_think,
    int32_t max_new,
    int32_t asst_prefill_toks,
    bool auto_triggered,
    TriPiJson **out_target_jc,
    ServerRecallInjectResult *out
) {
    memset(out, 0, sizeof(*out));
    if (out_target_jc) *out_target_jc = NULL;
    if (!srv || !srv->recall || !jmsgs) return;

    TriPiJson *last_jc = find_last_user_string_content(jmsgs);
    if (!last_jc || !last_jc->v.str.s || last_jc->v.str.len == 0u) return;

    out->attempted = true;
    const TriPiTokenizer *rtok = tripi_engine_tokenizer(srv->eng);
    UnifiedRecallCountCtx rctx;
    memset(&rctx, 0, sizeof(rctx));
    rctx.srv               = srv;
    rctx.jmsgs             = jmsgs;
    rctx.last_user_jc      = last_jc;
    rctx.jtools            = jtools;
    rctx.jtool_choice      = jtool_choice;
    rctx.jresponse_format  = jresponse_format;
    rctx.use_tool_prompt   = use_tool_prompt;
    if (route) rctx.route  = *route;
    rctx.tmpl              = tmpl;
    rctx.enable_think      = enable_think;
    rctx.tok               = rtok;
    rctx.asst_prefill_toks = asst_prefill_toks;

    int32_t base_toks = rtok ? unified_recall_count_toks(last_jc->v.str.s, last_jc->v.str.len, &rctx) : 0;
    int32_t max_prompt_toks = 0;
    size_t  dyn_max_chars = 0;
    int32_t avail_toks = tripi_recall_compute_budget(
        srv->info.tmax, srv->info.effective_context_window,
        base_toks, max_new, &max_prompt_toks, &dyn_max_chars);
    if (avail_toks <= 0 || dyn_max_chars == 0u) return;

    TriPiRecallHit *hits = NULL;
    int nh = 0;
    double qt0 = tripi_mono_sec();
    int qrc = tripi_recall_store_query(srv->recall, last_jc->v.str.s, last_jc->v.str.len,
                                       srv->recall_top_k, true, &hits, &nh);
    out->query_ms = (tripi_mono_sec() - qt0) * 1e3;
    pthread_mutex_lock(&srv->stat_mu);
    srv->recall_queries++;
    pthread_mutex_unlock(&srv->stat_mu);

    if (qrc != 0 || nh <= 0) {
        tripi_recall_hits_free(hits, nh);
        if (auto_triggered) {
            pthread_mutex_lock(&srv->stat_mu);
            srv->recall_auto_skips++;
            pthread_mutex_unlock(&srv->stat_mu);
        }
        return;
    }

    out->top_score = hits[0].relevance_score;
    double eff_min_score = srv->recall_min_score_explicit
                         ? srv->recall_min_score
                         : (auto_triggered ? TRIPI_RECALL_DEFAULT_MIN_SCORE : 0.0);
    if (eff_min_score > 0.0 && out->top_score < eff_min_score) {
        tripi_recall_hits_free(hits, nh);
        if (auto_triggered) {
            pthread_mutex_lock(&srv->stat_mu);
            srv->recall_auto_skips++;
            pthread_mutex_unlock(&srv->stat_mu);
        }
        return;
    }

    if (tripi_recall_pack_user_turn_ex(
            srv->recall, last_jc->v.str.s, last_jc->v.str.len,
            hits, nh, dyn_max_chars, max_prompt_toks,
            unified_recall_count_toks, &rctx, false,
            &out->merged_user, &out->merged_len,
            out->sources_csv, sizeof(out->sources_csv)) == 0 && out->merged_user) {
        out->injected = true;
        if (out_target_jc) *out_target_jc = last_jc;
        if (auto_triggered) {
            pthread_mutex_lock(&srv->stat_mu);
            srv->recall_auto_injects++;
            pthread_mutex_unlock(&srv->stat_mu);
        }
    } else if (auto_triggered) {
        pthread_mutex_lock(&srv->stat_mu);
        srv->recall_auto_skips++;
        pthread_mutex_unlock(&srv->stat_mu);
    }
    tripi_recall_hits_free(hits, nh);
}

static void handle_completions(ServerState *srv, TriPiHttpConn *conn, const HttpReq *req, bool is_chat) {
    if (srv->is_anima || srv->is_ideogram4) {
        (void)send_http_error(conn, 400, "Bad Request", "loaded model is text-to-image; use POST /v1/images/generations");
        return;
    }
    TriPiJson *j = tripi_json_parse(req->body, req->body_len);
    if (!j || j->type != TRIPI_JSON_OBJECT) {
        tripi_json_free(j);
        (void)send_http_error(conn, 400, "Bad Request", "invalid JSON request body");
        return;
    }

    const char *req_model = tripi_json_get_str(j, "model", NULL);
    if (req_model && req_model[0] && strcmp(req_model, srv->model_name) != 0) {
        tripi_json_free(j);
        (void)send_http_error_param(conn, 400, "Bad Request", "model", "requested model does not match served model");
        return;
    }
    const TriPiJson *jn = tripi_json_get(j, "n");
    if (jn && jn->type != TRIPI_JSON_NULL && (jn->type != TRIPI_JSON_NUMBER || jn->v.num != 1.0)) {
        tripi_json_free(j);
        (void)send_http_error_param(conn, 400, "Bad Request", "n", "only n=1 is supported");
        return;
    }
    const TriPiJson *jlp = tripi_json_get(j, "logprobs");
    if (jlp && ((jlp->type == TRIPI_JSON_BOOL && jlp->v.b) ||
                (jlp->type == TRIPI_JSON_NUMBER && jlp->v.num != 0.0))) {
        tripi_json_free(j);
        (void)send_http_error_param(conn, 400, "Bad Request", "logprobs", "logprobs is not supported");
        return;
    }
    const TriPiJson *jlb = tripi_json_get(j, "logit_bias");
    if (jlb && jlb->type == TRIPI_JSON_OBJECT && jlb->v.obj.len > 0) {
        tripi_json_free(j);
        (void)send_http_error_param(conn, 400, "Bad Request", "logit_bias", "logit_bias is not supported");
        return;
    }
    const TriPiJson *jpp = tripi_json_get(j, "presence_penalty");
    if (jpp && jpp->type != TRIPI_JSON_NULL && (jpp->type != TRIPI_JSON_NUMBER || jpp->v.num != 0.0)) {
        tripi_json_free(j);
        (void)send_http_error_param(conn, 400, "Bad Request", "presence_penalty", "non-zero presence_penalty is not supported");
        return;
    }
    const TriPiJson *jfp = tripi_json_get(j, "frequency_penalty");
    if (jfp && jfp->type != TRIPI_JSON_NULL && (jfp->type != TRIPI_JSON_NUMBER || jfp->v.num != 0.0)) {
        tripi_json_free(j);
        (void)send_http_error_param(conn, 400, "Bad Request", "frequency_penalty", "non-zero frequency_penalty is not supported");
        return;
    }
    const TriPiJson *jmod = tripi_json_get(j, "modalities");
    if (jmod && jmod->type != TRIPI_JSON_NULL) {
        tripi_json_free(j);
        (void)send_http_error_param(conn, 400, "Bad Request", "modalities", "modalities is not supported");
        return;
    }
    const TriPiJson *jaud = tripi_json_get(j, "audio");
    if (jaud && jaud->type != TRIPI_JSON_NULL) {
        tripi_json_free(j);
        (void)send_http_error_param(conn, 400, "Bad Request", "audio", "audio is not supported");
        return;
    }
    const TriPiJson *jpred = tripi_json_get(j, "prediction");
    if (jpred && jpred->type != TRIPI_JSON_NULL) {
        tripi_json_free(j);
        (void)send_http_error_param(conn, 400, "Bad Request", "prediction", "prediction is not supported");
        return;
    }
    const TriPiJson *jbo = tripi_json_get(j, "best_of");
    if (jbo && jbo->type != TRIPI_JSON_NULL) {
        tripi_json_free(j);
        (void)send_http_error_param(conn, 400, "Bad Request", "best_of", "best_of is not supported");
        return;
    }
    const TriPiJson *jecho = tripi_json_get(j, "echo");
    if (jecho && jecho->type == TRIPI_JSON_BOOL && jecho->v.b) {
        tripi_json_free(j);
        (void)send_http_error_param(conn, 400, "Bad Request", "echo", "echo is not supported");
        return;
    }
    const TriPiJson *jsfx = tripi_json_get(j, "suffix");
    if (jsfx && jsfx->type == TRIPI_JSON_STRING && jsfx->v.str.len > 0) {
        tripi_json_free(j);
        (void)send_http_error_param(conn, 400, "Bad Request", "suffix", "suffix is not supported");
        return;
    }

    TriPiGenParams gp = srv->default_gp;
    {
        int64_t ctx_cap = (srv->info.tmax > 0) ? (int64_t)srv->info.tmax : (int64_t)1048576;
        int64_t hard_cap = (int64_t)INT_MAX - 64;
        if (ctx_cap > hard_cap) ctx_cap = hard_cap;
        const TriPiJson *jmt = tripi_json_get(j, "max_tokens");
        const TriPiJson *jmct = tripi_json_get(j, "max_completion_tokens");
        const TriPiJson *jlim = (jmt && jmt->type != TRIPI_JSON_NULL) ? jmt
                              : ((jmct && jmct->type != TRIPI_JSON_NULL) ? jmct : NULL);
        const char *lim_param = (jmt && jmt->type != TRIPI_JSON_NULL) ? "max_tokens" : "max_completion_tokens";
        if (jlim) {
            if (jlim->type != TRIPI_JSON_NUMBER || !isfinite(jlim->v.num) ||
                jlim->v.num < 1.0 || jlim->v.num > (double)ctx_cap ||
                floor(jlim->v.num) != jlim->v.num) {
                tripi_json_free(j);
                (void)send_http_error_param(conn, 400, "Bad Request", lim_param,
                                            "token limit must be an integer between 1 and model max context");
                return;
            }
            gp.max_new = (int)(int64_t)jlim->v.num;
        }
    }
    gp.temperature    = (float)tripi_json_get_num(j, "temperature", gp.temperature);
    gp.top_k          = (int)tripi_json_get_i64(j, "top_k", gp.top_k);
    gp.top_p          = (float)tripi_json_get_num(j, "top_p", gp.top_p);
    gp.repeat_penalty = (float)tripi_json_get_num(j, "repeat_penalty", gp.repeat_penalty);
    if (tripi_json_get(j, "seed")) gp.seed = (uint64_t)tripi_json_get_i64(j, "seed", (int64_t)gp.seed);
    bool stream        = tripi_json_get_bool(j, "stream", false);
    bool enable_think  = tripi_json_get_bool(j, "enable_thinking", false);
    const TriPiJson *jctk = tripi_json_get(j, "chat_template_kwargs");
    if (jctk && jctk->type == TRIPI_JSON_OBJECT && tripi_json_get(jctk, "enable_thinking")) {
        enable_think = tripi_json_get_bool(jctk, "enable_thinking", enable_think);
    }
    bool enable_think_explicit =
        tripi_json_get(j, "enable_thinking") != NULL ||
        (jctk && jctk->type == TRIPI_JSON_OBJECT && tripi_json_get(jctk, "enable_thinking") != NULL);
    bool include_usage = true;
    const TriPiJson *jso = tripi_json_get(j, "stream_options");
    if (jso && jso->type == TRIPI_JSON_OBJECT && tripi_json_get(jso, "include_usage")) {
        include_usage = tripi_json_get_bool(jso, "include_usage", true);
    }
    const TriPiJson *jtools       = tripi_json_get(j, "tools");
    const TriPiJson *jtool_choice = tripi_json_get(j, "tool_choice");
    const TriPiJson *jresponse_format = tripi_json_get(j, "response_format");
    const char *asst_prefill = NULL;
    size_t asst_prefill_len = 0;
    if (is_chat) {
        const TriPiJson *jap = tripi_json_get(j, "assistant_prefill");
        if (jap && jap->type != TRIPI_JSON_NULL) {
            if (jap->type != TRIPI_JSON_STRING) {
                tripi_json_free(j);
                (void)send_http_error_param(conn, 400, "Bad Request", "assistant_prefill",
                                            "assistant_prefill must be a string");
                return;
            }
            asst_prefill     = jap->v.str.s;
            asst_prefill_len = jap->v.str.len;
        }
    }
    bool parallel_tools           = tripi_json_get_bool(j, "parallel_tool_calls", true);
    int  max_tool_calls           = parallel_tools ? 0 : 1;
    bool has_tools                = (jtools && jtools->type == TRIPI_JSON_ARRAY && jtools->v.arr.len > 0);
    bool tool_choice_none         = (jtool_choice && jtool_choice->type == TRIPI_JSON_STRING &&
                                     jtool_choice->v.str.s && strcmp(jtool_choice->v.str.s, "none") == 0);
    bool parse_tools              = (is_chat && has_tools && !tool_choice_none);
    const TriPiJson *juse_rec = tripi_json_get(j, "use_recall");
    bool use_recall_explicit  = (juse_rec && juse_rec->type == TRIPI_JSON_BOOL);
    bool use_recall           = use_recall_explicit ? juse_rec->v.b : (srv->recall_auto && srv->recall != NULL);
    bool recall_auto_trig     = (!use_recall_explicit && use_recall);
    bool include_stats = tripi_json_get_bool(j, "include_tripi_stats", srv->default_include_stats);
    bool pin_ckpt      = tripi_json_get_bool(j, "pin_prefix", false);
    const char *conv_id = "";
    size_t conv_id_len = 0;
    const TriPiJson *jconv = tripi_json_get(j, "conversation_id");
    if (jconv && jconv->type != TRIPI_JSON_NULL && !json_str_clean(jconv, &conv_id, &conv_id_len)) {
        tripi_json_free(j);
        (void)send_http_error_param(conn, 400, "Bad Request", "conversation_id",
                                    "conversation_id must be a string without embedded NUL bytes");
        return;
    }
    const char *tenant_js = "";
    size_t tenant_js_len = 0;
    const TriPiJson *jten = tripi_json_get(j, "tenant_id");
    if (jten && jten->type != TRIPI_JSON_NULL && !json_str_clean(jten, &tenant_js, &tenant_js_len)) {
        tripi_json_free(j);
        (void)send_http_error_param(conn, 400, "Bad Request", "tenant_id",
                                    "tenant_id must be a string without embedded NUL bytes");
        return;
    }

    /* Resolve tenant & conversation bounds up front (fail closed on truncated header / NUL) */
    char eff_tenant[64];
    if (resolve_http_tenant_id(req, tenant_js, tenant_js_len, eff_tenant, sizeof(eff_tenant)) != 0) {
        tripi_json_free(j);
        (void)send_http_error_param(conn, 400, "Bad Request", "tenant_id",
                                    "tenant_id exceeds maximum length of 63 bytes");
        return;
    }
    if (conv_id_len >= sizeof(((TriPiPrefixIdentity *)0)->conversation_id)) {
        tripi_json_free(j);
        (void)send_http_error_param(conn, 400, "Bad Request", "conversation_id",
                                    "conversation_id exceeds maximum length of 127 bytes");
        return;
    }

    /* Optional Tier 2 #8 MKKV v1/v2 page payload (inline base64 or resident page handle).
     * Resident cache ref acquisition is intentionally deferred until after prompt rendering
     * and validation so no early error exit can leak a pinned cache reference (Codex R18 P1-02). */
    uint8_t *mkkv_blob = NULL;
    TriPiMkkvCacheEntry *mkkv_ref = NULL;
    size_t   mkkv_len  = 0;
    int32_t  mkkv_pos_offset = 0;
    uint32_t mkkv_n_tokens   = 0;
    const char *mkkv_handle_str = NULL;
    const TriPiJson *jmkkv   = tripi_json_get(j, "mongrel_kv_v2_b64");
    const TriPiJson *jhandle = tripi_json_get(j, "mongrel_kv_page_handle");
    bool has_jmkkv   = (jmkkv && jmkkv->type != TRIPI_JSON_NULL);
    bool has_jhandle = (jhandle && jhandle->type != TRIPI_JSON_NULL);
    if (has_jmkkv && has_jhandle) {
        tripi_json_free(j);
        (void)send_http_error_param(conn, 400, "Bad Request", "mongrel_kv_page_handle",
                                    "cannot specify both mongrel_kv_v2_b64 and mongrel_kv_page_handle");
        return;
    }
    if (has_jmkkv || has_jhandle) {
        if (srv->info.family != TRIPI_FAMILY_GEMMA4 || srv->info.global_kv_ring <= 0) {
            tripi_json_free(j);
            (void)send_http_error_param(conn, 400, "Bad Request",
                                        has_jhandle ? "mongrel_kv_page_handle" : "mongrel_kv_v2_b64",
                                        "server does not support mongrel_kv_v2 injection on this model");
            return;
        }
        const TriPiJson *jpoff = tripi_json_get(j, "mongrel_kv_pos_offset");
        if (jpoff && jpoff->type != TRIPI_JSON_NULL) {
            if (jpoff->type != TRIPI_JSON_NUMBER || !isfinite(jpoff->v.num) ||
                jpoff->v.num < 0.0 || jpoff->v.num > 1e9 ||
                (double)(int32_t)jpoff->v.num != jpoff->v.num) {
                tripi_json_free(j);
                (void)send_http_error_param(conn, 400, "Bad Request", "mongrel_kv_pos_offset",
                                            "mongrel_kv_pos_offset must be a non-negative integer");
                return;
            }
            mkkv_pos_offset = (int32_t)jpoff->v.num;
        }
    }
    if (has_jhandle) {
        size_t hlen = 0;
        if (!srv->mkkv_cache || !json_str_clean(jhandle, &mkkv_handle_str, &hlen) ||
            !tripi_mkkv_cache_handle_valid(mkkv_handle_str)) {
            tripi_json_free(j);
            (void)send_http_error_param(conn, 400, "Bad Request", "mongrel_kv_page_handle",
                                        "invalid mongrel_kv_page_handle");
            return;
        }
    } else if (has_jmkkv) {
        if (jmkkv->type != TRIPI_JSON_STRING || !jmkkv->v.str.s || jmkkv->v.str.len == 0) {
            tripi_json_free(j);
            (void)send_http_error_param(conn, 400, "Bad Request", "mongrel_kv_v2_b64",
                                        "mongrel_kv_v2_b64 must be a non-empty base64 string");
            return;
        }
        if (tripi_base64_decode(jmkkv->v.str.s, jmkkv->v.str.len, &mkkv_blob, &mkkv_len) != 0) {
            free(mkkv_blob);
            tripi_json_free(j);
            (void)send_http_error_param(conn, 400, "Bad Request", "mongrel_kv_v2_b64",
                                        "invalid base64 payload in mongrel_kv_v2_b64");
            return;
        }
        TriPiMkkvParsed mp;
        char merr[256] = {0};
        const TriPiGemma4Runner *g4r = tripi_engine_gemma4_runner(srv->eng);
        if (tripi_mkkv_parse(mkkv_blob, mkkv_len, &mp, merr, sizeof(merr)) != 0 ||
            tripi_mkkv_validate_numeric_at_offset(
                &mp, mkkv_pos_offset,
                tripi_gemma4_global_rope_dim(g4r),
                tripi_gemma4_rope_theta_global(g4r),
                merr, sizeof(merr)) != 0) {
            free(mkkv_blob);
            tripi_json_free(j);
            (void)send_http_error_param(conn, 400, "Bad Request", "mongrel_kv_v2_b64",
                                        merr[0] ? merr : "invalid MKKV v1/v2 payload");
            return;
        }
        mkkv_n_tokens = mp.n_tokens;
    }
    const bool has_mkkv = (has_jhandle || mkkv_blob != NULL);

    /* Optional Tier 2 #10 per-request tenant-isolated literal_hints for L2 PLD speculation */
    int32_t *hint_ids = NULL;
    int32_t  hint_len = 0;
    const TriPiJson *jhints = tripi_json_get(j, "literal_hints");
    if (jhints && jhints->type != TRIPI_JSON_NULL) {
        if (jhints->type != TRIPI_JSON_ARRAY) {
            free(mkkv_blob);
            tripi_json_free(j);
            (void)send_http_error_param(conn, 400, "Bad Request", "literal_hints",
                                        "literal_hints must be an array of strings");
            return;
        }
        if (jhints->v.arr.len > 64u) {
            free(mkkv_blob);
            tripi_json_free(j);
            (void)send_http_error_param(conn, 400, "Bad Request", "literal_hints",
                                        "literal_hints exceeds maximum of 64 entries");
            return;
        }
        for (size_t i = 0; i < jhints->v.arr.len; i++) {
            const TriPiJson *it = jhints->v.arr.items[i];
            if (!it || it->type != TRIPI_JSON_STRING || !it->v.str.s) {
                free(hint_ids);
                free(mkkv_blob);
                tripi_json_free(j);
                (void)send_http_error_param(conn, 400, "Bad Request", "literal_hints",
                                            "every literal_hints entry must be a string");
                return;
            }
            if (it->v.str.len > 256u) {
                free(hint_ids);
                free(mkkv_blob);
                tripi_json_free(j);
                (void)send_http_error_param(conn, 400, "Bad Request", "literal_hints",
                                            "literal_hints entry exceeds maximum length of 256 bytes");
                return;
            }
        }
        const TriPiTokenizer *htok = tripi_engine_tokenizer(srv->eng);
        if (htok && jhints->v.arr.len > 0) {
            const int32_t max_hint_ints = 16384;
            int32_t cap = 256;
            hint_ids = (int32_t *)malloc((size_t)cap * sizeof(int32_t));
            if (hint_ids) {
                char sp_buf[260];
                for (size_t i = 0; i < jhints->v.arr.len && hint_len < max_hint_ints; i++) {
                    const TriPiJson *it = jhints->v.arr.items[i];
                    if (it->v.str.len == 0) continue;
                    int variants = (it->v.str.s[0] != ' ') ? 2 : 1;
                    for (int v = 0; v < variants && hint_len < max_hint_ints; v++) {
                        const char *ts = it->v.str.s;
                        size_t tl = it->v.str.len;
                        if (v == 1) {
                            sp_buf[0] = ' ';
                            memcpy(sp_buf + 1, it->v.str.s, it->v.str.len);
                            sp_buf[1 + it->v.str.len] = '\0';
                            ts = sp_buf;
                            tl = it->v.str.len + 1u;
                        }
                        int32_t *enc = NULL;
                        int32_t nenc = tripi_tok_encode(htok, ts, tl, 0, false, &enc);
                        if (nenc >= 2 && enc) {
                            int32_t need = nenc + 1; /* +1 for -1 sentinel */
                            if (hint_len + need <= max_hint_ints) {
                                if (hint_len + need > cap) {
                                    int32_t ncap = cap;
                                    while (ncap < hint_len + need) ncap *= 2;
                                    if (ncap > max_hint_ints) ncap = max_hint_ints;
                                    int32_t *nh = (int32_t *)realloc(hint_ids, (size_t)ncap * sizeof(int32_t));
                                    if (nh) { hint_ids = nh; cap = ncap; }
                                }
                                if (hint_len + need <= cap) {
                                    memcpy(hint_ids + hint_len, enc, (size_t)nenc * sizeof(int32_t));
                                    hint_len += nenc;
                                    hint_ids[hint_len++] = -1;
                                }
                            }
                        }
                        free(enc);
                    }
                }
                if (hint_len == 0) {
                    free(hint_ids);
                    hint_ids = NULL;
                }
            }
        }
    }

    const char *custom_stops[16];
    int n_custom_stops = 0;
    const TriPiJson *jstop = tripi_json_get(j, "stop");
    if (jstop && jstop->type == TRIPI_JSON_STRING && jstop->v.str.len > 0) {
        custom_stops[n_custom_stops++] = jstop->v.str.s;
    } else if (jstop && jstop->type == TRIPI_JSON_ARRAY) {
        for (size_t i = 0; i < jstop->v.arr.len && n_custom_stops < 12; i++) {
            const TriPiJson *it = jstop->v.arr.items[i];
            if (it && it->type == TRIPI_JSON_STRING && it->v.str.len > 0) {
                custom_stops[n_custom_stops++] = it->v.str.s;
            }
        }
    }

    char *prompt_buf = NULL;
    size_t prompt_len = 0;
    TriPiToolRoute route;
    memset(&route, 0, sizeof(route));
    bool use_qwen4_prompt = false;
    char *prefix_buf = NULL;
    size_t prefix_str_len = 0;
    char *recall_block = NULL;
    ServerRecallInjectResult rres;
    memset(&rres, 0, sizeof(rres));
    const char *tmpl = srv->tmpl_override[0]
                     ? srv->tmpl_override
                     : (srv->info.default_template[0] ? srv->info.default_template : NULL);
    TriPiMmPrepared mprep;
    memset(&mprep, 0, sizeof(mprep));
    char mm_err[256];
    mm_err[0] = '\0';

    if (is_chat) {
        const TriPiJson *jmsgs = tripi_json_get(j, "messages");
        if (!jmsgs || jmsgs->type != TRIPI_JSON_ARRAY || jmsgs->v.arr.len == 0) {
            free(hint_ids);
            free(mkkv_blob);
            tripi_json_free(j);
            (void)send_http_error(conn, 400, "Bad Request", "missing non-empty 'messages' array");
            return;
        }
        bool has_media = tripi_mm_messages_have_media(jmsgs);
        if (has_media) {
            if (has_mkkv) {
                free(hint_ids);
                free(mkkv_blob);
                tripi_json_free(j);
                (void)send_http_error_param(conn, 400, "Bad Request",
                                            has_jhandle ? "mongrel_kv_page_handle" : "mongrel_kv_v2_b64",
                                            "mongrel_kv_v2 cannot be combined with multimodal media");
                return;
            }
            if (!srv->mm) {
                free(hint_ids);
                tripi_json_free(j);
                (void)send_http_error(conn, 400, "Bad Request",
                                      "multimodal input received, but loaded model has no --mmproj vision projector");
                return;
            }
            MmPrepExclCtx mctx = { srv->mm, jmsgs, srv->info.H, &mprep, mm_err, sizeof(mm_err) };
            /* W8: Run vision preprocessing concurrently with ongoing LLM decode when the
             * GPU LM head is idle (libtripi_vision has its own Vulkan device + VPOOL). */
            const char *mm_conc_env = getenv("TRIPI_MM_CONCURRENT");
            bool allow_mm_conc = (!srv->info.has_gpu_head) &&
                                 (!mm_conc_env || !mm_conc_env[0] || atoi(mm_conc_env) != 0);
            int mrc;
            if (allow_mm_conc) {
                pthread_mutex_lock(&srv->mm_mu);
                mrc = mm_prepare_excl_fn(&mctx);
                pthread_mutex_unlock(&srv->mm_mu);
            } else {
                mrc = tripi_scheduler_run_exclusive(srv->sched, mm_prepare_excl_fn, &mctx);
            }
            if (mrc != 0) {
                free(hint_ids);
                tripi_mm_prepared_free(&mprep);
                tripi_json_free(j);
                (void)send_http_error(conn, 400, "Bad Request", mm_err[0] ? mm_err : "multimodal preprocessing failed");
                return;
            }
        }

        if (!has_media) {
            const char *top_effort = tripi_json_get_str(j, "reasoning_effort", NULL);
            const TriPiJson *jreas = tripi_json_get(j, "reasoning");
            if (jreas && jreas->type == TRIPI_JSON_OBJECT) {
                const char *re_eff = tripi_json_get_str(jreas, "effort", NULL);
                if (re_eff && re_eff[0]) {
                    if (top_effort && top_effort[0] && strcmp(top_effort, re_eff) != 0) {
                        free(hint_ids);
                        free(mkkv_blob);
                        tripi_json_free(j);
                        (void)send_http_error(conn, 400, "Bad Request", "conflicting reasoning_effort controls");
                        return;
                    }
                    top_effort = re_eff;
                }
            }
            if (tripi_tools_route(srv->info.arch, tmpl, jctk, enable_think, enable_think_explicit, top_effort, &route) != 0 ||
                route.err != 0) {
                free(hint_ids);
                free(mkkv_blob);
                tripi_json_free(j);
                (void)send_http_error(conn, 400, "Bad Request",
                    route.err == 1
                        ? "enable_thinking conflicts with reasoning_effort"
                        : "invalid tool_call_format or reasoning_effort");
                return;
            }
            if (route.shell == TRIPI_TOOL_SHELL_QWEN4) enable_think = route.enable_thinking;
        }

        bool has_tool_msgs = false;
        if (!has_media) {
            for (size_t i = 0; i < jmsgs->v.arr.len; i++) {
                const TriPiJson *m = jmsgs->v.arr.items[i];
                if (!m || m->type != TRIPI_JSON_OBJECT) continue;
                const char *r = tripi_json_get_str(m, "role", "");
                if (strcmp(r, "tool") == 0 || tripi_json_get(m, "tool_calls") != NULL) {
                    has_tool_msgs = true;
                    break;
                }
            }
        }
        if (!has_media && route.shell != TRIPI_TOOL_SHELL_LEGACY && !tool_choice_none) {
            parse_tools = (has_tools || has_tool_msgs);
        } else if (!has_media) {
            parse_tools = false;
        }

        bool qwen4_special_effort = (route.shell == TRIPI_TOOL_SHELL_QWEN4 &&
                                     strcmp(route.effort, "off") != 0 &&
                                     strcmp(route.effort, "high") != 0);
        bool use_tool_prompt = (!has_media && route.shell != TRIPI_TOOL_SHELL_LEGACY &&
                                (route.shell == TRIPI_TOOL_SHELL_QWEN35 ||
                                 route.shell == TRIPI_TOOL_SHELL_GLIMMER || qwen4_special_effort ||
                                 has_tools || has_tool_msgs ||
                                 (jctk && tripi_json_get(jctk, "tool_call_format") != NULL)));

        TriPiJson *recall_jc = NULL;
        char  *saved_jc_s = NULL;
        size_t saved_jc_len = 0;
        if (use_recall && srv->recall && !has_media) {
            int32_t asst_prefill_toks = 0;
            const TriPiTokenizer *rtok = tripi_engine_tokenizer(srv->eng);
            if (asst_prefill && asst_prefill_len > 0 && rtok) {
                int32_t *ap_ids = NULL;
                int32_t apt = tripi_tok_encode(rtok, asst_prefill, asst_prefill_len, -1, false, &ap_ids);
                free(ap_ids);
                if (apt > 0) asst_prefill_toks = apt;
            }
            server_prepare_recall_for_json_msgs(
                srv, jmsgs, jtools, jtool_choice, jresponse_format,
                use_tool_prompt, &route, tmpl, enable_think,
                gp.max_new, asst_prefill_toks, recall_auto_trig,
                &recall_jc, &rres);
        }

        if (use_tool_prompt) {
            size_t pmsgs = tripi_tools_prefix_msg_count(jmsgs);
            if (route.shell == TRIPI_TOOL_SHELL_GLIMMER) {
                if (pmsgs > 0) {
                    prefix_buf = tripi_tools_render_glimmer(jmsgs, jtools, jtool_choice, jresponse_format,
                                                            route.effort, NULL, false, pmsgs, &prefix_str_len);
                }
            } else if (route.shell == TRIPI_TOOL_SHELL_QWEN4) {
                use_qwen4_prompt = true;
                if (pmsgs > 0) {
                    prefix_buf = tripi_tools_render_qwen4(jmsgs, jtools, jtool_choice, route.format,
                                                          route.effort, false, pmsgs, &prefix_str_len);
                }
            } else if (route.shell == TRIPI_TOOL_SHELL_CHATML) {
                if (pmsgs > 0) {
                    prefix_buf = tripi_tools_render_json_chatml(jmsgs, jtools, jtool_choice, enable_think,
                                                                false, pmsgs, &prefix_str_len);
                }
            } else {
                if (pmsgs > 0) {
                    prefix_buf = tripi_tools_render_qwen35(jmsgs, jtools, jtool_choice,
                                                           enable_think, false, pmsgs, &prefix_str_len);
                }
            }
            if (recall_jc && rres.injected && rres.merged_user) {
                saved_jc_s   = recall_jc->v.str.s;
                saved_jc_len = recall_jc->v.str.len;
                recall_jc->v.str.s   = rres.merged_user;
                recall_jc->v.str.len = rres.merged_len;
            }
            if (route.shell == TRIPI_TOOL_SHELL_GLIMMER) {
                prompt_buf = tripi_tools_render_glimmer(jmsgs, jtools, jtool_choice, jresponse_format,
                                                        route.effort, NULL, true, 0, &prompt_len);
            } else if (route.shell == TRIPI_TOOL_SHELL_QWEN4) {
                prompt_buf = tripi_tools_render_qwen4(jmsgs, jtools, jtool_choice, route.format,
                                                      route.effort, true, 0, &prompt_len);
            } else if (route.shell == TRIPI_TOOL_SHELL_CHATML) {
                prompt_buf = tripi_tools_render_json_chatml(jmsgs, jtools, jtool_choice, enable_think,
                                                            true, 0, &prompt_len);
            } else {
                prompt_buf = tripi_tools_render_qwen35(jmsgs, jtools, jtool_choice,
                                                       enable_think, true, 0, &prompt_len);
            }
            if (recall_jc && saved_jc_s) {
                recall_jc->v.str.s   = saved_jc_s;
                recall_jc->v.str.len = saved_jc_len;
            }
            if (jresponse_format && route.shell != TRIPI_TOOL_SHELL_GLIMMER) {
                if (prefix_buf) prefix_buf = tripi_tools_apply_response_format(prefix_buf, &prefix_str_len, jresponse_format);
                if (prompt_buf) prompt_buf = tripi_tools_apply_response_format(prompt_buf, &prompt_len, jresponse_format);
            }
        } else {
        size_t nm = has_media ? (size_t)mprep.n_messages : jmsgs->v.arr.len;
        TriPiChatMessage *msgs = (TriPiChatMessage *)calloc(nm + 2u, sizeof(TriPiChatMessage));
        int out_nm = 0;
        int last_user_idx = -1;

        if (has_media) {
            for (int i = 0; i < mprep.n_messages; i++) {
                const char *role = mprep.text_msgs[i].role ? mprep.text_msgs[i].role : "user";
                const char *content = mprep.text_msgs[i].content ? mprep.text_msgs[i].content : "";
                if (strcmp(role, "user") == 0 && content[0]) last_user_idx = out_nm;
                msgs[out_nm].role    = role;
                msgs[out_nm].content = content;
                out_nm++;
            }
        } else {
            for (size_t i = 0; i < nm; i++) {
                const TriPiJson *m = jmsgs->v.arr.items[i];
                if (!m || m->type != TRIPI_JSON_OBJECT) continue;
                const char *role = tripi_json_get_str(m, "role", "user");
                const TriPiJson *jc = tripi_json_get(m, "content");
                const char *content = (jc && jc->type == TRIPI_JSON_STRING) ? jc->v.str.s : "";
                if (strcmp(role, "user") == 0 && content[0]) last_user_idx = out_nm;
                msgs[out_nm].role    = role;
                msgs[out_nm].content = content;
                out_nm++;
            }
        }

        int stable_prefix_msgs = (last_user_idx > 0) ? last_user_idx : 0;
        if (stable_prefix_msgs > 0 && !has_media) {
            prefix_buf = tripi_chat_render(srv->info.arch, tmpl, msgs, stable_prefix_msgs, false, &prefix_str_len);
        }
        if (rres.injected && rres.merged_user && last_user_idx >= 0) {
            msgs[last_user_idx].content = rres.merged_user;
        }
        prompt_buf = tripi_chat_render(srv->info.arch, tmpl, msgs, out_nm, enable_think, &prompt_len);
        free(msgs);
        }

        const char *const *dstops = tripi_chat_stop_strings(srv->info.arch, tmpl);
        if (dstops) {
            for (int k = 0; dstops[k] && n_custom_stops < 16; k++) {
                custom_stops[n_custom_stops++] = dstops[k];
            }
        }
    } else {
        const TriPiJson *jp = tripi_json_get(j, "prompt");
        bool allow_empty = (srv->info.family == TRIPI_FAMILY_PIXELLM);
        if (!jp || jp->type != TRIPI_JSON_STRING || (!allow_empty && jp->v.str.len == 0)) {
            free(hint_ids);
            free(mkkv_blob);
            tripi_json_free(j);
            (void)send_http_error(conn, 400, "Bad Request",
                                  allow_empty ? "missing 'prompt' string" : "missing non-empty 'prompt' string");
            return;
        }
        prompt_len = jp->v.str.len;
        prompt_buf = (char *)malloc(prompt_len + 1u);
        if (prompt_buf) {
            if (prompt_len > 0) memcpy(prompt_buf, jp->v.str.s, prompt_len);
            prompt_buf[prompt_len] = '\0';
        }
    }

    if (is_chat && prompt_buf && asst_prefill && asst_prefill_len > 0) {
        char *joined = (char *)realloc(prompt_buf, prompt_len + asst_prefill_len + 1u);
        if (!joined) {
            free(prompt_buf);
            prompt_buf = NULL;
        } else {
            memcpy(joined + prompt_len, asst_prefill, asst_prefill_len);
            prompt_len += asst_prefill_len;
            joined[prompt_len] = '\0';
            prompt_buf = joined;
        }
    }

    if (!prompt_buf) {
        free(hint_ids);
        free(mkkv_blob);
        free(prefix_buf);
        free(recall_block);
        free(rres.merged_user);
        tripi_mm_prepared_free(&mprep);
        tripi_json_free(j);
        (void)send_http_error(conn, 500, "Internal Server Error", "failed to render prompt");
        return;
    }

    if (n_custom_stops > 0) {
        gp.stop_strings   = custom_stops;
        gp.n_stop_strings = n_custom_stops;
    }
    gp.stop_after_tool_calls = (parse_tools && max_tool_calls > 0) ? max_tool_calls : 0;

    const TriPiTokenizer *tok = tripi_engine_tokenizer(srv->eng);
    int32_t *prompt_ids = NULL;
    float   *prompt_embeds = NULL;
    int32_t  n_prompt = 0;
    int32_t  prefix_tok_len = 0;

    if (mprep.has_media) {
        int src = tripi_mm_splice_prompt(
            srv->info.arch, tripi_engine_gguf(srv->eng), tok,
            prompt_buf, prompt_len, &mprep, srv->info.H, srv->info.tmax,
            &prompt_ids, &prompt_embeds, &n_prompt, mm_err, sizeof(mm_err));
        free(prompt_buf);
        free(prefix_buf);
        free(recall_block);
        free(rres.merged_user);
        rres.merged_user = NULL;
        if (src != 0) {
            free(hint_ids);
            free(prompt_ids);
            free(prompt_embeds);
            tripi_mm_prepared_free(&mprep);
            tripi_json_free(j);
            (void)send_http_error(conn, 400, "Bad Request", mm_err[0] ? mm_err : "failed to splice multimodal embeddings");
            return;
        }
    } else {
        n_prompt = tripi_tok_encode(tok, prompt_buf, prompt_len, -1, true, &prompt_ids);
        if (n_prompt > 0 && prefix_buf && prefix_str_len > 0) {
            char tmpl_ns[80];
            if (use_qwen4_prompt) {
                snprintf(tmpl_ns, sizeof(tmpl_ns), "qwen4:%s", route.effort);
            } else {
                snprintf(tmpl_ns, sizeof(tmpl_ns), "%s", tmpl ? tmpl : srv->info.arch);
            }
            PrefixTokNamespace pns = {
                .model_id        = srv->model_name,
                .model_fp        = srv->info.model_fp,
                .template_id     = tmpl_ns,
                .tenant_id       = eff_tenant,
                .conversation_id = conv_id ? conv_id : "",
                .enable_thinking = enable_think,
            };
            int32_t match = server_prefix_common_len_cached(srv, tok, &pns, prefix_buf, prefix_str_len,
                                                            prompt_ids, n_prompt);
            if (match >= 16 && match < n_prompt) prefix_tok_len = match;
        }
        free(prompt_buf);
        free(prefix_buf);
        free(recall_block);
        free(rres.merged_user);
        rres.merged_user = NULL;
        if (srv->info.family == TRIPI_FAMILY_PIXELLM) {
            if (n_prompt < 0 || n_prompt >= srv->info.tmax) {
                free(hint_ids);
                free(mkkv_blob);
                free(prompt_ids);
                tripi_json_free(j);
                (void)send_http_error(conn, 400, "Bad Request", "prompt exceeds 768-byte context limit");
                return;
            }
            if (n_prompt + gp.max_new > srv->info.tmax) {
                gp.max_new = srv->info.tmax - n_prompt;
            }
        } else if (n_prompt <= 0 || n_prompt >= srv->info.tmax) {
            free(hint_ids);
            free(mkkv_blob);
            free(prompt_ids);
            tripi_json_free(j);
            (void)send_http_error(conn, 400, "Bad Request", "prompt empty or exceeds model max context length");
            return;
        }
    }

    pthread_mutex_lock(&srv->stat_mu);
    uint64_t seq = ++srv->req_seq;
    pthread_mutex_unlock(&srv->stat_mu);

    char req_id[64];
    snprintf(req_id, sizeof(req_id), "%s-%llu", is_chat ? "chatcmpl" : "cmpl", (unsigned long long)seq);
    long created = (long)time(NULL);

    if (has_mkkv) {
        if (mprep.has_media) {
            free(hint_ids);
            free(mkkv_blob);
            free(prompt_ids);
            free(prompt_embeds);
            tripi_mm_prepared_free(&mprep);
            tripi_json_free(j);
            (void)send_http_error_param(conn, 400, "Bad Request", "mongrel_kv_v2_b64",
                                        "mongrel_kv_v2_b64 cannot be combined with multimodal media");
            return;
        }
        if (has_jhandle) {
            mkkv_ref = tripi_mkkv_cache_get_ref(srv->mkkv_cache, eff_tenant, mkkv_handle_str);
            if (!mkkv_ref) {
                free(hint_ids);
                free(mkkv_blob);
                free(prompt_ids);
                free(prompt_embeds);
                tripi_mm_prepared_free(&mprep);
                tripi_json_free(j);
                (void)send_http_error_param(conn, 404, "Not Found", "mongrel_kv_page_handle",
                                            "resident MKKV page handle not found for tenant");
                return;
            }
            if (mkkv_pos_offset > 0) {
                TriPiMkkvParsed rmp;
                char rmerr[256] = {0};
                const TriPiGemma4Runner *g4r = tripi_engine_gemma4_runner(srv->eng);
                if (mkkv_ref->has_local ||
                    tripi_mkkv_parse(mkkv_ref->blob, mkkv_ref->len, &rmp, rmerr, sizeof(rmerr)) != 0 ||
                    tripi_mkkv_validate_numeric_at_offset(
                        &rmp, mkkv_pos_offset,
                        tripi_gemma4_global_rope_dim(g4r),
                        tripi_gemma4_rope_theta_global(g4r),
                        rmerr, sizeof(rmerr)) != 0) {
                    tripi_mkkv_cache_release(srv->mkkv_cache, mkkv_ref);
                    free(hint_ids);
                    free(mkkv_blob);
                    free(prompt_ids);
                    free(prompt_embeds);
                    tripi_mm_prepared_free(&mprep);
                    tripi_json_free(j);
                    (void)send_http_error_param(conn, 400, "Bad Request", "mongrel_kv_pos_offset",
                                                rmerr[0] ? rmerr : "nonzero mongrel_kv_pos_offset unsupported on scope with local SWA layers");
                    return;
                }
            }
            mkkv_len      = mkkv_ref->len;
            mkkv_n_tokens = mkkv_ref->n_tokens;
        }
        int32_t win_lim = (srv->info.global_kv_window > 0) ? srv->info.global_kv_window : srv->info.global_kv_ring;
        if ((uint64_t)mkkv_pos_offset + (uint64_t)mkkv_n_tokens + (uint64_t)n_prompt > (uint64_t)win_lim ||
            (uint64_t)mkkv_pos_offset + (uint64_t)mkkv_n_tokens + (uint64_t)n_prompt >= (uint64_t)srv->info.global_kv_ring) {
            tripi_mkkv_cache_release(srv->mkkv_cache, mkkv_ref);
            free(hint_ids);
            free(mkkv_blob);
            free(prompt_ids);
            free(prompt_embeds);
            tripi_mm_prepared_free(&mprep);
            tripi_json_free(j);
            (void)send_http_error_param(conn, 400, "Bad Request", "mongrel_kv_v2_b64",
                                        "injected KV tokens + prompt tokens exceed global KV ring/window");
            return;
        }
    }
    const uint8_t *mkkv_src = mkkv_blob ? mkkv_blob : (mkkv_ref ? mkkv_ref->blob : NULL);

    /* Build full split-prefix checkpoint identity (always recall_digest="" at checkpoint boundary) */
    TriPiSchedSubmit sub;
    memset(&sub, 0, sizeof(sub));
    sub.prompt_ids     = prompt_ids;
    sub.prompt_embeds  = prompt_embeds;
    sub.n_prompt       = n_prompt;
    sub.prefix_len           = has_mkkv ? 0 : prefix_tok_len;
    sub.pin_checkpoint       = has_mkkv ? false : pin_ckpt;
    sub.save_turn_checkpoint = (!has_mkkv && is_chat && !mprep.has_media && prefix_tok_len >= 16);
    sub.stream               = stream;
    sub.gp                   = gp;
    sub.mkkv_v2_blob         = mkkv_src;
    sub.mkkv_v2_len          = mkkv_len;
    sub.mkkv_pos_offset      = mkkv_pos_offset;
    sub.literal_hint_ids     = hint_ids;
    sub.literal_hint_len     = hint_len;
    if (mkkv_ref) {
        sub.mkkv_v2_ref         = mkkv_ref;
        sub.mkkv_v2_ref_ctx     = srv->mkkv_cache;
        sub.mkkv_v2_ref_release = mkkv_cache_release_cb;
    }
    snprintf(sub.prefix_id.template_id, sizeof(sub.prefix_id.template_id), "%s",
             tmpl ? tmpl : srv->info.arch);
    if (use_qwen4_prompt) {
        snprintf(sub.prefix_id.template_id, sizeof(sub.prefix_id.template_id), "qwen4:%s", route.effort);
    }
    sub.prefix_id.enable_thinking = enable_think;
    if (mprep.has_media) {
        snprintf(sub.prefix_id.media_digest, sizeof(sub.prefix_id.media_digest), "%s", mprep.media_digest);
    }
    snprintf(sub.prefix_id.tenant_id, sizeof(sub.prefix_id.tenant_id), "%s", eff_tenant);
    snprintf(sub.prefix_id.conversation_id, sizeof(sub.prefix_id.conversation_id), "%s", conv_id ? conv_id : "");
    sub.prefix_id.recall_digest[0] = '\0'; /* Split-prefix checkpoint is ALWAYS independent of dynamic recall */

    TriPiSchedReq *sreq = tripi_scheduler_submit(srv->sched, &sub);
    if (!sreq && mkkv_ref) {
        tripi_mkkv_cache_release(srv->mkkv_cache, mkkv_ref);
    }
    free(hint_ids);
    free(mkkv_blob);
    free(prompt_ids);
    free(prompt_embeds);

    if (!sreq) {
        tripi_json_free(j);
        tripi_mm_prepared_free(&mprep);
        pthread_mutex_lock(&srv->stat_mu);
        srv->req_err++;
        pthread_mutex_unlock(&srv->stat_mu);
        (void)send_http_error(conn, 503, "Service Unavailable", "scheduler unavailable or shutting down");
        return;
    }

    TriPiGenStats st;
    memset(&st, 0, sizeof(st));

    if (stream) {
        bool glimmer_mode = (is_chat && route.shell == TRIPI_TOOL_SHELL_GLIMMER);
        int prc = pump_sse_nonblocking(conn, sreq, req_id, srv->model_name, created, is_chat,
                                       include_stats, include_usage, jtools, jresponse_format, seq,
                                       max_tool_calls, parse_tools, enable_think, glimmer_mode,
                                       &mprep, &rres, &st);
        bool prefix_hit = tripi_sched_req_was_prefix_hit(sreq);
        (void)prefix_hit;
        tripi_sched_req_release(sreq);
        tripi_json_free(j);
        tripi_mm_prepared_free(&mprep);
        pthread_mutex_lock(&srv->stat_mu);
        if (prc == 0) {
            srv->req_ok++;
            srv->prompt_toks_total += (uint64_t)st.prompt_tokens;
            srv->gen_toks_total    += (uint64_t)st.generated_tokens;
            srv->sum_pp_tps        += st.pp_tps;
            srv->sum_dec_tps       += st.decode_tps;
            srv->infer_runs++;
        } else {
            srv->req_err++;
        }
        pthread_mutex_unlock(&srv->stat_mu);
        return;
    }

    int32_t *gen_ids = NULL;
    int n_gen = 0;
    int rc = tripi_sched_req_wait_done(sreq, &gen_ids, &n_gen, &st);
    bool prefix_hit = tripi_sched_req_was_prefix_hit(sreq);
    int cached = tripi_sched_req_cached_tokens(sreq);
    bool mkkv_injected = tripi_sched_req_was_mkkv_injected(sreq);
    int mkkv_toks = tripi_sched_req_mkkv_tokens(sreq);
    double mkkv_dq_ms = tripi_sched_req_mkkv_dequant_ms(sreq);
    double mkkv_inj_ms = tripi_sched_req_mkkv_inject_ms(sreq);
    tripi_sched_req_release(sreq);

    if (rc != 0) {
        tripi_json_free(j);
        tripi_mm_prepared_free(&mprep);
        pthread_mutex_lock(&srv->stat_mu);
        srv->req_err++;
        pthread_mutex_unlock(&srv->stat_mu);
        (void)send_http_error(conn, 500, "Internal Server Error", "inference generation failed");
        free(gen_ids);
        return;
    }

    pthread_mutex_lock(&srv->stat_mu);
    srv->req_ok++;
    srv->prompt_toks_total += (uint64_t)st.prompt_tokens;
    srv->gen_toks_total    += (uint64_t)st.generated_tokens;
    srv->sum_pp_tps        += st.pp_tps;
    srv->sum_dec_tps       += st.decode_tps;
    srv->infer_runs++;
    pthread_mutex_unlock(&srv->stat_mu);

    size_t text_len = 0;
    char *text = tripi_tok_decode(tok, gen_ids, n_gen, true, &text_len);
    if (!text) { text = strdup(""); text_len = 0; }

    TriPiJsonBuf jb;
    tripi_jb_init(&jb, text_len + 512u);
    tripi_jb_puts(&jb, "{\"id\":");
    tripi_jb_cstr(&jb, req_id);
    tripi_jb_printf(&jb, ",\"object\":\"%s\",\"created\":%ld,\"model\":",
                    is_chat ? "chat.completion" : "text_completion", created);
    tripi_jb_cstr(&jb, srv->model_name);
    if (is_chat) {
        const char *raw_reason = st.finish_reason[0] ? st.finish_reason : "stop";
        int rf_mode = 0;
        const TriPiJson *rf_schema = rf_extract_schema(jresponse_format, &rf_mode);
        if (parse_tools || route.shell == TRIPI_TOOL_SHELL_GLIMMER) {
            TriPiToolParseResult tpres;
            memset(&tpres, 0, sizeof(tpres));
            (void)tripi_tools_parse_output(text, text_len, jtools, seq, max_tool_calls, &tpres);
            tripi_tools_keep_named_calls(&tpres, tripi_tool_choice_forced_name(jtool_choice));
            server_validate_strict_tools(&tpres, jtools);
            tripi_jb_puts(&jb, ",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":");
            if (tpres.content && tpres.content[0]) {
                tripi_jb_cstr(&jb, tpres.content);
            } else if (tpres.n_calls > 0) {
                tripi_jb_puts(&jb, "null");
            } else {
                tripi_jb_puts(&jb, "\"\"");
            }
            if (tpres.reasoning_content && tpres.reasoning_content[0]) {
                tripi_jb_puts(&jb, ",\"reasoning_content\":");
                tripi_jb_cstr(&jb, tpres.reasoning_content);
            }
            if (tpres.n_calls > 0) {
                tripi_jb_puts(&jb, ",\"tool_calls\":[");
                for (int ti = 0; ti < tpres.n_calls; ti++) {
                    if (ti > 0) tripi_jb_putc(&jb, ',');
                    tripi_jb_puts(&jb, "{\"id\":");
                    tripi_jb_cstr(&jb, tpres.calls[ti].id ? tpres.calls[ti].id : "");
                    tripi_jb_puts(&jb, ",\"type\":\"function\",\"function\":{\"name\":");
                    tripi_jb_cstr(&jb, tpres.calls[ti].name ? tpres.calls[ti].name : "");
                    tripi_jb_puts(&jb, ",\"arguments\":");
                    tripi_jb_cstr(&jb, tpres.calls[ti].arguments ? tpres.calls[ti].arguments : "{}");
                    tripi_jb_puts(&jb, "}}");
                }
                tripi_jb_putc(&jb, ']');
            }
            const char *fin_reason = (tpres.n_calls > 0 && strcmp(raw_reason, "length") != 0)
                                   ? "tool_calls" : raw_reason;
            if (rf_mode != 0 && strcmp(raw_reason, "length") != 0 &&
                tpres.content && tpres.content[0] &&
                !rf_validate_content(tpres.content, strlen(tpres.content), rf_mode, rf_schema)) {
                fin_reason = "content_filter";
            }
            tripi_jb_puts(&jb, "},\"finish_reason\":");
            tripi_jb_cstr(&jb, fin_reason);
            tripi_jb_puts(&jb, "}]");
            tripi_tool_parse_result_free(&tpres);
        } else {
            const char *rs = NULL, *as = NULL;
            size_t rl = 0, al = 0;
            split_thinking(text, text_len, &rs, &rl, &as, &al);
            tripi_jb_puts(&jb, ",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":");
            tripi_jb_str(&jb, as ? as : "", al);
            if (rs && rl > 0) {
                tripi_jb_puts(&jb, ",\"reasoning_content\":");
                tripi_jb_str(&jb, rs, rl);
            }
            const char *fin_reason = raw_reason;
            if (rf_mode != 0 && strcmp(raw_reason, "length") != 0 &&
                as && al > 0 && !rf_validate_content(as, al, rf_mode, rf_schema)) {
                fin_reason = "content_filter";
            }
            tripi_jb_puts(&jb, "},\"finish_reason\":");
            tripi_jb_cstr(&jb, fin_reason);
            tripi_jb_puts(&jb, "}]");
        }
    } else {
        tripi_jb_puts(&jb, ",\"choices\":[{\"index\":0,\"text\":");
        tripi_jb_str(&jb, text, text_len);
        tripi_jb_puts(&jb, ",\"finish_reason\":");
        tripi_jb_cstr(&jb, st.finish_reason[0] ? st.finish_reason : "stop");
        tripi_jb_puts(&jb, "}]");
    }
    tripi_json_free(j);
    tripi_jb_putc(&jb, ',');
    tripi_format_usage(&jb, st.prompt_tokens, st.generated_tokens, cached);
    if (mkkv_injected) {
        tripi_jb_puts(&jb, ",\"mongrel_kv_injected\":true");
    }
    if (include_stats) {
        tripi_jb_printf(&jb,
            ",\"tripi_stats\":{\"pp_tps\":%.2f,\"decode_tps\":%.2f,\"ttft_ms\":%.2f"
            ",\"toks_per_pass\":%.3f,\"prefix_hit\":%s",
            st.pp_tps, st.decode_tps, st.ttft_ms, st.toks_per_pass, prefix_hit ? "true" : "false");
        if (mkkv_injected) {
            tripi_jb_printf(&jb,
                ",\"mongrel_kv_injected\":true,\"mkkv_tokens\":%d"
                ",\"mkkv_dequant_ms\":%.2f,\"mkkv_inject_ms\":%.2f",
                mkkv_toks, mkkv_dq_ms, mkkv_inj_ms);
        }
        if (st.pld_l2_accepted > 0) {
            tripi_jb_printf(&jb, ",\"pld_l2_accepted\":%d", st.pld_l2_accepted);
        }
        if (mprep.has_media) {
            tripi_jb_printf(&jb,
                ",\"media_digest\":\"%s\",\"n_vis_tokens\":%d,\"n_images\":%d,\"n_video_frames\":%d"
                ",\"vpu_ms\":%.2f,\"vision_prep_ms\":%.2f,\"vision_encode_ms\":%.2f,\"used_vpu\":%s,\"vision_cache_hit\":%s",
                mprep.media_digest, mprep.n_vis_tokens, mprep.n_images, mprep.n_video_frames,
                mprep.vpu_ms, mprep.prep_ms, mprep.encode_ms,
                mprep.used_vpu ? "true" : "false", mprep.any_cache_hit ? "true" : "false");
        }
        jb_append_recall_stats(&jb, &rres);
        tripi_jb_putc(&jb, '}');
    }
    tripi_jb_putc(&jb, '}');
    char extra_hdr[600];
    extra_hdr[0] = '\0';
    if (rres.injected && rres.sources_csv[0]) {
        snprintf(extra_hdr, sizeof(extra_hdr), "X-TriPi-Recall-Sources: %s\r\n", rres.sources_csv);
    }
    (void)send_http_json_ex(conn, 200, "OK", extra_hdr[0] ? extra_hdr : NULL, jb.buf, jb.len);
    tripi_jb_free(&jb);
    free(text);
    tripi_mm_prepared_free(&mprep);
    free(gen_ids);
}

typedef struct {
    ServerState *srv;
    int          client_fd;
    int          conn_slot;
} ConnTask;

typedef struct {
    ServerState        *srv;
    const char        **texts;
    size_t             *lens;
    int                 n_texts;
    TriPiDetectResult  *results;
    char                err[256];
} DetectExclCtx;

static int detect_exclusive_cb(void *ctx) {
    DetectExclCtx *d = (DetectExclCtx *)ctx;
    const char *prec_tag = d->srv->info.has_npu ? "npu-q4t"
                         : (d->srv->info.has_lora ? "lora-cpu" : "cpu");
    for (int i = 0; i < d->n_texts; i++) {
        if (tripi_detect_score_text(d->srv->eng, d->srv->det,
                                    d->texts[i], d->lens[i],
                                    prec_tag, &d->results[i],
                                    d->err, sizeof(d->err)) != 0) {
            return -1;
        }
    }
    return 0;
}

static void handle_detect(ServerState *srv, TriPiHttpConn *conn, const HttpReq *req) {
    if (!srv->det || !srv->sched) {
        (void)send_http_error(conn, 503, "Service Unavailable",
                              "detector heads not loaded; start tripi-server with --detect-heads <path>");
        return;
    }
    if (req->body_len == 0 || !req->body) {
        (void)send_http_error(conn, 400, "Bad Request", "empty request body");
        return;
    }
    if (req->body_len > 160000u) {
        (void)send_http_error(conn, 413, "Payload Too Large", "request body exceeds 160000 bytes");
        return;
    }

    TriPiJson *j = tripi_json_parse(req->body, req->body_len);
    if (!j || j->type != TRIPI_JSON_OBJECT) {
        tripi_json_free(j);
        (void)send_http_error(conn, 400, "Bad Request", "invalid JSON object");
        return;
    }

    const TriPiJson *jtext  = tripi_json_get(j, "text");
    const TriPiJson *jtexts = tripi_json_get(j, "texts");
    bool is_batch = false;
    int n_texts = 0;
    const char *texts[16];
    size_t lens[16];

    if (jtexts) {
        if (jtexts->type != TRIPI_JSON_ARRAY) {
            tripi_json_free(j);
            (void)send_http_error(conn, 400, "Bad Request", "'texts' must be an array of strings");
            return;
        }
        size_t alen = tripi_json_len(jtexts);
        if (alen == 0 || alen > 16) {
            tripi_json_free(j);
            (void)send_http_error(conn, 400, "Bad Request", "'texts' must contain 1..16 items");
            return;
        }
        is_batch = true;
        n_texts = (int)alen;
        for (int i = 0; i < n_texts; i++) {
            const TriPiJson *it = tripi_json_at(jtexts, (size_t)i);
            if (!it || it->type != TRIPI_JSON_STRING) {
                tripi_json_free(j);
                (void)send_http_error(conn, 400, "Bad Request", "all items in 'texts' must be strings");
                return;
            }
            texts[i] = it->v.str.s;
            lens[i]  = it->v.str.len;
        }
    } else if (jtext && jtext->type == TRIPI_JSON_STRING) {
        n_texts = 1;
        texts[0] = jtext->v.str.s;
        lens[0]  = jtext->v.str.len;
    } else {
        tripi_json_free(j);
        (void)send_http_error(conn, 400, "Bad Request", "request must provide 'text' or 'texts'");
        return;
    }

    char verr[256] = {0};
    for (int i = 0; i < n_texts; i++) {
        if (tripi_detect_validate_text(texts[i], lens[i], verr, sizeof(verr)) != 0) {
            tripi_json_free(j);
            (void)send_http_error(conn, 400, "Bad Request", verr[0] ? verr : "invalid input text");
            return;
        }
    }

    TriPiDetectResult results[16];
    memset(results, 0, sizeof(results));
    DetectExclCtx dctx;
    memset(&dctx, 0, sizeof(dctx));
    dctx.srv     = srv;
    dctx.texts   = texts;
    dctx.lens    = lens;
    dctx.n_texts = n_texts;
    dctx.results = results;

    int rc = tripi_scheduler_run_exclusive(srv->sched, detect_exclusive_cb, &dctx);
    tripi_json_free(j);
    if (rc != 0) {
        pthread_mutex_lock(&srv->stat_mu);
        srv->req_err++;
        pthread_mutex_unlock(&srv->stat_mu);
        (void)send_http_error(conn, 500, "Internal Server Error",
                              dctx.err[0] ? dctx.err : "detection inference failed");
        return;
    }

    TriPiJsonBuf jb;
    tripi_jb_init(&jb, (size_t)n_texts * 512u);
    if (is_batch) {
        tripi_jb_puts(&jb, "{\"results\":[");
        for (int i = 0; i < n_texts; i++) {
            if (i > 0) tripi_jb_putc(&jb, ',');
            tripi_detect_format_json(&jb, &results[i], srv->default_include_stats);
        }
        tripi_jb_puts(&jb, "]}");
    } else {
        tripi_detect_format_json(&jb, &results[0], srv->default_include_stats);
    }
    (void)send_http_json(conn, 200, "OK", jb.buf, jb.len);
    tripi_jb_free(&jb);

    pthread_mutex_lock(&srv->stat_mu);
    srv->req_ok++;
    pthread_mutex_unlock(&srv->stat_mu);
}

/* ============================================================================
 * Ollama Backend Adapter (TriPiOllamaBackend -> ServerState / TriPiScheduler)
 * ============================================================================ */
typedef struct {
    TriPiSchedReq   *sreq;
    TriPiMmPrepared  mprep;
} OllamaReqHandle;

static void ollama_be_get_model_info(void *user, TriPiOllamaModelInfo *out) {
    ServerState *srv = (ServerState *)user;
    memset(out, 0, sizeof(*out));
    snprintf(out->model_name, sizeof(out->model_name), "%s", srv->model_name);
    snprintf(out->arch, sizeof(out->arch), "%s", srv->info.arch);
    const char *active_tmpl = srv->tmpl_override[0]
                            ? srv->tmpl_override
                            : (srv->info.default_template[0] ? srv->info.default_template : srv->info.arch);
    snprintf(out->active_template, sizeof(out->active_template), "%s", active_tmpl);
    snprintf(out->digest, sizeof(out->digest), "%s",
             srv->info.model_fp[0] ? srv->info.model_fp : "000000000000");
    out->size_bytes          = srv->model_file_bytes > 0 ? srv->model_file_bytes : srv->info.kv_bytes;
    out->size_vram           = srv->info.kv_bytes;
    out->tmax                = srv->info.tmax;
    out->H                   = srv->info.H;
    out->nl                  = srv->info.has_loopres ? srv->info.loopres_effective_nl : srv->info.nl;
    out->NH                  = srv->info.NH;
    out->NKV                 = srv->info.NKV;
    out->vocab               = srv->info.vocab;
    out->load_duration_ns    = (int64_t)(srv->info.load_s * 1e9);
    out->has_vision          = (srv->mm != NULL);
    out->has_tools           = (!srv->is_anima && !srv->is_ideogram4 && srv->info.family != TRIPI_FAMILY_PIXELLM);
    out->is_image_gen        = (srv->is_anima || srv->is_ideogram4);
    out->supports_embeddings = false;
    out->default_gp          = srv->default_gp;
}

static int ollama_be_submit(void *user, const TriPiOllamaGenReq *oreq, TriPiOllamaSubmitOut *out,
                            int *err_status, char *err_msg, size_t err_cap) {
    ServerState *srv = (ServerState *)user;
    memset(out, 0, sizeof(*out));
    if (!srv->eng || !srv->sched) {
        if (err_status) *err_status = 503;
        snprintf(err_msg, err_cap, "inference engine unavailable");
        return -1;
    }

    const char *tmpl = srv->tmpl_override[0]
                     ? srv->tmpl_override
                     : (srv->info.default_template[0] ? srv->info.default_template : NULL);

    TriPiMmPrepared mprep;
    memset(&mprep, 0, sizeof(mprep));
    char mm_err[256] = {0};

    bool has_media = (oreq->jmsgs && tripi_mm_messages_have_media(oreq->jmsgs));
    if (has_media) {
        if (!srv->mm) {
            if (err_status) *err_status = 400;
            snprintf(err_msg, err_cap, "vision input received, but loaded model has no --mmproj projector");
            return -1;
        }
        MmPrepExclCtx mctx = { srv->mm, oreq->jmsgs, srv->info.H, &mprep, mm_err, sizeof(mm_err) };
        if (tripi_scheduler_run_exclusive(srv->sched, mm_prepare_excl_fn, &mctx) != 0) {
            tripi_mm_prepared_free(&mprep);
            if (err_status) *err_status = 400;
            snprintf(err_msg, err_cap, "%s", mm_err[0] ? mm_err : "multimodal preprocessing failed");
            return -1;
        }
    }

    TriPiToolRoute route;
    memset(&route, 0, sizeof(route));
    bool enable_think = oreq->enable_thinking;
    bool use_qwen4_prompt = false;
    bool has_tools = (oreq->jtools && oreq->jtools->type == TRIPI_JSON_ARRAY && oreq->jtools->v.arr.len > 0);
    bool has_tool_msgs = false;
    bool parse_tools = false;

    const char *custom_stops[16];
    int n_custom_stops = oreq->n_custom_stops;
    if (n_custom_stops > 12) n_custom_stops = 12;
    for (int i = 0; i < n_custom_stops; i++) custom_stops[i] = oreq->custom_stops[i];

    char *prompt_buf = NULL;
    size_t prompt_len = 0;
    char *prefix_buf = NULL;
    size_t prefix_str_len = 0;

    if (!oreq->raw && oreq->jmsgs) {
        if (!has_media) {
            if (tripi_tools_route(srv->info.arch, tmpl, NULL, enable_think,
                                  oreq->enable_thinking_explicit, NULL, &route) == 0 && route.err == 0) {
                if (route.shell == TRIPI_TOOL_SHELL_QWEN4) enable_think = route.enable_thinking;
            }
            for (size_t i = 0; i < oreq->jmsgs->v.arr.len; i++) {
                const TriPiJson *m = oreq->jmsgs->v.arr.items[i];
                if (!m || m->type != TRIPI_JSON_OBJECT) continue;
                const char *r = tripi_json_get_str(m, "role", "");
                if (strcmp(r, "tool") == 0 || tripi_json_get(m, "tool_calls") != NULL) {
                    has_tool_msgs = true;
                    break;
                }
            }
            if (route.shell != TRIPI_TOOL_SHELL_LEGACY) {
                parse_tools = (oreq->is_chat && (has_tools || has_tool_msgs));
            }
        }

        bool use_tool_prompt = (!has_media && route.shell != TRIPI_TOOL_SHELL_LEGACY &&
                                (route.shell == TRIPI_TOOL_SHELL_QWEN35 ||
                                 route.shell == TRIPI_TOOL_SHELL_GLIMMER ||
                                 has_tools || has_tool_msgs));

        bool o_use_recall = oreq->use_recall_explicit ? oreq->use_recall : (srv->recall_auto && srv->recall != NULL);
        bool o_auto_trig  = (!oreq->use_recall_explicit && o_use_recall);
        ServerRecallInjectResult orres;
        memset(&orres, 0, sizeof(orres));
        TriPiJson *o_recall_jc = NULL;
        char  *o_saved_s = NULL;
        size_t o_saved_len = 0;
        if (oreq->is_chat && o_use_recall && srv->recall && !has_media) {
            server_prepare_recall_for_json_msgs(
                srv, oreq->jmsgs, oreq->jtools, NULL, oreq->jresponse_format,
                use_tool_prompt, &route, tmpl, enable_think,
                oreq->gp.max_new, 0, o_auto_trig,
                &o_recall_jc, &orres);
            if (orres.injected && orres.sources_csv[0]) {
                snprintf(out->recall_sources, sizeof(out->recall_sources), "%s", orres.sources_csv);
            }
        }

        if (use_tool_prompt) {
            size_t pmsgs = tripi_tools_prefix_msg_count(oreq->jmsgs);
            if (route.shell == TRIPI_TOOL_SHELL_GLIMMER) {
                if (pmsgs > 0) {
                    prefix_buf = tripi_tools_render_glimmer(oreq->jmsgs, oreq->jtools, NULL,
                                                            oreq->jresponse_format, route.effort,
                                                            NULL, false, pmsgs, &prefix_str_len);
                }
            } else if (route.shell == TRIPI_TOOL_SHELL_QWEN4) {
                use_qwen4_prompt = true;
                if (pmsgs > 0) {
                    prefix_buf = tripi_tools_render_qwen4(oreq->jmsgs, oreq->jtools, NULL,
                                                          route.format, route.effort,
                                                          false, pmsgs, &prefix_str_len);
                }
            } else if (route.shell == TRIPI_TOOL_SHELL_CHATML) {
                if (pmsgs > 0) {
                    prefix_buf = tripi_tools_render_json_chatml(oreq->jmsgs, oreq->jtools, NULL,
                                                                enable_think, false, pmsgs, &prefix_str_len);
                }
            } else {
                if (pmsgs > 0) {
                    prefix_buf = tripi_tools_render_qwen35(oreq->jmsgs, oreq->jtools, NULL,
                                                           enable_think, false, pmsgs, &prefix_str_len);
                }
            }
            if (o_recall_jc && orres.injected && orres.merged_user) {
                o_saved_s   = o_recall_jc->v.str.s;
                o_saved_len = o_recall_jc->v.str.len;
                o_recall_jc->v.str.s   = orres.merged_user;
                o_recall_jc->v.str.len = orres.merged_len;
            }
            if (route.shell == TRIPI_TOOL_SHELL_GLIMMER) {
                prompt_buf = tripi_tools_render_glimmer(oreq->jmsgs, oreq->jtools, NULL,
                                                        oreq->jresponse_format, route.effort,
                                                        NULL, true, 0, &prompt_len);
            } else if (route.shell == TRIPI_TOOL_SHELL_QWEN4) {
                prompt_buf = tripi_tools_render_qwen4(oreq->jmsgs, oreq->jtools, NULL,
                                                      route.format, route.effort,
                                                      true, 0, &prompt_len);
            } else if (route.shell == TRIPI_TOOL_SHELL_CHATML) {
                prompt_buf = tripi_tools_render_json_chatml(oreq->jmsgs, oreq->jtools, NULL,
                                                            enable_think, true, 0, &prompt_len);
            } else {
                prompt_buf = tripi_tools_render_qwen35(oreq->jmsgs, oreq->jtools, NULL,
                                                       enable_think, true, 0, &prompt_len);
            }
            if (o_recall_jc && o_saved_s) {
                o_recall_jc->v.str.s   = o_saved_s;
                o_recall_jc->v.str.len = o_saved_len;
            }
            if (oreq->jresponse_format && route.shell != TRIPI_TOOL_SHELL_GLIMMER) {
                if (prefix_buf) prefix_buf = tripi_tools_apply_response_format(prefix_buf, &prefix_str_len, oreq->jresponse_format);
                if (prompt_buf) prompt_buf = tripi_tools_apply_response_format(prompt_buf, &prompt_len, oreq->jresponse_format);
            }
        } else {
            size_t nm = has_media ? (size_t)mprep.n_messages : oreq->jmsgs->v.arr.len;
            TriPiChatMessage *msgs = (TriPiChatMessage *)calloc(nm + 2u, sizeof(TriPiChatMessage));
            int out_nm = 0;
            int last_user_idx = -1;
            if (has_media) {
                for (int i = 0; i < mprep.n_messages; i++) {
                    const char *role = mprep.text_msgs[i].role ? mprep.text_msgs[i].role : "user";
                    const char *content = mprep.text_msgs[i].content ? mprep.text_msgs[i].content : "";
                    if (strcmp(role, "user") == 0 && content[0]) last_user_idx = out_nm;
                    msgs[out_nm].role = role;
                    msgs[out_nm].content = content;
                    out_nm++;
                }
            } else {
                for (size_t i = 0; i < nm; i++) {
                    const TriPiJson *m = oreq->jmsgs->v.arr.items[i];
                    if (!m || m->type != TRIPI_JSON_OBJECT) continue;
                    const char *role = tripi_json_get_str(m, "role", "user");
                    const TriPiJson *jc = tripi_json_get(m, "content");
                    const char *content = (jc && jc->type == TRIPI_JSON_STRING) ? jc->v.str.s : "";
                    if (strcmp(role, "user") == 0 && content[0]) last_user_idx = out_nm;
                    msgs[out_nm].role = role;
                    msgs[out_nm].content = content;
                    out_nm++;
                }
            }
            if (last_user_idx > 0 && !has_media) {
                prefix_buf = tripi_chat_render(srv->info.arch, tmpl, msgs, last_user_idx, false, &prefix_str_len);
            }
            if (orres.injected && orres.merged_user && last_user_idx >= 0) {
                msgs[last_user_idx].content = orres.merged_user;
            }
            prompt_buf = tripi_chat_render(srv->info.arch, tmpl, msgs, out_nm, enable_think, &prompt_len);
            free(msgs);
            if (oreq->jresponse_format) {
                if (prefix_buf) prefix_buf = tripi_tools_apply_response_format(prefix_buf, &prefix_str_len, oreq->jresponse_format);
                if (prompt_buf) prompt_buf = tripi_tools_apply_response_format(prompt_buf, &prompt_len, oreq->jresponse_format);
            }
        }
        free(orres.merged_user);

        const char *const *dstops = tripi_chat_stop_strings(srv->info.arch, tmpl);
        if (dstops) {
            for (int k = 0; dstops[k] && n_custom_stops < 16; k++) {
                custom_stops[n_custom_stops++] = dstops[k];
            }
        }
    } else {
        prompt_len = oreq->prompt_len;
        prompt_buf = (char *)malloc(prompt_len + 1u);
        if (prompt_buf) {
            if (prompt_len > 0) memcpy(prompt_buf, oreq->prompt, prompt_len);
            prompt_buf[prompt_len] = '\0';
            if (oreq->jresponse_format) {
                prompt_buf = tripi_tools_apply_response_format(prompt_buf, &prompt_len, oreq->jresponse_format);
            }
        }
    }

    if (!prompt_buf) {
        free(prefix_buf);
        tripi_mm_prepared_free(&mprep);
        if (err_status) *err_status = 500;
        snprintf(err_msg, err_cap, "failed to render prompt");
        return -1;
    }

    TriPiGenParams gp = oreq->gp;
    if (n_custom_stops > 0) {
        gp.stop_strings   = custom_stops;
        gp.n_stop_strings = n_custom_stops;
    }

    char eff_tenant[64];
    if (resolve_http_tenant_id_parts(oreq->auth, oreq->api_key_hdr,
                                     oreq->tenant_hdr, oreq->tenant_hdr_truncated,
                                     "", 0, eff_tenant, sizeof(eff_tenant)) != 0) {
        free(prompt_buf);
        free(prefix_buf);
        tripi_mm_prepared_free(&mprep);
        if (err_status) *err_status = 400;
        snprintf(err_msg, err_cap, "tenant_id exceeds maximum length of 63 bytes");
        return -1;
    }

    const TriPiTokenizer *tok = tripi_engine_tokenizer(srv->eng);
    int32_t *prompt_ids = NULL;
    float   *prompt_embeds = NULL;
    int32_t  n_prompt = 0;
    int32_t  prefix_tok_len = 0;

    if (mprep.has_media) {
        int src = tripi_mm_splice_prompt(
            srv->info.arch, tripi_engine_gguf(srv->eng), tok,
            prompt_buf, prompt_len, &mprep, srv->info.H, srv->info.tmax,
            &prompt_ids, &prompt_embeds, &n_prompt, mm_err, sizeof(mm_err));
        free(prompt_buf);
        free(prefix_buf);
        if (src != 0) {
            free(prompt_ids);
            free(prompt_embeds);
            tripi_mm_prepared_free(&mprep);
            if (err_status) *err_status = 400;
            snprintf(err_msg, err_cap, "%s", mm_err[0] ? mm_err : "failed to splice multimodal embeddings");
            return -1;
        }
    } else {
        n_prompt = tripi_tok_encode(tok, prompt_buf, prompt_len, -1, true, &prompt_ids);
        if (n_prompt > 0 && prefix_buf && prefix_str_len > 0) {
            char tmpl_ns[80];
            if (use_qwen4_prompt) {
                snprintf(tmpl_ns, sizeof(tmpl_ns), "qwen4:%s", route.effort);
            } else {
                snprintf(tmpl_ns, sizeof(tmpl_ns), "%s", tmpl ? tmpl : srv->info.arch);
            }
            PrefixTokNamespace pns = {
                .model_id        = srv->model_name,
                .model_fp        = srv->info.model_fp,
                .template_id     = tmpl_ns,
                .tenant_id       = eff_tenant,
                .conversation_id = "",
                .enable_thinking = enable_think,
            };
            int32_t match = server_prefix_common_len_cached(srv, tok, &pns, prefix_buf, prefix_str_len,
                                                            prompt_ids, n_prompt);
            if (match >= 16 && match < n_prompt) prefix_tok_len = match;
        }
        free(prompt_buf);
        free(prefix_buf);
        if (n_prompt <= 0 || n_prompt >= srv->info.tmax) {
            free(prompt_ids);
            if (err_status) *err_status = 400;
            snprintf(err_msg, err_cap, "prompt empty or exceeds model max context length");
            return -1;
        }
    }

    pthread_mutex_lock(&srv->stat_mu);
    uint64_t seq = ++srv->req_seq;
    pthread_mutex_unlock(&srv->stat_mu);

    TriPiSchedSubmit sub;
    memset(&sub, 0, sizeof(sub));
    sub.prompt_ids           = prompt_ids;
    sub.prompt_embeds        = prompt_embeds;
    sub.n_prompt             = n_prompt;
    sub.prefix_len           = prefix_tok_len;
    sub.save_turn_checkpoint = (oreq->is_chat && !mprep.has_media && prefix_tok_len >= 16);
    sub.stream               = oreq->stream;
    sub.gp                   = gp;
    snprintf(sub.prefix_id.template_id, sizeof(sub.prefix_id.template_id), "%s",
             tmpl ? tmpl : srv->info.arch);
    if (use_qwen4_prompt) {
        snprintf(sub.prefix_id.template_id, sizeof(sub.prefix_id.template_id), "qwen4:%s", route.effort);
    }
    sub.prefix_id.enable_thinking = enable_think;
    if (mprep.has_media) {
        snprintf(sub.prefix_id.media_digest, sizeof(sub.prefix_id.media_digest), "%s", mprep.media_digest);
    }
    snprintf(sub.prefix_id.tenant_id, sizeof(sub.prefix_id.tenant_id), "%s", eff_tenant);
    sub.prefix_id.conversation_id[0] = '\0';
    sub.prefix_id.recall_digest[0]   = '\0';

    TriPiSchedReq *sreq = tripi_scheduler_submit(srv->sched, &sub);
    free(prompt_ids);
    free(prompt_embeds);
    if (!sreq) {
        tripi_mm_prepared_free(&mprep);
        pthread_mutex_lock(&srv->stat_mu);
        srv->req_err++;
        pthread_mutex_unlock(&srv->stat_mu);
        if (err_status) *err_status = 503;
        snprintf(err_msg, err_cap, "scheduler unavailable or shutting down");
        return -1;
    }

    OllamaReqHandle *h = (OllamaReqHandle *)calloc(1, sizeof(OllamaReqHandle));
    if (!h) {
        tripi_sched_req_cancel(sreq, "oom");
        tripi_sched_req_release(sreq);
        tripi_mm_prepared_free(&mprep);
        if (err_status) *err_status = 500;
        snprintf(err_msg, err_cap, "out of memory");
        return -1;
    }
    h->sreq  = sreq;
    h->mprep = mprep;

    out->handle          = h;
    out->parse_tools     = parse_tools;
    out->glimmer_mode    = (oreq->is_chat && route.shell == TRIPI_TOOL_SHELL_GLIMMER);
    out->starts_in_think = enable_think;
    out->req_seq         = seq;
    return 0;
}

static int ollama_be_wake_fd(void *user, void *handle) {
    (void)user;
    OllamaReqHandle *h = (OllamaReqHandle *)handle;
    return h && h->sreq ? tripi_sched_req_wake_fd(h->sreq) : -1;
}

static int ollama_be_drain_chunks(void *user, void *handle, TriPiSseChunkCb cb, void *cb_user) {
    (void)user;
    OllamaReqHandle *h = (OllamaReqHandle *)handle;
    return h && h->sreq ? tripi_sched_req_drain_chunks(h->sreq, cb, cb_user) : -1;
}

static bool ollama_be_is_done(void *user, void *handle) {
    (void)user;
    OllamaReqHandle *h = (OllamaReqHandle *)handle;
    return !h || !h->sreq || tripi_sched_req_is_done(h->sreq);
}

static bool ollama_be_was_cancelled(void *user, void *handle) {
    (void)user;
    OllamaReqHandle *h = (OllamaReqHandle *)handle;
    return h && h->sreq && tripi_sched_req_was_cancelled(h->sreq);
}

static void ollama_be_cancel(void *user, void *handle, const char *reason) {
    (void)user;
    OllamaReqHandle *h = (OllamaReqHandle *)handle;
    if (h && h->sreq) tripi_sched_req_cancel(h->sreq, reason);
}

static int ollama_be_wait_done(void *user, void *handle, char **out_text, size_t *out_text_len,
                               TriPiGenStats *out_stats) {
    ServerState *srv = (ServerState *)user;
    OllamaReqHandle *h = (OllamaReqHandle *)handle;
    if (!h || !h->sreq) return -1;
    if (!out_text) {
        return tripi_sched_req_wait_done(h->sreq, NULL, NULL, out_stats);
    }
    int32_t *gen_ids = NULL;
    int n_gen = 0;
    int rc = tripi_sched_req_wait_done(h->sreq, &gen_ids, &n_gen, out_stats);
    if (rc != 0) {
        free(gen_ids);
        return rc;
    }
    const TriPiTokenizer *tok = tripi_engine_tokenizer(srv->eng);
    size_t tlen = 0;
    char *txt = tripi_tok_decode(tok, gen_ids, n_gen, true, &tlen);
    free(gen_ids);
    *out_text = txt ? txt : strdup("");
    if (out_text_len) *out_text_len = txt ? tlen : 0u;
    return 0;
}

static void ollama_be_release(void *user, void *handle) {
    (void)user;
    OllamaReqHandle *h = (OllamaReqHandle *)handle;
    if (!h) return;
    if (h->sreq) tripi_sched_req_release(h->sreq);
    tripi_mm_prepared_free(&h->mprep);
    free(h);
}

static void ollama_be_record_result(void *user, bool ok, const TriPiGenStats *st) {
    ServerState *srv = (ServerState *)user;
    pthread_mutex_lock(&srv->stat_mu);
    if (ok && st) {
        srv->req_ok++;
        srv->prompt_toks_total += (uint64_t)st->prompt_tokens;
        srv->gen_toks_total    += (uint64_t)st->generated_tokens;
        srv->sum_pp_tps        += st->pp_tps;
        srv->sum_dec_tps       += st->decode_tps;
        srv->infer_runs++;
    } else {
        srv->req_err++;
    }
    pthread_mutex_unlock(&srv->stat_mu);
}

/* ============================================================================
 * HTTP Route Registration (OpenAI /v1/... + TriPi + Ollama /api/...)
 * ============================================================================ */
static void route_on_request(const TriPiHttpReq *req, void *ctx) {
    (void)req;
    ServerState *srv = (ServerState *)ctx;
    pthread_mutex_lock(&srv->stat_mu);
    srv->req_total++;
    pthread_mutex_unlock(&srv->stat_mu);
}

static void route_health(TriPiHttpConn *conn, const TriPiHttpReq *req, void *ctx) {
    (void)req;
    handle_health((ServerState *)ctx, conn);
}
static void route_models(TriPiHttpConn *conn, const TriPiHttpReq *req, void *ctx) {
    (void)req;
    handle_models((ServerState *)ctx, conn);
}
static void route_model_by_id(TriPiHttpConn *conn, const TriPiHttpReq *req, void *ctx) {
    ServerState *srv = (ServerState *)ctx;
    const char *id = req->path + 11;
    if (id[0] && strcmp(id, srv->model_name) == 0) {
        TriPiJsonBuf jb;
        tripi_jb_init(&jb, 512);
        jb_model_object(&jb, srv);
        (void)send_http_json(conn, 200, "OK", jb.buf, jb.len);
        tripi_jb_free(&jb);
    } else {
        (void)send_http_error(conn, 404, "Not Found", "model not found");
    }
}
static void route_metrics(TriPiHttpConn *conn, const TriPiHttpReq *req, void *ctx) {
    (void)req;
    handle_metrics((ServerState *)ctx, conn);
}
static void route_chat_completions(TriPiHttpConn *conn, const TriPiHttpReq *req, void *ctx) {
    handle_completions((ServerState *)ctx, conn, req, true);
}
static void route_completions(TriPiHttpConn *conn, const TriPiHttpReq *req, void *ctx) {
    handle_completions((ServerState *)ctx, conn, req, false);
}
static void route_images_generations(TriPiHttpConn *conn, const TriPiHttpReq *req, void *ctx) {
    handle_images_generations((ServerState *)ctx, conn, req);
}
static void route_detect(TriPiHttpConn *conn, const TriPiHttpReq *req, void *ctx) {
    handle_detect((ServerState *)ctx, conn, req);
}
static void handle_mkkv_page_put(ServerState *srv, TriPiHttpConn *conn, const TriPiHttpReq *req) {
    if (!srv->mkkv_cache || srv->info.family != TRIPI_FAMILY_GEMMA4 || srv->info.global_kv_ring <= 0) {
        (void)send_http_error(conn, 400, "Bad Request", "resident MKKV page cache unavailable on this model");
        return;
    }
    TriPiJson *j = tripi_json_parse(req->body, req->body_len);
    if (!j || j->type != TRIPI_JSON_OBJECT) {
        tripi_json_free(j);
        (void)send_http_error(conn, 400, "Bad Request", "invalid JSON body");
        return;
    }
    const char *handle = "";
    size_t handle_len = 0;
    const TriPiJson *jph = tripi_json_get(j, "page_handle");
    if (jph && jph->type != TRIPI_JSON_NULL && !json_str_clean(jph, &handle, &handle_len)) {
        tripi_json_free(j);
        (void)send_http_error_param(conn, 400, "Bad Request", "page_handle",
                                    "page_handle must be a string without embedded NUL bytes");
        return;
    }
    const char *tenant_js = "";
    size_t tenant_js_len = 0;
    const TriPiJson *jten = tripi_json_get(j, "tenant_id");
    if (jten && jten->type != TRIPI_JSON_NULL && !json_str_clean(jten, &tenant_js, &tenant_js_len)) {
        tripi_json_free(j);
        (void)send_http_error_param(conn, 400, "Bad Request", "tenant_id",
                                    "tenant_id must be a string without embedded NUL bytes");
        return;
    }
    const TriPiJson *jmkkv = tripi_json_get(j, "mongrel_kv_v2_b64");
    if (handle_len > 0 && !tripi_mkkv_cache_handle_valid(handle)) {
        tripi_json_free(j);
        (void)send_http_error_param(conn, 400, "Bad Request", "page_handle",
                                    "page_handle must be 1..64 ASCII [A-Za-z0-9._:-]");
        return;
    }
    if (!jmkkv || jmkkv->type != TRIPI_JSON_STRING || !jmkkv->v.str.s || jmkkv->v.str.len == 0) {
        tripi_json_free(j);
        (void)send_http_error_param(conn, 400, "Bad Request", "mongrel_kv_v2_b64",
                                    "mongrel_kv_v2_b64 must be a non-empty base64 string");
        return;
    }
    char eff_tenant[64];
    if (resolve_http_tenant_id(req, tenant_js, tenant_js_len, eff_tenant, sizeof(eff_tenant)) != 0) {
        tripi_json_free(j);
        (void)send_http_error_param(conn, 400, "Bad Request", "tenant_id",
                                    "tenant_id exceeds maximum length of 63 bytes");
        return;
    }
    uint8_t *blob = NULL;
    size_t blen = 0;
    if (tripi_base64_decode(jmkkv->v.str.s, jmkkv->v.str.len, &blob, &blen) != 0) {
        free(blob);
        tripi_json_free(j);
        (void)send_http_error_param(conn, 400, "Bad Request", "mongrel_kv_v2_b64",
                                    "invalid base64 payload");
        return;
    }
    TriPiMkkvParsed mp;
    char merr[256] = {0};
    if (tripi_mkkv_parse(blob, blen, &mp, merr, sizeof(merr)) != 0 ||
        tripi_mkkv_validate_numeric(&mp, merr, sizeof(merr)) != 0) {
        free(blob);
        tripi_json_free(j);
        (void)send_http_error_param(conn, 400, "Bad Request", "mongrel_kv_v2_b64",
                                    merr[0] ? merr : "invalid MKKV v1/v2 payload");
        return;
    }
    char digest[TRIPI_SHA256_HEX];
    tripi_sha256_bytes_hex(blob, blen, digest);
    char auto_handle[48];
    const char *eff_handle = handle;
    if (handle_len == 0) {
        snprintf(auto_handle, sizeof(auto_handle), "mkkv_%.32s", digest);
        eff_handle = auto_handle;
    }
    bool has_local = tripi_mkkv_scope_has_local(mp.scope_id);
    int prc = tripi_mkkv_cache_put(srv->mkkv_cache, eff_tenant, eff_handle, blob, blen, mp.n_tokens, has_local);
    free(blob);
    if (prc == TRIPI_MKKV_CACHE_ERR_CONFLICT) {
        tripi_json_free(j);
        (void)send_http_error_param(conn, 409, "Conflict", "page_handle",
                                    "immutable page_handle already bound to different MKKV content");
        return;
    }
    if (prc == TRIPI_MKKV_CACHE_ERR_FULL) {
        tripi_json_free(j);
        (void)send_http_error(conn, 507, "Insufficient Storage", "MKKV page cache full or page exceeds cache cap");
        return;
    }
    if (prc == TRIPI_MKKV_CACHE_ERR_OOM) {
        tripi_json_free(j);
        (void)send_http_error(conn, 500, "Internal Server Error", "out of memory allocating MKKV page cache entry");
        return;
    }
    if (prc != TRIPI_MKKV_CACHE_OK) {
        tripi_json_free(j);
        (void)send_http_error(conn, 400, "Bad Request", "invalid MKKV page cache registration parameters");
        return;
    }
    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 320);
    tripi_jb_puts(&jb, "{\"stored\":true,\"page_handle\":");
    tripi_jb_cstr(&jb, eff_handle);
    tripi_jb_puts(&jb, ",\"sha256\":");
    tripi_jb_cstr(&jb, digest);
    tripi_jb_printf(&jb, ",\"bytes\":%zu,\"n_tokens\":%u,\"has_local\":%s}",
                    blen, (unsigned)mp.n_tokens, has_local ? "true" : "false");
    tripi_json_free(j);
    (void)send_http_json(conn, 200, "OK", jb.buf, jb.len);
    tripi_jb_free(&jb);
}

static void handle_mkkv_page_delete(ServerState *srv, TriPiHttpConn *conn, const TriPiHttpReq *req) {
    static const char prefix[] = "/v1/mkkv/pages/";
    const char *handle = req->path + (sizeof(prefix) - 1u);
    if (!srv->mkkv_cache || !tripi_mkkv_cache_handle_valid(handle)) {
        (void)send_http_error_param(conn, 400, "Bad Request", "page_handle",
                                    "invalid mongrel_kv_page_handle");
        return;
    }
    char eff_tenant[64];
    if (resolve_http_tenant_id(req, "", 0, eff_tenant, sizeof(eff_tenant)) != 0) {
        (void)send_http_error_param(conn, 400, "Bad Request", "tenant_id",
                                    "tenant_id exceeds maximum length of 63 bytes");
        return;
    }
    bool deleted = tripi_mkkv_cache_del(srv->mkkv_cache, eff_tenant, handle);
    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 128);
    tripi_jb_printf(&jb, "{\"deleted\":%s,\"page_handle\":", deleted ? "true" : "false");
    tripi_jb_cstr(&jb, handle);
    tripi_jb_putc(&jb, '}');
    (void)send_http_json(conn, 200, "OK", jb.buf, jb.len);
    tripi_jb_free(&jb);
}

static void route_mkkv_page_put(TriPiHttpConn *conn, const TriPiHttpReq *req, void *ctx) {
    handle_mkkv_page_put((ServerState *)ctx, conn, req);
}
static void route_mkkv_page_delete(TriPiHttpConn *conn, const TriPiHttpReq *req, void *ctx) {
    handle_mkkv_page_delete((ServerState *)ctx, conn, req);
}

static void route_recall_ingest(TriPiHttpConn *conn, const TriPiHttpReq *req, void *ctx) {
    handle_recall_ingest((ServerState *)ctx, conn, req);
}
static void route_recall_query(TriPiHttpConn *conn, const TriPiHttpReq *req, void *ctx) {
    handle_recall_query((ServerState *)ctx, conn, req);
}
static void route_recall_compress(TriPiHttpConn *conn, const TriPiHttpReq *req, void *ctx) {
    handle_recall_compress((ServerState *)ctx, conn, req);
}
static void route_recall_range(TriPiHttpConn *conn, const TriPiHttpReq *req, void *ctx) {
    handle_recall_range((ServerState *)ctx, conn, req);
}
static void route_recall_reindex(TriPiHttpConn *conn, const TriPiHttpReq *req, void *ctx) {
    handle_recall_reindex((ServerState *)ctx, conn, req);
}

static int server_init_router(ServerState *srv) {
    TriPiHttpTransport tp = server_http_tp(srv->max_body_bytes, srv->api_key[0] ? srv->api_key : NULL);
    tripi_http_router_init(&srv->router, &tp);
    tripi_http_router_set_logger(&srv->router, NULL, NULL, true);
    srv->router.on_request     = route_on_request;
    srv->router.on_request_ctx = srv;

    /* OpenAI + TriPi endpoints (every registration checked; reject duplicate/shadow/overflow) */
    if (tripi_http_router_add_conn(&srv->router, "GET",    "/health",                false, TRIPI_HTTP_ROUTE_PUBLIC,  route_health,             srv) != 0) return -1;
    if (tripi_http_router_add_conn(&srv->router, "GET",    "/v1/models",             false, TRIPI_HTTP_ROUTE_NONE,    route_models,             srv) != 0) return -1;
    if (tripi_http_router_add_conn(&srv->router, "GET",    "/v1/models/",            true,  TRIPI_HTTP_ROUTE_NONE,    route_model_by_id,        srv) != 0) return -1;
    if (tripi_http_router_add_conn(&srv->router, "GET",    "/metrics",               false, TRIPI_HTTP_ROUTE_METRICS, route_metrics,            srv) != 0) return -1;
    if (tripi_http_router_add_conn(&srv->router, "POST",   "/v1/chat/completions",   false, TRIPI_HTTP_ROUTE_NONE,    route_chat_completions,   srv) != 0) return -1;
    if (tripi_http_router_add_conn(&srv->router, "POST",   "/v1/completions",        false, TRIPI_HTTP_ROUTE_NONE,    route_completions,        srv) != 0) return -1;
    if (tripi_http_router_add_conn(&srv->router, "POST",   "/v1/images/generations", false, TRIPI_HTTP_ROUTE_NONE,    route_images_generations, srv) != 0) return -1;
    if (tripi_http_router_add_conn(&srv->router, "POST",   "/v1/detect",             false, TRIPI_HTTP_ROUTE_NONE,    route_detect,             srv) != 0) return -1;
    if (tripi_http_router_add_conn(&srv->router, "POST",   "/v1/recall/ingest",      false, TRIPI_HTTP_ROUTE_NONE,    route_recall_ingest,      srv) != 0) return -1;
    if (tripi_http_router_add_conn(&srv->router, "POST",   "/v1/recall/query",       false, TRIPI_HTTP_ROUTE_NONE,    route_recall_query,       srv) != 0) return -1;
    if (tripi_http_router_add_conn(&srv->router, "POST",   "/v1/recall/compress",    false, TRIPI_HTTP_ROUTE_NONE,    route_recall_compress,    srv) != 0) return -1;
    if (tripi_http_router_add_conn(&srv->router, "POST",   "/v1/recall/range",       false, TRIPI_HTTP_ROUTE_NONE,    route_recall_range,       srv) != 0) return -1;
    if (tripi_http_router_add_conn(&srv->router, "POST",   "/v1/recall/reindex",     false, TRIPI_HTTP_ROUTE_NONE,    route_recall_reindex,     srv) != 0) return -1;
    if (tripi_http_router_add_conn(&srv->router, "POST",   "/v1/mkkv/pages",         false, TRIPI_HTTP_ROUTE_NONE,    route_mkkv_page_put,      srv) != 0) return -1;
    if (tripi_http_router_add_conn(&srv->router, "DELETE", "/v1/mkkv/pages/",      true,  TRIPI_HTTP_ROUTE_NONE,    route_mkkv_page_delete,   srv) != 0) return -1;

    /* Ollama-compatible /api/... endpoints sharing the same port and scheduler */
    TriPiOllamaBackend obe;
    memset(&obe, 0, sizeof(obe));
    obe.get_model_info = ollama_be_get_model_info;
    obe.submit         = ollama_be_submit;
    obe.wake_fd        = ollama_be_wake_fd;
    obe.drain_chunks   = ollama_be_drain_chunks;
    obe.is_done        = ollama_be_is_done;
    obe.was_cancelled  = ollama_be_was_cancelled;
    obe.cancel         = ollama_be_cancel;
    obe.wait_done      = ollama_be_wait_done;
    obe.release        = ollama_be_release;
    obe.record_result  = ollama_be_record_result;
    obe.embed          = NULL;
    tripi_ollama_ctx_init(&srv->ollama_ctx, &srv->router.tp, &obe, srv);
    if (tripi_ollama_register_routes(&srv->router, &srv->ollama_ctx) != 0) {
        tripi_ollama_ctx_destroy(&srv->ollama_ctx);
        return -1;
    }
    return 0;
}

static void *conn_worker(void *arg) {
    tripi_pin_recall_a520();
    ConnTask *ct = (ConnTask *)arg;
    ServerState *srv = ct->srv;
    int fd   = ct->client_fd;
    int slot = ct->conn_slot;
    free(ct);

    int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));

    TriPiHttpConn conn;
    if (tripi_http_conn_init(&conn, &srv->router.tp, &srv->router.limits, fd) == 0) {
        (void)tripi_http_conn_dispatch_one(&srv->router, &conn);
        tripi_http_conn_destroy(&conn);
    }

    close(fd);
    server_conn_unregister(srv, slot);
    return NULL;
}

static void print_usage(const char *prog) {
    fprintf(stderr,
        "Usage: %s -m <model.gguf> [options]\n"
        "  -m, --model <path>         GGUF model path\n"
        "  --host <ip>                Bind address (default: 127.0.0.1)\n"
        "  --port <n>                 TCP port (default: 8000)\n"
        "  --model-name, --alias <id> Model ID advertised on /v1/models\n"
        "  --jinja                    Accepted for llama-server drop-in compatibility\n"
        "  --api-key <secret>         Optional Bearer / X-API-Key auth secret\n"
        "  --max-body-mb <1..4096>    Maximum HTTP request body size in MiB (default: 32)\n"
        "  --template <name>          Override chat template (chatml, qwen35, qwen4, gemma4, gemma, llama3, ernie4_5, lfm3, flung, zaya1, harmony, muse-glimmer, pixellm, plain)\n"
        "  --lora <path[:scale]>      Optional runtime LoRA (.safetensors, .gguf, or dir; repeatable)\n"
        "  --lora-scale <f>           Scale multiplier for previous (or default) --lora (default: 1.0)\n"
        "  --detect-heads <path|dir>  EcoSlop-9B detector heads (enables POST /v1/detect)\n"
        "  --detect-meta <path>       Optional EcoSlop-9B meta.json calibration override\n"
        "  --npu-cache <dir>          Optional Zhouyi V3 NPU pack directory\n"
        "  --recall-dir <dir>         Optional Cortex-A520 MongrelDB recall directory\n"
        "  --index-dir <path>         Incrementally index directory on startup (enables recall; default DB <path>/.tripi-recall)\n"
        "  --recall-auto              Auto-inject recall on /v1/chat/completions and /api/chat unless use_recall=false\n"
        "  --recall-min-score <f>     Minimum relevance score for recall injection (default: 2.5 with --recall-auto, 0.0 explicit)\n"
        "  --recall-overwrite         Clear recall directory on startup\n"
        "  --recall-top-k <n>         Default recall top-K (default: 4)\n"
        "  --recall-embed-dim <n>     Enable HNSW dense recall embeddings (e.g. 128)\n"
        "  --recall-embed-gguf <path> Optional local GGUF embedding model for HNSW recall\n"
        "  --max-batch <1..8>         Max continuous batch size B (default: 4 on MoE/Qwen4)\n"
        "  --max-slots <1..16>        Slot pool size across active + prefix cache (default: 16)\n"
        "  --max-prefix-slots <0..8>  Max split-prefix checkpoint slots (default: 8)\n"
        "  --checkpoint-dir <dir>     Optional persistent prefix checkpoint directory (0700/0600)\n"
        "  --sse-high-water <bytes>   Pause slow SSE client above queued bytes (default: 65536)\n"
        "  --sse-hard-water <bytes>   Cancel slow SSE client above queued bytes (default: 262144)\n"
        "  --sse-stall-ms <ms>        Cancel paused SSE client after deadline (default: 5000)\n"
        "  --include-tripi-stats      Include tripi_stats field on responses by default\n"
        "  --force-batch              Route batch-capable text requests via continuous batcher\n"
        "  --threads <n>              A720 worker threads (default: 0 = planner auto)\n"
        "  --tmax <n>                 Max context length (default: 4096)\n"
        "  --pixel-quant <auto|bf16|q8> PixelLM-10M weight mode (default: auto/q8)\n"
        "  --pixel-strict             PixelLM-10M strict PyTorch BF16 parity mode\n"
        "  --kv-type <f16|q8_0>       KV cache dtype (default: planner auto)\n"
        "  --kv-window <n>            Bounded KV ring window\n"
        "  --kv-sinks <n>             Attention sink tokens\n"
        "  --long-context-policy <exact|bounded>  Explicit long-context KV policy\n"
        "  --gpu-head-frac <f>        Mali-G720 GPU LM head fraction\n"
        "  --cpu-only / --no-npu / --no-gpu / --no-spec / --npu-force\n"
        "  --eager-npu / --lazy-npu / --log-plan / --placement-autotune\n"
        "  --mtp / --mtp-k <n>        Explicitly enable MTP (built-in MTP defaults to auto; --no-spec disables)\n"
        "  --pld / --pld-k <n>        Enable L1+L2 PLD speculative decoding (default: off)\n"
        "  --eagle3 <path>            Optional Eagle3 GGUF (for gpt-oss)\n"
        "  --drafter <path>           Optional DSpark/DFlash/DFlash2 drafter dir or GGUF\n"
        "  --solospec <dir>           Optional SoloSpec LoRA adapter directory\n"
        "  --mmproj <path>            Optional multimodal mmproj GGUF (Gemma4/Qwen3VL/SigLIP/MuseGlimmer)\n"
        "  --vpu / --no-vpu           Enable/disable Linlon VPU hardware video decoder\n"
        "  --vpu-dev <path>           Linlon VPU device path (default: /dev/video0)\n"
        "  --vision-size <n>          Default aligned vision resolution (default: projector native)\n"
        "  --vision-gpu-frac <f>      Mali-G720 GPU vision fraction (default: 0.24, 0=CPU)\n"
        "  --vision-gpu-mode <bf16|i8> Mali-G720 vision shader mode (default: bf16)\n"
        "  --anima-quant <q8|q4|bf16> Anima DiT weight quantization (default: q8)\n"
        "  --dit <path>               Optional Anima DiT .safetensors override\n"
        "  --sampler <euler|dpmpp2m>  Default Anima sampler (default: euler)\n"
        "  --steps <n>                Default Anima denoising steps (default: 28)\n"
        "  --cfg <f>                  Default Anima CFG scale (default: 4.5)\n"
        "  --teacache <f>             Default Anima TeaCache threshold (default: 0.0)\n"
        "  --vae-tiling               Enable Anima spatial VAE tiling by default\n"
        "  --stream --cache-gib <f>   Enable Tiered NVMe expert streaming\n",
        prog);
}

int main(int argc, char **argv) {
    {
        uint32_t abi_got = 0, abi_exp = 0;
        if (tripi_v2_check_abi(&abi_got, &abi_exp) != 0) {
            fprintf(stderr, "tripi-server: libtripi_v2 ABI mismatch: runtime=0x%08x expected=0x%08x\n", abi_got, abi_exp);
            return 1;
        }
    }
    signal(SIGINT,  on_signal);
    signal(SIGTERM, on_signal);
    signal(SIGPIPE, SIG_IGN);

    TriPiEngineConfig cfg;
    TriPiGenParams gp;
    TriPiSchedulerConfig scfg;
    TriPiAnimaGenConfig acfg;
    TriPiIdeogram4GenConfig i4cfg;
    tripi_engine_config_default(&cfg);
    tripi_gen_params_default(&gp);
    gp.mtp_policy = TRIPI_POLICY_AUTO;
    tripi_scheduler_config_default(&scfg);
    tripi_anima_config_default(&acfg);
    tripi_i4_gen_config_preset(&i4cfg, TRIPI_I4_PRESET_DEFAULT_20);
    const char *image_backend = "auto";
    cfg.eager_npu = 1;
    gp.max_new = 512;

    const char *host       = "127.0.0.1";
    int         port       = 8000;
    const char *model_name = NULL;
    const char *api_key    = NULL;
    const char *tmpl       = NULL;
    const char *recall_dir = NULL;
    const char *index_dir  = NULL;
    bool        recall_ow  = false;
    bool        recall_auto = false;
    double      recall_min_score = TRIPI_RECALL_DEFAULT_MIN_SCORE;
    bool        recall_min_score_explicit = false;
    int         recall_k   = 4;
    int         recall_edim = 0;
    bool        recall_edim_explicit = false;
    const char *recall_egguf = NULL;
    bool        inc_stats  = false;
    const char *mmproj_path = NULL;
    const char *detect_heads = NULL;
    const char *detect_meta  = NULL;
    char        lora_path_bufs[TRIPI_MAX_LORAS][1024];
    int         use_vpu    = -1;
    const char *vpu_dev    = "/dev/video0";
    int         vis_size   = 0;
    float       vis_gfrac  = 0.24f;
    int         vis_gmode  = 1;
    size_t      max_body   = 32u * 1024u * 1024u;

    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        if ((strcmp(a, "-m") == 0 || strcmp(a, "--model") == 0) && i + 1 < argc) cfg.gguf_path = argv[++i];
        else if (strcmp(a, "--host") == 0 && i + 1 < argc) host = argv[++i];
        else if (strcmp(a, "--port") == 0 && i + 1 < argc) port = atoi(argv[++i]);
        else if ((strcmp(a, "--model-name") == 0 || strcmp(a, "--alias") == 0) && i + 1 < argc) model_name = argv[++i];
        else if (strcmp(a, "--jinja") == 0) { /* built-in Qwen3.5 tool template is always active */ }
        else if (strcmp(a, "--api-key") == 0 && i + 1 < argc) api_key = argv[++i];
        else if (strcmp(a, "--template") == 0 && i + 1 < argc) tmpl = argv[++i];
        else if (strcmp(a, "--npu-cache") == 0 && i + 1 < argc) cfg.npu_cache_dir = argv[++i];
        else if (strcmp(a, "--spv-dir") == 0 && i + 1 < argc) cfg.spv_dir = argv[++i];
        else if (strcmp(a, "--eagle3") == 0 && i + 1 < argc) { cfg.eagle3_path = argv[++i]; gp.use_eagle3 = true; }
        else if (strcmp(a, "--mtp-gguf") == 0 && i + 1 < argc) cfg.mtp_gguf_path = argv[++i];
        else if (strcmp(a, "--drafter") == 0 && i + 1 < argc) { cfg.drafter_path = argv[++i]; gp.use_drafter = true; gp.drafter_policy = TRIPI_POLICY_ON; }
        else if (strcmp(a, "--drafter-k") == 0 && i + 1 < argc) gp.drafter_k = atoi(argv[++i]);
        else if (strcmp(a, "--drafter-vocab") == 0 && i + 1 < argc) cfg.drafter_head_vocab = atoi(argv[++i]);
        else if (strcmp(a, "--solospec") == 0 && i + 1 < argc) cfg.solospec_dir = argv[++i];
        else if (strcmp(a, "--lora") == 0 && i + 1 < argc) {
            if (cfg.n_loras >= TRIPI_MAX_LORAS) {
                fprintf(stderr, "[tripi-server] at most %d --lora adapters may be stacked\n", TRIPI_MAX_LORAS);
                return 2;
            }
            float lsc = cfg.lora_scale;
            bool has_sc = false;
            if (tripi_lora_parse_cli_arg(argv[++i], lora_path_bufs[cfg.n_loras],
                                         sizeof(lora_path_bufs[0]), &lsc, &has_sc) != 0) {
                fprintf(stderr, "[tripi-server] invalid --lora argument\n");
                return 2;
            }
            cfg.lora_paths[cfg.n_loras]  = lora_path_bufs[cfg.n_loras];
            cfg.lora_scales[cfg.n_loras] = has_sc ? lsc : cfg.lora_scale;
            cfg.n_loras++;
        }
        else if (strcmp(a, "--lora-scale") == 0 && i + 1 < argc) {
            float sc = strtof(argv[++i], NULL);
            if (cfg.n_loras > 0) cfg.lora_scales[cfg.n_loras - 1] = sc;
            else cfg.lora_scale = sc;
        }
        else if (strcmp(a, "--detect-heads") == 0 && i + 1 < argc) detect_heads = argv[++i];
        else if (strcmp(a, "--detect-meta") == 0 && i + 1 < argc) detect_meta = argv[++i];
        else if (strcmp(a, "--mmproj") == 0 && i + 1 < argc) mmproj_path = argv[++i];
        else if (strcmp(a, "--vpu") == 0) use_vpu = 1;
        else if (strcmp(a, "--no-vpu") == 0) use_vpu = 0;
        else if (strcmp(a, "--vpu-dev") == 0 && i + 1 < argc) vpu_dev = argv[++i];
        else if (strcmp(a, "--vision-size") == 0 && i + 1 < argc) vis_size = atoi(argv[++i]);
        else if (strcmp(a, "--vision-gpu-frac") == 0 && i + 1 < argc) vis_gfrac = strtof(argv[++i], NULL);
        else if (strcmp(a, "--vision-gpu-mode") == 0 && i + 1 < argc) {
            const char *vm = argv[++i];
            vis_gmode = (strcmp(vm, "i8") == 0 || strcmp(vm, "int8") == 0) ? 2 : 1;
        }
        else if (strcmp(a, "--tstream") == 0 && i + 1 < argc) { cfg.tstream_path = argv[++i]; cfg.stream_experts = 1; }
        else if (strcmp(a, "--recall-dir") == 0 && i + 1 < argc) recall_dir = argv[++i];
        else if (strcmp(a, "--index-dir") == 0 && i + 1 < argc) index_dir = argv[++i];
        else if (strcmp(a, "--recall-auto") == 0) recall_auto = true;
        else if (strcmp(a, "--recall-min-score") == 0 && i + 1 < argc) {
            recall_min_score = strtod(argv[++i], NULL);
            recall_min_score_explicit = true;
        }
        else if (strcmp(a, "--recall-overwrite") == 0) recall_ow = true;
        else if (strcmp(a, "--recall-top-k") == 0 && i + 1 < argc) recall_k = atoi(argv[++i]);
        else if (strcmp(a, "--recall-embed-dim") == 0 && i + 1 < argc) {
            recall_edim = atoi(argv[++i]);
            recall_edim_explicit = true;
        }
        else if (strcmp(a, "--recall-embed-gguf") == 0 && i + 1 < argc) recall_egguf = argv[++i];
        else if ((strcmp(a, "--max-batch") == 0 || strcmp(a, "-np") == 0) && i + 1 < argc) scfg.max_batch = atoi(argv[++i]);
        else if (strcmp(a, "--max-slots") == 0 && i + 1 < argc) scfg.max_total_slots = atoi(argv[++i]);
        else if ((strcmp(a, "--max-prefix-slots") == 0 || strcmp(a, "--ctx-checkpoints") == 0) && i + 1 < argc) scfg.max_prefix_slots = atoi(argv[++i]);
        else if (strcmp(a, "--checkpoint-dir") == 0 && i + 1 < argc) scfg.checkpoint_dir = argv[++i];
        else if (strcmp(a, "--sse-high-water") == 0 && i + 1 < argc) scfg.sse_high_water_bytes = (size_t)strtoull(argv[++i], NULL, 10);
        else if (strcmp(a, "--sse-hard-water") == 0 && i + 1 < argc) scfg.sse_hard_water_bytes = (size_t)strtoull(argv[++i], NULL, 10);
        else if (strcmp(a, "--sse-stall-ms") == 0 && i + 1 < argc) scfg.sse_stall_deadline_ms = atoi(argv[++i]);
        else if (strcmp(a, "--include-tripi-stats") == 0) inc_stats = true;
        else if (strcmp(a, "--force-batch") == 0) scfg.force_batch_path = true;
        else if (strcmp(a, "--threads") == 0 && i + 1 < argc) cfg.n_threads = atoi(argv[++i]);
        else if (strcmp(a, "--tmax") == 0 && i + 1 < argc) cfg.tmax = atoi(argv[++i]);
        else if (strcmp(a, "--pixel-quant") == 0 && i + 1 < argc) {
            const char *pq = argv[++i];
            if (strcmp(pq, "bf16") == 0) cfg.pixel_quant_mode = 1;
            else if (strcmp(pq, "q8") == 0 || strcmp(pq, "q8_0") == 0) cfg.pixel_quant_mode = 2;
            else cfg.pixel_quant_mode = 0;
        }
        else if (strcmp(a, "--pixel-strict") == 0) {
            cfg.pixel_strict_parity = 1;
            cfg.pixel_quant_mode = 1;
        }
        else if (strcmp(a, "--kv-type") == 0 && i + 1 < argc) {
            const char *kt = argv[++i];
            cfg.kv_type = (strcmp(kt, "q8_0") == 0 || strcmp(kt, "q8") == 0 || strcmp(kt, "1") == 0) ? 1 : 0;
        }
        else if (strcmp(a, "--kv-window") == 0 && i + 1 < argc) cfg.kv_window = atoi(argv[++i]);
        else if (strcmp(a, "--kv-sinks") == 0 && i + 1 < argc) cfg.kv_sinks = atoi(argv[++i]);
        else if (strcmp(a, "--gpu-head-frac") == 0 && i + 1 < argc) {
            cfg.gpu_head_frac = strtof(argv[++i], NULL);
            cfg.gpu_head_policy = (cfg.gpu_head_frac > 0.0f) ? TRIPI_POLICY_ON : TRIPI_POLICY_OFF;
        }
        else if (strcmp(a, "--split-e") == 0 && i + 1 < argc) cfg.split_e = atoi(argv[++i]);
        else if (strcmp(a, "--cpu-only") == 0) {
            cfg.npu_policy = TRIPI_POLICY_OFF;
            cfg.gpu_head_policy = TRIPI_POLICY_OFF;
            cfg.gpu_head_frac = 0.0f;
            cfg.npu_cache_dir = NULL;
        }
        else if (strcmp(a, "--no-npu") == 0) { cfg.npu_policy = TRIPI_POLICY_OFF; cfg.npu_cache_dir = NULL; }
        else if (strcmp(a, "--no-gpu") == 0) { cfg.gpu_head_policy = TRIPI_POLICY_OFF; cfg.gpu_head_frac = 0.0f; }
        else if (strcmp(a, "--no-spec") == 0) {
            gp.use_mtp = gp.use_pld = gp.use_eagle3 = gp.use_drafter = false;
            gp.mtp_policy = gp.pld_policy = gp.eagle3_policy = gp.drafter_policy = TRIPI_POLICY_OFF;
        }
        else if (strcmp(a, "--npu-force") == 0) cfg.npu_policy = TRIPI_POLICY_ON;
        else if (strcmp(a, "--eager-npu") == 0) cfg.eager_npu = 1;
        else if (strcmp(a, "--lazy-npu") == 0) cfg.eager_npu = 0;
        else if (strcmp(a, "--long-context-policy") == 0 && i + 1 < argc) {
            const char *lcp = argv[++i];
            cfg.bounded_kv_policy = (strcmp(lcp, "bounded") == 0) ? TRIPI_POLICY_ON : TRIPI_POLICY_OFF;
        }
        else if (strcmp(a, "--log-plan") == 0) cfg.log_plan = 1;
        else if (strcmp(a, "--placement-autotune") == 0) setenv("TRIPI_PLACEMENT_AUTOTUNE", "1", 1);
        else if (strcmp(a, "--stream") == 0) cfg.stream_experts = 1;
        else if (strcmp(a, "--cache-gib") == 0 && i + 1 < argc) cfg.cache_gib = strtod(argv[++i], NULL);
        else if (strcmp(a, "--io-backend") == 0 && i + 1 < argc) cfg.io_backend = atoi(argv[++i]);
        else if (strcmp(a, "--prefetch-mode") == 0 && i + 1 < argc) cfg.prefetch_mode = atoi(argv[++i]);
        else if (strcmp(a, "--ple-cache-mb") == 0 && i + 1 < argc) cfg.ple_cache_mib = atoi(argv[++i]);
        else if (strcmp(a, "--mtp") == 0) { gp.use_mtp = true; gp.mtp_policy = TRIPI_POLICY_ON; }
        else if (strcmp(a, "--mtp-k") == 0 && i + 1 < argc) gp.mtp_k = atoi(argv[++i]);
        else if (strcmp(a, "--pld") == 0) gp.use_pld = true;
        else if (strcmp(a, "--pld-k") == 0 && i + 1 < argc) gp.pld_k = atoi(argv[++i]);
        else if (strcmp(a, "--draft-vocab") == 0 && i + 1 < argc) gp.draft_vocab = atoi(argv[++i]);
        else if (strcmp(a, "--max-body-mb") == 0) {
            if (i + 1 >= argc || tripi_http_parse_max_body_mb(argv[++i], &max_body) != 0) {
                fprintf(stderr, "error: --max-body-mb must be an integer in [%u, %u]\n",
                        (unsigned)TRIPI_HTTP_MAX_BODY_MB_MIN, (unsigned)TRIPI_HTTP_MAX_BODY_MB_MAX);
                return 2;
            }
        }
        else if (strcmp(a, "--image-backend") == 0 && i + 1 < argc) {
            image_backend = argv[++i];
            if (strcmp(image_backend, "auto") != 0 &&
                strcmp(image_backend, "anima") != 0 &&
                strcmp(image_backend, "ideogram4") != 0) {
                fprintf(stderr, "error: invalid --image-backend '%s' (expected auto, anima, or ideogram4)\n",
                        image_backend);
                return 2;
            }
        }
        else if (strcmp(a, "--anima-quant") == 0 && i + 1 < argc) {
            const char *aq = argv[++i];
            if (strcmp(aq, "q4") == 0 || strcmp(aq, "q4_t") == 0 || strcmp(aq, "q4t") == 0) acfg.quant = TRIPI_ANIMA_QUANT_Q4;
            else if (strcmp(aq, "bf16") == 0) acfg.quant = TRIPI_ANIMA_QUANT_BF16;
            else acfg.quant = TRIPI_ANIMA_QUANT_Q8;
        }
        else if (strcmp(a, "--dit") == 0 && i + 1 < argc) acfg.dit_path = argv[++i];
        else if (strcmp(a, "--sampler") == 0 && i + 1 < argc) {
            const char *sm = argv[++i];
            if (strcmp(sm, "dpmpp2m") == 0 || strcmp(sm, "dpmpp_2m") == 0) acfg.sampler = TRIPI_ANIMA_SAMPLER_DPMPP2M;
            else acfg.sampler = TRIPI_ANIMA_SAMPLER_EULER;
        }
        else if (strcmp(a, "--steps") == 0 && i + 1 < argc) acfg.steps = atoi(argv[++i]);
        else if (strcmp(a, "--cfg") == 0 && i + 1 < argc) acfg.cfg_scale = strtof(argv[++i], NULL);
        else if (strcmp(a, "--teacache") == 0 && i + 1 < argc) acfg.teacache_thresh = strtof(argv[++i], NULL);
        else if (strcmp(a, "--vae-tiling") == 0) acfg.vae_tiling = true;
        else if (strcmp(a, "-V") == 0 || strcmp(a, "--version") == 0) {
            printf("tripi-server %s (Pure-C11, MongrelDB %s ABI)\n", TRIPI_VERSION, TRIPI_MONGRELDB_VERSION);
            return 0;
        }
        else if (strcmp(a, "-h") == 0 || strcmp(a, "--help") == 0) { print_usage(argv[0]); return 0; }
        else { fprintf(stderr, "error: unknown option %s\n", a); print_usage(argv[0]); return 2; }
    }

    if (!cfg.gguf_path) {
        fprintf(stderr, "error: -m/--model is required\n");
        print_usage(argv[0]);
        return 2;
    }

    ServerState srv;
    memset(&srv, 0, sizeof(srv));
    srv.default_gp                = gp;
    srv.recall_top_k              = recall_k;
    srv.recall_auto               = recall_auto;
    srv.recall_min_score          = recall_min_score;
    srv.recall_min_score_explicit = recall_min_score_explicit;
    srv.default_include_stats     = inc_stats;
    srv.max_body_bytes        = max_body;
    srv.start_time            = tripi_mono_sec();
    srv.mkkv_cache            = tripi_mkkv_cache_create(TRIPI_MKKV_CACHE_DEFAULT_MAX_BYTES,
                                                        TRIPI_MKKV_CACHE_DEFAULT_MAX_ENTRIES);
    pthread_mutex_init(&srv.stat_mu, NULL);
    pthread_mutex_init(&srv.mm_mu, NULL);
    pthread_mutex_init(&srv.ptok_mu, NULL);
    pthread_mutex_init(&srv.conn_mu, NULL);
    pthread_mutex_init(&srv.anima_mu, NULL);
    pthread_cond_init(&srv.conn_cv, NULL);
    srv.accepting = true;
    for (int i = 0; i < 256; i++) srv.conn_fds[i] = -1;
    g_stop_efd = eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
    if (api_key) snprintf(srv.api_key, sizeof(srv.api_key), "%s", api_key);
    if (tmpl)    snprintf(srv.tmpl_override, sizeof(srv.tmpl_override), "%s", tmpl);

    bool is_i4_dir = tripi_i4_is_model_dir(cfg.gguf_path);
    bool use_i4    = (strcmp(image_backend, "ideogram4") == 0) ||
                     (strcmp(image_backend, "auto") == 0 && is_i4_dir);
    bool use_anima = (strcmp(image_backend, "anima") == 0) ||
                     (strcmp(image_backend, "auto") == 0 && !is_i4_dir && tripi_anima_is_model_dir(cfg.gguf_path));

    if (use_i4) {
        srv.is_ideogram4 = true;
        snprintf(srv.anima_dir, sizeof(srv.anima_dir), "%s", cfg.gguf_path);
        i4cfg.n_threads = cfg.n_threads;
        srv.i4_default_cfg = i4cfg;
        srv.anima_default_cfg = acfg;
        srv.anima_default_cfg.width  = i4cfg.width;
        srv.anima_default_cfg.height = i4cfg.height;
        srv.anima_default_cfg.steps  = i4cfg.num_steps;
        srv.anima_default_cfg.cfg_scale = i4cfg.guidance_scale;
        snprintf(srv.info.arch, sizeof(srv.info.arch), "ideogram4");
        srv.info.tmax    = TRIPI_I4_DEFAULT_MAX_TEXT_TOKENS;
        srv.info.has_npu = false;
        if (model_name && model_name[0]) {
            snprintf(srv.model_name, sizeof(srv.model_name), "%s", model_name);
        } else {
            snprintf(srv.model_name, sizeof(srv.model_name), "ideogram-4");
        }
    } else if (use_anima) {
        srv.is_anima = true;
        snprintf(srv.anima_dir, sizeof(srv.anima_dir), "%s", cfg.gguf_path);
        acfg.n_threads    = cfg.n_threads;
        acfg.npu_pack_dir = cfg.npu_cache_dir;
        if (cfg.npu_policy == TRIPI_POLICY_OFF) acfg.use_npu = false;
        if (cfg.gpu_head_policy == TRIPI_POLICY_OFF) acfg.use_gpu = false;
        srv.anima_default_cfg = acfg;
        snprintf(srv.info.arch, sizeof(srv.info.arch), "anima-cosmos-2.9b");
        srv.info.tmax    = TRIPI_ANIMA_TEXT_SEQ_LEN;
        srv.info.has_npu = acfg.use_npu;
        if (model_name && model_name[0]) {
            snprintf(srv.model_name, sizeof(srv.model_name), "%s", model_name);
        } else {
            snprintf(srv.model_name, sizeof(srv.model_name), "anima-gem-2.9b");
        }
    } else {
        srv.eng = tripi_engine_create(&cfg);
        if (!srv.eng) {
            fprintf(stderr, "[tripi-server] failed to initialize model %s\n", cfg.gguf_path);
            return 1;
        }
        tripi_engine_info(srv.eng, &srv.info);
        if (model_name && model_name[0]) {
            snprintf(srv.model_name, sizeof(srv.model_name), "%s", model_name);
        } else {
            const char *slash = strrchr(cfg.gguf_path, '/');
            snprintf(srv.model_name, sizeof(srv.model_name), "%s", slash ? slash + 1 : cfg.gguf_path);
        }

        srv.sched = tripi_scheduler_create(srv.eng, &scfg);
        if (!srv.sched) {
            fprintf(stderr, "[tripi-server] failed to start scheduler\n");
            tripi_engine_destroy(srv.eng);
            return 1;
        }
    }
    srv.archive = tripi_tool_archive_create(256u, 32u * 1024u * 1024u, 2400u, 1200u);

    char auto_recall_dir[1100];
    auto_recall_dir[0] = '\0';
    if (index_dir && index_dir[0]) {
        snprintf(srv.recall_index_dir, sizeof(srv.recall_index_dir), "%s", index_dir);
        size_t il = strlen(srv.recall_index_dir);
        while (il > 1u && srv.recall_index_dir[il - 1u] == '/') srv.recall_index_dir[--il] = '\0';
        if (!recall_dir || !recall_dir[0]) {
            snprintf(auto_recall_dir, sizeof(auto_recall_dir), "%s/.tripi-recall", srv.recall_index_dir);
            recall_dir = auto_recall_dir;
        }
        if (!recall_edim_explicit && recall_edim == 0) recall_edim = 128;
    }

    if (recall_dir && recall_dir[0]) {
        cpu_set_t saved_mask;
        bool has_saved = (pthread_getaffinity_np(pthread_self(), sizeof(saved_mask), &saved_mask) == 0);
        tripi_pin_recall_a520();
        srv.recall = tripi_recall_store_open_ex(recall_dir, NULL, NULL, recall_ow, recall_edim, recall_egguf);
        if (has_saved) (void)pthread_setaffinity_np(pthread_self(), sizeof(saved_mask), &saved_mask);
        if (srv.recall && srv.recall_index_dir[0]) {
            TriPiRecallIndexStats ist;
            memset(&ist, 0, sizeof(ist));
            if (tripi_recall_store_index_path(
                    srv.recall, srv.recall_index_dir,
                    srv.eng ? tripi_engine_tokenizer(srv.eng) : NULL,
                    srv.eng ? tripi_engine_pld(srv.eng) : NULL,
                    1200, 200, 1024u * 1024u,
                    !recall_ow, true, false, &ist) == 0) {
                fprintf(stderr,
                    "[tripi-server] indexed %s -> %s (indexed=%llu unchanged=%llu deleted=%llu chunks=%llu edim=%d in %.1f ms)\n",
                    srv.recall_index_dir, recall_dir,
                    (unsigned long long)ist.files_indexed,
                    (unsigned long long)ist.files_unchanged,
                    (unsigned long long)ist.files_deleted,
                    (unsigned long long)tripi_recall_store_chunk_count(srv.recall),
                    tripi_recall_store_embed_dim(srv.recall),
                    ist.elapsed_ms);
            } else {
                fprintf(stderr, "[tripi-server] warning: failed to index --index-dir %s\n", srv.recall_index_dir);
            }
        }
        if (!srv.recall) {
            fprintf(stderr, "[tripi-server] warning: failed to open recall store at %s\n", recall_dir);
        }
    }
    if (mmproj_path && mmproj_path[0]) {
        char merr[256] = {0};
        srv.mm = tripi_mm_open(mmproj_path, NULL, cfg.spv_dir,
                               use_vpu, vpu_dev, cfg.n_threads > 0 ? cfg.n_threads : 8,
                               vis_gfrac, vis_gmode, vis_size, merr, sizeof(merr));
        if (!srv.mm) {
            fprintf(stderr, "[tripi-server] failed to initialize --mmproj %s: %s\n", mmproj_path, merr);
            tripi_recall_store_close(srv.recall);
            tripi_tool_archive_destroy(srv.archive);
            tripi_scheduler_destroy(srv.sched);
            tripi_engine_destroy(srv.eng);
            return 1;
        }
        tripi_mm_info(srv.mm, &srv.mm_info);
    }
    if (detect_heads && detect_heads[0]) {
        char derr[256] = {0};
        srv.det = tripi_detect_open(detect_heads, detect_meta, srv.info.H, derr, sizeof(derr));
        if (!srv.det) {
            fprintf(stderr, "[tripi-server] failed to load --detect-heads %s: %s\n",
                    detect_heads, derr[0] ? derr : "unknown error");
            tripi_mm_close(srv.mm);
            tripi_recall_store_close(srv.recall);
            tripi_tool_archive_destroy(srv.archive);
            tripi_scheduler_destroy(srv.sched);
            tripi_engine_destroy(srv.eng);
            return 1;
        }
    }

    if (cfg.gguf_path) {
        struct stat st_model;
        if (stat(cfg.gguf_path, &st_model) == 0 && st_model.st_size > 0) {
            srv.model_file_bytes = (uint64_t)st_model.st_size;
        }
    }
    if (server_init_router(&srv) != 0) {
        fprintf(stderr, "[tripi-server] fatal: HTTP route registration failed (duplicate, shadowed, or table overflow)\n");
        if (g_stop_efd >= 0) { close(g_stop_efd); g_stop_efd = -1; }
        tripi_detect_close(srv.det);
        tripi_mm_close(srv.mm);
        tripi_recall_store_close(srv.recall);
        tripi_tool_archive_destroy(srv.archive);
        tripi_mkkv_cache_destroy(srv.mkkv_cache);
        if (srv.sched) tripi_scheduler_destroy(srv.sched);
        if (srv.eng) tripi_engine_destroy(srv.eng);
        return 1;
    }

    int lfd = socket(AF_INET, SOCK_STREAM, 0);
    if (lfd < 0) {
        fprintf(stderr, "[tripi-server] socket() failed: %s\n", strerror(errno));
        tripi_detect_close(srv.det);
        tripi_mm_close(srv.mm);
        tripi_recall_store_close(srv.recall);
        tripi_tool_archive_destroy(srv.archive);
        tripi_scheduler_destroy(srv.sched);
        tripi_engine_destroy(srv.eng);
        return 1;
    }
    int opt = 1;
    setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port   = htons((uint16_t)port);
    if (inet_pton(AF_INET, host, &addr.sin_addr) != 1) {
        addr.sin_addr.s_addr = INADDR_ANY;
    }
    if (bind(lfd, (struct sockaddr *)&addr, sizeof(addr)) != 0 || listen(lfd, 64) != 0) {
        fprintf(stderr, "[tripi-server] bind/listen on %s:%d failed: %s\n", host, port, strerror(errno));
        close(lfd);
        tripi_detect_close(srv.det);
        tripi_mm_close(srv.mm);
        tripi_recall_store_close(srv.recall);
        tripi_tool_archive_destroy(srv.archive);
        tripi_scheduler_destroy(srv.sched);
        tripi_engine_destroy(srv.eng);
        return 1;
    }

    TriPiSchedStats sst;
    memset(&sst, 0, sizeof(sst));
    if (srv.sched) tripi_scheduler_stats(srv.sched, &sst);
    double rss = 0, hwm = 0;
    tripi_proc_mem_mib(&rss, &hwm);
    const char *mtp_pol_s = (gp.mtp_policy == TRIPI_POLICY_ON) ? "on"
                          : ((gp.mtp_policy == TRIPI_POLICY_AUTO) ? "auto"
                             : (gp.use_mtp ? "on" : "off"));
    const char *active_tmpl = srv.tmpl_override[0]
                            ? srv.tmpl_override
                            : (srv.info.default_template[0] ? srv.info.default_template : srv.info.arch);
    fprintf(stderr,
            "[tripi-server] Pure-C server listening on http://%s:%d (model=%s arch=%s template=%s "
            "load=%.1fms eff_B=%d npu=%d gpu_head=%d mtp_policy=%s has_mtp=%d pld=%d recall=%d",
            host, port, srv.model_name, srv.info.arch, active_tmpl, srv.info.load_s * 1e3,
            sst.effective_batch_cap,
            srv.info.has_npu ? 1 : 0, srv.info.has_gpu_head ? 1 : 0,
            mtp_pol_s, srv.info.has_mtp ? 1 : 0, gp.use_pld ? 1 : 0,
            srv.recall ? 1 : 0);
    if (srv.info.has_loopres) {
        fprintf(stderr, " loopres=R%d(L%d..%d->%dL)",
                srv.info.loopres_num_loops, srv.info.loopres_loop_start,
                srv.info.loopres_loop_end, srv.info.loopres_effective_nl);
    }
    fprintf(stderr, " rss=%.1f MiB)\n", rss);

    while (!g_shutdown) {
        struct pollfd pfds[2];
        pfds[0].fd = lfd;        pfds[0].events = POLLIN; pfds[0].revents = 0;
        pfds[1].fd = g_stop_efd; pfds[1].events = POLLIN; pfds[1].revents = 0;
        int nfds = (g_stop_efd >= 0) ? 2 : 1;
        int pr = poll(pfds, (nfds_t)nfds, (g_stop_efd >= 0) ? -1 : 200);
        if (pr <= 0 || g_shutdown) continue;
        if (!(pfds[0].revents & POLLIN)) continue;
        int cfd = accept(lfd, NULL, NULL);
        if (cfd < 0) continue;
        int slot = server_conn_register(&srv, cfd);
        if (slot < 0) {
            close(cfd);
            continue;
        }
        ConnTask *ct = (ConnTask *)malloc(sizeof(ConnTask));
        if (!ct) {
            server_conn_unregister(&srv, slot);
            close(cfd);
            continue;
        }
        ct->srv       = &srv;
        ct->client_fd = cfd;
        ct->conn_slot = slot;
        pthread_t th;
        pthread_attr_t attr;
        pthread_attr_init(&attr);
        pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED);
        if (pthread_create(&th, &attr, conn_worker, ct) != 0) {
            free(ct);
            server_conn_unregister(&srv, slot);
            close(cfd);
        }
        pthread_attr_destroy(&attr);
    }

    fprintf(stderr, "[tripi-server] shutting down cleanly...\n");
    close(lfd);
    /* Stop scheduler first so any active inference or waiting SSE worker unblocks immediately */
    if (srv.sched) tripi_scheduler_stop(srv.sched);

    pthread_mutex_lock(&srv.conn_mu);
    srv.accepting = false;
    for (int i = 0; i < 256; i++) {
        if (srv.conn_fds[i] >= 0) shutdown(srv.conn_fds[i], SHUT_RDWR);
    }
    while (srv.active_conns > 0) {
        pthread_cond_wait(&srv.conn_cv, &srv.conn_mu);
    }
    pthread_mutex_unlock(&srv.conn_mu);

    if (g_stop_efd >= 0) { close(g_stop_efd); g_stop_efd = -1; }
    tripi_ollama_ctx_destroy(&srv.ollama_ctx);
    tripi_detect_close(srv.det);
    tripi_mm_close(srv.mm);
    tripi_recall_store_close(srv.recall);
    tripi_tool_archive_destroy(srv.archive);
    tripi_mkkv_cache_destroy(srv.mkkv_cache);
    srv.mkkv_cache = NULL;
    if (srv.sched) tripi_scheduler_destroy(srv.sched);
    if (srv.eng) tripi_engine_destroy(srv.eng);
    for (int i = 0; i < TRIPI_PTOK_CACHE_SLOTS; i++) {
        free(srv.ptok_cache[i].ids);
        srv.ptok_cache[i].ids = NULL;
    }
    pthread_cond_destroy(&srv.conn_cv);
    pthread_mutex_destroy(&srv.anima_mu);
    pthread_mutex_destroy(&srv.conn_mu);
    pthread_mutex_destroy(&srv.ptok_mu);
    pthread_mutex_destroy(&srv.mm_mu);
    pthread_mutex_destroy(&srv.stat_mu);
    return 0;
}
