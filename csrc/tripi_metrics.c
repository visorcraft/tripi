/*
 * tripi_metrics.c - Server-Only Metrics Registry, Single-Observation Request Lifecycle
 *                   Observer, Prometheus 0.0.4 + Legacy JSON Renderers, and Opt-In
 *                   Asynchronous OTLP/HTTP JSON Trace Exporter (Task H3 / S5-ready).
 *
 * Strictly server-side: never exported via libtripi_engine.map, never calls abort()/exit().
 */
#define _GNU_SOURCE

#include "tripi_metrics.h"
#include "tripi_version.h"

#include <arpa/inet.h>
#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <netdb.h>
#include <netinet/in.h>
#include <poll.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/eventfd.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>

/* ============================================================================
 * Histogram Bucket Definitions
 * ============================================================================ */

static const double kStdBounds[TRIPI_METRICS_STD_BUCKETS] = {
    0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 60.0
};

static const char *const kStdBoundLabels[TRIPI_METRICS_STD_BUCKETS] = {
    "0.005", "0.01", "0.025", "0.05", "0.1", "0.25", "0.5",
    "1", "2", "5", "10", "30", "60"
};

static const double kItlBounds[TRIPI_METRICS_ITL_BUCKETS] = {
    0.002, 0.005, 0.01, 0.015, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0
};

static const char *const kItlBoundLabels[TRIPI_METRICS_ITL_BUCKETS] = {
    "0.002", "0.005", "0.01", "0.015", "0.025", "0.05",
    "0.1", "0.25", "0.5", "1", "2", "5"
};

/* ============================================================================
 * Clock & Lock-Free Trace ID Generator
 * ============================================================================ */

static _Atomic uint64_t g_trace_rng_seq = 0;

uint64_t tripi_metrics_now_mono_ns(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0u;
    if (ts.tv_sec < 0 || ts.tv_nsec < 0) return 0u;
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

uint64_t tripi_metrics_now_unix_ns(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_REALTIME, &ts) != 0) return 0u;
    if (ts.tv_sec < 0 || ts.tv_nsec < 0) return 0u;
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static uint64_t next_trace_u64(uint64_t salt) {
    uint64_t seq = atomic_fetch_add_explicit(&g_trace_rng_seq, 1ULL, memory_order_relaxed);
    uint64_t v = splitmix64(seq ^ salt ^ ((uint64_t)getpid() << 32) ^ tripi_metrics_now_mono_ns());
    return v ? v : 1ULL;
}

static void generate_trace_and_span_ids(uint8_t trace_id[16], uint8_t span_id[8],
                                        const void *addr_salt) {
    uint64_t hi = next_trace_u64((uint64_t)(uintptr_t)addr_salt);
    uint64_t lo = next_trace_u64(hi ^ 0xa5a5a5a5a5a5a5a5ULL);
    uint64_t sp = next_trace_u64(lo ^ 0x5a5a5a5a5a5a5a5aULL);
    for (int i = 0; i < 8; i++) {
        trace_id[i]     = (uint8_t)((hi >> (56 - 8 * i)) & 0xffu);
        trace_id[8 + i] = (uint8_t)((lo >> (56 - 8 * i)) & 0xffu);
        span_id[i]      = (uint8_t)((sp >> (56 - 8 * i)) & 0xffu);
    }
}

static double sanitize_finite(double v) {
    if (!isfinite(v)) return 0.0;
    if (v == 0.0) return 0.0; /* eliminate -0.0 */
    return v;
}

static double sanitize_finite_nonneg(double v) {
    if (!isfinite(v) || v <= 0.0) return 0.0;
    return v;
}

/* ============================================================================
 * Enum String & Bounded Normalization Helpers
 * ============================================================================ */

const char *tripi_metrics_api_str(TriPiMetricsApi api) {
    switch (api) {
        case TRIPI_METRICS_API_OPENAI:    return "openai";
        case TRIPI_METRICS_API_OLLAMA:    return "ollama";
        case TRIPI_METRICS_API_ANTHROPIC: return "anthropic";
        case TRIPI_METRICS_API_GEMINI:    return "gemini";
        case TRIPI_METRICS_API_ADMIN:     return "admin";
        case TRIPI_METRICS_API_SYSTEM:    return "system";
        case TRIPI_METRICS_API_UNKNOWN:
        default:                          return "unknown";
    }
}

const char *tripi_metrics_transport_outcome_str(TriPiMetricsTransportOutcome o) {
    switch (o) {
        case TRIPI_METRICS_TRANSPORT_OK:                return "ok";
        case TRIPI_METRICS_TRANSPORT_CLIENT_ERROR:      return "client_error";
        case TRIPI_METRICS_TRANSPORT_SERVER_ERROR:      return "server_error";
        case TRIPI_METRICS_TRANSPORT_CLIENT_DISCONNECT: return "client_disconnect";
        case TRIPI_METRICS_TRANSPORT_TIMEOUT:           return "timeout";
        case TRIPI_METRICS_TRANSPORT_WRITE_ERROR:       return "write_error";
        case TRIPI_METRICS_TRANSPORT_PROTOCOL_ERROR:    return "protocol_error";
        default:                                        return "write_error";
    }
}

const char *tripi_metrics_status_bucket_str(TriPiMetricsStatusBucket b) {
    switch (b) {
        case TRIPI_METRICS_STATUS_NONE:  return "0";
        case TRIPI_METRICS_STATUS_200:   return "200";
        case TRIPI_METRICS_STATUS_202:   return "202";
        case TRIPI_METRICS_STATUS_204:   return "204";
        case TRIPI_METRICS_STATUS_400:   return "400";
        case TRIPI_METRICS_STATUS_401:   return "401";
        case TRIPI_METRICS_STATUS_403:   return "403";
        case TRIPI_METRICS_STATUS_404:   return "404";
        case TRIPI_METRICS_STATUS_405:   return "405";
        case TRIPI_METRICS_STATUS_408:   return "408";
        case TRIPI_METRICS_STATUS_409:   return "409";
        case TRIPI_METRICS_STATUS_413:   return "413";
        case TRIPI_METRICS_STATUS_414:   return "414";
        case TRIPI_METRICS_STATUS_429:   return "429";
        case TRIPI_METRICS_STATUS_431:   return "431";
        case TRIPI_METRICS_STATUS_500:   return "500";
        case TRIPI_METRICS_STATUS_501:   return "501";
        case TRIPI_METRICS_STATUS_503:   return "503";
        case TRIPI_METRICS_STATUS_505:   return "505";
        case TRIPI_METRICS_STATUS_OTHER:
        default:                         return "other";
    }
}

TriPiMetricsStatusBucket tripi_metrics_status_bucket_from_code(int http_status) {
    switch (http_status) {
        case 0:   return TRIPI_METRICS_STATUS_NONE;
        case 200: return TRIPI_METRICS_STATUS_200;
        case 202: return TRIPI_METRICS_STATUS_202;
        case 204: return TRIPI_METRICS_STATUS_204;
        case 400: return TRIPI_METRICS_STATUS_400;
        case 401: return TRIPI_METRICS_STATUS_401;
        case 403: return TRIPI_METRICS_STATUS_403;
        case 404: return TRIPI_METRICS_STATUS_404;
        case 405: return TRIPI_METRICS_STATUS_405;
        case 408: return TRIPI_METRICS_STATUS_408;
        case 409: return TRIPI_METRICS_STATUS_409;
        case 413: return TRIPI_METRICS_STATUS_413;
        case 414: return TRIPI_METRICS_STATUS_414;
        case 429: return TRIPI_METRICS_STATUS_429;
        case 431: return TRIPI_METRICS_STATUS_431;
        case 500: return TRIPI_METRICS_STATUS_500;
        case 501: return TRIPI_METRICS_STATUS_501;
        case 503: return TRIPI_METRICS_STATUS_503;
        case 505: return TRIPI_METRICS_STATUS_505;
        default:  return TRIPI_METRICS_STATUS_OTHER;
    }
}

const char *tripi_metrics_infer_outcome_str(TriPiMetricsInferOutcome o) {
    switch (o) {
        case TRIPI_METRICS_INFER_OK:        return "ok";
        case TRIPI_METRICS_INFER_LENGTH:    return "length";
        case TRIPI_METRICS_INFER_CANCELLED: return "cancelled";
        case TRIPI_METRICS_INFER_TIMEOUT:   return "timeout";
        case TRIPI_METRICS_INFER_REJECTED:  return "rejected";
        case TRIPI_METRICS_INFER_ERROR:
        default:                            return "error";
    }
}

const char *tripi_metrics_spec_bypass_str(TriPiMetricsSpecBypassReason r) {
    switch (r) {
        case TRIPI_METRICS_SPEC_BYPASS_DISABLED:   return "disabled";
        case TRIPI_METRICS_SPEC_BYPASS_INELIGIBLE: return "ineligible";
        case TRIPI_METRICS_SPEC_BYPASS_POLICY:     return "policy";
        case TRIPI_METRICS_SPEC_BYPASS_CAPABILITY: return "capability";
        case TRIPI_METRICS_SPEC_BYPASS_GATE:       return "gate";
        case TRIPI_METRICS_SPEC_BYPASS_OTHER:
        default:                                   return "other";
    }
}

const char *tripi_metrics_queue_reject_str(TriPiMetricsQueueRejectReason r) {
    switch (r) {
        case TRIPI_METRICS_QREJECT_FULL:         return "full";
        case TRIPI_METRICS_QREJECT_TENANT_LIMIT: return "tenant_limit";
        case TRIPI_METRICS_QREJECT_DRAINING:     return "draining";
        case TRIPI_METRICS_QREJECT_SHUTDOWN:     return "shutdown";
        case TRIPI_METRICS_QREJECT_OOM:          return "oom";
        case TRIPI_METRICS_QREJECT_OTHER:
        default:                                 return "other";
    }
}

const char *tripi_metrics_model_state_str(TriPiMetricsModelState s) {
    switch (s) {
        case TRIPI_METRICS_MODEL_STATE_EMPTY:     return "empty";
        case TRIPI_METRICS_MODEL_STATE_LOADING:   return "loading";
        case TRIPI_METRICS_MODEL_STATE_READY:     return "ready";
        case TRIPI_METRICS_MODEL_STATE_DRAINING:  return "draining";
        case TRIPI_METRICS_MODEL_STATE_RELOADING: return "reloading";
        case TRIPI_METRICS_MODEL_STATE_FAULTED:   return "faulted";
        default:                                  return "unknown";
    }
}

static void copy_bounded(char *dst, size_t dst_cap, const char *src) {
    if (!dst || dst_cap == 0u) return;
    if (!src) {
        dst[0] = '\0';
        return;
    }
    size_t len = strlen(src);
    if (len >= dst_cap) len = dst_cap - 1u;
    if (len > 0u) memcpy(dst, src, len);
    dst[len] = '\0';
}

/* Known static canonical routes (never includes raw query strings or dynamic IDs). */
static const char *const kCanonicalRoutes[] = {
    "/health",
    "/ready",
    "/metrics",
    "/metrics/prometheus",
    "/props",
    "/slots",
    "/tokenize",
    "/detokenize",
    "/infill",
    "/embedding",
    "/rerank",
    "/v1/models",
    "/v1/chat/completions",
    "/v1/completions",
    "/v1/responses",
    "/v1/messages",
    "/v1/messages/count_tokens",
    "/v1/embeddings",
    "/v1/rerank",
    "/v1/images/generations",
    "/v1/images/edits",
    "/v1/images/variations",
    "/v1/audio/transcriptions",
    "/v1/audio/translations",
    "/v1/audio/speech",
    "/v1/videos/generations",
    "/v1/internal/checkpoints/export",
    "/v1/internal/checkpoints/import",
    "/v1/detect",
    "/v1/recall/ingest",
    "/v1/recall/query",
    "/v1/recall/compress",
    "/v1/recall/range",
    "/v1/recall/reindex",
    "/v1/mongrelkv/pages",
    "/v1/memory/session",
    "/v1/files",
    "/v1/batches",
    "/v1/admin/drain",
    "/v1/admin/resume",
    "/api/version",
    "/api/tags",
    "/api/ps",
    "/api/show",
    "/api/generate",
    "/api/chat",
    "/api/embed",
    "/api/embeddings",
    "/api/create",
    "/api/copy",
    "/api/delete",
    "/api/pull",
    "/api/push",
};

static bool has_prefix_n(const char *s, size_t slen, const char *pfx) {
    size_t plen = strlen(pfx);
    return slen >= plen && memcmp(s, pfx, plen) == 0;
}

static bool has_suffix_n(const char *s, size_t slen, const char *sfx) {
    size_t flen = strlen(sfx);
    return slen >= flen && memcmp(s + slen - flen, sfx, flen) == 0;
}

void tripi_metrics_normalize_route(const char *raw_path, char *out, size_t out_cap) {
    if (!out || out_cap == 0u) return;
    if (!raw_path || raw_path[0] != '/') {
        copy_bounded(out, out_cap, "_other");
        return;
    }

    /* Strip query string '?' and fragment '#' immediately so secrets/params never leak. */
    size_t plen = 0u;
    while (raw_path[plen] != '\0' && raw_path[plen] != '?' && raw_path[plen] != '#') {
        unsigned char c = (unsigned char)raw_path[plen];
        if (c < 0x20u || c == 0x7fu || c == ' ') {
            copy_bounded(out, out_cap, "_other");
            return;
        }
        plen++;
    }
    /* Strip single trailing slash unless path is "/" */
    if (plen > 1u && raw_path[plen - 1u] == '/') plen--;

    /* Exact match against canonical static routes. */
    for (size_t i = 0; i < sizeof(kCanonicalRoutes) / sizeof(kCanonicalRoutes[0]); i++) {
        size_t rlen = strlen(kCanonicalRoutes[i]);
        if (plen == rlen && memcmp(raw_path, kCanonicalRoutes[i], rlen) == 0) {
            copy_bounded(out, out_cap, kCanonicalRoutes[i]);
            return;
        }
    }

    /* Parameterized route templates (collapse all dynamic segments to {id} / {digest}). */
    if (has_prefix_n(raw_path, plen, "/v1/admin/models/")) {
        if (has_suffix_n(raw_path, plen, "/unload") && plen > strlen("/v1/admin/models//unload")) {
            copy_bounded(out, out_cap, "/v1/admin/models/{id}/unload");
            return;
        }
        if (has_suffix_n(raw_path, plen, "/reload") && plen > strlen("/v1/admin/models//reload")) {
            copy_bounded(out, out_cap, "/v1/admin/models/{id}/reload");
            return;
        }
        copy_bounded(out, out_cap, "_other");
        return;
    }
    if (has_prefix_n(raw_path, plen, "/v1/models/") && plen > strlen("/v1/models/")) {
        copy_bounded(out, out_cap, "/v1/models/{id}");
        return;
    }
    if (has_prefix_n(raw_path, plen, "/v1/mongrelkv/pages/") && plen > strlen("/v1/mongrelkv/pages/")) {
        copy_bounded(out, out_cap, "/v1/mongrelkv/pages/{id}");
        return;
    }
    if (has_prefix_n(raw_path, plen, "/v1beta/models/") && plen > strlen("/v1beta/models/")) {
        copy_bounded(out, out_cap, "/v1beta/models/{id}");
        return;
    }
    if (has_prefix_n(raw_path, plen, "/v1/files/") && plen > strlen("/v1/files/")) {
        copy_bounded(out, out_cap, "/v1/files/{id}");
        return;
    }
    if (has_prefix_n(raw_path, plen, "/v1/batches/") && plen > strlen("/v1/batches/")) {
        copy_bounded(out, out_cap, "/v1/batches/{id}");
        return;
    }
    if (has_prefix_n(raw_path, plen, "/v1/videos/generations/") && plen > strlen("/v1/videos/generations/")) {
        if (has_suffix_n(raw_path, plen, "/content") && plen > strlen("/v1/videos/generations//content")) {
            copy_bounded(out, out_cap, "/v1/videos/generations/{id}/content");
            return;
        }
        copy_bounded(out, out_cap, "/v1/videos/generations/{id}");
        return;
    }
    if (has_prefix_n(raw_path, plen, "/api/blobs/") && plen > strlen("/api/blobs/")) {
        copy_bounded(out, out_cap, "/api/blobs/{digest}");
        return;
    }

    /* All unknown / scanner / arbitrary paths collapse to "_other". */
    copy_bounded(out, out_cap, "_other");
}

/* ============================================================================
 * Output Formatting Buffer (snprintf Exact Required-Length Semantics)
 * ============================================================================ */

typedef struct {
    char  *buf;
    size_t cap;
    size_t pos;
} FmtBuf;

static void fb_init(FmtBuf *fb, char *buf, size_t cap) {
    fb->buf = buf;
    fb->cap = cap;
    fb->pos = 0u;
    if (buf && cap > 0u) buf[0] = '\0';
}

static void fb_append_n(FmtBuf *fb, const char *s, size_t n) {
    if (!s || n == 0u) return;
    if (fb->buf && fb->cap > 0u && fb->pos < fb->cap - 1u) {
        size_t avail = (fb->cap - 1u) - fb->pos;
        size_t take = n < avail ? n : avail;
        memcpy(fb->buf + fb->pos, s, take);
    }
    fb->pos += n;
}

static void fb_puts(FmtBuf *fb, const char *s) {
    if (!s) return;
    fb_append_n(fb, s, strlen(s));
}

static void fb_putc(FmtBuf *fb, char c) {
    fb_append_n(fb, &c, 1u);
}

static void fb_printf(FmtBuf *fb, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
static void fb_printf(FmtBuf *fb, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    int n = 0;
    if (fb->buf && fb->cap > 0u && fb->pos < fb->cap) {
        size_t avail = fb->cap - fb->pos;
        n = vsnprintf(fb->buf + fb->pos, avail, fmt, ap);
    } else {
        n = vsnprintf(NULL, 0, fmt, ap);
    }
    va_end(ap);
    if (n > 0) fb->pos += (size_t)n;
}

static size_t fb_finish(FmtBuf *fb) {
    if (fb->buf && fb->cap > 0u) {
        size_t end = fb->pos < (fb->cap - 1u) ? fb->pos : (fb->cap - 1u);
        fb->buf[end] = '\0';
    }
    return fb->pos;
}

/* Prometheus 0.0.4 label value escaping: \ -> \\, " -> \", \n -> \n.
 * Non-printable ASCII control bytes (< 0x20, 0x7f) other than \n are replaced with '_'. */
static void fb_prom_label_val(FmtBuf *fb, const char *s) {
    if (!s) return;
    for (const unsigned char *p = (const unsigned char *)s; *p != '\0'; p++) {
        unsigned char c = *p;
        if (c == '\\') {
            fb_append_n(fb, "\\\\", 2u);
        } else if (c == '"') {
            fb_append_n(fb, "\\\"", 2u);
        } else if (c == '\n') {
            fb_append_n(fb, "\\n", 2u);
        } else if (c < 0x20u || c == 0x7fu) {
            fb_putc(fb, '_');
        } else {
            fb_putc(fb, (char)c);
        }
    }
}

size_t tripi_metrics_escape_prom_label(const char *src, char *dst, size_t dst_cap) {
    FmtBuf fb;
    fb_init(&fb, dst, dst_cap);
    fb_prom_label_val(&fb, src);
    return fb_finish(&fb);
}

/* RFC 8259 JSON quoted string writer. */
static void fb_json_str(FmtBuf *fb, const char *s) {
    fb_putc(fb, '"');
    if (s) {
        for (const unsigned char *p = (const unsigned char *)s; *p != '\0'; p++) {
            unsigned char c = *p;
            switch (c) {
                case '"':  fb_append_n(fb, "\\\"", 2u); break;
                case '\\': fb_append_n(fb, "\\\\", 2u); break;
                case '\b': fb_append_n(fb, "\\b", 2u); break;
                case '\f': fb_append_n(fb, "\\f", 2u); break;
                case '\n': fb_append_n(fb, "\\n", 2u); break;
                case '\r': fb_append_n(fb, "\\r", 2u); break;
                case '\t': fb_append_n(fb, "\\t", 2u); break;
                default:
                    if (c < 0x20u) {
                        fb_printf(fb, "\\u%04x", (unsigned)c);
                    } else {
                        fb_putc(fb, (char)c);
                    }
                    break;
            }
        }
    }
    fb_putc(fb, '"');
}

/* ============================================================================
 * OTLP Redaction Filter (Secrets & Prompts Never Leave Process in Traces)
 * ============================================================================ */

static bool str_contains_ci(const char *hay, const char *needle) {
    if (!hay || !needle || !needle[0]) return false;
    size_t nlen = strlen(needle);
    for (const char *p = hay; *p != '\0'; p++) {
        size_t i = 0u;
        while (i < nlen && p[i] != '\0' &&
               tolower((unsigned char)p[i]) == tolower((unsigned char)needle[i])) {
            i++;
        }
        if (i == nlen) return true;
    }
    return false;
}

static bool is_sensitive_attr_key(const char *key) {
    if (!key || !key[0]) return true;
    static const char *const kSensitiveKeys[] = {
        "secret",
        "password",
        "passwd",
        "authorization",
        "api_key",
        "apikey",
        "x-api-key",
        "credential",
        "cookie",
        "private_key",
        "bearer",
        "access_token",
        "refresh_token",
        "session_token",
        "auth_token",
        "prompt",
        "messages",
        "completion",
        "request_body",
        "response_body",
        "raw_body",
        "payload",
        "user_input",
        "content",
    };
    for (size_t i = 0; i < sizeof(kSensitiveKeys) / sizeof(kSensitiveKeys[0]); i++) {
        if (str_contains_ci(key, kSensitiveKeys[i])) return true;
    }
    return false;
}

static bool match_prefix_ci(const char *s, const char *pfx) {
    while (*pfx) {
        if (tolower((unsigned char)*s) != tolower((unsigned char)*pfx)) return false;
        s++;
        pfx++;
    }
    return true;
}

static bool is_token_char(unsigned char c) {
    return isalnum(c) || c == '-' || c == '_' || c == '.' || c == '/' || c == '+' || c == '=';
}

void tripi_otel_redact_text(const char *src, char *dst, size_t dst_cap) {
    FmtBuf fb;
    fb_init(&fb, dst, dst_cap);
    if (!src) {
        (void)fb_finish(&fb);
        return;
    }

    static const char *const kKvSecretKeys[] = {
        "authorization", "x-api-key", "api_key", "apikey",
        "password", "passwd", "secret", "token", "key"
    };

    const char *p = src;
    while (*p != '\0') {
        /* 1. Bearer / Basic auth scheme followed by token */
        if ((match_prefix_ci(p, "bearer ") || match_prefix_ci(p, "basic ")) &&
            (p == src || !isalnum((unsigned char)p[-1]))) {
            size_t kw = match_prefix_ci(p, "bearer ") ? 7u : 6u;
            fb_append_n(&fb, p, kw);
            p += kw;
            while (*p == ' ' || *p == '\t') {
                fb_putc(&fb, *p++);
            }
            while (*p != '\0' && is_token_char((unsigned char)*p)) p++;
            fb_puts(&fb, "[REDACTED]");
            continue;
        }

        /* 2. Common API key prefixes (sk-..., pk-...) */
        if ((match_prefix_ci(p, "sk-") || match_prefix_ci(p, "pk-")) &&
            (p == src || !isalnum((unsigned char)p[-1]))) {
            const char *q = p + 3;
            while (*q != '\0' && is_token_char((unsigned char)*q)) q++;
            if ((size_t)(q - p) >= 6u) {
                fb_puts(&fb, "[REDACTED]");
                p = q;
                continue;
            }
        }

        /* 3. key=value or key: value for sensitive parameter/header names */
        bool matched_kv = false;
        if (p == src || (!isalnum((unsigned char)p[-1]) && p[-1] != '_' && p[-1] != '-')) {
            for (size_t i = 0; i < sizeof(kKvSecretKeys) / sizeof(kKvSecretKeys[0]); i++) {
                const char *k = kKvSecretKeys[i];
                size_t klen = strlen(k);
                if (match_prefix_ci(p, k)) {
                    const char *after = p + klen;
                    if (*after == '=' || *after == ':') {
                        fb_append_n(&fb, p, klen);
                        fb_putc(&fb, *after);
                        p = after + 1;
                        while (*p == ' ' || *p == '\t') fb_putc(&fb, *p++);
                        /* Consume value up to delimiter (&, whitespace, quote, comma, semicolon) */
                        while (*p != '\0' && *p != '&' && *p != ' ' && *p != '\t' &&
                               *p != '\r' && *p != '\n' && *p != ',' && *p != ';' &&
                               *p != '"' && *p != '\'' && *p != ')') {
                            p++;
                        }
                        fb_puts(&fb, "[REDACTED]");
                        matched_kv = true;
                        break;
                    }
                }
            }
        }
        if (matched_kv) continue;

        /* 4. Sanitize CR/LF/control chars */
        unsigned char c = (unsigned char)*p++;
        if (c == '\r' || c == '\n' || c == '\t') {
            fb_putc(&fb, ' ');
        } else if (c < 0x20u || c == 0x7fu) {
            fb_putc(&fb, '_');
        } else {
            fb_putc(&fb, (char)c);
        }
    }
    (void)fb_finish(&fb);
}

void tripi_otel_redact_attr(const char *key, const char *val,
                            char *out_val, size_t out_cap) {
    if (!out_val || out_cap == 0u) return;
    if (is_sensitive_attr_key(key)) {
        copy_bounded(out_val, out_cap, "[REDACTED]");
        return;
    }
    tripi_otel_redact_text(val ? val : "", out_val, out_cap);
}

/* ============================================================================
 * Metrics Registry Implementation
 * ============================================================================ */

struct TriPiMetrics {
    pthread_mutex_t          mu;
    uint64_t                 start_mono_ns;
    char                     version[32];
    char                     build_revision[TRIPI_METRICS_REVISION_MAX];
    bool                     has_build_revision;

    TriPiOtelExporter       *otel;

    /* Aggregate counters */
    uint64_t                 http_requests_total;
    uint64_t                 http_requests_ok;
    uint64_t                 http_requests_err;
    int64_t                  http_requests_in_flight;
    uint64_t                 infer_requests_ok;
    uint64_t                 infer_requests_err;

    /* Bounded route & model tables */
    char                     routes[TRIPI_METRICS_TOTAL_ROUTE_SLOTS][TRIPI_METRICS_ROUTE_MAX];
    uint32_t                 n_routes;
    TriPiMetricsModelSlot    models[TRIPI_METRICS_TOTAL_MODEL_SLOTS];
    uint32_t                 n_models;

    /* Bounded series tables */
    TriPiMetricsHttpSeries   http_series[TRIPI_METRICS_MAX_HTTP_SERIES];
    uint32_t                 n_http_series;
    uint64_t                 http_series_overflow_count;

    TriPiMetricsInferSeries  infer_series[TRIPI_METRICS_MAX_INFER_SERIES];
    uint32_t                 n_infer_series;
    uint64_t                 infer_series_overflow_count;

    /* Aggregate inference counters */
    uint64_t                 prompt_tokens_total;
    uint64_t                 generated_tokens_total;
    uint64_t                 cached_tokens_total;
    uint64_t                 uncached_prompt_tokens_total;
    uint64_t                 infer_runs_total;
    double                   sum_pp_tps;
    double                   sum_dec_tps;

    /* Speculation */
    uint64_t                 spec_drafted_tokens_total;
    uint64_t                 spec_accepted_tokens_total;
    uint64_t                 spec_committed_tokens_total;
    uint64_t                 spec_passes_total;
    uint64_t                 spec_bypass_total[TRIPI_METRICS_SPEC_BYPASS_COUNT];
    uint64_t                 spec_skipped_steps_total;
    uint64_t                 spec_reprobes_total;
    uint64_t                 spec_off_events_total;

    /* Queue, prefix, disk checkpoint & stream stalls */
    uint64_t                 queue_rejections_total[TRIPI_METRICS_QREJECT_COUNT];
    uint64_t                 queue_timeouts_total;

    uint64_t                 prefix_hits_total;
    uint64_t                 prefix_misses_total;
    uint64_t                 prefix_saves_total;
    uint64_t                 prefix_evictions_total;
    uint64_t                 prefix_evict_blocked_total;
    uint64_t                 prefix_tok_hits_total;
    uint64_t                 prefix_tok_misses_total;

    uint64_t                 disk_ckpt_hits_total;
    uint64_t                 disk_ckpt_misses_total;
    uint64_t                 disk_ckpt_saves_total;
    uint64_t                 disk_ckpt_rejects_total;

    uint64_t                 stream_stalls_total;
    uint64_t                 stream_cancels_total;

    /* Recall */
    uint64_t                 recall_ingests_total;
    uint64_t                 recall_queries_total;
    uint64_t                 recall_hits_total;
    uint64_t                 recall_misses_total;
    uint64_t                 recall_compresses_total;
    uint64_t                 recall_auto_injects_total;
    uint64_t                 recall_skipped_total;
    uint64_t                 recall_injected_tokens_total;

    /* Histograms */
    TriPiMetricsHistStd      hist_http_duration;
    TriPiMetricsHistStd      hist_infer_duration;
    TriPiMetricsHistStd      hist_queue_wait;
    TriPiMetricsHistStd      hist_prefill_duration;
    TriPiMetricsHistStd      hist_infer_ttft;
    TriPiMetricsHistStd      hist_wire_ttft;
    TriPiMetricsHistStd      hist_recall_query;
    TriPiMetricsHistItl      hist_infer_itl;
    TriPiMetricsHistItl      hist_wire_chunk_interval;

    /* Runtime gauges */
    TriPiMetricsRuntimeGauges gauges;

    /* Cardinality overflow & hygiene */
    uint64_t                 overflow_routes_total;
    uint64_t                 overflow_models_total;
    uint64_t                 overflow_http_series_total;
    uint64_t                 overflow_infer_series_total;
    uint64_t                 invalid_observations_total;
};

static void hist_std_observe_locked(TriPiMetrics *m, TriPiMetricsHistStd *h, double val) {
    if (!isfinite(val) || val < 0.0) {
        m->invalid_observations_total++;
        return;
    }
    if (val == 0.0) val = 0.0; /* canonicalize -0.0 */
    size_t bin = TRIPI_METRICS_STD_BUCKETS;
    for (size_t i = 0u; i < TRIPI_METRICS_STD_BUCKETS; i++) {
        if (val <= kStdBounds[i]) {
            bin = i;
            break;
        }
    }
    h->bins[bin]++;
    h->count++;
    if (isfinite(h->sum + val)) {
        h->sum += val;
    }
}

static void hist_itl_observe_locked(TriPiMetrics *m, TriPiMetricsHistItl *h, double val) {
    if (!isfinite(val) || val < 0.0) {
        m->invalid_observations_total++;
        return;
    }
    if (val == 0.0) val = 0.0;
    size_t bin = TRIPI_METRICS_ITL_BUCKETS;
    for (size_t i = 0u; i < TRIPI_METRICS_ITL_BUCKETS; i++) {
        if (val <= kItlBounds[i]) {
            bin = i;
            break;
        }
    }
    h->bins[bin]++;
    h->count++;
    if (isfinite(h->sum + val)) {
        h->sum += val;
    }
}

/* Resolve a normalized route template to slot [0..32] under m->mu. */
static uint32_t resolve_route_slot_locked(TriPiMetrics *m, const char *route_template) {
    if (!route_template || !route_template[0] || strcmp(route_template, "_other") == 0) {
        return TRIPI_METRICS_ROUTE_OTHER_SLOT;
    }
    for (uint32_t i = 0u; i < m->n_routes; i++) {
        if (strcmp(m->routes[i], route_template) == 0) return i;
    }
    if (m->n_routes < TRIPI_METRICS_MAX_ROUTE_SLOTS) {
        uint32_t idx = m->n_routes++;
        copy_bounded(m->routes[idx], sizeof(m->routes[idx]), route_template);
        return idx;
    }
    m->overflow_routes_total++;
    return TRIPI_METRICS_ROUTE_OTHER_SLOT;
}

/* Resolve a model ID to bounded slot [0..32] (32 = "_other") under m->mu. */
static uint32_t resolve_model_slot_locked(TriPiMetrics *m, const char *model_id) {
    if (!model_id || !model_id[0] || strcmp(model_id, "_other") == 0) {
        m->models[TRIPI_METRICS_MODEL_OTHER_SLOT].used = true;
        return TRIPI_METRICS_MODEL_OTHER_SLOT;
    }
    for (uint32_t i = 0u; i < m->n_models; i++) {
        if (strcmp(m->models[i].id, model_id) == 0) return i;
    }
    if (m->n_models < TRIPI_METRICS_MAX_MODEL_SLOTS) {
        uint32_t idx = m->n_models++;
        copy_bounded(m->models[idx].id, sizeof(m->models[idx].id), model_id);
        m->models[idx].used = true;
        return idx;
    }
    m->overflow_models_total++;
    m->models[TRIPI_METRICS_MODEL_OTHER_SLOT].used = true;
    return TRIPI_METRICS_MODEL_OTHER_SLOT;
}

static void record_http_series_locked(TriPiMetrics *m, uint32_t route_slot,
                                      TriPiMetricsApi api,
                                      TriPiMetricsStatusBucket sb,
                                      TriPiMetricsTransportOutcome outcome) {
    uint8_t rs = (uint8_t)(route_slot <= TRIPI_METRICS_ROUTE_OTHER_SLOT ? route_slot : TRIPI_METRICS_ROUTE_OTHER_SLOT);
    uint8_t ap = (uint8_t)(api < TRIPI_METRICS_API_COUNT ? api : TRIPI_METRICS_API_UNKNOWN);
    uint8_t st = (uint8_t)(sb < TRIPI_METRICS_STATUS_COUNT ? sb : TRIPI_METRICS_STATUS_OTHER);
    uint8_t oc = (uint8_t)(outcome < TRIPI_METRICS_TRANSPORT_COUNT ? outcome : TRIPI_METRICS_TRANSPORT_WRITE_ERROR);

    for (uint32_t i = 0u; i < m->n_http_series; i++) {
        TriPiMetricsHttpSeries *s = &m->http_series[i];
        if (s->route_slot == rs && s->api == ap && s->status_bucket == st && s->transport_outcome == oc) {
            s->count++;
            return;
        }
    }
    if (m->n_http_series < TRIPI_METRICS_MAX_HTTP_SERIES) {
        TriPiMetricsHttpSeries *s = &m->http_series[m->n_http_series++];
        s->route_slot        = rs;
        s->api               = ap;
        s->status_bucket     = st;
        s->transport_outcome = oc;
        s->count             = 1u;
        return;
    }
    m->overflow_http_series_total++;
    m->http_series_overflow_count++;
}

static void record_infer_series_locked(TriPiMetrics *m, uint32_t model_slot,
                                       TriPiMetricsApi api,
                                       TriPiMetricsInferOutcome outcome) {
    uint8_t ms = (uint8_t)(model_slot <= TRIPI_METRICS_MODEL_OTHER_SLOT ? model_slot : TRIPI_METRICS_MODEL_OTHER_SLOT);
    uint8_t ap = (uint8_t)(api < TRIPI_METRICS_API_COUNT ? api : TRIPI_METRICS_API_UNKNOWN);
    uint8_t oc = (uint8_t)(outcome < TRIPI_METRICS_INFER_COUNT ? outcome : TRIPI_METRICS_INFER_ERROR);

    for (uint32_t i = 0u; i < m->n_infer_series; i++) {
        TriPiMetricsInferSeries *s = &m->infer_series[i];
        if (s->model_slot == ms && s->api == ap && s->outcome == oc) {
            s->count++;
            return;
        }
    }
    if (m->n_infer_series < TRIPI_METRICS_MAX_INFER_SERIES) {
        TriPiMetricsInferSeries *s = &m->infer_series[m->n_infer_series++];
        s->model_slot = ms;
        s->api        = ap;
        s->outcome    = oc;
        s->pad        = 0u;
        s->count      = 1u;
        return;
    }
    m->overflow_infer_series_total++;
    m->infer_series_overflow_count++;
}

void tripi_metrics_config_default(TriPiMetricsConfig *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
}

TriPiMetrics *tripi_metrics_create(const TriPiMetricsConfig *cfg) {
    TriPiMetrics *m = (TriPiMetrics *)calloc(1u, sizeof(TriPiMetrics));
    if (!m) return NULL;
    if (pthread_mutex_init(&m->mu, NULL) != 0) {
        free(m);
        return NULL;
    }
    copy_bounded(m->version, sizeof(m->version), TRIPI_VERSION);
    copy_bounded(m->routes[TRIPI_METRICS_ROUTE_OTHER_SLOT],
                 sizeof(m->routes[TRIPI_METRICS_ROUTE_OTHER_SLOT]), "_other");
    copy_bounded(m->models[TRIPI_METRICS_MODEL_OTHER_SLOT].id,
                 sizeof(m->models[TRIPI_METRICS_MODEL_OTHER_SLOT].id), "_other");

    if (cfg && cfg->build_revision && cfg->build_revision[0] != '\0') {
        copy_bounded(m->build_revision, sizeof(m->build_revision), cfg->build_revision);
        m->has_build_revision = true;
    }
    m->start_mono_ns = (cfg && cfg->start_mono_ns > 0u) ? cfg->start_mono_ns
                                                        : tripi_metrics_now_mono_ns();
    if (cfg) {
        m->gauges.server_ram_budget_bytes = cfg->server_ram_budget_bytes;
    }
    m->gauges.adaptive_b_class = -1;
    return m;
}

void tripi_metrics_destroy(TriPiMetrics *m) {
    if (!m) return;
    pthread_mutex_destroy(&m->mu);
    free(m);
}

void tripi_metrics_attach_otel(TriPiMetrics *m, TriPiOtelExporter *otel) {
    if (!m) return;
    pthread_mutex_lock(&m->mu);
    m->otel = otel;
    pthread_mutex_unlock(&m->mu);
}

uint32_t tripi_metrics_register_route(TriPiMetrics *m, const char *route_template) {
    if (!m) return TRIPI_METRICS_ROUTE_OTHER_SLOT;
    char norm[TRIPI_METRICS_ROUTE_MAX];
    tripi_metrics_normalize_route(route_template, norm, sizeof(norm));
    pthread_mutex_lock(&m->mu);
    uint32_t slot = resolve_route_slot_locked(m, norm);
    pthread_mutex_unlock(&m->mu);
    return slot;
}

uint32_t tripi_metrics_register_model(TriPiMetrics *m, const char *model_id) {
    if (!m) return TRIPI_METRICS_MODEL_OTHER_SLOT;
    pthread_mutex_lock(&m->mu);
    uint32_t slot = resolve_model_slot_locked(m, model_id);
    pthread_mutex_unlock(&m->mu);
    return slot;
}

void tripi_metrics_observe_http_duration(TriPiMetrics *m, double seconds) {
    if (!m) return;
    pthread_mutex_lock(&m->mu);
    hist_std_observe_locked(m, &m->hist_http_duration, seconds);
    pthread_mutex_unlock(&m->mu);
}

void tripi_metrics_observe_infer_duration(TriPiMetrics *m, double seconds) {
    if (!m) return;
    pthread_mutex_lock(&m->mu);
    hist_std_observe_locked(m, &m->hist_infer_duration, seconds);
    pthread_mutex_unlock(&m->mu);
}

void tripi_metrics_observe_queue_wait(TriPiMetrics *m, double seconds) {
    if (!m) return;
    pthread_mutex_lock(&m->mu);
    hist_std_observe_locked(m, &m->hist_queue_wait, seconds);
    pthread_mutex_unlock(&m->mu);
}

void tripi_metrics_observe_prefill_duration(TriPiMetrics *m, double seconds) {
    if (!m) return;
    pthread_mutex_lock(&m->mu);
    hist_std_observe_locked(m, &m->hist_prefill_duration, seconds);
    pthread_mutex_unlock(&m->mu);
}

void tripi_metrics_observe_infer_ttft(TriPiMetrics *m, double seconds) {
    if (!m) return;
    pthread_mutex_lock(&m->mu);
    hist_std_observe_locked(m, &m->hist_infer_ttft, seconds);
    pthread_mutex_unlock(&m->mu);
}

void tripi_metrics_observe_wire_ttft(TriPiMetrics *m, double seconds) {
    if (!m) return;
    pthread_mutex_lock(&m->mu);
    hist_std_observe_locked(m, &m->hist_wire_ttft, seconds);
    pthread_mutex_unlock(&m->mu);
}

void tripi_metrics_observe_infer_itl(TriPiMetrics *m, double seconds) {
    if (!m) return;
    pthread_mutex_lock(&m->mu);
    hist_itl_observe_locked(m, &m->hist_infer_itl, seconds);
    pthread_mutex_unlock(&m->mu);
}

void tripi_metrics_observe_wire_chunk_interval(TriPiMetrics *m, double seconds) {
    if (!m) return;
    pthread_mutex_lock(&m->mu);
    hist_itl_observe_locked(m, &m->hist_wire_chunk_interval, seconds);
    pthread_mutex_unlock(&m->mu);
}

void tripi_metrics_observe_recall_query_duration(TriPiMetrics *m, double seconds) {
    if (!m) return;
    pthread_mutex_lock(&m->mu);
    hist_std_observe_locked(m, &m->hist_recall_query, seconds);
    pthread_mutex_unlock(&m->mu);
}

void tripi_metrics_inc_queue_rejection(TriPiMetrics *m, TriPiMetricsQueueRejectReason reason) {
    if (!m) return;
    if (reason >= TRIPI_METRICS_QREJECT_COUNT) reason = TRIPI_METRICS_QREJECT_OTHER;
    pthread_mutex_lock(&m->mu);
    m->queue_rejections_total[reason]++;
    pthread_mutex_unlock(&m->mu);
}

void tripi_metrics_inc_queue_timeout(TriPiMetrics *m) {
    if (!m) return;
    pthread_mutex_lock(&m->mu);
    m->queue_timeouts_total++;
    pthread_mutex_unlock(&m->mu);
}

void tripi_metrics_inc_stream_stall(TriPiMetrics *m, uint64_t delta) {
    if (!m || delta == 0u) return;
    pthread_mutex_lock(&m->mu);
    m->stream_stalls_total += delta;
    pthread_mutex_unlock(&m->mu);
}

void tripi_metrics_inc_stream_cancel(TriPiMetrics *m, uint64_t delta) {
    if (!m || delta == 0u) return;
    pthread_mutex_lock(&m->mu);
    m->stream_cancels_total += delta;
    pthread_mutex_unlock(&m->mu);
}

void tripi_metrics_inc_prefix_hit(TriPiMetrics *m, uint64_t delta) {
    if (!m || delta == 0u) return;
    pthread_mutex_lock(&m->mu);
    m->prefix_hits_total += delta;
    pthread_mutex_unlock(&m->mu);
}

void tripi_metrics_inc_prefix_miss(TriPiMetrics *m, uint64_t delta) {
    if (!m || delta == 0u) return;
    pthread_mutex_lock(&m->mu);
    m->prefix_misses_total += delta;
    pthread_mutex_unlock(&m->mu);
}

void tripi_metrics_inc_prefix_save(TriPiMetrics *m, uint64_t delta) {
    if (!m || delta == 0u) return;
    pthread_mutex_lock(&m->mu);
    m->prefix_saves_total += delta;
    pthread_mutex_unlock(&m->mu);
}

void tripi_metrics_inc_prefix_eviction(TriPiMetrics *m, uint64_t delta) {
    if (!m || delta == 0u) return;
    pthread_mutex_lock(&m->mu);
    m->prefix_evictions_total += delta;
    pthread_mutex_unlock(&m->mu);
}

void tripi_metrics_inc_prefix_evict_blocked(TriPiMetrics *m, uint64_t delta) {
    if (!m || delta == 0u) return;
    pthread_mutex_lock(&m->mu);
    m->prefix_evict_blocked_total += delta;
    pthread_mutex_unlock(&m->mu);
}

void tripi_metrics_inc_prefix_tok_hit(TriPiMetrics *m, uint64_t delta) {
    if (!m || delta == 0u) return;
    pthread_mutex_lock(&m->mu);
    m->prefix_tok_hits_total += delta;
    pthread_mutex_unlock(&m->mu);
}

void tripi_metrics_inc_prefix_tok_miss(TriPiMetrics *m, uint64_t delta) {
    if (!m || delta == 0u) return;
    pthread_mutex_lock(&m->mu);
    m->prefix_tok_misses_total += delta;
    pthread_mutex_unlock(&m->mu);
}

void tripi_metrics_inc_disk_ckpt_hit(TriPiMetrics *m, uint64_t delta) {
    if (!m || delta == 0u) return;
    pthread_mutex_lock(&m->mu);
    m->disk_ckpt_hits_total += delta;
    pthread_mutex_unlock(&m->mu);
}

void tripi_metrics_inc_disk_ckpt_miss(TriPiMetrics *m, uint64_t delta) {
    if (!m || delta == 0u) return;
    pthread_mutex_lock(&m->mu);
    m->disk_ckpt_misses_total += delta;
    pthread_mutex_unlock(&m->mu);
}

void tripi_metrics_inc_disk_ckpt_save(TriPiMetrics *m, uint64_t delta) {
    if (!m || delta == 0u) return;
    pthread_mutex_lock(&m->mu);
    m->disk_ckpt_saves_total += delta;
    pthread_mutex_unlock(&m->mu);
}

void tripi_metrics_inc_disk_ckpt_reject(TriPiMetrics *m, uint64_t delta) {
    if (!m || delta == 0u) return;
    pthread_mutex_lock(&m->mu);
    m->disk_ckpt_rejects_total += delta;
    pthread_mutex_unlock(&m->mu);
}

void tripi_metrics_inc_recall_ingest(TriPiMetrics *m, uint64_t delta) {
    if (!m || delta == 0u) return;
    pthread_mutex_lock(&m->mu);
    m->recall_ingests_total += delta;
    pthread_mutex_unlock(&m->mu);
}

void tripi_metrics_inc_recall_query(TriPiMetrics *m, bool hit, uint64_t injected_tokens) {
    if (!m) return;
    pthread_mutex_lock(&m->mu);
    m->recall_queries_total++;
    if (hit) m->recall_hits_total++;
    else     m->recall_misses_total++;
    m->recall_injected_tokens_total += injected_tokens;
    pthread_mutex_unlock(&m->mu);
}

void tripi_metrics_inc_recall_compress(TriPiMetrics *m, uint64_t delta) {
    if (!m || delta == 0u) return;
    pthread_mutex_lock(&m->mu);
    m->recall_compresses_total += delta;
    pthread_mutex_unlock(&m->mu);
}

void tripi_metrics_inc_recall_auto_inject(TriPiMetrics *m, uint64_t injected_tokens) {
    if (!m) return;
    pthread_mutex_lock(&m->mu);
    m->recall_auto_injects_total++;
    m->recall_injected_tokens_total += injected_tokens;
    pthread_mutex_unlock(&m->mu);
}

void tripi_metrics_inc_recall_skipped(TriPiMetrics *m, uint64_t delta) {
    if (!m || delta == 0u) return;
    pthread_mutex_lock(&m->mu);
    m->recall_skipped_total += delta;
    pthread_mutex_unlock(&m->mu);
}

void tripi_metrics_add_spec_stats(TriPiMetrics *m, uint64_t drafted, uint64_t accepted,
                                  uint64_t committed, uint64_t passes,
                                  uint64_t skipped_steps, uint64_t reprobes,
                                  uint64_t off_events) {
    if (!m) return;
    pthread_mutex_lock(&m->mu);
    m->spec_drafted_tokens_total   += drafted;
    m->spec_accepted_tokens_total  += accepted;
    m->spec_committed_tokens_total += committed;
    m->spec_passes_total           += passes;
    m->spec_skipped_steps_total    += skipped_steps;
    m->spec_reprobes_total         += reprobes;
    m->spec_off_events_total       += off_events;
    pthread_mutex_unlock(&m->mu);
}

void tripi_metrics_inc_spec_bypass(TriPiMetrics *m, TriPiMetricsSpecBypassReason reason) {
    if (!m) return;
    if (reason >= TRIPI_METRICS_SPEC_BYPASS_COUNT) reason = TRIPI_METRICS_SPEC_BYPASS_OTHER;
    pthread_mutex_lock(&m->mu);
    m->spec_bypass_total[reason]++;
    pthread_mutex_unlock(&m->mu);
}

void tripi_metrics_set_runtime_gauges(TriPiMetrics *m, const TriPiMetricsRuntimeGauges *g) {
    if (!m || !g) return;
    pthread_mutex_lock(&m->mu);
    m->gauges = *g;
    m->gauges.load_ms                = sanitize_finite_nonneg(g->load_ms);
    m->gauges.rss_mib                = sanitize_finite_nonneg(g->rss_mib);
    m->gauges.hwm_mib                = sanitize_finite_nonneg(g->hwm_mib);
    m->gauges.spec_gate_ratio_x1000  = sanitize_finite_nonneg(g->spec_gate_ratio_x1000);
    m->gauges.shutdown_drain_seconds = sanitize_finite_nonneg(g->shutdown_drain_seconds);
    for (int i = 0; i < 4; i++) {
        m->gauges.adaptive_b_mean_b[i] = sanitize_finite_nonneg(g->adaptive_b_mean_b[i]);
    }
    pthread_mutex_unlock(&m->mu);
}

void tripi_metrics_update_model_slot(TriPiMetrics *m, const char *model_id,
                                     const TriPiMetricsModelSlotUpdate *upd) {
    if (!m || !upd) return;
    pthread_mutex_lock(&m->mu);
    uint32_t idx = resolve_model_slot_locked(m, model_id);
    TriPiMetricsModelSlot *s = &m->models[idx];
    s->used           = true;
    s->has_slot_state = true;
    s->state          = (int32_t)upd->state;
    s->generation     = upd->generation;
    /* Counters on the slot are strictly monotonic non-decreasing and idempotent on repeated syncs. */
    if (upd->loads_total > s->loads_total)                       s->loads_total = upd->loads_total;
    if (upd->evictions_total > s->evictions_total)               s->evictions_total = upd->evictions_total;
    if (upd->faults_total > s->faults_total)                     s->faults_total = upd->faults_total;
    if (upd->queue_rejections_total > s->queue_rejections_total) s->queue_rejections_total = upd->queue_rejections_total;
    if (upd->queue_timeouts_total > s->queue_timeouts_total)     s->queue_timeouts_total = upd->queue_timeouts_total;
    s->active_leases      = upd->active_leases;
    s->ram_reserved_bytes = upd->ram_reserved_bytes;
    s->ram_actual_bytes   = upd->ram_actual_bytes;
    s->kv_bytes           = upd->kv_bytes;
    s->queue_depth        = upd->queue_depth >= 0 ? upd->queue_depth : 0;
    s->queue_capacity     = upd->queue_capacity >= 0 ? upd->queue_capacity : 0;
    pthread_mutex_unlock(&m->mu);
}

void tripi_metrics_inc_model_slot_load(TriPiMetrics *m, const char *model_id) {
    if (!m) return;
    pthread_mutex_lock(&m->mu);
    uint32_t idx = resolve_model_slot_locked(m, model_id);
    m->models[idx].used           = true;
    m->models[idx].has_slot_state = true;
    m->models[idx].loads_total++;
    pthread_mutex_unlock(&m->mu);
}

void tripi_metrics_inc_model_slot_eviction(TriPiMetrics *m, const char *model_id) {
    if (!m) return;
    pthread_mutex_lock(&m->mu);
    uint32_t idx = resolve_model_slot_locked(m, model_id);
    m->models[idx].used           = true;
    m->models[idx].has_slot_state = true;
    m->models[idx].evictions_total++;
    pthread_mutex_unlock(&m->mu);
}

void tripi_metrics_inc_model_slot_fault(TriPiMetrics *m, const char *model_id) {
    if (!m) return;
    pthread_mutex_lock(&m->mu);
    uint32_t idx = resolve_model_slot_locked(m, model_id);
    m->models[idx].used           = true;
    m->models[idx].has_slot_state = true;
    m->models[idx].faults_total++;
    pthread_mutex_unlock(&m->mu);
}

/* ============================================================================
 * Single-Observation Request Lifecycle Guard Implementation
 * ============================================================================ */

static bool otel_should_sample(const TriPiOtelExporter *exp, const uint8_t trace_id[16]);

void tripi_metrics_guard_begin_at_ns(TriPiMetricsGuard *g, TriPiMetrics *m,
                                     const char *raw_path_or_template,
                                     TriPiMetricsApi api, const char *request_id,
                                     uint64_t now_mono_ns, uint64_t now_unix_ns) {
    if (!g) return;
    memset(g, 0, sizeof(*g));
    g->metrics = m;
    g->api     = api < TRIPI_METRICS_API_COUNT ? api : TRIPI_METRICS_API_UNKNOWN;
    tripi_metrics_normalize_route(raw_path_or_template, g->route, sizeof(g->route));
    if (request_id && request_id[0] != '\0') {
        tripi_otel_redact_text(request_id, g->request_id, sizeof(g->request_id));
    }
    g->timing.t_http_start_ns = now_mono_ns;
    g->timing.start_unix_ns   = now_unix_ns;
    g->default_status         = 500;
    g->default_transport_outcome = TRIPI_METRICS_TRANSPORT_WRITE_ERROR;
    g->active                 = true;

    TriPiOtelExporter *otel = NULL;
    if (m) {
        pthread_mutex_lock(&m->mu);
        m->http_requests_in_flight++;
        otel = m->otel;
        pthread_mutex_unlock(&m->mu);
    }

    if (otel && tripi_otel_exporter_is_enabled(otel)) {
        generate_trace_and_span_ids(g->trace_id, g->span_id, g);
        g->trace_sampled = otel_should_sample(otel, g->trace_id);
    }
}

void tripi_metrics_guard_begin(TriPiMetricsGuard *g, TriPiMetrics *m,
                               const char *raw_path_or_template,
                               TriPiMetricsApi api, const char *request_id) {
    tripi_metrics_guard_begin_at_ns(g, m, raw_path_or_template, api, request_id,
                                    tripi_metrics_now_mono_ns(), tripi_metrics_now_unix_ns());
}

void tripi_metrics_guard_set_adapter(TriPiMetricsGuard *g, TriPiMetricsApi api,
                                     const char *route_template_opt) {
    if (!g || !g->active || g->http_observed) return;
    if (api < TRIPI_METRICS_API_COUNT) g->api = api;
    if (route_template_opt && route_template_opt[0] != '\0') {
        tripi_metrics_normalize_route(route_template_opt, g->route, sizeof(g->route));
    }
}

void tripi_metrics_guard_set_model(TriPiMetricsGuard *g, const char *model_id) {
    if (!g || !g->active) return;
    if (model_id && model_id[0] != '\0') {
        copy_bounded(g->model, sizeof(g->model), model_id);
    }
}

void tripi_metrics_guard_add_trace_attr(TriPiMetricsGuard *g, const char *key,
                                        const char *value) {
    if (!g || !g->active || !key || !key[0]) return;
    if (g->n_extra_attrs >= TRIPI_OTEL_MAX_EXTRA_ATTRS) return;
    TriPiOtelAttr *a = &g->extra_attrs[g->n_extra_attrs++];
    copy_bounded(a->key, sizeof(a->key), key);
    tripi_otel_redact_attr(a->key, value ? value : "", a->value, sizeof(a->value));
}

void tripi_metrics_guard_set_default_outcome(TriPiMetricsGuard *g, int http_status,
                                             TriPiMetricsTransportOutcome outcome) {
    if (!g || !g->active) return;
    g->default_status = http_status;
    g->default_transport_outcome = outcome;
}

void tripi_metrics_guard_on_headers_done_at_ns(TriPiMetricsGuard *g, uint64_t now_ns) {
    if (!g || !g->active || g->timing.has_headers_done) return;
    g->timing.t_headers_done_ns = now_ns;
    g->timing.has_headers_done  = true;
}
void tripi_metrics_guard_on_headers_done(TriPiMetricsGuard *g) {
    tripi_metrics_guard_on_headers_done_at_ns(g, tripi_metrics_now_mono_ns());
}

void tripi_metrics_guard_on_body_done_at_ns(TriPiMetricsGuard *g, uint64_t now_ns) {
    if (!g || !g->active || g->timing.has_body_done) return;
    g->timing.t_body_done_ns = now_ns;
    g->timing.has_body_done  = true;
}
void tripi_metrics_guard_on_body_done(TriPiMetricsGuard *g) {
    tripi_metrics_guard_on_body_done_at_ns(g, tripi_metrics_now_mono_ns());
}

void tripi_metrics_guard_on_enqueue_at_ns(TriPiMetricsGuard *g, uint64_t now_ns) {
    if (!g || !g->active || g->timing.has_enqueue) return;
    g->timing.t_enqueue_ns = now_ns;
    g->timing.has_enqueue  = true;
}
void tripi_metrics_guard_on_enqueue(TriPiMetricsGuard *g) {
    tripi_metrics_guard_on_enqueue_at_ns(g, tripi_metrics_now_mono_ns());
}

static bool compute_delta_sec(uint64_t end_ns, uint64_t start_ns, double *out_sec) {
    if (end_ns < start_ns) return false;
    *out_sec = (double)(end_ns - start_ns) / 1e9;
    return isfinite(*out_sec) && *out_sec >= 0.0;
}

void tripi_metrics_guard_on_admit_at_ns(TriPiMetricsGuard *g, uint64_t now_ns) {
    if (!g || !g->active || g->timing.has_admit) return;
    g->timing.t_admit_ns = now_ns;
    g->timing.has_admit  = true;
    if (g->timing.has_enqueue && g->metrics) {
        double qw = 0.0;
        if (compute_delta_sec(now_ns, g->timing.t_enqueue_ns, &qw)) {
            g->queue_wait_s = qw;
            tripi_metrics_observe_queue_wait(g->metrics, qw);
        } else {
            pthread_mutex_lock(&g->metrics->mu);
            g->metrics->invalid_observations_total++;
            pthread_mutex_unlock(&g->metrics->mu);
        }
    }
}
void tripi_metrics_guard_on_admit(TriPiMetricsGuard *g) {
    tripi_metrics_guard_on_admit_at_ns(g, tripi_metrics_now_mono_ns());
}

void tripi_metrics_guard_on_prefill_start_at_ns(TriPiMetricsGuard *g, uint64_t now_ns) {
    if (!g || !g->active || g->timing.has_prefill_start) return;
    g->timing.t_prefill_start_ns = now_ns;
    g->timing.has_prefill_start  = true;
}
void tripi_metrics_guard_on_prefill_start(TriPiMetricsGuard *g) {
    tripi_metrics_guard_on_prefill_start_at_ns(g, tripi_metrics_now_mono_ns());
}

void tripi_metrics_guard_on_first_token_at_ns(TriPiMetricsGuard *g, uint64_t now_ns) {
    if (!g || !g->active || g->timing.has_first_token) return;
    g->timing.t_first_token_ns          = now_ns;
    g->timing.t_last_committed_token_ns = now_ns;
    g->timing.has_first_token           = true;
    g->timing.committed_tokens_seen     = 1u;

    if (!g->metrics) return;

    /* Prefill duration: prefill_start -> first_token */
    if (g->timing.has_prefill_start) {
        double pf = 0.0;
        if (compute_delta_sec(now_ns, g->timing.t_prefill_start_ns, &pf)) {
            g->prefill_s = pf;
            tripi_metrics_observe_prefill_duration(g->metrics, pf);
        } else {
            pthread_mutex_lock(&g->metrics->mu);
            g->metrics->invalid_observations_total++;
            pthread_mutex_unlock(&g->metrics->mu);
        }
    }

    /* Inference TTFT: enqueue (or prefill_start, else http_start) -> first_token */
    uint64_t base_ns = g->timing.has_enqueue ? g->timing.t_enqueue_ns
                     : (g->timing.has_prefill_start ? g->timing.t_prefill_start_ns
                                                    : g->timing.t_http_start_ns);
    double ttft = 0.0;
    if (compute_delta_sec(now_ns, base_ns, &ttft)) {
        g->ttft_infer_s = ttft;
        tripi_metrics_observe_infer_ttft(g->metrics, ttft);
    } else {
        pthread_mutex_lock(&g->metrics->mu);
        g->metrics->invalid_observations_total++;
        pthread_mutex_unlock(&g->metrics->mu);
    }
}
void tripi_metrics_guard_on_first_token(TriPiMetricsGuard *g) {
    tripi_metrics_guard_on_first_token_at_ns(g, tripi_metrics_now_mono_ns());
}

void tripi_metrics_guard_on_committed_tokens_at_ns(TriPiMetricsGuard *g, uint32_t n_tokens,
                                                   uint64_t now_ns) {
    if (!g || !g->active || n_tokens == 0u) return;
    if (!g->timing.has_first_token) {
        tripi_metrics_guard_on_first_token_at_ns(g, now_ns);
        if (n_tokens > 1u && g->metrics) {
            /* Additional tokens committed in the same burst as token #1 have 0.0 inter-token delta. */
            pthread_mutex_lock(&g->metrics->mu);
            for (uint32_t i = 1u; i < n_tokens; i++) {
                hist_itl_observe_locked(g->metrics, &g->metrics->hist_infer_itl, 0.0);
            }
            pthread_mutex_unlock(&g->metrics->mu);
            g->timing.committed_tokens_seen += (uint64_t)(n_tokens - 1u);
        }
        return;
    }

    double dt = 0.0;
    if (!compute_delta_sec(now_ns, g->timing.t_last_committed_token_ns, &dt)) {
        if (g->metrics) {
            pthread_mutex_lock(&g->metrics->mu);
            g->metrics->invalid_observations_total++;
            pthread_mutex_unlock(&g->metrics->mu);
        }
        return;
    }
    double per_tok = dt / (double)n_tokens;
    if (g->metrics) {
        pthread_mutex_lock(&g->metrics->mu);
        for (uint32_t i = 0u; i < n_tokens; i++) {
            hist_itl_observe_locked(g->metrics, &g->metrics->hist_infer_itl, per_tok);
        }
        pthread_mutex_unlock(&g->metrics->mu);
    }
    g->timing.t_last_committed_token_ns = now_ns;
    g->timing.committed_tokens_seen    += (uint64_t)n_tokens;
}

void tripi_metrics_guard_on_committed_tokens(TriPiMetricsGuard *g, uint32_t n_tokens) {
    tripi_metrics_guard_on_committed_tokens_at_ns(g, n_tokens, tripi_metrics_now_mono_ns());
}

void tripi_metrics_guard_on_wire_chunk_at_ns(TriPiMetricsGuard *g, size_t bytes_sent,
                                             uint64_t now_ns) {
    if (!g || !g->active) return;
    g->timing.wire_chunks_sent++;
    g->timing.wire_bytes_sent += (uint64_t)bytes_sent;

    if (!g->timing.has_first_wire_chunk) {
        g->timing.t_first_wire_chunk_ns = now_ns;
        g->timing.t_last_wire_chunk_ns  = now_ns;
        g->timing.has_first_wire_chunk  = true;
        if (g->metrics) {
            double wire_ttft = 0.0;
            if (compute_delta_sec(now_ns, g->timing.t_http_start_ns, &wire_ttft)) {
                g->ttft_wire_s = wire_ttft;
                tripi_metrics_observe_wire_ttft(g->metrics, wire_ttft);
            } else {
                pthread_mutex_lock(&g->metrics->mu);
                g->metrics->invalid_observations_total++;
                pthread_mutex_unlock(&g->metrics->mu);
            }
        }
        return;
    }

    double dt_chunk = 0.0;
    if (!compute_delta_sec(now_ns, g->timing.t_last_wire_chunk_ns, &dt_chunk)) {
        if (g->metrics) {
            pthread_mutex_lock(&g->metrics->mu);
            g->metrics->invalid_observations_total++;
            pthread_mutex_unlock(&g->metrics->mu);
        }
        return;
    }
    if (g->metrics) {
        tripi_metrics_observe_wire_chunk_interval(g->metrics, dt_chunk);
    }
    g->timing.t_last_wire_chunk_ns = now_ns;
}

void tripi_metrics_guard_on_wire_chunk(TriPiMetricsGuard *g, size_t bytes_sent) {
    tripi_metrics_guard_on_wire_chunk_at_ns(g, bytes_sent, tripi_metrics_now_mono_ns());
}

bool tripi_metrics_guard_on_infer_complete_at_ns(TriPiMetricsGuard *g,
                                                 const TriPiMetricsInferResult *res,
                                                 uint64_t now_ns) {
    if (!g || !g->active || g->infer_observed || !res) return false;
    g->infer_observed = true;
    g->timing.t_infer_complete_ns = now_ns;
    g->timing.has_infer_complete  = true;

    uint64_t base_ns = g->timing.has_admit ? g->timing.t_admit_ns
                     : (g->timing.has_prefill_start ? g->timing.t_prefill_start_ns
                     : (g->timing.has_enqueue ? g->timing.t_enqueue_ns
                                              : g->timing.t_http_start_ns));
    double infer_dur = 0.0;
    bool dur_valid = compute_delta_sec(now_ns, base_ns, &infer_dur);
    if (dur_valid) g->infer_s = infer_dur;

    g->infer_outcome    = res->outcome;
    g->prompt_tokens    = res->prompt_tokens;
    g->generated_tokens = res->generated_tokens;
    g->cached_tokens    = res->cached_tokens;
    if (res->error_message && res->error_message[0] != '\0') {
        tripi_otel_redact_text(res->error_message, g->error_message, sizeof(g->error_message));
    }

    if (!g->metrics) return true;

    uint64_t uncached = res->prompt_tokens >= res->cached_tokens
                        ? (res->prompt_tokens - res->cached_tokens) : 0u;

    pthread_mutex_lock(&g->metrics->mu);
    uint32_t mslot = resolve_model_slot_locked(g->metrics, g->model);
    record_infer_series_locked(g->metrics, mslot, g->api, res->outcome);
    if (res->outcome == TRIPI_METRICS_INFER_OK ||
        res->outcome == TRIPI_METRICS_INFER_LENGTH) {
        g->metrics->infer_requests_ok++;
    } else {
        g->metrics->infer_requests_err++;
    }

    TriPiMetricsModelSlot *ms = &g->metrics->models[mslot];
    ms->prompt_tokens_total          += res->prompt_tokens;
    ms->generated_tokens_total       += res->generated_tokens;
    ms->cached_tokens_total          += res->cached_tokens;
    ms->uncached_prompt_tokens_total += uncached;

    g->metrics->prompt_tokens_total          += res->prompt_tokens;
    g->metrics->generated_tokens_total       += res->generated_tokens;
    g->metrics->cached_tokens_total          += res->cached_tokens;
    g->metrics->uncached_prompt_tokens_total += uncached;

    if (res->count_in_tps_avg && isfinite(res->pp_tps) && res->pp_tps >= 0.0 &&
        isfinite(res->dec_tps) && res->dec_tps >= 0.0) {
        g->metrics->infer_runs_total++;
        g->metrics->sum_pp_tps  += res->pp_tps;
        g->metrics->sum_dec_tps += res->dec_tps;
    }

    g->metrics->spec_drafted_tokens_total   += res->spec_drafted_tokens;
    g->metrics->spec_accepted_tokens_total  += res->spec_accepted_tokens;
    g->metrics->spec_committed_tokens_total += res->spec_committed_tokens;
    g->metrics->spec_passes_total           += res->spec_passes;
    if (res->spec_bypassed) {
        TriPiMetricsSpecBypassReason br = res->spec_bypass_reason;
        if (br >= TRIPI_METRICS_SPEC_BYPASS_COUNT) br = TRIPI_METRICS_SPEC_BYPASS_OTHER;
        g->metrics->spec_bypass_total[br]++;
    }

    if (dur_valid) {
        hist_std_observe_locked(g->metrics, &g->metrics->hist_infer_duration, infer_dur);
    } else {
        g->metrics->invalid_observations_total++;
    }
    pthread_mutex_unlock(&g->metrics->mu);
    return true;
}

bool tripi_metrics_guard_on_infer_complete(TriPiMetricsGuard *g,
                                           const TriPiMetricsInferResult *res) {
    return tripi_metrics_guard_on_infer_complete_at_ns(g, res, tripi_metrics_now_mono_ns());
}

bool tripi_metrics_guard_finish_at_ns(TriPiMetricsGuard *g, int http_status,
                                      TriPiMetricsTransportOutcome transport_outcome,
                                      uint64_t now_ns) {
    if (!g || !g->active || g->http_observed) return false;
    g->http_observed = true;
    g->active        = false;
    g->timing.t_http_complete_ns = now_ns;
    g->timing.has_http_complete  = true;

    double http_dur = 0.0;
    bool dur_valid = compute_delta_sec(now_ns, g->timing.t_http_start_ns, &http_dur);
    TriPiMetricsStatusBucket sb = tripi_metrics_status_bucket_from_code(http_status);

    TriPiOtelExporter *otel = NULL;
    char bounded_model[TRIPI_METRICS_MODEL_ID_MAX];
    bounded_model[0] = '\0';

    if (g->metrics) {
        pthread_mutex_lock(&g->metrics->mu);
        if (g->metrics->http_requests_in_flight > 0) {
            g->metrics->http_requests_in_flight--;
        }
        g->metrics->http_requests_total++;
        if (transport_outcome == TRIPI_METRICS_TRANSPORT_OK &&
            http_status >= 200 && http_status < 400) {
            g->metrics->http_requests_ok++;
        } else {
            g->metrics->http_requests_err++;
        }

        uint32_t rslot = resolve_route_slot_locked(g->metrics, g->route);
        record_http_series_locked(g->metrics, rslot, g->api, sb, transport_outcome);

        if (dur_valid) {
            hist_std_observe_locked(g->metrics, &g->metrics->hist_http_duration, http_dur);
        } else {
            g->metrics->invalid_observations_total++;
        }

        if (g->model[0] != '\0') {
            uint32_t mslot = resolve_model_slot_locked(g->metrics, g->model);
            copy_bounded(bounded_model, sizeof(bounded_model), g->metrics->models[mslot].id);
        }
        otel = g->metrics->otel;
        pthread_mutex_unlock(&g->metrics->mu);
    }

    /* Non-blocking OTLP span enqueue strictly outside all metrics locks. */
    if (otel && g->trace_sampled && tripi_otel_exporter_is_enabled(otel)) {
        TriPiOtelSpan span;
        memset(&span, 0, sizeof(span));
        memcpy(span.trace_id, g->trace_id, sizeof(span.trace_id));
        memcpy(span.span_id, g->span_id, sizeof(span.span_id));
        snprintf(span.name, sizeof(span.name), "HTTP %.63s", g->route[0] ? g->route : "_other");
        uint64_t dur_ns = (now_ns >= g->timing.t_http_start_ns)
                          ? (now_ns - g->timing.t_http_start_ns) : 0u;
        span.start_time_unix_ns = g->timing.start_unix_ns;
        span.end_time_unix_ns   = g->timing.start_unix_ns + dur_ns;
        span.http_status        = http_status;
        span.api                = g->api;
        span.transport_outcome  = transport_outcome;
        span.infer_outcome      = g->infer_outcome;
        span.has_inference      = g->infer_observed;
        span.status_error       = (transport_outcome != TRIPI_METRICS_TRANSPORT_OK) ||
                                  (http_status >= 500) ||
                                  (g->infer_observed &&
                                   g->infer_outcome != TRIPI_METRICS_INFER_OK &&
                                   g->infer_outcome != TRIPI_METRICS_INFER_LENGTH);
        copy_bounded(span.route, sizeof(span.route), g->route);
        copy_bounded(span.model, sizeof(span.model), bounded_model);
        copy_bounded(span.request_id, sizeof(span.request_id), g->request_id);
        copy_bounded(span.error_message, sizeof(span.error_message), g->error_message);
        span.prompt_tokens    = g->prompt_tokens;
        span.generated_tokens = g->generated_tokens;
        span.cached_tokens    = g->cached_tokens;
        span.queue_wait_ms    = g->queue_wait_s * 1e3;
        span.prefill_ms       = g->prefill_s * 1e3;
        span.ttft_infer_ms    = g->ttft_infer_s * 1e3;
        span.ttft_wire_ms     = g->ttft_wire_s * 1e3;
        span.infer_ms         = g->infer_s * 1e3;
        span.n_extra_attrs    = g->n_extra_attrs <= TRIPI_OTEL_MAX_EXTRA_ATTRS
                                ? g->n_extra_attrs : TRIPI_OTEL_MAX_EXTRA_ATTRS;
        for (uint32_t i = 0u; i < span.n_extra_attrs; i++) {
            span.extra_attrs[i] = g->extra_attrs[i];
        }
        (void)tripi_otel_exporter_enqueue(otel, &span);
    }

    return true;
}

bool tripi_metrics_guard_finish(TriPiMetricsGuard *g, int http_status,
                                TriPiMetricsTransportOutcome transport_outcome) {
    return tripi_metrics_guard_finish_at_ns(g, http_status, transport_outcome,
                                            tripi_metrics_now_mono_ns());
}

void tripi_metrics_guard_cleanup_cb(void *guard_ptr) {
    TriPiMetricsGuard *g = (TriPiMetricsGuard *)guard_ptr;
    if (!g || !g->active || g->http_observed) return;
    (void)tripi_metrics_guard_finish(g, g->default_status, g->default_transport_outcome);
}

/* ============================================================================
 * Synchronized Snapshot (Single Lock Acquisition, Lock-Free Formatting After)
 * ============================================================================ */

void tripi_metrics_snapshot_at_ns(TriPiMetrics *m, uint64_t now_mono_ns,
                                  TriPiMetricsSnapshot *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!m) return;

    TriPiOtelExporter *otel = NULL;

    pthread_mutex_lock(&m->mu);
    copy_bounded(out->version, sizeof(out->version), m->version);
    copy_bounded(out->build_revision, sizeof(out->build_revision), m->build_revision);
    out->has_build_revision = m->has_build_revision;
    if (now_mono_ns >= m->start_mono_ns) {
        out->uptime_seconds = sanitize_finite_nonneg((double)(now_mono_ns - m->start_mono_ns) / 1e9);
    }

    out->http_requests_total     = m->http_requests_total;
    out->http_requests_ok        = m->http_requests_ok;
    out->http_requests_err       = m->http_requests_err;
    out->http_requests_in_flight = m->http_requests_in_flight;
    out->infer_requests_ok       = m->infer_requests_ok;
    out->infer_requests_err      = m->infer_requests_err;

    memcpy(out->routes, m->routes, sizeof(out->routes));
    out->n_routes = m->n_routes;
    memcpy(out->models, m->models, sizeof(out->models));
    out->n_models = m->n_models;

    out->n_http_series = m->n_http_series;
    if (m->n_http_series > 0u) {
        memcpy(out->http_series, m->http_series,
               m->n_http_series * sizeof(TriPiMetricsHttpSeries));
    }
    out->http_series_overflow_count = m->http_series_overflow_count;

    out->n_infer_series = m->n_infer_series;
    if (m->n_infer_series > 0u) {
        memcpy(out->infer_series, m->infer_series,
               m->n_infer_series * sizeof(TriPiMetricsInferSeries));
    }
    out->infer_series_overflow_count = m->infer_series_overflow_count;

    out->prompt_tokens_total          = m->prompt_tokens_total;
    out->generated_tokens_total       = m->generated_tokens_total;
    out->cached_tokens_total          = m->cached_tokens_total;
    out->uncached_prompt_tokens_total = m->uncached_prompt_tokens_total;
    out->infer_runs_total             = m->infer_runs_total;
    out->sum_pp_tps                   = sanitize_finite_nonneg(m->sum_pp_tps);
    out->sum_dec_tps                  = sanitize_finite_nonneg(m->sum_dec_tps);

    out->spec_drafted_tokens_total   = m->spec_drafted_tokens_total;
    out->spec_accepted_tokens_total  = m->spec_accepted_tokens_total;
    out->spec_committed_tokens_total = m->spec_committed_tokens_total;
    out->spec_passes_total           = m->spec_passes_total;
    memcpy(out->spec_bypass_total, m->spec_bypass_total, sizeof(out->spec_bypass_total));
    out->spec_skipped_steps_total    = m->spec_skipped_steps_total;
    out->spec_reprobes_total         = m->spec_reprobes_total;
    out->spec_off_events_total       = m->spec_off_events_total;

    memcpy(out->queue_rejections_total, m->queue_rejections_total,
           sizeof(out->queue_rejections_total));
    out->queue_timeouts_total        = m->queue_timeouts_total;

    out->prefix_hits_total           = m->prefix_hits_total;
    out->prefix_misses_total         = m->prefix_misses_total;
    out->prefix_saves_total          = m->prefix_saves_total;
    out->prefix_evictions_total      = m->prefix_evictions_total;
    out->prefix_evict_blocked_total  = m->prefix_evict_blocked_total;
    out->prefix_tok_hits_total       = m->prefix_tok_hits_total;
    out->prefix_tok_misses_total     = m->prefix_tok_misses_total;

    out->disk_ckpt_hits_total        = m->disk_ckpt_hits_total;
    out->disk_ckpt_misses_total      = m->disk_ckpt_misses_total;
    out->disk_ckpt_saves_total       = m->disk_ckpt_saves_total;
    out->disk_ckpt_rejects_total     = m->disk_ckpt_rejects_total;

    out->stream_stalls_total         = m->stream_stalls_total;
    out->stream_cancels_total        = m->stream_cancels_total;

    out->recall_ingests_total        = m->recall_ingests_total;
    out->recall_queries_total        = m->recall_queries_total;
    out->recall_hits_total           = m->recall_hits_total;
    out->recall_misses_total         = m->recall_misses_total;
    out->recall_compresses_total     = m->recall_compresses_total;
    out->recall_auto_injects_total   = m->recall_auto_injects_total;
    out->recall_skipped_total        = m->recall_skipped_total;
    out->recall_injected_tokens_total = m->recall_injected_tokens_total;

    out->hist_http_duration       = m->hist_http_duration;
    out->hist_infer_duration      = m->hist_infer_duration;
    out->hist_queue_wait          = m->hist_queue_wait;
    out->hist_prefill_duration    = m->hist_prefill_duration;
    out->hist_infer_ttft          = m->hist_infer_ttft;
    out->hist_wire_ttft           = m->hist_wire_ttft;
    out->hist_recall_query        = m->hist_recall_query;
    out->hist_infer_itl           = m->hist_infer_itl;
    out->hist_wire_chunk_interval = m->hist_wire_chunk_interval;

    out->gauges = m->gauges;

    out->overflow_routes_total       = m->overflow_routes_total;
    out->overflow_models_total       = m->overflow_models_total;
    out->overflow_http_series_total  = m->overflow_http_series_total;
    out->overflow_infer_series_total = m->overflow_infer_series_total;
    out->invalid_observations_total  = m->invalid_observations_total;

    otel = m->otel;
    pthread_mutex_unlock(&m->mu);

    /* Lock-free atomic read of OTel counters outside m->mu (zero lock nesting). */
    if (otel) {
        TriPiOtelStats os;
        tripi_otel_exporter_stats(otel, &os);
        out->otel_spans_enqueued_total = os.spans_enqueued;
        out->otel_spans_exported_total = os.spans_exported;
        out->otel_spans_dropped_total  = os.spans_dropped;
        out->otel_export_errors_total  = os.export_errors;
        out->otel_queue_depth          = os.queue_depth;
        out->otel_queue_capacity       = os.queue_capacity;
    }
}

void tripi_metrics_snapshot(TriPiMetrics *m, TriPiMetricsSnapshot *out) {
    tripi_metrics_snapshot_at_ns(m, tripi_metrics_now_mono_ns(), out);
}

/* ============================================================================
 * Lock-Free Prometheus 0.0.4 Text Exposition Renderer
 * ============================================================================ */

static void emit_header(FmtBuf *fb, const char *name, const char *type, const char *help) {
    fb_printf(fb, "# HELP %s %s\n# TYPE %s %s\n", name, help, name, type);
}

static void emit_hist_std(FmtBuf *fb, const char *name, const char *help,
                          const TriPiMetricsHistStd *h) {
    emit_header(fb, name, "histogram", help);
    uint64_t cum = 0u;
    for (size_t i = 0u; i < TRIPI_METRICS_STD_BUCKETS; i++) {
        cum += h->bins[i];
        fb_printf(fb, "%s_bucket{le=\"%s\"} %llu\n",
                  name, kStdBoundLabels[i], (unsigned long long)cum);
    }
    cum += h->bins[TRIPI_METRICS_STD_BUCKETS];
    fb_printf(fb, "%s_bucket{le=\"+Inf\"} %llu\n", name, (unsigned long long)cum);
    fb_printf(fb, "%s_sum %.12g\n", name, sanitize_finite_nonneg(h->sum));
    fb_printf(fb, "%s_count %llu\n", name, (unsigned long long)cum);
}

static void emit_hist_itl(FmtBuf *fb, const char *name, const char *help,
                          const TriPiMetricsHistItl *h) {
    emit_header(fb, name, "histogram", help);
    uint64_t cum = 0u;
    for (size_t i = 0u; i < TRIPI_METRICS_ITL_BUCKETS; i++) {
        cum += h->bins[i];
        fb_printf(fb, "%s_bucket{le=\"%s\"} %llu\n",
                  name, kItlBoundLabels[i], (unsigned long long)cum);
    }
    cum += h->bins[TRIPI_METRICS_ITL_BUCKETS];
    fb_printf(fb, "%s_bucket{le=\"+Inf\"} %llu\n", name, (unsigned long long)cum);
    fb_printf(fb, "%s_sum %.12g\n", name, sanitize_finite_nonneg(h->sum));
    fb_printf(fb, "%s_count %llu\n", name, (unsigned long long)cum);
}

static int cmp_http_series_idx(const TriPiMetricsSnapshot *snap, uint32_t ia, uint32_t ib) {
    const TriPiMetricsHttpSeries *a = &snap->http_series[ia];
    const TriPiMetricsHttpSeries *b = &snap->http_series[ib];
    int c = strcmp(snap->routes[a->route_slot], snap->routes[b->route_slot]);
    if (c != 0) return c;
    if (a->api != b->api) return (int)a->api - (int)b->api;
    if (a->status_bucket != b->status_bucket) return (int)a->status_bucket - (int)b->status_bucket;
    return (int)a->transport_outcome - (int)b->transport_outcome;
}

static int cmp_infer_series_idx(const TriPiMetricsSnapshot *snap, uint32_t ia, uint32_t ib) {
    const TriPiMetricsInferSeries *a = &snap->infer_series[ia];
    const TriPiMetricsInferSeries *b = &snap->infer_series[ib];
    int c = strcmp(snap->models[a->model_slot].id, snap->models[b->model_slot].id);
    if (c != 0) return c;
    if (a->api != b->api) return (int)a->api - (int)b->api;
    return (int)a->outcome - (int)b->outcome;
}

/* Collect sorted indices of active model slots (named slots alphabetically, "_other" last). */
static uint32_t collect_sorted_models(const TriPiMetricsSnapshot *snap,
                                      uint32_t out[TRIPI_METRICS_TOTAL_MODEL_SLOTS],
                                      bool slot_state_only) {
    uint32_t n = 0u;
    uint32_t limit = snap->n_models <= TRIPI_METRICS_MAX_MODEL_SLOTS
                     ? snap->n_models : TRIPI_METRICS_MAX_MODEL_SLOTS;
    for (uint32_t i = 0u; i < limit; i++) {
        if (!snap->models[i].used) continue;
        if (slot_state_only && !snap->models[i].has_slot_state) continue;
        out[n++] = i;
    }
    /* Insertion sort named slots by model ID for deterministic golden output. */
    for (uint32_t i = 1u; i < n; i++) {
        uint32_t key = out[i];
        uint32_t j = i;
        while (j > 0u && strcmp(snap->models[out[j - 1u]].id, snap->models[key].id) > 0) {
            out[j] = out[j - 1u];
            j--;
        }
        out[j] = key;
    }
    if (snap->models[TRIPI_METRICS_MODEL_OTHER_SLOT].used &&
        (!slot_state_only || snap->models[TRIPI_METRICS_MODEL_OTHER_SLOT].has_slot_state)) {
        out[n++] = TRIPI_METRICS_MODEL_OTHER_SLOT;
    }
    return n;
}

static void emit_model_label_line_u64(FmtBuf *fb, const char *metric, const char *model_id,
                                      uint64_t val) {
    fb_printf(fb, "%s{model=\"", metric);
    fb_prom_label_val(fb, model_id);
    fb_printf(fb, "\"} %llu\n", (unsigned long long)val);
}

static void emit_model_label_line_i32(FmtBuf *fb, const char *metric, const char *model_id,
                                      int32_t val) {
    fb_printf(fb, "%s{model=\"", metric);
    fb_prom_label_val(fb, model_id);
    fb_printf(fb, "\"} %d\n", (int)val);
}

size_t tripi_metrics_format_prometheus(const TriPiMetricsSnapshot *snap,
                                       char *out, size_t out_cap) {
    FmtBuf fb;
    fb_init(&fb, out, out_cap);
    if (!snap) return fb_finish(&fb);

    /* 1. Build info & process/server gauges */
    emit_header(&fb, "tripi_build_info", "gauge",
                "TriPi server build metadata (revision label present only when explicitly configured).");
    fb_puts(&fb, "tripi_build_info{version=\"");
    fb_prom_label_val(&fb, snap->version[0] ? snap->version : TRIPI_VERSION);
    fb_putc(&fb, '"');
    if (snap->has_build_revision && snap->build_revision[0] != '\0') {
        fb_puts(&fb, ",revision=\"");
        fb_prom_label_val(&fb, snap->build_revision);
        fb_putc(&fb, '"');
    }
    fb_puts(&fb, "} 1\n");

    emit_header(&fb, "tripi_process_uptime_seconds", "gauge",
                "Monotonic uptime of the TriPi server process in seconds.");
    fb_printf(&fb, "tripi_process_uptime_seconds %.12g\n",
              sanitize_finite_nonneg(snap->uptime_seconds));

    emit_header(&fb, "tripi_model_load_duration_seconds", "gauge",
                "Last measured model load duration in seconds.");
    fb_printf(&fb, "tripi_model_load_duration_seconds %.12g\n",
              sanitize_finite_nonneg(snap->gauges.load_ms / 1e3));

    emit_header(&fb, "tripi_process_resident_memory_bytes", "gauge",
                "Current process resident set size (RSS) in bytes.");
    fb_printf(&fb, "tripi_process_resident_memory_bytes %.12g\n",
              sanitize_finite_nonneg(snap->gauges.rss_mib * 1024.0 * 1024.0));

    emit_header(&fb, "tripi_process_resident_memory_high_water_bytes", "gauge",
                "Process resident memory high-water mark (VmHWM) in bytes.");
    fb_printf(&fb, "tripi_process_resident_memory_high_water_bytes %.12g\n",
              sanitize_finite_nonneg(snap->gauges.hwm_mib * 1024.0 * 1024.0));

    /* 2. HTTP transport counters & in-flight gauge (separate from inference outcomes) */
    emit_header(&fb, "tripi_http_requests_total", "counter",
                "Total HTTP requests observed once per request by route template, API, HTTP status, and transport outcome.");
    uint32_t n_http = snap->n_http_series <= TRIPI_METRICS_MAX_HTTP_SERIES
                      ? snap->n_http_series : TRIPI_METRICS_MAX_HTTP_SERIES;
    uint32_t http_ord[TRIPI_METRICS_MAX_HTTP_SERIES];
    for (uint32_t i = 0u; i < n_http; i++) http_ord[i] = i;
    for (uint32_t i = 1u; i < n_http; i++) {
        uint32_t key = http_ord[i];
        uint32_t j = i;
        while (j > 0u && cmp_http_series_idx(snap, http_ord[j - 1u], key) > 0) {
            http_ord[j] = http_ord[j - 1u];
            j--;
        }
        http_ord[j] = key;
    }
    bool             emitted_http_overflow_key = false;
    for (uint32_t i = 0u; i < n_http; i++) {
        const TriPiMetricsHttpSeries *s = &snap->http_series[http_ord[i]];
        const char *rname = s->route_slot <= TRIPI_METRICS_ROUTE_OTHER_SLOT
                            ? snap->routes[s->route_slot] : "_other";
        uint64_t cnt = s->count;
        if (s->route_slot == TRIPI_METRICS_ROUTE_OTHER_SLOT &&
            s->api == TRIPI_METRICS_API_UNKNOWN &&
            s->status_bucket == TRIPI_METRICS_STATUS_OTHER &&
            s->transport_outcome == TRIPI_METRICS_TRANSPORT_WRITE_ERROR) {
            cnt += snap->http_series_overflow_count;
            emitted_http_overflow_key = true;
        }
        fb_puts(&fb, "tripi_http_requests_total{route=\"");
        fb_prom_label_val(&fb, rname[0] ? rname : "_other");
        fb_printf(&fb, "\",api=\"%s\",status=\"%s\",transport_outcome=\"%s\"} %llu\n",
                  tripi_metrics_api_str((TriPiMetricsApi)s->api),
                  tripi_metrics_status_bucket_str((TriPiMetricsStatusBucket)s->status_bucket),
                  tripi_metrics_transport_outcome_str((TriPiMetricsTransportOutcome)s->transport_outcome),
                  (unsigned long long)cnt);
    }
    if (snap->http_series_overflow_count > 0u && !emitted_http_overflow_key) {
        fb_printf(&fb,
                  "tripi_http_requests_total{route=\"_other\",api=\"unknown\",status=\"other\",transport_outcome=\"write_error\"} %llu\n",
                  (unsigned long long)snap->http_series_overflow_count);
    }

    emit_header(&fb, "tripi_http_requests_in_flight", "gauge",
                "Current number of HTTP requests actively being handled.");
    fb_printf(&fb, "tripi_http_requests_in_flight %lld\n",
              (long long)(snap->http_requests_in_flight >= 0 ? snap->http_requests_in_flight : 0));

    /* 3. Inference completions & tokens (separate from HTTP transport) */
    emit_header(&fb, "tripi_inference_completions_total", "counter",
                "Total inference executions completed by bounded model slot, API adapter, and inference outcome.");
    uint32_t n_inf = snap->n_infer_series <= TRIPI_METRICS_MAX_INFER_SERIES
                     ? snap->n_infer_series : TRIPI_METRICS_MAX_INFER_SERIES;
    uint32_t inf_ord[TRIPI_METRICS_MAX_INFER_SERIES];
    for (uint32_t i = 0u; i < n_inf; i++) inf_ord[i] = i;
    for (uint32_t i = 1u; i < n_inf; i++) {
        uint32_t key = inf_ord[i];
        uint32_t j = i;
        while (j > 0u && cmp_infer_series_idx(snap, inf_ord[j - 1u], key) > 0) {
            inf_ord[j] = inf_ord[j - 1u];
            j--;
        }
        inf_ord[j] = key;
    }
    bool emitted_infer_overflow_key = false;
    for (uint32_t i = 0u; i < n_inf; i++) {
        const TriPiMetricsInferSeries *s = &snap->infer_series[inf_ord[i]];
        const char *mname = s->model_slot <= TRIPI_METRICS_MODEL_OTHER_SLOT
                            ? snap->models[s->model_slot].id : "_other";
        uint64_t cnt = s->count;
        if (s->model_slot == TRIPI_METRICS_MODEL_OTHER_SLOT &&
            s->api == TRIPI_METRICS_API_UNKNOWN &&
            s->outcome == TRIPI_METRICS_INFER_ERROR) {
            cnt += snap->infer_series_overflow_count;
            emitted_infer_overflow_key = true;
        }
        fb_puts(&fb, "tripi_inference_completions_total{model=\"");
        fb_prom_label_val(&fb, mname[0] ? mname : "_other");
        fb_printf(&fb, "\",api=\"%s\",outcome=\"%s\"} %llu\n",
                  tripi_metrics_api_str((TriPiMetricsApi)s->api),
                  tripi_metrics_infer_outcome_str((TriPiMetricsInferOutcome)s->outcome),
                  (unsigned long long)cnt);
    }
    if (snap->infer_series_overflow_count > 0u && !emitted_infer_overflow_key) {
        fb_printf(&fb,
                  "tripi_inference_completions_total{model=\"_other\",api=\"unknown\",outcome=\"error\"} %llu\n",
                  (unsigned long long)snap->infer_series_overflow_count);
    }

    uint32_t active_models[TRIPI_METRICS_TOTAL_MODEL_SLOTS];
    uint32_t n_active_models = collect_sorted_models(snap, active_models, false);

    emit_header(&fb, "tripi_inference_tokens_total", "counter",
                "Total inference tokens processed by bounded model slot and token type.");
    for (uint32_t i = 0u; i < n_active_models; i++) {
        const TriPiMetricsModelSlot *ms = &snap->models[active_models[i]];
        const char *mid = ms->id[0] ? ms->id : "_other";
        fb_puts(&fb, "tripi_inference_tokens_total{model=\"");
        fb_prom_label_val(&fb, mid);
        fb_printf(&fb, "\",type=\"prompt\"} %llu\n", (unsigned long long)ms->prompt_tokens_total);

        fb_puts(&fb, "tripi_inference_tokens_total{model=\"");
        fb_prom_label_val(&fb, mid);
        fb_printf(&fb, "\",type=\"generated\"} %llu\n", (unsigned long long)ms->generated_tokens_total);

        fb_puts(&fb, "tripi_inference_tokens_total{model=\"");
        fb_prom_label_val(&fb, mid);
        fb_printf(&fb, "\",type=\"cached\"} %llu\n", (unsigned long long)ms->cached_tokens_total);

        fb_puts(&fb, "tripi_inference_tokens_total{model=\"");
        fb_prom_label_val(&fb, mid);
        fb_printf(&fb, "\",type=\"uncached_prompt\"} %llu\n",
                  (unsigned long long)ms->uncached_prompt_tokens_total);
    }

    /* 4. Latency histograms (raw monotonic observations -> cumulative buckets) */
    emit_hist_std(&fb, "tripi_http_request_duration_seconds",
                  "End-to-end HTTP wire request duration from ingress to final flush in seconds.",
                  &snap->hist_http_duration);
    emit_hist_std(&fb, "tripi_inference_duration_seconds",
                  "Pure inference execution duration from slot admission to inference completion in seconds.",
                  &snap->hist_infer_duration);
    emit_hist_std(&fb, "tripi_inference_queue_wait_seconds",
                  "Time spent waiting in the scheduler queue from enqueue to admission in seconds.",
                  &snap->hist_queue_wait);
    emit_hist_std(&fb, "tripi_inference_prefill_duration_seconds",
                  "Prefill duration from prefill start to first committed token in seconds.",
                  &snap->hist_prefill_duration);
    emit_hist_std(&fb, "tripi_inference_ttft_seconds",
                  "Inference time to first committed token from enqueue in seconds.",
                  &snap->hist_infer_ttft);
    emit_hist_std(&fb, "tripi_wire_ttft_seconds",
                  "Client wire time to first flushed token chunk from HTTP ingress in seconds.",
                  &snap->hist_wire_ttft);
    emit_hist_itl(&fb, "tripi_inference_itl_seconds",
                  "True inter-token latency between consecutive committed inference tokens in seconds.",
                  &snap->hist_infer_itl);
    emit_hist_itl(&fb, "tripi_wire_chunk_interval_seconds",
                  "Wire interval between consecutive flushed HTTP SSE/NDJSON chunks in seconds.",
                  &snap->hist_wire_chunk_interval);
    emit_hist_std(&fb, "tripi_recall_query_duration_seconds",
                  "Recall store lookup duration in seconds.",
                  &snap->hist_recall_query);

    /* 5. Speculation counters & gauges */
    emit_header(&fb, "tripi_speculation_tokens_total", "counter",
                "Total speculative decoding tokens by stage (drafted, accepted, committed).");
    fb_printf(&fb, "tripi_speculation_tokens_total{type=\"drafted\"} %llu\n",
              (unsigned long long)snap->spec_drafted_tokens_total);
    fb_printf(&fb, "tripi_speculation_tokens_total{type=\"accepted\"} %llu\n",
              (unsigned long long)snap->spec_accepted_tokens_total);
    fb_printf(&fb, "tripi_speculation_tokens_total{type=\"committed\"} %llu\n",
              (unsigned long long)snap->spec_committed_tokens_total);

    emit_header(&fb, "tripi_speculation_passes_total", "counter",
                "Total speculative draft/verify passes executed.");
    fb_printf(&fb, "tripi_speculation_passes_total %llu\n",
              (unsigned long long)snap->spec_passes_total);

    emit_header(&fb, "tripi_speculation_bypass_total", "counter",
                "Total requests or steps bypassing speculative decoding by reason.");
    for (int i = 0; i < (int)TRIPI_METRICS_SPEC_BYPASS_COUNT; i++) {
        fb_printf(&fb, "tripi_speculation_bypass_total{reason=\"%s\"} %llu\n",
                  tripi_metrics_spec_bypass_str((TriPiMetricsSpecBypassReason)i),
                  (unsigned long long)snap->spec_bypass_total[i]);
    }

    emit_header(&fb, "tripi_speculation_skipped_steps_total", "counter",
                "Total speculative steps skipped by the runtime economics gate.");
    fb_printf(&fb, "tripi_speculation_skipped_steps_total %llu\n",
              (unsigned long long)snap->spec_skipped_steps_total);

    emit_header(&fb, "tripi_speculation_reprobes_total", "counter",
                "Total speculative economics gate reprobes.");
    fb_printf(&fb, "tripi_speculation_reprobes_total %llu\n",
              (unsigned long long)snap->spec_reprobes_total);

    emit_header(&fb, "tripi_speculation_off_events_total", "counter",
                "Total speculative economics gate disable transitions.");
    fb_printf(&fb, "tripi_speculation_off_events_total %llu\n",
              (unsigned long long)snap->spec_off_events_total);

    emit_header(&fb, "tripi_speculation_draft_k", "gauge",
                "Current active speculative draft length k.");
    fb_printf(&fb, "tripi_speculation_draft_k %d\n", snap->gauges.spec_k_current);

    emit_header(&fb, "tripi_speculation_gate_ratio", "gauge",
                "Latest speculative economics gate speed ratio.");
    fb_printf(&fb, "tripi_speculation_gate_ratio %.12g\n",
              sanitize_finite_nonneg(snap->gauges.spec_gate_ratio_x1000 / 1e3));

    /* 6. Queue, batching & stream stall metrics */
    emit_header(&fb, "tripi_queue_depth", "gauge",
                "Current number of inference requests waiting in the scheduler queue.");
    fb_printf(&fb, "tripi_queue_depth %d\n", snap->gauges.queued_requests);

    emit_header(&fb, "tripi_queue_capacity", "gauge",
                "Configured scheduler queue capacity.");
    fb_printf(&fb, "tripi_queue_capacity %d\n", snap->gauges.queue_capacity);

    emit_header(&fb, "tripi_active_requests", "gauge",
                "Current number of actively executing inference requests.");
    fb_printf(&fb, "tripi_active_requests %d\n", snap->gauges.active_requests);

    emit_header(&fb, "tripi_batch_cap_effective", "gauge",
                "Current effective continuous batching concurrency cap.");
    fb_printf(&fb, "tripi_batch_cap_effective %d\n", snap->gauges.effective_batch_cap);

    emit_header(&fb, "tripi_batch_steps_total", "counter",
                "Total multi-request batched decode/prefill steps.");
    fb_printf(&fb, "tripi_batch_steps_total %llu\n",
              (unsigned long long)snap->gauges.batched_steps);

    emit_header(&fb, "tripi_batch_tokens_total", "counter",
                "Total tokens produced across batched steps.");
    fb_printf(&fb, "tripi_batch_tokens_total %llu\n",
              (unsigned long long)snap->gauges.batched_tokens);

    emit_header(&fb, "tripi_queue_rejections_total", "counter",
                "Total inference admission rejections by reason.");
    for (int i = 0; i < (int)TRIPI_METRICS_QREJECT_COUNT; i++) {
        fb_printf(&fb, "tripi_queue_rejections_total{reason=\"%s\"} %llu\n",
                  tripi_metrics_queue_reject_str((TriPiMetricsQueueRejectReason)i),
                  (unsigned long long)snap->queue_rejections_total[i]);
    }

    emit_header(&fb, "tripi_queue_timeouts_total", "counter",
                "Total queued requests expired before admission.");
    fb_printf(&fb, "tripi_queue_timeouts_total %llu\n",
              (unsigned long long)snap->queue_timeouts_total);

    emit_header(&fb, "tripi_stream_stalls_total", "counter",
                "Total SSE/NDJSON stream backpressure pauses caused by slow readers.");
    fb_printf(&fb, "tripi_stream_stalls_total %llu\n",
              (unsigned long long)snap->stream_stalls_total);

    emit_header(&fb, "tripi_stream_cancels_total", "counter",
                "Total streams cancelled due to stall deadline or hard-water overflow.");
    fb_printf(&fb, "tripi_stream_cancels_total %llu\n",
              (unsigned long long)snap->stream_cancels_total);

    /* 7. KV cache, prefix cache & disk checkpoints */
    emit_header(&fb, "tripi_kv_cache_used_bytes", "gauge",
                "Current KV cache memory allocated in bytes.");
    fb_printf(&fb, "tripi_kv_cache_used_bytes %llu\n",
              (unsigned long long)snap->gauges.kv_used_bytes);

    emit_header(&fb, "tripi_kv_cache_capacity_bytes", "gauge",
                "Configured KV cache memory capacity in bytes.");
    fb_printf(&fb, "tripi_kv_cache_capacity_bytes %llu\n",
              (unsigned long long)snap->gauges.kv_capacity_bytes);

    emit_header(&fb, "tripi_prefix_cache_events_total", "counter",
                "Total split-prefix KV checkpoint cache events by result.");
    fb_printf(&fb, "tripi_prefix_cache_events_total{result=\"hit\"} %llu\n",
              (unsigned long long)snap->prefix_hits_total);
    fb_printf(&fb, "tripi_prefix_cache_events_total{result=\"miss\"} %llu\n",
              (unsigned long long)snap->prefix_misses_total);
    fb_printf(&fb, "tripi_prefix_cache_events_total{result=\"save\"} %llu\n",
              (unsigned long long)snap->prefix_saves_total);
    fb_printf(&fb, "tripi_prefix_cache_events_total{result=\"eviction\"} %llu\n",
              (unsigned long long)snap->prefix_evictions_total);
    fb_printf(&fb, "tripi_prefix_cache_events_total{result=\"evict_blocked\"} %llu\n",
              (unsigned long long)snap->prefix_evict_blocked_total);

    emit_header(&fb, "tripi_prefix_token_cache_events_total", "counter",
                "Total server prefix-tokenization cache events by result.");
    fb_printf(&fb, "tripi_prefix_token_cache_events_total{result=\"hit\"} %llu\n",
              (unsigned long long)snap->prefix_tok_hits_total);
    fb_printf(&fb, "tripi_prefix_token_cache_events_total{result=\"miss\"} %llu\n",
              (unsigned long long)snap->prefix_tok_misses_total);

    emit_header(&fb, "tripi_prefix_cache_entries", "gauge",
                "Current number of resident split-prefix checkpoint entries.");
    fb_printf(&fb, "tripi_prefix_cache_entries %d\n", snap->gauges.prefix_entries);

    emit_header(&fb, "tripi_prefix_cache_pinned_entries", "gauge",
                "Current number of pinned split-prefix checkpoint entries.");
    fb_printf(&fb, "tripi_prefix_cache_pinned_entries %d\n", snap->gauges.prefix_pinned);

    emit_header(&fb, "tripi_disk_checkpoint_events_total", "counter",
                "Total persistent disk checkpoint events by result.");
    fb_printf(&fb, "tripi_disk_checkpoint_events_total{result=\"hit\"} %llu\n",
              (unsigned long long)snap->disk_ckpt_hits_total);
    fb_printf(&fb, "tripi_disk_checkpoint_events_total{result=\"miss\"} %llu\n",
              (unsigned long long)snap->disk_ckpt_misses_total);
    fb_printf(&fb, "tripi_disk_checkpoint_events_total{result=\"save\"} %llu\n",
              (unsigned long long)snap->disk_ckpt_saves_total);
    fb_printf(&fb, "tripi_disk_checkpoint_events_total{result=\"reject\"} %llu\n",
              (unsigned long long)snap->disk_ckpt_rejects_total);

    emit_header(&fb, "tripi_disk_checkpoint_last_bytes", "gauge",
                "Size of the most recently saved or restored disk checkpoint in bytes.");
    fb_printf(&fb, "tripi_disk_checkpoint_last_bytes %llu\n",
              (unsigned long long)snap->gauges.disk_ckpt_last_bytes);

    /* 8. Recall counters & gauges */
    emit_header(&fb, "tripi_recall_events_total", "counter",
                "Total recall subsystem events by type.");
    fb_printf(&fb, "tripi_recall_events_total{type=\"ingest\"} %llu\n",
              (unsigned long long)snap->recall_ingests_total);
    fb_printf(&fb, "tripi_recall_events_total{type=\"query\"} %llu\n",
              (unsigned long long)snap->recall_queries_total);
    fb_printf(&fb, "tripi_recall_events_total{type=\"hit\"} %llu\n",
              (unsigned long long)snap->recall_hits_total);
    fb_printf(&fb, "tripi_recall_events_total{type=\"miss\"} %llu\n",
              (unsigned long long)snap->recall_misses_total);
    fb_printf(&fb, "tripi_recall_events_total{type=\"compress\"} %llu\n",
              (unsigned long long)snap->recall_compresses_total);
    fb_printf(&fb, "tripi_recall_events_total{type=\"auto_inject\"} %llu\n",
              (unsigned long long)snap->recall_auto_injects_total);
    fb_printf(&fb, "tripi_recall_events_total{type=\"skipped\"} %llu\n",
              (unsigned long long)snap->recall_skipped_total);

    emit_header(&fb, "tripi_recall_injected_tokens_total", "counter",
                "Total prompt tokens injected by the recall subsystem.");
    fb_printf(&fb, "tripi_recall_injected_tokens_total %llu\n",
              (unsigned long long)snap->recall_injected_tokens_total);

    emit_header(&fb, "tripi_recall_chunks", "gauge",
                "Current number of indexed chunks in the recall store.");
    fb_printf(&fb, "tripi_recall_chunks %llu\n",
              (unsigned long long)snap->gauges.recall_chunks);

    /* 9. Extensible S5 model-slot lifecycle & resource metrics (strictly <= 33 models) */
    uint32_t slot_models[TRIPI_METRICS_TOTAL_MODEL_SLOTS];
    uint32_t n_slot_models = collect_sorted_models(snap, slot_models, true);

    emit_header(&fb, "tripi_model_slot_state", "gauge",
                "Model slot lifecycle state (0=empty,1=loading,2=ready,3=draining,4=reloading,5=faulted).");
    for (uint32_t i = 0u; i < n_slot_models; i++) {
        const TriPiMetricsModelSlot *ms = &snap->models[slot_models[i]];
        emit_model_label_line_i32(&fb, "tripi_model_slot_state", ms->id[0] ? ms->id : "_other", ms->state);
    }

    emit_header(&fb, "tripi_model_slot_generation", "gauge",
                "Current load generation number for each bounded model slot.");
    for (uint32_t i = 0u; i < n_slot_models; i++) {
        const TriPiMetricsModelSlot *ms = &snap->models[slot_models[i]];
        emit_model_label_line_u64(&fb, "tripi_model_slot_generation", ms->id[0] ? ms->id : "_other", ms->generation);
    }

    emit_header(&fb, "tripi_model_slot_loads_total", "counter",
                "Total runtime load completions for each bounded model slot.");
    for (uint32_t i = 0u; i < n_slot_models; i++) {
        const TriPiMetricsModelSlot *ms = &snap->models[slot_models[i]];
        emit_model_label_line_u64(&fb, "tripi_model_slot_loads_total", ms->id[0] ? ms->id : "_other", ms->loads_total);
    }

    emit_header(&fb, "tripi_model_slot_evictions_total", "counter",
                "Total idle/TTL evictions for each bounded model slot.");
    for (uint32_t i = 0u; i < n_slot_models; i++) {
        const TriPiMetricsModelSlot *ms = &snap->models[slot_models[i]];
        emit_model_label_line_u64(&fb, "tripi_model_slot_evictions_total", ms->id[0] ? ms->id : "_other", ms->evictions_total);
    }

    emit_header(&fb, "tripi_model_slot_faults_total", "counter",
                "Total load or runtime fault transitions for each bounded model slot.");
    for (uint32_t i = 0u; i < n_slot_models; i++) {
        const TriPiMetricsModelSlot *ms = &snap->models[slot_models[i]];
        emit_model_label_line_u64(&fb, "tripi_model_slot_faults_total", ms->id[0] ? ms->id : "_other", ms->faults_total);
    }

    emit_header(&fb, "tripi_model_slot_active_leases", "gauge",
                "Current active generation-checked leases held on each bounded model slot.");
    for (uint32_t i = 0u; i < n_slot_models; i++) {
        const TriPiMetricsModelSlot *ms = &snap->models[slot_models[i]];
        emit_model_label_line_u64(&fb, "tripi_model_slot_active_leases", ms->id[0] ? ms->id : "_other", ms->active_leases);
    }

    emit_header(&fb, "tripi_model_slot_ram_reserved_bytes", "gauge",
                "Reserved RAM admission budget for each bounded model slot in bytes.");
    for (uint32_t i = 0u; i < n_slot_models; i++) {
        const TriPiMetricsModelSlot *ms = &snap->models[slot_models[i]];
        emit_model_label_line_u64(&fb, "tripi_model_slot_ram_reserved_bytes", ms->id[0] ? ms->id : "_other", ms->ram_reserved_bytes);
    }

    emit_header(&fb, "tripi_model_slot_ram_actual_bytes", "gauge",
                "Observed actual RAM usage for each bounded model slot in bytes.");
    for (uint32_t i = 0u; i < n_slot_models; i++) {
        const TriPiMetricsModelSlot *ms = &snap->models[slot_models[i]];
        emit_model_label_line_u64(&fb, "tripi_model_slot_ram_actual_bytes", ms->id[0] ? ms->id : "_other", ms->ram_actual_bytes);
    }

    emit_header(&fb, "tripi_model_slot_kv_bytes", "gauge",
                "KV cache bytes allocated for each bounded model slot.");
    for (uint32_t i = 0u; i < n_slot_models; i++) {
        const TriPiMetricsModelSlot *ms = &snap->models[slot_models[i]];
        emit_model_label_line_u64(&fb, "tripi_model_slot_kv_bytes", ms->id[0] ? ms->id : "_other", ms->kv_bytes);
    }

    emit_header(&fb, "tripi_model_slot_queue_depth", "gauge",
                "Current queued inference requests for each bounded model slot.");
    for (uint32_t i = 0u; i < n_slot_models; i++) {
        const TriPiMetricsModelSlot *ms = &snap->models[slot_models[i]];
        emit_model_label_line_i32(&fb, "tripi_model_slot_queue_depth", ms->id[0] ? ms->id : "_other", ms->queue_depth);
    }

    emit_header(&fb, "tripi_model_slot_queue_capacity", "gauge",
                "Configured queue capacity for each bounded model slot.");
    for (uint32_t i = 0u; i < n_slot_models; i++) {
        const TriPiMetricsModelSlot *ms = &snap->models[slot_models[i]];
        emit_model_label_line_i32(&fb, "tripi_model_slot_queue_capacity", ms->id[0] ? ms->id : "_other", ms->queue_capacity);
    }

    emit_header(&fb, "tripi_model_slot_queue_rejections_total", "counter",
                "Total queue admission rejections for each bounded model slot.");
    for (uint32_t i = 0u; i < n_slot_models; i++) {
        const TriPiMetricsModelSlot *ms = &snap->models[slot_models[i]];
        emit_model_label_line_u64(&fb, "tripi_model_slot_queue_rejections_total", ms->id[0] ? ms->id : "_other", ms->queue_rejections_total);
    }

    emit_header(&fb, "tripi_model_slot_queue_timeouts_total", "counter",
                "Total queued request timeouts for each bounded model slot.");
    for (uint32_t i = 0u; i < n_slot_models; i++) {
        const TriPiMetricsModelSlot *ms = &snap->models[slot_models[i]];
        emit_model_label_line_u64(&fb, "tripi_model_slot_queue_timeouts_total", ms->id[0] ? ms->id : "_other", ms->queue_timeouts_total);
    }

    /* 10. Server-wide RAM budget & lifecycle state */
    emit_header(&fb, "tripi_server_ram_budget_bytes", "gauge",
                "Configured server-wide shared RAM admission budget in bytes.");
    fb_printf(&fb, "tripi_server_ram_budget_bytes %llu\n",
              (unsigned long long)snap->gauges.server_ram_budget_bytes);

    emit_header(&fb, "tripi_server_ram_reserved_bytes", "gauge",
                "Total RAM currently reserved across resident and loading models in bytes.");
    fb_printf(&fb, "tripi_server_ram_reserved_bytes %llu\n",
              (unsigned long long)snap->gauges.server_ram_reserved_bytes);

    emit_header(&fb, "tripi_server_lifecycle_state", "gauge",
                "Server lifecycle state (0=starting,1=ready,2=draining,3=stopping).");
    fb_printf(&fb, "tripi_server_lifecycle_state %d\n", (int)snap->gauges.server_state);

    emit_header(&fb, "tripi_server_shutdown_drain_duration_seconds", "gauge",
                "Measured shutdown drain duration in seconds.");
    fb_printf(&fb, "tripi_server_shutdown_drain_duration_seconds %.12g\n",
              sanitize_finite_nonneg(snap->gauges.shutdown_drain_seconds));

    /* 11. Cardinality hygiene & OpenTelemetry exporter health */
    emit_header(&fb, "tripi_metrics_cardinality_overflow_total", "counter",
                "Total observations collapsed into overflow buckets due to strict cardinality bounds.");
    fb_printf(&fb, "tripi_metrics_cardinality_overflow_total{dimension=\"route\"} %llu\n",
              (unsigned long long)snap->overflow_routes_total);
    fb_printf(&fb, "tripi_metrics_cardinality_overflow_total{dimension=\"model\"} %llu\n",
              (unsigned long long)snap->overflow_models_total);
    fb_printf(&fb, "tripi_metrics_cardinality_overflow_total{dimension=\"http_series\"} %llu\n",
              (unsigned long long)snap->overflow_http_series_total);
    fb_printf(&fb, "tripi_metrics_cardinality_overflow_total{dimension=\"infer_series\"} %llu\n",
              (unsigned long long)snap->overflow_infer_series_total);

    emit_header(&fb, "tripi_metrics_invalid_observations_total", "counter",
                "Total non-finite (NaN/Inf) or negative timing observations rejected.");
    fb_printf(&fb, "tripi_metrics_invalid_observations_total %llu\n",
              (unsigned long long)snap->invalid_observations_total);

    emit_header(&fb, "tripi_otel_spans_enqueued_total", "counter",
                "Total OTLP trace spans accepted into the asynchronous ring queue.");
    fb_printf(&fb, "tripi_otel_spans_enqueued_total %llu\n",
              (unsigned long long)snap->otel_spans_enqueued_total);

    emit_header(&fb, "tripi_otel_spans_exported_total", "counter",
                "Total OTLP trace spans successfully exported to the collector.");
    fb_printf(&fb, "tripi_otel_spans_exported_total %llu\n",
              (unsigned long long)snap->otel_spans_exported_total);

    emit_header(&fb, "tripi_otel_spans_dropped_total", "counter",
                "Total OTLP trace spans dropped due to backpressure, collector failure, or shutdown.");
    fb_printf(&fb, "tripi_otel_spans_dropped_total %llu\n",
              (unsigned long long)snap->otel_spans_dropped_total);

    emit_header(&fb, "tripi_otel_export_errors_total", "counter",
                "Total OTLP HTTP export batch transport or non-2xx collector failures.");
    fb_printf(&fb, "tripi_otel_export_errors_total %llu\n",
              (unsigned long long)snap->otel_export_errors_total);

    emit_header(&fb, "tripi_otel_queue_depth", "gauge",
                "Current number of pending spans in the OTLP exporter ring queue.");
    fb_printf(&fb, "tripi_otel_queue_depth %llu\n",
              (unsigned long long)snap->otel_queue_depth);

    emit_header(&fb, "tripi_otel_queue_capacity", "gauge",
                "Configured bounded capacity of the OTLP exporter ring queue.");
    fb_printf(&fb, "tripi_otel_queue_capacity %llu\n",
              (unsigned long long)snap->otel_queue_capacity);

    return fb_finish(&fb);
}

/* ============================================================================
 * Lock-Free Legacy-Compatible JSON /metrics Renderer
 * ============================================================================ */

size_t tripi_metrics_format_json(const TriPiMetricsSnapshot *snap,
                                 const char *resolved_config_json_opt,
                                 char *out, size_t out_cap) {
    FmtBuf fb;
    fb_init(&fb, out, out_cap);
    if (!snap) return fb_finish(&fb);

    double avg_pp  = snap->infer_runs_total
                     ? sanitize_finite_nonneg(snap->sum_pp_tps / (double)snap->infer_runs_total)
                     : 0.0;
    double avg_dec = snap->infer_runs_total
                     ? sanitize_finite_nonneg(snap->sum_dec_tps / (double)snap->infer_runs_total)
                     : 0.0;
    double spec_tau = snap->spec_passes_total
                      ? sanitize_finite_nonneg((double)snap->spec_committed_tokens_total /
                                               (double)snap->spec_passes_total)
                      : 0.0;
    double kv_mib = sanitize_finite_nonneg((double)snap->gauges.kv_used_bytes / (1024.0 * 1024.0));

    uint64_t qreject_sum = 0u;
    for (int i = 0; i < (int)TRIPI_METRICS_QREJECT_COUNT; i++) {
        qreject_sum += snap->queue_rejections_total[i];
    }
    uint64_t spec_bypass_sum = 0u;
    for (int i = 0; i < (int)TRIPI_METRICS_SPEC_BYPASS_COUNT; i++) {
        spec_bypass_sum += snap->spec_bypass_total[i];
    }

    const char *cfg_json = (resolved_config_json_opt && resolved_config_json_opt[0] != '\0')
                           ? resolved_config_json_opt : "{}";

    fb_printf(&fb,
        "{\"engine\":\"tripi-pure-c\",\"uptime_s\":%.2f,\"load_ms\":%.2f"
        ",\"requests_total\":%llu,\"requests_ok\":%llu,\"requests_err\":%llu"
        ",\"http_requests_ok\":%llu,\"http_requests_err\":%llu"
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
        ",\"recall_chunks\":%llu,\"recall_embed_dim\":%d,\"recall_auto\":%s"
        ",\"recall_ingests\":%llu,\"recall_queries\":%llu,\"recall_compresses\":%llu"
        ",\"recall_auto_injects\":%llu,\"recall_auto_skips\":%llu"
        ",\"kv_mib\":%.2f,\"rss_mib\":%.2f,\"hwm_mib\":%.2f"
        ",\"adaptive_b_enabled\":%d,\"adaptive_b_class\":%d,\"adaptive_b_switches\":%llu"
        ",\"adaptive_b_mean_b\":[%.2f,%.2f,%.2f,%.2f],\"adaptive_b_samples\":[%u,%u,%u,%u]"
        ",\"spec_passes\":%llu,\"spec_committed\":%llu,\"spec_tau\":%.3f"
        ",\"spec_skipped_steps\":%llu,\"spec_reprobes\":%llu,\"spec_off_events\":%llu,\"spec_gate_ratio_x1000\":%.1f"
        ",\"cached_tokens_total\":%llu,\"disk_ckpt_misses\":%llu"
        ",\"queue_rejections_total\":%llu,\"queue_timeouts_total\":%llu"
        ",\"recall_hits\":%llu,\"recall_injected_tokens_total\":%llu"
        ",\"spec_drafted\":%llu,\"spec_accepted\":%llu,\"spec_bypass\":%llu"
        ",\"http_requests_in_flight\":%lld"
        ",\"otel_spans_enqueued\":%llu,\"otel_spans_exported\":%llu,\"otel_spans_dropped\":%llu,\"otel_export_errors\":%llu",
        sanitize_finite_nonneg(snap->uptime_seconds),
        sanitize_finite_nonneg(snap->gauges.load_ms),
        (unsigned long long)snap->http_requests_total,
        (unsigned long long)snap->infer_requests_ok,
        (unsigned long long)snap->infer_requests_err,
        (unsigned long long)snap->http_requests_ok,
        (unsigned long long)snap->http_requests_err,
        (unsigned long long)snap->prompt_tokens_total,
        (unsigned long long)snap->generated_tokens_total,
        avg_pp, avg_dec,
        snap->gauges.effective_batch_cap, snap->gauges.compat_batch_cap,
        snap->gauges.active_requests, snap->gauges.queued_requests,
        (unsigned long long)snap->gauges.batched_steps,
        (unsigned long long)snap->gauges.batched_tokens,
        snap->gauges.max_observed_batch, snap->gauges.spec_k_current,
        (unsigned long long)snap->gauges.single_to_batch_migrations,
        (unsigned long long)snap->gauges.mixed_prefill_decode_steps,
        (unsigned long long)snap->gauges.meminfo_reads,
        (unsigned long long)snap->gauges.meminfo_cache_hits,
        (unsigned long long)snap->prefix_hits_total,
        (unsigned long long)snap->prefix_misses_total,
        (unsigned long long)snap->prefix_saves_total,
        (unsigned long long)snap->prefix_tok_hits_total,
        (unsigned long long)snap->prefix_tok_misses_total,
        (unsigned long long)snap->disk_ckpt_hits_total,
        (unsigned long long)snap->disk_ckpt_saves_total,
        (unsigned long long)snap->disk_ckpt_rejects_total,
        (unsigned long long)snap->gauges.disk_ckpt_last_bytes,
        snap->gauges.prefix_entries, snap->gauges.prefix_pinned,
        (unsigned long long)snap->prefix_evictions_total,
        (unsigned long long)snap->prefix_evict_blocked_total,
        (unsigned long long)snap->stream_stalls_total,
        (unsigned long long)snap->stream_cancels_total,
        (unsigned long long)snap->gauges.recall_chunks,
        snap->gauges.recall_embed_dim,
        snap->gauges.recall_auto ? "true" : "false",
        (unsigned long long)snap->recall_ingests_total,
        (unsigned long long)snap->recall_queries_total,
        (unsigned long long)snap->recall_compresses_total,
        (unsigned long long)snap->recall_auto_injects_total,
        (unsigned long long)snap->recall_skipped_total,
        kv_mib,
        sanitize_finite_nonneg(snap->gauges.rss_mib),
        sanitize_finite_nonneg(snap->gauges.hwm_mib),
        snap->gauges.adaptive_b_enabled, snap->gauges.adaptive_b_class,
        (unsigned long long)snap->gauges.adaptive_b_switches,
        sanitize_finite_nonneg(snap->gauges.adaptive_b_mean_b[0]),
        sanitize_finite_nonneg(snap->gauges.adaptive_b_mean_b[1]),
        sanitize_finite_nonneg(snap->gauges.adaptive_b_mean_b[2]),
        sanitize_finite_nonneg(snap->gauges.adaptive_b_mean_b[3]),
        (unsigned)snap->gauges.adaptive_b_samples[0],
        (unsigned)snap->gauges.adaptive_b_samples[1],
        (unsigned)snap->gauges.adaptive_b_samples[2],
        (unsigned)snap->gauges.adaptive_b_samples[3],
        (unsigned long long)snap->spec_passes_total,
        (unsigned long long)snap->spec_committed_tokens_total,
        spec_tau,
        (unsigned long long)snap->spec_skipped_steps_total,
        (unsigned long long)snap->spec_reprobes_total,
        (unsigned long long)snap->spec_off_events_total,
        sanitize_finite_nonneg(snap->gauges.spec_gate_ratio_x1000),
        (unsigned long long)snap->cached_tokens_total,
        (unsigned long long)snap->disk_ckpt_misses_total,
        (unsigned long long)qreject_sum,
        (unsigned long long)snap->queue_timeouts_total,
        (unsigned long long)snap->recall_hits_total,
        (unsigned long long)snap->recall_injected_tokens_total,
        (unsigned long long)snap->spec_drafted_tokens_total,
        (unsigned long long)snap->spec_accepted_tokens_total,
        (unsigned long long)spec_bypass_sum,
        (long long)(snap->http_requests_in_flight >= 0 ? snap->http_requests_in_flight : 0),
        (unsigned long long)snap->otel_spans_enqueued_total,
        (unsigned long long)snap->otel_spans_exported_total,
        (unsigned long long)snap->otel_spans_dropped_total,
        (unsigned long long)snap->otel_export_errors_total);

    if (snap->has_build_revision && snap->build_revision[0] != '\0') {
        fb_puts(&fb, ",\"build_revision\":");
        fb_json_str(&fb, snap->build_revision);
    }

    fb_puts(&fb, ",\"resolved_config\":");
    fb_puts(&fb, cfg_json);
    fb_putc(&fb, '}');

    return fb_finish(&fb);
}

/* ============================================================================
 * Opt-In Asynchronous OTLP/HTTP JSON Trace Exporter
 * ============================================================================ */

struct TriPiOtelExporter {
    bool             enabled;
    char             host[256];
    uint16_t         port;
    char             path[256];
    char             service_name[64];
    char             service_version[32];
    char             build_revision[TRIPI_METRICS_REVISION_MAX];
    bool             has_build_revision;
    char             auth_header[256];
    bool             has_auth_header;

    uint32_t         capacity;
    uint32_t         batch_size;
    int              flush_interval_ms;
    int              connect_timeout_ms;
    int              write_timeout_ms;
    int              read_timeout_ms;
    int              shutdown_drain_ms;
    double           sample_rate;

    /* Bounded circular ring buffer */
    TriPiOtelSpan   *ring;
    uint32_t         head;
    uint32_t         tail;
    uint32_t         count;

    pthread_mutex_t  mu;
    pthread_cond_t   cv;
    pthread_cond_t   flush_cv;
    pthread_cond_t   done_cv;
    pthread_t        worker;
    bool             worker_started;
    bool             shutting_down;
    bool             worker_done;
    bool             in_flight_export;
    bool             flush_requested;
    uint64_t         drain_deadline_ns;
    int              stop_efd;

    /* Lock-free atomic health counters (safe to read during metrics snapshot without exp->mu) */
    _Atomic uint64_t spans_enqueued;
    _Atomic uint64_t spans_exported;
    _Atomic uint64_t spans_dropped;
    _Atomic uint64_t export_errors;
    _Atomic uint64_t queue_depth;
};

static bool otel_should_sample(const TriPiOtelExporter *exp, const uint8_t trace_id[16]) {
    if (!exp || !exp->enabled) return false;
    if (exp->sample_rate <= 0.0) return false;
    if (exp->sample_rate >= 1.0) return true;
    /* Deterministic sampling from lower 32 bits of trace_id */
    uint32_t v = ((uint32_t)trace_id[12] << 24) | ((uint32_t)trace_id[13] << 16) |
                 ((uint32_t)trace_id[14] << 8)  | (uint32_t)trace_id[15];
    double frac = (double)v / 4294967296.0;
    return frac < exp->sample_rate;
}

static bool has_ctl_or_space(const char *s) {
    if (!s) return false;
    for (const unsigned char *p = (const unsigned char *)s; *p != '\0'; p++) {
        if (*p <= 0x20u || *p == 0x7fu) return true;
    }
    return false;
}

static int parse_http_endpoint(const char *url, char *host, size_t host_cap,
                               uint16_t *out_port, char *path, size_t path_cap) {
    if (!url || !match_prefix_ci(url, "http://")) return -1;
    if (has_ctl_or_space(url)) return -1;

    const char *p = url + 7;
    if (*p == '\0') return -1;

    const char *host_start = p;
    const char *host_end = NULL;
    uint32_t port = 80u;

    if (*p == '[') {
        /* IPv6 literal: http://[::1]:4318/v1/traces */
        host_start = p + 1;
        const char *rb = strchr(host_start, ']');
        if (!rb || rb == host_start) return -1;
        host_end = rb;
        p = rb + 1;
    } else {
        while (*p != '\0' && *p != ':' && *p != '/') p++;
        host_end = p;
        if (host_end == host_start) return -1;
    }

    size_t hlen = (size_t)(host_end - host_start);
    if (hlen == 0u || hlen >= host_cap) return -1;
    memcpy(host, host_start, hlen);
    host[hlen] = '\0';

    if (*p == ':') {
        p++;
        if (!isdigit((unsigned char)*p)) return -1;
        port = 0u;
        while (isdigit((unsigned char)*p)) {
            port = port * 10u + (uint32_t)(*p - '0');
            if (port > 65535u) return -1;
            p++;
        }
        if (port == 0u) return -1;
    }

    if (*p == '\0') {
        copy_bounded(path, path_cap, "/v1/traces");
    } else if (*p == '/') {
        if (strlen(p) >= path_cap) return -1;
        copy_bounded(path, path_cap, p);
    } else {
        return -1;
    }

    *out_port = (uint16_t)port;
    return 0;
}

static void fb_hex_bytes(FmtBuf *fb, const uint8_t *b, size_t n) {
    static const char kHex[] = "0123456789abcdef";
    for (size_t i = 0u; i < n; i++) {
        char pair[2];
        pair[0] = kHex[(b[i] >> 4) & 0xfu];
        pair[1] = kHex[b[i] & 0xfu];
        fb_append_n(fb, pair, 2u);
    }
}

static bool bytes_all_zero(const uint8_t *b, size_t n) {
    for (size_t i = 0u; i < n; i++) {
        if (b[i] != 0u) return false;
    }
    return true;
}

static void fb_otel_kv_str(FmtBuf *fb, bool *first, const char *key, const char *val) {
    if (!*first) fb_putc(fb, ',');
    *first = false;
    fb_puts(fb, "{\"key\":");
    fb_json_str(fb, key);
    fb_puts(fb, ",\"value\":{\"stringValue\":");
    fb_json_str(fb, val ? val : "");
    fb_puts(fb, "}}");
}

static void fb_otel_kv_int(FmtBuf *fb, bool *first, const char *key, int64_t val) {
    if (!*first) fb_putc(fb, ',');
    *first = false;
    fb_puts(fb, "{\"key\":");
    fb_json_str(fb, key);
    fb_printf(fb, ",\"value\":{\"intValue\":\"%lld\"}}", (long long)val);
}

static void fb_otel_kv_double(FmtBuf *fb, bool *first, const char *key, double val) {
    if (!*first) fb_putc(fb, ',');
    *first = false;
    fb_puts(fb, "{\"key\":");
    fb_json_str(fb, key);
    fb_printf(fb, ",\"value\":{\"doubleValue\":%.9g}}", sanitize_finite(val));
}

size_t tripi_otel_format_batch_json(const TriPiOtelSpan *spans, size_t n_spans,
                                    const char *service_name, const char *service_version,
                                    const char *build_revision_opt,
                                    char *out, size_t out_cap) {
    FmtBuf fb;
    fb_init(&fb, out, out_cap);

    fb_puts(&fb, "{\"resourceSpans\":[{\"resource\":{\"attributes\":[");
    bool rfirst = true;
    fb_otel_kv_str(&fb, &rfirst, "service.name",
                   (service_name && service_name[0]) ? service_name : "tripi-server");
    fb_otel_kv_str(&fb, &rfirst, "service.version",
                   (service_version && service_version[0]) ? service_version : TRIPI_VERSION);
    if (build_revision_opt && build_revision_opt[0] != '\0') {
        fb_otel_kv_str(&fb, &rfirst, "service.build.revision", build_revision_opt);
    }
    fb_puts(&fb, "]},\"scopeSpans\":[{\"scope\":{\"name\":\"tripi.observability\",\"version\":");
    fb_json_str(&fb, (service_version && service_version[0]) ? service_version : TRIPI_VERSION);
    fb_puts(&fb, "},\"spans\":[");

    for (size_t i = 0u; i < n_spans; i++) {
        const TriPiOtelSpan *sp = &spans[i];
        if (i > 0u) fb_putc(&fb, ',');
        fb_puts(&fb, "{\"traceId\":\"");
        fb_hex_bytes(&fb, sp->trace_id, sizeof(sp->trace_id));
        fb_puts(&fb, "\",\"spanId\":\"");
        fb_hex_bytes(&fb, sp->span_id, sizeof(sp->span_id));
        fb_putc(&fb, '"');
        if (!bytes_all_zero(sp->parent_span_id, sizeof(sp->parent_span_id))) {
            fb_puts(&fb, ",\"parentSpanId\":\"");
            fb_hex_bytes(&fb, sp->parent_span_id, sizeof(sp->parent_span_id));
            fb_putc(&fb, '"');
        }
        fb_puts(&fb, ",\"name\":");
        fb_json_str(&fb, sp->name[0] ? sp->name : "tripi.request");
        fb_printf(&fb, ",\"kind\":2,\"startTimeUnixNano\":\"%llu\",\"endTimeUnixNano\":\"%llu\"",
                  (unsigned long long)sp->start_time_unix_ns,
                  (unsigned long long)(sp->end_time_unix_ns >= sp->start_time_unix_ns
                                       ? sp->end_time_unix_ns : sp->start_time_unix_ns));
        fb_puts(&fb, ",\"attributes\":[");
        bool afirst = true;
        fb_otel_kv_str(&fb, &afirst, "http.route", sp->route[0] ? sp->route : "_other");
        fb_otel_kv_int(&fb, &afirst, "http.response.status_code", (int64_t)sp->http_status);
        fb_otel_kv_str(&fb, &afirst, "tripi.api", tripi_metrics_api_str(sp->api));
        fb_otel_kv_str(&fb, &afirst, "tripi.transport.outcome",
                       tripi_metrics_transport_outcome_str(sp->transport_outcome));
        if (sp->request_id[0] != '\0') {
            fb_otel_kv_str(&fb, &afirst, "tripi.request_id", sp->request_id);
        }
        if (sp->model[0] != '\0') {
            fb_otel_kv_str(&fb, &afirst, "gen_ai.request.model", sp->model);
        }
        if (sp->has_inference) {
            fb_otel_kv_str(&fb, &afirst, "tripi.inference.outcome",
                           tripi_metrics_infer_outcome_str(sp->infer_outcome));
            fb_otel_kv_int(&fb, &afirst, "gen_ai.usage.input_tokens", (int64_t)sp->prompt_tokens);
            fb_otel_kv_int(&fb, &afirst, "gen_ai.usage.output_tokens", (int64_t)sp->generated_tokens);
            fb_otel_kv_int(&fb, &afirst, "tripi.tokens.cached", (int64_t)sp->cached_tokens);
            fb_otel_kv_double(&fb, &afirst, "tripi.timing.queue_wait_ms", sp->queue_wait_ms);
            fb_otel_kv_double(&fb, &afirst, "tripi.timing.prefill_ms", sp->prefill_ms);
            fb_otel_kv_double(&fb, &afirst, "tripi.timing.ttft_infer_ms", sp->ttft_infer_ms);
            fb_otel_kv_double(&fb, &afirst, "tripi.timing.ttft_wire_ms", sp->ttft_wire_ms);
            fb_otel_kv_double(&fb, &afirst, "tripi.timing.infer_ms", sp->infer_ms);
        }
        uint32_t na = sp->n_extra_attrs <= TRIPI_OTEL_MAX_EXTRA_ATTRS
                      ? sp->n_extra_attrs : TRIPI_OTEL_MAX_EXTRA_ATTRS;
        for (uint32_t j = 0u; j < na; j++) {
            char safe_val[TRIPI_OTEL_ATTR_VAL_MAX];
            tripi_otel_redact_attr(sp->extra_attrs[j].key, sp->extra_attrs[j].value,
                                   safe_val, sizeof(safe_val));
            fb_otel_kv_str(&fb, &afirst, sp->extra_attrs[j].key, safe_val);
        }
        fb_puts(&fb, "],\"status\":{\"code\":");
        fb_printf(&fb, "%d", sp->status_error ? 2 : 1);
        if (sp->status_error && sp->error_message[0] != '\0') {
            char safe_err[128];
            tripi_otel_redact_text(sp->error_message, safe_err, sizeof(safe_err));
            fb_puts(&fb, ",\"message\":");
            fb_json_str(&fb, safe_err);
        }
        fb_puts(&fb, "}}");
    }

    fb_puts(&fb, "]}]}]}");
    return fb_finish(&fb);
}

static int poll_fd_with_stop(int fd, short events, int stop_efd, uint64_t deadline_ns) {
    for (;;) {
        uint64_t now = tripi_metrics_now_mono_ns();
        if (now >= deadline_ns) return 0; /* timeout */
        uint64_t rem_ns = deadline_ns - now;
        int timeout_ms = (int)(rem_ns / 1000000ULL);
        if (timeout_ms == 0 && rem_ns > 0u) timeout_ms = 1;

        struct pollfd pfds[2];
        pfds[0].fd      = fd;
        pfds[0].events  = events;
        pfds[0].revents = 0;
        nfds_t nfds = 1u;
        if (stop_efd >= 0) {
            pfds[1].fd      = stop_efd;
            pfds[1].events  = POLLIN;
            pfds[1].revents = 0;
            nfds = 2u;
        }
        int r = poll(pfds, nfds, timeout_ms);
        if (r < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (r == 0) return 0; /* timeout */
        if (nfds == 2u && (pfds[1].revents & POLLIN)) return -2; /* stop signaled */
        if (pfds[0].revents & (POLLERR | POLLHUP | POLLNVAL)) {
            if (pfds[0].revents & events) return 1;
            return -1;
        }
        if (pfds[0].revents & events) return 1;
    }
}

static int open_nonblock_conn(const TriPiOtelExporter *exp, int timeout_ms) {
    struct sockaddr_storage ss;
    socklen_t slen = 0;
    int family = AF_UNSPEC;

    memset(&ss, 0, sizeof(ss));
    struct sockaddr_in *sin4 = (struct sockaddr_in *)&ss;
    struct sockaddr_in6 *sin6 = (struct sockaddr_in6 *)&ss;

    /* Fast path for numeric IPv4/IPv6 literals (zero DNS/NSS latency or allocations). */
    if (inet_pton(AF_INET, exp->host, &sin4->sin_addr) == 1) {
        sin4->sin_family = AF_INET;
        sin4->sin_port   = htons(exp->port);
        family = AF_INET;
        slen   = sizeof(struct sockaddr_in);
    } else if (inet_pton(AF_INET6, exp->host, &sin6->sin6_addr) == 1) {
        sin6->sin6_family = AF_INET6;
        sin6->sin6_port   = htons(exp->port);
        family = AF_INET6;
        slen   = sizeof(struct sockaddr_in6);
    } else {
        struct addrinfo hints, *res = NULL;
        memset(&hints, 0, sizeof(hints));
        hints.ai_family   = AF_UNSPEC;
        hints.ai_socktype = SOCK_STREAM;
        char port_str[16];
        snprintf(port_str, sizeof(port_str), "%u", (unsigned)exp->port);
        if (getaddrinfo(exp->host, port_str, &hints, &res) != 0 || !res) {
            return -1;
        }
        if (res->ai_addrlen <= sizeof(ss)) {
            memcpy(&ss, res->ai_addr, res->ai_addrlen);
            family = res->ai_family;
            slen   = (socklen_t)res->ai_addrlen;
        }
        freeaddrinfo(res);
        if (family == AF_UNSPEC) return -1;
    }

    int fd = socket(family, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
    if (fd < 0) return -1;

    uint64_t deadline_ns = tripi_metrics_now_mono_ns() + (uint64_t)timeout_ms * 1000000ULL;
    int rc = connect(fd, (const struct sockaddr *)&ss, slen);
    if (rc < 0) {
        if (errno != EINPROGRESS) {
            close(fd);
            return -1;
        }
        int pr = poll_fd_with_stop(fd, POLLOUT, exp->stop_efd, deadline_ns);
        if (pr != 1) {
            close(fd);
            return -1;
        }
        int so_err = 0;
        socklen_t elen = sizeof(so_err);
        if (getsockopt(fd, SOL_SOCKET, SO_ERROR, &so_err, &elen) != 0 || so_err != 0) {
            close(fd);
            return -1;
        }
    }
    return fd;
}

static int send_all_bounded(int fd, const char *buf, size_t len, int stop_efd, int timeout_ms) {
    uint64_t deadline_ns = tripi_metrics_now_mono_ns() + (uint64_t)timeout_ms * 1000000ULL;
    size_t sent = 0u;
    while (sent < len) {
        ssize_t n = send(fd, buf + sent, len - sent, MSG_NOSIGNAL);
        if (n > 0) {
            sent += (size_t)n;
            continue;
        }
        if (n < 0 && errno == EINTR) continue;
        if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            int pr = poll_fd_with_stop(fd, POLLOUT, stop_efd, deadline_ns);
            if (pr != 1) return -1;
            continue;
        }
        return -1;
    }
    return 0;
}

static int recv_http_status_bounded(int fd, int stop_efd, int timeout_ms) {
    uint64_t deadline_ns = tripi_metrics_now_mono_ns() + (uint64_t)timeout_ms * 1000000ULL;
    char buf[512];
    size_t used = 0u;
    while (used < sizeof(buf) - 1u) {
        ssize_t n = recv(fd, buf + used, sizeof(buf) - 1u - used, 0);
        if (n > 0) {
            used += (size_t)n;
            buf[used] = '\0';
            if (strstr(buf, "\r\n") != NULL || strchr(buf, '\n') != NULL) break;
            continue;
        }
        if (n == 0) break;
        if (errno == EINTR) continue;
        if (errno == EAGAIN || errno == EWOULDBLOCK) {
            int pr = poll_fd_with_stop(fd, POLLIN, stop_efd, deadline_ns);
            if (pr != 1) return -1;
            continue;
        }
        return -1;
    }
    if (used < 12u) return -1;
    int status = 0;
    if (sscanf(buf, "HTTP/%*d.%*d %d", &status) != 1) return -1;
    return status;
}

static int clamp_io_timeout(int cfg_ms, bool shutting_down, uint64_t drain_deadline_ns) {
    if (!shutting_down) return cfg_ms;
    uint64_t now = tripi_metrics_now_mono_ns();
    if (now >= drain_deadline_ns) return 0;
    uint64_t rem_ms = (drain_deadline_ns - now) / 1000000ULL;
    if (rem_ms == 0u) rem_ms = 1u;
    return (int)rem_ms < cfg_ms ? (int)rem_ms : cfg_ms;
}

static int export_batch_http(const TriPiOtelExporter *exp, const TriPiOtelSpan *batch,
                             size_t n_batch, bool shutting_down, uint64_t drain_deadline_ns) {
    size_t body_len = tripi_otel_format_batch_json(
        batch, n_batch, exp->service_name, exp->service_version,
        exp->has_build_revision ? exp->build_revision : NULL, NULL, 0u);
    char *body = (char *)malloc(body_len + 1u);
    if (!body) return -1;
    (void)tripi_otel_format_batch_json(
        batch, n_batch, exp->service_name, exp->service_version,
        exp->has_build_revision ? exp->build_revision : NULL, body, body_len + 1u);

    char hdr[1024];
    int hlen = 0;
    if (exp->has_auth_header && exp->auth_header[0] != '\0') {
        hlen = snprintf(hdr, sizeof(hdr),
                        "POST %s HTTP/1.1\r\n"
                        "Host: %s:%u\r\n"
                        "Content-Type: application/json\r\n"
                        "Authorization: %s\r\n"
                        "Content-Length: %zu\r\n"
                        "Connection: close\r\n\r\n",
                        exp->path, exp->host, (unsigned)exp->port,
                        exp->auth_header, body_len);
    } else {
        hlen = snprintf(hdr, sizeof(hdr),
                        "POST %s HTTP/1.1\r\n"
                        "Host: %s:%u\r\n"
                        "Content-Type: application/json\r\n"
                        "Content-Length: %zu\r\n"
                        "Connection: close\r\n\r\n",
                        exp->path, exp->host, (unsigned)exp->port, body_len);
    }
    if (hlen <= 0 || (size_t)hlen >= sizeof(hdr)) {
        free(body);
        return -1;
    }

    int c_ms = clamp_io_timeout(exp->connect_timeout_ms, shutting_down, drain_deadline_ns);
    if (c_ms <= 0) {
        free(body);
        return -1;
    }
    int fd = open_nonblock_conn(exp, c_ms);
    if (fd < 0) {
        free(body);
        return -1;
    }

    int w_ms = clamp_io_timeout(exp->write_timeout_ms, shutting_down, drain_deadline_ns);
    int ok = -1;
    if (w_ms > 0 &&
        send_all_bounded(fd, hdr, (size_t)hlen, exp->stop_efd, w_ms) == 0 &&
        send_all_bounded(fd, body, body_len, exp->stop_efd, w_ms) == 0) {
        int r_ms = clamp_io_timeout(exp->read_timeout_ms, shutting_down, drain_deadline_ns);
        if (r_ms > 0) {
            int status = recv_http_status_bounded(fd, exp->stop_efd, r_ms);
            if (status >= 200 && status < 300) ok = 0;
        }
    }

    close(fd);
    free(body);
    return ok;
}

static void add_ms_to_timespec(struct timespec *ts, int ms) {
    ts->tv_sec  += ms / 1000;
    ts->tv_nsec += (long)(ms % 1000) * 1000000L;
    if (ts->tv_nsec >= 1000000000L) {
        ts->tv_sec  += 1;
        ts->tv_nsec -= 1000000000L;
    }
}

static void *otel_worker_main(void *arg) {
    TriPiOtelExporter *exp = (TriPiOtelExporter *)arg;
    TriPiOtelSpan *batch = (TriPiOtelSpan *)calloc(exp->batch_size, sizeof(TriPiOtelSpan));
    if (!batch) {
        pthread_mutex_lock(&exp->mu);
        if (exp->count > 0u) {
            atomic_fetch_add_explicit(&exp->spans_dropped, exp->count, memory_order_relaxed);
            exp->count = 0u;
            atomic_store_explicit(&exp->queue_depth, 0u, memory_order_relaxed);
        }
        exp->worker_done = true;
        pthread_cond_broadcast(&exp->flush_cv);
        pthread_cond_broadcast(&exp->done_cv);
        pthread_mutex_unlock(&exp->mu);
        return NULL;
    }

    for (;;) {
        uint32_t n_pop = 0u;
        bool shutting_down = false;
        uint64_t drain_deadline = 0u;

        pthread_mutex_lock(&exp->mu);
        while (!exp->shutting_down && exp->count == 0u) {
            exp->flush_requested = false;
            pthread_cond_wait(&exp->cv, &exp->mu);
        }
        if (!exp->shutting_down && !exp->flush_requested && exp->count < exp->batch_size) {
            struct timespec ts;
            if (clock_gettime(CLOCK_MONOTONIC, &ts) == 0) {
                add_ms_to_timespec(&ts, exp->flush_interval_ms);
                while (!exp->shutting_down && !exp->flush_requested &&
                       exp->count > 0u && exp->count < exp->batch_size) {
                    int w = pthread_cond_timedwait(&exp->cv, &exp->mu, &ts);
                    if (w == ETIMEDOUT) break;
                }
            }
        }

        shutting_down  = exp->shutting_down;
        drain_deadline = exp->drain_deadline_ns;

        if (exp->count == 0u && shutting_down) {
            exp->worker_done = true;
            pthread_cond_broadcast(&exp->flush_cv);
            pthread_cond_broadcast(&exp->done_cv);
            pthread_mutex_unlock(&exp->mu);
            break;
        }

        if (shutting_down && tripi_metrics_now_mono_ns() >= drain_deadline) {
            /* Drain budget exhausted: drop remaining spans cleanly without blocking shutdown. */
            uint32_t rem = exp->count;
            exp->head  = 0u;
            exp->tail  = 0u;
            exp->count = 0u;
            atomic_store_explicit(&exp->queue_depth, 0u, memory_order_relaxed);
            if (rem > 0u) {
                atomic_fetch_add_explicit(&exp->spans_dropped, (uint64_t)rem, memory_order_relaxed);
            }
            exp->worker_done = true;
            pthread_cond_broadcast(&exp->flush_cv);
            pthread_cond_broadcast(&exp->done_cv);
            pthread_mutex_unlock(&exp->mu);
            break;
        }

        while (n_pop < exp->batch_size && exp->count > 0u) {
            batch[n_pop++] = exp->ring[exp->head];
            exp->head = (exp->head + 1u) % exp->capacity;
            exp->count--;
        }
        atomic_store_explicit(&exp->queue_depth, (uint64_t)exp->count, memory_order_relaxed);
        exp->in_flight_export = (n_pop > 0u);
        pthread_mutex_unlock(&exp->mu);

        if (n_pop > 0u) {
            int rc = export_batch_http(exp, batch, n_pop, shutting_down, drain_deadline);
            if (rc == 0) {
                atomic_fetch_add_explicit(&exp->spans_exported, (uint64_t)n_pop, memory_order_relaxed);
            } else {
                atomic_fetch_add_explicit(&exp->export_errors, 1u, memory_order_relaxed);
                atomic_fetch_add_explicit(&exp->spans_dropped, (uint64_t)n_pop, memory_order_relaxed);
            }

            pthread_mutex_lock(&exp->mu);
            exp->in_flight_export = false;
            if (rc != 0 && exp->shutting_down && exp->count > 0u) {
                /* Collector failed while shutting down: drop remaining spans immediately. */
                uint32_t rem = exp->count;
                exp->head  = 0u;
                exp->tail  = 0u;
                exp->count = 0u;
                atomic_store_explicit(&exp->queue_depth, 0u, memory_order_relaxed);
                atomic_fetch_add_explicit(&exp->spans_dropped, (uint64_t)rem, memory_order_relaxed);
            }
            if (exp->count == 0u) {
                exp->flush_requested = false;
                pthread_cond_broadcast(&exp->flush_cv);
            }
            pthread_mutex_unlock(&exp->mu);
        }
    }

    free(batch);
    return NULL;
}

void tripi_otel_config_default(TriPiOtelConfig *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->enabled            = false;
    cfg->endpoint           = NULL;
    cfg->service_name       = "tripi-server";
    cfg->service_version    = TRIPI_VERSION;
    cfg->build_revision     = NULL;
    cfg->auth_header        = NULL;
    cfg->queue_capacity     = TRIPI_OTEL_DEFAULT_QUEUE_CAP;
    cfg->batch_size         = TRIPI_OTEL_DEFAULT_BATCH_SIZE;
    cfg->flush_interval_ms  = TRIPI_OTEL_DEFAULT_FLUSH_MS;
    cfg->connect_timeout_ms = TRIPI_OTEL_DEFAULT_TIMEOUT_MS;
    cfg->write_timeout_ms   = TRIPI_OTEL_DEFAULT_TIMEOUT_MS;
    cfg->read_timeout_ms    = TRIPI_OTEL_DEFAULT_TIMEOUT_MS;
    cfg->shutdown_drain_ms  = TRIPI_OTEL_DEFAULT_DRAIN_MS;
    cfg->sample_rate        = 1.0;
}

static int clamp_int(int v, int lo, int hi, int def_v) {
    if (v <= 0) return def_v;
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

TriPiOtelExporter *tripi_otel_exporter_create(const TriPiOtelConfig *cfg) {
    TriPiOtelConfig eff;
    tripi_otel_config_default(&eff);
    if (cfg) eff = *cfg;

    TriPiOtelExporter *exp = (TriPiOtelExporter *)calloc(1u, sizeof(TriPiOtelExporter));
    if (!exp) return NULL;
    exp->stop_efd = -1;

    uint32_t qcap = eff.queue_capacity ? eff.queue_capacity : TRIPI_OTEL_DEFAULT_QUEUE_CAP;
    if (qcap > TRIPI_OTEL_MAX_QUEUE_CAP) qcap = TRIPI_OTEL_MAX_QUEUE_CAP;
    uint32_t bsz = eff.batch_size ? eff.batch_size : TRIPI_OTEL_DEFAULT_BATCH_SIZE;
    if (bsz > TRIPI_OTEL_MAX_BATCH_SIZE) bsz = TRIPI_OTEL_MAX_BATCH_SIZE;
    if (bsz > qcap) bsz = qcap;

    exp->enabled            = eff.enabled;
    exp->capacity           = qcap;
    exp->batch_size         = bsz;
    exp->flush_interval_ms  = clamp_int(eff.flush_interval_ms, 10, 30000, TRIPI_OTEL_DEFAULT_FLUSH_MS);
    exp->connect_timeout_ms = clamp_int(eff.connect_timeout_ms, 10, 10000, TRIPI_OTEL_DEFAULT_TIMEOUT_MS);
    exp->write_timeout_ms   = clamp_int(eff.write_timeout_ms, 10, 10000, TRIPI_OTEL_DEFAULT_TIMEOUT_MS);
    exp->read_timeout_ms    = clamp_int(eff.read_timeout_ms, 10, 10000, TRIPI_OTEL_DEFAULT_TIMEOUT_MS);
    exp->shutdown_drain_ms  = clamp_int(eff.shutdown_drain_ms, 10, 10000, TRIPI_OTEL_DEFAULT_DRAIN_MS);
    exp->sample_rate        = isfinite(eff.sample_rate) ? eff.sample_rate : 1.0;
    if (exp->sample_rate < 0.0) exp->sample_rate = 0.0;
    if (exp->sample_rate > 1.0) exp->sample_rate = 1.0;

    copy_bounded(exp->service_name, sizeof(exp->service_name),
                 (eff.service_name && eff.service_name[0]) ? eff.service_name : "tripi-server");
    copy_bounded(exp->service_version, sizeof(exp->service_version),
                 (eff.service_version && eff.service_version[0]) ? eff.service_version : TRIPI_VERSION);
    if (eff.build_revision && eff.build_revision[0] != '\0') {
        copy_bounded(exp->build_revision, sizeof(exp->build_revision), eff.build_revision);
        exp->has_build_revision = true;
    }
    if (eff.auth_header && eff.auth_header[0] != '\0') {
        /* Reject CR/LF in auth header to prevent HTTP header injection. */
        if (strchr(eff.auth_header, '\r') || strchr(eff.auth_header, '\n')) {
            free(exp);
            return NULL;
        }
        copy_bounded(exp->auth_header, sizeof(exp->auth_header), eff.auth_header);
        exp->has_auth_header = true;
    }

    if (pthread_mutex_init(&exp->mu, NULL) != 0) {
        free(exp);
        return NULL;
    }

    pthread_condattr_t cattr;
    if (pthread_condattr_init(&cattr) != 0) {
        pthread_mutex_destroy(&exp->mu);
        free(exp);
        return NULL;
    }
    (void)pthread_condattr_setclock(&cattr, CLOCK_MONOTONIC);
    bool cv_ok = (pthread_cond_init(&exp->cv, &cattr) == 0);
    bool fcv_ok = cv_ok && (pthread_cond_init(&exp->flush_cv, &cattr) == 0);
    bool dcv_ok = fcv_ok && (pthread_cond_init(&exp->done_cv, &cattr) == 0);
    pthread_condattr_destroy(&cattr);
    if (!dcv_ok) {
        if (fcv_ok) pthread_cond_destroy(&exp->flush_cv);
        if (cv_ok)  pthread_cond_destroy(&exp->cv);
        pthread_mutex_destroy(&exp->mu);
        free(exp);
        return NULL;
    }

    if (!exp->enabled) {
        /* Disabled mode: zero background threads, zero ring allocations, zero sockets! */
        return exp;
    }

    if (!eff.endpoint ||
        parse_http_endpoint(eff.endpoint, exp->host, sizeof(exp->host),
                            &exp->port, exp->path, sizeof(exp->path)) != 0) {
        pthread_cond_destroy(&exp->cv);
        pthread_cond_destroy(&exp->flush_cv);
        pthread_cond_destroy(&exp->done_cv);
        pthread_mutex_destroy(&exp->mu);
        free(exp);
        return NULL;
    }

    exp->ring = (TriPiOtelSpan *)calloc(exp->capacity, sizeof(TriPiOtelSpan));
    if (!exp->ring) {
        pthread_cond_destroy(&exp->cv);
        pthread_cond_destroy(&exp->flush_cv);
        pthread_cond_destroy(&exp->done_cv);
        pthread_mutex_destroy(&exp->mu);
        free(exp);
        return NULL;
    }

    exp->stop_efd = eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
    if (exp->stop_efd < 0) {
        free(exp->ring);
        pthread_cond_destroy(&exp->cv);
        pthread_cond_destroy(&exp->flush_cv);
        pthread_cond_destroy(&exp->done_cv);
        pthread_mutex_destroy(&exp->mu);
        free(exp);
        return NULL;
    }

    if (pthread_create(&exp->worker, NULL, otel_worker_main, exp) != 0) {
        close(exp->stop_efd);
        free(exp->ring);
        pthread_cond_destroy(&exp->cv);
        pthread_cond_destroy(&exp->flush_cv);
        pthread_cond_destroy(&exp->done_cv);
        pthread_mutex_destroy(&exp->mu);
        free(exp);
        return NULL;
    }
    exp->worker_started = true;
    return exp;
}

void tripi_otel_exporter_destroy(TriPiOtelExporter *exp) {
    if (!exp) return;

    if (exp->worker_started) {
        pthread_mutex_lock(&exp->mu);
        exp->shutting_down = true;
        uint64_t now_ns = tripi_metrics_now_mono_ns();
        exp->drain_deadline_ns = now_ns + (uint64_t)exp->shutdown_drain_ms * 1000000ULL;
        pthread_cond_broadcast(&exp->cv);

        /* Wait up to shutdown_drain_ms for worker to drain cleanly on healthy collectors. */
        struct timespec ts;
        if (clock_gettime(CLOCK_MONOTONIC, &ts) == 0) {
            add_ms_to_timespec(&ts, exp->shutdown_drain_ms);
            while (!exp->worker_done) {
                int w = pthread_cond_timedwait(&exp->done_cv, &exp->mu, &ts);
                if (w == ETIMEDOUT) break;
            }
        }
        bool still_running = !exp->worker_done;
        pthread_mutex_unlock(&exp->mu);

        if (still_running && exp->stop_efd >= 0) {
            /* Interrupt any stalled poll() immediately so shutdown never hangs. */
            uint64_t one = 1u;
            ssize_t ignored = write(exp->stop_efd, &one, sizeof(one));
            (void)ignored;
        }

        pthread_join(exp->worker, NULL);
        exp->worker_started = false;
    }

    if (exp->stop_efd >= 0) {
        close(exp->stop_efd);
        exp->stop_efd = -1;
    }
    free(exp->ring);
    pthread_cond_destroy(&exp->cv);
    pthread_cond_destroy(&exp->flush_cv);
    pthread_cond_destroy(&exp->done_cv);
    pthread_mutex_destroy(&exp->mu);
    free(exp);
}

bool tripi_otel_exporter_is_enabled(const TriPiOtelExporter *exp) {
    return exp != NULL && exp->enabled;
}

int tripi_otel_exporter_enqueue(TriPiOtelExporter *exp, const TriPiOtelSpan *span) {
    if (!exp || !span) return -1;
    if (!exp->enabled) return -1;

    /* Sanitize & redact span copy BEFORE taking ring lock so enqueue lock hold is minimal. */
    TriPiOtelSpan safe = *span;
    tripi_metrics_normalize_route(span->route, safe.route, sizeof(safe.route));
    tripi_otel_redact_text(span->request_id, safe.request_id, sizeof(safe.request_id));
    tripi_otel_redact_text(span->error_message, safe.error_message, sizeof(safe.error_message));
    safe.n_extra_attrs = span->n_extra_attrs <= TRIPI_OTEL_MAX_EXTRA_ATTRS
                         ? span->n_extra_attrs : TRIPI_OTEL_MAX_EXTRA_ATTRS;
    for (uint32_t i = 0u; i < safe.n_extra_attrs; i++) {
        copy_bounded(safe.extra_attrs[i].key, sizeof(safe.extra_attrs[i].key),
                     span->extra_attrs[i].key);
        tripi_otel_redact_attr(safe.extra_attrs[i].key, span->extra_attrs[i].value,
                               safe.extra_attrs[i].value, sizeof(safe.extra_attrs[i].value));
    }
    safe.queue_wait_ms = sanitize_finite_nonneg(safe.queue_wait_ms);
    safe.prefill_ms    = sanitize_finite_nonneg(safe.prefill_ms);
    safe.ttft_infer_ms = sanitize_finite_nonneg(safe.ttft_infer_ms);
    safe.ttft_wire_ms  = sanitize_finite_nonneg(safe.ttft_wire_ms);
    safe.infer_ms      = sanitize_finite_nonneg(safe.infer_ms);

    pthread_mutex_lock(&exp->mu);
    if (exp->shutting_down || !exp->ring || exp->count >= exp->capacity) {
        pthread_mutex_unlock(&exp->mu);
        atomic_fetch_add_explicit(&exp->spans_dropped, 1u, memory_order_relaxed);
        return -1;
    }
    exp->ring[exp->tail] = safe;
    exp->tail = (exp->tail + 1u) % exp->capacity;
    exp->count++;
    uint32_t cur = exp->count;
    atomic_store_explicit(&exp->queue_depth, (uint64_t)cur, memory_order_relaxed);
    atomic_fetch_add_explicit(&exp->spans_enqueued, 1u, memory_order_relaxed);
    if (cur == 1u || cur >= exp->batch_size) {
        pthread_cond_signal(&exp->cv);
    }
    pthread_mutex_unlock(&exp->mu);
    return 0;
}

int tripi_otel_exporter_flush(TriPiOtelExporter *exp, int timeout_ms) {
    if (!exp || !exp->enabled || !exp->worker_started) return 0;
    if (timeout_ms <= 0) timeout_ms = 1;

    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return -1;
    add_ms_to_timespec(&ts, timeout_ms);

    pthread_mutex_lock(&exp->mu);
    exp->flush_requested = true;
    pthread_cond_signal(&exp->cv);
    int rc = 0;
    while ((exp->count > 0u || exp->in_flight_export) && !exp->worker_done) {
        int w = pthread_cond_timedwait(&exp->flush_cv, &exp->mu, &ts);
        if (w == ETIMEDOUT) {
            rc = (exp->count == 0u && !exp->in_flight_export) ? 0 : -1;
            break;
        }
    }
    pthread_mutex_unlock(&exp->mu);
    return rc;
}

void tripi_otel_exporter_stats(const TriPiOtelExporter *exp, TriPiOtelStats *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!exp) return;
    out->spans_enqueued = atomic_load_explicit(&exp->spans_enqueued, memory_order_relaxed);
    out->spans_exported = atomic_load_explicit(&exp->spans_exported, memory_order_relaxed);
    out->spans_dropped  = atomic_load_explicit(&exp->spans_dropped, memory_order_relaxed);
    out->export_errors  = atomic_load_explicit(&exp->export_errors, memory_order_relaxed);
    out->queue_depth    = atomic_load_explicit(&exp->queue_depth, memory_order_relaxed);
    out->queue_capacity = exp->enabled ? (uint64_t)exp->capacity : 0u;
}
